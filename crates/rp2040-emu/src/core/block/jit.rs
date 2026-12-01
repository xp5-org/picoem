//! Cranelift backend for the block engine, Stage 2 of
//! `wrk_docs/2026.11.25 - HLD - RP2040 M0+ JIT V1.md`.
//!
//! A hot block becomes one host function that takes a [`JitState`]. It does
//! what [`CortexM0Plus::exec`] does for the same block, instruction for
//! instruction and cycle for cycle:
//!
//! - Guest registers and the N, Z, C and V flags live in SSA variables. A
//!   register or flag is loaded at entry only when the block reads it
//!   before writing it, and stored at an exit only when the block has
//!   written it by then. Around a helper call the written ones are stored
//!   and the ones still needed are loaded again, so no variable is live
//!   across a call and the fast path keeps them in host registers. Flags
//!   that nothing reads are never computed.
//! - Compiles run on worker threads, see [`Worker`]: a hot block keeps
//!   running on the micro-op loop until its code arrives. Compiled code
//!   does what the micro-op loop does, so the arrival time changes only
//!   the speed. `PICOEM_JIT_DUMP=<hex pc>` prints one block's IR and host
//!   code.
//! - An SRAM access whose page byte in [`Bus::jit_pages`] is clear reads or
//!   writes host memory directly; every other access calls [`h_mem`], which
//!   is the micro-op loop's slow path. With the fast path off the state
//!   points at a table of slow pages, so check mode logs every access.
//! - While idle tracking is live the fast path stays on: `track` in the
//!   state tells compiled code to call [`h_track`] before each fast SRAM
//!   access and inline TIMER read, which runs the idle detector's hooks the
//!   slow path runs in front of the bus.
//! - After each instruction the block exits when the cycle budget is
//!   reached or the slow path asked for an exit, with PC set as the
//!   interpreter leaves it.

use core::mem::offset_of;

use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I8, I16, I32, I64};
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, SigRef, Signature, Type, Value};
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Module, default_libcall_names};

use super::{Block, CheckLog, Ctx, K, Op, Upto};
use crate::bus::Bus;
use crate::core::bus_trait::CoreBus;
use crate::core::{CortexM0Plus, Fault, Registers};
use crate::memory::SRAM_SIZE;

/// The entry of a compiled block. Blocks use the tail calling convention,
/// so a link is a jump; Rust enters one through [`enter`].
pub(crate) type JitFn = std::num::NonZeroUsize;

/// Runs the compiled block at the second argument on the first.
pub(crate) type Enter = unsafe extern "C" fn(*mut JitState, usize);

/// Code generation settings shared by the block modules and the entry
/// trampoline.
fn module(opt_level: &str, regalloc_fast: bool) -> Option<JITModule> {
    let mut fb = settings::builder();
    fb.set("use_colocated_libcalls", "false").ok()?;
    fb.set("is_pic", "false").ok()?;
    // Cranelift's tail calls need frame pointers.
    fb.set("preserve_frame_pointers", "true").ok()?;
    fb.set("opt_level", opt_level).ok()?;
    if regalloc_fast {
        fb.set("regalloc_algorithm", "single_pass").ok()?;
    }
    // Translations are checked against the interpreter instead; the IR
    // verifier would double the compile time.
    fb.set("enable_verifier", "false").ok()?;
    let isa = cranelift_native::builder().ok()?.finish(settings::Flags::new(fb)).ok()?;
    Some(JITModule::new(JITBuilder::with_isa(isa, default_libcall_names())))
}

/// The trampoline from the platform calling convention into a compiled
/// block; `None` when it cannot be built. Built once per process, and its
/// code memory is never freed.
pub(crate) fn enter() -> Option<Enter> {
    static ENTER: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let p = *ENTER.get_or_init(|| {
        let mut m = module("none", false)?;
        let ptr = m.target_config().pointer_type();
        let mut ctx = m.make_context();
        ctx.func.signature.params.push(AbiParam::new(ptr));
        ctx.func.signature.params.push(AbiParam::new(ptr));
        let mut tail = m.make_signature();
        tail.call_conv = CallConv::Tail;
        tail.params.push(AbiParam::new(ptr));
        let id = m.declare_anonymous_function(&ctx.func.signature).ok()?;
        let mut fctx = FunctionBuilderContext::new();
        {
            let mut b = FunctionBuilder::new(&mut ctx.func, &mut fctx);
            let sig = b.import_signature(tail);
            let e = b.create_block();
            b.append_block_params_for_function_params(e);
            b.switch_to_block(e);
            let (st, code) = (b.block_params(e)[0], b.block_params(e)[1]);
            b.ins().call_indirect(sig, code, &[st]);
            b.ins().return_(&[]);
            b.seal_all_blocks();
            b.finalize(m.target_config());
        }
        m.define_function(id, &mut ctx).ok()?;
        m.finalize_definitions().ok()?;
        let p = m.get_finalized_function(id) as usize;
        // The module owns the trampoline's code memory.
        Box::leak(Box::new(m));
        Some(p)
    });
    // SAFETY: `p` is the entry of a finalized function with the signature
    // `Enter` describes.
    p.map(|p| unsafe { std::mem::transmute::<usize, Enter>(p) })
}

/// Compiled blocks kept before the code memory is dropped and rebuilt.
pub(crate) const JIT_MAX_BLOCKS: usize = 16384;

/// Every page slow: the table used when the fast path is off.
pub(crate) static ALL_SLOW: [u8; crate::bus::JIT_PAGES] = [0xFF; crate::bus::JIT_PAGES];

/// What a compiled block reads and writes besides guest memory.
#[repr(C)]
pub(crate) struct JitState {
    pub regs: *mut Registers,
    pub sram: *mut u8,
    pub pages: *const u8,
    pub bank: *mut u8,
    pub budget: u64,
    pub acc: u64,
    pub last_cycles: u64,
    pub last_pc: u32,
    pub ops: u32,
    pub core: *mut CortexM0Plus,
    pub bus: *mut Bus,
    pub cx: *mut Ctx,
    pub log: *mut CheckLog,
    pub blk: *const Block,
    pub upto: *mut Option<Upto>,
    pub check: bool,
    /// TIMERAWL and TIMERAWH may be read from `timer` below: the fast path
    /// is on and TIMER is out of reset. The bus reads them from
    /// `master_cycle`, which holds still through a `run_single` call.
    pub timer_ok: u32,
    pub timer: [u32; 2],
    /// Idle tracking compiled code does on its fast path: [`TRACK_READS`]
    /// and [`TRACK_STORES`].
    pub track: u32,
    /// `IdleTrack::raw` and its length: where tracked fast SRAM accesses
    /// are appended.
    pub raw: *mut u32,
    pub raw_len: *mut u32,
    /// How the last block run stopped: [`END_STOP`], [`END_STATIC`] or
    /// [`END_INTERP`].
    pub end: u32,
    /// `Blocks::link_epoch` in a chain; `u64::MAX`, which no link holds,
    /// where blocks must return after one run.
    pub epoch: u64,
    /// The link the last block left through and could not follow because
    /// its epoch is out of date, for the dispatcher to fill.
    pub site: *mut Link,
    /// Cycles, instructions and runs of the blocks that ran before the
    /// last one, each entered through a link.
    pub lcycles: u64,
    pub lops: u32,
    pub lruns: u32,
    /// Backward links may be followed: heads are visited and no snapshot
    /// is live, so a visit to a busy head only clears flags no later step
    /// reads before the next visit clears them again.
    pub back: u32,
    /// The core's busy-head table, `IdleSkip::busy`.
    pub busy: *const (u32, u64),
    /// `IdleTrack::exception`: a backward link is not followed while it is
    /// set, since the visit it skips would clear it.
    pub exc: *const bool,
    /// The master cycle at the start of the dispatcher's call; with
    /// `lcycles` and the exit's cycles it gives the master cycle of the
    /// exit's branch.
    pub now0: u64,
}

/// `JitState::end`: the block stopped on its budget or exit flag, or ends
/// in an instruction after which the scheduler has work.
pub(crate) const END_STOP: u32 = 0;
/// `JitState::end`: the block ran to a branch, a call or its last
/// instruction, or left through a conditional branch; nothing it did can
/// have made an exception pending.
pub(crate) const END_STATIC: u32 = 1;
/// `JitState::end`: the block ended in an executor instruction after which
/// another block may follow: BX, BLX, POP with PC, MOV and ADD to PC.
pub(crate) const END_INTERP: u32 = 2;

/// A direct way from one exit of a compiled block to the compiled block at
/// the exit's target, which is fixed. The exit calls `code` when the
/// link's epoch is the chain's, the budget left exceeds `need`, the
/// target's `Block::entry_need`, and the exit flag is clear: what the
/// dispatcher tests between two blocks, short of the pending-exception
/// test, which only an exit flag or an executor instruction can change.
/// A target before the exit's instruction is a loop head, and the link is
/// followed only when the visit the dispatcher would make there is a
/// no-op: `JitState::back` is set, the exception flag is clear and the
/// head is busy at the branch, as `is_busy_head` decides. The dispatcher
/// fills a link the first time it sees the exit followed by a compiled
/// block.
#[repr(C)]
pub(crate) struct Link {
    pub epoch: u64,
    pub code: usize,
    pub need: u64,
    /// The target lies before the exit's instruction.
    pub back: u32,
    /// The target's PC and its slot in the busy-head table.
    pub head: u32,
    pub slot: u64,
}

const BUSY_PC: i32 = offset_of!((u32, u64), 0) as i32;
const BUSY_UNTIL: i32 = offset_of!((u32, u64), 1) as i32;
const BUSY_SIZE: i64 = size_of::<(u32, u64)>() as i64;

/// The links of one emulator's compiled code. Compile threads take cells
/// from it; only the emulator thread reads or writes what a cell holds.
pub(crate) struct LinkArena {
    cells: Box<[core::cell::UnsafeCell<Link>]>,
    next: std::sync::atomic::AtomicUsize,
}

// SAFETY: `alloc` is atomic, and a cell's contents are touched only by the
// emulator thread, through compiled code and the dispatcher.
unsafe impl Sync for LinkArena {}
unsafe impl Send for LinkArena {}

impl LinkArena {
    pub fn new() -> std::sync::Arc<Self> {
        let cells = (0..4 * JIT_MAX_BLOCKS).map(|_| core::cell::UnsafeCell::new(Link { epoch: 0, code: 0, need: 0, back: 0, head: 0, slot: 0 })).collect();
        std::sync::Arc::new(Self { cells, next: std::sync::atomic::AtomicUsize::new(0) })
    }

    /// A cell no compiled code holds yet, or null when none is left.
    fn alloc(&self) -> *mut Link {
        let i = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.cells.get(i).map_or(std::ptr::null_mut(), |c| c.get())
    }

    /// Every cell is free again. The caller has dropped the code that
    /// held them and moved the link epoch on, so what they hold is out of
    /// date.
    pub fn reset(&self) {
        self.next.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `JitState::track`: fast loads are appended to the access buffer and
/// inline TIMER reads call [`h_track`], as watch-mode tracking classifies
/// every read.
pub(crate) const TRACK_READS: u32 = 1;
/// `JitState::track`: fast stores are appended to the access buffer, with
/// the word they overwrite.
pub(crate) const TRACK_STORES: u32 = 2;

impl JitState {
    /// Fills the TIMER and tracking fields from `bus` for a run with the
    /// fast path `fast`.
    pub fn set_mode(&mut self, bus: &Bus, fast: bool) {
        let (ok, t) = bus.jit_timer();
        self.timer_ok = (fast && ok) as u32;
        self.timer = [t as u32, (t >> 32) as u32];
        // Outside watch mode every SRAM and TIMER read is clean, so only
        // stores need the hook.
        self.track = if fast && bus.idle.on { TRACK_STORES | if bus.idle.watch { TRACK_READS } else { 0 } } else { 0 };
    }
}

// ---------------------------------------------------------------------------
// Helpers called from compiled code
// ---------------------------------------------------------------------------

/// Slow-path access. `kind` is the size in bytes, plus 8 for a store.
/// Returns the loaded value, zero-extended, and bit 32 set when the block
/// must end after this instruction.
unsafe extern "C" fn h_mem(st: *mut JitState, addr: u32, val: u32, kind: u32, ipc: u32) -> u64 {
    // SAFETY: `run_jit` fills every pointer from live exclusive borrows
    // that outlast the call, and no Rust reference to them is held while
    // compiled code runs.
    let st = unsafe { &mut *st };
    let (bus, cx, log) = unsafe { (&mut *st.bus, &mut *st.cx, &mut *st.log) };
    cx.exit = false;
    let write = kind & 8 != 0;
    let why = if st.pages == ALL_SLOW.as_ptr() {
        0
    } else if addr.wrapping_sub(0x2000_0000) < SRAM_SIZE as u32 {
        1
    } else {
        2
    };
    cx.slow_kind[2 * why + write as usize] += 1;
    let v = if st.check { mem::<true>(bus, cx, log, addr, val, kind, ipc) } else { mem::<false>(bus, cx, log, addr, val, kind, ipc) };
    if bus.idle.dirty {
        st.track = 0;
    }
    v as u64 | (cx.exit as u64) << 32
}

#[inline(always)]
fn mem<const C: bool>(bus: &mut Bus, cx: &mut Ctx, log: &mut CheckLog, addr: u32, val: u32, kind: u32, ipc: u32) -> u32 {
    type S = CortexM0Plus;
    match kind {
        1 => S::slow::<C>(bus, cx, log, addr, 1, None, ipc, |b, a, _| CoreBus::read8(b, a) as u32),
        2 => S::slow::<C>(bus, cx, log, addr, 2, None, ipc, |b, a, _| CoreBus::read16(b, a) as u32),
        4 => S::slow::<C>(bus, cx, log, addr, 4, None, ipc, |b, a, _| CoreBus::read32(b, a)),
        9 => S::slow::<C>(bus, cx, log, addr, 1, Some(val), ipc, |b, a, v| {
            CoreBus::write8(b, a, v as u8);
            0
        }),
        10 => S::slow::<C>(bus, cx, log, addr, 2, Some(val), ipc, |b, a, v| {
            CoreBus::write16(b, a, v as u16);
            0
        }),
        _ => S::slow::<C>(bus, cx, log, addr, 4, Some(val), ipc, |b, a, v| {
            CoreBus::write32(b, a, v);
            0
        }),
    }
}

/// Idle tracking for a fast-path access the bus does not see and compiled
/// code could not append to the access buffer, a TIMER read or an SRAM
/// access with the buffer full: the detector's part of the hook
/// [`CoreBus`] runs in front of the same access, which first classifies
/// what the buffer holds; the park check cannot hit on the fast path.
/// `kind` is as for [`h_mem`]. A store's hook runs before the store, so it
/// logs the value overwritten.
unsafe extern "C" fn h_track(st: *mut JitState, addr: u32, kind: u32) {
    // SAFETY: as in `h_mem`.
    let st = unsafe { &mut *st };
    let (bus, cx) = unsafe { (&mut *st.bus, &mut *st.cx) };
    cx.tracked += 1;
    if kind & 8 != 0 {
        bus.idle_classify_write(addr, kind & 7);
    } else {
        bus.idle_classify_read(addr);
    }
    // A dirty pass is dropped at the next loop head whatever it does
    // after, so the hooks stop here.
    if bus.idle.dirty {
        st.track = 0;
    }
}

/// An unaligned access: the fault the micro-op loop records.
unsafe extern "C" fn h_fault(st: *mut JitState) {
    // SAFETY: as in `h_mem`.
    unsafe { (*(*st).core).pending_fault = Some(Fault::Unaligned) };
}

/// Runs the instruction at `ipc` on the interpreter's executor, registers
/// and flags already written back: `hw` holds its first halfword and,
/// above it, the second of a wide one, which `wide` says it is. Returns
/// its cycles and bit 32 on a fault. `idx` is the op's place in its block,
/// which `JitState::blk` names in check mode only: a block entered through
/// a link runs under the first block's state.
unsafe extern "C" fn h_interp(st: *mut JitState, idx: u32, acc: u64, ipc: u32, hw: u32, wide: u32) -> u64 {
    // SAFETY: as in `h_mem`.
    let st = unsafe { &mut *st };
    let (core, bus) = unsafe { (&mut *st.core, &mut *st.bus) };
    if st.check && unsafe { (&*st.blk).ops[idx as usize].k } == K::InterpEnd {
        let io = unsafe { (*st.log).io.len() };
        unsafe { *st.upto = Some(Upto { n: idx as usize, regs: core.regs, pc: ipc, cycles: acc, io }) };
    }
    let len = if wide != 0 { 4 } else { 2 };
    core.current_instr_addr = ipc;
    core.regs.set_pc(ipc.wrapping_add(len));
    bus.set_active_pc(ipc);
    let c = if wide != 0 { core.execute_thumb32(hw as u16, (hw >> 16) as u16, bus) } else { core.execute_thumb16(hw as u16, bus) };
    c as u64 | (core.pending_fault.is_some() as u64) << 32
}

// ---------------------------------------------------------------------------
// Code generation
// ---------------------------------------------------------------------------

/// The code memory and compiler state for one emulator.
pub(crate) struct Jit {
    module: JITModule,
    ctx: Context,
    fctx: FunctionBuilderContext,
    sig_mem: Signature,
    sig_interp: Signature,
    sig_fault: Signature,
    sig_track: Signature,
    sig_ret: Signature,
    /// Blocks compiled into this module.
    pub compiled: usize,
    /// `/tmp/perf-PID.map` when `PICOEM_JIT_PERFMAP` is set, so `perf
    /// report` names compiled blocks.
    perf_map: Option<std::fs::File>,
    /// Entry PC of the block whose IR and host code are printed, from
    /// `PICOEM_JIT_DUMP`.
    dump_pc: Option<u32>,
}

// SAFETY: the module owns its code memory and holds no thread-bound state;
// the emulator using it is moved between threads, never shared.
unsafe impl Send for Jit {}

impl Jit {
    /// `async_compile`: compiles run on the worker thread, off the
    /// emulator's path, so the optimiser's cost is not paid in run time.
    pub fn new(async_compile: bool) -> Option<Self> {
        enter()?;
        // On the emulator thread the optimiser doubles the compile time for
        // little gain, so it is off there; on the worker thread its cost is
        // off the emulator's path and the code is about 5% faster.
        // `PICOEM_JIT_OPT=speed` or `none` sets it either way, `fast` picks
        // the single-pass register allocator.
        let opt = std::env::var("PICOEM_JIT_OPT").unwrap_or_default();
        let level = if opt.contains("speed") || (async_compile && !opt.contains("none")) { "speed" } else { "none" };
        let module = module(level, opt.contains("fast"))?;
        let ptr = module.target_config().pointer_type();
        let mut sig_mem = module.make_signature();
        for t in [ptr, I32, I32, I32, I32] {
            sig_mem.params.push(AbiParam::new(t));
        }
        sig_mem.returns.push(AbiParam::new(I64));
        let mut sig_interp = module.make_signature();
        for t in [ptr, I32, I64, I32, I32, I32] {
            sig_interp.params.push(AbiParam::new(t));
        }
        sig_interp.returns.push(AbiParam::new(I64));
        let mut sig_fault = module.make_signature();
        sig_fault.params.push(AbiParam::new(ptr));
        let mut sig_track = module.make_signature();
        for t in [ptr, I32, I32] {
            sig_track.params.push(AbiParam::new(t));
        }
        let mut sig_ret = module.make_signature();
        for t in [ptr, I32, I32, I32] {
            sig_ret.params.push(AbiParam::new(t));
        }
        sig_ret.returns.push(AbiParam::new(I64));
        let ctx = module.make_context();
        let dump_pc = std::env::var("PICOEM_JIT_DUMP").ok().and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok());
        let perf_map = std::env::var_os("PICOEM_JIT_PERFMAP").and_then(|_| {
            std::fs::OpenOptions::new().create(true).append(true).open(format!("/tmp/perf-{}.map", std::process::id())).ok()
        });
        Some(Self { module, ctx, fctx: FunctionBuilderContext::new(), sig_mem, sig_interp, sig_fault, sig_track, sig_ret, compiled: 0, perf_map, dump_pc })
    }

    /// Compiles `blk`; `core0` adds core 0's bank-touch record to fast
    /// SRAM accesses, as [`Bus::jit_sram`] does.
    pub fn compile(&mut self, blk: &Block, core0: bool, links: &LinkArena) -> Option<JitFn> {
        let tc = self.module.target_config();
        let ptr = tc.pointer_type();
        self.module.clear_context(&mut self.ctx);
        self.ctx.func.signature.call_conv = CallConv::Tail;
        self.ctx.func.signature.params.push(AbiParam::new(ptr));
        let id = self.module.declare_anonymous_function(&self.ctx.func.signature).ok()?;
        let own = self.ctx.func.signature.clone();
        {
            let mut b = FunctionBuilder::new(&mut self.ctx.func, &mut self.fctx);
            let sigs = [
                b.import_signature(self.sig_mem.clone()),
                b.import_signature(self.sig_interp.clone()),
                b.import_signature(self.sig_fault.clone()),
                b.import_signature(self.sig_track.clone()),
                b.import_signature(own),
                b.import_signature(self.sig_ret.clone()),
            ];
            Tr::emit(&mut b, blk, core0, ptr, sigs, links);
            b.seal_all_blocks();
            b.finalize(tc);
        }
        let dump = self.dump_pc == Some(blk.pc);
        if dump {
            self.ctx.set_disasm(true);
            eprintln!("jit ir {:08x}:\n{}", blk.pc, self.ctx.func.display());
        }
        self.module.define_function(id, &mut self.ctx).ok()?;
        if dump && let Some(v) = self.ctx.compiled_code().and_then(|c| c.vcode.as_ref()) {
            eprintln!("jit code {:08x}:\n{v}", blk.pc);
        }
        let size = self.ctx.compiled_code().map_or(0, |c| c.code_info().total_size);
        self.module.clear_context(&mut self.ctx);
        self.module.finalize_definitions().ok()?;
        self.compiled += 1;
        let p = self.module.get_finalized_function(id);
        if let Some(f) = self.perf_map.as_mut() {
            use std::io::Write;
            let _ = writeln!(f, "{:x} {:x} jit_block_{:08x}", p as usize, size, blk.pc);
        }
        JitFn::new(p as usize)
    }
}

/// A compile the worker finished: the block's cache slot and id, and its
/// code, `None` when it did not compile.
pub(crate) struct Done {
    pub core: usize,
    pub slot: usize,
    pub id: u64,
    pub code: Option<JitFn>,
    epoch: u32,
}

enum Req {
    Compile { core: usize, slot: usize, blk: Block, core0: bool, epoch: u32, links: std::sync::Arc<LinkArena> },
    /// Drop the code memory and start a new one.
    Reset,
}

/// Threads that each own a [`Jit`] and compile the blocks sent to them, in
/// order. The emulator thread installs each result into the block it was
/// asked for, if that block is still in its slot.
pub(crate) struct Worker {
    txs: Vec<std::sync::mpsc::Sender<Req>>,
    rx: std::sync::mpsc::Receiver<Done>,
    /// The thread the next compile goes to.
    next: usize,
    /// Compiles sent and not yet collected.
    pub pending: usize,
    /// Compiles sent into the current code memories.
    pub sent: usize,
    /// Bumped by each reset; results from an older code memory are dropped
    /// unread, since that memory is gone.
    epoch: u32,
}

/// Compile threads per emulator. A block waits behind the ones asked
/// before it, about a millisecond each, and runs on the micro-op loop
/// until its turn; two threads halve that wait.
const WORKERS: usize = 2;

impl Worker {
    pub fn spawn() -> Self {
        let (wtx, rx) = std::sync::mpsc::channel::<Done>();
        let mut txs = Vec::new();
        for k in 0..WORKERS {
            let (tx, wrx) = std::sync::mpsc::channel::<Req>();
            let wtx = wtx.clone();
            let run = move || {
                let mut jit: Option<Jit> = None;
                let mut none = false;
                while let Ok(req) = wrx.recv() {
                    match req {
                        Req::Reset => jit = None,
                        Req::Compile { core, slot, blk, core0, epoch, links } => {
                            if jit.is_none() && !none {
                                jit = Jit::new(true);
                                none = jit.is_none();
                            }
                            let code = jit.as_mut().and_then(|j| j.compile(&blk, core0, &links));
                            if wtx.send(Done { core, slot, id: blk.id, code, epoch }).is_err() {
                                break;
                            }
                        }
                    }
                }
            };
            // Without the thread its compiles never arrive, and the blocks
            // stay on the micro-op loop.
            if std::thread::Builder::new().name(format!("picoem-jit{k}")).spawn(run).is_ok() {
                txs.push(tx);
            }
        }
        Self { txs, rx, next: 0, pending: 0, sent: 0, epoch: 0 }
    }

    pub fn send(&mut self, core: usize, slot: usize, blk: Block, core0: bool, links: std::sync::Arc<LinkArena>) {
        if self.txs.is_empty() {
            return;
        }
        self.next = (self.next + 1) % self.txs.len();
        if self.txs[self.next].send(Req::Compile { core, slot, blk, core0, epoch: self.epoch, links }).is_ok() {
            self.pending += 1;
            self.sent += 1;
        }
    }

    /// Ends the current code memories. The caller has dropped every
    /// pointer into them.
    pub fn reset(&mut self) {
        for tx in &self.txs {
            let _ = tx.send(Req::Reset);
        }
        self.epoch = self.epoch.wrapping_add(1);
        self.sent = 0;
    }

    /// The next finished compile of the current code memories, if any.
    pub fn poll(&mut self) -> Option<Done> {
        while let Ok(d) = self.rx.try_recv() {
            self.pending -= 1;
            if d.epoch == self.epoch {
                return Some(d);
            }
        }
        None
    }
}

const fn st_off(o: usize) -> i32 {
    o as i32
}

/// Registers an op reads and writes, as bit masks over r0 to r14, and
/// whether it reads or writes the flags.
fn uses(op: &Op) -> (u16, u16, bool) {
    let (d, n, m) = (1u16 << (op.d & 15), 1u16 << (op.n & 15), 1u16 << (op.m & 15));
    let list = (op.imm & 0x7FFF) as u16;
    let (r, w, f) = match op.k {
        K::LslI | K::LsrI | K::AsrI => (m, d, true),
        K::AddR | K::SubR => (n | m, d, true),
        K::AddI | K::SubI => (n, d, true),
        K::MovI => (0, d, true),
        K::CmpI => (n, 0, true),
        K::And | K::Eor | K::Orr | K::Bic | K::Mul | K::Adc | K::Sbc | K::LslR | K::LsrR | K::AsrR | K::Ror => (d | m, d, true),
        K::Mvn | K::Neg => (m, d, true),
        K::Tst | K::Cmn => (d | m, 0, true),
        K::CmpR | K::CmpHi => (n | m, 0, true),
        K::AddHi => (d | m, d, false),
        K::MovHi | K::Sxth | K::Sxtb | K::Uxth | K::Uxtb | K::Rev | K::Rev16 | K::Revsh => (m, d, false),
        K::MovK | K::LdrK => (0, d, false),
        K::AddSpK => (1 << 13, d, false),
        K::AddSp | K::SubSp => (1 << 13, 1 << 13, false),
        K::StrR | K::StrhR | K::StrbR => (d | n | m, 0, false),
        K::LdrR | K::LdrhR | K::LdrbR | K::LdrsbR | K::LdrshR => (n | m, d, false),
        K::StrI | K::StrbI | K::StrhI => (d | n, 0, false),
        K::LdrI | K::LdrbI | K::LdrhI => (n, d, false),
        K::Push => (list | 1 << 13, 1 << 13, false),
        K::Pop => (1 << 13, list | 1 << 13, false),
        K::Stm => (list | n, n, false),
        K::Ldm => (n, list | n, false),
        K::BCond => (0, 0, true),
        K::Bl => (0, 1 << 14, false),
        K::B | K::Nop | K::Interp | K::InterpEnd => (0, 0, false),
    };
    (r & 0x7FFF, w & 0x7FFF, f)
}

/// One block's translation.
struct Tr<'a, 'b> {
    b: &'a mut FunctionBuilder<'b>,
    ptr: Type,
    st: Value,
    regs: Value,
    core0: bool,
    sigs: [SigRef; 6],
    r: [Variable; 15],
    /// N, Z, C, V as 0 or 1.
    f: [Variable; 4],
    acc: Variable,
    ex: Variable,
    /// Registers whose variable is newer than the register file.
    dirty: u16,
    /// Flags, as [`FN`] to [`FV`] bits, whose variable is newer than xPSR.
    fdirty: u8,
    /// Registers and flags a helper call inside the current op reloads
    /// besides the dirty ones: what the op or a later op reads.
    cur: (u16, u8),
    /// For a last op whose target is known only at run time, a [`Ret`]:
    /// how the block ended, the exit's link and its target, which
    /// [`Tr::ret`] sets on each path.
    dend: Variable,
    dcell: Variable,
    dtpc: Variable,
    /// The link of the [`Ret`] op being emitted.
    ret_cell: usize,
    /// The op being emitted, for exits from inside it.
    xc: Option<XCtx>,
    /// The op makes one access and nothing after it but the load's
    /// register write: its slow path finishes the op and exits when the
    /// exit flag comes back set, so the exit flag stays clear.
    single: bool,
    /// Where a single access's load lands: the register, and 8 or 16 to
    /// sign-extend from that width.
    dest: Option<(u8, u8)>,
    /// `JitState::track`, reloaded after each helper call.
    trk: Variable,
}

/// The op being emitted: what an exit from inside it passes on.
#[derive(Clone, Copy)]
struct XCtx {
    op: Op,
    i: usize,
    ipc: u32,
    before: Value,
    exit: cranelift_codegen::ir::Block,
}

/// Ops that make one memory access, which lands last.
fn single_access(op: &Op) -> bool {
    matches!(
        op.k,
        K::LdrK
            | K::LdrI
            | K::LdrR
            | K::LdrhI
            | K::LdrhR
            | K::LdrshR
            | K::LdrbI
            | K::LdrbR
            | K::LdrsbR
            | K::StrI
            | K::StrR
            | K::StrhI
            | K::StrhR
            | K::StrbI
            | K::StrbR
    )
}

/// A last op compiled code runs itself when its target is a plain Thumb
/// address, and leaves to the executor otherwise: an exception return, or
/// the fault an even target raises.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ret {
    /// BX or BLX through a register other than PC; `link` for BLX.
    Bx { rm: u8, link: bool },
    /// POP with PC; `list` holds the low registers.
    Pop { list: u8 },
}

fn ret_kind(op: &Op) -> Option<Ret> {
    if op.k != K::InterpEnd || op.m != 0 {
        return None;
    }
    let hw = op.hw0;
    if hw & 0xFF07 == 0x4700 && (hw >> 3) & 0xF != 15 {
        return Some(Ret::Bx { rm: ((hw >> 3) & 0xF) as u8, link: hw & 0x80 != 0 });
    }
    if hw >> 8 == 0xBD {
        return Some(Ret::Pop { list: hw as u8 });
    }
    None
}

/// The rest of POP with PC once the words are loaded and SP moved, for a
/// popped value [`Ret`] leaves to the executor: as the executor finishes
/// the instruction. Returns its cycles, and bit 32 when it faulted.
unsafe extern "C" fn h_pop_pc(st: *mut JitState, val: u32, ipc: u32, count: u32) -> u64 {
    // SAFETY: as in `h_mem`.
    let st = unsafe { &mut *st };
    let (core, bus) = unsafe { (&mut *st.core, &mut *st.bus) };
    core.current_instr_addr = ipc;
    core.regs.set_pc(ipc.wrapping_add(2));
    bus.set_active_pc(ipc);
    let c = if core.regs.in_handler_mode() && CortexM0Plus::is_exc_return(val) {
        if st.check {
            // The sandbox check mode replays a block on takes no
            // exception, and the words are popped already: nothing of
            // this run is compared.
            unsafe { *st.upto = Some(Upto { n: 0, regs: core.regs, pc: ipc, cycles: 0, io: 0 }) };
        }
        core.exit_exception(val, bus);
        1 + count + 3
    } else if val & 1 == 0 {
        core.pending_fault = Some(Fault::InvalidEpsr);
        1 + count
    } else {
        core.regs.set_pc(val & !1);
        1 + count + 3
    };
    c as u64 | (core.pending_fault.is_some() as u64) << 32
}

const FN: u8 = 1;
const FZ: u8 = 2;
const FC: u8 = 4;
const FV: u8 = 8;
/// xPSR bit of each flag, in `Tr::f` order.
const FBIT: [i64; 4] = [31, 30, 29, 28];

/// An op that runs on the interpreter's executor, which reads and writes
/// the register file: every variable is stored before it and stale after.
fn barrier(op: &Op) -> bool {
    matches!(op.k, K::Interp | K::InterpEnd) && !(op.k == K::Interp && op.hw0 == 0xB672)
}

/// Flags a branch on `cond` reads.
fn cond_flags(cond: u8) -> u8 {
    match cond {
        0 | 1 => FZ,
        2 | 3 => FC,
        4 | 5 => FN,
        6 | 7 => FV,
        8 | 9 => FC | FZ,
        10 | 11 => FN | FV,
        _ => FN | FV | FZ,
    }
}

/// For liveness: the registers and flags `op` reads from variables, and
/// those it writes on every path through it. A register a memory op
/// writes counts as read, since a fault leaves the old value in place.
fn rw(op: &Op) -> ((u16, u16), (u8, u8)) {
    let (r, w, _) = uses(op);
    let regs = match op.k {
        K::LdrK
        | K::StrR
        | K::StrhR
        | K::StrbR
        | K::LdrsbR
        | K::LdrR
        | K::LdrhR
        | K::LdrbR
        | K::LdrshR
        | K::StrI
        | K::LdrI
        | K::StrbI
        | K::LdrbI
        | K::StrhI
        | K::LdrhI
        | K::Push
        | K::Pop
        | K::Stm
        | K::Ldm => (r | w, 0),
        _ => (r, w),
    };
    let flags = match op.k {
        K::LslI => (0, if op.imm != 0 { FN | FZ | FC } else { FN | FZ }),
        K::LsrI | K::AsrI => (0, FN | FZ | FC),
        K::AddR | K::SubR | K::AddI | K::SubI | K::CmpI | K::CmpR | K::CmpHi | K::Cmn | K::Neg => (0, 15),
        K::Adc | K::Sbc => (FC, 15),
        K::MovI | K::And | K::Eor | K::Orr | K::Bic | K::Mul | K::Tst | K::Mvn => (0, FN | FZ),
        K::LslR | K::LsrR | K::AsrR | K::Ror => (FC, FN | FZ),
        K::BCond => (cond_flags(op.m), 0),
        _ => (0, 0),
    };
    (regs, flags)
}

/// For each op, the registers and flags read from variables after it
/// before they are written; the last entry is for the block's entry.
fn liveness(ops: &[Op]) -> Vec<(u16, u8)> {
    let mut out = vec![(0u16, 0u8); ops.len() + 1];
    let (mut lr, mut lf) = (0u16, 0u8);
    for (i, op) in ops.iter().enumerate().rev() {
        out[i] = (lr, lf);
        if barrier(op) {
            (lr, lf) = (0, 0);
        } else {
            let ((r, w), (fr, fw)) = rw(op);
            lr = (lr & !w) | r;
            lf = (lf & !fw) | fr;
        }
    }
    out[ops.len()] = (lr, lf);
    out
}

const MF: MemFlagsData = MemFlagsData::trusted();
const RO: i32 = offset_of!(Registers, r) as i32;
const XO: i32 = offset_of!(Registers, xpsr) as i32;

impl Tr<'_, '_> {
    fn emit(b: &mut FunctionBuilder<'_>, blk: &Block, core0: bool, ptr: Type, sigs: [SigRef; 6], links: &LinkArena) {
        let live = liveness(&blk.ops);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let st = b.block_params(entry)[0];
        let ld = |b: &mut FunctionBuilder<'_>, t: Type, o: usize| b.ins().load(t, MF, st, st_off(o));
        let regs = ld(b, ptr, offset_of!(JitState, regs));
        let r = core::array::from_fn(|_| b.declare_var(I32));
        let f = core::array::from_fn(|_| b.declare_var(I8));
        let acc = b.declare_var(I64);
        let ex = b.declare_var(I8);
        let (dend, dcell, dtpc) = (b.declare_var(I32), b.declare_var(ptr), b.declare_var(I32));
        let trk = b.declare_var(I32);
        let tv = ld(b, I32, offset_of!(JitState, track));
        b.def_var(trk, tv);
        let mut t = Tr {
            b,
            ptr,
            st,
            regs,
            core0,
            sigs,
            r,
            f,
            acc,
            ex,
            dirty: 0,
            fdirty: 0,
            cur: (0, 0),
            dend,
            dcell,
            dtpc,
            ret_cell: 0,
            xc: None,
            single: false,
            dest: None,
            trk,
        };
        let (lr, lf) = live[blk.ops.len()];
        t.reload(lr, lf);
        let z64 = t.b.ins().iconst(I64, 0);
        t.b.def_var(t.acc, z64);

        let exit = t.b.create_block();
        for ty in [I64, I32, I64, I32, I32, ptr, I32] {
            t.b.append_block_param(exit, ty);
        }
        // The link of an exit whose target is fixed; null when the cells
        // are used up.
        let link = |t: &mut Tr<'_, '_>, _target: u32, _from: u32| {
            let cell = links.alloc();
            t.b.ins().iconst(ptr, cell as usize as i64)
        };
        // The caller starts the block with more budget than the plain ops
        // before the first checkpoint take. After each checkpoint the block
        // exits on the exit flag, or when the plain ops up to the next
        // checkpoint could reach the budget: no op after which the
        // interpreter would stop runs unchecked, and stopping early leaves
        // the rest to the caller.
        let runs = super::plain_runs(&blk.ops);
        let z8 = t.b.ins().iconst(I8, 0);
        t.b.def_var(t.ex, z8);
        let n = blk.ops.len();
        for (i, op) in blk.ops.iter().enumerate() {
            let ipc = blk.pc.wrapping_add(op.off as u32);
            let before = t.b.use_var(t.acc);
            let ((r, w), (fr, _)) = rw(op);
            t.cur = (live[i].0 | r | w, live[i].1 | fr);
            if i + 1 == n && ret_kind(op).is_some() {
                t.ret_cell = links.alloc() as usize;
            }
            t.xc = Some(XCtx { op: *op, i, ipc, before, exit });
            t.single = single_access(op);
            let c = t.op(op, i as u32, ipc, before);
            t.single = false;
            if barrier(op) {
                // The executor ran on the register file: nothing is dirty,
                // and what later ops read comes from it again.
                t.dirty = 0;
                t.fdirty = 0;
                t.reload(live[i].0, live[i].1);
            }
            let acc = t.b.ins().iadd(before, c);
            t.b.def_var(t.acc, acc);
            let last = i + 1 == n;
            if last {
                let out = t.b.create_block();
                t.b.ins().jump(out, &[]);
                t.b.switch_to_block(out);
                let stat = |t: &mut Tr<'_, '_>, cell: Value, tpc: u32| (t.k32(END_STATIC), cell, t.k32(tpc));
                let (end, cell, tpc) = match op.k {
                    _ if ret_kind(op).is_some() => (t.b.use_var(t.dend), t.b.use_var(t.dcell), t.b.use_var(t.dtpc)),
                    K::InterpEnd => {
                        let end = t.k32(if blk.chain { END_INTERP } else { END_STOP });
                        let none = t.b.ins().iconst(ptr, 0);
                        let z = t.k32(0);
                        (end, none, z)
                    }
                    K::B | K::Bl => {
                        let cell = link(&mut t, op.imm, ipc);
                        stat(&mut t, cell, op.imm)
                    }
                    K::BCond => {
                        let taken = t.cond(op.m);
                        let a = link(&mut t, op.imm, ipc);
                        let f = link(&mut t, ipc.wrapping_add(2), ipc);
                        let cell = t.b.ins().select(taken, a, f);
                        let ta = t.k32(op.imm);
                        let tf = t.k32(ipc.wrapping_add(2));
                        let tpc = t.b.ins().select(taken, ta, tf);
                        (t.k32(END_STATIC), cell, tpc)
                    }
                    _ => {
                        let next = ipc.wrapping_add(op.len());
                        let cell = link(&mut t, next, ipc);
                        stat(&mut t, cell, next)
                    }
                };
                t.emit_exit(op, i, ipc, acc, c, exit, end, cell, tpc);
            } else if op.k == K::BCond {
                // The block follows one edge; the other one leaves it.
                let follows_taken = op.imm == blk.pc.wrapping_add(blk.ops[i + 1].off as u32);
                let taken = t.cond(op.m);
                let leave = if follows_taken { t.b.ins().bxor_imm_u(taken, 1) } else { taken };
                let out = t.b.create_block();
                let next = t.b.create_block();
                t.b.ins().brif(leave, out, &[], next, &[]);
                t.b.switch_to_block(out);
                let target = if follows_taken { ipc.wrapping_add(2) } else { op.imm };
                let cell = link(&mut t, target, ipc);
                let (end, tpc) = (t.k32(END_STATIC), t.k32(target));
                t.emit_exit(op, i, ipc, acc, c, exit, end, cell, tpc);
                t.b.switch_to_block(next);
            } else if super::plain_cycles(op).is_none() {
                t.checkpoint(op, i, ipc, acc, c, exit, runs[i + 1], !single_access(op));
            }
        }

        t.b.switch_to_block(exit);
        let p: Vec<Value> = t.b.block_params(exit).to_vec();
        let so = |o: usize| st_off(o);
        t.b.ins().store(MF, p[0], st, so(offset_of!(JitState, acc)));
        t.b.ins().store(MF, p[1], st, so(offset_of!(JitState, ops)));
        t.b.ins().store(MF, p[2], st, so(offset_of!(JitState, last_cycles)));
        t.b.ins().store(MF, p[3], st, so(offset_of!(JitState, last_pc)));
        t.b.ins().store(MF, p[4], st, so(offset_of!(JitState, end)));
        // Follow the exit's link, as [`Link`] describes.
        let (acc, ops, cell, tpc) = (p[0], p[1], p[5], p[6]);
        let [ret, linked, fresh, miss, go, bk, room_test] = core::array::from_fn(|_| t.b.create_block());
        let e = t.b.use_var(t.ex);
        let e = t.b.ins().uextend(ptr, e);
        let has = t.b.ins().icmp_imm_u(IntCC::NotEqual, cell, 0);
        let clear = t.b.ins().icmp_imm_u(IntCC::Equal, e, 0);
        let both = t.b.ins().band(has, clear);
        t.b.ins().brif(both, linked, &[], ret, &[]);
        t.b.switch_to_block(linked);
        let ce = t.b.ins().load(I64, MF, cell, offset_of!(Link, epoch) as i32);
        let se = t.b.ins().load(I64, MF, st, so(offset_of!(JitState, epoch)));
        let same = t.b.ins().icmp(IntCC::Equal, ce, se);
        let hd = t.b.ins().load(I32, MF, cell, offset_of!(Link, head) as i32);
        let to = t.b.ins().icmp(IntCC::Equal, hd, tpc);
        let same = t.b.ins().band(same, to);
        t.b.ins().brif(same, fresh, &[], miss, &[]);
        t.b.switch_to_block(miss);
        t.b.set_cold_block(miss);
        t.b.ins().store(MF, cell, st, so(offset_of!(JitState, site)));
        t.b.ins().jump(ret, &[]);
        t.b.switch_to_block(fresh);
        let back = t.b.ins().load(I32, MF, cell, offset_of!(Link, back) as i32);
        t.b.ins().brif(back, bk, &[], room_test, &[]);
        // A loop head: follow only where the visit is a no-op.
        t.b.switch_to_block(bk);
        let ok = t.b.ins().load(I32, MF, st, so(offset_of!(JitState, back)));
        let exc = t.b.ins().load(ptr, MF, st, so(offset_of!(JitState, exc)));
        let exc = t.b.ins().load(I8, MF, exc, 0);
        let exc = t.b.ins().icmp_imm_u(IntCC::Equal, exc, 0);
        let ok = t.b.ins().icmp_imm_u(IntCC::NotEqual, ok, 0);
        let ok = t.b.ins().band(ok, exc);
        let tab = t.b.ins().load(ptr, MF, st, so(offset_of!(JitState, busy)));
        let slot = t.b.ins().load(I64, MF, cell, offset_of!(Link, slot) as i32);
        let slot = t.b.ins().imul_imm_u(slot, BUSY_SIZE);
        let e = t.b.ins().iadd(tab, slot);
        let hp = t.b.ins().load(I32, MF, e, BUSY_PC);
        let head = t.b.ins().load(I32, MF, cell, offset_of!(Link, head) as i32);
        let hit = t.b.ins().icmp(IntCC::Equal, hp, head);
        let until = t.b.ins().load(I64, MF, e, BUSY_UNTIL);
        let now = t.b.ins().load(I64, MF, st, so(offset_of!(JitState, now0)));
        let lc = t.b.ins().load(I64, MF, st, so(offset_of!(JitState, lcycles)));
        let now = t.b.ins().iadd(now, lc);
        let now = t.b.ins().iadd(now, acc);
        let now = t.b.ins().isub(now, p[2]);
        let live = t.b.ins().icmp(IntCC::UnsignedGreaterThan, until, now);
        let hit = t.b.ins().band(hit, live);
        let ok = t.b.ins().band(ok, hit);
        t.b.ins().brif(ok, room_test, &[], ret, &[]);
        t.b.switch_to_block(room_test);
        let budget = t.field(I64, offset_of!(JitState, budget));
        let rem = t.b.ins().isub(budget, acc);
        let need = t.b.ins().load(I64, MF, cell, offset_of!(Link, need) as i32);
        let room = t.b.ins().icmp(IntCC::SignedGreaterThan, rem, need);
        t.b.ins().brif(room, go, &[], ret, &[]);
        t.b.switch_to_block(go);
        t.b.ins().store(MF, rem, st, so(offset_of!(JitState, budget)));
        let lc = t.b.ins().load(I64, MF, st, so(offset_of!(JitState, lcycles)));
        let lc = t.b.ins().iadd(lc, acc);
        t.b.ins().store(MF, lc, st, so(offset_of!(JitState, lcycles)));
        let lo = t.b.ins().load(I32, MF, st, so(offset_of!(JitState, lops)));
        let lo = t.b.ins().iadd(lo, ops);
        t.b.ins().store(MF, lo, st, so(offset_of!(JitState, lops)));
        let lr = t.b.ins().load(I32, MF, st, so(offset_of!(JitState, lruns)));
        let lr = t.b.ins().iadd_imm_s(lr, 1);
        t.b.ins().store(MF, lr, st, so(offset_of!(JitState, lruns)));
        let code = t.b.ins().load(ptr, MF, cell, offset_of!(Link, code) as i32);
        t.b.ins().return_call_indirect(sigs[4], code, &[st]);
        t.b.switch_to_block(ret);
        t.b.ins().return_(&[]);
    }

    /// After op `i`, which is not the last: exits when the plain ops up to
    /// the next checkpoint, `run` cycles, could reach the budget, or with
    /// `ex` when the exit flag is set.
    #[allow(clippy::too_many_arguments)]
    fn checkpoint(&mut self, op: &Op, i: usize, ipc: u32, acc: Value, c: Value, exit: cranelift_codegen::ir::Block, run: u64, ex: bool) {
        let out = self.b.create_block();
        let next = self.b.create_block();
        self.b.set_cold_block(out);
        let need = self.b.ins().iadd_imm_s(acc, run as i64);
        let budget = self.field(I64, offset_of!(JitState, budget));
        let over = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, need, budget);
        let any = if ex {
            let e = self.b.use_var(self.ex);
            self.b.ins().bor(over, e)
        } else {
            over
        };
        self.b.ins().brif(any, out, &[], next, &[]);
        self.b.switch_to_block(out);
        let none = self.b.ins().iconst(self.ptr, 0);
        let (end, z) = (self.k32(END_STOP), self.k32(0));
        self.emit_exit(op, i, ipc, acc, c, exit, end, none, z);
        self.b.switch_to_block(next);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_exit(&mut self, op: &Op, i: usize, ipc: u32, acc: Value, c: Value, exit: cranelift_codegen::ir::Block, end: Value, cell: Value, tpc: Value) {
        self.writeback();
        if !op.k.ends_block() {
            let pc = self.b.ins().iconst(I32, ipc.wrapping_add(op.len()) as i64);
            self.b.ins().store(MF, pc, self.regs, RO + 60);
        }
        let ops = self.b.ins().iconst(I32, i as i64 + 1);
        let ipcv = self.b.ins().iconst(I32, ipc as i64);
        self.b.ins().jump(exit, &[acc.into(), ops.into(), c.into(), ipcv.into(), end.into(), cell.into(), tpc.into()]);
    }

    /// Loads registers `regs` and flags `flags` from the register file
    /// into their variables.
    fn reload(&mut self, regs: u16, flags: u8) {
        for k in 0..15 {
            if regs & (1 << k) != 0 {
                let v = self.b.ins().load(I32, MF, self.regs, RO + 4 * k as i32);
                self.b.def_var(self.r[k], v);
            }
        }
        if flags != 0 {
            let x = self.b.ins().load(I32, MF, self.regs, XO);
            for j in 0..4 {
                if flags & (1 << j) != 0 {
                    let s = self.b.ins().ushr_imm_u(x, FBIT[j]);
                    let s = self.b.ins().band_imm_u(s, 1);
                    let s = self.b.ins().ireduce(I8, s);
                    self.b.def_var(self.f[j], s);
                }
            }
        }
    }

    /// Stores the dirty registers and flags to the register file. They
    /// stay dirty: the caller is on one path of several, or leaves.
    fn writeback(&mut self) {
        for k in 0..15 {
            if self.dirty & (1 << k) != 0 {
                let v = self.b.use_var(self.r[k]);
                self.b.ins().store(MF, v, self.regs, RO + 4 * k as i32);
            }
        }
        if self.fdirty != 0 {
            let mut keep = 0xFFFF_FFFFu32;
            for j in 0..4 {
                if self.fdirty & (1 << j) != 0 {
                    keep &= !(1u32 << FBIT[j]);
                }
            }
            let x = self.b.ins().load(I32, MF, self.regs, XO);
            let mut x = self.b.ins().band_imm_u(x, keep as i64);
            for j in 0..4 {
                if self.fdirty & (1 << j) != 0 {
                    let f = self.b.use_var(self.f[j]);
                    let f = self.b.ins().uextend(I32, f);
                    let f = self.b.ins().ishl_imm_u(f, FBIT[j]);
                    x = self.b.ins().bor(x, f);
                }
            }
            self.b.ins().store(MF, x, self.regs, XO);
        }
    }

    /// Around a helper call on a side path: before it, [`Self::writeback`];
    /// after it this, which reloads what was stored and what is read
    /// later, so no register or flag variable is live across the call.
    /// A field of the state, loaded where it is used so that no value
    /// lives across the helper calls on the slow paths.
    fn field(&mut self, t: Type, o: usize) -> Value {
        self.b.ins().load(t, MF, self.st, o as i32)
    }

    fn reload_side(&mut self) {
        self.reload(self.dirty | self.cur.0, self.fdirty | self.cur.1);
        let tv = self.b.ins().load(I32, MF, self.st, offset_of!(JitState, track) as i32);
        self.b.def_var(self.trk, tv);
    }

    /// Leaves the block right after the current op, which made `c` cycles
    /// in all.
    fn exit_after(&mut self, c: u64) {
        let x = self.xc.expect("an op is being emitted");
        let acc = self.b.ins().iadd_imm_s(x.before, c as i64);
        let cv = self.k64(c);
        let none = self.b.ins().iconst(self.ptr, 0);
        let (end, z) = (self.k32(END_STOP), self.k32(0));
        self.emit_exit(&x.op, x.i, x.ipc, acc, cv, x.exit, end, none, z);
    }

    /// A loaded value on one path of a single access: written to its
    /// register, sign-extended as `dest` says.
    fn land(&mut self, v: Value) {
        if let Some((d, ext)) = self.dest {
            let v = match ext {
                8 => {
                    let h = self.b.ins().ireduce(I8, v);
                    self.b.ins().sextend(I32, h)
                }
                16 => {
                    let h = self.b.ins().ireduce(I16, v);
                    self.b.ins().sextend(I32, h)
                }
                _ => v,
            };
            self.set(d, v);
        }
    }

    /// After a single access's slow path: exits when the helper asked for
    /// it, else goes on to `join`.
    fn exit_if(&mut self, e: Value, join: cranelift_codegen::ir::Block, args: &[cranelift_codegen::ir::BlockArg]) {
        let out = self.b.create_block();
        self.b.set_cold_block(out);
        self.b.ins().brif(e, out, &[], join, args);
        self.b.switch_to_block(out);
        self.exit_after(2);
    }

    fn get(&mut self, k: u8) -> Value {
        self.b.use_var(self.r[(k & 15) as usize])
    }

    fn set(&mut self, k: u8, v: Value) {
        self.dirty |= 1 << (k & 15);
        self.b.def_var(self.r[(k & 15) as usize], v);
    }

    fn k32(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }

    fn k64(&mut self, v: u64) -> Value {
        self.b.ins().iconst(I64, v as i64)
    }

    fn set_nz(&mut self, res: Value) {
        let n = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, res, 0);
        let z = self.b.ins().icmp_imm_s(IntCC::Equal, res, 0);
        self.b.def_var(self.f[0], n);
        self.b.def_var(self.f[1], z);
        self.fdirty |= FN | FZ;
    }

    fn set_c(&mut self, c: Value) {
        self.b.def_var(self.f[2], c);
        self.fdirty |= FC;
    }

    fn set_v(&mut self, v: Value) {
        self.b.def_var(self.f[3], v);
        self.fdirty |= FV;
    }

    /// Low bit of `v` as a flag.
    fn bit(&mut self, v: Value) -> Value {
        let ty = self.b.func.dfg.value_type(v);
        let v = self.b.ins().band_imm_u(v, 1);
        if ty == I8 { v } else { self.b.ins().ireduce(I8, v) }
    }

    /// `a + b`, all four flags.
    fn add(&mut self, a: Value, b: Value) -> Value {
        let res = self.b.ins().iadd(a, b);
        let c = self.b.ins().icmp(IntCC::UnsignedLessThan, res, a);
        let x = self.b.ins().bxor(a, res);
        let y = self.b.ins().bxor(b, res);
        let o = self.b.ins().band(x, y);
        let v = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, o, 0);
        self.set_nz(res);
        self.set_c(c);
        self.set_v(v);
        res
    }

    /// `a - b`, all four flags.
    fn sub(&mut self, a: Value, b: Value) -> Value {
        let res = self.b.ins().isub(a, b);
        let c = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, b);
        let x = self.b.ins().bxor(a, b);
        let y = self.b.ins().bxor(a, res);
        let o = self.b.ins().band(x, y);
        let v = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, o, 0);
        self.set_nz(res);
        self.set_c(c);
        self.set_v(v);
        res
    }

    /// `a + b + C`, all four flags.
    fn adc(&mut self, a: Value, b: Value) -> Value {
        let cin = self.b.use_var(self.f[2]);
        let a64 = self.b.ins().uextend(I64, a);
        let b64 = self.b.ins().uextend(I64, b);
        let c64 = self.b.ins().uextend(I64, cin);
        let s = self.b.ins().iadd(a64, b64);
        let s = self.b.ins().iadd(s, c64);
        let res = self.b.ins().ireduce(I32, s);
        let hi = self.b.ins().ushr_imm_u(s, 32);
        let c = self.bit(hi);
        let x = self.b.ins().bxor(a, res);
        let y = self.b.ins().bxor(b, res);
        let o = self.b.ins().band(x, y);
        let v = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, o, 0);
        self.set_nz(res);
        self.set_c(c);
        self.set_v(v);
        res
    }

    fn cond(&mut self, cond: u8) -> Value {
        // Only the flags the condition reads: the others may have no value
        // in this block.
        let need = cond_flags(cond);
        let zero = self.b.ins().iconst(I8, 0);
        let [n, z, c, v] = core::array::from_fn(|j| if need & (1 << j) != 0 { self.b.use_var(self.f[j]) } else { zero });
        let b = &mut *self.b;
        let not = |b: &mut FunctionBuilder<'_>, x: Value| b.ins().bxor_imm_u(x, 1);
        match cond {
            0 => z,
            1 => not(b, z),
            2 => c,
            3 => not(b, c),
            4 => n,
            5 => not(b, n),
            6 => v,
            7 => not(b, v),
            8 => {
                let nz = not(b, z);
                b.ins().band(c, nz)
            }
            9 => {
                let nc = not(b, c);
                b.ins().bor(nc, z)
            }
            10 => {
                let x = b.ins().bxor(n, v);
                not(b, x)
            }
            11 => b.ins().bxor(n, v),
            12 => {
                let x = b.ins().bxor(n, v);
                let y = b.ins().bor(x, z);
                not(b, y)
            }
            _ => {
                let x = b.ins().bxor(n, v);
                b.ins().bor(x, z)
            }
        }
    }

    // --- memory -------------------------------------------------------------

    /// Fast-path test for an access at `addr`: in SRAM and `bit` clear in
    /// the page byte. Returns (offset, fast).
    fn fast_test(&mut self, addr: Value, bit: i64, slow: cranelift_codegen::ir::Block, fast: cranelift_codegen::ir::Block) -> Value {
        self.b.set_cold_block(slow);
        let off = self.b.ins().iadd_imm_s(addr, -0x2000_0000i64);
        let inr = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThan, off, SRAM_SIZE as i64);
        let chk = self.b.create_block();
        self.b.ins().brif(inr, chk, &[], slow, &[]);
        self.b.switch_to_block(chk);
        let pg = self.b.ins().ushr_imm_u(off, 10);
        let pg = self.b.ins().uextend(self.ptr, pg);
        let pages = self.field(self.ptr, offset_of!(JitState, pages));
        let pa = self.b.ins().iadd(pages, pg);
        let pb = self.b.ins().uload8(I32, MF, pa, 0);
        let t = self.b.ins().band_imm_u(pb, bit);
        self.b.ins().brif(t, slow, &[], fast, &[]);
        off
    }

    fn host_addr(&mut self, off: Value) -> Value {
        if self.core0 {
            // bank = off < 0x40000 ? (off >> 2) & 3 : off < 0x41000 ? 4 : 5
            let striped = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThan, off, 0x4_0000);
            let s = self.b.ins().ushr_imm_u(off, 2);
            let s = self.b.ins().band_imm_u(s, 3);
            let lo = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThan, off, 0x4_1000);
            let four = self.k32(4);
            let five = self.k32(5);
            let hi = self.b.ins().select(lo, four, five);
            let bank = self.b.ins().select(striped, s, hi);
            let one = self.k32(1);
            let bitv = self.b.ins().ishl(one, bank);
            let bank = self.field(self.ptr, offset_of!(JitState, bank));
            let old = self.b.ins().uload8(I32, MF, bank, 0);
            let new = self.b.ins().bor(old, bitv);
            self.b.ins().istore8(MF, new, bank, 0);
        }
        let o = self.b.ins().uextend(self.ptr, off);
        let sram = self.field(self.ptr, offset_of!(JitState, sram));
        self.b.ins().iadd(sram, o)
    }

    /// Idle tracking for a fast access at `addr` when `bit` is set in the
    /// state's `track` word. An SRAM access, `off` its offset, is appended
    /// to the access buffer: the word address, and for a store bit 0 and
    /// the word about to be overwritten. A TIMER read, or an access that
    /// finds the buffer full, calls [`h_track`].
    fn track(&mut self, addr: Value, off: Option<Value>, kind: u32, bit: u32) {
        let hit = self.b.create_block();
        let call = self.b.create_block();
        let done = self.b.create_block();
        let t = self.b.use_var(self.trk);
        let t = self.b.ins().band_imm_u(t, bit as i64);
        self.b.ins().brif(t, hit, &[], done, &[]);
        self.b.switch_to_block(hit);
        self.b.set_cold_block(hit);
        if let Some(off) = off {
            let app = self.b.create_block();
            let raw_len = self.field(self.ptr, offset_of!(JitState, raw_len));
            let n = self.b.ins().load(I32, MF, raw_len, 0);
            let full = self.b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, n, crate::bus::IDLE_RAW_MAX as i64 - 2);
            self.b.ins().brif(full, call, &[], app, &[]);
            self.b.switch_to_block(app);
            self.b.set_cold_block(app);
            let store = kind & 8 != 0;
            let n64 = self.b.ins().uextend(self.ptr, n);
            let o = self.b.ins().ishl_imm_u(n64, 2);
            let raw = self.field(self.ptr, offset_of!(JitState, raw));
            let slot = self.b.ins().iadd(raw, o);
            let w = self.b.ins().band_imm_u(addr, !3u32 as i64);
            let e = if store { self.b.ins().bor_imm_u(w, 1) } else { w };
            self.b.ins().store(MF, e, slot, 0);
            if store {
                let wo = self.b.ins().band_imm_u(off, !3u32 as i64);
                let wo = self.b.ins().uextend(self.ptr, wo);
                let sram = self.field(self.ptr, offset_of!(JitState, sram));
                let ha = self.b.ins().iadd(sram, wo);
                let old = self.b.ins().load(I32, MF, ha, 0);
                self.b.ins().store(MF, old, slot, 4);
            }
            let n1 = self.b.ins().iadd_imm_s(n, if store { 2 } else { 1 });
            self.b.ins().store(MF, n1, raw_len, 0);
            self.b.ins().jump(done, &[]);
        } else {
            self.b.ins().jump(call, &[]);
        }
        self.b.switch_to_block(call);
        self.b.set_cold_block(call);
        let k = self.k32(kind);
        let f = self.b.ins().iconst(self.ptr, h_track as *const () as usize as i64);
        self.writeback();
        self.b.ins().call_indirect(self.sigs[3], f, &[self.st, addr, k]);
        self.reload_side();
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
    }

    /// The slow path of an access: the value loaded, and the exit flag the
    /// helper returned, which outside a single access also goes into `ex`.
    fn slow_call(&mut self, addr: Value, val: Value, kind: u32, ipc: u32) -> (Value, Value) {
        let k = self.k32(kind);
        let p = self.k32(ipc);
        let f = self.b.ins().iconst(self.ptr, h_mem as *const () as usize as i64);
        self.writeback();
        let call = self.b.ins().call_indirect(self.sigs[0], f, &[self.st, addr, val, k, p]);
        let r = self.b.inst_results(call)[0];
        self.reload_side();
        let hi = self.b.ins().ushr_imm_u(r, 32);
        let e = self.bit(hi);
        if !self.single {
            let old = self.b.use_var(self.ex);
            let e = self.b.ins().bor(old, e);
            self.b.def_var(self.ex, e);
        }
        (self.b.ins().ireduce(I32, r), e)
    }

    /// Load of `size` bytes, zero-extended.
    fn load(&mut self, addr: Value, size: u32, ipc: u32) -> Value {
        let slow = self.b.create_block();
        let fast = self.b.create_block();
        let join = self.b.create_block();
        self.b.append_block_param(join, I32);
        let off = self.fast_test(addr, 1, slow, fast);
        if size == 4 {
            // TIMERAWH and TIMERAWL, any APB alias, from the state.
            let call = self.b.create_block();
            let timer = self.b.create_block();
            let ok = self.b.create_block();
            self.b.switch_to_block(slow);
            let canon = self.b.ins().band_imm_u(addr, !0x3000u32 as i64);
            let reg = self.b.ins().iadd_imm_s(canon, -0x4005_4024i64);
            let is_t = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThan, reg, 8);
            self.b.ins().brif(is_t, timer, &[], call, &[]);
            self.b.switch_to_block(timer);
            let en = self.b.ins().load(I32, MF, self.st, offset_of!(JitState, timer_ok) as i32);
            self.b.ins().brif(en, ok, &[], call, &[]);
            self.b.switch_to_block(ok);
            self.track(addr, None, size, TRACK_READS);
            // reg is 0 for TIMERAWH, 4 for TIMERAWL.
            let hi = self.b.ins().load(I32, MF, self.st, offset_of!(JitState, timer) as i32 + 4);
            let lo = self.b.ins().load(I32, MF, self.st, offset_of!(JitState, timer) as i32);
            let v = self.b.ins().select(reg, lo, hi);
            self.land(v);
            self.b.ins().jump(join, &[v.into()]);
            self.b.switch_to_block(call);
            let z = self.k32(0);
            self.slow_load(addr, z, size, ipc, join);
            self.b.switch_to_block(fast);
            self.track(addr, Some(off), size, TRACK_READS);
            let ha = self.host_addr(off);
            let v = self.b.ins().load(I32, MF, ha, 0);
            self.land(v);
            self.b.ins().jump(join, &[v.into()]);
            self.b.switch_to_block(join);
            return self.b.block_params(join)[0];
        }
        self.b.switch_to_block(fast);
        self.track(addr, Some(off), size, TRACK_READS);
        let ha = self.host_addr(off);
        let v = match size {
            1 => self.b.ins().uload8(I32, MF, ha, 0),
            2 => self.b.ins().uload16(I32, MF, ha, 0),
            _ => self.b.ins().load(I32, MF, ha, 0),
        };
        self.land(v);
        self.b.ins().jump(join, &[v.into()]);
        self.b.switch_to_block(slow);
        let z = self.k32(0);
        self.slow_load(addr, z, size, ipc, join);
        self.b.switch_to_block(join);
        self.b.block_params(join)[0]
    }

    /// A load's slow path, ending in a jump to `join` with the value.
    fn slow_load(&mut self, addr: Value, z: Value, size: u32, ipc: u32, join: cranelift_codegen::ir::Block) {
        let (v, e) = self.slow_call(addr, z, size, ipc);
        self.land(v);
        if self.single {
            self.exit_if(e, join, &[v.into()]);
        } else {
            self.b.ins().jump(join, &[v.into()]);
        }
    }

    fn store(&mut self, addr: Value, val: Value, size: u32, ipc: u32) {
        let slow = self.b.create_block();
        let fast = self.b.create_block();
        let join = self.b.create_block();
        let off = self.fast_test(addr, 2, slow, fast);
        self.b.switch_to_block(fast);
        self.track(addr, Some(off), size | 8, TRACK_STORES);
        let ha = self.host_addr(off);
        match size {
            1 => {
                self.b.ins().istore8(MF, val, ha, 0);
            }
            2 => {
                self.b.ins().istore16(MF, val, ha, 0);
            }
            _ => {
                self.b.ins().store(MF, val, ha, 0);
            }
        }
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(slow);
        let (_, e) = self.slow_call(addr, val, size | 8, ipc);
        if self.single {
            self.exit_if(e, join, &[]);
        } else {
            self.b.ins().jump(join, &[]);
        }
        self.b.switch_to_block(join);
    }

    /// Branches on `addr`'s alignment to `align`: on a misaligned address
    /// records the fault and leaves the block after the op's 1 cycle;
    /// otherwise runs `body`, which returns its cycles. The fault comes
    /// before anything the op changes.
    fn aligned(&mut self, addr: Value, align: i64, body: impl FnOnce(&mut Self) -> Value) -> Value {
        let bad = self.b.create_block();
        let ok = self.b.create_block();
        let m = self.b.ins().band_imm_u(addr, align - 1);
        self.b.ins().brif(m, bad, &[], ok, &[]);
        self.b.switch_to_block(bad);
        self.b.set_cold_block(bad);
        let f = self.b.ins().iconst(self.ptr, h_fault as *const () as usize as i64);
        self.writeback();
        self.b.ins().call_indirect(self.sigs[2], f, &[self.st]);
        self.exit_after(1);
        self.b.switch_to_block(ok);
        body(self)
    }

    // --- one op ---------------------------------------------------------------

    /// Emits `op`; returns its cycles as an I64 value.
    fn op(&mut self, op: &Op, idx: u32, ipc: u32, acc: Value) -> Value {
        let (d, n, m, imm) = (op.d, op.n, op.m, op.imm);
        let one = |t: &mut Self| t.k64(1);
        match op.k {
            K::LslI => {
                let v = self.get(m);
                if imm == 0 {
                    self.set(d, v);
                    self.set_nz(v);
                } else {
                    let res = self.b.ins().ishl_imm_u(v, imm as i64);
                    let c = self.b.ins().ushr_imm_u(v, 32 - imm as i64);
                    let c = self.bit(c);
                    self.set(d, res);
                    self.set_nz(res);
                    self.set_c(c);
                }
                one(self)
            }
            K::LsrI => {
                let v = self.get(m);
                let (res, c) = if imm == 0 {
                    let z = self.k32(0);
                    let c = self.b.ins().ushr_imm_u(v, 31);
                    (z, c)
                } else {
                    let r = self.b.ins().ushr_imm_u(v, imm as i64);
                    let c = self.b.ins().ushr_imm_u(v, imm as i64 - 1);
                    (r, c)
                };
                let c = self.bit(c);
                self.set(d, res);
                self.set_nz(res);
                self.set_c(c);
                one(self)
            }
            K::AsrI => {
                let v = self.get(m);
                let (res, c) = if imm == 0 {
                    let r = self.b.ins().sshr_imm_u(v, 31);
                    (r, r)
                } else {
                    let r = self.b.ins().sshr_imm_u(v, imm as i64);
                    let c = self.b.ins().sshr_imm_u(v, imm as i64 - 1);
                    (r, c)
                };
                let c = self.bit(c);
                self.set(d, res);
                self.set_nz(res);
                self.set_c(c);
                one(self)
            }
            K::AddR | K::AddI => {
                let a = self.get(n);
                let b = if op.k == K::AddR { self.get(m) } else { self.k32(imm) };
                let r = self.add(a, b);
                self.set(d, r);
                one(self)
            }
            K::SubR | K::SubI => {
                let a = self.get(n);
                let b = if op.k == K::SubR { self.get(m) } else { self.k32(imm) };
                let r = self.sub(a, b);
                self.set(d, r);
                one(self)
            }
            K::MovI => {
                let v = self.k32(imm);
                self.set(d, v);
                self.set_nz(v);
                one(self)
            }
            K::CmpI => {
                let a = self.get(n);
                let b = self.k32(imm);
                self.sub(a, b);
                one(self)
            }
            K::And | K::Eor | K::Orr | K::Bic | K::Mul | K::Tst => {
                let a = self.get(d);
                let b = self.get(m);
                let res = match op.k {
                    K::And | K::Tst => self.b.ins().band(a, b),
                    K::Eor => self.b.ins().bxor(a, b),
                    K::Orr => self.b.ins().bor(a, b),
                    K::Bic => self.b.ins().band_not(a, b),
                    _ => self.b.ins().imul(a, b),
                };
                if op.k != K::Tst {
                    self.set(d, res);
                }
                self.set_nz(res);
                one(self)
            }
            K::Mvn => {
                let a = self.get(m);
                let res = self.b.ins().bnot(a);
                self.set(d, res);
                self.set_nz(res);
                one(self)
            }
            K::LslR | K::LsrR | K::AsrR | K::Ror => {
                let a = self.get(d);
                let s = self.get(m);
                let s = self.b.ins().band_imm_u(s, 0xFF);
                let (res, c) = match op.k {
                    K::LslR => {
                        let k = self.k32(63);
                        let s = self.b.ins().umin(s, k);
                        let s64 = self.b.ins().uextend(I64, s);
                        let a64 = self.b.ins().uextend(I64, a);
                        let w = self.b.ins().ishl(a64, s64);
                        let res = self.b.ins().ireduce(I32, w);
                        let c = self.b.ins().ushr_imm_u(w, 32);
                        (res, c)
                    }
                    K::LsrR => {
                        let k = self.k32(63);
                        let s = self.b.ins().umin(s, k);
                        let s64 = self.b.ins().uextend(I64, s);
                        let a64 = self.b.ins().uextend(I64, a);
                        let a64 = self.b.ins().ishl_imm_u(a64, 1);
                        let w = self.b.ins().ushr(a64, s64);
                        let r = self.b.ins().ushr_imm_u(w, 1);
                        let res = self.b.ins().ireduce(I32, r);
                        (res, w)
                    }
                    K::AsrR => {
                        let k = self.k32(33);
                        let s = self.b.ins().umin(s, k);
                        let s64 = self.b.ins().uextend(I64, s);
                        let a64 = self.b.ins().sextend(I64, a);
                        let a64 = self.b.ins().ishl_imm_u(a64, 1);
                        let w = self.b.ins().sshr(a64, s64);
                        let r = self.b.ins().sshr_imm_u(w, 1);
                        let res = self.b.ins().ireduce(I32, r);
                        (res, w)
                    }
                    _ => {
                        let s5 = self.b.ins().band_imm_u(s, 31);
                        let x = self.b.ins().rotr(a, s5);
                        let c = self.b.ins().ushr_imm_u(x, 31);
                        (x, c)
                    }
                };
                let c = self.bit(c);
                let zero = self.b.ins().icmp_imm_s(IntCC::Equal, s, 0);
                let res = self.b.ins().select(zero, a, res);
                let oldc = self.b.use_var(self.f[2]);
                let c = self.b.ins().select(zero, oldc, c);
                self.set(d, res);
                self.set_nz(res);
                self.set_c(c);
                one(self)
            }
            K::Adc | K::Sbc => {
                let a = self.get(d);
                let b = self.get(m);
                let b = if op.k == K::Sbc { self.b.ins().bnot(b) } else { b };
                let r = self.adc(a, b);
                self.set(d, r);
                one(self)
            }
            K::Neg => {
                let z = self.k32(0);
                let b = self.get(m);
                let r = self.sub(z, b);
                self.set(d, r);
                one(self)
            }
            K::CmpR | K::CmpHi => {
                let a = self.get(n);
                let b = self.get(m);
                self.sub(a, b);
                one(self)
            }
            K::Cmn => {
                let a = self.get(d);
                let b = self.get(m);
                self.add(a, b);
                one(self)
            }
            K::AddHi => {
                let a = self.get(d);
                let b = self.get(m);
                let r = self.b.ins().iadd(a, b);
                self.set(d, r);
                one(self)
            }
            K::MovHi => {
                let v = self.get(m);
                self.set(d, v);
                one(self)
            }
            K::MovK => {
                let v = self.k32(imm);
                self.set(d, v);
                one(self)
            }
            K::AddSpK | K::AddSp | K::SubSp => {
                let sp = self.get(13);
                let r = if op.k == K::SubSp { self.b.ins().iadd_imm_s(sp, -(imm as i64)) } else { self.b.ins().iadd_imm_s(sp, imm as i64) };
                self.set(if op.k == K::AddSpK { d } else { 13 }, r);
                one(self)
            }
            K::Sxth | K::Sxtb | K::Uxth | K::Uxtb | K::Rev | K::Rev16 | K::Revsh => {
                let v = self.get(m);
                let r = match op.k {
                    K::Sxth => {
                        let h = self.b.ins().ireduce(I16, v);
                        self.b.ins().sextend(I32, h)
                    }
                    K::Sxtb => {
                        let h = self.b.ins().ireduce(I8, v);
                        self.b.ins().sextend(I32, h)
                    }
                    K::Uxth => self.b.ins().band_imm_u(v, 0xFFFF),
                    K::Uxtb => self.b.ins().band_imm_u(v, 0xFF),
                    K::Rev => self.b.ins().bswap(v),
                    K::Rev16 => {
                        let a = self.b.ins().ushr_imm_u(v, 8);
                        let a = self.b.ins().band_imm_u(a, 0x00FF_00FF);
                        let b = self.b.ins().ishl_imm_u(v, 8);
                        let b = self.b.ins().band_imm_u(b, 0xFF00_FF00u32 as i64);
                        self.b.ins().bor(a, b)
                    }
                    _ => {
                        let h = self.b.ins().ireduce(I16, v);
                        let h = self.b.ins().bswap(h);
                        self.b.ins().sextend(I32, h)
                    }
                };
                self.set(d, r);
                one(self)
            }
            K::Nop => one(self),
            K::LdrK => {
                let a = self.k32(imm);
                self.dest = Some((d, 0));
                self.load(a, 4, ipc);
                self.dest = None;
                self.k64(2)
            }
            K::LdrI | K::LdrR | K::LdrhI | K::LdrhR | K::LdrshR => {
                let base = self.get(n);
                let o = if matches!(op.k, K::LdrI | K::LdrhI) { self.k32(imm) } else { self.get(m) };
                let addr = self.b.ins().iadd(base, o);
                let size = if matches!(op.k, K::LdrI | K::LdrR) { 4 } else { 2 };
                let ext = if op.k == K::LdrshR { 16 } else { 0 };
                self.aligned(addr, size as i64, |t| {
                    t.dest = Some((d, ext));
                    t.load(addr, size, ipc);
                    t.dest = None;
                    t.k64(2)
                })
            }
            K::LdrbI | K::LdrbR | K::LdrsbR => {
                let base = self.get(n);
                let o = if op.k == K::LdrbI { self.k32(imm) } else { self.get(m) };
                let addr = self.b.ins().iadd(base, o);
                self.dest = Some((d, if op.k == K::LdrsbR { 8 } else { 0 }));
                self.load(addr, 1, ipc);
                self.dest = None;
                self.k64(2)
            }
            K::StrI | K::StrR | K::StrhI | K::StrhR => {
                let base = self.get(n);
                let o = if matches!(op.k, K::StrI | K::StrhI) { self.k32(imm) } else { self.get(m) };
                let addr = self.b.ins().iadd(base, o);
                let size = if matches!(op.k, K::StrI | K::StrR) { 4 } else { 2 };
                let v = self.get(d);
                self.aligned(addr, size as i64, |t| {
                    t.store(addr, v, size, ipc);
                    t.k64(2)
                })
            }
            K::StrbI | K::StrbR => {
                let base = self.get(n);
                let o = if op.k == K::StrbI { self.k32(imm) } else { self.get(m) };
                let addr = self.b.ins().iadd(base, o);
                let v = self.get(d);
                self.store(addr, v, 1, ipc);
                self.k64(2)
            }
            K::Push => {
                let count = imm.count_ones();
                let sp = self.get(13);
                let base = self.b.ins().iadd_imm_s(sp, -(4 * count as i64));
                self.aligned(base, 4, |t| {
                    t.set(13, base);
                    let mut list = imm;
                    let mut k = 0i64;
                    while list != 0 {
                        let reg = list.trailing_zeros() as u8;
                        list &= list - 1;
                        let v = t.get(reg);
                        let a = t.b.ins().iadd_imm_s(base, 4 * k);
                        t.store(a, v, 4, ipc);
                        k += 1;
                    }
                    t.k64(1 + count as u64)
                })
            }
            K::Pop | K::Ldm => {
                let count = imm.count_ones();
                let rn = if op.k == K::Pop { 13 } else { n };
                let base = self.get(rn);
                self.aligned(base, 4, |t| {
                    let mut list = imm;
                    let mut k = 0i64;
                    while list != 0 {
                        let reg = list.trailing_zeros() as u8;
                        list &= list - 1;
                        let a = t.b.ins().iadd_imm_s(base, 4 * k);
                        let v = t.load(a, 4, ipc);
                        t.set(reg, v);
                        k += 1;
                    }
                    if op.k == K::Pop || imm & (1 << (rn & 15)) == 0 {
                        let a = t.b.ins().iadd_imm_s(base, 4 * k);
                        t.set(rn, a);
                    }
                    t.k64(1 + count as u64)
                })
            }
            K::Stm => {
                let count = imm.count_ones();
                let base = self.get(n);
                self.aligned(base, 4, |t| {
                    let mut list = imm;
                    let mut k = 0i64;
                    while list != 0 {
                        let reg = list.trailing_zeros() as u8;
                        list &= list - 1;
                        let v = t.get(reg);
                        let a = t.b.ins().iadd_imm_s(base, 4 * k);
                        t.store(a, v, 4, ipc);
                        k += 1;
                    }
                    let a = t.b.ins().iadd_imm_s(base, 4 * k);
                    t.set(n, a);
                    t.k64(1 + count as u64)
                })
            }
            K::BCond => {
                let taken = self.cond(m);
                let t = self.k32(imm);
                let f = self.k32(ipc.wrapping_add(2));
                let pc = self.b.ins().select(taken, t, f);
                self.b.ins().store(MF, pc, self.regs, RO + 60);
                let c3 = self.k64(3);
                let c1 = self.k64(1);
                self.b.ins().select(taken, c3, c1)
            }
            K::B => {
                let pc = self.k32(imm);
                self.b.ins().store(MF, pc, self.regs, RO + 60);
                self.k64(3)
            }
            K::Bl => {
                let lr = self.k32(ipc.wrapping_add(4) | 1);
                self.set(14, lr);
                let pc = self.k32(imm);
                self.b.ins().store(MF, pc, self.regs, RO + 60);
                self.k64(4)
            }
            K::Interp if op.hw0 == 0xB672 => {
                // CPSID i sets PRIMASK and nothing else.
                let one32 = self.k32(1);
                self.b.ins().store(MF, one32, self.regs, offset_of!(Registers, primask) as i32);
                one(self)
            }
            _ if ret_kind(op).is_some() => self.ret(op, idx, ipc, acc),
            K::Interp | K::InterpEnd => self.interp(op, idx, ipc, acc),
        }
    }

    /// Runs `op` on the executor.
    fn interp(&mut self, op: &Op, idx: u32, ipc: u32, acc: Value) -> Value {
        self.writeback();
        let i = self.k32(idx);
        let wide = op.len() == 4;
        let at = self.k32(ipc);
        let hw = self.k32(op.hw0 as u32 | if wide { (op.imm & 0xFFFF) << 16 } else { 0 });
        let w = self.k32(wide as u32);
        let f = self.b.ins().iconst(self.ptr, h_interp as *const () as usize as i64);
        let call = self.b.ins().call_indirect(self.sigs[1], f, &[self.st, i, acc, at, hw, w]);
        let r = self.b.inst_results(call)[0];
        let hi = self.b.ins().ushr_imm_u(r, 32);
        let e = self.bit(hi);
        self.b.def_var(self.ex, e);
        self.b.ins().band_imm_u(r, 0xFFFF_FFFF)
    }

    /// Whether `target` is a plain Thumb address: odd, and below the
    /// EXC_RETURN range.
    fn plain_target(&mut self, target: Value) -> Value {
        let odd = self.b.ins().band_imm_u(target, 1);
        let low = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThan, target, 0xF000_0000u32 as i64);
        let low = self.b.ins().uextend(I32, low);
        self.b.ins().band(odd, low)
    }

    /// Ends the block at a plain Thumb target `pc`, already in the register
    /// file, through the op's link.
    fn ret_plain(&mut self, pc: Value) {
        let end = self.k32(END_STATIC);
        let cell = self.b.ins().iconst(self.ptr, self.ret_cell as i64);
        self.b.def_var(self.dend, end);
        self.b.def_var(self.dcell, cell);
        self.b.def_var(self.dtpc, pc);
    }

    /// A [`Ret`] op, the block's last. The register file is brought up to
    /// date first and the op reads and writes it directly, as the executor
    /// does; the target decides between the two paths before anything
    /// changes, or for POP once the words are loaded, where the executor
    /// finishes through [`h_pop_pc`].
    fn ret(&mut self, op: &Op, idx: u32, ipc: u32, acc: Value) -> Value {
        self.writeback();
        self.dirty = 0;
        self.fdirty = 0;
        let end = self.k32(END_INTERP);
        let none = self.b.ins().iconst(self.ptr, 0);
        let z = self.k32(0);
        self.b.def_var(self.dend, end);
        self.b.def_var(self.dcell, none);
        self.b.def_var(self.dtpc, z);
        let slow = self.b.create_block();
        let fast = self.b.create_block();
        let join = self.b.create_block();
        self.b.append_block_param(join, I64);
        self.b.set_cold_block(slow);
        match ret_kind(op).expect("a Ret op") {
            Ret::Bx { rm, link } => {
                let target = self.b.ins().load(I32, MF, self.regs, RO + 4 * rm as i32);
                let ok = self.plain_target(target);
                self.b.ins().brif(ok, fast, &[], slow, &[]);
                self.b.switch_to_block(slow);
                let c = self.interp(op, idx, ipc, acc);
                self.b.ins().jump(join, &[c.into()]);
                self.b.switch_to_block(fast);
                if link {
                    let lr = self.k32(ipc.wrapping_add(2) | 1);
                    self.b.ins().store(MF, lr, self.regs, RO + 56);
                }
                let pc = self.b.ins().band_imm_u(target, !1u32 as i64);
                self.b.ins().store(MF, pc, self.regs, RO + 60);
                self.ret_plain(pc);
                let c3 = self.k64(3);
                self.b.ins().jump(join, &[c3.into()]);
            }
            Ret::Pop { list } => {
                let count = list.count_ones() + 1;
                let sp = self.b.ins().load(I32, MF, self.regs, RO + 52);
                let c = self.aligned(sp, 4, |t| {
                    let mut l = list;
                    let mut k = 0i64;
                    while l != 0 {
                        let reg = l.trailing_zeros() as i32;
                        l &= l - 1;
                        let a = t.b.ins().iadd_imm_s(sp, 4 * k);
                        let v = t.load(a, 4, ipc);
                        t.b.ins().store(MF, v, t.regs, RO + 4 * reg);
                        k += 1;
                    }
                    let a = t.b.ins().iadd_imm_s(sp, 4 * k);
                    let val = t.load(a, 4, ipc);
                    let top = t.b.ins().iadd_imm_s(sp, 4 * count as i64);
                    t.b.ins().store(MF, top, t.regs, RO + 52);
                    let ok = t.plain_target(val);
                    t.b.ins().brif(ok, fast, &[], slow, &[]);
                    t.b.switch_to_block(slow);
                    let f = t.b.ins().iconst(t.ptr, h_pop_pc as *const () as usize as i64);
                    let (at, n) = (t.k32(ipc), t.k32(count));
                    let call = t.b.ins().call_indirect(t.sigs[5], f, &[t.st, val, at, n]);
                    let r = t.b.inst_results(call)[0];
                    let hi = t.b.ins().ushr_imm_u(r, 32);
                    let e = t.bit(hi);
                    let old = t.b.use_var(t.ex);
                    let e = t.b.ins().bor(old, e);
                    t.b.def_var(t.ex, e);
                    let c = t.b.ins().band_imm_u(r, 0xFFFF_FFFF);
                    t.b.ins().jump(join, &[c.into()]);
                    t.b.switch_to_block(fast);
                    let pc = t.b.ins().band_imm_u(val, !1u32 as i64);
                    t.b.ins().store(MF, pc, t.regs, RO + 60);
                    t.ret_plain(pc);
                    let cn = t.k64(1 + count as u64 + 3);
                    t.b.ins().jump(join, &[cn.into()]);
                    t.b.switch_to_block(join);
                    t.b.block_params(join)[0]
                });
                return c;
            }
        }
        self.b.switch_to_block(join);
        self.b.block_params(join)[0]
    }
}
