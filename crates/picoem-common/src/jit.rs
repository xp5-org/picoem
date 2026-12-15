//! The ISA-independent half of the block JITs.
//!
//! A chip crate translates its own blocks into Cranelift IR; this module
//! holds what does not depend on the guest ISA: the code generation
//! settings, the trampoline Rust enters compiled code through, the link
//! cells compiled exits jump through, and the compile threads.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use cranelift_codegen::ir::AbiParam;
use cranelift_codegen::ir::InstBuilder;
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Module, default_libcall_names};

/// The entry of a compiled block. Blocks use the tail calling convention,
/// so a link is a jump; Rust enters one through [`enter`].
pub type JitFn = std::num::NonZeroUsize;

/// Runs the compiled block at the second argument on the chip's JIT state
/// at the first.
pub type Enter = unsafe extern "C" fn(*mut core::ffi::c_void, usize);

/// Compiled blocks kept before the code memory is dropped and rebuilt.
pub const JIT_MAX_BLOCKS: usize = 16384;

/// Code generation settings shared by the block modules and the entry
/// trampoline.
pub fn module(opt_level: &str, regalloc_fast: bool) -> Option<JITModule> {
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

/// The optimiser level and register allocator choice for a block module.
/// On the emulator thread the optimiser doubles the compile time for little
/// gain, so it is off there; on a compile thread its cost is off the
/// emulator's path and the code is about 5% faster. `PICOEM_JIT_OPT=speed`
/// or `none` sets it either way, `fast` picks the single-pass allocator.
pub fn opt_settings(async_compile: bool) -> (&'static str, bool) {
    let opt = std::env::var("PICOEM_JIT_OPT").unwrap_or_default();
    let level = if opt.contains("speed") || (async_compile && !opt.contains("none")) { "speed" } else { "none" };
    (level, opt.contains("fast"))
}

/// The trampoline from the platform calling convention into a compiled
/// block; `None` when it cannot be built. Built once per process, and its
/// code memory is never freed.
pub fn enter() -> Option<Enter> {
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

/// `/tmp/perf-PID.map` when `PICOEM_JIT_PERFMAP` is set, so `perf report`
/// names compiled blocks.
pub fn perf_map() -> Option<std::fs::File> {
    std::env::var_os("PICOEM_JIT_PERFMAP")?;
    std::fs::OpenOptions::new().create(true).append(true).open(format!("/tmp/perf-{}.map", std::process::id())).ok()
}

/// Appends one compiled block to a perf map.
pub fn perf_map_add(f: &mut std::fs::File, code: usize, size: u32, pc: u32) {
    use std::io::Write;
    let _ = writeln!(f, "{code:x} {size:x} jit_block_{pc:08x}");
}

/// Entry PC of the block whose IR and host code are printed, from
/// `PICOEM_JIT_DUMP`.
pub fn dump_pc() -> Option<u32> {
    std::env::var("PICOEM_JIT_DUMP").ok().and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok())
}

/// A direct way from one exit of a compiled block to the compiled block at
/// the exit's target, which is fixed. The exit calls `code` when the
/// link's epoch is the chain's, the budget left exceeds `need`, the
/// target's entry need, and the exit flag is clear. A target before the
/// exit's instruction is a loop head: `back` is set, and the link is
/// followed only when the chip's busy-head table says the dispatcher's
/// visit there would be a no-op. The dispatcher fills a link the first
/// time it sees the exit followed by a compiled block.
#[repr(C)]
pub struct Link {
    pub epoch: u64,
    pub code: usize,
    pub need: u64,
    /// The target lies before the exit's instruction.
    pub back: u32,
    /// The target's PC and its slot in the busy-head table.
    pub head: u32,
    pub slot: u64,
}

/// The links of one emulator's compiled code. Compile threads take cells
/// from it; only the emulator thread reads or writes what a cell holds.
pub struct LinkArena {
    cells: Box<[core::cell::UnsafeCell<Link>]>,
    next: AtomicUsize,
}

// SAFETY: `alloc` is atomic, and a cell's contents are touched only by the
// emulator thread, through compiled code and the dispatcher.
unsafe impl Sync for LinkArena {}
unsafe impl Send for LinkArena {}

impl LinkArena {
    pub fn new() -> Arc<Self> {
        let cells = (0..4 * JIT_MAX_BLOCKS).map(|_| core::cell::UnsafeCell::new(Link { epoch: 0, code: 0, need: 0, back: 0, head: 0, slot: 0 })).collect();
        Arc::new(Self { cells, next: AtomicUsize::new(0) })
    }

    /// A cell no compiled code holds yet, or null when none is left.
    pub fn alloc(&self) -> *mut Link {
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        self.cells.get(i).map_or(std::ptr::null_mut(), |c| c.get())
    }

    /// Every cell is free again. The caller has dropped the code that
    /// held them and moved the link epoch on, so what they hold is out of
    /// date.
    pub fn reset(&self) {
        self.next.store(0, Ordering::Relaxed);
    }
}

/// A chip's block compiler, one per compile thread.
pub trait Compiler: Sized {
    /// What one compile needs: the block and whatever else the chip passes.
    type Job: Send + 'static;
    /// A compiler for a compile thread; `None` when the host has no backend.
    fn new_async() -> Option<Self>;
    /// The id the emulator thread checks the result against.
    fn job_id(job: &Self::Job) -> u64;
    fn compile(&mut self, job: &Self::Job, links: &LinkArena) -> Option<JitFn>;
}

/// A compile the worker finished: the block's cache slot and id, and its
/// code, `None` when it did not compile.
pub struct Done {
    pub core: usize,
    pub slot: usize,
    pub id: u64,
    pub code: Option<JitFn>,
    epoch: u32,
}

enum Req<J> {
    Compile { core: usize, slot: usize, job: J, epoch: u32, links: Arc<LinkArena> },
    /// Drop the code memory and start a new one.
    Reset,
}

/// Threads that each own a compiler and compile the jobs sent to them, in
/// order. The emulator thread installs each result into the block it was
/// asked for, if that block is still in its slot.
pub struct Worker<C: Compiler> {
    txs: Vec<std::sync::mpsc::Sender<Req<C::Job>>>,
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
/// before it, about a millisecond each, and runs uncompiled until its
/// turn; two threads halve that wait.
const WORKERS: usize = 2;

impl<C: Compiler> Worker<C> {
    pub fn spawn() -> Self {
        let (wtx, rx) = std::sync::mpsc::channel::<Done>();
        let mut txs = Vec::new();
        for k in 0..WORKERS {
            let (tx, wrx) = std::sync::mpsc::channel::<Req<C::Job>>();
            let wtx = wtx.clone();
            let run = move || {
                let mut jit: Option<C> = None;
                let mut none = false;
                while let Ok(req) = wrx.recv() {
                    match req {
                        Req::Reset => jit = None,
                        Req::Compile { core, slot, job, epoch, links } => {
                            if jit.is_none() && !none {
                                jit = C::new_async();
                                none = jit.is_none();
                            }
                            let code = jit.as_mut().and_then(|j| j.compile(&job, &links));
                            if wtx.send(Done { core, slot, id: C::job_id(&job), code, epoch }).is_err() {
                                break;
                            }
                        }
                    }
                }
            };
            // Without the thread its compiles never arrive, and the blocks
            // stay uncompiled.
            if std::thread::Builder::new().name(format!("picoem-jit{k}")).spawn(run).is_ok() {
                txs.push(tx);
            }
        }
        Self { txs, rx, next: 0, pending: 0, sent: 0, epoch: 0 }
    }

    pub fn send(&mut self, core: usize, slot: usize, job: C::Job, links: Arc<LinkArena>) {
        if self.txs.is_empty() {
            return;
        }
        self.next = (self.next + 1) % self.txs.len();
        if self.txs[self.next].send(Req::Compile { core, slot, job, epoch: self.epoch, links }).is_ok() {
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

#[cfg(test)]
mod tests {
    use super::*;

    struct Echo;

    impl Compiler for Echo {
        type Job = u64;
        fn new_async() -> Option<Self> {
            Some(Echo)
        }
        fn job_id(job: &u64) -> u64 {
            *job
        }
        fn compile(&mut self, job: &u64, _links: &LinkArena) -> Option<JitFn> {
            JitFn::new(*job as usize)
        }
    }

    fn wait(w: &mut Worker<Echo>) -> Done {
        let t = std::time::Instant::now();
        loop {
            if let Some(d) = w.poll() {
                return d;
            }
            assert!(t.elapsed().as_secs() < 10, "the compile thread never answered");
            std::thread::yield_now();
        }
    }

    #[test]
    fn worker_returns_each_job_to_its_slot() {
        let mut w = Worker::<Echo>::spawn();
        let links = LinkArena::new();
        w.send(1, 7, 42, links.clone());
        let d = wait(&mut w);
        assert_eq!((d.core, d.slot, d.id, d.code.map(|c| c.get())), (1, 7, 42, Some(42)));
        assert_eq!((w.pending, w.sent), (0, 1));
    }

    #[test]
    fn worker_drops_results_from_before_a_reset() {
        let mut w = Worker::<Echo>::spawn();
        let links = LinkArena::new();
        w.send(0, 1, 5, links.clone());
        w.reset();
        w.send(0, 2, 6, links.clone());
        let d = wait(&mut w);
        assert_eq!(d.id, 6);
        assert_eq!(w.pending, 0);
    }

    #[test]
    fn link_arena_runs_out_and_resets() {
        let links = LinkArena::new();
        for _ in 0..4 * JIT_MAX_BLOCKS {
            assert!(!links.alloc().is_null());
        }
        assert!(links.alloc().is_null());
        links.reset();
        assert!(!links.alloc().is_null());
    }

    #[test]
    fn enter_runs_a_tail_call_block() {
        // A block that stores 1 through its state pointer and returns.
        let Some(enter) = enter() else { return };
        let mut m = module("none", false).expect("module");
        let ptr = m.target_config().pointer_type();
        let mut ctx = m.make_context();
        ctx.func.signature.call_conv = CallConv::Tail;
        ctx.func.signature.params.push(AbiParam::new(ptr));
        let id = m.declare_anonymous_function(&ctx.func.signature).expect("declare");
        let mut fctx = FunctionBuilderContext::new();
        {
            let mut b = FunctionBuilder::new(&mut ctx.func, &mut fctx);
            let e = b.create_block();
            b.append_block_params_for_function_params(e);
            b.switch_to_block(e);
            let st = b.block_params(e)[0];
            let one = b.ins().iconst(cranelift_codegen::ir::types::I32, 1);
            b.ins().store(cranelift_codegen::ir::MemFlagsData::trusted(), one, st, 0);
            b.ins().return_(&[]);
            b.seal_all_blocks();
            b.finalize(m.target_config());
        }
        m.define_function(id, &mut ctx).expect("define");
        m.finalize_definitions().expect("finalize");
        let f = m.get_finalized_function(id) as usize;
        let mut x: u32 = 0;
        // SAFETY: `f` takes one pointer to writable memory of 4 bytes.
        unsafe { enter((&raw mut x).cast(), f) };
        assert_eq!(x, 1);
    }
}
