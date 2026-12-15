//! Block engine for the Serial scheduler: Stage 1 of
//! `wrk_docs/2026.12.12 - HLD - RP2350 M33 Block JIT V1.md`.
//!
//! A block is a run of instructions from an entry PC in main SRAM or the XIP
//! flash windows. It ends after an instruction that writes PC other than a
//! forward branch it follows, after a sleepy hint, after 32 instructions, or
//! at the end of a 1 KB page. Each instruction is pre-decoded into an
//! [`Op`] that holds the interpreter's leaf handler for it, so a run skips
//! the decode-cache lookup, the top-level dispatch, the bootrom hook compare
//! and the scheduler loop around every instruction.
//!
//! Exactness: [`CortexM33::exec_block`] makes at every instruction boundary
//! the checks `step_serial` makes, the IRQ merge and the exception test, and
//! keeps every per-instruction effect of `decode_execute` and `step_serial`:
//! fetch penalty, XIP fetch charge, IT state, wait states, faults, idle
//! detector flags, counters and cycles. A block stops early wherever the
//! scheduler would act between two instructions: the budget is reached, PC
//! leaves the block's path, the core sleeps, or a store queued a decode-cache
//! invalidation.
//!
//! XIP replay: the first op's fetch depends on where the core came from and
//! is always looked up; every later op fetches fixed words. A block from
//! flash records the XIP cache generation after its first fetch, and how
//! many ops a run fetched while every later fetch hit and the generation
//! stood still. At that generation again the same fetches make the same
//! hits, so it counts them instead of looking them up.
//!
//! Check mode runs each block, then re-runs the same steps on the
//! interpreter with a scratch core against a [`Sandbox`] bus that holds SRAM
//! as it was at block entry and replays the block's other reads, and
//! compares the two.

use std::collections::HashMap;
use std::sync::Arc;

use super::bus_trait::CoreBus;
use super::{CortexM33, regs_identical};
use crate::bus::{Bus, DecodedOp, invalidation_regions};
use crate::memory::SRAM_SIZE;
use crate::peripherals::xip_timing::XipTiming;
use crate::threaded::CoreAtomics;

/// Most instructions in one block.
pub const BLOCK_MAX_OPS: usize = 32;
/// Direct-mapped block slots per core.
const SLOTS: usize = 8192;
/// Largest byte span of a block, from its entry to the end of its last
/// instruction; forward branches it follows count the bytes they skip.
const BLOCK_MAX_BYTES: u32 = 256;

/// Whether the Serial scheduler runs blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BlockMode {
    /// Interpreter only, the reference path.
    #[default]
    Off,
    /// Blocks where they apply.
    On,
    /// Blocks, each re-run on the interpreter in a sandbox and compared.
    Check,
}

impl BlockMode {
    /// `PICOEM_BLOCKS` set to `on`, `check` or `off`; `default` when unset
    /// or anything else.
    pub fn from_env(default: BlockMode) -> BlockMode {
        match std::env::var("PICOEM_BLOCKS").as_deref() {
            Ok("on") => BlockMode::On,
            Ok("check") => BlockMode::Check,
            Ok("off") => BlockMode::Off,
            _ => default,
        }
    }
}

/// An interpreter leaf handler, the uniform signature of `execute_thumb16`
/// and `execute_thumb32` arms.
pub(crate) type Handler<B> = fn(&mut CortexM33, u16, u16, &mut B) -> u32;

/// One pre-decoded instruction.
#[derive(Clone, Copy)]
pub(crate) struct Op {
    pub h: Handler<Bus>,
    pub pc: u32,
    pub hw0: u16,
    pub hw1: u16,
    /// `DecodedOp` flags.
    pub flags: u8,
    /// Fetch penalty on a non-sequential fetch, as the decode cache holds it.
    pub fetch_wait: u8,
    /// The fetch is sequential to the op before it in the block; unused for
    /// the first op, whose test depends on where the core came from.
    pub seq: bool,
    /// The op may end the block whatever PC it leaves: a sleepy hint.
    pub end: bool,
    /// XIP words this op fetches when it is not the first op: `nw` of them
    /// from `w0` on. After the first op the last-fetched word is known, so
    /// the fetches are too.
    pub nw: u8,
    pub w0: u32,
    /// The op is pure and no hint, so after the first op of a run and
    /// outside an IT group it takes the fast path: no bus access, no
    /// boundary check before the next op, nothing for the idle detector.
    pub fast: bool,
    /// Which handler the fast path calls directly, [`FAST_OTHER`] for the
    /// handler pointer.
    pub grp: u8,
}

/// Handler groups the fast path calls directly, so the compiler can inline
/// the commonest ones.
const FAST_MOV_IMM: u8 = 0;
const FAST_CMP_IMM: u8 = 1;
const FAST_ADD_IMM8: u8 = 2;
const FAST_SUB_IMM8: u8 = 3;
const FAST_ADD_SUB: u8 = 4;
const FAST_LSL_IMM: u8 = 5;
const FAST_LSR_IMM: u8 = 6;
const FAST_DP: u8 = 7;
const FAST_BCOND: u8 = 8;
const FAST_B: u8 = 9;
const FAST_OTHER: u8 = 255;

fn fast_group(hw0: u16, wide: bool) -> u8 {
    if wide {
        return FAST_OTHER;
    }
    match hw0 >> 11 {
        0b00100 => FAST_MOV_IMM,
        0b00101 => FAST_CMP_IMM,
        0b00110 => FAST_ADD_IMM8,
        0b00111 => FAST_SUB_IMM8,
        0b00011 => FAST_ADD_SUB,
        0b00000 => FAST_LSL_IMM,
        0b00001 => FAST_LSR_IMM,
        0b01000 if hw0 & (1 << 10) == 0 => FAST_DP,
        0b11010 | 0b11011 if (hw0 >> 8) & 0xF < 0xE => FAST_BCOND,
        0b11100 => FAST_B,
        _ => FAST_OTHER,
    }
}

impl Op {
    #[inline(always)]
    fn wide(&self) -> bool {
        self.flags & DecodedOp::FLAG_WIDE != 0
    }
    #[inline(always)]
    fn len(&self) -> u32 {
        if self.wide() { 4 } else { 2 }
    }
    #[inline(always)]
    fn has(&self, f: u8) -> bool {
        self.flags & f != 0
    }
}

pub(crate) struct Block {
    /// Entry PC, `u32::MAX` for an empty slot.
    pub pc: u32,
    /// One past the last byte the block covers.
    pub end: u32,
    /// The block is in the XIP windows, so its fetches go through the cache.
    pub xip: bool,
    /// XIP generation after the first op's fetch in a run whose later
    /// fetches all hit and left it unchanged, 0 for none.
    pub replay_gen: u64,
    /// Ops from the entry whose fetches such runs have seen hit at
    /// `replay_gen`; a run replays the fetches of ops 1 to `replay_n - 1`.
    pub replay_n: u8,
    pub ops: Box<[Op]>,
}

impl Block {
    fn empty() -> Self {
        Self { pc: u32::MAX, end: 0, xip: false, replay_gen: 0, replay_n: 0, ops: Box::new([]) }
    }
}

/// Counters for one core.
#[derive(Clone, Copy, Debug, Default)]
pub struct BlockStats {
    pub built: u64,
    pub runs: u64,
    pub ops: u64,
    /// Steps run by the interpreter because no block applied.
    pub interp_steps: u64,
    pub evicted: u64,
    /// Block runs whose XIP fetches were replayed.
    pub replays: u64,
    pub checked: u64,
    /// Blocks check mode could not compare: they faulted, or touched state
    /// the sandbox does not hold.
    pub unchecked: u64,
    pub mismatches: u64,
}

impl BlockStats {
    pub fn add(&mut self, o: &BlockStats) {
        self.built += o.built;
        self.runs += o.runs;
        self.ops += o.ops;
        self.interp_steps += o.interp_steps;
        self.evicted += o.evicted;
        self.replays += o.replays;
        self.checked += o.checked;
        self.unchecked += o.unchecked;
        self.mismatches += o.mismatches;
    }
}

/// Per-core block state.
pub struct BlockCache {
    pub mode: BlockMode,
    pub stats: BlockStats,
    /// First mismatches found in check mode, as printable reports.
    pub reports: Vec<String>,
    slots: Vec<Block>,
    check: Option<Box<Checker>>,
}

/// What one block run did.
pub(crate) struct Exit {
    /// PC of the last instruction run, or of the boundary where an
    /// exception was taken, for the loop-head test.
    pub last_pc: u32,
    /// Some step may have slept the core or queued an invalidation, as
    /// `step_serial`'s return means.
    pub check: bool,
    /// `step_serial` calls the run stands for.
    pub steps: u32,
    /// A step faulted or took an exception.
    pub fault: bool,
}

#[inline(always)]
fn slot(pc: u32) -> usize {
    ((pc >> 1) as usize) & (SLOTS - 1)
}

impl BlockCache {
    pub fn new(mode: BlockMode) -> Self {
        let mut slots = Vec::with_capacity(SLOTS);
        slots.resize_with(SLOTS, Block::empty);
        Self { mode, stats: BlockStats::default(), reports: Vec::new(), slots, check: None }
    }

    /// Drops every block.
    pub fn clear(&mut self) {
        for b in &mut self.slots {
            if b.pc != u32::MAX {
                *b = Block::empty();
                self.stats.evicted += 1;
            }
        }
    }

    /// Evicts the blocks covering any halfword in `addrs`, the addresses
    /// the decode cache drops.
    pub(crate) fn invalidate(&mut self, addrs: &[u32]) {
        for &a in addrs {
            let h = a & !1;
            let mut pc = h.saturating_sub(BLOCK_MAX_BYTES - 2);
            while pc <= h {
                let b = &mut self.slots[slot(pc)];
                if b.pc == pc && h < b.end {
                    *b = Block::empty();
                    self.stats.evicted += 1;
                }
                pc += 2;
            }
        }
    }

    /// Evicts the blocks in the regions of `regions`, a
    /// [`invalidation_regions`] mask.
    pub(crate) fn invalidate_regions(&mut self, regions: u8) {
        if regions == 0 {
            return;
        }
        if regions & invalidation_regions::BULK != 0 {
            self.clear();
            return;
        }
        for b in &mut self.slots {
            let r = (b.pc >> 28) as u8;
            if b.pc != u32::MAX && r < 8 && regions & (1 << r) != 0 {
                *b = Block::empty();
                self.stats.evicted += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Building
// ---------------------------------------------------------------------------

/// The interpreter's handler for an encoding, the arm `execute_thumb16` or
/// `execute_thumb32` would run.
pub(crate) fn resolve<B: CoreBus>(hw0: u16, hw1: u16, wide: bool) -> Handler<B> {
    if !wide {
        return match hw0 >> 11 {
            0b00000 => CortexM33::thumb16_lsl_imm::<B>,
            0b00001 => CortexM33::thumb16_lsr_imm::<B>,
            0b00010 => CortexM33::thumb16_asr_imm::<B>,
            0b00011 => CortexM33::thumb16_add_sub::<B>,
            0b00100 => CortexM33::thumb16_mov_imm::<B>,
            0b00101 => CortexM33::thumb16_cmp_imm::<B>,
            0b00110 => CortexM33::thumb16_add_imm8::<B>,
            0b00111 => CortexM33::thumb16_sub_imm8::<B>,
            0b01000 if hw0 & (1 << 10) == 0 => CortexM33::thumb16_data_processing::<B>,
            0b01000 => CortexM33::thumb16_special_data_bx::<B>,
            0b01001 => CortexM33::thumb16_ldr_literal::<B>,
            0b01010 | 0b01011 => CortexM33::thumb16_load_store_reg::<B>,
            0b01100 => CortexM33::thumb16_str_imm::<B>,
            0b01101 => CortexM33::thumb16_ldr_imm::<B>,
            0b01110 => CortexM33::thumb16_strb_imm::<B>,
            0b01111 => CortexM33::thumb16_ldrb_imm::<B>,
            0b10000 => CortexM33::thumb16_strh_imm::<B>,
            0b10001 => CortexM33::thumb16_ldrh_imm::<B>,
            0b10010 => CortexM33::thumb16_str_sp::<B>,
            0b10011 => CortexM33::thumb16_ldr_sp::<B>,
            0b10100 => CortexM33::thumb16_adr::<B>,
            0b10101 => CortexM33::thumb16_add_sp_imm::<B>,
            0b10110 | 0b10111 => CortexM33::thumb16_misc::<B>,
            0b11000 => CortexM33::thumb16_stm::<B>,
            0b11001 => CortexM33::thumb16_ldm::<B>,
            0b11010 | 0b11011 => CortexM33::thumb16_cond_branch_svc::<B>,
            0b11100 => CortexM33::thumb16_branch::<B>,
            _ => CortexM33::thumb16_undefined::<B>,
        };
    }
    let op1 = (hw0 >> 11) & 0x3;
    let op2 = ((hw0 >> 4) & 0x7F) as u32;
    let op = (hw1 >> 15) & 0x1;
    match op1 {
        0b01 => match op2 >> 5 {
            0b00 if op2 & 0x04 == 0 => CortexM33::thumb32_ldm_stm::<B>,
            0b00 => CortexM33::thumb32_load_store_dual::<B>,
            0b01 => CortexM33::thumb32_dp_shifted_reg::<B>,
            _ => CortexM33::thumb32_coprocessor::<B>,
        },
        0b10 if op == 0 && op2 & 0x20 == 0 => CortexM33::thumb32_dp_modified_imm::<B>,
        0b10 if op == 0 => CortexM33::thumb32_dp_plain_imm::<B>,
        0b10 => CortexM33::thumb32_branch_misc::<B>,
        0b11 if op2 & 0x40 != 0 => CortexM33::thumb32_coprocessor::<B>,
        0b11 if op2 & 0x20 == 0 => CortexM33::thumb32_load_store_single::<B>,
        0b11 if op2 & 0x10 == 0 => CortexM33::thumb32_dp_register::<B>,
        0b11 if op2 & 0x08 == 0 => CortexM33::thumb32_multiply::<B>,
        0b11 => CortexM33::thumb32_long_multiply::<B>,
        _ => CortexM33::thumb32_undefined::<B>,
    }
}

/// Where the path goes after a branch: `Some(next pc)` when the block
/// follows it, `None` when the branch ends the block. A block follows only
/// forward branches: B to its target, and a conditional branch, B.cond,
/// B.W cond, CBZ or CBNZ, to its fall-through, leaving the block when taken.
fn follow(hw0: u16, hw1: u16, wide: bool, pc: u32) -> Option<Option<u32>> {
    let next = pc.wrapping_add(if wide { 4 } else { 2 });
    if !wide {
        match hw0 >> 11 {
            // B T2.
            0b11100 => {
                let off = (((hw0 & 0x7FF) as i32) << 21) >> 20;
                return Some((off >= 0).then(|| pc.wrapping_add(4).wrapping_add(off as u32)));
            }
            // B.cond T1; 0xDE UDF and 0xDF SVC end the block.
            0b11010 | 0b11011 => {
                let cond = (hw0 >> 8) & 0xF;
                if cond >= 0xE {
                    return Some(None);
                }
                let off = (((hw0 & 0xFF) as i32) << 24) >> 23;
                return Some((off >= 0).then_some(next));
            }
            // CBZ, CBNZ: always forward.
            0b10110 | 0b10111 if hw0 & 0xF500 == 0xB100 => return Some(Some(next)),
            _ => return None,
        }
    }
    // B.W T3 conditional and T4 unconditional.
    if hw0 & 0xF800 == 0xF000 && hw1 & 0xD000 == 0x8000 && (hw0 >> 6) & 0xE != 0xE {
        let s = ((hw0 >> 10) & 1) as i32;
        let imm = (s << 20) | (((hw1 >> 11) & 1) as i32) << 19 | (((hw1 >> 13) & 1) as i32) << 18
            | (((hw0 & 0x3F) as i32) << 12) | (((hw1 & 0x7FF) as i32) << 1);
        let off = (imm << 11) >> 11;
        return Some((off >= 0).then_some(next));
    }
    if hw0 & 0xF800 == 0xF000 && hw1 & 0xD000 == 0x9000 {
        let s = ((hw0 >> 10) & 1) as u32;
        let j1 = ((hw1 >> 13) & 1) as u32;
        let j2 = ((hw1 >> 11) & 1) as u32;
        let i1 = (j1 ^ s) ^ 1;
        let i2 = (j2 ^ s) ^ 1;
        let imm = (s << 24) | (i1 << 23) | (i2 << 22) | (((hw0 & 0x3FF) as u32) << 12) | (((hw1 & 0x7FF) as u32) << 1);
        let off = ((imm << 7) as i32) >> 7;
        return Some((off >= 0).then(|| next.wrapping_add(off as u32)));
    }
    None
}

/// The encoding may write PC, so a block never goes on past it: BX, BLX
/// and the high-register ADD and MOV to PC, POP and LDM with PC, BL, LDR to
/// PC, TBB and TBH, SVC, UDF and BKPT, the hints, and the system
/// instructions that change what the scheduler checks: MSR, CPS, ISB.
fn writes_pc_or_state(hw0: u16, hw1: u16, wide: bool) -> bool {
    if !wide {
        return match hw0 >> 8 {
            0x44 | 0x46 => hw0 & 0x87 == 0x87,
            0x47 => true,
            0xBD => true,
            0xBE => true,
            0xBF => hw0 & 0xF == 0,
            0xB6 => true,
            _ => false,
        };
    }
    // BL, BLX imm, misc control: MSR, CPS, ISB, hints, and B.W forms that
    // `follow` did not take.
    if hw0 & 0xF800 == 0xF000 && hw1 & 0x8000 != 0 {
        return true;
    }
    // LDM / POP.W with PC.
    if hw0 & 0xFE50 == 0xE810 && hw1 & 0x8000 != 0 {
        return true;
    }
    // LDR to PC, any form; TBB, TBH.
    if hw0 & 0xFE00 == 0xF800 && hw0 & 0x0070 == 0x0050 && hw1 >> 12 == 0xF {
        return true;
    }
    if hw0 & 0xFFF0 == 0xE8D0 && hw1 & 0xFFE0 == 0xF000 {
        return true;
    }
    // LDRD into PC is UNPREDICTABLE; RFE, SRS: unhandled here.
    false
}

impl CortexM33 {
    /// The decoded instruction at `pc` as the interpreter would run it: the
    /// decode cache's entry when it holds one, else from memory.
    fn block_decode(&self, bus: &Bus, pc: u32) -> Option<DecodedOp> {
        let e = self.decode_cache_get(((pc >> 1) as usize) & (crate::bus::DECODE_CACHE_SIZE - 1));
        if e.tag == pc {
            return Some(e);
        }
        let hw0 = bus.peek_code16(pc)?;
        let wide = hw0 >= 0xE800;
        let hw1 = if wide { bus.peek_code16(pc.wrapping_add(2))? } else { 0 };
        Some(super::decode::decoded_op(pc, hw0, hw1, 0))
    }

    fn build_block(&self, bus: &mut Bus, pc: u32) -> Option<Block> {
        let region = pc >> 28;
        if region != 0x1 && region != 0x2 {
            return None;
        }
        let page_end = (pc | 0x3FF).wrapping_add(1);
        let mut ops: Vec<Op> = Vec::with_capacity(BLOCK_MAX_OPS);
        let mut cur = pc;
        let mut end = pc;
        let mut prev_last: Option<u32> = None;
        while ops.len() < BLOCK_MAX_OPS {
            if Some(cur) == self.bootrom_reboot_hook_pc_s || Some(cur) == self.bootrom_reboot_hook_pc_ns {
                break;
            }
            let Some(d) = self.block_decode(bus, cur) else { break };
            let wide = d.is_wide();
            let len = if wide { 4 } else { 2 };
            if page_end == 0 || cur.wrapping_add(len) > page_end || cur.wrapping_add(len).wrapping_sub(pc) > BLOCK_MAX_BYTES {
                break;
            }
            let seq = prev_last.is_some_and(|l| cur == l.wrapping_add(2) || cur == l.wrapping_add(4));
            let last_hw = if wide { cur + 2 } else { cur };
            let (nw, w0) = match prev_last {
                Some(l) if cur & !3 == l & !3 => ((last_hw & !3 != cur & !3) as u8, last_hw & !3),
                _ => (1 + (last_hw & !3 != cur & !3) as u8, cur & !3),
            };
            let sleepy = d.is_sleepy();
            let op = Op {
                h: resolve::<Bus>(d.hw0, d.hw1, wide),
                pc: cur,
                hw0: d.hw0,
                hw1: d.hw1,
                flags: d.flags,
                fetch_wait: d.fetch_wait,
                seq,
                end: sleepy,
                nw,
                w0,
                fast: d.is_pure() && !sleepy,
                grp: fast_group(d.hw0, wide),
            };
            ops.push(op);
            prev_last = Some(if wide { cur + 2 } else { cur });
            end = end.max(cur + len);
            if sleepy {
                break;
            }
            match follow(d.hw0, d.hw1, wide, cur) {
                Some(Some(t)) => cur = t,
                Some(None) => break,
                None if writes_pc_or_state(d.hw0, d.hw1, wide) => break,
                None => cur += len,
            }
        }
        if ops.is_empty() {
            return None;
        }
        // Stores to these pages must queue invalidations, as for decode-cache
        // entries.
        for op in ops.iter() {
            bus.note_code_fetch(op.pc);
        }
        Some(Block { pc, end, xip: region == 0x1, replay_gen: 0, replay_n: 0, ops: ops.into_boxed_slice() })
    }

    /// One scheduler step in block mode: the block at PC, or one interpreter
    /// step when none applies. Returns the PC of the last instruction run and
    /// `step_serial`'s check flag.
    pub(crate) fn run_blocks(&mut self, bus: &mut Bus, target: u64) -> (u32, bool) {
        let pc = self.regs.pc();
        let Some(mut bc) = self.blocks.take() else {
            return (pc, self.step_serial(bus));
        };
        let i = slot(pc);
        if bc.slots[i].pc != pc {
            match self.build_block(bus, pc) {
                Some(b) => {
                    bc.slots[i] = b;
                    bc.stats.built += 1;
                }
                None => {
                    bc.stats.interp_steps += 1;
                    self.blocks = Some(bc);
                    return (pc, self.step_serial(bus));
                }
            }
        }
        let r = if bc.mode == BlockMode::Check {
            self.run_checked(bus, &mut bc, i, target)
        } else {
            let blk = &mut bc.slots[i];
            let r = self.exec_block(bus, blk, target);
            bc.stats.replays += r.1 as u64;
            r.0
        };
        bc.stats.runs += 1;
        bc.stats.ops += r.steps as u64;
        self.blocks = Some(bc);
        (r.last_pc, r.check)
    }

    /// Runs `blk` from its entry until it ends, leaves its path or reaches
    /// `target`. Returns the exit and whether the XIP fetches were replayed.
    #[inline(always)]
    pub(crate) fn exec_block<B: BlockBus>(&mut self, bus: &mut B, blk: &mut Block, target: u64) -> (Exit, bool) {
        let core = self.core_id as usize;
        let n = blk.ops.len();
        // The first op's fetch depends on where the core came from, so it is
        // always charged; the later ops' words are fixed, so after the first
        // fetch the cache state alone says whether they hit.
        let mut gen0 = 0;
        let mut replayed = false;
        let mut replay = false;
        let mut pend: u32 = 0;
        let mut all_hit = true;
        let mut ex = Exit { last_pc: blk.pc, check: false, steps: 0, fault: false };
        let mut k = 0;
        // Only an op that is not pure can change what the boundary checks
        // see: the IRQ lines and the NVIC and ICSR pend bits. Ops that change
        // the masks, CPS and MSR, end their block.
        let mut boundary = true;
        // The cycle the last op started at, which the interpreter leaves as
        // the bus's `now` for exception entry and the next fetch.
        let mut op_start = self.cycles;
        let mut ran = false;
        let mut fetched = 0usize;
        // Instructions and decode-execute cycles of fast ops, added at exit.
        let mut fast_n: u64 = 0;
        let mut fast_cycles: u64 = 0;
        loop {
            let op = &blk.ops[k];
            if !boundary && op.fast && self.it_state & 0xF == 0 {
                // A pure op after a pure op, outside IT: what step_serial and
                // decode_execute do for it, less what cannot apply. With no
                // bus access since the last boundary check, there is nothing
                // new to check.
                bus.mark_step();
                let pc = op.pc;
                if replay && k >= blk.replay_n as usize {
                    if pend != 0 {
                        bus.xip().replay_hits(pend, self.xip_word >> 3);
                        pend = 0;
                    }
                    replay = false;
                }
                fetched = k + 1;
                op_start = self.cycles;
                let mut xip_wait = 0;
                if blk.xip && op.nw != 0 {
                    if replay {
                        for i in 0..op.nw as u32 {
                            bus.fetch_replayed(op.w0 + 4 * i);
                        }
                        pend += op.nw as u32;
                    } else {
                        bus.set_now(op_start);
                        for i in 0..op.nw as u32 {
                            let (w, hit) = bus.fetch_word(op.w0 + 4 * i);
                            xip_wait += w;
                            all_hit &= hit;
                        }
                    }
                    self.xip_word = op.w0 + 4 * (op.nw as u32 - 1);
                }
                #[cfg(feature = "histogram")]
                self.hist.record(pc, op.hw0, op.hw1, op.wide(), false);
                self.current_instr_addr = pc;
                self.last_fetch_addr = if op.wide() { pc.wrapping_add(2) } else { pc };
                self.regs.set_pc(pc.wrapping_add(op.len()));
                let c = B::call_fast(self, op, bus);
                let mut cycles = c + if op.seq { 0 } else { op.fetch_wait as u32 } + xip_wait;
                ex.steps += 1;
                ex.last_pc = pc;
                k += 1;
                if let Some(f) = self.pending_fault.take() {
                    // A pure op can fault only as an undefined encoding or a
                    // divide by zero with the trap on.
                    bus.set_now(op_start);
                    cycles = self.deliver_fault(f, bus);
                    self.idle_dirty = true;
                    self.irq_check_due = true;
                    ex.check = true;
                    ex.fault = true;
                    fast_n += 1;
                    fast_cycles += cycles as u64;
                    self.cycles = self.cycles.wrapping_add(cycles as u64);
                    break;
                }
                fast_n += 1;
                fast_cycles += cycles as u64;
                self.cycles = self.cycles.wrapping_add(cycles as u64);
                boundary = false;
                if k == n || self.regs.pc() != blk.ops[k].pc || self.cycles >= target {
                    break;
                }
                continue;
            }
            let op = *op;
            bus.mark_step();
            // The instruction boundary, as step_serial makes it.
            if self.irq_check_due {
                self.irq_check_due = false;
                let pending = self.atomics.take_irq_pending(core);
                bus.note_merge(pending);
                if pending != 0 {
                    self.ppb.merge_irq_pending(pending);
                }
            }
            if boundary && self.ppb.exception_may_be_pending() {
                if ran {
                    bus.set_now(op_start);
                }
                if pend != 0 {
                    bus.xip().replay_hits(pend, self.xip_word >> 3);
                    pend = 0;
                }
                if let Some(cost) = self.try_take_any_pending_exception(bus) {
                    self.cycles = self.cycles.wrapping_add(cost as u64);
                    self.irq_check_due = true;
                    self.idle_dirty = true;
                    ex.steps += 1;
                    ex.last_pc = op.pc;
                    ex.check = true;
                    ex.fault = true;
                    break;
                }
            }
            self.op_store_changed = false;

            // decode_execute.
            let pc = op.pc;
            let wide = op.wide();
            self.current_instr_addr = pc;
            let seq = if k == 0 {
                let l = self.last_fetch_addr;
                pc == l.wrapping_add(2) || pc == l.wrapping_add(4)
            } else {
                op.seq
            };
            self.last_fetch_addr = if wide { pc.wrapping_add(2) } else { pc };
            op_start = self.cycles;
            ran = true;
            if replay && k >= blk.replay_n as usize {
                // Past the ops seen hitting: look the rest up.
                if pend != 0 {
                    bus.xip().replay_hits(pend, self.xip_word >> 3);
                    pend = 0;
                }
                replay = false;
            }
            fetched = k + 1;
            let pure = op.has(DecodedOp::FLAG_PURE);
            if !pure || (blk.xip && (k == 0 || !replay)) {
                bus.set_now(op_start);
            }
            let mut xip_wait = 0;
            if blk.xip {
                if k == 0 {
                    let last_hw = if wide { pc.wrapping_add(2) } else { pc };
                    for word in [pc & !3, last_hw & !3] {
                        if word != self.xip_word {
                            self.xip_word = word;
                            xip_wait += bus.fetch_word(word).0;
                        }
                    }
                    gen0 = bus.xip().generation;
                    replayed = blk.replay_gen == gen0 && blk.replay_n > 1 && bus.xip().enabled;
                    replay = replayed;
                } else if op.nw != 0 {
                    for i in 0..op.nw as u32 {
                        let word = op.w0 + 4 * i;
                        self.xip_word = word;
                        if replay {
                            bus.fetch_replayed(word);
                        } else {
                            let (w, hit) = bus.fetch_word(word);
                            xip_wait += w;
                            all_hit &= hit;
                        }
                    }
                    if replay {
                        pend += op.nw as u32;
                    }
                }
            } else {
                self.xip_word = u32::MAX;
            }
            let in_it = self.it_state & 0xF != 0;
            let cond_passed = if in_it { self.regs.condition_passed((self.it_state >> 4) & 0xF) } else { true };
            #[cfg(feature = "histogram")]
            self.hist.record(pc, op.hw0, op.hw1, wide, in_it);
            let penalty = if seq { 0 } else { op.fetch_wait as u32 };
            if !pure {
                if pend != 0 {
                    bus.xip().replay_hits(pend, self.xip_word >> 3);
                    pend = 0;
                }
                bus.reset_extra_wait_states();
                bus.add_extra_wait_states(penalty);
                bus.add_extra_wait_states(xip_wait);
            }
            self.regs.set_pc(pc.wrapping_add(op.len()));
            let saved_flags = if in_it && !wide { self.regs.xpsr & 0xF800_0000 } else { 0 };
            let c = if cond_passed { B::call(self, &op, bus) } else { 1 };
            if in_it && !wide && cond_passed && !op.has(DecodedOp::FLAG_FLAG_ONLY) {
                self.regs.xpsr = (self.regs.xpsr & !0xF800_0000) | saved_flags;
            }
            if in_it {
                self.advance_it_state();
            }
            let mut cycles = if pure { c + penalty + xip_wait } else { c + bus.extra_wait_states() };

            // step_serial after decode_execute.
            let sleepy = op.has(DecodedOp::FLAG_SLEEPY);
            let mut check = !pure || sleepy;
            let idle_op = op.has(DecodedOp::FLAG_IDLE_CLEAN) || (op.has(DecodedOp::FLAG_IDLE_STORE) && !self.op_store_changed);
            if check && !(idle_op && !sleepy) {
                self.idle_dirty = true;
            }
            let mut fault = false;
            if !pure {
                let mut fault_handled = false;
                if bus.bus_fault(self.core_id) {
                    fault_handled = true;
                    fault = true;
                    self.idle_dirty = true;
                    let busfault_ena = self.ppb.shcsr & (1 << 17) != 0;
                    self.ppb.cfsr |= (1 << 9) | (1 << 15);
                    self.ppb.bfar = bus.bus_fault_addr(self.core_id);
                    bus.clear_bus_fault(self.core_id);
                    if busfault_ena {
                        cycles = self.enter_exception(5, bus);
                    } else {
                        self.ppb.hfsr |= 1 << 30;
                        cycles = self.enter_exception(3, bus);
                    }
                }
                if !fault_handled {
                    if let Some(f) = self.pending_fault.take() {
                        cycles = self.deliver_fault(f, bus);
                        self.idle_dirty = true;
                        fault = true;
                    }
                } else {
                    self.pending_fault = None;
                }
            } else if let Some(f) = self.pending_fault.take() {
                bus.set_now(op_start);
                cycles = self.deliver_fault(f, bus);
                check = true;
                self.idle_dirty = true;
                fault = true;
            }
            self.counters.decode_execute_cycles += cycles as u64;
            self.counters.instructions += 1;
            self.cycles = self.cycles.wrapping_add(cycles as u64);
            self.irq_check_due |= check;
            ex.check |= check;
            ex.fault |= fault;
            ex.steps += 1;
            ex.last_pc = pc;
            boundary = check;

            if replay && !pure && bus.xip().generation != gen0 {
                // A data access changed the cache: the hits recorded are no
                // longer known; look the rest up.
                replay = false;
            }
            k += 1;
            if k == n {
                break;
            }
            if fault
                || op.end
                || self.regs.pc() != blk.ops[k].pc
                || (check && (bus.inval_pending() || self.atomics.is_halted(core) || self.atomics.is_wfe_waiting(core)))
                || self.cycles >= target
            {
                break;
            }
        }
        if pend != 0 {
            bus.xip().replay_hits(pend, self.xip_word >> 3);
        }
        self.counters.instructions += fast_n;
        self.counters.decode_execute_cycles += fast_cycles;
        if ran {
            bus.set_now(op_start);
        }
        if blk.xip && ran && all_hit && bus.xip().generation == gen0 {
            if blk.replay_gen == gen0 {
                blk.replay_n = blk.replay_n.max(fetched as u8);
            } else {
                blk.replay_gen = gen0;
                blk.replay_n = fetched as u8;
            }
        }
        (ex, replayed)
    }
}

// ---------------------------------------------------------------------------
// The bus a block runs against
// ---------------------------------------------------------------------------

/// What [`CortexM33::exec_block`] needs beyond [`CoreBus`].
pub(crate) trait BlockBus: CoreBus + Sized {
    /// Runs `op`'s handler.
    fn call(core: &mut CortexM33, op: &Op, bus: &mut Self) -> u32;
    /// Runs a fast op's handler.
    #[inline(always)]
    fn call_fast(core: &mut CortexM33, op: &Op, bus: &mut Self) -> u32 {
        Self::call(core, op, bus)
    }
    fn xip(&mut self) -> &mut XipTiming;
    /// Charges the fetch of XIP word `word`: wait states, and whether it hit.
    fn fetch_word(&mut self, word: u32) -> (u32, bool);
    /// A fetch of `word` the block counts as a replayed hit.
    #[inline(always)]
    fn fetch_replayed(&mut self, _word: u32) {}
    /// A store queued a decode-cache invalidation.
    fn inval_pending(&self) -> bool;
    /// The IRQ bits merged at a boundary, 0 for none.
    #[inline(always)]
    fn note_merge(&mut self, _pending: u64) {}
    /// An instruction starts.
    #[inline(always)]
    fn mark_step(&mut self) {}
}

impl BlockBus for Bus {
    #[inline(always)]
    fn call(core: &mut CortexM33, op: &Op, bus: &mut Self) -> u32 {
        (op.h)(core, op.hw0, op.hw1, bus)
    }
    #[inline(always)]
    fn call_fast(core: &mut CortexM33, op: &Op, bus: &mut Self) -> u32 {
        let h = op.hw0;
        match op.grp {
            FAST_MOV_IMM => core.thumb16_mov_imm(h, 0, bus),
            FAST_CMP_IMM => core.thumb16_cmp_imm(h, 0, bus),
            FAST_ADD_IMM8 => core.thumb16_add_imm8(h, 0, bus),
            FAST_SUB_IMM8 => core.thumb16_sub_imm8(h, 0, bus),
            FAST_ADD_SUB => core.thumb16_add_sub(h, 0, bus),
            FAST_LSL_IMM => core.thumb16_lsl_imm(h, 0, bus),
            FAST_LSR_IMM => core.thumb16_lsr_imm(h, 0, bus),
            FAST_DP => core.thumb16_data_processing(h, 0, bus),
            FAST_BCOND => core.thumb16_cond_branch_svc(h, 0, bus),
            FAST_B => core.thumb16_branch(h, 0, bus),
            _ => (op.h)(core, op.hw0, op.hw1, bus),
        }
    }
    #[inline(always)]
    fn xip(&mut self) -> &mut XipTiming {
        &mut self.xip
    }
    #[inline(always)]
    fn fetch_word(&mut self, word: u32) -> (u32, bool) {
        let h0 = self.xip.stats.hits;
        let w = self.xip.access(&self.qmi_regs, word, 4, false, self.xip_now);
        (w, self.xip.stats.hits == h0 + 1)
    }
    #[inline(always)]
    fn inval_pending(&self) -> bool {
        !self.pending_cache_invalidations.is_empty() || self.pending_invalidation_regions != 0
    }
}

// ---------------------------------------------------------------------------
// Check mode
// ---------------------------------------------------------------------------

/// What the block run did that the sandbox replays or compares.
#[derive(Default)]
struct CheckLog {
    /// Plain SRAM bytes the block stored, with the value each held first.
    sram_old: HashMap<u32, u8>,
    /// Other reads in order: addr, size, value, wait states added, fault.
    reads: Vec<(u32, u32, u32, u32, Option<u32>)>,
    /// Other writes in order: addr, size, value, wait states added, fault.
    writes: Vec<(u32, u32, u32, u32, Option<u32>)>,
    /// XIP fetches in order: word, wait states.
    fetches: Vec<(u32, u32)>,
    /// GPIO register writes by coprocessor ops, in order: which, value.
    gpio_writes: Vec<(u8, u32)>,
    /// IRQ bits merged before each step.
    merges: Vec<u64>,
    /// A replayed fetch the cache would not have hit in its MRU way.
    bad_replay: Option<u32>,
    /// The block touched state the sandbox does not hold.
    opaque: bool,
}

impl CheckLog {
    fn clear(&mut self) {
        self.sram_old.clear();
        self.reads.clear();
        self.writes.clear();
        self.fetches.clear();
        self.gpio_writes.clear();
        self.merges.clear();
        self.bad_replay = None;
        self.opaque = false;
    }
}

/// The scratch core and log check mode reuses.
struct Checker {
    scratch: Box<CortexM33>,
    log: CheckLog,
}

/// Plain SRAM: the main alias, whole access inside SRAM.
#[inline(always)]
fn plain_sram(addr: u32, size: u32) -> bool {
    addr >> 24 == 0x20 && (addr & 0x00FF_FFFF) + size <= SRAM_SIZE as u32
}

/// The real bus during a checked run: forwards everything and logs what the
/// sandbox needs.
struct LogBus<'a> {
    bus: &'a mut Bus,
    log: &'a mut CheckLog,
}

impl LogBus<'_> {
    fn read(&mut self, addr: u32, size: u32, core: u8, f: impl FnOnce(&mut Bus) -> u32) -> u32 {
        if plain_sram(addr, size) {
            return f(self.bus);
        }
        let w0 = self.bus.extra_wait_states();
        let v = f(self.bus);
        let fault = self.bus.bus_fault(core as usize).then(|| self.bus.bus_fault_addr(core as usize));
        self.log.reads.push((addr, size, v, self.bus.extra_wait_states() - w0, fault));
        v
    }
    fn write(&mut self, addr: u32, size: u32, val: u32, core: u8, f: impl FnOnce(&mut Bus)) {
        if plain_sram(addr, size) {
            let off = addr & 0x00FF_FFFF;
            for i in 0..size {
                let b = self.bus.memory.sram_read8(off + i);
                self.log.sram_old.entry(addr + i).or_insert(b);
            }
            f(self.bus);
            return;
        }
        if addr >> 28 == 0x2 || addr >> 28 == 0x8 {
            // SRAM through an atomic alias: the sandbox's SRAM view would miss it.
            self.log.opaque = true;
        }
        let w0 = self.bus.extra_wait_states();
        f(self.bus);
        let fault = self.bus.bus_fault(core as usize).then(|| self.bus.bus_fault_addr(core as usize));
        self.log.writes.push((addr, size, val, self.bus.extra_wait_states() - w0, fault));
    }
}

impl CoreBus for LogBus<'_> {
    fn read8(&mut self, addr: u32, core: u8) -> u8 {
        self.read(addr, 1, core, |b| b.read8(addr, core) as u32) as u8
    }
    fn read16(&mut self, addr: u32, core: u8) -> u16 {
        self.read(addr, 2, core, |b| b.read16(addr, core) as u32) as u16
    }
    fn read32(&mut self, addr: u32, core: u8) -> u32 {
        self.read(addr, 4, core, |b| b.read32(addr, core))
    }
    fn write8(&mut self, addr: u32, val: u8, core: u8) {
        self.write(addr, 1, val as u32, core, |b| b.write8(addr, val, core))
    }
    fn write16(&mut self, addr: u32, val: u16, core: u8) {
        self.write(addr, 2, val as u32, core, |b| b.write16(addr, val, core))
    }
    fn write32(&mut self, addr: u32, val: u32, core: u8) {
        self.write(addr, 4, val, core, |b| b.write32(addr, val, core))
    }
    fn set_active_pc(&mut self, pc: u32, core: u8) {
        CoreBus::set_active_pc(self.bus, pc, core)
    }
    fn note_code_fetch(&mut self, pc: u32) {
        CoreBus::note_code_fetch(self.bus, pc)
    }
    fn sram_peek(&self, addr: u32, size: u32) -> Option<u32> {
        CoreBus::sram_peek(self.bus, addr, size)
    }
    fn bus_fault(&self, core: u8) -> bool {
        CoreBus::bus_fault(self.bus, core)
    }
    fn bus_fault_addr(&self, core: u8) -> u32 {
        CoreBus::bus_fault_addr(self.bus, core)
    }
    fn clear_bus_fault(&mut self, core: u8) {
        CoreBus::clear_bus_fault(self.bus, core)
    }
    fn set_burst_mode(&mut self, on: bool) {
        CoreBus::set_burst_mode(self.bus, on)
    }
    fn add_extra_wait_states(&mut self, n: u32) {
        CoreBus::add_extra_wait_states(self.bus, n)
    }
    fn take_extra_wait_states(&mut self) -> u32 {
        CoreBus::take_extra_wait_states(self.bus)
    }
    fn atomics(&self) -> &Arc<CoreAtomics> {
        CoreBus::atomics(self.bus)
    }
    fn gpio_read_out(&self) -> u32 {
        CoreBus::gpio_read_out(self.bus)
    }
    fn gpio_write_out(&mut self, val: u32) {
        self.log.opaque = true;
        self.log.gpio_writes.push((0, val));
        CoreBus::gpio_write_out(self.bus, val)
    }
    fn gpio_set_out(&mut self, mask: u32) {
        self.log.opaque = true;
        self.log.gpio_writes.push((1, mask));
        CoreBus::gpio_set_out(self.bus, mask)
    }
    fn gpio_clear_out(&mut self, mask: u32) {
        self.log.opaque = true;
        self.log.gpio_writes.push((2, mask));
        CoreBus::gpio_clear_out(self.bus, mask)
    }
    fn gpio_xor_out(&mut self, mask: u32) {
        self.log.opaque = true;
        self.log.gpio_writes.push((3, mask));
        CoreBus::gpio_xor_out(self.bus, mask)
    }
    fn gpio_read_oe(&self) -> u32 {
        CoreBus::gpio_read_oe(self.bus)
    }
    fn gpio_write_oe(&mut self, val: u32) {
        self.log.opaque = true;
        self.log.gpio_writes.push((4, val));
        CoreBus::gpio_write_oe(self.bus, val)
    }
    fn gpio_set_oe(&mut self, mask: u32) {
        self.log.opaque = true;
        self.log.gpio_writes.push((5, mask));
        CoreBus::gpio_set_oe(self.bus, mask)
    }
    fn gpio_clear_oe(&mut self, mask: u32) {
        self.log.opaque = true;
        self.log.gpio_writes.push((6, mask));
        CoreBus::gpio_clear_oe(self.bus, mask)
    }
    fn gpio_xor_oe(&mut self, mask: u32) {
        self.log.opaque = true;
        self.log.gpio_writes.push((7, mask));
        CoreBus::gpio_xor_oe(self.bus, mask)
    }
    fn gpio_read_in(&self) -> u32 {
        CoreBus::gpio_read_in(self.bus)
    }
    fn extra_wait_states(&self) -> u32 {
        CoreBus::extra_wait_states(self.bus)
    }
    fn reset_extra_wait_states(&mut self) {
        CoreBus::reset_extra_wait_states(self.bus)
    }
    fn last_fetch_addr(&self) -> u32 {
        CoreBus::last_fetch_addr(self.bus)
    }
    fn set_now(&mut self, cycle: u64) {
        CoreBus::set_now(self.bus, cycle)
    }
    fn xip_fetch_wait(&mut self, addr: u32) -> u32 {
        CoreBus::xip_fetch_wait(self.bus, addr)
    }
    fn set_ifetch(&mut self, on: bool) {
        CoreBus::set_ifetch(self.bus, on)
    }
    fn set_last_fetch_addr(&mut self, addr: u32) {
        CoreBus::set_last_fetch_addr(self.bus, addr)
    }
    fn mmio_trace_enabled(&self) -> bool {
        false
    }
    fn emit_mmio_trace(&mut self, _rw: char, _size: u32, _addr: u32, _val: u32, _core: u8) {}
}

impl BlockBus for LogBus<'_> {
    fn call(core: &mut CortexM33, op: &Op, bus: &mut Self) -> u32 {
        if op.wide() && op.hw0 & 0xEC00 == 0xEC00 && (op.hw1 >> 8) & 0xF == 7 {
            // RCP state lives in the shared atomics, which the sandbox does not hold.
            bus.log.opaque = true;
        }
        resolve::<Self>(op.hw0, op.hw1, op.wide())(core, op.hw0, op.hw1, bus)
    }
    fn xip(&mut self) -> &mut XipTiming {
        &mut self.bus.xip
    }
    fn fetch_word(&mut self, word: u32) -> (u32, bool) {
        let r = BlockBus::fetch_word(self.bus, word);
        self.log.fetches.push((word, r.0));
        r
    }
    fn fetch_replayed(&mut self, word: u32) {
        if !self.bus.xip.would_hit_mru(word) && self.log.bad_replay.is_none() {
            self.log.bad_replay = Some(word);
        }
        self.log.fetches.push((word, 0));
    }
    fn inval_pending(&self) -> bool {
        BlockBus::inval_pending(self.bus)
    }
    fn note_merge(&mut self, pending: u64) {
        if let Some(m) = self.log.merges.last_mut() {
            *m |= pending;
        }
    }
    fn mark_step(&mut self) {
        self.log.merges.push(0);
    }
}

/// The interpreter's bus in check mode: SRAM as it was at block entry plus
/// its own stores, flash from the real bus, everything else replayed from
/// the block's log.
struct Sandbox<'a> {
    bus: &'a Bus,
    log: &'a CheckLog,
    atomics: Arc<CoreAtomics>,
    sram_new: HashMap<u32, u8>,
    reads: usize,
    writes: usize,
    fetches: usize,
    gpio_writes: usize,
    wait: u32,
    fault: Option<u32>,
    ifetch: bool,
    gpio_out: u32,
    gpio_oe: u32,
    /// First divergence from the log.
    err: Option<String>,
}

impl Sandbox<'_> {
    fn sram_byte(&self, a: u32) -> u8 {
        if let Some(v) = self.sram_new.get(&a) {
            return *v;
        }
        if let Some(v) = self.log.sram_old.get(&a) {
            return *v;
        }
        self.bus.memory.sram_read8(a & 0x00FF_FFFF)
    }
    fn fail(&mut self, s: String) {
        if self.err.is_none() {
            self.err = Some(s);
        }
    }
    fn read(&mut self, addr: u32, size: u32) -> u32 {
        if plain_sram(addr, size) {
            let mut v = 0;
            for i in 0..size {
                v |= (self.sram_byte(addr + i) as u32) << (8 * i);
            }
            return v;
        }
        if self.ifetch {
            return match self.bus.peek_code16(addr) {
                Some(v) => v as u32,
                None => {
                    self.fail(format!("code fetch at {addr:08x} outside peekable memory"));
                    0
                }
            };
        }
        let Some(&(a, s, v, w, f)) = self.log.reads.get(self.reads) else {
            self.fail(format!("interpreter read {addr:08x}/{size} the block did not"));
            return 0;
        };
        self.reads += 1;
        if a != addr || s != size {
            self.fail(format!("read {addr:08x}/{size}, block read {a:08x}/{s}"));
        }
        self.wait += w;
        if let Some(fa) = f {
            self.fault = Some(fa);
        }
        v
    }
    fn write(&mut self, addr: u32, size: u32, val: u32) {
        if plain_sram(addr, size) {
            for i in 0..size {
                self.sram_new.insert(addr + i, (val >> (8 * i)) as u8);
            }
            return;
        }
        let Some(&(a, s, v, w, f)) = self.log.writes.get(self.writes) else {
            self.fail(format!("interpreter wrote {addr:08x}/{size}={val:08x} the block did not"));
            return;
        };
        self.writes += 1;
        if a != addr || s != size || v != val {
            self.fail(format!("write {addr:08x}/{size}={val:08x}, block wrote {a:08x}/{s}={v:08x}"));
        }
        self.wait += w;
        if let Some(fa) = f {
            self.fault = Some(fa);
        }
    }
    fn gpio_write(&mut self, kind: u8, val: u32) {
        match self.log.gpio_writes.get(self.gpio_writes) {
            Some(&(k, v)) if k == kind && v == val => {}
            other => self.fail(format!("gpio write {kind}={val:08x}, block {other:?}")),
        }
        self.gpio_writes += 1;
    }
}

impl CoreBus for Sandbox<'_> {
    fn read8(&mut self, addr: u32, _core: u8) -> u8 {
        self.read(addr, 1) as u8
    }
    fn read16(&mut self, addr: u32, _core: u8) -> u16 {
        self.read(addr, 2) as u16
    }
    fn read32(&mut self, addr: u32, _core: u8) -> u32 {
        self.read(addr, 4)
    }
    fn write8(&mut self, addr: u32, val: u8, _core: u8) {
        self.write(addr, 1, val as u32)
    }
    fn write16(&mut self, addr: u32, val: u16, _core: u8) {
        self.write(addr, 2, val as u32)
    }
    fn write32(&mut self, addr: u32, val: u32, _core: u8) {
        self.write(addr, 4, val)
    }
    fn set_active_pc(&mut self, _pc: u32, _core: u8) {}
    fn sram_peek(&self, addr: u32, size: u32) -> Option<u32> {
        if !plain_sram(addr, size) {
            return None;
        }
        let mut v = 0;
        for i in 0..size {
            v |= (self.sram_byte(addr + i) as u32) << (8 * i);
        }
        Some(v)
    }
    fn bus_fault(&self, _core: u8) -> bool {
        self.fault.is_some()
    }
    fn bus_fault_addr(&self, _core: u8) -> u32 {
        self.fault.unwrap_or(0)
    }
    fn clear_bus_fault(&mut self, _core: u8) {
        self.fault = None;
    }
    fn set_burst_mode(&mut self, _on: bool) {}
    fn add_extra_wait_states(&mut self, n: u32) {
        self.wait += n;
    }
    fn take_extra_wait_states(&mut self) -> u32 {
        std::mem::take(&mut self.wait)
    }
    fn atomics(&self) -> &Arc<CoreAtomics> {
        &self.atomics
    }
    fn gpio_read_out(&self) -> u32 {
        self.gpio_out
    }
    fn gpio_write_out(&mut self, val: u32) {
        self.gpio_write(0, val);
        self.gpio_out = val;
    }
    fn gpio_set_out(&mut self, mask: u32) {
        self.gpio_write(1, mask);
        self.gpio_out |= mask;
    }
    fn gpio_clear_out(&mut self, mask: u32) {
        self.gpio_write(2, mask);
        self.gpio_out &= !mask;
    }
    fn gpio_xor_out(&mut self, mask: u32) {
        self.gpio_write(3, mask);
        self.gpio_out ^= mask;
    }
    fn gpio_read_oe(&self) -> u32 {
        self.gpio_oe
    }
    fn gpio_write_oe(&mut self, val: u32) {
        self.gpio_write(4, val);
        self.gpio_oe = val;
    }
    fn gpio_set_oe(&mut self, mask: u32) {
        self.gpio_write(5, mask);
        self.gpio_oe |= mask;
    }
    fn gpio_clear_oe(&mut self, mask: u32) {
        self.gpio_write(6, mask);
        self.gpio_oe &= !mask;
    }
    fn gpio_xor_oe(&mut self, mask: u32) {
        self.gpio_write(7, mask);
        self.gpio_oe ^= mask;
    }
    fn gpio_read_in(&self) -> u32 {
        CoreBus::gpio_read_in(self.bus)
    }
    fn extra_wait_states(&self) -> u32 {
        self.wait
    }
    fn reset_extra_wait_states(&mut self) {
        self.wait = 0;
    }
    fn last_fetch_addr(&self) -> u32 {
        0
    }
    fn set_now(&mut self, _cycle: u64) {}
    fn xip_fetch_wait(&mut self, addr: u32) -> u32 {
        let Some(&(w, c)) = self.log.fetches.get(self.fetches) else {
            self.fail(format!("interpreter fetched XIP word {addr:08x} the block did not"));
            return 0;
        };
        self.fetches += 1;
        if w != addr {
            self.fail(format!("XIP fetch {addr:08x}, block fetched {w:08x}"));
        }
        c
    }
    fn set_ifetch(&mut self, on: bool) {
        self.ifetch = on;
    }
    fn set_last_fetch_addr(&mut self, _addr: u32) {}
    fn mmio_trace_enabled(&self) -> bool {
        false
    }
    fn emit_mmio_trace(&mut self, _rw: char, _size: u32, _addr: u32, _val: u32, _core: u8) {}
}

impl CortexM33 {
    /// Copies the state an instruction can read or write from `o`: all but
    /// the decode cache, the block cache, the histogram and the atomics.
    fn copy_arch_state(&mut self, o: &CortexM33) {
        self.regs = o.regs.clone();
        self.cycles = o.cycles;
        self.core_id = o.core_id;
        self.current_instr_addr = o.current_instr_addr;
        self.op_store_changed = o.op_store_changed;
        self.idle_tracking = o.idle_tracking;
        self.idle_log.clone_from(&o.idle_log);
        self.idle_dirty = o.idle_dirty;
        self.idle_skip = o.idle_skip;
        self.irq_check_due = o.irq_check_due;
        self.it_state = o.it_state;
        self.pending_fault = o.pending_fault;
        self.dcp_halves = o.dcp_halves;
        self.dcp_status = o.dcp_status;
        self.secure = o.secure;
        self.ppb = o.ppb.clone();
        self.exclusive_address = o.exclusive_address;
        self.did_write_this_quantum = o.did_write_this_quantum;
        self.peer_reservation = o.peer_reservation;
        self.peer_reservation_hit = o.peer_reservation_hit;
        self.last_fetch_addr = o.last_fetch_addr;
        self.xip_word = o.xip_word;
        self.sio_local = o.sio_local.clone();
        self.counters = o.counters.clone();
        self.bootrom_reboot_hook_pc_s = o.bootrom_reboot_hook_pc_s;
        self.bootrom_reboot_hook_pc_ns = o.bootrom_reboot_hook_pc_ns;
        self.bootrom_hook_fired = o.bootrom_hook_fired;
    }

    /// The differences between this core's state and `o`'s, empty when equal.
    fn diff_arch_state(&self, o: &CortexM33) -> Vec<String> {
        let mut d = Vec::new();
        if !regs_identical(&self.regs, &o.regs) {
            for i in 0..16 {
                if self.regs.r[i] != o.regs.r[i] {
                    d.push(format!("r{i} {:08x} interp {:08x}", self.regs.r[i], o.regs.r[i]));
                }
            }
            if self.regs.xpsr != o.regs.xpsr {
                d.push(format!("xpsr {:08x} interp {:08x}", self.regs.xpsr, o.regs.xpsr));
            }
            if d.is_empty() {
                d.push("special or FP registers differ".into());
            }
        }
        macro_rules! cmp {
            ($($f:ident),*) => {$(
                if self.$f != o.$f {
                    d.push(format!("{} {:?} interp {:?}", stringify!($f), self.$f, o.$f));
                }
            )*};
        }
        cmp!(cycles, it_state, dcp_halves, dcp_status, secure, exclusive_address, did_write_this_quantum,
             peer_reservation_hit, last_fetch_addr, xip_word, irq_check_due, idle_dirty, idle_tracking,
             idle_log, bootrom_hook_fired);
        if self.pending_fault.is_some() != o.pending_fault.is_some() {
            d.push("pending_fault".into());
        }
        if self.counters != o.counters {
            d.push(format!("counters {:?} interp {:?}", self.counters, o.counters));
        }
        if !self.ppb.same_state(&o.ppb) {
            d.push("PPB state".into());
        }
        d
    }

    /// Runs block `i` on the real bus with logging, then the same steps on
    /// the interpreter in a sandbox, and compares.
    fn run_checked(&mut self, bus: &mut Bus, bc: &mut BlockCache, i: usize, target: u64) -> Exit {
        let mut ck = bc.check.take().unwrap_or_else(|| {
            Box::new(Checker { scratch: Box::new(CortexM33::new(self.core_id, Arc::new(CoreAtomics::default()))), log: CheckLog::default() })
        });
        ck.log.clear();
        ck.scratch.copy_arch_state(self);
        let core = self.core_id as usize;
        let halted = self.atomics.is_halted(core);
        let wfe = self.atomics.is_wfe_waiting(core);
        let event = self.atomics.event_flag_load(core);
        let fault_before = bus.bus_fault(core);
        let blk = &mut bc.slots[i];
        let (ex, replayed) = {
            let mut lb = LogBus { bus, log: &mut ck.log };
            self.exec_block(&mut lb, blk, target)
        };
        bc.stats.replays += replayed as u64;
        let blk_pc = blk.pc;
        if ex.fault || ck.log.opaque || fault_before || halted || wfe {
            bc.stats.unchecked += 1;
            bc.check = Some(ck);
            return ex;
        }

        // The interpreter's run of the same steps.
        let Checker { scratch, log } = &mut *ck;
        let sat = Arc::clone(&scratch.atomics);
        sat.reset();
        if event {
            sat.set_event_flag(core);
        }
        for op in blk.ops.iter() {
            let s = ((op.pc >> 1) as usize) & (crate::bus::DECODE_CACHE_SIZE - 1);
            scratch.decode_cache_set(s, DecodedOp::empty());
        }
        let mut sb = Sandbox {
            bus,
            log,
            atomics: sat.clone(),
            sram_new: HashMap::new(),
            reads: 0,
            writes: 0,
            fetches: 0,
            gpio_writes: 0,
            wait: 0,
            fault: None,
            ifetch: false,
            gpio_out: CoreBus::gpio_read_out(bus),
            gpio_oe: CoreBus::gpio_read_oe(bus),
            err: None,
        };
        for k in 0..ex.steps as usize {
            let m = log.merges.get(k).copied().unwrap_or(0);
            if m != 0 {
                sat.set_irq_pending(core, m);
            }
            scratch.step_serial(&mut sb);
        }
        let mut diffs = self.diff_arch_state(scratch);
        if let Some(e) = sb.err.take() {
            diffs.push(e);
        }
        if sb.reads != log.reads.len() || sb.writes != log.writes.len() || sb.fetches != log.fetches.len() {
            diffs.push(format!(
                "interpreter made {}/{}/{} reads/writes/fetches, block {}/{}/{}",
                sb.reads, sb.writes, sb.fetches, log.reads.len(), log.writes.len(), log.fetches.len()
            ));
        }
        for (a, v) in sb.sram_new.iter() {
            let real = bus.memory.sram_read8(a & 0x00FF_FFFF);
            if real != *v {
                diffs.push(format!("sram {a:08x} = {real:02x}, interp {v:02x}"));
                break;
            }
        }
        for a in log.sram_old.keys() {
            if !sb.sram_new.contains_key(a) {
                diffs.push(format!("block stored sram {a:08x}, interp did not"));
                break;
            }
        }
        if sat.is_halted(core) != self.atomics.is_halted(core) || sat.is_wfe_waiting(core) != self.atomics.is_wfe_waiting(core) {
            diffs.push("sleep state".into());
        }
        if let Some(w) = log.bad_replay {
            diffs.push(format!("replayed XIP fetch {w:08x} would not hit in its MRU way"));
        }
        bc.stats.checked += 1;
        if !diffs.is_empty() {
            bc.stats.mismatches += 1;
            if bc.reports.len() < 8 {
                let ops: Vec<String> = blk.ops.iter().map(|o| {
                    if o.wide() { format!("{:08x}: {:04x} {:04x}", o.pc, o.hw0, o.hw1) } else { format!("{:08x}: {:04x}", o.pc, o.hw0) }
                }).collect();
                bc.reports.push(format!(
                    "core {} block {blk_pc:08x}, {} steps, replay {replayed}:\n  {}\n  ops: {}",
                    self.core_id, ex.steps, diffs.join("\n  "), ops.join(", ")
                ));
            }
        }
        bc.check = Some(ck);
        ex
    }
}

#[cfg(test)]
mod tests {
    use super::BlockMode;
    use crate::peripherals::xip_timing::QmiPreset;
    use crate::{Config, Emulator};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    /// Registers random ops may write; r4 holds NVIC_ISPR0, r5 the loop
    /// count and r6 the data base.
    const DST: [u16; 5] = [0, 1, 2, 3, 7];

    fn alu16(r: &mut Rng) -> u16 {
        let d = DST[r.below(5) as usize];
        let m = r.below(8) as u16;
        match r.below(4) {
            0 => ((r.below(3) as u16) << 11) | ((r.below(32) as u16) << 6) | (m << 3) | d,
            1 => 0x1800 | ((r.below(4) as u16) << 9) | ((r.below(8) as u16) << 6) | (m << 3) | d,
            2 => 0x2000 | ((r.below(4) as u16) << 11) | (d << 8) | r.below(256) as u16,
            _ => 0x4000 | ((r.below(16) as u16) << 6) | (m << 3) | d,
        }
    }

    /// B.W T3 with condition `cond` from `pc` to `target`.
    fn b_w_cond(cond: u16, pc: u32, target: u32) -> [u16; 2] {
        let off = target.wrapping_sub(pc + 4) as i32;
        let s = ((off >> 20) & 1) as u16;
        let j2 = ((off >> 19) & 1) as u16;
        let j1 = ((off >> 18) & 1) as u16;
        let imm6 = ((off >> 12) & 0x3F) as u16;
        let imm11 = ((off >> 1) & 0x7FF) as u16;
        [0xF000 | (s << 10) | (cond << 6) | imm6, 0x8000 | (j1 << 13) | (j2 << 11) | imm11]
    }

    /// A random program at `base`: integer ops, loads and stores at r6,
    /// IT groups, forward branches, literal loads, divides, stores that pend
    /// NVIC lines, all in a loop counted down in r5.
    fn gen_prog(seed: u64, n: usize, base: u32, nvic: bool) -> Vec<u16> {
        let mut r = Rng(seed | 1);
        let mut p: Vec<u16> = Vec::new();
        while p.len() < n {
            match r.below(16) {
                0..=4 => p.push(alu16(&mut r)),
                5 | 6 => {
                    // LDR, STR, LDRB, STRB, LDRH, STRH [r6, #imm].
                    let t = DST[r.below(5) as usize];
                    let imm = r.below(32) as u16;
                    let hw = match r.below(3) {
                        0 => 0x6000 | (r.below(2) as u16) << 11,
                        1 => 0x7000 | (r.below(2) as u16) << 11,
                        _ => 0x8000 | (r.below(2) as u16) << 11,
                    };
                    p.push(hw | (imm << 6) | (6 << 3) | t);
                }
                7 => {
                    // IT group of one to four ALU ops.
                    let cond = r.below(14) as u16;
                    let len = 1 + r.below(4);
                    let mut mask = 0u16;
                    for i in 1..len {
                        mask |= (r.below(2) as u16) << (4 - i);
                    }
                    mask |= 1 << (4 - len);
                    p.push(0xBF00 | (cond << 4) | mask);
                    for _ in 0..len {
                        p.push(alu16(&mut r));
                    }
                }
                8 => {
                    // B.cond or CBZ / CBNZ over k ALU ops.
                    let k = 1 + r.below(3) as u16;
                    if r.below(2) == 0 {
                        p.push(0xD000 | ((r.below(14) as u16) << 8) | (k - 1));
                    } else {
                        let off = k - 1;
                        p.push(0xB100 | ((r.below(2) as u16) << 11) | (off << 3) | r.below(8) as u16);
                    }
                    for _ in 0..k {
                        p.push(alu16(&mut r));
                    }
                }
                9 => {
                    // Data processing, modified immediate.
                    let op = [0u16, 1, 2, 3, 4, 8, 10, 11, 13, 14][r.below(10) as usize];
                    let d = DST[r.below(5) as usize];
                    p.push(0xF000 | ((r.below(2) as u16) << 10) | (op << 5) | ((r.below(2) as u16) << 4) | r.below(8) as u16);
                    p.push(((r.below(8) as u16) << 12) | (d << 8) | r.below(256) as u16);
                }
                10 => {
                    // UDIV, SDIV, MUL.W.
                    let d = DST[r.below(5) as usize];
                    let hw0 = [0xFBB0u16, 0xFB90, 0xFB00][r.below(3) as usize] | r.below(8) as u16;
                    let lo = if hw0 & 0xFFF0 == 0xFB00 { 0xF000 } else { 0xF0F0 };
                    p.push(hw0);
                    p.push(lo | (d << 8) | r.below(8) as u16);
                }
                11 => {
                    // LDR.W / STR.W [r6, #imm12].
                    let t = DST[r.below(5) as usize];
                    p.push(if r.below(2) == 0 { 0xF8D6 } else { 0xF8C6 });
                    p.push((t << 12) | (r.below(256) as u16 & !3));
                }
                12 => {
                    // LDR literal from the program itself.
                    p.push(0x4800 | ((DST[r.below(4) as usize]) << 8) | r.below(8) as u16);
                }
                13 => {
                    p.push(0xB403); // push {r0, r1}
                    p.push(alu16(&mut r));
                    p.push(0xBC0C); // pop {r2, r3}
                }
                14 if nvic => p.push(0x6023), // str r3, [r4]: pends NVIC lines from r3
                _ => p.push(alu16(&mut r)),
            }
        }
        // subs r5, #1; bne.w base; b .; then literal pool padding.
        p.push(0x3D01);
        let pc = base + 2 * p.len() as u32;
        p.extend_from_slice(&b_w_cond(1, pc, base));
        p.push(0xE7FE);
        for _ in 0..40 {
            p.push(r.next() as u16);
        }
        p
    }

    #[derive(Debug, PartialEq)]
    struct End {
        regs: [u32; 16],
        xpsr: u32,
        cycles: [u64; 2],
        counters: crate::CoreCounters,
        sram: u64,
        xip: crate::peripherals::xip_timing::XipStats,
        xip_ctr: (u32, u32),
    }

    fn run(mode: BlockMode, prog: &[u16], flash: bool, quantum: u32, cycles: u64, nvic: bool) -> (End, super::BlockStats, Vec<String>) {
        let mut emu = Emulator::new(Config::default());
        emu.bus.atomics.set_halted(1);
        emu.set_block_mode(mode);
        emu.qmi_preset(QmiPreset::Pico2Sdk);
        let base = if flash { 0x1000_0100 } else { 0x2000_1000 };
        // Vectors: faults park at 0x2000_0F00, IRQs and SysTick count in r7
        // and return. A flash program keeps its table in flash, so exception
        // entry reads it through the XIP cache.
        let vec = |v: u32| -> u32 { match v {
            0 => 0x2000_3000,
            1..=14 => 0x2000_0F01,
            _ => 0x2000_0F11,
        } };
        if flash {
            let mut img = Vec::new();
            for v in 0..64u32 {
                img.extend_from_slice(&vec(v).to_le_bytes());
            }
            for hw in prog {
                img.extend_from_slice(&hw.to_le_bytes());
            }
            emu.load_flash(&img);
        } else {
            for (i, hw) in prog.iter().enumerate() {
                emu.bus.write16(base + 2 * i as u32, *hw, 0);
            }
        }
        for v in 0..64u32 {
            emu.bus.write32(0x2000_0000 + 4 * v, vec(v), 0);
        }
        emu.bus.write16(0x2000_0F00, 0xE7FE, 0);
        emu.bus.write16(0x2000_0F10, 0x3701, 0);
        emu.bus.write16(0x2000_0F12, 0x4770, 0);
        emu.step_quantum = quantum;
        let c = emu.core_mut(0);
        c.ppb.vtor = if flash { 0x1000_0000 } else { 0x2000_0000 };
        c.regs.faultmask = 0;
        c.regs.primask = 0;
        c.regs.r[13] = 0x2000_3000;
        c.regs.msp = 0x2000_3000;
        c.regs.r[4] = 0xE000_E200;
        c.regs.r[5] = 400;
        c.regs.r[6] = 0x2000_0800;
        if nvic {
            c.ppb.nvic_iser[0].store(0x0000_FFFF, std::sync::atomic::Ordering::Relaxed);
            // SysTick every 997 cycles.
            c.ppb.syst_rvr = 996;
            c.ppb.syst_csr = 0b111;
        }
        c.regs.set_pc(base);
        emu.run(cycles).unwrap();

        let mut h: u64 = 0xcbf29ce484222325;
        for a in (0x2000_0000u32..0x2000_4000).step_by(4) {
            h = (h ^ emu.bus.read32(a, 0) as u64).wrapping_mul(0x100000001b3);
        }
        let x = emu.mmio_read32(0x400C_800C);
        let y = emu.mmio_read32(0x400C_8010);
        let c = emu.core(0);
        let end = End {
            regs: c.regs.r,
            xpsr: c.regs.xpsr,
            cycles: [c.cycles, emu.cycles()],
            counters: c.counters.clone(),
            sram: h,
            xip: emu.xip_stats(),
            xip_ctr: (x, y),
        };
        (end, emu.block_stats(), emu.block_reports())
    }

    fn agree(seed: u64, flash: bool, nvic: bool) {
        let prog = gen_prog(seed, 90, if flash { 0x1000_0100 } else { 0x2000_1000 }, nvic);
        for q in [64u32, 4096] {
            let (want, _, _) = run(BlockMode::Off, &prog, flash, q, 120_000, nvic);
            let (got, st, _) = run(BlockMode::On, &prog, flash, q, 120_000, nvic);
            assert!(st.runs > 0, "seed {seed}: no block ran");
            assert_eq!(got, want, "seed {seed} flash {flash} nvic {nvic} quantum {q}: blocks differ, {st:?}");
            let (chk, st, rep) = run(BlockMode::Check, &prog, flash, q, 120_000, nvic);
            assert_eq!(chk, want, "seed {seed} quantum {q}: check mode changed the run");
            assert!(st.checked > 0, "seed {seed}: nothing checked, {st:?}");
            assert_eq!(st.mismatches, 0, "seed {seed} quantum {q}:\n{}", rep.join("\n"));
        }
    }

    #[test]
    fn random_sram_programs_match_the_interpreter() {
        for seed in 1..40 {
            agree(seed, false, false);
        }
    }

    #[test]
    fn random_flash_programs_match_the_interpreter() {
        for seed in 100..140 {
            agree(seed, true, false);
        }
    }

    #[test]
    fn random_programs_with_interrupts_match_the_interpreter() {
        for seed in 200..240 {
            agree(seed, seed & 1 == 0, true);
        }
    }

    /// A flash loop replays fetch hits once the cache holds it.
    #[test]
    fn flash_loop_replays_its_fetches() {
        let prog = gen_prog(7, 60, 0x1000_0100, false);
        let (_, st, _) = run(BlockMode::On, &prog, true, 4096, 120_000, false);
        assert!(st.replays > 0, "{st:?}");
    }

    /// A block whose runs left early at a taken branch has verified only its
    /// first ops; when the branch first falls through, the tail's line is
    /// still cold and must miss, not replay.
    #[test]
    fn replay_stops_at_the_verified_prefix() {
        let prog: [u16; 12] = [
            0x3101, // 100: adds r1, #1
            0x2914, // 102: cmp r1, #20
            0xDB07, // 104: blt 116, taken for 19 passes
            0x3201, 0x3201, 0x3201, 0x3201, // 106: adds r2, #1, the tail; 108 starts a cold line
            0x3201, 0x3201, 0x3201, 0x3201,
            0xE7F3, // 116: b 100
        ];
        // One quantum, so no block starts inside the tail and fetches it first.
        let (want, _, _) = run(BlockMode::Off, &prog, true, 1024, 1024, false);
        let (got, st, _) = run(BlockMode::On, &prog, true, 1024, 1024, false);
        assert!(st.replays > 0, "{st:?}");
        assert_eq!(got, want);
    }

    /// A store over a later instruction of its own block ends the block, and
    /// the new instruction runs.
    #[test]
    fn store_into_own_block_runs_new_code() {
        let prog: [u16; 10] = [
            0x4A03, // 1000: ldr r2, [pc, #12] -> 1010
            0x4B04, // 1002: ldr r3, [pc, #16] -> 1014
            0x801A, // 1004: strh r2, [r3, #0] -> writes over 1008
            0x2001, // 1006: movs r0, #1
            0x2002, // 1008: movs r0, #2, overwritten by movs r0, #7
            0x3001, // 100A: adds r0, #1
            0xE7FE, // 100C: b .
            0xBF00, // 100E
            0x2007, // 1010: literal: movs r0, #7
            0x0000, // 1012
        ];
        let mut p = prog.to_vec();
        p.extend_from_slice(&[0x1008, 0x2000]); // 1014: 0x2000_1008
        for mode in [BlockMode::Off, BlockMode::On, BlockMode::Check] {
            let (end, _, rep) = run(mode, &p, false, 4096, 2000, false);
            assert_eq!(end.regs[0], 8, "{mode:?}");
            assert!(rep.is_empty(), "{rep:?}");
        }
    }
}
