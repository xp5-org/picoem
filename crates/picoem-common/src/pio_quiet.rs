//! Quiet spans of a PIO block: how long a block can be left unstepped
//! without anything outside it being able to tell.
//!
//! A chip crate that defers PIO stepping asks [`PioBlock::quiet_span`] for
//! a bound, steps nothing for that long, and catches the block up with one
//! call of `step_n` or of [`PioBlock::step_quiet`], which leaves the same
//! state. Stepping is additive for a fixed GPIO sample, so the catch-up
//! leaves the state the per-quantum calls would have left.

use crate::pio::PioBlock;
use crate::pio::decode::{PioOp, decode};
use crate::pio::sm::{StallKind, StateMachine};

/// What [`PioBlock::quiet_span`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuietSpan {
    /// System clocks the block can be stepped with no FIFO pop or push and
    /// no interrupt flag change, while the `observed` pins hold their
    /// level and no register of the block is accessed. 0 when nothing can
    /// be promised.
    pub cycles: u32,
    /// Pins, in the block's GPIO window, whose level a stalled state
    /// machine waits on.
    pub observed: u32,
    /// Pins a running state machine may change within the span.
    pub driven: u32,
}

impl QuietSpan {
    const NONE: QuietSpan = QuietSpan { cycles: 0, observed: 0, driven: 0 };
}

impl PioBlock {
    /// How long the block stays quiet from its present state, with
    /// `gpio_in` the sample every step of the span would get.
    ///
    /// A state machine that is stalled on a condition that holds stays
    /// stalled: its WAIT pin is reported as observed. A running state
    /// machine is bounded by [`free_run`]. The block promises
    /// nothing with a pad log attached, with a GPIO base other than 0, or
    /// with a divider accumulator at its threshold.
    pub fn quiet_span(&self, gpio_in: u32) -> QuietSpan {
        self.quiet_span_cached(gpio_in, &mut QuietCache::default())
    }

    /// [`Self::quiet_span`] that keeps the walk of each program in `cache`.
    pub fn quiet_span_cached(&self, gpio_in: u32, cache: &mut QuietCache) -> QuietSpan {
        if self.sm_enabled_mask() == 0 {
            return QuietSpan { cycles: u32::MAX, observed: 0, driven: 0 };
        }
        if self.gpio_base() != 0 || self.pad_log.is_some() {
            return QuietSpan::NONE;
        }
        let mut span = QuietSpan { cycles: u32::MAX, observed: 0, driven: 0 };
        for (i, sm) in self.sm.iter().enumerate() {
            if !sm.enabled {
                continue;
            }
            let t = sm.clkdiv_threshold();
            if sm.clkdiv_acc >= t {
                return QuietSpan::NONE;
            }
            if sm.quiescent(self.irq_flags, gpio_in) {
                match sm.stall_kind {
                    StallKind::WaitGpio { index, .. } => span.observed |= 1 << (index & 31),
                    StallKind::WaitPin { index, .. } => {
                        let in_base = (sm.pinctrl >> 15) & 0x1F;
                        span.observed |= 1 << ((in_base + index as u32) & 31);
                    }
                    _ => {}
                }
                continue;
            }
            let c = &mut cache.sm[i];
            c.check(&self.instr_mem, sm);
            let p = sm.pc as usize & 31;
            if c.walked & (1 << p) == 0 {
                c.walks[p] = walk(sm, &self.instr_mem);
                c.walked |= 1 << p;
            }
            let Some((clocks, driven)) = c.walks[p].and_then(|w| free_run(sm, &w, self.shared_pin_values)) else {
                return QuietSpan::NONE;
            };
            span.driven |= driven;
            // The divider yields at most `clocks` PIO clocks in `k` system
            // clocks while acc + 256 * k < (clocks + 1) * t.
            let k = ((clocks as u64 + 1) * t as u64 - sm.clkdiv_acc as u64).div_ceil(256) - 1;
            span.cycles = span.cycles.min(k.min(u32::MAX as u64) as u32);
        }
        span
    }
}

/// What the code reachable from one PC does, as far as [`free_run`] needs
/// it; depends on the program memory, PINCTRL and EXECCTRL only.
#[derive(Clone, Copy)]
struct Walk {
    /// Pins the code may change, the OUT PINS range left out.
    driven: u32,
    /// The widest OUT PINS, in pins.
    out_pins: u32,
    /// A MOV loads the OSR.
    osr_loaded: bool,
    /// The widest OUT in bits, 0 with no OUT.
    max_bits: u32,
    /// PIO clocks from one OUT to the next: 2 when no OUT follows an OUT.
    out_gap: u32,
}

fn pin_field(base: u32, count: u32) -> u32 {
    match count {
        0 => 0,
        32.. => u32::MAX,
        _ => ((1u32 << count) - 1).rotate_left(base),
    }
}

/// Walks the instructions reachable from the state machine's PC, through
/// the wrap and both sides of every JMP. They may be JMP on a register or
/// the shift count, OUT and MOV between registers and to pins, and SET.
/// WAIT, IN, PUSH, PULL, IRQ, JMP PIN, a write to PC or EXEC, and MOV from
/// PINS give `None`. Code that passes reads no pin and no interrupt flag
/// and touches a FIFO only through autopull, which pops when an OUT finds
/// the shift count at the threshold.
///
/// Pins: the side-set range when a reachable instruction has a side-set,
/// the SET range when one is SET PINS or SET PINDIRS, and the OUT range
/// when one writes it other than by OUT PINS.
fn walk(sm: &StateMachine, mem: &[u16; 32]) -> Option<Walk> {
    let wrap_top = ((sm.execctrl >> 12) & 0x1F) as u8;
    let wrap_bottom = ((sm.execctrl >> 7) & 0x1F) as u8;
    let next = |p: u8| if p == wrap_top { wrap_bottom } else { (p + 1) & 0x1F };
    let pc = sm.pinctrl;
    let (out_base, out_count) = (pc & 0x1F, (pc >> 20) & 0x3F);
    let (mut seen, mut outs, mut after_out) = (0u32, 0u32, 0u32);
    let mut w = Walk { driven: 0, out_pins: 0, osr_loaded: false, max_bits: 0, out_gap: 2 };
    let mut todo = 1u32 << (sm.pc & 0x1F);
    while todo != 0 {
        let p = todo.trailing_zeros() as u8;
        todo &= todo - 1;
        seen |= 1 << p;
        let mut succ = 1u32 << next(p);
        let insn = decode(mem[p as usize], sm.pinctrl, sm.execctrl);
        if insn.sideset.is_some() {
            w.driven |= pin_field((pc >> 10) & 0x1F, (pc >> 29) & 7);
        }
        match insn.op {
            PioOp::Jmp { condition, address } => {
                if condition == 6 {
                    return None;
                }
                let target = 1u32 << (address & 0x1F);
                succ = if condition == 0 { target } else { succ | target };
            }
            PioOp::Out { destination, bit_count } => {
                match destination {
                    5 | 7 => return None,
                    0 => w.out_pins = w.out_pins.max(out_count.min(bit_count as u32)),
                    4 => w.driven |= pin_field(out_base, out_count),
                    _ => {}
                }
                outs |= 1 << p;
                after_out |= succ;
                w.max_bits = w.max_bits.max(bit_count as u32);
            }
            PioOp::Mov { destination, source, .. } => {
                if matches!(destination, 4 | 5) || source == 0 {
                    return None;
                }
                match destination {
                    0 | 3 => w.driven |= pin_field(out_base, out_count),
                    7 => w.osr_loaded = true,
                    _ => {}
                }
            }
            PioOp::Set { destination, .. } => {
                if matches!(destination, 0 | 4) {
                    w.driven |= pin_field((pc >> 5) & 0x1F, (pc >> 26) & 7);
                }
            }
            PioOp::Wait { .. } | PioOp::In { .. } | PioOp::Push { .. } | PioOp::Pull { .. } | PioOp::Irq { .. } => {
                return None;
            }
        }
        todo |= succ & !seen;
    }
    if outs & after_out != 0 {
        w.out_gap = 1;
    }
    Some(w)
}

/// For a running state machine whose reachable code is `w`: the PIO clocks
/// it takes, at the least, before it pops its TX FIFO, and the pins it may
/// change until then. `None` with a forced instruction queued.
///
/// OUT PINS leaves its pins as they are while the OSR is all zero, nothing
/// reloads it, and the pin latches `pins` are zero there: a silent serial
/// output does not move its data pin.
fn free_run(sm: &StateMachine, w: &Walk, pins: u32) -> Option<(u32, u32)> {
    if sm.pending_exec.is_some() {
        return None;
    }
    let mut driven = w.driven;
    let out_field = pin_field(sm.pinctrl & 0x1F, w.out_pins);
    if w.osr_loaded || sm.osr != 0 || pins & out_field != 0 {
        driven |= out_field;
    }
    let autopull = (sm.shiftctrl >> 17) & 1 != 0;
    if !autopull || w.max_bits == 0 {
        return Some((u32::MAX, driven));
    }
    let thresh = match (sm.shiftctrl >> 25) & 0x1F {
        0 => 32,
        t => t,
    };
    // From count c, the OUT that pops is the first one to find c at the
    // threshold: `n` OUTs run before it, each adding at most `max_bits`.
    let n = thresh.saturating_sub(sm.osr_count as u32).div_ceil(w.max_bits);
    Some((n * w.out_gap, driven))
}

/// One state machine's part of a [`QuietCache`].
#[derive(Clone, Copy)]
struct SmCache {
    mem: [u16; 32],
    /// PINCTRL, EXECCTRL and SHIFTCTRL.
    regs: [u32; 3],
    /// Start PCs whose walk is in `walks`.
    walked: u32,
    walks: [Option<Walk>; 32],
    /// Program slots decoded into `fast`.
    known: u32,
    fast: [Fast; 32],
}

/// The work [`PioBlock::quiet_span_cached`] and [`PioBlock::step_quiet`]
/// would repeat on every call: the walk of each program and its decoded
/// instructions, kept by the caller. An entry is used only while the
/// program memory and the state machine's PINCTRL, EXECCTRL and SHIFTCTRL
/// equal what it was made from; every call compares them.
#[derive(Clone)]
pub struct QuietCache {
    sm: [SmCache; 4],
}

impl Default for QuietCache {
    fn default() -> Self {
        let sm = SmCache { mem: [0; 32], regs: [0; 3], walked: 0, walks: [None; 32], known: 0, fast: [Fast::SLOW; 32] };
        Self { sm: [sm; 4] }
    }
}

impl SmCache {
    #[inline]
    fn check(&mut self, mem: &[u16; 32], sm: &StateMachine) {
        let regs = [sm.pinctrl, sm.execctrl, sm.shiftctrl];
        if self.regs != regs || self.mem != *mem {
            self.mem = *mem;
            self.regs = regs;
            self.walked = 0;
            self.known = 0;
        }
    }
}

/// An instruction [`PioBlock::step_quiet`] runs itself.
#[derive(Clone, Copy)]
struct Fast {
    /// [`Fast::SLOW`] kind for anything else.
    kind: u8,
    /// JMP condition; SET and OUT destination.
    a: u8,
    /// JMP address; SET data; OUT bit count.
    b: u8,
    delay: u8,
    /// Side-set: 0 none, 1 pin values, 2 pin directions.
    side: u8,
    side_mask: u32,
    side_val: u32,
}

const F_SLOW: u8 = 0;
const F_JMP: u8 = 1;
const F_SET: u8 = 2;
const F_OUT: u8 = 3;

impl Fast {
    const SLOW: Fast = Fast { kind: F_SLOW, a: 0, b: 0, delay: 0, side: 0, side_mask: 0, side_val: 0 };

    /// JMP, SET, and OUT to anything but PC and EXEC; the side-set as
    /// `StateMachine::apply_sideset` splits it.
    fn of(insn: u16, pinctrl: u32, execctrl: u32) -> Fast {
        let d = decode(insn, pinctrl, execctrl);
        let (kind, a, b) = match d.op {
            PioOp::Jmp { condition, address } => (F_JMP, condition, address),
            PioOp::Set { destination, data } => (F_SET, destination, data),
            PioOp::Out { destination, bit_count } if !matches!(destination, 5 | 7) => (F_OUT, destination, bit_count),
            _ => return Fast::SLOW,
        };
        let mut f = Fast { kind, a, b, delay: d.delay, side: 0, side_mask: 0, side_val: 0 };
        if let Some(v) = d.sideset {
            let count = (pinctrl >> 29) & 7;
            let pins = if (execctrl >> 30) & 1 != 0 { count.saturating_sub(1) } else { count };
            if pins != 0 {
                let mask = (1u32 << pins) - 1;
                let base = (pinctrl >> 10) & 0x1F;
                f.side = if (execctrl >> 29) & 1 != 0 { 2 } else { 1 };
                f.side_mask = mask.rotate_left(base);
                f.side_val = (v as u32 & mask).rotate_left(base);
            }
        }
        f
    }
}

/// `StateMachine::write_pin_field`.
#[inline(always)]
fn write_field(field: &mut u32, value: u32, base: u32, count: u32) {
    if count == 0 {
        return;
    }
    let mask = if count >= 32 { u32::MAX } else { (1u32 << count) - 1 };
    *field = (*field & !mask.rotate_left(base)) | (value & mask).rotate_left(base);
}

impl PioBlock {
    /// `step_n` for a catch-up: the same end state, reached faster while
    /// the block's one enabled state machine runs JMP, SET and OUT with no
    /// autopull due. Those are run here from the decoded forms in `cache`;
    /// at anything else, a stall, a forced instruction, a pull, another
    /// instruction, the rest of the call goes to `step_n`.
    pub fn step_quiet(&mut self, n: u32, gpio_in: u32, cache: &mut QuietCache) {
        let mut left = n;
        if self.sm_enabled_mask().count_ones() == 1 && self.pad_log.is_none() && self.gpio_base() == 0 && !cfg!(feature = "pio-pad-diag") {
            let i = self.sm_enabled_mask().trailing_zeros() as usize;
            let c = &mut cache.sm[i];
            c.check(&self.instr_mem, &self.sm[i]);
            let sm = &mut self.sm[i];
            let t = sm.clkdiv_threshold();
            let (pinctrl, execctrl, shiftctrl) = (sm.pinctrl, sm.execctrl, sm.shiftctrl);
            let wrap_top = ((execctrl >> 12) & 0x1F) as u8;
            let wrap_bottom = ((execctrl >> 7) & 0x1F) as u8;
            let (out_base, out_count) = (pinctrl & 0x1F, (pinctrl >> 20) & 0x3F);
            let (set_base, set_count) = ((pinctrl >> 5) & 0x1F, (pinctrl >> 26) & 7);
            let autopull = (shiftctrl >> 17) & 1 != 0;
            let shift_right = (shiftctrl >> 19) & 1 != 0;
            let pull_thresh = match ((shiftctrl >> 25) & 0x1F) as u8 {
                0 => 32,
                v => v,
            };
            // The state the loop moves lives in locals and is written back
            // once; JMP, SET and OUT neither stall nor queue an instruction.
            let run = !sm.stalled && sm.pending_exec.is_none();
            let (mut pc, mut x, mut y, mut isr, mut osr) = (sm.pc, sm.x, sm.y, sm.isr, sm.osr);
            let (mut osr_count, mut delay, mut acc) = (sm.osr_count, sm.delay_count, sm.clkdiv_acc);
            let (mut pins, mut dirs) = (self.shared_pin_values, self.shared_pin_dirs);
            let (mut side_pins, mut side_dirs) = (sm.sideset_pins, sm.sideset_dirs);
            let (mut visits, mut visited, mut last) = ([0u32; 32], 0u32, usize::MAX);
            while run && left > 0 {
                // System clocks to the next PIO clock, counting its own.
                let k = if acc >= t { 1 } else { (t - acc).div_ceil(256) };
                if k > left {
                    break;
                }
                if delay > 0 {
                    delay -= 1;
                } else {
                    let at = pc as usize & 31;
                    if c.known & (1 << at) == 0 {
                        c.fast[at] = Fast::of(self.instr_mem[at], pinctrl, execctrl);
                        c.known |= 1 << at;
                    }
                    let f = &c.fast[at];
                    let mut pc_set = false;
                    match f.kind {
                        F_JMP => {
                            let take = match f.a {
                                0 => true,
                                1 => x == 0,
                                2 => {
                                    let nz = x != 0;
                                    x = x.wrapping_sub(nz as u32);
                                    nz
                                }
                                3 => y == 0,
                                4 => {
                                    let nz = y != 0;
                                    y = y.wrapping_sub(nz as u32);
                                    nz
                                }
                                5 => x != y,
                                6 => (gpio_in >> ((execctrl >> 24) & 0x1F)) & 1 != 0,
                                _ => osr_count < pull_thresh,
                            };
                            if take {
                                pc = f.b & 0x1F;
                                pc_set = true;
                            }
                        }
                        F_SET => match f.a {
                            0 => write_field(&mut pins, f.b as u32, set_base, set_count),
                            1 => x = f.b as u32,
                            2 => y = f.b as u32,
                            4 => write_field(&mut dirs, f.b as u32, set_base, set_count),
                            _ => {}
                        },
                        F_OUT => {
                            if autopull && osr_count >= pull_thresh {
                                break;
                            }
                            let bc = f.b as u32;
                            let data = if bc >= 32 {
                                std::mem::take(&mut osr)
                            } else if shift_right {
                                let d = osr & ((1u32 << bc) - 1);
                                osr >>= bc;
                                d
                            } else {
                                let d = osr >> (32 - bc);
                                osr <<= bc;
                                d
                            };
                            osr_count = (osr_count + f.b).min(32);
                            match f.a {
                                0 => write_field(&mut pins, data, out_base, out_count.min(bc)),
                                1 => x = data,
                                2 => y = data,
                                4 => write_field(&mut dirs, data, out_base, out_count.min(bc)),
                                6 => isr = data,
                                _ => {}
                            }
                        }
                        _ => break,
                    }
                    // The side-set lands after the instruction's own pin
                    // write, as in `execute_cycle`.
                    match f.side {
                        1 => {
                            side_pins = (side_pins & !f.side_mask) | f.side_val;
                            pins = (pins & !f.side_mask) | f.side_val;
                        }
                        2 => {
                            side_dirs = (side_dirs & !f.side_mask) | f.side_val;
                            dirs = (dirs & !f.side_mask) | f.side_val;
                        }
                        _ => {}
                    }
                    delay = f.delay;
                    if !pc_set {
                        pc = if pc == wrap_top { wrap_bottom } else { (pc + 1) & 0x1F };
                    }
                    visits[at] += 1;
                    visited |= 1 << at;
                    last = at;
                }
                acc = acc + 256 * k - t;
                left -= k;
            }
            (sm.pc, sm.x, sm.y, sm.isr, sm.osr) = (pc, x, y, isr, osr);
            (sm.osr_count, sm.delay_count, sm.clkdiv_acc) = (osr_count, delay, acc);
            (sm.sideset_pins, sm.sideset_dirs) = (side_pins, side_dirs);
            (self.shared_pin_values, self.shared_pin_dirs) = (pins, dirs);
            while visited != 0 {
                let at = visited.trailing_zeros() as usize;
                visited &= visited - 1;
                sm.pc_visits[at] = sm.pc_visits[at].wrapping_add(visits[at] as u64);
            }
            if last != usize::MAX {
                sm.last_insn = self.instr_mem[last];
            }
        }
        // The rest, and the pad merge.
        self.step_n(left, gpio_in);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Everything outside a block's own registers that a core or the
    /// interrupt routing can see without stepping it.
    fn outside(pio: &PioBlock) -> (u32, u32, u32, u32) {
        (pio.fstat(), pio.flevel(), pio.pending_irqs(), pio.raw_intr_rp2040())
    }

    fn sm_state(pio: &PioBlock) -> Vec<u32> {
        let mut v = vec![pio.pad_out, pio.pad_oe, pio.fstat(), pio.flevel(), pio.pending_irqs()];
        for sm in &pio.sm {
            v.extend([sm.pc as u32, sm.x, sm.y, sm.isr, sm.osr, sm.isr_count as u32, sm.osr_count as u32]);
            v.extend([sm.delay_count as u32, sm.stalled as u32, sm.clkdiv_acc]);
        }
        v
    }

    /// The pico-extras audio_i2s program: one bit per OUT, BCLK and LRCLK
    /// on two side-set pins, autopull at 32 bits.
    fn i2s_block() -> PioBlock {
        let mut pio = PioBlock::new();
        // out pins, 1 side 2; jmp x-- 0 side 3; out pins, 1 side 0; set x, 14 side 1;
        // out pins, 1 side 0; jmp x-- 4 side 1; out pins, 1 side 2; set x, 14 side 3.
        let prog = [0x7001u16, 0x1840, 0x6001, 0xE82E, 0x6001, 0x0844, 0x7001, 0xF82E];
        pio.instr_mem[..8].copy_from_slice(&prog);
        let sm = &mut pio.sm[3];
        sm.pinctrl = (2 << 29) | (1 << 20) | (17 << 10) | 16;
        sm.execctrl = 7 << 12;
        sm.shiftctrl = 1 << 17;
        sm.clkdiv_int = 132;
        sm.clkdiv_frac = 77;
        sm.pc = 7;
        for w in [0x1234_5678, 0x9ABC_DEF0, 0x0F0F_0F0F, 0x5555_AAAA] {
            assert!(sm.tx_fifo.push(w));
        }
        pio.recompute_any_sideset();
        pio.set_sm_enabled(3, true);
        pio
    }

    #[test]
    fn i2s_span_reaches_the_pull() {
        let mut pio = i2s_block();
        // Run to just after the first pull.
        let level = pio.flevel();
        while pio.flevel() == level {
            pio.step(0);
        }
        let q = pio.quiet_span(0);
        assert_eq!(q.observed, 0);
        // The word in the OSR has bits set, so the data pin counts.
        assert_eq!(q.driven, 0x7 << 16);
        // 62 PIO clocks pass without a pop, so the span ends one system
        // clock before PIO clock 63, at 132 and 77/256 system clocks each.
        assert!((8200..8400).contains(&q.cycles), "span {}", q.cycles);
        let seen = outside(&pio);
        for _ in 0..q.cycles {
            pio.step(0);
            assert_eq!(outside(&pio), seen);
        }
        // The pull follows within two PIO clocks.
        let mut more = 0;
        while outside(&pio) == seen {
            pio.step(0);
            more += 1;
        }
        assert!(more <= 2 * 133, "pull came {more} clocks after the span");
    }

    /// With zeros in the OSR and a zero data latch the data pin is not
    /// driven: only the two clock pins are.
    #[test]
    fn silent_i2s_does_not_drive_its_data_pin() {
        let mut pio = i2s_block();
        pio.shared_pin_values = 0;
        while pio.sm[3].tx_fifo.pop().is_some() {}
        for _ in 0..4 {
            assert!(pio.sm[3].tx_fifo.push(0));
        }
        let level = pio.flevel();
        while pio.flevel() == level {
            pio.step(0);
        }
        let q = pio.quiet_span(0);
        assert_eq!(q.driven, 0x6 << 16);
        let data = pio.pad_out & (1 << 16);
        for _ in 0..q.cycles {
            pio.step(0);
            assert_eq!(pio.pad_out & (1 << 16), data);
        }
    }

    #[test]
    fn stepping_is_additive_over_a_span() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for _ in 0..200 {
            let mut a = i2s_block();
            let mut b = i2s_block();
            let warm = rng.below(20_000);
            a.step_n(warm, 0);
            b.step_n(warm, 0);
            let mut total = 0;
            for _ in 0..8 {
                let n = 1 + rng.below(700);
                a.step_n(n, 0);
                total += n;
            }
            b.step_n(total, 0);
            assert_eq!(sm_state(&a), sm_state(&b));
        }
    }

    #[test]
    fn waiting_block_reports_its_pin() {
        let mut pio = PioBlock::new();
        // wait 0 gpio 4; wait 1 pin 2; jmp 0
        pio.instr_mem[..3].copy_from_slice(&[0x2004, 0x20A2, 0x0000]);
        pio.sm[0].clkdiv_int = 2;
        pio.sm[0].pinctrl = 5 << 15;
        pio.sm[0].execctrl = 31 << 12;
        pio.set_sm_enabled(0, true);
        // Not stalled yet: the WAIT is reachable, so nothing is promised.
        assert_eq!(pio.quiet_span(1 << 4).cycles, 0);
        pio.step_n(8, 1 << 4);
        let q = pio.quiet_span(1 << 4);
        assert_eq!((q.cycles, q.observed, q.driven), (u32::MAX, 1 << 4, 0));
        // The pin falls: the state machine moves on to the second WAIT.
        assert_eq!(pio.quiet_span(0).cycles, 0);
        pio.step_n(8, 0);
        let q = pio.quiet_span(0);
        assert_eq!((q.cycles, q.observed), (u32::MAX, 1 << 7));
    }

    /// A random program on state machine 1, with its FIFO part filled.
    fn random_block(rng: &mut Rng, case: u32) -> PioBlock {
        let mut pio = PioBlock::new();
        let len = 2 + rng.below(8) as usize;
        for i in 0..len {
            let delay = if rng.below(4) == 0 { rng.below(4) << 8 } else { 0 };
            let insn = match rng.below(if case % 4 == 0 { 12 } else { 8 }) {
                0 => 0x6000 | (rng.below(4) << 5) | (1 + rng.below(8)),      // out pins/x/y/null, n
                1 => 0x6000 | (rng.below(4) << 5) | (1 + rng.below(8)),
                2 => 0x0000 | (rng.below(6) << 5) | rng.below(len as u32),   // jmp, register conditions
                3 => 0x0000 | (7 << 5) | rng.below(len as u32),              // jmp !osre
                4 => 0xE000 | (rng.below(3) << 5) | rng.below(32),           // set pins/x/y
                5 => 0xA000 | ((1 + rng.below(2)) << 5) | (1 + rng.below(3)), // mov x/y from x/y/null
                6 => 0xA0E0 | (1 + rng.below(3)),                            // mov osr from x/y/null
                7 => 0x6080 | (1 + rng.below(8)),                            // out pindirs, n
                8 => 0x8080 | (rng.below(2) << 5),                           // pull
                9 => 0x4000 | (1 + rng.below(8)),                            // in pins, n
                10 => 0xC000 | rng.below(4),                                 // irq set
                _ => 0x2000 | (rng.below(2) << 7) | rng.below(8),            // wait gpio
            } as u16;
            pio.instr_mem[i] = insn | delay as u16;
        }
        let sm = &mut pio.sm[1];
        sm.execctrl = ((len as u32 - 1) << 12) | (rng.below(len as u32) << 7);
        sm.pinctrl = (rng.below(9) << 20) | (rng.below(6) << 26) | (rng.below(28) << 5) | rng.below(28);
        sm.shiftctrl = (rng.below(4).min(1) << 17) | (rng.below(32) << 25) | (rng.below(2) << 19);
        sm.clkdiv_int = 1 + rng.below(6) as u16;
        sm.clkdiv_frac = rng.below(256) as u8;
        for _ in 0..rng.below(5) {
            sm.tx_fifo.push(if case % 3 == 0 { 0 } else { rng.next() });
        }
        if case % 6 == 0 {
            pio.shared_pin_values = 0;
        }
        pio.set_sm_enabled(1, true);
        pio
    }

    /// Every field a step can change.
    fn full_state(pio: &PioBlock) -> Vec<u64> {
        let mut v = vec![
            pio.pad_out as u64,
            pio.pad_oe as u64,
            pio.shared_pin_values as u64,
            pio.shared_pin_dirs as u64,
            pio.irq_flags as u64,
            pio.fstat() as u64,
            pio.flevel() as u64,
        ];
        for sm in &pio.sm {
            v.extend([sm.pc as u64, sm.x as u64, sm.y as u64, sm.isr as u64, sm.osr as u64, sm.isr_count as u64, sm.osr_count as u64]);
            v.extend([sm.delay_count as u64, sm.stalled as u64, sm.last_insn as u64, sm.pending_exec.map_or(1 << 20, |i| i as u64)]);
            v.extend([sm.clkdiv_acc as u64, sm.sideset_pins as u64, sm.sideset_dirs as u64, sm.stall_cycles]);
            v.extend(sm.pc_visits);
        }
        v
    }

    /// `step_quiet` leaves what `step_n` leaves, call after call with one
    /// cache, on random programs with side-sets, delays and both shift
    /// directions, and on the I2S program.
    #[test]
    fn step_quiet_matches_step_n() {
        let mut rng = Rng(0x5EED_0F00_D15C_0001);
        let mut fast_calls = 0u32;
        for case in 0..3000 {
            let (mut a, mut b) = if case % 10 == 0 {
                (i2s_block(), i2s_block())
            } else {
                let seed = rng.0;
                let a = random_block(&mut rng, case);
                let b = random_block(&mut Rng(seed), case);
                (a, b)
            };
            if case % 10 != 0 {
                // Side-set of 0 to 3 pins, with the enable bit or as pin
                // directions on some cases.
                let side = (rng.below(4) << 29, rng.below(4) << 29);
                for pio in [&mut a, &mut b] {
                    let sm = &mut pio.sm[1];
                    sm.pinctrl = (sm.pinctrl & 0x1FFF_83FF) | side.0 | ((side.1 >> 27) << 10);
                    sm.execctrl |= ((case % 5 == 0) as u32) << 30 | ((case % 7 == 0) as u32) << 29;
                    pio.recompute_any_sideset();
                }
            }
            if case % 13 == 0 {
                a.set_sm_enabled(2, true);
                b.set_sm_enabled(2, true);
            }
            let mut cache = QuietCache::default();
            let gpio = rng.next();
            for _ in 0..6 {
                let n = rng.below(900);
                let before = full_state(&a);
                a.step_n(n, gpio);
                b.step_quiet(n, gpio, &mut cache);
                assert_eq!(full_state(&a), full_state(&b), "case {case}, {n} clocks");
                fast_calls += (full_state(&a) != before) as u32;
                // A register write in between: the cache must notice.
                if rng.below(8) == 0 {
                    let v = rng.next();
                    a.sm[1].pinctrl ^= v & 0x0010_0421;
                    b.sm[1].pinctrl ^= v & 0x0010_0421;
                }
                if rng.below(8) == 0 {
                    let (slot, v) = (rng.below(4) as usize, 0xE020 | rng.below(32) as u16);
                    a.instr_mem[slot] = v;
                    b.instr_mem[slot] = v;
                }
            }
        }
        assert!(fast_calls > 5000, "{fast_calls} calls moved state");
    }

    /// The cached walk gives the span the plain one gives.
    #[test]
    fn cached_span_equals_plain_span() {
        let mut rng = Rng(0xABCD_0000_1111_2222);
        let mut cache = QuietCache::default();
        for case in 0..2000 {
            let mut pio = random_block(&mut rng, case);
            let gpio = rng.next();
            for _ in 0..4 {
                pio.step_n(rng.below(300), gpio);
                assert_eq!(pio.quiet_span_cached(gpio, &mut cache), pio.quiet_span(gpio), "case {case}");
            }
        }
    }

    /// Random programs: whatever span is promised, cycle-by-cycle stepping
    /// shows no FIFO or flag change inside it, and pads move only on the
    /// driven pins.
    #[test]
    fn quiet_span_matches_stepping() {
        let mut rng = Rng(0xC0FF_EE00_1234_0001);
        let (mut promised, mut bounded) = (0u32, 0u32);
        for case in 0..4000 {
            let mut pio = random_block(&mut rng, case);
            let gpio = rng.next();
            pio.step_n(rng.below(200), gpio);
            let q = pio.quiet_span(gpio);
            if q.cycles == 0 {
                continue;
            }
            promised += 1;
            bounded += (q.cycles != u32::MAX) as u32;
            let seen = outside(&pio);
            let pads = (pio.pad_out, pio.pad_oe);
            for i in 0..q.cycles.min(3000) {
                pio.step(gpio);
                assert_eq!(outside(&pio), seen, "case {case} cycle {i} of {}", q.cycles);
                assert_eq!((pio.pad_out ^ pads.0) & !q.driven, 0, "case {case}: pad outside the driven pins");
                assert_eq!((pio.pad_oe ^ pads.1) & !q.driven, 0, "case {case}: direction outside the driven pins");
            }
        }
        assert!(promised > 500 && bounded > 100, "promised {promised}, bounded {bounded}");
    }
}
