//! Event clock of the Serial model: a run with [`Emulator::event_clock`] on
//! leaves the state of a run with it off, at every return of a run call.
//! JIT HLD §16.10.

use crate::{BlockMode, Config, Emulator, EvStats};

const PWM: u32 = 0x4005_0000;
const PIO0: u32 = 0x5020_0000;
const PIO1: u32 = 0x5030_0000;
const TIMER: u32 = 0x4005_4000;
const SIO: u32 = 0xD000_0000;

#[derive(Clone, Copy, Debug)]
struct Scene {
    q: u32,
    two_core: bool,
    blocks: bool,
    /// Integer clock divider of the I2S state machine. At 50 a word lasts
    /// longer than a PWM period and the FIFO stays fed; at 13 the state
    /// machine mostly waits for a word.
    div: u32,
    /// Core 1 also reads GPIO_IN every 1024 turns.
    reads_pins: bool,
    /// The handler writes zeros to the I2S FIFO, so the data pin rests.
    silent: bool,
}

/// Two cores and three peripherals with nothing from a firmware image:
///
/// - Core 0 polls PIO0 FSTAT and a counter word; with parking it parks.
/// - Core 1 counts, reads a PWM counter every 1024 turns, and takes the PWM
///   wrap interrupt, whose handler clears INTR, bumps the counter word and
///   writes a word made from it to the I2S TX FIFO.
/// - PWM slice 0 wraps every 3000 cycles with its interrupt enabled; slice
///   1 wraps every 78 with none.
/// - PIO1 SM3 runs the I2S output program; PIO0 SM0 waits on GPIO4, which
///   the test holds from outside.
/// - TIMER alarm 0 is armed with no interrupt enable.
fn build(s: Scene, on: bool) -> Emulator {
    let mut emu = Emulator::new(Config::default());
    emu.step_quantum = s.q;
    emu.event_clock = on;
    emu.idle.two_core = s.two_core;
    if s.blocks {
        emu.blocks.mode = BlockMode::On;
        emu.blocks.jit = cfg!(feature = "jit");
    }
    let b = &mut emu.bus;
    for v in 0..48 {
        b.write32(0x2000_0000 + 4 * v, 0x2000_1200 | 1);
    }
    b.write16(0x2000_1200, 0xE7FE);
    b.write32(0x2000_0000 + 20 * 4, 0x2000_1100 | 1);
    b.ppb[0].vtor = 0x2000_0000;
    b.ppb[1].vtor = 0x2000_0000;
    let core0 = [
        0x6808u16, // 1000: ldr r0, [r1]     PIO0 FSTAT
        0x6832,    // 1002: ldr r2, [r6]     the counter word
        0x42BA,    // 1004: cmp r2, r7
        0xD0FB,    // 1006: beq 1000
        0x1C17,    // 1008: adds r7, r2, #0
        0x3501,    // 100A: adds r5, #1
        0xE7F8,    // 100C: b 1000
    ];
    let core1 = [
        0x3301u16, // 1400: adds r3, #1
        0x0598,    // 1402: lsls r0, r3, #22
        0xD1FC,    // 1404: bne 1400
        0x6820,    // 1406: ldr r0, [r4]     PWM CH1_CTR
        0x182D,    // 1408: adds r5, r5, r0
        if s.reads_pins { 0x6830 } else { 0xBF00 }, // 140A: ldr r0, [r6]  GPIO_IN
        0x182D,    // 140C: adds r5, r5, r0
        0xE7F7,    // 140E: b 1400
    ];
    let handler = [
        0x4805u16, // 1100: ldr r0, =PWM INTR
        0x2101,    // 1102: movs r1, #1
        0x6001,    // 1104: str r1, [r0]
        0x4805,    // 1106: ldr r0, =PIO1 TXF3
        0x4905,    // 1108: ldr r1, =counter
        0x680A,    // 110A: ldr r2, [r1]
        0x3201,    // 110C: adds r2, #1
        0x600A,    // 110E: str r2, [r1]
        0x4B04,    // 1110: ldr r3, =pattern
        if s.silent { 0x4013 } else { 0x4053 }, // 1112: ands or eors r3, r2
        0x6003,    // 1114: str r3, [r0]
        0x4770,    // 1116: bx lr
    ];
    for (base, code) in [(0x2000_1000u32, &core0[..]), (0x2000_1400, &core1[..]), (0x2000_1100, &handler[..])] {
        for (i, hw) in code.iter().enumerate() {
            b.write16(base + 2 * i as u32, *hw);
        }
    }
    let pattern = if s.silent { 0 } else { 0x00FF_F0F0 };
    for (i, w) in [PWM + 0xA4, PIO1 + 0x1C, 0x2000_0100, pattern].iter().enumerate() {
        b.write32(0x2000_1118 + 4 * i as u32, *w);
    }
    // Every peripheral out of reset.
    b.write32(0x4000_C000, 0);
    b.write32(PWM + 0x10, 2999);
    b.write32(PWM + 0x24, 77);
    b.write32(PWM, 1);
    b.write32(PWM + 0x14, 1);
    b.write32(PWM + 0xA8, 1);
    b.set_active_core(1);
    b.write32(0xE000_E100, 1 << 4);
    b.set_active_core(0);
    // PIO1 SM3: the pico-extras I2S output, one bit per OUT, autopull at 32.
    for (i, insn) in [0x7001u32, 0x1840, 0x6001, 0xE82E, 0x6001, 0x0844, 0x7001, 0xF82E].iter().enumerate() {
        b.write32(PIO1 + 0x48 + 4 * i as u32, *insn);
    }
    b.write32(PIO1 + 0x110, (s.div << 16) | (77 << 8));
    b.write32(PIO1 + 0x114, 7 << 12);
    b.write32(PIO1 + 0x118, 1 << 17);
    // set pindirs, 7 over GPIO16 to 18 makes the three pins outputs, as
    // the SDK's pio_sm_set_consecutive_pindirs does.
    b.write32(PIO1 + 0x124, (3 << 26) | (16 << 5));
    b.write32(PIO1 + 0x120, 0xE087);
    b.write32(PIO1 + 0x124, (2 << 29) | (1 << 20) | (17 << 10) | 16);
    b.write32(PIO1 + 0x120, 0x0007);
    b.write32(PIO1, 1 << 3);
    // PIO0 SM0: wait 0 gpio 4; wait 1 gpio 4; jmp 0, at half the system clock.
    for (i, insn) in [0x2004u32, 0x2084, 0x0000].iter().enumerate() {
        b.write32(PIO0 + 0x48 + 4 * i as u32, *insn);
    }
    b.write32(PIO0 + 0xC8, 2 << 16);
    b.write32(PIO0 + 0xCC, 31 << 12);
    b.write32(PIO0, 1);
    b.external_gpio_in_mask = 1 << 4;
    b.external_gpio_in_override = 1 << 4;
    b.gpio_in |= 1 << 4;
    let now = b.read32(TIMER + 0x28);
    b.write32(TIMER + 0x10, now.wrapping_add(900));
    for (k, pc, sp) in [(0usize, 0x2000_1000u32, 0x2000_2000u32), (1, 0x2000_1400, 0x2000_3000)] {
        let c = &mut emu.cores[k];
        c.regs.r = [0; 16];
        c.regs.r[13] = sp;
        c.regs.msp = sp;
        c.regs.set_pc(pc);
    }
    emu.cores[0].regs.r[1] = PIO0 + 4;
    emu.cores[0].regs.r[6] = 0x2000_0100;
    emu.cores[1].regs.r[4] = PWM + 0x1C;
    emu.cores[1].regs.r[6] = SIO + 4;
    emu.cores[1].wake();
    emu
}

/// Everything an embedder can see between run calls.
fn state(emu: &mut Emulator) -> Vec<u64> {
    let mut v = vec![emu.clock.cycles, emu.bus.gpio_in as u64, emu.bus.irq_pending() as u64];
    for c in &emu.cores {
        v.extend(c.regs.r.iter().map(|&r| r as u64));
        v.extend([c.cycles, c.regs.xpsr as u64, c.is_halted() as u64]);
    }
    for k in 0..2 {
        v.extend([emu.bus.nvics[k].pending_and_enabled() as u64, emu.bus.ppb[k].icsr as u64, emu.bus.wfe_waiting[k] as u64]);
        v.extend([emu.idle.parked_cycles[k], emu.idle.skipped_cycles[k], emu.idle.stats[k].parks, emu.idle.stats[k].snaps]);
    }
    for off in (0..0x4000).step_by(4) {
        v.push(emu.bus.memory.sram_read32(off) as u64);
    }
    for p in &emu.bus.pio {
        v.extend([p.pad_out as u64, p.pad_oe as u64, p.fstat() as u64, p.flevel() as u64, p.pending_irqs() as u64]);
        for sm in &p.sm {
            v.extend([sm.pc() as u64, sm.x() as u64, sm.stall_cycles]);
            v.extend(sm.pc_visits.iter());
        }
    }
    // PWM counters and latch, TIMER latch and armed bits, IO_BANK0 latches.
    for a in [PWM + 0x08, PWM + 0x1C, PWM + 0xA4, PWM + 0xB0, TIMER + 0x34, TIMER + 0x20, PIO1 + 0x08] {
        v.push(emu.bus.read32(a) as u64);
    }
    for bank in 0..4 {
        v.push(emu.bus.read32(0x4001_40F0 + 4 * bank) as u64);
    }
    v.push(emu.pio_tick_count);
    v
}

/// Runs the scene through `calls` run calls of mixed lengths, moving the
/// outside pin now and then, and returns the state after every call.
fn drive(s: Scene, on: bool, calls: usize) -> (Vec<Vec<u64>>, EvStats) {
    let mut emu = build(s, on);
    let q = s.q as u64;
    let lens = [37 * q + 5, 3, q, 11 * q, 1, 200 * q, 2 * q + 1, 64 * q];
    let mut out = Vec::new();
    for i in 0..calls {
        match i % 23 {
            7 => {
                emu.bus.external_gpio_in_override = 0;
                emu.bus.gpio_in &= !(1 << 4);
            }
            11 => {
                emu.bus.external_gpio_in_override = 1 << 4;
                emu.bus.gpio_in |= 1 << 4;
            }
            _ => {}
        }
        let n = lens[i % lens.len()];
        match i % 5 {
            // A watched pin nothing drives, and one the I2S output drives.
            3 => emu.run_watch(n, 1 << 4).unwrap(),
            4 => emu.run_watch(n, 1 << 17).unwrap(),
            _ => emu.run(n).unwrap(),
        };
        out.push(state(&mut emu));
    }
    (out, emu.ev_stats())
}

fn scenes() -> Vec<Scene> {
    let mut v = Vec::new();
    for q in [64, 512, 100] {
        for two_core in [false, true] {
            for blocks in [false, true] {
                for div in [50, 13] {
                    v.push(Scene { q, two_core, blocks, div, reads_pins: false, silent: div == 50 && two_core });
                }
            }
        }
    }
    v.push(Scene { q: 512, two_core: true, blocks: true, div: 50, reads_pins: true, silent: false });
    v.push(Scene { q: 64, two_core: false, blocks: false, div: 13, reads_pins: true, silent: true });
    v
}

#[test]
fn ev_matches_per_quantum_tail() {
    let mut total = EvStats::default();
    for s in scenes() {
        let (off, off_stats) = drive(s, false, 120);
        let (on, stats) = drive(s, true, 120);
        assert_eq!(off_stats, EvStats::default(), "{s:?}: the clock ran while off");
        for (i, (a, b)) in off.iter().zip(&on).enumerate() {
            if a != b {
                let at = a.iter().zip(b).position(|(x, y)| x != y);
                panic!("{s:?}: call {i} differs at {at:?}: off {:x?} on {:x?}; {stats:?}", at.map(|k| a[k]), at.map(|k| b[k]));
            }
        }
        // The handler ran, and the clock found quiet spans to skip.
        assert!(off.last().unwrap()[3..].iter().any(|&x| x != 0));
        let boundaries = stats.light + stats.full;
        assert!(stats.spans > 0 && stats.light * 4 > boundaries, "{s:?}: too few light boundaries, {stats:?}");
        total.ended_until += stats.ended_until;
        total.ended_access += stats.ended_access;
        total.ended_return += stats.ended_return;
        total.catchups += stats.catchups;
    }
    // Spans ended in each of the three ways, and accesses caught up.
    assert!(total.ended_until > 0 && total.ended_access > 0 && total.ended_return > 0 && total.catchups > 0, "{total:?}");
}

/// One call for a span gives the boundaries of a call per quantum, with the
/// clock off and on: what lets an embedder ask for long runs.
#[test]
fn long_run_equals_quantum_calls() {
    for s in scenes().into_iter().step_by(3) {
        for on in [false, true] {
            let mut long = build(s, on);
            let mut short = build(s, on);
            let mut done = 0;
            for span in [5000u64, 77, 123_456, 9 * s.q as u64] {
                done += long.run(span).unwrap();
                while short.clock.cycles < done {
                    short.run(s.q as u64).unwrap();
                }
                assert_eq!(state(&mut long), state(&mut short), "{s:?} on {on} span {span}");
            }
        }
    }
}

/// A watched pin ends the call at the boundary where it moves, on and off.
#[test]
fn run_watch_returns_at_the_pin_change() {
    for on in [false, true] {
        let s = Scene { q: 512, two_core: true, blocks: false, div: 50, reads_pins: false, silent: false };
        let mut emu = build(s, on);
        // LRCLK of the I2S output is GPIO18. It first moves once the first
        // word has gone out, and a boundary sees it within a word.
        let ran = emu.run_watch(1_000_000, 1 << 18).unwrap();
        assert!(ran < 40 * 512, "on {on}: ran {ran}");
        // Nothing moves GPIO4.
        let ran = emu.run_watch(100_000, 1 << 4).unwrap();
        assert!(ran >= 100_000, "on {on}: ran {ran}");
    }
}

/// Core 0 flips GPIO5 through SIO GPIO_OUT_XOR about every 1030 cycles, at
/// a quantum of 8192.
fn toggler(on: bool, blocks: bool) -> Emulator {
    let mut emu = Emulator::new(Config::default());
    emu.step_quantum = 8192;
    emu.event_clock = on;
    if blocks {
        emu.blocks.mode = BlockMode::On;
        emu.blocks.jit = cfg!(feature = "jit");
    }
    let code = [
        0x20FFu16, // 1000: movs r0, #255
        0x3801,    // 1002: subs r0, #1
        0xD1FD,    // 1004: bne 1002
        0x600A,    // 1006: str r2, [r1]     GPIO_OUT_XOR
        0xE7FA,    // 1008: b 1000
    ];
    for (i, hw) in code.iter().enumerate() {
        emu.bus.write16(0x2000_1000 + 2 * i as u32, *hw);
    }
    emu.bus.write32(SIO + 0x24, 1 << 5);
    let c = &mut emu.cores[0];
    c.regs.r = [0; 16];
    c.regs.r[1] = SIO + 0x1C;
    c.regs.r[2] = 1 << 5;
    c.regs.r[13] = 0x2000_2000;
    c.regs.msp = 0x2000_2000;
    c.regs.set_pc(0x2000_1000);
    emu
}

/// A core store that moves a watched pin ends the call within
/// `PIN_WRITE_SPAN` of the store, not at the end of a long quantum; a plain
/// run keeps whole quanta.
#[test]
fn run_watch_ends_soon_after_a_pin_store() {
    for on in [false, true] {
        for blocks in [false, true] {
            let mut emu = toggler(on, blocks);
            let mut level = 0;
            for i in 0..4 {
                let ran = emu.run_watch(1_000_000, 1 << 5).unwrap();
                level ^= 1 << 5;
                assert_eq!(emu.bus.gpio_in & (1 << 5), level, "on {on} blocks {blocks} call {i}");
                assert!((900..=1100 + crate::PIN_WRITE_SPAN).contains(&ran), "on {on} blocks {blocks} call {i}: ran {ran}");
            }
            assert_eq!(emu.run(100).unwrap(), 8192, "on {on} blocks {blocks}");
        }
    }
}
