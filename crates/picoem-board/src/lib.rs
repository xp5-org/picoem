//! picoem-board: several picoem chips and scripted devices on one board, joined by nets, run in
//! board time.
//!
//! Design: `wrk_docs/2026.11.30 - HLD - Multi-Device Board Simulation V1.md`, §5.2 for the
//! scheduler and §9.2 for the shared bus.
//!
//! Board time is in picoseconds. Each part, an RP2350 or a [`Device`], runs on its own clock and
//! converts its cycles to board time with its rate. The scheduler always runs the part furthest
//! behind, and only up to its horizon: the earliest board time an input net of that part could
//! still change, which is the time of the net's slowest driver plus the net's delay.
//!
//! An output change is stamped with the cycle it was made in: for an RP2350 through
//! `Emulator::pin_out_log_*`, which composes SIO and the PIO pads at their own cycles, so the
//! stamp does not depend on the quantum. A net with several drivers is resolved in time order,
//! and only up to the time every driver has reached, since a driver further behind may still
//! change the net earlier. The resolved level reaches each reader at its board time plus the net
//! delay, and the reader's run is cut at that cycle, so the edge lands exactly there whatever the
//! quantum. Stepping every part one cycle at a time must therefore give the same edges;
//! `Board::run` with `max_quantum` 1 is that reference.
//!
//! Inputs are applied through `gpio_external_in`, which the emulator merges at the start of each
//! quantum, so the cores and the PIO both see an input from its own cycle on.

use rp2350_emu::{Config, Emulator};
use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::Ordering;

pub mod bus4;
pub mod flow;
pub mod netlist;

pub const PS_PER_S: u128 = 1_000_000_000_000;

/// GPIOs whose setup is logged, all of an RP2350B; an RP2350A has the first 30.
pub const GPIO_SETUP_COUNT: usize = 48;

/// A scripted part: anything that is not an emulated chip, such as a host or a glue model.
pub trait Device {
    /// Runs `n` cycles with the input pins at `inputs`, one bit per pin.
    fn step(&mut self, n: u64, inputs: u32);
    /// Output changes since the last call: cycle, levels of pins 0..31, output enables.
    /// The cycle of every entry is above the cycle count before the run that made it.
    fn take_outputs(&mut self) -> Vec<(u64, u32, u32)>;
    /// The cycles run so far.
    fn cycles(&self) -> u64;
    /// True once the device has nothing more to do; the board run stops there.
    fn done(&self) -> bool {
        false
    }
    /// The logical blocks the device can be in, for [`flow`]: a name, and for a wait the input
    /// pins whose edges can end it. Empty when the device does not report its states.
    fn states(&self) -> &'static [(&'static str, &'static [u8])] {
        &[]
    }
    /// Block changes since the last call: cycle, index into [`Device::states`]. The device is in
    /// block 0 until its first entry.
    fn take_states(&mut self) -> Vec<(u64, u16)> {
        Vec::new()
    }
    /// Lets a caller reach the concrete type after a run.
    fn as_any(&self) -> &dyn std::any::Any;
}

pub enum PartKind {
    Rp2350(Box<Emulator>),
    Dev(Box<dyn Device>),
}

/// One part on the board.
pub struct Chip {
    pub name: String,
    pub kind: PartKind,
    pub hz: u64,
    /// The part's clock error in parts per million: its cycles run at hz times (1 + ppm / 1e6).
    pub ppm: i32,
    /// Board time of the part's cycle 0, below one clock period; it sets where the part's clock
    /// edges fall against the other parts'.
    pub phase_ps: u64,
    /// The clock group the part is in, set by `Board::clock_group`: the PLL's VCO rate and the
    /// part's fixed skew in ps. A seeded phase then snaps to the VCO step, §9.3 clocking B.
    pub group: Option<(u64, u64)>,
    /// Width in ps of the sampling window before each of the part's clock edges: an input edge
    /// that lands inside it is taken at that clock edge or the next, by a seeded choice, G33.
    /// 0 takes every edge at the first clock edge at or after it.
    pub window_ps: u64,
    /// The largest extra delay in ps a seeded jitter adds to each input edge, G35; 0 for none.
    pub jitter_ps: u64,
    /// Input edges that landed inside the sampling window.
    pub meta: u64,
    rng: u64,
    /// The cycle the last input edge of each pin was queued for; a later edge never lands before it.
    last_at: [u64; 32],
    /// Input edges not yet applied: part cycle, pin, level.
    queue: VecDeque<(u64, u8, bool)>,
    ext_in: u32,
    ext_mask: u32,
    /// Output pins of this part: pin, net, index of this part among the net's drivers.
    outs: Vec<(u8, usize, usize)>,
    /// Quanta run, for the report.
    pub quanta: u64,
    /// Every input edge that reached this part from a net: the part's own cycle it lands on, the
    /// pin, the new level, and the part that made the edge, which is this part itself when it
    /// reads back a net it drives. The part sees the level from that clock edge on.
    pub in_edges: Vec<(u64, u8, bool, usize)>,
    /// Last `(out, oe)` sent to each output pin's net.
    last: Vec<(bool, bool)>,
    /// Every change of a GPIO's setup on an RP2350: the cycle of the quantum end it was seen at,
    /// the GPIO, FUNCSEL and the pad register, as `Emulator::gpio_setup` gives them. Before a
    /// GPIO's first entry it has its reset setup, FUNCSEL 0 and pad 0 in the emulator.
    pub setup: Vec<(u64, u8, u8, u16)>,
    setup_now: Vec<(u8, u16)>,
    setup_writes: u64,
    /// Every change of `(out, oe)` of a GPIO0..31 that drives no net, such as an LED or a debug
    /// pin: the part cycle it was made at, the GPIO, out, oe. Before its first entry a pin is
    /// undriven and low.
    pub off_net: Vec<(u64, u8, bool, bool)>,
    off_last: (u32, u32),
}

impl Chip {
    /// The part's real clock in millionths of a hertz: hz times (1e6 + ppm).
    fn micro_hz(&self) -> u128 {
        self.hz as u128 * (1_000_000 + self.ppm as i64) as u128
    }

    /// Board time of part cycle `c`, rounded down.
    pub fn ps(&self, c: u64) -> u64 {
        self.phase_ps + (c as u128 * PS_PER_S * 1_000_000 / self.micro_hz()) as u64
    }

    /// First part cycle at or after board time `ps`.
    pub fn cycle_at(&self, ps: u64) -> u64 {
        let t = ps.saturating_sub(self.phase_ps) as u128;
        (t * self.micro_hz()).div_ceil(PS_PER_S * 1_000_000) as u64
    }

    /// Last part cycle at or before board time `ps`; 0 before the part's first edge.
    pub fn cycle_before(&self, ps: u64) -> u64 {
        let t = ps.saturating_sub(self.phase_ps) as u128;
        (t * self.micro_hz() / (PS_PER_S * 1_000_000)) as u64
    }

    pub fn cycles(&self) -> u64 {
        match &self.kind {
            PartKind::Rp2350(e) => e.clock.cycles,
            PartKind::Dev(d) => d.cycles(),
        }
    }

    pub fn now_ps(&self) -> u64 {
        self.ps(self.cycles())
    }

    /// The emulator of an RP2350 part.
    pub fn emu(&mut self) -> Option<&mut Emulator> {
        match &mut self.kind {
            PartKind::Rp2350(e) => Some(e),
            PartKind::Dev(_) => None,
        }
    }

    pub fn device_mut(&mut self) -> Option<&mut Box<dyn Device>> {
        match &mut self.kind {
            PartKind::Dev(d) => Some(d),
            PartKind::Rp2350(_) => None,
        }
    }

    pub fn device(&self) -> Option<&dyn Device> {
        match &self.kind {
            PartKind::Dev(d) => Some(d.as_ref()),
            PartKind::Rp2350(_) => None,
        }
    }

    fn done(&self) -> bool {
        matches!(&self.kind, PartKind::Dev(d) if d.done())
    }

    fn set_inputs(&mut self) {
        if let PartKind::Rp2350(e) = &mut self.kind {
            e.bus.gpio_external_in.store(self.ext_in, Ordering::Relaxed);
        }
    }

    fn run(&mut self, n: u64) {
        match &mut self.kind {
            PartKind::Rp2350(e) => {
                e.step_quantum = n as u32;
                e.step().expect("serial step");
            }
            PartKind::Dev(d) => d.step(n, self.ext_in),
        }
        self.quanta += 1;
    }

    /// Logs the GPIO setup changes since the last call, at the current cycle.
    fn log_setup(&mut self) {
        let PartKind::Rp2350(e) = &self.kind else { return };
        let w = e.gpio_setup_writes();
        if w == self.setup_writes {
            return;
        }
        self.setup_writes = w;
        let cycle = e.clock.cycles;
        for g in 0..GPIO_SETUP_COUNT {
            let now = e.gpio_setup(g);
            if now != self.setup_now[g] {
                self.setup_now[g] = now;
                self.setup.push((cycle, g as u8, now.0, now.1));
            }
        }
    }

    /// The part cycle an input edge reaching pin `pin` at board time `arrive` lands on, after
    /// the part's jitter and sampling window; never before the pin's last edge.
    fn landing(&mut self, arrive: u64, pin: u8) -> u64 {
        let mut arrive = arrive;
        if self.jitter_ps > 0 {
            arrive += self.next_rand() % (self.jitter_ps + 1);
        }
        let mut at = self.cycle_at(arrive);
        if self.window_ps > 0 && self.ps(at) - arrive < self.window_ps {
            self.meta += 1;
            at += self.next_rand() & 1;
        }
        let p = pin as usize & 31;
        at = at.max(self.last_at[p]);
        self.last_at[p] = at;
        at
    }

    fn next_rand(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(self.rng)
    }

    fn take_outputs(&mut self) -> Vec<(u64, u32, u32)> {
        match &mut self.kind {
            PartKind::Rp2350(e) => e.pin_out_log_take(),
            PartKind::Dev(d) => d.take_outputs(),
        }
    }
}

/// How a net with several drivers resolves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetKind {
    /// One driver; the level is `out` where `oe` is set, else low.
    PushPull,
    /// Any number of drivers; one enabled driver sets the level, none leaves it to `pull`, two
    /// or more at one instant is contention.
    TriState(Pull),
    /// Wired-AND: any driver enabled with `out` low pulls the net low, else it is high. A driver
    /// enabled with `out` high is a fault.
    OpenDrain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pull {
    Up,
    Down,
    /// A bus keeper: the last driven level stays.
    Keep,
}

/// Bus figures of one tri-state net.
#[derive(Debug, Clone, Default)]
pub struct NetStats {
    /// Board time with at least one driver enabled.
    pub driven_ps: u64,
    /// Handovers: one driver released the net and a different one enabled next.
    pub handovers: u64,
    /// The smallest time from one driver releasing the net to a different one enabling it.
    pub min_gap_ps: Option<u64>,
    /// Instants where two or more drivers were enabled.
    pub contentions: u64,
    active_since: Option<u64>,
    last_release: Option<(u64, usize)>,
}

/// A net: drivers, readers and one delay to every reader.
pub struct Net {
    pub name: String,
    pub kind: NetKind,
    pub delay_ps: u64,
    pub drivers: Vec<(usize, u8)>,
    pub readers: Vec<(usize, u8)>,
    pub level: bool,
    /// Every change of the resolved level: board time, new level.
    pub edges: Vec<(u64, bool)>,
    /// Per edge, the part that made it: of the drivers that changed at that instant, the first
    /// that drives the new level, else the first that changed, such as one releasing a pull.
    pub edge_by: Vec<usize>,
    /// Every change of the VCD state, 0, 1, z or x: board time, state.
    pub vcd: Vec<(u64, char)>,
    /// Every change of a driver's output enable: board time, index into `drivers`, enabled.
    pub drive: Vec<(u64, usize, bool)>,
    pub stats: NetStats,
    drv: Vec<(bool, bool)>,
    pending: Vec<(u64, usize, bool, bool)>,
    vcd_state: char,
    enabled: Vec<usize>,
}

/// Something the board found wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    /// An edge reached a part at a cycle that part had already run past: a scheduler bug.
    LateEdge { net: String, chip: String, at_cycle: u64, chip_cycle: u64 },
    /// Two or more drivers enabled on a tri-state net at one instant.
    Contention { net: String, t_ps: u64, drivers: Vec<String> },
    /// A driver on an open-drain net enabled with its output high.
    DrivenHigh { net: String, t_ps: u64, driver: String },
}

pub struct Board {
    pub chips: Vec<Chip>,
    pub nets: Vec<Net>,
    pub faults: Vec<Fault>,
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

impl Board {
    pub fn new() -> Self {
        Board { chips: Vec::new(), nets: Vec::new(), faults: Vec::new() }
    }

    /// Sets part `i`'s clock error and the board time of its cycle 0, which must be below one
    /// clock period. Call before the run starts.
    pub fn set_clock(&mut self, i: usize, ppm: i32, phase_ps: u64) {
        let c = &mut self.chips[i];
        assert!(ppm.abs() < 1_000_000, "part {}: ppm {ppm}", c.name);
        assert!((phase_ps as u128) * (c.hz as u128) < PS_PER_S, "part {}: phase {phase_ps} ps is a clock period or more", c.name);
        c.ppm = ppm;
        c.phase_ps = phase_ps;
    }

    /// Gives every part a starting phase drawn from `seed`, below one clock period, so a sweep
    /// of seeds tries different alignments of the parts' clock edges, and seeds each part's
    /// sampling window and jitter choices. A part in a clock group gets its skew plus a whole
    /// number of VCO periods, one of the post-divider phases silicon picks at power-up. Seed 0
    /// leaves every free part at phase 0 and every grouped part at its skew. The same seed gives
    /// the same phases and choices.
    pub fn seed_phases(&mut self, seed: u64) {
        for (i, c) in self.chips.iter_mut().enumerate() {
            let period = (PS_PER_S / c.hz as u128) as u64;
            let z = splitmix64(seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            c.rng = splitmix64(z ^ 0x5EED);
            c.phase_ps = match c.group {
                _ if seed == 0 || period == 0 => c.group.map_or(0, |g| g.1),
                Some((vco, skew)) => skew + ((z % (vco / c.hz)) as u128 * PS_PER_S / vco as u128) as u64,
                None => z % period,
            };
        }
    }

    /// Puts `parts`, each a part and its skew in ps, on one clock reference, §9.3 clocking B:
    /// every part gets `ppm`, so none drifts against another, and `seed_phases` gives each a
    /// phase of its skew plus one of the `vco_hz / hz` post-divider steps of a PLL whose VCO runs
    /// at `vco_hz`. Every part must have the same hz, and the largest phase must stay under one
    /// clock period.
    pub fn clock_group(&mut self, parts: &[(usize, u64)], ppm: i32, vco_hz: u64) {
        for &(i, skew) in parts {
            let c = &mut self.chips[i];
            let steps = vco_hz / c.hz;
            assert!(steps >= 1 && steps * c.hz == vco_hz, "part {}: VCO {vco_hz} Hz is not a whole multiple of {} Hz", c.name, c.hz);
            let last = skew as u128 + (steps as u128 - 1) * PS_PER_S / vco_hz as u128;
            assert!(last * (c.hz as u128) < PS_PER_S, "part {}: skew {skew} ps leaves the last phase past one period", c.name);
            assert!(ppm.abs() < 1_000_000, "part {}: ppm {ppm}", c.name);
            c.ppm = ppm;
            c.group = Some((vco_hz, skew));
            c.phase_ps = skew;
        }
    }

    /// Sets part `i`'s input sampling: `window_ps` before each clock edge where an input edge may
    /// be taken at that edge or the next, G33, and up to `jitter_ps` of seeded extra delay on each
    /// input edge, G35. Call `seed_phases` after it to pick the seed of the choices.
    pub fn set_sampling(&mut self, i: usize, window_ps: u64, jitter_ps: u64) {
        let c = &mut self.chips[i];
        let period = c.ps(1) - c.ps(0);
        assert!(window_ps < period, "part {}: window {window_ps} ps is a clock period or more", c.name);
        c.window_ps = window_ps;
        c.jitter_ps = jitter_ps;
    }

    fn push_part(&mut self, name: &str, hz: u64, kind: PartKind) -> usize {
        self.chips.push(Chip {
            name: name.to_string(),
            kind,
            hz,
            ppm: 0,
            phase_ps: 0,
            group: None,
            window_ps: 0,
            jitter_ps: 0,
            meta: 0,
            rng: 0,
            last_at: [0; 32],
            queue: VecDeque::new(),
            ext_in: 0,
            ext_mask: 0,
            outs: Vec::new(),
            quanta: 0,
            in_edges: Vec::new(),
            last: Vec::new(),
            setup: Vec::new(),
            setup_now: vec![(0, 0); GPIO_SETUP_COUNT],
            setup_writes: 0,
            off_net: Vec::new(),
            off_last: (0, 0),
        });
        self.chips.len() - 1
    }

    /// Adds an RP2350 that runs `image` from SRAM at 0x2000_0000 on core 0 from its first byte,
    /// core 1 halted, with `r4` set to `r4`.
    pub fn add_rp2350_sram(&mut self, name: &str, hz: u64, image: &[u8], r4: u32) -> usize {
        let mut emu = Emulator::new(Config::default());
        emu.load_image(0x2000_0000, image);
        emu.core_mut(1).halt();
        let c = emu.core_mut(0);
        c.regs.faultmask = 0;
        c.regs.primask = 0;
        c.regs.r[4] = r4;
        c.regs.r[13] = 0x2008_0000;
        c.regs.msp = 0x2008_0000;
        c.regs.set_pc(0x2000_0000);
        emu.pin_out_log_enable();
        emu.pio_core_sync(true);
        self.push_part(name, hz, PartKind::Rp2350(Box::new(emu)))
    }

    /// Adds an RP2350 that runs `image` from SRAM at 0x2000_0000, which starts with a vector
    /// table: core 0 starts at its reset vector with its initial stack, `r0` set to `r0`, core 1
    /// halted. The PIO input synchroniser is modelled, and every part's PIO acts on a core's
    /// access at that access's cycle, `Emulator::pio_core_sync`.
    pub fn add_rp2350_vectors(&mut self, name: &str, hz: u64, image: &[u8], r0: u32) -> usize {
        let word = |i: usize| u32::from_le_bytes(image[4 * i..4 * i + 4].try_into().expect("vector table"));
        let (sp, pc) = (word(0), word(1));
        let mut emu = Emulator::new(Config::default());
        emu.load_image(0x2000_0000, image);
        emu.core_mut(1).halt();
        let c = emu.core_mut(0);
        c.regs.faultmask = 0;
        c.regs.primask = 0;
        c.regs.r[0] = r0;
        c.regs.r[13] = sp;
        c.regs.msp = sp;
        c.regs.set_pc(pc & !1);
        for pio in emu.bus.pio.iter_mut() {
            pio.input_sync_model = true;
        }
        emu.pin_out_log_enable();
        emu.pio_core_sync(true);
        self.push_part(name, hz, PartKind::Rp2350(Box::new(emu)))
    }

    pub fn add_device(&mut self, name: &str, hz: u64, dev: Box<dyn Device>) -> usize {
        self.push_part(name, hz, PartKind::Dev(dev))
    }

    /// Joins `from`'s output pin to every reader pin with a delay: a push-pull net.
    pub fn add_net(&mut self, name: &str, delay_ps: u64, from: (usize, u8), readers: &[(usize, u8)]) -> usize {
        self.add_bus(name, NetKind::PushPull, delay_ps, &[from], readers)
    }

    /// Adds a net of any kind. The delay must be at least one cycle of every part on the net:
    /// it is the lookahead that lets a part run ahead of the drivers at all.
    pub fn add_bus(&mut self, name: &str, kind: NetKind, delay_ps: u64, drivers: &[(usize, u8)], readers: &[(usize, u8)]) -> usize {
        assert!(kind != NetKind::PushPull || drivers.len() == 1, "net {name}: a push-pull net has one driver");
        for &(c, _) in readers.iter().chain(drivers) {
            let period = (self.chips[c].ps(1) - self.chips[c].ps(0)).max(1);
            assert!(delay_ps >= period, "net {name}: delay {delay_ps} ps is under one cycle of {}", self.chips[c].name);
        }
        let n = self.nets.len();
        for &(c, pin) in readers {
            let ch = &mut self.chips[c];
            ch.ext_mask |= 1 << pin;
            if let PartKind::Rp2350(e) = &mut ch.kind {
                e.bus.gpio_external_mask = ch.ext_mask;
            }
        }
        for (k, &(c, pin)) in drivers.iter().enumerate() {
            self.chips[c].outs.push((pin, n, k));
            self.chips[c].last.push((false, false));
        }
        let level = matches!(kind, NetKind::TriState(Pull::Up) | NetKind::OpenDrain);
        let vcd_state = match kind {
            NetKind::TriState(_) => 'z',
            _ => if level { '1' } else { '0' },
        };
        self.nets.push(Net {
            name: name.to_string(),
            kind,
            delay_ps,
            drivers: drivers.to_vec(),
            readers: readers.to_vec(),
            level,
            edges: Vec::new(),
            edge_by: Vec::new(),
            vcd: Vec::new(),
            drive: Vec::new(),
            stats: NetStats::default(),
            drv: vec![(false, false); drivers.len()],
            pending: Vec::new(),
            vcd_state,
            enabled: Vec::new(),
        });
        if level {
            for &(c, pin) in readers {
                let ch = &mut self.chips[c];
                ch.ext_in |= 1 << pin;
                ch.set_inputs();
            }
        }
        n
    }

    /// The latest board time part `i` may run to without an input edge arriving inside the run.
    fn horizon(&self, i: usize) -> u64 {
        let mut h = u64::MAX;
        for n in &self.nets {
            if !n.readers.iter().any(|&(c, _)| c == i) {
                continue;
            }
            for &(d, _) in &n.drivers {
                if d != i || n.drivers.len() > 1 {
                    h = h.min(self.chips[d].now_ps().saturating_add(n.delay_ps));
                }
            }
        }
        h
    }

    /// Runs every part to board time `end_ps`, or until a device is done. `max_quantum` caps one
    /// step; 1 is the cycle-by-cycle reference.
    pub fn run(&mut self, end_ps: u64, max_quantum: u64) {
        for i in 0..self.chips.len() {
            self.collect_outputs(i);
        }
        self.resolve();
        loop {
            let i = (0..self.chips.len()).min_by_key(|&i| self.chips[i].now_ps()).expect("a board has parts");
            let now = self.chips[i].cycles();
            if self.chips[i].now_ps() >= end_ps || self.chips.iter().any(|c| c.done()) {
                break;
            }
            self.apply_inputs(i, now);
            let ch = &self.chips[i];
            let mut target = ch.cycle_before(self.horizon(i).min(end_ps));
            if let Some(&(c, _, _)) = ch.queue.iter().min_by_key(|e| e.0) {
                target = target.min(c);
            }
            target = target.min(now + max_quantum).max(now + 1);
            self.chips[i].run(target - now);
            self.collect_outputs(i);
            self.resolve();
        }
        for i in 0..self.chips.len() {
            self.collect_outputs(i);
        }
        self.resolve();
    }

    fn apply_inputs(&mut self, i: usize, now: u64) {
        let ch = &mut self.chips[i];
        let mut changed = false;
        let mut k = 0;
        while k < ch.queue.len() {
            let (c, pin, level) = ch.queue[k];
            if c <= now {
                ch.ext_in = (ch.ext_in & !(1 << pin)) | ((level as u32) << pin);
                ch.queue.remove(k);
                changed = true;
            } else {
                k += 1;
            }
        }
        if changed {
            ch.set_inputs();
        }
    }

    fn collect_outputs(&mut self, i: usize) {
        self.chips[i].log_setup();
        let log = self.chips[i].take_outputs();
        let net_out = self.chips[i].outs.iter().fold(0u32, |m, o| m | 1 << o.0);
        for (cycle, out, oe) in log {
            let ch = &mut self.chips[i];
            let (lo, le) = ch.off_last;
            let moved = ((out ^ lo) | (oe ^ le)) & !net_out;
            for g in (0..32).filter(|g| moved >> g & 1 != 0) {
                ch.off_net.push((cycle, g as u8, out >> g & 1 != 0, oe >> g & 1 != 0));
            }
            ch.off_last = (out, oe);
            let t = self.chips[i].ps(cycle);
            for k in 0..self.chips[i].outs.len() {
                let (pin, n, d) = self.chips[i].outs[k];
                let st = ((out >> pin) & 1 != 0, (oe >> pin) & 1 != 0);
                if st == self.chips[i].last[k] {
                    continue;
                }
                self.chips[i].last[k] = st;
                self.nets[n].pending.push((t, d, st.0, st.1));
            }
        }
    }

    /// Resolves every net up to the board time all its drivers have reached, and sends the
    /// level changes to the readers.
    fn resolve(&mut self) {
        for n in 0..self.nets.len() {
            if self.nets[n].pending.is_empty() {
                continue;
            }
            let safe = self.nets[n].drivers.iter().map(|&(d, _)| self.chips[d].now_ps()).min().unwrap_or(0);
            let net = &mut self.nets[n];
            net.pending.sort_by_key(|e| e.0);
            let cut = net.pending.partition_point(|e| e.0 <= safe);
            if cut == 0 {
                continue;
            }
            let ready: Vec<_> = net.pending.drain(..cut).collect();
            let mut k = 0;
            while k < ready.len() {
                let t = ready[k].0;
                let mut changed = Vec::new();
                while k < ready.len() && ready[k].0 == t {
                    let (_, d, out, oe) = ready[k];
                    self.nets[n].drv[d] = (out, oe);
                    changed.push(d);
                    k += 1;
                }
                self.settle(n, t, &changed);
            }
        }
    }

    /// Computes net `n` from its drivers at board time `t`, records it and sends a level change.
    fn settle(&mut self, n: usize, t: u64, changed: &[usize]) {
        let net = &mut self.nets[n];
        let enabled: Vec<usize> = (0..net.drv.len()).filter(|&d| net.drv[d].1).collect();
        let (level, state) = match net.kind {
            NetKind::PushPull => {
                let l = net.drv[0].0 && net.drv[0].1;
                (l, if l { '1' } else { '0' })
            }
            NetKind::OpenDrain => {
                for &d in &enabled {
                    if net.drv[d].0 && !net.enabled.contains(&d) {
                        let driver = self.chips[net.drivers[d].0].name.clone();
                        self.faults.push(Fault::DrivenHigh { net: net.name.clone(), t_ps: t, driver });
                    }
                }
                let low = enabled.iter().any(|&d| !net.drv[d].0);
                (!low, if low { '0' } else { '1' })
            }
            NetKind::TriState(pull) => {
                let s = &mut net.stats;
                match (net.enabled.len(), enabled.len()) {
                    (0, e) if e > 0 => {
                        s.active_since = Some(t);
                        if let Some((tr, dr)) = s.last_release
                            && !enabled.contains(&dr)
                        {
                            s.handovers += 1;
                            let gap = t - tr;
                            s.min_gap_ps = Some(s.min_gap_ps.map_or(gap, |g| g.min(gap)));
                        }
                    }
                    (p, 0) if p > 0 => {
                        s.driven_ps += t - s.active_since.take().unwrap_or(t);
                        s.last_release = Some((t, net.enabled[0]));
                    }
                    _ => {}
                }
                if enabled.len() >= 2 && net.enabled.len() < 2 {
                    s.contentions += 1;
                    let drivers = enabled.iter().map(|&d| self.chips[net.drivers[d].0].name.clone()).collect();
                    self.faults.push(Fault::Contention { net: net.name.clone(), t_ps: t, drivers });
                }
                match enabled.len() {
                    0 => {
                        let l = match pull {
                            Pull::Up => true,
                            Pull::Down => false,
                            Pull::Keep => net.level,
                        };
                        (l, 'z')
                    }
                    1 => {
                        let l = net.drv[enabled[0]].0;
                        (l, if l { '1' } else { '0' })
                    }
                    _ => {
                        let first = net.drv[enabled[0]].0;
                        if enabled.iter().all(|&d| net.drv[d].0 == first) {
                            (first, if first { '1' } else { '0' })
                        } else {
                            (net.level, 'x')
                        }
                    }
                }
            }
        };
        for &d in changed {
            if net.drv[d].1 != net.enabled.contains(&d) {
                net.drive.push((t, d, net.drv[d].1));
            }
        }
        net.enabled = enabled;
        if state != net.vcd_state {
            net.vcd_state = state;
            net.vcd.push((t, state));
        }
        if level == net.level {
            return;
        }
        net.level = level;
        net.edges.push((t, level));
        let by = changed.iter().find(|&&d| net.drv[d] == (level, true)).or(changed.first()).copied().unwrap_or(0);
        net.edge_by.push(net.drivers[by].0);
        let arrive = t + net.delay_ps;
        for r in 0..self.nets[n].readers.len() {
            let (c, rpin) = self.nets[n].readers[r];
            let at = self.chips[c].landing(arrive, rpin);
            if at < self.chips[c].cycles() {
                self.faults.push(Fault::LateEdge {
                    net: self.nets[n].name.clone(),
                    chip: self.chips[c].name.clone(),
                    at_cycle: at,
                    chip_cycle: self.chips[c].cycles(),
                });
            }
            self.chips[c].queue.push_back((at, rpin, level));
            let by = *self.nets[n].edge_by.last().unwrap_or(&c);
            self.chips[c].in_edges.push((at, rpin, level, by));
        }
    }

    /// The net that part `part`'s GPIO `gpio` drives or reads, if any.
    pub fn net_at(&self, part: usize, gpio: u8) -> Option<usize> {
        self.nets.iter().position(|n| n.drivers.iter().chain(&n.readers).any(|&e| e == (part, gpio)))
    }

    /// Board time with net `n` high, from its first edge's start of time to `end_ps`.
    pub fn high_ps(&self, n: usize, end_ps: u64) -> u64 {
        let net = &self.nets[n];
        let mut level = matches!(net.kind, NetKind::TriState(Pull::Up) | NetKind::OpenDrain);
        let mut since = 0;
        let mut total = 0;
        for &(t, l) in &net.edges {
            if level {
                total += t.min(end_ps) - since.min(end_ps);
            }
            level = l;
            since = t;
        }
        if level {
            total += end_ps.saturating_sub(since);
        }
        total
    }

    /// Writes every net as a VCD wire, in board time with a 1 ps timescale.
    pub fn write_vcd(&self, w: &mut dyn Write) -> std::io::Result<()> {
        writeln!(w, "$timescale 1ps $end\n$scope module board $end")?;
        for (k, n) in self.nets.iter().enumerate() {
            writeln!(w, "$var wire 1 {} {} $end", vcd_id(k), n.name)?;
        }
        writeln!(w, "$upscope $end\n$enddefinitions $end\n#0")?;
        for (k, n) in self.nets.iter().enumerate() {
            let init = match n.kind {
                NetKind::TriState(_) => 'z',
                NetKind::OpenDrain => '1',
                NetKind::PushPull => '0',
            };
            writeln!(w, "{init}{}", vcd_id(k))?;
        }
        let mut all: Vec<(u64, usize, char)> =
            self.nets.iter().enumerate().flat_map(|(k, n)| n.vcd.iter().map(move |&(t, c)| (t, k, c))).collect();
        all.sort();
        let mut last = 0;
        for (t, k, c) in all {
            if t != last {
                writeln!(w, "#{t}")?;
                last = t;
            }
            writeln!(w, "{c}{}", vcd_id(k))?;
        }
        Ok(())
    }
}

impl Board {
    /// The board as JSON for a viewer, version 2. Each part has its clock, the pins it has on nets,
    /// its GPIO setup log and its off-net pin log as flat groups, and for its input edges only
    /// their count and `in_edges_hash`. Each net has its kind, drivers, readers, its edges once as
    /// flat board time, level, maker groups, and its driver enable log. A part's input edges are
    /// the edges of every net it reads, each on the part's first cycle at or after the edge time
    /// plus the net delay, so a viewer rebuilds them and checks them against the count and hash;
    /// the file grows with edges, not with readers times edges. Then the faults. `part_extra[i]`, when present and not empty, is more members for part `i`, such as
    /// `"footprint": "pico2"`; `top_extra` is more members for the top object. Both are JSON
    /// member lists without braces.
    pub fn board_json(&self, end_ps: u64, part_extra: &[String], top_extra: &str) -> String {
        use std::fmt::Write as _;
        let q = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
        let mut j = format!("{{\n  \"version\": 2,\n  \"time_unit\": \"ps\",\n  \"end_ps\": {end_ps},\n  \"parts\": [");
        for (i, c) in self.chips.iter().enumerate() {
            let kind = match c.kind {
                PartKind::Rp2350(_) => "rp2350",
                PartKind::Dev(_) => "device",
            };
            // pin -> net and direction, in pin order
            let mut pins: Vec<(u8, usize, bool, bool)> = Vec::new();
            for (n, net) in self.nets.iter().enumerate() {
                for (p, out) in net.drivers.iter().map(|d| (d, true)).chain(net.readers.iter().map(|r| (r, false))) {
                    if p.0 != i {
                        continue;
                    }
                    match pins.iter_mut().find(|e| e.0 == p.1 && e.1 == n) {
                        Some(e) => if out { e.2 = true } else { e.3 = true },
                        None => pins.push((p.1, n, out, !out)),
                    }
                }
            }
            pins.sort();
            let pl: Vec<String> = pins.iter().map(|&(p, n, o, r)| {
                let dir = match (o, r) { (true, true) => "io", (true, false) => "out", _ => "in" };
                format!("{{\"gpio\": {p}, \"net\": \"{}\", \"dir\": \"{dir}\"}}", q(&self.nets[n].name))
            }).collect();
            let setup: Vec<String> = c.setup.iter().map(|&(cy, g, f, pad)| format!("{cy},{g},{f},{pad}")).collect();
            let off: Vec<String> = c.off_net.iter().map(|&(cy, g, o, e)| format!("{cy},{g},{},{}", o as u8, e as u8)).collect();
            let extra = part_extra.get(i).filter(|e| !e.trim().is_empty()).map_or(String::new(), |e| format!(", {e}"));
            let _ = write!(j, "{}\n    {{\"name\": \"{}\", \"kind\": \"{kind}\", \"hz\": {}, \"ppm\": {}, \"phase_ps\": {}, \"cycles\": {}, \"quanta\": {}, \"pins\": [{}]{extra}, \
                               \"in_count\": {}, \"in_hash\": {}, \"setup\": [{}], \"off_net\": [{}]}}",
                           if i == 0 { "" } else { "," }, q(&c.name), c.hz, c.ppm, c.phase_ps, c.cycles(), c.quanta, pl.join(", "),
                           c.in_edges.len(), in_edges_hash(&c.in_edges), setup.join(","), off.join(","));
        }
        j.push_str("\n  ],\n  \"nets\": [");
        for (n, net) in self.nets.iter().enumerate() {
            let (kind, pull) = match net.kind {
                NetKind::PushPull => ("pushpull", "none"),
                NetKind::OpenDrain => ("opendrain", "up"),
                NetKind::TriState(Pull::Up) => ("tristate", "up"),
                NetKind::TriState(Pull::Down) => ("tristate", "down"),
                NetKind::TriState(Pull::Keep) => ("tristate", "keep"),
            };
            let ends = |v: &[(usize, u8)]| v.iter().map(|&(c, p)| format!("[\"{}\", {p}]", q(&self.chips[c].name))).collect::<Vec<_>>().join(", ");
            let drive: Vec<String> = net.drive.iter().map(|&(t, d, on)| format!("{t},{d},{}", on as u8)).collect();
            let edges: Vec<String> = net.edges.iter().zip(&net.edge_by).map(|(&(t, l), by)| format!("{t},{},{by}", l as u8)).collect();
            let _ = write!(j, "{}\n    {{\"name\": \"{}\", \"kind\": \"{kind}\", \"pull\": \"{pull}\", \"delay_ps\": {}, \"drivers\": [{}], \"readers\": [{}], \
                               \"handovers\": {}, \"contentions\": {}, \"edges\": [{}], \"drive\": [{}]}}",
                           if n == 0 { "" } else { "," }, q(&net.name), net.delay_ps, ends(&net.drivers), ends(&net.readers),
                           net.stats.handovers, net.stats.contentions, edges.join(","), drive.join(","));
        }
        j.push_str("\n  ],\n  \"faults\": [");
        for (k, f) in self.faults.iter().enumerate() {
            let (kind, net, t, parts) = match f {
                Fault::LateEdge { net, chip, at_cycle, .. } => {
                    let t = self.chips.iter().find(|c| &c.name == chip).map_or(0, |c| c.ps(*at_cycle));
                    ("late_edge", net, t, vec![chip.clone()])
                }
                Fault::Contention { net, t_ps, drivers } => ("contention", net, *t_ps, drivers.clone()),
                Fault::DrivenHigh { net, t_ps, driver } => ("driven_high", net, *t_ps, vec![driver.clone()]),
            };
            let pl: Vec<String> = parts.iter().map(|p| format!("\"{}\"", q(p))).collect();
            let _ = write!(j, "{}\n    {{\"kind\": \"{kind}\", \"net\": \"{}\", \"t_ps\": {t}, \"parts\": [{}]}}",
                           if k == 0 { "" } else { "," }, q(net), pl.join(", "));
        }
        j.push_str("\n  ]");
        if !top_extra.trim().is_empty() {
            let _ = write!(j, ",\n  {}", top_extra.trim());
        }
        j.push_str("\n}\n");
        j
    }
}

/// The check a viewer recomputes for a part's input edges: per edge the 32-bit FNV-1a of its text
/// `cycle,pin,level,maker`, summed with wrapping, so the order of the edges does not matter.
/// The splitmix64 finaliser.
fn splitmix64(z: u64) -> u64 {
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn in_edges_hash(edges: &[(u64, u8, bool, usize)]) -> u32 {
    edges.iter().fold(0u32, |sum, &(cy, p, l, by)| {
        let h = format!("{cy},{p},{},{by}", l as u8).bytes().fold(0x811c_9dc5u32, |h, b| (h ^ b as u32).wrapping_mul(0x0100_0193));
        sum.wrapping_add(h)
    })
}

fn vcd_id(k: usize) -> String {
    let mut k = k;
    let mut s = String::new();
    loop {
        s.push((b'!' + (k % 94) as u8) as char);
        k /= 94;
        if k == 0 {
            return s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FW: &[u8] = include_bytes!("../fw/pingpong.bin");

    fn pingpong(hz_b: u64, delay_ps: u64, end_ps: u64, max_q: u64) -> Board {
        let mut b = Board::new();
        let a = b.add_rp2350_sram("A", 150_000_000, FW, 1);
        let c = b.add_rp2350_sram("B", hz_b, FW, 0);
        b.add_net("PING", delay_ps, (a, 1), &[(c, 0)]);
        b.add_net("PONG", delay_ps, (c, 1), &[(a, 0)]);
        b.run(end_ps, max_q);
        b
    }

    /// A netlist reads back from its own text, and its nets join the named parts' pins.
    #[test]
    fn netlist_text_and_nets() {
        let text = "picoem-board-netlist 1\nsource t.kicad_sch\npart A rp2350 150000000 U1\npart B rp2350 133000000 U2\n\
                    net PING pushpull none 100000 drivers A.1 readers B.0\nnet BUS tristate keep 100000 drivers A.3,B.3 readers A.3,B.3\n\
                    net M pushpull none 100000 drivers B.12 readers -\n";
        let nl = netlist::Netlist::parse(text).expect("parse");
        assert_eq!(netlist::Netlist::parse(&nl.text()).expect("reparse"), nl);
        assert_eq!(nl.parts_of("rp2350").count(), 2);
        let mut b = Board::new();
        b.add_rp2350_sram("A", 150_000_000, FW, 1);
        b.add_rp2350_sram("B", 133_000_000, FW, 0);
        nl.add_nets(&mut b).expect("nets");
        assert_eq!(b.nets[1].kind, NetKind::TriState(Pull::Keep));
        assert_eq!(b.nets[1].drivers, vec![(0, 3), (1, 3)]);
        assert_eq!(b.net_at(1, 0), Some(0));
        assert_eq!(b.net_at(1, 12), Some(2));
        assert_eq!(b.net_at(0, 9), None);
        for bad in ["part A rp2350 x U1", "net P pushpull none 10 drivers A.1,B.1 readers -", "net P pushpull none 10 drivers - readers B.0", "wire A B"] {
            assert!(netlist::Netlist::parse(&format!("picoem-board-netlist 1\n{bad}\n")).is_err(), "{bad}");
        }
        let mut c = Board::new();
        c.add_rp2350_sram("A", 150_000_000, FW, 1);
        assert!(nl.add_nets(&mut c).is_err(), "a part missing from the board");
    }

    /// The edges do not depend on the quantum: lockstep at any cap equals cycle by cycle.
    #[test]
    fn lockstep_edges_equal_cycle_by_cycle() {
        for (hz_b, delay) in [(150_000_000, 100_000), (133_000_000, 37_000), (150_000_000, 2_000_000)] {
            let r = pingpong(hz_b, delay, 40_000_000, 1);
            assert!(r.nets[0].edges.len() >= 8, "ping-pong ran");
            for q in [7, 64, 4096] {
                let l = pingpong(hz_b, delay, 40_000_000, q);
                assert!(l.faults.is_empty(), "{:?}", l.faults);
                for k in 0..2 {
                    assert_eq!(l.nets[k].edges, r.nets[k].edges, "net {k}, hz_b {hz_b}, delay {delay}, q {q}");
                }
            }
        }
    }

    /// An edge reaches the reader exactly one net delay after the driver made it, at the
    /// reader's next cycle.
    #[test]
    fn answer_follows_arrival() {
        let b = pingpong(150_000_000, 100_000, 10_000_000, 4096);
        let ping = b.nets[0].edges[0].0;
        let pong = b.nets[1].edges[0].0;
        assert!(pong > ping + 100_000, "B answers after the ping arrives");
    }

    /// A device that sets its pins to a script: cycle, out, oe.
    struct Script {
        cyc: u64,
        steps: Vec<(u64, u32, u32)>,
        out: Vec<(u64, u32, u32)>,
    }

    impl Device for Script {
        fn step(&mut self, n: u64, _inputs: u32) {
            let end = self.cyc + n;
            while let Some(&(c, o, e)) = self.steps.first() {
                if c > end {
                    break;
                }
                self.out.push((c.max(self.cyc + 1), o, e));
                self.steps.remove(0);
            }
            self.cyc = end;
        }
        fn take_outputs(&mut self) -> Vec<(u64, u32, u32)> {
            std::mem::take(&mut self.out)
        }
        fn cycles(&self) -> u64 {
            self.cyc
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn two_drivers(a: Vec<(u64, u32, u32)>, b: Vec<(u64, u32, u32)>, q: u64) -> Board {
        let mut bd = Board::new();
        let x = bd.add_device("X", 100_000_000, Box::new(Script { cyc: 0, steps: a, out: vec![] }));
        let y = bd.add_device("Y", 100_000_000, Box::new(Script { cyc: 0, steps: b, out: vec![] }));
        bd.add_bus("BUS", NetKind::TriState(Pull::Up), 10_000, &[(x, 0), (y, 0)], &[(x, 0), (y, 0)]);
        bd.add_bus("OD", NetKind::OpenDrain, 10_000, &[(x, 1), (y, 1)], &[(x, 1), (y, 1)]);
        bd.run(10_000_000, q);
        bd
    }

    /// Overlapping drivers are a contention fault at the instant the second one enables; a
    /// clean handover is not, and its gap is measured.
    #[test]
    fn tristate_contention_and_handover() {
        let clean = two_drivers(vec![(10, 0, 1), (20, 0, 0)], vec![(25, 1, 1), (40, 0, 0)], 64);
        assert!(clean.faults.is_empty(), "{:?}", clean.faults);
        assert_eq!(clean.nets[0].stats.handovers, 1);
        assert_eq!(clean.nets[0].stats.min_gap_ps, Some(50_000));
        assert_eq!(clean.nets[0].edges, vec![(100_000, false), (200_000, true)]);
        let clash = two_drivers(vec![(10, 0, 1), (30, 0, 0)], vec![(25, 1, 1), (40, 0, 0)], 64);
        assert_eq!(clash.faults.len(), 1);
        assert!(matches!(&clash.faults[0], Fault::Contention { t_ps: 250_000, .. }), "{:?}", clash.faults);
        let q1 = two_drivers(vec![(10, 0, 1), (30, 0, 0)], vec![(25, 1, 1), (40, 0, 0)], 1);
        assert_eq!(q1.faults, clash.faults);
        assert_eq!(q1.nets[0].vcd, clash.nets[0].vcd);
    }

    /// Each reader logs an input edge at the first of its own clock edges at or after the edge's
    /// board time plus the net delay; the net logs every driver enable; board.json carries both.
    #[test]
    fn input_edges_land_on_reader_clock() {
        let clean = two_drivers(vec![(10, 0, 1), (20, 0, 0)], vec![(25, 1, 1), (40, 0, 0)], 64);
        assert_eq!(clean.nets[0].drive, vec![(100_000, 0, true), (200_000, 0, false), (250_000, 1, true), (400_000, 1, false)]);
        for c in &clean.chips {
            // X pulls BUS low and lets it go back to the pull-up
            assert_eq!(c.in_edges, vec![(11, 0, false, 0), (21, 0, true, 0)], "{}", c.name);
        }
        for (hz_b, q) in [(150_000_000, 64), (133_000_000, 64), (133_000_000, 1)] {
            let b = pingpong(hz_b, 20_000, 400_000_000, q);
            let ping = &b.nets[0];
            let rx = &b.chips[1];
            assert!(ping.edges.len() >= 4, "ping-pong ran");
            let want: Vec<(u64, u8, bool, usize)> = ping.edges.iter().map(|&(t, l)| (rx.cycle_at(t + 20_000), 0, l, 0)).collect();
            assert_eq!(rx.in_edges, want, "hz_b {hz_b}, q {q}");
        }
        let j = clean.board_json(10_000_000, &["\"footprint\": \"x\"".into()], "\"fixture\": \"t\"");
        assert!(j.contains("\"name\": \"X\", \"kind\": \"device\", \"hz\": 100000000"), "{j}");
        let hash = in_edges_hash(&clean.chips[0].in_edges);
        assert_eq!(hash, in_edges_hash(&[(21, 0, true, 0), (11, 0, false, 0)]), "the hash ignores order");
        assert!(j.contains(&format!("\"pins\": [{{\"gpio\": 0, \"net\": \"BUS\", \"dir\": \"io\"}}, {{\"gpio\": 1, \"net\": \"OD\", \"dir\": \"io\"}}], \"footprint\": \"x\", \"in_count\": 2, \"in_hash\": {hash}")), "{j}");
        assert!(j.contains("\"edges\": [100000,0,0,200000,1,0]"), "{j}");
        assert!(j.contains("\"drive\": [100000,0,1,200000,0,0,250000,1,1,400000,1,0]"), "{j}");
        assert!(j.contains("\"fixture\": \"t\""), "{j}");
    }

    /// A GPIO's FUNCSEL and pad writes are logged at the quantum end they are seen at, and a pin
    /// on no net is logged with its own output changes.
    #[test]
    fn setup_and_off_net_pins_are_logged() {
        let mut bd = Board::new();
        let u = bd.add_rp2350_sram("U", 150_000_000, &[0xfe, 0xe7], 0);
        let x = bd.add_device("X", 100_000_000, Box::new(Script { cyc: 0, steps: vec![(10, 1 << 5 | 1, 1 << 5 | 1), (30, 1, 1 << 5 | 1)], out: vec![] }));
        bd.add_net("N", 20_000, (x, 0), &[(u, 0)]);
        let e = bd.chips[u].emu().expect("rp2350");
        e.mmio_write32(0x4002_0000 + 0x3000, (1 << 6) | (1 << 9)); // RESETS clear: IO_BANK0, PADS_BANK0
        e.mmio_write32(0x4002_8000 + 4 + 8 * 25, 5); // GPIO25 FUNCSEL SIO
        bd.run(1_000_000, 64);
        let seen = bd.chips[u].cycles();
        let e = bd.chips[u].emu().expect("rp2350");
        e.mmio_write32(0x4003_8000 + 4 + 4 * 25, 0x48); // GPIO25 pad: pull up, input enable
        bd.run(2_000_000, 64);
        let u_setup: Vec<_> = bd.chips[u].setup.iter().filter(|s| s.1 == 25).copied().collect();
        assert_eq!(u_setup.len(), 2, "{u_setup:?}");
        assert_eq!((u_setup[0].2, u_setup[0].3), (5, 0));
        assert_eq!((u_setup[1].2, u_setup[1].3), (5, 0x48));
        assert!(u_setup[1].0 >= seen, "the pad write is logged after it was made");
        // X drives pin 0 onto N and pin 5 nowhere: only pin 5 is off the net
        assert_eq!(bd.chips[x].off_net, vec![(10, 5, true, true), (30, 5, false, true)]);
        let j = bd.board_json(2_000_000, &[], "");
        assert!(j.contains("\"off_net\": [10,5,1,1,30,5,0,1]"), "{j}");
    }

    /// A wait is blamed on the last wake edge that reached its part inside it, with the driver
    /// and the block the driver was in; a wait no wake edge reached is internal.
    #[test]
    fn flow_names_the_edge_that_ended_a_wait() {
        let mut bd = Board::new();
        let x = bd.add_device("X", 100_000_000, Box::new(Script { cyc: 0, steps: vec![(10, 4, 12), (30, 12, 12), (40, 8, 12)], out: vec![] }));
        let y = bd.add_device("Y", 100_000_000, Box::new(Script { cyc: 0, steps: vec![(5, 4, 4), (35, 0, 4), (50, 4, 4), (60, 0, 4)], out: vec![] }));
        let mx = bd.add_net("MX", 10_000, (x, 2), &[]);
        let my = bd.add_net("MY", 10_000, (y, 2), &[]);
        let go = bd.add_net("GO", 10_000, (x, 3), &[(y, 3)]);
        bd.run(1_000_000, 64);
        assert_eq!(bd.nets[go].edge_by, vec![x]);
        let src = [
            flow::Source::Marks { part: x, blocks: vec![(mx, flow::Block::work("busy"))], min_gap_ps: 0 },
            flow::Source::Marks { part: y, blocks: vec![(my, flow::Block::wait("wait", &[go]))], min_gap_ps: 0 },
        ];
        let tl = flow::timelines(&mut bd, &src);
        assert_eq!(tl[1].changes, vec![(0, 1), (50_000, 0), (350_000, 1), (500_000, 0), (600_000, 1)]);
        let rows = flow::summary(&bd, &tl, 1_000_000, 8);
        assert_eq!(rows, vec!["Y.wait <- GO by X.busy: 1 times, 0.000 ms", "Y.wait <- internal: 1 times, 0.000 ms"]);
        let j = flow::json(&bd, &tl, 1_000_000);
        assert!(j.contains("\"cause\": {\"net\": \"GO\", \"by\": \"X\", \"by_block\": \"busy\"}"), "{j}");
    }

    /// An open-drain net is low while any driver pulls it low; a driver enabled high is a fault.
    #[test]
    fn open_drain_wired_and() {
        let b = two_drivers(vec![(10, 0, 2), (30, 0, 0)], vec![(20, 0, 2), (40, 0, 0)], 64);
        assert!(b.faults.is_empty(), "{:?}", b.faults);
        assert_eq!(b.nets[1].edges, vec![(100_000, false), (400_000, true)]);
        let bad = two_drivers(vec![(10, 2, 2)], vec![], 64);
        assert!(matches!(&bad.faults[..], [Fault::DrivenHigh { .. }]), "{:?}", bad.faults);
    }

    #[test]
    fn ppm_and_phase_move_a_part_s_clock_edges() {
        let mut b = Board::new();
        let img = [0u8; 4];
        let a = b.add_rp2350_sram("A", 150_000_000, &img, 0);
        let c = b.add_rp2350_sram("B", 150_000_000, &img, 0);
        b.set_clock(c, 100, 3_000);
        let (pa, pc) = (&b.chips[a], &b.chips[c]);
        // 150 MHz: cycle 150 000 000 is one second exactly; at plus 100 ppm it comes 100 us early,
        // after the 3 ns phase.
        assert_eq!(pa.ps(150_000_000), 1_000_000_000_000);
        assert_eq!(pc.ps(150_000_000), 3_000 + 999_900_009_999);
        // The conversions invert: ps rounds an edge's time down, so the first cycle at or after
        // it is that cycle, and the last at or before a picosecond later is too.
        for cyc in [0u64, 1, 7, 1_000_003, 150_000_000] {
            assert_eq!(pc.cycle_at(pc.ps(cyc)), cyc);
            assert_eq!(pc.cycle_before(pc.ps(cyc) + 1), cyc);
        }
        // Before the phase the part has no edge yet.
        assert_eq!(pc.cycle_before(2_999), 0);
        // Seed 0 keeps phase 0; another seed gives each part a phase under one period, the same
        // every time.
        b.seed_phases(0);
        assert!(b.chips.iter().all(|c| c.phase_ps == 0));
        b.seed_phases(7);
        let p7: Vec<u64> = b.chips.iter().map(|c| c.phase_ps).collect();
        assert!(p7.iter().all(|&p| p < 6_667) && p7[0] != p7[1], "{p7:?}");
        b.seed_phases(7);
        assert_eq!(p7, b.chips.iter().map(|c| c.phase_ps).collect::<Vec<_>>());
    }

    /// Parts in one clock group share their ppm, and a seed puts each at its skew plus a whole
    /// number of VCO periods, one of the 10 post-divider phases of a 1.5 GHz VCO at 150 MHz.
    #[test]
    fn clock_group_shares_ppm_and_snaps_phase_to_the_vco_step() {
        let mut b = Board::new();
        let img = [0u8; 4];
        let parts: Vec<usize> = (0..4).map(|k| b.add_rp2350_sram(&format!("W{k}"), 150_000_000, &img, 0)).collect();
        b.clock_group(&[(parts[0], 0), (parts[1], 40), (parts[2], 0), (parts[3], 300)], 30, 1_500_000_000);
        b.seed_phases(0);
        assert_eq!(b.chips.iter().map(|c| c.phase_ps).collect::<Vec<_>>(), vec![0, 40, 0, 300]);
        let mut seen = std::collections::BTreeSet::new();
        for seed in 1..40 {
            b.seed_phases(seed);
            for c in &b.chips {
                assert_eq!(c.ppm, 30);
                let (_, skew) = c.group.expect("grouped");
                let k = ((c.phase_ps - skew) as u128 * 1_500_000_000).div_ceil(PS_PER_S) as u64;
                assert!(k < 10 && c.phase_ps - skew == (k as u128 * PS_PER_S / 1_500_000_000) as u64, "{} {}", c.name, c.phase_ps);
                seen.insert(k);
            }
        }
        assert_eq!(seen.len(), 10, "every post-divider phase turns up: {seen:?}");
    }

    /// An input edge inside the reader's sampling window lands on that clock edge or the next by
    /// a seeded choice, counted in `meta`; outside the window it lands on the first edge after.
    #[test]
    fn sampling_window_takes_an_edge_on_either_side() {
        let run = |window: u64, seed: u64| {
            let mut bd = Board::new();
            let steps: Vec<(u64, u32, u32)> = (1..=64).map(|k| (10 * k, (k as u32) & 1, 1)).collect();
            let x = bd.add_device("X", 100_000_000, Box::new(Script { cyc: 0, steps, out: vec![] }));
            let y = bd.add_device("Y", 100_000_000, Box::new(Script { cyc: 0, steps: vec![], out: vec![] }));
            bd.add_net("D", 10_000, (x, 0), &[(y, 0)]);
            bd.set_sampling(y, window, 0);
            bd.seed_phases(seed);
            // X's edges arrive on 10 ns marks; Y's clock edges fall 100 ps after them.
            bd.set_clock(x, 0, 0);
            bd.set_clock(y, 0, 100);
            bd.run(20_000_000, 64);
            assert!(bd.faults.is_empty(), "{:?}", bd.faults);
            let c = &bd.chips[y];
            let base: Vec<u64> = bd.nets[0].edges.iter().map(|&(t, _)| c.cycle_at(t + 10_000)).collect();
            let moved = c.in_edges.iter().zip(&base).filter(|(e, b)| e.0 == **b + 1).count();
            assert!(c.in_edges.iter().zip(&base).all(|(e, b)| e.0 == *b || e.0 == *b + 1));
            (c.meta, moved, c.in_edges.len())
        };
        let (meta, moved, n) = run(50, 3);
        assert_eq!((meta, moved), (0, 0), "100 ps before the clock edge is outside a 50 ps window");
        assert!(n >= 60);
        let (meta, moved, n) = run(200, 3);
        assert_eq!(meta as usize, n, "every edge falls in a 200 ps window");
        assert!(moved > n / 4 && moved < 3 * n / 4, "the seeded choice takes both sides: {moved} of {n}");
        assert_eq!(run(200, 3), run(200, 3), "the same seed makes the same choices");
        assert_ne!(run(200, 3).1, run(200, 4).1, "another seed makes other choices");
    }
}
