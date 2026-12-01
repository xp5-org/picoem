//! Event clock of the Serial model, bus side: the ticks a quiet span owes
//! PWM and the PIO blocks, and the catch-up a bus access runs before it
//! lands. Design and exactness argument: JIT HLD §16.
//!
//! Inside a quiet span `Emulator::step_serial` runs no peripheral tail at a
//! quantum boundary; it adds the quantum to the pending counts here. Ticks
//! are additive, so one tick of a pending count leaves the state the
//! per-quantum ticks would have left.

use super::{Bus, PIO0_BASE, PIO1_BASE, PWM_BASE, TIMER_BASE, UART0_BASE, UART1_BASE};

/// What the event clock did; diagnostics only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvStats {
    /// Boundaries that ran no peripheral tail.
    pub light: u64,
    /// Boundaries that ran the tail.
    pub full: u64,
    /// Quiet spans started.
    pub spans: u64,
    /// Spans ended by their bound.
    pub ended_until: u64,
    /// Spans ended by a bus access.
    pub ended_access: u64,
    /// Spans ended by the return of a run call.
    pub ended_return: u64,
    /// Catch-ups of a peripheral run for a bus access.
    pub catchups: u64,
    /// Full boundaries after which no span started, by the first reason
    /// found, indexed by the `REFUSE_*` constants.
    pub refused: [u64; 8],
}

/// An interrupt line is high.
pub const REFUSE_IRQ: usize = 0;
/// A pin trace, an MMIO trace or a PSRAM is attached.
pub const REFUSE_TRACE: usize = 1;
/// SysTick is enabled on a core.
pub const REFUSE_SYSTICK: usize = 2;
/// A UART or SPI is shifting out, or the ADC converts.
pub const REFUSE_PERIPHERAL: usize = 3;
/// A DMA channel is busy.
pub const REFUSE_DMA: usize = 4;
/// A PIO block promises nothing.
pub const REFUSE_PIO: usize = 5;
/// A pin a running state machine drives is sampled, or its edge latches
/// are not both set.
pub const REFUSE_PINS: usize = 6;
/// The next event is less than a quantum away.
pub const REFUSE_NEAR: usize = 7;

#[derive(Default)]
pub(crate) struct EvClock {
    /// A span is open or a tick is owed: accesses outside memory go
    /// through [`Bus::ev_access`].
    pub live: bool,
    /// A span is open: boundaries before `until` run no tail.
    pub quiet: bool,
    /// Master cycle of the first event the open span knows of.
    pub until: u64,
    /// System clocks each PIO block has not been stepped yet.
    pub pio_pending: [u64; 2],
    /// System clocks PWM has not been ticked yet.
    pub pwm_pending: u64,
    /// A boundary skipped the GPIO merge since the last one ran.
    pub gpio_due: bool,
    /// Per PIO block, the program walks and decoded instructions the span
    /// bound and the catch-up reuse.
    pub pio_cache: [picoem_common::QuietCache; 2],
    pub stats: EvStats,
}

impl Bus {
    /// Called by every bus read and write before it lands.
    #[inline(always)]
    pub(super) fn ev_touch(&mut self, addr: u32, write: bool) {
        if self.ev.live && addr >= 0x1400_0000 && addr >> 28 != 0x2 {
            self.ev_access(addr, write);
        }
    }

    /// An access outside ROM, flash and SRAM while a span is open or a
    /// tick is owed: the peripheral it reads or changes is first brought
    /// to the last boundary, and an access that can change what the span's
    /// bound was computed from ends the span. HLD §16.6 has the table.
    #[inline(never)]
    fn ev_access(&mut self, addr: u32, write: bool) {
        let canonical = addr & !0x3000;
        let (base, offset) = (canonical & 0xFFFF_F000, canonical & 0xFFF);
        let ends = match addr >> 28 {
            0x4 | 0x5 => match base {
                // No alarm matches before the bound, and the raw counters
                // come from `master_cycle`, which moves at every boundary.
                TIMER_BASE => write,
                PWM_BASE => {
                    self.ev_sync_pwm();
                    write
                }
                PIO0_BASE | PIO1_BASE => {
                    self.ev_sync_pio((base == PIO1_BASE) as usize);
                    // A read of RXF pops the FIFO.
                    write || matches!(offset, 0x020..=0x02F)
                }
                // An idle UART is not ticked, and UARTFR reads change nothing.
                UART0_BASE | UART1_BASE => write || offset & !3 != 0x018,
                _ => {
                    self.ev_sync_all();
                    true
                }
            },
            0xD => match addr & 0xFFF {
                // GPIO_IN and GPIO_HI_IN show every pin.
                0x004..=0x00B => {
                    self.ev_sync_gpio();
                    true
                }
                // Output and enable registers: the next merge picks them up.
                0x010..=0x03F => write,
                // CPUID, FIFO, spinlocks, divider and interpolators are not ticked.
                _ => false,
            },
            0xE => write,
            // XIP SRAM is memory.
            0x1 if addr >> 24 == 0x15 => false,
            _ => {
                self.ev_sync_all();
                true
            }
        };
        if ends && self.ev.quiet {
            self.ev.quiet = false;
            self.ev.stats.ended_access += 1;
        }
        let ev = &mut self.ev;
        ev.live = ev.quiet || ev.gpio_due || ev.pwm_pending != 0 || ev.pio_pending != [0, 0];
    }

    /// Ticks PWM by the clocks it is owed.
    pub(crate) fn ev_sync_pwm(&mut self) {
        let n = std::mem::take(&mut self.ev.pwm_pending);
        if n != 0 {
            // No enabled interrupt wrap lies inside a span, so the line
            // stays low.
            let mut irqs = 0;
            self.pwm.tick(n as u32, &self.clock_tree, &mut irqs);
            debug_assert_eq!(irqs, 0, "PWM raised its line inside a quiet span");
            self.ev.stats.catchups += 1;
        }
    }

    /// Steps PIO block `b` by the clocks it is owed, against the pin
    /// sample of the last merge: every pin the block can read holds that
    /// level through the span.
    pub(crate) fn ev_sync_pio(&mut self, b: usize) {
        let n = std::mem::take(&mut self.ev.pio_pending[b]);
        if n != 0 {
            let gpio_in = self.gpio_in;
            self.pio[b].step_quiet(n as u32, gpio_in, &mut self.ev.pio_cache[b]);
            self.ev.stats.catchups += 1;
        }
    }

    /// Brings both PIO blocks and the merged pin word to the last boundary.
    pub(crate) fn ev_sync_gpio(&mut self) {
        self.ev_sync_pio(0);
        self.ev_sync_pio(1);
        if std::mem::take(&mut self.ev.gpio_due) {
            self.merge_gpio();
        }
    }

    /// Brings everything a span defers to the last boundary.
    pub(crate) fn ev_sync_all(&mut self) {
        self.ev_sync_pwm();
        self.ev_sync_gpio();
    }

    /// Whether the side state of `core`'s park holds its park-time values:
    /// the part of [`Self::park_inputs_held`] that a core can change with
    /// no park check seeing it. Inside a quiet span the rest, FIFO status,
    /// UART flags and pins, cannot have moved. The SRAM words are read
    /// again after a write no park check saw.
    pub(crate) fn park_side_held(&mut self, core: usize) -> bool {
        let p = &self.park[core];
        if p.ext_seen != self.ext_sram_writes {
            return self.park_inputs_held(core);
        }
        p.vals.ends_with(&self.idle_watch_side(core, p.pio))
    }
}
