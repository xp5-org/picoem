//! XIP cache and QMI transfer timing.
//!
//! Every access to the XIP windows at 0x10xx_xxxx to 0x1Fxx_xxxx costs what the RP2350 makes
//! it cost: a cache hit one cycle, a miss the QMI transfer that fills the line. The data still
//! comes from `Memory` and the PSRAM model; this module only counts cycles and keeps the cache
//! tags, so it never changes what a read returns.
//!
//! Address decode inside region 0x1, per the RP2350 XIP block:
//! - `addr[27:26]` 0 cached, 1 uncached, 2 cache maintenance, 3 uncached and untranslated;
//! - `addr[24]` is the QMI window: M0 is chip select 0, flash; M1 is chip select 1, PSRAM.
//!
//! The cache is 16 KB, two ways of 1024 sets of 8-byte lines: set `addr[12:3]`, tag
//! `addr[24:13]`. A miss fills one line with one QMI read of 8 bytes. An uncached access, or a
//! cached one with the cache disabled, is one QMI transfer of the access size. Maintenance
//! writes take the op from `addr[2:0]`: 0 invalidate by set and way, 1 clean by set and way,
//! 2 invalidate by address, 3 clean by address, 7 pin at address; set and way use way
//! `addr[13]`, set `addr[12:3]`.
//!
//! A QMI transfer is clocked from the window's Mx_TIMING and Mx_RFMT or Mx_WFMT registers:
//!
//! ```text
//! fresh    = SCK(prefix + address + suffix + dummy + data) * CLKDIV + TAIL
//! chained  = SCK(data) * CLKDIV + TAIL
//! reselect = ceil(CLKDIV / 2) + MIN_DESELECT + 1 + SELECT_HOLD, before a fresh transfer
//! TAIL     = 2 + (RXDELAY - 1) / 2 for reads with RXDELAY of 3 or more, else 2
//! ```
//!
//! SCK counts a phase's bits over its width, one, two or four lanes; with DTR the address,
//! suffix and data phases move two bits per lane each SCK at twice the SCK period, so they cost
//! the same system cycles, while prefix and dummy cost twice. A transfer chains onto the last
//! one when it is the same window and direction, starts at the next address, and arrives while
//! the chip select is still held: COOLDOWN times 64 cycles after the last transfer ended, not
//! across a PAGEBREAK boundary and not past MAX_SELECT. Otherwise the held chip select is
//! released first, the reselect cost.
//!
//! The constants are from a Pico 2 at 150 MHz with the SDK's flash setup, CLKDIV 3, RXDELAY 2,
//! MIN_DESELECT 7, an EBh serial prefix and quad address, mode and dummy: a fresh miss 110
//! cycles, 36 SCK; a chained miss 50 cycles, 16 SCK; a reselect 10 cycles. Each is the core's
//! whole stall for the access, so the extra wait states are the cost less the one-cycle hit.
//!
//! Both cores share the cache and the QMI. The QMI is busy until its last transfer ends, so a
//! miss that finds it busy waits. Under the serial scheduler core 0 runs its whole quantum
//! before core 1, so the wait and the chaining between the cores' accesses are exact only at a
//! quantum of one cycle.

pub const SETS: usize = 1024;
pub const LINE: u32 = 8;

const VALID: u32 = 1 << 31;
const PINNED: u32 = 1 << 30;
const DIRTY: u32 = 1 << 29;
const TAG_MASK: u32 = 0x0FFF;

/// XIP_CTRL reset: EN_SECURE, EN_NONSECURE and bit 7.
pub const XIP_CTRL_RESET: u32 = 0x83;
const CTRL_EN_SECURE: u32 = 1 << 0;
const CTRL_POWER_DOWN: u32 = 1 << 3;
const CTRL_SPLIT_WAYS: u32 = 1 << 9;
const CTRL_WRITABLE_M0: u32 = 1 << 10;
const CTRL_WRITABLE_M1: u32 = 1 << 11;

/// Word indices into the QMI register file of the bus, `Bus::qmi_regs`.
const M_TIMING: [usize; 2] = [0x0C / 4, 0x20 / 4];
const M_RFMT: [usize; 2] = [0x10 / 4, 0x24 / 4];
const M_WFMT: [usize; 2] = [0x18 / 4, 0x2C / 4];

/// QMI register reset values, offsets 0x00 to 0x6C as words.
pub fn qmi_reset_regs() -> [u32; 28] {
    let mut r = [0u32; 28];
    for w in 0..2 {
        r[M_TIMING[w]] = 0x4000_0004;
        r[M_RFMT[w]] = 0x0000_1000;
        r[M_RFMT[w] + 1] = 0x0000_a003;
        r[M_WFMT[w]] = 0x0000_1000;
        r[M_WFMT[w] + 1] = 0x0000_a002;
    }
    r
}

/// QMI setups a harness can load when it boots without the bootrom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QmiPreset {
    /// Register reset: 03h serial reads at CLKDIV 4.
    Reset,
    /// The SDK's flash setup on a Pico 2: EBh with a serial prefix, quad address, mode A0h and
    /// four quad dummy cycles, CLKDIV 3, RXDELAY 2, COOLDOWN 1, MIN_DESELECT 7.
    Pico2Sdk,
    /// boot2_w25q080 after its first transfer: continuous read with no prefix, mode A0h,
    /// four quad dummy cycles, at the given CLKDIV and RXDELAY.
    Boot2Continuous { clkdiv: u8, rxdelay: u8 },
}

impl QmiPreset {
    /// The M0 window registers, TIMING, RFMT and RCMD.
    pub fn m0(self) -> (u32, u32, u32) {
        // PREFIX_WIDTH S, ADDR_WIDTH Q, SUFFIX_WIDTH Q, DUMMY_WIDTH Q, DATA_WIDTH Q,
        // SUFFIX_LEN 8, DUMMY_LEN 16 bits.
        let quad = (2 << 2) | (2 << 4) | (2 << 6) | (2 << 8) | (2 << 14) | (4 << 16);
        match self {
            QmiPreset::Reset => (0x4000_0004, 0x0000_1000, 0x0000_a003),
            QmiPreset::Pico2Sdk => (1 << 30 | 7 << 12 | 2 << 8 | 3, quad | 1 << 12, 0xA0EB),
            QmiPreset::Boot2Continuous { clkdiv, rxdelay } => {
                (1 << 30 | ((rxdelay as u32 & 7) << 8) | clkdiv as u32, quad, 0xA0EB)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XipStats {
    pub hits: u64,
    pub misses: u64,
    pub fresh: u64,
    pub chained: u64,
    pub reselects: u64,
    /// Cycles spent waiting for the QMI to finish an earlier transfer.
    pub qmi_wait: u64,
    /// Cycles of stall charged to the cores for XIP accesses, beyond one cycle each.
    pub stall: u64,
}

#[derive(Debug, Clone, Copy)]
struct Burst {
    window: usize,
    write: bool,
    next: u32,
    /// Cycle the transfer's last SCK ended.
    end: u64,
    /// Cycle the chip select was asserted.
    select: u64,
}

#[derive(Clone)]
pub struct XipTiming {
    /// Off charges every XIP access one cycle, as before the model existed.
    pub enabled: bool,
    pub ctrl: u32,
    pub ctr_hit: u32,
    pub ctr_acc: u32,
    tags: Box<[[u32; SETS]; 2]>,
    /// Way most recently used, per set.
    mru: Box<[u8; SETS]>,
    burst: Option<Burst>,
    qmi_free: u64,
    pub stats: XipStats,
    /// The line, `addr >> 3`, of the last cached access, which is resident
    /// and most recently used in its set while `ctrl` equals `hit_ctrl`
    /// and no maintenance has run: a read of it again is a plain hit.
    hit_line: u32,
    hit_ctrl: u32,
    /// Moves on every change of the tags, the MRU bits or CTRL. While it stands still, an
    /// access that hit before hits again and changes nothing but the counters, which is what
    /// lets the block engine replay a run of fetch hits; see [`Self::replay_hits`].
    pub generation: u64,
}

impl Default for XipTiming {
    fn default() -> Self {
        Self::new()
    }
}

fn div_of(timing: u32) -> u64 {
    match timing & 0xFF {
        0 => 256,
        d => d as u64,
    }
}

/// Lanes for a 2-bit width field: single, dual, quad.
fn lanes(w: u32) -> u64 {
    match w & 3 {
        0 => 1,
        1 => 2,
        _ => 4,
    }
}

/// System cycles of the data phase alone, `bytes` of data.
fn data_cycles(fmt: u32, div: u64, bytes: u32) -> u64 {
    (bytes as u64 * 8).div_ceil(lanes(fmt >> 8)) * div
}

/// System cycles of prefix, address, suffix and dummy.
fn header_cycles(fmt: u32, div: u64) -> u64 {
    let dtr = fmt & (1 << 28) != 0;
    let single = if dtr { 2 } else { 1 };
    let prefix = if fmt & (1 << 12) != 0 { 8u64.div_ceil(lanes(fmt)) * single } else { 0 };
    let addr = 24u64.div_ceil(lanes(fmt >> 2));
    let suffix = (((fmt >> 14) & 3) as u64 * 4).div_ceil(lanes(fmt >> 4));
    let dummy = (((fmt >> 16) & 7) as u64 * 4).div_ceil(lanes(fmt >> 6)) * single;
    (prefix + addr + suffix + dummy) * div
}

fn tail(timing: u32, write: bool) -> u64 {
    let rxdelay = ((timing >> 8) & 7) as u64;
    if write || rxdelay < 3 { 2 } else { 2 + (rxdelay - 1) / 2 }
}

/// A starting generation no other `XipTiming` has used, so a block recorded against one
/// instance never replays against another.
fn fresh_gen() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed) << 32
}

impl XipTiming {
    pub fn new() -> Self {
        Self {
            enabled: true,
            ctrl: XIP_CTRL_RESET,
            ctr_hit: 0,
            ctr_acc: 0,
            tags: Box::new([[0; SETS]; 2]),
            mru: Box::new([0; SETS]),
            burst: None,
            qmi_free: 0,
            stats: XipStats::default(),
            hit_line: u32::MAX,
            hit_ctrl: 0,
            generation: fresh_gen(),
        }
    }

    fn cache_on(&self) -> bool {
        self.ctrl & CTRL_EN_SECURE != 0 && self.ctrl & CTRL_POWER_DOWN == 0
    }

    /// One QMI transfer starting no earlier than `now`; returns the cycle it ends.
    fn transfer(&mut self, qmi: &[u32; 28], window: usize, write: bool, addr: u32, bytes: u32, now: u64) -> u64 {
        let timing = qmi[M_TIMING[window]];
        let fmt = if write { qmi[M_WFMT[window]] } else { qmi[M_RFMT[window]] };
        let div = div_of(timing);
        let mut start = now.max(self.qmi_free);
        self.stats.qmi_wait += start - now;
        let cooldown = (timing >> 30) as u64 * 64;
        let page = match (timing >> 28) & 3 {
            0 => 0,
            1 => 256,
            2 => 1024,
            _ => 4096,
        };
        let max_select = ((timing >> 17) & 0x3F) as u64 * 64;
        let data = data_cycles(fmt, div, bytes);
        let mut chained = false;
        if let Some(b) = self.burst {
            let held = cooldown != 0 && start <= b.end + cooldown;
            let crosses = page != 0 && addr % page == 0;
            let too_long = max_select != 0 && start + data - b.select > max_select;
            if held && b.window == window && b.write == write && b.next == addr && !crosses && !too_long {
                chained = true;
            } else if held || start < b.end + cooldown + div.div_ceil(2) {
                // Release the held chip select, then honour the minimum deselect time.
                let hold = ((timing >> 23) & 3) as u64;
                let min_deselect = ((timing >> 12) & 0x1F) as u64;
                let release = if held { start.max(b.end) } else { b.end + cooldown };
                start = start.max(release + div.div_ceil(2) + min_deselect + 1 + hold);
                self.stats.reselects += 1;
            }
        }
        let cost = if chained {
            self.stats.chained += 1;
            data + tail(timing, write)
        } else {
            self.stats.fresh += 1;
            let setup = ((timing >> 25) & 1) as u64;
            header_cycles(fmt, div) + data + tail(timing, write) + setup
        };
        let end = start + cost;
        let select = match (chained, self.burst) {
            (true, Some(b)) => b.select,
            _ => start,
        };
        self.burst = Some(Burst { window, write, next: addr.wrapping_add(bytes), end, select });
        self.qmi_free = end;
        end
    }

    /// Wait states beyond one cycle for an access of `size` bytes to `addr` in region 0x1 at
    /// core cycle `now`. `qmi` is the QMI register file.
    #[inline]
    pub fn access(&mut self, qmi: &[u32; 28], addr: u32, size: u32, write: bool, now: u64) -> u32 {
        if !self.enabled || addr >> 28 != 0x1 {
            return 0;
        }
        if !write && addr >> 3 == self.hit_line && self.ctrl == self.hit_ctrl {
            self.ctr_acc = self.ctr_acc.wrapping_add(1);
            self.ctr_hit = self.ctr_hit.wrapping_add(1);
            self.stats.hits += 1;
            return 0;
        }
        self.access_slow(qmi, addr, size, write, now)
    }

    #[inline(never)]
    fn access_slow(&mut self, qmi: &[u32; 28], addr: u32, size: u32, write: bool, now: u64) -> u32 {
        let mode = (addr >> 26) & 3;
        if mode == 2 {
            if write {
                self.maintain(addr);
            }
            return 0;
        }
        // addr[25] set in the cached window is the cache-as-SRAM and XIP_AUX area: no QMI.
        if mode == 0 && addr & (1 << 25) != 0 {
            return 0;
        }
        let window = ((addr >> 24) & 1) as usize;
        let writable = self.ctrl & [CTRL_WRITABLE_M0, CTRL_WRITABLE_M1][window] != 0;
        let end = if mode == 0 && self.cache_on() {
            self.ctr_acc = self.ctr_acc.wrapping_add(1);
            let set = ((addr >> 3) as usize) & (SETS - 1);
            let tag = (addr >> 13) & TAG_MASK;
            let ways: &[usize] = match self.ctrl & CTRL_SPLIT_WAYS {
                0 => &[0, 1],
                _ => &[0],
            };
            if let Some(&w) = ways.iter().find(|&&w| {
                let t = self.tags[w][set];
                t & VALID != 0 && t & TAG_MASK == tag
            }) {
                self.ctr_hit = self.ctr_hit.wrapping_add(1);
                self.stats.hits += 1;
                if self.mru[set] != w as u8 {
                    self.mru[set] = w as u8;
                    self.generation += 1;
                }
                if write && writable {
                    self.tags[w][set] |= DIRTY;
                }
                self.hit_line = addr >> 3;
                self.hit_ctrl = self.ctrl;
                return 0;
            }
            self.stats.misses += 1;
            self.generation += 1;
            let victim = if ways.len() == 1 {
                0
            } else if self.tags[0][set] & PINNED != 0 {
                1
            } else if self.tags[1][set] & PINNED != 0 {
                0
            } else {
                1 - self.mru[set] as usize
            };
            let old = self.tags[victim][set];
            if old & PINNED != 0 {
                // Both ways pinned: the access goes to the QMI without allocating.
                self.transfer(qmi, window, write && writable, addr, size, now)
            } else {
                let mut t = now;
                if old & (VALID | DIRTY) == VALID | DIRTY {
                    let old_addr = 0x1000_0000 | (old & TAG_MASK) << 13 | (set as u32) << 3;
                    t = self.transfer(qmi, ((old_addr >> 24) & 1) as usize, true, old_addr & !7, LINE, t);
                }
                self.tags[victim][set] = VALID | tag | if write && writable { DIRTY } else { 0 };
                self.mru[set] = victim as u8;
                self.hit_line = addr >> 3;
                self.hit_ctrl = self.ctrl;
                self.transfer(qmi, window, false, addr & !(LINE - 1), LINE, t)
            }
        } else {
            self.transfer(qmi, window, write && writable, addr, size, now)
        };
        let extra = end.saturating_sub(now).saturating_sub(1);
        self.stats.stall += extra;
        extra.min(u32::MAX as u64) as u32
    }

    /// Counts `n` cached accesses that hit, the last of them in line `line`, `addr >> 3`,
    /// without looking them up. Exact when each one hit with `generation` as it is now and none moved
    /// it: such hits leave the tags and MRU bits as they found them.
    #[inline]
    pub fn replay_hits(&mut self, n: u32, line: u32) {
        self.ctr_acc = self.ctr_acc.wrapping_add(n);
        self.ctr_hit = self.ctr_hit.wrapping_add(n);
        self.stats.hits += n as u64;
        self.hit_line = line;
        self.hit_ctrl = self.ctrl;
    }

    /// A cached read of `addr` would hit in the way its set used last, so it
    /// would change nothing but the counters. No side effect.
    pub fn would_hit_mru(&self, addr: u32) -> bool {
        if !self.enabled || addr >> 28 != 0x1 || (addr >> 26) & 3 != 0 || addr & (1 << 25) != 0 || !self.cache_on() {
            return false;
        }
        let set = ((addr >> 3) as usize) & (SETS - 1);
        let tag = (addr >> 13) & TAG_MASK;
        let w = self.mru[set] as usize;
        if self.ctrl & CTRL_SPLIT_WAYS != 0 && w != 0 {
            return false;
        }
        let t = self.tags[w][set];
        t & VALID != 0 && t & TAG_MASK == tag
    }

    fn maintain(&mut self, addr: u32) {
        self.hit_line = u32::MAX;
        self.generation += 1;
        let set = ((addr >> 3) as usize) & (SETS - 1);
        let tag = (addr >> 13) & TAG_MASK;
        match addr & 7 {
            0 => self.tags[((addr >> 13) & 1) as usize][set] = 0,
            1 => self.tags[((addr >> 13) & 1) as usize][set] &= !DIRTY,
            2 | 3 => {
                for w in 0..2 {
                    let t = self.tags[w][set];
                    if t & VALID != 0 && t & TAG_MASK == tag {
                        self.tags[w][set] = if addr & 7 == 2 { 0 } else { t & !DIRTY };
                    }
                }
            }
            7 => {
                let w = if self.tags[0][set] & PINNED == 0 { 0 } else { 1 };
                self.tags[w][set] = VALID | PINNED | tag;
            }
            _ => {}
        }
    }

    /// XIP block registers at 0x400C_8000: CTRL, STAT, CTR_HIT, CTR_ACC.
    pub fn read_reg(&self, offset: u32) -> u32 {
        match offset & 0xFFF {
            0x00 => self.ctrl,
            // STAT: FIFO_EMPTY, the stream FIFO is not modelled.
            0x08 => 1 << 1,
            0x0C => self.ctr_hit,
            0x10 => self.ctr_acc,
            _ => 0,
        }
    }

    pub fn write_reg(&mut self, offset: u32, val: u32) {
        match offset & 0xFFF {
            0x00 => {
                self.ctrl = val & 0xFFB;
                self.generation += 1;
            }
            // The counters clear on any write.
            0x0C => self.ctr_hit = 0,
            0x10 => self.ctr_acc = 0,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regs(p: QmiPreset) -> [u32; 28] {
        let mut r = qmi_reset_regs();
        let (t, f, c) = p.m0();
        r[M_TIMING[0]] = t;
        r[M_RFMT[0]] = f;
        r[M_RFMT[0] + 1] = c;
        r
    }

    #[test]
    fn pico2_fresh_chained_and_reselect_match_the_board() {
        let q = regs(QmiPreset::Pico2Sdk);
        let mut x = XipTiming::new();
        // Fresh miss from idle: 36 SCK at CLKDIV 3 plus the tail, the whole access 110 cycles.
        assert_eq!(x.access(&q, 0x1000_1000, 4, false, 0) + 1, 110);
        // The next line, inside the cooldown: chained, 50 cycles.
        assert_eq!(x.access(&q, 0x1000_1008, 4, false, 110) + 1, 50);
        // A hit in either line: one cycle.
        assert_eq!(x.access(&q, 0x1000_1004, 4, false, 200), 0);
        // A line elsewhere while the chip select is held: reselect 10 cycles, then fresh.
        assert_eq!(x.access(&q, 0x1000_8000, 4, false, 161) + 1, 10 + 110);
        assert_eq!((x.stats.fresh, x.stats.chained, x.stats.reselects), (2, 1, 1));
        assert_eq!((x.ctr_hit, x.ctr_acc), (1, 4));
    }

    #[test]
    fn reset_format_is_03h_serial_at_clkdiv_4() {
        let q = qmi_reset_regs();
        let mut x = XipTiming::new();
        // 8 prefix + 24 address + 64 data bits on one lane, at CLKDIV 4, plus the tail.
        assert_eq!(x.access(&q, 0x1000_0000, 4, false, 0) + 1, 96 * 4 + 2);
    }

    #[test]
    fn uncached_window_skips_the_cache_and_moves_the_access_size() {
        let q = regs(QmiPreset::Pico2Sdk);
        let mut x = XipTiming::new();
        // A word: 8 + 6 + 2 + 4 + 8 SCK at CLKDIV 3 plus the tail.
        assert_eq!(x.access(&q, 0x1400_0000, 4, false, 0) + 1, 28 * 3 + 2);
        assert_eq!(x.ctr_acc, 0);
    }

    #[test]
    fn invalidate_by_address_forces_a_miss_and_cooldown_expiry_drops_chaining() {
        let q = regs(QmiPreset::Pico2Sdk);
        let mut x = XipTiming::new();
        x.access(&q, 0x1000_0100, 4, false, 0);
        assert_eq!(x.access(&q, 0x1000_0100, 4, false, 1000), 0);
        x.access(&q, 0x1800_0100 | 2, 1, true, 1001);
        // Long after the cooldown: fresh, no reselect cost.
        assert_eq!(x.access(&q, 0x1000_0100, 4, false, 2000) + 1, 110);
    }

    #[test]
    fn a_busy_qmi_makes_the_second_miss_wait() {
        let q = regs(QmiPreset::Pico2Sdk);
        let mut x = XipTiming::new();
        x.access(&q, 0x1000_0000, 4, false, 0);
        // Another core misses at cycle 10 on a line far away: waits to 110, reselects, then fresh.
        assert_eq!(x.access(&q, 0x1000_4000, 4, false, 10) + 1, 100 + 10 + 110);
        assert_eq!(x.stats.qmi_wait, 100);
    }

    #[test]
    fn disabled_charges_nothing() {
        let q = regs(QmiPreset::Pico2Sdk);
        let mut x = XipTiming::new();
        x.enabled = false;
        assert_eq!(x.access(&q, 0x1000_0000, 4, false, 0), 0);
    }
}
