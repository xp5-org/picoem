// XIP oracle catalog: what a load from the XIP windows costs on RP2354 silicon against the
// emulator's XIP cache and QMI model, `rp2350_emu::peripherals::xip_timing`.
//
// Each case is a short Thumb sequence run K times by the cycle oracle's measurement stub, from
// SRAM, so only its data accesses touch the XIP windows; the per-iteration cost is the K-delta
// of two runs, as in `cycle_cases`. Before every case the runner copies the silicon's QMI
// window 0 registers, TIMING, RFMT and RCMD, and XIP_CTRL into the emulator, then sets the
// case's CLKDIV on both; CLKDIV is the one QMI field that may change while the QMI is in use.
// The silicon's own setting is restored at the end.
//
// The cases separate the model's terms:
// - sram_load is the control, no XIP access;
// - cached_hit is a cache hit every iteration;
// - uncached_word is a word through the uncached window, a fresh transfer each time, after a
//   reselect when the last one still holds the chip select;
// - uncached_2_seq is two sequential words, a fresh transfer and a chained one;
// - cached_miss_same invalidates one line by address and reads it again: a fresh 8-byte fill;
// - cached_miss_seq walks the flash a line per iteration, invalidating each line first: a
//   chained fill while the chip select is held;
// - cached_miss_skip walks two lines per iteration, so no fill chains.

use crate::cycle_cases::{
    CYCLE_SEQ_SLOT, fresh_emulator, measure_emu, measure_hw, pack_seq, pack_stub, MBX_CYCLES,
    MBX_DONE, MBX_GO, MBX_ITER, MBX_RESERVED, MBX_SEQ_PTR, STUB_START,
};
use crate::silicon_oracle::enable_cyccnt;
use crate::CYCLE_MAILBOX_BASE;
use probe_rs::{Core, MemoryInterface};

pub const QMI_M0_TIMING: u32 = 0x400D_000C;
pub const QMI_M0_RFMT: u32 = 0x400D_0010;
pub const QMI_M0_RCMD: u32 = 0x400D_0014;
pub const XIP_CTRL: u32 = 0x400C_8000;
/// SRAM word holding the walking cases' next flash address.
pub const WALK_CELL: u32 = 0x2000_1F00;
/// Where the walking cases start, in the cached window; 4 KB of 8-byte lines per K of 512.
pub const WALK_BASE: u32 = 0x1000_8000;
/// Flash the emulator maps, enough for every case's addresses.
pub const EMU_FLASH: usize = 0x2_0000;

fn movw(rd: u16, imm: u32) -> [u16; 2] {
    let i = imm & 0xFFFF;
    [
        0xF240 | (((i >> 11) & 1) << 10) as u16 | ((i >> 12) & 0xF) as u16,
        (((i >> 8) & 7) << 12) as u16 | (rd << 8) | (i & 0xFF) as u16,
    ]
}

fn movt(rd: u16, imm: u32) -> [u16; 2] {
    let [a, b] = movw(rd, imm >> 16);
    [a | 0x0080, b]
}

/// `rd = imm32`, four halfwords.
fn mov32(rd: u16, imm: u32) -> Vec<u16> {
    let mut v = movw(rd, imm).to_vec();
    v.extend(movt(rd, imm));
    v
}

fn ldr(rt: u16, rn: u16, off: u16) -> u16 {
    0x6800 | ((off / 4) << 6) | (rn << 3) | rt
}

fn str_(rt: u16, rn: u16, off: u16) -> u16 {
    0x6000 | ((off / 4) << 6) | (rn << 3) | rt
}

fn adds_imm(rd: u16, imm: u16) -> u16 {
    0x3000 | (rd << 8) | imm
}

fn adds_reg(rd: u16, rn: u16, rm: u16) -> u16 {
    0x1800 | (rm << 6) | (rn << 3) | rd
}

pub struct XipCase {
    pub name: &'static str,
    pub seq: Vec<u16>,
    /// The walking cases reset `WALK_CELL` to `WALK_BASE` before each run.
    pub walks: bool,
}

pub fn cases() -> Vec<XipCase> {
    let read_at = |addr: u32| {
        let mut s = mov32(2, addr);
        s.push(ldr(0, 2, 0));
        s
    };
    let mut two = mov32(2, 0x1400_0100);
    two.extend([ldr(0, 2, 0), ldr(0, 2, 4)]);
    let mut same = mov32(2, 0x1000_0100);
    same.extend(mov32(3, 0x1800_0100 | 2));
    same.extend([str_(0, 3, 0), ldr(0, 2, 0)]);
    let walk = |step: u16| {
        // r2 = *cell; *(r2 + 0x0800_0002) = r0, invalidate by address; r0 = *r2; *cell = r2 + step.
        let mut s = mov32(1, WALK_CELL);
        s.extend(mov32(0, 0x0800_0002));
        s.extend([ldr(2, 1, 0), adds_reg(3, 2, 0), str_(0, 3, 0), ldr(0, 2, 0), adds_imm(2, step), str_(2, 1, 0)]);
        s
    };
    vec![
        XipCase { name: "sram_load", seq: read_at(0x2000_1F80), walks: false },
        XipCase { name: "cached_hit", seq: read_at(0x1000_0100), walks: false },
        XipCase { name: "uncached_word", seq: read_at(0x1400_0100), walks: false },
        XipCase { name: "uncached_2_seq", seq: two, walks: false },
        XipCase { name: "cached_miss_same", seq: same, walks: false },
        XipCase { name: "cached_miss_seq", seq: walk(8), walks: true },
        XipCase { name: "cached_miss_skip", seq: walk(16), walks: true },
    ]
}

/// The silicon's QMI window 0 and XIP_CTRL, as read before the run.
#[derive(Debug, Clone, Copy)]
pub struct QmiState {
    pub timing: u32,
    pub rfmt: u32,
    pub rcmd: u32,
    pub xip_ctrl: u32,
}

pub fn read_qmi(core: &mut Core) -> Result<QmiState, Box<dyn std::error::Error>> {
    Ok(QmiState {
        timing: core.read_word_32(QMI_M0_TIMING as u64)?,
        rfmt: core.read_word_32(QMI_M0_RFMT as u64)?,
        rcmd: core.read_word_32(QMI_M0_RCMD as u64)?,
        xip_ctrl: core.read_word_32(XIP_CTRL as u64)?,
    })
}

pub struct XipResult {
    pub name: &'static str,
    pub clkdiv: u32,
    pub hw: u32,
    pub emu: u32,
}

impl XipResult {
    pub fn delta(&self) -> i64 {
        self.hw as i64 - self.emu as i64
    }
}

fn with_clkdiv(timing: u32, clkdiv: u32) -> u32 {
    (timing & !0xFF) | (clkdiv & 0xFF)
}

/// Runs every case named by `filter` at each CLKDIV in `clkdivs`, on silicon and on the
/// emulator. `core` is halted with CYCCNT enabled. The silicon's QMI TIMING is restored before
/// returning, also on error.
pub fn run(
    core: &mut Core,
    clkdivs: &[u32],
    filter: Option<&str>,
    k_low: u32,
    k_high: u32,
) -> Result<(QmiState, Vec<XipResult>), Box<dyn std::error::Error>> {
    enable_cyccnt(core)?;
    let qmi = read_qmi(core)?;
    core.write_8(STUB_START as u64, &pack_stub())?;
    for off in [MBX_GO, MBX_DONE, MBX_SEQ_PTR, MBX_ITER, MBX_CYCLES, MBX_RESERVED] {
        core.write_word_32((CYCLE_MAILBOX_BASE + off) as u64, 0)?;
    }
    let result = run_cases(core, &qmi, clkdivs, filter, k_low, k_high);
    core.write_word_32(QMI_M0_TIMING as u64, qmi.timing)?;
    Ok((qmi, result?))
}

fn run_cases(
    core: &mut Core,
    qmi: &QmiState,
    clkdivs: &[u32],
    filter: Option<&str>,
    k_low: u32,
    k_high: u32,
) -> Result<Vec<XipResult>, Box<dyn std::error::Error>> {
    let mut out = Vec::new();
    for case in cases().into_iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))) {
        let bytes = pack_seq(&case.seq);
        core.write_8(CYCLE_SEQ_SLOT as u64, &bytes)?;
        for &div in clkdivs {
            let timing = with_clkdiv(qmi.timing, div);
            core.write_word_32(QMI_M0_TIMING as u64, timing)?;
            let mut hw_k = [0u32; 2];
            for (i, k) in [k_low, k_high].into_iter().enumerate() {
                // One warm-up iteration, so both runs start from the same cache and QMI state.
                // The walking cases need their pointer set before it as well.
                if case.walks {
                    core.write_word_32(WALK_CELL as u64, WALK_BASE)?;
                }
                measure_hw(core, CYCLE_SEQ_SLOT, 1)?;
                if case.walks {
                    core.write_word_32(WALK_CELL as u64, WALK_BASE)?;
                }
                hw_k[i] = measure_hw(core, CYCLE_SEQ_SLOT, k)?;
            }
            let mut emu = fresh_emulator(&bytes);
            emu.load_flash(&vec![0u8; EMU_FLASH]);
            emu.mmio_write32(QMI_M0_TIMING, timing);
            emu.mmio_write32(QMI_M0_RFMT, qmi.rfmt);
            emu.mmio_write32(QMI_M0_RCMD, qmi.rcmd);
            emu.mmio_write32(XIP_CTRL, qmi.xip_ctrl);
            let mut emu_k = [0u32; 2];
            for (i, k) in [k_low, k_high].into_iter().enumerate() {
                if case.walks {
                    emu.bus.write32(WALK_CELL, WALK_BASE, 0);
                }
                measure_emu(&mut emu, CYCLE_SEQ_SLOT, 1)?;
                if case.walks {
                    emu.bus.write32(WALK_CELL, WALK_BASE, 0);
                }
                emu_k[i] = measure_emu(&mut emu, CYCLE_SEQ_SLOT, k)?;
            }
            let per = |m: [u32; 2]| (m[1] - m[0]) / (k_high - k_low);
            out.push(XipResult { name: case.name, clkdiv: div, hw: per(hw_k), emu: per(emu_k) });
        }
    }
    Ok(out)
}

/// The emulator side alone, for checking the catalog without silicon: per-iteration cycles of
/// each case at `clkdiv` under `qmi`.
pub fn emu_only(qmi: &QmiState, clkdiv: u32, k_low: u32, k_high: u32) -> Vec<(&'static str, u32)> {
    cases()
        .into_iter()
        .map(|case| {
            let bytes = pack_seq(&case.seq);
            let mut emu = fresh_emulator(&bytes);
            emu.load_flash(&vec![0u8; EMU_FLASH]);
            emu.mmio_write32(QMI_M0_TIMING, with_clkdiv(qmi.timing, clkdiv));
            emu.mmio_write32(QMI_M0_RFMT, qmi.rfmt);
            emu.mmio_write32(QMI_M0_RCMD, qmi.rcmd);
            emu.mmio_write32(XIP_CTRL, qmi.xip_ctrl);
            let mut m = [0u32; 2];
            for (i, k) in [k_low, k_high].into_iter().enumerate() {
                if case.walks {
                    emu.bus.write32(WALK_CELL, WALK_BASE, 0);
                }
                measure_emu(&mut emu, CYCLE_SEQ_SLOT, 1).expect("emulator warm-up");
                if case.walks {
                    emu.bus.write32(WALK_CELL, WALK_BASE, 0);
                }
                m[i] = measure_emu(&mut emu, CYCLE_SEQ_SLOT, k).expect("emulator run");
            }
            (case.name, (m[1] - m[0]) / (k_high - k_low))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rp2350_emu::peripherals::xip_timing::QmiPreset;

    #[test]
    fn encoders_match_the_architecture() {
        // movw r2, #0x0100 ; movt r2, #0x1400
        assert_eq!(movw(2, 0x0100), [0xF240, 0x1200]);
        assert_eq!(movt(2, 0x1400_0000), [0xF2C1, 0x4200]);
        assert_eq!(ldr(0, 2, 0), 0x6810);
        assert_eq!(str_(2, 1, 0), 0x600A);
        assert_eq!(adds_reg(3, 2, 0), 0x1813);
        assert_eq!(adds_imm(2, 8), 0x3208);
    }

    /// The catalog on the emulator under the Pico 2 SDK setup: each XIP term lands where the
    /// model puts it, relative to the SRAM control.
    #[test]
    fn emu_side_separates_the_terms() {
        let (timing, rfmt, rcmd) = QmiPreset::Pico2Sdk.m0();
        let q = QmiState { timing, rfmt, rcmd, xip_ctrl: 0x83 };
        let r: std::collections::HashMap<_, _> = emu_only(&q, 3, 101, 201).into_iter().collect();
        let hit = r["cached_hit"];
        // Skipping a line breaks the chain: reselect 10 and a fresh fill 110 in place of a
        // chained fill 50, both sequences otherwise the same.
        assert_eq!(r["cached_miss_skip"] - r["cached_miss_seq"], 10 + 110 - 50, "{r:?}");
        // An uncached word: reselect 10 and a fresh 28-SCK transfer, 86, against a 1-cycle hit.
        assert_eq!(r["uncached_word"] - hit, 10 + 86 - 1, "{r:?}");
        // The second sequential word chains: 8 SCK at CLKDIV 3 plus the tail, 26, and one
        // instruction more.
        assert_eq!(r["uncached_2_seq"] - r["uncached_word"], 26 + 1, "{r:?}");
        eprintln!("{r:?}");
    }
}
