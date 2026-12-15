//! Instruction mix of the M33 interpreter, behind the `histogram` feature.
//!
//! `decode_execute` records every executed instruction: its encoding class,
//! the memory region of its PC, the straight-line run it belongs to, literal
//! loads and IT groups. The block JIT design reads it to decide which classes
//! earn native code and how long blocks are. Classes follow the Thumb-2
//! encoding tables closely enough for a mix; they are not a decoder.

use core::fmt;

/// Encoding classes. The executor-call group is FPU, coprocessor, system,
/// exclusive and saturating: what a first JIT would hand back to the
/// interpreter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    Alu16,
    Alu32,
    MulDiv,
    Load16,
    Store16,
    Load32,
    Store32,
    LdrLit16,
    LdrLit32,
    LdmStm,
    PushPop,
    PopPc,
    LdrdStrd,
    TableBranch,
    Branch,
    CondBranch,
    Call,
    BxBlx,
    It,
    Hint,
    Exclusive,
    Saturating,
    System,
    Fpu,
    Coproc,
    Other,
}

const CLASSES: [Class; 26] = [
    Class::Alu16, Class::Alu32, Class::MulDiv, Class::Load16, Class::Store16, Class::Load32, Class::Store32,
    Class::LdrLit16, Class::LdrLit32, Class::LdmStm, Class::PushPop, Class::PopPc, Class::LdrdStrd,
    Class::TableBranch, Class::Branch, Class::CondBranch, Class::Call, Class::BxBlx, Class::It, Class::Hint,
    Class::Exclusive, Class::Saturating, Class::System, Class::Fpu, Class::Coproc, Class::Other,
];

impl Class {
    /// Classes a first JIT runs through an executor call.
    pub fn executor_call(self) -> bool {
        matches!(self, Class::Exclusive | Class::Saturating | Class::System | Class::Fpu | Class::Coproc | Class::Other)
    }

    /// Classes that end a straight-line run when taken.
    fn control(self) -> bool {
        matches!(self, Class::PopPc | Class::TableBranch | Class::Branch | Class::CondBranch | Class::Call | Class::BxBlx)
    }
}

/// The class of one Thumb instruction.
pub fn classify(hw0: u16, hw1: u16, wide: bool) -> Class {
    if !wide {
        return classify16(hw0);
    }
    let op1 = (hw0 >> 11) & 3;
    let op2 = (hw0 >> 4) & 0x7F;
    match op1 {
        1 => {
            if op2 & 0x40 != 0 {
                coproc(hw1)
            } else if op2 & 0x64 == 0 {
                // LDM, STM, PUSH.W, POP.W.
                if hw0 & 0xFFD0 == 0xE890 && hw0 & 0xF == 0xD && hw1 & 0x8000 != 0 { Class::PopPc } else { Class::LdmStm }
            } else if op2 & 0x64 == 0x04 {
                if hw0 & 0xFFF0 == 0xE8D0 && (hw1 >> 4) & 0xE == 0 {
                    Class::TableBranch
                } else if hw0 & 0xFFE0 == 0xE840 || (hw0 & 0xFFE0 == 0xE8C0 && (hw1 >> 4) & 0xF >= 4) {
                    // LDREX, STREX and their byte, halfword and acquire-release forms.
                    Class::Exclusive
                } else {
                    Class::LdrdStrd
                }
            } else {
                Class::Alu32
            }
        }
        2 => {
            if hw1 & 0x8000 == 0 {
                if hw0 & 0xFB50 == 0xF300 && hw0 & 0x0020 == 0 || hw0 & 0xFB50 == 0xF380 && hw0 & 0x0020 == 0 {
                    // SSAT and USAT; their 16-bit forms land here too.
                    Class::Saturating
                } else {
                    Class::Alu32
                }
            } else if hw1 & 0x4000 != 0 {
                Class::Call
            } else if hw1 & 0x1000 != 0 {
                Class::Branch
            } else if (hw0 >> 7) & 7 != 7 {
                Class::CondBranch
            } else if op2 & 0x7E == 0x3A {
                Class::Hint
            } else {
                // MSR, MRS and the other misc controls.
                Class::System
            }
        }
        _ => {
            if op2 & 0x40 != 0 {
                coproc(hw1)
            } else if op2 & 0x71 == 0 {
                Class::Store32
            } else if op2 & 0x60 == 0 {
                if hw0 & 0xF == 0xF { Class::LdrLit32 } else { Class::Load32 }
            } else if op2 & 0x70 == 0x20 {
                // Register data processing; QADD, QSUB, QDADD and QDSUB are saturating.
                if hw0 & 0xFFF0 == 0xFA80 && hw1 & 0xF0C0 == 0xF080 { Class::Saturating } else { Class::Alu32 }
            } else if op2 & 0x70 == 0x30 {
                Class::MulDiv
            } else {
                Class::Other
            }
        }
    }
}

fn coproc(hw1: u16) -> Class {
    if (hw1 >> 9) & 7 == 5 { Class::Fpu } else { Class::Coproc }
}

fn classify16(hw0: u16) -> Class {
    match hw0 >> 10 {
        0x00..=0x0F => Class::Alu16,
        0x10 => Class::Alu16,
        0x11 => {
            if (hw0 >> 8) & 3 == 3 {
                Class::BxBlx
            } else if hw0 & 0xFF87 == 0x4687 {
                // MOV PC, Rm.
                Class::BxBlx
            } else {
                Class::Alu16
            }
        }
        0x12 | 0x13 => Class::LdrLit16,
        0x14..=0x27 => {
            // Bit 11 is L for the register-offset group and the immediate groups alike.
            let load = if hw0 >> 12 == 5 { (hw0 >> 9) & 7 >= 3 } else { hw0 & 0x0800 != 0 };
            if load { Class::Load16 } else { Class::Store16 }
        }
        0x28..=0x2B => Class::Alu16,
        0x2C..=0x2F => {
            if hw0 & 0xFE00 == 0xBC00 {
                if hw0 & 0x0100 != 0 { Class::PopPc } else { Class::PushPop }
            } else if hw0 & 0xFE00 == 0xB400 {
                Class::PushPop
            } else if hw0 & 0xF500 == 0xB100 {
                Class::CondBranch
            } else if hw0 & 0xFF00 == 0xBF00 {
                if hw0 & 0xF != 0 { Class::It } else { Class::Hint }
            } else if hw0 & 0xFFE8 == 0xB660 {
                Class::System
            } else if hw0 & 0xFF00 == 0xBE00 {
                Class::System
            } else {
                Class::Alu16
            }
        }
        0x30..=0x33 => Class::LdmStm,
        0x34..=0x37 => {
            if hw0 & 0xFF00 == 0xDF00 || hw0 & 0xFF00 == 0xDE00 { Class::System } else { Class::CondBranch }
        }
        0x38 | 0x39 => Class::Branch,
        _ => Class::Other,
    }
}

/// Run-length buckets: 1, 2, 3 to 4, 5 to 8, 9 to 16, 17 to 32, 33 or more.
const RUN_BUCKETS: [u32; 7] = [1, 2, 4, 8, 16, 32, u32::MAX];

/// Counters for one core.
#[derive(Clone)]
pub struct Histogram {
    pub class: [u64; 26],
    /// ROM, flash and XIP, SRAM, anything else.
    pub region: [u64; 4],
    /// Executed instructions per class whose PC is in flash.
    pub class_flash: [u64; 26],
    pub runs: [u64; 7],
    pub run_insns: [u64; 7],
    /// Literal loads, and those whose PC is in flash.
    pub lit_loads: u64,
    pub lit_loads_flash: u64,
    /// Instructions executed inside an IT group.
    pub in_it: u64,
    pub total: u64,
    next_pc: u32,
    run: u32,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            class: [0; 26],
            region: [0; 4],
            class_flash: [0; 26],
            runs: [0; 7],
            run_insns: [0; 7],
            lit_loads: 0,
            lit_loads_flash: 0,
            in_it: 0,
            total: 0,
            next_pc: u32::MAX,
            run: 0,
        }
    }
}

fn region(pc: u32) -> usize {
    match pc >> 28 {
        0x0 => 0,
        0x1 => 1,
        0x2 => 2,
        _ => 3,
    }
}

impl Histogram {
    /// Records one executed instruction. A run is a stretch of sequential
    /// PCs; it ends where the next PC is not the fall-through one.
    #[inline]
    pub fn record(&mut self, pc: u32, hw0: u16, hw1: u16, wide: bool, in_it: bool) {
        if pc != self.next_pc {
            self.close_run();
        }
        let c = classify(hw0, hw1, wide);
        let r = region(pc);
        self.class[c as usize] += 1;
        self.region[r] += 1;
        if r == 1 {
            self.class_flash[c as usize] += 1;
        }
        if matches!(c, Class::LdrLit16 | Class::LdrLit32) {
            self.lit_loads += 1;
            if r == 1 {
                self.lit_loads_flash += 1;
            }
        }
        if in_it {
            self.in_it += 1;
        }
        self.total += 1;
        self.run += 1;
        self.next_pc = pc.wrapping_add(if wide { 4 } else { 2 });
        if c.control() && !in_it {
            // An untaken conditional branch falls through and the run goes on.
            if c != Class::CondBranch {
                self.close_run();
                self.next_pc = u32::MAX;
            }
        }
    }

    fn close_run(&mut self) {
        if self.run == 0 {
            return;
        }
        let b = RUN_BUCKETS.iter().position(|&m| self.run <= m).unwrap_or(RUN_BUCKETS.len() - 1);
        self.runs[b] += 1;
        self.run_insns[b] += u64::from(self.run);
        self.run = 0;
    }

    /// Adds another core's counters, for a both-cores total.
    pub fn add(&mut self, o: &Histogram) {
        for i in 0..26 {
            self.class[i] += o.class[i];
            self.class_flash[i] += o.class_flash[i];
        }
        for i in 0..4 {
            self.region[i] += o.region[i];
        }
        for i in 0..7 {
            self.runs[i] += o.runs[i];
            self.run_insns[i] += o.run_insns[i];
        }
        self.lit_loads += o.lit_loads;
        self.lit_loads_flash += o.lit_loads_flash;
        self.in_it += o.in_it;
        self.total += o.total;
    }

    /// Closes the open run so the run counters cover every instruction.
    pub fn flush(&mut self) {
        self.close_run();
        self.next_pc = u32::MAX;
    }
}

impl fmt::Display for Histogram {
    /// One `hist:` line per figure, shares in percent of executed instructions.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let t = self.total.max(1) as f64;
        let pct = |n: u64| 100.0 * n as f64 / t;
        writeln!(f, "hist: total {} instructions", self.total)?;
        writeln!(f, "hist: region rom {:.1}% flash {:.1}% sram {:.1}% other {:.1}%",
                 pct(self.region[0]), pct(self.region[1]), pct(self.region[2]), pct(self.region[3]))?;
        let mut order: Vec<usize> = (0..26).collect();
        order.sort_by(|&a, &b| self.class[b].cmp(&self.class[a]));
        for i in order {
            if self.class[i] == 0 {
                continue;
            }
            writeln!(f, "hist: class {:<12} {:>6.2}%  flash {:>6.2}%{}", format!("{:?}", CLASSES[i]), pct(self.class[i]),
                     pct(self.class_flash[i]), if CLASSES[i].executor_call() { "  executor" } else { "" })?;
        }
        let exec: u64 = (0..26).filter(|&i| CLASSES[i].executor_call()).map(|i| self.class[i]).sum();
        writeln!(f, "hist: executor-call share {:.2}%", pct(exec))?;
        writeln!(f, "hist: literal loads {:.2}%, from flash {:.2}%", pct(self.lit_loads), pct(self.lit_loads_flash))?;
        writeln!(f, "hist: in IT groups {:.2}%", pct(self.in_it))?;
        let runs: u64 = self.runs.iter().sum();
        let insns: u64 = self.run_insns.iter().sum();
        writeln!(f, "hist: runs {runs}, mean length {:.2}", insns as f64 / runs.max(1) as f64)?;
        let names = ["1", "2", "3-4", "5-8", "9-16", "17-32", "33+"];
        for (i, n) in names.iter().enumerate() {
            writeln!(f, "hist: run {:<5} runs {:>6.2}%  insns {:>6.2}%", n, 100.0 * self.runs[i] as f64 / runs.max(1) as f64,
                     100.0 * self.run_insns[i] as f64 / insns.max(1) as f64)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_common_encodings() {
        let n = |h: u16| classify(h, 0, false);
        let w = |a: u16, b: u16| classify(a, b, true);
        assert_eq!(n(0x1C08), Class::Alu16); // adds r0, r1, #0
        assert_eq!(n(0x4808), Class::LdrLit16); // ldr r0, [pc, #32]
        assert_eq!(n(0x6808), Class::Load16); // ldr r0, [r1]
        assert_eq!(n(0x6008), Class::Store16); // str r0, [r1]
        assert_eq!(n(0x5888), Class::Load16); // ldr r0, [r1, r2]
        assert_eq!(n(0x5088), Class::Store16); // str r0, [r1, r2]
        assert_eq!(n(0xB510), Class::PushPop); // push {r4, lr}
        assert_eq!(n(0xBD10), Class::PopPc); // pop {r4, pc}
        assert_eq!(n(0x4770), Class::BxBlx); // bx lr
        assert_eq!(n(0xBF18), Class::It); // it ne
        assert_eq!(n(0xBF00), Class::Hint); // nop
        assert_eq!(n(0xD0FE), Class::CondBranch); // beq
        assert_eq!(n(0xE7FE), Class::Branch); // b .
        assert_eq!(n(0xB912), Class::CondBranch); // cbnz r2
        assert_eq!(n(0xB672), Class::System); // cpsid i
        assert_eq!(w(0xF000, 0xF800), Class::Call); // bl
        assert_eq!(w(0xF000, 0xB800), Class::Branch); // b.w
        assert_eq!(w(0xF040, 0x8000), Class::CondBranch); // bne.w
        assert_eq!(w(0xF3EF, 0x8010), Class::System); // mrs r0, primask
        assert_eq!(w(0xF3BF, 0x8F5F), Class::Hint); // dmb
        assert_eq!(w(0xF8DF, 0x0004), Class::LdrLit32); // ldr.w r0, [pc, #4]
        assert_eq!(w(0xF8D1, 0x0004), Class::Load32); // ldr.w r0, [r1, #4]
        assert_eq!(w(0xF8C1, 0x0004), Class::Store32); // str.w r0, [r1, #4]
        assert_eq!(w(0xE8BD, 0x8010), Class::PopPc); // pop.w {r4, pc}
        assert_eq!(w(0xE92D, 0x4010), Class::LdmStm); // push.w {r4, lr}
        assert_eq!(w(0xE851, 0x0F00), Class::Exclusive); // ldrex r0, [r1]
        assert_eq!(w(0xE8D0, 0xF001), Class::TableBranch); // tbb [r0, r1]
        assert_eq!(w(0xE9D0, 0x2300), Class::LdrdStrd); // ldrd r2, r3, [r0]
        assert_eq!(w(0xEB01, 0x0002), Class::Alu32); // add.w r0, r1, r2
        assert_eq!(w(0xF101, 0x0001), Class::Alu32); // add.w r0, r1, #1
        assert_eq!(w(0xFB01, 0xF002), Class::MulDiv); // mul.w r0, r1, r2
        assert_eq!(w(0xFBB1, 0xF0F2), Class::MulDiv); // udiv r0, r1, r2
        assert_eq!(w(0xEE20, 0x0A01), Class::Fpu); // vmul.f32 s0, s0, s2
        assert_eq!(w(0xEE00, 0x0710), Class::Coproc); // mcr p7
        assert_eq!(w(0xF301, 0x0007), Class::Saturating); // ssat r0, #8, r1
        assert_eq!(w(0xFA82, 0xF081), Class::Saturating); // qadd r0, r1, r2
        assert_eq!(w(0xFA91, 0xF080), Class::Alu32); // rev.w r0, r1
        assert_eq!(w(0xE8D1, 0x0F4F), Class::Exclusive); // ldrexb r0, [r1]
    }

    #[test]
    fn runs_end_at_taken_control_and_jumps() {
        let mut h = Histogram::default();
        // Three sequential ALU ops, a taken branch, then two ops at the target.
        h.record(0x2000_0000, 0x1C08, 0, false, false);
        h.record(0x2000_0002, 0x1C08, 0, false, false);
        h.record(0x2000_0004, 0x1C08, 0, false, false);
        h.record(0x2000_0006, 0xE7FE, 0, false, false);
        h.record(0x2000_0100, 0x1C08, 0, false, false);
        h.record(0x2000_0102, 0x1C08, 0, false, false);
        h.flush();
        assert_eq!(h.runs, [0, 1, 1, 0, 0, 0, 0]);
        assert_eq!(h.run_insns.iter().sum::<u64>(), 6);
        assert_eq!(h.total, 6);
    }

    #[test]
    fn untaken_conditional_branch_keeps_the_run() {
        let mut h = Histogram::default();
        h.record(0x1000_0000, 0x1C08, 0, false, false);
        h.record(0x1000_0002, 0xD0FE, 0, false, false);
        h.record(0x1000_0004, 0x4808, 0, false, false);
        h.flush();
        assert_eq!(h.runs[2], 1);
        assert_eq!((h.lit_loads, h.lit_loads_flash), (1, 1));
        assert_eq!(h.region[1], 3);
    }
}
