// silicon_xip_oracle_rp2350 — XIP cache and QMI timing of rp2350_emu against RP2354 silicon.
//
// Thin CLI over `xip_cases::run`. Reads the silicon's QMI window 0 setup and XIP_CTRL, runs each
// case at each CLKDIV on both, and prints silicon and emulator cycles per iteration. The
// emulator's model is `rp2350_emu::peripherals::xip_timing`; a delta here is a fact to fold
// into it.
//
// Usage:
//   silicon_xip_oracle_rp2350 [--probe VID:PID:SERIAL] [--filter SUBSTR] [--clkdiv 3,4,6]
//                             [--tolerance N] [--emu-only]
//
// --emu-only prints the emulator side under the Pico 2 SDK setup and needs no probe.

use picoem_harness::xip_cases::{self, QmiState};
use probe_rs::probe::{DebugProbeSelector, list::Lister};
use probe_rs::{Permissions, Session, SessionConfig};
use rp2350_emu::peripherals::xip_timing::QmiPreset;
use std::time::Duration;

const K_LOW: u32 = 101;
const K_HIGH: u32 = 201;

fn main() {
    picoem_harness::harness_tracing_init();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut probe = None;
    let mut filter = None;
    let mut clkdivs = vec![3u32, 4, 6];
    let mut tolerance = 2i64;
    let mut emu_only = false;
    let mut i = 0;
    while i < argv.len() {
        let next = |i: usize| argv.get(i + 1).cloned().unwrap_or_else(|| {
            eprintln!("{} needs a value", argv[i]);
            std::process::exit(2)
        });
        match argv[i].as_str() {
            "--probe" => probe = Some(next(i)),
            "--filter" => filter = Some(next(i)),
            "--clkdiv" => clkdivs = next(i).split(',').map(|s| s.parse().expect("CLKDIV number")).collect(),
            "--tolerance" => tolerance = next(i).parse().expect("tolerance number"),
            "--emu-only" => {
                emu_only = true;
                i += 1;
                continue;
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2)
            }
        }
        i += 2;
    }

    if emu_only {
        let (timing, rfmt, rcmd) = QmiPreset::Pico2Sdk.m0();
        let q = QmiState { timing, rfmt, rcmd, xip_ctrl: 0x83 };
        println!("emulator only, Pico 2 SDK QMI setup");
        println!("{:<20} {:>6} {:>9}", "case", "CLKDIV", "EMU/iter");
        for &d in &clkdivs {
            for (name, c) in xip_cases::emu_only(&q, d, K_LOW, K_HIGH) {
                println!("{name:<20} {d:>6} {c:>9}");
            }
        }
        return;
    }

    let mut session = match &probe {
        Some(sel) => {
            let sel: DebugProbeSelector = sel.as_str().try_into().expect("probe selector VID:PID:SERIAL");
            let p = Lister::new().open(sel).expect("open probe");
            p.attach("rp2350", Permissions::default()).expect("attach")
        }
        None => Session::auto_attach("rp2350", SessionConfig::default()).expect("attach"),
    };
    let mut core = session.core(0).expect("core 0");
    core.reset_and_halt(Duration::from_millis(500)).expect("halt");
    let (qmi, results) =
        xip_cases::run(&mut core, &clkdivs, filter.as_deref(), K_LOW, K_HIGH).expect("xip oracle run");
    println!(
        "silicon QMI M0: TIMING {:#010x} RFMT {:#010x} RCMD {:#010x}; XIP_CTRL {:#010x}",
        qmi.timing, qmi.rfmt, qmi.rcmd, qmi.xip_ctrl
    );
    println!("{:<20} {:>6} {:>8} {:>9} {:>7}  verdict", "case", "CLKDIV", "HW/iter", "EMU/iter", "delta");
    let mut fails = 0;
    for r in &results {
        let ok = r.delta().abs() <= tolerance;
        fails += usize::from(!ok);
        println!(
            "{:<20} {:>6} {:>8} {:>9} {:>+7}  {}",
            r.name,
            r.clkdiv,
            r.hw,
            r.emu,
            r.delta(),
            if ok { "PASS" } else { "FAIL" }
        );
    }
    println!("{} cases, {} outside +-{} cycles", results.len(), fails, tolerance);
    std::process::exit(i32::from(fails > 0));
}
