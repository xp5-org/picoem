//! probes: the board probes of HLD section 9.3, each a small board aimed at one model flaw.
//!
//! Usage: probes --fw DIR --probe p1 [options]
//!
//! P1, a PIO UART burst with no resynchronisation, fw/probes/p1_uart.c: part A sends one start
//! bit and --words words of xorshift32 data at 50 system clocks a bit; part B samples from the
//! middle of the first bit on and counts bit errors. With equal clocks the link is clean at any
//! length; with the parts' clocks apart the sample point drifts and errors start after about
//! 25 / (50 x ppm difference x 1e-6) bits.
//!   --words N      data words, default 256, 8 192 bits
//!   --ppm-a P      part A's clock error in ppm, default 0
//!   --ppm-b P      part B's, default 0
//!   --seed S       starting phases of both parts from S, default 0 for phase 0
//!   --seeds A..B   run every seed from A to B and report the error count of each
//!   --expect clean|errors  the result that passes, default clean
//!
//!
//! P7, clocking A, fw/probes/p7_strobe.c: an 8-bit PIO link with a strobe from the sender, the
//! parts on their own clocks. The receiver takes a byte each time it sees the strobe, so the
//! link must be clean at any ppm and phase; input edges that land in the receiver's sampling
//! window, G33, resolve either way, and the run fails if none did.
//!
//! P8, clocking B, fw/probes/p8_meso.c: data and SYNC on one clock group, G35, a bit every 4
//! clocks. The receiver trains on a pattern and samples in the middle of the clean offsets.
//!   --untrained    sample at offset 0, the clock the new bit first shows
//!   --vco-hz V     the PLL's VCO rate, default 1500000000: 10 post-divider phases at 150 MHz
//!   --skew-ps S    the receiver's fixed clock skew, default 0
//!
//!   --expect clean|errors|some  some passes when at least one seed errs and one is clean
//!   --window-ps W  the receiver's sampling window, default 200 for P7 and P8, 0 for P1
//!   --jitter-ps J  the receiver's input jitter, default 30 for P8, else 0
//!
//! Common options: --hz 150000000, --delay-ps, default 10000, or 9900 for P8 so one of the 10
//! phase differences lands 100 ps before the receiver's clock edge, --max-q 4096, --vcd PATH
//! for the last run. Prints key lines and RESULT: PASS or RESULT: FAIL; exits 1 on a failure.

use picoem_board::Board;
use std::time::Instant;

const PARAMS_ADDR: u32 = 0x2003_F000;
const RESULT_ADDR: u32 = 0x2003_F100;
const RESULT_MAGIC: u32 = 0x5052_4F42;

#[derive(Clone, Copy, PartialEq)]
enum Expect {
    Clean,
    Errors,
    Some,
}

struct Opts {
    fw: String,
    probe: String,
    words: u32,
    ppm_a: i32,
    ppm_b: i32,
    seeds: (u64, u64),
    expect: Expect,
    hz: u64,
    delay_ps: Option<u64>,
    window_ps: Option<u64>,
    jitter_ps: Option<u64>,
    untrained: bool,
    vco_hz: u64,
    skew_ps: u64,
    max_q: u64,
    vcd: String,
}

fn parse() -> Result<Opts, String> {
    let mut o = Opts {
        fw: String::new(),
        probe: String::new(),
        words: 256,
        ppm_a: 0,
        ppm_b: 0,
        seeds: (0, 0),
        expect: Expect::Clean,
        hz: 150_000_000,
        delay_ps: None,
        window_ps: None,
        jitter_ps: None,
        untrained: false,
        vco_hz: 1_500_000_000,
        skew_ps: 0,
        max_q: 4096,
        vcd: String::new(),
    };
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < a.len() {
        if a[i] == "--untrained" {
            o.untrained = true;
            i += 1;
            continue;
        }
        let v = a.get(i + 1).cloned().ok_or(format!("{} needs a value", a[i]))?;
        let num = |s: &str| s.parse::<i64>().map_err(|_| format!("{}: {s} is not a number", a[i]));
        match a[i].as_str() {
            "--fw" => o.fw = v,
            "--probe" => o.probe = v,
            "--words" => o.words = num(&v)? as u32,
            "--ppm-a" => o.ppm_a = num(&v)? as i32,
            "--ppm-b" => o.ppm_b = num(&v)? as i32,
            "--seed" => {
                let s = num(&v)? as u64;
                o.seeds = (s, s);
            }
            "--seeds" => {
                let (x, y) = v.split_once("..").ok_or("--seeds A..B")?;
                o.seeds = (num(x)? as u64, num(y)? as u64);
            }
            "--expect" => o.expect = match v.as_str() {
                "clean" => Expect::Clean,
                "errors" => Expect::Errors,
                "some" => Expect::Some,
                _ => return Err("--expect clean|errors|some".into()),
            },
            "--window-ps" => o.window_ps = Some(num(&v)? as u64),
            "--jitter-ps" => o.jitter_ps = Some(num(&v)? as u64),
            "--vco-hz" => o.vco_hz = num(&v)? as u64,
            "--skew-ps" => o.skew_ps = num(&v)? as u64,
            "--delay-ps" => o.delay_ps = Some(num(&v)? as u64),
            "--hz" => o.hz = num(&v)? as u64,
            "--delay-ns" => o.delay_ps = Some(num(&v)? as u64 * 1000),
            "--max-q" => o.max_q = num(&v)? as u64,
            "--vcd" => o.vcd = v,
            w => return Err(format!("unknown option {w}")),
        }
        i += 2;
    }
    if o.fw.is_empty() || o.probe.is_empty() {
        return Err("usage: probes --fw DIR --probe p1|p7|p8 [options]".into());
    }
    Ok(o)
}

fn read32(b: &mut Board, part: usize, addr: u32) -> u32 {
    b.chips[part].emu().expect("an RP2350 part").bus.read32(addr, 0)
}

fn write32(b: &mut Board, part: usize, addr: u32, v: u32) {
    b.chips[part].emu().expect("an RP2350 part").bus.write32(addr, v, 0);
}

/// Runs until every part in `parts` has written its result, or `limit_ps` passes.
fn run_to_results(b: &mut Board, parts: &[usize], limit_ps: u64, max_q: u64) -> Option<u64> {
    let step = 20_000_000; // 20 us of board time between checks
    let mut t = 0;
    while t < limit_ps {
        t += step;
        b.run(t, max_q);
        if parts.iter().all(|&p| read32(b, p, RESULT_ADDR) == RESULT_MAGIC) {
            return Some(t);
        }
    }
    None
}

struct P1Run {
    errors: u32,
    first_bad: u32,
    done_ps: Option<u64>,
    phases: (u64, u64),
}

fn p1(o: &Opts, image: &[u8], seed: u64, vcd: bool) -> P1Run {
    let mut b = Board::new();
    let a = b.add_rp2350_vectors("A", o.hz, image, 1);
    let r = b.add_rp2350_vectors("B", o.hz, image, 2);
    b.add_net("LINE", o.delay_ps.unwrap_or(10_000), (a, 0), &[(r, 0)]);
    b.set_sampling(r, o.window_ps.unwrap_or(0), o.jitter_ps.unwrap_or(0));
    b.seed_phases(seed);
    let (pa, pb) = (b.chips[a].phase_ps, b.chips[r].phase_ps);
    b.set_clock(a, o.ppm_a, pa);
    b.set_clock(r, o.ppm_b, pb);
    for p in [a, r] {
        write32(&mut b, p, PARAMS_ADDR, o.words);
    }
    // 50 clocks a bit, 32 bits a word, plus the sender's idle wait and margin.
    let bits = (o.words as u64 + 4) * 32;
    let limit = (bits * 50 + 40_000) * 1_000_000_000_000 / o.hz * 2;
    let done = run_to_results(&mut b, &[a, r], limit, o.max_q);
    if vcd && !o.vcd.is_empty() {
        let mut f = std::fs::File::create(&o.vcd).expect("vcd file");
        b.write_vcd(&mut f).expect("write vcd");
        println!("wrote {}", o.vcd);
    }
    P1Run {
        errors: read32(&mut b, r, RESULT_ADDR + 4),
        first_bad: read32(&mut b, r, RESULT_ADDR + 8),
        done_ps: done,
        phases: (pa, pb),
    }
}

fn main() {
    let o = match parse() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let ok = match o.probe.as_str() {
        "p1" => run_p1(&o),
        "p7" | "p8" => run_link(&o),
        p => {
            eprintln!("unknown probe {p}; built: p1, p7, p8");
            std::process::exit(2);
        }
    };
    println!("RESULT: {}", if ok { "PASS" } else { "FAIL" });
    std::process::exit(i32::from(!ok));
}

fn run_p1(o: &Opts) -> bool {
    let path = format!("{}/p1_uart.bin", o.fw);
    let image = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let bits = o.words as u64 * 32;
    let diff = (o.ppm_a - o.ppm_b).unsigned_abs() as u64;
    let slip = if diff == 0 { "never".into() } else { format!("{}", 25 * 1_000_000 / (50 * diff)) };
    println!(
        "probe p1: PIO UART burst, {} words, {} bits at 50 clocks a bit; A {:+} ppm, B {:+} ppm; half a bit slips after {} bits",
        o.words, bits, o.ppm_a, o.ppm_b, slip
    );
    let t0 = Instant::now();
    let mut all_ok = true;
    let mut clean = 0;
    let (s0, s1) = o.seeds;
    for seed in s0..=s1 {
        let r = p1(o, &image, seed, seed == s1);
        let Some(done) = r.done_ps else {
            println!("seed {seed}: no result, the receiver never finished");
            all_ok = false;
            continue;
        };
        let first = if r.first_bad == u32::MAX { "none".into() } else { format!("word {}, bit {}", r.first_bad, r.first_bad as u64 * 32) };
        println!(
            "seed {seed}: phases A {} ps B {} ps; {} bit errors, first bad {first}; done at {:.1} us",
            r.phases.0,
            r.phases.1,
            r.errors,
            done as f64 / 1e6
        );
        clean += usize::from(r.errors == 0);
        all_ok &= o.expect == Expect::Some || (r.errors == 0) == (o.expect == Expect::Clean);
    }
    let runs = (s1 - s0 + 1) as usize;
    finish("p1", o, all_ok, clean, runs, t0)
}

fn finish(name: &str, o: &Opts, all_ok: bool, clean: usize, runs: usize, t0: Instant) -> bool {
    let want = match o.expect {
        Expect::Clean => "all clean",
        Expect::Errors => "errors in every run",
        Expect::Some => "errors in some runs and others clean",
    };
    println!("{name}: {clean} of {runs} runs clean, expected {want}; host {:.2} s", t0.elapsed().as_secs_f64());
    all_ok && (o.expect != Expect::Some || (clean > 0 && clean < runs))
}

struct LinkRun {
    errors: u32,
    first_bad: u32,
    mask: u32,
    offset: u32,
    meta: u64,
    done_ps: Option<u64>,
    phases: (u64, u64),
}

/// One run of P7 or P8: part A sends on GP0 up, part B receives.
fn link(o: &Opts, image: &[u8], seed: u64, vcd: bool) -> LinkRun {
    let p8 = o.probe == "p8";
    let mut b = Board::new();
    let a = b.add_rp2350_vectors("A", o.hz, image, 1);
    let r = b.add_rp2350_vectors("B", o.hz, image, 2);
    let delay = o.delay_ps.unwrap_or(if p8 { 9_900 } else { 10_000 });
    let names: &[&str] = if p8 { &["DATA", "SYNC"] } else { &["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "STB"] };
    for (pin, name) in names.iter().enumerate() {
        b.add_net(name, delay, (a, pin as u8), &[(r, pin as u8)]);
    }
    if p8 {
        b.clock_group(&[(a, 0), (r, o.skew_ps)], o.ppm_a, o.vco_hz);
    }
    b.set_sampling(r, o.window_ps.unwrap_or(200), o.jitter_ps.unwrap_or(if p8 { 30 } else { 0 }));
    b.seed_phases(seed);
    let (pa, pb) = (b.chips[a].phase_ps, b.chips[r].phase_ps);
    if !p8 {
        b.set_clock(a, o.ppm_a, pa);
        b.set_clock(r, o.ppm_b, pb);
    }
    write32(&mut b, a, PARAMS_ADDR, o.words);
    write32(&mut b, r, PARAMS_ADDR, o.words);
    write32(&mut b, r, PARAMS_ADDR + 4, u32::from(o.untrained));
    // P7: 13 clocks a byte; P8: the sender builds 2-bit symbols, about 20 clocks each, then
    // sends one every 4 clocks; both with margin.
    let w = o.words as u64 + 300;
    let cycles = if p8 { w * 32 * 30 + 200_000 } else { w * 4 * 13 + 50_000 };
    let limit = cycles * 1_000_000_000_000 / o.hz * 2;
    let done = run_to_results(&mut b, &[a, r], limit, o.max_q);
    if vcd && !o.vcd.is_empty() {
        let mut f = std::fs::File::create(&o.vcd).expect("vcd file");
        b.write_vcd(&mut f).expect("write vcd");
        println!("wrote {}", o.vcd);
    }
    LinkRun {
        errors: read32(&mut b, r, RESULT_ADDR + 4),
        first_bad: read32(&mut b, r, RESULT_ADDR + 8),
        mask: read32(&mut b, r, RESULT_ADDR + 16),
        offset: read32(&mut b, r, RESULT_ADDR + 20),
        meta: b.chips[r].meta,
        done_ps: done,
        phases: (pa, pb),
    }
}

fn run_link(o: &Opts) -> bool {
    let p8 = o.probe == "p8";
    let file = if p8 { "p8_meso.bin" } else { "p7_strobe.bin" };
    let path = format!("{}/{file}", o.fw);
    let image = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let window = o.window_ps.unwrap_or(200);
    if p8 {
        println!(
            "probe p8: trained mesochronous link, {} words at 4 clocks a bit; one clock group at {:+} ppm, VCO {} Hz, receiver skew {} ps; window {window} ps, jitter {} ps; {}",
            o.words, o.ppm_a, o.vco_hz, o.skew_ps, o.jitter_ps.unwrap_or(30),
            if o.untrained { "untrained, offset 0" } else { "trained" }
        );
    } else {
        println!(
            "probe p7: strobe-signalled 8-bit link, {} words at 13 clocks a byte; A {:+} ppm, B {:+} ppm; window {window} ps",
            o.words, o.ppm_a, o.ppm_b
        );
    }
    let t0 = Instant::now();
    let (mut all_ok, mut clean) = (true, 0);
    let (s0, s1) = o.seeds;
    for seed in s0..=s1 {
        let r = link(o, &image, seed, seed == s1);
        let Some(done) = r.done_ps else {
            println!("seed {seed}: no result, a part never finished");
            all_ok = false;
            continue;
        };
        let first = if r.first_bad == u32::MAX { "none".into() } else { format!("word {}", r.first_bad) };
        let train = if p8 { format!("; clean offsets {:04b}, offset {}", r.mask, r.offset) } else { String::new() };
        println!(
            "seed {seed}: phases A {} ps B {} ps; {} bit errors, first bad {first}; {} input edges in the window{train}; done at {:.1} us",
            r.phases.0, r.phases.1, r.errors, r.meta, done as f64 / 1e6
        );
        if !p8 && window > 0 && r.meta == 0 {
            println!("seed {seed}: no input edge reached the sampling window, so the run proves nothing about it");
            all_ok = false;
        }
        clean += usize::from(r.errors == 0);
        all_ok &= o.expect == Expect::Some || (r.errors == 0) == (o.expect == Expect::Clean);
    }
    let runs = (s1 - s0 + 1) as usize;
    finish(&o.probe, o, all_ok, clean, runs, t0)
}
