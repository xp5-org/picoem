//! picoem-board: stage 0 scenario, two RP2350s playing ping-pong over two delayed nets.
//!
//! Chip A drives PING to chip B's GPIO0 from its GPIO1, chip B drives PONG back the same way.
//! Both run fw/pingpong.bin; A sends the first ping. The run is done twice: in lockstep with the
//! quantum capped at --max-q, and cycle by cycle as the reference. The edges of both nets must be
//! identical, no edge may reach a chip late, and the round trip must be steady.
//!
//! With one clock for both chips the round trip must be steady, to 1 ps of rounding cycles to
//! picoseconds. With two clocks B samples on its own grid, so the round trip beats between a few
//! values; that spread is reported, not judged.
//!
//! Usage: picoem-board [--us 200] [--delay-ns 100] [--hz 150000000] [--hz-b HZ] [--max-q 4096] [--vcd PATH]
//! --hz-b gives chip B its own clock; the default is --hz.
//! Prints key lines and RESULT: PASS or RESULT: FAIL; exits 1 on a failure.

use picoem_board::Board;
use std::time::Instant;

const FW: &[u8] = include_bytes!("../fw/pingpong.bin");

fn build(hz: u64, hz_b: u64, delay_ps: u64) -> Board {
    let mut b = Board::new();
    let a = b.add_rp2350_sram("A", hz, FW, 1);
    let c = b.add_rp2350_sram("B", hz_b, FW, 0);
    b.add_net("PING", delay_ps, (a, 1), &[(c, 0)]);
    b.add_net("PONG", delay_ps, (c, 1), &[(a, 0)]);
    b
}

fn main() {
    let mut us = 200u64;
    let mut delay_ns = 100u64;
    let mut hz = 150_000_000u64;
    let mut hz_b = 0u64;
    let mut max_q = 4096u64;
    let mut vcd = String::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--us" => us = v.parse().expect("--us"),
            "--delay-ns" => delay_ns = v.parse().expect("--delay-ns"),
            "--hz" => hz = v.parse().expect("--hz"),
            "--hz-b" => hz_b = v.parse().expect("--hz-b"),
            "--max-q" => max_q = v.parse().expect("--max-q"),
            "--vcd" => vcd = v,
            "-h" | "--help" => {
                println!("picoem-board [--us 200] [--delay-ns 100] [--hz 150000000] [--hz-b HZ] [--max-q 4096] [--vcd PATH]");
                return;
            }
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    if hz_b == 0 {
        hz_b = hz;
    }
    let end = us * 1_000_000;
    let delay_ps = delay_ns * 1000;

    let mut lock = build(hz, hz_b, delay_ps);
    let t0 = Instant::now();
    lock.run(end, max_q);
    let lock_s = t0.elapsed().as_secs_f64();

    let mut refb = build(hz, hz_b, delay_ps);
    let t0 = Instant::now();
    refb.run(end, 1);
    let ref_s = t0.elapsed().as_secs_f64();

    let mut fails = Vec::new();
    for (n, r) in lock.nets.iter().zip(&refb.nets) {
        println!("key: net {} edges {}", n.name, n.edges.len());
        if n.edges != r.edges {
            let first = n.edges.iter().zip(&r.edges).position(|(x, y)| x != y).unwrap_or(n.edges.len().min(r.edges.len()));
            fails.push(format!("net {}: lockstep and reference differ from edge {first}: {:?} against {:?}", n.name,
                               n.edges.get(first), r.edges.get(first)));
        }
        if n.edges.len() < 4 {
            fails.push(format!("net {}: only {} edges, the ping-pong did not run", n.name, n.edges.len()));
        }
    }
    for f in lock.faults.iter().chain(&refb.faults) {
        fails.push(format!("{f:?}"));
    }
    let ping = &lock.nets[0].edges;
    let rt: Vec<u64> = ping.windows(2).map(|w| w[1].0 - w[0].0).collect();
    if let (Some(mn), Some(mx)) = (rt.iter().min(), rt.iter().max()) {
        let tail = &rt[rt.len().min(2)..];
        let steady = tail.windows(2).all(|w| w[0].abs_diff(w[1]) <= 1);
        let mut kinds: Vec<u64> = tail.iter().map(|v| v / 10 * 10).collect();
        kinds.sort();
        kinds.dedup();
        println!("key: round trip ps min {mn} max {mx} steady {steady}, {} distinct after the first two", kinds.len());
        let pong0 = lock.nets[1].edges.first().map(|e| e.0).unwrap_or(0);
        println!("key: first ping at {} ps, first pong at {pong0} ps, B answered {} ps after the ping arrived",
                 ping[0].0, pong0.saturating_sub(ping[0].0 + delay_ps));
        if hz == hz_b && !steady {
            fails.push(format!("round trip not steady after the first two: {:?}", &rt[..rt.len().min(8)]));
        }
    }
    let cyc = |b: &Board| b.chips.iter().map(|c| c.cycles()).sum::<u64>();
    let q = |b: &Board| b.chips.iter().map(|c| c.quanta).sum::<u64>();
    println!("lockstep: {} quanta for {} chip cycles, {:.3} s host; reference: {} quanta, {:.3} s host; speedup {:.1}x",
             q(&lock), cyc(&lock), lock_s, q(&refb), ref_s, ref_s / lock_s.max(1e-9));
    if !vcd.is_empty() {
        let mut f = std::fs::File::create(&vcd).expect("vcd file");
        lock.write_vcd(&mut f).expect("vcd write");
        println!("vcd: {vcd}");
    }
    for f in &fails {
        println!("  {f}");
    }
    println!("RESULT: {}", if fails.is_empty() { "PASS" } else { "FAIL" });
    std::process::exit(if fails.is_empty() { 0 } else { 1 });
}
