//! picoem-board bus4: the §9.2 fixture, a host and up to four RP2350 workers on a shared
//! tri-state bus running task 1a, the correlation scan, or task 1b, the tile render.
//!
//! Usage: bus4 --fw DIR [--task corr|tile] [--workers 4] [--guard 8] [--idle-hold 1500]
//!             corr: [--t 256] [--k 4] [--l 32] [--blocks 160]
//!             tile: [--width 160] [--height 96] [--tw 16] [--th 8] [--m 4] [--maxit 32] [--tiles N] [--ppm PATH]
//!             [--fault none|stuck-d0|no-dma|drop-token|early-token] [--fault-worker 3] [--max-q 4096]
//!             [--ms 200] [--compare-q1] [--vcd PATH] [--json PATH] [--flow PATH] [--board PATH]
//!             [--trace W,FROM_NS,TO_NS] [--netlist PATH [--compare-code]]
//!
//! `--netlist` builds the board from a board netlist, `picoem_board::netlist`, which
//! xp5spicegui's `sheet_netlist.py` writes from the board's KiCad sheet, so the sheet is the
//! source of the run's parts and nets. The netlist's one `device` part is the host and its
//! `rp2350` parts are the workers, numbered 1 up in netlist order; `--workers` then follows the
//! netlist. The firmware and the host model use fixed GPIOs: D0 to D7 on GPIO0 to 7, STB on 8,
//! nBUSY on 9, the token in on 10 and out on 11, MARK0 to 3 on 12 to 15. The sheet decides which
//! net each of those pins is on, so a wiring mistake on the sheet is a wiring mistake in the run.
//! Without `--netlist` the board is the §9.2 fixture built in code. `--compare-code` runs that
//! fixture too, with as many workers as the netlist has, and requires the same edges on every
//! net of the same name, made by the parts of the same name, and the same faults.
//!
//! `--flow` writes the run's flow.json, HLD §8.1: the host's blocks from its own states, each
//! worker's from its MARK nets, compute, header, token and wait_block, which waits on STB and on
//! TOK_IN, since the token handler cuts a wait short. Each worker's PIO0 state machines add one
//! timeline each, `W1.rx`, `W1.tx` and `W1.tok`, from the emulator's PIO flow log, with a wait
//! per instruction they stalled on.
//! `--board` writes board.json for the xp5spicegui board view, `Board::board_json` version 2: each
//! part with its clock, its pins and nets, its GPIO setup and off-net pin logs and the count and
//! hash of its input edges, and for a worker its footprint, firmware and PIO programs; each net with
//! its drivers, readers, edges and the log of driver enables; the faults; and the paths of the run's
//! VCD, flow and report, relative to board.json when they sit beside it.
//! DIR holds `resident.bin`, `kernel_corr.bin`, `kernel_tile.bin` and `size.json` from
//! `fw/bus4/build.sh`. `--tiles N` keeps the first N tiles of the frame; `--ppm` writes the frame
//! as the workers returned it.
//!
//! The run passes when the outcome is the one the fault calls for:
//! - none: every item's result equals the host's reference, for corr also the planted template
//!   and lag, and the board saw no contention, no open-drain fault and no late edge.
//! - stuck-d0: after START the faulty worker drives D0 low from SIO, a pin set up wrong; the
//!   board must report contention on D0 naming that worker.
//! - no-dma: the faulty worker never arms DMA for its blocks; its receive FIFO must stall and the
//!   host must time out with blocks missing. The worker computes a slot DMA never filled and
//!   returns that garbage; those results are listed, not judged.
//! - drop-token: the host keeps the token on its second hold; the host must time out, and the run
//!   must end, not hang.
//! - early-token: the faulty worker, 255 for all, passes the token while the tail of a result is
//!   still leaving its send FIFO; the board must report contention on a D net naming it.
//!
//! `--trace` prints worker W's core 0 PC each nanosecond it changes between the two board times.
//! `--compare-q1` runs the same board again one cycle at a time and requires the same edges on
//! every net; use it with few blocks.
//! Prints key lines and RESULT: PASS or RESULT: FAIL; exits 1 on a failure.

use picoem_board::bus4::{Corr, Host, HostCfg, Task, Tiles, FAULT_EARLY_TOKEN, FAULT_NO_DMA, FAULT_STUCK_D0, PIN_MARK0};
use picoem_board::flow::{self, Block, Source};
use picoem_board::netlist::{NlNet, NlPart, Netlist};
use picoem_board::{Board, Fault, NetKind, Pull};
use std::time::Instant;

const HZ: u64 = 150_000_000;
/// The worker's PIO programs, for the names of their blocks in flow.json.
const PIO_SRC: [(&str, &str); 3] = [
    ("rx", include_str!("../../fw/bus4/rx.pio")),
    ("tx", include_str!("../../fw/bus4/tx.pio")),
    ("tok", include_str!("../../fw/bus4/tok.pio")),
];
const BUS_PS: u64 = 10_000;

struct Opts {
    fw: String,
    task: String,
    width: u32,
    height: u32,
    tw: u32,
    th: u32,
    m: u32,
    maxit: u32,
    tiles: Option<usize>,
    ppm: String,
    workers: u8,
    t: u32,
    k: u32,
    l: u32,
    blocks: u32,
    guard: u32,
    idle_hold: u32,
    fault: String,
    fault_worker: u32,
    max_q: u64,
    ms: u64,
    compare_q1: bool,
    compare_code: bool,
    vcd: String,
    json: String,
    flow: String,
    board: String,
    trace: Option<(usize, u64, u64)>,
    netlist: String,
}

fn make_task(o: &Opts) -> Box<dyn Task> {
    match o.task.as_str() {
        "corr" => Box::new(Corr::new(o.t, o.k, o.l, o.blocks, 0x5EED_1A)),
        "tile" => {
            let mut t = Tiles::new(o.width, o.height, o.tw, o.th, o.m, o.maxit, 0x5EED_1B);
            if let Some(n) = o.tiles {
                t.corners.truncate(n);
                t.expected.truncate(n);
                t.steps.truncate(n);
            }
            Box::new(t)
        }
        t => panic!("unknown task {t}"),
    }
}

/// The §9.2 fixture as a netlist: the host and the workers on the D bus, STB and nBUSY, a token
/// ring through every part and four MARK nets per worker.
fn code_netlist(workers: u8) -> Netlist {
    let mut names = vec!["H".to_string()];
    names.extend((1..=workers).map(|w| format!("W{w}")));
    let parts = names
        .iter()
        .enumerate()
        .map(|(k, n)| NlPart { name: n.clone(), kind: if k == 0 { "device" } else { "rp2350" }.into(), hz: HZ, reference: n.clone() })
        .collect();
    let all = |p: u8| names.iter().map(|n| (n.clone(), p)).collect::<Vec<_>>();
    let bus = |name: String, kind, p| NlNet { name, kind, delay_ps: BUS_PS, drivers: all(p), readers: all(p) };
    let mut nets: Vec<NlNet> = (0..8u8).map(|d| bus(format!("D{d}"), NetKind::TriState(Pull::Up), d)).collect();
    nets.push(bus("STB".into(), NetKind::TriState(Pull::Down), 8));
    nets.push(bus("nBUSY".into(), NetKind::OpenDrain, 9));
    for k in 0..names.len() {
        let to = names[(k + 1) % names.len()].clone();
        nets.push(NlNet { name: format!("TOK{k}"), kind: NetKind::PushPull, delay_ps: BUS_PS, drivers: vec![(names[k].clone(), 11)], readers: vec![(to, 10)] });
    }
    for w in &names[1..] {
        for m in 0..4u8 {
            nets.push(NlNet { name: format!("{w}_MARK{m}"), kind: NetKind::PushPull, delay_ps: BUS_PS, drivers: vec![(w.clone(), PIN_MARK0 + m)], readers: vec![] });
        }
    }
    Netlist { source: "bus4 fixture code".into(), parts, nets }
}

/// The netlist's host and workers on a board, the host first, then its nets.
fn build(o: &Opts, nl: &Netlist, resident: &[u8], kernel: &[u8]) -> Board {
    let (faults, drop) = match o.fault.as_str() {
        "none" => (0, None),
        "stuck-d0" => (FAULT_STUCK_D0, None),
        "no-dma" => (FAULT_NO_DMA, None),
        "drop-token" => (0, Some(2)),
        "early-token" => (FAULT_EARLY_TOKEN, None),
        f => panic!("unknown fault {f}"),
    };
    let task = make_task(o);
    let cfg = HostCfg {
        workers: o.workers,
        guard: o.guard,
        idle_hold: o.idle_hold,
        arm_latency: 20,
        startup: 4_500,
        timeout: 3_000_000,
        faults,
        fault_id: o.fault_worker,
        drop_token_at: drop,
        kernel: kernel.to_vec(),
    };
    let mut b = Board::new();
    let host = nl.parts_of("device").next().expect("netlist host");
    b.add_device(&host.name, host.hz, Box::new(Host::new(cfg, task)));
    for (k, w) in nl.parts_of("rp2350").enumerate() {
        b.add_rp2350_vectors(&w.name, w.hz, resident, k as u32 + 1);
    }
    nl.add_nets(&mut b).unwrap_or_else(|e| panic!("netlist {}: {e}", o.netlist));
    b
}

/// `path` as board.json should name it: its file name when it sits beside board.json.
fn beside(board: &str, path: &str) -> String {
    let dir = |p: &str| std::path::Path::new(p).parent().map(|d| d.to_path_buf()).unwrap_or_default();
    if !path.is_empty() && dir(board) == dir(path) {
        std::path::Path::new(path).file_name().map_or(path.to_string(), |f| f.to_string_lossy().into_owned())
    } else {
        path.to_string()
    }
}

/// board.json: the board's own description plus what bus4 knows about each part.
fn board_json(o: &Opts, nl: &Netlist, b: &Board, end_ps: u64, size: &str) -> String {
    let mut extra = vec![format!("\"footprint\": \"host\", \"role\": \"bus host, a Rust model\"")];
    let mut pio = Vec::new();
    let mut offset = 0usize;
    for (sm, (name, src)) in PIO_SRC.iter().enumerate() {
        let n = flow::pio_program(src).len();
        pio.push(format!("{{\"block\": 0, \"sm\": {sm}, \"program\": \"{name}\", \"offset\": {offset}, \"length\": {n}}}"));
        offset += n;
    }
    for _ in 1..=o.workers as usize {
        let w = extra.len();
        extra.push(format!(
            "\"footprint\": \"pico2\", \"role\": \"worker {w}\", \"image\": \"resident.bin\", \"kernel\": \"kernel_{}.bin\", \"pio\": [{}]",
            o.task, pio.join(", ")));
    }
    let size = if size.trim().is_empty() { "null" } else { size.trim() };
    let top = format!(
        "\"fixture\": \"bus4\", \"task\": \"{}\", \"fault\": \"{}\", \"netlist\": \"{}\", \"source\": \"{}\", \"vcd\": \"{}\", \"flow\": \"{}\", \"report\": \"{}\", \"size\": {size}",
        o.task, o.fault, beside(&o.board, &o.netlist), nl.source.replace('\\', "/").replace('"', "'"), beside(&o.board, &o.vcd), beside(&o.board, &o.flow), beside(&o.board, &o.json));
    b.board_json(end_ps, &extra, &top)
}

fn host(b: &Board) -> &Host {
    b.chips[0].device().and_then(|d| d.as_any().downcast_ref::<Host>()).expect("host")
}

fn main() {
    let mut o = Opts {
        fw: String::new(),
        task: "corr".into(),
        width: 160,
        height: 96,
        tw: 16,
        th: 8,
        m: 4,
        maxit: 32,
        tiles: None,
        ppm: String::new(),
        workers: 4,
        t: 256,
        k: 4,
        l: 32,
        blocks: 160,
        guard: 8,
        idle_hold: 1500,
        fault: "none".into(),
        fault_worker: 3,
        max_q: 4096,
        ms: 200,
        compare_q1: false,
        compare_code: false,
        vcd: String::new(),
        json: String::new(),
        flow: String::new(),
        board: String::new(),
        trace: None,
        netlist: String::new(),
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        let mut step = 2;
        match args[i].as_str() {
            "--fw" => o.fw = v,
            "--task" => o.task = v,
            "--width" => o.width = v.parse().expect("--width"),
            "--height" => o.height = v.parse().expect("--height"),
            "--tw" => o.tw = v.parse().expect("--tw"),
            "--th" => o.th = v.parse().expect("--th"),
            "--m" => o.m = v.parse().expect("--m"),
            "--maxit" => o.maxit = v.parse().expect("--maxit"),
            "--tiles" => o.tiles = Some(v.parse().expect("--tiles")),
            "--ppm" => o.ppm = v,
            "--workers" => o.workers = v.parse().expect("--workers"),
            "--t" => o.t = v.parse().expect("--t"),
            "--k" => o.k = v.parse().expect("--k"),
            "--l" => o.l = v.parse().expect("--l"),
            "--blocks" => o.blocks = v.parse().expect("--blocks"),
            "--guard" => o.guard = v.parse().expect("--guard"),
            "--idle-hold" => o.idle_hold = v.parse().expect("--idle-hold"),
            "--fault" => o.fault = v,
            "--fault-worker" => o.fault_worker = v.parse().expect("--fault-worker"),
            "--max-q" => o.max_q = v.parse().expect("--max-q"),
            "--ms" => o.ms = v.parse().expect("--ms"),
            "--vcd" => o.vcd = v,
            "--json" => o.json = v,
            "--flow" => o.flow = v,
            "--board" => o.board = v,
            "--netlist" => o.netlist = v,
            "--trace" => {
                let p: Vec<u64> = v.split(',').map(|x| x.parse().expect("--trace W,FROM_NS,TO_NS")).collect();
                o.trace = Some((p[0] as usize, p[1], p[2]));
            }
            "--compare-q1" => {
                o.compare_q1 = true;
                step = 1;
            }
            "--compare-code" => {
                o.compare_code = true;
                step = 1;
            }
            a => panic!("unknown argument {a}"),
        }
        i += step;
    }
    let nl = if o.netlist.is_empty() {
        code_netlist(o.workers)
    } else {
        let text = std::fs::read_to_string(&o.netlist).unwrap_or_else(|e| panic!("{}: {e}", o.netlist));
        let nl = Netlist::parse(&text).unwrap_or_else(|e| panic!("{}: {e}", o.netlist));
        assert_eq!(nl.parts_of("device").count(), 1, "{}: one device part, the host", o.netlist);
        o.workers = nl.parts_of("rp2350").count() as u8;
        println!("key: netlist {} from {}: {} parts, {} nets", o.netlist, nl.source, nl.parts.len(), nl.nets.len());
        nl
    };
    assert!((1..=4).contains(&o.workers), "--workers 1 to 4");
    let read = |f: &str| std::fs::read(format!("{}/{f}", o.fw)).unwrap_or_else(|e| panic!("{}/{f}: {e}", o.fw));
    let (resident, kernel) = (read("resident.bin"), read(&format!("kernel_{}.bin", o.task)));
    let size = String::from_utf8(read("size.json")).unwrap_or_default();
    let end = o.ms * 1_000_000_000;

    let mut b = build(&o, &nl, &resident, &kernel);
    // the nets the report and the flow read, found by the pins they join, so they follow the sheet
    let net = |b: &Board, part: usize, gpio: u8| b.net_at(part, gpio);
    let name = |b: &Board, id: usize| b.chips.get(id).map_or(format!("worker {id}"), |c| c.name.clone());
    let hz = b.chips[0].hz;
    if !o.flow.is_empty() {
        for w in 1..=o.workers as usize {
            b.chips[w].emu().expect("worker").pio_flow_log_enable();
        }
    }
    let t0 = Instant::now();
    if let Some((w, from, to)) = o.trace {
        b.run(from * 1000, o.max_q);
        let mut t = from * 1000;
        let mut last = 0;
        while t < to * 1000 {
            t += 1000;
            b.run(t, o.max_q);
            let e = b.chips[w].emu().expect("worker");
            let pc = e.core_mut(0).regs.pc();
            if pc != last {
                println!("trace: {:.3} us W{w} pc {pc:#010x} cycles {}", t as f64 / 1e6, e.clock.cycles);
                last = pc;
            }
        }
    }
    b.run(end, o.max_q);
    let host_s = t0.elapsed().as_secs_f64();
    if !o.flow.is_empty() {
        let end_ps = b.chips[0].now_ps();
        let mut sources = vec![Source::Device { part: 0 }];
        for w in 1..=o.workers as usize {
            let names = ["compute", "header", "token"];
            let mut blocks: Vec<(usize, Block)> =
                names.iter().enumerate().filter_map(|(m, n)| net(&b, w, PIN_MARK0 + m as u8).map(|k| (k, Block::work(n)))).collect();
            // STB brings the block; the token in starts the token handler inside the wait.
            let wake: Vec<usize> = [8u8, 10].iter().filter_map(|&g| net(&b, w, g)).collect();
            if let Some(k) = net(&b, w, PIN_MARK0 + 3) {
                blocks.push((k, Block::wait("wait_block", &wake)));
            }
            if blocks.len() < 4 {
                println!("key: flow: {} has {} of its 4 MARK pins on nets", name(&b, w), blocks.len());
            }
            sources.push(Source::Marks { part: w, blocks, min_gap_ps: 200_000 });
        }
        // PIO0 programs as resident.c loads them: rx, tx and tok back to back from 0, SM 0 to 2.
        let mut offset = 0u8;
        for (sm, (name, src)) in PIO_SRC.iter().enumerate() {
            let program = flow::pio_program(src);
            for w in 0..o.workers as usize {
                sources.push(Source::Pio { part: w + 1, name: name.to_string(), block: 0, sm: sm as u8, offset, program: program.clone() });
            }
            offset += program.len() as u8;
        }
        let tl = flow::timelines(&mut b, &sources);
        std::fs::write(&o.flow, flow::json(&b, &tl, end_ps)).expect("flow write");
        for l in flow::summary(&b, &tl, end_ps, 12) {
            println!("key: flow: {l}");
        }
        println!("flow: {}", o.flow);
    }
    let mut stalls = Vec::new();
    for c in b.chips.iter_mut().skip(1) {
        let name = c.name.clone();
        if let Some(e) = c.emu() {
            let fd = e.bus.pio[0].read32(0x008);
            if fd & 0x1 != 0 {
                stalls.push(name);
            }
        }
    }

    let h = host(&b);
    let sim_ps = b.chips[0].now_ps();
    let sim_ms = sim_ps as f64 / 1e9;

    let mut fails = Vec::new();
    let mut bad = Vec::new();
    let mut wrong = 0;
    let n_items = h.task.items();
    let mut seen = vec![false; n_items];
    let mut turn = Vec::new();
    for g in &h.results {
        let k = g.item as usize;
        if k >= n_items {
            bad.push(format!("{} returned item {k}, which does not exist", name(&b, g.worker as usize)));
            continue;
        }
        if seen[k] {
            bad.push(format!("item {k} returned twice"));
        }
        seen[k] = true;
        if let Some(s) = h.sent_at[k] {
            turn.push(g.at.saturating_sub(s));
        }
        if let Err(e) = h.task.check(k, &g.out) {
            wrong += 1;
            if wrong <= 4 {
                bad.push(format!("item {k} from {}: {e}", name(&b, g.worker as usize)));
            }
        }
    }
    let missing: Vec<usize> = (0..seen.len()).filter(|&k| !seen[k]).collect();
    let contention = b.faults.iter().filter(|f| matches!(f, Fault::Contention { .. })).count();
    let other: Vec<&Fault> = b.faults.iter().filter(|f| !matches!(f, Fault::Contention { .. })).collect();
    println!("key: task {}, results {} of {n_items}, wrong {wrong}, missing {}, host timed out {}", h.task.name(), h.results.len(), missing.len(), h.timed_out);
    println!("key: faults: contention {contention}, other {}", other.len());
    for f in b.faults.iter().take(6) {
        println!("  fault: {f:?}");
    }
    println!("key: rx fifo stall on {stalls:?}");
    let (d0_net, stb_net) = (net(&b, 0, 0).expect("host GPIO0 on a net"), net(&b, 0, 8).expect("host GPIO8 on a net"));
    let d0 = &b.nets[d0_net].stats;
    let stb = &b.nets[stb_net].stats;
    println!("key: bus: {} driven {:.1}% of {:.3} ms, handovers {}, min handover gap {} ps; {} min gap {} ps",
             b.nets[d0_net].name, 100.0 * d0.driven_ps as f64 / sim_ps.max(1) as f64, sim_ms, d0.handovers,
             d0.min_gap_ps.map_or("none".into(), |g| g.to_string()), b.nets[stb_net].name, stb.min_gap_ps.map_or("none".into(), |g| g.to_string()));
    println!("key: host sent {} packets, {} bytes, {:.1} MB/s over the run; finished at {}",
             h.packets_sent, h.bytes_sent, h.bytes_sent as f64 / (sim_ps.max(1) as f64 / 1e12) / 1e6,
             h.finished_at.map_or("never".into(), |c| format!("{:.3} ms", c as f64 / hz as f64 * 1e3)));
    let mut per = Vec::new();
    let mut compute_ps = 0u64;
    for w in 1..=o.workers as usize {
        let mark = |m: usize| net(&b, w, PIN_MARK0 + m as u8);
        let pc = |m: usize| mark(m).map_or(0.0, |k| 100.0 * b.high_ps(k, sim_ps) as f64 / sim_ps.max(1) as f64);
        let n = h.results.iter().filter(|r| r.worker == w as u32).count();
        let rest = 100.0 - pc(0) - pc(1) - pc(2) - pc(3);
        println!("key: {}: {n} items, compute {:.1}%, header service {:.1}%, token {:.1}%, waiting for a block {:.1}%, other {rest:.1}%",
                 name(&b, w), pc(0), pc(1), pc(2), pc(3));
        compute_ps += mark(0).map_or(0, |k| b.high_ps(k, sim_ps));
        per.push(format!("{{\"worker\": {w}, \"items\": {n}, \"compute_pct\": {:.2}, \"header_pct\": {:.2}, \"token_pct\": {:.2}, \"wait_pct\": {:.2}}}",
                         pc(0), pc(1), pc(2), pc(3)));
    }
    let quanta: u64 = b.chips.iter().map(|c| c.quanta).sum();
    // The work pattern: what one item costs on the bus each way and on a worker.
    let item_in = 8 + 4 + h.task.item(0).len();
    let item_out = 8 + 4 + h.task.out_len(0);
    let done = h.results.len().max(1) as f64;
    let compute_cyc = compute_ps as f64 / done * hz as f64 / 1e12;
    let bus_cyc = 6.0 * (item_in + item_out) as f64;
    turn.sort_unstable();
    let us = |c: u64| c as f64 / hz as f64 * 1e6;
    let (t_mean, t_max) = if turn.is_empty() { (0.0, 0.0) } else { (us(turn.iter().sum::<u64>()) / turn.len() as f64, us(*turn.last().unwrap())) };
    let t_p90 = turn.get(turn.len() * 9 / 10).map_or(0.0, |&c| us(c));
    println!("key: pattern: {item_in} bytes in and {item_out} out per item, {compute_cyc:.0} compute cycles per item, \
              compute to bus {:.1} to 1", compute_cyc / bus_cyc);
    println!("key: turnaround from item sent to result received: mean {t_mean:.1} us, p90 {t_p90:.1} us, max {t_max:.1} us");
    println!("key: workers sent {} bytes, {:.2} MB/s; items {:.0} per simulated second",
             h.bytes_in, h.bytes_in as f64 / (sim_ps.max(1) as f64 / 1e12) / 1e6, h.results.len() as f64 / (sim_ps.max(1) as f64 / 1e12));
    let mut cost = String::new();
    if let Some(t) = h.task.as_any().downcast_ref::<Tiles>() {
        let (lo, hi) = (t.steps.iter().min().copied().unwrap_or(0), t.steps.iter().max().copied().unwrap_or(0));
        let mean = t.steps.iter().sum::<u64>() as f64 / t.steps.len().max(1) as f64;
        println!("key: tile cost: particle steps per tile min {lo}, mean {mean:.0}, max {hi}");
        cost = format!(", \"tile_steps\": {{\"min\": {lo}, \"mean\": {mean:.1}, \"max\": {hi}}}");
        if !o.ppm.is_empty() {
            let mut tiles = vec![None; t.items()];
            for g in &h.results {
                if let Some(slot) = tiles.get_mut(g.item as usize) {
                    *slot = Some(g.out.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<u16>>());
                }
            }
            std::fs::write(&o.ppm, t.ppm(&tiles)).expect("ppm write");
            println!("ppm: {}", o.ppm);
        }
    }
    println!("key: size {}", size.trim());
    println!("key: host {host_s:.2} s for {sim_ms:.3} ms simulated, {:.1} s per simulated ms, {quanta} quanta",
             host_s / sim_ms.max(1e-9));

    match o.fault.as_str() {
        "none" => {
            fails.append(&mut bad);
            if !missing.is_empty() {
                fails.push(format!("{} blocks missing, first {:?}", missing.len(), &missing[..missing.len().min(8)]));
            }
            if h.timed_out {
                fails.push("host timed out".into());
            }
            if contention > 0 {
                fails.push(format!("{contention} contention faults"));
            }
            for f in &other {
                fails.push(format!("{f:?}"));
            }
            for s in &h.stray {
                fails.push(format!("stray {s}"));
            }
        }
        "stuck-d0" => {
            let w = name(&b, o.fault_worker as usize);
            let d0 = &b.nets[d0_net].name;
            let hit = b.faults.iter().any(|f| matches!(f, Fault::Contention { net, drivers, .. } if net == d0 && drivers.contains(&w)));
            if !hit {
                fails.push(format!("{w} driving {d0} not caught: no contention on {d0} naming it"));
            }
        }
        "no-dma" => {
            let w = name(&b, o.fault_worker as usize);
            if !stalls.contains(&w) {
                fails.push(format!("{w} receive FIFO did not stall"));
            }
            if !h.timed_out {
                fails.push("host did not time out".into());
            }
            if missing.is_empty() {
                fails.push("no block missing".into());
            }
        }
        "early-token" => {
            let named = |d: &Vec<String>| (1..=o.workers as u32).any(|w| (o.fault_worker == 255 || o.fault_worker == w) && d.contains(&name(&b, w as usize)));
            let data: Vec<&str> = (0..8u8).filter_map(|g| net(&b, 0, g)).map(|k| b.nets[k].name.as_str()).collect();
            let hit = b.faults.iter().any(|f| matches!(f, Fault::Contention { net, drivers, .. } if data.contains(&net.as_str()) && named(drivers)));
            if !hit {
                fails.push("early token not caught: no contention on a data net naming the faulty worker".into());
            }
        }
        "drop-token" => {
            if !h.timed_out {
                fails.push("host did not time out on the dropped token".into());
            }
        }
        _ => {}
    }

    if o.compare_q1 {
        let mut r = build(&o, &nl, &resident, &kernel);
        let t1 = Instant::now();
        r.run(end, 1);
        let r_s = t1.elapsed().as_secs_f64();
        let mut same = true;
        for (n, m) in b.nets.iter().zip(&r.nets) {
            if n.edge_by != m.edge_by {
                same = false;
                fails.push(format!("net {}: lockstep and quantum 1 name different drivers for its edges", n.name));
            }
            if n.vcd != m.vcd {
                same = false;
                let first = n.vcd.iter().zip(&m.vcd).position(|(x, y)| x != y).unwrap_or(n.vcd.len().min(m.vcd.len()));
                fails.push(format!("net {}: lockstep and quantum 1 differ from change {first}: {:?} against {:?}", n.name,
                                   n.vcd.get(first), m.vcd.get(first)));
            }
        }
        if b.faults != r.faults {
            same = false;
            fails.push(format!("faults differ: {} against {}", b.faults.len(), r.faults.len()));
        }
        println!("key: quantum 1 reference: same {same}, {r_s:.2} s host");
    }

    if o.compare_code {
        let mut r = build(&o, &code_netlist(o.workers), &resident, &kernel);
        r.run(end, o.max_q);
        let mut same = b.nets.len() == r.nets.len();
        if !same {
            fails.push(format!("the sheet has {} nets, the fixture code {}", b.nets.len(), r.nets.len()));
        }
        let made = |bd: &Board, n: &picoem_board::Net| -> Vec<(u64, bool, String)> {
            n.edges.iter().zip(&n.edge_by).map(|(&(t, l), &by)| (t, l, bd.chips[by].name.clone())).collect()
        };
        for n in &b.nets {
            match r.nets.iter().find(|m| m.name == n.name) {
                None => {
                    same = false;
                    fails.push(format!("net {} is on the sheet, not in the fixture code", n.name));
                }
                Some(m) => {
                    let (x, y) = (made(&b, n), made(&r, m));
                    if x != y || n.kind != m.kind {
                        same = false;
                        let first = x.iter().zip(&y).position(|(p, q)| p != q).unwrap_or(x.len().min(y.len()));
                        fails.push(format!("net {}: the sheet and the fixture code differ from edge {first}: {:?} against {:?}",
                                           n.name, x.get(first), y.get(first)));
                    }
                }
            }
        }
        // a contention names its drivers in net order, and the sheet may list a net's pins in another
        let norm = |f: &[Fault]| -> Vec<Fault> {
            f.iter()
                .map(|f| match f {
                    Fault::Contention { net, t_ps, drivers } => {
                        let mut d = drivers.clone();
                        d.sort();
                        Fault::Contention { net: net.clone(), t_ps: *t_ps, drivers: d }
                    }
                    f => f.clone(),
                })
                .collect()
        };
        if norm(&b.faults) != norm(&r.faults) {
            same = false;
            fails.push(format!("faults differ: {} on the sheet's board against {} in the fixture code", b.faults.len(), r.faults.len()));
        }
        let edges: usize = b.nets.iter().map(|n| n.edges.len()).sum();
        println!("key: fixture code reference: same {same}, {} nets, {edges} edges", b.nets.len());
    }

    if !o.vcd.is_empty() {
        let mut f = std::fs::File::create(&o.vcd).expect("vcd file");
        b.write_vcd(&mut f).expect("vcd write");
        println!("vcd: {}", o.vcd);
    }
    if !o.json.is_empty() {
        let args = h.task.args();
        let j = format!(
            "{{\"task\": \"{}\", \"args\": [{}, {}, {}, {}], \"fault\": \"{}\", \"workers\": {}, \"items\": {n_items}, \"results\": {}, \
             \"wrong\": {wrong}, \"missing\": {}, \"timed_out\": {}, \"contention\": {contention}, \"sim_ms\": {sim_ms:.4}, \
             \"finished_ms\": {}, \"host_s\": {host_s:.3}, \"bus_driven_pct\": {:.2}, \"handovers\": {}, \"min_gap_ps\": {}, \
             \"host_bytes\": {}, \"worker_bytes\": {}, \"item_in_bytes\": {item_in}, \"item_out_bytes\": {item_out}, \
             \"compute_cycles_per_item\": {compute_cyc:.0}, \"turnaround_us\": {{\"mean\": {t_mean:.2}, \"p90\": {t_p90:.2}, \"max\": {t_max:.2}}}{cost}, \
             \"size\": {}, \"per_worker\": [{}]}}\n",
            h.task.name(), args[0], args[1], args[2], args[3], o.fault, o.workers, h.results.len(), missing.len(), h.timed_out,
            h.finished_at.map_or("null".into(), |c| format!("{:.4}", c as f64 / hz as f64 * 1e3)),
            100.0 * d0.driven_ps as f64 / sim_ps.max(1) as f64, d0.handovers,
            d0.min_gap_ps.map_or("null".into(), |g| g.to_string()), h.bytes_sent, h.bytes_in,
            if size.trim().is_empty() { "null" } else { size.trim() }, per.join(", "));
        std::fs::write(&o.json, j).expect("json write");
        println!("json: {}", o.json);
    }
    if !o.board.is_empty() {
        std::fs::write(&o.board, board_json(&o, &nl, &b, sim_ps, &size)).expect("board write");
        println!("board: {}", o.board);
    }
    for f in &bad {
        println!("  expected with fault {}: {f}", o.fault);
    }
    for f in &fails {
        println!("  {f}");
    }
    println!("RESULT: {}", if fails.is_empty() { "PASS" } else { "FAIL" });
    std::process::exit(if fails.is_empty() { 0 } else { 1 });
}
