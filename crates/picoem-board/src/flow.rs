//! Flow recorder: what each part of a board was doing, as logical blocks, and what ended each
//! wait. HLD §8.1; the output is `flow.json`.
//!
//! A block is a named thing a part does, such as computing or waiting for a block of data. Every
//! part has one timeline of blocks, from one source:
//! - [`Source::Marks`]: nets the part drives, one per block, high while the part is in it. At
//!   most one may be high at a time; with none high the part is in block `other`. Firmware
//!   drops one mark a few cycles before it raises the next, so a gap with no mark shorter than
//!   `min_gap_ps` belongs to the block after it.
//! - [`Source::Device`]: the states a [`crate::Device`] reports through `states` and
//!   `take_states`.
//! - [`Source::Pio`]: one PIO state machine of an RP2350 part, from the emulator's PIO flow log.
//!   Its blocks are `off`, `run`, and one wait per instruction it stalled on, named by the
//!   nearest label above it in the `.pio` source and the instruction. A `wait gpio` stall wakes
//!   on the net that drives that pin into the part; a FIFO or IRQ stall ends inside the part.
//!
//! A timeline that is not the first for its part is named `part.name`, such as `W1.rx`.
//!
//! A block that lists wake nets is a wait. For every instance of a wait, its cause is the last
//! edge on a wake net that reached the part inside the instance, at the edge's time plus the net
//! delay. The cause names the net, the part that made the edge, from `Net::edge_by`, and the block
//! that part was in at that time, so waits chain across parts. An instance that no wake edge
//! reached ended inside the part, such as on its own DMA finishing, and has cause `internal`,
//! null in the JSON.

use crate::Board;
use std::collections::BTreeMap;
use std::fmt::Write;

/// A block as the recorder sees it: its name, whether it is a wait and, for a wait, the nets
/// whose edges can end it. A wait with no wake nets always ends inside the part.
#[derive(Debug, Clone)]
pub struct Block {
    pub name: String,
    pub is_wait: bool,
    pub wake: Vec<usize>,
}

impl Block {
    pub fn work(name: &str) -> Block {
        Block { name: name.to_string(), is_wait: false, wake: Vec::new() }
    }

    pub fn wait(name: &str, wake: &[usize]) -> Block {
        Block { name: name.to_string(), is_wait: true, wake: wake.to_vec() }
    }
}

/// One instruction of a PIO program as written: the label it falls under, its text without
/// side-set and delay, and the GPIO it waits on for a `wait gpio`.
#[derive(Debug, Clone)]
pub struct PioInsn {
    pub label: String,
    pub text: String,
    pub wait_gpio: Option<u8>,
}

/// The instructions of a `.pio` source holding one program, in program order. Labels without an
/// instruction before them take the program name.
pub fn pio_program(src: &str) -> Vec<PioInsn> {
    let mut label = String::new();
    let mut v = Vec::new();
    for line in src.lines() {
        let mut l = line.split(';').next().unwrap_or("").trim();
        if let Some(name) = l.strip_prefix(".program") {
            label = name.trim().to_string();
            continue;
        }
        if l.is_empty() || l.starts_with('.') {
            continue;
        }
        if let Some(k) = l.find(':') {
            label = l[..k].trim().trim_start_matches("public").trim().to_string();
            l = l[k + 1..].trim();
            if l.is_empty() {
                continue;
            }
        }
        let text = l.split(" side ").next().unwrap_or(l).split('[').next().unwrap_or(l);
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let w: Vec<&str> = text.split([' ', ',']).filter(|t| !t.is_empty()).collect();
        let wait_gpio = match w.as_slice() {
            ["wait", _, "gpio", p, ..] => p.parse().ok(),
            _ => None,
        };
        v.push(PioInsn { label: label.clone(), text, wait_gpio });
    }
    v
}

pub enum Source {
    /// Part `part` is in `blocks[k].1` while net `blocks[k].0` is high.
    Marks { part: usize, blocks: Vec<(usize, Block)>, min_gap_ps: u64 },
    /// Part `part` is a device that reports its own states.
    Device { part: usize },
    /// State machine `sm` of PIO block `block` on RP2350 part `part`, running `program` loaded at
    /// instruction offset `offset`. `name` names the timeline.
    Pio { part: usize, name: String, block: u8, sm: u8, offset: u8, program: Vec<PioInsn> },
}

/// One part's blocks and where it was in them.
pub struct Timeline {
    pub part: usize,
    pub name: String,
    pub blocks: Vec<Block>,
    /// Block changes in time order: board time, block index. Starts at time 0.
    pub changes: Vec<(u64, usize)>,
}

impl Timeline {
    /// The block the part was in at board time `t`.
    pub fn at(&self, t: u64) -> usize {
        let k = self.changes.partition_point(|c| c.0 <= t);
        self.changes[k.saturating_sub(1)].1
    }

    /// Every instance: start, end, block. The last one ends at `end_ps`.
    pub fn intervals(&self, end_ps: u64) -> Vec<(u64, u64, usize)> {
        let mut v = Vec::with_capacity(self.changes.len());
        for (k, &(t, b)) in self.changes.iter().enumerate() {
            let e = self.changes.get(k + 1).map_or(end_ps, |c| c.0).min(end_ps);
            if e > t {
                v.push((t, e, b));
            }
        }
        v
    }
}

/// Builds the timelines from the sources after a run. Device states are taken from the devices.
pub fn timelines(board: &mut Board, sources: &[Source]) -> Vec<Timeline> {
    let mut out = Vec::new();
    for src in sources {
        match src {
            Source::Marks { part, blocks, min_gap_ps } => {
                let mut ev: Vec<(u64, usize, bool)> = Vec::new();
                for (k, (n, _)) in blocks.iter().enumerate() {
                    ev.extend(board.nets[*n].edges.iter().map(|&(t, l)| (t, k, l)));
                }
                ev.sort_by_key(|e| (e.0, e.1));
                let other = blocks.len();
                let mut high = 0u64;
                let mut changes = vec![(0, other)];
                let mut i = 0;
                while i < ev.len() {
                    let t = ev[i].0;
                    while i < ev.len() && ev[i].0 == t {
                        let (_, k, l) = ev[i];
                        if l {
                            high |= 1 << k;
                        } else {
                            high &= !(1 << k);
                        }
                        i += 1;
                    }
                    let b = if high == 0 { other } else { high.trailing_zeros() as usize };
                    if changes.last().unwrap().1 != b {
                        changes.push((t, b));
                    }
                }
                let mut k = 1;
                while k + 1 < changes.len() {
                    if changes[k].1 == other && changes[k + 1].0 - changes[k].0 < *min_gap_ps {
                        let t = changes[k].0;
                        changes.remove(k);
                        changes[k].0 = t;
                        if changes[k - 1].1 == changes[k].1 {
                            changes.remove(k);
                        }
                    } else {
                        k += 1;
                    }
                }
                let mut bl: Vec<Block> = blocks.iter().map(|(_, b)| b.clone()).collect();
                bl.push(Block::work("other"));
                out.push(Timeline { part: *part, name: board.chips[*part].name.clone(), blocks: bl, changes });
            }
            Source::Device { part } => {
                let ch = &mut board.chips[*part];
                let dev = ch.device_mut().expect("a device part");
                let states = dev.states();
                let log = dev.take_states();
                let mut changes = vec![(0u64, 0usize)];
                for (c, s) in log {
                    let t = ch.ps(c);
                    if changes.last().unwrap().0 == t {
                        changes.pop();
                    }
                    if changes.last().is_none_or(|l| l.1 != s as usize) {
                        changes.push((t, s as usize));
                    }
                }
                let net_of = |pin: u8| board.nets.iter().position(|n| n.readers.contains(&(*part, pin)));
                let blocks = states
                    .iter()
                    .map(|&(name, pins)| Block {
                        name: name.to_string(),
                        is_wait: !pins.is_empty(),
                        wake: pins.iter().filter_map(|&p| net_of(p)).collect(),
                    })
                    .collect();
                out.push(Timeline { part: *part, name: board.chips[*part].name.clone(), blocks, changes });
            }
            Source::Pio { part, name, block, sm, offset, program } => {
                let ch = &mut board.chips[*part];
                let log: Vec<(u64, u16)> = ch
                    .emu()
                    .expect("an RP2350 part")
                    .pio_flow_log()
                    .iter()
                    .filter(|e| e.1 == *block && e.2 == *sm)
                    .map(|e| (e.0, e.3))
                    .collect();
                let mut blocks = vec![Block::work("off"), Block::work("run")];
                // Block index of each stalled program counter, made when first seen.
                let mut at_pc: BTreeMap<u16, usize> = BTreeMap::new();
                let mut changes = vec![(0u64, 0usize)];
                for (c, st) in log {
                    let b = match st {
                        picoem_common::pio::SM_FLOW_OFF => 0,
                        picoem_common::pio::SM_FLOW_RUN => 1,
                        pc => *at_pc.entry(pc).or_insert_with(|| {
                            let insn = program.get((pc as usize).wrapping_sub(*offset as usize));
                            let (nm, wake) = match insn {
                                Some(i) => (
                                    format!("{}: {}", i.label, i.text),
                                    i.wait_gpio.and_then(|g| {
                                        board.nets.iter().position(|n| n.readers.contains(&(*part, g)))
                                    }),
                                ),
                                None => (format!("pc {pc}"), None),
                            };
                            blocks.push(Block::wait(&nm, &wake.into_iter().collect::<Vec<_>>()));
                            blocks.len() - 1
                        }),
                    };
                    let t = board.chips[*part].ps(c);
                    if changes.last().unwrap().0 == t {
                        changes.pop();
                    }
                    if changes.last().is_none_or(|l| l.1 != b) {
                        changes.push((t, b));
                    }
                }
                if changes.is_empty() {
                    changes.push((0, 0));
                }
                let pname = board.chips[*part].name.clone();
                out.push(Timeline { part: *part, name: format!("{pname}.{name}"), blocks, changes });
            }
        }
    }
    out
}

/// What ended instance `s..e` of wait block `b` on timeline `t`: the last wake edge that reached
/// the part inside it, as net, driving part and that part's block at the edge.
fn cause(board: &Board, tl: &[Timeline], t: &Timeline, s: u64, e: u64, b: usize) -> Option<(String, String, String)> {
    let mut best: Option<(u64, usize, usize)> = None;
    for &n in &t.blocks[b].wake {
        let net = &board.nets[n];
        let k = net.edges.partition_point(|x| x.0 + net.delay_ps <= e);
        if k > 0 && net.edges[k - 1].0 + net.delay_ps >= s {
            let arrive = net.edges[k - 1].0 + net.delay_ps;
            if best.is_none_or(|x| arrive > x.0) {
                best = Some((arrive, n, k - 1));
            }
        }
    }
    let (_, n, i) = best?;
    let net = &board.nets[n];
    let by = net.edge_by[i];
    let by_block = tl.iter().find(|l| l.part == by).map_or("unknown".to_string(), |l| l.blocks[l.at(net.edges[i].0)].name.clone());
    Some((net.name.clone(), board.chips[by].name.clone(), by_block))
}

#[derive(Default)]
struct Dwell {
    count: u64,
    total: u64,
    max: u64,
    max_at: u64,
}

impl Dwell {
    fn add(&mut self, start: u64, d: u64) {
        self.count += 1;
        self.total += d;
        if d > self.max {
            self.max = d;
            self.max_at = start;
        }
    }

    fn json(&self) -> String {
        format!("\"count\": {}, \"total_ps\": {}, \"mean_ps\": {}, \"max_ps\": {}, \"max_at_ps\": {}",
                self.count, self.total, self.total / self.count.max(1), self.max, self.max_at)
    }
}

/// The flow of a run as JSON, for every timeline, up to board time `end_ps`.
pub fn json(board: &Board, tl: &[Timeline], end_ps: u64) -> String {
    let mut j = format!("{{\n  \"version\": 1,\n  \"time_unit\": \"ps\",\n  \"end_ps\": {end_ps},\n  \"parts\": [");
    // Wait causes over all parts: part, block, net, driver, driver's block.
    let mut causes: BTreeMap<(usize, usize, String, String, String), Dwell> = BTreeMap::new();
    for (pi, t) in tl.iter().enumerate() {
        let mut dwell: Vec<Dwell> = (0..t.blocks.len()).map(|_| Dwell::default()).collect();
        let mut trans: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        let iv = t.intervals(end_ps);
        for (k, &(s, e, b)) in iv.iter().enumerate() {
            dwell[b].add(s, e - s);
            if let Some(&(_, _, nb)) = iv.get(k + 1) {
                *trans.entry((b, nb)).or_default() += 1;
            }
            if !t.blocks[b].is_wait {
                continue;
            }
            let key = match cause(board, tl, t, s, e, b) {
                Some((net, by, by_block)) => (pi, b, net, by, by_block),
                None => (pi, b, String::new(), String::new(), String::new()),
            };
            causes.entry(key).or_default().add(s, e - s);
        }
        let _ = write!(j, "{}\n    {{\"name\": \"{}\", \"blocks\": [", if pi == 0 { "" } else { "," }, t.name);
        for (b, blk) in t.blocks.iter().enumerate() {
            let wake: Vec<String> = blk.wake.iter().map(|&n| format!("\"{}\"", board.nets[n].name)).collect();
            let _ = write!(j, "{}\n      {{\"name\": \"{}\", \"kind\": \"{}\", \"wake\": [{}], \"share\": {:.5}, {}}}",
                           if b == 0 { "" } else { "," }, blk.name, if blk.is_wait { "wait" } else { "work" },
                           wake.join(", "), dwell[b].total as f64 / end_ps.max(1) as f64, dwell[b].json());
        }
        j.push_str("\n    ], \"transitions\": [");
        for (k, ((a, b), c)) in trans.iter().enumerate() {
            let _ = write!(j, "{}\n      {{\"from\": \"{}\", \"to\": \"{}\", \"count\": {c}}}", if k == 0 { "" } else { "," },
                           t.blocks[*a].name, t.blocks[*b].name);
        }
        // every block change up to end_ps, as board time and block index pairs, for a cursor
        let ch: Vec<String> = t.changes.iter().filter(|c| c.0 <= end_ps).map(|&(ct, b)| format!("{ct},{b}")).collect();
        let _ = write!(j, "\n    ], \"changes\": [{}]}}", ch.join(","));
    }
    j.push_str("\n  ],\n  \"waits\": [");
    for (k, ((pi, b, net, by, by_block), d)) in causes.iter().enumerate() {
        let t = &tl[*pi];
        let cause = if net.is_empty() { "null".to_string() } else {
            format!("{{\"net\": \"{net}\", \"by\": \"{by}\", \"by_block\": \"{by_block}\"}}")
        };
        let _ = write!(j, "{}\n    {{\"part\": \"{}\", \"block\": \"{}\", \"cause\": {cause}, {}}}", if k == 0 { "" } else { "," },
                       t.name, t.blocks[*b].name, d.json());
    }
    j.push_str("\n  ]\n}\n");
    j
}

/// The largest wait causes by total time, as text lines: part.block <- net by part.block.
pub fn summary(board: &Board, tl: &[Timeline], end_ps: u64, top: usize) -> Vec<String> {
    let mut rows: BTreeMap<(String, String), (u64, u64)> = BTreeMap::new();
    for t in tl {
        for (s, e, b) in t.intervals(end_ps) {
            if !t.blocks[b].is_wait {
                continue;
            }
            let waiter = format!("{}.{}", t.name, t.blocks[b].name);
            let cause = match cause(board, tl, t, s, e, b) {
                Some((net, by, by_block)) => format!("{net} by {by}.{by_block}"),
                None => "internal".to_string(),
            };
            let r = rows.entry((waiter, cause)).or_default();
            r.0 += 1;
            r.1 += e - s;
        }
    }
    let mut v: Vec<_> = rows.into_iter().collect();
    v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    v.into_iter()
        .take(top)
        .map(|((w, c), (n, ps))| format!("{w} <- {c}: {n} times, {:.3} ms", ps as f64 / 1e9))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pio_program_reads_labels_and_wait_pins() {
        let p = pio_program(include_str!("../fw/bus4/rx.pio"));
        assert_eq!(p.len(), 12);
        assert_eq!((p[0].label.as_str(), p[0].text.as_str()), ("bus_rx", "set x, 7"));
        assert_eq!((p[1].label.as_str(), p[1].text.as_str(), p[1].wait_gpio), ("hb", "wait 1 gpio 8", Some(8)));
        assert_eq!((p[6].text.as_str(), p[6].wait_gpio), ("pull block", None));
        assert_eq!(p[8].label, "pb");
        assert_eq!(pio_program(include_str!("../fw/bus4/tx.pio"))[4].text, "out pins, 8");
    }
}
