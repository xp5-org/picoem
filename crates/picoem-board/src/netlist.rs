//! The board netlist: a board's parts and nets as a text file, written by Python from a KiCad
//! sheet, HLD §4.1, so the sheet is the source of a run's topology. xp5spicegui's
//! `sheet_netlist.py` writes it from KiCad's own XML netlist; the engine only reads it.
//!
//! One record per line, fields split by spaces; `#` starts a comment line:
//!
//! ```text
//! picoem-board-netlist 1
//! source bus4.kicad_sch
//! part H device 150000000 U1
//! part W1 rp2350 150000000 U2
//! net D0 tristate up 10000 drivers H.0,W1.0 readers H.0,W1.0
//! net W1_MARK0 pushpull none 10000 drivers W1.12 readers -
//! ```
//!
//! - `part NAME KIND HZ REF`: KIND is `rp2350` or `device`, HZ the part's clock, REF its
//!   reference on the sheet.
//! - `net NAME KIND PULL DELAY_PS drivers LIST readers LIST`: KIND and PULL are the words of
//!   board.json, `pushpull none`, `opendrain up`, `tristate up|down|keep`; each LIST is
//!   `PART.GPIO` items joined by commas, or `-` for none.
//!
//! Names hold no space, comma or dot.

use crate::{Board, NetKind, Pull};

pub const MAGIC: &str = "picoem-board-netlist 1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NlPart {
    pub name: String,
    /// `rp2350` or `device`.
    pub kind: String,
    pub hz: u64,
    /// The part's reference on the sheet.
    pub reference: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NlNet {
    pub name: String,
    pub kind: NetKind,
    pub delay_ps: u64,
    pub drivers: Vec<(String, u8)>,
    pub readers: Vec<(String, u8)>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Netlist {
    /// The sheet the netlist was written from.
    pub source: String,
    pub parts: Vec<NlPart>,
    pub nets: Vec<NlNet>,
}

fn kind_words(k: NetKind) -> (&'static str, &'static str) {
    match k {
        NetKind::PushPull => ("pushpull", "none"),
        NetKind::OpenDrain => ("opendrain", "up"),
        NetKind::TriState(Pull::Up) => ("tristate", "up"),
        NetKind::TriState(Pull::Down) => ("tristate", "down"),
        NetKind::TriState(Pull::Keep) => ("tristate", "keep"),
    }
}

fn pins_text(p: &[(String, u8)]) -> String {
    if p.is_empty() {
        "-".into()
    } else {
        p.iter().map(|(n, g)| format!("{n}.{g}")).collect::<Vec<_>>().join(",")
    }
}

fn parse_pins(s: &str) -> Result<Vec<(String, u8)>, String> {
    if s == "-" {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|item| {
            let (n, g) = item.rsplit_once('.').ok_or(format!("pin {item}: not PART.GPIO"))?;
            Ok((n.to_string(), g.parse().map_err(|_| format!("pin {item}: GPIO is not a number"))?))
        })
        .collect()
}

impl Netlist {
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut nl = Netlist::default();
        let mut lines = text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty() && !l.trim_start().starts_with('#'));
        match lines.next() {
            Some((_, l)) if l.trim() == MAGIC => {}
            _ => return Err(format!("not a board netlist: the first line must be {MAGIC}")),
        }
        for (i, line) in lines {
            let f: Vec<&str> = line.split_whitespace().collect();
            let at = |m: String| format!("line {}: {m}", i + 1);
            match f[0] {
                "source" => nl.source = f[1..].join(" "),
                "part" => {
                    if f.len() != 5 {
                        return Err(at("part NAME KIND HZ REF".into()));
                    }
                    if f[2] != "rp2350" && f[2] != "device" {
                        return Err(at(format!("part {}: kind {} is not rp2350 or device", f[1], f[2])));
                    }
                    let hz = f[3].parse().map_err(|_| at(format!("part {}: clock {} is not a number", f[1], f[3])))?;
                    nl.parts.push(NlPart { name: f[1].into(), kind: f[2].into(), hz, reference: f[4].into() });
                }
                "net" => {
                    if f.len() != 9 || f[5] != "drivers" || f[7] != "readers" {
                        return Err(at("net NAME KIND PULL DELAY_PS drivers LIST readers LIST".into()));
                    }
                    let kind = match (f[2], f[3]) {
                        ("pushpull", _) => NetKind::PushPull,
                        ("opendrain", _) => NetKind::OpenDrain,
                        ("tristate", "up") => NetKind::TriState(Pull::Up),
                        ("tristate", "down") => NetKind::TriState(Pull::Down),
                        ("tristate", "keep") => NetKind::TriState(Pull::Keep),
                        (k, p) => return Err(at(format!("net {}: kind {k} pull {p}", f[1]))),
                    };
                    let delay_ps = f[4].parse().map_err(|_| at(format!("net {}: delay {} is not a number", f[1], f[4])))?;
                    let drivers = parse_pins(f[6]).map_err(&at)?;
                    let readers = parse_pins(f[8]).map_err(&at)?;
                    if drivers.is_empty() {
                        return Err(at(format!("net {}: no driver", f[1])));
                    }
                    if kind == NetKind::PushPull && drivers.len() != 1 {
                        return Err(at(format!("net {}: a push-pull net has one driver, it has {}", f[1], drivers.len())));
                    }
                    nl.nets.push(NlNet { name: f[1].into(), kind, delay_ps, drivers, readers });
                }
                w => return Err(at(format!("unknown record {w}"))),
            }
        }
        Ok(nl)
    }

    pub fn text(&self) -> String {
        let mut s = format!("{MAGIC}\nsource {}\n", self.source);
        for p in &self.parts {
            s += &format!("part {} {} {} {}\n", p.name, p.kind, p.hz, p.reference);
        }
        for n in &self.nets {
            let (k, p) = kind_words(n.kind);
            s += &format!("net {} {k} {p} {} drivers {} readers {}\n", n.name, n.delay_ps, pins_text(&n.drivers), pins_text(&n.readers));
        }
        s
    }

    /// The parts of one kind, in netlist order.
    pub fn parts_of<'a>(&'a self, kind: &'a str) -> impl Iterator<Item = &'a NlPart> + 'a {
        self.parts.iter().filter(move |p| p.kind == kind)
    }

    /// Adds every net to `b`, whose parts must already carry the netlist's part names.
    pub fn add_nets(&self, b: &mut Board) -> Result<(), String> {
        for n in &self.nets {
            let find = |pins: &[(String, u8)]| -> Result<Vec<(usize, u8)>, String> {
                pins.iter()
                    .map(|(p, g)| {
                        b.chips.iter().position(|c| &c.name == p).map(|c| (c, *g)).ok_or(format!("net {}: no part {p} on the board", n.name))
                    })
                    .collect()
            };
            let (d, r) = (find(&n.drivers)?, find(&n.readers)?);
            b.add_bus(&n.name, n.kind, n.delay_ps, &d, &r);
        }
        Ok(())
    }
}
