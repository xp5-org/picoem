//! The §9.2 fixture: a host and up to four RP2350 workers on a shared tri-state bus.
//!
//! Pins, the same numbers on every part: D0..D7 on 0..7, STB on 8, nBUSY on 9, TOK_IN on 10,
//! TOK_OUT on 11, and on the workers MARK0..MARK3 on 12..15.
//!
//! Bus rules, kept by the host here and by `fw/bus4/resident.c` on the workers:
//! - Only the token holder drives D and STB. It sends a packet as an 8-byte header, `dest, op,
//!   len16, addr32` little endian, then waits for nBUSY high, then sends `len` payload bytes,
//!   one byte per 6 clocks: D set on clock 1, STB high on clocks 3 to 5.
//! - Every receiver holds nBUSY low while idle and while it takes a header, and releases it once
//!   it is ready for the payload, so nBUSY is high only when all receivers are ready.
//! - The holder releases D and STB after its last packet, waits the guard, and toggles TOK_OUT.
//!   The ring is host, worker 1, ..., worker N, host. On a hold where it sent nothing the host
//!   also waits `idle_hold`, which paces the idle token.
//!
//! Tasks plug in through [`Task`]: the host broadcasts the kernel, the task's data and START,
//! then sends each worker up to two items at a time, one per slot, and a new one only after the
//! result of the item that was in that slot. Every result is checked by [`Task::check`].
//! - [`Corr`], task 1a: blocks of samples in, 8 bytes out, the ne0k CSS rescan stand-in.
//! - [`Tiles`], task 1b: tile corners in, tiles of 16-bit pixels out, the sc2view stand-in.

use crate::Device;
use std::any::Any;
use std::collections::VecDeque;

pub const KERNEL_ADDR: u32 = 0x2004_0000;
pub const PARAMS_ADDR: u32 = 0x2004_4000;
pub const DATA_ADDR: u32 = 0x2004_5000;
pub const DATA_MAX: usize = 0x5000;
pub const SLOT_ADDR: [u32; 2] = [0x2004_A000, 0x2004_B000];
pub const SLOT_MAX: usize = 0x1000;
pub const OUT_MAX: usize = 0x2000;
pub const OP_LOAD: u8 = 1;
pub const OP_START: u8 = 2;
pub const OP_BLOCK: u8 = 3;
pub const OP_RESULT: u8 = 4;
pub const DEST_ALL: u8 = 0xFF;
pub const FAULT_STUCK_D0: u32 = 1;
pub const FAULT_NO_DMA: u32 = 2;
pub const FAULT_EARLY_TOKEN: u32 = 4;
pub const PARAMS_MAGIC: u32 = 0xB055_4A02;
pub const PIN_STB: u32 = 8;
pub const PIN_BUSY: u32 = 9;
pub const PIN_TOKIN: u32 = 10;
pub const PIN_TOKOUT: u32 = 11;
pub const PIN_MARK0: u8 = 12;

/// A batchable job as the workers see it. The kernel gets `args` and a pointer to `data` in its
/// params, and per item the payload of [`Task::item`]; it returns bytes the host passes to
/// [`Task::check`].
pub trait Task {
    fn name(&self) -> &'static str;
    /// Broadcast once to `DATA_ADDR`, at most `DATA_MAX` bytes.
    fn data(&self) -> Vec<u8>;
    fn args(&self) -> [u32; 4];
    fn items(&self) -> usize;
    /// The payload of item `i`, at most `SLOT_MAX - 4` bytes; the host puts the item number in
    /// front of it.
    fn item(&self, i: usize) -> Vec<u8>;
    /// The size of item `i`'s result, without the item number.
    fn out_len(&self, i: usize) -> usize;
    fn check(&self, i: usize, out: &[u8]) -> Result<(), String>;
    fn as_any(&self) -> &dyn Any;
}

fn xorshift(seed: u64) -> impl FnMut(i32) -> i32 {
    let mut s = seed | 1;
    move |m: i32| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 33) % (2 * m as u64 + 1)) as i32 - m
    }
}

fn words(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Task 1a: correlation scan.
pub struct Corr {
    pub t: u32,
    pub k: u32,
    pub l: u32,
    /// `k * t` taps, template after template.
    pub templates: Vec<i16>,
    /// `t + l` samples per block.
    pub blocks: Vec<Vec<i16>>,
    /// Per block: `template | lag << 16` and the score.
    pub expected: Vec<(u32, i32)>,
    /// Per block: the template and lag planted in it.
    pub planted: Vec<(u32, u32)>,
}

impl Corr {
    /// Seeded noise of +-256 with one template at 8 times its level planted per block.
    pub fn new(t: u32, k: u32, l: u32, nblocks: u32, seed: u64) -> Corr {
        assert!(t % 4 == 0 && (t + l) % 2 == 0 && k > 0 && l > 0, "t a multiple of 4, t + l even");
        let mut rnd = xorshift(seed);
        let templates: Vec<i16> = (0..k * t).map(|_| rnd(127) as i16).collect();
        let mut blocks = Vec::new();
        let mut planted = Vec::new();
        for b in 0..nblocks {
            let (pk, pl) = ((b * 5 + 1) % k, (b * 7 + 3) % l);
            let mut x: Vec<i16> = (0..t + l).map(|_| rnd(256) as i16).collect();
            for j in 0..t as usize {
                x[pl as usize + j] += 8 * templates[(pk * t) as usize + j];
            }
            blocks.push(x);
            planted.push((pk, pl));
        }
        let mut job = Corr { t, k, l, templates, blocks, expected: Vec::new(), planted };
        job.expected = job.blocks.iter().map(|x| job.scan(x)).collect();
        job
    }

    /// The kernel's result for one block, the same arithmetic in the same order.
    pub fn scan(&self, x: &[i16]) -> (u32, i32) {
        let mut best = i32::MIN;
        let mut tl = 0;
        for k in 0..self.k {
            let t = &self.templates[(k * self.t) as usize..((k + 1) * self.t) as usize];
            for l in 0..self.l {
                let mut acc = 0i32;
                for j in 0..self.t as usize {
                    acc = acc.wrapping_add(x[l as usize + j] as i32 * t[j] as i32);
                }
                if acc > best {
                    best = acc;
                    tl = k | l << 16;
                }
            }
        }
        (tl, best)
    }
}

impl Task for Corr {
    fn name(&self) -> &'static str {
        "corr"
    }
    fn data(&self) -> Vec<u8> {
        self.templates.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn args(&self) -> [u32; 4] {
        [self.t, self.k, self.l, 0]
    }
    fn items(&self) -> usize {
        self.blocks.len()
    }
    fn item(&self, i: usize) -> Vec<u8> {
        self.blocks[i].iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn out_len(&self, _i: usize) -> usize {
        8
    }
    fn check(&self, i: usize, out: &[u8]) -> Result<(), String> {
        if out.len() != 8 {
            return Err(format!("{} bytes, expected 8", out.len()));
        }
        let tl = u32::from_le_bytes(out[0..4].try_into().unwrap());
        let score = i32::from_le_bytes(out[4..8].try_into().unwrap());
        let (etl, escore) = self.expected[i];
        let (pk, pl) = self.planted[i];
        if (tl, score) != (etl, escore) || tl != (pk | pl << 16) {
            return Err(format!("got template {} lag {} score {score}, expected {} {} {escore}, planted {pk} {pl}",
                               tl & 0xFFFF, tl >> 16, etl & 0xFFFF, etl >> 16));
        }
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Task 1b: tile render. Every pixel launches a particle at its centre that falls through a
/// field of `m` attractors for at most `maxit` steps, in 28.4 fixed point. It stops when it comes
/// within an attractor's capture radius or leaves the frame by more than `MARGIN` pixels. The
/// pixel is a palette entry picked by the attractor caught and the step count, so the cost of a
/// tile follows how long its particles fly.
pub struct Tiles {
    pub width: u32,
    pub height: u32,
    pub tw: u32,
    pub th: u32,
    pub m: u32,
    pub maxit: u32,
    /// Per attractor: x and y in 1/16 pixel, pull, squared capture radius in 1/256 pixel.
    pub attractors: Vec<[i32; 4]>,
    pub palette: Vec<u16>,
    /// Tile corners in raster order.
    pub corners: Vec<(u32, u32)>,
    pub expected: Vec<Vec<u16>>,
    /// Per tile: the particle steps it took, the cost the kernel pays.
    pub steps: Vec<u64>,
}

impl Tiles {
    pub const MARGIN: i32 = 32;

    pub fn new(width: u32, height: u32, tw: u32, th: u32, m: u32, maxit: u32, seed: u64) -> Tiles {
        assert!(width % tw == 0 && height % th == 0, "the frame is a whole number of tiles");
        assert!((tw * th) % 2 == 0 && (2 * tw * th) as usize <= OUT_MAX - 4, "tile size");
        assert!((1..=16).contains(&m) && maxit > 0, "1 to 16 attractors");
        let mut rnd = xorshift(seed);
        let attractors = (0..m)
            .map(|_| {
                let x = (width as i32 / 2 + rnd(width as i32 * 2 / 5)) * 16;
                let y = (height as i32 / 2 + rnd(height as i32 * 2 / 5)) * 16;
                let r = 3 + rnd(2).abs() + rnd(2).abs();
                [x, y, 192 + rnd(64), r * r * 256]
            })
            .collect();
        let base: [(u32, u32, u32); 8] =
            [(31, 12, 4), (6, 50, 31), (31, 52, 2), (10, 60, 12), (26, 8, 30), (4, 40, 18), (30, 30, 30), (18, 63, 2)];
        let mut palette = Vec::with_capacity(256);
        for i in 0..256u32 {
            let c = if i >= 192 {
                let k = i - 192;
                (0, k / 2, 4 + k / 4)
            } else {
                let (r, g, b) = base[(i / 32) as usize];
                let f = 32 - i % 32;
                (r * f / 32, g * f / 32, b * f / 32)
            };
            palette.push((c.0 << 11 | c.1 << 5 | c.2) as u16);
        }
        let corners: Vec<(u32, u32)> =
            (0..height / th).flat_map(|ty| (0..width / tw).map(move |tx| (tx * tw, ty * th))).collect();
        let mut t = Tiles { width, height, tw, th, m, maxit, attractors, palette, corners, expected: Vec::new(), steps: Vec::new() };
        for &(x0, y0) in &t.corners.clone() {
            let (px, n) = t.render(x0, y0);
            t.expected.push(px);
            t.steps.push(n);
        }
        t
    }

    /// The kernel's tile at `x0, y0` and its total steps, the same arithmetic in the same order.
    pub fn render(&self, x0: u32, y0: u32) -> (Vec<u16>, u64) {
        let lo = -Self::MARGIN * 16;
        let (hx, hy) = (self.width as i32 * 16 + Self::MARGIN * 16, self.height as i32 * 16 + Self::MARGIN * 16);
        let mut out = Vec::with_capacity((self.tw * self.th) as usize);
        let mut total = 0;
        for ty in 0..self.th {
            for tx in 0..self.tw {
                let (mut x, mut y) = ((((x0 + tx) as i32) << 4) + 8, (((y0 + ty) as i32) << 4) + 8);
                let (mut vx, mut vy) = (0i32, 0i32);
                let mut hit = self.m;
                let mut it = 0;
                'fly: while it < self.maxit {
                    let (mut ax, mut ay) = (0i32, 0i32);
                    for (j, a) in self.attractors.iter().enumerate() {
                        let (dx, dy) = (a[0].wrapping_sub(x), a[1].wrapping_sub(y));
                        let d2 = dx.wrapping_mul(dx).wrapping_add(dy.wrapping_mul(dy));
                        if d2 < a[3] {
                            hit = j as u32;
                            break 'fly;
                        }
                        let s = (25 - (d2 as u32).leading_zeros() as i32).max(0) as u32;
                        ax = ax.wrapping_add(dx.wrapping_mul(a[2]) >> s);
                        ay = ay.wrapping_add(dy.wrapping_mul(a[2]) >> s);
                    }
                    vx = vx.wrapping_add(ax);
                    vy = vy.wrapping_add(ay);
                    x = x.wrapping_add(vx >> 1);
                    y = y.wrapping_add(vy >> 1);
                    if x < lo || x > hx || y < lo || y > hy {
                        break;
                    }
                    it += 1;
                }
                total += it as u64;
                out.push(if hit < self.m { self.palette[((hit * 32 + it) & 255) as usize] } else { self.palette[(255 - (it & 63)) as usize] });
            }
        }
        (out, total)
    }

    /// The whole frame as a binary PPM from the tiles given, black where a tile is missing.
    pub fn ppm(&self, tiles: &[Option<Vec<u16>>]) -> Vec<u8> {
        let mut f = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        let mut rgb = vec![0u8; (self.width * self.height * 3) as usize];
        for (i, t) in tiles.iter().enumerate() {
            let Some(t) = t else { continue };
            let (x0, y0) = self.corners[i];
            for (k, &p) in t.iter().enumerate() {
                let (x, y) = (x0 + k as u32 % self.tw, y0 + k as u32 / self.tw);
                let o = ((y * self.width + x) * 3) as usize;
                rgb[o] = ((p >> 11) as u8) << 3;
                rgb[o + 1] = ((p >> 5 & 63) as u8) << 2;
                rgb[o + 2] = ((p & 31) as u8) << 3;
            }
        }
        f.extend(rgb);
        f
    }
}

impl Task for Tiles {
    fn name(&self) -> &'static str {
        "tile"
    }
    fn data(&self) -> Vec<u8> {
        let mut w = vec![self.width, self.height];
        for a in &self.attractors {
            w.extend(a.iter().map(|&v| v as u32));
        }
        let mut d = words(&w);
        d.extend(self.palette.iter().flat_map(|v| v.to_le_bytes()));
        d
    }
    fn args(&self) -> [u32; 4] {
        [self.tw, self.th, self.m, self.maxit]
    }
    fn items(&self) -> usize {
        self.corners.len()
    }
    fn item(&self, i: usize) -> Vec<u8> {
        words(&[self.corners[i].0, self.corners[i].1])
    }
    fn out_len(&self, _i: usize) -> usize {
        (2 * self.tw * self.th) as usize
    }
    fn check(&self, i: usize, out: &[u8]) -> Result<(), String> {
        let e = &self.expected[i];
        if out.len() != 2 * e.len() {
            return Err(format!("{} bytes, expected {}", out.len(), 2 * e.len()));
        }
        let got: Vec<u16> = out.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let bad = got.iter().zip(e).filter(|(a, b)| a != b).count();
        if bad > 0 {
            let k = got.iter().zip(e).position(|(a, b)| a != b).unwrap();
            return Err(format!("{bad} pixels differ, first at {k}: {:#06x} against {:#06x}", got[k], e[k]));
        }
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct HostCfg {
    pub workers: u8,
    pub guard: u32,
    /// Extra clocks the host keeps the token on a hold where it sent nothing. Without it a short
    /// ring hands a worker the token again before its token interrupt has returned, and the
    /// worker never gets back to computing.
    pub idle_hold: u32,
    /// Clocks from the last header byte to releasing nBUSY.
    pub arm_latency: u32,
    /// Clocks before the first packet, for the workers to boot.
    pub startup: u64,
    /// Clocks without a result or a packet sent before the host gives up.
    pub timeout: u64,
    pub faults: u32,
    pub fault_id: u32,
    /// Keep the token for good on this hold, counting from 1.
    pub drop_token_at: Option<u32>,
    pub kernel: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rx {
    Header,
    Arm(u32),
    Payload(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tx {
    Header,
    WaitBusy,
    Payload,
}

/// A result as received.
pub struct Got {
    pub worker: u32,
    pub item: u32,
    pub out: Vec<u8>,
    /// Host cycle the last byte arrived.
    pub at: u64,
}

/// The host's blocks for [`crate::flow`]: name and, for a wait, the input pins that can end it.
pub const HOST_STATES: &[(&str, &[u8])] = &[
    ("boot", &[]),
    ("listen", &[PIN_STB as u8, PIN_TOKIN as u8]),
    ("rx_packet", &[PIN_STB as u8]),
    ("tx_header", &[]),
    ("wait_busy", &[PIN_BUSY as u8]),
    ("tx_payload", &[]),
    ("guard", &[]),
    ("idle_hold", &[]),
    ("done", &[]),
];

pub struct Host {
    pub cfg: HostCfg,
    pub task: Box<dyn Task>,
    cyc: u64,
    out: u32,
    oe: u32,
    log: Vec<(u64, u32, u32)>,
    prev_in: u32,
    rx: Rx,
    rx_buf: Vec<u8>,
    rx_hdr: [u8; 8],
    holding: bool,
    holds: u32,
    loaded: bool,
    queue: VecDeque<(Vec<u8>, Vec<u8>)>,
    cur: Option<(Vec<u8>, Vec<u8>, Tx, usize, u32)>,
    guard_left: Option<u32>,
    /// The current guard includes the idle hold.
    hold_idle: bool,
    sent_this_hold: bool,
    state: u16,
    states: Vec<(u64, u16)>,
    next_block: u32,
    outstanding: Vec<u32>,
    slot_next: Vec<usize>,
    last_progress: u64,
    pub results: Vec<Got>,
    /// Per item: the host cycle its last byte left.
    pub sent_at: Vec<Option<u64>>,
    pub bytes_in: u64,
    pub timed_out: bool,
    pub finished_at: Option<u64>,
    pub bytes_sent: u64,
    pub packets_sent: u64,
    pub stray: Vec<String>,
}

impl Host {
    pub fn new(cfg: HostCfg, task: Box<dyn Task>) -> Host {
        let w = cfg.workers as usize;
        let n = task.items();
        Host {
            cfg,
            task,
            cyc: 0,
            out: 0,
            oe: 0,
            log: Vec::new(),
            prev_in: 0,
            rx: Rx::Header,
            rx_buf: Vec::new(),
            rx_hdr: [0; 8],
            holding: true,
            holds: 0,
            loaded: false,
            queue: VecDeque::new(),
            cur: None,
            guard_left: None,
            hold_idle: false,
            sent_this_hold: false,
            state: 0,
            states: Vec::new(),
            next_block: 0,
            outstanding: vec![0; w + 1],
            slot_next: vec![0; w + 1],
            last_progress: 0,
            results: Vec::new(),
            sent_at: vec![None; n],
            bytes_in: 0,
            timed_out: false,
            finished_at: None,
            bytes_sent: 0,
            packets_sent: 0,
            stray: Vec::new(),
        }
    }

    fn set(&mut self, out: u32, oe: u32) {
        if (out, oe) != (self.out, self.oe) {
            self.out = out;
            self.oe = oe;
            self.log.push((self.cyc, out, oe));
        }
    }

    fn header(dest: u8, op: u8, len: usize, addr: u32) -> Vec<u8> {
        assert!(len >= 4 && len % 4 == 0 && len < 0x1_0000, "payload length");
        let mut h = vec![dest, op];
        h.extend_from_slice(&(len as u16).to_le_bytes());
        h.extend_from_slice(&addr.to_le_bytes());
        h
    }

    fn plan_hold(&mut self) {
        if !self.loaded {
            self.loaded = true;
            let mut k = self.cfg.kernel.clone();
            k.resize(k.len().div_ceil(4) * 4, 0);
            self.queue.push_back((Self::header(DEST_ALL, OP_LOAD, k.len(), KERNEL_ADDR), k));
            let mut d = self.task.data();
            d.resize(d.len().div_ceil(4).max(1) * 4, 0);
            assert!(d.len() <= DATA_MAX, "task data over DATA_MAX");
            self.queue.push_back((Self::header(DEST_ALL, OP_LOAD, d.len(), DATA_ADDR), d));
            let a = self.task.args();
            let p = words(&[PARAMS_MAGIC, self.cfg.guard, self.cfg.faults, self.cfg.fault_id, KERNEL_ADDR, DATA_ADDR, a[0], a[1], a[2], a[3]]);
            self.queue.push_back((Self::header(DEST_ALL, OP_START, p.len(), PARAMS_ADDR), p));
            return;
        }
        for w in 1..=self.cfg.workers as usize {
            while self.outstanding[w] < 2 && (self.next_block as usize) < self.task.items() {
                let b = self.next_block;
                self.next_block += 1;
                let slot = self.slot_next[w];
                self.slot_next[w] ^= 1;
                self.outstanding[w] += 1;
                let mut p = b.to_le_bytes().to_vec();
                p.extend(self.task.item(b as usize));
                assert!(p.len() % 4 == 0 && p.len() <= SLOT_MAX, "item size");
                self.queue.push_back((Self::header(w as u8, OP_BLOCK, p.len(), SLOT_ADDR[slot]), p));
            }
        }
    }

    /// Drives `byte` on D with STB as it is at clock `ph` of the byte's 6.
    fn drive_byte(&mut self, byte: u8, ph: u32) {
        let bus = 0x1FFu32;
        let stb = if (2..5).contains(&ph) { 1 << PIN_STB } else { 0 };
        let out = (self.out & !bus) | byte as u32 | stb;
        let oe = self.oe | bus;
        self.set(out, oe);
    }

    fn release_bus(&mut self) {
        let bus = 0x1FFu32;
        self.set(self.out & !bus, self.oe & !bus);
    }

    fn busy(&mut self, low: bool) {
        let b = 1 << PIN_BUSY;
        let oe = if low { self.oe | b } else { self.oe & !b };
        self.set(self.out & !b, oe);
    }

    fn tick_tx(&mut self, inputs: u32) {
        if self.cyc < self.cfg.startup {
            return;
        }
        if let Some(n) = self.guard_left {
            if n > 0 {
                self.guard_left = Some(n - 1);
                return;
            }
            self.guard_left = None;
            self.holding = false;
            let tok = 1 << PIN_TOKOUT;
            self.set(self.out ^ tok, self.oe | tok);
            self.busy(true);
            return;
        }
        let Some((hdr, pay, stage, i, ph)) = self.cur.take() else {
            match self.queue.pop_front() {
                Some((h, p)) => {
                    self.sent_this_hold = true;
                    self.cur = Some((h, p, Tx::Header, 0, 0));
                }
                None => {
                    let idle = if self.sent_this_hold { 0 } else { self.cfg.idle_hold };
                    self.hold_idle = idle > 0;
                    self.guard_left = Some(self.cfg.guard + idle);
                    self.sent_this_hold = false;
                }
            }
            return;
        };
        let bytes = if stage == Tx::Payload { &pay } else { &hdr };
        match stage {
            Tx::WaitBusy => {
                let next = if inputs >> PIN_BUSY & 1 == 1 { Tx::Payload } else { Tx::WaitBusy };
                self.cur = Some((hdr, pay, next, 0, 0));
            }
            _ if i == bytes.len() => {
                self.release_bus();
                self.bytes_sent += bytes.len() as u64;
                self.last_progress = self.cyc;
                if stage == Tx::Header {
                    self.cur = Some((hdr, pay, Tx::WaitBusy, 0, 0));
                } else {
                    self.packets_sent += 1;
                    if hdr[1] == OP_BLOCK {
                        let b = u32::from_le_bytes([pay[0], pay[1], pay[2], pay[3]]) as usize;
                        self.sent_at[b] = Some(self.cyc);
                    }
                }
            }
            _ => {
                let byte = bytes[i];
                self.drive_byte(byte, ph);
                let (i, ph) = if ph == 5 { (i + 1, 0) } else { (i, ph + 1) };
                self.cur = Some((hdr, pay, stage, i, ph));
            }
        }
    }

    fn tick_rx(&mut self, inputs: u32) {
        let rise = inputs >> PIN_STB & 1 == 1 && self.prev_in >> PIN_STB & 1 == 0;
        let byte = (inputs & 0xFF) as u8;
        match self.rx {
            Rx::Header => {
                if rise {
                    self.rx_hdr[self.rx_buf.len()] = byte;
                    self.rx_buf.push(byte);
                    if self.rx_buf.len() == 8 {
                        self.rx_buf.clear();
                        self.rx = Rx::Arm(self.cfg.arm_latency);
                    }
                }
            }
            Rx::Arm(n) => {
                if n == 0 {
                    let len = u16::from_le_bytes([self.rx_hdr[2], self.rx_hdr[3]]) as usize;
                    self.busy(false);
                    self.rx = Rx::Payload(len);
                } else {
                    self.rx = Rx::Arm(n - 1);
                }
            }
            Rx::Payload(len) => {
                if rise {
                    self.rx_buf.push(byte);
                    if self.rx_buf.len() == len {
                        self.packet_in();
                        self.rx_buf.clear();
                        self.rx = Rx::Header;
                        self.busy(true);
                    }
                }
            }
        }
    }

    /// The block the host is in after this cycle, an index into [`HOST_STATES`].
    fn block(&self) -> u16 {
        if self.finished_at.is_some() || self.timed_out {
            8
        } else if self.cyc < self.cfg.startup {
            0
        } else if self.holding {
            match (&self.guard_left, &self.cur) {
                (Some(n), _) if self.hold_idle && *n > self.cfg.guard => 7,
                (Some(_), _) => 6,
                (None, Some((_, _, Tx::WaitBusy, _, _))) => 4,
                (None, Some((_, _, Tx::Payload, _, _))) => 5,
                _ => 3,
            }
        } else if self.rx == Rx::Header && self.rx_buf.is_empty() {
            1
        } else {
            2
        }
    }

    fn packet_in(&mut self) {
        let h = self.rx_hdr;
        let addr = u32::from_le_bytes([h[4], h[5], h[6], h[7]]);
        if h[0] != 0 {
            return;
        }
        if h[1] != OP_RESULT || self.rx_buf.len() < 4 || addr == 0 || addr > self.cfg.workers as u32 {
            self.stray.push(format!("packet dest 0 op {} len {} addr {addr:#x}", h[1], self.rx_buf.len()));
            return;
        }
        let p = &self.rx_buf;
        self.bytes_in += 8 + p.len() as u64;
        let item = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        self.results.push(Got { worker: addr, item, out: p[4..].to_vec(), at: self.cyc });
        self.outstanding[addr as usize] = self.outstanding[addr as usize].saturating_sub(1);
        self.last_progress = self.cyc;
        if self.results.len() == self.task.items() {
            self.finished_at = Some(self.cyc);
        }
    }
}

impl Device for Host {
    fn step(&mut self, n: u64, inputs: u32) {
        for _ in 0..n {
            self.cyc += 1;
            if self.finished_at.is_some() || self.timed_out {
                continue;
            }
            if (inputs ^ self.prev_in) >> PIN_TOKIN & 1 == 1 && !self.holding {
                self.holding = true;
                self.holds += 1;
                self.rx = Rx::Header;
                self.rx_buf.clear();
                self.busy(false);
                if self.cfg.drop_token_at == Some(self.holds) {
                    self.guard_left = Some(u32::MAX);
                } else {
                    self.plan_hold();
                }
            } else if self.cyc == 1 {
                self.busy(false);
            }
            if self.holding {
                if self.cyc >= self.cfg.startup && !self.loaded {
                    self.plan_hold();
                }
                self.tick_tx(inputs);
            } else {
                self.tick_rx(inputs);
            }
            self.prev_in = inputs;
            if self.cyc.saturating_sub(self.last_progress.max(self.cfg.startup)) > self.cfg.timeout {
                self.timed_out = true;
            }
            let b = self.block();
            if b != self.state {
                self.state = b;
                self.states.push((self.cyc, b));
            }
        }
    }

    fn take_outputs(&mut self) -> Vec<(u64, u32, u32)> {
        std::mem::take(&mut self.log)
    }

    fn cycles(&self) -> u64 {
        self.cyc
    }

    fn done(&self) -> bool {
        self.finished_at.is_some() || self.timed_out
    }

    fn states(&self) -> &'static [(&'static str, &'static [u8])] {
        HOST_STATES
    }

    fn take_states(&mut self) -> Vec<(u64, u16)> {
        std::mem::take(&mut self.states)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_cost_varies_and_particles_are_caught() {
        let t = Tiles::new(160, 96, 16, 8, 4, 32, 0x5EED_1B);
        let (lo, hi) = (*t.steps.iter().min().unwrap(), *t.steps.iter().max().unwrap());
        assert!(hi > 8 * lo, "tile cost spread {lo} to {hi}");
        let caught = t.expected.iter().flatten().filter(|&&p| t.palette[..192].contains(&p)).count();
        assert!(caught > t.expected.len() * 64, "{caught} pixels caught");
    }

    #[test]
    fn corr_planted_template_wins() {
        let c = Corr::new(64, 3, 8, 6, 1);
        for i in 0..c.items() {
            let (tl, _) = c.expected[i];
            let (pk, pl) = c.planted[i];
            assert_eq!(tl, pk | pl << 16);
        }
    }
}
