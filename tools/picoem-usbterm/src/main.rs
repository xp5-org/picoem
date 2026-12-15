//! picoem-usbterm: runs an RP2040 or RP2350 firmware in picoem and puts
//! its USB device on the host.
//!
//! - `--host usbip`, the default, exports the device over USB/IP. On a
//!   Linux host with `vhci_hcd`, `usbip attach -r HOST -b 1-1` makes it a
//!   local USB device, so a CDC firmware shows up as `/dev/ttyACM*` and any
//!   terminal program can open it.
//! - `--host cdc` runs picoem's own CDC-ACM host and bridges the serial
//!   data to one TCP client at a time. It needs no kernel support, so it
//!   also works in a container.
//!
//! The firmware is an ELF. SRAM images, built as pico-sdk `no_flash`,
//! run in both execution models; flash images run in the Serial model.
//! The cores start at the vector table named `__vectors`, with the bootrom
//! loaded for its function table. On the RP2350 in the Serial model the
//! bootrom's core 1 launch handshake is stood in for, so firmware that calls
//! `multicore_launch_core1` runs both cores.
//!
//! The emulator runs in chunks of `--chunk-us` emulated microseconds and
//! the USB host is polled after each one. Emulated time is the cycle count
//! at `--mhz`. By default the run is paced so emulated time does not pass
//! wall time, which suits a live terminal; `--unpaced` runs flat out.
//!
//! Output lines: `usb:` host events, `usbterm ready:` once the device can
//! be attached or the TCP port has a device behind it, `status:` every
//! `--status-s` wall seconds, and `summary:` at the end of a `--seconds`
//! run.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

use picoem_common::usb::cdc_host::CdcHost;
use picoem_common::usb::usbip::{ServerState, UsbIpServer};
use picoem_common::usb::UsbHost;

fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1);
}

// ---- ELF ---------------------------------------------------------------------

fn u16le(b: &[u8], o: usize) -> usize {
    u16::from_le_bytes([b[o], b[o + 1]]) as usize
}

fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

struct Elf {
    /// Loadable segments: physical address and file bytes.
    segments: Vec<(u32, Vec<u8>)>,
    symbols: HashMap<String, (u32, u32)>,
}

fn read_elf(b: &[u8]) -> Result<Elf, String> {
    if b.len() < 52 || &b[..4] != b"\x7fELF" || b[4] != 1 || b[5] != 1 {
        return Err("not a 32-bit little-endian ELF".into());
    }
    let (phoff, phentsize, phnum) = (u32le(b, 0x1C) as usize, u16le(b, 0x2A), u16le(b, 0x2C));
    let mut segments = Vec::new();
    for i in 0..phnum {
        let p = phoff + i * phentsize;
        if p + 32 > b.len() {
            return Err("program header past the end".into());
        }
        let (kind, off, paddr, filesz) = (u32le(b, p), u32le(b, p + 4) as usize, u32le(b, p + 12), u32le(b, p + 16) as usize);
        if kind == 1 && filesz > 0 {
            if off + filesz > b.len() {
                return Err("segment past the end".into());
            }
            segments.push((paddr, b[off..off + filesz].to_vec()));
        }
    }
    let (shoff, shentsize, shnum) = (u32le(b, 0x20) as usize, u16le(b, 0x2E), u16le(b, 0x30));
    let mut symbols = HashMap::new();
    for i in 0..shnum {
        let s = shoff + i * shentsize;
        if s + 40 > b.len() || u32le(b, s + 4) != 2 {
            continue;
        }
        let (off, size, link) = (u32le(b, s + 16) as usize, u32le(b, s + 20) as usize, u32le(b, s + 24) as usize);
        let st = shoff + link * shentsize;
        if st + 40 > b.len() {
            continue;
        }
        let stroff = u32le(b, st + 16) as usize;
        for k in 0..size / 16 {
            let e = off + k * 16;
            if e + 16 > b.len() {
                break;
            }
            let name_at = stroff + u32le(b, e) as usize;
            let end = b[name_at..].iter().position(|&c| c == 0).map_or(name_at, |n| name_at + n);
            let name = String::from_utf8_lossy(&b[name_at..end]).to_string();
            if !name.is_empty() {
                symbols.insert(name, (u32le(b, e + 4), u32le(b, e + 8)));
            }
        }
    }
    Ok(Elf { segments, symbols })
}

impl Elf {
    /// The function symbol holding `addr`, as name+offset.
    fn symbolize(&self, addr: u32) -> String {
        let mut best: Option<(&str, u32)> = None;
        for (name, &(v, size)) in &self.symbols {
            let v = v & !1;
            if addr >= v && (addr < v + size.max(1)) && best.is_none_or(|(_, b)| v > b) {
                best = Some((name, v));
            }
        }
        match best {
            Some((n, v)) => format!("{n}+0x{:x}", addr - v),
            None => format!("0x{addr:08x}"),
        }
    }

    fn word(&self, addr: u32) -> Option<u32> {
        for (base, data) in &self.segments {
            if addr >= *base && (addr - base) as usize + 4 <= data.len() {
                return Some(u32le(data, (addr - base) as usize));
            }
        }
        None
    }

    fn vectors(&self) -> Result<(u32, u32, u32), String> {
        let v = self.symbols.get("__vectors").map(|s| s.0).ok_or("no __vectors symbol in the ELF")?;
        let sp = self.word(v).ok_or("vector table is not in a loaded segment")?;
        let pc = self.word(v + 4).ok_or("vector table is not in a loaded segment")?;
        Ok((v, sp, pc))
    }
}

// ---- chips -----------------------------------------------------------------

trait Chip {
    /// Run about `cycles` cycles; returns the cycles run.
    fn run(&mut self, cycles: u64) -> Result<u64, String>;
    fn plug(&mut self);
    fn poll(&mut self, host: &mut dyn UsbHost, now_us: u64) -> bool;
    fn pc(&self, core: usize) -> Option<u32>;
    fn mmio(&mut self, addr: u32) -> u32;
    /// Engine counters for the status line, empty where none apply.
    fn engine(&self) -> String {
        String::new()
    }
}

struct Rp2040 {
    emu: rp2040_emu::Emulator,
}

impl Rp2040 {
    fn new(elf: &Elf, rom: &[u8], q: u32, threaded: bool) -> Result<Self, String> {
        let model = if threaded { rp2040_emu::ExecutionModel::Threaded } else { rp2040_emu::ExecutionModel::Serial };
        let mut emu = rp2040_emu::EmulatorBuilder::new(rp2040_emu::Config::default())
            .step_quantum(q)
            .execution(model)
            .build()
            .map_err(|e| format!("{e:?}"))?;
        emu.load_bootrom(rom);
        emu.reset();
        let mut flash = Vec::new();
        for (addr, data) in &elf.segments {
            match addr >> 28 {
                0x2 => emu.load_image(*addr, data),
                0x1 => {
                    let off = (addr & 0x00FF_FFFF) as usize;
                    if flash.len() < off + data.len() {
                        flash.resize(off + data.len(), 0xFF);
                    }
                    flash[off..off + data.len()].copy_from_slice(data);
                }
                _ => {}
            }
        }
        if !flash.is_empty() {
            if threaded {
                return Err("the RP2040 Threaded model runs SRAM images only; build the firmware no_flash".into());
            }
            emu.load_flash(&flash);
        }
        let (vt, sp, pc) = elf.vectors()?;
        for c in 0..2 {
            let core = emu.core_mut(c);
            core.regs.msp = sp;
            core.regs.r[13] = sp;
            core.regs.set_pc(pc & !1);
            emu.bus.ppb[c].vtor = vt;
        }
        emu.halt_core1();
        Ok(Rp2040 { emu })
    }
}

impl Chip for Rp2040 {
    fn run(&mut self, cycles: u64) -> Result<u64, String> {
        self.emu.run(cycles).map_err(|e| format!("{e:?}"))
    }
    fn plug(&mut self) {
        self.emu.usb_plug(true);
    }
    fn poll(&mut self, host: &mut dyn UsbHost, now_us: u64) -> bool {
        self.emu.usb_host_poll(host, now_us)
    }
    fn pc(&self, core: usize) -> Option<u32> {
        self.emu.live_pc(core)
    }
    fn mmio(&mut self, addr: u32) -> u32 {
        self.emu.mmio_read32(addr)
    }
    fn engine(&self) -> String {
        if self.emu.execution_model() != rp2040_emu::ExecutionModel::Serial {
            return String::new();
        }
        let i = &self.emu.idle;
        format!("; idle skipped {} cycles, blocks {:?}, jit {}", i.skipped_cycles[0] + i.skipped_cycles[1],
                self.emu.blocks.mode, self.emu.blocks.jit)
    }
}

const BX_LR: [u8; 2] = [0x70, 0x47];

struct Rp2350 {
    emu: rp2350_emu::Emulator,
    /// Cycle count after the last run: this chip's `run` returns the
    /// count itself, not the cycles it ran.
    at: u64,
    threaded: bool,
    /// Words core 0 has sent toward the bootrom's core 1 wait loop.
    core1_words: Vec<u32>,
    core1_running: bool,
}

impl Rp2350 {
    /// The bootrom is skipped: core0 starts from the vector table, core1
    /// stays halted, and the bootrom's own work that the SDK relies on is
    /// stood in for: RCP salts, coprocessor access, the BOOTRAM XIP setup
    /// slot, the QMI quad-read setup, and the BOOTRAM lock status, by returning at once from
    /// `runtime_init_bootrom_locking_enable`.
    fn new(elf: &Elf, rom: &[u8], q: u32, threaded: bool) -> Result<Self, String> {
        let model = if threaded { rp2350_emu::ExecutionModel::Threaded } else { rp2350_emu::ExecutionModel::Serial };
        let mut emu = rp2350_emu::EmulatorBuilder::new(rp2350_emu::Config::default())
            .step_quantum(q)
            .execution(model)
            .build()
            .map_err(|e| format!("{e:?}"))?;
        emu.load_bootrom(rom);
        emu.reset();
        // Quanta end on TIMER alarm matches, so alarm IRQs keep their exact
        // cycle at any quantum.
        emu.bus.deadline_quanta = !threaded;
        let patch = elf.symbols.get("runtime_init_bootrom_locking_enable").copied();
        let mut flash = Vec::new();
        for (addr, data) in &elf.segments {
            let mut data = data.clone();
            if let Some((s, size)) = patch {
                let s = s & !1;
                if size >= 2 && s >= *addr && ((s - addr) as usize) + 2 <= data.len() {
                    let o = (s - addr) as usize;
                    data[o..o + 2].copy_from_slice(&BX_LR);
                }
            }
            match addr >> 28 {
                0x2 => emu.load_image(*addr, &data),
                0x1 => {
                    let off = (addr & 0x00FF_FFFF) as usize;
                    if flash.len() < off + data.len() {
                        flash.resize(off + data.len(), 0xFF);
                    }
                    flash[off..off + data.len()].copy_from_slice(&data);
                }
                _ => {}
            }
        }
        if !flash.is_empty() {
            emu.load_flash(&flash);
        }
        emu.bus.seed_bootram_xip_setup();
        emu.qmi_preset(rp2350_emu::peripherals::xip_timing::QmiPreset::Pico2Sdk);
        emu.core_mut(1).halt();
        emu.bus.atomics.rcp_salt_set(0, 0x1357_9bdf);
        emu.bus.atomics.rcp_salt_set(1, 0x2468_ace0);
        for i in 0..2 {
            let c = emu.core_mut(i);
            c.ppb.cpacr |= 0x0000_CD03;
            c.regs.faultmask = 0;
            c.regs.primask = 0;
        }
        let (vt, sp, pc) = elf.vectors()?;
        let c = emu.core_mut(0);
        c.ppb.vtor = vt;
        c.regs.r[13] = sp;
        c.regs.msp = sp;
        c.regs.set_pc(pc & !1);
        Ok(Rp2350 { emu, at: 0, threaded, core1_words: Vec::new(), core1_running: false })
    }

    /// Stand-in for the bootrom's core 1 wait loop: echo each FIFO word back
    /// to core 0 and start core 1 when the {0, 0, 1, vtor, sp, entry}
    /// sequence ends. Serial model only, where the bus holds the SIO.
    fn core1_handshake(&mut self) {
        if self.threaded || self.core1_running {
            return;
        }
        while !self.emu.bus.sio.fifo_0to1_snapshot().is_empty() {
            let w = self.emu.bus.sio.read32(0x58, 1);
            self.emu.bus.sio.write32(0x54, w, 1);
            self.emu.bus.atomics.set_event_flag(0);
            if w == 0 && self.core1_words.len() >= 3 {
                self.core1_words.clear();
            }
            self.core1_words.push(w);
            if self.core1_words.len() == 6 && self.core1_words[..3] == [0, 0, 1] {
                let (vt, sp, entry) = (self.core1_words[3], self.core1_words[4], self.core1_words[5]);
                let c = self.emu.core_mut(1);
                c.regs.faultmask = 0;
                c.regs.primask = 0;
                c.ppb.vtor = vt;
                c.regs.r[13] = sp;
                c.regs.msp = sp;
                c.regs.set_pc(entry & !1);
                c.wake();
                self.core1_running = true;
                println!("usbterm: core 1 launched at {entry:#010x}");
                return;
            }
        }
    }
}

impl Chip for Rp2350 {
    fn run(&mut self, cycles: u64) -> Result<u64, String> {
        let now = self.emu.run(cycles).map_err(|e| format!("{e:?}"))?;
        self.core1_handshake();
        let ran = now.saturating_sub(self.at);
        self.at = now;
        Ok(ran)
    }
    fn plug(&mut self) {
        self.emu.usb_plug(true);
    }
    fn poll(&mut self, host: &mut dyn UsbHost, now_us: u64) -> bool {
        self.emu.usb_host_poll(host, now_us)
    }
    fn pc(&self, core: usize) -> Option<u32> {
        self.emu.live_pc(core)
    }
    fn mmio(&mut self, addr: u32) -> u32 {
        self.emu.mmio_read32(addr)
    }
    fn engine(&self) -> String {
        if self.threaded {
            return String::new();
        }
        let skipped = self.emu.core(0).counters.idle_skipped_cycles + self.emu.core(1).counters.idle_skipped_cycles;
        format!("; idle skipped {skipped} cycles")
    }
}

// ---- the CDC host bridged to TCP --------------------------------------------

struct CdcBridge {
    host: CdcHost,
    listener: TcpListener,
    client: Option<TcpStream>,
    to_dev: u64,
    to_host: u64,
    trace: bool,
}

impl CdcBridge {
    fn pump(&mut self, now_us: u64) {
        if self.client.is_none() {
            if let Ok((c, peer)) = self.listener.accept() {
                let _ = c.set_nonblocking(true);
                let _ = c.set_nodelay(true);
                println!("tcp: client {peer}");
                self.client = Some(c);
            }
        }
        let mut drop_client = false;
        if let Some(c) = self.client.as_mut() {
            let mut buf = [0u8; 4096];
            loop {
                match c.read(&mut buf) {
                    Ok(0) => {
                        drop_client = true;
                        break;
                    }
                    Ok(n) => {
                        if self.trace {
                            println!("data: {now_us} us to device {:?}", String::from_utf8_lossy(&buf[..n]));
                        }
                        self.host.write(&buf[..n]);
                        self.to_dev += n as u64;
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => {
                        drop_client = true;
                        break;
                    }
                }
            }
            let rx = self.host.take_rx();
            if !rx.is_empty() {
                if self.trace {
                    println!("data: {now_us} us to client {:?}", String::from_utf8_lossy(&rx));
                }
                self.to_host += rx.len() as u64;
                let _ = c.set_nonblocking(false);
                if c.write_all(&rx).is_err() {
                    drop_client = true;
                }
                let _ = c.set_nonblocking(true);
            }
        } else {
            let _ = self.host.take_rx();
        }
        if drop_client {
            println!("tcp: client gone");
            self.client = None;
        }
    }
}

enum Host {
    UsbIp(UsbIpServer),
    Cdc(CdcBridge),
}

impl Host {
    fn as_host(&mut self) -> &mut dyn UsbHost {
        match self {
            Host::UsbIp(s) => s,
            Host::Cdc(b) => &mut b.host,
        }
    }
    fn log(&self) -> &[String] {
        match self {
            Host::UsbIp(s) => &s.log,
            Host::Cdc(b) => &b.host.log,
        }
    }
    fn error(&self) -> Option<&String> {
        match self {
            Host::UsbIp(s) => s.error.as_ref(),
            Host::Cdc(b) => b.host.error.as_ref(),
        }
    }
    fn ready(&self) -> bool {
        match self {
            Host::UsbIp(s) => s.state == ServerState::Exported,
            Host::Cdc(b) => b.host.is_ready(),
        }
    }
    fn stats(&self) -> String {
        match self {
            Host::UsbIp(s) => {
                let t = &s.stats;
                format!(
                    "usbip clients {}, urbs {}, unlinks {}, {} B out, {} B in, naks {}, stalls {}, seq errors {}",
                    t.clients, t.urbs, t.unlinks, t.bulk_out_bytes, t.bulk_in_bytes, t.naks, t.stalls, t.seq_errors
                )
            }
            Host::Cdc(b) => {
                let t = &b.host.stats;
                format!(
                    "cdc {} B to device, {} B to client, {} bulk OUT packets, {} bulk IN packets, naks {}, seq errors {}",
                    b.to_dev, b.to_host, t.bulk_out_packets, t.bulk_in_packets, t.naks, t.seq_errors
                )
            }
        }
    }
}

// ---- command line ------------------------------------------------------------

struct Args {
    chip: String,
    elf: String,
    rom: String,
    threaded: bool,
    quantum: u32,
    chunk_us: u64,
    mhz: u64,
    host: String,
    listen: SocketAddr,
    seconds: f64,
    paced: bool,
    status_s: f64,
    watch: Vec<u32>,
    trace_data: bool,
}

const USAGE: &str = "usage: picoem-usbterm --chip rp2040|rp2350 --elf FW.elf [--rom BOOTROM] [--model serial|threaded]
    [--host usbip|cdc] [--listen ADDR:PORT] [--quantum CYCLES] [--chunk-us US] [--mhz MHZ]
    [--seconds EMULATED_S] [--unpaced] [--status-s WALL_S] [--watch ADDR,ADDR...] [--trace-data]
  --host usbip  export the device over USB/IP, default listen 127.0.0.1:3240
  --host cdc    picoem's CDC host bridged to one TCP client, default listen 127.0.0.1:5200
  --quantum     cycles per core slice, default 1024 on the RP2040 and 8192 on the RP2350, where
                idle skip needs the longer slice to keep real time
  --watch       registers read as core 0 would and printed on each status line; reads with
                side effects, such as FIFO pops, have them
  --trace-data  with --host cdc, print each chunk to and from the device with its emulated time";

fn parse_args() -> Args {
    let mut a = std::env::args().skip(1);
    let (mut chip, mut elf, mut rom, mut model, mut host, mut listen) = (None, None, None, "serial".to_string(), "usbip".to_string(), None);
    let (mut quantum, mut chunk_us, mut mhz, mut seconds, mut paced, mut status_s) = (0u32, 1000u64, 0u64, 0f64, true, 10f64);
    let mut watch = Vec::new();
    let mut trace_data = false;
    while let Some(k) = a.next() {
        let mut v = || a.next().unwrap_or_else(|| fail(&format!("{k} needs a value\n{USAGE}")));
        match k.as_str() {
            "--chip" => chip = Some(v()),
            "--elf" => elf = Some(v()),
            "--rom" => rom = Some(v()),
            "--model" => model = v(),
            "--host" => host = v(),
            "--listen" => listen = Some(v()),
            "--quantum" => quantum = v().parse().unwrap_or_else(|_| fail("--quantum: a number")),
            "--chunk-us" => chunk_us = v().parse().unwrap_or_else(|_| fail("--chunk-us: a number")),
            "--mhz" => mhz = v().parse().unwrap_or_else(|_| fail("--mhz: a number")),
            "--seconds" => seconds = v().parse().unwrap_or_else(|_| fail("--seconds: a number")),
            "--status-s" => status_s = v().parse().unwrap_or_else(|_| fail("--status-s: a number")),
            "--unpaced" => paced = false,
            "--trace-data" => trace_data = true,
            "--watch" => {
                for w in v().split(',') {
                    let w = w.trim().trim_start_matches("0x");
                    watch.push(u32::from_str_radix(w, 16).unwrap_or_else(|_| fail("--watch: hex addresses")));
                }
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            _ => fail(&format!("unknown argument {k}\n{USAGE}")),
        }
    }
    let chip = chip.unwrap_or_else(|| fail(USAGE));
    let roms = env!("CARGO_MANIFEST_DIR").to_string() + "/../../roms";
    let rom = rom.unwrap_or_else(|| {
        match chip.as_str() {
            "rp2040" => format!("{roms}/rp2040/bootrom-rp2040-b2.bin"),
            "rp2350" => format!("{roms}/rp2350/bootrom-combined.bin"),
            _ => fail("--chip: rp2040 or rp2350"),
        }
    });
    if mhz == 0 {
        mhz = if chip == "rp2040" { 125 } else { 150 };
    }
    if quantum == 0 {
        quantum = if chip == "rp2040" { 1024 } else { 8192 };
    }
    let threaded = match model.as_str() {
        "serial" => false,
        "threaded" => true,
        _ => fail("--model: serial or threaded"),
    };
    let default_listen = if host == "cdc" { "127.0.0.1:5200" } else { "127.0.0.1:3240" };
    let listen = listen.unwrap_or_else(|| default_listen.into()).parse().unwrap_or_else(|_| fail("--listen: ADDR:PORT"));
    if host != "usbip" && host != "cdc" {
        fail("--host: usbip or cdc");
    }
    Args { chip, elf: elf.unwrap_or_else(|| fail(USAGE)), rom, threaded, quantum: quantum.max(1), chunk_us: chunk_us.max(1), mhz, host, listen, seconds, paced, status_s, watch, trace_data }
}

fn main() {
    let a = parse_args();
    let elf_bytes = std::fs::read(&a.elf).unwrap_or_else(|e| fail(&format!("{}: {e}", a.elf)));
    let elf = read_elf(&elf_bytes).unwrap_or_else(|e| fail(&format!("{}: {e}", a.elf)));
    let rom = std::fs::read(&a.rom).unwrap_or_else(|e| fail(&format!("{}: {e}", a.rom)));
    let mut chip: Box<dyn Chip> = match a.chip.as_str() {
        "rp2040" => Box::new(Rp2040::new(&elf, &rom, a.quantum, a.threaded).unwrap_or_else(|e| fail(&e))),
        "rp2350" => Box::new(Rp2350::new(&elf, &rom, a.quantum, a.threaded).unwrap_or_else(|e| fail(&e))),
        _ => fail("--chip: rp2040 or rp2350"),
    };
    let mut host = match a.host.as_str() {
        "usbip" => Host::UsbIp(UsbIpServer::bind(a.listen).unwrap_or_else(|e| fail(&format!("usbip {}: {e}", a.listen)))),
        _ => {
            let listener = TcpListener::bind(a.listen).unwrap_or_else(|e| fail(&format!("tcp {}: {e}", a.listen)));
            let _ = listener.set_nonblocking(true);
            Host::Cdc(CdcBridge { host: CdcHost::new(), listener, client: None, to_dev: 0, to_host: 0, trace: a.trace_data })
        }
    };
    let model = if a.threaded { "threaded" } else { "serial" };
    println!(
        "usbterm: {} {} model, quantum {}, {} host on {}, {}",
        a.chip, model, a.quantum, a.host, a.listen, if a.paced { "paced to wall time" } else { "unpaced" }
    );
    let _ = std::io::stdout().flush();

    chip.plug();
    let chunk_cycles = a.chunk_us * a.mhz;
    let start = Instant::now();
    let mut cycles = 0u64;
    let mut reported = 0usize;
    let mut announced = false;
    let mut next_status = a.status_s;
    let (mut last_emu, mut last_wall) = (0f64, 0f64);
    loop {
        // Paced: while emulated time is ahead of wall time, only the host
        // runs, so the socket stays served.
        let ahead = a.paced && (cycles / a.mhz) as f64 / 1e6 > start.elapsed().as_secs_f64();
        if ahead {
            std::thread::sleep(Duration::from_millis(1));
        } else {
            let ran = chip.run(chunk_cycles).unwrap_or_else(|e| fail(&format!("emulator at cycle {cycles}: {e}")));
            cycles += ran;
        }
        let now_us = cycles / a.mhz;
        chip.poll(host.as_host(), now_us);
        if let Host::Cdc(b) = &mut host {
            b.pump(now_us);
        }
        while reported < host.log().len() {
            println!("usb: {}", host.log()[reported]);
            reported += 1;
        }
        if let Some(e) = host.error() {
            fail(&format!("USB host: {e}"));
        }
        if host.ready() && !announced {
            announced = true;
            match &host {
                Host::UsbIp(s) => println!(
                    "usbterm ready: usbip {} busid {}, attach with: usbip attach -r {} -b {}",
                    a.listen, s.busid, a.listen.ip(), s.busid
                ),
                Host::Cdc(b) => println!(
                    "usbterm ready: tcp {}, device {:04x}:{:04x} '{}'",
                    a.listen, b.host.info.vid, b.host.info.pid, b.host.info.product
                ),
            }
        }
        let _ = std::io::stdout().flush();
        let emu_s = now_us as f64 / 1e6;
        let wall = start.elapsed().as_secs_f64();
        if a.status_s > 0.0 && wall >= next_status {
            next_status += a.status_s;
            let pcs: Vec<String> = (0..2).map(|c| chip.pc(c).map_or("-".into(), |pc| elf.symbolize(pc))).collect();
            let regs: Vec<String> = a.watch.iter().map(|&w| format!("{w:08x}={:08x}", chip.mmio(w))).collect();
            let pace = (emu_s - last_emu) / (wall - last_wall).max(1e-9);
            (last_emu, last_wall) = (emu_s, wall);
            println!(
                "status: {emu_s:.2} s emulated in {wall:.1} s wall = {:.2}x, last interval {pace:.2}x; core0 at {}, core1 at {}; {}{}{}{}",
                emu_s / wall.max(1e-9), pcs[0], pcs[1], host.stats(), chip.engine(),
                if regs.is_empty() { "" } else { "; " }, regs.join(" ")
            );
        }
        if a.seconds > 0.0 && emu_s >= a.seconds {
            println!("summary: {emu_s:.2} s emulated in {wall:.1} s wall = {:.2}x; {}", emu_s / wall.max(1e-9), host.stats());
            break;
        }
    }
}
