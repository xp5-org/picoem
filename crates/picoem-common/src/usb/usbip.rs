//! USB/IP server for the emulated USB device, so a Linux host can attach
//! it with `usbip attach` and use it through its own drivers, `cdc_acm`
//! and `/dev/ttyACM*` for a CDC device.
//!
//! The server is a [`UsbHost`]: the harness calls [`UsbIpServer::poll`]
//! through the chip's `usb_host_poll` between emulator runs, with the
//! current emulated time. Each poll accepts a client, reads and answers
//! USB/IP requests without blocking, and runs the URBs the client queued
//! as bus transactions on the controller.
//!
//! Before it is exported the device is brought up as a host port would:
//! 100 ms connect debounce, 10 ms bus reset, GET_DESCRIPTOR device at
//! address 0, SET_ADDRESS, then the device and whole configuration
//! descriptors, which fill the OP_REP_DEVLIST and OP_REP_IMPORT replies.
//! The importing kernel then enumerates the device again; `vhci_hcd`
//! answers SET_ADDRESS itself, and every other request is forwarded here
//! and run against the address given during bring-up.
//!
//! Bus timing is the same as [`super::cdc_host::CdcHost`]: a SOF every
//! 1 ms frame and one transaction per [`slot_us`] of its size. A URB that
//! NAKs is not tried again in the same poll, since the device cannot
//! change before the firmware runs. Interrupt endpoints are polled at most
//! once per frame. Data toggles are kept per endpoint and return to DATA0
//! on SET_CONFIGURATION, SET_INTERFACE and CLEAR_FEATURE ENDPOINT_HALT.
//!
//! Protocol: USB/IP version 1.1.1, as `drivers/usb/usbip` in Linux and
//! `Documentation/usb/usbip_protocol.rst` describe it. Isochronous URBs
//! are refused with `-EINVAL`.

use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};

use super::cdc_host::slot_us;
use super::{UsbCtrl, UsbHost, UsbResp};

const USBIP_VERSION: u16 = 0x0111;
const OP_REQ_DEVLIST: u16 = 0x8005;
const OP_REP_DEVLIST: u16 = 0x0005;
const OP_REQ_IMPORT: u16 = 0x8003;
const OP_REP_IMPORT: u16 = 0x0003;
const CMD_SUBMIT: u32 = 1;
const CMD_UNLINK: u32 = 2;
const RET_SUBMIT: u32 = 3;
const RET_UNLINK: u32 = 4;
const URB_ZERO_PACKET: u32 = 0x0040;
const USB_SPEED_FULL: u32 = 2;

const EPIPE: i32 = -32;
const EPROTO: i32 = -71;
const EINVAL: i32 = -22;
const ECONNRESET: i32 = -104;
const ESHUTDOWN: i32 = -108;
const ETIME: i32 = -62;

/// A control transfer that takes longer than this in emulated time fails.
const CTRL_TIMEOUT_US: u64 = 5_000_000;

/// Where the server is in bringing the device up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServerState {
    /// No pull-up seen.
    Detached,
    /// Pull-up seen at this time, debouncing.
    Debounce(u64),
    /// Bus reset held until this time.
    Reset(u64),
    /// Reading the descriptors.
    Probing,
    /// Descriptors read: listed and importable.
    Exported,
    /// Bring-up failed, see `error`.
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Setup,
    DataIn,
    DataOut,
    StatusIn,
    StatusOut,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Probe {
    DevDesc8,
    SetAddress,
    AddressWait(u64),
    DevDesc,
    ConfHeader,
    ConfAll,
}

/// One URB, from the client or from bring-up when `seqnum` is `None`.
struct Urb {
    seqnum: Option<u32>,
    ep: u8,
    dir_in: bool,
    interrupt: bool,
    setup: [u8; 8],
    len: usize,
    out: Vec<u8>,
    pos: usize,
    got: Vec<u8>,
    zlp: bool,
    stage: Stage,
    toggle: u8,
    started_us: u64,
    /// Poll count of the last NAK, so the URB waits for the firmware.
    nak_poll: u64,
    /// Frame of the last interrupt poll.
    int_frame: Option<u16>,
}

/// Bus traffic counters.
#[derive(Clone, Debug, Default)]
pub struct ServerStats {
    pub urbs: u64,
    pub unlinks: u64,
    pub control_transfers: u64,
    pub bulk_out_bytes: u64,
    pub bulk_in_bytes: u64,
    pub naks: u64,
    pub stalls: u64,
    pub seq_errors: u64,
    pub clients: u64,
}

/// USB/IP server for one device. See module docs.
pub struct UsbIpServer {
    pub state: ServerState,
    /// Address given to the device during bring-up.
    pub address: u8,
    /// Bus id the device is listed and imported as.
    pub busid: String,
    /// Device descriptor read during bring-up.
    pub dev_desc: Vec<u8>,
    /// Whole configuration descriptor read during bring-up.
    pub conf_desc: Vec<u8>,
    pub stats: ServerStats,
    /// One line per bring-up step and client event.
    pub log: Vec<String>,
    pub error: Option<String>,
    listener: TcpListener,
    client: Option<TcpStream>,
    imported: bool,
    inbuf: Vec<u8>,
    outbuf: Vec<u8>,
    probe: Probe,
    urbs: Vec<Urb>,
    /// Next URB to try, round robin.
    rr: usize,
    /// Data toggles, `[ep][0 = OUT, 1 = IN]`.
    toggles: [[u8; 2]; 16],
    frame: u16,
    next_frame_us: u64,
    next_txn_us: u64,
    polls: u64,
}

fn setup_pkt(bm: u8, req: u8, value: u16, index: u16, len: u16) -> [u8; 8] {
    let v = value.to_le_bytes();
    let i = index.to_le_bytes();
    let l = len.to_le_bytes();
    [bm, req, v[0], v[1], i[0], i[1], l[0], l[1]]
}

fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn put_fixed(out: &mut Vec<u8>, s: &str, n: usize) {
    let mut b = s.as_bytes().to_vec();
    b.resize(n, 0);
    b[n - 1] = 0;
    out.extend_from_slice(&b);
}

impl UsbIpServer {
    /// Listen on `addr`; port 3240 is the USB/IP default.
    pub fn bind(addr: SocketAddr) -> std::io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            state: ServerState::Detached,
            address: 5,
            busid: "1-1".into(),
            dev_desc: Vec::new(),
            conf_desc: Vec::new(),
            stats: ServerStats::default(),
            log: Vec::new(),
            error: None,
            listener,
            client: None,
            imported: false,
            inbuf: Vec::new(),
            outbuf: Vec::new(),
            probe: Probe::DevDesc8,
            urbs: Vec::new(),
            rr: 0,
            toggles: [[0; 2]; 16],
            frame: 0,
            next_frame_us: 0,
            next_txn_us: 0,
            polls: 0,
        })
    }

    /// The address the server listens on.
    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// True while a client has the device imported.
    pub fn is_imported(&self) -> bool {
        self.imported
    }

    /// URBs queued and not yet completed.
    pub fn urbs_pending(&self) -> usize {
        self.urbs.len()
    }

    fn fail(&mut self, msg: String) {
        self.log.push(format!("failed: {msg}"));
        self.error = Some(msg);
        self.state = ServerState::Failed;
    }

    // ---- bring-up --------------------------------------------------------

    fn probe_urb(&mut self, now: u64, setup: [u8; 8]) {
        let len = u16::from_le_bytes([setup[6], setup[7]]) as usize;
        self.urbs.push(Urb {
            seqnum: None,
            ep: 0,
            dir_in: setup[0] & 0x80 != 0,
            interrupt: false,
            setup,
            len,
            out: Vec::new(),
            pos: 0,
            got: Vec::new(),
            zlp: false,
            stage: Stage::Setup,
            toggle: 0,
            started_us: now,
            nak_poll: u64::MAX,
            int_frame: None,
        });
    }

    fn issue_probe(&mut self, now: u64) {
        let s = match self.probe {
            Probe::DevDesc8 => setup_pkt(0x80, 6, 0x0100, 0, 64),
            Probe::SetAddress => setup_pkt(0x00, 5, self.address as u16, 0, 0),
            Probe::AddressWait(_) => return,
            Probe::DevDesc => setup_pkt(0x80, 6, 0x0100, 0, 18),
            Probe::ConfHeader => setup_pkt(0x80, 6, 0x0200, 0, 9),
            Probe::ConfAll => {
                let total = if self.conf_desc.len() >= 4 { u16::from_le_bytes([self.conf_desc[2], self.conf_desc[3]]) } else { 9 };
                setup_pkt(0x80, 6, 0x0200, 0, total)
            }
        };
        self.probe_urb(now, s);
    }

    fn probe_done(&mut self, now: u64, d: Vec<u8>) {
        self.probe = match self.probe {
            Probe::DevDesc8 => {
                self.log.push(format!("device descriptor at address 0: {} bytes", d.len()));
                Probe::SetAddress
            }
            Probe::SetAddress => {
                self.log.push(format!("SET_ADDRESS {}", self.address));
                Probe::AddressWait(now + 2_000)
            }
            Probe::AddressWait(_) => Probe::DevDesc,
            Probe::DevDesc => {
                if d.len() < 18 {
                    self.fail(format!("device descriptor is {} bytes", d.len()));
                    return;
                }
                self.dev_desc = d;
                Probe::ConfHeader
            }
            Probe::ConfHeader => {
                self.conf_desc = d;
                Probe::ConfAll
            }
            Probe::ConfAll => {
                self.conf_desc = d;
                let dd = &self.dev_desc;
                self.log.push(format!(
                    "exported {}: device {:02x}{:02x}:{:02x}{:02x}, configuration {} bytes, {} interfaces",
                    self.busid, dd[9], dd[8], dd[11], dd[10], self.conf_desc.len(), self.interfaces().len()
                ));
                self.state = ServerState::Exported;
                return;
            }
        };
        self.issue_probe(now);
    }

    /// Class, subclass and protocol of each interface at alternate 0.
    fn interfaces(&self) -> Vec<[u8; 3]> {
        let d = &self.conf_desc;
        let mut v = Vec::new();
        let mut i = 0;
        while i + 1 < d.len() {
            let len = d[i] as usize;
            if len < 2 || i + len > d.len() {
                break;
            }
            if d[i + 1] == 4 && len >= 9 && d[i + 3] == 0 {
                v.push([d[i + 5], d[i + 6], d[i + 7]]);
            }
            i += len;
        }
        v
    }

    // ---- USB/IP messages -------------------------------------------------

    fn device_record(&self, out: &mut Vec<u8>) {
        let dd = &self.dev_desc;
        put_fixed(out, &format!("/sys/devices/platform/picoem/usb1/{}", self.busid), 256);
        put_fixed(out, &self.busid, 32);
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(&(self.address as u32).to_be_bytes());
        out.extend_from_slice(&USB_SPEED_FULL.to_be_bytes());
        // idVendor, idProduct, bcdDevice: little-endian in the descriptor.
        for o in [8usize, 10, 12] {
            out.extend_from_slice(&u16::from_le_bytes([dd[o], dd[o + 1]]).to_be_bytes());
        }
        let conf_value = self.conf_desc.get(5).copied().unwrap_or(1);
        out.extend_from_slice(&[dd[4], dd[5], dd[6], conf_value, dd[17], self.interfaces().len() as u8]);
    }

    fn op_header(out: &mut Vec<u8>, code: u16, status: u32) {
        out.extend_from_slice(&USBIP_VERSION.to_be_bytes());
        out.extend_from_slice(&code.to_be_bytes());
        out.extend_from_slice(&status.to_be_bytes());
    }

    /// Answer what the client sent. Returns false when the connection
    /// must close.
    fn handle_input(&mut self, now: u64) -> bool {
        loop {
            if !self.imported {
                if self.inbuf.len() < 8 {
                    return true;
                }
                // Hold requests until the descriptors are in.
                if self.state != ServerState::Exported {
                    return self.state != ServerState::Failed;
                }
                let code = u16::from_be_bytes([self.inbuf[2], self.inbuf[3]]);
                match code {
                    OP_REQ_DEVLIST => {
                        self.inbuf.drain(..8);
                        let mut out = Vec::new();
                        Self::op_header(&mut out, OP_REP_DEVLIST, 0);
                        out.extend_from_slice(&1u32.to_be_bytes());
                        self.device_record(&mut out);
                        for c in self.interfaces() {
                            out.extend_from_slice(&[c[0], c[1], c[2], 0]);
                        }
                        self.outbuf.extend_from_slice(&out);
                        self.log.push("devlist".into());
                    }
                    OP_REQ_IMPORT => {
                        if self.inbuf.len() < 40 {
                            return true;
                        }
                        let busid: Vec<u8> = self.inbuf[8..40].iter().copied().take_while(|&b| b != 0).collect();
                        self.inbuf.drain(..40);
                        let busid = String::from_utf8_lossy(&busid).to_string();
                        let mut out = Vec::new();
                        if busid == self.busid {
                            Self::op_header(&mut out, OP_REP_IMPORT, 0);
                            self.device_record(&mut out);
                            self.imported = true;
                            self.log.push(format!("imported {busid}"));
                        } else {
                            Self::op_header(&mut out, OP_REP_IMPORT, 1);
                            self.log.push(format!("import of unknown bus id {busid}"));
                        }
                        self.outbuf.extend_from_slice(&out);
                    }
                    _ => {
                        self.log.push(format!("unknown request {code:04x}"));
                        return false;
                    }
                }
                continue;
            }
            if self.inbuf.len() < 48 {
                return true;
            }
            let h = &self.inbuf[..48];
            let cmd = be32(h, 0);
            let seqnum = be32(h, 4);
            let dir_in = be32(h, 12) == 1;
            let ep = (be32(h, 16) & 0x0F) as u8;
            match cmd {
                CMD_SUBMIT => {
                    let flags = be32(h, 20);
                    let len = be32(h, 24) as usize;
                    let npackets = be32(h, 32);
                    let interval = be32(h, 36);
                    let mut setup = [0u8; 8];
                    setup.copy_from_slice(&h[40..48]);
                    let out_len = if dir_in { 0 } else { len };
                    if self.inbuf.len() < 48 + out_len {
                        return true;
                    }
                    let out = self.inbuf[48..48 + out_len].to_vec();
                    self.inbuf.drain(..48 + out_len);
                    self.stats.urbs += 1;
                    if npackets != 0 && npackets != 0xFFFF_FFFF {
                        self.ret_submit(seqnum, EINVAL, &[], 0);
                        continue;
                    }
                    self.urbs.push(Urb {
                        seqnum: Some(seqnum),
                        ep,
                        dir_in: if ep == 0 { setup[0] & 0x80 != 0 } else { dir_in },
                        interrupt: ep != 0 && interval != 0,
                        setup,
                        len: if ep == 0 { u16::from_le_bytes([setup[6], setup[7]]) as usize } else { len },
                        out,
                        pos: 0,
                        got: Vec::new(),
                        zlp: flags & URB_ZERO_PACKET != 0,
                        stage: Stage::Setup,
                        toggle: 0,
                        started_us: now,
                        nak_poll: u64::MAX,
                        int_frame: None,
                    });
                }
                CMD_UNLINK => {
                    let victim = be32(h, 20);
                    self.inbuf.drain(..48);
                    self.stats.unlinks += 1;
                    let status = match self.urbs.iter().position(|u| u.seqnum == Some(victim)) {
                        Some(i) => {
                            self.urbs.remove(i);
                            ECONNRESET
                        }
                        None => 0,
                    };
                    let mut out = Vec::with_capacity(48);
                    for v in [RET_UNLINK, seqnum, 0, 0, 0] {
                        out.extend_from_slice(&v.to_be_bytes());
                    }
                    out.extend_from_slice(&status.to_be_bytes());
                    out.resize(48, 0);
                    self.outbuf.extend_from_slice(&out);
                }
                _ => {
                    self.log.push(format!("unknown command {cmd}"));
                    return false;
                }
            }
        }
    }

    fn ret_submit(&mut self, seqnum: u32, status: i32, data: &[u8], actual: usize) {
        let mut out = Vec::with_capacity(48 + data.len());
        for v in [RET_SUBMIT, seqnum, 0, 0, 0] {
            out.extend_from_slice(&v.to_be_bytes());
        }
        out.extend_from_slice(&status.to_be_bytes());
        out.extend_from_slice(&(actual as u32).to_be_bytes());
        out.resize(48, 0);
        out.extend_from_slice(data);
        self.outbuf.extend_from_slice(&out);
    }

    /// Read, answer and flush the client socket; accept one if none.
    fn service_socket(&mut self, now: u64) {
        if self.client.is_none() {
            if let Ok((c, peer)) = self.listener.accept() {
                let _ = c.set_nonblocking(true);
                let _ = c.set_nodelay(true);
                self.log.push(format!("client {peer}"));
                self.stats.clients += 1;
                self.client = Some(c);
            }
        }
        let mut close = false;
        if let Some(c) = self.client.as_mut() {
            let mut buf = [0u8; 16384];
            loop {
                match c.read(&mut buf) {
                    Ok(0) => {
                        close = true;
                        break;
                    }
                    Ok(n) => self.inbuf.extend_from_slice(&buf[..n]),
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    Err(_) => {
                        close = true;
                        break;
                    }
                }
            }
        }
        if !close && !self.handle_input(now) {
            close = true;
        }
        self.flush();
        if close {
            self.drop_client();
        }
    }

    fn flush(&mut self) {
        let Some(c) = self.client.as_mut() else {
            self.outbuf.clear();
            return;
        };
        while !self.outbuf.is_empty() {
            match c.write(&self.outbuf) {
                Ok(0) => break,
                Ok(n) => {
                    self.outbuf.drain(..n);
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(_) => {
                    self.outbuf.clear();
                    break;
                }
            }
        }
    }

    fn drop_client(&mut self) {
        if self.client.take().is_some() {
            self.log.push("client gone".into());
        }
        self.imported = false;
        self.inbuf.clear();
        self.outbuf.clear();
        self.urbs.retain(|u| u.seqnum.is_none());
        self.rr = 0;
    }

    // ---- transactions ----------------------------------------------------

    /// Index of the next URB that may move: first in line for its
    /// endpoint and direction, not NAKed in this poll, and for an
    /// interrupt endpoint not yet polled in this frame.
    fn next_urb(&self) -> Option<usize> {
        let n = self.urbs.len();
        for k in 0..n {
            let i = (self.rr + k) % n;
            let u = &self.urbs[i];
            let key = (u.ep, u.dir_in || u.ep == 0);
            if self.urbs[..i].iter().any(|v| (v.ep, v.dir_in || v.ep == 0) == key) {
                continue;
            }
            if u.nak_poll == self.polls {
                continue;
            }
            if u.interrupt && u.int_frame == Some(self.frame) {
                continue;
            }
            return Some(i);
        }
        None
    }

    fn mps(&self, ep: u8, dir_in: bool) -> usize {
        if ep == 0 {
            return self.dev_desc.get(7).map_or(64, |&m| m.max(8) as usize);
        }
        let d = &self.conf_desc;
        let want = if dir_in { ep | 0x80 } else { ep };
        let mut i = 0;
        while i + 1 < d.len() {
            let len = d[i] as usize;
            if len < 2 || i + len > d.len() {
                break;
            }
            if d[i + 1] == 5 && len >= 7 && d[i + 2] == want {
                return (u16::from_le_bytes([d[i + 4], d[i + 5]]) as usize).clamp(8, 64);
            }
            i += len;
        }
        64
    }

    /// One transaction of URB `i`. Returns the bus time used and, when
    /// the URB finished, its status.
    fn txn(&mut self, dev: &mut UsbCtrl, i: usize, now: u64) -> (u64, Option<i32>) {
        let addr = if self.state == ServerState::Probing && matches!(self.probe, Probe::DevDesc8 | Probe::SetAddress) { 0 } else { self.address };
        let mps = self.mps(self.urbs[i].ep, self.urbs[i].dir_in);
        let polls = self.polls;
        let frame = self.frame;
        let u = &mut self.urbs[i];
        if u.ep != 0 {
            if u.interrupt {
                u.int_frame = Some(frame);
            }
            let slot = if u.dir_in { 1 } else { 0 };
            let toggle = &mut self.toggles[u.ep as usize][slot];
            if u.dir_in {
                return match dev.in_token(addr, u.ep) {
                    UsbResp::Data(d, pid) => {
                        let n = d.len();
                        if pid != *toggle {
                            self.stats.seq_errors += 1;
                            return (slot_us(n), None);
                        }
                        *toggle ^= 1;
                        self.stats.bulk_in_bytes += n as u64;
                        let room = u.len - u.got.len();
                        u.got.extend_from_slice(&d[..n.min(room)]);
                        let done = n < mps || u.got.len() >= u.len;
                        (slot_us(n), if n > room { Some(-75) } else if done { Some(0) } else { None })
                    }
                    UsbResp::Nak => {
                        u.nak_poll = polls;
                        self.stats.naks += 1;
                        (slot_us(0), None)
                    }
                    UsbResp::Stall => {
                        self.stats.stalls += 1;
                        (slot_us(0), Some(EPIPE))
                    }
                    _ => (slot_us(0), Some(EPROTO)),
                };
            }
            let end = (u.pos + mps).min(u.out.len());
            let chunk = u.out[u.pos..end].to_vec();
            return match dev.out_token(addr, u.ep, &chunk, *toggle) {
                UsbResp::Ack => {
                    *toggle ^= 1;
                    self.stats.bulk_out_bytes += chunk.len() as u64;
                    u.pos = end;
                    let sent_zlp = chunk.is_empty();
                    let done = u.pos >= u.out.len() && (sent_zlp || !(u.zlp && chunk.len() == mps));
                    (slot_us(chunk.len()), if done { Some(0) } else { None })
                }
                UsbResp::Nak => {
                    u.nak_poll = polls;
                    self.stats.naks += 1;
                    (slot_us(chunk.len()), None)
                }
                UsbResp::Stall => {
                    self.stats.stalls += 1;
                    (slot_us(chunk.len()), Some(EPIPE))
                }
                _ => (slot_us(chunk.len()), Some(EPROTO)),
            };
        }
        if now.saturating_sub(u.started_us) > CTRL_TIMEOUT_US {
            return (0, Some(ETIME));
        }
        match u.stage {
            Stage::Setup => match dev.setup(addr, &u.setup) {
                UsbResp::Ack => {
                    u.toggle = 1;
                    u.stage = if u.dir_in && u.len > 0 {
                        Stage::DataIn
                    } else if !u.dir_in && !u.out.is_empty() {
                        Stage::DataOut
                    } else {
                        Stage::StatusIn
                    };
                    (slot_us(8), None)
                }
                _ => (slot_us(8), Some(EPROTO)),
            },
            Stage::DataIn => match dev.in_token(addr, 0) {
                UsbResp::Data(d, pid) => {
                    let n = d.len();
                    if pid != u.toggle {
                        self.stats.seq_errors += 1;
                    } else {
                        u.got.extend_from_slice(&d);
                        u.toggle ^= 1;
                        if n < mps || u.got.len() >= u.len {
                            u.got.truncate(u.len);
                            u.stage = Stage::StatusOut;
                        }
                    }
                    (slot_us(n), None)
                }
                UsbResp::Nak => {
                    u.nak_poll = polls;
                    self.stats.naks += 1;
                    (slot_us(0), None)
                }
                UsbResp::Stall => {
                    self.stats.stalls += 1;
                    (slot_us(0), Some(EPIPE))
                }
                _ => (slot_us(0), Some(EPROTO)),
            },
            Stage::DataOut => {
                let end = (u.pos + mps).min(u.out.len());
                let chunk = u.out[u.pos..end].to_vec();
                match dev.out_token(addr, 0, &chunk, u.toggle) {
                    UsbResp::Ack => {
                        u.pos = end;
                        u.toggle ^= 1;
                        if u.pos >= u.out.len() {
                            u.stage = Stage::StatusIn;
                        }
                        (slot_us(chunk.len()), None)
                    }
                    UsbResp::Nak => {
                        u.nak_poll = polls;
                        self.stats.naks += 1;
                        (slot_us(chunk.len()), None)
                    }
                    UsbResp::Stall => {
                        self.stats.stalls += 1;
                        (slot_us(chunk.len()), Some(EPIPE))
                    }
                    _ => (slot_us(chunk.len()), Some(EPROTO)),
                }
            }
            Stage::StatusOut => match dev.out_token(addr, 0, &[], 1) {
                UsbResp::Ack => (slot_us(0), Some(0)),
                UsbResp::Nak => {
                    u.nak_poll = polls;
                    self.stats.naks += 1;
                    (slot_us(0), None)
                }
                UsbResp::Stall => {
                    self.stats.stalls += 1;
                    (slot_us(0), Some(EPIPE))
                }
                _ => (slot_us(0), Some(EPROTO)),
            },
            Stage::StatusIn => match dev.in_token(addr, 0) {
                UsbResp::Data(d, _) if d.is_empty() => (slot_us(0), Some(0)),
                UsbResp::Data(d, _) => (slot_us(d.len()), Some(EPROTO)),
                UsbResp::Nak => {
                    u.nak_poll = polls;
                    self.stats.naks += 1;
                    (slot_us(0), None)
                }
                UsbResp::Stall => {
                    self.stats.stalls += 1;
                    (slot_us(0), Some(EPIPE))
                }
                _ => (slot_us(0), Some(EPROTO)),
            },
        }
    }

    /// Toggles that a finished control request returns to DATA0.
    fn after_control(&mut self, setup: &[u8; 8]) {
        let (bm, req) = (setup[0], setup[1]);
        let value = u16::from_le_bytes([setup[2], setup[3]]);
        let index = u16::from_le_bytes([setup[4], setup[5]]);
        match (bm, req) {
            (0x00, 9) | (0x01, 11) => self.toggles = [[0; 2]; 16],
            (0x02, 1) if value == 0 => {
                let ep = (index & 0x0F) as usize;
                self.toggles[ep][if index & 0x80 != 0 { 1 } else { 0 }] = 0;
            }
            _ => {}
        }
        if (bm, req) == (0x00, 9) {
            self.log.push(format!("SET_CONFIGURATION {value}"));
        }
    }

    fn finish(&mut self, i: usize, now: u64, status: i32) {
        let u = self.urbs.remove(i);
        if self.rr > i {
            self.rr -= 1;
        }
        if u.ep == 0 && status == 0 {
            self.stats.control_transfers += 1;
            self.after_control(&u.setup);
        }
        match u.seqnum {
            None => {
                if status != 0 {
                    let probe = self.probe;
                    self.fail(format!("{probe:?}: request {:02x?} ended with status {status}", u.setup));
                } else {
                    self.probe_done(now, u.got);
                }
            }
            Some(seq) => {
                let actual = if u.dir_in { u.got.len() } else { u.pos };
                let data = if u.dir_in { u.got } else { Vec::new() };
                self.ret_submit(seq, status, &data, actual);
            }
        }
    }

    fn run_bus(&mut self, dev: &mut UsbCtrl, now: u64) -> bool {
        let mut touched = false;
        while now >= self.next_frame_us {
            self.frame = (self.frame + 1) & 0x7FF;
            dev.sof(self.frame);
            touched = true;
            let frame_start = self.next_frame_us;
            self.next_frame_us += 1_000;
            if self.next_txn_us < frame_start + 1 {
                self.next_txn_us = frame_start + 1;
            }
        }
        while self.next_txn_us <= now && self.next_txn_us < self.next_frame_us {
            let t = self.next_txn_us;
            if let Probe::AddressWait(until) = self.probe {
                if self.state == ServerState::Probing {
                    if t < until {
                        break;
                    }
                    self.probe_done(t, Vec::new());
                    continue;
                }
            }
            let Some(i) = self.next_urb() else {
                break;
            };
            let (used, done) = self.txn(dev, i, t);
            touched = true;
            self.rr = i + 1;
            if let Some(status) = done {
                self.finish(i, t, status);
            }
            self.next_txn_us += used.max(1);
        }
        touched
    }
}

impl UsbHost for UsbIpServer {
    fn poll(&mut self, dev: &mut UsbCtrl, now_us: u64) -> bool {
        self.polls += 1;
        let mut touched = false;
        match self.state {
            ServerState::Detached => {
                if dev.device_attached() {
                    self.state = ServerState::Debounce(now_us + 100_000);
                }
            }
            ServerState::Debounce(t) => {
                if !dev.device_attached() {
                    self.state = ServerState::Detached;
                } else if now_us >= t {
                    dev.bus_reset();
                    self.state = ServerState::Reset(now_us + 10_000);
                    touched = true;
                }
            }
            ServerState::Reset(t) => {
                if now_us >= t {
                    self.state = ServerState::Probing;
                    self.next_frame_us = now_us;
                    self.next_txn_us = now_us;
                    self.probe = Probe::DevDesc8;
                    self.urbs.clear();
                    self.issue_probe(now_us);
                }
            }
            _ => {}
        }
        if matches!(self.state, ServerState::Probing | ServerState::Exported) {
            if !dev.device_attached() {
                self.log.push("device detached".into());
                let gone: VecDeque<u32> = self.urbs.iter().filter_map(|u| u.seqnum).collect();
                for seq in gone {
                    self.ret_submit(seq, ESHUTDOWN, &[], 0);
                }
                self.urbs.clear();
                self.state = ServerState::Detached;
            }
        }
        self.service_socket(now_us);
        if matches!(self.state, ServerState::Probing | ServerState::Exported) {
            touched |= self.run_bus(dev, now_us);
        }
        self.flush();
        touched
    }
}
