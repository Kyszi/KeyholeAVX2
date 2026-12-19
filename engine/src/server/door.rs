//! The server's door: each connection is taken, and its request read, on a thread of its own beside the model's. The
//! model serves one request at a time, and a server that took its connections one at a time too answered nobody until
//! the reply it wrote had ended: a program that only asks which model is served waited for it, and one that restarts a
//! server which does not say that it is well would end it in the middle of a long read. So the door answers what needs
//! no model, and the other requests wait in the model's line, in the order they came whole (`next`).
//!
//!   GET /health      503 {"status":"loading"} while the model loads, then 200 {"status":"ok","busy":B,"tune":T}, B
//!                    whether a request is with the model now, T where the load's kernel shapes came from
//!                    (crate::tune::State: tuned, checked, built-in, unverified or none)
//!   GET /v1/models   once the model is loaded, so that a program that waits for this answer waits for the load, as
//!                    code.sh and the app do
//!
//!   POST /keyhole/lan  {"key": KEY, "at": [ADDRESS, ...]}, from this PC's own programs alone: the network's other
//!                    devices are let in with KEY on each ADDRESS of this PC at the door's port, and on no other, while
//!                    the engine runs; without "at", on the addresses as they were; a KEY of "" shuts them out again
//!                    (`switch_lan`). The app sends it as its setting changes, and again with the new addresses as this
//!                    PC's change (another network, a new lease, a VPN), so that neither needs a start of the engine,
//!                    which would drop the context it holds.
//!
//! It also refuses what needs no model to refuse: a web page's request, another device's without the key (`http::refused`),
//! one cut off or too large, an address there is not; and, with 503, a body the server has no room for while it holds
//! those of the requests before it, or that comes beside as many others as it reads at once (`http::HELD_MOST`,
//! `http::READ_AT_ONCE`).

use super::http::{self, error, gone, read_request, reply, Bodies, Hold};
use crate::json::{object, Json};
use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// What a request asks of the model.
pub(super) enum To {
    Chat,     // POST /v1/chat/completions
    Messages, // POST /v1/messages
    Count,    // POST /v1/messages/count_tokens
}

/// A request for the model, read whole, with the connection its answer goes to.
pub(super) struct Asked {
    pub(super) s: TcpStream,
    pub(super) to: To,
    pub(super) body: Vec<u8>,
    pub(super) taken: Instant, // when its connection was taken
    _held: Hold,               // its body's bytes among those the server holds, until it is dropped
}

/// What the door says of the model without asking it, and the request bodies it holds.
#[derive(Default)]
struct Served {
    models: OnceLock<String>, // the answer to GET /v1/models, there once the model is loaded
    tune: OnceLock<&'static str>, // where the load's kernel shapes came from (crate::tune::State::word)
    busy: AtomicBool,         // a request is with the model
    bodies: Arc<Bodies>,      // those being read, those in the model's line and the one with the model
}

/// The network's other devices: the key their programs must send ("": none is let in), the door's port, whether its own
/// listener takes every address of this PC (a start with KEYHOLE_LAN_KEY), the addresses of this PC they are let in on
/// (`at`: None, every one, as a start with the key and without KEYHOLE_LAN_AT; `lets_in`), and the listeners opened for
/// them on a door that took 127.0.0.1 alone (`switch_lan`).
struct Lan {
    key: RwLock<Arc<str>>,
    port: u16,
    wide: bool,
    at: RwLock<Option<Vec<IpAddr>>>,
    opened: Mutex<Vec<Opened>>,
}

/// A listener on one of this PC's addresses for the network's other devices: the flag that ends its thread, and the
/// thread, which looks at the flag every `STEP` (`take`).
struct Opened {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    thread: JoinHandle<()>,
}

/// How often a listener for the network's other devices looks whether it is to end, when no connection comes. It ends
/// by itself: a connection made to wake it, as before, cannot reach an address this PC no longer has, and its thread
/// would wait for good with the address's port held. A connection waits for it that long at most.
const STEP: Duration = Duration::from_millis(50);

/// Whether a connection that came `from` there, to this PC's address `to`, is let in at all: from this PC itself, or to an
/// address of this PC that the network's other devices are let in on (`at`; None: every one). The key is asked after
/// (`http::refused`).
pub(super) fn lets_in(at: Option<&[IpAddr]>, from: IpAddr, to: IpAddr) -> bool {
    from.is_loopback() || at.is_none_or(|at| at.contains(&to))
}

/// The listeners of `opened` on addresses that are not `wanted` ended, each waited for, so that its address's port is free
/// again.
fn close(opened: &mut Vec<Opened>, wanted: &[IpAddr]) {
    let (gone, kept): (Vec<Opened>, Vec<Opened>) = opened.drain(..).partition(|o| !wanted.contains(&o.addr.ip()));
    *opened = kept;
    for o in &gone {
        o.stop.store(true, Relaxed);
    }
    for o in gone {
        let _ = o.thread.join();
    }
}

/// The addresses of `list` other devices may be let in on: IP addresses but 0.0.0.0 and ::, each once. One of this PC's
/// own alone (127.0.0.2) lets in nobody new, since this PC's programs are let in anyway: the door's checks use them.
pub(super) fn addresses<'a>(list: impl Iterator<Item = &'a str>) -> Vec<IpAddr> {
    let mut all: Vec<IpAddr> = Vec::new();
    for ip in list.filter_map(|a| a.trim().parse::<IpAddr>().ok()).filter(|ip| !ip.is_unspecified()) {
        if !all.contains(&ip) {
            all.push(ip);
        }
    }
    all
}

pub struct Door {
    pub(super) at: SocketAddr, // where this PC's programs reach it
    pub(super) lan: bool,      // other devices are answered too, with the key, from the start
    line: Receiver<Asked>,
    served: Arc<Served>,
}

impl Door {
    /// Opens the door on `listener`; `key` is what another device's programs must send, "" where `listener` takes none of
    /// theirs. Opened before the model loads, it says meanwhile that it does. Where `listener` takes every address of this
    /// PC, KEYHOLE_LAN_AT, where set, names the addresses (IPv4 or IPv6, separated by commas; none where empty) that other
    /// devices are let in on, as the app gives those of its home or office network, and not a VPN's or a virtual
    /// machine's; unset, every one.
    pub fn open(listener: TcpListener, key: String) -> io::Result<Door> {
        let at = std::env::var("KEYHOLE_LAN_AT").ok().map(|v| addresses(v.split(',').filter(|a| !a.trim().is_empty())));
        Door::open_at(listener, key, at)
    }

    /// `open`, with the addresses of KEYHOLE_LAN_AT given as `at`.
    pub(super) fn open_at(listener: TcpListener, key: String, at: Option<Vec<IpAddr>>) -> io::Result<Door> {
        let local = listener.local_addr()?;
        let wide = local.ip().is_unspecified();
        let (door_at, (send, line), served) = (SocketAddr::from((Ipv4Addr::LOCALHOST, local.port())), channel(), Arc::new(Served::default()));
        if let Some(only) = at.as_ref().filter(|_| wide && !key.is_empty()) {
            eprintln!("other devices of the network: let in on {} of this PC's addresses (KEYHOLE_LAN_AT), at port {}, with the key", only.len(), local.port());
        }
        let lan = Arc::new(Lan { key: RwLock::new(Arc::from(key.as_str())), port: local.port(), wide, at: RwLock::new(at.filter(|_| wide)), opened: Mutex::default() });
        take(listener, None, send, served.clone(), lan)?;
        Ok(Door { at: door_at, lan: !key.is_empty(), line, served })
    }

    /// The model is loaded, and `models` is the answer to GET /v1/models from now on; `tune`, where its kernel shapes
    /// came from (crate::tune::State::word), what /health says of them.
    pub(super) fn loaded(&self, models: String, tune: &'static str) {
        let _ = self.served.tune.set(tune);
        let _ = self.served.models.set(models);
    }

    /// Waits for the next request for the model; the one before it is done with. A request whose client went away while
    /// it waited is dropped: one that does not stream would take the context from the conversation that holds it before
    /// the server saw that nobody waits for the reply.
    pub(super) fn next(&self) -> Option<Asked> {
        self.served.busy.store(false, Relaxed);
        loop {
            let asked = self.line.recv().ok()?;
            if gone(&asked.s) {
                eprintln!("a request dropped: its client went away while it waited for the one before it");
                continue;
            }
            self.served.busy.store(true, Relaxed);
            return Some(asked);
        }
    }
}

/// Takes the connections of `listener` on a thread of its own, each read and answered on another, until `stop`, where
/// there is one, is set: such a listener does not wait for a connection, and looks at the flag every `STEP`.
fn take(listener: TcpListener, stop: Option<Arc<AtomicBool>>, send: Sender<Asked>, served: Arc<Served>, lan: Arc<Lan>) -> io::Result<JoinHandle<()>> {
    if stop.is_some() {
        listener.set_nonblocking(true)?;
    }
    thread::Builder::new().name("door".into()).spawn(move || loop {
        let ending = || stop.as_ref().is_some_and(|f| f.load(Relaxed));
        if ending() {
            break;
        }
        let s = match listener.accept() {
            Ok((s, _)) => s,
            Err(_) if stop.is_some() => {
                thread::sleep(STEP); // none waits (WouldBlock), or the address is gone for now
                continue;
            }
            Err(_) => continue,
        };
        // Windows gives a connection its listener's mode: the request is read as on the other listeners.
        if stop.is_some() && s.set_nonblocking(false).is_err() {
            continue;
        }
        let (taken, send, served, lan) = (Instant::now(), send.clone(), served.clone(), lan.clone());
        // A client that sends its request slowly, or nothing at all, holds up nobody but itself (`http::WAITS`).
        let _ = thread::Builder::new().name("request".into()).spawn(move || answer(s, taken, &send, &served, &lan));
    })
}

/// POST /keyhole/lan (the module's head): the network's other devices let in with `key` on the addresses of "at" (on a
/// door that takes every address of this PC, the others are closed to them, `lets_in`; on one that took 127.0.0.1
/// alone, a listener is opened on each, and those on addresses no longer named are ended), or shut out with "". It
/// answers the addresses they are let in on now, each with the door's port, and those that could not be opened, with
/// why. Only this PC's own programs may ask; the engine's log says neither the key nor an address (people paste it).
fn switch_lan(s: &TcpStream, body: &[u8], line: &Sender<Asked>, served: &Arc<Served>, lan: &Arc<Lan>) -> (u16, String) {
    if !s.peer_addr().is_ok_and(|a| a.ip().is_loopback()) {
        return (403, error("only this PC's own programs may let the network's other devices in", "permission_error", None));
    }
    let asked = std::str::from_utf8(body).ok().and_then(|t| Json::parse(t).ok());
    let Some(key) = asked.as_ref().and_then(|j| j.get("key")).and_then(Json::str) else {
        return (400, error("the body is {\"key\": KEY, \"at\": [ADDRESS, ...]}, and a KEY of \"\" shuts other devices out", "invalid_request_error", None));
    };
    if !key.is_empty() && (key.len() < 16 || !key.bytes().all(|b| b.is_ascii_graphic())) {
        return (400, error("the key has 16 characters or more, letters, digits and signs, no space", "invalid_request_error", None));
    }
    let wanted = match asked.as_ref().and_then(|j| j.get("at")) {
        Some(Json::Array(all)) => Some(addresses(all.iter().filter_map(Json::str))),
        _ => None, // the addresses as they were
    };
    *lan.key.write().unwrap() = Arc::from(key);
    let mut opened = lan.opened.lock().unwrap();
    let (mut at, mut refused) = (Vec::new(), Vec::new());
    if key.is_empty() {
        close(&mut opened, &[]);
        eprintln!("other devices of the network: shut out");
    } else if lan.wide {
        if let Some(wanted) = wanted {
            *lan.at.write().unwrap() = Some(wanted);
        }
        match lan.at.read().unwrap().as_ref() {
            Some(only) => {
                at.extend(only.iter().map(|ip| SocketAddr::new(*ip, lan.port).to_string()));
                eprintln!("other devices of the network: let in on {} of this PC's addresses at port {}, with the key", only.len(), lan.port);
            }
            None => {
                at.push(SocketAddr::from((Ipv4Addr::UNSPECIFIED, lan.port)).to_string());
                eprintln!("other devices of the network: let in with the key now given, on every address of this PC");
            }
        }
    } else {
        let wanted = wanted.unwrap_or_else(|| opened.iter().map(|o| o.addr.ip()).collect());
        // Named first, so that a connection to a listener opened now is let in (`lets_in`); those ended below are not.
        *lan.at.write().unwrap() = Some(wanted.clone());
        close(&mut opened, &wanted);
        for addr in wanted.iter().map(|ip| SocketAddr::new(*ip, lan.port)) {
            if !opened.iter().any(|o| o.addr == addr) {
                let stop = Arc::new(AtomicBool::new(false));
                match TcpListener::bind(addr).and_then(|l| take(l, Some(stop.clone()), line.clone(), served.clone(), lan.clone())) {
                    Ok(thread) => opened.push(Opened { addr, stop, thread }),
                    Err(e) => {
                        refused.push(format!("{addr}: {e}"));
                        continue;
                    }
                }
            }
            at.push(addr.to_string());
        }
        eprintln!("other devices of the network: let in on {} of this PC's addresses at port {}, with the key{}", at.len(), lan.port,
            if refused.is_empty() { String::new() } else { format!("; {} could not be opened", refused.len()) });
    }
    let list = |v: Vec<String>| Json::Array(v.into_iter().map(Json::String).collect());
    (200, object([("lan", Json::Bool(!key.is_empty())), ("at", list(at)), ("refused", list(refused))]).to_string())
}

/// Reads the request of a connection and answers it, or puts it in the model's line. An answer that does not reach its
/// client (a program that asks whether the server is there has often stopped waiting) is nobody's loss.
fn answer(s: TcpStream, taken: Instant, line: &Sender<Asked>, served: &Arc<Served>, lan: &Arc<Lan>) {
    match (s.peer_addr(), s.local_addr()) {
        (Ok(from), Ok(to)) if lets_in(lan.at.read().unwrap().as_deref(), from.ip(), to.ip()) => {}
        (Ok(_), Ok(_)) => {
            // As where nothing listens: closed at once, unread.
            eprintln!("a connection closed: it came from another device to an address of this PC that other devices are not let in on");
            return;
        }
        _ => return, // its client has gone already
    }
    http::taken(&s);
    let key = lan.key.read().unwrap().clone();
    let (method, path, body, held) = match read_request(&s, http::WAITS, &key, &served.bodies) {
        Ok(request) => request,
        Err((status, message)) => {
            let kind = match status {
                401 => {
                    eprintln!("a request refused: it came from another device, without the key");
                    "authentication_error"
                }
                403 => {
                    eprintln!("a request refused: it came from a web page, or under a name that is not this PC's");
                    "permission_error"
                }
                413 | 503 => {
                    eprintln!("a request refused: {message}"); // sizes and counts alone
                    if status == 413 { "invalid_request_error" } else { "overloaded_error" }
                }
                _ => "invalid_request_error",
            };
            let _ = reply(&s, status, &error(&message, kind, None));
            return;
        }
    };
    let route = path.split('?').next().unwrap();
    let to = match (method.as_str(), route.strip_prefix("/v1").unwrap_or(route)) {
        ("POST", "/chat/completions") => To::Chat,
        ("POST", "/messages") => To::Messages,
        ("POST", "/messages/count_tokens") => To::Count,
        ("GET", "/models") => {
            let _ = reply(&s, 200, served.models.wait());
            return;
        }
        ("POST", "/keyhole/lan") => {
            let (status, said) = switch_lan(&s, &body, line, served, lan);
            let _ = reply(&s, status, &said);
            return;
        }
        ("GET", "/health") => {
            let _ = match served.models.get() {
                Some(_) => reply(&s, 200, &object([("status", "ok".into()), ("busy", Json::Bool(served.busy.load(Relaxed))), ("tune", served.tune.get().copied().unwrap_or("none").into())]).to_string()),
                None => reply(&s, 503, &object([("status", "loading".into())]).to_string()),
            };
            return;
        }
        _ => {
            let _ = reply(&s, 404, &error(&format!("no such request: {method} {path}"), "invalid_request_error", None));
            return;
        }
    };
    let _ = line.send(Asked { s, to, body, taken, _held: held });
}
