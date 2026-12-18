//! The server's door: each connection is taken, and its request read, on a thread of its own beside the model's. The
//! model serves one request at a time, and a server that took its connections one at a time too answered nobody until
//! the reply it wrote had ended: a program that only asks which model is served waited for it, and one that restarts a
//! server which does not say that it is well would end it in the middle of a long read. So the door answers what needs
//! no model, and the other requests wait in the model's line, in the order they came whole (`next`).
//!
//!   GET /health      503 {"status":"loading"} while the model loads, then 200 {"status":"ok","busy":B}, B whether a
//!                    request is with the model now
//!   GET /v1/models   once the model is loaded, so that a program that waits for this answer waits for the load, as
//!                    code.sh and the app do
//!
//!   POST /keyhole/lan  {"key": KEY, "at": [ADDRESS, ...]}, from this PC's own programs alone: the network's other
//!                    devices are let in with KEY on each ADDRESS of this PC at the door's port, while the engine runs;
//!                    a KEY of "" shuts them out again (`switch_lan`). The app sends it as its setting changes, so that
//!                    turning the setting on or off needs no start of the engine, which would drop the context it holds.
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
use std::thread;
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
    busy: AtomicBool,         // a request is with the model
    bodies: Arc<Bodies>,      // those being read, those in the model's line and the one with the model
}

/// The network's other devices: the key their programs must send ("": none is let in), the door's port, whether its own
/// listener takes every address of this PC (a start with KEYHOLE_LAN_KEY), and the listeners opened for them since
/// (`switch_lan`), each with the flag that ends its thread.
struct Lan {
    key: RwLock<Arc<str>>,
    port: u16,
    wide: bool,
    opened: Mutex<Vec<(SocketAddr, Arc<AtomicBool>)>>,
}

pub struct Door {
    pub(super) at: SocketAddr, // where this PC's programs reach it
    pub(super) lan: bool,      // other devices are answered too, with the key, from the start
    line: Receiver<Asked>,
    served: Arc<Served>,
}

impl Door {
    /// Opens the door on `listener`; `key` is what another device's programs must send, "" where `listener` takes none of
    /// theirs. Opened before the model loads, it says meanwhile that it does.
    pub fn open(listener: TcpListener, key: String) -> io::Result<Door> {
        let local = listener.local_addr()?;
        let (at, (send, line), served) = (SocketAddr::from((Ipv4Addr::LOCALHOST, local.port())), channel(), Arc::new(Served::default()));
        let lan = Arc::new(Lan { key: RwLock::new(Arc::from(key.as_str())), port: local.port(), wide: local.ip().is_unspecified(), opened: Mutex::default() });
        take(listener, None, send, served.clone(), lan)?;
        Ok(Door { at, lan: !key.is_empty(), line, served })
    }

    /// The model is loaded, and `models` is the answer to GET /v1/models from now on.
    pub(super) fn loaded(&self, models: String) {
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
/// there is one, is set and a connection comes to wake it.
fn take(listener: TcpListener, stop: Option<Arc<AtomicBool>>, send: Sender<Asked>, served: Arc<Served>, lan: Arc<Lan>) -> io::Result<()> {
    thread::Builder::new().name("door".into()).spawn(move || {
        for s in listener.incoming() {
            if stop.as_ref().is_some_and(|f| f.load(Relaxed)) {
                break;
            }
            let Ok(s) = s else { continue };
            let (taken, send, served, lan) = (Instant::now(), send.clone(), served.clone(), lan.clone());
            // A client that sends its request slowly, or nothing at all, holds up nobody but itself (`http::WAITS`).
            let _ = thread::Builder::new().name("request".into()).spawn(move || answer(s, taken, &send, &served, &lan));
        }
    })?;
    Ok(())
}

/// POST /keyhole/lan (the module's head): the network's other devices let in with `key`, or shut out with "". Only this
/// PC's own programs may ask; the engine's log says neither the key nor an address (people paste it).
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
    *lan.key.write().unwrap() = Arc::from(key);
    let mut opened = lan.opened.lock().unwrap();
    let (mut at, mut refused) = (Vec::new(), Vec::new());
    if key.is_empty() {
        for (addr, stop) in opened.drain(..) {
            stop.store(true, Relaxed);
            let _ = TcpStream::connect_timeout(&addr, Duration::from_secs(1)); // wakes its thread, which then ends
        }
        eprintln!("other devices of the network: shut out");
    } else if lan.wide {
        eprintln!("other devices of the network: let in with the key now given, on every address of this PC");
    } else {
        let wanted: Vec<IpAddr> = match asked.as_ref().and_then(|j| j.get("at")) {
            Some(Json::Array(all)) => all.iter().filter_map(|a| a.str()?.parse().ok()).collect(),
            _ => Vec::new(),
        };
        for addr in wanted.into_iter().filter(|ip| !ip.is_loopback() && !ip.is_unspecified()).map(|ip| SocketAddr::new(ip, lan.port)) {
            if !opened.iter().any(|(a, _)| *a == addr) {
                let stop = Arc::new(AtomicBool::new(false));
                match TcpListener::bind(addr).and_then(|l| take(l, Some(stop.clone()), line.clone(), served.clone(), lan.clone())) {
                    Ok(()) => opened.push((addr, stop)),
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
                Some(_) => reply(&s, 200, &object([("status", "ok".into()), ("busy", Json::Bool(served.busy.load(Relaxed)))]).to_string()),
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
