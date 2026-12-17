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
//! It also refuses what needs no model to refuse: a web page's request, one cut off or too large, an address there is not.

use super::http::{self, error, gone, read_request, reply};
use crate::json::{object, Json};
use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::Instant;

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
}

/// What the door says of the model without asking it.
#[derive(Default)]
struct Served {
    models: OnceLock<String>, // the answer to GET /v1/models, there once the model is loaded
    busy: AtomicBool,         // a request is with the model
}

pub struct Door {
    pub(super) at: SocketAddr,
    line: Receiver<Asked>,
    served: Arc<Served>,
}

impl Door {
    /// Opens the door on `listener`. Opened before the model loads, it says meanwhile that it does.
    pub fn open(listener: TcpListener) -> io::Result<Door> {
        let (at, (send, line), served) = (listener.local_addr()?, channel(), Arc::new(Served::default()));
        let says = served.clone();
        thread::Builder::new().name("door".into()).spawn(move || {
            for s in listener.incoming() {
                let Ok(s) = s else { continue };
                let (taken, send, says) = (Instant::now(), send.clone(), says.clone());
                // A client that sends its request slowly, or nothing at all, holds up nobody but itself (`http::WAITS`).
                let _ = thread::Builder::new().name("request".into()).spawn(move || answer(s, taken, &send, &says));
            }
        })?;
        Ok(Door { at, line, served })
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

/// Reads the request of a connection and answers it, or puts it in the model's line. An answer that does not reach its
/// client (a program that asks whether the server is there has often stopped waiting) is nobody's loss.
fn answer(s: TcpStream, taken: Instant, line: &Sender<Asked>, served: &Served) {
    http::taken(&s);
    let (method, path, body) = match read_request(&s, http::WAITS) {
        Ok(request) => request,
        Err((status, message)) => {
            if status == 403 {
                eprintln!("a request refused: it came from a web page, or under a name that is not this PC's");
            }
            let _ = reply(&s, status, &error(&message, if status == 403 { "permission_error" } else { "invalid_request_error" }, None));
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
    let _ = line.send(Asked { s, to, body, taken });
}
