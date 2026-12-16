//! HTTP/1.1 as the server speaks it: a request read and checked, a reply, an event of a stream, an error.

use crate::json::{object, Json};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The largest request body taken, in bytes. A conversation's pictures come with every request, whole: a session
/// in the app with 36 screenshots sent 34.4 MB, 33.8 MB of it the pictures, past the 32 MB of before (Anthropic's
/// API's own limit), and every request after was refused. A context of 262,144 tokens holds 256 pictures at their
/// 1,024 tokens, some 1 MB each as base64, so 512 MB leaves that room twice.
const MAX_BODY: usize = 512 << 20;

/// How long a request's head may take to come once the server has taken its connection, and then its body. A
/// socket's own timeout is for one read: a client that sent a byte every 59 seconds held its connection, and the
/// thread that reads it (`door.rs`), for as long as it liked. A client sends its request as soon as it connects;
/// 512 MB through 127.0.0.1 take a second or two.
pub(super) const WAITS: [Duration; 2] = [Duration::from_secs(10), Duration::from_secs(60)];

/// How long one write of a reply may wait for a client that does not read it: then the write fails and the reply
/// ends as one whose client has gone. A client that stops reading without closing its end filled the socket's
/// buffers, and the write waited for good.
pub(super) const WRITE_WAIT: Duration = Duration::from_secs(60);

/// A connection as the server takes it: no delay for small writes (a stream's events), and `WRITE_WAIT`.
pub(super) fn taken(s: &TcpStream) {
    let _ = s.set_nodelay(true);
    let _ = s.set_write_timeout(Some(WRITE_WAIT));
}

/// A connection's bytes, each read given what is left of the time until `until`, and none after it (`WAITS`).
struct Timed<'a> {
    s: &'a TcpStream,
    until: Instant,
}

impl Read for Timed<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "it did not come in time"));
        }
        self.s.set_read_timeout(Some(left))?;
        let mut s = self.s;
        s.read(buf)
    }
}

/// Seconds since 1970.
pub(super) fn now() -> usize {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as usize
}

pub(super) fn error(message: &str, kind: &str, code: Option<&str>) -> String {
    object([("error", object([("message", message.into()), ("type", kind.into()), ("param", Json::Null), ("code", code.map_or(Json::Null, Json::from))]))]).to_string()
}

pub(super) fn reply(mut s: &TcpStream, status: u16, body: &str) -> io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    s.write_all(format!("HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes())
}

/// One server-sent event, as one chunk of a chunked body.
pub(super) fn event(mut s: &TcpStream, data: &str) -> io::Result<()> {
    let e = format!("data: {data}\n\n");
    s.write_all(format!("{:x}\r\n{e}\r\n", e.len()).as_bytes())
}

/// Whether the client has closed its end or reset the connection (it sends nothing while it waits).
pub(super) fn gone(s: &TcpStream) -> bool {
    let mut b = [0u8; 1];
    let _ = s.set_nonblocking(true);
    let seen = s.peek(&mut b);
    let _ = s.set_nonblocking(false);
    match seen {
        Ok(n) => n == 0,
        Err(e) => e.kind() != io::ErrorKind::WouldBlock,
    }
}

/// Why a request is not answered, if it comes from a web page (the module's documentation): by its `Host`
/// and `Origin` headers as sent, in lower case. A program that sends no `Host` is answered: a browser
/// always sends one.
pub(super) fn foreign(host: Option<&str>, origin: Option<&str>) -> Option<&'static str> {
    if origin.is_some() {
        return Some("requests from web pages are not answered: this one has an Origin header");
    }
    let host = host?;
    let name = match host.rsplit_once(':') {
        Some((name, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => host,
    };
    (!matches!(name, "127.0.0.1" | "localhost" | "[::1]")).then_some("requests are answered under 127.0.0.1, localhost or [::1] only: this one's Host is another name")
}

/// The method, the path and the body of a request, its head within `waits[0]` and then its body within
/// `waits[1]` (`WAITS`); or the status and the message to refuse it with.
pub(super) fn read_request(s: &TcpStream, waits: [Duration; 2]) -> Result<(String, String, Vec<u8>), (u16, String)> {
    let bad = |e: io::Error| (400, format!("the request could not be read: {e}"));
    let mut r = BufReader::new(Timed { s, until: Instant::now() + waits[0] });
    let mut lines: Vec<String> = vec![];
    let mut head = (&mut r).take(64 << 10);
    loop {
        let mut line = String::new();
        if head.read_line(&mut line).map_err(bad)? == 0 {
            return Err((400, "the request's header is cut off, or longer than 64 KiB".into()));
        }
        let line = line.trim_end_matches(['\r', '\n']);
        match (line.is_empty(), lines.is_empty()) {
            (true, true) => {} // empty lines before the request line are allowed
            (true, false) => break,
            _ => lines.push(line.to_string()),
        }
    }
    r.get_mut().until = Instant::now() + waits[1];
    let mut first = lines[0].split(' ');
    let (method, path) = (first.next().unwrap_or("").to_string(), first.next().unwrap_or("").to_string());
    let header = |name: &str| lines[1..].iter().find_map(|l| l.split_once(':').filter(|(k, _)| k.trim().eq_ignore_ascii_case(name)).map(|(_, v)| v.trim().to_ascii_lowercase()));
    if header("expect").as_deref() == Some("100-continue") {
        let _ = (&mut &*s).write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    // A request from a web page is refused once its body is read, though nothing looks at it: a connection closed on
    // unread bytes is reset, and the client would see that in place of the refusal. Its body is read and dropped, never
    // held: a page could otherwise have the server make room for 512 MB with every request it sends.
    let refused = foreign(header("host").as_deref(), header("origin").as_deref());
    // A body past MAX_BODY is read to its end and dropped before the refusal, for the same reason (the app said "The
    // engine does not answer").
    let mut over = false;
    let skip = |r: &mut BufReader<Timed>, n: usize| io::copy(&mut r.take(n as u64), &mut io::sink()).map_err(bad);
    let mut body = vec![];
    if header("transfer-encoding").is_some_and(|v| v.contains("chunked")) {
        loop {
            let mut size = String::new();
            (&mut r).take(1024).read_line(&mut size).map_err(bad)?;
            let n = usize::from_str_radix(size.split(';').next().unwrap().trim(), 16).map_err(|_| (400, format!("a chunk's size is not a hexadecimal number: {size:?}")))?;
            if n == 0 {
                break; // trailers, if any, are not read: the connection closes after the answer
            }
            if refused.is_some() {
                skip(&mut r, n)?;
            } else if over || n > MAX_BODY - body.len() {
                over = true;
                skip(&mut r, n)?;
            } else {
                let at = body.len();
                body.resize(at + n, 0);
                r.read_exact(&mut body[at..]).map_err(bad)?;
            }
            r.read_exact(&mut [0; 2]).map_err(bad)?; // the chunk's CRLF
        }
    } else if let Some(n) = header("content-length") {
        let n: usize = n.parse().map_err(|_| (400, format!("Content-Length is not a number: {n}")))?;
        if refused.is_some() {
            skip(&mut r, n)?;
        } else if n > MAX_BODY {
            over = true;
            skip(&mut r, n)?;
        } else {
            body.resize(n, 0);
            r.read_exact(&mut body).map_err(bad)?;
        }
    }
    if let Some(why) = refused {
        return Err((403, why.into()));
    }
    if over {
        return Err((413, format!("the request's body is larger than {MAX_BODY} bytes: a conversation's pictures are sent whole with every request")));
    }
    Ok((method, path, body))
}
