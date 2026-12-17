//! Anthropic's Messages API, for Claude Code, beside OpenAI's chat-completions API of `server.rs`:
//!
//!   POST /v1/messages                system (a string or text blocks), messages (content a string or blocks:
//!                                    text, image, thinking, tool_use, tool_result with content a string or text
//!                                    and image blocks and is_error), tools (name, description, input_schema),
//!                                    tool_choice, max_tokens, temperature, top_p, top_k, stream, output_config.effort
//!   POST /v1/messages/count_tokens   {"input_tokens": N}: the tokens of the prompt /v1/messages would run
//!
//! With `serve --shed` (server.rs), the reply to a request at which stale parts of the history leave has
//! `keyhole_shed`: {"steps": the steps put into the short form, "from": the prompt's tokens without that,
//! "to": its tokens now} in its `usage`: in `message_start`, before the prompt is read again, and in
//! `message_delta`; and a count of such a request has it beside `input_tokens`, which is the shed prompt's.
//! A count changes nothing: the server remembers a shed when it serves the request.
//!
//! A request becomes the conversation a chat-completions request becomes (`conversation::Message`), and the
//! reply comes from the same loop (`Server::generate`): only the shapes are this API's, and they are those
//! Claude Code 2.1.332 was seen to take (`lab/client.py`): the six events of a stream, one block per kind
//! of piece in the reply (thinking, text, tool_use), a call's arguments in input_json_delta; and `ping`
//! when the stream has said nothing for a while (`PING`), as the API sends it.
//!
//! The model's reasoning goes out as a thinking block, and Claude Code sends the block back as it was
//! given (`lab/client.py record --think`), so the reasoning before a call is rendered again as the model
//! wrote it and the context keeps its tokens. The kept tokens are `usage.cache_read_input_tokens` and the
//! tokens run `input_tokens`, as the API counts them: the prompt is the sum of the two.
//!
//! Choices: output_config.effort low and medium go to Flash-Next's reasoning effort as they are, high, xhigh and
//! max as xhigh, none given as xhigh (its template's default), and to Qwen4-35B-A3B's as `qwen::effort_in` maps
//! them, the word being the template's instruction alone, with no cap of its own (`server.rs`); `thinking`
//! {"type": "disabled"} turns the
//! reasoning off. A tool result with is_error starts with "Error: ".
//! tool_choice {"type": "none"} declares no tools (as "none" does in server.rs); any, tool and auto are taken as auto.
//! Ignored: thinking (but for Qwen's off), context_management, metadata, cache_control, stop_sequences, and the model's
//! name, which the reply repeats. Two of them on purpose (docs/prior-art.md, "Taking stale parts out of a
//! conversation's history"). `cache_control` marks where a client wants the API to keep a prefix: this server keeps
//! the longest start a prompt shares with its context unasked, and `cache_read_input_tokens` says how much that
//! was. `context_management` as Claude Code sends it, {"edits": [{"type": "clear_thinking_20251015", "keep":
//! "all"}]}, asks that no thinking be cleared: without `--shed` none is; with it the server's flag wins, since
//! the field goes to every server alike and the flag is the choice of who runs this one (the reply says what was
//! shed). Claude Code's first system block, `x-anthropic-billing-header: ...`,
//! changes with a session's first message and says nothing to the model: it is left out, so that a new
//! session in the same directory keeps the start the last one left. Never refused: a picture (the model sees
//! it where the server was given Qwen's vision part, and it is a line of text otherwise, server.rs "Pictures";
//! a request of more than 256 pictures for the vision part is refused, `pictures::MOST_PICTURES`)
//! and a block of any other type (a document: a line of text in a user's message, left out of an assistant's),
//! since a client sends them again with every request. Refused with invalid_request_error:
//! a conversation that leaves no room for a token in the
//! context, in the API's words ("prompt is too long: N tokens > M maximum"), on which Claude Code compacts,
//! and one that leaves less room than `max_tokens` asks for ("input length and `max_tokens` exceed
//! context limit: X + Y > Z ..."), on which it asks for less or compacts (`fits`).

use convert::{content, prompt, Blocks};
use super::generate::Reply;
use super::http::{reply, PING};
use super::pictures::{look, too_many};
use super::repeats::own;
use super::request::{parse, Own};
use super::shed::rendered;
use super::Server;
use crate::json::{object, Json};
use std::io::{self, Write};
use std::net::TcpStream;
use std::time::Instant;

mod convert;
#[cfg(test)]
mod tests;

/// An error in the API's shape.
fn refusal(message: &str) -> String {
    object([("type", "error".into()), ("error", object([("type", "invalid_request_error".into()), ("message", message.into())]))]).to_string()
}

/// One event of a stream, as one chunk of a chunked body; an event's name is its data's type.
fn send(mut s: &TcpStream, data: &Json) -> io::Result<()> {
    let e = format!("event: {}\ndata: {data}\n\n", data.get("type").and_then(Json::str).unwrap_or(""));
    s.write_all(format!("{:x}\r\n{e}\r\n", e.len()).as_bytes())
}

fn call_id(served: usize, k: usize) -> String {
    format!("toolu_{served}_{k}")
}

/// Whether a prompt of `prompt` tokens and the `limit` tokens asked for at most (`max_tokens`) fit a
/// context of `ctx`; if not, the API's words for it, which Claude Code reads: on the first it shortens
/// the conversation, on the second it asks for less or shortens (`lab/window.py`, results/client.md).
/// Without the second, a reply could run into the end of the context, and Claude Code ends a session there.
fn fits(prompt: usize, limit: usize, ctx: usize) -> Result<(), String> {
    if prompt >= ctx {
        Err(format!("prompt is too long: {prompt} tokens > {} maximum", ctx - 1))
    } else if limit != usize::MAX && limit > ctx - prompt {
        // (`prompt + limit` would wrap for a limit near usize::MAX, and pass.)
        Err(format!("input length and `max_tokens` exceed context limit: {prompt} + {limit} > {ctx}, decrease input length or `max_tokens` and try again"))
    } else {
        Ok(())
    }
}

/// Why a request was refused, for the server's log: a kind and its counts, and nothing else, so that no text of a
/// request reaches the log (a refusal's message may quote a call's arguments, a role or a tool's name; it goes to the
/// client alone).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Refused {
    Body { bytes: usize },
    Conversation { messages: usize },
    Context { prompt: usize, asked: Option<usize>, ctx: usize },
    Pictures { pictures: usize },
}

impl Refused {
    /// The log's words for it.
    fn line(&self) -> String {
        match *self {
            Refused::Body { bytes } => format!("its body of {bytes} bytes is not a request"),
            Refused::Conversation { messages } => format!("its conversation of {messages} messages is not one the server renders"),
            Refused::Context { prompt, asked: None, ctx } => format!("its prompt of {prompt} tokens does not fit a context of {ctx}"),
            Refused::Context { prompt, asked: Some(asked), ctx } => format!("its prompt of {prompt} tokens and the {asked} it asks for do not fit a context of {ctx}"),
            Refused::Pictures { pictures } => format!("its {pictures} pictures could not be seen"),
        }
    }
}

impl Server {
    pub(super) fn messages(&mut self, s: &TcpStream, body: &[u8]) -> io::Result<()> {
        let ctx = self.m.ctx;
        // The log says why a session of Claude Code ended: the refusal's kind and its counts (`Refused`), never text
        // from the request; the client's reply has the message.
        let refuse = |kind: Refused, message: &str| {
            eprintln!("a request refused: {}", kind.line());
            reply(s, 400, &refusal(message))
        };
        let bytes = body.len();
        let t0 = std::time::Instant::now(); // with KEYHOLE_TIMES, what the request costs before its read
        let mut body = match parse(body) {
            Ok(body) => body,
            Err(message) => return refuse(Refused::Body { bytes }, &message),
        };
        let looks = match look(self.eyes.as_ref(), &mut body) {
            Ok(looks) => looks,
            Err(pictures) => return refuse(Refused::Pictures { pictures }, &too_many(pictures)),
        };
        let messages = match body.get("messages") {
            Some(Json::Array(list)) => list.len(),
            _ => 0,
        };
        // A picture's tokens are the prompt's like any others: a conversation with more of them than the
        // context has room for is refused in the same words, before any picture is encoded.
        let t1 = std::time::Instant::now();
        let mut r = match self.read(&body, prompt) {
            Ok(r) => match fits(r.prompt.len(), r.limit, ctx) {
                Ok(()) => r,
                Err(message) => return refuse(Refused::Context { prompt: r.prompt.len(), asked: (r.limit != usize::MAX).then_some(r.limit), ctx }, &message),
            },
            Err(message) => return refuse(Refused::Conversation { messages }, &message),
        };
        self.served += 1;
        let (id, served, stream, size, made) = (format!("msg_{}", self.served), self.served, r.stream, r.prompt.len(), r.made);
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            let (parsed, read) = (t1.duration_since(t0).as_secs_f64(), t1.elapsed().as_secs_f64());
            let t2 = std::time::Instant::now();
            let kept = self.kept(&r.prompt, &r.marks);
            eprintln!("{id}: before its read, ms: the body parsed {:.1}, the conversation rendered into {size} tokens {:.1}, {kept} of them kept {:.2}", 1e3 * parsed, 1e3 * read, 1e3 * t2.elapsed().as_secs_f64());
        }
        let looks = self.accept(&r, looks);
        let pictures = looks.len();
        match self.see(&id, looks, &r.prompt) {
            Ok(seen) => (r.pictures, r.marks) = seen,
            Err(message) => return refuse(Refused::Pictures { pictures }, &message),
        }
        let model = body.get("model").cloned().unwrap_or_else(|| self.name.as_str().into());
        // With `keyhole_shed` if this request made room (server.rs): in the stream's first event, before the
        // prompt is read again, and in the usage at the end.
        let usage = |kept: usize, output: usize| {
            let mut members = vec![("input_tokens".to_string(), Json::from(size - kept)), ("cache_read_input_tokens".into(), kept.into()), ("output_tokens".into(), output.into())];
            members.extend(made.map(|made| ("keyhole_shed".to_string(), made.json())));
            Json::Object(members)
        };
        if stream {
            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n";
            let message = object([
                ("id", id.as_str().into()),
                ("type", "message".into()),
                ("role", "assistant".into()),
                ("model", model.clone()),
                ("content", Json::Array(vec![])),
                ("stop_reason", Json::Null),
                ("stop_sequence", Json::Null),
                ("usage", usage(self.kept(&r.prompt, &r.marks), 0)),
            ]);
            if (&mut &*s).write_all(header.as_bytes()).is_err() || send(s, &object([("type", "message_start".into()), ("message", message)])).is_err() {
                return Ok(()); // the client has gone already
            }
        }
        self.moments.started = Some(Instant::now());
        let (mut blocks, mut sent) = (Blocks::default(), Instant::now()); // when an event last went out
        let Reply { answer, finish, kept, written } = self.generate(s, r, &id, &mut |piece, calls| {
            let events = match piece {
                _ if !stream => return true,
                Some(piece) => blocks.push(piece, &call_id(served, calls.saturating_sub(1))),
                None if sent.elapsed() >= PING => vec![object([("type", "ping".into())])],
                None => return true,
            };
            sent = Instant::now();
            events.iter().all(|e| send(s, e).is_ok())
        })?;
        if finish == "gone" {
            return Ok(());
        }
        let stop = match finish {
            "tool_calls" => "tool_use",
            "length" => "max_tokens",
            _ => "end_turn",
        };
        let output = written + (finish != "length") as usize; // the token that ended the turn counts
        if stream {
            let mut events = blocks.close();
            events.push(object([("type", "message_delta".into()), ("delta", object([("stop_reason", stop.into()), ("stop_sequence", Json::Null)])), ("usage", usage(kept, output))]));
            events.push(object([("type", "message_stop".into())]));
            for e in &events {
                send(s, e)?;
            }
            let ended = (&mut &*s).write_all(b"0\r\n\r\n");
            if let Some(line) = self.moments.line(&id) {
                eprintln!("{line}");
            }
            return ended;
        }
        let message = object([
            ("id", id.into()),
            ("type", "message".into()),
            ("role", "assistant".into()),
            ("model", model),
            ("content", content(&answer, served)),
            ("stop_reason", stop.into()),
            ("stop_sequence", Json::Null),
            ("usage", usage(kept, output)),
        ]);
        reply(s, 200, &message.to_string())
    }

    /// The tokens of the prompt `/v1/messages` would run for this body now: shed, if that request would be
    /// (then with `keyhole_shed` beside the count, as that reply's usage will have it). A count changes
    /// nothing: the server remembers a shed when it serves the request, and a client may count, send
    /// something else, and count again.
    pub(super) fn count_tokens(&self, s: &TcpStream, body: &[u8]) -> io::Result<()> {
        let turns: Own = &mut |before, m| own(&self.turns, &self.held, before, m);
        match self.looked(body).and_then(|(b, _)| rendered(self.shed, self.edge, &mut |short| prompt(&self.tok, self.format, &b, &mut *turns, short))) {
            Ok(((p, ..), _, made)) => {
                let mut count = vec![("input_tokens".to_string(), Json::from(p.len()))];
                count.extend(made.map(|made| ("keyhole_shed".to_string(), made.json())));
                reply(s, 200, &Json::Object(count).to_string())
            }
            Err(message) => reply(s, 400, &refusal(&message)),
        }
    }
}
