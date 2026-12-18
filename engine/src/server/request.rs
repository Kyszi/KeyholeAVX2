//! A request read: its conversation, its prompt in the model's format, its sampling and limits; and how a
//! prompt goes through the model and what the server writes into a reply of its own.

use super::conversation::{Call, Message, Role, Tool};
use super::format::Format;
use super::pictures::{look, too_many, Eyes, Unlooked, GRID};
use super::shed::{after, rendered, shorten, Edge, Made, Rendered, Shed};
use crate::gguf::{self, Gguf};
use crate::json::Json;
use crate::qwen;
use crate::qwen4::{pieces, Picture, Qwen4, Stay};
use crate::sampling::Sampler;
use crate::tokenizer::Tokenizer;
use std::io;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// What a prompt holds where a message had a picture and the server sees none: the model's vision part is
/// given to `serve` or not (`Server::sees`). Refusing the request instead ended a
/// real session: Claude Code sends the picture again with every request after.
pub(super) const PICTURE: &str = "[a picture was here; this engine cannot see pictures yet]";

/// And where the server sees pictures and could not read this one (`look`).
pub(super) const UNREAD: &str = "[a picture was here; it could not be read]";

/// And where a message had a part that is neither text nor a picture (a document: Claude Code's Read of a
/// PDF gives one). Said in a line and not refused, for the reason `PICTURE` gives: the client sends the part
/// again with every request after, so one refusal ends the session.
pub(super) const OTHER: &str = "[an attachment was here that this engine cannot read: a document or another kind of file]";

/// The grid of tokens `look` wrote into a picture's part.
pub(super) fn grid(part: &Json) -> Option<[usize; 2]> {
    match part.get(GRID) {
        Some(Json::Array(g)) if g.len() == 2 => Some([g[0].number()? as usize, g[1].number()? as usize]),
        _ => None,
    }
}

/// A message's content: its text, a string or text parts joined by `sep` (Qwen's template takes the parts
/// of a chat-completions message and writes one after the other; the Messages API's blocks are joined by a
/// newline, `messages/convert.rs`), and the pictures the
/// model is to see, those `look` gave a grid: where in the text each stands (nothing is joined to a picture,
/// as the template writes it) and its grid. Any other picture is a line of text, `PICTURE` or `UNREAD`.
pub(super) fn content(v: Option<&Json>, sep: &str) -> Result<(String, Vec<(usize, [usize; 2])>), String> {
    match v {
        None | Some(Json::Null) => Ok(Default::default()),
        Some(Json::String(s)) => Ok((s.clone(), vec![])),
        Some(Json::Array(parts)) => {
            let (mut text, mut pictures, mut joins) = (String::new(), vec![], false); // joins: a text part is the last
            for p in parts {
                let piece = match (p.get("type").and_then(Json::str), p.get("text").and_then(Json::str)) {
                    (Some("text"), Some(t)) => t,
                    (Some("image" | "image_url"), _) => match grid(p) {
                        None => PICTURE,
                        Some([0, _] | [_, 0]) => UNREAD,
                        Some(seen) => {
                            pictures.push((text.len(), seen));
                            joins = false;
                            continue;
                        }
                    },
                    _ => OTHER,
                };
                text += if joins { sep } else { "" };
                text += piece;
                joins = true;
            }
            Ok((text, pictures))
        }
        Some(_) => Err("a message's content is a string or a list of parts".into()),
    }
}

/// A content that holds no picture for the model (a system message, an assistant's): its text.
pub(super) fn text(v: Option<&Json>, sep: &str) -> Result<String, String> {
    content(v, sep).map(|(text, _)| text)
}

/// The request's messages and tools, as `qwen` takes them; text parts joined by nothing, as the template
/// writes them.
fn conversation(body: &Json) -> Result<(Vec<Message>, Vec<Tool>), String> {
    let sep = "";
    let Some(Json::Array(list)) = body.get("messages").filter(|m| m.truthy()) else { return Err("\"messages\" must be a list of at least one message".into()) };
    let mut messages = vec![];
    for m in list {
        let role = match m.get("role").and_then(Json::str) {
            Some("system") => Role::System,
            Some("developer") => Role::Developer,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            other => return Err(format!("a message's role is system, developer, user, assistant or tool, not {}", other.unwrap_or("missing"))),
        };
        let mut calls = vec![];
        match m.get("tool_calls") {
            None | Some(Json::Null) => {}
            Some(Json::Array(list)) => {
                for c in list {
                    let f = c.get("function");
                    let name = f.and_then(|f| f.get("name")).and_then(Json::str).ok_or("a tool call needs function.name")?;
                    let arguments = match f.and_then(|f| f.get("arguments")) {
                        Some(Json::String(a)) => a.clone(),
                        None | Some(Json::Null) => "{}".into(),
                        Some(a) => a.to_string(), // an object instead of its JSON text
                    };
                    calls.push(Call { name: name.into(), arguments });
                }
            }
            Some(_) => return Err("tool_calls must be a list".into()),
        }
        let reasoning = text(m.get("reasoning_content").or(m.get("reasoning")), sep)?;
        let (content, pictures) = content(m.get("content"), sep)?;
        messages.push(Message { role, content, reasoning, calls, pictures });
    }
    let mut tools = vec![];
    match body.get("tools") {
        _ if body.get("tool_choice").and_then(Json::str) == Some("none") => {}
        None | Some(Json::Null) => {}
        Some(Json::Array(list)) => {
            for t in list {
                let f = t.get("function").ok_or("a tool needs a function")?;
                let name = f.get("name").and_then(Json::str).ok_or("a tool's function needs a name")?;
                let description = f.get("description").and_then(Json::str).unwrap_or("").into();
                tools.push(Tool { name: name.into(), description, parameters: f.get("parameters").cloned().unwrap_or(Json::Null) });
            }
        }
        Some(_) => return Err("tools must be a list".into()),
    }
    Ok((messages, tools))
}

/// The model's own tokens for an assistant's message, given the prompt's tokens before it (`own`, `qwen::render`).
pub type Own<'a> = &'a mut dyn FnMut(&[u32], &Message) -> Option<Vec<u32>>;

/// The prompt of a chat-completions request in tokens, with the turns `own` gives, and the tools it
/// declares. Its first `short` steps are in the short form (`shorten`; 0: the conversation as it was sent),
/// and `Cut` says what that made of it.
pub fn prompt(tok: &Tokenizer, format: Format, body: &Json, own: Own, short: usize) -> Result<Rendered, String> {
    let (mut messages, tools) = conversation(body)?;
    let effort = body.get("reasoning_effort").and_then(Json::str);
    let mut cut = shorten(&mut messages, short);
    let template = format.template();
    let prompt = qwen::render(tok, template, &messages, &tools, qwen::effort_in(template, effort)?, &mut after(own, short, &mut cut.at))?;
    Ok((prompt, tools, cut))
}

/// The prompt of a chat-completions request as `serve --vision` renders it before any picture is encoded:
/// each picture of a user's message or a tool's result looked at as `look` looks at it (decoded, sized at
/// most `cap` tokens), and its tokens where the template writes it. For `engine servecheck`, whose fixtures
/// of pictures llama.cpp's server renders with the model's vision part (lab/qwenfixture.py `pictures`).
pub fn prompt_seen(tok: &Tokenizer, format: Format, body: &Json, cap: usize) -> Result<Vec<u32>, String> {
    let (mut body, eyes) = (body.clone(), Eyes::new(PathBuf::new(), cap));
    look(Some(&eyes), &mut body, &|| false).map_err(|e| match e {
        Unlooked::Many(count) => too_many(count),
        Unlooked::Gone => unreachable!("no client to go away"),
    })?;
    prompt(tok, format, &body, &mut |_, _| None, 0).map(|(tokens, _, _)| tokens)
}

/// A request's prompt, rendered by an API with so many of its first steps short: the tokens, the tools
/// declared, and what the short form made of the conversation.
pub(super) type Render = fn(&Tokenizer, Format, &Json, Own, usize) -> Result<Rendered, String>;

/// A request, read: what the reply is written from, whichever API asked.
pub(super) struct Request {
    pub(super) prompt: Vec<u32>,
    pub(super) pictures: Vec<Picture>,    // the prompt's pictures, each at its place with its rows (`Server::see`)
    pub(super) marks: Vec<(usize, u64)>,  // and each one's place and hash, for what the context keeps of the prompt
    pub(super) tools: Vec<Tool>, // as declared: a call's arguments are typed by them
    pub(super) sampler: Sampler,
    pub(super) limit: usize, // tokens to write at most; usize::MAX: none given
    pub(super) stream: bool,
    pub(super) no_tools: bool, // tool_choice "none" ({"type": "none"} in Anthropic's API)
    pub(super) restart: bool,  // keyhole_restart
    pub(super) edge: Edge,           // how far the conversation is shed in this prompt: the server's to remember once it serves the request
    pub(super) at: usize,            // the prompt's tokens before the first step left whole, where a checkpoint is to stay (0: nowhere)
    pub(super) made: Option<Made>,   // what this request shed
    pub(super) unseen: Vec<usize>,   // the request's pictures that the short form no longer shows (`Cut::unseen`)
    pub(super) asked: Option<(f64, f64, Option<usize>)>, // with KEYHOLE_SAMPLING=model, the temperature, top_p and top_k the request asked for where they differ from the model's
}

/// KEYHOLE_SAMPLING=model: every request is drawn at the model file's temperature, top_p and top_k, whatever it asks.
/// A client may ask for nearly the most likely token at every step (VS Code's Copilot sends a temperature of its own,
/// 0.1 or 0, and no setting changes it), which makes a thinking model repeat itself without end, as its makers warn: a
/// session of VS Code on Qwen4-35B-A3B wrote the same call 42 times. Unset, or "request", a request's own values win, as
/// OpenAI's and Anthropic's APIs have it; the app and chat.sh set "model" (docs/other-tools.md).
pub fn model_sampling() -> bool {
    std::env::var("KEYHOLE_SAMPLING").is_ok_and(|v| v == "model")
}

/// Temperature, top_p and top_k as the model file sets them (`general.sampling.*`), or 1, 1 and none.
pub fn sampling(g: &Gguf) -> (f64, f64, Option<usize>) {
    (g.floats.get("general.sampling.temp").copied().unwrap_or(1.0), g.floats.get("general.sampling.top_p").copied().unwrap_or(1.0), g.ints.get("general.sampling.top_k").map(|&k| k as usize))
}

/// The JSON values a request's body may hold for each token of a context (`most_values`). A value of a conversation
/// is a token of its prompt or more (a word of text, a number, a key of a tool's schema), but for the few that no
/// template writes: a block's type, a call's id, `cache_control`, two or three a message. Eight for each token leaves
/// that room several times over, and a history that `serve --shed` makes shorter than it was sent.
const VALUES_PER_TOKEN: usize = 8;

/// The most JSON values a request's body may hold where the context holds `ctx` tokens (`VALUES_PER_TOKEN`), and
/// never fewer than for a context of 131,072 tokens. A value takes some 50 bytes of RAM once parsed, beside the text of
/// a string: a body of 32 MB that held a list of 16 million zeros took 0.8 GB, and one of 512 MB would have taken
/// 13 GB on the model's thread, where an allocation that fails ends the engine. At a context of 262,144 tokens the
/// bound is 2,097,152 values, some 100 MB.
pub(super) fn most_values(ctx: usize) -> usize {
    VALUES_PER_TOKEN.saturating_mul(ctx.max(1 << 17))
}

/// Why a request was refused, for the server's log: a kind and its counts, and nothing else, so that no text of a
/// request reaches the log (a refusal's message may quote a call's arguments, a role or a tool's name; it goes to the
/// client alone).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Refused {
    Body { bytes: usize },
    Values { bytes: usize, most: usize },
    Conversation { messages: usize },
    Text { ctx: usize },
    Context { prompt: usize, asked: Option<usize>, ctx: usize },
    Pictures { pictures: usize },
}

impl Refused {
    /// The log's words for it.
    pub(super) fn line(&self) -> String {
        match *self {
            Refused::Body { bytes } => format!("its body of {bytes} bytes is not a request"),
            Refused::Values { bytes, most } => format!("its body of {bytes} bytes holds more than {most} JSON values"),
            Refused::Conversation { messages } => format!("its conversation of {messages} messages is not one the server renders"),
            Refused::Text { ctx } => format!("its text is more than a context of {ctx} tokens holds, and was not tokenized"),
            Refused::Context { prompt, asked: None, ctx } => format!("its prompt of {prompt} tokens does not fit a context of {ctx}"),
            Refused::Context { prompt, asked: Some(asked), ctx } => format!("its prompt of {prompt} tokens and the {asked} it asks for do not fit a context of {ctx}"),
            Refused::Pictures { pictures } => format!("its {pictures} pictures could not be seen"),
        }
    }
}

/// The kind of the refusal of a request of `messages` whose prompt could not be rendered, for a context of `ctx` tokens:
/// text past what that context holds (`qwen::TOO_LONG`), or a conversation the server does not render.
pub(super) fn unrendered(message: &str, messages: usize, ctx: usize) -> Refused {
    match message.starts_with(qwen::TOO_LONG) {
        true => Refused::Text { ctx },
        false => Refused::Conversation { messages },
    }
}

/// A request's body as JSON, for a context of `ctx` tokens; or the refusal's kind and its message. A body that holds
/// more values than such a context's conversation could (`most_values`) is refused as the parser reaches the first
/// value past the bound, before it holds the rest.
pub(super) fn parse(body: &[u8], ctx: usize) -> Result<Json, (Refused, String)> {
    let bytes = body.len();
    let text = std::str::from_utf8(body).map_err(|_| (Refused::Body { bytes }, "the body is not UTF-8".to_string()))?;
    let most = most_values(ctx);
    Json::parse_within(text, most).map_err(|e| match e {
        Some(e) => (Refused::Body { bytes }, format!("the body is not JSON: {e}")),
        None => (Refused::Values { bytes, most }, format!("the body holds more than {most} JSON values (strings, numbers, lists and objects), more than a conversation for a context of {ctx} tokens holds")),
    })
}

/// The request in `body`, its prompt rendered by `prompt` (the API's) with the model's turns `own` gives
/// (none with keyhole_restart), or what to refuse it with (an invalid_request_error). `sampling`:
/// temperature, top_p and top_k where the request gives none, and with `model_sampling` (KEYHOLE_SAMPLING=model)
/// whatever it gives (what it gives is checked all the same). Whether the prompt fits the context is the
/// caller's to check. `shed`: when stale parts of the history leave and how far the conversation the server
/// holds is shed (`rendered`); None: never. `vocab`: the tokens the model's logits are of.
pub(super) fn request(tok: &Tokenizer, format: Format, sampling: (f64, f64, Option<usize>), model_sampling: bool, vocab: usize, body: &Json, prompt: Render, own: Own, shed: (Option<Shed>, Edge)) -> Result<Request, String> {
    let restart = body.get("keyhole_restart") == Some(&Json::Bool(true));
    let none = &mut |_: &[u32], _: &Message| None;
    let own: Own = if restart { none } else { own };
    let ((prompt, tools, cut), edge, made) = rendered(shed.0, shed.1, &mut |short| prompt(tok, format, body, &mut *own, short))?;
    let number = |key: &str| match body.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v.number().map(Some).ok_or(format!("{key} must be a number")),
    };
    // A number the request gives in its range, or a refusal that names the field and the range.
    let within = |key: &str, v: Option<f64>, ok: fn(f64) -> bool, range: &str| match v {
        Some(v) if !ok(v) => Err(format!("{key} must be {range}, not {v}")),
        v => Ok(v),
    };
    // Temperature at most 2, as OpenAI's API has it (Anthropic's has 1): above, a draw is all but even over the
    // tokens it weighs, and an infinite one (1e999) drew each of them as likely as the next.
    let temperature = within("temperature", number("temperature")?, |t| (0.0..=2.0).contains(&t), "at least 0 and at most 2")?.unwrap_or(sampling.0);
    let top_p = within("top_p", number("top_p")?, |p| p > 0.0 && p <= 1.0, "above 0 and at most 1")?.unwrap_or(sampling.1);
    // A top_k past the vocabulary is the whole vocabulary, which draws what no top_k draws: taken as that, as
    // llama.cpp's sampler cuts it to the tokens it has, and not refused (a client may send any count).
    let top_k = number("top_k")?.map_or(sampling.2, |k| (k >= 1.0).then_some(k.min(vocab as f64) as usize));
    // KEYHOLE_SAMPLING=model: the model's own, whatever the request gave (`model_sampling`); what it asked for, where
    // that differs, is said in the log (`asked`).
    let asked = (model_sampling && (temperature, top_p, top_k) != sampling).then_some((temperature, top_p, top_k));
    let (temperature, top_p, top_k) = if model_sampling { sampling } else { (temperature, top_p, top_k) };
    // The reply's limit, by the first of its two names that is given. One past the context is taken, and the reply
    // ends at the context's end; the Messages API refuses it instead (`messages::fits`).
    let limit = match (number("max_completion_tokens")?, number("max_tokens")?) {
        (Some(l), _) => within("max_completion_tokens", Some(l), |l| l >= 1.0, "at least 1")?,
        (None, l) => within("max_tokens", l, |l| l >= 1.0, "at least 1")?,
    };
    let seed = number("seed")?.map_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64, |s| s as u64);
    Ok(Request {
        prompt,
        pictures: vec![],
        marks: vec![],
        tools,
        sampler: Sampler::new(Some(temperature), Some(top_p), top_k, seed),
        limit: limit.map_or(usize::MAX, |l| (l as usize).min(usize::MAX - 1)), // a limit given, however large, is not "none given"
        stream: body.get("stream") == Some(&Json::Bool(true)),
        no_tools: body.get("tool_choice").map(|c| c.get("type").unwrap_or(c)).and_then(Json::str) == Some("none"),
        restart,
        edge,
        at: cut.at,
        made,
        unseen: cut.unseen,
        asked,
    })
}

/// Runs `tokens` through the model in pieces of up to `batch_max` (qwen4/batch.rs, `pieces`), and gives how many ran with the logits after the last, calling `moment` after each call with
/// the tokens run so far. The one place a prompt goes through the model. The pieces go one call each (two where
/// they go in pairs, `Qwen4::call_pieces`), cut as its `batch` cuts them, so the engine computes the same. At each place of `stays` (not
/// 0, and fewer than the tokens) a piece ends after so many of them and the engine keeps that place
/// (`Qwen4::pin`): where the system text and the tools end, from which a new conversation is read, and the edge of
/// what the server has shed, where its next shed will leave the context. Where `moment` says to stop (the client
/// has gone), no piece runs after that one: the count is of the tokens run, and the logits are none, unless the
/// last piece was the tokens' last; a place of `stays` that the pieces run reached is kept all the same.
pub(super) fn feed(m: &mut Qwen4, tokens: &[u32], stays: [(usize, Stay); 3], moment: &mut dyn FnMut(usize) -> bool) -> io::Result<(usize, Vec<f32>)> {
    assert!(!tokens.is_empty(), "at least the prompt's last token is run");
    let (per, most, pairs) = m.call_pieces(); // two pieces a call where they go in pairs (KEYHOLE_PAIRS)
    let mut cuts: Vec<(usize, Option<Stay>)> = stays.into_iter().filter(|&(at, _)| 0 < at && at < tokens.len()).map(|(at, stay)| (at, Some(stay))).collect();
    cuts.sort_by_key(|&(at, _)| at);
    cuts.push((tokens.len(), None));
    // The calls: the tokens between two cuts in pieces as `batch` cuts them (`pieces`), `per` pieces a
    // call, so that a call's two go as a pair and `batch` keeps them as they are. The engine reads the next call's n-gram rows while it runs one
    // (`Qwen4::batch_next`).
    let (mut calls, mut from) = (vec![], 0);
    for &(to, _) in &cuts {
        let mut at = from;
        for two in pieces(&tokens[from..to], most, pairs).chunks(per) {
            let length: usize = two.iter().map(|piece| piece.len()).sum();
            calls.push(&tokens[at..at + length]);
            at += length;
        }
        from = to;
    }
    let (mut logits, mut done, mut next) = (vec![], 0, 0);
    for (to, stay) in cuts {
        let mut on = true;
        while done < to {
            let piece = calls[next];
            if let Some(after) = calls.get(next + 1) {
                m.batch_next(after);
            }
            logits = m.batch(piece, false)?;
            (done, next) = (done + piece.len(), next + 1);
            on = moment(done); // with the tokens run so far
            if !on {
                break;
            }
        }
        if done == to {
            if let Some(stay) = stay {
                m.pin(stay);
            }
        }
        if !on && done < tokens.len() {
            return Ok((done, vec![]));
        }
    }
    Ok((done, logits))
}

/// Where the system turn of a Qwen prompt ends, the system text and the tools that every conversation of a
/// client starts with: the place of the next turn's `<|im_start|>`, a token the template writes and no text
/// of a message becomes (qwen.rs). 0 if the prompt has no system turn.
pub(super) fn system_end(prompt: &[u32], vocab: &[String], im_start: u32) -> usize {
    match prompt.iter().skip(1).position(|&t| t == im_start) {
        Some(next) if prompt[0] == im_start && gguf::bytes(vocab, &prompt[1..(next + 1).min(8)]).starts_with(b"system\n") => next + 1,
        _ => 0,
    }
}

/// How many tokens a Qwen reply may think before the server closes its thinking: half of the reply's room (`limit`,
/// or the context `left` where that is less), so that the other half is left to act. The models' makers set no cap of
/// their own (Qwen4-35B-A3B's card: up to 262,144 tokens of reasoning), so the effort's word is only the template's
/// instruction (`qwen::effort_in`). `set`: KEYHOLE_THINK, a cap in its place (0: none).
pub(super) fn think_cap(limit: usize, left: usize, set: Option<usize>) -> usize {
    match set {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => limit.min(left) / 2,
    }
}

/// The tokens with which the server closes a reply's thinking (`close`: `qwen::CLOSE`) if `reader` is in it after the
/// reply's first `written` tokens, the last of them `last`, and they reach the cap `think`; else none. The close's
/// first newline is left out after a token that ends in one.
pub(super) fn closing(tok: &Tokenizer, vocab: &[String], reader: &qwen::Reader, written: usize, think: usize, last: u32, close: &str) -> Vec<u32> {
    // A reply begins in its reasoning: while it is in it, every token written so far is of it.
    if written >= think && reader.thinking() {
        let newline = gguf::bytes(vocab, &[last]).ends_with(b"\n");
        tok.encode(close.strip_prefix('\n').filter(|_| newline).unwrap_or(close))
    } else {
        vec![]
    }
}

/// The tokens with which the server ends a call that the reply's limit is about to cut, if `reader` is where one can be
/// ended (`qwen::Reader::cut`) after the reply's first `written` tokens and this is the place for it: with them the
/// reply is `room` tokens at most, the one that ends the turn counted, and a token later they might no longer fit
/// (the end may then be a token longer). Else none.
pub(super) fn ending(tok: &Tokenizer, reader: &qwen::Reader, written: usize, room: usize) -> Vec<u32> {
    // A token is a byte at least: while the end's bytes leave room, so do its tokens, and nothing is encoded.
    let Some(end) = reader.cut().filter(|end| written + end.len() + 2 > room) else { return vec![] };
    let end = tok.encode(&end);
    if written + end.len() <= room && written + end.len() + 2 > room { end } else { vec![] }
}
