//! `engine serve`: OpenAI's chat-completions API over HTTP/1.1, on 127.0.0.1 unless told, one request at a time;
//! beside it Anthropic's Messages API, for Claude Code (`server/messages.rs`).
//!
//!   POST /v1/chat/completions   messages (roles system, developer, user, assistant with tool_calls, tool
//!                               with tool_call_id), tools, tool_choice, stream, max_tokens or
//!                               max_completion_tokens, temperature, top_p, top_k, seed, reasoning_effort
//!   GET  /v1/models              the model, with its context's tokens under the names other servers give them
//!                               (`context_length`, `context_window`, `max_model_len`: clients that plan a
//!                               conversation by its window read one of them), and with `keyhole`: {context: the
//!                               same, pictures: whether pictures are seen, ...}
//!   GET  /health                 whether the model is loaded and whether a request is with it, and where its kernel shapes came from
//!   POST /v1/messages, /v1/messages/count_tokens   (messages.rs)
//!
//! The two GETs are answered while a reply is written too, and while the model loads `/health` says so (`door.rs`).
//!
//! The answer has the model's reasoning in `reasoning_content` (llama.cpp's server's name for it), its
//! answer in `content`, its calls in `tool_calls`; with `stream`, server-sent events carry the same as
//! deltas, then `data: [DONE]`. The server runs no tools and reads no files but the model's own: it reports
//! the model's calls, and the client runs them and sends the results back as messages.
//!
//! Programs on this PC only unless told, never a web page. The listener is 127.0.0.1's, but a page open in a browser on
//! this PC can send to that address too: answered, it could take the model and the kept context from the
//! program that uses them, and under a name made to point at this PC (DNS rebinding) read the answers and,
//! in `cached_tokens`, how far a guess agrees with the conversation the context holds. So a request with an
//! `Origin` header (a browser sends one with every POST to another site) or with a `Host` that is not
//! 127.0.0.1, localhost or [::1] is refused with 403 (`foreign`). Programs send no `Origin` and name the
//! address they connect to. Both attacks and the check of `Host` are known from other local servers
//! (docs/prior-art.md). With `KEYHOLE_LAN_KEY` set (cli/serve.rs) the listener is every address's of this PC (other
//! devices reach those `KEYHOLE_LAN_AT` names alone, where it is set: server/door.rs), and the
//! programs of the network's other devices are answered if they send that key (`refused`), else with 401; this PC's
//! need none, as before. The connection is plain HTTP: the key and the conversation cross the network as they are.
//!
//! The model's context keeps the tokens of the last request. A new request is rendered whole, and only
//! what follows the longest start it shares with them is run (`Qwen4::rewind`), so a client that sends
//! the whole conversation every time pays for its new messages alone. `usage.prompt_tokens_details.
//! cached_tokens` and the log line of each request (standard error) say how many were kept. Qwen3.8-Flash-
//! Next's context goes back to a checkpoint: its recurrent layers' state sums up every position before, and
//! the engine keeps a few copies of it (`Qwen4::keep`: where each reply starts, and every 1,024 positions).
//! A prompt that differs from the context before the context's end is run from the latest of them at or
//! before the difference (`Qwen4::rewind`), which is what "kept" then counts; the log also says where the
//! two first differ.
//!
//! The start of every conversation is kept. A client starts each of its conversations with the same system
//! turn: its system text and the tools it declares, more than a thousand tokens for the chat window and for
//! Claude Code alike. Where that turn ends (`system_end`) the server has Qwen keep a checkpoint that stays
//! (`Qwen4::pin`, `Stay::Start`; the prompt is cut there as it is read), so that a new conversation in the
//! same engine (the chat window's "New conversation", Claude Code after its own summary or `/clear`, the
//! first shed of a conversation) is read from there, and not from zero, where the engine's own checkpoints
//! have come to by then: measured, a second conversation's first request of 1,526 tokens read 19 in 0.8 s
//! where it read all of them in 17.3 s (results/client.md). It stays while the engine runs and its prompts
//! start so; a prompt with another system text or other tools leaves the context before it, the checkpoint
//! goes with the positions it was of, and one stays at the new start's end. The log says so when one is
//! kept (`msg_N: the system text and the tools end at token T, ...`). It is one of the engine's eight, and
//! the edge's (below) another.
//!
//! The log (what `serve` writes to stderr) has one line of record a request, `msg_N: ... prompt tokens, ...
//! kept, ... run in ... s; ... written in ... s; finish_reason ...`, and while a request is served lines that
//! begin with `now`: what is read (`now msg_N: reading R of P prompt tokens`, then `read D of R in S s` after
//! each piece of the prompt) and how far the reply is (`written W in S s`, about once a second). Counts and
//! seconds only, never text: the app reads them (app/host/status.mjs). After a request's line of
//! record, indented: at how many of its tokens of thinking, of answers and of calls the token written was the
//! most likely one (what a head that drafts the most likely tokens could have had accepted at this sampling); and,
//! for a reply whose calls were anything but the template's own form, what they came to (`msg_N: call markup:
//! ...`, `markup`): how many blocks gave no call, how much went out as text or as a call a client cannot run, and
//! which other shapes were read as calls, each as a count.
//!
//! What the model wrote is the best rendering of what it wrote. For Qwen the server remembers each turn
//! the model wrote that the context still holds (`Turn`): its tokens, and the reply read from them. An
//! assistant's message of a later request that is that reply as the client sends it back (`same`), at the
//! place of the prompt where the context holds the turn, is rendered as those tokens, not as the template
//! renders the message (`own`): the model's `False` the client returns as false, a number written 1.0, a
//! reply cut off whose last newline the reader held back, would otherwise each leave the context and run
//! the whole prompt again. A turn the client changed is rendered by the template, as before. A turn's
//! tokens are followed by the template's `<|im_end|>\n` whether the model ended it or was cut off: a model
//! that had stopped there would have written `<|im_end|>`.
//!
//! Stale parts of a conversation's history leave (`serve --shed MARK [--shed-whole K] [--shed-whole-tokens T]`;
//! without the flag, or with a mark of 0, nothing of this paragraph happens, and a request renders to the tokens it
//! always did). A coding session's
//! context is what the model wrote and what its calls gave back: of two real sessions that filled 131,072
//! tokens, the system text, the tools and the first message were 1.1 and 1.5%, the thinking 30 and 35%, the
//! calls (mostly files' text as arguments) 54 and 33%, their results 14 and 31% (results/client.md). A step
//! is one message of the assistant's with the results that answer its calls. When the prompt a request renders
//! to would hold MARK tokens or more, all but the newest steps are rendered in a short form from then on: K of
//! them stay whole at most (`WHOLE`), and of those only as many as leave T tokens or fewer out of their short
//! form (`WHOLE_TOKENS`; 0: no such bound), the newest one however long (`keep`). Every shed reads the steps it
//! leaves whole again, and a step can be thousands of tokens of reasoning and a long result: in a session of 149
//! requests in the app four steps whole held 27,640 tokens at a shed that freed 7,053 (results/client.md). The short form
//! (`shorten`): the step's reasoning goes; a call keeps its name and its short arguments, a string among
//! them of more than `LONG_ARGUMENT` characters becomes `…` (`PLACE`), and the result that answers the call
//! begins with a line that says what `…` stands for and how many characters (`placed_line`; the note in the
//! call itself, as it was, with `KEYHOLE_SHED_NOTE=0`: the model copied it into new calls as their command);
//! a result of more than `LONG_RESULT` characters keeps its first and last lines around a line that says how
//! many characters are no longer shown; a picture in a result becomes a line. A call the model writes that
//! holds `…` as a whole string or a note of these is never sent (`Server::generate`): the model writes on after
//! a short answer of the server's, in the same reply. The person's messages and the model's answers stay
//! whole, and every call stays with its result, in order. The short form of a step is made from that step
//! alone, so it is the same tokens in every later request, and the prompt's start stays as the context holds
//! it. The server remembers how many steps are short and what the conversation up to there is (`Edge`: a hash
//! of it as rendered); a request that does not start so is another conversation, and the edge is forgotten, as it
//! is for one with fewer steps after the edge than its shed left whole (a client took steps back): its newest
//! steps stay whole.
//! Within a conversation the edge only moves forward, and the next shed comes when the prompt again holds
//! MARK or more and a quarter of MARK more than the last shed left: a history whose short form and steps left
//! whole are most of MARK would otherwise be shed at every request. A shed
//! changes the prompt where its old edge was, far from the context's end, where Qwen keeps few checkpoints:
//! the server has the engine keep one at the edge (`Qwen4::pin`; the prompt is cut there as it is read), so
//! the next shed reads again what follows its old edge and no more. After a shed the steps left whole are the
//! template's rendering, not the model's own tokens (`own`): their place in the prompt has changed. The log
//! has a line of record for each shed (`msg_N: shed S steps ...`: steps, tokens before and after, tokens read
//! again, seconds), and the reply to that request has `keyhole_shed`: {steps, from, to} in its `usage`
//! (messages.rs: in the stream's first event too, and beside `input_tokens` in a count, which changes
//! nothing), from which a client can say that room was made. The short form is made of the conversation
//! before the template renders it. For measuring what the checkpoint at the edge saves, `KEYHOLE_SHED_PIN=0`
//! leaves it out.
//!
//! Pictures. Qwen3.8-Flash-Next sees them when `serve` is given its vision part (`--vision MMPROJ.gguf`:
//! `Server::sees`, `Eyes`): a picture in a user's message or in a tool's result (the Messages API's `image`
//! block with a base64 source, which is how Claude Code sends a Read of a picture file; chat completions'
//! `image_url` with a `data:` URL) stands in the prompt as the template writes it, `<|vision_start|>`, an
//! `<|image_pad|>` for each of its tokens, `<|vision_end|>`, and the model reads the vision encoder's rows at
//! those places (qwen4_vision.rs, docs/qwen4-vision.md; `Qwen4::see`). The server reads no file for it: the
//! picture is the request's bytes, decoded in memory (`look`) and resized at once to `PICTURE_TOKENS` at most (or
//! `--picture-tokens N`), at which size it is held until it is encoded. The vision part's weights are read when
//! a picture comes that the server has no rows of, and kept from then on (`Eyes`): a session without pictures
//! holds none of them. Rows are kept by the hash of the picture's bytes for as long as the conversation sends
//! the picture, and a picture sent several times in one request is decoded and encoded once (`look`). What the
//! context keeps of a prompt counts a picture by that hash, since every picture of one size is the same tokens
//! (`until`). A picture's tokens are tokens of the prompt in `usage`, in the limits and in the refusals. The log says
//! how many pictures a prompt holds, how many of its tokens they are, and the seconds and VRAM a new one cost.
//! Without the vision part a picture is a line of text in the prompt (`PICTURE`), as is one
//! that cannot be read (`UNREAD`): a request is never refused for a picture, but for holding more than 256 of them
//! with the vision part (`MOST_PICTURES`), each of which would be decoded; the refusal says so.
//!
//! Choices of this server: tool_choice "none" declares no tools to the model (llama.cpp declares them and
//! drops the calls the model then makes), and a call the model writes all the same ends the reply;
//! "required" and a named function are taken as "auto". Temperature, top_p and top_k not given are the
//! model file's (`general.sampling.*`: Qwen3.8-Flash-Next's 1, 0.95 and 20), and with KEYHOLE_SAMPLING=model they are
//! the model file's whatever a request gives (`request::model_sampling`: a client that asks for nearly the most likely
//! token makes a thinking model repeat itself),
//! and where it has none 1, 1 and no top_k (the APIs' defaults); top_k 0 is no top_k, and one past the vocabulary
//! is the whole vocabulary; the seed is the clock's. A temperature outside 0 to 2 (OpenAI's range), a top_p outside
//! (0, 1] and a max_tokens below 1 are refused with a message that names the field and its range (`request`).
//! A conversation that does not leave room for a
//! token in the context (--ctx) is refused with the API's `context_length_exceeded`; a reply that
//! reaches the end of the context stops there with finish_reason "length". What a request makes the server hold is
//! bounded before it is held: a body grows as it comes, the bodies held at once and those read at once have bounds of
//! their own past which a request gets 503 (`http::HELD_MOST`, `http::READ_AT_ONCE`), a body of more JSON values than a
//! conversation of the context could hold is refused as the parser reaches the bound (`request::most_values`), and a
//! conversation of more text than a prompt of the context could hold before it is tokenized (`Tokenizer::bound`). A call
//! whose arguments are not a JSON object is a call with no parameters (`qwen::template`, `parameters`). An error of the
//! engine in the middle of a reply ends it in the API's words, and the context is forgotten (`Server::failed`). Not
//! understood: `n`, `stop`, `response_format`, `logprobs`, parts of content that are neither text nor pictures, and a
//! conversation that ends with an assistant message (llama.cpp continues that message; here it is a finished message
//! like any other).
//!
//! The chat format is the model's: Qwen3.8-Flash-Next's ChatML with tags (`qwen.rs`), or the same format with
//! Qwen4-35B-A3B's template, which its file's template text selects (`format.rs`, `qwen::qwen4exp`). Above it
//! both APIs are the same. For Flash-Next, reasoning_effort xhigh, medium and low are the template's own, high
//! and max are taken as xhigh, minimal as low, none turns the reasoning off, and none given is the template's
//! default, xhigh. Qwen4-35B-A3B's template takes xhigh, high and low (`qwen::effort_in`).
//!
//! The effort's word is the template's instruction alone: the models' makers set no cap on thinking (Qwen4-35B-A3B's
//! card: up to 262,144 tokens of reasoning), and the effort's own caps of before (1,024 tokens at low to 16,384 at
//! max) closed the thinking of a tenth of the replies of a long session. A Qwen reply thinks up to half of its room
//! (`request::think_cap`: its max_tokens, or the context left where that is less), so that a reply with little room
//! still has some left to act: one that has thought that long without `</think>` gets the template's close
//! (`qwen::CLOSE`) from the server, as if the model had written it, and the model goes on to its answer and its
//! calls. Thinking that only repeats itself is closed as soon as it is seen to (`repeats.rs`). The client is sent
//! those tokens as any others, the context and the turn the server remembers hold them, and the log says so as it
//! happens (`msg_N: the thinking reached its cap ...`). Left with no cap at all, a model was once seen to think for
//! all the 8,192 tokens Claude Code asked for and do nothing (results/client.md). For measuring: `KEYHOLE_THINK=N`
//! puts the cap at N tokens (0: none), and `KEYHOLE_THINK_CLOSE=TEXT` writes TEXT in place of the close (`</think>`
//! in it is the token).
//!
//! A reply's limit (`max_tokens`, or the context's end) may fall inside a call. A call cut there has half a value,
//! the client refuses it, and what the model wrote is lost: once a whole file, 16,384 tokens in 498 s
//! (results/client.md). A tool may say that it takes such a call by declaring the parameter `qwen::CUT`
//! (app/claude/tools-server.mjs's `write` does). Where the limit would cut a string value of a Qwen reply's call to such a tool,
//! the server ends the call instead (`ending`), as the template would have written the rest: the value's end, that
//! parameter set to the name of the one that was cut, the call's end and the turn's. These tokens are written as the
//! thinking's close is, so the client, the context and the turn the server remembers hold the same. They are the
//! last tokens of the reply's own room (24 in Qwen's vocabulary: the model's text ends that much sooner), so the
//! reply stays within `max_tokens` and within the context. The reply then ends as a call (finish_reason tool_calls),
//! and the log says so (`msg_N: the limit would cut a call ...`). A call to any other tool is cut as before.
//!
//! A reply that only repeats itself is ended (`Repeats`). A model can fall into a loop and write the same passage
//! again and again, to its thinking's cap and then on until the reply's room is full: at a large context that is tens
//! of thousands of tokens, and minutes. While a reply is written the server counts, for every period p up to 400
//! tokens, how many of its last tokens in a row are each the token p before them. Where 600 are, with a period of 200
//! or less, in Qwen's thinking (`LOOP_THINKING`), the server closes the thinking as at its cap, and the reply goes on:
//! thinking is not output, and the model then answers. Where 2,000 are, with a period of 400 or less, anywhere else
//! (`LOOP_REPLY`: an answer or a call), the reply ends as at its
//! limit, with finish_reason "length" (the Messages API's "max_tokens"). The token after them is not written, as at
//! the limit. A loop is thus four copies of a passage back to back in thinking, and six anywhere else, so text that
//! writes a passage twice or three times (a draft and its final form) never trips it, however long the passage; what
//! trips it is a passage at least that many times over, or 600 and 2,000 tokens of one short cycle and nothing else (an
//! array of zeros written out to hundreds of them). The longest such run in the tokenizer's fixture (329 texts, 71,157
//! tokens of code, docs and Wikipedia) is 32 tokens. The log says so (`msg_N: the thinking repeats itself ...`,
//! `msg_N: the reply repeats itself ...`), with counts only. A token costs a comparison a period: 0.24 us where
//! nothing repeats (the test `a_loop_is_told_by_its_period_and_its_length`), where the model's token takes 8 to 25 ms.
//! `KEYHOLE_LOOP_GUARD=0` turns the guard off.
//!
//! A field of our own, for a client whose replies must repeat (`lab/agent.py`): `keyhole_restart: true`. Never
//! waiting for the SSD, a reply also depends on what RAM and VRAM hold, which every request before has changed;
//! with it the server forgets its context and puts them back to what they held after the warm-up
//! (`Qwen4::restart`), and runs the prompt whole; in both
//! modes the request is rendered without the turns the server remembers. Exact, the field does nothing
//! else: the reply's tokens depend on its request and the turns of the model's it carries back, and with
//! `--still` its every bit.

use crate::gguf::Gguf;
use crate::json::{object, Json};
use crate::qwen4::Qwen4;
use crate::tokenizer::Tokenizer;
use std::io::{self, Write};
use std::net::TcpStream;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub mod conversation;
mod door;
mod format;
mod generate;
mod http;
mod messages;
mod park;
mod pictures;
mod repeats;
mod request;
mod shed;
#[cfg(test)]
mod tests;

pub use door::Door;
pub use format::{not_served, Format};
pub use pictures::{picture_costs, PICTURE_TOKENS};
pub use request::{model_sampling, prompt, prompt_seen, sampling, Own};
pub use shed::{Cut, Rendered, Shed, WHOLE, WHOLE_TOKENS};
use door::To;
use http::{error, event, reply};
use pictures::{Eyes, Look};
use repeats::Turn;
use request::{request, Render, Request};
use shed::Edge;

pub struct Server {
    m: Qwen4,
    tok: Tokenizer,
    format: Format,
    sampling: (f64, f64, Option<usize>), // temperature, top_p and top_k when a request gives none: the file's
    model_sampling: bool, // KEYHOLE_SAMPLING=model: the file's whatever a request gives (`request::model_sampling`)
    vocab: Vec<String>,
    name: String,   // the model, as /v1/models names it
    held: Vec<u32>, // the tokens the model's context holds
    turns: Vec<Turn>, // the model's turns among them (Qwen)
    eyes: Option<Eyes>, // what pictures are seen with (`sees`); without, a picture is a line of text
    pictured: Vec<(usize, u64)>, // the pictures the context holds: each one's first place among `held`, and its hash
    shed: Option<Shed>, // when stale parts of a history leave (`sheds`); without, none do
    edge: Edge,         // how far the conversation the server holds is shed
    served: usize,
    start: u32,         // drawn at the engine's start, in every call's id (`call_id`)
    moments: Moments, // with KEYHOLE_TIMES, a request's moments for its line of parts (`Moments::line`)
    files: Vec<(&'static str, Json)>, // what /v1/models says of the files the model came from (`files`)
    parked: Vec<park::Slot>, // conversations parked in RAM (KEYHOLE_PARK, server/park.rs)
}

/// The API a request came by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Api {
    Chat,     // OpenAI's chat completions
    Messages, // Anthropic's Messages API
}

/// A number drawn at each start of the engine (`Server::start`), from the system's randomness and the clock.
fn drawn() -> u32 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_nanos()));
    h.write_u32(std::process::id());
    h.finish() as u32
}

/// The id of the `k`-th call of the reply to the `served`-th request, by `api`: `call_...` as OpenAI's API names a call,
/// `toolu_...` as Anthropic's does, with `start`, the number drawn at the engine's start. The requests are counted from 1
/// at every start, and before the number the ids began again with them: a conversation that went on after a start held
/// two calls of one id, and a client that pairs a call's result with its call by id (Claude Code's record of its tools,
/// an OpenAI client's map of calls) could take one for the other.
pub(super) fn call_id(api: Api, start: u32, served: usize, k: usize) -> String {
    let kind = match api {
        Api::Chat => "call",
        Api::Messages => "toolu",
    };
    format!("{kind}_{start:08x}_{served}_{k}")
}

/// The end of a reply that failed (`Server::failed`), with `message`, in the words of `api`: a stream gets an error event
/// and its end (chat completions: `data: {"error": ...}` and `data: [DONE]`; the Messages API: `event: error`, as that
/// API ends a stream that fails), and a request that does not stream a 500 with the error.
pub(super) fn failure(s: &TcpStream, api: Api, stream: bool, message: &str) -> io::Result<()> {
    let anthropic = || object([("type", "error".into()), ("error", object([("type", "api_error".into()), ("message", message.into())]))]);
    match (api, stream) {
        (Api::Chat, true) => {
            event(s, &error(message, "server_error", None))?;
            event(s, "[DONE]")?;
            (&mut &*s).write_all(b"0\r\n\r\n")
        }
        (Api::Chat, false) => reply(s, 500, &error(message, "server_error", None)),
        (Api::Messages, true) => {
            messages::send(s, &anthropic())?;
            (&mut &*s).write_all(b"0\r\n\r\n")
        }
        (Api::Messages, false) => reply(s, 500, &anthropic().to_string()),
    }
}

/// A request's moments, for the line of its parts that the server prints with KEYHOLE_TIMES after its stream's
/// end (`messages`): where the time between two requests goes outside the read and the reply.
#[derive(Default)]
pub(super) struct Moments {
    ended: Option<Instant>,    // the request before's connection closed
    accepted: Option<Instant>, // this request's connection taken, or the request before ended where that came later
    handled: Option<Instant>,  // its body read, its handler begun
    started: Option<Instant>,  // its stream's first event sent
    read: Option<Instant>,     // its read begun (`generate`, after the context went back)
    first: Option<Instant>,    // the reply's first token picked: the read's end
    last: Option<Instant>,     // the reply's last token said
}

impl Moments {
    /// With KEYHOLE_TIMES, "msg_N: the request's parts, ms: ...": each part from the moment before it, in
    /// milliseconds. "The server waiting for it" runs from the close of the connection before, whatever it asked.
    pub(super) fn line(&self, id: &str) -> Option<String> {
        std::env::var_os("KEYHOLE_TIMES")?;
        let ms = |a: Option<Instant>, b: Option<Instant>| match (a, b) {
            (Some(a), Some(b)) => format!("{:.1}", 1e3 * b.saturating_duration_since(a).as_secs_f64()),
            _ => "-".into(),
        };
        let end = Some(Instant::now());
        Some(format!(
            "{id}: the request's parts, ms: the server waiting for it {}, its body read {}, to its stream's first event {}, then to its read {}, the read {}, the reply {}, after its last token {}",
            ms(self.ended, self.accepted),
            ms(self.accepted, self.handled),
            ms(self.handled, self.started),
            ms(self.started, self.read),
            ms(self.read, self.first),
            ms(self.first, self.last),
            ms(self.last, end)
        ))
    }
}

impl Server {
    pub fn new(m: Qwen4, g: &Gguf, format: Format, name: String) -> Server {
        // A render tokenizes no more text than a prompt of the context could hold (`Tokenizer::bound`).
        let mut tok = Tokenizer::new(g);
        tok.bound(m.ctx);
        Server { m, tok, format, sampling: sampling(g), model_sampling: model_sampling(), vocab: g.tokens.clone(), name, held: vec![], turns: vec![], eyes: None, pictured: vec![], shed: None, edge: Edge::default(), served: 0, start: drawn(), moments: Moments::default(), parked: vec![], files: vec![] }
    }

    /// The engine failed while it wrote the reply to `id`, of `api`, streamed or not (a read of the drive, the GPU, a
    /// parked conversation taken back: `Server::generate`'s errors). The client is told so in its API's words (`failure`),
    /// and the server forgets what its context holds, which the failure may have left otherwise than the server counts
    /// it: the next request is read whole. Before, the error ended the request where it stood: a stream stopped in the
    /// middle of its events with no end, and a request that does not stream had no answer at all, so a client saw a
    /// broken connection, and some sent the same request again into the same error.
    pub(super) fn failed(&mut self, s: &TcpStream, id: &str, api: Api, stream: bool, e: io::Error) -> io::Result<()> {
        eprintln!("{id}: the engine failed while it wrote the reply ({e}); the client is told so, and the context is forgotten: the next request is read whole");
        (self.held.clear(), self.pictured.clear(), self.turns.clear());
        failure(s, api, stream, &format!("the engine failed while it wrote the reply: {e}"))
    }

    /// What /v1/models says, under `keyhole`, of the files the model came from (serve.rs): the model's, the n-gram
    /// table's where --ple gave it, the drafting head's.
    pub fn files(&mut self, files: Vec<(&'static str, Json)>) {
        self.files = files;
    }

    /// A request read under the server's rule for shedding and what it remembers of the conversation it holds
    /// (`request`, `rendered`); the model's own turns are those the context holds.
    fn read(&self, body: &Json, prompt: Render) -> Result<Request, String> {
        request(&self.tok, self.format, self.sampling, self.model_sampling, self.m.vocab, body, prompt, &mut |before, m| self.own_turn(before, m), (self.shed, self.edge))
    }

    /// The pictures of a request that its prompt holds (`see`): not those that the short form no longer shows. A picture
    /// new to the server is decoded once a request, at its first copy (`look`), and its other copies carry no pixels:
    /// where the short form leaves that copy out, the first copy the prompt holds takes its pixels.
    fn accept(&self, r: &Request, looks: Vec<Look>) -> Vec<Look> {
        let (mut kept, mut left) = (vec![], vec![]);
        for (k, look) in looks.into_iter().enumerate() {
            if r.unseen.contains(&k) { left.push(look) } else { kept.push(look) }
        }
        for gone in left.into_iter().filter(|l| l.pixels.is_some()) {
            if let Some(first) = kept.iter_mut().find(|l| l.hash == gone.hash) {
                first.pixels = gone.pixels;
            }
        }
        kept
    }

    /// Answers the requests for the model that come through `door`, one at a time, until the process is stopped.
    pub fn run(&mut self, door: Door) -> io::Result<()> {
        let (t, p, k) = self.sampling;
        // The checkpoints' memory made before the first request, not in its read and the next seven's (`checkpoints_ahead`).
        let t0 = Instant::now();
        let bytes = self.m.checkpoints_ahead();
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            eprintln!("the checkpoints' memory made: {:.0} MB of RAM in {:.1} ms", bytes as f64 / 1e6, 1e3 * t0.elapsed().as_secs_f64());
        }
        let whose = if self.model_sampling { "whatever a request says (KEYHOLE_SAMPLING=model)" } else { "unless a request says otherwise" };
        eprintln!("serving {} on http://{}/v1, a context of {} tokens; {whose}, temperature {t}, top_p {p:.2}, top_k {k:?}", self.name, door.at, self.m.ctx);
        // Where other programs reach it, and where the settings of some coding tools are written down.
        eprintln!("  other programs: OpenAI's API at http://{0}/v1, Anthropic's at http://{0}, no API key needed; the settings for VS Code, Cline, Continue, Aider, OpenCode and Claude Code are in docs/other-tools.md", door.at);
        if door.lan {
            eprintln!("  other devices of the network: the same under this PC's address there, port {}, with the key of KEYHOLE_LAN_KEY as the API key", door.at.port());
        }
        self.park_said();
        door.loaded(self.models(), self.m.tune.word());
        while let Some(asked) = door.next() {
            self.moments.accepted = Some(self.moments.ended.map_or(asked.taken, |ended| ended.max(asked.taken)));
            self.moments.handled = Some(Instant::now());
            let answered = match asked.to {
                To::Chat => self.chat(&asked.s, &asked.body),
                To::Messages => self.messages(&asked.s, &asked.body),
                To::Count => self.count_tokens(&asked.s, &asked.body),
            };
            if let Err(e) = answered {
                eprintln!("a request failed: {e}"); // the client's connection, most often: the server goes on
            }
            drop(asked);
            self.moments.ended = Some(Instant::now());
        }
        Ok(())
    }

    /// The answer to GET /v1/models, the same for as long as the model is served.
    fn models(&self) -> String {
        // `keyhole` is this server's own: what a client must know to plan a conversation, and cannot ask the model.
        // `tune`: where the load's kernel shapes came from (crate::tune::State: tuned, checked, built-in, unverified, none).
        let mut own = object([("context", self.m.ctx.into()), ("pictures", Json::Bool(self.eyes.is_some())), ("drafting", Json::Bool(self.m.has_head())), ("tune", self.m.tune.word().into())]);
        if let Json::Object(fields) = &mut own {
            fields.extend(self.files.iter().map(|(k, v)| (k.to_string(), v.clone())));
        }
        // The context's tokens, prompt and reply together, as OpenRouter (`context_length`), others
        // (`context_window`) and vLLM (`max_model_len`) name them: a client that finds none of them
        // assumes a window of its own, and one that assumes a small one cuts the conversation short.
        let ctx = self.m.ctx;
        let model = object([
            ("id", self.name.as_str().into()),
            ("object", "model".into()),
            ("created", 0usize.into()),
            ("owned_by", "keyhole".into()),
            ("context_length", ctx.into()),
            ("context_window", ctx.into()),
            ("max_model_len", ctx.into()),
            ("keyhole", own),
        ]);
        object([("object", "list".into()), ("data", Json::Array(vec![model]))]).to_string()
    }
}
