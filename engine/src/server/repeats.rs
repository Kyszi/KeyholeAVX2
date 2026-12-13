//! What the model wrote, as it comes back: the turns the context holds and the reply each was read as;
//! and a reply that only repeats itself, and the call markup of a reply, for the log.

use super::generate::Answer;
use super::conversation::{Message, Tool};
use crate::json::Json;
use crate::qwen;

/// A turn the model wrote that the context holds: `held[from..to]`, from the `<|im_start|>` of the prompt it
/// answered to its last token run (the one that ended the turn is not), the reply read from it, and the tools
/// that prompt declared (whose defaults a client may fill into the turn's calls: `same`).
#[derive(Clone)]
pub(super) struct Turn {
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) said: Answer,
    pub(super) tools: Vec<Tool>,
}

/// Whether two JSON values are the same value: numbers by what they are worth, objects whatever the order of their members.
fn alike(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Number(_), Json::Number(_)) => a.number() == b.number(),
        (Json::Array(x), Json::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(a, b)| alike(a, b)),
        (Json::Object(x), Json::Object(y)) => x.len() == y.len() && x.iter().all(|(k, v)| b.get(k).is_some_and(|w| alike(v, w))),
        _ => a == b,
    }
}

/// Whether a call's arguments as a client sends them back, `back`, are those the model wrote, `wrote`: every
/// member the model wrote is there with a value alike, and every member the client added is one the tool's
/// `parameters` give a default, with that default as its value (Claude Code adds `replace_all: false` to an
/// Edit call that has none).
fn same_arguments(wrote: &Json, back: &Json, parameters: &Json) -> bool {
    let default = |k: &str| parameters.get("properties").and_then(|p| p.get(k)).and_then(|s| s.get("default"));
    match (wrote, back) {
        (Json::Object(written), Json::Object(sent)) => {
            written.iter().all(|(k, v)| back.get(k).is_some_and(|w| alike(v, w)))
                && sent.iter().all(|(k, w)| wrote.get(k).is_some() || default(k).is_some_and(|d| alike(d, w)))
        }
        _ => alike(wrote, back),
    }
}

/// Whether `m`, an assistant's message of a request, is `said`, a reply as the server sent it to a request that
/// declared `tools`, as a client sends it back: the same text, the same calls with the same arguments as values
/// (a client parses them and writes them again: 1.0 as 1, members in another order, defaults filled in:
/// `same_arguments`), and the same reasoning unless the client left it out. White space at either end of the
/// text or the reasoning does not count (the template trims it). A reply cut off inside a call has that call's
/// arguments unclosed (the only arguments that are not JSON): a client cannot send that half back as the model
/// wrote it, so of such a call only the name counts, and the client may leave the call out.
pub(super) fn same(said: &Answer, m: &Message, tools: &[Tool]) -> bool {
    let value = |a: &str| Json::parse(a).unwrap_or_else(|_| a.into());
    let parameters = |name: &str| tools.iter().find(|t| t.name == name).map_or(&Json::Null, |t| &t.parameters);
    let half = said.calls.last().is_some_and(|c| Json::parse(&c.arguments).is_err());
    let whole = said.calls.len() - half as usize; // the calls that are complete
    said.content.trim() == m.content.trim()
        && (m.reasoning.trim().is_empty() || said.reasoning.trim() == m.reasoning.trim())
        && m.calls.len() >= whole
        && said.calls[..whole].iter().zip(&m.calls).all(|(a, b)| a.name == b.name && same_arguments(&value(&a.arguments), &value(&b.arguments), parameters(&a.name)))
        && (m.calls.len() == whole || (half && m.calls.len() == whole + 1 && m.calls[whole].name == said.calls[whole].name))
}

/// The tokens of the model's turn that `m`, an assistant's message of a request, sends back, if the context
/// holds that turn right after `before` (the request's prompt up to the message): Qwen's prompt then holds
/// them in place of the template's rendering of `m` (`qwen::render`).
pub(super) fn own(turns: &[Turn], held: &[u32], before: &[u32], m: &Message) -> Option<Vec<u32>> {
    let t = turns.iter().find(|t| t.from == before.len() && same(&t.said, m, &t.tools))?;
    held.get(t.from..t.to).filter(|_| held.starts_with(before)).map(<[u32]>::to_vec)
}

/// A loop in Qwen's thinking (the module's documentation): this many tokens in a row each the token a period before
/// them, the period this long at most. The thinking is then closed as at its cap.
pub(super) const LOOP_THINKING: (usize, usize) = (600, 200);

/// A loop anywhere else: the reply then ends as at its limit.
pub(super) const LOOP_REPLY: (usize, usize) = (2000, 400);

/// The tokens of a reply so far, and for each period p up to `LOOP_REPLY`'s, how many of the last of them in a row are
/// each the token p before them (`runs[p - 1]`).
pub(super) struct Repeats {
    tokens: Vec<u32>,
    runs: Vec<usize>,
}

impl Repeats {
    pub(super) fn new() -> Repeats {
        Repeats { tokens: vec![], runs: vec![0; LOOP_REPLY.1] }
    }

    pub(super) fn push(&mut self, token: u32) {
        let n = self.tokens.len();
        for (k, run) in self.runs.iter_mut().enumerate() {
            *run = if n > k && self.tokens[n - 1 - k] == token { *run + 1 } else { 0 };
        }
        self.tokens.push(token);
    }

    /// The smallest period up to `most` with which `tokens` or more of the last in a row repeat, and how many do.
    pub(super) fn looped(&self, (tokens, most): (usize, usize)) -> Option<(usize, usize)> {
        self.runs[..most].iter().position(|&run| run >= tokens).map(|k| (k + 1, self.runs[k]))
    }
}

/// What a reply's call markup came to, in the log's words, for a reply that declared `tools`: counts only, never text.
/// First what reached the client otherwise than as a call it can run (blocks that gave no call, text skipped inside a
/// call, a `<function=` or `<tool_call>` that went out as text, calls of a tool the request does not declare, calls
/// whose arguments are not a JSON object), then the shapes other than the template's own that were read as calls
/// (`qwen::Markup`). None when all of them are none.
pub(super) fn markup(answer: &Answer, tools: &[Tool], m: &qwen::Markup) -> Option<String> {
    let tags = |s: &str| s.matches("<function=").count() + s.matches("<tool_call>").count();
    let lost = [
        ("blocks that gave no call", m.unread),
        ("runs skipped inside calls", m.skipped),
        ("calls ended unrunnable, a value cut at a closer it held", m.unrun),
        ("tags as text in the answer", tags(&answer.content)),
        ("tags as text in the thinking", tags(&answer.reasoning)),
        ("calls of no declared tool", answer.calls.iter().filter(|c| !tools.iter().any(|t| t.name == c.name)).count()),
        ("calls whose arguments are no JSON object", answer.calls.iter().filter(|c| !matches!(Json::parse(&c.arguments), Ok(Json::Object(_)))).count()),
    ];
    fn list(counts: &[(&str, usize)]) -> String {
        counts.iter().filter(|(_, n)| *n > 0).map(|(what, n)| format!("{what} {n}")).collect::<Vec<_>>().join(", ")
    }
    let (lost, read) = (list(&lost), list(&m.read()));
    let parts: Vec<String> = [lost, if read.is_empty() { read } else { format!("read as calls: {read}") }].into_iter().filter(|p| !p.is_empty()).collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}
