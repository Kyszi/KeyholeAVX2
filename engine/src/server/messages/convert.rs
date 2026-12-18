//! A request of the Messages API as the conversation the server renders, and a reply as the API's blocks.

use crate::json::{object, Json};
use crate::qwen;
use crate::server::conversation::{Call, Event, Message, Role, Tool};
use crate::server::{call_id, format::Format, generate::Answer, request::{self, Own}, shed::{after, shorten, Rendered}, Api};
use crate::tokenizer::Tokenizer;

/// The signature of every thinking block written. The API's is a check on the reasoning; nothing here
/// needs one, but Claude Code was seen to take and return a block that has one.
const SIGNATURE: &str = "keyhole";

/// The reasoning effort `output_config.effort` asks for, checked; None if it asks for none.
pub(super) fn effort(body: &Json) -> Result<Option<&str>, String> {
    match body.get("output_config").and_then(|c| c.get("effort")) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(e)) if matches!(e.as_str(), "low" | "medium" | "high" | "xhigh" | "max") => Ok(Some(e)),
        Some(e) => Err(format!("output_config.effort is low, medium, high, xhigh or max, not {e}")),
    }
}

/// `text` after what `to` holds, a newline between, as `request::text` joins parts.
fn add(to: &mut String, text: &str) {
    if !to.is_empty() {
        to.push('\n');
    }
    to.push_str(text);
}

/// The request's conversation and tools, as `qwen` takes them.
pub(super) fn conversation(body: &Json) -> Result<(Vec<Message>, Vec<Tool>), String> {
    let message = |role, content: String| Message { role, content, reasoning: String::new(), calls: vec![], pictures: vec![] };
    let mut messages = vec![];
    let system = match body.get("system") {
        Some(Json::Array(blocks)) => Json::Array(blocks.iter().filter(|b| !b.get("text").and_then(Json::str).is_some_and(|t| t.starts_with("x-anthropic-billing-header:"))).cloned().collect()),
        other => other.cloned().unwrap_or(Json::Null),
    };
    let system = request::text(Some(&system), "\n")?; // blocks are paragraphs here, whatever the model
    if !system.is_empty() {
        messages.push(message(Role::System, system));
    }
    let Some(Json::Array(list)) = body.get("messages").filter(|m| m.truthy()) else { return Err("\"messages\" must be a list of at least one message".into()) };
    for m in list {
        let one; // a content given as a string, as the block it stands for
        let blocks = match m.get("content") {
            Some(Json::String(t)) => {
                one = [object([("type", "text".into()), ("text", t.as_str().into())])];
                &one[..]
            }
            Some(Json::Array(blocks)) => &blocks[..],
            _ => return Err("a message's content is a string or a list of blocks".into()),
        };
        let user = match m.get("role").and_then(Json::str) {
            Some("user") => true,
            Some("assistant") => false,
            // Claude Code 2.1 was recorded sending a message of role system among the messages (empty, after the
            // first user message). Refusing it would end the session, as a picture once did: an empty one says
            // nothing and is left out, one with text is read on the user's side.
            Some("system") if blocks.is_empty() => continue,
            Some("system") => true,
            other => return Err(format!("a message's role is user, assistant or system, not {}", other.unwrap_or("missing"))),
        };
        // An assistant's blocks make one message. A user's text blocks make one, and each tool result one
        // of its own, in their order.
        let mut said = message(if user { Role::User } else { Role::Assistant }, String::new());
        for b in blocks {
            match (user, b.get("type").and_then(Json::str)) {
                (_, Some("text")) => {
                    let text = b.get("text").and_then(Json::str).ok_or("a text block needs its text")?;
                    // Blocks are paragraphs, but nothing is joined to a picture: the template writes none there.
                    match said.pictures.last() {
                        Some(&(at, _)) if at == said.content.len() => said.content += text,
                        _ => add(&mut said.content, text),
                    }
                }
                // A picture the user gave: where it stands with its grid if the model sees it (`pictures::look`), else said in a line, not refused.
                (true, Some("image")) => match request::grid(b) {
                    None => add(&mut said.content, request::PICTURE),
                    Some([0, _] | [_, 0]) => add(&mut said.content, request::UNREAD),
                    Some(seen) => said.pictures.push((said.content.len(), seen)),
                },
                (false, Some("thinking")) => add(&mut said.reasoning, b.get("thinking").and_then(Json::str).unwrap_or("")),
                (false, Some("tool_use")) => {
                    let name = b.get("name").and_then(Json::str).ok_or("a tool_use block needs a name")?;
                    said.calls.push(Call { name: name.into(), arguments: b.get("input").map_or("{}".into(), Json::to_string) });
                }
                (true, Some("tool_result")) => {
                    if !said.content.is_empty() || !said.pictures.is_empty() {
                        messages.push(std::mem::replace(&mut said, message(Role::User, String::new())));
                    }
                    let (mut content, mut pictures) = request::content(b.get("content"), "\n")?;
                    if b.get("is_error") == Some(&Json::Bool(true)) {
                        content = format!("Error: {content}");
                        pictures.iter_mut().for_each(|p| p.0 += "Error: ".len());
                    }
                    messages.push(Message { pictures, ..message(Role::Tool, content) });
                }
                // A block of any other type (a document, which Claude Code's Read gives for a PDF) is said in a line
                // where a user's message had it and left out of an assistant's. Refusing it would end the session:
                // Claude Code sends the block again with every request after, as it did the picture.
                (true, _) => add(&mut said.content, request::OTHER),
                (false, _) => {}
            }
        }
        if !user || !said.content.is_empty() || !said.pictures.is_empty() {
            messages.push(said);
        }
    }
    let mut tools = vec![];
    match body.get("tools") {
        _ if body.get("tool_choice").and_then(|c| c.get("type")).and_then(Json::str) == Some("none") => {}
        None | Some(Json::Null) => {}
        Some(Json::Array(list)) => {
            for t in list {
                let name = t.get("name").and_then(Json::str).ok_or("a tool needs a name")?;
                let description = t.get("description").and_then(Json::str).unwrap_or("").into();
                tools.push(Tool { name: name.into(), description, parameters: t.get("input_schema").cloned().unwrap_or(Json::Null) });
            }
        }
        Some(_) => return Err("tools must be a list".into()),
    }
    Ok((messages, tools))
}

/// Qwen's reasoning effort for a request (`qwen::render`'s): one of the template's words (`qwen::effort_in`), or None
/// when `thinking` is disabled.
pub(super) fn qwen_effort(body: &Json, template: qwen::Template) -> Result<Option<&'static str>, String> {
    let e = qwen::effort_in(template, effort(body)?)?;
    Ok(e.filter(|_| body.get("thinking").and_then(|t| t.get("type")).and_then(Json::str) != Some("disabled")))
}

/// The prompt of a Messages request in tokens, with the turns `own` gives, and the tools it declares. Its
/// first `short` steps are in the short form (`shed::shorten`; 0: the conversation as it was sent).
pub(super) fn prompt(tok: &Tokenizer, format: Format, body: &Json, own: Own, short: usize) -> Result<Rendered, String> {
    let (mut messages, tools) = conversation(body)?;
    let mut cut = shorten(&mut messages, short);
    let template = format.template();
    let prompt = qwen::render(tok, template, &messages, &tools, qwen_effort(body, template)?, &mut after(own, short, &mut cut.at))?;
    Ok((prompt, tools, cut))
}

/// The blocks of a streamed reply as its pieces come: a piece of another kind than the open block's
/// closes that block and opens one of its own kind, and a call always opens its own.
#[derive(Default)]
pub(super) struct Blocks {
    open: Option<&'static str>, // the type of the open block
    opened: usize,              // blocks opened so far: the open one is the last
}

impl Blocks {
    /// The events that carry `piece`; `id` names the call it begins, if it begins one.
    pub(super) fn push(&mut self, piece: &Event, id: &str) -> Vec<Json> {
        let (kind, start, delta) = match piece {
            Event::Reasoning(t) => ("thinking", object([("type", "thinking".into()), ("thinking", "".into()), ("signature", "".into())]), object([("type", "thinking_delta".into()), ("thinking", t.as_str().into())])),
            Event::Content(t) => ("text", object([("type", "text".into()), ("text", "".into())]), object([("type", "text_delta".into()), ("text", t.as_str().into())])),
            Event::Call(name) => ("tool_use", object([("type", "tool_use".into()), ("id", id.into()), ("name", name.as_str().into()), ("input", object([]))]), Json::Null),
            Event::Arguments(t) => ("tool_use", Json::Null, object([("type", "input_json_delta".into()), ("partial_json", t.as_str().into())])), // into the call's block
        };
        let mut out = vec![];
        if start != Json::Null && (self.open != Some(kind) || kind == "tool_use") {
            out = self.close();
            out.push(object([("type", "content_block_start".into()), ("index", self.opened.into()), ("content_block", start)]));
            (self.open, self.opened) = (Some(kind), self.opened + 1);
        }
        if delta != Json::Null {
            out.push(self.delta(delta));
        }
        out
    }

    fn delta(&self, delta: Json) -> Json {
        object([("type", "content_block_delta".into()), ("index", (self.opened - 1).into()), ("delta", delta)])
    }

    /// The events that close the open block, if one is: a thinking block's signature, then its end.
    pub(super) fn close(&mut self) -> Vec<Json> {
        let mut out = vec![];
        if self.open == Some("thinking") {
            out.push(self.delta(object([("type", "signature_delta".into()), ("signature", SIGNATURE.into())])));
        }
        if self.open.take().is_some() {
            out.push(object([("type", "content_block_stop".into()), ("index", (self.opened - 1).into())]));
        }
        out
    }
}

/// A reply's blocks, whole: its reasoning, its text, its calls (`start` and `served`, the number drawn at the engine's
/// start and the request's, for the calls' ids: `call_id`).
pub(super) fn content(answer: &Answer, start: u32, served: usize) -> Json {
    let mut blocks = vec![];
    if !answer.reasoning.is_empty() {
        blocks.push(object([("type", "thinking".into()), ("thinking", answer.reasoning.as_str().into()), ("signature", SIGNATURE.into())]));
    }
    if !answer.content.is_empty() {
        blocks.push(object([("type", "text".into()), ("text", answer.content.as_str().into())]));
    }
    for (k, c) in answer.calls.iter().enumerate() {
        // Arguments that are not JSON go out as the model wrote them, as a string, for the client to refuse.
        let input = Json::parse(&c.arguments).unwrap_or_else(|_| c.arguments.as_str().into());
        blocks.push(object([("type", "tool_use".into()), ("id", call_id(Api::Messages, start, served, k).into()), ("name", c.name.as_str().into()), ("input", input)]));
    }
    Json::Array(blocks)
}
