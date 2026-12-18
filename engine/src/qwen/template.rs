//! Rendering a conversation into the tokens of a prompt, as each model file's chat template renders it.

use crate::server::conversation::{Message, Role, Tool};
use crate::json::Json;
use crate::tokenizer::Tokenizer;

const XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
const TOOLS: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const FORMAT: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// The chat templates `render` renders: the model file's `tokenizer.chat_template`, which the server picks by the
/// file's architecture (server.rs, `Format`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Template {
    /// Qwen3.8-Flash-Next's (`qwen4exp`).
    FlashNext,
    /// Qwen4-35B-A3B's file's (`qwen4exp`, like Flash-Next's, told from it by its text: `qwen4exp`). Another text
    /// throughout (`render_qwen4`): its system turn always comes first and says only the reasoning effort, which is
    /// one of xhigh, high (its default), low and off, and the tools it declares, in other words than Flash-Next's;
    /// a system or developer message is a turn of its own wherever it stands; a tool's result is a `tool` turn of its
    /// own; an assistant's turn is `<think>`, its reasoning, `</think>` and its text with no newlines between, and
    /// its calls right after them; the messages' text is not trimmed, an assistant's text and reasoning but.
    Qwen4,
}

/// FNV-1a of a template's bytes (`qwen4exp`).
fn fnv(template: &str) -> u64 {
    template.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// The template of a `qwen4exp` file: Qwen4-35B-A3B's, told by its text (FNV-1a `ae90f9368635a80a`, 11,373 bytes of
/// unsloth's Q8_0 file), or Flash-Next's for any other, as before Qwen4-35B-A3B was known.
pub fn qwen4exp(template: Option<&str>) -> Template {
    match template.map(fnv) {
        Some(0xae90_f936_8635_a80a) => Template::Qwen4,
        _ => Template::FlashNext,
    }
}

/// The template's reasoning effort for an API's word: xhigh, medium and low are the template's own; high and
/// max are taken as xhigh and minimal as low (the template refuses them); none turns reasoning off (None);
/// no word is the template's default, xhigh.
pub fn effort(word: Option<&str>) -> Result<Option<&'static str>, String> {
    match word {
        None | Some("xhigh" | "high" | "max") => Ok(Some("xhigh")),
        Some("medium") => Ok(Some("medium")),
        Some("low" | "minimal") => Ok(Some("low")),
        Some("none") => Ok(None),
        Some(w) => Err(format!("the reasoning effort is none, minimal, low, medium, high, xhigh or max, not {w}")),
    }
}

/// `effort` for the template that renders it: Qwen4-35B-A3B's own efforts are xhigh, high and low (`off`: None), so
/// xhigh and max are xhigh, high, medium and no word its default high, low and minimal low; the others' as `effort`.
pub fn effort_in(template: Template, word: Option<&str>) -> Result<Option<&'static str>, String> {
    match (template, word) {
        (Template::Qwen4, Some("high" | "medium") | None) => Ok(Some("high")),
        _ => effort(word),
    }
}

/// How a render refused for text past the tokenizer's bound begins (`Prompt::done`): in the words of Anthropic's API for
/// a prompt longer than the context, on which Claude Code shortens a conversation.
pub const TOO_LONG: &str = "prompt is too long: its text of ";

/// What the server writes to close a reply's thinking at its cap, as the template closes reasoning: a newline (left out
/// when the reasoning ends in one), `</think>`, and the blank line after it.
pub const CLOSE: &str = "\n</think>\n\n";

/// Jinja's `trim` in llama.cpp: the ASCII whitespace of C's `isspace`.
const SPACE: [char; 6] = [' ', '\t', '\n', '\x0b', '\x0c', '\r'];

pub(super) fn trim(s: &str) -> &str {
    s.trim_matches(SPACE)
}

/// The tokens of a prompt: text is gathered up to the template's next special token and tokenized at once. Only the
/// template's own special tokens are tokens (`template`); the conversation's text is all text (`text`), so a message
/// that spells `<|im_end|>` is those characters. llama.cpp parses special tokens across the whole rendered prompt,
/// the messages' text too: the two differ for such a message.
///
/// A render tokenizes no more text than the tokenizer's bound (`Tokenizer::bound`: what a prompt of the server's context
/// could hold): past it, no more text is kept or tokenized, and the render is refused (`done`).
struct Prompt<'a> {
    tok: &'a Tokenizer,
    ids: Vec<u32>,
    text: String,
    said: usize, // the bytes of text this render was given
}

impl<'a> Prompt<'a> {
    fn new(tok: &'a Tokenizer) -> Prompt<'a> {
        Prompt { tok, ids: vec![], text: String::new(), said: 0 }
    }

    /// Whether the text so far is within the tokenizer's bound.
    fn within(&self) -> bool {
        self.said <= self.tok.most_text().0
    }

    /// Text to tokenize at the next flush, within the bound.
    fn add(&mut self, s: &str) {
        self.said = self.said.saturating_add(s.len());
        if self.within() {
            self.text += s;
        }
    }

    fn flush(&mut self) {
        if self.within() {
            self.ids.extend(self.tok.encode_text_kept(&self.text));
        }
        self.text.clear();
    }

    /// The prompt's tokens, or the refusal of a conversation of more text than the bound.
    fn done(mut self) -> Result<Vec<u32>, String> {
        self.flush();
        let (most, longest) = self.tok.most_text();
        match self.within() {
            true => Ok(self.ids),
            false => Err(format!("{TOO_LONG}{} bytes is more than a context of {} tokens holds, at {longest} bytes a token at most", self.said, most / longest.max(1))),
        }
    }

    /// What the template writes: the special tokens in it (`<|im_end|>`, `<tool_call>` ...) are the tokens.
    fn template(&mut self, mut s: &str) {
        while let Some((at, len, id)) = s.char_indices().find_map(|(i, _)| self.tok.special_at(&s[i..]).map(|(len, id)| (i, len, id))) {
            self.add(&s[..at]);
            self.flush();
            self.ids.push(id);
            s = &s[at + len..];
        }
        self.add(s);
    }

    /// What the conversation says: all of it is text.
    fn text(&mut self, s: &str) {
        self.add(s);
    }

    /// What a user's message or a tool's result says, trimmed as the template trims it, with each of its
    /// pictures where it stands, as the template and the model's processor write one: `<|vision_start|>`,
    /// an `<|image_pad|>` for each of its nx · ny tokens, `<|vision_end|>` (docs/qwen4-vision.md section 6).
    /// A picture is not white space: only the text before the first and after the last is trimmed.
    fn said(&mut self, m: &Message) {
        self.said_as(m, true)
    }

    /// `said`, trimmed or as it is (Qwen4-35B-A3B's template trims no message's text but an assistant's).
    fn said_as(&mut self, m: &Message, trimmed: bool) {
        if !trimmed {
            let mut from = 0;
            for &(at, [nx, ny]) in &m.pictures {
                self.text(&m.content[from..at]);
                self.template("<|vision_start|>");
                self.ids.extend(std::iter::repeat_n(self.tok.special("<|image_pad|>"), nx * ny));
                self.template("<|vision_end|>");
                from = at;
            }
            self.text(&m.content[from..]);
            return;
        }
        let mut from = 0;
        for (k, &(at, [nx, ny])) in m.pictures.iter().enumerate() {
            let before = &m.content[from..at];
            self.text(if k == 0 { before.trim_start_matches(SPACE) } else { before });
            self.template("<|vision_start|>"); // which leaves no text waiting: the picture's tokens follow it
            self.ids.extend(std::iter::repeat_n(self.tok.special("<|image_pad|>"), nx * ny));
            self.template("<|vision_end|>");
            from = at;
        }
        let rest = &m.content[from..];
        self.text(if m.pictures.is_empty() { trim(rest) } else { rest.trim_end_matches(SPACE) });
    }
}

/// The parameters a call's arguments render as: the members of a JSON object. Arguments that are not one render as a
/// call with no parameters. Both templates render so arguments of "" (Flash-Next's `tool_call.arguments != ''`,
/// Qwen4-35B-A3B's none or a string that trims to nothing), and both raise an error for any other arguments that are no
/// object. The server renders those as no parameters too, and refuses nothing: such arguments come from a call the
/// reply's limit cut (the server's own `finish_reason` "length"), or from a client that keeps a call's arguments as the
/// string it was sent, and the server renders the model's own tokens for that turn only while it still holds them. After
/// an engine's start, or once another conversation has taken the context, every later request of that conversation was
/// refused, since a client sends it whole each time.
fn parameters(arguments: &str) -> Vec<(String, Json)> {
    match Json::parse(arguments) {
        Ok(Json::Object(members)) => members,
        _ => vec![],
    }
}

/// A tool as the template declares it (`tool | tojson`): in the shape llama.cpp gives the template, whatever
/// the API's (a missing description is empty, missing parameters are {}).
fn declare(t: &Tool) -> String {
    let parameters = if t.parameters == Json::Null { Json::Object(vec![]) } else { t.parameters.clone() };
    let function = Json::Object(vec![("name".into(), t.name.as_str().into()), ("description".into(), t.description.as_str().into()), ("parameters".into(), parameters)]);
    Json::Object(vec![("type".into(), "function".into()), ("function".into(), function)]).spaced()
}

/// The conversation as `template` renders it, up to where the model starts writing. `effort` is xhigh,
/// medium or low (high for Qwen4-35B-A3B's), or None for no reasoning (`enable_thinking` false). `own` may give, for an assistant's message and the tokens before it, the tokens the model wrote for that
/// turn from its `<|im_start|>` on: they stand in for the template's rendering of the message, and the template's
/// `<|im_end|>\n` follows them (server.rs). An error is what the template's `raise_exception` says.
pub fn render(tok: &Tokenizer, template: Template, messages: &[Message], tools: &[Tool], effort: Option<&str>, own: &mut dyn FnMut(&[u32], &Message) -> Option<Vec<u32>>) -> Result<Vec<u32>, String> {
    tok.render_begins(); // a conversation's texts are most often those of the render before (`encode_text_kept`)
    if template == Template::Qwen4 {
        return render_qwen4(tok, messages, tools, effort, own);
    }
    let mut p = Prompt::new(tok);
    let instructions = match (template, effort) {
        (Template::FlashNext, Some("xhigh")) => XHIGH,
        (Template::FlashNext, Some("low")) => LOW,
        _ => "",
    };
    let first = messages.first().filter(|m| matches!(m.role, Role::System | Role::Developer));
    let system = first.map_or("", |m| trim(&m.content));
    if !tools.is_empty() {
        p.template("<|im_start|>system\n");
        if !instructions.is_empty() {
            p.template(instructions);
            p.template("\n\n");
        }
        p.template(TOOLS);
        for t in tools {
            p.template("\n");
            p.text(&declare(t));
        }
        p.template(FORMAT);
        if !system.is_empty() {
            p.template("\n\n");
            p.text(system);
        }
        p.template("<|im_end|>\n");
    } else if !system.is_empty() || !instructions.is_empty() {
        p.template("<|im_start|>system\n");
        p.template(instructions);
        if !system.is_empty() {
            p.template(if instructions.is_empty() { "" } else { "\n\n" });
            p.text(system);
        }
        p.template("<|im_end|>\n");
    }

    // The template looks for the last user message that is not just a tool's result in tags.
    let query = |m: &Message| m.role == Role::User && !(trim(&m.content).starts_with("<tool_response>") && trim(&m.content).ends_with("</tool_response>"));
    if !messages.iter().any(query) {
        return Err("No user query found in messages.".into());
    }
    for (i, m) in messages.iter().enumerate() {
        let content = trim(&m.content);
        match m.role {
            Role::System | Role::Developer if i == 0 => {}
            Role::System | Role::Developer => return Err("System message must be at the beginning.".into()),
            Role::User => {
                p.template("<|im_start|>user\n");
                p.said(m);
                p.template("<|im_end|>\n");
            }
            Role::Assistant => {
                p.flush(); // a special token comes next either way: the same tokens
                if let Some(tokens) = own(&p.ids, m) {
                    p.ids.extend(tokens);
                    p.template("<|im_end|>\n");
                    continue;
                }
                // The reasoning of every turn is shown (Flash-Next's `preserve_thinking`, true by default in the template and
                // in llama.cpp). llama.cpp gives the template no reasoning that is empty.
                let reasoning = trim(&m.reasoning);
                p.template("<|im_start|>assistant\n<think>\n");
                p.text(reasoning);
                p.template("\n</think>\n\n");
                p.text(content);
                for (k, call) in m.calls.iter().enumerate() {
                    p.template(if k > 0 { "\n<tool_call>\n<function=" } else if trim(content).is_empty() { "<tool_call>\n<function=" } else { "\n\n<tool_call>\n<function=" });
                    p.text(&call.name);
                    p.template(">\n");
                    for (key, value) in &parameters(&call.arguments) {
                        p.template("<parameter=");
                        p.text(key);
                        p.template(">\n");
                        p.text(&match value {
                            Json::String(s) => s.clone(),
                            _ => value.spaced(),
                        });
                        p.template("\n</parameter>\n");
                    }
                    p.template("</function>\n</tool_call>");
                }
                p.template("<|im_end|>\n");
            }
            Role::Tool => {
                // Results that follow each other share one user turn.
                if i > 0 && messages[i - 1].role != Role::Tool {
                    p.template("<|im_start|>user");
                }
                p.template("\n<tool_response>\n");
                p.said(m);
                p.template("\n</tool_response>");
                if messages.get(i + 1).is_none_or(|next| next.role != Role::Tool) {
                    p.template("<|im_end|>\n");
                }
            }
        }
    }
    p.template(if effort.is_some() { "<|im_start|>assistant\n<think>\n" } else { "<|im_start|>assistant\n<think>\n\n</think>\n\n" });
    p.done()
}

/// Qwen4-35B-A3B's template's words for its tools, before their declarations and after them.
const QWEN4_TOOLS: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const QWEN4_FORMAT: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

/// `render` for Qwen4-35B-A3B's template (`Template::Qwen4`), step for step as its Jinja text writes a conversation.
/// `effort` is xhigh, high or low, or None for off (`effort_in`). Where it differs from the template: a run of tools'
/// results is rendered in the order it was sent, where the template sorts a run whose results each name a call of
/// the assistant's turn before by the order of those calls; and a picture is written as `said` writes one.
fn render_qwen4(tok: &Tokenizer, messages: &[Message], tools: &[Tool], effort: Option<&str>, own: &mut dyn FnMut(&[u32], &Message) -> Option<Vec<u32>>) -> Result<Vec<u32>, String> {
    let mut p = Prompt::new(tok);
    p.template("<|im_start|>system\nReasoning effort is set to ");
    p.template(effort.unwrap_or("off"));
    p.template(".");
    if !tools.is_empty() {
        p.template("\n\n");
        p.template(QWEN4_TOOLS);
        for t in tools {
            p.text(&declare(t));
            p.template("\n");
        }
        p.template(QWEN4_FORMAT);
    }
    p.template("<|im_end|>\n");
    for m in messages {
        match m.role {
            Role::System | Role::Developer | Role::User => {
                p.template(if m.role == Role::User { "<|im_start|>user\n" } else { "<|im_start|>system\n" });
                p.said_as(m, false);
                p.template("<|im_end|>\n");
            }
            Role::Assistant => {
                p.flush(); // a special token comes next either way: the same tokens
                if let Some(tokens) = own(&p.ids, m) {
                    p.ids.extend(tokens);
                    p.template("<|im_end|>\n");
                    continue;
                }
                p.template("<|im_start|>assistant\n<think>");
                p.text(trim(&m.reasoning));
                p.template("</think>");
                p.text(trim(&m.content));
                for call in &m.calls {
                    p.template("<tool_call>\n<function=");
                    p.text(&call.name);
                    p.template(">\n");
                    for (key, value) in &parameters(&call.arguments) {
                        p.template("<parameter=");
                        p.text(key);
                        p.template(">\n");
                        p.text(&match value {
                            Json::String(s) => s.clone(),
                            _ => value.spaced(),
                        });
                        p.template("\n</parameter>\n");
                    }
                    p.template("</function>\n</tool_call>");
                }
                p.template("<|im_end|>\n");
            }
            Role::Tool => {
                p.template("<|im_start|>tool\n");
                p.said_as(m, false);
                p.template("\n<|im_end|>\n");
            }
        }
    }
    p.template(if effort.is_some() { "<|im_start|>assistant\n<think>" } else { "<|im_start|>assistant\n<think></think>" });
    p.done()
}
