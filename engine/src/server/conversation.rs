//! A conversation with tools, as the server reads it from a request of either API and the chat format
//! (qwen.rs) renders it; and what the model writes, as the reader of its reply (`qwen::Reader`) gives it out.
//!
//! The messages here are the conversation itself, not any API's shape of it: `request.rs` makes them from an
//! OpenAI chat-completions request, `messages/convert.rs` from a request of Anthropic's Messages API.

use crate::json::Json;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

pub struct Message {
    pub role: Role,
    pub content: String,
    /// An assistant's reasoning, if the client sent it back.
    pub reasoning: String,
    /// An assistant's calls to tools.
    pub calls: Vec<Call>,
    /// The pictures of a user's message or a tool's result that the model is to see (when the server sees
    /// pictures: server.rs): where in `content` each stands, as a byte offset, and its grid of tokens (nx, ny).
    pub pictures: Vec<(usize, [usize; 2])>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub name: String,
    /// JSON text, as the model wrote it or the client sent it.
    pub arguments: String,
}

#[derive(Clone)]
pub struct Tool {
    pub name: String,
    pub description: String,
    /// A JSON schema of the arguments, or null.
    pub parameters: Json,
}

/// Something the model wrote, as it arrives.
#[derive(Debug, PartialEq)]
pub enum Event {
    Reasoning(String),
    /// The answer, and the model's text before a call.
    Content(String),
    /// A call to the function of this name begins; its arguments follow.
    Call(String),
    Arguments(String),
}

/// The text of `pending`, taken out of it, but for a character whose last bytes are still to come (unless
/// `all`): a token's bytes can end inside a character.
pub(crate) fn whole(pending: &mut Vec<u8>, all: bool) -> String {
    let b = &pending;
    // Where an unfinished character starts: a lead byte among the last three that needs more bytes than follow it.
    let cut = (1..=b.len().min(3)).find(|&back| b[b.len() - back] & 0xC0 != 0x80).map_or(b.len(), |back| {
        let lead = b[b.len() - back];
        let need = if lead >= 0xF0 { 4 } else if lead >= 0xE0 { 3 } else if lead >= 0xC0 { 2 } else { 1 };
        if need > back && !all { b.len() - back } else { b.len() }
    });
    let text = String::from_utf8_lossy(&b[..cut]).into_owned();
    pending.drain(..cut);
    text
}

#[cfg(test)]
mod tests {
    use super::whole;

    #[test]
    fn characters_split_between_tokens() {
        let (e, smile) = ("é".as_bytes(), "😀".as_bytes());
        let mut pending = vec![];
        let mut got = vec![];
        for piece in [&e[..1], &e[1..], &smile[..1], &smile[1..3], &smile[3..], &[b'a', 0xC3]] {
            pending.extend(piece);
            got.push(whole(&mut pending, false));
        }
        got.push(whole(&mut pending, true));
        assert_eq!(got, ["", "é", "", "", "😀", "a", "\u{fffd}"]);
    }
}
