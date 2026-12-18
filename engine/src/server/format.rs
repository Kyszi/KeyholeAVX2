//! The chat format of the model a server runs: the template its prompts are rendered by (qwen.rs).

use crate::gguf::Gguf;
use crate::qwen;
use crate::tokenizer::Tokenizer;

/// Why a file of the architecture `arch` is not a model the server runs, in words for the person who gave it: the
/// architecture as the file names it, and what to give instead where that is known. A model's vision part (`clip`) is
/// given after `--vision`. (This said `the architecture Some("clip")`, the program's own spelling of it.)
pub fn not_served(arch: Option<&str>) -> String {
    match arch {
        Some("clip") => "its architecture is \"clip\": it is a model's vision part, which serve takes after --vision, with the model's own file (architecture qwen4exp) as the model".into(),
        Some(arch) => format!("no chat format is known for the architecture \"{arch}\": the engine runs qwen4exp (Qwen4-35B-A3B and Qwen3.8-Flash-Next, and fine-tunes of them)"),
        None => "the file names no architecture (general.architecture): the engine runs qwen4exp (Qwen4-35B-A3B and Qwen3.8-Flash-Next, and fine-tunes of them)".into(),
    }
}

/// The chat format of a model: how a conversation becomes its tokens, and its reply events.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Format {
    /// Qwen3.8-Flash-Next's (qwen.rs).
    Qwen,
    /// Qwen's format and reader, with another template of its file: Qwen4-35B-A3B's (`qwen::qwen4exp`).
    Templated(qwen::Template),
}

impl Format {
    /// The format of the model in `g`, by its architecture, and by its chat template too, since Qwen4-35B-A3B's
    /// is not Flash-Next's. (Qwen3.8-27B, `qwen35`, has the same tokens but another chat template in its file,
    /// which `qwen.rs` was not checked against.)
    pub fn of(g: &Gguf) -> Result<Format, String> {
        match g.strings.get("general.architecture").map(String::as_str) {
            Some("qwen4exp") => Ok(match qwen::qwen4exp(g.strings.get("tokenizer.chat_template").map(String::as_str)) {
                qwen::Template::FlashNext => Format::Qwen,
                template => Format::Templated(template),
            }),
            other => Err(not_served(other)),
        }
    }

    /// The template of the format (qwen.rs renders it and reads its replies).
    pub fn template(self) -> qwen::Template {
        match self {
            Format::Qwen => qwen::Template::FlashNext,
            Format::Templated(template) => template,
        }
    }

    /// The tokens that end the model's turn.
    pub(super) fn stops(self, tok: &Tokenizer) -> Vec<u32> {
        ["<|im_end|>", "<|endoftext|>"].iter().map(|t| tok.special(t)).collect()
    }
}
