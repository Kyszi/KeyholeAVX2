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

/// The special tokens a conversation's rendering and reading take as single tokens (`Format::check`).
const TOKENS: [&str; 7] = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"];

/// The special tokens of a picture's place in a prompt (qwen.rs's template), with the vision part.
const PICTURE_TOKENS: [&str; 3] = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];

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

    /// Whether the vocabulary of the model in `g` has every special token this format writes and reads, each as a control
    /// or user-defined token (a single token, `Tokenizer::special`): the turns' marks, the end of text, the reasoning's and
    /// the calls' tags (qwen.rs `Reader`), and with `pictures` a picture's marks. Said in words where one is not there,
    /// before anything loads: the server asked for them at its first request, and stopped on a panic there.
    pub fn check(self, g: &Gguf, pictures: bool) -> Result<(), String> {
        let special = |name: &str| g.tokens.iter().zip(&g.token_types).any(|(t, &k)| t == name && (k == 3 || k == 4));
        let pictures = if pictures { &PICTURE_TOKENS[..] } else { &[] };
        let missing: Vec<&str> = TOKENS.iter().chain(pictures).copied().filter(|t| !special(t)).collect();
        match missing.is_empty() {
            true => Ok(()),
            false => Err(format!("the model's vocabulary has no special token {}, which its chat format writes or reads: it is not a Qwen4-35B-A3B or Qwen3.8-Flash-Next file, or its tokenizer was changed", missing.join(", "))),
        }
    }

    /// The tokens that end the model's turn.
    pub(super) fn stops(self, tok: &Tokenizer) -> Vec<u32> {
        ["<|im_end|>", "<|endoftext|>"].iter().map(|t| tok.special(t)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vocabulary of the chat format's special tokens (and a picture's, with `pictures`) as control tokens, but `left_out`.
    fn vocabulary(pictures: bool, left_out: &str) -> Gguf {
        let mut tokens: Vec<String> = vec!["a".into(), "<|im_start|>".into()]; // the second a plain token unless asked for
        let special: Vec<&str> = TOKENS.iter().chain(if pictures { &PICTURE_TOKENS[..] } else { &[] }).copied().filter(|t| *t != left_out).collect();
        tokens.extend(special.iter().map(|t| t.to_string()));
        let token_types = tokens.iter().enumerate().map(|(i, _)| if i >= 2 { 3 } else { 1 }).collect();
        Gguf { ints: Default::default(), floats: Default::default(), strings: Default::default(), arrays: Default::default(), tokens, merges: vec![], token_types, tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() }
    }

    /// A vocabulary without `<|im_start|>` as a control token (here a plain one) is said before the load: the server
    /// stopped on a panic at its first request (`Tokenizer::special`).
    #[test]
    fn a_vocabulary_without_the_format_s_tokens_is_said() {
        let format = Format::Qwen;
        assert_eq!(format.check(&vocabulary(false, ""), false), Ok(()));
        let said = format.check(&vocabulary(false, "<|im_start|>"), false).unwrap_err();
        assert!(said.starts_with("the model's vocabulary has no special token <|im_start|>, which its chat format writes or reads"), "{said}");
        let said = format.check(&vocabulary(false, "</tool_call>"), false).unwrap_err();
        assert!(said.contains("no special token </tool_call>,"), "{said}");
        // A picture's marks are asked for with the vision part alone.
        assert!(format.check(&vocabulary(false, ""), true).unwrap_err().contains("<|vision_start|>, <|image_pad|>, <|vision_end|>"));
        assert_eq!(format.check(&vocabulary(true, ""), true), Ok(()));
    }
}
