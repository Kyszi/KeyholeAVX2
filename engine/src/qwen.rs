//! The format Qwen3.8-Flash-Next reads and writes: turns in ChatML (`<|im_start|>ROLE\n...<|im_end|>`), the
//! reasoning between `<think>` and `</think>`, tools declared as JSON in the system turn, calls written in
//! tags, results in a user turn between `<tool_response>` tags. A conversation is rendered into tokens as the
//! model file's chat template (`tokenizer.chat_template`) renders it, and the reply is read token by token
//! into reasoning, text and calls, as llama.cpp's server reads it (its `qwen3-coder` parser).
//!
//! Qwen4-35B-A3B's file has another template of the same format (`Template::Qwen4`, docs/qwen4-35b.md section 5),
//! told from Flash-Next's by its text (`qwen4exp`); its replies are read by the same reader.
//!
//! The messages are the server's (`server::conversation`): the conversation itself, not any API's shape of
//! it. A user's message and a tool's result may hold pictures (`Message::pictures`): each is written where it
//! stands as the template and the model's processor write it, `<|vision_start|>`, an `<|image_pad|>` a token,
//! `<|vision_end|>`, and the model reads the vision encoder's rows at those places (server.rs, qwen4.rs `see`).
//!
//! The rendering is checked against llama.cpp's server given each model's template (`engine servecheck`,
//! `lab/qwenfixture.py prompts`). Where it differs on purpose:
//! - Text in a message is always text: llama.cpp reads `<|im_end|>` or `<tool_call>`
//!   written in a message (or in a file a tool read) as the token itself.
//! - A developer message first is the system message (the templates refuse the role).
//! - Flash-Next's template's own reasoning efforts are xhigh, medium and low (`effort` maps the APIs' words onto
//!   them); Qwen4-35B-A3B's are xhigh, high and low (`effort_in`).

mod markup;
mod reader;
mod template;
#[cfg(test)]
mod tests;

pub use markup::{Markup, Shape};
pub use reader::{Reader, CUT};
pub use template::{effort, effort_in, qwen4exp, render, Template, CLOSE, TOO_LONG};
