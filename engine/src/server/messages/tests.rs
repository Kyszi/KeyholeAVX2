use super::*;
use super::convert::{conversation, effort, qwen_effort};
use super::super::{format::Format, generate::Answer, Rendered};
use crate::qwen;
use crate::server::conversation::{Call, Event, Message, Role, Tool};
use crate::tokenizer::Tokenizer;

/// A Messages request's prompt and tools with nothing shed, as every test before shedding took them.
fn prompt(tok: &Tokenizer, format: Format, body: &Json, own: Own) -> Result<(Vec<u32>, Vec<Tool>), String> {
    super::prompt(tok, format, body, own, 0).map(|(prompt, tools, _)| (prompt, tools))
}

/// A request as Claude Code 2.1.332 sent it after the call of a reply that began with a thinking block
/// (results/cache/client/think/002.json, with its system and the Read tool's schema shortened).
const AFTER_CALL: &str = r#"{"model": "keyhole", "max_tokens": 32000, "stream": true,
    "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.332.cbc; cc_entrypoint=sdk-cli;"},
               {"type": "text", "text": "You are a Claude agent.", "cache_control": {"type": "ephemeral"}},
               {"type": "text", "text": "CWD: C:\\scratch\nDate: 2026-11-25", "cache_control": {"type": "ephemeral"}}],
    "messages": [{"role": "user", "content": "What is the colour of the day? It is written in note.txt."},
                 {"role": "assistant", "content": [{"type": "thinking", "thinking": "I should read note.txt.", "signature": "keyhole"},
                                                   {"type": "tool_use", "id": "toolu_1_0", "name": "Read", "input": {"file_path": "C:/scratch/note.txt"}}]},
                 {"role": "user", "content": [{"tool_use_id": "toolu_1_0", "type": "tool_result", "content": "1\tThe colour of the day is teal.\n2\t", "cache_control": {"type": "ephemeral"}}]}],
    "tools": [{"name": "Read", "description": "read files", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}],
    "metadata": {"user_id": "x"}, "thinking": {"type": "adaptive", "display": "omitted"},
    "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}, "output_config": {"effort": "xhigh"}}"#;

/// Where the system text and the tools end (`system_end`), the place a checkpoint stays: where the first
/// message's turn begins, at the same token for every conversation that starts so, elsewhere with other
/// tools, and nowhere without a system turn.
#[test]
fn where_the_start_ends() {
    let (tok, vocab) = bytes_and_tags();
    let (start, end) = (tok.special("<|im_start|>"), tok.special("<|im_end|>"));
    let tools = r#""tools": [{"name": "Read", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]"#;
    let ends = |rest: &str| {
        let (p, _) = prompt(&tok, Format::Qwen, &Json::parse(&format!("{{{rest}}}")).unwrap(), &mut |_: &[u32], _: &Message| None).unwrap();
        (super::super::request::system_end(&p, &vocab, start), p)
    };
    let ask = |said: &str| format!(r#""messages": [{{"role": "user", "content": "{said}"}}]"#);
    let (at, first) = ends(&format!(r#""system": "Be brief.", {tools}, {}"#, ask("Read a.")));
    assert!(at > 0 && first[at] == start && first[at - 2] == end && crate::gguf::bytes(&vocab, &first[at + 1..at + 6]) == b"user\n");
    let (again, second) = ends(&format!(r#""system": "Be brief.", {tools}, {}"#, ask("Something else.")));
    assert_eq!((again, &second[..at]), (at, &first[..at]), "another conversation, the same start");
    let (other, _) = ends(&format!(r#""system": "Be brief.", {}"#, ask("Read a.")));
    assert!(other > 0 && other < at, "no tools: a start of its own");
    // No system text, no tools and no effort's sentence: the first turn is the person's.
    assert_eq!(ends(&format!(r#"{}, "output_config": {{"effort": "medium"}}"#, ask("Read a."))).0, 0);
}

/// A refused request's message goes to the client and may quote the request (here a message's role); the log's words
/// for it are a kind and counts alone.
#[test]
fn the_log_holds_no_text_of_a_refused_request() {
    let (tok, _) = bytes_and_tags();
    let body = Json::parse(r#"{"messages": [{"role": "user", "content": "Go."}, {"role": "private role text", "content": "ok"}]}"#).unwrap();
    let Err(message) = prompt(&tok, Format::Qwen, &body, &mut |_: &[u32], _: &Message| None) else { panic!("the request is rendered") };
    assert!(message.contains("private role text"), "{message}");
    assert_eq!(Refused::Conversation { messages: 3 }.line(), "its conversation of 3 messages is not one the server renders");
    assert_eq!(Refused::Body { bytes: 12 }.line(), "its body of 12 bytes is not a request");
    assert_eq!(Refused::Context { prompt: 9000, asked: Some(4000), ctx: 8192 }.line(), "its prompt of 9000 tokens and the 4000 it asks for do not fit a context of 8192");
    assert_eq!(Refused::Context { prompt: 9000, asked: None, ctx: 8192 }.line(), "its prompt of 9000 tokens does not fit a context of 8192");
    assert_eq!(Refused::Pictures { pictures: 2 }.line(), "its 2 pictures could not be seen");
}

/// A call whose arguments are no JSON object: a call the reply's limit cut (the server's own finish_reason "length"),
/// sent back as it was written, or arguments a client keeps as the string "". Where the server no longer holds that
/// turn (after the engine's start, or once another conversation took the context), the template renders it, as a call
/// with no parameters: both models' templates render arguments of "" so. Every later request of such a conversation
/// was refused with 400, since a client sends it whole each time.
#[test]
fn a_call_whose_arguments_are_no_object_is_rendered() {
    let (tok, vocab) = bytes_and_tags();
    for format in [Format::Qwen, Format::Templated(qwen::Template::Qwen4)] {
        let rendered = |arguments: &str| {
            let body = Json::parse(&format!(r#"{{"messages": [{{"role": "user", "content": "Ping it."}}, {{"role": "assistant", "content": null, "tool_calls": [{{"id": "c1", "type": "function", "function": {{"name": "ping", "arguments": {}}}}}]}},
                {{"role": "tool", "tool_call_id": "c1", "content": "pong"}}], "tools": [{{"type": "function", "function": {{"name": "ping", "description": "ping", "parameters": {{"type": "object", "properties": {{}}}}}}}}], "max_tokens": 8}}"#, Json::from(arguments))).unwrap();
            super::super::prompt(&tok, format, &body, &mut |_: &[u32], _: &Message| None, 0).map(|r| crate::gguf::text(&vocab, &r.0))
        };
        let none = rendered("{}").unwrap();
        assert!(none.contains("<function=ping>\n</function>\n</tool_call>"), "{format:?}: {none}");
        for arguments in ["", "  ", r#"{"path": "a.md", "content": "half a fi"#, "[1, 2]", "7", "null", r#""text""#] {
            assert_eq!(rendered(arguments).as_deref(), Ok(none.as_str()), "{format:?}, arguments {arguments:?}");
        }
    }
}

/// A conversation of more text than a prompt of the context could hold (its tokens times the vocabulary's longest) is
/// refused before that text is tokenized, in the words on which Claude Code shortens a conversation; one within the
/// bound is rendered to the tokens it was. Tokenizing takes RAM as the text it is given: counting 10 MB of digits took
/// 0.5 GB, and a body may hold 512 MB.
#[test]
fn text_past_what_the_context_holds_is_not_tokenized() {
    let (mut tok, _) = bytes_and_tags();
    let body = |n: usize| Json::parse(&format!(r#"{{"messages": [{{"role": "user", "content": "{}"}}]}}"#, "7".repeat(n))).unwrap();
    let render = |tok: &Tokenizer, n: usize| prompt(tok, Format::Qwen, &body(n), &mut |_: &[u32], _: &Message| None).map(|(p, _)| p);
    let whole = render(&tok, 5000).unwrap();
    tok.bound(1000);
    let (most, longest) = tok.most_text();
    assert_eq!((most, longest), (16_000, 16), "the longest token here is <|vision_start|>");
    assert_eq!(render(&tok, 5000), Ok(whole), "within the bound: the same tokens");
    let refused = render(&tok, most).unwrap_err();
    assert!(refused.starts_with("prompt is too long: its text of ") && refused.ends_with(" bytes is more than a context of 1000 tokens holds, at 16 bytes a token at most"), "{refused}");
    assert_eq!(super::super::request::unrendered(&refused, 1, 1000).line(), "its text is more than a context of 1000 tokens holds, and was not tokenized");
    assert_eq!(super::super::request::unrendered("System message must be at the beginning.", 2, 1000), Refused::Conversation { messages: 2 });
}

#[test]
fn request_into_conversation() {
    let body = Json::parse(AFTER_CALL).unwrap();
    let (messages, tools) = conversation(&body).unwrap();
    let seen: Vec<(Role, &str, &str, Vec<Call>)> = messages.iter().map(|m| (m.role, m.content.as_str(), m.reasoning.as_str(), m.calls.clone())).collect();
    let read = Call { name: "Read".into(), arguments: r#"{"file_path":"C:/scratch/note.txt"}"#.into() };
    assert_eq!(seen, [
        (Role::System, "You are a Claude agent.\nCWD: C:\\scratch\nDate: 2026-11-25", "", vec![]),
        (Role::User, "What is the colour of the day? It is written in note.txt.", "", vec![]),
        (Role::Assistant, "", "I should read note.txt.", vec![read]),
        (Role::Tool, "1\tThe colour of the day is teal.\n2\t", "", vec![]),
    ]);
    assert_eq!((tools.len(), tools[0].name.as_str(), tools[0].description.as_str()), (1, "Read", "read files"));
    assert_eq!(tools[0].parameters.get("required").map(Json::to_string), Some(r#"["file_path"]"#.into()));
    assert_eq!(effort(&body), Ok(Some("xhigh")));
}

#[test]
fn a_picture_does_not_end_the_session() {
    // Claude Code's Read of a picture file: a tool result whose content is an image part. A real
    // session ended on it (400 at every request after); now the prompt says a picture was there.
    let (tok, vocab) = bytes_and_tags();
    let body = Json::parse(r#"{"tools": [{"name": "Read", "input_schema": {}}],
        "messages": [{"role": "user", "content": "Look at shot.png."},
                     {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Read", "input": {"file_path": "shot.png"}}]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}]},
                                                  {"type": "text", "text": "And now?"}]}]}"#).unwrap();
    let (ids, _) = prompt(&tok, Format::Qwen, &body, &mut |_: &[u32], _: &Message| None).unwrap();
    let text = String::from_utf8_lossy(&crate::gguf::bytes(&vocab, &ids)).into_owned();
    assert!(text.contains("[a picture was here; this engine cannot see pictures yet]") && text.contains("And now?"), "{text}");
    // A picture the user pasted is said the same way.
    let pasted = Json::parse(r#"{"messages": [{"role": "user", "content": [{"type": "image", "source": {}}, {"type": "text", "text": "What is this?"}]}]}"#).unwrap();
    let (ids, _) = prompt(&tok, Format::Qwen, &pasted, &mut |_: &[u32], _: &Message| None).unwrap();
    assert!(String::from_utf8_lossy(&crate::gguf::bytes(&vocab, &ids)).contains("cannot see pictures yet"));
    // Nor does what is neither text nor a picture: a document pasted, or one a tool's result holds (Read of a PDF).
    let other = Json::parse(r#"{"tools": [{"name": "Read", "input_schema": {}}],
        "messages": [{"role": "user", "content": [{"type": "document", "source": {}}, {"type": "text", "text": "Sum it up."}]},
                     {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}, {"type": "tool_use", "id": "t", "name": "Read", "input": {"file_path": "a.pdf"}}]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [{"type": "document", "source": {}}]}]}]}"#).unwrap();
    let (ids, _) = prompt(&tok, Format::Qwen, &other, &mut |_: &[u32], _: &Message| None).unwrap();
    let text = String::from_utf8_lossy(&crate::gguf::bytes(&vocab, &ids)).into_owned();
    assert_eq!(text.matches("an attachment was here that this engine cannot read").count(), 2, "{text}");
    assert!(text.contains("Sum it up.") && !text.contains("redacted"), "{text}");
    // Nor does a message of role system among the messages end a session: an empty one is left out.
    let noted = Json::parse(r#"{"messages": [{"role": "user", "content": "Hello."}, {"role": "system", "content": []}, {"role": "assistant", "content": "Hi."}, {"role": "user", "content": "Still there?"}]}"#).unwrap();
    let (ids, _) = prompt(&tok, Format::Qwen, &noted, &mut |_: &[u32], _: &Message| None).unwrap();
    assert!(String::from_utf8_lossy(&crate::gguf::bytes(&vocab, &ids)).contains("Still there?"));
}

#[test]
fn a_picture_the_server_sees_is_its_tokens() {
    use super::super::pictures::{base64, look, places, until, Eyes};
    let (tok, vocab) = bytes_and_tags();
    let render = |body: &Json| crate::gguf::text(&vocab, &prompt(&tok, Format::Qwen, body, &mut |_: &[u32], _: &Message| None).unwrap().0);
    // One pixel as a PNG: Windows decodes it, and the size rule makes the smallest picture of it, 3 x 3 tokens.
    const DOT: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
    // A picture the user pasted and one a tool returned, as Claude Code sends a Read of a picture file
    // (the grid in it is a client's own, which the server's takes the place of).
    let request = |data: &str| Json::parse(&format!(r#"{{"tools": [{{"name": "Read", "input_schema": {{}}}}],
        "messages": [{{"role": "user", "content": [{{"type": "image", "source": {{"type": "base64", "media_type": "image/png", "data": "{data}"}}}}, {{"type": "text", "text": "What is this?"}}]}},
                     {{"role": "assistant", "content": [{{"type": "tool_use", "id": "t", "name": "Read", "input": {{"file_path": "shot.png"}}}}]}},
                     {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "t", "content": [{{"type": "image", "keyhole_grid": [40, 40], "source": {{"type": "base64", "media_type": "image/png", "data": "{data}"}}}}]}},
                                                  {{"type": "text", "text": "And now?"}}]}}]}}"#)).unwrap();
    let eyes = Eyes::new(Default::default(), 1024);
    let mut body = request(DOT);
    let looks = look(Some(&eyes), &mut body, &|| false).unwrap();
    // Held at the encoder's size, and decoded once: the second copy of the same picture takes the first's grid, and
    // carries no pixels for the encoder (each copy was decoded, resized and encoded before).
    assert_eq!(looks.iter().map(|l| (l.grid, l.pixels.as_ref().map(|p| (p.0, p.1)))).collect::<Vec<_>>(), [([3, 3], Some((96, 96))), ([3, 3], None)]);
    assert_eq!(looks[0].hash, looks[1].hash);
    // A client gone before the first decode: no picture is decoded, and the request is not looked at further.
    assert_eq!(look(Some(&eyes), &mut request(DOT), &|| true).err(), Some(super::super::pictures::Unlooked::Gone));
    let (text, picture) = (render(&body), format!("<|vision_start|>{}<|vision_end|>", "<|image_pad|>".repeat(9)));
    assert!(text.contains(&format!("<|im_start|>user\n{picture}What is this?<|im_end|>")), "{text}");
    assert!(text.contains(&format!("\n<tool_response>\n{picture}\n</tool_response><|im_end|>\n<|im_start|>user\nAnd now?<|im_end|>")), "{text}");
    // Where they stand in the prompt: each run of the picture's token, between its two marks.
    let ids = prompt(&tok, Format::Qwen, &body, &mut |_: &[u32], _: &Message| None).unwrap().0;
    let at = places(&ids, tok.special("<|image_pad|>"), &looks).unwrap();
    assert!(at.len() == 2 && at.iter().all(|&a| ids[a - 1] == tok.special("<|vision_start|>") && ids[a + 9] == tok.special("<|vision_end|>")));
    assert!(places(&ids, tok.special("<|image_pad|>"), &looks[..1]).is_err(), "a prompt with a picture more than the request's is not run");
    // A picture the server has rows of is not decoded again.
    let kept = Eyes { seen: vec![(looks[0].hash, crate::qwen4::Picture { at: 0, nx: 3, ny: 3, rows: Default::default() })], ..eyes };
    assert!(look(Some(&kept), &mut request(DOT), &|| false).unwrap().iter().all(|l| l.grid == [3, 3] && l.pixels.is_none()));
    // One that cannot be read is said in a line, and without the vision part every picture is, as before.
    let mut bad = request("AAAA");
    assert!(look(Some(&kept), &mut bad, &|| false).unwrap().is_empty());
    assert_eq!(render(&bad).matches("[a picture was here; it could not be read]").count(), 2);
    let mut blind = request(DOT);
    assert!(look(None, &mut blind, &|| false).unwrap().is_empty());
    assert!(render(&blind).matches("[a picture was here; this engine cannot see pictures yet]").count() == 2 && !render(&blind).contains("<|image_pad|>"));
    // Through chat completions: a data URL.
    let mut chat = Json::parse(&format!(r#"{{"messages": [{{"role": "user", "content": [{{"type": "text", "text": "Look: "}}, {{"type": "image_url", "image_url": {{"url": "data:image/png;base64,{DOT}"}}}}, {{"type": "text", "text": " What is this?"}}]}}]}}"#)).unwrap();
    assert_eq!(look(Some(&kept), &mut chat, &|| false).unwrap().len(), 1);
    let ids = super::super::prompt(&tok, Format::Qwen, &chat, &mut |_: &[u32], _: &Message| None, 0).unwrap().0;
    assert!(crate::gguf::text(&vocab, &ids).contains(&format!("<|im_start|>user\nLook: {picture} What is this?<|im_end|>")));

    // What the context keeps of a prompt: every picture of a grid is the same tokens, so one that changed is where the prompt leaves it.
    assert_eq!(until(500, &[(40, 7), (300, 8)], &[(40, 7), (300, 8)]), 500);
    assert_eq!(until(500, &[(40, 7), (300, 9)], &[(40, 7), (300, 8)]), 300);
    assert_eq!(until(500, &[(40, 7), (600, 9)], &[(40, 7)]), 500);
    assert_eq!(until(500, &[(40, 7)], &[]), 40);
    assert_eq!(base64("aGVs\nbG8=").as_deref(), Some(&b"hello"[..]));
    assert_eq!((base64("_-8").as_deref(), base64("/+8").as_deref(), base64("a b")), (Some(&[255, 239][..]), Some(&[255, 239][..]), None));
}

#[test]
fn blocks_errors_and_choices() {
    let body = Json::parse(r#"{"system": "Be brief.", "tool_choice": {"type": "none"}, "tools": [{"name": "Read", "input_schema": {}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                     {"role": "assistant", "content": [{"type": "text", "text": "Reading."}, {"type": "tool_use", "id": "t", "name": "Read", "input": {}}]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "is_error": true, "content": [{"type": "text", "text": "no such file"}]},
                                                  {"type": "text", "text": "Try again."}]}],
        "output_config": {"effort": "low"}}"#).unwrap();
    let (messages, tools) = conversation(&body).unwrap();
    let seen: Vec<(Role, &str)> = messages.iter().map(|m| (m.role, m.content.as_str())).collect();
    assert_eq!(seen, [(Role::System, "Be brief."), (Role::User, "a\nb"), (Role::Assistant, "Reading."), (Role::Tool, "Error: no such file"), (Role::User, "Try again.")]);
    assert!(tools.is_empty(), "tool_choice none declares no tools");
    assert_eq!(effort(&body), Ok(Some("low")));
    let refused = |text: &str| conversation(&Json::parse(text).unwrap()).err().expect("refused");
    assert!(refused(r#"{"messages": [{"role": "tool", "content": "x"}]}"#).contains("role"));
    assert!(effort(&Json::parse(r#"{"output_config": {"effort": "huge"}}"#).unwrap()).is_err());
    assert_eq!(refusal("no"), r#"{"type":"error","error":{"type":"invalid_request_error","message":"no"}}"#);
}

#[test]
fn efforts_for_each_model() {
    let flash = |text: &str| qwen_effort(&Json::parse(text).unwrap(), qwen::Template::FlashNext).unwrap();
    assert_eq!(flash(AFTER_CALL), Some("xhigh")); // Claude Code's xhigh, with thinking adaptive
    assert_eq!(flash("{}"), Some("xhigh"));
    assert_eq!(flash(r#"{"output_config": {"effort": "low"}}"#), Some("low"));
    assert_eq!(flash(r#"{"output_config": {"effort": "medium"}}"#), Some("medium"));
    assert_eq!(flash(r#"{"output_config": {"effort": "high"}}"#), Some("xhigh"));
    assert_eq!(flash(r#"{"output_config": {"effort": "max"}}"#), Some("xhigh"));
    assert_eq!(flash(r#"{"output_config": {"effort": "low"}, "thinking": {"type": "disabled"}}"#), None);
    assert!(qwen_effort(&Json::parse(r#"{"output_config": {"effort": "none"}}"#).unwrap(), qwen::Template::FlashNext).is_err(), "not a word of this API");
}

/// Qwen4-35B-A3B's file chooses its own template by its text (`qwen::Template::Qwen4`), with its own efforts. The
/// texts here are what transformers' renderer makes of the file's template for the same conversations (Python's
/// `_compile_jinja_template(...).render(add_generation_prompt=True, ...)`, docs/qwen4-35b.md, "The chat format").
#[test]
fn qwen4_renders_its_own_template() {
    const QWEN4: Format = Format::Templated(qwen::Template::Qwen4);
    let (tok, vocab) = bytes_and_tags();
    let mut header = crate::gguf::Gguf { ints: Default::default(), floats: Default::default(), strings: Default::default(), arrays: Default::default(), tokens: vec![], merges: vec![], token_types: vec![], tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() };
    header.strings.insert("general.architecture".into(), "qwen4exp".into());
    assert_eq!(Format::of(&header).unwrap(), Format::Qwen, "a qwen4exp file of another template is Flash-Next's, as before");
    let render = |text: &str| crate::gguf::text(&vocab, &super::super::prompt(&tok, QWEN4, &Json::parse(text).unwrap(), &mut |_: &[u32], _: &Message| None, 0).unwrap().0);
    let hi = r#"{"role": "user", "content": "Hi."}"#;
    let simple = |effort: &str| format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n<think>");
    assert_eq!(render(&format!(r#"{{"messages": [{hi}]}}"#)), simple("high"));
    for (word, effort) in [("medium", "high"), ("high", "high"), ("xhigh", "xhigh"), ("max", "xhigh"), ("low", "low"), ("minimal", "low")] {
        assert_eq!(render(&format!(r#"{{"messages": [{hi}], "reasoning_effort": "{word}"}}"#)), simple(effort), "{word}");
    }
    assert_eq!(render(&format!(r#"{{"messages": [{hi}], "reasoning_effort": "none"}}"#)), simple("off") + "</think>");
    // System and developer messages are turns where they stand, untrimmed; an assistant's text is trimmed.
    let system = format!(r#"{{"messages": [{{"role": "system", "content": " Be brief. "}}, {hi}, {{"role": "assistant", "content": " Hello. "}}, {{"role": "developer", "content": "Later."}}, {hi}], "reasoning_effort": "high"}}"#);
    assert_eq!(render(&system), "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\n Be brief. <|im_end|>\n<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n<think></think>Hello.<|im_end|>\n<|im_start|>system\nLater.<|im_end|>\n<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n<think>");
    // Tools, a call with its reasoning, and two results, each a tool turn.
    let tools = r#""tools": [{"type": "function", "function": {"name": "ping"}}]"#;
    let call = r#"{"role": "assistant", "content": null, "reasoning_content": " Ping it. ", "tool_calls": [{"id": "p", "type": "function", "function": {"name": "ping", "arguments": "{\"a\": true, \"b\": null, \"c\": 1e-7, \"d\": -0, \"e\": [false], \"s\": \"1.0\"}"}}]}"#;
    let results = r#"{"role": "tool", "tool_call_id": "p", "content": " pong "}, {"role": "tool", "tool_call_id": "p", "content": "again"}"#;
    let want = "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"ping\", \"description\": \"\", \"parameters\": {}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n<think>Ping it.</think><tool_call>\n<function=ping>\n<parameter=a>\ntrue\n</parameter>\n<parameter=b>\nnull\n</parameter>\n<parameter=c>\n1e-07\n</parameter>\n<parameter=d>\n0\n</parameter>\n<parameter=e>\n[false]\n</parameter>\n<parameter=s>\n1.0\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n pong \n<|im_end|>\n<|im_start|>tool\nagain\n<|im_end|>\n<|im_start|>assistant\n<think>";
    assert_eq!(render(&format!(r#"{{"messages": [{hi}, {call}, {results}], {tools}}}"#)), want);
    assert_eq!(QWEN4.template(), qwen::Template::Qwen4);
}

#[test]
fn what_does_not_fit_is_refused_in_the_apis_words() {
    assert_eq!(fits(3000, 1024, 4096), Ok(()));
    assert_eq!(fits(3072, 1024, 4096), Ok(())); // to the last token
    assert_eq!(fits(3073, 1024, 4096).unwrap_err(), "input length and `max_tokens` exceed context limit: 3073 + 1024 > 4096, decrease input length or `max_tokens` and try again");
    assert_eq!(fits(5068, 10, 4096).unwrap_err(), "prompt is too long: 5068 tokens > 4095 maximum");
    assert_eq!(fits(4000, usize::MAX, 4096), Ok(())); // no max_tokens given: the reply ends with the context
}

/// A request read as the server reads it (`request`), over a vocabulary of 1,000 tokens, the model file's
/// sampling temperature 1, top_p 0.95 and top_k 20; `fields` are added to a request of one message.
fn read_with(tok: &Tokenizer, fields: &str) -> Result<super::super::request::Request, String> {
    let body = Json::parse(&format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}]{fields}}}"#)).unwrap();
    super::super::request::request(tok, Format::Qwen, (1.0, 0.95, Some(20)), false, 1000, &body, super::convert::prompt, &mut |_: &[u32], _: &Message| None, (None, Default::default()))
}

/// KEYHOLE_SAMPLING=model: a request is drawn at the model's temperature, top_p and top_k whatever it asks, and what it
/// asked for is kept for the log where it differs; a value out of its range is refused all the same. Without it, a
/// temperature of 0 is the most likely token, as asked.
#[test]
fn the_models_sampling_whatever_a_request_asks() {
    let (tok, _) = bytes_and_tags();
    let read = |model: bool, fields: &str| {
        let body = Json::parse(&format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}]{fields}}}"#)).unwrap();
        super::super::request::request(&tok, Format::Qwen, (1.0, 0.95, Some(20)), model, 1000, &body, super::convert::prompt, &mut |_: &[u32], _: &Message| None, (None, Default::default()))
    };
    let greedy = read(false, r#", "temperature": 0, "top_p": 1"#).unwrap();
    assert!(greedy.sampler.greedy() && greedy.asked.is_none());
    let model = read(true, r#", "temperature": 0, "top_p": 1"#).unwrap();
    let d = model.sampler.draws().expect("it draws");
    assert!(!model.sampler.greedy() && d.temperature() == 1.0 && d.top_k() == 20);
    assert_eq!(model.asked, Some((0.0, 1.0, Some(20))));
    let near = read(true, r#", "temperature": 0.1"#).unwrap();
    assert_eq!((near.sampler.draws().unwrap().temperature(), near.asked), (1.0, Some((0.1, 0.95, Some(20)))));
    assert_eq!(read(true, "").unwrap().asked, None); // nothing asked: nothing to say
    assert!(read(true, r#", "temperature": 3"#).is_err());
}

/// A top_k past the vocabulary is the whole vocabulary: one of 1e12 asked the sampler for 4 TB, which ended the engine.
#[test]
fn a_top_k_is_at_most_the_vocabulary() {
    let (tok, _) = bytes_and_tags();
    let top_k = |fields: &str| read_with(&tok, fields).unwrap().sampler.draws().expect("it draws").top_k();
    assert_eq!([r#", "top_k": 1e12"#, r#", "top_k": 1e999"#, r#", "top_k": 1000"#, r#", "top_k": 1001"#].map(top_k), [1000; 4]);
    assert_eq!([r#", "top_k": 40"#, r#", "top_k": 40.7"#, r#", "top_k": 0"#, r#", "top_k": -3"#, ""].map(top_k), [40, 40, 0, 0, 20]); // 0: no top_k
}

/// Each number of a request in its range, or a refusal that names the field and the range: a temperature of 1e999 drew
/// every token as likely as the next, and a max_tokens near 2^64 wrapped the sum that `fits` checks.
#[test]
fn a_requests_numbers_are_in_their_ranges() {
    let (tok, _) = bytes_and_tags();
    let refusal = |fields: &str| read_with(&tok, fields).err();
    for (fields, refused) in [
        (r#", "temperature": 1e999"#, "temperature must be at least 0 and at most 2, not inf"),
        (r#", "temperature": 2.5"#, "temperature must be at least 0 and at most 2, not 2.5"),
        (r#", "temperature": -1"#, "temperature must be at least 0 and at most 2, not -1"),
        (r#", "temperature": "hot""#, "temperature must be a number"),
        (r#", "top_p": 0"#, "top_p must be above 0 and at most 1, not 0"),
        (r#", "top_p": 1.5"#, "top_p must be above 0 and at most 1, not 1.5"),
        (r#", "max_tokens": 0"#, "max_tokens must be at least 1, not 0"),
        (r#", "max_completion_tokens": 0.5, "max_tokens": 9"#, "max_completion_tokens must be at least 1, not 0.5"),
        (r#", "max_completion_tokens": 9, "max_tokens": "x""#, "max_tokens must be a number"),
    ] {
        assert_eq!(refusal(fields).as_deref(), Some(refused), "{fields}");
    }
    for fields in [r#", "temperature": 0"#, r#", "temperature": 2"#, r#", "top_p": 1"#, r#", "max_tokens": 1"#, r#", "max_completion_tokens": 9, "max_tokens": 0"#, r#", "seed": -5"#] {
        assert_eq!(refusal(fields), None, "{fields}");
    }
    // A limit too large for a count of tokens is still a limit, and the Messages API refuses it as any limit past the context.
    let limit = |fields: &str| read_with(&tok, fields).unwrap().limit;
    assert_eq!([limit(""), limit(r#", "max_tokens": 1e30"#), limit(r#", "max_tokens": 9"#)], [usize::MAX, usize::MAX - 1, 9]);
    assert!(fits(100, usize::MAX - 1, 4096).is_err() && fits(100, usize::MAX - 16, 4096).is_err() && fits(100, 3996, 4096).is_ok());
}

#[test]
fn reply_as_a_stream() {
    let mut b = Blocks::default();
    let pieces = [Event::Reasoning("Let me".into()), Event::Reasoning(" read.".into()), Event::Content("Reading.".into()), Event::Call("Read".into()), Event::Arguments("{\"file_path\"".into()), Event::Arguments(":\"a\"}".into())];
    let mut events: Vec<Json> = pieces.iter().flat_map(|p| b.push(p, "toolu_1_0")).collect();
    events.extend(b.close());
    let seen: Vec<String> = events.iter().map(Json::to_string).collect();
    let want = [
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me"}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":" read."}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"keyhole"}}"#,
        r#"{"type":"content_block_stop","index":0}"#,
        r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
        r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Reading."}}"#,
        r#"{"type":"content_block_stop","index":1}"#,
        r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1_0","name":"Read","input":{}}}"#,
        r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"file_path\""}}"#,
        r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":":\"a\"}"}}"#,
        r#"{"type":"content_block_stop","index":2}"#,
    ];
    assert_eq!(seen, want);
    assert!(b.close().is_empty(), "nothing is left open");
}

#[test]
fn reply_whole() {
    let calls = vec![Call { name: "Read".into(), arguments: r#"{"file_path":"a"}"#.into() }, Call { name: "Read".into(), arguments: "{bad".into() }];
    let answer = Answer { reasoning: "Read it.".into(), content: String::new(), calls };
    let want = r#"[{"type":"thinking","thinking":"Read it.","signature":"keyhole"},{"type":"tool_use","id":"toolu_00c0ffee_3_0","name":"Read","input":{"file_path":"a"}},{"type":"tool_use","id":"toolu_00c0ffee_3_1","name":"Read","input":"{bad"}]"#;
    assert_eq!(content(&answer, 0xc0ffee, 3).to_string(), want);
}

/// A tokenizer without a model: a token for every byte, and Qwen's special tokens.
fn bytes_and_tags() -> (Tokenizer, Vec<String>) {
    bytes_and(&["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"], "qwen35")
}

/// A tokenizer without a model: a token for every byte and the `special` ones, text cut as `pre` cuts it.
fn bytes_and(special: &[&str], pre: &str) -> (Tokenizer, Vec<String>) {
    let mut tokens: Vec<String> = (0..=0x143).map(|c| char::from_u32(c).unwrap().to_string()).collect(); // every character a byte is stored as
    tokens.extend(special.iter().map(|s| s.to_string()));
    let token_types = tokens.iter().map(|t| if special.contains(&t.as_str()) { 3 } else { 1 }).collect();
    let strings = [("tokenizer.ggml.pre".to_string(), pre.to_string())].into();
    let g = crate::gguf::Gguf { ints: Default::default(), floats: Default::default(), strings, arrays: Default::default(), tokens: tokens.clone(), merges: vec!["a b".into()], token_types, tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() };
    (Tokenizer::new(&g), tokens)
}

/// `ids` written, through `reader` into what the reply says (`said`), as `Server::generate` reads them; `end` ends the turn.
fn read(reader: &mut qwen::Reader, vocab: &[String], ids: &[u32], end: u32, said: &mut Answer) {
    for &id in ids {
        for e in reader.push(id, &crate::gguf::bytes(vocab, &[id]), id == end) {
            match e {
                Event::Reasoning(t) => said.reasoning += &t,
                Event::Content(t) => said.content += &t,
                Event::Call(name) => said.calls.push(Call { name, arguments: String::new() }),
                Event::Arguments(t) => said.calls.last_mut().unwrap().arguments += &t,
            }
        }
    }
}

#[test]
fn thinking_closed_at_its_cap() {
    use super::super::request::{closing, think_cap};
    let (tok, vocab) = bytes_and_tags();
    // The cap is half of the reply's room, whatever the effort: its max_tokens, or the context left where that is
    // less; KEYHOLE_THINK in its place, 0 for none.
    assert_eq!(think_cap(8192, 200_000, None), 4096);
    assert_eq!(think_cap(65536, 200_000, None), 32768);
    assert_eq!(think_cap(usize::MAX, 30_000, None), 15_000);
    assert_eq!(think_cap(8192, 200_000, Some(512)), 512);
    assert_eq!(think_cap(8192, 200_000, Some(0)), usize::MAX);
    let ask = r#""messages": [{"role": "user", "content": "Make a page."}]"#;

    // The model thinks on; at a cap of 8 tokens the server writes the close, and the model's call follows it.
    let body = |extra: &str| Json::parse(&format!(r#"{{{ask}, "tools": [{{"name": "Read", "input_schema": {{"type": "object", "properties": {{"file_path": {{"type": "string"}}}}}}}}]{extra}}}"#)).unwrap();
    let (first, declared) = prompt(&tok, Format::Qwen, &body(""), &mut |_: &[u32], _: &Message| None).unwrap();
    let end = tok.special("<|im_end|>");
    let reader = || qwen::Reader::new(&tok, &declared, &first);
    let close = |r: &qwen::Reader, written: &[u32]| closing(&tok, &vocab, r, written.len(), 8, *written.last().unwrap(), qwen::CLOSE);
    let thought = tok.encode("Hm, a page. Hm, a page.");
    let (mut r, mut said) = (reader(), Answer::default());
    read(&mut r, &vocab, &thought[..7], end, &mut said);
    assert!(close(&r, &thought[..7]).is_empty(), "below the cap");
    read(&mut r, &vocab, &thought[7..8], end, &mut said);
    let shut = close(&r, &thought[..8]);
    assert_eq!(shut, tok.encode("\n</think>\n\n"));
    read(&mut r, &vocab, &shut, end, &mut said);
    assert!(close(&r, &[&thought[..8], &shut[..]].concat()).is_empty(), "closed once");
    let call = "Writing.\n\n<tool_call>\n<function=Read>\n<parameter=file_path>\na.html\n</parameter>\n</function>\n</tool_call><|im_end|>";
    read(&mut r, &vocab, &tok.encode(call), end, &mut said);
    assert_eq!((said.reasoning.as_str(), said.content.as_str()), ("Hm, a pa", "Writing."));
    assert_eq!(said.calls, [Call { name: "Read".into(), arguments: r#"{"file_path":"a.html"}"#.into() }]);

    // After a newline the close leaves its own out; inside a character it waits for the character's end.
    let lines = tok.encode("Hm, ok.\n");
    let mut r = reader();
    read(&mut r, &vocab, &lines, end, &mut Answer::default());
    assert_eq!(close(&r, &lines), tok.encode("</think>\n\n"));
    let accent = tok.encode("Hm, a pé"); // é is two tokens of a byte each
    let mut r = reader();
    read(&mut r, &vocab, &accent[..8], end, &mut Answer::default());
    assert!(close(&r, &accent[..8]).is_empty(), "half a character");
    read(&mut r, &vocab, &accent[8..], end, &mut Answer::default());
    assert_eq!(close(&r, &accent), tok.encode(qwen::CLOSE));

    // Thinking that ended before the cap, or none at all, is never closed.
    let done = tok.encode("Hm.\n</think>\n\nOk, then");
    let mut r = reader();
    read(&mut r, &vocab, &done, end, &mut Answer::default());
    assert!(close(&r, &done).is_empty());
    let (off, _) = prompt(&tok, Format::Qwen, &body(r#", "thinking": {"type": "disabled"}"#), &mut |_: &[u32], _: &Message| None).unwrap();
    assert!(closing(&tok, &vocab, &qwen::Reader::new(&tok, &declared, &off), 100, 8, thought[0], qwen::CLOSE).is_empty());
}

#[test]
fn a_reply_that_only_repeats_itself_is_closed_then_ended() {
    use super::super::{repeats::{Repeats, LOOP_REPLY, LOOP_THINKING}, request::closing};
    let (tok, vocab) = bytes_and_tags();
    let body = Json::parse(r#"{"messages": [{"role": "user", "content": "Make a page."}]}"#).unwrap();
    let (first, declared) = prompt(&tok, Format::Qwen, &body, &mut |_: &[u32], _: &Message| None).unwrap();
    let end = tok.special("<|im_end|>");
    // The model thinks in a loop of 26 tokens and, once its thinking is closed, answers in a loop of 4. Each token
    // is taken as `Server::generate` takes it: a loop of the reply ends it before the token; else the token is
    // read and counted, and a loop of thinking closes the thinking as the cap does (a cap of 0).
    let (thought, answer) = ("Hm, a page. Let me think. ", "Ok. ");
    let (thinks, answers) = (tok.encode(thought), tok.encode(answer));
    assert_eq!((thinks.len(), answers.len()), (26, 4), "a token a byte");
    let (mut r, mut said, mut repeats) = (qwen::Reader::new(&tok, &declared, &first), Answer::default(), Repeats::new());
    let (mut forced, mut closed, mut written, mut answered) = (vec![], vec![], 0, 0);
    while repeats.looped(LOOP_REPLY).is_none() {
        let next = if !forced.is_empty() {
            forced.remove(0)
        } else if closed.is_empty() {
            thinks[written % 26]
        } else {
            answered += 1;
            answers[(answered - 1) % 4]
        };
        read(&mut r, &vocab, &[next], end, &mut said);
        repeats.push(next);
        written += 1;
        if forced.is_empty() && repeats.looped(LOOP_THINKING).is_some() {
            forced = closing(&tok, &vocab, &r, written, 0, next, qwen::CLOSE);
            closed.extend((!forced.is_empty()).then_some(written));
        }
    }
    for e in r.rest() {
        let Event::Content(t) = e else { panic!("only text is held back") };
        said.content += &t;
    }
    // Closed once, after 26 + 600 tokens; the answer's loop, past 600 too, does not close what is closed already, and
    // ends the reply after 4 + 2,000 of its tokens.
    let shut = tok.encode(qwen::CLOSE).len();
    assert_eq!((closed, answered, written), (vec![626], 2004, 626 + shut + 2004));
    assert_eq!(said.reasoning, format!("{}Hm", thought.repeat(24)));
    assert_eq!(said.content, answer.repeat(501));
}

#[test]
fn a_call_the_limit_would_cut_is_ended() {
    use super::super::{request::ending, Turn};
    let (tok, vocab) = bytes_and_tags();
    let end = tok.special("<|im_end|>");
    // A tool that takes a call cut short, as app/claude/tools-server.mjs's write declares it, and one that does not.
    let schema = |cut: &str| format!(r#"{{"type": "object", "properties": {{"path": {{"type": "string"}}, "limit": {{"type": "integer"}}, "content": {{"type": "string"}}{cut}}}}}"#);
    let tools = format!(r#""tools": [{{"name": "write", "input_schema": {}}}, {{"name": "plain", "input_schema": {}}}]"#, schema(r#", "cut_by_limit": {"type": "string"}"#), schema(""));
    let body = |messages: &str| Json::parse(&format!(r#"{{{tools}, "messages": [{{"role": "user", "content": "Make a page."}}{messages}]}}"#)).unwrap();
    let (first, declared) = prompt(&tok, Format::Qwen, &body(""), &mut |_: &[u32], _: &Message| None).unwrap();
    // The model writes `text` into room for `room` tokens, as `Server::generate` has it: each token is read, and once
    // `ending` gives tokens they are written in place of the model's. What the reply said, its tokens that were run,
    // and whether the server ended it.
    let reply = |text: &str, room: usize| {
        let (mut r, mut said, wrote) = (qwen::Reader::new(&tok, &declared, &first), Answer::default(), tok.encode(text));
        for n in 1..=wrote.len().min(room) {
            read(&mut r, &vocab, &wrote[n - 1..n], end, &mut said);
            let forced = ending(&tok, &r, n, room);
            if let Some((&last, run)) = forced.split_last() {
                assert!(last == end && n + forced.len() <= room, "the turn's end is the last, and all of them fit");
                read(&mut r, &vocab, &forced, end, &mut said);
                return (said, [&wrote[..n], run].concat(), true);
            }
        }
        (said, wrote[..wrote.len().min(room)].to_vec(), false)
    };
    let head = "Hm.\n</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\na.html\n</parameter>\n<parameter=content>";
    let page: String = (0..40).map(|i| format!("<p>line {i}</p>\n")).collect();
    let (head_len, close) = (tok.encode(head).len(), tok.encode("\n</parameter>\n<parameter=cut_by_limit>\ncontent\n</parameter>\n</function>\n</tool_call><|im_end|>").len());
    let input = |said: &Answer| Json::parse(&said.calls[0].arguments).expect("a whole call");

    // Cut inside the content: the call comes out whole, its content as far as it came, the mark naming the content.
    let (said, run, ended) = reply(&format!("{head}\n{page}"), 300);
    assert!(ended && run.len() + 1 == 299, "ended at the first place where a token later the end might not fit");
    let content = input(&said).get("content").unwrap().text();
    assert_eq!(content, page[..299 - close - head_len - 1]); // a token a byte here; the 1 is the newline after the tag
    assert_eq!(input(&said).to_string(), format!(r#"{{"path":"a.html","content":{},"cut_by_limit":"content"}}"#, Json::from(content.as_str())));
    assert_eq!(said.calls.len(), 1);
    // A newline the content ends in stays in it.
    let line = page.find('\n').unwrap() + 1;
    let (said, ..) = reply(&format!("{head}\n{page}"), head_len + 1 + line + close + 1);
    assert_eq!(input(&said).get("content").unwrap().text(), page[..line]);
    // A value that has not begun is ended as an empty one; half a character waits for its end.
    let (said, _, ended) = reply(&format!("{head}\n{page}"), head_len + close + 2);
    assert!(ended && input(&said).to_string() == r#"{"path":"a.html","content":"","cut_by_limit":"content"}"#);
    let (said, run, ended) = reply(&format!("{head}\n{}", "é".repeat(200)), head_len + 1 + 41 + close + 1); // the first place is inside the 21st é
    assert!(ended && run.len() + 1 == head_len + 1 + 41 + close + 1 && input(&said).get("content").unwrap().text() == "é".repeat(21));
    // Cut inside another string, the mark names that one; the tool then knows which value is half.
    let (said, _, ended) = reply(&format!("Hm.\n</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\n{}", "dir/".repeat(100)), 250);
    assert!(ended && input(&said).get("cut_by_limit").unwrap().text() == "path" && input(&said).get("content").is_none());

    // Left as they are: a call that ends inside the room, a call to a tool that does not take one cut short, a value
    // that is not a string, thinking and an answer.
    let (said, _, ended) = reply(&format!("{head}\nshort\n</parameter>\n</function>\n</tool_call><|im_end|>"), 300);
    assert!(!ended && input(&said).to_string() == r#"{"path":"a.html","content":"short"}"#);
    for text in [format!("{}\n{page}", head.replace("=write>", "=plain>")), format!("{}{}", head.replace("=content>", "=limit>\n"), "7".repeat(300)), "Hm. ".repeat(100), format!("Hm.\n</think>\n\n{page}")] {
        let (said, run, ended) = reply(&text, 300);
        assert!(!ended && run.len() == 300 && said.calls.iter().all(|c| Json::parse(&c.arguments).is_err()), "{}", &text[..60]);
    }

    // The turn the server remembers: the call sent back by the client, as the client parsed it, is the model's own
    // turn, and its tokens are those the template writes for it: nothing of the context is run again.
    let (said, run, _) = reply(&format!("{head}\n{page}"), 300);
    let held = [&first[..], &run[..]].concat();
    let from = first.iter().rposition(|&t| t == tok.special("<|im_start|>")).unwrap();
    let turns = [Turn { from, to: held.len(), said: said.clone(), tools: vec![] }];
    let back = body(&format!(r#", {{"role": "assistant", "content": [{{"type": "thinking", "thinking": "Hm.", "signature": "keyhole"}}, {{"type": "tool_use", "id": "toolu_1_0", "name": "write", "input": {}}}]}},
        {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "toolu_1_0", "content": "cut off: go on"}}]}}"#, input(&said)));
    let p = prompt(&tok, Format::Qwen, &back, &mut |before, m| own(&turns, &held, before, m)).unwrap().0;
    assert!(p.starts_with(&held));
    assert_eq!(crate::gguf::text(&vocab, &p[held.len()..]), "<|im_end|>\n<|im_start|>user\n<tool_response>\ncut off: go on\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n");
    assert_eq!(p, prompt(&tok, Format::Qwen, &back, &mut |_: &[u32], _: &Message| None).unwrap().0);
}

/// The context after the model wrote `text` in reply to `prompt` (and ended its turn, if `ended`), and
/// the turn the server remembers of it, as `Server::generate` makes them.
fn reply(tok: &Tokenizer, vocab: &[String], tools: &[Tool], prompt: &[u32], text: &str, ended: bool) -> (Vec<u32>, Vec<super::super::Turn>) {
    let written = tok.encode(text);
    let (mut reader, mut said) = (qwen::Reader::new(tok, tools, prompt), Answer::default());
    let end = tok.special("<|im_end|>");
    read(&mut reader, vocab, &written, end, &mut said);
    if ended {
        read(&mut reader, vocab, &[end], end, &mut said);
    }
    let held = [prompt, &written].concat();
    let from = prompt.iter().rposition(|&t| t == tok.special("<|im_start|>")).unwrap();
    let tools = tools.iter().map(|t| Tool { name: t.name.clone(), description: String::new(), parameters: t.parameters.clone() }).collect();
    (held.clone(), vec![super::super::Turn { from, to: held.len(), said, tools }])
}

#[test]
fn a_default_filled_in_is_the_same_call() {
    // Claude Code's Edit, as results/cache/client/tune-default/001.json declares it (without its descriptions).
    let schema = r#"{"type": "object", "required": ["file_path", "old_string", "new_string"], "properties": {"file_path": {"type": "string"},
        "old_string": {"type": "string"}, "new_string": {"type": "string"}, "replace_all": {"default": false, "type": "boolean"}}}"#;
    let edit = [Tool { name: "Edit".into(), description: String::new(), parameters: Json::parse(schema).unwrap() }];
    let wrote = r#"{"file_path":"C:/a.js","old_string":"x = 1","new_string":"x = 2"}"#;
    let said = Answer { reasoning: String::new(), content: String::new(), calls: vec![Call { name: "Edit".into(), arguments: wrote.into() }] };
    let back = |input: &str, tools: &[Tool]| super::super::repeats::same(&said, &Message { role: Role::Assistant, content: String::new(), reasoning: String::new(), calls: vec![Call { name: "Edit".into(), arguments: input.into() }], pictures: vec![] }, tools);
    // As Claude Code sent a real session's back: the default added, as the first member.
    assert!(back(r#"{"replace_all":false,"file_path":"C:/a.js","old_string":"x = 1","new_string":"x = 2"}"#, &edit));
    assert!(back(wrote, &edit));
    assert!(!back(r#"{"replace_all":false,"file_path":"C:/b.js","old_string":"x = 1","new_string":"x = 2"}"#, &edit), "a value changed");
    assert!(!back(r#"{"replace_all":true,"file_path":"C:/a.js","old_string":"x = 1","new_string":"x = 2"}"#, &edit), "not the default");
    assert!(!back(r#"{"file_path":"C:/a.js","old_string":"x = 1","new_string":"x = 2","limit":3}"#, &edit), "a member with no default");
    assert!(!back(r#"{"file_path":"C:/a.js","old_string":"x = 1"}"#, &edit), "a member left out");
    assert!(!back(r#"{"replace_all":false,"file_path":"C:/a.js","old_string":"x = 1","new_string":"x = 2"}"#, &[]), "no schema, no default");

    // Through the turn the server remembers: the prompt keeps the context.
    let (tok, vocab) = bytes_and_tags();
    let body = |messages: &str| Json::parse(&format!(r#"{{"tools": [{{"name": "Edit", "input_schema": {schema}}}], "messages": [{{"role": "user", "content": "Fix it."}}{messages}]}}"#)).unwrap();
    let (first, declared) = prompt(&tok, Format::Qwen, &body(""), &mut |_: &[u32], _: &Message| None).unwrap();
    let call = "Hm.\n</think>\n\n<tool_call>\n<function=Edit>\n<parameter=file_path>\nC:/a.js\n</parameter>\n<parameter=old_string>\nx = 1\n</parameter>\n<parameter=new_string>\nx = 2\n</parameter>\n</function>\n</tool_call>";
    let (held, turns) = reply(&tok, &vocab, &declared, &first, call, true);
    let sent = |input: &str| body(&format!(r#", {{"role": "assistant", "content": [{{"type": "thinking", "thinking": "Hm.", "signature": "keyhole"}}, {{"type": "tool_use", "id": "toolu_1_0", "name": "Edit", "input": {input}}}]}},
        {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "toolu_1_0", "content": "done"}}]}}"#));
    let render = |b: &Json| prompt(&tok, Format::Qwen, b, &mut |before, m| own(&turns, &held, before, m)).unwrap().0;
    assert!(render(&sent(r#"{"replace_all": false, "file_path": "C:/a.js", "old_string": "x = 1", "new_string": "x = 2"}"#)).starts_with(&held));
    assert!(!render(&sent(r#"{"replace_all": true, "file_path": "C:/a.js", "old_string": "x = 1", "new_string": "x = 2"}"#)).starts_with(&held));
}

/// A call the reader ended without its closing brace (a value that quoted a closer and a tag: qwen.rs,
/// `a_value_that_quotes_a_closer_and_a_tag_is_not_run`) comes back from Claude Code 2.1.332 with its input as
/// `{"__unparsedToolInput": {"raw": ..., "len": ...}}` and an error for its result (results/client.md). The server
/// takes the request, and by the rule for a call cut short (`same`: only its name counts) the turn is the model's
/// own tokens; where the context no longer holds it, the template renders it. Neither is refused, and the server
/// writes no line of the request's text either way: a refusal's line is its kind and counts (`Refused`).
#[test]
fn a_call_not_run_comes_back_as_the_model_wrote_it() {
    let (tok, vocab) = bytes_and_tags();
    let schema = r#"{"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}"#;
    let body = |messages: &str| Json::parse(&format!(r#"{{"tools": [{{"name": "Write", "input_schema": {schema}}}], "messages": [{{"role": "user", "content": "Write it."}}{messages}]}}"#)).unwrap();
    let (first, declared) = prompt(&tok, Format::Qwen, &body(""), &mut |_: &[u32], _: &Message| None).unwrap();
    let wrote = "Writing.\n</think>\n\n<tool_call>\n<function=Write>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\nThe form:\n</parameter>\n</function>\nprivate tail\n</parameter>\n</function>\n</tool_call>";
    let (held, turns) = reply(&tok, &vocab, &declared, &first, wrote, true);
    let said = &turns[0].said;
    assert!(Json::parse(&said.calls[0].arguments).is_err() && said.content.starts_with("private tail"), "{:?}", said.calls);
    let input = format!(r#"{{"__unparsedToolInput": {{"raw": {}, "len": {}}}}}"#, Json::from(said.calls[0].arguments.as_str()), said.calls[0].arguments.len());
    let back = body(&format!(r#", {{"role": "assistant", "content": [{{"type": "thinking", "thinking": "Writing.", "signature": "keyhole"}}, {{"type": "text", "text": {}}}, {{"type": "tool_use", "id": "toolu_1_0", "name": "Write", "input": {input}}}]}},
        {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "toolu_1_0", "is_error": true, "content": "InputValidationError: Write was called with input that could not be parsed as JSON."}}]}}"#, Json::from(said.content.as_str())));
    let render = |remembered: bool| prompt(&tok, Format::Qwen, &back, &mut |before, m| if remembered { own(&turns, &held, before, m) } else { None });
    assert!(render(true).is_ok_and(|(p, _)| p.starts_with(&held)), "the model's own turn, by the rule for a call cut short");
    assert!(render(false).is_ok_and(|(p, _)| !p.starts_with(&held)), "the template's, where the context does not hold it");
}

#[test]
fn a_turn_comes_back_as_the_model_wrote_it() {
    let (tok, vocab) = bytes_and_tags();
    let none = &mut |_: &[u32], _: &Message| None;
    let schema = r#"{"type": "object", "properties": {"path": {"type": "string"}, "replace_all": {"type": "boolean"}, "limit": {"type": "number"}}}"#;
    let body = |messages: &str| Json::parse(&format!(r#"{{"tools": [{{"name": "Edit", "input_schema": {schema}}}], "messages": [{{"role": "user", "content": "Fix it."}}{messages}]}}"#)).unwrap();
    let (first, declared) = prompt(&tok, Format::Qwen, &body(""), none).unwrap();
    // The model writes Python's False and 1.0; the server reads false and 1.0, and the client sends back false and 1.
    let wrote = "Let me fix it.\n</think>\n\nFixing.\n\n<tool_call>\n<function=Edit>\n<parameter=path>\na.txt\n</parameter>\n<parameter=replace_all>\nFalse\n</parameter>\n<parameter=limit>\n1.0\n</parameter>\n</function>\n</tool_call>";
    let (held, turns) = reply(&tok, &vocab, &declared, &first, wrote, true);
    assert_eq!(turns[0].said.calls[0].arguments, r#"{"path":"a.txt","replace_all":false,"limit":1.0}"#);
    let back = |thinking: &str, text: &str, input: &str| body(&format!(r#", {{"role": "assistant", "content": [{thinking}{{"type": "text", "text": "{text}"}}, {{"type": "tool_use", "id": "toolu_1_0", "name": "Edit", "input": {input}}}]}},
        {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "toolu_1_0", "content": "done"}}]}}"#));
    let think = r#"{"type": "thinking", "thinking": "Let me fix it.", "signature": "keyhole"}, "#;
    let input = r#"{"path": "a.txt", "replace_all": false, "limit": 1}"#;
    let render = |b: &Json, remembered: bool| prompt(&tok, Format::Qwen, b, &mut |before, m| if remembered { own(&turns, &held, before, m) } else { None }).unwrap().0;
    let after = "<|im_end|>\n<|im_start|>user\n<tool_response>\ndone\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n";
    for b in [back(think, "Fixing.", input), back("", "Fixing.", input), back(think, "Fixing.\\n", r#"{"limit": 1.0, "replace_all": false, "path": "a.txt"}"#)] {
        assert!(!render(&b, false).starts_with(&held), "the template writes false where the model wrote False");
        let p = render(&b, true);
        assert!(p.starts_with(&held), "kept: thinking returned or left out, white space at the end, members in another order");
        assert_eq!(crate::gguf::text(&vocab, &p[held.len()..]), after);
    }
    // A turn the client changed, or the same turn where the context does not hold it, is the template's.
    let elsewhere = Json::parse(&back(think, "Fixing.", input).to_string().replacen("Fix it.", "Fix at.", 1)).unwrap(); // as long: the turn is at its place but for what precedes it
    for b in [back(think, "Fixing it.", input), back(think, "Fixing.", r#"{"path": "a.txt", "replace_all": true, "limit": 1}"#), back(r#"{"type": "thinking", "thinking": "Hm.", "signature": "keyhole"}, "#, "Fixing.", input), elsewhere] {
        assert_eq!(render(&b, true), render(&b, false));
    }

    // Through chat completions: the arguments come back as the text the server sent.
    let chat = Json::parse(&format!(r#"{{"tools": [{{"type": "function", "function": {{"name": "Edit", "parameters": {schema}}}}}], "messages": [{{"role": "user", "content": "Fix it."}},
        {{"role": "assistant", "content": "Fixing.", "tool_calls": [{{"id": "call_1_0", "type": "function", "function": {{"name": "Edit", "arguments": {}}}}}]}},
        {{"role": "tool", "tool_call_id": "call_1_0", "content": "done"}}]}}"#, Json::from(turns[0].said.calls[0].arguments.as_str()))).unwrap();
    let p = super::super::prompt(&tok, Format::Qwen, &chat, &mut |before, m| own(&turns, &held, before, m), 0).unwrap().0;
    assert!(p.starts_with(&held) && crate::gguf::text(&vocab, &p[held.len()..]) == after);

    // A reply cut off at its limit: the reader holds back its last newline, the client sends back the text without it.
    let (held, turns) = reply(&tok, &vocab, &declared, &first, "Hm.\n</think>\n\nThe answer is 89.\":\n", false);
    assert_eq!(turns[0].said.content, "The answer is 89.\":");
    let cut = body(r#", {"role": "assistant", "content": [{"type": "thinking", "thinking": "Hm.", "signature": "keyhole"}, {"type": "text", "text": "The answer is 89.\":"}]}, {"role": "user", "content": "Go on."}"#);
    let p = prompt(&tok, Format::Qwen, &cut, &mut |before, m| own(&turns, &held, before, m)).unwrap().0;
    assert!(!prompt(&tok, Format::Qwen, &cut, none).unwrap().0.starts_with(&held));
    assert_eq!(crate::gguf::text(&vocab, &p[held.len()..]), "<|im_end|>\n<|im_start|>user\nGo on.<|im_end|>\n<|im_start|>assistant\n<think>\n");
    assert!(p.starts_with(&held));

    // A reply cut off inside a call: its arguments stay unclosed, and a client sends back what it made of the
    // half (here: the complete member alone) or leaves the call out. Either way the context holds the turn.
    let (held, turns) = reply(&tok, &vocab, &declared, &first, "Hm.\n</think>\n\nFixing.\n\n<tool_call>\n<function=Edit>\n<parameter=path>\na.txt\n</parameter>\n<parameter=replace_all>\nFal", false);
    assert_eq!(turns[0].said.calls[0].arguments, r#"{"path":"a.txt""#);
    let think = r#"{"type": "thinking", "thinking": "Hm.", "signature": "keyhole"}, {"type": "text", "text": "Fixing."}"#;
    let with_call = body(&format!(r#", {{"role": "assistant", "content": [{think}, {{"type": "tool_use", "id": "toolu_1_0", "name": "Edit", "input": {{"path": "a.txt"}}}}]}},
        {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "toolu_1_0", "content": "The call was cut off."}}]}}"#));
    let without = body(&format!(r#", {{"role": "assistant", "content": [{think}]}}, {{"role": "user", "content": "Go on."}}"#));
    let other = body(&format!(r#", {{"role": "assistant", "content": [{think}, {{"type": "tool_use", "id": "toolu_1_0", "name": "Read", "input": {{}}}}]}},
        {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "toolu_1_0", "content": "x"}}]}}"#));
    let render = |b: &Json| prompt(&tok, Format::Qwen, b, &mut |before, m| own(&turns, &held, before, m)).unwrap().0;
    assert!(render(&with_call).starts_with(&held) && render(&without).starts_with(&held));
    assert!(!render(&other).starts_with(&held), "another call is not the model's turn");
}

/// A part of the file a scripted session writes and reads back: 60 short lines, more than a thousand characters.
fn part(i: usize) -> String {
    (0..60).map(|n| format!("line {n} of part {i}\n")).collect()
}

/// What the model says to the person in the session's fourth step, and what the person says after its fifth: both long.
fn words(who: &str) -> String {
    format!("A word from the {who}: {}", "keep the parts short and check each one.".repeat(25))
}

/// A coding session as a client of the Messages API sends it after `steps` steps. Every step thinks and makes one
/// call: the even ones write a part of a file (a long argument, a short result), the odd ones read it back (a
/// short argument, a long result). The fourth step also says something to the person, and after the fifth the
/// person says something.
fn session(steps: usize) -> Json {
    let block = |kind: &str, key: &str, text: String| object([("type", kind.into()), (key, text.into())]);
    let mut messages = vec![object([("role", "user".into()), ("content", "Build the page in parts, and check each part.".into())])];
    for i in 0..steps {
        let (name, input, result) = match i % 2 {
            0 => ("Write", object([("path", format!("part{i}.txt").into()), ("mode", "append".into()), ("content", part(i).into())]), format!("part{i}.txt: written")),
            _ => ("Read", object([("path", format!("part{}.txt", i - 1).into())]), part(i - 1)),
        };
        let mut blocks = vec![block("thinking", "thinking", format!("Thought {i}: {}", "what next? ".repeat(30)))];
        if i == 3 {
            blocks.push(block("text", "text", words("model")));
        }
        blocks.push(object([("type", "tool_use".into()), ("id", format!("toolu_{i}").into()), ("name", name.into()), ("input", input)]));
        messages.push(object([("role", "assistant".into()), ("content", Json::Array(blocks))]));
        let mut back = vec![object([("type", "tool_result".into()), ("tool_use_id", format!("toolu_{i}").into()), ("content", result.into())])];
        if i == 4 {
            back.push(block("text", "text", words("person")));
        }
        messages.push(object([("role", "user".into()), ("content", Json::Array(back))]));
    }
    let tool = |name: &str, fields: &str| object([("name", name.into()), ("input_schema", Json::parse(&format!(r#"{{"type": "object", "properties": {{{fields}}}}}"#)).unwrap())]);
    let tools = vec![tool("Write", r#""path": {"type": "string"}, "mode": {"type": "string"}, "content": {"type": "string"}"#), tool("Read", r#""path": {"type": "string"}"#)];
    object([("system", "You work on code.".into()), ("tools", Json::Array(tools)), ("messages", Json::Array(messages)), ("output_config", object([("effort", "medium".into())]))])
}

#[test]
fn stale_parts_leave_at_the_mark() {
    use super::super::shed::{placed_line, short_result, Edge, Shed, PLACE, WHOLE_TOKENS};
    let (tok, vocab) = bytes_and_tags();
    let none: Own = &mut |_: &[u32], _: &Message| None;
    let text = |ids: &[u32]| crate::gguf::text(&vocab, ids);
    let start = tok.special("<|im_start|>");
    // A token is a byte here: some 1,600 a step, of which two leave fewer than WHOLE_TOKENS out of their short form.
    let rule = Shed { mark: 30000, whole: 2, tokens: WHOLE_TOKENS };
    // The server, request by request: what it remembers (`edge`), the prompt before this one, the place of
    // the edge in it, and at each shed the prompt up to its new edge.
    let (mut edge, mut last, mut at, mut parts): (Edge, Vec<u32>, usize, Vec<Vec<u32>>) = (Edge::default(), vec![], 0, vec![]);
    let mut steps = 0;
    while parts.len() < 2 || steps < edge.steps + rule.whole + 2 {
        steps += 1;
        assert!(steps < 40, "the mark is crossed twice within 40 steps");
        let body = session(steps);
        let mut render = |short: usize| super::prompt(&tok, Format::Qwen, &body, &mut *none, short);
        let whole = render(0).unwrap().0;
        // Without the flag the prompt is the one it always was, whatever the server remembers.
        let ((plain, ..), forgotten, nothing) = rendered(None, edge, &mut render).unwrap();
        assert!(plain == whole && forgotten == Edge::default() && nothing.is_none());
        let as_before = render(edge.steps).unwrap().0.len();
        let ((prompt, _, cut), next, made) = rendered(Some(rule), edge, &mut render).unwrap();
        // A count asks the same and changes nothing: asked again, the same answer.
        let ((again, ..), same_edge, same_made) = rendered(Some(rule), edge, &mut render).unwrap();
        assert!(again == prompt && same_edge == next && same_made == made);
        let t = text(&prompt);
        match made {
            // No shed: the edge stays, and the prompt goes on from the one before, token for token.
            None => {
                assert_eq!(next, edge);
                assert!(prompt.starts_with(&last), "step {steps}: the prompt's start is what the context holds");
                assert!(cut.at == at && (edge.steps > 0 || prompt == whole));
                assert!(prompt.len() < rule.mark.max(edge.floor + rule.mark / 4));
            }
            // A shed: all but the last two steps are short, the prompt is well under the mark, and it keeps the
            // context up to where the edge was (the first time: up to the first step).
            Some(made) => {
                assert!(as_before >= rule.mark && made.from == as_before && made.to == prompt.len() && made.steps == next.steps - edge.steps);
                assert!(next.steps == steps - rule.whole && next.floor == prompt.len() && prompt.len() < rule.mark * 4 / 5, "step {steps}: {} tokens to {}", made.from, made.to);
                assert!(!parts.is_empty() || 3 * made.to < 2 * made.from, "the first shed leaves less than two thirds: {} tokens to {}", made.from, made.to);
                let old = if edge.steps > 0 { at } else { (0..last.len()).find(|&i| last[i] == start && text(&last[i + 1..i + 10]) == "assistant").unwrap() };
                assert!(prompt.starts_with(&last[..old]) && prompt[old] == last[old] && !prompt.starts_with(&last[..old + 20]));
                assert_eq!(made.json().to_string(), format!(r#"{{"steps":{},"from":{},"to":{}}}"#, made.steps, made.from, made.to));
                parts.push(prompt[..cut.at].to_vec());
            }
        }
        // Where the first step left whole begins.
        if next.steps > 0 {
            assert!(prompt[cut.at] == start && text(&prompt[cut.at..]).starts_with(&format!("<|im_start|>assistant\n<think>\nThought {}:", next.steps)));
        }
        // What the first shed made of its steps is the same tokens in every prompt after it.
        assert!(parts.iter().all(|part| prompt.starts_with(part)));
        // Every step is there, its call with its path and then its result; a short step has no reasoning, its long
        // argument is `PLACE` and its result begins with the line that says so, and its long result is a line with
        // what was around it; a whole step is as it was sent.
        let turns: Vec<&str> = t[t.find("<|im_start|>user").unwrap()..].split("<|im_start|>assistant\n").collect();
        assert_eq!(turns.len(), steps + 2, "the person's first message, the steps, and where the reply begins");
        for (i, turn) in turns[1..=steps].iter().enumerate() {
            let (short, written) = (i < next.steps, i % 2 == 0);
            let (call, result) = (turn.find("<tool_call>").unwrap(), turn.find("<tool_response>").unwrap());
            assert!(call < result && turn.matches("<tool_call>").count() == 1 && turn.matches("<tool_response>").count() == 1, "step {i} of {steps}");
            assert!(turn.contains(&format!("<function={}>\n<parameter=path>\npart{}.txt\n", if written { "Write" } else { "Read" }, i - i % 2)), "step {i} of {steps}");
            assert_eq!(turn.contains(&format!("Thought {i}:")), !short, "step {i} of {steps}");
            let gone = if written {
                format!("<parameter=content>\n{PLACE}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n{}\npart{i}.txt: written\n", placed_line(&[("content".into(), part(i).chars().count())]))
            } else {
                short_result(&part(i - 1)).trim_end().to_string()
            };
            assert_eq!(turn.contains(&gone), short, "step {i} of {steps}");
            let whole_text = if written { format!("<parameter=content>\n{}", part(i)) } else { format!("<tool_response>\n{}", part(i - 1)) };
            assert_eq!(turn.contains(&whole_text), !short, "step {i} of {steps}");
        }
        // The person's messages and the model's answers stay whole, shed or not.
        assert!(t.contains("Build the page in parts, and check each part."));
        assert!(steps <= 3 || t.contains(&words("model")));
        assert!(steps <= 4 || t.contains(&format!("<|im_start|>user\n{}<|im_end|>", words("person"))));
        (edge, last, at) = (next, prompt, cut.at);
    }
    assert!(parts.len() >= 2 && parts.windows(2).all(|pair| pair[1].starts_with(&pair[0]) && pair[1].len() > pair[0].len()));

    // A request that does not start as the conversation the server holds: the edge is forgotten, and a short
    // conversation is rendered as it was sent.
    let mut other = session(3);
    if let Some(Json::Array(messages)) = super::super::pictures::member(&mut other, "messages") {
        messages[0] = object([("role", "user".into()), ("content", "Another job.".into())]);
    }
    let mut render = |short: usize| super::prompt(&tok, Format::Qwen, &other, &mut *none, short);
    let ((prompt, ..), next, made) = rendered(Some(rule), edge, &mut render).unwrap();
    assert!(prompt == render(0).unwrap().0 && next == Edge::default() && made.is_none());
    // The conversation taken back to before the edge: forgotten too, and, being over the mark as it was sent,
    // shed again at once. Its steps are short as they were, so its start is still what the context holds.
    let body = session(edge.steps - 1);
    let mut render = |short: usize| super::prompt(&tok, Format::Qwen, &body, &mut *none, short);
    let ((prompt, _, cut), next, made) = rendered(Some(rule), edge, &mut render).unwrap();
    assert!(made.is_some_and(|made| made.steps == next.steps) && next.steps == edge.steps - 1 - rule.whole && last.starts_with(&prompt[..cut.at]));
    // The conversation with some of the steps after the edge taken back, so that fewer than `whole` would stay
    // whole after it: the edge is forgotten and the conversation shed again with its last `whole` steps whole (the
    // newest results are never short). The steps short in both are the same tokens, so the start the context holds
    // is kept up to the first step that is whole again.
    for steps in edge.steps..edge.steps + rule.whole {
        let body = session(steps);
        let mut render = |short: usize| super::prompt(&tok, Format::Qwen, &body, &mut *none, short);
        let ((prompt, _, cut), next, made) = rendered(Some(rule), edge, &mut render).unwrap();
        assert!(made.is_some() && next.steps == steps - rule.whole && cut.at > 0 && last.starts_with(&prompt[..cut.at]), "{steps} steps, the edge at {}", edge.steps);
    }
    // With `whole` steps after the edge it is still that conversation, as it was shed.
    let body = session(edge.steps + rule.whole);
    let mut render = |short: usize| super::prompt(&tok, Format::Qwen, &body, &mut *none, short);
    let ((prompt, _, cut), next, made) = rendered(Some(rule), edge, &mut render).unwrap();
    assert!(next == edge && made.is_none() && cut.at > 0 && prompt.starts_with(parts.last().unwrap()));
}

#[test]
fn a_shed_waits_for_growth() {
    use super::super::{Cut, Edge, Shed, WHOLE_TOKENS};
    // A history of steps of 300 tokens whole and 250 short behind a first prompt of 500, under a mark of 4,000
    // with two steps left whole: the short forms pass the mark themselves. A shed comes when the prompt holds
    // the mark and a quarter of it more than the last shed left, and when it frees an eighth of the mark or
    // more: every tenth request here (ten steps of 50 tokens each), and not at every request, nor at every
    // fourth, which would read the two whole steps again each time for 200 tokens.
    let rule = Shed { mark: 4000, whole: 2, tokens: WHOLE_TOKENS };
    let (mut edge, mut shed_at) = (Edge::default(), vec![]);
    for steps in 1..=60 {
        let mut render = |short: usize| -> Result<Rendered, String> { Ok((vec![0; 500 + 300 * (steps - short) + 250 * short], vec![], Cut { steps, print: 7, unseen: vec![], at: 0 })) };
        let ((prompt, ..), next, made) = rendered(Some(rule), edge, &mut render).unwrap();
        if let Some(made) = made {
            assert!(made.from >= rule.mark.max(edge.floor + rule.mark / 4) && made.to == prompt.len() && next.floor == made.to && made.steps == next.steps - edge.steps);
            assert!(made.from - made.to >= rule.mark / 8, "a shed frees an eighth of the mark or more");
            shed_at.push(steps);
        } else {
            assert!(next == edge && prompt.len() == 500 + 300 * (steps - edge.steps) + 250 * edge.steps, "no shed: the prompt and the edge as they were");
        }
        assert!(next.steps >= edge.steps, "the edge only moves forward");
        edge = next;
    }
    assert_eq!(shed_at, (12..=60).step_by(10).collect::<Vec<_>>());
    assert!(edge == Edge { steps: 50, print: 7, floor: 500 + 250 * 50 + 600, whole: 2 } && edge.floor > 3 * rule.mark);
    // With fewer steps than the edge and those left whole, nothing is shed however long the prompt.
    let mut render = |_: usize| -> Result<Rendered, String> { Ok((vec![0; 9000], vec![], Cut { steps: 2, print: 7, unseen: vec![], at: 0 })) };
    assert!(rendered(Some(rule), Edge::default(), &mut render).unwrap().2.is_none());
}

#[test]
fn the_steps_left_whole_leave_little_out() {
    use super::super::{Cut, Edge, Shed};
    // Steps behind a first prompt of 500: every third a large one, 4,000 tokens whole (reasoning and a long result)
    // and 300 short, the others 700 and 250. A mark of 12,000, four steps whole at most. With a bound of 2,000 only
    // as many of the newest steps stay whole as leave 2,000 tokens or fewer out of their short form, the newest one
    // whatever it holds, and the edge holds with as few steps after it as its shed left whole. A shed reads again
    // what follows its old edge: with the bound, 84,850 tokens in all where four steps whole read 130,850.
    let (whole, short) = (|j: usize| if j % 3 == 1 { 4000 } else { 700 }, |j: usize| if j % 3 == 1 { 300 } else { 250 });
    let size = |shortened: usize, steps: usize| 500 + (0..shortened).map(short).sum::<usize>() + (shortened..steps).map(whole).sum::<usize>();
    let session = |tokens: usize| {
        let rule = Shed { mark: 12000, whole: 4, tokens };
        let (mut edge, mut sheds, mut again) = (Edge::default(), vec![], 0);
        for steps in 1..=60 {
            let mut render = |s: usize| -> Result<Rendered, String> { Ok((vec![0; size(s, steps)], vec![], Cut { steps, print: 7, unseen: vec![], at: 0 })) };
            let ((prompt, ..), next, made) = rendered(Some(rule), edge, &mut render).unwrap();
            match made {
                Some(made) => {
                    let left_out = |k: usize| size(steps - k, steps) - size(steps, steps);
                    let expected = (1..=(steps - edge.steps).min(4)).rev().find(|&k| k == 1 || tokens == 0 || left_out(k) <= tokens).unwrap();
                    assert!(next.whole == expected && next.steps == steps - expected && made.steps == next.steps - edge.steps, "step {steps}");
                    assert!(made.from == size(edge.steps, steps) && made.to == prompt.len() && made.from - made.to >= rule.mark / 8, "step {steps}");
                    again += made.to - size(edge.steps, edge.steps); // from the old edge on
                    sheds.push((steps, next.whole));
                }
                None => assert!(next == edge && prompt.len() == size(edge.steps, steps), "step {steps}: the edge holds"),
            }
            edge = next;
        }
        (sheds, again)
    };
    let (count, read_count) = session(0);
    assert!(count.len() == 19 && count.iter().all(|&(_, k)| k == 4) && read_count == 130_850, "{count:?} {read_count}");
    let (bounded, read_bounded) = session(2000);
    // The first shed puts the large step among the newest four into the short form, the two after it whole.
    assert!(bounded.len() == 18 && bounded[0] == (7, 2) && bounded[1..].iter().all(|&(_, k)| k == 1) && read_bounded == 84_850, "{bounded:?} {read_bounded}");
    // Fewer steps after the edge than four, the oldest of them large: four steps whole leave nothing to shed, the
    // bound sheds that one.
    let sizes = |s: usize| 500 + [300, 250, 250][..s].iter().sum::<usize>() + [20000, 700, 700][s..].iter().sum::<usize>();
    let mut render = |s: usize| -> Result<Rendered, String> { Ok((vec![0; sizes(s)], vec![], Cut { steps: 3, print: 7, unseen: vec![], at: 0 })) };
    assert!(rendered(Some(Shed { mark: 12000, whole: 4, tokens: 0 }), Edge::default(), &mut render).unwrap().2.is_none());
    let (_, next, made) = rendered(Some(Shed { mark: 12000, whole: 4, tokens: 2000 }), Edge::default(), &mut render).unwrap();
    assert!(made.is_some_and(|made| made.steps == 1 && made.to == sizes(1)) && next == Edge { steps: 1, print: 7, floor: sizes(1), whole: 2 });
    // Taken back to fewer steps after the edge than its shed left whole, the conversation is another one: forgotten.
    let mut render = |s: usize| -> Result<Rendered, String> { Ok((vec![0; 500 + 300 * s.min(1) + 700], vec![], Cut { steps: 2, print: 7, unseen: vec![], at: 0 })) };
    assert!(rendered(Some(Shed { mark: 12000, whole: 4, tokens: 2000 }), next, &mut render).unwrap().1 == Edge::default());
}

#[test]
fn a_shed_leaves_whole_what_the_bound_allows() {
    use super::super::{Edge, Shed};
    // The scripted session of `stale_parts_leave_at_the_mark`, with a bound under what two of its steps leave out of
    // their short form (some 1,900 tokens, a token being a byte; one step leaves 750 to 1,200): every shed leaves the
    // newest step whole and no other, and the edge holds through the requests after it, one step after it and more.
    let rule = Shed { mark: 30000, whole: 4, tokens: 1500 };
    for (format, (tok, vocab)) in [(Format::Qwen, bytes_and_tags())] {
        let none: Own = &mut |_: &[u32], _: &Message| None;
        let (mut edge, mut last, mut sheds) = (Edge::default(), vec![], 0);
        for steps in 1..=40 {
            let body = session(steps);
            let mut render = |short: usize| super::prompt(&tok, format, &body, &mut *none, short);
            let ((prompt, ..), next, made) = rendered(Some(rule), edge, &mut render).unwrap();
            match made {
                Some(made) => {
                    let two = render(steps - 2).unwrap().0.len() - render(steps).unwrap().0.len();
                    assert!(two > rule.tokens && next.steps == steps - 1 && next.whole == 1 && made.steps == next.steps - edge.steps, "{format:?}, step {steps}");
                    sheds += 1;
                }
                None => assert!(next == edge && prompt.starts_with(&last), "{format:?}, step {steps}: the edge holds, and the prompt's start is what the context holds"),
            }
            let t = crate::gguf::text(&vocab, &prompt);
            for i in 0..steps {
                assert_eq!(t.contains(&format!("Thought {i}:")), i >= next.steps, "{format:?}, step {i} of {steps}");
            }
            (edge, last) = (next, prompt);
        }
        assert!(sheds >= 2, "{format:?}: the mark is crossed twice within 40 steps");
    }
}

#[test]
fn short_forms() {
    use super::super::{pictures::{look, places}, shed::{argument_line, placed_line, result_line, short_result, shorten, shorten_as, PICTURE_GONE, PLACE}, Eyes};
    let (tok, vocab) = bytes_and_tags();
    let none: Own = &mut |_: &[u32], _: &Message| None;
    // A result: short ones as they are; of a long one the lines that end within its first 200 characters
    // and those that begin within its last 200, around the line that counts the rest.
    let lines: String = (0..100).map(|n| format!("row {n:03} ok\n")).collect(); // 100 lines of 11 characters
    assert_eq!(short_result(&lines[..800]), &lines[..800]);
    assert_eq!(short_result(&lines), format!("{}\n{}\n{}", &lines[..11 * 18 - 1], result_line(1100 - (11 * 18 - 1) - 11 * 18), &lines[1100 - 11 * 18..]));
    // One long line is cut inside the line, and never inside a character.
    let long = "é".repeat(900);
    assert_eq!(short_result(&long), format!("{}\n{}\n{}", "é".repeat(200), result_line(500), "é".repeat(200)));
    let ended = format!("{}\n", "x".repeat(900)); // the newline it ends with begins no line
    assert_eq!(short_result(&ended), format!("{}\n{}\n{}\n", "x".repeat(200), result_line(501), "x".repeat(199)));

    // A call: its short arguments stay, a long string among them is `PLACE`, in a list's items too, and the result
    // that answers the call begins with the line that says what it stands for; arguments that are no JSON object (a
    // call the reply's limit cut) leave the call its name, and its result has no such line.
    let message = |role, content: &str, calls: Vec<Call>| Message { role, content: content.into(), reasoning: "Hm.".into(), calls, pictures: vec![] };
    let edits = format!(r#"{{"file_path":"a.js","edits":[{{"old":"x = 1","new":"{}"}}],"limit":3}}"#, "y".repeat(401));
    let mut talk = vec![
        message(Role::User, &"Do it. ".repeat(200), vec![]),
        message(Role::Assistant, "On it.", vec![Call { name: "MultiEdit".into(), arguments: edits }, Call { name: "Write".into(), arguments: r#"{"path":"b.js","content":"half a fi"#.into() }]),
        message(Role::Tool, "done", vec![]),
        message(Role::Tool, &"z".repeat(801), vec![]),
        message(Role::Assistant, "And then?", vec![]),
    ];
    let cut = shorten(&mut talk, 1);
    assert_eq!(cut.steps, 2);
    assert_eq!(talk[0].content, "Do it. ".repeat(200));
    assert_eq!((talk[1].content.as_str(), talk[1].reasoning.as_str()), ("On it.", ""));
    assert_eq!(talk[1].calls[0].arguments, format!(r#"{{"file_path":"a.js","edits":[{{"old":"x = 1","new":{}}}],"limit":3}}"#, Json::from(PLACE)));
    assert_eq!((talk[1].calls[1].name.as_str(), talk[1].calls[1].arguments.as_str()), ("Write", "{}"));
    assert_eq!(talk[2].content, format!("{}\ndone", placed_line(&[("new".into(), 401)])));
    assert_eq!(talk[3].content, format!("{}\n{}\n{}", "z".repeat(200), result_line(401), "z".repeat(200)));
    assert_eq!((talk[4].content.as_str(), talk[4].reasoning.as_str()), ("And then?", "Hm."));
    // The lines are shorter than what they stand for, and say whose they are; the line of a result names each string.
    assert!(argument_line(400).len() < 400 && result_line(400).len() + 400 < 800 && argument_line(1).contains("server's note") && result_line(1).contains("server's note"));
    let two = placed_line(&[("old_string".into(), 1200), ("new_string".into(), 1300)]);
    assert!(two.starts_with("[The server's note: in the call above, … stands for the 1200 characters of `old_string` and the 1300 characters of `new_string`,") && two.len() < 400, "{two}");
    // With KEYHOLE_SHED_NOTE=0 the line is in the call, as it was, and the result has none.
    let mut old = vec![message(Role::User, "Do it.", vec![]), message(Role::Assistant, "", vec![Call { name: "Write".into(), arguments: format!(r#"{{"content":"{}"}}"#, "y".repeat(401)) }]), message(Role::Tool, "done", vec![])];
    shorten_as(&mut old, 1, true);
    assert_eq!((old[1].calls[0].arguments.clone(), old[2].content.as_str()), (object([("content", argument_line(401).into())]).to_string(), "done"));

    // A picture in an old result is a line, and no longer one of the prompt's pictures; one the person gave stays.
    const DOT: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
    let image = format!(r#"{{"type": "image", "source": {{"type": "base64", "media_type": "image/png", "data": "{DOT}"}}}}"#);
    let mut body = Json::parse(&format!(r#"{{"tools": [{{"name": "Read", "input_schema": {{}}}}],
        "messages": [{{"role": "user", "content": [{image}, {{"type": "text", "text": "What is this?"}}]}},
                     {{"role": "assistant", "content": [{{"type": "tool_use", "id": "t", "name": "Read", "input": {{"file_path": "shot.png"}}}}]}},
                     {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "t", "content": [{{"type": "text", "text": "shot.png:"}}, {image}]}}]}},
                     {{"role": "assistant", "content": [{{"type": "tool_use", "id": "u", "name": "Read", "input": {{"file_path": "shot.png"}}}}]}},
                     {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "u", "content": [{image}]}}]}}]}}"#)).unwrap();
    let eyes = Eyes::new(Default::default(), 1024);
    let looks = look(Some(&eyes), &mut body, &|| false).unwrap();
    let (ids, _, cut) = super::prompt(&tok, Format::Qwen, &body, &mut *none, 1).unwrap();
    assert_eq!((looks.len(), &cut.unseen[..]), (3, &[1][..]));
    let t = crate::gguf::text(&vocab, &ids);
    assert!(t.contains(&format!("<tool_response>\nshot.png:\n{PICTURE_GONE}\n</tool_response>")), "{t}");
    let seen: Vec<_> = looks.into_iter().enumerate().filter(|(k, _)| !cut.unseen.contains(k)).map(|(_, look)| look).collect();
    assert_eq!(places(&ids, tok.special("<|image_pad|>"), &seen).unwrap().len(), 2);

    // Through chat completions the same: a call's arguments are text there, a result a message of its own.
    let chat = Json::parse(&format!(r#"{{"messages": [{{"role": "user", "content": "Write it."}},
        {{"role": "assistant", "content": null, "reasoning_content": "A long file.", "tool_calls": [{{"id": "c", "type": "function", "function": {{"name": "Write", "arguments": {}}}}}]}},
        {{"role": "tool", "tool_call_id": "c", "content": "written"}},
        {{"role": "assistant", "content": "Done."}}, {{"role": "user", "content": "Thanks."}}]}}"#, Json::from(format!(r#"{{"path":"a.txt","content":"{}"}}"#, "w".repeat(500))))).unwrap();
    let (ids, _, cut) = super::super::prompt(&tok, Format::Qwen, &chat, &mut *none, 1).unwrap();
    let t = crate::gguf::text(&vocab, &ids);
    assert!(cut.steps == 2 && !t.contains("A long file.") && !t.contains("wwww") && t.contains("Done.") && t.contains("Thanks."));
    assert!(t.contains(&format!("<parameter=path>\na.txt\n</parameter>\n<parameter=content>\n{PLACE}\n</parameter>", )), "{t}");
    assert!(t.contains(&format!("<tool_response>\n{}\nwritten\n</tool_response>", placed_line(&[("content".into(), 500)]))), "{t}");
    assert_eq!(crate::gguf::text(&vocab, &ids[cut.at..]), "<|im_start|>assistant\n<think>\n\n</think>\n\nDone.<|im_end|>\n<|im_start|>user\nThanks.<|im_end|>\n<|im_start|>assistant\n<think>\n");
}

#[test]
fn a_call_that_holds_the_mark_is_known() {
    use super::super::shed::{argument_line, noted, placed_line, result_line, PLACE};
    // The note as the model wrote it as a command in a real session, its count made up: known, whole or cut.
    assert!(noted(&object([("command", argument_line(97).into()), ("description", "Syntax-check the two modules".into())]).to_string()));
    assert!(noted(r#"{"command": "[1725 characters of this argument are no longer shown. The call ran"#));
    // The mark a short call shows now, as a whole string; the line of a result, and a short step's line, anywhere.
    assert!(noted(&object([("content", PLACE.into())]).to_string()) && noted(&object([("command", format!(" {PLACE}\n").into())]).to_string()));
    assert!(noted(&object([("command", format!("python - <<'PY'\n{PLACE}\nPY").into())]).to_string()));
    assert!(noted(&object([("content", format!("first\n{}\nlast", result_line(300)).into())]).to_string()));
    assert!(noted(&object([("edits", Json::Array(vec![object([("new", placed_line(&[("x".into(), 500)]).into())])]))]).to_string()));
    assert_eq!(super::super::shed::mark(&object([("command", argument_line(97).into())]).to_string()), Some("the note a short call showed until 2026-12-04"));
    // A text that speaks of the notes, or holds an ellipsis among other text, is no mark.
    assert!(!noted(&object([("content", "A short step shows [N characters of this argument are no longer shown. ...] in a call.".into())]).to_string()));
    assert!(!noted(&object([("content", "A result begins [The server's note: in the call above, … stands for the N characters of ...].".into())]).to_string()));
    assert!(!noted(&object([("content", "Loading… done".into())]).to_string()) && !noted(r#"{"command":"ls -la"}"#) && !noted("{}"));
}

#[test]
fn a_short_step_is_never_the_models_own_tokens() {
    // The server remembers the turn the model wrote (its False, which the template writes false); whole, the
    // turn comes back as those tokens; short, it is the template's rendering of what is left of it, and the
    // step after it is the model's own if the context holds it there.
    let (tok, vocab) = bytes_and_tags();
    let schema = r#"{"type": "object", "properties": {"path": {"type": "string"}, "replace_all": {"type": "boolean"}}}"#;
    let body = |messages: &str| Json::parse(&format!(r#"{{"tools": [{{"name": "Edit", "input_schema": {schema}}}], "messages": [{{"role": "user", "content": "Fix it."}}{messages}]}}"#)).unwrap();
    let (first, declared) = prompt(&tok, Format::Qwen, &body(""), &mut |_: &[u32], _: &Message| None).unwrap();
    let wrote = "Let me fix it.\n</think>\n\n<tool_call>\n<function=Edit>\n<parameter=path>\na.txt\n</parameter>\n<parameter=replace_all>\nFalse\n</parameter>\n</function>\n</tool_call>";
    let (held, turns) = reply(&tok, &vocab, &declared, &first, wrote, true);
    let back = body(r#", {"role": "assistant", "content": [{"type": "thinking", "thinking": "Let me fix it.", "signature": "keyhole"}, {"type": "tool_use", "id": "toolu_1_0", "name": "Edit", "input": {"path": "a.txt", "replace_all": false}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1_0", "content": "done"}]}"#);
    let render = |short: usize| super::prompt(&tok, Format::Qwen, &back, &mut |before, m| own(&turns, &held, before, m), short).unwrap();
    let (whole, _, cut) = render(0);
    assert!(whole.starts_with(&held) && cut.at == 0 && cut.steps == 1);
    let (short, _, cut) = render(1);
    let t = crate::gguf::text(&vocab, &short);
    assert!(!short.starts_with(&held) && !t.contains("Let me fix it.") && t.contains("<parameter=replace_all>\nfalse\n") && cut.at == 0, "{t}");
}
