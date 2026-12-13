//! `chat`, a conversation from standard input, with what opens the model for it and for `serve` (`open_qwen`).

use keyhole_engine::server::conversation::{Event, Message, Role};
use keyhole_engine::qwen;
use keyhole_engine::qwen4::Qwen4;
use keyhole_engine::sampling::Sampler;
use keyhole_engine::server;
use keyhole_engine::tokenizer::Tokenizer;
use keyhole_engine::tiers::Trace;
use keyhole_engine::gguf;
use std::io;
use std::path::Path;
use std::time::Instant;

/// Qwen3.8-Flash-Next or Qwen4-35B-A3B for `serve` and `chat`, as qwen4.rs's commands open it, with --batch N
/// (prompts in pieces of at most N; default 1024: each position of it takes 0.57 MB of the experts' VRAM) and
/// --still.
pub fn open_qwen(model: &Path, warm: &Path, vram_gb: f64, ram_gb: f64, ctx: usize) -> io::Result<Qwen4> {
    let args: Vec<String> = std::env::args().collect();
    let batch = args.iter().position(|a| a == "--batch").map_or(1024, |i| args.get(i + 1).and_then(|v| v.parse().ok()).expect("--batch needs a number"));
    let t0 = Instant::now();
    // --head FILE [--draft K] [--sure P]: the head that drafts further tokens, and writing with it (qwen4.rs `write`).
    let (head, sure) = keyhole_engine::qwen4::head_flags(&args);
    let mut m = Qwen4::open_with(model, &Trace::read(warm)?, vram_gb * 1e9, (ram_gb * 1e9) as usize, ctx, batch, None, true, head.as_ref().map(|(file, draft, copied)| (file.as_path(), *draft, *copied)))?;
    m.sure = sure;
    m.still = args.iter().any(|a| a == "--still");
    if let Some(i) = args.iter().position(|a| a == "--moves") {
        m.moves = args.get(i + 1).and_then(|v| v.parse().ok()).expect("--moves needs a number"); // experts a written token moves into VRAM (qwen4.rs)
    }
    if let Some(i) = args.iter().position(|a| a == "--trades") {
        m.trades = args.get(i + 1).and_then(|v| v.parse().ok()).expect("--trades needs a number"); // a piece of fewer positions trades no experts (qwen4.rs)
    }
    if let Some(i) = args.iter().position(|a| a == "--post-read") {
        m.post_read = args[i + 1].parse().expect("--post-read needs a number"); // the hand-off from a long read to its reply (qwen4.rs; 0: none)
    }
    // Never waiting for the SSD while writing, with qwen4::command's flags (its module documentation).
    let never = args.iter().any(|a| a == "--no-wait");
    if never {
        let number = |name: &str, default: u32| args.iter().position(|a| a == name).map_or(default, |i| args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("{name} needs a number")));
        m.never_wait(number("--no-wait", 0) as usize, number("--wanted", 1) as usize)?;
        (m.stand, m.wait) = (number("--stand", m.stand), number("--wait-heaviest", m.wait));
        m.share = args.iter().position(|a| a == "--wait-share").map_or(0.0, |i| args.get(i + 1).and_then(|v| v.parse().ok()).expect("--wait-share needs a number"));
    }
    let (slots, locked) = m.ram();
    println!(
        "loaded in {:.1} s: {} experts in VRAM, room for {slots} in RAM{}{}",
        t0.elapsed().as_secs_f64(),
        m.in_vram,
        if locked { " (locked)" } else { " (NOT locked)" },
        if never { format!("; a reply never waits for the SSD but for a layer's {} heaviest missing experts", m.wait) } else { String::new() }
    );
    if let Some((budget, used)) = m.vram {
        println!("  VRAM: {:.2} GB used of a budget of {:.2} GB, keys and values for {} positions{}, batches of up to {}", used as f64 / 1e9, budget as f64 / 1e9, m.ctx, if m.kv8 { " in 8 bits" } else if m.kv16 { " in 16 bits" } else { "" }, m.batch_max);
    }
    if let Some(line) = m.leaving() {
        println!("{line}"); // the experts that share the keys' and values' buffers (qwen4.rs `make_room`)
    }
    if let Some(line) = m.lending() {
        println!("{line}"); // KEYHOLE_LEND: the batch's rows lend their idle part to experts (qwen4.rs `Lend`)
    }
    if m.draft > 0 {
        println!("  writing with the head: {}", m.drafting());
    }
    Ok(m)
}

/// A conversation with the model, line by line from standard input, in the file's own format (qwen.rs: Flash-Next's
/// template, or Qwen4-35B-A3B's, `server::Format::of`). The model sees the whole conversation so far: it is rendered
/// whole every turn, each answer as the tokens the model wrote (its text rendered again is not always those tokens,
/// and the whole conversation was then run again; `serve` does the same), so the context keeps every token and runs
/// only the new turn. `effort` is a word of `qwen::effort` (none given: the template's default; none: no reasoning).
/// Sampling not given is the model file's.
pub fn chat(model: &Path, warm: &Path, vram_gb: f64, ram_gb: f64, ctx: usize, effort: Option<&str>, limit: usize, show: bool, sampling: [Option<f64>; 3], seed: u64) -> io::Result<()> {
    use std::io::{BufRead, IsTerminal, Write};
    qwen::effort(effort).map_err(io::Error::other)?; // a word no template takes is refused before the load
    let g = gguf::read(model)?;
    let template = server::Format::of(&g).map_err(io::Error::other)?.template();
    let effort = qwen::effort_in(template, effort).map_err(io::Error::other)?;
    let tok = Tokenizer::new(&g);
    let (t, p, k) = server::sampling(&g);
    let mut sampler = Sampler::new(Some(sampling[0].unwrap_or(t)), Some(sampling[1].unwrap_or(p)), sampling[2].map_or(k, |k| (k >= 1.0).then_some(k as usize)), seed);
    let stops = [tok.special("<|im_end|>"), tok.special("<|endoftext|>")];
    let mut m = open_qwen(model, warm, vram_gb, ram_gb, ctx)?;
    m.sampled = (!sampler.greedy()).then_some(false); // no tools are declared: thinking and answers
    let (mut messages, mut held): (Vec<Message>, Vec<u32>) = (vec![], vec![]); // the conversation; the tokens the context holds
    let mut turns: Vec<(usize, usize)> = vec![]; // the model's turns: held[from..to], from the <|im_start|> of the prompt each answered
    let (stdin, interactive) = (io::stdin(), io::stdin().is_terminal());
    if interactive {
        println!("Type a message and press Enter. An empty line ends the chat; /reset starts a new conversation.");
    }
    let mut lines = stdin.lock().lines();
    loop {
        if interactive {
            print!("> ");
            io::stdout().flush()?;
        }
        let Some(line) = lines.next() else { break };
        let line = line?;
        let line = line.trim_end_matches(['\r', '\n']);
        if !interactive {
            println!("> {line}");
        }
        match line.trim() {
            "" => break,
            "/reset" => {
                (messages.clear(), held.clear(), turns.clear());
                m.restart()?;
                println!("(new conversation)");
                continue;
            }
            _ => {}
        }
        messages.push(Message { role: Role::User, content: line.to_string(), reasoning: String::new(), calls: vec![], pictures: vec![] });
        let own = &mut |before: &[u32], _: &Message| turns.iter().find(|t| t.0 == before.len() && held.starts_with(before)).map(|t| held[t.0..t.1].to_vec());
        let prompt = qwen::render(&tok, template, &messages, &[], effort, own).map_err(io::Error::other)?;
        if prompt.len() >= ctx {
            messages.pop();
            println!("(the conversation no longer fits a context of {ctx} tokens: /reset, or --ctx)");
            continue;
        }
        let same = m.rewind(held.iter().zip(&prompt).take_while(|(a, b)| a == b).count().min(prompt.len() - 1));
        held.truncate(same);
        turns.retain(|t| t.1 <= same); // a turn the context no longer holds whole is rendered from its text
        held.extend(&prompt[same..]);
        let from = prompt.iter().rposition(|&t| t == tok.special("<|im_start|>")).expect("the prompt ends with the assistant's turn");
        let t0 = Instant::now();
        let mut next = sampler.pick(&m.batch(&prompt[same..], false)?);
        let prompt_s = t0.elapsed().as_secs_f64();

        // The reply, token by token, until <|im_end|>, --tokens or the end of the context.
        let t0 = Instant::now();
        let (mut reader, mut answer) = (qwen::Reader::new(&tok, &[], &prompt), Message { role: Role::Assistant, content: String::new(), reasoning: String::new(), calls: vec![], pictures: vec![] });
        let (mut written, mut shown) = (0, None);
        let room = limit.min(ctx - held.len());
        // What the token `next` says, the `written`-th of the reply and not yet run; how the
        // reply ends there, or None: the token is then run.
        let mut said = |next: u32, written: usize, answer: &mut Message| -> Option<&'static str> {
            let stop = stops.contains(&next);
            if !stop && written == room {
                return Some(if written == limit { "stopped by --tokens" } else { "stopped by the context" });
            }
            for e in reader.push(next, &gguf::bytes(&g.tokens, &[next]), stop) {
                let (text, kind) = match e {
                    Event::Reasoning(t) => (t, "reasoning"),
                    Event::Content(t) => (t, "answer"),
                    _ => continue, // no tools are declared
                };
                if kind == "answer" || show {
                    if show && shown != Some(kind) {
                        print!("{}--- {kind} ---\n", if shown.is_some() { "\n" } else { "" });
                        shown = Some(kind);
                    }
                    print!("{text}");
                    let _ = io::stdout().flush();
                }
                if kind == "answer" { &mut answer.content } else { &mut answer.reasoning }.push_str(&text);
            }
            stop.then_some("finished")
        };
        // Each token is said, then run: a step, or with the head a pass (`Qwen4::write`), which
        // runs the tokens picked after it too while they are the head's drafts.
        let mut ended = said(next, written, &mut answer);
        while ended.is_none() {
            m.draws = sampler.draws(); // the pass's guess of the next token is then the draw (`Qwen4::draws`)
            m.write(next, &mut |logits, decided| {
                held.push(next);
                written += 1;
                next = sampler.pick(logits); // its number taken where the pass decides the token (`Qwen4::write`)
                next = decided.unwrap_or(next);
                ended = said(next, written, &mut answer);
                (next, ended.is_none())
            })?;
        }
        let ended = ended.expect("the reply ended");
        println!();
        let reply_s = t0.elapsed().as_secs_f64();
        eprintln!(
            "prompt {} tokens run ({same} kept) in {prompt_s:.2} s = {:.1} tok/s; reply {written} tokens in {reply_s:.2} s = {:.1} tok/s ({} characters of reasoning, {} of answer), {ended}",
            prompt.len() - same,
            (prompt.len() - same) as f64 / prompt_s,
            written as f64 / reply_s,
            answer.reasoning.chars().count(),
            answer.content.chars().count()
        );
        messages.push(answer);
        turns.push((from, held.len()));
    }
    Ok(())
}
