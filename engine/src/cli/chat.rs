//! `chat`, a conversation from standard input, with what opens the model for it and for `serve` (`open_qwen`).

use keyhole_engine::server::conversation::{Event, Message, Role};
use keyhole_engine::qwen;
use keyhole_engine::qwen4::Qwen4;
use keyhole_engine::sampling::Sampler;
use keyhole_engine::server;
use keyhole_engine::tokenizer::Tokenizer;
use keyhole_engine::tiers::Trace;
use keyhole_engine::gguf;
use super::flags::{count, flag};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// What `open_qwen` takes from the command line beside the model and its sizes: --batch N (prompts in pieces of at most N;
/// default 1024: each position of it takes 0.57 MB of the experts' VRAM), --still, --moves N, --trades N, the head's
/// (--head, --mtp, --no-mtp, --draft, --sure: qwen4.rs `head_choice`), and never waiting for the SSD (--no-wait K, --wanted
/// W, --stand S, --wait-heaviest H, --wait-share F: qwen4::command's flags, its module documentation). Each is read and
/// checked by `read`, before anything loads.
pub struct Loading {
    pub(super) batch: usize,
    pub(super) head: (Option<(PathBuf, usize, usize)>, f64),
    pub(super) still: bool,
    pub(super) moves: Option<usize>,
    pub(super) trades: Option<usize>,
    pub(super) never: Option<(usize, Option<u32>, Option<u32>, f32)>, // wanted, stand, wait, share
}

impl Loading {
    pub fn read(args: &[String], model: &Path) -> io::Result<Loading> {
        let mut loading = Loading::flags(args)?;
        loading.head = keyhole_engine::qwen4::head_choice(args, model)?; // --head FILE [--draft K] [--sure P]: the head that drafts further tokens (qwen4.rs `write`)
        Ok(loading)
    }

    /// `read` but the head's file, which is not chosen (`engine inspect` says which it would be, mtp.rs `resolve`): its
    /// flags' values are checked all the same.
    pub fn flags(args: &[String]) -> io::Result<Loading> {
        let head = keyhole_engine::qwen4::head_flags(args)?;
        let number = |name: &str| count(args, name, 0, 0, u32::MAX as usize).map(|n| args.iter().any(|a| a == name).then_some(n as u32));
        let (stand, wait, wanted) = (number("--stand")?, number("--wait-heaviest")?, number("--wanted")?);
        let share = flag(args, "--wait-share", 0.0)?;
        // Reading ahead within a token is not built (`Qwen4::never_wait`): --no-wait takes 0 alone.
        let never = match args.iter().any(|a| a == "--no-wait") {
            true if count(args, "--no-wait", 0, 0, u32::MAX as usize)? != 0 => return Err(io::Error::new(io::ErrorKind::InvalidInput, "--no-wait takes 0: reading ahead within a token is not built")),
            true => Some((wanted.unwrap_or(1) as usize, stand, wait, share as f32)),
            false => None,
        };
        let some = |name: &str| -> io::Result<Option<usize>> { Ok(args.iter().any(|a| a == name).then_some(count(args, name, 0, 0, usize::MAX)?)) };
        Ok(Loading {
            batch: count(args, "--batch", 1024, 0, usize::MAX)?,
            head,
            still: args.iter().any(|a| a == "--still"),
            moves: some("--moves")?,   // experts a written token moves into VRAM (qwen4.rs)
            trades: some("--trades")?, // a piece of fewer positions trades no experts (qwen4.rs)
            never,
        })
    }
}

/// What a start of `serve` or `chat` checks before the model loads, from the files' headers, that the load would find
/// only after it: the vocabulary and pre-tokenizer (tokenizer.rs `check`), the special tokens the chat format writes and
/// reads (server::Format::check; with `pictures`, a picture's too), and that the warm-up trace `warm` is of this model.
/// Gives the trace.
pub fn before_load(model: &Path, g: &gguf::Gguf, format: server::Format, warm: &Path, pictures: bool) -> io::Result<Trace> {
    let named = |e: String| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {e}", model.display()));
    keyhole_engine::tokenizer::check(g).map_err(named)?;
    format.check(g, pictures).map_err(named)?;
    let trace = Trace::read(warm)?;
    if let Some(shape) = keyhole_engine::qwen4::shape::Shape::of(g) {
        shape.takes(&trace).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("{}: {e}", warm.display())))?;
    }
    Ok(trace)
}

/// Qwen3.8-Flash-Next or Qwen4-35B-A3B for `serve` and `chat`, as qwen4.rs's commands open it, with what `loading` read of
/// the command line.
pub fn open_qwen(model: &Path, warm: &Trace, vram_gb: f64, ram_gb: f64, ctx: usize, loading: Loading) -> io::Result<Qwen4> {
    let t0 = Instant::now();
    let (head, sure) = loading.head;
    let mut m = Qwen4::open_with(model, warm, vram_gb * 1e9, (ram_gb * 1e9) as usize, ctx, loading.batch, None, true, head.as_ref().map(|(file, draft, copied)| (file.as_path(), *draft, *copied)))?;
    m.sure = sure;
    m.still = loading.still;
    if let Some(moves) = loading.moves {
        m.moves = moves;
    }
    if let Some(trades) = loading.trades {
        m.trades = trades;
    }
    // Never waiting for the SSD while writing, with qwen4::command's flags (its module documentation).
    let never = loading.never.is_some();
    if let Some((wanted, stand, wait, share)) = loading.never {
        m.never_wait(0, wanted)?;
        (m.stand, m.wait) = (stand.unwrap_or(m.stand), wait.unwrap_or(m.wait));
        m.share = share;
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
        println!("  VRAM: {:.2} GB used of a budget of {:.2} GB, keys and values for {} positions{}, batches of up to {}", used as f64 / 1e9, budget as f64 / 1e9, m.ctx, if m.kv16 { " in 16 bits" } else { "" }, m.batch_max);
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
    // RAM's other experts, read behind the load and not waited for (qwen4/room.rs `ram_fill`).
    let filling = m.ram_fill()?;
    if filling > 0 {
        println!("  RAM's other {filling} experts are on their way from the drive, behind the load (KEYHOLE_RAM_FILL)");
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
    let args: Vec<String> = std::env::args().collect();
    let loading = Loading::read(&args, model)?; // every flag of the load's, checked before it
    let g = gguf::read(model)?;
    let format = server::Format::of(&g).map_err(|e| io::Error::other(format!("{}: {e}", model.display())))?;
    let warm = before_load(model, &g, format, warm, false)?;
    let template = format.template();
    let effort = qwen::effort_in(template, effort).map_err(io::Error::other)?;
    let tok = Tokenizer::new(&g);
    let (t, p, k) = server::sampling(&g);
    let mut sampler = Sampler::new(Some(sampling[0].unwrap_or(t)), Some(sampling[1].unwrap_or(p)), sampling[2].map_or(k, |k| (k >= 1.0).then_some(k as usize)), seed);
    let stops = [tok.special("<|im_end|>"), tok.special("<|endoftext|>")];
    let mut m = open_qwen(model, &warm, vram_gb, ram_gb, ctx, loading)?;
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
            m.write(next, &mut |row, decided| {
                held.push(next);
                written += 1;
                next = sampler.pick_row(row).0; // its number taken where the pass decides the token (`Qwen4::write`)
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
