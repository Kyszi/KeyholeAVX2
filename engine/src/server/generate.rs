//! A reply written, for every API (`Server::generate`), and the chat-completions API's handler.

use super::conversation::{Call, Event};
use super::http::{alive, error, event, gone, now, reply, Outbox, PING};
use super::repeats::{markup, Repeats, Turn, LOOP_REPLY, LOOP_THINKING};
use super::request::{closing, ending, feed, prompt, system_end, think_cap, unrendered, Refused, Request};
use super::shed::{mark, noted, Made, HELD, HELD_LINE};
use super::{call_id, Api, Server};
use crate::gguf;
use crate::json::{object, Json};
use crate::qwen;
use crate::qwen4::Stay;
use std::io::{self, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// What a reply has said so far.
#[derive(Clone, Default)]
pub(super) struct Answer {
    pub(super) reasoning: String,
    pub(super) content: String,
    pub(super) calls: Vec<Call>,
}

/// A call's arguments of up to this many characters are held back until the turn ends (`Guard`): a command, a path,
/// a short edit, and the start of a longer call, where the server's note shows when the model copies it (some 330
/// characters; the copies seen were a whole command). A longer call (a file's text) goes out as it is written from
/// there on, but for its newest piece. It was 2,048 until a page showed a file's first 2,048 characters only at once,
/// halfway through the call; a note further on is still never run (the call then goes out without its end).
const HOLD: usize = 512;

/// A read is cut for a checkpoint that stays only where that saves a later read more than the cut costs this one:
/// a piece of 13 tokens took 0.15 s on an RX 9070 XT, as long as 150 to 200 tokens of a longer piece.
const START_LEAST: usize = 256;
const BRANCH_LEAST: usize = 512;

/// How many times a reply is written on after a call the guard held back (`Server::generate`).
const TRIES: usize = 2;

/// The pieces of a reply on their way to the client. From a call's start on they are held back, while the call is
/// short and until the turn ends, so that a call that holds what a short step shows in place of a text (`noted`) is
/// never sent: a client would run it. A call alone in what is held that passes `HOLD` characters, with no such thing
/// in them yet, goes out as it is written but for its newest piece, which is held until the turn ends: a call that
/// holds the note further on is then sent without its end, and no client runs arguments that are no JSON.
/// Only a server that sheds (`serve --shed`) renders those short steps, so only there does the guard hold anything
/// back (`off`): elsewhere no prompt holds the marks a call could copy, and every piece goes out as it is written. Held
/// back, a reply's first short call (a command, an edit) kept every piece after it, the next files' text among them,
/// from the client until the turn ended.
#[derive(Default)]
struct Guard {
    held: Vec<(Event, usize)>, // the pieces held back, each with the number of calls the reply had begun at it
    calls: usize,              // the calls begun in this reply, in every attempt: they name the calls the client sees
    flowing: bool,             // the newest call goes out as it is written
    off: bool,                 // nothing held back: the server sheds nothing (`Server::shed` is None)
}

impl Guard {
    /// What goes out now with `piece`, in order, each with the number of calls begun at it; `arguments`: the newest
    /// call's arguments so far, if the piece is of a call.
    fn pass(&mut self, piece: Event, arguments: Option<&str>) -> Vec<(Event, usize)> {
        if let Event::Call(_) = piece {
            (self.calls, self.flowing) = (self.calls + 1, false);
        }
        let n = self.calls;
        if self.off || (self.held.is_empty() && arguments.is_none()) {
            return vec![(piece, n)];
        }
        self.held.push((piece, n));
        let alone = self.held.iter().all(|(e, k)| *k == n && matches!(e, Event::Call(_) | Event::Arguments(_)));
        match arguments {
            Some(a) if alone && (self.flowing || (a.len() > HOLD && !noted(a))) => {
                self.flowing = true;
                let newest = self.held.pop().expect("held");
                std::mem::replace(&mut self.held, vec![newest])
            }
            _ => vec![],
        }
    }
}

/// A reply, written.
pub(super) struct Reply {
    pub(super) answer: Answer,
    pub(super) finish: &'static str, // "stop", "tool_calls", "length", or "gone" if the client went away
    pub(super) kept: usize,          // the prompt's tokens the context held already
    pub(super) written: usize,       // the reply's tokens, but for the one that ended its turn
}

impl Server {
    /// Runs what the context does not hold yet of the prompt of `r`, then writes the reply token by token,
    /// for every API. Each piece of it goes to `say` as it goes out (`Guard`: a call's pieces at its end, or
    /// the turn's), with the number of calls the reply had begun at it, which names the call a piece is of;
    /// and None goes to it after each piece of the prompt and before each pass of the model that writes tokens: what the
    /// pieces since say goes out then, in one write, or where there are none, now and then, a word to a waiting client
    /// that the reply goes on. `say` returns whether the client is still there. `id` names the request in the log.
    ///
    /// A call that holds what a short step of the history shows in place of a text (`shed::noted`: the server's
    /// note, or `PLACE`) is never sent: the model copied the note into new commands (results/client.md, "The
    /// server's note in a new call"). For Qwen, when the turn ends with such a call, the server ends the turn,
    /// answers it with a short result of its own (`HELD`) and the model writes on in a new turn, up to `TRIES`
    /// times; the client sees only what follows. Else, and after the last try, the reply ends without the call,
    /// with a line that says so (`HELD_LINE`).
    pub(super) fn generate(&mut self, s: &TcpStream, r: Request, id: &str, say: &mut dyn FnMut(Option<&Event>, usize) -> bool) -> io::Result<Reply> {
        let Request { prompt, pictures, marks, tools, mut sampler, limit, no_tools, restart, at, made, edge: shed_edge, asked, .. } = r;
        // The request is served from here: the server remembers how far its conversation is shed. Not before: a request
        // refused for its pictures, or whose client went before its stream began, would else leave a shed remembered
        // that no reply reported (`keyhole_shed`), and the same request sent again would be rendered short without it.
        self.edge = shed_edge;
        let ctx = self.m.ctx;
        // Thinking up to half of the reply's room (`think_cap`): a client that leaves little (Claude Code asks for less
        // as the context fills, down to 3,000 tokens) would else get a reply that thinks to its end and has no room
        // left to act. For measuring (the module's documentation): another cap, another close.
        let think = think_cap(limit, ctx.saturating_sub(prompt.len()), std::env::var("KEYHOLE_THINK").ok().and_then(|v| v.parse().ok()));
        let close = std::env::var("KEYHOLE_THINK_CLOSE").unwrap_or_else(|_| qwen::CLOSE.into());
        let t0 = Instant::now();
        let restarted = if restart && self.m.no_wait {
            (self.held.clear(), self.pictured.clear());
            format!("; restarted first, {} experts read back in {:.2} s", self.m.restart()?, t0.elapsed().as_secs_f64())
        } else {
            String::new()
        };
        // Where the prompt leaves the conversations the server holds, the parked ones too (`Stay::Branch`, below).
        let shared = self.shared(&prompt, &marks);
        // KEYHOLE_PARK (park.rs): a parked conversation that holds more of this prompt is taken back, or the context
        // is parked where the prompt throws much of it away.
        if let Some(line) = self.switch(&prompt, &marks)? {
            eprintln!("{id}: {line}");
        }
        // Keep what the context holds of this prompt; run the rest.
        let kept = self.kept(&prompt, &marks);
        self.turns.retain(|t| t.to <= kept); // in the prompt as the context holds them, run again or not
        if kept < self.held.len() {
            // Where this prompt leaves the context: for Qwen, the reason it is run from a checkpoint before. The
            // words around that place only with KEYHOLE_TEXT set, as the lab's scripted sessions do: the log of a
            // session holds counts and seconds, never what was said.
            let around = |t: &[u32]| format!("{:?}", gguf::text(&self.vocab, &t[kept.saturating_sub(4)..(kept + 6).min(t.len())]));
            let words = if std::env::var_os("KEYHOLE_TEXT").is_some() { format!(": held {}, sent {}", around(&self.held), around(&prompt)) } else { String::new() };
            eprintln!("{id}: the prompt differs from the context at token {kept} of {}{words}", self.held.len());
        }
        let same = self.m.rewind(kept);
        self.held.truncate(same);
        // The pictures that start before where the context now ends are the prompt's own (`kept`), and one
        // that the end cuts goes on from there with its own rows: the model files everything by place.
        self.pictured.retain(|p| p.0 < same);
        self.m.see(pictures);
        let (mut answer, mut written, mut alive) = (Answer::default(), 0, true);
        let t0 = Instant::now();
        self.moments.read = Some(t0);
        // Lines that begin with "now" say what the server is doing while it does it, for the
        // app (app/host/status.mjs): counts and seconds only. A request's one line of record follows at its end.
        let fresh = prompt.len() - same;
        eprintln!("now {id}: reading {fresh} of {} prompt tokens", prompt.len());
        if let Some((t, p, k)) = asked {
            eprintln!("  {id}: it asked for temperature {t}, top_p {p}, top_k {k:?}: drawn at the model's own (KEYHOLE_SAMPLING=model)");
        }
        // Where the first step left whole begins, if what is read passes it: a piece ends there and the engine
        // keeps the place, from which the next shed is read (the module's documentation).
        let edge = if std::env::var("KEYHOLE_SHED_PIN").is_ok_and(|v| v == "0") { 0 } else { at.saturating_sub(same) };
        // Where the system text and the tools end, if what is read passes it: a piece ends there too, and the
        // place is kept for every later prompt that starts so (the module's documentation).
        let start = system_end(&prompt, &self.vocab, self.tok.special("<|im_start|>"));
        let start = if start < START_LEAST { 0 } else { start };
        if start > same {
            eprintln!("{id}: the system text and the tools end at token {start}, where a checkpoint stays for the conversations that start so");
        }
        // Where this prompt leaves a conversation held, if the read begins well before: a program that sends one long
        // head with many endings (a template's rules, then a case) has no checkpoint there, and read the head again
        // with every request (198,876 of 688,510 tokens read in 70 minutes of one). One stays there for the next.
        let branch = if shared >= same + BRANCH_LEAST && shared != start && shared != at { shared - same } else { 0 };
        if branch > 0 {
            eprintln!("{id}: a conversation held shares the first {shared} tokens, where a checkpoint stays for the next that does");
        }
        // A client that has gone while the prompt is read (a stop, or its end) ends the read after the piece that runs:
        // the next request waited for the rest before (a stopped conversation's 170,832 tokens held a new one's first
        // reply for 3 minutes), and a later request of the same conversation goes on from what the context keeps.
        let (run, logits) = feed(&mut self.m, &prompt[same..], [(start.saturating_sub(same), Stay::Start), (edge, Stay::Edge), (branch, Stay::Branch)], &mut |done| {
            eprintln!("now {id}: read {done} of {fresh} in {:.1} s", t0.elapsed().as_secs_f64());
            say(None, 0) && !gone(s)
        })?;
        if run < fresh {
            self.held.extend(&prompt[same..same + run]);
            self.pictured = marks.into_iter().filter(|p| p.0 < same + run).collect(); // one the end cuts goes on from there, as above
            let read_s = t0.elapsed().as_secs_f64();
            eprintln!(
                "{id}: {} prompt tokens, {same} kept, {run} run in {read_s:.2} s = {:.1} tok/s; 0 written in 0.00 s = 0.0 tok/s; the client went away while the prompt was read: the context keeps its first {} tokens{restarted}",
                prompt.len(),
                run as f64 / read_s,
                same + run
            );
            return Ok(Reply { answer: Answer::default(), finish: "gone", kept: same, written: 0 });
        }
        if let Some(Made { steps, from, to }) = made {
            eprintln!("{id}: shed {steps} steps of the history: the prompt {from} tokens to {to}; it leaves the context at token {kept}, and {fresh} are read again from token {same} in {:.2} s", t0.elapsed().as_secs_f64());
        }
        // How often the token written is the most likely one, by kind: what a head that drafts the most likely
        // tokens could have accepted at this sampling. Said in the log after the request's line of record.
        let most_likely = |logits: &[f32]| crate::sampling::most_likely(logits).0;
        let mut next = sampler.pick(&logits);
        let (mut first, mut kind, mut likely) = (most_likely(&logits) == next, 0, [[0usize; 2]; 3]); // kinds: thinking, answers, calls
        self.held.extend(&prompt[same..]);
        self.pictured = marks;
        let prompt_s = t0.elapsed().as_secs_f64();
        self.moments.first = Some(Instant::now());

        // The reply, token by token, until the model ends its turn (<|im_end|>), the limit, the end of the
        // context, or the client's leaving.
        let stops = self.format.stops(&self.tok);
        let mut reader = qwen::Reader::new(&self.tok, &tools, &prompt);
        let mut room = limit.min(ctx - self.held.len());
        // The guard against a reply that only repeats itself (the module's documentation), unless turned off.
        let looping = || (!std::env::var("KEYHOLE_LOOP_GUARD").is_ok_and(|v| v == "0")).then(Repeats::new);
        let mut repeats = looping();
        let t1 = Instant::now();
        let mut told = t1; // when a "now" line last said how far the reply is: twice a second, the app's panels' pace
        let (vocab, tok) = (&self.vocab, &self.tok);
        let mut guard = Guard { off: self.shed.is_none(), ..Guard::default() };
        // Each token is said, then run: by a step, or with the head by a pass (`Qwen4::write`),
        // which runs the tokens picked after it too while they are the ones the head drafted,
        // and asks for each in turn as a step's caller would. A pass counts by the kind of
        // token it began with. `spent`: the seconds of the passes by kind, each pass's time shared out
        // evenly among the tokens it wrote by the kind of each (a pass that closes the thinking and
        // begins the answer counts for both), for the app's speeds of thinking, answers and calls.
        let mut passes = [[0usize; 2]; 3];
        let mut spent = [0f64; 3];
        let greedy = sampler.greedy();
        // The turns the model writes: one, or more if the guard held back a call (`TRIES`). `tries`: the turns
        // written on so far; `begun`: the answer's calls when this turn began; `text_at`: its text at the turn's
        // first call, from which on nothing went out while the call was held.
        let (mut tries, mut begun) = (0, 0);
        let finish = loop {
            let mut text_at = None;
            // What the token `next` says, the `written`-th of the reply and not yet run: its pieces
            // go into the answer and through the guard to the client. Returns how the reply ends there, or None: the
            // token is then run, and the reply goes on. At the thinking's cap the tokens that close
            // it go into `forced`, to be written next in place of the model's picks; so do the tokens
            // that end a call the limit would cut, the last of which ends the turn.
            let mut said = |say: &mut dyn FnMut(Option<&Event>, usize) -> bool, next: u32, written: usize, answer: &mut Answer, kind: &mut usize, alive: &mut bool, forced: &mut Vec<u32>| -> Option<&'static str> {
                let stop = stops.contains(&next);
                // A reply that only repeats itself ends here as at the limit, and `next` is not written.
                let looped = if stop || written == room { None } else { repeats.as_ref().and_then(|r| r.looped(LOOP_REPLY)) };
                if let Some((period, n)) = looped {
                    eprintln!("{id}: the reply repeats itself, {n} tokens each the token {period} before, and the server ends it at {written} tokens as at its limit");
                }
                // At the limit no token comes to tell what the reader holds back: it goes out as text, and a call that
                // is open stays as it is, unclosed (`qwen::Reader::rest`).
                let length = !stop && (written == room || looped.is_some());
                let pieces = if length { reader.rest() } else { reader.push(next, &gguf::bytes(vocab, &[next]), stop) };
                for piece in pieces {
                    match &piece {
                        Event::Reasoning(t) => answer.reasoning += t,
                        Event::Content(t) => answer.content += t,
                        Event::Call(_) if no_tools => return Some("stop"), // asked for no calls: the reply ends where one would begin
                        Event::Call(function) => {
                            text_at.get_or_insert(answer.content.len());
                            answer.calls.push(Call { name: function.clone(), arguments: String::new() });
                        }
                        Event::Arguments(t) => answer.calls.last_mut().expect("arguments follow a call").arguments += t,
                    }
                    *kind = match &piece {
                        Event::Reasoning(_) => 0,
                        Event::Content(_) => 1,
                        Event::Call(_) | Event::Arguments(_) => 2,
                    };
                    let arguments = (*kind == 2).then(|| answer.calls.last().map_or("", |c| c.arguments.as_str()));
                    for (piece, n) in guard.pass(piece, arguments) {
                        *alive = *alive && say(Some(&piece), n);
                    }
                }
                if length {
                    return Some("length");
                }
                if stop {
                    return Some(if answer.calls.is_empty() { "stop" } else { "tool_calls" });
                }
                if let Some(r) = repeats.as_mut() {
                    r.push(next); // it is written
                }
                if forced.is_empty() {
                    *forced = closing(tok, vocab, &reader, written + 1, think, next, &close);
                    if !forced.is_empty() {
                        eprintln!("{id}: the thinking reached its cap at {} tokens, and the server closes it", written + 1);
                    }
                }
                // Thinking that only repeats itself is closed as at its cap (a cap of 0: wherever the reader is in it).
                if let (true, Some((period, n))) = (forced.is_empty(), repeats.as_ref().and_then(|r| r.looped(LOOP_THINKING))) {
                    *forced = closing(tok, vocab, &reader, written + 1, 0, next, &close);
                    if !forced.is_empty() {
                        eprintln!("{id}: the thinking repeats itself, {n} tokens each the token {period} before, and the server closes it at {} tokens as at its cap", written + 1);
                    }
                }
                if forced.is_empty() {
                    *forced = ending(tok, &reader, written + 1, room);
                    if !forced.is_empty() {
                        eprintln!("{id}: the limit would cut a call after {} tokens, and the server ends the call as one cut short", written + 1);
                    }
                }
                (!*alive).then_some("gone")
            };
            let mut forced = vec![];
            let mut finish = said(say, next, written, &mut answer, &mut kind, &mut alive, &mut forced);
            while finish.is_none() {
                // What the tokens said goes out before each pass, in one write, and there the client is looked for.
                alive = alive && say(None, 0) && !gone(s);
                if !alive {
                    finish = Some("gone");
                    break;
                }
                let (began, before, at, mut these) = (kind, written, Instant::now(), [0usize; 3]);
                self.m.sampled = (!greedy).then_some(began == 2); // how sure the head must be follows what is drawn
                // The draws ahead, where every token of the pass is drawn (none is forced): the
                // pass's guess of the next one is then the draw itself (`Qwen4::draws`).
                self.m.draws = if forced.is_empty() { sampler.draws() } else { None };
                let mut followed = false; // a forced token written in this pass
                self.m.write(next, &mut |row, decided| {
                    self.held.push(next);
                    written += 1;
                    likely[kind][0] += 1;
                    likely[kind][1] += first as usize;
                    these[kind] += 1;
                    if told.elapsed() >= Duration::from_millis(500) {
                        eprintln!("now {id}: written {written} in {:.2} s", t1.elapsed().as_secs_f64());
                        told = Instant::now();
                    }
                    let best;
                    let drawn = forced.is_empty();
                    (next, best) = if drawn { sampler.pick_row(row) } else { (forced.remove(0), row.most_likely()) };
                    // A token the pass decides (KEYHOLE_REJECT: `Qwen4::write`), the draw's number taken all the same;
                    // not past a forced token of the pass, which takes no number: the rule's own numbers, counted by
                    // the pass's positions from its start, would then be those of the next pass's first positions,
                    // which would use them again. Its drafts there are checked by the draw, as without the switch.
                    followed |= !drawn;
                    next = decided.filter(|_| !followed).unwrap_or(next);
                    first = best == next;
                    finish = said(say, next, written, &mut answer, &mut kind, &mut alive, &mut forced);
                    (next, finish.is_none())
                })?;
                passes[began] = [passes[began][0] + 1, passes[began][1] + written - before];
                let each = at.elapsed().as_secs_f64() / these.iter().sum::<usize>().max(1) as f64;
                for (s, n) in spent.iter_mut().zip(these) {
                    *s += each * n as f64;
                }
            }
            let finish = finish.expect("the reply ended");
            // Where the guard held nothing back, every call has gone out already.
            let marks: Vec<&str> = answer.calls[begun..].iter().filter_map(|c| mark(&c.arguments)).filter(|_| !guard.off).collect();
            let held = marks.len();
            if finish == "gone" || held == 0 {
                for (piece, n) in std::mem::take(&mut guard.held) {
                    alive = alive && say(Some(&piece), n);
                }
                break finish;
            }
            // A call holds the server's mark for a text: nothing of this turn from its first call on goes out.
            (guard.held, guard.flowing) = (vec![], false);
            answer.calls.truncate(begun);
            answer.content.truncate(text_at.unwrap_or(answer.content.len()));
            let inject = tok.encode(&format!("<|im_end|>\n<|im_start|>user\n<tool_response>\n{HELD}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
            let again = finish == "tool_calls" && tries < TRIES && self.held.len() + inject.len() + 256 < ctx && written + 256 < limit;
            eprintln!(
                "{id}: {held} of the turn's calls held the server's mark for a shortened text in place of their own ({}), and nothing of them was sent; {}",
                marks.join(", "),
                if again { format!("the model writes on after the server's answer (turn {} of {})", tries + 2, TRIES + 1) } else { "the reply ends with a line that says so".into() }
            );
            if !again {
                let line = Event::Content(HELD_LINE.into());
                answer.content += HELD_LINE;
                say(Some(&line), guard.calls);
                break if finish == "length" { "length" } else if answer.calls.is_empty() { "stop" } else { finish };
            }
            // The model's turn ends where it ended it, the server's answer follows, and a new turn begins after it,
            // its thinking closed: the call the model meant is the next thing it writes.
            tries += 1;
            let (_, logits) = feed(&mut self.m, &inject, [(0, Stay::Start), (0, Stay::Edge), (0, Stay::Branch)], &mut |_| true)?;
            self.held.extend(&inject);
            next = sampler.pick(&logits);
            first = most_likely(&logits) == next;
            reader = qwen::Reader::new(tok, &tools, &self.held);
            repeats = looping();
            room = written + (limit - written).min(ctx - self.held.len());
            begun = answer.calls.len();
        };
        let reply_s = t1.elapsed().as_secs_f64();
        self.moments.last = Some(Instant::now());
        let marked = markup(&answer, &tools, &reader.markup());
        // A turn the model wrote on after a call held back is not remembered: the context holds the server's answer
        // and the call held back, which the client's next request has not, and from there it is read again.
        if tries == 0 {
            let from = prompt.iter().rposition(|&t| t == self.tok.special("<|im_start|>")).expect("the prompt ends with the assistant's turn");
            self.turns.push(Turn { from, to: self.held.len(), said: answer.clone(), tools });
        }
        eprintln!(
            "{id}: {} prompt tokens, {same} kept, {} run in {prompt_s:.2} s = {:.1} tok/s; {written} written in {reply_s:.2} s = {:.1} tok/s; {}{restarted}",
            prompt.len(),
            prompt.len() - same,
            (prompt.len() - same) as f64 / prompt_s,
            written as f64 / reply_s,
            if finish == "gone" { "the client went away".to_string() } else { format!("finish_reason {finish}") }
        );
        if written > 0 {
            let [thinking, answers, calls] = likely.map(|[tokens, first]| format!("{first} of {tokens}"));
            eprintln!("  {id}: the most likely token was the one written at {thinking} tokens of thinking, {answers} of answers, {calls} of calls");
            let [thinking, answers, calls] = [0, 1, 2].map(|k| format!("{} in {:.2} s", likely[k][0], spent[k]));
            eprintln!("  {id}: written by kind: thinking {thinking}, answers {answers}, calls {calls}");
        }
        // With KEYHOLE_KVRAM (qwen4/kvram.rs): whether the cache is in use, and its counts since the load.
        if let Some(line) = self.m.kvram_report() {
            eprintln!("  {id}: {}", line.trim_start());
        }
        // With Qwen's head: the passes by the kind of token each began with, and the tokens they wrote.
        if passes.iter().map(|p| p[0]).sum::<usize>() < written {
            let [thinking, answers, calls] = passes.map(|[passes, tokens]| format!("{tokens} in {passes} passes"));
            eprintln!("  {id}: with the head, tokens written by the passes that began in thinking {thinking}, in answers {answers}, in calls {calls}");
        }
        if let Some(marked) = marked {
            eprintln!("  {id}: call markup: {marked}");
        }
        Ok(Reply { answer, finish, kept: same, written })
    }

    pub(super) fn chat(&mut self, s: &TcpStream, body: &[u8]) -> io::Result<()> {
        let ctx = self.m.ctx;
        // The log says why a request was refused, as for the Messages API: the refusal's kind and its counts (`Refused`),
        // never text from the request; the client's reply has the message. Before, no refusal of this API was in the log.
        let refuse = |kind: Refused, message: &str, code: Option<&str>| {
            eprintln!("a request refused: {}", kind.line());
            reply(s, 400, &error(message, "invalid_request_error", code))
        };
        let (b, looks) = match self.looked(s, body) {
            Ok(looked) => looked,
            Err(Some((kind, message))) => return refuse(kind, &message, None),
            Err(None) => return Ok(()), // the client has gone
        };
        let messages = match b.get("messages") {
            Some(Json::Array(list)) => list.len(),
            _ => 0,
        };
        let mut r = match self.read(&b, prompt) {
            Ok(r) if r.prompt.len() >= ctx => {
                let message = format!("The conversation is {} tokens: more than a context of {ctx} holds with room for an answer (engine serve --ctx).", r.prompt.len());
                return refuse(Refused::Context { prompt: r.prompt.len(), asked: None, ctx }, &message, Some("context_length_exceeded"));
            }
            Ok(r) => r,
            Err(message) => return refuse(unrendered(&message, messages, ctx), &message, None),
        };
        self.served += 1;
        let (id, created, name, served, start, stream, size, made) = (format!("chatcmpl-{}", self.served), now(), self.name.clone(), self.served, self.start, r.stream, r.prompt.len(), r.made);
        let looks = self.accept(&r, looks);
        let pictures = looks.len();
        match self.see(&id, looks, &r.prompt) {
            Ok(seen) => (r.pictures, r.marks) = seen,
            Err(message) => return refuse(Refused::Pictures { pictures }, &message, None),
        }
        let chunk = |delta: Json, finish: Json| {
            let choice = object([("index", 0usize.into()), ("delta", delta), ("finish_reason", finish)]);
            object([("id", id.as_str().into()), ("object", "chat.completion.chunk".into()), ("created", created.into()), ("model", name.as_str().into()), ("choices", Json::Array(vec![choice]))])
        };
        if stream {
            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n";
            if (&mut &*s).write_all(header.as_bytes()).is_err() || event(s, &chunk(object([("role", "assistant".into()), ("content", "".into())]), Json::Null).to_string()).is_err() {
                return Ok(()); // the client has gone already
            }
        }
        let (mut sent, mut out) = (Instant::now(), Outbox::new(s)); // when anything last went out, and what is to go
        let replied = self.generate(s, r, &id, &mut |piece, calls| {
            let Some(piece) = piece else {
                if !stream || (out.is_empty() && sent.elapsed() < PING) {
                    return true;
                }
                sent = Instant::now();
                return if out.is_empty() { alive(s).is_ok() } else { out.send() }; // this API has no ping
            };
            let k = calls.saturating_sub(1); // the call an Event::Call begins or Event::Arguments continues
            let delta = match piece {
                Event::Reasoning(t) => object([("reasoning_content", t.as_str().into())]),
                Event::Content(t) => object([("content", t.as_str().into())]),
                Event::Call(function) => {
                    let f = object([("name", function.as_str().into()), ("arguments", "".into())]);
                    object([("tool_calls", Json::Array(vec![object([("index", k.into()), ("id", call_id(Api::Chat, start, served, k).into()), ("type", "function".into()), ("function", f)])]))])
                }
                Event::Arguments(t) => object([("tool_calls", Json::Array(vec![object([("index", k.into()), ("function", object([("arguments", t.as_str().into())]))])]))]),
            };
            if stream {
                out.push(&format!("data: {}\n\n", chunk(delta, Json::Null)));
            }
            true
        });
        out.send(); // what the reply said last
        let Reply { answer, finish, kept: same, written } = match replied {
            Ok(reply) => reply,
            Err(e) => return self.failed(s, &id, Api::Chat, stream, e),
        };
        if finish == "gone" {
            return Ok(());
        }

        let completion = written + (finish != "length") as usize; // the token that ended the turn counts
        let mut usage = object([
            ("prompt_tokens", size.into()),
            ("completion_tokens", completion.into()),
            ("total_tokens", (size + completion).into()),
            ("prompt_tokens_details", object([("cached_tokens", same.into())])),
        ]);
        if let (Some(made), Json::Object(members)) = (made, &mut usage) {
            members.push(("keyhole_shed".into(), made.json())); // this request made room (the module's documentation)
        }
        if stream {
            let mut last = chunk(object([]), finish.into());
            if let Json::Object(members) = &mut last {
                members.push(("usage".into(), usage));
            }
            event(s, &last.to_string())?;
            event(s, "[DONE]")?;
            return (&mut &*s).write_all(b"0\r\n\r\n");
        }
        let calls: Vec<Json> = answer.calls.into_iter().enumerate().map(|(k, c)| {
            object([("id", call_id(Api::Chat, start, served, k).into()), ("type", "function".into()), ("function", object([("name", c.name.into()), ("arguments", c.arguments.into())]))])
        }).collect();
        let mut message = vec![("role".to_string(), Json::from("assistant"))];
        message.push(("content".into(), if answer.content.is_empty() && !calls.is_empty() { Json::Null } else { answer.content.into() }));
        if !answer.reasoning.is_empty() {
            message.push(("reasoning_content".into(), answer.reasoning.into()));
        }
        if !calls.is_empty() {
            message.push(("tool_calls".into(), Json::Array(calls)));
        }
        let choice = object([("index", 0usize.into()), ("message", Json::Object(message)), ("finish_reason", finish.into())]);
        let completion = object([("id", id.into()), ("object", "chat.completion".into()), ("created", created.into()), ("model", self.name.as_str().into()), ("choices", Json::Array(vec![choice])), ("usage", usage)]);
        reply(s, 200, &completion.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::{Guard, HOLD};
    use crate::server::conversation::Event;

    #[test]
    fn calls_are_held_until_the_turn_ends() {
        // Thinking and text go out at once. A call's pieces are held, and so is all that follows its start: the
        // server sends them at the turn's end, or holds them back.
        let mut g = Guard::default();
        assert_eq!(g.pass(Event::Reasoning("Hm.".into()), None), [(Event::Reasoning("Hm.".into()), 0)]);
        assert_eq!(g.pass(Event::Content("Let me look.".into()), None), [(Event::Content("Let me look.".into()), 0)]);
        assert!(g.pass(Event::Call("Bash".into()), Some("")).is_empty());
        assert!(g.pass(Event::Arguments(r#"{"command":"ls"}"#.into()), Some(r#"{"command":"ls"}"#)).is_empty());
        assert!(g.pass(Event::Content("Done.".into()), None).is_empty());
        assert!(g.pass(Event::Call("Read".into()), Some("")).is_empty());
        assert_eq!(g.held.iter().map(|(_, n)| *n).collect::<Vec<_>>(), [1, 1, 1, 2]);

        // A long call alone goes out as it is written once it passes HOLD with no mark in it, but for its newest
        // piece, which waits for the turn's end.
        let mut g = Guard::default();
        let (mut arguments, mut out) = (String::new(), vec![]);
        assert!(g.pass(Event::Call("Write".into()), Some("")).is_empty());
        for piece in std::iter::once(r#"{"content":""#.to_string()).chain((0..10).map(|k| format!("line {k} {}\\n", "x".repeat(300)))) {
            arguments += &piece;
            out.extend(g.pass(Event::Arguments(piece), Some(&arguments)).into_iter().map(|(e, _)| e));
            assert!(arguments.len() > HOLD || out.is_empty(), "held while short");
        }
        assert!(g.flowing && g.held.len() == 1 && out.len() == 11, "all but the newest piece out: {}", out.len()); // the call's start, its opening and 9 lines
        // A long call whose first HOLD characters hold the note is held whole.
        let mut g = Guard::default();
        g.pass(Event::Call("Write".into()), Some(""));
        let marked = format!(r#"{{"content":"{}\n{}"#, super::super::shed::argument_line(97), "y".repeat(3 * HOLD));
        assert!(g.pass(Event::Arguments(marked.clone()), Some(&marked)).is_empty() && !g.flowing);
    }

    #[test]
    fn a_server_that_sheds_nothing_holds_nothing_back() {
        // Without `serve --shed` no prompt holds the server's marks: every piece of every call goes out at once, a
        // short call and what follows it too, numbered by the calls begun at it.
        let mut g = Guard { off: true, ..Guard::default() };
        assert_eq!(g.pass(Event::Call("Edit".into()), Some("")), [(Event::Call("Edit".into()), 1)]);
        let short = r#"{"file_path":"a.rs","old_string":"x","new_string":"y"}"#;
        assert_eq!(g.pass(Event::Arguments(short.into()), Some(short)), [(Event::Arguments(short.into()), 1)]);
        assert_eq!(g.pass(Event::Call("Write".into()), Some("")), [(Event::Call("Write".into()), 2)]);
        assert_eq!(g.pass(Event::Content("Done.".into()), None), [(Event::Content("Done.".into()), 2)]);
        assert!(g.held.is_empty());
    }
}
