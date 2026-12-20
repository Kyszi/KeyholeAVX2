//! `tune`: this card's own kernel shapes for a model, kept where they write or read faster than the defaults in a session
//! (keyhole_engine::tune; docs/setup.md, "Tune for this card"; the design's F3 to F7).
//!
//!   keyhole-engine tune MODEL [--check | --forget] [--json] [--warm WARM.bin] [--rounds N] [--session-rounds N] [--neighbours] [--search-s S] [serve's flags]
//!
//! 1. The search (keyhole_engine::search), in a process of its own: the kernels that make most of the GPU's time, as
//!    built, in the defaults' shapes and in every known family's, and where the card's family is unknown (or with
//!    --neighbours) in more; it proposes the shapes that beat the defaults clearly, each with the bits of the kernel as
//!    built.
//! 2. The verdict (keyhole_engine::tune::verdict), in a process of its own: a load of the model with the defaults and
//!    the defaults with the proposals over them, a fixed session run with the two in turn, pass by pass and piece by
//!    piece, on the GPU's clock, and the defaults again as a third arm for the noise; then the session's tokens and every
//!    layer's numbers under both sets compared.
//! 3. The tune file (keyhole_engine::tune::file): writing and reading kept apart, each where its gain's interval clears
//!    2%; where nothing is kept and both parts are decided (each kept, or its interval's top under 2%), the verdict that
//!    the defaults are best here. Where a part is undecided, the session goes on a round at a time (verdict::rounds), and
//!    where it still is at the end, nothing is written ("could not tell"); where the GPU's clock gave too few timings, an
//!    error.
//!
//! --check runs the verdict alone on the saved tune (after a driver update, under a minute); where nothing is left of the
//! tune to judge, it is forgotten. --forget takes the card's tune of this model out of the file. --search-s bounds the
//! search's time (240 s): past half of it each kernel is timed in one round, past all of it the kernels not raced keep
//! their defaults; --rounds are the search's timings of a kernel (3), --session-rounds the verdict's rounds of its
//! session (3, the fewest that gives it the runs it needs). A stop (Ctrl+C, SIGTERM, or the file KEYHOLE_STOP names
//! made) is passed to the part that runs, which stops as an engine does, and changes nothing; the parts end with this
//! process however it ends (a job object on Windows, the parent's death signal on Linux). --json says the progress as
//! JSON lines on standard output (docs/other-tools.md, "The progress of a tune, as JSON lines"); without it, short lines
//! on standard error. What the two parts print goes to tune-last.log beside the tune file. A part that fails leaves the
//! tune file as it was.

use super::chat::{open_qwen, Loading};
use super::flags::{count, flag, word};
use keyhole_engine::json::{object, Json};
use keyhole_engine::tune::file::{self, Entry, Part, Verdict};
use keyhole_engine::tune::verdict::{self, Judged, Session};
use keyhole_engine::tune::{self, Card, Set, State};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// What a part prints to say how far it is: "tune: progress UNIT DONE TOTAL".
const PROGRESS: &str = "tune: progress ";

/// The flags `tune` itself reads, which its parts are not given.
const OWN: [&str; 4] = ["--check", "--forget", "--json", "--neighbours"];

pub fn tune(args: &[String]) -> io::Result<()> {
    let model = Path::new(&args[1]);
    match word(args, "--part", "search or verdict")? {
        Some("search") => return search_part(model, args),
        Some("verdict") => return verdict_part(model, args),
        Some(other) => return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("--part is {other}: search or verdict"))),
        None => {}
    }
    let say = Say { json: args.iter().any(|a| a == "--json"), last: Default::default(), said: Default::default() };
    match run(model, args, &say) {
        Ok(()) => Ok(()),
        Err(e) => {
            let stopped = e.kind() == io::ErrorKind::Interrupted;
            say.event("error", vec![("message", e.to_string().into()), ("stopped", Json::Bool(stopped)), ("exit_code", 1usize.into())]);
            if say.json {
                std::process::exit(1);
            }
            Err(e)
        }
    }
}

/// The progress: JSON lines on standard output, or short lines on standard error. Of the progress, a line where its
/// step begins and ends and between them every 0.5 s at most (JSON) or 2 s (words); in words, the verdict's sentence, or
/// the end's where there is none.
struct Say {
    json: bool,
    last: std::cell::RefCell<Option<(String, std::time::Instant)>>,
    said: std::cell::Cell<bool>,
}

impl Say {
    fn event(&self, event: &str, fields: Vec<(&str, Json)>) {
        let get = |k: &str| fields.iter().find(|f| f.0 == k).map(|f| f.1.text()).unwrap_or_default();
        if matches!(event, "searching" | "deciding") {
            let mut last = self.last.borrow_mut();
            let every = if self.json { 0.5 } else { 2.0 };
            let due = last.as_ref().is_none_or(|(was, at)| was != event || at.elapsed().as_secs_f64() >= every) || get("done") == get("total");
            if !due {
                return;
            }
            *last = Some((event.to_string(), std::time::Instant::now()));
        }
        match self.json {
            true => {
                let mut all = vec![("event".to_string(), Json::from(event))];
                all.extend(fields.into_iter().map(|(k, v)| (k.to_string(), v)));
                let mut out = io::stdout().lock();
                let _ = writeln!(out, "{}", Json::Object(all));
                let _ = out.flush();
            }
            false => {
                let line = match event {
                    "searching" | "deciding" => format!("tune: {event}, {} {} of {}", get("unit"), get("done"), get("total")),
                    "done" if self.said.get() => return,
                    "verdict" | "done" | "start" => {
                        self.said.set(event == "verdict");
                        format!("tune: {}", get("said"))
                    }
                    "error" => return,
                    _ => format!("tune: {event}"),
                };
                eprintln!("{line}");
            }
        }
    }
}

/// A number with so many decimals, as JSON.
fn number(x: f64, decimals: usize) -> Json {
    Json::Number(format!("{x:.decimals$}"))
}

/// The model's header as the load reads it (with the packings it repacks, qwen4/fit.rs), for its signature and sizes; an
/// error for a file a tune does not cover (tune::untunable), as a load of it says nothing of a tune.
fn header(model: &Path) -> io::Result<keyhole_engine::gguf::Gguf> {
    let mut g = keyhole_engine::sources::read_model(model)?;
    let int = |key: &str| g.ints.get(&format!("qwen4exp.{key}")).copied().unwrap_or(0) as usize;
    let layers = int("block_count").saturating_sub(int("nextn_predict_layers"));
    if let Some(why) = tune::untunable(&g, &tune::kinds_of(&g)) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{}: {why}", model.display())));
    }
    keyhole_engine::qwen4::fit::fit(&mut g, layers)?;
    Ok(g)
}

/// A stop asked (Ctrl+C, a signal, or the file KEYHOLE_STOP names) since `since`, as an error that says where.
fn stopped(since: std::time::SystemTime, during: &str) -> io::Result<()> {
    match keyhole_engine::gpu::stop::asked() || stop_asked(since) {
        true => Err(io::Error::new(io::ErrorKind::Interrupted, format!("stopped {during}: nothing changed"))),
        false => Ok(()),
    }
}

fn run(model: &Path, args: &[String], say: &Say) -> io::Result<()> {
    // Ctrl+C asks the parts to stop, and this process waits for them and says so (gpu::stop): it opens no GPU itself.
    keyhole_engine::gpu::stop::listen();
    let began = std::time::SystemTime::now();
    let g = header(model)?;
    let signature = tune::signature(&g);
    let (card, limits) = tune::card().ok_or_else(|| io::Error::other("no Vulkan GPU adapter found"))?;
    let check = args.iter().any(|a| a == "--check");
    let name = keyhole_engine::sources::display_name(model);
    if args.iter().any(|a| a == "--forget") {
        let (gone, note) = file::forget(&card, &signature).map_err(io::Error::other)?;
        file::clear_marker(&card, &signature);
        let said = match (gone, note) {
            (_, Some(note)) => format!("{note}: this card's tune of {name}, if it had one, is gone with the others, and the defaults run"),
            (true, None) => format!("this card's tune of {name} is forgotten: the defaults run"),
            (false, None) => "this card had no tune of this model: nothing changed".to_string(),
        };
        say.event("done", vec![("said", said.into()), ("state", "forgotten".into()), ("exit_code", 0usize.into())]);
        return Ok(());
    }
    // The defaults a load of this file takes on this card now (tune::Set::of_maker), as the parts find them too.
    let defaults_now = Set::of_maker(card.vendor, &tune::kinds_of(&g), &limits, card.subgroups > 0).texts();
    let steps = if check { 1 } else { 2 };
    let what = if check { "checks this card's tune again" } else { "searches this card's kernel shapes, then judges them in a session" };
    say.event("start", vec![("version", env!("CARGO_PKG_VERSION").into()), ("model", name.as_str().into()), ("card", card_json(&card)), ("mode", if check { "check" } else { "tune" }.into()), ("step", 0usize.into()), ("steps", steps.into()), ("said", format!("{name} ({}, driver {}) {what}", card.name, card.driver).into())]);
    let log = file::dir().join("tune-last.log");
    std::fs::create_dir_all(file::dir())?;
    let mut log_file = std::fs::File::create(&log)?;
    let decided_step = if check { 1 } else { 2 };
    // What goes over the defaults: the search's proposals, or the saved tune's entries.
    let (over, found, old) = match check {
        false => {
            let found = part(args, "search", &[], &mut log_file, &mut |unit, done, total| say.event("searching", vec![("step", 1usize.into()), ("steps", steps.into()), ("unit", unit.into()), ("done", done.into()), ("total", total.into())]))?;
            let mut over: Vec<(Part, String)> = vec![];
            if let Some(Json::Array(all)) = found.get("proposals") {
                for p in all {
                    let (Some(part), Some(entry)) = (p.get("part").and_then(Json::str), p.get("entry").and_then(Json::str)) else { continue };
                    let Some(part) = Part::of(part) else { continue };
                    // The read's shapes of the experts by expert are not judged: a load of two sets of shapes takes the read's
                    // one set of them (qwen4/twin.rs), and where kquant_many's kernels take the experts by expert, they do not run.
                    if part == Part::Read && ["gate=", "down=", "built="].iter().any(|k| entry.starts_with(k)) {
                        continue;
                    }
                    over.push((part, entry.to_string()));
                }
            }
            (over, Some(found), None)
        }
        true => {
            let entries = file::read().map_err(|e| io::Error::other(format!("{e}: keyhole-cli tune makes a new tune, and keeps this file as tune.json.bad")))?;
            let entry = file::find(&entries, &card, &signature).cloned().ok_or_else(|| io::Error::other("this card has no tune of this model to check: keyhole-cli tune makes one"))?;
            if entry.state == State::Checked {
                // The defaults found best: nothing to judge. Of the engine's defaults then: they run with this driver too.
                // Of other defaults: a check has nothing to judge them by (a search must find what beats them), and the
                // entry, which no load takes, is forgotten.
                let then = entry.defaults == defaults_now;
                let (state, said) = match then {
                    true => {
                        let id = entry.id();
                        let (_, note) = file::update(|all| all.iter_mut().filter(|e| e.id() == id).for_each(|e| (e.driver, e.card.driver, e.date) = (card.driver.clone(), card.driver.clone(), file::today()))).map_err(io::Error::other)?;
                        ("checked", with_note(format!("this card's tune found the defaults best; they run with driver {} too", card.driver), note))
                    }
                    false => {
                        let (_, note) = file::forget(&card, &signature).map_err(io::Error::other)?;
                        ("forgotten", with_note("this card's tune found the engine's defaults of then best, and they changed since: a check has nothing to judge, and the tune is forgotten; the defaults run, and keyhole-cli tune searches again".to_string(), note))
                    }
                };
                say.event("verdict", verdict_fields(decided_step, steps, state, &Judgment::default(), &[], &said, None));
                say.event("done", vec![("state", state.into()), ("said", said.into()), ("exit_code", 0usize.into())]);
                return Ok(());
            }
            // As a load takes them: the entries whose kernels' sources are as they were.
            let dims = tune::sources::Dims::of(&g);
            let over: Vec<(Part, String)> = entry.entries.iter().filter(|e| tune::sources::hash(&dims, e.0, &e.1).as_deref() == Some(e.2.as_str())).map(|e| (e.0, e.1.clone())).collect();
            (over, None, Some(entry))
        }
    };
    if over.is_empty() {
        let (state, said) = match &old {
            // A check of a tune whose every entry's kernels changed since: nothing is left of it to judge. It is forgotten,
            // so that the loads say again what a tune would do (no verdict says the defaults are best here).
            Some(e) => {
                let left: Vec<&str> = e.entries.iter().map(|x| x.1.as_str()).collect();
                let (_, note) = file::forget(&card, &signature).map_err(io::Error::other)?;
                file::clear_marker(&card, &signature);
                ("forgotten", with_note(format!("every kernel of this card's tune changed since it was made ({}): nothing is left of it to check, and it is forgotten; the defaults run, and keyhole-cli tune searches this engine's kernels again", left.join(",")), note))
            }
            // Nothing beat the defaults in the search: they are best here, by the search alone.
            None => {
                let (state, note) = save(&card_of(&found, &card), defaults_of(&found).unwrap_or_else(|| defaults_now.clone()), &signature, model, State::Checked, vec![], &Judgment::default(), [0; 3], &g, false)?;
                (state, with_note("the search found no shape clearly faster than the defaults: the defaults are best here".to_string(), note))
            }
        };
        say.event("verdict", verdict_fields(decided_step, steps, state, &Judgment::default(), &[], &said, found.as_ref().map(|f| searched(f, &over))));
        say.event("done", vec![("state", state.into()), ("said", said.into()), ("exit_code", 0usize.into())]);
        return Ok(());
    }
    stopped(began, "before the verdict")?;
    let texts = |part: Part| over.iter().filter(|o| o.0 == part).map(|o| o.1.clone()).collect::<Vec<_>>().join(",");
    let candidate = Json::Object(Part::ALL.into_iter().map(|p| (p.word().to_string(), texts(p).into())).collect());
    let set_file = file::dir().join("tune-candidate.json");
    std::fs::write(&set_file, candidate.to_string())?;
    let judged = part(args, "verdict", &["--set".into(), set_file.display().to_string()], &mut log_file, &mut |unit, done, total| say.event("deciding", vec![("step", decided_step.into()), ("steps", steps.into()), ("unit", unit.into()), ("done", done.into()), ("total", total.into())]))?;
    let _ = std::fs::remove_file(&set_file);
    let read_judged = |key: &str| {
        let j = judged.get(key);
        let n = |k: &str| j.and_then(|j| j.get(k)).and_then(Json::number).unwrap_or(0.0);
        Judged { gain: n("gain"), noise: n("noise"), half: n("half"), again: n("again"), runs: n("runs") as usize }
    };
    // The judgments the verdict ended at (0 the first, more where it went on); the long pieces where it had long rounds.
    let long = judged.get("long").filter(|l| **l != Json::Null).map(|_| read_judged("long"));
    let judgment = Judgment { parts: [read_judged("writes"), read_judged("reads")], long, looks: [judged_count(&judged, "extensions"), judged_count(&judged, "long_extensions")] };
    let [writes, reads] = judgment.parts;
    if let Some(why) = judged.get("bits_differ").and_then(Json::str) {
        return Err(io::Error::other(format!("the proposed shapes gave other bits in the session ({why}): nothing changed")));
    }
    // No verdict without the GPU's clock: too few runs timed in any part.
    if !writes.told() || !reads.told() || long.is_some_and(|l| !l.told()) {
        let of_long = long.map_or(String::new(), |l| format!(", {} of long pieces", l.runs));
        return Err(io::Error::other(format!("the GPU's clock gave too few timings of the session ({} of writing, {} of reading{of_long}, of {} needed): nothing changed", writes.runs, reads.runs, verdict::FEWEST)));
    }
    stopped(began, "before the tune file was written")?;
    let decision = Decision::of(&judgment);
    // The step's and the VRAM experts' shapes go with writing, the read's and the experts by expert's with reading, the
    // placed kernels' with the long pieces.
    let kept: Vec<(Part, String)> = over.iter().filter(|o| decision.keep[group(o.0)]).cloned().collect();
    let counts = [judged_count(&judged, "passes"), judged_count(&judged, "pieces"), judged_count(&judged, "long_pieces")];
    let defaults = defaults_of(&Some(judged.clone())).unwrap_or_else(|| defaults_now.clone());
    let saved_card = match &old {
        Some(e) => Card { driver: card.driver.clone(), ..e.card.clone() },
        None => card_of(&Some(judged.clone()), &card),
    };
    let (state, said) = match decision.state {
        State::Tuned if !kept.is_empty() => {
            let (state, note) = save(&saved_card, defaults, &signature, model, State::Tuned, kept.clone(), &judgment, counts, &g, !check)?;
            (state, with_note(decision.said, note))
        }
        State::Tuned | State::Checked => {
            let (state, note) = save(&saved_card, defaults, &signature, model, State::Checked, vec![], &judgment, counts, &g, false)?;
            (state, with_note(decision.said, note))
        }
        _ => ("none", decision.said),
    };
    let kept_words: Vec<&str> = kept.iter().map(|k| k.1.as_str()).collect();
    say.event("verdict", verdict_fields(decided_step, steps, state, &judgment, &kept_words, &said, found.as_ref().map(|f| searched(f, &over))));
    say.event("done", vec![("state", state.into()), ("said", said.into()), ("exit_code", 0usize.into())]);
    Ok(())
}

/// What a verdict judged: writing and reading, the long pieces where the session had long rounds (verdict::Session::long),
/// and the rounds it added, of pieces and long (the judgment it ended at, verdict::rounds).
#[derive(Clone, Copy, Default)]
struct Judgment {
    parts: [Judged; 2],
    long: Option<Judged>,
    looks: [usize; 2],
}

/// Which of a verdict's parts judges a part's entries (`Decision::keep`): the step's and the VRAM experts' shapes writing,
/// the read's and the experts by expert's reading (the session's pieces take them), the placed kernels' the long pieces.
fn group(part: Part) -> usize {
    match part {
        Part::Step | Part::Kq => 0,
        Part::Read | Part::Many => 1,
        Part::Placed => 2,
    }
}

/// What a verdict comes to, from its judgments where it ended (`Judgment`): which parts' entries are kept (by `group`,
/// each where its part gained clearly and no other clearly lost), the state to write (`Tuned`, `Checked`, or `None`:
/// nothing written), and its sentence.
struct Decision {
    keep: [bool; 3],
    state: State,
    said: String,
}

impl Decision {
    fn of(j: &Judgment) -> Decision {
        let ([writes, reads], [look, long_look]) = (&j.parts, j.looks);
        let lost = writes.lost() || reads.lost() || j.long.is_some_and(|l| l.lost());
        let keep = [writes.kept(look) && !lost, reads.kept(look) && !lost, j.long.is_some_and(|l| l.kept(long_look)) && !lost];
        let went_on = match look + long_look {
            0 => String::new(),
            1 => ", after one round more of the session".to_string(),
            n => format!(", after {n} rounds more of the session"),
        };
        // The parts judged, each with its judgment where the verdict ended.
        let parts: Vec<(&str, &Judged, usize)> = [("writing", writes, look), ("reading", reads, look)].into_iter().chain(j.long.as_ref().map(|l| ("long pieces", l, long_look))).collect();
        let gains = format!("{} of the GPU's time saved{went_on}", parts.iter().map(|(name, j, _)| format!("{name} {:+.1}% (noise {:.1}%)", 1e2 * j.gain, 1e2 * j.noise)).collect::<Vec<_>>().join(", "));
        // A part neither kept nor settled where the verdict ended keeps its defaults.
        let undecided: Vec<&str> = parts.iter().filter(|(_, j, look)| !j.decided(*look)).map(|(name, _, _)| *name).collect();
        let (state, said) = match (keep.iter().any(|&k| k), undecided.as_slice()) {
            (false, []) => (State::Checked, format!("the defaults are best here: {gains}")), // no gain of 2%, or a part's gain with a loss in another
            (false, _) => {
                let all = parts.iter().map(|(name, j, _)| format!("{name} {:+.1}% \u{b1} {:.1}%", 1e2 * j.gain, 1e2 * j.noise)).collect::<Vec<_>>().join(", ");
                (State::None, format!("could not tell: {all} of the GPU's time saved: the interval spans 2%{went_on}; nothing changed. Other programs at work make it wider: close them and tune again"))
            }
            (true, []) => (State::Tuned, format!("kept: {gains}")),
            (true, parts) => (State::Tuned, format!("kept: {gains}; {} could not be told from 2% and keeps its defaults", parts.join(" and "))),
        };
        Decision { keep, state, said }
    }
}

/// A sentence with the tune file's note after it, where there is one (file::update: a file that did not read, kept aside).
fn with_note(said: String, note: Option<String>) -> String {
    match note {
        Some(note) => format!("{said} ({note})"),
        None => said,
    }
}

/// The fields of a `verdict` line, every one on every verdict (docs/other-tools.md): `writes` and `reads` of no runs where
/// nothing was judged, `long` null where the session had no long rounds, `extensions` and `long_extensions` the rounds the
/// session went on for (0 where it did not, or none ran), and `searched` null where no search ran (`--check`).
fn verdict_fields(step: usize, steps: usize, state: &str, judged: &Judgment, kept: &[&str], said: &str, searched: Option<Json>) -> Vec<(&'static str, Json)> {
    let part = |j: &Judged, look: usize| object([("gain", number(j.gain, 4)), ("noise", number(j.noise, 4)), ("runs", j.runs.into()), ("kept", Json::Bool(j.kept(look))), ("decided", Json::Bool(j.decided(look)))]);
    let [look, long_look] = judged.looks;
    vec![
        ("step", step.into()),
        ("steps", steps.into()),
        ("state", state.into()),
        ("writes", part(&judged.parts[0], look)),
        ("reads", part(&judged.parts[1], look)),
        ("long", judged.long.as_ref().map_or(Json::Null, |l| part(l, long_look))),
        ("extensions", look.into()),
        ("long_extensions", long_look.into()),
        ("kept", Json::Array(kept.iter().map(|k| Json::from(*k)).collect())),
        ("said", said.into()),
        ("searched", searched.unwrap_or(Json::Null)),
    ]
}

/// What the search did, for the verdict's line.
fn searched(found: &Json, over: &[(Part, String)]) -> Json {
    object([("kernels", found.get("kernels").cloned().unwrap_or(Json::Null)), ("seconds", found.get("seconds").cloned().unwrap_or(Json::Null)), ("proposed", Json::Array(over.iter().map(|o| Json::from(o.1.as_str())).collect()))])
}

/// The runs a part reports by `key`.
fn judged_count(judged: &Json, key: &str) -> usize {
    judged.get(key).and_then(Json::number).unwrap_or(0.0) as usize
}

/// The card as a part found it with its device open, else as listed (tune::card: the same, subgroups and all).
fn card_of(part: &Option<Json>, listed: &Card) -> Card {
    let c = part.as_ref().and_then(|p| p.get("card"));
    let n = |k: &str| c.and_then(|c| c.get(k)).and_then(Json::number);
    let s = |k: &str| c.and_then(|c| c.get(k)).and_then(Json::str).map(str::to_string);
    match (s("name"), n("vendor"), n("device"), s("driver"), n("subgroups")) {
        (Some(name), Some(vendor), Some(device), Some(driver), Some(subgroups)) => Card { name, vendor: vendor as u32, device: device as u32, driver, subgroups: subgroups as u32 },
        _ => listed.clone(),
    }
}

fn card_json(card: &Card) -> Json {
    object([("name", card.name.as_str().into()), ("vendor", (card.vendor as usize).into()), ("device", (card.device as usize).into()), ("driver", card.driver.as_str().into()), ("subgroups", (card.subgroups as usize).into())])
}

/// The defaults a part judged against, as the three lists, where it says.
fn defaults_of(part: &Option<Json>) -> Option<[String; 5]> {
    match part.as_ref().and_then(|p| p.get("defaults")) {
        Some(Json::Array(d)) if d.len() == 5 => Some([0, 1, 2, 3, 4].map(|i| d[i].str().unwrap_or_default().to_string())),
        _ => None,
    }
}

/// The tune file with this card's entry of the model: `kept` over the defaults, each with its sources' hash; the state's
/// word, and the file's note (file::update). `fresh`: a new tune, whose first load runs it once before its crash marker
/// goes (a check that passes is no new tune).
#[allow(clippy::too_many_arguments)]
fn save(card: &Card, defaults: [String; 5], signature: &str, model: &Path, state: State, kept: Vec<(Part, String)>, judged: &Judgment, [passes, pieces, long_pieces]: [usize; 3], g: &keyhole_engine::gguf::Gguf, fresh: bool) -> io::Result<(&'static str, Option<String>)> {
    let dims = tune::sources::Dims::of(g);
    let entries = kept.into_iter().map(|(part, entry)| {
        let hash = tune::sources::hash(&dims, part, &entry).unwrap_or_default();
        (part, entry, hash)
    });
    let entry = Entry {
        card: card.clone(),
        driver: card.driver.clone(),
        model: signature.to_string(),
        file: model.file_name().map_or(String::new(), |f| f.to_string_lossy().to_string()),
        state,
        entries: entries.collect(),
        defaults,
        verdict: Verdict { writes: judged.parts[0].gain, reads: judged.parts[1].gain, spread: [judged.parts[0].noise, judged.parts[1].noise], passes, pieces, long: judged.long.map(|l| (l.gain, l.noise, long_pieces)) },
        date: file::today(),
        engine: env!("CARGO_PKG_VERSION").to_string(),
        fresh: fresh && state == State::Tuned,
    };
    let (_, note) = file::update(|all| file::put(all, entry)).map_err(io::Error::other)?;
    file::clear_marker(card, signature);
    Ok((state.word(), note))
}

/// Until `done`, every 100 ms: once `asked` says a stop reached this process, the part's stop file `to` is made, which
/// its watcher takes as a stop asked (gpu.rs `stop`), and the watch ends.
fn forward_stop(to: &Path, done: &std::sync::atomic::AtomicBool, asked: &dyn Fn() -> bool) {
    while !done.load(std::sync::atomic::Ordering::Relaxed) {
        if asked() {
            let _ = std::fs::write(to, b"");
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

/// Whether a stop was asked since `since`: the file KEYHOLE_STOP names made or touched after it (gpu.rs `stop`).
fn stop_asked(since: std::time::SystemTime) -> bool {
    std::env::var_os("KEYHOLE_STOP").filter(|f| !f.is_empty()).and_then(|f| std::fs::metadata(f).ok()).and_then(|m| m.modified().ok()).is_some_and(|at| at >= since)
}

/// Runs a part (`--part NAME`) of this tune in a process of its own, with this command's model and flags and `more`: its
/// progress lines to `progress(unit, done, total)`, everything else it prints into `log`; its findings, the JSON it
/// writes to the file it is given (`--out`).
fn part(args: &[String], name: &str, more: &[String], log: &mut std::fs::File, progress: &mut dyn FnMut(&str, usize, usize)) -> io::Result<Json> {
    let out = file::dir().join(format!("tune-{name}.json"));
    let _ = std::fs::remove_file(&out);
    let mut given: Vec<String> = vec![args[0].clone(), args[1].clone()];
    given.extend(args[2..].iter().filter(|a| !OWN.contains(&a.as_str())).cloned());
    if args.iter().any(|a| a == "--neighbours") && name == "search" {
        given.push("--neighbours".into());
    }
    given.extend(["--part".to_string(), name.to_string(), "--out".to_string(), out.display().to_string()]);
    given.extend(more.iter().cloned());
    let mut command = Command::new(std::env::current_exe()?);
    command.args(&given).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(log.try_clone()?);
    // The parts judge against the defaults: no tune of the file, no switch's shapes, no trace. The verdict runs on the
    // GPU's clock (KEYHOLE_TIMES), without what a load of two sets of shapes leaves out (qwen4/twin.rs).
    command.env("KEYHOLE_TUNED", "0").env_remove("KEYHOLE_TRACE");
    tune::SWITCHES.iter().for_each(|s| _ = command.env_remove(s.1));
    if name == "verdict" {
        command.env("KEYHOLE_TIMES", "1").env("KEYHOLE_GUESS", "0").env("KEYHOLE_KVRAM", "0").env("KEYHOLE_PAIRS", "0").env("KEYHOLE_HALVES", "0");
    }
    // A stop that reaches this process (Ctrl+C, a signal, or the caller's file) reaches the part through a stop file of
    // its own (`forward_stop`), which its watcher takes as a stop asked (gpu.rs `stop`): the part stops as an engine does.
    let stop_file = file::dir().join(format!("tune-stop-{}", std::process::id()));
    let _ = std::fs::remove_file(&stop_file);
    command.env("KEYHOLE_STOP", &stop_file);
    // A part ends with this process however it ends (killed too), where it would hold the GPU and its locked RAM until it
    // finished: on Linux by the parent's death signal, on Windows by a job object (cli/job.rs `tie`).
    #[cfg(target_os = "linux")]
    unsafe {
        use std::os::unix::process::CommandExt;
        let parent = std::process::id() as libc::pid_t;
        command.pre_exec(move || {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            // A parent that ended between the fork and that line sent no signal: the part ends now.
            match libc::getppid() == parent {
                true => Ok(()),
                false => Err(io::Error::other("the tune that started this part has ended")),
            }
        });
    }
    let since = std::time::SystemTime::now();
    let mut child = command.spawn()?;
    #[cfg(windows)]
    super::job::tie(&child);
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let forwarding = {
        let (done, stop_file) = (done.clone(), stop_file.clone());
        std::thread::spawn(move || forward_stop(&stop_file, &done, &|| keyhole_engine::gpu::stop::asked() || stop_asked(since)))
    };
    let stdout = child.stdout.take().expect("piped");
    for line in io::BufReader::new(stdout).lines() {
        let line = line?;
        match line.strip_prefix(PROGRESS).map(|rest| rest.split(' ').collect::<Vec<_>>()) {
            Some(words) if words.len() == 3 => progress(words[0], words[1].parse().unwrap_or(0), words[2].parse().unwrap_or(0)),
            _ => {
                let _ = writeln!(log, "{line}");
            }
        }
    }
    let status = child.wait()?;
    done.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = forwarding.join();
    let _ = std::fs::remove_file(&stop_file);
    // A stop the part was asked ends it as asked, with nothing written; or before it opened the GPU, at once.
    stopped(since, &format!("during the {name}"))?;
    if !out.exists() && status.success() {
        return Err(io::Error::new(io::ErrorKind::Interrupted, format!("stopped during the {name}: nothing changed")));
    }
    if !status.success() {
        let _ = log.flush();
        let said = std::fs::read_to_string(file::dir().join("tune-last.log")).unwrap_or_default();
        let last = said.lines().rev().find(|l| l.starts_with("error:") || l.contains("panicked")).unwrap_or("");
        return Err(io::Error::other(format!("the {name} ended with {status}{}; what it printed is in {}", if last.is_empty() { String::new() } else { format!(" ({last})") }, file::dir().join("tune-last.log").display())));
    }
    let text = std::fs::read_to_string(&out)?;
    let _ = std::fs::remove_file(&out);
    Json::parse(&text).map_err(io::Error::other)
}

/// A file of the engine's fixtures, beside the engine: a release's engine/fixtures (bin's sibling), or a clone's
/// engine/fixtures (from engine/target/release).
fn fixture(name: &str) -> io::Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let dir = exe.parent().unwrap_or(Path::new("."));
    [dir.join("../engine/fixtures"), dir.join("../../fixtures"), PathBuf::from("engine/fixtures")]
        .into_iter()
        .map(|d| d.join(name))
        .find(|p| p.is_file())
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{name}: not found among the engine's fixtures")))
}

/// A file of tokens, four bytes each.
fn tokens(path: &Path) -> io::Result<Vec<u32>> {
    Ok(std::fs::read(path)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().expect("four bytes"))).collect())
}

/// The search, as `tune`'s first part: the card opened, its defaults and the known families' sets, and the proposals
/// written to --out.
fn search_part(model: &Path, args: &[String]) -> io::Result<()> {
    let out = word(args, "--out", "a file")?.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "--out FILE"))?;
    let gpu = keyhole_engine::gpu::Gpu::new().map_err(io::Error::other)?;
    let card = Card::of(&gpu);
    let kinds = keyhole_engine::search::expert_kinds(model).map_err(io::Error::other)?;
    let (limits, subgroups) = (tune::limits(&gpu), gpu.wave > 0);
    // What the search holds at once: a layer's experts of each packing the file has (the reads' experts by expert hold one
    // of each, search/reads.rs) or the largest matrix, 160 MB of its copies, and the inputs and outputs; a card with less
    // free is told so before anything is made.
    let g = header(model)?;
    let mut packings: Vec<[keyhole_engine::kquants::Kq; 3]> = vec![];
    let mut layer = 0u64;
    for (l, packing) in tune::kinds_of(&g).into_iter().enumerate() {
        if !packings.contains(&packing) {
            packings.push(packing);
            layer += ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter().filter_map(|t| g.tensors.get(&format!("blk.{l}.{t}.weight"))).map(|t| t.bytes() as u64).sum::<u64>();
        }
    }
    let largest = g.tensors.iter().filter(|(n, _)| !n.ends_with("_exps.weight") && !matches!(n.as_str(), "token_embd.weight" | "per_layer_token_embd.weight")).map(|(_, t)| t.bytes() as u64).max().unwrap_or(0);
    let need = layer.max(largest) + (224 << 20);
    #[allow(unused_mut)]
    let mut free = gpu.vram().map(|(budget, used)| budget.saturating_sub(used));
    #[cfg(feature = "tune-test")]
    if let Some(mb) = std::env::var("KEYHOLE_TEST_FREE_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
        free = Some(mb << 20); // a test build's stand-in for a smaller card (engine/Cargo.toml, `tune-test`)
    }
    if let Some(free) = free.filter(|&free| free < need) {
        return Err(io::Error::other(format!("the card has {:.2} GB of its memory free, and the search needs some {:.2} GB: close what holds it and tune again", free as f64 / 1e9, need as f64 / 1e9)));
    }
    let texts = |set: &Set| {
        let [step, read, kq, placed, many] = set.texts();
        keyhole_engine::search::Texts { step, read, kq, placed, many }
    };
    let defaults = Set::of_maker(card.vendor, &kinds, &limits, subgroups);
    // The known families' sets as written: the search leaves out each shape this card cannot run, where a load would
    // leave out a whole set (`Set::of_maker`).
    let known = tune::FAMILIES
        .iter()
        .map(|f| keyhole_engine::search::Known {
            name: f.name.to_string(),
            texts: keyhole_engine::search::Texts {
                step: keyhole_engine::step_shapes::of_card(f.vendor).into(),
                read: keyhole_engine::kquant_reads::of_card(f.vendor, &kinds).unwrap_or_default(),
                kq: keyhole_engine::kquant_wide::of_card(f.vendor).into(),
                placed: String::new(),
                many: keyhole_engine::kquant_many::of_card(f.vendor, &kinds).to_string(),
            },
        })
        .collect();
    let neighbours = tune::family_of(card.vendor, card.device).is_none() || args.iter().any(|a| a == "--neighbours");
    let head = keyhole_engine::qwen4::head_choice(args, model)?.0.map(|h| h.0);
    let budget = std::time::Duration::from_secs(count(args, "--search-s", 240, 10, 3600)? as u64);
    let asked = keyhole_engine::search::Asked { model, head: head.as_deref(), defaults: texts(&defaults), known, neighbours, rounds: count(args, "--rounds", 3, 1, 100)?, budget: Some(budget) };
    println!("{}, driver {}; the defaults: {}; stage 2 {}", card.name, card.driver, defaults.texts().join("; "), if neighbours { "too" } else { "not (a known family)" });
    let found = keyhole_engine::search::search(&gpu, &asked, &mut |done, total| println!("{PROGRESS}kernels {done} {total}")).map_err(io::Error::other)?;
    found.lines.iter().for_each(|l| println!("{l}"));
    let part_word = |p: keyhole_engine::search::Part| match p {
        keyhole_engine::search::Part::Step => "step",
        keyhole_engine::search::Part::Read => "read",
        keyhole_engine::search::Part::Kq => "kq",
        keyhole_engine::search::Part::Placed => "placed",
        keyhole_engine::search::Part::Many => "many",
    };
    let proposals = found.proposals.iter().map(|p| object([("part", part_word(p.part).into()), ("entry", p.entry.as_str().into()), ("default_us", number(p.default_us, 2)), ("us", number(p.us, 2)), ("share", number(p.share, 4))])).collect();
    let json = object([
        ("card", card_json(&card)),
        ("defaults", Json::Array(defaults.texts().into_iter().map(Json::from).collect())),
        ("neighbours", Json::Bool(neighbours)),
        ("proposals", Json::Array(proposals)),
        ("not_bits", Json::Array(found.not_bits.iter().map(|s| Json::from(s.as_str())).collect())),
        ("kernels", found.kernels.into()),
        ("seconds", number(found.seconds, 1)),
    ]);
    std::fs::write(out, json.to_string())
}

/// The verdict, as `tune`'s second part: the model loaded with the defaults and the entries of --set over them, the
/// session run (`verdict::run`) and the bits compared (`verdict::bits`), what it found written to --out.
fn verdict_part(model: &Path, args: &[String]) -> io::Result<()> {
    let out = word(args, "--out", "a file")?.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "--out FILE"))?;
    let set_file = word(args, "--set", "a file")?.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "--set FILE"))?;
    let given = Json::parse(&std::fs::read_to_string(set_file)?).map_err(io::Error::other)?;
    let text = |k: &str| given.get(k).and_then(Json::str).unwrap_or("").to_string();
    let lists = Part::ALL.map(|p| text(p.word()));
    let over = Set::parse([&lists[0], &lists[1], &lists[2], &lists[3], &lists[4]].map(String::as_str)).map_err(io::Error::other)?;
    let warm_file = match word(args, "--warm", "a file (a warm-up trace)")? {
        Some(f) => PathBuf::from(f),
        None => fixture("qwen4-35b-warm-wiki-1200.bin")?,
    };
    let texts = vec![tokens(&fixture("qwen-code-prompt.bin")?)?, tokens(&fixture("qwen4-35b-wiki-1200.bin")?)?];
    let warm = keyhole_engine::tiers::Trace::read(&warm_file)?;
    let rounds = count(args, "--session-rounds", 3, 3, 100)?; // fewer than 3 give fewer pieces by every arm than a verdict needs
    let reply = count(args, "--reply", 160, 1, 100_000)?;
    // Long rounds where the candidate names the placed kernels' shapes, which only a piece of 512 positions or more takes
    // (verdict::Session::long); none where the card's units do not take the placed kernels (told once it is open).
    let placed = !over.placed.is_empty();
    let mut session = Session { texts, pieces: vec![300, 160, 96], reply, rounds, long: if placed { verdict::LONG_ROUNDS } else { 0 } };
    println!("{PROGRESS}tokens 0 {}", session.tokens()); // the load first: told, so that a slow one is not taken for a stop
    tune::twin(over);
    let loading = Loading::read(args, model)?;
    let mut m = open_qwen(model, &warm, flag(args, "--vram-gb", f64::INFINITY)?, flag(args, "--ram-gb", 16.0)?, count(args, "--ctx", 32768, 1, u32::MAX as usize)?, loading)?;
    if m.shape_sets() != 2 {
        return Err(io::Error::other("the load holds one set of shapes"));
    }
    if placed && !keyhole_engine::mma::way().placed {
        println!("the card's matrix units do not take the placed kernels here: their shapes are not judged");
        session.long = 0;
    }
    // Where a part is undecided, the session goes on a round at a time (verdict::rounds), its total of tokens grown.
    let interval = |j: &Judged| format!("{:+.2}% \u{b1} {:.2}%", 1e2 * j.gain, 1e2 * j.noise);
    let (measured, [writes, reads, long], added) = verdict::run(&mut m, &session, &mut |done, total| println!("{PROGRESS}tokens {done} {total}"), &mut |j, added| {
        let of_long = if session.long > 0 { format!(", long pieces {} (long round {} of at most {})", interval(&j[2]), session.long + added[1] + 1, verdict::MOST_ROUNDS * session.long) } else { String::new() };
        println!("the session goes on, round {} of at most {}: writing {}, reading {}{of_long}: an interval spans 2%", session.rounds + added[0] + 1, verdict::MOST_ROUNDS * session.rounds, interval(&j[0]), interval(&j[1]));
    })?;
    println!("the session: {} rounds ({} more), {} passes writing {} tokens, {} pieces by every arm, {} long rounds ({} more) of {} long pieces by every arm, reading {} tokens, in {:.1} s", session.rounds + added[0], added[0], measured.passes.len(), measured.written, measured.pieces.len() / verdict::ARMS.len(), session.long + added[1], added[1], measured.long.len() / verdict::ARMS.len(), measured.read, measured.seconds);
    for (name, runs) in [("passes", &measured.passes), ("pieces", &measured.pieces), ("long pieces", &measured.long)].into_iter().filter(|r| !r.1.is_empty()) {
        let per: Vec<String> = (0..3).map(|a| format!("{:.3}", 1e3 * runs.iter().filter(|r| r.arm == a).map(|r| r.seconds).sum::<f64>() / runs.iter().filter(|r| r.arm == a).count().max(1) as f64)).collect();
        println!("  {name}: ms of the GPU's own work a run, by arm (the defaults, the candidate, the defaults again): {}", per.join(", "));
    }
    let judged_parts: Vec<(&str, &Judged)> = [("writing", &writes), ("reading", &reads)].into_iter().chain((session.long > 0).then_some(("long pieces", &long))).collect();
    for (name, j) in judged_parts {
        println!("{name}: the candidate {:+.2}% of the GPU's time saved, the noise {:.2}% (the interval's half width {:.2}%, the defaults' second arm {:+.2}%), of {} runs", 1e2 * j.gain, 1e2 * j.noise, 1e2 * j.half, 1e2 * j.again, j.runs);
    }
    // The bits in pieces of 9 to 150 positions, and of 2 to 8, which run as short runs do (a step's shapes at those
    // lengths, as the head's drafts take them); with long rounds also in a piece of 600, which the matrix units take;
    // then a reply of 24 tokens a step each, with no drafts (a step's shapes at one position; verdict::bits).
    let bits = match session.long > 0 {
        false => verdict::bits(&mut m, &session.texts[0][..300], &[9, 2, 21, 3, 4, 5, 6, 7, 8, 70, 150], 24, &file::dir())?,
        true => verdict::bits(&mut m, &session.texts[0][..900], &[9, 2, 21, 3, 4, 5, 6, 7, 8, 70, 150, 600], 24, &file::dir())?,
    };
    match &bits {
        Ok(lines) => println!("the bits: the same tokens, and every one of {lines} lines of the layers' hashes, under both sets"),
        Err(why) => println!("the bits: NOT the same: {why}"),
    }
    let judged = |j: &Judged| object([("gain", number(j.gain, 5)), ("noise", number(j.noise, 5)), ("half", number(j.half, 5)), ("again", number(j.again, 5)), ("runs", j.runs.into())]);
    let defaults = m.shape_set(0).texts();
    let mut json = vec![
        ("card", card_json(&m.card())),
        ("defaults", Json::Array(defaults.into_iter().map(Json::from).collect())),
        ("writes", judged(&writes)),
        ("reads", judged(&reads)),
        ("long", if session.long > 0 { judged(&long) } else { Json::Null }),
        ("passes", measured.passes.len().into()),
        ("pieces", measured.pieces.len().into()),
        ("long_pieces", measured.long.len().into()),
        ("extensions", added[0].into()),
        ("long_extensions", added[1].into()),
        ("seconds", number(measured.seconds, 1)),
    ];
    if let Err(why) = bits {
        json.push(("bits_differ", why.into()));
    }
    std::fs::write(out, Json::Object(json.into_iter().map(|(k, v)| (k.to_string(), v)).collect()).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    /// What a verdict comes to: a part kept with the other undecided keeps that part's entries and says the other could not
    /// be told; both settled, the defaults are best; a gain in one part with a clear loss in the other keeps nothing and is
    /// decided; an undecided part with nothing kept writes nothing and says why; a keep after the session went on takes
    /// the wider bar (verdict::Z_LATER).
    #[test]
    fn a_verdict_comes_to_a_state() {
        let j = |gain: f64, noise: f64| Judged { gain, noise, half: noise, again: 0.0, runs: 100 };
        let of = |w: Judged, r: Judged, look: usize| Decision::of(&Judgment { parts: [w, r], long: None, looks: [look, 0] });
        let kept_one = of(j(0.04, 0.005), j(0.015, 0.01), 0);
        assert!(kept_one.keep == [true, false, false] && kept_one.state == State::Tuned && kept_one.said.ends_with("; reading could not be told from 2% and keeps its defaults"), "{}", kept_one.said);
        let best = of(j(0.001, 0.004), j(-0.008, 0.007), 0);
        assert!(best.keep == [false; 3] && best.state == State::Checked && best.said.starts_with("the defaults are best here: writing +0.1% (noise 0.4%), reading -0.8% (noise 0.7%)"), "{}", best.said);
        let traded = of(j(0.05, 0.005), j(-0.04, 0.005), 0);
        assert!(traded.keep == [false; 3] && traded.state == State::Checked);
        let unsure = of(j(0.005, 0.004), j(0.01, 0.02), 9);
        assert!(unsure.keep == [false; 3] && unsure.state == State::None && unsure.said == "could not tell: writing +0.5% \u{b1} 0.4%, reading +1.0% \u{b1} 2.0% of the GPU's time saved: the interval spans 2%, after 9 rounds more of the session; nothing changed. Other programs at work make it wider: close them and tune again", "{}", unsure.said);
        // 3% less 0.8% clears 2% at the first judgment, and not at a later one (0.8% x 1.5).
        assert!(of(j(0.03, 0.008), j(0.0, 0.003), 0).keep[0] && !of(j(0.03, 0.008), j(0.0, 0.003), 1).keep[0]);
        // The long pieces: kept by their own judgment where no other part clearly lost, at their own judgment's bar; a
        // clear loss of theirs keeps nothing else either.
        let with_long = |long: Judged, looks: [usize; 2]| Decision::of(&Judgment { parts: [j(0.0, 0.003), j(0.001, 0.004)], long: Some(long), looks });
        let long = with_long(j(0.035, 0.006), [0, 0]);
        assert!(long.keep == [false, false, true] && long.state == State::Tuned && long.said == "kept: writing +0.0% (noise 0.3%), reading +0.1% (noise 0.4%), long pieces +3.5% (noise 0.6%) of the GPU's time saved", "{}", long.said);
        assert!(!with_long(j(0.03, 0.008), [0, 1]).keep[2] && with_long(j(0.03, 0.008), [1, 0]).keep[2]);
        let lost = Decision::of(&Judgment { parts: [j(0.04, 0.005), j(0.001, 0.004)], long: Some(j(-0.03, 0.005)), looks: [0, 0] });
        assert!(lost.keep == [false; 3] && lost.state == State::Checked);
        assert_eq!((group(Part::Step), group(Part::Kq), group(Part::Read), group(Part::Many), group(Part::Placed)), (0, 0, 1, 1, 2));
    }

    /// A stop that reaches the tune while a part runs makes the part's stop file within the watch's 100 ms; once the part
    /// is done, the watch ends without one.
    #[test]
    fn a_stop_is_passed_to_the_part() {
        let dir = std::env::temp_dir().join(format!("keyhole-tune-stop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (to, done, asked) = (dir.join("stop"), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let watch = {
            let (to, done, asked) = (to.clone(), done.clone(), asked.clone());
            std::thread::spawn(move || forward_stop(&to, &done, &|| asked.load(Ordering::Relaxed)))
        };
        std::thread::sleep(std::time::Duration::from_millis(250));
        assert!(!to.exists());
        asked.store(true, Ordering::Relaxed);
        watch.join().unwrap();
        assert!(to.exists());
        let _ = std::fs::remove_file(&to);
        let watch = {
            let (to, done) = (to.clone(), done.clone());
            std::thread::spawn(move || forward_stop(&to, &done, &|| false))
        };
        done.store(true, Ordering::Relaxed);
        watch.join().unwrap();
        assert!(!to.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
