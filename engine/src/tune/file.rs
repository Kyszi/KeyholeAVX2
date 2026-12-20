//! The tune file, `DATA/tune.json` (DATA as the app has it, app/common.mjs: %LOCALAPPDATA%\Keyhole on Windows, on Linux
//! $XDG_DATA_HOME/Keyhole where that is a full path, else ~/.local/share/Keyhole; KEYHOLE_TUNE_FILE=PATH names another
//! file). The engine reads it at every load and `engine tune` writes it; nothing passes it along.
//!
//! An entry is a tune of one card (its name and PCI numbers, and whether its subgroups' operations were on), one driver
//! and one model's kernels (`super::signature`): the shapes it keeps over the defaults, in the switches' syntax, each with
//! the hash of the sources of the kernels it names (`super::sources`), so that an engine whose kernel changed leaves that
//! entry out and keeps the others; the verdict that kept them; and its state, `tuned` (a set of its own) or `checked`
//! (the defaults were best). An entry made with another driver than the card has now is not taken: the defaults run until
//! `tune --check` passes again.
//!
//! The crash marker (`mark`): before the first load with a new tune, a file beside the tune file names it; once the load
//! and its first run are done it goes (`Marked::ran`), as it does where the load ends in an error of its own before that
//! run, or the process stops as asked with its GPU idle. A load that finds it there leaves the tune out and says so: a
//! tune whose first load ended the process (a crash, a lost device), hung its GPU, or failed in its first run
//! (`Marked::failed`, which writes why) stays off by itself.
//!
//! Two processes may write the file (a tune, and a load whose first run is done): each change reads it again under a
//! lock (the operating system's, on a file beside it, which ends with the process however it ends) and writes it in
//! full beside it, under a name of the process's own, before it takes its place (`update`). A file that does not read
//! is kept as tune.json.bad and written anew by the next change.

use super::{Card, Set, State};
use crate::json::{object, Json};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Which switch's syntax an entry's shape is in: KEYHOLE_STEP_SHAPES', KEYHOLE_READ_SHAPES', KEYHOLE_KQ_SHAPE's, the
/// placed kernels' (mma::placed::Asked) and the experts by expert's (kquant_many::Asked).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Step,
    Read,
    Kq,
    Placed,
    Many,
}

impl Part {
    pub const ALL: [Part; 5] = [Part::Step, Part::Read, Part::Kq, Part::Placed, Part::Many];

    pub fn word(self) -> &'static str {
        match self {
            Part::Step => "step",
            Part::Read => "read",
            Part::Kq => "kq",
            Part::Placed => "placed",
            Part::Many => "many",
        }
    }

    /// The part of this word.
    pub fn of(word: &str) -> Option<Part> {
        Part::ALL.into_iter().find(|p| p.word() == word)
    }
}

/// What a tune's verdict found: the median gain of writing and of reading with the tune's shapes against the defaults
/// (0.031: 3.1% less of the GPU's time), the spread of the defaults against themselves for each (the noise), and the
/// passes and pieces it judged on; where its session had long rounds (super::verdict::Session::long), the long pieces'
/// gain, noise and count.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Verdict {
    pub writes: f64,
    pub reads: f64,
    pub spread: [f64; 2],
    pub passes: usize,
    pub pieces: usize,
    pub long: Option<(f64, f64, usize)>,
}

/// A tune of a card, a driver and a model's kernels.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub card: Card,
    pub driver: String,
    /// The model's kernels' signature (`super::signature`), and the file it was tuned with, for people.
    pub model: String,
    pub file: String,
    pub state: State,
    /// Its entries in each switch's syntax, each with the hash of its kernels' sources (`super::sources::hash`).
    pub entries: Vec<(Part, String, String)>,
    /// The defaults it was judged against, as the five lists (`Part`; empty where every such kernel ran as built, or as
    /// its rule has it); the entry counts only while they are the defaults. A file written before the last two parts were
    /// has three, the last two then read as empty.
    pub defaults: [String; 5],
    pub verdict: Verdict,
    pub date: String,
    pub engine: String,
    /// Not yet loaded through a first reply (`mark`).
    pub fresh: bool,
}

impl Entry {
    /// Its entries whose kernels' sources are as they were (`hash` gives this engine's), as a set to go over the
    /// defaults, and those left out.
    pub fn verified(&self, hash: &dyn Fn(Part, &str) -> Option<String>) -> (Set, Vec<String>) {
        let (mut kept, mut left): ([Vec<&str>; 5], Vec<String>) = (Default::default(), vec![]);
        for (part, entry, was) in &self.entries {
            match hash(*part, entry).is_some_and(|now| &now == was) {
                true => kept[*part as usize].push(entry),
                false => left.push(entry.clone()),
            }
        }
        let texts = kept.map(|k| k.join(","));
        let set = Set::parse([&texts[0], &texts[1], &texts[2], &texts[3], &texts[4]].map(String::as_str)).unwrap_or_else(|e| {
            left.push(format!("(the file's entries do not read: {e})"));
            Set::default()
        });
        (set, left)
    }

    /// Its gains in words, as the load says them.
    pub fn gains(&self) -> String {
        let v = &self.verdict;
        match v.long {
            None => format!("writing {:+.1}%, reading {:+.1}% of the GPU's time saved, the noise {:.1}% and {:.1}%", 1e2 * v.writes, 1e2 * v.reads, 1e2 * v.spread[0], 1e2 * v.spread[1]),
            Some((long, noise, _)) => format!("writing {:+.1}%, reading {:+.1}%, long pieces {:+.1}% of the GPU's time saved, the noise {:.1}%, {:.1}% and {:.1}%", 1e2 * v.writes, 1e2 * v.reads, 1e2 * long, 1e2 * v.spread[0], 1e2 * v.spread[1], 1e2 * noise),
        }
    }

    /// What the crash marker names it by.
    pub fn id(&self) -> String {
        format!("{:04x}:{:04x}:{}:{}:{}", self.card.vendor, self.card.device, self.model, self.driver, self.date)
    }

    /// The entry as the file holds it.
    pub fn to_json(&self) -> Json {
        let card = object([("name", self.card.name.as_str().into()), ("vendor", (self.card.vendor as usize).into()), ("device", (self.card.device as usize).into()), ("subgroups", (self.card.subgroups as usize).into())]);
        let list = |part: Part| Json::Array(self.entries.iter().filter(|e| e.0 == part).map(|e| object([("entry", e.1.as_str().into()), ("source", e.2.as_str().into())])).collect());
        let number = |x: f64| Json::Number(format!("{x:.5}"));
        let v = &self.verdict;
        let mut verdict = vec![("writes", number(v.writes)), ("reads", number(v.reads)), ("spread_writes", number(v.spread[0])), ("spread_reads", number(v.spread[1])), ("passes", v.passes.into()), ("pieces", v.pieces.into())];
        if let Some((long, noise, pieces)) = v.long {
            verdict.extend([("long", number(long)), ("spread_long", number(noise)), ("long_pieces", pieces.into())]);
        }
        let verdict = Json::Object(verdict.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
        object([
            ("card", card),
            ("driver", self.driver.as_str().into()),
            ("model", self.model.as_str().into()),
            ("file", self.file.as_str().into()),
            ("state", self.state.word().into()),
            ("step", list(Part::Step)),
            ("read", list(Part::Read)),
            ("kq", list(Part::Kq)),
            ("placed", list(Part::Placed)),
            ("many", list(Part::Many)),
            ("defaults", Json::Array(self.defaults.iter().map(|d| d.as_str().into()).collect())),
            ("verdict", verdict),
            ("date", self.date.as_str().into()),
            ("engine", self.engine.as_str().into()),
            ("fresh", Json::Bool(self.fresh)),
        ])
    }

    fn from_json(j: &Json) -> Option<Entry> {
        let s = |j: &Json, key: &str| j.get(key).and_then(|v| v.str()).map(str::to_string);
        let n = |j: &Json, key: &str| j.get(key).and_then(|v| v.number());
        let c = j.get("card")?;
        let card = Card { name: s(c, "name")?, vendor: n(c, "vendor")? as u32, device: n(c, "device")? as u32, driver: s(j, "driver")?, subgroups: n(c, "subgroups").unwrap_or(0.0) as u32 };
        let state = match s(j, "state")?.as_str() {
            "tuned" => State::Tuned,
            "checked" => State::Checked,
            _ => return None,
        };
        let mut entries = vec![];
        for part in Part::ALL {
            if let Some(Json::Array(items)) = j.get(part.word()) {
                for item in items {
                    entries.push((part, s(item, "entry")?, s(item, "source")?));
                }
            }
        }
        let defaults = match j.get("defaults") {
            Some(Json::Array(d)) if d.len() == 3 || d.len() == 5 => [0, 1, 2, 3, 4].map(|i| d.get(i).and_then(Json::str).unwrap_or_default().to_string()),
            _ => Default::default(),
        };
        let v = j.get("verdict")?;
        let long = n(v, "long").zip(n(v, "spread_long")).map(|(long, noise)| (long, noise, n(v, "long_pieces").unwrap_or(0.0) as usize));
        let verdict = Verdict { writes: n(v, "writes")?, reads: n(v, "reads")?, spread: [n(v, "spread_writes")?, n(v, "spread_reads")?], passes: n(v, "passes").unwrap_or(0.0) as usize, pieces: n(v, "pieces").unwrap_or(0.0) as usize, long };
        Some(Entry { driver: card.driver.clone(), card, model: s(j, "model")?, file: s(j, "file").unwrap_or_default(), state, entries, defaults, verdict, date: s(j, "date")?, engine: s(j, "engine").unwrap_or_default(), fresh: j.get("fresh").is_some_and(|f| f == &Json::Bool(true)) })
    }
}

/// The folder of what the app keeps for this PC's user, as app/common.mjs has it.
pub fn data() -> PathBuf {
    let home = || PathBuf::from(std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).unwrap_or_default());
    let base = match cfg!(windows) {
        true => std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|| home().join(".local").join("share")),
        false => std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).filter(|p| p.is_absolute()).unwrap_or_else(|| home().join(".local").join("share")),
    };
    base.join("Keyhole")
}

/// The tune file: KEYHOLE_TUNE_FILE's, else DATA/tune.json.
pub fn path() -> PathBuf {
    std::env::var_os("KEYHOLE_TUNE_FILE").map(PathBuf::from).unwrap_or_else(|| data().join("tune.json"))
}

/// The folder of the tune file, where `engine tune` keeps its other files (its log, its parts' findings).
pub fn dir() -> PathBuf {
    path().parent().map_or_else(data, |d| d.to_path_buf())
}

/// A file beside the tune file: its name with `more` after it (tune.json.first-load, tune.json.lock, ...).
fn beside(p: &Path, more: &str) -> PathBuf {
    p.with_file_name(format!("{}.{more}", p.file_name().map_or("tune.json".into(), |n| n.to_string_lossy().to_string())))
}

/// The crash marker, beside the tune file.
fn marker() -> PathBuf {
    beside(&path(), "first-load")
}

/// The file's text; None where there is no file.
fn text_of(p: &Path) -> Result<Option<String>, String> {
    match std::fs::read_to_string(p) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", p.display())),
    }
}

/// The entries of a tune file's text; why not, where it does not read as one.
fn entries_in(p: &Path, text: &str) -> Result<Vec<Entry>, String> {
    let j = Json::parse(text).map_err(|e| format!("{} does not read as JSON: {e}", p.display()))?;
    match j.get("entries") {
        Some(Json::Array(all)) => Ok(all.iter().filter_map(Entry::from_json).collect()),
        _ => Err(format!("{} has no list of entries", p.display())),
    }
}

/// The file's entries; none where there is no file. An error where it does not read as a tune file.
pub fn read() -> Result<Vec<Entry>, String> {
    let p = path();
    text_of(&p)?.map_or(Ok(vec![]), |text| entries_in(&p, &text))
}

/// The tune file's lock (`update`): the operating system's lock of a file beside it (LockFileEx on Windows, flock on
/// Linux), held by one process at a time and let go when its handle closes, as it does however the process ends; so no
/// lock is ever left behind to break. The file itself stays.
struct Lock(std::fs::File);

impl Lock {
    /// The lock of the tune file `p`, once no other process holds it: asked again every 50 ms for 10 s.
    fn take(p: &Path) -> Result<Lock, String> {
        let at = beside(p, "lock");
        let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&at).map_err(|e| format!("{}: {e}", at.display()))?;
        let t0 = Instant::now();
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(Lock(file)),
                Err(std::fs::TryLockError::WouldBlock) if t0.elapsed() < Duration::from_secs(10) => std::thread::sleep(Duration::from_millis(50)),
                Err(std::fs::TryLockError::WouldBlock) => return Err(format!("{} is held by another process: the tune file was left as it was", at.display())),
                Err(std::fs::TryLockError::Error(e)) => return Err(format!("{}: {e}", at.display())),
            }
        }
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// The tune file's part this process is writing (`update_at`), until it takes the file's place.
static WRITING: Mutex<Option<PathBuf>> = Mutex::new(None);

/// What a stop as asked does before the process ends (gpu::stop::before_end): the part of the tune file this process
/// was writing goes (the file is as it was); and where the GPU was idle, the crash marker of a new tune's first load
/// (`stopped_as_asked`). A GPU still busy 2 s after the stop may run a kernel of the tune that hangs: the marker stays.
fn on_stop(idle: bool) {
    if let Some(part) = WRITING.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = std::fs::remove_file(part);
    }
    if idle {
        stopped_as_asked();
    }
}

/// The tune file changed by `change`: read again under its lock (`Lock`), so that two processes that write it lose
/// neither's change, and written in full beside it under a name of this process's own, then put in its place. A file
/// that does not read as a tune file is kept as tune.json.bad and written anew: the second value says so.
pub fn update<T>(change: impl FnOnce(&mut Vec<Entry>) -> T) -> Result<(T, Option<String>), String> {
    update_at(&path(), change)
}

/// `update` of the tune file `p`.
fn update_at<T>(p: &Path, change: impl FnOnce(&mut Vec<Entry>) -> T) -> Result<(T, Option<String>), String> {
    let p = p.to_path_buf();
    if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let _lock = Lock::take(&p)?;
    let text = text_of(&p)?;
    let (mut entries, note) = match text.as_deref().map(|text| entries_in(&p, text)) {
        None => (vec![], None),
        Some(Ok(entries)) => (entries, None),
        Some(Err(why)) => {
            let bad = beside(&p, "bad");
            std::fs::rename(&p, &bad).map_err(|e| format!("{why}, and it could not be kept as {}: {e}", bad.display()))?;
            (vec![], Some(format!("{why}: it is kept as {}, and the tune file was written anew", bad.display())))
        }
    };
    let out = change(&mut entries);
    if text.is_some() || note.is_some() || !entries.is_empty() {
        let body = object([("version", 1usize.into()), ("entries", Json::Array(entries.iter().map(Entry::to_json).collect()))]).to_string();
        let part = beside(&p, &format!("part-{}", std::process::id()));
        crate::gpu::stop::before_end(on_stop);
        *WRITING.lock().unwrap_or_else(|e| e.into_inner()) = Some(part.clone());
        let written = std::fs::write(&part, body + "\n").map_err(|e| format!("{}: {e}", part.display())).and_then(|_| std::fs::rename(&part, &p).map_err(|e| format!("{}: {e}", p.display())));
        if written.is_err() {
            let _ = std::fs::remove_file(&part);
        }
        *WRITING.lock().unwrap_or_else(|e| e.into_inner()) = None;
        written?;
    }
    Ok((out, note))
}

/// The entry of this card (its subgroups' operations as they are) and model, if the file has one.
pub fn find<'a>(entries: &'a [Entry], card: &Card, model: &str) -> Option<&'a Entry> {
    entries.iter().find(|e| e.card.vendor == card.vendor && e.card.device == card.device && e.card.name == card.name && e.card.subgroups == card.subgroups && e.model == model)
}

/// `entries` with `entry` in the place of the one of its card and model, if there was one.
pub fn put(entries: &mut Vec<Entry>, entry: Entry) {
    entries.retain(|e| !(e.card.vendor == entry.card.vendor && e.card.device == entry.card.device && e.card.name == entry.card.name && e.card.subgroups == entry.card.subgroups && e.model == entry.model));
    entries.push(entry);
}

/// The entries of this card and model taken out of the file (`tune --forget`), of any subgroups; whether there was one,
/// and `update`'s note.
pub fn forget(card: &Card, model: &str) -> Result<(bool, Option<String>), String> {
    update(|entries| {
        let before = entries.len();
        entries.retain(|e| !(e.card.vendor == card.vendor && e.card.device == card.device && e.card.name == card.name && e.model == model));
        entries.len() != before
    })
}

/// The id of the entry whose marker this process wrote (`mark`), and its tune file, until it goes.
static MARKED: Mutex<Option<(String, PathBuf)>> = Mutex::new(None);

/// How a load with `entry` ended where the marker names it: "ended before its first run" (a crash, a lost device, a GPU
/// that hung, a kill), or what its first run failed of (`Marked::failed`); None where the marker does not name it.
pub fn stopped(entry: &Entry) -> Option<String> {
    let named = std::fs::read_to_string(marker()).ok().filter(|_| entry.fresh)?;
    let mut lines = named.lines();
    (lines.next().map(str::trim) == Some(entry.id().as_str())).then(|| lines.next().map(str::trim).filter(|why| !why.is_empty()).unwrap_or("ended before its first run").to_string())
}

/// The crash marker of a load that takes a new tune (`mark`). The load takes it away once it and its first run are done
/// (`ran`; dropped where that run was less than whole, so that the tune stays new); it goes too where the load ends in an
/// error of its own before that run (dropped, not in a panic) and where
/// the process stops as asked with its GPU idle (gpu::stop::before_end). A crash, a lost device, a panic, a hung GPU or a
/// first run that failed (`failed`) leave it: the next load leaves the tune out.
pub struct Marked {
    id: String,
    file: PathBuf,
    kept: bool,
}

impl Marked {
    /// The load and its first run done: the entry is no longer new, and the marker goes.
    pub fn ran(self) {
        let id = self.id.clone();
        if let Err(e) = update_at(&self.file, |entries| entries.iter_mut().filter(|e| e.id() == id).for_each(|e| e.fresh = false)) {
            eprintln!("tune: {e}");
        }
    }

    /// The first run with the tune failed (`why`): as a crash, the marker stays, now with why, and the next load leaves the
    /// tune out and says so (`stopped`).
    pub fn failed(mut self, why: &str) {
        let _ = std::fs::write(beside(&self.file, "first-load"), format!("{}\nfailed in its first run ({})", self.id, why.replace('\n', " ")));
        let mut marked = MARKED.lock().unwrap_or_else(|e| e.into_inner());
        if marked.as_ref().is_some_and(|m| m.0 == self.id) {
            *marked = None; // a stop from now on leaves it too
        }
        self.kept = true;
    }
}

impl Drop for Marked {
    fn drop(&mut self) {
        if !self.kept && !std::thread::panicking() {
            unmark(&self.id, &self.file);
        }
    }
}

/// The marker of the tune file `file` taken away where it names `id`, the entry this process marked.
fn unmark(id: &str, file: &Path) {
    let mut marked = MARKED.lock().unwrap_or_else(|e| e.into_inner());
    if marked.as_ref().is_some_and(|m| m.0 == id) {
        let marker = beside(file, "first-load");
        if std::fs::read_to_string(&marker).is_ok_and(|named| named.lines().next().map(str::trim) == Some(id)) {
            let _ = std::fs::remove_file(marker);
        }
        *marked = None;
    }
}

/// A stop asked while the load with a new tune or its first run was under way: the marker this process wrote goes.
fn stopped_as_asked() {
    let marked = MARKED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some((id, file)) = marked {
        unmark(&id, &file);
    }
}

/// The marker written before the first load with a new tune, `entry`; None where it could not be written.
pub fn mark(entry: &Entry) -> Option<Marked> {
    mark_at(&path(), entry)
}

/// `mark` beside the tune file `file`.
fn mark_at(file: &Path, entry: &Entry) -> Option<Marked> {
    let id = entry.id();
    std::fs::write(beside(file, "first-load"), &id).ok()?;
    *MARKED.lock().unwrap_or_else(|e| e.into_inner()) = Some((id.clone(), file.to_path_buf()));
    crate::gpu::stop::before_end(on_stop);
    Some(Marked { id, file: file.to_path_buf(), kept: false })
}

/// The marker of an earlier load with a tune of this card and model taken away (a new tune, a check, or the tune
/// forgotten), where the marker names one: another model's first load may be under way in another process.
pub fn clear_marker(card: &Card, model: &str) {
    let of = format!("{:04x}:{:04x}:{model}:", card.vendor, card.device);
    if std::fs::read_to_string(marker()).is_ok_and(|named| named.starts_with(&of)) {
        let _ = std::fs::remove_file(marker());
    }
}

/// Today's date, as YYYY-MM-DD (UTC).
pub fn today() -> String {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() / 86_400) as i64;
    // Howard Hinnant's days-to-civil.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    format!("{:04}-{m:02}-{d:02}", yoe + era * 400 + (m <= 2) as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_reads_as_it_is_written() {
        let card = Card { name: "AMD Radeon RX 7900 GRE".into(), vendor: 0x1002, device: 0x744C, driver: "AMD proprietary driver 25.12.1".into(), subgroups: 0 };
        let e = Entry {
            driver: card.driver.clone(),
            card,
            model: "0123456789abcdef".into(),
            file: "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf".into(),
            state: State::Tuned,
            entries: vec![
                (Part::Step, "q8:260x8192@2+4=2x2a2".into(), "aa".into()),
                (Part::Read, "q8@256=16x4x8".into(), "bb".into()),
                (Part::Kq, "out:q4k=16x4".into(), "cc".into()),
                (Part::Placed, "q8@8192:few=64x32x2x2".into(), "dd".into()),
                (Part::Many, "gate=16x1x256/w4".into(), "ee".into()),
            ],
            defaults: ["back=4".into(), String::new(), "out=16x2".into(), String::new(), "gate=16x1x512/w8,down=16x1x512/w8".into()],
            verdict: Verdict { writes: 0.031, reads: -0.004, spread: [0.006, 0.011], passes: 120, pieces: 18, long: Some((0.025, 0.004, 36)) },
            date: "2026-12-19".into(),
            engine: "0.1.20".into(),
            fresh: true,
        };
        let again = Entry::from_json(&Json::parse(&e.to_json().to_string()).unwrap()).unwrap();
        assert_eq!(again, e);
        let (set, left) = e.verified(&|part, entry| Some(match (part, entry) {
            (Part::Step, _) => "aa".into(),
            (Part::Read, _) => "bb".into(),
            (Part::Many, _) => "ee".into(),
            _ => "changed".into(),
        }));
        assert_eq!((set.texts(), left), (["q8:260x8192@2+4=2x2a2".to_string(), "q8@256=16x4x8".into(), String::new(), String::new(), "gate=16x1x256/w4".into()], vec!["out:q4k=16x4".to_string(), "q8@8192:few=64x32x2x2".into()]));
        // An entry of a file written before the placed kernels' and the experts by expert's parts: its three defaults, the
        // two others empty.
        let mut old = e.to_json();
        if let Json::Object(fields) = &mut old {
            fields.retain(|(k, _)| k != "placed" && k != "many");
            fields.iter_mut().filter(|(k, _)| k == "defaults").for_each(|(_, v)| *v = Json::Array(vec!["back=4".into(), "".into(), "out=16x2".into()]));
        }
        let read = Entry::from_json(&old).unwrap();
        assert_eq!((read.defaults.clone(), read.entries.len()), (["back=4".to_string(), String::new(), "out=16x2".into(), String::new(), String::new()], 3));
        assert_eq!(today().len(), 10);
    }

    fn an_entry(device: u32, fresh: bool) -> Entry {
        let card = Card { name: "a card".into(), vendor: 0x1002, device, driver: "1.0".into(), subgroups: 0 };
        Entry { driver: card.driver.clone(), card, model: "m".into(), file: String::new(), state: State::Tuned, entries: vec![], defaults: Default::default(), verdict: Verdict::default(), date: "2026-12-19".into(), engine: String::new(), fresh }
    }

    /// Writers of the tune file: eight at once lose none of their entries; a file that does not read is kept aside and
    /// written anew; the crash marker goes where a load's first run is done (and the entry is no longer new), and where
    /// the load ended in an error of its own.
    #[test]
    fn the_tune_file_keeps_every_writer_s_change() {
        let dir = std::env::temp_dir().join(format!("keyhole-tune-file-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tune.json");
        let threads: Vec<_> = (0..8u32).map(|i| {
            let file = file.clone();
            std::thread::spawn(move || update_at(&file, |all| put(all, an_entry(i, false))).unwrap())
        }).collect();
        threads.into_iter().for_each(|t| t.join().unwrap().1.iter().for_each(|note| panic!("{note}")));
        let read_back = |file: &Path| entries_in(file, &std::fs::read_to_string(file).unwrap()).unwrap();
        assert_eq!(read_back(&file).len(), 8);
        // The lock is let go with its handle: another takes it at once, and no part of a writer is left.
        drop(Lock::take(&file).unwrap());
        assert!(std::fs::read_dir(&dir).unwrap().all(|f| !f.unwrap().file_name().to_string_lossy().contains("part-")));
        std::fs::write(&file, "{ not json").unwrap();
        let (_, note) = update_at(&file, |all| put(all, an_entry(9, true))).unwrap();
        assert!(note.is_some_and(|n| n.contains("tune.json.bad")) && beside(&file, "bad").exists() && read_back(&file).len() == 1);
        // The marker: written, then gone once the first run is done, the entry no longer new.
        let marker = beside(&file, "first-load");
        let marked = mark_at(&file, &an_entry(9, true)).unwrap();
        assert!(marker.exists());
        marked.ran();
        assert!(!marker.exists() && read_back(&file).iter().all(|e| !e.fresh));
        // A load that ends in an error of its own drops it: gone too.
        drop(mark_at(&file, &an_entry(9, true)).unwrap());
        assert!(!marker.exists());
        // A first run that failed: the marker stays, and says why.
        mark_at(&file, &an_entry(9, true)).unwrap().failed("token 1000 is not in the vocabulary");
        let named = std::fs::read_to_string(&marker).unwrap();
        assert!(named.starts_with(&an_entry(9, true).id()) && named.ends_with("failed in its first run (token 1000 is not in the vocabulary)"), "{named}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
