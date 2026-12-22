//! The rows the CPU reads from the model's file: each token's embedding and its n-gram rows.

use super::*;
#[cfg(target_os = "linux")]
use crate::store::SeekReadExt as _;

/// Reads of the embedding and n-gram rows at once, each on its own unbuffered handle (`rows`).
/// A read of a page waits some 150 us for the drive, so the reads in flight set the pace: a
/// pair of Qwen4-35B-A3B's pieces (2,048 positions, 32,768 rows of its n-gram table) waited
/// 320 to 520 ms for them before its first layer with 16.
const ROW_READS: usize = 64;
pub(super) const PAGE: usize = 4096;
/// Whether a read ahead whose tokens begin a later list is kept and extended by the rest
/// (`RowReads::extend`): a pass's drafts come one by one, and each draft's read ahead had dropped
/// the reads before it and started them all again; the last draft's never came before the
/// checking run, which dropped them once more and started its own (`Qwen4::rows_ask`).
/// KEYHOLE_ROWS_EXTEND=0: as before.
pub(super) fn extending() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_ROWS_EXTEND").map_or(true, |v| v != "0"))
}

/// KEYHOLE_ROWS_EXTEND=check: where a run takes reads begun ahead, the rows they read, in order,
/// held against those it would ask for itself (`RowReads::asked`); a difference stops the engine.
fn checking_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_ROWS_EXTEND").is_some_and(|v| v == "check"))
}

/// RAM that holds n-gram rows read before (`Held`), in MB. A text repeats its n-grams: of a session's rows in reads of 43
/// to 3,000 tokens, 46 to 60% were neither asked for twice in the read nor by the 8,000 to 27,000 tokens before it.
/// KEYHOLE_ROWS_CACHE=N: N MB instead (0: none, as before); KEYHOLE_ROWS_CACHE=check: rows held are read all the same,
/// and a difference stops the engine.
const HELD_MB: usize = 64;
fn held_mb() -> usize {
    static MB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MB.get_or_init(|| std::env::var("KEYHOLE_ROWS_CACHE").ok().and_then(|v| v.parse().ok()).unwrap_or(HELD_MB))
}
fn checking_held() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_ROWS_CACHE").is_some_and(|v| v == "check"))
}

/// Whether `batch` asks for its first run's n-gram rows as it is entered, before the room, the moves and the embedding,
/// and a pair's first piece takes its rows without waiting for the second's. KEYHOLE_ROWS_EARLY=0: as before.
pub(super) fn early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_ROWS_EARLY").is_none_or(|v| v != "0"))
}

/// An n-gram, by its hash, and whether it is of three tokens: the heads of its size take their rows by the hash alone
/// (`Ngram::places`), so two n-grams of one size and hash have the same rows.
pub(super) type Gram = (u64, bool);

/// A hasher for `Gram`s, whose hashes are products already: one multiplication more, its high bits folded down.
#[derive(Default)]
struct GramHasher(u64);
impl std::hash::Hasher for GramHasher {
    fn write(&mut self, _: &[u8]) {
        unreachable!("a gram is a number and a flag");
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_u8(&mut self, n: u8) {
        self.write_u64(n as u64 + 1);
    }
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}
type GramMap<T> = std::collections::HashMap<Gram, T, std::hash::BuildHasherDefault<GramHasher>>;

/// The rows of n-grams read before, as the file stores them, a gram's end to end in a place of its own. Once full, a new
/// gram takes the first place in turn whose gram was not asked for since the turn before (a clock).
struct Held {
    one: usize,       // bytes of a gram's rows
    most: usize,      // grams it holds at most
    rows: Vec<u8>,    // [place][one]
    of: Vec<Gram>,    // the gram in each place
    used: Vec<bool>,  // asked for since the hand passed
    at: GramMap<u32>, // each gram's place
    hand: usize,
}

impl Held {
    fn new(one: usize, bytes: usize) -> Held {
        Held { one, most: bytes / one.max(1), rows: vec![], of: vec![], used: vec![], at: GramMap::default(), hand: 0 }
    }

    /// The gram's rows, if they are held.
    fn get(&mut self, gram: Gram) -> Option<&[u8]> {
        let place = *self.at.get(&gram)? as usize;
        self.used[place] = true;
        Some(&self.rows[place * self.one..][..self.one])
    }

    /// Holds the gram's rows.
    fn put(&mut self, gram: Gram, rows: &[u8]) {
        if self.most == 0 || self.at.contains_key(&gram) {
            return;
        }
        if self.of.len() < self.most {
            self.at.insert(gram, self.of.len() as u32);
            (self.of.push(gram), self.used.push(false), self.rows.extend_from_slice(rows));
            return;
        }
        while std::mem::take(&mut self.used[self.hand]) {
            self.hand = (self.hand + 1) % self.most;
        }
        let place = self.hand;
        self.hand = (place + 1) % self.most;
        self.at.remove(&std::mem::replace(&mut self.of[place], gram));
        self.at.insert(gram, place as u32);
        self.rows[place * self.one..][..self.one].copy_from_slice(rows);
    }
}

/// Tasks of the pool a piece's embedding rows from the table in RAM and its n-gram rows are decoded over (`rows_ask`,
/// `rows_take`), from TABLE_TASKS_FROM tokens on.
const TABLE_TASKS: usize = 16;
const TABLE_TASKS_FROM: usize = 256;

/// A row of the embedding table of type `typ`, `d` weights stored as the file has them, to its weights: each ggml's f32
/// value (kquants.rs, cpu.rs).
fn embed_row_of(typ: u32, d: usize, row: &[u8]) -> Vec<f32> {
    match crate::kquants::Kq::of(typ) {
        Some(kq) => {
            let mut weights = vec![0f32; d];
            kq.dequantize(row, &mut weights);
            weights
        }
        None if typ == gguf::IQ4_NL => cpu::iq4nl_row(row),
        // A bf16 is the high half of its f32 (ggml's GGML_BF16_TO_FP32).
        None if typ == gguf::BF16 => row.chunks_exact(2).map(|h| f32::from_bits((u16::from_le_bytes([h[0], h[1]]) as u32) << 16)).collect(),
        None => cpu::q8_row(row),
    }
}

/// A page of the file, aligned as unbuffered reads need.
#[repr(C, align(4096))]
struct Page([u8; PAGE]);

/// The reads of the embedding and n-gram rows (`Qwen4::rows_ask`): ROW_READS threads, each with
/// an unbuffered handle of its own on the file (Windows serializes the reads made through one
/// synchronous handle). `start` returns at once and `finish` waits for the last of them: a
/// step's n-gram rows are on their way while its first layer runs, and they are not on the
/// experts' pool, which that layer needs.
///
/// A thread takes its next read by an atomic count and puts what it read straight into its
/// place, so that reads started ahead and not wanted can be dropped at once (`cancel`). That
/// is not what sets their pace: in a read of Qwen4-35B-A3B, 64 threads gave some 105,000 reads
/// a second with a lock around each taking and each putting and as many without (16, 128 and
/// 256 threads no more), where the drive gives 250,000 to 268,000 to 64 threads alone (`kbench
/// pages`): the experts read beside them took the rest. In the file's order (`send`), and with the
/// experts nobody waits for read behind them (`Qwen4::send_back_behind`), the threads get the
/// drive's own 250,000 to 276,000. The next run's are read ahead all the same (`Qwen4::rows_ahead`).
pub(super) struct RowReads {
    line: std::sync::Arc<RowLine>,
    /// The reads in flight were started ahead (`Qwen4::rows_ahead`): for these tokens, after these
    /// two (the n-gram context); `rows_ask` takes them where it is asked for the same.
    ahead: std::sync::Mutex<Option<(Vec<u32>, [Option<u32>; 2])>>,
    /// The tokens the caller's next call of `batch` starts with (`Qwen4::batch_next`).
    next: std::sync::Mutex<(Vec<u32>, usize)>,
    /// The grams of the batches in flight, in order, as asked for (`checking_rows`).
    asked: std::sync::Mutex<Vec<Gram>>,
    /// The rows of grams read before; none until the first gram is asked for.
    held: std::sync::Mutex<Option<Held>>,
    threads: usize,
    path: std::path::PathBuf, // the file
    /// A span of the file being read by a thread of its own (`span_ahead`): where, and the thread.
    span: std::sync::Mutex<Option<(u64, std::thread::JoinHandle<io::Result<Vec<u8>>>)>>,
}

/// What the threads share: the reads started last (`Batch`, with those that extend them,
/// `RowReads::extend`) and their number, whether the model is gone, a wake for the threads, and
/// one for `finish`.
struct RowLine {
    now: std::sync::Mutex<(u64, Vec<std::sync::Arc<Batch>>, bool)>,
    wake: std::sync::Condvar,
    done: (std::sync::Mutex<()>, std::sync::Condvar),
    last: std::sync::Mutex<(usize, usize, usize, f64)>, // of the reads `finish` took last: how many were read, asked for and held in RAM, and the seconds they took
}

/// One start's reads: each (where in the file, bytes, where in `got`), the next to take, how
/// many are not done, what they read, the rows asked for again (where in `got` the first is,
/// where this one goes, bytes), and the first error.
struct Batch {
    reads: Vec<(u64, usize, usize)>,
    next: std::sync::atomic::AtomicUsize,
    left: std::sync::atomic::AtomicUsize,
    got: std::cell::UnsafeCell<Vec<u8>>,
    len: usize, // its bytes
    at: *mut u8, // where `got`'s bytes are
    again: Vec<(usize, usize, usize)>,
    fresh: Vec<(Gram, usize)>, // the grams read, each with where in `got` its rows are: held from then on
    asked: usize,              // the rows asked for
    held: usize,               // of them those that RAM held
    against: Vec<(usize, Vec<u8>)>, // KEYHOLE_ROWS_CACHE=check: rows that RAM held, and where in `got` the file's are
    failed: std::sync::Mutex<Option<io::Error>>,
    began: Instant, // when `start` asked for them
    ended: std::sync::Mutex<Option<Instant>>, // when the last was done
}

// Safety: `got` is written only at the places of reads, each taken by one thread once (`next`),
// and read only by `finish` once `left` says every read is done.
unsafe impl Sync for Batch {}
unsafe impl Send for Batch {}

impl RowReads {
    pub(super) fn new(path: &Path) -> io::Result<RowReads> {
        use std::sync::atomic::Ordering;
        let line = std::sync::Arc::new(RowLine { now: std::sync::Mutex::new((0, vec![], false)), wake: std::sync::Condvar::new(), done: (std::sync::Mutex::new(()), std::sync::Condvar::new()), last: std::sync::Mutex::new((0, 0, 0, 0.0)) });
        // KEYHOLE_ROW_READS=N: N threads instead (to compare).
        let threads = std::env::var("KEYHOLE_ROW_READS").ok().and_then(|v| v.parse().ok()).unwrap_or(ROW_READS);
        for _ in 0..threads {
            let file = crate::store::open_unbuffered(path)?;
            let line = line.clone();
            std::thread::spawn(move || {
                // A row of today's models spans two pages at most; a longer one (a wider model's) gets more, kept.
                let mut pages: Vec<Page> = (0..2).map(|_| Page([0; PAGE])).collect();
                let mut seen = 0;
                loop {
                    // Every batch in flight, in order: one that extends another is taken after it,
                    // so that each is read to its end whichever a thread woke for.
                    let batches = {
                        let mut now = line.now.lock().unwrap();
                        while now.0 == seen && !now.2 {
                            now = line.wake.wait(now).unwrap();
                        }
                        if now.2 {
                            return;
                        }
                        seen = now.0;
                        now.1.clone() // none: finished before this thread woke, every read taken
                    };
                    for batch in &batches {
                        loop {
                            let i = batch.next.fetch_add(1, Ordering::Relaxed);
                            let Some(&(at, n, to)) = batch.reads.get(i) else { break };
                            let skew = (at % PAGE as u64) as usize;
                            let span = (skew + n).div_ceil(PAGE);
                            if span > pages.len() {
                                pages.resize_with(span, || Page([0; PAGE]));
                            }
                            // Safety: the pages are one allocation of plain bytes, aligned as unbuffered reads need.
                            let buffer = unsafe { std::slice::from_raw_parts_mut(pages.as_mut_ptr() as *mut u8, span * PAGE) };
                            match file.seek_read(buffer, at - skew as u64) {
                                // Safety: these n bytes at `to` are this read's alone (`Batch`).
                                Ok(got) if got >= skew + n => unsafe { std::ptr::copy_nonoverlapping(buffer[skew..].as_ptr(), batch.at.add(to), n) },
                                Ok(got) => *batch.failed.lock().unwrap() = Some(io::Error::new(io::ErrorKind::UnexpectedEof, format!("{got} bytes at {at}"))),
                                Err(e) => *batch.failed.lock().unwrap() = Some(e),
                            }
                            if batch.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                                *batch.ended.lock().unwrap() = Some(Instant::now());
                                let _done = line.done.0.lock().unwrap();
                                line.done.1.notify_all();
                            }
                        }
                    }
                }
            });
        }
        Ok(RowReads { line, ahead: std::sync::Mutex::new(None), next: std::sync::Mutex::new((vec![], 0)), asked: std::sync::Mutex::new(vec![]), held: std::sync::Mutex::new(None), threads, path: path.to_path_buf(), span: std::sync::Mutex::new(None) })
    }

    /// Waits until every read of these batches is done.
    fn wait(&self, batches: &[std::sync::Arc<Batch>]) {
        let mut done = self.line.done.0.lock().unwrap();
        for batch in batches {
            while batch.left.load(std::sync::atomic::Ordering::Acquire) > 0 {
                done = self.line.done.1.wait(done).unwrap();
            }
        }
    }

    /// Drops the reads started last that no thread has taken yet (those of a run that failed half
    /// way, or read ahead for tokens that did not come), and waits for the ones being read.
    fn cancel(&self) {
        use std::sync::atomic::Ordering;
        let batches = self.line.now.lock().unwrap().1.clone();
        for batch in &batches {
            let len = batch.reads.len();
            let untaken = len - batch.next.swap(len, Ordering::AcqRel).min(len);
            if untaken > 0 && batch.left.fetch_sub(untaken, Ordering::AcqRel) == untaken {
                let _done = self.line.done.0.lock().unwrap();
                self.line.done.1.notify_all();
            }
        }
        self.wait(&batches);
        *self.ahead.lock().unwrap() = None;
    }

    /// Starts these reads (where in the file, bytes), dropping those started before and not
    /// taken (`cancel`).
    fn start(&self, reads: &[(u64, usize)]) {
        self.cancel();
        self.publish(reads);
    }

    /// A batch of these reads for the threads, in place of those in flight.
    fn publish(&self, reads: &[(u64, usize)]) {
        let starts = reads.iter().scan(0, |at, &(_, n)| Some(std::mem::replace(at, *at + n)));
        // A row asked for again is read once, and copied where the others go once it is (`finish`).
        let mut first: std::collections::HashMap<(u64, usize), usize> = std::collections::HashMap::new();
        let (mut waiting, mut again) = (vec![], vec![]);
        for (&(at, n), to) in reads.iter().zip(starts) {
            match first.entry((at, n)) {
                std::collections::hash_map::Entry::Occupied(e) => again.push((*e.get(), to, n)),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(to);
                    waiting.push((at, n, to));
                }
            }
        }
        let got = vec![0; reads.iter().map(|r| r.1).sum()];
        self.send(waiting, got, again, vec![], reads.len(), 0, vec![], false);
    }

    /// Asks for the rows of these grams, dropping what was asked for before and not taken (`cancel`), or with `after`
    /// behind it: what `finish` gives is then theirs and these, end to end. A gram asked for again (28 to 40% of a chat's
    /// rows in pieces of 2,048) is read once, and one whose rows RAM holds (`Held`) not at all.
    fn ask(&self, ng: &Ngram, grams: &[Gram], after: bool) {
        if !after {
            self.cancel();
        }
        let row = ng.row_bytes();
        let one = ng.per * row;
        let mut got = vec![0; grams.len() * one];
        let mut first: GramMap<usize> = GramMap::with_capacity_and_hasher(grams.len(), Default::default());
        let (mut waiting, mut again, mut fresh, mut against, mut held) = (vec![], vec![], vec![], vec![], 0);
        let mut cache = self.held.lock().unwrap();
        let cache = cache.get_or_insert_with(|| Held::new(one, held_mb() << 20));
        for (i, &gram) in grams.iter().enumerate() {
            let to = i * one;
            match first.entry(gram) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    again.push((*e.get(), to, one));
                    continue;
                }
                std::collections::hash_map::Entry::Vacant(e) => e.insert(to),
            };
            if let Some(rows) = cache.get(gram) {
                held += ng.per;
                if !checking_held() {
                    got[to..to + one].copy_from_slice(rows);
                    continue;
                }
                against.push((to, rows.to_vec()));
            } else {
                fresh.push((gram, to));
            }
            waiting.extend(ng.places(gram).enumerate().map(|(k, at)| (at, row, to + k * row)));
        }
        if checking_rows() {
            let mut asked = self.asked.lock().unwrap();
            if !after {
                asked.clear();
            }
            asked.extend_from_slice(grams);
        }
        self.send(waiting, got, again, fresh, grams.len() * ng.per, held, against, after);
    }

    /// Gives the threads a batch: the reads `waiting` into `got`, which holds what needs no read.
    #[allow(clippy::too_many_arguments)]
    fn send(&self, mut waiting: Vec<(u64, usize, usize)>, mut got: Vec<u8>, again: Vec<(usize, usize, usize)>, fresh: Vec<(Gram, usize)>, asked: usize, held: usize, against: Vec<(usize, Vec<u8>)>, after: bool) {
        // The reads in the file's order, whatever order they were asked for in: each puts its bytes in its own place. The
        // code prompt's 15,942 reads, a process's first, were done 97 to 104 ms after they were asked for so, for 124 to
        // 200 in the tokens' order (three runs each; the drive is one that keeps part of its map in the PC's RAM).
        // KEYHOLE_ROWS_SORT=0: in the order asked for.
        static SORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SORTED.get_or_init(|| std::env::var_os("KEYHOLE_ROWS_SORT").is_none_or(|v| v != "0")) {
            waiting.sort_unstable_by_key(|r: &(u64, usize, usize)| (r.0, r.2));
        }
        let (reads, began) = (waiting.len(), Instant::now());
        let at = got.as_mut_ptr(); // the heap memory stays where it is when the vector moves
        let batch = Batch {
            reads: waiting,
            next: std::sync::atomic::AtomicUsize::new(0),
            left: std::sync::atomic::AtomicUsize::new(reads),
            len: got.len(),
            got: std::cell::UnsafeCell::new(got),
            at,
            again,
            fresh,
            asked,
            held,
            against,
            failed: std::sync::Mutex::new(None),
            began,
            ended: std::sync::Mutex::new((reads == 0).then_some(began)),
        };
        let mut now = self.line.now.lock().unwrap();
        if !after {
            now.1.clear();
        }
        now.1.push(std::sync::Arc::new(batch));
        if reads == 0 {
            return; // nothing for the threads
        }
        now.0 += 1;
        drop(now);
        // No more threads than reads: a token's few reads woke all of them.
        match reads < self.threads {
            true => (0..reads).for_each(|_| self.line.wake.notify_one()),
            false => self.line.wake.notify_all(),
        }
    }

    /// What the reads started last read, end to end in their order, once all are done.
    pub(super) fn finish(&self) -> io::Result<Vec<u8>> {
        self.finish_first(usize::MAX)
    }

    /// Whether the first `bytes` of what was asked for are a batch of their own with others behind it, which
    /// `finish_first` can take before the others are read.
    pub(super) fn apart(&self, bytes: usize) -> bool {
        let now = self.line.now.lock().unwrap();
        now.1.len() > 1 && now.1[0].len == bytes
    }

    /// `finish` for the batches that hold the first `bytes` of what is in flight: the others stay.
    pub(super) fn finish_first(&self, bytes: usize) -> io::Result<Vec<u8>> {
        let batches: Vec<std::sync::Arc<Batch>> = {
            let now = self.line.now.lock().unwrap();
            let starts = now.1.iter().scan(0, |at, b| Some(std::mem::replace(at, *at + b.len)));
            now.1.iter().zip(starts).take_while(|&(_, start)| start < bytes).map(|(b, _)| b.clone()).collect()
        };
        self.wait(&batches);
        let Some(first) = batches.first() else { return Ok(vec![]) };
        self.line.now.lock().unwrap().1.drain(..batches.len()); // the threads that still hold them have no read left in them
        *self.ahead.lock().unwrap() = None;
        let ended = batches.iter().filter_map(|b| *b.ended.lock().unwrap()).max().unwrap_or(first.began);
        let sum = |of: fn(&Batch) -> usize| batches.iter().map(|b| of(b)).sum::<usize>();
        *self.line.last.lock().unwrap() = (sum(|b| b.reads.len()), sum(|b| b.asked), sum(|b| b.held), (ended - first.began).as_secs_f64());
        let mut all = vec![];
        for batch in &batches {
            if let Some(e) = batch.failed.lock().unwrap().take() {
                return Err(e);
            }
            // Safety: every read is done (`wait`), so nothing writes `got` any more.
            let mut got = std::mem::take(unsafe { &mut *batch.got.get() });
            for (to, rows) in &batch.against {
                assert!(got[*to..*to + rows.len()] == rows[..], "KEYHOLE_ROWS_CACHE=check: n-gram rows held in RAM are not the file's");
            }
            if let (false, Some(held)) = (batch.fresh.is_empty(), self.held.lock().unwrap().as_mut()) {
                batch.fresh.iter().for_each(|&(gram, to)| held.put(gram, &got[to..to + held.one]));
            }
            for &(from, to, n) in &batch.again {
                got.copy_within(from..from + n, to);
            }
            match all.is_empty() {
                true => all = got,
                false => all.extend_from_slice(&got),
            }
        }
        Ok(all)
    }

    /// Of the reads `finish` took last: how many were read, how many rows asked for, how many of them RAM held, and
    /// the seconds from their start to the last of them.
    pub(super) fn last(&self) -> (usize, usize, usize, f64) {
        *self.line.last.lock().unwrap()
    }

    /// Whether the drive still has reads to give that were asked for here.
    pub(super) fn reading(&self) -> bool {
        self.line.now.lock().unwrap().1.iter().any(|b| b.left.load(std::sync::atomic::Ordering::Acquire) > 0)
    }

    /// Whether every read started has been taken by `finish`: nothing is in flight.
    fn idle(&self) -> bool {
        self.line.now.lock().unwrap().1.is_empty()
    }

    /// Notes the tokens the caller's next call of `batch` starts with (`Qwen4::batch_next`), and how many of them are the
    /// first piece's (`Next`).
    pub(super) fn hint(&self, tokens: &[u32], cut: usize) {
        *self.next.lock().unwrap() = (tokens.to_vec(), cut);
    }

    /// What `hint` noted, once.
    pub(super) fn hinted(&self) -> (Vec<u32>, usize) {
        std::mem::take(&mut *self.next.lock().unwrap())
    }

    /// Starts reading `len` bytes of the file at `at` on a thread of its own, in parts of 64 MiB,
    /// for `span_taken`: the embedding table read while the model loads (`Qwen4::open`, with
    /// KEYHOLE_TABLE=1), where the first prompt read it before its first layer, some 210 ms of a
    /// process's first request.
    pub(super) fn span_ahead(&self, at: u64, len: usize) {
        let path = self.path.clone();
        let thread = std::thread::spawn(move || {
            let file = File::open(&path)?;
            let mut span = vec![0; len];
            let mut done = 0;
            while done < len {
                let got = file.seek_read(&mut span[done..(done + (1 << 26)).min(len)], at + done as u64)?;
                if got == 0 {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("{len} bytes at {at}: the file ends after {done}")));
                }
                done += got;
            }
            Ok(span)
        });
        *self.span.lock().unwrap() = Some((at, thread));
    }

    /// The span `span_ahead` read, once it is read, if it started at `at` and is `len` bytes.
    pub(super) fn span_taken(&self, at: u64, len: usize) -> Option<io::Result<Vec<u8>>> {
        let (from, thread) = self.span.lock().unwrap().take()?;
        let span = thread.join().unwrap_or_else(|_| Err(io::Error::other("the thread reading a span ended in a panic")));
        (from == at && span.as_ref().map_or(true, |span| span.len() == len)).then_some(span)
    }
}

impl Drop for RowReads {
    fn drop(&mut self) {
        self.line.now.lock().unwrap().2 = true;
        self.line.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of one byte to five pages long, each at every place in a page that matters (its start, its end,
    /// past its half), are read as the file holds them. A row longer than two pages less its place in the
    /// first (4,352 bytes from byte 3,900: an embedding row of a model 4,096 wide in Q8_0) took a reader past
    /// its pages; the reader stopped, and the read was waited for forever.
    #[test]
    fn a_row_of_any_length_is_read() {
        let dir = std::env::temp_dir().join(format!("keyhole-rows-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rows.bin");
        let bytes: Vec<u8> = (0..8 * PAGE).map(|i| (i * 7 + i / 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let reads = RowReads::new(&path).unwrap();
        let rows: Vec<(u64, usize)> = [(3900, 4352), (0, 1), (4095, 2), (100, 5 * PAGE), (2 * PAGE as u64 + 7, 2 * PAGE + 3), (4096, 4096)].to_vec();
        reads.start(&rows);
        let (send, got) = std::sync::mpsc::channel();
        std::thread::spawn(move || send.send(reads.finish().unwrap()).unwrap());
        let got = got.recv_timeout(std::time::Duration::from_secs(20)).expect("the rows' read ended");
        let want: Vec<u8> = rows.iter().flat_map(|&(at, n)| bytes[at as usize..at as usize + n].to_vec()).collect();
        assert!(got == want, "the rows read are not the file's");
    }

    /// N-grams' rows are the file's whether the drive read them or RAM held them, an n-gram asked for twice in one batch
    /// or again behind another; a batch in front is taken without the one behind it; and the second time nothing is read.
    #[test]
    fn a_grams_rows_are_the_files_read_or_held() {
        let ng = Ngram { multipliers: vec![], sizes: vec![101, 103, 107, 109], offsets: vec![0, 101, 204, 311], per: 2, width: 128, reset: 0, table: 50, typ: gguf::IQ4_NL };
        let dir = std::env::temp_dir().join(format!("keyhole-grams-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("grams.bin");
        let bytes: Vec<u8> = (0..50 + 420 * ng.row_bytes() + PAGE).map(|i| (i * 13 + i / 239) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let reads = RowReads::new(&path).unwrap();
        let want = |grams: &[Gram]| -> Vec<u8> { grams.iter().flat_map(|&g| ng.places(g).flat_map(|at| bytes[at as usize..][..ng.row_bytes()].to_vec()).collect::<Vec<u8>>()).collect() };
        let grams: Vec<Gram> = (0..300u64).map(|i| (i * i % 97 * 0x1_0000_0001, i % 3 == 0)).collect();
        let one = ng.per * ng.row_bytes();
        for round in 0..3 {
            reads.ask(&ng, &grams[..120], false);
            reads.ask(&ng, &grams[120..], true);
            assert!(reads.apart(120 * one) && !reads.apart(300 * one));
            assert!(reads.finish_first(120 * one).unwrap() == want(&grams[..120]), "round {round}: the first batch's rows are not the file's");
            assert!((reads.last().0 == 0) == (round > 0), "round {round}: {:?}", reads.last());
            assert!(!reads.idle() && reads.finish().unwrap() == want(&grams[120..]), "round {round}: the second batch's rows are not the file's");
            assert!(reads.idle());
            // Dropped before it is taken, and asked for whole.
            reads.ask(&ng, &grams[..200], false);
            reads.ask(&ng, &grams, false);
            assert!(reads.finish().unwrap() == want(&grams), "round {round}: the rows of all are not the file's");
        }
    }

    /// Full, `Held` gives the place of the first gram in turn that was not asked for since the turn before, and what it
    /// holds stays each gram's own.
    #[test]
    fn a_full_hold_keeps_what_is_asked_for() {
        let mut held = Held::new(4, 16);
        let rows = |i: u64| [i as u8; 4];
        (0..4).for_each(|i| held.put((i, false), &rows(i)));
        assert!(held.get((0, false)).is_some() && held.get((0, true)).is_none());
        held.put((4, false), &rows(4)); // 1 leaves: 0 was asked for
        assert_eq!([0, 1, 2, 3, 4].map(|i| held.get((i, false)).map(|r| r[0])), [Some(0), None, Some(2), Some(3), Some(4)]);
        (5..200).for_each(|i| held.put((i, i % 2 == 0), &rows(i)));
        assert_eq!((held.at.len(), held.of.len(), held.rows.len()), (4, 4, 16));
        for (&(i, three), &place) in &held.at {
            assert!(held.of[place as usize] == (i, three) && held.rows[4 * place as usize..][..4] == rows(i));
        }
        let mut none = Held::new(4, 0);
        none.put((1, false), &rows(1));
        assert!(none.get((1, false)).is_none());
    }
}

/// The n-gram lookup's constants (sections 3 and 8).
pub(super) struct Ngram {
    pub(super) multipliers: Vec<u64>,
    pub(super) sizes: Vec<u64>,   // P_h
    pub(super) offsets: Vec<u64>, // O_h
    pub(super) per: usize,        // heads per n-gram size
    pub(super) width: usize,      // weights in a head's row
    pub(super) reset: u32,        // the token that cuts the context before it
    pub(super) table: u64,        // file offset of per_layer_token_embd, in its file
    pub(super) typ: u32,          // its rows' ggml type: Q8_0 (Qwen4-35B-A3B's), Q4_0 (Flash-Next's), IQ4_NL or Q5_1 (unsloth's files of Qwen4-35B-A3B)
}

/// The tokens a next run starts with, whose n-gram rows are read ahead, and how many of them its first piece holds where
/// it goes in two (0: in one): each piece's rows are then asked for as a batch, the first's before the second's.
#[derive(Clone, Copy)]
pub(super) struct Next<'a> {
    pub(super) tokens: &'a [u32],
    pub(super) cut: usize,
}

impl Ngram {
    /// Where in the file the rows of a gram are, one for each head of its size.
    fn places(&self, (hash, three): Gram) -> impl Iterator<Item = u64> + '_ {
        let from = if three { self.per } else { 0 };
        (from..from + self.per).map(move |head| self.table + (hash % self.sizes[head] + self.offsets[head]) * self.row_bytes() as u64)
    }

    /// Bytes of a head's row in the table.
    pub(super) fn row_bytes(&self) -> usize {
        self.width / 32 * match self.typ {
            gguf::Q8_0 => 34,
            gguf::Q5_1 => 24,
            _ => 18,
        }
    }

    /// A head's row, `row_bytes` as stored, to its weights.
    pub(super) fn decode(&self, row: &[u8]) -> Vec<f32> {
        match self.typ {
            gguf::Q8_0 => cpu::q8_row(row),
            gguf::IQ4_NL => cpu::iq4nl_row(row),
            gguf::Q5_1 => cpu::q5_1_row(row),
            _ => cpu::q4_row(row),
        }
    }
}

/// Rows of the buffers a batch reads back and the output's inputs: per position, what the CPU
/// needs of a layer, and what the output mixer needs of the last.
pub(super) struct Rows {
    pub(super) picked_staging: Buffer, // [position][3 used]
    pub(super) x_staging: Buffer,      // [position][d]: h′
    pub(super) guess: Buffer,          // [position][experts + 1]: the next layer's router on h′
    pub(super) guess_staging: Buffer,
    pub(super) record_staging: Buffer, // [layer][RECORDED][d]: h
    /// The output's inputs, a position's rows of x, f_sh, the router's outputs, the two experts'
    /// sums and w′, copied from the run's buffers: (from, to, bytes of a position).
    pub(super) last: Vec<(Buffer, Buffer, u64)>,
}

impl Qwen4 {
    /// The tokens' embeddings (section 4.1), [token][d], a picture's rows where one stands
    /// (`pictured`), and the reads of their n-gram rows E
    /// (section 8) started, for `rows_take`; and the n-gram context moved on by the tokens. The
    /// embeddings are in RAM never waiting; otherwise they are read here and waited for. Every
    /// row is read at once, ROW_READS at a time (`RowReads`; one after another, the 17 of a token
    /// took some 1.2 ms, and never waiting, behind the experts on their way, 1.6 to 2.9). The
    /// n-gram layer is the model's second: a step asks here and takes the rows only where its
    /// first layer's CPU part ends (`cpu_part`), so they are read while that layer runs.
    pub(super) fn rows_ask(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        self.rows_ask_cut(tokens, 0)
    }

    /// `rows_ask` for a run whose first `cut` tokens are a piece of their own (`Next`).
    pub(super) fn rows_ask_cut(&mut self, tokens: &[u32], cut: usize) -> io::Result<Vec<f32>> {
        let d = self.d;
        let len = self.embed_len();
        if let Some(token) = tokens.iter().find(|&&t| t as usize >= self.vocab) {
            panic!("token {token} is not in the vocabulary");
        }
        let mut embeddings = Vec::with_capacity(tokens.len() * d);
        // With KEYHOLE_TABLE=1 the table is in RAM in exact mode too, read once here: a run's rows are then
        // not read from the drive and waited for before its first layer (some 150 us a pass of Qwen4-35B-A3B,
        // whose embedding is 515 MB). The same bytes either way.
        if self.table.is_empty() && std::env::var_os("KEYHOLE_TABLE").is_some_and(|v| v == "1") {
            self.table = self.embed_table()?;
        }
        if self.table.is_empty() {
            self.row_reads.start(&tokens.iter().map(|&t| (self.embedding + t as u64 * len as u64, len)).collect::<Vec<_>>());
            self.row_reads.finish()?.chunks_exact(len).for_each(|row| embeddings.extend(self.embed_row(row)));
        } else if tokens.len() >= TABLE_TASKS_FROM {
            // A piece's rows over the pool's threads, each row as alone, in its place: a pair of 4,096 positions took the
            // main thread some 6 to 10 ms, the GPU idle, before its first layer.
            embeddings.reserve_exact(tokens.len() * d);
            let (table, typ, to) = (&self.table, self.embed_typ, embeddings.as_mut_ptr() as usize);
            let per = tokens.len().div_ceil(TABLE_TASKS);
            cpu::run(TABLE_TASKS, &|task: usize| {
                for (i, &t) in tokens.iter().enumerate().skip(task * per).take(per) {
                    let row = embed_row_of(typ, d, &table[t as usize * len..][..len]);
                    // Safety: row i of the embeddings is this task's alone, and they hold `tokens.len()` rows of d.
                    unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), (to as *mut f32).add(i * d), d) };
                }
            });
            // Safety: every row of the `tokens.len()` reserved was written above.
            unsafe { embeddings.set_len(tokens.len() * d) };
        } else {
            tokens.iter().for_each(|&t| embeddings.extend(self.embed_row(&self.table[t as usize * len..][..len])));
        }
        // The n-gram rows: read ahead already (`rows_ahead`) for these tokens after this context,
        // or asked for now.
        let reader = self.ngram_reader();
        let mut ahead = reader.ahead.lock().unwrap();
        let begun = ahead.as_ref().filter(|(those, after)| *after == self.before && those.len() < tokens.len() && tokens.starts_with(those) && extending()).map(|(those, _)| those.len());
        if ahead.as_ref().is_some_and(|(those, after)| those == tokens && *after == self.before) {
            *ahead = None;
            drop(ahead);
            if checking_rows() {
                assert!(*self.ngram_reader().asked.lock().unwrap() == self.grams_after(tokens, self.before).0, "the n-gram rows read ahead are not the run's");
            }
            self.before = tokens.iter().fold(self.before, |b, &t| [Some(t), b[0]]);
        } else if let Some(begun) = begun {
            // Begun ahead for the run's first tokens (`rows_ahead`): those are kept and the rest follow.
            *ahead = None;
            drop(ahead);
            let after = tokens[..begun].iter().fold(self.before, |b, &t| [Some(t), b[0]]);
            let (grams, before) = self.grams_after(&tokens[begun..], after);
            self.ngram_reader().ask(&self.ngram, &grams, true);
            if checking_rows() {
                assert!(*self.ngram_reader().asked.lock().unwrap() == self.grams_after(tokens, self.before).0, "the n-gram rows begun ahead and extended are not the run's");
            }
            self.before = before;
        } else {
            drop(ahead);
            self.before = self.grams_ask(tokens, cut);
        }
        self.pictured(tokens, &mut embeddings)?; // a picture's places read its rows
        Ok(embeddings)
    }

    /// Asks for the n-gram rows of these tokens after the current context, in place of what was asked for before: those
    /// of the first `cut` (0: of all) as a batch of their own, read first. Gives the context after them.
    fn grams_ask(&self, tokens: &[u32], cut: usize) -> [Option<u32>; 2] {
        let (grams, before) = self.grams_after(tokens, self.before);
        let first = if cut == 0 || !early() { grams.len() } else { (2 * cut).min(grams.len()) };
        let reader = self.ngram_reader();
        reader.ask(&self.ngram, &grams[..first], false);
        if first < grams.len() {
            reader.ask(&self.ngram, &grams[first..], true);
        }
        before
    }

    /// The n-grams of these tokens after the context `before`, two a token (its two tokens' and its three tokens'), and
    /// the context after them.
    fn grams_after(&self, tokens: &[u32], before: [Option<u32>; 2]) -> (Vec<Gram>, [Option<u32>; 2]) {
        let (ng, mut before) = (&self.ngram, before);
        let mut grams = Vec::with_capacity(2 * tokens.len());
        for &token in tokens {
            // The context: what is before position 0 reads as the reset token, and a reset token
            // cuts what is before it; the token's own does not.
            let c1 = before[0].unwrap_or(ng.reset);
            let c2 = if c1 == ng.reset { ng.reset } else { before[1].unwrap_or(ng.reset) };
            let m = &ng.multipliers;
            let h2 = (token as u64).wrapping_mul(m[0]) ^ (c1 as u64).wrapping_mul(m[1]);
            let h3 = h2 ^ (c2 as u64).wrapping_mul(m[2]);
            grams.extend([(h2, false), (h3, true)]);
            before = [Some(token), before[0]];
        }
        (grams, before)
    }

    /// Starts the reads of the n-gram rows of `tokens`, the ones the next run will ask for
    /// (`rows_ask`), after the current context, while this run's layers go on: a pair of
    /// Qwen4-35B-A3B's pieces of 1,024 waited 146 to 190 ms for its 32,768 rows after its first
    /// layer, some 6% of the pair, the drive giving some 100,000 reads a second beside the
    /// experts it reads meanwhile. Only once this run's rows are taken, and only where the
    /// embedding is not read through the same threads. Off with KEYHOLE_ROWS_AHEAD=0.
    pub(super) fn rows_ahead(&mut self, tokens: &[u32]) {
        self.rows_ahead_of(Next { tokens, cut: 0 });
    }

    /// `rows_ahead` for a run that may go in two pieces.
    pub(super) fn rows_ahead_of(&mut self, Next { tokens, cut }: Next) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("KEYHOLE_ROWS_AHEAD").map_or(true, |v| v != "0"));
        let shared = self.ngram_reads.is_none() && self.table.is_empty();
        // Reads started ahead for other tokens are dropped for these (`RowReads::start`); a run's own are not.
        let ahead = self.ngram_reader().ahead.lock().unwrap().clone();
        if !on || tokens.is_empty() || shared || !(self.ngram_reader().idle() || ahead.is_some()) {
            return;
        }
        if ahead.as_ref().is_some_and(|(those, after)| those == tokens && *after == self.before) {
            return; // asked for already
        }
        // A read ahead whose tokens begin these (the drafts so far, `Qwen4::drafts`) is kept and the
        // rest follow it (`RowReads::extend`), where its reads were dropped and all of them started again.
        if let Some((those, _)) = ahead.filter(|(those, after)| *after == self.before && those.len() < tokens.len() && tokens.starts_with(those) && extending()) {
            let after = those.iter().fold(self.before, |b, &t| [Some(t), b[0]]);
            let (grams, _) = self.grams_after(&tokens[those.len()..], after);
            let reader = self.ngram_reader();
            reader.ask(&self.ngram, &grams, true);
            *reader.ahead.lock().unwrap() = Some((tokens.to_vec(), self.before));
            return;
        }
        self.grams_ask(tokens, cut);
        let reader = self.ngram_reader();
        *reader.ahead.lock().unwrap() = Some((tokens.to_vec(), self.before));
    }

    /// The whole embedding table as the file stores it, read from the file.
    pub(super) fn embed_table(&self) -> io::Result<Vec<u8>> {
        // Read during the load already (`RowReads::span_ahead`), where KEYHOLE_TABLE=1 asked for it.
        if let Some(table) = self.row_reads.span_taken(self.embedding, self.vocab * self.embed_len()) {
            return table;
        }
        let mut table = vec![0; self.vocab * self.embed_len()];
        for (i, part) in table.chunks_mut(1 << 26).enumerate() {
            self.store.read(self.embedding + (i << 26) as u64, part)?;
        }
        Ok(table)
    }

    /// Bytes of a row of the embedding table as the file stores it: Q8_0, or in unsloth's files a
    /// K-quant or IQ4_NL (docs/quants.md), or BF16 (ISTA-DASLab's files).
    pub(super) fn embed_len(&self) -> usize {
        match crate::kquants::Kq::of(self.embed_typ) {
            Some(kq) => kq.row_bytes(self.d),
            None if self.embed_typ == gguf::BF16 => 2 * self.d,
            None => self.d / 32 * if self.embed_typ == gguf::IQ4_NL { 18 } else { 34 },
        }
    }

    /// A row of the embedding table, `embed_len` bytes as stored, to its weights: each ggml's f32
    /// value (kquants.rs, cpu.rs).
    pub(super) fn embed_row(&self, row: &[u8]) -> Vec<f32> {
        embed_row_of(self.embed_typ, self.d, row)
    }

    /// The n-gram rows E that `rows_ask` asked for, [token][d], once they are all read.
    pub(super) fn rows_take(&self) -> io::Result<Vec<f32>> {
        let got = self.ngram_reader().finish()?;
        let (ng, bytes) = (&self.ngram, self.ngram.row_bytes());
        let rows = got.len() / bytes;
        let mut weights = vec![0f32; rows * ng.width];
        // Many rows are decoded over the pool's threads, each row as alone: a pair's 32,768 rows took the main thread some
        // 17 ms where they were read ahead (`rows_ahead`), the GPU idle, and a pair's 65,536 some 11 to 17 ms over threads
        // started for them.
        let decode = |from: &[u8], to: &mut [f32]| from.chunks_exact(bytes).zip(to.chunks_exact_mut(ng.width)).for_each(|(row, to)| to.copy_from_slice(&ng.decode(row)));
        match rows >= 4096 {
            true => {
                let (per, to) = (rows.div_ceil(TABLE_TASKS), weights.as_mut_ptr() as usize);
                cpu::run(TABLE_TASKS, &|task: usize| {
                    let rows_of = (task * per).min(rows)..(task * per + per).min(rows);
                    // Safety: these rows of `weights` are this task's alone.
                    let to = unsafe { std::slice::from_raw_parts_mut((to as *mut f32).add(rows_of.start * ng.width), rows_of.len() * ng.width) };
                    decode(&got[rows_of.start * bytes..rows_of.end * bytes], to);
                });
            }
            false => decode(&got, &mut weights), // a step's: no thread to start
        }
        Ok(weights)
    }

    /// `rows_take` for the runs of a piece or pair, each (its first token among the rows asked for, its tokens): each run's
    /// rows decoded straight into a list of its own over the pool's threads, where `rows_take` filled one list with zeros,
    /// decoded into it and the caller copied each run's part out (a pair of 4,096 positions waited some 10 to 17 ms for its
    /// rows so, the GPU idle). The same words.
    pub(super) fn rows_take_parts(&self, parts: &[(usize, usize)]) -> io::Result<Vec<Vec<f32>>> {
        let (ng, bytes, d) = (&self.ngram, self.ngram.row_bytes(), self.d);
        // The parts lie end to end from the first one's first token, which is the first in flight.
        let (from, tokens) = (parts.first().map_or(0, |p| p.0), parts.iter().map(|p| p.1).sum::<usize>());
        let got = self.ngram_reader().finish_first(tokens * d / ng.width * bytes)?;
        if got.is_empty() {
            return Ok(parts.iter().map(|_| vec![]).collect());
        }
        let per_token = d / ng.width; // a token's rows
        let mut outs = vec![];
        for &(first, count) in parts {
            let rows = count * per_token;
            let mut out: Vec<f32> = Vec::with_capacity(rows * ng.width);
            let (from, to, per) = (&got[(first - from) * per_token * bytes..][..rows * bytes], out.as_mut_ptr() as usize, rows.div_ceil(TABLE_TASKS));
            cpu::run(TABLE_TASKS, &|task: usize| {
                for r in (task * per).min(rows)..(task * per + per).min(rows) {
                    let row = ng.decode(&from[r * bytes..][..bytes]);
                    // Safety: row r of `out` is this task's alone, and `out` holds `rows` rows of the width.
                    unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), (to as *mut f32).add(r * ng.width), ng.width) };
                }
            });
            // Safety: every row was written above.
            unsafe { out.set_len(rows * ng.width) };
            outs.push(out);
        }
        Ok(outs)
    }

    /// Whether the rows of a pair's first piece, `count` tokens, can be taken before its second's (`Next`).
    pub(super) fn rows_apart(&self, count: usize) -> bool {
        self.ngram_reader().apart(count * self.d / self.ngram.width * self.ngram.row_bytes())
    }

    /// The readers of the n-gram rows: those of the embedding, where the table is in its file.
    pub(super) fn ngram_reader(&self) -> &RowReads {
        self.ngram_reads.as_ref().unwrap_or(&self.row_reads)
    }
}
