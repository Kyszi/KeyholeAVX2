//! `engine tune`'s verdict (design F4 and F5): a load holds the defaults and a candidate set of shapes (qwen4/twin.rs)
//! and runs a fixed small session with them in turn, the defaults again as a third arm, each run timed on the GPU's
//! clock (`Qwen4::gpu_work`). Every EVERY-th piece of a prompt is read three times from the same position, once by each
//! arm (the context goes back between them; the bits are the same under both sets), so that the three are timed at the
//! same depth; the pieces between are read once, with the defaults, for the reply's context. The reply's passes go to
//! the arms in turn. Writes and reads are judged apart (`judge`): a part's gain is one
//! less the median of its runs' time with the candidate against the defaults' (for the pieces, of cycles of three read
//! by every arm, each arm in each place of a read once, so that what a piece's first read costs more or less than its
//! repeats counts for no arm; a pass against the defaults' median at its length of run); its noise the half width of
//! the gain's interval, Z standard errors of that median from the runs' own spread (their MAD; for few cycles widened
//! as Student's t widens it), or the distance of the defaults' second arm from the first where that is more.
//!
//! Each part is decided by its interval (`Judged`): kept where the interval's bottom clears GAIN, settled (no gain of
//! GAIN) where its top is under it. Where a part is neither after the session's rounds, the session goes on a round at a
//! time, every piece then by every arm, judged again after each (`rounds`), until both parts are decided, or it has run
//! MOST_ROUNDS times its rounds, or MOST_SECONDS; a keep after the first judgment takes Z_LATER for Z, so that judging
//! again keeps no more gains that are not there than one judgment did. The bits (`bits`): the session's tokens, and every
//! layer's numbers in a trace (KEYHOLE_TRACE's), the same under both sets.
//!
//! Long pieces, a third part: a piece takes the card's matrix units from 512 positions on (crate::mma::from), and the
//! session's pieces are shorter, so where the candidate names shapes of the placed kernels (mma/placed.rs), which run
//! only there, the session has long rounds too (`Session::long`): its texts read again in pieces of LONG, every piece by
//! every arm, no reply. They are judged apart (`judge` of `Measured::long`), and go on a round at a time as the others do.

use crate::qwen4::Qwen4;
use std::collections::BTreeMap;
use std::io;
use std::path::Path;

/// The arms in turn, by the set of shapes each runs: the defaults, the candidate, the defaults again.
pub const ARMS: [usize; 3] = [0, 1, 0];

/// A part is kept where its gain's interval clears this (the gain less its noise), and settled as no gain where the
/// interval's top is under it (the gain and its noise).
pub const GAIN: f64 = 0.02;

/// The half width of a gain's interval in standard errors of its median: about 95 of 100 verdicts of the same sets find
/// a gain within it.
pub const Z: f64 = 2.0;

/// The keep's Z at a judgment after the session went on (`rounds`), so that judging again after each round more keeps no
/// more gains that are not there than judging once did: of 20,000 made-up verdicts of a candidate no faster on a PC whose
/// runs are 5% apart, 6 kept a part going on so, for 8 judged once after the session's rounds
/// (`judging_again_keeps_no_more_false_gains`).
pub const Z_LATER: f64 = 3.0;

/// Where a part is undecided, the session goes on to this many times its rounds at most (12 for 3): four times the runs
/// halve the interval, which settled a candidate no faster on a PC whose runs are 5% apart in 388 of 400 made-up verdicts
/// (`a_verdict_goes_on_until_it_can_tell`); and it takes no new round once it has run MOST_SECONDS, which bounds the wait
/// on a slower card (on the reference PC the 12 rounds take about as long).
pub const MOST_ROUNDS: usize = 4;

/// The session's time past which it takes no new round.
pub const MOST_SECONDS: f64 = 180.0;

/// A long round's pieces (`Session::long`): the session's texts in pieces of this many positions (1,354 = 2 x 677, 1,200
/// = 677 + 523), every one long enough that the card's matrix units take its fixed products (crate::mma::from, 512) and
/// as short as a load's pieces are at most by default (1,024).
pub const LONG: usize = 677;

/// A session's long rounds where the candidate names shapes of the placed kernels: three, twelve pieces read by every arm
/// in four cycles of three, the fewest rounds of two texts that give FEWEST runs.
pub const LONG_ROUNDS: usize = 3;

/// A part is judged on this many runs at least (pieces read by every arm, or passes of the candidate): with fewer, the
/// GPU's clock gave no usable timings.
pub const FEWEST: usize = 9;

/// Every this many pieces of the session's rounds, one is read by every arm (`run`). Each of all 54 pieces so (162 reads
/// where there were 54) gave a read noise of 0.11% on the reference PC, in 49.5 s of session where there were 19.5
/// (results/tune.md): a third of them is enough to tell 2%, in less time. A round more (`rounds`) reads every piece by
/// every arm: where the session goes on, it is to narrow the reading's interval, and three times the pieces judged cost
/// 1.8 times a round's reading.
pub const EVERY: usize = 3;

/// One timed run: its arm (of ARMS), its GPU work in seconds, its positions (a pass's checking run, a piece's tokens),
/// and the piece it read, where every arm read it from the same position (`run`): those three are compared together.
#[derive(Clone, Copy, Debug)]
pub struct Timed {
    pub arm: usize,
    pub seconds: f64,
    pub positions: usize,
    pub piece: Option<usize>,
}

/// What the session measured: its passes, its pieces read by every arm, and its long rounds' pieces (`Session::long`).
#[derive(Debug, Default)]
pub struct Measured {
    pub passes: Vec<Timed>,
    pub pieces: Vec<Timed>,
    pub long: Vec<Timed>,
    pub written: usize,
    pub read: usize,
    pub seconds: f64,
}

/// A fixed session: texts each read from position 0 in pieces, then a reply of `reply` tokens written with the most
/// likely token; `rounds` times over, round r's pieces all of `pieces[r]`'s length (the last of a text what is left).
/// And `long` long rounds: the texts read again in pieces of LONG, every piece by every arm, no reply.
pub struct Session {
    pub texts: Vec<Vec<u32>>,
    pub pieces: Vec<usize>,
    pub reply: usize,
    pub rounds: usize,
    pub long: usize,
}

impl Session {
    /// Tokens in all of the session's rounds, read (every EVERY-th piece by the three arms, `run`) and written, for the
    /// progress; a round more adds `round_tokens`', a long round more `long_tokens`'.
    pub fn tokens(&self) -> usize {
        let mut piece = 0;
        (0..self.rounds).map(|round| self.round_tokens(round, &mut piece, EVERY)).sum::<usize>() + self.long * self.long_tokens()
    }

    /// Tokens read in a long round: every text by the three arms.
    fn long_tokens(&self) -> usize {
        ARMS.len() * self.texts.iter().map(Vec::len).sum::<usize>()
    }

    /// Tokens read and written in round `round` where every `every`-th piece is read by the three arms, the pieces
    /// counted on from `piece`.
    fn round_tokens(&self, round: usize, piece: &mut usize, every: usize) -> usize {
        let mut all = 0;
        for text in &self.texts {
            for n in self.cut(round, text.len()) {
                all += n * if *piece % every == 0 { ARMS.len() } else { 1 };
                *piece += 1;
            }
            all += self.reply;
        }
        all
    }

    /// The lengths of a text's pieces in round `round`.
    fn cut(&self, round: usize, len: usize) -> Vec<usize> {
        cut(self.pieces[round % self.pieces.len()], len)
    }
}

/// A text of `len` positions in pieces of `size`, the last what is left.
fn cut(size: usize, len: usize) -> Vec<usize> {
    let size = size.max(1);
    (0..len.div_ceil(size)).map(|k| size.min(len - k * size)).collect()
}

/// A round of a session (`rounds`): of its pieces, round `round` of `Session::pieces` with every `every`-th piece by every
/// arm; or a long round (`Session::long`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    Pieces { round: usize, every: usize },
    Long(usize),
}

/// The arm of the `k`-th run of its kind: in threes, the first of each three turning (0 1 2, 1 2 0, 2 0 1, ...), so that
/// no arm is always first after the run before.
fn arm(k: usize) -> usize {
    (k % 3 + k / 3) % 3
}

/// Where a session's reading stands between its rounds: the pieces read so far, of every text and round; the pieces read
/// by every arm so far (which arm reads one first turns with them); the same of its long rounds; the drafts made so far,
/// by how many a pass made (`Qwen4::drafted`'s rows, summed); and the progress.
struct Reading {
    piece: usize,
    trip: usize,
    long_piece: usize,
    long_trip: usize,
    drafts_before: Vec<usize>,
    done: usize,
    total: usize,
}

impl Reading {
    /// Round `round` of `s` on `m`, every `every`-th piece read by every arm, its runs into `out`.
    fn round(&mut self, m: &mut Qwen4, s: &Session, round: usize, every: usize, out: &mut Measured, progress: &mut dyn FnMut(usize, usize)) -> io::Result<()> {
        let work = |m: &Qwen4| m.gpu_work().ok_or_else(|| io::Error::other("the verdict needs KEYHOLE_TIMES, for the GPU's clock"));
        for (t, text) in s.texts.iter().enumerate() {
            m.reset();
            let (mut at, mut logits) = (0, vec![]);
            for n in s.cut(round, text.len()) {
                // Every `every`-th piece by every arm from the same position, the context gone back to it between two
                // (`rewind`: to the checkpoint the piece before left there, or to the start); the first arm turns from
                // one such piece to the next. The others once, with the defaults, untimed.
                let timed = self.piece % every == 0;
                for j in 0..if timed { ARMS.len() } else { 1 } {
                    let a = if timed { (self.trip + j) % ARMS.len() } else { 0 };
                    if j > 0 && m.rewind(at) != at {
                        return Err(io::Error::other(format!("the context could not go back to position {at}, where a piece of the verdict starts")));
                    }
                    m.use_shapes(ARMS[a]);
                    m.afresh();
                    let before = work(m)?[1];
                    logits = m.batch(&text[at..at + n], false)?;
                    if timed {
                        out.pieces.push(Timed { arm: a, seconds: jittered(work(m)?[1] - before), positions: n, piece: Some(self.piece) });
                    }
                    (out.read, self.done) = (out.read + n, self.done + n);
                    progress(self.done.min(self.total), self.total);
                }
                self.trip += timed as usize;
                (at, self.piece) = (at + n, self.piece + 1);
            }
            // The reply's passes, the arms in turn; which arm writes a reply's first pass turns from reply to reply.
            let first = round * s.texts.len() + t;
            let (mut written, mut run, mut k) = (vec![crate::sampling::most_likely(&logits).0], 0, 0);
            while run < s.reply {
                let (a, was) = ((arm(k) + first) % ARMS.len(), run);
                m.use_shapes(ARMS[a]);
                m.afresh();
                let before = work(m)?[0];
                m.write_most_likely(written[run], &mut |best| {
                    run += 1;
                    if run < s.reply {
                        written.push(best);
                    }
                    run < s.reply
                })?;
                // The pass's checking run: the token and the drafts it ran (`Qwen4::drafted`, by drafts made).
                let made = (0..m.drafted.len()).find(|&d| m.drafted[d].iter().sum::<usize>() > self.drafts_before[d]).unwrap_or(0);
                self.drafts_before = m.drafted.iter().map(|row| row.iter().sum()).collect();
                out.passes.push(Timed { arm: a, seconds: jittered(work(m)?[0] - before), positions: made + 1, piece: None });
                (k, self.done) = (k + 1, self.done + run - was);
                progress(self.done.min(self.total), self.total);
            }
            out.written += run;
        }
        Ok(())
    }

    /// A long round of `s` on `m` (`Session::long`): each text from position 0 in pieces of LONG, every piece by every arm
    /// from the same position (the first arm turning from one piece to the next), its runs into `out.long`.
    fn long_round(&mut self, m: &mut Qwen4, s: &Session, out: &mut Measured, progress: &mut dyn FnMut(usize, usize)) -> io::Result<()> {
        let work = |m: &Qwen4| m.gpu_work().ok_or_else(|| io::Error::other("the verdict needs KEYHOLE_TIMES, for the GPU's clock"));
        for text in &s.texts {
            m.reset();
            let mut at = 0;
            for n in cut(LONG, text.len()) {
                for j in 0..ARMS.len() {
                    let a = (self.long_trip + j) % ARMS.len();
                    if j > 0 && m.rewind(at) != at {
                        return Err(io::Error::other(format!("the context could not go back to position {at}, where a long piece of the verdict starts")));
                    }
                    m.use_shapes(ARMS[a]);
                    m.afresh();
                    let before = work(m)?[1];
                    m.batch(&text[at..at + n], false)?;
                    out.long.push(Timed { arm: a, seconds: jittered(work(m)?[1] - before), positions: n, piece: Some(self.long_piece) });
                    (out.read, self.done) = (out.read + n, self.done + n);
                    progress(self.done.min(self.total), self.total);
                }
                self.long_trip += 1;
                (at, self.long_piece) = (at + n, self.long_piece + 1);
            }
        }
        Ok(())
    }
}

/// A run's time as the verdict takes it: as the GPU's clock gave it; in a build with the feature `tune-test`
/// (engine/Cargo.toml, which no release has), off by a normal share of KEYHOLE_TEST_JITTER's fraction, to stand in for a
/// PC whose runs spread more than this one's.
fn jittered(seconds: f64) -> f64 {
    #[cfg(feature = "tune-test")]
    if let Some(share) = std::env::var("KEYHOLE_TEST_JITTER").ok().and_then(|v| v.parse::<f64>().ok()) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static STATE: AtomicU64 = AtomicU64::new(0x2545F4914F6CDD1D);
        let uniform = || {
            let mut x = STATE.load(Ordering::Relaxed);
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            STATE.store(x, Ordering::Relaxed);
            ((x.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let normal = (-2.0 * uniform().ln()).sqrt() * (2.0 * std::f64::consts::PI * uniform()).cos();
        return seconds * (1.0 + share * normal).max(0.05);
    }
    seconds
}

/// Runs `s` on `m`, which holds two sets of shapes, as `rounds` has it: `progress(tokens done, of)` after each run, the
/// total grown by each round more; `going_on(judged, rounds added)` where the session goes on. The runs, the last judgment
/// (writes, reads, long pieces: of no runs where the session has no long rounds) and the rounds added (of pieces, long).
/// KEYHOLE_TIMES must be set, for the GPU's clock.
pub fn run(m: &mut Qwen4, s: &Session, progress: &mut dyn FnMut(usize, usize), going_on: &mut dyn FnMut(&[Judged; 3], [usize; 2])) -> io::Result<(Measured, [Judged; 3], [usize; 2])> {
    assert!(m.shape_sets() == 2, "a verdict needs a load of two sets of shapes");
    let t0 = std::time::Instant::now();
    let mut reading = Reading { piece: 0, trip: 0, long_piece: 0, long_trip: 0, drafts_before: m.drafted.iter().map(|row| row.iter().sum()).collect(), done: 0, total: s.tokens() };
    let ran = rounds([s.rounds, s.long], &|| t0.elapsed().as_secs_f64(), &mut |r, out| match r {
        Round::Pieces { round, every } => {
            if round >= s.rounds {
                reading.total += s.round_tokens(round, &mut reading.piece.clone(), every);
            }
            reading.round(m, s, round, every, out, progress)
        }
        Round::Long(round) => {
            if round >= s.long {
                reading.total += s.long_tokens();
            }
            reading.long_round(m, s, out, progress)
        }
    }, going_on);
    m.use_shapes(0);
    let (mut out, judged, added) = ran?;
    out.seconds = t0.elapsed().as_secs_f64();
    Ok((out, judged, added))
}

/// A session's rounds, `round(r, out)` running round r, its runs into `out`: the first `base[0]` rounds of pieces with every
/// EVERY-th piece by every arm, and `base[1]` long rounds, in turn; then, judged after them and after each round more,
/// while writing or reading is undecided (`Judged::decided`) one round of pieces more with every piece, and while the long
/// pieces are, one long round more, until each part is decided, or its rounds have run MOST_ROUNDS times their base, or
/// `elapsed()` has reached MOST_SECONDS. A part without its runs (no clock) ends it as it is; the long pieces are a part
/// only where `base[1]` is not 0. `going_on(judged, rounds added)` before each round more. The runs, the last judgment
/// (writes, reads, long pieces) and the rounds added (of pieces, long).
pub fn rounds(base: [usize; 2], elapsed: &dyn Fn() -> f64, round: &mut dyn FnMut(Round, &mut Measured) -> io::Result<()>, going_on: &mut dyn FnMut(&[Judged; 3], [usize; 2])) -> io::Result<(Measured, [Judged; 3], [usize; 2])> {
    let mut out = Measured::default();
    for r in 0..base[0].max(base[1]) {
        if r < base[0] {
            round(Round::Pieces { round: r, every: EVERY }, &mut out)?;
        }
        if r < base[1] {
            round(Round::Long(r), &mut out)?;
        }
    }
    let (long, mut added) = (base[1] > 0, [0, 0]);
    loop {
        let judged = [judge(&out.passes), judge(&out.pieces), judge(&out.long)];
        let lacking = !judged[0].told() || !judged[1].told() || (long && !judged[2].told());
        let more = [
            !(judged[0].decided(added[0]) && judged[1].decided(added[0])) && base[0] + added[0] < MOST_ROUNDS * base[0],
            long && !judged[2].decided(added[1]) && base[1] + added[1] < MOST_ROUNDS * base[1],
        ];
        if lacking || more == [false, false] || elapsed() >= MOST_SECONDS {
            return Ok((out, judged, added));
        }
        going_on(&judged, added);
        if more[0] {
            round(Round::Pieces { round: base[0] + added[0], every: 1 }, &mut out)?;
            added[0] += 1;
        }
        if more[1] {
            round(Round::Long(base[1] + added[1]), &mut out)?;
            added[1] += 1;
        }
    }
}

/// A part's verdict, of `runs` runs compared: the candidate's median gain against the defaults (0.03: 3% less of the
/// GPU's time); `half`, the half width of its interval from the runs' spread (Z standard errors); `again`, the defaults'
/// second arm's against the first (0 where the two are alike); and the noise, the larger of `half` and `again`'s size.
#[derive(Clone, Copy, Debug, Default)]
pub struct Judged {
    pub gain: f64,
    pub noise: f64,
    pub half: f64,
    pub again: f64,
    pub runs: usize,
}

impl Judged {
    /// Whether the part has runs enough to be judged (FEWEST).
    pub fn told(&self) -> bool {
        self.runs >= FEWEST
    }

    /// Kept at judgment `look` (0 after the session's rounds, 1 and on after each round more, `rounds`): the gain's
    /// interval clears GAIN, its noise taken at Z_LATER for Z after the first judgment.
    pub fn kept(&self, look: usize) -> bool {
        self.told() && self.gain - self.noise * if look == 0 { 1.0 } else { Z_LATER / Z } >= GAIN
    }

    /// Settled as no gain of GAIN: the interval's top is under it (a loss among them).
    pub fn settled(&self) -> bool {
        self.told() && self.gain + self.noise < GAIN
    }

    /// Kept or settled at judgment `look`.
    pub fn decided(&self, look: usize) -> bool {
        self.kept(look) || self.settled()
    }

    /// A clear loss: as much the other way.
    pub fn lost(&self) -> bool {
        self.told() && self.gain + self.noise <= -GAIN
    }
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    (!v.is_empty()).then(|| if v.len() % 2 == 1 { v[v.len() / 2] } else { (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0 })
}

/// The standard error of the median of `v`, from its spread: 1.4826 MADs make a standard deviation where the runs spread
/// as a normal's, and a median's error is 1.2533 of those over the root of the runs. 0 of no runs.
fn error_of_median(v: &[f64]) -> f64 {
    let Some(mid) = median(v.to_vec()) else { return 0.0 };
    let mad = median(v.iter().map(|x| (x - mid).abs()).collect()).unwrap_or(0.0);
    1.2533 * 1.4826 * mad / (v.len() as f64).sqrt()
}

/// How much wider an interval of `n` values is than a normal's of the same standard error, at 95%: Student's t of n - 1
/// degrees of freedom over 1.96 (1 from 32 values on, and of one).
fn widened(n: usize) -> f64 {
    const T: [f64; 30] = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042];
    n.checked_sub(2).and_then(|i| T.get(i)).map_or(1.0, |t| t / 1.96)
}

/// Judges runs of one part.
///
/// Pieces read by all three arms (`Timed::piece`), in the order read, go in cycles of three: in a cycle each arm read a
/// piece first, second and third once (`run` turns the arm that reads first). Each piece's three times are taken over
/// their mean, so that every piece weighs alike, and summed by arm over the cycle; a cycle gives the candidate's sum over
/// the mean of the defaults' two, and the second arm's over the first. What a first read costs more or less than a
/// repeat (moves that land, caches) is in every arm's sum once, and so in no ratio. The gain is one less the median of the
/// cycles'; the interval's half width Z standard errors of the median of the pieces' own ratios (the candidate over the
/// defaults' two, a piece at a time), widened for the few cycles the median is of. A cycle not whole counts for nothing.
///
/// Passes: each against the median of the defaults' first arm at its length of run, of the lengths with at least two
/// runs of every arm; the error of that median goes into the interval too. Runs of no time (no clock) count for nothing.
pub fn judge(runs: &[Timed]) -> Judged {
    let mut by_piece: BTreeMap<usize, [Option<f64>; 3]> = BTreeMap::new();
    runs.iter().filter_map(|r| r.piece.map(|p| (p, r))).for_each(|(p, r)| by_piece.entry(p).or_default()[r.arm] = Some(r.seconds).filter(|&s| s > 0.0));
    if !by_piece.is_empty() {
        // The pieces in the order read, by cycle; a cycle with a piece missing a time is left out whole.
        let pieces: Vec<[Option<f64>; 3]> = by_piece.into_values().collect();
        let cycles: Vec<Vec<[f64; 3]>> = pieces.chunks_exact(ARMS.len()).filter_map(|cycle| cycle.iter().map(|&[a, c, b]| Some([a?, c?, b?])).collect::<Option<Vec<_>>>()).collect();
        let each: Vec<f64> = cycles.iter().flatten().map(|&[a, c, b]| 2.0 * c / (a + b)).collect();
        let (mut candidate, mut again) = (vec![], vec![]);
        for cycle in &cycles {
            let mut sums = [0.0; 3];
            for &[a, c, b] in cycle {
                let mean = (a + b + c) / 3.0;
                sums = [sums[0] + a / mean, sums[1] + c / mean, sums[2] + b / mean];
            }
            candidate.push(2.0 * sums[1] / (sums[0] + sums[2]));
            again.push(sums[2] / sums[0]);
        }
        let (Some(c), Some(a)) = (median(candidate.clone()), median(again)) else { return Judged::default() };
        let half = Z * widened(candidate.len()) * error_of_median(&each);
        return Judged { gain: 1.0 - c, noise: half.max((1.0 - a).abs()), half, again: 1.0 - a, runs: each.len() };
    }
    let (mut candidate, mut again, mut first) = (vec![], vec![], vec![]);
    let mut by_length: BTreeMap<usize, [Vec<f64>; 3]> = BTreeMap::new();
    runs.iter().filter(|r| r.seconds > 0.0).for_each(|r| by_length.entry(r.positions).or_default()[r.arm].push(r.seconds));
    for arms in by_length.values().filter(|a| a.iter().all(|v| v.len() >= 2)) {
        let Some(mid) = median(arms[0].clone()) else { continue };
        candidate.extend(arms[1].iter().map(|s| s / mid));
        again.extend(arms[2].iter().map(|s| s / mid));
        first.extend(arms[0].iter().map(|s| s / mid));
    }
    let (Some(c), Some(a)) = (median(candidate.clone()), median(again)) else { return Judged::default() };
    let half = Z * (error_of_median(&candidate).powi(2) + error_of_median(&first).powi(2)).sqrt();
    Judged { gain: 1.0 - c, noise: half.max((1.0 - a).abs()), half, again: 1.0 - a, runs: candidate.len() }
}

/// The session's bits under both sets: `prompt` read in pieces of `pieces`' lengths and a reply of `reply` tokens
/// written, from position 0, nothing moving (`still`), every layer's numbers in a trace (`Qwen4::trace_to`, beside
/// `dir`). A first run with the defaults is not compared: the moves the session made before it that arrive late
/// (moves.rs `Late`) are VRAM's by its end, so that VRAM holds the same experts in the runs compared, as the hashes need.
/// Then the defaults and the candidate; where those differ, the defaults again, to tell the candidate's other numbers
/// from a VRAM that still changed. The lines compared, or what differs where.
///
/// The reply is written a token a step, with no drafts (`draft` 0, the head only keeping up): the head's guesses are not
/// the output, which is the model's alone, and a head whose guess at a place differed from one run to the next stopped
/// tunes whose model gave the same numbers in every run (issue #17: a fine-tune's file on an RX 9070 XT, the guesses at the
/// reply's first place other in the defaults' second run). Written so, the reply also judges a step's shapes at one
/// position, which before only the head's draft steps ran here.
pub fn bits(m: &mut Qwen4, prompt: &[u32], pieces: &[usize], reply: usize, dir: &Path) -> io::Result<Result<usize, String>> {
    let (still, draft) = (m.still, m.draft);
    (m.still, m.draft) = (true, 0);
    let settled = one(m, 0, prompt, pieces, reply, dir).map(|_| ());
    let (a, b) = match settled.and_then(|_| Ok((one(m, 0, prompt, pieces, reply, dir)?, one(m, 1, prompt, pieces, reply, dir)?))) {
        Ok(two) => two,
        Err(e) => {
            (m.still, m.draft) = (still, draft);
            return Err(e);
        }
    };
    let found = match differ(&a, &b) {
        None => Ok(a.1.len()),
        Some(why) => match one(m, 0, prompt, pieces, reply, dir).map(|again| differ(&a, &again)) {
            Ok(None) => Err(why),
            Ok(Some(again)) => Err(format!("could not compare them: the defaults themselves gave other numbers in a second run ({again}; the proposed shapes' run: {why})")),
            Err(e) => Err(e.to_string()),
        },
    };
    (m.still, m.draft) = (still, draft);
    m.use_shapes(0);
    m.reset();
    Ok(found)
}

/// One run of `bits` with set `set`: the tokens written and the trace's lines (`numbers`).
fn one(m: &mut Qwen4, set: usize, prompt: &[u32], pieces: &[usize], reply: usize, dir: &Path) -> io::Result<(Vec<u32>, Vec<String>)> {
    m.use_shapes(set);
    m.reset();
    let file = dir.join(format!("tune-bits-{set}.trace"));
    m.trace_to(Some(std::fs::File::create(&file)?));
    let (mut at, mut logits, mut k) = (0, vec![], 0);
    while at < prompt.len() {
        let n = pieces[k % pieces.len()].min(prompt.len() - at);
        logits = m.batch(&prompt[at..at + n], false)?;
        (at, k) = (at + n, k + 1);
    }
    let (mut written, mut run) = (vec![crate::sampling::most_likely(&logits).0], 0);
    while run < reply {
        m.write_most_likely(written[run], &mut |best| {
            run += 1;
            if run < reply {
                written.push(best);
            }
            run < reply
        })?;
    }
    m.trace_to(None);
    let lines = std::fs::read_to_string(&file)?.lines().map(numbers).collect();
    let _ = std::fs::remove_file(&file);
    Ok((written, lines))
}

/// Where two runs of `one` differ, if they do.
fn differ(a: &(Vec<u32>, Vec<String>), b: &(Vec<u32>, Vec<String>)) -> Option<String> {
    if a.0 != b.0 {
        let at = a.0.iter().zip(&b.0).position(|(x, y)| x != y).unwrap_or(a.0.len().min(b.0.len()));
        return Some(format!("the tokens written part at token {at} of {}", a.0.len()));
    }
    match a.1.iter().zip(&b.1).position(|(x, y)| x != y) {
        Some(at) => Some(format!("the traces part at line {at} of {}: {} | {}", a.1.len(), a.1[at], b.1[at])),
        None if a.1.len() != b.1.len() => Some(format!("the traces have {} and {} lines", a.1.len(), b.1.len())),
        None => None,
    }
}

/// A trace's line without what depends on where the experts are rather than on the numbers: the experts read from the
/// drive (`read`), VRAM's slots and RAM's experts (`slot`, `ram`), and the moves.
fn numbers(line: &str) -> String {
    let words: Vec<&str> = line.split(' ').collect();
    let mut kept = vec![];
    let mut i = 0;
    while i < words.len() {
        match words[i] {
            "read" | "slot" | "ram" => i += 2,
            "moves" => break,
            w => {
                kept.push(w);
                i += 1;
            }
        }
    }
    kept.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(arm: usize, seconds: f64, positions: usize) -> Timed {
        Timed { arm, seconds, positions, piece: None }
    }

    #[test]
    fn a_part_is_judged_on_its_lengths_of_run() {
        // Passes of 1 and 4 positions; the candidate 5% faster at both, the second arm as the first.
        let mut runs = vec![];
        for i in 0..6 {
            let wobble = 1.0 + 0.001 * i as f64;
            runs.extend([t(0, 1.0 * wobble, 1), t(1, 0.95 * wobble, 1), t(2, 1.0 * wobble, 1), t(0, 3.0 * wobble, 4), t(1, 2.85 * wobble, 4), t(2, 3.0 * wobble, 4)]);
        }
        runs.push(t(1, 0.5, 7)); // a length with too few runs of an arm counts for nothing
        let j = judge(&runs);
        assert!((j.gain - 0.05).abs() < 0.004 && j.noise < 0.004 && j.runs == 12 && j.kept(0) && !j.lost(), "{j:?}");
        // The second arm as far off as the gain: not kept.
        let loud: Vec<Timed> = runs.iter().map(|r| if r.arm == 2 { t(2, r.seconds * 1.04, r.positions) } else { *r }).collect();
        assert!(!judge(&loud).kept(0) && !judge(&loud).settled());
        // No clock: no runs, nothing told.
        let none: Vec<Timed> = runs.iter().map(|r| t(r.arm, 0.0, r.positions)).collect();
        assert!(!judge(&none).told() && !judge(&none).kept(0) && !judge(&none).settled());
        // Pieces read by every arm: each against the defaults' two runs of it, whatever its depth costs; a cycle not whole
        // (the 13th piece) and a piece without a time (in the fifth cycle) count for nothing.
        let mut pieces: Vec<Timed> = (0..16).flat_map(|p| {
            let deep = 1.0 + 0.05 * p as f64;
            [(0, 1.0), (1, 0.96), (2, 1.0)].map(|(arm, x)| Timed { arm, seconds: deep * x, positions: 300, piece: Some(p) })
        }).collect();
        pieces[3 * 13].seconds = 0.0;
        let j = judge(&pieces);
        assert!((j.gain - 0.04).abs() < 1e-9 && j.noise < 1e-9 && j.runs == 12 && j.kept(0) && j.kept(1), "{j:?}");
        assert!((widened(6) - 2.571 / 1.96).abs() < 1e-9 && widened(32) == 1.0 && widened(1) == 1.0);
        assert_eq!((arm(0), arm(1), arm(2), arm(3), arm(4), arm(5), arm(6)), (0, 1, 2, 1, 2, 0, 2));
        assert_eq!(numbers("B 5 3 x 00aa picks 0b sums 0c slot 0d ram 0e moves (1, 2)"), "B 5 3 x 00aa picks 0b sums 0c");
        assert_eq!(numbers("S 5 3 x 01 sum 02 cpu 4 read 2 picks 3:0.5"), "S 5 3 x 01 sum 02 cpu 4 picks 3:0.5");
        let s = Session { texts: vec![vec![0; 700]], pieces: vec![300, 64], reply: 30, rounds: 2, long: 0 };
        assert_eq!((s.cut(0, 700), s.cut(1, 200), s.cut(2, 300)), (vec![300, 300, 100], vec![64, 64, 64, 8], vec![300]));
        // Round 0: pieces of 300, 300 and 100, the first by the three arms; round 1: ten of 64 and one of 60, of which the
        // pieces 3, 6, 9 and 12 (by the count of all) by the three arms; a reply of 30 after each.
        assert_eq!(s.tokens(), (3 * 300 + 300 + 100 + 30) + (4 * 3 * 64 + 6 * 64 + 60 + 30));
        // A long round reads the text again, every piece by the three arms; the session's texts in pieces the matrix units
        // take, of 512 positions or more.
        assert_eq!(Session { long: 2, ..s }.tokens(), (3 * 300 + 300 + 100 + 30) + (4 * 3 * 64 + 6 * 64 + 60 + 30) + 2 * 3 * 700);
        assert_eq!((cut(LONG, 1354), cut(LONG, 1200)), (vec![677, 677], vec![677, 523]));
    }

    /// xorshift64*, and the normal draws of Box and Muller.
    struct Draws(u64);

    impl Draws {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }

        fn normal(&mut self) -> f64 {
            (-2.0 * self.uniform().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.uniform()).cos()
        }
    }

    /// 18 pieces read by every arm as `run` reads them (the arm that reads first turning), each run's time off by a normal
    /// share of `noise`, the candidate `faster`, and a piece's first read `first` dearer than its repeats.
    fn triples(d: &mut Draws, noise: f64, faster: f64, first: f64) -> Vec<Timed> {
        (0..18)
            .flat_map(|p| {
                let deep = 0.1 + 0.002 * p as f64;
                (0..3).map(|j| (p % 3 + j) % 3).enumerate().map(|(place, arm)| Timed { arm, seconds: deep * (1.0 - if arm == 1 { faster } else { 0.0 }) * (1.0 + if place == 0 { first } else { 0.0 }) * (1.0 + noise * d.normal()).max(0.05), positions: 300, piece: Some(p) }).collect::<Vec<_>>()
            })
            .collect()
    }

    /// A first read 4% dearer than its repeats, and a candidate no faster (runs 0.3% apart): no gain is found, in 400
    /// verdicts; where each piece's ratio is taken alone, the candidate, read first in a third of the pieces, looks more
    /// than 1% faster in every one (1.96% with no noise).
    #[test]
    fn a_first_read_s_own_cost_is_no_gain() {
        for seed in 0..400u64 {
            let mut d = Draws(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
            let runs = triples(&mut d, 0.003, 0.0, 0.04);
            let j = judge(&runs);
            assert!(!j.kept(0) && j.gain.abs() < 0.005, "seed {seed}: {j:?}");
            let alone: Vec<f64> = runs.chunks_exact(3).map(|t| {
                let at = |arm: usize| t.iter().find(|r| r.arm == arm).map_or(0.0, |r| r.seconds);
                2.0 * at(1) / (at(0) + at(2))
            }).collect();
            assert!(1.0 - median(alone).unwrap() > 0.01, "seed {seed}");
        }
    }

    /// A made-up session as `run` reads one: the code prompt (1,354 tokens) and the article (1,200) in pieces of 300, 160
    /// and 96 by round, every `every`-th piece by every arm (the arm that reads first turning with them), and a reply of
    /// 80 passes of 1 to 4 positions; each run's time off by a normal share of `noise`, the candidate faster by `faster`
    /// (writing, reading).
    struct MadeUp {
        d: Draws,
        noise: f64,
        faster: [f64; 3],
        piece: usize,
        trip: usize,
        long: usize,
    }

    impl MadeUp {
        fn new(seed: u64, noise: f64, faster: [f64; 3]) -> MadeUp {
            MadeUp { d: Draws(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1), noise, faster, piece: 0, trip: 0, long: 0 }
        }

        /// A long round: the two texts in pieces of LONG, each by every arm, the candidate faster by `faster[2]`.
        fn long(&mut self, out: &mut Measured) {
            for len in [1354usize, 1200] {
                let mut at = 0;
                for n in cut(LONG, len) {
                    for j in 0..3 {
                        let arm = (self.long + j) % 3;
                        let seconds = self.time(arm, 2, (0.1 + 0.0001 * at as f64) * n as f64 / 677.0);
                        out.long.push(Timed { arm, seconds, positions: n, piece: Some(self.long) });
                    }
                    (self.long, at) = (self.long + 1, at + n);
                }
            }
        }

        fn time(&mut self, arm: usize, part: usize, base: f64) -> f64 {
            base * (1.0 - if arm == 1 { self.faster[part] } else { 0.0 }) * (1.0 + self.noise * self.d.normal()).max(0.05)
        }

        fn round(&mut self, round: usize, every: usize, out: &mut Measured) {
            for (t, len) in [1354usize, 1200].into_iter().enumerate() {
                let size = [300, 160, 96][round % 3];
                let mut at = 0;
                while at < len {
                    let n = size.min(len - at);
                    if self.piece % every == 0 {
                        for j in 0..3 {
                            let arm = (self.trip + j) % 3;
                            let seconds = self.time(arm, 1, (0.05 + 0.0001 * at as f64) * n as f64 / 300.0);
                            out.pieces.push(Timed { arm, seconds, positions: n, piece: Some(self.piece) });
                        }
                        self.trip += 1;
                    }
                    (self.piece, at) = (self.piece + 1, at + n);
                }
                for k in 0..80 {
                    let (a, positions) = ((arm(k) + round * 2 + t) % 3, 1 + (4.0 * self.d.uniform()) as usize);
                    let seconds = self.time(a, 0, 0.009 + 0.002 * positions as f64);
                    out.passes.push(Timed { arm: a, seconds, positions, piece: None });
                }
            }
        }
    }

    /// A made-up verdict as `rounds` runs one, with `long` long rounds: its last judgment (writing, reading, long pieces)
    /// and the rounds it added (of pieces, long).
    fn verdict_of(seed: u64, noise: f64, faster: [f64; 3], long: usize) -> ([Judged; 3], [usize; 2]) {
        let mut made = MadeUp::new(seed, noise, faster);
        let (_, judged, added) = rounds([3, long], &|| 0.0, &mut |r, out| {
            match r {
                Round::Pieces { round, every } => made.round(round, every, out),
                Round::Long(_) => made.long(out),
            }
            Ok(())
        }, &mut |_, _| {})
        .unwrap();
        (judged, added)
    }

    /// A made-up verdict without long rounds: its last judgment (writing, reading) and the rounds it added.
    fn verdict(seed: u64, noise: f64, faster: [f64; 2]) -> ([Judged; 2], usize) {
        let ([w, r, _], [added, _]) = verdict_of(seed, noise, [faster[0], faster[1], 0.0], 0);
        ([w, r], added)
    }

    /// Long rounds judge the long pieces apart, on made-up sessions, 400 each: a candidate 4% faster on long pieces alone,
    /// on a PC whose runs are 1% apart, is kept there and settled as no gain in writing and reading; one no faster is
    /// settled there in most; a session without long rounds judges no long pieces.
    #[test]
    fn long_rounds_judge_the_long_pieces_apart() {
        let (mut kept, mut settled, mut added) = (0, 0, 0);
        for seed in 0..400 {
            let ([w, r, l], more) = verdict_of(seed, 0.01, [0.0, 0.0, 0.04], LONG_ROUNDS);
            assert!(w.settled() && r.settled() && !l.lost() && l.runs >= FEWEST, "seed {seed}: {w:?} {r:?} {l:?}");
            kept += l.kept(more[1]) as usize;
            let ([_, _, l], more) = verdict_of(seed, 0.01, [0.0; 3], LONG_ROUNDS);
            assert!(!l.kept(more[1]), "seed {seed}: {l:?}");
            (settled, added) = (settled + l.settled() as usize, added + more[1]);
        }
        eprintln!("long pieces 4% faster, runs 1% apart: kept in {kept} of 400; no faster: settled in {settled} of 400, the long rounds gone on {:.2} on average", added as f64 / 400.0);
        assert!(kept >= 380 && settled >= 380);
        let ([_, _, l], more) = verdict_of(1, 0.01, [0.0; 3], 0);
        assert!(l.runs == 0 && more[1] == 0);
    }

    /// The verdict goes on where it cannot tell, on made-up sessions, 400 each: a candidate no faster on a PC whose runs
    /// are 1.2% apart (a first judgment's noise about 1.1%) is settled, the defaults best, in all, at the first judgment in
    /// nearly all; on one whose runs are 5% apart, no part is kept, the session goes on, and the defaults are found best
    /// in most; a candidate 3% faster on a PC whose runs are 2% apart is kept, writing in all and reading in most, after
    /// the session went on. The counts are said (`cargo test ... -- --nocapture`).
    #[test]
    fn a_verdict_goes_on_until_it_can_tell() {
        let (mut first, mut checked, mut added) = (0, 0, 0);
        for seed in 0..400 {
            let ([w, r], more) = verdict(seed, 0.012, [0.0; 2]);
            assert!(w.settled() && r.settled() && !w.kept(more) && !r.kept(more), "seed {seed}: {w:?} {r:?}");
            first += (more == 0) as usize;
        }
        eprintln!("no gain, runs 1.2% apart: the defaults best in 400 of 400, {first} at the first judgment");
        assert!(first >= 380);
        for seed in 0..400 {
            let ([w, r], more) = verdict(seed, 0.05, [0.0; 2]);
            assert!(!w.kept(more) && !r.kept(more), "seed {seed}: {w:?} {r:?}");
            checked += (w.settled() && r.settled()) as usize;
            added += more;
        }
        eprintln!("no gain, runs 5% apart: the defaults best in {checked} of 400, the session gone on {:.2} rounds on average", added as f64 / 400.0);
        assert!(checked >= 360 && added >= 2 * 400);
        let (mut writes, mut reads, mut added) = (0, 0, 0);
        for seed in 0..400 {
            let ([w, r], more) = verdict(seed, 0.02, [0.03; 2]);
            assert!(!w.lost() && !r.lost(), "seed {seed}: {w:?} {r:?}");
            (writes, reads, added) = (writes + w.kept(more) as usize, reads + r.kept(more) as usize, added + more);
        }
        eprintln!("3% faster, runs 2% apart: writing kept in {writes} of 400, reading in {reads}, the session gone on {:.2} rounds on average", added as f64 / 400.0);
        assert!(writes == 400 && reads >= 360 && added >= 400);
    }

    /// Judging again after each round more keeps no more gains that are not there than judging once did: on made-up sessions
    /// of a candidate no faster on a PC whose runs are 5% apart, 20,000 of them, the parts kept by the verdict as it is, and
    /// by one judgment after the session's rounds (the verdict before it went on). The counts are said.
    #[test]
    fn judging_again_keeps_no_more_false_gains() {
        let (mut again, mut once) = (0, 0);
        for seed in 0..20_000 {
            let ([w, r], more) = verdict(seed, 0.05, [0.0; 2]);
            again += (w.kept(more) || r.kept(more)) as usize;
            let mut made = MadeUp::new(seed, 0.05, [0.0; 3]);
            let mut out = Measured::default();
            (0..3).for_each(|round| made.round(round, EVERY, &mut out));
            once += (judge(&out.passes).kept(0) || judge(&out.pieces).kept(0)) as usize;
        }
        eprintln!("no gain, runs 5% apart, 20,000 verdicts: a part kept in {again} going on as the verdict does, in {once} judged once");
        assert!(again <= once, "{again} for {once}");
    }
}
