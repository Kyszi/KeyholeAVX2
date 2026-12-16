//! Drafts copied from the context (prompt lookup decoding, docs/prior-art.md; docs/qwen4-mtp.md
//! section 13): the context's tokens, where each run of its last few tokens last ended, and how
//! often a copied draft was the text, which decides how far a pass copies (`Qwen4::drafts`). The
//! model checks every draft as it checks the head's, so the text is the text without them.
//!
//! A pass on `token` at position p looks up the longest of RUNS of the context's last tokens
//! (`token` the last of them) at the latest earlier place where it also ends, measures the match
//! back from there, and proposes the tokens that followed that place: a file written again, an
//! edit's old text, a path, a quoted block. How often such a draft is the text depends on how
//! long the match is (a replay of recorded sessions, `lab/qlookup.py`: the next token was the
//! copy's at 33% of matches of 2 tokens, 77% of 8 to 11, 98% of 32 or more), and once a copied
//! draft is the text the match is one token longer. So the guard counts, by the match's length
//! when each copied draft was checked, how often it was kept (`chance`), starting from that
//! replay, and a pass copies while the chance that all its copied drafts so far are the text
//! stays at the floor or above (`floor`): where a further position of a pass costs a third of a
//! written token, a draft kept one time in three pays for its position.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// The most drafts a pass copies: a short run's room less its token (SHORT). Each one past the
/// head's own most is a further copy of the recurrent layers' state in VRAM (open.rs).
pub(super) const MOST: usize = super::SHORT - 1;
/// The runs of the context's last tokens looked up, longest first: a match is the latest earlier
/// place where the longest of them that has one also ends.
const RUNS: [usize; 5] = [32, 16, 8, 4, 2];
/// A match is measured back to this many tokens at most.
const LONGEST: usize = 64;
/// The classes of a match's length (each from this many tokens on, to the next), and how often
/// the token after a match of that class was the one that had followed its place, in the replay
/// (`lab/qlookup.py` on the recorded sessions, drawn as the app draws): where the guard starts.
const CLASSES: [usize; 8] = [2, 3, 4, 6, 8, 12, 16, 32];
const PRIOR: [f64; 8] = [0.33, 0.52, 0.61, 0.72, 0.77, 0.86, 0.90, 0.98];
/// PRIOR counts as this many drafts of its class; past MEMORY drafts of a class its counts are
/// halved, so that the guard follows what the last few dozen copied drafts did.
const WEIGHT: f64 = 4.0;
const MEMORY: f64 = 64.0;
/// A copied draft whose chance is at least this is drafted without the head's step for it: a
/// step costs 0.8 to 1.0 ms, and a copy that the head would not have confirmed loses the head's
/// own drafts of the pass, worth some 7 ms (0.8 tokens of 9 ms) on Qwen4-35B-A3B's 4-bit file.
pub(super) const TRUST: f64 = 0.9;

/// What KEYHOLE_LOOKUP asks for: None, no copying (0); Some((everywhere, floor)): copying, never
/// waiting too where `everywhere` (set to 1 or to a floor), at `floor` (a number between 0 and 1)
/// or by what a position costs (None; `Lookup::floor`). Unset: copying where a pass writes exactly.
fn setting() -> Option<(bool, Option<f64>)> {
    match std::env::var("KEYHOLE_LOOKUP") {
        Err(_) => Some((false, None)),
        Ok(v) => match v.parse::<f64>() {
            Ok(p) if p == 0.0 => None,
            Ok(p) if p == 1.0 => Some((true, None)),
            Ok(p) if p > 0.0 && p < 1.0 => Some((true, Some(p))),
            _ => panic!("KEYHOLE_LOOKUP takes 0 (off), 1 (on, never waiting too) or a floor between them"),
        },
    }
}

/// The most drafts a pass copies, for the load's copies of the recurrent state (open.rs): MOST
/// where KEYHOLE_LOOKUP leaves copying on for the mode (`never`: never waiting, where copying is
/// on only if KEYHOLE_LOOKUP sets it), else 0.
pub fn room(never: bool) -> usize {
    match setting() {
        Some((everywhere, _)) if everywhere || !never => MOST,
        _ => 0,
    }
}

/// The context's tokens and where its runs of tokens last ended, and the guard's counts.
pub(super) struct Lookup {
    text: Vec<u32>,
    /// [RUNS' index]: a run's key (`key`) -> the position of its last token, at its latest place.
    places: Vec<HashMap<u64, u32, BuildHasherDefault<Same>>>,
    /// [class]: copied drafts checked, and those that were the text.
    tried: [f64; CLASSES.len()],
    kept: [f64; CLASSES.len()],
    floor: Option<f64>,
    /// Copying never waiting too (KEYHOLE_LOOKUP set).
    pub(super) everywhere: bool,
    /// The picks of the positions passes ran, and those VRAM served (`floor`).
    picks: [usize; 2],
    /// The last pass's drafts: each copied one's match length when it was drafted, 0 for the head's.
    pub(super) pending: Vec<usize>,
    /// Passes that copied, of them those with no step of the head's, drafts copied, those kept;
    /// and those counts when a prompt last said them (KEYHOLE_TURNS, `Qwen4::batch`).
    pub(super) counts: [usize; 4],
    pub(super) told: [usize; 4],
}

/// The hasher of keys that are hashes already.
#[derive(Default)]
pub(super) struct Same(u64);

impl Hasher for Same {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("a key is a u64")
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
}

/// A run of tokens' key: FNV-1a over its tokens.
fn key(tokens: impl Iterator<Item = u32>) -> u64 {
    tokens.fold(0xcbf29ce484222325, |h, t| (h ^ t as u64).wrapping_mul(0x100000001b3))
}

/// The class of a match of `len` tokens (CLASSES).
fn class(len: usize) -> usize {
    CLASSES.iter().rposition(|&from| len >= from).unwrap_or(0)
}

impl Lookup {
    /// As KEYHOLE_LOOKUP says (`setting`); None where it is off.
    pub(super) fn new() -> Option<Lookup> {
        let (everywhere, floor) = setting()?;
        let places = RUNS.iter().map(|_| HashMap::default()).collect();
        Some(Lookup { text: vec![], places, tried: [0.0; CLASSES.len()], kept: [0.0; CLASSES.len()], floor, everywhere, picks: [0; 2], pending: vec![], counts: [0; 4], told: [0; 4] })
    }

    /// Positions `at` on now hold `tokens`: those from `at` on that the context held before are
    /// gone. A gap (`at` past the tokens held) leaves the history short, and `find` finds
    /// nothing until the context goes back to where it is whole.
    pub(super) fn put(&mut self, at: usize, tokens: &[u32]) {
        self.cut(at);
        if at == self.text.len() {
            for &t in tokens {
                self.text.push(t);
                self.index(self.text.len() - 1);
            }
        }
    }

    /// The context's tokens before position `len`, as far as the history holds them.
    pub(super) fn before(&self, len: usize) -> &[u32] {
        &self.text[..len.min(self.text.len())]
    }

    /// The context goes back to `len` positions: the places of its runs are found again.
    pub(super) fn cut(&mut self, len: usize) {
        if len < self.text.len() {
            self.text.truncate(len);
            self.places.iter_mut().for_each(|places| places.clear());
            (0..len).for_each(|end| self.index(end));
        }
    }

    /// Files the runs that end at position `end`.
    fn index(&mut self, end: usize) {
        for (places, &n) in self.places.iter_mut().zip(&RUNS) {
            if end + 1 >= n {
                places.insert(key(self.text[end + 1 - n..=end].iter().copied()), end as u32);
            }
        }
    }

    /// For a pass on `token` at position `pos`: the latest earlier place where the longest of RUNS
    /// of the context's last tokens also ends, and the length of the match measured back from
    /// there (at most LONGEST). None where no run of two tokens matches, or the history is not
    /// the context's.
    pub(super) fn find(&self, pos: usize, token: u32) -> Option<(usize, usize)> {
        if self.text.len() != pos {
            return None;
        }
        let at = |i: usize| if i < pos { self.text[i] } else { token };
        for (places, &n) in self.places.iter().zip(&RUNS) {
            if pos < n {
                continue;
            }
            let Some(&end) = places.get(&key((pos + 1 - n..=pos).map(at))) else { continue };
            let end = end as usize;
            if (0..n).any(|i| self.text[end - i] != at(pos - i)) {
                continue; // another run with the same key
            }
            let mut len = n;
            while len < LONGEST && len <= end && self.text[end - len] == at(pos - len) {
                len += 1;
            }
            return Some((end, len));
        }
        None
    }

    /// The copy's next draft, after `drafts` (those of the pass so far, the copy's): the token
    /// that followed the match's place `end` as many positions on, out of the context, the pass's
    /// `token` at `pos`, and the drafts (a copy may run into what it copies: a repeated pattern).
    pub(super) fn next(&self, pos: usize, token: u32, end: usize, drafts: &[u32]) -> u32 {
        let i = end + 1 + drafts.len();
        match i.cmp(&pos) {
            std::cmp::Ordering::Less => self.text[i],
            std::cmp::Ordering::Equal => token,
            std::cmp::Ordering::Greater => drafts[i - pos - 1],
        }
    }

    /// How often a copied draft drafted at a match of `len` tokens was the text: what the guard
    /// counted of the match's class, with PRIOR.
    pub(super) fn chance(&self, len: usize) -> f64 {
        let c = class(len);
        (self.kept[c] + WEIGHT * PRIOR[c]) / (self.tried[c] + WEIGHT)
    }

    /// The floor of the chance that a pass's copied drafts so far are all the text: KEYHOLE_LOOKUP's,
    /// or what a further position costs against a written token. On Qwen4-35B-A3B a further
    /// position of a pass cost 2 to 3.5 ms where a token cost 8.2 to 9.7 with the experts in 4
    /// bits (VRAM served 86 to 93% of the picks), and 6 to 9 ms for 13 to 15 with them in 8 bits
    /// (62 to 77%): a draft pays if it is the text 0.3 and 0.55 of the time. The line through
    /// those two, by the share of the passes' picks that VRAM did not serve, held to 0.3 to 0.9
    /// (results/qwen.md, "Drafts copied from the context").
    pub(super) fn floor(&self) -> f64 {
        self.floor.unwrap_or_else(|| {
            let [all, vram] = self.picks;
            let missed = if all == 0 { 0.25 } else { 1.0 - vram as f64 / all as f64 };
            (0.15 + 1.5 * missed).clamp(0.3, 0.9)
        })
    }

    /// A pass's picks: `all` of its positions', `vram` of them from VRAM.
    pub(super) fn picked(&mut self, all: usize, vram: usize) {
        self.picks = [self.picks[0] + all, self.picks[1] + vram];
    }

    /// What the pass's checking run said of the drafts `pending` describes: the first `kept` were
    /// the text. Each copied one up to the first that was not is counted in its match's class.
    pub(super) fn learn(&mut self, kept: usize) {
        let pending = std::mem::take(&mut self.pending);
        let copied = pending.iter().filter(|&&len| len > 0).count();
        if copied > 0 {
            self.counts[0] += 1;
            self.counts[2] += copied;
            self.counts[3] += pending.iter().take(kept).filter(|&&len| len > 0).count();
        }
        for (j, &len) in pending.iter().enumerate().take(kept + 1).filter(|(_, &len)| len > 0) {
            let c = class(len);
            (self.tried[c], self.kept[c]) = (self.tried[c] + 1.0, self.kept[c] + (j < kept) as u8 as f64);
            if self.tried[c] >= MEMORY {
                (self.tried[c], self.kept[c]) = (self.tried[c] / 2.0, self.kept[c] / 2.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup(text: &[u32]) -> Lookup {
        let places = RUNS.iter().map(|_| HashMap::default()).collect();
        let mut l = Lookup { text: vec![], places, tried: [0.0; CLASSES.len()], kept: [0.0; CLASSES.len()], floor: None, everywhere: false, picks: [0; 2], pending: vec![], counts: [0; 4], told: [0; 4] };
        l.put(0, text);
        l
    }

    #[test]
    fn a_copy_is_found_and_carries_on() {
        // "1 2 3 4 5 9 ... 1 2 3" and the pass's token 4: the match "1 2 3 4" ends at 3; 5 and 9 follow it.
        let l = lookup(&[1, 2, 3, 4, 5, 9, 7, 1, 2, 3]);
        let (end, len) = l.find(10, 4).unwrap();
        assert_eq!((end, len), (3, 4));
        assert_eq!(l.next(10, 4, end, &[]), 5);
        assert_eq!(l.next(10, 4, end, &[5]), 9);
        // No run of two tokens matches "3 8".
        assert_eq!(l.find(10, 8), None);
        // A history that is not the context's finds nothing.
        assert_eq!(l.find(9, 4), None);
    }

    #[test]
    fn a_copy_runs_into_itself() {
        // "7 7 7" and the token 7: the latest earlier "7 7" ends at 2; the copy proposes 7s on.
        let l = lookup(&[5, 7, 7, 7]);
        let (end, len) = l.find(4, 7).unwrap();
        assert_eq!((end, len), (3, 3));
        let mut drafts = vec![];
        for _ in 0..4 {
            drafts.push(l.next(4, 7, end, &drafts));
        }
        assert_eq!(drafts, [7, 7, 7, 7]);
    }

    #[test]
    fn going_back_forgets_the_places_after() {
        let mut l = lookup(&[1, 2, 3, 1, 2, 4]);
        assert_eq!(l.find(6, 1).map(|(_, len)| len), None); // "4 1" never was
        assert_eq!(l.find(6, 2), None);
        l.cut(4); // 1 2 3 1
        assert_eq!(l.find(4, 2), Some((1, 2))); // "1 2" ends at 1 again, not at 4
        assert_eq!(l.next(4, 2, 1, &[]), 3);
        l.put(4, &[2, 4]);
        assert_eq!(l.find(6, 1), None);
    }

    #[test]
    fn the_guard_counts_by_the_match() {
        let mut l = lookup(&[]);
        let first = l.chance(16);
        // Three copied drafts at a match of 16: two kept, the third not, a fourth not reached.
        l.pending = vec![16, 17, 18, 19];
        l.learn(2);
        assert_eq!(l.counts, [1, 0, 4, 2]);
        assert_eq!(l.tried[class(16)], 3.0);
        assert_eq!(l.kept[class(16)], 2.0);
        assert!(l.chance(16) < first);
        // The head's drafts (0) are not counted.
        l.pending = vec![0, 0];
        l.learn(2);
        assert_eq!(l.counts, [1, 0, 4, 2]);
        assert_eq!(class(2), 0);
        assert_eq!(class(5), 2);
        assert_eq!(class(64), 7);
    }
}
