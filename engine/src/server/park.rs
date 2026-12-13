//! Conversations parked in RAM (KEYHOLE_PARK=N, N of them; off by default): a client that interleaves
//! conversations (Claude Code's main agent and its side requests, two sessions in turn) no longer has each
//! switch read the whole prompt again. In a real session on the 35B two conversations that differed at
//! token 11, before the checkpoint at the system text's end, were read from zero 14 times: 433 s of its
//! 585 s of prompt reading (the morning report of 2026-12-10, from `results/cache/code.log`).
//!
//! Before a request's read (`switch`): where a parked conversation holds LEAST tokens of the prompt more
//! than the context does, the context is parked and that one taken back (qwen4/park.rs: the same bytes
//! into the same places, so exact); else, where the prompt would throw away LEAST tokens of the context
//! or more, the context is parked as it goes back, the oldest parked one leaving where all N are taken.
//! What the context shares with the prompt stays where it is either way. The model's own turns of a
//! parked conversation render its requests as they do the context's (`own`).
//!
//! Not parked: a context that holds pictures, or one the engine refuses (`Qwen4::park_refused`:
//! KEYHOLE_KVRAM, the never-waiting mode); nothing is with --shed, whose edge is of the conversation the
//! context holds. Each parked conversation takes its keys and values in RAM, ~45 KB a position in 32 bits
//! with Qwen4-35B-A3B's shapes and the head (24 KB with KEYHOLE_KV16): about 2 GB for 44,500 tokens.

use super::repeats::Turn;
use super::*;
use crate::qwen4::Parked;

/// A conversation parked: its tokens and turns as the context held them, and the engine's copy of it.
pub(super) struct Slot {
    pub(super) held: Vec<u32>,
    pub(super) turns: Vec<Turn>,
    parked: Parked,
    used: Instant,
}

/// How many conversations stay parked at most: KEYHOLE_PARK=N; 0 (the default), none.
pub(super) fn slots() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("KEYHOLE_PARK").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// A context is parked, or a parked one taken back, only for this many tokens of a prompt or more: a
/// shorter one reads in about a second.
pub(super) const LEAST: usize = 1024;

/// The tokens `held` and `prompt` share from their start.
pub(super) fn common(held: &[u32], prompt: &[u32]) -> usize {
    held.iter().zip(prompt).take_while(|(a, b)| a == b).count()
}

/// Which parked conversation to take back for a prompt, if any (`switch`): the one that holds most of it,
/// where that is LEAST tokens more than the context keeps (`kept`). `upto`: where the prompt's first
/// picture begins (a parked conversation holds none), or its last token, which is always run.
pub(super) fn best(parked: &[(usize, &[u32])], prompt: &[u32], kept: usize, upto: usize) -> Option<usize> {
    let (i, n) = parked.iter().map(|&(i, held)| (i, common(held, prompt).min(upto))).max_by_key(|&(i, n)| (n, std::cmp::Reverse(i)))?;
    (n >= kept + LEAST).then_some(i)
}

impl Server {
    /// Before the read of `prompt` (the module's documentation): parks the context and takes back a parked
    /// conversation where that holds more of it, or parks the context where the prompt throws much of it away.
    /// Returns a line for the log, or None where nothing changed.
    pub(super) fn switch(&mut self, prompt: &[u32], marks: &[(usize, u64)]) -> io::Result<Option<String>> {
        if slots() == 0 || self.shed.is_some() {
            return Ok(None);
        }
        let kept = self.kept(prompt, marks);
        let upto = marks.first().map_or(prompt.len() - 1, |m| m.0).min(prompt.len() - 1);
        let listed: Vec<(usize, &[u32])> = self.parked.iter().enumerate().map(|(i, s)| (i, s.held.as_slice())).collect();
        let back = best(&listed, prompt, kept, upto);
        let parkable = self.pictured.is_empty() && self.m.pos == self.held.len() && self.m.park_refused().is_none();
        let away = parkable && self.held.len() >= LEAST && self.held.len() - kept >= LEAST;
        if back.is_none() && !away {
            return Ok(None);
        }
        let t0 = Instant::now();
        let taken = back.map(|i| self.parked.remove(i));
        let mut said = vec![];
        if away {
            while self.parked.len() >= slots() {
                let oldest = (0..self.parked.len()).min_by_key(|&i| self.parked[i].used).expect("a parked conversation");
                let gone = self.parked.remove(oldest);
                said.push(format!("the one parked with {} tokens leaves", gone.held.len()));
            }
            if let Some(parked) = self.m.park(kept) {
                said.push(format!("the context's {} tokens parked ({:.2} GB)", self.held.len(), parked.bytes as f64 / 1e9));
                let turns = self.turns.clone();
                self.parked.push(Slot { held: self.held.clone(), turns, parked, used: Instant::now() });
            }
        }
        if let Some(slot) = taken {
            let n = common(&slot.held, prompt);
            said.push(format!("a parked conversation of {} tokens taken back, which holds {n} of the prompt where the context held {kept}", slot.held.len()));
            self.m.unpark(slot.parked, &slot.held)?;
            (self.held, self.turns) = (slot.held, slot.turns);
            self.pictured.clear();
        }
        self.m.gpu().wait();
        Ok(Some(format!("{} in {:.3} s", said.join("; "), t0.elapsed().as_secs_f64())))
    }

    /// The model's own turn for message `m` after `before`: the context's, or a parked conversation's
    /// (`repeats::own`), so that a request of a parked conversation renders as the context would have it.
    pub(super) fn own_turn(&self, before: &[u32], m: &conversation::Message) -> Option<Vec<u32>> {
        super::repeats::own(&self.turns, &self.held, before, m).or_else(|| self.parked.iter().find_map(|s| super::repeats::own(&s.turns, &s.held, before, m)))
    }
}

#[cfg(test)]
mod tests {
    use super::{best, common, LEAST};

    #[test]
    fn a_parked_conversation_is_taken_back_where_it_holds_least_more() {
        let a: Vec<u32> = (0..5000).collect();
        let mut b = a.clone();
        b[11] = 99_999; // another conversation from token 11, as Claude Code's side requests are
        let prompt_a: Vec<u32> = a.iter().copied().chain([7, 7, 7]).collect();
        assert_eq!(common(&a, &prompt_a), 5000);
        // The context holds b: 11 tokens of a's next prompt; the parked a holds all 5,000.
        assert_eq!(best(&[(0, &a)], &prompt_a, common(&b, &prompt_a), prompt_a.len() - 1), Some(0));
        // Not for fewer than LEAST more than the context keeps.
        assert_eq!(best(&[(0, &a)], &prompt_a, 5000 - LEAST + 1, prompt_a.len() - 1), None);
        // Up to the prompt's first picture only.
        assert_eq!(best(&[(0, &a)], &prompt_a, 11, 500), None);
        assert_eq!(best(&[(0, &a)], &prompt_a, 11, 11 + LEAST), Some(0));
        // Of two, the one that holds more; of equals, the first.
        let short: Vec<u32> = a[..2000].to_vec();
        assert_eq!(best(&[(0, &short), (1, &a)], &prompt_a, 0, prompt_a.len() - 1), Some(1));
        assert_eq!(best(&[(0, &a), (1, &a)], &prompt_a, 0, prompt_a.len() - 1), Some(0));
        assert_eq!(best(&[], &prompt_a, 0, prompt_a.len() - 1), None);
    }
}
