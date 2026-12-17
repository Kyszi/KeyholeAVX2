//! Conversations parked in RAM (KEYHOLE_PARK=N, N of them; off by default): a client that interleaves
//! conversations (Claude Code's main agent and its side requests, two sessions in turn) no longer has each
//! switch read the whole prompt again. In a real session on the 35B two conversations that differed at
//! token 11, before the checkpoint at the system text's end, were read from zero 14 times: 433 s of its
//! 585 s of prompt reading (results/park.md).
//!
//! Before a request's read (`switch`): where a parked conversation holds LEAST tokens of the prompt more
//! than the context does, the context is parked and that one taken back (qwen4/park.rs: the same bytes
//! into the same places, so exact); else, where the prompt would throw away LEAST tokens of the context
//! or more, the context is parked as it goes back, the oldest parked one leaving where all N are taken.
//! What the context shares with the prompt stays where it is either way. The model's own turns of a
//! parked conversation render its requests as they do the context's (`own`).
//!
//! Not parked: a context that holds pictures, or any where the engine refuses (`Qwen4::park_refused`: a
//! picture seen since the load, the never-waiting mode); nothing is with --shed, whose edge is of the
//! conversation the context holds. With KEYHOLE_KVRAM a context past the positions its VRAM cache holds parks
//! the cache's slots and the pools' blocks too (qwen4/park.rs). Each parked conversation takes its keys and values in the process's pageable RAM (fitted on the
//! parks of a served session with the head, results/park.md: some 50 KB a position with 32-bit keys and 30 with
//! KEYHOLE_KV16, beside some 0.4 GB); all of them together at most KEYHOLE_PARK_GB
//! (8), and a park leaves MARGIN of RAM free, the oldest parked leaving first where it would not (`room`);
//! where even that is not enough the context is not parked, which the log says.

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

/// The most RAM all parked conversations take together: KEYHOLE_PARK_GB (GB of 1e9 bytes); 8 unless set.
pub(super) fn cap() -> u64 {
    static GB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GB.get_or_init(|| (std::env::var("KEYHOLE_PARK_GB").ok().and_then(|v| v.parse::<f64>().ok()).filter(|g| *g >= 0.0).unwrap_or(8.0) * 1e9) as u64)
}

/// The physical RAM a park must leave free beside what it takes: past it Windows pages the engine's own
/// store, and a 32 GB PC serving the 35B had 0.4 to 0.6 GB available at its lowest without parking.
pub(super) const MARGIN: u64 = 1_500_000_000;

/// The physical RAM available now (GlobalMemoryStatusEx), or None where it cannot be asked.
#[cfg(windows)]
pub(super) fn available() -> Option<u64> {
    #[repr(C)]
    struct Status {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_file: u64,
        avail_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut status: Status = unsafe { std::mem::zeroed() };
    status.length = std::mem::size_of::<Status>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.avail_phys)
}
/// The same on Linux, /proc/meminfo's MemAvailable.
#[cfg(target_os = "linux")]
pub(super) fn available() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo").ok().and_then(|m| m.lines().find_map(|l| l.strip_prefix("MemAvailable:")).and_then(|v| v.split_whitespace().next()).and_then(|v| v.parse::<u64>().ok())).map(|kb| kb * 1024)
}
#[cfg(not(any(windows, target_os = "linux")))]
pub(super) fn available() -> Option<u64> {
    None
}

/// How many of the parked conversations (their bytes, oldest first) must leave so that a park of `need`
/// bytes keeps all of them within `cap` and leaves `margin` of `available` RAM free (each that leaves gives
/// its bytes back), or None where even all of them leaving is not enough: the context is then not parked.
pub(super) fn room(parked: &[u64], need: u64, cap: u64, available: Option<u64>, margin: u64) -> Option<usize> {
    let fits = |gone: usize| {
        let freed: u64 = parked[..gone].iter().sum();
        let kept: u64 = parked[gone..].iter().sum();
        kept + need <= cap && available.is_none_or(|a| a + freed >= need + margin)
    };
    (0..=parked.len()).find(|&gone| fits(gone))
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
/// picture begins (a parked conversation holds none), or its last token, which is always run. What counts is where
/// the read would go on from, `reach(i, n)` for n shared tokens of conversation i: one taken back for tokens it
/// shared, but with no checkpoint among them, was then read from zero (68 of 242 requests of a day's log).
pub(super) fn best(parked: &[(usize, &[u32])], prompt: &[u32], kept: usize, upto: usize, reach: &dyn Fn(usize, usize) -> usize) -> Option<usize> {
    let (i, n) = parked.iter().map(|&(i, held)| (i, reach(i, common(held, prompt).min(upto)))).max_by_key(|&(i, n)| (n, std::cmp::Reverse(i)))?;
    (n >= kept + LEAST).then_some(i)
}

/// Why parking is off for a whole server, or None: no slots asked for (`slots`), --shed (its edge is of
/// the conversation the context holds, and a parked one would come back with another's), or the engine's
/// own refusal (`Qwen4::park_refused`). Said once in the log where slots were asked for.
pub(super) fn off(slots: usize, shed: bool, engine: Option<&'static str>) -> Option<String> {
    match (slots, shed, engine) {
        (0, _, _) => Some("KEYHOLE_PARK is not set".into()),
        (_, true, _) => Some("--shed is on (its edge is the context's own conversation's)".into()),
        (_, _, Some(why)) => Some(why.into()),
        _ => None,
    }
}

/// What a switch does before a read (`plan`).
#[derive(Debug, PartialEq)]
pub(super) struct Plan {
    /// Take back the parked conversation of this index.
    pub(super) back: Option<usize>,
    /// Park the context first.
    pub(super) park: bool,
    /// Why a context the prompt throws away was not parked, for the log: it is overwritten as without parking.
    pub(super) not_parked: Option<&'static str>,
}

/// The switch before the read of `prompt` (the module's documentation), from the context's `held` tokens, the
/// `kept` of them the prompt shares, and `live`: why the context itself cannot be parked (it holds pictures,
/// or the engine is not where its tokens end), or None. `parked`: each parked conversation's index and tokens;
/// `upto`: where the prompt's first picture begins, or its last token; `from`: where the context would be read on
/// from for those `kept`, and `reach` the same of a parked one (`best`).
#[allow(clippy::too_many_arguments)]
pub(super) fn plan(parked: &[(usize, &[u32])], prompt: &[u32], held: usize, kept: usize, from: usize, upto: usize, live: Option<&'static str>, reach: &dyn Fn(usize, usize) -> usize) -> Plan {
    let back = best(parked, prompt, from, upto, reach);
    let away = held >= LEAST && held - kept.min(held) >= LEAST;
    Plan { back, park: away && live.is_none(), not_parked: live.filter(|_| away) }
}

impl Server {
    /// Says once, at the start, why KEYHOLE_PARK is off where it was asked for.
    pub(super) fn park_said(&self) {
        if slots() > 0 {
            match off(slots(), self.shed.is_some(), self.m.park_refused()) {
                Some(why) => eprintln!("KEYHOLE_PARK={} asked for, but no conversation will be parked: {why}", slots()),
                None => eprintln!("KEYHOLE_PARK={}: up to {} conversations parked in RAM (server/park.rs)", slots(), slots()),
            }
        }
    }

    /// Before the read of `prompt` (the module's documentation): parks the context and takes back a parked
    /// conversation where that holds more of it, or parks the context where the prompt throws much of it away.
    /// Where parking is off it does nothing, but for freeing parked conversations the engine can no longer take
    /// back (a picture seen since they were parked), which it says. Returns a line for the log, or None.
    pub(super) fn switch(&mut self, prompt: &[u32], marks: &[(usize, u64)]) -> io::Result<Option<String>> {
        if let Some(why) = off(slots(), self.shed.is_some(), self.m.park_refused()) {
            if self.parked.is_empty() {
                return Ok(None);
            }
            let gone: usize = self.parked.drain(..).map(|s| s.held.len()).sum();
            return Ok(Some(format!("parking is off from here on ({why}): the parked conversations' {gone} tokens are let go")));
        }
        let kept = self.kept(prompt, marks);
        let upto = marks.first().map_or(prompt.len() - 1, |m| m.0).min(prompt.len() - 1);
        let live = if !self.pictured.is_empty() {
            Some("the context holds pictures")
        } else if self.m.pos != self.held.len() {
            Some("the engine is not where the context's tokens end")
        } else {
            None
        };
        let listed: Vec<(usize, &[u32])> = self.parked.iter().enumerate().map(|(i, s)| (i, s.held.as_slice())).collect();
        let Plan { back, park, not_parked } = plan(&listed, prompt, self.held.len(), kept, self.m.reach(kept), upto, live, &|i, n| self.parked[i].parked.reach(n));
        let mut said = vec![];
        if let Some(why) = not_parked {
            said.push(format!("the context's {} tokens are not parked ({why}) and the prompt goes on from token {kept}", self.held.len()));
        }
        if back.is_none() && !park {
            return Ok((!said.is_empty()).then(|| said.join("; ")));
        }
        let t0 = Instant::now();
        let taken = back.map(|i| self.parked.remove(i));
        if park {
            self.parked.sort_by_key(|p| p.used); // oldest first
            while self.parked.len() >= slots() {
                let gone = self.parked.remove(0);
                said.push(format!("the one parked with {} tokens leaves", gone.held.len()));
            }
            let need = self.m.park_bytes(kept);
            let sizes: Vec<u64> = self.parked.iter().map(|p| p.parked.bytes).collect();
            let free = available();
            match room(&sizes, need, cap(), free, MARGIN) {
                None => said.push(format!(
                    "the context's {} tokens are not parked: {:.2} GB would pass KEYHOLE_PARK_GB {:.1} or leave less than {:.1} GB of RAM free ({} GB available)",
                    self.held.len(),
                    need as f64 / 1e9,
                    cap() as f64 / 1e9,
                    MARGIN as f64 / 1e9,
                    free.map_or("?".into(), |a| format!("{:.2}", a as f64 / 1e9))
                )),
                Some(gone) => {
                    for old in self.parked.drain(..gone) {
                        said.push(format!("the one parked with {} tokens leaves for RAM", old.held.len()));
                    }
                    match self.m.park(kept) {
                        Some(parked) => {
                            said.push(format!("the context's {} tokens parked ({:.2} GB)", self.held.len(), parked.bytes as f64 / 1e9));
                            let turns = self.turns.clone();
                            self.parked.push(Slot { held: self.held.clone(), turns, parked, used: Instant::now() });
                        }
                        None => said.push(format!("the context's {} tokens are not parked: no RAM for {:.2} GB", self.held.len(), need as f64 / 1e9)),
                    }
                }
            }
        }
        if let Some(slot) = taken {
            let n = common(&slot.held, prompt);
            let len = slot.held.len();
            // `unpark` refuses before it changes anything; the context then goes on as it is.
            match self.m.unpark(slot.parked, &slot.held) {
                Ok(()) => {
                    said.push(format!("a parked conversation of {len} tokens taken back, which holds {n} of the prompt where the context held {kept}"));
                    (self.held, self.turns) = (slot.held, slot.turns);
                    self.pictured.clear();
                }
                Err(e) => said.push(format!("a parked conversation of {len} tokens let go, not taken back: {e}")),
            }
        }
        self.m.gpu().wait();
        Ok(Some(format!("{} in {:.3} s", said.join("; "), t0.elapsed().as_secs_f64())))
    }

    /// The most tokens of `prompt` any conversation the server holds shares with it, the context's or a parked
    /// one's: where programs that send one long head with many endings part (`Stay::Branch`).
    pub(super) fn shared(&self, prompt: &[u32], marks: &[(usize, u64)]) -> usize {
        let upto = marks.first().map_or(prompt.len() - 1, |m| m.0).min(prompt.len() - 1);
        self.parked.iter().map(|s| common(&s.held, prompt).min(upto)).fold(self.kept(prompt, marks), usize::max)
    }

    /// The model's own turn for message `m` after `before`: the context's, or a parked conversation's
    /// (`repeats::own`), so that a request of a parked conversation renders as the context would have it.
    pub(super) fn own_turn(&self, before: &[u32], m: &conversation::Message) -> Option<Vec<u32>> {
        super::repeats::own(&self.turns, &self.held, before, m).or_else(|| self.parked.iter().find_map(|s| super::repeats::own(&s.turns, &s.held, before, m)))
    }
}

#[cfg(test)]
mod tests {
    /// A conversation with a checkpoint at every position.
    fn all(_: usize, n: usize) -> usize {
        n
    }

    use super::{best, common, off, plan, room, Plan, LEAST};

    #[test]
    fn a_park_never_passes_the_cap_or_the_free_ram() {
        let gb = 1_000_000_000u64;
        // Room enough: nothing leaves.
        assert_eq!(room(&[2 * gb], gb, 8 * gb, Some(10 * gb), gb), Some(0));
        // Past the cap: the oldest leaves first, as many as it takes.
        assert_eq!(room(&[3 * gb, 3 * gb], 3 * gb, 8 * gb, Some(20 * gb), gb), Some(1));
        // Short of free RAM: leaving gives its bytes back (0.6 GB free, as the served session had).
        assert_eq!(room(&[2 * gb, 2 * gb], 2 * gb, 8 * gb, Some(600_000_000), gb), Some(2));
        // Never enough, even with all gone: not parked.
        assert_eq!(room(&[], 2 * gb, 8 * gb, Some(600_000_000), gb), None);
        assert_eq!(room(&[gb], 9 * gb, 8 * gb, None, gb), None);
        // A cap of 0 parks nothing; free RAM unknown: the cap alone.
        assert_eq!(room(&[], 1, 0, None, gb), None);
        assert_eq!(room(&[], gb, 8 * gb, None, gb), Some(0));
    }

    #[test]
    fn parking_is_off_where_it_cannot_be_exact() {
        assert_eq!(off(1, false, None), None);
        assert!(off(0, false, None).is_some());
        assert!(off(2, true, None).unwrap().contains("--shed"));
        assert!(off(1, false, Some("KEYHOLE_KVRAM keeps old positions in its own pools")).unwrap().contains("KEYHOLE_KVRAM"));
        assert!(off(1, false, Some("a picture has been seen since the load")).unwrap().contains("picture"));
    }

    #[test]
    fn a_context_that_holds_pictures_is_never_parked() {
        let a: Vec<u32> = (0..5000).collect();
        let other: Vec<u32> = (0..3000).map(|t| t + 100_000).collect();
        // The prompt throws the context away: parked where it can be,
        assert_eq!(plan(&[], &other, a.len(), 0, 0, other.len() - 1, None, &all), Plan { back: None, park: true, not_parked: None });
        // and not where it holds pictures, which is said: the context is overwritten as without parking.
        let p = plan(&[], &other, a.len(), 0, 0, other.len() - 1, Some("the context holds pictures"), &all);
        assert_eq!(p, Plan { back: None, park: false, not_parked: Some("the context holds pictures") });
        // A short context, or one the prompt keeps, is neither parked nor said.
        assert_eq!(plan(&[], &other, LEAST - 1, 0, 0, other.len() - 1, Some("x"), &all), Plan { back: None, park: false, not_parked: None });
        assert_eq!(plan(&[], &a, a.len(), a.len() - 1, a.len() - 1, a.len() - 1, None, &all), Plan { back: None, park: false, not_parked: None });
        // A parked one is taken back with the context parked; not past the prompt's first picture.
        let prompt_a: Vec<u32> = a.iter().copied().chain([7]).collect();
        assert_eq!(plan(&[(0, &a)], &prompt_a, other.len(), 0, 0, prompt_a.len() - 1, None, &all), Plan { back: Some(0), park: true, not_parked: None });
        assert_eq!(plan(&[(0, &a)], &prompt_a, other.len(), 0, 0, 100, None, &all).back, None);
    }

    #[test]
    fn a_parked_conversation_is_taken_back_where_it_holds_least_more() {
        let a: Vec<u32> = (0..5000).collect();
        let mut b = a.clone();
        b[11] = 99_999; // another conversation from token 11, as Claude Code's side requests are
        let prompt_a: Vec<u32> = a.iter().copied().chain([7, 7, 7]).collect();
        assert_eq!(common(&a, &prompt_a), 5000);
        // The context holds b: 11 tokens of a's next prompt; the parked a holds all 5,000.
        assert_eq!(best(&[(0, &a)], &prompt_a, common(&b, &prompt_a), prompt_a.len() - 1, &all), Some(0));
        // Not for fewer than LEAST more than the context keeps.
        assert_eq!(best(&[(0, &a)], &prompt_a, 5000 - LEAST + 1, prompt_a.len() - 1, &all), None);
        // Up to the prompt's first picture only.
        assert_eq!(best(&[(0, &a)], &prompt_a, 11, 500, &all), None);
        assert_eq!(best(&[(0, &a)], &prompt_a, 11, 11 + LEAST, &all), Some(0));
        // Of two, the one that holds more; of equals, the first.
        let short: Vec<u32> = a[..2000].to_vec();
        assert_eq!(best(&[(0, &short), (1, &a)], &prompt_a, 0, prompt_a.len() - 1, &all), Some(1));
        assert_eq!(best(&[(0, &a), (1, &a)], &prompt_a, 0, prompt_a.len() - 1, &all), Some(0));
        assert_eq!(best(&[], &prompt_a, 0, prompt_a.len() - 1, &all), None);
    }

    #[test]
    fn one_with_no_checkpoint_in_what_it_shares_is_not_taken_back() {
        let a: Vec<u32> = (0..5000).collect();
        let prompt: Vec<u32> = (0..1579).chain(90_000..92_000).collect(); // the same head, another ending
        let upto = prompt.len() - 1;
        // Its only checkpoint among the 1,579 is at 13: read from there it saves nothing.
        assert_eq!(best(&[(0, &a)], &prompt, 13, upto, &|_, n| if n >= 13 { 13 } else { 0 }), None);
        // With one where the two part (`Stay::Branch`), it is.
        assert_eq!(best(&[(0, &a)], &prompt, 13, upto, &|_, n| if n >= 1579 { 1579 } else { 13 }), Some(0));
    }
}
