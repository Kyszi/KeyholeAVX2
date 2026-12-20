//! Which experts start where, decided from recorded routing; and which trade places later,
//! decided from the tokens since.

use std::io;
use std::path::Path;

/// Uses fade to half every HALF tokens (`Recent`).
const HALF: f32 = 32.0;
/// An expert in RAM takes the place of one in VRAM only if it has been used this many times
/// more, lately (`trades`): an expert used about as much as the one it would replace is not
/// worth a move.
pub const LEAD: f32 = 2.0;

/// How much each expert has been used lately: each use counts 1 when it happens and half as
/// much every HALF tokens after. Follows from the tokens alone.
#[derive(Clone)]
pub struct Recent {
    score: Vec<f32>, // as of token `seen`
    seen: Vec<u32>,
    now: u32,
}

impl Recent {
    pub fn new(pool: usize) -> Recent {
        Recent { score: vec![0.0; pool], seen: vec![0; pool], now: 0 }
    }

    /// The next token, and the experts it used (one entry per use).
    pub fn token(&mut self, used: impl Iterator<Item = u32>) {
        self.now += 1;
        for id in used {
            let i = id as usize;
            self.score[i] = self.of(id) + 1.0;
            self.seen[i] = self.now;
        }
    }

    pub fn of(&self, id: u32) -> f32 {
        self.score[id as usize] * (-((self.now - self.seen[id as usize]) as f32) / HALF).exp2()
    }

    /// `tokens` tokens at once, each with `per` experts of each of `layers` layers of `experts`, token t's k-th of layer
    /// l being `routed[(t * layers + l) * per + k]`: what `token` for each in turn leaves. An expert's score and the
    /// token it was last seen in follow from its own uses alone, so each layer's experts are counted by a task of the
    /// pool's, their uses in the tokens' order: the same numbers.
    pub fn tokens(&mut self, tokens: usize, layers: usize, per: usize, experts: usize, routed: &[u32]) {
        assert!(routed.len() >= tokens * layers * per && self.score.len() >= layers * experts, "a run's routing and the experts it names");
        let (score, seen, now) = (self.score.as_mut_ptr() as usize, self.seen.as_mut_ptr() as usize, self.now);
        crate::cpu::run(layers, &|l: usize| {
            for t in 0..tokens {
                let at = now + t as u32 + 1;
                for &e in &routed[(t * layers + l) * per..][..per] {
                    assert!((e as usize) < experts, "expert {e} of a layer of {experts}");
                    let i = l * experts + e as usize;
                    // Safety: layer l's experts are this task's alone, and i is one of them.
                    unsafe {
                        let (s, n) = ((score as *mut f32).add(i), (seen as *mut u32).add(i));
                        *s = *s * (-((at - *n) as f32) / HALF).exp2() + 1.0;
                        *n = at;
                    }
                }
            }
        });
        self.now += tokens as u32;
    }

    /// Whether every number is `other`'s, bit for bit.
    pub fn same(&self, other: &Recent) -> bool {
        self.now == other.now && self.seen == other.seen && self.score.len() == other.score.len() && self.score.iter().zip(&other.score).all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

/// A RAM slot that holds no expert (store.rs's NONE).
const EMPTY: u32 = u32::MAX;

/// Which expert RAM lets go when a read needs room, by worth (`Store::keep_by_worth`;
/// results/qwen-keep.md, lab/qkeep.py's `Faded` with power 0.5 and half 400). Every expert has
/// a count of its uses, in which a use counts 1 and fades to half in `half` tokens, and the
/// token of its last use; its worth is (1 + count)^2 / (1 + tokens since that use), and of
/// RAM's experts the least worthy leaves. On recorded routing that reads 14% fewer experts
/// from the SSD than letting go of the one unused the longest.
///
/// The numbers are kept for every expert, in RAM or not, so that one read again goes on with
/// the count it had. A token counts an expert once, however many of the store's calls name it.
/// The worth of the slots is computed once a token, at its first read, and again only for a
/// slot whose expert is used or read in it: a read compares numbers, it computes none.
#[derive(Clone)]
pub struct Worth {
    count: Vec<f64>,     // per expert: its uses, faded to the current token
    last: Vec<u32>,      // per expert: the token of its last use, or of the read ahead that holds it as if just used
    fresh: Vec<bool>,    // per expert: whether `last` was a use, which its token has then counted
    key: Vec<f64>,       // per slot: the worth of its expert, as of `scored` or of the slot's last change
    scored: Option<u32>, // the token `key` was computed in for every slot
    now: u32,            // tokens over
    fade: f64,           // a use's weight a token later
}

impl Worth {
    pub fn new(pool: usize, slots: usize, half: u32) -> Worth {
        Worth { count: vec![0.0; pool], last: vec![0; pool], fresh: vec![false; pool], key: vec![0.0; slots], scored: None, now: 0, fade: 0.5f64.powf(1.0 / half as f64) }
    }

    /// A token is over.
    pub fn token(&mut self) {
        let fade = self.fade;
        self.count.iter_mut().for_each(|c| *c *= fade);
        self.now += 1;
    }

    /// `id`, held in `slot`, is used.
    pub fn used(&mut self, id: u32, slot: usize) {
        self.counted(id);
        self.key[slot] = self.of(id);
    }

    /// The numbers a run of tokens is counted with, a layer's experts a thread (`WorthRun`, `Store::touch_run`); `ran`
    /// then says how many tokens that was.
    pub(crate) fn run(&mut self) -> WorthRun {
        WorthRun { count: self.count.as_mut_ptr() as usize, last: self.last.as_mut_ptr() as usize, fresh: self.fresh.as_mut_ptr() as usize, key: self.key.as_mut_ptr() as usize, pool: self.count.len(), slots: self.key.len(), now: self.now, fade: self.fade }
    }

    /// `tokens` tokens are over, counted through `run`.
    pub(crate) fn ran(&mut self, tokens: u32) {
        self.now += tokens;
    }

    /// Whether every number is `other`'s, bit for bit.
    pub(crate) fn same(&self, other: &Worth) -> bool {
        let bits = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        bits(&self.count, &other.count) && self.last == other.last && self.fresh == other.fresh && bits(&self.key, &other.key) && self.scored == other.scored && self.now == other.now && self.fade.to_bits() == other.fade.to_bits()
    }

    /// `id` is used, held in no slot: its count goes on, for when it is read again.
    pub fn counted(&mut self, id: u32) {
        let i = id as usize;
        if !(self.fresh[i] && self.last[i] == self.now) {
            (self.count[i], self.last[i], self.fresh[i]) = (self.count[i] + 1.0, self.now, true);
        }
    }

    /// `id` is read ahead into `slot`, not asked for yet: held as if just used, with the count it had.
    pub fn entered(&mut self, id: u32, slot: usize) {
        let i = id as usize;
        if self.last[i] != self.now {
            (self.last[i], self.fresh[i]) = (self.now, false);
        }
        self.key[slot] = self.of(id);
    }

    /// `id`, held in `slot`, counts `uses` more uses than it has, as of now.
    pub fn credit(&mut self, id: u32, slot: usize, uses: f64) {
        self.count[id as usize] += uses;
        self.key[slot] = self.of(id);
    }

    /// The uses of `id`, faded to now.
    pub fn count(&self, id: u32) -> f64 {
        self.count[id as usize]
    }

    /// The worth of `id` now.
    pub fn of(&self, id: u32) -> f64 {
        let i = id as usize;
        let more = 1.0 + self.count[i];
        more * more / (1 + self.now - self.last[i]) as f64
    }

    /// The slot that makes room, of the store's (`owner`: each slot's expert; `used`: when the
    /// store's clock, which ticks once a call, last saw it used; `call`: that clock now), never a
    /// pinned one. The experts of the current call stay while any other can go, and those that
    /// carry no use (`used` 0: empty, given or aged) go first, an empty slot before them all; of
    /// the rest the least worthy. Of equal worth, the one unused the longest by the store's
    /// clock, then the first slot: today's rule, which this one is while no expert has a use.
    /// None only if every slot is pinned.
    pub fn least(&mut self, owner: &[u32], used: &[u64], pinned: &[bool], call: u64) -> Option<usize> {
        if self.scored != Some(self.now) {
            for s in (0..owner.len()).filter(|&s| owner[s] != EMPTY) {
                self.key[s] = self.of(owner[s]);
            }
            self.scored = Some(self.now);
        }
        // Worths are positive, so their bits order as they do; an empty slot's is 0. One plain
        // pass: through closures and indices it cost 49 us a read on 8,642 slots, today's 5.
        let (mut at, mut best) = (None, (u8::MAX, u64::MAX, u64::MAX));
        for (s, (((&id, &u), &p), &w)) in owner.iter().zip(used).zip(pinned).zip(&self.key).enumerate() {
            let k = (2 * (u == call) as u8 + (u != 0) as u8, if id == EMPTY { 0 } else { w.to_bits() }, u);
            if !p && k < best {
                (at, best) = (Some(s), k);
            }
        }
        at
    }
}

/// Which experts should trade places between RAM and VRAM: in each layer, the one of `up`
/// (in RAM) used most lately against the one of `down` (in VRAM) used least lately, if it
/// leads by more than LEAD uses; at most `most` trades, the largest leads first. Returns
/// (up, down) pairs. Both lists hold expert numbers (layer * experts + expert); of equals,
/// the lower number goes first.
pub fn trades(recent: &Recent, up: &[u32], down: &[u32], experts: usize, most: usize) -> Vec<(u32, u32)> {
    let layers = up.iter().chain(down).map(|&id| id as usize / experts + 1).max().unwrap_or(0);
    let (mut best, mut worst) = (vec![None::<(f32, u32)>; layers], vec![None::<(f32, u32)>; layers]);
    for &id in up {
        let (s, b) = (recent.of(id), &mut best[id as usize / experts]);
        if b.map_or(true, |(t, other)| s > t || (s == t && id < other)) {
            *b = Some((s, id));
        }
    }
    for &id in down {
        // Only a layer with one to come needs its least used: the others' are not weighed.
        if best[id as usize / experts].is_none() {
            continue;
        }
        let (s, w) = (recent.of(id), &mut worst[id as usize / experts]);
        if w.map_or(true, |(t, other)| s < t || (s == t && id < other)) {
            *w = Some((s, id));
        }
    }
    let mut all: Vec<(f32, u32, u32)> = best
        .iter()
        .zip(&worst)
        .filter_map(|pair| match pair {
            (Some((a, up)), Some((b, down))) if a - b > LEAD => Some((a - b, *up, *down)),
            _ => None,
        })
        .collect();
    all.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
    all.iter().take(most).map(|&(_, up, down)| (up, down)).collect()
}

/// The trades a batch makes in one layer (qwen4/batch.rs), from how many of its positions picked
/// each expert of the layer (`uses`) and which of them VRAM holds: the most used that VRAM
/// lacks for the least used it holds, the second for the second, and so on while the first
/// leads by more than `lead`. Returns (up, down) pairs of expert numbers within the layer; of
/// equals, the lower number goes first.
pub fn bulk(uses: &[usize], vram: &[bool], lead: f32) -> Vec<(usize, usize)> {
    let (mut up, mut down): (Vec<usize>, Vec<usize>) = (0..uses.len()).partition(|&e| !vram[e]);
    up.sort_by_key(|&e| (std::cmp::Reverse(uses[e]), e));
    down.sort_by_key(|&e| (uses[e], e));
    up.into_iter().zip(down).take_while(|&(u, d)| uses[u] as f32 - uses[d] as f32 > lead).collect()
}

/// A `Worth`'s numbers for the threads that count a run of tokens, each the experts of layers of its own
/// (`Worth::run`): where the counts, the last uses, their kinds and the slots' keys are, the token the run begins in,
/// and the fade. A thread writes only its own experts' numbers and their slots' keys.
pub(crate) struct WorthRun {
    count: usize,
    last: usize,
    fresh: usize,
    key: usize,
    pool: usize,
    slots: usize,
    now: u32,
    fade: f64,
}

impl WorthRun {
    /// Expert `id` is used in the run's token `t`, held in `slot` or in none: `Worth::used`, `Worth::counted`.
    ///
    /// # Safety
    /// No other thread reads or writes this expert's numbers or its slot's key meanwhile.
    pub(crate) unsafe fn used(&self, t: u32, id: u32, slot: Option<usize>) {
        let (i, now) = (id as usize, self.now + t);
        assert!(i < self.pool, "expert {id} of {}", self.pool);
        let (count, last, fresh) = ((self.count as *mut f64).add(i), (self.last as *mut u32).add(i), (self.fresh as *mut bool).add(i));
        if !(*fresh && *last == now) {
            (*count, *last, *fresh) = (*count + 1.0, now, true);
        }
        if let Some(slot) = slot {
            assert!(slot < self.slots, "slot {slot} of {}", self.slots);
            let more = 1.0 + *count;
            *(self.key as *mut f64).add(slot) = more * more / (1 + now - *last) as f64;
        }
    }

    /// The run's token is over for the experts `from..to`: `Worth::token`'s fade of their counts.
    ///
    /// # Safety
    /// No other thread reads or writes these experts' counts meanwhile.
    pub(crate) unsafe fn faded(&self, from: usize, to: usize) {
        assert!(from <= to && to <= self.pool, "experts {from}..{to} of {}", self.pool);
        let fade = self.fade;
        std::slice::from_raw_parts_mut((self.count as *mut f64).add(from), to - from).iter_mut().for_each(|c| *c *= fade);
    }
}

/// Recorded routing (`engine run --learn`, `python lab/qwen4.py warm`): for every token and layer, the experts used.
/// In the file: four u32 (layers, tokens, used, experts per layer), then the picks, one byte
/// each, or two (u16) when a layer has more than 256 experts (qwen4exp has 512).
pub struct Trace {
    pub layers: usize,
    pub tokens: usize,
    pub used: usize,
    pub experts: usize, // per layer
    data: Vec<u16>,
}

impl Trace {
    pub fn read(path: &Path) -> io::Result<Trace> {
        let bytes = std::fs::read(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let not = |why: String| io::Error::new(io::ErrorKind::InvalidData, format!("{} is not a routing trace: {why}", path.display()));
        if bytes.len() < 16 {
            return Err(not(format!("{} bytes, where its four counts take 16", bytes.len())));
        }
        let word = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()) as usize;
        let experts = word(3);
        let data: Vec<u16> = match experts > 256 {
            true => bytes[16..].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect(),
            false => bytes[16..].iter().map(|&b| b as u16).collect(),
        };
        let t = Trace { layers: word(0), tokens: word(1), used: word(2), experts, data };
        if t.layers.checked_mul(t.tokens).and_then(|n| n.checked_mul(t.used)) != Some(t.data.len()) {
            return Err(not(format!("its counts ({} layers, {} tokens, {} experts each) and its {} picks do not agree", t.layers, t.tokens, t.used, t.data.len())));
        }
        if let Some(e) = t.data.iter().find(|&&e| e as usize >= experts) {
            return Err(not(format!("it picks expert {e} of layers of {experts}")));
        }
        Ok(t)
    }

    /// Writes routing in the format `read` takes: `picks` is per token, per layer, the `used`
    /// experts it picked (each 0 to `experts` - 1).
    pub fn write(path: &Path, layers: usize, used: usize, experts: usize, picks: &[u8]) -> io::Result<()> {
        Trace::write_wide(path, layers, used, experts, &picks.iter().map(|&e| e as u16).collect::<Vec<_>>())
    }

    /// `write` for picks of up to 65,536 experts a layer.
    pub fn write_wide(path: &Path, layers: usize, used: usize, experts: usize, picks: &[u16]) -> io::Result<()> {
        let tokens = picks.len() / (layers * used);
        let mut bytes: Vec<u8> = [layers, tokens, used, experts].iter().flat_map(|&w| (w as u32).to_le_bytes()).collect();
        for &e in &picks[..tokens * layers * used] {
            match experts > 256 {
                true => bytes.extend(e.to_le_bytes()),
                false => bytes.push(e as u8),
            }
        }
        std::fs::write(path, bytes)
    }

    /// The experts (layer * experts + expert) token `t` uses in `layer`.
    pub fn ids(&self, t: usize, layer: usize) -> impl Iterator<Item = u32> + '_ {
        let at = (t * self.layers + layer) * self.used;
        self.data[at..at + self.used].iter().map(move |&e| (layer * self.experts + e as usize) as u32)
    }
}

/// VRAM's fixed hot set and RAM's first contents after a warm-up: (in_vram, recent).
/// VRAM gets the `vram` experts the trace used most. `recent` lists the others it used,
/// least recently used first: the last of them are what an LRU cache would hold.
pub fn plan(warm: &Trace, vram: usize) -> (Vec<bool>, Vec<u32>) {
    let pool = warm.layers * warm.experts;
    let (mut count, mut last, mut clock) = (vec![0u32; pool], vec![0u32; pool], 0);
    for t in 0..warm.tokens {
        for layer in 0..warm.layers {
            for id in warm.ids(t, layer) {
                clock += 1;
                count[id as usize] += 1;
                last[id as usize] = clock;
            }
        }
    }
    let mut by_count: Vec<u32> = (0..pool as u32).collect();
    by_count.sort_by_key(|&id| std::cmp::Reverse(count[id as usize]));
    let mut in_vram = vec![false; pool];
    for &id in &by_count[..vram.min(pool)] {
        in_vram[id as usize] = true;
    }
    let mut recent: Vec<u32> = (0..pool as u32).filter(|&id| !in_vram[id as usize] && last[id as usize] > 0).collect();
    recent.sort_by_key(|&id| last[id as usize]);
    (in_vram, recent)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed sequence of pseudo-random words (xorshift).
    fn words(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// `tokens` tokens' routing: `per` different experts of each of `layers` layers of `experts`.
    fn routing(tokens: usize, layers: usize, per: usize, experts: usize, seed: u64) -> Vec<u32> {
        let mut next = words(seed);
        let mut routed = vec![];
        for _ in 0..tokens * layers {
            let mut picked: Vec<u32> = vec![];
            while picked.len() < per {
                let e = (next() % experts as u64) as u32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            routed.extend(picked);
        }
        routed
    }

    /// `Recent::tokens` leaves every number `token` for each token leaves, after tokens counted before it too.
    #[test]
    fn a_run_of_tokens_counts_as_each_in_turn() {
        let (tokens, layers, per, experts) = (700, 5, 3, 16);
        let routed = routing(tokens, layers, per, experts, 7);
        let ids = |t: usize| (0..layers * per).map(|i| (i / per * experts) as u32 + routed[t * layers * per + i]).collect::<Vec<u32>>();
        let (mut one, mut run) = (Recent::new(layers * experts), Recent::new(layers * experts));
        for t in 0..100 {
            one.token(ids(t).into_iter());
            run.token(ids(t).into_iter());
        }
        for t in 100..tokens {
            one.token(ids(t).into_iter());
        }
        run.tokens(tokens - 100, layers, per, experts, &routed[100 * layers * per..]);
        assert!(one.same(&run), "the scores after a run of tokens");
        assert!((0..(layers * experts) as u32).all(|id| one.of(id).to_bits() == run.of(id).to_bits()));
    }

    /// `WorthRun`'s counting of a run, a layer at a time, leaves every number `used`, `counted` and `token` leave a token
    /// at a time: experts held in slots, experts outside them that count, and experts that do not.
    #[test]
    fn worth_counts_a_run_by_layer_as_by_token() {
        let (tokens, layers, per, experts) = (900, 4, 3, 16);
        let pool = layers * experts;
        let routed = routing(tokens, layers, per, experts, 11);
        // Two experts in three are held, each in a slot of its own; of the others, the odd ones count where they are.
        let slot_of: Vec<Option<usize>> = (0..pool).map(|id| (id % 3 != 0).then_some(id - id / 3 - 1)).collect();
        let slots = slot_of.iter().flatten().count();
        let counts = |id: usize| id % 2 == 1;
        let (mut one, mut run) = (Worth::new(pool, slots, 40), Worth::new(pool, slots, 40));
        let by_token = |w: &mut Worth, from: usize, to: usize| {
            for t in from..to {
                for i in 0..layers * per {
                    let id = (i / per * experts) + routed[t * layers * per + i] as usize;
                    match slot_of[id] {
                        Some(slot) => w.used(id as u32, slot),
                        None if counts(id) => w.counted(id as u32),
                        None => {}
                    }
                }
                w.token();
            }
        };
        by_token(&mut one, 0, tokens);
        by_token(&mut run, 0, 150);
        let parts = run.run();
        crate::cpu::run(layers, &|l: usize| {
            for t in 150..tokens {
                for &e in &routed[(t * layers + l) * per..][..per] {
                    let id = l * experts + e as usize;
                    // Safety: layer l's experts and their slots are this task's alone.
                    unsafe {
                        match slot_of[id] {
                            Some(slot) => parts.used((t - 150) as u32, id as u32, Some(slot)),
                            None if counts(id) => parts.used((t - 150) as u32, id as u32, None),
                            None => {}
                        }
                    }
                }
                unsafe { parts.faded(l * experts, (l + 1) * experts) };
            }
        });
        run.ran((tokens - 150) as u32);
        assert!(one.same(&run), "the counts, last uses and keys after a run of tokens");
    }

    /// A file too short for its counts, counts its picks do not agree with, and a pick past its layer's experts are
    /// refused with the file named, where the first panicked on a slice and the last indexed past a layer later.
    #[test]
    fn a_broken_trace_is_refused() {
        let path = std::env::temp_dir().join(format!("keyhole-trace-broken-{}.bin", std::process::id()));
        let counts = |w: [u32; 4]| w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        for (bytes, why) in [
            (vec![1, 0, 0], "3 bytes, where its four counts take 16"),
            ([counts([1, 2, 2, 8]), vec![0, 1, 2]].concat(), "its counts (1 layers, 2 tokens, 2 experts each) and its 3 picks do not agree"),
            ([counts([1, 1, 2, 8]), vec![0, 8]].concat(), "it picks expert 8 of layers of 8"),
            (counts([u32::MAX, u32::MAX, u32::MAX, 8]), "do not agree"),
        ] {
            std::fs::write(&path, bytes).unwrap();
            let said = Trace::read(&path).err().unwrap().to_string();
            assert!(said.contains("is not a routing trace") && said.contains(why), "{said}");
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn hot_set_is_the_most_used_and_recent_is_in_order() {
        // One layer of 5 experts, 2 used per token: tokens use (0,1) (0,2) (0,3) (2,1).
        let warm = Trace { layers: 1, tokens: 4, used: 2, experts: 5, data: vec![0, 1, 0, 2, 0, 3, 2, 1] };
        let (in_vram, recent) = plan(&warm, 1);
        assert_eq!(in_vram, [true, false, false, false, false]); // expert 0: three uses
        assert_eq!(recent, [3, 2, 1]); // never-used expert 4 is not listed; 1 was used last
        // Written and read back, the same routing.
        // In the system's temporary folder: the build's own folder may be elsewhere (CARGO_TARGET_DIR).
        let file = std::env::temp_dir().join(format!("keyhole-trace-test-{}.bin", std::process::id()));
        let path = file.as_path();
        Trace::write_wide(path, 1, 2, 5, &warm.data).unwrap();
        let back = Trace::read(path).unwrap();
        assert_eq!((back.layers, back.tokens, back.used, back.experts, back.data), (1, 4, 2, 5, warm.data));
        // More than 256 experts a layer: two bytes a pick.
        Trace::write_wide(path, 2, 1, 512, &[300, 511]).unwrap();
        let back = Trace::read(path).unwrap();
        assert_eq!(back.ids(0, 1).collect::<Vec<_>>(), [1023]);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn trades_the_most_used_in_ram_for_the_least_used_in_vram() {
        // Two layers of 4 experts. Expert 1 used 4 times, 2 once, 5 three times, 6 twice, all in this token.
        let mut recent = Recent::new(8);
        recent.token([1, 1, 1, 1, 2, 5, 5, 5, 6, 6].into_iter());
        assert_eq!(recent.of(1), 4.0);
        // Layer 0: 1 (4 uses, in RAM) against 0 or 3 (none, in VRAM): 0, the lower number.
        // Layer 1: 5 (3 uses) against 6 (2 uses): a lead of 1, not enough.
        assert_eq!(trades(&recent, &[1, 2, 5], &[0, 3, 6], 4, 4), [(1, 0)]);
        assert_eq!(trades(&recent, &[1, 2, 5], &[0, 3, 6], 4, 0), []);
        // HALF tokens later every score is half: 1 leads 0 by 2, not by more.
        (0..HALF as usize).for_each(|_| recent.token([].into_iter()));
        assert_eq!(recent.of(1), 2.0);
        assert_eq!(trades(&recent, &[1], &[0], 4, 4), []);
        // The largest lead first: layer 1's (7: 4 uses against 4: none) before layer 0's (2: 3.5 against 0: none).
        recent.token([2, 2, 2, 7, 7, 7, 7].into_iter());
        assert_eq!(trades(&recent, &[2, 7], &[0, 4], 4, 4), [(7, 4), (2, 0)]);
    }

    /// A trade is within one layer, whatever was used: the one that comes takes the slot of the
    /// one that leaves, and a slot is one of the buffer its layer's experts are in (qwen4.rs: two
    /// layers share a buffer with an attention layer's keys, so a slot taken across layers would
    /// be another buffer's, an expert's there or the keys').
    #[test]
    fn a_trade_stays_within_its_layer() {
        let (layers, experts) = (6, 8);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut walk = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let mut recent = Recent::new(layers * experts);
        for _ in 0..2_000 {
            let used: Vec<u32> = (0..3 * layers).map(|_| walk(layers * experts) as u32).collect();
            recent.token(used.iter().copied());
            // Each expert in VRAM, in RAM or in neither; a layer may have none of a kind.
            let place: Vec<usize> = (0..layers * experts).map(|id| if id / experts == 0 { 1 } else { walk(3) }).collect();
            let ids = |kind: usize| (0..(layers * experts) as u32).filter(|&id| place[id as usize] == kind).collect::<Vec<u32>>();
            let (up, down) = (ids(1), ids(0));
            let pairs = trades(&recent, &up, &down, experts, 1 + walk(layers));
            assert!(pairs.iter().all(|&(u, d)| u as usize / experts == d as usize / experts && up.contains(&u) && down.contains(&d)), "{pairs:?}");
            let mut of: Vec<usize> = pairs.iter().map(|&(u, _)| u as usize / experts).collect();
            (of.sort(), of.dedup());
            assert_eq!(of.len(), pairs.len(), "two trades in one layer: {pairs:?}");
        }
    }

    #[test]
    fn worth_weighs_fading_uses_against_the_time_unused() {
        let mut w = Worth::new(4, 2, 2); // uses fade to half in 2 tokens
        w.used(0, 0);
        w.used(0, 0); // a token counts an expert once
        assert_eq!(w.of(0), 4.0); // (1 + 1)^2 / (1 + 0)
        w.token();
        w.token();
        assert!((w.of(0) - 1.5 * 1.5 / 3.0).abs() < 1e-12); // the use counts half, two tokens ago
        // Read ahead: as if just used, with the count it had; a use in the same token still counts.
        w.entered(0, 0);
        assert!((w.of(0) - 1.5 * 1.5).abs() < 1e-12);
        w.used(0, 0);
        assert!((w.of(0) - 2.5 * 2.5).abs() < 1e-12);
        w.entered(1, 1);
        assert_eq!(w.of(1), 1.0); // never used: no count
        // Read ahead with two uses counted: as if used twice, lately; they fade as uses do.
        w.credit(1, 1, 2.0);
        assert_eq!((w.count(1), w.of(1)), (2.0, 9.0));
        w.token();
        assert!((w.count(1) - 2.0 * 0.5f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn the_least_worthy_makes_room() {
        // Slots 0 to 3 hold experts 0 to 3. Over three tokens: 0 used in each, 1 in the first,
        // 2 in the last, 3 never (the warm-up put it there).
        let mut w = Worth::new(8, 4, 400);
        let (mut owner, mut used, mut pinned) = ([0, 1, 2, 3], [4, 2, 4, 1], [false; 4]);
        w.used(0, 0);
        w.used(1, 1);
        w.token();
        w.used(0, 0);
        w.token();
        w.used(0, 0);
        w.used(2, 2);
        // Worths: 0 about 16, 1 about 4/3, 2 4, 3 1/3.
        assert_eq!(w.least(&owner, &used, &pinned, 5), Some(3));
        pinned[3] = true;
        assert_eq!(w.least(&owner, &used, &pinned, 5), Some(1));
        // A use in the token counts at once: 1 is worth 4 + about 1.0 now.
        w.used(1, 1);
        used[1] = 5;
        assert_eq!(w.least(&owner, &used, &pinned, 6), Some(2));
        // The experts of the current call stay while any other can go.
        assert_eq!(w.least(&owner, &used, &pinned, 4), Some(1));
        // Those that carry no use (aged) go first, and an empty slot before them.
        used[0] = 0;
        assert_eq!(w.least(&owner, &used, &pinned, 6), Some(0));
        (owner[2], used[2]) = (EMPTY, 0);
        assert_eq!(w.least(&owner, &used, &pinned, 6), Some(2));
        assert_eq!(w.least(&owner, &used, &[true; 4], 6), None);
    }

    #[test]
    fn without_uses_worth_is_the_rule_of_the_one_unused_the_longest() {
        // The warm-up's experts have no uses: of equal worth, the one unused the longest by the
        // store's clock leaves, then the first slot, as today.
        let mut w = Worth::new(16, 6, 400);
        let (owner, used, pinned) = ([3, 9, 4, 12, 0, 7], [5, 2, 7, 2, 9, 3], [false; 6]);
        w.token();
        let today = |used: &[u64]| (0..6).filter(|&s| !pinned[s]).min_by_key(|&s| used[s]);
        assert_eq!((w.least(&owner, &used, &pinned, 10), today(&used)), (Some(1), Some(1)));
        // One read ahead is held as if just used: worth 1 against 1/2.
        w.entered(9, 1);
        assert_eq!(w.least(&owner, &used, &pinned, 10), Some(3));
    }

    #[test]
    fn a_batch_trades_while_the_lead_holds() {
        // VRAM holds 0 (5 uses), 1 (none) and 4 (one). Out of it, 3 (9 uses), 2 (4) and 5 (3): 3
        // for 1, 2 for 4 (a lead of 3), and 5 for 0 would lead by -2.
        let (uses, vram) = ([5, 0, 4, 9, 1, 3], [true, true, false, false, true, false]);
        assert_eq!(bulk(&uses, &vram, LEAD), [(3, 1), (2, 4)]);
        assert_eq!(bulk(&uses, &[false; 6], LEAD), []); // nothing in VRAM
        assert_eq!(bulk(&uses, &[true; 6], LEAD), []); // nothing out of it
    }
}
