//! Which experts start where, decided from recorded routing; and which trade places later,
//! decided from the tokens since.

use std::io;
use std::path::Path;

/// Uses fade to half every HALF tokens (`Recent`), unless the moves' rule says otherwise (qwen4/moves.rs `Rule`).
pub const HALF: u32 = 32;

/// An expert in RAM takes the place of one in VRAM only if it has been used this many times
/// more, lately (`bulk`, and `trades` by the rule that says so): an expert used about as much as
/// the one it would replace is not worth a move.
pub const LEAD: f32 = 2.0;

/// How much each expert has been used lately: each use counts 1 when it happens and half as
/// much every `half` tokens after. Follows from the tokens alone.
///
/// Kept so that the experts are ordered without fading each: a use in token t weighs 2^((t - since) /
/// half), so that a score only grows, the scores as they are kept order as the faded ones do, and what
/// one is worth now is a single division (`of`). Every 64 halves the scores are divided by the power
/// of two that is, and the count goes on from there: a use never weighs more than 2^64, far inside an f32.
#[derive(Clone)]
pub struct Recent {
    score: Vec<f32>,
    since: u32,
    now: u32,
    half: u32,
    weights: std::sync::Arc<Vec<f32>>, // what a use weighs, by the tokens since `since`: up to `span` of them
}

impl Recent {
    pub fn new(pool: usize, half: u32) -> Recent {
        let weights = (0..=64 * half).map(|t| ((t % half) as f32 / half as f32).exp2() * ((t / half) as f32).exp2()).collect();
        Recent { score: vec![0.0; pool], since: 0, now: 0, half, weights: std::sync::Arc::new(weights) }
    }

    /// `new` with the same half, for as many experts.
    pub fn anew(&self) -> Recent {
        Recent { score: vec![0.0; self.score.len()], since: 0, now: 0, half: self.half, weights: self.weights.clone() }
    }

    fn span(&self) -> u32 {
        64 * self.half
    }

    /// What a use now weighs in the scores as they are kept.
    fn weight(&self) -> f32 {
        self.weights[(self.now - self.since) as usize]
    }

    /// The next token, and the experts it used (one entry per use).
    pub fn token(&mut self, used: impl Iterator<Item = u32>) {
        self.now += 1;
        if self.now - self.since > self.span() {
            let whole = self.weights[self.span() as usize];
            self.score.iter_mut().for_each(|s| *s /= whole);
            self.since += self.span();
        }
        self.also(used);
    }

    /// Uses that count as the last token's do, one entry per use.
    pub fn also(&mut self, used: impl Iterator<Item = u32>) {
        let weight = self.weight();
        used.for_each(|id| self.score[id as usize] += weight);
    }

    pub fn of(&self, id: u32) -> f32 {
        self.score[id as usize] / self.weight()
    }

    /// `tokens` tokens at once, each with `per` experts of each of `layers` layers of `experts`, token t's k-th of layer
    /// l being `routed[(t * layers + l) * per + k]`: what `token` for each in turn leaves. An expert's score follows
    /// from its own uses alone, so each layer's experts are counted by a task of the pool's, their uses in the
    /// tokens' order: the same numbers.
    pub fn tokens(&mut self, tokens: usize, layers: usize, per: usize, experts: usize, routed: &[u32]) {
        assert!(routed.len() >= tokens * layers * per && self.score.len() >= layers * experts, "a run's routing and the experts it names");
        let (score, first, now, span, weights) = (self.score.as_mut_ptr() as usize, self.since, self.now, self.span(), &self.weights);
        crate::cpu::run(layers, &|l: usize| {
            // Safety: layer l's experts are this task's alone.
            let score = unsafe { std::slice::from_raw_parts_mut((score as *mut f32).add(l * experts), experts) };
            let mut since = first;
            for t in 0..tokens {
                let at = now + t as u32 + 1;
                if at - since > span {
                    score.iter_mut().for_each(|s| *s /= weights[span as usize]);
                    since += span;
                }
                let weight = weights[(at - since) as usize];
                for &e in &routed[(t * layers + l) * per..][..per] {
                    assert!((e as usize) < experts, "expert {e} of a layer of {experts}");
                    score[e as usize] += weight;
                }
            }
        });
        self.now += tokens as u32;
        while self.now - self.since > span {
            self.since += span;
        }
    }

    /// Whether every number is `other`'s, bit for bit.
    pub fn same(&self, other: &Recent) -> bool {
        self.now == other.now && self.since == other.since && self.score.len() == other.score.len() && self.score.iter().zip(&other.score).all(|(a, b)| a.to_bits() == b.to_bits())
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

/// The layers that trade with each other (`trades`): those whose experts VRAM holds in one buffer,
/// where a slot serves any of them, or each layer by itself.
pub struct Homes {
    of: Vec<usize>,          // [layer]: its group
    layers: Vec<Vec<usize>>, // [group]: its layers
}

impl Homes {
    /// By the buffer each layer's experts are in.
    pub fn by(home: &[usize]) -> Homes {
        let mut layers = vec![vec![]; home.iter().max().map_or(0, |&g| g + 1)];
        home.iter().enumerate().for_each(|(l, &g)| layers[g].push(l));
        Homes { of: home.to_vec(), layers }
    }

    /// Each of `layers` layers by itself.
    pub fn apart(layers: usize) -> Homes {
        Homes::by(&(0..layers).collect::<Vec<usize>>())
    }
}

/// Each layer's expert in VRAM used least lately, as a call of the moves has found them (`trades`): one
/// holds until it is used or leaves, as the others' scores only grow meanwhile (`Recent`) and none that
/// came during the call is asked for. For one call: between two, VRAM's experts change otherwise.
pub struct Least {
    since: u32,
    of: Vec<Option<(u32, u32)>>, // [layer]: the bits of its score, its number
}

impl Least {
    pub fn new(layers: usize) -> Least {
        Least { since: 0, of: vec![None; layers] }
    }

    /// Layer `l`'s, of the experts with a slot (`slot`: by expert, EMPTY without one) that are not among `but`,
    /// which holds every one that came during the call; of equals the lower number.
    fn layer(&mut self, recent: &Recent, slot: &[u32], experts: usize, l: usize, but: &[u32]) -> Option<(f32, u32)> {
        if self.since != recent.since {
            (self.since, self.of) = (recent.since, vec![None; self.of.len()]);
        }
        let (score, slot) = (&recent.score[l * experts..][..experts], &slot[l * experts..][..experts]);
        let first = (l * experts) as u32;
        if let Some((s, id)) = self.of[l] {
            let i = (id - first) as usize;
            if slot[i] != EMPTY && score[i].to_bits() == s && !but.contains(&id) {
                return Some((score[i], id));
            }
        }
        // A score is no less than 0, so its bits order as it does; without a slot, all ones, past every score.
        let key = |i: usize| score[i].to_bits() | 0u32.wrapping_sub((slot[i] == EMPTY) as u32);
        let inside = |id: &u32| *id >= first && *id < first + experts as u32;
        if but.iter().any(inside) {
            let i = (0..experts).filter(|&i| slot[i] != EMPTY && !but.contains(&(first + i as u32))).min_by_key(|&i| (key(i), i))?;
            return Some((score[i], first + i as u32));
        }
        let least = (0..experts).map(key).fold(u32::MAX, u32::min); // over whole vectors
        if least == u32::MAX {
            return None;
        }
        let i = (0..experts).position(|i| key(i) == least).expect("the least is one of them");
        self.of[l] = Some((least, first + i as u32));
        Some((score[i], first + i as u32))
    }
}

/// Which experts should trade places between RAM and VRAM. Of each layer up to `per` may come, the ones
/// of `up` (in RAM) used most lately; of a group's (`Homes`) that come, the one used most takes the
/// place of the group's expert in VRAM (`slot`: by expert, EMPTY without one) used least lately, the
/// second that of the second least, and so on, each if it leads by more than `lead` uses; at most `most`
/// trades, the largest leads first. The uses compare between layers: every layer uses as many experts a
/// token as the next, so a use is worth the same in each. None of `came` leaves, which holds every
/// expert that entered `slot` since `least` was made. Returns (up, down) pairs, no expert in two. By
/// expert numbers (layer * experts + expert); of equals, the lower number goes first.
#[allow(clippy::too_many_arguments)]
pub fn trades(recent: &Recent, up: &[u32], slot: &[u32], came: &[u32], experts: usize, homes: &Homes, least: &mut Least, lead: f32, per: usize, most: usize) -> Vec<(u32, u32)> {
    let lead = lead * recent.weight(); // in the scores as they are kept
    let mut come: Vec<(usize, f32, u32)> = up.iter().map(|&id| (homes.of[id as usize / experts], recent.score[id as usize], id)).collect();
    come.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(y.1.total_cmp(&x.1)).then(x.2.cmp(&y.2)));
    let mut all: Vec<(f32, u32, u32)> = vec![];
    for group in come.chunk_by(|x, y| x.0 == y.0) {
        let mut taken = came.to_vec();
        for (k, &(g, a, id)) in group.iter().enumerate() {
            let layer = id as usize / experts;
            if group[..k].iter().filter(|c| c.2 as usize / experts == layer).count() == per {
                continue;
            }
            let leaves = homes.layers[g].iter().filter_map(|&l| least.layer(recent, slot, experts, l, &taken)).min_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
            let Some((b, down)) = leaves.filter(|&(b, _)| a - b > lead) else { break }; // those after it are used less, and what is left to leave more
            all.push((a - b, id, down));
            taken.push(down);
        }
    }
    all.sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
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
        let (mut one, mut run) = (Recent::new(layers * experts, 8), Recent::new(layers * experts, 8));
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

    /// `trades` of a call of its own, VRAM's experts given by their numbers.
    fn once(recent: &Recent, up: &[u32], down: &[u32], experts: usize, homes: &Homes, per: usize, most: usize) -> Vec<(u32, u32)> {
        let mut slot = vec![EMPTY; homes.of.len() * experts];
        down.iter().enumerate().for_each(|(s, &id)| slot[id as usize] = s as u32);
        trades(recent, up, &slot, &[], experts, homes, &mut Least::new(homes.of.len()), LEAD, per, most)
    }

    /// Uses fade to half in HALF tokens, whatever the token they were counted in, past the token the count goes on from too.
    #[test]
    fn uses_fade_to_half() {
        let mut recent = Recent::new(2, HALF);
        let (span, half) = (recent.span(), HALF as usize);
        for start in [1, span - 5, span + 7, 3 * span - 1] {
            while recent.now + 1 < start {
                recent.token([].into_iter());
            }
            let before = [recent.of(0), recent.of(1)];
            recent.token([0].into_iter());
            assert!((recent.of(0) - (before[0] * (-1.0 / HALF as f32).exp2() + 1.0)).abs() < 1e-5, "{} after {before:?}", recent.of(0));
            let now = recent.of(0);
            recent.also([1, 1].into_iter());
            (0..half).for_each(|_| recent.token([].into_iter()));
            assert!((recent.of(0) - now / 2.0).abs() < 1e-5 && recent.of(1) >= 1.0 - 1e-5, "{} {}", recent.of(0), recent.of(1));
        }
    }

    #[test]
    fn trades_the_most_used_in_ram_for_the_least_used_in_vram() {
        // Two layers of 4 experts. Expert 1 used 4 times, 2 once, 5 three times, 6 twice, all in this token.
        let mut recent = Recent::new(8, HALF);
        recent.token([1, 1, 1, 1, 2, 5, 5, 5, 6, 6].into_iter());
        assert!((recent.of(1) - 4.0).abs() < 1e-6);
        let apart = Homes::apart(2);
        // Layer 0: 1 (4 uses, in RAM) against 0 or 3 (none, in VRAM): 0, the lower number.
        // Layer 1: 5 (3 uses) against 6 (2 uses): a lead of 1, not enough.
        assert_eq!(once(&recent, &[1, 2, 5], &[0, 3, 6], 4, &apart, 1, 4), [(1, 0)]);
        assert_eq!(once(&recent, &[1, 2, 5], &[0, 3, 6], 4, &apart, 1, 0), []);
        // HALF tokens later every score is half: 1 leads 0 by 2, not by more.
        (0..HALF as usize).for_each(|_| recent.token([].into_iter()));
        assert!((recent.of(1) - 2.0).abs() < 1e-6);
        assert_eq!(once(&recent, &[1], &[0], 4, &apart, 1, 4), []);
        // The largest lead first: layer 1's (7: 4 uses against 4: none) before layer 0's (2: 3.5 against 0: none).
        recent.token([2, 2, 2, 7, 7, 7, 7].into_iter());
        assert_eq!(once(&recent, &[2, 7], &[0, 4], 4, &apart, 1, 4), [(7, 4), (2, 0)]);
    }

    /// Calls of the moves over random uses, carried out, against the rule written out plainly: the same pairs at
    /// every position, though `Least` finds a layer's least used once and keeps it while it holds. And the
    /// pairs keep to the rule: a trade is within its group (a slot is one of the buffer the group's layers'
    /// experts are in: taken across groups it would be another buffer's, an expert's there or the keys'), the ones
    /// that come were offered and the ones that leave were in VRAM and did not come in the same call, no expert is
    /// in two trades of a position, a layer has at most `per` that come, each leads by more than LEAD; and no slot
    /// is lost or given twice.
    #[test]
    fn a_calls_trades_are_the_rules_and_lose_no_slot() {
        let (layers, experts) = (6, 16);
        let pool = layers * experts;
        let mut next = words(0x9e37_79b9_7f4a_7c15);
        let mut walk = |n: usize| (next() % n as u64) as usize;
        let of = |id: u32| id as usize / experts;
        let (mut across, mut two, mut made, mut barred) = (0, 0, 0, 0);
        for (home, per) in [((0..layers).collect::<Vec<usize>>(), 1), ((0..layers).map(|l| l.min(layers - 1 - l)).collect(), 1), ((0..layers).map(|l| l.min(layers - 1 - l)).collect(), 2), (vec![0; layers], 3)] {
            let homes = Homes::by(&home);
            for late in [false, true] {
                let mut recent = Recent::new(pool, HALF);
                let mut slot = vec![EMPTY; pool];
                // Each group's slots, a third of its experts' number, given to its first experts.
                for g in 0..homes.layers.len() {
                    let ids = homes.layers[g].iter().flat_map(|&l| l * experts..(l + 1) * experts);
                    ids.step_by(3).enumerate().for_each(|(s, id)| slot[id] = s as u32);
                }
                let slots = |slot: &[u32], coming: &[(u32, u32)]| {
                    let mut all: Vec<(usize, u32)> = (0..pool).filter(|&id| slot[id] != EMPTY).map(|id| (home[id / experts], slot[id])).chain(coming.iter().map(|&(up, s)| (home[of(up)], s))).collect();
                    all.sort();
                    all
                };
                let held = slots(&slot, &[]);
                for _ in 0..2_000 {
                    let (mut least, mut came, mut coming) = (Least::new(layers), vec![], vec![]);
                    for _ in 0..1 + walk(4) {
                        // A few experts are used far more than the others, and which they are changes.
                        let turn = recent.now as usize / 40;
                        let used: Vec<u32> = (0..3 * layers).map(|i| (i % layers * experts + (walk(4) * walk(4) + turn) % experts) as u32).collect();
                        match walk(4) {
                            0 => recent.also(used.iter().copied()),
                            _ => recent.token(used.iter().copied()),
                        }
                        let mut up: Vec<u32> = used.iter().copied().filter(|&id| slot[id as usize] == EMPTY && !coming.iter().any(|&(up, _)| up == id)).collect();
                        (up.sort(), up.dedup());
                        let most = 1 + walk(layers);
                        let pairs = trades(&recent, &up, &slot, &came, experts, &homes, &mut least, LEAD, per, most);
                        // The rule, plainly.
                        let mut plain = vec![];
                        for g in 0..homes.layers.len() {
                            let by_use = |ids: &mut Vec<u32>, sign: f32| ids.sort_by(|&a, &b| (sign * recent.score[a as usize]).total_cmp(&(sign * recent.score[b as usize])).then(a.cmp(&b)));
                            let mut ups: Vec<u32> = vec![];
                            for &l in &homes.layers[g] {
                                let mut own: Vec<u32> = up.iter().copied().filter(|&id| of(id) == l).collect();
                                by_use(&mut own, -1.0);
                                ups.extend(own.iter().take(per));
                            }
                            by_use(&mut ups, -1.0);
                            let mut downs: Vec<u32> = (0..pool as u32).filter(|&id| home[of(id)] == g && slot[id as usize] != EMPTY && !came.contains(&id)).collect();
                            by_use(&mut downs, 1.0);
                            barred += downs.first().is_some_and(|&d| came.iter().any(|&c: &u32| home[of(c)] == g && recent.score[c as usize] < recent.score[d as usize])) as usize;
                            plain.extend(ups.into_iter().zip(downs).map(|(u, d)| (recent.score[u as usize] - recent.score[d as usize], u, d)).take_while(|p| p.0 > LEAD * recent.weight()));
                        }
                        plain.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
                        assert_eq!(pairs, plain.iter().take(most).map(|p| (p.1, p.2)).collect::<Vec<_>>());
                        assert!(pairs.iter().all(|&(u, d)| home[of(u)] == home[of(d)] && recent.of(u) - recent.of(d) > LEAD - 1e-4), "{pairs:?}");
                        assert!((0..layers).all(|l| pairs.iter().filter(|p| of(p.0) == l).count() <= per), "{pairs:?}");
                        across += pairs.iter().filter(|&&(u, d)| of(u) != of(d)).count();
                        two += (0..layers).filter(|&g| pairs.iter().filter(|p| home[of(p.0)] == g).count() > 1).count();
                        made += pairs.len();
                        for &(u, d) in &pairs {
                            let s = std::mem::replace(&mut slot[d as usize], EMPTY);
                            assert!(s != EMPTY && slot[u as usize] == EMPTY, "{pairs:?}");
                            match late {
                                true => coming.push((u, s)),
                                false => (slot[u as usize] = s, came.push(u)).0,
                            }
                        }
                        assert_eq!(slots(&slot, &coming), held);
                    }
                    coming.iter().for_each(|&(u, s)| slot[u as usize] = s);
                }
            }
        }
        assert!(made > 5_000 && across > 1_000 && two > 100 && barred > 100, "{made} trades, {across} across layers, {two} groups with two, {barred} times one that came was the least used: too few to say anything");
    }

    /// Two layers of 4 experts in one buffer: the most used that comes takes the least used of both, the other the
    /// next, each only with its lead; and each layer on its own as before.
    #[test]
    fn layers_of_one_buffer_trade_with_each_other() {
        let mut recent = Recent::new(8, HALF);
        recent.token([1, 1, 1, 1, 1, 0, 0, 0, 0, 5, 5, 5, 5, 6].into_iter()); // 1: five uses, 0 and 5: four, 6: one, 4 and 7: none
        let (apart, both) = (Homes::apart(2), Homes::by(&[0, 0]));
        assert_eq!(once(&recent, &[1, 5], &[0, 4, 6, 7], 4, &apart, 1, 4), [(5, 4)]); // 1 leads 0, its layer's only one, by 1
        assert_eq!(once(&recent, &[1, 5], &[0, 4, 6, 7], 4, &both, 1, 4), [(1, 4), (5, 7)]);
        assert_eq!(once(&recent, &[1, 5], &[0, 4, 6], 4, &both, 1, 4), [(1, 4), (5, 6)]);
        assert_eq!(once(&recent, &[1, 5], &[0, 4], 4, &both, 1, 4), [(1, 4)]); // 5 does not lead 0
        // Two of one layer where two may come.
        assert_eq!(once(&recent, &[0, 1], &[4, 7], 4, &both, 1, 4), [(1, 4)]);
        assert_eq!(once(&recent, &[0, 1], &[4, 7], 4, &both, 2, 4), [(1, 4), (0, 7)]);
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
