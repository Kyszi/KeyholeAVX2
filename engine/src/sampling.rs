//! The next token from the logits: the most likely one, or a draw with temperature, top-k and
//! top-p from a generator of our own, so that one seed gives one conversation.

/// The most likely token and its logit; of equal logits the last, as the fold this replaces
/// gave it (`max_by` over the enumerated logits by `total_cmp`, one float at a time).
pub fn most_likely(logits: &[f32]) -> (u32, f32) {
    // A logit's bits as an integer that sorts as `total_cmp` sorts floats, above its place in
    // the vocabulary: the largest of these is the last of the greatest. One reduction over
    // integers, which the compiler takes eight at a step where the processor has AVX-512, four
    // with AVX2. The largest is the same whichever way it is found.
    #[inline(always)]
    fn best(logits: &[f32]) -> i64 {
        logits.iter().enumerate().fold(i64::MIN, |most, (i, &l)| {
            let bits = l.to_bits() as i32;
            most.max((((bits ^ (((bits >> 31) as u32) >> 1) as i32) as i64) << 32) | i as i64)
        })
    }
    #[target_feature(enable = "avx512f")]
    unsafe fn wide(logits: &[f32]) -> i64 {
        best(logits)
    }
    #[target_feature(enable = "avx2")]
    unsafe fn wide2(logits: &[f32]) -> i64 {
        best(logits)
    }
    use crate::simd::{simd, Simd};
    // Safety: each is only called where the processor has what it is compiled for (simd).
    let most = match simd() {
        Simd::Avx512 => unsafe { wide(logits) },
        Simd::Avx2 => unsafe { wide2(logits) },
        Simd::Scalar => best(logits),
    };
    let at = (most & 0xffff_ffff) as usize;
    (at as u32, logits[at])
}

/// The most likely of `candidates` (token, logit), as `most_likely` finds it in a vocabulary where every other token lies
/// below them: of equal logits the last token.
pub fn most_likely_of(candidates: &[(u32, f32)]) -> u32 {
    candidates.iter().max_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))).expect("a candidate").0
}

/// A position's logits as a pick is given them: the vocabulary's, and where the GPU sent only the few a pick weighs
/// (qwen4/few.rs; the others read minus infinity), those as (token, logit), so that the pick need not go through the
/// vocabulary's 248,320 places to find them.
#[derive(Clone, Copy)]
pub struct Row<'a> {
    pub logits: &'a [f32],
    pub few: Option<&'a [(u32, f32)]>,
}

impl Row<'_> {
    /// Its most likely token.
    pub fn most_likely(&self) -> u32 {
        self.few.map_or_else(|| most_likely(self.logits).0, most_likely_of)
    }
}

/// The places of the logits that are at least `floor`, in order: what a filter by
/// `l as f64 >= floor` over the whole vocabulary gave, one float at a time. Here 64 at a
/// time are held against the least f32 that is at least `floor`, which is the same test, and
/// only the few runs of 64 that hold such a logit are gone through one by one.
fn at_least(logits: &[f32], floor: f64) -> Vec<u32> {
    let least = least(floor);
    let mut places = vec![];
    for (run, some) in logits.chunks(64).enumerate() {
        if some.iter().fold(false, |any, &l| any | (l >= least)) {
            places.extend(some.iter().enumerate().filter(|(_, &l)| l >= least).map(|(i, _)| (run * 64 + i) as u32));
        }
    }
    places
}

/// The least f32 that is at least `floor`.
fn least(floor: f64) -> f32 {
    let least = floor as f32; // the nearest; if it is below `floor`, the next one up is the least
    match (least as f64) < floor {
        true => f32::from_bits(if least == 0.0 { 1 } else if least > 0.0 { least.to_bits() + 1 } else { least.to_bits() - 1 }),
        false => least,
    }
}

/// The `k`-th largest of the logits that are at least `least`, if `k` of them are. A run of 64 that
/// holds none above the `k` largest so far is passed over at once, as in `at_least`.
fn kth(logits: &[f32], least: f32, k: usize) -> Option<f32> {
    let mut most: Vec<f32> = Vec::with_capacity(room(k, logits)); // the largest so far, largest first
    for some in logits.chunks(64) {
        let bar = if most.len() == k { most[k - 1] } else { least };
        if !some.iter().fold(false, |any, &l| any | (l > bar)) && most.len() == k {
            continue;
        }
        for &l in some.iter().filter(|&&l| l >= least) {
            if most.len() < k || l > most[k - 1] {
                most.insert(most.partition_point(|&m| m >= l), l);
                most.truncate(k);
            }
        }
    }
    (most.len() == k).then(|| most[k - 1])
}

/// The places the list of the `k` largest logits so far takes (`kth`, `drawn_in_one_pass`): one more than it
/// holds, and never more than the logits are. A top-k is any count a request gives, and one of 2^40 would
/// otherwise reserve 4 TB, and the process ends when that fails; the list never holds more than the logits.
fn room(k: usize, logits: &[f32]) -> usize {
    k.min(logits.len()) + 1
}

/// What a draw with top-k needs of the logits, in one pass over them where `most_likely`, `kth` and
/// `at_least` took three: the most likely token and its logit (`most_likely`'s, of equal ones the
/// last, by the same key), and the places of the logits it weighs, in order (`at_least` at 25
/// temperatures `t` below the best, raised to `margin` below the `k`-th largest at least that floor
/// where there are k). A logit below `bar` is below the last floor too, since the floor only rises
/// as the best and the k largest so far do; so a run of 64 with none at `bar` or above is passed over
/// at once. None where a logit is NaN, which `most_likely` orders and a comparison does not: the
/// three passes then.
fn drawn_in_one_pass(logits: &[f32], t: f64, k: usize, margin: f64) -> Option<(u32, f32, Vec<u32>)> {
    let mut most: Vec<f32> = Vec::with_capacity(room(k, logits)); // the largest so far, largest first
    let (mut places, mut bar, mut best, mut top) = (vec![], f32::NEG_INFINITY, i64::MIN, f32::NEG_INFINITY);
    for (run, some) in logits.chunks(64).enumerate() {
        if !some.iter().fold(false, |any, &l| any | (l >= bar) | l.is_nan()) {
            continue;
        }
        for (i, &l) in some.iter().enumerate() {
            if l.is_nan() {
                return None;
            }
            if l < bar {
                continue;
            }
            let at = run * 64 + i;
            // `most_likely`'s key: the logit's bits as an integer that sorts as `total_cmp`, above its place.
            let bits = l.to_bits() as i32;
            let key = (((bits ^ (((bits >> 31) as u32) >> 1) as i32) as i64) << 32) | at as i64;
            if key > best {
                (best, top) = (key, l);
            }
            if most.len() < k || l > most[k - 1] {
                most.insert(most.partition_point(|&m| m >= l), l);
                most.truncate(k);
            }
            let kth = if most.len() == k { most[k - 1] as f64 - margin } else { f64::NEG_INFINITY };
            bar = least((top as f64 - 25.0 * t).max(kth));
            places.push(at as u32);
        }
    }
    if best == i64::MIN {
        return None;
    }
    let floor0 = top as f64 - 25.0 * t;
    let floor = if most.len() == k { floor0.max(most[k - 1] as f64 - margin) } else { floor0 };
    let least = least(floor);
    places.retain(|&i| logits[i as usize] >= least);
    Some(((best & 0xffff_ffff) as u32, top, places))
}

/// Whether a draw with top-k finds what it needs in one pass (`drawn_in_one_pass`); KEYHOLE_PICK=0:
/// in three (`most_likely`, `kth`, `at_least`), as before. The same token either way.
fn one_pass() -> bool {
    static ONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONE.get_or_init(|| std::env::var_os("KEYHOLE_PICK").map_or(true, |v| v != "0"))
}

/// splitmix64's step: the state moves on by this before each number.
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// splitmix64's number of a state, in [0, 1).
fn number(state: u64) -> f64 {
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// A sampler's draws ahead of them (`Sampler::draws`): its settings, and the state its next
/// numbers come from. A drafter that knows the number a token will be drawn with can propose the
/// token its own distribution gives that number, in the sampler's way (`pick`): where its
/// distribution is the model's, that is the token drawn.
#[derive(Clone, Copy, Debug)]
pub struct Draws {
    temperature: f64,
    top_p: f64,
    top_k: usize,
    state: u64,
}

impl Draws {
    /// How many of the most likely tokens a draw is among (0: no limit).
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    /// The same after `n` draws.
    pub fn skip(mut self, n: usize) -> Draws {
        self.state = self.state.wrapping_add((n as u64).wrapping_mul(GAMMA));
        self
    }

    /// The token the `k`-th next draw (from 1) takes from a vocabulary's `logits`: the sampler's own
    /// draw, `k` - 1 draws on.
    pub fn pick_logits(&self, k: usize, logits: &[f32]) -> u32 {
        let state = self.state.wrapping_add((k as u64 - 1).wrapping_mul(GAMMA));
        Sampler { temperature: self.temperature, top_p: self.top_p, top_k: self.top_k, state }.pick(logits)
    }

    /// The token the `k`-th next draw (from 1) takes among `candidates` (token, logit), done as
    /// `Sampler::pick_and_best` does over a vocabulary, with the same number; and how far that
    /// number lies from the nearer edge of the token's share of the drawn mass, as a share of it.
    pub fn pick(&self, k: usize, candidates: &[(u32, f32)]) -> (u32, f64) {
        let u = self.number(k);
        let (kept, mass) = self.weighed(candidates);
        let at = u * mass;
        let (mut draw, mut below) = (at, 0.0);
        for &(id, w) in &kept {
            draw -= w;
            if draw < 0.0 {
                return (id, (at - below).min(below + w - at) / mass);
            }
            below += w;
        }
        (kept[kept.len() - 1].0, 0.0)
    }

    /// The number in [0, 1) the `k`-th next draw (from 1) is drawn with.
    pub fn number(&self, k: usize) -> f64 {
        number(self.state.wrapping_add((k as u64).wrapping_mul(GAMMA)))
    }

    /// The probability with which a draw among `candidates` (token, logit) takes each token it can
    /// take, as `pick` draws: the tokens in the order the draw goes through them.
    pub fn probabilities(&self, candidates: &[(u32, f32)]) -> Vec<(u32, f64)> {
        let (kept, mass) = self.weighed(candidates);
        kept.into_iter().map(|(id, w)| (id, w / mass)).collect()
    }

    /// The tokens of a vocabulary's `logits` that a draw weighs, with their logits: the places
    /// `Sampler::pick_and_best` weighs, so that `probabilities` of them is the draw's distribution.
    pub fn candidates(&self, logits: &[f32]) -> Vec<(u32, f32)> {
        let places = match (self.top_k > 0).then(|| drawn_in_one_pass(logits, self.temperature, self.top_k, 1e-4 * self.temperature)).flatten() {
            Some((_, _, places)) => places,
            None => {
                let (_, top) = most_likely(logits);
                let mut floor = top as f64 - 25.0 * self.temperature;
                if let Some(kth) = (self.top_k > 0).then(|| kth(logits, least(floor), self.top_k)).flatten() {
                    floor = floor.max(kth as f64 - 1e-4 * self.temperature);
                }
                at_least(logits, floor)
            }
        };
        places.into_iter().map(|i| (i, logits[i as usize])).collect()
    }

    /// Three numbers in [0, 1) of the `k`-th next draw's (from 1) own, apart from the one it is
    /// drawn with (`number`) and from each other's: for rejection sampling (`drawn`, `rejected`),
    /// the draft's draw, whether it is kept, and the token written in its place.
    pub fn own_numbers(&self, k: usize) -> [f64; 3] {
        let state = self.state.wrapping_add((k as u64).wrapping_mul(GAMMA));
        [1u64, 2, 3].map(|i| number(state ^ i.wrapping_mul(0xD1B5_4A32_D192_ED03)))
    }

    /// What `pick` and `probabilities` share: the tokens a draw among `candidates` can take, in the
    /// order it goes through them (the heaviest first, of equal weights the lower token), each with
    /// its weight, and their mass, after top-k and then top-p as `Sampler::draw` has them.
    fn weighed(&self, candidates: &[(u32, f32)]) -> (Vec<(u32, f64)>, f64) {
        let top = candidates.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
        let mut floor = top as f64 - 25.0 * self.temperature;
        if self.top_k > 0 && candidates.len() >= self.top_k {
            let mut logits: Vec<f32> = candidates.iter().map(|c| c.1).filter(|&l| l >= least(floor)).collect();
            logits.sort_by(|a, b| b.total_cmp(a));
            if let Some(&kth) = logits.get(self.top_k - 1) {
                floor = floor.max(kth as f64 - 1e-4 * self.temperature);
            }
        }
        let least = least(floor);
        let mut kept: Vec<(u32, f64)> = candidates.iter().filter(|c| c.1 >= least).map(|&(id, l)| (id, ((l - top) as f64 / self.temperature).exp())).collect();
        kept.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if self.top_k > 0 {
            kept.truncate(self.top_k);
        }
        let total: f64 = kept.iter().map(|k| k.1).sum();
        let (mut mass, mut n) = (0.0, 0);
        while n < kept.len() && (n == 0 || mass < self.top_p * total) {
            mass += kept[n].1;
            n += 1;
        }
        kept.truncate(n);
        (kept, mass)
    }
}

/// The token a number `v` in [0, 1) takes from a distribution `q` (token, probability), going
/// through it in its order, as a draw goes through its tokens.
pub fn drawn(q: &[(u32, f64)], v: f64) -> u32 {
    let mut draw = v * q.iter().map(|e| e.1).sum::<f64>();
    for &(id, w) in q {
        draw -= w;
        if draw < 0.0 {
            return id;
        }
    }
    q.iter().rev().find(|e| e.1 > 0.0).map_or(q[0].0, |e| e.0)
}

/// Rejection sampling's rule (Leviathan et al., Chen et al.; docs/prior-art.md) at a position whose
/// distribution is `p`, for a draft `x` drawn from `q` (each as (token, probability)): `x` is kept
/// where `a` is below p(x) / q(x); else the token written is drawn with `r` from what p has above q,
/// max(p - q, 0) made a distribution, going through p in its order. With `x` drawn from q and `a`
/// and `r` uniform in [0, 1), the token written is distributed as p, and `x` is kept with
/// probability Σ min(p, q). Where p has nothing above q (they are the same but for rounding), the
/// token is drawn with `r` from p.
pub fn rejected(p: &[(u32, f64)], q: &[(u32, f64)], x: u32, a: f64, r: f64) -> u32 {
    let of = |d: &[(u32, f64)], t: u32| d.iter().find(|e| e.0 == t).map_or(0.0, |e| e.1);
    let qx = of(q, x);
    if a * qx < of(p, x) {
        return x;
    }
    let above: Vec<(u32, f64)> = p.iter().map(|&(t, w)| (t, (w - of(q, t)).max(0.0))).collect();
    if above.iter().map(|e| e.1).sum::<f64>() > 0.0 {
        drawn(&above, r)
    } else {
        drawn(p, r)
    }
}

pub struct Sampler {
    temperature: f64,
    top_p: f64,
    top_k: usize, // 0: no limit
    state: u64,   // splitmix64
}

impl Sampler {
    /// With none of `temperature`, `top_p` and `top_k` it always takes the most likely token. With
    /// some of them the others are neutral (temperature 1, top-p 1, no top-k). Temperature 0 is the
    /// most likely token too.
    pub fn new(temperature: Option<f64>, top_p: Option<f64>, top_k: Option<usize>, seed: u64) -> Sampler {
        let greedy = (temperature.is_none() && top_p.is_none() && top_k.is_none()) || temperature == Some(0.0);
        Sampler { temperature: if greedy { 0.0 } else { temperature.unwrap_or(1.0) }, top_p: top_p.unwrap_or(1.0), top_k: top_k.unwrap_or(0), state: seed }
    }

    /// Whether it always takes the most likely token.
    pub fn greedy(&self) -> bool {
        self.temperature == 0.0
    }

    /// A number in [0, 1).
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(GAMMA);
        number(self.state)
    }

    /// What its next draws will be (`Draws`), where it draws. It takes one number a token
    /// (`pick_and_best`), so the k-th next token is drawn with the k-th next number.
    pub fn draws(&self) -> Option<Draws> {
        (!self.greedy()).then_some(Draws { temperature: self.temperature, top_p: self.top_p, top_k: self.top_k, state: self.state })
    }

    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        self.pick_and_best(logits).0
    }

    /// `pick_and_best` of a position's `row`: among the few where the GPU sent those alone, the same token by the same
    /// number (`Draws::pick`).
    pub fn pick_row(&mut self, row: Row) -> (u32, u32) {
        let Some(few) = row.few else { return self.pick_and_best(row.logits) };
        let best = most_likely_of(few);
        let Some(draws) = self.draws() else { return (best, best) };
        self.uniform(); // the number `Draws::pick` takes
        (draws.pick(1, few).0, best)
    }

    /// `pick`, and the most likely token, which it finds on the way: a caller that counts how often the
    /// draw was the most likely token need not go through the logits again (a vocabulary of 248,320).
    pub fn pick_and_best(&mut self, logits: &[f32]) -> (u32, u32) {
        if self.temperature != 0.0 && self.top_k > 0 && one_pass() {
            if let Some((best, top, places)) = drawn_in_one_pass(logits, self.temperature, self.top_k, 1e-4 * self.temperature) {
                return (self.draw(logits, top, places), best);
            }
        }
        let (best, top) = most_likely(logits);
        if self.temperature == 0.0 {
            return (best, best);
        }
        // shortcut: tokens more than 25 temperatures below the best (weight under 1e-10) are left
        // out. That is not enough on its own: Qwen3.8-Flash-Next has 2,400 to 245,000 of its
        // 248,320 tokens within 25 of the best (results/qwen-served.md).
        let mut floor = top as f64 - 25.0 * self.temperature;
        // With top-k only the k heaviest can be drawn, so only the tokens near the k-th largest
        // logit are weighed and sorted. A token more than 1e-4 temperatures below it weighs less
        // than each of the k at or above it however the weights round (a logit's difference from
        // the best rounds by 3e-6 temperatures at most, a weight by some 1e-16 of itself), so the
        // k heaviest, their order and their weights are those of the whole sort.
        if let Some(kth) = (self.top_k > 0).then(|| kth(logits, least(floor), self.top_k)).flatten() {
            floor = floor.max(kth as f64 - 1e-4 * self.temperature);
        }
        (self.draw(logits, top, at_least(logits, floor)), best)
    }

    /// The draw among the logits at `places` (`pick_and_best`), the best of them `top`.
    fn draw(&mut self, logits: &[f32], top: f32, places: Vec<u32>) -> u32 {
        let mut kept: Vec<(u32, f64)> = places.into_iter().map(|i| (i, ((logits[i as usize] - top) as f64 / self.temperature).exp())).collect();
        kept.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if self.top_k > 0 {
            kept.truncate(self.top_k); // top-k: the k most likely tokens, before top-p, as llama.cpp's chain has them
        }
        let total: f64 = kept.iter().map(|k| k.1).sum();
        // Top-p: the smallest set of the most likely tokens whose probability reaches `top_p`.
        let (mut mass, mut n) = (0.0, 0);
        while n < kept.len() && (n == 0 || mass < self.top_p * total) {
            mass += kept[n].1;
            n += 1;
        }
        let mut draw = self.uniform() * mass;
        for &(id, w) in &kept[..n] {
            draw -= w;
            if draw < 0.0 {
                return id;
            }
        }
        kept[n - 1].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `most_likely` against the fold it replaced, on logits with ties, zeros of both signs,
    /// infinities and a NaN, wherever the greatest is.
    /// A row whose few hold every token a draw weighs: the pick, the numbers it takes and the most likely token are the
    /// vocabulary's, ties among them included.
    #[test]
    fn a_row_picks_from_its_few_as_from_the_vocabulary() {
        let mut state = 11u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for round in 0..200 {
            let logits: Vec<f32> = (0..60 + next() % 3000).map(|_| (next() % 401) as f32 * 0.05 - 10.0).collect();
            let (t, p, k) = ([0.3, 1.0, 1.7][round % 3], [0.5, 0.95, 1.0][round % 2], [1, 20, 50][round % 3]);
            let (mut whole, mut few) = (Sampler::new(Some(t), Some(p), Some(k), 9), Sampler::new(Some(t), Some(p), Some(k), 9));
            let mut pairs = whole.draws().unwrap().candidates(&logits);
            pairs.reverse(); // the GPU gives them in no order
            for _ in 0..5 {
                assert_eq!(few.pick_row(Row { logits: &[], few: Some(&pairs) }), whole.pick_and_best(&logits), "round {round}, temperature {t}, top_p {p}, top_k {k}");
            }
            assert_eq!(Row { logits: &[], few: Some(&pairs) }.most_likely(), most_likely(&logits).0);
        }
    }

    #[test]
    fn most_likely_is_the_last_of_the_greatest() {
        let old = |logits: &[f32]| logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, &l)| (i as u32, l.to_bits())).unwrap();
        let mut state = 7u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for round in 0..200 {
            let mut logits: Vec<f32> = (0..1 + next() % 3000).map(|_| (next() % 41) as f32 * 0.25 - 5.0).collect(); // few values: many ties
            for special in [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN, 1e-45, f32::MAX].iter().take(round % 9) {
                let at = next() as usize % logits.len();
                logits[at] = *special;
            }
            let (at, logit) = most_likely(&logits);
            assert_eq!((at, logit.to_bits()), old(&logits), "round {round}");
        }
    }

    /// `at_least` against the filter it replaced: floors between two floats, on one, at zero
    /// from both sides, past the largest, infinite and NaN.
    #[test]
    fn at_least_is_the_filter() {
        let old = |logits: &[f32], floor: f64| -> Vec<u32> { logits.iter().enumerate().filter(|(_, &l)| l as f64 >= floor).map(|(i, _)| i as u32).collect() };
        let mut state = 11u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let mut logits: Vec<f32> = (0..5000).map(|_| (next() % 2001) as f32 * 0.01 - 10.0).collect();
        for (i, special) in [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-45, -1e-45, f32::MAX, f32::MIN].into_iter().enumerate() {
            logits[7 + 131 * i] = special;
        }
        let mut floors: Vec<f64> = vec![0.0, -0.0, 1e-46, -1e-46, 1e-320, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 4e38, -4e38, f32::MAX as f64, f32::MIN as f64];
        for _ in 0..300 {
            let l = logits[next() as usize % logits.len()] as f64;
            floors.extend([l, l + 1e-12, l - 1e-12, l * (1.0 + 1e-9), (next() % 2001) as f64 * 0.01 - 10.0 + 1e-7]);
        }
        for floor in floors {
            assert_eq!(at_least(&logits, floor), old(&logits, floor), "floor {floor:e}");
        }
    }

    /// `pick` with top-k against the draw it replaced, which weighed and sorted every token within 25
    /// temperatures of the best: the same token for the same seed, on logits with ties and
    /// neighbouring floats at the k-th largest, zeros of both signs and infinities, at temperatures
    /// from 0.001 to 40.
    #[test]
    fn top_k_draws_as_the_whole_sort() {
        let whole = |s: &mut Sampler, logits: &[f32]| -> u32 {
            let (_, top) = most_likely(logits);
            let floor = top as f64 - 25.0 * s.temperature;
            let mut kept: Vec<(u32, f64)> = at_least(logits, floor).into_iter().map(|i| (i, ((logits[i as usize] - top) as f64 / s.temperature).exp())).collect();
            kept.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            kept.truncate(s.top_k);
            let total: f64 = kept.iter().map(|k| k.1).sum();
            let (mut mass, mut n) = (0.0, 0);
            while n < kept.len() && (n == 0 || mass < s.top_p * total) {
                mass += kept[n].1;
                n += 1;
            }
            let mut draw = s.uniform() * mass;
            for &(id, w) in &kept[..n] {
                draw -= w;
                if draw < 0.0 {
                    return id;
                }
            }
            kept[n - 1].0
        };
        let mut state = 5u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let mut seed = 0;
        for round in 0..300 {
            let mut logits: Vec<f32> = (0..1 + next() % 4000).map(|_| (next() % 160) as f32 * 0.125 - 10.0).collect(); // many ties
            for _ in 0..next() % 40 {
                let (from, to) = (next() as usize % logits.len(), next() as usize % logits.len());
                logits[to] = f32::from_bits(logits[from].to_bits() ^ 1); // a neighbouring float
            }
            for special in [0.0, -0.0, f32::NEG_INFINITY, -f32::NAN, f32::INFINITY].iter().take(round % 7) {
                let at = next() as usize % logits.len();
                logits[at] = *special;
            }
            for (t, p, k) in [(1.0, 0.95, 20), (1.0, 1.0, 1), (0.7, 0.5, 2), (0.05, 0.95, 5), (2.0, 0.95, 64), (1e-3, 1.0, 20), (40.0, 0.9, 7)] {
                seed += 1;
                let (mut a, mut b) = (Sampler::new(Some(t), Some(p), Some(k), seed), Sampler::new(Some(t), Some(p), Some(k), seed));
                for _ in 0..3 {
                    assert_eq!(a.pick(&logits), whole(&mut b, &logits), "round {round}, temperature {t}, top_p {p}, top_k {k}");
                }
            }
        }
    }

    #[test]
    fn seeded() {
        let logits: Vec<f32> = (0..50).map(|i| ((i * 7) % 11) as f32 * 0.3).collect();
        let run = |seed| {
            let mut s = Sampler::new(Some(1.0), None, None, seed);
            (0..40).map(|_| s.pick(&logits)).collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
    }

    #[test]
    fn greedy_and_top_p() {
        let logits = [0.0, 3.0, 1.0, 2.5];
        assert_eq!(Sampler::new(None, None, None, 5).pick(&logits), 1);
        assert_eq!(Sampler::new(Some(0.0), Some(0.5), Some(20), 5).pick(&logits), 1);
        let mut s = Sampler::new(None, Some(0.01), None, 5); // only the most likely token is inside the smallest set
        assert!((0..20).all(|_| s.pick(&logits) == 1));
    }

    #[test]
    fn top_k() {
        let logits = [0.0, 3.0, 1.0, 2.9, 2.8];
        let mut s = Sampler::new(Some(1.0), None, Some(2), 3);
        let picks: Vec<u32> = (0..400).map(|_| s.pick(&logits)).collect();
        assert!(picks.iter().all(|&p| p == 1 || p == 3) && picks.contains(&1) && picks.contains(&3), "only the two most likely");
    }

    /// A top-k of any size draws, in one pass and in three, and a top-k of the vocabulary or more draws what no
    /// top-k draws: 2^61 reserved a list past what a process can hold, and 2^40 one of 4 TB.
    #[test]
    fn a_top_k_past_the_vocabulary_is_none() {
        let logits: Vec<f32> = (0..300).map(|i| ((i * 37) % 101) as f32 * 0.04).collect();
        for seed in 0..20 {
            let picks = |k: Option<usize>| {
                let mut s = Sampler::new(Some(1.0), Some(0.95), k, seed);
                let draws = s.draws().expect("it draws");
                let picks: Vec<u32> = (0..8).map(|_| s.pick(&logits)).collect();
                (picks, draws.probabilities(&draws.candidates(&logits)))
            };
            let none = picks(None);
            for k in [1 << 61, logits.len(), logits.len() + 1, 1 << 40, usize::MAX] {
                assert_eq!(picks(Some(k)), none, "seed {seed}, top_k {k}");
                assert_eq!(kth(&logits, f32::NEG_INFINITY, k), (k == logits.len()).then_some(0.0), "top_k {k}");
            }
        }
    }

    /// `drawn_in_one_pass` gives `most_likely`'s token and logit and `kth` then `at_least`'s places: on
    /// logits of few values (ties at the k-th place and at the top), with zeros of both signs and
    /// infinities, at several temperatures and k; None where a logit is NaN.
    #[test]
    fn one_pass_finds_what_three_did() {
        let mut state = 13u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for round in 0..400 {
            let n = 1 + next() as usize % 5000;
            let mut logits: Vec<f32> = match round % 3 {
                0 => (0..n).map(|_| (next() % 41) as f32 * 0.25 - 5.0).collect(), // few values: ties everywhere
                1 => (0..n).map(|_| (next() % 100_000) as f32 * 1e-4 - 5.0).collect(),
                _ => (0..n).map(|_| (next() % 4001) as f32 * 0.005 - 10.0 + if next() % 50 == 0 { 8.0 } else { 0.0 }).collect(),
            };
            for special in [f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 1e-45].iter().take(round % 6) {
                let at = next() as usize % logits.len();
                logits[at] = *special;
            }
            let nan = round % 7 == 3;
            if nan {
                let at = next() as usize % logits.len();
                logits[at] = if round % 2 == 0 { f32::NAN } else { -f32::NAN };
            }
            let t = [1.0, 0.6, 0.3, 1e-3][round % 4];
            let k = [1, 2, 20, 40, 64, 5000][round % 6];
            let (best, top) = most_likely(&logits);
            let mut floor = top as f64 - 25.0 * t;
            if let Some(kth) = kth(&logits, least(floor), k) {
                floor = floor.max(kth as f64 - 1e-4 * t);
            }
            match drawn_in_one_pass(&logits, t, k, 1e-4 * t) {
                Some((one, at, places)) => {
                    assert!(!nan, "round {round}: a NaN passed");
                    assert_eq!((one, at.to_bits(), places), (best, top.to_bits(), at_least(&logits, floor)), "round {round}");
                }
                None => assert!(nan, "round {round}"),
            }
        }
    }

    /// `Draws::pick` over all of a vocabulary's tokens is the sampler's own draw, with its number
    /// k draws ahead, at every setting the callers use.
    #[test]
    fn draws_ahead_are_the_draws() {
        let mut state = 5u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for (round, (t, p, k)) in [(1.0, 0.95, Some(20)), (0.6, 0.9, None), (1.0, 1.0, Some(5)), (0.3, 0.5, Some(40))].into_iter().cycle().take(40).enumerate() {
            let logits: Vec<f32> = (0..3000).map(|_| (next() % 4001) as f32 * 0.005 - 10.0 + if next() % 50 == 0 { 8.0 } else { 0.0 }).collect();
            let candidates: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, l)).collect();
            let mut s = Sampler::new(Some(t), Some(p), k, round as u64);
            let ahead = s.draws().expect("it draws");
            for k in 1..=4 {
                assert_eq!(ahead.pick(k, &candidates).0, s.pick(&logits), "round {round}, draw {k}");
            }
            assert_eq!(ahead.skip(4).pick(1, &candidates).0, s.pick(&logits), "round {round}, after four");
        }
    }

    /// Rejection sampling's rule writes a token distributed exactly as p. The token written
    /// (`drawn`, then `rejected`) is integrated over its three numbers piece by piece, where the
    /// rule's own functions are constant (between the edges of q's shares for the draft, below and
    /// above p(x) / q(x) for keeping it, between the edges of the shares of p and of what p has
    /// above q for the token in its place), and held against p; the draft kept, against Σ min(p, q).
    /// For small made-up p and q: q with tokens p lacks, p with tokens q lacks, the two the same,
    /// q all on one token of p's or on one p lacks, p all on one token.
    #[test]
    fn rejection_writes_p() {
        let of = |d: &[(u32, f64)], t: u32| d.iter().find(|e| e.0 == t).map_or(0.0, |e| e.1);
        let shares = |d: &[(u32, f64)]| -> Vec<f64> {
            let sum: f64 = d.iter().map(|e| e.1).sum();
            d.iter().scan(0.0, |c, e| {
                *c += e.1 / sum;
                Some(*c)
            }).collect()
        };
        // The pieces of [0, 1) between the edges: each one's middle and width.
        let pieces = |mut edges: Vec<f64>| -> Vec<(f64, f64)> {
            edges.extend([0.0, 1.0]);
            edges.retain(|e| (0.0..=1.0).contains(e));
            edges.sort_by(f64::total_cmp);
            edges.windows(2).filter(|w| w[1] > w[0]).map(|w| ((w[0] + w[1]) / 2.0, w[1] - w[0])).collect()
        };
        let cases: [(&[(u32, f64)], &[(u32, f64)]); 7] = [
            (&[(1, 0.5), (2, 0.3), (3, 0.2)], &[(1, 0.4), (4, 0.35), (2, 0.25)]),
            (&[(5, 0.4), (6, 0.35), (7, 0.25)], &[(5, 0.9), (6, 0.1)]),
            (&[(1, 0.6), (2, 0.3), (3, 0.1)], &[(1, 0.6), (2, 0.3), (3, 0.1)]),
            (&[(1, 0.2), (2, 0.7), (3, 0.1)], &[(2, 1.0)]),
            (&[(1, 0.2), (2, 0.8)], &[(9, 1.0)]),
            (&[(3, 1.0)], &[(1, 0.3), (3, 0.5), (2, 0.2)]),
            (&[(8, 0.05), (2, 0.15), (4, 0.3), (1, 0.5)], &[(1, 0.7), (2, 0.2), (8, 0.1)]),
        ];
        for (case, (p, q)) in cases.into_iter().enumerate() {
            let above: Vec<(u32, f64)> = p.iter().map(|&(t, w)| (t, (w - of(q, t)).max(0.0))).collect();
            let (mut written, mut kept) = (std::collections::HashMap::<u32, f64>::new(), 0.0);
            for (v, wv) in pieces(shares(q)) {
                let x = drawn(q, v);
                for (a, wa) in pieces(vec![of(p, x) / of(q, x)]) {
                    for (r, wr) in pieces([shares(&above), shares(p)].concat()) {
                        let t = rejected(p, q, x, a, r);
                        *written.entry(t).or_default() += wv * wa * wr;
                        kept += if t == x { wv * wa * wr } else { 0.0 };
                    }
                }
            }
            for &t in written.keys().chain(p.iter().map(|e| &e.0)) {
                assert!((written.get(&t).copied().unwrap_or(0.0) - of(p, t)).abs() < 1e-6, "case {case}, token {t}: {written:?}");
            }
            let overlap: f64 = q.iter().map(|&(t, w)| w.min(of(p, t))).sum();
            assert!((kept - overlap).abs() < 1e-6, "case {case}: kept {kept}, Σ min(p, q) {overlap}");
        }
    }

    /// The draw's distribution from the tokens it weighs (`Draws::candidates`) is its distribution
    /// over the whole vocabulary, at the settings the callers use.
    #[test]
    fn candidates_are_what_the_draw_weighs() {
        let mut state = 17u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for (round, (t, p, k)) in [(1.0, 0.95, Some(20)), (0.6, 0.9, None), (1.0, 1.0, Some(5)), (0.3, 0.5, Some(40))].into_iter().cycle().take(40).enumerate() {
            let logits: Vec<f32> = (0..3000).map(|_| (next() % 4001) as f32 * 0.005 - 10.0 + if next() % 50 == 0 { 8.0 } else { 0.0 }).collect();
            let all: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, l)).collect();
            let draws = Sampler::new(Some(t), Some(p), k, round as u64).draws().expect("it draws");
            assert_eq!(draws.probabilities(&draws.candidates(&logits)), draws.probabilities(&all), "round {round}");
        }
    }

    #[test]
    fn follows_the_probabilities() {
        let logits = [(0.75f32 / 0.25).ln(), 0.0]; // probabilities 0.75 and 0.25
        let mut s = Sampler::new(Some(1.0), Some(1.0), None, 9);
        let first = (0..4000).filter(|_| s.pick(&logits) == 0).count();
        assert!((2900..3100).contains(&first), "{first}");
    }
}
