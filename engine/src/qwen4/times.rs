//! Where the time goes: a token's parts with KEYHOLE_TIMES (`Times`), the GPU's memory with
//! KEYHOLE_BUDGET (`Watch`), and the GPU's runs timed alone (`time_gpu`).

use super::*;

/// With KEYHOLE_TIMES set, where a step's time goes, on the GPU's clock (timestamps between a
/// layer's parts) and on the CPU's: sums over the tokens stepped, which `run` prints (`report`).
#[derive(Default)]
pub(super) struct Times {
    pub(super) pool: Option<vk::QueryPool>,
    pub(super) split_pool: Option<vk::QueryPool>, // a checking run in halves: seven places a layer (`encode_split`)
    /// Checking runs in halves, seconds: on the GPU's clock A up to its router, the wait for the
    /// mask, A's picks and hand-off, B's join, B, both halves' experts, A's join; on the CPU's,
    /// idle until A's picks, A's part, idle until B's picks, B's part; and the runs.
    pub(super) halves: [f64; 12],
    pub(super) tokens: usize,
    /// Seconds on the GPU: a layer up to its picks; its shared expert and VRAM experts; idle
    /// until the CPU's sum is there; the output.
    pub(super) gpu: [f64; 4],
    /// Seconds on the CPU: encoding and submitting; idle until the picks; asking the store; the
    /// experts that are there; waiting for reads; the experts read, the sum and the event.
    pub(super) cpu: [f64; 6],
    pub(super) late: usize,             // layers whose picks were there before the CPU looked for them
    pub(super) copying: f64,            // of the idle until the picks, seconds putting the moves' leavers into RAM from `back`
    pub(super) moving: f64,             // seconds of the CPU making the steps' moves (`trade`)
    pub(super) passes: Vec<(f64, f64)>, // every layer of every token: its VRAM experts, the seconds of its shared and VRAM experts
    pub(super) calls: Vec<(f64, f64)>,  // the same on the CPU: the experts that were there, the seconds computing them
    fits: [Fit; 2],                     // `passes` and `calls` of the replies a server has reported (`forget_runs`)
    /// Seconds on the CPU around a run's layers: outside the engine (the caller, between one
    /// `step` or `write` and the next); the tokens' rows from the SSD (asking for them, and the
    /// wait for the n-gram rows where the layer before theirs ends); the read-ahead; from
    /// there to the first layer's submission; from that to the end of the last layer's part
    /// (the layers); then, the moves made, until the logits are in RAM; copying them out.
    pub(super) around: [f64; 7],
    pub(super) left: Option<Instant>, // when the engine last returned to its caller
    /// The last of `cpu` in its parts: the experts read meanwhile; the positions' sums; asking
    /// for the admitted; the next layer's mask; the sums copied out and the event.
    pub(super) last: [f64; 5],
    /// Writing with the head: its draft steps on the GPU's clock, in seconds, and how many;
    /// and the passes by the positions of their checking run (`Qwen4::write`).
    pub(super) head_pool: Option<vk::QueryPool>,
    pub(super) head: [f64; 2],
    /// A pass's drafting (`Qwen4::drafts`), seconds: planning the moves; the waits for the first
    /// draft step, the second and the later ones; the wait for the moves' packer; the checking
    /// run's wait for the copy engine (`Qwen4::copied`); and the passes.
    pub(super) drafting: [f64; 7],
    /// A run's and a pass's seconds on the CPU outside the parts above: in a run before its rows
    /// (what arrives, the room), from the end of its layers to the wait for its logits (the
    /// head's work behind the output, the moves but their own seconds), and after its logits are
    /// copied out (its account); in a pass after taking back (its account, the context's tokens).
    pub(super) unnamed: [f64; 4],
    pub(super) laps: [Lap; SHORT + 1],
    /// A batch's piece on the GPU's clock: four places a layer, where it starts, where its
    /// picks are done, where its shared and VRAM experts start and where they end (`piece`).
    pub(super) piece_pool: Option<vk::QueryPool>,
    /// The pieces' work on the GPU's clock, seconds: of every layer, up to its picks and its shared and VRAM experts,
    /// without the waits between (`Qwen4::gpu_work`, tune/verdict.rs).
    pub(super) piece_work: f64,
    /// The cache warm-up's reads (`WarmUp::tally`): MiB read, reads the CPU's word stopped,
    /// reads, the watcher's looks at the word, MiB the stopped ones read.
    pub(super) warm: [f64; 5],
    /// Every layer of every run in one piece (`cpu_part`) and every such run (`step_inner`), each
    /// moment on the CPU's clock (seconds from `epoch`) and on the GPU's (seconds of its counter),
    /// for `report`'s account of the hand-off (`hand_report`).
    pub(super) epoch: Option<Instant>,
    pub(super) hand: Vec<Hand>,
    pub(super) runs: Vec<RunLog>,
    pub(super) makes: Vec<f64>, // seconds of each layer of the next runs' commands made in a run made ahead (`Qwen4::ahead_one`)
    /// The head's draft steps where the caller says what its draws will be (`Qwen4::couple_note`):
    /// those of the pass under way, and all of them once its tokens are written.
    pub(super) steps_now: Vec<Couple>,
    pub(super) steps: Vec<Couple>,
    /// Of the passes since the last prompt whose drafts were all the head's, where the caller's draws
    /// are known and KEYHOLE_REJECT is off (`Qwen4::pass`): how many, the passes in all, and summed over
    /// them the drafts kept and the positions run on average, by the engine's rule and by rejection
    /// sampling on the same drafts (`couple_report`).
    pub(super) rejection: [f64; 6],
}

/// A draft step of the head where the caller's draws are known ahead (`Qwen4::couple_note`): the
/// step's depth (1: the pass's first draft), whether a draft was made there, the head's
/// probability of its most likely token among its ten, that token, the token the caller's draw
/// would take from the head's ten (`Draws::pick`) and the number's margin to the edges of that
/// token's share, and the token then written there, where the pass got that far; with the head's
/// ten (token, logit) and, once the model's logits there are known, what a draft would keep there
/// on average (`kept_on_average`).
#[derive(Clone)]
pub(super) struct Couple {
    pub(super) depth: usize,
    pub(super) made: bool,
    pub(super) p: f64,
    pub(super) best: u32,
    pub(super) coupled: u32,
    pub(super) margin: f64,
    /// The number the draw at this step's position is drawn with.
    pub(super) u: f64,
    pub(super) written: Option<u32>,
    pub(super) ten: Vec<(u32, f32)>,
    pub(super) kept: Option<[f64; 4]>,
    /// What was being drawn (`Qwen4::sampled`): Some(true) a call, Some(false) thinking or an answer.
    pub(super) call: Option<bool>,
    /// The draft was the copy's from the context too (draft.rs `drafts`): KEYHOLE_REJECT leaves it as it is.
    pub(super) copy: bool,
}

/// What a draft at a draft step keeps on average, from the model's logits `row` at its position and
/// the caller's draws (`Draws`), where the head's ten most likely tokens are `ten` and its most
/// likely `best`: the head's most likely token checked by the draw, as the engine drafts (the
/// probability that the draw takes it); and a draft drawn from a distribution q over the head's ten
/// and kept by rejection sampling (Leviathan et al.: kept with probability min(1, p/q), else the
/// token drawn from what p has above q), which keeps p(x) ∧ q(x) summed over the tokens, for q the
/// head's ten weighed as the draw weighs them, and q at temperatures 0.7 and 0.5 over the ten.
pub(super) fn kept_on_average(draws: &crate::sampling::Draws, ten: &[(u32, f32)], best: u32, row: &[f32]) -> [f64; 4] {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor = top - 25.0 * draws.temperature() as f32;
    let candidates: Vec<(u32, f32)> = row.iter().enumerate().filter(|(_, &l)| l >= floor).map(|(i, &l)| (i as u32, l)).collect();
    let p = draws.probabilities(&candidates);
    let of = |x: u32| p.iter().find(|e| e.0 == x).map_or(0.0, |e| e.1);
    let overlap = |q: &[(u32, f64)]| q.iter().map(|&(x, qx)| qx.min(of(x))).sum::<f64>();
    let at = |t: f64| -> Vec<(u32, f64)> {
        let most = ten.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
        let w: Vec<(u32, f64)> = ten.iter().map(|&(x, l)| (x, (((l - most) as f64) / t).exp())).collect();
        let sum: f64 = w.iter().map(|e| e.1).sum();
        w.into_iter().map(|(x, v)| (x, v / sum)).collect()
    };
    [of(best), overlap(&draws.probabilities(ten)), overlap(&at(0.7)), overlap(&at(0.5))]
}

/// One layer of a run in one piece, for `hand_report`: on the CPU's clock when `cpu_part` began
/// to look for the picks, when it saw them and when it set the GPU's event; on the GPU's, where
/// the layer started (the join before it), where its picks were handed over, where its shared and
/// VRAM experts were done and where its join was done.
#[derive(Clone, Copy, Default)]
pub(super) struct Hand {
    pub(super) count: usize,
    pub(super) ram: usize,   // experts the CPU computed
    pub(super) pairs: usize, // their (expert, position) pairs
    pub(super) late: bool,   // the picks were there before the CPU looked
    pub(super) arrive: f64,
    pub(super) seen: f64,
    pub(super) set: f64,
    pub(super) experts: f64, // of set - seen, the seconds of the experts' calls
    pub(super) gpu: [f64; 4],
}

/// One run in one piece, for `hand_report`: its positions, whether its commands were made
/// ahead (one submission); on the CPU's clock the end of its last
/// layer's part, the start of the wait for its logits, the end of the guess's part
/// (`guess_given`, which waits for the GPU's most likely token behind the output) and when the
/// logits were mapped; on the GPU's, the output's start and end.
#[derive(Clone, Copy, Default)]
pub(super) struct RunLog {
    pub(super) count: usize,
    pub(super) made: bool,
    pub(super) done: f64,
    pub(super) waiting: f64,
    pub(super) given: f64,
    pub(super) mapped: f64,
    pub(super) out: [f64; 3], // the output's start, its kernels' end, and the end of the logits' copy into RAM
}

/// The passes whose checking run had as many positions, in sums: how many, the tokens they
/// wrote, their seconds in all and of them the drafting's, the caller's picks' and the taking
/// back's, and of `Times`' sums their part.
#[derive(Default, Clone, Copy)]
pub(super) struct Lap {
    pub(super) passes: usize,
    pub(super) kept: usize,
    pub(super) whole: f64,
    pub(super) drafting: f64,
    pub(super) picking: f64,
    pub(super) back: f64,
    pub(super) gpu: [f64; 4],
    pub(super) cpu: [f64; 6],
    pub(super) head: [f64; 2],
    pub(super) around: [f64; 7],
    pub(super) moving: f64,
    pub(super) unnamed: [f64; 4],
}

/// y = a + b x by least squares over samples taken one at a time: their count, their means, and
/// the sums of squares and of products about the means (Welford's), so that no sample is kept.
#[derive(Default, Clone, Copy)]
pub(super) struct Fit {
    n: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
}

impl Fit {
    fn add(&mut self, (x, y): (f64, f64)) {
        self.n += 1.0;
        let dx = x - self.x;
        self.x += dx / self.n;
        self.y += (y - self.y) / self.n;
        self.xx += dx * (x - self.x);
        self.xy += dx * (y - self.y);
    }

    /// The fit with the samples `more` too, as (a, b).
    fn line(mut self, more: &[(f64, f64)]) -> (f64, f64) {
        more.iter().for_each(|&sample| self.add(sample));
        let b = if self.xx > 0.0 { self.xy / self.xx } else { 0.0 };
        (self.y - b * self.x, b)
    }
}

impl Times {
    pub(super) fn report(&self, layers: usize) {
        let ms = |s: f64| 1e3 * s / self.tokens.max(1) as f64;
        let ((pass, expert), (call, cpu_expert)) = (self.fits[0].line(&self.passes), self.fits[1].line(&self.calls));
        let [up, vram, idle, output] = self.gpu.map(ms);
        println!("  on the GPU's clock, ms a token: the layers up to their picks {up:.2}, their shared and VRAM experts {vram:.2} ({:.0} us a layer and {:.1} us a VRAM expert), idle until the CPU's sums {idle:.2}, the output {output:.2}: {:.2}", pass * 1e6, expert * 1e6, up + vram + idle + output);
        let [mib, stopped, reads, looks, stopped_mib] = self.warm;
        if reads > 0.0 {
            println!("    of the idle, the cache warm-up's reads of the next layer's weights: {:.1} MiB a layer; the CPU's word stopped {:.0}% of them, those after {:.1} MiB; the watcher looked at the word {:.0} times a read", mib / reads, 1e2 * stopped / reads, stopped_mib / stopped.max(1.0), looks / reads);
        }
        let [encode, wait, ask, there, reads, rest] = self.cpu.map(ms);
        println!("  on the CPU's clock, ms a token: encoding and submitting {encode:.2}, idle until the picks {wait:.2} (the picks of {:.1} of {layers} layers were there first; {:.2} of it putting the moves' leavers into RAM from VRAM's copies), asking the store {ask:.2}, the experts that are there {there:.2} ({:.0} us a call and {:.1} us an expert), waiting for reads {reads:.2}, the experts read, the sum and the event {rest:.2}, the moves {:.2}", self.late as f64 / self.tokens.max(1) as f64, ms(self.copying), call * 1e6, cpu_expert * 1e6, ms(self.moving));
        let around = |[outside, rows, ahead, first, run, logits, copy]: [f64; 7], moving: f64| format!("outside the engine {outside:.2}, the rows {rows:.2}, the read-ahead {ahead:.2}, to the first submission {first:.2}, the layers {run:.2}, the moves {moving:.2}, then until the logits are in RAM {logits:.2}, copying them out {copy:.2}: {:.2}", outside + rows + ahead + first + run + moving + logits + copy);
        let [read, sums, admits, mask, event] = self.last.map(ms);
        println!("    the last of those: the experts read meanwhile {read:.2}, the positions' sums {sums:.2}, asking for the admitted {admits:.2}, the next layer's mask {mask:.2}, the sums copied out and the event {event:.2}");
        if self.halves[11] > 0.0 {
            let h = self.halves.map(|s| 1e3 * s / self.halves[11]);
            println!("  {:.0} checking runs in halves, ms a run: on the GPU's clock A up to its router {:.2}, the wait for the mask {:.2}, A's picks and hand-off {:.2}, B's join {:.2}, B {:.2}, both halves' experts {:.2}, A's join {:.2}; on the CPU's, idle until A's picks {:.2}, A's part {:.2}, idle until B's picks {:.2}, B's part {:.2}", self.halves[11], h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8], h[9], h[10]);
        }
        println!("  around the layers, ms a token on the CPU's clock: {}", around(self.around.map(ms), ms(self.moving)));
        if self.drafting[6] > 0.0 {
            let d = self.drafting.map(|s| 1e3 * s / self.drafting[6]);
            println!("  drafting, ms a pass: planning the moves {:.2}; waiting for the first draft step {:.2}, the second {:.2}, the later ones {:.2}; for the moves' packer {:.2}; the checking run's wait for the copy engine {:.2} ({:.0} passes)", d[0], d[1], d[2], d[3], d[4], d[5], self.drafting[6]);
        }
        // Written with the head: a token above is a position run, kept or not. A pass by the positions it checked, ms a pass.
        for (positions, lap) in self.laps.iter().enumerate().filter(|(_, lap)| lap.passes > 0) {
            let ms = |s: f64| 1e3 * s / lap.passes as f64;
            let ([up, vram, idle, output], [encode, wait, ask, there, reads, rest]) = (lap.gpu.map(ms), lap.cpu.map(ms));
            println!("  {} passes that checked {positions} positions wrote {:.2} tokens a pass in {:.1} ms: drafting {:.2} ({:.2} steps of the head, {:.2} ms a step on the GPU's clock); on the GPU's clock the layers up to their picks {up:.2}, their shared and VRAM experts {vram:.2}, idle until the CPU's sums {idle:.2}, the output {output:.2}; on the CPU's, encoding and submitting {encode:.2}, idle until the picks {wait:.2}, asking the store {ask:.2}, the experts that are there {there:.2}, waiting for reads {reads:.2}, the rest {rest:.2}", lap.passes, lap.kept as f64 / lap.passes as f64, ms(lap.whole), ms(lap.drafting), lap.head[1] / lap.passes as f64, 1e3 * lap.head[0] / lap.head[1].max(1.0));
            println!("    around its layers, ms a pass: {}; the caller's picks {:.2}, taking back and the moves {:.2}", around(lap.around.map(ms), ms(lap.moving)), ms(lap.picking), ms(lap.back));
            let [before, behind, after, pass] = lap.unnamed.map(ms);
            println!("    and outside those, ms a pass: before the rows {before:.2}, from the layers' end to the wait for the logits {behind:.2}, after copying them out {after:.2}, after taking back {pass:.2}");
        }
        self.hand_report();
        self.couple_report();
    }

    /// The head's draft steps since the last prompt against the tokens then written (`Couple`): how
    /// often the head's most likely token was the token written, and how often the token the
    /// caller's draw takes from the head's ten with its own number was; by depth and whether a
    /// draft was made, by the head's probability, by the number's margin.
    fn couple_report(&self) {
        let known: Vec<&Couple> = self.steps.iter().filter(|s| s.written.is_some()).collect();
        if known.is_empty() {
            return;
        }
        let rates = |these: &[&Couple]| {
            let n = these.len().max(1) as f64;
            let same = |f: &dyn Fn(&Couple) -> u32| these.iter().filter(|s| Some(f(s)) == s.written).count() as f64 / n;
            let mean = |i: usize| 1e2 * these.iter().filter_map(|s| s.kept.map(|k| k[i])).sum::<f64>() / n;
            format!(
                "{} steps: the head's most likely {:.1}%, the draw's token {:.1}%; kept on average, the most likely {:.1}%, by rejection {:.1}% (the ten as drawn), {:.1}% (at 0.7), {:.1}% (at 0.5)",
                these.len(),
                1e2 * same(&|s| s.best),
                1e2 * same(&|s| s.coupled),
                mean(0),
                mean(1),
                mean(2),
                mean(3)
            )
        };
        println!("  the head's draft steps since the last prompt against the tokens written (KEYHOLE_TIMES, a caller whose draws are known): {} of {} steps reached by the pass", known.len(), self.steps.len());
        println!("    all: {}", rates(&known));
        for (call, name) in [(Some(false), "text drawn (thinking, answers)"), (Some(true), "a call drawn")] {
            let these: Vec<&Couple> = known.iter().copied().filter(|s| s.call == call).collect();
            if these.is_empty() {
                continue;
            }
            println!("    {name}: {}", rates(&these));
            for made in [true, false] {
                let first: Vec<&Couple> = these.iter().copied().filter(|s| s.depth == 1 && s.made == made).collect();
                println!("      depth 1, a draft {}: {}", if made { "made" } else { "not made" }, rates(&first));
            }
            for (from, to) in [(0.0, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)] {
                let band: Vec<&Couple> = these.iter().copied().filter(|s| s.p >= from && s.p < to).collect();
                println!("      the head's probability {from:.2} to {:.2}: {}", f64::min(to, 1.0), rates(&band));
            }
        }
        for depth in 1..=3 {
            for made in [true, false] {
                let these: Vec<&Couple> = known.iter().copied().filter(|s| s.depth.min(3) == depth && s.made == made).collect();
                if !these.is_empty() {
                    println!("    depth {depth}{}, a draft {}: {}", if depth == 3 { "+" } else { "" }, if made { "made" } else { "not made" }, rates(&these));
                }
            }
        }
        for (from, to) in [(0.0, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)] {
            let these: Vec<&Couple> = known.iter().copied().filter(|s| s.p >= from && s.p < to).collect();
            println!("    the head's probability {from:.2} to {:.2}: {}", f64::min(to, 1.0), rates(&these));
        }
        for (from, to) in [(0.0, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.2), (0.2, 1.0)] {
            let these: Vec<&Couple> = known.iter().copied().filter(|s| s.margin >= from && s.margin < to).collect();
            println!("    the number's margin {from:.2} to {to:.2}: {}", rates(&these));
        }
        let [n, all, kept, rejected, run, run_rejected] = self.rejection;
        if n > 0.0 {
            println!("    the passes whose drafts were all the head's, {n} of {all} that drafted: a pass keeps {:.3} drafts on average and checks {:.3} positions by the engine's rule, {:.3} and {:.3} by rejection sampling of the same drafts (KEYHOLE_REJECT)", kept / n, run / n, rejected / n, run_rejected / n);
        }
        // KEYHOLE_COUPLES=FILE: each step, one line a step appended to FILE, for an analysis of its own: the depth,
        // whether a draft was made, whether a call was drawn, the head's two largest probabilities among its ten,
        // the draw's number, its margin, and whether the head's most likely and the draw's token were written.
        if let Ok(file) = std::env::var("KEYHOLE_COUPLES") {
            use std::io::Write;
            let mut out = String::new();
            for s in &known {
                let top = s.ten.iter().map(|t| t.1).fold(f32::NEG_INFINITY, f32::max);
                let mut w: Vec<f64> = s.ten.iter().map(|t| ((t.1 - top) as f64).exp()).collect();
                w.sort_by(|a, b| b.total_cmp(a));
                let sum: f64 = w.iter().sum();
                let p2 = w.get(1).map_or(0.0, |x| x / sum);
                out += &format!(
                    "{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\n",
                    s.depth,
                    s.made as u8,
                    s.call.map_or(9, |c| c as u8),
                    s.p,
                    p2,
                    s.u,
                    s.margin,
                    (Some(s.best) == s.written) as u8,
                    (Some(s.coupled) == s.written) as u8
                );
            }
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&file) {
                let _ = f.write_all(out.as_bytes());
            }
        }
    }

    /// Seconds on the CPU's clock from `epoch` (set the first time) to `at`.
    pub(super) fn at(&mut self, at: Instant) -> f64 {
        let epoch = *self.epoch.get_or_insert(at);
        at.saturating_duration_since(epoch).as_secs_f64()
    }

    /// The hand-off of every layer of the runs in one piece since the last prompt (`Hand`,
    /// `RunLog`): where the GPU's wait for the CPU's sums goes, and what lies between a run's
    /// output and its logits in RAM. The two clocks are put side by side in each run by the
    /// smallest time from one of its layers' picks on the GPU to the CPU's seeing them, over layers
    /// whose picks the CPU waited for (over a whole reply the two clocks part by tens of
    /// microseconds): a layer's way there is counted from that smallest one, so the way there and
    /// back together is exact and the way there alone may be short by that smallest one, some
    /// microseconds.
    fn hand_report(&self) {
        let layers = self.hand.len() / self.runs.len().max(1);
        if self.hand.is_empty() || layers * self.runs.len() != self.hand.len() || self.hand.iter().any(|h| h.gpu[3] == 0.0) {
            return;
        }
        let offs: Vec<f64> = self.hand.chunks(layers).map(|run| run.iter().filter(|h| !h.late).map(|h| h.seen - h.gpu[1]).fold(f64::INFINITY, f64::min)).collect();
        let off = |i: usize| if offs[i / layers].is_finite() { offs[i / layers] } else { offs.iter().copied().filter(|o| o.is_finite()).fold(f64::INFINITY, f64::min) };
        let us = |s: f64| s * 1e6;
        let runs = |count: usize| self.runs.iter().filter(|r| r.count == count).count().max(1) as f64;
        println!("  the hand-off since the last prompt by the positions a run had and the experts the CPU computed in a layer (KEYHOLE_TIMES), us a layer:");
        for count in 1..=SHORT {
            let these: Vec<(usize, &Hand)> = self.hand.iter().enumerate().filter(|(_, h)| h.count == count).collect();
            if these.is_empty() {
                continue;
            }
            // The GPU's idle, split: the CPU's part longer than the GPU's shared and VRAM experts;
            // then the CPU late for picks that were there; the rest, the way there and back.
            let (mut longer, mut late, mut rest) = (0.0, 0.0, 0.0);
            for &(i, h) in &these {
                let idle = h.gpu[3] - h.gpu[2];
                let a = idle.min((h.set - h.seen - (h.gpu[2] - h.gpu[1])).max(0.0));
                let b = (idle - a).min(if h.late { (h.arrive - h.gpu[1] - off(i)).max(0.0) } else { 0.0 });
                (longer, late, rest) = (longer + a, late + b, rest + idle - a - b);
            }
            let n = runs(count);
            println!("    runs of {count} ({n:.0}): the GPU idle {:.3} ms a run, of it the CPU's part longer than the GPU's experts {:.3}, the CPU late for its picks {:.3}, the rest {:.3}", 1e3 * (longer + late + rest) / n, 1e3 * longer / n, 1e3 * late / n, 1e3 * rest / n);
            for ram in 0..=6 {
                let row: Vec<(usize, &Hand)> = these.iter().filter(|(_, h)| h.ram.min(6) == ram).copied().collect();
                if row.is_empty() {
                    continue;
                }
                let k = row.len() as f64;
                let mean = |f: &dyn Fn(&Hand) -> f64| row.iter().map(|(_, h)| f(h)).sum::<f64>() / k;
                let waited: Vec<&Hand> = row.iter().map(|(_, h)| *h).filter(|h| h.gpu[3] - h.gpu[2] > 3e-6 && !h.late).collect();
                let there_back = waited.iter().map(|h| (h.gpu[3] - h.gpu[1]) - (h.set - h.seen)).sum::<f64>() / waited.len().max(1) as f64;
                let on_time: Vec<f64> = row.iter().filter(|(_, h)| !h.late).map(|&(i, h)| h.seen - h.gpu[1] - off(i)).collect();
                let lates: Vec<f64> = row.iter().filter(|(_, h)| h.late).map(|&(i, h)| h.arrive - h.gpu[1] - off(i)).collect();
                println!(
                    "      {ram}{} experts: {:.1} layers a run, {:.1} pairs; up to the picks {:.1}, the GPU's experts {:.1}, the CPU's part {:.1} (its experts {:.1}), the GPU idle {:.1}; the way there {:.1}, there and back where the GPU waited {:.1} ({} layers); late {:.1}% by {:.1}",
                    if ram == 6 { "+" } else { "" },
                    k / n,
                    mean(&|h| h.pairs as f64),
                    us(mean(&|h| h.gpu[1] - h.gpu[0])),
                    us(mean(&|h| h.gpu[2] - h.gpu[1])),
                    us(mean(&|h| h.set - h.seen)),
                    us(mean(&|h| h.experts)),
                    us(mean(&|h| h.gpu[3] - h.gpu[2])),
                    us(on_time.iter().sum::<f64>() / on_time.len().max(1) as f64),
                    us(there_back),
                    waited.len(),
                    1e2 * lates.len() as f64 / k,
                    us(lates.iter().sum::<f64>() / lates.len().max(1) as f64)
                );
            }
        }
        // The layers up to their picks by the positions of the run, against a run of one position's
        // same layer (an attention layer is longer than a recurrent one): where a submission begins
        // in a run that makes its own commands (1, 3, 7, 15, 31), and at the others.
        let firsts = [1usize, 3, 7, 15, 31];
        let up = |count: usize, l: usize| {
            let ups: Vec<f64> = self.hand.chunks(layers).filter(|run| run[0].count == count).map(|run| run[l].gpu[1] - run[l].gpu[0]).collect();
            ups.iter().sum::<f64>() / ups.len().max(1) as f64
        };
        for count in 2..=SHORT {
            if !self.runs.iter().any(|r| r.count == count) {
                continue;
            }
            let more: Vec<(bool, f64)> = (1..layers).map(|l| (firsts.contains(&l), up(count, l) - up(1, l))).collect();
            let mean = |first: bool| us(more.iter().filter(|m| m.0 == first).map(|m| m.1).sum::<f64>() / more.iter().filter(|m| m.0 == first).count().max(1) as f64);
            println!("    runs of {count}: up to the picks, us a layer more than a run of one position's: at layers 1, 3, 7, 15, 31 {:.1}, at the others {:.1}", mean(true), mean(false));
        }
        // Where the CPU came late: by layer, and the CPU's time from its part of the layer before to
        // this one's (encoding) against the GPU's from the join before to these picks.
        for count in 1..=SHORT {
            let late: Vec<(usize, f64, f64)> = self
                .hand
                .chunks(layers)
                .filter(|run| run[0].count == count)
                .flat_map(|run| (1..layers).filter(|&l| run[l].late).map(|l| (l, run[l].arrive - run[l - 1].set, run[l].gpu[1] - run[l - 1].gpu[3])).collect::<Vec<_>>())
                .collect();
            if late.is_empty() {
                continue;
            }
            let k = late.len() as f64;
            let mut by: Vec<(usize, usize)> = (1..layers).map(|l| (late.iter().filter(|x| x.0 == l).count(), l)).filter(|x| x.0 > 0).collect();
            by.sort_by(|a, b| b.cmp(a));
            let most: Vec<String> = by.iter().take(8).map(|(n, l)| format!("{l}: {n}")).collect();
            println!("    runs of {count}: {} late layers; the CPU from its part before to this one {:.1} us, the GPU from its join before to these picks {:.1}; by layer {}", late.len(), us(late.iter().map(|x| x.1).sum::<f64>() / k), us(late.iter().map(|x| x.2).sum::<f64>() / k), most.join(", "));
        }
        // The next runs' commands, a layer at a time between two CPU parts of a run made ahead.
        if !self.makes.is_empty() {
            let mut m = self.makes.clone();
            m.sort_by(f64::total_cmp);
            let at = |q: f64| us(m[((m.len() - 1) as f64 * q) as usize]);
            println!("    the next runs' commands in runs made ahead: {} layers, {:.1} a run; us a layer at the median {:.1}, 90% {:.1}, 99% {:.1}, the longest {:.1}; over 150 us {}", m.len(), m.len() as f64 / self.runs.iter().filter(|r| r.made).count().max(1) as f64, at(0.5), at(0.9), at(0.99), at(1.0), m.iter().filter(|&&s| s > 150e-6).count());
        }
        // From a run's last layer to its logits in RAM.
        for count in 1..=SHORT {
            for made in [true, false] {
                let these: Vec<(usize, &RunLog)> = self.runs.iter().enumerate().filter(|(_, r)| r.count == count && r.made == made).collect();
                if these.is_empty() {
                    continue;
                }
                let k = these.len() as f64;
                let mean = |f: &dyn Fn(f64, &RunLog) -> f64| 1e3 * these.iter().map(|&(r, run)| f(off(r * layers), run)).sum::<f64>() / k;
                println!(
                    "    runs of {count}{} ({k:.0}), ms from the CPU's last sum: the output's start {:.3}, its kernels' end {:.3}, the logits copied into RAM {:.3}; the CPU waits for the logits from {:.3}, the guess's part done {:.3}, the logits mapped {:.3}",
                    if made { ", made ahead" } else { "" },
                    mean(&|o, r| r.out[0] + o - r.done),
                    mean(&|o, r| r.out[1] + o - r.done),
                    mean(&|o, r| r.out[2] + o - r.done),
                    mean(&|_, r| r.waiting - r.done),
                    mean(&|_, r| r.given - r.done),
                    mean(&|_, r| r.mapped - r.done)
                );
            }
        }
    }

    /// A server's account of its runs goes reply by reply (`batch`, after the report before each
    /// prompt after the first): the runs' samples are folded into the fits, and the hand-off's and
    /// the draft steps' records of the reply just reported are let go. The running sums go on.
    /// Kept for a whole session, the samples and the records grew by some 5.5 KB a pass, and every
    /// report went over all of them before the next prompt's read, the draft steps a line each:
    /// 3.5 million lines in a session of 70 requests (`results/qwen4-35b.md`, "A served session's
    /// account of its runs").
    pub(super) fn forget_runs(&mut self) {
        let [passes, calls] = &mut self.fits;
        self.passes.drain(..).for_each(|sample| passes.add(sample));
        self.calls.drain(..).for_each(|sample| calls.add(sample));
        (self.hand.clear(), self.runs.clear(), self.makes.clear(), self.steps.clear(), self.steps_now.clear());
        self.rejection = [0.0; 6];
    }

    /// The engine is entered from its caller: the time since it last returned was the caller's.
    pub(super) fn enter(&mut self) {
        if let Some(left) = self.left.take() {
            self.around[0] += left.elapsed().as_secs_f64();
        }
    }
}

/// With KEYHOLE_BUDGET set, once a second at the end of a written token (`watched`), a line of
/// what the driver says of this process's GPU memory (VK_EXT_memory_budget: its budget of VRAM,
/// its use, and what of it is in RAM) and of the tokens written since the line before: how
/// many, the longest, and a token's parts. The line starts with the time of day in seconds since
/// 1970, so that it can be put beside Windows' counters (`vramtake`).
pub(super) struct Watch {
    pub(super) since: Instant,
    pub(super) last: Instant, // when the last token ended
    pub(super) tokens: usize,
    pub(super) longest: f64,
    pub(super) parts: [f64; 3], // stats.gpu, ssd and cpu_experts at the line before
    pub(super) clock: [f64; 2], // with KEYHOLE_TIMES: the GPU's clock at the line before, working and idle
}

impl Qwen4 {
    /// With KEYHOLE_BUDGET (`Watch`): counts `tokens` written by a call that began at `began`,
    /// and once a second says so. The first line of a reply counts from the token before it.
    pub(super) fn watched(&mut self, tokens: usize, began: Instant) {
        let Some(w) = &mut self.watch else { return };
        let now = Instant::now();
        if now.duration_since(w.last).as_secs_f64() > 5.0 {
            w.since = began; // a prompt or a pause came between: the seconds start with this call
        }
        w.longest = w.longest.max(now.duration_since(began).as_secs_f64());
        (w.last, w.tokens) = (now, w.tokens + tokens);
        let seconds = now.duration_since(w.since).as_secs_f64();
        if seconds < 1.0 {
            return;
        }
        let s = &self.stats;
        let parts = [s.gpu, s.ssd, s.cpu_experts];
        let ms = |i: usize| 1e3 * (parts[i] - w.parts[i]) / w.tokens.max(1) as f64;
        let clock = self.times.as_ref().map(|t| [t.gpu[0] + t.gpu[1] + t.gpu[3], t.gpu[2]]);
        let on_clock = clock.map_or(String::new(), |c| format!("; on the GPU's clock {:.1} ms working, {:.1} idle", 1e3 * (c[0] - w.clock[0]) / w.tokens.max(1) as f64, 1e3 * (c[1] - w.clock[1]) / w.tokens.max(1) as f64));
        let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        let gb = |b: u64| b as f64 / 1e9;
        let memory = self.gpu.heaps().map_or("the driver reports no budget".to_string(), |[budget, used, ram]| format!("budget {:.3} GB, used {:.3}, in RAM {:.3}", gb(budget), gb(used), gb(ram)));
        eprintln!(
            "budget at {unix:.3}: pid {}; {memory}; {} tokens in {seconds:.2} s, {:.1} tok/s, the longest {:.3} s; a token {:.1} ms GPU, {:.1} SSD, {:.1} CPU{on_clock}",
            std::process::id(),
            w.tokens,
            w.tokens as f64 / seconds,
            w.longest,
            ms(0),
            ms(1),
            ms(2)
        );
        (w.since, w.tokens, w.longest, w.parts) = (now, 0, 0.0, parts);
        w.clock = clock.unwrap_or_default();
    }

    /// The GPU's part of a run of `count` positions from `pos` alone: every layer's runs (and
    /// for one position the output) in one submission with no hand-off, `runs` times; then each
    /// kind of run alone. Prints the milliseconds a position, and for the products the weights
    /// read and their GB/s. The state it leaves is meaningless: `reset` after.
    pub fn time_gpu(&mut self, pos: usize, count: usize, runs: usize) {
        assert!(self.kvram.is_none(), "time_gpu runs every job of a layer, the attention's and KEYHOLE_KVRAM's cache's both: not with the switch");
        self.make_room(pos + count).expect("making room for the run's keys");
        self.lend_out(count).expect("taking the rows' whole room for the run");
        assert!(self.has_room(pos + count) && count <= self.rows_room(), "a run of {count} at position {pos} without room for its keys or its rows");
        self.gpu.queue.write_buffer(&self.params, 0, &k::pos(pos, count));
        let output = if count == 1 { &self.output[..] } else { &[] };
        let all: Vec<&Job> = self.layer.iter().flat_map(|l| l.mixer.iter().chain(&l.rest).chain(&l.vram)).chain(output).collect();
        let time = |jobs: &[&Job]| {
            let t0 = Instant::now();
            for _ in 0..runs {
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for j in jobs {
                        dispatch(&mut pass, &self.pipes, std::slice::from_ref(*j), count);
                    }
                }
                self.gpu.submit([enc.finish()]);
            }
            self.gpu.wait();
            t0.elapsed().as_secs_f64() / (runs * count) as f64
        };
        time(&all); // the first runs compile and page in
        let whole = time(&all);
        println!("the GPU's part of a run of {count} from position {pos} alone: {} runs, {:.2} ms a position", all.len(), whole * 1e3);
        let mut kinds = self.kinds.clone();
        (kinds.sort(), kinds.dedup());
        for kind in kinds {
            let these: Vec<&Job> = all.iter().filter(|j| self.kinds[j.kernel] == kind).copied().collect();
            let (t, bytes) = (time(&these), these.iter().map(|j| j.bytes).sum::<u64>() as f64);
            let weights = if kind.ends_with("products") || kind == "router" { format!(", {:.3} GB of weights at {:.0} GB/s", bytes / 1e9, bytes / t / 1e9) } else { String::new() };
            println!("  {kind}: {} runs, {:.2} ms{weights}", these.len(), t * 1e3);
        }
        // And each pipeline, the products by their shape, and the delta rule's kernels.
        for p in 0..self.pipes.len() {
            let these: Vec<&Job> = all.iter().filter(|j| j.kernel == p).copied().collect();
            if these.is_empty() || !(self.kinds[p].ends_with("products") || self.kinds[p] == "delta rule") {
                continue;
            }
            let (t, bytes) = (time(&these), these.iter().map(|j| j.bytes).sum::<u64>() as f64);
            println!("    {} {}: {} runs, {:.3} ms, {:.0} GB/s", self.kinds[p], self.labels[p], these.len(), t * 1e3, bytes / t / 1e9);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Fit;

    /// A fit taken a sample at a time, in two parts as a server folds them, is the least squares'
    /// line of all the samples; samples of one x give no slope, and no samples give (0, 0).
    #[test]
    fn a_fit_a_sample_at_a_time_is_the_least_squares_line() {
        let samples: Vec<(f64, f64)> = (0..100).map(|i| (f64::from(i % 13), 2.0 + 3.0 * f64::from(i % 13) + if i % 2 == 0 { 0.01 } else { -0.01 })).collect();
        let mut folded = Fit::default();
        samples[..60].iter().for_each(|&sample| folded.add(sample));
        let (a, b) = folded.line(&samples[60..]);
        let n = samples.len() as f64;
        let (mx, my) = (samples.iter().map(|s| s.0).sum::<f64>() / n, samples.iter().map(|s| s.1).sum::<f64>() / n);
        let sxx: f64 = samples.iter().map(|s| (s.0 - mx) * (s.0 - mx)).sum();
        let sxy: f64 = samples.iter().map(|s| (s.0 - mx) * (s.1 - my)).sum();
        let (b0, a0) = (sxy / sxx, my - sxy / sxx * mx);
        assert!((a - a0).abs() < 1e-9 && (b - b0).abs() < 1e-9, "({a}, {b}) for ({a0}, {b0})");
        assert_eq!(Fit::default().line(&[(5.0, 1.0), (5.0, 2.0)]), (1.5, 0.0));
        assert_eq!(Fit::default().line(&[]), (0.0, 0.0));
    }
}
