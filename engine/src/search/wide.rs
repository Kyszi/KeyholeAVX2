//! The VRAM experts' kernels that read each input once for several rows (kquant_wide.rs) beside kquant_kernels' as
//! built: a layer of the file's experts in VRAM, USED picks a position, for runs of 1 and of 8 positions, every candidate
//! in turn round after round, checked for the bits of the kernel as built and judged against the default (search.rs
//! `judge`), gate and up for each packing of them in the file (`in:KIND`) and down for each of its (`out:KIND`).
//!
//! A way's time is a position's at a run of 1 and at a run of 8, the mean of the two: a step and a run count alike.

use super::bench::{alternation, extreme, floats, pass, read_back, same, Made, Stamps};
use super::model::Model;
use super::{judge, kq_shape, line, Plan, Proposal, Searched, Unit};
use crate::gpu::{bytes, Gpu};
use crate::kquant_kernels as kk;
use crate::kquant_reads as kr;
use crate::kquant_wide::{self as kw, Wide};
use crate::kquants::Kq;
use crate::qwen4_kernels::positions_together;
use wgpu::{BindGroup, Buffer, ComputePipeline};

/// Picks of experts a position.
pub const USED: usize = 8;

/// The longest run timed.
const MOST: usize = 8;

/// Stage 2's shapes of gate and up, and of down.
pub const IN: [&str; 30] = [
    "32x1", "32x1g32", "32x2", "32x4", "32x8", "16x1", "16x2", "16x4", "8x1", "8x2", "8x4", "4x1", "4x2", "4x4", "32x2g128", "32x4g128", "32x4g256", "32x1/gather", "32x2/gather", "32x4/gather", "32x8/gather", "32x4g128/gather", "32x1/pass", "32x2/pass", "32x4/pass", "32x8/pass", "32x4/kept", "32x2/pass/kept",
    "32x4/pass/kept", "32x8/pass/kept",
];
pub const OUT: [&str; 16] = ["16x1", "16x2", "16x4", "16x8", "16x16", "8x2", "8x4", "4x4", "16x4g128", "16x8g128", "16x4/gather", "16x8/gather", "16x8g128/gather", "16x4/pass", "16x8/pass", "16x8g128/pass"];

/// kernels::routed for these picks, weights 1/8 each.
pub fn routed(picks: &[u32]) -> [u8; 112] {
    crate::kernels::routed(picks, &vec![1.0 / USED as f32; picks.len()])
}

/// The numbers 0 to n - 1 in an order of their own for each seed.
pub fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut r = super::bench::Rng::new(seed);
    let mut v: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        v.swap(i, (r.next() % (i as u64 + 1)) as usize);
    }
    v
}

/// A kernel raced: its name in the lines, its shape as its list writes it ("" as built, "fewer" kquant_kernels' with
/// fewer threads a row), the kernel, the rows a workgroup of it takes.
pub struct Candidate {
    pub name: String,
    pub shape: String,
    pub kernel: ComputePipeline,
    pub rows: usize,
}

/// What the search works with, and what it found.
struct Bench<'a, 'p> {
    gpu: &'a Gpu,
    stamps: Stamps<'a>,
    plan: Plan<'p>,
    units: Vec<Unit>,
    kernels: usize,
    not_bits: Vec<String>,
    /// The fastest of each part with the right bits, by the same measure: gate and up's and down's shape ("" as built).
    fastest: Vec<(String, String)>,
}

impl Bench<'_, '_> {
    /// Gate and up (`down` false) or down of a layer of the packings `kinds` that `layers` layers have.
    fn part(&mut self, model: &mut Model, kinds: [Kq; 3], l: usize, layers: usize, down: bool) {
        let gpu = self.gpu;
        let (cols, ff, experts) = (model.cols, model.ff, model.experts);
        let kq = if down { kinds[2] } else { kinds[0] };
        let (part, what) = if down { ("out", "down and the weighted sum") } else { ("in", "gate and up") };
        let key = format!("{part}:{}", kr::name_of(kq));
        if !self.plan.wanted(&key, 0) {
            return;
        }
        let layout = kk::Layout::new(cols, ff, kinds);
        let hot = gpu.weights(&model.layer(kinds, l));
        let constants: Vec<(&'static str, f64)> = layout.constants(cols, ff).to_vec();
        // Runs of 1 and of 8 positions, as many windows of either as the layer's experts fill; the first half untimed.
        let order = shuffled(experts, 5);
        let window = |from: usize, count: usize| gpu.weights(&(0..count).flat_map(|t| routed(&(0..USED).map(|i| order[(from + t * USED + i) % experts] as u32).collect::<Vec<u32>>())).collect::<Vec<u8>>());
        let runs: Vec<(usize, Vec<Buffer>)> = [1, MOST].into_iter().map(|count| (count, (0..experts / USED / count).map(|k| window(k * USED * count, count)).collect())).collect();
        let xins = [gpu.weights(bytes(&floats(MOST * cols, 3))), gpu.weights(bytes(&extreme(MOST * cols, 103)))];
        let (act, mix) = (gpu.storage((MOST * 12 * ff * 4) as u64), gpu.storage((MOST * cols * 4) as u64));
        let acts = [gpu.storage((MOST * 12 * ff * 4) as u64), gpu.weights(bytes(&extreme(MOST * 12 * ff, 104)))];
        let together = positions_together();
        let passes = gpu.wave > 0; // as a load takes a /pass shape (tune::Set::too_large): one subgroup size, its operations on
        let threads = crate::tune::limits(gpu).max_compute_invocations_per_workgroup as usize;
        // The ways: as built, with fewer threads a row, and in shapes of kquant_wide.
        let source_of = |shape: &str| -> Option<(String, usize)> {
            match (shape, down) {
                ("", false) | ("fewer", false) => {
                    let (source, rows) = kk::experts_in_sized(kq, cols, ff, shape == "fewer");
                    Some((if together { kk::together(&source) } else { source }, rows))
                }
                ("", true) | ("fewer", true) => Some(kk::experts_out_sized(kq, ff, shape == "fewer")),
                _ => {
                    let w: Wide = shape.parse().ok()?;
                    let fits = (!w.passes() || passes) && w.group <= threads;
                    match down {
                        false => (fits && kk::fits(cols / 32, w.threads) && ff % w.rows_a_group() == 0).then(|| (kw::experts_in(kq, cols, w, together), w.rows_a_group())),
                        true => (fits && kk::fits(ff / 32, w.threads) && cols % w.rows == 0).then(|| (kw::experts_out(kq, ff, w), w.rows)),
                    }
                }
            }
        };
        let default = kq_shape(self.plan.defaults, part, kr::name_of(kq));
        let given: Vec<String> = self.plan.given.iter().filter_map(|g| g.strip_prefix(&format!("{part}:"))).filter(|g| !g.contains('=')).map(|g| g.to_string()).collect();
        let mut shapes: Vec<String> = match given.is_empty() {
            true => self.plan.ways(&default, |text| kq_shape(text, part, kr::name_of(kq)), || std::iter::once("fewer").chain(if down { &OUT[..] } else { &IN[..] }.iter().copied()).map(String::from).collect()),
            false => given,
        };
        shapes.retain(|s| source_of(s).is_some());
        let names: Vec<String> = std::iter::once(String::new()).chain(shapes).collect();
        let sources: Vec<(String, usize)> = names.iter().map(|s| source_of(s).expect("kept above")).collect();
        let mut made = Made::default();
        let kernels = made.of(gpu, &sources.iter().map(|s| (s.0.clone(), constants.clone(), (0, 0, 0))).collect::<Vec<_>>().iter().collect::<Vec<_>>());
        let all: Vec<Candidate> = names.iter().zip(kernels).zip(&sources).map(|((shape, kernel), s)| Candidate { name: if shape.is_empty() { "as built".into() } else if shape == "fewer" { "0.1.14's, fewer threads".into() } else { shape.clone() }, shape: shape.clone(), kernel, rows: s.1 }).collect();
        let grid = |c: &Candidate, count: usize| if down { ((cols / c.rows) as u32, count as u32, 1) } else { (USED as u32, count as u32, (ff / c.rows) as u32) };
        let bind = |c: &Candidate, r: &Buffer, input: usize| match down {
            false => gpu.bind(&c.kernel, &[r, &hot, &xins[input], &act]),
            true => gpu.bind(&c.kernel, &[r, &hot, &acts[input], &mix]),
        };
        // Down's first input: what gate and up as built leave for the first window of 8.
        if down {
            let (source, rows) = kk::experts_in_sized(kinds[0], cols, ff, false);
            let gate_up = made.of(gpu, &[&(if together { kk::together(&source) } else { source }, constants.clone(), (0, 0, 0))]).remove(0);
            let b = gpu.bind(&gate_up, &[&runs[1].1[0], &hot, &xins[0], &acts[0]]);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            pass(&mut enc, &[(&gate_up, &b, (USED as u32, MOST as u32, (ff / rows) as u32))]);
            gpu.queue.submit([enc.finish()]);
        }
        let (out, words) = if down { (&mix, cols) } else { (&act, 12 * ff) };
        // What candidate `c` leaves for the first window of a run of `count` and an input, what it writes zeroed first.
        let left = |c: usize, count: usize, input: usize| {
            let r = &runs.iter().find(|r| r.0 == count).expect("a run of these").1[0];
            let b = bind(&all[c], r, input);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.clear_buffer(out, 0, None);
            gpu.queue.submit([enc.finish()]);
            read_back(gpu, &[(&all[c].kernel, &b, grid(&all[c], count))], out, count * words)
        };
        let want = left(0, MOST, 0);
        let mut right: Vec<bool> = (0..all.len()).map(|c| c == 0 || same(&left(c, MOST, 0), &want)).collect();
        // Each alone for either length of run: us a layer, at the median and the best.
        let rounds = self.plan.rounds;
        let stamps = self.stamps.pool;
        let time = |set: &[usize]| -> Vec<[(f64, f64); 2]> {
            let mut got = vec![[(0.0, 0.0); 2]; set.len()];
            for (i, (count, windows)) in runs.iter().enumerate() {
                let binds: Vec<Vec<BindGroup>> = set.iter().map(|&c| windows.iter().map(|r| bind(&all[c], r, 0)).collect()).collect();
                let run = |j: usize, range: std::ops::Range<usize>| range.map(|k| (&all[set[j]].kernel, &binds[j][k], grid(&all[set[j]], *count))).collect::<Vec<_>>();
                let half = windows.len() / 2;
                let t = alternation(gpu, stamps, rounds, set.len(), |enc, j| pass(enc, &run(j, 0..half)), |enc, j| pass(enc, &run(j, half..windows.len())));
                let per = (windows.len() - half) as f64 / 1e6;
                (0..set.len()).for_each(|j| got[j][i] = (t[j].0 / per, t[j].1 / per));
            }
            got
        };
        let mean = |t: &[(f64, f64); 2]| (t[0].0 + t[1].0 / MOST as f64) / 2.0;
        let t = time(&(0..all.len()).collect::<Vec<_>>());
        let mut us: Vec<f64> = t.iter().map(mean).collect();
        let d = names.iter().position(|s| !s.is_empty() && *s == default).unwrap_or(0);
        let mut again = |set: &[usize]| time(set).iter().map(mean).collect();
        let mut bits = |c: usize| [1, MOST].iter().all(|&count| (0..2).all(|input| same(&left(c, count, input), &left(0, count, input))));
        let (mut sure, default_right) = judge(&mut us, &mut right, d, false, &mut again, &mut bits);
        // `fewer` is a switch of every packing at once, not an entry of one: timed, never proposed.
        names.iter().zip(sure.iter_mut()).filter(|(s, _)| *s == "fewer").for_each(|(_, sure)| *sure = false);
        let entry = |c: usize| format!("{key}={}", if names[c].is_empty() { "built" } else { &names[c] });
        self.not_bits.extend((1..names.len()).filter(|&c| !right[c] && c != d).map(entry));
        if !default_right {
            self.not_bits.push(format!("{} (the default)", entry(d)));
        }
        if self.plan.every {
            (self.plan.say)(format!("{what:<44} {:>16} {:>18}", "1 position", "8 positions"));
            for (c, cand) in all.iter().enumerate() {
                let mark = if c == d && c > 0 { "   the default" } else { "" };
                (self.plan.say)(format!("  {:<42} {:>8.1} {:>7.1} {:>10.1} {:>7.1}{}{}{mark}", cand.name, t[c][0].0, t[c][0].1, t[c][1].0, t[c][1].1, if right[c] { "" } else { "   NOT THE BITS" }, if sure[c] { "   a clear win" } else { "" }));
            }
        }
        let fastest = (0..names.len()).filter(|&c| right[c] && names[c] != "fewer").min_by(|&a, &b| us[a].total_cmp(&us[b])).unwrap_or(0);
        self.fastest.push((key.clone(), names[fastest].clone()));
        let unit = Unit { kernel: key, length: 0, shapes: names, us, right, sure, default: d, weight: layers as f64 };
        (self.plan.say)(line(what, None, &unit, false));
        (self.plan.done)();
        self.kernels += made.count;
        self.units.push(unit);
    }
}

/// The packings of gate and up, and of down, in the file, each with the layer of the most layers that have it: (kinds,
/// a layer, the layers that have it).
fn parts(model: &Model, down: bool) -> Vec<([Kq; 3], usize, usize)> {
    let mut by: Vec<([Kq; 3], usize, usize, usize)> = vec![]; // and the layers of the packings chosen
    for (kinds, layers) in &model.groups {
        let kq = |k: &[Kq; 3]| if down { k[2] } else { k[0] };
        match by.iter_mut().find(|b| kq(&b.0) == kq(kinds)) {
            Some(b) if layers.len() > b.3 => *b = (*kinds, layers[0], b.2 + layers.len(), layers.len()),
            Some(b) => b.2 += layers.len(),
            None => by.push((*kinds, layers[0], layers.len(), layers.len())),
        }
    }
    by.into_iter().map(|b| (b.0, b.1, b.2)).collect()
}

/// The kernels the search races, by name (and length 0), from the file's header.
pub fn units(model: &Model) -> Vec<(String, usize)> {
    let mut all: Vec<(String, usize)> = parts(model, false).iter().map(|p| (format!("in:{}", kr::name_of(p.0[0])), 0)).collect();
    all.extend(parts(model, true).iter().map(|p| (format!("out:{}", kr::name_of(p.0[2])), 0)));
    all
}

/// Races the VRAM experts' kernels of the model as `plan` asks (search.rs), and settles what they found (`settle`).
pub fn search(gpu: &Gpu, model: &mut Model, plan: Plan) -> Searched {
    search_with(gpu, model, plan).0
}

/// `search`, and the fastest shape of each part with the right bits, by name ("in:iq4xs", "" as built): what
/// `kbench kqwide` writes as KEYHOLE_KQ_SHAPE.
pub fn search_with(gpu: &Gpu, model: &mut Model, plan: Plan) -> (Searched, Vec<(String, String)>) {
    let mut b = Bench { gpu, stamps: Stamps::new(gpu, 2), plan, units: vec![], kernels: 0, not_bits: vec![], fastest: vec![] };
    for down in [false, true] {
        for (kinds, l, layers) in parts(model, down) {
            b.part(model, kinds, l, layers, down);
        }
    }
    let proposals = settle(&b.units, None);
    (Searched { units: b.units, proposals, kernels: b.kernels, not_bits: b.not_bits, notes: vec![] }, b.fastest)
}

/// The proposals for the kernels raced (of `only`'s alone, where it is given): each one's fastest clear win over its
/// default (search.rs `judge`), "built" where that is the kernel as built.
pub fn settle(units: &[Unit], only: Option<&[(String, usize)]>) -> Vec<Proposal> {
    let all: f64 = units.iter().map(|u| u.share()).sum();
    let mut proposals = vec![];
    for u in units.iter().filter(|u| only.is_none_or(|only| only.iter().any(|o| o.0 == u.kernel))) {
        let best = (0..u.shapes.len()).filter(|&w| u.sure[w] && u.right[w]).min_by(|&a, &b| u.us[a].total_cmp(&u.us[b]));
        if let Some(w) = best {
            let shape = if w == 0 { "built".to_string() } else { u.shapes[w].clone() };
            proposals.push(Proposal { part: super::Part::Kq, entry: format!("{}={shape}", u.kernel), default_us: u.weight * u.us[u.default], us: u.weight * u.us[w], share: u.share() / all });
        }
    }
    proposals
}
