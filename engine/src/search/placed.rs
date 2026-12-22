//! The placed kernels' shapes (mma/placed.rs): a long piece's fixed products on AMD's matrix units, in the shape a load
//! takes for each without a tune (`placed::shape_for`, the rule's) and in the others `kbench mma placed` times, for the
//! products a load gives the units (qwen4::shape::runs) by kind: their packing, row length and class of rows
//! (`placed::key`). Each kind is timed on its product of the most multiply-adds, with made-up weights and inputs (a
//! shape's time does not depend on them): every shape checked for the bits of the rule's, timed in alternation over
//! pieces of COUNTS, and judged against the default (search.rs `judge`). Only where the card's units take the placed
//! kernels (crate::mma::way).
//!
//! A long piece's fixed products are about three quarters of its GPU work in the verdict's long rounds on the reference
//! PC (some 6.4 us a position a layer of 40 at pieces of 677, `kbench mma read`, of 0.333 ms a position of a long piece's
//! work in the verdict), and those the units keep where the shader takes the others in f32 (mma::floats) about a quarter
//! (1.7 of 4.7 us, `kbench mma forms`); so shapes that save less than GAIN / `fixed` of their time cannot save the
//! verdict's 2% of a long piece: `settle` proposes none of them then, and the session has no long rounds (tune/verdict.rs).

use super::bench::{alternation, extreme, pass, read_back, same, Stamps};
use super::{judge, line, Plan, Proposal, Searched, Unit};
use crate::gpu::{bytes, Gpu};
use crate::mma::placed::{self, Class};
use crate::mma::{check, Codes, Shape};
use crate::qwen4::shape::Run;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

/// The lengths of piece each shape is timed at, together: a long read's pieces, of 512 positions and more, up to 2,048.
pub const COUNTS: [usize; 3] = [512, 1024, 2048];

/// A length of piece of no whole number of any shape's positions, where the bits are checked again.
const ODD: usize = 777;

/// The shapes tried beside the rule's: those `kbench mma placed` times.
pub const SHAPES: [Shape; 5] = [
    Shape { rt: 64, pt: 32, tr: 2, tp: 2 },
    Shape { rt: 128, pt: 32, tr: 2, tp: 2 },
    Shape { rt: 64, pt: 16, tr: 2, tp: 1 },
    Shape { rt: 64, pt: 64, tr: 2, tp: 2 },
    Shape { rt: 128, pt: 64, tr: 2, tp: 2 },
];

/// The share of a long piece's GPU work in the verdict that the units' products take (module documentation).
fn fixed() -> f64 {
    if crate::mma::way().floats { 0.25 } else { 0.75 }
}

/// A kind of product (`placed::key`): its packing, row length and class of rows; the rows of its product of the most
/// multiply-adds, which is timed; and its weight, how many of those products' multiply-adds a position's products of the
/// kind come to.
struct Kind {
    codes: Codes,
    cols: usize,
    class: Class,
    rows: usize,
    weight: f64,
}

impl Kind {
    fn key(&self) -> String {
        placed::key(self.codes, self.cols as u32, self.class)
    }
}

/// The kinds of the products `runs`.
fn kinds(runs: &[Run]) -> Vec<Kind> {
    let mut all: Vec<(Kind, usize)> = vec![]; // and the multiply-adds a position of its product timed
    for r in runs {
        let class = Class::of(r.rows as u32);
        let macs = r.rows * r.cols * r.times;
        match all.iter_mut().find(|k| (k.0.codes, k.0.cols, k.0.class) == (r.codes, r.cols, class)) {
            Some(k) => {
                k.0.weight += macs as f64;
                if macs > k.1 {
                    (k.0.rows, k.1) = (r.rows, macs);
                }
            }
            None => all.push((Kind { codes: r.codes, cols: r.cols, class, rows: r.rows, weight: macs as f64 }, macs)),
        }
    }
    all.into_iter()
        .map(|(mut k, _)| {
            k.weight /= (k.rows * k.cols) as f64;
            k
        })
        .collect()
}

/// The kinds the search races, by name (and length 0): those of the products a load gives the units, where the card's
/// units take the placed kernels.
pub fn units(runs: &[Run]) -> Vec<(String, usize)> {
    match crate::mma::way().placed {
        true => kinds(runs).iter().map(|k| (k.key(), 0)).collect(),
        false => vec![],
    }
}

/// `words`, each a SPIR-V kernel of the products' bindings (a uniform, w, x, y), compiled several at a time.
fn compiled(gpu: &Gpu, words: &[Vec<u32>]) -> Vec<ComputePipeline> {
    let next = AtomicUsize::new(0);
    let made: Vec<OnceLock<ComputePipeline>> = words.iter().map(|_| Default::default()).collect();
    std::thread::scope(|scope| {
        for _ in 0..super::bench::at_once().min(words.len().max(1)) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(w) = words.get(i) else { break };
                let _ = made[i].set(gpu.spirv_kernel(w, &[true, false, false, false]));
            });
        }
    });
    made.into_iter().map(|m| m.into_inner().expect("compiled")).collect()
}

/// What the search works with, and what it found.
struct Bench<'a, 'p> {
    gpu: &'a Gpu,
    stamps: Stamps<'a>,
    plan: Plan<'p>,
    units: Vec<Unit>,
    kernels: usize,
    not_bits: Vec<String>,
}

impl Bench<'_, '_> {
    /// One kind's race: the rule's shape (as built), the default's, the known families' and SHAPES, those the card runs.
    fn kind(&mut self, kind: &Kind) {
        let key = kind.key();
        if !self.plan.wanted(&key, 0) {
            return;
        }
        let gpu = self.gpu;
        let (codes, rows, cols) = (kind.codes, kind.rows, kind.cols);
        let blocks = (cols / 32) as u32;
        let limits = crate::tune::limits(gpu);
        let runs_on = |sh: &Shape| placed::fits(*sh, blocks, codes, false).is_ok() && sh.threads(crate::mma::AMD) <= limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) && placed::lds_bytes(*sh, codes, false) <= limits.max_compute_workgroup_storage_size;
        let named = |text: &str| text.parse::<placed::Asked>().ok().and_then(|a| a.of(codes, rows as u32, cols as u32));
        let built = placed::shape_for(codes, rows as u32, blocks);
        let default = named(self.plan.defaults).filter(runs_on).unwrap_or(built);
        let mut shapes: Vec<Shape> = vec![built, default];
        shapes.extend(self.plan.known.iter().filter_map(|k| named(k)));
        shapes.extend(SHAPES);
        let mut seen: Vec<Shape> = vec![];
        shapes.retain(|s| runs_on(s) && !seen.contains(s) && {
            seen.push(*s);
            true
        });
        let d = shapes.iter().position(|s| *s == default).unwrap_or(0);
        let kernels = compiled(gpu, &shapes.iter().map(|&sh| placed::product(rows as u32, blocks, sh, codes, rows as u32, 0, false)).collect::<Vec<_>>());
        self.kernels += kernels.len();
        // Made-up weights and inputs, random and extreme, and a uniform for each length of piece.
        let most = COUNTS[2];
        let w = gpu.weights(&check::random(codes, rows, cols, 7 + rows as u64, false).iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        let xs = [gpu.weights(bytes(&check::inputs(most, cols, 8))), gpu.weights(bytes(&extreme(most * cols, 9)))];
        let y = gpu.storage((most * rows * 4) as u64);
        let lengths: Vec<usize> = COUNTS.iter().copied().chain([ODD]).collect();
        let params: Vec<Buffer> = lengths
            .iter()
            .map(|&n| {
                let b = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&b, 0, &crate::qwen4_kernels::pos(0, n));
                b
            })
            .collect();
        let at = |n: usize| lengths.iter().position(|&l| l == n).expect("a length of these");
        let binds: Vec<Vec<[BindGroup; 2]>> = kernels.iter().map(|k| params.iter().map(|p| [0, 1].map(|i| gpu.bind(k, &[p, &w, &xs[i], &y]))).collect()).collect();
        let step = |c: usize, n: usize, input: usize| {
            let g = shapes[c].grid(rows, n);
            (&kernels[c], &binds[c][at(n)][input], (g[0], g[1], g[2]))
        };
        // What way `c` writes for a piece of `n` and an input, what it writes zeroed first.
        let written = |c: usize, n: usize, input: usize| {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.clear_buffer(&y, 0, None);
            gpu.queue.submit([enc.finish()]);
            read_back(gpu, &[step(c, n, input)], &y, n * rows)
        };
        let want = written(0, COUNTS[0], 0);
        let mut right: Vec<bool> = (0..shapes.len()).map(|c| c == 0 || same(&written(c, COUNTS[0], 0), &want)).collect();
        // A way's pieces of COUNTS in turn with the others', round after round: us a position of them all.
        let (rounds, stamps) = (self.plan.rounds, self.stamps.pool);
        let positions: usize = COUNTS.iter().sum();
        let time = |set: &[usize]| -> Vec<f64> {
            let t = alternation(gpu, stamps, rounds, set.len(), |enc, j| pass(enc, &[step(set[j], COUNTS[0], 0)]), |enc, j| pass(enc, &COUNTS.map(|n| step(set[j], n, 0))));
            t.iter().map(|t| t.0 * 1e6 / positions as f64).collect()
        };
        let mut us = time(&(0..shapes.len()).collect::<Vec<_>>());
        let mut again = |set: &[usize]| time(set);
        let mut bits = |c: usize| [(COUNTS[0], 1), (ODD, 0), (ODD, 1), (COUNTS[2], 0)].iter().all(|&(n, input)| same(&written(c, n, input), &written(0, n, input)));
        let (sure, default_right) = judge(&mut us, &mut right, d, false, &mut again, &mut bits);
        let names: Vec<String> = shapes.iter().enumerate().map(|(c, &sh)| if c == 0 { String::new() } else { placed::written(sh) }).collect();
        let entry = |c: usize| format!("{key}={}", placed::written(shapes[c]));
        self.not_bits.extend((1..names.len()).filter(|&c| !right[c] && c != d).map(entry));
        if !default_right {
            self.not_bits.push(format!("{} (the default)", entry(d)));
        }
        let unit = Unit { kernel: key.clone(), length: 0, shapes: names, us, right, sure, default: d, weight: kind.weight };
        (self.plan.say)(line(&format!("{key} ({rows} rows)"), None, &unit, false).replace(" as built", &format!(" as built ({})", placed::written(built))));
        (self.plan.done)();
        self.units.push(unit);
    }
}

/// Races the placed kernels' shapes of the products `runs` as `plan` asks (search.rs), and settles what they found
/// (`settle`), with the line of what it left out, where it did.
pub fn search(gpu: &Gpu, runs: &[Run], plan: Plan) -> Searched {
    let mut b = Bench { gpu, stamps: Stamps::new(gpu, 2), plan, units: vec![], kernels: 0, not_bits: vec![] };
    if crate::mma::way().placed {
        for kind in kinds(runs) {
            b.kind(&kind);
        }
    }
    let (proposals, left) = settled(&b.units, None, fixed());
    Searched { units: b.units, proposals, kernels: b.kernels, not_bits: b.not_bits, notes: left.into_iter().collect() }
}

/// The proposals for the kinds raced (of `only`'s alone, where it is given): each one's fastest clear win over its
/// default (search.rs `judge`); none where together they save less than GAIN / `fixed` of the placed kernels' time
/// (module documentation), and then the line that says so.
fn settled(units: &[Unit], only: Option<&[(String, usize)]>, fixed: f64) -> (Vec<Proposal>, Option<String>) {
    let all: f64 = units.iter().map(|u| u.share()).sum();
    let mut proposals = vec![];
    for u in units.iter().filter(|u| only.is_none_or(|only| only.iter().any(|o| o.0 == u.kernel))) {
        // The rule's shape (way 0) is what a list without an entry gives: no entry of its own.
        let best = (1..u.shapes.len()).filter(|&w| w != u.default && u.sure[w] && u.right[w]).min_by(|&a, &b| u.us[a].total_cmp(&u.us[b]));
        if let Some(w) = best {
            proposals.push(Proposal { part: super::Part::Placed, entry: format!("{}={}", u.kernel, u.shapes[w]), default_us: u.weight * u.us[u.default], us: u.weight * u.us[w], share: u.share() / all });
        }
    }
    let saved = proposals.iter().map(|p| p.default_us - p.us).sum::<f64>() / all.max(f64::MIN_POSITIVE);
    let least = crate::tune::verdict::GAIN / fixed;
    if !proposals.is_empty() && saved < least {
        let left: Vec<&str> = proposals.iter().map(|p| p.entry.as_str()).collect();
        let line = format!("the placed kernels' shapes found save {:.1}% of their time, short of the {:.1}% that 2% of a long piece takes: not proposed ({})", 1e2 * saved, 1e2 * least, left.join(" "));
        return (vec![], Some(line));
    }
    (proposals, None)
}

/// `settled`'s proposals.
pub fn settle(units: &[Unit], only: Option<&[(String, usize)]>) -> Vec<Proposal> {
    settled(units, only, fixed()).0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kinds of a load's products: by packing, row length and class of rows, each timed on its product of the most
    /// multiply-adds and weighed by all of theirs; and the proposals that save too little of the placed kernels' time
    /// left out together.
    #[test]
    fn the_kinds_of_a_load_s_products() {
        let run = |codes: Codes, rows: usize, cols: usize, times: usize| Run { codes, rows, cols, times };
        let k = kinds(&[run(Codes::Q8, 260, 8192, 80), run(Codes::Q8, 256, 8192, 1), run(Codes::Q8, 1024, 2048, 40), run(Codes::Q8, 9216, 2048, 10), run(Codes::Q8, 10240, 2048, 1)]);
        let said: Vec<(String, usize, f64)> = k.iter().map(|k| (k.key(), k.rows, (k.weight * 1000.0).round() / 1000.0)).collect();
        assert_eq!(said, [("q8@8192:few".to_string(), 260, 80.985), ("q8@2048:mid".into(), 1024, 40.0), ("q8@2048:tall".into(), 9216, 11.111)]);
        let unit = |kernel: &str, us: [f64; 2], weight: f64| Unit { kernel: kernel.into(), length: 0, shapes: vec![String::new(), "64x16x2x1".into()], us: us.to_vec(), right: vec![true; 2], sure: vec![false, us[1] < us[0]], default: 0, weight };
        // 10% of a kind of half the time: 5% of all, kept; 3% of a kind of a tenth: 0.3%, left out with its line.
        let (kept, none) = settled(&[unit("q8@8192:few", [1.0, 0.9], 1.0), unit("q8@2048:mid", [1.0, 1.0], 1.0)], None, 0.75);
        assert!(kept.len() == 1 && kept[0].entry == "q8@8192:few=64x16x2x1" && none.is_none());
        let (left, line) = settled(&[unit("q8@8192:few", [1.0, 0.97], 1.0), unit("q8@2048:mid", [1.0, 1.0], 9.0)], None, 0.75);
        assert!(left.is_empty() && line.is_some_and(|l| l.contains("save 0.3% of their time") && l.contains("(q8@8192:few=64x16x2x1)")));
    }
}
