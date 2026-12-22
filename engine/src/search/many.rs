//! The experts by expert in kquant_many's kernels (kquant_many.rs) in other shapes than the default's: gate's and up's
//! kernel, and down's, each on a layer of the file's experts in VRAM, USED picks a position at random among them, for
//! pieces of COUNTS (search/reads.rs's), every shape checked for the bits of the default's and timed round after round in
//! turn, and judged against the default (search.rs `judge`). Only where the defaults take these kernels
//! (kquant_many::of_card: AMD's cards); a shape is proposed for gate and up (`gate=SHAPE`) or for down (`down=SHAPE`). A
//! long piece runs the shape without its copy for columns of few pairs, as in a load (kquant_many::LONG).
//!
//! A way's time is a pair's, of the pieces' weighted by SHARES (search/reads.rs: a session's read positions are mostly
//! in pieces of 300 and fewer). A shape more than LONGER slower than the default's in the longest piece is never
//! proposed, whatever it gains in the shorter: a long read, in pieces of 1,024 positions and more, would lose by it.

use super::bench::{extreme, floats, median, pass, read_back, same, Made, Stamps};
use super::model::Model;
use super::reads::{COUNTS, SHARES};
use super::{judge, line, Plan, Proposal, Searched, Unit};
use crate::gpu::{bytes, Gpu};
use crate::kquant_kernels as kk;
use crate::kquant_many::{self as km, Many};
use crate::kquants::Kq;
use wgpu::{BindGroup, Buffer, ComputePipeline};

/// Picks of experts a position.
const USED: usize = 8;

/// The pieces a shape's bits are checked at again, of odd lengths.
const ODD: [usize; 2] = [21, 299];

/// How much slower than the default's a shape may be in the longest piece timed and still be proposed.
pub const LONGER: f64 = 0.01;

/// The shapes tried beside the default's: pairs a column, rows a thread, threads a workgroup, parts of a row's sums and
/// the pairs of the kernel's copy for columns of few, about AMD's (16x1x512/w8/alt3), as `kbench xmany` timed them on an
/// RX 7900 GRE.
pub const SHAPES: [&str; 7] = ["16x1x512/w8/alt3", "16x1x256/w4/alt3", "8x1x512/w8", "8x1x512/w8/alt3", "16x1x1024/w8/alt3", "32x1x512/w8/alt3", "16x1x512/w8/alt8"];

/// The parts the search races, of the defaults' experts by expert `defaults` (kquant_many::Asked's list): gate (and up)
/// and down, where it names their shapes.
pub fn units(defaults: &str) -> Vec<(String, usize)> {
    let asked: km::Asked = defaults.parse().unwrap_or_default();
    [("gate", asked.gate), ("down", asked.down)].into_iter().filter(|p| p.1.is_some() && asked.shapes().is_some()).map(|p| (p.0.to_string(), 0)).collect()
}

/// A layer of the experts of one packing in VRAM.
struct Layer {
    kinds: [Kq; 3],
    hot: Buffer,
    gate: usize, // a matrix of gate's vec4 in an expert (kquant_kernels::Layout)
    expert: usize,
}

/// A shape's kernels on a layer, a short piece's and a long one's (`Many::whole`), and their bindings and grid for each
/// length of piece and input.
struct Way {
    kernels: [ComputePipeline; 2],
    binds: Vec<[BindGroup; 2]>,
    grids: Vec<(u32, u32, u32)>,
}

/// Which of a way's kernels a piece of `count` positions runs.
fn which(count: usize) -> usize {
    (count >= km::LONG) as usize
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
    /// Gate's and up's kernel (`down` false) or down's, of the shapes `defaults` names.
    fn part(&mut self, model: &mut Model, layers: &[Layer], down: bool) {
        let gpu = self.gpu;
        let name = if down { "down" } else { "gate" };
        let asked: km::Asked = self.plan.defaults.parse().unwrap_or_default();
        let Some(default) = (if down { asked.down } else { asked.gate }) else { return };
        if !self.plan.wanted(name, 0) {
            return;
        }
        let limits = crate::tune::limits(gpu);
        let (cols, ff, count_of) = (model.cols, model.ff, model.experts);
        // Rows, row length and where the matrix is in an expert, of a layer of the packings `kinds`.
        let of = |l: &Layer| if down { (l.kinds[2], cols, ff, 2 * l.gate) } else { (l.kinds[1], ff, cols, 0) };
        let main = &layers[0];
        let (kq, rows, inputs, _) = of(main);
        let fits = |s: &Many| s.runs_on(&limits) && rows % s.rows_a_group() == 0;
        let known = |text: &str| text.parse::<km::Asked>().ok().and_then(|a| if down { a.down } else { a.gate });
        let mut shapes: Vec<Many> = vec![default];
        shapes.extend(self.plan.known.iter().filter_map(|k| known(k)));
        shapes.extend(SHAPES.iter().filter_map(|s| s.parse::<Many>().ok()));
        let mut seen: Vec<Many> = vec![];
        shapes.retain(|s| fits(s) && !seen.contains(s) && {
            seen.push(*s);
            true
        });
        // Picks at random among the layer's experts, a piece's pairs by expert, and its columns of a shape's pairs.
        let mut r = super::bench::Rng::new(17);
        let most = COUNTS[3];
        let picks: Vec<Vec<usize>> = (0..most)
            .map(|_| {
                let mut p: Vec<usize> = vec![];
                while p.len() < USED {
                    let e = (r.next() % count_of as u64) as usize;
                    if !p.contains(&e) {
                        p.push(e);
                    }
                }
                p
            })
            .collect();
        let lengths: Vec<usize> = COUNTS.iter().chain(&ODD).copied().collect();
        let pieces: Vec<(Vec<usize>, Vec<u32>)> = lengths
            .iter()
            .map(|&count| {
                let (mut starts, mut xrow) = (vec![], vec![]);
                for e in 0..count_of {
                    starts.push(xrow.len());
                    xrow.extend((0..count).filter(|&t| picks[t].contains(&e)).map(|t| t as u32));
                }
                starts.push(xrow.len());
                (starts, xrow)
            })
            .collect();
        let at = |count: usize| lengths.iter().position(|&l| l == count).expect("a length of these");
        let words = |v: &[u32]| gpu.weights(&v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        let pairs = |count: usize| pieces[at(count)].1.len();
        let xrows: Vec<Buffer> = pieces.iter().map(|p| words(&p.1)).collect();
        let own = words(&(0..pairs(most) as u32).collect::<Vec<u32>>());
        let xs = [gpu.weights(bytes(&floats(most * cols, 5))), gpu.weights(bytes(&extreme(most * cols, 105)))];
        let acts = [gpu.weights(bytes(&floats(pairs(most) * ff, 6))), gpu.weights(bytes(&extreme(pairs(most) * ff, 106)))];
        let out = gpu.storage((pairs(most) * cols.max(ff) * 4) as u64);
        let columns = |count: usize, column: usize, expert: usize| -> (Buffer, u32) {
            let starts = &pieces[at(count)].0;
            let c: Vec<u32> = (0..count_of).flat_map(|e| (starts[e]..starts[e + 1]).step_by(column).flat_map(move |first| [(e * expert) as u32, first as u32, (starts[e + 1] - first).min(column) as u32, 0])).collect();
            (words(&c), (c.len() / 4) as u32)
        };
        // A way's kernel on a layer, and its bindings and grid for each length of piece and input.
        let way = |l: &Layer, s: &Many, made: &mut Made| -> Way {
            let (kq, rows, inputs, matrix) = of(l);
            let kernels = [*s, s.whole()].map(|s| {
                let constants: Vec<(&'static str, f64)> = vec![("ROWS", rows as f64), ("BLOCKS", (inputs / 256) as f64), ("AT", matrix as f64)];
                made.of(gpu, &[&(km::kernel(kq, inputs, s), constants, (0, 0, 0))]).remove(0)
            });
            let [y, z] = km::tiles(*s, rows);
            let (mut binds, mut grids) = (vec![], vec![]);
            for (i, &count) in lengths.iter().enumerate() {
                let (span, n) = columns(count, s.pairs, l.expert);
                binds.push([0, 1].map(|input| gpu.bind(&kernels[which(count)], &[&span, &l.hot, if down { &acts[input] } else { &xs[input] }, &out, if down { &own } else { &xrows[i] }])));
                grids.push((n, y, z));
            }
            Way { kernels, binds, grids }
        };
        let mut made = Made::default();
        let all: Vec<Way> = shapes.iter().map(|s| way(main, s, &mut made)).collect();
        let step = |c: usize, count: usize, input: usize| (&all[c].kernels[which(count)], &all[c].binds[at(count)][input], all[c].grids[at(count)]);
        let written = |w: &Way, count: usize, input: usize, rows: usize| {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.clear_buffer(&out, 0, None);
            gpu.queue.submit([enc.finish()]);
            read_back(gpu, &[(&w.kernels[which(count)], &w.binds[at(count)][input], w.grids[at(count)])], &out, pairs(count) * rows)
        };
        let want = written(&all[0], COUNTS[1], 0, rows);
        let mut right: Vec<bool> = (0..all.len()).map(|c| c == 0 || same(&written(&all[c], COUNTS[1], 0, rows), &want)).collect();
        // Every way in turn, round after round: the shortest piece untimed (the card at its clock), then each of COUNTS.
        let stamps = self.stamps.pool;
        let rounds = self.plan.rounds;
        let time = |set: &[usize]| -> Vec<[f64; 4]> {
            let mut t = vec![[vec![], vec![], vec![], vec![]]; set.len()];
            for _ in 0..rounds.max(1) {
                for (i, &c) in set.iter().enumerate() {
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    pass(&mut enc, &[step(c, COUNTS[0], 0)]);
                    gpu.stamp(&mut enc, stamps, 0, Some(5));
                    for n in 0..4 {
                        pass(&mut enc, &[step(c, COUNTS[n], 0)]);
                        gpu.stamp(&mut enc, stamps, n as u32 + 1, None);
                    }
                    gpu.queue.submit([enc.finish()]);
                    gpu.wait();
                    let s = gpu.stamped(stamps, 5);
                    (0..4).for_each(|n| t[i][n].push((s[n + 1] - s[n]) as f64 / 1e9));
                }
            }
            t.iter().map(|t| [0, 1, 2, 3].map(|n| median(&t[n]) * 1e6 / pairs(COUNTS[n]) as f64)).collect()
        };
        let weighted = |t: &[f64; 4]| (0..4).map(|n| SHARES[n] * t[n]).sum::<f64>();
        let first = time(&(0..all.len()).collect::<Vec<_>>());
        let mut us: Vec<f64> = first.iter().map(weighted).collect();
        let mut again = |set: &[usize]| time(set).iter().map(weighted).collect();
        // The bits at odd lengths, in a long piece and on extreme inputs, and on the file's other packings of this part.
        let others = std::cell::Cell::new(0);
        let mut bits = |c: usize| -> bool {
            if !ODD.iter().chain(&[COUNTS[1], COUNTS[3]]).all(|&n| (0..2).all(|input| same(&written(&all[c], n, input, rows), &written(&all[0], n, input, rows)))) {
                return false;
            }
            for l in &layers[1..] {
                let (_, rows, _, _) = of(l);
                if rows % shapes[c].rows_a_group() != 0 {
                    return false;
                }
                let mut made = Made::default();
                let (a, b) = (way(l, &shapes[0], &mut made), way(l, &shapes[c], &mut made));
                others.set(others.get() + 1);
                if !ODD.iter().chain(&[COUNTS[3]]).all(|&n| (0..2).all(|input| same(&written(&b, n, input, rows), &written(&a, n, input, rows)))) {
                    return false;
                }
            }
            true
        };
        let (mut sure, default_right) = judge(&mut us, &mut right, 0, false, &mut again, &mut bits);
        // Not one that a long read would lose by (LONGER).
        let longer: Vec<usize> = (1..all.len()).filter(|&c| sure[c] && first[c][3] > (1.0 + LONGER) * first[0][3]).collect();
        longer.iter().for_each(|&c| sure[c] = false);
        if !longer.is_empty() {
            let said: Vec<String> = longer.iter().map(|&c| format!("{} {:.3} us a pair for {:.3}", shapes[c], first[c][3], first[0][3])).collect();
            (self.plan.say)(format!("  {name}: faster in a session's pieces but slower in pieces of {}, not proposed: {}", COUNTS[3], said.join(", ")));
        }
        if others.get() > 0 {
            (self.plan.say)(format!("  {name}: the bits also checked on the file's other packings, {} shapes and packings, each at pieces of {ODD:?} and {}", others.get(), COUNTS[3]));
        }
        let names: Vec<String> = shapes.iter().enumerate().map(|(c, s)| if c == 0 { String::new() } else { s.to_string() }).collect();
        let entry = |c: usize| format!("{name}={}", shapes[c]);
        self.not_bits.extend((1..names.len()).filter(|&c| !right[c]).map(entry));
        if !default_right {
            self.not_bits.push(format!("{} (the default)", entry(0)));
        }
        let weight = model.layers() as f64 * if down { 1.0 } else { 2.0 };
        let unit = Unit { kernel: name.into(), length: 0, shapes: names, us, right, sure, default: 0, weight };
        let what = format!("{name}: kquant_many in {} ({rows} x {inputs})", kq.name());
        (self.plan.say)(line(&what, None, &unit, false).replace(" as built", &format!(" at the default ({default})")));
        (self.plan.done)();
        self.kernels += made.count;
        self.units.push(unit);
    }
}

/// Races the experts by expert's shapes of the model as `plan` asks (search.rs), where its defaults (`Plan::defaults`,
/// kquant_many::Asked's list) take kquant_many's kernels, and settles what they found (`settle`).
pub fn search(gpu: &Gpu, model: &mut Model, plan: Plan) -> Searched {
    let mut b = Bench { gpu, stamps: Stamps::new(gpu, 5), plan, units: vec![], kernels: 0, not_bits: vec![] };
    if !units(b.plan.defaults).is_empty() && (b.plan.wanted("gate", 0) || b.plan.wanted("down", 0)) {
        // A layer of each packing the file has, the one of the most layers first: the race on it, the bits on all.
        let (cols, ff) = (model.cols, model.ff);
        let mut groups = model.groups.clone();
        groups.sort_by_key(|g| std::cmp::Reverse(g.1.len()));
        let layers: Vec<Layer> = groups
            .iter()
            .map(|(kinds, ls)| {
                let layout = kk::Layout::new(cols, ff, *kinds);
                Layer { kinds: *kinds, hot: gpu.weights(&model.layer(*kinds, ls[0])), gate: layout.gate, expert: layout.expert }
            })
            .collect();
        for down in [false, true] {
            // The other packings of this part only (`of` in `part`): gate's and up's, or down's.
            let part: Vec<Layer> = layers.iter().enumerate().filter(|(i, l)| *i == 0 || layers[..*i].iter().all(|o| if down { o.kinds[2] != l.kinds[2] } else { o.kinds[1] != l.kinds[1] })).map(|(_, l)| Layer { kinds: l.kinds, hot: l.hot.clone(), gate: l.gate, expert: l.expert }).collect();
            b.part(model, &part, down);
        }
    }
    let proposals = settle(&b.units, None);
    Searched { units: b.units, proposals, kernels: b.kernels, not_bits: b.not_bits, notes: vec![] }
}

/// The proposals for the parts raced (of `only`'s alone, where it is given): each one's fastest clear win over its default
/// (search.rs `judge`).
pub fn settle(units: &[Unit], only: Option<&[(String, usize)]>) -> Vec<Proposal> {
    let all: f64 = units.iter().map(|u| u.share()).sum();
    let mut proposals = vec![];
    for u in units.iter().filter(|u| only.is_none_or(|only| only.iter().any(|o| o.0 == u.kernel))) {
        let best = (1..u.shapes.len()).filter(|&w| u.sure[w] && u.right[w]).min_by(|&a, &b| u.us[a].total_cmp(&u.us[b]));
        if let Some(w) = best {
            proposals.push(Proposal { part: super::Part::Many, entry: format!("{}={}", u.kernel, u.shapes[w]), default_us: u.weight * u.us[0], us: u.weight * u.us[w], share: u.share() / all });
        }
    }
    proposals
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parts raced are those whose shapes the defaults name, where they name both (kquant_many's kernels then take
    /// the experts by expert); every shape of the list reads, and is no larger than a card of 1,024 threads a workgroup
    /// and 32 KB of workgroup memory runs.
    #[test]
    fn the_parts_and_shapes_raced() {
        assert_eq!(units("gate=16x1x512/w8,down=16x1x512/w8"), [("gate".to_string(), 0), ("down".to_string(), 0)]);
        assert!(units("").is_empty() && units("gate=16x1x512/w8").is_empty());
        let limits = wgpu::Limits { max_compute_invocations_per_workgroup: 1024, max_compute_workgroup_size_x: 1024, max_compute_workgroup_storage_size: 32768, ..Default::default() };
        assert!(SHAPES.iter().all(|s| s.parse::<Many>().is_ok_and(|m| m.runs_on(&limits) && 512 % m.rows_a_group() == 0)));
        assert_eq!(SHAPES[0].parse::<Many>().unwrap(), km::AMD);
    }
}
