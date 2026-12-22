//! A read's kernels that compute several rows from each fetch of the input (kquant_reads.rs) beside those the engine
//! has as built, on the model's own tensors: the fixed products of a batch by packing and length of row, and a layer's
//! experts by expert, for pieces of COUNTS positions. Every shape is checked for the bits of the kernel as built, timed
//! round after round in turn, and judged against the default (search.rs `judge`); with stage 2 the fastest two shapes'
//! options are tried after the list.
//!
//! A shape is ranked by its time a position, with the pieces weighted by SHARES: the positions a session reads are mostly
//! in pieces of 300 and fewer (tool results, files, a turn's text). `kbench reads` once ranked by the sum of the times
//! at 150, 512 and 1,024 positions, where the longest piece counts the most, and a set that won there read a session
//! about 7% slower on an RX 7900 GRE.

use super::bench::{extreme, floats, median, pass, read_back, same, Constants, Grid, Made, Stamps};
use super::model::Model;
use super::{judge, line, read_built, read_shape, Plan, Proposal, Searched, Unit};
use crate::gguf::{self, Gguf};
use crate::gpu::{bytes, Gpu};
use crate::kquant_kernels as kk;
use crate::kquant_reads::{self as kr, Reads};
use crate::kquant_rows as rows_;
use crate::kquants::Kq;
use crate::qwen4_kernels as k;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

/// The lengths of piece timed, and the share of a session's read positions each stands for.
pub const COUNTS: [usize; 4] = [64, 150, 300, 1024];
pub const SHARES: [f64; 4] = [0.3, 0.3, 0.3, 0.1];

/// The pieces a shape's bits are checked at again, of odd lengths, short and long.
const ODD: [usize; 4] = [9, 21, 150, 299];

/// Picks of experts a position.
const USED: usize = 8;

/// What is tried for rows of 32 units of 32 weights and more, for shorter ones, and for Q8_0's rows of 2,048 weights
/// and more and for shorter ones.
const LONG: &[&str] = &[
    "1x1x8", "1x1x8/ahead", "1x1x16/ahead", "1x2x4", "2x2x4", "4x2x4", "1x2x8", "1x4x4", "2x2x8", "2x2x16", "2x4x4", "4x2x8", "4x2x16", "4x4x4", "4x4x8", "8x2x8", "8x4x4", "8x4x8", "8x8x4", "4x4x4/apart", "8x4x8/apart", "16x2x8g128/staged", "16x2x16g128/staged", "16x4x4g128/staged", "16x4x8g128/staged", "16x4x8g256/staged", "16x8x4g128/staged", "32x2x8g128/staged", "32x4x4g128/staged", "32x4x8g128/staged", "32x8x4g128/staged", "32x8x4g256/staged", "32x8x8g128/staged", "32x4x8g128/apart",
    "32x8x4g128/apart",
    "1x1x16g512/w8/from16", "1x1x16g256/w4/from16",
];
const SHORT: &[&str] = &[
    "1x1x8", "1x1x8/ahead", "1x1x16/ahead", "1x2x4", "8x2x8", "1x2x8", "1x4x4", "1x4x8", "1x8x4", "1x2x16", "2x2x8", "2x4x4", "2x4x8", "2x8x4", "4x4x4", "4x4x8", "4x8x4", "8x4x8", "8x8x4", "8x2x16g128/staged", "8x8x4g128/staged", "8x8x8g128/staged", "16x4x8g128/staged", "16x8x4g128/staged", "16x4x8/apart",
];
const LONG_Q8: &[&str] = &["64x4x8", "64x8x8", "64x8x4", "64x4x8g128", "64x8x4g128", "64x8x8g128", "64x4x8g256", "32x4x8", "32x8x4", "32x4x8g128", "32x8x4g128", "16x4x8", "16x8x4", "16x4x4", "8x4x4", "8x2x8"];
const SHORT_Q8: &[&str] = &["64x4x8", "32x4x8", "32x8x8", "16x4x8", "16x8x4", "16x8x8", "8x4x8", "8x8x4", "4x4x8", "4x8x4", "2x4x8", "2x4x4", "1x2x8"];

/// A kernel to time: its name, its shape (None: as built), its source and its constants, its workgroups for a piece of
/// so many positions.
pub struct Candidate {
    pub name: String,
    pub shape: Option<Reads>,
    pub source: String,
    pub constants: Constants,
    pub groups: Box<dyn Fn(usize) -> Grid + Sync>,
}

/// A fixed product of the file's layers: a tensor of the largest share of its kind, and what the kind is of a position.
pub struct Fixed {
    pub kind: Option<Kq>, // None: Q8_0
    pub rows: usize,
    pub cols: usize,
    pub tensor: String,
    /// Multiply-adds a position of every tensor of its packing and length of row, all layers.
    pub share: f64,
}

/// The `layers` layers' matrices of `g` in K-quants, IQ4_XS and Q8_0, by packing and length of row.
pub fn fixed(g: &Gguf, layers: usize) -> Vec<Fixed> {
    let mut each: Vec<(Fixed, f64)> = vec![]; // with the multiply-adds of the tensors of its size
    for l in 0..layers {
        let of = format!("blk.{l}.");
        let mut names: Vec<&String> = g.tensors.keys().filter(|name| name.starts_with(&of)).collect();
        names.sort();
        for name in names {
            let t = &g.tensors[name];
            let kind = Kq::of(t.typ);
            if (kind.is_none() && t.typ != gguf::Q8_0) || t.dims.len() != 2 || t.dims[0] % 256 != 0 || ["_exps", "ple_", "indexer", "nextn"].iter().any(|not| name.contains(not)) {
                continue;
            }
            let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
            let macs = (rows * cols) as f64;
            match each.iter_mut().find(|e| e.0.kind == kind && (e.0.rows, e.0.cols) == (rows, cols)) {
                Some(e) => e.1 += macs,
                None => each.push((Fixed { kind, rows, cols, tensor: name.clone(), share: 0.0 }, macs)),
            }
        }
    }
    let mut kinds: Vec<(Fixed, f64)> = vec![];
    for (mut one, macs) in each {
        match kinds.iter_mut().find(|e| e.0.kind == one.kind && e.0.cols == one.cols) {
            None => {
                one.share = macs;
                kinds.push((one, macs));
            }
            Some(e) if macs > e.1 => {
                one.share = e.0.share + macs;
                *e = (one, macs);
            }
            Some(e) => e.0.share += macs,
        }
    }
    kinds.into_iter().map(|k| k.0).collect()
}

/// A kernel's race: its candidates (the first as built), compiled; how one is bound for a piece of n positions and an
/// input (0 the random one, 1 the extreme one); what it writes, words for a piece of n.
struct Race<'r> {
    gpu: &'r Gpu,
    all: Vec<Candidate>,
    kernels: Vec<ComputePipeline>,
    binds: Vec<Vec<BindGroup>>, // [candidate][piece of COUNTS], the first input
    bind: &'r dyn Fn(&ComputePipeline, &Candidate, usize, usize) -> BindGroup,
    out: &'r Buffer,
    words: &'r dyn Fn(usize) -> usize,
    made: usize,
}

impl Race<'_> {
    /// Compiles `more` and adds them.
    fn add(&mut self, more: Vec<Candidate>) {
        let kernels = super::bench::compiled(self.gpu, &more.iter().map(|c| (c.source.as_str(), c.constants.as_slice())).collect::<Vec<_>>());
        self.made += kernels.len();
        for (c, kernel) in more.into_iter().zip(kernels) {
            self.binds.push(COUNTS.iter().map(|&n| (self.bind)(&kernel, &c, n, 0)).collect());
            (self.all.push(c), self.kernels.push(kernel));
        }
    }

    /// What candidate `c` writes for a piece of `n` and an input, `out` zeroed first so that what one kernel leaves out
    /// is not the one's before.
    fn words_of(&self, c: usize, n: usize, input: usize) -> Vec<u32> {
        let gpu = self.gpu;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.clear_buffer(self.out, 0, None);
        gpu.queue.submit([enc.finish()]);
        let bind = (self.bind)(&self.kernels[c], &self.all[c], n, input);
        read_back(gpu, &[(&self.kernels[c], &bind, (self.all[c].groups)(n))], self.out, (self.words)(n))
    }

    /// The candidates of `set` timed round after round in turn: a submission each, the shortest piece untimed (the card
    /// at its clock), then every piece of COUNTS timed. A piece's seconds at the median, by candidate.
    fn time(&self, set: &[usize], rounds: usize, stamps: ash::vk::QueryPool) -> Vec<[f64; 4]> {
        let gpu = self.gpu;
        let step = |c: usize, n: usize| (&self.kernels[c], &self.binds[c][n], (self.all[c].groups)(COUNTS[n]));
        let mut times = vec![[vec![], vec![], vec![], vec![]]; set.len()];
        for _ in 0..rounds.max(1) {
            for (i, &c) in set.iter().enumerate() {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                pass(&mut enc, &[step(c, 0)]);
                gpu.stamp(&mut enc, stamps, 0, Some(5));
                for n in 0..4 {
                    pass(&mut enc, &[step(c, n)]);
                    gpu.stamp(&mut enc, stamps, n as u32 + 1, None);
                }
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                let at = gpu.stamped(stamps, 5);
                (0..4).for_each(|n| times[i][n].push((at[n + 1] - at[n]) as f64 / 1e9));
            }
        }
        times.into_iter().map(|t| t.map(|v| median(&v))).collect()
    }
}

/// The weighted time a position, us, of a piece's seconds by length (SHARES), where the shape serves pieces of
/// `serves` positions and the kernel as built (`built`) the others.
fn weighted(s: &[f64; 4], built: &[f64; 4], serves: &dyn Fn(usize) -> bool) -> f64 {
    (0..4).map(|n| SHARES[n] * 1e6 / COUNTS[n] as f64 * if serves(COUNTS[n]) { s[n] } else { built[n] }).sum()
}

/// The variants of a fast shape that stage 2 tries after it.
fn options(of: Reads, limits: &wgpu::Limits, q8: bool) -> Vec<Reads> {
    let mut all = vec![Reads { exponent: true, ..of }, Reads { group: of.group * 2, ..of }, Reads { group: of.group / 2, ..of }];
    if !q8 {
        all.extend([Reads { ahead: true, ..of }, Reads { ahead: true, exponent: true, ..of }]);
    }
    all.retain(|s| *s != of && s.to_string().parse::<Reads>().is_ok() && s.runs_on(limits));
    all.dedup();
    all
}

/// How a kernel's race goes: its name in the switch and in its line, what its default and the known families name for
/// it, which shapes it takes, the shape's lists, the pieces a shape serves (the rest take the kernel as built), how often
/// a read has it; and whether a shape's `/from` is written behind it.
struct Kind<'k> {
    key: String,
    what: String,
    lookup: (&'k str, usize),
    fits: &'k dyn Fn(&Reads) -> bool,
    list: &'k [&'k str],
    q8: bool,
    serves: &'k dyn Fn(usize) -> bool,
    from: usize,
    weight: f64,
}

/// What the search works with, and what it found.
struct Bench<'a, 'p> {
    gpu: &'a Gpu,
    stamps: Stamps<'a>,
    plan: Plan<'p>,
    registers: Option<&'p dyn Fn(&str, &[(&str, f64)]) -> String>,
    units: Vec<Unit>,
    kernels: usize,
    not_bits: Vec<String>,
    /// us a position by length of piece, as built, at the defaults and with the shapes taken, of the fixed products of a
    /// layer; and us a pair of the experts by expert, gate, up and down.
    layer: [[f64; 4]; 3],
    pair: [[f64; 4]; 3],
}

impl Bench<'_, '_> {
    /// Races a kind's candidates in `race` (as built in it already): the default's, the known families', stage 2's list
    /// and the options of its fastest two, or the shapes given; judged, with `bits(candidate)` the check at the pieces of
    /// ODD on both inputs. Returns a piece's seconds by length as built, at the default and with the shape taken.
    fn race(&mut self, race: &mut Race, kind: &Kind, make: &dyn Fn(Reads) -> Candidate, bits: &mut dyn FnMut(&Race, &Reads) -> bool) -> Option<[[f64; 4]; 3]> {
        if !self.plan.wanted(&kind.key, 0) {
            return None;
        }
        let limits = crate::tune::limits(self.gpu);
        let parse = |s: &str| s.parse::<Reads>().ok().map(|r| Reads { from: 0, ..r }).filter(|r| r.runs_on(&limits) && (kind.fits)(r));
        let (name, cols) = kind.lookup;
        let default = parse(&read_shape(self.plan.defaults, name, cols));
        let given: Vec<Reads> = self.plan.given.iter().filter_map(|g| g.split_once('=')).filter(|g| g.0 == kind.key || g.0 == name).filter_map(|g| parse(g.1)).collect();
        let mut shapes: Vec<Reads> = match given.is_empty() {
            true => self.plan.ways(&default.map_or(String::new(), |d| d.to_string()), |text| read_shape(text, name, cols), || kind.list.iter().map(|s| s.to_string()).collect()).iter().filter_map(|s| parse(s)).collect(),
            false => given.clone(),
        };
        let mut seen: Vec<Reads> = vec![];
        shapes.retain(|s| !seen.contains(s) && {
            seen.push(*s);
            true
        });
        race.add(shapes.iter().map(|&s| make(s)).collect());
        let want = race.words_of(0, COUNTS[0], 0);
        if !want.iter().any(|&w| w != 0) {
            (self.plan.say)(format!("  {}: the kernel as built wrote nothing; not raced", kind.what));
            return None;
        }
        let mut right: Vec<bool> = (0..race.all.len()).map(|c| c == 0 || same(&race.words_of(c, COUNTS[0], 0), &want)).collect();
        let rounds = self.plan.rounds;
        let stamps = self.stamps.pool;
        let mut s = race.time(&(0..race.all.len()).collect::<Vec<_>>(), rounds, stamps);
        // Stage 2: the options of the fastest two with the right bits.
        if self.plan.wide && given.is_empty() {
            let us = |c: usize, s: &[[f64; 4]]| weighted(&s[c], &s[0], kind.serves);
            let mut order: Vec<usize> = (1..race.all.len()).filter(|&c| right[c]).collect();
            order.sort_by(|&a, &b| us(a, &s).total_cmp(&us(b, &s)));
            let mut others: Vec<Reads> = vec![];
            for &c in order.iter().take(2) {
                let of = race.all[c].shape.expect("a shape");
                for o in options(of, &limits, kind.q8) {
                    if (kind.fits)(&o) && !race.all.iter().any(|c| c.shape == Some(o)) && !others.contains(&o) {
                        others.push(o);
                    }
                }
            }
            if !others.is_empty() {
                let first = race.all.len();
                race.add(others.iter().map(|&o| make(o)).collect());
                right.extend((first..race.all.len()).map(|c| same(&race.words_of(c, COUNTS[0], 0), &want)));
                let set: Vec<usize> = std::iter::once(0).chain(first..race.all.len()).collect();
                let again = race.time(&set, rounds, stamps);
                // On the first timing's scale: by the kernel as built's times in both.
                let first = s[0];
                s.extend(again[1..].iter().map(|t| [0, 1, 2, 3].map(|n| t[n] * first[n] / again[0][n])));
            }
        }
        let names: Vec<String> = race.all.iter().map(|c| c.shape.map_or(String::new(), |r| r.serving(kind.from).to_string())).collect();
        let d = default.and_then(|d| race.all.iter().position(|c| c.shape == Some(d))).unwrap_or(0);
        let mut us: Vec<f64> = (0..race.all.len()).map(|c| weighted(&s[c], &s[0], &|n| c == 0 || (kind.serves)(n))).collect();
        let race_ref = &*race;
        let mut again = |set: &[usize]| -> Vec<f64> {
            let with: Vec<usize> = std::iter::once(0).chain(set.iter().copied()).collect();
            let t = race_ref.time(&with, rounds, stamps);
            set.iter().enumerate().map(|(i, &c)| weighted(&t[i + 1], &t[0], &|n| c == 0 || (kind.serves)(n))).collect()
        };
        let mut check = |c: usize| bits(race_ref, &race_ref.all[c].shape.expect("a shape"));
        let (sure, default_right) = judge(&mut us, &mut right, d, false, &mut again, &mut check);
        let entry = |c: usize| format!("{}={}", kind.key, names[c]);
        self.not_bits.extend((1..names.len()).filter(|&c| !right[c] && c != d).map(entry));
        if !default_right {
            self.not_bits.push(format!("{} (the default)", entry(d)));
        }
        if self.plan.every {
            let said: Vec<String> = match self.registers {
                Some(tell) => race.all.iter().map(|c| tell(&c.source, &c.constants)).collect(),
                None => vec![String::new(); race.all.len()],
            };
            (self.plan.say)("    us a position by piece, the default's marked      64       150       300     1,024   weighted  registers".into());
            for (c, cand) in race.all.iter().enumerate() {
                let times: String = (0..4).map(|n| format!("{:>10.3}", s[c][n] * 1e6 / COUNTS[n] as f64)).collect();
                let mark = if c == d && c > 0 { " (the default)" } else { "" };
                (self.plan.say)(format!("    {:<44}{times}{:>11.3}  {:>4}{}{}{mark}", cand.name, us[c], said[c], if right[c] { "" } else { "   NOT THE BITS" }, if sure[c] { "   a clear win" } else { "" }));
            }
        }
        let unit = Unit { kernel: kind.key.clone(), length: 0, shapes: names, us, right, sure, default: d, weight: kind.weight };
        (self.plan.say)(line(&kind.what, None, &unit, false));
        (self.plan.done)();
        self.kernels += race.made;
        let taken = (0..unit.shapes.len()).filter(|&c| unit.sure[c] && unit.right[c]).min_by(|&a, &b| unit.us[a].total_cmp(&unit.us[b])).unwrap_or(d);
        let at = |c: usize| [0, 1, 2, 3].map(|n| if c == 0 || (kind.serves)(COUNTS[n]) { s[c][n] } else { s[0][n] });
        self.units.push(unit);
        Some([at(0), at(d), at(taken)])
    }

    /// The fixed products, a tensor of each kind and length of row.
    fn products(&mut self, model: &mut Model) {
        let gpu = self.gpu;
        let limits = crate::tune::limits(gpu);
        let layers = model.layers() as f64;
        let products = fixed(&model.g, model.layers());
        let all: f64 = products.iter().map(|p| p.share).sum();
        let most = COUNTS[3];
        for (seed, p) in products.iter().enumerate() {
            let kind = p.kind.map_or("q8", kr::name_of);
            let key = format!("{kind}@{}", p.cols);
            if !self.plan.wanted(&key, 0) || (!self.plan.given.is_empty() && !self.plan.given.iter().any(|g| g.split_once('=').is_some_and(|g| g.0 == key || g.0 == kind))) {
                continue;
            }
            let w = gpu.weights(&model.packed(&p.tensor));
            let xs = [gpu.weights(bytes(&numbers_from(most * p.cols, 300 + seed as u64))), gpu.weights(bytes(&extreme(most * p.cols, 400 + seed as u64)))];
            let y = gpu.storage((most * p.rows * 4) as u64);
            let params = std::cell::RefCell::new(std::collections::HashMap::<usize, Buffer>::new());
            let param = |count: usize| {
                params
                    .borrow_mut()
                    .entry(count)
                    .or_insert_with(|| {
                        let b = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
                        gpu.queue.write_buffer(&b, 0, &k::pos(0, count));
                        b
                    })
                    .clone()
            };
            let (rows, cols, period) = (p.rows, p.cols, k::period(p.cols / 4));
            let constants: Constants = match p.kind {
                Some(_) => vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)],
                None => vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)],
            };
            let built = match p.kind {
                Some(kq) => {
                    let (r, t, br, bp) = kk::batch_shape(cols);
                    Candidate { name: format!("as built, {r}x{t}"), shape: None, source: kk::product_blocked(kq, r, t, br, bp), constants: constants.clone(), groups: Box::new(move |n| kk::product_groups(rows, n, r, t)) }
                }
                None => Candidate { name: format!("as built, {}x{}", k::RB, k::TB), shape: None, source: k::batch(k::q8(k::RB, k::TB), rows, cols), constants: constants.clone(), groups: Box::new(move |n| (n.div_ceil(k::TB) as u32, 256, k::tiles(rows, period).div_ceil(256) as u32)) },
            };
            let make = |s: Reads| match p.kind {
                Some(kq) => Candidate { name: s.to_string(), shape: Some(s), source: kr::product(kq, cols, s, rows, 0), constants: constants.clone(), groups: Box::new(move |n| kr::grid(s, rows, n)) },
                None => Candidate { name: s.to_string(), shape: Some(s), source: kr::product_q8(cols, s), constants: constants.clone(), groups: Box::new(move |n| kr::grid_q8(s, rows, period, n)) },
            };
            let fits = |s: &Reads| s.runs_on(&limits) && if p.kind.is_some() { s.fits(cols) } else { s.fits_q8(cols) };
            let list: &[&str] = match (p.kind.is_some(), cols >= 1024) {
                (true, true) => LONG,
                (true, false) => SHORT,
                (false, true) => LONG_Q8,
                (false, false) => SHORT_Q8,
            };
            // A K-quant's shape serves the pieces of its default's /from and more; the shorter take the kernel as built.
            let from = p.kind.and_then(|_| read_shape(self.plan.defaults, kind, cols).parse::<Reads>().ok()).map_or(0, |s| s.from);
            let serves = move |n: usize| n >= from;
            let bind = |kernel: &ComputePipeline, _: &Candidate, n: usize, input: usize| gpu.bind(kernel, &[&param(n), &w, &xs[input], &y]);
            let words = |n: usize| n * rows;
            let mut race = Race { gpu, all: vec![], kernels: vec![], binds: vec![], bind: &bind, out: &y, words: &words, made: 0 };
            race.add(vec![built]);
            let share = p.share / all;
            (self.plan.say)(format!("{key}: {} ({rows} x {cols}); {:.1}% of the fixed products", p.tensor, 100.0 * share));
            let what = Kind { key: key.clone(), what: key.clone(), lookup: (kind, cols), fits: &fits, list, q8: p.kind.is_none(), serves: &serves, from, weight: p.share / (rows * cols) as f64 };
            let mut bits = |race: &Race, s: &Reads| {
                let c = race.all.iter().position(|c| c.shape == Some(*s)).expect("raced");
                ODD.iter().all(|&n| (0..2).all(|input| same(&race.words_of(c, n, input), &race.words_of(0, n, input))))
            };
            if let Some(times) = self.race(&mut race, &what, &make, &mut bits) {
                let each = p.share / (rows * cols) as f64 / layers;
                for (into, t) in self.layer.iter_mut().zip(times) {
                    (0..4).for_each(|n| into[n] += t[n] * 1e6 / COUNTS[n] as f64 * each);
                }
            }
        }
    }
}

/// `n` random numbers from -1 to 1, as `kbench reads` filled its inputs.
fn numbers_from(n: usize, seed: u64) -> Vec<f32> {
    let mut r = super::bench::Rng::new(seed);
    let mut out = Vec::with_capacity(n + 1);
    while out.len() < n {
        let v = r.next();
        let a = -1.0 + 2.0 * ((v >> 40) as f32 / (1u64 << 24) as f32);
        let b = -1.0 + 2.0 * (((v >> 8) & 0xff_ffff) as f32 / (1u64 << 24) as f32);
        out.extend([a, b]);
    }
    out.truncate(n);
    out
}

/// A layer of the experts of one packing in VRAM.
struct Layer {
    kinds: [Kq; 3],
    hot: Buffer,
    gate: usize, // a matrix of gate's vec4 in an expert (kquant_kernels::Layout)
    expert: usize,
}

impl Bench<'_, '_> {
    /// A layer's experts by expert, gate and up in one time and down in another: positions of USED picks each at random
    /// among the layer's experts, as `kqmany` has them; timed on the packing of the most layers, the bits checked on
    /// every packing the file has.
    fn experts(&mut self, model: &mut Model) {
        let gpu = self.gpu;
        if !self.plan.wanted("gate", 0) && !self.plan.wanted("down", 0) {
            return;
        }
        if !self.plan.given.is_empty() && !self.plan.given.iter().any(|g| g.starts_with("gate=") || g.starts_with("down=")) {
            return;
        }
        let limits = crate::tune::limits(gpu);
        let (cols, ff, count_of) = (model.cols, model.ff, model.experts);
        let mut groups = model.groups.clone();
        groups.sort_by_key(|g| std::cmp::Reverse(g.1.len()));
        let layers: Vec<Layer> = groups
            .iter()
            .map(|(kinds, ls)| {
                let layout = kk::Layout::new(cols, ff, *kinds);
                Layer { kinds: *kinds, hot: gpu.weights(&model.layer(*kinds, ls[0])), gate: layout.gate, expert: layout.expert }
            })
            .collect();
        let all_layers = model.layers() as f64;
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
        // A piece's pairs by expert, then by position: each expert's first pair, and each pair's position.
        let pieces: Vec<(usize, Vec<usize>, Vec<u32>)> = lengths
            .iter()
            .map(|&count| {
                let (mut starts, mut xrow) = (vec![], vec![]);
                for e in 0..count_of {
                    starts.push(xrow.len());
                    xrow.extend((0..count).filter(|&t| picks[t].contains(&e)).map(|t| t as u32));
                }
                starts.push(xrow.len());
                (count, starts, xrow)
            })
            .collect();
        let piece = |count: usize| pieces.iter().find(|p| p.0 == count).expect("a piece of these lengths");
        let words = |v: &[u32]| gpu.weights(&v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        let xrows: Vec<(usize, Buffer)> = pieces.iter().map(|p| (p.0, words(&p.2))).collect();
        let xrow = |count: usize| &xrows.iter().find(|x| x.0 == count).expect("made").1;
        let pairs = |count: usize| piece(count).2.len();
        let own = words(&(0..pairs(most) as u32).collect::<Vec<u32>>());
        let xs = [gpu.weights(bytes(&floats(most * cols, 5))), gpu.weights(bytes(&extreme(most * cols, 105)))];
        let acts = [gpu.weights(bytes(&numbers_from(pairs(most) * ff, 6))), gpu.weights(bytes(&extreme(pairs(most) * ff, 106)))];
        let out = gpu.storage((pairs(most) * cols * 4) as u64);
        // The columns of a piece with at most `most` pairs a column, by expert of `expert` vec4: (buffer, columns).
        let spans: std::cell::RefCell<Vec<((usize, usize, usize), Buffer, u32)>> = Default::default();
        let columns = |count: usize, most: usize, expert: usize| -> (Buffer, u32) {
            let mut spans = spans.borrow_mut();
            if !spans.iter().any(|s| s.0 == (count, most, expert)) {
                let starts = &piece(count).1;
                let c: Vec<u32> = (0..count_of).flat_map(|e| (starts[e]..starts[e + 1]).step_by(most).flat_map(move |at| [(e * expert) as u32, at as u32, (starts[e + 1] - at).min(most) as u32, 0])).collect();
                spans.push(((count, most, expert), words(&c), (c.len() / 4) as u32));
            }
            let s = spans.iter().find(|s| s.0 == (count, most, expert)).expect("made");
            (s.1.clone(), s.2)
        };
        // As qwen4/quants.rs `by_rows` has it: a thread a row where every layer's gate and up are IQ4_XS.
        let by_rows = model.groups.iter().all(|g| g.0[0] == Kq::Iq4xs);
        let pairs_built = if by_rows { rows_::ROW_PAIRS } else { kk::te() };
        let built_rule = read_built(self.plan.defaults);
        let serves = move |n: usize| built_rule.is_none_or(|b| n < b);
        let mut summary: Vec<[[f64; 4]; 3]> = vec![];
        for (name, down) in [("gate", false), ("down", true)] {
            // Rows, row length and where the matrix is in an expert, of a layer of the packings `kinds`.
            let of = |l: &Layer| if down { (l.kinds[2], cols, ff, 2 * l.gate) } else { (l.kinds[1], ff, cols, 0) };
            let candidate = |l: &Layer, shape: Option<Reads>| -> Candidate {
                let (kq, rows, inputs, at) = of(l);
                let constants: Constants = vec![("ROWS", rows as f64), ("BLOCKS", (inputs / 256) as f64), ("AT", at as f64)];
                let expert = l.expert;
                match shape {
                    Some(s) => {
                        let [y, z] = kr::tiles(s, rows);
                        let c: Vec<(usize, u32)> = lengths.iter().map(|&n| (n, columns(n, s.positions, expert).1)).collect();
                        Candidate { name: s.to_string(), shape: Some(s), source: kr::by_expert(kq, inputs, s), constants, groups: Box::new(move |n| (c.iter().find(|c| c.0 == n).expect("a length").1, y, z)) }
                    }
                    None => {
                        let c: Vec<(usize, u32)> = lengths.iter().map(|&n| (n, columns(n, pairs_built, expert).1)).collect();
                        let count = move |n: usize| c.iter().find(|c| c.0 == n).expect("a length").1;
                        let (source, groups): (String, Box<dyn Fn(usize) -> Grid + Sync>) = match by_rows {
                            true => {
                                let [y, z] = rows_::rows_tiles(rows);
                                (rows_::experts_rows_for(kq, inputs, pairs_built), Box::new(move |n| (count(n), y, z)))
                            }
                            false => (kk::experts_many(kq), Box::new(move |n| kk::product_groups(rows, count(n) as usize, kk::RE, 1))),
                        };
                        Candidate { name: format!("as built, {pairs_built} pairs a column"), shape: None, source, constants, groups }
                    }
                }
            };
            let bind_for = |l: &Layer| {
                let (columns, xs, acts, out, own, xrow) = (&columns, &xs, &acts, &out, &own, &xrow);
                let hot = l.hot.clone();
                let expert = l.expert;
                move |kernel: &ComputePipeline, c: &Candidate, n: usize, input: usize| {
                    let (span, _) = columns(n, c.shape.map_or(pairs_built, |s| s.positions), expert);
                    let xin = if down { &acts[input] } else { &xs[input] };
                    gpu.bind(kernel, &[&span, &hot, xin, out, if down { own } else { xrow(n) }])
                }
            };
            let main = &layers[0];
            let (kq, rows, inputs, _) = of(main);
            let fits = |s: &Reads| s.fits(inputs) && s.runs_on(&limits) && rows % s.rows_a_group() == 0;
            let bind = bind_for(main);
            let words = |n: usize| pairs(n) * rows;
            let mut race = Race { gpu, all: vec![], kernels: vec![], binds: vec![], bind: &bind, out: &out, words: &words, made: 0 };
            race.add(vec![candidate(main, None)]);
            let make = |s: Reads| candidate(main, Some(s));
            (self.plan.say)(format!("{name}: a layer's experts by expert, {} in {} ({rows} x {inputs}), {} pairs at 64 positions, {} at 150, {} at 300, {} at 1,024", if down { "down" } else { "up, which gate is like," }, kq.name(), pairs(64), pairs(150), pairs(300), pairs(1024)));
            let list = if inputs >= 1024 { LONG } else { SHORT };
            let what = Kind { key: name.into(), what: name.into(), lookup: (name, inputs), fits: &fits, list, q8: false, serves: &serves, from: 0, weight: if down { all_layers } else { 2.0 * all_layers } };
            // The bits on every packing of the file's layers, the first in the race itself.
            let mut made = Made::default();
            let others = std::cell::Cell::new(0); // checks made on the other packings
            let mut bits = |race: &Race, s: &Reads| -> bool {
                for (i, l) in layers.iter().enumerate() {
                    let same_at = |a: Vec<u32>, b: Vec<u32>| same(&a, &b);
                    if i == 0 {
                        let c = race.all.iter().position(|c| c.shape == Some(*s)).expect("raced");
                        if !ODD.iter().all(|&n| (0..2).all(|input| same_at(race.words_of(c, n, input), race.words_of(0, n, input)))) {
                            return false;
                        }
                        continue;
                    }
                    let (_, rows, inputs, _) = of(l);
                    if !(s.fits(inputs) && rows % s.rows_a_group() == 0) {
                        return false;
                    }
                    let (as_built, shaped) = (candidate(l, None), candidate(l, Some(*s)));
                    let kernels = made.of(gpu, &[&(as_built.source.clone(), as_built.constants.clone(), (0, 0, 0)), &(shaped.source.clone(), shaped.constants.clone(), (0, 0, 0))]);
                    let bind = bind_for(l);
                    let words_of = |c: &Candidate, kernel: &ComputePipeline, n: usize, input: usize| {
                        let mut enc = gpu.device.create_command_encoder(&Default::default());
                        enc.clear_buffer(&out, 0, None);
                        gpu.queue.submit([enc.finish()]);
                        let b = bind(kernel, c, n, input);
                        read_back(gpu, &[(kernel, &b, (c.groups)(n))], &out, pairs(n) * rows)
                    };
                    others.set(others.get() + 1);
                    if !ODD.iter().all(|&n| (0..2).all(|input| same_at(words_of(&shaped, &kernels[1], n, input), words_of(&as_built, &kernels[0], n, input)))) {
                        return false;
                    }
                }
                true
            };
            let raced = self.race(&mut race, &what, &make, &mut bits);
            if others.get() > 0 {
                (self.plan.say)(format!("  {name}: the bits also checked on the file's other packings, {} shapes and packings, each at pieces of {ODD:?}", others.get()));
            }
            self.kernels += made.count;
            if let Some(times) = raced {
                summary.push(times.map(|t| [0, 1, 2, 3].map(|n| t[n] * 1e6 / pairs(COUNTS[n]) as f64)));
            }
        }
        if let [gate, down] = summary[..] {
            for (t, into) in self.pair.iter_mut().enumerate() {
                *into = [0, 1, 2, 3].map(|n| 2.0 * gate[t][n] + down[t][n]);
            }
        }
    }
}

/// The kernels the search races, by name (and length 0), from the file's header.
pub fn units(model: &Model) -> Vec<(String, usize)> {
    let mut all: Vec<(String, usize)> = fixed(&model.g, model.layers()).iter().map(|p| (format!("{}@{}", p.kind.map_or("q8", kr::name_of), p.cols), 0)).collect();
    all.extend([("gate".to_string(), 0), ("down".to_string(), 0)]);
    all
}

/// Options of `kbench reads` beyond the search's: the driver's count of a kernel's registers, for its table.
#[derive(Default)]
pub struct Own<'o> {
    pub registers: Option<&'o dyn Fn(&str, &[(&str, f64)]) -> String>,
}

/// Races a read's kernels of the model as `plan` asks (search.rs), and settles what they found (`settle`).
pub fn search(gpu: &Gpu, model: &mut Model, plan: Plan) -> Searched {
    search_with(gpu, model, plan, Own::default())
}

/// `search` with the options of `kbench reads`.
pub fn search_with<'p>(gpu: &Gpu, model: &mut Model, plan: Plan<'p>, own: Own<'p>) -> Searched {
    let mut b = Bench { gpu, stamps: Stamps::new(gpu, 5), plan, registers: own.registers, units: vec![], kernels: 0, not_bits: vec![], layer: [[0.0; 4]; 3], pair: [[0.0; 4]; 3] };
    b.products(model);
    b.experts(model);
    let proposals = settle(&b.units, None);
    let line = |v: &[[f64; 4]; 3]| {
        let one = |v: [f64; 4]| v.map(|v| format!("{v:.3}")).join(" ");
        match b.plan.defaults.is_empty() {
            true => format!("as built {}, with the shapes taken {}", one(v[0]), one(v[2])),
            false => format!("as built {}, at the defaults {}, with the shapes taken {}", one(v[0]), one(v[1]), one(v[2])),
        }
    };
    // The experts by expert where they were raced (not where kquant_many's kernels take them).
    let pair = match b.pair.iter().flatten().any(|&v| v > 0.0) {
        true => format!("; the experts by expert, gate, up and down, us a pair: {}", line(&b.pair)),
        false => String::new(),
    };
    let notes = vec![format!("by length of piece, 64, 150, 300 and 1,024 positions: the fixed products of a layer, us a position: {}{pair}", line(&b.layer))];
    Searched { units: b.units, proposals, kernels: b.kernels, not_bits: b.not_bits, notes }
}

/// The proposals for the kernels raced (of `only`'s alone, where it is given): each kernel's fastest clear win over its
/// default (search.rs `judge`), "built" where that is the kernel as built.
pub fn settle(units: &[Unit], only: Option<&[(String, usize)]>) -> Vec<Proposal> {
    let all: f64 = units.iter().map(|u| u.share()).sum();
    let mut proposals = vec![];
    for u in units.iter().filter(|u| only.is_none_or(|only| only.iter().any(|o| o.0 == u.kernel))) {
        let best = (0..u.shapes.len()).filter(|&w| u.sure[w] && u.right[w]).min_by(|&a, &b| u.us[a].total_cmp(&u.us[b]));
        if let Some(w) = best {
            let shape = if w == 0 { "built".to_string() } else { u.shapes[w].clone() };
            proposals.push(Proposal { part: super::Part::Read, entry: format!("{}={shape}", u.kernel), default_us: u.weight * u.us[u.default], us: u.weight * u.us[w], share: u.share() / all });
        }
    }
    proposals
}
