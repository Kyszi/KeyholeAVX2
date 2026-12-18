//! The kernels of a read that compute several rows from each fetch of the input (kquant_reads.rs)
//! beside those the engine reads with (`kbench reads MODEL [ROUNDS] [KIND=SHAPE ...]`), on the
//! model's own tensors: the fixed products of a batch by packing and length of row, and a layer's
//! experts by expert, for pieces of 150, 512 and 1,024 positions. Every shape is checked for the
//! bits of the kernel as built, then timed round after round in turn; then the fastest of a kind
//! once more with each of its options. At the end the value of KEYHOLE_READ_SHAPES that reads
//! fastest on this card, and what it makes of a layer. With KIND=SHAPE given, those shapes alone
//! (`q5k@2048=4x2x8`, as in the variable; the experts as `gate=...` and `down=...`).

use crate::isa::Teller;
use crate::kq::{pass, read_back, Model, USED};
use crate::model::{filled, Fill, Rng};
use crate::step::timed;
use keyhole_engine::gguf;
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::kquant_kernels as kk;
use keyhole_engine::kquant_reads::{self as kr, Reads};
use keyhole_engine::kquant_rows as rows_;
use keyhole_engine::kquants::Kq;
use keyhole_engine::qwen4_kernels as k;
use std::path::Path;
use std::time::Instant;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

/// The lengths of piece timed.
const COUNTS: [usize; 3] = [150, 512, 1024];

/// What is tried for rows of 32 units of 32 weights and more, for shorter ones, and for Q8_0's rows of
/// 2,048 weights and more and for shorter ones.
const LONG: &[&str] = &[
    "1x1x8", "1x1x8/ahead", "1x1x16/ahead", "1x2x4", "2x2x4", "4x2x4", "1x2x8", "1x4x4", "2x2x8", "2x2x16", "2x4x4", "4x2x8", "4x2x16", "4x4x4", "4x4x8", "8x2x8", "8x4x4", "8x4x8", "8x8x4", "4x4x4/apart", "8x4x8/apart", "16x2x8g128/staged", "16x2x16g128/staged", "16x4x4g128/staged", "16x4x8g128/staged", "16x4x8g256/staged", "16x8x4g128/staged", "32x2x8g128/staged", "32x4x4g128/staged", "32x4x8g128/staged", "32x8x4g128/staged", "32x8x4g256/staged", "32x8x8g128/staged", "32x4x8g128/apart",
    "32x8x4g128/apart",
];
const SHORT: &[&str] = &[
    "1x1x8", "1x1x8/ahead", "1x1x16/ahead", "1x2x4", "8x2x8", "1x2x8", "1x4x4", "1x4x8", "1x8x4", "1x2x16", "2x2x8", "2x4x4", "2x4x8", "2x8x4", "4x4x4", "4x4x8", "4x8x4", "8x4x8", "8x8x4", "8x2x16g128/staged", "8x8x4g128/staged", "8x8x8g128/staged", "16x4x8g128/staged", "16x8x4g128/staged", "16x4x8/apart",
];
const LONG_Q8: &[&str] = &["64x4x8", "64x8x8", "64x8x4", "64x4x8g128", "64x8x4g128", "64x8x8g128", "64x4x8g256", "32x4x8", "32x8x4", "32x4x8g128", "32x8x4g128", "16x4x8", "16x8x4", "16x4x4", "8x4x4", "8x2x8"];
const SHORT_Q8: &[&str] = &["64x4x8", "32x4x8", "32x8x8", "16x4x8", "16x8x4", "16x8x8", "8x4x8", "8x8x4", "4x4x8", "4x8x4", "2x4x8", "2x4x4", "1x2x8"];

/// A kernel to time: its name, its shape (None: as built), its source and its constants.
struct Candidate {
    name: String,
    shape: Option<Reads>,
    source: String,
    constants: Vec<(&'static str, f64)>,
    groups: Groups,
}

/// The workgroups a candidate takes for a piece, by the piece's number in COUNTS.
type Groups = Box<dyn Fn(usize) -> (u32, u32, u32) + Sync>;

/// One candidate's outcome: whether its bits are those of the kernel as built, and a piece's time in seconds by length.
struct Outcome {
    same: bool,
    s: [f64; 3],
}

impl Outcome {
    fn whole(&self) -> f64 {
        self.s.iter().sum()
    }
}

/// Kernels compiled at once.
fn at_once() -> usize {
    std::thread::available_parallelism().map_or(8, |n| n.get().min(16))
}

/// The candidates' kernels, compiled several at a time.
fn compiled(gpu: &Gpu, all: &[Candidate]) -> Vec<ComputePipeline> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let made: Vec<std::sync::OnceLock<ComputePipeline>> = all.iter().map(|_| Default::default()).collect();
    std::thread::scope(|scope| {
        for _ in 0..at_once() {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(c) = all.get(i) else { break };
                let _ = made[i].set(gpu.kernel_as(&c.source, &c.constants, !kr::uncleared(&c.source)));
            });
        }
    });
    made.into_iter().map(|kernel| kernel.into_inner().expect("compiled")).collect()
}

/// What the driver says of the candidates' registers, as many at a time (`Teller`): a kernel that asks for many runs
/// on few threads at once. Empty where it does not say.
fn registers(teller: Option<&Teller>, all: &[Candidate]) -> Vec<String> {
    let Some(teller) = teller else { return vec![String::new(); all.len()] };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let said: Vec<std::sync::OnceLock<String>> = all.iter().map(|_| Default::default()).collect();
    std::thread::scope(|scope| {
        for _ in 0..at_once() {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(c) = all.get(i) else { break };
                let _ = said[i].set(teller.registers(&c.source, &c.constants).map_or(String::new(), |n| n.to_string()));
            });
        }
    });
    said.into_iter().map(|s| s.into_inner().expect("asked")).collect()
}

/// Checks and times `all`, `binds[c][n]` candidate c's bindings for the piece of COUNTS[n] positions, `out(n)` the
/// words of `y` it writes. The bits: the shortest piece's, against the first candidate's. A round gives each
/// candidate one submission: the shortest piece untimed, so that the card is at its clock, then all three timed.
fn outcomes(gpu: &Gpu, all: &[Candidate], kernels: &[ComputePipeline], binds: &[Vec<BindGroup>], y: &Buffer, out: usize, rounds: usize) -> Vec<Outcome> {
    let stamps = gpu.stamps(4);
    let step = |c: usize, n: usize| (&kernels[c], &binds[c][n], (all[c].groups)(n));
    let words = |c: usize| {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.clear_buffer(y, 0, None); // so that what one kernel leaves out is not the one's before
        gpu.queue.submit([enc.finish()]);
        read_back(gpu, &[step(c, 0)], y, out)
    };
    let want = words(0);
    assert!(want.iter().any(|&w| w != 0), "the kernel as built wrote nothing");
    let same: Vec<bool> = (0..all.len()).map(|c| c == 0 || words(c) == want).collect();
    let mut times = vec![[vec![], vec![], vec![]]; all.len()];
    for _ in 0..rounds {
        for (c, times) in times.iter_mut().enumerate() {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            pass(&mut enc, &[step(c, 0)]);
            gpu.stamp(&mut enc, stamps, 0, Some(4));
            for n in 0..3 {
                pass(&mut enc, &[step(c, n)]);
                gpu.stamp(&mut enc, stamps, n as u32 + 1, None);
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(stamps, 4);
            (0..3).for_each(|n| times[n].push((at[n + 1] - at[n]) as f64 / 1e9));
        }
    }
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    same.into_iter().zip(times).map(|(same, times)| Outcome { same, s: times.map(median) }).collect()
}

/// The kernel as built and `shapes` tried in turn, then the two fastest shapes' options (`more`), each turn against the
/// kernel as built: the fastest of all whose bits are right (None: as built) with its times, and the kernel as built's.
#[allow(clippy::too_many_arguments)]
fn search(built: &dyn Fn() -> Candidate, of: &dyn Fn(Reads) -> Candidate, fits: &dyn Fn(&Reads) -> bool, shapes: Vec<Reads>, more: bool, q8: bool, limits: &wgpu::Limits, trial: &dyn Fn(&[Candidate]) -> Vec<Outcome>) -> ((Option<Reads>, [f64; 3]), [f64; 3]) {
    let turn = |shapes: &[Reads]| -> (Vec<(Reads, Outcome)>, Outcome) {
        let all: Vec<Candidate> = std::iter::once(built()).chain(shapes.iter().map(|&s| of(s))).collect();
        let mut got = trial(&all);
        let first = got.remove(0);
        let mut right: Vec<(Reads, Outcome)> = shapes.iter().copied().zip(got).filter(|(_, o)| o.same).collect();
        right.sort_by(|a, b| a.1.whole().total_cmp(&b.1.whole()));
        (right, first)
    };
    let shapes: Vec<Reads> = shapes.into_iter().filter(|s| fits(s)).collect();
    let (mut right, first) = turn(&shapes);
    if more && !right.is_empty() {
        let mut others: Vec<Reads> = vec![];
        for (shape, _) in &right[..right.len().min(2)] {
            others.extend(options(*shape, limits, q8).into_iter().filter(|s| fits(s) && !shapes.contains(s)));
        }
        let mut seen = vec![];
        others.retain(|s| !seen.contains(s) && { seen.push(*s); true });
        println!("    the fastest, {}, with their options:", right[..right.len().min(2)].iter().map(|r| r.0.to_string()).collect::<Vec<_>>().join(" and "));
        let (again, as_built) = turn(&others);
        let scale = first.whole() / as_built.whole();
        right.extend(again.into_iter().map(|(shape, o)| (shape, Outcome { same: o.same, s: o.s.map(|s| s * scale) })));
        right.sort_by(|a, b| a.1.whole().total_cmp(&b.1.whole()));
    }
    match right.first() {
        Some((shape, o)) if o.whole() < first.whole() => ((Some(*shape), o.s), first.s),
        _ => ((None, first.s), first.s),
    }
}

/// The variants of the fastest shape that are tried after it.
fn options(of: Reads, limits: &wgpu::Limits, q8: bool) -> Vec<Reads> {
    let mut all = vec![Reads { exponent: true, ..of }, Reads { group: of.group * 2, ..of }, Reads { group: of.group / 2, ..of }];
    if !q8 {
        all.extend([Reads { ahead: true, ..of }, Reads { ahead: true, exponent: true, ..of }]);
    }
    all.retain(|s| *s != of && s.to_string().parse::<Reads>().is_ok() && s.runs_on(limits));
    all.dedup();
    all
}

/// A line a candidate: its time by length and T multiply-adds a second, its registers.
fn show(all: &[Candidate], got: &[Outcome], said: &[String], macs: [f64; 3]) {
    for ((c, o), registers) in all.iter().zip(got).zip(said) {
        let times: String = (0..3).map(|n| format!("{:>9.3} {:>5.2}", o.s[n] * 1e3, macs[n] / o.s[n] / 1e12)).collect();
        println!("    {:<30}{times}  {registers:>4}{}", c.name, if o.same { "" } else { "   NOT THE BITS" });
    }
}

const HEAD: &str = "    ms, and T multiply-adds a second      150            512           1,024     registers";

/// A fixed product of the file's layers: a tensor of the largest share of its kind, and what the kind is of a position.
pub(crate) struct Fixed {
    pub(crate) kind: Option<Kq>, // None: Q8_0
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) tensor: String,
    /// Multiply-adds a position of every tensor of its packing and length of row, all layers.
    pub(crate) share: f64,
}

/// The layers' matrices in K-quants, IQ4_XS and Q8_0, by packing and length of row.
pub(crate) fn fixed(model: &Model) -> Vec<Fixed> {
    let layers = model.groups.iter().map(|g| g.1.len()).sum::<usize>();
    let mut each: Vec<(Fixed, f64)> = vec![]; // with the multiply-adds of the tensors of its size
    for l in 0..layers {
        let of = format!("blk.{l}.");
        let mut names: Vec<&String> = model.g.tensors.keys().filter(|name| name.starts_with(&of)).collect();
        names.sort();
        for name in names {
            let t = &model.g.tensors[name];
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

pub fn reads(path: &Path, rounds: usize, asked: &[String]) {
    let began = Instant::now();
    let gpu = Gpu::new().expect("a GPU");
    let limits = gpu.device.limits();
    let teller = Teller::new();
    let mut model = Model::open(path);
    println!("{}; {} KB of workgroup memory at most; {rounds} rounds, the median; a piece's time for one matrix of each kind", gpu.name, limits.max_compute_workgroup_storage_size / 1024);
    staged_rate(&gpu);
    let given: Vec<(&str, Reads)> = asked.iter().filter_map(|a| a.split_once('=')).map(|(kind, shape)| (kind, shape.parse().unwrap_or_else(|e| panic!("{e}")))).collect();
    let mut value: Vec<String> = vec![];
    let layers = model.groups.iter().map(|g| g.1.len()).sum::<usize>() as f64;

    // The fixed products.
    let mut layer = [[0.0f64; 3]; 2]; // us a position and layer by length, as built and with the fastest
    let products = fixed(&model);
    let most = COUNTS[2];
    for (seed, p) in products.iter().enumerate() {
        let kind = p.kind.map_or("q8", kr::name_of);
        let key = format!("{kind}@{}", p.cols);
        if !given.is_empty() && !given.iter().any(|g| g.0 == key || g.0 == kind) {
            continue;
        }
        let w = gpu.weights(&model.packed(&p.tensor));
        let x = filled(&gpu, most * p.cols * 4, Fill::Floats(-1.0, 1.0), 300 + seed as u64);
        let y = gpu.storage((most * p.rows * 4) as u64);
        let params: Vec<Buffer> = COUNTS
            .iter()
            .map(|&count| {
                let b = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&b, 0, &k::pos(0, count));
                b
            })
            .collect();
        let (rows, cols, period) = (p.rows, p.cols, k::period(p.cols / 4));
        let constants = match p.kind {
            Some(_) => vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)],
            None => vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)],
        };
        let built = || match p.kind {
            Some(kq) => {
                let (r, t, br, bp) = kk::batch_shape(cols);
                Candidate { name: format!("as built, {r}x{t}"), shape: None, source: kk::product_blocked(kq, r, t, br, bp), constants: constants.clone(), groups: Box::new(move |n| kk::product_groups(rows, COUNTS[n], r, t)) }
            }
            None => Candidate { name: format!("as built, {}x{}", k::RB, k::TB), shape: None, source: k::batch(k::q8(k::RB, k::TB), rows, cols), constants: constants.clone(), groups: Box::new(move |n| (COUNTS[n].div_ceil(k::TB) as u32, 256, k::tiles(rows, period).div_ceil(256) as u32)) },
        };
        let of = |s: Reads| match p.kind {
            Some(kq) => Candidate { name: s.to_string(), shape: Some(s), source: kr::product(kq, cols, s, rows, 0), constants: constants.clone(), groups: Box::new(move |n| kr::grid(s, rows, COUNTS[n])) },
            None => Candidate { name: s.to_string(), shape: Some(s), source: kr::product_q8(cols, s), constants: constants.clone(), groups: Box::new(move |n| kr::grid_q8(s, rows, period, COUNTS[n])) },
        };
        let fits = |s: &Reads| s.runs_on(&limits) && if p.kind.is_some() { s.fits(cols) } else { s.fits_q8(cols) };
        let list: &[&str] = match (p.kind.is_some(), cols >= 1024) {
            (true, true) => LONG,
            (true, false) => SHORT,
            (false, true) => LONG_Q8,
            (false, false) => SHORT_Q8,
        };
        let shapes: Vec<Reads> = match given.is_empty() {
            true => list.iter().map(|s| s.parse().expect("a shape")).collect(),
            false => given.iter().filter(|g| g.0 == key || g.0 == kind).map(|g| g.1).collect(),
        };
        println!("{key}: {} ({rows} x {cols}); {:.1}% of the fixed products", p.tensor, 100.0 * p.share / products.iter().map(|p| p.share).sum::<f64>());
        println!("{HEAD}");
        let macs = COUNTS.map(|count| (rows * cols * count) as f64);
        let trial = |all: &[Candidate]| {
            let kernels = compiled(&gpu, all);
            let binds: Vec<Vec<BindGroup>> = kernels.iter().map(|kernel| params.iter().map(|pp| gpu.bind(kernel, &[pp, &w, &x, &y])).collect()).collect();
            let got = outcomes(&gpu, all, &kernels, &binds, &y, COUNTS[0] * rows, rounds);
            show(all, &got, &registers(teller.as_ref(), all), macs);
            got
        };
        let (best, first) = search(&built, &of, &|s| fits(s), shapes, given.is_empty(), p.kind.is_none(), &limits, &trial);
        if let Some(shape) = best.0 {
            value.push(format!("{key}={shape}"));
        }
        for n in 0..3 {
            let each = p.share / (rows * cols) as f64 / layers / COUNTS[n] as f64 * 1e6;
            layer[0][n] += first[n] * each;
            layer[1][n] += best.1[n] * each;
        }
    }

    // A layer's experts by expert.
    let mut pair = [[0.0f64; 3]; 2]; // us a pair by length, as built and with the fastest
    if given.is_empty() || given.iter().any(|g| ["gate", "down"].contains(&g.0)) {
        if let Some(shapes) = experts(&gpu, teller.as_ref(), &mut model, rounds, &given, &mut pair) {
            value.push(shapes);
        }
    }
    println!("by length of piece, 150, 512 and 1,024 positions: the fixed products of a layer, us a position: as built {}, each in its fastest {}; the experts by expert, gate, up and down, us a pair: as built {}, the fastest {}", line(layer[0]), line(layer[1]), line(pair[0]), line(pair[1]));
    println!("KEYHOLE_READ_SHAPES={}", value.join(","));
    println!("({:.0} s)", began.elapsed().as_secs_f64());
}

fn line(v: [f64; 3]) -> String {
    v.map(|v| format!("{v:.3}")).join(" ")
}

/// A layer's experts by expert, gate and up in one time and down in another: positions of 8 picks each at random among
/// the layer's 256 experts, as `kqmany` has them. The fastest shapes of the two.
fn experts(gpu: &Gpu, teller: Option<&Teller>, model: &mut Model, rounds: usize, given: &[(&str, Reads)], pair: &mut [[f64; 3]; 2]) -> Option<String> {
    let limits = gpu.device.limits();
    let (cols, ff, count_of) = (model.cols, model.ff, model.experts);
    let (kinds, layers) = model.groups[0].clone();
    let layout = kk::Layout::new(cols, ff, kinds);
    let mut layer = vec![0u8; count_of * layout.bytes()];
    let mut file: Vec<Vec<u8>> = (0..3).map(|p| vec![0u8; model.matrix_bytes(kinds, p)]).collect();
    for e in 0..count_of {
        (0..3).for_each(|p| model.read(layers[0], e, p, &mut file[p]));
        kk::pack_expert([(&file[0], kinds[0]), (&file[1], kinds[1]), (&file[2], kinds[2])], cols, ff, &mut layer[e * layout.bytes()..][..layout.bytes()]);
    }
    let hot = gpu.weights(&layer);
    drop(layer);
    let mut r = Rng::new(17);
    let picks: Vec<Vec<usize>> = (0..COUNTS[2])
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
    // A piece's pairs by expert, then by position: each expert's first pair, and each pair's position.
    let pieces: Vec<(Vec<usize>, Vec<u32>)> = COUNTS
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
    let words = |v: &[u32]| gpu.weights(&v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    let columns = |n: usize, most: usize| -> Vec<u32> {
        let starts = &pieces[n].0;
        (0..count_of).flat_map(|e| (starts[e]..starts[e + 1]).step_by(most).flat_map(move |at| [(e * layout.expert) as u32, at as u32, (starts[e + 1] - at).min(most) as u32, 0])).collect()
    };
    let xrows: Vec<Buffer> = pieces.iter().map(|p| words(&p.1)).collect();
    let pairs: Vec<usize> = pieces.iter().map(|p| p.1.len()).collect();
    let own = words(&(0..pairs[2] as u32).collect::<Vec<u32>>());
    let x = gpu.weights(bytes(&crate::cpu::floats(COUNTS[2] * cols, 5)));
    let act = filled(gpu, pairs[2] * ff * 4, Fill::Floats(-1.0, 1.0), 6);
    let out = gpu.storage((pairs[2] * cols * 4) as u64);
    let by_rows = kinds[0] == Kq::Iq4xs; // as qwen4/quants.rs `by_rows` has it
    let (mut best, mut built) = (vec![], vec![]);
    for (name, kq, rows, inputs, at) in [("gate", kinds[1], ff, cols, layout.gate), ("down", kinds[2], cols, ff, 2 * layout.gate)] {
        let constants = vec![("ROWS", rows as f64), ("BLOCKS", (inputs / 256) as f64), ("AT", at as f64)];
        let down = name == "down";
        let xin = if down { &act } else { &x };
        // The columns of every number of pairs a column, and how many they are, by length of piece.
        let spans: std::cell::RefCell<Vec<(usize, Vec<(Buffer, u32)>)>> = Default::default();
        let count_at = |most: usize| -> Vec<u32> {
            let mut spans = spans.borrow_mut();
            if !spans.iter().any(|s| s.0 == most) {
                spans.push((most, (0..3).map(|n| columns(n, most)).map(|c| (words(&c), (c.len() / 4) as u32)).collect()));
            }
            spans.iter().find(|s| s.0 == most).expect("made").1.iter().map(|c| c.1).collect()
        };
        let pairs_built = if by_rows { rows_::ROW_PAIRS } else { kk::te() };
        let as_built = || {
            let (source, groups): (String, Groups) = match by_rows {
                true => {
                    let (c, [y, z]) = (count_at(pairs_built), rows_::rows_tiles(rows));
                    (rows_::experts_rows_for(kq, inputs, pairs_built), Box::new(move |n| (c[n], y, z)))
                }
                false => {
                    let c = count_at(pairs_built);
                    (kk::experts_many(kq), Box::new(move |n| kk::product_groups(rows, c[n] as usize, kk::RE, 1)))
                }
            };
            Candidate { name: format!("as built, {pairs_built} pairs a column"), shape: None, source, constants: constants.clone(), groups }
        };
        let of = |s: Reads| {
            let (c, [y, z]) = (count_at(s.positions), kr::tiles(s, rows));
            Candidate { name: s.to_string(), shape: Some(s), source: kr::by_expert(kq, inputs, s), constants: constants.clone(), groups: Box::new(move |n| (c[n], y, z)) }
        };
        let fits = |s: &Reads| s.fits(inputs) && s.runs_on(&limits) && rows % s.rows_a_group() == 0;
        let shapes: Vec<Reads> = match given.is_empty() {
            true => (if inputs >= 1024 { LONG } else { SHORT }).iter().map(|s| s.parse().expect("a shape")).collect(),
            false => given.iter().filter(|g| g.0 == name).map(|g| g.1).collect(),
        };
        println!("{name}: a layer's experts by expert, {} in {} ({rows} x {inputs}), {} pairs at 150 positions, {} at 512, {} at 1,024", if down { "down" } else { "up, which gate is like," }, kq.name(), pairs[0], pairs[1], pairs[2]);
        println!("{HEAD}");
        let macs = [0, 1, 2].map(|n| (pairs[n] * rows * inputs) as f64);
        let trial = |all: &[Candidate]| {
            let kernels = compiled(gpu, all);
            let spans = spans.borrow();
            let binds: Vec<Vec<BindGroup>> = (0..all.len())
                .map(|c| {
                    let columns = &spans.iter().find(|s| s.0 == all[c].shape.map_or(pairs_built, |s| s.positions)).expect("made").1;
                    (0..3).map(|n| gpu.bind(&kernels[c], &[&columns[n].0, &hot, xin, &out, if down { &own } else { &xrows[n] }])).collect()
                })
                .collect();
            let got = outcomes(gpu, all, &kernels, &binds, &out, pairs[0] * rows, rounds);
            show(all, &got, &registers(teller, all), macs);
            got
        };
        let (fastest, first) = search(&as_built, &of, &|s| fits(s), shapes, given.is_empty(), false, &limits, &trial);
        best.push(fastest);
        built.push(first);
    }
    // What the switch takes: both matrices' shapes, or neither.
    let each = |v: &[[f64; 3]]| [0, 1, 2].map(|n| (2.0 * v[0][n] + v[1][n]) * 1e6 / pairs[n] as f64);
    pair[0] = each(&built);
    match (best[0].0, best[1].0) {
        (Some(gate), Some(down)) => {
            pair[1] = each(&[best[0].1, best[1].1]);
            Some(format!("gate={gate},down={down}"))
        }
        _ => {
            pair[1] = pair[0];
            None
        }
    }
}

/// How fast a thread group reads and writes vec4 of workgroup memory, for the shapes that stage the input there.
fn staged_rate(gpu: &Gpu) {
    const KERNEL: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

var<workgroup> held: array<vec4<f32>, 1024>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let k = lane % 32u;
    for (var e = lane; e < 1024u; e += 64u) {
        held[e] = vec4<f32>(f32(id.x + e));
    }
    workgroupBarrier();
    var a = vec4<f32>(0.0);
    for (var i = 0u; i < 512u; i++) {
        let b = i * 256u;
LOADS    }
    out[id.x & 65535u] = a.x + a.y + a.z + a.w;
}
"#;
    let pool = gpu.stamps(2);
    let out = gpu.storage(65536 * 4);
    let rate = |at: &str| {
        let loads: String = (0..8).map(|v| format!("        a += held[({}) & 1023u];\n", at.replace("{v}", &v.to_string()))).collect();
        let kernel = gpu.kernel(&KERNEL.replace("LOADS", &loads), &[]);
        let bind = gpu.bind(&kernel, &[&out]);
        let (_, s) = timed(gpu, pool, 5, |enc| pass(enc, &[(&kernel, &bind, (2048, 1, 1))]));
        2048.0 * 64.0 * 4096.0 / s / 1e9
    };
    println!("reads of a vec4 of workgroup memory, G a second: 32 threads in a row {:.1}, every 128 bytes {:.1}, all the same {:.1}", rate("b + {v}u * 32u + k"), rate("b + {v}u + k * 8u"), rate("b + {v}u"));
}
