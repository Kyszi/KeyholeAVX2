//! The kernels of a written pass and of a draft step in shapes of their own (KEYHOLE_STEP_SHAPES, step_shapes.rs): for
//! runs of 1, 2, 4, 6 and 8 positions each kernel as built, in its default shape and in the shapes tried, on the
//! model's own matrices, read cold, every one checked for the bits of the kernel as built and timed in alternation
//! (search.rs `judge`). A shape is taken for a kernel where it is a clear win over the default at a length; one for
//! several lengths where it is within ONE of each one's fastest clear win.

use super::bench::{alternation, extreme, numbers, pass, read_back, same, Constants, Dispatch, Grid, Made, Stamps};
use super::{judge, line, step_shape, Plan, Proposal, Searched, Unit, TAKEN};
use crate::gguf::{self, Gguf};
use crate::gpu::{bytes, Gpu};
use crate::kernels;
use crate::kquant_kernels as kk;
use crate::kquant_wide::{self as kw, Dense};
use crate::kquants::Kq;
use crate::qwen4_kernels::{self as k, Tile};
use crate::step_shapes::{self, LENGTHS};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

/// The bytes of weights a timed run goes through at least, so that what it reads comes from memory.
const COLD: u64 = 160 << 20;

/// Seconds after which each piece of work is timed in one round, so that a slow card too is done within two minutes.
const SOON: u64 = 75;

/// One shape serves several lengths where it is within this of each one's fastest.
const ONE: f64 = 1.02;

/// How often a written pass has a run of each of LENGTHS (and of the lengths each stands for): a run of 4 counting for
/// three, as a session with the drafting head has them.
const RUNS: [f64; 5] = [1.0, 1.0, 3.0, 1.0, 1.0];

/// A pass's draft steps, each a step of the head.
const DRAFTS: f64 = 3.0;

/// The run lengths a shape chosen for a length of LENGTHS serves (step_shapes.rs): 4 serves 3 and 4, 6 serves 5 and 6,
/// 8 serves 7 and 8.
fn served(length: usize) -> Vec<usize> {
    let before = LENGTHS.iter().rev().find(|&&l| l < length).copied().unwrap_or(0);
    (before + 1..=length).collect()
}

/// How often a piece of work comes in a pass of the model, or in a draft step of the head.
#[derive(Clone, Copy, Debug)]
pub enum Uses {
    Pass(f64),
    Step(f64),
}

impl Uses {
    /// How often a written pass has it at runs of `length`: of all runs (RUNS), or in its draft steps.
    fn weight(self, length: usize) -> f64 {
        match self {
            Uses::Pass(n) => n * RUNS[LENGTHS.iter().position(|&l| l == length).unwrap_or(0)] / RUNS.iter().sum::<f64>(),
            Uses::Step(n) => n * DRAFTS,
        }
    }
}

/// A piece of work's buffers for one kernel of a way: the copy of its weights, whether the way is the kernel as built,
/// the kernel's place in the way, the run's length and the input (0 the random one, 1 the second); whether its matrix is
/// the turned one (kquant_kernels::turn).
struct Bind {
    turned: bool,
    copy: usize,
    built: bool,
    part: usize,
    count: usize,
    input: usize,
}

/// A piece of work to race: its name in the switch and in the lines; how often a pass has it; its copies in VRAM;
/// whether it has one shape for every length; its kernels as built and in a shape for a run of n positions (None where
/// the card cannot run that shape), stage 2's shapes for a length; its buffers; what puts back what it changes in place
/// for an input (each check zeroes what it must leave first); and what it must leave: buffers, words a position and
/// words besides.
struct Work<'w> {
    name: String,
    what: String,
    uses: Uses,
    copies: usize,
    one_shape: bool,
    built: &'w dyn Fn(usize) -> Vec<Dispatch>,
    shaped: &'w dyn Fn(&str, usize) -> Option<Vec<Dispatch>>,
    tried: &'w dyn Fn(usize) -> Vec<String>,
    binds: &'w dyn Fn(&Bind) -> Vec<Buffer>,
    reset: &'w dyn Fn(usize),
    out: Vec<(&'w Buffer, usize, usize)>,
}

/// What the search works with, and what it found.
struct Bench<'a, 'p> {
    gpu: &'a Gpu,
    stamps: Stamps<'a>,
    began: Instant,
    plan: Plan<'p>,
    names: Option<Vec<String>>,
    found: Vec<(Unit, Uses)>,
    kernels: usize,
    not_bits: Vec<String>,
}

/// The `Pos` of runs, each made once: of `count` positions, the first at `at`.
struct Positions<'a> {
    gpu: &'a Gpu,
    made: RefCell<HashMap<(usize, usize), Buffer>>,
}

impl<'a> Positions<'a> {
    fn new(gpu: &'a Gpu) -> Positions<'a> {
        Positions { gpu, made: Default::default() }
    }

    fn at(&self, at: usize, count: usize) -> Buffer {
        self.made
            .borrow_mut()
            .entry((at, count))
            .or_insert_with(|| {
                let p = self.gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
                self.gpu.queue.write_buffer(&p, 0, &k::pos(at, count));
                p
            })
            .clone()
    }
}

impl Bench<'_, '_> {
    /// Whether a piece of work of `name` is raced at all.
    fn named(&self, name: &str) -> bool {
        self.names.as_ref().is_none_or(|only| only.iter().any(|o| name.contains(o.as_str()))) && self.plan.only.as_ref().is_none_or(|only| only.iter().any(|o| o.0 == name))
    }

    fn floats(&self, n: usize) -> Buffer {
        self.gpu.storage(n as u64 * 4)
    }

    /// A buffer of `n` random numbers of about `scale`, as often below 0 as above.
    fn random(&self, n: usize, scale: f32, seed: u64) -> Buffer {
        self.gpu.weights(bytes(&numbers(n, scale, seed)))
    }

    /// A buffer of `n` inputs of extreme values (bench::extreme).
    fn extreme(&self, n: usize, seed: u64) -> Buffer {
        self.gpu.weights(bytes(&extreme(n, seed)))
    }

    /// Races `w` for a run of `count`: as built, its default, the known families' shapes and (stage 2) its own list,
    /// judged (search.rs `judge`); prints a line, and keeps what it found.
    fn race(&mut self, w: &Work, count: usize) {
        if !self.named(&w.name) || !self.plan.wanted(&w.name, count) {
            return;
        }
        let gpu = self.gpu;
        let default = step_shape(self.plan.defaults, &w.name, count);
        let mut shapes = self.plan.ways(&default, |text| step_shape(text, &w.name, count), || (w.tried)(count));
        shapes.retain(|s| (w.shaped)(s, count).is_some());
        let names: Vec<String> = std::iter::once(String::new()).chain(shapes).collect();
        let parts_of = |way: usize, n: usize| if way == 0 { (w.built)(n) } else { (w.shaped)(&names[way], n).expect("a shape the card runs") };
        let mut made = Made::default();
        let ways: Vec<Vec<Dispatch>> = (0..names.len()).map(|way| parts_of(way, count)).collect();
        let pipes: Vec<Vec<ComputePipeline>> = {
            let all: Vec<&Dispatch> = ways.iter().flatten().collect();
            let mut made_all = made.of(gpu, &all).into_iter();
            ways.iter().map(|way| made_all.by_ref().take(way.len()).collect()).collect()
        };
        let bind = |pipes: &[ComputePipeline], way: usize, copy: usize, n: usize, input: usize| -> Vec<BindGroup> {
            let (built, turned) = (way == 0, names[way].ends_with("/t"));
            pipes.iter().enumerate().map(|(part, pipe)| gpu.bind(pipe, &(w.binds)(&Bind { turned, copy, built, part, count: n, input }).iter().collect::<Vec<_>>())).collect()
        };
        let runs: Vec<Vec<Vec<BindGroup>>> = (0..names.len()).map(|way| (0..w.copies).map(|c| bind(&pipes[way], way, c, count, 0)).collect()).collect();
        let steps = |way: usize, copies: usize| -> Vec<(&ComputePipeline, &BindGroup, Grid)> { runs[way][..copies].iter().flat_map(|binds| pipes[way].iter().zip(binds).zip(&ways[way]).map(|((p, b), d)| (p, b, d.2))).collect() };
        // What a way leaves for a run of `n` of an input, from the first copy: what it must leave zeroed first, so that
        // what a kernel leaves out is not the one's before, then what it changes in place put back.
        let left = |pipes: &[ComputePipeline], parts: &[Dispatch], way: usize, n: usize, input: usize| -> Vec<Vec<u32>> {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            w.out.iter().for_each(|&(b, ..)| enc.clear_buffer(b, 0, None));
            gpu.queue.submit([enc.finish()]);
            (w.reset)(input);
            let binds = bind(pipes, way, 0, n, input);
            let steps: Vec<(&ComputePipeline, &BindGroup, Grid)> = pipes.iter().zip(&binds).zip(parts).map(|((p, b), d)| (p, b, d.2)).collect();
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            pass(&mut enc, &steps);
            gpu.queue.submit([enc.finish()]);
            w.out.iter().map(|&(b, per, besides)| read_back(gpu, &[], b, per * n + besides)).collect()
        };
        let want = left(&pipes[0], &ways[0], 0, count, 0);
        if !want.iter().all(|words| words.iter().any(|&v| v != 0)) {
            (self.plan.say)(format!("  {:<22} {count}: the kernel as built leaves nothing; not raced", w.what));
            return;
        }
        let mut right: Vec<bool> = (0..names.len()).map(|way| way == 0 || left(&pipes[way], &ways[way], way, count, 0).iter().zip(&want).all(|(a, b)| same(a, b))).collect();
        (w.reset)(0);
        let rounds = if self.began.elapsed().as_secs() < SOON { self.plan.rounds } else { 1 };
        let stamps = self.stamps.pool;
        let time = |set: &[usize]| -> Vec<f64> {
            let t = alternation(gpu, stamps, rounds, set.len(), |enc, i| pass(enc, &steps(set[i], w.copies)), |enc, i| pass(enc, &steps(set[i], w.copies)));
            t.iter().map(|t| t.0 * 1e6 / w.copies as f64).collect()
        };
        let mut us = time(&(0..names.len()).collect::<Vec<_>>());
        let d = names.iter().position(|s| !s.is_empty() && *s == default).unwrap_or(0);
        // The bits again at every length the shape serves, and on the second input: (length, input) -> as built's.
        let mut wants: HashMap<(usize, usize), Vec<Vec<u32>>> = HashMap::new();
        wants.insert((count, 0), want);
        let mut bits = |way: usize| -> bool {
            for n in served(count) {
                for input in [0, 1] {
                    let at = |way: usize, made: &mut Made| {
                        let parts = parts_of(way, n);
                        let pipes = made.of(gpu, &parts.iter().collect::<Vec<_>>());
                        left(&pipes, &parts, way, n, input)
                    };
                    if !wants.contains_key(&(n, input)) {
                        let want = at(0, &mut made);
                        wants.insert((n, input), want);
                    }
                    let got = at(way, &mut made);
                    if !got.iter().zip(&wants[&(n, input)]).all(|(a, b)| same(a, b)) {
                        return false;
                    }
                }
            }
            true
        };
        let (sure, default_right) = judge(&mut us, &mut right, d, w.one_shape, &mut |set| time(set), &mut bits);
        (w.reset)(0);
        self.kernels += made.count;
        let entry = |shape: &str| format!("{}{}={shape}", w.name, if w.one_shape { String::new() } else { format!("@{count}") });
        self.not_bits.extend((1..names.len()).filter(|&way| !right[way] && way != d).map(|way| entry(&names[way])));
        if !default_right {
            self.not_bits.push(format!("{} (the default)", entry(&default)));
        }
        let unit = Unit { kernel: w.name.clone(), length: count, shapes: names, us, right, sure, default: d, weight: w.uses.weight(count) };
        (self.plan.say)(line(&w.what, Some(count), &unit, self.plan.every));
        (self.plan.done)();
        self.found.push((unit, w.uses));
    }
}

/// A matrix of the model or the head: its packing and shape.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Matrix {
    typ: u32,
    rows: usize,
    cols: usize,
}

impl Matrix {
    fn q8(&self) -> bool {
        self.typ == gguf::Q8_0
    }

    /// Its product's name in the switch.
    fn name(&self) -> String {
        let format = match self.typ {
            gguf::Q8_0 => "q8",
            gguf::Q4_0 => "q4",
            gguf::BF16 => "bf",
            t => return step_shapes::name_of(Kq::of(t).expect("a K-quant"), self.rows, self.cols, false),
        };
        format!("{format}:{}x{}", self.rows, self.cols)
    }

    fn known(&self) -> bool {
        self.q8() || self.typ == gguf::Q4_0 || self.typ == gguf::BF16 || Kq::of(self.typ).is_some()
    }

    /// How far apart the rows of a workgroup of its product are, as the engine has them (PERIOD).
    fn period(&self) -> usize {
        match self.typ {
            gguf::Q8_0 => k::period(self.cols / 4),
            gguf::Q4_0 => k::period(self.cols / 8),
            _ => 1,
        }
    }

    /// Its product's kernel for `rows` rows and `positions` positions a workgroup, as built.
    fn plain(&self, rows: usize, positions: usize) -> String {
        match self.typ {
            gguf::Q8_0 => k::q8(rows, positions),
            gguf::Q4_0 => k::q4(rows, positions),
            _ => k::bf16s(rows, positions),
        }
    }

    /// The same in a shape.
    fn shaped(&self, tile: Tile) -> String {
        match self.typ {
            gguf::Q8_0 => k::q8_as(tile),
            gguf::Q4_0 => k::q4_as(tile),
            _ => k::bf16_as(tile),
        }
    }
}

/// Matrices by packing and shape, each with the tensors that make each of its copies.
type Found = BTreeMap<Matrix, Vec<Vec<String>>>;

/// The tensors `names`, one after another one matrix, into `found`, where the file has them.
fn find(found: &mut Found, g: &Gguf, names: Vec<String>) {
    if let Some(t) = g.tensors.get(&names[0]) {
        // (The shared expert's gate is one row, of one dimension.)
        let rows = names.iter().map(|n| g.tensors[n].dims.get(1).map_or(1, |&rows| rows as usize)).sum();
        // The routers, whose f32 weights all have a bf16's value, as the engine has them.
        let typ = if t.typ == gguf::F32 { gguf::BF16 } else { t.typ };
        found.entry(Matrix { typ, rows, cols: t.dims[0] as usize }).or_default().push(names);
    }
}

/// The stored rows of `names`, one after another, at most `most` of them, as the engine lays them out in VRAM.
fn packed(g: &Gguf, names: &[String], most: usize) -> Vec<u8> {
    let mut raw = vec![];
    for name in names {
        let t = &g.tensors[name];
        let mut file = std::fs::File::open(&t.file).expect("the model's file");
        raw.extend(g.bytes(&mut file, name, t.typ).expect("a tensor of the model"));
    }
    let t = &g.tensors[&names[0]];
    raw.truncate(most.saturating_mul(t.bytes() / t.dims[1] as usize));
    match t.typ {
        gguf::BF16 => return raw,
        gguf::F32 => {
            assert!(raw.chunks_exact(4).all(|w| w[0] == 0 && w[1] == 0), "a router whose weights are no bf16s");
            return raw.chunks_exact(4).flat_map(|w| [w[2], w[3]]).collect();
        }
        _ => {}
    }
    match Kq::of(t.typ) {
        Some(kq) => {
            let mut out = vec![0; kk::vram_bytes(kq, raw.len() / kq.block_bytes(), 256)];
            kk::pack(kq, &raw, &mut out);
            out
        }
        None => {
            let mut out = vec![0; raw.len()];
            kernels::split(&raw, &mut out, 2, if t.typ == gguf::Q8_0 { 32 } else { 16 });
            out
        }
    }
}

/// Copies of a matrix in VRAM, each a buffer of its own, over again until they fill COLD.
fn cold(gpu: &Gpu, copies: Vec<Vec<u8>>) -> Vec<Buffer> {
    let mut ws: Vec<Buffer> = copies.iter().map(|c| gpu.weights(c)).collect();
    let (size, own) = (ws[0].size(), ws.len());
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    while ws.len() as u64 * size < COLD && ws.len() < 96 {
        let more = gpu.storage(size);
        enc.copy_buffer_to_buffer(&ws[ws.len() % own], 0, &more, 0, size);
        ws.push(more);
    }
    gpu.queue.submit([enc.finish()]);
    ws
}

/// The shapes of a Q8_0 or Q4_0 product to try for runs of `count`: rows and positions a workgroup, steps ahead. `every`:
/// two and four rows a workgroup for a matrix of few rows too.
fn tiles(m: &Matrix, count: usize, every: bool) -> Vec<Tile> {
    let vectors = if m.typ == gguf::Q4_0 { 2 } else { 1 }; // of input a word of weights takes
    let steps = (m.cols / 4 / vectors).div_ceil(64);
    let mut all = vec![];
    for positions in if count == 1 { vec![1] } else { vec![count, count.div_ceil(2)] } {
        for rows in [1usize, 2, 4, 8] {
            for ahead in [2usize, 4, 8, 16, 32] {
                let registers = ahead * (4 * positions * vectors + 2 * rows) + rows * positions;
                // Few rows leave the card few workgroups: no more rows in one. And none that asks for little where it could ask for more.
                let fits = ahead <= steps && registers <= 170 && rows * positions <= 32 && (rows == 1 || m.rows >= 512 * rows || (every && rows <= 4));
                if fits && (ahead == steps || registers >= 24) {
                    all.push(Tile { rows, positions, ahead, four: None });
                }
            }
        }
        // Sixteen threads a row, each with four words at once.
        for (rows, group) in [(1usize, 64usize), (2, 64), (4, 64), (1, 128), (2, 128), (4, 128)] {
            for ahead in [1usize, 2, 4, 8] {
                let registers = ahead * (16 * positions * vectors + 5 * rows) + 4 * rows * positions;
                let groups = m.rows.div_ceil(rows * group / 16);
                if ahead <= steps && registers <= 200 && rows * positions <= 16 && groups >= 16 && (ahead == steps || registers >= 40) {
                    all.push(Tile { rows, positions, ahead, four: Some(group) });
                }
            }
        }
    }
    all
}

/// The shapes of a K-quant product of `rows` rows of `cols` to try for runs of `count` (`elements`: of a mixer's fused up
/// product, a row four of it), as far as the card has the workgroup memory and the subgroups for them.
fn denses(gpu: &Gpu, rows: usize, cols: usize, count: usize, elements: bool) -> Vec<Dense> {
    let units = cols / 32;
    let few = rows >= 65536; // the output matrix: each way takes long
    let mut all: Vec<String> = vec![];
    for t in if count == 1 { vec![1] } else { vec![count, count.div_ceil(2)] } {
        let mut add = |threads: usize, r: usize, rests: &[&str]| {
            if r * t <= threads {
                all.extend(rests.iter().map(|rest| format!("{threads}x{r}t{t}{rest}")));
            }
        };
        if units >= 32 {
            for r in if few { vec![2, 4] } else { vec![1, 2, 4, 8] } {
                add(32, r, if few { &["", "/local", "g128/local"] } else { &["", "/local", "g128/local", "g256/local"] });
            }
            if !few {
                add(32, 2, &["g128", "/gather"]);
                add(16, 2, &["", "/local"]);
            }
            if gpu.wave > 0 {
                add(32, 2, &["/pass", "g128/pass/local"]);
                add(32, 4, &["/pass", "g128/pass/local"]);
            }
        } else {
            for r in [1, 2, 4] {
                add(8, r, &["", "g32", "g128", "/gather"]);
                add(4, r, &[""]);
                if gpu.wave > 0 {
                    add(8, r, &["/pass"]);
                }
            }
            add(8, 8, &[""]);
            if !elements {
                [1, 2, 4].into_iter().for_each(|r| add(8, r, &["/local", "g128/local"]));
            }
        }
    }
    let mut seen: Vec<Dense> = vec![];
    for s in all.iter().map(|s| s.parse::<Dense>().unwrap_or_else(|e| panic!("{e}"))) {
        if dense_runs(gpu, &s, cols, elements) && !seen.contains(&s) {
            seen.push(s);
        }
    }
    seen
}

/// Whether the card runs a K-quant product in `s` over rows of `cols` (`elements`: a mixer's fused up product): the
/// workgroup's threads and memory, and the subgroup operations where it passes values between threads.
fn dense_runs(gpu: &Gpu, s: &Dense, cols: usize, elements: bool) -> bool {
    let limits = crate::tune::limits(gpu);
    let whole = s.many.is_none_or(|m| !elements && (cols / 32).min(32) % m.parts == 0); // a row's sums in even parts
    whole && s.memory(cols, elements) <= limits.max_compute_workgroup_storage_size as usize && s.wide.group <= limits.max_compute_invocations_per_workgroup as usize && (!s.wide.passes() || gpu.wave > 0)
}

/// Whether the card runs a product of Q8_0, Q4_0 or bf16 in `t`, as step_shapes' `too_large` has it.
fn tile_runs(gpu: &Gpu, t: &Tile) -> bool {
    let limits = crate::tune::limits(gpu);
    t.four.unwrap_or(64) <= limits.max_compute_invocations_per_workgroup as usize && t.rows * t.positions * t.four.unwrap_or(16) * 16 <= limits.max_compute_workgroup_storage_size as usize
}

/// A shape of `positions` positions a workgroup for runs of `count`: a step (a run of 1) has one position.
fn for_run(positions: usize, count: usize) -> bool {
    count > 1 || positions == 1
}

/// A matrix's product as the engine builds it for runs of `count`: kernel, constants, grid (qwen4.rs `product`, qwen4/open.rs
/// `prod_on`, qwen4/quants.rs `kproduct`).
fn built(m: &Matrix, count: usize) -> Dispatch {
    let (rows, cols) = (m.rows, m.cols);
    let Some(kq) = Kq::of(m.typ) else {
        let t = match count {
            1 | 2 | 4 => count,
            _ if rows >= 100_000 => 8,
            6 => 2,
            _ => 4,
        };
        let source = m.plain(1, t);
        let source = if t == 4 && rows <= 300 { k::ahead(&source, 4).unwrap_or(source) } else { source };
        return (source, vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64)], (count.div_ceil(t) as u32, 256, rows.div_ceil(256) as u32));
    };
    let constants = vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
    if kk::narrow_rows(cols) {
        let shape = kk::Shape { threads: 8, rows: 1 };
        return (kk::step_as(kq, cols, shape), constants, kk::groups_of(rows, count, kk::rows_a_group(shape)));
    }
    let (r, t) = if count == 1 { (1, 1) } else { kk::run_shape(rows, cols, count) };
    (kk::product(kq, r, t), constants, kk::product_groups(rows, count, r, t))
}

/// `grid` (whose x is the positions a workgroup takes) for a run of `count`.
fn run_of(grid: [u32; 3], count: usize) -> Grid {
    ((count as u32).div_ceil(grid[0]), grid[1], grid[2])
}

impl Bench<'_, '_> {
    /// The products of a matrix, whose copies are `copies`, for runs of each of `lengths`.
    fn products(&mut self, m: &Matrix, copies: Vec<Vec<u8>>, lengths: &[(usize, Uses)]) {
        let (rows, cols, gpu, name) = (m.rows, m.cols, self.gpu, m.name());
        if !self.named(&name) {
            return;
        }
        let turned: Option<Vec<Buffer>> = Kq::of(m.typ).filter(|&kq| self.plan.defaults.is_empty() && kk::turns(kq, rows, cols)).map(|kq| cold(gpu, copies.iter().map(|c| kk::turn(kq, rows, cols, c)).collect()));
        let ws = cold(gpu, copies);
        let xs = [self.random(8 * cols, 1.0, 5), self.extreme(8 * cols, 105)];
        let y = self.floats(8 * rows);
        let (period, pos, self_defaults) = (m.period(), Positions::new(gpu), self.plan.defaults);
        let shaped = |s: &str, count: usize| -> Option<Vec<Dispatch>> {
            match Kq::of(m.typ) {
                None => {
                    let t: Tile = s.parse().ok().filter(|t: &Tile| tile_runs(gpu, t) && for_run(t.positions, count))?;
                    Some(vec![(m.shaped(t), vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)], run_of(t.grid(rows, period), count))])
                }
                Some(kq) => {
                    let d: Dense = s.parse().ok().filter(|d: &Dense| dense_runs(gpu, d, cols, false) && for_run(d.positions, count) && (turned.is_some() || !d.many.is_some_and(|m| m.turned)))?;
                    Some(vec![(kw::product_for(kq, cols, d), vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)], run_of(d.grid(rows), count))])
                }
            }
        };
        let tried = |count: usize| -> Vec<String> {
            // kquant_many's form: a thread a row (or two, or four), each position's input read once for a subgroup. In every
            // shape, the turned matrix's too, for `kbench writes`; a card's search tries the one that won unturned.
            let every: &[(usize, usize, usize)] = &[(1, 64, 1), (1, 128, 2), (1, 256, 4), (1, 512, 8), (2, 64, 1), (2, 128, 2), (2, 256, 4), (2, 512, 8), (4, 256, 4), (4, 512, 8), (1, 512, 4), (1, 1024, 16)];
            let listed = if self_defaults.is_empty() { every } else { &every[11..] };
            let shape = |&(per, group, parts): &(usize, usize, usize)| format!("m{count}x{per}x{group}{}", if parts > 1 { format!("/w{parts}") } else { String::new() });
            let texts: Vec<String> = if cols >= 1024 && rows < 65536 && (count > 2 || self_defaults.is_empty()) { listed.iter().map(shape).collect() } else { vec![] };
            let many: Vec<Dense> = texts.iter().flat_map(|s| [Some(s.clone()), turned.as_ref().map(|_| format!("{s}/t"))]).flatten().filter_map(|s| s.parse().ok()).filter(|d| dense_runs(gpu, d, cols, false)).collect();
            match Kq::of(m.typ) {
                None => tiles(m, count, self_defaults.is_empty()).iter().map(|t| t.to_string()).collect(),
                Some(_) => denses(gpu, rows, cols, count, false).iter().chain(&many).map(|d| d.to_string()).collect(),
            }
        };
        let binds = |b: &Bind| vec![pos.at(0, b.count), if b.turned { turned.as_ref().expect("a matrix that turns")[b.copy].clone() } else { ws[b.copy].clone() }, xs[b.input].clone(), y.clone()];
        for &(count, uses) in lengths {
            let work = Work { name: name.clone(), what: name.clone(), uses, copies: ws.len(), one_shape: false, built: &|n: usize| vec![built(m, n)], shaped: &shaped, tried: &tried, binds: &binds, reset: &|_: usize| (), out: vec![(&y, rows, 0)] };
            self.race(&work, count);
        }
    }

    /// The shared expert's activation and down product: the two kernels as built, and in one.
    fn glus(&mut self, m: &Matrix, copies: Vec<Vec<u8>>, lengths: &[(usize, Uses)]) {
        let (rows, cols, gpu) = (m.rows, m.cols, self.gpu);
        let name = format!("glu{}:{rows}x{cols}", if m.q8() { 8 } else { 4 });
        if !self.named(&name) {
            return;
        }
        let ws = cold(gpu, copies);
        let gus = [self.random(8 * 2 * cols, 1.0, 5), self.extreme(8 * 2 * cols, 105)];
        let (act, y) = (self.floats(8 * cols), self.floats(8 * rows));
        let (period, pos) = (m.period(), Positions::new(gpu));
        let constants: Constants = vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
        let as_built = |count: usize| vec![(k::swiglu(), vec![("N", cols as f64)], (cols.div_ceil(64) as u32, count as u32, 1)), built(m, count)];
        let shaped = |s: &str, count: usize| -> Option<Vec<Dispatch>> {
            let t: Tile = s.parse().ok().filter(|t: &Tile| tile_runs(gpu, t) && for_run(t.positions, count))?;
            Some(vec![(k::glu_as(m.q8(), t), constants.clone(), run_of(t.grid(rows, period), count))])
        };
        let tried = |count: usize| -> Vec<String> { tiles(m, count, false).iter().map(|t| t.to_string()).collect() };
        let binds = |b: &Bind| -> Vec<Buffer> {
            match (b.built, b.part) {
                (true, 0) => vec![gus[b.input].clone(), act.clone()],
                (true, _) => vec![pos.at(0, b.count), ws[b.copy].clone(), act.clone(), y.clone()],
                _ => vec![pos.at(0, b.count), ws[b.copy].clone(), gus[b.input].clone(), y.clone()],
            }
        };
        for &(count, uses) in lengths {
            let work = Work { name: name.clone(), what: name.clone(), uses, copies: ws.len(), one_shape: false, built: &as_built, shaped: &shaped, tried: &tried, binds: &binds, reset: &|_: usize| (), out: vec![(&y, rows, 0)] };
            self.race(&work, count);
        }
    }

    /// A mixer's low-rank step, up product in a K-quant and output: the three kernels as built, and in one.
    fn ups(&mut self, m: &Matrix, copies: Vec<Vec<u8>>) {
        let (gpu, d, low, inject, uses) = (self.gpu, m.rows / 4, m.cols, 4usize, copies.len() as f64);
        let kq = Kq::of(m.typ).expect("a K-quant");
        let name = step_shapes::name_of(kq, m.rows, low, true);
        if !self.named(&name) {
            return;
        }
        let (ws, f, pos) = (cold(gpu, copies), |v: usize| v as f64, Positions::new(gpu));
        let cs = [self.random(8 * (low + inject), 4.0, 6), self.extreme(8 * (low + inject), 106)];
        let ns = [self.random(8 * 4 * d, 1.0, 7), self.extreme(8 * 4 * d, 107)];
        let (a, g_up, h, w) = (self.floats(8 * low), self.floats(8 * 4 * d), self.floats(8 * d), self.floats(8 * inject));
        let as_built = |count: usize| {
            vec![
                (k::lowrank(), vec![("LOW", f(low)), ("INJECT", f(inject)), ("ROW", f(low + inject))], ((low + inject).div_ceil(64) as u32, count as u32, 1)),
                built(m, count),
                (k::combine(), vec![("D", f(d))], (d.div_ceil(64) as u32, count as u32, 1)),
            ]
        };
        let constants: Constants = vec![("ROWS", f(4 * d)), ("BLOCKS", f(low / 256)), ("D", f(d)), ("CROW", f(low + inject)), ("INJECT", f(inject))];
        let shaped = |s: &str, count: usize| -> Option<Vec<Dispatch>> {
            let s: Dense = s.parse().ok().filter(|s: &Dense| dense_runs(gpu, s, low, true) && for_run(s.positions, count))?;
            Some(vec![(kw::mixer_up_for(kq, low, s), constants.clone(), run_of(s.elements(d), count))])
        };
        let tried = |count: usize| -> Vec<String> { denses(gpu, d, low, count, true).iter().map(|s| s.to_string()).collect() };
        let binds = |b: &Bind| -> Vec<Buffer> {
            let (c, n, p) = (&cs[b.input], &ns[b.input], pos.at(0, b.count));
            let list = match (b.built, b.part) {
                (true, 0) => vec![c, &a, &w],
                (true, 1) => vec![&p, &ws[b.copy], &a, &g_up],
                (true, _) => vec![n, &g_up, &h],
                _ => vec![&p, &ws[b.copy], c, &h, n, &w],
            };
            list.into_iter().cloned().collect()
        };
        for count in LENGTHS {
            let work = Work { name: name.clone(), what: name.clone(), uses: Uses::Pass(uses), copies: ws.len(), one_shape: false, built: &as_built, shaped: &shaped, tried: &tried, binds: &binds, reset: &|_: usize| (), out: vec![(&h, d, 0), (&w, inject, 0)] };
            self.race(&work, count);
        }
    }

    /// The two write-backs with four elements a thread. Their x is written in place: put back before each check.
    fn backs(&mut self, d: usize, experts: usize, layers: f64) {
        let (Some(moe), Some(mixer), gpu) = (k::after_moe_four(d), k::after_mixer_four(d), self.gpu) else { return };
        if !self.named("back") {
            return;
        }
        const COPIES: usize = 16;
        let f = |v: usize| v as f64;
        let x0 = [numbers(8 * 4 * d, 1.0, 11), numbers(8 * 4 * d, 64.0, 111)];
        let (x, n) = (self.floats(8 * 4 * d), self.floats(8 * 4 * d));
        let [fsh, vram, cpu, y] = [12, 13, 14, 15].map(|seed| self.random(8 * d, 0.01, seed));
        let (logits, w) = (self.random(8 * (experts + 1), 1.0, 16), self.random(8 * 4, 0.5, 17));
        let gammas: Vec<Buffer> = (0..COPIES as u64).map(|i| self.random(4 * d, 1.0, 20 + i)).collect();
        let reset = |input: usize| gpu.queue.write_buffer(&x, 0, bytes(&x0[input]));
        for count in LENGTHS {
            for (which, what) in ["back (after the MoE)", "back (after the mixer)"].into_iter().enumerate() {
                let (was, four, constants) = match which {
                    0 => (k::after_moe_at(d).expect("its width"), &moe, vec![("D", f(d)), ("EPS", 1e-6), ("FIRST", 0.0), ("GATE", f(experts))]),
                    _ => (k::after_mixer_at(d).expect("its width"), &mixer, vec![("D", f(d)), ("EPS", 1e-6)]),
                };
                let as_built = |n: usize| -> Vec<Dispatch> { vec![(was.clone(), constants.clone(), (4, n as u32, 1))] };
                let shaped = |s: &str, n: usize| -> Option<Vec<Dispatch>> { (s == "4").then(|| vec![(four.clone(), constants.clone(), (4, n as u32, 1))]) };
                let binds = |b: &Bind| -> Vec<Buffer> {
                    let list = match which {
                        0 => vec![&x, &fsh, &logits, &vram, &cpu, &w, &gammas[b.copy], &n],
                        _ => vec![&x, &y, &w, &gammas[b.copy], &n],
                    };
                    list.into_iter().cloned().collect()
                };
                let work = Work { name: "back".into(), what: what.into(), uses: Uses::Pass(layers), copies: COPIES, one_shape: true, built: &as_built, shaped: &shaped, tried: &|_: usize| vec!["4".to_string()], binds: &binds, reset: &reset, out: vec![(&x, 4 * d, 0), (&n, 4 * d, 0)] };
                self.race(&work, count);
            }
        }
    }

    /// The attention's scores and sums at position 2,036, where a query reads about all it ever reads, over copies of a
    /// layer's keys and values that fill COLD, as many as the model has attention layers at least: in a pass a layer's
    /// attention reads them after the other layers' weights, from memory.
    fn attention(&mut self, heads: usize, kv: usize, layers: usize) {
        const BLOCKS: usize = 512;
        const AT: usize = 2036;
        let (scores_name, class_name) = (format!("scores:{heads}x{kv}"), format!("class:{heads}x{kv}"));
        if !self.named(&scores_name) && !self.named(&class_name) {
            return;
        }
        let (f, most, g, attending, pos) = (|v: usize| v as f64, 4 * BLOCKS + 3, heads / kv, layers, Positions::new(self.gpu));
        let layers = layers.max(COLD.div_ceil((2048 * kv * 256 * 4) as u64) as usize);
        // KBENCH_KV16=1: keys and values in 16 bits, as the app has them past 131,072 positions (k::kv16).
        let half = std::env::var_os("KBENCH_KV16").is_some_and(|v| v != "0");
        let sixteen = |v: f32| -> u16 {
            let b = v.to_bits();
            let e = ((b >> 23) & 255) as i32 - 112;
            if e <= 0 { 0 } else { ((b >> 16) & 0x8000) as u16 | (e as u16) << 10 | ((b >> 13) & 1023) as u16 }
        };
        let laid = |s: u64| if half { self.gpu.weights(&numbers(2048 * kv * 256, 0.1, s).iter().flat_map(|&v| sixteen(v).to_le_bytes()).collect::<Vec<u8>>()) } else { self.random(2048 * kv * 256, 0.1, s) };
        let cache: Vec<[Buffer; 2]> = (0..layers as u64).map(|l| [30, 60].map(|s| laid(s + l))).collect();
        let qs = [self.random(8 * heads * 256, 2.0, 90), self.random(8 * heads * 256, 16.0, 190)];
        let chosen = self.floats(8 * BLOCKS);
        let given = [self.random(8 * heads * most, 1.0, 91), self.random(8 * heads * most, 8.0, 191)];
        let (scores, parts, sums) = (self.floats(8 * heads * most), self.floats(8 * heads * 4 * 256), self.floats(8 * heads));
        let constants: Constants = vec![("HEADS", f(heads)), ("KV", f(kv)), ("BUDGET", f(BLOCKS))];
        let one = |source: String, x: usize, z: usize, count: usize| -> Vec<Dispatch> { vec![(if half { k::kv16(source) } else { source }, constants.clone(), (x as u32, count as u32, z as u32))] };
        let scores_built = |n: usize| one(k::attend_scores(), k::attend_groups(heads, kv, BLOCKS), kv, n);
        let scores_shaped = |s: &str, n: usize| -> Option<Vec<Dispatch>> { s.parse::<usize>().ok().filter(|own| [1, 2, 4, 8].contains(own) && g % own == 0).map(|own| one(k::attend_scores_by(g, own), k::attend_scores_groups(g, BLOCKS, own), kv, n)) };
        let scores_tried = |_: usize| -> Vec<String> { [1usize, 2, 4, 8].iter().filter(|own| g % **own == 0).map(|own| own.to_string()).collect() };
        let scores_binds = |b: &Bind| vec![pos.at(AT, b.count), qs[b.input].clone(), cache[b.copy][0].clone(), chosen.clone(), scores.clone()];
        let class_built = |n: usize| one(k::attend_class(BLOCKS, 32), 4 * heads, 1, n);
        let class_shaped = |s: &str, n: usize| -> Option<Vec<Dispatch>> {
            // `/p`, to time a kernel's part before its values (its sums then wrong): of the values the first alone.
            let (s, cut) = s.strip_suffix("/p").map_or((s, false), |s| (s, true));
            let (s, early) = s.strip_suffix('e').map_or((s, false), |s| (s, true));
            let (own, ahead) = s.split_once('a').and_then(|(o, a)| Some((o.parse::<usize>().ok()?, a.parse::<usize>().ok()?)))?;
            ([1, 2, 4].contains(&own) && [8, 16, 32].contains(&ahead) && g % own == 0).then(|| one(if early { k::attend_class_early(BLOCKS, ahead) } else if cut { k::attend_class_by(BLOCKS, ahead, own).replace("let count = (n + 3u - r) / 4u;", "let count = min((n + 3u - r) / 4u, 1u);") } else { k::attend_class_by(BLOCKS, ahead, own) }, 4 * heads / own, 1, n))
        };
        let every = self.plan.every;
        let class_tried = |_: usize| -> Vec<String> { [(1usize, 32usize), (1, 16), (1, 8), (2, 32), (2, 16), (2, 8), (4, 32), (4, 16), (4, 8)].iter().filter(|s| g % s.0 == 0).map(|(own, ahead)| format!("{own}a{ahead}")).chain(["1a16e", "1a32e"].map(String::from)).chain(every.then(|| "1a16/p".to_string())).collect() };
        let class_binds = |b: &Bind| vec![pos.at(AT, b.count), cache[b.copy][1].clone(), chosen.clone(), given[b.input].clone(), parts.clone(), sums.clone()];
        for count in LENGTHS {
            let work = Work { name: scores_name.clone(), what: "scores".into(), uses: Uses::Pass(attending as f64), copies: layers, one_shape: true, built: &scores_built, shaped: &scores_shaped, tried: &scores_tried, binds: &scores_binds, reset: &|_: usize| (), out: vec![(&scores, heads * most, 0)] };
            self.race(&work, count);
            let work = Work { name: class_name.clone(), what: "class".into(), uses: Uses::Pass(attending as f64), copies: layers, one_shape: true, built: &class_built, shaped: &class_shaped, tried: &class_tried, binds: &class_binds, reset: &|_: usize| (), out: vec![(&parts, heads * 4 * 256, 0), (&sums, heads, 0)] };
            self.race(&work, count);
        }
    }

    /// The delta rule's relay with 2 and 8 threads a column beside 4, over the states of as many layers as the model has.
    fn delta(&mut self, keys: usize, values: usize, layers: usize) {
        const DK: usize = 128;
        if !self.named("delta") || layers == 0 {
            return;
        }
        let (gpu, f, pos) = (self.gpu, |v: usize| v as f64, Positions::new(self.gpu));
        let (row, channels, one) = ((2 * keys + 2 * values) * DK + 2 * values, (2 * keys + values) * DK, values * DK * DK);
        let us = [self.random(8 * channels, 0.5, 41), self.random(8 * channels, 4.0, 141)];
        let ps = [self.random(8 * row, 0.5, 42), self.random(8 * row, 4.0, 142)];
        let below: Vec<f32> = numbers(values, 0.5, 43).iter().map(|v| -v.abs()).collect();
        let (a_neg, dt, gamma) = (gpu.weights(bytes(&below)), self.random(values, 1.0, 44), self.random(DK, 1.0, 45));
        // Two copies of a state each: a run reads the first and writes the second.
        let start = [numbers(one, 0.02, 46), vec![0.0; one]].concat();
        let states: Vec<Buffer> = (0..layers).map(|_| gpu.weights(bytes(&start))).collect();
        let reset = |_: usize| gpu.queue.write_buffer(&states[0], 0, bytes(&start));
        let (out, saved) = (self.floats(8 * values * DK), self.floats(8 * values * (2 * DK + 2)));
        let constants: Constants = vec![("KEYS", f(keys)), ("VALUES", f(values)), ("EPS", 1e-6), ("SCALE", (1.0 / (DK as f64).sqrt()) as f32 as f64), ("ROW", f(row)), ("COPIES", 2.0), ("SLOT_OF", 8.0)];
        let most = crate::tune::limits(gpu).max_compute_invocations_per_workgroup as usize;
        let way = |groups: usize| -> Vec<Dispatch> { vec![(k::delta_relay_once(groups), constants.clone(), (values as u32, 1, 1))] };
        let shaped = |s: &str, _: usize| -> Option<Vec<Dispatch>> { s.parse::<usize>().ok().filter(|n| [2, 4, 8].contains(n) && n * DK <= most).map(way) };
        let tried = |_: usize| -> Vec<String> { [2usize, 8].iter().filter(|n| **n * DK <= most).map(|n| n.to_string()).collect() };
        let binds = |b: &Bind| -> Vec<Buffer> {
            let p = pos.at(100, b.count);
            [&p, &us[b.input], &ps[b.input], &a_neg, &dt, &gamma, &states[b.copy], &out, &saved].map(|b| b.clone()).to_vec()
        };
        for count in LENGTHS {
            let work = Work { name: "delta".into(), what: "delta".into(), uses: Uses::Pass(layers as f64), copies: layers, one_shape: true, built: &|_: usize| way(4), shaped: &shaped, tried: &tried, binds: &binds, reset: &reset, out: vec![(&out, values * DK, 0), (&states[0], 0, 2 * one)] };
            self.race(&work, count);
        }
    }
}

/// The matrices of a pass and of a draft step, from the files' headers.
struct Lists {
    pass: Found,
    ups: Found,
    glus: Found,
    step: Found,
    /// The head's eh_proj in two halves by columns, its tensor's name.
    eh: Option<(Matrix, String)>,
    head_down: Option<(Matrix, String)>,
    head_output: Option<Matrix>,
    layers: usize,
    attending: usize,
    d: usize,
    experts: usize,
}

fn lists(model: &Gguf, head: Option<&Gguf>) -> Lists {
    let int = |name: &str| model.ints.get(&format!("qwen4exp.{name}")).copied().unwrap_or(0) as usize;
    let layers = int("block_count") - int("nextn_predict_layers");
    let (d, experts) = (model.tensors["token_embd.weight"].dims[0] as usize, model.tensors["blk.0.ffn_gate_exps.weight"].dims[2] as usize);
    let (mut pass, mut ups, mut glus, mut step): (Found, Found, Found, Found) = Default::default();
    // The matrices of a pass, each layer's a copy: a pass reads as many as there are.
    for l in 0..layers {
        let named = |parts: &[&str]| parts.iter().map(|p| format!("blk.{l}.{p}.weight")).collect::<Vec<String>>();
        // A projection whose parts are in two packings is a product of each as the load has them (qwen4/open.rs
        // `ByPacking`): attn_q beside attn_k and attn_v, attn_qkv_gate beside a BF16 ssm_beta_alpha; beside a K-quant
        // attn_qkv_gate a Q8_0 ssm_beta_alpha takes no shape (its product is the plain one, `ba8`).
        let typ = |part: &str| model.tensors.get(&format!("blk.{l}.{part}.weight")).map(|t| t.typ);
        let k_quant = typ("attn_qkv_gate").is_some_and(|t| Kq::of(t).is_some());
        let linear_in: &[&[&str]] = match (k_quant, typ("ssm_beta_alpha") == Some(gguf::BF16)) {
            (_, true) => &[&["attn_qkv_gate"], &["ssm_beta_alpha"]],
            (true, false) => &[&["attn_qkv_gate"]],
            (false, false) => &[&["attn_qkv_gate", "ssm_beta_alpha"]],
        };
        let attention: &[&[&str]] = if typ("attn_q") == typ("attn_k") { &[&["attn_q", "attn_k", "attn_v"]] } else { &[&["attn_q"], &["attn_k", "attn_v"]] };
        for parts in linear_in.iter().chain(attention) {
            find(&mut pass, model, named(parts));
        }
        for parts in [&["hc_attn_down_inject"][..], &["hc_ffn_down_inject"], &["ssm_out"], &["attn_output"], &["ffn_gate_shexp", "ffn_up_shexp"], &["ffn_gate_inp", "ffn_gate_inp_shexp"], &["indexer.q_proj", "indexer.k_proj"], &["ple_key", "ple_value"]] {
            find(&mut pass, model, named(parts));
        }
        ["hc_attn_up", "hc_ffn_up"].into_iter().for_each(|up| find(&mut ups, model, named(&[up])));
        find(&mut glus, model, named(&["ffn_down_shexp"]));
    }
    ["output_hc_down.weight", "output.weight"].into_iter().for_each(|name| find(&mut pass, model, vec![name.to_string()]));
    pass.retain(|m, _| m.known());
    glus.retain(|m, _| m.q8());
    ups.retain(|m, _| Kq::of(m.typ).is_some());
    let (mut eh, mut head_down, mut head_output) = (None, None, None);
    // A draft step's matrices: the head's own, at the sizes the app has (a list of 32,768 tokens, the control tokens and
    // room for 4,096).
    if let Some(head) = head {
        let l = head.ints.get("qwen4exp.block_count").map_or(0, |&n| n as usize).saturating_sub(1);
        for parts in [&["hc_attn_down_inject"][..], &["hc_ffn_down_inject"], &["nextn.hc_head_down"], &["attn_q", "attn_k", "attn_v"], &["attn_output"], &["ffn_gate_shexp", "ffn_up_shexp"], &["ffn_gate_inp", "ffn_gate_inp_shexp"], &["indexer.q_proj", "indexer.k_proj"]] {
            find(&mut step, head, parts.iter().map(|p| format!("blk.{l}.{p}.weight")).collect());
        }
        step.retain(|m, _| m.known());
        // Its eh_proj in two halves by columns, the embedding's and the four streams' (qwen4/open.rs).
        let name = format!("blk.{l}.nextn.eh_proj.weight");
        if let Some(t) = head.tensors.get(&name) {
            let m = Matrix { typ: t.typ, rows: t.dims[1] as usize, cols: t.dims[0] as usize / 2 };
            eh = (!m.q8() && m.known()).then_some((m, name));
        }
        let name = format!("blk.{l}.ffn_down_shexp.weight");
        if let Some(t) = head.tensors.get(&name) {
            let m = Matrix { typ: t.typ, rows: t.dims[1] as usize, cols: t.dims[0] as usize };
            head_down = m.known().then_some((m, name));
        }
        if let Some(t) = head.tensors.get("output.weight") {
            let list = (0..model.tokens.len()).filter(|&t| t < 32_768 || matches!(model.token_types.get(t), Some(3 | 4))).count() + 4096;
            let m = Matrix { typ: t.typ, rows: list.min(t.dims[1] as usize), cols: t.dims[0] as usize };
            head_output = m.known().then_some(m);
        }
    }
    let attending = (0..layers).filter(|l| model.tensors.contains_key(&format!("blk.{l}.attn_q.weight"))).count();
    Lists { pass, ups, glus, step, eh, head_down, head_output, layers, attending, d, experts }
}

/// The kernels the search races, by name and length, from the files' headers (search.rs's count of its work).
pub fn units(model: &super::model::Model, head: Option<&Gguf>) -> Vec<(String, usize)> {
    let l = lists(&model.g, head);
    let int = |name: &str| model.g.ints.get(&format!("qwen4exp.{name}")).copied().unwrap_or(0) as usize;
    let mut all: Vec<(String, usize)> = vec![];
    let every = |name: String, all: &mut Vec<(String, usize)>| LENGTHS.iter().for_each(|&n| all.push((name.clone(), n)));
    l.pass.keys().for_each(|m| every(m.name(), &mut all));
    l.glus.keys().for_each(|m| every(format!("glu8:{}x{}", m.rows, m.cols), &mut all));
    l.ups.keys().for_each(|m| every(step_shapes::name_of(Kq::of(m.typ).expect("a K-quant"), m.rows, m.cols, true), &mut all));
    if k::after_moe_four(l.d).is_some() {
        LENGTHS.iter().for_each(|&n| all.extend([("back".to_string(), n), ("back".to_string(), n)]));
    }
    let (heads, kv) = (int("attention.head_count"), int("attention.head_count_kv"));
    every(format!("scores:{heads}x{kv}"), &mut all);
    every(format!("class:{heads}x{kv}"), &mut all);
    if l.layers > l.attending {
        every("delta".into(), &mut all);
    }
    l.step.keys().for_each(|m| all.push((m.name(), 1)));
    if let Some((m, _)) = &l.eh {
        all.extend([(m.name(), 1), (m.name(), 4)]);
    }
    if let Some((m, _)) = &l.head_down {
        all.push((format!("glu{}:{}x{}", if m.q8() { 8 } else { 4 }, m.rows, m.cols), 1));
    }
    if let Some(m) = &l.head_output {
        all.push((m.name(), 1));
    }
    all
}

/// Options of `kbench writes` beyond the search's: names to race alone (`only=`).
pub struct Own {
    pub names: Option<Vec<String>>,
}

/// Races the kernels of a written pass and of a draft step of the model `model` (and of the head `head`) as `plan`
/// asks (search.rs), and settles what they found (`settle`).
pub fn search(gpu: &Gpu, model: &super::model::Model, head: Option<&Gguf>, plan: Plan) -> Searched {
    search_with(gpu, &model.g, head, plan, Own { names: None })
}

/// `search` with the options of `kbench writes`.
pub fn search_with(gpu: &Gpu, model: &Gguf, head: Option<&Gguf>, plan: Plan, own: Own) -> Searched {
    let l = lists(model, head);
    let int = |name: &str| model.ints.get(&format!("qwen4exp.{name}")).copied().unwrap_or(0) as usize;
    let mut b = Bench { stamps: Stamps::new(gpu, 2), gpu, began: Instant::now(), plan, names: own.names, found: vec![], kernels: 0, not_bits: vec![] };
    (b.plan.say)("the model's matrices; the shared expert's activation and down product (glu), the mixers' low-rank step, up product and output (up), the write-backs (back), the attention (scores, class), the delta rule:".into());
    for (m, names) in &l.pass {
        if b.named(&m.name()) {
            let copies = names.iter().map(|names| packed(model, names, usize::MAX)).collect();
            b.products(m, copies, &LENGTHS.map(|n| (n, Uses::Pass(names.len() as f64))));
        }
    }
    for (m, names) in &l.glus {
        if b.named(&format!("glu8:{}x{}", m.rows, m.cols)) {
            b.glus(m, names.iter().map(|names| packed(model, names, usize::MAX)).collect(), &LENGTHS.map(|n| (n, Uses::Pass(names.len() as f64))));
        }
    }
    for (m, names) in &l.ups {
        if b.named(&step_shapes::name_of(Kq::of(m.typ).expect("a K-quant"), m.rows, m.cols, true)) {
            b.ups(m, names.iter().map(|names| packed(model, names, usize::MAX)).collect());
        }
    }
    b.backs(l.d, l.experts, l.layers as f64);
    b.attention(int("attention.head_count"), int("attention.head_count_kv"), l.attending);
    b.delta(int("ssm.group_count"), int("ssm.time_step_rank"), l.layers - l.attending);
    if let Some(head) = head {
        (b.plan.say)("the drafting head's matrices, a draft step's:".into());
        for (m, names) in &l.step {
            if b.named(&m.name()) {
                b.products(m, names.iter().map(|names| packed(head, names, usize::MAX)).collect(), &[(1, Uses::Step(names.len() as f64))]);
            }
        }
        if let Some((m, eh)) = &l.eh {
            if b.named(&m.name()) {
                let t = &head.tensors[eh];
                let mut file = std::fs::File::open(&t.file).expect("the head's file");
                let stored = head.bytes(&mut file, eh, t.typ).expect("a tensor of the head");
                let side = m.cols / 32 * 18;
                let halves = [0, side].map(|from| {
                    let rows: Vec<u8> = stored.chunks_exact(2 * side).flat_map(|row| &row[from..from + side]).copied().collect();
                    let mut out = vec![0; rows.len()];
                    kernels::split(&rows, &mut out, 2, 16);
                    out
                });
                b.products(m, halves.to_vec(), &[(1, Uses::Step(1.0)), (4, Uses::Step(1.0))]);
            }
        }
        if let Some((m, down)) = &l.head_down {
            b.glus(m, vec![packed(head, std::slice::from_ref(down), usize::MAX)], &[(1, Uses::Step(1.0))]);
        }
        if let Some(m) = &l.head_output {
            if b.named(&m.name()) {
                b.products(m, vec![packed(head, &["output.weight".to_string()], m.rows)], &[(1, Uses::Step(1.0))]);
            }
        }
    }
    let base = if b.plan.defaults.is_empty() { "as built" } else { "at the defaults" };
    let units: Vec<Unit> = b.found.iter().map(|f| f.0.clone()).collect();
    let (proposals, chosen) = settle(&units, None);
    let (saved, step) = taken(&b.found, &chosen);
    let mut notes = vec![format!("what these take a pass by its positions, ms {base} and in the shapes taken: {}", saved.iter().map(|(n, ms)| format!("{n}: {:.2} and {:.2}", ms[0], ms[1])).collect::<Vec<_>>().join("; "))];
    if head.is_some() {
        notes.push(format!("a draft step's matrices, us: {:.0} and {:.0}", step[0], step[1]));
    }
    Searched { units, proposals, kernels: b.kernels, not_bits: b.not_bits, notes }
}

/// Whether a kernel has one shape for every length: those named for no matrix, and the attention's.
fn one_shape(name: &str) -> bool {
    !name.contains(':') || name.starts_with("scores") || name.starts_with("class")
}

/// `chosen` (kernels by name and length) with every length of a kernel that has one shape for every length.
pub fn every_length(chosen: Vec<(String, usize)>) -> Vec<(String, usize)> {
    let mut all: Vec<(String, usize)> = vec![];
    for (name, length) in chosen {
        let lengths = if one_shape(&name) { LENGTHS.to_vec() } else { vec![length] };
        for n in lengths {
            if !all.iter().any(|a| a.0 == name && a.1 == n) {
                all.push((name.clone(), n));
            }
        }
    }
    all
}

/// The proposals for the kernels raced (of `only`'s names and lengths alone, where it is given), and the shape each
/// takes by name and length.
///
/// A kernel with one shape for every length (no matrix in its name, and the attention's) takes the shape whose time over
/// the lengths, as weighted, is at most TAKEN of the default's and whose bits are right at every length. One of a
/// matrix takes, at each length, the clear wins (search.rs `judge`) within ONE of the fastest of them; then as few shapes
/// as cover those lengths, the one that serves most first.
pub fn settle(found: &[Unit], only: Option<&[(String, usize)]>) -> (Vec<Proposal>, Vec<(String, usize, String)>) {
    let mut names: Vec<&str> = vec![];
    found.iter().for_each(|f| if !names.contains(&f.kernel.as_str()) { names.push(&f.kernel) });
    let all: f64 = found.iter().map(|f| f.share()).sum();
    let wanted = |name: &str, n: usize| only.is_none_or(|only| only.iter().any(|o| o.0 == name && o.1 == n));
    // [length]: by shape, us as weighted, whether right in all and sure in all, of every piece of work of the name and
    // length (the shapes all of them have); and the default's shape.
    #[derive(Clone)]
    struct Merged {
        ways: Vec<(String, f64, bool, bool)>,
        default: String,
    }
    let of = |name: &str| -> BTreeMap<usize, Merged> {
        let mut by: BTreeMap<usize, Merged> = BTreeMap::new();
        for u in found.iter().filter(|f| f.kernel == name) {
            let ways: Vec<(String, f64, bool, bool)> = (0..u.shapes.len()).map(|w| (u.shapes[w].clone(), u.weight * u.us[w], u.right[w], u.sure[w])).collect();
            match by.get_mut(&u.length) {
                None => _ = by.insert(u.length, Merged { ways, default: u.shapes[u.default].clone() }),
                Some(m) => {
                    m.ways.retain(|(s, ..)| ways.iter().any(|w| &w.0 == s));
                    for w in m.ways.iter_mut() {
                        let o = ways.iter().find(|o| o.0 == w.0).expect("kept above");
                        (w.1, w.2, w.3) = (w.1 + o.1, w.2 && o.2, w.3 && o.3);
                    }
                }
            }
        }
        by
    };
    let us = |m: &Merged, shape: &str| m.ways.iter().find(|w| w.0 == shape).map(|w| w.1);
    let (mut proposals, mut chosen): (Vec<Proposal>, Vec<(String, usize, String)>) = (vec![], vec![]);
    let written = |s: &str| if s.is_empty() { "built".to_string() } else { s.to_string() };
    for name in names {
        let lengths = of(name);
        if one_shape(name) {
            if !lengths.keys().any(|&n| wanted(name, n)) {
                continue;
            }
            let total = |shape: &str| lengths.values().map(|m| m.ways.iter().find(|w| w.0 == shape && w.2).map(|w| w.1)).sum::<Option<f64>>();
            let base: f64 = lengths.values().map(|m| us(m, &m.default).unwrap_or(0.0)).sum();
            let first = lengths.values().next().map(|m| m.default.clone()).unwrap_or_default();
            let best = lengths.values().next().into_iter().flat_map(|m| m.ways.iter()).filter(|w| w.0 != first).filter_map(|w| total(&w.0).map(|t| (w.0.clone(), t))).min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((shape, t)) = best.filter(|b| b.1 <= TAKEN * base) {
                proposals.push(Proposal { part: super::Part::Step, entry: format!("{name}={}", written(&shape)), default_us: base, us: t, share: base / all });
                lengths.keys().for_each(|&n| chosen.push((name.to_string(), n, shape.clone())));
            }
            continue;
        }
        let mut open: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for (&n, m) in lengths.iter().filter(|(&n, _)| wanted(name, n)) {
            let best = m.ways.iter().filter(|w| w.2 && w.3).map(|w| w.1).fold(f64::MAX, f64::min);
            let ok: Vec<String> = m.ways.iter().filter(|w| w.2 && w.3 && w.1 <= ONE * best).map(|w| w.0.clone()).collect();
            if !ok.is_empty() {
                open.insert(n, ok);
            }
        }
        while !open.is_empty() {
            let shapes: Vec<&String> = open.values().flatten().collect();
            let serves = |s: &String| open.iter().filter(|(_, ok)| ok.contains(s)).map(|(&n, _)| n).collect::<Vec<usize>>();
            let cost = |s: &String| serves(s).iter().map(|n| us(&lengths[n], s).unwrap_or(f64::MAX)).sum::<f64>();
            let best = shapes.iter().max_by(|a, b| serves(a).len().cmp(&serves(b).len()).then(cost(b).total_cmp(&cost(a)))).copied().expect("a shape").clone();
            let served = serves(&best);
            let (base, t): (f64, f64) = served.iter().map(|n| (us(&lengths[n], &lengths[n].default).unwrap_or(0.0), us(&lengths[n], &best).unwrap_or(0.0))).fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            served.iter().for_each(|n| {
                open.remove(n);
                chosen.push((name.to_string(), *n, best.clone()));
            });
            let at = if served == LENGTHS { String::new() } else { format!("@{}", served.iter().map(|n| n.to_string()).collect::<Vec<_>>().join("+")) };
            proposals.push(Proposal { part: super::Part::Step, entry: format!("{name}{at}={}", written(&best)), default_us: base, us: t, share: base / all });
        }
    }
    (proposals, chosen)
}

/// What the kernels take with the shapes `chosen`: ms a pass of the model's layers by length of run, at the defaults
/// and with them; us a draft step's, the same.
fn taken(found: &[(Unit, Uses)], chosen: &[(String, usize, String)]) -> (BTreeMap<usize, [f64; 2]>, [f64; 2]) {
    let (mut saved, mut step): (BTreeMap<usize, [f64; 2]>, [f64; 2]) = Default::default();
    for (u, uses) in found {
        let default = u.us[u.default];
        let fast = chosen.iter().find(|c| c.0 == u.kernel && c.1 == u.length).and_then(|c| u.us_of(&c.2)).unwrap_or(default);
        match uses {
            Uses::Pass(n) => {
                let ms = saved.entry(u.length).or_default();
                (ms[0], ms[1]) = (ms[0] + n * default / 1e3, ms[1] + n * fast / 1e3);
            }
            Uses::Step(n) => (step[0], step[1]) = (step[0] + n * default, step[1] + n * fast),
        }
    }
    (saved, step)
}
