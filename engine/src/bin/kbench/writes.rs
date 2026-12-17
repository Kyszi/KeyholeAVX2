//! The kernels of a written pass in other shapes (`kbench writes MODEL [HEAD] [ROUNDS] [only=NAMES] [all]`): for runs of
//! 1, 2, 4, 6 and 8 positions each kernel as the engine has it and in the shapes KEYHOLE_STEP_SHAPES takes
//! (keyhole_engine::step_shapes), on the model's own matrices, read cold, every one checked for the bits of the kernel
//! as built and timed in alternation; those within a few hundredths of as built timed again. It prints each kernel's
//! time as built and in its fastest shapes (with `all`, in every shape), what the shapes taken save a pass, and the
//! variable's value for them: a shape where it is at least TAKEN faster than as built, one for several lengths where it
//! is within ONE of each one's fastest. And first what a draft step's dispatches cost by how they are recorded (calls.rs).

use crate::kq::{alternation, pass, read_back};
use crate::model::Rng;
use keyhole_engine::calls;
use keyhole_engine::gguf::{self, Gguf};
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::kquant_kernels as kk;
use keyhole_engine::kquant_wide::{self as kw, Dense};
use keyhole_engine::kquants::Kq;
use keyhole_engine::qwen4_kernels::{self as k, Tile};
use keyhole_engine::step_shapes::{self, LENGTHS};
use keyhole_engine::{kernels, sources};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

type Constants = Vec<(&'static str, f64)>;
type Grid = (u32, u32, u32);

/// A kernel's source, its constants and its grid.
type Part = (String, Constants, Grid);

/// The bytes of weights a timed run goes through at least, so that what it reads comes from memory.
const COLD: u64 = 160 << 20;

/// Seconds after which each piece of work is timed in one round, so that a slow card too is done within two minutes.
const SOON: u64 = 75;

/// A shape is taken where it is at least this much faster than as built.
const TAKEN: f64 = 0.97;

/// One shape serves several lengths where it is within this of each one's fastest.
const ONE: f64 = 1.02;

/// A way to do a piece of work: its name in the switch (none: as built), its kernels in order.
struct Way {
    shape: Option<String>,
    parts: Vec<Part>,
}

/// `parts` compiled, as many at a time as the processor has threads, up to 16.
fn compiled(gpu: &Gpu, parts: &[&Part]) -> Vec<ComputePipeline> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let made: Vec<OnceLock<ComputePipeline>> = parts.iter().map(|_| Default::default()).collect();
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(8, |n| n.get()).min(16) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((source, constants, _)) = parts.get(i) else { break };
                let _ = made[i].set(gpu.kernel(source, constants));
            });
        }
    });
    made.into_iter().map(|m| m.into_inner().expect("compiled")).collect()
}

/// What the benchmark works with, and what it found.
struct Bench<'a> {
    gpu: &'a Gpu,
    stamps: ash::vk::QueryPool,
    began: std::time::Instant,
    rounds: usize, // (one once the benchmark has run for SOON)
    only: Option<Vec<String>>,
    every: bool,       // every shape's time printed
    found: Vec<Timed>, // every piece of work's times
    kernels: usize,
}

/// A piece of work's times for a run of `count`: by its name in the switch (several of one name are one kernel's), how
/// often a pass or a draft step has it, us by shape ("" as built) of the ways that give the bits.
struct Timed {
    name: String,
    count: usize,
    uses: Uses,
    times: Vec<(String, f64)>,
}

/// How often a piece of work comes in a pass of the model, or in a draft step of the head.
#[derive(Clone, Copy)]
enum Uses {
    Pass(f64),
    Step(f64),
}

impl Bench<'_> {
    fn wanted(&self, name: &str) -> bool {
        self.only.as_ref().is_none_or(|only| only.iter().any(|o| name.contains(o.as_str())))
    }

    /// Times `ways` of one piece of work (the first as built) for a run of `count`, over its copies, its name `name` in
    /// the switch and `what` in the lines printed: `binds(copy, way, part)` a kernel's buffers; `reset` puts back what the
    /// work changes in place, `out` the buffers and words it must leave. Prints a line, and keeps the times.
    #[allow(clippy::too_many_arguments)]
    fn race(&mut self, name: &str, what: &str, count: usize, copies: usize, uses: Uses, ways: &[Way], binds: &dyn Fn(usize, usize, usize) -> Vec<Buffer>, reset: &dyn Fn(), out: &[(&Buffer, usize)]) {
        let gpu = self.gpu;
        let pipes = compiled(gpu, &ways.iter().flat_map(|w| &w.parts).collect::<Vec<_>>());
        self.kernels += pipes.len();
        let mut at = 0;
        let mut runs: Vec<Vec<Vec<(&ComputePipeline, BindGroup, Grid)>>> = vec![]; // [way][copy]
        for (w, way) in ways.iter().enumerate() {
            let own = &pipes[at..at + way.parts.len()];
            at += way.parts.len();
            let of = |c: usize| own.iter().zip(&way.parts).enumerate().map(|(p, (pipe, part))| (pipe, gpu.bind(pipe, &binds(c, w, p).iter().collect::<Vec<_>>()), part.2)).collect();
            runs.push((0..copies).map(of).collect());
        }
        let steps = |w: usize, copies: usize| runs[w][..copies].iter().flatten().map(|(p, b, g)| (*p, b, *g)).collect::<Vec<_>>();
        let left = |w: usize| -> Vec<Vec<u32>> {
            reset();
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            pass(&mut enc, &steps(w, 1));
            gpu.queue.submit([enc.finish()]);
            out.iter().map(|&(b, len)| read_back(gpu, &[], b, len)).collect()
        };
        let want = left(0);
        assert!(want.iter().all(|words| words.iter().any(|&v| v != 0)), "{name}: the kernel as built leaves nothing");
        let same: Vec<bool> = (0..ways.len()).map(|w| w == 0 || left(w) == want).collect();
        reset();
        let rounds = if self.began.elapsed().as_secs() < SOON { self.rounds } else { 1 };
        let t = alternation(gpu, self.stamps, rounds, ways.len(), |enc, w| pass(enc, &steps(w, copies)), |enc, w| pass(enc, &steps(w, copies)));
        let mut us: Vec<f64> = t.iter().map(|t| t.0 * 1e6 / copies as f64).collect();
        let fastest = |us: &[f64]| {
            let mut order: Vec<usize> = (1..ways.len()).filter(|&w| same[w]).collect();
            order.sort_by(|&a, &b| us[a].total_cmp(&us[b]));
            order
        };
        // Where the fastest is near TAKEN, it and the next two are timed again beside the kernel as built, as many rounds
        // again, and each takes the mean of its two times.
        if let Some(&best) = fastest(&us).first().filter(|&&w| (TAKEN - 0.03..TAKEN + 0.03).contains(&(us[w] / us[0]))) {
            let again: Vec<usize> = [0].into_iter().chain(fastest(&us).into_iter().take(3)).collect();
            let t = alternation(gpu, self.stamps, rounds, again.len(), |enc, i| pass(enc, &steps(again[i], copies)), |enc, i| pass(enc, &steps(again[i], copies)));
            again.iter().zip(&t).for_each(|(&w, t)| us[w] = (us[w] + t.0 * 1e6 / copies as f64) / 2.0);
            let _ = best;
        }
        let order = fastest(&us);
        let shown: Vec<String> = order.iter().take(if self.every { usize::MAX } else { 4 }).map(|&w| format!("{} {:.1}", ways[w].shape.as_deref().unwrap_or("?"), us[w])).collect();
        let wrong: Vec<&str> = (1..ways.len()).filter(|&w| !same[w]).filter_map(|w| ways[w].shape.as_deref()).collect();
        println!("  {what:<22} {count} position{}: {:>7.1} as built; {}{}", if count == 1 { " " } else { "s" }, us[0], shown.join(", "), if wrong.is_empty() { String::new() } else { format!("; NOT THE BITS: {}", wrong.join(" ")) });
        let times = [0].into_iter().chain(order).map(|w| (ways[w].shape.clone().unwrap_or_default(), us[w])).collect();
        self.found.push(Timed { name: name.to_string(), count, uses, times });
    }

    /// The switch's entries for what was timed, and what they take: ms a pass of the model's layers by length of run, as
    /// built and with them; us a draft step's, the same.
    fn settle(&self) -> (Vec<String>, BTreeMap<usize, [f64; 2]>, [f64; 2]) {
        let mut names: Vec<&str> = vec![];
        self.found.iter().for_each(|f| if !names.contains(&f.name.as_str()) { names.push(&f.name) });
        // [length]: us by shape, of every piece of work of the name and length (the shapes all of them have).
        let of = |name: &str| -> BTreeMap<usize, Vec<(String, f64)>> {
            let mut all: BTreeMap<usize, Vec<(String, f64)>> = BTreeMap::new();
            for f in self.found.iter().filter(|f| f.name == name) {
                match all.get_mut(&f.count) {
                    None => _ = all.insert(f.count, f.times.clone()),
                    Some(times) => {
                        times.retain(|(s, _)| f.times.iter().any(|t| &t.0 == s));
                        times.iter_mut().for_each(|t| t.1 += f.times.iter().find(|u| u.0 == t.0).map_or(0.0, |u| u.1));
                    }
                }
            }
            all
        };
        let us = |times: &[(String, f64)], shape: &str| times.iter().find(|t| t.0 == shape).map(|t| t.1);
        let (mut entries, mut chosen): (Vec<String>, Vec<(String, usize, String)>) = (vec![], vec![]);
        for name in names {
            let lengths = of(name);
            let built = |times: &[(String, f64)]| us(times, "").expect("the kernel as built");
            // One shape for every length (the kernels named for no matrix): the least time over the lengths, a run of 4
            // counting for three as written passes have them.
            if !name.contains(':') || name.starts_with("scores") || name.starts_with("class") {
                let weight = |count: usize| if count == 4 { 3.0 } else { 1.0 };
                let total = |shape: &str| lengths.iter().map(|(&n, t)| us(t, shape).map(|u| weight(n) * u)).sum::<Option<f64>>();
                let best = (lengths.values().next().into_iter().flatten()).filter_map(|t| total(&t.0).map(|u| (t.0.clone(), u))).min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((shape, _)) = best.filter(|b| !b.0.is_empty() && b.1 <= TAKEN * total("").expect("as built")) {
                    entries.push(format!("{name}={shape}"));
                    lengths.keys().for_each(|&n| chosen.push((name.to_string(), n, shape.clone())));
                }
                continue;
            }
            // By length: the shapes at least TAKEN faster than as built and within ONE of the fastest; then as few shapes
            // as cover those lengths, the one that serves most first.
            let mut open: BTreeMap<usize, Vec<&String>> = BTreeMap::new();
            for (&n, times) in &lengths {
                let best = times.iter().filter(|t| !t.0.is_empty()).map(|t| t.1).fold(f64::MAX, f64::min);
                if best <= TAKEN * built(times) {
                    open.insert(n, times.iter().filter(|t| !t.0.is_empty() && t.1 <= ONE * best).map(|t| &t.0).collect());
                }
            }
            while !open.is_empty() {
                let shapes: Vec<&String> = open.values().flatten().copied().collect();
                let serves = |s: &String| open.iter().filter(|(_, ok)| ok.contains(&s)).map(|(&n, _)| n).collect::<Vec<usize>>();
                let cost = |s: &String| serves(s).iter().map(|n| us(&lengths[n], s).unwrap_or(f64::MAX)).sum::<f64>();
                let best = shapes.iter().max_by(|a, b| serves(a).len().cmp(&serves(b).len()).then(cost(b).total_cmp(&cost(a)))).copied().expect("a shape").clone();
                let served = serves(&best);
                served.iter().for_each(|n| {
                    open.remove(n);
                    chosen.push((name.to_string(), *n, best.clone()));
                });
                let at = if served == LENGTHS { String::new() } else { format!("@{}", served.iter().map(|n| n.to_string()).collect::<Vec<_>>().join("+")) };
                entries.push(format!("{name}{at}={best}"));
            }
        }
        let (mut saved, mut step): (BTreeMap<usize, [f64; 2]>, [f64; 2]) = Default::default();
        for f in &self.found {
            let fast = chosen.iter().find(|c| c.0 == f.name && c.1 == f.count).and_then(|c| us(&f.times, &c.2)).unwrap_or(f.times[0].1);
            match f.uses {
                Uses::Pass(n) => {
                    let ms = saved.entry(f.count).or_default();
                    (ms[0], ms[1]) = (ms[0] + n * f.times[0].1 / 1e3, ms[1] + n * fast / 1e3);
                }
                Uses::Step(n) => (step[0], step[1]) = (step[0] + n * f.times[0].1, step[1] + n * fast),
            }
        }
        (entries, saved, step)
    }

    /// A run's `Pos`.
    fn pos(&self, pos: usize, count: usize) -> Buffer {
        let p = self.gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        self.gpu.queue.write_buffer(&p, 0, &k::pos(pos, count));
        p
    }

    fn floats(&self, n: usize) -> Buffer {
        self.gpu.storage(n as u64 * 4)
    }

    /// A buffer of `n` random numbers of about `scale`, as often below 0 as above.
    fn random(&self, n: usize, scale: f32, seed: u64) -> Buffer {
        self.gpu.weights(bytes(&numbers(n, scale, seed)))
    }
}

/// `n` random numbers of about `scale`, as often below 0 as above.
fn numbers(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| (r.unit() + r.unit() + r.unit() - 1.5) * scale).collect()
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

/// The shapes of a Q8_0 or Q4_0 product to try for runs of `count`: rows and positions a workgroup, steps ahead.
fn tiles(m: &Matrix, count: usize) -> Vec<Tile> {
    let vectors = if m.typ == gguf::Q4_0 { 2 } else { 1 }; // of input a word of weights takes
    let steps = (m.cols / 4 / vectors).div_ceil(64);
    let mut all = vec![];
    for positions in if count == 1 { vec![1] } else { vec![count, count.div_ceil(2)] } {
        for rows in [1usize, 2, 4, 8] {
            for ahead in [2usize, 4, 8, 16, 32] {
                let registers = ahead * (4 * positions * vectors + 2 * rows) + rows * positions;
                // Few rows leave the card few workgroups: no more rows in one. And none that asks for little where it could ask for more.
                let fits = ahead <= steps && registers <= 170 && rows * positions <= 32 && (rows == 1 || m.rows >= 512 * rows);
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
    let limits = gpu.device.limits();
    let mut seen: Vec<Dense> = vec![];
    for s in all.iter().map(|s| s.parse::<Dense>().unwrap_or_else(|e| panic!("{e}"))) {
        if s.memory(cols, elements) <= limits.max_compute_workgroup_storage_size as usize && !seen.contains(&s) {
            seen.push(s);
        }
    }
    seen
}

/// A matrix's product as the engine builds it for runs of `count`: kernel, constants, grid (qwen4.rs `product`, qwen4/open.rs
/// `prod_on`, qwen4/quants.rs `kproduct`).
fn built(m: &Matrix, count: usize) -> Part {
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

/// What a draft step's dispatches cost by how they are recorded: 32 kernels of one workgroup, each on what the one
/// before it wrote. True where recording them past wgpu is worth it.
fn links(b: &Bench) -> bool {
    const N: usize = 32;
    let gpu = b.gpu;
    let source = "@group(0) @binding(0) var<storage, read> a: array<f32>;\n@group(0) @binding(1) var<storage, read_write> b: array<f32>;\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {\n    b[id.x] = a[id.x] + 1.0;\n}\n";
    let kernel = gpu.kernel(source, &[]);
    let buffers: Vec<Buffer> = (0..=N).map(|_| gpu.weights(bytes(&[0f32; 256]))).collect();
    let binds: Vec<BindGroup> = (0..N).map(|i| gpu.bind(&kernel, &[&buffers[i], &buffers[i + 1]])).collect();
    let mut maker = calls::Maker::new(gpu);
    let raw: Vec<calls::Call> = (0..N).map(|i| maker.call(source, &[], true, &[&buffers[i], &buffers[i + 1]])).collect();
    let args = gpu.buffer(12 * N as u64, BufferUsages::INDIRECT | BufferUsages::STORAGE | BufferUsages::COPY_DST);
    gpu.load(&args, 0, &[1u32; 3 * N].iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>());
    let names = ["wgpu's, workgroups given", "wgpu's, workgroups from a buffer (a chain's draft step as built)", "past wgpu, workgroups given", "past wgpu, workgroups from a buffer (chain=raw)"];
    let work = |enc: &mut wgpu::CommandEncoder, way: usize| match way {
        0 | 1 => {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&kernel);
            for (i, bind) in binds.iter().enumerate() {
                pass.set_bind_group(0, bind, &[]);
                match way {
                    0 => pass.dispatch_workgroups(1, 1, 1),
                    _ => pass.dispatch_workgroups_indirect(&args, 12 * i as u64),
                }
            }
        }
        _ => {
            let list: Vec<_> = raw.iter().enumerate().map(|(i, c)| (c, if way == 2 { calls::Groups::Given([1, 1, 1]) } else { calls::Groups::From(12 * i as u64) })).collect();
            calls::record(gpu, enc, &list, Some(&args));
        }
    };
    let t = alternation(gpu, b.stamps, 2 * b.rounds + 5, names.len(), work, work);
    println!("a dispatch of one workgroup after the one it depends on, us ({N} in a row):");
    names.iter().zip(&t).for_each(|(name, t)| println!("  {:>6.2}  {name}", t.0 * 1e6 / N as f64));
    t[3].0 < 0.95 * t[1].0
}

/// The products of a matrix, whose copies are `copies`, for runs of each of `lengths`.
fn products(b: &mut Bench, m: &Matrix, copies: Vec<Vec<u8>>, lengths: &[(usize, Uses)]) {
    let (rows, cols, gpu, name) = (m.rows, m.cols, b.gpu, m.name());
    let ws = cold(gpu, copies);
    let most = lengths.iter().map(|l| l.0).max().unwrap_or(1);
    let (x, y) = (b.random(most * cols, 1.0, 5), b.floats(most * rows));
    for &(count, uses) in lengths {
        let mut ways = vec![Way { shape: None, parts: vec![built(m, count)] }];
        match Kq::of(m.typ) {
            None => {
                let period = m.period();
                let constants = vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
                ways.extend(tiles(m, count).into_iter().map(|t| Way { shape: Some(t.to_string()), parts: vec![(m.shaped(t), constants.clone(), run_of(t.grid(rows, period), count))] }));
            }
            Some(kq) => {
                let constants = vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
                ways.extend(denses(gpu, rows, cols, count, false).into_iter().map(|s| Way { shape: Some(s.to_string()), parts: vec![(kw::product_for(kq, cols, s), constants.clone(), run_of(s.grid(rows), count))] }));
            }
        }
        let pos = b.pos(0, count);
        let binds = |c: usize, _: usize, _: usize| vec![pos.clone(), ws[c].clone(), x.clone(), y.clone()];
        b.race(&name, &name, count, ws.len(), uses, &ways, &binds, &|| (), &[(&y, count * rows)]);
    }
}

/// The shared expert's activation and down product: the two kernels as built, and in one.
fn glus(b: &mut Bench, m: &Matrix, copies: Vec<Vec<u8>>, lengths: &[(usize, Uses)]) {
    let (rows, cols, gpu) = (m.rows, m.cols, b.gpu);
    let name = format!("glu{}:{rows}x{cols}", if m.q8() { 8 } else { 4 });
    let ws = cold(gpu, copies);
    let (gu, act, y) = (b.random(8 * 2 * cols, 1.0, 5), b.floats(8 * cols), b.floats(8 * rows));
    let period = m.period();
    let constants = vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
    for &(count, uses) in lengths {
        let two = vec![(k::swiglu(), vec![("N", cols as f64)], (cols.div_ceil(64) as u32, count as u32, 1)), built(m, count)];
        let mut ways = vec![Way { shape: None, parts: two }];
        ways.extend(tiles(m, count).into_iter().map(|t| Way { shape: Some(t.to_string()), parts: vec![(k::glu_as(m.q8(), t), constants.clone(), run_of(t.grid(rows, period), count))] }));
        let pos = b.pos(0, count);
        let binds = |copy: usize, way: usize, part: usize| -> Vec<Buffer> {
            let list = match (way, part) {
                (0, 0) => vec![&gu, &act],
                (0, _) => vec![&pos, &ws[copy], &act, &y],
                _ => vec![&pos, &ws[copy], &gu, &y],
            };
            list.into_iter().cloned().collect()
        };
        b.race(&name, &name, count, ws.len(), uses, &ways, &binds, &|| (), &[(&y, count * rows)]);
    }
}

/// A mixer's low-rank step, up product in a K-quant and output: the three kernels as built, and in one.
fn ups(b: &mut Bench, m: &Matrix, copies: Vec<Vec<u8>>) {
    let (gpu, d, low, inject, uses) = (b.gpu, m.rows / 4, m.cols, 4usize, copies.len() as f64);
    let kq = Kq::of(m.typ).expect("a K-quant");
    let name = step_shapes::name_of(kq, m.rows, low, true);
    let (ws, f) = (cold(gpu, copies), |v: usize| v as f64);
    let (c, n) = (b.random(8 * (low + inject), 4.0, 6), b.random(8 * 4 * d, 1.0, 7));
    let (a, g_up, h, w) = (b.floats(8 * low), b.floats(8 * 4 * d), b.floats(8 * d), b.floats(8 * inject));
    for count in LENGTHS {
        let three = vec![
            (k::lowrank(), vec![("LOW", f(low)), ("INJECT", f(inject)), ("ROW", f(low + inject))], ((low + inject).div_ceil(64) as u32, count as u32, 1)),
            built(m, count),
            (k::combine(), vec![("D", f(d))], (d.div_ceil(64) as u32, count as u32, 1)),
        ];
        let constants = vec![("ROWS", f(4 * d)), ("BLOCKS", f(low / 256)), ("D", f(d)), ("CROW", f(low + inject)), ("INJECT", f(inject))];
        let mut ways = vec![Way { shape: None, parts: three }];
        ways.extend(denses(gpu, d, low, count, true).into_iter().map(|s| Way { shape: Some(s.to_string()), parts: vec![(kw::mixer_up_for(kq, low, s), constants.clone(), run_of(s.elements(d), count))] }));
        let pos = b.pos(0, count);
        let binds = |copy: usize, way: usize, part: usize| -> Vec<Buffer> {
            let list = match (way, part) {
                (0, 0) => vec![&c, &a, &w],
                (0, 1) => vec![&pos, &ws[copy], &a, &g_up],
                (0, _) => vec![&n, &g_up, &h],
                _ => vec![&pos, &ws[copy], &c, &h, &n, &w],
            };
            list.into_iter().cloned().collect()
        };
        b.race(&name, &name, count, ws.len(), Uses::Pass(uses), &ways, &binds, &|| (), &[(&h, count * d), (&w, count * inject)]);
    }
}

/// The two write-backs with four elements a thread. Their x is written in place: put back before each check.
fn backs(b: &mut Bench, d: usize, experts: usize, layers: f64) {
    let (Some(moe), Some(mixer), gpu) = (k::after_moe_four(d), k::after_mixer_four(d), b.gpu) else { return };
    const COPIES: usize = 16;
    let f = |v: usize| v as f64;
    let x0 = numbers(8 * 4 * d, 1.0, 11);
    let (x, n) = (b.floats(8 * 4 * d), b.floats(8 * 4 * d));
    let [fsh, vram, cpu, y] = [12, 13, 14, 15].map(|seed| b.random(8 * d, 0.01, seed));
    let (logits, w) = (b.random(8 * (experts + 1), 1.0, 16), b.random(8 * 4, 0.5, 17));
    let gammas: Vec<Buffer> = (0..COPIES as u64).map(|i| b.random(4 * d, 1.0, 20 + i)).collect();
    for count in LENGTHS {
        let reset = || gpu.queue.write_buffer(&x, 0, bytes(&x0));
        for (which, name) in ["back (after the MoE)", "back (after the mixer)"].into_iter().enumerate() {
            let grid = (4, count as u32, 1);
            let (was, four, constants) = match which {
                0 => (k::after_moe_at(d), &moe, vec![("D", f(d)), ("EPS", 1e-6), ("FIRST", 0.0), ("GATE", f(experts))]),
                _ => (k::after_mixer_at(d), &mixer, vec![("D", f(d)), ("EPS", 1e-6)]),
            };
            let ways = vec![Way { shape: None, parts: vec![(was.expect("its width"), constants.clone(), grid)] }, Way { shape: Some("4".into()), parts: vec![(four.clone(), constants, grid)] }];
            let binds = |c: usize, _: usize, _: usize| -> Vec<Buffer> {
                let list = match which {
                    0 => vec![&x, &fsh, &logits, &vram, &cpu, &w, &gammas[c], &n],
                    _ => vec![&x, &y, &w, &gammas[c], &n],
                };
                list.into_iter().cloned().collect()
            };
            b.race("back", name, count, COPIES, Uses::Pass(layers), &ways, &binds, &reset, &[(&x, count * 4 * d), (&n, count * 4 * d)]);
        }
    }
}

/// The attention's scores and sums at position 2,036, where a query reads about all it ever reads, over copies of a
/// layer's keys and values that fill COLD, as many as the model has attention layers at least: in a pass a layer's
/// attention reads them after the other layers' weights, from memory.
fn attention(b: &mut Bench, heads: usize, kv: usize, layers: usize) {
    const BLOCKS: usize = 512;
    const AT: usize = 2036;
    let (gpu, f, most, g, attending) = (b.gpu, |v: usize| v as f64, 4 * BLOCKS + 3, heads / kv, layers);
    let layers = layers.max(COLD.div_ceil((2048 * kv * 256 * 4) as u64) as usize);
    let cache: Vec<[Buffer; 2]> = (0..layers as u64).map(|l| [30, 60].map(|s| b.random(2048 * kv * 256, 0.1, s + l))).collect();
    let (q, chosen) = (b.random(8 * heads * 256, 2.0, 90), b.floats(8 * BLOCKS));
    let (scores, parts, sums) = (b.floats(8 * heads * most), b.floats(8 * heads * 4 * 256), b.floats(8 * heads));
    let constants = vec![("HEADS", f(heads)), ("KV", f(kv)), ("BUDGET", f(BLOCKS))];
    let (scores_name, class_name) = (format!("scores:{heads}x{kv}"), format!("class:{heads}x{kv}"));
    let one = |shape: Option<String>, source: String, x: usize, z: usize, count: usize| Way { shape, parts: vec![(source, constants.clone(), (x as u32, count as u32, z as u32))] };
    for count in LENGTHS {
        let pos = b.pos(AT, count);
        let mut ways = vec![one(None, k::attend_scores(), k::attend_groups(heads, kv, BLOCKS), kv, count)];
        ways.extend([1usize, 2, 4, 8].into_iter().filter(|own| g % own == 0).map(|own| one(Some(own.to_string()), k::attend_scores_by(g, own), k::attend_scores_groups(g, BLOCKS, own), kv, count)));
        let binds = |c: usize, _: usize, _: usize| vec![pos.clone(), q.clone(), cache[c][0].clone(), chosen.clone(), scores.clone()];
        b.race(&scores_name, "scores", count, layers, Uses::Pass(attending as f64), &ways, &binds, &|| (), &[(&scores, count * heads * most)]);
        let mut ways = vec![one(None, k::attend_class(BLOCKS, 32), 4 * heads, 1, count)];
        ways.extend([(1usize, 32usize), (1, 16), (2, 32), (2, 16), (2, 8), (4, 32), (4, 16), (4, 8)].into_iter().filter(|s| g % s.0 == 0).map(|(own, ahead)| one(Some(format!("{own}a{ahead}")), k::attend_class_by(BLOCKS, ahead, own), 4 * heads / own, 1, count)));
        let binds = |c: usize, _: usize, _: usize| vec![pos.clone(), cache[c][1].clone(), chosen.clone(), scores.clone(), parts.clone(), sums.clone()];
        b.race(&class_name, "class", count, layers, Uses::Pass(attending as f64), &ways, &binds, &|| (), &[(&parts, count * heads * 4 * 256), (&sums, count * heads)]);
    }
    let _ = gpu;
}

/// The delta rule's relay with 2 and 8 threads a column beside 4, over the states of as many layers as the model has.
fn delta(b: &mut Bench, keys: usize, values: usize, layers: usize) {
    const DK: usize = 128;
    let (gpu, f) = (b.gpu, |v: usize| v as f64);
    let (row, channels, one) = ((2 * keys + 2 * values) * DK + 2 * values, (2 * keys + values) * DK, values * DK * DK);
    let (u, p) = (b.random(8 * channels, 0.5, 41), b.random(8 * row, 0.5, 42));
    let below: Vec<f32> = numbers(values, 0.5, 43).iter().map(|v| -v.abs()).collect();
    let (a_neg, dt, gamma) = (gpu.weights(bytes(&below)), b.random(values, 1.0, 44), b.random(DK, 1.0, 45));
    // Two copies of a state each: a run reads the first and writes the second.
    let start = [numbers(one, 0.02, 46), vec![0.0; one]].concat();
    let states: Vec<Buffer> = (0..layers).map(|_| gpu.weights(bytes(&start))).collect();
    let (out, saved) = (b.floats(8 * values * DK), b.floats(8 * values * (2 * DK + 2)));
    let constants = vec![("KEYS", f(keys)), ("VALUES", f(values)), ("EPS", 1e-6), ("SCALE", (1.0 / (DK as f64).sqrt()) as f32 as f64), ("ROW", f(row)), ("COPIES", 2.0), ("SLOT_OF", 8.0)];
    let most = gpu.device.limits().max_compute_invocations_per_workgroup as usize;
    for count in LENGTHS {
        let pos = b.pos(100, count);
        let way = |groups: usize, shape: Option<String>| Way { shape, parts: vec![(k::delta_relay_once(groups), constants.clone(), (values as u32, 1, 1))] };
        let mut ways = vec![way(4, None)];
        ways.extend([2usize, 8].into_iter().filter(|n| n * DK <= most).map(|n| way(n, Some(n.to_string()))));
        let binds = |c: usize, _: usize, _: usize| [&pos, &u, &p, &a_neg, &dt, &gamma, &states[c], &out, &saved].map(|b| b.clone()).to_vec();
        b.race("delta", "delta", count, layers, Uses::Pass(layers as f64), &ways, &binds, &|| (), &[(&out, count * values * DK), (&states[0], 2 * one)]);
    }
}

pub fn writes(args: &[String]) {
    let t0 = std::time::Instant::now();
    let model = sources::read_model(Path::new(args.first().expect("the model's file"))).expect("the model's header");
    let head = args.get(1).filter(|a| a.ends_with(".gguf")).map(|path| gguf::read(Path::new(path)).expect("the head's header"));
    let rounds = args.iter().find_map(|a| a.parse().ok()).unwrap_or(3);
    let only = args.iter().find_map(|a| a.strip_prefix("only=")).map(|o| o.split(',').map(|s| s.to_string()).collect());
    let gpu = Gpu::new().expect("a GPU");
    let mut b = Bench { stamps: gpu.stamps(2), gpu: &gpu, began: t0, rounds, only, every: args.iter().any(|a| a == "all"), found: vec![], kernels: 0 };
    println!("{}: a written pass's kernels as built and in other shapes, each checked for the bits of the kernel as built; us on the GPU's clock at the median of {rounds} rounds in alternation, read cold", gpu.name);
    let raw = b.wanted("chain") && links(&b);

    // The matrices of a pass, each layer's a copy: a pass reads as many as there are.
    let int = |name: &str| model.ints.get(&format!("qwen4exp.{name}")).copied().unwrap_or(0) as usize;
    let layers = int("block_count") - int("nextn_predict_layers");
    let (d, experts) = (model.tensors["token_embd.weight"].dims[0] as usize, model.tensors["blk.0.ffn_gate_exps.weight"].dims[2] as usize);
    let (mut of_pass, mut of_ups, mut of_glus): (Found, Found, Found) = Default::default();
    for l in 0..layers {
        let named = |parts: &[&str]| parts.iter().map(|p| format!("blk.{l}.{p}.weight")).collect::<Vec<String>>();
        let k_quant = model.tensors.get(&format!("blk.{l}.attn_qkv_gate.weight")).is_some_and(|t| Kq::of(t.typ).is_some());
        let linear_in: &[&str] = if k_quant { &["attn_qkv_gate"] } else { &["attn_qkv_gate", "ssm_beta_alpha"] };
        for parts in [&["hc_attn_down_inject"][..], &["hc_ffn_down_inject"], linear_in, &["ssm_out"], &["attn_q", "attn_k", "attn_v"], &["attn_output"], &["ffn_gate_shexp", "ffn_up_shexp"], &["ffn_gate_inp", "ffn_gate_inp_shexp"], &["indexer.q_proj", "indexer.k_proj"], &["ple_key", "ple_value"]] {
            find(&mut of_pass, &model, named(parts));
        }
        ["hc_attn_up", "hc_ffn_up"].into_iter().for_each(|up| find(&mut of_ups, &model, named(&[up])));
        find(&mut of_glus, &model, named(&["ffn_down_shexp"]));
    }
    ["output_hc_down.weight", "output.weight"].into_iter().for_each(|name| find(&mut of_pass, &model, vec![name.to_string()]));
    println!("the model's matrices; the shared expert's activation and down product (glu), the mixers' low-rank step, up product and output (up), the write-backs (back), the attention (scores, class), the delta rule:");
    for (m, names) in of_pass.iter().filter(|(m, _)| m.known()) {
        if b.wanted(&m.name()) {
            let copies = names.iter().map(|names| packed(&model, names, usize::MAX)).collect();
            products(&mut b, m, copies, &LENGTHS.map(|n| (n, Uses::Pass(names.len() as f64))));
        }
    }
    for (m, names) in of_glus.iter().filter(|(m, _)| m.q8()) {
        if b.wanted("glu") {
            glus(&mut b, m, names.iter().map(|names| packed(&model, names, usize::MAX)).collect(), &LENGTHS.map(|n| (n, Uses::Pass(names.len() as f64))));
        }
    }
    for (m, names) in of_ups.iter().filter(|(m, _)| Kq::of(m.typ).is_some()) {
        if b.wanted("up:") {
            ups(&mut b, m, names.iter().map(|names| packed(&model, names, usize::MAX)).collect());
        }
    }
    if b.wanted("back") {
        backs(&mut b, d, experts, layers as f64);
    }
    let attending = (0..layers).filter(|l| model.tensors.contains_key(&format!("blk.{l}.attn_q.weight"))).count();
    if b.wanted("scores") {
        attention(&mut b, int("attention.head_count"), int("attention.head_count_kv"), attending);
    }
    if b.wanted("delta") {
        delta(&mut b, int("ssm.group_count"), int("ssm.time_step_rank"), layers - attending);
    }

    // A draft step's matrices: the head's own, at the sizes the app has (a list of 32,768 tokens, the control tokens and
    // room for 4,096).
    if let Some(head) = &head {
        println!("the drafting head's matrices, a draft step's:");
        let l = head.ints.get("qwen4exp.block_count").map_or(0, |&n| n as usize).saturating_sub(1);
        let mut of_step: Found = Default::default();
        for parts in [&["hc_attn_down_inject"][..], &["hc_ffn_down_inject"], &["nextn.hc_head_down"], &["attn_q", "attn_k", "attn_v"], &["attn_output"], &["ffn_gate_shexp", "ffn_up_shexp"], &["ffn_gate_inp", "ffn_gate_inp_shexp"], &["indexer.q_proj", "indexer.k_proj"]] {
            find(&mut of_step, head, parts.iter().map(|p| format!("blk.{l}.{p}.weight")).collect());
        }
        for (m, names) in of_step.iter().filter(|(m, _)| m.known()) {
            if b.wanted(&m.name()) {
                products(&mut b, m, names.iter().map(|names| packed(head, names, usize::MAX)).collect(), &[(1, Uses::Step(names.len() as f64))]);
            }
        }
        // Its eh_proj in two halves by columns, the embedding's and the four streams' (qwen4/open.rs).
        let eh = format!("blk.{l}.nextn.eh_proj.weight");
        if let Some(t) = head.tensors.get(&eh) {
            let m = Matrix { typ: t.typ, rows: t.dims[1] as usize, cols: t.dims[0] as usize / 2 };
            if !m.q8() && m.known() && b.wanted(&m.name()) {
                let mut file = std::fs::File::open(&t.file).expect("the head's file");
                let stored = head.bytes(&mut file, &eh, t.typ).expect("a tensor of the head");
                let side = m.cols / 32 * 18;
                let halves = [0, side].map(|from| {
                    let rows: Vec<u8> = stored.chunks_exact(2 * side).flat_map(|row| &row[from..from + side]).copied().collect();
                    let mut out = vec![0; rows.len()];
                    kernels::split(&rows, &mut out, 2, 16);
                    out
                });
                products(&mut b, &m, halves.to_vec(), &[(1, Uses::Step(1.0)), (4, Uses::Step(1.0))]);
            }
        }
        let down = format!("blk.{l}.ffn_down_shexp.weight");
        if let Some(t) = head.tensors.get(&down).filter(|_| b.wanted("glu")) {
            let m = Matrix { typ: t.typ, rows: t.dims[1] as usize, cols: t.dims[0] as usize };
            if m.known() {
                glus(&mut b, &m, vec![packed(head, &[down], usize::MAX)], &[(1, Uses::Step(1.0))]);
            }
        }
        if let Some(t) = head.tensors.get("output.weight") {
            let list = (0..model.tokens.len()).filter(|&t| t < 32_768 || matches!(model.token_types.get(t), Some(3 | 4))).count() + 4096;
            let m = Matrix { typ: t.typ, rows: list.min(t.dims[1] as usize), cols: t.dims[0] as usize };
            if m.known() && b.wanted(&m.name()) {
                products(&mut b, &m, vec![packed(head, &["output.weight".to_string()], m.rows)], &[(1, Uses::Step(1.0))]);
            }
        }
    }
    let (mut chosen, saved, step) = b.settle();
    if raw {
        chosen.push("chain=raw".into());
    }
    println!("what these take a pass by its positions, ms as built and in the shapes taken: {}", saved.iter().map(|(n, ms)| format!("{n}: {:.2} and {:.2}", ms[0], ms[1])).collect::<Vec<_>>().join("; "));
    if head.is_some() {
        println!("a draft step's matrices, us: {:.0} and {:.0}", step[0], step[1]);
    }
    println!("({} kernels, {:.0} s)", b.kernels, t0.elapsed().as_secs_f64());
    println!("KEYHOLE_STEP_SHAPES={}", chosen.join(","));
}
