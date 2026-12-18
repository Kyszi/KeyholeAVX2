//! kbench's K-quant side (results/kernels-kq.md): a qwen35moe file's experts in Q4_K and Q6_K
//! (Ornith-1.5-122B, Ornith-1.5-35B-A3B) on the CPU from RAM, against what a plain read of the
//! same bytes takes, and on the GPU from VRAM; and the GPU's products of the file's dense
//! tensors. Every size comes from the file's header, every byte from its tensors.
//!
//!   kbench kq MODEL [GB] [GAP_US] [INPUTS]   the CPU: GB of the file's experts in locked RAM for each
//!                                            packing of down; a plain read of their bytes on 12 threads,
//!                                            then kquants::experts_many on calls of 1 to 10 experts of
//!                                            INPUTS inputs each, the caller spinning GAP_US between two (as
//!                                            a step's does while the GPU computes): a call's fixed cost
//!                                            and an expert's
//!   kbench kqgpu MODEL                       the GPU: 96 experts of a layer of each packing of down in
//!                                            VRAM; a layer's 8 picks for a step and for runs of 2 to 8
//!                                            positions, 256 positions by expert; the dense products of
//!                                            every shape and packing of the file's matrices
//!
//! The second pass's (results/kernels-kq.md, "The second pass"), each candidate in alternation with
//! the kernel as built and checked for its bits, the card warmed up before every timed run:
//!
//!   kbench kqstep MODEL [ROUNDS] [experts]   a step's VRAM experts and dense products in the shapes of
//!                                            kquant_kernels::Shape, a layer's 256 experts out of the cache
//!   kbench kqshort MODEL [ROUNDS]            a short run's products (2, 3, 4, 8 positions) in eleven shapes
//!   kbench kqlong MODEL [COUNT] [ROUNDS]     a piece's products in shapes and blocks of workgroups
//!   kbench kqbatch MODEL [COUNT] [ROUNDS]    the ceiling (the card's multiply-adds, the skeleton over
//!                                            plain f32 rows) and the batch kernels of the largest matrices
//!   kbench kqmany MODEL [COUNT] [ROUNDS]     a piece's experts by expert, in the grid's order and in blocks
//!   (MODEL: the 35B's file for kqshort and kqlong, which know its products; any for the others)

use crate::cpu::{fit, median, sum, team};
use crate::model::Rng;
use crate::step::timed;
use keyhole_engine::gguf::{self, Gguf};
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::kquant_kernels as kk;
use keyhole_engine::kquants::{experts_many, Expert, Kq, Many};
use std::fs::File;
use std::hint::{black_box, spin_loop};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;
use wgpu::{BufferUsages, ComputePipeline};

pub const USED: usize = 8;
const PAGE: usize = 4096;
const SKEW: [usize; 3] = [1568, 2976, 352]; // where gate, up and down start in their regions, as kbench's IQ4_NL RAM has them

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn VirtualAlloc(address: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
    fn VirtualLock(address: *mut u8, size: usize) -> i32;
    fn VirtualFree(address: *mut u8, size: usize, kind: u32) -> i32;
    fn GetCurrentProcess() -> isize;
    fn SetProcessWorkingSetSize(process: isize, min: usize, max: usize) -> i32;
}
#[cfg(target_os = "linux")]
use crate::linux::*;

/// The file's experts as far as the benchmarks take them: their shape, and for each packing of
/// gate, up and down the layers whose experts have it (Ornith-1.5's Q4_K gate and up with a down of
/// Q4_K or Q6_K; unsloth's files of Qwen4-35B-A3B, docs/quants.md, the packings by layer).
pub struct Model {
    pub g: Gguf,
    file: File,
    pub cols: usize,
    pub ff: usize,
    pub experts: usize,
    pub groups: Vec<([Kq; 3], Vec<usize>)>,
}

const PARTS: [&str; 3] = ["gate", "up", "down"];

impl Model {
    pub fn open(path: &Path) -> Model {
        let g = gguf::read(path).expect("the model file's header");
        let file = File::open(path).expect("the model file");
        let gate = &g.tensors["blk.0.ffn_gate_exps.weight"];
        let (cols, ff, experts) = (gate.dims[0] as usize, gate.dims[1] as usize, gate.dims[2] as usize);
        // A file that holds its drafting layer as a last block counts it among its blocks: not a layer of the model.
        let layers = g.ints["qwen4exp.block_count"] as usize - g.ints.get("qwen4exp.nextn_predict_layers").map_or(0, |&n| n as usize);
        let mut groups: Vec<([Kq; 3], Vec<usize>)> = vec![];
        for l in 0..layers {
            let kinds = PARTS.map(|p| Kq::of(g.tensors[&format!("blk.{l}.ffn_{p}_exps.weight")].typ).expect("experts in K-quants or IQ4_XS"));
            assert!(kinds[0] == kinds[1], "layer {l}'s gate and up are of two packings");
            match groups.iter_mut().find(|d| d.0 == kinds) {
                Some(d) => d.1.push(l),
                None => groups.push((kinds, vec![l])),
            }
        }
        println!("{}: experts {ff} x {cols}, {experts} a layer; {}", path.file_name().unwrap().to_string_lossy(), groups.iter().map(|(k, l)| format!("gate and up {}, down {} in {} layers", k[0].name(), k[2].name(), l.len())).collect::<Vec<_>>().join("; "));
        Model { g, file, cols, ff, experts, groups }
    }

    pub fn matrix_bytes(&self, kinds: [Kq; 3], part: usize) -> usize {
        let kq = kinds[part];
        if part == 2 { kq.row_bytes(self.ff) * self.cols } else { kq.row_bytes(self.cols) * self.ff }
    }

    /// Matrix `part` of expert `e` of layer `l`, as the file stores it, into `out`.
    pub fn read(&mut self, l: usize, e: usize, part: usize, out: &mut [u8]) {
        let t = &self.g.tensors[&format!("blk.{l}.ffn_{}_exps.weight", PARTS[part])];
        self.file.seek(SeekFrom::Start(t.offset + (e * out.len()) as u64)).expect("a seek in the model file");
        self.file.read_exact(out).expect("a read of the model file");
    }

    /// A whole matrix as VRAM holds it: a K-quant or IQ4_XS as kquant_kernels::pack lays it out, Q8_0 as kernels::split does.
    pub fn packed(&mut self, name: &str) -> Vec<u8> {
        let t = &self.g.tensors[name];
        let (kq, cols, rows) = (Kq::of(t.typ), t.dims[0] as usize, t.dims[1] as usize);
        match kq {
            Some(kq) => {
                let file = self.rows(name, rows, kq.row_bytes(cols));
                let mut packed = vec![0u8; kk::vram_bytes(kq, rows, cols)];
                kk::pack(kq, &file, &mut packed);
                packed
            }
            None => {
                assert!(t.typ == gguf::Q8_0, "{name}: a K-quant, IQ4_XS or Q8_0");
                let file = self.rows(name, rows, cols / 32 * 34);
                let mut packed = vec![0u8; file.len()];
                keyhole_engine::mxfp4::split(&file, &mut packed, 2, 32);
                packed.resize(packed.len().next_multiple_of(4), 0);
                packed
            }
        }
    }

    /// The bytes of a tensor's first `rows` rows of `row` bytes each.
    fn rows(&mut self, name: &str, rows: usize, row: usize) -> Vec<u8> {
        let mut out = vec![0u8; rows * row];
        self.file.seek(SeekFrom::Start(self.g.tensors[name].offset)).expect("a seek in the model file");
        self.file.read_exact(&mut out).expect("a read of the model file");
        out
    }
}

/// The file's experts in locked RAM as the store lays them out: each matrix in a region of whole
/// pages, a little into it; slot s holds expert s % experts of the s / experts-th of the layers.
struct Ram {
    at: usize,
    regions: [usize; 3],
    sizes: [usize; 3],
    slots: usize,
    locked: bool,
}

impl Ram {
    fn new(gb: f64, model: &mut Model, kinds: [Kq; 3], layers: &[usize]) -> Ram {
        let sizes = [0, 1, 2].map(|p| model.matrix_bytes(kinds, p));
        let regions = [0, 1, 2].map(|p| (sizes[p] + SKEW[p]).div_ceil(PAGE) * PAGE);
        let each: usize = regions.iter().sum();
        let slots = ((gb * 1e9) as usize / each).min(layers.len() * model.experts);
        let len = slots * each;
        let at = unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 4) };
        assert!(!at.is_null(), "no {len} bytes of RAM");
        let locked = unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), len + (1 << 30), len + (2 << 30)) != 0 && VirtualLock(at, len) != 0 };
        let ram = Ram { at: at as usize, regions, sizes, slots, locked };
        for slot in 0..slots {
            for part in 0..3 {
                // Safety: inside the allocation, which nothing else uses yet.
                let m = unsafe { std::slice::from_raw_parts_mut(ram.at(slot, part), sizes[part]) };
                model.read(layers[slot / model.experts], slot % model.experts, part, m);
            }
        }
        ram
    }

    fn at(&self, slot: usize, part: usize) -> *mut u8 {
        let each: usize = self.regions.iter().sum();
        (self.at + slot * each + self.regions[..part].iter().sum::<usize>() + SKEW[part]) as *mut u8
    }

    fn matrix(&self, slot: usize, part: usize) -> &[u8] {
        // Safety: inside the allocation, written only while `new` fills it.
        unsafe { std::slice::from_raw_parts(self.at(slot, part), self.sizes[part]) }
    }
}

impl Drop for Ram {
    /// The whole allocation back, so that the next one can be locked.
    fn drop(&mut self) {
        unsafe { VirtualFree(self.at as *mut u8, 0, 0x8000) };
    }
}

pub fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut r = Rng::new(seed);
    let mut v: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        v.swap(i, (r.next() % (i as u64 + 1)) as usize);
    }
    v
}

pub fn cpu(path: &Path, gb: f64, gap_us: f64, inputs: usize) {
    macro_rules! has {
        ($($f:tt),*) => { [$((stringify!($f), is_x86_feature_detected!($f))),*] };
    }
    let features = has!("avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512cd", "avx512vbmi", "avx512vbmi2", "avx512vnni", "avx512bf16", "avx512ifma", "avx512bitalg", "avx512vpopcntdq", "gfni", "vaes", "vpclmulqdq", "avx2", "fma", "f16c");
    let (yes, no): (Vec<&(&str, bool)>, Vec<&(&str, bool)>) = features.iter().partition(|f| f.1);
    println!("this CPU has {}; not {}", yes.iter().map(|f| f.0.trim_matches('"')).collect::<Vec<_>>().join(" "), no.iter().map(|f| f.0.trim_matches('"')).collect::<Vec<_>>().join(" "));
    let mut model = Model::open(path);
    let (cols, ff) = (model.cols, model.ff);
    for (kinds, layers) in model.groups.clone() {
        let down = kinds[2];
        let t = Instant::now();
        let ram = Ram::new(gb, &mut model, kinds, &layers);
        let bytes: usize = ram.sizes.iter().sum();
        println!("experts with a {down:?} down: {} of {bytes} bytes in RAM{}, read from the file in {:.1} s", ram.slots, if ram.locked { ", locked" } else { ", NOT locked" }, t.elapsed().as_secs_f64());
        // The floor: every expert's three matrices read once, in a random order, a matrix a task, by 12 threads.
        let order = shuffled(ram.slots, 7);
        let tasks: Vec<(usize, usize)> = order.iter().flat_map(|&s| (0..3).map(move |p| (s, p))).collect();
        let mut rates = vec![];
        for _ in 0..3 {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let seconds = team(12, None, &|_| {
                let mut acc = 0u64;
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(s, p)) = tasks.get(i) else { break };
                    let m = ram.matrix(s, p);
                    acc = acc.wrapping_add(unsafe { sum(m.as_ptr(), m.len(), 0) });
                }
                black_box(acc);
            });
            rates.push(ram.slots as f64 * bytes as f64 / seconds / 1e9);
        }
        let rate = rates.iter().cloned().fold(0.0, f64::max);
        println!("  a plain read of them on 12 threads: {rate:.1} GB/s at best of 3 ({:.1} {:.1} {:.1}): {:.1} us an expert", rates[0], rates[1], rates[2], bytes as f64 / rate / 1e3);
        // The kernel: calls of n experts at random, as a step makes them.
        let x = crate::cpu::floats(inputs * cols, 1);
        let mut many = Many::default();
        let mut r = Rng::new(11);
        println!("  calls of 1 to 10 at random, {inputs} input(s) each, the caller spinning {gap_us:.0} us between two; us at the median of 150 calls of each size");
        println!("{:>9} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8}", "a call", "an expert", "of 1", "of 2", "of 4", "of 8", "of 10");
        for _ in 0..3 {
            let mut samples = vec![];
            for n in [5, 1, 2, 3, 4, 5, 6, 8, 10] {
                let mut times = vec![];
                for i in 0..160 {
                    let t = Instant::now();
                    while t.elapsed().as_secs_f64() * 1e6 < gap_us {
                        spin_loop();
                    }
                    let mut picks: Vec<usize> = vec![];
                    while picks.len() < n {
                        let s = (r.next() % ram.slots as u64) as usize;
                        if !picks.contains(&s) {
                            picks.push(s);
                        }
                    }
                    let jobs: Vec<Expert> = picks.iter().map(|&s| Expert { matrices: [(ram.matrix(s, 0), kinds[0]), (ram.matrix(s, 1), kinds[1]), (ram.matrix(s, 2), down)], rows: (0..inputs).collect() }).collect();
                    let t = Instant::now();
                    experts_many(cols, ff, &jobs, &x, &mut many);
                    if i >= 10 {
                        times.push(t.elapsed().as_secs_f64() * 1e6);
                    }
                }
                samples.push((n as f64, median(&times)));
            }
            let (a, b) = fit(&samples[1..]);
            println!("{a:>9.1} {b:>9.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1}", samples[1].1, samples[2].1, samples[4].1, samples[7].1, samples[8].1);
        }
        black_box(&many.out);
    }
}

/// The CPU kernels' own rate, out of RAM's way: the first rows of a layer's gate (64 of the
/// model's width) and of its down (256 of ff), of each packing the file's experts have (IQ4_NL's
/// too), through `gemv_many` for 1, 2, 3, 4 and 8 inputs, the rows in the core's cache; on one
/// core's first thread, then on both of its threads. GB/s of weights at the best of 5 runs of
/// REPS products a thread.
pub fn core(path: &Path) {
    const REPS: usize = 2000;
    let g = gguf::read(path).expect("the model file's header");
    let mut file = File::open(path).expect("the model file");
    let layers = g.ints["qwen4exp.block_count"] as usize - g.ints.get("qwen4exp.nextn_predict_layers").map_or(0, |&n| n as usize);
    println!("GB/s of weights in the core's cache, best of 5 runs of {REPS} products a thread, for 1, 2, 3, 4 and 8 inputs: one core's first thread, then both of its threads");
    let mut seen: Vec<(usize, u32)> = vec![];
    for l in 0..layers {
        for (part, rows) in [(0, 64), (2, 256)] {
            let t = &g.tensors[&format!("blk.{l}.ffn_{}_exps.weight", PARTS[part])];
            if seen.contains(&(part, t.typ)) {
                continue;
            }
            seen.push((part, t.typ));
            let (cols, kq) = (t.dims[0] as usize, Kq::of(t.typ));
            assert!(kq.is_some() || t.typ == gguf::IQ4_NL, "experts in K-quants, IQ4_XS or IQ4_NL");
            let mut w = vec![0u8; rows * kq.map_or(cols / 32 * 18, |k| k.row_bytes(cols))];
            file.seek(SeekFrom::Start(t.offset)).expect("a seek in the model file");
            file.read_exact(&mut w).expect("a read of the model file");
            let product = |xs: &[&[f32]], ys: &mut [&mut [f32]]| match kq {
                Some(k) => k.gemv_many(&w, xs, ys),
                None => keyhole_engine::mxfp4::Format::Iq4nl.gemv_many(&w, xs, ys),
            };
            let rate = |n: usize, pins: &[usize]| {
                let run = || {
                    team(pins.len(), Some(pins), &|i| {
                        let x = crate::cpu::floats(n * cols, 1 + i as u64);
                        let xs: Vec<&[f32]> = x.chunks(cols).collect();
                        let mut y = vec![0f32; n * rows];
                        for _ in 0..REPS {
                            let mut ys: Vec<&mut [f32]> = y.chunks_mut(rows).collect();
                            product(&xs, &mut ys);
                        }
                        black_box(&y);
                    })
                };
                let best = (0..5).map(|_| run()).fold(f64::MAX, f64::min);
                (pins.len() * REPS * w.len()) as f64 / best / 1e9
            };
            let parts: Vec<String> = [1, 2, 3, 4, 8].iter().map(|&n| format!("{n}: {:.1} {:.1}", rate(n, &[0]), rate(n, &[0, 1]))).collect();
            println!("  layer {l}'s {} {} {rows} x {cols}: {}", PARTS[part], kq.map_or("IQ4_NL", |k| k.name()), parts.join("; "));
        }
    }
}

/// The K-quant kernel's products of several vectors over the columns in tiles, against the
/// kernel that passes over all of every vector for each row (`Kq::gemv_many_by`): a task's rows
/// of the first layer's gate of each packing the file's experts have (32 of the model's width)
/// and of its down (128 of ff), in the core's cache, on one core's first thread and then on both
/// of its threads; ns a block of 256 weights and vector at the best of 3 runs, each checked for
/// the kernel's bits. The path is the one `simd` picks (KEYHOLE_SIMD=avx2 for the AVX2 path).
pub fn tiles(path: &Path, only: Option<&str>, asked: &[String], counts: &[usize]) {
    use keyhole_engine::kquants::Tiles;
    let g = gguf::read(path).expect("the model file's header");
    let mut file = File::open(path).expect("the model file");
    let layers = g.ints["qwen4exp.block_count"] as usize - g.ints.get("qwen4exp.nextn_predict_layers").map_or(0, |&n| n as usize);
    let plan = |group: usize, kb: usize, per: usize, rows: usize| Some(Tiles { group, bytes: kb << 10, per, rows, least: 1 });
    // A plan asked for as PERxROWSgGROUPkKB, e.g. 4x2g32k8.
    let parse = |s: &str| -> Option<Tiles> {
        let (per, rest) = s.split_once('x')?;
        let (rows, rest) = rest.split_once('g')?;
        let (group, kb) = rest.split_once('k')?;
        plan(group.parse().ok()?, kb.parse().ok()?, per.parse().ok()?, rows.parse().ok()?)
    };
    let mut plans: Vec<Option<Tiles>> = vec![None];
    plans.extend(asked.iter().map(|s| Some(parse(s).unwrap_or_else(|| panic!("a plan is PERxROWSgGROUPkKB, not {s}")))));
    if asked.is_empty() {
        plans.extend([plan(16, 8, 4, 2), plan(16, 8, 4, 1), plan(32, 8, 4, 2), plan(16, 16, 4, 2), plan(16, 8, 8, 1), plan(16, 16, 8, 1), plan(16, 16, 8, 2), plan(16, 32, 8, 2)]);
    }
    let name = |p: &Option<Tiles>| p.map_or("as built".to_string(), |p| format!("{}x{} g{} {}K", p.per, p.rows, p.group, p.bytes >> 10));
    println!("ns a block of 256 weights and vector, best of 3; one thread, then (/) both threads of the core. Plans: vectors a decode x rows side by side, rows a group, KB of the vectors a tile");
    println!("  {}", plans.iter().map(name).collect::<Vec<_>>().join(" | "));
    let mut seen: Vec<(usize, u32)> = vec![];
    for l in 0..layers {
        for (part, rows) in [(0, 32), (2, 128)] {
            let t = &g.tensors[&format!("blk.{l}.ffn_{}_exps.weight", PARTS[part])];
            if seen.contains(&(part, t.typ)) || only.is_some_and(|o| o != PARTS[part]) {
                continue;
            }
            seen.push((part, t.typ));
            let (cols, kq) = (t.dims[0] as usize, Kq::of(t.typ).expect("experts in K-quants or IQ4_XS"));
            let mut w = vec![0u8; rows * kq.row_bytes(cols)];
            file.seek(SeekFrom::Start(t.offset)).expect("a seek in the model file");
            file.read_exact(&mut w).expect("a read of the model file");
            println!("layer {l}'s {} {} {rows} x {cols}:", PARTS[part], kq.name());
            for &n in counts {
                let reps = 1600 / n + 20;
                let x = crate::cpu::floats(n * cols, 5);
                let xs: Vec<&[f32]> = x.chunks(cols).collect();
                let mut first: Vec<u32> = vec![];
                let parts: Vec<String> = plans
                    .iter()
                    .map(|&plan| {
                        let mut y = vec![0f32; n * rows];
                        let mut ys: Vec<&mut [f32]> = y.chunks_mut(rows).collect();
                        kq.gemv_many_by(&w, &xs, &mut ys, plan);
                        let bits: Vec<u32> = y.iter().map(|v| v.to_bits()).collect();
                        let same = if plan.is_none() { first = bits; "" } else if bits == first { "" } else { " NOT THE BITS" };
                        let rate = |pins: &[usize]| {
                            let run = || {
                                team(pins.len(), Some(pins), &|_| {
                                    let mut y = vec![0f32; n * rows];
                                    for _ in 0..reps {
                                        let mut ys: Vec<&mut [f32]> = y.chunks_mut(rows).collect();
                                        kq.gemv_many_by(&w, &xs, &mut ys, plan);
                                    }
                                    black_box(&y);
                                })
                            };
                            let best = (0..3).map(|_| run()).fold(f64::MAX, f64::min);
                            best * 1e9 / (reps * n * rows * cols / 256) as f64
                        };
                        format!("{:.2}/{:.2}{same}", rate(&[0]), rate(&[0, 1]))
                    })
                    .collect();
                println!("  {n:>2}: {}", parts.join(" | "));
            }
        }
    }
}

/// A buffer the kernels read, holding these words.
fn words(gpu: &Gpu, v: &[u32]) -> wgpu::Buffer {
    gpu.weights(&v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())
}

/// Kernel runs in one pass.
pub fn pass(enc: &mut wgpu::CommandEncoder, steps: &[(&ComputePipeline, &wgpu::BindGroup, (u32, u32, u32))]) {
    let mut pass = enc.begin_compute_pass(&Default::default());
    for (kernel, bind, g) in steps {
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, *bind, &[]);
        pass.dispatch_workgroups(g.0, g.1, g.2);
    }
}

/// `pass`, where a step's grid (0, 0, k) is a dispatch indirect from `args[k]`.
fn pass_args(enc: &mut wgpu::CommandEncoder, steps: &[(&ComputePipeline, &wgpu::BindGroup, (u32, u32, u32))], args: &[wgpu::Buffer]) {
    let mut pass = enc.begin_compute_pass(&Default::default());
    for (kernel, bind, g) in steps {
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, *bind, &[]);
        match g {
            (0, 0, k) => pass.dispatch_workgroups_indirect(&args[*k as usize], 0),
            _ => pass.dispatch_workgroups(g.0, g.1, g.2),
        }
    }
}

/// A short run's VRAM experts on real routing: the experts of eight layers of the file from `layer`
/// on, all of them in VRAM, and windows of a run's length taken from consecutive tokens of a routing
/// trace (tiers.rs `Trace`, the warm-up's) at those layers, a window's layer the next of the eight
/// each time: a window's experts were last read seven windows before (some 200 MB of other experts),
/// not in the card's 64 MB cache, as in a pass, where a layer's experts were last read a pass before.
/// Each run of 1 to 8 positions in several ways: as built (gate and up's grid (rows, pick,
/// position)); with the positions together (kquant_kernels::experts_in_together, the engine's unless
/// KEYHOLE_TOGETHER=0: (pick, position, rows)); with each expert read once for all the positions
/// that picked it (`shared`: kquant_kernels::run_shares, experts_in_shared, experts_out_shared and
/// run_weighted; KBENCH_DOWN_SHARED=THREADSxROWS: down's shape), and the same with gate and up
/// together and down shared (`down shared`), each checked for every word of the windows' sums
/// against as built; with only the picks no earlier position of the run made (fewer pairs, wrong
/// numbers: what the run would cost if each expert it picked were read once by today's kernels);
/// and with the positions after the first picking at random (few repeats). us a layer on the GPU's
/// clock, gate and up (with the shares' kernel), down (with the weighted sum), and both, each case
/// in turn round after round.
pub fn runs(path: &Path, trace: &Path, layer: usize, rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let mut model = Model::open(path);
    let (cols, ff, experts) = (model.cols, model.ff, model.experts);
    let (kinds, _) = model.groups.iter().find(|(_, l)| l.contains(&layer)).cloned().expect("the layer in the file");
    let layout = kk::Layout::new(cols, ff, kinds);
    let mut file: Vec<Vec<u8>> = (0..3).map(|p| vec![0u8; model.matrix_bytes(kinds, p)]).collect();
    let hots: Vec<(usize, wgpu::Buffer)> = (layer..layer + 8)
        .map(|l| {
            let mut all = vec![0u8; experts * layout.bytes()];
            for e in 0..experts {
                for (p, m) in file.iter_mut().enumerate() {
                    model.read(l, e, p, m);
                }
                kk::pack_expert([(&file[0], kinds[0]), (&file[1], kinds[1]), (&file[2], kinds[2])], cols, ff, &mut all[e * layout.bytes()..][..layout.bytes()]);
            }
            (l, gpu.weights(&all))
        })
        .collect();
    let constants = layout.constants(cols, ff);
    let (out_src, rows_out) = kk::experts_out_sized(kinds[2], ff, kk::fewer_threads());
    let (k_in, k_out) = (gpu.kernel(&kk::experts_in(kinds[0]), &constants), gpu.kernel(&out_src, &constants));
    let t_in = gpu.kernel(&kk::experts_in_together(kinds[0]), &constants);
    // With the positions together, KBENCH_DOWN=THREADSxROWS: down in that shape
    // (kquant_kernels::experts_out_as), the positions in y. The same bits as down's.
    let shaped_out: Option<(ComputePipeline, usize)> = std::env::var("KBENCH_DOWN").ok().map(|v| {
        let (t, r) = v.split_once('x').expect("KBENCH_DOWN=THREADSxROWS");
        let shape = kk::Shape { threads: t.parse().expect("threads"), rows: r.parse().expect("rows") };
        (gpu.kernel(&kk::experts_out_as(kinds[2], ff, shape), &constants), shape.rows)
    });
    // Each expert read once: the shares, gate and up, down in its shape, the weighted sum.
    let down_shape = std::env::var("KBENCH_DOWN_SHARED").ok().map_or(kk::shared_out_shape(ff), |v| {
        let (t, r) = v.split_once('x').expect("KBENCH_DOWN_SHARED=THREADSxROWS");
        kk::Shape { threads: t.parse().expect("threads"), rows: r.parse().expect("rows") }
    });
    let k_shares = gpu.kernel(&kk::run_shares(), &[]);
    let s_in = gpu.kernel(&kk::experts_in_shared(kinds[0]), &constants);
    let s_out = gpu.kernel(&kk::experts_out_shared(kinds[2], ff, down_shape), &constants);
    let k_weighted = gpu.kernel(&kk::run_weighted(), &[("COLS", cols as f64)]);
    // Down by expert, a thread a row (kquant_rows::run_rows), on the run's columns made on the GPU.
    let k_zero = gpu.kernel(&kk::run_columns_zero(), &[("EXPERT", (layout.bytes() / 16) as f64), ("GROUPS", (ff / kk::ROWS_IN) as f64)]);
    let k_columns = gpu.kernel(&kk::run_columns(), &[("EXPERT", (layout.bytes() / 16) as f64), ("GROUPS", (ff / kk::ROWS_IN) as f64)]);
    let c_in = gpu.kernel(&kk::experts_in_columns(kinds[0]), &constants);
    let k_rows = gpu.kernel(&keyhole_engine::kquant_rows::run_rows(kinds[2], ff, kk::SHARE_MOST), &[("ROWS", cols as f64), ("BLOCKS", (ff / 256) as f64), ("AT", (2 * layout.gate) as f64)]);
    let k_taken = gpu.kernel(&kk::run_weighted_taken(), &[("COLS", cols as f64)]);
    let t = std::fs::read(trace).expect("the routing trace");
    let word = |i: usize| u32::from_le_bytes(t[4 * i..4 * i + 4].try_into().unwrap()) as usize;
    let (layers, tokens, used) = (word(0), word(1), word(2));
    assert!(word(3) == experts && word(3) <= 256 && used == USED && layer + 8 <= layers, "a trace of this model's routing");
    let picks = |token: usize, l: usize| -> Vec<u32> { t[16 + (token * layers + l) * used..][..used].iter().map(|&e| e as u32).collect() };
    const WINDOWS: usize = 64;
    println!("{}'s layers {layer} to {}: gate and up {}, down {}, {:.2} MB an expert; {WINDOWS} runs of consecutive tokens of {} ({tokens} tokens), us a layer on the GPU's clock (median of {rounds} rounds, each the best of 3); down shared in {}x{}", path.file_name().unwrap().to_string_lossy(), layer + 7, kinds[0].name(), kinds[2].name(), layout.bytes() as f64 / 1e6, trace.file_name().unwrap().to_string_lossy(), down_shape.threads, down_shape.rows);
    let xin = gpu.weights(bytes(&crate::cpu::floats(8 * cols, 3)));
    let (act, mix) = (gpu.storage((8 * 12 * ff * 4) as u64), gpu.storage((8 * cols * 4) as u64));
    // Each window's shares in a buffer of its own, so that down timed alone reads its window's.
    let shares: Vec<wgpu::Buffer> = (0..WINDOWS).map(|_| gpu.storage((8 * 12 * 4) as u64)).collect();
    let downs = gpu.storage((8 * 12 * cols * 4) as u64);
    // Each window's columns, rows of act and pairs of its picks (kquant_kernels::run_columns).
    let tables: Vec<[wgpu::Buffer; 3]> = (0..WINDOWS).map(|_| [gpu.storage(96 * 16), gpu.storage(96 * 4), gpu.storage(96 * 4)]).collect();
    let args: Vec<wgpu::Buffer> = (0..WINDOWS).map(|_| gpu.buffer(16, BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST)).collect();
    let mut r = Rng::new(7);
    // A case: its name, pairs and experts a layer, and each window's dispatches, each with its part
    // (0: gate and up, 1: down).
    type Step = (usize, usize, wgpu::BindGroup, (u32, u32, u32));
    struct Case<'a> {
        name: &'a str,
        pairs: f64,
        distinct: f64,
        windows: Vec<Vec<Step>>,
    }
    let kernels: Vec<&ComputePipeline> = vec![&k_in, &k_out, &t_in, &k_shares, &s_in, &s_out, &k_weighted, shaped_out.as_ref().map_or(&k_out, |s| &s.0), &k_columns, &k_rows, &k_taken, &c_in, &k_zero];
    let [kin, kout, tin, kshares, sin, sout, kweighted, kshaped, kcolumns, krows, ktaken, cin, kzero] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    // KBENCH_COUNTS=4,8: only those runs' lengths.
    let counts: Vec<usize> = std::env::var("KBENCH_COUNTS").map_or(vec![1, 2, 3, 4, 5, 6, 8], |v| v.split(',').map(|c| c.parse().expect("KBENCH_COUNTS=4,8")).collect());
    for count in counts {
        // KBENCH_CASES=a,b: only those cases (as built is always first: the bits are checked against it).
        let all: &[&str] = if count == 1 { &["as built", "positions together"] } else { &["as built", "positions together", "shared", "shared up", "columns", "down shared", "rows down", "each expert once", "random", "together again"] };
        let wanted = std::env::var("KBENCH_CASES").ok();
        let cases: Vec<&str> = all.iter().copied().filter(|c| *c == "as built" || wanted.as_ref().is_none_or(|w| w.split(',').any(|x| x == *c))).collect();
        let mut made: Vec<Case> = vec![];
        let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.load(&pos, 0, &keyhole_engine::qwen4_kernels::pos(0, count));
        for &case in &cases {
            let (mut pairs, mut distinct) = (0usize, 0usize);
            let routeds: Vec<wgpu::Buffer> = (0..WINDOWS)
                .map(|k| {
                    let start = k * tokens / WINDOWS;
                    let mut seen: Vec<u32> = vec![];
                    let v: Vec<u8> = (0..count)
                        .flat_map(|p| {
                            let mut mine = picks(start + p, hots[k % 8].0);
                            if p > 0 && case == "random" {
                                mine.clear();
                                while mine.len() < USED {
                                    let e = (r.next() % experts as u64) as u32;
                                    if !mine.contains(&e) {
                                        mine.push(e);
                                    }
                                }
                            }
                            let new: Vec<u32> = mine.iter().copied().filter(|e| !seen.contains(e)).collect();
                            distinct += new.len();
                            seen.extend(&new);
                            let these = if case == "each expert once" { new } else { mine };
                            pairs += these.len();
                            routed(&these)
                        })
                        .collect();
                    gpu.weights(&v)
                })
                .collect();
            let in_grid = (USED as u32, count as u32, (ff / kk::ROWS_IN) as u32);
            let out_grid = ((cols / rows_out) as u32, count as u32, 1);
            let shared_out_grid = (USED as u32, count as u32, (cols / kk::rows_out_shared(down_shape)) as u32);
            let windows = routeds
                .iter()
                .enumerate()
                .map(|(k, b)| {
                    let (hot, shares, [columns, xrow, take], args) = (&hots[k % 8].1, &shares[k], &tables[k], &args[k]);
                    let bind = |kernel: usize, buffers: &[&wgpu::Buffer]| gpu.bind(kernels[kernel], buffers);
                    match case {
                        // Gate and up shared, down as built.
                        "shared up" => vec![
                            (0, kshares, bind(kshares, &[&pos, b, shares]), (1, 1, 1)),
                            (0, sin, bind(sin, &[b, hot, &xin, &act, shares]), in_grid),
                            (1, kout, bind(kout, &[b, hot, &act, &mix]), out_grid),
                        ],
                        "positions together" | "together again" => match &shaped_out {
                            Some((_, rows)) => vec![(0, tin, bind(tin, &[b, hot, &xin, &act]), in_grid), (1, kshaped, bind(kshaped, &[b, hot, &act, &mix]), ((cols / rows) as u32, count as u32, 1))],
                            None => vec![(0, tin, bind(tin, &[b, hot, &xin, &act]), in_grid), (1, kout, bind(kout, &[b, hot, &act, &mix]), out_grid)],
                        },
                        "shared" => vec![
                            (0, kshares, bind(kshares, &[&pos, b, shares]), (1, 1, 1)),
                            (0, sin, bind(sin, &[b, hot, &xin, &act, shares]), in_grid),
                            (1, sout, bind(sout, &[b, hot, &act, &downs, shares]), shared_out_grid),
                            (1, kweighted, bind(kweighted, &[b, &downs, &mix]), ((cols / 64) as u32, count as u32, 1)),
                        ],
                        // Gate and up by the run's experts, dispatched as many as there are
                        // (an indirect dispatch: its y is 0 in the step's tuple); down as built.
                        "columns" => vec![
                            (0, kcolumns, bind(kcolumns, &[&pos, b, columns, xrow, take, args]), (1, 1, 1)),
                            (0, cin, bind(cin, &[columns, hot, &xin, &act, xrow]), (0, 0, k as u32)),
                            (1, kout, bind(kout, &[b, hot, &act, &mix]), out_grid),
                        ],
                        "rows down" => vec![
                            (0, kshares, bind(kshares, &[&pos, b, shares]), (1, 1, 1)),
                            (0, sin, bind(sin, &[b, hot, &xin, &act, shares]), in_grid),
                            (1, kzero, bind(kzero, &[&pos, b, columns, xrow, take, args]), (1, 1, 1)),
                            (1, krows, bind(krows, &[columns, hot, &act, &downs, xrow]), ((count * USED) as u32, (cols / 64) as u32, 1)),
                            (1, ktaken, bind(ktaken, &[b, &downs, &mix, take]), ((cols / 64) as u32, count as u32, 1)),
                        ],
                        "down shared" => vec![
                            (0, kshares, bind(kshares, &[&pos, b, shares]), (1, 1, 1)),
                            (0, tin, bind(tin, &[b, hot, &xin, &act]), in_grid),
                            (1, sout, bind(sout, &[b, hot, &act, &downs, shares]), shared_out_grid),
                            (1, kweighted, bind(kweighted, &[b, &downs, &mix]), ((cols / 64) as u32, count as u32, 1)),
                        ],
                        _ => vec![(0, kin, bind(kin, &[b, hot, &xin, &act]), ((ff / kk::ROWS_IN) as u32, USED as u32, count as u32)), (1, kout, bind(kout, &[b, hot, &act, &mix]), out_grid)],
                    }
                })
                .collect();
            made.push(Case { name: case, pairs: pairs as f64 / WINDOWS as f64, distinct: distinct as f64 / WINDOWS as f64, windows });
        }
        // Every window's sums against as built's: the same bits.
        let sums = |m: &Case| -> Vec<u32> {
            let mut all = vec![];
            for steps in &m.windows {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                pass_args(&mut enc, &steps.iter().map(|(_, k, b, g)| (kernels[*k], b, *g)).collect::<Vec<_>>(), &args);
                let mut out = vec![0f32; count * cols];
                gpu.finish(enc, &mix, &gpu.staging((count * cols * 4) as u64), &mut out);
                all.extend(out.iter().map(|v| v.to_bits()));
            }
            all
        };
        let want = sums(&made[0]);
        let same: Vec<bool> = made.iter().map(|m| sums(m) == want).collect();
        // [case][gate and up, down, both] samples
        let mut times = vec![[vec![], vec![], vec![]]; made.len()];
        for _ in 0..rounds {
            for (c, case) in made.iter().enumerate() {
                for part in 0..3 {
                    let steps: Vec<(&ComputePipeline, &wgpu::BindGroup, (u32, u32, u32))> = case.windows.iter().flatten().filter(|s| part == 2 || s.0 == part).map(|(_, k, b, g)| (kernels[*k], b, *g)).collect();
                    times[c][part].push(timed(&gpu, stamps, 3, |enc| pass_args(enc, &steps, &args)).0 / WINDOWS as f64);
                }
            }
        }
        for (c, case) in made.iter().enumerate() {
            let [a, b, both] = [0, 1, 2].map(|p| median(&times[c][p]) * 1e6);
            let bits = match (case.name, same[c]) {
                ("as built" | "each expert once" | "random", _) => "",
                (_, true) => ", the same bits",
                (_, false) => ", NOT THE BITS",
            };
            println!("  {count} position(s), {}: {:.1} pairs ({:.1} experts) a layer; gate and up {a:.1}, down {b:.1}, both {both:.1} us ({:.2} us a pair){bits}", case.name, case.pairs, case.distinct, both / case.pairs);
        }
    }
}

/// The file's dense K-quant products of short rows (fewer than 1,024 weights, so fewer than 32 units:
/// UD-IQ4_XS's hc_attn_up and hc_ffn_up, Q6_K 8,192 x 256), where PRODUCT's 32 threads a row leave
/// all but a row's units idle: a step's and runs' of 2, 3, 4, 6 and 8 positions as built (`product`, the runs
/// in `run_shape`) against `step_as` in each shape that fits (`threads` a row, `rows` a group), a
/// position a workgroup, each checked for every word against the step's kernel at every position.
/// Each matrix over again in copies filling 256 MB, so read cold; us a matrix on the GPU's clock, the
/// median of ROUNDS rounds, each form in turn.
pub fn narrow(path: &Path, rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let mut model = Model::open(path);
    let mut seen: Vec<(Kq, usize, usize)> = vec![];
    let mut names: Vec<String> = model.g.tensors.keys().cloned().collect();
    names.sort();
    for name in names {
        let t = &model.g.tensors[&name];
        let Some(kq) = Kq::of(t.typ) else { continue };
        let (cols, rows) = (t.dims[0] as usize, t.dims.get(1).copied().unwrap_or(1) as usize);
        if t.dims.len() != 2 || name.starts_with("token_embd") || name.contains("_exps") || cols >= 1024 || seen.contains(&(kq, rows, cols)) {
            continue;
        }
        seen.push((kq, rows, cols));
        let size = kk::vram_bytes(kq, rows, cols);
        let stride = size.div_ceil(256) * 256;
        let copies = (256usize << 20).div_ceil(stride);
        let file = model.rows(&name, rows, kq.row_bytes(cols));
        let mut packed = vec![0u8; copies * stride];
        kk::pack(kq, &file, &mut packed[..size]);
        drop(file);
        for c in 1..copies {
            packed.copy_within(..size, c * stride);
        }
        let ws = gpu.weights(&packed);
        drop(packed);
        let x = gpu.weights(bytes(&crate::cpu::floats(8 * cols, 9)));
        let y = gpu.storage((8 * rows * 4) as u64);
        let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
        let pos = |count: usize| {
            let p = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&p, 0, &keyhole_engine::qwen4_kernels::pos(0, count));
            p
        };
        let bind = |kernel: &ComputePipeline, p: &wgpu::Buffer, c: usize| {
            let weights = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ws, offset: (c * stride) as u64, size: std::num::NonZeroU64::new(size as u64) });
            let entries = [(0, p.as_entire_binding()), (1, weights), (2, x.as_entire_binding()), (3, y.as_entire_binding())].map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &kernel.get_bind_group_layout(0), entries: &entries })
        };
        let read_y = |kernel: &ComputePipeline, count: usize, grid: (u32, u32, u32)| -> Vec<u32> {
            let p = pos(count);
            let b = bind(kernel, &p, 0);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            pass(&mut enc, &[(kernel, &b, grid)]);
            let mut out = vec![0f32; count * rows];
            gpu.finish(enc, &y, &gpu.staging((count * rows * 4) as u64), &mut out);
            out.iter().map(|v| v.to_bits()).collect()
        };
        let units = cols / 32;
        let step = gpu.kernel(&kk::product(kq, 1, 1), &constants);
        // Each position's rows as a step gives them: the step's kernel a position at a time.
        let want: Vec<u32> = (0..8)
            .flat_map(|t| {
                let p = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&p, 0, &keyhole_engine::qwen4_kernels::pos(0, 1));
                let xt = gpu.weights(bytes(&crate::cpu::floats(8 * cols, 9)[t * cols..][..cols]));
                let weights = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ws, offset: 0, size: std::num::NonZeroU64::new(size as u64) });
                let entries = [(0, p.as_entire_binding()), (1, weights), (2, xt.as_entire_binding()), (3, y.as_entire_binding())].map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
                let b = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &step.get_bind_group_layout(0), entries: &entries });
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                pass(&mut enc, &[(&step, &b, kk::product_groups(rows, 1, 1, 1))]);
                let mut out = vec![0f32; rows];
                gpu.finish(enc, &y, &gpu.staging((rows * 4) as u64), &mut out);
                out.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
            })
            .collect();
        println!("{name} {kq:?} {rows} x {cols} ({units} units a row), {:.2} MB, floor {:.1} us at 540 GB/s; us a matrix (median of {rounds})", size as f64 / 1e6, size as f64 / 540e3);
        for count in [1usize, 2, 3, 4, 6, 8] {
            // (label, kernel, grid)
            let mut forms: Vec<(String, ComputePipeline, (u32, u32, u32))> = vec![];
            let (r, t) = match count {
                1 => (1, 1),
                2 | 4 => kk::run_shape(rows, cols, count),
                3 => kk::run_shape(rows, cols, 4),
                _ => kk::run_shape(rows, cols, 8),
            };
            forms.push((format!("as built ({r}x{t})"), gpu.kernel(&kk::product(kq, r, t), &constants), kk::product_groups(rows, count, r, t)));
            for threads in [8usize, 4, 2, 1] {
                if units % threads != 0 {
                    continue;
                }
                for q in [1usize, 2, 4] {
                    let shape = kk::Shape { threads, rows: q };
                    forms.push((format!("{threads} threads x {q}"), gpu.kernel(&kk::step_as(kq, cols, shape), &constants), kk::groups_of(rows, count, kk::rows_a_group(shape))));
                }
            }
            let p = pos(count);
            let binds: Vec<Vec<wgpu::BindGroup>> = forms.iter().map(|f| (0..copies).map(|c| bind(&f.1, &p, c)).collect()).collect();
            let mut times = vec![vec![]; forms.len()];
            for _ in 0..rounds {
                for (i, f) in forms.iter().enumerate() {
                    let steps: Vec<(&ComputePipeline, &wgpu::BindGroup, (u32, u32, u32))> = binds[i].iter().map(|b| (&f.1, b, f.2)).collect();
                    times[i].push(timed(&gpu, stamps, 3, |enc| pass(enc, &steps)).0 / copies as f64);
                }
            }
            let line: Vec<String> = forms
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let same = read_y(&f.1, count, f.2) == want[..count * rows];
                    format!("{} {:.2}{}", f.0, median(&times[i]) * 1e6, if same { "" } else { " NOT THE BITS" })
                })
                .collect();
            println!("  {count} position(s): {}", line.join("; "));
        }
    }
}

/// kernels::routed for these picks, weights 1/8 each.
pub fn routed(picks: &[u32]) -> [u8; 112] {
    keyhole_engine::kernels::routed(picks, &vec![1.0 / USED as f32; picks.len()])
}

pub fn gpu(path: &Path) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let us = |s: f64| s * 1e6;
    let mut model = Model::open(path);
    let (cols, ff) = (model.cols, model.ff);
    const EXPERTS: usize = 96; // of one layer: 170 to 590 MB, more than twice the card's 64 MB cache
    for (kinds, layers) in model.groups.clone() {
        let down = kinds[2];
        let layout = kk::Layout::new(cols, ff, kinds);
        let mut layer = vec![0u8; EXPERTS * layout.bytes()];
        let mut file: Vec<Vec<u8>> = (0..3).map(|p| vec![0u8; model.matrix_bytes(kinds, p)]).collect();
        for e in 0..EXPERTS {
            for (p, m) in file.iter_mut().enumerate() {
                model.read(layers[0], e, p, m);
            }
            kk::pack_expert([(&file[0], kinds[0]), (&file[1], kinds[1]), (&file[2], down)], cols, ff, &mut layer[e * layout.bytes()..][..layout.bytes()]);
        }
        let hot = gpu.weights(&layer);
        drop(layer);
        let constants = layout.constants(cols, ff);
        let (k_in, k_out) = (gpu.kernel(&kk::experts_in(kinds[0]), &constants), gpu.kernel(&kk::experts_out(down), &constants));
        let expert_mb = layout.bytes() as f64 / 1e6;
        println!("experts with a {down:?} down (layer {}'s first {EXPERTS}): {expert_mb:.2} MB each in VRAM; a layer's {USED} picks, us on the GPU's clock (best, median of 20 runs of {} layers in a pass, every expert once a run)", layers[0], EXPERTS / USED);
        // Runs of 1 to 8 positions, each position 8 picks: in each layer of a run, the first position's are
        // that layer's eighth of the 96, the others' at random among them.
        for count in [1usize, 2, 4, 8] {
            let mut r = Rng::new(count as u64);
            let windows = EXPERTS / USED;
            let routeds: Vec<wgpu::Buffer> = (0..windows)
                .map(|k| {
                    let v: Vec<u8> = (0..count)
                        .flat_map(|t| {
                            let mut picks: Vec<u32> = vec![];
                            while picks.len() < USED {
                                let e = if t == 0 { USED * k + picks.len() } else { (r.next() % EXPERTS as u64) as usize } as u32;
                                if !picks.contains(&e) {
                                    picks.push(e);
                                }
                            }
                            routed(&picks)
                        })
                        .collect();
                    gpu.weights(&v)
                })
                .collect();
            let xin = gpu.weights(bytes(&crate::cpu::floats(count * cols, 3)));
            let (act, mix) = (gpu.storage((count * 12 * ff * 4) as u64), gpu.storage((count * cols * 4) as u64));
            let binds: Vec<(wgpu::BindGroup, wgpu::BindGroup)> = routeds.iter().map(|b| (gpu.bind(&k_in, &[b, &hot, &xin, &act]), gpu.bind(&k_out, &[b, &hot, &act, &mix]))).collect();
            let steps: Vec<(&ComputePipeline, &wgpu::BindGroup, (u32, u32, u32))> = binds.iter().flat_map(|(i, o)| [(&k_in, i, ((ff / kk::ROWS_IN) as u32, USED as u32, count as u32)), (&k_out, o, ((cols / kk::ROWS_OUT) as u32, count as u32, 1))]).collect();
            let (best, mid) = timed(&gpu, stamps, 20, |enc| pass(enc, &steps));
            let (best, mid) = (best / windows as f64, mid / windows as f64);
            let read = (count * USED) as f64 * layout.bytes() as f64; // each position reads its own picks
            println!("  {count} position(s): {:.1} {:.1} us a layer, {:.2} us an expert read, {:.0} GB/s as read ({:.0} GB/s at the median)", us(best), us(mid), us(best) / (count * USED) as f64, read / best / 1e9, read / mid / 1e9);
            if count == 1 {
                // The step's kernels in other shapes: rows a workgroup of gate and up, and of down.
                let mix_of = |k_in: &ComputePipeline, k_out: &ComputePipeline, rows_in: usize, rows_out: usize| -> Vec<u32> {
                    let (bi, bo) = (gpu.bind(k_in, &[&routeds[0], &hot, &xin, &act]), gpu.bind(k_out, &[&routeds[0], &hot, &act, &mix]));
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    pass(&mut enc, &[(k_in, &bi, ((ff / rows_in) as u32, USED as u32, 1)), (k_out, &bo, ((cols / rows_out) as u32, 1, 1))]);
                    let mut out = vec![0f32; cols];
                    gpu.finish(enc, &mix, &gpu.staging((cols * 4) as u64), &mut out);
                    out.iter().map(|v| v.to_bits()).collect()
                };
                let want = mix_of(&k_in, &k_out, kk::ROWS_IN, kk::ROWS_OUT);
                let mut line = "    other shapes, us a layer (best, median): ".to_string();
                for (rows_in, rows_out) in [(2, 2), (4, 2), (1, 1), (1, 4)] {
                    let (ki, ko) = (gpu.kernel(&kk::experts_in_with(kinds[0], rows_in), &constants), gpu.kernel(&kk::experts_out_with(down, rows_out), &constants));
                    let same = mix_of(&ki, &ko, rows_in, rows_out) == want;
                    let binds: Vec<(wgpu::BindGroup, wgpu::BindGroup)> = routeds.iter().map(|b| (gpu.bind(&ki, &[b, &hot, &xin, &act]), gpu.bind(&ko, &[b, &hot, &act, &mix]))).collect();
                    let steps: Vec<(&ComputePipeline, &wgpu::BindGroup, (u32, u32, u32))> = binds.iter().flat_map(|(i, o)| [(&ki, i, ((ff / rows_in) as u32, USED as u32, 1)), (&ko, o, ((cols / rows_out) as u32, 1, 1))]).collect();
                    let (b, m) = timed(&gpu, stamps, 20, |enc| pass(enc, &steps));
                    line += &format!(" in {rows_in} out {rows_out}: {:.1} {:.1}{};", us(b) / windows as f64, us(m) / windows as f64, if same { "" } else { " NOT THE BITS" });
                }
                println!("{line}");
            }
        }
        // A long batch by expert: 256 positions, 8 picks each among the 96.
        let (positions, mut r) = (256usize, Rng::new(99));
        let picks: Vec<Vec<u32>> = (0..positions)
            .map(|_| {
                let mut p: Vec<u32> = vec![];
                while p.len() < USED {
                    let e = (r.next() % EXPERTS as u64) as u32;
                    if !p.contains(&e) {
                        p.push(e);
                    }
                }
                p
            })
            .collect();
        let (mut columns, mut xrow, mut take) = (vec![], vec![], vec![u32::MAX; positions * USED]);
        for e in 0..EXPERTS as u32 {
            let start = xrow.len();
            for (t, p) in picks.iter().enumerate() {
                if let Some(j) = p.iter().position(|&q| q == e) {
                    take[t * USED + j] = xrow.len() as u32;
                    xrow.push(t as u32);
                }
            }
            for first in (start..xrow.len()).step_by(kk::TE) {
                columns.extend([e * layout.expert as u32, first as u32, (xrow.len() - first).min(kk::TE) as u32, 0]);
            }
        }
        let (pairs, ncols) = (xrow.len(), columns.len() / 4);
        let mut picked = vec![0u32; positions * 3 * USED];
        for t in 0..positions {
            for j in 0..USED {
                picked[(3 * t + 1) * USED + j] = (1.0f32 / USED as f32).to_bits();
            }
        }
        let own: Vec<u32> = (0..pairs as u32).collect();
        let (cols_b, xrow_b, own_b, take_b, picked_b) = (words(&gpu, &columns), words(&gpu, &xrow), words(&gpu, &own), words(&gpu, &take), words(&gpu, &picked));
        let xin = gpu.weights(bytes(&crate::cpu::floats(positions * cols, 5)));
        let (gate, up, out, mix) = (gpu.storage((pairs * ff * 4) as u64), gpu.storage((pairs * ff * 4) as u64), gpu.storage((pairs * cols * 4) as u64), gpu.storage((positions * cols * 4) as u64));
        let many = |kq: Kq, rows: usize, blocks: usize, at: usize| gpu.kernel(&kk::experts_many(kq), &[("ROWS", rows as f64), ("BLOCKS", blocks as f64), ("AT", at as f64)]);
        let (k_gate, k_up, k_down) = (many(kinds[0], ff, cols / 256, 0), many(kinds[0], ff, cols / 256, layout.gate), many(down, cols, ff / 256, 2 * layout.gate));
        let (k_act, k_sum) = (gpu.kernel(&keyhole_engine::qwen4_kernels::many_act(), &[("FF", ff as f64)]), gpu.kernel(&keyhole_engine::qwen4_kernels::many_sum(), &[("D", cols as f64), ("USED", USED as f64)]));
        let binds = [gpu.bind(&k_gate, &[&cols_b, &hot, &xin, &gate, &xrow_b]), gpu.bind(&k_up, &[&cols_b, &hot, &xin, &up, &xrow_b]), gpu.bind(&k_act, &[&gate, &up]), gpu.bind(&k_down, &[&cols_b, &hot, &gate, &out, &own_b]), gpu.bind(&k_sum, &[&take_b, &picked_b, &out, &mix])];
        let (best, mid) = timed(&gpu, stamps, 10, |enc| {
            pass(
                enc,
                &[
                    (&k_gate, &binds[0], kk::product_groups(ff, ncols, kk::RE, 1)),
                    (&k_up, &binds[1], kk::product_groups(ff, ncols, kk::RE, 1)),
                    (&k_act, &binds[2], ((ff / 64) as u32, pairs as u32, 1)),
                    (&k_down, &binds[3], kk::product_groups(cols, ncols, kk::RE, 1)),
                    (&k_sum, &binds[4], ((cols / 64) as u32, positions as u32, 1)),
                ],
            )
        });
        println!("  {positions} positions by expert ({pairs} pairs in {ncols} columns of up to {}): {:.0} {:.0} us a layer, {:.2} us a position, {:.0} GB/s of the {:.0} MB of experts", kk::TE, us(best), us(mid), us(best) / positions as f64, EXPERTS as f64 * layout.bytes() as f64 / best / 1e9, EXPERTS as f64 * expert_mb);
    }
    dense(&gpu, stamps, &mut model);
}

/// The products a step of the file's layers makes, as the engine stacks them (qwen35.rs `projection`):
/// a matrix of `rows` rows of `cols` in `kq`, and how many a token has, for a file of `layers` layers
/// with experts of `ff` (Ornith-1.5-35B-A3B's, from `engine timing`). None for another file.
fn engine_products(model: &Model) -> Option<Vec<(Kq, usize, usize, usize)>> {
    let (q4, q6) = (Kq::Q4k, Kq::Q6k);
    // Qwen4-35B-A3B's UD-IQ4_XS: attn_qkv_gate in Q5_K (30 layers), hc_attn_up and hc_ffn_up and the output in Q6_K.
    if model.g.tensors.get("blk.0.attn_qkv_gate.weight").is_some_and(|t| Kq::of(t.typ) == Some(Kq::Q5k)) {
        return Some(vec![(Kq::Q5k, 12288, 2048, 30), (q6, 8192, 256, 80), (q6, 248320, 2048, 1)]);
    }
    (model.cols == 2048 && model.ff == 512).then(|| {
        vec![
            (q6, 8192, 2048, 14),
            (q4, 12352, 2048, 16),
            (q4, 4160, 2048, 14),
            (q4, 8704, 2048, 6),
            (q4, 9216, 2048, 4),
            (q6, 512, 2048, 6),
            (q4, 2048, 4096, 40),
            (q4, 1024, 2048, 40),
            (q6, 2048, 512, 20),
            (q4, 2048, 512, 20),
            (q6, 248320, 2048, 1),
        ]
    })
}

/// A matrix of `rows` rows of `cols` in `kq` in VRAM's layout: the file's first tensor of that packing
/// and width, its rows over again, `copies` times one after another `stride` bytes apart.
fn rows_of(model: &mut Model, kq: Kq, rows: usize, cols: usize, copies: usize) -> (Vec<u8>, usize, usize) {
    let mut names: Vec<String> = model.g.tensors.iter().filter(|(n, t)| Kq::of(t.typ) == Some(kq) && t.dims.len() == 2 && t.dims[0] as usize == cols && !n.starts_with("token_embd")).map(|(n, _)| n.clone()).collect();
    names.sort();
    let name = &names[0];
    let have = model.g.tensors[name].dims[1] as usize;
    let file = model.rows(name, have, kq.row_bytes(cols));
    let mut raw = Vec::with_capacity(rows * kq.row_bytes(cols));
    while raw.len() < rows * kq.row_bytes(cols) {
        let take = (rows * kq.row_bytes(cols) - raw.len()).min(file.len());
        raw.extend_from_slice(&file[..take]);
    }
    let size = kk::vram_bytes(kq, rows, cols);
    let stride = size.div_ceil(256) * 256;
    let mut packed = vec![0u8; copies * stride];
    kk::pack(kq, &raw, &mut packed[..size]);
    for i in 1..copies {
        packed.copy_within(..size, i * stride);
    }
    (packed, size, stride)
}

/// A product's kernel to time: its name, rows a half-workgroup, positions a workgroup, and its
/// workgroups in blocks of so many tiles of rows by positions (kquant_kernels::product_blocked),
/// or in the grid's own order.
type Candidate = (String, usize, usize, Option<(usize, usize)>);

/// kbench kqshort MODEL [ROUNDS] [COUNTS]: the products of a short run (COUNTS: 2,3,4,8 unless given), on the matrices a
/// token's layers have (`engine_products`), in the shapes rows a half-workgroup x positions a
/// workgroup, each checked for the bits of the step's kernel at every position: what the run's
/// products take, matrix by matrix and for the token, with the kernel the engine gave such a run
/// (1 x 8) against the fastest.
pub fn short(path: &Path, rounds: usize, counts: &[usize]) {
    const SHAPES: [(usize, usize); 15] = [(1, 1), (1, 2), (2, 2), (4, 2), (1, 4), (2, 4), (4, 4), (8, 4), (1, 8), (2, 8), (4, 8), (4, 5), (4, 6), (4, 7), (2, 6)];
    let candidates: Vec<Candidate> = SHAPES.iter().map(|&(r, t)| (format!("{r}x{t}"), r, t, None)).collect();
    products(path, rounds, counts, &candidates, true);
}

/// kbench kqlong MODEL [COUNT] [ROUNDS]: the same for a long piece of COUNT positions (1,354, the
/// speed of record's prompt), the layers' products without the output matrix, which a piece
/// computes for its last position alone: the batch's kernel as the engine has it (4 x 8 in the
/// grid's order) against other shapes and orders.
pub fn long(path: &Path, count: usize, rounds: usize) {
    let mut candidates: Vec<Candidate> = vec![("4x8".into(), 4, 8, None), ("8x4".into(), 8, 4, None)];
    for (r, t, br, bp) in [(4, 8, 64, 16), (4, 8, 32, 16), (4, 8, 64, 8), (4, 8, 128, 16), (4, 8, 32, 32), (4, 4, 64, 16), (4, 4, 64, 32), (8, 4, 64, 16), (2, 8, 64, 16), (2, 8, 128, 16)] {
        candidates.push((format!("{r}x{t} in blocks of {br}x{bp}"), r, t, Some((br, bp))));
    }
    products(path, rounds, &[count], &candidates, false);
}

/// kbench kqmany MODEL [COUNT] [ROUNDS]: a piece's experts by expert (kquant_kernels::experts_many):
/// COUNT positions of 8 picks each at random among a layer's 256 experts in VRAM, each expert's
/// pairs in columns of up to TE; gate, up, the activation, down and the sum in the engine's order,
/// the by-expert kernel's workgroups in the grid's own order (as it was before its blocks) and in
/// blocks, `experts_many`'s among them, each checked for the positions' sums.
pub fn many(path: &Path, count: usize, rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let mut model = Model::open(path);
    let (cols, ff, experts) = (model.cols, model.ff, model.experts);
    for (kinds, layers) in model.groups.clone() {
        let down = kinds[2];
        let layout = kk::Layout::new(cols, ff, kinds);
        let mut layer = vec![0u8; experts * layout.bytes()];
        let mut file: Vec<Vec<u8>> = (0..3).map(|p| vec![0u8; model.matrix_bytes(kinds, p)]).collect();
        for e in 0..experts {
            for (p, m) in file.iter_mut().enumerate() {
                model.read(layers[0], e, p, m);
            }
            kk::pack_expert([(&file[0], kinds[0]), (&file[1], kinds[1]), (&file[2], down)], cols, ff, &mut layer[e * layout.bytes()..][..layout.bytes()]);
        }
        let hot = gpu.weights(&layer);
        drop(layer);
        let mut r = Rng::new(17);
        let picks: Vec<Vec<u32>> = (0..count)
            .map(|_| {
                let mut p: Vec<u32> = vec![];
                while p.len() < USED {
                    let e = (r.next() % experts as u64) as u32;
                    if !p.contains(&e) {
                        p.push(e);
                    }
                }
                p
            })
            .collect();
        // Each expert's pairs, and columns of up to `te` of them (`columns` as the engine makes them).
        let (mut xrow, mut take, mut spans) = (vec![], vec![u32::MAX; count * USED], vec![]);
        for e in 0..experts as u32 {
            let start = xrow.len();
            for (t, p) in picks.iter().enumerate() {
                if let Some(j) = p.iter().position(|&q| q == e) {
                    take[t * USED + j] = xrow.len() as u32;
                    xrow.push(t as u32);
                }
            }
            spans.push((e, start, xrow.len()));
        }
        let columns_of = |te: usize| -> Vec<u32> { spans.iter().flat_map(|&(e, start, end)| (start..end).step_by(te).flat_map(move |first| [e * layout.expert as u32, first as u32, (end - first).min(te) as u32, 0])).collect() };
        let pairs = xrow.len();
        let mut picked = vec![0u32; count * 3 * USED];
        for t in 0..count {
            for j in 0..USED {
                picked[(3 * t + 1) * USED + j] = (1.0f32 / USED as f32).to_bits();
            }
        }
        let own: Vec<u32> = (0..pairs as u32).collect();
        let (xrow_b, own_b, take_b, picked_b) = (words(&gpu, &xrow), words(&gpu, &own), words(&gpu, &take), words(&gpu, &picked));
        let xin = gpu.weights(bytes(&crate::cpu::floats(count * cols, 5)));
        let (gate, up, out, mix) = (gpu.storage((pairs * ff * 4) as u64), gpu.storage((pairs * ff * 4) as u64), gpu.storage((pairs * cols * 4) as u64), gpu.storage((count * cols * 4) as u64));
        let (k_act, k_sum) = (gpu.kernel(&keyhole_engine::qwen4_kernels::many_act(), &[("FF", ff as f64)]), gpu.kernel(&keyhole_engine::qwen4_kernels::many_sum(), &[("D", cols as f64), ("USED", USED as f64)]));
        let (b_act, b_sum) = (gpu.bind(&k_act, &[&gate, &up]), gpu.bind(&k_sum, &[&take_b, &picked_b, &out, &mix]));
        // (name, rows a half-workgroup, pairs a column, blocks of tiles of rows by columns)
        let mut shapes: Vec<(String, usize, usize, usize, usize)> = vec![("in the grid's order".into(), kk::RE, kk::TE, 1, 1 << 20), (format!("experts_many: {}x{} in blocks of 64x16", kk::RE, kk::TE), kk::RE, kk::TE, 64, 16)];
        for (r, t) in [(4, 8), (2, 8), (1, 8), (4, 6), (2, 4), (8, 4), (2, 16)] {
            shapes.push((format!("{r}x{t} in blocks of 64x16"), r, t, 64, 16));
        }
        // keyhole_engine::kquant_rows: a thread a row (rows a half-workgroup 0 marks it).
        for t in [8, keyhole_engine::kquant_rows::ROW_PAIRS] {
            shapes.push((format!("a thread a row, {t} pairs a column"), 0, t, 0, 0));
        }
        // A thread a row for gate and up, experts_many's down on its own columns (blocks of rows 1
        // marks it).
        shapes.push((format!("a thread a row for gate and up ({} pairs a column), experts_many's down", keyhole_engine::kquant_rows::ROW_PAIRS), 0, keyhole_engine::kquant_rows::ROW_PAIRS, 1, 0));
        // The row kernel with IQ4_XS's gate and up reading each sum's codes ahead (blocks of rows 2).
        shapes.push((format!("a thread a row, {} pairs a column, IQ4_XS's codes read ahead", keyhole_engine::kquant_rows::ROW_PAIRS), 0, keyhole_engine::kquant_rows::ROW_PAIRS, 2, 0));
        let mixed = |c: usize| shapes[c].1 == 0 && shapes[c].3 == 1;
        let kernels: Vec<[ComputePipeline; 3]> = shapes
            .iter()
            .map(|&(_, re, te, br, bc)| {
                let source = |kq: Kq, down: bool, inputs: usize| match (re, br) {
                    (0, 1) if down => kk::experts_many(kq),
                    (0, 2) => keyhole_engine::kquant_rows::experts_rows_for(kq, inputs, te),
                    (0, _) => keyhole_engine::kquant_rows::experts_rows(kq, te),
                    _ => kk::experts_many_as(kq, re, te, br, bc),
                };
                let k = |kq: Kq, rows: usize, blocks: usize, at: usize| gpu.kernel(&source(kq, rows == cols, 256 * blocks), &[("ROWS", rows as f64), ("BLOCKS", blocks as f64), ("AT", at as f64)]);
                [k(kinds[0], ff, cols / 256, 0), k(kinds[0], ff, cols / 256, layout.gate), k(down, cols, ff / 256, 2 * layout.gate)]
            })
            .collect();
        let cols_bs: Vec<(wgpu::Buffer, usize)> = shapes.iter().map(|s| columns_of(s.2)).map(|c| (words(&gpu, &c), c.len() / 4)).collect();
        let down_cols: Vec<(wgpu::Buffer, usize)> = (0..shapes.len()).map(|c| columns_of(if mixed(c) { kk::te() } else { shapes[c].2 })).map(|c| (words(&gpu, &c), c.len() / 4)).collect();
        let binds: Vec<[wgpu::BindGroup; 3]> = kernels.iter().zip(cols_bs.iter().zip(&down_cols)).map(|([g, u, d], ((cols_b, _), (down_b, _)))| [gpu.bind(g, &[cols_b, &hot, &xin, &gate, &xrow_b]), gpu.bind(u, &[cols_b, &hot, &xin, &up, &xrow_b]), gpu.bind(d, &[down_b, &hot, &gate, &out, &own_b])]).collect();
        let sources = &shapes;
        let run = |c: usize| {
            let (re, ncols) = (shapes[c].1, cols_bs[c].1);
            let groups = |rows: usize| if re == 0 { (ncols as u32, keyhole_engine::kquant_rows::rows_tiles(rows)[0], 1) } else { kk::product_groups(rows, ncols, re, 1) };
            let down_groups = if mixed(c) { kk::product_groups(cols, down_cols[c].1, kk::RE, 1) } else { groups(cols) };
            vec![
                (&kernels[c][0], &binds[c][0], groups(ff)),
                (&kernels[c][1], &binds[c][1], groups(ff)),
                (&k_act, &b_act, ((ff / 64) as u32, pairs as u32, 1)),
                (&kernels[c][2], &binds[c][2], down_groups),
                (&k_sum, &b_sum, ((cols / 64) as u32, count as u32, 1)),
            ]
        };
        let ncols = cols_bs[1].1;
        let sums = |c: usize| {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.clear_buffer(&mix, 0, None);
            pass(&mut enc, &run(c));
            let mut got = vec![0f32; count * cols];
            gpu.finish(enc, &mix, &gpu.staging((count * cols * 4) as u64), &mut got);
            got.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
        };
        let want = sums(0);
        let same: Vec<bool> = (0..sources.len()).map(|c| sums(c) == want).collect();
        let t = alternation(&gpu, stamps, rounds, sources.len(), |enc, c| pass(enc, &run(c)), |enc, c| pass(enc, &run(c)));
        let macs = 3.0 * (pairs * ff * cols) as f64;
        let parts: Vec<String> = sources.iter().zip(&t).zip(&same).map(|(((name, ..), (m, _)), s)| format!("{name} {:.2} ms {:.2} T/s{}", m * 1e3, macs / m / 1e12, if *s { "" } else { " NOT THE BITS" })).collect();
        println!("  {} gate and up, {down:?} down, {count} positions by expert ({pairs} pairs in {ncols} columns of up to {}), a layer: {}", kinds[0].name(), kk::TE, parts.join("; "));
    }
}

/// Every product of `engine_products` (and the output matrix with `output`) for runs of each of
/// `counts` positions in each of `candidates`, in alternation, each checked for the step kernel's
/// bits at every position; then the token's (or the piece's) products by candidate.
fn products(path: &Path, rounds: usize, counts: &[usize], candidates: &[Candidate], output: bool) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let mut model = Model::open(path);
    let Some(mut products) = engine_products(&model) else {
        println!("kqshort and kqlong know the products of Ornith-1.5-35B-A3B's layers only");
        return;
    };
    products.retain(|p| output || p.1 < 100_000);
    let most = counts.iter().copied().max().unwrap();
    println!("a run's products, us a matrix at the median of {rounds} rounds in alternation (each the best of 3 runs, after one untimed; a run of few positions over copies of the matrix filling 256 MB); the floor: its bytes at 540 GB/s");
    // [count][candidate]: the token's microseconds.
    let mut token = vec![vec![0f64; candidates.len()]; counts.len()];
    let mut best_token = vec![0f64; counts.len()];
    let pos: Vec<wgpu::Buffer> = counts
        .iter()
        .map(|&count| {
            let p = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&p, 0, &keyhole_engine::qwen4_kernels::pos(0, count));
            p
        })
        .collect();
    for &(kq, rows, cols, runs) in &products {
        let size = kk::vram_bytes(kq, rows, cols);
        let copies = if most > 8 { 1 } else { (256usize << 20).div_ceil(size.div_ceil(256) * 256) };
        let (packed, size, stride) = rows_of(&mut model, kq, rows, cols, copies);
        let ws = gpu.weights(&packed);
        drop(packed);
        let x = gpu.weights(bytes(&crate::cpu::floats(most * cols, 9)));
        let y = gpu.storage((most * rows * 4) as u64);
        let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
        let step = gpu.kernel(&kk::product(kq, 1, 1), &constants);
        let kernels: Vec<ComputePipeline> = candidates
            .iter()
            .map(|(_, r, t, blocks)| match blocks {
                Some((br, bp)) => gpu.kernel(&kk::product_blocked(kq, *r, *t, *br, *bp), &constants),
                None => gpu.kernel(&kk::product(kq, *r, *t), &constants),
            })
            .collect();
        let mut line = format!("  {kq:?} {rows} x {cols}, {:.2} MB, {runs} a token, floor {:.1} us:", size as f64 / 1e6, size as f64 / 540e3);
        for (c, &count) in counts.iter().enumerate() {
            let binds: Vec<Vec<wgpu::BindGroup>> = kernels
                .iter()
                .map(|kernel| {
                    (0..copies)
                        .map(|i| {
                            let weights = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ws, offset: (i * stride) as u64, size: std::num::NonZeroU64::new(size as u64) });
                            let entries = [(0, pos[c].as_entire_binding()), (1, weights), (2, x.as_entire_binding()), (3, y.as_entire_binding())].map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
                            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &kernel.get_bind_group_layout(0), entries: &entries })
                        })
                        .collect()
                })
                .collect();
            let grids: Vec<(u32, u32, u32)> = candidates.iter().map(|&(_, r, t, _)| kk::product_groups(rows, count, r, t)).collect();
            let step_bind = gpu.bind(&step, &[&pos[c], &ws, &x, &y]);
            let want = read_back(&gpu, &[(&step, &step_bind, kk::product_groups(rows, count, 1, 1))], &y, count * rows);
            let same: Vec<bool> = (0..candidates.len()).map(|i| read_back(&gpu, &[(&kernels[i], &binds[i][0], grids[i])], &y, count * rows) == want).collect();
            let run = |i: usize| binds[i].iter().map(|b| (&kernels[i], b, grids[i])).collect::<Vec<_>>();
            let t = alternation(&gpu, stamps, rounds, candidates.len(), |enc, i| pass(enc, &run(i)), |enc, i| pass(enc, &run(i)));
            let us: Vec<f64> = t.iter().map(|(m, _)| m * 1e6 / copies as f64).collect();
            let best = (0..candidates.len()).filter(|&i| same[i]).min_by(|&a, &b| us[a].total_cmp(&us[b])).unwrap();
            line += &format!(" {count}: {}", candidates.iter().zip(&us).zip(&same).map(|(((name, ..), u), s)| format!("{name} {u:.1}{}", if *s { "" } else { " NOT THE BITS" })).collect::<Vec<_>>().join("; "));
            line += &format!(" (best {});", candidates[best].0);
            for i in 0..candidates.len() {
                token[c][i] += runs as f64 * us[i];
            }
            best_token[c] += runs as f64 * us[best];
        }
        println!("{line}");
    }
    for (c, &count) in counts.iter().enumerate() {
        let parts: Vec<String> = candidates.iter().zip(&token[c]).map(|((name, ..), u)| format!("{name} {:.2}", u / 1e3)).collect();
        println!("a run of {count}, the token's products, ms: {}; each matrix in its fastest {:.2}", parts.join("; "), best_token[c] / 1e3);
    }
}

/// The card's own pace of fused multiply-adds: eight chains a thread in registers, 32,768 a thread.
pub const PEAK: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let s = f32(id.x) * 1e-9;
    var a0 = s;
    var a1 = s + 0.1;
    var a2 = s + 0.2;
    var a3 = s + 0.3;
    var a4 = s + 0.4;
    var a5 = s + 0.5;
    var a6 = s + 0.6;
    var a7 = s + 0.7;
    let b = 0.9999;
    let c = 0.0001;
    for (var i = 0u; i < 1024u; i++) {
        for (var k = 0u; k < 4u; k++) {
            a0 = fma(a0, b, c);
            a1 = fma(a1, b, c);
            a2 = fma(a2, b, c);
            a3 = fma(a3, b, c);
            a4 = fma(a4, b, c);
            a5 = fma(a5, b, c);
            a6 = fma(a6, b, c);
            a7 = fma(a7, b, c);
        }
    }
    out[id.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
"#;

/// kbench kqbatch MODEL [COUNT]: a batch's products against what the card gives one. First the
/// ceiling: the card's pace of fused multiply-adds in registers, and the products' skeleton over
/// plain f32 rows (no decoding; the matrix in the card's cache); then the K-quant batch kernels of
/// the file's largest matrices for COUNT positions (1,354: the speed of record's prompt), in the
/// shapes rows a half-workgroup x positions, and the engine's shape with parts cut out. T
/// multiply-adds a second at the median of rounds in alternation.
pub fn batch(path: &Path, count: usize, rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let mut model = Model::open(path);
    // The card on its own.
    let out = gpu.storage(2048 * 256 * 4);
    let peak = gpu.kernel(PEAK, &[]);
    let bind = gpu.bind(&peak, &[&out]);
    let t = alternation(&gpu, stamps, rounds, 1, |enc, _| pass(enc, &[(&peak, &bind, (2048, 1, 1))]), |enc, _| pass(enc, &[(&peak, &bind, (2048, 1, 1))]));
    println!("the card's fused multiply-adds in registers: {:.1} T a second", 2048.0 * 256.0 * 32768.0 / t[0].0 / 1e12);
    let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&pos, 0, &keyhole_engine::qwen4_kernels::pos(0, count));
    let shapes = [(4usize, 8usize), (8, 4), (2, 16), (1, 32), (4, 4), (2, 8)];
    let line = |what: &str, macs: f64, all: &[(String, ComputePipeline, (u32, u32, u32))], binds: &[wgpu::BindGroup], same: &[bool]| {
        let t = alternation(&gpu, stamps, rounds, all.len(), |enc, i| pass(enc, &[(&all[i].1, &binds[i], all[i].2)]), |enc, i| pass(enc, &[(&all[i].1, &binds[i], all[i].2)]));
        let parts: Vec<String> = all.iter().zip(&t).zip(same).map(|(((n, _, _), (m, _)), s)| format!("{n} {:.2} ms {:.2} T/s{}", m * 1e3, macs / m / 1e12, if *s { "" } else { " NOT THE BITS" })).collect();
        println!("  {what}: {}", parts.join("; "));
    };
    // The skeleton over plain f32 rows, 512 x 2048 (4 MB).
    {
        let (rows, cols) = (512usize, 2048usize);
        let w = gpu.weights(bytes(&crate::cpu::floats(rows * cols, 21)));
        let x = gpu.weights(bytes(&crate::cpu::floats(count * cols, 22)));
        let y = gpu.storage((count * rows * 4) as u64);
        let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
        let all: Vec<(String, ComputePipeline, (u32, u32, u32))> = shapes.iter().map(|&(r, t)| (format!("{r}x{t}"), gpu.kernel(&kk::plain_product(r, t), &constants), kk::product_groups(rows, count, r, t))).collect();
        let binds: Vec<wgpu::BindGroup> = all.iter().map(|(_, k, _)| gpu.bind(k, &[&pos, &w, &x, &y])).collect();
        line(&format!("plain f32 rows, {rows} x {cols}, {count} positions"), (rows * cols * count) as f64, &all, &binds, &vec![true; all.len()]);
    }
    // The file's matrices.
    for name in ["blk.0.attn_qkv.weight", "blk.3.attn_q.weight", "blk.0.ssm_out.weight"] {
        let t = &model.g.tensors[name];
        let (kq, cols, rows) = (Kq::of(t.typ).expect("a K-quant"), t.dims[0] as usize, t.dims[1] as usize);
        let file = model.rows(name, rows, kq.row_bytes(cols));
        let mut packed = vec![0u8; kk::vram_bytes(kq, rows, cols)];
        kk::pack(kq, &file, &mut packed);
        let w = gpu.weights(&packed);
        let x = gpu.weights(bytes(&crate::cpu::floats(count * cols, 23)));
        let y = gpu.storage((count * rows * 4) as u64);
        let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
        let mut all: Vec<(String, ComputePipeline, (u32, u32, u32))> = shapes.iter().map(|&(r, t)| (format!("{r}x{t}"), gpu.kernel(&kk::product(kq, r, t), &constants), kk::product_groups(rows, count, r, t))).collect();
        for (r, t, br, bp) in [(8, 4, 64, 16), (8, 4, 32, 32), (8, 4, 128, 8), (8, 4, 16, 64), (8, 4, 1 << 20, 1), (4, 8, 64, 16), (4, 4, 64, 16), (8, 2, 64, 32)] {
            let name = if br == 1 << 20 { format!("{r}x{t} rows first") } else { format!("{r}x{t} in blocks of {br}x{bp}") };
            all.push((name, gpu.kernel(&kk::product_blocked(kq, r, t, br, bp), &constants), kk::product_groups(rows, count, r, t)));
        }
        let binds: Vec<wgpu::BindGroup> = all.iter().map(|(_, k, _)| gpu.bind(k, &[&pos, &w, &x, &y])).collect();
        let want = read_back(&gpu, &[(&all[0].1, &binds[0], all[0].2)], &y, count * rows);
        let same: Vec<bool> = (0..all.len()).map(|i| read_back(&gpu, &[(&all[i].1, &binds[i], all[i].2)], &y, count * rows) == want).collect();
        line(&format!("{name} {kq:?} {rows} x {cols}, {count} positions"), (rows * cols * count) as f64, &all, &binds, &same);
    }
}

/// Each of `n` candidates' work timed in turn, `rounds` times over, each the best of 3 runs in
/// a round, so that a drift of the card's clock reaches all of them alike: per candidate the
/// median over the rounds and the best, in seconds. A run is `warm` (its work in the same
/// submission, not timed: the card at its clock, and the cache filled with other bytes) and
/// then `work` between two timestamps.
pub fn alternation(gpu: &Gpu, stamps: ash::vk::QueryPool, rounds: usize, n: usize, mut warm: impl FnMut(&mut wgpu::CommandEncoder, usize), mut work: impl FnMut(&mut wgpu::CommandEncoder, usize)) -> Vec<(f64, f64)> {
    let mut all = vec![vec![]; n];
    for _ in 0..rounds {
        for (c, times) in all.iter_mut().enumerate() {
            let mut best = f64::MAX;
            for _ in 0..3 {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                warm(&mut enc, c);
                gpu.stamp(&mut enc, stamps, 0, Some(2));
                work(&mut enc, c);
                gpu.stamp(&mut enc, stamps, 1, None);
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                let at = gpu.stamped(stamps, 2);
                best = best.min((at[1] - at[0]) as f64 / 1e9);
            }
            times.push(best);
        }
    }
    all.iter().map(|t| (median(t), t.iter().cloned().fold(f64::MAX, f64::min))).collect()
}

/// `out`'s words after `steps`.
pub fn read_back(gpu: &Gpu, steps: &[(&ComputePipeline, &wgpu::BindGroup, (u32, u32, u32))], out: &wgpu::Buffer, len: usize) -> Vec<u32> {
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    pass(&mut enc, steps);
    let mut got = vec![0f32; len];
    gpu.finish(enc, out, &gpu.staging((len * 4) as u64), &mut got);
    got.iter().map(|v| v.to_bits()).collect()
}

/// The shapes `kqstep` tries for gate and up, for down and for a dense step's product, as many as
/// a row's units allow (kquant_kernels::Shape).
const IN_SHAPES: [(usize, usize); 7] = [(32, 1), (32, 2), (16, 1), (16, 2), (8, 1), (8, 2), (4, 1)];
const OUT_SHAPES: [(usize, usize); 9] = [(32, 1), (32, 2), (16, 1), (16, 2), (16, 4), (8, 1), (8, 2), (8, 4), (4, 2)];
const STEP_SHAPES: [(usize, usize); 7] = [(32, 1), (32, 2), (16, 1), (16, 2), (8, 1), (8, 2), (4, 1)];


/// kbench kqstep MODEL [ROUNDS]: a step's kernels on the file's own shapes, every candidate
/// against the kernel as built, timed in alternation, each checked for its bits: the VRAM
/// experts' gate and up (a layer's 8 picks), their down, both in the step's order, and the dense
/// products of every shape and packing of the file. A layer's 256 experts in VRAM, 32 layers'
/// picks of 8: a run computes the first 16 untimed, then the last 16 timed (226 to 261 MB, four
/// times the card's cache), so that what it times comes from memory, as a step's experts do.
/// `kqstep MODEL ROUNDS experts` leaves out the dense products.
pub fn step(path: &Path, rounds: usize, dense: bool, with_experts: bool) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let mut model = Model::open(path);
    let (cols, ff) = (model.cols, model.ff);
    let experts = model.experts;
    let windows = experts / USED;
    let (warm, timed_w) = (0..windows / 2, windows / 2..windows);
    let per = timed_w.len() as f64;
    println!("the step's kernels, {rounds} rounds in alternation, each the best of 3 runs; us a layer ({} layers a run, after {} untimed) at the median of the rounds, and the best; floor: the bytes at 540 GB/s", timed_w.len(), warm.len());
    for (kinds, layers) in model.groups.clone().into_iter().filter(|_| with_experts) {
        let down = kinds[2];
        let layout = kk::Layout::new(cols, ff, kinds);
        let mut layer = vec![0u8; experts * layout.bytes()];
        let mut file: Vec<Vec<u8>> = (0..3).map(|p| vec![0u8; model.matrix_bytes(kinds, p)]).collect();
        for e in 0..experts {
            for (p, m) in file.iter_mut().enumerate() {
                model.read(layers[0], e, p, m);
            }
            kk::pack_expert([(&file[0], kinds[0]), (&file[1], kinds[1]), (&file[2], down)], cols, ff, &mut layer[e * layout.bytes()..][..layout.bytes()]);
        }
        let hot = gpu.weights(&layer);
        drop(layer);
        let constants = layout.constants(cols, ff);
        // Window k: a position's 8 picks, experts 8k to 8k + 7 in a shuffled order of the layer's.
        let order = shuffled(experts, 5);
        let routeds: Vec<wgpu::Buffer> = (0..windows).map(|k| gpu.weights(&routed(&(0..USED).map(|i| order[USED * k + i] as u32).collect::<Vec<u32>>()))).collect();
        let xin = gpu.weights(bytes(&crate::cpu::floats(cols, 3)));
        let (act, mix) = (gpu.storage((12 * ff * 4) as u64), gpu.storage((cols * 4) as u64));
        let floor = |bytes: usize| bytes as f64 * (USED as f64) / 540e3; // us a layer
        let (in_bytes, out_bytes) = (16 * 2 * layout.gate, layout.bytes() - 16 * 2 * layout.gate);
        // Gate and up: the kernel as built, then the shapes.
        let mut ins: Vec<(String, ComputePipeline, u32)> = vec![("as built".into(), gpu.kernel(&kk::experts_in(kinds[0]), &constants), (ff / kk::ROWS_IN) as u32)];
        for (threads, rows) in IN_SHAPES.iter().copied().filter(|&(t, _)| kk::fits(cols / 32, t)) {
            let shape = kk::Shape { threads, rows };
            ins.push((format!("{threads}x{rows}"), gpu.kernel(&kk::experts_in_as(kinds[0], cols, shape), &constants), (ff / kk::rows_in(shape)) as u32));
        }
        let mut outs: Vec<(String, ComputePipeline, u32)> = vec![("as built".into(), gpu.kernel(&kk::experts_out(down), &constants), (cols / kk::ROWS_OUT) as u32)];
        for (threads, rows) in OUT_SHAPES.iter().copied().filter(|&(t, _)| kk::fits(ff / 32, t)) {
            outs.push((format!("{threads}x{rows}"), gpu.kernel(&kk::experts_out_as(down, ff, kk::Shape { threads, rows }), &constants), (cols / rows) as u32));
        }
        // Gate and up with its slot read beside the count of picks, before the first wait; down as it
        // was before it read every pick's slot ahead of its loop (each read in its pick's turn); and
        // the down the load takes (kquant_kernels::experts_out_sized).
        let built_in = kk::experts_in(kinds[0]);
        let built_out = kk::experts_out(down);
        let early_in = built_in.replace(
            "    if (j >= routeds[at].n) {\n        return;\n    }\n    let m = routeds[at].slot[j / 4u][j % 4u] * EXPERT + lane / 32u * GATE;",
            "    let m = routeds[at].slot[j / 4u][j % 4u] * EXPERT + lane / 32u * GATE;\n    if (j >= routeds[at].n) {\n        return;\n    }",
        );
        let late_out = built_out.replace(
            "    var ms: array<u32, 6>;\n    for (var e = 0u; e < 6u; e++) {\n        let j = 2u * e + lane / 32u;\n        ms[e] = routeds[at].slot[j / 4u][j % 4u];\n    }\n    for (var e = 0u; e < 6u; e++) {\n        let j = 2u * e + lane / 32u;\n        if (j < n) {\n            let m = ms[e] * EXPERT + 2u * GATE;",
            "    for (var e = 0u; e < 6u; e++) {\n        let j = 2u * e + lane / 32u;\n        if (j < n) {\n            let m = routeds[at].slot[j / 4u][j % 4u] * EXPERT + 2u * GATE;",
        );
        assert!(early_in != built_in && late_out != built_out, "the kernels' text no longer has what is moved");
        ins.push(("as built, its slot read early".into(), gpu.kernel(&early_in, &constants), (ff / kk::ROWS_IN) as u32));
        // With fewer threads a row (kquant_kernels::fewer_threads).
        let (fewer_in, rows_in) = kk::experts_in_sized(kinds[0], cols, ff, true);
        ins.push(("fewer threads a row (experts_in_sized)".into(), gpu.kernel(&fewer_in, &constants), (ff / rows_in) as u32));
        outs.insert(0, ("as it was, its slots read in turn".into(), gpu.kernel(&late_out, &constants), (cols / kk::ROWS_OUT) as u32));
        let (sized, rows) = kk::experts_out_sized(down, ff, true);
        outs.push(("fewer threads a row (experts_out_sized)".into(), gpu.kernel(&sized, &constants), (cols / rows) as u32));
        // The bits: each gate and up's act on window 0 against the kernel as built's, each down's mix on that act.
        let bind_in = |k: &ComputePipeline, r: &wgpu::Buffer| gpu.bind(k, &[r, &hot, &xin, &act]);
        let bind_out = |k: &ComputePipeline, r: &wgpu::Buffer| gpu.bind(k, &[r, &hot, &act, &mix]);
        let act_of = |c: usize| read_back(&gpu, &[(&ins[c].1, &bind_in(&ins[c].1, &routeds[0]), (ins[c].2, USED as u32, 1))], &act, 12 * ff);
        let mix_of = |c: usize| {
            let _ = act_of(0);
            read_back(&gpu, &[(&outs[c].1, &bind_out(&outs[c].1, &routeds[0]), (outs[c].2, 1, 1))], &mix, cols)
        };
        let (want_act, want_mix) = (act_of(0), mix_of(0));
        let same_in: Vec<bool> = (0..ins.len()).map(|c| act_of(c) == want_act).collect();
        let same_out: Vec<bool> = (0..outs.len()).map(|c| mix_of(c) == want_mix).collect();
        // Each alone, then the pairs in the step's order.
        let b_in: Vec<Vec<wgpu::BindGroup>> = ins.iter().map(|(_, k, _)| routeds.iter().map(|r| bind_in(k, r)).collect()).collect();
        let b_out: Vec<Vec<wgpu::BindGroup>> = outs.iter().map(|(_, k, _)| routeds.iter().map(|r| bind_out(k, r)).collect()).collect();
        let run_in = |c: usize, ws: std::ops::Range<usize>| ws.map(|w| (&ins[c].1, &b_in[c][w], (ins[c].2, USED as u32, 1))).collect::<Vec<_>>();
        let run_out = |c: usize, ws: std::ops::Range<usize>| ws.map(|w| (&outs[c].1, &b_out[c][w], (outs[c].2, 1, 1))).collect::<Vec<_>>();
        let t_in = alternation(&gpu, stamps, rounds, ins.len(), |enc, c| pass(enc, &run_in(c, warm.clone())), |enc, c| pass(enc, &run_in(c, timed_w.clone())));
        let t_out = alternation(&gpu, stamps, rounds, outs.len(), |enc, c| pass(enc, &run_out(c, warm.clone())), |enc, c| pass(enc, &run_out(c, timed_w.clone())));
        let line = |name: &str, all: &[(String, ComputePipeline, u32)], t: &[(f64, f64)], same: &[bool], bytes: usize| {
            let parts: Vec<String> = all.iter().zip(t).zip(same).map(|(((n, _, _), (m, b)), s)| format!("{n} {:.1} {:.1}{}", m * 1e6 / per, b * 1e6 / per, if *s { "" } else { " NOT THE BITS" })).collect();
            println!("  {down:?} down, {name} ({:.1} MB a layer, floor {:.1} us): {}", bytes as f64 * USED as f64 / 1e6, floor(bytes), parts.join("; "));
        };
        line("gate and up", &ins, &t_in, &same_in, in_bytes);
        line("down", &outs, &t_out, &same_out, out_bytes);
        let best = |t: &[(f64, f64)], same: &[bool]| (0..t.len()).filter(|&c| same[c]).min_by(|&a, &b| t[a].0.total_cmp(&t[b].0)).unwrap();
        let (bi, bo) = (best(&t_in, &same_in), best(&t_out, &same_out));
        let pairs = [(0, 0), (bi, bo), (0, bo), (bi, 0), (ins.len() - 1, outs.len() - 1)];
        let both = |c: usize, ws: std::ops::Range<usize>| {
            let (i, o) = pairs[c];
            ws.flat_map(|w| [(&ins[i].1, &b_in[i][w], (ins[i].2, USED as u32, 1)), (&outs[o].1, &b_out[o][w], (outs[o].2, 1, 1))]).collect::<Vec<_>>()
        };
        let t_pair = alternation(&gpu, stamps, rounds, pairs.len(), |enc, c| pass(enc, &both(c, warm.clone())), |enc, c| pass(enc, &both(c, timed_w.clone())));
        let parts: Vec<String> = pairs.iter().zip(&t_pair).map(|(&(i, o), (m, b))| format!("{} and {} {:.1} {:.1}", ins[i].0, outs[o].0, m * 1e6 / per, b * 1e6 / per)).collect();
        println!("  {down:?} down, the layer's 8 picks in the step's order (floor {:.1} us): {}", floor(layout.bytes()), parts.join("; "));
    }
    if !dense {
        return;
    }
    // The dense products of a step, every shape and packing of the file's matrices, each in copies
    // filling 256 MB.
    let mut shapes: Vec<(String, Kq, usize, usize)> = vec![];
    let mut names: Vec<&String> = model.g.tensors.keys().collect();
    names.sort_by_key(|n| (n.split('.').nth(1).and_then(|l| l.parse::<usize>().ok()).unwrap_or(0), n.to_string()));
    for name in names {
        let t = &model.g.tensors[name];
        let Some(kq) = Kq::of(t.typ) else { continue };
        if t.dims.len() != 2 || name.starts_with("token_embd") || name.starts_with("output") {
            continue;
        }
        let (c, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        if !shapes.iter().any(|s| (s.1, s.2, s.3) == (kq, rows, c)) {
            shapes.push((name.clone(), kq, rows, c));
        }
    }
    for (name, kq, rows, c) in shapes {
        let size = kk::vram_bytes(kq, rows, c);
        let stride = size.div_ceil(256) * 256;
        let copies = (256usize << 20).div_ceil(stride);
        let file = model.rows(&name, rows, kq.row_bytes(c));
        let mut packed = vec![0u8; copies * stride];
        kk::pack(kq, &file, &mut packed[..size]);
        drop(file);
        for i in 1..copies {
            packed.copy_within(..size, i * stride);
        }
        let ws = gpu.weights(&packed);
        drop(packed);
        let x = gpu.weights(bytes(&crate::cpu::floats(c, 9)));
        let y = gpu.storage((rows * 4) as u64);
        let p = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&p, 0, &keyhole_engine::qwen4_kernels::pos(0, 1));
        let constants = [("ROWS", rows as f64), ("BLOCKS", (c / 256) as f64)];
        let mut all: Vec<(String, ComputePipeline, (u32, u32, u32))> = vec![("as built".into(), gpu.kernel(&kk::product(kq, 1, 1), &constants), kk::product_groups(rows, 1, 1, 1))];
        for (threads, r) in STEP_SHAPES.iter().copied().filter(|&(t, _)| kk::fits(c / 32, t)) {
            let shape = kk::Shape { threads, rows: r };
            all.push((format!("{threads}x{r}"), gpu.kernel(&kk::step_as(kq, c, shape), &constants), kk::groups_of(rows, 1, kk::rows_a_group(shape))));
        }
        // Each input read once for several rows (kquant_wide.rs), workgroup memory as it was.
        for w in ["32x1", "32x2", "32x4", "32x8", "16x2", "16x4", "8x2", "8x4", "32x4/gather", "8x4/gather"].map(|s| s.parse::<keyhole_engine::kquant_wide::Wide>().expect("a shape")) {
            if kk::fits(c / 32, w.threads) {
                all.push((format!("once {w}"), gpu.kernel_as(&keyhole_engine::kquant_wide::product(kq, c, w), &constants, false), kk::groups_of(rows, 1, w.rows_a_group())));
            }
        }
        let binds: Vec<Vec<wgpu::BindGroup>> = all
            .iter()
            .map(|(_, kernel, _)| {
                (0..copies)
                    .map(|i| {
                        let weights = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ws, offset: (i * stride) as u64, size: std::num::NonZeroU64::new(size as u64) });
                        let entries = [(0, p.as_entire_binding()), (1, weights), (2, x.as_entire_binding()), (3, y.as_entire_binding())].map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
                        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &kernel.get_bind_group_layout(0), entries: &entries })
                    })
                    .collect()
            })
            .collect();
        let want = read_back(&gpu, &[(&all[0].1, &binds[0][0], all[0].2)], &y, rows);
        let same: Vec<bool> = (0..all.len()).map(|i| read_back(&gpu, &[(&all[i].1, &binds[i][0], all[i].2)], &y, rows) == want).collect();
        let run = |i: usize| binds[i].iter().map(|b| (&all[i].1, b, all[i].2)).collect::<Vec<_>>();
        let t = alternation(&gpu, stamps, rounds, all.len(), |enc, i| pass(enc, &run(i)), |enc, i| pass(enc, &run(i)));
        let parts: Vec<String> = all.iter().zip(&t).zip(&same).map(|(((n, _, _), (m, b)), s)| format!("{n} {:.1} {:.1}{}", m * 1e6 / copies as f64, b * 1e6 / copies as f64, if *s { "" } else { " NOT THE BITS" })).collect();
        println!("  {name} {kq:?} {rows} x {c}, {:.2} MB, floor {:.1} us: {}", size as f64 / 1e6, size as f64 / 540e3, parts.join("; "));
    }
}

/// The dense products of every shape and packing of the file's matrices (the embedding's rows
/// are read one at a time, not multiplied) for a step and for a batch of 64 positions, each
/// against its floor at 540 GB/s; a matrix smaller than 256 MB has copies enough to fill 256 MB,
/// four times the card's cache, and a run is the product over every copy in one pass, as a
/// token's products run one after another. A batch reads the matrix once for every TB positions.
/// Then the batch's kernel in other shapes on two of the matrices, each against the step's bits.
fn dense(gpu: &Gpu, stamps: ash::vk::QueryPool, model: &mut Model) {
    println!("dense products, us on the GPU's clock for one matrix (best, median of 20 runs over its copies); floor: its bytes at 540 GB/s");
    let mut shapes: Vec<(String, Kq, usize, usize)> = vec![];
    let mut names: Vec<&String> = model.g.tensors.keys().collect();
    names.sort_by_key(|n| (n.split('.').nth(1).and_then(|l| l.parse::<usize>().ok()).unwrap_or(0), n.to_string()));
    for name in names {
        let t = &model.g.tensors[name];
        let Some(kq) = Kq::of(t.typ) else { continue };
        if t.dims.len() != 2 || name.starts_with("token_embd") {
            continue;
        }
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        if !shapes.iter().any(|s| (s.1, s.2, s.3) == (kq, rows, cols)) {
            shapes.push((name.clone(), kq, rows, cols));
        }
    }
    let sweep = [shapes.iter().position(|s| s.1 == Kq::Q4k && s.2 >= 8192), shapes.iter().position(|s| s.1 == Kq::Q6k && s.2 >= 8192 && s.2 < 100_000)];
    for (i, (name, kq, rows, cols)) in shapes.iter().enumerate() {
        let (kq, rows, cols) = (*kq, *rows, *cols);
        let size = kk::vram_bytes(kq, rows, cols);
        let stride = size.div_ceil(256) * 256; // copies one after another, each where a binding may start
        let copies = (256usize << 20).div_ceil(stride);
        let file = model.rows(name, rows, kq.row_bytes(cols));
        let mut packed = vec![0u8; copies * stride];
        kk::pack(kq, &file, &mut packed[..size]);
        drop(file);
        for c in 1..copies {
            packed.copy_within(..size, c * stride);
        }
        let ws = gpu.weights(&packed);
        drop(packed);
        let count = 64;
        let x = gpu.weights(bytes(&crate::cpu::floats(count * cols, 9)));
        let y = gpu.storage((count * rows * 4) as u64);
        let pos = |count: usize| {
            let p = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&p, 0, &keyhole_engine::qwen4_kernels::pos(0, count));
            p
        };
        // One product of the matrix: the mean over its copies, best and median of 20 runs.
        let time = |r: usize, t: usize, count: usize| -> (f64, f64) {
            let kernel = gpu.kernel(&kk::product(kq, r, t), &[("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)]);
            let p = pos(count);
            let binds: Vec<wgpu::BindGroup> = (0..copies)
                .map(|c| {
                    let weights = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ws, offset: (c * stride) as u64, size: std::num::NonZeroU64::new(size as u64) });
                    let entries = [(0, p.as_entire_binding()), (1, weights), (2, x.as_entire_binding()), (3, y.as_entire_binding())].map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
                    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &kernel.get_bind_group_layout(0), entries: &entries })
                })
                .collect();
            let steps: Vec<(&ComputePipeline, &wgpu::BindGroup, (u32, u32, u32))> = binds.iter().map(|b| (&kernel, b, kk::product_groups(rows, count, r, t))).collect();
            let (best, mid) = timed(gpu, stamps, 20, |enc| pass(enc, &steps));
            (best / copies as f64, mid / copies as f64)
        };
        let (s, sm) = time(1, 1, 1);
        let (b, bm) = time(kk::RB, kk::TB, count);
        let reads = count.div_ceil(kk::TB) as f64 * size as f64;
        println!(
            "  {name} {kq:?} {rows} x {cols}, {:.1} MB, floor {:.1} us: a step {:.1} {:.1} us ({:.0} GB/s); {count} positions {:.0} {:.0} us ({:.0} GB/s of its {} reads, {:.2} us a position)",
            size as f64 / 1e6,
            size as f64 / 540e3,
            s * 1e6,
            sm * 1e6,
            size as f64 / s / 1e9,
            b * 1e6,
            bm * 1e6,
            reads / b / 1e9,
            count.div_ceil(kk::TB),
            b * 1e6 / count as f64
        );
        if sweep.contains(&Some(i)) {
            // The batch's kernel in other shapes, R rows a half-workgroup and T positions: the same bits as the step's for every row and position.
            let read_y = |kernel: &ComputePipeline, r: usize, t: usize| -> Vec<u32> {
                let (p, w0) = (pos(count), wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ws, offset: 0, size: std::num::NonZeroU64::new(size as u64) }));
                let entries = [(0, p.as_entire_binding()), (1, w0), (2, x.as_entire_binding()), (3, y.as_entire_binding())].map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
                let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &kernel.get_bind_group_layout(0), entries: &entries });
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                pass(&mut enc, &[(kernel, &bind, kk::product_groups(rows, count, r, t))]);
                let mut out = vec![0f32; count * rows];
                gpu.finish(enc, &y, &gpu.staging((count * rows * 4) as u64), &mut out);
                out.iter().map(|v| v.to_bits()).collect()
            };
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
            let want = read_y(&gpu.kernel(&kk::product(kq, 1, 1), &constants), 1, 1);
            let mut line = format!("    the batch's kernel in other shapes, {count} positions, us (best, median):");
            for (r, t) in [(1usize, 8usize), (2, 8), (4, 8), (8, 4), (2, 16), (1, 32), (4, 4)] {
                let same = read_y(&gpu.kernel(&kk::product(kq, r, t), &constants), r, t) == want;
                let (b, bm) = time(r, t, count);
                line += &format!(" {r}x{t} {:.0} {:.0}{};", b * 1e6, bm * 1e6, if same { "" } else { " NOT THE STEP'S BITS" });
            }
            println!("{line}");
        }
    }
}
