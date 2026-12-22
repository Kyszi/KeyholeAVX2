//! The matrix units' long products against the CPU and against the kernels a read takes without them, on any card
//! whose units the engine takes (keyhole_engine::mma: AMD's of 16 x 16 x 16, NVIDIA's of 16 x 16 x 32):
//!
//!   kbench mma exact [COUNT]           every kind of the units' kernel, each packing, a run's positions and the
//!                                      experts by expert, in several shapes, held against the CPU's arithmetic
//!                                      (keyhole_engine::mma::check) at every output, bit for bit; on AMD's units also the
//!                                      arrangement NVIDIA's take (mma::WIDE_ON_AMD)
//!   kbench mma read MODEL [ROUNDS]     the model's own long products, a layer's fixed products and its experts by
//!                                      expert, in pieces of 150, 512, 1,024 and 2,048 positions: the kernels a read
//!                                      takes on this card (KEYHOLE_READ_SHAPES' shapes, or the card's own) against
//!                                      the units' in this process's shapes (KEYHOLE_MMA_SHAPE, KEYHOLE_MMA_MANY), the
//!                                      units' outputs held against the CPU's at some positions
//!   kbench mma shapes MODEL [ROUNDS]   the units' kernels of the same products in every shape tried for these units,
//!                                      pieces of 1,024 and 2,048: the fastest for a layer's fixed products and for
//!                                      its experts, as the variables that give them
//!   kbench mma forms MODEL [ROUNDS] [SHAPE ...]   the model's fixed products on the units as the engine takes them
//!                                      against the experts' form in f32, a thread a row (kquant_many::dense and
//!                                      dense_q8), in each SHAPE ("16x1x512/w8"; with :y behind it a column's tiles of rows
//!                                      one after another, else a tile's columns; with :b an address of its own for each
//!                                      position), pieces of 512, 1,024 and 2,048; and how
//!                                      far each one's outputs are from f64's sums, over Σ|w x|, at some rows and positions

use keyhole_engine::mma::check as emulate;
use crate::kq::{read_back, Model, USED};
use keyhole_engine::mma::check::Rng;
use crate::reads::{fixed, Fixed};
use keyhole_engine::gpu::Gpu;
use keyhole_engine::kquant_kernels as kk;
use keyhole_engine::kquant_many as km;
use keyhole_engine::kquant_reads as kr;
use keyhole_engine::kquant_rows as rows_;
use keyhole_engine::kquants::Kq;
use keyhole_engine::mma::{self, Codes, Rows, Shape, Units};
use keyhole_engine::qwen4_kernels as k;
use std::path::Path;
use std::time::Instant;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

const CODES: [Codes; 6] = [Codes::Q8, Codes::Iq4, Codes::Iq4xs, Codes::Q4k, Codes::Q5k, Codes::Q6k];

/// The shapes tried for a run's products and for the experts by expert, by the units' subgroups: 64 threads (AMD's) or 32.
fn tried(units: Units) -> (Vec<Shape>, Vec<Shape>) {
    let s = |v: &str| v.parse::<Shape>().expect("a shape");
    let (dense, many): (&[&str], &[&str]) = match units.wave {
        64 => (&["64,64,2,2", "128,64,4,2", "128,64,2,2", "64,64,2,4", "64,128,2,4", "64,64,2,1", "128,128,4,4"], &["128,32,2,2", "64,32,2,2", "64,32,2,1", "256,32,4,2", "128,64,4,2"]),
        _ => (
            &["128,64,2,2", "64,64,2,2", "64,128,2,2", "128,128,2,2", "128,128,4,2", "128,64,4,2", "256,64,4,2", "128,64,4,1", "64,64,2,1", "256,64,2,2"],
            &["128,32,2,1", "128,32,2,2", "64,32,2,1", "128,16,2,1", "256,32,4,1", "128,64,2,2"],
        ),
    };
    let keep = |list: &[&str]| -> Vec<Shape> { list.iter().map(|v| s(v)).filter(|sh| sh.fits(units).is_ok()).collect() };
    (keep(dense), keep(many))
}

/// The units' kernels of `words`, compiled several at a time, each on `uniform`'s bindings.
fn compiled(gpu: &Gpu, words: &[Vec<u32>], uniform: &[bool]) -> Vec<ComputePipeline> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let made: Vec<std::sync::OnceLock<ComputePipeline>> = words.iter().map(|_| Default::default()).collect();
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get().min(16));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(w) = words.get(i) else { break };
                let _ = made[i].set(gpu.spirv_kernel(w, uniform));
            });
        }
    });
    made.into_iter().map(|kernel| kernel.into_inner().expect("compiled")).collect()
}

fn buffer(gpu: &Gpu, words: &[u32]) -> Buffer {
    gpu.weights(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())
}

fn floats(gpu: &Gpu, v: &[f32]) -> Buffer {
    gpu.weights(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
}

fn uniform(gpu: &Gpu, count: usize) -> Buffer {
    let b = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&b, 0, &k::pos(0, count));
    b
}

/// How many of `got` (bits of f32) are `want`'s, how many are NaN, and the first that is not, as a line's end.
fn against(got: &[u32], want: &[f32], rows: usize) -> (usize, String) {
    let same = got.iter().zip(want).filter(|(g, w)| **g == w.to_bits()).count();
    let nan = got.iter().filter(|g| f32::from_bits(**g).is_nan()).count();
    let first = got.iter().zip(want).position(|(g, w)| *g != w.to_bits());
    let tail = match first {
        None => String::new(),
        Some(i) => format!("; the first other: position {} row {}, {:e} for {:e}{}", i / rows, i % rows, f32::from_bits(got[i]), want[i], if nan > 0 { format!("; {nan} NaN") } else { String::new() }),
    };
    (same, tail)
}

/// kbench mma exact [COUNT]: see the module's head. COUNT positions in a run (150: tiles that the run's end cuts).
pub fn exact(count: usize) {
    let began = Instant::now();
    let gpu = Gpu::new().expect("a GPU");
    if !gpu.mma {
        println!("{}: the matrix units are not on: nothing to check", gpu.name);
        return;
    }
    let way = mma::way();
    let all: Vec<Units> = if way.units == mma::AMD { vec![mma::AMD, mma::WIDE_ON_AMD] } else { vec![way.units] };
    println!("{}: units {:?}, this process's shapes {} (a run's) and {} (the experts'); {count} positions a run", gpu.name, way.units, way.dense, way.many);
    let (mut checked, mut right) = (0usize, 0usize);
    for units in all {
        let (mut dense, mut many) = tried(units);
        // This process's own shapes first, where they are these units'.
        if units == way.units {
            dense.retain(|s| *s != way.dense);
            dense.insert(0, way.dense);
            many.retain(|s| *s != way.many);
            many.insert(0, way.many);
        }
        let dense = &dense[..dense.len().min(5)];
        let many = &many[..many.len().min(3)];
        println!("units {units:?}: a run's products in {}; the experts' in {}", dense.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(" and "), many.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(" and "));
        for (seed, codes) in CODES.into_iter().enumerate() {
            // A run's product: rows that the last tile of rows cuts, the run's end cutting its last tile of positions.
            let (rows, cols) = (1040usize, 2048usize);
            let blocks = cols / 32;
            let w = emulate::random(codes, rows, cols, 11 + seed as u64, false);
            let x = emulate::inputs(count, cols, 23 + seed as u64);
            let want = emulate::product(codes, &w, rows, blocks, 0, &x, &(0..count).collect::<Vec<_>>());
            let (wb, xb) = (buffer(&gpu, &w), floats(&gpu, &x));
            let params = uniform(&gpu, count);
            // Its outputs placed into a wider row (`Rows::Run`'s `row` and `at`), as attn_qkv_gate's are.
            let (wide_row, at) = (rows + 96, 40usize);
            let y = gpu.storage((count * wide_row * 4) as u64);
            for (n, &sh) in dense.iter().enumerate() {
                let by = |placed: bool| if placed { Rows::Run { row: wide_row as u32, at: at as u32 } } else { Rows::Run { row: rows as u32, at: 0 } };
                for placed in [false, true].into_iter().take(if n == 0 { 2 } else { 1 }) {
                    let kernel = gpu.spirv_kernel(&mma::product_on(units, rows as u32, blocks as u32, sh, codes, by(placed), false), &[true, false, false, false]);
                    let bind = gpu.bind(&kernel, &[&params, &wb, &xb, &y]);
                    let g = sh.grid(rows, count);
                    let got = read_back(&gpu, &[(&kernel, &bind, (g[0], g[1], g[2]))], &y, count * if placed { wide_row } else { rows });
                    let got: Vec<u32> = if placed { (0..count).flat_map(|p| got[p * wide_row + at..][..rows].to_vec()).collect() } else { got };
                    let (same, tail) = against(&got, &want, rows);
                    (checked, right) = (checked + 1, right + (same == want.len()) as usize);
                    println!("  {codes:?}, a run of {count} over {rows} x {cols}{}, {sh}: {same} of {} outputs the CPU's{tail}", if placed { ", into a wider row" } else { "" }, want.len());
                }
            }
            // The limbs made ahead, then the product that copies them in, in each shape that allows it.
            for &sh in dense.iter().filter(|sh| (sh.pt * 8).is_multiple_of(sh.threads(units)) && sh.pt <= sh.threads(units) && (sh.threads(units) / units.wave).is_multiple_of(4)) {
                let mins = matches!(codes, Codes::Q4k | Codes::Q5k);
                let made = gpu.storage((count * blocks * mma::RECORD as usize * 16) as u64);
                let limbs = gpu.spirv_kernel(&mma::limbs(blocks as u32, mins), &[true, false, false]);
                let limbs_bind = gpu.bind(&limbs, &[&params, &xb, &made]);
                let (rows_a_group, groups_y) = mma::limbs_grid(blocks);
                let kernel = gpu.spirv_kernel(&mma::product_on(units, rows as u32, blocks as u32, sh, codes, Rows::Run { row: rows as u32, at: 0 }, true), &[true, false, false, false]);
                let bind = gpu.bind(&kernel, &[&params, &wb, &made, &y]);
                let g = sh.grid(rows, count);
                let got = read_back(&gpu, &[(&limbs, &limbs_bind, (count.div_ceil(rows_a_group) as u32, groups_y, 1)), (&kernel, &bind, (g[0], g[1], g[2]))], &y, count * rows);
                let (same, tail) = against(&got, &want, rows);
                (checked, right) = (checked + 1, right + (same == want.len()) as usize);
                println!("  {codes:?}, the limbs made ahead, {sh}: {same} of {} outputs the CPU's{tail}", want.len());
            }
            // The experts by expert: a gate's rows of 2,048 inputs, a down's of 512; three experts of 37, 70 and 5 pairs.
            let vec4 = !matches!(codes, Codes::Q8 | Codes::Iq4);
            for (rows, cols) in [(512usize, 2048usize), (2048, 512)] {
                let blocks = cols / 32;
                let matrix = emulate::random(codes, rows, cols, 101 + seed as u64, false);
                let unit = if vec4 { 4 } else { 1 }; // words a step of `columns`' first word and of `at`
                let (stride, at) = (matrix.len().div_ceil(unit) + 24, 8usize); // in those steps
                let mut w = vec![0u32; (3 * stride + at) * unit + matrix.len()];
                let pairs = [37usize, 70, 5];
                let mut r = Rng::new(7 + seed as u64);
                let positions = 64;
                let x = emulate::inputs(positions, cols, 31 + seed as u64);
                let mut xrow = vec![];
                let mut want = vec![];
                for (e, &n) in pairs.iter().enumerate() {
                    let base = (e * stride + at) * unit;
                    // Each expert's own weights.
                    let own = emulate::random(codes, rows, cols, 201 + 3 * seed as u64 + e as u64, false);
                    w[base..base + own.len()].copy_from_slice(&own);
                    let mine: Vec<usize> = (0..n).map(|_| (r.next() % positions as u64) as usize).collect();
                    want.extend(emulate::product(codes, &w, rows, blocks, base, &x, &mine));
                    xrow.extend(mine.iter().map(|&p| p as u32));
                }
                let total: usize = pairs.iter().sum();
                let (wb, xb, xr) = (buffer(&gpu, &w), floats(&gpu, &x), buffer(&gpu, &xrow));
                let y = gpu.storage((total * rows * 4) as u64);
                for &sh in many {
                    let mut columns = vec![];
                    let mut first = 0;
                    for (e, &n) in pairs.iter().enumerate() {
                        for from in (0..n).step_by(sh.pt as usize) {
                            columns.extend([(e * stride) as u32, (first + from) as u32, (n - from).min(sh.pt as usize) as u32, 0]);
                        }
                        first += n;
                    }
                    let cb = buffer(&gpu, &columns);
                    let kernel = gpu.spirv_kernel(&mma::product_on(units, rows as u32, blocks as u32, sh, codes, Rows::Expert { at: at as u32, vec4 }, false), &[false; 5]);
                    let bind = gpu.bind(&kernel, &[&cb, &wb, &xb, &y, &xr]);
                    let got = read_back(&gpu, &[(&kernel, &bind, ((columns.len() / 4) as u32, rows.div_ceil(sh.rt as usize) as u32, 1))], &y, total * rows);
                    let (same, tail) = against(&got, &want, rows);
                    (checked, right) = (checked + 1, right + (same == want.len()) as usize);
                    println!("  {codes:?}, the experts by expert, {rows} x {cols}, {total} pairs, {sh}: {same} of {} outputs the CPU's{tail}", want.len());
                }
            }
        }
    }
    // AMD's placed kernels (mma::placed), in the shapes KBENCH_PLACED gives (`placed`'s), each packing, a run of `count`
    // over 1,040 rows of 2,048 and the same into a wider row; and the 260 rows of 8,192 and 8,192 of 256 of the mixers.
    if way.units == mma::AMD {
        let asked = std::env::var("KBENCH_PLACED").unwrap_or_else(|_| "64,32,2,2/1;128,32,2,2/1;64,16,2,1/1;64,64,2,2/1;64,32,2,2".into());
        let kinds: Vec<(Shape, bool)> = asked.split(';').map(|v| match v.split_once('/') { Some((sh, "1")) => (sh.parse::<Shape>().expect("a shape"), false), _ => (v.parse::<Shape>().expect("a shape"), true) }).collect();
        println!("the placed kernels on AMD's units: {asked}");
        for (seed, codes) in CODES.into_iter().enumerate() {
            for (rows, cols) in [(1040usize, 2048usize), (260, 8192), (8192, 256)] {
                let blocks = cols / 32;
                let w = emulate::random(codes, rows, cols, 11 + seed as u64, false);
                let x = emulate::inputs(count, cols, 23 + seed as u64);
                let want = emulate::product(codes, &w, rows, blocks, 0, &x, &(0..count).collect::<Vec<_>>());
                let (wb, xb) = (buffer(&gpu, &w), floats(&gpu, &x));
                let params = uniform(&gpu, count);
                let (wide_row, at) = (rows + 96, 40usize);
                let y = gpu.storage((count * wide_row * 4) as u64);
                for &(sh, two) in &kinds {
                    if let Err(why) = mma::placed::fits(sh, blocks as u32, codes, two) {
                        println!("  {codes:?}, {rows} x {cols}, placed {sh}{}: {why}", if two { "" } else { "/1" });
                        continue;
                    }
                    for placed in [false, true].into_iter().take(if rows == 1040 { 2 } else { 1 }) {
                        let (row, at) = if placed { (wide_row, at) } else { (rows, 0) };
                        let kernel = gpu.spirv_kernel(&mma::placed::product(rows as u32, blocks as u32, sh, codes, row as u32, at as u32, two), &[true, false, false, false]);
                        let bind = gpu.bind(&kernel, &[&params, &wb, &xb, &y]);
                        let g = sh.grid(rows, count);
                        let got = read_back(&gpu, &[(&kernel, &bind, (g[0], g[1], g[2]))], &y, count * row);
                        let got: Vec<u32> = if placed { (0..count).flat_map(|p| got[p * wide_row + at..][..rows].to_vec()).collect() } else { got };
                        let (same, tail) = against(&got, &want, rows);
                        (checked, right) = (checked + 1, right + (same == want.len()) as usize);
                        println!("  {codes:?}, a run of {count} over {rows} x {cols}{}, placed {sh}{}: {same} of {} outputs the CPU's{tail}", if placed { ", into a wider row" } else { "" }, if two { "" } else { "/1" }, want.len());
                    }
                }
            }
        }
    }
    println!("{right} of {checked} kernels gave every output the CPU's ({:.0} s)", began.elapsed().as_secs_f64());
}

/// A piece's lengths `read` and `shapes` time.
const COUNTS: [usize; 4] = [150, 512, 1024, 2048];

/// A kernel to time: its name, the kernel, and by piece its bindings and workgroups.
struct Timed {
    name: String,
    kernel: ComputePipeline,
    runs: Vec<(BindGroup, (u32, u32, u32))>,
    /// A kernel run before it in the same pass, by piece: the limbs made ahead (`mma::limbs`).
    pre: Option<(ComputePipeline, Vec<(BindGroup, (u32, u32, u32))>)>,
}

/// Each of `all` timed in turn, `rounds` rounds of a run of each piece after one untimed: by kernel and piece, the median in s.
fn times(gpu: &Gpu, all: &[Timed], rounds: usize) -> Vec<Vec<f64>> {
    let stamps = gpu.stamps(8);
    let pieces = all[0].runs.len();
    let mut seen = vec![vec![vec![]; pieces]; all.len()];
    for _ in 0..rounds {
        for (c, t) in all.iter().enumerate() {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let steps = |n: usize| -> Vec<(&ComputePipeline, &BindGroup, (u32, u32, u32))> {
                let main = (&t.kernel, &t.runs[n].0, t.runs[n].1);
                match &t.pre {
                    Some((kernel, runs)) => vec![(kernel, &runs[n].0, runs[n].1), main],
                    None => vec![main],
                }
            };
            crate::kq::pass(&mut enc, &steps(0));
            gpu.stamp(&mut enc, stamps, 0, Some(pieces as u32 + 1));
            for n in 0..t.runs.len() {
                crate::kq::pass(&mut enc, &steps(n));
                gpu.stamp(&mut enc, stamps, n as u32 + 1, None);
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(stamps, pieces as u32 + 1);
            (0..pieces).for_each(|n| seen[c][n].push((at[n + 1] - at[n]) as f64 / 1e9));
        }
    }
    seen.into_iter()
        .map(|t| {
            t.into_iter()
                .map(|mut v| {
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                })
                .collect()
        })
        .collect()
}

/// The packing's codes and its name in KEYHOLE_READ_SHAPES.
fn codes_of(p: &Fixed) -> (Codes, &'static str) {
    match p.kind {
        Some(kq) => (Codes::of(kq), kr::name_of(kq)),
        None => (Codes::Q8, "q8"),
    }
}

/// The kernel a read takes on this card for runs past the units' reach: KEYHOLE_READ_SHAPES' shape (or the card's own)
/// for this packing and length of row, else as built; its name, source, constants, and workgroups for `count` positions.
#[allow(clippy::type_complexity)]
fn read_kernel(p: &Fixed) -> (String, String, Vec<(&'static str, f64)>, Box<dyn Fn(usize) -> (u32, u32, u32)>) {
    let (rows, cols, period) = (p.rows, p.cols, k::period(p.cols / 4));
    let (_, kind) = codes_of(p);
    match (p.kind, kr::product_shape(READS.get().and_then(|r| r.as_ref()), kind, cols)) {
        (Some(kq), Some(s)) => (s.to_string(), kr::product(kq, cols, s, rows, 0), vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)], Box::new(move |n| kr::grid(s, rows, n))),
        (None, Some(s)) => (s.to_string(), kr::product_q8(cols, s), vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)], Box::new(move |n| kr::grid_q8(s, rows, period, n))),
        (Some(kq), None) => {
            let (r, t, br, bp) = kk::batch_shape(cols);
            (format!("as built, {r}x{t}"), kk::product_blocked(kq, r, t, br, bp), vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)], Box::new(move |n| kk::product_groups(rows, n, r, t)))
        }
        (None, None) => (format!("as built, {}x{}", k::RB, k::TB), k::batch(k::q8(k::RB, k::TB), rows, cols), vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)], Box::new(move |n| (n.div_ceil(k::TB) as u32, 256, k::tiles(rows, period).div_ceil(256) as u32))),
    }
}

/// The read's shapes this card takes, as a load takes them without a tune (crate::tune): KEYHOLE_READ_SHAPES', else the
/// card's own.
static READS: std::sync::OnceLock<Option<kr::Asked>> = std::sync::OnceLock::new();

/// The files' fixed products and a layer's experts, what `read` and `shapes` time.
struct Setup {
    gpu: Gpu,
    model: Model,
    products: Vec<Fixed>,
    layers: f64,
}

fn setup(path: &Path) -> Option<Setup> {
    let gpu = Gpu::new().expect("a GPU");
    if !gpu.mma {
        println!("{}: the matrix units are not on: nothing to time", gpu.name);
        return None;
    }
    let model = Model::open(path);
    let kinds: Vec<[Kq; 3]> = model.groups.iter().flat_map(|(kinds, layers)| layers.iter().map(move |_| *kinds)).collect();
    let asked = match std::env::var("KEYHOLE_READ_SHAPES") {
        Ok(v) if v.is_empty() || v == "0" => None,
        Ok(v) => Some(v.parse::<kr::Asked>().unwrap_or_else(|e| panic!("KEYHOLE_READ_SHAPES: {e}"))),
        Err(_) => kr::of_card(gpu.vendor, &kinds).map(|v| v.parse::<kr::Asked>().expect("a card's own shapes")).filter(|a| a.too_large(&gpu.device.limits()).is_none()),
    };
    if let Some(asked) = &asked {
        println!("the read's kernels in this card's shapes (KEYHOLE_READ_SHAPES=0: as built): {asked}");
    }
    let _ = READS.set(asked);
    let products = fixed(&model);
    let layers = model.groups.iter().map(|g| g.1.len()).sum::<usize>() as f64;
    Some(Setup { gpu, model, products, layers })
}

/// kbench mma read MODEL [ROUNDS]: see the module's head.
pub fn read(path: &Path, rounds: usize) {
    let began = Instant::now();
    let Some(mut st) = setup(path) else { return };
    let gpu = &st.gpu;
    let way = mma::way();
    println!("{}: units {:?}; a run's products in {}, the experts' in {}; {rounds} rounds, the median; pieces of {COUNTS:?}", gpu.name, way.units, way.dense, way.many);
    let most = COUNTS[3];
    let share_all: f64 = st.products.iter().map(|p| p.share).sum();
    let mut layer = [[0f64; 4]; 2]; // us a position and layer by piece: the read's kernels, the units
    for (seed, p) in st.products.iter().enumerate() {
        let (codes, kind) = codes_of(p);
        let (rows, cols, blocks) = (p.rows, p.cols, p.cols / 32);
        let packed = st.model.packed(&p.tensor);
        let w = emulate::words(&packed);
        let x = emulate::inputs(most, cols, 300 + seed as u64);
        let (wb, xb) = (buffer(gpu, &w), floats(gpu, &x));
        let y = gpu.storage((most * rows * 4) as u64);
        let params: Vec<Buffer> = COUNTS.iter().map(|&n| uniform(gpu, n)).collect();
        let (name, source, constants, groups) = read_kernel(p);
        let read = gpu.kernel_as(&source, &constants, !kr::uncleared(&source));
        // The units' kernel the engine takes for this product (its marker's), in its shape.
        let (words, _) = mma::from_marker(&mma::marker(codes, rows, cols, rows, 0)).expect("a marker");
        let shape = mma::run_shape(codes, rows, cols);
        let units = gpu.spirv_kernel(&words, &[true, false, false, false]);
        // The units' outputs against the CPU's at some positions of a piece of 150.
        let got = read_back(gpu, &[(&units, &gpu.bind(&units, &[&params[0], &wb, &xb, &y]), { let g = shape.grid(rows, COUNTS[0]); (g[0], g[1], g[2]) })], &y, COUNTS[0] * rows);
        let check = [0usize, 1, 17, 63, 64, 149];
        let want = emulate::product(codes, &w, rows, blocks, 0, &x, &check);
        let got: Vec<u32> = check.iter().flat_map(|&q| got[q * rows..][..rows].to_vec()).collect();
        let (same, tail) = against(&got, &want, rows);
        let all = [
            Timed { name: format!("the read's kernel, {name}"), runs: (0..4).map(|n| (gpu.bind(&read, &[&params[n], &wb, &xb, &y]), groups(COUNTS[n]))).collect(), kernel: read, pre: None },
            Timed { name: format!("the units, {}{shape}", if way.placed { "placed " } else { "" }), runs: (0..4).map(|n| (gpu.bind(&units, &[&params[n], &wb, &xb, &y]), { let g = shape.grid(rows, COUNTS[n]); (g[0], g[1], g[2]) })).collect(), kernel: units, pre: None },
        ];
        let t = times(gpu, &all, rounds);
        println!("{kind}@{cols}: {} ({rows} x {cols}); {:.1}% of the fixed products; the units' outputs the CPU's at {same} of {} (positions {check:?}){tail}", p.tensor, 100.0 * p.share / share_all, want.len());
        for (c, timed) in all.iter().enumerate() {
            let line: Vec<String> = (0..4).map(|n| format!("{:>8.3} ms {:>5.2} T", t[c][n] * 1e3, (rows * cols * COUNTS[n]) as f64 / t[c][n] / 1e12)).collect();
            println!("    {:<36}{}", timed.name, line.join(" "));
            for n in 0..4 {
                layer[c][n] += t[c][n] * p.share / (rows * cols) as f64 / st.layers / COUNTS[n] as f64 * 1e6;
            }
        }
    }
    let pair = experts(&mut st, rounds, &[way.many]);
    let line = |v: &[f64]| v.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" ");
    println!("by length of piece, {COUNTS:?}: the fixed products of a layer, us a position: the read's kernels {}, the units {}", line(&layer[0]), line(&layer[1]));
    if let Some(pair) = pair {
        println!("the experts by expert, gate, up and down, us a pair: the read's kernels {}, the units {}", line(&pair[0]), line(&pair[1]));
    }
    println!("({:.0} s)", began.elapsed().as_secs_f64());
}

/// A layer's experts by expert (its first group's packings), pieces of COUNTS positions of 8 picks each at random: the
/// read's kernels (KEYHOLE_READ_SHAPES' gate and down, or as built) and the units' in each of `shapes` (the first held
/// against the CPU at some pairs); us a pair for gate, up and down by piece, the read's then each shape's. None where the
/// experts are not those of a file of K-quants or IQ4_XS.
fn experts(st: &mut Setup, rounds: usize, shapes: &[Shape]) -> Option<Vec<Vec<f64>>> {
    let gpu = &st.gpu;
    let way = mma::way();
    let model = &mut st.model;
    let (cols, ff, count_of) = (model.cols, model.ff, model.experts);
    let (kinds, layers) = model.groups[0].clone();
    let layout = kk::Layout::new(cols, ff, kinds);
    let mut layer = vec![0u8; count_of * layout.bytes()];
    let mut file: Vec<Vec<u8>> = (0..3).map(|p| vec![0u8; model.matrix_bytes(kinds, p)]).collect();
    for e in 0..count_of {
        (0..3).for_each(|p| model.read(layers[0], e, p, &mut file[p]));
        kk::pack_expert([(&file[0], kinds[0]), (&file[1], kinds[1]), (&file[2], kinds[2])], cols, ff, &mut layer[e * layout.bytes()..][..layout.bytes()]);
    }
    let hot_words = emulate::words(&layer);
    let hot = buffer(gpu, &hot_words);
    drop(layer);
    let mut r = Rng::new(17);
    let picks: Vec<Vec<usize>> = (0..COUNTS[3])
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
    let columns = |n: usize, most: usize| -> Vec<u32> {
        let starts = &pieces[n].0;
        (0..count_of).flat_map(|e| (starts[e]..starts[e + 1]).step_by(most).flat_map(move |at| [(e * layout.expert) as u32, at as u32, (starts[e + 1] - at).min(most) as u32, 0])).collect()
    };
    let xrows: Vec<Buffer> = pieces.iter().map(|p| buffer(gpu, &p.1)).collect();
    let pairs: Vec<usize> = pieces.iter().map(|p| p.1.len()).collect();
    let own = buffer(gpu, &(0..pairs[3] as u32).collect::<Vec<u32>>());
    let x = emulate::inputs(COUNTS[3], cols, 5);
    let xb = floats(gpu, &x);
    let act = emulate::inputs(pairs[3], ff, 6);
    let ab = floats(gpu, &act);
    let out = gpu.storage((pairs[3] * cols.max(ff) * 4) as u64);
    let by_rows = kinds[0] == Kq::Iq4xs; // as qwen4/quants.rs `by_rows` has it
    let [gate_shape, down_shape] = kr::expert_shapes(READS.get().and_then(|r| r.as_ref()), cols, ff);
    let mut each = vec![vec![0f64; 4]; 1 + shapes.len()];
    for (part, kq, rows, inputs, at, asked) in [("up, which gate is like,", kinds[1], ff, cols, layout.gate, gate_shape), ("down", kinds[2], cols, ff, 2 * layout.gate, down_shape)] {
        let down = part == "down";
        let (xin, xin_words) = if down { (&ab, &act) } else { (&xb, &x) };
        let codes = Codes::of(kq);
        let constants = vec![("ROWS", rows as f64), ("BLOCKS", (inputs / 256) as f64), ("AT", at as f64)];
        let col_buffers = |most: usize| -> Vec<(Buffer, u32)> { (0..4).map(|n| columns(n, most)).map(|c| (buffer(gpu, &c), (c.len() / 4) as u32)).collect() };
        let xr = |n: usize| if down { &own } else { &xrows[n] };
        // The read's kernel.
        let (name, source, most, grid): (String, String, usize, Box<dyn Fn(u32) -> (u32, u32, u32)>) = match (asked, by_rows && !down) {
            (Some(s), _) => {
                let [y, z] = kr::tiles(s, rows);
                (s.to_string(), kr::by_expert(kq, inputs, s), s.positions, Box::new(move |c| (c, y, z)))
            }
            (None, true) => {
                let [y, z] = rows_::rows_tiles(rows);
                (format!("as built, {} pairs a column", rows_::ROW_PAIRS), rows_::experts_rows_for(kq, inputs, rows_::ROW_PAIRS), rows_::ROW_PAIRS, Box::new(move |c| (c, y, z)))
            }
            (None, false) => (format!("as built, {} pairs a column", kk::te()), kk::experts_many(kq), kk::te(), Box::new(move |c| kk::product_groups(rows, c as usize, kk::RE, 1))),
        };
        let read = gpu.kernel_as(&source, &constants, !kr::uncleared(&source));
        let cols_read = col_buffers(most);
        let mut all = vec![Timed { name: format!("the read's kernel, {name}"), runs: (0..4).map(|n| (gpu.bind(&read, &[&cols_read[n].0, &hot, xin, &out, xr(n)]), grid(cols_read[n].1))).collect(), kernel: read, pre: None }];
        let words: Vec<Vec<u32>> = shapes.iter().map(|&sh| mma::product_on(way.units, rows as u32, (inputs / 32) as u32, sh, codes, Rows::Expert { at: at as u32, vec4: true }, false)).collect();
        for ((s_at, &sh), units) in shapes.iter().enumerate().zip(compiled(gpu, &words, &[false; 5])) {
            let cols_units = col_buffers(sh.pt as usize);
            let tiles = rows.div_ceil(sh.rt as usize) as u32;
            if s_at == 0 {
                // Its outputs against the CPU's at the piece of 150's first 24 pairs.
                let got = read_back(gpu, &[(&units, &gpu.bind(&units, &[&cols_units[0].0, &hot, xin, &out, xr(0)]), (cols_units[0].1, tiles, 1))], &out, pairs[0] * rows);
                let (mut same, mut total, mut tail) = (0, 0, String::new());
                let starts = &pieces[0].0;
                for e in 0..count_of {
                    let (from, to) = (starts[e], starts[e + 1].min(starts[e] + 2));
                    if from >= to || total >= 24 * rows {
                        continue;
                    }
                    let mine: Vec<usize> = (from..to).map(|pr| if down { pr } else { pieces[0].1[pr] as usize }).collect();
                    let want = emulate::product(codes, &hot_words, rows, inputs / 32, (e * layout.expert + at) * 4, xin_words, &mine);
                    let g: Vec<u32> = (from..to).flat_map(|pr| got[pr * rows..][..rows].to_vec()).collect();
                    let (s, t) = against(&g, &want, rows);
                    (same, total) = (same + s, total + want.len());
                    if tail.is_empty() {
                        tail = t;
                    }
                }
                println!("{part} {}: the units' outputs the CPU's at {same} of {total}{tail}", kq.name());
            }
            all.push(Timed { name: format!("the units, {sh}"), runs: (0..4).map(|n| (gpu.bind(&units, &[&cols_units[n].0, &hot, xin, &out, xr(n)]), (cols_units[n].1, tiles, 1))).collect(), kernel: units, pre: None });
        }
        let t = times(gpu, &all, rounds);
        println!("{part} {} ({rows} x {inputs}), {:?} pairs in pieces of {COUNTS:?}", kq.name(), pairs);
        for (c, timed) in all.iter().enumerate() {
            let line: Vec<String> = (0..4).map(|n| format!("{:>8.3} ms {:>5.2} T", t[c][n] * 1e3, (pairs[n] * rows * inputs) as f64 / t[c][n] / 1e12)).collect();
            println!("    {:<36}{}", timed.name, line.join(" "));
            for n in 0..4 {
                each[c][n] += t[c][n] * if down { 1.0 } else { 2.0 } * 1e6 / pairs[n] as f64;
            }
        }
    }
    Some(each)
}

/// kbench mma shapes MODEL [ROUNDS]: see the module's head.
pub fn shapes(path: &Path, rounds: usize) {
    let began = Instant::now();
    let Some(mut st) = setup(path) else { return };
    let gpu = &st.gpu;
    let way = mma::way();
    let (dense, many) = tried(way.units);
    println!("{}: units {:?}; {rounds} rounds, the median; pieces of {COUNTS:?}", gpu.name, way.units);
    let most = COUNTS[3];
    // us a position and layer by shape and piece.
    let mut layer = vec![[0f64; 4]; dense.len()];
    for (seed, p) in st.products.iter().enumerate() {
        let (codes, kind) = codes_of(p);
        let (rows, cols, blocks) = (p.rows, p.cols, p.cols / 32);
        let w = emulate::words(&st.model.packed(&p.tensor));
        let x = emulate::inputs(most, cols, 300 + seed as u64);
        let (wb, xb) = (buffer(gpu, &w), floats(gpu, &x));
        let y = gpu.storage((most * rows * 4) as u64);
        let params: Vec<Buffer> = COUNTS.iter().map(|&n| uniform(gpu, n)).collect();
        let words: Vec<Vec<u32>> = dense.iter().map(|&sh| mma::product_on(way.units, rows as u32, blocks as u32, sh, codes, Rows::Run { row: rows as u32, at: 0 }, false)).collect();
        let all: Vec<Timed> = dense
            .iter()
            .zip(compiled(gpu, &words, &[true, false, false, false]))
            .map(|(&sh, kernel)| {
                let runs = (0..4).map(|n| (gpu.bind(&kernel, &[&params[n], &wb, &xb, &y]), { let g = sh.grid(rows, COUNTS[n]); (g[0], g[1], g[2]) })).collect();
                Timed { name: sh.to_string(), kernel, runs, pre: None }
            })
            .collect();
        let t = times(gpu, &all, rounds);
        println!("{kind}@{cols}: {} ({rows} x {cols})", p.tensor);
        for (c, timed) in all.iter().enumerate() {
            let line: Vec<String> = (0..4).map(|n| format!("{:>8.3} ms {:>5.2} T", t[c][n] * 1e3, (rows * cols * COUNTS[n]) as f64 / t[c][n] / 1e12)).collect();
            println!("    {:<16}{}", timed.name, line.join(" "));
            for n in 0..4 {
                layer[c][n] += t[c][n] * p.share / (rows * cols) as f64 / st.layers / COUNTS[n] as f64 * 1e6;
            }
        }
    }
    // The shape taken: among those within 3% of the least time over the pieces of 1,024 and 2,048 (the engine's long
    // ones), the one with the most workgroups where it has the fewest, `spread` (a product's at 1,024 positions), so that
    // a card of more SMs than this one is kept busy by it too; of two with as many, the faster.
    let best = |v: &[[f64; 4]], spread: &dyn Fn(usize) -> usize| {
        let time = |c: usize| v[c][2] + v[c][3];
        let least = (0..v.len()).map(time).fold(f64::MAX, f64::min);
        let close: Vec<usize> = (0..v.len()).filter(|&c| time(c) <= least * 1.03).collect();
        let taken = *close.iter().max_by(|&&a, &&b| spread(a).cmp(&spread(b)).then(time(b).total_cmp(&time(a)))).expect("a shape");
        (taken, close)
    };
    println!("the fixed products of a layer, us a position by piece {COUNTS:?}:");
    for (c, sh) in dense.iter().enumerate() {
        println!("    {:<16}{}", sh.to_string(), layer[c].iter().map(|v| format!("{v:>9.3}")).collect::<String>());
    }
    let fewest = |c: usize| st.products.iter().map(|p| { let g = dense[c].grid(p.rows, COUNTS[2]); (g[0] as usize) * p.rows.div_ceil(dense[c].rt as usize) }).min().unwrap_or(0);
    let (taken, close) = best(&layer, &fewest);
    println!("within 3% of the fastest: {}; taken, of the most workgroups where it has the fewest: {}", close.iter().map(|&c| format!("{} ({} workgroups)", dense[c], fewest(c))).collect::<Vec<_>>().join(", "), dense[taken]);
    let fastest_dense = dense[taken];
    let pair = experts(&mut st, rounds, &many);
    let mut line = format!("KEYHOLE_MMA_SHAPE={fastest_dense}");
    if let Some(pair) = pair {
        println!("the experts by expert, gate, up and down, us a pair by piece {COUNTS:?}:");
        println!("    {:<16}{}", "the read's", pair[0].iter().map(|v| format!("{v:>9.3}")).collect::<String>());
        for (c, sh) in many.iter().enumerate() {
            println!("    {:<16}{}", sh.to_string(), pair[c + 1].iter().map(|v| format!("{v:>9.3}")).collect::<String>());
        }
        let units: Vec<[f64; 4]> = pair[1..].iter().map(|v| [v[0], v[1], v[2], v[3]]).collect();
        // A layer's experts in a piece of 1,024 give some 8,192 pairs to 256 experts of 512 rows.
        let spread = |c: usize| (512usize.div_ceil(many[c].rt as usize)) * (256 * 32usize.div_ceil(many[c].pt as usize));
        let (taken, close) = best(&units, &spread);
        println!("within 3% of the fastest: {}; taken, of the most workgroups: {}", close.iter().map(|&c| many[c].to_string()).collect::<Vec<_>>().join(", "), many[taken]);
        line.push_str(&format!(" KEYHOLE_MMA_MANY={}", many[taken]));
    }
    println!("{line}");
    println!("({:.0} s)", began.elapsed().as_secs_f64());
}

/// kbench mma parts MODEL [ROUNDS]: where the units' time goes in the model's fixed products, pieces of COUNTS positions in
/// this process's dense shape: the kernel as the engine takes it; with the limbs made once a position ahead of it
/// (`mma::limbs`, then the product that copies them in: the same bits); and timing-only kernels with a part cut out, their
/// outputs wrong (`mma::cut`): the epilogue (each output's int32 sums added as integers, no conversions, scales or f32
/// sums), the making of the limbs (no x read, no limbs made), both. The layer's fixed products by piece, us a position.
pub fn parts(path: &Path, rounds: usize) {
    let began = Instant::now();
    let Some(mut st) = setup(path) else { return };
    let gpu = &st.gpu;
    let way = mma::way();
    let sh = way.dense;
    println!("{}: units {:?}; a run's products in {sh}; {rounds} rounds, the median; pieces of {COUNTS:?}", gpu.name, way.units);
    let most = COUNTS[3];
    let names = ["as the engine takes it", "the limbs made ahead", "its epilogue cut", "its limbs cut", "both cut", "its barriers cut", "all three cut"];
    let mut layer = vec![[0f64; 4]; names.len()];
    for (seed, p) in st.products.iter().enumerate() {
        let (codes, kind) = codes_of(p);
        let (rows, cols, blocks) = (p.rows, p.cols, p.cols / 32);
        let w = emulate::words(&st.model.packed(&p.tensor));
        let x = emulate::inputs(most, cols, 300 + seed as u64);
        let (wb, xb) = (buffer(gpu, &w), floats(gpu, &x));
        let y = gpu.storage((most * rows * 4) as u64);
        let params: Vec<Buffer> = COUNTS.iter().map(|&n| uniform(gpu, n)).collect();
        let by = Rows::Run { row: rows as u32, at: 0 };
        let made_fits = (sh.pt * 8).is_multiple_of(sh.threads(way.units)) && sh.pt <= sh.threads(way.units) && (sh.threads(way.units) / way.units.wave).is_multiple_of(4) && (blocks.is_multiple_of(32) || 32 % blocks == 0);
        let mut words = vec![mma::product_on(way.units, rows as u32, blocks as u32, sh, codes, by, false)];
        if made_fits {
            words.push(mma::product_on(way.units, rows as u32, blocks as u32, sh, codes, by, true));
        }
        for cut in [mma::CUT_EPILOGUE, mma::CUT_LIMBS, mma::CUT_EPILOGUE | mma::CUT_LIMBS, mma::CUT_SYNC, mma::CUT_EPILOGUE | mma::CUT_LIMBS | mma::CUT_SYNC] {
            mma::cut(cut);
            words.push(mma::product_on(way.units, rows as u32, blocks as u32, sh, codes, by, false));
        }
        mma::cut(0);
        let kernels = compiled(gpu, &words, &[true, false, false, false]);
        let grid = |n: usize| { let g = sh.grid(rows, COUNTS[n]); (g[0], g[1], g[2]) };
        let mins = matches!(codes, Codes::Q4k | Codes::Q5k);
        let made = gpu.storage((most * blocks * mma::RECORD as usize * 16) as u64);
        let mut all: Vec<(usize, Timed)> = vec![];
        for (i, kernel) in kernels.into_iter().enumerate() {
            let slot = if !made_fits && i >= 1 { i + 1 } else { i };
            let (input, pre) = match slot {
                1 => {
                    let limbs = gpu.spirv_kernel(&mma::limbs(blocks as u32, mins), &[true, false, false]);
                    let (rows_a_group, groups_y) = mma::limbs_grid(blocks);
                    let runs = (0..4).map(|n| (gpu.bind(&limbs, &[&params[n], &xb, &made]), (COUNTS[n].div_ceil(rows_a_group) as u32, groups_y, 1))).collect();
                    (&made, Some((limbs, runs)))
                }
                _ => (&xb, None),
            };
            let runs = (0..4).map(|n| (gpu.bind(&kernel, &[&params[n], &wb, input, &y]), grid(n))).collect();
            all.push((slot, Timed { name: names[slot].to_string(), kernel, runs, pre }));
        }
        let timed: Vec<Timed> = all.iter().map(|(_, t)| Timed { name: t.name.clone(), kernel: t.kernel.clone(), runs: t.runs.clone(), pre: t.pre.clone() }).collect();
        let t = times(gpu, &timed, rounds);
        println!("{kind}@{cols}: {} ({rows} x {cols}); {:.1}% of the fixed products", p.tensor, 100.0 * p.share / st.products.iter().map(|p| p.share).sum::<f64>());
        for ((slot, timed), t) in all.iter().zip(&t) {
            let line: Vec<String> = (0..4).map(|n| format!("{:>8.3} ms {:>5.2} T", t[n] * 1e3, (rows * cols * COUNTS[n]) as f64 / t[n] / 1e12)).collect();
            println!("    {:<28}{}", timed.name, line.join(" "));
            for n in 0..4 {
                layer[*slot][n] += t[n] * p.share / (rows * cols) as f64 / st.layers / COUNTS[n] as f64 * 1e6;
            }
        }
    }
    println!("the fixed products of a layer, us a position by piece {COUNTS:?}:");
    for (i, name) in names.iter().enumerate() {
        println!("    {name:<28}{}", layer[i].iter().map(|v| format!("{v:>9.3}")).collect::<String>());
    }
    println!("({:.0} s)", began.elapsed().as_secs_f64());
}

/// kbench mma placed MODEL [ROUNDS]: the model's fixed products on AMD's units in the kernels written for the places of
/// the components a thread holds (`mma::placed`), in each shape KBENCH_PLACED gives (rt,pt,tr,tp, and /1 for one stage of
/// workgroup memory, two otherwise; by semicolons), against the engine's kernel in this process's shape: each kernel's
/// outputs held against the engine's kernel's at every output of a piece of 2,048, bit for bit, then timed in pieces of
/// COUNTS. The layer's fixed products by piece, us a position, for each shape and for the fastest shape of each product.
pub fn placed(path: &Path, rounds: usize) {
    let began = Instant::now();
    let Some(mut st) = setup(path) else { return };
    let gpu = &st.gpu;
    let way = mma::way();
    assert!(way.units == mma::AMD, "the placed kernels are AMD's units' alone");
    let asked = std::env::var("KBENCH_PLACED").unwrap_or_else(|_| "own;64,32,2,2/1;128,32,2,2/1;64,16,2,1/1".into());
    // shape[/1][@CUT][+m]: CUT the parts of the kernel left out (mma::cut), to time the rest; +m: the limbs made ahead
    // (mma::limbs, then the product that copies them in). `own`: each product in the shape the engine takes for it
    // (mma::placed::shape_for), one stage (written as the shape 0,0,0,0).
    let kinds: Vec<(Shape, bool, u8, bool)> = asked
        .split(';')
        .map(|v| {
            if v == "own" {
                return (Shape { rt: 0, pt: 0, tr: 0, tp: 0 }, false, 0, false);
            }
            let (v, made) = match v.strip_suffix("+m") { Some(v) => (v, true), None => (v, false) };
            let (v, cut) = match v.split_once('@') { Some((v, c)) => (v, c.parse::<u8>().expect("a cut")), None => (v, 0) };
            match v.split_once('/') {
                Some((sh, "1")) => (sh.parse::<Shape>().expect("a shape"), false, cut, made),
                _ => (v.parse::<Shape>().expect("a shape"), true, cut, made),
            }
        })
        .collect();
    println!("{}: the engine's kernel in {} against the placed kernels in {asked}; {rounds} rounds, the median; pieces of {COUNTS:?}", gpu.name, way.dense);
    let most = COUNTS[3];
    let mut layer = vec![[0f64; 4]; kinds.len() + 2]; // the engine's, each shape, the fastest of each product
    for (seed, p) in st.products.iter().enumerate() {
        let (codes, kind) = codes_of(p);
        let (rows, cols, blocks) = (p.rows, p.cols, p.cols / 32);
        let w = emulate::words(&st.model.packed(&p.tensor));
        let x = emulate::inputs(most, cols, 300 + seed as u64);
        let (wb, xb) = (buffer(gpu, &w), floats(gpu, &x));
        let y = gpu.storage((most * rows * 4) as u64);
        let params: Vec<Buffer> = COUNTS.iter().map(|&n| uniform(gpu, n)).collect();
        let by = Rows::Run { row: rows as u32, at: 0 };
        let mut words = vec![mma::product_on(way.units, rows as u32, blocks as u32, way.dense, codes, by, false)];
        let mut shapes = vec![(way.dense, None)];
        for (k, &(sh, two, cut, made)) in kinds.iter().enumerate() {
            let sh = if sh.rt == 0 { mma::placed::shape_for(codes, rows as u32, blocks as u32) } else { sh };
            match mma::placed::fits(sh, blocks as u32, codes, two) {
                Ok(()) => {
                    mma::cut(cut);
                    words.push(mma::placed::product_from(rows as u32, blocks as u32, sh, codes, rows as u32, 0, two, made));
                    mma::cut(0);
                    shapes.push((sh, Some(k)));
                }
                Err(why) => println!("    {sh}{}: {why}", if two { "" } else { "/1" }),
            }
        }
        let kernels = compiled(gpu, &words, &[true, false, false, false]);
        // The limbs made ahead, for the kernels that copy them in.
        let mins = matches!(codes, Codes::Q4k | Codes::Q5k);
        let any_made = kinds.iter().any(|k| k.3);
        let records = gpu.storage(if any_made { (most * blocks * mma::RECORD as usize * 16) as u64 } else { 16 });
        // One shape's per is taken for all made kernels: the first made kind's.
        let per = kinds.iter().find(|k| k.3).map_or(4, |k| k.0.threads(mma::AMD) / k.0.pt);
        let limbs = any_made.then(|| gpu.spirv_kernel(&mma::placed::limbs(blocks as u32, mins, per), &[true, false, false]));
        let (rows_a_group, groups_y) = mma::limbs_grid(blocks);
        let pre = |n: usize| limbs.as_ref().map(|lk| (lk.clone(), (0..4).map(|i| (gpu.bind(lk, &[&params[i], &xb, &records]), (COUNTS[i].div_ceil(rows_a_group) as u32, groups_y, 1))).collect::<Vec<_>>(), n));
        let made_of = |k: &Option<usize>| k.is_some_and(|k| kinds[k].3);
        // Every output of a piece of 2,048 against the engine's kernel's.
        let outputs: Vec<Vec<u32>> = kernels
            .iter()
            .zip(&shapes)
            .map(|(kernel, (sh, k))| {
                let g = sh.grid(rows, most);
                if made_of(k) {
                    let lk = limbs.as_ref().expect("the limbs' kernel");
                    let lb = gpu.bind(lk, &[&params[3], &xb, &records]);
                    read_back(gpu, &[(lk, &lb, (most.div_ceil(rows_a_group) as u32, groups_y, 1)), (kernel, &gpu.bind(kernel, &[&params[3], &wb, &records, &y]), (g[0], g[1], g[2]))], &y, most * rows)
                } else {
                    read_back(gpu, &[(kernel, &gpu.bind(kernel, &[&params[3], &wb, &xb, &y]), (g[0], g[1], g[2]))], &y, most * rows)
                }
            })
            .collect();
        let all: Vec<Timed> = kernels
            .into_iter()
            .zip(&shapes)
            .map(|(kernel, (sh, k))| {
                let input = if made_of(k) { &records } else { &xb };
                let runs = (0..4).map(|n| (gpu.bind(&kernel, &[&params[n], &wb, input, &y]), { let g = sh.grid(rows, COUNTS[n]); (g[0], g[1], g[2]) })).collect();
                let name = match k {
                    None => format!("the engine's, {sh}"),
                    Some(k) => format!("placed {sh}{}{}{}", if kinds[*k].1 { "" } else { "/1" }, if kinds[*k].2 > 0 { format!("@{}", kinds[*k].2) } else { String::new() }, if kinds[*k].3 { "+m" } else { "" }),
                };
                let pre = if made_of(k) { pre(0).map(|(a, b, _)| (a, b)) } else { None };
                Timed { name, kernel, runs, pre }
            })
            .collect();
        let t = times(gpu, &all, rounds);
        println!("{kind}@{cols}: {} ({rows} x {cols})", p.tensor);
        let mut best = [f64::MAX; 4];
        for (c, timed) in all.iter().enumerate() {
            let same = outputs[c].iter().zip(&outputs[0]).filter(|(a, b)| a == b).count();
            let line: Vec<String> = (0..4).map(|n| format!("{:>8.3} ms {:>5.2} T", t[c][n] * 1e3, (rows * cols * COUNTS[n]) as f64 / t[c][n] / 1e12)).collect();
            let mark = if same == outputs[0].len() { String::new() } else { format!("  ({same} of {} outputs the engine's)", outputs[0].len()) };
            println!("    {:<26}{}{mark}", timed.name, line.join(" "));
            let slot = match shapes[c].1 { None => 0, Some(k) => k + 1 };
            for n in 0..4 {
                let us = t[c][n] * p.share / (rows * cols) as f64 / st.layers / COUNTS[n] as f64 * 1e6;
                layer[slot][n] += us;
                if same == outputs[0].len() {
                    best[n] = best[n].min(us);
                }
            }
        }
        let last = layer.len() - 1;
        for n in 0..4 {
            layer[last][n] += best[n];
        }
    }
    println!("the fixed products of a layer, us a position by piece {COUNTS:?}:");
    let line = |v: &[f64; 4]| v.iter().map(|v| format!("{v:>9.3}")).collect::<String>();
    println!("    {:<26}{}", format!("the engine's, {}", way.dense), line(&layer[0]));
    for (k, (sh, two, cut, made)) in kinds.iter().enumerate() {
        let name = if sh.rt == 0 { "placed, the engine's shapes".to_string() } else { format!("placed {sh}{}{}{}", if *two { "" } else { "/1" }, if *cut > 0 { format!("@{cut}") } else { String::new() }, if *made { "+m" } else { "" }) };
        println!("    {:<26}{}", name, line(&layer[k + 1]));
    }
    println!("    {:<26}{}", "the fastest of each", line(&layer[kinds.len() + 1]));
    println!("({:.0} s)", began.elapsed().as_secs_f64());
}

/// kbench mma forms MODEL [ROUNDS] [SHAPE ...]: see the module's head.
pub fn forms(path: &Path, rounds: usize, asked: &[String]) {
    let began = Instant::now();
    let Some(mut st) = setup(path) else { return };
    let gpu = &st.gpu;
    let shapes: Vec<(km::Many, km::Way, String)> = match asked.is_empty() {
        true => ["12x1x256/w4", "16x1x256/w4", "16x1x512/w8"].iter().flat_map(|s| ["", ":y", ":b", ":y:b"].map(|way| format!("{s}{way}"))).collect(),
        false => asked.to_vec(),
    }
    .into_iter()
    .map(|name| {
        let mut parts = name.split(':');
        let shape = parts.next().unwrap_or_default().parse().unwrap_or_else(|e| panic!("{e}"));
        let ways: Vec<&str> = parts.collect();
        (shape, km::Way { by_column: ways.contains(&"y"), apart: ways.contains(&"b"), few: false }, name.clone())
    })
    .collect();
    let most = COUNTS[3];
    println!("{}: {rounds} rounds, the median; ms a piece of 512, 1,024 and 2,048 (T multiply-adds a second); the errors' largest and mean", gpu.name);
    let mut layer = vec![[0f64; 4]; shapes.len() + 2]; // the units, each shape, the fastest of each product
    for (seed, p) in st.products.iter().enumerate() {
        let (codes, kind) = codes_of(p);
        let (rows, cols) = (p.rows, p.cols);
        let packed = st.model.packed(&p.tensor);
        let x = emulate::inputs(most, cols, 300 + seed as u64);
        let (wb, xb) = (buffer(gpu, &emulate::words(&packed)), floats(gpu, &x));
        let y = gpu.storage((most * rows * 4) as u64);
        let params: Vec<Buffer> = COUNTS.iter().map(|&n| uniform(gpu, n)).collect();
        let (words, _) = mma::from_marker(&mma::marker(codes, rows, cols, rows, 0)).expect("a marker");
        let shape = mma::run_shape(codes, rows, cols);
        let units = gpu.spirv_kernel(&words, &[true, false, false, false]);
        let mut all = vec![Timed { name: format!("the units, {shape}"), runs: (0..4).map(|n| (gpu.bind(&units, &[&params[n], &wb, &xb, &y]), { let g = shape.grid(rows, COUNTS[n]); (g[0], g[1], g[2]) })).collect(), kernel: units, pre: None }];
        let mut slots = vec![0];
        for (k, (s, way, name)) in shapes.iter().enumerate() {
            if (cols / 32).min(32) % s.parts != 0 || !s.runs_on(&gpu.device.limits()) {
                continue;
            }
            let source = match p.kind {
                Some(kq) => km::dense(kq, cols, *s, rows, 0, *way),
                None => km::dense_q8(cols, *s, rows, 0, *way),
            };
            let kernel = gpu.kernel_as(&source, &[("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)], !kr::uncleared(&source));
            let [positions, gy, gz] = km::dense_grid(*s, rows);
            let runs = (0..4).map(|n| (gpu.bind(&kernel, &[&params[n], &wb, &xb, &y]), (COUNTS[n].div_ceil(positions as usize) as u32, gy, gz))).collect();
            all.push(Timed { name: name.clone(), kernel, runs, pre: None });
            slots.push(k + 1);
        }
        // Each one's outputs of the piece of 150 at some rows and positions against f64's sums of the weights as the file has them.
        let positions = [0usize, 1, 15, 16, 63, 64, 100, 149];
        let sample: Vec<usize> = (0..64).map(|i| i * (rows - 1) / 63).collect();
        let weights = rows_f32(p.kind, &packed, rows, cols, &sample);
        let exact: Vec<(f64, f64)> = positions
            .iter()
            .flat_map(|&q| (0..sample.len()).map(move |r| (q, r)))
            .map(|(q, r)| weights[r * cols..][..cols].iter().zip(&x[q * cols..][..cols]).fold((0.0, 0.0), |(s, a), (&w, &x)| (s + w as f64 * x as f64, a + (w as f64 * x as f64).abs())))
            .collect();
        let errors: Vec<String> = all
            .iter()
            .map(|t| {
                let got = read_back(gpu, &[(&t.kernel, &t.runs[0].0, t.runs[0].1)], &y, COUNTS[0] * rows);
                let off: Vec<f64> = exact.iter().enumerate().filter(|(_, e)| e.1 > 0.0).map(|(i, &(want, size))| (f32::from_bits(got[positions[i / sample.len()] * rows + sample[i % sample.len()]]) as f64 - want).abs() / size).collect();
                format!("{:.2e}, {:.2e}", off.iter().fold(0.0, |a: f64, &e| if e.is_nan() { f64::NAN } else { a.max(e) }), off.iter().sum::<f64>() / off.len() as f64)
            })
            .collect();
        let t = times(gpu, &all, rounds);
        println!("{kind}@{cols}: {} ({rows} x {cols}); {:.1}% of the fixed products", p.tensor, 100.0 * p.share / st.products.iter().map(|p| p.share).sum::<f64>());
        let mut best = [f64::MAX; 4];
        for (c, timed) in all.iter().enumerate() {
            let line: Vec<String> = (1..4).map(|n| format!("{:>8.3} ({:>5.2})", t[c][n] * 1e3, (rows * cols * COUNTS[n]) as f64 / t[c][n] / 1e12)).collect();
            println!("    {:<24}{}   {}", timed.name, line.join(" "), errors[c]);
            for n in 0..4 {
                let us = t[c][n] * p.share / (rows * cols) as f64 / st.layers / COUNTS[n] as f64 * 1e6;
                layer[slots[c]][n] += us;
                best[n] = best[n].min(us);
            }
        }
        let last = layer.len() - 1;
        (0..4).for_each(|n| layer[last][n] += best[n]);
    }
    println!("the fixed products of a layer, us a position in pieces of 512, 1,024 and 2,048:");
    let line = |v: &[f64; 4]| v[1..].iter().map(|v| format!("{v:>9.3}")).collect::<String>();
    println!("    {:<24}{}", "the units", line(&layer[0]));
    for (k, (_, _, name)) in shapes.iter().enumerate() {
        println!("    {name:<24}{}", line(&layer[k + 1]));
    }
    println!("    {:<24}{}", "the fastest of each", line(&layer[shapes.len() + 1]));
    println!("({:.0} s)", began.elapsed().as_secs_f64());
}

/// Rows `sample` of a matrix as `Model::packed` lays it out, as f32.
fn rows_f32(kind: Option<Kq>, packed: &[u8], rows: usize, cols: usize, sample: &[usize]) -> Vec<f32> {
    let mut out = vec![0f32; sample.len() * cols];
    match kind {
        Some(kq) => {
            let bytes = kq.row_bytes(cols);
            let mut file = vec![0u8; rows * bytes];
            kk::unpack(kq, packed, &mut file);
            sample.iter().zip(out.chunks_mut(cols)).for_each(|(&r, out)| kq.dequantize(&file[r * bytes..][..bytes], out));
        }
        None => {
            for (&r, out) in sample.iter().zip(out.chunks_mut(cols)) {
                for (j, v) in out.iter_mut().enumerate() {
                    let at = rows * cols + (r * cols / 32 + j / 32) * 2;
                    *v = crate::mma::f16_to_f32(u16::from_le_bytes([packed[at], packed[at + 1]])) * packed[r * cols + j] as i8 as f32;
                }
            }
        }
    }
    out
}
