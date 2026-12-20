//! The matrix units' arithmetic on the CPU (`product`), bit for bit: a block's integers and scales read from the
//! weights as the kernel reads them, a position's limbs as the kernel makes them, the int32 sums, then the f32 sums in
//! the kernel's order. Two cards whose units agree with it agree with each other. The units' own check at the load
//! (`run`) holds one product of every kind against it, on every device but AMD's units, where `kbench mma exact` holds
//! every kind in several shapes (results/qwen-read.md, "A long piece's products on NVIDIA's matrix units").

use super::{product_on, Codes, Rows, Way};
use crate::kquant_kernels as kk;
use crate::kquants::Kq;

/// A fixed sequence of pseudo-random words (xorshift), kbench's.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// In [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// IQ4_NL's levels (ggml's kvalues_iq4nl), as the kernel's table has them.
const LEVELS: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// A row's block of 32 weights as the kernel takes it: its integers; its scale (Q6_K: of its first 16 weights,
/// then of its last); Q4_K's and Q5_K's -dmin m.
pub struct Unit {
    pub q: [i32; 32],
    pub d: [f32; 2],
    pub min: f32,
}

/// A position's block of 32 numbers made limbs: each number's four bytes (the last signed), 2^-S, and the
/// block's Σx made from the limbs' integer sums.
pub struct Limbs {
    pub l: [[i32; 32]; 4],
    pub down: f32,
    pub sum: f32,
}

fn f16(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let v = match exp {
        0 => man as f32 * (2f32).powi(-24),
        31 => if man == 0 { f32::INFINITY } else { f32::NAN },
        e => f32::from_bits(((e + 112) << 23) | (man << 13)),
    };
    if sign == 1 { -v } else { v }
}

/// The f16 in the low half of `word`, or in its high half.
fn half(word: u32, high: bool) -> f32 {
    f16(if high { (word >> 16) as u16 } else { word as u16 })
}

/// `x`'s 32 numbers made limbs (mma.rs `block_limbs`): E the largest exponent, S = 157 - E (at most 126), each
/// number's m = x 2^S toward zero, its bytes; Σx = fma(f32(2^8 s3 + s2), 2^16, f32(2^8 s1 + s0)) 2^-S.
pub fn limbs(x: &[f32]) -> Limbs {
    let most = x.iter().map(|v| v.to_bits() & 0x7fff_ffff).max().expect("32 numbers");
    let top = (most >> 23) as i32;
    let shift = (157 - top).min(126);
    let up = f32::from_bits(((shift + 127) << 23) as u32);
    let down = f32::from_bits(((127 - shift) << 23) as u32);
    let mut l = [[0i32; 32]; 4];
    let (mut sums, mut top_sum) = ([0u32; 3], 0i32);
    for (i, &v) in x.iter().enumerate() {
        let m = (v * up) as i32;
        let mu = m as u32;
        for j in 0..3 {
            l[j][i] = ((mu >> (8 * j)) & 255) as i32;
            sums[j] = sums[j].wrapping_add(l[j][i] as u32);
        }
        l[3][i] = m >> 24;
        top_sum = top_sum.wrapping_add(m >> 24);
    }
    let hi = top_sum.wrapping_shl(8).wrapping_add(sums[2] as i32);
    let lo = sums[1].wrapping_shl(8).wrapping_add(sums[0]);
    let sum = (hi as f32).mul_add(65536.0, lo as f32) * down;
    Limbs { l, down, sum }
}

/// Row `r`'s block `b` of a product of `rows` rows of `blocks` blocks in `codes`, its words from word `base` of `w`
/// on, as the kernel reads and decodes it (mma.rs `product`: `fetch`, the weights' bytes, the rows' scales).
pub fn unit(codes: Codes, w: &[u32], rows: usize, blocks: usize, base: usize, r: usize, b: usize) -> Unit {
    let nb = blocks / 8;
    let j = b % 8;
    let blk = r * nb + b / 8;
    let mut q = [0i32; 32];
    let (mut d, mut min) = ([0f32; 2], 0f32);
    match codes {
        Codes::Q8 | Codes::Iq4 | Codes::Iq4xs => {
            let bw = if codes == Codes::Q8 { 8 } else { 4 };
            let at = base + r * blocks * bw + b * bw;
            for kw in 0..bw {
                let word = w[at + kw];
                for k in 0..4 {
                    match codes {
                        Codes::Q8 => q[4 * kw + k] = (word >> (8 * k)) as u8 as i8 as i32,
                        _ => {
                            q[4 * kw + k] = LEVELS[((word >> (8 * k)) & 15) as usize];
                            q[16 + 4 * kw + k] = LEVELS[((word >> (8 * k + 4)) & 15) as usize];
                        }
                    }
                }
            }
            let scales = base + rows * blocks * bw;
            match codes {
                Codes::Iq4xs => {
                    let (w0, w1) = (w[scales + 2 * blk], w[scales + 2 * blk + 1]);
                    let high = w0 >> 16;
                    let low_byte = (w1 >> ((j / 2) * 8)) & 255;
                    let low = (low_byte >> ((j & 1) * 4)) & 15;
                    let top = ((high >> (2 * j)) & 3) << 4;
                    let ls = (low | top) as i32 - 32;
                    d[0] = half(w0, false) * ls as f32;
                }
                _ => {
                    let h = r * blocks + b;
                    d[0] = half(w[scales + h / 2], h % 2 == 1);
                }
            }
        }
        Codes::Q4k | Codes::Q5k => {
            let five = codes == Codes::Q5k;
            let at0 = base + blk * if five { 44 } else { 36 };
            let qs = if five { 12 } else { 4 };
            for kw in 0..8 {
                let word = w[at0 + qs + 8 * (j / 2) + kw];
                let fifth = w[at0 + 4 + kw];
                for k in 0..4 {
                    let mut v = (word >> (8 * k + 4 * (j & 1))) & 15;
                    if five {
                        v |= ((fifth >> (8 * k + j)) & 1) << 4;
                    }
                    q[4 * kw + k] = v as i32;
                }
            }
            let words = [w[at0], w[at0 + 1], w[at0 + 2], w[at0 + 3]];
            let byte = |k: usize| (words[1 + (k / 4).min(2)] >> (8 * (k % 4))) & 255;
            let (a, bq, c) = (byte(j), byte(j + 4), byte(j & 3));
            let (sc, m) = if j < 4 { (a & 63, bq & 63) } else { ((bq & 15) | ((c >> 6) << 4), (bq >> 4) | ((a >> 6) << 4)) };
            d[0] = half(words[0], false) * sc as f32;
            min = half(words[0], true) * m as f32 * -1.0;
        }
        Codes::Q6k => {
            let at0 = base + blk * 52;
            let second = j / 4;
            let m4 = j % 4;
            for kw in 0..8 {
                let ql = w[at0 + 16 * second + 8 * (j & 1) + kw];
                let qh = w[at0 + 32 + 8 * second + kw];
                for k in 0..4 {
                    let low = (ql >> (8 * k + 4 * (m4 / 2))) & 15;
                    let top = (qh >> (8 * k + 2 * m4)) & 3;
                    q[4 * kw + k] = (low | (top << 4)) as i32 - 32;
                }
            }
            let scales = w[at0 + 48 + 2 * second + m4 / 2];
            let tails = rows * nb * 52;
            let dd = half(w[base + tails + blk / 2], blk % 2 == 1);
            let at = (j & 1) * 16;
            d = [dd * (scales >> at) as u8 as i8 as f32, dd * (scales >> (at + 8)) as u8 as i8 as f32];
        }
    }
    Unit { q, d, min }
}

/// `product` on this thread alone.
pub fn product_alone(codes: Codes, w: &[u32], rows: usize, blocks: usize, base: usize, x: &[f32], xrows: &[usize]) -> Vec<f32> {
    let cols = blocks * 32;
    let made: Vec<Limbs> = xrows.iter().flat_map(|&p| (0..blocks).map(move |b| limbs(&x[p * cols + 32 * b..][..32]))).collect();
    let mut y = vec![0f32; xrows.len() * rows];
    for r in 0..rows {
        for (k, v) in row(codes, w, rows, blocks, base, r, &made, xrows.len()).into_iter().enumerate() {
            y[k * rows + r] = v;
        }
    }
    y
}

/// y = W x on the CPU as the units compute it, for x's rows `xrows` (each of blocks * 32 numbers), W `rows` rows of
/// `blocks` blocks in `codes` from word `base` of `w` on: y [k][rows], row k for x's row xrows[k]. Its rows on all
/// threads.
pub fn product(codes: Codes, w: &[u32], rows: usize, blocks: usize, base: usize, x: &[f32], xrows: &[usize]) -> Vec<f32> {
    let cols = blocks * 32;
    let made: Vec<Limbs> = xrows.iter().flat_map(|&p| (0..blocks).map(move |b| limbs(&x[p * cols + 32 * b..][..32]))).collect();
    let mut y = vec![0f32; xrows.len() * rows];
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let each = rows.div_ceil(threads);
    let done: Vec<Vec<(usize, Vec<f32>)>> = std::thread::scope(|scope| {
        let made = &made;
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let mut out = vec![];
                    for r in (t * each)..((t + 1) * each).min(rows) {
                        out.push((r, row(codes, w, rows, blocks, base, r, made, xrows.len())));
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a thread of the CPU's product")).collect()
    });
    for (r, values) in done.into_iter().flatten() {
        for (k, v) in values.into_iter().enumerate() {
            y[k * rows + r] = v;
        }
    }
    y
}

/// Row `r`'s outputs for `count` positions whose limbs are `made` ([position][block]).
#[allow(clippy::too_many_arguments)]
fn row(codes: Codes, w: &[u32], rows: usize, blocks: usize, base: usize, r: usize, made: &[Limbs], count: usize) -> Vec<f32> {
    let mins = matches!(codes, Codes::Q4k | Codes::Q5k);
    let sets: &[(usize, usize)] = if codes == Codes::Q6k { &[(0, 16), (16, 32)] } else { &[(0, 32)] };
    let units: Vec<Unit> = (0..blocks).map(|b| unit(codes, w, rows, blocks, base, r, b)).collect();
    (0..count)
        .map(|k| {
            let mut after = 0f32;
            for (b, u) in units.iter().enumerate() {
                let l = &made[k * blocks + b];
                for (set, &(from, to)) in sets.iter().enumerate() {
                    let dot = |j: usize| (from..to).fold(0i32, |s, i| s.wrapping_add(u.q[i].wrapping_mul(l.l[j][i])));
                    let low = dot(1).wrapping_mul(256).wrapping_add(dot(0));
                    let high = dot(3).wrapping_mul(256).wrapping_add(dot(2));
                    let t = (high as f32).mul_add(65536.0, low as f32);
                    after = u.d[set].mul_add(t * l.down, after);
                }
                if mins {
                    after = u.min.mul_add(l.sum, after);
                }
            }
            after
        })
        .collect()
}

/// An f16 below its normal range: 0x0123 x 2^-24.
const TINY: u16 = 0x0123;

/// An fp16 of 2^-7 to 2^-6, a sane scale.
fn sane(r: &mut Rng) -> [u8; 2] {
    (0x2000u16 | (r.next() >> 54) as u16 & 0x3ff).to_le_bytes()
}

/// `rows` rows of `cols` random weights in `codes`, with sane scales, as VRAM holds them (kquant_kernels::pack for
/// the K-quants and IQ4_XS; Q8_0 and IQ4_NL as kernels::split: every row's blocks of codes, then their scales two to a
/// word), as words. With `tiny`, the first block's scale (Q4_K's and Q5_K's d and dmin) an f16 below its normal range.
pub fn random(codes: Codes, rows: usize, cols: usize, seed: u64, tiny: bool) -> Vec<u32> {
    let mut r = Rng::new(seed);
    let blocks = cols / 32;
    let bytes: Vec<u8> = match codes {
        Codes::Q8 | Codes::Iq4 => {
            let code = if codes == Codes::Q8 { 32 } else { 16 };
            let mut v: Vec<u8> = (0..rows * blocks * code).map(|_| (r.next() >> 56) as u8).collect();
            for _ in 0..rows * blocks {
                v.extend(sane(&mut r));
            }
            if tiny {
                let at = rows * blocks * code;
                v[at..at + 2].copy_from_slice(&TINY.to_le_bytes());
            }
            v
        }
        _ => {
            let kq = match codes {
                Codes::Q4k => Kq::Q4k,
                Codes::Q5k => Kq::Q5k,
                Codes::Q6k => Kq::Q6k,
                _ => Kq::Iq4xs,
            };
            let n = kq.block_bytes();
            let mut file: Vec<u8> = (0..rows * cols / 256 * n).map(|_| (r.next() >> 56) as u8).collect();
            for (b, block) in file.chunks_exact_mut(n).enumerate() {
                let mut scale = || if tiny && b == 0 { TINY.to_le_bytes() } else { sane(&mut r) };
                match kq {
                    Kq::Q4k | Kq::Q5k => {
                        let (d, dmin) = (scale(), scale());
                        block[..2].copy_from_slice(&d);
                        block[2..4].copy_from_slice(&dmin);
                    }
                    Kq::Q6k => block[208..210].copy_from_slice(&scale()),
                    Kq::Iq4xs => block[..2].copy_from_slice(&scale()),
                    _ => unreachable!("the matrix units have codes for the four packings above"),
                }
            }
            let mut packed = vec![0u8; kk::vram_bytes(kq, rows, cols)];
            kk::pack(kq, &file, &mut packed);
            packed
        }
    };
    words(&bytes)
}

/// Bytes as little-endian words, the last one filled out with zeros.
pub fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks(4).map(|c| {
        let mut b = [0u8; 4];
        b[..c.len()].copy_from_slice(c);
        u32::from_le_bytes(b)
    }).collect()
}

/// `count` positions of `cols` numbers spread as a layer's are: each position's of a scale of its own from 2^-6 to 2^6,
/// one number in 64 thirty times larger, and one block in 16 of a position all zero.
pub fn inputs(count: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    let mut xs = vec![0f32; count * cols];
    for p in 0..count {
        let spread = (2f32).powf(r.unit() * 12.0 - 6.0);
        for (i, v) in xs[p * cols..(p + 1) * cols].iter_mut().enumerate() {
            let big = if r.next().is_multiple_of(64) { 30.0 } else { 1.0 };
            *v = (r.unit() * 2.0 - 1.0) * spread * big;
            if (p * 7 + i / 32).is_multiple_of(16) {
                *v = 0.0;
            }
        }
    }
    xs
}

/// The kinds of product the units' check holds.
const CODES: [Codes; 6] = [Codes::Q8, Codes::Iq4, Codes::Iq4xs, Codes::Q4k, Codes::Q5k, Codes::Q6k];

/// One product of the check: its kernel's words, its buffers' contents, its workgroups, and what the CPU computes.
struct One {
    name: String,
    words: Vec<u32>,
    expert: bool,
    w: Vec<u32>,
    x: Vec<f32>,
    columns: Vec<u32>,
    xrow: Vec<u32>,
    count: usize,
    grid: (u32, u32, u32),
    want: Vec<f32>,
}

/// The product of one kind for the check: `rows` rows of 256 inputs in `codes`, two tiles of rows the last cut short;
/// a run of positions over two tiles the last cut short, or the experts by expert of two experts (a column and part of
/// one, and five pairs), in the shape `way` takes for that kind.
fn one(way: Way, codes: Codes, expert: bool, seed: u64) -> One {
    let sh = if expert { way.many } else { way.dense };
    let (rows, blocks) = (sh.rt as usize + 16, 8usize);
    let cols = blocks * 32;
    let name = format!("{codes:?}{} in {sh}", if expert { ", the experts by expert," } else { ", a run's positions," });
    if !expert {
        let count = sh.pt as usize + 5;
        let w = random(codes, rows, cols, seed, true);
        let x = inputs(count, cols, seed + 1);
        let want = product_alone(codes, &w, rows, blocks, 0, &x, &(0..count).collect::<Vec<_>>());
        let words = product_on(way.units, rows as u32, blocks as u32, sh, codes, Rows::Run { row: rows as u32, at: 0 }, false);
        let g = sh.grid(rows, count);
        return One { name, words, expert, w, x, columns: vec![], xrow: vec![], count, grid: (g[0], g[1], g[2]), want };
    }
    let vec4 = !matches!(codes, Codes::Q8 | Codes::Iq4);
    let step = if vec4 { 4 } else { 1 }; // words a step of the columns' first word and of `at`
    let len = random(codes, rows, cols, seed, false).len();
    let (stride, at) = (len.div_ceil(step) + 8, 4usize);
    let mut w = vec![0u32; (2 * stride + at) * step + len];
    let positions = 16;
    let x = inputs(positions, cols, seed + 1);
    let pairs = [sh.pt as usize + 3, 5];
    let mut r = Rng::new(seed + 2);
    let (mut xrow, mut want, mut columns, mut first) = (vec![], vec![], vec![], 0usize);
    for (e, &n) in pairs.iter().enumerate() {
        let base = (e * stride + at) * step;
        let own = random(codes, rows, cols, seed + 3 + e as u64, e == 0);
        w[base..base + own.len()].copy_from_slice(&own);
        let mine: Vec<usize> = (0..n).map(|_| (r.next() % positions as u64) as usize).collect();
        want.extend(product_alone(codes, &w, rows, blocks, base, &x, &mine));
        xrow.extend(mine.iter().map(|&p| p as u32));
        for from in (0..n).step_by(sh.pt as usize) {
            columns.extend([(e * stride) as u32, (first + from) as u32, (n - from).min(sh.pt as usize) as u32, 0]);
        }
        first += n;
    }
    let words = product_on(way.units, rows as u32, blocks as u32, sh, codes, Rows::Expert { at: at as u32, vec4 }, false);
    let grid = ((columns.len() / 4) as u32, rows.div_ceil(sh.rt as usize) as u32, 1);
    One { name, words, expert, w, x, columns, xrow, count: first, grid, want }
}

/// The units' own check, run at the load where the device's units are not AMD's (`mma::as_written`): one product of every
/// kind the engine's kernels take (each packing, a run's positions in `way.dense` and the experts by expert in
/// `way.many`), random weights with sane scales and one f16 scale below its normal range, inputs spread as a layer's;
/// every output held against `product`. Ok: the line the load says; Err: why the units stay off. With `corrupt`
/// (KEYHOLE_MMA_CHECK=corrupt) one input of the first product is changed after the CPU computed it, so that the check
/// is seen to refuse.
pub fn run(gpu: &crate::gpu::Gpu, way: Way, corrupt: bool) -> Result<String, String> {
    let t0 = std::time::Instant::now();
    let kinds: Vec<(usize, Codes, bool)> = CODES.iter().enumerate().flat_map(|(n, &codes)| [false, true].map(|expert| (n, codes, expert))).collect();
    let all: Vec<One> = std::thread::scope(|scope| {
        let made: Vec<_> = kinds.iter().map(|&(n, codes, expert)| scope.spawn(move || one(way, codes, expert, 1000 + 10 * n as u64 + expert as u64))).collect();
        made.into_iter().map(|h| h.join().expect("a product of the check")).collect()
    });
    let cpu = t0.elapsed().as_secs_f64();
    // The kernels, compiled several at a time; a kernel the driver refuses is a check not passed.
    gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    gpu.device.push_error_scope(wgpu::ErrorFilter::Internal);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let made: Vec<std::sync::OnceLock<wgpu::ComputePipeline>> = all.iter().map(|_| Default::default()).collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(all.len()));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(one) = all.get(i) else { break };
                let uniform: &[bool] = if one.expert { &[false; 5] } else { &[true, false, false, false] };
                let _ = made[i].set(gpu.spirv_kernel(&one.words, uniform));
            });
        }
    });
    let kernels: Vec<wgpu::ComputePipeline> = made.into_iter().map(|k| k.into_inner().expect("compiled")).collect();
    let compiled = t0.elapsed().as_secs_f64();
    // Every product in one submission, each one's outputs into its place of one buffer read once.
    let words = |v: &[u32]| gpu.weights(&v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    let total: usize = all.iter().map(|one| one.want.len()).sum();
    let staging = gpu.staging((total * 4) as u64);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let mut at = 0u64;
    for (i, (one, kernel)) in all.iter().zip(&kernels).enumerate() {
        let mut x = one.x.clone();
        if corrupt && i == 0 {
            x[0] = -x[0] - 1.0;
        }
        let (w, x) = (words(&one.w), gpu.weights(crate::gpu::bytes(&x)));
        let y = gpu.storage((one.want.len() * 4) as u64);
        let bind = match one.expert {
            true => gpu.bind(kernel, &[&words(&one.columns), &w, &x, &y, &words(&one.xrow)]),
            false => {
                let pp = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&pp, 0, &crate::qwen4_kernels::pos(0, one.count));
                gpu.bind(kernel, &[&pp, &w, &x, &y])
            }
        };
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(one.grid.0, one.grid.1, one.grid.2);
        }
        let bytes = (one.want.len() * 4) as u64;
        encoder.copy_buffer_to_buffer(&y, 0, &staging, at, bytes);
        at += bytes;
    }
    gpu.queue.submit([encoder.finish()]);
    let mut back = vec![0f32; total];
    gpu.read(&[&staging], |_, b| {
        for (o, v) in back.iter_mut().zip(b.chunks_exact(4)) {
            *o = f32::from_le_bytes(v.try_into().expect("four bytes"));
        }
    });
    let mut got: Vec<Vec<f32>> = vec![];
    let mut from = 0;
    for one in &all {
        got.push(back[from..from + one.want.len()].to_vec());
        from += one.want.len();
    }
    let errors = [pollster::block_on(gpu.device.pop_error_scope()), pollster::block_on(gpu.device.pop_error_scope())];
    if let Some(e) = errors.iter().flatten().next() {
        return Err(format!("the driver refused a kernel of it: {e}"));
    }
    for (one, got) in all.iter().zip(&got) {
        let other = got.iter().zip(&one.want).filter(|(g, w)| g.to_bits() != w.to_bits()).count();
        if other > 0 {
            let i = got.iter().zip(&one.want).position(|(g, w)| g.to_bits() != w.to_bits()).expect("one");
            let rows = one.want.len() / one.count;
            return Err(format!("{} gave {other} of {} outputs other than the CPU's, the first at position {} row {}: {:e} for {:e}", one.name, one.want.len(), i / rows, i % rows, got[i], one.want[i]));
        }
    }
    let all_s = t0.elapsed().as_secs_f64();
    Ok(format!("the matrix units' own check: {} kinds of product, every output the CPU's ({:.0} ms: the CPU's products {:.0}, the kernels made {:.0}, run and read {:.0})", all.len(), all_s * 1e3, cpu * 1e3, (compiled - cpu) * 1e3, (all_s - compiled) * 1e3))
}
