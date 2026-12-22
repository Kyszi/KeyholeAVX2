//! kbench's side of the card's matrix units (keyhole_engine::mma).
//!
//!   kbench mma probe     whether the device runs a kernel the engine wrote as SPIR-V with
//!                        cooperative matrices: the products the driver lists, then one product of
//!                        16 x 16 f16 matrices into f32 and one of int8 into int32, a component-wise
//!                        product with matrices loaded with a stride of 0, and which components a
//!                        thread holds, each against the CPU
//!   kbench mma wide      the units' rate of int8 products at an inner size of 32, where they offer it

use crate::kq::read_back;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::mma;

pub fn probe() {
    let gpu = Gpu::new().expect("a GPU");
    println!("{}: matrix units enabled: {}", gpu.name, gpu.mma);
    for s in mma::shapes() {
        println!("  offered: {s}");
    }
    if !gpu.mma {
        println!("the units are not taken: {}", mma::refused().unwrap_or_else(|| "the device was opened without them".into()));
    }
    // The units the driver offers, as `mma::as_written` probes them: run here even where that probe turned them off.
    let Some(inner) = mma::offered_inner() else { return };
    let units = if inner == 32 { mma::WIDE } else { mma::AMD };
    if gpu.mma {
        let way = mma::way();
        println!("units {:?}; a run's products in shape {} ({} threads a workgroup), the experts by expert in {} ({})", way.units, way.dense, way.dense.threads(way.units), way.many, way.many.threads(way.units));
    } else {
        let limits = gpu.device.limits();
        println!("units {units:?} offered, not taken (subgroups of {} to {} threads): the probe as it ran", limits.min_subgroup_size, limits.max_subgroup_size);
    }
    // A and B in quarters and halves, exact in f16, and their products' sums exact in f32.
    let a = |m: usize, k: usize| ((m * 7 + k * 3) % 9) as f32 / 4.0 - 1.0;
    let b = |k: usize, n: usize| ((n * 5 + k) % 7) as f32 / 2.0 - 1.5;
    let ai = |m: usize, k: usize| ((m * 13 + k * 7) % 255) as i32 - 127;
    let bi = |k: usize, n: usize| ((n * 11 + k * 5) % 256) as i32 - 128;
    let d = |m: usize| 1.0 + m as f32 / 8.0;
    let e = |n: usize| 2.0 - n as f32 / 16.0;
    let k8 = inner as usize; // the int8 product's inner size
    let mut inp = vec![0u32; mma::probe_inputs(units)];
    let (bi_at, d_at) = (512 + 16 * k8, 512 + 32 * k8);
    for i in 0..16 {
        for j in 0..16 {
            inp[i * 16 + j] = a(i, j).to_bits(); // A row by row
            inp[256 + i * 16 + j] = b(j, i).to_bits(); // B column by column: column i, row j
        }
        for j in 0..k8 {
            inp[512 + i * k8 + j] = ai(i, j) as u32;
            inp[bi_at + i * k8 + j] = bi(j, i) as u32;
        }
        inp[d_at + i] = d(i).to_bits();
        inp[d_at + 16 + i] = e(i).to_bits();
    }
    let words = mma::probe_on(units);
    println!("the probe: {} words of SPIR-V", words.len());
    let kernel = gpu.spirv_kernel(&words, &[false, false]);
    let out = gpu.storage(1028 * 4);
    let inp_b = gpu.weights(&inp.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    let bind = gpu.bind(&kernel, &[&out, &inp_b]);
    let got: Vec<f32> = read_back(&gpu, &[(&kernel, &bind, (1, 1, 1))], &out, 1028).into_iter().map(f32::from_bits).collect();
    let (mut bad_h, mut bad_i, mut bad_g) = (0, 0, 0);
    for m in 0..16 {
        for n in 0..16 {
            let want: f32 = (0..16).map(|k| a(m, k) * b(k, n)).sum();
            let wanti: i64 = (0..k8).map(|k| ai(m, k) as i64 * bi(k, n) as i64).sum();
            let wantg = want * d(m) * e(n) + want * 0.5;
            bad_h += (got[m * 16 + n] != want) as usize;
            bad_i += (got[256 + m * 16 + n] != wanti as f32) as usize;
            bad_g += (got[512 + m * 16 + n] != wantg) as usize;
        }
    }
    println!("f16 x f16 -> f32: {} of 256 components as the CPU's{}", 256 - bad_h, if bad_h > 0 { format!(" (first: got {} for {})", got[0], (0..16).map(|k| a(0, k) * b(k, 0)).sum::<f32>()) } else { String::new() });
    println!("int8 x int8 -> int32 of 16 x 16 x {k8}: {} of 256 as the CPU's{}", 256 - bad_i, if bad_i > 0 { format!(" (first: got {} for {})", got[256], (0..k8).map(|k| ai(0, k) as i64 * bi(k, 0) as i64).sum::<i64>()) } else { String::new() });
    println!("(A B) d e + (A B) / 2, d and e loaded with a stride of 0: {} of 256 as the CPU's", 256 - bad_g);
    println!("components a thread holds: {}, the subgroup's size {}, subgroups a workgroup {}", got[1024], got[1025], got[1026]);
    let (threads, each) = (units.wave as usize, units.held as usize);
    let held: Vec<String> = (0..threads).map(|t| (0..each).map(|j| format!("{}", got[768 + each * t + j] as u32)).collect::<Vec<_>>().join(",")).collect();
    println!("thread t's {each} components (16 r + c): {}", held.join(" "));
}

/// Qwen4-35B-A3B's dense Q8_0 products of a piece (as qread.rs lists them): name, rows, columns,
/// runs a piece.
const PRODUCTS: [(&str, usize, usize, usize); 8] = [
    ("hc_attn_down, hc_ffn_down", 260, 8192, 80),
    ("hc_attn_up, hc_ffn_up", 8192, 256, 80),
    ("linear: q,k,v,z,b,a", 12352, 2048, 30),
    ("linear: out", 2048, 4096, 30),
    ("attention: q,k,v", 9216, 2048, 10),
    ("attention: out", 2048, 4096, 10),
    ("shared: gate, up", 1024, 2048, 40),
    ("shared: down", 2048, 512, 40),
];

/// kbench mma q8 [COUNT] [ROUNDS] [ALL]: a piece's Q8_0 products on the matrix units
/// (keyhole_engine::mma::q8) against the batch's kernel as the engine makes it (qwen4_kernels::batch):
/// random int8 quants with scales of 2^-7 to 2^-6, inputs of a spread like a layer's (each
/// position's numbers of 1 times a scale of 2^-6 to 2^6, one in 64 of them 30 times larger); each
/// kernel's outputs at eight positions against the CPU in f64, as the largest error over the sum of
/// the products' magnitudes; the matrix units' bits run again, and with the positions moved by 5
/// (a position's bits whatever the tile it falls in); then the limbs made ahead (mma::limbs) and the
/// product copying them in (`made`) in several shapes, every output's bits against the engine's
/// shape's; us a matrix at the median of ROUNDS rounds in alternation. The largest product alone
/// unless ALL.
pub fn q8(count: usize, rounds: usize, all: bool) {
    use crate::kq::{alternation, pass};
    use crate::model::Rng;
    use keyhole_engine::qwen4_kernels as k;
    use wgpu::BufferUsages;
    let gpu = Gpu::new().expect("a GPU");
    assert!(gpu.mma && mma::way().units == mma::AMD, "AMD's matrix units are not enabled on this device (kbench mma exact, read and shapes take other units)");
    let stamps = gpu.stamps(2);
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
    let shapes = [mma::SHAPE, mma::Shape { rt: 128, pt: 64, tr: 4, tp: 2 }, mma::Shape { rt: 64, pt: 128, tr: 2, tp: 4 }, mma::Shape { rt: 128, pt: 128, tr: 4, tp: 4 }];
    println!("a piece of {count} positions; us a matrix at the median of {rounds} rounds in alternation, and T multiply-adds a second");
    // The limbs made ahead (mma::limbs) for the product in these shapes.
    let made_shapes = [mma::SHAPE, mma::Shape { rt: 64, pt: 64, tr: 4, tp: 1 }, mma::Shape { rt: 128, pt: 64, tr: 4, tp: 2 }, mma::Shape { rt: 128, pt: 64, tr: 8, tp: 1 }, mma::Shape { rt: 64, pt: 128, tr: 2, tp: 4 }];
    let mut piece = vec![0f64; 1 + shapes.len() + made_shapes.len()];
    for (seed, &(name, rows, cols, runs)) in PRODUCTS.iter().enumerate().filter(|(_, p)| all || p.1 == 12352) {
        let blocks = cols / 32;
        let mut r = Rng::new(31 + seed as u64);
        let quants: Vec<i8> = (0..rows * cols).map(|_| (r.next() >> 56) as u8 as i8).collect();
        let scales: Vec<u16> = (0..rows * blocks).map(|_| 0x2000 | (r.next() >> 54) as u16 & 0x3ff).collect();
        let mut wbytes: Vec<u8> = quants.iter().map(|&q| q as u8).collect();
        wbytes.extend(scales.iter().flat_map(|s| s.to_le_bytes()));
        let scale_of = |row: usize, b: usize| f16_to_f32(scales[row * blocks + b]) as f64;
        let mut xs = vec![0f32; count * cols];
        for p in 0..count {
            let spread = (2f32).powf(r.unit() * 12.0 - 6.0);
            for v in xs[p * cols..(p + 1) * cols].iter_mut() {
                let big = if r.next().is_multiple_of(64) { 30.0 } else { 1.0 };
                *v = (r.unit() * 2.0 - 1.0) * spread * big;
            }
        }
        let xbytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w = gpu.weights(&wbytes);
        let x = gpu.weights(&xbytes);
        let shift = 5;
        let x_moved = gpu.weights(&xbytes[shift * cols * 4..]);
        let y = gpu.storage((count * rows * 4) as u64);
        // Today's batch kernel.
        let period = k::period(cols / 4);
        let constants = [("ROWS", rows as f64), ("BLOCKS", blocks as f64), ("PERIOD", period as f64)];
        let old = gpu.kernel(&k::batch(k::q8(k::RB, k::TB), rows, cols), &constants);
        let old_bind = gpu.bind(&old, &[&params, &w, &x, &y]);
        let old_grid = (count.div_ceil(k::TB) as u32, 256, k::tiles(rows, period).div_ceil(256) as u32);
        let got_old = read_back(&gpu, &[(&old, &old_bind, old_grid)], &y, count * rows);
        // The matrix units, by shape.
        let kernels: Vec<wgpu::ComputePipeline> = shapes.iter().map(|&sh| gpu.spirv_kernel(&mma::q8(rows as u32, blocks as u32, sh), &[true, false, false, false])).collect();
        let binds: Vec<wgpu::BindGroup> = kernels.iter().map(|kn| gpu.bind(kn, &[&params, &w, &x, &y])).collect();
        let grids: Vec<(u32, u32, u32)> = shapes.iter().map(|sh| sh.grid(rows, count)).map(|g| (g[0], g[1], g[2])).collect();
        let got: Vec<Vec<u32>> = (0..shapes.len()).map(|s| read_back(&gpu, &[(&kernels[s], &binds[s], grids[s])], &y, count * rows)).collect();
        let again = read_back(&gpu, &[(&kernels[0], &binds[0], grids[0])], &y, count * rows);
        // The limbs made ahead (mma::limbs), then the product copying them in (`made`), by shape.
        let made_buf = gpu.storage((count * blocks * mma::RECORD as usize * 16) as u64);
        let limbs = gpu.spirv_kernel(&mma::limbs(blocks as u32, false), &[true, false, false]);
        let limbs_bind = gpu.bind(&limbs, &[&params, &x, &made_buf]);
        let (rows_a_group, groups_y) = mma::limbs_grid(blocks);
        let limbs_grid = (count.div_ceil(rows_a_group) as u32, groups_y, 1);
        let made: Vec<wgpu::ComputePipeline> = made_shapes.iter().map(|&sh| gpu.spirv_kernel(&mma::product(rows as u32, blocks as u32, sh, mma::Codes::Q8, mma::Rows::Run { row: rows as u32, at: 0 }, true), &[true, false, false, false])).collect();
        let made_binds: Vec<wgpu::BindGroup> = made.iter().map(|kn| gpu.bind(kn, &[&params, &w, &made_buf, &y])).collect();
        let made_grids: Vec<(u32, u32, u32)> = made_shapes.iter().map(|sh| sh.grid(rows, count)).map(|g| (g[0], g[1], g[2])).collect();
        let same_made: Vec<usize> = (0..made.len())
            .map(|m| {
                let got_made = read_back(&gpu, &[(&limbs, &limbs_bind, limbs_grid), (&made[m], &made_binds[m], made_grids[m])], &y, count * rows);
                (0..count * rows).filter(|&o| got_made[o] == got[0][o]).count()
            })
            .collect();
        let params_moved = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&params_moved, 0, &k::pos(0, count - shift));
        let bind_moved = gpu.bind(&kernels[0], &[&params_moved, &w, &x_moved, &y]);
        let moved = read_back(&gpu, &[(&kernels[0], &bind_moved, mma::SHAPE.grid(rows, count - shift).into())], &y, (count - shift) * rows);
        let same_moved = (0..count - shift).all(|p| moved[p * rows..(p + 1) * rows] == got[0][(p + shift) * rows..(p + shift + 1) * rows]);
        // Against the CPU in f64 at eight positions.
        let check = [0, 1, 15, 16, 63, 64, count / 2, count - 1];
        let mut worst = vec![0f64; 1 + shapes.len()];
        let mut mean = vec![0f64; 1 + shapes.len()];
        let mut closer = 0usize;
        for &p in &check {
            for row in 0..rows {
                let (mut sum, mut size) = (0f64, 0f64);
                for b in 0..blocks {
                    let d = scale_of(row, b);
                    for kk in 0..32 {
                        let c = b * 32 + kk;
                        let v = d * quants[row * cols + c] as f64 * xs[p * cols + c] as f64;
                        sum += v;
                        size += v.abs();
                    }
                }
                let size = size.max(f64::MIN_POSITIVE);
                let errs: Vec<f64> = std::iter::once(&got_old).chain(got.iter()).map(|g| (f32::from_bits(g[p * rows + row]) as f64 - sum).abs() / size).collect();
                for (i, e) in errs.iter().enumerate() {
                    worst[i] = worst[i].max(*e);
                    mean[i] += e / (check.len() * rows) as f64;
                }
                closer += (errs[1] <= errs[0]) as usize;
            }
        }
        let all_ = [&[old.clone()][..], &kernels[..]].concat();
        let all_binds = [&[old_bind.clone()][..], &binds[..]].concat();
        let all_grids = [&[old_grid][..], &grids[..]].concat();
        let n = all_.len();
        let job = |enc: &mut wgpu::CommandEncoder, i: usize| match i {
            _ if i < n => pass(enc, &[(&all_[i], &all_binds[i], all_grids[i])]),
            _ if i < n + made.len() => pass(enc, &[(&limbs, &limbs_bind, limbs_grid), (&made[i - n], &made_binds[i - n], made_grids[i - n])]),
            _ => pass(enc, &[(&limbs, &limbs_bind, limbs_grid)]),
        };
        let t = alternation(&gpu, stamps, rounds, n + made.len() + 1, job, job);
        let us: Vec<f64> = t.iter().map(|(m, _)| m * 1e6).collect();
        let macs = (rows * cols * count) as f64;
        println!("  {name}, {rows} x {cols}, {runs} a piece:");
        let label = |i: usize| if i == 0 { "the batch's kernel".to_string() } else { format!("matrix units {:?}", shapes[i - 1]) };
        for i in 0..n {
            let same = i == 0 || got[i - 1] == got[0];
            println!("    {}: {:.0} us ({:.2} T), error over the products' size: largest {:.2e}, mean {:.2e}{}", label(i), us[i], macs / us[i] / 1e6, worst[i], mean[i], if same { "" } else { ", NOT the bits of the first shape" });
            piece[i] += runs as f64 * us[i];
        }
        for (m, sh) in made_shapes.iter().enumerate() {
            println!("    the limbs made ahead ({:.0} us), then {sh:?} copying them in: {:.0} us ({:.2} T) in all; the bits of the first shape at {} of {} outputs", us[n + made.len()], us[n + m], macs / us[n + m] / 1e6, same_made[m], count * rows);
            piece[n + m] += runs as f64 * us[n + m];
        }
        println!("    the matrix units' bits run again: {}; with the positions moved by {shift}: {}; their error no larger than the batch kernel's at {} of {} outputs", if again == got[0] { "the same" } else { "OTHER" }, if same_moved { "the same" } else { "OTHER" }, closer, check.len() * rows);
    }
    if all {
        let parts: Vec<String> = (0..piece.len()).map(|i| format!("{:.1}", piece[i] / 1e3)).collect();
        println!("the piece's Q8_0 products, ms (the batch's kernel, then the shapes, then the limbs made ahead): {}", parts.join("; "));
    }
}

/// kbench mma kq KIND [COUNT] [ROUNDS] [ALL]: a piece's products in a K-quant (Q4_K, Q5_K, Q6_K, IQ4_XS)
/// on the matrix units at the shapes of Qwen4-35B-A3B's dense products (`PRODUCTS`, the largest
/// alone unless ALL): random blocks with sane scales, packed as the engine lays them out
/// (kquant_kernels::pack), inputs as `q8`'s; the engine's kernel (`mma::product`, its shape,
/// making each tile's limbs itself) against the limbs made ahead (`mma::limbs`) and the product
/// copying them in, by shape, every output's bits against the engine's kernel; us at the median of
/// ROUNDS rounds in alternation.
pub fn kq(kind: &str, count: usize, rounds: usize, all: bool) {
    use crate::kq::{alternation, pass};
    use crate::model::Rng;
    use keyhole_engine::kquant_kernels as kk;
    use keyhole_engine::kquants::Kq;
    use keyhole_engine::qwen4_kernels as k;
    use wgpu::BufferUsages;
    let kq = *Kq::ALL.iter().find(|q| q.name().eq_ignore_ascii_case(kind)).expect("Q4_K, Q5_K, Q6_K or IQ4_XS");
    let codes = mma::Codes::of(kq);
    let mins = matches!(kq, Kq::Q4k | Kq::Q5k);
    let gpu = Gpu::new().expect("a GPU");
    assert!(gpu.mma && mma::way().units == mma::AMD, "AMD's matrix units are not enabled on this device (kbench mma exact, read and shapes take other units)");
    let stamps = gpu.stamps(2);
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
    let made_shapes = [mma::SHAPE, mma::Shape { rt: 64, pt: 128, tr: 2, tp: 4 }, mma::Shape { rt: 128, pt: 64, tr: 4, tp: 2 }];
    println!("{}: a piece of {count} positions; us a matrix at the median of {rounds} rounds in alternation, and T multiply-adds a second", kq.name());
    let mut piece = vec![0f64; 1 + made_shapes.len()];
    for (seed, &(name, rows, cols, runs)) in PRODUCTS.iter().enumerate().filter(|(_, p)| all || p.1 == 12352) {
        let (blocks, big) = (cols / 32, rows * cols / 256);
        let mut r = Rng::new(77 + seed as u64);
        let n = kq.block_bytes();
        let mut file: Vec<u8> = (0..big * n).map(|_| (r.next() >> 56) as u8).collect();
        for block in file.chunks_exact_mut(n) {
            let mut sane = || (0x2000u16 | (r.next() >> 54) as u16 & 0x3ff).to_le_bytes();
            match kq {
                Kq::Q4k | Kq::Q5k => {
                    let (d, dmin) = (sane(), sane());
                    block[..2].copy_from_slice(&d);
                    block[2..4].copy_from_slice(&dmin);
                }
                Kq::Q6k => block[208..210].copy_from_slice(&sane()),
                Kq::Iq4xs => block[..2].copy_from_slice(&sane()),
                _ => unreachable!("the matrix units have codes for the four packings above"),
            }
        }
        let mut packed = vec![0u8; kk::vram_bytes(kq, rows, cols)];
        kk::pack(kq, &file, &mut packed);
        let mut xs = vec![0f32; count * cols];
        for p in 0..count {
            let spread = (2f32).powf(r.unit() * 12.0 - 6.0);
            for v in xs[p * cols..(p + 1) * cols].iter_mut() {
                let big = if r.next().is_multiple_of(64) { 30.0 } else { 1.0 };
                *v = (r.unit() * 2.0 - 1.0) * spread * big;
            }
        }
        let xbytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (w, x, y) = (gpu.weights(&packed), gpu.weights(&xbytes), gpu.storage((count * rows * 4) as u64));
        let by = mma::Rows::Run { row: rows as u32, at: 0 };
        let engine = gpu.spirv_kernel(&mma::product(rows as u32, blocks as u32, mma::SHAPE, codes, by, false), &[true, false, false, false]);
        let engine_bind = gpu.bind(&engine, &[&params, &w, &x, &y]);
        let g = mma::SHAPE.grid(rows, count);
        let engine_grid = (g[0], g[1], g[2]);
        let want = read_back(&gpu, &[(&engine, &engine_bind, engine_grid)], &y, count * rows);
        let made_buf = gpu.storage((count * blocks * mma::RECORD as usize * 16) as u64);
        let limbs = gpu.spirv_kernel(&mma::limbs(blocks as u32, mins), &[true, false, false]);
        let limbs_bind = gpu.bind(&limbs, &[&params, &x, &made_buf]);
        let (rows_a_group, groups_y) = mma::limbs_grid(blocks);
        let limbs_grid = (count.div_ceil(rows_a_group) as u32, groups_y, 1);
        let made: Vec<wgpu::ComputePipeline> = made_shapes.iter().map(|&sh| gpu.spirv_kernel(&mma::product(rows as u32, blocks as u32, sh, codes, by, true), &[true, false, false, false])).collect();
        let made_binds: Vec<wgpu::BindGroup> = made.iter().map(|kn| gpu.bind(kn, &[&params, &w, &made_buf, &y])).collect();
        let made_grids: Vec<(u32, u32, u32)> = made_shapes.iter().map(|sh| sh.grid(rows, count)).map(|g| (g[0], g[1], g[2])).collect();
        let same: Vec<usize> = (0..made.len())
            .map(|m| {
                let got = read_back(&gpu, &[(&limbs, &limbs_bind, limbs_grid), (&made[m], &made_binds[m], made_grids[m])], &y, count * rows);
                (0..count * rows).filter(|&o| got[o] == want[o]).count()
            })
            .collect();
        let nan = want.iter().filter(|&&v| f32::from_bits(v).is_nan()).count();
        let job = |enc: &mut wgpu::CommandEncoder, i: usize| match i {
            0 => pass(enc, &[(&engine, &engine_bind, engine_grid)]),
            _ if i <= made.len() => pass(enc, &[(&limbs, &limbs_bind, limbs_grid), (&made[i - 1], &made_binds[i - 1], made_grids[i - 1])]),
            _ => pass(enc, &[(&limbs, &limbs_bind, limbs_grid)]),
        };
        let t = alternation(&gpu, stamps, rounds, made.len() + 2, job, job);
        let us: Vec<f64> = t.iter().map(|(m, _)| m * 1e6).collect();
        let macs = (rows * cols * count) as f64;
        println!("  {name}, {rows} x {cols}, {runs} a piece ({nan} outputs NaN):");
        println!("    the engine's kernel {:?}: {:.0} us ({:.2} T)", mma::SHAPE, us[0], macs / us[0] / 1e6);
        piece[0] += runs as f64 * us[0];
        for (m, sh) in made_shapes.iter().enumerate() {
            println!("    the limbs made ahead ({:.0} us), then {sh:?} copying them in: {:.0} us ({:.2} T) in all; the engine's bits at {} of {} outputs", us[1 + made.len()], us[1 + m], macs / us[1 + m] / 1e6, same[m], count * rows);
            piece[1 + m] += runs as f64 * us[1 + m];
        }
    }
    if all {
        let parts: Vec<String> = piece.iter().map(|t| format!("{:.1}", t / 1e3)).collect();
        println!("the piece's products in {}, ms (the engine's kernel, then the limbs made ahead by shape): {}", kq.name(), parts.join("; "));
    }
}

/// kbench mma short [ROWS] [COLS] [ROUNDS]: a short run's Q8_0 product (12,352 rows of 2,048 unless given)
/// for 1, 2, 4 and 8 positions: the engine's kernel of each length as qwen4.rs `product` makes it and the
/// engine dispatches it (qwen4_kernels::q8 of 1, 2 and 4 positions a workgroup, a row a workgroup; 8 by
/// the kernel of 4 twice) against the matrix units' (mma::q8, 32 positions a workgroup), each read cold
/// (256 MB cleared before it, more than the card's cache), us at the median of ROUNDS rounds in
/// alternation; and whether the matrix units give a position the same bits whatever the run.
pub fn short(rows: usize, cols: usize, rounds: usize) {
    use crate::kq::{alternation, pass};
    use crate::model::Rng;
    use keyhole_engine::qwen4_kernels as k;
    use wgpu::BufferUsages;
    let gpu = Gpu::new().expect("a GPU");
    assert!(gpu.mma && mma::way().units == mma::AMD, "AMD's matrix units are not enabled on this device (kbench mma exact, read and shapes take other units)");
    let stamps = gpu.stamps(2);
    let blocks = cols / 32;
    let mut r = Rng::new(7);
    let quants: Vec<i8> = (0..rows * cols).map(|_| (r.next() >> 56) as u8 as i8).collect();
    let scales: Vec<u16> = (0..rows * blocks).map(|_| 0x2000 | (r.next() >> 54) as u16 & 0x3ff).collect();
    let mut wbytes: Vec<u8> = quants.iter().map(|&q| q as u8).collect();
    wbytes.extend(scales.iter().flat_map(|s| s.to_le_bytes()));
    let xs: Vec<u8> = (0..8 * cols).flat_map(|_| ((r.unit() * 2.0 - 1.0) as f32).to_le_bytes()).collect();
    let (w, x, y) = (gpu.weights(&wbytes), gpu.weights(&xs), gpu.storage((8 * rows * 4) as u64));
    let big = gpu.storage(256 << 20);
    let constants = [("ROWS", rows as f64), ("BLOCKS", blocks as f64)];
    let mine: Vec<wgpu::ComputePipeline> = [1, 2, 4].iter().map(|&t| gpu.kernel(&k::q8(1, t), &constants)).collect();
    let sh = mma::Shape { rt: 64, pt: 32, tr: 2, tp: 1 };
    let unit = gpu.spirv_kernel(&mma::q8(rows as u32, blocks as u32, sh), &[true, false, false, false]);
    let lines = rows.div_ceil(256) as u32;
    println!("{rows} x {cols} in Q8_0, read cold; us at the median of {rounds} rounds in alternation");
    let mut first = vec![];
    for n in [1usize, 2, 4, 8] {
        let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&params, 0, &k::pos(0, n));
        let (kernel, groups) = match n {
            1 => (&mine[0], (1, 256, lines)),
            2 => (&mine[1], (1, 256, lines)),
            4 => (&mine[2], (1, 256, lines)),
            _ => (&mine[2], (2, 256, lines)),
        };
        let bind = gpu.bind(kernel, &[&params, &w, &x, &y]);
        let ubind = gpu.bind(&unit, &[&params, &w, &x, &y]);
        let g = sh.grid(rows, n);
        let ugroups = (g[0], g[1], g[2]);
        let got = read_back(&gpu, &[(&unit, &ubind, ugroups)], &y, n * rows);
        if n == 1 {
            first = got[..rows].to_vec();
        }
        let same = got[..rows] == first[..];
        let t = alternation(&gpu, stamps, rounds, 2, |enc, _| enc.clear_buffer(&big, 0, None), |enc, i| match i {
            0 => pass(enc, &[(kernel, &bind, groups)]),
            _ => pass(enc, &[(&unit, &ubind, ugroups)]),
        });
        println!("  {n} positions: the engine's kernel {:.0} us, the matrix units {:.0} us; the first position's bits as in a run of 1: {}", t[0].0 * 1e6, t[1].0 * 1e6, if same { "yes" } else { "NO" });
    }
}

pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let v = match exp {
        0 => man as f32 * (2f32).powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + man as f32 / 1024.0) * (2f32).powi(e as i32 - 15),
    };
    if sign == 1 { -v } else { v }
}

/// kbench mma rate [ROUNDS] [CHAINS]: the matrix units' rate on this device (keyhole_engine::mma::rate),
/// int8 into int32 and f16 into f32: 2,048 workgroups of four subgroups, each ROUNDS rounds of
/// CHAINS independent products of 16 x 16 x 16; T multiply-adds a second and clocks a product a
/// subgroup at 2.245 GHz on 160 SIMDs.
pub fn rate(rounds: usize, chains: usize) {
    use crate::kq::{alternation, pass};
    let gpu = Gpu::new().expect("a GPU");
    assert!(gpu.mma && mma::way().units == mma::AMD, "AMD's matrix units are not enabled on this device (kbench mma exact, read and shapes take other units)");
    let stamps = gpu.stamps(2);
    let out = gpu.storage(2048 * 256 * 4);
    let kernels: Vec<wgpu::ComputePipeline> = [false, true].iter().map(|&half| gpu.spirv_kernel(&mma::rate(rounds as u32, chains as u32, half), &[false])).collect();
    let binds: Vec<wgpu::BindGroup> = kernels.iter().map(|kn| gpu.bind(kn, &[&out])).collect();
    let t = alternation(&gpu, stamps, 3, 2, |enc, i| pass(enc, &[(&kernels[i], &binds[i], (2048, 1, 1))]), |enc, i| pass(enc, &[(&kernels[i], &binds[i], (2048, 1, 1))]));
    for (i, name) in ["int8 into int32", "f16 into f32"].iter().enumerate() {
        let products = 2048.0 * 4.0 * rounds as f64 * chains as f64;
        let macs = products * 4096.0;
        let clocks = t[i].0 * 2.245e9 * 160.0 / products;
        println!("{name}: {:.3} ms, {:.1} T multiply-adds a second, {:.1} clocks a product a SIMD", t[i].0 * 1e3, macs / t[i].0 / 1e12, clocks);
    }
}

/// kbench mma mix [ROUNDS]: whether the vector unit's other instructions add to the matrix units' time on this card
/// (`mma::rate_mix`): 8 chains of int8 products of 16 x 16 x 16 a subgroup, 100 rounds, in 2,048 workgroups of 256
/// threads, with 0 to 8 other instructions of each kind a product: in every subgroup in turn, split between the
/// workgroups (even ones the products, odd ones the rest), and the rest alone. Clocks a product on a SIMD at 2,245 MHz.
pub fn mix(rounds: usize) {
    use crate::kq::{alternation, pass};
    let gpu = Gpu::new().expect("a GPU");
    assert!(gpu.mma && mma::way().units == mma::AMD, "AMD's matrix units are not enabled on this device");
    let stamps = gpu.stamps(2);
    let out = gpu.storage(2048 * 256 * 4);
    let (r, chains) = (100u32, 8u32);
    let mut configs = vec![(0u32, 0u32, 0u32)];
    let extras: Vec<u32> = std::env::var("KBENCH_MIX").ok().map_or(vec![1, 2, 4, 8], |v| v.split(',').map(|n| n.parse().expect("numbers by commas")).collect());
    let kinds_asked: Vec<u32> = std::env::var("KBENCH_MIX_KINDS").ok().map_or(vec![0, 1, 2, 3], |v| v.split(',').map(|n| n.parse().expect("numbers by commas")).collect());
    for &kind in &kinds_asked {
        for &extra in &extras {
            for mode in 0..3u32 {
                configs.push((kind, extra, mode));
            }
        }
    }
    let kernels: Vec<wgpu::ComputePipeline> = configs.iter().map(|&(k, e, m)| gpu.spirv_kernel(&mma::rate_mix(r, chains, e, k, m), &[false])).collect();
    let binds: Vec<wgpu::BindGroup> = kernels.iter().map(|kn| gpu.bind(kn, &[&out])).collect();
    let t = alternation(&gpu, stamps, rounds, kernels.len(), |enc, i| pass(enc, &[(&kernels[i], &binds[i], (2048, 1, 1))]), |enc, i| pass(enc, &[(&kernels[i], &binds[i], (2048, 1, 1))]));
    let products = 2048.0 * 4.0 * r as f64 * chains as f64;
    let kinds = ["fma f32", "shift-add u32", "cvt i32 to f32", "mul f32", "shl, shr, xor u32 (3)", "add u32"];
    let modes = ["both in each subgroup", "split by workgroup", "the rest alone"];
    for (c, &(kind, extra, mode)) in configs.iter().enumerate() {
        let clocks = t[c].0 * 2.245e9 * 160.0 / products;
        let what = if extra == 0 { "the products alone".to_string() } else { format!("{} a product of {}, {}", extra, kinds[kind as usize], modes[mode as usize]) };
        println!("{what:<60} {:>8.3} ms {:>7.1} clocks a product slot a SIMD", t[c].0 * 1e3, clocks);
    }
}

/// kbench mma isa [SHAPE] [WAY] [CODES]: the machine code of the long piece's product on the matrix
/// units (12,352 rows of 2,048) as the driver compiles it, through VK_AMD_shader_info on a device of
/// its own with the cooperative matrices enabled: the disassembly on stdout, its registers on stderr.
/// SHAPE: rt,pt,tr,tp (the engine's unless given or `-`); WAY: `made` for the product that copies
/// limbs made ahead in, `limbs` for the kernel that makes them (mma::limbs); CODES: Q8 unless given
/// (Iq4, Iq4xs, Q4k, Q5k, Q6k).
pub fn isa(shape: Option<&str>, way: Option<&str>, codes: Option<&str>) {
    use ash::vk;
    let sh = shape.filter(|s| *s != "-").map_or(mma::SHAPE, |s| {
        let v: Vec<u32> = s.split(',').map(|n| n.parse().expect("a number")).collect();
        mma::Shape { rt: v[0], pt: v[1], tr: v[2], tp: v[3] }
    });
    let codes = match codes.unwrap_or("Q8") {
        "Iq4" => mma::Codes::Iq4,
        "Iq4xs" => mma::Codes::Iq4xs,
        "Q4k" => mma::Codes::Q4k,
        "Q5k" => mma::Codes::Q5k,
        "Q6k" => mma::Codes::Q6k,
        _ => mma::Codes::Q8,
    };
    let mins = matches!(codes, mma::Codes::Q4k | mma::Codes::Q5k);
    // KBENCH_ROWS: the product's rows for the placed kernels (12,352 unless given).
    let rows: u32 = std::env::var("KBENCH_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(12352);
    let words = match way {
        Some("limbs") => mma::limbs(64, mins),
        Some("placed") => mma::placed::product(rows, 64, sh, codes, rows, 0, true),
        Some("placed1") => mma::placed::product(rows, 64, sh, codes, rows, 0, false),
        _ => mma::product(12352, 64, sh, codes, mma::Rows::Run { row: 12352, at: 0 }, way == Some("made")),
    };
    let limbs = way == Some("limbs");
    // Safety: plain Vulkan calls on objects made here and used in order; nothing is freed while in use.
    unsafe {
        let entry = ash::Entry::load().expect("Vulkan");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).expect("an instance");
        let physical = instance.enumerate_physical_devices().expect("devices").into_iter().find(|&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).expect("a discrete GPU");
        let extensions = [ash::amd::shader_info::NAME.as_ptr(), ash::khr::cooperative_matrix::NAME.as_ptr()];
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities)];
        let mut matrices = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().shader_float16(true).shader_int8(true);
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions).push_next(&mut matrices).push_next(&mut v12);
        let device = instance.create_device(physical, &info, None).expect("a device with VK_AMD_shader_info and cooperative matrices");
        let shader = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).expect("a shader module");
        let kinds = [vk::DescriptorType::UNIFORM_BUFFER, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER];
        let kinds = &kinds[..if limbs { 3 } else { 4 }];
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = kinds.iter().enumerate().map(|(b, &k)| vk::DescriptorSetLayoutBinding::default().binding(b as u32).descriptor_type(k).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
        let sets = [device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).expect("a set's layout")];
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None).expect("a pipeline's layout");
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
        let pipeline = device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).expect("a pipeline")[0];
        let amd = ash::amd::shader_info::Device::new(&instance, &device);
        let text = amd.get_shader_info_disassembly(pipeline, vk::ShaderStageFlags::COMPUTE).expect("the disassembly");
        println!("{}", String::from_utf8_lossy(&text).trim_end_matches('\0'));
        let s = amd.get_shader_info_statistics(pipeline, vk::ShaderStageFlags::COMPUTE).expect("the statistics");
        let r = s.resource_usage;
        eprintln!("{sh:?}: {} VGPRs, {} SGPRs, {} bytes of workgroup memory, {} of scratch a thread", r.num_used_vgprs, r.num_used_sgprs, r.lds_usage_size_in_bytes, r.scratch_mem_usage_in_bytes);
    }
}

/// kbench mma wide: how fast the card's matrix units multiply int8 into int32 at the size they offer, an inner
/// size of 32 (or of 16), which the engine's own kernels do not use: T multiply-adds a second. In a process of its
/// own, so that a driver that cannot take the kernel ends that one and not this, which says so.
pub fn wide() {
    let child = std::env::current_exe().and_then(|exe| std::process::Command::new(exe).args(["mma", "wide-alone"]).output());
    match child {
        Err(e) => println!("int8 on the matrix units: not measured, the probe did not start: {e}"),
        Ok(out) => {
            print!("{}", String::from_utf8_lossy(&out.stdout));
            if !out.status.success() {
                let said = String::from_utf8_lossy(&out.stderr);
                println!("int8 on the matrix units: not measured, the probe ended with {}{}", out.status, said.lines().next().map_or(String::new(), |l| format!(": {l}")));
            }
        }
    }
}

/// `wide`'s probe, in this process.
pub fn wide_alone() {
    if let Err(why) = int8_rate() {
        println!("int8 on the matrix units: not measured: {why}");
    }
}

fn int8_rate() -> Result<(), String> {
    use ash::vk;
    const GROUPS: u32 = 1024;
    const CHAINS: u32 = 8;
    let failed = |what: &'static str| move |e: vk::Result| format!("{what}: {e}");
    // Safety: plain Vulkan calls on objects made here and used in order; nothing is freed while in use, and the
    // process ends after them.
    unsafe {
        let entry = ash::Entry::load().map_err(|e| e.to_string())?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(failed("an instance"))?;
        let physical = instance.enumerate_physical_devices().map_err(failed("the devices"))?.into_iter().find(|&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).ok_or("no discrete GPU")?;
        let names = instance.enumerate_device_extension_properties(physical).map_err(failed("the extensions"))?;
        if !names.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::cooperative_matrix::NAME)) {
            return Err("the driver has no VK_KHR_cooperative_matrix".into());
        }
        let units = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
        let offered = units.get_physical_device_cooperative_matrix_properties(physical).map_err(failed("the units' sizes"))?;
        let takes = |inner: u32| {
            offered.iter().any(|p| {
                (p.m_size, p.n_size, p.k_size) == (16, 16, inner)
                    && (p.a_type, p.b_type) == (vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT8)
                    && (p.c_type, p.result_type) == (vk::ComponentTypeKHR::SINT32, vk::ComponentTypeKHR::SINT32)
                    && p.scope == vk::ScopeKHR::SUBGROUP
            })
        };
        let inner = [32, 16].into_iter().find(|&k| takes(k)).ok_or("the units offer no int8 product of 16 x 16 x 32 or 16 x 16 x 16 into int32")?;
        let (mut matrices, mut v12) = (vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default(), vk::PhysicalDeviceVulkan12Features::default());
        instance.get_physical_device_features2(physical, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut matrices).push_next(&mut v12));
        if matrices.cooperative_matrix == 0 || v12.shader_int8 == 0 || v12.vulkan_memory_model == 0 {
            return Err("the driver leaves out cooperative matrices, 8-bit integers in kernels or Vulkan's memory model".into());
        }
        let mut threads = vk::PhysicalDeviceSubgroupProperties::default();
        instance.get_physical_device_properties2(physical, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut threads));
        let subgroups = 256 / threads.subgroup_size;
        let family = instance.get_physical_device_queue_family_properties(physical).iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && f.timestamp_valid_bits > 0).ok_or("no queue that computes and tells the time")? as u32;
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
        let extensions = [ash::khr::cooperative_matrix::NAME.as_ptr()];
        let mut matrices = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().shader_int8(true).vulkan_memory_model(true);
        let device = instance.create_device(physical, &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions).push_next(&mut matrices).push_next(&mut v12), None).map_err(failed("a device with the units"))?;
        let queue = device.get_device_queue(family, 0);
        // A buffer in RAM for the words it writes: 256, or 256 a subgroup of a workgroup (`mma::rate_int8_whole`).
        let buffer = device.create_buffer(&vk::BufferCreateInfo::default().size(65536).usage(vk::BufferUsageFlags::STORAGE_BUFFER), None).map_err(failed("a buffer"))?;
        let needs = device.get_buffer_memory_requirements(buffer);
        let kinds = instance.get_physical_device_memory_properties(physical);
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let kind = (0..kinds.memory_type_count).find(|&t| needs.memory_type_bits & (1 << t) != 0 && kinds.memory_types[t as usize].property_flags.contains(wanted)).ok_or("no memory both sides see")?;
        let memory = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(needs.size).memory_type_index(kind), None).map_err(failed("its memory"))?;
        device.bind_buffer_memory(buffer, memory, 0).map_err(failed("its memory"))?;
        let words = device.map_memory(memory, 0, 65536, vk::MemoryMapFlags::empty()).map_err(failed("its memory"))? as *const u32;
        let binding = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let sets = [device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None).map_err(failed("a set's layout"))?];
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None).map_err(failed("a pipeline's layout"))?;
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1)];
        let pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(failed("a set"))?;
        let set = device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sets)).map_err(failed("a set"))?[0];
        let whole = [vk::DescriptorBufferInfo::default().buffer(buffer).range(vk::WHOLE_SIZE)];
        device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&whole)], &[]);
        let commands = device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None).map_err(failed("commands"))?;
        let stamps = device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).map_err(failed("the clock"))?;
        let period = instance.get_physical_device_properties(physical).limits.timestamp_period as f64;
        // The kernels side by side (`Way`): as before, every chain the same product and a component of each kept; chains of a
        // B each, a component kept (mma::rate_int8_apart); chains of a B each, every component kept, and A and B loaded anew
        // each round from places that vary with it, every component kept (mma::rate_int8_whole).
        #[derive(Clone, Copy, PartialEq)]
        enum Way {
            Alike,
            Apart,
            Whole,
            Fresh,
        }
        let run = |rounds: u32, way: Way| -> Result<f64, String> {
            let code = match way {
                Way::Alike => mma::rate_int8(rounds, CHAINS, inner),
                Way::Apart => mma::rate_int8_apart(rounds, CHAINS, inner),
                Way::Whole => mma::rate_int8_whole(rounds, CHAINS, inner, false),
                Way::Fresh => mma::rate_int8_whole(rounds, CHAINS, inner, true),
            };
            let module = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(failed("the kernel's module"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let pipeline = device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|e| format!("the kernel: {}", e.1))?[0];
            let one = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(commands).command_buffer_count(1)).map_err(failed("commands"))?[0];
            device.begin_command_buffer(one, &vk::CommandBufferBeginInfo::default()).map_err(failed("commands"))?;
            device.cmd_reset_query_pool(one, stamps, 0, 2);
            device.cmd_bind_pipeline(one, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(one, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            device.cmd_write_timestamp(one, vk::PipelineStageFlags::BOTTOM_OF_PIPE, stamps, 0);
            device.cmd_dispatch(one, GROUPS, 1, 1);
            device.cmd_write_timestamp(one, vk::PipelineStageFlags::BOTTOM_OF_PIPE, stamps, 1);
            device.end_command_buffer(one).map_err(failed("commands"))?;
            let done = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(failed("a fence"))?;
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[one])], done).map_err(failed("the run"))?;
            device.wait_for_fences(&[done], true, 10_000_000_000).map_err(failed("the run's end"))?;
            let mut at = [0u64; 2];
            device.get_query_pool_results(stamps, 0, &mut at, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(failed("the clock"))?;
            // Every word: what each kernel's sums must be (`FRESH`'s regions hold (v % 4) + 1).
            let value = |v: u32| (v % 4 + 1) as u64;
            let fresh: u64 = (0..rounds as u64).map(|r| (0..CHAINS as u64).map(|k| value((r % mma::FRESH as u64) as u32) * value(((r + k + 1) % mma::FRESH as u64) as u32)).sum::<u64>()).sum::<u64>() * inner as u64;
            let (want, count) = match way {
                Way::Alike => (rounds * CHAINS * inner, 256),
                Way::Apart => (rounds * inner * CHAINS * (CHAINS + 1) / 2, 256),
                Way::Whole => (rounds * inner * CHAINS * (CHAINS + 1) / 2, 256 * subgroups as usize),
                Way::Fresh => (fresh as u32, 256 * subgroups as usize),
            };
            let wrong = (0..count).filter(|&i| words.add(i).read_volatile() != want).count();
            if wrong > 0 {
                return Err(format!("{wrong} of {count} sums are wrong: {} for {want}", (0..count).map(|i| words.add(i).read_volatile()).find(|&w| w != want).expect("one")));
            }
            Ok((at[1] - at[0]) as f64 * period / 1e9)
        };
        // As many rounds as some 50 ms take, found by a short run, then the best of five, for each kernel.
        for (way, how) in [(Way::Alike, "8 chains alike, a component of each kept (as before)"), (Way::Apart, "8 chains of a B each, a component of each kept"), (Way::Whole, "8 chains of a B each, every component kept"), (Way::Fresh, "A and B loaded anew each round, every component kept")] {
            let short = run(100, way)?;
            let rounds = (100.0 * 0.05 / short.max(1e-6)).clamp(100.0, 50_000.0) as u32;
            let mut best = f64::MAX;
            for _ in 0..5 {
                best = best.min(run(rounds, way)?);
            }
            let products = GROUPS as f64 * subgroups as f64 * rounds as f64 * CHAINS as f64;
            println!("int8 x int8 into int32 on the matrix units, 16 x 16 x {inner}, subgroups of {}, {how}: {:.1} T multiply-adds a second ({:.1} ms, every sum right)", threads.subgroup_size, products * (256 * inner) as f64 / best / 1e12, best * 1e3);
        }
        Ok(())
    }
}
