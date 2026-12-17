//! kbench's side of Qwen3.8-Flash-Next's reading of a prompt (results/qwen-kernels.md, the seventh
//! pass): a piece's dense products in the file's shapes and formats (Q8_0, the 4-bit file's
//! IQ4_NL, the routers' and the indexer's bf16), random weights in qwen4.rs's layouts, the batch
//! kernel as built against the same kernel with its halving spread over its threads
//! (`qwen4_kernels::spread`) and with its workgroups taken in blocks (`blocked`), each checked for
//! the step kernel's bits at every position of the piece. kq.rs's kqlong is the twin for the
//! K-quants.
//!
//!   kbench qlong [COUNT] [ROUNDS]    every product of a piece of COUNT positions (1,024: a batch's
//!                                    size) by candidate: us a matrix and T multiply-adds a second,
//!                                    and the piece's products in ms; then a layer's products in one
//!                                    pass, as built and each in its fastest form, the card warmed up
//!                                    by the same pass and after it idled 100 ms

use crate::kq::{alternation, pass, read_back};
use crate::model::{filled, Fill};
use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Format {
    Q8,
    Iq4,
    Bf16,
}

impl Format {
    fn source(self, r: usize, t: usize) -> String {
        match self {
            Format::Q8 => k::q8(r, t),
            Format::Iq4 => k::iq4(r, t),
            Format::Bf16 => k::bf16s(r, t),
        }
    }

    fn bytes(self, rows: usize, cols: usize) -> usize {
        match self {
            Format::Q8 => rows * cols / 32 * 34,
            Format::Iq4 => rows * cols / 32 * 18,
            Format::Bf16 => rows * cols * 2,
        }
    }

    /// PRODUCT's PERIOD, as qwen4.rs gives it: a Q8_0 row of `cols` is cols / 4 words, an IQ4_NL
    /// one cols / 8; a bf16 row walks from its start.
    fn period(self, cols: usize) -> usize {
        match self {
            Format::Q8 => k::period(cols / 4),
            Format::Iq4 => k::period(cols / 8),
            Format::Bf16 => 1,
        }
    }
}

/// The products of a piece's 48 layers (qwen4.rs `open`) in the 4-bit file's formats: name,
/// format, rows, columns, runs a piece (36 linear-attention layers, 12 attention layers, the
/// n-gram layer; the routers 48 and the next layer's guess 47). Not the output matrix: a piece
/// computes it for its last position alone.
const PRODUCTS: [(&str, Format, usize, usize, usize); 13] = [
    ("hc_attn_down", Format::Q8, 324, 10240, 48),
    ("hc_attn_up", Format::Q8, 10240, 320, 48),
    ("linear: q,k,v,z,b,a", Format::Q8, 16480, 2560, 36),
    ("linear: out", Format::Q8, 2560, 6144, 36),
    ("attention: q,k,v", Format::Q8, 13312, 2560, 12),
    ("attention: out", Format::Q8, 2560, 6144, 12),
    ("indexer: q,k", Format::Bf16, 640, 2560, 12),
    ("hc_ffn_down", Format::Iq4, 324, 10240, 48),
    ("hc_ffn_up", Format::Iq4, 10240, 320, 48),
    ("router, and the next layer's on h'", Format::Bf16, 513, 2560, 95),
    ("shared: gate, up", Format::Q8, 1280, 2560, 48),
    ("shared: down", Format::Q8, 2560, 640, 48),
    ("n-gram: key, value", Format::Iq4, 12800, 2560, 1),
];

/// The products of a linear-attention layer of a piece, in the order it runs them (indices into
/// PRODUCTS): its mixer's two, the token mixer's two, the second mixer's two, the router, the
/// shared expert's two, the next layer's router.
const LAYER: [usize; 10] = [0, 1, 2, 3, 7, 8, 9, 10, 11, 9];

type Make = Box<dyn Fn(String) -> String>;

/// The candidates: a name, and the batch kernel's text made from the product's (RB rows and TB
/// positions a workgroup).
fn candidates() -> Vec<(String, Make)> {
    let mut all: Vec<(String, Make)> = vec![("as built".into(), Box::new(|s| s)), ("spread".into(), Box::new(k::spread))];
    for (br, bp) in [(64, 16), (32, 16), (16, 16), (128, 8), (32, 32)] {
        all.push((format!("in blocks of {br}x{bp}"), Box::new(move |s| k::blocked(s, br, bp))));
    }
    for (br, bp) in [(64, 16), (32, 32), (16, 16)] {
        all.push((format!("spread, in blocks of {br}x{bp}"), Box::new(move |s| k::blocked(k::spread(s), br, bp))));
    }
    all
}

/// A product's buffers and its kernels by candidate.
struct One {
    kernels: Vec<ComputePipeline>,
    binds: Vec<BindGroup>,
    grid: (u32, u32, u32),
    _buffers: [Buffer; 3],
}

pub fn long(count: usize, rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
    let candidates = candidates();
    println!("a piece of {count} positions, each product's batch kernel: us at the median of {rounds} rounds in alternation (each the best of 3 runs, after the same work untimed) and T multiply-adds a second; every candidate checked for the step kernel's bits at every position");
    let (mut piece, mut fastest_piece) = (vec![0f64; candidates.len()], 0.0);
    let mut ones = vec![];
    let mut fastest = vec![];
    for (seed, &(name, format, rows, cols, runs)) in PRODUCTS.iter().enumerate() {
        let w = filled(&gpu, format.bytes(rows, cols), if format == Format::Bf16 { Fill::Bf16 } else { Fill::Quant }, 700 + seed as u64);
        let x = filled(&gpu, count * cols * 4, Fill::Floats(-1.0, 1.0), 800 + seed as u64);
        let y = gpu.storage((count * rows * 4) as u64);
        let period = format.period(cols);
        let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
        let step = gpu.kernel(&format.source(1, 1), &constants[..2]);
        let step_bind = gpu.bind(&step, &[&params, &w, &x, &y]);
        let want = read_back(&gpu, &[(&step, &step_bind, (count as u32, 256, rows.div_ceil(256) as u32))], &y, count * rows);
        assert!(want.iter().any(|&v| v != 0), "the step kernel wrote nothing");
        let kernels: Vec<ComputePipeline> = candidates.iter().map(|(_, make)| gpu.kernel(&make(format.source(k::RB, k::TB)), &constants)).collect();
        let binds: Vec<BindGroup> = kernels.iter().map(|kernel| gpu.bind(kernel, &[&params, &w, &x, &y])).collect();
        let grid = (count.div_ceil(k::TB) as u32, 256, k::tiles(rows, period).div_ceil(256) as u32);
        let same: Vec<bool> = (0..candidates.len()).map(|i| read_back(&gpu, &[(&kernels[i], &binds[i], grid)], &y, count * rows) == want).collect();
        let t = alternation(&gpu, stamps, rounds, candidates.len(), |enc, i| pass(enc, &[(&kernels[i], &binds[i], grid)]), |enc, i| pass(enc, &[(&kernels[i], &binds[i], grid)]));
        let us: Vec<f64> = t.iter().map(|(m, _)| m * 1e6).collect();
        let macs = (rows * cols * count) as f64;
        let best = (0..candidates.len()).filter(|&i| same[i]).min_by(|&a, &b| us[a].total_cmp(&us[b])).unwrap_or(0);
        let parts: Vec<String> = candidates.iter().zip(&us).zip(&same).map(|(((n, _), u), s)| format!("{n} {u:.0} ({:.2}){}", macs / u / 1e6, if *s { "" } else { " NOT THE BITS" })).collect();
        println!("  {name}, {format:?} {rows} x {cols}, {runs} a piece: {}; fastest {}", parts.join("; "), candidates[best].0);
        for i in 0..candidates.len() {
            piece[i] += runs as f64 * us[i];
        }
        fastest_piece += runs as f64 * us[best];
        fastest.push(best);
        ones.push(One { kernels, binds, grid, _buffers: [w, x, y] });
    }
    let parts: Vec<String> = candidates.iter().zip(&piece).map(|((n, _), u)| format!("{n} {:.1}", u / 1e3)).collect();
    println!("the piece's products, ms: {}; each matrix in its fastest {:.1}", parts.join("; "), fastest_piece / 1e3);

    // A linear-attention layer's products in one pass, as built and each in its fastest form:
    // after the same pass in the same submission, and alone after the card idled 100 ms.
    let layer = |enc: &mut wgpu::CommandEncoder, which: usize| {
        let steps: Vec<(&ComputePipeline, &BindGroup, (u32, u32, u32))> = LAYER.iter().map(|&p| {
            let i = if which == 0 { 0 } else { fastest[p] };
            (&ones[p].kernels[i], &ones[p].binds[i], ones[p].grid)
        }).collect();
        pass(enc, &steps);
    };
    let warm = alternation(&gpu, stamps, rounds, 2, layer, layer);
    let mut idle = [vec![], vec![]];
    for _ in 0..rounds {
        for (which, times) in idle.iter_mut().enumerate() {
            std::thread::sleep(std::time::Duration::from_millis(100));
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            gpu.stamp(&mut enc, stamps, 0, Some(2));
            layer(&mut enc, which);
            gpu.stamp(&mut enc, stamps, 1, None);
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(stamps, 2);
            times.push((at[1] - at[0]) as f64 / 1e9);
        }
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let [mut a, mut b] = idle;
    println!("a linear-attention layer's products in one pass, ms: as built {:.2} warm, {:.2} after 100 ms idle; each in its fastest form {:.2} warm, {:.2} after 100 ms idle", warm[0].0 * 1e3, median(&mut a) * 1e3, warm[1].0 * 1e3, median(&mut b) * 1e3);
}

/// The dense products of a piece of Qwen4-35B-A3B's 40 layers (docs/qwen4-35b.md section 2), all
/// Q8_0 in its 4-bit-experts file but for the routers (bf16): name, format, rows, columns, runs a
/// piece, as `engine timing` lists them.
const PRODUCTS_35B: [(&str, Format, usize, usize, usize); 9] = [
    ("hc_attn_down, hc_ffn_down", Format::Q8, 260, 8192, 80),
    ("hc_attn_up, hc_ffn_up", Format::Q8, 8192, 256, 80),
    ("linear: q,k,v,z,b,a", Format::Q8, 12352, 2048, 30),
    ("linear: out", Format::Q8, 2048, 4096, 30),
    ("attention: q,k,v", Format::Q8, 9216, 2048, 10),
    ("attention: out", Format::Q8, 2048, 4096, 10),
    ("shared: gate, up", Format::Q8, 1024, 2048, 40),
    ("shared: down", Format::Q8, 2048, 512, 40),
    ("router, and the next layer's on h'", Format::Bf16, 257, 2048, 79),
];

/// kbench qshapes [COUNT] [ROUNDS] [flash]: every dense product of a piece of COUNT positions at
/// Qwen4-35B-A3B's shapes (or with `flash` Flash-Next's, as `long`), its batch kernel as qwen4.rs
/// makes it (`qwen4_kernels::batch`: in blocks, its halving spread where the matrix is narrow)
/// from the product's source for R rows and T
/// positions a workgroup, by (R, T): us a matrix at the median of ROUNDS rounds in alternation, each
/// checked for the step kernel's bits at every position; then the piece's products in ms.
pub fn shapes(count: usize, rounds: usize, flash: bool) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
    let shapes = [(8, 8), (4, 8), (8, 4), (4, 4), (2, 8), (4, 16)];
    println!("a piece of {count} positions, each product's batch kernel by rows x positions a workgroup: us at the median of {rounds} rounds in alternation and T multiply-adds a second");
    let (mut piece, mut fastest_piece) = (vec![0f64; shapes.len()], 0.0);
    for (seed, &(name, format, rows, cols, runs)) in (if flash { &PRODUCTS[..] } else { &PRODUCTS_35B[..] }).iter().enumerate() {
        let w = filled(&gpu, format.bytes(rows, cols), if format == Format::Bf16 { Fill::Bf16 } else { Fill::Quant }, 700 + seed as u64);
        let x = filled(&gpu, count * cols * 4, Fill::Floats(-1.0, 1.0), 800 + seed as u64);
        let y = gpu.storage((count * rows * 4) as u64);
        let period = format.period(cols);
        let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
        let step = gpu.kernel(&format.source(1, 1), &constants[..2]);
        let step_bind = gpu.bind(&step, &[&params, &w, &x, &y]);
        let want = read_back(&gpu, &[(&step, &step_bind, (count as u32, 256, rows.div_ceil(256) as u32))], &y, count * rows);
        let kernels: Vec<ComputePipeline> = shapes.iter().map(|&(r, t)| gpu.kernel(&k::batch(format.source(r, t), rows, cols), &constants)).collect();
        let binds: Vec<BindGroup> = kernels.iter().map(|kernel| gpu.bind(kernel, &[&params, &w, &x, &y])).collect();
        let grids: Vec<(u32, u32, u32)> = shapes.iter().map(|&(r, t)| (count.div_ceil(t) as u32, 256, (period * rows.div_ceil(period).div_ceil(r)).div_ceil(256) as u32)).collect();
        let same: Vec<bool> = (0..shapes.len()).map(|i| read_back(&gpu, &[(&kernels[i], &binds[i], grids[i])], &y, count * rows) == want).collect();
        let t = alternation(&gpu, stamps, rounds, shapes.len(), |enc, i| pass(enc, &[(&kernels[i], &binds[i], grids[i])]), |enc, i| pass(enc, &[(&kernels[i], &binds[i], grids[i])]));
        let us: Vec<f64> = t.iter().map(|(m, _)| m * 1e6).collect();
        let macs = (rows * cols * count) as f64;
        let best = (0..shapes.len()).filter(|&i| same[i]).min_by(|&a, &b| us[a].total_cmp(&us[b])).unwrap_or(0);
        let parts: Vec<String> = shapes.iter().zip(&us).zip(&same).map(|((&(r, t), u), s)| format!("{r}x{t} {u:.0} ({:.2}){}", macs / u / 1e6, if *s { "" } else { " NOT THE BITS" })).collect();
        println!("  {name}, {format:?} {rows} x {cols}, {runs} a piece: {}", parts.join("; "));
        for i in 0..shapes.len() {
            piece[i] += runs as f64 * us[i];
        }
        fastest_piece += runs as f64 * us[best];
    }
    let parts: Vec<String> = shapes.iter().zip(&piece).map(|(&(r, t), u)| format!("{r}x{t} {:.1}", u / 1e3)).collect();
    println!("the piece's products, ms: {}; each matrix in its fastest {:.1}", parts.join("; "), fastest_piece / 1e3);
}

/// kbench qshort [ROUNDS]: the same products for a step and for runs of 2, 4 and 8 positions, by R rows
/// (PRODUCT's, PERIOD apart, each input read once for all of them) and T positions a workgroup: us a
/// matrix at the median of ROUNDS rounds in alternation over copies of it that fill 256 MB, each checked
/// for the step kernel's bits at every position; then the layers' products in ms.
pub fn short(rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    println!("a step's and short runs' products by rows x positions a workgroup: us a matrix at the median of {rounds} rounds in alternation, read cold");
    for (count, shapes) in [(1usize, vec![(1usize, 1usize), (2, 1), (4, 1), (8, 1), (16, 1)]), (2, vec![(1, 2), (2, 2), (4, 2), (8, 2)]), (4, vec![(1, 4), (2, 4), (4, 4), (8, 4)]), (8, vec![(1, 4), (2, 4), (4, 4), (8, 4), (1, 8), (2, 8), (4, 8)])] {
        let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
        let (mut all, mut fastest) = (vec![0f64; shapes.len()], 0.0);
        println!("a run of {count}: {}", shapes.iter().map(|(r, t)| format!("{r}x{t}")).collect::<Vec<_>>().join(", "));
        for (seed, &(name, format, rows, cols, runs)) in PRODUCTS_35B.iter().enumerate() {
            let size = format.bytes(rows, cols).next_multiple_of(4) as u64;
            let copies = (256u64 << 20).div_ceil(size) as usize;
            let one = filled(&gpu, size as usize, if format == Format::Bf16 { Fill::Bf16 } else { Fill::Quant }, 700 + seed as u64);
            let ws: Vec<Buffer> = (0..copies.min(64)).map(|_| gpu.storage(size)).collect();
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            ws.iter().for_each(|w| enc.copy_buffer_to_buffer(&one, 0, w, 0, size));
            gpu.queue.submit([enc.finish()]);
            let x = filled(&gpu, count * cols * 4, Fill::Floats(-1.0, 1.0), 800 + seed as u64);
            let y = gpu.storage((count * rows * 4) as u64);
            let period = format.period(cols);
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
            let step = gpu.kernel(&format.source(1, 1), &constants[..2]);
            let want = read_back(&gpu, &[(&step, &gpu.bind(&step, &[&params, &one, &x, &y]), (count as u32, 256, rows.div_ceil(256) as u32))], &y, count * rows);
            let kernels: Vec<ComputePipeline> = shapes.iter().map(|&(r, t)| gpu.kernel(&format.source(r, t), &constants)).collect();
            let binds: Vec<Vec<BindGroup>> = kernels.iter().map(|kernel| ws.iter().map(|w| gpu.bind(kernel, &[&params, w, &x, &y])).collect()).collect();
            let grids: Vec<(u32, u32, u32)> = shapes.iter().map(|&(r, t)| (count.div_ceil(t) as u32, 256, (period * rows.div_ceil(period).div_ceil(r)).div_ceil(256) as u32)).collect();
            let same: Vec<bool> = (0..shapes.len()).map(|i| read_back(&gpu, &[(&kernels[i], &binds[i][0], grids[i])], &y, count * rows) == want).collect();
            let run = |i: usize| binds[i].iter().map(|b| (&kernels[i], b, grids[i])).collect::<Vec<_>>();
            let t = alternation(&gpu, stamps, rounds, shapes.len(), |enc, i| pass(enc, &run(i)), |enc, i| pass(enc, &run(i)));
            let us: Vec<f64> = t.iter().map(|(m, _)| m * 1e6 / ws.len() as f64).collect();
            let best = (0..shapes.len()).filter(|&i| same[i]).min_by(|&a, &b| us[a].total_cmp(&us[b])).unwrap_or(0);
            println!("  {:<38} {:>6.2} MB, {runs:>2} a run: {}", format!("{name}, {rows} x {cols}"), size as f64 / 1e6, us.iter().zip(&same).map(|(u, s)| format!("{u:>7.1}{}", if *s { "" } else { " NOT THE BITS" })).collect::<Vec<_>>().join(" "));
            (0..shapes.len()).for_each(|i| all[i] += runs as f64 * us[i]);
            fastest += runs as f64 * us[best];
        }
        println!("  the layers' products, ms: {}; each matrix in its fastest {:.2}", shapes.iter().zip(&all).map(|((r, t), u)| format!("{r}x{t} {:.2}", u / 1e3)).collect::<Vec<_>>().join("; "), fastest / 1e3);
    }
}

/// kbench qforms [COUNT] [ROUNDS]: Qwen4-35B-A3B's dense Q8_0 products of a piece of COUNT
/// positions, the batch's kernel by its form (`qwen4_kernels::batch_form`): as built, with its
/// halving by pairs of threads (`trade`), and with it where a row has 512 weights or fewer
/// (`batch`'s choice); us a matrix at the median of ROUNDS rounds in alternation, each
/// form checked for the step kernel's bits at every position; then the piece's products in ms.
pub fn forms(count: usize, rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
    let forms = [("as built", false), ("by pairs", true), ("kept", false)];
    println!("a piece of {count} positions, each Q8_0 product's batch kernel by form: us at the median of {rounds} rounds in alternation and T multiply-adds a second");
    let mut piece = vec![0f64; forms.len()];
    for (seed, &(name, format, rows, cols, runs)) in PRODUCTS_35B.iter().enumerate().filter(|(_, p)| p.1 == Format::Q8) {
        let w = filled(&gpu, format.bytes(rows, cols), Fill::Quant, 700 + seed as u64);
        let x = filled(&gpu, count * cols * 4, Fill::Floats(-1.0, 1.0), 800 + seed as u64);
        let y = gpu.storage((count * rows * 4) as u64);
        let period = format.period(cols);
        let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
        let step = gpu.kernel(&format.source(1, 1), &constants[..2]);
        let step_bind = gpu.bind(&step, &[&params, &w, &x, &y]);
        let want = read_back(&gpu, &[(&step, &step_bind, (count as u32, 256, rows.div_ceil(256) as u32))], &y, count * rows);
        // "kept": `batch` as the engine makes it, its halving by pairs where a row has 512 weights or fewer.
        let kernels: Vec<ComputePipeline> = forms.iter().map(|&(f, by_pairs)| gpu.kernel(&k::batch_form(format.source(k::RB, k::TB), rows, cols, by_pairs || (f == "kept" && cols <= 512)), &constants)).collect();
        let binds: Vec<BindGroup> = kernels.iter().map(|kernel| gpu.bind(kernel, &[&params, &w, &x, &y])).collect();
        let grid = (count.div_ceil(k::TB) as u32, 256, k::tiles(rows, period).div_ceil(256) as u32);
        let same: Vec<bool> = (0..forms.len()).map(|i| read_back(&gpu, &[(&kernels[i], &binds[i], grid)], &y, count * rows) == want).collect();
        let t = alternation(&gpu, stamps, rounds, forms.len(), |enc, i| pass(enc, &[(&kernels[i], &binds[i], grid)]), |enc, i| pass(enc, &[(&kernels[i], &binds[i], grid)]));
        let us: Vec<f64> = t.iter().map(|(m, _)| m * 1e6).collect();
        let macs = (rows * cols * count) as f64;
        let parts: Vec<String> = forms.iter().zip(&us).zip(&same).map(|((f, u), s)| format!("{} {u:.0} ({:.2}){}", f.0, macs / u / 1e6, if *s { "" } else { " NOT THE BITS" })).collect();
        println!("  {name}, {rows} x {cols}, {runs} a piece: {}", parts.join("; "));
        for i in 0..forms.len() {
            piece[i] += runs as f64 * us[i];
        }
    }
    let parts: Vec<String> = forms.iter().zip(&piece).map(|(f, u)| format!("{} {:.1}", f.0, u / 1e3)).collect();
    println!("the piece's Q8_0 products, ms: {}", parts.join("; "));
}

/// A candidate of `many`: its name, rows and pairs a workgroup, its halving spread or not, its
/// workgroups in blocks of rows by columns or in the grid's order.
type Shape = (String, usize, usize, bool, Option<(usize, usize)>);

/// kbench qmany [COUNT] [ROUNDS] [EXPERTS]: a long piece's VRAM experts by expert
/// (qwen4_kernels::experts_many) at Qwen4-35B-A3B's shapes, its experts in IQ4_NL: COUNT positions
/// of 8 picks each at random among EXPERTS experts (136: about what VRAM holds of a layer when a
/// piece of 1,024 starts; their pairs some 60 an expert), random weights in the engine's layout
/// (an expert's gate, up and down one after the other); gate, up, the activation, down and the
/// sum in the engine's order, one round of all the pairs. Each candidate is the kernel with R rows
/// and T pairs a workgroup (a column: up to T of an expert's pairs), with its halving spread or
/// not, its workgroups in the grid's order or in blocks; each is checked for the positions' sums
/// against the kernel as built, and timed whole and kernel by kernel, ms at the median of ROUNDS
/// rounds in alternation (each the best of 3 runs).
pub fn many(count: usize, rounds: usize, experts: usize) {
    const D: usize = 2048;
    const FF: usize = 512;
    const USED: usize = 8;
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let matrix = FF * D / 32 * 18; // bytes of each of an expert's three matrices
    let w = filled(&gpu, experts * 3 * matrix, Fill::Quant, 900);
    let mut r = crate::model::Rng::new(17);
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
    // The pairs by expert, then by position, as `grouped` orders them.
    let (mut xrow, mut take, mut starts) = (vec![], vec![u32::MAX; count * USED], vec![]);
    for e in 0..experts as u32 {
        let start = xrow.len();
        for (t, p) in picks.iter().enumerate() {
            if let Some(j) = p.iter().position(|&q| q == e) {
                take[t * USED + j] = xrow.len() as u32;
                xrow.push(t as u32);
            }
        }
        starts.push((e, start, xrow.len()));
    }
    let pairs = xrow.len();
    let columns = |t: usize| {
        let mut c = vec![];
        for &(e, start, end) in &starts {
            for first in (start..end).step_by(t) {
                c.extend([e * (3 * matrix / 4) as u32, first as u32, (end - first).min(t) as u32, 0]);
            }
        }
        c
    };
    let mut picked = vec![0u32; count * 3 * USED];
    for t in 0..count {
        for j in 0..USED {
            picked[(3 * t + 1) * USED + j] = (0.05f32 + 0.1 * j as f32).to_bits();
        }
    }
    let words = |v: &[u32]| gpu.weights(&v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    let own: Vec<u32> = (0..pairs as u32).collect();
    let (xrow_b, own_b, take_b, picked_b) = (words(&xrow), words(&own), words(&take), words(&picked));
    let x = filled(&gpu, count * D * 4, Fill::Floats(-1.0, 1.0), 901);
    let (gate, up, out, mix) = (gpu.storage((pairs * FF * 4) as u64), gpu.storage((pairs * FF * 4) as u64), gpu.storage((pairs * D * 4) as u64), gpu.storage((count * D * 4) as u64));
    let (k_act, k_sum) = (gpu.kernel(&k::many_act(), &[("FF", FF as f64)]), gpu.kernel(&k::many_sum(), &[("D", D as f64), ("USED", USED as f64)]));
    let (b_act, b_sum) = (gpu.bind(&k_act, &[&gate, &up]), gpu.bind(&k_sum, &[&take_b, &picked_b, &out, &mix]));
    let mut candidates: Vec<Shape> = vec![("as built (8x8)".into(), 8, 8, false, None), ("8x8 spread".into(), 8, 8, true, None), ("8x8 in blocks of 64x16".into(), 8, 8, false, Some((64, 16)))];
    for (rr, tt, br, bp) in [(8, 8, 64, 16), (8, 8, 32, 16), (4, 16, 64, 16), (16, 4, 64, 16), (4, 8, 64, 16), (4, 8, 128, 16), (2, 8, 64, 16), (2, 8, 128, 16), (8, 4, 64, 16), (4, 4, 64, 16), (2, 4, 128, 16)] {
        candidates.push((format!("{rr}x{tt} spread, in blocks of {br}x{bp}"), rr, tt, true, Some((br, bp))));
    }
    let words_of = |cols: usize| cols / 8; // an IQ4_NL row's words
    let tiles = |rows: usize, cols: usize, rr: usize| {
        let period = k::period(words_of(cols));
        period * rows.div_ceil(period).div_ceil(rr)
    };
    struct Made {
        kernels: [ComputePipeline; 3],
        binds: [BindGroup; 3],
        grids: [(u32, u32, u32); 2],
        _columns: Buffer,
    }
    let made: Vec<Made> = candidates
        .iter()
        .map(|(_, rr, tt, spread, blocks)| {
            let source = k::experts_many_of(*rr, *tt, false);
            let source = if *spread { k::spread(source) } else { source };
            let source = match blocks {
                Some((br, bp)) => k::blocked(source, *br, *bp),
                None => source,
            };
            let make = |part: usize, rows: usize, cols: usize| gpu.kernel(&source, &[("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", k::period(words_of(cols)) as f64), ("PART", part as f64), ("MATRIX", (matrix / 4) as f64)]);
            let kernels = [make(0, FF, D), make(1, FF, D), make(2, D, FF)];
            let c = columns(*tt);
            let n = (c.len() / 4) as u32;
            let columns = words(&c);
            let binds = [gpu.bind(&kernels[0], &[&columns, &w, &x, &gate, &xrow_b]), gpu.bind(&kernels[1], &[&columns, &w, &x, &up, &xrow_b]), gpu.bind(&kernels[2], &[&columns, &w, &gate, &out, &own_b])];
            Made { kernels, binds, grids: [(n, tiles(FF, D, *rr) as u32, 1), (n, tiles(D, FF, *rr) as u32, 1)], _columns: columns }
        })
        .collect();
    let act = (&k_act, &b_act, ((FF / 64) as u32, pairs as u32, 1));
    let sum = (&k_sum, &b_sum, ((D / 64) as u32, count as u32, 1));
    let run = |c: usize| {
        let m = &made[c];
        vec![(&m.kernels[0], &m.binds[0], m.grids[0]), (&m.kernels[1], &m.binds[1], m.grids[0]), act, (&m.kernels[2], &m.binds[2], m.grids[1]), sum]
    };
    let sums = |c: usize| {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&mix, 0, None);
        pass(&mut enc, &run(c));
        let mut got = vec![0f32; count * D];
        gpu.finish(enc, &mix, &gpu.staging((count * D * 4) as u64), &mut got);
        got.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
    };
    let want = sums(0);
    let same: Vec<bool> = (0..candidates.len()).map(|c| sums(c) == want).collect();
    let n = candidates.len();
    let whole = alternation(&gpu, stamps, rounds, n, |enc, c| pass(enc, &run(c)), |enc, c| pass(enc, &run(c)));
    let part = |i: usize| alternation(&gpu, stamps, rounds, n, |enc, c| pass(enc, &run(c)), |enc, c| pass(enc, &run(c)[i..i + 1]));
    let (g, u, dn) = (part(0), part(1), part(3));
    let rest = alternation(&gpu, stamps, rounds, 1, |enc, _| pass(enc, &run(0)), |enc, _| pass(enc, &[act, sum]));
    let macs = (3 * pairs * FF * D) as f64;
    println!("a piece of {count} positions, 8 picks each among {experts} experts in VRAM: {pairs} pairs; the activation and the sum together {:.3} ms", rest[0].0 * 1e3);
    for (c, (name, ..)) in candidates.iter().enumerate() {
        println!("  {name}: {:.3} ms, {:.2} us a pair, {:.2} T multiply-adds a second; gate {:.3}, up {:.3}, down {:.3}{}", whole[c].0 * 1e3, whole[c].0 * 1e6 / pairs as f64, macs / whole[c].0 / 1e12, g[c].0 * 1e3, u[c].0 * 1e3, dn[c].0 * 1e3, if same[c] { "" } else { " NOT THE BITS" });
    }
}

/// kbench pages FILE [READS] [THREADS...]: how fast the drive gives the n-gram rows' kind of read
/// (qwen4/rows.rs): READS reads (32,768 unless given: a pair's rows) of one row of 136 bytes at a
/// random place of FILE, each the one or two whole pages around it, unbuffered. First as the
/// engine reads them, by THREADS threads (16, 64, 128 and 256 unless given) each with a handle of
/// its own and one read at a time; then by one thread through one overlapped handle and a
/// completion port, with as many reads in flight.
pub fn pages(file: &std::path::Path, reads: usize, threads: &[usize]) {
    use std::os::windows::fs::{FileExt, OpenOptionsExt};
    const PAGE: u64 = 4096;
    const ROW: u64 = 136;
    let len = std::fs::metadata(file).expect("the file").len();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut places = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let at = seed % (len / ROW - 1) * ROW;
        let first = at / PAGE * PAGE;
        (first, ((at + ROW).div_ceil(PAGE) * PAGE - first) as usize)
    };
    for &n in threads {
        let list: Vec<(u64, usize)> = (0..reads).map(|_| places()).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let t0 = std::time::Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..n {
                let handle = std::fs::OpenOptions::new().read(true).custom_flags(0x2000_0000).open(file).expect("the file, unbuffered");
                let (list, next) = (&list, &next);
                scope.spawn(move || {
                    let mut pages = vec![0u8; 3 * PAGE as usize];
                    let skew = pages.as_ptr() as usize % PAGE as usize;
                    let buffer = &mut pages[(PAGE as usize - skew) % PAGE as usize..][..2 * PAGE as usize];
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&(at, n)) = list.get(i) else { break };
                        handle.seek_read(&mut buffer[..n], at).expect("a read");
                    }
                });
            }
        });
        let s = t0.elapsed().as_secs_f64();
        println!("  {n} threads, a read each at a time: {reads} reads in {:.1} ms, {:.0} thousand a second", s * 1e3, reads as f64 / s / 1e3);
    }
    for &depth in threads {
        let list: Vec<(u64, usize)> = (0..reads).map(|_| places()).collect();
        let s = overlapped(file, &list, depth);
        println!("  one thread, {depth} reads in flight through a completion port: {reads} reads in {:.1} ms, {:.0} thousand a second", s * 1e3, reads as f64 / s / 1e3);
    }
}

/// The reads of `list` through one overlapped unbuffered handle and a completion port, `depth`
/// at a time; seconds.
fn overlapped(file: &std::path::Path, list: &[(u64, usize)], depth: usize) -> f64 {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: isize,
    }
    extern "system" {
        fn CreateIoCompletionPort(file: isize, port: isize, key: usize, threads: u32) -> isize;
        fn ReadFile(file: isize, buffer: *mut u8, bytes: u32, read: *mut u32, overlapped: *mut Overlapped) -> i32;
        fn GetQueuedCompletionStatus(port: isize, bytes: *mut u32, key: *mut usize, overlapped: *mut *mut Overlapped, ms: u32) -> i32;
        fn GetLastError() -> u32;
    }
    const PAGE: usize = 4096;
    let handle = std::fs::OpenOptions::new().read(true).custom_flags(0x2000_0000 | 0x4000_0000).open(file).expect("the file, overlapped");
    let raw = handle.as_raw_handle() as isize;
    // Safety: plain Win32 calls on a handle this function owns; every OVERLAPPED and buffer below
    // lives until its read has completed (the loop waits for every one before returning).
    unsafe {
        let port = CreateIoCompletionPort(raw, 0, 0, 1);
        assert!(port != 0, "a completion port");
        let mut memory = vec![0u8; (depth * 2 + 1) * PAGE];
        let skew = (PAGE - memory.as_ptr() as usize % PAGE) % PAGE;
        let base = memory.as_mut_ptr().add(skew);
        let mut slots: Vec<Overlapped> = (0..depth).map(|_| Overlapped { internal: 0, internal_high: 0, offset: 0, offset_high: 0, event: 0 }).collect();
        let first = slots.as_mut_ptr();
        let start = |slot: usize, (at, n): (u64, usize)| {
            let o = first.add(slot);
            *o = Overlapped { internal: 0, internal_high: 0, offset: at as u32, offset_high: (at >> 32) as u32, event: 0 };
            let ok = ReadFile(raw, base.add(slot * 2 * PAGE), n as u32, std::ptr::null_mut(), o);
            assert!(ok != 0 || GetLastError() == 997, "a read started");
        };
        let t0 = std::time::Instant::now();
        let mut next = 0;
        while next < depth.min(list.len()) {
            start(next, list[next]);
            next += 1;
        }
        let mut done = 0;
        while done < list.len() {
            let (mut bytes, mut key, mut o) = (0u32, 0usize, std::ptr::null_mut());
            let ok = GetQueuedCompletionStatus(port, &mut bytes, &mut key, &mut o, u32::MAX);
            assert!(ok != 0, "a read done");
            done += 1;
            if next < list.len() {
                start((o as usize - first as usize) / std::mem::size_of::<Overlapped>(), list[next]);
                next += 1;
            }
        }
        drop(slots);
        t0.elapsed().as_secs_f64()
    }
}

/// kbench qtiles MODEL: the CPU's product of an IQ4_NL expert for several vectors, as `kbench
/// kqcore` times it (a task of the engine's experts: 32 rows of layer 0's gate, 128 of its down;
/// in the core's cache; the best of 5 runs of 2,000 products on one core's first thread): the
/// kernel that passes over all of every vector for each row (8 vectors a decode), against the
/// columns in tiles for a group of rows, 4 vectors a decode, by rows a group and KB a tile. ns a
/// block and vector, and whether every result has the first kernel's bits.
pub fn tiles(path: &std::path::Path) {
    for (part, rows) in [("gate", 32), ("down", 128)] {
        tiles_of(path, part, rows);
    }
}

fn tiles_of(path: &std::path::Path, part: &str, rows: usize) {
    use keyhole_engine::gguf;
    use keyhole_engine::mxfp4::{Format, Tiles};
    use std::io::{Read, Seek, SeekFrom};
    const REPS: usize = 2000;
    let g = gguf::read(path).expect("the model file's header");
    let t = &g.tensors[&format!("blk.0.ffn_{part}_exps.weight")];
    assert!(t.typ == gguf::IQ4_NL, "IQ4_NL experts");
    let cols = t.dims[0] as usize;
    let mut w = vec![0u8; rows * cols / 32 * 18];
    let mut file = std::fs::File::open(path).expect("the model file");
    file.seek(SeekFrom::Start(t.offset)).expect("a seek");
    file.read_exact(&mut w).expect("a read");
    let fours = |group: usize, bytes: usize| Some(Tiles { group, bytes, per: 4, least: 1 });
    let plans: [Option<Tiles>; 4] = [None, fours(8, 8 << 10), fours(16, 8 << 10), fours(8, 16 << 10)];
    println!("IQ4_NL {part}, {rows} x {cols}: ns a block and vector (the first kernel; then 4 vectors a decode in tiles, by rows a group and KB a tile)");
    for n in [1, 2, 3, 4, 8, 11, 16] {
        let x = crate::cpu::floats(n * cols, 7);
        let xs: Vec<&[f32]> = x.chunks(cols).collect();
        let mut first = vec![];
        let parts: Vec<String> = plans
            .iter()
            .map(|&plan| {
                let mut y = vec![0f32; n * rows];
                let run = || {
                    crate::cpu::team(1, Some(&[0]), &|_| {
                        let mut y = vec![0f32; n * rows];
                        for _ in 0..REPS {
                            let mut ys: Vec<&mut [f32]> = y.chunks_mut(rows).collect();
                            Format::Iq4nl.gemv_many_by(&w, &xs, &mut ys, plan);
                        }
                        std::hint::black_box(&y);
                    })
                };
                let best = (0..5).map(|_| run()).fold(f64::MAX, f64::min);
                let mut ys: Vec<&mut [f32]> = y.chunks_mut(rows).collect();
                Format::Iq4nl.gemv_many_by(&w, &xs, &mut ys, plan);
                let bits: Vec<u32> = y.iter().map(|v| v.to_bits()).collect();
                let same = if plan.is_none() { first = bits; "" } else if bits == first { "" } else { " NOT THE BITS" };
                let ns = best * 1e9 / (REPS * n * rows * cols / 32) as f64;
                match plan {
                    None => format!("as built {ns:.3}"),
                    Some(p) => format!("{} rows {} KB {ns:.3}{same}", p.group, p.bytes >> 10),
                }
            })
            .collect();
        println!("  {n} vectors: {}", parts.join("; "));
    }
}
