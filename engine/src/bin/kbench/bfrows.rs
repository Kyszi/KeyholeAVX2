//! A batch's product of bf16 rows (the routers, the indexer's projections) in the read's shapes
//! (keyhole_engine::kquant_reads::product_bf16) against the batch's kernel as built:
//!
//!   kbench bfrows MODEL [ROUNDS] [SHAPE ...]   the router of the model's middle layer (its experts' rows and the shared
//!                                              expert's gate, 257 of 2,048 weights) and the indexer's two projections
//!                                              of its first attention layer (640 rows), each for a piece of 2,048
//!                                              positions (KBENCH_COUNT): the kernel as built, and the product in each
//!                                              SHAPE (a kquant_reads::Reads, "1x1x16g128"; with none given, a list of
//!                                              them). Every word is held against the kernel's as built, then all are
//!                                              timed in alternation: ms a piece (the median of ROUNDS rounds, and the
//!                                              best) and T fused multiply-adds a second.

use crate::isa::Teller;
use keyhole_engine::gguf;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::kquant_reads as kr;
use keyhole_engine::qwen4_kernels as k;
use keyhole_engine::search::bench::{self, Stamps};
use keyhole_engine::search::model::Model;
use std::path::Path;
use wgpu::{BufferUsages, CommandEncoder};

/// The shapes tried where none is given: a thread a row with its rows and positions, and some of Q8_0's.
const SHAPES: [&str; 14] = ["1x1x16g128", "1x1x16", "1x1x16g256", "1x2x8g128", "1x2x8", "1x1x32g128", "1x2x16g128", "1x4x4g128", "1x4x8g128", "1x1x8g128", "2x2x8g128", "4x2x8g128", "16x4x8g128", "8x4x8"];

/// The tensors `names` of the model one after another in bf16, as the engine holds them: one the file has in bf16 as it
/// is, one it has in f32 whose every weight is a bf16 value by its top halves (qwen4/open.rs `load_halved`); their rows
/// and their weights a row.
fn halved(model: &Model, names: &[String]) -> (Vec<u8>, usize, usize) {
    let (mut packed, mut rows, mut cols) = (vec![], 0, 0);
    for name in names {
        let t = &model.g.tensors[name];
        let mut file = std::fs::File::open(&t.file).expect("the model's file");
        let raw = model.g.bytes(&mut file, name, t.typ).unwrap_or_else(|e| panic!("{e}"));
        match t.typ {
            gguf::BF16 => packed.extend(raw),
            gguf::F32 => {
                assert!(raw.chunks_exact(4).all(|w| w[0] == 0 && w[1] == 0), "{name}: not every weight is a bf16 value");
                packed.extend(raw.chunks_exact(4).flat_map(|w| [w[2], w[3]]));
            }
            _ => panic!("{name}: in f32 or bf16"),
        }
        cols = t.dims[0] as usize;
        rows += t.dims.iter().skip(1).product::<u64>().max(1) as usize;
    }
    (packed, rows, cols)
}

/// kbench bfrows MODEL [ROUNDS] [SHAPE ...]: see the module's head.
pub fn bfrows(path: &Path, rounds: usize, asked: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let limits = gpu.device.limits();
    let teller = Teller::new();
    let model = Model::open(path).unwrap_or_else(|e| panic!("{e}"));
    let count: usize = std::env::var("KBENCH_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let wanted: Vec<kr::Reads> = match asked.is_empty() {
        true => SHAPES.iter().map(|s| s.parse().expect("a shape")).collect(),
        false => asked.iter().map(|s| s.parse().unwrap_or_else(|e| panic!("{e}"))).collect(),
    };
    let layer = model.layers() / 2;
    let attention = (0..model.layers()).find(|l| model.g.tensors.contains_key(&format!("blk.{l}.indexer.q_proj.weight")));
    let mut matrices = vec![("the router".to_string(), vec![format!("blk.{layer}.ffn_gate_inp.weight"), format!("blk.{layer}.ffn_gate_inp_shexp.weight")])];
    if let Some(l) = attention {
        matrices.push(("the indexer's projections".to_string(), vec![format!("blk.{l}.indexer.q_proj.weight"), format!("blk.{l}.indexer.k_proj.weight")]));
    }
    println!("{}: pieces of {count} positions on {}; {rounds} rounds in alternation, the median (the best)", path.file_name().unwrap().to_string_lossy(), gpu.name);
    let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
    let stamps = Stamps::new(&gpu, 2);
    for (what, names) in matrices {
        let (packed, rows, cols) = halved(&model, &names);
        let w = gpu.weights(&packed);
        let x = bench::input(&gpu, &bench::numbers(count * cols, 1.0, 91));
        let constants = vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", 1.0)];
        let shapes: Vec<kr::Reads> = wanted.iter().copied().filter(|s| s.fits_q8(cols) && !s.exponent && s.runs_on(&limits)).collect();
        let built = k::batch(k::bf16s(k::RB, k::TB), rows, cols);
        let sources: Vec<String> = shapes.iter().map(|&s| kr::product_bf16(cols, s)).collect();
        let mut parts: Vec<(&str, &[(&'static str, f64)])> = vec![(built.as_str(), constants.as_slice())];
        parts.extend(sources.iter().map(|s| (s.as_str(), constants.as_slice())));
        let pipes = bench::compiled(&gpu, &parts);
        let grids: Vec<bench::Grid> = std::iter::once((count.div_ceil(k::TB) as u32, 256, k::tiles(rows, 1).div_ceil(256) as u32)).chain(shapes.iter().map(|&s| kr::grid_q8(s, rows, 1, count))).collect();
        let ys: Vec<wgpu::Buffer> = pipes.iter().map(|_| gpu.storage((count * rows * 4) as u64)).collect();
        let binds: Vec<wgpu::BindGroup> = pipes.iter().zip(&ys).map(|(pipe, y)| gpu.bind(pipe, &[&pos, &w, &x, y])).collect();
        let words: Vec<Vec<u32>> = (0..pipes.len()).map(|i| bench::read_back(&gpu, &[(&pipes[i], &binds[i], grids[i])], &ys[i], count * rows)).collect();
        assert!(words[0].iter().any(|&v| v != 0), "the kernel as built wrote nothing");
        let work = |enc: &mut CommandEncoder, c: usize| bench::pass(enc, &[(&pipes[c], &binds[c], grids[c])]);
        let times = bench::alternation(&gpu, stamps.pool, rounds, pipes.len(), |enc, c| work(enc, c), |enc, c| work(enc, c));
        let rate = |s: f64| (rows * cols * count) as f64 / s / 1e12;
        println!("{what}, {rows} x {cols}:");
        println!("  {:<22} {:>7.3} ms ({:.3}), {:>5.2} T a second", "as built (4 x 8)", times[0].0 * 1e3, times[0].1 * 1e3, rate(times[0].0));
        for (i, s) in shapes.iter().enumerate() {
            let other = words[1 + i].iter().zip(&words[0]).filter(|(got, want)| got != want).count();
            let registers = teller.as_ref().and_then(|t| t.registers(&sources[i], &constants)).map_or(String::new(), |r| format!(", {r} registers"));
            let bits = if other == 0 { "every word as built".to_string() } else { format!("{other} of {} words OTHERS", count * rows) };
            println!("  {:<22} {:>7.3} ms ({:.3}), {:>5.2} T a second, {:.1}% of as built{registers}; {bits}", s.to_string(), times[1 + i].0 * 1e3, times[1 + i].1 * 1e3, rate(times[1 + i].0), 100.0 * times[1 + i].0 / times[0].0);
        }
    }
}
