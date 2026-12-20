//! A long piece's up product of a mixer and the mixer's output in one kernel (keyhole_engine::kquant_reads::mixer_up)
//! against the two kernels it stands for, on the model's own matrix:
//!
//!   kbench uplong MODEL [ROUNDS] [SHAPE ...]   hc_attn_up of the model's middle layer for a piece of 2,048 positions
//!                                              (KBENCH_COUNT): the product as a read takes it off the matrix units (in
//!                                              the card's read shape, or the batch's kernel as built) and then
//!                                              `combine`; and the two in one in each SHAPE (a kquant_reads::Reads of a
//!                                              thread a row, "1x2x16g128"; with none given, a list of them). Every word
//!                                              of the output is held against the two kernels', then all are timed in
//!                                              alternation: ms a piece (the median of ROUNDS rounds, and the best), us
//!                                              a position of a read (two such products a layer), and the registers a
//!                                              thread takes where the driver says them. Then, where the card has AMD's
//!                                              matrix units in the placed kernels, the same of the product there with
//!                                              `combine` behind it against the units' kernel of the two in one
//!                                              (mma::placed::mixer).

use crate::isa::Teller;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::kquant_kernels as kk;
use keyhole_engine::kquant_reads as kr;
use keyhole_engine::kquants::Kq;
use keyhole_engine::mma;
use keyhole_engine::qwen4_kernels as k;
use keyhole_engine::search::bench::{self, Stamps};
use keyhole_engine::search::model::Model;
use std::path::Path;
use wgpu::{BufferUsages, CommandEncoder};

/// The shapes tried where none is given: two, four and one of an element's rows to a thread, and the options of some.
const SHAPES: [&str; 18] = [
    "1x2x16g128", "1x2x16g256", "1x2x16", "1x2x8g128", "1x2x8", "1x4x8", "1x4x8g128", "1x4x4", "1x4x4g128", "1x4x16g128", "1x1x16g256", "1x1x32g256", "1x1x16g128", "1x1x32g128", "1x2x16g128/ahead", "1x2x16g128/exp", "1x1x32g256/ahead",
    "1x1x32g256/exp",
];

/// kbench uplong MODEL [ROUNDS] [SHAPE ...]: see the module's head.
pub fn uplong(path: &Path, rounds: usize, asked: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let limits = gpu.device.limits();
    let teller = Teller::new();
    let mut model = Model::open(path).unwrap_or_else(|e| panic!("{e}"));
    let layers = model.layers();
    let name = format!("blk.{}.hc_attn_up.weight", layers / 2);
    let (typ, low, rows) = {
        let t = &model.g.tensors[&name];
        (t.typ, t.dims[0] as usize, t.dims[1] as usize)
    };
    let kq = Kq::of(typ).unwrap_or_else(|| panic!("{name} is in no K-quant: this kernel is for those"));
    let d = rows / 4;
    let count: usize = std::env::var("KBENCH_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    println!("{}: {name}, {} {rows} x {low}; a piece of {count} positions on {}; {rounds} rounds in alternation, the median (the best)", path.file_name().unwrap().to_string_lossy(), kq.name(), gpu.name);
    let w = gpu.weights(&model.packed(&name));
    let a = bench::input(&gpu, &bench::numbers(count * low, 1.0, 71));
    let n = bench::input(&gpu, &bench::numbers(count * rows, 1.0, 72));
    let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
    let g = gpu.storage((count * rows * 4) as u64);

    // The product as a read takes it off the units: in the card's read shape for these rows, else the batch's kernel as built.
    let read = kr::of_card(gpu.vendor, &model.kinds()).map(|v| v.parse::<kr::Asked>().expect("a card's own shapes"));
    let product_constants = vec![("ROWS", rows as f64), ("BLOCKS", (low / 256) as f64)];
    let (product, product_grid, product_shape) = match kr::product_shape(read.as_ref(), kr::name_of(kq), low) {
        Some(s) => (kr::product(kq, low, s, rows, 0), kr::grid(s, rows, count), s.to_string()),
        None => {
            let (r, t, br, bp) = kk::batch_shape(low);
            (kk::product_blocked(kq, r, t, br, bp), kk::product_groups(rows, count, r, t), "as built".to_string())
        }
    };
    let combine = k::combine();
    let combine_constants = vec![("D", d as f64)];

    let wanted: Vec<kr::Reads> = match asked.is_empty() {
        true => SHAPES.iter().map(|s| s.parse().expect("a shape")).collect(),
        false => asked.iter().map(|s| s.parse().unwrap_or_else(|e| panic!("{e}"))).collect(),
    };
    let shapes: Vec<kr::Reads> = wanted
        .into_iter()
        .filter(|s| {
            let runs = kr::serves_mixer(s, low) && kr::mixer_memory(s) <= limits.max_compute_workgroup_storage_size as usize && s.group <= limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) as usize;
            if !runs {
                println!("{s}: no shape of the two in one that this card runs");
            }
            runs
        })
        .collect();
    let fused_constants = vec![("ROWS", rows as f64), ("BLOCKS", (low / 256) as f64), ("D", d as f64)];
    let fused: Vec<String> = shapes.iter().map(|&s| kr::mixer_up(kq, low, s)).collect();
    let mut parts: Vec<(&str, &[(&'static str, f64)])> = vec![(product.as_str(), product_constants.as_slice()), (combine.as_str(), combine_constants.as_slice())];
    parts.extend(fused.iter().map(|f| (f.as_str(), fused_constants.as_slice())));
    let pipes = bench::compiled(&gpu, &parts);

    let h_two = gpu.storage((count * d * 4) as u64);
    let two = [gpu.bind(&pipes[0], &[&pos, &w, &a, &g]), gpu.bind(&pipes[1], &[&n, &g, &h_two])];
    let two_grids = [product_grid, (d.div_ceil(64) as u32, count as u32, 1)];
    let hs: Vec<wgpu::Buffer> = shapes.iter().map(|_| gpu.storage((count * d * 4) as u64)).collect();
    let binds: Vec<wgpu::BindGroup> = (0..shapes.len()).map(|i| gpu.bind(&pipes[2 + i], &[&pos, &w, &a, &hs[i], &n])).collect();
    let grids: Vec<bench::Grid> = shapes
        .iter()
        .map(|&s| {
            let [t, y, z] = kr::mixer_grid(s, d);
            (count.div_ceil(t as usize) as u32, y, z)
        })
        .collect();

    // The bits: every word of the mixer's output.
    let want = bench::read_back(&gpu, &[(&pipes[0], &two[0], two_grids[0]), (&pipes[1], &two[1], two_grids[1])], &h_two, count * d);
    assert!(want.iter().any(|&v| v != 0), "the two kernels wrote nothing");
    let other: Vec<usize> = (0..shapes.len())
        .map(|i| {
            let got = bench::read_back(&gpu, &[(&pipes[2 + i], &binds[i], grids[i])], &hs[i], count * d);
            let differing: Vec<usize> = (0..count * d).filter(|&at| got[at] != want[at]).collect();
            // KBENCH_UP_WHERE=1: where the words that differ are, by a position's place in its workgroup and by a part of the
            // stream's width, how far apart they are at most, and the first three.
            if !differing.is_empty() && std::env::var_os("KBENCH_UP_WHERE").is_some() {
                let p = shapes[i].positions;
                let (mut by_place, mut by_part) = (vec![0usize; p], vec![0usize; 8]);
                for &at in &differing {
                    by_place[at / d % p] += 1;
                    by_part[at % d * 8 / d] += 1;
                }
                let far = differing.iter().map(|&at| (got[at] as i64 - want[at] as i64).unsigned_abs()).max().unwrap_or(0);
                let some: Vec<String> = differing.iter().take(3).map(|&at| format!("position {} element {}: {:e} for {:e}", at / d, at % d, f32::from_bits(got[at]), f32::from_bits(want[at]))).collect();
                println!("  {}: by place in the workgroup's positions {by_place:?}, by eighth of the width {by_part:?}, at most {far} apart as words; {}", shapes[i], some.join("; "));
            }
            differing.len()
        })
        .collect();

    // The times: the two kernels together, each alone, then the two in one in each shape.
    let stamps = Stamps::new(&gpu, 2);
    let work = |enc: &mut CommandEncoder, c: usize| match c {
        0 => bench::pass(enc, &[(&pipes[0], &two[0], two_grids[0]), (&pipes[1], &two[1], two_grids[1])]),
        1 => bench::pass(enc, &[(&pipes[0], &two[0], two_grids[0])]),
        2 => bench::pass(enc, &[(&pipes[1], &two[1], two_grids[1])]),
        c => bench::pass(enc, &[(&pipes[c - 1], &binds[c - 3], grids[c - 3])]),
    };
    let times = bench::alternation(&gpu, stamps.pool, rounds, 3 + shapes.len(), |enc, c| work(enc, c), |enc, c| work(enc, c));
    // us a position of a read: two mixers a layer.
    let read_us = |s: f64| s * 1e6 / count as f64 * (2 * layers) as f64;
    let line = |what: &str, (median, best): (f64, f64)| format!("{what:<34} {:>7.3} ms ({:.3}), {:>6.2} us a position of a read", median * 1e3, best * 1e3, read_us(median));
    println!("{}", line(&format!("the product ({product_shape}), then combine"), times[0]));
    println!("{}", line("  the product alone", times[1]));
    println!("{}", line("  combine alone", times[2]));
    for (i, s) in shapes.iter().enumerate() {
        let registers = teller.as_ref().and_then(|t| t.registers(&fused[i], &fused_constants)).map_or(String::new(), |r| format!(", {r} registers"));
        let bits = if other[i] == 0 { "every word the two kernels'".to_string() } else { format!("{} of {} words OTHERS", other[i], count * d) };
        println!("{}, {:.1}% of the two{registers}; {bits}", line(&format!("in one, {s}"), times[3 + i]), 100.0 * times[3 + i].0 / times[0].0);
    }

    // On the matrix units: the product there and then `combine`, against the units' kernel of the two in one.
    let codes = mma::Codes::of(kq);
    let Some((mixer_marker, mixer_shape)) = Some(()).filter(|_| gpu.mma).and_then(|_| mma::mixer_in(&Default::default(), codes, rows, low)) else {
        println!("no kernel of the two in one on this card's matrix units");
        return;
    };
    let (product_marker, unit_shape) = mma::run_in(&Default::default(), codes, rows, low, rows, 0);
    let kernel_of = |marker: &str| gpu.spirv_kernel(&mma::from_marker(marker).expect("a marker of the units' kernels").0, mma::uniforms(marker));
    let (unit_product, unit_mixer) = (kernel_of(&product_marker), kernel_of(&mixer_marker));
    let grid_of = |sh: mma::Shape| -> bench::Grid { (count.div_ceil(sh.pt as usize) as u32, 256, rows.div_ceil(sh.rt as usize).div_ceil(256) as u32) };
    let (g_units, h_units, h_mixer) = (gpu.storage((count * rows * 4) as u64), gpu.storage((count * d * 4) as u64), gpu.storage((count * d * 4) as u64));
    let unit_binds = [gpu.bind(&unit_product, &[&pos, &w, &a, &g_units]), gpu.bind(&pipes[1], &[&n, &g_units, &h_units]), gpu.bind(&unit_mixer, &[&pos, &w, &a, &h_mixer, &n])];
    let unit_two: [bench::Step; 2] = [(&unit_product, &unit_binds[0], grid_of(unit_shape)), (&pipes[1], &unit_binds[1], two_grids[1])];
    let unit_one: [bench::Step; 1] = [(&unit_mixer, &unit_binds[2], grid_of(mixer_shape))];
    let want_units = bench::read_back(&gpu, &unit_two, &h_units, count * d);
    let got_units = bench::read_back(&gpu, &unit_one, &h_mixer, count * d);
    assert!(want_units.iter().any(|&v| v != 0), "the units' product and combine wrote nothing");
    let other_units = got_units.iter().zip(&want_units).filter(|(got, want)| got != want).count();
    let off_units = want_units.iter().zip(&want).filter(|(units, batch)| units != batch).count();
    let unit_times = bench::alternation(&gpu, stamps.pool, rounds, 3, |_, _| (), |enc, c| match c {
        0 => bench::pass(enc, &unit_two),
        1 => bench::pass(enc, &unit_two[..1]),
        _ => bench::pass(enc, &unit_one),
    });
    println!("on the matrix units ({unit_shape}; {off_units} of {} words of the output others than off them):", count * d);
    println!("{}", line("the units' product, then combine", unit_times[0]));
    println!("{}", line("  the units' product alone", unit_times[1]));
    let bits = if other_units == 0 { "every word the two kernels'".to_string() } else { format!("{other_units} of {} words OTHERS", count * d) };
    println!("{}, {:.1}% of the two; {bits}", line(&format!("in one on the units, {mixer_shape}"), unit_times[2]), 100.0 * unit_times[2].0 / unit_times[0].0);
}
