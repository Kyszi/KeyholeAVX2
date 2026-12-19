//! The VRAM experts' kernels that read each input once for several rows (kquant_wide.rs) beside
//! kquant_kernels' (`kbench kqwide MODEL [ROUNDS] [in:SHAPE ...] [out:SHAPE ...]`): a layer of the
//! file's experts in VRAM, 8 picks a position, for 1 and for 8 positions, every candidate in turn round
//! after round and checked for the bits of the kernel as built, the close calls again
//! (keyhole_engine::search::wide, the search the engine runs for a card, here against the kernels as
//! built and with every shape it has), each compiled as a load compiles it; then what the parts of a
//! kernel cost, by leaving one out; then as built, the load's choice and the fastest over more and
//! more of VRAM.

use crate::kq::{alternation, pass, routed, shuffled, USED};
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::kquant_kernels as kk;
use keyhole_engine::kquant_wide as kw;
use keyhole_engine::search::{self, bench, model::Model, wide as w};
use std::path::Path;
use wgpu::{BindGroup, Buffer, ComputePipeline};

/// A kernel to time: its name, itself, the rows a workgroup of it takes, whether it gives the bits.
struct Candidate {
    name: String,
    kernel: ComputePipeline,
    rows: usize,
    same: bool,
}

/// `text` with every `from` in it as `to`; at least one.
fn cut(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "the kernel no longer has {from}");
    text.replace(from, to)
}

/// The kernels of `all` (name, source, rows a workgroup), compiled as a load compiles them.
fn compiled(gpu: &Gpu, constants: &[(&'static str, f64)], all: Vec<(String, String, usize)>) -> Vec<Candidate> {
    let kernels = bench::compiled(gpu, &all.iter().map(|a| (a.1.as_str(), constants)).collect::<Vec<_>>());
    all.into_iter().zip(kernels).map(|((name, _, rows), kernel)| Candidate { name, kernel, rows, same: true }).collect()
}

pub fn wide(path: &Path, rounds: usize, asked: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = bench::Stamps::new(&gpu, 2);
    let stamps = stamps.pool;
    let mut model = Model::open(path).unwrap_or_else(|e| panic!("{e}"));
    println!("{}: {}", path.file_name().unwrap().to_string_lossy(), model.summary());
    let (cols, ff, experts) = (model.cols, model.ff, model.experts);
    let (kinds, layers) = model.groups[0].clone();
    let layout = kk::Layout::new(cols, ff, kinds);
    println!("gate and up {}, down {}; {:.2} and {:.2} MB for a position's 8 picks; {rounds} rounds, us a layer at the median and the best; every kernel compiled as a load compiles it", kinds[0].name(), kinds[2].name(), (USED * 32 * layout.gate) as f64 / 1e6, (USED * (layout.bytes() - 32 * layout.gate)) as f64 / 1e6);
    let t0 = std::time::Instant::now();
    let (mut say, mut done) = (|line: String| println!("{line}"), || ());
    let plan = search::Plan { rounds, defaults: "", known: vec![], wide: true, only: None, every: true, given: asked.to_vec(), say: &mut say, done: &mut done, until: None };
    let (found, fastest) = w::search_with(&gpu, &mut model, plan);
    println!("  ({} kernels compiled; {:.1} s)", found.kernels, t0.elapsed().as_secs_f64());
    let shape = |part: &str| fastest.iter().find(|f| f.0.starts_with(part)).map(|f| f.1.clone());
    let named = |s: &Option<String>| s.clone().map_or("as built".to_string(), |s| if s.is_empty() { "as built".into() } else { s });
    let (bi, bo) = (shape("in:"), shape("out:"));
    println!("the fastest by both lengths: gate and up {}, down {}", named(&bi), named(&bo));
    if !found.not_bits.is_empty() {
        println!("not the bits of the kernel as built: {}", found.not_bits.join(" "));
    }
    println!("the clear wins (search::TAKEN in two timings), as the experts' list of shapes writes them: {}", found.proposals.iter().map(|p| p.entry.clone()).collect::<Vec<_>>().join(","));
    // The same as KEYHOLE_KQ_SHAPE takes them: one shape for every packing.
    if let (Some(i), Some(o)) = (bi.clone().filter(|s| !s.is_empty()), bo.clone().filter(|s| !s.is_empty())) {
        println!("KEYHOLE_KQ_SHAPE={i}+{o}");
    }

    // A layer of the first packing's experts, for what follows.
    let hot = gpu.weights(&model.layer(kinds, layers[0]));
    let constants = layout.constants(cols, ff);
    const MOST: usize = 8;
    let order = shuffled(experts, 5);
    let window = |from: usize, count: usize| gpu.weights(&(0..count).flat_map(|t| routed(&(0..USED).map(|i| order[(from + t * USED + i) % experts] as u32).collect::<Vec<u32>>())).collect::<Vec<u8>>());
    let runs: Vec<(usize, Vec<Buffer>)> = [1, MOST].into_iter().map(|count| (count, (0..experts / USED / count).map(|k| window(k * USED * count, count)).collect())).collect();
    let xin = gpu.weights(bytes(&crate::cpu::floats(MOST * cols, 3)));
    let (act, mix) = (gpu.storage((MOST * 12 * ff * 4) as u64), gpu.storage((MOST * cols * 4) as u64));
    let few = kk::fewer_threads();
    let bind_in = |k: &ComputePipeline, r: &Buffer, hot: &Buffer| gpu.bind(k, &[r, hot, &xin, &act]);
    let bind_out = |k: &ComputePipeline, r: &Buffer, hot: &Buffer| gpu.bind(k, &[r, hot, &act, &mix]);
    let in_grid = |c: &Candidate, count: usize| (USED as u32, count as u32, (ff / c.rows) as u32);
    let out_grid = |c: &Candidate, count: usize| ((cols / c.rows) as u32, count as u32, 1);
    type Grid<'a> = &'a dyn Fn(&Candidate, usize) -> (u32, u32, u32);
    type Bind<'a> = &'a dyn Fn(&ComputePipeline, &Buffer, &Buffer) -> BindGroup;
    let time = |all: &[Candidate], bind: Bind, grid: Grid| -> Vec<[(f64, f64); 2]> {
        let mut got = vec![[(0.0, 0.0); 2]; all.len()];
        for (i, (count, windows)) in runs.iter().enumerate() {
            let binds: Vec<Vec<BindGroup>> = all.iter().map(|c| windows.iter().map(|r| bind(&c.kernel, r, &hot)).collect()).collect();
            let run = |c: usize, range: std::ops::Range<usize>| range.map(|k| (&all[c].kernel, &binds[c][k], grid(&all[c], *count))).collect::<Vec<_>>();
            let half = windows.len() / 2;
            let t = alternation(&gpu, stamps, rounds, all.len(), |enc, c| pass(enc, &run(c, 0..half)), |enc, c| pass(enc, &run(c, half..windows.len())));
            let per = (windows.len() - half) as f64 / 1e6;
            (0..all.len()).for_each(|c| got[c][i] = (t[c].0 / per, t[c].1 / per));
        }
        got
    };
    let show = |what: &str, all: &[Candidate], t: &[[(f64, f64); 2]]| {
        println!("{what:<44} {:>16} {:>18}", "1 position", "8 positions");
        for (c, t) in all.iter().zip(t) {
            println!("  {:<42} {:>8.1} {:>7.1} {:>10.1} {:>7.1}{}", c.name, t[0].0, t[0].1, t[1].0, t[1].1, if c.same { "" } else { "   NOT THE BITS" });
        }
    };

    // What a kernel's parts cost: one left out, so not the bits.
    if asked.is_empty() && kinds[0] == keyhole_engine::kquants::Kq::Iq4xs {
        let levels = "LEVELS[c & 15u], LEVELS[(c >> 8u) & 15u], LEVELS[(c >> 16u) & 15u], LEVELS[c >> 24u]";
        let no_levels = "bitcast<f32>((c & 15u) | 0x42000000u), bitcast<f32>(((c >> 8u) & 15u) | 0x42000000u), bitcast<f32>(((c >> 16u) & 15u) | 0x42000000u), bitcast<f32>((c >> 24u) | 0x42000000u)";
        let (codes, no_codes) = ("w[m + b * 8u + s]", "vec4<u32>(b * 2654435761u, u * 40503u, r * 2654435761u, b ^ u)");
        let built = kk::experts_in_together(kinds[0]);
        let shared = kw::experts_in(kinds[0], cols, "32x4".parse().expect("a shape"), true);
        let bound = |text: &str, input: &str| cut(text, "let xb = at * (COLS / 4u);", &format!("let xb = at * (COLS / 4u) + u32(min({input}[0].x, 0.0) * 1e-30); // the input stays bound"));
        let without = |text: &str| {
            let mut text = bound(text, "src");
            for off in [0, 32] {
                (0..8).for_each(|v| text = cut(&text, &format!("src[xb + place(k + {off}u, {v}u)]"), &format!("vec4<f32>(f32(k + {}u), 1.0, 2.0, 3.0)", off + v)));
            }
            text
        };
        let parts = [
            ("as built", built.clone(), kk::ROWS_IN),
            ("  without its reads of the input", cut(&bound(&built, "xin"), "xin[xb + place(u, v)]", "vec4<f32>(f32(u + v), 1.0, 2.0, 3.0)"), kk::ROWS_IN),
            ("  without the levels' table", cut(&built, levels, no_levels), kk::ROWS_IN),
            ("  without its reads of the codes", cut(&built, codes, no_codes), kk::ROWS_IN),
            ("  without its halving", cut(&built, "for (var half = 16u; half > 0u; half >>= 1u)", "for (var half = 0u; half > 0u; half >>= 1u)"), kk::ROWS_IN),
            ("32x4", shared.clone(), 8),
            ("  without its reads of the input", without(&shared), 8),
            ("  without the levels' table", cut(&shared, levels, no_levels), 8),
            ("  without its reads of the codes", cut(&shared, codes, no_codes), 8),
            ("  without either", cut(&without(&shared), levels, no_levels), 8),
        ]
        .map(|(name, source, rows)| (name.to_string(), source, rows));
        let parts = compiled(&gpu, &constants, parts.into());
        let t = time(&parts, &bind_in, &in_grid);
        show("gate and up with a part left out", &parts, &t);
    }

    // The layer's 8 picks in the step's order, over copies of the layer in more and more of VRAM.
    let shaped = |part: &str, s: &Option<String>, down: bool| -> (String, String, usize) {
        match s.as_deref().filter(|s| !s.is_empty()) {
            None if down => {
                let (source, rows) = kk::experts_out_sized(kinds[2], ff, false);
                ("as built".into(), source, rows)
            }
            None => ("as built".into(), kk::together(&kk::experts_in_sized(kinds[0], cols, ff, false).0), kk::ROWS_IN),
            Some(s) => {
                let w: kw::Wide = s.parse().expect("a shape");
                match down {
                    true => (format!("{part}{s}"), kw::experts_out(kinds[2], ff, w), w.rows),
                    false => (format!("{part}{s}"), kw::experts_in(kinds[0], cols, w, true), w.rows_a_group()),
                }
            }
        }
    };
    let (few_in, few_rows_in) = kk::experts_in_sized(kinds[0], cols, ff, true);
    let (few_out, few_rows_out) = kk::experts_out_sized(kinds[2], ff, true);
    let load = |down: bool| kw::of_card(gpu.vendor).parse::<kw::Asked>().expect("a card's own").of(if down { kinds[2] } else { kinds[0] }, down).map(|w| w.to_string());
    let ins = compiled(&gpu, &constants, vec![shaped("", &None, false), ("0.1.14's, fewer threads".into(), kk::together(&few_in), few_rows_in), shaped("", &load(false), false), shaped("", &bi, false)]);
    let outs = compiled(&gpu, &constants, vec![shaped("", &None, true), ("0.1.14's, fewer threads".into(), few_out, few_rows_out), shaped("", &load(true), true), shaped("", &bo, true)]);
    let mut pairs: Vec<(usize, usize)> = vec![];
    for p in [(0, 0), (1, 1), (2, 2), (3, 3)] {
        if !pairs.iter().any(|q| ins[q.0].name == ins[p.0].name && outs[q.1].name == outs[p.1].name) {
            pairs.push(p);
        }
    }
    let one = hot.size();
    let room = gpu.vram().map_or(0, |(budget, used)| budget.saturating_sub(used + 3_000_000_000) / one) as usize;
    let mut held: Vec<(Buffer, ash::vk::DeviceMemory)> = vec![];
    while held.len() + 1 < room.min(40) {
        let Some((buffer, _, memory)) = gpu.vram_raw(one) else { break };
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&hot, 0, &buffer, 0, one);
        gpu.queue.submit([enc.finish()]);
        held.push((buffer, memory));
    }
    gpu.wait();
    let hots: Vec<&Buffer> = std::iter::once(&hot).chain(held.iter().map(|h| &h.0)).collect();
    println!("gate, up and down in a step's order, 40 layers one after another, us a layer at the median and the best (the load's choice on this card: {})", [(kinds[0], false), (kinds[2], true)].map(|(kq, down)| kw::of_card(gpu.vendor).parse::<kw::Asked>().expect("a card's own").of(kq, down).map_or(if few { "0.1.14's".to_string() } else { "as built".into() }, |w| w.to_string())).join("+"));
    println!("{:<44} {:>16} {:>18}", "", "1 position", "8 positions");
    let mut spans: Vec<usize> = [1, 8, 20].into_iter().filter(|&n| n < hots.len()).collect();
    spans.push(hots.len());
    for n in spans {
        let mut lines: Vec<String> = pairs.iter().map(|&(i, o)| format!("{} and {}", ins[i].name, outs[o].name)).collect();
        for (count, windows) in &runs {
            let binds: Vec<Vec<[BindGroup; 2]>> = pairs.iter().map(|&(i, o)| (0..40).map(|l| [bind_in(&ins[i].kernel, &windows[(l * 5) % windows.len()], hots[l % n]), bind_out(&outs[o].kernel, &windows[(l * 5) % windows.len()], hots[l % n])]).collect()).collect();
            let run = |c: usize| {
                let (i, o) = (&ins[pairs[c].0], &outs[pairs[c].1]);
                binds[c].iter().flat_map(|b| [(&i.kernel, &b[0], in_grid(i, *count)), (&o.kernel, &b[1], out_grid(o, *count))]).collect::<Vec<_>>()
            };
            let t = alternation(&gpu, stamps, rounds, pairs.len(), |enc, c| pass(enc, &run(c)), |enc, c| pass(enc, &run(c)));
            (0..pairs.len()).for_each(|c| lines[c] = format!("{:<42} {:>8.1} {:>7.1}  ", lines[c], t[c].0 * 1e6 / 40.0, t[c].1 * 1e6 / 40.0));
        }
        println!("over {n} layers' buffers, {:.2} GB", n as f64 * one as f64 / 1e9);
        lines.iter().for_each(|l| println!("  {l}"));
    }
    if let Some([budget, used, ram]) = gpu.heaps() {
        println!("  with them held: {:.2} GB used of a budget of {:.2}, {:.2} GB of this program's in RAM", used as f64 / 1e9, budget as f64 / 1e9, ram as f64 / 1e9);
    }
}
