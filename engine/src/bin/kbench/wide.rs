//! The VRAM experts' kernels that read each input once for several rows (kquant_wide.rs) beside
//! kquant_kernels' (`kbench kqwide MODEL [ROUNDS] [in:SHAPE ...] [out:SHAPE ...]`): a layer of the
//! file's experts in VRAM, 8 picks a position, for 1 and for 8 positions, every candidate in turn round
//! after round and checked for the bits of the kernel as built; then what the parts of a kernel cost,
//! by leaving one out; then as built, the load's choice and the fastest over more and more of VRAM.

use crate::kq::{alternation, pass, read_back, routed, shuffled, Model, USED};
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::kquant_kernels as kk;
use keyhole_engine::kquant_wide::{self as kw, Wide};
use std::path::Path;
use wgpu::{BindGroup, Buffer, ComputePipeline};

/// A kernel to time: its name, itself, the rows a workgroup of it takes, whether it gives the bits.
struct Candidate {
    name: String,
    kernel: ComputePipeline,
    rows: usize,
    same: bool,
}

const IN: [&str; 30] = [
    "32x1", "32x1g32", "32x2", "32x4", "32x8", "16x1", "16x2", "16x4", "8x1", "8x2", "8x4", "4x1", "4x2", "4x4", "32x2g128", "32x4g128", "32x4g256", "32x1/gather", "32x2/gather", "32x4/gather", "32x8/gather", "32x4g128/gather", "32x1/pass", "32x2/pass", "32x4/pass", "32x8/pass", "32x4/kept", "32x2/pass/kept",
    "32x4/pass/kept", "32x8/pass/kept",
];
const OUT: [&str; 16] = ["16x1", "16x2", "16x4", "16x8", "16x16", "8x2", "8x4", "4x4", "16x4g128", "16x8g128", "16x4/gather", "16x8/gather", "16x8g128/gather", "16x4/pass", "16x8/pass", "16x8g128/pass"];

/// `text` with every `from` in it as `to`; at least one.
fn cut(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "the kernel no longer has {from}");
    text.replace(from, to)
}

/// The kernels of `all` (name, source, workgroup memory zeroed, rows a workgroup), compiled eight at a time.
fn compiled(gpu: &Gpu, constants: &[(&str, f64)], all: Vec<(String, String, bool, usize)>) -> Vec<Candidate> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let made: Vec<std::sync::OnceLock<ComputePipeline>> = all.iter().map(|_| Default::default()).collect();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((_, source, clear, _)) = all.get(i) else { break };
                let _ = made[i].set(gpu.kernel_as(source, constants, *clear));
            });
        }
    });
    all.into_iter().zip(made).map(|((name, _, _, rows), kernel)| Candidate { name, kernel: kernel.into_inner().expect("compiled"), rows, same: true }).collect()
}

pub fn wide(path: &Path, rounds: usize, asked: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let mut model = Model::open(path);
    let (cols, ff, experts) = (model.cols, model.ff, model.experts);
    let (kinds, layers) = model.groups[0].clone();
    let layout = kk::Layout::new(cols, ff, kinds);
    let mut layer = vec![0u8; experts * layout.bytes()];
    let mut file: Vec<Vec<u8>> = (0..3).map(|p| vec![0u8; model.matrix_bytes(kinds, p)]).collect();
    for e in 0..experts {
        (0..3).for_each(|p| model.read(layers[0], e, p, &mut file[p]));
        kk::pack_expert([(&file[0], kinds[0]), (&file[1], kinds[1]), (&file[2], kinds[2])], cols, ff, &mut layer[e * layout.bytes()..][..layout.bytes()]);
    }
    let hot = gpu.weights(&layer);
    drop(layer);
    let constants = layout.constants(cols, ff);
    const MOST: usize = 8;
    // Runs of 1 and of 8 positions, as many windows of either as the layer's experts fill; the first half untimed.
    let order = shuffled(experts, 5);
    let window = |from: usize, count: usize| gpu.weights(&(0..count).flat_map(|t| routed(&(0..USED).map(|i| order[(from + t * USED + i) % experts] as u32).collect::<Vec<u32>>())).collect::<Vec<u8>>());
    let runs: Vec<(usize, Vec<Buffer>)> = [1, MOST].into_iter().map(|count| (count, (0..experts / USED / count).map(|k| window(k * USED * count, count)).collect())).collect();
    let xin = gpu.weights(bytes(&crate::cpu::floats(MOST * cols, 3)));
    let (act, mix) = (gpu.storage((MOST * 12 * ff * 4) as u64), gpu.storage((MOST * cols * 4) as u64));
    let passes = gpu.device.features().contains(wgpu::Features::SUBGROUP);
    let few = kk::fewer_threads();
    println!("gate and up {}, down {}; {:.2} and {:.2} MB for a position's 8 picks; {rounds} rounds, us a layer at the median and the best; what is not marked zeroed leaves workgroup memory as it was", kinds[0].name(), kinds[2].name(), (USED * 32 * layout.gate) as f64 / 1e6, (USED * (layout.bytes() - 32 * layout.gate)) as f64 / 1e6);

    // The candidates: as built and the load's shapes, with workgroup memory zeroed as the engine has it and without; kquant_wide's.
    let shapes = |part: &str, all: &[&str]| -> Vec<Wide> {
        let own: Vec<Wide> = asked.iter().filter_map(|a| a.strip_prefix(part)).map(|a| a.parse().expect("a shape")).collect();
        let all = if asked.is_empty() { all.iter().map(|s| s.parse().expect("a shape")).collect() } else { own };
        all.into_iter().filter(|w: &Wide| !w.passes() || passes).collect()
    };
    let (mut ins, mut outs) = (vec![], vec![]);
    for clear in [true, false] {
        let name = |what: &str| format!("{what}{}", if clear { ", zeroed" } else { "" });
        ins.push((name("as built"), kk::experts_in_together(kinds[0]), clear, kk::ROWS_IN));
        let (source, rows) = kk::experts_in_sized(kinds[0], cols, ff, true);
        ins.push((name("0.1.14's, fewer threads"), kk::together(&source), clear, rows));
        outs.push((name("as built"), kk::experts_out(kinds[2]), clear, kk::ROWS_OUT));
        let (source, rows) = kk::experts_out_sized(kinds[2], ff, true);
        outs.push((name("0.1.14's, fewer threads"), source, clear, rows));
    }
    for (i, w) in shapes("in:", &IN).into_iter().filter(|w| kk::fits(cols / 32, w.threads) && ff % w.rows_a_group() == 0).enumerate() {
        let source = kw::experts_in(kinds[0], cols, w, true);
        ins.push((w.to_string(), source.clone(), false, w.rows_a_group()));
        if i == 2 {
            ins.push((format!("{w}, zeroed"), source, true, w.rows_a_group()));
        }
    }
    for w in shapes("out:", &OUT).into_iter().filter(|w| kk::fits(ff / 32, w.threads) && cols % w.rows == 0) {
        outs.push((w.to_string(), kw::experts_out(kinds[2], ff, w), false, w.rows));
    }
    let t0 = std::time::Instant::now();
    let (mut ins, mut outs) = (compiled(&gpu, &constants, ins), compiled(&gpu, &constants, outs));
    println!("  ({} kernels compiled in {:.1} s)", ins.len() + outs.len(), t0.elapsed().as_secs_f64());

    // The bits: every position's act and mix in the first window of 8, against the kernel as built's.
    let bind_in = |k: &ComputePipeline, r: &Buffer, hot: &Buffer| gpu.bind(k, &[r, hot, &xin, &act]);
    let bind_out = |k: &ComputePipeline, r: &Buffer, hot: &Buffer| gpu.bind(k, &[r, hot, &act, &mix]);
    let in_grid = |c: &Candidate, count: usize| (USED as u32, count as u32, (ff / c.rows) as u32);
    let out_grid = |c: &Candidate, count: usize| ((cols / c.rows) as u32, count as u32, 1);
    let first = &runs[1].1[0];
    let act_of = |c: &Candidate| read_back(&gpu, &[(&c.kernel, &bind_in(&c.kernel, first, &hot), in_grid(c, MOST))], &act, MOST * 12 * ff);
    let want = act_of(&ins[0]);
    let same: Vec<bool> = ins.iter().map(|c| act_of(c) == want).collect();
    ins.iter_mut().zip(same).for_each(|(c, s)| c.same = s);
    act_of(&ins[0]);
    let mix_of = |c: &Candidate| read_back(&gpu, &[(&c.kernel, &bind_out(&c.kernel, first, &hot), out_grid(c, MOST))], &mix, MOST * cols);
    let want = mix_of(&outs[0]);
    let same: Vec<bool> = outs.iter().map(|c| mix_of(c) == want).collect();
    outs.iter_mut().zip(same).for_each(|(c, s)| c.same = s);

    // Each alone, for either length of run.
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
    let t_in = time(&ins, &bind_in, &in_grid);
    show("gate and up", &ins, &t_in);
    let t_out = time(&outs, &bind_out, &out_grid);
    show("down and the weighted sum", &outs, &t_out);
    let best = |all: &[Candidate], t: &[[(f64, f64); 2]]| (0..all.len()).filter(|&c| all[c].same).min_by(|&a, &b| (8.0 * t[a][0].0 + t[a][1].0).total_cmp(&(8.0 * t[b][0].0 + t[b][1].0))).expect("the kernel as built");
    let (bi, bo) = (best(&ins, &t_in), best(&outs, &t_out));
    println!("the fastest by both lengths: gate and up {}, down {}", ins[bi].name, outs[bo].name);
    // The same among the shapes KEYHOLE_KQ_SHAPE takes, as it takes them.
    let shape = |all: &[Candidate], t: &[[(f64, f64); 2]]| {
        let named: Vec<usize> = (0..all.len()).filter(|&c| all[c].same && all[c].name.parse::<Wide>().is_ok()).collect();
        named.into_iter().min_by(|&a, &b| (8.0 * t[a][0].0 + t[a][1].0).total_cmp(&(8.0 * t[b][0].0 + t[b][1].0)))
    };
    if let (Some(i), Some(o)) = (shape(&ins, &t_in), shape(&outs, &t_out)) {
        println!("KEYHOLE_KQ_SHAPE={}+{}", ins[i].name, outs[o].name);
    }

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
        .map(|(name, source, rows)| (name.to_string(), source, false, rows));
        let parts = compiled(&gpu, &constants, parts.into());
        let t = time(&parts, &bind_in, &in_grid);
        show("gate and up with a part left out", &parts, &t);
    }

    // The layer's 8 picks in the step's order, over copies of the layer in more and more of VRAM.
    let mut pairs = vec![(0, 0), (1, 1), (3, 3), (bi, bo)];
    pairs.dedup();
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
    println!("gate, up and down in a step's order, 40 layers one after another, us a layer at the median and the best (the load's choice on this card: {})", [(kinds[0], false), (kinds[2], true)].map(|(kq, down)| kw::shape(gpu.vendor, kq, down).map_or(if few { "0.1.14's".to_string() } else { "as built".into() }, |w| w.to_string())).join("+"));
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
