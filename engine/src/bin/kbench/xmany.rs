//! A piece's experts by expert in kernels that keep the read's bits (keyhole_engine::kquant_many), and the card's pace
//! in their form:
//!
//!   kbench xpeak                          the card's pace of f32 fused multiply-adds in the forms a product takes: a
//!                                         thread's own operands, an operand the same in every thread, read as it goes
//!   kbench xtile [FORM ...]               R weights of a thread's own times P inputs the same in every thread, read from
//!                                         memory once for the subgroup (scalar; apart: each pair's from a place of its
//!                                         own) or from workgroup memory (lds)
//!   kbench xmany MODEL [ROUNDS] [SHAPE ...]  a layer's experts by expert (its first group's packings), pieces of 150, 512,
//!                                         1,024 and 2,048 positions: the read's kernels on this card and those as built,
//!                                         against kquant_many's in each SHAPE (gate:SHAPE, down:SHAPE or both; "amd" the
//!                                         shapes measured by packing; fused:SHAPE gate and up in one with the activation,
//!                                         against the read's gate, up and many_act), every output of the piece of 2,048
//!                                         held against the read's kernel's. 8 picks at random, or with
//!                                         KBENCH_TRACE=FILE:LAYER a routing trace's; KBENCH_GROUP=N takes the
//!                                         model's N-th group of layers of the same packings, not its first;
//!                                         KBENCH_COUNTS=A,B,C,D other lengths, the longest last; "/t" behind a SHAPE: the
//!                                         experts with their rows turned (turned.rs), which the engine has not

use crate::kq::{read_back, Model, USED};
use crate::step::timed;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::kquant_kernels as kk;
use keyhole_engine::kquant_many as km;
use keyhole_engine::kquant_reads as kr;
use keyhole_engine::kquant_rows as rows_;
use keyhole_engine::kquants::Kq;
use keyhole_engine::mma::check::{self as emulate, Rng};
use std::path::Path;
use wgpu::{BindGroup, Buffer, ComputePipeline};

/// A kernel of `ACC` sums a thread, each a chain of fused multiply-adds of a weight of its own and an input:
/// FORM says where the input comes from.
const PEAK: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@group(0) @binding(1) var<storage, read> inp: array<vec4<f32>>;

@compute @workgroup_size(GROUP)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let zero = bitcast<f32>(u32(inp[0].x == 12345.0));
WEIGHTS    var xr = inp[(id.x + 7u) & 255u];
SUMS    for (var i = 0u; i < 256u; i++) {
INPUT
BODY    }
    out[id.x] = TOTAL;
}
"#;

fn peak_kernel(group: usize, acc: usize, form: &str) -> String {
    let weights: String = (0..acc).map(|a| format!("    let w{a} = inp[(id.x * 3u + {a}u) & 255u].x;\n")).collect();
    let sums: String = (0..acc).map(|a| format!("    var a{a} = zero;\n")).collect();
    let input = match form {
        // the input a thread's own, in registers, changed a little each round
        "own" => "        xr = xr * 1.0000001;\n        let x = xr;\n".to_string(),
        // the input the same in every thread, read from memory each round
        "uniform" => "        let x = inp[i & 255u];\n".to_string(),
        // a thread's own input, read from memory each round
        "loaded" => "        let x = inp[(i + lane) & 255u];\n".to_string(),
        _ => panic!("own, uniform or loaded"),
    };
    let body: String = ["x", "y", "z", "w"].iter().map(|c| (0..acc).map(|a| format!("        a{a} = fma(w{a}, x.{c}, a{a});\n")).collect::<String>()).collect();
    let total = (0..acc).map(|a| format!("a{a}")).collect::<Vec<_>>().join(" + ");
    PEAK.replace("GROUP", &group.to_string()).replace("WEIGHTS", &weights).replace("SUMS", &sums).replace("INPUT\n", &input).replace("BODY", &body).replace("TOTAL", &total)
}

/// kbench xpeak: see the module's head.
pub fn peak() {
    let gpu = Gpu::new().expect("a GPU");
    let pool = gpu.stamps(2);
    let out = gpu.storage(64 << 20);
    let inp = gpu.weights(&(0..1024u32).flat_map(|i| (1.0f32 + i as f32 * 1e-6).to_le_bytes()).collect::<Vec<u8>>());
    println!("{}: T fused multiply-adds a second, the median of 5 after one untimed, 4,096 workgroups", gpu.name);
    for form in ["own", "uniform", "loaded"] {
        for acc in [8usize, 16, 32] {
            for group in [64usize, 256] {
                let kernel = gpu.kernel(&peak_kernel(group, acc, form), &[]);
                let bind = gpu.bind(&kernel, &[&out, &inp]);
                let groups = 4096u32;
                let run = |enc: &mut wgpu::CommandEncoder| {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&kernel);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(groups, 1, 1);
                };
                timed(&gpu, pool, 1, run);
                let (_, s) = timed(&gpu, pool, 5, run);
                let fmas = groups as f64 * group as f64 * 256.0 * 4.0 * acc as f64;
                println!("  {form:<8} {acc:>2} sums a thread, workgroups of {group:>3}: {:.2} T", fmas / s / 1e12);
            }
        }
    }
}

/// R weights of a thread's own times P inputs the same in every thread, R P sums, each input read as it goes: from
/// memory (`scalar`: a read the compiler makes once for the subgroup) or from workgroup memory (`lds`). MASK sets how
/// many vec4 the inputs range over.
const TILE: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@group(0) @binding(1) var<storage, read> inp: array<vec4<f32>>;
var<workgroup> sh: array<vec4<f32>, 1024>;

@compute @workgroup_size(GROUP)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let zero = bitcast<f32>(u32(inp[0].x == 12345.0));
    for (var e = lane; e < 1024u; e += GROUPu) {
        sh[e] = inp[e];
    }
    workgroupBarrier();
WEIGHTS
SUMS    for (var i = 0u; i < 256u; i++) {
BODY    }
    out[id.x] = TOTAL;
}
"#;

fn tile_kernel(group: usize, r: usize, p: usize, form: &str, mask: usize) -> String {
    // `apart`: each pair's inputs from a place of its own, as a column's pairs' rows of x are.
    let bases: String = (0..p).map(|t| format!("    let base{t} = ((g.x * 131u + {t}u * 977u) * 64u) & {mask}u;\n")).collect();
    let weights: String = (0..r).map(|a| format!("    let w{a} = inp[(id.x * 3u + {a}u) & 255u];\n")).collect();
    let sums: String = (0..r).flat_map(|a| (0..p).map(move |t| format!("    var a{a}_{t} = zero;\n"))).collect();
    let mut body = String::new();
    for t in 0..p {
        body += &match form {
            "scalar" => format!("        let x{t} = inp[(i * {p}u + {t}u + g.x * 7u) & {mask}u];\n"),
            "lds" => format!("        let x{t} = sh[(i * {p}u + {t}u) & 1023u];\n"),
            "apart" => format!("        let x{t} = inp[(base{t} + i) & {mask}u];\n"),
            _ => panic!("scalar or lds"),
        };
    }
    for c in ["x", "y", "z", "w"] {
        for a in 0..r {
            for t in 0..p {
                body += &format!("        a{a}_{t} = fma(w{a}.{c}, x{t}.{c}, a{a}_{t});\n");
            }
        }
    }
    let total = (0..r).flat_map(|a| (0..p).map(move |t| format!("a{a}_{t}"))).collect::<Vec<_>>().join(" + ");
    let weights = if form == "apart" { weights + &bases } else { weights };
    TILE.replace("GROUPu", &format!("{group}u")).replace("GROUP", &group.to_string()).replace("WEIGHTS\n", &weights).replace("SUMS", &sums).replace("BODY", &body).replace("TOTAL", &total)
}

/// kbench xtile: see the module's head.
pub fn tile() {
    let gpu = Gpu::new().expect("a GPU");
    let pool = gpu.stamps(2);
    let out = gpu.storage(64 << 20);
    let inp = gpu.weights(&(0..(1u32 << 20)).flat_map(|i| (1.0f32 + (i % 1000) as f32 * 1e-6).to_le_bytes()).collect::<Vec<u8>>());
    println!("{}: T fused multiply-adds a second, the median of 5 after one untimed, 4,096 workgroups", gpu.name);
    let forms: Vec<String> = std::env::args().skip(2).collect();
    let forms: Vec<&str> = if forms.is_empty() { vec!["scalar", "lds", "apart"] } else { forms.iter().map(|f| f.as_str()).collect() };
    for form in forms {
        for (r, p) in [(1usize, 8usize), (1, 16), (1, 32), (2, 8), (2, 16), (4, 8)] {
            for mask in if form == "lds" { vec![1023] } else { vec![255usize, 65535] } {
                for group in [64usize, 256] {
                    let kernel = gpu.kernel(&tile_kernel(group, r, p, form, mask), &[]);
                    let bind = gpu.bind(&kernel, &[&out, &inp]);
                    let groups = 4096u32;
                    let run = |enc: &mut wgpu::CommandEncoder| {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&kernel);
                        pass.set_bind_group(0, &bind, &[]);
                        pass.dispatch_workgroups(groups, 1, 1);
                    };
                    timed(&gpu, pool, 1, run);
                    let (_, s) = timed(&gpu, pool, 5, run);
                    let fmas = groups as f64 * group as f64 * 256.0 * 4.0 * (r * p) as f64;
                    println!("  {form:<6} {r} rows x {p:>2} pairs a thread, inputs over {:>5} vec4, workgroups of {group:>3}: {:.2} T", mask + 1, fmas / s / 1e12);
                }
            }
        }
    }
}

/// A piece's lengths `xmany` times.
static COUNTS: std::sync::LazyLock<[usize; 4]> = std::sync::LazyLock::new(|| {
    let asked: Option<Vec<usize>> = std::env::var("KBENCH_COUNTS").ok().map(|v| v.split(',').map(|n| n.parse().expect("a length")).collect());
    asked.map_or([150, 512, 1024, 2048], |v| v.try_into().expect("KBENCH_COUNTS: four lengths, the longest last"))
});

fn buffer(gpu: &Gpu, words: &[u32]) -> Buffer {
    gpu.weights(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())
}

fn floats(gpu: &Gpu, v: &[f32]) -> Buffer {
    gpu.weights(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
}

/// A kernel to time: its name, the kernel, and by piece its bindings and workgroups.
struct Timed {
    name: String,
    kernel: ComputePipeline,
    runs: Vec<(BindGroup, (u32, u32, u32))>,
    /// The most pairs a column: the columns it is bound to.
    column: usize,
}

/// Each of `all` timed in turn, `rounds` rounds of a run of each piece after one untimed: by kernel and piece, the median in s.
fn times(gpu: &Gpu, all: &[Timed], rounds: usize) -> Vec<Vec<f64>> {
    let stamps = gpu.stamps(8);
    let pieces = all[0].runs.len();
    let mut seen = vec![vec![vec![]; pieces]; all.len()];
    for _ in 0..rounds {
        for (c, t) in all.iter().enumerate() {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            crate::kq::pass(&mut enc, &[(&t.kernel, &t.runs[0].0, t.runs[0].1)]);
            gpu.stamp(&mut enc, stamps, 0, Some(pieces as u32 + 1));
            for n in 0..pieces {
                crate::kq::pass(&mut enc, &[(&t.kernel, &t.runs[n].0, t.runs[n].1)]);
                gpu.stamp(&mut enc, stamps, n as u32 + 1, None);
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(stamps, pieces as u32 + 1);
            (0..pieces).for_each(|n| seen[c][n].push((at[n + 1] - at[n]) as f64 / 1e9));
        }
    }
    seen.into_iter().map(|t| t.into_iter().map(|mut v| { v.sort_by(f64::total_cmp); v[v.len() / 2] }).collect()).collect()
}

/// kbench xmany MODEL [ROUNDS] [SHAPE ...]: see the module's head.
pub fn many(path: &Path, rounds: usize, shapes: &[String]) {
    let began = std::time::Instant::now();
    let gpu = Gpu::new().expect("a GPU");
    let mut model = Model::open(path);
    let (cols, ff, count_of) = (model.cols, model.ff, model.experts);
    // KBENCH_GROUP=N: the model's N-th group of layers of the same packings (the head's line lists them), not its first.
    let group = std::env::var("KBENCH_GROUP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    let (kinds, layers) = model.groups.get(group).unwrap_or_else(|| panic!("KBENCH_GROUP={group}: the model has {} groups", model.groups.len())).clone();
    let all_kinds: Vec<[Kq; 3]> = model.groups.iter().flat_map(|(kinds, layers)| layers.iter().map(move |_| *kinds)).collect();
    let asked = match std::env::var("KEYHOLE_READ_SHAPES") {
        Ok(v) if v.is_empty() || v == "0" => None,
        Ok(v) => Some(v.parse::<kr::Asked>().unwrap_or_else(|e| panic!("KEYHOLE_READ_SHAPES: {e}"))),
        Err(_) => kr::of_card(gpu.vendor, &all_kinds).map(|v| v.parse::<kr::Asked>().expect("a card's own shapes")),
    };
    let layout = kk::Layout::new(cols, ff, kinds);
    let mut layer = vec![0u8; count_of * layout.bytes()];
    let mut laid = vec![0u8; if shapes.iter().any(|s| s.ends_with("/t")) { layer.len() } else { 0 }]; // and turned
    let mut file: Vec<Vec<u8>> = (0..3).map(|p| vec![0u8; model.matrix_bytes(kinds, p)]).collect();
    for e in 0..count_of {
        (0..3).for_each(|p| model.read(layers[0], e, p, &mut file[p]));
        kk::pack_expert([(&file[0], kinds[0]), (&file[1], kinds[1]), (&file[2], kinds[2])], cols, ff, &mut layer[e * layout.bytes()..][..layout.bytes()]);
        if !laid.is_empty() {
            crate::turned::turn_expert([(&file[0], kinds[0]), (&file[1], kinds[1]), (&file[2], kinds[2])], cols, ff, &mut laid[e * layout.bytes()..][..layout.bytes()]);
        }
    }
    let hot = buffer(&gpu, &emulate::words(&layer));
    let hot_turned = (!laid.is_empty()).then(|| buffer(&gpu, &emulate::words(&laid)));
    drop((layer, laid));
    let mut r = Rng::new(17);
    // The picks: KBENCH_TRACE=FILE:LAYER takes a routing trace's (tiers.rs Trace; a piece longer than the trace takes its
    // tokens again from the first), else 8 experts at random.
    let traced = std::env::var("KBENCH_TRACE").ok().map(|v| {
        let (file, layer) = v.rsplit_once(':').expect("KBENCH_TRACE=FILE:LAYER");
        let trace = keyhole_engine::tiers::Trace::read(Path::new(file)).expect("a routing trace");
        let layer: usize = layer.parse().expect("a layer");
        (trace, layer)
    });
    let picks: Vec<Vec<usize>> = (0..COUNTS[3])
        .map(|t| {
            if let Some((trace, layer)) = &traced {
                return trace.ids(t % trace.tokens, *layer).map(|id| id as usize % count_of).collect();
            }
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
    if let Some((trace, layer)) = &traced {
        println!("the picks of layer {layer} of a routing trace of {} tokens", trace.tokens);
    }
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
    let xrows: Vec<Buffer> = pieces.iter().map(|p| buffer(&gpu, &p.1)).collect();
    let pairs: Vec<usize> = pieces.iter().map(|p| p.1.len()).collect();
    let own = buffer(&gpu, &(0..pairs[3] as u32).collect::<Vec<u32>>());
    let x = emulate::inputs(COUNTS[3], cols, 5);
    let xb = floats(&gpu, &x);
    let act = emulate::inputs(pairs[3], ff, 6);
    let ab = floats(&gpu, &act);
    let out = gpu.storage((pairs[3] * cols.max(ff) * 4) as u64);
    let [gate_shape, down_shape] = kr::expert_shapes(asked.as_ref(), cols, ff);
    println!("{}: {}; the read's shapes {}; {rounds} rounds, the median; {:?} pairs in pieces of {:?}", gpu.name, path.file_name().map_or(String::new(), |f| f.to_string_lossy().into_owned()), asked.as_ref().map_or("as built".into(), |a| a.to_string()), pairs, *COUNTS);
    // By part (0 gate and up, 1 down): each kernel's name and its us a pair by piece (gate's counted twice, for up).
    let mut parts: [Vec<(String, Vec<f64>)>; 2] = [vec![], vec![]];
    for (part, kq, rows, inputs, at, read_shape) in [("up, which gate is like", kinds[1], ff, cols, layout.gate, gate_shape), ("down", kinds[2], cols, ff, 2 * layout.gate, down_shape)] {
        let down = part == "down";
        let xin = if down { &ab } else { &xb };
        let xr = |n: usize| if down { &own } else { &xrows[n] };
        let constants = vec![("ROWS", rows as f64), ("BLOCKS", (inputs / 256) as f64), ("AT", at as f64)];
        let col_buffers = |most: usize| -> Vec<(Buffer, u32)> { (0..4).map(|n| columns(n, most)).map(|c| (buffer(&gpu, &c), (c.len() / 4) as u32)).collect() };
        let mut all: Vec<Timed> = vec![];
        // The kernel as built, as the engine takes it (qwen4/quants.rs `by_rows`): a thread a row where gate and up
        // are IQ4_XS, else kquant_kernels::experts_many.
        let built: (String, usize, [u32; 2]) = match kinds[0] == Kq::Iq4xs {
            true => (rows_::experts_rows_for(kq, inputs, rows_::ROW_PAIRS), rows_::ROW_PAIRS, rows_::rows_tiles(rows)),
            false => {
                let (_, y, z) = kk::product_groups(rows, 1, kk::RE, 1);
                (kk::experts_many(kq), kk::te(), [y, z])
            }
        };
        let add = |name: String, source: String, most: usize, tiles: [u32; 2], all: &mut Vec<Timed>| {
            let hot = if name.ends_with("/t") { hot_turned.as_ref().expect("the experts turned") } else { &hot };
            let kernel = gpu.kernel_as(&source, &constants, !kr::uncleared(&source));
            let cb = col_buffers(most);
            let runs = (0..4).map(|n| (gpu.bind(&kernel, &[&cb[n].0, hot, xin, &out, xr(n)]), (cb[n].1, tiles[0], tiles[1]))).collect();
            all.push(Timed { name, kernel, runs, column: most });
        };
        match read_shape {
            Some(s) => add("the read's kernels".into(), kr::by_expert(kq, inputs, s), s.positions, kr::tiles(s, rows), &mut all),
            None => add("the read's kernels".into(), built.0.clone(), built.1, built.2, &mut all),
        }
        add("as built".into(), built.0.clone(), built.1, built.2, &mut all);
        for spec in shapes {
            let (which, shape) = spec.split_once(':').unwrap_or(("both", spec.as_str()));
            if (which == "gate" && down) || (which == "down" && !down) || which == "fused" {
                continue;
            }
            // "amd": the engine's shape on AMD's cards, in a piece shorter than kquant_many::LONG.
            let s: km::Many = if shape == "amd" { km::AMD } else { shape.parse().unwrap_or_else(|e| panic!("{e}")) };
            if !s.runs_on(&gpu.device.limits()) {
                panic!("{s}: {} bytes of workgroup memory, more than this card gives a workgroup", s.memory());
            }
            let source = km::kernel(kq, inputs, s);
            add(spec.clone(), if s.turned { crate::turned::source(kq, source) } else { source }, s.pairs, km::tiles(s, rows), &mut all);
        }
        // Every output of every pair of the piece of 2,048 against the read's kernel's.
        let want = read_back(&gpu, &[(&all[0].kernel, &all[0].runs[3].0, all[0].runs[3].1)], &out, pairs[3] * rows);
        let same: Vec<String> = all
            .iter()
            .map(|t| {
                let got = read_back(&gpu, &[(&t.kernel, &t.runs[3].0, t.runs[3].1)], &out, pairs[3] * rows);
                let alike = got.iter().zip(&want).filter(|(g, w)| g == w).count();
                if alike == want.len() { "the same bits".to_string() } else { format!("{alike} of {} the same", want.len()) }
            })
            .collect();
        let t = times(&gpu, &all, rounds);
        println!("{part} {} ({rows} x {inputs})", kq.name());
        for (c, timed) in all.iter().enumerate() {
            let line: Vec<String> = (0..4).map(|n| format!("{:>8.3} ms {:>5.2} T", t[c][n] * 1e3, (pairs[n] * rows * inputs) as f64 / t[c][n] / 1e12)).collect();
            println!("    {:<28}{}  ({} pairs a column; {})", timed.name, line.join(" "), timed.column, same[c]);
            parts[down as usize].push((timed.name.clone(), (0..4).map(|n| t[c][n] * if down { 1.0 } else { 2.0 } * 1e6 / pairs[n] as f64).collect()));
        }
    }
    // Gate and up in one kernel with the activation (fused:SHAPE), against the read's gate, up and many_act: every
    // activation of the piece of 2,048 held against theirs.
    let mut act_us = vec![0f64; 4];
    let fused: Vec<&String> = shapes.iter().filter(|s| s.starts_with("fused:")).collect();
    if !fused.is_empty() {
        let (kq, rows, inputs) = (kinds[0], ff, cols);
        assert_eq!(kinds[0], kinds[1], "gate and up of one packing");
        let constants = |at: usize| vec![("ROWS", rows as f64), ("BLOCKS", (inputs / 256) as f64), ("AT", at as f64)];
        let col_buffers = |most: usize| -> Vec<(Buffer, u32)> { (0..4).map(|n| columns(n, most)).map(|c| (buffer(&gpu, &c), (c.len() / 4) as u32)).collect() };
        let up_out = gpu.storage((pairs[3] * ff * 4) as u64);
        let (source, most, tiles) = match gate_shape {
            Some(s) => (kr::by_expert(kq, inputs, s), s.positions, kr::tiles(s, rows)),
            None => (rows_::experts_rows_for(kq, inputs, rows_::ROW_PAIRS), rows_::ROW_PAIRS, rows_::rows_tiles(rows)),
        };
        let cb = col_buffers(most);
        let gate_k = gpu.kernel_as(&source, &constants(0), !kr::uncleared(&source));
        let up_k = gpu.kernel_as(&source, &constants(layout.gate), !kr::uncleared(&source));
        let act_k = gpu.kernel(&keyhole_engine::qwen4_kernels::many_act(), &[("FF", ff as f64)]);
        let gate_run: Vec<(BindGroup, (u32, u32, u32))> = (0..4).map(|n| (gpu.bind(&gate_k, &[&cb[n].0, &hot, &xb, &out, &xrows[n]]), (cb[n].1, tiles[0], tiles[1]))).collect();
        let up_run: Vec<(BindGroup, (u32, u32, u32))> = (0..4).map(|n| (gpu.bind(&up_k, &[&cb[n].0, &hot, &xb, &up_out, &xrows[n]]), (cb[n].1, tiles[0], tiles[1]))).collect();
        let act_run: Vec<(BindGroup, (u32, u32, u32))> = (0..4).map(|n| (gpu.bind(&act_k, &[&out, &up_out]), ((ff / 64) as u32, pairs[n] as u32, 1))).collect();
        let want = read_back(&gpu, &[(&gate_k, &gate_run[3].0, gate_run[3].1), (&up_k, &up_run[3].0, up_run[3].1), (&act_k, &act_run[3].0, act_run[3].1)], &out, pairs[3] * rows);
        let mut all = vec![
            Timed { name: "the read's gate".into(), kernel: gate_k, runs: gate_run, column: most },
            Timed { name: "the read's up".into(), kernel: up_k, runs: up_run, column: most },
            Timed { name: "many_act".into(), kernel: act_k, runs: act_run, column: 0 },
        ];
        for spec in &fused {
            let s: km::Many = spec.trim_start_matches("fused:").parse().unwrap_or_else(|e| panic!("{e}"));
            let s = km::Many { fused: true, ..s };
            if !s.runs_on(&gpu.device.limits()) {
                panic!("{s}: {} bytes of workgroup memory, more than this card gives a workgroup", s.memory());
            }
            let source = km::kernel(kq, inputs, s);
            let kernel = gpu.kernel_as(&source, &[constants(0), vec![("UP", layout.gate as f64)]].concat(), !kr::uncleared(&source));
            let cb = col_buffers(s.pairs);
            let t = km::tiles(s, rows);
            let runs = (0..4).map(|n| (gpu.bind(&kernel, &[&cb[n].0, &hot, &xb, &out, &xrows[n]]), (cb[n].1, t[0], t[1]))).collect();
            all.push(Timed { name: spec.to_string(), kernel, runs, column: s.pairs });
        }
        let same: Vec<String> = all[3..]
            .iter()
            .map(|t| {
                let got = read_back(&gpu, &[(&t.kernel, &t.runs[3].0, t.runs[3].1)], &out, pairs[3] * rows);
                let alike = got.iter().zip(&want).filter(|(g, w)| g == w).count();
                if alike == want.len() { "the same bits".to_string() } else { format!("{alike} of {} the same", want.len()) }
            })
            .collect();
        let t = times(&gpu, &all, rounds);
        println!("gate and up {} ({rows} x {inputs}) with the activation", kq.name());
        for (c, timed) in all.iter().enumerate() {
            let line: Vec<String> = (0..4).map(|n| format!("{:>8.3} ms", t[c][n] * 1e3)).collect();
            println!("    {:<28}{}  ({} pairs a column{})", timed.name, line.join(" "), timed.column, if c >= 3 { format!("; {}", same[c - 3]) } else { String::new() });
        }
        act_us = (0..4).map(|n| t[2][n] * 1e6 / pairs[n] as f64).collect();
        for (c, spec) in fused.iter().enumerate() {
            parts[0].push((spec.to_string(), (0..4).map(|n| t[3 + c][n] * 1e6 / pairs[n] as f64 - act_us[n]).collect()));
        }
    }
    println!("gate, up, the activation and down, us a pair by piece {:?} (a shape of one part with the read's kernel for the other):", *COUNTS);
    let of = |part: usize, name: &str| parts[part].iter().find(|p| p.0 == name).or(parts[part].first()).map(|p| p.1.clone()).expect("timed");
    let mut names = vec!["the read's kernels".to_string(), "as built".to_string()];
    names.extend(shapes.iter().cloned());
    for name in names {
        let (g, d) = (of(0, &name), of(1, &name));
        println!("    {:<28}{}", name, (0..4).map(|n| format!("{:>9.3}", g[n] + d[n] + act_us[n])).collect::<String>());
    }
    println!("({:.0} s)", began.elapsed().as_secs_f64());
}
