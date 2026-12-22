//! The VRAM experts with their rows turned (kquant_kernels::turn's layout, for IQ4_XS and Q4_K), priced: nothing of the
//! engine takes them so.
//!
//!   kbench kqturned MODEL TRACE [LAYER] [ROUNDS] [IN+DOWN ...]   a short run's VRAM experts on real routing, read cold (as
//!                                         kq.rs `runs` has them: eight layers' experts, windows of consecutive tokens), runs
//!                                         of 1, 2, 4 and 8 positions: today's kernels, against each expert a run picked read
//!                                         once by kquant_many's kernels: the run's columns found on the GPU
//!                                         (kquant_kernels::run_columns), gate and up in one with the activation, down, the
//!                                         weighted sum. IN and DOWN: kquant_many's shapes, P for the run's positions, "/t"
//!                                         behind a shape whose matrix lies turned; DOWN "today": the engine's own down. Every word of the sums is held against
//!                                         today's. And what laying an expert out so costs the CPU.
//!
//! `kbench xmany` takes "/t" behind a shape as well (a piece's experts by expert).

use crate::kq::{Model, USED};
use crate::step::timed;
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::kernels::routed;
use keyhole_engine::kquant_kernels as kk;
use keyhole_engine::kquant_many::{self as km, Many};
use keyhole_engine::kquant_reads::uncleared;
use keyhole_engine::kquant_wide::{self as kw, Wide};
use keyhole_engine::kquants::Kq;
use std::path::Path;
use std::time::Instant;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

/// A block's vec4 in the matrix's first part and where they begin in the file's block; and, of IQ4_XS, the bytes before them,
/// which go to its second part.
fn form(kq: Kq) -> (usize, usize) {
    match kq {
        Kq::Iq4xs => (8, 8),
        Kq::Q4k => (9, 0),
        _ => panic!("{}: IQ4_XS and Q4_K alone are turned here", kq.name()),
    }
}

/// A matrix as the file stores it into VRAM's layout with each TURN rows side by side: vec4 v of block b of 64 rows one
/// after another; IQ4_XS's 8 bytes of a block's scales likewise, behind the codes.
fn turn(kq: Kq, src: &[u8], rows: usize, cols: usize, dst: &mut [u8]) {
    let ((vec4s, from), blocks, one) = (form(kq), cols / 256, kq.block_bytes());
    assert!(rows % kk::TURN == 0 && src.len() == rows * blocks * one);
    let (bodies, tails) = dst.split_at_mut(rows * blocks * vec4s * 16);
    for tile in 0..rows / kk::TURN {
        for b in 0..blocks {
            let to = &mut bodies[(tile * blocks + b) * vec4s * kk::TURN * 16..][..vec4s * kk::TURN * 16];
            for r in 0..kk::TURN {
                let block = &src[((tile * kk::TURN + r) * blocks + b) * one..][..one];
                for v in 0..vec4s {
                    to[(v * kk::TURN + r) * 16..][..16].copy_from_slice(&block[from + v * 16..][..16]);
                }
                if from > 0 {
                    tails[((tile * blocks + b) * kk::TURN + r) * from..][..from].copy_from_slice(&block[..from]);
                }
            }
        }
    }
}

/// kquant_kernels::pack_expert with each matrix turned.
pub fn turn_expert(matrices: [(&[u8], Kq); 3], cols: usize, ff: usize, dst: &mut [u8]) {
    let layout = kk::Layout::new(cols, ff, matrices.map(|m| m.1));
    let (gate_up, down) = dst.split_at_mut(32 * layout.gate);
    let (gate, up) = gate_up.split_at_mut(16 * layout.gate);
    turn(matrices[0].1, matrices[0].0, ff, cols, gate);
    turn(matrices[1].1, matrices[1].0, ff, cols, up);
    let used = kk::vram_bytes(matrices[2].1, cols, ff);
    turn(matrices[2].1, matrices[2].0, cols, ff, &mut down[..used]);
}

fn swaps(source: String, swaps: &[(&str, &str)]) -> String {
    swaps.iter().fold(source, |source, (from, to)| {
        assert!(source.contains(from), "the kernel no longer has {from:?}");
        source.replace(from, to)
    })
}

/// A kernel's source for a matrix `turn` laid out: its `unit` finds its words there.
pub fn source(kq: Kq, source: String) -> String {
    match kq {
        Kq::Iq4xs => swaps(source, &[("let b = r * blocks + u / 8u;", "let b = (r / 64u * blocks + u / 8u) * 64u + r % 64u; // turned"), ("w[m + b * 8u + s]", "w[m + (r / 64u * blocks + u / 8u) * 512u + s * 64u + r % 64u]")]),
        Kq::Q4k => swaps(source, &[("let at = m + (r * blocks + u / 8u) * 9u;", "let at = m + (r / 64u * blocks + u / 8u) * 576u + r % 64u; // turned"), ("w[at + 1u + u % 8u]", "w[at + (1u + u % 8u) * 64u]")]),
        _ => panic!("{}: IQ4_XS and Q4_K alone are turned here", kq.name()),
    }
}

/// A dispatch's workgroups: given, or from a window's arguments at a byte.
#[derive(Clone, Copy)]
enum Grid {
    Given(u32, u32, u32),
    From(usize, u64),
}

/// What the CPU takes to lay an expert out, one thread, over 64 experts of a layer: as today, and turned.
fn packing(model: &mut Model, layer: usize, kinds: [Kq; 3], layout: kk::Layout) {
    const N: usize = 64;
    let files: Vec<Vec<Vec<u8>>> = (0..N)
        .map(|e| {
            (0..3)
                .map(|p| {
                    let mut m = vec![0u8; model.matrix_bytes(kinds, p)];
                    model.read(layer, e, p, &mut m);
                    m
                })
                .collect()
        })
        .collect();
    let mut out = vec![0u8; N * layout.bytes()];
    let (cols, ff) = (model.cols, model.ff);
    let mut us = [vec![], vec![]];
    for _ in 0..7 {
        for (way, us) in us.iter_mut().enumerate() {
            let t = Instant::now();
            for (f, to) in files.iter().zip(out.chunks_exact_mut(layout.bytes())) {
                let matrices = [(&f[0][..], kinds[0]), (&f[1][..], kinds[1]), (&f[2][..], kinds[2])];
                if way == 0 { kk::pack_expert(matrices, cols, ff, to) } else { turn_expert(matrices, cols, ff, to) }
            }
            us.push(t.elapsed().as_secs_f64() * 1e6 / N as f64);
        }
    }
    let [a, b] = us.map(|v| crate::cpu::median(&v));
    println!("an expert of {:.2} MB laid out by one thread: {a:.0} us as today, {b:.0} turned", layout.bytes() as f64 / 1e6);
}

/// kbench kqturned: see the module's head.
pub fn runs(path: &Path, trace: &Path, layer: usize, rounds: usize, asked: &[String]) {
    let began = Instant::now();
    let gpu = Gpu::new().expect("a GPU");
    let stamps = gpu.stamps(2);
    let mut model = Model::open(path);
    let (cols, ff, experts) = (model.cols, model.ff, model.experts);
    let (kinds, _) = model.groups.iter().find(|(_, l)| l.contains(&layer)).cloned().expect("the layer in the file");
    let layout = kk::Layout::new(cols, ff, kinds);
    packing(&mut model, layer, kinds, layout);
    let mut file: Vec<Vec<u8>> = (0..3).map(|p| vec![0u8; model.matrix_bytes(kinds, p)]).collect();
    // [layer of the eight]: its experts as today, and turned.
    let hots: Vec<[Buffer; 2]> = (layer..layer + 8)
        .map(|l| {
            let mut all = [vec![0u8; experts * layout.bytes()], vec![0u8; experts * layout.bytes()]];
            for e in 0..experts {
                file.iter_mut().enumerate().for_each(|(p, m)| model.read(l, e, p, m));
                let matrices = [(&file[0][..], kinds[0]), (&file[1][..], kinds[1]), (&file[2][..], kinds[2])];
                let at = e * layout.bytes()..(e + 1) * layout.bytes();
                kk::pack_expert(matrices, cols, ff, &mut all[0][at.clone()]);
                turn_expert(matrices, cols, ff, &mut all[1][at]);
            }
            all.map(|a| gpu.weights(&a))
        })
        .collect();
    let t = std::fs::read(trace).expect("the routing trace");
    let word = |i: usize| u32::from_le_bytes(t[4 * i..4 * i + 4].try_into().unwrap()) as usize;
    let (layers, tokens, used) = (word(0), word(1), word(2));
    assert!(word(3) == experts && experts <= 256 && used == USED && layer + 8 <= layers, "a trace of this model's routing");
    let picks = |token: usize, l: usize| -> Vec<u32> { t[16 + (token * layers + l) * used..][..used].iter().map(|&e| e as u32).collect() };
    const WINDOWS: usize = 64;
    println!("{}: layers {layer} to {}, gate and up {}, down {}; {WINDOWS} runs of consecutive tokens, us a layer on the GPU's clock (the median of {rounds} rounds, each the best of 3; loaded in {:.0} s)", gpu.name, layer + 7, kinds[0].name(), kinds[2].name(), began.elapsed().as_secs_f64());
    let constants = layout.constants(cols, ff);
    let make = |source: &str, constants: &[(&'static str, f64)]| gpu.kernel_as(source, constants, !uncleared(source));
    // Today's, as the engine has them on this card (kquant_wide::of_card), the positions together.
    let own: kw::Asked = kw::of_card(gpu.vendor).parse().expect("a card's own");
    let [win, wout]: [Wide; 2] = [own.of(kinds[0], false).expect("a shape of gate and up"), own.of(kinds[2], true).expect("a shape of down")];
    let (today_in, today_out) = (make(&kw::experts_in(kinds[0], cols, win, true), &constants), make(&kw::experts_out(kinds[2], ff, wout), &constants));
    let weighted = make(&kk::run_weighted_taken(), &[("COLS", cols as f64)]);
    let xin = gpu.weights(bytes(&crate::cpu::floats(8 * cols, 3)));
    let (act, downs, mix) = (gpu.storage((96 * ff * 4) as u64), gpu.storage((96 * cols * 4) as u64), gpu.storage((8 * cols * 4) as u64));
    let tables: Vec<[Buffer; 3]> = (0..WINDOWS).map(|_| [gpu.storage(96 * 16), gpu.storage(96 * 4), gpu.storage(96 * 4)]).collect();
    let args: Vec<Buffer> = (0..WINDOWS).map(|_| gpu.buffer(32, BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST)).collect();
    let default = ["Px1x512/w8/t+Px1x256/w4/t", "Px1x256/w4/t+Px1x128/w2/t", "Px1x128/w2/t+Px1x64/t", "Px1x1024/w16/t+Px1x512/w8/t", "Px1x512/w8/altA/t+Px1x256/w4/altA/t", "Px1x256/w4/altA/t+Px1x128/w2/altA/t", "Px1x512/w8/altA+Px1x256/w4/altA"].map(String::from).to_vec();
    let specs = if asked.is_empty() { default } else { asked.to_vec() };
    for count in [1usize, 2, 4, 8] {
        let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.load(&pos, 0, &keyhole_engine::qwen4_kernels::pos(0, count));
        let (mut pairs, mut distinct) = (0usize, 0usize);
        let routeds: Vec<Buffer> = (0..WINDOWS)
            .map(|k| {
                let mut seen: Vec<u32> = vec![];
                let v: Vec<u8> = (0..count)
                    .flat_map(|p| {
                        let mine = picks(k * tokens / WINDOWS + p, layer + k % 8);
                        pairs += mine.len();
                        mine.iter().for_each(|e| if !seen.contains(e) { seen.push(*e) });
                        routed(&mine, &(0..mine.len()).map(|j| 1.0 / (1.5 + j as f32 + p as f32 * 0.37)).collect::<Vec<f32>>()).to_vec()
                    })
                    .collect();
                distinct += seen.len();
                gpu.weights(&v)
            })
            .collect();
        // A case: its name, its kernels, and each window's dispatches: its part (0 gate and up, 1 down), kernel, bindings, grid.
        struct Case {
            name: String,
            kernels: Vec<ComputePipeline>,
            windows: Vec<Vec<(usize, usize, BindGroup, Grid)>>,
        }
        let mut cases: Vec<Case> = vec![];
        {
            let kernels = vec![today_in.clone(), today_out.clone()];
            let windows = routeds
                .iter()
                .enumerate()
                .map(|(k, r)| {
                    let hot = &hots[k % 8][0];
                    vec![
                        (0, 0, gpu.bind(&kernels[0], &[r, hot, &xin, &act]), Grid::Given(USED as u32, count as u32, (ff / win.rows_a_group()) as u32)),
                        (1, 1, gpu.bind(&kernels[1], &[r, hot, &act, &mix]), Grid::Given((cols / wout.rows) as u32, count as u32, 1)),
                    ]
                })
                .collect();
            cases.push(Case { name: format!("today's {win}+{wout}"), kernels, windows });
        }
        for spec in &specs {
            let few = if count == 8 { 2 } else { 1 };
            if spec.contains("altA") && count <= few {
                continue;
            }
            let name = spec.replace('P', &count.to_string()).replace("altA", &format!("alt{few}"));
            let (a, b) = name.split_once('+').expect("IN+DOWN");
            let own_down = b == "today";
            let [sin, sdown] = [a, if own_down { a } else { b }].map(|s| s.parse::<Many>().unwrap_or_else(|e| panic!("{e}")));
            let sin = Many { fused: true, ..sin };
            assert!(sin.runs_on(&gpu.device.limits()) && sdown.runs_on(&gpu.device.limits()), "{name}: more than this card has");
            // A pair's x is its position's: run_columns gives 12 times the position and the pick. Down's input is the pair's own row.
            let source_in = km::kernel(kinds[0], cols, sin).replace("n - 1u)] * (BLOCKS * 64u);", "n - 1u)] / 12u * (BLOCKS * 64u);");
            let source_down = km::kernel(kinds[2], ff, sdown).replace("xrow[first + min(", "(first + min(").replace("n - 1u)] * (BLOCKS * 64u);", "n - 1u)) * (BLOCKS * 64u);");
            assert!(source_in.contains("/ 12u * (BLOCKS") && !source_down.contains("xrow["), "kquant_many reads its inputs otherwise");
            // For today's down each activation goes where today's gate and up put it: at its pair's row.
            let source_in = if own_down { (0..sin.pairs).fold(source_in, |s, t| s.replace(&format!("y[(first + {t}u) * ROWS + row0]"), &format!("y[xrow[first + {t}u] * ROWS + row0]"))) } else { source_in };
            // The grid's x is the matrix's tiles, given here: a kernel that asks for its grid in an indirect dispatch reads
            // it from memory as each wave starts, and wgpu checks every such dispatch through one buffer of its own, so that
            // late waves read the next dispatch's (whole positions came out wrong, more of them with more waves).
            let given = |text: String, tiles: u32| swaps(text, &[("group.x + groups.x * group.y", &format!("group.x + {tiles}u * group.y")), ("@builtin(num_workgroups) groups: vec3<u32>, ", "")]);
            let lay = |s: &Many, kq: Kq, text: String| if s.turned { source(kq, text) } else { text };
            let tiles = [km::tiles(sin, ff)[0], km::tiles(sdown, cols)[0]];
            let columns = swaps(kk::run_columns_zero(), &[("        dispatch[2] = 1u;\n", &format!("        dispatch[2] = 1u;\n        dispatch[3] = {}u;\n        dispatch[4] = experts;\n        dispatch[5] = 1u;\n", tiles[1]))]);
            let kernels = vec![
                make(&columns, &[("EXPERT", layout.expert as f64), ("GROUPS", tiles[0] as f64)]),
                make(&lay(&sin, kinds[0], given(source_in, tiles[0])), &[("ROWS", ff as f64), ("BLOCKS", (cols / 256) as f64), ("AT", 0.0), ("UP", layout.gate as f64)]),
                make(&lay(&sdown, kinds[2], given(source_down, tiles[1])), &[("ROWS", cols as f64), ("BLOCKS", (ff / 256) as f64), ("AT", (2 * layout.gate) as f64)]),
                weighted.clone(),
                today_out.clone(),
            ];
            let windows = routeds
                .iter()
                .enumerate()
                .map(|(k, r)| {
                    let (hot_in, hot_down, [cs, xrow, take]) = (&hots[k % 8][sin.turned as usize], &hots[k % 8][sdown.turned as usize], &tables[k]);
                    let mut steps = vec![
                        (0, 0, gpu.bind(&kernels[0], &[&pos, r, cs, xrow, take, &args[k]]), Grid::Given(1, 1, 1)),
                        (0, 1, gpu.bind(&kernels[1], &[cs, hot_in, &xin, &act, xrow]), Grid::From(k, 0)),
                    ];
                    if own_down {
                        steps.push((1, 4, gpu.bind(&kernels[4], &[r, &hots[k % 8][0], &act, &mix]), Grid::Given((cols / wout.rows) as u32, count as u32, 1)));
                        return steps;
                    }
                    steps.extend([
                        (1, 2, gpu.bind(&kernels[2], &[cs, hot_down, &act, &downs]), Grid::From(k, 12)),
                        (1, 3, gpu.bind(&kernels[3], &[r, &downs, &mix, take]), Grid::Given((cols / 64) as u32, count as u32, 1)),
                    ]);
                    steps
                })
                .collect();
            cases.push(Case { name, kernels, windows });
        }
        let encode = |enc: &mut wgpu::CommandEncoder, case: &Case, steps: &[&(usize, usize, BindGroup, Grid)]| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (_, kernel, bind, grid) in steps {
                pass.set_pipeline(&case.kernels[*kernel]);
                pass.set_bind_group(0, bind, &[]);
                match grid {
                    Grid::Given(x, y, z) => pass.dispatch_workgroups(*x, *y, *z),
                    Grid::From(k, at) => pass.dispatch_workgroups_indirect(&args[*k], *at),
                }
            }
        };
        let sums = |case: &Case| -> Vec<u32> {
            let mut all = vec![];
            for steps in &case.windows {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                encode(&mut enc, case, &steps.iter().collect::<Vec<_>>());
                let mut out = vec![0f32; count * cols];
                gpu.finish(enc, &mix, &gpu.staging((count * cols * 4) as u64), &mut out);
                all.extend(out.iter().map(|v| v.to_bits()));
            }
            all
        };
        let want = sums(&cases[0]);
        assert!(want.iter().any(|&w| w != 0), "today's kernels leave nothing");
        let alike: Vec<usize> = cases.iter().map(|c| sums(c).iter().zip(&want).filter(|(a, b)| a == b).count()).collect();
        let mut times = vec![[vec![], vec![], vec![]]; cases.len()];
        for _ in 0..rounds {
            for (c, case) in cases.iter().enumerate() {
                for part in 0..3 {
                    let steps: Vec<&(usize, usize, BindGroup, Grid)> = case.windows.iter().flatten().filter(|s| part == 2 || s.0 == part).collect();
                    times[c][part].push(timed(&gpu, stamps, 3, |enc| encode(enc, case, &steps)).0 * 1e6 / WINDOWS as f64);
                }
            }
        }
        let bytes_us = distinct as f64 / WINDOWS as f64 * layout.bytes() as f64 / 540e9 * 1e6;
        println!("a run of {count}: {:.1} pairs, {:.1} experts a layer, {bytes_us:.1} us of bytes at 540 GB/s", pairs as f64 / WINDOWS as f64, distinct as f64 / WINDOWS as f64);
        for (c, case) in cases.iter().enumerate() {
            let [a, b, both] = [0, 1, 2].map(|p| crate::cpu::median(&times[c][p]));
            let bits = if alike[c] == want.len() { "the same bits".to_string() } else { format!("NOT THE BITS: {} of {} words the same", alike[c], want.len()) };
            println!("    {:<46} gate and up {a:>6.1}, down {b:>6.1}, both {both:>6.1}   {bits}", case.name);
        }
    }
    println!("({:.0} s)", began.elapsed().as_secs_f64());
}
