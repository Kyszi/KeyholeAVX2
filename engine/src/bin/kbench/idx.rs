//! The indexer's scores and choice at a long context (`indexer`): qwen4_kernels.rs's IDX_SCORES
//! and IDX_SELECT against the kernels as they were at main b758312 (kept here verbatim), on
//! random pooled keys and queries, 12 layers as a token runs them.
//!
//! The bits: the new scores twice, and a run's rows against each position alone; the new choice
//! twice, against the old choice on the same scores and against the CPU's, also with CAP 64
//! (so that its rounds read the scores again) and on scores of other shapes (all 0, many ties,
//! spread bits, one size); and which blocks the old pair and the new pair choose.
//! The time: each layer's scores and choice behind 256 MiB of other reads, for runs of 1, 4 and
//! 8 positions; and the new choice cut short after each of its parts.
//!
//! What was tried on the way, at 131,000 positions, us for 12 layers (a run of 1): the scores a
//! tile of 64 blocks a thread each, each thread storing a key before its next load, 335 at
//! 32,000 for the old 161; the tile in workgroup memory, a thread a block and a head, tiles of
//! 64, 32 and 16 blocks: 461, 410, 431; workgroups that take every 160th or 320th tile and ask
//! for the next while they score one: 415, 414. The choice: 256 and 512 threads for 1,024; the
//! group sums by a thread's own loop over 32 (3 barriers for 22): 210 for 183; the bin's last
//! chosen score found by rank, a thread a kept score: 229 for 183; the 8 loads ahead written as
//! eight `let`s: 198 for 183.

use crate::model::{Rng, BLOCKS, SHORT};
use crate::step::encoder;
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::qwen4_kernels as k;
use wgpu::{Buffer, BufferUsages, ComputePipeline};

/// IDX_SCORES's and IDX_SELECT's whole sources (Pos and the kernel) as qwen4_kernels.rs had them
/// at main b758312: a thread a block for the scores, dispatched (ROW / 64, count).
const OLD_SCORES: &str = include_str!("scores_b758312.wgsl");
const OLD_SELECT: &str = include_str!("select_b758312.wgsl");

/// Pseudo-random floats in [-1, 1) from each word's index and a seed (warm.rs's FILL).
const FILL: &str = r#"
@group(0) @binding(0) var<storage, read_write> dst: array<f32>;
@group(0) @binding(1) var<uniform> seed: vec4<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let threads = groups.x * 256u;
    for (var i = id.x; i < arrayLength(&dst); i += threads) {
        var h = i * 0x9e3779b9u + seed.x;
        h ^= h >> 16u;
        h *= 0x7feb352du;
        h ^= h >> 15u;
        h *= 0x846ca68bu;
        h ^= h >> 16u;
        dst[i] = f32(h >> 8u) / 8388608.0 - 1.0;
    }
}
"#;

/// A plain read of a buffer (warm.rs's READ): 256 MiB of it before each layer leaves the card's
/// cache holding none of the layer's keys, as three linear layers between two of attention do.
const READ: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let threads = groups.x * 256u;
    var acc = vec4<u32>(0u);
    for (var i = id.x; i < arrayLength(&src); i += threads) {
        acc ^= src[i];
    }
    if (all(acc == vec4<u32>(0x9e3779b9u))) {
        out[0] = acc.x;
    }
}
"#;

fn words(gpu: &Gpu, b: &Buffer, n: usize) -> Vec<u32> {
    let staging = gpu.staging(n as u64 * 4);
    let mut enc = encoder(gpu);
    enc.copy_buffer_to_buffer(b, 0, &staging, 0, n as u64 * 4);
    gpu.queue.submit([enc.finish()]);
    let mut out = vec![];
    gpu.read(&[&staging], |_, back| out = back.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect());
    out
}

fn run(gpu: &Gpu, jobs: &[(&ComputePipeline, &[&Buffer], [u32; 3])]) {
    let mut enc = encoder(gpu);
    for (pipe, buffers, [x, y, z]) in jobs {
        let bind = gpu.bind(pipe, buffers);
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(*x, *y, *z);
    }
    gpu.queue.submit([enc.finish()]);
    gpu.wait();
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The chosen blocks as the CPU finds them: of a row's scores the `budget` best by their bits, of
/// equal ones the lower blocks, in order.
fn choose(row: &[u32], budget: usize) -> Vec<u32> {
    let mut best: Vec<u32> = (0..row.len() as u32).collect();
    best.sort_by(|&a, &b| row[b as usize].cmp(&row[a as usize]).then(a.cmp(&b)));
    let mut got = best[..budget].to_vec();
    got.sort();
    got
}

/// IDX_SELECT cut short (for its time alone) where `marker` begins: it writes a word and returns.
fn cut(marker: &str) -> String {
    let source = k::idx_select();
    assert!(source.contains(marker), "IDX_SELECT no longer has {marker:?}");
    source.replacen(marker, &format!("    if (pp.slot != 77u) {{\n        chosen[at * BUDGET] = digit.x;\n        return;\n    }}\n{marker}"), 1)
}

pub fn bench(pos: usize, rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let ctx = (pos + SHORT).next_multiple_of(64);
    let layers_n = 12;
    let f = |v: usize| v as f64;
    let fill = gpu.kernel(FILL, &[]);
    let mut seed = 100u32;
    let mut random = |floats: usize| -> Buffer {
        seed += 1;
        let b = gpu.storage(floats as u64 * 4);
        let s = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&s, 0, &[seed.to_le_bytes(), [0; 4], [0; 4], [0; 4]].concat());
        run(&gpu, &[(&fill, &[&b, &s], [1280, 1, 1])]);
        b
    };
    let pooled: Vec<Buffer> = (0..layers_n).map(|_| random(ctx / 4 * 128)).collect();
    let mut r = Rng::new(7);
    let ind: Vec<f32> = (0..SHORT * 4 * 128).map(|_| 2.0 * r.unit() - 1.0).collect();
    let iq = gpu.weights(bytes(&ind));
    let iq_one: Vec<Buffer> = (0..SHORT).map(|at| gpu.weights(bytes(&ind[at * 512..][..512]))).collect();
    let row = k::score_row(ctx);
    let budget = [("BUDGET", f(BLOCKS)), ("ROW", f(row))];
    let old_scores = gpu.kernel(OLD_SCORES, &budget);
    let old_select = gpu.kernel(OLD_SELECT, &budget);
    let new_scores = gpu.kernel(&k::idx_scores(), &budget);
    let new_select = gpu.kernel(&k::idx_select(), &budget);
    let small_select = gpu.kernel(&k::idx_select(), &[("BUDGET", f(BLOCKS)), ("ROW", f(row)), ("CAP", 64.0)]);
    let uniform = |at: usize, count: usize| {
        let b = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&b, 0, &k::pos(at, count));
        b
    };
    let scored = [gpu.storage((SHORT * row * 4) as u64), gpu.storage((SHORT * row * 4) as u64)];
    let chosen = [gpu.storage((SHORT * BLOCKS * 4) as u64), gpu.storage((SHORT * BLOCKS * 4) as u64)];
    let old_groups = |count: usize| [(row / 64) as u32, count as u32, 1];
    let new_groups = |count: usize| [(row / k::IDX_TILE) as u32, count as u32, 1];
    let blocks_at = |at: usize| (pos + at + 1) / 4;
    let rows_of = |w: &[u32], count: usize| -> Vec<u32> { (0..count).flat_map(|at| w[at * row..][..blocks_at(at)].to_vec()).collect() };

    let mut good = true;
    let pooled0 = &pooled[layers_n - 1];
    for count in [1usize, 4, 8] {
        let params = uniform(pos, count);
        run(&gpu, &[(&old_scores, &[&params, &iq, pooled0, &scored[0]], old_groups(count)), (&old_select, &[&params, &scored[0], &chosen[0]], [count as u32, 1, 1])]);
        let (old_s, old_c) = (rows_of(&words(&gpu, &scored[0], count * row), count), words(&gpu, &chosen[0], count * BLOCKS));
        run(&gpu, &[(&new_scores, &[&params, &iq, pooled0, &scored[1]], new_groups(count))]);
        let again = rows_of(&words(&gpu, &scored[1], count * row), count);
        let mut alone = vec![];
        for at in 0..count {
            let one = uniform(pos + at, 1);
            run(&gpu, &[(&new_scores, &[&one, &iq_one[at], pooled0, &scored[1]], new_groups(1))]);
            alone.extend(words(&gpu, &scored[1], blocks_at(at)));
        }
        run(&gpu, &[(&new_scores, &[&params, &iq, pooled0, &scored[1]], new_groups(count))]);
        let new_s = rows_of(&words(&gpu, &scored[1], count * row), count);
        // The choices on the new scores: new, again, with CAP 64, the old one.
        let mut picks = vec![];
        for pipe in [&new_select, &new_select, &small_select, &old_select] {
            run(&gpu, &[(pipe, &[&params, &scored[1], &chosen[1]], [count as u32, 1, 1])]);
            picks.push(words(&gpu, &chosen[1], count * BLOCKS));
        }
        let (mut from, mut cpu, mut bins) = (0, vec![], vec![]);
        for at in 0..count {
            let s = &new_s[from..][..blocks_at(at)];
            from += blocks_at(at);
            cpu.extend(choose(s, BLOCKS));
            let mut sorted = s.to_vec();
            sorted.sort_by(|a, b| b.cmp(a));
            bins.push(s.iter().filter(|&&v| v >> 19 == sorted[BLOCKS - 1] >> 19).count());
        }
        let differ = old_s.iter().zip(&new_s).filter(|(a, b)| a != b).count();
        let worst = old_s.iter().zip(&new_s).map(|(a, b)| ((f32::from_bits(*a) - f32::from_bits(*b)).abs() / f32::from_bits(*a).abs().max(1e-30)) as f64).fold(0.0, f64::max);
        println!(
            "a run of {count} at {pos}: the new scores twice the same {}, each position alone the same {}; {differ} of {} differ from the old, by at most {worst:.1e} of the score; the new choice twice the same {}, with CAP 64 the same {}, the old choice on the new scores the same {}, the CPU's the same {}; the old pair and the new chose the same blocks: {} (scores in the bin of the budget's last: {bins:?})",
            again == new_s,
            alone == new_s,
            new_s.len(),
            picks[1] == picks[0],
            picks[2] == picks[0],
            picks[3] == picks[0],
            cpu == picks[0],
            old_c == picks[0]
        );
        good &= again == new_s && alone == new_s && picks[1] == picks[0] && picks[2] == picks[0] && picks[3] == picks[0] && cpu == picks[0];
    }
    // The choice on scores of other shapes, written as they are, against the CPU's.
    let count = 4usize;
    let params = uniform(pos, count);
    let mut r = Rng::new(11);
    let top_n = blocks_at(0) as u64;
    let shapes: [(&str, Box<dyn Fn(&mut Rng) -> u32>); 6] = [
        ("all 0", Box::new(|_| 0)),
        ("half 0", Box::new(|r| if r.next() % 2 == 0 { 0 } else { (r.unit() * 4.0).to_bits() })),
        ("8 values", Box::new(|r| (1.0 + (r.next() % 8) as f32).to_bits())),
        ("spread bits", Box::new(|r| (r.next() as u32) & 0x7fff_ffff)),
        ("one size", Box::new(|r| (10.0 + r.unit() * 1e-3).to_bits())),
        ("a bin of about 1,500 at the top", Box::new(move |r| if r.next() % top_n < 1500 { (100.0 + r.unit() * 0.5).to_bits() } else { (r.unit() * 10.0).to_bits() })),
    ];
    for (name, shape) in &shapes {
        let s: Vec<u32> = (0..count * row).map(|_| shape(&mut r)).collect();
        let buf = gpu.weights(&s.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        let mut got = vec![];
        for pipe in [&old_select, &new_select, &small_select] {
            run(&gpu, &[(pipe, &[&params, &buf, &chosen[0]], [count as u32, 1, 1])]);
            got.push(words(&gpu, &chosen[0], count * BLOCKS));
        }
        let cpu: Vec<u32> = (0..count).flat_map(|at| choose(&s[at * row..][..blocks_at(at)], BLOCKS)).collect();
        let first_row = &s[..blocks_at(0)];
        let mut sorted = first_row.to_vec();
        sorted.sort_by(|a, b| b.cmp(a));
        let bin = first_row.iter().filter(|&&v| v >> 19 == sorted[BLOCKS - 1] >> 19).count();
        let equal = first_row.iter().filter(|&&v| v == sorted[BLOCKS - 1]).count();
        println!("the choice on scores {name} (the first position's bin of the budget's last holds {bin}, {equal} equal to it): old = CPU {}, new = CPU {}, new with CAP 64 = CPU {}", got[0] == cpu, got[1] == cpu, got[2] == cpu);
        good &= got[1] == cpu && got[2] == cpu;
    }
    println!("{}", if good { "ALL THE SAME" } else { "SOMETHING DIFFERS" });

    // The time: 12 layers, each after 256 MiB of other reads; a variant a pass, in turn.
    let read = gpu.kernel(READ, &[]);
    let flush_buf = gpu.storage(256 << 20);
    let out = gpu.storage(4);
    let stamps = 3 * layers_n as u32;
    let pool = gpu.stamps(stamps);
    let counts = [1usize, 4, 8];
    let params: Vec<Buffer> = counts.iter().map(|&c| uniform(pos, c)).collect();
    // Seconds of each layer's two kernels: the scores (new or old), then `select`.
    let pass_of = |c: usize, new: Option<&ComputePipeline>, select: &ComputePipeline| -> Vec<[f64; 2]> {
        let count = counts[c];
        let (sc, groups) = match new {
            Some(p) => (p, new_groups(count)),
            None => (&old_scores, old_groups(count)),
        };
        let mut enc = encoder(&gpu);
        for (l, keys) in pooled.iter().enumerate() {
            {
                let bind = gpu.bind(&read, &[&flush_buf, &out]);
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&read);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(1280, 1, 1);
            }
            gpu.stamp(&mut enc, pool, 3 * l as u32, (l == 0).then_some(stamps));
            let jobs: [(&ComputePipeline, Vec<&Buffer>, [u32; 3]); 2] = [(sc, vec![&params[c], &iq, keys, &scored[0]], groups), (select, vec![&params[c], &scored[0], &chosen[0]], [count as u32, 1, 1])];
            for (i, (pipe, buffers, [x, y, z])) in jobs.iter().enumerate() {
                let bind = gpu.bind(pipe, buffers);
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(*x, *y, *z);
                }
                gpu.stamp(&mut enc, pool, 3 * l as u32 + 1 + i as u32, None);
            }
        }
        gpu.queue.submit([enc.finish()]);
        gpu.wait();
        let at = gpu.stamped(pool, stamps);
        (0..layers_n).map(|l| [0, 1].map(|i| (at[3 * l + i + 1] as f64 - at[3 * l + i] as f64) / 1e9)).collect()
    };
    let mut t: Vec<Vec<[f64; 2]>> = vec![vec![]; 2 * counts.len()];
    for round in 0..rounds + 1 {
        for (i, kept) in t.iter_mut().enumerate() {
            let got = if i % 2 == 0 { pass_of(i / 2, None, &old_select) } else { pass_of(i / 2, Some(&new_scores), &new_select) };
            if round > 0 {
                kept.push([0, 1].map(|j| got.iter().map(|g| g[j]).sum::<f64>()));
            }
        }
    }
    let mb = (pos + 1) / 4 * 512;
    println!("the indexer at position {pos} (context {ctx}, {} blocks, {:.2} MB of pooled keys a layer): us for 12 layers, each after 256 MiB of other reads, medians of {rounds} rounds", (pos + 1) / 4, mb as f64 / 1e6);
    println!("{:<6} {:<8} {:>10} {:>8} {:>10} {:>10}", "run", "kernels", "scores", "GB/s", "choice", "both");
    for (i, kept) in t.iter().enumerate() {
        let col = |j: usize| {
            let mut x: Vec<f64> = kept.iter().map(|k| k[j]).collect();
            median(&mut x) * 1e6
        };
        let mut both: Vec<f64> = kept.iter().map(|k| k[0] + k[1]).collect();
        let s = col(0);
        println!("{:<6} {:<8} {:>10.1} {:>8.0} {:>10.1} {:>10.1}", counts[i / 2], ["old", "new"][i % 2], s, mb as f64 * 12.0 / s / 1e3, col(1), median(&mut both) * 1e6);
    }

    // The new choice's parts: cut short before its first read, before its first round's find,
    // before its second read, before its two later rounds, before its writing.
    let markers = [
        "    // The first round: every score's first digit",
        "    tallied(r);\n    workgroupBarrier();\n    find(lane, BINS, BUDGET);",
        "    let fits = many <= cap;",
        "    var lo = d1 << 19u;",
        "    if (lane == 0u) {\n        quick = ",
    ];
    let names = ["up to the first read", "up to the first find", "the first round", "up to the two later rounds", "up to the writing", "all of it"];
    let cuts: Vec<ComputePipeline> = markers.iter().map(|m| gpu.kernel(&cut(m), &budget)).chain([gpu.kernel(&k::idx_select(), &budget)]).collect();
    let mut t: Vec<Vec<f64>> = vec![vec![]; cuts.len()];
    for round in 0..rounds + 1 {
        for (v, kept) in t.iter_mut().enumerate() {
            let got = pass_of(0, Some(&new_scores), &cuts[v]);
            if round > 0 {
                kept.push(got.iter().map(|g| g[1]).sum());
            }
        }
    }
    println!("the new choice of a run of 1, cut short: us for 12 layers, medians of {rounds} rounds");
    for (v, kept) in t.iter_mut().enumerate() {
        println!("  {:<28} {:>10.1}", names[v], median(kept) * 1e6);
    }

    // The new scores of runs of 4 and 8 with SPREAD 0 (a workgroup always takes 4 positions), as
    // built, and SPREAD past every context (a workgroup always takes one): their bits against
    // the built kernel's, and their time.
    let spreads: Vec<(String, ComputePipeline)> = [0.0, 1024.0, 1e9]
        .iter()
        .map(|&s| (format!("SPREAD {s}"), gpu.kernel(&k::idx_scores(), &[("BUDGET", f(BLOCKS)), ("ROW", f(row)), ("SPREAD", s)])))
        .collect();
    for c in [1usize, 2] {
        let count = counts[c];
        let mut got = vec![];
        for (_, p) in &spreads {
            run(&gpu, &[(p, &[&params[c], &iq, pooled0, &scored[1]], new_groups(count))]);
            got.push(rows_of(&words(&gpu, &scored[1], count * row), count));
        }
        println!("a run of {count}: the scores with SPREAD 0 and past every context the same bits as built: {}, {}", got[0] == got[1], got[2] == got[1]);
        good &= got[0] == got[1] && got[2] == got[1];
    }
    let mut t: Vec<Vec<f64>> = vec![vec![]; 2 * spreads.len()];
    for round in 0..rounds + 1 {
        for (v, kept) in t.iter_mut().enumerate() {
            let got = pass_of(1 + v / spreads.len(), Some(&spreads[v % spreads.len()].1), &new_select);
            if round > 0 {
                kept.push(got.iter().map(|g| g[0]).sum());
            }
        }
    }
    println!("the new scores by SPREAD: us for 12 layers, medians of {rounds} rounds");
    for (v, kept) in t.iter_mut().enumerate() {
        println!("  a run of {}, {:<18} {:>10.1}", counts[1 + v / spreads.len()], spreads[v % spreads.len()].0, median(kept) * 1e6);
    }
    println!("{}", if good { "ALL THE SAME" } else { "SOMETHING DIFFERS" });
}

/// The indexer of a long run (`indexerlong [COUNT] [ROUNDS]`): a piece of COUNT positions at
/// 4,096, 65,536, 131,072, 196,608 and 261,120 positions of a context of 262,144, on random
/// pooled keys and queries. At each place IDX_SCORES as the engine dispatches it and
/// IDX_SCORES_LONG (long_scores.rs), their words compared at every position and block the run's
/// rows hold; and the time of each, and of IDX_SELECT on those scores, each after 256 MiB of
/// other reads (the keys a layer of attention finds are not in the card's cache): ms a layer,
/// medians of ROUNDS.
pub fn long(count: usize, rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let ctx = 262_144;
    let f = |v: usize| v as f64;
    let fill = gpu.kernel(FILL, &[]);
    let random = |seed: u32, floats: usize| -> Buffer {
        let b = gpu.storage(floats as u64 * 4);
        let s = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&s, 0, &[seed.to_le_bytes(), [0; 4], [0; 4], [0; 4]].concat());
        run(&gpu, &[(&fill, &[&b, &s], [1280, 1, 1])]);
        b
    };
    // Copies of the keys, one after another in the timed runs: one kernel's keys, 33 MB at the full context, are still in the
    // card's cache of 64 MB behind the 256 MiB read after it, and the next kernel's would come from there.
    let pooleds: Vec<Buffer> = (0..8).map(|_| random(201, ctx / 4 * 128)).collect();
    let pooled = &pooleds[0];
    let turn = std::cell::Cell::new(0usize);
    let next = || {
        turn.set(turn.get() + 1);
        &pooleds[turn.get() % pooleds.len()]
    };
    let iq = random(202, count * 4 * 128);
    let row = k::score_row(ctx);
    let budget = [("BUDGET", f(BLOCKS)), ("ROW", f(row))];
    let mut kernels = vec![
        (gpu.kernel(&k::idx_scores(), &budget), [(row / k::IDX_TILE) as u32, count as u32, 1]),
        (gpu.kernel(&k::idx_scores_long(), &budget), [(row / k::LONG_WG) as u32, count.div_ceil(k::LONG_PER) as u32, 1]),
    ];
    // KBENCH_LONG=FORM,...: IDX_SCORES_LONG in other forms beside it (`long_form`).
    let forms: Vec<String> = std::env::var("KBENCH_LONG").map_or(vec![], |v| v.split(',').map(String::from).collect());
    for form in &forms {
        if let Some(per) = form.strip_prefix('p').and_then(|p| p.parse::<usize>().ok()) {
            kernels.push((gpu.kernel(&k::idx_scores_short(per), &budget), [count.div_ceil(per) as u32, (row / k::LONG_WG) as u32, 1]));
            continue;
        }
        let source = long_form(form).unwrap_or_else(|| panic!("KBENCH_LONG: no form {form}"));
        if let Some(dir) = std::env::var_os("KBENCH_SOURCE") {
            std::fs::write(std::path::Path::new(&dir).join(format!("long-{form}.wgsl")), &source).expect("writing the source");
        }
        kernels.push((gpu.kernel(&source, &budget), [(row / k::LONG_WG) as u32, count.div_ceil(k::LONG_PER) as u32, 1]));
    }
    let select = gpu.kernel(&k::idx_select(), &budget);
    let scored: Vec<Buffer> = kernels.iter().map(|_| gpu.storage((count * row * 4) as u64)).collect();
    let chosen = gpu.storage((count * BLOCKS * 4) as u64);
    let (read, flush, out) = (gpu.kernel(READ, &[]), gpu.storage(256 << 20), gpu.storage(4));
    let pool = gpu.stamps(6);
    let mut good = true;
    for pos in [4096usize, 65_536, 131_072, 196_608, 261_120] {
        let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&params, 0, &k::pos(pos, count));
        // The words: each kernel into cleared rows, compared where a position sees more blocks
        // than the budget, at every block it sees.
        let mut enc = encoder(&gpu);
        scored.iter().for_each(|s| enc.clear_buffer(s, 0, None));
        gpu.queue.submit([enc.finish()]);
        for (i, (pipe, groups)) in kernels.iter().enumerate() {
            run(&gpu, &[(pipe, &[&params, &iq, pooled, &scored[i]], *groups)]);
        }
        let a = words(&gpu, &scored[0], count * row);
        let (mut compared, mut differs) = (0usize, vec![0usize; kernels.len()]);
        for (i, differ) in differs.iter_mut().enumerate().skip(1) {
            let b = words(&gpu, &scored[i], count * row);
            compared = 0;
            for at in 0..count {
                let blocks = (pos + at + 1) / 4;
                if blocks > BLOCKS {
                    compared += blocks;
                    *differ += a[at * row..][..blocks].iter().zip(&b[at * row..][..blocks]).filter(|(x, y)| x != y).count();
                }
            }
        }
        let differ = differs[1];
        good &= differs.iter().all(|&d| d == 0);
        // The time: each kernel after a flush of the cache, timed alone.
        let mut t: Vec<[f64; 3]> = vec![];
        let mut form_t: Vec<Vec<f64>> = vec![vec![]; forms.len()];
        for round in 0..rounds + 1 {
            let mut enc = encoder(&gpu);
            let jobs: [(&ComputePipeline, Vec<&Buffer>, [u32; 3]); 3] = [
                (&kernels[0].0, vec![&params, &iq, next(), &scored[0]], kernels[0].1),
                (&kernels[1].0, vec![&params, &iq, next(), &scored[1]], kernels[1].1),
                (&select, vec![&params, &scored[1], &chosen], [count as u32, 1, 1]),
            ];
            for (i, (pipe, buffers, groups)) in jobs.iter().enumerate() {
                for (p, b, g, timed) in [(&read, vec![&flush, &out], [1280u32, 1, 1], false), (*pipe, buffers.clone(), *groups, true)] {
                    let bind = gpu.bind(p, &b);
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(p);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(g[0], g[1], g[2]);
                    drop(pass);
                    gpu.stamp(&mut enc, pool, 2 * i as u32 + timed as u32, (i == 0 && !timed).then_some(6));
                }
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(pool, 6);
            if round > 0 {
                t.push([0, 1, 2].map(|i| (at[2 * i + 1] as f64 - at[2 * i] as f64) / 1e6));
            }
            for (f, (pipe, groups)) in kernels.iter().enumerate().skip(2) {
                let mut enc = encoder(&gpu);
                for (p, b, g, timed) in [(&read, vec![&flush, &out], [1280u32, 1, 1], false), (pipe, vec![&params, &iq, next(), &scored[f]], *groups, true)] {
                    let bind = gpu.bind(p, &b);
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(p);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(g[0], g[1], g[2]);
                    drop(pass);
                    gpu.stamp(&mut enc, pool, timed as u32, (!timed).then_some(2));
                }
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                let at = gpu.stamped(pool, 2);
                if round > 0 {
                    form_t[f - 2].push((at[1] as f64 - at[0] as f64) / 1e6);
                }
            }
        }
        let col = |j: usize| median(&mut t.iter().map(|r| r[j]).collect::<Vec<f64>>());
        let fmas = (0..count).map(|at| (pos + at + 1) / 4).filter(|&b| b > BLOCKS).sum::<usize>() as f64 * 512.0;
        println!(
            "a run of {count} at {pos}: IDX_SCORES_LONG's words against IDX_SCORES's: {differ} of {compared} differ; ms a layer: IDX_SCORES {:.3} ({:.1} T multiply-adds a second), IDX_SCORES_LONG {:.3} ({:.1} T), IDX_SELECT {:.3}",
            col(0),
            fmas / col(0) / 1e9,
            col(1),
            fmas / col(1) / 1e9,
            col(2)
        );
        for (f, form) in forms.iter().enumerate() {
            let ms = median(&mut form_t[f]);
            println!("    {form}: {} of {compared} words differ; {ms:.3} ms ({:.1} T)", differs[f + 2], fmas / ms / 1e9);
        }
    }
    println!("{}", if good { "ALL THE SAME" } else { "SOMETHING DIFFERS" });
}

/// IDX_SCORES_LONG in another form, by name (beside `pN`, k::idx_scores_short with N positions a workgroup): `bN`, each head's queries asked for N vec4 at a time before the
/// multiply-adds that take them (the same chains in the same order).
fn long_form(name: &str) -> Option<String> {
    let base = k::idx_scores_long();
    let n: usize = name.strip_prefix('b')?.parse().ok()?;
    assert!(32 % n == 0);
    let chains: String = (0..4).rev().map(|g| format!("            d{g} = dot4(iq[q + {}u], k0, d{g});\n", 32 * g)).collect();
    let first = (0..4).rev().flat_map(|g| (0..32).map(move |k| (g, k))).map(|(g, k)| format!("            d{g} = dot4(iq[q + {}u], k{k}, d{g});\n", 32 * g + k)).collect::<String>();
    assert!(base.contains(&first) && !chains.is_empty());
    let mut batched = String::new();
    for g in (0..4).rev() {
        for start in (0..32).step_by(n) {
            batched += "            {\n";
            batched += &(start..start + n).map(|k| format!("            let a{k} = iq[q + {}u];\n", 32 * g + k)).collect::<String>();
            batched += &(start..start + n).map(|k| format!("            d{g} = dot4(a{k}, k{k}, d{g});\n")).collect::<String>();
            batched += "            }\n";
        }
    }
    Some(base.replace(&first, &batched))
}
