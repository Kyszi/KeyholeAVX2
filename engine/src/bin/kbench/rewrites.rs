//! Rewritten kernels, each beside what it would replace in qwen4_kernels.rs, and their checks:
//! the time of each on this card and its bits against the kernel it replaces, on random inputs.

use crate::model::{filled, Fill, Rng};
use keyhole_engine::gpu::Gpu;
use keyhole_engine::{kernels, qwen4_kernels as k};
use wgpu::Buffer;

/// The step's Q8_0 product (qwen4_kernels PRODUCT with one row and one position a workgroup)
/// with G rows a workgroup of 64 G threads: each 64 threads walk and add up their row exactly
/// as PRODUCT's 64 do (the same start, the same words to each thread, the same fma, the same
/// tree), so every output has PRODUCT's bits. Dispatch (count, 256, ceil(ROWS / G / 256)).
const Q8_WIDE: &str = r#"
struct Pos {
    pos: u32,
    count: u32,
    pad0: u32,
    pad1: u32,
}

fn dot4(a: vec4<f32>, b: vec4<f32>, c: f32) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, c))));
}

override ROWS: u32;
override BLOCKS: u32;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

var<workgroup> parts: array<f32, 64 * G>; // [row of the workgroup][thread of the row]

@compute @workgroup_size(64 * G)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) local: u32) {
    let lane = local % 64u;
    let g = local / 64u;
    let r = (group.y + 256u * group.z) * G + g;
    let t = group.x;
    let xb = min(t, pp.count - 1u) * BLOCKS * 8u;
    let words = BLOCKS * 8u;
    var acc = 0.0;
    if (r < ROWS) {
        let start = r * 64u % words;
        for (var j = lane + start; j < words + start; j += 64u) {
            let k = select(j, j - words, j >= words);
            let b = r * BLOCKS + k / 8u;
            let scale = unpack2x16float(w[ROWS * BLOCKS * 8u + b / 2u])[b % 2u];
            let q = vec4<f32>(unpack4xI8(w[r * BLOCKS * 8u + k]));
            acc = fma(scale, dot4(q, x[xb + k], 0.0), acc);
        }
    }
    parts[g * 64u + lane] = acc;
    for (var half = 32u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane < half) {
            parts[g * 64u + lane] += parts[g * 64u + lane + half];
        }
    }
    workgroupBarrier();
    if (lane == 0u && r < ROWS && t < pp.count) {
        y[t * ROWS + r] = parts[g * 64u];
    }
}
"#;

pub fn q8_wide(rows: usize) -> String {
    Q8_WIDE.replace("64 * G", &format!("{}u", 64 * rows)).replace(" G", &format!(" {rows}u"))
}

/// The IQ4_NL levels as qwen4_kernels.rs and kernels.rs spell them: a constant array that the
/// kernels index by a code, which is not known until the kernel runs.
pub const NL_CONST: &str = "const NL = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);";
const NL_VALUES: &str = "array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0)";
const MAIN: &str = "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {";

/// An IQ4_NL kernel (the products of qwen4_kernels.rs, the VRAM experts' of kernels.rs) with
/// its table of levels in workgroup memory, written by the first thread before anything else,
/// instead of a constant array indexed at run time. The same levels, so the same bits.
pub fn nl_shared(source: &str) -> String {
    assert_eq!(source.matches(NL_CONST).count(), 1, "the kernel spells its levels otherwise");
    assert_eq!(source.matches(MAIN).count(), 1, "the kernel's main is declared otherwise");
    source
        .replace(NL_CONST, "var<workgroup> NL: array<f32, 16>;")
        .replace(MAIN, &format!("{MAIN}\n    if (lane == 0u) {{\n        NL = {NL_VALUES};\n    }}\n    workgroupBarrier();"))
}

/// An IQ4_NL kernel with its levels found otherwise than by indexing NL_CONST, which the driver
/// compiles to a load from memory for every weight (`kbench isa experts_in`: 128 of a thread's
/// 176 loads in the VRAM experts' gate and up). By KBENCH_NL: `shared` (`nl_shared`); `lds` the
/// table in workgroup memory, a level written by each of 16 threads; `poly` the level as the
/// nearest whole number to a polynomial of degree 4 in the code, which is every level exactly;
/// `cut` the code less 8 (Q4_0's levels: other numbers, to time the kernel with no lookup).
pub fn nl_form(source: &str, form: &str) -> String {
    // Every NL[i] made nl(i), its brackets matched.
    let call = |source: &str| {
        let mut out = String::new();
        let mut rest = source;
        while let Some(at) = rest.find("NL[") {
            out += &rest[..at];
            let index = &rest[at + 3..];
            let mut depth = 1;
            let end = index.char_indices().find(|&(_, ch)| {
                depth += (ch == '[') as i32 - (ch == ']') as i32;
                depth == 0
            });
            let end = end.expect("a lookup's closing bracket").0;
            out += &format!("nl({})", &index[..end]);
            rest = &index[end + 1..];
        }
        out + rest
    };
    match form {
        "shared" => nl_shared(source),
        "lds" => {
            assert_eq!(source.matches(MAIN).count(), 1, "the kernel's main is declared otherwise");
            source
                .replace(NL_CONST, &format!("var<workgroup> NL: array<f32, 16>;\nconst NL0 = {NL_VALUES};"))
                .replace(MAIN, &format!("{MAIN}\n    if (lane < 16u) {{\n        NL[lane] = NL0[lane];\n    }}\n    workgroupBarrier();"))
        }
        "poly" => call(&source.replace(NL_CONST, NL_POLY)),
        "cut" => call(&source.replace(NL_CONST, "fn nl(c: u32) -> f32 {\n    return f32(c) - 8.0;\n}")),
        other => panic!("KBENCH_NL is shared, lds, poly or cut, not {other}"),
    }
}

/// The IQ4_NL level of a code as the nearest whole number to a polynomial of degree 4 in the
/// code, by Horner's rule in fused multiply-adds: within 0.477 of every level in f32 (the least
/// squares fit of the 16 levels), so round() gives each exactly.
const NL_POLY: &str = "fn nl(c: u32) -> f32 {
    let x = f32(c);
    return round(fma(fma(fma(fma(0.0013247202150523663, x, 0.04121682420372963), x, -1.5001835823059082), x, 24.74324607849121), x, -127.0436019897461));
}";

/// The VRAM experts' kernels as the engine has them (their levels from a table in workgroup
/// memory, k::levels_shared), and with their levels found each way of `nl_form` but `cut`,
/// against the kernels with the levels in a constant array as before, on random experts, inputs,
/// picks and weights for 8 positions, in IQ4_NL and (the head's) Q4_0: every word of act and of
/// mix must be the same.
fn nl_bits(gpu: &Gpu) -> bool {
    let mut all_same = true;
    for (d, ff) in [(2048usize, 512usize), (2560, 640)] {
        let (count, held) = (8usize, 12usize);
        let expert = 3 * ff * d / 32 * 18;
        let hot = filled(gpu, held * expert, Fill::Quant, 320);
        let hm = filled(gpu, count * d * 4, Fill::Floats(-1.0, 1.0), 321);
        let mut r = Rng::new(322);
        let routed: Vec<u8> = (0..count)
            .flat_map(|t| {
                let n = [8, 6, 0, 1, 7, 4, 8, 3][t];
                let mut slots: Vec<u32> = (0..held as u32).collect();
                for i in (1..slots.len()).rev() {
                    slots.swap(i, (r.next() % (i as u64 + 1)) as usize);
                }
                let weights: Vec<f32> = (0..n).map(|_| r.unit()).collect();
                kernels::routed(&slots[..n], &weights)
            })
            .collect();
        let routed = gpu.weights(&routed);
        let constants = [("COLS", d as f64), ("FF", ff as f64)];
        let run = |gate_up: &str, down: &str| {
            let (pi, po) = (gpu.kernel(gate_up, &constants), gpu.kernel(down, &constants));
            let (act, mix) = (gpu.storage((count * 12 * ff * 4) as u64), gpu.storage((count * d * 4) as u64));
            let (bi, bo) = (gpu.bind(&pi, &[&routed, &hot, &hm, &act]), gpu.bind(&po, &[&routed, &hot, &act, &mix]));
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pi);
                pass.set_bind_group(0, &bi, &[]);
                pass.dispatch_workgroups((ff / kernels::NL_ROWS) as u32, 8, count as u32);
                pass.set_pipeline(&po);
                pass.set_bind_group(0, &bo, &[]);
                pass.dispatch_workgroups((d / kernels::NL_ROWS) as u32, count as u32, 1);
            }
            gpu.queue.submit([enc.finish()]);
            (words(gpu, &act), words(gpu, &mix))
        };
        let differ = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
        let plain = run(&k::experts_in_plain(), &k::experts_out_plain());
        let finite = plain.1.iter().filter(|&&w| f32::from_bits(w).is_finite() && w != 0).count();
        let forms = [("the engine's table", k::experts_in(), k::experts_out()), ("lds", nl_form(&k::experts_in_plain(), "lds"), nl_form(&k::experts_out_plain(), "lds")), ("poly", nl_form(&k::experts_in_plain(), "poly"), nl_form(&k::experts_out_plain(), "poly"))];
        for (form, gate_up, down) in forms {
            let now = run(&gate_up, &down);
            println!("VRAM experts at {d}x{ff}, IQ4_NL, the levels by {form}: act {} of {} words differ, mix {} of {} ({finite} of mix finite and not zero)", differ(&now.0, &plain.0), plain.0.len(), differ(&now.1, &plain.1), plain.1.len());
            all_same &= now == plain;
        }
        let (plain4, now4) = (run(&k::q4_0(k::experts_in_plain()), &k::q4_0(k::experts_out_plain())), run(&k::q4_0(k::experts_in()), &k::q4_0(k::experts_out())));
        println!("VRAM experts at {d}x{ff}, Q4_0, the levels by the engine's table: act {} of {} words differ, mix {} of {}", differ(&now4.0, &plain4.0), plain4.0.len(), differ(&now4.1, &plain4.1), plain4.1.len());
        all_same &= now4 == plain4;
    }
    all_same
}

/// The attention of a short run in two kernels, with every sum in qwen4_kernels.rs ATTEND's
/// order. ATTEND gives each (head, position) one workgroup of 256 threads, which computes every
/// score q·k / 16 three times over (for the maximum, for the sum, for the numerators): 24
/// workgroups for a step, 2.6 ms of a token at a context of 2,000. Here ATTEND_SCORES computes
/// each score once, a thread each, with ATTEND's own `place` and `score` (taken from its
/// source), into `scores`; then ATTEND as it is, but taking its scores from there. The maximum,
/// the sum, the numerators and the values are added in ATTEND's order by ATTEND's code, so the
/// bits are ATTEND's if a score's are, which `attention_bits` checks. A run of more than SHORT
/// positions (a batch's piece) has no room in `scores`: then ATTEND_SCORES does nothing and
/// the second kernel computes its scores itself, as ATTEND does.
/// A workgroup of ATTEND_SCORES takes P positions of one key head and every query head that
/// reads it (G = HEADS / KV of them, P = 64 / G), so that a load of a key serves G threads.
/// Dispatch ATTEND_SCORES (ceil(MOST / P), KV, count) (`scores_groups`), the second as ATTEND
/// (HEADS, count).
const ATTEND_SCORES: &str = r#"
override HEADS: u32;
override KV: u32;
override BUDGET: u32;
override SHORT: u32;    // most positions `scores` has room for
const D4 = 64u;
override MOST: u32 = 4u * BUDGET + 3u;   // positions a query reads at most: the chosen blocks and the tail of its own
override G: u32 = HEADS / KV;            // query heads a key head serves
override P: u32 = 64u / G;               // positions a workgroup takes

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [position][HEADS][DIM]
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;       // [position in the context][KV][DIM]
@group(0) @binding(3) var<storage, read> chosen: array<u32>;           // [position][BUDGET]
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;     // [position < SHORT][HEADS][MOST]

FUNCTIONS
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * P + lane / G;
    let head = group.y * G + lane % G;
    let at = group.z;
    if (pp.count > SHORT || lane >= G * P) {
        return;
    }
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u;
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    if (i >= n) {
        return;
    }
    let qa = (at * HEADS + head) * D4;
    let kv = (head / (HEADS / KV)) * D4;
    scores[(at * HEADS + head) * MOST + i] = score(qa, kv, place(at, i, sparse, blocks));
}
"#;

/// ATTEND's `place` and `score`, as its source spells them.
fn attend_functions() -> String {
    let source = OLD_ATTEND.to_string();
    let (from, to) = (source.find("// The context position of the i-th position").expect("ATTEND's place"), source.find("@compute").expect("ATTEND's main"));
    source[from..to].to_string()
}

pub fn attend_scores() -> String {
    [k::POS, &ATTEND_SCORES.replace("FUNCTIONS", &attend_functions())].concat()
}

/// ATTEND_SCORES's workgroups for a run of `count` (ATTEND_SCORES's header).
pub fn scores_groups(heads: usize, kv: usize, budget: usize, count: usize) -> [u32; 3] {
    [(4 * budget + 3).div_ceil(64 / (heads / kv)) as u32, kv as u32, count as u32]
}

/// ATTEND, its scores taken from `scores` for a run of up to SHORT positions.
pub fn attend_split() -> String {
    let source = OLD_ATTEND.to_string();
    let calls = [("score(qa, kv, place(at, i, sparse, blocks))", "sc(qa, kv, at, head, i, sparse, blocks)", 2), ("score(qa, kv, place(at, c + lane, sparse, blocks))", "sc(qa, kv, at, head, c + lane, sparse, blocks)", 1)];
    let mut source = source.clone();
    for (from, to, times) in calls {
        assert_eq!(source.matches(from).count(), times, "ATTEND no longer computes its scores as {from:?}");
        source = source.replace(from, to);
    }
    let decl = "@group(0) @binding(6) var<storage, read> chosen: array<u32>;";
    assert_eq!(source.matches(decl).count(), 1, "ATTEND's bindings are otherwise");
    let added = "\n@group(0) @binding(7) var<storage, read> scores: array<f32>;     // [position < SHORT][HEADS][MOST]: ATTEND_SCORES's\noverride SHORT: u32;\noverride MOST: u32 = 4u * BUDGET + 3u;\n\n// The score of the i-th position the query reads: ATTEND_SCORES's, or for a longer run computed here.\nfn sc(qa: u32, kv: u32, at: u32, head: u32, i: u32, sparse: bool, blocks: u32) -> f32 {\n    if (pp.count <= SHORT) {\n        return scores[(at * HEADS + head) * MOST + i];\n    }\n    return score(qa, kv, place(at, i, sparse, blocks));\n}\n";
    let source = source.replace(decl, &format!("{decl}{added}"));
    match std::env::var("KBENCH_AHEAD").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(ahead) if ahead > 1 => values_ahead(&source, ahead),
        _ => source,
    }
}

/// ATTEND's weighted sum of the values with `ahead` values loaded before they are added: the
/// same additions in the same order (i, i + 4, i + 8, ... for each thread), but `ahead` loads on
/// their way at once instead of one, where a thread waited on each before the next.
/// Each position's place in the context is put beside its numerator in workgroup memory, so
/// that a value's load waits on no load of `chosen`.
fn values_ahead(source: &str, ahead: usize) -> String {
    let from = "        for (var i = lane / D4; i < min(WIDE, n - c); i += WIDE / D4) {\n            acc += numer[i] * values[kv + place(at, c + i, sparse, blocks) * KV * D4 + d];\n        }\n";
    let staged = "            numer[lane] = exp(sc(qa, kv, at, head, c + lane, sparse, blocks) - top);\n";
    let decl = "var<workgroup> numer: array<f32, 256>;\n";
    for s in [from, staged, decl] {
        assert_eq!(source.matches(s).count(), 1, "ATTEND adds its values otherwise");
    }
    let loads: String = (0..ahead).map(|u| format!("            let v{u} = values[kv + whence[i + {u}u * (WIDE / D4)] * KV * D4 + d];\n")).collect();
    let adds: String = (0..ahead).map(|u| format!("            acc += numer[i + {u}u * (WIDE / D4)] * v{u};\n")).collect();
    let to = format!("        let m = min(WIDE, n - c);\n        var i = lane / D4;\n        for (; i + {}u * (WIDE / D4) < m; i += {ahead}u * (WIDE / D4)) {{\n{loads}{adds}        }}\n        for (; i < m; i += WIDE / D4) {{\n            acc += numer[i] * values[kv + whence[i] * KV * D4 + d];\n        }}\n", ahead - 1);
    source
        .replace(from, &to)
        .replace(staged, &format!("{staged}            whence[lane] = place(at, c + lane, sparse, blocks);\n"))
        .replace(decl, &format!("{decl}var<workgroup> whence: array<u32, 256>; // the numerators' places in the context\n"))
}

/// qwen4_kernels.rs's experts_in and experts_out as they were at main 4dce6f9 (the private copy
/// of Routed), to compare the rewrite with: its per_position and the two kernels' swaps.
fn old_per_position(source: String, which: &str) -> String {
    let source = source.replacen("@group(0) @binding(0) var<uniform> p: Routed;", "@group(0) @binding(0) var<storage, read> routeds: array<Routed>; // [position]\nvar<private> p: Routed;\nvar<private> at: u32; // the position", 1);
    source.replacen(MAIN, &format!("{MAIN}\n    at = group.{which};\n    p = routeds[at];"), 1)
}

pub fn old_experts_in() -> String {
    let source = old_per_position(kernels::gate_up_iq4nl(), "z");
    let source = source.replacen("word(m, FF, COLS / 32u, first + t, k, 0u)", "word(m, FF, COLS / 32u, first + t, k, at * (COLS / 4u))", 1);
    source.replacen("act[j * FF + first + lane]", "act[(at * 12u + j) * FF + first + lane]", 1)
}

pub fn old_experts_out() -> String {
    let source = old_per_position(kernels::down_iq4nl(), "y");
    let source = source.replacen("j * (FF / 4u))", "(at * 12u + j) * (FF / 4u))", 1);
    source.replacen("mix[first + lane]", "mix[at * COLS + first + lane]", 1)
}

/// qwen4_kernels.rs's experts_in and experts_in_q8 as they were before the gate and up asked
/// ahead (main e3a246e): kernels::gate_up_iq4nl and gate_up_q8 made per position, each
/// position's Routed read where it is used.
pub fn plain_experts_in(q8: bool) -> String {
    let source = if q8 { kernels::gate_up_q8() } else { kernels::gate_up_iq4nl() };
    let source = source.replacen("@group(0) @binding(0) var<uniform> p: Routed;", "@group(0) @binding(0) var<storage, read> routeds: array<Routed>; // [position]\nvar<private> at: u32; // the position", 1);
    let source = source.replacen(MAIN, &format!("{MAIN}\n    at = group.z;"), 1);
    let source = source.replace("p.n", "routeds[at].n").replace("p.slot[", "routeds[at].slot[").replace("p.weight[", "routeds[at].weight[");
    let source = source.replacen("word(m, FF, COLS / 32u, first + t, k, 0u)", "word(m, FF, COLS / 32u, first + t, k, at * (COLS / 4u))", 1);
    source.replacen("act[j * FF + first + lane]", "act[(at * 12u + j) * FF + first + lane]", 1)
}

/// What a step of the IQ4_NL gate and up adds to a row's sum, written out in fused
/// multiply-adds in one order or another (`STEPS`), in place of k::gate_up's `acc += level(...)`,
/// whose multiplies and adds the driver's compiler may contract as it likes.
pub const STEPS: [(&str, &str); 6] = [
    ("fma(d, dot + dot, acc)", "return fma(d, dot(lo, xa) + dot(hi, xh), acc);"),
    ("fma(d, chain + chain, acc)", "let p = fma(lo.w, xa.w, fma(lo.z, xa.z, fma(lo.y, xa.y, lo.x * xa.x)));\n    let s = fma(hi.w, xh.w, fma(hi.z, xh.z, fma(hi.y, xh.y, hi.x * xh.x)));\n    return fma(d, p + s, acc);"),
    ("acc + d * (chain + chain)", "let p = fma(lo.w, xa.w, fma(lo.z, xa.z, fma(lo.y, xa.y, lo.x * xa.x)));\n    let s = fma(hi.w, xh.w, fma(hi.z, xh.z, fma(hi.y, xh.y, hi.x * xh.x)));\n    return acc + d * (p + s);"),
    ("fma(d, one chain, acc)", "let p = fma(lo.w, xa.w, fma(lo.z, xa.z, fma(lo.y, xa.y, lo.x * xa.x)));\n    return fma(d, fma(hi.w, xh.w, fma(hi.z, xh.z, fma(hi.y, xh.y, fma(hi.x, xh.x, p)))), acc);"),
    ("fma(d, pairs + pairs, acc)", "let p = fma(lo.y, xa.y, lo.x * xa.x) + fma(lo.w, xa.w, lo.z * xa.z);\n    let s = fma(hi.y, xh.y, hi.x * xh.x) + fma(hi.w, xh.w, hi.z * xh.z);\n    return fma(d, p + s, acc);"),
    ("acc + d * (pairs + pairs)", "let p = fma(lo.y, xa.y, lo.x * xa.x) + fma(lo.w, xa.w, lo.z * xa.z);\n    let s = fma(hi.y, xh.y, hi.x * xh.x) + fma(hi.w, xh.w, hi.z * xh.z);\n    return acc + d * (p + s);"),
];

/// k::gate_up for IQ4_NL with a step's add written as `body` (STEPS).
pub fn gate_up_with(ahead: usize, body: &str) -> String {
    let mut source = k::gate_up(false, ahead, kernels::NL_ROWS);
    for t in 0..kernels::NL_ROWS {
        source = source.replace(&format!("acc[{t}] = level(acc[{t}], "), &format!("acc[{t}] = step(acc[{t}], "));
    }
    let step = format!("fn step(acc: f32, d: f32, q: u32, xa: vec4<f32>, xh: vec4<f32>) -> f32 {{\n    let lo = vec4<f32>(NL[q & 15u], NL[(q >> 8u) & 15u], NL[(q >> 16u) & 15u], NL[(q >> 24u) & 15u]);\n    let hi = vec4<f32>(NL[(q >> 4u) & 15u], NL[(q >> 12u) & 15u], NL[(q >> 20u) & 15u], NL[q >> 28u]);\n    {body}\n}}\n");
    source.replacen("\nfn level(", &format!("\n{step}\nfn level("), 1)
}

/// The VRAM experts' gate and up asking 1, 2, 4 and 8 steps ahead (k::gate_up) against
/// `plain_experts_in`, on random experts, inputs and picks for 8 positions (0 to 10 experts each
/// in VRAM): IQ4_NL at Flash-Next's shapes and Qwen4-35B-A3B's, Q4_0 (the Flash-Next head's) and
/// Q8_0 (Qwen4-35B-A3B's 8-bit file and head). Every word of act must be the same.
fn expert_bits(gpu: &Gpu) -> bool {
    let (count, held) = (8usize, 12usize);
    let mut all_same = true;
    for (name, q8, q4, d, ff) in [("IQ4_NL 2560x640", false, false, 2560usize, 640usize), ("IQ4_NL 2048x512", false, false, 2048, 512), ("Q4_0 2560x640", false, true, 2560, 640), ("Q8_0 2048x512", true, false, 2048, 512)] {
        let expert = 3 * ff * d / 32 * if q8 { 34 } else { 18 };
        let hot = filled(gpu, held * expert, Fill::Quant, 310);
        let hm = filled(gpu, count * d * 4, Fill::Floats(-1.0, 1.0), 311);
        let mut r = Rng::new(312);
        let routed: Vec<u8> = (0..count)
            .flat_map(|t| {
                let n = [10, 6, 0, 1, 9, 4, 10, 3][t];
                let mut slots: Vec<u32> = (0..held as u32).collect();
                for i in (1..slots.len()).rev() {
                    slots.swap(i, (r.next() % (i as u64 + 1)) as usize);
                }
                let weights: Vec<f32> = (0..n).map(|_| r.unit()).collect();
                kernels::routed(&slots[..n], &weights)
            })
            .collect();
        let routed = gpu.weights(&routed);
        let constants = [("COLS", d as f64), ("FF", ff as f64)];
        let form = |source: String| if q4 { k::q4_0(source) } else { source };
        let run = |source: String| {
            let pipe = gpu.kernel(&form(source), &constants);
            let act = gpu.storage((count * 12 * ff * 4) as u64);
            let bind = gpu.bind(&pipe, &[&routed, &hot, &hm, &act]);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups((ff / kernels::NL_ROWS) as u32, 10, count as u32);
            }
            gpu.queue.submit([enc.finish()]);
            words(gpu, &act)
        };
        let before = run(plain_experts_in(q8));
        let finite = before.iter().filter(|&&w| f32::from_bits(w).is_finite() && w != 0).count();
        for ahead in [1, 2, 4, 8] {
            let now = run(k::gate_up(q8, ahead, kernels::NL_ROWS));
            let differ = now.iter().zip(&before).filter(|(a, b)| a != b).count();
            println!("VRAM experts' gate and up, {name}, {ahead} ahead, against main e3a246e: {differ} of {} words of act differ ({finite} finite and not zero)", before.len());
            all_same &= differ == 0;
        }
        // With KBENCH_STEPS, the adds written out (STEPS): which of them the kernel as it was computes.
        for (written, body) in STEPS.iter().filter(|_| !q8 && std::env::var("KBENCH_STEPS").is_ok()) {
            for ahead in [1, 8] {
                let now = run(gate_up_with(ahead, body));
                let differ = now.iter().zip(&before).filter(|(a, b)| a != b).count();
                println!("  written as {written}, {ahead} ahead: {differ} of {} words differ", before.len());
            }
        }
    }
    all_same
}

/// Words of a buffer, read back.
fn words(gpu: &Gpu, buffer: &Buffer) -> Vec<u32> {
    let staging = gpu.staging(buffer.size());
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    gpu.queue.submit([enc.finish()]);
    let mut out = vec![];
    gpu.read(&[&staging], |_, back| out = back.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect());
    out
}

/// The VRAM experts as qwen4_kernels.rs now writes them against their form at 4dce6f9, on
/// random IQ4_NL experts, inputs, picks and weights for 8 positions (0 to 10 experts each in
/// VRAM): every word of act and of mix must be the same.
fn routed_bits(gpu: &Gpu) -> bool {
    let (d, ff, count, held) = (2560usize, 640usize, 8usize, 12usize);
    let expert = 3 * ff * d / 32 * 18;
    let hot = filled(gpu, held * expert, Fill::Quant, 300);
    let hm = filled(gpu, count * d * 4, Fill::Floats(-1.0, 1.0), 301);
    let mut r = Rng::new(302);
    let routed: Vec<u8> = (0..count)
        .flat_map(|t| {
            let n = [10, 6, 0, 1, 9, 4, 10, 3][t];
            let mut slots: Vec<u32> = (0..held as u32).collect();
            for i in (1..slots.len()).rev() {
                slots.swap(i, (r.next() % (i as u64 + 1)) as usize);
            }
            let weights: Vec<f32> = (0..n).map(|_| r.unit()).collect();
            kernels::routed(&slots[..n], &weights)
        })
        .collect();
    let routed = gpu.weights(&routed);
    let constants = [("COLS", d as f64), ("FF", ff as f64)];
    let run = |gate_up: &str, down: &str| {
        let (pi, po) = (gpu.kernel(gate_up, &constants), gpu.kernel(down, &constants));
        let (act, mix) = (gpu.storage((count * 12 * ff * 4) as u64), gpu.storage((count * d * 4) as u64));
        let (bi, bo) = (gpu.bind(&pi, &[&routed, &hot, &hm, &act]), gpu.bind(&po, &[&routed, &hot, &act, &mix]));
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pi);
            pass.set_bind_group(0, &bi, &[]);
            pass.dispatch_workgroups((ff / kernels::NL_ROWS) as u32, 10, count as u32);
            pass.set_pipeline(&po);
            pass.set_bind_group(0, &bo, &[]);
            pass.dispatch_workgroups((d / kernels::NL_ROWS) as u32, count as u32, 1);
        }
        gpu.queue.submit([enc.finish()]);
        (words(gpu, &act), words(gpu, &mix))
    };
    let (old, new) = (run(&old_experts_in(), &old_experts_out()), run(&k::experts_in(), &k::experts_out()));
    let differ = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    let finite = new.1.iter().filter(|&&w| f32::from_bits(w).is_finite() && w != 0).count();
    println!("VRAM experts, the rewrite against 4dce6f9 on random inputs: act {} of {} words differ, mix {} of {} ({} of the new mix finite and not zero)", differ(&old.0, &new.0), old.0.len(), differ(&old.1, &new.1), old.1.len(), finite);
    old == new
}

/// The attention in two kernels (attend_scores, attend_split) against qwen4_kernels.rs's
/// ATTEND, on random queries, keys, values, gates and chosen blocks: runs dense, sparse and
/// across the budget's edge, of 1 to 8 positions, and one of 12 (a batch's way, scores computed
/// in the second kernel). Every word of the output must be the same.
fn attention_bits(gpu: &Gpu) -> bool {
    let (heads, kv, budget, short, ctx) = (24usize, 2usize, 512usize, 8usize, 17_408usize);
    let constants = [("HEADS", heads as f64), ("KV", kv as f64), ("BUDGET", budget as f64)];
    let with_short = [constants[0], constants[1], constants[2], ("SHORT", short as f64)];
    let (old, scores_k, split) = (gpu.kernel(OLD_ATTEND, &constants), gpu.kernel(&attend_scores(), &with_short), gpu.kernel(&attend_split(), &with_short));
    let kept = gpu.kernel(&new_attend(), &constants);
    // The second pass's trials: the scores a key a workgroup, or a thread each, then ATTEND as it is.
    let (keyed, from_scores) = (gpu.kernel(&crate::gpu2::keyed_scores(), &with_short), gpu.kernel(&crate::gpu2::attend_from_scores(crate::gpu2::ONE_ATTEND), &with_short));
    // And what qwen4_kernels.rs has now: ATT_SCORES, then ATTEND taking its scores from there.
    let (engine_scores, engine_attend) = (gpu.kernel(&k::attend_scores(), &constants), gpu.kernel(&k::attend(), &with_short));
    let staged = gpu.kernel(&crate::gpu2::staged_scores(), &with_short);
    let ahead = gpu.kernel(&crate::gpu2::scores_ahead(&attend_scores(), 8), &with_short);
    let most = 4 * budget + 3;
    let keys = filled(gpu, ctx * kv * 256 * 4, Fill::Floats(-1.0, 1.0), 400);
    let values = filled(gpu, ctx * kv * 256 * 4, Fill::Floats(-1.0, 1.0), 401);
    let params = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let mut all_same = true;
    for (pos, count) in [(2000usize, 1usize), (1996, 8), (2045, 8), (10065, 1), (10060, 4), (16999, 2), (5000, 12)] {
        gpu.queue.write_buffer(&params, 0, &k::pos(pos, count));
        // Queries scaled so that scores spread over some tens: softmax weights neither all equal nor one.
        let q = filled(gpu, count * heads * 256 * 4, Fill::Floats(-0.6, 0.6), 402 + pos as u64);
        let qkv = filled(gpu, count * (2 * heads + 2 * kv) * 256 * 4, Fill::Floats(-2.0, 2.0), 403 + pos as u64);
        let mut r = Rng::new(404 + pos as u64);
        let chosen: Vec<u8> = (0..count)
            .flat_map(|t| {
                let blocks = (pos + t + 1) / 4;
                let mut list: Vec<u32> = (0..blocks as u32).collect();
                if blocks > budget {
                    for i in 0..budget {
                        list.swap(i, i + (r.next() % (blocks - i) as u64) as usize);
                    }
                }
                let mut take: Vec<u32> = list[..budget.min(blocks)].to_vec();
                take.sort();
                take.resize(budget, 0);
                take.into_iter().flat_map(|b| b.to_le_bytes())
            })
            .collect();
        let chosen = gpu.weights(&chosen);
        let scores = gpu.storage((short * heads * most * 4) as u64);
        let run = |which: u8| {
            let att = gpu.storage((count * heads * 256 * 4) as u64);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                if which == 1 {
                    let a = gpu.bind(&scores_k, &[&params, &q, &keys, &chosen, &scores]);
                    pass.set_pipeline(&scores_k);
                    pass.set_bind_group(0, &a, &[]);
                    let [x, y, z] = scores_groups(heads, kv, budget, count);
                    pass.dispatch_workgroups(x, y, z);
                    let b = gpu.bind(&split, &[&params, &q, &keys, &values, &qkv, &att, &chosen, &scores]);
                    pass.set_pipeline(&split);
                    pass.set_bind_group(0, &b, &[]);
                } else if which == 7 {
                    let a = gpu.bind(&engine_scores, &[&params, &q, &keys, &chosen, &scores]);
                    pass.set_pipeline(&engine_scores);
                    pass.set_bind_group(0, &a, &[]);
                    if count <= short {
                        pass.dispatch_workgroups(k::attend_groups(heads, kv, budget) as u32, count as u32, kv as u32);
                    }
                    let b = gpu.bind(&engine_attend, &[&params, &q, &keys, &values, &qkv, &att, &chosen, &scores]);
                    pass.set_pipeline(&engine_attend);
                    pass.set_bind_group(0, &b, &[]);
                } else if which >= 3 {
                    let (pipe, [x, y, z]) = match which {
                        3 => (&keyed, [most as u32, kv as u32, count as u32]),
                        4 => (&scores_k, scores_groups(heads, kv, budget, count)),
                        6 => (&ahead, scores_groups(heads, kv, budget, count)),
                        _ => (&staged, crate::gpu2::staged_groups(heads, kv, budget, count)),
                    };
                    let a = gpu.bind(pipe, &[&params, &q, &keys, &chosen, &scores]);
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &a, &[]);
                    pass.dispatch_workgroups(x, y, z);
                    let b = gpu.bind(&from_scores, &[&params, &q, &keys, &values, &qkv, &att, &chosen, &scores]);
                    pass.set_pipeline(&from_scores);
                    pass.set_bind_group(0, &b, &[]);
                } else {
                    let one = if which == 2 { &kept } else { &old };
                    let b = gpu.bind(one, &[&params, &q, &keys, &values, &qkv, &att, &chosen]);
                    pass.set_pipeline(one);
                    pass.set_bind_group(0, &b, &[]);
                }
                pass.dispatch_workgroups(heads as u32, count as u32, 1);
            }
            gpu.queue.submit([enc.finish()]);
            words(gpu, &att)
        };
        let a = run(0);
        // The two trials whose scores are other sums (their operands staged, or a product by another thread) are shown and not held to the bits.
        for (name, which, held) in [("two kernels", 1u8, true), ("one, scores kept", 2, true), ("a trial, scores a key a workgroup", 3, false), ("scores a thread each, then as it is", 4, true), ("a trial, scores from workgroup memory", 5, false), ("scores a thread each, eight keys asked for ahead", 6, true), ("qwen4_kernels.rs's two kernels", 7, true)] {
            let b = run(which);
            let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            let most_apart = a.iter().zip(&b).map(|(x, y)| (f32::from_bits(*x) - f32::from_bits(*y)).abs()).fold(0.0f32, f32::max);
            let finite = b.iter().filter(|&&w| f32::from_bits(w).is_finite()).count();
            println!("attention at {pos}, {count} positions, {name}: {differ} of {} words differ (most apart {most_apart:e}; {finite} finite)", a.len());
            all_same &= !held || (differ == 0 && finite == b.len());
        }
    }
    all_same
}

/// The attention of a batch's piece by a workgroup a position and key head (k::attend_group)
/// against ATTEND computing its own scores, as a piece's runs did before it: Qwen4-35B-A3B's heads
/// (16 over 2 key heads) and Flash-Next's (24 over 2), runs dense, sparse and across the budget's
/// edge, with the keys and values in 32 and in 16 bits (k::kv16). Every word of the output must be
/// the same. Prints each kernel's time, one dispatch alone.
fn group_bits(gpu: &Gpu) -> bool {
    let (kv, budget, ctx) = (2usize, 512usize, 9_472usize);
    let mut all_same = true;
    for heads in [16usize, 24] {
        for half in [false, true] {
            let form = |source: String| if half { k::kv16(source) } else { source };
            let constants = [("HEADS", heads as f64), ("KV", kv as f64), ("BUDGET", budget as f64)];
            let with_short = [constants[0], constants[1], constants[2], ("SHORT", 8.0)];
            let (attend, group) = (gpu.kernel(&form(k::attend()), &with_short), gpu.kernel(&form(k::attend_group(heads / kv, 4 * budget + 3)), &constants));
            // Keys and values of every position: f32 from -1 to 1, or 16-bit floats of 2^-6 to 2^-1 either sign.
            let kv_buffer = |seed: u64| match half {
                false => filled(gpu, ctx * kv * 256 * 4, Fill::Floats(-1.0, 1.0), seed),
                true => {
                    let mut r = Rng::new(seed);
                    let bits: Vec<u8> = (0..ctx * kv * 256).flat_map(|_| ((((r.next() >> 20) & 1) << 15 | (9 + (r.next() >> 30) % 5) << 10 | (r.next() >> 40) & 0x3ff) as u16).to_le_bytes()).collect();
                    gpu.weights(&bits)
                }
            };
            let (keys, values) = (kv_buffer(700 + heads as u64), kv_buffer(701 + heads as u64));
            let params = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            for (pos, count) in [(100usize, 12usize), (1990, 64), (2040, 40), (8000, 300), (9100, 9)] {
                gpu.queue.write_buffer(&params, 0, &k::pos(pos, count));
                let q = filled(gpu, count * heads * 256 * 4, Fill::Floats(-0.6, 0.6), 702 + pos as u64);
                let qkv = filled(gpu, count * (2 * heads + 2 * kv) * 256 * 4, Fill::Floats(-2.0, 2.0), 703 + pos as u64);
                let mut r = Rng::new(704 + pos as u64);
                let chosen: Vec<u8> = (0..count)
                    .flat_map(|t| {
                        let blocks = (pos + t + 1) / 4;
                        let mut list: Vec<u32> = (0..blocks as u32).collect();
                        if blocks > budget {
                            for i in 0..budget {
                                list.swap(i, i + (r.next() % (blocks - i) as u64) as usize);
                            }
                        }
                        let mut take: Vec<u32> = list[..budget.min(blocks)].to_vec();
                        take.sort();
                        take.resize(budget, 0);
                        take.into_iter().flat_map(|b| b.to_le_bytes())
                    })
                    .collect();
                let chosen = gpu.weights(&chosen);
                let scores = gpu.storage(4); // ATTEND reads none for a run longer than SHORT
                let run = |which: u8| {
                    let att = gpu.storage((count * heads * 256 * 4) as u64);
                    let t0 = std::time::Instant::now();
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        match which {
                            0 => {
                                let b = gpu.bind(&attend, &[&params, &q, &keys, &values, &qkv, &att, &chosen, &scores]);
                                pass.set_pipeline(&attend);
                                pass.set_bind_group(0, &b, &[]);
                                pass.dispatch_workgroups(heads as u32, count as u32, 1);
                            }
                            _ => {
                                let b = gpu.bind(&group, &[&params, &q, &keys, &values, &qkv, &att, &chosen]);
                                pass.set_pipeline(&group);
                                pass.set_bind_group(0, &b, &[]);
                                pass.dispatch_workgroups(kv as u32, count as u32, 1);
                            }
                        }
                    }
                    gpu.queue.submit([enc.finish()]);
                    gpu.wait();
                    (words(gpu, &att), t0.elapsed().as_secs_f64() * 1e3)
                };
                let ((a, ta), (b, tb)) = (run(0), run(1));
                let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                let finite = b.iter().filter(|&&w| f32::from_bits(w).is_finite()).count();
                println!("attention of a piece, {heads} heads over {kv}, keys in {} bits, {count} positions at {pos}: by key head {differ} of {} words differ ({finite} finite); {ta:.2} ms by head and position, {tb:.2} by key head", if half { 16 } else { 32 }, a.len());
                all_same &= differ == 0 && finite == b.len();
            }
        }
    }
    all_same
}

/// A step's and a short run's attention by class (k::attend_class, then k::attend_join) against
/// ATTEND, both on ATT_SCORES's scores: 16 and 24 query heads over 2 key heads, keys and values in
/// 32 and in 16 bits, runs of 1 to 8 positions dense, across the budget's edge and sparse: every
/// word of the output, and the time of each, one submission (KBENCH_AHEAD_CLASS: values asked for
/// at once, 32 unless set).
fn class_bits(gpu: &Gpu) -> bool {
    let (kv, budget, ctx) = (2usize, 512usize, 10_400usize);
    let ahead = std::env::var("KBENCH_AHEAD_CLASS").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let mut all_same = true;
    for heads in [16usize, 24] {
        for half in [false, true] {
            let form = |source: String| if half { k::kv16(source) } else { source };
            let constants = [("HEADS", heads as f64), ("KV", kv as f64), ("BUDGET", budget as f64)];
            let with_short = [constants[0], constants[1], constants[2], ("SHORT", 8.0)];
            let attend = gpu.kernel(&form(k::attend()), &with_short);
            let scores_k = gpu.kernel(&form(k::attend_scores()), &constants);
            let (class, join) = (gpu.kernel(&form(k::attend_class(budget, ahead)), &constants), gpu.kernel(&k::attend_join(), &constants[..2]));
            let kv_buffer = |seed: u64| match half {
                false => filled(gpu, ctx * kv * 256 * 4, Fill::Floats(-1.0, 1.0), seed),
                true => {
                    let mut r = Rng::new(seed);
                    let bits: Vec<u8> = (0..ctx * kv * 256).flat_map(|_| ((((r.next() >> 20) & 1) << 15 | (9 + (r.next() >> 30) % 5) << 10 | (r.next() >> 40) & 0x3ff) as u16).to_le_bytes()).collect();
                    gpu.weights(&bits)
                }
            };
            let (keys, values) = (kv_buffer(800 + heads as u64), kv_buffer(801 + heads as u64));
            let params = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            for (pos, count) in [(100usize, 1usize), (100, 8), (1990, 3), (2040, 8), (2047, 4), (8000, 1), (9100, 4), (10300, 2), (10391, 1)] {
                gpu.queue.write_buffer(&params, 0, &k::pos(pos, count));
                let q = filled(gpu, count * heads * 256 * 4, Fill::Floats(-0.6, 0.6), 802 + pos as u64);
                let qkv = filled(gpu, count * (2 * heads + 2 * kv) * 256 * 4, Fill::Floats(-2.0, 2.0), 803 + pos as u64);
                let mut r = Rng::new(804 + pos as u64);
                let chosen: Vec<u8> = (0..count)
                    .flat_map(|t| {
                        let blocks = (pos + t + 1) / 4;
                        let mut list: Vec<u32> = (0..blocks as u32).collect();
                        if blocks > budget {
                            for i in 0..budget {
                                list.swap(i, i + (r.next() % (blocks - i) as u64) as usize);
                            }
                        }
                        let mut take: Vec<u32> = list[..budget.min(blocks)].to_vec();
                        take.sort();
                        take.resize(budget, 0);
                        take.into_iter().flat_map(|b| b.to_le_bytes())
                    })
                    .collect();
                let chosen = gpu.weights(&chosen);
                let scores = gpu.storage((8 * heads * (4 * budget + 3) * 4) as u64);
                let (parts, sums) = (gpu.storage((8 * heads * 4 * 256 * 4) as u64), gpu.storage((8 * heads * 4) as u64));
                let run = |by_class: bool| {
                    let att = gpu.storage((count * heads * 256 * 4) as u64);
                    let t0 = std::time::Instant::now();
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        let b = gpu.bind(&scores_k, &[&params, &q, &keys, &chosen, &scores]);
                        pass.set_pipeline(&scores_k);
                        pass.set_bind_group(0, &b, &[]);
                        pass.dispatch_workgroups(k::attend_groups(heads, kv, budget) as u32, count as u32, kv as u32);
                        if by_class {
                            let b = gpu.bind(&class, &[&params, &values, &chosen, &scores, &parts, &sums]);
                            pass.set_pipeline(&class);
                            pass.set_bind_group(0, &b, &[]);
                            pass.dispatch_workgroups(4 * heads as u32, count as u32, 1);
                            let b = gpu.bind(&join, &[&parts, &sums, &qkv, &att]);
                            pass.set_pipeline(&join);
                            pass.set_bind_group(0, &b, &[]);
                            pass.dispatch_workgroups(heads as u32, count as u32, 1);
                        } else {
                            let b = gpu.bind(&attend, &[&params, &q, &keys, &values, &qkv, &att, &chosen, &scores]);
                            pass.set_pipeline(&attend);
                            pass.set_bind_group(0, &b, &[]);
                            pass.dispatch_workgroups(heads as u32, count as u32, 1);
                        }
                    }
                    gpu.queue.submit([enc.finish()]);
                    gpu.wait();
                    (words(gpu, &att), t0.elapsed().as_secs_f64() * 1e3)
                };
                let ((a, ta), (b, tb)) = (run(false), run(true));
                let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                let finite = b.iter().filter(|&&w| f32::from_bits(w).is_finite()).count();
                println!("attention of a short run by class, {heads} heads over {kv}, keys in {} bits, {count} positions at {pos}: {differ} of {} words differ ({finite} finite); {ta:.2} ms ATTEND, {tb:.2} by class", if half { 16 } else { 32 }, a.len());
                all_same &= differ == 0 && finite == b.len();
            }
        }
    }
    all_same
}

/// ATTEND's whole source (Pos, kernels::FOLD, ATTEND) as qwen4_kernels.rs had it before it kept
/// its scores, for `attention_bits` to compare the rewrite with.
pub const OLD_ATTEND: &str = include_str!("attend_301183b.wgsl");

/// The rewritten ATTEND of the first pass: one kernel that keeps its scores.
pub fn new_attend() -> String {
    crate::gpu2::ONE_ATTEND.to_string()
}

/// A short run's products (2 to 8 positions) as qwen4_kernels.rs's PRODUCT with one row and
/// TB positions a workgroup, on the step's grid, against the step's kernel (one row, one
/// position) and the batch's (RB rows, TB positions) that a short run uses now: on random
/// weights and inputs every word of y must be the same in all three.
fn product_bits(gpu: &Gpu) -> bool {
    let params = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let mut all_same = true;
    type Source = fn(usize, usize) -> String;
    let kinds: [(&str, Source, usize, usize, usize, Fill); 7] = [
        ("Q8_0", k::q8, 324, 10240, 34, Fill::Quant),
        ("Q8_0", k::q8, 10240, 320, 34, Fill::Quant),
        ("Q8_0", k::q8, 2560, 6144, 34, Fill::Quant),
        ("Q8_0", k::q8, 16480, 2560, 34, Fill::Quant),
        ("IQ4_NL", k::iq4, 324, 10240, 18, Fill::Quant),
        ("IQ4_NL", k::iq4, 10240, 320, 18, Fill::Quant),
        ("bf16", k::bf16s, 513, 2560, 64, Fill::Bf16),
    ];
    for (name, source, rows, cols, block, fill) in kinds {
        let w = filled(gpu, rows * cols / 32 * block, fill, 500 + rows as u64);
        let period = match name {
            "Q8_0" => k::period(cols / 4),
            "IQ4_NL" => k::period(cols / 8),
            _ => 1,
        };
        let base = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64)];
        let with_period = [base[0], base[1], ("PERIOD", period as f64)];
        let step = gpu.kernel(&source(1, 1), &base);
        let short = gpu.kernel(&source(1, k::TB), &base);
        let batch = gpu.kernel(&source(k::RB, k::TB), &with_period);
        let (pair, quad) = (gpu.kernel(&source(1, 2), &base), gpu.kernel(&source(1, 4), &base));
        for count in [2usize, 5, 8] {
            gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
            let x = filled(gpu, count * cols * 4, Fill::Floats(-1.0, 1.0), 501 + count as u64);
            let run = |pipe: &wgpu::ComputePipeline, grid: [u32; 3]| {
                let y = gpu.storage((count * rows * 4) as u64);
                let bind = gpu.bind(pipe, &[&params, &w, &x, &y]);
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
                }
                gpu.queue.submit([enc.finish()]);
                words(gpu, &y)
            };
            let z = rows.div_ceil(256) as u32;
            let a = run(&step, [count as u32, 256, z]);
            let b = run(&short, [count.div_ceil(k::TB) as u32, 256, z]);
            let c = run(&batch, [count.div_ceil(k::TB) as u32, 256, k::tiles(rows, period).div_ceil(256) as u32]);
            let (e, f) = (run(&pair, [count.div_ceil(2) as u32, 256, z]), run(&quad, [count.div_ceil(4) as u32, 256, z]));
            let differ = |p: &[u32], q: &[u32]| p.iter().zip(q).filter(|(x, y)| x != y).count();
            println!("{name} {rows}x{cols}, {count} positions: one row and {} positions a workgroup against the step's kernel {} of {} words differ, the batch's against the step's {}, 2 and 4 positions a workgroup {} and {}", k::TB, differ(&a, &b), a.len(), differ(&a, &c), differ(&a, &e), differ(&a, &f));
            all_same &= a == b && a == c && a == e && a == f;
        }
    }
    all_same
}

/// qwen4_kernels.rs's PICK with the layer's table of VRAM slots read into workgroup memory by
/// all threads at the start, beside the logits, instead of one expert at a time by the one
/// thread that writes the picks, each read waited for before the next. The same integers.
pub fn pick_slots(source: &str) -> String {
    let swaps = [
        ("var<workgroup> held: array<u32, 16>;\n", "var<workgroup> held: array<u32, 16>;\nvar<workgroup> slot_of: array<u32, 512>;   // [expert]: `slots`, read by all threads at once\n"),
        ("    if (lane < 16u) {\n        atomicStore(&marks[lane], mask[lane]);\n    }\n", "    if (lane < 16u) {\n        atomicStore(&marks[lane], mask[lane]);\n    }\n    for (var e = lane; e < EXPERTS; e += 256u) {\n        slot_of[e] = slots[e];\n    }\n"),
        ("            if (j < k && slots[e] != NONE) {\n                routed[at].slot[n / 4u][n % 4u] = slots[e];\n", "            if (j < k && slot_of[e] != NONE) {\n                routed[at].slot[n / 4u][n % 4u] = slot_of[e];\n"),
    ];
    let mut source = source.to_string();
    for (from, to) in swaps {
        assert_eq!(source.matches(from).count(), 1, "PICK is no longer as rewrites::pick_slots expects: {from:?}");
        source = source.replace(from, to);
    }
    // KBENCH_PICK_BEST=shared: the first thread's list of picks and weights in workgroup memory
    // instead of a private array it indexes at run time (which may live in scratch memory).
    if std::env::var("KBENCH_PICK_BEST").is_ok_and(|v| v == "shared") {
        let from = "        var best: array<u32, 32>; // the picks, and from 16 on their weights\n";
        assert_eq!(source.matches(from).count(), 1, "PICK keeps its picks otherwise");
        source = source.replace(from, "").replace("var<workgroup> held: array<u32, 16>;\n", "var<workgroup> held: array<u32, 16>;\nvar<workgroup> best: array<u32, 32>;   // the first thread's picks, and from 16 on their weights\n");
    }
    source
}

/// PICK as it is now (qwen4_kernels.rs) against PICK as it was at main 40c1df9 (each expert
/// ranked against all) and at ac13066 (all 512 places sorted, the first thread's list of picks),
/// at Flash-Next's 10 of 512 experts and Qwen4-35B-A3B's 8 of 256, on random logits, masks and
/// tables of slots for 8 positions, under each rule (exact; never waiting with stand-in rules 0,
/// 1 and 2, the heaviest 0 or 1 waited for): every word of `picked` and `Routed` the same.
fn pick_bits(gpu: &Gpu) -> bool {
    let mut all_same = true;
    for (experts, used, before) in [(512usize, 10usize, "40c1df9"), (512, 10, "ac13066"), (256, 8, "40c1df9"), (256, 8, "ac13066"), (512, 10, "fdc1dd6"), (256, 8, "fdc1dd6")] {
        let old = match before {
            "ac13066" => PICK_AC13066,
            "fdc1dd6" => PICK_FDC1DD6,
            _ => OLD_PICK,
        };
        all_same &= pick_bits_of(gpu, experts, used, old, before);
    }
    all_same
}

/// pick_bits for one shape: PICK as it is against `old`, as it was at main `before`.
fn pick_bits_of(gpu: &Gpu, experts: usize, used: usize, old: &str, before: &str) -> bool {
    let count = 8usize;
    let constants = [("EXPERTS", experts as f64), ("USED", used as f64), ("SIZE", k::pick_size(experts) as f64)];
    let (old, new) = (gpu.kernel(old, if old.contains("override SIZE") { &constants[..] } else { &constants[..2] }), gpu.kernel(&new_pick(), &constants));
    let mut r = Rng::new(600);
    let logits: Vec<f32> = (0..count * (experts + 1)).map(|i| if i % 97 == 5 { 0.25 } else { r.unit() * 8.0 - 4.0 }).collect(); // some equal logits
    let logits = gpu.weights(crate::bytes(&logits));
    let slots: Vec<u32> = (0..experts).map(|_| if r.next() % 2 == 0 { (r.next() % 60) as u32 } else { u32::MAX }).collect();
    let slots = gpu.weights(&slots.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>());
    let mask: Vec<u32> = (0..16).map(|_| r.next() as u32 | r.next() as u32).collect();
    let mut all_same = true;
    for (stand, wait, exact) in [(0u32, 0u32, true), (0, 1, false), (1, 1, false), (2, 1, false), (0, 0, false)] {
        let rule = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&rule, 0, &k::rule(stand, wait, 0.0));
        let mask = gpu.weights(&(0..64).flat_map(|i| if exact || i >= 16 { u32::MAX } else { mask[i] }.to_le_bytes()).collect::<Vec<u8>>());
        let run = |pipe: &wgpu::ComputePipeline| {
            let (picked, routed) = (gpu.storage((count * 3 * used * 4) as u64), gpu.storage((count * 112) as u64));
            let entries = [logits.as_entire_binding(), picked.as_entire_binding(), slots.as_entire_binding(), routed.as_entire_binding(), wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &mask, offset: 0, size: wgpu::BufferSize::new(64) }), rule.as_entire_binding()];
            let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
            let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(count as u32, 1, 1);
            }
            gpu.queue.submit([enc.finish()]);
            (words(gpu, &picked), words(gpu, &routed))
        };
        let (a, b) = (run(&old), run(&new));
        let held = a.1.chunks(28).map(|r| r[0]).sum::<u32>();
        println!("picks of {used} of {experts} against main {before}'s, stand-in rule {stand}, {wait} waited for, {}: picked {} of {} words differ, Routed {} of {} ({held} picks in VRAM)", if exact { "exact" } else { "a mask" }, a.0.iter().zip(&b.0).filter(|(x, y)| x != y).count(), a.0.len(), a.1.iter().zip(&b.1).filter(|(x, y)| x != y).count(), a.1.len());
        all_same &= a == b;
    }
    all_same
}

/// PICK with the experts put in the order of their logits (of equal logits the lower number
/// first) by a bitonic sort of the 512 places in workgroup memory, 45 rounds of a comparison a
/// thread, instead of by ranking each expert against all others (512 x 512 comparisons in one
/// workgroup: 23 of PICK's 28 us). The same order, so the same picks and weights.
pub fn pick_sort(source: &str) -> String {
    let from = "    // Each expert's rank among all: how many have a higher logit, or the same and a lower number.
    // A thread ranks two experts, 256 apart, in one walk over the logits.
    let mine = array<vec4<f32>, 2>(vec4<f32>(logit_of(lane)), vec4<f32>(logit_of(lane + 256u)));
    var rank = vec2<u32>(0u);
    for (var k = 0u; k < 128u; k++) {
        let four = logit[k];
        let number = vec4<u32>(4u * k, 4u * k + 1u, 4u * k + 2u, 4u * k + 3u);
        rank.x += dot(vec4<u32>((four > mine[0]) | ((four == mine[0]) & (number < vec4<u32>(lane)))), vec4<u32>(1u));
        rank.y += dot(vec4<u32>((four > mine[1]) | ((four == mine[1]) & (number < vec4<u32>(lane + 256u)))), vec4<u32>(1u));
    }
    if (lane < EXPERTS) {
        order[rank.x] = lane;
    }
    if (lane + 256u < EXPERTS) {
        order[rank.y] = lane + 256u;
    }
";
    let to = "    // The experts in the order of their logits, of equal logits the lower number first: a
    // bitonic sort of all 512 places (a place past EXPERTS holds -3e38 and goes last).
    key[lane] = logit_of(lane);
    key[lane + 256u] = logit_of(lane + 256u);
    order[lane] = lane;
    order[lane + 256u] = lane + 256u;
    for (var size = 2u; size <= 512u; size <<= 1u) {
        for (var stride = size / 2u; stride > 0u; stride >>= 1u) {
            workgroupBarrier();
            let i = 2u * lane - (lane & (stride - 1u));
            let j = i + stride;
            let first = key[i] > key[j] || (key[i] == key[j] && order[i] < order[j]);
            if (first != ((i & size) == 0u)) {
                let k = key[i];
                key[i] = key[j];
                key[j] = k;
                let o = order[i];
                order[i] = order[j];
                order[j] = o;
            }
        }
    }
";
    let decl = "var<workgroup> order: array<u32, 512>;";
    for s in [from, decl] {
        assert_eq!(source.matches(s).count(), 1, "PICK is no longer as rewrites::pick_sort expects: {s:?}");
    }
    source.replace(from, to).replace(decl, &format!("var<workgroup> key: array<f32, 512>;            // the logits of `order`, while it is sorted\n{decl}"))
}

/// PICK's whole source (kernels::ROUTED, PICK) as qwen4_kernels.rs had it at main 40c1df9.
pub const OLD_PICK: &str = include_str!("pick_40c1df9.wgsl");
/// And at main ac13066, before the tenth pass: all 512 places sorted, the first thread's list of picks.
pub const PICK_AC13066: &str = include_str!("pick_ac13066.wgsl");
/// PICK as it was at main fdc1dd6, its order by a bitonic sort of all SIZE places in every call:
/// with KBENCH_PICK=fdc1dd6 the step commands build it, to time the picks before and after.
pub const PICK_FDC1DD6: &str = include_str!("pick_fdc1dd6.wgsl");

/// The rewritten PICK: qwen4_kernels.rs's own if it sorts already, else pick_sort of pick_slots of it.
pub fn new_pick() -> String {
    let now = k::pick();
    if now.contains("bitonic") {
        now
    } else {
        pick_sort(&pick_slots(&now))
    }
}

/// PICK cut down, to time its parts (wrong picks; KBENCH_PICK): "serial", without the first
/// thread's list of picks and weights; "rank", without the ranking.
pub fn pick_cut(source: &str, cut: &str) -> String {
    match cut {
        "serial" => source.replace("    if (lane == 0u) {\n        // The best of the held", "    if (lane == 0u && rule.pad0 == 12345u) {\n        // The best of the held"),
        "rank" => source.replace("    for (var k = 0u; k < 128u; k++) {\n        let four = logit[k];", "    for (var k = 0u; k < 0u; k++) {\n        let four = logit[k];"),
        _ => source.to_string(),
    }
}

/// IDX_SELECT's whole source (Pos, IDX_SELECT) as qwen4_kernels.rs had it at main 40c1df9.
pub const OLD_SELECT: &str = include_str!("select_40c1df9.wgsl");
/// And at main 0ad1a24, after the first pass: every block's score computed by the kernel itself.
pub const ONE_SELECT: &str = include_str!("select_0ad1a24.wgsl");

/// The indexer's choice with its scores from IDX_SCORES, against the choice in one kernel as it
/// was (ONE_SELECT): random query heads and
/// pooled keys, at positions from under the budget to 17,000, runs of 1 to 24 (some across the
/// position where the choice begins), once with scores spread and once with most of them 0 (ties,
/// of which the lower blocks are chosen): every chosen block the same.
fn select_bits(gpu: &Gpu) -> bool {
    let (budget, ctx) = (512usize, 17_408usize);
    let row = k::score_row(ctx);
    let old = gpu.kernel(ONE_SELECT, &[("BUDGET", budget as f64)]);
    let scores_k = gpu.kernel(&k::idx_scores(), &[("BUDGET", budget as f64), ("ROW", row as f64)]);
    let new = gpu.kernel(&k::idx_select(), &[("BUDGET", budget as f64), ("ROW", row as f64)]);
    let params = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let mut all_same = true;
    for tied in [false, true] {
        let pooled = filled(gpu, ctx / 4 * 128 * 4, if tied { Fill::Floats(0.0, 1.0) } else { Fill::Floats(-1.0, 1.0) }, 700);
        for (pos, count) in [(2051usize, 1usize), (2046, 8), (2100, 4), (5000, 1), (10065, 4), (16996, 4), (2040, 24), (9000, 12)] {
            gpu.queue.write_buffer(&params, 0, &k::pos(pos, count));
            // Tied: every query weight below zero but a few, so that most blocks score 0.
            let iq = filled(gpu, count * 4 * 128 * 4, if tied { Fill::Floats(-1.0, 0.02) } else { Fill::Floats(-1.0, 1.0) }, 701 + pos as u64);
            let run = |two: bool| {
                let chosen = gpu.storage((count * budget * 4) as u64);
                let scores = gpu.storage((count * row * 4) as u64);
                let binds = [gpu.bind(&scores_k, &[&params, &iq, &pooled, &scores]), if two { gpu.bind(&new, &[&params, &scores, &chosen]) } else { gpu.bind(&old, &[&params, &iq, &pooled, &chosen]) }];
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    if two {
                        pass.set_pipeline(&scores_k);
                        pass.set_bind_group(0, &binds[0], &[]);
                        pass.dispatch_workgroups((row / k::IDX_TILE) as u32, count as u32, 1);
                    }
                    pass.set_pipeline(if two { &new } else { &old });
                    pass.set_bind_group(0, &binds[1], &[]);
                    pass.dispatch_workgroups(count as u32, 1, 1);
                }
                gpu.queue.submit([enc.finish()]);
                words(gpu, &chosen)
            };
            let (a, b) = (run(false), run(true));
            let ascending = a.chunks(budget).all(|c| c.windows(2).all(|w| w[0] < w[1]) || c.iter().all(|&w| w == 0));
            println!("select at {pos}, {count} positions, {}: {} of {} chosen blocks differ (the old choice in order: {ascending}, {} positions choose)", if tied { "most scores 0" } else { "scores spread" }, a.iter().zip(&b).filter(|(x, y)| x != y).count(), a.len(), a.chunks(budget).filter(|c| c.iter().any(|&w| w != 0)).count());
            all_same &= a == b && a.iter().any(|&w| w != 0);
        }
    }
    all_same
}


/// The delta rule of runs (qwen4_kernels::delta_runs, each column of S in registers) and DELTA with
/// the state asked for first (KBENCH_DELTA=fetch) against DELTA, on random inputs and state at
/// Qwen4-35B-A3B's sizes (16 key heads, 32 value heads): runs of 1 to 64 positions, with one copy
/// of the state, and with eight from copy 3 (a checking run's ring): every word of the output and
/// of every copy. Prints the time of each kernel too (one dispatch, with the submission).
fn delta_bits(gpu: &Gpu) -> bool {
    let (keys, values, dk) = (16usize, 32usize, 128usize);
    let channels = (2 * keys + values) * dk;
    let row = channels + values * dk + 2 * values;
    let mut all_same = true;
    for (copies, slot) in [(1usize, 0usize), (8, 3)] {
        let constants = [("KEYS", keys as f64), ("VALUES", values as f64), ("EPS", 1e-6), ("SCALE", (1.0 / (dk as f64).sqrt()) as f32 as f64), ("ROW", row as f64), ("COPIES", copies as f64)];
        for count in [1usize, 2, 3, 5, 8, 9, 64, 300] {
            let seed = 900 + 10 * count as u64 + copies as u64;
            let u = filled(gpu, count * channels * 4, Fill::Floats(-1.0, 1.0), seed);
            let p = filled(gpu, count * row * 4, Fill::Floats(-1.0, 1.0), seed + 1);
            let a_neg = filled(gpu, values * 4, Fill::Floats(-2.0, -0.1), seed + 2);
            let dt = filled(gpu, values * 4, Fill::Floats(-1.0, 1.0), seed + 3);
            let gamma = filled(gpu, dk * 4, Fill::Floats(0.5, 1.5), seed + 4);
            let start = words(gpu, &filled(gpu, copies * values * dk * dk * 4, Fill::Floats(-0.1, 0.1), seed + 5));
            let params = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&params, 0, &k::run(0, count, 0, slot));
            let run = |source: &str| {
                let kernel = gpu.kernel(source, &constants);
                let (state, out) = (gpu.weights(&start.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()), gpu.storage((count * values * dk * 4) as u64));
                let bind = gpu.bind(&kernel, &[&params, &u, &p, &a_neg, &dt, &gamma, &state, &out]);
                let t0 = std::time::Instant::now();
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&kernel);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(values as u32, 1, 1);
                }
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                (words(gpu, &out), words(gpu, &state), t0.elapsed().as_secs_f64() * 1e3)
            };
            let (want_out, want_state, ms) = run(&k::delta());
            print!("delta rule, {count} positions, {copies} copies: DELTA {ms:.2} ms");
            for (name, source) in [("held (delta_runs)", k::delta_runs()), ("by chunks of 8 (delta_pieces)", k::delta_pieces()), ("by chunks of 8 alone (delta_chunks, for runs past 8)", k::delta_chunks()), ("the state asked for first", crate::gpu2::delta_fetch(&k::delta())), ("relay of 4, a position at a time", k::delta_relay_each(4)), ("relay of 2", k::delta_relay_hoisted(2)), ("relay of 4", k::delta_relay_hoisted(4)), ("relay of 8", k::delta_relay_hoisted(8))] {
                let (out, state, ms) = run(&source);
                let (differ_out, differ_state) = (out.iter().zip(&want_out).filter(|(a, b)| a != b).count(), state.iter().zip(&want_state).filter(|(a, b)| a != b).count());
                print!("; {name} {ms:.2} ms, {differ_out} of {} words of the output and {differ_state} of {} of the state differ", want_out.len(), want_state.len());
                all_same &= differ_out == 0 && differ_state == 0;
            }
            // One copy a run (k::delta_relay_once) as the engine holds it, the state in two copies
            // (COPIES 2, SLOT_OF 8: copy 1 of the two in Pos.slot 3 + 8): the output and the last
            // position's state in copy 0; then every number of kept positions walked again from copy
            // 1 into copy 0 (k::delta_replay): DELTA's words, its copies k::ring names.
            if copies > 1 && (2..=8).contains(&count) {
                let one = values * dk * dk;
                let submit = |kernel: &wgpu::ComputePipeline, bind: &wgpu::BindGroup| {
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(kernel);
                        pass.set_bind_group(0, bind, &[]);
                        pass.dispatch_workgroups(values as u32, 1, 1);
                    }
                    gpu.queue.submit([enc.finish()]);
                    gpu.wait();
                };
                let two = [&constants[..5], &[("COPIES", 2.0), ("SLOT_OF", copies as f64)]].concat();
                let (once, replay) = (gpu.kernel(&k::delta_relay_once(4), &two), gpu.kernel(&k::delta_replay(4), &two));
                let held: Vec<u8> = [vec![0u32; one], start[slot * one..][..one].to_vec()].concat().iter().flat_map(|w| w.to_le_bytes()).collect();
                let (state, out, saved, pp) = (gpu.weights(&held), gpu.storage((count * values * dk * 4) as u64), gpu.storage((8 * values * (2 * dk + 2) * 4) as u64), gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST));
                gpu.queue.write_buffer(&pp, 0, &k::run(0, count, 0, slot + copies));
                submit(&once, &gpu.bind(&once, &[&pp, &u, &p, &a_neg, &dt, &gamma, &state, &out, &saved]));
                let want = |kept: usize| &want_state[k::ring(slot, count, kept, copies) % copies * one..][..one];
                let (out, got) = (words(gpu, &out), words(gpu, &state));
                let differ_out = out.iter().zip(&want_out).filter(|(a, b)| a != b).count();
                let mut differ_state = got[..one].iter().zip(want(count)).filter(|(a, b)| a != b).count() + got[one..].iter().zip(&start[slot * one..][..one]).filter(|(a, b)| a != b).count();
                for kept in 1..count {
                    let rp = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
                    gpu.queue.write_buffer(&rp, 0, &k::run(0, kept, 0, 1));
                    submit(&replay, &gpu.bind(&replay, &[&rp, &saved, &state]));
                    differ_state += words(gpu, &state)[..one].iter().zip(want(kept)).filter(|(a, b)| a != b).count();
                }
                print!("; one copy a run in two and its kept positions walked again: {differ_out} of {} words of the output and {differ_state} of {} of the states differ", want_out.len(), (count + 1) * one);
                all_same &= differ_out == 0 && differ_state == 0;
            }
            println!();
        }
    }
    all_same
}

/// A long run's convolution a thread a channel and position, then the state's copies (qwen4_kernels `conv_long`,
/// `conv_ring`), against CONV's walk, on random inputs at Qwen4-35B-A3B's shapes: runs of 1 to 2,048 positions, from a
/// state in one copy and in a ring of eight: every word of u and of the state. Prints where they first differ.
fn conv_bits(gpu: &Gpu) -> bool {
    let (channels, row) = (8192usize, 12352usize);
    let mut all_same = true;
    for (copies, slot) in [(1usize, 0usize), (8, 3)] {
        let constants = [("CHANNELS", channels as f64), ("ROW", row as f64), ("COPIES", copies as f64)];
        // KBENCH_CONV_FORM=late: `now` asked for after the three before it, as first written (wrong numbers on this driver).
        let source = match std::env::var("KBENCH_CONV_FORM").as_deref() {
            Ok("late") => k::conv_long().replacen("    let now = p[t * ROW + c];\n", "", 1).replace("    let v = weight", "    let now = p[t * ROW + c];\n    let v = weight"),
            _ => k::conv_long(),
        };
        let (walk, long, ring) = (gpu.kernel(&k::conv(), &constants), gpu.kernel(&source, &constants), gpu.kernel(&k::conv_ring(), &constants));
        for count in [1usize, 2, 3, 4, 5, 9, 23, 64, 300, 2048] {
            let seed = 1300 + 10 * count as u64 + copies as u64;
            let p = filled(gpu, count * row * 4, Fill::Floats(-1.0, 1.0), seed);
            let w = filled(gpu, channels * 4 * 4, Fill::Floats(-1.0, 1.0), seed + 1);
            let start = words(gpu, &filled(gpu, copies * 3 * channels * 4, Fill::Floats(-1.0, 1.0), seed + 2));
            let params = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&params, 0, &k::run(0, count, 0, slot));
            let run = |two: bool| {
                let (state, u) = (gpu.weights(&start.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()), gpu.storage((count * channels * 4) as u64));
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    match two {
                        false => {
                            pass.set_pipeline(&walk);
                            pass.set_bind_group(0, &gpu.bind(&walk, &[&params, &p, &w, &state, &u]), &[]);
                            pass.dispatch_workgroups(channels.div_ceil(64) as u32, 1, 1);
                        }
                        true => {
                            pass.set_pipeline(&long);
                            pass.set_bind_group(0, &gpu.bind(&long, &[&params, &p, &w, &state, &u]), &[]);
                            pass.dispatch_workgroups(channels.div_ceil(64) as u32, count.div_ceil(4) as u32, 1);
                            pass.set_pipeline(&ring);
                            pass.set_bind_group(0, &gpu.bind(&ring, &[&params, &p, &state]), &[]);
                            pass.dispatch_workgroups(channels.div_ceil(64) as u32, 1, 1);
                        }
                    }
                }
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                (words(gpu, &u), words(gpu, &state))
            };
            let ((want_u, want_state), (u, state)) = (run(false), run(true));
            if count == 1 && copies == 1 && std::env::var_os("KBENCH_CONV_SHOW").is_some() {
                let (pw, ww) = (words(gpu, &p), words(gpu, &w));
                let f = |x: u32| f32::from_bits(x);
                for c in [0usize, 1, 8191] {
                    let (s0, s1, s2, now) = (f(start[c]), f(start[channels + c]), f(start[2 * channels + c]), f(pw[c]));
                    let v = f(ww[4 * c]) * s0 + f(ww[4 * c + 1]) * s1 + f(ww[4 * c + 2]) * s2 + f(ww[4 * c + 3]) * now;
                    println!("channel {c}: state {s0} {s1} {s2}, now {now}, weights {:?}: CPU {} (silu {}), CONV {}, the long kernel {}", &ww[4 * c..4 * c + 4].iter().map(|&x| f(x)).collect::<Vec<_>>(), v, v / (1.0 + (-v).exp()), f(want_u[c]), f(u[c]));
                }
            }
            let first = |a: &[u32], b: &[u32]| a.iter().zip(b).position(|(x, y)| x != y);
            let (du, ds) = (u.iter().zip(&want_u).filter(|(a, b)| a != b).count(), state.iter().zip(&want_state).filter(|(a, b)| a != b).count());
            println!("convolution, {count} positions, {copies} copies from {slot}: {du} of {} words of u differ (first at {:?}), {ds} of {} of the state (first at {:?})", u.len(), first(&u, &want_u), state.len(), first(&state, &want_state));
            all_same &= du == 0 && ds == 0;
        }
    }
    all_same
}

/// The write-backs with every element asked for at once (qwen4_kernels `after_moe_at`,
/// `after_mixer_at`) against AFTER_MOE and AFTER_MIXER, on random inputs at Qwen4-35B-A3B's width
/// (2,048) and Flash-Next's (2,560), runs of 1, 3 and 8 positions, the first layer's and the
/// others': every word of x and n. Prints the time of each, 30 dispatches in one pass.
fn writes_bits(gpu: &Gpu) -> bool {
    let mut all_same = true;
    for d in [2048usize, 2560] {
        let experts = if d == 2048 { 256 } else { 512 };
        for count in [1usize, 3, 8] {
            let seed = (d + count) as u64 * 10;
            let inputs: Vec<Buffer> = [(count * d, -1.0, 1.0), (count * (experts + 1), -3.0, 3.0), (count * d, -1.0, 1.0), (count * d, -1.0, 1.0), (count * 4, 0.5, 2.0), (4 * d, 0.5, 1.5)]
                .iter()
                .enumerate()
                .map(|(i, &(n, lo, hi))| filled(gpu, n * 4, Fill::Floats(lo, hi), seed + i as u64))
                .collect();
            let start = words(gpu, &filled(gpu, count * 4 * d * 4, Fill::Floats(-2.0, 2.0), seed + 9));
            let run = |source: &str, constants: &[(&str, f64)], moe: bool| {
                let kernel = gpu.kernel(source, constants);
                let x = gpu.weights(&start.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
                let n = gpu.storage((count * 4 * d * 4) as u64);
                let [fsh, logits, gpu_sum, cpu_sum, w, gamma] = [&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5]];
                let bind = match moe {
                    true => gpu.bind(&kernel, &[&x, fsh, logits, gpu_sum, cpu_sum, w, gamma, &n]),
                    false => gpu.bind(&kernel, &[&x, fsh, w, gamma, &n]),
                };
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&kernel);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(4, count as u32, 1);
                }
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                let got = (words(gpu, &x), words(gpu, &n));
                let t0 = std::time::Instant::now();
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&kernel);
                    pass.set_bind_group(0, &bind, &[]);
                    (0..30).for_each(|_| pass.dispatch_workgroups(4, count as u32, 1));
                }
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                (got, t0.elapsed().as_secs_f64() * 1e3)
            };
            let f = |v: usize| v as f64;
            for (name, old, new, constants, moe) in [
                ("after_moe, a later layer", k::after_moe(), k::after_moe_at(d), vec![("D", f(d)), ("EPS", 1e-6), ("FIRST", 0.0), ("GATE", f(experts))], true),
                ("after_moe, the first layer", k::after_moe(), k::after_moe_at(d), vec![("D", f(d)), ("EPS", 1e-6), ("FIRST", 1.0), ("GATE", f(experts))], true),
                ("after_mixer", k::after_mixer(), k::after_mixer_at(d), vec![("D", f(d)), ("EPS", 1e-6)], false),
            ] {
                let new = new.expect("a write-back written out at this width");
                let ((want_x, want_n), ms_old) = run(&old, &constants, moe);
                let ((x, n), ms_new) = run(&new, &constants, moe);
                let (dx, dn) = (x.iter().zip(&want_x).filter(|(a, b)| a != b).count(), n.iter().zip(&want_n).filter(|(a, b)| a != b).count());
                println!("{name}, width {d}, {count} positions: {ms_old:.2} ms as it is, {ms_new:.2} written out (30 dispatches, with the submission); {dx} of {} words of x and {dn} of n differ", want_x.len());
                all_same &= dx == 0 && dn == 0;
            }
        }
    }
    all_same
}

pub fn all(args: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let which = args.first().map_or("all", |s| s.as_str());
    let mut same = true;
    if which == "all" || which == "routed" {
        same &= routed_bits(&gpu);
    }
    if which == "all" || which == "attention" {
        same &= attention_bits(&gpu);
    }
    if which == "all" || which == "products" {
        same &= product_bits(&gpu);
    }
    if which == "all" || which == "picks" {
        same &= pick_bits(&gpu);
    }
    if which == "all" || which == "select" {
        same &= select_bits(&gpu);
    }
    if which == "all" || which == "delta" {
        same &= delta_bits(&gpu);
    }
    if which == "all" || which == "experts" {
        same &= expert_bits(&gpu);
    }
    if which == "all" || which == "conv" {
        same &= conv_bits(&gpu);
    }
    if which == "all" || which == "writes" {
        same &= writes_bits(&gpu);
    }
    if which == "all" || which == "mixer" {
        same &= crate::fuse::mixer_bits(&gpu);
    }
    if which == "all" || which == "nl" {
        same &= nl_bits(&gpu);
    }
    if which == "all" || which == "group" {
        same &= group_bits(&gpu);
    }
    if which == "all" || which == "class" {
        same &= class_bits(&gpu);
    }
    println!("{}", if same { "the same bits" } else { "THE BITS DIFFER" });
}
