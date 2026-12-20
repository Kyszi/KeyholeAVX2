//! Products of a matrix and a run's rows (PRODUCT): the walks that read a matrix in Q8_0,
//! IQ4_NL, f32 or bf16, and the kernels over Q8_0, IQ4_NL and Q4_0 (`q8`, `iq4`, `q4_0`, `q4`).

use super::*;

/// The products: y = W x for ROWS rows of BLOCKS blocks of 32 weights, for each position of the
/// run. A workgroup of 64 threads takes R rows and T positions: one of each for a step, RB and
/// TB for a batch, which reads each weight once for TB positions and each input once for RB
/// rows. Each thread takes every 64th word of a row, each row starting its walk 256 bytes
/// further on than the one before (kernels::Q8's order: rows of 4096 bytes all at the same
/// offset ran at a third of the speed); so a workgroup's rows are PERIOD apart, rows whose walks
/// start at the same word, and a thread reads the same inputs for each. Then kernels::REDUCE's
/// tree for each row and position. Dispatch (ceil(count / T), 256, ceil(tiles / 256)), tiles
/// as `tiles` counts them (ROWS for a step).
const PRODUCT: &str = r#"
override ROWS: u32;
override BLOCKS: u32;        // blocks of 32 weights in a row
override PERIOD: u32 = 1u;   // a workgroup's rows are this many apart
const R = ROWS_PERu;
const T = POSITIONS_PERu;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;   // [position][BLOCKS * 8]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [position][ROWS]

var<workgroup> parts: array<f32, R * T * 64>; // [row * T + position][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let tile = group.y + 256u * group.z;
    let r0 = tile % PERIOD + PERIOD * R * (tile / PERIOD); // the rows r0 + PERIOD i
    if (r0 >= ROWS) {
        return;
    }
    let first = group.x * T;
    var xb: array<u32, T>; // each position's x, in vec4; one past the run is computed again, not written
    for (var t = 0u; t < T; t++) {
        xb[t] = min(first + t, pp.count - 1u) * BLOCKS * 8u;
    }
    var acc: array<f32, R * T>;
    WALK
    for (var s = 0u; s < R * T; s++) {
        parts[s * 64u + lane] = acc[s];
    }
    for (var half = 32u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane < half) {
            for (var s = 0u; s < R * T; s++) {
                parts[s * 64u + lane] += parts[s * 64u + lane + half];
            }
        }
    }
    workgroupBarrier();
    if (lane < R * T) {
        let r = r0 + PERIOD * (lane / T);
        let t = first + lane % T;
        if (r < ROWS && t < pp.count) {
            y[t * ROWS + r] = parts[lane * 64u];
        }
    }
}
"#;

/// Q8_0, split by kernels::split with head 2 and body 32: the rows' 32-byte bodies as words,
/// then their fp16 scales, two to a word. kernels::Q8's walk.
const Q8_WALK: &str = r#"
    let words = BLOCKS * 8u;
    let start = r0 * 64u % words; // that of each of the rows
    for (var j = lane + start; j < words + start; j += 64u) {
        let k = select(j, j - words, j >= words);
        var xs: array<vec4<f32>, T>;
        for (var t = 0u; t < T; t++) {
            xs[t] = x[xb[t] + k];
        }
        for (var i = 0u; i < R; i++) {
            let r = min(r0 + PERIOD * i, ROWS - 1u); // a row past the end is computed again, not written
            let b = r * BLOCKS + k / 8u;
            let scale = unpack2x16float(w[ROWS * BLOCKS * 8u + b / 2u])[b % 2u];
            let q = vec4<f32>(unpack4xI8(w[r * BLOCKS * 8u + k]));
            for (var t = 0u; t < T; t++) {
                acc[i * T + t] = fma(scale, dot4(q, xs[t], 0.0), acc[i * T + t]);
            }
        }
    }
"#;

/// IQ4_NL, split by kernels::split with head 2 and body 16: every block's 16 bytes of codes as
/// four words, then the blocks' fp16 scales two to a word (the layout of the IQ4_NL experts).
/// Byte j of a block holds weight j in its low nibble and weight 16 + j in its high one.
const IQ4_WALK: &str = r#"
    let words = BLOCKS * 4u;
    let start = r0 * 64u % words;
    for (var j = lane + start; j < words + start; j += 64u) {
        let k = select(j, j - words, j >= words);
        let xo = (k / 4u) * 8u + k % 4u;
        var xs: array<vec4<f32>, T>;
        var xt: array<vec4<f32>, T>;
        for (var t = 0u; t < T; t++) {
            xs[t] = x[xb[t] + xo];
            xt[t] = x[xb[t] + xo + 4u];
        }
        for (var i = 0u; i < R; i++) {
            let r = min(r0 + PERIOD * i, ROWS - 1u);
            let b = r * BLOCKS + k / 4u;
            let d = unpack2x16float(w[ROWS * words + b / 2u])[b % 2u];
            let q = w[r * words + k];
            let lo = vec4<f32>(NL[q & 15u], NL[(q >> 8u) & 15u], NL[(q >> 16u) & 15u], NL[(q >> 24u) & 15u]);
            let hi = vec4<f32>(NL[(q >> 4u) & 15u], NL[(q >> 12u) & 15u], NL[(q >> 20u) & 15u], NL[q >> 28u]);
            for (var t = 0u; t < T; t++) {
                acc[i * T + t] = fma(d, dot4(hi, xt[t], dot4(lo, xs[t], 0.0)), acc[i * T + t]);
            }
        }
    }
"#;

/// f32 rows of BLOCKS * 32 (the router, with the shared expert's gate as its last row), four
/// at a time; every 64th vec4 from the row's start, so PERIOD is 1.
pub(super) const F32_WALK: &str = r#"
    for (var k = lane; k < BLOCKS * 8u; k += 64u) {
        var xs: array<vec4<f32>, T>;
        for (var t = 0u; t < T; t++) {
            xs[t] = x[xb[t] + k];
        }
        for (var i = 0u; i < R; i++) {
            let v = wf[min(r0 + PERIOD * i, ROWS - 1u) * BLOCKS * 8u + k];
            for (var t = 0u; t < T; t++) {
                acc[i * T + t] = dot4(v, xs[t], acc[i * T + t]);
            }
        }
    }
"#;

/// bf16 rows of BLOCKS * 32, two weights a word, the first in the word's low half; a weight is
/// the top half of an f32 (the routers, which the file holds as f32 whose low halves are all
/// zero, and the indexer's projections). F32_WALK's walk and order of operations on the same
/// values: the numbers of the weights kept as f32, from half the bytes.
pub(super) const BF16_WALK: &str = r#"
    for (var k = lane; k < BLOCKS * 8u; k += 64u) {
        var xs: array<vec4<f32>, T>;
        for (var t = 0u; t < T; t++) {
            xs[t] = x[xb[t] + k];
        }
        for (var i = 0u; i < R; i++) {
            let at = min(r0 + PERIOD * i, ROWS - 1u) * BLOCKS * 16u + 2u * k;
            let two = vec2<u32>(w[at], w[at + 1u]);
            let v = vec4<f32>(bitcast<f32>(two.x << 16u), bitcast<f32>(two.x & 0xffff0000u), bitcast<f32>(two.y << 16u), bitcast<f32>(two.y & 0xffff0000u));
            for (var t = 0u; t < T; t++) {
                acc[i * T + t] = dot4(v, xs[t], acc[i * T + t]);
            }
        }
    }
"#;

/// A 4-bit code -> its level (ggml's kvalues_iq4nl), to be multiplied by the block's scale.
pub(super) const NL: &str = "const NL = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);\n";

/// The levels NL holds, as its source spells them (`q4_0` puts Q4_0's in their place).
const NL_LEVELS: &str = "array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0)";

/// A kernel over IQ4_NL (or Q4_0) weights with its table of levels in workgroup memory, which its
/// first thread fills before anything else, in place of NL, a constant array the kernel indexes
/// by codes it reads. The driver makes each such index a load from memory (in the VRAM experts'
/// gate and up at Qwen4-35B-A3B's shapes, 128 of a thread's 176 loads; `kbench isa experts_in`),
/// and loads from memory are counted together and come back in order: to use a level, a thread
/// waits for every weight it asked for before it, so the levels' loads stood between the
/// weights' and the adds. A load from workgroup memory is counted apart: a thread asks for all
/// its weights, then takes each word's levels as its weights come. The same levels, so the same
/// bits (`kbench rewrites nl`). At Qwen4-35B-A3B's shapes kbench took the shared and VRAM experts
/// from 2.28 and 2.27 ms to 2.01 and 2.04 a step, and from 3.65 and 3.69 to 3.12 and 3.13 a run of
/// 4 (the table written by 16 threads at once: 2.05 and 2.02, 3.08 and 3.01; in another job a run
/// of 2 2.62 to 2.37 and 2.38). On the engine the passes took as long: there the GPU waits for the
/// CPU's sums after these kernels (results/qwen-kernels.md). (Without a table, each level computed
/// from its code, the driver asked for the weights a few at a time and the kernel was no faster.)
/// The kernel's main must be declared as the products' and the experts' kernels declare it, with
/// 64 threads or more.
pub fn levels_shared(source: &str) -> String {
    let main = "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {";
    let start = source.find("const NL = ").expect("an IQ4_NL or Q4_0 kernel with its levels in NL");
    let end = start + source[start..].find(';').expect("NL's declaration ends") + 1;
    let levels = &source[start + "const NL = ".len()..end - 1];
    let source = format!("{}var<workgroup> NL: array<f32, 16>;{}", &source[..start], &source[end..]);
    swap(&source, main, &format!("{main}\n    if (lane == 0u) {{\n        NL = {levels};\n    }}\n    workgroupBarrier();"))
}

/// Steps of a thread's walk that a step's product asks the memory for before it uses any
/// (`step_walk`).
const AHEAD: usize = 4;

/// One step of Q8_WALK and of IQ4_WALK for one row and one position, in two parts: what it asks
/// the memory for, and what it adds to the thread's sum. `#` is the step's number among those
/// asked for together.
const Q8_STEP: [&str; 2] = [
    "        let j# = j + #u * 64u;\n        let k# = select(j#, j# - words, j# >= words);\n        let x# = x[xb[0] + k#];\n        let b# = r0 * BLOCKS + k# / 8u;\n        let s# = w[ROWS * BLOCKS * 8u + b# / 2u];\n        let q# = w[r0 * BLOCKS * 8u + k#];\n",
    "        acc[0] = fma(unpack2x16float(s#)[b# % 2u], dot4(vec4<f32>(unpack4xI8(q#)), x#, 0.0), acc[0]);\n",
];
const IQ4_STEP: [&str; 2] = [
    "        let j# = j + #u * 64u;\n        let k# = select(j#, j# - words, j# >= words);\n        let o# = (k# / 4u) * 8u + k# % 4u;\n        let x# = x[xb[0] + o#];\n        let t# = x[xb[0] + o# + 4u];\n        let b# = r0 * BLOCKS + k# / 4u;\n        let s# = w[ROWS * words + b# / 2u];\n        let q# = w[r0 * words + k#];\n",
    "        acc[0] = fma(unpack2x16float(s#)[b# % 2u], dot4(vec4<f32>(NL[(q# >> 4u) & 15u], NL[(q# >> 12u) & 15u], NL[(q# >> 20u) & 15u], NL[q# >> 28u]), t#, dot4(vec4<f32>(NL[q# & 15u], NL[(q# >> 8u) & 15u], NL[(q# >> 16u) & 15u], NL[(q# >> 24u) & 15u]), x#, 0.0)), acc[0]);\n",
];

/// A step's walk (one row and one position a workgroup) over rows of `words` words a block:
/// Q8_WALK's or IQ4_WALK's words in their order, the same fused multiply-adds on them in the
/// same order, but AHEAD steps asked for before the first of them is used. A thread that waits
/// for each word before it asks for the next spends the memory's latency a step, and a matrix
/// of few rows has too few threads for that to hide behind the others' reads: the mixers' two
/// products of 324 rows by 10,240 took 20.1 and 17.9 us, and take 9.4 and 9.6 so (2 ahead:
/// 11.8 and 10.5; 8: 10.2 and 11.6); the large products are as they were (kbench narrow).
fn step_walk(words: usize, step: [&str; 2]) -> String {
    let all = |text: &str| (0..AHEAD).map(|a| text.replace('#', &a.to_string())).collect::<String>();
    let (ask, add) = (all(step[0]), all(step[1]));
    let (one, last) = (step[0].replace('#', "0"), step[1].replace('#', "0"));
    format!("    let words = BLOCKS * {words}u;\n    let start = r0 * 64u % words;\n    var j = lane + start;\n    for (; j + {}u < words + start; j += {}u) {{\n{ask}{add}    }}\n    for (; j < words + start; j += 64u) {{\n{one}{last}    }}\n", 64 * (AHEAD - 1), 64 * AHEAD)
}

/// One step of Q8_WALK and of IQ4_WALK for one row and a short run's positions, in three parts:
/// what it asks the memory for once, what it asks for each position (`@`), and what it adds to
/// each position's sum. `#` is the step's number among those asked for together.
const Q8_SHORT: [&str; 3] = [
    "        let j# = j + #u * 64u;\n        let k# = select(j#, j# - words, j# >= words);\n        let b# = r0 * BLOCKS + k# / 8u;\n        let s# = w[ROWS * BLOCKS * 8u + b# / 2u];\n        let q# = w[r0 * BLOCKS * 8u + k#];\n",
    "        let x#_@ = x[xb[@] + k#];\n",
    "        acc[@] = fma(unpack2x16float(s#)[b# % 2u], dot4(vec4<f32>(unpack4xI8(q#)), x#_@, 0.0), acc[@]);\n",
];
const IQ4_SHORT: [&str; 3] = [
    "        let j# = j + #u * 64u;\n        let k# = select(j#, j# - words, j# >= words);\n        let o# = (k# / 4u) * 8u + k# % 4u;\n        let b# = r0 * BLOCKS + k# / 4u;\n        let s# = w[ROWS * words + b# / 2u];\n        let q# = w[r0 * words + k#];\n",
    "        let x#_@ = x[xb[@] + o#];\n        let t#_@ = x[xb[@] + o# + 4u];\n",
    "        acc[@] = fma(unpack2x16float(s#)[b# % 2u], dot4(vec4<f32>(NL[(q# >> 4u) & 15u], NL[(q# >> 12u) & 15u], NL[(q# >> 20u) & 15u], NL[q# >> 28u]), t#_@, dot4(vec4<f32>(NL[q# & 15u], NL[(q# >> 8u) & 15u], NL[(q# >> 16u) & 15u], NL[(q# >> 24u) & 15u]), x#_@, 0.0)), acc[@]);\n",
];

/// `step_walk` for a short run's `positions` (one row a workgroup): each step's words read once
/// and its x for every position, AHEAD steps asked for before the first is used, then each
/// position's fused multiply-add in Q8_WALK's and IQ4_WALK's order, so every position gets the
/// step's bits (`kbench rewrites products`). Used for runs of 2: at Qwen4-35B-A3B's shapes kbench
/// took a run of 2's layers up to their picks from 8.02 to 7.62 ms. A run of 4 so took 9.52 for
/// 9.09 and its shared expert 4.06 for 3.74 (results/qwen-kernels.md, "Qwen4-35B-A3B's shapes"),
/// so runs of 4 keep Q8_WALK and IQ4_WALK, but for the products of few rows (`ahead`, qwen4.rs
/// AHEAD_ROWS: the mixers' down products of 260 rows, where a run of 4's layers up to their picks
/// took 8.49 and 8.38 ms for 8.65 and 8.64; the twentieth pass).
fn short_walk(words: usize, step: [&str; 3], positions: usize) -> String {
    let steps = |n: usize| {
        let (mut ask, mut add) = (String::new(), String::new());
        for a in (0..n).map(|a| a.to_string()) {
            ask += &step[0].replace('#', &a);
            for t in (0..positions).map(|t| t.to_string()) {
                ask += &step[1].replace('#', &a).replace('@', &t);
                add += &step[2].replace('#', &a).replace('@', &t);
            }
        }
        ask + &add
    };
    format!("    let words = BLOCKS * {words}u;\n    let start = r0 * 64u % words;\n    var j = lane + start;\n    for (; j + {}u < words + start; j += {}u) {{\n{}    }}\n    for (; j < words + start; j += 64u) {{\n{}    }}\n", 64 * (AHEAD - 1), 64 * AHEAD, steps(AHEAD), steps(1))
}

pub(super) fn product(walk: &str, rows: usize, positions: usize) -> String {
    let source = PRODUCT.replace("WALK", walk).replace("ROWS_PER", &rows.to_string()).replace("POSITIONS_PER", &positions.to_string());
    [POS, DOT4, &source].concat()
}

/// The products' kernels, for `rows` rows and `positions` positions a workgroup.
pub fn q8(rows: usize, positions: usize) -> String {
    match (rows, positions) {
        (1, 1) => product(&step_walk(8, Q8_STEP), rows, positions),
        (1, 2) => product(&short_walk(8, Q8_SHORT, positions), rows, positions),
        _ => product(Q8_WALK, rows, positions),
    }
}

/// A Q8_0 product's kernel of one row and `positions` positions a workgroup (`source`, as `q8`
/// makes it, through `into` or not) with `short_walk`'s walk in place of Q8_WALK, so that a thread
/// asks for AHEAD steps at once, as a run of 2's does: the same fused multiply-adds in the same
/// order. None for a kernel without Q8_WALK.
pub fn ahead(source: &str, positions: usize) -> Option<String> {
    source.contains(Q8_WALK).then(|| source.replacen(Q8_WALK, &short_walk(8, Q8_SHORT, positions), 1))
}

pub fn iq4(rows: usize, positions: usize) -> String {
    match (rows, positions) {
        (1, 1) => [NL, &product(&step_walk(4, IQ4_STEP), rows, positions)].concat(),
        (1, 2) => [NL, &product(&short_walk(4, IQ4_SHORT, positions), rows, positions)].concat(),
        _ => [NL, &product(IQ4_WALK, rows, positions)].concat(),
    }
}

/// The mixer's low-rank step, its up product and its output in one kernel (section 5): what
/// LOWRANK, the product of hc_attn_up or hc_ffn_up (or the output mixer's) and COMBINE compute,
/// one after another, for a step and a short run. A workgroup takes the four rows of the up
/// product that make element `tile` of the four streams (rows PERIOD = D apart, R = 4) and T
/// positions: it reads its input a = silu(c / 4) as LOWRANK makes it, straight from c; walks
/// the rows as the products' kernels of several rows and positions do (Q8_WALK, IQ4_WALK: each
/// row's and position's sum in the step kernel's order); halves the sums as they do; and then
/// h = (1/4) Σ_s n_s σ(g_s) of the element as COMBINE writes it, so that g never leaves the
/// workgroup. The workgroup of element 0 writes w_s = 2 σ(c / 4) of the INJECT rows after the
/// low ones, as LOWRANK does (none at the output). Three dispatches become one, and g_up and a
/// are not written. Every word is the three kernels' (`kbench rewrites mixer`).
/// Dispatch (ceil(count / T), 256, ceil(D / 256)), with PERIOD = D.
pub fn mixer_up(iq4: bool, positions: usize) -> String {
    let source = fused_up(if iq4 { IQ4_WALK } else { Q8_WALK }, positions);
    if iq4 {
        [NL, &source].concat()
    } else {
        source
    }
}

/// `mixer_up` with the up product's weights in BF16 (BF16_WALK: its rows' walks all start at word 0, PERIOD 1 apart
/// from the four streams' D): ISTA-DASLab's files hold output_hc_up so.
pub fn mixer_up_bf16(positions: usize) -> String {
    fused_up(BF16_WALK, positions)
}

fn fused_up(walk: &str, positions: usize) -> String {
    let walk = walk.replace("x[xb[t] + k]", "act(xb[t] + k)").replace("x[xb[t] + xo]", "act(xb[t] + xo)").replace("x[xb[t] + xo + 4u]", "act(xb[t] + xo + 4u)");
    let source = product(&walk, 4, positions);
    let source = swap(
        &source,
        "@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;   // [position][BLOCKS * 8]\n@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [position][ROWS]\n",
        "override D: u32;             // a stream's width: ROWS / 4\noverride CROW: u32;          // floats of a position's c: the low rows, then INJECT\noverride INJECT: u32;\n\n@group(0) @binding(2) var<storage, read> c: array<vec4<f32>>;   // [position][CROW / 4]: the down product's\n@group(0) @binding(3) var<storage, read_write> h: array<f32>;   // [position][D]: the mixer's output\n@group(0) @binding(4) var<storage, read> n: array<f32>;         // [position][4][D]: the normed streams\n@group(0) @binding(5) var<storage, read_write> inj: array<f32>; // [position][INJECT]: w_s\n\n// LOWRANK's a = silu(c / 4) of four of a position's low rows.\nfn act(i: u32) -> vec4<f32> {\n    let v = c[i] / 4.0;\n    return v / (1.0 + exp(-v));\n}\n",
    );
    let source = swap(&source, "        xb[t] = min(first + t, pp.count - 1u) * BLOCKS * 8u;\n", "        xb[t] = min(first + t, pp.count - 1u) * (CROW / 4u);\n");
    let source = swap(
        &source,
        "    var acc: array<f32, R * T>;\n",
        "    // LOWRANK's w_s, by the workgroup of element 0; and the n of this element that COMBINE takes, asked for before the walk.\n    if (r0 == 0u && lane < INJECT * T) {\n        let ti = first + lane / INJECT;\n        if (ti < pp.count) {\n            let i = ti * CROW + CROW - INJECT + lane % INJECT;\n            inj[ti * INJECT + lane % INJECT] = 2.0 * (1.0 / (1.0 + exp(-(c[i / 4u][i % 4u] / 4.0))));\n        }\n    }\n    let tn = first + lane;\n    var ns = vec4<f32>(0.0);\n    if (lane < T && tn < pp.count) {\n        for (var s = 0u; s < 4u; s++) {\n            ns[s] = n[(tn * 4u + s) * D + r0];\n        }\n    }\n    var acc: array<f32, R * T>;\n",
    );
    swap(
        &source,
        "    if (lane < R * T) {\n        let r = r0 + PERIOD * (lane / T);\n        let t = first + lane % T;\n        if (r < ROWS && t < pp.count) {\n            y[t * ROWS + r] = parts[lane * 64u];\n        }\n    }\n",
        "    // COMBINE's sum of the element's four streams, g_s the halving's of row r0 + D s.\n    if (lane < T && tn < pp.count) {\n        var sum = 0.0;\n        for (var s = 0u; s < 4u; s++) {\n            sum = fma(1.0 / (1.0 + exp(-parts[(s * T + lane) * 64u])), ns[s], sum);\n        }\n        h[tn * D + r0] = sum / 4.0;\n    }\n",
    )
}

/// A kernel over IQ4_NL weights as one over Q4_0, the format of the head's file (qwen4.rs
/// `Head`): a block is stored the same way, and a code's level is the code less 8
/// (ggml-quants.c, dequantize_row_q4_0). The levels are swapped where the kernel spells them, in
/// NL or in the table it fills (`levels_shared`).
pub fn q4_0(source: String) -> String {
    swap(&source, NL_LEVELS, "array<f32, 16>(-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)")
}

pub fn q4(rows: usize, positions: usize) -> String {
    q4_0(iq4(rows, positions))
}
