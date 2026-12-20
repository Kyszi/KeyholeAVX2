//! The GPU kernels over packed weights, and the layout they read.
//!
//! Every product has one workgroup (64 threads, one GPU wave) per output row. The threads
//! share the row out word by word, so a wave reads one contiguous stretch of memory and
//! does little work in sequence; then they add their shares up (`REDUCE`). A thread that
//! walks a whole row by itself is 3 to 4 times slower: the GPU then has few waves in
//! flight and waits on memory (results/archive/engine.md).

use crate::store::Store;

/// The layout the GPU reads packed weights in (mxfp4.rs, where the store uses it too).
pub use crate::mxfp4::{split, split_into};

/// One expert (in RAM in `store`, as stored) as the expert kernels read it: gate, up and down,
/// each split. `dst` is `store.expert_bytes()` long.
pub fn pack_expert(store: &Store, id: u32, dst: &mut [u8]) {
    let (matrix, head, body) = (store.matrix_bytes(), store.format.head(), store.format.body());
    for part in 0..3 {
        split(store.matrix(id, part), &mut dst[part * matrix..][..matrix], head, body);
    }
}

/// Adds up what the threads of a workgroup left in part[]: afterwards part[i * SPAN] holds
/// the sum of span i, for spans of SPAN threads (SPAN is 16, 32 or 64).
pub(crate) const REDUCE: &str = r#"
var<workgroup> part: array<f32, 64>;

fn reduce(lane: u32, span: u32) {
    workgroupBarrier();
    for (var half = span / 2u; half > 0u; half >>= 1u) {
        if (lane % span < half) {
            part[lane] += part[lane + half];
        }
        workgroupBarrier();
    }
}
"#;

/// For kernels of one workgroup of 256 threads (`WIDE`): afterwards wide[0] holds the sum, or
/// with `biggest` the maximum, of what the threads left in wide[].
pub(crate) const FOLD: &str = r#"
const WIDE = 256u;
var<workgroup> wide: array<f32, 256>;

fn fold(lane: u32, biggest: bool) {
    workgroupBarrier();
    for (var half = WIDE / 2u; half > 0u; half >>= 1u) {
        if (lane < half) {
            let a = wide[lane];
            let b = wide[lane + half];
            wide[lane] = select(a + b, max(a, b), biggest);
        }
        workgroupBarrier();
    }
}
"#;

/// Workgroups a product of `rows` rows needs, as (x, y): one per row, 256 to a line.
pub fn groups(rows: usize) -> (u32, u32) {
    (256, rows.div_ceil(256) as u32)
}

/// y = W x + bias for a Q8_0 matrix (ADD = 1: y += W x + bias).
pub const Q8: &str = r#"
override ROWS: u32;
override BLOCKS: u32;        // blocks of 32 weights in a row
override ADD: u32 = 0u;

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let r = group.x + 256u * group.y;
    if (r >= ROWS) {
        return;
    }
    // This thread's share: every 64th word of the row, four weights each. Each row starts its
    // walk 256 bytes further on than the row before. Rows of 4096 bytes (attention's output
    // matrix) all read the same offset at once otherwise, and that ran at a third of the
    // speed: likely the reads then fall on few of the memory's channels.
    let words = BLOCKS * 8u;
    let start = r * 64u % words;
    var acc = 0.0;
    for (var j = lane + start; j < words + start; j += 64u) {
        let k = select(j, j - words, j >= words);
        let b = r * BLOCKS + k / 8u;
        let scale = unpack2x16float(w[ROWS * BLOCKS * 8u + b / 2u])[b % 2u];
        acc += scale * dot(vec4<f32>(unpack4xI8(w[r * BLOCKS * 8u + k])), x[k]);
    }
    part[lane] = acc;
    reduce(lane, 64u);
    if (lane == 0u) {
        var v = part[0] + bias[r];
        if (ADD == 1u) {
            v += y[r];
        }
        y[r] = v;
    }
}
"#;

pub fn q8() -> String {
    [REDUCE, Q8].concat()
}

// The experts of qwen4exp: IQ4_NL (or Q8_0), no biases, gate and up FF rows of COLS, down COLS
// rows of FF, up to 12 experts a token (Flash-Next uses 10). Each matrix is split (`split`,
// head 2, body 16): its codes as whole words, four to a block, then its blocks' fp16 scales,
// two to a word. Stored, a block is 18 bytes, so its codes would straddle words; split, a
// thread reads one word of codes and one of scales, and VRAM holds no more bytes than the file
// (unlike scales widened to f32, or blocks padded to 20 bytes: 11%).

/// A kernel of arithmetic alone, 268 million fused multiply-adds in `CLOCK_GROUPS` workgroups: its time says at
/// which clock the card runs at that moment (KEYHOLE_JOBS, `kbench card`). It writes next to nothing.
pub const CLOCK: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let s = f32(id.x) * 1e-9;
    var a = vec4<f32>(s, s + 0.1, s + 0.2, s + 0.3);
    var b = vec4<f32>(s + 0.4, s + 0.5, s + 0.6, s + 0.7);
    for (var i = 0u; i < 256u; i++) {
        a = fma(a, vec4<f32>(0.9999), vec4<f32>(0.0001));
        b = fma(b, vec4<f32>(0.9999), vec4<f32>(0.0001));
    }
    if (a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w == 1234.5) {
        out[0] = 1.0;
    }
}
"#;
pub const CLOCK_GROUPS: u32 = 2048;

/// What the IQ4_NL expert kernels are told about the token. 112 bytes (`routed`); a router
/// kernel that writes it on the GPU declares it from here.
pub(crate) const ROUTED: &str = r#"
struct Routed {
    n: u32,                       // experts of this layer and token that are in VRAM
    slot: array<vec4<u32>, 3>,    // where those are in the layer's buffer: expert j at slot[j / 4][j % 4]
    weight: array<vec4<f32>, 3>,  // their routing weights
}
"#;

/// The bytes of a `Routed` for up to 12 experts.
pub fn routed(slots: &[u32], weights: &[f32]) -> [u8; 112] {
    assert!(slots.len() <= 12 && weights.len() == slots.len(), "at most 12 experts, each with a weight");
    let mut words = [0u32; 28];
    words[0] = slots.len() as u32;
    words[4..4 + slots.len()].copy_from_slice(slots);
    for (word, weight) in words[16..].iter_mut().zip(weights) {
        *word = weight.to_bits();
    }
    let mut bytes = [0; 112];
    for (b, w) in bytes.chunks_exact_mut(4).zip(words) {
        b.copy_from_slice(&w.to_le_bytes());
    }
    bytes
}

/// Shared by the two IQ4_NL expert kernels: one word of a row of a matrix times a vector. A
/// layer's buffer holds its VRAM experts one after another; each is its gate, up and down matrix.
const IQ4NL: &str = r#"
override COLS: u32;          // the model's width: inputs of gate and up, outputs of down
override FF: u32;            // outputs of gate and up, inputs of down

@group(0) @binding(0) var<uniform> p: Routed;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> xin: array<vec4<f32>>;

// Words of one packed matrix (each has FF x COLS weights, 18 bytes for 32), and of one expert.
fn matrix() -> u32 { return FF * (COLS / 32u) * 18u / 4u; }
fn expert() -> u32 { return 3u * matrix(); }

// A 4-bit code -> its level (ggml's kvalues_iq4nl), to be multiplied by the block's scale.
const NL = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);

// Word k of row r of the matrix at word m (`rows` rows of `blocks` blocks) . (the vector at
// xin[xb..]). Byte j of a block holds weight j in its low nibble and weight 16 + j in its high one.
fn word(m: u32, rows: u32, blocks: u32, r: u32, k: u32, xb: u32) -> f32 {
    let b = r * blocks + k / 4u;
    let d = unpack2x16float(w[m + rows * blocks * 4u + b / 2u])[b % 2u];
    let q = w[m + r * blocks * 4u + k];
    let xa = xb + (k / 4u) * 8u + k % 4u;
    let lo = vec4<f32>(NL[q & 15u], NL[(q >> 8u) & 15u], NL[(q >> 16u) & 15u], NL[(q >> 24u) & 15u]);
    let hi = vec4<f32>(NL[(q >> 4u) & 15u], NL[(q >> 12u) & 15u], NL[(q >> 20u) & 15u], NL[q >> 28u]);
    return d * (dot(lo, xin[xa]) + dot(hi, xin[xa + 4u]));
}

fn slot(j: u32) -> u32 { return p.slot[j / 4u][j % 4u]; }

var<workgroup> parts: array<f32, 64u * R>; // [row][thread]
"#;

/// Rows of a matrix each workgroup of the IQ4_NL expert kernels computes; FF and COLS are
/// multiples of it. On the real file, ten experts a run, 2 and 1 taking turns after a warm-up:
/// 2 was faster than the 1 beside it in 6 of 7 pairs, at best 37 us against 41. 4 and 8 rows
/// were slower than 1 (in gate and up, 73 and 166 us a run against 61).
pub const NL_ROWS: usize = 2;

/// act[j] = silu(gate_j x) * (up_j x) for the experts in p.slot. A workgroup per (R rows,
/// expert): 32 threads on the gate rows, 32 on the up rows, each on every 32nd word. Dispatch
/// (FF / NL_ROWS, used): a workgroup past p.n does nothing.
const GATE_UP_NL: &str = r#"
@group(0) @binding(3) var<storage, read_write> act: array<f32>;   // [expert][FF]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = group.x * R;
    let j = group.y;
    if (j >= p.n) {
        return;
    }
    let m = slot(j) * expert() + (lane / 32u) * matrix();
    var acc: array<f32, R>;
    for (var k = lane % 32u; k < COLS / 8u; k += 32u) {
        for (var t = 0u; t < R; t++) {
            acc[t] += word(m, FF, COLS / 32u, first + t, k, 0u);
        }
    }
    for (var t = 0u; t < R; t++) {
        parts[t * 64u + lane] = acc[t];
    }
    for (var half = 16u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane % 32u < half) {
            for (var t = 0u; t < R; t++) {
                parts[t * 64u + lane] += parts[t * 64u + lane + half];
            }
        }
    }
    workgroupBarrier();
    if (lane < R) {
        let gate = parts[lane * 64u];
        act[j * FF + first + lane] = gate / (1.0 + exp(-gate)) * parts[lane * 64u + 32u];
    }
}
"#;

/// mix = sum over the experts in p.slot of weight_j * (down_j act_j). A workgroup per R rows:
/// the 64 threads share out the words of all the experts' rows, each every 64th. Dispatch
/// (COLS / NL_ROWS, 1); with p.n = 0 it writes zeros.
const DOWN_NL: &str = r#"
@group(0) @binding(3) var<storage, read_write> mix: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = group.x * R;
    let words = FF / 8u; // of a row
    var acc: array<f32, R>;
    for (var k = lane; k < p.n * words; k += 64u) {
        let j = k / words;
        let m = slot(j) * expert() + 2u * matrix();
        let weight = p.weight[j / 4u][j % 4u];
        for (var t = 0u; t < R; t++) {
            acc[t] += weight * word(m, COLS, FF / 32u, first + t, k % words, j * (FF / 4u));
        }
    }
    for (var t = 0u; t < R; t++) {
        parts[t * 64u + lane] = acc[t];
    }
    for (var half = 32u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane < half) {
            for (var t = 0u; t < R; t++) {
                parts[t * 64u + lane] += parts[t * 64u + lane + half];
            }
        }
    }
    workgroupBarrier();
    if (lane < R) {
        mix[first + lane] = parts[lane * 64u];
    }
}
"#;

pub fn gate_up_iq4nl() -> String {
    [ROUTED, &format!("const R = {NL_ROWS}u;\n"), IQ4NL, GATE_UP_NL].concat()
}

pub fn down_iq4nl() -> String {
    [ROUTED, &format!("const R = {NL_ROWS}u;\n"), IQ4NL, DOWN_NL].concat()
}

/// IQ4NL for the experts of qwen4exp's 8-bit file, Q8_0: a matrix split as the Q8_0 products'
/// are (`split`, head 2, body 32), every block's 32 signed bytes as eight words, then the
/// blocks' fp16 scales, two to a word. A word is four weights of the row in their order, so a
/// row is twice the words of IQ4_NL's: the two kernels' walks take COLS / 4 and FF / 4 words a
/// row where IQ4_NL's take COLS / 8 and FF / 8 (`gate_up_q8`, `down_q8`), and are otherwise
/// theirs.
const Q8_EXPERT: &str = r#"
override COLS: u32;          // the model's width: inputs of gate and up, outputs of down
override FF: u32;            // outputs of gate and up, inputs of down

@group(0) @binding(0) var<uniform> p: Routed;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> xin: array<vec4<f32>>;

// Words of one packed matrix (each has FF x COLS weights, 34 bytes for 32), and of one expert.
fn matrix() -> u32 { return FF * (COLS / 32u) * 34u / 4u; }
fn expert() -> u32 { return 3u * matrix(); }

// Word k of row r of the matrix at word m (`rows` rows of `blocks` blocks) . (the vector at
// xin[xb..]): weights 4k to 4k + 3 of the row, a signed byte each, times their block's scale.
fn word(m: u32, rows: u32, blocks: u32, r: u32, k: u32, xb: u32) -> f32 {
    let b = r * blocks + k / 8u;
    let d = unpack2x16float(w[m + rows * blocks * 8u + b / 2u])[b % 2u];
    let q = vec4<f32>(unpack4xI8(w[m + r * blocks * 8u + k]));
    return d * dot(q, xin[xb + k]);
}

fn slot(j: u32) -> u32 { return p.slot[j / 4u][j % 4u]; }

var<workgroup> parts: array<f32, 64u * R>; // [row][thread]
"#;

/// `text` with `from` replaced by `to`, where `from` is in it exactly once.
fn swap(text: &str, from: &str, to: &str) -> String {
    assert_eq!(text.matches(from).count(), 1, "the kernel's source no longer has {from:?} once");
    text.replace(from, to)
}

pub fn gate_up_q8() -> String {
    swap(&[ROUTED, &format!("const R = {NL_ROWS}u;\n"), Q8_EXPERT, GATE_UP_NL].concat(), "k < COLS / 8u;", "k < COLS / 4u;")
}

pub fn down_q8() -> String {
    swap(&[ROUTED, &format!("const R = {NL_ROWS}u;\n"), Q8_EXPERT, DOWN_NL].concat(), "let words = FF / 8u;", "let words = FF / 4u;")
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_moves_the_scales_behind_the_weights() {
        // Three blocks of one head byte and two body bytes.
        let mut dst = [0; 9];
        split(&[100, 1, 2, 101, 3, 4, 102, 5, 6], &mut dst, 1, 2);
        assert_eq!(dst, [1, 2, 3, 4, 5, 6, 100, 101, 102]);
    }
}
