//! The vision encoder of Qwen3.8-Flash-Next and of Qwen4-35B-A3B (docs/qwen4-vision.md), one encoder
//! in two files of other widths and types: a picture file in, the rows the text model reads out, on
//! the GPU.
//!
//! The rows are [image tokens][width] f32, the width the text model's (the projector file's
//! `projection_dim`: 2560 Flash-Next's, 2048 Qwen4-35B-A3B's), the tokens row by row over the
//! picture's ny x nx grid of 32 x 32 pixels (`Rows`): what the text model takes at the image's
//! places, and with nx and ny all its rotary positions need (section 6).
//!
//! On the CPU: the picture decoded by Windows' own decoder (WIC; only PNG, JPEG, GIF, WebP, BMP and
//! TIFF files, known by their first bytes, reach it: `decoded_format`), or off Windows by the `image`
//! crate (the same less TIFF; a JPEG's pixels may differ from WIC's by a few values), its size by llama.cpp's rule,
//! llama.cpp's (Pillow's) bicubic resize, the patches, the resampled position table and the rotary
//! angles, in lab/qwen4_vision.py's order of operations. On the GPU, in f32 on weights decoded
//! exactly: the patch embedding, the 27 blocks, the merger; its own kernels, the text model's `Pos`
//! their uniform. A matrix's weights are read by the products as the file holds them, Q8_0, BF16 or
//! F16 (`Kind`); a vector or table in F16 is widened to f32 at the load. The weights stay in RAM,
//! prepared (576 MB of Flash-Next's file, 836 MB of Qwen4-35B-A3B's: section 14), and go to the GPU
//! one block at a time as the encoder reaches it, so that VRAM holds one block besides the merger and
//! the picture's work.

use crate::gguf;
use crate::gpu::{self, Gpu};
use crate::kernels::{self, REDUCE};
use crate::mxfp4::half;
use crate::qwen4_kernels as k;
use std::fs::File;
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

const PATCH: usize = 16; // pixels a patch side
const C: usize = 1152; // the encoder's width
const HEADS: usize = 16; // of 72
const QKV: usize = 3 * C;
const FF: usize = 4304; // the MLP's width
const FFP: usize = 4320; // the same padded to whole blocks of 32, with zero rows of ffn_up and zero columns of ffn_down
const MERGED: usize = 4 * C; // four patches, the merger's input
const SIDE: usize = 48; // the learned position table is SIDE x SIDE
const LAYERS: usize = 27;
pub const MIN_TOKENS: usize = 8; // llama.cpp's limits of a picture's tokens (the model's processor: 64 and 16,384)
pub const MAX_TOKENS: usize = 4096;

// A block's small vectors, one f32 buffer: where each starts.
const LN1W: usize = 0;
const LN1B: usize = C;
const LN2W: usize = 2 * C;
const LN2B: usize = 3 * C;
const QKVB: usize = 4 * C;
const OUTB: usize = QKVB + QKV;
const UPB: usize = OUTB + C;
const DOWNB: usize = UPB + FFP;
const SMALL: usize = DOWNB + C;
// The rest's small vectors, mm.2's bias last (as wide as the rows).
const PATCHB: usize = 0;
const POSTW: usize = C;
const POSTB: usize = 2 * C;
const MM0B: usize = 3 * C;
const MM2B: usize = MM0B + MERGED;

/// What a picture becomes: `rows` holds [ny * nx][width], token (r, c) at r * nx + c.
pub struct Rows {
    pub nx: usize,
    pub ny: usize,
    pub rows: Vec<f32>,
}

/// How a matrix's weights go to the products (TILED), by its type in the file: Q8_0 as stored,
/// its codes and scales apart (kernels::split); BF16 and F16 as stored, two weights a word (F16:
/// Flash-Next's ffn_down, whose rows of 4,304 are not whole Q8_0 blocks, and every matrix of
/// Qwen4-35B-A3B's file); f32 for the patch embedding. Every weight is its exact value in f32 in the
/// products either way, so a matrix held as stored gives the bits it gave widened to f32 (a test).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Q8,
    Bf16,
    F16,
    F32,
}

impl Kind {
    /// TILED for weights of this kind: how it declares them (WORDS) and brings a block's in (LOAD).
    fn tiled(self) -> String {
        let (words, load) = match self {
            Kind::Q8 => ("array<u32>", LOAD_Q8),
            Kind::Bf16 => ("array<vec4<u32>>", LOAD_BF16),
            Kind::F16 => ("array<vec4<u32>>", LOAD_F16),
            Kind::F32 => ("array<vec4<u32>>", LOAD_F32),
        };
        [k::POS, &TILED.replace("WORDS", words).replace("LOAD", load)].concat()
    }
}

/// A matrix of the projector file, `name` of dims [n_in, n_out], held for a product of `rows`
/// rows of `cols` (both at least the tensor's, `cols` of whole blocks of 32): the rows beyond its
/// n_out and the columns beyond its n_in are zeros (ffn_up's 4,304 rows and ffn_down's 4,304
/// columns made 4,320).
fn matrix(g: &gguf::Gguf, file: &mut File, name: &str, rows: usize, cols: usize) -> io::Result<(Kind, Vec<u8>)> {
    let t = g.tensors.get(name).ok_or_else(|| io::Error::other(format!("the projector has no tensor {name}")))?;
    let n_in = match t.dims[..] {
        [n_in, n_out] if n_in as usize <= cols && n_out as usize <= rows && cols % 32 == 0 => n_in as usize,
        _ => return Err(io::Error::other(format!("{name} is {:?}, not a matrix of at most {rows} rows of {cols}", t.dims))),
    };
    let raw = g.bytes(file, name, t.typ)?;
    // Each of its rows of `width` bytes at the start of a row of `wide` bytes, the rest zeros.
    let widen = |raw: &[u8], width: usize, wide: usize| {
        let mut out = vec![0u8; rows * wide];
        raw.chunks_exact(width).zip(out.chunks_exact_mut(wide)).for_each(|(row, to)| to[..width].copy_from_slice(row));
        out
    };
    match t.typ {
        gguf::Q8_0 if n_in == cols => Ok((Kind::Q8, split_q8(&widen(&raw, cols / 32 * 34, cols / 32 * 34)))), // rows of zeros: scale 0, codes 0
        gguf::BF16 => Ok((Kind::Bf16, widen(&raw, 2 * n_in, 2 * cols))),
        gguf::F16 => Ok((Kind::F16, widen(&raw, 2 * n_in, 2 * cols))),
        typ => Err(io::Error::other(format!("{name} is {} and {n_in} wide: the encoder reads matrices of Q8_0 in whole blocks, BF16 and F16", gguf::type_name(typ)))),
    }
}

/// A projector's vector `v` into its `room`, from the room's start, the rest left as it is: a longer one is refused,
/// where it ran into the next vector's room or past the end.
fn put(room: &mut [f32], name: &str, v: &[f32]) -> io::Result<()> {
    match room.get_mut(..v.len()) {
        Some(to) => Ok(to.copy_from_slice(v)),
        None => Err(io::Error::other(format!("{name} holds {} values, where the encoder has room for {}", v.len(), room.len()))),
    }
}

/// How an encode went: seconds on the CPU (resize, patches, tables) and from the first upload to
/// the rows back, the process's VRAM use at its end, and with KEYHOLE_VISION_PROFILE each kind of
/// kernel's seconds on the GPU's clock ("between blocks": from a block's last kernel to the next
/// block's first, the next block's weights going in).
pub struct Report {
    pub cpu_s: f64,
    pub gpu_s: f64,
    pub peak_vram: Option<u64>,
    pub profile: Vec<(&'static str, f64)>,
}

/// How long the vision part waits for its VRAM when it is read (`Vision::open`), before the
/// request that brought the picture is refused: a program that has just ended gives its VRAM back
/// within some seconds; a card that stays full refuses that request, and the engine, with the
/// context it holds, goes on.
const VRAM_WAIT: Duration = Duration::from_secs(3);

/// The encoder: its weights in RAM as the kernels read them, its pipelines, and the buffers that
/// stay between pictures (the merger's weights, the block being run, and the working buffers:
/// `Work`). All of its VRAM is made when it is read, so that no picture after makes any.
pub struct Vision {
    pub width: usize,          // of a row: the text model's (`projection_dim`)
    pub ram: usize,            // bytes of the weights held in RAM, prepared
    pub vram: u64,             // bytes of its buffers in VRAM
    blocks: Vec<[Vec<u8>; 5]>, // per block: qkv, out, up, down (each as its `Kind` holds it), its small vectors
    table: Vec<f32>,           // the position table, [r * SIDE + c][C]
    block: [Buffer; 5],        // the block being run, as `blocks` holds them
    patch: Buffer,             // W0 + W1, [C][768] f32
    mm0: Buffer,
    mm2: Buffer,
    fixed: Buffer, // the small vectors not of a block, MM2B + width
    work: Work,
    pipes: Pipes,
}

/// The encoder's working buffers, made with the vision part for pictures of up to `tokens` tokens
/// (the server's cap) and used by every picture after it. Activations that are never needed at
/// the same time share a buffer: `wide` holds the patches' pixels until the first product, then
/// each block's q, k and v until its attention and its MLP's middle until its last product, then
/// the merger's middle ([tokens][MERGED]); `y` holds the position rows until they are added, then
/// each product's output, then the rows given back ([tokens][width]). For 1,024 tokens 129 MB,
/// where an encode made 245 MB of its own and freed them.
struct Work {
    tokens: usize,
    wide: Buffer, // [patches][FFP]
    hb: Buffer,   // [patches][C]: the residual stream
    x: Buffer,    // [patches][C]: a block's normed input and its attention's output; the merger's input, [tokens][4 * C]
    y: Buffer,    // [patches][C]
    rot: Buffer,  // [patches][72]: each patch's rotations
    pp: Buffer,   // a run of the patches
    pt: Buffer,   // a run of the tokens
}

impl Work {
    /// The bytes of the buffers for pictures of up to `tokens` tokens (four patches a token).
    fn bytes(tokens: usize) -> u64 {
        (16 * tokens * (FFP + 3 * C + 72) + 32) as u64
    }

    /// The buffers, or None where VRAM has no room for one of them within VRAM_WAIT.
    fn new(gpu: &Gpu, tokens: usize) -> Option<Work> {
        let n = 4 * tokens;
        let floats = |count: usize| gpu.try_storage(count as u64 * 4, VRAM_WAIT);
        let uniform = || gpu.try_buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST, VRAM_WAIT);
        Some(Work { tokens, wide: floats(n * FFP)?, hb: floats(n * C)?, x: floats(n * C)?, y: floats(n * C)?, rot: floats(n * 72)?, pp: uniform()?, pt: uniform()? })
    }
}

struct Pipes {
    patch: ComputePipeline,
    qkv: ComputePipeline,
    out: ComputePipeline,
    up: ComputePipeline,
    down: ComputePipeline,
    mm0: ComputePipeline,
    mm2: ComputePipeline,
    ln1: ComputePipeline,
    ln2: ComputePipeline,
    post: ComputePipeline,
    qkv_bias: ComputePipeline,
    up_gelu: ComputePipeline,
    mm0_gelu: ComputePipeline,
    mm2_bias: ComputePipeline,
    out_add: ComputePipeline,
    down_add: ComputePipeline,
    patch_add: ComputePipeline,
    rope: ComputePipeline,
    attend: ComputePipeline,
}

/// y = LayerNorm(x) · w + b for each position: mean, then the variance about it (two passes, as
/// torch), over C. A workgroup of 64 per position. Dispatch (256, ceil(count / 256)).
const LN: &str = r#"
override C: u32;
override WOFF: u32;
override BOFF: u32;
override EPS: f32;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> small: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let t = group.x + 256u * group.y;
    if (t >= pp.count) {
        return;
    }
    let base = t * C;
    var s = 0.0;
    for (var i = lane; i < C; i += 64u) {
        s += x[base + i];
    }
    part[lane] = s;
    reduce(lane, 64u);
    let mean = part[0] / f32(C);
    workgroupBarrier();
    var v = 0.0;
    for (var i = lane; i < C; i += 64u) {
        let d = x[base + i] - mean;
        v += d * d;
    }
    part[lane] = v;
    reduce(lane, 64u);
    let rstd = 1.0 / sqrt(part[0] / f32(C) + EPS);
    for (var i = lane; i < C; i += 64u) {
        y[base + i] = (x[base + i] - mean) * rstd * small[WOFF + i] + small[BOFF + i];
    }
}
"#;

/// The products over many positions: y = W x for ROWS rows of BLOCKS blocks of 32, for each of
/// pp.count positions. A workgroup of 256 takes 64 positions and 64 rows, a thread 4 of each, and
/// walks the blocks: each block's 64 x 32 inputs and 64 x 32 weights (decoded to f32) go through
/// workgroup memory, laid out [k][4 positions or rows] so that a thread reads a vec4 of each per
/// k for 16 multiply-adds. (qwen4_kernels' products, which read both from memory for each tile of
/// 8 x 8, took 2.2 s of a screenshot's 3.8.) A thread brings in 8 of a position's 32 inputs and 8
/// of a row's 32 weights (LOAD) with three loads asked for one after another and waited for
/// together. (Until 0.1.16 it asked for one value at a time in a loop whose turns the driver could
/// not count, twelve a block, and waited for each before the next: 389 ms of a screenshot for 246,
/// where the multiply-adds alone take 189.) The sums are as they were, so the rows keep their
/// bytes. Dispatch (ceil(count / 64), ceil(ROWS / 64)).
const TILED: &str = r#"
override ROWS: u32;
override BLOCKS: u32;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: WORDS;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;    // [position][BLOCKS * 32]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;    // [position][ROWS]

var<workgroup> xs: array<vec4<f32>, 512>; // [k][position / 4]
var<workgroup> ws: array<vec4<f32>, 512>; // [k][row / 4]

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = pp.count;
    let t0 = group.x * 64u;
    let r0 = group.y * 64u;
    let tx = lane % 16u; // rows r0 + 4 tx ..
    let ty = lane / 16u; // positions t0 + 4 ty ..
    let cols = BLOCKS * 32u;
    // What a thread brings in of each block: of position t0 + own and of row r0 + own, the eight k from k0.
    let own = lane / 4u;
    let k0 = (lane % 4u) * 8u;
    let slot = own / 4u;
    let el = own % 4u;
    let xrow = (min(t0 + own, n - 1u) * cols + k0) / 4u;
    let wrow = min(r0 + own, ROWS - 1u);
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    for (var b = 0u; b < BLOCKS; b++) {
        workgroupBarrier();
        let xa = x[xrow + b * 8u];
        let xb = x[xrow + b * 8u + 1u];
        LOAD
        for (var i = 0u; i < 4u; i++) {
            xs[(k0 + i) * 16u + slot][el] = xa[i];
            xs[(k0 + 4u + i) * 16u + slot][el] = xb[i];
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 32u; kk++) {
            let a = xs[kk * 16u + ty];
            let v = ws[kk * 16u + tx];
            acc0 = fma(vec4<f32>(a.x), v, acc0);
            acc1 = fma(vec4<f32>(a.y), v, acc1);
            acc2 = fma(vec4<f32>(a.z), v, acc2);
            acc3 = fma(vec4<f32>(a.w), v, acc3);
        }
    }
    let accs = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    for (var i = 0u; i < 4u; i++) {
        let t = t0 + ty * 4u + i;
        for (var j = 0u; j < 4u; j++) {
            let r = r0 + tx * 4u + j;
            if (t < n && r < ROWS) {
                y[t * ROWS + r] = accs[i][j];
            }
        }
    }
}
"#;

/// TILED's weights in Q8_0, split by kernels::split: block (r, b)'s 32 codes are words
/// (r * BLOCKS + b) * 8 .., its fp16 scale after all the codes. A thread: the 8 weights of its row
/// from k0, two words of codes, and the block's scale.
const LOAD_Q8: &str = r#"
        let id = wrow * BLOCKS + b;
        let wh = w[ROWS * BLOCKS * 8u + id / 2u];
        let wa = w[id * 8u + k0 / 4u];
        let wb = w[id * 8u + k0 / 4u + 1u];
        let scale = unpack2x16float(wh)[id % 2u];
        let qa = vec4<f32>(unpack4xI8(wa));
        let qb = vec4<f32>(unpack4xI8(wb));
        for (var i = 0u; i < 4u; i++) {
            ws[(k0 + i) * 16u + slot][el] = scale * qa[i];
            ws[(k0 + 4u + i) * 16u + slot][el] = scale * qb[i];
        }
"#;

/// TILED's weights in BF16, rows of BLOCKS * 32, two to a word (the first in its low half): a
/// weight's f32 is its 16 bits followed by 16 zero bits. A thread: the 8 of its row from k0, four words.
const LOAD_BF16: &str = r#"
        let ww = w[(wrow * cols + b * 32u + k0) / 8u];
        for (var i = 0u; i < 4u; i++) {
            ws[(k0 + 2u * i) * 16u + slot][el] = bitcast<f32>(ww[i] << 16u);
            ws[(k0 + 2u * i + 1u) * 16u + slot][el] = bitcast<f32>(ww[i] & 0xffff0000u);
        }
"#;

/// TILED's weights in F16, rows of BLOCKS * 32, two to a word (the first in its low half): each
/// weight's f32 is unpack2x16float's, its exact value. A thread: the 8 of its row from k0, four words.
const LOAD_F16: &str = r#"
        let ww = w[(wrow * cols + b * 32u + k0) / 8u];
        for (var i = 0u; i < 4u; i++) {
            let two = unpack2x16float(ww[i]);
            ws[(k0 + 2u * i) * 16u + slot][el] = two.x;
            ws[(k0 + 2u * i + 1u) * 16u + slot][el] = two.y;
        }
"#;

/// TILED's weights in f32, rows of BLOCKS * 32. A thread: the 8 of its row from k0.
const LOAD_F32: &str = r#"
        let wa = w[(wrow * cols + b * 32u + k0) / 4u];
        let wb = w[(wrow * cols + b * 32u + k0) / 4u + 1u];
        for (var i = 0u; i < 4u; i++) {
            ws[(k0 + i) * 16u + slot][el] = bitcast<f32>(wa[i]);
            ws[(k0 + 4u + i) * 16u + slot][el] = bitcast<f32>(wb[i]);
        }
"#;

/// Element by element over [count][COLS], 256 threads a workgroup, dispatch (256, ceil(groups / 256)).
const INDEX: &str = r#"
fn index(group: vec3<u32>, lane: u32) -> u32 {
    return (group.x + 256u * group.y) * 256u + lane;
}
"#;

/// y = f(y + bias): MODE 0 the sum, 1 GELU of it in the tanh form (the blocks'), 2 the exact GELU
/// (the merger's in the model; llama.cpp uses the tanh form there too). tanh by exp, which is
/// exact at both ends; erf by a five-term polynomial within 1.4e-7 of it.
const BIAS: &str = r#"
override COLS: u32;
override BOFF: u32;
override MODE: u32;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> small: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

fn erf(x: f32) -> f32 {
    let z = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
    return select(e, -e, x < 0.0);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(group, lane);
    if (i >= pp.count * COLS) {
        return;
    }
    let v = y[i] + small[BOFF + i % COLS];
    if (MODE == 1u) {
        let u = 0.7978845608028654 * (v + 0.044715 * v * v * v);
        y[i] = 0.5 * v * (1.0 + (1.0 - 2.0 / (exp(2.0 * u) + 1.0)));
    } else if (MODE == 2u) {
        y[i] = 0.5 * v * (1.0 + erf(v * 0.7071067811865476));
    } else {
        y[i] = v;
    }
}
"#;

/// h += y + bias (the residuals; for the patch embedding, y is the resampled position table).
const ADD: &str = r#"
override COLS: u32;
override BOFF: u32;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> small: array<f32>;
@group(0) @binding(2) var<storage, read> y: array<f32>;
@group(0) @binding(3) var<storage, read_write> h: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(group, lane);
    if (i >= pp.count * COLS) {
        return;
    }
    h[i] = h[i] + (y[i] + small[BOFF + i % COLS]);
}
"#;

/// The 2D rotary of q and k in place (docs/qwen4-vision.md section 4): in each head of 72, dim i
/// < 36 turns with dim i + 36 by the angle whose cos and sin the patch's row of `rot` holds (36
/// cosines, then 36 sines: rows for i < 18, columns after). A thread per (position, q or k,
/// head, i).
const ROPE: &str = r#"
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> rot: array<f32>;
@group(0) @binding(2) var<storage, read_write> qkv: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(group, lane);
    if (i >= pp.count * 1152u) {
        return;
    }
    let t = i / 1152u;
    let r = i % 1152u;
    let j = r % 36u;
    let at = t * 3456u + (r / 576u) * 1152u + ((r % 576u) / 36u) * 72u + j;
    let c = rot[t * 72u + j];
    let s = rot[t * 72u + 36u + j];
    let a = qkv[at];
    let b = qkv[at + 36u];
    qkv[at] = a * c - b * s;
    qkv[at + 36u] = a * s + b * c;
}
"#;

/// Attention with no mask over all positions, per head of 72: o = softmax(q k / sqrt 72) v. A
/// thread per query, 64 to a workgroup, which walks the keys four at a time and takes each with a
/// running maximum and sum (never a row of scores, which would not stay in registers). Every
/// thread of a workgroup reads the same keys and values, at addresses that depend on nothing of
/// the thread: this card's driver then loads them once a wave into scalar registers and multiplies
/// from there, with no workgroup memory and no barrier (ATTEND_TILES brought them in through
/// workgroup memory, where each of 64 threads loaded the same 16 bytes: 316 ms of a screenshot
/// for 152). A score is its 72 products summed in one order, the order the driver gave
/// ATTEND_TILES (dims 0 1 2 3, then 5 4 6 7, 9 8 10 11, ...), so the rows keep their bytes; four
/// keys' sums go side by side because a sum alone waits for each of its additions. Where none of
/// the four scores is a new maximum, what was summed is not scaled, which multiplied it by 1.
/// The patches are a multiple of four (both sides of the grid are even). Dispatch
/// (ceil(count / 64), 16).
const ATTEND: &str = r#"
const D4 = 18u;     // a head's 72 dims, four at a time
const ROW4 = 864u;  // a position's q, k and v
override SCALE: f32;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> o: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = pp.count;
    let head = group.y;
    let qi = group.x * 64u + lane;
    let qa = min(qi, n - 1u) * ROW4 + head * D4;
    var q: array<vec4<f32>, 18>;
    var acc: array<vec4<f32>, 18>;
    for (var d = 0u; d < D4; d++) {
        q[d] = qkv[qa + d];
        acc[d] = vec4<f32>(0.0);
    }
    let one = f32(min(n, 1u)); // 1, which the driver cannot know
    var m = -3.0e38;
    var l = 0.0;
    for (var j = 0u; j < n; j += 4u) {
        let b0 = j * ROW4 + head * D4;
        let b1 = b0 + ROW4;
        let b2 = b1 + ROW4;
        let b3 = b2 + ROW4;
        let k0 = qkv[b0 + 288u];
        let k1 = qkv[b1 + 288u];
        let k2 = qkv[b2 + 288u];
        let k3 = qkv[b3 + 288u];
        var s4 = vec4<f32>(q[0].x) * vec4<f32>(k0.x, k1.x, k2.x, k3.x);
        s4 = fma(vec4<f32>(q[0].y), vec4<f32>(k0.y, k1.y, k2.y, k3.y), s4);
        s4 = fma(vec4<f32>(q[0].z), vec4<f32>(k0.z, k1.z, k2.z, k3.z), s4);
        s4 = fma(vec4<f32>(q[0].w), vec4<f32>(k0.w, k1.w, k2.w, k3.w), s4);
        for (var d = 1u; d < D4; d++) {
            let a0 = qkv[b0 + 288u + d];
            let a1 = qkv[b1 + 288u + d];
            let a2 = qkv[b2 + 288u + d];
            let a3 = qkv[b3 + 288u + d];
            s4 = fma(vec4<f32>(q[d].y), vec4<f32>(a0.y, a1.y, a2.y, a3.y), s4);
            s4 = fma(vec4<f32>(q[d].x), vec4<f32>(a0.x, a1.x, a2.x, a3.x), s4);
            s4 = fma(vec4<f32>(q[d].z), vec4<f32>(a0.z, a1.z, a2.z, a3.z), s4);
            s4 = fma(vec4<f32>(q[d].w), vec4<f32>(a0.w, a1.w, a2.w, a3.w), s4);
        }
        let sc4 = s4 * SCALE;
        if (any(sc4 > vec4<f32>(m))) {
            for (var c = 0u; c < 4u; c++) {
                let top = max(m, sc4[c]);
                let fix = exp(m - top);
                let p = exp(fma(SCALE, s4[c], -top));
                l = fma(fix, l, p);
                let v0 = b0 + c * ROW4 + 576u;
                for (var d = 0u; d < D4; d++) {
                    acc[d] = fma(vec4<f32>(p), qkv[v0 + d], acc[d] * fix);
                }
                m = top;
            }
        } else {
            let p4 = exp(fma(vec4<f32>(SCALE), s4, vec4<f32>(-m)));
            for (var c = 0u; c < 4u; c++) {
                let p = p4[c];
                l = fma(p, one, l);
                let v0 = b0 + c * ROW4 + 576u;
                for (var d = 0u; d < D4; d++) {
                    acc[d] = fma(vec4<f32>(p), qkv[v0 + d], acc[d]);
                }
            }
        }
    }
    if (qi < n) {
        let at = qi * 288u + head * D4;
        for (var d = 0u; d < D4; d++) {
            o[at + d] = acc[d] / l;
        }
    }
}
"#;

/// The attention as it was until 0.1.16, kept for a comparison (KEYHOLE_VISION_TILES=1) and for a
/// driver that loads ATTEND's keys once a thread: the same sums in the same order, a key at a
/// time, the keys and values in tiles of TILE through workgroup memory. Same dispatch.
const ATTEND_TILES: &str = r#"
const D4 = 18u;     // a head's 72 dims, four at a time
const ROW4 = 864u;  // a position's q, k and v
const TILE = 32u;
override SCALE: f32;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> o: array<vec4<f32>>;

var<workgroup> kt: array<vec4<f32>, 576>; // TILE * D4
var<workgroup> vt: array<vec4<f32>, 576>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = pp.count;
    let head = group.y;
    let qi = group.x * 64u + lane;
    let qa = min(qi, n - 1u) * ROW4 + head * D4;
    var q: array<vec4<f32>, 18>;
    var acc: array<vec4<f32>, 18>;
    for (var d = 0u; d < D4; d++) {
        q[d] = qkv[qa + d];
        acc[d] = vec4<f32>(0.0);
    }
    var m = -3.0e38;
    var l = 0.0;
    for (var k0 = 0u; k0 < n; k0 += TILE) {
        workgroupBarrier();
        for (var e = lane; e < TILE * D4; e += 64u) {
            let src = min(k0 + e / D4, n - 1u) * ROW4 + head * D4 + e % D4;
            kt[e] = qkv[src + 288u];
            vt[e] = qkv[src + 576u];
        }
        workgroupBarrier();
        for (var j = 0u; j < min(TILE, n - k0); j++) {
            var s = 0.0;
            for (var d = 0u; d < D4; d++) {
                s += dot(q[d], kt[j * D4 + d]);
            }
            s *= SCALE;
            let top = max(m, s);
            let fix = exp(m - top);
            let p = exp(s - top);
            l = l * fix + p;
            for (var d = 0u; d < D4; d++) {
                acc[d] = acc[d] * fix + p * vt[j * D4 + d];
            }
            m = top;
        }
    }
    if (qi < n) {
        let at = qi * 288u + head * D4;
        for (var d = 0u; d < D4; d++) {
            o[at + d] = acc[d] / l;
        }
    }
}
"#;

/// Whether a picture's bytes begin as a file of a format `decode` takes: PNG, JPEG, GIF and WebP, which
/// Anthropic's API takes and so Claude Code sends; BMP, which the app sends too; and TIFF. Windows hands a
/// picture to whichever installed decoder claims its first bytes, a program's or a store's among them, and a
/// picture comes from a request: the bytes of a file a tool read, or of a page. So no other format reaches it.
fn decoded_format(bytes: &[u8]) -> bool {
    let webp = bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP";
    webp || [&b"\x89PNG\r\n\x1a\n"[..], b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM", b"II*\0", b"MM\0*"].iter().any(|m| bytes.starts_with(m))
}

/// A picture file (PNG, JPEG, GIF, WebP, BMP: `decoded_format`, less TIFF) as 8-bit RGB: (width, height,
/// [y][x][3]), by the `image` crate, off Windows. A fourth channel is dropped, not blended, as llama.cpp's
/// loader and the Windows path do; a GIF's first frame is taken. PNG, GIF and BMP give the pixels the file
/// holds, as WIC does. A JPEG's and a lossy WebP's pixels are the decoder's arithmetic (zune-jpeg's inverse DCT
/// and colour conversion, not WIC's), so the same photo may come out a few values apart from Windows', and the
/// model's words about it may differ there. TIFF, which WIC reads, is refused here: the crate is built without it.
#[cfg(not(windows))]
fn decoded(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    use image::ImageDecoder;
    if !decoded_format(bytes) {
        return Err("the picture is not a PNG, JPEG, GIF, WebP, BMP or TIFF file".into());
    }
    if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
        return Err("the picture is a TIFF file: off Windows only PNG, JPEG, GIF, WebP and BMP are decoded".into());
    }
    let bad = |e: image::ImageError| format!("the picture could not be decoded ({e})");
    let reader = image::ImageReader::new(io::Cursor::new(bytes)).with_guessed_format().map_err(|e| format!("the picture could not be decoded ({e})"))?;
    let decoder = reader.into_decoder().map_err(bad)?;
    let (w, h) = decoder.dimensions();
    // The size is the file's word: refuse before allocating for it (twice a phone's largest picture), as on Windows.
    if w as u64 * h as u64 > 100_000_000 {
        return Err(format!("the picture is {w} x {h}: more than 100 megapixels are refused"));
    }
    let rgb = image::DynamicImage::from_decoder(decoder).map_err(bad)?.into_rgb8();
    Ok((w as usize, h as usize, rgb.into_raw()))
}

/// A picture file (PNG, JPEG, GIF, WebP, BMP, TIFF: `decoded_format`) as 8-bit RGB: (width, height,
/// [y][x][3]), by Windows' decoder (WIC). A fourth channel is dropped, not blended, as llama.cpp's loader does.
#[cfg(windows)]
fn decoded(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    use windows::Win32::Graphics::Imaging::*;
    use windows::Win32::System::Com::*;
    fn wic(what: &'static str) -> impl Fn(windows::core::Error) -> String {
        move |e| format!("the picture could not be decoded ({what}: {e})")
    }
    if !decoded_format(bytes) {
        return Err("the picture is not a PNG, JPEG, GIF, WebP, BMP or TIFF file".into());
    }
    // Safety: COM calls on this thread, on interfaces that live to the end of the block.
    unsafe {
        // S_FALSE (already up) or another mode set by someone else: either way COM works on this thread.
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let factory: IWICImagingFactory = CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).map_err(wic("factory"))?;
        let stream = factory.CreateStream().map_err(wic("stream"))?;
        stream.InitializeFromMemory(bytes).map_err(wic("stream"))?;
        let decoder = factory.CreateDecoderFromStream(&stream, std::ptr::null(), WICDecodeMetadataCacheOnDemand).map_err(wic("format"))?;
        let frame = decoder.GetFrame(0).map_err(wic("frame"))?;
        let rgb = factory.CreateFormatConverter().map_err(wic("converter"))?;
        rgb.Initialize(&frame, &GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, None, 0.0, WICBitmapPaletteTypeCustom).map_err(wic("to RGB"))?;
        let (mut w, mut h) = (0, 0);
        rgb.GetSize(&mut w, &mut h).map_err(wic("size"))?;
        // The size is the file's word: refuse before allocating for it (twice a phone's largest picture).
        if w as u64 * h as u64 > 100_000_000 {
            return Err(format!("the picture is {w} x {h}: more than 100 megapixels are refused"));
        }
        let mut pixels = vec![0; w as usize * h as usize * 3];
        rgb.CopyPixels(std::ptr::null(), w * 3, &mut pixels).map_err(wic("pixels"))?;
        Ok((w as usize, h as usize, pixels))
    }
}

/// A picture file as 8-bit RGB: (width, height, [y][x][3]), by Windows' decoder there and the `image` crate elsewhere
/// (`decoded`). A picture with a side of 0 has no pixels to see, and is refused here: the size rule (`target_size`)
/// takes a side of at least 1, and the request then holds the picture as one that could not be read. Windows' decoder
/// refuses such a file itself, but the `image` crate takes a GIF's size from its screen, which may be 0 by 5 around a
/// frame of 1 by 1.
pub fn decode(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let (w, h, rgb) = decoded(bytes)?;
    if w == 0 || h == 0 {
        return Err(format!("the picture is {w} x {h}: it has no pixels"));
    }
    Ok((w, h, rgb))
}

/// The size a w x h picture is resized to (docs/qwen4-vision.md section 2; llama.cpp's
/// calc_size_preserved_ratio, in f32 as there): each side to the nearest multiple of 32, half
/// to even; beyond `max` tokens of 32 x 32 both scaled down by one factor and rounded down;
/// below `min`, up and rounded up. A side of 0 is taken as 1 (`decode` refuses such a picture): the rule's factor
/// would be infinite, and a side of 0 by 5 came out as 0 by 2^64 - 32 in a build without overflow checks.
pub fn target_size(w: usize, h: usize, min: usize, max: usize) -> (usize, usize) {
    const F: usize = 32;
    let (w, h) = (w.max(1), h.max(1));
    let near = |v: usize| ((v as f32 / F as f32).round_ties_even() as usize * F).max(F);
    let (w2, h2) = (near(w), near(h));
    if w2 * h2 > max * F * F {
        let beta = (h as f32 * w as f32 / (max * F * F) as f32).sqrt();
        let down = |v: usize| ((v as f32 / beta / F as f32).floor() as usize * F).max(F);
        (down(w), down(h))
    } else if w2 * h2 < min * F * F {
        let beta = ((min * F * F) as f32 / (h as f32 * w as f32)).sqrt();
        let up = |v: usize| (v as f32 * beta / F as f32).ceil() as usize * F;
        (up(w), up(h))
    } else {
        (w2, h2)
    }
}

/// Fills `out`, rows of `row` bytes, by `make(its number, the row)`, the rows shared out among up to
/// eight threads: for rows that depend on nothing of one another (`resize`'s, whose sums are of
/// integers and so the same whichever thread makes them).
fn rows_beside(out: &mut [u8], row: usize, make: impl Fn(usize, &mut [u8]) + Sync) {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let each = (out.len() / row).div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (part, rows) in out.chunks_mut(each * row).enumerate() {
            let make = &make;
            s.spawn(move || rows.chunks_exact_mut(row).enumerate().for_each(|(i, r)| make(part * each + i, r)));
        }
    });
}

/// llama.cpp's resize (mtmd-image.cpp resize_pillow, a copy of Pillow's): bicubic with a = -0.5,
/// widened by the ratio when shrinking, weights rounded to 22 fractional bits, a horizontal pass
/// to 8 bits and then a vertical one. RGB [y][x][3] of w x h to w2 x h2. Each pass's rows are made
/// beside one another (`rows_beside`): a screenshot of 1920 x 1080 took 25 ms on one thread.
pub fn resize(rgb: &[u8], w: usize, h: usize, w2: usize, h2: usize) -> Vec<u8> {
    fn cubic(x: f64) -> f64 {
        let (x, a) = (x.abs(), -0.5);
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    }
    // For each output pixel: its first input pixel and the weights of those from there.
    fn weights(n_in: usize, n_out: usize) -> Vec<(usize, Vec<i64>)> {
        let scale = n_in as f64 / n_out as f64;
        let fs = scale.max(1.0);
        let support = 2.0 * fs;
        (0..n_out)
            .map(|o| {
                let c = (o as f64 + 0.5) * scale;
                let lo = ((c - support + 0.5) as i64).max(0) as usize; // `as` truncates toward zero, as C's cast does
                let hi = ((c + support + 0.5) as i64).min(n_in as i64) as usize;
                let ws: Vec<f64> = (0..hi - lo).map(|x| cubic((x as f64 + lo as f64 - c + 0.5) / fs)).collect();
                let total: f64 = ws.iter().sum();
                let fixed = ws.iter().map(|&v| {
                    let v = if total != 0.0 { v / total } else { v };
                    (v * (1 << 22) as f64 + if v < 0.0 { -0.5 } else { 0.5 }) as i64
                });
                (lo, fixed.collect())
            })
            .collect()
    }
    let clip = |acc: i64| ((acc + (1 << 21)) >> 22).clamp(0, 255) as u8;
    let mut img = rgb.to_vec();
    let (mut cw, ch) = (w, h);
    if w2 != w {
        let ws = weights(w, w2);
        let mut out = vec![0; w2 * ch * 3];
        rows_beside(&mut out, w2 * 3, |y, row| {
            for (x, (lo, k)) in ws.iter().enumerate() {
                for c in 0..3 {
                    row[x * 3 + c] = clip(k.iter().enumerate().map(|(i, &wt)| img[(y * cw + lo + i) * 3 + c] as i64 * wt).sum());
                }
            }
        });
        (img, cw) = (out, w2);
    }
    if h2 != h {
        let ws = weights(h, h2);
        let mut out = vec![0; cw * h2 * 3];
        rows_beside(&mut out, cw * 3, |y, row| {
            let (lo, k) = &ws[y];
            for (x, to) in row.iter_mut().enumerate() {
                *to = clip(k.iter().enumerate().map(|(i, &wt)| img[(lo + i) * cw * 3 + x] as i64 * wt).sum());
            }
        });
        img = out;
    }
    img
}

/// Patch row and column of each patch of a gh x gw grid in the order the encoder holds them:
/// tokens row by row, and in a token its four patches top-left, top-right, bottom-left, bottom-right.
pub fn merge_order(gh: usize, gw: usize) -> Vec<(usize, usize)> {
    let tw = gw / 2;
    (0..gh * gw).map(|i| (i / (4 * tw) * 2 + i / 2 % 2, i / 4 % tw * 2 + i % 2)).collect()
}

/// The learned SIDE x SIDE position table resampled to a gh x gw grid, bilinear with corners
/// aligned, for the patches in `order`: [patch][C], in f32 and lab/qwen4_vision.py's order.
fn positions(table: &[f32], order: &[(usize, usize)], gh: usize, gw: usize) -> Vec<f32> {
    let taps = |i: usize, size: usize| {
        let src = i as f32 * (SIDE - 1) as f32 / (size.max(2) - 1) as f32;
        let lo = src.floor();
        (lo as usize, (lo as usize + 1).min(SIDE - 1), src - lo)
    };
    let mut out = vec![0f32; order.len() * C];
    for (p, &(r, c)) in order.iter().enumerate() {
        let ((y0, y1, fy), (x0, x1, fx)) = (taps(r, gh), taps(c, gw));
        let w = [(1.0 - fy) * (1.0 - fx), (1.0 - fy) * fx, fy * (1.0 - fx), fy * fx];
        let at = [y0 * SIDE + x0, y0 * SIDE + x1, y1 * SIDE + x0, y1 * SIDE + x1].map(|t| &table[t * C..][..C]);
        for (i, o) in out[p * C..][..C].iter_mut().enumerate() {
            *o = w[0] * at[0][i] + w[1] * at[1][i] + w[2] * at[2][i] + w[3] * at[3][i];
        }
    }
    out
}

/// cos and sin of each patch's 36 angles (docs/qwen4-vision.md section 4): [patch][36 cos, 36 sin],
/// in f64 and then f32, as lab/qwen4_vision.py.
fn rotations(order: &[(usize, usize)]) -> Vec<f32> {
    let inv: Vec<f64> = (0..18).map(|k| 10000f64.powf(-(k as f64) / 18.0)).collect();
    let mut out = Vec::with_capacity(order.len() * 72);
    for &(r, c) in order {
        let ang: Vec<f64> = inv.iter().map(|f| r as f64 * f).chain(inv.iter().map(|f| c as f64 * f)).collect();
        out.extend(ang.iter().map(|a| a.cos() as f32));
        out.extend(ang.iter().map(|a| a.sin() as f32));
    }
    out
}

/// Q8_0 rows as the products read them: kernels::split (the 32-byte bodies, then the scales).
fn split_q8(raw: &[u8]) -> Vec<u8> {
    let mut packed = vec![0; raw.len()];
    kernels::split(raw, &mut packed, 2, 32);
    packed
}

/// A product's run over `count` positions (TILED): its pipeline, bindings and workgroups.
#[allow(clippy::too_many_arguments)]
fn product<'a>(gpu: &Gpu, pipe: &'a ComputePipeline, uni: &Buffer, count: usize, w: &Buffer, x: &Buffer, y: &Buffer, rows: usize) -> (&'a ComputePipeline, BindGroup, [u32; 3]) {
    (pipe, gpu.bind(pipe, &[uni, w, x, y]), [count.div_ceil(64) as u32, rows.div_ceil(64) as u32, 1])
}

fn bytes_of(v: &[f32]) -> Vec<u8> {
    gpu::bytes(v).to_vec()
}

/// The header of a projector file (`mmproj-...gguf`) the encoder reads, Qwen3.8-Flash-Next's or
/// Qwen4-35B-A3B's: a qwen3vl_merger of 27 blocks of 1152 without deepstack features (no
/// `v.deepstack.*` tensor), of any width out (`width`). None of its weights are read.
pub fn header(path: &Path) -> io::Result<gguf::Gguf> {
    let g = gguf::read(path)?;
    let int = |key: &str| g.ints.get(&format!("clip.vision.{key}")).map_or(0, |&v| v as usize);
    let shape = (int("block_count"), int("embedding_length"), int("attention.head_count"), int("feed_forward_length"), int("patch_size"), int("spatial_merge_size"));
    let fit = g.strings.get("clip.projector_type").is_some_and(|t| t == "qwen3vl_merger") && shape == (LAYERS, C, HEADS, FF, PATCH, 2) && int("projection_dim") > 0;
    match fit && !g.tensors.keys().any(|name| name.starts_with("v.deepstack")) {
        true => Ok(g),
        false => Err(io::Error::other(format!("{} is not a projector this encoder reads (a qwen3vl_merger of 27 blocks of 1152, without deepstack features)", path.display()))),
    }
}

/// The width of a projector's rows (`header`'s): the text model's, which the rows stand in for.
pub fn width(g: &gguf::Gguf) -> usize {
    g.ints["clip.vision.projection_dim"] as usize
}

impl Vision {
    /// Reads the projector file (`mmproj-...gguf`) and makes the kernels on `gpu`, and its VRAM,
    /// for pictures of up to `tokens` tokens. Where VRAM has no room for it, an error that says so:
    /// nothing of it is kept.
    pub fn open(path: &Path, gpu: &Gpu, tokens: usize) -> io::Result<Vision> {
        let g = header(path)?;
        let (eps, width) = (g.float("clip.vision.attention.layer_norm_epsilon"), width(&g));
        let mut file = File::open(path)?;
        // A vector or table in f32, read as the file stores it: F32, or F16 (Qwen4-35B-A3B's patch embedding).
        let floats = |file: &mut File, name: &str| -> io::Result<Vec<f32>> {
            let typ = g.tensors.get(name).ok_or_else(|| io::Error::other(format!("the projector has no tensor {name}")))?.typ;
            let raw = g.bytes(file, name, typ)?;
            match typ {
                gguf::F32 => Ok(gguf::f32s(&raw)),
                gguf::F16 => Ok(raw.chunks_exact(2).map(|h| half(u16::from_le_bytes([h[0], h[1]]))).collect()),
                typ => Err(io::Error::other(format!("{name} is {}: the encoder reads its vectors in F32 or F16", gguf::type_name(typ)))),
            }
        };

        // Each block's four matrices, all blocks' of one kind each, and its small vectors.
        let (mut blocks, mut kinds) = (Vec::with_capacity(LAYERS), None);
        for l in 0..LAYERS {
            let p = |n: &str| format!("v.blk.{l}.{n}");
            let mut held = vec![];
            for (name, rows, cols) in [("attn_qkv.weight", QKV, C), ("attn_out.weight", C, C), ("ffn_up.weight", FFP, C), ("ffn_down.weight", C, FFP)] {
                held.push(matrix(&g, &mut file, &p(name), rows, cols)?);
            }
            let these: [Kind; 4] = std::array::from_fn(|i| held[i].0);
            assert!(*kinds.get_or_insert(these) == these, "the projector's blocks hold their matrices in other types");
            let mut small = vec![0f32; SMALL];
            for (at, room, name) in [(LN1W, C, "ln1.weight"), (LN1B, C, "ln1.bias"), (LN2W, C, "ln2.weight"), (LN2B, C, "ln2.bias"), (QKVB, QKV, "attn_qkv.bias"), (OUTB, C, "attn_out.bias"), (UPB, FFP, "ffn_up.bias"), (DOWNB, C, "ffn_down.bias")] {
                put(&mut small[at..at + room], &p(name), &floats(&mut file, &p(name))?)?;
            }
            let [qkv, out, up, down]: [Vec<u8>; 4] = held.into_iter().map(|(_, bytes)| bytes).collect::<Vec<_>>().try_into().expect("four matrices");
            blocks.push([qkv, out, up, down, bytes_of(&small)]);
        }
        // A still picture fills both time slices of the 3D patch kernel, so the two add up.
        let (w0, w1) = (floats(&mut file, "v.patch_embd.weight")?, floats(&mut file, "v.patch_embd.weight.1")?);
        let patch: Vec<f32> = w0.iter().zip(&w1).map(|(a, b)| a + b).collect();
        let mut fixed = vec![0f32; MM2B + width];
        for (at, room, name) in [(PATCHB, C, "v.patch_embd.bias"), (POSTW, C, "v.post_ln.weight"), (POSTB, C, "v.post_ln.bias"), (MM0B, MERGED, "mm.0.bias"), (MM2B, width, "mm.2.bias")] {
            put(&mut fixed[at..at + room], name, &floats(&mut file, name)?)?;
        }
        let table = floats(&mut file, "v.position_embd.weight")?;
        assert!(table.len() == SIDE * SIDE * C && patch.len() == C * 3 * PATCH * PATCH && fixed.len() == MM2B + width);
        let ((k0, mm0), (k2, mm2)) = (matrix(&g, &mut file, "mm.0.weight", MERGED, MERGED)?, matrix(&g, &mut file, "mm.2.weight", width, MERGED)?);

        let f = |v: usize| v as f64;
        let product = |kind: Kind, rows: usize, cols: usize| gpu.kernel(&kind.tiled(), &[("ROWS", f(rows)), ("BLOCKS", f(cols / 32))]);
        let ln = |w: usize, b: usize| gpu.kernel(&[k::POS, REDUCE, LN].concat(), &[("C", f(C)), ("WOFF", f(w)), ("BOFF", f(b)), ("EPS", eps)]);
        let bias = |cols: usize, at: usize, mode: usize| gpu.kernel(&[k::POS, INDEX, BIAS].concat(), &[("COLS", f(cols)), ("BOFF", f(at)), ("MODE", f(mode))]);
        let add = |cols: usize, at: usize| gpu.kernel(&[k::POS, INDEX, ADD].concat(), &[("COLS", f(cols)), ("BOFF", f(at))]);
        let [kq, ko, ku, kd] = kinds.expect("27 blocks");
        // KEYHOLE_VISION_TILES=1: the attention as it was until 0.1.16 (ATTEND_TILES), for a comparison.
        let tiles = std::env::var_os("KEYHOLE_VISION_TILES").is_some_and(|v| v == "1");
        let pipes = Pipes {
            patch: product(Kind::F32, C, 3 * PATCH * PATCH),
            qkv: product(kq, QKV, C),
            out: product(ko, C, C),
            up: product(ku, FFP, C),
            down: product(kd, C, FFP),
            mm0: product(k0, MERGED, MERGED),
            mm2: product(k2, width, MERGED),
            ln1: ln(LN1W, LN1B),
            ln2: ln(LN2W, LN2B),
            post: ln(POSTW, POSTB),
            qkv_bias: bias(QKV, QKVB, 0),
            up_gelu: bias(FFP, UPB, 1),
            mm0_gelu: bias(MERGED, MM0B, 2),
            mm2_bias: bias(width, MM2B, 0),
            out_add: add(C, OUTB),
            down_add: add(C, DOWNB),
            patch_add: add(C, PATCHB),
            rope: gpu.kernel(&[k::POS, INDEX, ROPE].concat(), &[]),
            attend: gpu.kernel(&[k::POS, if tiles { ATTEND_TILES } else { ATTEND }].concat(), &[("SCALE", (1.0 / ((C / HEADS) as f64).sqrt()) as f32 as f64)]),
        };
        // Its VRAM, all of it now (`Work`): the rows given back fit in `y`.
        assert!(width <= 4 * C, "rows of {width} do not fit the encoder's working buffers");
        let (patch, fixed) = (bytes_of(&patch), bytes_of(&fixed));
        let vram = blocks[0].iter().chain([&patch, &mm0, &mm2, &fixed]).map(|b| b.len() as u64).sum::<u64>() + Work::bytes(tokens);
        let refused = || match gpu.vram() {
            Some((budget, used)) => io::Error::other(format!("VRAM has no room for its {:.0} MB (in use {:.2} GB of a budget of {:.2})", vram as f64 / 1e6, used as f64 / 1e9, budget as f64 / 1e9)),
            None => io::Error::other(format!("VRAM has no room for its {:.0} MB", vram as f64 / 1e6)),
        };
        let weights = |data: &[u8]| gpu.try_weights(data, VRAM_WAIT).ok_or_else(refused);
        let block: Vec<Buffer> = blocks[0].iter().map(|b| gpu.try_storage(b.len() as u64, VRAM_WAIT)).collect::<Option<_>>().ok_or_else(refused)?;
        let block: [Buffer; 5] = block.try_into().expect("five buffers of a block");
        let (patch, mm0, mm2, fixed) = (weights(&patch)?, weights(&mm0)?, weights(&mm2)?, weights(&fixed)?);
        let work = Work::new(gpu, tokens).ok_or_else(refused)?;
        let ram = blocks.iter().flatten().map(Vec::len).sum::<usize>() + 4 * table.len();
        Ok(Vision { width, ram, vram, block, patch, mm0, mm2, fixed, work, blocks, table, pipes })
    }

    /// The rows of a picture given as RGB [y][x][3], w x h, after resizing it to at most `max_tokens`.
    pub fn encode(&self, gpu: &Gpu, rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> (Rows, Report) {
        let start = Instant::now();
        let (w2, h2) = target_size(w, h, MIN_TOKENS, max_tokens);
        let resized;
        let rgb = if (w2, h2) == (w, h) {
            rgb
        } else {
            resized = resize(rgb, w, h, w2, h2);
            &resized
        };
        let resize_s = start.elapsed().as_secs_f64();
        let (rows, report) = self.encode_sized(gpu, rgb, w2, h2);
        (rows, Report { cpu_s: resize_s + report.cpu_s, ..report })
    }

    /// The rows of a picture already of the size the encoder takes (`target_size`, as `encode` resizes it): RGB
    /// [y][x][3], w2 x h2, each side a multiple of 32. The server resizes a picture as soon as it is decoded and
    /// holds it so until it is encoded (server/pictures.rs, `look`).
    pub fn encode_sized(&self, gpu: &Gpu, rgb: &[u8], w2: usize, h2: usize) -> (Rows, Report) {
        let start = Instant::now();
        assert!(w2 % 32 == 0 && h2 % 32 == 0 && rgb.len() == w2 * h2 * 3, "a picture of {w2} x {h2} is not of a size the encoder takes");
        let (gh, gw) = (h2 / PATCH, w2 / PATCH);
        let (n, tokens) = (gh * gw, gh * gw / 4); // four patches a token: the attention takes the keys in fours
        let order = merge_order(gh, gw);
        // Each patch's 768 values in the order (channel, y, x), scaled to [-1, 1] as llama.cpp scales them
        // (a byte's value from a table of the 256: the division a pixel was a third of this part's time).
        // The patches, the position rows and the rotations are made beside one another.
        let scaled: [f32; 256] = std::array::from_fn(|v| (v as f32 / 255.0 - 0.5) / 0.5);
        let mut patches = vec![0f32; n * 3 * PATCH * PATCH];
        let (pos, rot) = std::thread::scope(|s| {
            let pos = s.spawn(|| positions(&self.table, &order, gh, gw));
            let rot = s.spawn(|| rotations(&order));
            for (patch, &(r, c)) in patches.chunks_exact_mut(768).zip(&order) {
                for ch in 0..3 {
                    for ky in 0..PATCH {
                        let row = &rgb[((r * PATCH + ky) * w2 + c * PATCH) * 3..][..PATCH * 3];
                        for (to, pixel) in patch[ch * 256 + ky * PATCH..][..PATCH].iter_mut().zip(row.chunks_exact(3)) {
                            *to = scaled[pixel[ch] as usize];
                        }
                    }
                }
            }
            (pos.join().expect("the position rows"), rot.join().expect("the rotations"))
        });
        let cpu_s = start.elapsed().as_secs_f64();

        let start = Instant::now();
        // The working buffers (`Work`), given this picture's counts, patches, position rows and rotations.
        let w = &self.work;
        assert!(tokens <= w.tokens, "a picture of {tokens} tokens, and the encoder's buffers made for {}", w.tokens);
        gpu.queue.write_buffer(&w.pp, 0, &k::pos(0, n)); // a run of the patches, and of the tokens
        gpu.queue.write_buffer(&w.pt, 0, &k::pos(0, tokens));
        gpu.queue.write_buffer(&w.wide, 0, gpu::bytes(&patches));
        gpu.queue.write_buffer(&w.y, 0, gpu::bytes(&pos));
        gpu.queue.write_buffer(&w.rot, 0, gpu::bytes(&rot));
        let (pp, pt, hb, x, rot) = (&w.pp, &w.pt, &w.hb, &w.x, &w.rot);
        let (patches, qkv, mid, m1) = (&w.wide, &w.wide, &w.wide, &w.wide); // the buffers they share
        let (pos, y, out) = (&w.y, &w.y, &w.y);
        let [bq, bo, bu, bd, bs] = &self.block;
        let p = &self.pipes;
        // Each run: its pipeline, bindings and workgroups.
        let elems = |total: usize| [256, total.div_ceil(256).div_ceil(256) as u32, 1];
        let rows256 = |count: usize| [256, count.div_ceil(256) as u32, 1];
        type Run<'a> = (&'a ComputePipeline, BindGroup, [u32; 3]);
        let first: Vec<Run> = vec![
            product(gpu, &p.patch, pp, n, &self.patch, patches, hb, C),
            (&p.patch_add, gpu.bind(&p.patch_add, &[pp, &self.fixed, pos, hb]), elems(n * C)),
        ];
        let layer: Vec<Run> = vec![
            (&p.ln1, gpu.bind(&p.ln1, &[pp, bs, hb, x]), rows256(n)),
            product(gpu, &p.qkv, pp, n, bq, x, qkv, QKV),
            (&p.qkv_bias, gpu.bind(&p.qkv_bias, &[pp, bs, qkv]), elems(n * QKV)),
            (&p.rope, gpu.bind(&p.rope, &[pp, rot, qkv]), elems(n * C)),
            (&p.attend, gpu.bind(&p.attend, &[pp, qkv, x]), [n.div_ceil(64) as u32, HEADS as u32, 1]),
            product(gpu, &p.out, pp, n, bo, x, y, C),
            (&p.out_add, gpu.bind(&p.out_add, &[pp, bs, y, hb]), elems(n * C)),
            (&p.ln2, gpu.bind(&p.ln2, &[pp, bs, hb, x]), rows256(n)),
            product(gpu, &p.up, pp, n, bu, x, mid, FFP),
            (&p.up_gelu, gpu.bind(&p.up_gelu, &[pp, bs, mid]), elems(n * FFP)),
            product(gpu, &p.down, pp, n, bd, mid, y, C),
            (&p.down_add, gpu.bind(&p.down_add, &[pp, bs, y, hb]), elems(n * C)),
        ];
        // The merger reads the normed patches four at a time: x as [tokens][4 * C].
        let last: Vec<Run> = vec![
            (&p.post, gpu.bind(&p.post, &[pp, &self.fixed, hb, x]), rows256(n)),
            product(gpu, &p.mm0, pt, tokens, &self.mm0, x, m1, MERGED),
            (&p.mm0_gelu, gpu.bind(&p.mm0_gelu, &[pt, &self.fixed, m1]), elems(tokens * MERGED)),
            product(gpu, &p.mm2, pt, tokens, &self.mm2, m1, out, self.width),
            (&p.mm2_bias, gpu.bind(&p.mm2_bias, &[pt, &self.fixed, out]), elems(tokens * self.width)),
        ];
        let upload = |l: usize| {
            for (buffer, data) in self.block.iter().zip(&self.blocks[l]) {
                gpu.queue.write_buffer(buffer, 0, data);
            }
        };
        // With KEYHOLE_VISION_PROFILE, the GPU's clock behind every kernel, each in a compute pass of its own,
        // and before each block's first (`Report::profile`): where an encode's time goes, by kind of kernel.
        const FIRST: [&str; 2] = ["patch", "patch_add"];
        const LAYER: [&str; 12] = ["ln1", "qkv", "qkv_bias", "rope", "attend", "out", "out_add", "ln2", "up", "up_gelu", "down", "down_add"];
        const LAST: [&str; 5] = ["post", "mm0", "mm0_gelu", "mm2", "mm2_bias"];
        const STAMPS: u32 = (LAYERS * (LAYER.len() + 1) + FIRST.len() + LAST.len()) as u32;
        let clock = std::env::var_os("KEYHOLE_VISION_PROFILE").map(|_| gpu.stamps(STAMPS));
        let mut places: Vec<&'static str> = vec![]; // what each of the clock's places ends
        upload(0);
        for l in 0..LAYERS {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let (ends, names) = (if l == 0 { first.len() } else { 0 }, if l == LAYERS - 1 { last.len() } else { 0 });
            let runs = [&first[..ends], &layer[..], &last[..names]];
            match clock {
                None => {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    for (pipe, bind, [gx, gy, gz]) in runs.into_iter().flatten() {
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, bind, &[]);
                        pass.dispatch_workgroups(*gx, *gy, *gz);
                    }
                }
                Some(pool) => {
                    gpu.stamp(&mut encoder, pool, places.len() as u32, places.is_empty().then_some(STAMPS));
                    places.push("between blocks");
                    let names = FIRST[..ends].iter().chain(&LAYER).chain(&LAST[..names]);
                    for ((pipe, bind, [gx, gy, gz]), name) in runs.into_iter().flatten().zip(names) {
                        {
                            let mut pass = encoder.begin_compute_pass(&Default::default());
                            pass.set_pipeline(pipe);
                            pass.set_bind_group(0, bind, &[]);
                            pass.dispatch_workgroups(*gx, *gy, *gz);
                        }
                        gpu.stamp(&mut encoder, pool, places.len() as u32, None);
                        places.push(name);
                    }
                }
            }
            gpu.submit([encoder.finish()]);
            if l + 1 < LAYERS {
                // Ordered after this block's runs by the queue; written now, while they run.
                upload(l + 1);
            }
            gpu.device.poll(wgpu::Maintain::Wait); // at most one block's upload waits in RAM
        }
        let mut rows = vec![0f32; tokens * self.width];
        let staging = gpu.staging(rows.len() as u64 * 4);
        gpu.finish(gpu.device.create_command_encoder(&Default::default()), out, &staging, &mut rows);
        // The profile: each kind's seconds on the GPU's clock, in the order the kinds first come.
        let mut profile: Vec<(&'static str, f64)> = vec![];
        if let Some(pool) = clock {
            let at = gpu.stamped(pool, places.len() as u32);
            for i in 1..places.len() {
                let took = at[i].saturating_sub(at[i - 1]) as f64 / 1e9;
                match profile.iter_mut().find(|(name, _)| *name == places[i]) {
                    Some(kind) => kind.1 += took,
                    None => profile.push((places[i], took)),
                }
            }
        }
        let report = Report { cpu_s, gpu_s: start.elapsed().as_secs_f64(), peak_vram: gpu.vram().map(|v| v.1), profile };
        (Rows { nx: w2 / 32, ny: h2 / 32, rows }, report)
    }
}

/// A .npy file of f32 (as lab/qwen4_vision.py saves rows): (shape, values).
pub fn npy(path: &Path) -> io::Result<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(path)?;
    let bad = |what: &str| io::Error::other(format!("{}: {what}", path.display()));
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(bad("not a .npy file"));
    }
    let (len, start) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12) };
    let header = String::from_utf8_lossy(&b[start..start + len]);
    if !header.contains("'descr': '<f4'") || !header.contains("'fortran_order': False") {
        return Err(bad("not little-endian f32 in C order"));
    }
    let dims = header.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).ok_or_else(|| bad("no shape"))?;
    let shape: Vec<usize> = dims.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.parse().map_err(|_| bad("a bad shape"))).collect::<io::Result<_>>()?;
    let values = gguf::f32s(&b[start + len..]);
    if values.len() != shape.iter().product::<usize>() {
        return Err(bad("data and shape disagree"));
    }
    Ok((shape, values))
}

/// Rows of `width` against a reference's, as lab/qwen4_vision.py compare: ‖a − b‖ / ‖b‖ over all
/// values, and per token the relative difference (median, largest) and the cosine (smallest).
pub fn compare(a: &[f32], b: &[f32], width: usize) -> (f64, f64, f64, f64) {
    let mut per: Vec<(f64, f64)> = a
        .chunks_exact(width)
        .zip(b.chunks_exact(width))
        .map(|(x, y)| {
            let (mut dd, mut yy, mut xx, mut xy) = (0.0, 0.0, 0.0, 0.0);
            for (&p, &q) in x.iter().zip(y) {
                let (p, q) = (p as f64, q as f64);
                (dd, yy, xx, xy) = (dd + (p - q) * (p - q), yy + q * q, xx + p * p, xy + p * q);
            }
            ((dd / yy).sqrt(), xy / (xx * yy).sqrt())
        })
        .collect();
    let (dd, yy) = a.iter().zip(b).fold((0.0, 0.0), |(d, y), (&p, &q)| (d + (p as f64 - q as f64).powi(2), y + (q as f64).powi(2)));
    let worst_cos = per.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    per.sort_by(|x, y| x.0.total_cmp(&y.0));
    ((dd / yy).sqrt(), per[per.len() / 2].0, per.last().unwrap().0, worst_cos)
}

/// The largest relative difference from the lab's rows (`--against`) that passes: two f32
/// implementations differ by the order of their additions alone (measured in the report).
const TOLERANCE: f64 = 1e-4;

/// `engine vision MMPROJ.gguf PICTURE OUT.bin [--max-tokens N] [--runs N] [--against LAB.npy [MORE.npy ...]]`:
/// writes the picture's rows to OUT.bin (u32 nx, u32 ny, then f32 [ny * nx][width], little-endian);
/// with --against, compares them with the lab's (lab/qwen4_vision.py embed), the first being the
/// gate: exit status 1 beyond TOLERANCE.
pub fn command(args: &[String]) -> io::Result<()> {
    let number = |name: &str, default: usize| args.iter().position(|a| a == name).map_or(default, |i| args[i + 1].parse().unwrap_or_else(|_| panic!("{name} needs a number")));
    let against: Vec<&String> = args.iter().skip_while(|a| *a != "--against").skip(1).take_while(|a| !a.starts_with("--")).collect();
    if args.len() < 4 || args[1].starts_with("--") || args[2].starts_with("--") || args[3].starts_with("--") {
        eprintln!("usage: engine vision MMPROJ.gguf PICTURE OUT.bin [--max-tokens N] [--runs N] [--against LAB.npy [MORE.npy ...]]");
        std::process::exit(2);
    }
    let (max_tokens, runs) = (number("--max-tokens", MAX_TOKENS), number("--runs", 1).max(1));
    let gpu = Gpu::new().map_err(io::Error::other)?;
    let mb = |v: Option<(u64, u64)>| v.map_or("unknown".into(), |(_, used)| format!("{:.0} MB", used as f64 / 1e6));
    let before = gpu.vram();
    let t = Instant::now();
    let vision = Vision::open(Path::new(&args[1]), &gpu, max_tokens)?;
    let width = vision.width;
    println!("projector loaded in {:.2} s on {}, rows of {width}, {:.0} MB of weights in RAM; VRAM in use {} before, {} after", t.elapsed().as_secs_f64(), gpu.name, vision.ram as f64 / 1e6, mb(before), mb(gpu.vram()));
    let t = Instant::now();
    let (w, h, rgb) = decode(&std::fs::read(&args[2])?).map_err(io::Error::other)?;
    println!("{}: {w} x {h}, decoded in {:.3} s", args[2], t.elapsed().as_secs_f64());
    let mut rows = None;
    for run in 0..runs {
        let (r, report) = vision.encode(&gpu, &rgb, w, h, max_tokens);
        let peak = report.peak_vram.map_or("unknown".into(), |v| format!("{:.0} MB", v as f64 / 1e6));
        println!("run {run}: {} x {} tokens ({} x {} pixels): CPU {:.3} s, GPU {:.3} s; VRAM in use at the end {peak}", r.nx, r.ny, r.nx * 32, r.ny * 32, report.cpu_s, report.gpu_s);
        if !report.profile.is_empty() {
            let all: f64 = report.profile.iter().map(|k| k.1).sum();
            println!("  on the GPU's clock (KEYHOLE_VISION_PROFILE), ms: {}: {:.1}", report.profile.iter().map(|(name, s)| format!("{name} {:.1}", s * 1e3)).collect::<Vec<_>>().join(", "), all * 1e3);
        }
        rows = Some(r);
    }
    let rows = rows.unwrap();
    gpu.wait();
    println!("VRAM in use after the encode {}", mb(gpu.vram()));
    let mut bytes = Vec::with_capacity(8 + rows.rows.len() * 4);
    bytes.extend((rows.nx as u32).to_le_bytes());
    bytes.extend((rows.ny as u32).to_le_bytes());
    bytes.extend(gpu::bytes(&rows.rows));
    std::fs::write(&args[3], bytes)?;
    let mut pass = true;
    for (i, path) in against.iter().enumerate() {
        let (shape, lab) = npy(Path::new(path))?;
        if shape != [rows.rows.len() / width, width] {
            return Err(io::Error::other(format!("{path} holds {shape:?}, the engine {} rows of {width}", rows.rows.len() / width)));
        }
        let (all, median, largest, cos) = compare(&rows.rows, &lab, width);
        println!("against {path}: relative difference {all:.2e} in all, per token median {median:.2e} max {largest:.2e}; cosine min {cos:.6}");
        pass &= i > 0 || all <= TOLERANCE;
    }
    drop(vision);
    gpu.wait();
    println!("VRAM in use with the encoder dropped {}", mb(gpu.vram()));
    if !pass {
        println!("the rows differ from the first file's by more than {TOLERANCE:e}");
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A projector's vector longer than its room, and a "matrix" of one dimension, are refused, where the first ran into
    /// the next vector's room and the second panicked.
    #[test]
    fn a_projector_of_other_shapes_is_refused() {
        let mut room = [0f32; 4];
        put(&mut room[..3], "v.blk.0.ln1.bias", &[1.0, 2.0]).unwrap();
        assert_eq!(room, [1.0, 2.0, 0.0, 0.0]);
        assert!(put(&mut room[..3], "v.blk.0.ln1.bias", &[1.0; 4]).err().unwrap().to_string().contains("holds 4 values, where the encoder has room for 3"));
        let dir = std::env::temp_dir().join(format!("keyhole-vision-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("flat.gguf");
        let mut b = b"GGUF".to_vec();
        [3u32].iter().for_each(|v| b.extend(v.to_le_bytes()));
        [1u64, 0].iter().for_each(|v| b.extend(v.to_le_bytes()));
        b.extend(8u64.to_le_bytes());
        b.extend(b"mm.0.wei");
        b.extend(1u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend(gguf::F32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().div_ceil(32) * 32 + 128, 0);
        std::fs::write(&path, &b).unwrap();
        let g = gguf::read(&path).unwrap();
        let said = matrix(&g, &mut File::open(&path).unwrap(), "mm.0.wei", 64, 64).err().unwrap().to_string();
        assert!(said.contains("is [32], not a matrix"), "{said}");
    }

    #[test]
    fn sizes_follow_llama_cpp() {
        assert_eq!(target_size(256, 256, 8, 4096), (256, 256));
        assert_eq!(target_size(300, 200, 8, 4096), (288, 192));
        assert_eq!(target_size(1920, 1080, 8, 4096), (1920, 1088));
        assert_eq!(target_size(80, 160, 8, 4096), (64, 160)); // 2.5 rounds to 2: half to even
        assert_eq!(target_size(4032, 3024, 8, 4096), (2336, 1760)); // past the cap: scaled down, rounded down
        assert_eq!(target_size(4032, 3024, 64, 16384), (4032, 3008));
        assert_eq!(target_size(40, 40, 8, 4096), (96, 96)); // below 8 tokens: scaled up, rounded up
    }

    /// A picture with a side of 0: the size rule takes a side of at least 1, and `decode` refuses such a picture. A side
    /// of 0 by 5 was sized 0 by 2^64 - 32, and the resize then asked for that much memory on the model's thread. A GIF
    /// whose screen is 0 by 5 around a frame of 1 by 1 is read at the frame's size by Windows' decoder and at the
    /// screen's by the `image` crate: either way no picture of a side of 0 comes out.
    #[test]
    fn a_side_of_0_is_no_picture() {
        for (w, h) in [(0, 5), (5, 0), (0, 0), (0, 1920)] {
            let (w2, h2) = target_size(w, h, MIN_TOKENS, 1024);
            assert!((32..=32 * 1024).contains(&w2) && (32..=32 * 1024).contains(&h2) && w2 % 32 == 0 && h2 % 32 == 0, "{w} x {h}: {w2} x {h2}");
        }
        assert_eq!(target_size(1, 5, MIN_TOKENS, 1024), target_size(0, 5, MIN_TOKENS, 1024));
        let gif = b"GIF89a\0\0\x05\0\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02D\x01\0;";
        let read = decode(gif).map(|(w, h, rgb)| (w, h, rgb.len()));
        assert!(read.as_ref().map_or(true, |&(w, h, n)| w > 0 && h > 0 && n == w * h * 3), "{read:?}");
    }

    #[test]
    fn resize_gives_the_labs_pixels() {
        // lab/qwen4_vision.py resize on (arange(105) * 37 % 256) as 5 x 7 x 3, to 4 x 3 and to 9 x 6.
        let rgb: Vec<u8> = (0..105).map(|i| (i * 37 % 256) as u8).collect();
        let down = [57, 87, 124, 169, 64, 105, 129, 170, 65, 110, 147, 177, 72, 102, 139, 189, 79, 120, 144, 190, 80, 125, 162, 197, 83, 117, 154, 116, 96, 135, 161, 117, 100, 140, 173, 124];
        assert_eq!(resize(&rgb, 7, 5, 4, 3), down);
        let up = [
            0, 32, 69, 67, 123, 160, 174, 87, 124, 202, 10, 52, 77, 114, 151, 176, 218, 26, 104, 141, 54, 68, 105, 161, 159, 196, 233, 2, 38, 75, 73, 129, 166, 180, 93, 130, 208, 16, 58, 83, 120, 157, 182, 224, 32,
            110, 147, 60, 74, 111, 167, 165, 202, 239, 9, 46, 83, 81, 137, 174, 188, 101, 138, 216, 24, 66, 91, 128, 165, 190, 232, 40, 118, 155, 68, 82, 119, 175, 173, 210, 248, 17, 54, 91, 88, 145, 182, 202, 109,
            146, 235, 31, 74, 99, 136, 173, 197, 251, 48, 126, 169, 75, 90, 126, 187, 181, 218, 255, 25, 62, 99, 101, 153, 190, 176, 117, 154, 181, 41, 82, 107, 144, 181, 207, 197, 56, 134, 143, 87, 98, 139, 172,
            189, 226, 199, 31, 68, 105, 123, 159, 196, 82, 123, 160, 1, 52, 88, 113, 150, 187, 218, 17, 62, 140, 49, 108, 104, 161, 111, 195, 232, 0,
        ];
        assert_eq!(resize(&rgb, 7, 5, 9, 6), up);
        assert_eq!(resize(&[77; 60], 5, 4, 32, 16), vec![77; 32 * 16 * 3]); // a flat picture stays flat
    }

    #[test]
    fn patches_go_by_token() {
        let o = merge_order(4, 6);
        assert_eq!(&o[..8], &[(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
        assert_eq!(&o[12..16], &[(2, 0), (2, 1), (3, 0), (3, 1)]);
    }

    #[test]
    fn the_position_table_is_sampled_with_corners_aligned() {
        let table: Vec<f32> = (0..SIDE * SIDE * C).map(|i| (i % 7919) as f32).collect();
        // The table's own grid gives the table, a 2 x 2 grid its four corners.
        let order: Vec<(usize, usize)> = (0..SIDE * SIDE).map(|i| (i / SIDE, i % SIDE)).collect();
        assert_eq!(positions(&table, &order, SIDE, SIDE), table);
        let corners = positions(&table, &[(0, 0), (0, 1), (1, 0), (1, 1)], 2, 2);
        for (p, t) in [0, SIDE - 1, (SIDE - 1) * SIDE, SIDE * SIDE - 1].iter().enumerate() {
            assert_eq!(&corners[p * C..][..C], &table[t * C..][..C]);
        }
    }

    #[test]
    fn rotations_turn_by_row_then_column() {
        let r = rotations(&[(0, 0), (3, 5)]);
        assert!(r[..36].iter().all(|&c| c == 1.0) && r[36..72].iter().all(|&s| s == 0.0));
        let th = 5.0 * 10000f64.powf(-2.0 / 18.0); // column 5, frequency 2: dim 18 + 2
        assert_eq!(r[72 + 20], th.cos() as f32);
        assert_eq!(r[72 + 36 + 20], th.sin() as f32);
    }

    /// A PNG of 8-bit RGB (3 channels) or RGBA (4), in stored DEFLATE blocks, rows unfiltered.
    pub(crate) fn png(w: usize, h: usize, channels: usize, pixels: &[u8]) -> Vec<u8> {
        let crc = |b: &[u8]| {
            let mut c = !0u32;
            for &x in b {
                c ^= x as u32;
                for _ in 0..8 {
                    c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
                }
            }
            !c
        };
        let raw: Vec<u8> = pixels.chunks_exact(w * channels).flat_map(|row| [&[0u8][..], row].concat()).collect();
        let (mut a, mut b) = (1u32, 0u32);
        raw.iter().for_each(|&x| (a, b) = ((a + x as u32) % 65521, (b + (a + x as u32) % 65521) % 65521));
        let mut z = vec![0x78, 0x01];
        let blocks = raw.chunks(0xffff).count();
        for (k, block) in raw.chunks(0xffff).enumerate() {
            z.push((k + 1 == blocks) as u8); // the last block's flag
            z.extend((block.len() as u16).to_le_bytes());
            z.extend((!(block.len() as u16)).to_le_bytes());
            z.extend(block);
        }
        z.extend((b << 16 | a).to_be_bytes());
        let mut header = (w as u32).to_be_bytes().to_vec();
        header.extend((h as u32).to_be_bytes());
        header.extend([8, if channels == 4 { 6 } else { 2 }, 0, 0, 0]);
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        for (kind, body) in [(&b"IHDR"[..], header), (b"IDAT", z), (b"IEND", vec![])] {
            out.extend((body.len() as u32).to_be_bytes());
            let chunk = [kind, &body].concat();
            out.extend(&chunk);
            out.extend(crc(&chunk).to_be_bytes());
        }
        out
    }

    #[test]
    fn decodes_png_and_drops_alpha() {
        let rgb: Vec<u8> = (0..3 * 2 * 3).map(|i| (i * 29 % 256) as u8).collect();
        assert_eq!(decode(&png(3, 2, 3, &rgb)), Ok((3, 2, rgb.clone())));
        let rgba: Vec<u8> = rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 128]).collect();
        assert_eq!(decode(&png(3, 2, 4, &rgba)), Ok((3, 2, rgb)));
        assert!(decode(b"not a picture").is_err());
    }

    /// Only the formats clients send reach Windows' decoders: a BMP is decoded, and an icon, which Windows decodes
    /// too (here one that holds a PNG), is refused before any decoder sees it.
    #[test]
    fn only_the_formats_clients_send_are_decoded() {
        let rgb: Vec<u8> = (0..3 * 2 * 3).map(|i| (i * 29 % 256) as u8).collect();
        // A BMP of 24 bits, rows bottom-up in BGR, each padded to four bytes.
        let rows: Vec<u8> = rgb.chunks_exact(9).rev().flat_map(|row| row.chunks_exact(3).flat_map(|p| [p[2], p[1], p[0]]).chain([0, 0, 0])).collect();
        let mut bmp = b"BM".to_vec();
        for v in [54 + rows.len() as u32, 0, 54, 40, 3, 2] {
            bmp.extend(v.to_le_bytes());
        }
        bmp.extend([1, 0, 24, 0]);
        bmp.extend([0u32, rows.len() as u32, 2835, 2835, 0, 0].iter().flat_map(|v| v.to_le_bytes()));
        bmp.extend(&rows);
        assert_eq!(decode(&bmp), Ok((3, 2, rgb.clone())));
        let inner = png(3, 2, 3, &rgb);
        let mut icon = vec![0, 0, 1, 0, 1, 0, 3, 2, 0, 0, 1, 0, 24, 0];
        icon.extend((inner.len() as u32).to_le_bytes());
        icon.extend(22u32.to_le_bytes());
        icon.extend(&inner);
        assert_eq!(decode(&icon), Err("the picture is not a PNG, JPEG, GIF, WebP, BMP or TIFF file".into()));
        assert!(decoded_format(b"RIFF\0\0\0\0WEBPVP8 ") && !decoded_format(b"RIFF\0\0\0\0WAVEfmt ") && decoded_format(b"GIF89a") && decoded_format(b"MM\0*"));
    }

    /// Off Windows a TIFF, which WIC reads, is refused by name: the `image` crate is built without it.
    #[test]
    #[cfg(not(windows))]
    fn tiff_is_refused_off_windows() {
        assert_eq!(decode(b"II*\0\x08\0\0\0"), Err("the picture is a TIFF file: off Windows only PNG, JPEG, GIF, WebP and BMP are decoded".into()));
    }

    /// Off Windows, the formats other than PNG and BMP, written by the crate's own encoders: a GIF (four colours,
    /// so its palette holds them all) and a lossless WebP come back exact, a JPEG within a few values.
    #[test]
    #[cfg(not(windows))]
    fn gif_webp_and_jpeg_are_decoded_off_windows() {
        use image::{codecs, ExtendedColorType, ImageEncoder};
        let (w, h) = (16u32, 8u32);
        let four = [[200u8, 30, 30], [30, 200, 30], [30, 30, 200], [240, 240, 240]];
        let rgb: Vec<u8> = (0..w * h).flat_map(|i| four[((i % w) / 4 + (i / w) / 4) as usize % 4]).collect();
        let rgba: Vec<u8> = rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        let mut gif = vec![];
        codecs::gif::GifEncoder::new(&mut gif).encode(&rgba, w, h, ExtendedColorType::Rgba8).unwrap();
        assert_eq!(decode(&gif), Ok((16, 8, rgb.clone())));
        let mut webp = vec![];
        codecs::webp::WebPEncoder::new_lossless(&mut webp).write_image(&rgb, w, h, ExtendedColorType::Rgb8).unwrap();
        assert_eq!(decode(&webp), Ok((16, 8, rgb.clone())));
        let mut jpeg = vec![];
        codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 100).write_image(&rgb, w, h, ExtendedColorType::Rgb8).unwrap();
        let (jw, jh, got) = decode(&jpeg).unwrap();
        let most = got.iter().zip(&rgb).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!((jw, jh) == (16, 8) && most <= 12, "a JPEG at quality 100 came back {most} values apart at most");
    }

    #[test]
    fn npy_reads_what_numpy_writes() {
        let dir = std::env::temp_dir().join(format!("keyhole-npy-{}", std::process::id()));
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
        let pad = 64 - (10 + header.len() + 1) % 64;
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend(((header.len() + pad + 1) as u16).to_le_bytes());
        b.extend(header.bytes().chain(std::iter::repeat_n(b' ', pad)).chain([b'\n']));
        b.extend(gpu::bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.5]));
        std::fs::write(&dir, &b).unwrap();
        assert_eq!(npy(&dir).unwrap(), (vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.5]));
        std::fs::remove_file(&dir).unwrap();
    }

    #[test]
    fn compare_measures_as_the_lab() {
        let b: Vec<f32> = (0..2 * 2048).map(|i| (i as f32 * 0.37).sin()).collect();
        assert_eq!(compare(&b, &b, 2048), (0.0, 0.0, 0.0, 1.0));
        let a: Vec<f32> = b.iter().map(|v| v * 1.01).collect();
        let (all, _, _, cos) = compare(&a, &b, 2048);
        assert!((all - 0.01).abs() < 1e-6 && (cos - 1.0).abs() < 1e-12);
    }

    /// The products of Ornith-1.5's BF16 matrices (LOAD_BF16) give the bits of the same weights in
    /// f32 (LOAD_F32), which sum them in the same order, and the products of their values: for
    /// rows that are no multiple of a workgroup's 64 and positions fewer than its 64.
    /// TILED's product of `count` positions of `x` with a matrix of `rows` rows of `cols`, its weights as `kind` holds them.
    fn tiled(gpu: &Gpu, kind: Kind, weights: &[u8], x: &[f32], rows: usize, cols: usize, count: usize) -> Vec<f32> {
        let pipe = gpu.kernel(&kind.tiled(), &[("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64)]);
        let uni = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&uni, 0, &k::pos(0, count));
        let (wb, xb, yb) = (gpu.weights(weights), gpu.weights(gpu::bytes(x)), gpu.storage((count * rows * 4) as u64));
        let (pipe, bind, [gx, gy, gz]) = product(gpu, &pipe, &uni, count, &wb, &xb, &yb, rows);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        let mut y = vec![0f32; count * rows];
        gpu.finish(encoder, &yb, &gpu.staging(y.len() as u64 * 4), &mut y);
        y
    }

    /// The products of F16 matrices (LOAD_F16: Flash-Next's ffn_down, every matrix of Qwen4-35B-A3B's
    /// file) give the bits of the same weights widened to f32 (LOAD_F32, as Flash-Next's ffn_down was
    /// held until 2026-12-04), subnormal weights included.
    #[test]
    fn f16_weights_give_the_bits_of_their_values() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (rows, cols, count) = (70usize, 96usize, 5usize);
        let bits: Vec<u16> = (0..rows * cols).map(|i| (i.wrapping_mul(2654435761) % 0x3c00) as u16 | if i % 2 == 0 { 0x8000 } else { 0 }).collect();
        let w: Vec<f32> = bits.iter().map(|&b| half(b)).collect();
        assert!(w.iter().any(|v| *v != 0.0 && v.abs() < 6.1e-5), "some weights are subnormal in f16");
        let x: Vec<f32> = (0..count * cols).map(|i| (i as f32 * 0.37).cos()).collect();
        let f16: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        assert_eq!(tiled(&gpu, Kind::F16, &f16, &x, rows, cols, count), tiled(&gpu, Kind::F32, gpu::bytes(&w), &x, rows, cols, count));
    }

    #[test]
    fn bf16_weights_give_the_products_of_their_values() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (rows, cols, count) = (70usize, 96usize, 5usize);
        // Weights that bf16 holds exactly: f32 values whose low 16 bits are zero.
        let w: Vec<f32> = (0..rows * cols).map(|i| f32::from_bits(((i as f32 * 0.731).sin() * 0.5).to_bits() & 0xffff_0000)).collect();
        let x: Vec<f32> = (0..count * cols).map(|i| (i as f32 * 0.37).cos()).collect();
        let bf16: Vec<u8> = w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let (from_bf16, from_f32) = (tiled(&gpu, Kind::Bf16, &bf16, &x, rows, cols, count), tiled(&gpu, Kind::F32, gpu::bytes(&w), &x, rows, cols, count));
        assert_eq!(from_bf16, from_f32);
        for t in 0..count {
            for r in 0..rows {
                let want: f64 = (0..cols).map(|i| w[r * cols + i] as f64 * x[t * cols + i] as f64).sum();
                assert!((from_bf16[t * rows + r] as f64 - want).abs() < 1e-5, "position {t}, row {r}: {} for {want}", from_bf16[t * rows + r]);
            }
        }
    }
}
