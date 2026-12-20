//! ggml's K-quants Q2_K to Q6_K, its IQ4_XS and its Q2_0, and their products on the CPU: a matrix
//! times one vector or a batch of vectors, for a dense matrix and for an expert's three matrices
//! as the model file stores them. The formats are ggml's (ggml-common.h `block_q4_K`,
//! `block_q5_K`, `block_q6_K`, `block_iq4_xs`, `block_q2_K`, `block_q3_K`, `block_q2_0`;
//! ggml-quants.c `dequantize_row_q4_K`, `dequantize_row_q5_K`, `dequantize_row_q6_K`,
//! `dequantize_row_iq4_xs`, `get_scale_min_k4`, `dequantize_row_q2_K`, `dequantize_row_q3_K`,
//! `dequantize_row_q2_0`); a row is a run of blocks of 256 weights, so a row's length is a
//! multiple of 256.
//!
//! Q4_K, 256 weights in 144 bytes: an fp16 d, an fp16 dmin, 12 bytes holding eight 6-bit scales
//! and eight 6-bit minimums, then 128 bytes of 4-bit codes. Chunk c of 64 weights is code bytes
//! 32c to 32c + 31: their low nibbles are weights 64c to 64c + 31 (sub-block 2c), their high
//! nibbles weights 64c + 32 to 64c + 63 (sub-block 2c + 1). Weight i of sub-block s is
//! (d * scale_s) * code - (dmin * min_s).
//!
//! Q5_K, 256 weights in 176 bytes: Q4_K's d, dmin and 12 bytes of scales and minimums, then 32
//! bytes of the codes' fifth bits (qh), then Q4_K's 128 bytes of low four bits. A weight's code is
//! its four bits as Q4_K places them, and 16 more where bit 2c of qh[l] is set for the low nibble
//! of byte l of chunk c, bit 2c + 1 for its high nibble; its value is Q4_K's of that code.
//!
//! Q6_K, 256 weights in 210 bytes: 128 bytes of the codes' low 4 bits (ql), 64 bytes of their high
//! 2 bits (qh), 16 signed bytes of scales, an fp16 d. In each half of 128 weights, weight 32q + l
//! (quarter q, l < 32) takes the low nibble of ql[l + 32 (q % 2)] for q < 2 and the high nibble
//! for q >= 2, and bits 2q and 2q + 1 of qh[l]. Weight j of the block is (d * scale[j / 16]) *
//! (code - 32).
//!
//! IQ4_XS, 256 weights in 136 bytes: an fp16 d, 2 bytes of the eight sub-blocks' scales' top two
//! bits (scales_h), 4 bytes of their low four bits (scales_l), then 128 bytes of 4-bit codes, 16 a
//! sub-block of 32: byte j of sub-block s holds weight 32s + j in its low nibble and 32s + 16 + j
//! in its high one. Weight i of sub-block s is (d * (scale_s - 32)) * level(code), the level
//! IQ4_NL's (ggml's kvalues_iq4nl).
//!
//! Q2_K, 256 weights in 84 bytes: 16 bytes of the sixteen sub-blocks' 4-bit scales (low nibble)
//! and 4-bit minimums (high nibble), 64 bytes of 2-bit codes, an fp16 d, an fp16 dmin. Each half
//! of 128 weights has 32 code bytes: weight 32j + l of the half (j < 4, l < 32) is bits 2j and
//! 2j + 1 of byte l. Weight i of sub-block s (16 weights) is (d * scale_s) * code - (dmin * min_s).
//!
//! Q3_K, 256 weights in 110 bytes: 32 bytes of the codes' third bits (hmask), 64 bytes of their
//! low two bits, laid out as Q2_K's codes, 12 bytes of the sixteen sub-blocks' 6-bit scales, an
//! fp16 d. Weight 32j + l of half n has its third bit at bit 4n + j of hmask[l]; a code is its low
//! two bits, less 4 where its third bit is clear. Weight i of sub-block s is (d * (scale_s - 32))
//! * code.
//!
//! Q2_0, 64 weights in 18 bytes, so 256 in 72: an fp16 d, then 16 bytes of 2-bit codes, weight j
//! at bits 2 (j % 4) and 2 (j % 4) + 1 of byte j / 4. A weight is (code - 1) * d. Here four such
//! blocks are a block of 256.
//!
//! IQ3_S, 256 weights in 110 bytes (`block_iq3_s`, `dequantize_row_iq3_s`): an fp16 d, 64 bytes of
//! codes (qs), a code for every four weights, 8 bytes of the codes' ninth bits (qh, a byte a
//! sub-block of 32 weights, code g of the sub-block at bit g), 32 bytes of signs, a bit a weight,
//! and 4 bytes of the eight sub-blocks' 4-bit scales. A code's four weights have the magnitudes of
//! its entry of ggml's `iq3s_grid` (kquant_grids.rs: 512 entries of four bytes, odd numbers up to
//! 15), so weight i of sub-block s is (d * (1 + 2 scale_s)) * magnitude, negated where its sign
//! bit is set.
//!
//! IQ3_XXS, 256 weights in 98 bytes (`block_iq3_xxs`): an fp16 d, 64 bytes of codes, a code for
//! every four weights into `iq3xxs_grid` (256 entries), then a word a sub-block of 32 weights:
//! four 7-bit indices of signs, one for every eight weights (`ksigns_iq2xs` gives its eight signs:
//! the seven bits and the bit that makes their count even), and a 4-bit scale. A weight is
//! ((d * (0.5 + scale)) * 0.5) * magnitude, negated where its sign is set.
//!
//! IQ2_XXS, 256 weights in 66 bytes (`block_iq2_xxs`): an fp16 d, then two words a sub-block:
//! four codes of eight weights each into `iq2xxs_grid` (256 entries of eight bytes), and IQ3_XXS's
//! word of signs and scale. A weight is ((d * (0.5 + scale)) * 0.25) * magnitude, with its sign.
//!
//! IQ2_XS, 256 weights in 74 bytes (`block_iq2_xs`): an fp16 d, 32 16-bit words, each a code of
//! nine bits into `iq2xs_grid` (512 entries of eight bytes) and the 7-bit index of its eight
//! weights' signs, then 8 bytes of 4-bit scales, one for every 16 weights. The factor is
//! IQ2_XXS's.
//!
//! IQ2_S, 256 weights in 82 bytes (`block_iq2_s`): an fp16 d, 32 bytes of codes, 32 bytes of
//! signs (a bit a weight), 8 bytes of the codes' bits 8 and 9 (two bits a code) and IQ2_XS's 8
//! bytes of scales. A code of ten bits is an entry of `iq2s_grid` (1,024 entries).
//!
//! IQ1_S, 256 weights in 50 bytes (`block_iq1_s`): an fp16 d, 32 bytes of codes, and a 16-bit
//! word a sub-block of 32 weights: its four codes' bits 8 to 10, three a code, a 3-bit scale and
//! the sign of a delta of 0.125. A code of eleven bits is an entry of `iq1s_grid` (2,048 entries
//! of eight values, each -1, 0 or 1), and a weight is (d * (2 scale + 1)) * (value + delta).
//!
//! IQ1_M, 256 weights in 56 bytes (`block_iq1_m`): 32 bytes of codes, 16 bytes of nibbles (a
//! code's bits 8 to 10 and the sign of its own delta), and four 16-bit words of scales: three
//! bits for every 16 weights, and in the words' top four bits the four nibbles of the block's
//! fp16 d. The grid and the weight are IQ1_S's.
//!
//! **Every weight is ggml's f32 value, exactly.** d * scale and dmin * min are products of an
//! 11-bit and a 4-, 6- or 8-bit integer, and times a code (or IQ4_XS's level, of at most 7 bits)
//! they stay within f32's 24 bits; only Q2_K's, Q4_K's and Q5_K's subtraction of the minimum
//! rounds, once, as ggml's does (here a fused multiply-subtract, whose product is exact, so the
//! same value).
//!
//! **The order of operations**, the same in the AVX-512 kernel and in the scalar reference
//! (`gemv_plain`), so that the two agree to the bit: a row's dot product is kept in 16 partial
//! sums; partial l takes w_j x_j for the weights j = l, l + 16, l + 32, ... in that order, each
//! by one fused multiply-add from zero; then the 16 are added as l + (l + 8) for l < 8, then
//! l + (l + 4), l + (l + 2), l + (l + 1). The inputs stay f32. A batch of vectors gives each the
//! bits of that vector alone, rows computed side by side (`rows`) each the bits it has alone, and
//! the threads (`matmul`, `experts_many`) split work by rows only, so no result depends on how
//! many there are.
//!
//! **Rows side by side.** Each partial sum is a chain of fused multiply-adds, each waiting on the
//! one before (4 cycles on Zen 4), so one row for one vector waits more than it computes: `rows`
//! takes 4 rows at once for one vector and 2 for two to four, each block of a row decoded once,
//! each piece of a vector loaded once for its rows (results/quants.md, "The CPU's experts of
//! several inputs"). Five vectors or more on rows of 2,048 columns or more go over the columns in
//! tiles that stay in a core's first-level cache, six a decode (`tiled`, `Tiles`; results/quants.md,
//! "The CPU's K-quant experts over their columns in tiles").
//!
//! **One skeleton, a decode step a format.** What differs by format is `Decode`: a block's bytes into
//! its 256 weights, 64 at a time (`head`, `chunk`), and the same as plain Rust (`block`). The rows'
//! loop, the batch of up to 8 vectors, the reduction, the threads and the checks are written once
//! (`rows`, `plain`, `many`, `matmul`, `experts_many`) and compiled for each format, so the hot
//! loop has no test of the format. A format of 32-weight blocks (IQ4_NL, Q8_0, MXFP4) would be a
//! `Decode` of its own; mxfp4.rs's kernels apply a block's scale after its dot product, so on this
//! skeleton their sums would round otherwise than they do now.

use crate::cpu::on_rows;
use crate::kquant_grids::{IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};
use crate::mxfp4::half;
use crate::simd::{simd, Simd};
use std::arch::x86_64::*;
use std::hint::spin_loop;
use std::sync::atomic::{AtomicUsize, Ordering::*};

/// ggml's tensor types (ggml.h, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
/// GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS and GGML_TYPE_Q2_0).
pub const Q2_K: u32 = 10;
pub const Q3_K: u32 = 11;
pub const Q2_0: u32 = 42;
pub const IQ3_S: u32 = 21;
pub const IQ3_XXS: u32 = 18;
pub const IQ2_XXS: u32 = 16;
pub const IQ2_XS: u32 = 17;
pub const IQ2_S: u32 = 22;
pub const IQ1_S: u32 = 19;
pub const IQ1_M: u32 = 29;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const IQ4_XS: u32 = 23;

/// `$call` with `$k` the decode step (`Decode`) of the packing `$kq`.
macro_rules! by_kind {
    ($kq:expr, $k:ident => $call:expr) => {
        match $kq {
            Kq::Q4k => { type $k = Four; $call }
            Kq::Q5k => { type $k = Five; $call }
            Kq::Q6k => { type $k = Six; $call }
            Kq::Iq4xs => { type $k = Xs; $call }
            Kq::Q2k => { type $k = Two; $call }
            Kq::Q3k => { type $k = Three; $call }
            Kq::Q20 => { type $k = Twos; $call }
            Kq::Iq3s => { type $k = S3; $call }
            Kq::Iq3xxs => { type $k = Xxs3; $call }
            Kq::Iq2xxs => { type $k = Xxs2; $call }
            Kq::Iq2xs => { type $k = Xs2; $call }
            Kq::Iq2s => { type $k = S2; $call }
            Kq::Iq1s => { type $k = S1; $call }
            Kq::Iq1m => { type $k = M1; $call }
        }
    };
}

/// A packing of blocks of 256 weights: the K-quants, IQ4_XS, and Q2_0 four blocks at a time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kq {
    Q4k,
    Q5k,
    Q6k,
    Iq4xs,
    Q2k,
    Q3k,
    Q20,
    Iq3s,
    Iq3xxs,
    Iq2xxs,
    Iq2xs,
    Iq2s,
    Iq1s,
    Iq1m,
}

impl Kq {
    /// Every packing.
    pub const ALL: [Kq; 14] = [Kq::Q4k, Kq::Q5k, Kq::Q6k, Kq::Iq4xs, Kq::Q2k, Kq::Q3k, Kq::Q20, Kq::Iq3s, Kq::Iq3xxs, Kq::Iq2xxs, Kq::Iq2xs, Kq::Iq2s, Kq::Iq1s, Kq::Iq1m];

    /// The packings the model's fixed weights may be in where the engine has a product of its own
    /// for them (qwen4/fit.rs; the matrix units' codes, mma.rs): the four of unsloth's files of 4
    /// bits and more. The others are packings of the routed experts alone.
    pub const DENSE: [Kq; 4] = [Kq::Q4k, Kq::Q5k, Kq::Q6k, Kq::Iq4xs];

    /// The packing of a ggml tensor type, if it is one of these.
    pub fn of(typ: u32) -> Option<Kq> {
        Kq::ALL.into_iter().find(|kq| kq.typ() == typ)
    }

    /// The same, if it is one a fixed weight's product is written for (`DENSE`).
    pub fn dense(typ: u32) -> Option<Kq> {
        Kq::DENSE.into_iter().find(|kq| kq.typ() == typ)
    }

    /// Its ggml tensor type.
    pub const fn typ(self) -> u32 {
        match self {
            Kq::Q4k => Q4_K,
            Kq::Q5k => Q5_K,
            Kq::Q6k => Q6_K,
            Kq::Iq4xs => IQ4_XS,
            Kq::Q2k => Q2_K,
            Kq::Q3k => Q3_K,
            Kq::Q20 => Q2_0,
            Kq::Iq3s => IQ3_S,
            Kq::Iq3xxs => IQ3_XXS,
            Kq::Iq2xxs => IQ2_XXS,
            Kq::Iq2xs => IQ2_XS,
            Kq::Iq2s => IQ2_S,
            Kq::Iq1s => IQ1_S,
            Kq::Iq1m => IQ1_M,
        }
    }

    /// Its name, as ggml's.
    pub const fn name(self) -> &'static str {
        match self {
            Kq::Q4k => "Q4_K",
            Kq::Q5k => "Q5_K",
            Kq::Q6k => "Q6_K",
            Kq::Iq4xs => "IQ4_XS",
            Kq::Q2k => "Q2_K",
            Kq::Q3k => "Q3_K",
            Kq::Q20 => "Q2_0",
            Kq::Iq3s => "IQ3_S",
            Kq::Iq3xxs => "IQ3_XXS",
            Kq::Iq2xxs => "IQ2_XXS",
            Kq::Iq2xs => "IQ2_XS",
            Kq::Iq2s => "IQ2_S",
            Kq::Iq1s => "IQ1_S",
            Kq::Iq1m => "IQ1_M",
        }
    }

    /// Bytes of a block of 256 weights.
    pub const fn block_bytes(self) -> usize {
        match self {
            Kq::Q4k => Four::BYTES,
            Kq::Q5k => Five::BYTES,
            Kq::Q6k => Six::BYTES,
            Kq::Iq4xs => Xs::BYTES,
            Kq::Q2k => Two::BYTES,
            Kq::Q3k => Three::BYTES,
            Kq::Q20 => Twos::BYTES,
            Kq::Iq3s => S3::BYTES,
            Kq::Iq3xxs => Xxs3::BYTES,
            Kq::Iq2xxs => Xxs2::BYTES,
            Kq::Iq2xs => Xs2::BYTES,
            Kq::Iq2s => S2::BYTES,
            Kq::Iq1s => S1::BYTES,
            Kq::Iq1m => M1::BYTES,
        }
    }

    /// Bytes of a row of `cols` weights (a multiple of 256), as the file stores it.
    pub const fn row_bytes(self, cols: usize) -> usize {
        cols / 256 * self.block_bytes()
    }

    /// A row's weights, `out.len()` of them, as ggml's dequantize_row gives them, value for value.
    pub fn dequantize(self, row: &[u8], out: &mut [f32]) {
        by_kind!(self, K => dequantize::<K>(row, out))
    }

    /// y = W x. W is y.len() rows of x.len() weights as the file stores them.
    pub fn gemv(self, w: &[u8], x: &[f32], y: &mut [f32]) {
        self.gemv_many(w, &[x], &mut [y]);
    }

    /// ys[i] = W xs[i] for every i, each the same to the bit as `gemv`'s, W read once for every
    /// 8 vectors; where the rows are wide (the experts' gate and up), once for every few, the
    /// columns in tiles (`tiled`, `Tiles`).
    pub fn gemv_many(self, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
        by_kind!(self, K => many::<K>(w, xs, ys))
    }

    /// `gemv_many` by a plan on the path `simd` picks, for kbench: None, every row over all of
    /// every vector (`as_built`); Some(plan), the columns in tiles by that plan.
    pub fn gemv_many_by(self, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]], plan: Option<Tiles>) {
        by_kind!(self, K => many_by::<K>(w, xs, ys, plan))
    }

    /// `gemv` by the scalar reference: the same operations in the same order, one weight at a
    /// time, without AVX-512. What the fast kernel is checked against, and its fallback.
    pub fn gemv_plain(self, w: &[u8], x: &[f32], y: &mut [f32]) {
        by_kind!(self, K => plain::<K>(w, x, y))
    }

    /// `gemv_many` for a dense matrix on the engine's threads (cpu.rs's pool): tasks of TASK
    /// rows, each its rows for every vector. The same bits as `gemv_many`.
    pub fn matmul(self, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
        let (cols, rows) = (xs.first().map_or(0, |x| x.len()), ys.first().map_or(0, |y| y.len()));
        let row = self.row_bytes(cols);
        assert!(xs.len() == ys.len() && ys.iter().all(|y| y.len() == rows) && w.len() == rows * row, "packed matrix and vectors do not fit");
        // The threads write disjoint rows of these, so they go as addresses.
        let outs: Vec<usize> = ys.iter_mut().map(|y| y.as_mut_ptr() as usize).collect();
        crate::cpu::run(rows.div_ceil(TASK), &|task| {
            let r = task * TASK..(task * TASK + TASK).min(rows);
            // Safety: each task writes rows r of every output, and no other task does.
            let mut mine: Vec<&mut [f32]> = outs.iter().map(|&y| unsafe { std::slice::from_raw_parts_mut((y as *mut f32).add(r.start), r.len()) }).collect();
            self.gemv_many(&w[r.start * row..r.end * row], xs, &mut mine);
        });
    }
}

/// Rows of a task of `matmul`.
const TASK: usize = 64;

/// A format's decode step: what differs between the packings.
trait Decode {
    /// Bytes of a block of 256 weights.
    const BYTES: usize;
    /// What a block's header gives its four chunks: the factors of its sub-blocks, 16 of them for
    /// most packings (Q2_K's sixteen scales and sixteen minimums are 32).
    type Head: Copy + Default;
    /// The block's weights as ggml's dequantize_row gives them: the reference.
    fn block(b: &[u8], y: &mut [f32; 256]);
    /// The block's `Head`. Safety: p points to a block, and the CPU is one `fast` says yes to.
    unsafe fn head(p: *const u8) -> Self::Head;
    /// Weights 64C to 64C + 63 of the block at p, as four vectors of 16 in their order, each
    /// weight the value `block` gives. Safety: as `head`.
    unsafe fn chunk<const C: usize>(p: *const u8, head: &Self::Head) -> [__m512; 4];
    /// `head`'s factors as plain Rust, the same values: the reference's.
    fn factors(b: &[u8]) -> Self::Head;
    /// `factors` on the AVX2 path, the same values. Safety: p points to a block, and the CPU has
    /// AVX2 and F16C.
    #[inline(always)]
    unsafe fn head8(p: *const u8) -> Self::Head {
        Self::factors(std::slice::from_raw_parts(p, Self::BYTES))
    }
    /// Weights 64C + 16V to 64C + 16V + 15 of the block at p, `chunk`'s vector V, as two vectors of
    /// 8, each weight the value `block` gives: the AVX2 path's. Safety: p points to a block, and
    /// the CPU has AVX2, FMA and F16C.
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &Self::Head) -> [__m256; 2];
}

struct Four; // Q4_K
struct Five; // Q5_K
struct Six; // Q6_K
struct Xs; // IQ4_XS
struct Two; // Q2_K
struct Three; // Q3_K
struct Twos; // Q2_0, four blocks of 64 weights
struct S3; // IQ3_S
struct Xxs3; // IQ3_XXS
struct Xxs2; // IQ2_XXS
struct Xs2; // IQ2_XS
struct S2; // IQ2_S
struct S1; // IQ1_S
struct M1; // IQ1_M

/// IQ4_NL's levels (ggml-quants.c `kvalues_iq4nl`), which IQ4_XS's codes take.
const LEVELS: [f32; 16] = [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];
/// The same as bytes.
const LEVELS8: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// get_scale_min_k4 (ggml-quants.c): sub-block j's 6-bit scale and minimum from the 12 bytes.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

fn fp16(b: &[u8]) -> f32 {
    half(u16::from_le_bytes([b[0], b[1]]))
}

impl Decode for Four {
    const BYTES: usize = 144;
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let (d, min) = (fp16(&b[0..2]), fp16(&b[2..4]));
        let (scales, q) = (&b[4..16], &b[16..144]);
        for j in 0..4 {
            let (sc, m) = scale_min_k4(2 * j, scales);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            let (sc, m) = scale_min_k4(2 * j + 1, scales);
            let (d2, m2) = (d * sc as f32, min * m as f32);
            for l in 0..32 {
                y[64 * j + l] = d1 * (q[32 * j + l] & 0xF) as f32 - m1;
                y[64 * j + 32 + l] = d2 * (q[32 * j + l] >> 4) as f32 - m2;
            }
        }
    }

    /// d * scale_s in lanes 0 to 7, dmin * min_s in lanes 8 to 15: get_scale_min_k4 for all eight
    /// sub-blocks at once, four bytes to a word.
    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        let dm = _mm_cvtph_ps(_mm_cvtsi32_si128((p as *const i32).read_unaligned())); // d, dmin, 0, 0
        let word = |at: usize| (p.add(4 + at) as *const u32).read_unaligned();
        let (a, b, c) = (word(0), word(4), word(8));
        let unpacked = [a & 0x3f3f_3f3f, (c & 0x0f0f_0f0f) | ((a >> 6) & 0x0303_0303) << 4, b & 0x3f3f_3f3f, ((c >> 4) & 0x0f0f_0f0f) | ((b >> 6) & 0x0303_0303) << 4];
        let values = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(unpacked.as_ptr() as *const __m128i)));
        let by = _mm512_permutexvar_ps(_mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0), _mm512_castps128_ps512(dm));
        let mut head = [0f32; 16];
        _mm512_storeu_ps(head.as_mut_ptr(), _mm512_mul_ps(values, by));
        head
    }

    /// Each sub-block's 16 values, d * scale * code - dmin * min for the codes 0 to 15, are made
    /// once (each the fused multiply-subtract `block`'s value is); a weight is a lookup in them by
    /// its code's byte widened to 32 bits, which reads its low four bits; the high nibbles are the
    /// same words shifted by four.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let codes = _mm512_set_ps(15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0);
        let q = p.add(16 + 32 * C);
        let q0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q as *const __m128i));
        let q1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q.add(16) as *const __m128i));
        let low = _mm512_fmsub_ps(_mm512_set1_ps(head[2 * C]), codes, _mm512_set1_ps(head[8 + 2 * C]));
        let high = _mm512_fmsub_ps(_mm512_set1_ps(head[2 * C + 1]), codes, _mm512_set1_ps(head[9 + 2 * C]));
        [
            _mm512_permutexvar_ps(q0, low),
            _mm512_permutexvar_ps(q1, low),
            _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(q0), high),
            _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(q1), high),
        ]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        let (d, min) = (fp16(&b[0..2]), fp16(&b[2..4]));
        let mut head = [0f32; 16];
        for j in 0..8 {
            let (sc, m) = scale_min_k4(j, &b[4..16]);
            (head[j], head[8 + j]) = (d * sc as f32, min * m as f32);
        }
        head
    }

    /// `head`'s unpacking, the scales and minimums widened eight at a time.
    #[inline(always)]
    unsafe fn head8(p: *const u8) -> [f32; 16] {
        let dm = _mm_cvtph_ps(_mm_cvtsi32_si128((p as *const i32).read_unaligned())); // d, dmin, 0, 0
        let word = |at: usize| (p.add(4 + at) as *const u32).read_unaligned();
        let (a, b, c) = (word(0), word(4), word(8));
        let unpacked = [a & 0x3f3f_3f3f, (c & 0x0f0f_0f0f) | ((a >> 6) & 0x0303_0303) << 4, b & 0x3f3f_3f3f, ((c >> 4) & 0x0f0f_0f0f) | ((b >> 6) & 0x0303_0303) << 4];
        let bytes = _mm_loadu_si128(unpacked.as_ptr() as *const __m128i);
        let eight = |q: __m128i, by: f32| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q)), _mm256_set1_ps(by));
        let mut head = [0f32; 16];
        _mm256_storeu_ps(head.as_mut_ptr(), eight(bytes, _mm_cvtss_f32(dm)));
        _mm256_storeu_ps(head.as_mut_ptr().add(8), eight(_mm_unpackhi_epi64(bytes, bytes), _mm_cvtss_f32(_mm_movehdup_ps(dm))));
        head
    }

    /// The low nibbles of 16 bytes for V < 2 and their high ones for 2 and 3; each code's value by
    /// the fused multiply-subtract `chunk`'s lookups were made of.
    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let q = _mm_loadu_si128(p.add(16 + 32 * C + 16 * (V % 2)) as *const __m128i);
        let four = _mm_and_si128(if V < 2 { q } else { _mm_srli_epi16::<4>(q) }, _mm_set1_epi8(0x0f));
        let (d, m) = (_mm256_set1_ps(head[2 * C + V / 2]), _mm256_set1_ps(head[8 + 2 * C + V / 2]));
        [less_min(four, d, m), less_min(_mm_unpackhi_epi64(four, four), d, m)]
    }
}

impl Decode for Five {
    const BYTES: usize = 176;
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let (d, min) = (fp16(&b[0..2]), fp16(&b[2..4]));
        let (scales, qh, q) = (&b[4..16], &b[16..48], &b[48..176]);
        for j in 0..4 {
            let (sc, m) = scale_min_k4(2 * j, scales);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            let (sc, m) = scale_min_k4(2 * j + 1, scales);
            let (d2, m2) = (d * sc as f32, min * m as f32);
            let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
            for l in 0..32 {
                let fifth = |u: u8| if qh[l] & u != 0 { 16 } else { 0 };
                y[64 * j + l] = d1 * ((q[32 * j + l] & 0xF) + fifth(u1)) as f32 - m1;
                y[64 * j + 32 + l] = d2 * ((q[32 * j + l] >> 4) + fifth(u2)) as f32 - m2;
            }
        }
    }

    /// Q4_K's: the same 16 bytes at the block's start.
    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        Four::head(p)
    }

    /// Q4_K's chunk with the fifth bits: each code's four bits widened to 32, then 16 more in the
    /// lanes whose bit of qh is set; the code as a float is exact.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let q = p.add(48 + 32 * C);
        let q0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q as *const __m128i));
        let q1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q.add(16) as *const __m128i));
        let h0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(16) as *const __m128i));
        let h1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(32) as *const __m128i));
        let (low, sixteen) = (_mm512_set1_epi32(0x0f), _mm512_set1_epi32(16));
        let (bit1, bit2) = (_mm512_set1_epi32(1 << (2 * C)), _mm512_set1_epi32(2 << (2 * C)));
        let code = |four: __m512i, h: __m512i, bit: __m512i| _mm512_cvtepi32_ps(_mm512_mask_or_epi32(four, _mm512_test_epi32_mask(h, bit), four, sixteen));
        let (d1, m1) = (_mm512_set1_ps(head[2 * C]), _mm512_set1_ps(head[8 + 2 * C]));
        let (d2, m2) = (_mm512_set1_ps(head[2 * C + 1]), _mm512_set1_ps(head[9 + 2 * C]));
        [
            _mm512_fmsub_ps(d1, code(_mm512_and_si512(q0, low), h0, bit1), m1),
            _mm512_fmsub_ps(d1, code(_mm512_and_si512(q1, low), h1, bit1), m1),
            _mm512_fmsub_ps(d2, code(_mm512_srli_epi32::<4>(q0), h0, bit2), m2),
            _mm512_fmsub_ps(d2, code(_mm512_srli_epi32::<4>(q1), h1, bit2), m2),
        ]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        Four::factors(b)
    }

    #[inline(always)]
    unsafe fn head8(p: *const u8) -> [f32; 16] {
        Four::head8(p)
    }

    /// Q4_K's, each code's fifth bit (bit 2C + V / 2 of its byte of qh) moved to bit 4 of the byte
    /// by a shift of 16-bit words, which brings no other byte's bit there.
    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let q = _mm_loadu_si128(p.add(48 + 32 * C + 16 * (V % 2)) as *const __m128i);
        let h = _mm_loadu_si128(p.add(16 + 16 * (V % 2)) as *const __m128i);
        let four = _mm_and_si128(if V < 2 { q } else { _mm_srli_epi16::<4>(q) }, _mm_set1_epi8(0x0f));
        let bit = (2 * C + V / 2) as i32;
        let moved = if bit <= 4 { _mm_sll_epi16(h, _mm_cvtsi32_si128(4 - bit)) } else { _mm_srl_epi16(h, _mm_cvtsi32_si128(bit - 4)) };
        let code = _mm_or_si128(four, _mm_and_si128(moved, _mm_set1_epi8(0x10)));
        let (d, m) = (_mm256_set1_ps(head[2 * C + V / 2]), _mm256_set1_ps(head[8 + 2 * C + V / 2]));
        [less_min(code, d, m), less_min(_mm_unpackhi_epi64(code, code), d, m)]
    }
}

/// IQ4_XS's scale of sub-block `s` (0 to 7), less 32, from the block's scales_h and scales_l.
fn xs_scale(b: &[u8], s: usize) -> i32 {
    let high = u16::from_le_bytes([b[2], b[3]]);
    (((b[4 + s / 2] >> (4 * (s % 2))) & 0xf) as i32 | (((high >> (2 * s)) & 3) as i32) << 4) - 32
}

impl Decode for Xs {
    const BYTES: usize = 136;
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let d = fp16(&b[0..2]);
        let qs = &b[8..136];
        for s in 0..8 {
            let dl = d * xs_scale(b, s) as f32;
            for j in 0..16 {
                y[32 * s + j] = dl * LEVELS[(qs[16 * s + j] & 0xf) as usize];
                y[32 * s + 16 + j] = dl * LEVELS[(qs[16 * s + j] >> 4) as usize];
            }
        }
    }

    /// d * (scale - 32) of the eight sub-blocks in lanes 0 to 7: `xs_scale` for all eight at once,
    /// each lane its sub-block's four low bits and two high ones shifted down by a shift of its
    /// own, the integer exact as a float, times d (vcvtph2ps gives `half`'s value, a scale is never
    /// a NaN): `factors`' values.
    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        let d = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32))));
        let (high, low) = ((p.add(2) as *const u16).read_unaligned() as i32, (p.add(4) as *const u32).read_unaligned() as i32);
        let four = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(low), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), _mm256_set1_epi32(15));
        let two = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(high), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)), _mm256_set1_epi32(3));
        let scale = _mm256_sub_epi32(_mm256_or_si256(four, _mm256_slli_epi32::<4>(two)), _mm256_set1_epi32(32));
        let mut head = [0f32; 16];
        _mm256_storeu_ps(head.as_mut_ptr(), _mm256_mul_ps(_mm256_cvtepi32_ps(scale), d));
        head
    }

    /// Chunk C is sub-blocks 2C and 2C + 1: each one's low nibbles, then its high ones. Each
    /// sub-block's 16 values, its factor times each level (exact), are made once; a weight is a
    /// lookup in them by its code's byte widened to 32 bits, which reads its low four bits.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let levels = _mm512_loadu_ps(LEVELS.as_ptr());
        let q = p.add(8 + 32 * C);
        let qa = _mm512_cvtepu8_epi32(_mm_loadu_si128(q as *const __m128i));
        let qb = _mm512_cvtepu8_epi32(_mm_loadu_si128(q.add(16) as *const __m128i));
        let (a, b) = (_mm512_mul_ps(_mm512_set1_ps(head[2 * C]), levels), _mm512_mul_ps(_mm512_set1_ps(head[2 * C + 1]), levels));
        [
            _mm512_permutexvar_ps(qa, a),
            _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(qa), a),
            _mm512_permutexvar_ps(qb, b),
            _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(qb), b),
        ]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        let d = fp16(&b[0..2]);
        std::array::from_fn(|s| if s < 8 { d * xs_scale(b, s) as f32 } else { 0.0 })
    }

    /// `head`, which takes AVX2 and F16C only.
    #[inline(always)]
    unsafe fn head8(p: *const u8) -> [f32; 16] {
        Self::head(p)
    }

    /// Sub-block 2C + V / 2's 16 bytes, their low nibbles for V even and their high ones for V odd;
    /// the levels (whole numbers a signed byte holds) out of a lookup of bytes, times the factor.
    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let q = _mm_loadu_si128(p.add(8 + 32 * C + 16 * (V / 2)) as *const __m128i);
        let four = _mm_and_si128(if V % 2 == 0 { q } else { _mm_srli_epi16::<4>(q) }, _mm_set1_epi8(0x0f));
        let levels = _mm_shuffle_epi8(_mm_loadu_si128(LEVELS8.as_ptr() as *const __m128i), four);
        let factor = _mm256_set1_ps(head[2 * C + V / 2]);
        [signed8(levels, factor), signed8(_mm_unpackhi_epi64(levels, levels), factor)]
    }
}

impl Decode for Six {
    const BYTES: usize = 210;
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let d = fp16(&b[208..210]);
        for n in 0..2 {
            let (ql, qh, sc) = (&b[64 * n..], &b[128 + 32 * n..], &b[192 + 8 * n..]);
            let scale = |k: usize| d * sc[k] as i8 as f32;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                y[128 * n + l] = scale(is) * q1 as f32;
                y[128 * n + l + 32] = scale(is + 2) * q2 as f32;
                y[128 * n + l + 64] = scale(is + 4) * q3 as f32;
                y[128 * n + l + 96] = scale(is + 6) * q4 as f32;
            }
        }
    }

    /// d * scale[g] for the block's 16 groups of 16 weights.
    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p.add(208) as *const u16).read_unaligned() as i32)));
        let scales = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p.add(192) as *const __m128i)));
        let mut head = [0f32; 16];
        _mm512_storeu_ps(head.as_mut_ptr(), _mm512_mul_ps(scales, _mm512_set1_ps(d)));
        head
    }

    /// The 64 codes of a chunk are put together as bytes, 64 at a time: chunk C is quarters
    /// 2 (C % 2) and 2 (C % 2) + 1 of half C / 2, the low nibbles of the half's 64 ql bytes for
    /// C % 2 = 0 and the high ones for 1, each with its two bits of the half's 32 qh bytes; less
    /// 32, then widened 16 at a time.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let (n, pair) = (C / 2, C % 2);
        let ql = _mm512_loadu_si512(p.add(64 * n) as *const _);
        let qh = _mm256_loadu_si256(p.add(128 + 32 * n) as *const __m256i);
        let nibbles = _mm512_and_si512(if pair == 0 { ql } else { _mm512_srli_epi16::<4>(ql) }, _mm512_set1_epi8(0x0f));
        let (a, b) = if pair == 0 { (qh, _mm256_srli_epi16::<2>(qh)) } else { (_mm256_srli_epi16::<4>(qh), _mm256_srli_epi16::<6>(qh)) };
        let high = _mm512_and_si512(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b), _mm512_set1_epi8(3));
        let q = _mm512_sub_epi8(_mm512_or_si512(nibbles, _mm512_slli_epi16::<4>(high)), _mm512_set1_epi8(32));
        let g = 8 * n + 4 * pair; // the chunk's first group of 16
        [
            six(_mm512_castsi512_si128(q), head[g]),
            six(_mm512_extracti32x4_epi32::<1>(q), head[g + 1]),
            six(_mm512_extracti32x4_epi32::<2>(q), head[g + 2]),
            six(_mm512_extracti32x4_epi32::<3>(q), head[g + 3]),
        ]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        let d = fp16(&b[208..210]);
        std::array::from_fn(|g| d * b[192 + g] as i8 as f32)
    }

    /// `head` eight groups at a time.
    #[inline(always)]
    unsafe fn head8(p: *const u8) -> [f32; 16] {
        let d = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p.add(208) as *const u16).read_unaligned() as i32))));
        let scales = _mm_loadu_si128(p.add(192) as *const __m128i);
        let mut head = [0f32; 16];
        _mm256_storeu_ps(head.as_mut_ptr(), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(scales)), d));
        _mm256_storeu_ps(head.as_mut_ptr().add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_unpackhi_epi64(scales, scales))), d));
        head
    }

    /// `chunk`'s vector V, group 8 (C / 2) + 4 (C % 2) + V: its 16 ql bytes' nibbles and its 16
    /// qh bytes' two bits (moved by a shift of 16-bit words, which brings no other byte's bits
    /// to the two kept), put together as bytes as in `chunk`.
    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let (n, pair) = (C / 2, C % 2);
        let ql = _mm_loadu_si128(p.add(64 * n + 16 * V) as *const __m128i);
        let qh = _mm_loadu_si128(p.add(128 + 32 * n + 16 * (V % 2)) as *const __m128i);
        let nibbles = _mm_and_si128(if pair == 0 { ql } else { _mm_srli_epi16::<4>(ql) }, _mm_set1_epi8(0x0f));
        let high = _mm_and_si128(_mm_srl_epi16(qh, _mm_cvtsi32_si128((4 * pair + 2 * (V / 2)) as i32)), _mm_set1_epi8(3));
        let q = _mm_sub_epi8(_mm_or_si128(nibbles, _mm_slli_epi16::<4>(high)), _mm_set1_epi8(32));
        let factor = _mm256_set1_ps(head[8 * n + 4 * pair + V]);
        [signed8(q, factor), signed8(_mm_unpackhi_epi64(q, q), factor)]
    }
}

impl Decode for Two {
    const BYTES: usize = 84;
    /// d * scale of the sixteen sub-blocks, then dmin * min of the same.
    type Head = [f32; 32];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let (d, min) = (fp16(&b[80..82]), fp16(&b[82..84]));
        for n in 0..2 {
            let q = &b[16 + 32 * n..48 + 32 * n];
            for j in 0..4 {
                for half in 0..2 {
                    let sc = b[8 * n + 2 * j + half];
                    let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
                    for l in 16 * half..16 * half + 16 {
                        y[128 * n + 32 * j + l] = dl * ((q[l] >> (2 * j)) & 3) as f32 - ml;
                    }
                }
            }
        }
    }

    /// The 16 bytes' low nibbles times d, their high ones times dmin: each product exact.
    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 32] {
        let dm = _mm_cvtph_ps(_mm_cvtsi32_si128((p.add(80) as *const i32).read_unaligned())); // d, dmin, 0, 0
        let bytes = _mm_loadu_si128(p as *const __m128i);
        let nibbles = _mm_set1_epi8(0x0f);
        let scales = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(bytes, nibbles)));
        let mins = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(bytes), nibbles)));
        let mut head = [0f32; 32];
        _mm512_storeu_ps(head.as_mut_ptr(), _mm512_mul_ps(scales, _mm512_set1_ps(_mm_cvtss_f32(dm))));
        _mm512_storeu_ps(head.as_mut_ptr().add(16), _mm512_mul_ps(mins, _mm512_set1_ps(_mm_cvtss_f32(_mm_movehdup_ps(dm)))));
        head
    }

    /// Chunk C is the two bits 4 (C % 2) and the two above them of the 32 code bytes of half
    /// C / 2: vector V the lower pair of bits for V < 2 and the upper for 2 and 3, of the bytes 16
    /// (V % 2) on, which is sub-block 4C + V. Each weight by a fused multiply-subtract, the value
    /// `block`'s is (its product is exact).
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 32]) -> [__m512; 4] {
        let q = p.add(16 + 32 * (C / 2));
        let qa = _mm512_cvtepu8_epi32(_mm_loadu_si128(q as *const __m128i));
        let qb = _mm512_cvtepu8_epi32(_mm_loadu_si128(q.add(16) as *const __m128i));
        let three = _mm512_set1_epi32(3);
        let weights = |codes: __m512i, j: usize, v: usize| {
            let code = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srl_epi32(codes, _mm_cvtsi32_si128(2 * j as i32)), three));
            _mm512_fmsub_ps(_mm512_set1_ps(head[4 * C + v]), code, _mm512_set1_ps(head[16 + 4 * C + v]))
        };
        let j = 2 * (C % 2);
        [weights(qa, j, 0), weights(qb, j, 1), weights(qa, j + 1, 2), weights(qb, j + 1, 3)]
    }

    fn factors(b: &[u8]) -> [f32; 32] {
        let (d, min) = (fp16(&b[80..82]), fp16(&b[82..84]));
        std::array::from_fn(|g| if g < 16 { d * (b[g] & 0xF) as f32 } else { min * (b[g - 16] >> 4) as f32 })
    }

    /// `chunk`'s vector V: its 16 bytes' two bits (a shift of 16-bit words brings no other byte's
    /// bits to the two kept), then the fused multiply-subtract.
    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 32]) -> [__m256; 2] {
        let q = _mm_loadu_si128(p.add(16 + 32 * (C / 2) + 16 * (V % 2)) as *const __m128i);
        let j = 2 * (C % 2) + V / 2;
        let codes = _mm_and_si128(_mm_srl_epi16(q, _mm_cvtsi32_si128(2 * j as i32)), _mm_set1_epi8(3));
        let (d, m) = (_mm256_set1_ps(head[4 * C + V]), _mm256_set1_ps(head[16 + 4 * C + V]));
        [less_min(codes, d, m), less_min(_mm_unpackhi_epi64(codes, codes), d, m)]
    }
}

/// Q3_K's sixteen 6-bit scales as its 12 bytes hold them (ggml-quants.c dequantize_row_q3_K's
/// `aux`): scale g's low four bits are the low nibble of byte g for g < 8 and the high nibble of
/// byte g - 8 from there, its top two bits are bits 2 (g / 4) and the next of byte 8 + g % 4.
fn q3_scales(s: &[u8]) -> [u8; 16] {
    std::array::from_fn(|g| {
        let low = if g < 8 { s[g] & 0xF } else { s[g - 8] >> 4 };
        low | ((s[8 + g % 4] >> (2 * (g / 4))) & 3) << 4
    })
}

/// `q3_scales` four bytes to a word, as ggml unpacks them: the block's bytes 96 to 107 into the
/// sixteen scales, a byte each, in their order. Safety: p points to a block of Q3_K.
#[inline(always)]
unsafe fn q3_aux(p: *const u8) -> [u32; 4] {
    let word = |at: usize| (p.add(96 + at) as *const u32).read_unaligned();
    let (a, b, t) = (word(0), word(4), word(8));
    let (low, top) = (0x0f0f_0f0fu32, 0x0303_0303u32);
    [(a & low) | (t & top) << 4, (b & low) | ((t >> 2) & top) << 4, ((a >> 4) & low) | ((t >> 4) & top) << 4, ((b >> 4) & low) | ((t >> 6) & top) << 4]
}

impl Decode for Three {
    const BYTES: usize = 110;
    /// d * (scale - 32) of the sixteen sub-blocks.
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let d = fp16(&b[108..110]);
        let scales = q3_scales(&b[96..108]);
        let hm = &b[0..32];
        for n in 0..2 {
            let q = &b[32 + 32 * n..64 + 32 * n];
            for j in 0..4 {
                let m = 1u8 << (4 * n + j);
                for half in 0..2 {
                    let dl = d * (scales[8 * n + 2 * j + half] as i32 - 32) as f32;
                    for l in 16 * half..16 * half + 16 {
                        let code = ((q[l] >> (2 * j)) & 3) as i32 - if hm[l] & m != 0 { 0 } else { 4 };
                        y[128 * n + 32 * j + l] = dl * code as f32;
                    }
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p.add(108) as *const u16).read_unaligned() as i32)));
        let aux = q3_aux(p);
        let scales = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128(aux.as_ptr() as *const __m128i)), _mm512_set1_epi32(32));
        let mut head = [0f32; 16];
        _mm512_storeu_ps(head.as_mut_ptr(), _mm512_mul_ps(_mm512_cvtepi32_ps(scales), _mm512_set1_ps(d)));
        head
    }

    /// Q2_K's chunk with the third bits: vector V's codes are their two bits and, at bit 2, bit
    /// 4 (C / 2) + 2 (C % 2) + V / 2 of the 16 bytes of hmask at 16 (V % 2); less 4, then times
    /// the sub-block's factor, exact.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let n = C / 2;
        let wide = |at: *const u8| _mm512_cvtepu8_epi32(_mm_loadu_si128(at as *const __m128i));
        let (qa, qb, ha, hb) = (wide(p.add(32 + 32 * n)), wide(p.add(48 + 32 * n)), wide(p), wide(p.add(16)));
        let (three, one, four) = (_mm512_set1_epi32(3), _mm512_set1_epi32(1), _mm512_set1_epi32(4));
        let weights = |codes: __m512i, thirds: __m512i, j: usize, v: usize| {
            let low = _mm512_and_si512(_mm512_srl_epi32(codes, _mm_cvtsi32_si128(2 * j as i32)), three);
            let third = _mm512_and_si512(_mm512_srl_epi32(thirds, _mm_cvtsi32_si128((4 * n + j) as i32)), one);
            let code = _mm512_sub_epi32(_mm512_or_si512(low, _mm512_slli_epi32::<2>(third)), four);
            _mm512_mul_ps(_mm512_cvtepi32_ps(code), _mm512_set1_ps(head[4 * C + v]))
        };
        let j = 2 * (C % 2);
        [weights(qa, ha, j, 0), weights(qb, hb, j, 1), weights(qa, ha, j + 1, 2), weights(qb, hb, j + 1, 3)]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        let d = fp16(&b[108..110]);
        q3_scales(&b[96..108]).map(|s| d * (s as i32 - 32) as f32)
    }

    /// `head` eight sub-blocks at a time.
    #[inline(always)]
    unsafe fn head8(p: *const u8) -> [f32; 16] {
        let d = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p.add(108) as *const u16).read_unaligned() as i32))));
        let aux = q3_aux(p);
        let bytes = _mm_loadu_si128(aux.as_ptr() as *const __m128i);
        let eight = |q: __m128i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q), _mm256_set1_epi32(32))), d);
        let mut head = [0f32; 16];
        _mm256_storeu_ps(head.as_mut_ptr(), eight(bytes));
        _mm256_storeu_ps(head.as_mut_ptr().add(8), eight(_mm_unpackhi_epi64(bytes, bytes)));
        head
    }

    /// `chunk`'s vector V put together as bytes: the two bits, the third bit at bit 2, less 4.
    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let (n, j) = (C / 2, 2 * (C % 2) + V / 2);
        let q = _mm_loadu_si128(p.add(32 + 32 * n + 16 * (V % 2)) as *const __m128i);
        let h = _mm_loadu_si128(p.add(16 * (V % 2)) as *const __m128i);
        let low = _mm_and_si128(_mm_srl_epi16(q, _mm_cvtsi32_si128(2 * j as i32)), _mm_set1_epi8(3));
        let third = _mm_and_si128(_mm_srl_epi16(h, _mm_cvtsi32_si128((4 * n + j) as i32)), _mm_set1_epi8(1));
        let code = _mm_sub_epi8(_mm_or_si128(low, _mm_slli_epi16::<2>(third)), _mm_set1_epi8(4));
        let factor = _mm256_set1_ps(head[4 * C + V]);
        [signed8(code, factor), signed8(_mm_unpackhi_epi64(code, code), factor)]
    }
}

impl Decode for Twos {
    const BYTES: usize = 72;
    /// The four blocks' d, in its first four places.
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        for k in 0..4 {
            let (d, qs) = (fp16(&b[18 * k..18 * k + 2]), &b[18 * k + 2..18 * k + 18]);
            for j in 0..64 {
                y[64 * k + j] = (((qs[j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f32 * d;
            }
        }
    }

    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        Self::factors(std::slice::from_raw_parts(p, Self::BYTES))
    }

    /// Chunk C is block C of 64 weights: vector V is word V of its 16 code bytes, weight i of the
    /// vector at bits 2i and 2i + 1; less 1, then times d, exact.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let q = p.add(18 * C + 2);
        let shifts = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let d = _mm512_set1_ps(head[C]);
        let weights = |v: usize| {
            let word = _mm512_set1_epi32((q.add(4 * v) as *const i32).read_unaligned());
            let code = _mm512_sub_epi32(_mm512_and_si512(_mm512_srlv_epi32(word, shifts), _mm512_set1_epi32(3)), _mm512_set1_epi32(1));
            _mm512_mul_ps(_mm512_cvtepi32_ps(code), d)
        };
        [weights(0), weights(1), weights(2), weights(3)]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        std::array::from_fn(|k| if k < 4 { fp16(&b[18 * k..18 * k + 2]) } else { 0.0 })
    }

    /// `chunk`'s vector V, its word's low 16 bits and its high 16.
    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let word = _mm256_set1_epi32((p.add(18 * C + 2 + 4 * V) as *const i32).read_unaligned());
        let d = _mm256_set1_ps(head[C]);
        let part = |shifts: __m256i| {
            let code = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(word, shifts), _mm256_set1_epi32(3)), _mm256_set1_epi32(1));
            _mm256_mul_ps(_mm256_cvtepi32_ps(code), d)
        };
        [part(_mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)), part(_mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30))]
    }
}

/// Sixteen magnitudes, a byte each, times a factor, each negated where its bit of `signs` is set: the weights of
/// the IQ packings whose grids hold magnitudes, as ggml's product of the factor, the magnitude and -1 or 1.
#[inline(always)]
unsafe fn with_signs16(magnitudes: __m128i, factor: f32, signs: u16) -> __m512 {
    let x = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(magnitudes)), _mm512_set1_ps(factor));
    _mm512_castsi512_ps(_mm512_mask_xor_epi32(_mm512_castps_si512(x), signs, _mm512_castps_si512(x), _mm512_set1_epi32(i32::MIN)))
}

/// `with_signs16` on the AVX2 path, eight weights at a time: a byte of signs spread over its eight weights by a test
/// of each one's bit.
#[inline(always)]
unsafe fn with_signs8(magnitudes: __m128i, factor: f32, signs: u16) -> [__m256; 2] {
    let (factor, bits) = (_mm256_set1_ps(factor), _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128));
    let part = |q: __m128i, signs: i32| {
        let x = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q)), factor);
        let set = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(signs), bits), bits);
        _mm256_xor_ps(x, _mm256_castsi256_ps(_mm256_and_si256(set, _mm256_set1_epi32(i32::MIN))))
    };
    [part(magnitudes, signs as i32 & 255), part(_mm_unpackhi_epi64(magnitudes, magnitudes), signs as i32 >> 8)]
}

/// The eight signs of two 7-bit indices, the low 14 bits of `seven`, a bit a weight (ggml's ksigns_iq2xs: the
/// index and, as its eighth bit, what makes the count of its bits even).
#[inline(always)]
fn ksigns16(seven: u32) -> u16 {
    KSIGNS_IQ2XS[(seven & 127) as usize] as u16 | (KSIGNS_IQ2XS[(seven >> 7 & 127) as usize] as u16) << 8
}

/// A sub-block's 4-bit scale of IQ3_S, sub-block `s` of 32 weights (0 to 7), as its factor 1 + 2 scale.
fn iq3s_scale(b: &[u8], s: usize) -> f32 {
    (1 + 2 * ((b[106 + s / 2] >> (4 * (s % 2))) & 0xf)) as f32
}

/// The grid's entries of four codes of IQ3_S, the codes of weights 16 `v` on of sub-block `s` (v 0 or 1): each
/// code its byte of qs and, as its ninth bit, its bit of the sub-block's byte of qh. Sixteen magnitudes, a byte
/// each, in their order. Safety: p points to a block of IQ3_S.
#[inline(always)]
unsafe fn iq3s_codes(p: *const u8, s: usize, v: usize) -> __m128i {
    let (qs, qh) = (p.add(2 + 8 * s + 4 * v), *p.add(66 + s) as usize >> (4 * v));
    let grid: [u32; 4] = std::array::from_fn(|g| IQ3S_GRID[*qs.add(g) as usize | (qh >> g & 1) << 8]);
    _mm_loadu_si128(grid.as_ptr() as *const __m128i)
}

impl Decode for S3 {
    const BYTES: usize = 110;
    /// d * (1 + 2 scale) of the eight sub-blocks of 32 weights.
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let d = fp16(&b[0..2]);
        let (qs, qh, signs) = (&b[2..66], &b[66..74], &b[74..106]);
        for s in 0..8 {
            let db = d * iq3s_scale(b, s);
            for g in 0..8 {
                let grid = IQ3S_GRID[qs[8 * s + g] as usize | (qh[s] as usize >> g & 1) << 8].to_le_bytes();
                let sign = signs[4 * s + g / 2] >> (4 * (g % 2));
                for j in 0..4 {
                    y[32 * s + 4 * g + j] = db * grid[j] as f32 * if sign >> j & 1 != 0 { -1.0 } else { 1.0 };
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        Self::factors(std::slice::from_raw_parts(p, Self::BYTES))
    }

    /// Chunk C is sub-blocks 2C and 2C + 1, vector V weights 16 (V % 2) on of sub-block 2C + V / 2: four codes'
    /// magnitudes out of the grid, times the sub-block's factor (exact), then each weight's sign from its bit
    /// of the vector's two bytes of signs: the value `block`'s product with -1 or 1 has.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let weights = |v: usize| {
            let (s, half) = (2 * C + v / 2, v % 2);
            with_signs16(iq3s_codes(p, s, half), head[s], (p.add(74 + 4 * s + 2 * half) as *const u16).read_unaligned())
        };
        [weights(0), weights(1), weights(2), weights(3)]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        let d = fp16(&b[0..2]);
        std::array::from_fn(|s| if s < 8 { d * iq3s_scale(b, s) } else { 0.0 })
    }

    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let (s, half) = (2 * C + V / 2, V % 2);
        with_signs8(iq3s_codes(p, s, half), head[s], (p.add(74 + 4 * s + 2 * half) as *const u16).read_unaligned())
    }
}

/// A sub-block's word of IQ3_XXS's signs and scale, or of IQ2_XXS's (its second word): four 7-bit indices of
/// signs, a pair of codes' each, then the 4-bit scale.
#[inline(always)]
fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

impl Decode for Xxs3 {
    const BYTES: usize = 98;
    /// d * (0.5 + scale) * 0.5 of the eight sub-blocks of 32 weights.
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let d = fp16(&b[0..2]);
        let qs = &b[2..66];
        for s in 0..8 {
            let aux = word(b, 66 + 4 * s);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            for g in 0..8 {
                let grid = IQ3XXS_GRID[qs[8 * s + g] as usize].to_le_bytes();
                let sign = KSIGNS_IQ2XS[(aux >> (7 * (g / 2)) & 127) as usize] >> (4 * (g % 2));
                for j in 0..4 {
                    y[32 * s + 4 * g + j] = db * grid[j] as f32 * if sign >> j & 1 != 0 { -1.0 } else { 1.0 };
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        Self::factors(std::slice::from_raw_parts(p, Self::BYTES))
    }

    /// IQ3_S's chunk with this packing's grid, a code a byte, and its signs out of the sub-block's word: vector V's
    /// two indices of seven bits are 14 (V % 2) bits up.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let weights = |v: usize| {
            let (s, half) = (2 * C + v / 2, v % 2);
            let q = p.add(2 + 8 * s + 4 * half);
            let grid: [u32; 4] = std::array::from_fn(|g| IQ3XXS_GRID[*q.add(g) as usize]);
            let signs = ksigns16((p.add(66 + 4 * s) as *const u32).read_unaligned() >> (14 * half));
            with_signs16(_mm_loadu_si128(grid.as_ptr() as *const __m128i), head[s], signs)
        };
        [weights(0), weights(1), weights(2), weights(3)]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        let d = fp16(&b[0..2]);
        std::array::from_fn(|s| if s < 8 { d * (0.5 + (word(b, 66 + 4 * s) >> 28) as f32) * 0.5 } else { 0.0 })
    }

    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let (s, half) = (2 * C + V / 2, V % 2);
        let q = p.add(2 + 8 * s + 4 * half);
        let grid: [u32; 4] = std::array::from_fn(|g| IQ3XXS_GRID[*q.add(g) as usize]);
        let signs = ksigns16((p.add(66 + 4 * s) as *const u32).read_unaligned() >> (14 * half));
        with_signs8(_mm_loadu_si128(grid.as_ptr() as *const __m128i), head[s], signs)
    }
}

impl Decode for Xxs2 {
    const BYTES: usize = 66;
    /// d * (0.5 + scale) * 0.25 of the eight sub-blocks of 32 weights.
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let d = fp16(&b[0..2]);
        for s in 0..8 {
            let (codes, aux) = (&b[2 + 8 * s..6 + 8 * s], word(b, 6 + 8 * s));
            let db = d * (0.5 + (aux >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[codes[l] as usize].to_le_bytes();
                let sign = KSIGNS_IQ2XS[(aux >> (7 * l) & 127) as usize];
                for j in 0..8 {
                    y[32 * s + 8 * l + j] = db * grid[j] as f32 * if sign >> j & 1 != 0 { -1.0 } else { 1.0 };
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        Self::factors(std::slice::from_raw_parts(p, Self::BYTES))
    }

    /// Vector V of chunk C is two codes of eight weights of sub-block 2C + V / 2: bytes 2 (V % 2) and the next
    /// of its first word, each an entry of the grid of eight magnitudes; their signs as IQ3_XXS's.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let weights = |v: usize| {
            let (s, half) = (2 * C + v / 2, v % 2);
            let q = p.add(2 + 8 * s + 2 * half);
            let grid = [IQ2XXS_GRID[*q as usize], IQ2XXS_GRID[*q.add(1) as usize]];
            let signs = ksigns16((p.add(6 + 8 * s) as *const u32).read_unaligned() >> (14 * half));
            with_signs16(_mm_loadu_si128(grid.as_ptr() as *const __m128i), head[s], signs)
        };
        [weights(0), weights(1), weights(2), weights(3)]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        let d = fp16(&b[0..2]);
        std::array::from_fn(|s| if s < 8 { d * (0.5 + (word(b, 6 + 8 * s) >> 28) as f32) * 0.25 } else { 0.0 })
    }

    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let (s, half) = (2 * C + V / 2, V % 2);
        let q = p.add(2 + 8 * s + 2 * half);
        let grid = [IQ2XXS_GRID[*q as usize], IQ2XXS_GRID[*q.add(1) as usize]];
        let signs = ksigns16((p.add(6 + 8 * s) as *const u32).read_unaligned() >> (14 * half));
        with_signs8(_mm_loadu_si128(grid.as_ptr() as *const __m128i), head[s], signs)
    }
}

/// The 4-bit scale of run `g` of 16 weights (0 to 15) of IQ2_XS's and IQ2_S's eight bytes of scales at `at`, as its
/// factor 0.5 + scale.
fn iq2_scale(b: &[u8], at: usize, g: usize) -> f32 {
    0.5 + ((b[at + g / 2] >> (4 * (g % 2))) & 0xf) as f32
}

impl Decode for Xs2 {
    const BYTES: usize = 74;
    /// d * (0.5 + scale) * 0.25 of the sixteen runs of 16 weights.
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let d = fp16(&b[0..2]);
        for l in 0..32 {
            let q = u16::from_le_bytes([b[2 + 2 * l], b[3 + 2 * l]]);
            let db = d * iq2_scale(b, 66, l / 2) * 0.25;
            let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
            let sign = KSIGNS_IQ2XS[(q >> 9) as usize];
            for j in 0..8 {
                y[8 * l + j] = db * grid[j] as f32 * if sign >> j & 1 != 0 { -1.0 } else { 1.0 };
            }
        }
    }

    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        Self::factors(std::slice::from_raw_parts(p, Self::BYTES))
    }

    /// Vector V of chunk C is run 4C + V of 16 weights: two 16-bit words, each a code of nine bits into the
    /// grid of eight magnitudes and, above it, the 7-bit index of its eight signs.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let weights = |v: usize| {
            let g = 4 * C + v;
            let q = (p.add(2 + 4 * g) as *const [u16; 2]).read_unaligned();
            let grid = [IQ2XS_GRID[(q[0] & 511) as usize], IQ2XS_GRID[(q[1] & 511) as usize]];
            let signs = KSIGNS_IQ2XS[(q[0] >> 9) as usize] as u16 | (KSIGNS_IQ2XS[(q[1] >> 9) as usize] as u16) << 8;
            with_signs16(_mm_loadu_si128(grid.as_ptr() as *const __m128i), head[g], signs)
        };
        [weights(0), weights(1), weights(2), weights(3)]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        let d = fp16(&b[0..2]);
        std::array::from_fn(|g| d * iq2_scale(b, 66, g) * 0.25)
    }

    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let g = 4 * C + V;
        let q = (p.add(2 + 4 * g) as *const [u16; 2]).read_unaligned();
        let grid = [IQ2XS_GRID[(q[0] & 511) as usize], IQ2XS_GRID[(q[1] & 511) as usize]];
        let signs = KSIGNS_IQ2XS[(q[0] >> 9) as usize] as u16 | (KSIGNS_IQ2XS[(q[1] >> 9) as usize] as u16) << 8;
        with_signs8(_mm_loadu_si128(grid.as_ptr() as *const __m128i), head[g], signs)
    }
}

/// The grid's entries of the two codes of run `g` of 16 weights of IQ2_S: each code its byte of qs and, as its
/// bits 8 and 9, its two bits of the sub-block's byte of qh. Safety: p points to a block of IQ2_S.
#[inline(always)]
unsafe fn iq2s_codes(p: *const u8, g: usize) -> __m128i {
    let (q, qh) = (p.add(2 + 2 * g), *p.add(66 + g / 2) as usize >> (4 * (g % 2)));
    let grid = [IQ2S_GRID[*q as usize | (qh & 3) << 8], IQ2S_GRID[*q.add(1) as usize | (qh >> 2 & 3) << 8]];
    _mm_loadu_si128(grid.as_ptr() as *const __m128i)
}

impl Decode for S2 {
    const BYTES: usize = 82;
    /// d * (0.5 + scale) * 0.25 of the sixteen runs of 16 weights.
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let d = fp16(&b[0..2]);
        for l in 0..32 {
            let code = b[2 + l] as usize | (b[66 + l / 4] as usize >> (2 * (l % 4)) & 3) << 8;
            let db = d * iq2_scale(b, 74, l / 2) * 0.25;
            let (grid, sign) = (IQ2S_GRID[code].to_le_bytes(), b[34 + l]);
            for j in 0..8 {
                y[8 * l + j] = db * grid[j] as f32 * if sign >> j & 1 != 0 { -1.0 } else { 1.0 };
            }
        }
    }

    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        Self::factors(std::slice::from_raw_parts(p, Self::BYTES))
    }

    /// Vector V of chunk C is run 4C + V of 16 weights: two codes of ten bits, and a byte of signs each.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let weights = |v: usize| {
            let g = 4 * C + v;
            with_signs16(iq2s_codes(p, g), head[g], (p.add(34 + 2 * g) as *const u16).read_unaligned())
        };
        [weights(0), weights(1), weights(2), weights(3)]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        let d = fp16(&b[0..2]);
        std::array::from_fn(|g| d * iq2_scale(b, 74, g) * 0.25)
    }

    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let g = 4 * C + V;
        with_signs8(iq2s_codes(p, g), head[g], (p.add(34 + 2 * g) as *const u16).read_unaligned())
    }
}

/// Sixteen values of IQ1_S's grid (-1, 0 or 1, a signed byte each), each with its delta, times a factor: ggml's
/// dl * (grid + delta), the sum and the product both exact.
#[inline(always)]
unsafe fn with_delta16(values: __m128i, dl: f32, delta: __m512) -> __m512 {
    _mm512_mul_ps(_mm512_set1_ps(dl), _mm512_add_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(values)), delta))
}

/// `with_delta16` on the AVX2 path: the first eight values with the delta `first`, the last eight with `last`.
#[inline(always)]
unsafe fn with_delta8(values: __m128i, dl: f32, first: f32, last: f32) -> [__m256; 2] {
    let part = |q: __m128i, delta: f32| _mm256_mul_ps(_mm256_set1_ps(dl), _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), _mm256_set1_ps(delta)));
    [part(values, first), part(_mm_unpackhi_epi64(values, values), last)]
}

/// IQ1_S's delta of a sub-block from the top bit of its word of qh, or IQ1_M's of a code from bit 3 of its nibble.
#[inline(always)]
fn iq1_delta(minus: bool) -> f32 {
    if minus { -IQ1S_DELTA } else { IQ1S_DELTA }
}

/// The grid's entries of the two codes of run `g` of 16 weights of IQ1_S: each code its byte of qs and, as its
/// bits 8 to 10, its three bits of the sub-block's word of qh. Safety: p points to a block of IQ1_S.
#[inline(always)]
unsafe fn iq1s_codes(p: *const u8, g: usize) -> __m128i {
    let (q, qh) = (p.add(2 + 2 * g), (p.add(34 + 2 * (g / 2)) as *const u16).read_unaligned() as usize >> (6 * (g % 2)));
    let grid = [IQ1S_GRID[*q as usize | (qh & 7) << 8], IQ1S_GRID[*q.add(1) as usize | (qh >> 3 & 7) << 8]];
    _mm_loadu_si128(grid.as_ptr() as *const __m128i)
}

impl Decode for S1 {
    const BYTES: usize = 50;
    /// d * (2 scale + 1) of the eight sub-blocks of 32 weights, then their eight deltas.
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let head = Self::factors(b);
        for l in 0..32 {
            let qh = u16::from_le_bytes([b[34 + 2 * (l / 4)], b[35 + 2 * (l / 4)]]);
            let grid = IQ1S_GRID[b[2 + l] as usize | (qh as usize >> (3 * (l % 4)) & 7) << 8].to_le_bytes();
            for j in 0..8 {
                y[8 * l + j] = head[l / 4] * (grid[j] as i8 as f32 + head[8 + l / 4]);
            }
        }
    }

    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        Self::factors(std::slice::from_raw_parts(p, Self::BYTES))
    }

    /// Vector V of chunk C is run 4C + V of 16 weights, two codes of eleven bits into the grid of eight values.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let weights = |v: usize| {
            let s = 2 * C + v / 2;
            with_delta16(iq1s_codes(p, 4 * C + v), head[s], _mm512_set1_ps(head[8 + s]))
        };
        [weights(0), weights(1), weights(2), weights(3)]
    }

    fn factors(b: &[u8]) -> [f32; 16] {
        let d = fp16(&b[0..2]);
        std::array::from_fn(|i| {
            let qh = u16::from_le_bytes([b[34 + 2 * (i % 8)], b[35 + 2 * (i % 8)]]);
            if i < 8 { d * (2 * ((qh >> 12) & 7) + 1) as f32 } else { iq1_delta(qh & 0x8000 != 0) }
        })
    }

    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let s = 2 * C + V / 2;
        with_delta8(iq1s_codes(p, 4 * C + V), head[s], head[8 + s], head[8 + s])
    }
}

/// IQ1_M's d: an fp16 whose four nibbles are the top four bits of the block's four 16-bit words of scales.
fn iq1m_d(b: &[u8]) -> f32 {
    let sc = |k: usize| u16::from_le_bytes([b[48 + 2 * k], b[49 + 2 * k]]);
    half((sc(0) >> 12) | ((sc(1) >> 8) & 0x00f0) | ((sc(2) >> 4) & 0x0f00) | (sc(3) & 0xf000))
}

/// The grid's entries of the two codes of run `g` of 16 weights of IQ1_M, and the two codes' deltas: each code its
/// byte of qs and, as its bits 8 to 10, the low three bits of its nibble of the run's byte of qh, whose fourth bit
/// is the sign of the code's delta. Safety: p points to a block of IQ1_M.
#[inline(always)]
unsafe fn iq1m_codes(p: *const u8, g: usize) -> (__m128i, [f32; 2]) {
    let (q, qh) = (p.add(2 * g), *p.add(32 + g) as usize);
    let grid = [IQ1S_GRID[*q as usize | (qh & 7) << 8], IQ1S_GRID[*q.add(1) as usize | (qh >> 4 & 7) << 8]];
    (_mm_loadu_si128(grid.as_ptr() as *const __m128i), [iq1_delta(qh & 0x08 != 0), iq1_delta(qh & 0x80 != 0)])
}

impl Decode for M1 {
    const BYTES: usize = 56;
    /// d * (2 scale + 1) of the sixteen runs of 16 weights.
    type Head = [f32; 16];

    fn block(b: &[u8], y: &mut [f32; 256]) {
        let head = Self::factors(b);
        for l in 0..32 {
            let nibble = (b[32 + l / 2] >> (4 * (l % 2))) & 0xf;
            let grid = IQ1S_GRID[b[l] as usize | (nibble as usize & 7) << 8].to_le_bytes();
            for j in 0..8 {
                y[8 * l + j] = head[l / 2] * (grid[j] as i8 as f32 + iq1_delta(nibble & 8 != 0));
            }
        }
    }

    #[inline(always)]
    unsafe fn head(p: *const u8) -> [f32; 16] {
        Self::factors(std::slice::from_raw_parts(p, Self::BYTES))
    }

    /// Vector V of chunk C is run 4C + V of 16 weights: IQ1_S's, each of its two codes with a delta of its own.
    #[inline(always)]
    unsafe fn chunk<const C: usize>(p: *const u8, head: &[f32; 16]) -> [__m512; 4] {
        let weights = |v: usize| {
            let g = 4 * C + v;
            let (values, delta) = iq1m_codes(p, g);
            with_delta16(values, head[g], _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(delta[0]), _mm512_set1_ps(delta[1])))
        };
        [weights(0), weights(1), weights(2), weights(3)]
    }

    /// Run g's 3-bit scale: bits 6 (s % 2) + 3 (g % 2) on of word s / 2 of the scales, s = g / 2 its sub-block.
    fn factors(b: &[u8]) -> [f32; 16] {
        let d = iq1m_d(b);
        std::array::from_fn(|g| {
            let s = g / 2;
            let sc = u16::from_le_bytes([b[48 + 2 * (s / 2)], b[49 + 2 * (s / 2)]]);
            d * (2 * ((sc >> (6 * (s % 2) + 3 * (g % 2))) & 7) + 1) as f32
        })
    }

    #[inline(always)]
    unsafe fn eight<const C: usize, const V: usize>(p: *const u8, head: &[f32; 16]) -> [__m256; 2] {
        let g = 4 * C + V;
        let (values, delta) = iq1m_codes(p, g);
        with_delta8(values, head[g], delta[0], delta[1])
    }
}

/// The first 8 of 16 codes as bytes, d * code - m each by a fused multiply-subtract (Q2_K's, Q4_K's
/// and Q5_K's weights on the AVX2 path).
#[inline(always)]
unsafe fn less_min(codes: __m128i, d: __m256, m: __m256) -> __m256 {
    _mm256_fmsub_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(codes)), m)
}

/// The first 8 of 16 signed bytes as floats, times a factor: exact (Q6_K's and IQ4_XS's weights
/// on the AVX2 path).
#[inline(always)]
unsafe fn signed8(q: __m128i, factor: __m256) -> __m256 {
    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), factor)
}

/// 16 signed codes less 32 as floats, times their group's d * scale: exact.
#[inline(always)]
unsafe fn six(q: __m128i, scale: f32) -> __m512 {
    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)), _mm512_set1_ps(scale))
}

fn dequantize<K: Decode>(row: &[u8], out: &mut [f32]) {
    assert!(out.len() % 256 == 0 && row.len() == out.len() / 256 * K::BYTES, "a row of {} bytes is not {} weights", row.len(), out.len());
    let mut y = [0f32; 256];
    for (block, out) in row.chunks_exact(K::BYTES).zip(out.chunks_exact_mut(256)) {
        K::block(block, &mut y);
        out.copy_from_slice(&y);
    }
}

/// The 16 partial sums of a row added up: l + (l + 8), then l + (l + 4), l + (l + 2), l + (l + 1).
fn fold_plain(l: &[f32; 16]) -> f32 {
    let a: [f32; 8] = std::array::from_fn(|i| l[i] + l[i + 8]);
    let b: [f32; 4] = std::array::from_fn(|i| a[i] + a[i + 4]);
    let c = [b[0] + b[2], b[1] + b[3]];
    c[0] + c[1]
}

/// `fold_plain` of the 16 lanes.
#[inline(always)]
unsafe fn fold(v: __m512) -> f32 {
    let a = _mm256_add_ps(_mm512_castps512_ps256(v), _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v))));
    let b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
    let c = _mm_add_ps(b, _mm_movehl_ps(b, b));
    _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps::<0b01>(c, c)))
}

/// The scalar reference: each weight as `block` gives it, the 16 partial sums by `mul_add` (one
/// rounding, as the kernel's fused multiply-add), then `fold_plain`.
fn plain<K: Decode>(w: &[u8], x: &[f32], y: &mut [f32]) {
    assert!(!x.is_empty() && x.len() % 256 == 0 && w.len() == y.len() * x.len() / 256 * K::BYTES, "packed matrix and vector do not fit");
    let mut weights = [0f32; 256];
    for (row, out) in w.chunks_exact(x.len() / 256 * K::BYTES).zip(y) {
        let mut part = [0f32; 16];
        for (b, block) in row.chunks_exact(K::BYTES).enumerate() {
            K::block(block, &mut weights);
            for (j, w) in weights.iter().enumerate() {
                part[j % 16] = w.mul_add(x[256 * b + j], part[j % 16]);
            }
        }
        *out = fold_plain(&part);
    }
}

/// Chunk C of a block of each of R rows into each vector's 16 partial sums of that row, in order;
/// each piece of a vector loaded once for the R rows.
#[inline(always)]
unsafe fn add<K: Decode, const C: usize, const G: usize, const R: usize>(acc: &mut [[__m512; G]; R], p: &[*const u8; R], head: &[K::Head; R], x: &[*const f32; G], at: usize) {
    let mut w = [[_mm512_setzero_ps(); 4]; R];
    for k in 0..R {
        w[k] = K::chunk::<C>(p[k], &head[k]);
    }
    for i in 0..G {
        for v in 0..4 {
            let x = _mm512_loadu_ps(x[i].add(at + 64 * C + 16 * v));
            for k in 0..R {
                acc[k][i] = _mm512_fmadd_ps(w[k][v], x, acc[k][i]);
            }
        }
    }
}

/// The skeleton: rows `from` on of W, R at a time while R are left, for G vectors at once; each
/// block decoded once for all G, and each vector's sums through the same operations as G = 1, as
/// R = 1 and as `plain`. A partial sum is a chain of fused multiply-adds, each waiting on the one
/// before; R rows give R x G chains that do not wait on each other. Returns the first row left.
#[target_feature(enable = "avx512f,avx512bw,avx2,fma,f16c")]
unsafe fn rows<K: Decode, const G: usize, const R: usize>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]], from: usize) -> usize {
    let cols = xs[0].len();
    let (row, n) = (cols / 256 * K::BYTES, ys[0].len());
    let x: [*const f32; G] = std::array::from_fn(|i| xs[i].as_ptr());
    let mut r = from;
    while r + R <= n {
        let mut acc = [[_mm512_setzero_ps(); G]; R];
        // R rows read side by side are R streams, which the CPU's own prefetching does not follow
        // as it does one: the next R rows' bytes are asked for, a block of each a step, in order.
        let next = w.as_ptr().wrapping_add((r + R) * row);
        for b in 0..cols / 256 {
            if R > 1 {
                for line in (0..R * K::BYTES).step_by(64) {
                    _mm_prefetch::<_MM_HINT_T0>(next.wrapping_add(b * R * K::BYTES + line) as *const i8);
                }
            }
            let (mut p, mut head) = ([std::ptr::null(); R], [K::Head::default(); R]);
            for k in 0..R {
                p[k] = w.as_ptr().add((r + k) * row + b * K::BYTES);
                head[k] = K::head(p[k]);
            }
            add::<K, 0, G, R>(&mut acc, &p, &head, &x, 256 * b);
            add::<K, 1, G, R>(&mut acc, &p, &head, &x, 256 * b);
            add::<K, 2, G, R>(&mut acc, &p, &head, &x, 256 * b);
            add::<K, 3, G, R>(&mut acc, &p, &head, &x, 256 * b);
        }
        for k in 0..R {
            for i in 0..G {
                ys[i][r + k] = fold(acc[k][i]);
            }
        }
        r += R;
    }
    r
}

/// Every row of W: R at a time, then the rows left one at a time.
#[target_feature(enable = "avx512f,avx512bw,avx2,fma,f16c")]
unsafe fn by<K: Decode, const G: usize, const R: usize>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    let left = rows::<K, G, R>(w, xs, ys, 0);
    rows::<K, G, 1>(w, xs, ys, left);
}

/// The AVX2 path's `add`: `chunk`'s vector V of a block of each of R rows into each vector's 16
/// partial sums of that row, held as two vectors of 8 (partial sums 0 to 7, and 8 to 15).
#[inline(always)]
unsafe fn add8<K: Decode, const C: usize, const V: usize, const G: usize, const R: usize>(acc: &mut [[[__m256; 2]; G]; R], p: &[*const u8; R], head: &[K::Head; R], x: &[*const f32; G], at: usize) {
    let mut w = [[_mm256_setzero_ps(); 2]; R];
    for k in 0..R {
        w[k] = K::eight::<C, V>(p[k], &head[k]);
    }
    let at = at + 64 * C + 16 * V;
    for i in 0..G {
        let (low, high) = (_mm256_loadu_ps(x[i].add(at)), _mm256_loadu_ps(x[i].add(at + 8)));
        for k in 0..R {
            acc[k][i][0] = _mm256_fmadd_ps(w[k][0], low, acc[k][i][0]);
            acc[k][i][1] = _mm256_fmadd_ps(w[k][1], high, acc[k][i][1]);
        }
    }
}

/// `add8` for the four vectors of chunk C.
#[inline(always)]
unsafe fn chunk8<K: Decode, const C: usize, const G: usize, const R: usize>(acc: &mut [[[__m256; 2]; G]; R], p: &[*const u8; R], head: &[K::Head; R], x: &[*const f32; G], at: usize) {
    add8::<K, C, 0, G, R>(acc, p, head, x, at);
    add8::<K, C, 1, G, R>(acc, p, head, x, at);
    add8::<K, C, 2, G, R>(acc, p, head, x, at);
    add8::<K, C, 3, G, R>(acc, p, head, x, at);
}

/// `fold` of partial sums 0 to 7 and 8 to 15: the same additions.
#[inline(always)]
unsafe fn fold8(low: __m256, high: __m256) -> f32 {
    let a = _mm256_add_ps(low, high);
    let b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
    let c = _mm_add_ps(b, _mm_movehl_ps(b, b));
    _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps::<0b01>(c, c)))
}

/// `rows` on AVX2, FMA and F16C: each lane of a vector of 8 the chain of fused multiply-adds of the
/// same lane of `rows`' vectors of 16, and the same fold, so the same bits.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn rows8<K: Decode, const G: usize, const R: usize>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]], from: usize) -> usize {
    let cols = xs[0].len();
    let (row, n) = (cols / 256 * K::BYTES, ys[0].len());
    let x: [*const f32; G] = std::array::from_fn(|i| xs[i].as_ptr());
    let mut r = from;
    while r + R <= n {
        let mut acc = [[[_mm256_setzero_ps(); 2]; G]; R];
        let next = w.as_ptr().wrapping_add((r + R) * row);
        for b in 0..cols / 256 {
            if R > 1 {
                for line in (0..R * K::BYTES).step_by(64) {
                    _mm_prefetch::<_MM_HINT_T0>(next.wrapping_add(b * R * K::BYTES + line) as *const i8);
                }
            }
            let (mut p, mut head) = ([std::ptr::null(); R], [K::Head::default(); R]);
            for k in 0..R {
                let at = (r + k) * row + b * K::BYTES;
                p[k] = w.as_ptr().add(at);
                head[k] = K::head8(w[at..at + K::BYTES].as_ptr());
            }
            chunk8::<K, 0, G, R>(&mut acc, &p, &head, &x, 256 * b);
            chunk8::<K, 1, G, R>(&mut acc, &p, &head, &x, 256 * b);
            chunk8::<K, 2, G, R>(&mut acc, &p, &head, &x, 256 * b);
            chunk8::<K, 3, G, R>(&mut acc, &p, &head, &x, 256 * b);
        }
        for k in 0..R {
            for i in 0..G {
                ys[i][r + k] = fold8(acc[k][i][0], acc[k][i][1]);
            }
        }
        r += R;
    }
    r
}

/// `by` on AVX2.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn by8<K: Decode, const G: usize, const R: usize>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    let left = rows8::<K, G, R>(w, xs, ys, 0);
    rows8::<K, G, 1>(w, xs, ys, left);
}

/// Rows `tiled` and `tiled8` take at a time at most, a task's rows of gate and up in groups of as many.
const GROUP_MOST: usize = 32;

/// How a product of several vectors goes over the columns in tiles (`tiled`, `tiled8`): rows a
/// group, about how many bytes of the vectors a tile holds, the vectors a decode (at most 8), rows
/// side by side (1 or 2; the AVX2 path takes 1), and the least vectors that go so (fewer go as
/// `as_built` takes them).
#[derive(Clone, Copy, Debug)]
pub struct Tiles {
    pub group: usize,
    pub bytes: usize,
    pub per: usize,
    pub rows: usize,
    pub least: usize,
}

/// `$call` with `$g` a constant, the number of vectors `$n` from 1 to 8 (above 8: 8).
macro_rules! by_vectors {
    ($n:expr, $g:ident => $call:expr) => {
        match $n {
            1 => { const $g: usize = 1; $call }
            2 => { const $g: usize = 2; $call }
            3 => { const $g: usize = 3; $call }
            4 => { const $g: usize = 4; $call }
            5 => { const $g: usize = 5; $call }
            6 => { const $g: usize = 6; $call }
            7 => { const $g: usize = 7; $call }
            _ => { const $g: usize = 8; $call }
        }
    };
}

/// Blocks `blocks` of rows r to r + R into their accumulators `acc[..R]`, each block of a row
/// decoded once for the G vectors, through `rows`' operations in `rows`' order. Each block's
/// bytes `ahead` on are asked for: where this step's rows are read next.
#[inline(always)]
unsafe fn span<K: Decode, const G: usize, const R: usize>(acc: &mut [[__m512; G]], w: *const u8, row: usize, r: usize, blocks: std::ops::Range<usize>, ahead: usize, x: &[*const f32; G]) {
    let mut a: [[__m512; G]; R] = std::array::from_fn(|k| acc[k]);
    for b in blocks {
        let (mut p, mut head) = ([std::ptr::null(); R], [K::Head::default(); R]);
        for k in 0..R {
            p[k] = w.add((r + k) * row + b * K::BYTES);
            for line in (0..K::BYTES).step_by(64) {
                _mm_prefetch::<_MM_HINT_T0>(p[k].wrapping_add(ahead + line) as *const i8);
            }
            head[k] = K::head(p[k]);
        }
        add::<K, 0, G, R>(&mut a, &p, &head, x, 256 * b);
        add::<K, 1, G, R>(&mut a, &p, &head, x, 256 * b);
        add::<K, 2, G, R>(&mut a, &p, &head, x, 256 * b);
        add::<K, 3, G, R>(&mut a, &p, &head, x, 256 * b);
    }
    acc[..R].copy_from_slice(&a);
}

/// How far on from a block of tile t..end of a group's rows the same step reads next: `tile`
/// blocks on in the same row; after the group's last tile, the first tile of the row as far on in
/// the next group (a group of `bytes`); after the last group's last tile, nowhere (0: its own
/// bytes, which are in the cache), so that nothing past the matrix is asked for.
#[inline(always)]
fn ahead<K: Decode>(t: usize, end: usize, blocks: usize, tile: usize, bytes: usize, more: bool) -> usize {
    match (end < blocks, more) {
        (true, _) => tile * K::BYTES,
        (false, true) => bytes - t * K::BYTES,
        (false, false) => 0,
    }
}

/// Asks for the first tile of the first group's `m` rows, which no step before asked for.
#[inline(always)]
unsafe fn first_tile<K: Decode>(w: &[u8], row: usize, m: usize, tile: usize) {
    let bytes = tile.min(row / K::BYTES) * K::BYTES;
    for r in 0..m {
        for line in (0..bytes).step_by(64) {
            _mm_prefetch::<_MM_HINT_T0>(w.as_ptr().wrapping_add(r * row + line) as *const i8);
        }
    }
}

/// `rows`' operations for a group of rows at a time over tiles of the columns: for each tile,
/// each R rows of the group (then the rows left one at a time), each block of the tile in
/// ascending order, each vector, the operations of `rows`, a row and vector's 16 partial sums kept
/// from tile to tile. So each partial sum takes its products in the same order through the same
/// operations as in `rows` and `plain`, and every result has their bits (the test
/// `tiles_give_the_kernel_s_bits`). `rows` passes over all of every vector for each row: 8
/// vectors of 2,048 floats are 64 KB, twice a core's first-level cache; here a tile of the
/// vectors stays in that cache while the group's rows use it (results/quants.md, "The CPU's
/// K-quant experts over their columns in tiles"). The group's rows are as many streams, which
/// the CPU's own prefetching does not follow: each step asks for the bytes the same step of the
/// next tile, or of the next group, will read. `tile`: blocks a tile; `group`: rows, at most
/// GROUP_MOST.
#[target_feature(enable = "avx512f,avx512bw,avx2,fma,f16c")]
unsafe fn tiled<K: Decode, const G: usize, const R: usize>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]], group: usize, tile: usize) {
    let (cols, n) = (xs[0].len(), ys[0].len());
    let (blocks, row) = (cols / 256, cols / 256 * K::BYTES);
    let (group, tile) = (group.clamp(R, GROUP_MOST) / R * R, tile.clamp(1, blocks));
    let x: [*const f32; G] = std::array::from_fn(|i| xs[i].as_ptr());
    let mut acc = [[_mm512_setzero_ps(); G]; GROUP_MOST];
    first_tile::<K>(w, row, group.min(n), tile);
    for first in (0..n).step_by(group) {
        let m = group.min(n - first);
        acc[..m].fill([_mm512_setzero_ps(); G]);
        for t in (0..blocks).step_by(tile) {
            let end = (t + tile).min(blocks);
            let ahead = ahead::<K>(t, end, blocks, tile, m * row, first + m < n);
            let mut k = 0;
            while k + R <= m {
                span::<K, G, R>(&mut acc[k..], w.as_ptr(), row, first + k, t..end, ahead, &x);
                k += R;
            }
            while k < m {
                span::<K, G, 1>(&mut acc[k..], w.as_ptr(), row, first + k, t..end, ahead, &x);
                k += 1;
            }
        }
        for (k, a) in acc[..m].iter().enumerate() {
            for i in 0..G {
                ys[i][first + k] = fold(a[i]);
            }
        }
    }
}

/// `span` on AVX2: `rows8`'s operations, a row and vector's partial sums as two vectors of 8.
#[inline(always)]
unsafe fn span8<K: Decode, const G: usize, const R: usize>(acc: &mut [[[__m256; 2]; G]], w: &[u8], row: usize, r: usize, blocks: std::ops::Range<usize>, ahead: usize, x: &[*const f32; G]) {
    let mut a: [[[__m256; 2]; G]; R] = std::array::from_fn(|k| acc[k]);
    for b in blocks {
        let (mut p, mut head) = ([std::ptr::null(); R], [K::Head::default(); R]);
        for k in 0..R {
            let at = (r + k) * row + b * K::BYTES;
            p[k] = w.as_ptr().add(at);
            for line in (0..K::BYTES).step_by(64) {
                _mm_prefetch::<_MM_HINT_T0>(p[k].wrapping_add(ahead + line) as *const i8);
            }
            head[k] = K::head8(w[at..at + K::BYTES].as_ptr());
        }
        chunk8::<K, 0, G, R>(&mut a, &p, &head, x, 256 * b);
        chunk8::<K, 1, G, R>(&mut a, &p, &head, x, 256 * b);
        chunk8::<K, 2, G, R>(&mut a, &p, &head, x, 256 * b);
        chunk8::<K, 3, G, R>(&mut a, &p, &head, x, 256 * b);
    }
    acc[..R].copy_from_slice(&a);
}

/// `tiled` on AVX2, FMA and F16C: `rows8`'s operations in `tiled`'s order, so the same bits.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tiled8<K: Decode, const G: usize, const R: usize>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]], group: usize, tile: usize) {
    let (cols, n) = (xs[0].len(), ys[0].len());
    let (blocks, row) = (cols / 256, cols / 256 * K::BYTES);
    let (group, tile) = (group.clamp(R, GROUP_MOST) / R * R, tile.clamp(1, blocks));
    let x: [*const f32; G] = std::array::from_fn(|i| xs[i].as_ptr());
    let mut acc = [[[_mm256_setzero_ps(); 2]; G]; GROUP_MOST];
    first_tile::<K>(w, row, group.min(n), tile);
    for first in (0..n).step_by(group) {
        let m = group.min(n - first);
        acc[..m].fill([[_mm256_setzero_ps(); 2]; G]);
        for t in (0..blocks).step_by(tile) {
            let end = (t + tile).min(blocks);
            let ahead = ahead::<K>(t, end, blocks, tile, m * row, first + m < n);
            let mut k = 0;
            while k + R <= m {
                span8::<K, G, R>(&mut acc[k..], w, row, first + k, t..end, ahead, &x);
                k += R;
            }
            while k < m {
                span8::<K, G, 1>(&mut acc[k..], w, row, first + k, t..end, ahead, &x);
                k += 1;
            }
        }
        for (k, a) in acc[..m].iter().enumerate() {
            for i in 0..G {
                ys[i][first + k] = fold8(a[i][0], a[i][1]);
            }
        }
    }
}

/// The least row (columns) `many` puts in tiles, and each path's plan, sized by `kbench kqtiles`
/// on Qwen4-35B-A3B's experts in a core's cache, both of the core's threads at work (ns a block of
/// 256 weights and vector at 32 vectors; results/quants.md): on AVX-512 at 6 vectors a decode,
/// rows two side by side, the task's 32 rows a group and tiles of 12 KB of the vectors, Q4_K's
/// gate 9.4 for 17.0 as built, Q5_K's 12.6 for 21.5, IQ4_XS's 10.2 for 14.3 (4 vectors a decode
/// 10.2, 14.5 and 11.1); on AVX2 (one row at a time) Q4_K's 18.0 for 27.4, Q5_K's 16.2 for 22.1.
/// Up to 4 vectors (Q5_K's gate with 4: 13.2 for 12.4 as built), and the down's rows (512
/// columns: 16 KB of 8 vectors), the kernel as built was as fast or faster.
const TILES: usize = 2048;
const TILES_512: Tiles = Tiles { group: 32, bytes: 12 << 10, per: 6, rows: 2, least: 5 };
const TILES_AVX2: Tiles = Tiles { rows: 1, ..TILES_512 };

/// Whether the K-quants' products of several vectors go in tiles where the rows are wide: yes
/// unless KEYHOLE_TILES=0 (which turns IQ4_NL's tiles off too, mxfp4.rs).
fn tiles_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("KEYHOLE_TILES").map_or(true, |v| v != "0"))
}

/// The plan `many` takes on a path for these vectors, if they go in tiles.
fn plan(path: Simd, xs: &[&[f32]]) -> Option<Tiles> {
    let plan = match path {
        Simd::Avx512 => TILES_512,
        Simd::Avx2 => TILES_AVX2,
        Simd::Scalar => return None,
    };
    (tiles_on() && xs[0].len() >= TILES && xs.len() >= plan.least).then_some(plan)
}

/// ys[i] = W xs[i]: at most `plan.per` vectors at a time, the vectors in as few runs as that
/// allows and of sizes that differ by one at most, each run over the columns in tiles of about
/// `plan.bytes` of them (`tiled`, `tiled8`), where the vectors are at least `plan.least`; else
/// as `as_built` takes them. Every result is the same to the bit either way. The sizes checked;
/// the CPU has `path`'s instructions.
fn tiled_on<K: Decode>(path: Simd, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]], plan: Tiles) {
    if xs.len() < plan.least || path == Simd::Scalar {
        return as_built::<K>(path, w, xs, ys);
    }
    let runs = xs.len().div_ceil(plan.per.clamp(1, 8));
    let (mut xs, mut ys) = (xs, ys);
    for run in 0..runs {
        let size = xs.len() / (runs - run); // the longer runs last
        let (now, rest) = xs.split_at(size);
        let (out, left) = std::mem::take(&mut ys).split_at_mut(size);
        (xs, ys) = (rest, left);
        let (xs, ys) = (now, out);
        let tile = plan.bytes / (1024 * xs.len()); // a block is 1 KB of a vector
        // Safety: the CPU has the path's instructions, and the sizes were checked.
        unsafe {
            match (path, plan.rows) {
                (Simd::Avx512, 1) => by_vectors!(xs.len(), G => tiled::<K, G, 1>(w, xs, ys, plan.group, tile)),
                (Simd::Avx512, _) => by_vectors!(xs.len(), G => tiled::<K, G, 2>(w, xs, ys, plan.group, tile)),
                _ => by_vectors!(xs.len(), G => tiled8::<K, G, 1>(w, xs, ys, plan.group, tile)),
            }
        }
    }
}

/// KEYHOLE_KQ_ROWS=1: one row at a time for any count of vectors, as before rows side by side
/// (to compare; the same bits).
fn one_row() -> bool {
    static ONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONE.get_or_init(|| std::env::var_os("KEYHOLE_KQ_ROWS").is_some_and(|v| v == "1"))
}

/// The sizes of a product of several vectors, checked.
fn check<K: Decode>(w: &[u8], xs: &[&[f32]], ys: &[&mut [f32]]) {
    assert!(xs.len() == ys.len(), "as many outputs as inputs");
    for (x, y) in xs.iter().zip(ys.iter()) {
        assert!(!x.is_empty() && x.len() % 256 == 0 && x.len() == xs[0].len() && w.len() == y.len() * x.len() / 256 * K::BYTES, "packed matrix and vectors do not fit");
    }
}

fn many<K: Decode>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    check::<K>(w, xs, ys);
    on::<K>(simd(), w, xs, ys);
}

/// `many` by a plan, for kbench: None, `as_built`; Some(plan), `tiled_on`.
fn many_by<K: Decode>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]], plan: Option<Tiles>) {
    check::<K>(w, xs, ys);
    match plan {
        None => as_built::<K>(simd(), w, xs, ys),
        Some(plan) => tiled_on::<K>(simd(), w, xs, ys, plan),
    }
}

/// `many`'s products on the instructions `path`, which the CPU has (`simd` or the tests looked);
/// the sizes checked.
fn on<K: Decode>(path: Simd, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    if xs.is_empty() {
        return;
    }
    match plan(path, xs) {
        Some(plan) => tiled_on::<K>(path, w, xs, ys, plan),
        None => as_built::<K>(path, w, xs, ys),
    }
}

/// The products without tiles: every row over all of every vector, 8 vectors at a time.
fn as_built<K: Decode>(path: Simd, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    let one = one_row();
    for (xs, ys) in xs.chunks(8).zip(ys.chunks_mut(8)) {
        // Safety: the CPU has the path's instructions, and the sizes were checked.
        unsafe {
            match path {
                // Rows at once: 4 for one vector (4 chains), 2 for two to four (4 to 8), 1 for more.
                Simd::Avx512 => match (xs.len(), one) {
                    (1, false) => by::<K, 1, 4>(w, xs, ys),
                    (2, false) => by::<K, 2, 2>(w, xs, ys),
                    (3, false) => by::<K, 3, 2>(w, xs, ys),
                    (4, false) => by::<K, 4, 2>(w, xs, ys),
                    (1, true) => by::<K, 1, 1>(w, xs, ys),
                    (2, true) => by::<K, 2, 1>(w, xs, ys),
                    (3, true) => by::<K, 3, 1>(w, xs, ys),
                    (4, true) => by::<K, 4, 1>(w, xs, ys),
                    (5, _) => by::<K, 5, 1>(w, xs, ys),
                    (6, _) => by::<K, 6, 1>(w, xs, ys),
                    (7, _) => by::<K, 7, 1>(w, xs, ys),
                    _ => by::<K, 8, 1>(w, xs, ys),
                },
                // A row's sums are two chains a vector: 2 rows for one vector (4 chains), 1 for more.
                Simd::Avx2 => match (xs.len(), one) {
                    (1, false) => by8::<K, 1, 2>(w, xs, ys),
                    (1, true) => by8::<K, 1, 1>(w, xs, ys),
                    (2, _) => by8::<K, 2, 1>(w, xs, ys),
                    (3, _) => by8::<K, 3, 1>(w, xs, ys),
                    (4, _) => by8::<K, 4, 1>(w, xs, ys),
                    (5, _) => by8::<K, 5, 1>(w, xs, ys),
                    (6, _) => by8::<K, 6, 1>(w, xs, ys),
                    (7, _) => by8::<K, 7, 1>(w, xs, ys),
                    _ => by8::<K, 8, 1>(w, xs, ys),
                },
                Simd::Scalar => xs.iter().zip(ys.iter_mut()).for_each(|(x, y)| plain::<K>(w, x, y)),
            }
        }
    }
}

/// One expert of a call of `experts_many`: gate, up and down as the model file stores them (gate
/// and up `ff` rows of the model's width, down the width's rows of `ff`), each with its packing,
/// and the rows of x that it takes.
pub struct Expert<'a> {
    pub matrices: [(&'a [u8], Kq); 3],
    pub rows: Vec<usize>,
}

/// Buffers for `experts_many`: per (expert, input) pair a row of activations and of the width;
/// and the call's plan, kept from one call to the next, so that a call allocates nothing once
/// calls of its sizes have been made.
#[derive(Default)]
pub struct Many {
    act: Vec<f32>,
    up: Vec<f32>,
    pub out: Vec<f32>, // [pair][cols]
    plan: Vec<Plan>,   // [expert of the call]
    rows: Vec<usize>,  // [pair]: its row of x
    ready: Vec<AtomicUsize>, // [expert of the call]: chunks of its activations done
}

/// An expert of a call as its tasks take it.
struct Plan {
    matrices: [(usize, usize, Kq); 3], // each matrix's address, bytes and packing
    first: usize,                      // its first pair
    pairs: usize,
}

/// For the k-th (expert, input) pair in the order of `jobs`: work.out[k] = down(silu(gate x) *
/// (up x)), x being row `rows[i]` of `x` ([row][cols]); each expert's weights read once for all
/// of its inputs. silu(g) is g / (1 + exp(-g)), as cpu.rs's `Act::Silu`.
///
/// One call is cpu.rs's `experts_many` list of tasks: gate and up of an expert's rows with their
/// activations, then down, which waits for its expert's activations, each matrix in as many tasks
/// as the call has threads (cpu.rs `task_rows`); each row is one `gemv_many`, so every result is
/// what `gemv` gives it.
pub fn experts_many(cols: usize, ff: usize, jobs: &[Expert], x: &[f32], work: &mut Many) {
    experts_by(cols, ff, jobs.len(), |e| (jobs[e].matrices, &jobs[e].rows[..]), x, work)
}

/// `experts_many` on the `count` experts `job` gives (its matrices, and the rows of x it takes):
/// what cpu.rs calls, with no list of `Expert`s to make.
pub(crate) fn experts_by<'a>(cols: usize, ff: usize, count: usize, job: impl Fn(usize) -> ([(&'a [u8], Kq); 3], &'a [usize]), x: &[f32], work: &mut Many) {
    work.plan.clear();
    work.rows.clear();
    for e in 0..count {
        let (matrices, rows) = job(e);
        let [(gate, g), (up, u), (down, d)] = matrices;
        assert!(gate.len() == ff * g.row_bytes(cols) && up.len() == ff * u.row_bytes(cols) && down.len() == cols * d.row_bytes(ff), "an expert's matrices are not ff x cols, ff x cols and cols x ff");
        assert!(rows.iter().all(|&r| (r + 1) * cols <= x.len()), "an expert takes a row that x does not have");
        work.plan.push(Plan { matrices: matrices.map(|(m, kq)| (m.as_ptr() as usize, m.len(), kq)), first: work.rows.len(), pairs: rows.len() });
        work.rows.extend_from_slice(rows);
    }
    let pairs = work.rows.len();
    work.act.resize(pairs * ff, 0.0);
    work.up.resize(pairs * ff, 0.0);
    work.out.resize(pairs * cols, 0.0);
    if work.ready.len() < count {
        work.ready.resize_with(count, || AtomicUsize::new(0));
    }
    work.ready[..count].iter().for_each(|r| r.store(0, Relaxed));
    let (rows_in, rows_out) = (crate::cpu::task_rows(ff), crate::cpu::task_rows(cols));
    let (chunks_in, chunks_out) = (ff.div_ceil(rows_in), cols.div_ceil(rows_out));
    // The threads write disjoint rows of these, so they go as addresses.
    let (act, up, out) = (work.act.as_mut_ptr() as usize, work.up.as_mut_ptr() as usize, work.out.as_mut_ptr() as usize);
    let (plan, rows, ready) = (&work.plan, &work.rows, &work.ready);
    let half = count * chunks_in;
    crate::cpu::run(half + count * chunks_out, &|task| {
        let (e, now, len) = if task < half {
            let (e, c) = (task / chunks_in, task % chunks_in);
            (e, c * rows_in..(c * rows_in + rows_in).min(ff), ff)
        } else {
            let (e, c) = ((task - half) / chunks_out, (task - half) % chunks_out);
            (e, c * rows_out..(c * rows_out + rows_out).min(cols), cols)
        };
        let p = &plan[e];
        let part = |k: usize| {
            let (at, bytes, kq) = p.matrices[k];
            let row = kq.row_bytes(if k == 2 { ff } else { cols });
            // Safety: matrix k of the expert as `job` gave it, which outlives the call.
            let m = unsafe { std::slice::from_raw_parts(at as *const u8, bytes) };
            (&m[now.start * row..now.end * row], kq)
        };
        // The task's rows of pair i of its expert in a buffer of [pair][len]. Safety: rows `now` of
        // the expert's pairs, which no other task writes.
        let mine = |buffer: usize, i: usize| unsafe { std::slice::from_raw_parts_mut((buffer as *mut f32).add((p.first + i) * len + now.start), now.len()) };
        if task < half {
            let ((g, gk), (u, uk)) = (part(0), part(1));
            on_rows(p.pairs, |i| &x[rows[p.first + i] * cols..][..cols], |xs| {
                on_rows(p.pairs, |i| mine(act, i), |gates| {
                    on_rows(p.pairs, |i| mine(up, i), |ups| {
                        gk.gemv_many(g, xs, gates);
                        uk.gemv_many(u, xs, ups);
                        for (gate, up) in gates.iter_mut().zip(ups.iter()) {
                            for (a, u) in gate.iter_mut().zip(up.iter()) {
                                *a = *a / (1.0 + (-*a).exp()) * u;
                            }
                        }
                    })
                })
            });
            ready[e].fetch_add(1, Release);
        } else {
            while ready[e].load(Acquire) < chunks_in {
                spin_loop(); // its gate and up tasks were all taken before this one
            }
            let (d, dk) = part(2);
            // Safety: every task that writes these activations is done (ready).
            on_rows(p.pairs, |i| unsafe { std::slice::from_raw_parts((act as *const f32).add((p.first + i) * ff), ff) }, |acts| {
                on_rows(p.pairs, |i| mine(out, i), |ys| dk.gemv_many(d, acts, ys))
            });
        }
    });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use Kq::*;

    /// The paths of AVX-512 and AVX2 that this PC's CPU has, each checked whatever KEYHOLE_SIMD says: both
    /// where it has AVX-512, AVX2 alone where it has not (a Ryzen 9 5900X, `results/rx9070xt.md`), as
    /// `crate::simd` picks them.
    fn paths() -> Vec<Simd> {
        assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c"), "the tests are for a CPU with AVX2, FMA and F16C at least");
        match is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            true => vec![Simd::Avx512, Simd::Avx2],
            false => vec![Simd::Avx2],
        }
    }

    /// `gemv_many` on a path.
    fn many_on(kq: Kq, path: Simd, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
        by_kind!(kq, K => on::<K>(path, w, xs, ys))
    }

    pub(crate) fn random(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// An fp16 of the magnitudes a file's scales have (2^-14 to 2^-6) with a random sign and
    /// mantissa; every 16th a subnormal, every 61st zero, every 64th negative zero.
    fn scale_bits(next: &mut impl FnMut() -> u64, i: usize) -> u16 {
        let v = next();
        match i % 64 {
            0 => 0x8000,
            _ if i % 61 == 0 => 0,
            _ if i % 16 == 0 => (v as u16) & 0x83ff,
            _ => (v as u16 & 0x83ff) | ((1 + (v >> 16) % 9) as u16) << 10,
        }
    }

    /// `blocks` random blocks of `kq` as a file holds them: random codes, scales and minimums,
    /// with the edge cases mixed in (scale_bits; Q4_K's and Q5_K's 6-bit scales and minimums of 0
    /// and 63, a block with every scale zero; Q6_K's scales of -128, 0 and 127; IQ4_XS's scales of
    /// 0 and 63, a factor of -32 and of 31; Q2_K's scales and minimums all 0 and all 15; Q3_K's
    /// scales all 0 and all 63, its codes all -4 and all 3; Q2_0's codes all of one value).
    pub(crate) fn random_blocks(kq: Kq, blocks: usize, seed: u64) -> Vec<u8> {
        let mut next = random(seed);
        let mut w: Vec<u8> = (0..blocks * kq.block_bytes()).map(|_| next() as u8).collect();
        for (i, b) in w.chunks_exact_mut(kq.block_bytes()).enumerate() {
            match kq {
                Q4k | Q5k => {
                    let (d, dmin) = (scale_bits(&mut next, i), scale_bits(&mut next, i + 7));
                    b[0..2].copy_from_slice(&d.to_le_bytes());
                    b[2..4].copy_from_slice(&dmin.to_le_bytes());
                    match i % 11 {
                        3 => b[4..16].fill(0),
                        5 => b[4..16].fill(0xff),
                        _ => {}
                    }
                    if kq == Q5k && i % 13 == 4 {
                        b[16..48].fill(0xff); // every code's fifth bit
                    }
                }
                Q6k => {
                    b[208..210].copy_from_slice(&scale_bits(&mut next, i).to_le_bytes());
                    if i % 7 == 2 {
                        b[192..208].copy_from_slice(&[0x80, 0, 0x7f, 1, 0xff, 0x80, 0x7f, 0, 0x80, 0x80, 0x7f, 0x7f, 0, 0, 0xff, 1]);
                    }
                }
                Iq4xs => {
                    b[0..2].copy_from_slice(&scale_bits(&mut next, i).to_le_bytes());
                    match i % 11 {
                        3 => b[2..8].fill(0),    // every sub-block's factor d * -32
                        5 => b[2..8].fill(0xff), // d * 31
                        _ => {}
                    }
                }
                Q2k => {
                    let (d, dmin) = (scale_bits(&mut next, i), scale_bits(&mut next, i + 7));
                    b[80..82].copy_from_slice(&d.to_le_bytes());
                    b[82..84].copy_from_slice(&dmin.to_le_bytes());
                    match i % 11 {
                        3 => b[0..16].fill(0),
                        5 => b[0..16].fill(0xff),
                        _ => {}
                    }
                }
                Q3k => {
                    b[108..110].copy_from_slice(&scale_bits(&mut next, i).to_le_bytes());
                    match i % 11 {
                        3 => b[96..108].fill(0),    // every sub-block's factor d * -32
                        5 => b[96..108].fill(0xff), // d * 31
                        7 => b[0..96].fill(0),      // every code -4
                        9 => b[0..96].fill(0xff),   // every code 3
                        _ => {}
                    }
                }
                Iq3xxs | Iq2xxs => {
                    // The scales are the top four bits of each sub-block's last word: all 0 and all 15 among them.
                    b[0..2].copy_from_slice(&scale_bits(&mut next, i).to_le_bytes());
                    let last = if kq == Iq3xxs { 69 } else { 9 };
                    let step = if kq == Iq3xxs { 4 } else { 8 };
                    match i % 11 {
                        3 => (0..8).for_each(|s| b[last + step * s] &= 0x0f),
                        5 => (0..8).for_each(|s| b[last + step * s] |= 0xf0),
                        _ => {}
                    }
                }
                Iq2xs | Iq2s | Iq1s => {
                    // Their d; every 11th block's scales all 0, and every 11th's all ones (IQ1_S's word of a
                    // sub-block: the largest scale and a negative delta).
                    b[0..2].copy_from_slice(&scale_bits(&mut next, i).to_le_bytes());
                    let scales = match kq {
                        Iq2xs => 66..74,
                        Iq2s => 74..82,
                        _ => 34..50,
                    };
                    match i % 11 {
                        3 if kq == Iq1s => (0..8).for_each(|s| b[35 + 2 * s] &= 0x0f),
                        3 => b[scales].fill(0),
                        5 if kq == Iq1s => (0..8).for_each(|s| b[35 + 2 * s] |= 0xf0),
                        5 => b[scales].fill(0xff),
                        _ => {}
                    }
                }
                Iq1m => {
                    // Its d's four nibbles are the top four bits of the four words of scales.
                    let d = scale_bits(&mut next, i);
                    for k in 0..4 {
                        b[49 + 2 * k] = (b[49 + 2 * k] & 0x0f) | (((d >> (4 * k)) & 0xf) as u8) << 4;
                    }
                    match i % 11 {
                        3 => (0..4).for_each(|k| (b[48 + 2 * k], b[49 + 2 * k]) = (0, b[49 + 2 * k] & 0xf0)),
                        5 => (0..4).for_each(|k| (b[48 + 2 * k], b[49 + 2 * k]) = (0xff, b[49 + 2 * k] | 0x0f)),
                        _ => {}
                    }
                }
                Iq3s => {
                    b[0..2].copy_from_slice(&scale_bits(&mut next, i).to_le_bytes());
                    match i % 11 {
                        3 => b[106..110].fill(0),    // every sub-block's factor d
                        5 => b[106..110].fill(0xff), // 31 d
                        7 => b[74..106].fill(0xff),  // every weight negated
                        9 => b[66..74].fill(0xff),   // every code in the grid's upper half
                        _ => {}
                    }
                }
                Q20 => {
                    for k in 0..4 {
                        b[18 * k..18 * k + 2].copy_from_slice(&scale_bits(&mut next, 4 * i + k).to_le_bytes());
                        if (4 * i + k) % 13 < 4 {
                            b[18 * k + 2..18 * k + 18].fill([0x00, 0x55, 0xaa, 0xff][(4 * i + k) % 13]); // every code -1, 0, 1 or 2
                        }
                    }
                }
            }
        }
        w
    }

    pub(crate) fn input(n: usize, seed: u64) -> Vec<f32> {
        let mut next = random(seed);
        (0..n).map(|_| (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn decodes_blocks_by_hand() {
        // Q4_K: d = 1 (0x3c00), dmin = 0.5 (0x3800). Scales and minimums of 0 to 63, written as
        // get_scale_min_k4 reads them (sub-blocks 4 to 7 keep their low four bits in bytes 8 to
        // 11 and their top two bits in bytes 0 to 7, which these values all use).
        let (sc, mn): ([u8; 8], [u8; 8]) = ([1, 20, 33, 63, 17, 40, 58, 9], [0, 31, 62, 5, 48, 16, 63, 33]);
        let mut b = vec![0x00, 0x3c, 0x00, 0x38];
        let mut s = [0u8; 12];
        for j in 0..4 {
            s[j] = sc[j] | (sc[j + 4] >> 4) << 6;
            s[j + 4] = mn[j] | (mn[j + 4] >> 4) << 6;
            s[j + 8] = (sc[j + 4] & 15) | (mn[j + 4] & 15) << 4;
        }
        b.extend(s);
        let codes: Vec<u8> = (0..128).map(|i| (i % 16) as u8 | ((15 - i % 16) as u8) << 4).collect(); // byte i: low nibble i % 16, high 15 - i % 16
        let head = b.clone();
        b.extend(&codes);
        let mut y = vec![0f32; 256];
        Q4k.dequantize(&b, &mut y);
        for j in 0..256 {
            let (c, l) = (j / 64, j % 64);
            let (sub, code) = if l < 32 { (2 * c, l % 16) } else { (2 * c + 1, 15 - (l - 32) % 16) };
            assert_eq!(y[j], sc[sub] as f32 * code as f32 - 0.5 * mn[sub] as f32, "Q4_K weight {j}");
        }
        // Q5_K: Q4_K's head and codes, and fifth bits qh[l] = 37 l (mod 256): the low nibble of
        // byte l of chunk c takes bit 2c of qh[l], its high nibble bit 2c + 1.
        let qh: Vec<u8> = (0..32).map(|l| (37 * l) as u8).collect();
        let b5: Vec<u8> = [&head[..], &qh, &codes].concat();
        Q5k.dequantize(&b5, &mut y);
        for j in 0..256 {
            let (c, l) = (j / 64, j % 64);
            let (sub, code, bit) = if l < 32 { (2 * c, l % 16, (qh[l] >> (2 * c)) & 1) } else { (2 * c + 1, 15 - (l - 32) % 16, (qh[l - 32] >> (2 * c + 1)) & 1) };
            assert_eq!(y[j], sc[sub] as f32 * (code + 16 * bit as usize) as f32 - 0.5 * mn[sub] as f32, "Q5_K weight {j}");
        }
        // IQ4_XS: d = 0.5 (0x3800), sub-block s's 6-bit scale ls[s]; byte j of a sub-block's 16:
        // low nibble j, high 15 - j.
        let ls: [u8; 8] = [0, 63, 32, 1, 40, 17, 31, 33];
        let (mut high, mut low) = (0u16, [0u8; 4]);
        for (s, &v) in ls.iter().enumerate() {
            low[s / 2] |= (v & 15) << (4 * (s % 2));
            high |= ((v >> 4) as u16 & 3) << (2 * s);
        }
        let mut bx = vec![0x00, 0x38];
        bx.extend(high.to_le_bytes());
        bx.extend(low);
        bx.extend((0..128).map(|i| (i % 16) as u8 | ((15 - i % 16) as u8) << 4));
        Iq4xs.dequantize(&bx, &mut y);
        for j in 0..256 {
            let (s, l) = (j / 32, j % 32);
            let level = if l < 16 { LEVELS[l] } else { LEVELS[15 - (l - 16)] };
            assert_eq!(y[j], 0.5 * (ls[s] as f32 - 32.0) * level, "IQ4_XS weight {j}");
        }
        // Q6_K: d = 0.25 (0x3400), scale of group g: g - 8. Weight j's 6-bit code: j % 64.
        let mut b = vec![0u8; 210];
        for j in 0..256 {
            let (n, q, l, code) = (j / 128, j % 128 / 32, j % 32, (j % 64) as u8);
            let at = 64 * n + l + 32 * (q % 2);
            b[at] |= if q < 2 { code & 15 } else { (code & 15) << 4 };
            b[128 + 32 * n + l] |= (code >> 4) << (2 * q);
        }
        for g in 0..16 {
            b[192 + g] = (g as i8 - 8) as u8;
        }
        b[208..210].copy_from_slice(&0x3400u16.to_le_bytes());
        Q6k.dequantize(&b, &mut y);
        for j in 0..256 {
            assert_eq!(y[j], 0.25 * ((j / 16) as f32 - 8.0) * ((j % 64) as f32 - 32.0), "Q6_K weight {j}");
        }
        // Q2_K: d = 0.5 (0x3800), dmin = 0.25 (0x3400); sub-block g's scale g and minimum 15 - g.
        // Weight j's code: (j + j / 16) % 4, written where the layout puts weight j: half j / 128,
        // byte j % 32 of its 32, bits 2 (j % 128 / 32) and the next.
        let code2 = |j: usize| ((j + j / 16) % 4) as u8;
        let mut b = vec![0u8; 84];
        for g in 0..16 {
            b[g] = g as u8 | ((15 - g) as u8) << 4;
        }
        for j in 0..256 {
            b[16 + 32 * (j / 128) + j % 32] |= code2(j) << (2 * (j % 128 / 32));
        }
        b[80..84].copy_from_slice(&[0x00, 0x38, 0x00, 0x34]);
        Q2k.dequantize(&b, &mut y);
        for j in 0..256 {
            let g = j / 16;
            assert_eq!(y[j], 0.5 * g as f32 * code2(j) as f32 - 0.25 * (15 - g) as f32, "Q2_K weight {j}");
        }
        // Q3_K: d = 0.25; sub-block g's 6-bit scale 4g + 1 (factor 0.25 (4g - 31)). Weight j's code
        // (j + j / 16) % 8 - 4: its low two bits where Q2_K's are (the code bytes begin at byte
        // 32), its third bit at bit 4 (j / 128) + j % 128 / 32 of hmask[j % 32].
        let code3 = |j: usize| ((j + j / 16) % 8) as u8;
        let mut b = vec![0u8; 110];
        for j in 0..256 {
            let (n, q, l) = (j / 128, j % 128 / 32, j % 32);
            b[32 + 32 * n + l] |= (code3(j) & 3) << (2 * q);
            b[l] |= (code3(j) >> 2) << (4 * n + q);
        }
        for g in 0..16 {
            let scale = (4 * g + 1) as u8;
            match g < 8 {
                true => b[96 + g] |= scale & 15,
                false => b[96 + g - 8] |= (scale & 15) << 4,
            }
            b[104 + g % 4] |= (scale >> 4) << (2 * (g / 4));
        }
        b[108..110].copy_from_slice(&0x3400u16.to_le_bytes());
        Q3k.dequantize(&b, &mut y);
        for j in 0..256 {
            assert_eq!(y[j], 0.25 * (4 * (j / 16) as i32 - 31) as f32 * (code3(j) as i32 - 4) as f32, "Q3_K weight {j}");
        }
        // Q2_0: block k's d is 2^(k - 2); weight j of a block has the code (j + j / 4) % 4.
        let mut b = vec![0u8; 72];
        for k in 0..4 {
            b[18 * k..18 * k + 2].copy_from_slice(&[0x3400u16, 0x3800, 0x3c00, 0x4000][k].to_le_bytes());
            for j in 0..64 {
                b[18 * k + 2 + j / 4] |= (((j + j / 4) % 4) as u8) << (2 * (j % 4));
            }
        }
        Q20.dequantize(&b, &mut y);
        for j in 0..256 {
            let (k, l) = (j / 64, j % 64);
            assert_eq!(y[j], ((l + l / 4) % 4) as f32 * [0.25, 0.5, 1.0, 2.0][k] - [0.25, 0.5, 1.0, 2.0][k], "Q2_0 weight {j}");
        }
        // IQ3_S: d = 0.5; sub-block s's scale 2s + 1 (factor 0.5 (4s + 3)); the code of group g of four weights
        // (0 to 63) is 9 g + 5 (mod 512), its ninth bit in qh; weight j is negative where j % 3 is 0.
        let code = |g: usize| (9 * g + 5) % 512;
        let mut b = vec![0u8; 110];
        b[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for g in 0..64 {
            b[2 + g] = code(g) as u8;
            b[66 + g / 8] |= ((code(g) >> 8) as u8) << (g % 8);
        }
        for j in (0..256).step_by(3) {
            b[74 + j / 8] |= 1 << (j % 8);
        }
        for s in 0..8 {
            b[106 + s / 2] |= ((2 * s + 1) as u8) << (4 * (s % 2));
        }
        Iq3s.dequantize(&b, &mut y);
        for j in 0..256 {
            let magnitude = crate::kquant_grids::IQ3S_GRID[code(j / 4)].to_le_bytes()[j % 4] as f32;
            assert_eq!(y[j], 0.5 * (4 * (j / 32) + 3) as f32 * magnitude * if j % 3 == 0 { -1.0 } else { 1.0 }, "IQ3_S weight {j}");
        }
        // The signs of a 7-bit index, as the packings below hold them: the index and the bit that makes its count even.
        let signs = |seven: usize| seven | (seven.count_ones() as usize & 1) << 7;
        assert!((0..128).all(|i| crate::kquant_grids::KSIGNS_IQ2XS[i] as usize == signs(i)));
        // IQ3_XXS: d = 2; sub-block s's scale 15 - 2s (factor 2 (15.5 - 2s) / 2); the code of group g of four
        // weights is 7 g + 3 (mod 256); pair p of groups (0 to 31) has the 7-bit index of signs 5 p + 1 (mod 128).
        let (code, seven) = (|g: usize| (7 * g + 3) % 256, |p: usize| (5 * p + 1) % 128);
        let mut b = vec![0u8; 98];
        b[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
        for g in 0..64 {
            b[2 + g] = code(g) as u8;
        }
        for s in 0..8 {
            let word = (0..4).fold(((15 - 2 * s) as u32) << 28, |w, l| w | (seven(4 * s + l) as u32) << (7 * l));
            b[66 + 4 * s..70 + 4 * s].copy_from_slice(&word.to_le_bytes());
        }
        Iq3xxs.dequantize(&b, &mut y);
        for j in 0..256 {
            let magnitude = crate::kquant_grids::IQ3XXS_GRID[code(j / 4)].to_le_bytes()[j % 4] as f32;
            let minus = signs(seven(j / 8)) >> (j % 8) & 1 != 0;
            assert_eq!(y[j], (15.5 - 2.0 * (j / 32) as f32) * magnitude * if minus { -1.0 } else { 1.0 }, "IQ3_XXS weight {j}");
        }
        // IQ2_XXS: d = 2; sub-block s's scale s + 4 (factor 2 (s + 4.5) / 4); group l of eight weights (0 to 31)
        // has the code 11 l + 2 (mod 256) and the index of signs 9 l + 7 (mod 128).
        let (code, seven) = (|l: usize| (11 * l + 2) % 256, |l: usize| (9 * l + 7) % 128);
        let mut b = vec![0u8; 66];
        b[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
        for s in 0..8 {
            let word = (0..4).fold(((s + 4) as u32) << 28, |w, l| w | (seven(4 * s + l) as u32) << (7 * l));
            (0..4).for_each(|l| b[2 + 8 * s + l] = code(4 * s + l) as u8);
            b[6 + 8 * s..10 + 8 * s].copy_from_slice(&word.to_le_bytes());
        }
        Iq2xxs.dequantize(&b, &mut y);
        for j in 0..256 {
            let magnitude = crate::kquant_grids::IQ2XXS_GRID[code(j / 8)].to_le_bytes()[j % 8] as f32;
            let minus = signs(seven(j / 8)) >> (j % 8) & 1 != 0;
            assert_eq!(y[j], ((j / 32) as f32 + 4.5) / 2.0 * magnitude * if minus { -1.0 } else { 1.0 }, "IQ2_XXS weight {j}");
        }
        // IQ2_XS: d = 4; run g of 16 weights has the scale g (factor 4 (g + 0.5) / 4); group l of eight weights
        // (0 to 31) has the code 37 l + 9 (mod 512) and the index of signs 3 l + 2 (mod 128).
        let (code, seven) = (|l: usize| (37 * l + 9) % 512, |l: usize| (3 * l + 2) % 128);
        let mut b = vec![0u8; 74];
        b[0..2].copy_from_slice(&0x4400u16.to_le_bytes());
        for l in 0..32 {
            b[2 + 2 * l..4 + 2 * l].copy_from_slice(&((code(l) | seven(l) << 9) as u16).to_le_bytes());
        }
        (0..16).for_each(|g| b[66 + g / 2] |= (g as u8) << (4 * (g % 2)));
        Iq2xs.dequantize(&b, &mut y);
        for j in 0..256 {
            let magnitude = crate::kquant_grids::IQ2XS_GRID[code(j / 8)].to_le_bytes()[j % 8] as f32;
            let minus = signs(seven(j / 8)) >> (j % 8) & 1 != 0;
            assert_eq!(y[j], ((j / 16) as f32 + 0.5) * magnitude * if minus { -1.0 } else { 1.0 }, "IQ2_XS weight {j}");
        }
        // IQ2_S: d = 4; run g's scale 15 - g; group l's code 131 l + 7 (mod 1024), its bits 8 and 9 in qh; weight j
        // is negative where j % 5 is 0.
        let code = |l: usize| (131 * l + 7) % 1024;
        let mut b = vec![0u8; 82];
        b[0..2].copy_from_slice(&0x4400u16.to_le_bytes());
        for l in 0..32 {
            b[2 + l] = code(l) as u8;
            b[66 + l / 4] |= ((code(l) >> 8) as u8) << (2 * (l % 4));
        }
        (0..256).step_by(5).for_each(|j| b[34 + j / 8] |= 1 << (j % 8));
        (0..16).for_each(|g| b[74 + g / 2] |= ((15 - g) as u8) << (4 * (g % 2)));
        Iq2s.dequantize(&b, &mut y);
        for j in 0..256 {
            let magnitude = crate::kquant_grids::IQ2S_GRID[code(j / 8)].to_le_bytes()[j % 8] as f32;
            assert_eq!(y[j], (15.5 - (j / 16) as f32) * magnitude * if j % 5 == 0 { -1.0 } else { 1.0 }, "IQ2_S weight {j}");
        }
        // IQ1_S: d = 2; sub-block s's scale 7 - s (factor 2 (15 - 2s)), its delta negative for odd s; group l's code
        // 211 l + 30 (mod 2048), its bits 8 to 10 in the sub-block's word.
        let code = |l: usize| (211 * l + 30) % 2048;
        let mut b = vec![0u8; 50];
        b[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
        for s in 0..8 {
            let word = (0..4).fold(((7 - s) << 12 | (s % 2) << 15) as u16, |w, l| w | ((code(4 * s + l) >> 8) as u16) << (3 * l));
            b[34 + 2 * s..36 + 2 * s].copy_from_slice(&word.to_le_bytes());
            (0..4).for_each(|l| b[2 + 4 * s + l] = code(4 * s + l) as u8);
        }
        Iq1s.dequantize(&b, &mut y);
        for j in 0..256 {
            let (s, value) = (j / 32, crate::kquant_grids::IQ1S_GRID[code(j / 8)].to_le_bytes()[j % 8] as i8 as f32);
            assert_eq!(y[j], 2.0 * (15 - 2 * s) as f32 * (value + if s % 2 == 1 { -0.125 } else { 0.125 }), "IQ1_S weight {j}");
        }
        // IQ1_M: d = 0.5 (0x3800, a nibble in the top of each word of scales); run g's scale g % 8 (factor
        // 0.5 (2 (g % 8) + 1)); group l's code 97 l + 1000 (mod 2048) and a negative delta where l % 3 is 0.
        let code = |l: usize| (97 * l + 1000) % 2048;
        let mut b = vec![0u8; 56];
        for l in 0..32 {
            b[l] = code(l) as u8;
            b[32 + l / 2] |= ((code(l) >> 8) as u8 | if l % 3 == 0 { 8 } else { 0 }) << (4 * (l % 2));
        }
        for k in 0..4 {
            let word = (0..4).fold(((0x3800u16 >> (4 * k)) & 0xf) << 12, |w, i| w | (((4 * k + i) % 8) as u16) << (3 * i));
            b[48 + 2 * k..50 + 2 * k].copy_from_slice(&word.to_le_bytes());
        }
        Iq1m.dequantize(&b, &mut y);
        for j in 0..256 {
            let (g, l) = (j / 16, j / 8);
            let value = crate::kquant_grids::IQ1S_GRID[code(l)].to_le_bytes()[j % 8] as i8 as f32;
            assert_eq!(y[j], 0.5 * (2 * (g % 8) + 1) as f32 * (value + if l % 3 == 0 { -0.125 } else { 0.125 }), "IQ1_M weight {j}");
        }
    }

    #[test]
    fn the_fast_kernel_gives_the_reference_to_the_bit() {
        // Rows of one block (the last block is the first); the two models' experts' downs (2 and 4
        // blocks) and widths (8 and 12); the widest inputs (32). Each path, then as `simd` picks.
        for (kq, path) in Kq::ALL.into_iter().flat_map(|kq| paths().into_iter().map(move |p| (kq, Some(p))).chain([(kq, None)])) {
            for (rows, cols, seed) in [(3, 256, 1), (5, 512, 6), (17, 1024, 2), (6, 2048, 7), (9, 3072, 3), (4, 8192, 4)] {
                let w = random_blocks(kq, rows * cols / 256, seed);
                let x = input(cols, seed + 10);
                let (mut fast, mut reference) = (vec![0f32; rows], vec![0f32; rows]);
                match path {
                    Some(path) => many_on(kq, path, &w, &[&x], &mut [&mut fast]),
                    None => kq.gemv(&w, &x, &mut fast),
                }
                kq.gemv_plain(&w, &x, &mut reference);
                assert_eq!(bits(&fast), bits(&reference), "{kq:?} {path:?} {rows} x {cols}");
                // And both are W x for the weights `dequantize` gives, summed in f64.
                let mut weights = vec![0f32; rows * cols];
                for (row, out) in w.chunks_exact(kq.row_bytes(cols)).zip(weights.chunks_exact_mut(cols)) {
                    kq.dequantize(row, out);
                }
                let want: Vec<f64> = weights.chunks_exact(cols).map(|r| r.iter().zip(&x).map(|(w, x)| *w as f64 * *x as f64).sum()).collect();
                let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
                assert!(want.iter().zip(&fast).all(|(w, f)| (w - *f as f64).abs() <= 1e-5 * scale), "{kq:?}: {want:?} {fast:?}");
            }
        }
    }

    #[test]
    fn a_batch_gives_each_vector_its_own_bits() {
        // 7 rows: one run of 4 rows at once and 3 alone, or 3 of 2 and 1 alone; 1 to 8 vectors, and 11 (a pass of 8, one of 3).
        for (kq, count) in Kq::ALL.into_iter().flat_map(|kq| [1, 2, 3, 4, 5, 6, 7, 8, 11].map(|n| (kq, n))) {
            let (rows, cols) = (7, 1024);
            let w = random_blocks(kq, rows * cols / 256, 5);
            let xs: Vec<Vec<f32>> = (0..count).map(|i| input(cols, 20 + i as u64)).collect();
            let refs: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
            let mut got = vec![vec![0f32; rows]; xs.len()];
            let mut outs: Vec<&mut [f32]> = got.iter_mut().map(|y| y.as_mut_slice()).collect();
            kq.gemv_many(&w, &refs, &mut outs);
            let mut on_paths = vec![];
            for path in paths() {
                let mut ys = vec![vec![0f32; rows]; xs.len()];
                let mut outs: Vec<&mut [f32]> = ys.iter_mut().map(|y| y.as_mut_slice()).collect();
                many_on(kq, path, &w, &refs, &mut outs);
                on_paths.push((path, ys));
            }
            let mut threaded = vec![vec![0f32; rows]; xs.len()];
            let mut outs: Vec<&mut [f32]> = threaded.iter_mut().map(|y| y.as_mut_slice()).collect();
            kq.matmul(&w, &refs, &mut outs);
            for ((x, got), threaded) in xs.iter().zip(&got).zip(&threaded) {
                let mut want = vec![0f32; rows];
                kq.gemv_plain(&w, x, &mut want);
                assert_eq!(bits(&want), bits(got), "{kq:?}");
                assert_eq!(bits(&want), bits(threaded), "{kq:?} on the threads");
            }
            for (path, ys) in &on_paths {
                for (x, y) in xs.iter().zip(ys) {
                    let mut want = vec![0f32; rows];
                    kq.gemv_plain(&w, x, &mut want);
                    assert_eq!(bits(&want), bits(y), "{kq:?} {path:?} {count} vectors");
                }
            }
        }
    }

    /// `tiled_on` on a path.
    fn tiled_on_kq(kq: Kq, path: Simd, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]], plan: Tiles) {
        by_kind!(kq, K => tiled_on::<K>(path, w, xs, ys, plan))
    }

    /// The columns in tiles on each path, by plans whose groups divide neither the rows nor
    /// their tiles the blocks (37 rows of 8 blocks; groups of 1 to 32, tiles of 1 to 8 blocks; 1
    /// to 8 vectors a decode, rows one and two side by side), and as `gemv_many` takes them:
    /// each vector's results the reference's bits.
    #[test]
    fn tiles_give_the_kernel_s_bits() {
        let (rows, cols) = (37, 2048);
        let plans = [(16, 8 << 10, 4, 2), (5, 9 << 10, 3, 1), (32, 16 << 10, 8, 2), (1, 1, 8, 1), (7, 6 << 10, 2, 2), (32, 1 << 20, 1, 1), (3, 3 << 10, 1, 2)];
        for kq in Kq::ALL {
            let w = random_blocks(kq, rows * cols / 256, 12);
            let xs: Vec<Vec<f32>> = (0..11).map(|i| input(cols, 60 + i)).collect();
            let want: Vec<Vec<u32>> = xs
                .iter()
                .map(|x| {
                    let mut y = vec![0f32; rows];
                    kq.gemv_plain(&w, x, &mut y);
                    bits(&y)
                })
                .collect();
            for path in paths() {
                for count in [1, 2, 3, 4, 5, 8, 11] {
                    let refs: Vec<&[f32]> = xs[..count].iter().map(|x| x.as_slice()).collect();
                    let plans = plans.iter().map(|&(group, bytes, per, r)| Some(Tiles { group, bytes, per, rows: r, least: 1 }));
                    for plan in plans.chain([None]) {
                        let mut ys = vec![vec![0f32; rows]; count];
                        let mut outs: Vec<&mut [f32]> = ys.iter_mut().map(|y| y.as_mut_slice()).collect();
                        match plan {
                            Some(plan) => tiled_on_kq(kq, path, &w, &refs, &mut outs, plan),
                            None => many_on(kq, path, &w, &refs, &mut outs),
                        }
                        for (i, y) in ys.iter().enumerate() {
                            assert_eq!(bits(y), want[i], "{kq:?} {path:?} {plan:?} {count} vectors, vector {i}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_matrix_of_many_tasks_on_the_threads() {
        let (rows, cols) = (300, 512); // five tasks, the last of 44 rows
        let w = random_blocks(Q6k, rows * cols / 256, 8);
        let x = input(cols, 9);
        let (mut a, mut b) = (vec![0f32; rows], vec![0f32; rows]);
        Q6k.matmul(&w, &[&x], &mut [&mut a]);
        Q6k.gemv_plain(&w, &x, &mut b);
        assert_eq!(bits(&a), bits(&b));
    }

    /// Experts of the kinds the models' files hold (gate and up in one packing, down in its own)
    /// through `experts_many` against their three products and the activation one after another,
    /// to the bit: a call, then a smaller one and a larger one with the same buffers (which keep
    /// the first call's plan), an expert of 11 inputs among them (a task's rows of its pairs in a
    /// Vec, where up to 8 are on the stack).
    /// A matrix that ends with its last page and has no memory after it, as RAM keeps an expert of a file with a
    /// packing under 4 bits (store.rs, `rooms`): no path of any packing reads past its last byte, with one input
    /// or several, nor the plain path, nor a row's weights taken out. A read past it would end the test's process.
    #[test]
    fn no_path_reads_past_its_matrix() {
        let (rows, cols) = (3, 2048);
        let xs: Vec<Vec<f32>> = (0..9).map(|i| input(cols, 90 + i)).collect();
        for kq in Kq::ALL {
            let blocks = random_blocks(kq, rows * cols / 256, 77);
            let w = crate::store::ending_its_page(blocks.len());
            w.copy_from_slice(&blocks);
            for path in paths() {
                for count in [1, 2, 3, 5, 8, 9] {
                    let mut ys = vec![vec![0f32; rows]; count];
                    many_on(kq, path, w, &xs[..count].iter().map(|x| &x[..]).collect::<Vec<_>>(), &mut ys.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>());
                }
            }
            let (mut y, mut out) = (vec![0f32; rows], vec![0f32; cols]);
            kq.gemv_plain(w, &xs[0], &mut y);
            kq.dequantize(&w[w.len() - kq.row_bytes(cols)..], &mut out);
        }
    }

    #[test]
    fn experts_compute_their_three_products() {
        let (cols, ff) = (512, 256);
        let x: Vec<f32> = (0..3).flat_map(|r| input(cols, 40 + r)).collect();
        let kinds = [(Q4k, Q4k), (Q4k, Q6k), (Iq4xs, Q5k), (Q5k, Q6k), (Iq4xs, Q4k), (Q4k, Q5k), (Q6k, Q6k), (Q20, Q3k), (Q2k, Iq3s), (Iq3s, Q20), (Iq3xxs, Iq2xxs), (Iq2xxs, Iq3xxs), (Iq2xs, Iq2s), (Iq2s, Iq1s), (Iq1s, Iq1m), (Iq1m, Iq2xs)];
        let matrices: Vec<[(Vec<u8>, Kq); 3]> = kinds
            .iter()
            .enumerate()
            .map(|(e, &(gate, down))| [(random_blocks(gate, ff * cols / 256, 50 + 3 * e as u64), gate), (random_blocks(gate, ff * cols / 256, 51 + 3 * e as u64), gate), (random_blocks(down, cols * ff / 256, 52 + 3 * e as u64), down)])
            .collect();
        let eleven: Vec<usize> = (0..11).map(|i| (i * 2) % 3).collect();
        let calls = [
            vec![vec![0, 2], vec![1], vec![2, 0, 1], vec![1, 2], vec![0], vec![2, 1, 0], vec![1, 0]],
            vec![vec![1], vec![], vec![0, 2]],
            vec![vec![2], eleven.clone(), vec![0, 1], eleven.clone(), vec![1, 0, 2], vec![2, 2], vec![0]],
            vec![vec![], vec![1], vec![], vec![], vec![2], vec![], vec![0], vec![1, 0, 2], eleven, vec![2, 1], vec![0, 1], vec![2], vec![1, 2], vec![0], vec![2, 0], vec![1]],
        ];
        let mut work = Many::default();
        for rows in &calls {
            let used: Vec<usize> = (0..rows.len()).filter(|&e| !rows[e].is_empty()).collect();
            let jobs: Vec<Expert> = used.iter().map(|&e| Expert { matrices: [0, 1, 2].map(|p| (&matrices[e][p].0[..], matrices[e][p].1)), rows: rows[e].clone() }).collect();
            experts_many(cols, ff, &jobs, &x, &mut work);
            let mut pair = 0;
            for &e in &used {
                let m = &matrices[e];
                for &r in &rows[e] {
                    let (mut g, mut u, mut out) = (vec![0f32; ff], vec![0f32; ff], vec![0f32; cols]);
                    m[0].1.gemv_plain(&m[0].0, &x[r * cols..][..cols], &mut g);
                    m[1].1.gemv_plain(&m[1].0, &x[r * cols..][..cols], &mut u);
                    let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
                    m[2].1.gemv_plain(&m[2].0, &act, &mut out);
                    assert_eq!(bits(&out), bits(&work.out[pair * cols..][..cols]), "call of {} experts, pair {pair}", jobs.len());
                    pair += 1;
                }
            }
        }
    }

    /// The fixture of `lab/kquants.py fixture`: u32 matrices, then for each u32 type, rows and
    /// cols, the rows as the file stores them, x (f32), the lab's weights (f32, [row][col]) and
    /// its W x (f64).
    pub(crate) struct Fixture<'a>(pub &'a [u8]);

    impl<'a> Fixture<'a> {
        pub fn take(&self, at: &mut usize, n: usize) -> &'a [u8] {
            *at += n;
            &self.0[*at - n..*at]
        }
        pub fn word(&self, at: &mut usize) -> usize {
            u32::from_le_bytes(self.take(at, 4).try_into().unwrap()) as usize
        }
    }

    /// Real blocks of the model file, from the fixture `lab/kquants.py fixture` writes (its path
    /// in KEYHOLE_KQ_FIXTURE): the weights as the lab decodes them (numpy, as ggml), and the
    /// kernel's product against the reference to the bit and against the lab's f64 product.
    #[test]
    fn real_blocks_of_the_file() {
        let Some(path) = std::env::var_os("KEYHOLE_KQ_FIXTURE") else {
            println!("real_blocks_of_the_file: KEYHOLE_KQ_FIXTURE is not set; nothing checked");
            return;
        };
        let data = std::fs::read(&path).expect("the fixture");
        let (fixture, mut at) = (Fixture(&data), 0);
        let count = fixture.word(&mut at);
        let mut checked = 0;
        for _ in 0..count {
            let (typ, rows, cols) = (fixture.word(&mut at) as u32, fixture.word(&mut at), fixture.word(&mut at));
            let kq = Kq::of(typ).expect("a K-quant");
            let w = fixture.take(&mut at, rows * kq.row_bytes(cols)).to_vec();
            let x = crate::gguf::f32s(fixture.take(&mut at, cols * 4));
            let lab_weights = crate::gguf::f32s(fixture.take(&mut at, rows * cols * 4));
            let lab_y: Vec<f64> = fixture.take(&mut at, rows * 8).chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
            let mut weights = vec![0f32; rows * cols];
            for (row, out) in w.chunks_exact(kq.row_bytes(cols)).zip(weights.chunks_exact_mut(cols)) {
                kq.dequantize(row, out);
            }
            assert_eq!(bits(&weights), bits(&lab_weights), "{kq:?} {rows} x {cols}: the weights differ from the lab's");
            let (mut fast, mut reference) = (vec![0f32; rows], vec![0f32; rows]);
            kq.gemv(&w, &x, &mut fast);
            kq.gemv_plain(&w, &x, &mut reference);
            assert_eq!(bits(&fast), bits(&reference), "{kq:?} {rows} x {cols}");
            let scale = lab_y.iter().fold(0f64, |m, v| m.max(v.abs()));
            let worst = lab_y.iter().zip(&fast).map(|(l, f)| (l - *f as f64).abs()).fold(0f64, f64::max);
            assert!(worst <= 1e-5 * scale, "{kq:?} {rows} x {cols}: off the lab by {worst} of {scale}");
            // Against the size of the products summed (sum of |w x|), the scale of a sum's rounding.
            let sizes: Vec<f64> = weights.chunks_exact(cols).map(|r| r.iter().zip(&x).map(|(w, x)| (*w as f64 * *x as f64).abs()).sum()).collect();
            let rounding = lab_y.iter().zip(&fast).zip(&sizes).map(|((l, f), s)| (l - *f as f64).abs() / s).fold(0f64, f64::max);
            println!("  {kq:?} {rows} x {cols}: off the f64 product by {:.2e} of the largest, {rounding:.2e} of its row's sum of |w x| at most", worst / scale);
            checked += rows;
        }
        println!("real_blocks_of_the_file: {count} matrices, {checked} rows, the same bits as the reference and the lab's weights");
    }
}
