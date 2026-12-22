//! The GPU's kernels for the K-quants Q2_K to Q6_K, for IQ4_XS and for Q2_0 (kquants.rs), in WGSL: a
//! dense matrix's product for a step and for a batch, and the experts in VRAM for a run of
//! positions and, for a long batch, by expert; and how a matrix is laid out in VRAM for them.
//!
//! **Layout.** A Q4_K or Q5_K matrix is in VRAM as the file stores it: a block is 144 or 176
//! bytes, 9 or 11 vec4 of words. A Q6_K block's 210 bytes are not a whole number of vec4, so a
//! Q6_K matrix is split (`pack`): every block's 208 bytes of ql, qh and scales (13 vec4), then the
//! blocks' fp16 d, eight to a vec4. So is an IQ4_XS one's of 136: every block's 128 bytes of codes
//! (8 vec4), then the blocks' 8 bytes of d and scales, two to a vec4. Either way a matrix takes in
//! VRAM the bytes it takes in the file (`vram_bytes`; the split's tail is rounded up to 16 bytes,
//! which no matrix of the models' files needs). The packings of 2 and 3 bits are split likewise
//! (`split_of`): Q2_K's d and dmin, and Q2_0's four d, go after the blocks' codes, and a Q3_K block's
//! scales and d take a vec4 of their own, 16 bytes for the file's 14, so a Q3_K matrix takes 112
//! bytes a block in VRAM for the file's 110; so does an IQ3_S one, whose vec4 holds the codes'
//! ninth bits, the scales and d. An expert is its gate, up and down one after
//! another (`Layout`, `pack_expert`): Ornith-1.5-122B's 5,308,416 bytes with a Q4_K down and
//! 6,119,424 with a Q6_K one, Ornith-1.5-35B-A3B's 1,769,472 and 2,039,808; Qwen4-35B-A3B's
//! files of unsloth's (docs/quants.md) 1,703,936 to 2,301,952. Every size comes from the caller:
//! rows of any multiple of 256 weights.
//!
//! **One skeleton, a decode step a packing.** A row is cut into units of 32 weights, 8 a block. The
//! decode step (`Q4K`, `Q5K`, `Q6K`, `IQ4XS`, `Q2K`, `Q3K`, `Q2_0` and those of the IQ packings below 4 bits) is what differs by format: `unit` reads what a unit's weights need
//! (its codes and its sub-blocks' factors), `weights` gives its i-th vec4 of weights (i = 0 to
//! 7), each the f32 value ggml's dequantize_row gives, and `place` the vec4 of the row's input it
//! multiplies. The kernels (`PRODUCT`, `EXPERTS_IN`, `EXPERTS_OUT`) are written once and take
//! either step as text. Each sums a row the same way: 32 threads, thread k taking units k,
//! k + 32, ...; a unit's 8 vec4 of weights into the thread's sum by 4 fused multiply-adds each
//! (x, y, z, w), in order; then the 32 sums by halving (16, 8, 4, 2, 1). So a row has the same
//! bits in every kernel: a step's and a batch's products, and an expert's gate, up and down
//! whether computed for a run of positions or by expert. Down's sum over a position's experts is
//! a fused multiply-add per expert from zero, in the order of its picks: qwen4_kernels::many_sum's
//! on the pairs of a long batch.
//!
//! The CPU's kernels (kquants.rs) keep 16 sums a row: the two agree to the rounding of the order
//! of the sums, not to the bit, as the engine's other formats do.

use crate::kernels::ROUTED;
use crate::kquants::Kq;
use crate::qwen4_kernels::POS;

/// Rows of a matrix each workgroup of `experts_in` and of `experts_out` takes. Of 1, 2 and 4 each
/// (`kbench kqgpu`, a step's 8 picks, the same bits in every shape), gate and up at 1 and down at
/// 2 were the fastest for both files and both downs: 4.0 to 4.8% under both at 2.
pub const ROWS_IN: usize = 1;
pub const ROWS_OUT: usize = 2;
/// Rows each half of a workgroup of a dense batch's product takes, and positions a workgroup
/// takes. Of 1x8, 2x8, 4x8, 8x4, 2x16, 1x32 and 4x4 (`kbench kqgpu`, 64 positions, the same bits
/// in every shape), 8x4 and 4x4 were the fastest on both files' matrices, 8x4 by 15% on the 122B's
/// Q6_K one (results/kernels-kq.md).
pub const RB: usize = 8;
pub const TB: usize = 4;
/// The shape of `product` for a short run of `count` positions (2 to 8) of a matrix of `rows` rows
/// of `cols`: rows a half-workgroup and positions a workgroup. Measured on every product of
/// Ornith-1.5-35B-A3B's layers and its output matrix for runs of 2, 3, 4 and 8 (kbench kqshort):
/// a run of 2 reads the matrix at a step's pace with the step's kernel once a position (the second
/// position's reads come from the cache); a run of 3 to 8 decodes each unit once for 4 or 8 of its
/// positions, on as many rows a workgroup as leave the matrix enough workgroups. A token's
/// products took 7.15, 7.52, 7.63 and 8.11 ms for these runs in the kernel of 1 row and 8 positions,
/// and take 3.03, 3.53, 3.60 and 4.62 so: within 0.03 ms of each matrix in its fastest shape.
/// Runs of 5 and 6 of a matrix of 8,192 rows or more take 4 x 5 and 2 x 6, where 4 x 8 computed 8
/// positions for them: on UD-IQ4_XS's attn_qkv_gate (12,288 x 2,048 in Q5_K) 53.4 us to 48.3 a
/// run of 5, 53.9 to 51.1 a run of 6, and on its output matrix (248,320 x 2,048 in Q6_K) 966 to
/// 938 and 980 to 958 (kbench kqshort, the same bits in every shape).
pub fn run_shape(rows: usize, cols: usize, count: usize) -> (usize, usize) {
    match count {
        0..=2 if rows >= 65536 => (1, 2),
        0..=2 => (1, 1),
        3..=4 if rows >= 65536 => (8, 4),
        3..=4 if rows >= 4096 => (4, 4),
        3..=4 if rows >= 2048 && cols >= 2048 => (2, 2),
        3..=4 if cols <= 512 => (1, 4),
        3..=4 => (1, 1),
        5 if rows >= 8192 => (4, 5),
        6 if rows >= 8192 => (2, 6),
        _ if rows >= 8192 => (4, 8),
        _ if rows >= 2048 => (4, 4),
        _ if rows >= 1024 && cols >= 1024 => (2, 2),
        _ => (1, 4),
    }
}

/// The kernel of a batch (more than 8 positions) of a matrix of rows of `cols`: rows a
/// half-workgroup, positions a workgroup, and its workgroups in blocks of so many tiles of rows by
/// tiles of positions (`product_blocked`). Measured on every product of Ornith-1.5-35B-A3B's
/// layers for a piece of 1,354 positions (kbench kqlong): taken in the grid's order, 4 x 8 took
/// the piece's products 1,032 ms and 8 x 4 545, each tile of rows reading every position's input
/// again from the card's cache beyond its L2; in blocks, 4 x 8 took 407 ms, and 2 x 8 is faster on
/// rows of 512 inputs (552 us for 766 on the shared expert's down).
pub fn batch_shape(cols: usize) -> (usize, usize, usize, usize) {
    if cols <= 512 {
        (2, 8, 128, 16)
    } else {
        (4, 8, 64, 16)
    }
}

/// The same for a long batch by expert, whose columns are of up to TE pairs: 4x4. On
/// Qwen4-35B-A3B's experts in unsloth's packings (kbench kqmany, 1,024 positions, a layer's 8,192
/// pairs) a layer took 9.79, 7.78 and 8.58 ms with gate and up in IQ4_XS, Q4_K and Q5_K, for 4x8's
/// 11.63, 9.19 and 9.41 (8x4, 2x8, 2x4, 2x16 and the shapes of one row slower), the same bits.
/// Ornith-1.5-35B-A3B's experts took 4x8, where 8x4 made twice the columns and took 27% longer.
/// With the loop over a unit's vec4 written out (`unrolled`), which the driver did by itself at 4
/// pairs and not at 6 or 8, 4x6 is the fastest: 8.93, 7.56 and 8.43 ms a layer for 4x4's 10.44,
/// 8.28 and 8.83 in the same run, 4x8 9.34, 8.91 and 8.98 (218 registers), the same bits; a read
/// of an expert's bytes then serves 6 pairs where it served 4. `te`: 4 with KEYHOLE_KQ_UNROLL=0.
pub const RE: usize = 4;
pub const TE: usize = 6;

/// Pairs a column of the experts by expert: TE, or 4 with the loop as before (KEYHOLE_KQ_UNROLL=0).
pub fn te() -> usize {
    if std::env::var_os("KEYHOLE_KQ_UNROLL").is_some_and(|v| v == "0") { 4 } else { TE }
}

/// A run of pieces of a file's block, each a first byte and a count.
type Pieces = &'static [(usize, usize)];

/// How a block of a split packing lies in VRAM: its body, the pieces of the file's block that go
/// one after another into the matrix's first part, and its tails, areas that follow every block's
/// body one after another, each with its pieces of a block and the bytes a block takes in it: the
/// pieces' own bytes, or more where the kernel reads a block's as a whole vec4. An area is rounded
/// up to 16 bytes.
struct Split {
    body: Pieces,
    tails: &'static [(Pieces, usize)],
}

fn bytes_of(pieces: Pieces) -> usize {
    pieces.iter().map(|p| p.1).sum()
}

/// The split of a packing, None for one VRAM holds as stored. Q6_K's body is its first 208 bytes
/// and its tail its d; IQ4_XS's body its 128 bytes of codes from byte 8, its tail its first 8;
/// Q2_K's body its scales and codes and its tail its d and dmin; Q3_K's body its hmask and codes
/// and its tail its scales and d, in 16 bytes; Q2_0's body the 16 bytes of codes of each of its
/// four blocks of 64 weights and its tail their four d; IQ3_S's body its codes and its signs and
/// its tail the codes' ninth bits, its scales and its d, in 16 bytes; IQ3_XXS's, IQ2_XXS's and
/// IQ1_S's body all but their d, which is their tail; IQ2_XS's and IQ2_S's body their codes (and
/// signs), then an area of their scales (IQ2_S's with the codes' top bits before them) and one of
/// their d; IQ1_M's body its codes and nibbles, its tail its words of scales.
fn split_of(kq: Kq) -> Option<Split> {
    match kq {
        Kq::Q4k | Kq::Q5k => None,
        Kq::Q6k => Some(Split { body: &[(0, 208)], tails: &[(&[(208, 2)], 2)] }),
        Kq::Iq4xs => Some(Split { body: &[(8, 128)], tails: &[(&[(0, 8)], 8)] }),
        Kq::Q2k => Some(Split { body: &[(0, 80)], tails: &[(&[(80, 4)], 4)] }),
        Kq::Q3k => Some(Split { body: &[(0, 96)], tails: &[(&[(96, 14)], 16)] }),
        Kq::Q20 => Some(Split { body: &[(2, 16), (20, 16), (38, 16), (56, 16)], tails: &[(&[(0, 2), (18, 2), (36, 2), (54, 2)], 8)] }),
        Kq::Iq3s => Some(Split { body: &[(2, 64), (74, 32)], tails: &[(&[(66, 8), (106, 4), (0, 2)], 16)] }),
        Kq::Iq3xxs => Some(Split { body: &[(2, 96)], tails: &[(&[(0, 2)], 2)] }),
        Kq::Iq2xxs => Some(Split { body: &[(2, 64)], tails: &[(&[(0, 2)], 2)] }),
        Kq::Iq2xs => Some(Split { body: &[(2, 64)], tails: &[(&[(66, 8)], 8), (&[(0, 2)], 2)] }),
        Kq::Iq2s => Some(Split { body: &[(2, 64)], tails: &[(&[(66, 16)], 16), (&[(0, 2)], 2)] }),
        Kq::Iq1s => Some(Split { body: &[(2, 48)], tails: &[(&[(0, 2)], 2)] }),
        Kq::Iq1m => Some(Split { body: &[(0, 48)], tails: &[(&[(48, 8)], 8)] }),
    }
}

/// Bytes a matrix of `rows` rows of `cols` weights takes in VRAM: what it takes in the file (Q3_K
/// and IQ3_S: 112 bytes a block for the file's 110), with each of a split packing's tails rounded
/// up to 16 bytes.
pub fn vram_bytes(kq: Kq, rows: usize, cols: usize) -> usize {
    let blocks = rows * cols / 256;
    match split_of(kq) {
        None => blocks * kq.block_bytes(),
        Some(s) => blocks * bytes_of(s.body) + s.tails.iter().map(|&(_, stride)| (blocks * stride).div_ceil(16) * 16).sum::<usize>(),
    }
}

/// The pieces of a file's block one after another into `to`.
#[inline(always)]
fn gather(block: &[u8], pieces: Pieces, to: &mut [u8]) {
    let mut at = 0;
    for &(from, n) in pieces {
        to[at..at + n].copy_from_slice(&block[from..from + n]);
        at += n;
    }
}

/// `gather` undone: the pieces out of `from`, each into its place in the file's block.
#[inline(always)]
fn scatter(from: &[u8], pieces: Pieces, block: &mut [u8]) {
    let mut at = 0;
    for &(to, n) in pieces {
        block[to..to + n].copy_from_slice(&from[at..at + n]);
        at += n;
    }
}

/// A matrix as the file stores it (`src`, whole blocks) into its layout in VRAM (`dst`,
/// `vram_bytes` long).
pub fn pack(kq: Kq, src: &[u8], dst: &mut [u8]) {
    let blocks = src.len() / kq.block_bytes();
    assert!(src.len() == blocks * kq.block_bytes() && dst.len() == vram_bytes(kq, blocks, 256), "not whole blocks, or no room for them in VRAM's layout");
    match split_of(kq) {
        None => dst.copy_from_slice(src),
        Some(s) => {
            let body = bytes_of(s.body);
            let (bodies, mut rest) = dst.split_at_mut(blocks * body);
            for (file, b) in src.chunks_exact(kq.block_bytes()).zip(bodies.chunks_exact_mut(body)) {
                gather(file, s.body, b);
            }
            for &(pieces, stride) in s.tails {
                let (area, after) = rest.split_at_mut((blocks * stride).div_ceil(16) * 16);
                let own = bytes_of(pieces);
                for (file, t) in src.chunks_exact(kq.block_bytes()).zip(area.chunks_exact_mut(stride)) {
                    gather(file, pieces, t);
                    t[own..].fill(0);
                }
                area[blocks * stride..].fill(0);
                rest = after;
            }
        }
    }
}

/// Whether a load lays the matrices that `turns` allows turned (`turn`): on RDNA3's cards (crate::mma::floats::wanted; an RX
/// 7900 GRE measured), where a long piece's product of theirs is the shader's too and not the matrix units', whose kernels
/// know the file's order alone (`units`: the device has them). KEYHOLE_TURN=0: on none, as before; KEYHOLE_TURN=1: on any
/// card without units.
pub fn turning(vendor: u32, device: u32, units: bool) -> bool {
    let shaders = !units || crate::mma::way().floats;
    shaders && match std::env::var("KEYHOLE_TURN").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => crate::mma::floats::wanted(vendor, device),
    }
}

/// Rows a tile of a turned matrix has: the threads of a subgroup.
pub const TURN: usize = 64;

/// Whether a matrix of `rows` rows of `cols` weights in `kq` can lie turned (`turn`).
pub fn turns(kq: Kq, rows: usize, cols: usize) -> bool {
    kq == Kq::Q5k && rows % TURN == 0 && cols == 2048
}

/// The shapes of a turned matrix's product for runs of up to 1, 2, 4, 6 and 8 positions (step_shapes::LENGTHS), measured on
/// an RX 7900 GRE with UD-IQ4_XS's attn_qkv_gate, 12,288 x 2,048 in Q5_K (`kbench writes MODEL 7 only=q5k all`): 35.8, 37.8,
/// 38.5, 41.3 and 45.2 us, where the file's order takes 34.5, 37.4, 44.5, 50.6 and 50.7 in the shapes it has there.
pub const TURNED: [&str; 5] = ["m1x1x256/w4/t", "m2x1x1024/w16/t", "m4x1x1024/w16/t", "m6x1x512/w8/t", "m8x1x512/w8/t"];

/// A matrix in VRAM's layout (`pack`) turned: for each TURN rows, vec4 v of block b of all of them one after another, then
/// their next vec4. A subgroup whose threads take a row each and all the same unit (kquant_many.rs) then reads
/// consecutive bytes, where the rows' own lie a row apart, a thread's 16 bytes in a cache line of its own. The kernels find
/// their words by `turned`: the same weights, so the same bits.
pub fn turn(kq: Kq, rows: usize, cols: usize, src: &[u8]) -> Vec<u8> {
    let (blocks, vec4s) = (cols / 256, kq.block_bytes() / 16);
    assert!(turns(kq, rows, cols) && src.len() == rows * blocks * vec4s * 16, "a matrix that does not turn");
    let mut dst = vec![0; src.len()];
    for (from, to) in src.chunks_exact(TURN * blocks * vec4s * 16).zip(dst.chunks_exact_mut(TURN * blocks * vec4s * 16)) {
        for (i, vec4) in from.chunks_exact(16).enumerate() {
            let (r, at) = (i / (blocks * vec4s), i % (blocks * vec4s));
            to[(at * TURN + r) * 16..][..16].copy_from_slice(vec4);
        }
    }
    dst
}

/// A kernel's `source` for its matrix turned (`turn`): its `unit` finds a block's vec4 there.
pub fn turned(kq: Kq, source: String) -> String {
    assert!(kq == Kq::Q5k, "a packing whose matrices do not turn");
    let swaps = [("let at = m + (r * blocks + u / 8u) * 11u;", "let at = m + (r / 64u * blocks + u / 8u) * 704u + r % 64u; // turned"), ("w[at + 3u + a]", "w[at + (3u + a) * 64u]"), ("w[at + 1u + a % 2u]", "w[at + (1u + a % 2u) * 64u]")];
    swaps.iter().fold(source, |source, (from, to)| swap(&source, from, to))
}

/// `pack` undone: a matrix in VRAM's layout (`src`) back as the file stores it (`dst`).
pub fn unpack(kq: Kq, src: &[u8], dst: &mut [u8]) {
    let blocks = dst.len() / kq.block_bytes();
    assert!(dst.len() == blocks * kq.block_bytes() && src.len() == vram_bytes(kq, blocks, 256), "not whole blocks, or not their layout in VRAM");
    unpack_blocks(kq, src, blocks, dst, 0..blocks);
}

/// Blocks `range` of a matrix of `blocks` blocks in VRAM's layout (`src`, all of it) back as the
/// file stores them, into the same blocks of `dst` (the whole matrix as the file stores it).
pub fn unpack_blocks(kq: Kq, src: &[u8], blocks: usize, dst: &mut [u8], range: std::ops::Range<usize>) {
    let n = kq.block_bytes();
    match split_of(kq) {
        None => dst[range.start * n..range.end * n].copy_from_slice(&src[range.start * n..range.end * n]),
        Some(s) => {
            let body = bytes_of(s.body);
            for b in range.clone() {
                scatter(&src[b * body..][..body], s.body, &mut dst[b * n..][..n]);
            }
            let mut at = blocks * body;
            for &(pieces, stride) in s.tails {
                let own = bytes_of(pieces);
                for b in range.clone() {
                    scatter(&src[at + b * stride..][..own], pieces, &mut dst[b * n..][..n]);
                }
                at += (blocks * stride).div_ceil(16) * 16;
            }
        }
    }
}

/// Where an expert's matrices are in VRAM, in vec4 (16 bytes): gate at 0, up at `gate`, down at
/// 2 `gate`, the next expert at `expert`. Gate and up are `ff` rows of `cols`, down `cols` rows
/// of `ff`; gate and up have the same packing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Layout {
    pub gate: usize,
    pub expert: usize,
}

impl Layout {
    pub fn new(cols: usize, ff: usize, kinds: [Kq; 3]) -> Layout {
        assert!(kinds[0] == kinds[1] && cols % 256 == 0 && ff % 256 == 0, "gate and up of one packing, and rows of whole blocks");
        let gate = vram_bytes(kinds[0], ff, cols) / 16;
        Layout { gate, expert: 2 * gate + vram_bytes(kinds[2], cols, ff).div_ceil(16) }
    }

    /// Bytes of an expert in VRAM.
    pub fn bytes(&self) -> usize {
        16 * self.expert
    }

    /// The constants of `experts_in` and `experts_out` for this layout.
    pub fn constants(&self, cols: usize, ff: usize) -> [(&'static str, f64); 4] {
        [("COLS", cols as f64), ("FF", ff as f64), ("GATE", self.gate as f64), ("EXPERT", self.expert as f64)]
    }
}

/// An expert's three matrices as the file stores them, with their packings, into its place in
/// VRAM's layout (`dst`, `Layout::bytes` long).
pub fn pack_expert(matrices: [(&[u8], Kq); 3], cols: usize, ff: usize, dst: &mut [u8]) {
    let layout = Layout::new(cols, ff, matrices.map(|m| m.1));
    assert_eq!(dst.len(), layout.bytes(), "room for one expert");
    let (gate_up, down) = dst.split_at_mut(32 * layout.gate);
    let (gate, up) = gate_up.split_at_mut(16 * layout.gate);
    pack(matrices[0].1, matrices[0].0, gate);
    pack(matrices[1].1, matrices[1].0, up);
    let used = vram_bytes(matrices[2].1, cols, ff);
    pack(matrices[2].1, matrices[2].0, &mut down[..used]);
    down[used..].fill(0);
}

/// `pack_expert` undone, into the three matrices as the file stores them.
pub fn unpack_expert(src: &[u8], kinds: [Kq; 3], cols: usize, ff: usize, dst: [&mut [u8]; 3]) {
    let layout = Layout::new(cols, ff, kinds);
    assert_eq!(src.len(), layout.bytes(), "one expert");
    let [gate, up, down] = dst;
    unpack(kinds[0], &src[..16 * layout.gate], gate);
    unpack(kinds[1], &src[16 * layout.gate..32 * layout.gate], up);
    unpack(kinds[2], &src[32 * layout.gate..][..vram_bytes(kinds[2], cols, ff)], down);
}

/// c + a·b as four fused multiply-adds in a fixed order (qwen4_kernels's DOT4).
pub(crate) const DOT4: &str = r#"
fn dot4(a: vec4<f32>, b: vec4<f32>, c: f32) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, c))));
}
"#;

/// Q4_K's decode step. Unit a (0 to 7) of a block is its code vec4 1 + a: chunk a / 2 of 64
/// weights, bytes 16 (a % 2) to 16 (a % 2) + 15 of its 32; their low nibbles are weights
/// 64 (a / 2) + 16 (a % 2) + 0..15 (sub-block 2 (a / 2)), their high nibbles the same + 32
/// (sub-block 2 (a / 2) + 1).
const Q4K: &str = r#"
// Q4_K as the file stores it: a block is 9 vec4 of words, d and dmin (word 0, two fp16), the 12
// bytes of 6-bit scales and minimums (words 1 to 3), then 128 bytes of codes (vec4 1 to 8).
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 9u;
}

struct Unit {
    q: vec4<u32>,   // the unit's 16 bytes of codes
    d: vec2<f32>,   // d * scale of the sub-blocks of its low and of its high nibbles
    m: vec2<f32>,   // dmin * min of the same
}

// get_scale_min_k4 (ggml-quants.c) of sub-block j, from the block's words 1 to 3.
fn scale_min(h: vec4<u32>, j: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(extractBits(h.y, 8u * j, 6u), extractBits(h.z, 8u * j, 6u));
    }
    let i = 8u * (j - 4u);
    return vec2<u32>(extractBits(h.w, i, 4u) | (extractBits(h.y, i + 6u, 2u) << 4u), extractBits(h.w, i + 4u, 4u) | (extractBits(h.z, i + 6u, 2u) << 4u));
}

// Unit u of row r of the matrix at vec4 m (`rows` rows of `blocks` blocks).
fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let at = m + (r * blocks + u / 8u) * 9u;
    let h = w[at];
    let dm = unpack2x16float(h.x);
    let s = u % 8u / 2u * 2u;
    let lo = scale_min(h, s);
    let hi = scale_min(h, s + 1u);
    return Unit(w[at + 1u + u % 8u], dm.x * vec2<f32>(f32(lo.x), f32(hi.x)), dm.y * vec2<f32>(f32(lo.y), f32(hi.y)));
}

// The unit's weights 4i to 4i + 3: the low nibbles of word i for i < 4, then the high nibbles of
// word i - 4; each (d * scale) * code - dmin * min, the product exact, so one rounding as ggml's.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let high = i / 4u;
    let q = vec4<f32>(unpack4xU8((n.q[i % 4u] >> (4u * high)) & 0x0f0f0f0fu));
    return fma(vec4<f32>(n.d[high]), q, vec4<f32>(-n.m[high]));
}

// The vec4 of the row's input that the unit's weights 4i to 4i + 3 multiply.
fn place(u: u32, i: u32) -> u32 {
    let a = u % 8u;
    return u / 8u * 64u + a / 2u * 16u + a % 2u * 4u + i / 4u * 8u + i % 4u;
}
"#;

/// Q6_K's decode step. Unit a (0 to 7) of a block is its ql vec4 a: half a / 4 of the block,
/// ql bytes 16 (a % 4) to 16 (a % 4) + 15 of the half's 64. Their low nibbles are weights
/// 32 q + 16 (a % 2) + 0..15 of the half (q = 0 for a % 4 < 2, else 1), their high nibbles those
/// of quarter q + 2, and the top two bits of both are in the half's qh bytes 16 (a % 2) + 0..15,
/// at bits 2q and 2q + 4.
const Q6K: &str = r#"
// Q6_K as `pack` lays it out: every block's ql (vec4 0 to 7), qh (8 to 11) and 16 signed scales
// (12), 13 vec4 a block; then the blocks' fp16 d, eight to a vec4.
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 13u + (rows * blocks + 7u) / 8u;
}

struct Unit {
    ql: vec4<u32>,  // the unit's 16 bytes of ql
    qh: vec4<u32>,  // the 16 bytes of qh that hold their top bits
    s: vec2<f32>,   // d * scale of the groups of 16 of its low and of its high nibbles
    shift: u32,     // where the low nibbles' top bits are in a qh byte; the high nibbles' are 4 further
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let b = r * blocks + u / 8u;
    let at = m + b * 13u;
    let a = u % 8u;
    let q = select(1u, 0u, a % 4u < 2u);
    let d = unpack2x16float(w[m + rows * blocks * 13u + b / 8u][b / 2u % 4u])[b % 2u];
    let scales = w[at + 12u];
    let g = a / 4u * 8u + 2u * q + a % 2u; // the low nibbles' group; the high nibbles' is g + 4
    let lo = extractBits(bitcast<i32>(scales[g / 4u]), 8u * (g % 4u), 8u);
    let hi = extractBits(bitcast<i32>(scales[g / 4u + 1u]), 8u * (g % 4u), 8u);
    return Unit(w[at + a], w[at + 8u + a / 4u * 2u + a % 2u], d * vec2<f32>(f32(lo), f32(hi)), 2u * q);
}

// The unit's weights 4i to 4i + 3 (the low nibbles of word i for i < 4, then the high ones of
// word i - 4): (d * scale) * (code - 32), exact.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let high = i / 4u;
    let low4 = (n.ql[i % 4u] >> (4u * high)) & 0x0f0f0f0fu;
    let top2 = ((n.qh[i % 4u] >> (n.shift + 4u * high)) & 0x03030303u) << 4u;
    return n.s[high] * (vec4<f32>(unpack4xU8(low4 | top2)) - 32.0);
}

fn place(u: u32, i: u32) -> u32 {
    let a = u % 8u;
    return u / 8u * 64u + a / 4u * 32u + select(8u, 0u, a % 4u < 2u) + a % 2u * 4u + i / 4u * 16u + i % 4u;
}
"#;

/// Q5_K's decode step: Q4_K's units, with each code's fifth bit. Unit a's 16 code bytes are
/// bytes 16 (a % 2) to 16 (a % 2) + 15 of chunk a / 2's 32, whose fifth bits are in qh bytes
/// 16 (a % 2) to 16 (a % 2) + 15 (qh is indexed by the byte's place in its chunk), at bit
/// 2 (a / 2) for the low nibbles and 2 (a / 2) + 1 for the high ones.
const Q5K: &str = r#"
// Q5_K as the file stores it: a block is 11 vec4 of words, d and dmin (word 0, two fp16), the 12
// bytes of 6-bit scales and minimums (words 1 to 3), the 32 bytes of the codes' fifth bits (vec4 1
// and 2), then 128 bytes of their low four bits (vec4 3 to 10).
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 11u;
}

struct Unit {
    q: vec4<u32>,   // the unit's 16 bytes of low four bits
    qh: vec4<u32>,  // the 16 bytes of qh that hold their fifth bits
    d: vec2<f32>,   // d * scale of the sub-blocks of its low and of its high nibbles
    m: vec2<f32>,   // dmin * min of the same
    shift: u32,     // the low nibbles' bit in a qh byte; the high nibbles' is the next
}

// get_scale_min_k4 (ggml-quants.c) of sub-block j, from the block's words 1 to 3.
fn scale_min(h: vec4<u32>, j: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(extractBits(h.y, 8u * j, 6u), extractBits(h.z, 8u * j, 6u));
    }
    let i = 8u * (j - 4u);
    return vec2<u32>(extractBits(h.w, i, 4u) | (extractBits(h.y, i + 6u, 2u) << 4u), extractBits(h.w, i + 4u, 4u) | (extractBits(h.z, i + 6u, 2u) << 4u));
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let at = m + (r * blocks + u / 8u) * 11u;
    let h = w[at];
    let dm = unpack2x16float(h.x);
    let a = u % 8u;
    let s = a / 2u * 2u;
    let lo = scale_min(h, s);
    let hi = scale_min(h, s + 1u);
    return Unit(w[at + 3u + a], w[at + 1u + a % 2u], dm.x * vec2<f32>(f32(lo.x), f32(hi.x)), dm.y * vec2<f32>(f32(lo.y), f32(hi.y)), s);
}

// The unit's weights 4i to 4i + 3: the low nibbles of word i for i < 4, then the high nibbles of
// word i - 4, each with 16 more where its fifth bit is set; (d * scale) * code - dmin * min, the
// product exact, so one rounding as ggml's.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let high = i / 4u;
    let low4 = (n.q[i % 4u] >> (4u * high)) & 0x0f0f0f0fu;
    let fifth = ((n.qh[i % 4u] >> (n.shift + high)) & 0x01010101u) << 4u;
    let q = vec4<f32>(unpack4xU8(low4 | fifth));
    return fma(vec4<f32>(n.d[high]), q, vec4<f32>(-n.m[high]));
}

fn place(u: u32, i: u32) -> u32 {
    let a = u % 8u;
    return u / 8u * 64u + a / 2u * 16u + a % 2u * 4u + i / 4u * 8u + i % 4u;
}
"#;

/// IQ4_XS's decode step. Unit a (0 to 7) of a block is its sub-block a: code vec4 a, whose low
/// nibbles are the sub-block's weights 0 to 15 and its high nibbles 16 to 31, and the sub-block's
/// factor d * (scale - 32).
const IQ4XS: &str = r#"
// IQ4_XS as `pack` lays it out: every block's 128 bytes of codes (vec4 0 to 7), then the blocks'
// 8 bytes of d and scales_h (a word) and scales_l (a word), two blocks to a vec4.
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 8u + (rows * blocks + 1u) / 2u;
}

// ggml's kvalues_iq4nl: a code's level, to be multiplied by its sub-block's factor (`shared`
// puts them in workgroup memory).
const LEVELS = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);

struct Unit {
    q: vec4<u32>,  // the sub-block's 16 bytes of codes
    d: f32,        // d * (its scale - 32), exact
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let b = r * blocks + u / 8u;
    let s = u % 8u;
    let tail = w[m + rows * blocks * 8u + b / 2u];
    let h0 = tail[2u * (b % 2u)];      // d, then scales_h
    let h1 = tail[2u * (b % 2u) + 1u]; // scales_l: sub-block s's low four bits at bit 4 s
    let ls = extractBits(h1, 4u * s, 4u) | (extractBits(h0, 16u + 2u * s, 2u) << 4u);
    return Unit(w[m + b * 8u + s], unpack2x16float(h0).x * (f32(ls) - 32.0));
}

// The unit's weights 4i to 4i + 3: the low nibbles of word i for i < 4, then the high nibbles of
// word i - 4; each the factor times its level, exact.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let c = (n.q[i % 4u] >> (4u * (i / 4u))) & 0x0f0f0f0fu;
    return n.d * vec4<f32>(LEVELS[c & 15u], LEVELS[(c >> 8u) & 15u], LEVELS[(c >> 16u) & 15u], LEVELS[c >> 24u]);
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// Q2_K's decode step. Unit a (0 to 7) of a block is its weights 32a to 32a + 31: bits 2 (a % 4)
/// and the next of the 32 code bytes of half a / 4, the first 16 of them sub-block 2a and the last
/// 16 sub-block 2a + 1.
const Q2K: &str = r#"
// Q2_K as `pack` lays it out: every block's 16 bytes of 4-bit scales and minimums (vec4 0) and 64
// bytes of codes (vec4 1 to 4), 5 vec4 a block; then the blocks' d and dmin (two fp16, a word),
// four blocks to a vec4.
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 5u + (rows * blocks + 3u) / 4u;
}

struct Unit {
    qa: vec4<u32>,  // the first 16 of its half's 32 bytes of codes
    qb: vec4<u32>,  // and the last 16
    d: vec2<f32>,   // d * scale of the sub-blocks of its first and of its last 16 weights
    m: vec2<f32>,   // dmin * min of the same
    shift: u32,     // where its two bits are in a code byte
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let b = r * blocks + u / 8u;
    let at = m + b * 5u;
    let a = u % 8u;
    let dm = unpack2x16float(w[m + rows * blocks * 5u + b / 4u][b % 4u]);
    let sc = extractBits(w[at][a / 2u], 16u * (a % 2u), 16u); // the bytes of sub-blocks 2a and 2a + 1
    let scales = vec2<f32>(f32(sc & 15u), f32((sc >> 8u) & 15u));
    let mins = vec2<f32>(f32((sc >> 4u) & 15u), f32(sc >> 12u));
    return Unit(w[at + 1u + a / 4u * 2u], w[at + 2u + a / 4u * 2u], dm.x * scales, dm.y * mins, 2u * (a % 4u));
}

// The unit's weights 4i to 4i + 3: the two bits of bytes 4i to 4i + 3 of the 32; each
// (d * scale) * code - dmin * min, the product exact, so one rounding as ggml's.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let high = i / 4u;
    let word = select(n.qa[i % 4u], n.qb[i % 4u], i >= 4u);
    let q = vec4<f32>(unpack4xU8((word >> n.shift) & 0x03030303u));
    return fma(vec4<f32>(n.d[high]), q, vec4<f32>(-n.m[high]));
}

// The vec4 of the row's input that the unit's weights 4i to 4i + 3 multiply.
fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// Q3_K's decode step: Q2_K's units, each code with its third bit, bit a of the block's 32 bytes
/// of hmask, and a 6-bit scale a sub-block.
const Q3K: &str = r#"
// Q3_K as `pack` lays it out: every block's 32 bytes of the codes' third bits (vec4 0 and 1) and
// 64 bytes of their low two bits (vec4 2 to 5), 6 vec4 a block; then a vec4 a block: its 12 bytes
// of 6-bit scales (words x, y and z) and its d (an fp16, the low half of word w).
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 7u;
}

struct Unit {
    qa: vec4<u32>,  // the first 16 of its half's 32 bytes of low two bits
    qb: vec4<u32>,  // and the last 16
    ha: vec4<u32>,  // the first 16 of the block's 32 bytes of third bits
    hb: vec4<u32>,  // and the last 16
    s: vec2<f32>,   // d * (scale - 32) of the sub-blocks of its first and of its last 16 weights
    shift: u32,     // where its two bits are in a code byte
    third: u32,     // and its third bit in a byte of hmask
}

// Scale g (0 to 15) less 32, from the 12 bytes in t.xyz (ggml-quants.c dequantize_row_q3_K): its
// low four bits are the low nibble of byte g for g < 8 and the high nibble of byte g - 8 from
// there, its top two bits are bits 2 (g / 4) and the next of byte 8 + g % 4.
fn scale3(t: vec4<u32>, g: u32) -> f32 {
    let low = extractBits(t[g % 8u / 4u], 8u * (g % 4u) + 4u * (g / 8u), 4u);
    let top = extractBits(t.z, 8u * (g % 4u) + 2u * (g / 4u), 2u);
    return f32(low | (top << 4u)) - 32.0;
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let b = r * blocks + u / 8u;
    let at = m + b * 6u;
    let a = u % 8u;
    let t = w[m + rows * blocks * 6u + b];
    let s = unpack2x16float(t.w).x * vec2<f32>(scale3(t, 2u * a), scale3(t, 2u * a + 1u));
    return Unit(w[at + 2u + a / 4u * 2u], w[at + 3u + a / 4u * 2u], w[at], w[at + 1u], s, 2u * (a % 4u), a);
}

// The unit's weights 4i to 4i + 3: (d * (scale - 32)) * code, a code its two bits and its third
// at bit 2, less 4: exact.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let low = select(n.qa[i % 4u], n.qb[i % 4u], i >= 4u);
    let high = select(n.ha[i % 4u], n.hb[i % 4u], i >= 4u);
    let code = ((low >> n.shift) & 0x03030303u) | (((high >> n.third) & 0x01010101u) << 2u);
    return n.s[i / 4u] * (vec4<f32>(unpack4xU8(code)) - 4.0);
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// Q2_0's decode step. Unit a (0 to 7) of a block of 256 is half a % 2 of its block a / 2 of 64
/// weights: 8 bytes of codes, a weight every two bits from a byte's lowest.
const Q2_0: &str = r#"
// Q2_0 as `pack` lays it out: every block of 256's four runs of 16 bytes of codes (vec4 0 to 3),
// then the blocks' four d (fp16, two words), two blocks to a vec4.
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 4u + (rows * blocks + 1u) / 2u;
}

struct Unit {
    q: vec2<u32>,  // its 8 bytes of codes
    d: f32,        // its block's d
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let b = r * blocks + u / 8u;
    let a = u % 8u;
    let codes = w[m + b * 4u + a / 2u];
    let tail = w[m + rows * blocks * 4u + b / 2u];
    let d = unpack2x16float(tail[2u * (b % 2u) + a / 4u])[a / 2u % 2u];
    return Unit(select(codes.xy, codes.zw, a % 2u == 1u), d);
}

// The unit's weights 4i to 4i + 3, byte i of its 8: (code - 1) * d, exact.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let byte = (n.q[i / 4u] >> (8u * (i % 4u))) & 0xffu;
    let code = (vec4<u32>(byte) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u);
    return (vec4<f32>(code) - 1.0) * n.d;
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// IQ3_S's decode step, but for the grid (`iq3s`). Unit a (0 to 7) of a block is its sub-block a of 32
/// weights: eight codes of four weights each, a byte of qs and a bit of the sub-block's byte of qh, and a
/// bit of sign a weight.
const IQ3S: &str = r#"
// IQ3_S as `pack` lays it out: every block's 64 bytes of codes (vec4 0 to 3) and 32 bytes of signs (vec4 4
// and 5), 6 vec4 a block; then a vec4 a block: its 8 bytes of the codes' ninth bits (words x and y), its 4
// bytes of 4-bit scales (word z) and its d (an fp16, the low half of word w).
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 7u;
}

struct Unit {
    q: vec2<u32>,  // its eight codes' low eight bits
    high: u32,     // their ninth bits, code i's at bit i
    signs: u32,    // its 32 weights' signs, weight k's at bit k
    d: f32,        // d * (1 + 2 scale), exact
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let b = r * blocks + u / 8u;
    let at = m + b * 6u;
    let a = u % 8u;
    let t = w[m + rows * blocks * 6u + b];
    let codes = w[at + a / 2u];
    let scale = extractBits(t.z, 4u * a, 4u);
    return Unit(select(codes.xy, codes.zw, a % 2u == 1u), extractBits(t[a / 4u], 8u * (a % 4u), 8u), w[at + 4u + a / 4u][a % 4u], unpack2x16float(t.w).x * f32(1u + 2u * scale));
}

// The unit's weights 4i to 4i + 3: code i's four magnitudes of the grid, times the factor (exact), each
// negated where its bit of the signs is set.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let code = extractBits(n.q[i / 4u], 8u * (i % 4u), 8u) | (extractBits(n.high, i, 1u) << 8u);
    let minus = (vec4<u32>(n.signs >> (4u * i)) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u);
    return n.d * vec4<f32>(unpack4xU8(GRID[code])) * (1.0 - 2.0 * vec4<f32>(minus));
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// IQ3_XXS's decode step, but for the grid (`iq3xxs`). Unit a (0 to 7) of a block is its sub-block a of 32
/// weights: eight codes of four weights each, and a word of four 7-bit indices of signs, one for every two
/// codes, and the sub-block's scale.
const IQ3XXS: &str = r#"
// IQ3_XXS as `pack` lays it out: every block's 64 bytes of codes (vec4 0 to 3) and its eight words of signs
// and scales (vec4 4 and 5), 6 vec4 a block; then the blocks' fp16 d, eight to a vec4.
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 6u + (rows * blocks + 7u) / 8u;
}

struct Unit {
    q: vec2<u32>,  // its eight codes
    signs: u32,    // four 7-bit indices of signs, a pair of codes' each (and the scale, above them)
    d: f32,        // d * (0.5 + scale) * 0.5, exact
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let b = r * blocks + u / 8u;
    let at = m + b * 6u;
    let a = u % 8u;
    let d = unpack2x16float(w[m + rows * blocks * 6u + b / 8u][b / 2u % 4u])[b % 2u];
    let codes = w[at + a / 2u];
    let aux = w[at + 4u + a / 4u][a % 4u];
    return Unit(select(codes.xy, codes.zw, a % 2u == 1u), aux, d * (0.5 + f32(aux >> 28u)) * 0.5);
}

// The unit's weights 4i to 4i + 3: code i's four magnitudes of the grid, times the factor (exact), each
// negated where its sign is set: the signs of eight weights are their 7-bit index and, as the eighth, the
// bit that makes the count of its bits even (ggml's ksigns_iq2xs).
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let code = extractBits(n.q[i / 4u], 8u * (i % 4u), 8u);
    let seven = extractBits(n.signs, 7u * (i / 2u), 7u);
    let eight = seven | ((countOneBits(seven) & 1u) << 7u);
    let minus = (vec4<u32>(eight >> (4u * (i % 2u))) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u);
    return n.d * vec4<f32>(unpack4xU8(GRID[code])) * (1.0 - 2.0 * vec4<f32>(minus));
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// IQ2_XXS's decode step, but for the grid (`iq2xxs`). Unit a of a block is its sub-block a: a word of four
/// codes of eight weights each, and IQ3_XXS's word of signs and scale.
const IQ2XXS: &str = r#"
// IQ2_XXS as `pack` lays it out: every block's eight pairs of words (four codes; their signs and the scale),
// 4 vec4 a block; then the blocks' fp16 d, eight to a vec4. The grid: two words an entry, its eight
// magnitudes a byte each.
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 4u + (rows * blocks + 7u) / 8u;
}

struct Unit {
    q: u32,      // its four codes
    signs: u32,  // four 7-bit indices of signs, a code's each (and the scale, above them)
    d: f32,      // d * (0.5 + scale) * 0.25, exact
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let b = r * blocks + u / 8u;
    let a = u % 8u;
    let d = unpack2x16float(w[m + rows * blocks * 4u + b / 8u][b / 2u % 4u])[b % 2u];
    let both = w[m + b * 4u + a / 2u];
    let pair = select(both.xy, both.zw, a % 2u == 1u);
    return Unit(pair.x, pair.y, d * (0.5 + f32(pair.y >> 28u)) * 0.25);
}

// The unit's weights 4i to 4i + 3: half i % 2 of code i / 2's eight magnitudes, with their signs.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let code = extractBits(n.q, 8u * (i / 2u), 8u);
    let seven = extractBits(n.signs, 7u * (i / 2u), 7u);
    let eight = seven | ((countOneBits(seven) & 1u) << 7u);
    let minus = (vec4<u32>(eight >> (4u * (i % 2u))) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u);
    return n.d * vec4<f32>(unpack4xU8(GRID[2u * code + i % 2u])) * (1.0 - 2.0 * vec4<f32>(minus));
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// IQ2_XS's decode step, but for the grid (`iq2xs`). Unit a of a block is its sub-block a: four 16-bit words,
/// each a code of nine bits and the 7-bit index of its eight weights' signs, and a byte of two 4-bit scales.
const IQ2XS: &str = r#"
// IQ2_XS as `pack` lays it out: every block's 32 16-bit words (4 vec4); then the blocks' 8 bytes of scales,
// two blocks to a vec4; then the blocks' fp16 d, eight to a vec4. The grid: two words an entry.
fn matrix(rows: u32, blocks: u32) -> u32 {
    let n = rows * blocks;
    return n * 4u + (n + 1u) / 2u + (n + 7u) / 8u;
}

struct Unit {
    q: vec2<u32>,  // its four 16-bit words: a code of nine bits, then seven bits of signs
    d: vec2<f32>,  // d * (0.5 + scale) * 0.25 of its first and of its last 16 weights, exact
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let n = rows * blocks;
    let b = r * blocks + u / 8u;
    let a = u % 8u;
    let scales = m + n * 4u;
    let d = unpack2x16float(w[scales + (n + 1u) / 2u + b / 8u][b / 2u % 4u])[b % 2u];
    let sc = extractBits(w[scales + b / 2u][2u * (b % 2u) + a / 4u], 8u * (a % 4u), 8u);
    let both = w[m + b * 4u + a / 2u];
    return Unit(select(both.xy, both.zw, a % 2u == 1u), d * (0.5 + vec2<f32>(f32(sc & 15u), f32(sc >> 4u))) * 0.25);
}

// The unit's weights 4i to 4i + 3: half i % 2 of the eight magnitudes of word i / 2's code, with their signs.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let l = i / 2u;
    let q = extractBits(n.q[l / 2u], 16u * (l % 2u), 16u);
    let seven = q >> 9u;
    let eight = seven | ((countOneBits(seven) & 1u) << 7u);
    let minus = (vec4<u32>(eight >> (4u * (i % 2u))) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u);
    return n.d[l / 2u] * vec4<f32>(unpack4xU8(GRID[2u * (q & 511u) + i % 2u])) * (1.0 - 2.0 * vec4<f32>(minus));
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// IQ2_S's decode step, but for the grid (`iq2s`). Unit a of a block is its sub-block a: four codes (a byte
/// each and two bits of the sub-block's byte of qh), four bytes of signs and a byte of two 4-bit scales.
const IQ2S: &str = r#"
// IQ2_S as `pack` lays it out: every block's 32 bytes of codes (vec4 0 and 1) and 32 bytes of signs (vec4 2
// and 3); then a vec4 a block: its 8 bytes of the codes' bits 8 and 9 (words x and y) and its 8 bytes of
// scales (words z and w); then the blocks' fp16 d, eight to a vec4. The grid: two words an entry.
fn matrix(rows: u32, blocks: u32) -> u32 {
    let n = rows * blocks;
    return n * 5u + (n + 7u) / 8u;
}

struct Unit {
    q: u32,        // its four codes' low eight bits
    high: u32,     // their bits 8 and 9, code l's at bit 2 l
    signs: u32,    // its 32 weights' signs, weight k's at bit k
    d: vec2<f32>,  // d * (0.5 + scale) * 0.25 of its first and of its last 16 weights, exact
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let n = rows * blocks;
    let b = r * blocks + u / 8u;
    let at = m + b * 4u;
    let a = u % 8u;
    let t = w[m + n * 4u + b];
    let d = unpack2x16float(w[m + n * 5u + b / 8u][b / 2u % 4u])[b % 2u];
    let sc = extractBits(t[2u + a / 4u], 8u * (a % 4u), 8u);
    return Unit(w[at + a / 4u][a % 4u], extractBits(t[a / 4u], 8u * (a % 4u), 8u), w[at + 2u + a / 4u][a % 4u], d * (0.5 + vec2<f32>(f32(sc & 15u), f32(sc >> 4u))) * 0.25);
}

fn weights(n: Unit, i: u32) -> vec4<f32> {
    let l = i / 2u;
    let code = extractBits(n.q, 8u * l, 8u) | (extractBits(n.high, 2u * l, 2u) << 8u);
    let minus = (vec4<u32>(n.signs >> (4u * i)) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u);
    return n.d[l / 2u] * vec4<f32>(unpack4xU8(GRID[2u * code + i % 2u])) * (1.0 - 2.0 * vec4<f32>(minus));
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// IQ1_S's decode step, but for the grid (`iq1s`). Unit a of a block is its sub-block a: four codes (a byte
/// each and three bits of the sub-block's 16-bit word), whose top four bits are a 3-bit scale and the sign
/// of the sub-block's delta.
const IQ1S: &str = r#"
// IQ1_S as `pack` lays it out: every block's 32 bytes of codes (vec4 0 and 1) and its eight 16-bit words (vec4
// 2), 3 vec4 a block; then the blocks' fp16 d, eight to a vec4. The grid: a word an entry, its eight values
// (-1, 0 or 1) two bits each, the value plus 1.
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 3u + (rows * blocks + 7u) / 8u;
}

struct Unit {
    q: u32,      // its four codes' low eight bits
    high: u32,   // their bits 8 to 10, code l's at bit 3 l
    d: f32,      // d * (2 scale + 1), exact
    delta: f32,  // 0.125 or -0.125
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let b = r * blocks + u / 8u;
    let at = m + b * 3u;
    let a = u % 8u;
    let d = unpack2x16float(w[m + rows * blocks * 3u + b / 8u][b / 2u % 4u])[b % 2u];
    let qh = extractBits(w[at + 2u][a / 2u], 16u * (a % 2u), 16u);
    return Unit(w[at + a / 4u][a % 4u], qh, d * f32(2u * ((qh >> 12u) & 7u) + 1u), select(0.125, -0.125, (qh & 0x8000u) != 0u));
}

// The unit's weights 4i to 4i + 3: half i % 2 of code i / 2's eight values; (d * (2 scale + 1)) * (value +
// delta), the sum and the product exact.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let l = i / 2u;
    let code = extractBits(n.q, 8u * l, 8u) | (extractBits(n.high, 3u * l, 3u) << 8u);
    let values = (vec4<u32>(GRID[code] >> (8u * (i % 2u))) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u);
    return n.d * (vec4<f32>(values) - 1.0 + n.delta);
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// IQ1_M's decode step, but for the grid (`iq1m`, IQ1_S's). Unit a of a block is its sub-block a: four codes
/// (a byte each and a nibble: three bits of the code and the sign of its delta), and two 3-bit scales.
const IQ1M: &str = r#"
// IQ1_M as `pack` lays it out: every block's 32 bytes of codes (vec4 0 and 1) and 16 bytes of nibbles (vec4
// 2), 3 vec4 a block; then the blocks' four 16-bit words of scales, two blocks to a vec4. The grid: IQ1_S's.
fn matrix(rows: u32, blocks: u32) -> u32 {
    return rows * blocks * 3u + (rows * blocks + 1u) / 2u;
}

struct Unit {
    q: u32,        // its four codes' low eight bits
    high: u32,     // their nibbles, code l's at bit 4 l: its bits 8 to 10, and the sign of its delta
    d: vec2<f32>,  // d * (2 scale + 1) of its first and of its last 16 weights, exact
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let b = r * blocks + u / 8u;
    let at = m + b * 3u;
    let a = u % 8u;
    let t = w[m + rows * blocks * 3u + b / 2u];
    let s = vec2<u32>(t[2u * (b % 2u)], t[2u * (b % 2u) + 1u]); // the block's four words of scales
    // The block's d: the top four bits of the four words are its nibbles, the lowest first.
    let d = unpack2x16float(((s.x >> 12u) & 0xfu) | ((s.x >> 24u) & 0xf0u) | ((s.y >> 4u) & 0xf00u) | ((s.y >> 16u) & 0xf000u)).x;
    let sc = extractBits(s[a / 4u], 16u * (a / 2u % 2u) + 6u * (a % 2u), 6u);
    return Unit(w[at + a / 4u][a % 4u], extractBits(w[at + 2u][a / 2u], 16u * (a % 2u), 16u), d * vec2<f32>(f32(2u * (sc & 7u) + 1u), f32(2u * (sc >> 3u) + 1u)));
}

fn weights(n: Unit, i: u32) -> vec4<f32> {
    let l = i / 2u;
    let nibble = extractBits(n.high, 4u * l, 4u);
    let code = extractBits(n.q, 8u * l, 8u) | ((nibble & 7u) << 8u);
    let values = (vec4<u32>(GRID[code] >> (8u * (i % 2u))) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u);
    return n.d[l / 2u] * (vec4<f32>(values) - 1.0 + select(0.125, -0.125, (nibble & 8u) != 0u));
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// A grid of ggml's (kquant_grids.rs) as a constant array of the shader language, a word an entry.
fn grid_text(grid: &[u32]) -> String {
    let words: Vec<String> = grid.iter().map(|w| format!("{w}u")).collect();
    format!("\n// ggml's grid of this packing: an entry's magnitudes, a byte each.\nconst GRID = array<u32, {}>({});\n", grid.len(), words.join(", "))
}

/// A grid of eight bytes an entry as words, two an entry: its first four bytes, then its last four.
fn halves(grid: &[u64]) -> Vec<u32> {
    grid.iter().flat_map(|&e| [e as u32, (e >> 32) as u32]).collect()
}

/// A decode step with its grid before it, made once.
fn with_grid(text: &'static std::sync::OnceLock<String>, grid: impl FnOnce() -> Vec<u32>, step: &str) -> &'static str {
    text.get_or_init(|| grid_text(&grid()) + step)
}

/// IQ3_S's decode step: ggml's `iq3s_grid` as a constant array, then `IQ3S`.
fn iq3s() -> &'static str {
    static TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    with_grid(&TEXT, || crate::kquant_grids::IQ3S_GRID.to_vec(), IQ3S)
}

/// IQ3_XXS's: `iq3xxs_grid`, then `IQ3XXS`.
fn iq3xxs() -> &'static str {
    static TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    with_grid(&TEXT, || crate::kquant_grids::IQ3XXS_GRID.to_vec(), IQ3XXS)
}

/// IQ2_XXS's: `iq2xxs_grid`, then `IQ2XXS`.
fn iq2xxs() -> &'static str {
    static TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    with_grid(&TEXT, || halves(&crate::kquant_grids::IQ2XXS_GRID), IQ2XXS)
}

/// IQ2_XS's: `iq2xs_grid`, then `IQ2XS`.
fn iq2xs() -> &'static str {
    static TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    with_grid(&TEXT, || halves(&crate::kquant_grids::IQ2XS_GRID), IQ2XS)
}

/// IQ2_S's: `iq2s_grid`, then `IQ2S`.
fn iq2s() -> &'static str {
    static TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    with_grid(&TEXT, || halves(&crate::kquant_grids::IQ2S_GRID), IQ2S)
}

/// `iq1s_grid` a word an entry: its eight values, each -1, 0 or 1, as the value plus 1 in two bits, the first
/// lowest.
fn ones() -> Vec<u32> {
    crate::kquant_grids::IQ1S_GRID.iter().map(|e| e.to_le_bytes().iter().enumerate().fold(0, |word, (j, &v)| word | ((v as i8 + 1) as u32) << (2 * j))).collect()
}

/// IQ1_S's: `iq1s_grid` (`ones`), then `IQ1S`.
fn iq1s() -> &'static str {
    static TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    with_grid(&TEXT, ones, IQ1S)
}

/// IQ1_M's: the same grid, then `IQ1M`.
fn iq1m() -> &'static str {
    static TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    with_grid(&TEXT, ones, IQ1M)
}

/// The products: y = W x for ROWS rows of BLOCKS blocks, for each position of the run (or, by
/// expert, each pair of a column). A workgroup of 64 threads is two halves of 32; each half takes
/// R rows one after another, the workgroup T positions: one and one for a step, RB and TB for a
/// batch, which decodes each unit once for T positions and reads each input once for R rows. Each
/// (row, position) gets the operations of the step's kernel in its order. Dispatch
/// `product_groups`.
const PRODUCT: &str = r#"
override ROWS: u32;
override BLOCKS: u32;          // blocks of 256 weights in a row
const R = ROWS_PERu;
const T = POSITIONS_PERu;

#BINDING
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;   // [row of x][BLOCKS * 64]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [position][ROWS]

var<workgroup> parts: array<f32, R * T * 64u>; // [row * T + position][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let tile = group.y + 256u * group.z;
    if (2u * R * tile >= ROWS) {
        return;
    }
    let r0 = (2u * tile + lane / 32u) * R; // this half's rows, r0 to r0 + R - 1
    var xb: array<u32, T>; // each position's x, in vec4; one past the run is computed again, not written
#FIRST
    var acc: array<f32, R * T>;
    for (var u = lane % 32u; u < BLOCKS * 8u; u += 32u) {
        var units: array<Unit, R>;
        for (var i = 0u; i < R; i++) {
            units[i] = unit(m, ROWS, BLOCKS, min(r0 + i, ROWS - 1u), u); // a row past the end is computed again, not written
        }
        for (var v = 0u; v < 8u; v++) {
            var xs: array<vec4<f32>, T>;
            for (var t = 0u; t < T; t++) {
                xs[t] = x[xb[t] + place(u, v)];
            }
            for (var i = 0u; i < R; i++) {
                let wv = weights(units[i], v);
                for (var t = 0u; t < T; t++) {
                    acc[i * T + t] = dot4(wv, xs[t], acc[i * T + t]);
                }
            }
        }
    }
    for (var s = 0u; s < R * T; s++) {
        parts[s * 64u + lane] = acc[s];
    }
    for (var half = 16u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane % 32u < half) {
            for (var s = 0u; s < R * T; s++) {
                parts[s * 64u + lane] += parts[s * 64u + lane + half];
            }
        }
    }
    workgroupBarrier();
    let s = lane % 32u;
    let r = r0 + s / T;
    if (s < R * T && r < ROWS) {
#WRITE
    }
}
"#;

/// PRODUCT's parts for the positions of a run: x and y [position][...].
const DENSE: [&str; 3] = [
    "@group(0) @binding(0) var<uniform> pp: Pos;",
    "    let m = 0u;\n    let first = group.x * T;\n    for (var t = 0u; t < T; t++) {\n        xb[t] = min(first + t, pp.count - 1u) * BLOCKS * 64u;\n    }",
    "        let t = first + s % T;\n        if (t < pp.count) {\n            y[t * ROWS + r] = parts[s * 64u + lane - s];\n        }",
];

/// PRODUCT's parts by expert (qwen4_kernels::experts_many's way): a column of workgroups is not
/// T positions of the run but up to T (position, pick) pairs of one expert. `columns[c]`: the
/// expert's first vec4 in `w`, the column's first pair, how many pairs it has. `xrow[pair]`: the
/// row of x the pair takes. AT: the matrix's vec4 in its expert (0 gate, `Layout::gate` up,
/// twice that down). y is [pair][ROWS].
const BY_EXPERT: [&str; 3] = [
    "override AT: u32;\n@group(0) @binding(0) var<storage, read> columns: array<vec4<u32>>;\n@group(0) @binding(4) var<storage, read> xrow: array<u32>;",
    "    let column = columns[group.x];\n    let m = column.x + AT;\n    let first = column.y;\n    for (var t = 0u; t < T; t++) {\n        xb[t] = xrow[first + min(t, column.z - 1u)] * BLOCKS * 64u;\n    }",
    "        if (s % T < column.z) {\n            y[(first + s % T) * ROWS + r] = parts[s * 64u + lane - s];\n        }",
];

/// act[position][j] = silu(gate_j x) * (up_j x) for each position's experts in VRAM, as
/// kernels::gate_up_iq4nl and qwen4_kernels::experts_in do it for IQ4_NL: a workgroup per (R rows,
/// pick, position), 32 threads on the gate's rows and 32 on the up's. Dispatch (FF / ROWS_IN,
/// used, count); a workgroup past the position's n does nothing.
const EXPERTS_IN: &str = r#"
override COLS: u32;     // the model's width: inputs of gate and up, outputs of down
override FF: u32;       // outputs of gate and up, inputs of down
override GATE: u32;     // vec4 of an expert's gate, and of its up after it
override EXPERT: u32;   // vec4 of an expert: gate, up, down
const R = ROWS_PERu;

@group(0) @binding(0) var<storage, read> routeds: array<Routed>;  // [position]: its experts in VRAM
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;     // the layer's experts in VRAM
@group(0) @binding(2) var<storage, read> xin: array<vec4<f32>>;   // [position][COLS / 4]
@group(0) @binding(3) var<storage, read_write> act: array<f32>;   // [position][12][FF]

var<workgroup> parts: array<f32, 64u * R>; // [row][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.z;
    let j = group.y;
    let first = group.x * R;
    if (j >= routeds[at].n) {
        return;
    }
    let m = routeds[at].slot[j / 4u][j % 4u] * EXPERT + lane / 32u * GATE;
    let xb = at * (COLS / 4u);
    var acc: array<f32, R>;
    for (var u = lane % 32u; u < COLS / 32u; u += 32u) {
        for (var i = 0u; i < R; i++) {
            let n = unit(m, FF, COLS / 256u, first + i, u);
            for (var v = 0u; v < 8u; v++) {
                acc[i] = dot4(weights(n, v), xin[xb + place(u, v)], acc[i]);
            }
        }
    }
    for (var i = 0u; i < R; i++) {
        parts[i * 64u + lane] = acc[i];
    }
    for (var half = 16u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane % 32u < half) {
            for (var i = 0u; i < R; i++) {
                parts[i * 64u + lane] += parts[i * 64u + lane + half];
            }
        }
    }
    workgroupBarrier();
    if (lane < R) {
        let gate = parts[lane * 64u];
        act[(at * 12u + j) * FF + first + lane] = gate / (1.0 + exp(-gate)) * parts[lane * 64u + 32u];
    }
}
"#;

/// mix[position] = the weighted sum of down_j act_j over each position's experts in VRAM: a
/// workgroup per (R rows, position); picks 2e and 2e + 1 on the two halves, each pick's row summed
/// as PRODUCT sums it, then the sum over the picks in their order. Dispatch (COLS / ROWS_OUT,
/// count); with n = 0 it writes zeros. Every pick's slot is read before the first pick's weights
/// are asked for (read in its turn, each pick waited for its slot first: a layer's 8 picks with a
/// Q4_K down of rows of 512 took 13.0 µs, so 12.4, kbench kqstep).
const EXPERTS_OUT: &str = r#"
override COLS: u32;
override FF: u32;
override GATE: u32;
override EXPERT: u32;
const R = ROWS_PERu;

@group(0) @binding(0) var<storage, read> routeds: array<Routed>;  // [position]
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> act: array<vec4<f32>>;   // [position][12][FF / 4]
@group(0) @binding(3) var<storage, read_write> mix: array<f32>;   // [position][COLS]

var<workgroup> parts: array<f32, 64u * 6u * R>; // [(pick / 2) * R + row][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.y;
    let first = group.x * R;
    let n = routeds[at].n;
    var acc: array<f32, 6u * R>;
    var ms: array<u32, 6>;
    for (var e = 0u; e < 6u; e++) {
        let j = 2u * e + lane / 32u;
        ms[e] = routeds[at].slot[j / 4u][j % 4u];
    }
    for (var e = 0u; e < 6u; e++) {
        let j = 2u * e + lane / 32u;
        if (j < n) {
            let m = ms[e] * EXPERT + 2u * GATE;
            let xb = (at * 12u + j) * (FF / 4u);
            for (var u = lane % 32u; u < FF / 32u; u += 32u) {
                for (var i = 0u; i < R; i++) {
                    let un = unit(m, COLS, FF / 256u, first + i, u);
                    for (var v = 0u; v < 8u; v++) {
                        acc[e * R + i] = dot4(weights(un, v), act[xb + place(u, v)], acc[e * R + i]);
                    }
                }
            }
        }
    }
    for (var s = 0u; s < 6u * R; s++) {
        parts[s * 64u + lane] = acc[s];
    }
    for (var half = 16u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane % 32u < half) {
            for (var s = 0u; s < 6u * R; s++) {
                parts[s * 64u + lane] += parts[s * 64u + lane + half];
            }
        }
    }
    workgroupBarrier();
    if (lane < R) {
        var sum = 0.0;
        for (var j = 0u; j < n; j++) {
            sum = fma(routeds[at].weight[j / 4u][j % 4u], parts[(j / 2u * R + lane) * 64u + j % 2u * 32u], sum);
        }
        mix[at * COLS + first + lane] = sum;
    }
}
"#;

/// `text` with `from` replaced by `to`, where `from` is in it exactly once.
fn swap(text: &str, from: &str, to: &str) -> String {
    assert_eq!(text.matches(from).count(), 1, "the kernel's source no longer has {from:?} once");
    text.replace(from, to)
}

/// IQ4_XS's levels (`LEVELS`) in a table of workgroup memory that the first thread fills before
/// anything else, in place of a constant array the kernel indexes by codes it reads. This card's
/// driver makes each such index a load from memory, counted with the weights' loads, which come
/// back in order: a thread then waits for every weight it asked for before it can use a level. A
/// load from workgroup memory is counted apart (qwen4_kernels/products.rs `levels_shared`, the
/// same for IQ4_NL). The same levels, so the same bits. Every kernel's main names its thread
/// `lane` and starts in uniform control flow. KEYHOLE_XS_LEVELS=0: the constant array, as before
/// (to compare). A kernel of another packing is returned as it is.
fn shared(text: String) -> String {
    const LEVELS: &str = "const LEVELS = array<f32, 16>(";
    let Some(start) = text.find(LEVELS) else { return text };
    if std::env::var_os("KEYHOLE_XS_LEVELS").is_some_and(|v| v == "0") {
        return text;
    }
    let end = start + text[start..].find(';').expect("LEVELS' declaration ends") + 1;
    let levels = text[start + "const LEVELS = ".len()..end - 1].to_string();
    let text = format!("{}var<workgroup> LEVELS: array<f32, 16>;{}", &text[..start], &text[end..]);
    // At main's start, or where a kernel marks it (after a uniform return of workgroups that
    // decode nothing).
    let (from, to) = match text.find(LEVELS_HERE) {
        Some(at) => (at, at + LEVELS_HERE.len()),
        None => {
            let main = text.find("fn main(").expect("a kernel with a main");
            let body = main + text[main..].find(") {\n").expect("main's body") + ") {\n".len();
            (body, body)
        }
    };
    format!("{}    if (lane == 0u) {{\n        LEVELS = {levels};\n    }}\n    workgroupBarrier();\n{}", &text[..from], &text[to..])
}

/// Where `shared` puts the fill of IQ4_XS's levels in a kernel that marks it.
const LEVELS_HERE: &str = "    // the levels\n";

fn decode(kq: Kq) -> &'static str {
    match kq {
        Kq::Q4k => Q4K,
        Kq::Q5k => Q5K,
        Kq::Q6k => Q6K,
        Kq::Iq4xs => IQ4XS,
        Kq::Q2k => Q2K,
        Kq::Q3k => Q3K,
        Kq::Q20 => Q2_0,
        Kq::Iq3s => iq3s(),
        Kq::Iq3xxs => iq3xxs(),
        Kq::Iq2xxs => iq2xxs(),
        Kq::Iq2xs => iq2xs(),
        Kq::Iq2s => iq2s(),
        Kq::Iq1s => iq1s(),
        Kq::Iq1m => iq1m(),
    }
}

/// Vec4 v (0 to 7) of a unit's input from its first one's, as the packing's `place` has it: the
/// kernels that write a unit's fetches out (kquant_reads.rs, kquant_many.rs) place them by it.
pub(crate) fn from_first(kq: Kq, v: usize) -> usize {
    match kq {
        Kq::Q4k | Kq::Q5k => v / 4 * 8 + v % 4,
        Kq::Q6k => v / 4 * 16 + v % 4,
        _ => v, // the others' units are 32 weights in a row
    }
}

/// A kernel of another file that decodes `kq` as these do (`unit`, `weights` and `place` on its
/// binding `w`): Pos, DOT4, the decode and `text`, IQ4_XS's levels in workgroup memory (`shared`).
pub fn with_decode(kq: Kq, text: &str) -> String {
    shared([POS, DOT4, decode(kq), text].concat())
}

/// `with_decode` with IQ4_XS's levels in the constant array, for a kernel that finds them another way (kquant_wide.rs).
pub(crate) fn with_constant_levels(kq: Kq, text: &str) -> String {
    [POS, DOT4, decode(kq), text].concat()
}

fn product_of(kq: Kq, rows: usize, positions: usize, parts: [&str; 3]) -> String {
    assert!(rows * positions <= 32, "a half of a workgroup writes its sums with one thread each");
    let text = swap(&swap(PRODUCT, "ROWS_PER", &rows.to_string()), "POSITIONS_PER", &positions.to_string());
    let text = swap(&swap(&swap(&text, "#BINDING", parts[0]), "#FIRST", parts[1]), "#WRITE", parts[2]);
    shared([POS, DOT4, decode(kq), &text].concat())
}

/// The product of a dense matrix in `kq`, `rows` rows a half-workgroup and `positions` positions
/// a workgroup: (1, 1) for a step, (RB, TB) for a batch. Bindings: Pos, the matrix as `pack` lays
/// it out, x [position][cols], y [position][rows]; constants ROWS and BLOCKS (cols / 256).
pub fn product(kq: Kq, rows: usize, positions: usize) -> String {
    product_of(kq, rows, positions, DENSE)
}

/// PRODUCT over plain f32 rows (a unit's 8 vec4 of weights one after another, as the input's):
/// the skeleton with no decoding, for what this card gives a product of a batch (kbench kqbatch).
const PLAIN: &str = r#"
struct Unit {
    at: u32,   // the unit's first vec4 of weights
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    return Unit(m + r * blocks * 64u + u * 8u);
}

fn weights(n: Unit, i: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(w[n.at + i]);
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// PRODUCT's workgroups taken in blocks of BR tiles of rows by BP tiles of positions (a tile: the
/// 2 R rows or the T positions a workgroup takes), so that the workgroups the card runs at once
/// read the weights of a block's rows and the inputs of its positions over again from its L2
/// cache, where taken in the grid's own order (positions first) each tile of rows reads every
/// position's input once more. The grid is `product_groups`'s; each workgroup computes what it
/// would there, only in another order.
const BLOCKED: &str = r#"
    let nx = groups.x;
    let nt = (ROWS + 2u * R - 1u) / (2u * R);
    let linear = group.x + nx * (group.y + 256u * group.z);
    var tile = nt;
    var ptile = 0u;
    if (linear < nx * nt) {
        let pb = linear / (BP * nt);
        let wb = linear - pb * BP * nt;
        let b = min(BP, nx - pb * BP);
        let rb = wb / (BR * b);
        let w2 = wb - rb * BR * b;
        let a = min(BR, nt - rb * BR);
        tile = rb * BR + w2 % a;
        ptile = pb * BP + w2 / a;
    }
"#;

/// `product(kq, rows, positions)` with its workgroups in blocks of `block_rows` tiles of rows by
/// `block_positions` of positions (`BLOCKED`): the same bindings, dispatch and bits.
pub fn product_blocked(kq: Kq, rows: usize, positions: usize, block_rows: usize, block_positions: usize) -> String {
    let text = blocked(product(kq, rows, positions), block_rows, block_positions);
    swap(&text, "    let first = group.x * T;", "    let first = ptile * T;")
}

/// The by-expert kernel with its workgroups in blocks of `block_rows` tiles of rows by
/// `block_columns` columns (`BLOCKED`), `experts_many`'s bindings, dispatch and bits; one tile of
/// rows a block and every column is the grid's own order. `experts_many` takes 64 by 16.
pub fn experts_many_blocked(kq: Kq, block_rows: usize, block_columns: usize) -> String {
    experts_many_as(kq, RE, te(), block_rows, block_columns)
}

/// `experts_many_blocked` with `rows` rows a half-workgroup and columns of up to `pairs` pairs:
/// every shape gives a pair's row the same sums (PRODUCT), so the same bits. Dispatch
/// `product_groups(rows of the matrix, columns, rows, 1)`.
pub fn experts_many_as(kq: Kq, rows: usize, pairs: usize, block_rows: usize, block_columns: usize) -> String {
    let text = blocked(unrolled(product_of(kq, rows, pairs, BY_EXPERT)), block_rows, block_columns);
    swap(&text, "    let column = columns[group.x];", "    let column = columns[ptile];")
}

/// PRODUCT's loop over a unit's 8 vec4 written out 8 times, each with its vec4's number a
/// constant. The driver writes it out by itself for 4 pairs a column and not for 8 (`kbench isa
/// many_q4k@4x8`): it then picks a unit's words by a run-time index (20 `v_cndmask` a vec4) and
/// waits for each vec4's 8 inputs before it uses them (12 `s_waitcnt` a vec4). The same operations
/// in the same order, so the same bits. KEYHOLE_KQ_UNROLL=0: the loop, as before (to compare).
fn unrolled(text: String) -> String {
    if std::env::var_os("KEYHOLE_KQ_UNROLL").is_some_and(|v| v == "0") {
        return text;
    }
    const LOOP: &str = "        for (var v = 0u; v < 8u; v++) {
            var xs: array<vec4<f32>, T>;
            for (var t = 0u; t < T; t++) {
                xs[t] = x[xb[t] + place(u, v)];
            }
            for (var i = 0u; i < R; i++) {
                let wv = weights(units[i], v);
                for (var t = 0u; t < T; t++) {
                    acc[i * T + t] = dot4(wv, xs[t], acc[i * T + t]);
                }
            }
        }
";
    let body = &LOOP[LOOP.find("{\n").unwrap() + 2..LOOP.rfind("        }\n").unwrap()];
    let copies: String = (0..8).map(|v| format!("        {{\n            let v = {v}u;\n{body}        }}\n")).collect();
    swap(&text, LOOP, &copies)
}

/// PRODUCT's text with its tile of rows and tile of positions (`ptile`) taken from the workgroup's
/// place in blocks (`BLOCKED`).
fn blocked(text: String, block_rows: usize, block_positions: usize) -> String {
    let main = "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {";
    let text = swap(&text, main, "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {");
    let order = BLOCKED.replace("BR", &format!("{block_rows}u")).replace("BP", &format!("{block_positions}u"));
    swap(&text, "    let tile = group.y + 256u * group.z;\n", &order)
}

/// The product of plain f32 rows (`PLAIN`) with `product`'s bindings, constants and dispatch.
pub fn plain_product(rows: usize, positions: usize) -> String {
    let text = swap(&swap(PRODUCT, "ROWS_PER", &rows.to_string()), "POSITIONS_PER", &positions.to_string());
    let text = swap(&swap(&swap(&text, "#BINDING", DENSE[0]), "#FIRST", DENSE[1]), "#WRITE", DENSE[2]);
    [POS, DOT4, PLAIN, &text].concat()
}

/// A long batch's experts by expert: PRODUCT with columns of up to TE pairs (`BY_EXPERT`), RE
/// rows a half-workgroup. Bindings: columns, the layer's experts, x, y [pair][rows], xrow;
/// constants ROWS, BLOCKS and AT. Dispatch `product_groups(rows, columns, RE, 1)`. Gate and up
/// of a pair go through qwen4_kernels::many_act, its down's rows through many_sum. Its
/// workgroups are taken in blocks of 64 tiles of rows by 16 columns (`experts_many_blocked`):
/// in the grid's order, columns first, each tile of rows read its columns' inputs again from the
/// cache beyond the L2, and a piece of 1,354 positions' 10,832 pairs took 15.78 ms a layer for
/// gate, up, the activation, down and the sum; 11.56 so (kbench kqmany), the same sums.
pub fn experts_many(kq: Kq) -> String {
    experts_many_blocked(kq, 64, 16)
}

/// Workgroups of a product of `rows` rows for `count` positions (or columns), `r` rows a half
/// and `t` positions a workgroup.
pub fn product_groups(rows: usize, count: usize, r: usize, t: usize) -> (u32, u32, u32) {
    let tiles = rows.div_ceil(2 * r);
    (count.div_ceil(t) as u32, tiles.min(256) as u32, tiles.div_ceil(256) as u32)
}

/// Gate, up and their activation for a run of positions, gate and up in `kq`. Bindings: the
/// positions' Routed (kernels::routed), the layer's experts as `pack_expert` lays them out,
/// x [position][cols], act [position][12][ff]; constants `Layout::constants`.
pub fn experts_in(kq: Kq) -> String {
    experts_in_with(kq, ROWS_IN)
}

/// `experts_in(kq)` with its workgroups named (pick, position, rows) where they were (rows, pick,
/// position), as qwen4_kernels::positions_together dispatches them: the same bindings and bits,
/// dispatch (used, count, FF / ROWS_IN).
pub fn experts_in_together(kq: Kq) -> String {
    together(&experts_in(kq))
}

/// A gate and up kernel, `experts_in`'s or `experts_in_as`', with its workgroups named (pick,
/// position, rows) where they were (rows, pick, position): the same bindings and bits.
pub fn together(text: &str) -> String {
    swap(text, "    let at = group.z;\n    let j = group.y;\n    let first = group.x * R;\n", "    let at = group.y;\n    let j = group.x;\n    let first = group.z * R;\n")
}

/// Down and the weighted sum for a run of positions, down in `kq`. Bindings: the positions'
/// Routed, the layer's experts, act [position][12][ff], mix [position][cols]; constants
/// `Layout::constants`.
pub fn experts_out(kq: Kq) -> String {
    experts_out_with(kq, ROWS_OUT)
}

/// The down kernel for a layer whose down is in `kq` with rows of `ff`, and the rows a workgroup
/// of it takes (dispatch (cols / rows, count)): `experts_out(kq)`, but for Q6_K rows of 16 units
/// (Ornith-1.5-35B-A3B's) 8 threads a row (`experts_out_as`, 8 x 1), the same bits. A layer's 8
/// picks with a Q6_K down took 18.6 µs as built and take 17.4 so; with a Q4_K down the shape took
/// 13.4 for 12.4 (kbench kqstep, 21 rounds in alternation). With `few` (`fewer_threads`), every
/// other down 16 threads a row (16 x 1).
pub fn experts_out_sized(kq: Kq, ff: usize, few: bool) -> (String, usize) {
    let sixteen = Shape { threads: 16, rows: 1 };
    match kq {
        Kq::Q6k if ff / 32 == 16 => (experts_out_as(kq, ff, Shape { threads: 8, rows: 1 }), 1),
        _ if few && fits(ff / 32, sixteen.threads) => (experts_out_as(kq, ff, sixteen), 1),
        _ => (experts_out(kq), ROWS_OUT),
    }
}

/// Gate and up's kernel for a layer whose gate and up are in `kq`, with rows of `cols`, and the
/// rows of each a workgroup takes (dispatch (ff / rows, used, count)): `experts_in(kq)`, but with
/// `few` (`fewer_threads`) 4 threads a row (`experts_in_as`, 4 x 1), the same bits.
pub fn experts_in_sized(kq: Kq, cols: usize, ff: usize, few: bool) -> (String, usize) {
    let four = Shape { threads: 4, rows: 1 };
    match few && fits(cols / 32, four.threads) && ff % rows_in(four) == 0 {
        true => (experts_in_as(kq, cols, four), rows_in(four)),
        false => (experts_in(kq), ROWS_IN),
    }
}

/// Whether the VRAM experts' kernels take fewer threads a row (`experts_in_sized`, `experts_out_sized`): with
/// KEYHOLE_KQ_SHAPE=1, to compare. NVIDIA's cards had them from release 0.1.14 to 0.1.18 and have kernels that read each
/// input once for several rows since (`kquant_wide::chosen`). On an RTX 3070 Laptop GPU, unsloth's UD-IQ4_XS (gate
/// and up IQ4_XS, down Q4_K), us a layer's 8 picks at the median of 21 rounds in alternation, the
/// same bits in every shape (kbench kqstep, results/kernels-kq.md): gate and up 88.0 as built and
/// 47.9 with 4 threads a row, down 41.4 and 30.3 with 16, both 131.9 and 79.7. On the RX 7900 GRE
/// the same shapes are slower (46.2 for 27.3, 13.4 for 12.4).
pub fn fewer_threads() -> bool {
    std::env::var("KEYHOLE_KQ_SHAPE").is_ok_and(|v| v == "1")
}

/// Whether a row of `units` can be laid on `threads` threads (`partials`).
pub fn fits(units: usize, threads: usize) -> bool {
    units % 32 == 0 || (units < 32 && units % threads == 0)
}

/// `experts_in` with `rows` rows a workgroup (dispatch (ff / rows, used, count)): every number of
/// rows gives every row the same bits.
pub fn experts_in_with(kq: Kq, rows: usize) -> String {
    shared([ROUTED, DOT4, decode(kq), &swap(EXPERTS_IN, "ROWS_PER", &rows.to_string())].concat())
}

/// `experts_out` with `rows` rows a workgroup (dispatch (cols / rows, count)).
pub fn experts_out_with(kq: Kq, rows: usize) -> String {
    shared([ROUTED, DOT4, decode(kq), &swap(EXPERTS_OUT, "ROWS_PER", &rows.to_string())].concat())
}

/// How a kernel lays a row's 32 thread-sums on its threads: `threads` threads a row (1 to 32, a
/// power of two), each taking `rows` rows. Thread k of a row's threads holds the sums k,
/// k + threads, ..., k + 32 - threads, and each sum is the units of the row a thread of 32 would
/// take, in its order; all 32 go into workgroup memory and are halved there as a row of 32
/// threads halves them. So every row has the bits a row of 32 threads has, whatever the shape.
/// (Two of a thread's own sums added in its registers do not keep them: the driver's compiler
/// folds such an add into the fused multiply-add that made one of them.)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Shape {
    pub threads: usize,
    pub rows: usize,
}

/// The units of a row of `units` that thread k of `threads` takes, as offsets from k: entry s is
/// sum k + threads s, whose units are k + threads s, k + threads s + 32, ..., in that order.
/// Rows of a multiple of 32 units, or of fewer units than 32 that `threads` divides: then the
/// sums past the units have none, and are 0.0.
pub(crate) fn partials(units: usize, threads: usize) -> Vec<Vec<usize>> {
    assert!(threads.is_power_of_two() && threads <= 32 && (units % 32 == 0 || (units < 32 && units % threads == 0)), "{units} units a row on {threads} threads");
    (0..32 / threads).map(|s| (0..).map(|m| threads * s + 32 * m).take_while(|&o| o < units).collect()).collect()
}

/// A unit's 8 vec4 of weights into a sum, the input at `src[xb..]`: the fused multiply-adds of
/// every kernel here, in their order.
const CHAIN: &str = r#"
fn chain(n: Unit, u: u32, xb: u32, acc: f32) -> f32 {
    var a = acc;
    for (var v = 0u; v < 8u; v++) {
        a = dot4(weights(n, v), src[xb + place(u, v)], a);
    }
    return a;
}
"#;

/// The text of a shape's work for the thread's rows (`rows`, 0, 1, ...): its loads, every one
/// asked for before any is used; its sums, `p{r}_{s}`; and each into `parts`, the thread's sum s
/// of its row r at `parts[(r * S + s) * 64 + lane]` (S = 32 / threads): a column of its own, so
/// that a wave's 64 threads write and read 64 neighbouring words. `unit(r, off)` is the call
/// that reads a unit, `xb(r)` where the row's input starts, `guard(r)` whether the row is
/// computed at all.
fn shaped_sums(units: usize, shape: Shape, rows: &[usize], unit: impl Fn(usize, usize) -> String, xb: impl Fn(usize) -> String, guard: impl Fn(usize) -> Option<String>) -> String {
    let layout = partials(units, shape.threads);
    let mut text = String::new();
    let open = |r: usize| guard(r).map_or(String::new(), |g| format!("    if ({g}) {{\n"));
    let close = |r: usize| if guard(r).is_some() { "    }\n" } else { "" };
    for &r in rows {
        for (s, offs) in layout.iter().enumerate() {
            for i in 0..offs.len() {
                text += &format!("    var n{r}_{s}_{i}: Unit;\n");
            }
        }
        text += &open(r);
        for (s, offs) in layout.iter().enumerate() {
            for (i, &off) in offs.iter().enumerate() {
                text += &format!("        n{r}_{s}_{i} = {};\n", unit(r, off));
            }
        }
        text += close(r);
    }
    for &r in rows {
        for s in 0..layout.len() {
            text += &format!("    var p{r}_{s} = 0.0;\n");
        }
        text += &open(r);
        for (s, offs) in layout.iter().enumerate() {
            for (i, &off) in offs.iter().enumerate() {
                text += &format!("        p{r}_{s} = chain(n{r}_{s}_{i}, k + {off}u, {}, p{r}_{s});\n", xb(r));
            }
        }
        text += close(r);
        for s in 0..layout.len() {
            text += &format!("    parts[({r}u * S + {s}u) * 64u + lane] = p{r}_{s};\n");
        }
    }
    text
}

/// The halving of each of the thread's `rows` rows of 32 sums in `parts` (`shaped_sums`'s
/// places), as 32 threads halve them: every level a barrier, then sum j += sum j + half for each
/// j < half. While half is P or more both are the thread's own (its sums s and s + half / P), then
/// thread k's and thread k + half's. A row's total is then at `parts[r * S * 64 + g * P]`.
fn halving(rows: usize) -> String {
    format!(
        "    for (var half = 16u; half > 0u; half >>= 1u) {{
        workgroupBarrier();
        if (half >= P) {{
            for (var s = 0u; s < half / P; s++) {{
                for (var r = 0u; r < {rows}u; r++) {{
                    let at = (r * S + s) * 64u + lane;
                    parts[at] += parts[at + half / P * 64u];
                }}
            }}
        }} else if (k < half) {{
            for (var r = 0u; r < {rows}u; r++) {{
                let at = r * S * 64u + lane;
                parts[at] += parts[at + half];
            }}
        }}
    }}
    workgroupBarrier();
"
    )
}

/// EXPERTS_IN in a shape: a workgroup of 64 threads is 64 / threads groups of `threads`, the
/// first half on gate's rows and the second on up's, each group `rows` rows one after another;
/// so a workgroup takes 32 / threads * rows rows of gate and of up of one pick of one position.
/// Dispatch (FF / that, used, count).
const EXPERTS_IN_SHAPED: &str = r#"
override COLS: u32;
override FF: u32;
override GATE: u32;
override EXPERT: u32;
const P = THREADSu;   // threads a row
const S = 32u / P;    // sums a thread holds of a row
const G = 64u / P;    // groups of P threads
const Q = ROWSu;      // rows a group
const R = G / 2u * Q; // rows of gate and of up a workgroup

@group(0) @binding(0) var<storage, read> routeds: array<Routed>;  // [position]: its experts in VRAM
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;     // the layer's experts in VRAM
@group(0) @binding(2) var<storage, read> src: array<vec4<f32>>;   // [position][COLS / 4]
@group(0) @binding(3) var<storage, read_write> act: array<f32>;   // [position][12][FF]

var<workgroup> parts: array<f32, 64u * S * Q>; // [row of the group * S + sum of the thread][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.z;
    let j = group.y;
    let first = group.x * R;
    if (j >= routeds[at].n) {
        return;
    }
    let g = lane / P;
    let k = lane % P;
    let m = routeds[at].slot[j / 4u][j % 4u] * EXPERT + g / (G / 2u) * GATE;
    let row = first + g % (G / 2u) * Q;
    let xb = at * (COLS / 4u);
#SUMS
#HALVING
    if (lane < R) {
        let at_row = lane % Q * S * 64u + lane / Q * P;
        let gate = parts[at_row];
        act[(at * 12u + j) * FF + first + lane] = gate / (1.0 + exp(-gate)) * parts[at_row + G / 2u * P];
    }
}
"#;

/// EXPERTS_OUT in a shape: a workgroup of 64 threads takes `rows` rows of down for every pick of
/// one position; its 64 / threads groups take picks g, g + groups, ... (up to 12), each all the
/// rows. Dispatch (COLS / rows, count).
const EXPERTS_OUT_SHAPED: &str = r#"
override COLS: u32;
override FF: u32;
override GATE: u32;
override EXPERT: u32;
const P = THREADSu;      // threads a row
const S = 32u / P;       // sums a thread holds of a row
const G = 64u / P;       // groups of P threads
const R = ROWSu;         // rows a workgroup
const I = (11u + G) / G; // picks a group

@group(0) @binding(0) var<storage, read> routeds: array<Routed>;  // [position]
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> src: array<vec4<f32>>;   // act [position][12][FF / 4]
@group(0) @binding(3) var<storage, read_write> mix: array<f32>;   // [position][COLS]

var<workgroup> parts: array<f32, 64u * S * I * R>; // [(pick of the group * R + row) * S + sum of the thread][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.y;
    let first = group.x * R;
    let n = routeds[at].n;
    let g = lane / P;
    let k = lane % P;
#PICKS
#SUMS
#HALVING
    if (lane < R) {
        var sum = 0.0;
        for (var j = 0u; j < n; j++) {
            sum = fma(routeds[at].weight[j / 4u][j % 4u], parts[(j / G * R + lane) * S * 64u + j % G * P], sum);
        }
        mix[at * COLS + first + lane] = sum;
    }
}
"#;

/// A step's dense product in a shape: 64 / threads groups of `threads`, each `rows` rows one
/// after another, one position a workgroup (x). Dispatch `groups_of(rows, count, 64 / threads *
/// rows)`.
const PRODUCT_SHAPED: &str = r#"
override ROWS: u32;
override BLOCKS: u32;
const P = THREADSu;
const S = 32u / P;
const G = 64u / P;
const Q = ROWSu;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> src: array<vec4<f32>>; // [position][BLOCKS * 64]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [position][ROWS]

var<workgroup> parts: array<f32, 64u * S * Q>; // [row of the group * S + sum of the thread][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let tile = group.y + 256u * group.z;
    if (tile * G * Q >= ROWS) {
        return;
    }
    let g = lane / P;
    let k = lane % P;
    let row = (tile * G + g) * Q;
    let m = 0u;
    let xb = min(group.x, pp.count - 1u) * BLOCKS * 64u;
#SUMS
#HALVING
    let r = tile * G * Q + lane;
    if (lane < G * Q && r < ROWS && group.x < pp.count) {
        y[group.x * ROWS + r] = parts[lane % Q * S * 64u + lane / Q * P];
    }
}
"#;

fn shaped(text: &str, shape: Shape) -> String {
    swap(&swap(text, "THREADSu", &format!("{}u", shape.threads)), "ROWSu", &format!("{}u", shape.rows))
}

/// Gate, up and their activation in `shape`, gate and up in `kq` of rows of `cols`: what
/// `experts_in` gives, to the bit. Dispatch (ff / (32 / threads * rows), used, count).
pub fn experts_in_as(kq: Kq, cols: usize, shape: Shape) -> String {
    let rows: Vec<usize> = (0..shape.rows).collect();
    let sums = shaped_sums(cols / 32, shape, &rows, |r, off| format!("unit(m, FF, COLS / 256u, row + {r}u, k + {off}u)"), |_| "xb".into(), |_| None);
    let text = swap(&shaped(EXPERTS_IN_SHAPED, shape), "#SUMS", &sums);
    shared([ROUTED, DOT4, decode(kq), CHAIN, &swap(&text, "#HALVING", &halving(shape.rows))].concat())
}

/// Rows of gate and of up a workgroup of `experts_in_as` takes in `shape`.
pub fn rows_in(shape: Shape) -> usize {
    32 / shape.threads * shape.rows
}

/// Down and the weighted sum in `shape`, down in `kq` of rows of `ff`: what `experts_out`
/// gives, to the bit. Dispatch (cols / rows, count).
pub fn experts_out_as(kq: Kq, ff: usize, shape: Shape) -> String {
    let groups = 64 / shape.threads;
    let picks = 12usize.div_ceil(groups);
    let mut text = String::new();
    for i in 0..picks {
        text += &format!("    let j{i} = g + {}u;\n    var m{i} = 0u;\n    if (j{i} < n) {{\n        m{i} = routeds[at].slot[j{i} / 4u][j{i} % 4u] * EXPERT + 2u * GATE;\n    }}\n", groups * i);
    }
    // A row here is the pair (pick of the group, row): r = i * rows + row.
    let all: Vec<usize> = (0..picks * shape.rows).collect();
    let sums = shaped_sums(
        ff / 32,
        shape,
        &all,
        |r, off| format!("unit(m{}, COLS, FF / 256u, first + {}u, k + {off}u)", r / shape.rows, r % shape.rows),
        |r| format!("(at * 12u + j{}) * (FF / 4u)", r / shape.rows),
        |r| Some(format!("j{} < n", r / shape.rows)),
    );
    let text = swap(&swap(&shaped(EXPERTS_OUT_SHAPED, shape), "#PICKS", &text), "#SUMS", &sums);
    shared([ROUTED, DOT4, decode(kq), CHAIN, &swap(&text, "#HALVING", &halving(picks * shape.rows))].concat())
}

/// A step's product of a dense matrix in `kq` of rows of `cols` in `shape`: what `product(kq,
/// 1, 1)` gives, to the bit. Bindings and constants as `product`'s; dispatch `groups_of(rows,
/// count, rows_a_group(shape))`.
pub fn step_as(kq: Kq, cols: usize, shape: Shape) -> String {
    let rows: Vec<usize> = (0..shape.rows).collect();
    let sums = shaped_sums(cols / 32, shape, &rows, |r, off| format!("unit(m, ROWS, BLOCKS, min(row + {r}u, ROWS - 1u), k + {off}u)"), |_| "xb".into(), |_| None);
    let text = swap(&shaped(PRODUCT_SHAPED, shape), "#SUMS", &sums);
    shared([POS, DOT4, decode(kq), CHAIN, &swap(&text, "#HALVING", &halving(shape.rows))].concat())
}

/// Rows a workgroup of `step_as` takes in `shape`.
pub fn rows_a_group(shape: Shape) -> usize {
    64 / shape.threads * shape.rows
}

/// Whether a step's and a short run's (up to 8 positions) products of a dense matrix whose rows
/// have `cols` weights take `step_as` with 8 threads a row, a position a workgroup (qwen4/quants.rs
/// `kproduct`): rows of fewer than 32 units that 8 divides, where `product`'s 32 threads a row leave
/// all but the row's units idle (UD-IQ4_XS's hc_attn_up and hc_ffn_up, Q6_K rows of 256 weights: 8
/// units). The same bits as `product`. On those matrices read cold (`kbench kqnarrow`), us a matrix:
/// a step 6.49 to 5.18, a run of two 10.88 to 5.72, of three 10.97 to 6.62, of four 10.96 to 7.12, of
/// six 21.13 to 8.76, of eight 21.24 to 10.92 (`run_shape`'s 1x1, 4x4 and 4x8 as before). A batch's
/// pieces keep their shape. KEYHOLE_NARROW=0: as before (to compare).
pub fn narrow_rows(cols: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let units = cols / 32;
    units < 32 && units % 8 == 0 && *ON.get_or_init(|| std::env::var_os("KEYHOLE_NARROW").is_none_or(|v| v != "0"))
}

/// Workgroups of a product of `rows` rows for `count` positions, `per` rows a workgroup.
pub fn groups_of(rows: usize, count: usize, per: usize) -> (u32, u32, u32) {
    let tiles = rows.div_ceil(per);
    (count as u32, tiles.min(256) as u32, tiles.div_ceil(256) as u32)
}

/// The most positions a short run may have for its experts to be shared (`run_shares`): a pair's
/// share is a word of 4-bit fields, one a position.
pub const SHARE_MOST: usize = 8;

/// Which pairs of a short run's VRAM experts share an expert. For each (position, pick),
/// `shares[position * 12 + pick]`: where no earlier position of the run picked the pair's expert,
/// a word of eight 4-bit fields, field p the pick of position p that took the same expert (the
/// pair's own pick in its own position's field), or 15 where position p did not; else, and for a
/// pick past its position's n or a position past the run, every bit set. One workgroup of 96
/// threads, a pair each, the run's slots in workgroup memory; dispatch (1, 1, 1).
const RUN_SHARES: &str = r#"
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> routeds: array<Routed>;   // [position]
@group(0) @binding(2) var<storage, read_write> shares: array<u32>; // [position][12]

var<workgroup> slots: array<u32, 96>; // [position][12]: the pick's slot, every bit set past n

@compute @workgroup_size(96)
fn main(@builtin(local_invocation_index) lane: u32) {
    let t = lane / 12u;
    let j = lane % 12u;
    var s = 0xffffffffu;
    if (t < pp.count) {
        if (j < routeds[t].n) {
            s = routeds[t].slot[j / 4u][j % 4u];
        }
    }
    slots[lane] = s;
    workgroupBarrier();
    var share = 0xffffffffu;
    if (s != 0xffffffffu) {
        var first = true;
        for (var i = 0u; i < 12u * t; i++) {
            first = first && slots[i] != s;
        }
        if (first) {
            share = insertBits(share, j, 4u * t, 4u);
            for (var i = 12u * (t + 1u); i < 96u; i++) {
                if (slots[i] == s) {
                    share = insertBits(share, i % 12u, 4u * (i / 12u), 4u);
                }
            }
        }
    }
    shares[lane] = share;
}
"#;

/// Gate, up and their activation for a short run, each expert's rows read once for all the
/// positions that picked it. EXPERTS_IN's workgroup (R rows of one pick of one position, 32
/// threads on the gate's rows and 32 on the up's) whose pair is the first of the run to pick its
/// expert (`shares`) takes every pair that picked it: each thread asks for a unit of the rows and
/// decodes it once, and adds it into each pair's own sum in EXPERTS_IN's order; each pair's 32
/// sums are halved as EXPERTS_IN halves them, and its activation written where EXPERTS_IN writes
/// it. The other pairs' workgroups do nothing. So every activation has EXPERTS_IN's bits.
/// Dispatch (used, count, FF / R), the positions together as `experts_in_together`.
const EXPERTS_IN_SHARED: &str = r#"
override COLS: u32;
override FF: u32;
override GATE: u32;
override EXPERT: u32;
const R = ROWS_PERu;
const T = 8u; // SHARE_MOST

@group(0) @binding(0) var<storage, read> routeds: array<Routed>;  // [position]
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;     // the layer's experts in VRAM
@group(0) @binding(2) var<storage, read> xin: array<vec4<f32>>;   // [position][COLS / 4]
@group(0) @binding(3) var<storage, read_write> act: array<f32>;   // [position][12][FF]
@group(0) @binding(4) var<storage, read> shares: array<u32>;      // [position][12]: RUN_SHARES

var<workgroup> parts: array<f32, 64u * R * T>; // [position * R + row][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.y;
    let j = group.x;
    let first = group.z * R;
    let share = shares[at * 12u + j];
    let slot = routeds[at].slot[j / 4u][j % 4u]; // asked for beside the share: its place is read only where the share says
    if (extractBits(share, 4u * at, 4u) == 15u) {
        return;
    }
    // the levels
    let m = slot * EXPERT + lane / 32u * GATE;
#DECLS
    for (var u = lane % 32u; u < COLS / 32u; u += 32u) {
#ADDS
    }
#PARTS
    for (var half = 16u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane % 32u < half) {
            for (var s = 0u; s < R * T; s++) {
                if (extractBits(share, 4u * (s / R), 4u) != 15u) {
                    parts[s * 64u + lane] += parts[s * 64u + lane + half];
                }
            }
        }
    }
    workgroupBarrier();
    if (lane < R * T) {
        let t = lane / R;
        let jt = extractBits(share, 4u * t, 4u);
        if (jt != 15u) {
            let gate = parts[lane * 64u];
            act[(t * 12u + jt) * FF + first + lane % R] = gate / (1.0 + exp(-gate)) * parts[lane * 64u + 32u];
        }
    }
}
"#;

/// Down for a short run, each expert's rows read once for all the positions that picked it, in
/// a shape (`Shape`): a workgroup takes 64 / threads * rows rows of down of one pick of one
/// position, each row walked as EXPERTS_OUT_SHAPED walks it. The workgroup whose pair is the first
/// of the run to pick its expert (`shares`) takes every pair that picked it: each thread asks for
/// its units once and adds them into each pair's sums in their order, each pair's 32 sums are
/// halved in workgroup memory as 32 threads halve them, and each pair's row is written apart into
/// `downs`; the other pairs' workgroups do nothing. So every pair's row has the bits it has in
/// EXPERTS_OUT before the weighted sum, which RUN_WEIGHTED then takes in the picks' order.
/// Dispatch (used, count, COLS / (64 / threads * rows)).
const EXPERTS_OUT_SHARED: &str = r#"
override COLS: u32;
override FF: u32;
override GATE: u32;
override EXPERT: u32;
const P = THREADSu;   // threads a row
const S = 32u / P;    // sums a thread holds of a row
const G = 64u / P;    // groups of P threads
const Q = ROWSu;      // rows a group
const R = G * Q;      // rows a workgroup
const T = 8u;         // SHARE_MOST

@group(0) @binding(0) var<storage, read> routeds: array<Routed>;  // [position]
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> src: array<vec4<f32>>;   // act [position][12][FF / 4]
@group(0) @binding(3) var<storage, read_write> downs: array<f32>; // [position][12][COLS]
@group(0) @binding(4) var<storage, read> shares: array<u32>;      // [position][12]: RUN_SHARES

var<workgroup> parts: array<f32, 64u * S * Q * T>; // [((position * Q + row of the group) * S + sum of the thread)][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.y;
    let j = group.x;
    let first = group.z * R;
    let share = shares[at * 12u + j];
    if (extractBits(share, 4u * at, 4u) == 15u) {
        return;
    }
    let g = lane / P;
    let k = lane % P;
    let m = routeds[at].slot[j / 4u][j % 4u] * EXPERT + 2u * GATE;
    let row = first + g * Q;
#SUMS
#HALVING
    if (lane < R * T) {
        let t = lane / R;
        let r = lane % R; // the workgroup's row: of group r / Q, its row r % Q
        let jt = extractBits(share, 4u * t, 4u);
        if (jt != 15u) {
            downs[(t * 12u + jt) * COLS + first + r] = parts[(t * Q + r % Q) * S * 64u + r / Q * P];
        }
    }
}
"#;

/// mix[position] = the weighted sum of the position's VRAM experts' rows of down in `downs`
/// (EXPERTS_OUT_SHARED), a fused multiply-add a pick from zero in the order of its picks, as
/// EXPERTS_OUT sums them; zeros where it has none. Dispatch (COLS / 64, count).
const RUN_WEIGHTED: &str = r#"
override COLS: u32;

@group(0) @binding(0) var<storage, read> routeds: array<Routed>;  // [position]
@group(0) @binding(1) var<storage, read> downs: array<f32>;       // [position][12][COLS]
@group(0) @binding(2) var<storage, read_write> mix: array<f32>;   // [position][COLS]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.y;
    let c = group.x * 64u + lane;
    var sum = 0.0;
    for (var j = 0u; j < routeds[at].n; j++) {
        sum = fma(routeds[at].weight[j / 4u][j % 4u], downs[(at * 12u + j) * COLS + c], sum);
    }
    mix[at * COLS + c] = sum;
}
"#;

/// The kernel of `shares` for a short run of up to SHARE_MOST positions (RUN_SHARES). Bindings:
/// Pos (its count), the positions' Routed, shares [position][12] (u32).
pub fn run_shares() -> String {
    [POS, ROUTED, RUN_SHARES].concat()
}

/// Gate, up and their activation for a short run of up to SHARE_MOST positions, each expert
/// read once (EXPERTS_IN_SHARED): `experts_in_together`'s bindings and bits, and the run's shares
/// (`run_shares`) at binding 4. Dispatch (used, count, FF / ROWS_IN).
pub fn experts_in_shared(kq: Kq) -> String {
    // Each position's sums in variables of their own, written out: an array of them, indexed in
    // a loop the driver does not unroll at 8, would be kept in memory.
    let (mut decls, mut adds, mut parts) = (String::new(), String::new(), String::new());
    for t in 0..SHARE_MOST {
        decls += &format!("    let j{t} = extractBits(share, {}u, 4u);\n", 4 * t);
        for i in 0..ROWS_IN {
            decls += &format!("    var acc{t}_{i} = 0.0;\n");
            parts += &format!("    parts[{}u * 64u + lane] = acc{t}_{i};\n", t * ROWS_IN + i);
        }
    }
    // A unit's 8 vec4 of weights decoded once, then for each pair its 8 vec4 of input asked for
    // together and added in their order (as `unrolled` writes a unit out).
    for i in 0..ROWS_IN {
        adds += &format!("        let n{i} = unit(m, FF, COLS / 256u, first + {i}u, u);\n");
        for v in 0..8 {
            adds += &format!("        let w{i}_{v} = weights(n{i}, {v}u);\n");
        }
        for t in 0..SHARE_MOST {
            adds += &format!("        if (j{t} != 15u) {{\n");
            for v in 0..8 {
                adds += &format!("            let x{v} = xin[{t}u * (COLS / 4u) + place(u, {v}u)];\n");
            }
            for v in 0..8 {
                adds += &format!("            acc{t}_{i} = dot4(w{i}_{v}, x{v}, acc{t}_{i});\n");
            }
            adds += "        }\n";
        }
    }
    let text = swap(&swap(&swap(EXPERTS_IN_SHARED, "#DECLS", &decls), "#ADDS", &adds), "#PARTS", &parts);
    shared([ROUTED, DOT4, decode(kq), &swap(&text, "ROWS_PER", &ROWS_IN.to_string())].concat())
}

/// The shape of `experts_out_shared` for rows of down of `ff`: 16 threads a row where a row has 16
/// units (Qwen4-35B-A3B's 512), else 32; a row a group.
pub fn shared_out_shape(ff: usize) -> Shape {
    Shape { threads: (ff / 32).min(32), rows: 1 }
}

/// Rows a workgroup of `experts_out_shared` takes in `shape`.
pub fn rows_out_shared(shape: Shape) -> usize {
    64 / shape.threads * shape.rows
}

/// Down for a short run of up to SHARE_MOST positions, each expert read once
/// (EXPERTS_OUT_SHARED), down in `kq` of rows of `ff`, in `shape`. Bindings: the positions'
/// Routed, the layer's experts, act [position][12][ff], downs [position][12][cols], the run's
/// shares. Each pair's row of down has the bits `experts_out` gives it before the weighted sum
/// (`run_weighted`). Dispatch (used, count, cols / rows_out_shared(shape)).
pub fn experts_out_shared(kq: Kq, ff: usize, shape: Shape) -> String {
    assert!(rows_out_shared(shape) * SHARE_MOST <= 64, "a workgroup writes each pair's rows with a thread each");
    let layout = partials(ff / 32, shape.threads);
    let mut sums = String::new();
    // Each row's units, asked for and decoded once for every pair.
    for q in 0..shape.rows {
        for (s, offs) in layout.iter().enumerate() {
            for (i, &off) in offs.iter().enumerate() {
                sums += &format!("    let n{q}_{s}_{i} = unit(m, COLS, FF / 256u, row + {q}u, k + {off}u);\n");
                for v in 0..8 {
                    sums += &format!("    let w{q}_{s}_{i}_{v} = weights(n{q}_{s}_{i}, {v}u);\n");
                }
            }
        }
    }
    // Each pair's inputs of those units asked for together, then its sums from zero in a row's
    // order, into its column of `parts`.
    for t in 0..SHARE_MOST {
        sums += &format!("    let j{t} = extractBits(share, {}u, 4u);\n    if (j{t} != 15u) {{\n        let xb{t} = ({t}u * 12u + j{t}) * (FF / 4u);\n", 4 * t);
        for (s, offs) in layout.iter().enumerate() {
            for (i, &off) in offs.iter().enumerate() {
                for v in 0..8 {
                    sums += &format!("        let x{s}_{i}_{v} = src[xb{t} + place(k + {off}u, {v}u)];\n");
                }
            }
        }
        for q in 0..shape.rows {
            for (s, offs) in layout.iter().enumerate() {
                sums += &format!("        var p{t}_{q}_{s} = 0.0;\n");
                for i in 0..offs.len() {
                    for v in 0..8 {
                        sums += &format!("        p{t}_{q}_{s} = dot4(w{q}_{s}_{i}_{v}, x{s}_{i}_{v}, p{t}_{q}_{s});\n");
                    }
                }
                sums += &format!("        parts[(({t}u * Q + {q}u) * S + {s}u) * 64u + lane] = p{t}_{q}_{s};\n");
            }
        }
        sums += "    }\n";
    }
    // `halving`'s levels for each pair's rows: (t * Q + r) for `halving`'s r.
    let halving = "    for (var half = 16u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        for (var t = 0u; t < T; t++) {
            if (extractBits(share, 4u * t, 4u) != 15u) {
                if (half >= P) {
                    for (var s = 0u; s < half / P; s++) {
                        for (var r = 0u; r < Q; r++) {
                            let a = ((t * Q + r) * S + s) * 64u + lane;
                            parts[a] += parts[a + half / P * 64u];
                        }
                    }
                } else if (k < half) {
                    for (var r = 0u; r < Q; r++) {
                        let a = (t * Q + r) * S * 64u + lane;
                        parts[a] += parts[a + half];
                    }
                }
            }
        }
    }
    workgroupBarrier();
";
    let text = swap(&swap(&shaped(EXPERTS_OUT_SHARED, shape), "#SUMS", &sums), "#HALVING", halving);
    shared([ROUTED, DOT4, decode(kq), &text].concat())
}

/// The weighted sum of a short run's rows of down (RUN_WEIGHTED). Bindings: the positions'
/// Routed, downs [position][12][cols], mix [position][cols]; constant COLS. Dispatch (cols / 64,
/// count).
pub fn run_weighted() -> String {
    [ROUTED, RUN_WEIGHTED].concat()
}

/// A short run's VRAM experts by expert, from its Routed, for kquant_rows' kernels: the run's
/// experts in the order first picked, a column each (`columns[c]`: the expert's first vec4 in
/// the layer's buffer, its first pair, its pairs, 0; past the run's experts, up to 96, all 0),
/// the pairs by column and then by position (`xrow[pair]`: 12 times its position and its place
/// among the position's VRAM experts, its row of act), `take[position * 12 + pick]`: the
/// pick's pair, and `dispatch`: (GROUPS, the run's experts, 1), for a dispatch of a workgroup a
/// GROUPS rows by column. One workgroup of 96 threads, a (position, pick) each; dispatch (1, 1, 1).
const RUN_COLUMNS: &str = r#"
override EXPERT: u32; // vec4 of an expert in the layer's buffer
override GROUPS: u32; // workgroups of rows a column, for `dispatch`

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> routeds: array<Routed>;           // [position]
@group(0) @binding(2) var<storage, read_write> columns: array<vec4<u32>>;  // [column]
@group(0) @binding(3) var<storage, read_write> xrow: array<u32>;           // [pair]
@group(0) @binding(4) var<storage, read_write> take: array<u32>;           // [position][12]
@group(0) @binding(5) var<storage, read_write> dispatch: array<u32>;       // x, y, z

var<workgroup> slots: array<u32, 96>; // [position][12]: the pick's slot, every bit set past n
var<workgroup> pairs: array<u32, 96>; // where the pick is its expert's first: the expert's pairs, else 0

@compute @workgroup_size(96)
fn main(@builtin(local_invocation_index) lane: u32) {
    let t = lane / 12u;
    let j = lane % 12u;
    var s = 0xffffffffu;
    if (t < pp.count) {
        if (j < routeds[t].n) {
            s = routeds[t].slot[j / 4u][j % 4u];
        }
    }
    slots[lane] = s;
    workgroupBarrier();
    // The expert's first pick, and the pick's place among the expert's.
    var lead = lane;
    var rank = 0u;
    var many = 0u;
    for (var i = 0u; i < 96u; i++) {
        if (s != 0xffffffffu && slots[i] == s) {
            lead = min(lead, i);
            rank += select(0u, 1u, i < lane);
            many += 1u;
        }
    }
    pairs[lane] = select(0u, many, s != 0xffffffffu && lead == lane);
    workgroupBarrier();
    var column = 0u;
    var start = 0u;
    var experts = 0u;
    for (var i = 0u; i < 96u; i++) {
        let firsts = select(0u, 1u, pairs[i] > 0u);
        experts += firsts;
        if (i < lead) {
            column += firsts;
            start += pairs[i];
        }
    }
    if (s != 0xffffffffu) {
        xrow[start + rank] = lane;
        take[lane] = start + rank;
        if (lead == lane) {
            // The positions of the expert's pairs, 4 bits each in the pairs' order: the fourth word.
            var positions = 0u;
            var k = 0u;
            for (var i = 0u; i < 96u; i++) {
                if (slots[i] == s) {
                    positions = insertBits(positions, i / 12u, 4u * k, 4u);
                    k += 1u;
                }
            }
            columns[column] = vec4<u32>(s * EXPERT, start, many, FOURTH);
        }
    }
    if (lane >= experts) {
        columns[lane] = vec4<u32>(0u);
    }
    if (lane == 0u) {
        dispatch[0] = GROUPS;
        dispatch[1] = experts;
        dispatch[2] = 1u;
    }
}
"#;

/// Gate, up and their activation for a short run by expert, a column of `run_columns` each:
/// EXPERTS_IN's workgroup (R rows, 32 threads on the gate's rows and 32 on the up's) for every
/// pair of the column, each thread asking for a unit of the rows and decoding it once and adding
/// it into each pair's own sum in EXPERTS_IN's order; each pair's 32 sums are halved as
/// EXPERTS_IN halves them and its activation written where EXPERTS_IN writes it. So every
/// activation has EXPERTS_IN's bits. Dispatch (FF / R, the run's experts, 1): `run_columns`'
/// `dispatch`.
const EXPERTS_IN_COLUMNS: &str = r#"
override COLS: u32;
override FF: u32;
override GATE: u32;
override EXPERT: u32;
const R = ROWS_PERu;
const T = 8u; // SHARE_MOST

@group(0) @binding(0) var<storage, read> columns: array<vec4<u32>>;  // RUN_COLUMNS'
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;         // the layer's experts in VRAM
@group(0) @binding(2) var<storage, read> xin: array<vec4<f32>>;       // [position][COLS / 4]
@group(0) @binding(3) var<storage, read_write> act: array<f32>;       // [position][12][FF]
@group(0) @binding(4) var<storage, read> xrow: array<u32>;            // [pair]: its row of act, 12 times its position and its pick

var<workgroup> parts: array<f32, 64u * R * T>; // [pair of the column * R + row][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let column = columns[group.y];
    let n = column.z;
    let first = group.x * R;
    let m = column.x + lane / 32u * GATE;
#DECLS
    for (var u = lane % 32u; u < COLS / 32u; u += 32u) {
#ADDS
    }
#PARTS
    for (var half = 16u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane % 32u < half) {
            for (var s = 0u; s < R * n; s++) {
                parts[s * 64u + lane] += parts[s * 64u + lane + half];
            }
        }
    }
    workgroupBarrier();
    if (lane < R * n) {
        let gate = parts[lane * 64u];
        act[xrow[column.y + lane / R] * FF + first + lane % R] = gate / (1.0 + exp(-gate)) * parts[lane * 64u + 32u];
    }
}
"#;

/// The kernel of a short run's columns (RUN_COLUMNS). Bindings: Pos (its count), the positions'
/// Routed, columns (96 vec4), xrow (96 u32), take [position][12], dispatch (3 u32, an indirect
/// dispatch's); constants EXPERT and GROUPS.
pub fn run_columns() -> String {
    [POS, ROUTED, &swap(RUN_COLUMNS, "FOURTH", "positions")].concat()
}

/// `run_columns` with a column's fourth word 0, as kquant_rows' kernels take it.
pub fn run_columns_zero() -> String {
    [POS, ROUTED, &swap(RUN_COLUMNS, "FOURTH", "0u")].concat()
}

/// Gate, up and their activation for a short run by expert (EXPERTS_IN_COLUMNS), gate and up in
/// `kq`: `experts_in`'s bits. Bindings: `run_columns`' columns, the layer's experts, x
/// [position][cols], act [position][12][ff], `run_columns`' xrow. Dispatch indirect, from
/// `run_columns`' `dispatch` with GROUPS = ff / ROWS_IN.
pub fn experts_in_columns(kq: Kq) -> String {
    // Each pair's sums in variables of their own; a unit's 8 vec4 of weights decoded once, then
    // for each pair its 8 vec4 of input asked for together and added in their order.
    let (mut decls, mut adds, mut parts) = (String::new(), String::new(), String::new());
    for t in 0..SHARE_MOST {
        decls += &format!("    let xb{t} = extractBits(column.w, {}u, 4u) * (COLS / 4u);\n", 4 * t);
        for i in 0..ROWS_IN {
            decls += &format!("    var acc{t}_{i} = 0.0;\n");
            parts += &format!("    parts[{}u * 64u + lane] = acc{t}_{i};\n", t * ROWS_IN + i);
        }
    }
    for i in 0..ROWS_IN {
        adds += &format!("        let n{i} = unit(m, FF, COLS / 256u, first + {i}u, u);\n");
        for v in 0..8 {
            adds += &format!("        let w{i}_{v} = weights(n{i}, {v}u);\n");
        }
        for t in 0..SHARE_MOST {
            let open = if t == 0 { "        {\n".to_string() } else { format!("        if ({t}u < n) {{\n") };
            adds += &open;
            for v in 0..8 {
                adds += &format!("            let x{v} = xin[xb{t} + place(u, {v}u)];\n");
            }
            for v in 0..8 {
                adds += &format!("            acc{t}_{i} = dot4(w{i}_{v}, x{v}, acc{t}_{i});\n");
            }
            adds += "        }\n";
        }
    }
    let text = swap(&swap(&swap(EXPERTS_IN_COLUMNS, "#DECLS", &decls), "#ADDS", &adds), "#PARTS", &parts);
    shared([DOT4, decode(kq), &swap(&text, "ROWS_PER", &ROWS_IN.to_string())].concat())
}

/// RUN_WEIGHTED with each pick's row of down at its pair (`take`, RUN_COLUMNS): mix[position] =
/// the weighted sum of downs[take[position * 12 + pick]] in the order of its picks, from zero.
/// Bindings: Routed, downs [pair][cols], mix, take; dispatch (cols / 64, count).
pub fn run_weighted_taken() -> String {
    let text = swap(RUN_WEIGHTED, "@group(0) @binding(2) var<storage, read_write> mix: array<f32>;   // [position][COLS]\n", "@group(0) @binding(2) var<storage, read_write> mix: array<f32>;   // [position][COLS]\n@group(0) @binding(3) var<storage, read> take: array<u32>;        // [position][12]: the pick's pair\n");
    [ROUTED, &swap(&text, "downs[(at * 12u + j) * COLS + c]", "downs[take[at * 12u + j] * COLS + c]")].concat()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{bytes, Gpu};
    use crate::kquants::tests::{input, random_blocks};
    use crate::kquants::Kq::*;
    use wgpu::Buffer;

    /// Kernel runs one after another in one pass, then `out` read back.
    fn run(gpu: &Gpu, steps: &[(&wgpu::ComputePipeline, &[&Buffer], (u32, u32, u32))], out: &Buffer, len: usize) -> Vec<f32> {
        let binds: Vec<_> = steps.iter().map(|(k, b, _)| gpu.bind(k, b)).collect();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for ((kernel, _, groups), bind) in steps.iter().zip(&binds) {
                pass.set_pipeline(kernel);
                pass.set_bind_group(0, bind, &[]);
                pass.dispatch_workgroups(groups.0, groups.1, groups.2);
            }
        }
        let mut got = vec![0f32; len];
        gpu.finish(enc, out, &gpu.staging(len as u64 * 4), &mut got);
        got
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    fn words(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn near(want: &[f32], got: &[f32], what: &str) {
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = want.iter().zip(got).map(|(w, g)| (w - g).abs()).fold(0f32, f32::max);
        assert!(scale > 0.0 && worst <= 1e-5 * scale, "{what}: off by {worst} of {scale}");
    }

    #[test]
    fn the_layout_in_vram_gives_the_file_back() {
        for (kq, blocks) in [(Q4k, 12), (Q5k, 12), (Q6k, 12), (Q6k, 13), (Iq4xs, 12), (Iq4xs, 13), (Q2k, 12), (Q2k, 13), (Q3k, 12), (Q3k, 13), (Q20, 12), (Q20, 13), (Iq3s, 12), (Iq3s, 13), (Iq3xxs, 12), (Iq3xxs, 13), (Iq2xxs, 12), (Iq2xxs, 13), (Iq2xs, 12), (Iq2xs, 13), (Iq2s, 12), (Iq2s, 13), (Iq1s, 12), (Iq1s, 13), (Iq1m, 12), (Iq1m, 13)] {
            let file = random_blocks(kq, blocks, 3);
            let mut packed = vec![0xaa; vram_bytes(kq, blocks, 256)];
            pack(kq, &file, &mut packed);
            let mut back = vec![0; file.len()];
            unpack(kq, &packed, &mut back);
            assert_eq!(back, file, "{kq:?}");
            // And in two pieces, as a copy back from VRAM goes (store.rs `copy_kq`).
            let mut pieces = vec![0; file.len()];
            unpack_blocks(kq, &packed, blocks, &mut pieces, 5..blocks);
            unpack_blocks(kq, &packed, blocks, &mut pieces, 0..5);
            assert_eq!(pieces, file, "{kq:?} in pieces");
        }
        // An expert takes its bytes in the file: Ornith-1.5-122B's 3,072 wide with experts of 1,024,
        // Ornith-1.5-35B-A3B's 2,048 wide with experts of 512, and Qwen4-35B-A3B's of the same
        // shape in unsloth's files' packings (docs/quants.md).
        let shapes = [
            (3072, 1024, Q4k, Q4k, 5_308_416),
            (3072, 1024, Q4k, Q6k, 6_119_424),
            (2048, 512, Q4k, Q4k, 1_769_472),
            (2048, 512, Q4k, Q6k, 2_039_808),
            (2048, 512, Iq4xs, Q4k, 1_703_936),
            (2048, 512, Iq4xs, Q5k, 1_835_008),
            (2048, 512, Q4k, Q5k, 1_900_544),
            (2048, 512, Q5k, Q6k, 2_301_952),
            (2048, 512, Q6k, Q6k, 2_580_480),
            (2048, 512, Q2k, Q2k, 1_032_192),
            (2048, 512, Q20, Q2k, 933_888),
            (2048, 512, Q20, Q20, 884_736),
            (2048, 512, Iq3xxs, Iq2xxs, 1_073_152),
            (2048, 512, Iq2xs, Iq2s, 942_080),
            (2048, 512, Iq1s, Iq1m, 638_976),
        ];
        for (cols, ff, gate, down, bytes) in shapes {
            let layout = Layout::new(cols, ff, [gate, gate, down]);
            assert_eq!((layout.bytes(), 2 * gate.row_bytes(cols) * ff + down.row_bytes(ff) * cols), (bytes, bytes), "{cols} {ff} {gate:?} {down:?}");
        }
        // Q3_K alone takes more in VRAM than in the file: a vec4 of scales and d a block, 112 bytes for 110.
        let q3 = Layout::new(2048, 512, [Q3k, Q3k, Q3k]);
        assert_eq!((q3.bytes(), 3 * Q3k.row_bytes(2048) * 512), (3 * 4096 * 112, 3 * 4096 * 110));
        let (cols, ff) = (512, 256);
        for (gate, down) in [(Q4k, Q6k), (Iq4xs, Q5k), (Q5k, Q6k), (Q2k, Q3k), (Q3k, Q20), (Q20, Q2k), (Iq3s, Iq3s), (Iq3xxs, Iq2xxs), (Iq2xxs, Iq3xxs), (Iq2xs, Iq2s), (Iq2s, Iq1s), (Iq1s, Iq1m), (Iq1m, Iq2xs)] {
            let m: Vec<Vec<u8>> = [gate, gate, down].iter().zip([5, 6, 7]).map(|(&kq, s)| random_blocks(kq, cols * ff / 256, s)).collect();
            let mut expert = vec![0; Layout::new(cols, ff, [gate, gate, down]).bytes()];
            pack_expert([(&m[0], gate), (&m[1], gate), (&m[2], down)], cols, ff, &mut expert);
            let mut back: Vec<Vec<u8>> = m.iter().map(|m| vec![0; m.len()]).collect();
            let [a, b, c] = &mut back[..] else { unreachable!() };
            unpack_expert(&expert, [gate, gate, down], cols, ff, [a, b, c]);
            assert_eq!(back, m, "{gate:?} {down:?}");
        }
    }

    #[test]
    fn every_kernel_compiles() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        for kq in Kq::ALL {
            let layout = Layout::new(3072, 1024, [kq, kq, kq]);
            let (rows, cols) = (3072.0, 12.0);
            let (r, t, br, bp) = batch_shape(3072);
            let (r1, t1, br1, bp1) = batch_shape(1024);
            let mut all = vec![
                (product(kq, 1, 1), vec![("ROWS", rows), ("BLOCKS", cols)]),
                (product(kq, RB, TB), vec![("ROWS", rows), ("BLOCKS", cols)]),
                (product_blocked(kq, r, t, br, bp), vec![("ROWS", rows), ("BLOCKS", cols)]),
                (product_blocked(kq, r1, t1, br1, bp1), vec![("ROWS", rows), ("BLOCKS", 4.0)]),
                (step_as(kq, 3072, Shape { threads: 16, rows: 2 }), vec![("ROWS", rows), ("BLOCKS", cols)]),
                (experts_many(kq), vec![("ROWS", rows), ("BLOCKS", 4.0), ("AT", 2.0 * layout.gate as f64)]),
                (experts_in(kq), layout.constants(3072, 1024).to_vec()),
                (experts_in_with(kq, 4), layout.constants(3072, 1024).to_vec()),
                (experts_in_as(kq, 3072, Shape { threads: 16, rows: 2 }), layout.constants(3072, 1024).to_vec()),
                (experts_out(kq), layout.constants(3072, 1024).to_vec()),
                (experts_out_with(kq, 4), layout.constants(3072, 1024).to_vec()),
                (experts_out_sized(kq, 1024, false).0, layout.constants(3072, 1024).to_vec()),
                (experts_out_sized(kq, 1024, true).0, layout.constants(3072, 1024).to_vec()),
                (together(&experts_in_sized(kq, 3072, 1024, true).0), layout.constants(3072, 1024).to_vec()),
                (experts_out_as(kq, 1024, Shape { threads: 8, rows: 1 }), layout.constants(3072, 1024).to_vec()),
            ];
            // Every shape a run of the 122B's products takes.
            for count in [2, 3, 4, 8] {
                for rows in [512, 1024, 3072, 8192, 12288, 16384, 248320] {
                    let (r, t) = run_shape(rows, 3072, count);
                    all.push((product(kq, r, t), vec![("ROWS", rows as f64), ("BLOCKS", cols)]));
                }
            }
            for (source, constants) in all {
                gpu.kernel(&source, &constants);
            }
        }
        gpu.wait();
    }

    /// Every shape `run_shape` gives a run is one `dense_products_of_a_step_and_of_a_batch` holds to
    /// the step's bits.
    #[test]
    fn a_short_run_takes_a_shape_that_is_tested() {
        for rows in [32, 512, 1024, 2048, 4096, 8192, 65536, 248320] {
            for cols in [512, 1024, 2048, 3072, 4096, 8192] {
                for count in 2..=8 {
                    let shape = run_shape(rows, cols, count);
                    assert!(SHAPES_TESTED.contains(&shape), "{rows} x {cols}, a run of {count}: {shape:?} is not tested");
                }
            }
        }
    }

    /// The shapes of `product` the tests hold to the step's bits: a batch's in the engine and
    /// kbench's, and every one a short run takes.
    const SHAPES_TESTED: [(usize, usize); 11] = [(RB, TB), (4, 8), (1, 1), (1, 2), (2, 2), (1, 4), (4, 4), (8, 4), (1, 8), (4, 5), (2, 6)];

    /// The same for `product_blocked`: every shape and blocks `batch_shape` gives, and blocks small
    /// enough that a matrix of 37 rows for 11 positions has blocks cut by its edges.
    const BLOCKED_TESTED: [(usize, usize, usize, usize); 5] = [(4, 8, 64, 16), (2, 8, 128, 16), (4, 8, 2, 3), (2, 8, 3, 1), (4, 4, 1, 2)];

    #[test]
    fn a_batch_takes_blocks_that_are_tested() {
        for cols in [256, 512, 768, 1024, 2048, 3072, 4096, 8192] {
            assert!(BLOCKED_TESTED.contains(&batch_shape(cols)), "rows of {cols}: {:?} is not tested", batch_shape(cols));
        }
    }

    /// A dense matrix of 37 rows for 11 positions: the step's kernel and the batch's give the same
    /// bits, and both what the CPU's kernel gives within the rounding of the order of the sums.
    /// So do the kernels of every shape a run takes and of a batch's blocks of workgroups, for runs
    /// of 2, 3, 4, 8 and 11.
    #[test]
    fn dense_products_of_a_step_and_of_a_batch() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (rows, count) = (37usize, 11usize);
        for (kq, cols) in [(Q4k, 1024usize), (Q6k, 1024), (Q4k, 512), (Q6k, 768), (Q5k, 1024), (Q5k, 512), (Iq4xs, 1024), (Iq4xs, 768), (Q2k, 1024), (Q2k, 512), (Q3k, 1024), (Q3k, 768), (Q20, 1024), (Q20, 512), (Iq3s, 1024), (Iq3s, 768), (Iq3xxs, 1024), (Iq3xxs, 768), (Iq2xxs, 1024), (Iq2xxs, 512), (Iq2xs, 1024), (Iq2xs, 768), (Iq2s, 1024), (Iq2s, 512), (Iq1s, 1024), (Iq1s, 768), (Iq1m, 1024), (Iq1m, 512)] {
            let file = random_blocks(kq, rows * cols / 256, 30);
            let mut packed = vec![0; vram_bytes(kq, rows, cols)];
            pack(kq, &file, &mut packed);
            let x: Vec<f32> = (0..count as u64).flat_map(|t| input(cols, 31 + t)).collect();
            let mut want = vec![0f32; count * rows];
            for t in 0..count {
                kq.gemv(&file, &x[t * cols..][..cols], &mut want[t * rows..][..rows]);
            }
            let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, count));
            let (w, xb, y) = (gpu.weights(&packed), gpu.weights(bytes(&x)), gpu.storage((count * rows * 4) as u64));
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
            let step = run(&gpu, &[(&gpu.kernel(&product(kq, 1, 1), &constants), &[&pos, &w, &xb, &y], product_groups(rows, count, 1, 1))], &y, count * rows);
            near(&want, &step, &format!("{kq:?} {cols}"));
            let shapes = SHAPES_TESTED.iter().map(|&(r, t)| (r, t, product(kq, r, t))).chain(BLOCKED_TESTED.iter().map(|&(r, t, br, bp)| (r, t, product_blocked(kq, r, t, br, bp))));
            for (r, t, source) in shapes {
                let kernel = gpu.kernel(&source, &constants);
                for n in [2, 3, 4, 8, count] {
                    gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, n));
                    let got = run(&gpu, &[(&kernel, &[&pos, &w, &xb, &y], product_groups(rows, n, r, t))], &y, n * rows);
                    assert_eq!(bits(&got), bits(&step[..n * rows]), "{kq:?} {cols}: {r} x {t}, a run of {n}: not a step's bits");
                }
            }
            gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, count));
        }
    }

    /// Three experts of each kind (gate and up in one packing, down in its own, as the models'
    /// files have them) for three positions that pick 3, 2 and 1 of them: what the CPU's kernels
    /// give (gate and up, silu, down, the weighted sum), within the rounding of the order of the
    /// sums; each position alone the bits of the run; and by expert, as a long batch computes
    /// them, the same bits as for the run. Each expert in a slot of `slot` vec4, more than its
    /// layout takes where the slot is that of a larger expert (EXPERT, `Layout::constants`).
    #[test]
    fn experts_for_a_run_alone_and_by_expert() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (cols, ff, count) = (1024usize, 512usize, 3usize);
        let picks: [&[u32]; 3] = [&[2, 0, 1], &[1, 2], &[0]];
        let weights: [&[f32]; 3] = [&[0.5, 0.3, 0.2], &[0.7, 0.3], &[1.0]];
        let x: Vec<f32> = (0..count as u64).flat_map(|t| input(cols, 60 + t)).collect();
        for (gk, down, more) in [(Q4k, Q4k, 0), (Q4k, Q6k, 0), (Iq4xs, Q5k, 0), (Q5k, Q6k, 0), (Iq4xs, Q4k, 0), (Q4k, Q5k, 37), (Q6k, Q6k, 0), (Q2k, Q3k, 0), (Q20, Q2k, 37), (Q3k, Q20, 0), (Iq3s, Q4k, 0), (Iq4xs, Iq3s, 0), (Iq3xxs, Iq2xxs, 0), (Iq2xxs, Iq3xxs, 37), (Iq2xs, Iq2s, 0), (Iq2s, Iq1s, 0), (Iq1s, Iq1m, 37), (Iq1m, Iq2xs, 0)] {
            let kinds = [gk, gk, down];
            let mut layout = Layout::new(cols, ff, kinds);
            layout.expert += more;
            let experts: Vec<[Vec<u8>; 3]> = (0..3u64).map(|e| [random_blocks(gk, ff * cols / 256, 70 + 3 * e), random_blocks(gk, ff * cols / 256, 71 + 3 * e), random_blocks(down, cols * ff / 256, 72 + 3 * e)]).collect();
            let mut layer = vec![0u8; 3 * layout.bytes()];
            let own = Layout::new(cols, ff, kinds).bytes();
            for (e, m) in experts.iter().enumerate() {
                pack_expert([(&m[0], gk), (&m[1], gk), (&m[2], down)], cols, ff, &mut layer[e * layout.bytes()..][..own]);
            }
            // The CPU's numbers.
            let mut want = vec![0f32; count * cols];
            for t in 0..count {
                for (&e, &weight) in picks[t].iter().zip(weights[t]) {
                    let m = &experts[e as usize];
                    let (mut g, mut u, mut out) = (vec![0f32; ff], vec![0f32; ff], vec![0f32; cols]);
                    gk.gemv(&m[0], &x[t * cols..][..cols], &mut g);
                    gk.gemv(&m[1], &x[t * cols..][..cols], &mut u);
                    let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
                    down.gemv(&m[2], &act, &mut out);
                    want[t * cols..][..cols].iter_mut().zip(&out).for_each(|(w, o)| *w += weight * o);
                }
            }
            let constants = layout.constants(cols, ff);
            let hot = gpu.weights(&layer);
            // The run's kernels with `rows_in` and `rows_out` rows a workgroup.
            let run_with = |positions: &[usize], (gate_up, rows_in): (String, usize), (out, rows_out): (String, usize)| -> (Vec<f32>, Vec<f32>) {
                let (k_in, k_out) = (gpu.kernel(&gate_up, &constants), gpu.kernel(&out, &constants));
                let routed: Vec<u8> = positions.iter().flat_map(|&t| crate::kernels::routed(picks[t], weights[t])).collect();
                let xs: Vec<f32> = positions.iter().flat_map(|&t| x[t * cols..][..cols].to_vec()).collect();
                let n = positions.len();
                let (routeds, xin) = (gpu.weights(&routed), gpu.weights(bytes(&xs)));
                let (act, mix) = (gpu.storage((n * 12 * ff * 4) as u64), gpu.storage((n * cols * 4) as u64));
                let mix_got = run(&gpu, &[(&k_in, &[&routeds, &hot, &xin, &act], ((ff / rows_in) as u32, 3, n as u32)), (&k_out, &[&routeds, &hot, &act, &mix], ((cols / rows_out) as u32, n as u32, 1))], &mix, n * cols);
                let act_got = run(&gpu, &[], &act, n * 12 * ff);
                (mix_got, act_got)
            };
            let run_of = |positions: &[usize], rows_in: usize, out: (String, usize)| run_with(positions, (experts_in_with(gk, rows_in), rows_in), out);
            let (mix, act) = run_of(&[0, 1, 2], ROWS_IN, (experts_out(down), ROWS_OUT));
            near(&want, &mix, &format!("{gk:?} and {down:?}"));
            for t in 0..count {
                let (alone, _) = run_of(&[t], ROWS_IN, (experts_out(down), ROWS_OUT));
                assert_eq!(bits(&alone), bits(&mix[t * cols..][..cols]), "{gk:?} and {down:?}: position {t} alone");
            }
            for (rows_in, rows_out) in [(2, 2), (4, 1), (2, 4)] {
                let (other, other_act) = run_of(&[0, 1, 2], rows_in, (experts_out_with(down, rows_out), rows_out));
                assert!(bits(&other) == bits(&mix) && bits(&other_act) == bits(&act), "{gk:?} and {down:?}: {rows_in} and {rows_out} rows a workgroup: not the bits of {ROWS_IN} and {ROWS_OUT}");
            }
            // The down the load takes for these rows of 16 units, and the shaped kernels of 8 and 16 threads a row.
            let shaped = |threads: usize, rows: usize| (experts_out_as(down, ff, Shape { threads, rows }), rows);
            for (what, out) in [("experts_out_sized", experts_out_sized(down, ff, false)), ("experts_out_sized, fewer threads", experts_out_sized(down, ff, true)), ("8 x 1", shaped(8, 1)), ("16 x 2", shaped(16, 2))] {
                let (other, _) = run_of(&[0, 1, 2], ROWS_IN, out);
                assert_eq!(bits(&other), bits(&mix), "{gk:?} and {down:?}, {what}: not the bits of experts_out");
            }
            // Gate and up shaped: 16, 8 and 4 threads a row, one and two rows a group.
            for (threads, rows) in [(16, 1), (16, 2), (8, 1), (4, 1)] {
                let shape = Shape { threads, rows };
                let (other, other_act) = run_with(&[0, 1, 2], (experts_in_as(gk, cols, shape), rows_in(shape)), (experts_out(down), ROWS_OUT));
                assert!(bits(&other) == bits(&mix) && bits(&other_act) == bits(&act), "{gk:?} and {down:?}: gate and up at {threads} x {rows}: not the bits of experts_in");
            }
            // By expert: each expert's pairs in one column, gate and up, the activation, down, the sum.
            let mut columns: Vec<u32> = vec![];
            let (mut xrow, mut take) = (vec![], vec![u32::MAX; count * 3]);
            for e in 0..3u32 {
                let first = xrow.len() as u32;
                for t in 0..count {
                    if let Some(j) = picks[t].iter().position(|&p| p == e) {
                        take[t * 3 + j] = xrow.len() as u32;
                        xrow.push(t as u32);
                    }
                }
                columns.extend([e * layout.expert as u32, first, xrow.len() as u32 - first, 0]);
            }
            let pairs = xrow.len();
            let mut picked = vec![0u32; count * 9];
            for t in 0..count {
                for (j, w) in weights[t].iter().enumerate() {
                    picked[(3 * t + 1) * 3 + j] = w.to_bits();
                }
            }
            let own: Vec<u32> = (0..pairs as u32).collect();
            let (cols_b, xrow_b, own_b) = (gpu.weights(&words(&columns)), gpu.weights(&words(&xrow)), gpu.weights(&words(&own)));
            let (take_b, picked_b, xin) = (gpu.weights(&words(&take)), gpu.weights(&words(&picked)), gpu.weights(bytes(&x)));
            let (gate, up, out) = (gpu.storage((pairs * ff * 4) as u64), gpu.storage((pairs * ff * 4) as u64), gpu.storage((pairs * cols * 4) as u64));
            let (k_act, k_sum) = (gpu.kernel(&crate::qwen4_kernels::many_act(), &[("FF", ff as f64)]), gpu.kernel(&crate::qwen4_kernels::many_sum(), &[("D", cols as f64), ("USED", 3.0)]));
            // The kernel (its workgroups in blocks), the same in the grid's own order (one tile of
            // rows a block, every column), and in blocks cut by the grid's edges.
            let sources: [fn(Kq) -> String; 3] = [experts_many, |kq| experts_many_blocked(kq, 1, 1 << 20), |kq| experts_many_blocked(kq, 3, 2)];
            for source in sources {
                let many = |kq: Kq, rows: usize, blocks: usize, at: usize| gpu.kernel(&source(kq), &[("ROWS", rows as f64), ("BLOCKS", blocks as f64), ("AT", at as f64)]);
                let (k_gate, k_up, k_down) = (many(gk, ff, cols / 256, 0), many(gk, ff, cols / 256, layout.gate), many(down, cols, ff / 256, 2 * layout.gate));
                let mix2 = gpu.storage((count * cols * 4) as u64);
                let by_expert = run(
                    &gpu,
                    &[
                        (&k_gate, &[&cols_b, &hot, &xin, &gate, &xrow_b], product_groups(ff, 3, RE, 1)),
                        (&k_up, &[&cols_b, &hot, &xin, &up, &xrow_b], product_groups(ff, 3, RE, 1)),
                        (&k_act, &[&gate, &up], ((ff / 64) as u32, pairs as u32, 1)),
                        (&k_down, &[&cols_b, &hot, &gate, &out, &own_b], product_groups(cols, 3, RE, 1)),
                        (&k_sum, &[&take_b, &picked_b, &out, &mix2], ((cols / 64) as u32, count as u32, 1)),
                    ],
                    &mix2,
                    count * cols,
                );
                assert_eq!(bits(&by_expert), bits(&mix), "{gk:?} and {down:?}: by expert, the run's bits");
            }
            // And the activations themselves.
            let acts = run(&gpu, &[], &gate, pairs * ff);
            for t in 0..count {
                for (j, &e) in picks[t].iter().enumerate() {
                    let pair = take[t * 3 + j] as usize;
                    assert_eq!(bits(&acts[pair * ff..][..ff]), bits(&act[(t * 12 + j) * ff..][..ff]), "{down:?}: position {t}'s pick of expert {e}");
                }
            }
        }
    }

    /// At Qwen4-35B-A3B's shapes (2,048 by 512, 8 picks of 12 experts, 6 positions), the kernels the
    /// engine runs for a run of positions (experts_in_together, experts_out_sized) against those it
    /// runs by expert (kquant_rows::experts_rows_for, experts_many and kquant_many's, many_act, many_sum,
    /// every position's pairs in one run of the sum): every activation, every pick's down and every sum
    /// the same bits, which a short piece by expert keeps (qwen4/batch.rs `by_expert`).
    #[test]
    fn experts_by_expert_at_the_models_shapes() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (cols, ff, count, used, n_experts) = (2048usize, 512usize, 6usize, 8usize, 12u32);
        let x: Vec<f32> = (0..count as u64).flat_map(|t| input(cols, 80 + t)).collect();
        let mut picks: Vec<Vec<u32>> = vec![];
        let mut weights: Vec<Vec<f32>> = vec![];
        for t in 0..count as u32 {
            picks.push((0..used as u32).map(|j| (t * 5 + j * 7) % n_experts).collect());
            let w: Vec<f32> = (0..used).map(|j| 1.0 / (2.0 + j as f32 + t as f32 * 0.37)).collect();
            weights.push(w);
        }
        for (gk, down) in [(Iq4xs, Iq4xs), (Iq4xs, Q4k), (Iq4xs, Q5k), (Iq4xs, Q6k), (Q4k, Q6k), (Q2k, Q3k), (Q3k, Q20), (Q20, Q2k), (Iq3s, Q4k), (Iq4xs, Iq3s), (Iq3xxs, Iq2xxs), (Iq2xxs, Iq3xxs), (Iq2xs, Iq2s), (Iq2s, Iq1s), (Iq1s, Iq1m), (Iq1m, Iq2xs)] {
            let kinds = [gk, gk, down];
            let layout = Layout::new(cols, ff, kinds);
            let mut layer = vec![0u8; n_experts as usize * layout.bytes()];
            for e in 0..n_experts as u64 {
                let m = [random_blocks(gk, ff * cols / 256, 90 + 3 * e), random_blocks(gk, ff * cols / 256, 91 + 3 * e), random_blocks(down, cols * ff / 256, 92 + 3 * e)];
                pack_expert([(&m[0], gk), (&m[1], gk), (&m[2], down)], cols, ff, &mut layer[e as usize * layout.bytes()..][..layout.bytes()]);
            }
            let constants = layout.constants(cols, ff);
            let hot = gpu.weights(&layer);
            let xin = gpu.weights(bytes(&x));
            // The run's way, as the engine dispatches it (qwen4/quants.rs).
            let (k_in, k_out) = (gpu.kernel(&experts_in_together(gk), &constants), gpu.kernel(&experts_out_sized(down, ff, false).0, &constants));
            let rows_out = experts_out_sized(down, ff, false).1;
            let routed: Vec<u8> = (0..count).flat_map(|t| crate::kernels::routed(&picks[t], &weights[t])).collect();
            let routeds = gpu.weights(&routed);
            let (act, mix) = (gpu.storage((count * 12 * ff * 4) as u64), gpu.storage((count * cols * 4) as u64));
            let mix_run = run(&gpu, &[(&k_in, &[&routeds, &hot, &xin, &act], (used as u32, count as u32, (ff / ROWS_IN) as u32)), (&k_out, &[&routeds, &hot, &act, &mix], ((cols / rows_out) as u32, count as u32, 1))], &mix, count * cols);
            let act_run = run(&gpu, &[], &act, count * 12 * ff);
            // The same with fewer threads a row, as the load takes them with KEYHOLE_KQ_SHAPE=1 (`fewer_threads`): the same bits.
            let ((gate_up, rows_in), (out_few, rows_few)) = (experts_in_sized(gk, cols, ff, true), experts_out_sized(down, ff, true));
            let (k_in_few, k_out_few) = (gpu.kernel(&together(&gate_up), &constants), gpu.kernel(&out_few, &constants));
            let mix_few = run(&gpu, &[(&k_in_few, &[&routeds, &hot, &xin, &act], (used as u32, count as u32, (ff / rows_in) as u32)), (&k_out_few, &[&routeds, &hot, &act, &mix], ((cols / rows_few) as u32, count as u32, 1))], &mix, count * cols);
            let act_few = run(&gpu, &[], &act, count * 12 * ff);
            assert!(bits(&mix_few) == bits(&mix_run) && bits(&act_few) == bits(&act_run), "{gk:?} and {down:?}: fewer threads a row: not the bits of the run's way");
            // By expert: pairs by expert, then by position.
            let mut pairs: Vec<(u32, usize, usize)> = (0..count).flat_map(|t| (0..used).map(move |j| (t, j))).map(|(t, j)| (picks[t][j], t, j)).collect();
            pairs.sort_by_key(|p| p.0);
            let mut take = vec![u32::MAX; count * used];
            pairs.iter().enumerate().for_each(|(k, &(_, t, j))| take[t * used + j] = k as u32);
            let xrow: Vec<u32> = pairs.iter().map(|p| p.1 as u32).collect();
            let mut picked = vec![0u32; count * 3 * used];
            for t in 0..count {
                for j in 0..used {
                    picked[(3 * t + 1) * used + j] = weights[t][j].to_bits();
                }
            }
            let own: Vec<u32> = (0..pairs.len() as u32).collect();
            let (xrow_b, own_b, take_b, picked_b) = (gpu.weights(&words(&xrow)), gpu.weights(&words(&own)), gpu.weights(&words(&take)), gpu.weights(&words(&picked)));
            let (k_act, k_sum) = (gpu.kernel(&crate::qwen4_kernels::many_act(), &[("FF", ff as f64)]), gpu.kernel(&crate::qwen4_kernels::many_sum(), &[("D", cols as f64), ("USED", used as f64)]));
            let n = pairs.len();
            // The kernels by expert: kquant_rows' a thread a row, experts_many, and kquant_many's in AMD's shape, a short
            // piece's and a long one's, and in 4 parts.
            for (name, which) in [("a thread a row", 0), ("experts_many", 1), ("kquant_many", 2), ("kquant_many, a long piece's", 3), ("kquant_many in 4 parts", 4)] {
                let many_shape = |_: Kq, _: usize| match which {
                    2 => crate::kquant_many::AMD,
                    3 => crate::kquant_many::AMD.whole(),
                    _ => crate::kquant_many::Many { group: 256, parts: 4, ..crate::kquant_many::AMD },
                };
                let column = match which {
                    0 => crate::kquant_rows::ROW_PAIRS,
                    1 => te(),
                    _ => many_shape(gk, 0).pairs,
                };
                let mut columns: Vec<u32> = vec![];
                for group in pairs.chunk_by(|a, b| a.0 == b.0) {
                    let first = pairs.iter().position(|p| p == &group[0]).unwrap();
                    for start in (0..group.len()).step_by(column) {
                        columns.extend([group[0].0 * layout.expert as u32, (first + start) as u32, (group.len() - start).min(column) as u32, 0]);
                    }
                }
                let ncols = (columns.len() / 4) as u32;
                let cols_b = gpu.weights(&words(&columns));
                let source = |kind: Kq, inputs: usize, part: usize| match which {
                    0 => crate::kquant_rows::experts_rows_for(kind, inputs, crate::kquant_rows::ROW_PAIRS),
                    1 => experts_many(kind),
                    _ => crate::kquant_many::kernel(kind, inputs, many_shape(kind, part)),
                };
                let k = |kind: Kq, rows: usize, inputs: usize, at: usize, part: usize| {
                    let text = source(kind, inputs, part);
                    gpu.kernel_as(&text, &[("ROWS", rows as f64), ("BLOCKS", (inputs / 256) as f64), ("AT", at as f64)], !crate::kquant_reads::uncleared(&text))
                };
                let (k_gate, k_up, k_down) = (k(gk, ff, cols, 0, 0), k(gk, ff, cols, layout.gate, 1), k(down, cols, ff, 2 * layout.gate, 2));
                let grid = |rows: usize| match which {
                    0 => (ncols, crate::kquant_rows::rows_tiles(rows)[0], 1),
                    1 => {
                        let (_, y, z) = product_groups(rows, 1, RE, 1);
                        (ncols, y, z)
                    }
                    _ => (ncols, crate::kquant_many::tiles(many_shape(if rows == cols { down } else { gk }, if rows == cols { 2 } else { 0 }), rows)[0], 1),
                };
                let (gate, up, out, mix2) = (gpu.storage((n * ff * 4) as u64), gpu.storage((n * ff * 4) as u64), gpu.storage((n * cols * 4) as u64), gpu.storage((count * cols * 4) as u64));
                let mix_exp = run(
                    &gpu,
                    &[
                        (&k_gate, &[&cols_b, &hot, &xin, &gate, &xrow_b], grid(ff)),
                        (&k_up, &[&cols_b, &hot, &xin, &up, &xrow_b], grid(ff)),
                        (&k_act, &[&gate, &up], ((ff / 64) as u32, n as u32, 1)),
                        (&k_down, &[&cols_b, &hot, &gate, &out, &own_b], grid(cols)),
                        (&k_sum, &[&take_b, &picked_b, &out, &mix2], ((cols / 64) as u32, count as u32, 1)),
                    ],
                    &mix2,
                    count * cols,
                );
                let acts = run(&gpu, &[], &gate, n * ff);
                let outs = run(&gpu, &[], &out, n * cols);
                let mut act_differ = 0;
                for t in 0..count {
                    for j in 0..used {
                        let pair = take[t * used + j] as usize;
                        act_differ += bits(&acts[pair * ff..][..ff]).iter().zip(bits(&act_run[(t * 12 + j) * ff..][..ff]).iter()).filter(|(a, b)| a != b).count();
                    }
                }
                // The run's down, one pick at a time: its weighted sum with one pick of weight 1 is that pick's down.
                let mut out_differ = 0;
                for t in 0..count {
                    for j in 0..used {
                        let alone = crate::kernels::routed(&picks[t][j..j + 1], &[1.0]);
                        let r1 = gpu.weights(&alone);
                        let a1: Vec<f32> = act_run[(t * 12 + j) * ff..][..ff].to_vec();
                        let mut a12 = vec![0f32; 12 * ff];
                        a12[..ff].copy_from_slice(&a1);
                        let a1b = gpu.weights(bytes(&a12));
                        let m1 = gpu.storage((cols * 4) as u64);
                        let one = run(&gpu, &[(&k_out, &[&r1, &hot, &a1b, &m1], ((cols / rows_out) as u32, 1, 1))], &m1, cols);
                        let pair = take[t * used + j] as usize;
                        out_differ += bits(&one).iter().zip(bits(&outs[pair * cols..][..cols]).iter()).filter(|(a, b)| a != b).count();
                    }
                }
                let mix_differ = bits(&mix_exp).iter().zip(bits(&mix_run).iter()).filter(|(a, b)| a != b).count();
                assert!(act_differ == 0 && out_differ == 0 && mix_differ == 0, "{gk:?} and {down:?}, {name}: activations differ at {act_differ} of {}, downs at {out_differ} of {}, the sums at {mix_differ} of {}", n * ff, n * cols, count * cols);
            }
        }
    }

    /// The fixture's real blocks (kquants.rs's `real_blocks_of_the_file`) through the step's
    /// product on the GPU, against the CPU's kernel and the lab's f64 product.
    #[test]
    fn real_blocks_on_the_gpu() {
        let Some(path) = std::env::var_os("KEYHOLE_KQ_FIXTURE") else {
            println!("real_blocks_on_the_gpu: KEYHOLE_KQ_FIXTURE is not set; nothing checked");
            return;
        };
        let Some(gpu) = Gpu::of_a_test() else { return };
        let data = std::fs::read(&path).expect("the fixture");
        let (fixture, mut at) = (crate::kquants::tests::Fixture(&data), 0);
        let count = fixture.word(&mut at);
        for _ in 0..count {
            let (typ, rows, cols) = (fixture.word(&mut at) as u32, fixture.word(&mut at), fixture.word(&mut at));
            let kq = Kq::of(typ).expect("a K-quant");
            let file = fixture.take(&mut at, rows * kq.row_bytes(cols)).to_vec();
            let x = crate::gguf::f32s(fixture.take(&mut at, cols * 4));
            fixture.take(&mut at, rows * cols * 4);
            let lab: Vec<f32> = fixture.take(&mut at, rows * 8).chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32).collect();
            let mut packed = vec![0; vram_bytes(kq, rows, cols)];
            pack(kq, &file, &mut packed);
            let mut cpu = vec![0f32; rows];
            kq.gemv(&file, &x, &mut cpu);
            let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, 1));
            let (w, xb, y) = (gpu.weights(&packed), gpu.weights(bytes(&x)), gpu.storage((rows * 4) as u64));
            let got = run(&gpu, &[(&gpu.kernel(&product(kq, 1, 1), &[("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)]), &[&pos, &w, &xb, &y], product_groups(rows, 1, 1, 1))], &y, rows);
            near(&cpu, &got, &format!("{kq:?} {rows} x {cols} against the CPU"));
            near(&lab, &got, &format!("{kq:?} {rows} x {cols} against the lab"));
        }
        println!("real_blocks_on_the_gpu: {count} matrices of the file, within 1e-5 of the CPU and of the lab");
    }
}
