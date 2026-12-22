//! The GPU kernels of Qwen3.8-Flash-Next (qwen4.rs), named and ordered as docs/qwen4exp.md:
//! products over Q8_0, IQ4_NL and f32 matrices, the mixers (section 5), the linear attention
//! (section 6), the attention (section 7), the n-gram update (section 8), the router's picks,
//! the shared expert's activation and the routed experts in VRAM (section 9).
//!
//! All of it in f32 on weights decoded exactly, and where it costs nothing in the reference's
//! order of operations (transformers' and lab/qwen4.py's), so that the engine's numbers differ
//! from the reference's by the order of additions alone.
//!
//! Every kernel takes a run of `count` positions (`Pos`): one token's step is a run of one, a
//! prompt's batch a run of many, through the same kernels. Each position's numbers come out of
//! the same operations in the same order whatever the run, so a batch gives a step's numbers to
//! the bit. Buffers that differ by position hold a row for each ([position][...]). The products
//! read a row from the cache for the positions after the first; the linear attention's
//! recurrence walks the positions in order inside one kernel.

use crate::kernels::{self, FOLD};

mod products; // matrix products: Q8_0, IQ4_NL, Q4_0
mod mixer; // write-backs, norms, the head's inputs, the mixer's steps
mod delta; // the linear attention
mod delta_chunk; // the linear attention's delta rule of a long run, by chunks
mod attention; // the attention
mod indexer; // the indexer
mod long_scores; // the indexer's scores for a long run
mod router; // the router's picks
mod experts; // the routed experts in VRAM, the shared one's activation
mod ple; // the n-gram update
mod few; // the logits a pick needs, into RAM
mod kvram; // old positions' keys and values in RAM, a cache of blocks in VRAM
mod shaped; // a step's and a short run's kernels with their shape as a parameter
mod joined; // two products' kernels as one

pub use products::{q8, ahead, iq4, q4_0, q4, mixer_up, mixer_up_bf16, levels_shared};
use products::{F32_WALK, BF16_WALK, product};
pub use mixer::{after_moe, after_mixer, after_moe_at, after_mixer_at, head_in, lowrank, combine};
pub use delta::{conv, conv_long, conv_ring, delta, delta_held, delta_runs, delta_pieces, delta_chunks, delta_relay, delta_relay_each, delta_relay_hoisted, delta_relay_once, delta_replay};
pub use delta_chunk::{DELTA_CHUNK, DELTA_BLOCK, delta_chunk_room, delta_chunk_prep, delta_chunk_prep_staged, delta_chunk_walk, delta_chunk_walk_mixed, delta_chunk_norm};
pub use attention::{prep, attend, attend_scores, attend_groups, attend_group, attend_class, attend_join, kv16};
pub use indexer::{IDX_TILE, idx_prep, idx_pool, raw_ring, idx_scores, idx_select, idx_select_rows, SELECT_POOL, score_row};
pub use long_scores::{LONG_WG, LONG_PER, idx_scores_long, idx_scores_short};
pub use router::{pick, pick_host, pick_size, rule};
pub use experts::{gate_up, experts_in, experts_in_by_expert, SHORT_PAIRS, experts_in_plain, positions_together, together, experts_in_q8, experts_out, experts_out_plain, experts_out_q8, experts_many, experts_many_q8, experts_many_of, many_tiles, MANY_ROWS, many_act, many_sum, swiglu};
pub use ple::{ple_c, ple_x, ple_hist};
pub use joined::{joined, threads, widened, SECOND};
pub use shaped::{q8_as, q4_as, bf16_as, glu_as, Tile, after_moe_four, after_mixer_four, attend_scores_by, attend_scores_fit, attend_scores_groups, attend_class_by, attend_class_early};
pub use few::{few_prep, few_max, few_hist, few_threshold, few_pick, few_out, FEW_STATE, FEW_MOST, FEW_DENSE, FEW_GROUPS};
pub use kvram::{resolve, resolve_words, gather, clear, stage, unstage, kvram_prep, kvram_attend, GATHER_GROUPS};

/// What every kernel of a run is told: the position of its first token, and how many follow.
/// And what two kinds of run add: the head's, how many rows before its own a position's
/// residual is (HEAD_IN); the model's, which copy of the recurrent layers' state it starts
/// from (RING).
pub const POS: &str = r#"
struct Pos {
    pos: u32,
    count: u32,
    shift: u32,
    slot: u32,
}
"#;

/// The bytes of a `Pos`.
pub fn pos(pos: usize, count: usize) -> [u8; 16] {
    run(pos, count, 0, 0)
}

/// The bytes of a `Pos` with its last two fields.
pub fn run(pos: usize, count: usize, shift: usize, slot: usize) -> [u8; 16] {
    let mut bytes = [0; 16];
    for (i, v) in [pos, count, shift, slot].into_iter().enumerate() {
        bytes[4 * i..][..4].copy_from_slice(&(v as u32).to_le_bytes());
    }
    bytes
}

/// The recurrent layers' state in COPIES copies, a ring, so that a run can be taken back to
/// any of its last positions (qwen4.rs `take_back`): a run starts from copy `pp.slot`; each of
/// its last COPIES - 1 positions reads the copy the position before it left and writes the
/// next one, and the positions before those keep to the first. So after a run of COPIES
/// positions or fewer every position's state is still there. With one copy every position
/// reads and writes it, as before there was a ring. `ring_from(at)` and `ring_to(at)`: the
/// copy position `at` of the run reads and the one it writes. `pp.slot` holds two rings' copies
/// (`ring`): the ring of COPIES copies its remainder by COPIES, and the delta rule's state in two
/// copies, where a refused draft's positions are walked again (qwen4/replay.rs), its quotient:
/// kernels of that state take SLOT_OF, the other ring's COPIES, and COPIES 2.
const RING: &str = r#"
override COPIES: u32 = 1u;
override SLOT_OF: u32 = 1u;

fn ring_first() -> u32 {
    return pp.count - min(pp.count, COPIES - 1u); // the first position that moves on
}

fn ring_from(at: u32) -> u32 {
    return (pp.slot / SLOT_OF + max(at, ring_first()) - ring_first()) % COPIES;
}

fn ring_to(at: u32) -> u32 {
    return (pp.slot / SLOT_OF + max(at + 1u, ring_first()) - ring_first()) % COPIES;
}
"#;

/// The copy of the recurrent layers' state that a run of `count` positions from copy `slot`
/// leaves after its first `kept` positions (1 to count), of `copies` copies: RING's `ring_to`.
/// With more than one copy, `copies` times the copy of the delta rule's state in two copies
/// (qwen4/replay.rs) is added: the other of the two after every run, whatever it kept, as a run
/// writes its last position's state there and a replay its kept positions'. A ring of COPIES
/// copies takes the remainder by `copies` (RING).
pub fn ring(slot: usize, count: usize, kept: usize, copies: usize) -> usize {
    let first = count - count.min(copies - 1);
    let held = if copies > 1 { (slot / copies) ^ 1 } else { 0 };
    (slot % copies + kept.max(first) - first) % copies + copies * held
}

/// Rows and positions a workgroup of a batch's products takes (PRODUCT); a step's takes one of each.
/// Four rows and eight positions, where it was eight and eight: half the workgroup memory, so a
/// compute unit holds twice the workgroups. kbench qshapes, a piece of 1,024 positions at
/// Qwen4-35B-A3B's shapes, every product a step's bits: 635 ms of products a piece with 8 x 8,
/// 424 with 4 x 8 (the bf16 routers 600 → 187 us, the mixers' up 1,738 → 754, the linear
/// layers' input 6,587 → 4,949); 8 x 4 was 448, 4 x 4 522, 2 x 8 683, 4 x 16 601.
pub const RB: usize = 4;
pub const TB: usize = 8;

/// c + a·b as four fused multiply-adds in a fixed order. The products spell out every multiply
/// and add so, which leaves the compiler nothing to contract: a kernel of several rows and
/// positions then gives each the bits of the kernel of one. (Left to it, the compiler
/// contracted some positions' multiplies and adds otherwise than others', and a batch no longer
/// gave a step's numbers.)
const DOT4: &str = r#"
fn dot4(a: vec4<f32>, b: vec4<f32>, c: f32) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, c))));
}
"#;

/// A product's kernel that writes its ROWS rows from element `at` on of a position's row of
/// `row` elements, where the kernel as it is writes a row of ROWS: for a projection whose
/// tensors are kept in two formats, each a product of its own into the one row. Only qwen4.rs's
/// KEYHOLE_IQ4 asks for it; the kernels themselves are not touched.
pub fn into(source: String, row: usize, at: usize) -> String {
    swap(&source, "y[t * ROWS + r]", &format!("y[t * {row}u + {at}u + r]"))
}

/// The f32 product reads its matrix as vec4 (binding 1 declared over again).
pub fn f32s(rows: usize, positions: usize) -> String {
    product(F32_WALK, rows, positions).replace("var<storage, read> w: array<u32>;", "var<storage, read> wf: array<vec4<f32>>;")
}

pub fn bf16s(rows: usize, positions: usize) -> String {
    product(BF16_WALK, rows, positions)
}

/// A batch's product (PRODUCT with R rows and T positions a workgroup, R T at most 64) with its
/// halving spread over all its threads: PRODUCT halves each (row, position)'s 64 thread-sums
/// with 32, 16, ..., 1 threads, each of them taking every (row, position) in turn, while the
/// others wait at the barrier; here thread s takes the halving of (row, position) s, every step
/// of it, with the same barrier between two steps. The adds are the halving's (k and k + 32,
/// then k and k + 16, ...), each on two sums read from workgroup memory and written back there,
/// as before: every output keeps its bits. A (row, position)'s sums are 65 apart, so that the 32
/// threads of a wave reach theirs in 32 banks. (Halved by one thread in its registers, the adds
/// were not the halving's: the driver's compiler orders a chain of adds as it likes, and the
/// products lost their bits; kbench qlong.)
pub fn spread(source: String) -> String {
    let source = swap(&source, "array<f32, R * T * 64>", "array<f32, R * T * 65u>");
    let source = swap(&source, "        parts[s * 64u + lane] = acc[s];", "        parts[s * 65u + lane] = acc[s];");
    let tree = "        if (lane < half) {\n            for (var s = 0u; s < R * T; s++) {\n                parts[s * 64u + lane] += parts[s * 64u + lane + half];\n            }\n        }\n";
    let source = swap(&source, tree, "        if (lane < R * T) {\n            for (var k = 0u; k < half; k++) {\n                parts[lane * 65u + k] += parts[lane * 65u + k + half];\n            }\n        }\n");
    swap(&source, "= parts[lane * 64u];", "= parts[lane * 65u];")
}

/// PRODUCT's workgroups taken in blocks of BR tiles of rows by BP tiles of positions (a tile: the
/// R rows or the T positions a workgroup takes; `tiles` of rows, its PERIOD classes), so that the
/// workgroups the card runs at once read a block's weights and inputs over again from its L2
/// cache, where in the grid's own order (positions first) each tile of rows reads every
/// position's input once more from beyond it (results/kernels-kq.md).
/// The grid is the one it had; each workgroup computes what it computed there, in another order.
const BLOCKED: &str = r#"
    let nx = groups.x;
    let nt = PERIOD * (((ROWS + PERIOD - 1u) / PERIOD + R - 1u) / R); // `tiles`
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

/// A product's kernel (or `experts_many`'s) with its workgroups in blocks of `block_rows` tiles of
/// rows by `block_positions` tiles of positions (or columns of pairs): BLOCKED. The same
/// bindings, grid and bits.
pub fn blocked(source: String, block_rows: usize, block_positions: usize) -> String {
    let main = "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {";
    let source = swap(&source, main, "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {");
    let source = swap(&source, "group.x", "ptile"); // the tile of positions, or the column
    let order = BLOCKED.replace("BR", &format!("{block_rows}u")).replace("BP", &format!("{block_positions}u"));
    swap(&source, "    let tile = group.y + 256u * group.z;\n", &order)
}

/// The kernel of a batch (more than SHORT positions, qwen4.rs) of a product of `rows` rows of
/// `cols`, from its source for RB rows and TB positions a workgroup: its workgroups in blocks of
/// 64 tiles of rows by 16 of positions (`blocked`), and its halving spread over its threads
/// (`spread`) where a matrix has fewer than 2,560 rows or its rows fewer than 2,560 weights. The
/// same bits. kbench qlong, a piece of 1,024 positions, every product of its layers in the 4-bit
/// file's formats: 1,685 ms as built (the grid's order, the halving by 32 to 1 threads), 1,406 in
/// blocks, 1,384 spread, 1,116 both, 1,074 each in its fastest form. In blocks the attention's
/// q, k, v (13,312 rows of 2,560) took 7.4 ms for 16.1; spread, the products of rows of 320 and
/// 640 weights half their time, and the three largest (16,480 and 13,312 rows of 2,560, and
/// 2,560 of 6,144) 2 to 11% more than in blocks alone.
///
/// Where a row has 512 weights or fewer, its halving is done by pairs of threads (`trade`;
/// `KEYHOLE_TRADE=0`: spread as before): a thread of such a product walks one or two words of a
/// row and then halves 32 sums, which `spread` does with 63 dependent reads and writes of
/// workgroup memory on one thread, and 8.5 KB of it (`kbench isa q8_batch_up`: 129 instructions on
/// workgroup memory; by pairs 24, and 4 KB). At Qwen4-35B-A3B's shapes (kbench qforms, a piece of
/// 1,024) the mixers' up products, 8,192 rows of 256, took 806 us for 1,155, the shared expert's
/// down product, 2,048 rows of 512, 284 for 341; and the piece's layers up to their picks (kbench
/// engine, at 8,192) 647.23 and 649.01 ms for 662.15 and 661.97, a piece of 300 183.43 and 182.55
/// for 187.76 and 187.13. By pairs, the products of longer rows were 2 to 7% slower (the linear
/// layers' input product 5,861 us for 5,689, the mixers' down products 592 for 552).
pub fn batch(source: String, rows: usize, cols: usize) -> String {
    let by_pairs = cols <= 512 && std::env::var_os("KEYHOLE_TRADE").is_none_or(|v| v != "0");
    batch_form(source, rows, cols, by_pairs)
}

/// `batch` with its halving by pairs of threads (`trade`), or as before.
pub fn batch_form(source: String, rows: usize, cols: usize, by_pairs: bool) -> String {
    let source = if by_pairs { trade(source) } else if rows < 2560 || cols < 2560 { spread(source) } else { source };
    blocked(source, 64, 16)
}

/// A batch's product (PRODUCT with RB rows and TB positions a workgroup, 32 sums a thread) with
/// its halving done by pairs of threads: at the halving's step of `d` (32, 16, ..., 1), threads
/// l and l ^ d each keep half of the sums they hold and give the other half to the other, through
/// workgroup memory, and each adds what it is given to what it kept. Each add is the halving's
/// (the sums of threads k and k + d of a (row, position), in either order, which an add does not
/// see), so every output keeps its bits; thread 2 s ends with (row, position) s. Where PRODUCT
/// and `spread` add each of the 32 (row, position)s' 63 pairs on one thread each, reading both
/// sums from workgroup memory and writing the sum back, here each thread adds 31 or 32 and reads
/// half of them, four to a load: 4 KB of workgroup memory where they hold 8 KB. Each sum a thread
/// keeps is passed through an exclusive or with zero that the compiler cannot see is zero, so
/// that it cannot order a thread's chain of adds otherwise (`spread`).
pub fn trade(source: String) -> String {
    let n = RB * TB;
    assert_eq!(n, 32, "the halving by pairs is written for 32 sums a thread");
    let mut text = String::from("    // The halving by pairs of threads (`trade`); zero is 0 for any count of positions.\n    let zero = pp.count >> 31u;\n");
    for s in 0..n {
        text += &format!("    var h{s} = acc[{s}u];\n");
    }
    let (mut m, mut d) = (n, 32);
    while m > 1 {
        let half = m / 2;
        text += &format!("    let up{d} = (lane & {d}u) != 0u; // this thread keeps the upper half\n");
        for j in 0..half.div_ceil(4) {
            let given: Vec<String> = (4 * j..4 * j + 4).map(|i| if i < half { format!("select(h{}, h{i}, up{d})", half + i) } else { "0.0".into() }).collect();
            text += &format!("    trade[{j}u * 64u + lane] = vec4<f32>({});\n", given.join(", "));
        }
        text += "    workgroupBarrier();\n";
        for j in 0..half.div_ceil(4) {
            text += &format!("    let g{d}_{j} = trade[{j}u * 64u + (lane ^ {d}u)];\n");
        }
        for i in 0..half {
            text += &format!("    h{i} = bitcast<f32>(bitcast<u32>(select(h{i}, h{}, up{d}) + g{d}_{}[{}u]) ^ zero);\n", half + i, i / 4, i % 4);
        }
        text += "    workgroupBarrier();\n";
        (m, d) = (half, d / 2);
    }
    text += "    trade[lane] = vec4<f32>(h0, 0.0, 0.0, 0.0);\n    workgroupBarrier();\n    let last = h0 + trade[lane ^ 1u].x;\n";
    text += "    if ((lane & 1u) == 0u) {\n        let r = r0 + PERIOD * ((lane >> 1u) / T);\n        let t = first + (lane >> 1u) % T;\n";
    let source = swap(&source, "var<workgroup> parts: array<f32, R * T * 64>; // [row * T + position][thread]\n", "var<workgroup> trade: array<vec4<f32>, 256>; // what a thread gives its pair: [vec4][thread]\n");
    let tail = "    for (var s = 0u; s < R * T; s++) {\n        parts[s * 64u + lane] = acc[s];\n    }\n    for (var half = 32u; half > 0u; half >>= 1u) {\n        workgroupBarrier();\n        if (lane < half) {\n            for (var s = 0u; s < R * T; s++) {\n                parts[s * 64u + lane] += parts[s * 64u + lane + half];\n            }\n        }\n    }\n    workgroupBarrier();\n    if (lane < R * T) {\n        let r = r0 + PERIOD * (lane / T);\n        let t = first + lane % T;\n";
    let source = swap(&source, tail, &text);
    swap(&source, "= parts[lane * 64u];", "= last;")
}

/// How many rows apart the walks of rows of `words` words start at the same word (PRODUCT).
pub fn period(words: usize) -> usize {
    let (mut a, mut b) = (64, words);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    words / a
}

/// A batch's product workgroups for all of `rows` rows (PRODUCT): RB rows of each class.
pub fn tiles(rows: usize, period: usize) -> usize {
    period * rows.div_ceil(period).div_ceil(RB)
}

/// Workgroups a position's logits are cut among for TOP10's first round: one workgroup over the
/// vocabulary's 248,320 logits left one compute unit waiting on its reads.
const PARTS: usize = 64;

/// TOP10's source with PARTS in place, and PARTS: the head finds a draft step's ten most likely
/// with it (qwen4/open.rs).
pub fn top10() -> (String, usize) {
    (TOP10.replace("PARTSu", &format!("{PARTS}u")), PARTS)
}

/// TOP10 over the first of its N logits only, as many as the word after `part`'s lists says: the head's list where
/// it grows with the tokens the context holds (qwen4/draft.rs `Seen`), whose rows past that count are not yet tokens.
pub fn top10_live() -> (String, usize) {
    let (source, parts) = top10();
    let stop = "let stop = min(N, (group.x + 1u) * size);";
    assert!(source.matches(stop).count() == 1, "TOP10's first round ends at N");
    (source.replace(stop, "let stop = min(part[PARTS * K * 2u], (group.x + 1u) * size);"), parts)
}

/// The ten largest of N logits and their places, largest first, of equal ones the first (what
/// qwen4.rs `head_top` finds on the CPU), so that a draft step hands the CPU 80 bytes and not the
/// vocabulary's logits. Two rounds: with FIRST, workgroup g the ten largest of its PARTS-th of the
/// logits, into `part`; then one workgroup the ten largest of those. In the first, each thread
/// keeps the ten largest of what it reads, in order, and puts them in workgroup memory as a list of
/// ten (the second takes the parts' lists as they are); then lists are merged two by two until one is
/// left, each element of a pair finding its place in the merged list by its own place in its list
/// and a search of the other list for the elements that come before it. The order is strict (a
/// place is in one list only), so every element of the ten has a place of its own; the lists'
/// fillers (no logit, place N) come last and only the first list's are written. Eight merges with
/// a barrier each, where ten turns of a tree over 256 threads took a hundred barriers: a draft
/// step's two rounds 0.0131 + 0.0057 ms for 0.0253 + 0.0184 in kbench, where alone it did not
/// move the written speed (docs/negative-results.md, "A pass's first draft step"); taken once a
/// pass's draft steps ran one after another on the GPU (results/qwen4-35b.md, "A pass's draft
/// steps in a chain on the GPU").
/// Dispatch (PARTS, 1) and (1, 1).
const TOP10: &str = r#"
override N: u32;
override FIRST: u32;
const PARTS = PARTSu;
const K = 10u;
const WG = 256u;
const ROOM = 2560u;   // WG lists of K: the first round's lists, and every other merge's

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> part: array<u32>;   // [PARTS][K][2]: a logit's bits, its place
@group(0) @binding(2) var<storage, read_write> top: array<u32>;    // [K] places, then [K] their logits' bits

var<workgroup> vals: array<f32, 3840>;   // lists of K: at 0 (ROOM of them), and at ROOM (half as many)
var<workgroup> ats: array<u32, 3840>;

// Whether (v, a) comes before (w, b): the larger, of equal ones the first place.
fn before(v: f32, a: u32, w: f32, b: u32) -> bool {
    return v > w || (v == w && a < b);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    var lists = PARTS;
    if (FIRST == 1u) {
        var v: array<f32, K>;
        var at: array<u32, K>;
        for (var k = 0u; k < K; k++) {
            v[k] = bitcast<f32>(0xff800000u);
            at[k] = N;
        }
        let size = (N + PARTS - 1u) / PARTS;
        let stop = min(N, (group.x + 1u) * size);
        for (var i = group.x * size + lane; i < stop; i += WG) {
            // Carried down the list, it changes places with every element it comes before: each
            // element of the list at a place known when compiled, so that the list can stay in
            // registers, where an insertion that walks to its place indexes them by a variable.
            var c = logits[i];
            var ca = i;
            if (before(c, ca, v[K - 1u], at[K - 1u])) {
                for (var k = 0u; k < K; k++) {
                    let swap = before(c, ca, v[k], at[k]);
                    let w = v[k];
                    let wa = at[k];
                    v[k] = select(w, c, swap);
                    at[k] = select(wa, ca, swap);
                    c = select(c, w, swap);
                    ca = select(ca, wa, swap);
                }
            }
        }
        for (var k = 0u; k < K; k++) {
            vals[lane * K + k] = v[k];
            ats[lane * K + k] = at[k];
        }
        lists = WG;
    } else {
        for (var e = lane; e < PARTS * K; e += WG) {
            vals[e] = bitcast<f32>(part[2u * e]);
            ats[e] = part[2u * e + 1u];
        }
    }
    workgroupBarrier();
    var src = 0u;
    var dst = ROOM;
    for (; lists > 1u; lists >>= 1u) {
        for (var e = lane; e < lists * K; e += WG) {
            let list = e / K;
            let i = e % K;
            let v = vals[src + e];
            let a = ats[src + e];
            if (a < N || list % 2u == 0u) {
                // Of the other list, those before this one: a run from its start.
                let other = src + (list ^ 1u) * K;
                var lo = 0u;
                var hi = K;
                while (lo < hi) {
                    let mid = (lo + hi) / 2u;
                    if (before(vals[other + mid], ats[other + mid], v, a)) {
                        lo = mid + 1u;
                    } else {
                        hi = mid;
                    }
                }
                let place = i + lo;
                if (place < K) {
                    vals[dst + (list / 2u) * K + place] = v;
                    ats[dst + (list / 2u) * K + place] = a;
                }
            }
        }
        workgroupBarrier();
        let held = src;
        src = dst;
        dst = held;
    }
    if (lane < K) {
        if (FIRST == 1u) {
            part[(group.x * K + lane) * 2u] = bitcast<u32>(vals[src + lane]);
            part[(group.x * K + lane) * 2u + 1u] = ats[src + lane];
        } else {
            top[lane] = ats[src + lane];
            top[K + lane] = bitcast<u32>(vals[src + lane]);
        }
    }
}
"#;

/// BEST's source with PARTS in place, and PARTS: the most likely token after a pass's run, for the
/// next pass's first draft step behind the run's output (qwen4/draft.rs `guess_found`).
pub fn best() -> (String, usize) {
    (BEST.replace("PARTSu", &format!("{PARTS}u")), PARTS)
}

/// The most likely of each row of N logits: its place, of equal ones the last (sampling.rs
/// `most_likely`), a logit taken as its bits made an integer that sorts as `total_cmp` sorts
/// floats. Two rounds, as TOP10's: with FIRST, workgroup (g, r) the best of its PARTS-th of row r,
/// into `part`; then workgroup (0, r) the best of row r's, into `best` (the place, then its
/// integer, of each row). Dispatch (PARTS, rows) and (1, rows).
const BEST: &str = r#"
override N: u32;
override FIRST: u32;
const PARTS = PARTSu;

@group(0) @binding(0) var<storage, read> logits: array<f32>;      // [row][N]
@group(0) @binding(1) var<storage, read_write> part: array<u32>; // [row][PARTS][2]: an integer, its place
@group(0) @binding(2) var<storage, read_write> best: array<u32>; // [row][2]: the place, its integer

var<workgroup> keys: array<u32, 256>;
var<workgroup> places: array<u32, 256>;

// A logit's bits as an integer that sorts as total_cmp sorts the floats: a negative one's bits
// all turned, another's sign bit set.
fn key(l: f32) -> u32 {
    let b = bitcast<u32>(l);
    return select(b | 0x80000000u, ~b, b >= 0x80000000u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let r = group.y;
    var k = 0u;
    var p = 0u;
    if (FIRST == 1u) {
        let size = (N + PARTS - 1u) / PARTS;
        let stop = min(N, (group.x + 1u) * size);
        for (var i = group.x * size + lane; i < stop; i += 256u) {
            let c = key(logits[r * N + i]);
            if (c > k || (c == k && i > p)) {
                k = c;
                p = i;
            }
        }
    } else if (lane < PARTS) {
        k = part[2u * (r * PARTS + lane)];
        p = part[2u * (r * PARTS + lane) + 1u];
    }
    keys[lane] = k;
    places[lane] = p;
    workgroupBarrier();
    for (var half = 128u; half > 0u; half >>= 1u) {
        if (lane < half) {
            let c = keys[lane + half];
            let q = places[lane + half];
            if (c > keys[lane] || (c == keys[lane] && q > places[lane])) {
                keys[lane] = c;
                places[lane] = q;
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        if (FIRST == 1u) {
            part[2u * (r * PARTS + group.x)] = keys[0];
            part[2u * (r * PARTS + group.x) + 1u] = places[0];
        } else {
            best[2u * r] = places[0];
            best[2u * r + 1u] = keys[0];
        }
    }
}
"#;

/// COPY_ROW's source: a row of one buffer into another, the row's number read from a third.
pub fn copy_row() -> String {
    COPY_ROW.to_string()
}

/// Row `at[0]` of N words of `rows` into `row`, as they are: `Head::saved`'s row of the last
/// position that stays where the GPU found it (qwen4/draft.rs `guess_step`). Dispatch (N / 256
/// rounded up, 1).
const COPY_ROW: &str = r#"
override N: u32;

@group(0) @binding(0) var<storage, read> rows: array<u32>;
@group(0) @binding(1) var<storage, read> at: array<u32>;
@group(0) @binding(2) var<storage, read_write> row: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < N) {
        row[id.x] = rows[at[0] * N + id.x];
    }
}
"#;

/// HEAD_NEXT's source: between two draft steps of a chain run on the GPU (qwen4/draft.rs `Chain`).
pub fn head_next() -> String {
    HEAD_NEXT.replace("HEADERu", &format!("{CHAIN_HEADER}u")).replace("SLOTu", &format!("{CHAIN_SLOT}u")).replace("FLAGSu", &format!("{CHAIN_FLAGS}u"))
}

/// Words of a chain's buffer in RAM (qwen4/draft.rs `Chain`): first what the CPU gives it (the
/// position of the chain's first step, how many drafts the pass may make, the confidence each
/// further draft needs), from CHAIN_HEADER on each step's ten most likely as k::TOP10 left them,
/// CHAIN_SLOT words a step, and from CHAIN_FLAGS on, a word a step: whether it ran.
pub const CHAIN_HEADER: usize = 16;
pub const CHAIN_SLOT: usize = 20;
pub const CHAIN_FLAGS: usize = CHAIN_HEADER + 8 * CHAIN_SLOT;
pub const CHAIN_WORDS: usize = CHAIN_FLAGS + 16;

/// After a draft step of a chain (qwen4/draft.rs `Chain`), what the CPU did between two steps
/// (`Qwen4::drafts`, `head_run`), so that the next step runs with no word from the CPU: the step's
/// ten most likely (`top`, k::TOP10's) into the chain's slot of the step in RAM; the head's
/// confidence so far, the product of each step's most likely token's probability among its ten,
/// in `state`; and where the pass would draft on (the confidence at the floor for the drafts made,
/// less MARGIN of it, and room for a further draft), the next step's `Pos` and its fan's, its
/// token's row of the head's embedding decoded into `e` as the CPU decodes it (cpu.rs `q4_row`,
/// `q8_row`: each weight a code times the block's fp16 scale, exact in f32, so the same bits), and
/// the next step's workgroups into `args` (else none, so that its kernels run on nothing). A step
/// that did not run hands on that it did not. The CPU applies the rule again on the tens and keeps
/// what its own steps would have made (`Qwen4::drafts`): the GPU only runs ahead of it, and stops
/// where the CPU says it wants no further step (`halt`: the guess did not hold, or the pass copies
/// its drafts out of the context, or drafts no further). The rows of
/// `table` are of D weights in Q4_0 (or Q8_0 with Q8), by the places of the head's list.
/// Dispatch (1, 1).
const HEAD_NEXT: &str = r#"
override D: u32;
override Q8: u32;
override MARGIN: f32;
const K = 10u;
const HEADER = HEADERu;
const SLOT = SLOTu;
const FLAGS = FLAGSu;

@group(0) @binding(0) var<storage, read> top: array<u32>;          // the step's ten: places, then their logits' bits
@group(0) @binding(1) var<storage, read> table: array<u32>;        // the head's embedding rows by place, as stored
@group(0) @binding(2) var<storage, read_write> chain: array<u32>;  // [position, drafts, floors ...], the steps' tens, whether each ran
@group(0) @binding(3) var<storage, read_write> state: array<u32>;  // the confidence so far, the steps done, whether the last one ran
@group(0) @binding(4) var<storage, read_write> e: array<f32>;      // [D]: the next step's token's embedding
@group(0) @binding(5) var<storage, read_write> args: array<u32>;   // [calls][3]: the next step's workgroups, or none
@group(0) @binding(6) var<storage, read> calls: array<u32>;        // [calls][3]: a draft step's workgroups
@group(0) @binding(7) var<storage, read_write> run: array<u32>;    // the next step's Pos
@group(0) @binding(8) var<storage, read_write> fan: array<u32>;    // and its fan's
@group(0) @binding(9) var<storage, read> halt: array<u32>;         // in RAM neither caches: not 0 once the CPU wants no further step

var<workgroup> go: u32;
var<workgroup> place: u32;

// An fp16 scale's value as mxfp4.rs `half` gives it: exact, a subnormal one too.
fn half(h: u32) -> f32 {
    let exponent = (h >> 10u) & 0x1fu;
    let mantissa = h & 0x3ffu;
    var magnitude = bitcast<f32>(((exponent + 112u) << 23u) | (mantissa << 13u));
    if (exponent == 0u) {
        magnitude = f32(mantissa) * 5.9604644775390625e-8;
    } else if (exponent == 31u) {
        magnitude = bitcast<f32>(0x7f800000u);
    }
    return select(magnitude, -magnitude, (h & 0x8000u) != 0u);
}

fn byte(at: u32) -> u32 {
    return (table[at >> 2u] >> ((at & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        let done = state[1];
        var g = 0u;
        if ((done == 0u || state[2] == 1u) && halt[0] == 0u) {
            for (var k = 0u; k < 2u * K; k++) {
                chain[HEADER + done * SLOT + k] = top[k];
            }
            let best = bitcast<f32>(top[K]);
            var sum = 0.0;
            for (var k = 0u; k < K; k++) {
                sum += exp(bitcast<f32>(top[K + k]) - best);
            }
            let sure = select(bitcast<f32>(state[0]), 1.0, done == 0u) / sum;
            state[0] = bitcast<u32>(sure);
            // A further step only where the draft stays and the confidence reaches the next draft's
            // floor too: a step's probability is at most 1.
            if (done + 1u < chain[1] && sure >= max(bitcast<f32>(chain[2u + done]), bitcast<f32>(chain[3u + done])) * MARGIN) {
                g = 1u;
                let pos = chain[0] + done + 1u;
                run[0] = pos;
                run[1] = 1u;
                run[2] = 0u;
                run[3] = 0u;
                fan[0] = pos;
                fan[1] = 4u;
                fan[2] = 0u;
                fan[3] = 0u;
            }
        }
        chain[FLAGS + done + 2u] = g;
        state[1] = done + 1u;
        state[2] = g;
        go = g;
        place = top[0];
    }
    let g = workgroupUniformLoad(&go);
    let p = workgroupUniformLoad(&place);
    for (var i = lane; i < arrayLength(&calls); i += 256u) {
        args[i] = select(0u, calls[i], g == 1u);
    }
    if (g == 1u && lane < D / 32u) {
        let size = select(18u, 34u, Q8 == 1u);
        let at = (p * (D / 32u) + lane) * size;
        let scale = half(byte(at) | (byte(at + 1u) << 8u));
        for (var i = 0u; i < 32u; i++) {
            var q: f32;
            if (Q8 == 1u) {
                q = f32(bitcast<i32>(byte(at + 2u + i) << 24u) >> 24u);
            } else {
                let b = byte(at + 2u + (i & 15u));
                q = f32(select(b & 15u, b >> 4u, i >= 16u)) - 8.0;
            }
            e[lane * 32u + i] = q * scale;
        }
    }
}
"#;

/// FETCH's source: a buffer's words read into the card's cache, nothing that a kernel reads written.
pub fn fetch() -> String {
    FETCH.to_string()
}

/// Reads the words of `w` so that the card's 64 MB cache holds them for the kernel that reads
/// them next: dispatched beside a kernel that waits more than it reads, with nothing between the
/// two, it takes the cold reads off a product a few kernels on (qwen4/open.rs, `fetches`): COUNT
/// vec4s from vec4 FROM on, or all of them. Each thread asks for eight vec4s at once, 2,048 a
/// workgroup a round, the workgroups taking rounds in turn. It writes `sink` only where the words
/// it read xor to a value they do not come to, so that the compiler keeps the loads; no kernel
/// reads `sink`, so every bit any kernel computes is the same with it or without it. Dispatch
/// (workgroups, 1).
const FETCH: &str = r#"
override FROM: u32 = 0u;
override COUNT: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> sink: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = min(FROM, arrayLength(&w));
    let total = first + min(COUNT, arrayLength(&w) - first);
    var acc = vec4<u32>(0u);
    var at = first + group.x * 2048u + lane;
    loop {
        if (at >= total) {
            break;
        }
        let v0 = w[min(at, total - 1u)];
        let v1 = w[min(at + 256u, total - 1u)];
        let v2 = w[min(at + 512u, total - 1u)];
        let v3 = w[min(at + 768u, total - 1u)];
        let v4 = w[min(at + 1024u, total - 1u)];
        let v5 = w[min(at + 1280u, total - 1u)];
        let v6 = w[min(at + 1536u, total - 1u)];
        let v7 = w[min(at + 1792u, total - 1u)];
        acc ^= ((v0 ^ v1) ^ (v2 ^ v3)) ^ ((v4 ^ v5) ^ (v6 ^ v7));
        at += groups.x * 2048u;
    }
    if (acc.x == 0x2545f491u && acc.y == lane && acc.z == 0x9e3779b9u) {
        sink[0] = acc.w;
    }
}
"#;

/// `text` with `from` replaced by `to`, where `from` is in it exactly once.
fn swap(text: &str, from: &str, to: &str) -> String {
    assert_eq!(text.matches(from).count(), 1, "the kernel's source no longer has {from:?} once");
    text.replace(from, to)
}

#[cfg(test)]
mod tests;
