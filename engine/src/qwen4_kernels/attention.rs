//! The attention (section 7): the queries and keys before it (`prep`), the attention itself
//! (`attend`, and the `attend_*` kernels that take a position's scores in segments), and
//! keys and values in 16 bits (`kv16`).

use super::*;

/// Before the attention (section 7): each query head's query normed and turned by RoPE on its
/// first 2 HALF dims, each key head's key the same and filed in the cache at its position,
/// each value head's value filed as it is. Workgroups (head, position): heads 0 to HEADS - 1
/// the queries, then KV the keys, then KV the values; 256 threads, one per dimension.
/// Dispatch (HEADS + 2 KV, count).
const PREP: &str = r#"
override HEADS: u32;
override KV: u32;
override EPS: f32;
const DIM = 256u;
const HALF = 32u;   // RoPE turns dims i and i + HALF together, for i < HALF

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;            // [position][HEADS][query DIM, gate DIM], then [KV][DIM] keys, [KV][DIM] values
@group(0) @binding(2) var<storage, read> qnorm: array<f32>;          // [DIM]
@group(0) @binding(3) var<storage, read> knorm: array<f32>;          // [DIM]
@group(0) @binding(4) var<storage, read> rope: array<f32>;           // [position][HALF cosines, HALF sines]
@group(0) @binding(5) var<storage, read_write> q: array<f32>;        // [position][HEADS][DIM]
@group(0) @binding(6) var<storage, read_write> keys: array<f32>;     // [position in the context][KV][DIM]
@group(0) @binding(7) var<storage, read_write> values: array<f32>;

var<workgroup> normed: array<f32, 256>;

@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let head = group.x;
    let at = group.y;
    let pos = pp.pos + at;
    let row = at * (2u * HEADS + 2u * KV) * DIM;
    if (head >= HEADS + KV) {
        let r = head - HEADS - KV;
        values[(pos * KV + r) * DIM + t] = qkv[row + (2u * HEADS + KV + r) * DIM + t];
        return;
    }
    let key = head >= HEADS;
    let v = qkv[row + select(2u * head, 2u * HEADS + head - HEADS, key) * DIM + t];
    wide[t] = v * v;
    fold(t, false);
    normed[t] = v * inverseSqrt(wide[0] / f32(DIM) + EPS) * select(qnorm[t], knorm[t], key);
    workgroupBarrier();
    var o = normed[t];
    if (t < 2u * HALF) {
        // (q cos) + (rotate_half(q) sin), as transformers turns the first 2 HALF dims
        let c = rope[pos * 2u * HALF + t % HALF];
        let s = rope[pos * 2u * HALF + HALF + t % HALF];
        let other = normed[(t + HALF) % (2u * HALF)];
        o = normed[t] * c + select(-other, other, t >= HALF) * s;
    }
    if (key) {
        keys[(pos * KV + head - HEADS) * DIM + t] = o;
    } else {
        q[(at * HEADS + head) * DIM + t] = o;
    }
}
"#;

pub fn prep() -> String {
    [POS, FOLD, PREP].concat()
}

/// The attention of one query head of one position per workgroup over the positions its
/// indexer selects (section 7), gated: o = softmax(q k / 16) v ⊙ σ(gate). While a position sees
/// no more complete blocks of 4 than the indexer keeps (BUDGET: up to position 2,050 in the
/// file), that is every position up to its own; past it, the blocks IDX_SELECT chose, in
/// order, then the tail of its own incomplete block. kernels::ATTEND_B's way without the sink.
/// Each score is computed once and kept in workgroup memory (MOST of them: 8 KB at the file's
/// budget) by the thread that reads it again; each numerator's place in the context is put
/// beside it, and a thread loads eight values before it adds them, in the order it always
/// did. (Computed three times over, and each value waited for before the next was asked for,
/// the attention took 2.8 ms of a step at 2,000 positions and 3.6 at 10,000: 0.8 and 0.9 now,
/// the same bits; results/qwen-kernels.md.) Dispatch (HEADS, count).
// shortcut: one workgroup per head and position, 24 for a step; split a head's positions over several workgroups if the attention shows again.
const ATTEND: &str = r#"
override HEADS: u32;
override KV: u32;
override BUDGET: u32;   // complete blocks of 4 the indexer keeps
const D4 = 64u;   // a head's 256 dims, four at a time

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [position][HEADS][DIM]
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;       // [position in the context][KV][DIM]
@group(0) @binding(3) var<storage, read> values: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> qkv: array<vec4<f32>>;        // [position][HEADS][query DIM, gate DIM], ...: for the gates
@group(0) @binding(5) var<storage, read_write> att: array<vec4<f32>>;  // [position][HEADS][DIM]
@group(0) @binding(6) var<storage, read> chosen: array<u32>;           // [position][BUDGET]: the blocks IDX_SELECT chose, in order
@group(0) @binding(7) var<storage, read> scores: array<f32>;           // [position < SHORT][HEADS][MOST]: ATT_SCORES's
override SHORT: u32;   // most positions `scores` has room for

var<workgroup> sums: array<vec4<f32>, 256>;
var<workgroup> numer: array<f32, 256>;
var<workgroup> whence: array<u32, 256>;   // the numerators' places in the context
override MOST: u32 = 4u * BUDGET + 3u;    // positions a query reads at most
var<workgroup> kept: array<f32, MOST>;    // [i]: the i-th score, written and read by thread i % WIDE
THE_SCORE_FUNCTIONS
@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let head = group.x;
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u; // complete blocks the position sees
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let qa = (at * HEADS + head) * D4;
    let kv = (head / (HEADS / KV)) * D4; // the head's key and value at position 0
    var top = -3.0e38;
    for (var i = lane; i < n; i += WIDE) {
        if (pp.count > SHORT) {
            kept[i] = score(qa, kv, place(at, i, sparse, blocks));
        } else {
            kept[i] = scores[(at * HEADS + head) * MOST + i];
        }
        top = max(top, kept[i]);
    }
    wide[lane] = top;
    fold(lane, true);
    top = wide[0];
    workgroupBarrier(); // all have read wide[0] before it is written again

    var sum = 0.0;
    for (var i = lane; i < n; i += WIDE) {
        sum += exp(kept[i] - top);
    }
    wide[lane] = sum;
    fold(lane, false);

    let d = lane % D4;
    let s = WIDE / D4; // a thread adds every s-th position
    var acc = vec4<f32>(0.0);
    for (var c = 0u; c < n; c += WIDE) {
        workgroupBarrier(); // the numerators before are used up
        if (c + lane < n) {
            numer[lane] = exp(kept[c + lane] - top);
            whence[lane] = place(at, c + lane, sparse, blocks);
        }
        workgroupBarrier();
        let m = min(WIDE, n - c);
        var i = lane / D4;
        for (; i + 7u * s < m; i += 8u * s) {
            let v0 = values[kv + whence[i] * KV * D4 + d];
            let v1 = values[kv + whence[i + s] * KV * D4 + d];
            let v2 = values[kv + whence[i + 2u * s] * KV * D4 + d];
            let v3 = values[kv + whence[i + 3u * s] * KV * D4 + d];
            let v4 = values[kv + whence[i + 4u * s] * KV * D4 + d];
            let v5 = values[kv + whence[i + 5u * s] * KV * D4 + d];
            let v6 = values[kv + whence[i + 6u * s] * KV * D4 + d];
            let v7 = values[kv + whence[i + 7u * s] * KV * D4 + d];
            acc += numer[i] * v0;
            acc += numer[i + s] * v1;
            acc += numer[i + 2u * s] * v2;
            acc += numer[i + 3u * s] * v3;
            acc += numer[i + 4u * s] * v4;
            acc += numer[i + 5u * s] * v5;
            acc += numer[i + 6u * s] * v6;
            acc += numer[i + 7u * s] * v7;
        }
        for (; i < m; i += s) {
            acc += numer[i] * values[kv + whence[i] * KV * D4 + d];
        }
    }
    sums[lane] = acc;
    for (var half = WIDE / 2u; half >= D4; half >>= 1u) {
        workgroupBarrier();
        if (lane < half) {
            sums[lane] += sums[lane + half];
        }
    }
    if (lane < D4) {
        let gate = qkv[at * (HEADS + KV) * 2u * D4 + (2u * head + 1u) * D4 + lane];
        att[(at * HEADS + head) * D4 + lane] = sums[lane] / wide[0] * (1.0 / (1.0 + exp(-gate)));
    }
}
"#;

pub fn attend() -> String {
    [POS, FOLD, &ATTEND.replace("THE_SCORE_FUNCTIONS", ATT_SCORE)].concat()
}

/// A score of the attention, as ATTEND and ATT_SCORES both compute it by this text: the same
/// sum in the same order, whichever of them a run's scores come from.
const ATT_SCORE: &str = r#"
// The context position of the i-th position the query reads: i itself while dense; past the
// budget, the chosen blocks' positions and then those of the tail, which starts at 4 blocks.
fn place(at: u32, i: u32, sparse: bool, blocks: u32) -> u32 {
    if (!sparse) {
        return i;
    }
    if (i < 4u * BUDGET) {
        return 4u * chosen[at * BUDGET + i / 4u] + i % 4u;
    }
    return 4u * blocks + i - 4u * BUDGET;
}

// q of the head . (key at position i from kv on) / 16.
fn score(qa: u32, kv: u32, i: u32) -> f32 {
    var acc = 0.0;
    for (var k = 0u; k < D4; k++) {
        acc += dot(q[qa + k], keys[kv + i * KV * D4 + k]);
    }
    return acc / 16.0;
}
"#;

/// The attention's scores for a step or a short run, each by a thread of its own, into `scores`
/// for ATTEND: a workgroup takes P positions of the context and the G query heads that read
/// one key head, so that a load of a key serves G threads. In ATTEND a head's 256 threads
/// compute its scores, eight each at the file's budget, one key after another: 24 workgroups
/// for a step, where this has 822. (kbench at position 10,065: the layers up to their picks
/// 10.57 ms with ATTEND computing them, 10.34 so, the same bits.) A longer run is not
/// dispatched (qwen4.rs `Per::Short`) and ATTEND computes its scores as it did.
/// Dispatch (`attend_groups`, count, KV).
const ATT_SCORES: &str = r#"
override HEADS: u32;
override KV: u32;
override BUDGET: u32;
const D4 = 64u;
override MOST: u32 = 4u * BUDGET + 3u;   // positions a query reads at most
override G: u32 = HEADS / KV;            // query heads a key head serves
override P: u32 = 64u / G;               // positions a workgroup takes

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [position][HEADS][DIM]
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;       // [position in the context][KV][DIM]
@group(0) @binding(3) var<storage, read> chosen: array<u32>;           // [position][BUDGET]
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;     // [position < SHORT][HEADS][MOST]
THE_SCORE_FUNCTIONS
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * P + lane / G;
    let head = group.z * G + lane % G;
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u;
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    if (lane >= G * P || i >= n) {
        return;
    }
    let qa = (at * HEADS + head) * D4;
    let kv = (head / (HEADS / KV)) * D4;
    scores[(at * HEADS + head) * MOST + i] = score(qa, kv, place(at, i, sparse, blocks));
}
"#;

pub fn attend_scores() -> String {
    [POS, &ATT_SCORES.replace("THE_SCORE_FUNCTIONS", ATT_SCORE)].concat()
}

/// ATT_SCORES's workgroups in x for a run's position: enough for all a query reads at most.
pub fn attend_groups(heads: usize, kv: usize, budget: usize) -> usize {
    (4 * budget + 3).div_ceil(64 / (heads / kv))
}

/// ATTEND of a step or a short run in two kernels, its sums by four workgroups a head and position
/// where ATTEND has one. ATTEND's 256 threads are four classes of 64 (lane / 64): the thread of
/// class r and dims d adds the values of the positions the query reads whose index is r mod 4, in
/// order, and the classes are added at the end (r 0 and 2, 1 and 3, then the two). In
/// ATTEND_CLASS a workgroup of 64 threads takes one class of one head and position: thread d adds
/// what ATTEND's thread of lane 64 r + d adds, in its order, AHEAD values asked for at once, into
/// `parts`. Each class's workgroup takes the scores' maximum (exact in any order) and their
/// exponentials' sum (each of ATTEND's 256 lanes' own sum by ATTEND's loop, then FOLD's tree) for
/// itself, a thread asking for its SLOTS scores at once and keeping them in workgroup memory as
/// ATTEND keeps them. ATTEND_JOIN adds a head's four classes as ATTEND's tree does, each step
/// through workgroup memory, then divides and gates as ATTEND does. So every word is ATTEND's
/// (`kbench rewrites class`), and a head's values are read by four compute units, where ATTEND
/// reads them by one, eight at a time a thread: at Qwen4-35B-A3B's shapes at position 10,300
/// (`kbench kinds`, ten layers) ATTEND took 0.298 and 0.312 ms in the step, the two kernels with
/// AHEAD 32 0.214 and 0.214 (with 16, 0.274 and 0.255). Dispatch (4 HEADS, count) and (HEADS, count).
const ATTEND_CLASS: &str = r#"
override HEADS: u32;
override KV: u32;
override BUDGET: u32;   // complete blocks of 4 the indexer keeps
const D4 = 64u;   // a head's 256 dims, four at a time
const SLOTS = SLOTS_N;   // scores a thread holds: (4 BUDGET + 3) / 64, rounded up
const CLASS = CLASS_N;   // positions of a class at most: (4 BUDGET + 3) / 4, rounded up
override MOST: u32 = 4u * BUDGET + 3u;    // positions a query reads at most

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> values: array<vec4<f32>>;     // [position in the context][KV][DIM]
@group(0) @binding(2) var<storage, read> chosen: array<u32>;           // [position][BUDGET]: the blocks IDX_SELECT chose, in order
@group(0) @binding(3) var<storage, read> scores: array<f32>;           // [position < SHORT][HEADS][MOST]: ATT_SCORES's
@group(0) @binding(4) var<storage, read_write> parts: array<vec4<f32>>; // [position < SHORT][HEADS][4 classes][D4]
@group(0) @binding(5) var<storage, read_write> sums: array<f32>;       // [position < SHORT][HEADS]: the exponentials' sum

var<workgroup> red: array<f32, 256>;        // FOLD's `wide`: the maxima, then the 256 lanes' sums
var<workgroup> numer: array<f32, CLASS>;    // the class's numerators
var<workgroup> whence: array<u32, CLASS>;   // their places in the context
var<workgroup> kept: array<f32, MOST>;      // the scores, as ATTEND keeps them

// The context position of the i-th position the query reads: i itself while dense; past the
// budget, the chosen blocks' positions and then those of the tail, which starts at 4 blocks.
fn place(at: u32, i: u32, sparse: bool, blocks: u32) -> u32 {
    if (!sparse) {
        return i;
    }
    if (i < 4u * BUDGET) {
        return 4u * chosen[at * BUDGET + i / 4u] + i % 4u;
    }
    return 4u * blocks + i - 4u * BUDGET;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    let head = group.x / 4u;
    let r = group.x % 4u;
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u; // complete blocks the position sees
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let sb = (at * HEADS + head) * MOST;
    let kv = (head / (HEADS / KV)) * D4; // the head's key and value at position 0
    // The thread's scores, d + 64 j, all asked for at once, kept as ATTEND keeps them; the maximum.
    var top = -3.0e38;
    for (var j = 0u; j < SLOTS; j++) {
        let i = d + 64u * j;
        let s = select(-3.0e38, scores[sb + min(i, n - 1u)], i < n);
        if (i < n) {
            kept[i] = s;
        }
        top = max(top, s);
    }
    red[d] = top;
    for (var half = 32u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (d < half) {
            red[d] = max(red[d], red[d + half]);
        }
    }
    workgroupBarrier();
    top = red[0];
    workgroupBarrier(); // all have read red[0] before it is written again
    // ATTEND's lane d + 64 m adds the exponentials of its scores d + 64 m + 256 k, k in order: the
    // thread's four lanes side by side, each its own sum.
    var sum0 = 0.0;
    var sum1 = 0.0;
    var sum2 = 0.0;
    var sum3 = 0.0;
    for (var i = d; i < n; i += 256u) {
        sum0 += exp(kept[i] - top);
        if (i + 64u < n) {
            sum1 += exp(kept[i + 64u] - top);
        }
        if (i + 128u < n) {
            sum2 += exp(kept[i + 128u] - top);
        }
        if (i + 192u < n) {
            sum3 += exp(kept[i + 192u] - top);
        }
    }
    red[d] = sum0;
    red[d + 64u] = sum1;
    red[d + 128u] = sum2;
    red[d + 192u] = sum3;
    for (var half = 128u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (d < half) {
            red[d] = red[d] + red[d + half];
        }
        if (d + 64u < half) {
            red[d + 64u] = red[d + 64u] + red[d + 64u + half];
        }
    }
    workgroupBarrier();
    if (r == 0u && d == 0u) {
        sums[at * HEADS + head] = red[0];
    }
    // The class's positions r + 4 k: their numerators and places.
    for (var k = d; k < CLASS; k += 64u) {
        let g = r + 4u * k;
        if (g < n) {
            numer[k] = exp(kept[g] - top);
            whence[k] = place(at, g, sparse, blocks);
        }
    }
    workgroupBarrier();
    let count = (n + 3u - r) / 4u;
    var acc = vec4<f32>(0.0);
    var k = 0u;
    for (; k + AHEAD_N <= count; k += AHEAD_N) {
        // LOADS
        // ADDS
    }
    for (; k < count; k++) {
        acc += numer[k] * values[kv + whence[k] * KV * D4 + d];
    }
    parts[((at * HEADS + head) * 4u + r) * D4 + d] = acc;
}
"#;

/// ATTEND_CLASS's source for a budget of `budget` blocks, `ahead` values asked for at once.
pub fn attend_class(budget: usize, ahead: usize) -> String {
    let most = 4 * budget + 3;
    let loads = (0..ahead).map(|e| format!("        let v{e} = values[kv + whence[k + {e}u] * KV * D4 + d];\n")).collect::<String>();
    let adds = (0..ahead).map(|e| format!("        acc += numer[k + {e}u] * v{e};\n")).collect::<String>();
    let source = ATTEND_CLASS
        .replace("SLOTS_N", &format!("{}u", most.div_ceil(64)))
        .replace("CLASS_N", &format!("{}u", most.div_ceil(4)))
        .replace("AHEAD_N", &format!("{ahead}u"))
        .replace("        // LOADS\n", &loads)
        .replace("        // ADDS\n", &adds);
    [POS, &source].concat()
}

const ATTEND_JOIN: &str = r#"
override HEADS: u32;
override KV: u32;
const D4 = 64u;

@group(0) @binding(0) var<storage, read> parts: array<vec4<f32>>;     // [position][HEADS][4 classes][D4]: ATTEND_CLASS's
@group(0) @binding(1) var<storage, read> sums: array<f32>;            // [position][HEADS]
@group(0) @binding(2) var<storage, read> qkv: array<vec4<f32>>;       // [position][HEADS][query DIM, gate DIM], ...: for the gates
@group(0) @binding(3) var<storage, read_write> att: array<vec4<f32>>; // [position][HEADS][DIM]

var<workgroup> halves: array<vec4<f32>, 128>;   // classes 0 and 2 added, then 1 and 3

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    let head = group.x;
    let at = group.y;
    let b = (at * HEADS + head) * 4u * D4 + d;
    // ATTEND's tree in its steps, each through workgroup memory as ATTEND's: the driver adds a
    // sum of four held in registers in an order of its own.
    halves[d] = parts[b] + parts[b + 2u * D4];
    halves[D4 + d] = parts[b + D4] + parts[b + 3u * D4];
    workgroupBarrier();
    let s = halves[d] + halves[D4 + d];
    let gate = qkv[at * (HEADS + KV) * 2u * D4 + (2u * head + 1u) * D4 + d];
    att[(at * HEADS + head) * D4 + d] = s / sums[at * HEADS + head] * (1.0 / (1.0 + exp(-gate)));
}
"#;

pub fn attend_join() -> String {
    ATTEND_JOIN.to_string()
}

/// ATTEND for a run of more than SHORT positions (a batch's piece), a workgroup for one position
/// and the G query heads that read one key head (`attend_group`): each key and value it loads
/// serves the G heads. In ATTEND each (head, position) has a workgroup that loads its key head's
/// keys and values itself, G times over for the G heads of a key head: at Qwen4-35B-A3B's shapes,
/// in a piece of 1,024 positions past the indexer's budget, 4 MB a workgroup and 67 GB a layer
/// from the card's caches, and 216 ms of the piece's 820 up to its picks (kbench). Every head's
/// numbers are ATTEND's: a thread takes the positions ATTEND's thread of its lane takes, and for
/// each head adds its scores (by ATT_SCORE's sum, the key read once for the G heads), the
/// exponentials, the folds and the values in ATTEND's order; the folds of the G heads go through
/// FOLD's tree side by side. A thread's scores are held in registers (SLOTS a head), where ATTEND
/// keeps them in workgroup memory, written and read by the same thread; the position's G queries
/// are read once into workgroup memory. Every word of the output is ATTEND's (`kbench rewrites
/// group`: 16 and 24 heads over 2, keys and values in 32 and 16 bits, runs dense, sparse and across
/// the budget's edge). Dispatch (KV, count).
const ATTEND_GROUP: &str = r#"
override HEADS: u32;
override KV: u32;
override BUDGET: u32;   // complete blocks of 4 the indexer keeps
const D4 = 64u;   // a head's 256 dims, four at a time
const G = GROUPu;       // query heads a key head serves
const WIDE = 256u;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [position][HEADS][DIM]
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;       // [position in the context][KV][DIM]
@group(0) @binding(3) var<storage, read> values: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> qkv: array<vec4<f32>>;        // [position][HEADS][query DIM, gate DIM], ...: for the gates
@group(0) @binding(5) var<storage, read_write> att: array<vec4<f32>>;  // [position][HEADS][DIM]
@group(0) @binding(6) var<storage, read> chosen: array<u32>;           // [position][BUDGET]: the blocks IDX_SELECT chose, in order

var<workgroup> sums: array<vec4<f32>, 256>;
var<workgroup> numer: array<f32, G * 256u>;   // [head of the group][i]
var<workgroup> whence: array<u32, 256>;       // the numerators' places in the context
var<workgroup> folds: array<f32, G * 256u>;   // [head of the group][lane]: FOLD's `wide` of each head
var<workgroup> qs: array<vec4<f32>, G * D4>;  // [head of the group][D4]: the position's queries

// FOLD's fold of each of the group's heads, side by side: afterwards folds[h * 256] holds head h's
// sum, or with `biggest` its maximum, of what the threads left in folds[h * 256..].
fn fold_group(lane: u32, biggest: bool) {
    workgroupBarrier();
    for (var half = WIDE / 2u; half > 0u; half >>= 1u) {
        if (lane < half) {
            for (var h = 0u; h < G; h++) {
                let a = folds[h * 256u + lane];
                let b = folds[h * 256u + lane + half];
                folds[h * 256u + lane] = select(a + b, max(a, b), biggest);
            }
        }
        workgroupBarrier();
    }
}

// A key's four dims k at position i of the key head from kv on, as ATT_SCORE's sum reads them.
fn key4(kv: u32, i: u32, k: u32) -> vec4<f32> {
    return keys[kv + i * KV * D4 + k];
}

THE_PLACE
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let g = group.x; // the key head
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u; // complete blocks the position sees
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let kv = g * D4; // the heads' key and value at position 0
    // The G heads' queries of the position, read once into workgroup memory.
    for (var e = lane; e < G * D4; e += WIDE) {
        qs[e] = q[(at * HEADS + g * G) * D4 + e];
    }
    workgroupBarrier();
SCORES
    // Every head's maximum, then every head's sum, as ATTEND's fold makes each.
TOPS
    fold_group(lane, true);
READ_TOPS
    workgroupBarrier(); // all have read the maxima before they are written again
SUMS
    fold_group(lane, false);

    let d = lane % D4;
    let s = WIDE / D4; // a thread adds every s-th position
ACCS
CHUNKS
    // Each head's sums over the thread's classes, as ATTEND's, and its output.
OUTPUTS
}
"#;

/// ATTEND_GROUP's source for key heads that G query heads read and positions that read MOST
/// positions at most (4 BUDGET + 3), with each thread's scores in SLOTS = MOST / 256 (rounded up)
/// registers a head, written out (`attend_group`'s parts below).
pub fn attend_group(g: usize, most: usize) -> String {
    let slots = most.div_ceil(256);
    let heads = |each: &dyn Fn(usize) -> String| (0..g).map(each).collect::<String>();
    let both = |each: &dyn Fn(usize, usize) -> String| (0..slots).flat_map(|j| (0..g).map(move |h| (j, h))).map(|(j, h)| each(h, j)).collect::<String>();
    // The scores: for each of the thread's positions, ATT_SCORE's sum for each head, the key's four dims read once.
    let mut scores = heads(&|h| format!("    var top{h} = -3.0e38;\n"));
    scores += &both(&|h, j| format!("    var k{h}_{j} = 0.0;\n"));
    for j in 0..slots {
        scores += &format!("    if (lane + {j}u * WIDE < n) {{\n        let i = place(at, lane + {j}u * WIDE, sparse, blocks);\n{}        for (var k = 0u; k < D4; k++) {{\n            let key = key4(kv, i, k);\n{}        }}\n{}    }}\n", heads(&|h| format!("        var acc{h} = 0.0;\n")), heads(&|h| format!("            acc{h} += dot(qs[{h}u * D4 + k], key);\n")), heads(&|h| format!("        k{h}_{j} = acc{h} / 16.0;\n        top{h} = max(top{h}, k{h}_{j});\n")));
    }
    let tops = heads(&|h| format!("    folds[{h}u * 256u + lane] = top{h};\n"));
    let read_tops = heads(&|h| format!("    top{h} = folds[{h}u * 256u];\n"));
    let mut sums = heads(&|h| format!("    var sum{h} = 0.0;\n"));
    for j in 0..slots {
        sums += &format!("    if (lane + {j}u * WIDE < n) {{\n{}    }}\n", heads(&|h| format!("        sum{h} += exp(k{h}_{j} - top{h});\n")));
    }
    sums += &heads(&|h| format!("    folds[{h}u * 256u + lane] = sum{h};\n"));
    let accs = heads(&|h| format!("    var acc{h} = vec4<f32>(0.0);\n"));
    // The values, a chunk of WIDE positions at a time as ATTEND adds them: eight loaded, then each head's adds.
    let mut chunks = String::new();
    for j in 0..slots {
        let adds = |v: &str, at: &str| heads(&|h| format!("                acc{h} += numer[{h}u * 256u + {at}] * {v};\n"));
        let eight: String = (0..8).map(|e| format!("                let v{e} = values[kv + whence[i + {e}u * s] * KV * D4 + d];\n")).collect::<String>() + &(0..8).map(|e| adds(&format!("v{e}"), &format!("i + {e}u * s"))).collect::<String>();
        chunks += &format!(
            "    if ({j}u * WIDE < n) {{\n        let c = {j}u * WIDE;\n        workgroupBarrier(); // the numerators before are used up\n        if (c + lane < n) {{\n{}            whence[lane] = place(at, c + lane, sparse, blocks);\n        }}\n        workgroupBarrier();\n        let m = min(WIDE, n - c);\n        var i = lane / D4;\n        for (; i + 7u * s < m; i += 8u * s) {{\n{eight}        }}\n        for (; i < m; i += s) {{\n            let v = values[kv + whence[i] * KV * D4 + d];\n{}        }}\n    }}\n",
            heads(&|h| format!("            numer[{h}u * 256u + lane] = exp(k{h}_{j} - top{h});\n")),
            adds("v", "i").replace("                acc", "            acc")
        );
    }
    let outputs = heads(&|h| {
        format!("    workgroupBarrier(); // the head before has read its sums\n    sums[lane] = acc{h};\n    for (var half = WIDE / 2u; half >= D4; half >>= 1u) {{\n        workgroupBarrier();\n        if (lane < half) {{\n            sums[lane] += sums[lane + half];\n        }}\n    }}\n    if (lane < D4) {{\n        let head = g * G + {h}u;\n        let gate = qkv[at * (HEADS + KV) * 2u * D4 + (2u * head + 1u) * D4 + lane];\n        att[(at * HEADS + head) * D4 + lane] = sums[lane] / folds[{h}u * 256u] * (1.0 / (1.0 + exp(-gate)));\n    }}\n")
    });
    let place = ATT_SCORE.split("// q of the head").next().expect("ATT_SCORE's place before its score");
    // READ_TOPS before TOPS, which it ends with.
    let parts = [("GROUPu", format!("{g}u")), ("THE_PLACE", place.to_string()), ("SCORES\n", scores), ("READ_TOPS\n", read_tops), ("TOPS\n", tops), ("SUMS\n", sums), ("ACCS\n", accs), ("CHUNKS\n", chunks), ("OUTPUTS\n", outputs)];
    let source = parts.iter().fold(ATTEND_GROUP.to_string(), |source, (from, to)| swap(&source, from, to));
    [POS, &source].concat()
}

/// A kernel of the attention (PREP, ATT_SCORES or ATTEND) with the keys and values it files or
/// reads as 16-bit floats, two to a word: half the VRAM a position's keys and values take.
/// **Not the bits of the kernel as it is**: a key's and a value's 24 bits of mantissa become
/// 11, by the GPU's rounding. Only qwen4.rs's KEYHOLE_KV16 asks for it; the kernels themselves
/// are not touched, so without that switch nothing changes.
pub fn kv16(source: String) -> String {
    const HALVES: &str = "\n// Four of a key's or a value's dims, from the two words they are packed in.\nfn half4(w: vec2<u32>) -> vec4<f32> {\n    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));\n}\n";
    let swaps: [(&str, String); 10] = [
        // PREP files them: a thread of an even dim packs its own and the next one's.
        ("var<storage, read_write> keys: array<f32>;", "var<storage, read_write> keys: array<u32>;".into()),
        ("var<storage, read_write> values: array<f32>;", "var<storage, read_write> values: array<u32>;".into()),
        ("var<workgroup> normed: array<f32, 256>;", "var<workgroup> normed: array<f32, 256>;\nvar<workgroup> turned: array<f32, 256>; // a key's dims, normed and turned".into()),
        (
            "        values[(pos * KV + r) * DIM + t] = qkv[row + (2u * HEADS + KV + r) * DIM + t];",
            "        if (t % 2u == 0u) {\n            let its = row + (2u * HEADS + KV + r) * DIM + t;\n            values[((pos * KV + r) * DIM + t) / 2u] = pack2x16float(vec2<f32>(qkv[its], qkv[its + 1u]));\n        }".into(),
        ),
        (
            "        keys[(pos * KV + head - HEADS) * DIM + t] = o;",
            "        turned[t] = o;\n        workgroupBarrier();\n        if (t % 2u == 0u) {\n            keys[((pos * KV + head - HEADS) * DIM + t) / 2u] = pack2x16float(vec2<f32>(turned[t], turned[t + 1u]));\n        }".into(),
        ),
        // ATT_SCORES and ATTEND read them.
        ("var<storage, read> keys: array<vec4<f32>>;", "var<storage, read> keys: array<vec2<u32>>;".into()),
        ("var<storage, read> values: array<vec4<f32>>;", "var<storage, read> values: array<vec2<u32>>;".into()),
        ("\n// The context position of the i-th position the query reads", format!("{HALVES}\n// The context position of the i-th position the query reads")),
        ("keys[kv + i * KV * D4 + k]", "half4(keys[kv + i * KV * D4 + k])".into()),
        ("values[kv + whence[", "half4(values[kv + whence[".into()),
    ];
    let mut out = source;
    for (from, to) in &swaps {
        out = out.replace(*from, to);
    }
    // Each read of a value ends so; its `half4(` was opened above.
    let out = if out.contains("half4(values[") { out.replace("] * KV * D4 + d]", "] * KV * D4 + d])") } else { out };
    assert!(!out.contains("keys: array<vec4<f32>>") && !out.contains("keys: array<f32>") && (out.contains("pack2x16float") || out.contains("half4(keys[") || out.contains("half4(values[")), "not a kernel of the attention's keys and values, or no longer as kv16 expects it");
    out
}

/// A kernel of the attention (PREP, ATT_SCORES, ATTEND, ATTEND_CLASS or ATTEND_GROUP) with the
/// keys and values it files or reads as 8-bit integers (KEYHOLE_KV8): each 64 dims of a key or a
/// value share one f32 scale, their largest magnitude, and each dim is that scale times a signed
/// byte over 127 (WGSL's pack4x8snorm and unpack4x8snorm). A position's key of one key head is 68
/// words: 64 words of four bytes, then the four scales; its value the same. 272 bytes where 16
/// bits take 512 and 32 bits 1,024. **Not the bits of the kernels as they are, nor kv16's**: a
/// dim is rounded to within half a step of 1/127 of its group's largest. Only qwen4/open.rs's
/// KEYHOLE_KV8 asks for it; without that switch nothing changes.
pub fn kv8(source: String) -> String {
    // PREP files them. Every thread of the workgroup computes its dim; the group's largest
    // magnitude is folded within each 64, then a thread of every fourth dim packs four and a
    // thread of every 64th files the scale. The value heads return early in PREP, so they get
    // the same fold before their return.
    const PACK: &str = r#"
var<workgroup> q8m: array<f32, 256>; // a row's magnitudes, folded to each 64's largest
var<workgroup> q8a: array<f32, 256>; // a row's dims over their 64's largest

// Thread t's dim v of a row of 256: q8a and q8m ready for q8_word and q8_scale once it returns.
fn q8_fold(t: u32, v: f32) {
    q8m[t] = abs(v);
    for (var half = 32u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (t % 64u < half) {
            q8m[t] = max(q8m[t], q8m[t + half]);
        }
    }
    workgroupBarrier();
    let m = q8m[t - t % 64u];
    q8a[t] = select(0.0, v / m, m > 0.0);
    workgroupBarrier();
}

// The word of dims t to t + 3 (t a multiple of 4).
fn q8_word(t: u32) -> u32 {
    return pack4x8snorm(vec4<f32>(q8a[t], q8a[t + 1u], q8a[t + 2u], q8a[t + 3u]));
}
"#;
    const READ_KEYS: &str = r#"
// Four of a key's dims: kv the key head's first vec4 (head * D4), i its row, k which four.
fn q8key(kv: u32, i: u32, k: u32) -> vec4<f32> {
    let r = (i * KV + kv / D4) * 68u;
    return unpack4x8snorm(keys[r + k]) * bitcast<f32>(keys[r + 64u + k / 16u]);
}
"#;
    const READ_VALUES: &str = r#"
// Four of a value's dims, as q8key.
fn q8val(kv: u32, i: u32, d: u32) -> vec4<f32> {
    let r = (i * KV + kv / D4) * 68u;
    return unpack4x8snorm(values[r + d]) * bitcast<f32>(values[r + 64u + d / 16u]);
}
"#;
    let mut out = source;
    let prep = out.contains("var<storage, read_write> keys: array<f32>;");
    if prep {
        let swaps: [(&str, String); 5] = [
            ("var<storage, read_write> keys: array<f32>;", "var<storage, read_write> keys: array<u32>;".into()),
            ("var<storage, read_write> values: array<f32>;", "var<storage, read_write> values: array<u32>;".into()),
            ("var<workgroup> normed: array<f32, 256>;", format!("var<workgroup> normed: array<f32, 256>;{PACK}")),
            (
                "        values[(pos * KV + r) * DIM + t] = qkv[row + (2u * HEADS + KV + r) * DIM + t];",
                "        q8_fold(t, qkv[row + (2u * HEADS + KV + r) * DIM + t]);\n        if (t % 4u == 0u) {\n            values[(pos * KV + r) * 68u + t / 4u] = q8_word(t);\n        }\n        if (t % 64u == 0u) {\n            values[(pos * KV + r) * 68u + 64u + t / 64u] = bitcast<u32>(q8m[t]);\n        }".into(),
            ),
            (
                "        keys[(pos * KV + head - HEADS) * DIM + t] = o;",
                "        q8_fold(t, o);\n        if (t % 4u == 0u) {\n            keys[(pos * KV + head - HEADS) * 68u + t / 4u] = q8_word(t);\n        }\n        if (t % 64u == 0u) {\n            keys[(pos * KV + head - HEADS) * 68u + 64u + t / 64u] = bitcast<u32>(q8m[t]);\n        }".into(),
            ),
        ];
        for (from, to) in &swaps {
            assert!(out.contains(*from), "not PREP as kv8 expects it: {from}");
            out = out.replace(*from, to);
        }
        return out;
    }
    let (reads_keys, reads_values) = (out.contains("var<storage, read> keys: array<vec4<f32>>;"), out.contains("var<storage, read> values: array<vec4<f32>>;"));
    assert!(reads_keys || reads_values, "not a kernel of the attention's keys and values, or no longer as kv8 expects it");
    out = out.replace("var<storage, read> keys: array<vec4<f32>>;", "var<storage, read> keys: array<u32>;");
    out = out.replace("var<storage, read> values: array<vec4<f32>>;", "var<storage, read> values: array<u32>;");
    out = out.replace("keys[kv + i * KV * D4 + k]", "q8key(kv, i, k)");
    out = out.replace("values[kv + whence[", "q8val(kv, whence[").replace("] * KV * D4 + d]", "], d)");
    // The functions go after the last binding, where KV and D4 and the buffers are declared.
    let last = out.rfind("@group(0) @binding(").expect("a kernel with bindings");
    let end = last + out[last..].find('\n').expect("a binding's line");
    let functions = format!("{}{}", if reads_keys { READ_KEYS } else { "" }, if reads_values { READ_VALUES } else { "" });
    out.insert_str(end + 1, &functions);
    assert!(!out.contains("keys[kv + i") && !out.contains("values[kv + whence") && (!reads_keys || out.contains("q8key(kv, ")) && (!reads_values || out.contains("q8val(kv, ")), "a read of the keys or values kv8 did not take");
    out
}
