//! The delta rule of a long run by chunks (section 6): the chunked form of the gated delta rule
//! (Yang et al., arXiv 2406.06484; the model's own `torch_chunk_gated_delta_rule` in transformers),
//! in three kernels where `delta_chunks` walks a run's positions one after another with a
//! workgroup a value head.
//!
//! Within a chunk of n positions from the state S₀ before it, with g_r the log of position r's
//! decay, γ_r = exp(g_0 + ... + g_r) and e_rs = exp(g_{s+1} + ... + g_r) for s < r:
//! δ_r = β_r (v_r − γ_r S₀ᵀk̂_r − Σ_{s<r} e_rs (k̂_r·k̂_s) δ_s), so (I + A) Δ = B V − B Γ K̂ S₀ with
//! A_rs = β_r e_rs (k̂_r·k̂_s) below the diagonal, and Δ = U − W S₀ with T = (I + A)⁻¹, U = T B V,
//! W = T B Γ K̂. Then o_r = γ_r S₀ᵀq̂_r + Σ_{s≤r} e_rs (q̂_r·k̂_s) δ_s, and the state after the chunk
//! is γ_{n−1} S₀ + Σ_s e_{n−1,s} k̂_s δ_sᵀ. Every decay is the exponential of a sum of logs of one
//! sign, summed from the position nearest r: nothing overflows, and no sum is the difference of two
//! large ones.
//!
//! `delta_chunk_prep`: a workgroup a value head and chunk, all chunks at once, computes T, U (over
//! v in the convolved channels), W, the products e_rs (q̂_r·k̂_s) and three numbers a position
//! (over the projection's q, k and v, which the convolution has read). `delta_chunk_walk`: a
//! workgroup a value head and block of NB of its columns walks the chunks in order, holding its
//! columns of S, and writes each position's o before its norm. `delta_chunk_norm`: the gated
//! norm of every position and head, as DELTA takes it. Every sum is added in one fixed order, so
//! the same run gives the same bits on every run; they are not a step's bits, nor `delta_chunks'`.
//!
//! A run's chunks are its positions before the ring's first (`ring_first`) in chunks of CHUNK, the
//! last of them perhaps shorter, then each position from there a chunk of its own, so that the
//! state after every position the ring keeps is a chunk's and goes into its copy as `delta_runs`
//! writes it.

use super::*;

/// Positions a chunk. `PREP`'s threads are laid out for 32: 256 threads, four to each of a chunk's
/// 64 vectors q and k, eight to each of its rows of products and of U and W.
pub const DELTA_CHUNK: usize = 32;

/// Columns of a head's state a workgroup of `delta_chunk_walk` holds.
pub const DELTA_BLOCK: usize = 16;

/// Floats of a position's projection the chunked delta rule writes over its q, k and v, per value
/// head: W's row, a row of the chunk's products, and the three numbers (`delta_chunk_prep`).
pub const fn delta_chunk_room(dk: usize) -> usize {
    dk + DELTA_CHUNK + 4
}

/// The overrides and helpers the three kernels share, after POS and RING.
const HEAD: &str = r#"
override KEYS: u32;     // key heads
override VALUES: u32;   // value heads
override EPS: f32;
override SCALE: f32;    // 1 / sqrt(128), rounded to f32 once as the reference rounds it
override ROW: u32;      // floats of a position's projection
const DK = 128u;        // dimensions of a head
const Q4 = 32u;         // a head's row in vec4s
const C = CHUNK_N;      // positions a chunk

// The run's chunks: its positions before the ring's first in chunks of C, then each position from
// there a chunk of its own.
fn whole() -> u32 {
    return (ring_first() + C - 1u) / C;
}

fn chunks() -> u32 {
    return whole() + pp.count - ring_first();
}

fn chunk_start(k: u32) -> u32 {
    return select(ring_first() + k - whole(), k * C, k < whole());
}

fn chunk_len(k: u32) -> u32 {
    return select(1u, min(C, ring_first() - k * C), k < whole());
}
"#;

/// A position's projection, written over its q, k and v: [VALUES][DK] W, then [VALUES][C] the
/// chunk's products e_rs (q̂_r·k̂_s) of its row r, then [VALUES][4] q̂'s factor γ_r / |q_r|, k̂'s
/// factor e_{n−1,r} / |k_r| (1 at the chunk's last position), the chunk's decay γ_{n−1}, and 0.
/// In vec4s from the row's start: W at j Q4, the products at VALUES Q4 + j C / 4, the three at
/// VALUES (Q4 + C / 4) + j.
const PREP: &str = r#"
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read_write> u: array<vec4<f32>>;  // [position][q KEYS DK, k KEYS DK, v VALUES DK]: the convolved channels; v becomes U
@group(0) @binding(2) var<storage, read_write> p: array<vec4<f32>>;  // [position][ROW]: the projection; b at (2 KEYS + 2 VALUES) DK, a after
@group(0) @binding(3) var<storage, read> a_neg: array<f32>;          // ssm_a, which holds −exp(A_log)
@group(0) @binding(4) var<storage, read> dt: array<f32>;             // ssm_dt.bias

var<workgroup> kh: array<vec4<f32>, C * Q4>;   // [C][Q4]: k̂
var<workgroup> qv: array<vec4<f32>, C * Q4>;   // [C][Q4]: q̂, then v
var<workgroup> am: array<f32, C * C>;          // [C][C]: first four parts of each of the 2 C squares' sums, then A below the diagonal
var<workgroup> et: array<f32, C * C>;          // [C][C]: e_rs below the diagonal, then T there
var<workgroup> nrm: array<f32, 2 * C>;         // 1 / |q_r| at r, 1 / |k_r| at C + r
var<workgroup> gs: array<f32, C>;              // g_r
var<workgroup> bs: array<f32, C>;              // β_r
var<workgroup> gam: array<f32, C>;             // γ_r
var<workgroup> kept: array<f32, C>;            // e_{n−1,s}, and 1 at s = n − 1

fn pf(at: u32) -> f32 {
    return p[at / 4u][at % 4u];
}

// ln(1 + v) for v >= 0, accurate where v is small (log(1 + v) loses its digits there).
fn log1p(v: f32) -> f32 {
    if (v < 0.0625) {
        return v * (1.0 - v * (0.5 - v * (1.0 / 3.0 - v * (0.25 - v * 0.2))));
    }
    return log(1.0 + v);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let j = group.x;
    let k = group.y;
    if (k >= chunks()) {
        return;
    }
    let i = j % KEYS;
    let start = chunk_start(k);
    let n = chunk_len(k);
    let ch4 = (2u * KEYS + VALUES) * Q4;
    let row4 = ROW / 4u;
    let gates = (2u * KEYS + 2u * VALUES) * DK;
    // β and g, as DELTA takes them; and the squares of q and k, four threads a vector.
    if (li < n) {
        let pb = (start + li) * ROW;
        bs[li] = 1.0 / (1.0 + exp(-pf(pb + gates + j)));
        let x = pf(pb + gates + VALUES + j) + dt[j];
        let soft = select(log1p(exp(x)), x, x > 20.0);
        gs[li] = a_neg[j] * soft;
    }
    let which = li / 4u; // q of position which, or k of position which − C
    var sq = 0.0;
    if (which % C < n) {
        let base = (start + which % C) * ch4 + ((which / C) * KEYS + i) * Q4 + (li % 4u) * 8u;
        for (var c = 0u; c < 8u; c++) {
            let x = u[base + c];
            sq = fma(x.x, x.x, sq);
            sq = fma(x.y, x.y, sq);
            sq = fma(x.z, x.z, sq);
            sq = fma(x.w, x.w, sq);
        }
    }
    am[li] = sq;
    workgroupBarrier();
    if (li < 2u * C) {
        nrm[li] = inverseSqrt(((am[4u * li] + am[4u * li + 1u]) + am[4u * li + 2u]) + am[4u * li + 3u] + EPS);
    }
    // The decays: thread r adds g_r, g_{r−1}, ... down to g_0; the last position's are kept apart.
    if (li < n) {
        var g = 0.0;
        for (var s = li; s > 0u; s--) {
            g += gs[s];
            et[li * C + s - 1u] = exp(g);
            if (li + 1u == n) {
                kept[s - 1u] = exp(g);
            }
        }
        gam[li] = exp(g + gs[0]);
        if (li + 1u == n) {
            kept[li] = 1.0;
        }
    }
    workgroupBarrier();
// THE QK STAGE
    workgroupBarrier();
    // k̂_r·k̂_s and q̂_r·k̂_s, a thread a row r and four s; then A and the products.
    let rr = li / 8u;
    let s0 = (li % 8u) * 4u;
    if (rr < n && s0 <= rr) {
        var kk = vec4(0.0);
        var qk = vec4(0.0);
        for (var c = 0u; c < Q4; c++) {
            let a = kh[rr * Q4 + c];
            let b = qv[rr * Q4 + c];
            let k0 = kh[s0 * Q4 + c];
            let k1 = kh[(s0 + 1u) * Q4 + c];
            let k2 = kh[(s0 + 2u) * Q4 + c];
            let k3 = kh[(s0 + 3u) * Q4 + c];
            let x = vec4(k0.x, k1.x, k2.x, k3.x);
            let y = vec4(k0.y, k1.y, k2.y, k3.y);
            let z = vec4(k0.z, k1.z, k2.z, k3.z);
            let w = vec4(k0.w, k1.w, k2.w, k3.w);
            kk = fma(vec4(a.x), x, kk);
            kk = fma(vec4(a.y), y, kk);
            kk = fma(vec4(a.z), z, kk);
            kk = fma(vec4(a.w), w, kk);
            qk = fma(vec4(b.x), x, qk);
            qk = fma(vec4(b.y), y, qk);
            qk = fma(vec4(b.z), z, qk);
            qk = fma(vec4(b.w), w, qk);
        }
// THE PRODUCTS
        p[(start + rr) * row4 + VALUES * Q4 + j * (C / 4u) + s0 / 4u] = vec4(p0, p1, p2, p3);
    }
    workgroupBarrier();
    // v in q̂'s place; and T = (I + A)⁻¹, a thread a column c, its rows in order:
    // T_rc = −(A_rc + Σ_{c<s<r} A_rs T_sc), each from the column's rows before it, held in
    // registers t0 to t31 (0 above the diagonal, 1 on it, so that the terms of s < c add exact
    // zeros and every T_rc is the sum above, in that order).
// THE V STAGE
    if (li < n) {
// THE COLUMN
    }
    workgroupBarrier();
    // U_r = Σ_{s≤r} T_rs β_s v_s over v_r, W_r = Σ_{s≤r} T_rs β_s γ_s k̂_s: a thread a row and 16 dimensions.
    let ru = li / 8u;
    let c0 = (li % 8u) * 4u;
    if (ru < n) {
        var u0 = vec4(0.0);
        var u1 = vec4(0.0);
        var u2 = vec4(0.0);
        var u3 = vec4(0.0);
        var w0 = vec4(0.0);
        var w1 = vec4(0.0);
        var w2 = vec4(0.0);
        var w3 = vec4(0.0);
        for (var s = 0u; s <= ru; s++) {
            let t = select(et[ru * C + s], 1.0, s == ru) * bs[s];
            let tw = t * gam[s];
            u0 = fma(vec4(t), qv[s * Q4 + c0], u0);
            u1 = fma(vec4(t), qv[s * Q4 + c0 + 1u], u1);
            u2 = fma(vec4(t), qv[s * Q4 + c0 + 2u], u2);
            u3 = fma(vec4(t), qv[s * Q4 + c0 + 3u], u3);
            w0 = fma(vec4(tw), kh[s * Q4 + c0], w0);
            w1 = fma(vec4(tw), kh[s * Q4 + c0 + 1u], w1);
            w2 = fma(vec4(tw), kh[s * Q4 + c0 + 2u], w2);
            w3 = fma(vec4(tw), kh[s * Q4 + c0 + 3u], w3);
        }
        let ub = (start + ru) * ch4 + (2u * KEYS + j) * Q4 + c0;
        u[ub] = u0;
        u[ub + 1u] = u1;
        u[ub + 2u] = u2;
        u[ub + 3u] = u3;
        let wb = (start + ru) * row4 + j * Q4 + c0;
        p[wb] = w0;
        p[wb + 1u] = w1;
        p[wb + 2u] = w2;
        p[wb + 3u] = w3;
    }
    if (li < n) {
        p[(start + li) * row4 + VALUES * (Q4 + C / 4u) + j] = vec4(gam[li] * nrm[li], kept[li] * nrm[C + li], gam[n - 1u], 0.0);
    }
}
"#;

/// The chunks in order (the module's documentation), a workgroup a value head and block of NB4 = 4
/// vec4s of its columns, holding them in workgroup memory. For each chunk, first: X = W S₀ and
/// Y = Q S₀, one thread a position and vec4 of columns computing both over the 128 rows in order
/// (each read of S serving both, the rows read four vec4s at a time), δ = U − X; beside them the
/// other threads take the chunk's products and three numbers a position into workgroup memory.
/// Then: each position's o = γ_r / |q_r| Y_r + Σ_{s≤r} e_rs (q̂_r·k̂_s) δ_s, times SCALE, into `out`,
/// one thread a position and vec4 of columns; beside them the state γ_{n−1} S₀ + Σ_s (e_{n−1,s} /
/// |k_s|) k_s δ_sᵀ, one thread four rows and a vec4 of columns, written into its copy where the ring
/// keeps the chunk's last position (as `delta_runs` writes it). About 16 KB of workgroup memory, so
/// that a compute unit holds three or four of the workgroups. Dispatch (VALUES Q4 / NB4, 1, 1).
const WALK: &str = r#"
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> u: array<vec4<f32>>;            // [position][q, k, U]
@group(0) @binding(2) var<storage, read> p: array<vec4<f32>>;            // [position][ROW]: W, the products, the three numbers
@group(0) @binding(3) var<storage, read_write> state: array<vec4<f32>>;  // [copy][VALUES][DK rows: key dims][Q4: value dims]
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;    // [position][VALUES][Q4]: o, before its norm

const NB4 = 4u;             // vec4s of the block's columns
const BLOCKS = Q4 / NB4;    // blocks of a head
const HALF = C * NB4;       // the threads of a chunk's positions and vec4s of columns: 128, half the workgroup
const C4 = C / 4u;          // vec4s of a row of the products
const BATCH = BATCH_N;      // keys asked for at once

var<workgroup> sm: array<vec4<f32>, DK * NB4>;   // [DK][NB4]: the block of S
var<workgroup> dl: array<vec4<f32>, HALF>;       // [C][NB4]: δ
var<workgroup> pr: array<vec4<f32>, C * C4>;     // [C][C4]: the products
var<workgroup> th: array<vec4<f32>, C>;          // the three numbers

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let j = group.x / BLOCKS;
    let col = (group.x % BLOCKS) * NB4;
    let i = j % KEYS;
    let ch4 = (2u * KEYS + VALUES) * Q4;
    let row4 = ROW / 4u;
    let head = j * DK * Q4;
    let begin = ring_from(0u) * VALUES * DK * Q4 + head;
    for (var e = li; e < DK * NB4; e += 256u) {
        sm[e] = state[begin + (e / NB4) * Q4 + col + e % NB4];
    }
    workgroupBarrier();
    let r = li / NB4;          // a position of the chunk, in the first half
    let c4 = li % NB4;         // and a vec4 of columns, in either
    let other = li - HALF;     // in the second half: a task of its own
    let d4 = other / NB4;      // four rows of the state, in the second half
    let total = chunks();
    var yk = vec4(0.0); // the thread's Y, from the rows to the outputs (both its own)
    for (var k = 0u; k < total; k++) {
        let start = chunk_start(k);
        let n = chunk_len(k);
        let three = start * row4 + VALUES * (Q4 + C4) + j; // position start's three numbers; position s's a row4 further each
        if (li < HALF) {
            if (r < n) {
                var x = vec4(0.0);
                var y = vec4(0.0);
                let wb = (start + r) * row4 + j * Q4;
                let qb = (start + r) * ch4 + i * Q4;
// THE ROWS
                dl[li] = u[(start + r) * ch4 + (2u * KEYS + j) * Q4 + col + c4] - x;
                yk = y;
            }
        } else {
            let e1 = min(other + HALF, n * C4 - 1u);
            let p0 = p[(start + min(other, n * C4 - 1u) / C4) * row4 + VALUES * Q4 + j * C4 + other % C4];
            let p1 = p[(start + e1 / C4) * row4 + VALUES * Q4 + j * C4 + e1 % C4];
            if (other < n * C4) {
                pr[other] = p0;
            }
            if (other + HALF < n * C4) {
                pr[other + HALF] = p1;
            }
            if (other < n) {
                th[other] = p[three + other * row4];
            }
        }
        workgroupBarrier();
        let at = start + n - 1u;
        if (li < HALF) {
            if (r < n) {
                var o = yk * th[r].x;
                for (var s = 0u; s <= r; s++) {
                    o = fma(vec4(pr[r * C4 + s / 4u][s % 4u]), dl[s * NB4 + c4], o);
                }
                out[((start + r) * VALUES + j) * Q4 + col + c4] = o * SCALE;
            }
        } else {
            // The state after the chunk, and its copy where the ring keeps it.
            let decay = th[n - 1u].z;
            let e = 4u * d4 * NB4 + c4;
            var a0 = sm[e] * decay;
            var a1 = sm[e + NB4] * decay;
            var a2 = sm[e + 2u * NB4] * decay;
            var a3 = sm[e + 3u * NB4] * decay;
            let kb = (KEYS + i) * Q4 + d4;
            var s0 = 0u;
            for (; s0 + BATCH <= n; s0 += BATCH) {
// THE KEYS
// THE STATE
            }
            for (; s0 < n; s0++) {
                let k0 = u[(start + s0) * ch4 + kb];
// THE LAST
            }
            sm[e] = a0;
            sm[e + NB4] = a1;
            sm[e + 2u * NB4] = a2;
            sm[e + 3u * NB4] = a3;
            if (at + 1u >= ring_first()) {
                let to = ring_to(at) * VALUES * DK * Q4 + head + 4u * d4 * Q4 + col + c4;
                state[to] = a0;
                state[to + Q4] = a1;
                state[to + 2u * Q4] = a2;
                state[to + 3u * Q4] = a3;
            }
        }
        workgroupBarrier();
    }
}
"#;

/// A thread's X and Y (`WALK`): its position's rows of W (from `wb`) and of q (from `qb`), Q4 vec4s
/// each, with column c4 of the block of S, the rows in order: WALK_ROWS vec4s of each row asked for at
/// once, then their terms, each element of S read once for both.
fn rows_product() -> String {
    rows_product_by(WALK_ROWS)
}

/// `rows_product` with `batch` vec4s of each row asked for at once.
fn rows_product_by(batch: usize) -> String {
    let mut text = format!("                for (var d0 = 0u; d0 < Q4; d0 += {batch}u) {{\n");
    for x in 0..batch {
        text += &format!("                    let w{x} = p[wb + d0 + {x}u];\n                    let q{x} = u[qb + d0 + {x}u];\n");
    }
    for x in 0..batch {
        for (c, part) in ["x", "y", "z", "w"].iter().enumerate() {
            text += &format!("                    let s{x}{part} = sm[(4u * (d0 + {x}u) + {c}u) * NB4 + c4];\n                    x = fma(vec4(w{x}.{part}), s{x}{part}, x);\n                    y = fma(vec4(q{x}.{part}), s{x}{part}, y);\n");
        }
    }
    text + "                }\n"
}

/// The vec4s of a row (X and Y) or the keys (the state) a thread of `WALK` asks for at once.
const WALK_BATCH: usize = 4;

/// The vec4s of a row (X and Y) a thread of `WALK` asks for at once. With four, as the keys, the walk took 102 VGPRs
/// (118 with Y through workgroup memory), and three workgroups of 256 threads a compute unit: of its 256 workgroups
/// the last 16 waited for a second round, 1.00 ms a piece of 2,048 where 240 took 0.65 (`kbench walk`, with
/// KBENCH_WALK_GROUPS). Two at a time it takes 71, every workgroup runs at once: 0.77 to 0.79 ms for 1.01 to 1.04, the
/// same words (rows of 1 0.81, 8 0.97; keys of 2 0.91, 8 0.97 to 0.98, 16 1.03).
const WALK_ROWS: usize = 2;

/// The keys of WALK_BATCH positions from s0, asked for together.
fn walk_keys() -> String {
    walk_keys_by(WALK_BATCH)
}

/// `walk_keys` for `batch` positions.
fn walk_keys_by(batch: usize) -> String {
    (0..batch).map(|x| format!("                let k{x} = u[(start + s0 + {x}u) * ch4 + kb];\n")).collect()
}

/// A thread's terms of the state (`WALK`) for `count` of the chunk's positions from s0, each key's
/// four rows times its factor, by δ_s. The keys are read before the terms, with no condition
/// between, so that their reads go out together (behind conditions the driver waited for each).
fn state_terms(count: usize) -> String {
    let mut text = String::new();
    for x in 0..count {
        text += &format!("                let kv{x} = k{x} * th[s0 + {x}u].y;\n                let dv{x} = dl[(s0 + {x}u) * NB4 + c4];\n                a0 = fma(vec4(kv{x}.x), dv{x}, a0);\n                a1 = fma(vec4(kv{x}.y), dv{x}, a1);\n                a2 = fma(vec4(kv{x}.z), dv{x}, a2);\n                a3 = fma(vec4(kv{x}.w), dv{x}, a3);\n");
    }
    text
}

/// `PREP`'s A_rs and products e_rs (q̂_r·k̂_s) of its thread's four s, each component by name (a
/// vector a loop's counter indexes is what an RDNA4 driver computed wrong: crate::unroll).
fn products() -> String {
    let mut text = String::new();
    for (x, part) in ["x", "y", "z", "w"].iter().enumerate() {
        text += &format!("        var p{x} = 0.0;\n        if (s0 + {x}u < rr) {{\n            let decay = et[rr * C + s0 + {x}u];\n            am[rr * C + s0 + {x}u] = bs[rr] * decay * kk.{part};\n            p{x} = decay * qk.{part};\n        }} else if (s0 + {x}u == rr) {{\n            p{x} = qk.{part};\n        }}\n");
    }
    text
}

/// `PREP`'s q̂ and k̂ into workgroup memory: a thread's four vec4s of each (C Q4 = 1024 of them over
/// 256 threads) asked for at once, then written where the chunk has them.
fn qk_stage() -> String {
    let mut text = String::new();
    for x in 0..4 {
        text += &format!("    let e{x} = min(li + {}u, n * Q4 - 1u);\n    let b{x} = (start + e{x} / Q4) * ch4 + i * Q4 + e{x} % Q4;\n    let q{x} = u[b{x}];\n    let k{x} = u[b{x} + KEYS * Q4];\n", 256 * x);
    }
    for x in 0..4 {
        text += &format!("    if (li + {o}u < n * Q4) {{\n        qv[li + {o}u] = q{x} * nrm[e{x} / Q4];\n        kh[li + {o}u] = k{x} * nrm[C + e{x} / Q4];\n    }}\n", o = 256 * x);
    }
    text
}

/// `PREP`'s v into workgroup memory, as `qk_stage` takes q and k.
fn v_stage() -> String {
    let mut text = String::new();
    for x in 0..4 {
        text += &format!("    let f{x} = min(li + {}u, n * Q4 - 1u);\n    let v{x} = u[(start + f{x} / Q4) * ch4 + (2u * KEYS + j) * Q4 + f{x} % Q4];\n", 256 * x);
    }
    for x in 0..4 {
        text += &format!("    if (li + {o}u < n * Q4) {{\n        qv[li + {o}u] = v{x};\n    }}\n", o = 256 * x);
    }
    text
}

/// `PREP`'s column of T, thread c = li: every row of the chunk written out, its terms from s = 0.
fn t_column() -> String {
    let mut text = String::from("        let c = li;\n        let t0 = select(0.0, 1.0, c == 0u);\n");
    for r in 1..DELTA_CHUNK {
        text += "        {\n            var acc = 0.0;\n";
        for s in 0..r {
            text += &format!("            acc = fma(am[{}u + {s}u], t{s}, acc);\n", r * DELTA_CHUNK);
        }
        text += &format!("            let t = select(select(0.0, 1.0, c == {r}u), -acc, c < {r}u);\n            et[{}u + c] = t;\n            t{r} = t;\n        }}\n", r * DELTA_CHUNK);
    }
    // The registers, declared before the rows that write them.
    let declared: String = (1..DELTA_CHUNK).map(|r| format!("        var t{r} = 0.0;\n")).collect();
    text.replacen("        {\n", &format!("{declared}        {{\n"), 1)
}

/// The gated norm of each position's o, as DELTA takes it: ô = RMS(o) γ σ(z_j), by DELTA's tree.
/// Dispatch (VALUES, count, 1).
const NORM: &str = r#"
override KEYS: u32;     // key heads
override VALUES: u32;   // value heads
override EPS: f32;
override SCALE: f32;    // unused here; the other kernels of the delta rule take it
override ROW: u32;      // floats of a position's projection
override COPIES: u32 = 1u;
override SLOT_OF: u32 = 1u;
const DK = 128u;

@group(0) @binding(0) var<storage, read> p: array<f32>;            // [position][ROW]: z at (2 KEYS + VALUES) DK
@group(0) @binding(1) var<storage, read> gamma: array<f32>;        // ssm_norm [DK], shared by the heads
@group(0) @binding(2) var<storage, read_write> out: array<f32>;    // [position][VALUES][DK]: o, then ô

var<workgroup> red: array<f32, 128>;

// The sum of v over the workgroup's 128 threads, for all of them (DELTA's `total`).
fn total(t: u32, v: f32) -> f32 {
    workgroupBarrier();
    red[t] = v;
    for (var half = 64u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (t < half) {
            red[t] += red[t + half];
        }
    }
    workgroupBarrier();
    return red[0];
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let j = group.x;
    let at = group.y;
    let z = (2u * KEYS + VALUES) * DK;
    let o = out[(at * VALUES + j) * DK + t];
    let normed = o * inverseSqrt(total(t, o * o) / f32(DK) + EPS) * gamma[t];
    out[(at * VALUES + j) * DK + t] = normed * (1.0 / (1.0 + exp(-p[at * ROW + z + j * DK + t])));
}
"#;

fn with_chunk(source: &str) -> String {
    [POS, RING, &HEAD.replace("CHUNK_N", &format!("{DELTA_CHUNK}u")), source].concat()
}

/// The chunks' T, U, W, products and three numbers (`PREP`). Bindings: a `Pos`, the convolved
/// channels, the projection, ssm_a, ssm_dt.bias. Dispatch (VALUES, the run's chunks or more, 1):
/// count / DELTA_CHUNK rounded up, and COPIES − 1 more, is enough.
pub fn delta_chunk_prep() -> String {
    lean(delta_chunk_prep_staged())
}

/// `PREP` as main had it, q̂ and v staged in workgroup memory (41 KB of it: one workgroup a compute unit): `kbench walk`.
pub fn delta_chunk_prep_staged() -> String {
    let source = PREP.replace("// THE QK STAGE\n", &qk_stage()).replace("// THE V STAGE\n", &v_stage()).replace("// THE COLUMN\n", &t_column());
    with_chunk(&source.replace("// THE PRODUCTS\n", &products()))
}


/// `PREP` without q̂ and v in workgroup memory: q̂_r taken as q_r times 1 / |q_r| where the products read it, v read
/// where U reads it, U written only once every thread has read its v. 25 KB of workgroup memory where the staged
/// prep holds 41 KB, so that a compute unit holds two of its workgroups: 0.46 ms a piece of 2,048 for 0.63, every word
/// of U, W, the products and the three numbers the same (`kbench walk 2048 7 prep:staged prep:built`).
fn lean(staged: String) -> String {
    let built = staged;
    let mut qk = String::new();
    for x in 0..4 {
        qk += &format!("    let e{x} = min(li + {}u, n * Q4 - 1u);\n    let b{x} = (start + e{x} / Q4) * ch4 + i * Q4 + e{x} % Q4;\n    let k{x} = u[b{x} + KEYS * Q4];\n", 256 * x);
    }
    for x in 0..4 {
        qk += &format!("    if (li + {o}u < n * Q4) {{\n        kh[li + {o}u] = k{x} * nrm[C + e{x} / Q4];\n    }}\n", o = 256 * x);
    }
    let swaps: [(String, String); 6] = [
        ("var<workgroup> qv: array<vec4<f32>, C * Q4>;   // [C][Q4]: q̂, then v\n".into(), String::new()),
        (qk_stage(), qk),
        (v_stage(), String::new()),
        ("            let b = qv[rr * Q4 + c];\n".into(), "            let b = u[(start + rr) * ch4 + i * Q4 + c] * nrm[rr];\n".into()),
        (
            "    let ru = li / 8u;\n    let c0 = (li % 8u) * 4u;\n    if (ru < n) {\n        var u0 = vec4(0.0);\n        var u1 = vec4(0.0);\n        var u2 = vec4(0.0);\n        var u3 = vec4(0.0);\n        var w0 = vec4(0.0);\n        var w1 = vec4(0.0);\n        var w2 = vec4(0.0);\n        var w3 = vec4(0.0);\n".into(),
            "    let ru = li / 8u;\n    let c0 = (li % 8u) * 4u;\n    var u0 = vec4(0.0);\n    var u1 = vec4(0.0);\n    var u2 = vec4(0.0);\n    var u3 = vec4(0.0);\n    var w0 = vec4(0.0);\n    var w1 = vec4(0.0);\n    var w2 = vec4(0.0);\n    var w3 = vec4(0.0);\n    let vb = start * ch4 + (2u * KEYS + j) * Q4 + c0;\n    if (ru < n) {\n".into(),
        ),
        (
            "            u0 = fma(vec4(t), qv[s * Q4 + c0], u0);\n            u1 = fma(vec4(t), qv[s * Q4 + c0 + 1u], u1);\n            u2 = fma(vec4(t), qv[s * Q4 + c0 + 2u], u2);\n            u3 = fma(vec4(t), qv[s * Q4 + c0 + 3u], u3);\n".into(),
            "            u0 = fma(vec4(t), u[vb + s * ch4], u0);\n            u1 = fma(vec4(t), u[vb + s * ch4 + 1u], u1);\n            u2 = fma(vec4(t), u[vb + s * ch4 + 2u], u2);\n            u3 = fma(vec4(t), u[vb + s * ch4 + 3u], u3);\n".into(),
        ),
    ];
    let mut out = built;
    for (from, to) in &swaps {
        assert!(out.matches(from.as_str()).count() == 1, "the prep as delta_chunk_prep_lean expects it: {from}");
        out = out.replace(from.as_str(), to);
    }
    // U and W written after every thread has read its v (U goes where v is).
    let write = "        }\n        let ub = (start + ru) * ch4 + (2u * KEYS + j) * Q4 + c0;\n";
    assert!(out.matches(write).count() == 1, "the prep's writes of U and W");
    out.replace(write, "        }\n    }\n    workgroupBarrier();\n    if (ru < n) {\n        let ub = (start + ru) * ch4 + (2u * KEYS + j) * Q4 + c0;\n")
}

/// The walk down the chunks (`WALK`). Bindings: a `Pos`, the convolved channels (U in v's place),
/// the projection (as `delta_chunk_prep` left it), the state, the output. Dispatch
/// (VALUES 128 / DELTA_BLOCK, 1, 1).
pub fn delta_chunk_walk() -> String {
    assert!(DELTA_BLOCK == 16 && DELTA_CHUNK * DELTA_BLOCK / 4 == 128, "WALK's threads are laid out for a block of 16 columns and chunks of 32");
    let source = WALK.replace("// THE ROWS\n", &rows_product()).replace("// THE KEYS\n", &walk_keys()).replace("// THE STATE\n", &state_terms(WALK_BATCH)).replace("// THE LAST\n", &state_terms(1));
    with_chunk(&source.replace("BATCH_N", &format!("{WALK_BATCH}u")))
}

/// `delta_chunk_walk` with `rows` vec4s of a row and `keys` keys asked for at once (WALK_ROWS and WALK_BATCH as built),
/// for `kbench walk`.
pub fn delta_chunk_walk_mixed(rows: usize, keys: usize) -> String {
    assert!(DELTA_CHUNK % keys == 0 && DELTA_CHUNK % rows == 0);
    let source = WALK.replace("// THE ROWS\n", &rows_product_by(rows)).replace("// THE KEYS\n", &walk_keys_by(keys)).replace("// THE STATE\n", &state_terms(keys)).replace("// THE LAST\n", &state_terms(1));
    with_chunk(&source.replace("BATCH_N", &format!("{keys}u")))
}

/// The gated norm (`NORM`). Bindings: the projection, ssm_norm, the output. Dispatch (VALUES, count, 1).
pub fn delta_chunk_norm() -> String {
    NORM.to_string()
}
