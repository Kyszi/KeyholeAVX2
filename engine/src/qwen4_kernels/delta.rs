//! The linear attention (section 6): the convolution (`conv`) and the delta rule (`delta`,
//! `delta_held` and `delta_runs`, for runs of more than one position).

use super::*;

/// The linear attention's convolution over time (section 6): for each of the first CHANNELS
/// of the projection P (q, k and v), u = silu(Σ_j W[c][j] P_{p-3+j}[c]), with the channels of
/// the three tokens before the run kept in `state` (zero at the start of a sequence). One
/// thread per channel walks the run's positions in order, and leaves the last three in
/// `state`: in the copy of each position that moves on in the RING, and of the last before
/// those. Dispatch (CHANNELS / 64, 1).
const CONV: &str = r#"
override CHANNELS: u32;
override ROW: u32;    // floats of a position's projection

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> p: array<f32>;             // [position][ROW]
@group(0) @binding(2) var<storage, read> weight: array<f32>;        // [channel][4]
@group(0) @binding(3) var<storage, read_write> state: array<f32>;   // [copy][3][CHANNELS]: P_{p-3}, P_{p-2}, P_{p-1}
@group(0) @binding(4) var<storage, read_write> u: array<f32>;       // [position][CHANNELS]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    if (c >= CHANNELS) {
        return;
    }
    let old = ring_from(0u) * 3u * CHANNELS + c;
    var s0 = state[old];
    var s1 = state[old + CHANNELS];
    var s2 = state[old + 2u * CHANNELS];
    for (var t = 0u; t < pp.count; t++) {
        let now = p[t * ROW + c];
        let v = weight[4u * c] * s0 + weight[4u * c + 1u] * s1 + weight[4u * c + 2u] * s2 + weight[4u * c + 3u] * now;
        u[t * CHANNELS + c] = v / (1.0 + exp(-v));
        s0 = s1;
        s1 = s2;
        s2 = now;
        if (t + 1u >= ring_first()) {
            let left = ring_to(t) * 3u * CHANNELS + c;
            state[left] = s0;
            state[left + CHANNELS] = s1;
            state[left + 2u * CHANNELS] = s2;
        }
    }
}
"#;

pub fn conv() -> String {
    [POS, RING, CONV].concat()
}

/// CONV for a long run, a thread a channel and position, where CONV's thread walks every position of its channel: 128
/// workgroups at Qwen4-35B-A3B's 8,192 channels, each waiting on its loads one position after another (0.68 ms a layer of
/// a piece of 2,048 positions). Each u is CONV's, by the same text: P_{t-3}, P_{t-2} and P_{t-1} are the projection's or,
/// before the run, the state's three, as CONV's walk has them there. The state is only read; CONV_RING writes the copies
/// CONV leaves, after it. Dispatch (CHANNELS / 64, count / 4 rounded up).
const CONV_LONG: &str = r#"
override CHANNELS: u32;
override ROW: u32;    // floats of a position's projection

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> p: array<f32>;             // [position][ROW]
@group(0) @binding(2) var<storage, read> weight: array<f32>;        // [channel][4]
@group(0) @binding(3) var<storage, read> state: array<f32>;         // [copy][3][CHANNELS]: P_{p-3}, P_{p-2}, P_{p-1}
@group(0) @binding(4) var<storage, read_write> u: array<f32>;       // [position][CHANNELS]

// P_{t - back} of channel c (back 1 to 3): the run's projection, or before the run the state's copy from `old` on.
fn before(old: u32, t: u32, back: u32, c: u32) -> f32 {
    if (t >= back) {
        return p[(t - back) * ROW + c];
    }
    return state[old + (3u + t - back) * CHANNELS];
}

@compute @workgroup_size(64, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    let t = id.y;
    if (c >= CHANNELS || t >= pp.count) {
        return;
    }
    let old = ring_from(0u) * 3u * CHANNELS + c;
    // `now` first: asked for after the three before it, the driver of 2026-12-17 (32.0.32031.5009) gave the positions
    // that read the state a `now` of 0 (`kbench rewrites conv`, KBENCH_CONV_FORM).
    let now = p[t * ROW + c];
    let s0 = before(old, t, 3u, c);
    let s1 = before(old, t, 2u, c);
    let s2 = before(old, t, 1u, c);
    let v = weight[4u * c] * s0 + weight[4u * c + 1u] * s1 + weight[4u * c + 2u] * s2 + weight[4u * c + 3u] * now;
    u[t * CHANNELS + c] = v / (1.0 + exp(-v));
}
"#;

pub fn conv_long() -> String {
    [POS, RING, CONV_LONG].concat()
}

/// The state CONV leaves, after CONV_LONG: for each position from which it moves on in the RING, the copy of
/// (P_{t-2}, P_{t-1}, P_t) that CONV writes there, P before the run being the state's. One thread per channel reads what
/// it needs of the state before it writes any. Dispatch (CHANNELS / 64, 1).
const CONV_RING: &str = r#"
override CHANNELS: u32;
override ROW: u32;    // floats of a position's projection

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> p: array<f32>;             // [position][ROW]
@group(0) @binding(2) var<storage, read_write> state: array<f32>;   // [copy][3][CHANNELS]: P_{p-3}, P_{p-2}, P_{p-1}

// P_x of the thread's channel (x from -3 on): the run's projection, or before the run the state's copy from `old` on.
fn at(old: u32, x: i32, c: u32) -> f32 {
    if (x >= 0) {
        return p[u32(x) * ROW + c];
    }
    return state[old + u32(3 + x) * CHANNELS];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    if (c >= CHANNELS) {
        return;
    }
    let old = ring_from(0u) * 3u * CHANNELS + c;
    let first = max(ring_first(), 1u) - 1u; // the first position whose state CONV writes
    // P_{first-3}, P_{first-2}, P_{first-1}, read before any copy is written; each position then moves them on as CONV does.
    var s0 = at(old, i32(first) - 3, c);
    var s1 = at(old, i32(first) - 2, c);
    var s2 = at(old, i32(first) - 1, c);
    for (var t = first; t < pp.count; t++) {
        let now = p[t * ROW + c];
        s0 = s1;
        s1 = s2;
        s2 = now;
        let left = ring_to(t) * 3u * CHANNELS + c;
        state[left] = s0;
        state[left + CHANNELS] = s1;
        state[left + 2u * CHANNELS] = s2;
    }
}
"#;

pub fn conv_ring() -> String {
    [POS, RING, CONV_RING].concat()
}

/// The gated delta rule of one value head j per workgroup (section 6), and the gated norm of
/// its output, for each position of the run in order: q̂ and k̂ of key head j mod KEYS;
/// β_j = σ(b_j); g_j = A_j softplus(a_j + dt_j); S_j ← exp(g_j) S_j; δ = β_j (v_j − S_jᵀ k̂);
/// S_j ← S_j + k̂ δᵀ; o = S_jᵀ q̂ / sqrt(128); ô = RMS(o) γ σ(z_j). Thread t owns column t of
/// S_j (value dimension t) and walks it twice a position: once for Sᵀk̂, once to update it and
/// form Sᵀq̂; it reads the copy of S the RING gives the position and writes the one it is to
/// leave, the same copy unless the run can be taken back there. Dispatch (VALUES, 1).
// shortcut: S stays in VRAM and is read twice and written once a position; a run of more than one position holds it in registers instead (`delta_runs`).
const DELTA: &str = r#"
override KEYS: u32;     // key heads
override VALUES: u32;   // value heads
override EPS: f32;
override SCALE: f32;    // 1 / sqrt(128), rounded to f32 once as the reference rounds it
override ROW: u32;      // floats of a position's projection
const DK = 128u;        // dimensions of a head

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> u: array<f32>;            // [position][q KEYS DK, k KEYS DK, v VALUES DK]: the convolved channels
@group(0) @binding(2) var<storage, read> p: array<f32>;            // [position][ROW]: the projection; z at (2 KEYS + VALUES) DK, then b [VALUES], a [VALUES]
@group(0) @binding(3) var<storage, read> a_neg: array<f32>;        // ssm_a, which holds −exp(A_log)
@group(0) @binding(4) var<storage, read> dt: array<f32>;           // ssm_dt.bias
@group(0) @binding(5) var<storage, read> gamma: array<f32>;        // ssm_norm [DK], shared by the heads
@group(0) @binding(6) var<storage, read_write> state: array<f32>;  // [copy][VALUES][DK rows: key dims][DK columns: value dims]
@group(0) @binding(7) var<storage, read_write> out: array<f32>;    // [position][VALUES][DK]: ô

var<workgroup> qs: array<f32, 128>;
var<workgroup> ks: array<f32, 128>;
var<workgroup> red: array<f32, 128>;

// The sum of v over the workgroup's 128 threads, for all of them.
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

// ln(1 + v) for v >= 0, accurate where v is small (log(1 + v) loses its digits there).
fn log1p(v: f32) -> f32 {
    if (v < 0.0625) {
        return v * (1.0 - v * (0.5 - v * (1.0 / 3.0 - v * (0.25 - v * 0.2))));
    }
    return log(1.0 + v);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let j = group.x;
    let i = j % KEYS;
    let channels = (2u * KEYS + VALUES) * DK;
    let z = (2u * KEYS + VALUES) * DK;
    let gates = z + VALUES * DK;
    for (var at = 0u; at < pp.count; at++) {
        let s0 = ring_from(at) * VALUES * DK * DK + j * DK * DK + t;
        let s1 = ring_to(at) * VALUES * DK * DK + j * DK * DK + t;
        let ub = at * channels;
        let pb = at * ROW;
        let q = u[ub + i * DK + t];
        let k = u[ub + (KEYS + i) * DK + t];
        qs[t] = q * inverseSqrt(total(t, q * q) + EPS);
        ks[t] = k * inverseSqrt(total(t, k * k) + EPS);
        let beta = 1.0 / (1.0 + exp(-p[pb + gates + j]));
        let x = p[pb + gates + VALUES + j] + dt[j];
        let soft = select(log1p(exp(x)), x, x > 20.0);
        let decay = exp(a_neg[j] * soft);
        workgroupBarrier(); // every thread's qs and ks are there
        var kv = 0.0;
        for (var r = 0u; r < DK; r++) {
            kv += state[s0 + r * DK] * decay * ks[r];
        }
        let delta = (u[ub + (2u * KEYS + j) * DK + t] - kv) * beta;
        var o = 0.0;
        for (var r = 0u; r < DK; r++) {
            let s = state[s0 + r * DK] * decay + ks[r] * delta;
            state[s1 + r * DK] = s;
            o += s * qs[r];
        }
        o = o * SCALE;
        let normed = o * inverseSqrt(total(t, o * o) / f32(DK) + EPS) * gamma[t];
        out[(at * VALUES + j) * DK + t] = normed * (1.0 / (1.0 + exp(-p[pb + z + j * DK + t])));
    }
}
"#;

pub fn delta() -> String {
    [POS, RING, DELTA].concat()
}

/// DELTA with each thread's column of S_j held in 128 registers across the run's positions
/// (`c0` to `c127`, the loops written out so that nothing indexes them at run time): read once
/// from the copy the ring gives the first position, and written only where the ring keeps a copy
/// (`ring_first`, as CONV writes its window), where DELTA reads it twice and writes it once at
/// every position. `kv`, `update` and `o` are a column row's three statements, with R for the
/// row: Sᵀk̂'s term, the row's new value, Sᵀq̂'s term. The engine's are `delta_runs`'.
pub fn delta_held(kv: &str, update: &str, o: &str) -> String {
    let lines = |each: &dyn Fn(usize) -> String| (0..128).map(each).collect::<String>();
    let row = |form: &str, r: usize| format!("        {}\n", form.replace('R', &r.to_string()));
    let source = swap(DELTA, "    for (var at = 0u; at < pp.count; at++) {\n        let s0 = ring_from(at) * VALUES * DK * DK + j * DK * DK + t;\n", &format!("    let s0 = ring_from(0u) * VALUES * DK * DK + j * DK * DK + t;\n{}    for (var at = 0u; at < pp.count; at++) {{\n", lines(&|r| format!("    var c{r} = state[s0 + {r}u * DK];\n"))));
    let source = swap(&source, "        var kv = 0.0;\n        for (var r = 0u; r < DK; r++) {\n            kv += state[s0 + r * DK] * decay * ks[r];\n        }\n", &format!("        var kv = 0.0;\n{}", lines(&|r| row(kv, r))));
    let source = swap(
        &source,
        "        var o = 0.0;\n        for (var r = 0u; r < DK; r++) {\n            let s = state[s0 + r * DK] * decay + ks[r] * delta;\n            state[s1 + r * DK] = s;\n            o += s * qs[r];\n        }\n",
        &format!("        var o = 0.0;\n{}        if (at + 1u >= ring_first()) {{\n{}        }}\n", lines(&|r| row(update, r) + &row(o, r)), lines(&|r| format!("            state[s1 + {r}u * DK] = c{r};\n"))),
    );
    [POS, RING, &source].concat()
}

/// The delta rule of a run of more than one position (a checking run, a prompt's piece): DELTA
/// with each thread's column of S held in registers (`delta_held`), its three statements as the
/// driver compiles DELTA's (read from its machine code through VK_AMD_shader_info): Sᵀk̂'s terms
/// fma(decay S, k̂, kv) in order; the row fma(k̂ (v − Sᵀk̂), β, decay S), where the source's
/// δ = (v − Sᵀk̂) β is never formed; Sᵀq̂'s terms fma(S, q̂, o) in order. So every word of the
/// output and of each copy of the state is DELTA's (`kbench rewrites delta`: runs of 1 to 64, one
/// copy and eight). The earlier search wrote the row with δ formed and found no form with DELTA's
/// bits (24 tried). A step keeps DELTA: held, it was no faster (kbench at Qwen4-35B-A3B's shapes,
/// the layers up to their picks 6.47 and 6.55 ms against 6.38 and 6.52), where a run of 2 took
/// 6.82 and 6.80 for 6.93 and 6.97, a run of 3 7.67 and 7.64 for 7.87 and 7.90.
pub fn delta_runs() -> String {
    delta_held("kv = fma(cR * decay, ks[R], kv);", "cR = fma(ks[R] * (u[ub + (2u * KEYS + j) * DK + t] - kv), beta, cR * decay);", "o = fma(cR, qs[R], o);")
}

/// The delta rule of a step and of a short run with a head's rows of S among GROUPS threads a
/// column: a workgroup of 128 GROUPS threads, thread (g, t) holding rows 128 g / GROUPS to
/// 128 (g + 1) / GROUPS - 1 of column t in registers (`c0`, `c1`, ...), all of them asked for at
/// once at the start. DELTA's thread walks its 128 rows eight loads at a time, so a step's delta
/// rule waits for 32 round trips to memory, with 4,096 threads reading; here 16,384 threads (at 4
/// groups) ask for the whole state at once. Sᵀk̂ and Sᵀq̂ are each one chain of fused multiply-adds
/// down the 128 rows in order, as `delta_runs` writes them (DELTA's machine code): group g takes
/// the chain from group g - 1 through workgroup memory (`relay`), adds its rows' terms in order and
/// hands it on, so every sum is rounded as DELTA rounds it. The rows' updates are `delta_runs'`
/// statement, each its own. The norms and the output are DELTA's, on the first group's threads.
/// Every word of the output and of each copy of the state is DELTA's (`kbench rewrites delta`).
/// At Qwen4-35B-A3B's shapes at position 10,300 (`kbench kinds`, 30 layers) a step's delta rule
/// took 0.730 ms in the step as DELTA, 0.521 so with 4 groups, 0.587 with 2; without its reads
/// and writes of the state (wrong numbers) DELTA took 0.261, and the state's bytes are 0.233 at
/// 540 GB/s. A run of 2 to 4 positions gains less (`delta_runs` reads its state once a run).
pub fn delta_relay_each(groups: usize) -> String {
    assert!(groups >= 2 && 128 % groups == 0 && groups <= 8, "groups of a column: 2, 4 or 8");
    let rows = 128 / groups;
    let lines = |each: &dyn Fn(usize) -> String| (0..rows).map(each).collect::<String>();
    let source = DELTA_RELAY
        .replace("GROUPS_N", &format!("{groups}u"))
        .replace("ROWS_N", &format!("{rows}u"))
        .replace("THREADS_N", &(128 * groups).to_string())
        .replace("        // LOAD\n", &lines(&|r| format!("    var c{r} = state[s0 + (b + {r}u) * DK];\n")))
        .replace("                // KV\n", &lines(&|r| format!("                kv = fma(c{r} * decay, ks[b + {r}u], kv);\n")))
        .replace("        // UPDATE\n", &lines(&|r| format!("        c{r} = fma(ks[b + {r}u] * (v - kv), beta, c{r} * decay);\n")))
        .replace("                // O\n", &lines(&|r| format!("                o = fma(c{r}, qs[b + {r}u], o);\n")))
        .replace("            // STORE\n", &lines(&|r| format!("            state[s1 + (b + {r}u) * DK] = c{r};\n")));
    [POS, RING, &source].concat()
}

const DELTA_RELAY: &str = r#"
override KEYS: u32;     // key heads
override VALUES: u32;   // value heads
override EPS: f32;
override SCALE: f32;    // 1 / sqrt(128), rounded to f32 once as the reference rounds it
override ROW: u32;      // floats of a position's projection
const DK = 128u;        // dimensions of a head
const GROUPS = GROUPS_N;   // threads a column
const ROWS = ROWS_N;       // rows a thread

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> u: array<f32>;            // [position][q KEYS DK, k KEYS DK, v VALUES DK]: the convolved channels
@group(0) @binding(2) var<storage, read> p: array<f32>;            // [position][ROW]: the projection; z at (2 KEYS + VALUES) DK, then b [VALUES], a [VALUES]
@group(0) @binding(3) var<storage, read> a_neg: array<f32>;        // ssm_a, which holds −exp(A_log)
@group(0) @binding(4) var<storage, read> dt: array<f32>;           // ssm_dt.bias
@group(0) @binding(5) var<storage, read> gamma: array<f32>;        // ssm_norm [DK], shared by the heads
@group(0) @binding(6) var<storage, read_write> state: array<f32>;  // [copy][VALUES][DK rows: key dims][DK columns: value dims]
@group(0) @binding(7) var<storage, read_write> out: array<f32>;    // [position][VALUES][DK]: ô

var<workgroup> qs: array<f32, 128>;
var<workgroup> ks: array<f32, 128>;
var<workgroup> red: array<f32, 128>;
var<workgroup> relay: array<f32, 128>;

// The sum of v over the first group's 128 threads by DELTA's tree, for all the workgroup's threads.
fn total(li: u32, v: f32) -> f32 {
    workgroupBarrier();
    if (li < DK) {
        red[li] = v;
    }
    for (var half = 64u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (li < half) {
            red[li] += red[li + half];
        }
    }
    workgroupBarrier();
    return red[0];
}

// ln(1 + v) for v >= 0, accurate where v is small (log(1 + v) loses its digits there).
fn log1p(v: f32) -> f32 {
    if (v < 0.0625) {
        return v * (1.0 - v * (0.5 - v * (1.0 / 3.0 - v * (0.25 - v * 0.2))));
    }
    return log(1.0 + v);
}

@compute @workgroup_size(THREADS_N)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let j = group.x;
    let i = j % KEYS;
    let t = li % DK;
    let g = li / DK;
    let b = g * ROWS;
    let channels = (2u * KEYS + VALUES) * DK;
    let z = (2u * KEYS + VALUES) * DK;
    let gates = z + VALUES * DK;
    let s0 = ring_from(0u) * VALUES * DK * DK + j * DK * DK + t;
        // LOAD
    for (var at = 0u; at < pp.count; at++) {
        let s1 = ring_to(at) * VALUES * DK * DK + j * DK * DK + t;
        let ub = at * channels;
        let pb = at * ROW;
        let q = u[ub + i * DK + t];
        let k = u[ub + (KEYS + i) * DK + t];
        let qn = q * inverseSqrt(total(li, q * q) + EPS);
        let kn = k * inverseSqrt(total(li, k * k) + EPS);
        if (li < DK) {
            qs[t] = qn;
            ks[t] = kn;
        }
        let beta = 1.0 / (1.0 + exp(-p[pb + gates + j]));
        let x = p[pb + gates + VALUES + j] + dt[j];
        let soft = select(log1p(exp(x)), x, x > 20.0);
        let decay = exp(a_neg[j] * soft);
        workgroupBarrier(); // every thread's qs and ks are there
        var kv = 0.0;
        for (var s = 0u; s < GROUPS; s++) {
            if (g == s) {
                if (s > 0u) {
                    kv = relay[t];
                }
                // KV
                relay[t] = kv;
            }
            workgroupBarrier();
        }
        kv = relay[t];
        let v = u[ub + (2u * KEYS + j) * DK + t];
        // UPDATE
        workgroupBarrier(); // every thread has its kv before the relay carries o
        var o = 0.0;
        for (var s = 0u; s < GROUPS; s++) {
            if (g == s) {
                if (s > 0u) {
                    o = relay[t];
                }
                // O
                relay[t] = o;
            }
            workgroupBarrier();
        }
        o = relay[t];
        if (at + 1u >= ring_first()) {
            // STORE
        }
        o = o * SCALE;
        let normed = o * inverseSqrt(total(li, o * o) / f32(DK) + EPS) * gamma[t];
        if (li < DK) {
            out[(at * VALUES + j) * DK + t] = normed * (1.0 / (1.0 + exp(-p[pb + z + j * DK + t])));
        }
    }
}
"#;

/// `delta_relay` with a run's per-position work outside its walk down the positions: eight positions
/// at a time (a chunk), their q̂ and k̂ are taken first, each group of 128 threads several norms side
/// by side, each by DELTA's tree in a part of workgroup memory of its own; their β, decay and v are
/// read and computed once; then the walk; then the outputs' norms, side by side again. The walk has
/// one relay a position, and one more a chunk: a position's Sᵀq̂ and the next one's Sᵀk̂ both read
/// the state the position leaves, so one relay carries the two sums down the groups, a group's rows
/// of k̂, q̂ and the decayed state in registers before it. `delta_relay_each` takes each position's
/// q̂, k̂ and output norm one after another by the first group and two relays a position, 37 barriers;
/// here a chunk's barriers are 16 for its norms, five a position and seven more. The same statements
/// on the same values: every word of the output and of each copy of the state is DELTA's (`kbench
/// rewrites delta`). A layer of Qwen4-35B-A3B (`kbench deltat`, an RX 7900 GRE, us): runs of 1, 2,
/// 4, 5 and 8 positions 8.5, 11.6, 13.6, 14.9 and 17.7 (8.8, 12.7, 16.2, 19.6 and 24.8 in another
/// sitting with two relays a position and chunks of four, as it was); a piece of 75 107 and one of
/// 511 680, for 444 and 2,975 in `delta_chunks`. KEYHOLE_HOIST=0: `delta_relay_each`.
pub fn delta_relay(groups: usize) -> String {
    match std::env::var_os("KEYHOLE_HOIST").is_none_or(|v| v != "0") {
        true => delta_relay_hoisted(groups),
        false => delta_relay_each(groups),
    }
}

/// `delta_relay` as it is built (KEYHOLE_HOIST unread), for kbench to set the two side by side.
pub fn delta_relay_hoisted(groups: usize) -> String {
    hoisted(groups, true)
}

/// `delta_relay_hoisted`, or without `outputs` its walk for the state alone (`delta_replay`).
fn hoisted(groups: usize, outputs: bool) -> String {
    assert!(groups >= 2 && 128 % groups == 0 && groups <= 8, "groups of a column: 2, 4 or 8");
    let rows = 128 / groups;
    let lines = |each: &dyn Fn(usize) -> String| (0..rows).map(each).collect::<String>();
    let of_outputs = |text: &str| if outputs { text.to_string() } else { String::new() };
    let source = DELTA_HOISTED
        .replace("GROUPS_N", &format!("{groups}u"))
        .replace("ROWS_N", &format!("{rows}u"))
        .replace("THREADS_N", &(128 * groups).to_string())
        .replace("    // LOAD\n", &lines(&|r| format!("    var c{r} = state[s0 + (b + {r}u) * DK];\n")))
        .replace("        // FIRST\n", &lines(&|r| format!("        var k{r} = ks[b + {r}u];\n        var d{r} = c{r} * decay;\n")))
        .replace("                // KV\n", &lines(&|r| format!("                kv = fma(d{r}, k{r}, kv);\n")))
        .replace("            // UPDATE\n", &lines(&|r| format!("            c{r} = fma(k{r} * (v - kv), beta, d{r});\n")))
        .replace("                // STORE\n", &lines(&|r| format!("                state[s1 + (b + {r}u) * DK] = c{r};\n")))
        .replace("            // NEXT\n", &lines(&|r| of_outputs(&format!("            let q{r} = qs[a * DK + b + {r}u];\n")) + &format!("            k{r} = ks[then * DK + b + {r}u];\n            d{r} = c{r} * decay;\n")))
        .replace("                    // BOTH\n", &lines(&|r| of_outputs(&format!("                    o = fma(c{r}, q{r}, o);\n")) + &format!("                    kv = fma(d{r}, k{r}, kv);\n")));
    let source = match outputs {
        true => source,
        // What carries Sᵀq̂, line by line.
        false => source.lines().filter(|line| !line.ends_with("// Sᵀq̂")).map(|line| [line, "\n"].concat()).collect(),
    };
    [POS, RING, &source].concat()
}

/// A position's record in `delta_relay_once`'s `saved`: k̂ and v (DK each), then β and the decay.
const RECORD: &str = "(2u * DK + 2u)";

/// `delta_relay_hoisted` for a run whose refused positions are replayed (`delta_replay`): a run
/// writes the state of its last position alone, not each position's copy, and a run of more than
/// one position writes each position's k̂, v, β and decay, as its walk takes them, into `saved`
/// [position][VALUES][2 DK + 2] (binding 8). The same statements on the same values: the run's
/// output and its last copy are DELTA's, the copies before it are not written.
pub fn delta_relay_once(groups: usize) -> String {
    let source = delta_relay_hoisted(groups);
    let source = swap(
        &source,
        "@group(0) @binding(7) var<storage, read_write> out: array<f32>;    // [position][VALUES][DK]: ô\n",
        "@group(0) @binding(7) var<storage, read_write> out: array<f32>;    // [position][VALUES][DK]: ô\n@group(0) @binding(8) var<storage, read_write> saved: array<f32>;  // [position][VALUES][RECORD]: k̂, v, β, decay\n",
    );
    let saving = "        workgroupBarrier(); // every q̂, k̂, v, β and decay of the chunk is there\n        if (pp.count > 1u) {\n            for (var e = li; e < n * DK; e += GROUPS * DK) {\n                let rec = ((first + e / DK) * VALUES + j) * RECORD;\n                saved[rec + e % DK] = ks[e];\n                saved[rec + DK + e % DK] = vs[e];\n            }\n            if (li < n) {\n                let rec = ((first + li) * VALUES + j) * RECORD;\n                saved[rec + 2u * DK] = betas[li];\n                saved[rec + 2u * DK + 1u] = decays[li];\n            }\n        }\n";
    let source = swap(&source, "        workgroupBarrier(); // every q̂, k̂, v, β and decay of the chunk is there\n", saving);
    swap(&source, "            if (at + 1u >= ring_first()) {\n", "            if (at + 1u == pp.count) {\n").replace("RECORD", RECORD)
}

/// The positions a run kept, when it was refused a draft, walked again from the state the run
/// started from with the k̂, v, β and decay `delta_relay_once` saved, into the copy the next run
/// starts from (qwen4/replay.rs): `delta_relay_hoisted`'s walk, its relays and its update, with
/// neither its outputs nor their norms, so every word of the state is the one DELTA leaves after
/// those positions. Bindings: a `Pos` (count: the positions; slot: the copy they start from; shift:
/// the copy written), `saved`, the state. Dispatch (VALUES, 1, 1).
pub fn delta_replay(groups: usize) -> String {
    let source = hoisted(groups, false);
    let cut = |source: &str, from: &str, to: &str, with: &str| {
        let start = source.find(from).expect("the part to cut");
        let end = start + source[start..].find(to).expect("the end of the part to cut");
        assert!(source[end..].find(from).is_none(), "the part to cut once");
        format!("{}{with}{}", &source[..start], &source[end..])
    };
    let bindings = "@group(0) @binding(0) var<uniform> pp: Pos;\n@group(0) @binding(1) var<storage, read> saved: array<f32>;      // [position][VALUES][RECORD]: k̂, v, β, decay\n@group(0) @binding(2) var<storage, read_write> state: array<f32>; // [copy][VALUES][DK][DK]\n\n";
    let source = cut(&source, "@group(0) @binding(0)", "var<workgroup> ks", bindings);
    let load = "        for (var e = li; e < n * DK; e += GROUPS * DK) {\n            let rec = ((first + e / DK) * VALUES + j) * RECORD;\n            ks[e] = saved[rec + e % DK];\n            vs[e] = saved[rec + DK + e % DK];\n        }\n        if (li < n) {\n            let rec = ((first + li) * VALUES + j) * RECORD;\n            betas[li] = saved[rec + 2u * DK];\n            decays[li] = saved[rec + 2u * DK + 1u];\n        }\n";
    let source = cut(&source, "        // The chunk's v, β and decay, and its q̂ and k̂", "        workgroupBarrier(); // every q̂, k̂, v, β and decay of the chunk is there\n", load);
    let source = cut(&source, "        // The chunk's outputs, side by side.\n", "        workgroupBarrier(); // the chunk's parts of workgroup memory are read before the next chunk writes them\n", "");
    let source = swap(&source, "            if (at + 1u >= ring_first()) {\n", "            if (at + 1u == pp.count) {\n");
    let source = swap(&source, "    let s0 = ring_from(0u) * VALUES * DK * DK", "    let s0 = pp.slot * VALUES * DK * DK");
    swap(&source, "            let s1 = ring_to(at) * VALUES * DK * DK", "            let s1 = pp.shift * VALUES * DK * DK").replace("RECORD", RECORD)
}

const DELTA_HOISTED: &str = r#"
override KEYS: u32;     // key heads
override VALUES: u32;   // value heads
override EPS: f32;
override SCALE: f32;    // 1 / sqrt(128), rounded to f32 once as the reference rounds it
override ROW: u32;      // floats of a position's projection
const DK = 128u;        // dimensions of a head
const GROUPS = GROUPS_N;   // threads a column
const ROWS = ROWS_N;       // rows a thread
const CHUNK = 8u;          // positions whose inputs and norms are taken together

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> u: array<f32>;            // [position][q KEYS DK, k KEYS DK, v VALUES DK]: the convolved channels
@group(0) @binding(2) var<storage, read> p: array<f32>;            // [position][ROW]: the projection; z at (2 KEYS + VALUES) DK, then b [VALUES], a [VALUES]
@group(0) @binding(3) var<storage, read> a_neg: array<f32>;        // ssm_a, which holds −exp(A_log)
@group(0) @binding(4) var<storage, read> dt: array<f32>;           // ssm_dt.bias
@group(0) @binding(5) var<storage, read> gamma: array<f32>;        // ssm_norm [DK], shared by the heads
@group(0) @binding(6) var<storage, read_write> state: array<f32>;  // [copy][VALUES][DK rows: key dims][DK columns: value dims]
@group(0) @binding(7) var<storage, read_write> out: array<f32>;    // [position][VALUES][DK]: ô

var<workgroup> qs: array<f32, 1024>;             // [position of the chunk][DK]: q̂
var<workgroup> os: array<f32, 1024>;             // Sᵀq̂
var<workgroup> red: array<f32, 2048>;            // [norm of a group's][group][DK]: each its tree
var<workgroup> ks: array<f32, 1024>;             // k̂
var<workgroup> vs: array<f32, 1024>;             // v
var<workgroup> relay_o: array<f32, 128>; // Sᵀq̂
var<workgroup> relay_kv: array<f32, 128>;
var<workgroup> betas: array<f32, 8>;
var<workgroup> decays: array<f32, 8>;

// ln(1 + v) for v >= 0, accurate where v is small (log(1 + v) loses its digits there).
fn log1p(v: f32) -> f32 {
    if (v < 0.0625) {
        return v * (1.0 - v * (0.5 - v * (1.0 / 3.0 - v * (0.25 - v * 0.2))));
    }
    return log(1.0 + v);
}

@compute @workgroup_size(THREADS_N)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let j = group.x;
    let i = j % KEYS;
    let t = li % DK;
    let g = li / DK;
    let b = g * ROWS;
    let channels = (2u * KEYS + VALUES) * DK;
    let z = (2u * KEYS + VALUES) * DK;
    let gates = z + VALUES * DK;
    let s0 = ring_from(0u) * VALUES * DK * DK + j * DK * DK + t;
    // LOAD
    for (var first = 0u; first < pp.count; first += CHUNK) {
        let n = min(CHUNK, pp.count - first);
        // The chunk's v, β and decay, and its q̂ and k̂: norm 2 a + w is position a's q (w 0) or k (w 1), every group of
        // 128 threads those of its number and each GROUPS on side by side, each by DELTA's tree over its 128 squares.
        for (var e = li; e < n * DK; e += GROUPS * DK) {
            vs[e] = u[(first + e / DK) * channels + (2u * KEYS + j) * DK + e % DK];
        }
        if (li < n) {
            let pb = (first + li) * ROW;
            betas[li] = 1.0 / (1.0 + exp(-p[pb + gates + j]));
            let x = p[pb + gates + VALUES + j] + dt[j];
            let soft = select(log1p(exp(x)), x, x > 20.0);
            decays[li] = exp(a_neg[j] * soft);
        }
        var qk: array<f32, 2u * CHUNK / GROUPS>;
        for (var x = 0u; x < 2u * CHUNK / GROUPS; x++) {
            let norm = x * GROUPS + g;
            qk[x] = u[(first + min(norm / 2u, n - 1u)) * channels + (norm % 2u * KEYS + i) * DK + t];
            red[norm * DK + t] = qk[x] * qk[x];
        }
        for (var half = 64u; half > 0u; half >>= 1u) {
            workgroupBarrier();
            if (t < half) {
                for (var x = 0u; x < 2u * CHUNK / GROUPS; x++) {
                    red[(x * GROUPS + g) * DK + t] += red[(x * GROUPS + g) * DK + t + half];
                }
            }
        }
        workgroupBarrier();
        for (var x = 0u; x < 2u * CHUNK / GROUPS; x++) {
            let norm = x * GROUPS + g;
            let normed = qk[x] * inverseSqrt(red[norm * DK] + EPS);
            if (norm % 2u == 0u) {
                qs[norm / 2u * DK + t] = normed;
            } else {
                ks[norm / 2u * DK + t] = normed;
            }
        }
        workgroupBarrier(); // every q̂, k̂, v, β and decay of the chunk is there
        // The first position's Sᵀk̂, relayed down the groups.
        var decay = decays[0];
        // FIRST
        var kv = 0.0;
        for (var s = 0u; s < GROUPS; s++) {
            if (g == s) {
                if (s > 0u) {
                    kv = relay_kv[t];
                }
                // KV
                relay_kv[t] = kv;
            }
            workgroupBarrier();
        }
        for (var a = 0u; a < n; a++) {
            let at = first + a;
            let then = min(a + 1u, n - 1u); // the next position of the chunk; past its last the relay's Sᵀk̂ is not used
            let s1 = ring_to(at) * VALUES * DK * DK + j * DK * DK + t;
            let beta = betas[a];
            let v = vs[a * DK + t];
            kv = relay_kv[t];
            // UPDATE
            if (at + 1u >= ring_first()) {
                // STORE
            }
            decay = decays[then];
            // NEXT
            workgroupBarrier(); // every thread has its kv before the relay carries the next
            var o = 0.0; // Sᵀq̂
            kv = 0.0;
            for (var s = 0u; s < GROUPS; s++) {
                if (g == s) {
                    if (s > 0u) {
                        o = relay_o[t]; // Sᵀq̂
                        kv = relay_kv[t];
                    }
                    // BOTH
                    relay_o[t] = o; // Sᵀq̂
                    relay_kv[t] = kv;
                }
                workgroupBarrier();
            }
            if (li < DK) { os[a * DK + t] = relay_o[t]; } // Sᵀq̂
        }
        workgroupBarrier(); // every Sᵀq̂ of the chunk is there
        // The chunk's outputs, side by side.
        var on: array<f32, max(1u, CHUNK / GROUPS)>;
        for (var x = 0u; x < max(1u, CHUNK / GROUPS); x++) {
            let a = x * GROUPS + g;
            on[x] = os[min(a, n - 1u) * DK + t] * SCALE;
            red[a * DK + t] = on[x] * on[x];
        }
        for (var half = 64u; half > 0u; half >>= 1u) {
            workgroupBarrier();
            if (t < half) {
                for (var x = 0u; x < max(1u, CHUNK / GROUPS); x++) {
                    red[(x * GROUPS + g) * DK + t] += red[(x * GROUPS + g) * DK + t + half];
                }
            }
        }
        workgroupBarrier();
        for (var x = 0u; x < max(1u, CHUNK / GROUPS); x++) {
            let a = x * GROUPS + g;
            if (a < n) {
                let at = first + a;
                let normed = on[x] * inverseSqrt(red[a * DK] / f32(DK) + EPS) * gamma[t];
                out[(at * VALUES + j) * DK + t] = normed * (1.0 / (1.0 + exp(-p[at * ROW + z + j * DK + t])));
            }
        }
        workgroupBarrier(); // the chunk's parts of workgroup memory are read before the next chunk writes them
    }
}
"#;

/// `delta_runs` for a prompt's pieces: a run of more than 8 positions (qwen4.rs SHORT) takes its
/// positions eight at a time, and takes the eight positions' q̂ and k̂ before its walk down them
/// and their outputs' norms after it, where `delta_runs` takes each of the three sums across the
/// workgroup inside the walk, one position after another, each with its eight barriers. Each sum
/// is `total`'s, by the same tree on the same squares, a chunk's sixteen (or eight) side by side,
/// and each q̂, k̂ and ô the same expression of it, so every word of the output and of each copy
/// of the state is DELTA's (`kbench rewrites delta`: runs of 1, 2, 3, 5, 8, 9, 64 and 300, one copy
/// and eight). A run of 8 positions or fewer walks as `delta_runs` does. At Qwen4-35B-A3B's shapes
/// (kbench engine, a piece at 8,192, the layers up to their picks) a piece of 1,024 took 624.04
/// and 626.84 ms for 644.06 and 647.40, a piece of 300 178.94 and 178.65 for 184.29 and 184.07.
pub fn delta_pieces() -> String {
    pieces(true)
}

/// `delta_pieces` for runs of more than 8 positions alone: its chunks' walk, without the walk of a
/// run of 8 or fewer beside it. Every word of the output and of each copy of the state is DELTA's
/// (`kbench rewrites delta`).
pub fn delta_chunks() -> String {
    pieces(false)
}

/// `delta_pieces`, or with `short` false `delta_chunks`.
fn pieces(short: bool) -> String {
    let source = delta_runs();
    let head = "    for (var at = 0u; at < pp.count; at++) {\n";
    let end = "        out[(at * VALUES + j) * DK + t] = normed * (1.0 / (1.0 + exp(-p[pb + z + j * DK + t])));\n    }\n";
    let (a, b) = (source.find(head).expect("delta_runs' walk"), source.find(end).expect("delta_runs' output") + end.len());
    let walk = &source[a..b];
    let chunked = swap(walk, head, CHUNK_HEAD);
    let chunked = swap(&chunked, "        let q = u[ub + i * DK + t];\n        let k = u[ub + (KEYS + i) * DK + t];\n        qs[t] = q * inverseSqrt(total(t, q * q) + EPS);\n        ks[t] = k * inverseSqrt(total(t, k * k) + EPS);\n", "");
    let chunked = swap(&chunked, "        workgroupBarrier(); // every thread's qs and ks are there\n", "");
    assert_eq!((chunked.matches("ks[").count(), chunked.matches("qs[").count()), (256, 128), "delta_runs' rows");
    let chunked = chunked.replace("ks[", "ksc[e * DK + ").replace("qs[", "qsc[e * DK + ");
    let chunked = swap(&chunked, "        o = o * SCALE;\n        let normed = o * inverseSqrt(total(t, o * o) / f32(DK) + EPS) * gamma[t];\n        out[(at * VALUES + j) * DK + t] = normed * (1.0 / (1.0 + exp(-p[pb + z + j * DK + t])));\n    }\n", CHUNK_TAIL);
    let body = match short {
        true => format!("    if (pp.count <= 8u) {{\n{walk}    }} else {{\n{chunked}    }}\n"),
        false => format!("    {{\n{chunked}    }}\n"),
    };
    let source = format!("{}{body}{}", &source[..a], &source[b..]);
    swap(&source, "var<workgroup> red: array<f32, 128>;\n", "var<workgroup> red: array<f32, 128>;\nvar<workgroup> qsc: array<f32, 1024>; // a chunk's q̂: [position][DK]\nvar<workgroup> ksc: array<f32, 1024>; // its k̂\nvar<workgroup> osc: array<f32, 1024>; // its outputs before their norms\nvar<workgroup> sq: array<f32, 2048>;  // the squares and their sums: [16][DK]\n")
}

/// `delta_pieces`' start of a chunk: its eight positions' q and k, their sixteen norms' sums by
/// `total`'s tree side by side, q̂ and k̂; then the walk down the chunk's positions.
const CHUNK_HEAD: &str = r#"    for (var at0 = 0u; at0 < pp.count; at0 += 8u) {
        let n = min(8u, pp.count - at0);
        for (var e = 0u; e < 8u; e++) {
            let ae = min(at0 + e, pp.count - 1u) * channels;
            let qe = u[ae + i * DK + t];
            let ke = u[ae + (KEYS + i) * DK + t];
            qsc[e * DK + t] = qe;
            ksc[e * DK + t] = ke;
            sq[2u * e * DK + t] = qe * qe;
            sq[(2u * e + 1u) * DK + t] = ke * ke;
        }
        for (var half = 64u; half > 0u; half >>= 1u) {
            workgroupBarrier();
            if (t < half) {
                for (var r = 0u; r < 16u; r++) {
                    sq[r * DK + t] += sq[r * DK + t + half];
                }
            }
        }
        workgroupBarrier();
        for (var e = 0u; e < 8u; e++) {
            qsc[e * DK + t] = qsc[e * DK + t] * inverseSqrt(sq[2u * e * DK] + EPS);
            ksc[e * DK + t] = ksc[e * DK + t] * inverseSqrt(sq[(2u * e + 1u) * DK] + EPS);
        }
        workgroupBarrier();
        for (var e = 0u; e < n; e++) {
        let at = at0 + e;
"#;

/// `delta_pieces`' end of a chunk: each position's output kept before its norm, then the chunk's
/// eight norms' sums by `total`'s tree side by side, and the outputs.
const CHUNK_TAIL: &str = r#"        o = o * SCALE;
        osc[e * DK + t] = o;
        }
        for (var e = 0u; e < 8u; e++) {
            sq[e * DK + t] = osc[e * DK + t] * osc[e * DK + t];
        }
        for (var half = 64u; half > 0u; half >>= 1u) {
            workgroupBarrier();
            if (t < half) {
                for (var r = 0u; r < 8u; r++) {
                    sq[r * DK + t] += sq[r * DK + t + half];
                }
            }
        }
        workgroupBarrier();
        for (var e = 0u; e < n; e++) {
            let at = at0 + e;
            let o = osc[e * DK + t];
            let normed = o * inverseSqrt(sq[e * DK] / f32(DK) + EPS) * gamma[t];
            out[(at * VALUES + j) * DK + t] = normed * (1.0 / (1.0 + exp(-p[at * ROW + z + j * DK + t])));
        }
        workgroupBarrier();
    }
"#;
