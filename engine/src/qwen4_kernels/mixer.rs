//! The kernels around a layer's mixers: the write-backs with the next norm (`after_moe`,
//! `after_mixer`), the head's inputs (`head_in`), and the mixer's low-rank step (`lowrank`) and
//! output (`combine`, section 5).

use super::*;

/// `text` five times over, for five of a thread's elements in a write-back: `#` is the
/// element's number among the five, `@` its index (i, i + WIDE, ..., i + 4 WIDE).
fn five(text: &str) -> String {
    (0..5).map(|a| text.replace('#', &a.to_string()).replace('@', &format!("i + {a}u * WIDE"))).collect()
}

/// A write-back's second walk, AFTER_MOE's and AFTER_MIXER's alike (their `NORM`): n = x scale γ
/// of a thread's elements, five asked for at a time.
fn norm() -> String {
    format!("    i = lane;\n    for (; i + 4u * WIDE < D; i += 5u * WIDE) {{\n{}{}{}    }}\n    for (; i < D; i += WIDE) {{\n        n[at + i] = x[at + i] * scale * gamma[s * D + i];\n    }}", five("        let x# = x[at + @];\n"), five("        let g# = gamma[s * D + @];\n"), five("        n[at + @] = x# * scale * g#;\n"))
}

/// The MoE's write-back (section 4.2, step 7) and the next mixer's norm (section 5): for each
/// stream s, x_s += (the VRAM experts' sum + the RAM experts' sum + σ(gate) f_sh) w'_s, then
/// n_s = RMS(x_s) γ_s. With FIRST, the token's first layer: x_s = e. One workgroup of 256
/// threads per (stream, position). Dispatch (4, count).
///
/// A thread has ten elements of a stream, and asks for five of them at a time before it uses
/// any (FIVE and NORM are filled in by `after_moe`): a write-back has four workgroups, too few
/// for a thread's wait on each element to hide behind the others'. Asked for one at a time,
/// this kernel and AFTER_MIXER took 0.37 ms of a token each, timestamped; so, 0.20 and 0.17:
/// the same sums in the same order (kbench: the step's logits to the bit).
const AFTER_MOE: &str = r#"
override D: u32;
override EPS: f32;
override FIRST: u32;
override GATE: u32;   // where the shared expert's gate is among the router's outputs: after the experts' logits

@group(0) @binding(0) var<storage, read_write> x: array<f32>;   // [position][4][D]
@group(0) @binding(1) var<storage, read> fsh: array<f32>;       // [position][D]: the shared expert's output
@group(0) @binding(2) var<storage, read> logits: array<f32>;    // [position][GATE + 1]: the router's
@group(0) @binding(3) var<storage, read> gpu: array<f32>;       // [position][D]: the VRAM experts' weighted sum
@group(0) @binding(4) var<storage, read> cpu: array<f32>;       // [position][D]: the RAM experts' weighted sum; with FIRST, the embedding
@group(0) @binding(5) var<storage, read> w: array<f32>;         // [position][4]: w'_s
@group(0) @binding(6) var<storage, read> gamma: array<f32>;     // [4][D]
@group(0) @binding(7) var<storage, read_write> n: array<f32>;   // [position][4][D]

@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let (s, t) = (group.x, group.y);
    let at = (t * 4u + s) * D;
    let row = t * D;
    let gate = 1.0 / (1.0 + exp(-logits[t * (GATE + 1u) + GATE]));
    var sum = 0.0;
    var i = lane;
    for (; i + 4u * WIDE < D; i += 5u * WIDE) {
FIVE
    }
    for (; i < D; i += WIDE) {
        var v = cpu[row + i];
        if (FIRST == 0u) {
            v = x[at + i] + (gpu[row + i] + cpu[row + i] + gate * fsh[row + i]) * w[t * 4u + s];
        }
        x[at + i] = v;
        sum += v * v;
    }
    wide[lane] = sum;
    fold(lane, false);
    let scale = inverseSqrt(wide[0] / f32(D) + EPS);
NORM
}
"#;

pub fn after_moe() -> String {
    let first = [five("        let c# = cpu[row + @];\n"), five("        var v# = c#;\n")].concat();
    let later = [five("            let x# = x[at + @];\n"), five("            let p# = gpu[row + @];\n"), five("            let f# = fsh[row + @];\n"), five("            v# = x# + (p# + c# + gate * f#) * w[t * 4u + s];\n")].concat();
    let rest = [five("        x[at + @] = v#;\n"), five("        sum += v# * v#;\n")].concat();
    let five = format!("{first}        if (FIRST == 0u) {{\n{later}        }}\n{}", rest.trim_end());
    [FOLD, AFTER_MOE].concat().replace("let (s, t) = (group.x, group.y);", "let s = group.x;\n    let t = group.y;").replace("FIVE", &five).replace("NORM", &norm())
}

/// The token mixer's write-back (section 4.2, step 4) and the MoE mixer's norm: x_s += y w_s,
/// then n_s = RMS(x_s) γ_s. One workgroup of 256 threads per (stream, position). Dispatch (4, count).
const AFTER_MIXER: &str = r#"
override D: u32;
override EPS: f32;

@group(0) @binding(0) var<storage, read_write> x: array<f32>;   // [position][4][D]
@group(0) @binding(1) var<storage, read> y: array<f32>;         // [position][D]: the token mixer's output
@group(0) @binding(2) var<storage, read> w: array<f32>;         // [position][4]: w_s
@group(0) @binding(3) var<storage, read> gamma: array<f32>;     // [4][D]
@group(0) @binding(4) var<storage, read_write> n: array<f32>;   // [position][4][D]

@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let s = group.x;
    let t = group.y;
    let at = (t * 4u + s) * D;
    var sum = 0.0;
    var i = lane;
    for (; i + 4u * WIDE < D; i += 5u * WIDE) {
FIVE
    }
    for (; i < D; i += WIDE) {
        let v = x[at + i] + y[t * D + i] * w[t * 4u + s];
        x[at + i] = v;
        sum += v * v;
    }
    wide[lane] = sum;
    fold(lane, false);
    let scale = inverseSqrt(wide[0] / f32(D) + EPS);
NORM
}
"#;

pub fn after_mixer() -> String {
    let five = [five("        let x# = x[at + @];\n"), five("        let y# = y[t * D + @];\n"), five("        let v# = x# + y# * w[t * 4u + s];\n"), five("        x[at + @] = v#;\n"), five("        sum += v# * v#;\n")].concat();
    [FOLD, AFTER_MIXER].concat().replace("FIVE", five.trim_end()).replace("NORM", &norm())
}

/// The order in which the driver adds a thread's squares in AFTER_MOE and AFTER_MIXER at width
/// `d`, as their machine code shows it (VK_AMD_shader_info): where the walk of five elements
/// runs once (8 elements a thread, Qwen4-35B-A3B), it starts from the second element's square
/// and adds the first's to it, then the others in order; where it runs twice (10, Flash-Next),
/// in order from the first. Each add is the one fused multiply-add `fma(v, v, sum)`. None for
/// other widths, which keep those kernels.
pub(super) fn squares_order(d: usize) -> Option<Vec<usize>> {
    match (d % 256, d / 256) {
        (0, e @ 5..=9) => Some([1, 0].into_iter().chain(2..e).collect()),
        (0, 10) => Some((0..10).collect()),
        _ => None,
    }
}

/// AFTER_MOE and AFTER_MIXER with each of a thread's elements, and its γ, asked for at once at
/// the start (the elements of width `d` / 256 a thread, written out), where those ask for five at
/// a time, then one at a time, then again for the norm after the fold: the same products, the
/// sum of squares written as the fused multiply-adds the driver makes of theirs
/// (`squares_order`), the same norm; the same bits (`kbench rewrites writes`). The order of the
/// squares had to be read from the machine code: added as the source of those kernels has it,
/// in one straight walk, it rounded otherwise (results/qwen-kernels.md, the tenth pass).
pub fn after_moe_at(d: usize) -> Option<String> {
    let order = squares_order(d)?;
    let each = |text: &str| (0..order.len()).map(|e| text.replace('#', &e.to_string()).replace('@', &format!("lane + {e}u * WIDE"))).collect::<String>();
    let mut body = [each("    let c# = cpu[row + @];\n"), each("    let g# = gamma[s * D + @];\n"), each("    var v# = c#;\n")].concat();
    body += "    if (FIRST == 0u) {\n        let ws = w[t * 4u + s];\n";
    body += &[each("        let x# = x[at + @];\n"), each("        let p# = gpu[row + @];\n"), each("        let f# = fsh[row + @];\n"), each("        v# = fma(fma(gate, f#, p# + c#), ws, x#);\n")].concat();
    body += "    }\n";
    body += &each("    x[at + @] = v#;\n");
    Some(written_out(AFTER_MOE, &body, &order))
}

/// `after_moe_at` for AFTER_MIXER: x_s += y w_s.
pub fn after_mixer_at(d: usize) -> Option<String> {
    let order = squares_order(d)?;
    let each = |text: &str| (0..order.len()).map(|e| text.replace('#', &e.to_string()).replace('@', &format!("lane + {e}u * WIDE"))).collect::<String>();
    let body = ["    let ws = w[t * 4u + s];\n".to_string(), each("    let x# = x[at + @];\n"), each("    let y# = y[t * D + @];\n"), each("    let g# = gamma[s * D + @];\n"), each("    let v# = fma(y#, ws, x#);\n"), each("    x[at + @] = v#;\n")].concat();
    Some(written_out(AFTER_MIXER, &body, &order))
}

/// A write-back's kernel with its walks replaced by `body` (which leaves v0, v1, ... and g0, g1,
/// ...), the squares added in `order`, and the norm of the elements written out. Each n is
/// (x scale) γ, as those kernels round it; written so with γ asked for before the fold, the driver
/// made it (x γ) scale (and saw through a select on s < 4), so each x scale has a second use, in
/// a least of them all that guards a store no different from the first: a product used twice is
/// not taken apart.
fn written_out(kernel: &str, body: &str, order: &[usize]) -> String {
    let start = kernel.find("    var sum = 0.0;\n").expect("the write-back's walk");
    let end = kernel.find("    wide[lane] = sum;\n").expect("the write-back's fold");
    let squares: String = order[1..].iter().map(|e| format!("    sum = fma(v{e}, v{e}, sum);\n")).collect();
    let sums = format!("{body}    var sum = v{0} * v{0};\n{squares}", order[0]);
    let scaled: String = (0..order.len()).map(|e| format!("    let sx{e} = v{e} * scale;\n    n[at + lane + {e}u * WIDE] = sx{e} * g{e};\n")).collect();
    let least = (1..order.len()).fold("sx0".to_string(), |m, e| format!("min({m}, sx{e})"));
    let norm = format!("{scaled}    if ({least} == g0) {{\n        n[at + lane] = sx0 * g0;\n    }}\n");
    let kernel = format!("{}{sums}{}", &kernel[..start], &kernel[end..]).replace("NORM", norm.trim_end());
    [FOLD, &kernel].concat().replace("let (s, t) = (group.x, group.y);", "let s = group.x;\n    let t = group.y;")
}

/// The head's two inputs, normed (docs/qwen4-mtp.md section 3): ê = RMS(e) ⊙ enorm of each
/// position's token, and Ĥ_s = RMS(H_s) ⊙ hnorm_s of each stream of the residual the position
/// is paired with: the row of x `pp.shift` rows before its own, and where the run has no such
/// row, `last`. One workgroup of 256 threads per (stream, or as the fifth the embedding;
/// position). Dispatch (5, count).
const HEAD_IN: &str = r#"
override D: u32;
override EPS: f32;

@group(0) @binding(0) var<uniform> pp: Pos;                      // shift: a position's residual is that many rows before its own in x (0 or 1)
@group(0) @binding(1) var<storage, read> e: array<f32>;          // [position][D]: the tokens' embeddings
@group(0) @binding(2) var<storage, read> x: array<f32>;          // [position][4][D]: residuals
@group(0) @binding(3) var<storage, read> last: array<f32>;       // [4][D]: the residual before those of x
@group(0) @binding(4) var<storage, read> gamma: array<f32>;      // enorm [D], then hnorm [4][D]
@group(0) @binding(5) var<storage, read_write> en: array<f32>;   // [position][D]: ê
@group(0) @binding(6) var<storage, read_write> hn: array<f32>;   // [position][4][D]: Ĥ

fn value(s: u32, t: u32, i: u32) -> f32 {
    if (s == 4u) {
        return e[t * D + i];
    }
    if (t < pp.shift) {
        return last[s * D + i];
    }
    return x[((t - pp.shift) * 4u + s) * D + i];
}

@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let s = group.x;
    let t = group.y;
    var sum = 0.0;
    for (var i = lane; i < D; i += WIDE) {
        let v = value(s, t, i);
        sum += v * v;
    }
    wide[lane] = sum;
    fold(lane, false);
    let scale = inverseSqrt(wide[0] / f32(D) + EPS);
    for (var i = lane; i < D; i += WIDE) {
        let v = value(s, t, i) * scale;
        if (s == 4u) {
            en[t * D + i] = v * gamma[i];
        } else {
            hn[(t * 4u + s) * D + i] = v * gamma[(1u + s) * D + i];
        }
    }
}
"#;

pub fn head_in() -> String {
    [POS, FOLD, HEAD_IN].concat()
}

/// The mixer's low-rank step (section 5), on c = W_di n: a = silu(c / 4) of the first LOW,
/// w_s = 2 σ(c / 4) of the INJECT after them (none at the output). One thread each.
/// Dispatch (ceil((LOW + INJECT) / 64), count).
const LOWRANK: &str = r#"
override LOW: u32;
override INJECT: u32;
override ROW: u32;    // floats of a position's c

@group(0) @binding(0) var<storage, read> c: array<f32>;         // [position][ROW]
@group(0) @binding(1) var<storage, read_write> a: array<f32>;   // [position][LOW]
@group(0) @binding(2) var<storage, read_write> w: array<f32>;   // [position][INJECT]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let t = id.y;
    if (i < LOW) {
        let v = c[t * ROW + i] / 4.0;
        a[t * LOW + i] = v / (1.0 + exp(-v));
    } else if (i < LOW + INJECT) {
        w[t * INJECT + i - LOW] = 2.0 * (1.0 / (1.0 + exp(-(c[t * ROW + i] / 4.0))));
    }
}
"#;

pub fn lowrank() -> String {
    LOWRANK.to_string()
}

/// The mixer's output (section 5): h = (1/4) Σ_s n_s σ(g_s), g = W_u a. One thread per
/// element. Dispatch (D / 64, count).
const COMBINE: &str = r#"
override D: u32;

@group(0) @binding(0) var<storage, read> n: array<f32>;   // [position][4][D]
@group(0) @binding(1) var<storage, read> g: array<f32>;   // [position][4][D]
@group(0) @binding(2) var<storage, read_write> h: array<f32>;   // [position][D]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let t = id.y;
    if (i >= D) {
        return;
    }
    var sum = 0.0;
    for (var s = 0u; s < 4u; s++) {
        let at = (t * 4u + s) * D + i;
        sum += 1.0 / (1.0 + exp(-g[at])) * n[at];
    }
    h[t * D + i] = sum / 4.0;
}
"#;

pub fn combine() -> String {
    COMBINE.to_string()
}
