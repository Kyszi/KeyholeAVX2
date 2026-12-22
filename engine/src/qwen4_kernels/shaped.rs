//! The kernels of a step and a short run with their shape as a parameter: what this module's kernels give,
//! to the bit, laid on a card's threads otherwise. Which shape is fastest differs by card, matrix and length of
//! run; `kbench writes` measures them, and the load takes a set of them by card (step_shapes.rs: AMD's cards a set measured
//! on an RX 7900 GRE, other cards none yet; KEYHOLE_STEP_SHAPES=0: every kernel as built).

use super::*;

/// A product's shape (Q8_0, Q4_0 and bf16): rows and positions a workgroup of 64 threads takes, and the steps of a
/// thread's walk whose words are asked for before the first is used. Written "4x2a8". With `four`, such as
/// "4x2a2/16g128", sixteen threads a row in workgroups of so many threads, each with the sums of four threads of the 64
/// and their four words in one read: a quarter of the reads of the weights, and an eighth of those of the scales, for a
/// card whose reads are limited by their number (an RTX 3090 reads a word as fast as four). Then `rows` are of one
/// group of sixteen.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Tile {
    pub rows: usize,
    pub positions: usize,
    pub ahead: usize,
    pub four: Option<usize>,
}

impl std::str::FromStr for Tile {
    type Err = String;
    fn from_str(s: &str) -> Result<Tile, String> {
        let bad = || format!("{s}: a shape is ROWSxPOSITIONSaSTEPS, such as 4x2a8, with /16 or /16gGROUP behind it for sixteen threads a row");
        let (shape, four) = match s.split_once('/') {
            None => (s, None),
            Some((shape, "16")) => (shape, Some(64)),
            Some((shape, rest)) => (shape, Some(rest.strip_prefix("16g").and_then(|g| g.parse::<usize>().ok()).filter(|g| [32, 128, 256].contains(g)).ok_or_else(bad)?)),
        };
        let (rows, rest) = shape.split_once('x').ok_or_else(bad)?;
        let (positions, ahead) = rest.split_once('a').ok_or_else(bad)?;
        let n = |v: &str| v.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(bad);
        let tile = Tile { rows: n(rows)?, positions: n(positions)?, ahead: n(ahead)?, four };
        if tile.rows * tile.positions > if four.is_some() { 16 } else { 64 } || tile.ahead > 64 { Err(bad()) } else { Ok(tile) }
    }
}

impl std::fmt::Display for Tile {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}x{}a{}", self.rows, self.positions, self.ahead)?;
        match self.four {
            None => Ok(()),
            Some(64) => f.write_str("/16"),
            Some(group) => write!(f, "/16g{group}"),
        }
    }
}

impl Tile {
    /// The grid of a product of `rows` rows whose rows' walks start at the same word every `period` rows: the positions a
    /// workgroup takes, then y and z. Constants ROWS, BLOCKS and PERIOD.
    pub fn grid(&self, rows: usize, period: usize) -> [u32; 3] {
        let tiles = period * rows.div_ceil(period).div_ceil(self.rows);
        match self.four {
            None => [self.positions as u32, 256, tiles.div_ceil(256) as u32],
            Some(group) => {
                let groups = tiles.div_ceil(group / 16);
                [self.positions as u32, groups.min(256) as u32, groups.div_ceil(256) as u32]
            }
        }
    }
}

/// A walk of PRODUCT over `words` words a block written out for a tile: `row(i, j)` the statements that ask for
/// step j's words of row i, `input(t, j)` for position t's, `add(i, t, j)` the sum's new value from the old (`@`).
/// `turned`: each row starts its walk 64 words further on than the one before, as Q8_WALK has it, or every one at its
/// first word, as BF16_WALK.
fn tile_walk(tile: Tile, words: usize, turned: bool, step: &str, row: &dyn Fn(usize, usize) -> String, input: &dyn Fn(usize, usize) -> String, add: &dyn Fn(usize, usize, usize) -> String) -> String {
    let Tile { rows, positions, ahead, .. } = tile;
    let start = if turned { "r0 * 64u % words; // that of each of the rows" } else { "0u;" };
    let mut text = format!("    let words = BLOCKS * {words}u;\n    let start = {start}\n");
    for i in 0..rows {
        text += &format!("    let line{i} = min(r0 + PERIOD * {i}u, ROWS - 1u); // a row past the end is computed again, not written\n");
        (0..positions).for_each(|t| text += &format!("    var a{i}_{t} = 0.0;\n"));
    }
    let steps = |n: usize| {
        let mut text = String::new();
        for j in 0..n {
            text += &format!("        let j{j} = j + {j}u * 64u;\n        let k{j} = select(j{j}, j{j} - words, j{j} >= words);\n{}", step.replace('#', &j.to_string()));
            (0..positions).for_each(|t| text += &input(t, j));
            (0..rows).for_each(|i| text += &row(i, j));
        }
        for j in 0..n {
            for i in 0..rows {
                (0..positions).for_each(|t| text += &format!("        a{i}_{t} = {};\n", add(i, t, j).replace('@', &format!("a{i}_{t}"))));
            }
        }
        text
    };
    text += "    var j = lane + start;\n";
    if ahead > 1 {
        text += &format!("    for (; j + {}u < words + start; j += {}u) {{\n{}    }}\n", 64 * (ahead - 1), 64 * ahead, steps(ahead));
    }
    text += &format!("    for (; j < words + start; j += 64u) {{\n{}    }}\n", steps(1));
    for i in 0..rows {
        (0..positions).for_each(|t| text += &format!("    acc[{}u] = a{i}_{t};\n", i * positions + t));
    }
    text
}

/// The products by sixteen threads a row (`Tile::four`): thread t of a row has the sums of PRODUCT's threads 4 t to
/// 4 t + 3 and the four words they take at each step, in their order; the tree over the 64 sums is PRODUCT's, its
/// steps of 32 to 4 between threads, those of 2 and 1 within the first. A workgroup of `group` threads has group / 16
/// rows' groups, each of the `Tile::rows` rows PERIOD apart that PRODUCT's workgroups take. `add(i, t, j, e)`: the new
/// value of the sum of word e.
#[allow(clippy::too_many_arguments)]
fn four_words(tile: Tile, group: usize, words: usize, turned: bool, functions: &str, scale: &str, row: &dyn Fn(usize, usize) -> String, input: &dyn Fn(usize, usize) -> String, add: &dyn Fn(usize, usize, usize, usize) -> String) -> String {
    let Tile { rows, positions, ahead, .. } = tile;
    let sums: Vec<(usize, usize)> = (0..rows).flat_map(|i| (0..positions).map(move |t| (i, t))).collect();
    let lines: String = (0..rows).map(|i| format!("    let line{i} = min(r0 + PERIOD * {i}u, ROWS - 1u); // a row past the end is computed again, not written\n")).collect();
    let starts: String = sums.iter().map(|(i, t)| format!("    var a{i}_{t} = vec4<f32>(0.0);\n")).collect();
    let steps = |n: usize| {
        let mut text = String::new();
        for j in 0..n {
            text += &format!("        let j{j} = j + {j}u * 64u;\n        let k{j} = select(j{j}, j{j} - words, j{j} >= words);\n");
            (0..positions).for_each(|t| text += &input(t, j));
            (0..rows).for_each(|i| text += &row(i, j));
        }
        for j in 0..n {
            for (i, t) in &sums {
                (0..4).for_each(|e| text += &format!("        a{i}_{t}[{e}u] = {};\n", add(*i, *t, j, e).replace('@', &format!("a{i}_{t}[{e}u]"))));
            }
        }
        text
    };
    let many = if ahead > 1 { format!("    for (; j + {}u < words + start; j += {}u) {{\n{}    }}\n", 64 * (ahead - 1), 64 * ahead, steps(ahead)) } else { String::new() };
    let stores: String = sums.iter().map(|(i, t)| format!("    parts[{}u + lane] = a{i}_{t};\n", (i * positions + t) * group)).collect();
    let tree: String = [8usize, 4, 2, 1]
        .map(|half| format!("    workgroupBarrier();\n    if (c < {half}u) {{\n{}    }}\n", (0..sums.len()).map(|a| format!("        parts[{0}u + lane] += parts[{0}u + lane + {half}u];\n", a * group)).collect::<String>()))
        .concat();
    let start = if turned { "r0 * 64u % words; // that of each of the rows" } else { "0u;" };
    let source = format!(
        r#"
override ROWS: u32;
override BLOCKS: u32;        // blocks of 32 weights in a row
override PERIOD: u32 = 1u;   // a group's rows are this many apart
const R = {rows}u;
const T = {positions}u;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;   // [position][BLOCKS * 8]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [position][ROWS]

var<workgroup> parts: array<vec4<f32>, {}>; // [row * T + position][thread]

// The fp16 scale of block b.
fn scale(b: u32) -> f32 {{
{scale}}}
{functions}
@compute @workgroup_size({group})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let c = lane % 16u;
    let tile = (group.y + 256u * group.z) * {}u + lane / 16u; // the rows' group among all
    let r0 = min(tile % PERIOD + PERIOD * R * (tile / PERIOD), ROWS - 1u); // the rows r0 + PERIOD i; past the end, computed again
    let mine = tile % PERIOD + PERIOD * R * (tile / PERIOD) < ROWS;
    let zero = pp.count >> 24u; // 0
    let first = group.x * T;
    var xb: array<u32, T>; // each position's x, in vec4; one past the run is computed again, not written
    for (var t = 0u; t < T; t++) {{
        xb[t] = min(first + t, pp.count - 1u) * BLOCKS * 8u;
    }}
    let words = BLOCKS * {words}u;
    let start = {start}
{lines}{starts}    var j = 4u * c + start;
{many}    for (; j < words + start; j += 64u) {{
{}    }}
{stores}{tree}    workgroupBarrier();
    if (c < R * T && mine) {{
        let r = r0 + PERIOD * (c / T);
        let t = first + c % T;
        if (r < ROWS && t < pp.count) {{
            let four = parts[c * {group}u + lane - c];
            let two = held(vec4<f32>(four.x + four.z, four.y + four.w, 0.0, 0.0), zero);
            y[t * ROWS + r] = held1(two.x + two.y, zero);
        }}
    }}
}}
"#,
        rows * positions * group,
        group / 16,
        steps(1)
    );
    [POS, DOT4, HELD, &source].concat()
}

/// `q8` in a shape: each input read once for the rows, each weight once for the positions, as many steps of a thread's
/// walk asked for at once as the shape says. The same fused multiply-adds in the same order.
pub fn q8_as(tile: Tile) -> String {
    if let Some(group) = tile.four {
        let row = |i: usize, j: usize| format!("        let b{i}_{j} = line{i} * BLOCKS + k{j} / 8u;\n        let s{i}_{j} = scale(b{i}_{j});\n        let q{i}_{j} = w[(line{i} * BLOCKS * 8u + k{j}) / 4u];\n");
        let input = |t: usize, j: usize| (0..4).map(|e| format!("        let x{t}_{j}_{e} = x[xb[{t}] + k{j} + {e}u];\n")).collect::<String>();
        let add = |i: usize, t: usize, j: usize, e: usize| format!("fma(s{i}_{j}, dot4(vec4<f32>(unpack4xI8(q{i}_{j}[{e}u])), x{t}_{j}_{e}, 0.0), @)");
        return four_words(tile, group, 8, true, "", "    return unpack2x16float(w[ROWS * BLOCKS * 2u + b / 8u][b / 2u % 4u])[b % 2u];\n", &row, &input, &add);
    }
    let walk = tile_walk(
        tile,
        8,
        true,
        "",
        &|i, j| format!("        let b{i}_{j} = line{i} * BLOCKS + k{j} / 8u;\n        let s{i}_{j} = w[ROWS * BLOCKS * 8u + b{i}_{j} / 2u];\n        let q{i}_{j} = w[line{i} * BLOCKS * 8u + k{j}];\n"),
        &|t, j| format!("        let x{t}_{j} = x[xb[{t}] + k{j}];\n"),
        &|i, t, j| format!("fma(unpack2x16float(s{i}_{j})[b{i}_{j} % 2u], dot4(vec4<f32>(unpack4xI8(q{i}_{j})), x{t}_{j}, 0.0), @)"),
    );
    product(&walk, tile.rows, tile.positions)
}

/// `q4` in a shape, its levels made of the codes (a code less 8, exact): the same fused multiply-adds in the same order.
pub fn q4_as(tile: Tile) -> String {
    const LEVEL4: &str = "fn level4(q: u32) -> vec4<f32> {\n    return vec4<f32>(unpack4xU8(q & 0x0f0f0f0fu)) - 8.0;\n}\n";
    if let Some(group) = tile.four {
        // Four words are a block: the low nibbles of word e are weights 4 e on, the high ones 16 + 4 e on.
        let row = |i: usize, j: usize| format!("        let s{i}_{j} = scale(line{i} * BLOCKS + k{j} / 4u);\n        let q{i}_{j} = w[line{i} * BLOCKS + k{j} / 4u];\n");
        let input = |t: usize, j: usize| (0..4).map(|e| format!("        let x{t}_{j}_{e} = x[xb[{t}] + 2u * k{j} + {e}u];\n        let z{t}_{j}_{e} = x[xb[{t}] + 2u * k{j} + {}u];\n", e + 4)).collect::<String>();
        let add = |i: usize, t: usize, j: usize, e: usize| format!("fma(s{i}_{j}, dot4(level4(q{i}_{j}[{e}u] >> 4u), z{t}_{j}_{e}, dot4(level4(q{i}_{j}[{e}u]), x{t}_{j}_{e}, 0.0)), @)");
        return four_words(tile, group, 4, true, LEVEL4, "    return unpack2x16float(w[ROWS * BLOCKS + b / 8u][b / 2u % 4u])[b % 2u];\n", &row, &input, &add);
    }
    let walk = tile_walk(
        tile,
        4,
        true,
        "        let o# = (k# / 4u) * 8u + k# % 4u;\n",
        &|i, j| format!("        let b{i}_{j} = line{i} * BLOCKS + k{j} / 4u;\n        let s{i}_{j} = w[ROWS * words + b{i}_{j} / 2u];\n        let q{i}_{j} = w[line{i} * words + k{j}];\n"),
        &|t, j| format!("        let x{t}_{j} = x[xb[{t}] + o{j}];\n        let z{t}_{j} = x[xb[{t}] + o{j} + 4u];\n"),
        &|i, t, j| format!("fma(unpack2x16float(s{i}_{j})[b{i}_{j} % 2u], dot4(level4(q{i}_{j} >> 4u), z{t}_{j}, dot4(level4(q{i}_{j}), x{t}_{j}, 0.0)), @)"),
    );
    [LEVEL4, &product(&walk, tile.rows, tile.positions)].concat()
}

/// `bf16s` in a shape: the same fused multiply-adds in the same order. PERIOD is 1.
pub fn bf16_as(tile: Tile) -> String {
    const WEIGHTS: &str = "fn bf16x4(two: vec2<u32>) -> vec4<f32> {\n    return vec4<f32>(bitcast<f32>(two.x << 16u), bitcast<f32>(two.x & 0xffff0000u), bitcast<f32>(two.y << 16u), bitcast<f32>(two.y & 0xffff0000u));\n}\n";
    if let Some(group) = tile.four {
        let row = |i: usize, j: usize| format!("        let q{i}_{j}_0 = w[(line{i} * BLOCKS * 8u + k{j}) / 2u];\n        let q{i}_{j}_1 = w[(line{i} * BLOCKS * 8u + k{j}) / 2u + 1u];\n");
        let input = |t: usize, j: usize| (0..4).map(|e| format!("        let x{t}_{j}_{e} = x[xb[{t}] + k{j} + {e}u];\n")).collect::<String>();
        let add = |i: usize, t: usize, j: usize, e: usize| format!("dot4(bf16x4(q{i}_{j}_{}.{}), x{t}_{j}_{e}, @)", e / 2, ["xy", "zw"][e % 2]);
        return four_words(tile, group, 8, false, WEIGHTS, "    return f32(b);\n", &row, &input, &add);
    }
    let walk = tile_walk(
        tile,
        8,
        false,
        "",
        &|i, j| format!("        let q{i}_{j} = vec2<u32>(w[line{i} * BLOCKS * 16u + 2u * k{j}], w[line{i} * BLOCKS * 16u + 2u * k{j} + 1u]);\n"),
        &|t, j| format!("        let x{t}_{j} = x[xb[{t}] + k{j}];\n"),
        &|i, t, j| format!("dot4(bf16x4(q{i}_{j}), x{t}_{j}, @)"),
    );
    [WEIGHTS, &product(&walk, tile.rows, tile.positions)].concat()
}

/// The shared expert's activation (experts.rs `swiglu`) and its down product in one kernel, the product in a shape (Q8_0
/// with `q8`, else Q4_0): the input is made of gate and up where it is read, as that kernel makes it (and held there: the
/// RX 7900 GRE's driver multiplied a code into it before its own last factor), so the activation is not written. Bindings: the product's, with gate and up [position][2 N] in its input's place. Constants and grid:
/// the product's.
pub fn glu_as(q8: bool, tile: Tile) -> String {
    let source = if q8 { q8_as(tile) } else { q4_as(tile) };
    let binding = "@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;   // [position][BLOCKS * 8]\n";
    let source = swap(&source, binding, "@group(0) @binding(2) var<storage, read> gu: array<vec4<f32>>;  // [position][2][BLOCKS * 8]: gate, then up\n\n// SWIGLU's activation, four at a time.\nfn act(i: u32) -> vec4<f32> {\n    let g = gu[i];\n    return held(g / (1.0 + exp(-g)) * gu[i + BLOCKS * 8u], pp.count >> 24u);\n}\n");
    let source = swap(&source, "min(first + t, pp.count - 1u) * BLOCKS * 8u;", "min(first + t, pp.count - 1u) * BLOCKS * 16u;");
    // Each read of the input: `x[xb[T] + PLACE]`.
    let parts: Vec<&str> = source.split(" = x[").collect();
    assert!(parts.len() > 1, "the product reads its input otherwise");
    let rest: String = parts[1..].iter().map(|p| format!(" = act({}", p.replacen("];", ");", 1))).collect();
    [if tile.four.is_some() { "" } else { HELD }, parts[0], &rest].concat()
}

/// A sum that the compiler must make where it is written: `held` is its argument through an OR with a zero it cannot
/// know, so that it neither adds in another order nor folds the product or the sum into the next operation.
const HELD: &str = "
fn held(a: vec4<f32>, zero: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(a) | vec4<u32>(zero));
}

fn held1(a: f32, zero: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(a) | zero);
}
";

/// The two write-backs (mixer.rs `after_moe_at`, `after_mixer_at`) with four of a stream's elements a thread side by
/// side, so a quarter of their threads and of their reads and writes: workgroups of 64 threads for 256. Thread t
/// has lanes 4 t to 4 t + 3 of those, their squares added in their order, and the tree over the 256 lanes is
/// theirs: the halves of 128 to 4 lanes between threads, those of 2 and 1 within the first.
fn write_back(d: usize, bindings: &str, values: &str, guard: Option<&str>) -> Option<String> {
    let order = super::mixer::squares_order(d)?;
    let each = |text: &str| (0..order.len()).map(|e| text.replace('#', &e.to_string()).replace('@', &format!("lane + {}u", 64 * e))).collect::<String>();
    let squares: String = order[1..].iter().map(|e| format!("    sum = fma(v{e}, v{e}, sum);\n")).collect();
    let values = values.lines().map(|line| if line.contains('#') { each(&format!("{line}\n")) } else { format!("{line}\n") }).collect::<String>();
    Some(format!(
        r#"{HELD}
override D: u32;
override EPS: f32;
{}
{bindings}
var<workgroup> wide: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let s = group.x;
    let t = group.y;
    let zero = t >> 16u; // 0
    let at = (t * 4u + s) * (D / 4u);
    let row = t * (D / 4u);
    let streams = s * (D / 4u);
{values}{}    var sum = v{first} * v{first};
{squares}    wide[lane] = sum;
    for (var half = 32u; half > 0u; half >>= 1u) {{
        workgroupBarrier();
        if (lane < half) {{
            wide[lane] += wide[lane + half];
        }}
    }}
    workgroupBarrier();
    let four = wide[0];
    let two = held(vec4<f32>(four.x + four.z, four.y + four.w, 0.0, 0.0), zero);
    let scale = inverseSqrt(held1(two.x + two.y, zero) / f32(D) + EPS);
{}}}
"#,
        guard.unwrap_or(""),
        each("    x[at + @] = v#;\n"),
        each("    n[at + @] = held(v# * scale, zero) * g#;\n"),
        first = order[0]
    ))
}

/// `after_moe_at` with four elements a thread (`write_back`): its bindings, constants and grid.
pub fn after_moe_four(d: usize) -> Option<String> {
    let bindings = r#"@group(0) @binding(0) var<storage, read_write> x: array<vec4<f32>>;   // [position][4][D / 4]
@group(0) @binding(1) var<storage, read> fsh: array<vec4<f32>>;       // [position][D / 4]: the shared expert's output
@group(0) @binding(2) var<storage, read> logits: array<f32>;          // [position][GATE + 1]: the router's
@group(0) @binding(3) var<storage, read> gpu: array<vec4<f32>>;       // [position][D / 4]: the VRAM experts' weighted sum
@group(0) @binding(4) var<storage, read> cpu: array<vec4<f32>>;       // [position][D / 4]: the RAM experts' weighted sum; with FIRST, the embedding
@group(0) @binding(5) var<storage, read> w: array<f32>;               // [position][4]: w'_s
@group(0) @binding(6) var<storage, read> gamma: array<vec4<f32>>;     // [4][D / 4]
@group(0) @binding(7) var<storage, read_write> n: array<vec4<f32>>;   // [position][4][D / 4]
"#;
    let values = r#"    let gate = 1.0 / (1.0 + exp(-logits[t * (GATE + 1u) + GATE]));
    let c# = cpu[row + @];
    let g# = gamma[streams + @];
    var v# = c#;
    if (FIRST == 0u) {
        let ws = w[t * 4u + s];
        let x# = x[at + @];
        let p# = gpu[row + @];
        let f# = fsh[row + @];
        v# = fma(fma(vec4<f32>(gate), f#, p# + c#), vec4<f32>(ws), x#);
    }"#;
    write_back(d, bindings, values, Some("override FIRST: u32;\noverride GATE: u32;   // where the shared expert's gate is among the router's outputs"))
}

/// `after_mixer_at` with four elements a thread (`write_back`): its bindings, constants and grid.
pub fn after_mixer_four(d: usize) -> Option<String> {
    let bindings = r#"@group(0) @binding(0) var<storage, read_write> x: array<vec4<f32>>;   // [position][4][D / 4]
@group(0) @binding(1) var<storage, read> y: array<vec4<f32>>;         // [position][D / 4]: the token mixer's output
@group(0) @binding(2) var<storage, read> w: array<f32>;               // [position][4]: w_s
@group(0) @binding(3) var<storage, read> gamma: array<vec4<f32>>;     // [4][D / 4]
@group(0) @binding(4) var<storage, read_write> n: array<vec4<f32>>;   // [position][4][D / 4]
"#;
    let values = "    let ws = w[t * 4u + s];\n    let x# = x[at + @];\n    let y# = y[row + @];\n    let g# = gamma[streams + @];\n    let v# = fma(y#, vec4<f32>(ws), x#);";
    write_back(d, bindings, values, None)
}

/// `attend_scores` with `own` of a key head's G query heads a thread (it has one): the thread reads a position's key
/// once for them, and their queries from workgroup memory, where a workgroup's threads put them once. With all
/// eight a workgroup takes 64 positions where it took eight. Each score is the same sum by the same text.
/// Dispatch (`attend_scores_groups`, count, KV).
pub fn attend_scores_by(g: usize, own: usize) -> String {
    assert!(attend_scores_fit(g, own), "query heads a thread: a part of {g}");
    let (start, place) = attention::score_parts();
    let heads = |each: &dyn Fn(usize) -> String| (0..own).map(each).collect::<String>();
    const AHEAD: usize = 8;
    let keys: String = (0..AHEAD).map(|e| format!("        let key{e} = key4(kv, at_key, k + {e}u);\n")).collect();
    let adds: String = (0..AHEAD).map(|e| heads(&|h| format!("        acc{h} += dot(qs[(mine + {h}u) * D4 + k + {e}u], key{e});\n"))).collect();
    let source = format!(
        r#"{start}
const G = {g}u;     // query heads a key head serves
const OWN = {own}u;   // of them a thread's
const P = 64u * OWN / G;   // positions a workgroup takes

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [position][HEADS][DIM]
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;       // [position in the context][KV][DIM]
@group(0) @binding(3) var<storage, read> chosen: array<u32>;           // [position][BUDGET]
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;     // [position < SHORT][HEADS][MOST]

var<workgroup> qs: array<vec4<f32>, G * D4>;  // [head of the group][D4]: the position's queries
{place}
// A key's four dims k at position i of the key head from kv on.
fn key4(kv: u32, i: u32, k: u32) -> vec4<f32> {{
    return keys[kv + i * KV * D4 + k];
}}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let i = group.x * P + lane / (G / OWN);
    let mine = lane % (G / OWN) * OWN; // the thread's first head of the group's
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u;
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    if (group.x * P >= n) {{
        return;
    }}
    for (var e = lane; e < G * D4; e += 64u) {{
        qs[e] = q[(at * HEADS + group.z * G) * D4 + e];
    }}
    workgroupBarrier();
    if (i >= n) {{
        return;
    }}
    let kv = group.z * D4;
    let at_key = place(at, i, sparse, blocks);
{}    for (var k = 0u; k < D4; k += {AHEAD}u) {{
{keys}{adds}    }}
{}}}
"#,
        heads(&|h| format!("    var acc{h} = 0.0;\n")),
        heads(&|h| format!("    scores[(at * HEADS + group.z * G + mine + {h}u) * MOST + i] = acc{h} / 16.0;\n"))
    );
    [POS, &source].concat()
}

/// Whether `attend_scores_by` is for `own` of `g` heads a thread: the groups of g / `own` threads fill a workgroup.
pub fn attend_scores_fit(g: usize, own: usize) -> bool {
    g % own == 0 && 64 % (g / own) == 0
}

/// `attend_scores_by`'s workgroups in x for a run's position.
pub fn attend_scores_groups(g: usize, budget: usize, own: usize) -> usize {
    (4 * budget + 3).div_ceil(64 * own / g)
}

/// `attend_class` with everything a thread reads before its values asked for at once, and its first `ahead` values before the
/// scores' maximum is known: ATTEND_CLASS (and `attend_class_by`) reads a class's scores, then its positions, then the first
/// values, each round of loads behind the reductions before it. A thread keeps the scores of its lanes in registers from the
/// maximum to the exponentials' sums. The same sums in the same order, so the same words. Dispatch (4 HEADS, count).
pub fn attend_class_early(budget: usize, ahead: usize) -> String {
    let most = 4 * budget + 3;
    let (slots, class) = (most.div_ceil(64), most.div_ceil(4));
    let places = class.div_ceil(64); // of a class's positions, a thread's
    let (start, place) = attention::score_parts();
    let all = |n: usize, each: &dyn Fn(usize) -> String| (0..n).map(each).collect::<String>();
    // Place e of a thread, if the class has as many: the last few threads have one fewer.
    let mine = |e: usize| if (e + 1) * 64 <= class { "true".to_string() } else { format!("d + {}u < CLASS", 64 * e) };
    let value = |e: usize, from: &str| format!("values[kv + whence[{from}] * KV * D4 + d];\n").replace('@', &e.to_string());
    let source = format!(
        r#"{start}
const CLASS = {class}u;    // positions of a class at most: (4 BUDGET + 3) / 4, rounded up

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> values: array<vec4<f32>>;     // [position in the context][KV][DIM]
@group(0) @binding(2) var<storage, read> chosen: array<u32>;           // [position][BUDGET]: the blocks IDX_SELECT chose, in order
@group(0) @binding(3) var<storage, read> scores: array<f32>;           // [position < SHORT][HEADS][MOST]: ATT_SCORES's
@group(0) @binding(4) var<storage, read_write> parts: array<vec4<f32>>; // [position < SHORT][HEADS][4 classes][D4]
@group(0) @binding(5) var<storage, read_write> sums: array<f32>;       // [position < SHORT][HEADS]: the exponentials' sum

var<workgroup> red: array<f32, 256>;        // the maxima, then the 256 lanes' sums
var<workgroup> numer: array<f32, CLASS>;    // the class's numerators
var<workgroup> whence: array<u32, CLASS>;   // their places in the context
{place}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) d: u32) {{
    let head = group.x / 4u;
    let r = group.x % 4u;
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u; // complete blocks the position sees
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let sb = (at * HEADS + head) * MOST;
    let kv = (head / (HEADS / KV)) * D4; // the head's key and value at position 0
    let count = (n + 3u - r) / 4u; // the class's positions
    // The scores of the thread's lanes, those of its places in the class, and those places, all asked for at once.
{}{}{}{}    workgroupBarrier();
    // The first values, before their numerators are known; past the class's last, the last again, unused.
{}    var top = -3.0e38;
{}    red[d] = top;
    for (var half = 32u; half > 0u; half >>= 1u) {{
        workgroupBarrier();
        if (d < half) {{
            red[d] = max(red[d], red[d + half]);
        }}
    }}
    workgroupBarrier();
    top = red[0];
    workgroupBarrier(); // all have read red[0] before it is written again
    // Each of the 256 lanes' sums of exponentials, as ATTEND_CLASS makes them.
    var sum0 = 0.0;
    var sum1 = 0.0;
    var sum2 = 0.0;
    var sum3 = 0.0;
{}    red[d] = sum0;
    red[d + 64u] = sum1;
    red[d + 128u] = sum2;
    red[d + 192u] = sum3;
    for (var half = 128u; half > 0u; half >>= 1u) {{
        workgroupBarrier();
        if (d < half) {{
            red[d] = red[d] + red[d + half];
        }}
        if (d + 64u < half) {{
            red[d + 64u] = red[d + 64u] + red[d + 64u + half];
        }}
    }}
    workgroupBarrier();
    if (r == 0u && d == 0u) {{
        sums[at * HEADS + head] = red[0];
    }}
{}    workgroupBarrier();
    var acc = vec4<f32>(0.0);
    var k = 0u;
    if (count >= {ahead}u) {{
{}        k = {ahead}u;
    }}
    for (; k + {ahead}u <= count; k += {ahead}u) {{
{}{}    }}
    for (; k < count; k++) {{
        acc += numer[k] * values[kv + whence[k] * KV * D4 + d];
    }}
    parts[((at * HEADS + head) * 4u + r) * D4 + d] = acc;
}}
"#,
        all(slots, &|j| format!("    let s{j} = scores[sb + min(d + {}u, n - 1u)];\n", 64 * j)),
        all(places, &|e| format!("    let t{e} = scores[sb + min(r + 4u * (d + {}u), n - 1u)];\n", 64 * e)),
        all(places, &|e| format!("    let w{e} = place(at, min(r + 4u * (d + {}u), n - 1u), sparse, blocks);\n", 64 * e)),
        all(places, &|e| format!("    if ({}) {{\n        whence[d + {}u] = w{e};\n    }}\n", mine(e), 64 * e)),
        all(ahead, &|e| format!("    let early{e} = {}", value(e, "min(@u, max(count, 1u) - 1u)"))),
        all(slots, &|j| format!("    top = max(top, select(-3.0e38, s{j}, d + {}u < n));\n", 64 * j)),
        all(slots, &|j| format!("    if (d + {}u < n) {{\n        sum{} += exp(s{j} - top);\n    }}\n", 64 * j, j % 4)),
        all(places, &|e| format!("    if ({} && r + 4u * (d + {}u) < n) {{\n        numer[d + {}u] = exp(t{e} - top);\n    }}\n", mine(e), 64 * e, 64 * e)),
        all(ahead, &|e| format!("        acc += numer[{e}u] * early{e};\n")),
        all(ahead, &|e| format!("        let v{e} = {}", value(e, "k + @u"))),
        all(ahead, &|e| format!("        acc += numer[k + {e}u] * v{e};\n"))
    );
    [POS, &source].concat()
}

/// `attend_class` with `own` of a key head's query heads a workgroup (it has one), so that a thread's read of a value
/// serves them all, `ahead` values asked for at once; the scores are read again where ATTEND_CLASS keeps them in
/// workgroup memory. Each head's maximum, sums and values are added as ATTEND_CLASS adds them, by the same
/// text. Dispatch (4 HEADS / `own`, count).
pub fn attend_class_by(budget: usize, ahead: usize, own: usize) -> String {
    let most = 4 * budget + 3;
    let class = most.div_ceil(4);
    let (start, place) = attention::score_parts();
    let heads = |each: &dyn Fn(usize) -> String| (0..own).map(each).collect::<String>();
    let loads: String = (0..ahead).map(|e| format!("        let v{e} = values[kv + whence[k + {e}u] * KV * D4 + d];\n")).collect();
    let adds: String = (0..ahead).map(|e| heads(&|h| format!("        acc{h} += numer[{}u + k + {e}u] * v{e};\n", h * class))).collect();
    let source = format!(
        r#"{start}
const OWN = {own}u;       // query heads a workgroup takes
const SLOTS = {}u;     // scores a thread holds of a head: (4 BUDGET + 3) / 64, rounded up
const CLASS = {class}u;    // positions of a class at most: (4 BUDGET + 3) / 4, rounded up

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> values: array<vec4<f32>>;     // [position in the context][KV][DIM]
@group(0) @binding(2) var<storage, read> chosen: array<u32>;           // [position][BUDGET]: the blocks IDX_SELECT chose, in order
@group(0) @binding(3) var<storage, read> scores: array<f32>;           // [position < SHORT][HEADS][MOST]: ATT_SCORES's
@group(0) @binding(4) var<storage, read_write> parts: array<vec4<f32>>; // [position < SHORT][HEADS][4 classes][D4]
@group(0) @binding(5) var<storage, read_write> sums: array<f32>;       // [position < SHORT][HEADS]: the exponentials' sum

var<workgroup> red: array<f32, OWN * 256u>;        // [head]: the maxima, then the 256 lanes' sums
var<workgroup> numer: array<f32, OWN * CLASS>;     // [head]: the class's numerators
var<workgroup> whence: array<u32, CLASS>;          // their places in the context
{place}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) d: u32) {{
    let head = group.x / 4u * OWN; // the first of the workgroup's
    let r = group.x % 4u;
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u; // complete blocks the position sees
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let kv = (head / (HEADS / KV)) * D4; // the heads' key and value at position 0
{}    for (var j = 0u; j < SLOTS; j++) {{
        let i = d + 64u * j;
{}    }}
{}    for (var half = 32u; half > 0u; half >>= 1u) {{
        workgroupBarrier();
        if (d < half) {{
{}        }}
    }}
    workgroupBarrier();
{}    workgroupBarrier(); // all have read the maxima before they are written again
    // Each of the 256 lanes' sums of exponentials, as ATTEND_CLASS makes them.
{}    for (var half = 128u; half > 0u; half >>= 1u) {{
        workgroupBarrier();
        if (d < half) {{
{}        }}
        if (d + 64u < half) {{
{}        }}
    }}
    workgroupBarrier();
    if (r == 0u && d < OWN) {{
        sums[at * HEADS + head + d] = red[d * 256u];
    }}
    for (var k = d; k < CLASS; k += 64u) {{
        let g = r + 4u * k;
        if (g < n) {{
{}            whence[k] = place(at, g, sparse, blocks);
        }}
    }}
    workgroupBarrier();
    let count = (n + 3u - r) / 4u;
{}    var k = 0u;
    for (; k + {ahead}u <= count; k += {ahead}u) {{
{loads}{adds}    }}
    for (; k < count; k++) {{
        let v = values[kv + whence[k] * KV * D4 + d];
{}    }}
{}}}
"#,
        most.div_ceil(64),
        heads(&|h| format!("    let sb{h} = (at * HEADS + head + {h}u) * MOST;\n    var top{h} = -3.0e38;\n")),
        heads(&|h| format!("        top{h} = max(top{h}, select(-3.0e38, scores[sb{h} + min(i, n - 1u)], i < n));\n")),
        heads(&|h| format!("    red[{}u + d] = top{h};\n", h * 256)),
        heads(&|h| format!("            red[{0}u + d] = max(red[{0}u + d], red[{0}u + d + half]);\n", h * 256)),
        heads(&|h| format!("    top{h} = red[{}u];\n", h * 256)),
        heads(&|h| {
            let sum = |m: usize| format!("            sum{m} += exp(scores[sb{h} + i + {}u] - top{h});\n", 64 * m);
            format!("    {{\n        var sum0 = 0.0;\n        var sum1 = 0.0;\n        var sum2 = 0.0;\n        var sum3 = 0.0;\n        for (var i = d; i < n; i += 256u) {{\n{}            if (i + 64u < n) {{\n    {}            }}\n            if (i + 128u < n) {{\n    {}            }}\n            if (i + 192u < n) {{\n    {}            }}\n        }}\n        red[{at}u + d] = sum0;\n        red[{at}u + d + 64u] = sum1;\n        red[{at}u + d + 128u] = sum2;\n        red[{at}u + d + 192u] = sum3;\n    }}\n", sum(0), sum(1), sum(2), sum(3), at = h * 256)
        }),
        heads(&|h| format!("            red[{0}u + d] = red[{0}u + d] + red[{0}u + d + half];\n", h * 256)),
        heads(&|h| format!("            red[{0}u + d + 64u] = red[{0}u + d + 64u] + red[{0}u + d + 64u + half];\n", h * 256)),
        heads(&|h| format!("            numer[{}u + k] = exp(scores[sb{h} + g] - top{h});\n", h * class)),
        heads(&|h| format!("    var acc{h} = vec4<f32>(0.0);\n")),
        heads(&|h| format!("        acc{h} += numer[{}u + k] * v;\n", h * class)),
        heads(&|h| format!("    parts[((at * HEADS + head + {h}u) * 4u + r) * D4 + d] = acc{h};\n"))
    );
    [POS, &source].concat()
}
