//! The K-quant experts' kernels, and a step's dense product, that read each input once for several
//! rows: kquant_kernels' sums of the same terms in the same order, so the same bits.
//!
//! In kquant_kernels' kernels every row's threads read the row's input themselves, thread k the 128
//! bytes its unit of 32 weights multiplies: from a thread to the next a stride of a cache line, read
//! anew for every row. On an RTX 3070 Laptop GPU the times of `kbench kqstep`'s shapes
//! (results/kernels-kq.md, "On an NVIDIA card") are those reads' more than anything else's: they fit a
//! line a cycle for every eight threads, 64 of IQ4_XS's 88 us for a layer's gate and up. Here a
//! thread takes `Wide::rows` rows at once and keeps each vec4 of input for all of them.
//!
//! A row's 32 sums (kquant_kernels' module documentation) become one in one of three ways (`Sums`),
//! each adding the same pairs: in workgroup memory, a barrier a level; gathered by one thread after
//! one barrier; or passed between a subgroup's threads, with no workgroup memory.

use crate::kernels::ROUTED;
use crate::kquant_many::{self as km, Many};
use crate::kquant_kernels as kk;
use crate::kquants::Kq;

/// How a row's 32 sums become its total, by halves (j and j + 16, then 8, 4, 2 and 1 on).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sums {
    /// In workgroup memory, a barrier a level, as kquant_kernels' kernels do.
    Halved,
    /// All 32 put into workgroup memory, then added up by one thread a row.
    Gathered,
    /// Passed between the threads of a subgroup (`Gpu::wave`).
    Passed,
}

/// How a kernel lays its work on its threads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Wide {
    /// Threads a row, 1 to 32, a power of two: thread k holds the row's sums k, k + threads, ...
    pub threads: usize,
    /// Rows a thread takes, each of its inputs read once for all: of gate and as many of up; of down; of a dense matrix.
    pub rows: usize,
    /// Threads a workgroup.
    pub group: usize,
    pub sums: Sums,
    /// IQ4_XS's levels kept by the threads of a subgroup, one each, and asked of them by code; else in workgroup memory.
    pub kept: bool,
}

impl std::str::FromStr for Wide {
    type Err = String;
    /// "32x4": 32 threads a row, 4 rows a thread; then, each optional, "g128" the threads a workgroup
    /// (64), "/gather" or "/pass" (`Sums`), "/kept" (`Wide::kept`).
    fn from_str(s: &str) -> Result<Wide, String> {
        let bad = || format!("{s}: a shape is THREADSxROWS, with gGROUP, /gather, /pass and /kept behind it");
        let mut parts = s.split('/');
        let (threads, rest) = parts.next().and_then(|p| p.split_once('x')).ok_or_else(bad)?;
        let (rows, group) = rest.split_once('g').unwrap_or((rest, "64"));
        let mut wide = Wide { threads: threads.parse().map_err(|_| bad())?, rows: rows.parse().map_err(|_| bad())?, group: group.parse().map_err(|_| bad())?, sums: Sums::Halved, kept: false };
        for part in parts {
            match part {
                "gather" => wide.sums = Sums::Gathered,
                "pass" => wide.sums = Sums::Passed,
                "kept" => wide.kept = true,
                _ => return Err(bad()),
            }
        }
        match wide.threads.is_power_of_two() && wide.threads <= 32 && (1..=wide.threads).contains(&wide.rows) && wide.group % 32 == 0 && wide.group > 0 {
            true => Ok(wide),
            false => Err(bad()),
        }
    }
}

impl std::fmt::Display for Wide {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}x{}", self.threads, self.rows)?;
        if self.group != 64 {
            write!(f, "g{}", self.group)?;
        }
        f.write_str(match self.sums {
            Sums::Halved => "",
            Sums::Gathered => "/gather",
            Sums::Passed => "/pass",
        })?;
        f.write_str(if self.kept { "/kept" } else { "" })
    }
}

impl Wide {
    /// Whether it needs a subgroup's operations.
    pub fn passes(&self) -> bool {
        self.sums == Sums::Passed || self.kept
    }

    /// Sums a thread holds of a row.
    fn own(&self) -> usize {
        32 / self.threads
    }

    /// Groups of `threads` threads a workgroup.
    fn groups(&self) -> usize {
        self.group / self.threads
    }

    /// Rows of gate and of up a workgroup of `experts_in` takes, and of a dense matrix one of `product`.
    pub fn rows_a_group(&self) -> usize {
        self.groups() * self.rows
    }
}

/// The VRAM experts' kernels' shapes of a load (a value of the loaded model, crate::tune::Set), by packing: gate and up's
/// (`in`) and down's (`out`); None as kquant_kernels builds them. Written as a list by commas: `in=SHAPE` for gate and up
/// of every packing, `in:KIND=SHAPE` of one (KIND: q4k, q5k, q6k, iq4xs), `out=SHAPE` and `out:KIND=SHAPE` likewise for
/// down, `built` in a SHAPE's place for the kernel as built, and `fewer` for kquant_kernels' kernels with fewer threads
/// a row (`kquant_kernels::fewer_threads`). KEYHOLE_KQ_SHAPE takes that list, or as before two shapes, gate and up's and
/// down's, for every packing ("32x2+16x4"), 0 (as built) or 1 (`fewer`). Every shape gives the same bits.
///
/// Measured with kbench kqwide on unsloth's UD files of Qwen4-35B-A3B, us a layer's 8 picks of one position and of eight,
/// the median of 7 and 9 rounds in alternation:
/// - an RTX 3090, gate and up in IQ4_XS: 42.2 and 332 as built, 27.0 and 170 with fewer threads a row, 18.4 and 100 in
///   32x4/gather; down in Q4_K: 23.2 and 136, 16.5 and 98.7, 12.0 and 64.4 in 16x2. Its threads otherwise fetch the input
///   128 bytes apart, which that card does at an eighth of its rate. With its subgroup operations gate and up take 18.0
///   and 97.0 (32x4/pass/kept), too little more to ask a driver for them.
/// - an RX 7900 GRE, gate and up as built and in 32x1g32: IQ4_XS 29.1 and 159 for 21.0 and 148, Q5_K 25.8 and 240 for 26.0
///   and 194; but Q4_K 21.6 and 152 for 22.3 and 160, and Q6_K 29.2 and 223 for 30.1 and 219, which stay as built. Down in
///   16x2: Q4_K 13.2 and 77.2 for 12.1 and 75.7, Q5_K 14.8 and 91.4 for 13.9 and 90.9, Q6_K 17.0 and 107 for 16.4 and 108.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Asked {
    /// (the packing, None for every one; down; the shape, None as built), the later before the earlier.
    shapes: Vec<(Option<Kq>, bool, Option<Wide>)>,
    /// kquant_kernels' kernels with fewer threads a row where no shape is named.
    pub fewer: bool,
}

/// A packing by its word in the list.
fn kind_named(word: &str) -> Option<Kq> {
    crate::kquant_reads::kind_named(word)
}

impl std::str::FromStr for Asked {
    type Err = String;
    fn from_str(s: &str) -> Result<Asked, String> {
        let mut asked = Asked::default();
        match s {
            "" | "0" => return Ok(asked),
            "1" => return Ok(Asked { fewer: true, ..asked }),
            two if two.contains('+') && !two.contains('=') => {
                let (gate_up, down) = two.split_once('+').expect("a +");
                return Ok(Asked { shapes: vec![(None, false, Some(gate_up.parse()?)), (None, true, Some(down.parse()?))], fewer: false });
            }
            _ => {}
        }
        for one in s.split(',').filter(|one| !one.is_empty()) {
            if one == "fewer" {
                asked.fewer = true;
                continue;
            }
            let bad = || format!("{one}: in=SHAPE, in:KIND=SHAPE, out=SHAPE, out:KIND=SHAPE (KIND q4k, q5k, q6k or iq4xs; SHAPE built for as built) or fewer");
            let (what, shape) = one.split_once('=').ok_or_else(bad)?;
            let (part, kind) = what.split_once(':').map_or((what, None), |(part, kind)| (part, Some(kind)));
            let down = match part {
                "in" => false,
                "out" => true,
                _ => return Err(bad()),
            };
            let kind = kind.map(|k| kind_named(k).ok_or_else(bad)).transpose()?;
            let shape = if shape == "built" { None } else { Some(shape.parse::<Wide>()?) };
            asked.shapes.retain(|a| (a.0, a.1) != (kind, down));
            asked.shapes.push((kind, down, shape));
        }
        Ok(asked)
    }
}

impl std::fmt::Display for Asked {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.entries().join(","))
    }
}

impl Asked {
    /// The shape of the kernel for gate and up, or with `down` for down, in the packing `kq`; None as built.
    pub fn of(&self, kq: Kq, down: bool) -> Option<Wide> {
        let find = |kind: Option<Kq>| self.shapes.iter().rev().find(|a| a.0 == kind && a.1 == down).map(|a| a.2);
        find(Some(kq)).or_else(|| find(None)).flatten()
    }

    /// These shapes with the entries of `over` in the place of their own of the same part and packing, and `over`'s
    /// `fewer` too: a tune's entries over a card's own (crate::tune).
    pub fn merged(&self, over: &Asked) -> Asked {
        let mut shapes = self.shapes.clone();
        for o in &over.shapes {
            shapes.retain(|a| (a.0, a.1) != (o.0, o.1));
            shapes.push(*o);
        }
        Asked { shapes, fewer: self.fewer || over.fewer }
    }

    /// Each entry as written, one for each.
    pub fn entries(&self) -> Vec<String> {
        let shapes = self.shapes.iter().map(|(kind, down, shape)| format!("{}{}={}", if *down { "out" } else { "in" }, kind.map_or(String::new(), |k| format!(":{}", crate::kquant_reads::name_of(k))), shape.map_or("built".to_string(), |w| w.to_string())));
        shapes.chain(self.fewer.then(|| "fewer".to_string())).collect()
    }

    /// Whether it names nothing: every kernel as built.
    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty() && !self.fewer
    }

    /// Whether a shape it names needs a subgroup's operations.
    pub fn passes(&self) -> bool {
        self.shapes.iter().any(|a| a.2.is_some_and(|w| w.passes()))
    }
}

/// A card's own shapes, by its maker (the measurements above): gate and up of IQ4_XS and Q5_K in 32x1g32 on AMD's cards,
/// of every packing in 32x4/gather on NVIDIA's; down in 16x2 on both.
pub fn of_card(vendor: u32) -> &'static str {
    match vendor {
        0x1002 => "in:iq4xs=32x1g32,in:q5k=32x1g32,out=16x2",
        0x10DE => "in=32x4/gather,out=16x2",
        _ => "",
    }
}

/// The steps of a thread's walk over a row of `units` units: which of its sums, and the unit's place from k.
fn steps(units: usize, threads: usize) -> Vec<(usize, usize)> {
    kk::partials(units, threads).iter().enumerate().flat_map(|(s, offs)| offs.iter().map(move |&off| (s, off))).collect()
}

/// The walk of `rows` rows that share their input, whose sums are `{name}{row}_{sum}`, declared before:
/// `unit(row, place)` reads a row's unit at that place from k, `xb` is where the input starts. Two
/// steps' units are asked for before the first is used; each step's 8 vec4 of input once for all rows.
fn walk(name: &str, steps: &[(usize, usize)], rows: usize, xb: &str, unit: impl Fn(usize, usize) -> String) -> String {
    let mut text = String::new();
    for two in steps.chunks(2) {
        text += "    {\n";
        for (i, &(_, off)) in two.iter().enumerate() {
            (0..rows).for_each(|r| text += &format!("        let n{i}_{r} = {};\n", unit(r, off)));
        }
        for (i, &(s, off)) in two.iter().enumerate() {
            (0..8).for_each(|v| text += &format!("        let x{i}_{v} = src[{xb} + place(k + {off}u, {v}u)];\n"));
            for v in 0..8 {
                (0..rows).for_each(|r| text += &format!("        {name}{r}_{s} = dot4(weights(n{i}_{r}, {v}u), x{i}_{v}, {name}{r}_{s});\n"));
            }
        }
        text += "    }\n";
    }
    text
}

/// The declarations of `rows` rows' sums of `name`, which start at 0.0 as `ZERO` has it. Started at a
/// 0.0 the compiler knows, a sum's first fused multiply-add is a product to it, whose three factors
/// (a unit's factor, a code, an input) the RX 7900 GRE's driver grouped another way for every row but
/// the first that shares the input: other bits in 4 to 9 of a hundred rows.
fn zeroes(name: &str, rows: usize, own: usize) -> String {
    (0..rows).flat_map(|r| (0..own).map(move |s| (r, s))).map(|(r, s)| format!("    var {name}{r}_{s} = none;\n")).collect()
}

/// `zero` and `none`, 0 and 0.0 from a word that is read, so that the compiler cannot know them.
fn zero(word: &str) -> String {
    format!("    let zero = {word} >> 24u; // 0\n    let none = bitcast<f32>(zero);\n")
}

/// Sums made where they are written: `held` is its argument, and `add` a + b, through an OR with 0,
/// which the compiler cannot know. So it neither folds an add into the fused multiply-add that made
/// one of its terms nor adds in another order.
const ADD: &str = r#"
fn held(a: f32, zero: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(a) | zero);
}

fn add(a: f32, b: f32, zero: u32) -> f32 {
    return held(a + b, zero);
}
"#;

/// The sums of a row of `units` units from `leaf(j)`, added by halves in one expression: those of j,
/// j + d, j + 2d, ... None where the row has no such unit (its sum is 0.0, which adds nothing).
fn tree(j: usize, d: usize, units: usize, leaf: &dyn Fn(usize) -> String) -> Option<String> {
    if d == 32 {
        return (j < units).then(|| leaf(j));
    }
    match (tree(j, 2 * d, units, leaf), tree(j + d, 2 * d, units, leaf)) {
        (Some(a), Some(b)) => Some(format!("add({a}, {b}, zero)")),
        (a, b) => a.or(b),
    }
}

/// `rows` rows' sums (`name(row)` their variables) halved in `parts`: row r's sum s of every thread at
/// `parts[(r * own + s) * group + lane]`. A row's total is then at `parts[r * own * group + g * threads]`.
fn halved(w: &Wide, rows: &[String]) -> String {
    let (own, group) = (w.own(), w.group);
    let mut text = String::new();
    for (r, name) in rows.iter().enumerate() {
        (0..own).for_each(|s| text += &format!("    parts[{}u + lane] = {name}_{s};\n", (r * own + s) * group));
    }
    for half in [16usize, 8, 4, 2, 1] {
        text += "    workgroupBarrier();\n";
        match half >= w.threads {
            true => {
                for r in 0..rows.len() {
                    for s in 0..half / w.threads {
                        let at = (r * own + s) * group;
                        text += &format!("    parts[{at}u + lane] += parts[{}u + lane];\n", at + half / w.threads * group);
                    }
                }
            }
            false => {
                text += &format!("    if (k < {half}u) {{\n");
                (0..rows.len()).for_each(|r| text += &format!("        parts[{}u + lane] += parts[{}u + lane];\n", r * own * group, r * own * group + half));
                text += "    }\n";
            }
        }
    }
    text + "    workgroupBarrier();\n"
}

/// The same totals by passing: after it every thread of a row's has the row's total in `{name}_0`.
fn passed(w: &Wide, rows: &[String], units: usize) -> String {
    let mut text: String = rows.iter().flat_map(|name| (0..w.own()).map(move |s| format!("    {name}_{s} = held({name}_{s}, zero);\n"))).collect();
    for half in [16usize, 8, 4, 2, 1] {
        for name in rows {
            match half >= w.threads {
                // Both are the thread's own; a sum past the row's units is 0.0.
                true => (0..half / w.threads).filter(|s| (s + half / w.threads) * w.threads < units).for_each(|s| text += &format!("    {name}_{s} = add({name}_{s}, {name}_{}, zero);\n", s + half / w.threads)),
                false if half < units => text += &format!("    {name}_0 = add({name}_0, subgroupShuffle({name}_0, sid ^ {half}u), zero);\n"),
                false => {}
            }
        }
    }
    text
}

/// What every kernel here begins with: the threads' places, and where a subgroup's threads pass values
/// the place of each in it. `kept`: the thread's own level, and `level`, which asks another for its.
fn places(w: &Wide) -> [String; 2] {
    let builtin = if w.passes() { ", @builtin(subgroup_invocation_id) sid: u32" } else { "" };
    let kept = if w.kept { "    own_level = LEVELS[sid & 15u];\n    first_thread = sid & 0xffffffe0u;\n" } else { "" };
    [builtin.to_string(), format!("    let g = lane / {}u;\n    let k = lane % {}u;\n{kept}", w.threads, w.threads)]
}

/// The kernel's text behind its decode step: IQ4_XS's levels in workgroup memory, or with `kept` asked
/// of the subgroup's threads.
fn decoded(kq: Kq, w: &Wide, text: &str) -> String {
    if !w.kept || kq != Kq::Iq4xs {
        return kk::with_decode(kq, &text.replace("    own_level = LEVELS[sid & 15u];\n    first_thread = sid & 0xffffffe0u;\n", ""));
    }
    let text = kk::with_constant_levels(kq, text);
    let uses = "vec4<f32>(LEVELS[c & 15u], LEVELS[(c >> 8u) & 15u], LEVELS[(c >> 16u) & 15u], LEVELS[c >> 24u])";
    assert_eq!(text.matches(uses).count(), 1, "IQ4_XS's decode no longer looks its levels up so");
    let text = text.replace(uses, "vec4<f32>(level(c & 15u), level((c >> 8u) & 15u), level((c >> 16u) & 15u), level(c >> 24u))");
    format!("{text}\nvar<private> own_level: f32;\nvar<private> first_thread: u32; // of the 32 of a subgroup the thread is among\nfn level(code: u32) -> f32 {{\n    return subgroupShuffle(own_level, first_thread | code);\n}}\n")
}

/// Gate, up and their activation for a run of positions, gate and up in `kq` of rows of `cols`:
/// kquant_kernels::experts_in's bindings, constants and bits. `together`: its workgroups named (pick,
/// position, rows), else (rows, pick, position). Dispatch with ff / `Wide::rows_a_group` for the rows.
pub fn experts_in(kq: Kq, cols: usize, w: Wide, together: bool) -> String {
    let (q, own, units) = (w.rows, w.own(), cols / 32);
    let all: Vec<String> = (0..2 * q).map(|a| format!("p{a}")).collect(); // gate's rows, then up's
    let sums = zeroes("p", 2 * q, own) + &walk("p", &steps(units, w.threads), 2 * q, "xb", |a, off| format!("unit(m + {}u * GATE, FF, COLS / 256u, row + {}u, k + {off}u)", a / q, a % q));
    let write = "act[(at * 12u + j) * FF + row + k] = gate / (1.0 + exp(-gate)) * up;";
    let [builtin, places] = places(&w);
    let grid = match together {
        true => "    let at = group.y;\n    let j = group.x;\n    let first = group.z * R;\n",
        false => "    let at = group.z;\n    let j = group.y;\n    let first = group.x * R;\n",
    };
    let (memory, totals) = match w.sums {
        Sums::Halved => (format!("var<workgroup> parts: array<f32, {}>;\n", 2 * q * own * w.group), halved(&w, &all) + &format!("    if (k < {q}u) {{\n        let gate = parts[k * {}u + lane - k];\n        let up = parts[({q}u + k) * {}u + lane - k];\n        {write}\n    }}\n", own * w.group, own * w.group)),
        Sums::Gathered => {
            let leaf = |j: usize| format!("parts[(a * {own}u + {}u) * {}u + thread + {}u]", j / w.threads, w.group, j % w.threads);
            let stores: String = all.iter().enumerate().flat_map(|(a, name)| (0..own).map(move |s| format!("    parts[{}u + lane] = {name}_{s};\n", (a * own + s) * w.group))).collect();
            let total = format!("fn total(a: u32, thread: u32, zero: u32) -> f32 {{\n    return {};\n}}\n", tree(0, 1, units, &leaf).expect("a row of weights"));
            (format!("var<workgroup> parts: array<f32, {}>;\n{total}", 2 * q * own * w.group), stores + &format!("    workgroupBarrier();\n    if (k < {q}u) {{\n        let gate = total(k, lane - k, zero);\n        let up = total({q}u + k, lane - k, zero);\n        {write}\n    }}\n"))
        }
        Sums::Passed => {
            let picks: String = (1..q).map(|r| format!("        if (k == {r}u) {{\n            gate = p{r}_0;\n            up = p{}_0;\n        }}\n", q + r)).collect();
            (String::new(), passed(&w, &all, units) + &format!("    if (k < {q}u) {{\n        var gate = p0_0;\n        var up = p{q}_0;\n{picks}        {write}\n    }}\n"))
        }
    };
    let text = format!(
        r#"
override COLS: u32;
override FF: u32;
override GATE: u32;
override EXPERT: u32;
const R = {}u; // rows of gate and of up a workgroup

@group(0) @binding(0) var<storage, read> routeds: array<Routed>;  // [position]: its experts in VRAM
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;     // the layer's experts in VRAM
@group(0) @binding(2) var<storage, read> src: array<vec4<f32>>;   // [position][COLS / 4]
@group(0) @binding(3) var<storage, read_write> act: array<f32>;   // [position][12][FF]

{memory}
@compute @workgroup_size({})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{builtin}) {{
{grid}    let n = routeds[at].n;
    let m = routeds[at].slot[j / 4u][j % 4u] * EXPERT; // asked for beside the count of picks
    if (j >= n) {{
        return;
    }}
{places}    let row = first + g * {q}u;
    let xb = at * (COLS / 4u);
{}    // the levels
{sums}{totals}}}
"#,
        w.rows_a_group(),
        w.group,
        zero("n")
    );
    decoded(kq, &w, &[ROUTED, ADD, &text].concat())
}

/// Down and the weighted sum for a run of positions, down in `kq` of rows of `ff`:
/// kquant_kernels::experts_out's bindings, constants and bits. A workgroup takes `Wide::rows` rows of
/// down for every pick of one position; its groups of threads take picks g, g + groups, ... (up to 12).
/// Dispatch (cols / `Wide::rows`, count).
pub fn experts_out(kq: Kq, ff: usize, w: Wide) -> String {
    let (q, own, groups, units) = (w.rows, w.own(), w.groups(), ff / 32);
    let turns = 12usize.div_ceil(groups);
    let all: Vec<String> = (0..turns).flat_map(|i| (0..q).map(move |r| format!("p{i}_{r}"))).collect();
    let mut sums = String::new();
    for i in 0..turns {
        sums += &format!("    let j{i} = g + {}u;\n    var m{i} = 0u;\n    if (j{i} < n) {{\n        m{i} = routeds[at].slot[j{i} / 4u][j{i} % 4u] * EXPERT + 2u * GATE;\n    }}\n", groups * i);
    }
    for i in 0..turns {
        sums += &zeroes(&format!("p{i}_"), q, own);
        sums += &format!("    if (j{i} < n) {{\n    let xb = (at * 12u + j{i}) * (FF / 4u);\n");
        sums += &walk(&format!("p{i}_"), &steps(units, w.threads), q, "xb", |r, off| format!("unit(m{i}, COLS, FF / 256u, first + {r}u, k + {off}u)"));
        sums += "    }\n";
    }
    let weigh = |total: &str| format!("    if (lane < {q}u) {{\n        var sum = 0.0;\n        for (var j = 0u; j < n; j++) {{\n            sum = fma(routeds[at].weight[j / 4u][j % 4u], {total}, sum);\n        }}\n        mix[at * COLS + first + lane] = sum;\n    }}\n");
    let [builtin, places] = places(&w);
    let memory = |words: usize| format!("var<workgroup> parts: array<f32, {words}>;\n");
    let (memory, totals) = match w.sums {
        Sums::Halved => (memory(all.len() * own * w.group), halved(&w, &all) + &weigh(&format!("parts[(j / {groups}u * {q}u + lane) * {}u + j % {groups}u * {}u]", own * w.group, w.threads))),
        Sums::Gathered => {
            let leaf = |j: usize| format!("parts[(a * {own}u + {}u) * {}u + thread + {}u]", j / w.threads, w.group, j % w.threads);
            let used = |s: &usize| s * w.threads < units; // the sums past the row's units are 0.0, and no one reads them
            let stores: String = all.iter().enumerate().flat_map(|(a, name)| (0..own).filter(used).map(move |s| format!("    parts[{}u + lane] = {name}_{s};\n", (a * own + s) * w.group))).collect();
            let total = format!("fn total(a: u32, thread: u32, zero: u32) -> f32 {{\n    return {};\n}}\n", tree(0, 1, units, &leaf).expect("a row of weights"));
            (memory(all.len() * own * w.group) + &total, stores + "    workgroupBarrier();\n" + &weigh(&format!("total(j / {groups}u * {q}u + lane, j % {groups}u * {}u, zero)", w.threads)))
        }
        Sums::Passed => {
            let stores: String = all.iter().enumerate().map(|(a, name)| format!("        parts[{}u + g] = {name}_0;\n", a * groups)).collect();
            (memory(all.len() * groups), passed(&w, &all, units) + &format!("    if (k == 0u) {{\n{stores}    }}\n    workgroupBarrier();\n") + &weigh(&format!("parts[(j / {groups}u * {q}u + lane) * {groups}u + j % {groups}u]")))
        }
    };
    let text = format!(
        r#"
override COLS: u32;
override FF: u32;
override GATE: u32;
override EXPERT: u32;

@group(0) @binding(0) var<storage, read> routeds: array<Routed>;  // [position]
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> src: array<vec4<f32>>;   // act [position][12][FF / 4]
@group(0) @binding(3) var<storage, read_write> mix: array<f32>;   // [position][COLS]

{memory}
@compute @workgroup_size({})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{builtin}) {{
    let at = group.y;
    let first = group.x * {q}u;
    let n = routeds[at].n;
{places}{}    // the levels
{sums}{totals}}}
"#,
        w.group,
        zero("n")
    );
    decoded(kq, &w, &[ROUTED, ADD, &text].concat())
}

/// A dense product's shape for a step or a short run: `Wide`, whose rows here share the input of
/// `positions` positions too, each unit of a row decoded once for all of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Dense {
    pub wide: Wide,
    /// Positions a workgroup takes.
    pub positions: usize,
    /// The positions' inputs read once a workgroup into its memory, each thread taking its own from there: from a
    /// thread to the next an input is read 128 bytes apart (module documentation), in workgroup memory at no cost.
    pub local: bool,
    /// In kquant_many's form instead (`kquant_many::dense_short`), a thread a row and each position's input read once for
    /// a subgroup; the fields above then hold its rows a thread, its threads a workgroup and its positions.
    pub many: Option<Many>,
}

impl std::str::FromStr for Dense {
    type Err = String;
    /// `Wide`'s, with "t4" behind the rows for the positions a workgroup takes (1) and "/local" (`Dense::local`):
    /// "32x2t4g128/local". Or "m" and a shape of kquant_many's: "m4x1x512/w8", positions, rows a thread, threads a workgroup.
    fn from_str(s: &str) -> Result<Dense, String> {
        if let Some(many) = s.strip_prefix('m') {
            let many: Many = many.parse()?;
            return match many.alt == 0 && !many.fused && many.cut == 0 {
                true => Ok(Dense { wide: Wide { threads: 32, rows: many.per, group: many.group, sums: Sums::Halved, kept: false }, positions: many.pairs, local: false, many: Some(many) }),
                false => Err(format!("{s}: a dense matrix has neither /alt, /fused nor /cut")),
            };
        }
        let (first, rest) = s.split_once('/').map_or((s, String::new()), |(a, b)| (a, b.split('/').filter(|p| *p != "local").map(|p| format!("/{p}")).collect()));
        let (shape, positions) = match first.split_once('t') {
            None => (first.to_string(), 1),
            Some((a, b)) => {
                let (t, group) = b.split_once('g').map_or((b, String::new()), |(t, g)| (t, format!("g{g}")));
                (format!("{a}{group}"), t.parse().map_err(|_| format!("{s}: t and the positions a workgroup takes"))?)
            }
        };
        let wide: Wide = format!("{shape}{rest}").parse()?;
        match positions >= 1 && wide.rows * positions <= wide.threads {
            true => Ok(Dense { wide, positions, local: s.split('/').any(|p| p == "local"), many: None }),
            false => Err(format!("{s}: a thread a row and position at least")),
        }
    }
}

impl std::fmt::Display for Dense {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if let Some(many) = &self.many {
            return write!(f, "m{many}");
        }
        let wide = self.wide.to_string();
        let at = wide.find(['g', '/']).unwrap_or(wide.len());
        let t = if self.positions > 1 { format!("t{}", self.positions) } else { String::new() };
        write!(f, "{}{t}{}{}", &wide[..at], &wide[at..], if self.local { "/local" } else { "" })
    }
}

impl Dense {
    /// The grid of `product_for` for `rows` rows: the positions a workgroup takes, then y and z.
    pub fn grid(&self, rows: usize) -> [u32; 3] {
        if let Some(many) = self.many {
            return km::dense_grid(many, rows);
        }
        let (_, y, z) = kk::groups_of(rows, 1, self.wide.rows_a_group());
        [self.positions as u32, y, z]
    }

    /// The bytes of workgroup memory `product_for` takes for rows of `cols`, or with `elements` `mixer_up_for`: a device
    /// holds so many (max_compute_workgroup_storage_size), and one asked for more may be lost.
    pub fn memory(&self, cols: usize, elements: bool) -> usize {
        if let Some(many) = &self.many {
            return many.memory();
        }
        let inputs = if self.local || elements { self.positions * cols * 4 } else { 0 };
        let sums = match self.wide.sums {
            Sums::Passed => 0,
            _ => self.wide.rows * self.positions * if elements { 4 } else { 1 } * used(&self.wide, cols / 32) * self.wide.group * 4,
        };
        inputs + sums + if self.wide.kept { 0 } else { 64 } // IQ4_XS's levels
    }

    /// The grid of `mixer_up_for` for streams of `d`.
    pub fn elements(&self, d: usize) -> [u32; 3] {
        self.grid(d)
    }
}

/// The sums of a thread that a row of `units` units has.
fn used(w: &Wide, units: usize) -> usize {
    w.own().min(units.div_ceil(w.threads))
}

/// `walk` for rows and positions, the sum of row r and position t being `{name}{r * positions + t}_{s}`: each unit
/// of a row decoded once for every position, each position's vec4 of input (`input(t, unit, v)`) once for every row.
fn walk_for(name: &str, steps: &[(usize, usize)], rows: usize, positions: usize, input: &dyn Fn(usize, usize, usize) -> String, unit: &dyn Fn(usize, usize) -> String) -> String {
    let mut text = String::new();
    // Four positions' inputs are asked for half a unit at a time: 64 registers and not 128.
    let part = if positions > 2 { 4 } else { 8 };
    for two in steps.chunks(2) {
        text += "    {\n";
        for (i, &(_, off)) in two.iter().enumerate() {
            (0..rows).for_each(|r| text += &format!("        let n{i}_{r} = {};\n", unit(r, off)));
        }
        for (i, &(s, off)) in two.iter().enumerate() {
            for from in (0..8).step_by(part) {
                for t in 0..positions {
                    (from..from + part).for_each(|v| text += &format!("        let x{i}_{t}_{v} = {};\n", input(t, off, v)));
                }
                for v in from..from + part {
                    for r in 0..rows {
                        text += &format!("        let c{i}_{r}_{v} = weights(n{i}_{r}, {v}u);\n");
                        (0..positions).for_each(|t| text += &format!("        {name}{a}_{s} = dot4(c{i}_{r}_{v}, x{i}_{t}_{v}, {name}{a}_{s});\n", a = r * positions + t));
                    }
                }
            }
        }
        text += "    }\n";
    }
    text
}

/// The sums `names` (each `used` of a thread) made totals: the workgroup memory's declarations, the statements, and
/// what is total `a` for the first thread of a group of `Wide::threads`... for any of them, `a` and the thread an
/// expression: with `Sums::Passed` every thread holds every total, and `a` must be a number.
struct Totals {
    memory: String,
    text: String,
    at: Box<dyn Fn(&str) -> String>,
}

fn totals(w: &Wide, names: &[String], units: usize) -> Totals {
    let (own, group, threads) = (used(w, units), w.group, w.threads);
    let stores = || names.iter().enumerate().flat_map(|(a, name)| (0..own).map(move |s| format!("    parts[{}u + lane] = {name}_{s};\n", (a * own + s) * group))).collect::<String>();
    let memory = format!("var<workgroup> parts: array<f32, {}>;\n", names.len() * own * group);
    match w.sums {
        Sums::Halved => {
            let mut text = stores();
            for half in [16usize, 8, 4, 2, 1] {
                let mut level = String::new();
                match half >= threads {
                    true => (0..names.len()).for_each(|a| (0..half / threads).filter(|s| s + half / threads < own).for_each(|s| level += &format!("    parts[{}u + lane] += parts[{}u + lane];\n", (a * own + s) * group, (a * own + s + half / threads) * group))),
                    false if half < units => {
                        level += &format!("    if (k < {half}u) {{\n");
                        (0..names.len()).for_each(|a| level += &format!("        parts[{}u + lane] += parts[{}u + lane];\n", a * own * group, a * own * group + half));
                        level += "    }\n";
                    }
                    false => {}
                }
                if !level.is_empty() {
                    text += "    workgroupBarrier();\n";
                    text += &level;
                }
            }
            Totals { memory, text: text + "    workgroupBarrier();\n", at: Box::new(move |a| format!("parts[({a}) * {}u + lane - k]", own * group)) }
        }
        Sums::Gathered => {
            let leaf = |j: usize| format!("parts[(a * {own}u + {}u) * {group}u + thread + {}u]", j / threads, j % threads);
            let total = format!("fn total(a: u32, thread: u32, zero: u32) -> f32 {{\n    return {};\n}}\n", tree(0, 1, units, &leaf).expect("a row of weights"));
            Totals { memory: memory + &total, text: stores() + "    workgroupBarrier();\n", at: Box::new(|a| format!("total({a}, lane - k, zero)")) }
        }
        Sums::Passed => {
            let mut text: String = names.iter().flat_map(|name| (0..own).map(move |s| format!("    {name}_{s} = held({name}_{s}, zero);\n"))).collect();
            for half in [16usize, 8, 4, 2, 1] {
                for name in names {
                    match half >= threads {
                        true => (0..half / threads).filter(|s| s + half / threads < own).for_each(|s| text += &format!("    {name}_{s} = add({name}_{s}, {name}_{}, zero);\n", s + half / threads)),
                        false if half < units => text += &format!("    {name}_0 = add({name}_0, subgroupShuffle({name}_0, sid ^ {half}u), zero);\n"),
                        false => {}
                    }
                }
            }
            // Every thread of a row's has every total: thread k of the group is asked for the one it writes.
            text += &format!("    var mine = array<f32, {}>({});\n", names.len(), names.iter().map(|n| format!("{n}_0")).collect::<Vec<_>>().join(", "));
            Totals { memory: String::new(), text, at: Box::new(|a| format!("mine[{a}]")) }
        }
    }
}

/// A step's and a short run's product of a dense matrix in `kq` of rows of `cols`: kquant_kernels::product(kq, 1,
/// 1)'s bindings, constants and bits. Dispatch `Dense::grid`, its x the run's positions over the first.
pub fn product_for(kq: Kq, cols: usize, shape: Dense) -> String {
    if let Some(many) = shape.many {
        return km::dense_short(kq, cols, many);
    }
    let (w, t) = (shape.wide, shape.positions);
    let (q, units, per) = (w.rows, cols / 32, w.rows_a_group());
    let names: Vec<String> = (0..q * t).map(|a| format!("p{a}")).collect();
    let input = |p: usize, off: usize, v: usize| match shape.local {
        true => format!("held_x[{}u + place(k + {off}u, {v}u)]", p * cols / 4),
        false => format!("src[xb{p} + place(k + {off}u, {v}u)]"),
    };
    let sums = zeroes("p", q * t, used(&w, units)) + &walk_for("p", &steps(units, w.threads), q, t, &input, &|r, off| format!("unit(0u, ROWS, BLOCKS, min(row + {r}u, ROWS - 1u), k + {off}u)"));
    let end = totals(&w, &names, units);
    let starts: String = (0..t).map(|p| format!("    let xb{p} = min(first + {p}u, pp.count - 1u) * BLOCKS * 64u;\n")).collect();
    let (room, taken) = match shape.local {
        true => (format!("var<workgroup> held_x: array<vec4<f32>, {}>; // the positions' inputs\n", t * cols / 4), format!("    for (var i = lane; i < {}u; i += {}u) {{\n        held_x[i] = src[min(first + i / {n}u, pp.count - 1u) * {n}u + i % {n}u];\n    }}\n    workgroupBarrier();\n", t * cols / 4, w.group, n = cols / 4)),
        false => (String::new(), starts),
    };
    let [builtin, places] = places(&w);
    let text = format!(
        r#"
override ROWS: u32;
override BLOCKS: u32;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> src: array<vec4<f32>>; // [position][BLOCKS * 64]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [position][ROWS]

{}{room}
@compute @workgroup_size({})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{builtin}) {{
    let tile = group.y + 256u * group.z;
    if (tile * {per}u >= ROWS) {{
        return;
    }}
{places}    let row = tile * {per}u + g * {q}u;
    let first = group.x * {t}u;
{taken}{}    // the levels
{sums}{}    if (k < {}u && row + k / {t}u < ROWS && first + k % {t}u < pp.count) {{
        y[(first + k % {t}u) * ROWS + row + k / {t}u] = {};
    }}
}}
"#,
        end.memory,
        w.group,
        zero("pp.count"),
        end.text,
        q * t,
        (end.at)("k")
    );
    decoded(kq, &w, &[ADD, &text].concat())
}

/// `product_for`'s kernel that writes its rows from element `at` on of a position's row of `row` (qwen4_kernels::into).
pub fn into(source: String, row: usize, at: usize) -> String {
    if source.contains(km::SHORT_PLACE) {
        return source.replace(km::SHORT_PLACE, &format!(" * {row}u + {at}u + row"));
    }
    let (from, to) = (" * ROWS + row + k / ", format!(" * {row}u + {at}u + row + k / "));
    assert_eq!(source.matches(from).count(), 1, "the product's kernel writes its rows otherwise");
    source.replace(from, &to)
}

/// `product_for` for a step, a position a workgroup.
pub fn product(kq: Kq, cols: usize, wide: Wide) -> String {
    product_for(kq, cols, Dense { wide, positions: 1, local: false, many: None })
}

/// A mixer's low-rank step, its up product in `kq` (rows of `low` weights) and its output in one kernel, for a step
/// and a short run: what qwen4_kernels' `lowrank`, the product of 4 D rows and `combine` compute, one after another,
/// with the bindings of qwen4_kernels::mixer_up (whose module documentation says how the three make one). A
/// group of `Wide::threads` threads takes `Wide::rows` elements of the mixer's output, each the four rows of the up
/// product D apart whose inputs are the same, and `Dense::positions` positions; the input, silu(c / 4), is made once a
/// workgroup, in its memory. Constants: ROWS (4 D), BLOCKS, D, CROW, INJECT. Dispatch `Dense::elements`.
pub fn mixer_up_for(kq: Kq, low: usize, shape: Dense) -> String {
    assert!(shape.many.is_none(), "{shape}: a mixer's up product is not in that form");
    let (w, t) = (shape.wide, shape.positions);
    let (q, units, per) = (w.rows, low / 32, w.rows_a_group());
    let names: Vec<String> = (0..4 * q * t).map(|a| format!("p{a}")).collect(); // [element][stream][position]
    let input = |p: usize, off: usize, v: usize| format!("held_x[{}u + place(k + {off}u, {v}u)]", p * low / 4);
    let sums = zeroes("p", 4 * q * t, used(&w, units)) + &walk_for("p", &steps(units, w.threads), 4 * q, t, &input, &|r, off| format!("unit(0u, ROWS, BLOCKS, min(row + {}u, D - 1u) + {}u * D, k + {off}u)", r / 4, r % 4));
    let end = totals(&w, &names, units);
    let [builtin, places] = places(&w);
    let streams: String = (0..4).map(|s| format!("        sum += 1.0 / (1.0 + exp(-{})) * ns[{s}];\n", (end.at)(&format!("(k / {t}u * 4u + {s}u) * {t}u + k % {t}u")))).collect();
    let text = format!(
        r#"
override ROWS: u32;
override BLOCKS: u32;
override D: u32;             // a stream's width: ROWS / 4
override CROW: u32;          // floats of a position's c: the low rows, then INJECT
override INJECT: u32;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> c: array<vec4<f32>>;   // [position][CROW / 4]: the down product's
@group(0) @binding(3) var<storage, read_write> h: array<f32>;   // [position][D]: the mixer's output
@group(0) @binding(4) var<storage, read> n: array<f32>;         // [position][4][D]: the normed streams
@group(0) @binding(5) var<storage, read_write> inj: array<f32>; // [position][INJECT]: w_s

{}var<workgroup> held_x: array<vec4<f32>, {}>; // silu(c / 4) of the positions' low rows

@compute @workgroup_size({})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{builtin}) {{
    let tile = group.y + 256u * group.z;
    if (tile * {per}u >= D) {{
        return;
    }}
{places}    let row = tile * {per}u + g * {q}u; // the group's first element
    let first = group.x * {t}u;
    // The low-rank step's w_s, by the workgroup of element 0.
    if (tile == 0u && lane < INJECT * {t}u) {{
        let ti = first + lane / INJECT;
        if (ti < pp.count) {{
            let i = ti * CROW + CROW - INJECT + lane % INJECT;
            inj[ti * INJECT + lane % INJECT] = 2.0 * (1.0 / (1.0 + exp(-(c[i / 4u][i % 4u] / 4.0))));
        }}
    }}
    for (var i = lane; i < {}u; i += {}u) {{
        let v = c[min(first + i / {n}u, pp.count - 1u) * (CROW / 4u) + i % {n}u] / 4.0;
        held_x[i] = v / (1.0 + exp(-v));
    }}
    let element = row + k / {t}u;
    let at = first + k % {t}u;
    let mine_to_write = k < {}u && element < D && at < pp.count;
    var ns = vec4<f32>(0.0);
    if (mine_to_write) {{
        for (var s = 0u; s < 4u; s++) {{
            ns[s] = n[(at * 4u + s) * D + element];
        }}
    }}
    workgroupBarrier();
{}    // the levels
{sums}{}    if (mine_to_write) {{
        var sum = 0.0;
{streams}        h[at * D + element] = sum / 4.0;
    }}
}}
"#,
        end.memory,
        t * low / 4,
        w.group,
        t * low / 4,
        w.group,
        q * t,
        zero("pp.count"),
        end.text,
        n = low / 4
    );
    decoded(kq, &w, &[ADD, &text].concat())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{bytes, Gpu};
    use crate::kquants::tests::{input, random_blocks};
    use crate::kquants::Kq::*;
    use wgpu::Buffer;

    fn run(gpu: &Gpu, steps: &[(&wgpu::ComputePipeline, &[&Buffer], (u32, u32, u32))], out: &Buffer, len: usize) -> Vec<u32> {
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
        got.iter().map(|v| v.to_bits()).collect()
    }

    /// The VRAM experts' shapes as their list and KEYHOLE_KQ_SHAPE's older forms write them, a card's own among them.
    #[test]
    fn the_experts_shapes_are_read_as_written() {
        let amd: Asked = of_card(0x1002).parse().unwrap();
        assert_eq!([(Iq4xs, false), (Q5k, false), (Q4k, false), (Q6k, true)].map(|(kq, down)| amd.of(kq, down).map(|w| w.to_string())), [Some("32x1g32".into()), Some("32x1g32".into()), None, Some("16x2".into())]);
        let nvidia: Asked = of_card(0x10DE).parse().unwrap();
        assert_eq!((nvidia.of(Q4k, false).map(|w| w.to_string()), nvidia.to_string().as_str()), (Some("32x4/gather".into()), "in=32x4/gather,out=16x2"));
        let two: Asked = "32x2+16x4".parse().unwrap();
        assert_eq!((two.of(Q6k, false).unwrap().rows, two.of(Q6k, true).unwrap().rows, two.fewer), (2, 4, false));
        assert!("1".parse::<Asked>().unwrap().fewer && "0".parse::<Asked>().unwrap().is_empty());
        let tune: Asked = "in:iq4xs=built,out:q4k=16x4,fewer".parse().unwrap();
        let both = amd.merged(&tune);
        assert_eq!((both.of(Iq4xs, false), both.of(Q5k, false).map(|w| w.rows), both.of(Q4k, true).map(|w| w.rows), both.of(Q5k, true).map(|w| w.rows), both.fewer), (None, Some(1), Some(4), Some(2), true));
        assert_eq!(both.to_string().parse::<Asked>().unwrap(), both);
        for bad in ["in:q7=32x1", "up=32x1", "in=33x1", "in", "32x2+"] {
            assert!(bad.parse::<Asked>().is_err(), "{bad}");
        }
    }

    fn differing(a: &[u32], b: &[u32]) -> usize {
        a.iter().zip(b).filter(|(a, b)| a != b).count()
    }

    fn shapes(all: &[&str], gpu: &Gpu) -> Vec<Wide> {
        all.iter().map(|s| s.parse::<Wide>().unwrap()).filter(|w| !w.passes() || gpu.device.features().contains(wgpu::Features::SUBGROUP)).collect()
    }

    #[test]
    fn a_shape_is_read_as_it_is_written() {
        for s in ["32x4", "16x8g128", "32x2/gather", "32x4/pass/kept", "4x4g256/gather"] {
            assert_eq!(s.parse::<Wide>().unwrap().to_string(), s);
        }
        for s in ["", "32", "33x1", "4x8", "32x4/other", "32x4g48"] {
            assert!(s.parse::<Wide>().is_err(), "{s}");
        }
        for s in ["32x4", "32x2t4", "32x2t4g128/local", "8x2t4/gather", "32x4t2/pass/kept/local", "m4x1x512/w8", "m8x2x64", "m4x1x1024/w16/a4"] {
            assert_eq!(s.parse::<Dense>().unwrap().to_string(), s);
        }
        for s in ["32x2t", "8x2t8", "32x2t0", "32x2t4/other", "m4x1x512/w8/alt3", "m4x1x100"] {
            assert!(s.parse::<Dense>().is_err(), "{s}");
        }
    }

    /// At Qwen4-35B-A3B's shapes (2,048 by 512, 8 picks of 12 experts) for runs of 1, 3 and 8 positions,
    /// and with a position that has no expert in VRAM: kquant_kernels' kernels' bits, with workgroup memory
    /// zeroed and left as it is. The shapes that cards have (`shape`) in every packing, one of each other kind in IQ4_XS and Q4_K.
    #[test]
    fn the_experts_as_kquant_kernels_have_them() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (cols, ff, most, used, n_experts) = (2048usize, 512usize, 8usize, 8usize, 12u32);
        let x: Vec<f32> = (0..most as u64).flat_map(|t| input(cols, 80 + t)).collect();
        let xin = gpu.weights(bytes(&x));
        let routed = |t: u32| -> Vec<u8> {
            let picks: Vec<u32> = (0..if t == 2 { 0 } else { used as u32 }).map(|j| (t * 5 + j * 7) % n_experts).collect();
            let weights: Vec<f32> = (0..picks.len()).map(|j| 1.0 / (2.0 + j as f32 + t as f32 * 0.37)).collect();
            crate::kernels::routed(&picks, &weights).to_vec()
        };
        let mut other: Vec<String> = vec![];
        for (gk, down) in [(Iq4xs, Q4k), (Q4k, Q5k), (Q5k, Q6k), (Q6k, Iq4xs)] {
            let more = gk == Iq4xs;
            let layout = kk::Layout::new(cols, ff, [gk, gk, down]);
            let mut layer = vec![0u8; n_experts as usize * layout.bytes()];
            for e in 0..n_experts as u64 {
                let m = [random_blocks(gk, ff * cols / 256, 90 + 3 * e), random_blocks(gk, ff * cols / 256, 91 + 3 * e), random_blocks(down, cols * ff / 256, 92 + 3 * e)];
                kk::pack_expert([(&m[0], gk), (&m[1], gk), (&m[2], down)], cols, ff, &mut layer[e as usize * layout.bytes()..][..layout.bytes()]);
            }
            let (constants, hot) = (layout.constants(cols, ff), gpu.weights(&layer));
            let (built_in, built_out) = (gpu.kernel(&kk::experts_in_together(gk), &constants), gpu.kernel(&kk::experts_out(down), &constants));
            let of = |own: &[&str], others: &[&str]| shapes(&own.iter().chain(others.iter().filter(|_| more)).copied().collect::<Vec<_>>(), &gpu);
            let ins: Vec<(Wide, wgpu::ComputePipeline)> = of(&["32x4/gather", "32x1g32"], &["32x4", "8x4/gather", "16x2/pass", "32x4/pass/kept"]).into_iter().map(|w| (w, gpu.kernel_as(&experts_in(gk, cols, w, true), &constants, w.rows != 4))).collect();
            let outs: Vec<(Wide, wgpu::ComputePipeline)> = of(&["16x2"], &["16x4", "4x4", "16x8g128/gather", "16x4/pass", "16x4/pass/kept"]).into_iter().map(|w| (w, gpu.kernel_as(&experts_out(down, ff, w), &constants, w.rows != 4))).collect();
            for count in [1usize, 3, 8] {
                let routeds = gpu.weights(&(0..count as u32).flat_map(routed).collect::<Vec<u8>>());
                let (act, mix) = (gpu.storage((count * 12 * ff * 4) as u64), gpu.storage((count * cols * 4) as u64));
                let want_act = run(&gpu, &[(&built_in, &[&routeds, &hot, &xin, &act], (used as u32, count as u32, (ff / kk::ROWS_IN) as u32))], &act, count * 12 * ff);
                let want_mix = run(&gpu, &[(&built_out, &[&routeds, &hot, &act, &mix], ((cols / kk::ROWS_OUT) as u32, count as u32, 1))], &mix, count * cols);
                for (w, kernel) in &outs {
                    let mix = gpu.storage((count * cols * 4) as u64);
                    let got = run(&gpu, &[(kernel, &[&routeds, &hot, &act, &mix], ((cols / w.rows) as u32, count as u32, 1))], &mix, count * cols);
                    if got != want_mix {
                        other.push(format!("{gk:?} and {down:?}, {count} positions, down at {w}: {} of {} words", differing(&got, &want_mix), got.len()));
                    }
                }
                for (w, kernel) in &ins {
                    let act = gpu.storage((count * 12 * ff * 4) as u64);
                    let got = run(&gpu, &[(kernel, &[&routeds, &hot, &xin, &act], (used as u32, count as u32, (ff / w.rows_a_group()) as u32))], &act, count * 12 * ff);
                    if got != want_act {
                        other.push(format!("{gk:?} and {down:?}, {count} positions, gate and up at {w}: {} of {} words", differing(&got, &want_act), got.len()));
                    }
                }
            }
        }
        assert!(other.is_empty(), "not the bits of kquant_kernels' kernels:\n{}", other.join("\n"));
    }

    /// A dense matrix of rows that no shape divides, for a run of 3: kquant_kernels::product's bits.
    #[test]
    fn the_product_as_kquant_kernels_has_it() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (rows, count) = (1037usize, 3usize);
        let mut other: Vec<String> = vec![];
        for (kq, cols) in [(Q5k, 2048usize), (Q6k, 1024), (Iq4xs, 2048), (Q4k, 512)] {
            let mut packed = vec![0; kk::vram_bytes(kq, rows, cols)];
            kk::pack(kq, &random_blocks(kq, rows * cols / 256, 30), &mut packed);
            let x: Vec<f32> = (0..count as u64).flat_map(|t| input(cols, 31 + t)).collect();
            let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, count));
            let (w_b, x_b) = (gpu.weights(&packed), gpu.weights(bytes(&x)));
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
            let y = gpu.storage((count * rows * 4) as u64);
            let want = run(&gpu, &[(&gpu.kernel(&kk::product(kq, 1, 1), &constants), &[&pos, &w_b, &x_b, &y], kk::product_groups(rows, count, 1, 1))], &y, count * rows);
            for w in shapes(&["32x2", "32x4", "32x8", "32x8g128", "16x4", "8x4", "32x4/gather", "16x4/gather", "32x4/pass", "16x4/pass/kept"], &gpu).into_iter().filter(|w| kk::fits(cols / 32, w.threads)) {
                let y = gpu.storage((count * rows * 4) as u64);
                let got = run(&gpu, &[(&gpu.kernel_as(&product(kq, cols, w), &constants, false), &[&pos, &w_b, &x_b, &y], kk::groups_of(rows, count, w.rows_a_group()))], &y, count * rows);
                if got != want {
                    other.push(format!("{kq:?} {rows} x {cols} at {w}: {} of {} words", differing(&got, &want), got.len()));
                }
            }
        }
        assert!(other.is_empty(), "not the bits of a step's product:\n{}", other.join("\n"));
    }

    /// Those of `all` for rows of `cols` that the device has the subgroups and the workgroup memory for.
    fn dense_shapes(all: &[&str], gpu: &Gpu, cols: usize, elements: bool) -> Vec<Dense> {
        let room = gpu.device.limits().max_compute_workgroup_storage_size as usize;
        let fits = |s: &Dense| (!s.wide.passes() || gpu.device.features().contains(wgpu::Features::SUBGROUP)) && kk::fits(cols / 32, s.wide.threads) && s.memory(cols, elements) <= room;
        all.iter().map(|s| s.parse::<Dense>().unwrap()).filter(fits).collect()
    }

    /// A short run's product that shares a row's units among positions, for runs the positions a workgroup takes
    /// divide and do not: kquant_kernels::product's bits; and where it writes into a longer row.
    #[test]
    fn a_short_runs_product_as_kquant_kernels_has_it() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let rows = 1037usize;
        let mut other: Vec<String> = vec![];
        for (kq, cols) in [(Q5k, 2048usize), (Q6k, 256), (Iq4xs, 1024), (Q4k, 512)] {
            let mut packed = vec![0; kk::vram_bytes(kq, rows, cols)];
            kk::pack(kq, &random_blocks(kq, rows * cols / 256, 40), &mut packed);
            let w_b = gpu.weights(&packed);
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
            for count in [1usize, 4, 7] {
                let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, count));
                let x_b = gpu.weights(bytes(&(0..count as u64).flat_map(|t| input(cols, 41 + t)).collect::<Vec<f32>>()));
                let y = gpu.storage((count * rows * 4) as u64);
                let want = run(&gpu, &[(&gpu.kernel(&kk::product(kq, 1, 1), &constants), &[&pos, &w_b, &x_b, &y], kk::product_groups(rows, count, 1, 1))], &y, count * rows);
                for shape in dense_shapes(&["8x2t4", "8x1t8/local", "32x2t4", "32x4t2g128/local", "16x2t4/gather", "8x4t2g32/gather", "32x2t8", "8x2t2/pass", "32x2t4g128/pass/local", "m4x1x512/w8", "m8x2x256/w4", "m2x4x64", "m4x1x512/w8/a8", "m8x1x1024/w16/a2"], &gpu, cols, false) {
                    let [t, gy, gz] = shape.grid(rows);
                    let grid = ((count as u32).div_ceil(t), gy, gz);
                    let y = gpu.storage((count * rows * 4) as u64);
                    let source = product_for(kq, cols, shape);
                    let got = run(&gpu, &[(&gpu.kernel(&source, &constants), &[&pos, &w_b, &x_b, &y], grid)], &y, count * rows);
                    if got != want {
                        other.push(format!("{kq:?} {rows} x {cols} at {shape}, {count} positions: {} of {} words", differing(&got, &want), got.len()));
                    }
                    let wide = rows + 10;
                    let y = gpu.storage((count * wide * 4) as u64);
                    let got = run(&gpu, &[(&gpu.kernel(&into(source, wide, 7), &constants), &[&pos, &w_b, &x_b, &y], grid)], &y, count * wide);
                    assert!((0..count).all(|t| got[t * wide + 7..][..rows] == got_rows(&want, rows, t)[..] && got[t * wide..][..7].iter().all(|&v| v == 0)), "{kq:?} at {shape} into a longer row");
                }
            }
        }
        assert!(other.is_empty(), "not the bits of a step's product:\n{}", other.join("\n"));
    }

    /// A matrix turned in VRAM (kquant_kernels::turn): the bits of kquant_kernels::product on the matrix in the file's order, for
    /// runs of 1 to 8 positions in the shapes a load gives them, written into a longer row too; and a piece's kernels, of
    /// as many positions as they take and more.
    #[test]
    fn a_turned_matrix_gives_the_same_bits() {
        let (kq, rows, cols) = (Q5k, 3 * kk::TURN, 2048usize);
        let mut packed = vec![0; kk::vram_bytes(kq, rows, cols)];
        kk::pack(kq, &random_blocks(kq, rows * cols / 256, 60), &mut packed);
        let turned = kk::turn(kq, rows, cols, &packed);
        // Vec4 v of block b of row r, where `turned`'s kernels look for it.
        for (r, b, v) in [(0usize, 0usize, 0usize), (63, 7, 10), (64, 0, 3), (191, 5, 1)] {
            let at = ((r / 64 * (cols / 256) + b) * 11 + v) * 64 + r % 64;
            assert_eq!(turned[at * 16..][..16], packed[((r * (cols / 256) + b) * 11 + v) * 16..][..16]);
        }
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (w, w_turned) = (gpu.weights(&packed), gpu.weights(&turned));
        let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
        let mut other: Vec<String> = vec![];
        for count in [1usize, 2, 3, 4, 5, 6, 7, 8, 13, 16, 37] {
            let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, count));
            let x = gpu.weights(bytes(&(0..count as u64).flat_map(|t| input(cols, 61 + t)).collect::<Vec<f32>>()));
            let y = gpu.storage((count * rows * 4) as u64);
            let want = run(&gpu, &[(&gpu.kernel(&kk::product(kq, 1, 1), &constants), &[&pos, &w, &x, &y], kk::product_groups(rows, count, 1, 1))], &y, count * rows);
            let place = crate::step_shapes::LENGTHS.iter().position(|&l| count <= l).unwrap_or(4);
            let shape: Dense = kk::TURNED[place].parse().unwrap();
            let long = km::Many { pairs: 16, ..km::AMD.whole() };
            let mut ways = vec![(shape.to_string(), product_for(kq, cols, shape), shape.grid(rows), rows, 0), (format!("{shape} into a longer row"), into(product_for(kq, cols, shape), rows + 10, 7), shape.grid(rows), rows + 10, 7)];
            if count >= 16 {
                ways.push((format!("a piece's {long}"), kk::turned(kq, km::dense(kq, cols, long, rows, 0, km::Way { by_column: true, ..Default::default() })), km::dense_grid(long, rows), rows, 0));
            }
            for (name, source, [t, gy, gz], row, at) in ways {
                let y = gpu.storage((count * row * 4) as u64);
                let got = run(&gpu, &[(&gpu.kernel(&source, &constants), &[&pos, &w_turned, &x, &y], ((count as u32).div_ceil(t), gy, gz))], &y, count * row);
                if (0..count).any(|t| got[t * row + at..][..rows] != want[t * rows..][..rows]) {
                    other.push(format!("{name}, {count} positions"));
                }
            }
        }
        assert!(other.is_empty(), "not the bits of the matrix in the file's order: {}", other.join("; "));
    }

    fn got_rows(all: &[u32], rows: usize, t: usize) -> Vec<u32> {
        all[t * rows..][..rows].to_vec()
    }

    /// A mixer's low-rank step, up product and output in one kernel: the words of the three, at Qwen4-35B-A3B's
    /// shapes and at one of two blocks a row.
    #[test]
    fn a_mixers_three_kernels_in_one() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        use crate::qwen4_kernels as k;
        let (d, inject, f) = (512usize, 4usize, |v: usize| v as f64);
        let mut other: Vec<String> = vec![];
        for (kq, low) in [(Q6k, 256usize), (Q5k, 256), (Q4k, 512)] {
            let rows = 4 * d;
            let mut packed = vec![0; kk::vram_bytes(kq, rows, low)];
            kk::pack(kq, &random_blocks(kq, rows * low / 256, 50), &mut packed);
            let w = gpu.weights(&packed);
            for count in [1usize, 3, 8] {
                let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
                let c = gpu.weights(bytes(&(0..count as u64).flat_map(|t| input(low + inject, 51 + t)).collect::<Vec<f32>>()));
                let n = gpu.weights(bytes(&(0..count as u64).flat_map(|t| input(4 * d, 61 + t)).collect::<Vec<f32>>()));
                let [a, g, h, inj] = [low, 4 * d, d, inject].map(|v| gpu.storage((count * v * 4) as u64));
                let at = |v: usize| (v.div_ceil(64) as u32, count as u32, 1);
                run(&gpu, &[(&gpu.kernel(&k::lowrank(), &[("LOW", f(low)), ("INJECT", f(inject)), ("ROW", f(low + inject))]), &[&c, &a, &inj], at(low + inject))], &a, count * low);
                run(&gpu, &[(&gpu.kernel(&kk::product(kq, 1, 1), &[("ROWS", f(rows)), ("BLOCKS", f(low / 256))]), &[&pos, &w, &a, &g], kk::product_groups(rows, count, 1, 1))], &g, count * rows);
                let want = run(&gpu, &[(&gpu.kernel(&k::combine(), &[("D", f(d))]), &[&n, &g, &h], at(d))], &h, count * d);
                let want_inj = run(&gpu, &[], &inj, count * inject);
                let constants = [("ROWS", f(rows)), ("BLOCKS", f(low / 256)), ("D", f(d)), ("CROW", f(low + inject)), ("INJECT", f(inject))];
                for shape in dense_shapes(&["8x1", "8x2t4", "8x1t8g128", "4x1t3", "8x1t4/gather", "8x2t2/pass"], &gpu, low, true) {
                    let [t, gy, gz] = shape.elements(d);
                    let [h, inj] = [d, inject].map(|v| gpu.storage((count * v * 4) as u64));
                    let got = run(&gpu, &[(&gpu.kernel(&mixer_up_for(kq, low, shape), &constants), &[&pos, &w, &c, &h, &n, &inj], ((count as u32).div_ceil(t), gy, gz))], &h, count * d);
                    if got != want || run(&gpu, &[], &inj, count * inject) != want_inj {
                        other.push(format!("{kq:?}, {low} low rows, at {shape}, {count} positions: {} of {} words", differing(&got, &want), got.len()));
                    }
                }
            }
        }
        assert!(other.is_empty(), "not the words of the three kernels:\n{}", other.join("\n"));
    }
}
