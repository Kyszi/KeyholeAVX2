//! A piece's K-quant experts by expert, a thread a row of an expert's matrix for a column of its (position, pick)
//! pairs, each pair's input read once for a subgroup of rows: the sums of kquant_rows::experts_rows_for (and of
//! kquant_reads::by_expert in every shape), bit for bit.
//!
//! **The same bits.** A row of a pair is 32 sums (as many as the row's units of 32 weights, where it has fewer), sum j
//! of the units j, j + 32, ... in order, a unit's 8 vec4 of weights by DOT4's four fused multiply-adds each, from a zero
//! the compiler cannot know; then the sums added by halves, j and j + 16, then 8, 4, 2 and 1 on (kquant_kernels'
//! order). Here a row's sums are made by `parts` subgroups: part k makes the sums j of j % parts = k, in the order of
//! the halving among them (j's bits reversed), and adds each one as it is made to the sum that waits at its level
//! (kquant_reads' `walk`); the halvings between parts (k and k + parts / 2 first) go through workgroup memory at the
//! end. Each addition goes through an OR with that zero (`kept`), so that the compiler makes the additions in the
//! order written.
//!
//! **Why a thread a row.** All threads of a subgroup then take the same pair and unit at once, so a pair's input is
//! the same for every thread: the compiler reads it once for the subgroup, into scalar registers (`s_buffer_load`),
//! and each fused multiply-add takes it from there (the card does some 22.9 T fused multiply-adds a second in that
//! form, `kbench xtile`, a row and 16 pairs a thread). A thread decodes each of its row's weights once for the column's
//! pairs. The parts keep a thread's sums waiting at their levels few (8 parts: two levels of the five) and read a row's
//! units a line at a time between them: part k's units k, k + 8, ..., the eight parts' together a row's 128 bytes.
//!
//! **Columns of few pairs.** A column's pairs past its last are computed again as its last (and not written); a
//! column of at most `alt` pairs takes a second copy of the kernel's work written for that many, a branch of the whole
//! kernel on the column's count (a branch inside the loops, around the pairs past the column's, made the kernel slower
//! than the work it left out: `kbench xmany`, a routing trace's picks, 0.366 us a pair for 0.295 in pieces of 2,048).

use crate::kquant_kernels as kk;
use crate::kquants::Kq;

/// A shape: pairs a column, rows a thread, threads a workgroup, parts of a row's sums.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Many {
    /// Pairs a column of workgroups takes, each thread all of them.
    pub pairs: usize,
    /// Rows a thread takes, `group / parts` apart, each weight's input read once for them.
    pub per: usize,
    /// Threads a workgroup: a multiple of 64.
    pub group: usize,
    /// Parts of a row's sums, a subgroup or more each.
    pub parts: usize,
    /// Where a column has at most this many pairs, it takes the kernel's work written for this many (0: none).
    pub alt: usize,
    /// Gate and up in one: a thread takes a row of each (of one packing, up UP vec4 into the expert), and writes the
    /// activation, silu(gate) up, as qwen4_kernels::many_act computes it, in gate's place.
    pub fused: bool,
    /// Timing only, the outputs then wrong: 1 the weights not decoded (the codes' bits taken for them), 2 the inputs
    /// not read as it goes (each pair's first vec4 for all its weights, read once), 4 the codes and factors not read
    /// as it goes (one unit's for all).
    pub cut: u8,
}

impl Many {
    /// Rows of the matrix a workgroup takes.
    pub fn rows_a_group(&self) -> usize {
        self.per * self.group / self.parts
    }

    /// Rows a thread computes: `per`, or with `fused` a row of gate and one of up.
    fn slots(&self) -> usize {
        if self.fused { 2 } else { self.per }
    }

    /// Pairs whose sums go through workgroup memory at a time between the parts, for columns of `pairs`: all of them
    /// where they fit in 16 KB, else in rounds.
    fn round(&self, pairs: usize) -> usize {
        let one = (self.parts - 1) * self.slots() * self.group / self.parts * 4; // a pair's
        let mut round = pairs;
        while round > 1 && round * one > 16 << 10 {
            round = round.div_ceil(2);
        }
        round
    }

    /// Bytes of workgroup memory: the parts' sums, and IQ4_XS's levels.
    pub fn memory(&self) -> usize {
        (self.parts - 1) * self.slots() * self.round(self.pairs) * self.group / self.parts * 4 + 64
    }

    /// Whether a card with these limits can run it.
    pub fn runs_on(&self, limits: &wgpu::Limits) -> bool {
        self.memory() <= limits.max_compute_workgroup_storage_size as usize && self.group <= limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) as usize
    }
}

impl std::str::FromStr for Many {
    type Err = String;
    /// "16x1x512/w8": pairs a column, rows a thread, threads a workgroup; "/wPARTS", "/altN", "/fused" and "/cutN"
    /// behind it.
    fn from_str(s: &str) -> Result<Many, String> {
        let bad = || format!("{s}: a shape is PAIRSxROWSxTHREADS, with /wPARTS, /altN, /fused (and a row a thread) and /cutN behind it");
        let mut parts = s.split('/');
        let sizes: Vec<usize> = parts.next().ok_or_else(bad)?.split('x').map(|n| n.parse().map_err(|_| bad())).collect::<Result<_, _>>()?;
        let [pairs, per, group] = sizes[..] else { return Err(bad()) };
        let mut many = Many { pairs, per, group, parts: 1, alt: 0, fused: false, cut: 0 };
        for part in parts {
            match part {
                "fused" => many.fused = true,
                _ if part.starts_with('w') => many.parts = part[1..].parse().map_err(|_| bad())?,
                _ if part.starts_with("alt") => many.alt = part[3..].parse().map_err(|_| bad())?,
                _ => many.cut = part.strip_prefix("cut").and_then(|c| c.parse().ok()).ok_or_else(bad)?,
            }
        }
        let parts_fit = many.parts.is_power_of_two() && many.parts <= 32 && group % (64 * many.parts) == 0 && (!many.fused || per == 1);
        match (1..=64).contains(&pairs) && (1..=4).contains(&per) && group % 64 == 0 && (64..=1024).contains(&group) && parts_fit && many.alt < pairs {
            true => Ok(many),
            false => Err(bad()),
        }
    }
}

impl std::fmt::Display for Many {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}x{}x{}", self.pairs, self.per, self.group)?;
        if self.parts > 1 {
            write!(f, "/w{}", self.parts)?;
        }
        if self.alt > 0 {
            write!(f, "/alt{}", self.alt)?;
        }
        if self.fused {
            f.write_str("/fused")?;
        }
        match self.cut {
            0 => Ok(()),
            c => write!(f, "/cut{c}"),
        }
    }
}

/// The shapes a piece's experts by expert take on a card of `vendor` for a store of experts in `kinds` ([layer]: gate,
/// up, down), where no tune and no switch says otherwise (crate::tune::Set::of_maker): on AMD's cards AMD's, where every
/// layer's gate and up are IQ4_XS (unsloth's UD-IQ4_XS; its down is Q4_K): there a read of 100,000 tokens went 6.7%
/// faster and pieces of 150 and 300 3 to 9%. Where gate and up are other K-quants (UD-Q4_K_XL, UD-Q5_K_M), whose long
/// pieces take the matrix units, kbench's kernels alone were faster (`amd`'s numbers) but the engine's short pieces
/// slower than with the kernels before: UD-Q5_K_M in pieces of 150 768.1 and 765.5 tok/s for 845.6 and 846.0, in pieces
/// of 300 919.27 for 977.69; UD-Q4_K_XL in pieces of 150 788.19 for 868.70 (in 8 parts throughout 830.86 and 943.18).
/// AMD's too where a layer's experts are in a packing below 4 bits (ISTA-DASLab's GSQ-RCO files, unsloth's of 1 to 3
/// bits), which the matrix units have no codes for: on GSQ-RCO-IQ2_S's twelve pairs of packings a pair of a piece of
/// 2,048 took 0.32 to 0.42 us in them for 0.96 to 1.13 in the kernels as built and 1.19 to 1.46 in the read's
/// (`kbench xmany`, KBENCH_GROUP, the same bits), and on GSQ-RCO-Q3_K's Q2_0 and Q3_K 0.31 for 0.82 and 0.77.
/// Elsewhere none, the kernels they took before (NVIDIA's cards not measured). KEYHOLE_KQ_MANY gives them itself
/// (`Asked::switch`).
pub fn of_card(vendor: u32, kinds: &[[Kq; 3]]) -> Asked {
    let all_xs = kinds.iter().all(|k| k[0] == Kq::Iq4xs && k[1] == Kq::Iq4xs);
    let low = kinds.iter().flatten().any(|&kq| !crate::mma::Codes::has(kq));
    match vendor == 0x1002 && !kinds.is_empty() && (all_xs || low) {
        true => Asked { gate: Some(AMD), down: Some(AMD) },
        false => Asked::default(),
    }
}

/// The shapes a load's experts by expert take in these kernels (crate::tune::Set): gate's and up's, and down's, as
/// "gate=16x1x512/w8,down=16x1x512/w8". The kernels take a piece's experts by expert where both are named; else the
/// kernels they took before do (the read's shapes, kquant_reads.rs, or kquant_rows' and kquant_kernels' as built).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Asked {
    pub gate: Option<Many>,
    pub down: Option<Many>,
}

impl Asked {
    /// Gate's and up's shape, then down's, where it names both.
    pub fn shapes(&self) -> Option<[Many; 2]> {
        Some([self.gate?, self.down?])
    }

    /// This one with `over`'s shapes in the place of its own of the same parts.
    pub fn merged(&self, over: &Asked) -> Asked {
        Asked { gate: over.gate.or(self.gate), down: over.down.or(self.down) }
    }

    /// Its entries, each as a list writes it.
    pub fn entries(&self) -> Vec<String> {
        [("gate", self.gate), ("down", self.down)].into_iter().filter_map(|(part, shape)| shape.map(|s| format!("{part}={s}"))).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.gate.is_none() && self.down.is_none()
    }

    /// What keeps a card of these limits from running a shape it names, if anything does.
    pub fn too_large(&self, limits: &wgpu::Limits) -> Option<String> {
        [self.gate, self.down].into_iter().flatten().find(|s| !s.runs_on(limits)).map(|s| format!("the experts by expert in {s} take {} threads a workgroup and {} bytes of workgroup memory, more than this card has", s.group, s.memory()))
    }

    /// KEYHOLE_KQ_MANY's: 0 for none, the kernels taken before; GATE,DOWN, or one shape for both, on any card and store of
    /// K-quants.
    pub fn switch(v: &str) -> Result<Asked, String> {
        if v == "0" {
            return Ok(Asked::default());
        }
        let (gate, down) = v.split_once(',').unwrap_or((v, v));
        Ok(Asked { gate: Some(gate.parse()?), down: Some(down.parse()?) })
    }
}

impl std::str::FromStr for Asked {
    type Err = String;
    /// "gate=SHAPE,down=SHAPE", either or both; "" for none.
    fn from_str(s: &str) -> Result<Asked, String> {
        let mut asked = Asked::default();
        for entry in s.split(',').map(str::trim).filter(|e| !e.is_empty()) {
            let shape = |text: &str| text.parse::<Many>().map_err(|e| format!("{entry}: {e}"));
            match entry.split_once('=') {
                Some(("gate", text)) if asked.gate.is_none() => asked.gate = Some(shape(text)?),
                Some(("down", text)) if asked.down.is_none() => asked.down = Some(shape(text)?),
                _ => return Err(format!("{entry}: an entry is gate=SHAPE or down=SHAPE, once each")),
            }
        }
        Ok(asked)
    }
}

impl std::fmt::Display for Asked {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.entries().join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shapes of a set read as they are written; a card's maker names AMD's on AMD's cards where gate and up are
    /// IQ4_XS, as the engine took them before a tune could name others; KEYHOLE_KQ_MANY's words as before.
    #[test]
    fn the_experts_by_expert_shapes_are_read_as_written() {
        let asked: Asked = "gate=16x1x256/w4,down=8x1x512/w8".parse().expect("a list");
        assert_eq!((asked.to_string().as_str(), asked.shapes()), ("gate=16x1x256/w4,down=8x1x512/w8", Some(["16x1x256/w4".parse().unwrap(), "8x1x512/w8".parse().unwrap()])));
        let gate: Asked = "gate=16x1x256/w4".parse().expect("one part");
        assert_eq!((gate.shapes(), gate.merged(&Asked::default()), Asked { gate: Some(AMD), down: Some(AMD) }.merged(&gate).to_string()), (None, gate, "gate=16x1x256/w4,down=16x1x512/w8".to_string()));
        assert!(["gate=16x1x500", "up=16x1x512/w8", "gate=16x1x512/w8,gate=16x1x256/w4"].iter().all(|bad| bad.parse::<Asked>().is_err()));
        let iq4xs = [[Kq::Iq4xs, Kq::Iq4xs, Kq::Q4k]; 40];
        let q5 = [[Kq::Q5k, Kq::Q5k, Kq::Q6k]; 40];
        assert_eq!((of_card(0x1002, &iq4xs).shapes(), of_card(0x1002, &q5).shapes(), of_card(0x10DE, &iq4xs).shapes(), of_card(0x1002, &[]).shapes()), (Some([AMD; 2]), None, None, None));
        assert_eq!((Asked::switch("0"), Asked::switch("16x1x256/w4").map(|a| a.shapes()), Asked::switch("16x1x256/w4,8x1x512/w8")), (Ok(Asked::default()), Ok(Some(["16x1x256/w4".parse().unwrap(); 2])), Ok(asked)));
        let small = wgpu::Limits { max_compute_invocations_per_workgroup: 256, max_compute_workgroup_size_x: 256, ..Default::default() };
        assert!(of_card(0x1002, &iq4xs).too_large(&small).is_some() && "gate=16x1x256/w4".parse::<Asked>().unwrap().too_large(&small).is_none());
    }
}

/// The shapes measured on an RX 7900 GRE by packing (`kbench xmany` on layer 20's picks of a routing trace, ms of the
/// matrix alone in pieces of 2,048): 16 pairs a column, the sums in 8 parts of a subgroup each, but gate and up in Q4_K
/// and Q5_K in 4 parts (UD-Q4_K_XL's Q4_K gate 1.825 ms in 4 parts and 3.322 in 8, UD-Q5_K_M's Q5_K 1.885 and 3.368; in 8
/// parts IQ4_XS's 1.626, Q6_K's 2.009 for 2.294 in 4; every down in 8, Q5_K's 1.693 for 1.885 in 4, Q6_K's 1.855 for
/// 1.916). The engine takes AMD alone (`of_card`); kbench xmany names these "amd".
pub fn amd(kind: Kq, part: usize) -> Many {
    match (kind, part) {
        (Kq::Q4k | Kq::Q5k, 0 | 1) => Many { group: 256, parts: 4, ..AMD },
        _ => AMD,
    }
}

/// AMD's shape (`of_card`).
pub const AMD: Many = Many { pairs: 16, per: 1, group: 512, parts: 8, alt: 0, fused: false, cut: 0 };

/// What the balance (qwen4/batch.rs `balance`) prices a pair of these kernels at on the GPU, ms, where they take a long
/// piece's experts (UD-IQ4_XS's on AMD's cards). UD-IQ4_XS's 100,000-token read at 131,072 (one run each, 5,551 experts
/// in VRAM): 1,727.9 tok/s at the price of the kernels before (0.00113, two runs), 1,782.43 at 0.0005 and 1,780.76 at
/// 0.0003 (`KEYHOLE_BALANCE_PRICES`).
pub const PAIR_MS: f64 = 0.0004;

/// The kernel's text for spec "KQ@COLS@SHAPE" (kbench isa xmany_...): iq4xs, q4k, q5k or q6k, rows of COLS inputs.
pub fn source_of(spec: &str) -> Option<String> {
    let mut it = spec.split('@');
    let kq = crate::kquant_reads::kind_named(it.next()?)?;
    let cols: usize = it.next()?.parse().ok()?;
    let shape: Many = it.next()?.parse().ok()?;
    Some(kernel(kq, cols, shape))
}

const HEAD: &str = r#"
override ROWS: u32;
override BLOCKS: u32;          // blocks of 256 weights in a row
override AT: u32;              // the matrix's vec4 in its expert
override UP: u32 = 0u;         // with `fused`, up's vec4 in its expert (gate's AT)

@group(0) @binding(0) var<storage, read> columns: array<vec4<u32>>;  // [column]: its expert's first vec4 in w, its first pair, its pairs, 0
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;        // [row of x][BLOCKS * 64]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;        // [pair][ROWS]
@group(0) @binding(4) var<storage, read> xrow: array<u32>;           // [pair]: its row of x

fn kept(a: f32, zero: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(a) | zero);
}

fn add(a: f32, b: f32, zero: u32) -> f32 {
    return kept(a + b, zero);
}
"#;

/// Vec4 v of a unit's input from its first one's, as the packings' `place` has it.
fn from(kq: Kq, v: usize) -> usize {
    kk::from_first(kq, v)
}

/// The kernel of a matrix in `kq` with rows of `cols` inputs in shape `s`: kquant_rows' bindings and constants (with
/// `fused`, UP too), dispatch (columns, ROWS / s.rows_a_group(), 1); a column's workgroups one after another.
pub fn kernel(kq: Kq, cols: usize, s: Many) -> String {
    let units = cols / 32;
    assert!(cols % 256 == 0 && (units % 32 == 0 || (units < 32 && units.is_power_of_two())), "rows of {cols} inputs");
    let w = s.parts;
    assert!(units.min(32) % w == 0, "{} sums a row in {w} parts", units.min(32));
    let (per, g) = (s.slots(), s.group);
    let rt = g / w; // threads a part: a row each
    let mut b = String::new();
    if w > 1 {
        b += &format!("var<workgroup> held: array<f32, {}>;\n\n", (w - 1) * per * s.round(s.pairs) * rt);
    }
    b += &format!("@compute @workgroup_size({g})\n");
    b += "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {\n";
    b += &format!("    let tiles = ROWS / {}u;\n", s.rows_a_group());
    b += "    let id = group.x + groups.x * group.y;\n    let column = columns[id / tiles];\n";
    b += &format!("    let part = lane / {rt}u;\n    let rl = lane % {rt}u;\n");
    match s.fused {
        true => b += &format!("    let row0 = id % tiles * {}u + rl;\n    let row1 = row0;\n    let m0 = column.x + AT;\n    let m1 = column.x + UP;\n", s.rows_a_group()),
        false => (0..per).for_each(|r| b += &format!("    let row{r} = id % tiles * {}u + {}u + rl;\n    let m{r} = column.x + AT;\n", s.rows_a_group(), r * rt)),
    }
    b += "    let first = column.y;\n    let n = column.z;\n    let zero = column.w; // 0\n    let none = bitcast<f32>(zero);\n";
    b += "    // the levels\n";
    match s.alt {
        0 => b += &body(kq, cols, s, s.pairs),
        alt => b += &format!("    if (n > {alt}u) {{\n{}    }} else {{\n{}    }}\n", body(kq, cols, s, s.pairs), body(kq, cols, s, alt)),
    }
    b += "}\n";
    // Workgroup memory is written before it is read (the levels by the first thread, the parts' sums by their own),
    // so it is not to be zeroed first (kquant_reads::uncleared).
    ["// workgroup memory as it was\n", &kk::with_decode(kq, &[HEAD, &b].concat())].concat()
}

/// The kernel's work for columns of `p` pairs, in a block of its own.
fn body(kq: Kq, cols: usize, s: Many, p: usize) -> String {
    let units = cols / 32;
    let sums = units.min(32); // a row's sums
    let reps = units.div_ceil(32); // units a sum
    let w = s.parts;
    let own = sums / w; // a thread's sums of a row
    let levels = own.trailing_zeros() as usize;
    let (per, g) = (s.slots(), s.group);
    let rt = g / w;
    // Every (row, pair) of a thread: r, t.
    let all: Vec<(usize, usize)> = (0..per).flat_map(|r| (0..p).map(move |t| (r, t))).collect();
    let each = |line: &dyn Fn(usize, usize) -> String| -> String { all.iter().map(|&(r, t)| line(r, t)).collect() };
    let pairs = |line: &dyn Fn(usize) -> String| -> String { (0..p).map(line).collect() };
    let rows = |line: &dyn Fn(usize) -> String| -> String { (0..per).map(line).collect() };
    // The unit of the thread's sum number i's rep r: j + 32 r, j = k + w (i's bits reversed).
    let unit_of = |i: &str, r: usize| match levels {
        0 => format!("k + {}u", 32 * r),
        _ => format!("k + {w}u * (reverseBits({i}) >> {}u) + {}u", 32 - levels, 32 * r),
    };
    let mut b = String::new();
    b += &pairs(&|t| format!("    let xb{t} = xrow[first + min({t}u, n - 1u)] * (BLOCKS * 64u);\n"));
    if s.cut & 2 != 0 {
        b += &pairs(&|t| format!("    let xs{t} = x[xb{t}];\n"));
    }
    if s.cut & 4 != 0 {
        b += &rows(&|r| format!("    let q0_{r} = unit(m{r}, ROWS, BLOCKS, row{r}, lane % 64u);\n"));
    }
    b += &each(&|r, t| format!("    var p{r}_{t} = none;\n"));
    for l in 0..levels {
        b += &each(&|r, t| format!("    var a{l}_{r}_{t} = none;\n"));
    }
    // Each part's threads in turn: k is then the same in all of a subgroup's threads, which the compiler knows, so
    // that it reads a pair's input once for the subgroup. The test goes through the zero it cannot know, so that it
    // does not take part (a thread's own) for k where the test holds.
    b += &format!("    for (var k = 0u; k < {w}u; k++) {{\n    if ((part ^ k) == zero) {{\n");
    b += &format!("    for (var i = 0u; i < {own}u; i++) {{\n");
    b += &each(&|r, t| format!("        p{r}_{t} = none;\n"));
    for rep in 0..reps {
        b += &format!("        {{\n            let u = {};\n            let at = place(u, 0u);\n", unit_of("i", rep));
        match s.cut & 4 {
            0 => b += &rows(&|r| format!("            let q{r} = unit(m{r}, ROWS, BLOCKS, row{r}, u);\n")),
            _ => b += &rows(&|r| format!("            let q{r} = q0_{r};\n")),
        }
        b += &pairs(&|t| format!("            let xu{t} = xb{t} + at;\n"));
        for v in 0..8 {
            b += "            {\n";
            b += &rows(&|r| match s.cut & 1 {
                0 => format!("                let w{r} = weights(q{r}, {v}u);\n"),
                _ => format!("                let w{r} = bitcast<vec4<f32>>(q{r}.q) * f32({v}u + 1u);\n"),
            });
            for t in 0..p {
                let xt = match s.cut & 2 {
                    0 => {
                        b += &format!("                let x{t} = x[xu{t} + {}u];\n", from(kq, v));
                        format!("x{t}")
                    }
                    _ => format!("xs{t}"),
                };
                b += &rows(&|r| format!("                p{r}_{t} = dot4(w{r}, {xt}, p{r}_{t});\n"));
            }
            b += "            }\n";
        }
        b += "        }\n";
    }
    b += &each(&|r, t| format!("        p{r}_{t} = kept(p{r}_{t}, zero);\n"));
    b += &halvings(&all, 0, levels);
    b += "    }\n    }\n    }\n";
    // Row r of pair t's total, as `total(r)` gives the expression (and the lines before it), written where it goes:
    // with `fused`, the activation of gate's and up's, as qwen4_kernels::many_act computes it.
    let write = |t: usize, total: &dyn Fn(usize) -> (String, String)| -> String {
        match s.fused {
            true => {
                let ((gate_lines, gate), (up_lines, up)) = (total(0), total(1));
                format!("{gate_lines}{up_lines}            if ({t}u < n) {{\n                let g = {gate};\n                y[(first + {t}u) * ROWS + row0] = g / (1.0 + exp(-g)) * {up};\n            }}\n")
            }
            false => (0..per)
                .map(|r| {
                    let (lines, value) = total(r);
                    format!("{lines}            if ({t}u < n) {{\n                y[(first + {t}u) * ROWS + row{r}] = {value};\n            }}\n")
                })
                .collect(),
        }
    };
    match w {
        1 => b += &(0..p).map(|t| format!("    {{\n{}    }}\n", write(t, &|r| (String::new(), format!("p{r}_{t}"))))).collect::<String>(),
        _ => {
            // Each part's sums but the first's into workgroup memory, then the first part's threads add each of their
            // outputs to the other parts' (k and k + w / 2 first, as the halvings of a row's 32 sums go on); `round`
            // pairs at a time.
            let round = s.round(p);
            let outs = per * round;
            for from in (0..p).step_by(round) {
                let these: Vec<usize> = (from..(from + round).min(p)).collect();
                let slot = |r: usize, t: usize| r * round + t - from;
                if from > 0 {
                    b += "    workgroupBarrier(); // the round before has been read\n";
                }
                let stores: String = these.iter().flat_map(|&t| (0..per).map(move |r| (r, t))).map(|(r, t)| format!("        held[((part - 1u) * {outs}u + {}u) * {rt}u + rl] = p{r}_{t};\n", slot(r, t))).collect();
                b += &format!("    if (part != 0u) {{\n{stores}    }}\n");
                b += "    workgroupBarrier();\n    if (part == 0u) {\n";
                for &t in &these {
                    let total = |r: usize| {
                        let mut lines = format!("            var s0_{r} = p{r}_{t};\n");
                        lines += &(1..w).map(|k| format!("            var s{k}_{r} = held[({}u * {outs}u + {}u) * {rt}u + rl];\n", k - 1, slot(r, t))).collect::<String>();
                        let mut half = w / 2;
                        while half > 0 {
                            lines += &(0..half).map(|k| format!("            s{k}_{r} = add(s{k}_{r}, s{}_{r}, zero);\n", k + half)).collect::<String>();
                            half /= 2;
                        }
                        (lines, format!("s0_{r}"))
                    };
                    b += &format!("        {{\n{}        }}\n", write(t, &total));
                }
                b += "    }\n";
            }
        }
    }
    b
}

/// What a thread does with each sum it has made (its `i`th in the halving's order): with an even number it waits
/// at a level, with an odd one it is added to the one that waits there and goes a level up (kquant_reads' `halvings`).
fn halvings(all: &[(usize, usize)], level: usize, levels: usize) -> String {
    if level == levels {
        return String::new();
    }
    let pad = "    ".repeat(level + 2);
    let wait: String = all.iter().map(|(r, t)| format!("{pad}    a{level}_{r}_{t} = p{r}_{t};\n")).collect();
    let join: String = all.iter().map(|(r, t)| format!("{pad}    p{r}_{t} = add(a{level}_{r}_{t}, p{r}_{t}, zero);\n")).collect();
    format!("{pad}if ((i & {}u) == 0u) {{\n{wait}{pad}}} else {{\n{join}{}{pad}}}\n", 1 << level, halvings(all, level + 1, levels))
}

/// Workgroups of `kernel` in y and z for a matrix of `rows` rows (x: the columns).
pub fn tiles(s: Many, rows: usize) -> [u32; 2] {
    [(rows / s.rows_a_group()) as u32, 1]
}
