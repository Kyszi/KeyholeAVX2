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
//! A short piece's columns are mostly such (75 positions pick an expert some two times each), a long one's few: a
//! shape's `alt` serves pieces shorter than a long one, and a long one takes the shape without it (`Many::whole`).
//!
//! **A dense matrix** for a run's positions in the same form (`dense`): a column is `pairs` positions in a row. A short
//! piece's tile of rows takes all of the run's columns one after another, so that its weights are read again while the
//! card's cache holds them (UD-IQ4_XS's attn_qkv_gate, 12,288 rows of 2,048 weights in Q5_K, a piece of 150: 9.8 T
//! multiply-adds a second so, 5.0 with a column's tiles of rows one after another); in a long piece the other way round is
//! faster for most products (`Way`, crate::mma::floats). Q8_0's rows have the form too, with sums of their own
//! (`dense_q8`), and a mixer's up product with the mixer's output behind it in one kernel (`mixer`).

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
    /// For a short run (`dense_short`): the units of its rows a thread asks for before it uses the first of them, its
    /// walk written out (0: one at a time, in a loop). All of them at once are asked for before the parts' turns.
    pub ahead: usize,
    /// For a short run (`dense_short`): the matrix lies turned in VRAM (kquant_kernels::turn).
    pub turned: bool,
}

impl Many {
    /// Rows of the matrix a workgroup takes.
    pub fn rows_a_group(&self) -> usize {
        self.per * self.group / self.parts
    }

    /// The shape without its copy for columns of few pairs, as a long piece takes it.
    pub fn whole(&self) -> Many {
        Many { alt: 0, ..*self }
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
    /// "16x1x512/w8": pairs a column, rows a thread, threads a workgroup; "/wPARTS", "/altN", "/aN", "/fused" and "/cutN"
    /// behind it.
    fn from_str(s: &str) -> Result<Many, String> {
        let bad = || format!("{s}: a shape is PAIRSxROWSxTHREADS, with /wPARTS, /altN, /fused (and a row a thread) and /cutN behind it");
        let mut parts = s.split('/');
        let sizes: Vec<usize> = parts.next().ok_or_else(bad)?.split('x').map(|n| n.parse().map_err(|_| bad())).collect::<Result<_, _>>()?;
        let [pairs, per, group] = sizes[..] else { return Err(bad()) };
        let mut many = Many { pairs, per, group, parts: 1, alt: 0, fused: false, cut: 0, ahead: 0, turned: false };
        for part in parts {
            match part {
                "fused" => many.fused = true,
                "t" => many.turned = true,
                _ if part.starts_with('w') => many.parts = part[1..].parse().map_err(|_| bad())?,
                _ if part.starts_with("alt") => many.alt = part[3..].parse().map_err(|_| bad())?,
                _ if part.starts_with('a') => many.ahead = part[1..].parse().ok().filter(|&n| n > 0).ok_or_else(bad)?,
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
        if self.ahead > 0 {
            write!(f, "/a{}", self.ahead)?;
        }
        if self.turned {
            f.write_str("/t")?;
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
/// up, down), where no tune and no switch says otherwise (crate::tune::Set::of_maker): on AMD's cards AMD's for every
/// store of K-quants or IQ4_XS, its long pieces' too where those go in f32
/// (crate::mma::Way::floats) or the card has no matrix units. On an RX 7900 GRE a read of 1,200 tokens in pieces of 150
/// then went at 1,078.08 and 1,077.18 tok/s for 1,027.71 and 1,025.30 with the read's shapes (kquant_reads.rs) on
/// UD-Q5_K_M and at 1,040.95 for 990.61 on UD-Q4_K_M; without the copy for columns of few pairs (`Many::alt`) such
/// pieces were 9% slower there than with the read's shapes, and UD-IQ4_XS alone took these kernels. In a packing below 4
/// bits (ISTA-DASLab's GSQ-RCO files, unsloth's of 1 to 3 bits), which the matrix units have no codes for, a pair of a
/// piece of 2,048 took 0.32 to 0.42 us in them for 0.96 to 1.13 in the kernels as built (GSQ-RCO-IQ2_S's twelve pairs of
/// packings, `kbench xmany`, KBENCH_GROUP, the same bits). Elsewhere none, the kernels they took before (NVIDIA's cards
/// not measured). KEYHOLE_KQ_MANY gives them itself (`Asked::switch`).
pub fn of_card(vendor: u32, kinds: &[[Kq; 3]]) -> Asked {
    match vendor == 0x1002 && !kinds.is_empty() {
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

    /// The shapes of a set read as they are written; a card's maker names AMD's on AMD's cards for any store of K-quants, a
    /// long piece's without its copy for columns of few pairs, on the same grid; KEYHOLE_KQ_MANY's words as before.
    #[test]
    fn the_experts_by_expert_shapes_are_read_as_written() {
        let asked: Asked = "gate=16x1x256/w4,down=8x1x512/w8".parse().expect("a list");
        assert_eq!((asked.to_string().as_str(), asked.shapes()), ("gate=16x1x256/w4,down=8x1x512/w8", Some(["16x1x256/w4".parse().unwrap(), "8x1x512/w8".parse().unwrap()])));
        let gate: Asked = "gate=16x1x256/w4".parse().expect("one part");
        assert_eq!((gate.shapes(), gate.merged(&Asked::default()), Asked { gate: Some(AMD), down: Some(AMD) }.merged(&gate).to_string()), (None, gate, "gate=16x1x256/w4,down=16x1x512/w8/alt3".to_string()));
        assert!(["gate=16x1x500", "up=16x1x512/w8", "gate=16x1x512/w8,gate=16x1x256/w4"].iter().all(|bad| bad.parse::<Asked>().is_err()));
        let iq4xs = [[Kq::Iq4xs, Kq::Iq4xs, Kq::Q4k]; 40];
        let q5 = [[Kq::Q5k, Kq::Q5k, Kq::Q6k]; 40];
        assert_eq!((of_card(0x1002, &iq4xs).shapes(), of_card(0x1002, &q5).shapes(), of_card(0x10DE, &iq4xs).shapes(), of_card(0x1002, &[]).shapes()), (Some([AMD; 2]), Some([AMD; 2]), None, None));
        assert_eq!((AMD.to_string().as_str(), AMD.whole().to_string().as_str(), tiles(AMD, 512)), ("16x1x512/w8/alt3", "16x1x512/w8", tiles(AMD.whole(), 512)));
        assert_eq!((Asked::switch("0"), Asked::switch("16x1x256/w4").map(|a| a.shapes()), Asked::switch("16x1x256/w4,8x1x512/w8")), (Ok(Asked::default()), Ok(Some(["16x1x256/w4".parse().unwrap(); 2])), Ok(asked)));
        let small = wgpu::Limits { max_compute_invocations_per_workgroup: 256, max_compute_workgroup_size_x: 256, ..Default::default() };
        assert!(of_card(0x1002, &iq4xs).too_large(&small).is_some() && "gate=16x1x256/w4".parse::<Asked>().unwrap().too_large(&small).is_none());
    }
}

/// AMD's shape (`of_card`), measured on an RX 7900 GRE (`kbench xmany` on layer 20's picks of a routing trace): 16 pairs a
/// column, the sums in 8 parts of a subgroup each, and a copy for columns of up to three pairs. A pair of gate, up, the
/// activation and down took 0.297 us so in a piece of 2,048 on UD-IQ4_XS, 0.312 on UD-Q4_K_M's Q4_K and Q5_K (a piece of
/// 1,024), 0.335 on UD-Q5_K_M and 0.340 on UD-Q6_K_XL.
pub const AMD: Many = Many { pairs: 16, per: 1, group: 512, parts: 8, alt: 3, fused: false, cut: 0, ahead: 0, turned: false };

/// The pieces that take a shape without its copy for columns of few pairs (`Many::whole`): of this many positions and
/// more. On an RX 7900 GRE the copy saved 14% of a pair's time in pieces of 75 positions, 10% of 150 and 300 and none of
/// 512, and cost 2% of 1,024 and 2,048 (`kbench xmany`, KBENCH_COUNTS).
pub const LONG: usize = 1024;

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
"#;

/// A sum the compiler makes before it goes on, and the sum of two such.
const KEPT: &str = r#"
fn kept(a: f32, zero: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(a) | zero);
}

fn add(a: f32, b: f32, zero: u32) -> f32 {
    return kept(a + b, zero);
}
"#;

/// The bindings of a dense matrix's product for a run's positions: kquant_kernels::product's.
const RUN: &str = r#"
override ROWS: u32;
override BLOCKS: u32;          // blocks of 256 weights in a row

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;        // [position][BLOCKS * 64]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;        // [position][a row's elements]
"#;

/// The bindings of a mixer's up product and output in one: kquant_reads::mixer_up's.
const MIXER: &str = r#"
override ROWS: u32;            // 4 D
override BLOCKS: u32;          // blocks of 256 weights in a row
override D: u32;               // a stream's width

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;        // [position][BLOCKS * 64]: the low-rank step's
@group(0) @binding(3) var<storage, read_write> h: array<f32>;        // [position][D]: the mixer's output
@group(0) @binding(4) var<storage, read> normed: array<f32>;         // [position][4][D]: the normed streams
"#;

/// Q8_0 as the engine holds it (every row's codes, then the blocks' fp16 scales), in the packings' form
/// (kquant_kernels.rs): a unit is a block of 32 weights.
const Q8: &str = r#"
struct Unit {
    a: vec4<u32>,  // the block's first 16 codes, and its last
    b: vec4<u32>,
    d: f32,        // its scale
    m: f32,        // and -128 times it
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let k = r * blocks * 8u + u;
    let d = unpack2x16float(w[m + rows * blocks * 16u + k / 8u][k % 8u / 2u])[k % 2u];
    return Unit(w[m + k * 2u], w[m + k * 2u + 1u], d, d * -128.0);
}

// The unit's weights 4i to 4i + 3, each its scale times its code, exact: the code and 128 as a byte, less 128 scales in
// the same fused operation.
fn weights(n: Unit, i: u32) -> vec4<f32> {
    let c = select(n.a, n.b, i >= 4u)[i % 4u] ^ 0x80808080u;
    return fma(vec4<f32>(n.d), vec4<f32>(unpack4xU8(c)), vec4<f32>(n.m));
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// What a matrix's weights are packed in.
#[derive(Clone, Copy)]
enum Packed {
    Kq(Kq),
    Q8,
}

impl Packed {
    /// Vec4 v of a unit's input from its first one's, as the packing's `place` has it.
    fn from(self, v: usize) -> usize {
        match self {
            Packed::Kq(kq) => kk::from_first(kq, v),
            Packed::Q8 => v,
        }
    }

    /// `text` with the packing's decoding before it.
    fn decoded(self, text: &str) -> String {
        match self {
            Packed::Kq(kq) => kk::with_decode(kq, text),
            Packed::Q8 => [crate::qwen4_kernels::POS, kk::DOT4, Q8, text].concat(),
        }
    }
}

/// How a dense matrix's product goes over a run (`dense`): the same bits in every way.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Way {
    /// A column of positions takes all the tiles of rows one after another, not a tile of rows the columns.
    pub by_column: bool,
    /// Each position's input at an address of its own in the scalar registers, as the experts' pairs have theirs, not at
    /// constant steps from the column's first.
    pub apart: bool,
    /// For a short run (`dense_short`): a column's positions past the run's last are that one again, so that a run may be
    /// shorter than a column.
    pub few: bool,
}

/// Whose sums a kernel makes.
#[derive(Clone, Copy)]
enum Of {
    /// The experts by expert: a column's pairs are `columns`' and each one's row of x `xrow`'s.
    Experts,
    /// A dense matrix's rows for a run's positions, written from element `at` on of a position's `row`.
    Run { row: usize, at: usize, way: Way },
    /// A mixer's up product and its output in one, for a run's positions.
    Mixer { way: Way },
}

/// The kernel of a matrix in `kq` with rows of `cols` inputs in shape `s`: kquant_rows' bindings and constants (with
/// `fused`, UP too), dispatch (columns, ROWS / s.rows_a_group(), 1); a column's workgroups one after another.
pub fn kernel(kq: Kq, cols: usize, s: Many) -> String {
    let w = s.parts;
    let (per, g) = (s.slots(), s.group);
    let rt = g / w; // threads a part: a row each
    let mut b = format!("    let tiles = ROWS / {}u;\n", s.rows_a_group());
    b += "    let id = group.x + groups.x * group.y;\n    let column = columns[id / tiles];\n";
    b += &format!("    let part = lane / {rt}u;\n    let rl = lane % {rt}u;\n");
    match s.fused {
        true => b += &format!("    let row0 = id % tiles * {}u + rl;\n    let row1 = row0;\n    let m0 = column.x + AT;\n    let m1 = column.x + UP;\n", s.rows_a_group()),
        false => (0..per).for_each(|r| b += &format!("    let row{r} = id % tiles * {}u + {}u + rl;\n    let m{r} = column.x + AT;\n", s.rows_a_group(), r * rt)),
    }
    b += "    let first = column.y;\n    let n = column.z;\n    let zero = column.w; // 0\n    let none = bitcast<f32>(zero);\n";
    written(Packed::Kq(kq), cols, s, Of::Experts, &b)
}

/// The product of a dense matrix in `kq`, rows of `cols`, for a run of `s.pairs` positions or more, in this form:
/// kquant_kernels::product's bindings, constants and bits, its rows written from element `at` on of a position's `row`
/// elements. The run's last column of positions ends at its last position (it computes some of the column before it
/// again, the same numbers), so that no position past the run is read. Dispatch `dense_grid`.
pub fn dense(kq: Kq, cols: usize, s: Many, row: usize, at: usize, way: Way) -> String {
    dense_of(Packed::Kq(kq), cols, s, row, at, way)
}

/// `dense` for a run of up to `s.pairs` positions, or of any number in columns of so many: a position past the run's last
/// is computed as that one again, and written there again. Its rows are written where kquant_kernels::product writes
/// them (kquant_wide::into moves them). Dispatch `dense_grid`, its x the run's positions over a column's.
pub fn dense_short(kq: Kq, cols: usize, s: Many) -> String {
    let source = dense_of(Packed::Kq(kq), cols, s, 0, 0, Way { few: true, ..Way::default() });
    if s.turned { kk::turned(kq, source) } else { source }
}

/// Where `dense_short` writes a row's sum, behind its position (kquant_wide::into).
pub const SHORT_PLACE: &str = " * ROWS + 0u + row";

/// `dense` for a matrix in Q8_0, laid out as qwen4_kernels::q8's is (BLOCKS: of 256 weights). Not a step's bits: its rows'
/// sums are made as a K-quant's are, 32 of whole blocks in order, each weight its scale times its code, where a step's
/// are 64 of four weights each with the scale after them (which in this form was slower than the read's shapes,
/// docs/negative-results.md).
pub fn dense_q8(cols: usize, s: Many, row: usize, at: usize, way: Way) -> String {
    dense_of(Packed::Q8, cols, s, row, at, way)
}

fn dense_of(packed: Packed, cols: usize, s: Many, row: usize, at: usize, way: Way) -> String {
    let rt = s.group / s.parts;
    // A row past the end is computed again as the last, and written there again.
    let rows: String = (0..s.per).map(|r| format!("    let row{r} = min(tile * {}u + {}u + rl, ROWS - 1u);\n    let m{r} = 0u;\n", s.rows_a_group(), r * rt)).collect();
    let place = run_place(cols, s, way, &format!("(ROWS + {}u) / {}u", s.rows_a_group() - 1, s.rows_a_group()), &rows);
    written(packed, cols, s, Of::Run { row, at, way }, &place)
}

/// Where a workgroup of a run's kernel is: its tile of rows of `tiles`, its column of positions, its rows (`rows`).
fn run_place(cols: usize, s: Many, way: Way, tiles: &str, rows: &str) -> String {
    assert!(s.alt == 0 && !s.fused, "{s} for a dense matrix: its columns are full");
    let mut b = format!("    let tiles = {tiles};\n");
    b += match way.by_column {
        false => "    let tile = group.y + 256u * group.z;\n    let ptile = group.x;\n    if (tile >= tiles) {\n        return;\n    }\n",
        true => "    let l = group.x + groups.x * (group.y + 256u * group.z);\n    if (l >= groups.x * tiles) {\n        return;\n    }\n    let tile = l % tiles;\n    let ptile = l / tiles;\n",
    };
    b += &format!("    let part = lane / {rt}u;\n    let rl = lane % {rt}u;\n", rt = s.group / s.parts);
    b += rows;
    if way.few {
        b += &format!("    let first = ptile * {}u;\n    let zero = pp.count >> 24u; // 0\n    let none = bitcast<f32>(zero);\n", s.pairs);
        return b + &(0..s.pairs).map(|t| format!("    let pos{t} = min(first + {t}u, pp.count - 1u);\n")).collect::<String>();
    }
    b + &format!("    let first = min(ptile * {p}u, pp.count - {p}u);\n    let xbase = first * {}u;\n    let zero = pp.count >> 24u; // 0\n    let none = bitcast<f32>(zero);\n", cols / 4, p = s.pairs)
}

/// Workgroups of `dense` for a matrix of `rows` rows: the positions a column takes, then y and z.
pub fn dense_grid(s: Many, rows: usize) -> [u32; 3] {
    let tiles = rows.div_ceil(s.rows_a_group());
    [s.pairs as u32, tiles.min(256) as u32, tiles.div_ceil(256) as u32]
}

/// A mixer's up product (ROWS = 4 D rows of `low` weights in `kq`) and its output in one kernel, for a run of `s.pairs`
/// positions or more: every word that `dense` and then qwen4_kernels::combine write. kquant_reads::mixer_up's bindings
/// and constants. A workgroup takes the four streams' rows of a quarter as many elements: their gates go through
/// workgroup memory, and then each thread adds up one output. Dispatch `mixer_grid`.
pub fn mixer(kq: Kq, low: usize, s: Many, way: Way) -> String {
    mixer_of(Packed::Kq(kq), low, s, way)
}

/// `mixer` of an up product in Q8_0: every word that `dense_q8` and then qwen4_kernels::combine write.
pub fn mixer_q8(low: usize, s: Many, way: Way) -> String {
    mixer_of(Packed::Q8, low, s, way)
}

fn mixer_of(packed: Packed, low: usize, s: Many, way: Way) -> String {
    assert!(s.per == 1 && s.rows_a_group() % 4 == 0, "{s} for a mixer's up product and output: a row a thread, a multiple of four a workgroup");
    let e = s.rows_a_group() / 4; // elements a workgroup
    // An element past the end is computed again as the last, not written.
    let rows = format!("    let row0 = min(tile * {e}u + rl % {e}u, D - 1u) + rl / {e}u * D;\n    let m0 = 0u;\n");
    let place = run_place(low, s, way, &format!("(D + {}u) / {e}u", e - 1), &rows);
    written(packed, low, s, Of::Mixer { way }, &place)
}

/// Workgroups of `mixer` for streams of `d` elements: the positions a column takes, then y and z.
pub fn mixer_grid(s: Many, d: usize) -> [u32; 3] {
    dense_grid(s, d.next_multiple_of(s.rows_a_group() / 4) * 4)
}

/// Bytes of workgroup memory of `mixer`: the product's, and the gates.
pub fn mixer_memory(s: Many) -> usize {
    s.memory() + s.pairs * s.rows_a_group() * 4
}

/// A kernel's text: `place` finds a workgroup's rows (`row0`, ...), each one's matrix (`m0`, ...), its pairs (`first`,
/// and by expert `n`) and a zero the compiler cannot know.
fn written(packed: Packed, cols: usize, s: Many, of: Of, place: &str) -> String {
    let units = cols / 32;
    assert!(cols % 256 == 0 && (units % 32 == 0 || (units < 32 && units.is_power_of_two())), "rows of {cols} inputs");
    let w = s.parts;
    assert!(units.min(32) % w == 0, "{} sums a row in {w} parts", units.min(32));
    let (per, g) = (s.slots(), s.group);
    let rt = g / w;
    let mut b = String::new();
    if w > 1 {
        b += &format!("var<workgroup> held: array<f32, {}>;\n\n", (w - 1) * per * s.round(s.pairs) * rt);
    }
    if let Of::Mixer { .. } = of {
        b += &format!("var<workgroup> gates: array<f32, {}>; // [position of the column][stream][element]\n\n", s.pairs * rt);
    }
    b += &format!("@compute @workgroup_size({g})\n");
    let few = matches!(of, Of::Run { way: Way { few: true, .. }, .. });
    let grid = if few { "" } else { "@builtin(num_workgroups) groups: vec3<u32>, " }; // (qwen4_kernels::joined takes no kernel that asks for it)
    b += &format!("fn main(@builtin(workgroup_id) group: vec3<u32>, {grid}@builtin(local_invocation_index) lane: u32) {{\n");
    b += place;
    b += "    // the levels\n";
    match s.alt {
        0 => b += &body(packed, cols, s, s.pairs, of),
        alt => b += &format!("    if (n > {alt}u) {{\n{}    }} else {{\n{}    }}\n", body(packed, cols, s, s.pairs, of), body(packed, cols, s, alt, of)),
    }
    b += "}\n";
    let head = match of {
        Of::Experts => HEAD,
        Of::Run { .. } => RUN,
        Of::Mixer { .. } => MIXER,
    };
    // Workgroup memory is written before it is read (the levels by the first thread, the parts' sums by their own),
    // so it is not to be zeroed first (kquant_reads::uncleared).
    ["// workgroup memory as it was\n", &packed.decoded(&[head, KEPT, &b].concat())].concat()
}

/// The kernel's work for columns of `p` pairs, in a block of its own.
fn body(packed: Packed, cols: usize, s: Many, p: usize, of: Of) -> String {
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
    // Where each pair's input is at an address of its own: not at constant steps from the column's first.
    let steps = matches!(of, Of::Run { way: Way { apart: false, few: false, .. }, .. } | Of::Mixer { way: Way { apart: false, .. } });
    // The part's number as a sum's unit takes it. Q4_K's and Q5_K's inputs lie apart by the unit's place in its block of
    // eight (`place`), which in 8 parts is the part's alone: the driver then took each pair's address with it out of the loop
    // over the sums, 16 more in the scalar registers, and put aside what it had read (319 times where Q5_K's gate in 4
    // parts did 35, by its machine code). An OR with the sum's number and the zero keeps it in the loop: UD-Q5_K_M's gate in
    // a piece of 1,024 0.884 ms for 1.681, UD-Q4_K_M's Q4_K gate 0.846 for 2.206 (`kbench xmany`). Not for the other
    // packings, 1 to 6% slower by it.
    let part = match packed {
        Packed::Kq(Kq::Q4k | Kq::Q5k) if !steps && reps > 1 => "(k | (i & zero))",
        _ => "k",
    };
    // The unit of the thread's sum number i's rep r: j + 32 r, j = k + w (i's bits reversed).
    let unit_of = |r: usize| match levels {
        0 => format!("k + {}u", 32 * r),
        _ => format!("{part} + {w}u * (reverseBits(i) >> {}u) + {}u", 32 - levels, 32 * r),
    };
    let mut b = String::new();
    // Where a pair's input of the unit at `at` begins.
    let input = |t: usize| match steps {
        true => format!("xbase + at + {}u", t * cols / 4),
        false => format!("xb{t} + at"),
    };
    match of {
        Of::Experts => b += &pairs(&|t| format!("    let xb{t} = xrow[first + min({t}u, n - 1u)] * (BLOCKS * 64u);\n")),
        Of::Run { way: Way { few: true, .. }, .. } => b += &pairs(&|t| format!("    let xb{t} = pos{t} * {}u;\n", cols / 4)),
        // Through the zero, so that the compiler does not find the step from one to the next.
        Of::Run { .. } | Of::Mixer { .. } if !steps => b += &pairs(&|t| format!("    let xb{t} = (xbase + {}u) | zero;\n", t * cols / 4)),
        Of::Run { .. } | Of::Mixer { .. } => {}
    }
    if s.cut & 2 != 0 {
        b += &pairs(&|t| format!("    let xs{t} = x[{}];\n", input(t).replace(" + at", "")));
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
    let turns = format!("    for (var k = 0u; k < {w}u; k++) {{\n    if ((part ^ k) == zero) {{\n");
    if s.ahead > 0 {
        assert!(matches!(of, Of::Run { way: Way { few: true, .. }, .. }), "{s}: units asked for ahead, in a short run's product alone");
        b += &written_out(packed, cols, s, p, &all, &turns);
    }
    let looped = b.len();
    b += &turns;
    b += &format!("    for (var i = 0u; i < {own}u; i++) {{\n");
    b += &each(&|r, t| format!("        p{r}_{t} = none;\n"));
    for rep in 0..reps {
        b += &format!("        {{\n            let u = {};\n            let at = place(u, 0u);\n", unit_of(rep));
        match s.cut & 4 {
            0 => b += &rows(&|r| format!("            let q{r} = unit(m{r}, ROWS, BLOCKS, row{r}, u);\n")),
            _ => b += &rows(&|r| format!("            let q{r} = q0_{r};\n")),
        }
        b += &pairs(&|t| format!("            let xu{t} = {};\n", input(t)));
        for v in 0..8 {
            b += "            {\n";
            b += &rows(&|r| match s.cut & 1 {
                0 => format!("                let w{r} = weights(q{r}, {v}u);\n"),
                _ => format!("                let w{r} = bitcast<vec4<f32>>(q{r}.q) * f32({v}u + 1u);\n"),
            });
            for t in 0..p {
                let xt = match s.cut & 2 {
                    0 => {
                        b += &format!("                let x{t} = x[xu{t} + {}u];\n", packed.from(v));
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
    if s.ahead > 0 {
        b.truncate(looped); // written out above
    }
    // Row r of pair t's total, as `total(r)` gives the expression (and the lines before it), written where it goes:
    // with `fused`, the activation of gate's and up's, as qwen4_kernels::many_act computes it.
    let write = |t: usize, total: &dyn Fn(usize) -> (String, String)| -> String {
        if let Of::Run { row, at, way } = of {
            return (0..per)
                .map(|r| {
                    let (lines, value) = total(r);
                    if way.few {
                        return format!("{lines}            y[pos{t}{SHORT_PLACE}{r}] = {value};\n");
                    }
                    format!("{lines}            y[(first + {t}u) * {row}u + {at}u + row{r}] = {value};\n")
                })
                .collect();
        }
        if let Of::Mixer { .. } = of {
            let (lines, value) = total(0);
            return format!("{lines}            gates[{}u + rl] = 1.0 / (1.0 + exp(-{value}));\n", t * rt);
        }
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
    if let Of::Mixer { .. } = of {
        // COMBINE's sum of an element's four streams, an output a thread.
        let e = rt / 4;
        b += &format!("    workgroupBarrier();\n    let o = lane / {e}u; // the thread's position of the column\n    let r0 = tile * {e}u + lane % {e}u; // and its element\n");
        b += &format!("    if (o < {p}u && r0 < D) {{\n        var sum = 0.0;\n");
        for st in 0..4 {
            b += &format!("        sum = fma(gates[o * {rt}u + {}u + lane % {e}u], normed[((first + o) * 4u + {st}u) * D + r0], sum);\n", st * e);
        }
        b += "        h[(first + o) * D + r0] = sum / 4.0;\n    }\n";
    }
    b
}

/// `body`'s sums with a thread's walk over its rows' units written out, `Many::ahead` units asked for before the first of
/// them is used: the same fused multiply-adds and additions in the same order.
fn written_out(packed: Packed, cols: usize, s: Many, p: usize, all: &[(usize, usize)], turns: &str) -> String {
    let units = cols / 32;
    let (sums, reps, w) = (units.min(32), units.div_ceil(32), s.parts);
    let own = sums / w;
    let levels = own.trailing_zeros() as usize;
    // The thread's units in their order: its sum, and the unit's place from the part's number.
    let walk: Vec<(usize, usize)> = (0..own).flat_map(|i| (0..reps).map(move |rep| (i, w * if levels == 0 { 0 } else { i.reverse_bits() >> (usize::BITS as usize - levels) } + 32 * rep))).collect();
    let every = s.ahead >= walk.len();
    let ask = |b: &mut String, n: usize, part: &str| (0..s.per).for_each(|r| *b += &format!("            let q{n}_{r} = unit(m{r}, ROWS, BLOCKS, row{r}, {part} + {}u);\n", walk[n].1));
    let mut b = String::new();
    if every {
        (0..walk.len()).for_each(|n| ask(&mut b, n, "part"));
    }
    b += turns;
    for from in (0..walk.len()).step_by(s.ahead) {
        let these = from..(from + s.ahead).min(walk.len());
        b += "        {\n";
        if !every {
            these.clone().for_each(|n| ask(&mut b, n, "k"));
        }
        for n in these {
            let (i, off) = walk[n];
            if n % reps == 0 {
                all.iter().for_each(|(r, t)| b += &format!("            p{r}_{t} = none;\n"));
            }
            b += &format!("            {{\n            let at = place(k + {off}u, 0u);\n");
            for v in 0..8 {
                b += "            {\n";
                (0..s.per).for_each(|r| b += &format!("                let w{r} = weights(q{n}_{r}, {v}u);\n"));
                for t in 0..p {
                    b += &format!("                let x{t} = x[xb{t} + at + {}u];\n", packed.from(v));
                    (0..s.per).for_each(|r| b += &format!("                p{r}_{t} = dot4(w{r}, x{t}, p{r}_{t});\n"));
                }
                b += "            }\n";
            }
            b += "            }\n";
            if n % reps == reps - 1 {
                all.iter().for_each(|(r, t)| b += &format!("            p{r}_{t} = kept(p{r}_{t}, zero);\n"));
                // The sum waits at its level, or is added to the one that waits there and goes a level up (`halvings`).
                let mut level = 0;
                while level < levels && i >> level & 1 == 1 {
                    all.iter().for_each(|(r, t)| b += &format!("            p{r}_{t} = add(a{level}_{r}_{t}, p{r}_{t}, zero);\n"));
                    level += 1;
                }
                if level < levels {
                    all.iter().for_each(|(r, t)| b += &format!("            a{level}_{r}_{t} = p{r}_{t};\n"));
                }
            }
        }
        b += "        }\n";
    }
    b + "    }\n    }\n"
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
