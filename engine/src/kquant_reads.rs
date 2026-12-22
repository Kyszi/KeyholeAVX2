//! The kernels of a read that compute several rows from each fetch of the input: the fixed products of
//! a batch in the K-quants, IQ4_XS and Q8_0, and a piece's K-quant experts by expert. Which a load takes
//! is the card's own choice for the file's packings (`of_card`), a tune's (crate::tune) or KEYHOLE_READ_SHAPES': a
//! value of the loaded model (crate::tune::Set).
//!
//! An RTX 3090 fetches 468 G vec4 a second where the 32 threads of a subgroup fetch one vec4 or 32 in
//! a row, 437 where eight neighbours share one, and 60 where each thread fetches 128 bytes from the
//! next (`kbench card`). A K-quant's row is cut into units of 32 weights, 128 bytes of input each, and
//! kquant_kernels' products give each thread a unit: the slowest way. So a shape (`Reads`) says how
//! many threads a row has, how many rows and positions each takes from one fetch, and how a
//! subgroup's threads lie over the input (`Share`).
//!
//! **The same bits.** A K-quant's row is 32 sums, sum j of the units j, j + 32, ... in order, then
//! added by halves: j and j + 16, then 8, 4, 2 and 1 on. (Q8_0's: 64 sums, j of the words j, j + 64,
//! ..., begun at the word the row's walk begins at; 32 on first.) Here thread k of P holds the sums k,
//! k + P, ... and makes them in the order of the halving (k, k + 16, k + 8, k + 24, ...), so that one
//! sum a level waits for its partner in registers and not all of them; the last halvings, between a
//! row's threads, go through workgroup memory. Every sum adds the terms it added in the order it added
//! them. Two things keep a compiler from another order: a sum starts from a zero it cannot know, as
//! from a 0.0 it knows it groups the first product's factors as it likes; and a sum goes through an OR
//! with that zero before it is added to another (`kept`), as it may fold the add into the sum's last
//! fused multiply-add otherwise.

use crate::kquant_kernels as kk;
use crate::kquant_many::{self, Many};
use crate::kquants::Kq;
use crate::qwen4_kernels as k;

/// How the threads of a subgroup of 32 lie over the input.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Share {
    /// Neighbours fetch the same: the 32 / threads that hold the same sums of different rows lie beside each other.
    Near,
    /// A row's threads lie beside each other, as kquant_kernels' do: what is the same comes again every `threads` threads.
    Apart,
    /// The input goes into workgroup memory first, fetched in a row and once for all the workgroup's
    /// rows, `threads` units at a time; a row's threads lie beside each other and read it there.
    Staged,
}

/// A shape.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Reads {
    /// Threads a row, a power of two.
    pub threads: usize,
    /// Rows a thread takes from each fetch.
    pub rows: usize,
    /// Positions (by expert: pairs a column) a thread takes with each weight it decodes.
    pub positions: usize,
    /// Threads a workgroup.
    pub group: usize,
    pub share: Share,
    /// The next sum's weights fetched before the present one's are used.
    pub ahead: bool,
    /// Codes made floats by putting them under an exponent and subtracting, not by a conversion: the same values.
    pub exponent: bool,
    /// A row's sums in so many parts, a subgroup or more of the workgroup each, a thread a row in every one: the form of
    /// the experts by expert's kernels (kquant_many::dense), of a K-quant's fixed product. 1: not in parts.
    pub parts: usize,
    /// The fewest positions of a piece it serves, of a K-quant's fixed product; shorter ones take the kernel as built. A
    /// workgroup computes all its `positions` though a piece ends inside them.
    pub from: usize,
}

impl std::str::FromStr for Reads {
    type Err = String;
    /// "4x2x8": threads a row, rows a thread, positions; then, each optional, "g128" the threads a
    /// workgroup (64), "/apart" or "/staged" (`Share`), "/ahead", "/exp", "/w8" (`Reads::parts`; a thread a row, one row a
    /// thread) and "/from48" (`Reads::from`; with /w8 its positions or more, as its columns are full).
    fn from_str(s: &str) -> Result<Reads, String> {
        let bad = || format!("{s}: a shape is THREADSxROWSxPOSITIONS, with gGROUP, /apart, /staged, /ahead, /exp, /wPARTS (then 1x1xPOSITIONS and /from of as many or more) and /fromN behind it");
        let mut parts = s.split('/');
        let head = parts.next().ok_or_else(bad)?;
        let (sizes, group) = head.split_once('g').unwrap_or((head, "64"));
        let sizes: Vec<usize> = sizes.split('x').map(|n| n.parse().map_err(|_| bad())).collect::<Result<_, _>>()?;
        let [threads, rows, positions] = sizes[..] else { return Err(bad()) };
        let mut shape = Reads { threads, rows, positions, group: group.parse().map_err(|_| bad())?, share: Share::Near, ahead: false, exponent: false, parts: 1, from: 0 };
        for part in parts {
            match part {
                "apart" => shape.share = Share::Apart,
                "staged" => shape.share = Share::Staged,
                "ahead" => shape.ahead = true,
                "exp" => shape.exponent = true,
                _ if part.starts_with('w') => shape.parts = part[1..].parse().ok().filter(|&n: &usize| n > 1).ok_or_else(bad)?,
                _ => shape.from = part.strip_prefix("from").and_then(|n| n.parse().ok()).ok_or_else(bad)?,
            }
        }
        if shape.parts > 1 {
            // What kquant_many takes, and a run of its positions at least (`kquant_many::dense`).
            let plain = (threads, rows, shape.share, shape.ahead, shape.exponent) == (1, 1, Share::Near, false, false);
            return if plain && shape.from >= positions && shape.many().to_string().parse::<Many>().is_ok() { Ok(shape) } else { Err(bad()) };
        }
        let whole = threads.is_power_of_two() && threads <= 64 && rows.is_power_of_two() && positions.is_power_of_two() && rows * positions <= 64;
        match whole && shape.group.is_power_of_two() && (32..=1024).contains(&shape.group) && shape.group >= threads {
            true => Ok(shape),
            false => Err(bad()),
        }
    }
}

impl std::fmt::Display for Reads {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}x{}x{}", self.threads, self.rows, self.positions)?;
        if self.group != 64 {
            write!(f, "g{}", self.group)?;
        }
        f.write_str(match self.share {
            Share::Near => "",
            Share::Apart => "/apart",
            Share::Staged => "/staged",
        })?;
        f.write_str(if self.ahead { "/ahead" } else { "" })?;
        f.write_str(if self.exponent { "/exp" } else { "" })?;
        if self.parts > 1 {
            write!(f, "/w{}", self.parts)?;
        }
        match self.from {
            0 => Ok(()),
            from => write!(f, "/from{from}"),
        }
    }
}

impl Reads {
    /// Rows of the matrix a workgroup takes.
    pub fn rows_a_group(&self) -> usize {
        self.group / self.threads * self.rows / self.parts
    }

    /// The shape for pieces of `from` positions and more; in parts, of its own positions at the least.
    pub fn serving(self, from: usize) -> Reads {
        Reads { from: if self.parts > 1 { from.max(self.positions) } else { from }, ..self }
    }

    /// With `parts`, the shape as kquant_many has it.
    fn many(&self) -> Many {
        Many { pairs: self.positions, per: self.rows, group: self.group, parts: self.parts, alt: 0, fused: false, cut: 0, ahead: 0, turned: false }
    }

    /// Whether it serves a K-quant's (or IQ4_XS's) rows of `cols` weights.
    pub fn fits(&self, cols: usize) -> bool {
        let units = cols / 32;
        cols % 256 == 0 && (units % 32 == 0 || (units < 32 && units.is_power_of_two())) && self.threads.max(self.parts) <= units.min(32)
    }

    /// Whether it serves Q8_0 rows of `cols` weights, whose threads fetch the input in a row as they are.
    pub fn fits_q8(&self, cols: usize) -> bool {
        cols % 256 == 0 && cols >= 256 && self.share == Share::Near && !self.ahead && self.parts == 1
    }

    /// Vec4 of workgroup memory: the staged input, then in its place the sums of a row's threads.
    fn held(&self) -> usize {
        let staged = if self.share == Share::Staged { self.positions * self.threads * 8 } else { 0 };
        let sums = if self.threads > 1 { (self.rows * self.positions).div_ceil(4) * self.group } else { 0 };
        staged.max(sums)
    }

    /// Bytes of workgroup memory, IQ4_XS's levels with it: a card has a limit to it.
    pub fn memory(&self) -> usize {
        if self.parts > 1 { self.many().memory() } else { 16 * self.held() + 64 }
    }

    /// Whether a card with these limits can run it.
    pub fn runs_on(&self, limits: &wgpu::Limits) -> bool {
        self.memory() <= limits.max_compute_workgroup_storage_size as usize && self.group <= limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) as usize
    }
}

/// KEYHOLE_READ_SHAPES: shapes by what they serve, as "q5k=4x2x8,q8@512=16x4x8,gate=1x2x8,down=1x4x8".
/// q4k, q5k, q6k, iq4xs and q8 are the fixed products of a batch in those packings, with @COLS of rows
/// of so many weights alone (before one without); gate the experts' gate and up by expert and down
/// their down. What it does not name stays as built, and with `built=N` so do the experts by expert of
/// pieces of N positions and more. 0: everything as built. KIND=built names a kernel as built, which matters
/// where a tune's entries go over a card's own (`merged`).
#[derive(Clone, Debug, Default)]
pub struct Asked {
    shapes: Vec<(String, Option<usize>, Option<Reads>)>, // None: as built
    /// From how many positions on a piece's experts by expert are as built.
    pub built: Option<usize>,
}

impl std::str::FromStr for Asked {
    type Err = String;
    fn from_str(s: &str) -> Result<Asked, String> {
        let mut asked = Asked { shapes: vec![], built: None };
        for one in s.split(',').filter(|one| !one.is_empty()) {
            let (what, shape) = one.split_once('=').ok_or_else(|| format!("{one}: KIND=SHAPE"))?;
            if what == "built" {
                asked.built = Some(shape.parse().map_err(|_| format!("{one}: a number of positions"))?);
                continue;
            }
            let (kind, cols) = match what.split_once('@') {
                Some((kind, cols)) => (kind, Some(cols.parse().map_err(|_| format!("{what}: @ and a row's weights"))?)),
                None => (what, None),
            };
            if !["q4k", "q5k", "q6k", "iq4xs", "q8", "gate", "down"].contains(&kind) {
                return Err(format!("{kind}: q4k, q5k, q6k, iq4xs, q8, gate or down"));
            }
            if shape == "built" {
                asked.shapes.push((kind.to_string(), cols, None));
                continue;
            }
            let shape: Reads = shape.parse()?;
            if (shape.from > 0 || shape.parts > 1) && ["q8", "gate", "down"].contains(&kind) {
                return Err(format!("{one}: /from and /w are for q4k, q5k, q6k and iq4xs"));
            }
            asked.shapes.push((kind.to_string(), cols, Some(shape)));
        }
        Ok(asked)
    }
}

impl Asked {
    /// The most positions a piece needs before one of its shapes serves it (`Reads::from`; 0 where none asks for more).
    pub fn most_from(&self) -> usize {
        self.shapes.iter().filter_map(|s| s.2.as_ref().map(|r| r.from)).max().unwrap_or(0)
    }

    /// The shape for `kind` with rows of `cols`; None as built.
    pub fn of(&self, kind: &str, cols: usize) -> Option<Reads> {
        let find = |at: Option<usize>| self.shapes.iter().find(|a| a.0 == kind && a.1 == at).map(|a| a.2);
        find(Some(cols)).or_else(|| find(None)).flatten()
    }

    /// The first shape a card with these limits cannot run.
    pub fn too_large(&self, limits: &wgpu::Limits) -> Option<Reads> {
        self.shapes.iter().filter_map(|a| a.2).find(|s| !s.runs_on(limits))
    }

    /// These shapes with the entries of `over` in the place of their own of the same kind and rows, and `over`'s
    /// `built` where it has one: a tune's entries over a card's own (crate::tune).
    pub fn merged(&self, over: &Asked) -> Asked {
        let mut shapes = self.shapes.clone();
        for o in &over.shapes {
            shapes.retain(|a| (&a.0, a.1) != (&o.0, o.1));
            shapes.push(o.clone());
        }
        Asked { shapes, built: over.built.or(self.built) }
    }

    /// Each entry as written, one for each.
    pub fn entries(&self) -> Vec<String> {
        let shapes = self.shapes.iter().map(|(kind, cols, shape)| format!("{kind}{}={}", cols.map_or(String::new(), |c| format!("@{c}")), shape.map_or("built".to_string(), |s| s.to_string())));
        shapes.chain(self.built.map(|n| format!("built={n}"))).collect()
    }

    /// Whether it names nothing.
    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty() && self.built.is_none()
    }
}

impl std::fmt::Display for Asked {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.entries().join(","))
    }
}

/// The shapes a card takes for a file whose experts are in `kinds` ([layer]: gate, up, down): the fastest `kbench reads`
/// found on it over unsloth's six files (results/kernels-kq.md, "A read's kernels with several rows from each fetch").
/// AMD's, on an RX 7900 GRE. Gate and up of Q4_K and Q5_K, and Q8_0 rows of 8,192, stay as built: no shape was faster.
/// Where gate and up are IQ4_XS the kernel as built (kquant_rows) has full columns in pieces of 2,048, and is faster there.
/// The K-quants' fixed products of 512 to 4,096 weights a row take the experts' form, a thread a row in parts
/// (kquant_many::dense), from its 16 positions on: us a position weighted over pieces of 64 to 1,024 (`kbench reads`), on
/// UD-IQ4_XS's Q5_K 2.8 for 4.8 as built, on UD-Q5_K_M's Q6_K 3.1 for 5.4, on UD-IQ2_XXS's Q4_K 2.6 for 4.6, on
/// GSQ-RCO-IQ2_S's IQ4_XS 2.8 for 9.2 (results/qwen-read.md, "Short pieces in the experts' form, and long pieces in f32").
/// NVIDIA's, on an RTX 3090 with UD-IQ4_XS alone (results/rtx3090.md): its kernels as built are slow enough there that
/// Q5_K's 16 positions win in short pieces too; gate and up as found where they are IQ4_XS, as built elsewhere (not timed).
pub fn of_card(vendor: u32, kinds: &[[Kq; 3]]) -> Option<String> {
    let all = |kq: Kq| !kinds.is_empty() && kinds.iter().all(|k| k[0] == kq && k[1] == kq);
    let down = |shape: &str| if kinds.is_empty() { String::new() } else { format!(",down={shape}") };
    match vendor {
        0x1002 => {
            let wide = ["q4k@2048", "q5k@2048", "q6k@2048", "q4k@4096", "q5k@4096", "q6k@4096", "iq4xs@4096", "q5k@512"].map(|of| format!("{of}=1x1x16g512/w8/from16,")).concat();
            let fixed = wide + "iq4xs@2048=1x1x16g256/w4/from16,q4k@256=1x2x16g128,q6k@256=1x2x16g128,q8@256=8x4x8,q8@512=8x4x8,q8@2048=16x4x8g128,q8@4096=32x4x8g128/exp";
            let gate = if all(Kq::Iq4xs) || all(Kq::Q6k) { ",gate=8x4x4" } else { "" };
            let built = if all(Kq::Iq4xs) { ",built=2048" } else { "" };
            Some(format!("{fixed}{gate}{}{built}", down("8x4x8")))
        }
        0x10DE => {
            let fixed = "q5k@2048=4x2x16/exp,q6k@256=4x4x8,q8@512=16x4x8g32,q8@2048=16x4x8,q8@4096=32x4x8g128,q8@8192=32x4x8g128";
            let gate = if all(Kq::Iq4xs) { ",gate=4x4x8g32" } else { "" };
            Some(format!("{fixed}{gate}{}", down("8x4x8g32")))
        }
        _ => None,
    }
}

/// The set a card of `vendor` takes for experts in `kinds` where no tune and no KEYHOLE_READ_SHAPES says otherwise, as the
/// variable writes it: a search's baseline (search.rs).
pub fn of_vendor(vendor: u32, kinds: &[[Kq; 3]]) -> Option<String> {
    of_card(vendor, kinds)
}

/// `kind`'s name in KEYHOLE_READ_SHAPES.
pub fn name_of(kind: Kq) -> &'static str {
    match kind {
        Kq::Q4k => "q4k",
        Kq::Q5k => "q5k",
        Kq::Q6k => "q6k",
        Kq::Iq4xs => "iq4xs",
        Kq::Q2k => "q2k",
        Kq::Q3k => "q3k",
        Kq::Q20 => "q20",
        Kq::Iq3s => "iq3s",
        Kq::Iq3xxs => "iq3xxs",
        Kq::Iq2xxs => "iq2xxs",
        Kq::Iq2xs => "iq2xs",
        Kq::Iq2s => "iq2s",
        Kq::Iq1s => "iq1s",
        Kq::Iq1m => "iq1m",
    }
}

/// The packing of a name `name_of` gives.
pub fn kind_named(word: &str) -> Option<Kq> {
    Kq::ALL.into_iter().find(|&kq| name_of(kq) == word)
}

/// The shape `asked` has for a fixed product in `kind` (`name_of`, or "q8") of rows of `cols`, if it serves them.
pub fn product_shape(asked: Option<&Asked>, kind: &str, cols: usize) -> Option<Reads> {
    asked?.of(kind, cols).filter(|s| if kind == "q8" { s.fits_q8(cols) } else { s.fits(cols) })
}

/// The shapes `asked` has for the experts by expert, where they serve them: gate's and up's, of `ff` rows of `cols`, and
/// down's, of `cols` rows of `ff`.
pub fn expert_shapes(asked: Option<&Asked>, cols: usize, ff: usize) -> [Option<Reads>; 2] {
    let of = |kind: &str, rows: usize, cols: usize| asked?.of(kind, cols).filter(|s| s.fits(cols) && rows % s.rows_a_group() == 0);
    [of("gate", ff, cols), of("down", cols, ff)]
}

/// The first line of every kernel here: they write workgroup memory before they read it, so it is not to be
/// zeroed first (qwen4/open.rs `make`, `Gpu::kernel_as`).
pub const UNCLEARED: &str = "// workgroup memory as it was\n";

/// Whether a kernel's source is one whose workgroup memory need not be zeroed (`UNCLEARED`).
pub fn uncleared(source: &str) -> bool {
    source.starts_with(UNCLEARED)
}

/// `kept`: a sum made where it is written, through an OR with 0, which the compiler cannot know; `add` two of them.
const ADD: &str = r#"
fn kept(a: f32, zero: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(a) | zero);
}

fn add(a: f32, b: f32, zero: u32) -> f32 {
    return kept(a + b, zero);
}
"#;

/// A word's four codes as floats with no conversion: under the exponent of 2^23 a code is 2^23 + itself.
const FLOATS: &str = r#"
fn floats(q: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(q & 255u, (q >> 8u) & 255u, (q >> 16u) & 255u, q >> 24u) | vec4<u32>(0x4b000000u)) - vec4<f32>(8388608.0);
}
"#;

/// A word's four signed bytes as floats the same way: 128 more each, then 2^23 + 128 less.
const SIGNED: &str = r#"
fn floats(s: u32) -> vec4<f32> {
    let q = s ^ 0x80808080u;
    return bitcast<vec4<f32>>(vec4<u32>(q & 255u, (q >> 8u) & 255u, (q >> 16u) & 255u, q >> 24u) | vec4<u32>(0x4b000000u)) - vec4<f32>(8388736.0);
}
"#;

const DOT4: &str = r#"
fn dot4(a: vec4<f32>, b: vec4<f32>, c: f32) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, c))));
}
"#;

/// `line` for every (row, position) of a thread, `r` and `t`.
fn each(s: &Reads, line: impl Fn(usize, usize) -> String) -> String {
    (0..s.rows).flat_map(|r| (0..s.positions).map(move |t| (r, t))).map(|(r, t)| line(r, t)).collect()
}

/// What a thread does with each sum it has made (`p{r}_{t}`, its `i`th of 2^levels in the halving's order):
/// with an even number it waits at a level, with an odd one it is added to the one that waits there and goes
/// a level up. After the last the total is in `p{r}_{t}`.
fn halvings(s: &Reads, level: usize, levels: usize) -> String {
    if level == levels {
        return String::new();
    }
    let pad = "    ".repeat(level + 2);
    let wait = each(s, |r, t| format!("{pad}    a{level}_{r}_{t} = p{r}_{t};\n"));
    let join = each(s, |r, t| format!("{pad}    p{r}_{t} = add(a{level}_{r}_{t}, p{r}_{t}, zero);\n"));
    format!("{pad}if ((i & {}u) == 0u) {{\n{wait}{pad}}} else {{\n{join}{}{pad}}}\n", 1 << level, halvings(s, level + 1, levels))
}

/// A thread's walk over its `own` sums (a power of two): `sum(j)` is the text that adds the units of the
/// sum numbered by the expression j to `p{r}_{t}`, which start from `none`.
fn walk(s: &Reads, own: usize, before: &str, sum: &str) -> String {
    let levels = own.trailing_zeros() as usize;
    let start = each(s, |r, t| format!("    var p{r}_{t} = none;\n"));
    let keep = |pad: &str| each(s, |r, t| format!("{pad}p{r}_{t} = kept(p{r}_{t}, zero);\n"));
    if own == 1 {
        return format!("{before}{start}    {{\n        let i = 0u;\n        let j = k;\n{sum}    }}\n{}", keep("    "));
    }
    let waiting: String = (0..levels).map(|l| each(s, |r, t| format!("    var a{l}_{r}_{t} = none;\n"))).collect();
    let again = each(s, |r, t| format!("        p{r}_{t} = none;\n"));
    format!(
        "{before}{start}{waiting}    for (var i = 0u; i < {own}u; i++) {{\n        let j = k + {}u * (reverseBits(i) >> {}u);\n{again}{sum}{}{}    }}\n",
        s.threads,
        32 - levels,
        keep("        "),
        halvings(s, 0, levels)
    )
}

/// The halvings between a row's threads, through workgroup memory, and the rows written. `step`: threads from
/// one of a row's to the next. `write(r, t)`: where row r (an expression) of position t goes, and whether it does.
fn totals(s: &Reads, step: usize, write: impl Fn(&str, &str) -> [String; 2]) -> String {
    let groups = s.group / s.threads;
    if s.threads == 1 {
        return each(s, |r, t| {
            let [at, there] = write(&format!("(r0 + {}u * SPACING)", r * groups), &format!("{t}u"));
            format!("    if ({there}) {{\n        y[{at}] = p{r}_{t};\n    }}\n")
        });
    }
    let sums = s.rows * s.positions;
    let quads = sums.div_ceil(4);
    let name = |q: usize| if q < sums { format!("p{}_{}", q / s.positions, q % s.positions) } else { "0.0".into() };
    let mut text = String::from(if s.share == Share::Staged { "    workgroupBarrier(); // the input staged there has been read\n" } else { "" });
    for i in 0..quads {
        let four: Vec<String> = (4 * i..4 * i + 4).map(name).collect();
        text += &format!("    held[{}u + lane] = vec4<f32>({});\n", i * s.group, four.join(", "));
    }
    let mut half = s.threads / 2;
    while half > 0 {
        text += &format!("    workgroupBarrier();\n    if (k < {half}u) {{\n");
        (0..quads).for_each(|i| text += &format!("        held[{}u + lane] += held[{}u + lane];\n", i * s.group, i * s.group + half * step));
        text += "    }\n";
        half /= 2;
    }
    let [at, there] = write(&format!("(r0 + q / {}u * {groups}u * SPACING)", s.positions), &format!("(q % {}u)", s.positions));
    text + &format!("    workgroupBarrier();\n    for (var q = k; q < {sums}u; q += {}u) {{\n        if ({there}) {{\n            y[{at}] = held[q / 4u * {}u + lane - k * {step}u][q % 4u];\n        }}\n    }}\n", s.threads, s.group)
}

/// A thread's place: `k`, which of its row's threads it is, and `g`, which of the workgroup's rows begins its own.
fn places(s: &Reads) -> (String, usize) {
    let same = 32 / s.threads.min(32);
    match s.share {
        Share::Near if s.threads <= 32 => (format!("    let k = lane % 32u / {same}u;\n    let g = lane / 32u * {same}u + lane % {same}u;\n"), same),
        _ => (format!("    let k = lane % {}u;\n    let g = lane / {}u;\n", s.threads, s.threads), 1),
    }
}

/// The workgroups of a dense product in blocks of some 512 rows by 128 positions, so that those the card runs at
/// once read a block's weights and inputs again from its L2 cache (kquant_kernels::product_blocked): `tile`, the
/// rows' of `TILES`, and `first`, the workgroup's first position. A workgroup past the grid returns.
fn blocks(s: &Reads) -> String {
    let (br, bp) = ((512 / s.rows_a_group()).max(1), (128 / s.positions).max(1));
    format!(
        r#"    let nx = groups.x;
    let linear = group.x + nx * (group.y + 256u * group.z);
    if (linear >= nx * tiles) {{
        return;
    }}
    let pb = linear / ({bp}u * tiles);
    let wb = linear - pb * {bp}u * tiles;
    let b = min({bp}u, nx - pb * {bp}u);
    let rb = wb / ({br}u * b);
    let w2 = wb - rb * {br}u * b;
    let a = min({br}u, tiles - rb * {br}u);
    let tile = rb * {br}u + w2 % a;
    let first = (pb * {bp}u + w2 / a) * {}u;
"#,
        s.positions
    )
}

/// What the kernels of a dense product have in common: the run, its zero and the workgroup's place.
const DENSE: &str = r#"    let n = pp.count;
    let zero = n >> 24u; // 0
"#;

/// The kernel's text over a K-quant's rows of `cols`: `bindings`, the workgroup's `place` (n, zero, m, first, tile),
/// `xb(t)` where position t's input begins in x, `write` as `totals` takes it.
fn over(kq: Kq, cols: usize, s: &Reads, bindings: &str, place: &str, xb: impl Fn(&str) -> String, write: impl Fn(&str, &str) -> [String; 2]) -> String {
    let groups = s.group / s.threads;
    let rows: String = (0..s.rows).map(|r| format!("    let row{r} = min(r0 + {}u, ROWS - 1u); // a row past the end is computed again, not written\n", r * groups)).collect();
    laid(kq, cols, s, bindings, place, xb, &format!("    let r0 = tile * {}u + g;\n", s.rows_a_group()), &rows, &totals(s, places(s).1, write))
}

/// `over`'s text with a thread's rows where the caller has them and their totals left to it: `r0` is the line that
/// names what the rows are counted from, `rows` the lines of `row0`, `row1`, ..., and `end` what is made of the totals
/// `p{r}_{t}` (row r of the thread's, position t of the workgroup's), in the place of `totals`.
#[allow(clippy::too_many_arguments)]
fn laid(kq: Kq, cols: usize, s: &Reads, bindings: &str, place: &str, xb: impl Fn(&str) -> String, r0: &str, rows: &str, end: &str) -> String {
    assert!(s.fits(cols), "{s} does not serve rows of {cols}");
    let units = cols / 32;
    let (own, reps, p) = (units.min(32) / s.threads, units.div_ceil(32), s.threads);
    let staged = s.share == Share::Staged;
    // Vec4 v of a unit's input from its first one's, as the packings' `place` has it.
    let from = |v: usize| kk::from_first(kq, v);
    let unit = |r: usize, u: &str| format!("unit(m, ROWS, BLOCKS, row{r}, {u})");
    let (mut before, mut sum) = (String::new(), String::new());
    before += rows;
    if !staged {
        (0..s.positions).for_each(|t| before += &format!("    let xb{t} = {};\n", xb(&format!("{t}u"))));
    }
    if s.ahead {
        for m in 0..reps {
            (0..s.rows).for_each(|r| before += &format!("    var n{m}_{r} = {};\n", unit(r, &format!("k + {}u", 32 * m))));
            (0..s.rows).for_each(|r| sum += &format!("        let c{m}_{r} = n{m}_{r};\n"));
        }
        if own > 1 {
            sum += &format!("        if (i + 1u < {own}u) {{\n            let next = k + {p}u * (reverseBits(i + 1u) >> {}u);\n", 32 - own.trailing_zeros());
            for m in 0..reps {
                (0..s.rows).for_each(|r| sum += &format!("            n{m}_{r} = {};\n", unit(r, &format!("next + {}u", 32 * m))));
            }
            sum += "        }\n";
        }
    }
    for m in 0..reps {
        if staged {
            // The units j - k + 32 m to P further, every position's: 32 threads beside each other fetch 32 vec4 in a row.
            let (each_position, all) = (8 * p, 8 * p * s.positions);
            sum += &format!(
                "        workgroupBarrier();\n        for (var e = lane; e < {all}u; e += {}u) {{\n            let o = e % {each_position}u;\n            held[e - o + o % 8u * {p}u + o / 8u] = x[{} + place(j - k + {}u + o / 8u, o % 8u)];\n        }}\n        workgroupBarrier();\n",
                s.group,
                xb(&format!("e / {each_position}u")),
                32 * m
            );
        }
        sum += &format!("        {{\n            let u = j + {}u;\n            let at = place(u, 0u);\n", 32 * m);
        for r in 0..s.rows {
            sum += &format!("            let q{r} = {};\n", if s.ahead { format!("c{m}_{r}") } else { unit(r, "u") });
        }
        for v in 0..8 {
            sum += "            {\n";
            (0..s.rows).for_each(|r| sum += &format!("                let w{r} = weights(q{r}, {v}u);\n"));
            for t in 0..s.positions {
                sum += &match staged {
                    true => format!("                let x{t} = held[{}u + k];\n", (8 * t + v) * p),
                    false => format!("                let x{t} = x[xb{t} + at + {}u];\n", from(v)),
                };
                (0..s.rows).for_each(|r| sum += &format!("                p{r}_{t} = dot4(w{r}, x{t}, p{r}_{t});\n"));
            }
            sum += "            }\n";
        }
        sum += "        }\n";
    }
    let (thread, _) = places(s);
    let memory = if s.held() > 0 { format!("var<workgroup> held: array<vec4<f32>, {}>;\n", s.held()) } else { String::new() };
    let text = format!(
        r#"
override ROWS: u32;
override BLOCKS: u32;          // blocks of 256 weights in a row
const SPACING = 1u;            // from a row of a workgroup's to its next

{bindings}
{memory}
@compute @workgroup_size({})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
{place}    let none = bitcast<f32>(zero);
    // the levels
{thread}{r0}{}{end}}}
"#,
        s.group,
        walk(s, own, &before, &sum)
    );
    let mut text = kk::with_decode(kq, &[ADD, &text].concat());
    let converted = "vec4<f32>(unpack4xU8(";
    if s.exponent && text.contains(converted) {
        text = text.replace(converted, "floats((") + FLOATS;
    }
    [UNCLEARED, &text].concat()
}

/// The product of a dense matrix in `kq`, rows of `cols`, for a batch's positions: kquant_kernels::product's
/// bindings, constants and bits, its rows written from element `at` on of a position's `row` elements.
/// Dispatch `grid`.
pub fn product(kq: Kq, cols: usize, s: Reads, row: usize, at: usize) -> String {
    if s.parts > 1 {
        return kquant_many::dense(kq, cols, s.many(), row, at, kquant_many::Way::default());
    }
    let bindings = r#"@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;   // [position][BLOCKS * 64]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [position][a row's elements]
"#;
    let place = format!("{DENSE}    let m = 0u;\n    let tiles = (ROWS + {}u) / {}u;\n{}", s.rows_a_group() - 1, s.rows_a_group(), blocks(&s));
    let xb = |t: &str| format!("min(first + {t}, n - 1u) * (BLOCKS * 64u)"); // a position past the run is computed again, not written
    over(kq, cols, &s, bindings, &place, xb, |r, t| [format!("(first + {t}) * {row}u + {at}u + {r}"), format!("{r} < ROWS && first + {t} < n")])
}

/// Workgroups of `product` for `rows` rows and `count` positions.
pub fn grid(s: Reads, rows: usize, count: usize) -> (u32, u32, u32) {
    let tiles = rows.div_ceil(s.rows_a_group());
    (count.div_ceil(s.positions) as u32, tiles.min(256) as u32, tiles.div_ceil(256) as u32)
}

/// Whether `s` is a shape of `mixer_up` for an up product with rows of `low` weights: a thread a row, every thread of
/// the workgroup fetching the same input, and one, two or all four of an element's rows to a thread.
pub fn serves_mixer(s: &Reads, low: usize) -> bool {
    s.threads == 1 && s.parts == 1 && s.share == Share::Near && s.from == 0 && matches!(s.rows, 1 | 2 | 4) && s.group * s.rows % 4 == 0 && s.fits(low)
}

/// Bytes of workgroup memory `mixer_up` takes in shape `s`: the gates that an element's first thread did not compute
/// (none where a thread takes all four of an element's rows), and IQ4_XS's levels.
pub fn mixer_memory(s: &Reads) -> usize {
    (4 / s.rows).saturating_sub(1) * s.rows * s.positions * (s.group * s.rows / 4) * 4 + 64
}

/// A long piece's up product of a mixer in `kq` (4 D rows of `low` weights) and the mixer's output in one kernel: what
/// `product` and then qwen4_kernels' `combine` compute, h = (1/4) Σ_s n_s σ(g_s) with g = W_u a, so that g is neither
/// written nor read again (67 MB of it each way for a piece of 2,048 positions). A thread takes `Reads::rows` of the four
/// rows of the product that make an element (D apart, one a stream) and `Reads::positions` positions, as `product`'s
/// threads take their rows: every thread the same input, a row's sums in the halving's order in its registers, so the
/// product's bits. An element's first thread then adds its four streams in `combine`'s order, each gate times its n;
/// the gates of the rows that another thread took reach it through workgroup memory. The low-rank step before it
/// stays a kernel of its own (qwen4_kernels::lowrank). Bindings: Pos, the matrix as kquant_kernels::pack lays it out,
/// a [position][low], h [position][D], n [position][4][D]; constants ROWS (4 D), BLOCKS and D. Dispatch `mixer_grid`.
pub fn mixer_up(kq: Kq, low: usize, s: Reads) -> String {
    assert!(serves_mixer(&s, low), "{s} is no shape of a mixer's up product and output in one, for rows of {low}");
    let (r, p, e) = (s.rows, s.positions, s.group * s.rows / 4); // an element's rows to a thread, positions, elements a workgroup
    let held = (4 / r - 1) * r * p * e;
    let memory = if held > 0 { format!("\nvar<workgroup> gates: array<f32, {held}>; // [thread of an element after its first][row][position][element]\n") } else { String::new() };
    let bindings = format!(
        r#"override D: u32;               // a stream's width: ROWS / 4

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;   // [position][BLOCKS * 64]: a, the low-rank step's
@group(0) @binding(3) var<storage, read_write> h: array<f32>;   // [position][D]: the mixer's output
@group(0) @binding(4) var<storage, read> normed: array<f32>;    // [position][4][D]: the normed streams
{memory}"#
    );
    let place = format!("{DENSE}    let m = 0u;\n    let tiles = (ROWS + {}u) / {}u;\n{}", s.rows_a_group() - 1, s.rows_a_group(), blocks(&s));
    let xb = |t: &str| format!("min(first + {t}, n - 1u) * (BLOCKS * 64u)"); // a position past the run is computed again, not written
    let r0 = format!("    let r0 = tile * {e}u + g % {e}u; // the thread's element\n");
    let rows: String = (0..r).map(|i| format!("    let row{i} = min(r0, D - 1u) + (g / {e}u * {r}u + {i}u) * D; // an element past the end is computed again, not written\n")).collect();
    // COMBINE's sum of the element's four streams, the gate of stream s that of row s's total: a thread's own rows'
    // from its registers, the others' as their threads put them into workgroup memory.
    let mut end = format!("    let part = g / {e}u; // which of its element's threads this one is: its rows are those of the streams from {r} part on\n    let slot = g % {e}u;\n");
    if held > 0 {
        end += "    if (part > 0u) {\n";
        for (i, t) in (0..r).flat_map(|i| (0..p).map(move |t| (i, t))) {
            end += &format!("        gates[((part - 1u) * {}u + {}u) * {e}u + slot] = 1.0 / (1.0 + exp(-p{i}_{t}));\n", r * p, i * p + t);
        }
        end += "    }\n    workgroupBarrier();\n";
    }
    end += "    if (part == 0u && r0 < D) {\n";
    for (t, st) in (0..p).flat_map(|t| (0..4).map(move |st| (t, st))) {
        end += &format!("        let v{st}_{t} = normed[(min(first + {t}u, n - 1u) * 4u + {st}u) * D + r0];\n");
    }
    for t in 0..p {
        end += &format!("        if (first + {t}u < n) {{\n            var sum = 0.0;\n");
        for st in 0..4 {
            let gate = match st < r {
                true => format!("1.0 / (1.0 + exp(-p{st}_{t}))"),
                false => format!("gates[{}u * {e}u + slot]", (st / r - 1) * r * p + st % r * p + t),
            };
            end += &format!("            sum = fma({gate}, v{st}_{t}, sum);\n");
        }
        end += &format!("            h[(first + {t}u) * D + r0] = sum / 4.0;\n        }}\n");
    }
    end += "    }\n";
    laid(kq, low, &s, &bindings, &place, xb, &r0, &rows, &end)
}

/// Workgroups of `mixer_up` for streams of `d`, as a product's kernels for more than one position give theirs: the
/// positions a workgroup takes, then y and z.
pub fn mixer_grid(s: Reads, d: usize) -> [u32; 3] {
    let (_, y, z) = grid(s, 4 * d, 1);
    [s.positions as u32, y, z]
}

/// A matrix of every expert in `kq`, rows of `cols`, by expert: kquant_rows::experts_rows_for's bindings,
/// constants and bits, its columns of up to `Reads::positions` pairs. Dispatch (columns, `tiles`, 1).
pub fn by_expert(kq: Kq, cols: usize, s: Reads) -> String {
    assert!(s.parts == 1, "{s}: the experts by expert in parts are kquant_many's");
    let bindings = r#"override AT: u32;              // the matrix's vec4 in its expert
@group(0) @binding(0) var<storage, read> columns: array<vec4<u32>>;  // [column]: its expert's first vec4 in w, its first pair, its pairs, 0
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;        // [row of x][BLOCKS * 64]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;        // [pair][ROWS]
@group(0) @binding(4) var<storage, read> xrow: array<u32>;           // [pair]: its row of x
"#;
    // A column's tiles of rows one after another, as kquant_rows has them.
    let place = format!("    let tiles = ROWS / {}u;\n    let id = group.x + groups.x * group.y;\n    let column = columns[id / tiles];\n    let tile = id % tiles;\n    let m = column.x + AT;\n    let first = column.y;\n    let n = column.z;\n    let zero = column.w; // 0\n", s.rows_a_group());
    let xb = |t: &str| format!("xrow[first + min({t}, n - 1u)] * (BLOCKS * 64u)");
    over(kq, cols, &s, bindings, &place, xb, |r, t| [format!("(first + {t}) * ROWS + {r}"), format!("{t} < n")])
}

/// Workgroups of `by_expert` in y and z for a matrix of `rows` rows (x: the columns).
pub fn tiles(s: Reads, rows: usize) -> [u32; 2] {
    [(rows / s.rows_a_group()) as u32, 1]
}

/// The product of a dense matrix in Q8_0, rows of `cols`, for a batch's positions: qwen4_kernels::q8's bindings,
/// constants (PERIOD with them) and bits. A word of four weights stands where a unit stands above, and a thread's
/// neighbours fetch the vec4 beside its own, so `Share` has nothing to choose. A workgroup's rows are PERIOD
/// apart: their walks begin at the same word. Dispatch `grid_q8`.
pub fn product_q8(cols: usize, s: Reads) -> String {
    product_q8_in(cols, s, None)
}

/// `product_q8` writing its rows from element `at` on of a position's row of `row` elements, where `place` is
/// (row, at): one of the products into a projection whose tensors are in two packings (qwen4.rs `q8_product`).
pub fn product_q8_in(cols: usize, s: Reads, place: Option<(usize, usize)>) -> String {
    assert!(s.fits_q8(cols), "{s} does not serve Q8_0 rows of {cols}");
    let (words, own, groups, n) = (cols / 4, 64 / s.threads, s.group / s.threads, s.rows_a_group());
    let floats = |q: &str| if s.exponent { format!("floats({q})") } else { format!("vec4<f32>(unpack4xI8({q}))") };
    let mut before = format!("    let begin = tile % PERIOD * 64u % {words}u; // where the rows' walks begin\n");
    (0..s.rows).for_each(|r| before += &format!("    let row{r} = min(r0 + {}u * SPACING, ROWS - 1u); // a row past the end is computed again, not written\n", r * groups));
    (0..s.positions).for_each(|t| before += &format!("    let xb{t} = min(first + {t}u, n - 1u) * {words}u; // a position past the run likewise\n"));
    let mut sum = format!("        for (var a = 0u; a < {words}u; a += 64u) {{\n            let o = j + begin + a;\n            let c = select(o, o - {words}u, o >= {words}u);\n");
    for r in 0..s.rows {
        sum += &format!("            let b{r} = row{r} * BLOCKS + c / 8u;\n            let s{r} = unpack2x16float(w[ROWS * BLOCKS * 8u + b{r} / 2u])[b{r} % 2u];\n            let w{r} = {};\n", floats(&format!("w[row{r} * BLOCKS * 8u + c]")));
    }
    for t in 0..s.positions {
        sum += &format!("            let x{t} = x[xb{t} + c];\n");
        (0..s.rows).for_each(|r| sum += &format!("            p{r}_{t} = fma(s{r}, dot4(w{r}, x{t}, 0.0), p{r}_{t});\n"));
    }
    sum += "        }\n";
    let apart = Reads { share: Share::Apart, ..s };
    let write = |r: &str, t: &str| {
        let at = place.map_or_else(|| format!("(first + {t}) * ROWS + {r}"), |(row, at)| format!("(first + {t}) * {row}u + {at}u + {r}"));
        [at, format!("{r} < ROWS && first + {t} < n")]
    };
    let memory = if s.held() > 0 { format!("var<workgroup> held: array<vec4<f32>, {}>;\n", s.held()) } else { String::new() };
    let text = format!(
        r#"
override ROWS: u32;
override BLOCKS: u32;        // blocks of 32 weights in a row
override PERIOD: u32 = 1u;   // a workgroup's rows are this many apart

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;   // [position][BLOCKS * 8]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [position][ROWS]

{memory}
@compute @workgroup_size({})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
{DENSE}    let SPACING = PERIOD;
    let tiles = PERIOD * (((ROWS + PERIOD - 1u) / PERIOD + {}u) / {n}u);
{}    let none = bitcast<f32>(zero);
{}    let r0 = tile % PERIOD + PERIOD * (tile / PERIOD * {n}u + g);
{}{}}}
"#,
        s.group,
        n - 1,
        blocks(&s),
        places(&apart).0,
        walk(&s, own, &before, &sum),
        totals(&s, 1, write)
    );
    [UNCLEARED, k::POS, DOT4, ADD, if s.exponent { SIGNED } else { "" }, &text].concat()
}

/// Workgroups of `product_q8` for `rows` rows whose walks begin at the same word every `period`, and `count` positions.
pub fn grid_q8(s: Reads, rows: usize, period: usize, count: usize) -> (u32, u32, u32) {
    (count.div_ceil(s.positions) as u32, 256, tiles_q8(s, rows, period).div_ceil(256) as u32)
}

/// Its workgroups for all the rows.
pub fn tiles_q8(s: Reads, rows: usize, period: usize) -> usize {
    period * rows.div_ceil(period).div_ceil(s.rows_a_group())
}

/// The product of a dense matrix in bf16 (two weights a word, the first in the word's low half; the routers and the
/// indexer's projections), rows of `cols`, for a batch's positions: qwen4_kernels::bf16s's bindings, constants and bits,
/// in `product_q8`'s shapes. A row is 64 sums, sum j of the vec4 of weights j, j + 64, ... in order, each by DOT4's four
/// fused multiply-adds on the sum before, then added by halves (j and j + 32 first): a thread makes its sums in the
/// halving's order, as `product_q8`'s does. With a thread a row every thread fetches the same input. Dispatch `grid_q8`
/// with a period of 1.
pub fn product_bf16(cols: usize, s: Reads) -> String {
    assert!(s.fits_q8(cols) && !s.exponent, "{s} does not serve bf16 rows of {cols}");
    let (words, own, groups, n) = (cols / 4, 64 / s.threads, s.group / s.threads, s.rows_a_group());
    let mut before = String::new();
    (0..s.rows).for_each(|r| before += &format!("    let row{r} = min(r0 + {}u, ROWS - 1u); // a row past the end is computed again, not written\n", r * groups));
    (0..s.positions).for_each(|t| before += &format!("    let xb{t} = min(first + {t}u, n - 1u) * {words}u; // a position past the run likewise\n"));
    let mut sum = format!("        for (var a = 0u; a < {words}u; a += 64u) {{\n            let c = j + a;\n");
    for r in 0..s.rows {
        sum += &format!("            let at{r} = row{r} * BLOCKS * 16u + 2u * c;\n            let two{r} = vec2<u32>(w[at{r}], w[at{r} + 1u]);\n            let w{r} = vec4<f32>(bitcast<f32>(two{r}.x << 16u), bitcast<f32>(two{r}.x & 0xffff0000u), bitcast<f32>(two{r}.y << 16u), bitcast<f32>(two{r}.y & 0xffff0000u));\n");
    }
    for t in 0..s.positions {
        sum += &format!("            let x{t} = x[xb{t} + c];\n");
        (0..s.rows).for_each(|r| sum += &format!("            p{r}_{t} = dot4(w{r}, x{t}, p{r}_{t});\n"));
    }
    sum += "        }\n";
    let apart = Reads { share: Share::Apart, ..s };
    let write = |r: &str, t: &str| [format!("(first + {t}) * ROWS + {r}"), format!("{r} < ROWS && first + {t} < n")];
    let memory = if s.held() > 0 { format!("var<workgroup> held: array<vec4<f32>, {}>;\n", s.held()) } else { String::new() };
    let text = format!(
        r#"
override ROWS: u32;
override BLOCKS: u32;        // blocks of 32 weights in a row
override PERIOD: u32 = 1u;   // 1: every row's walk begins at its first word
const SPACING = 1u;          // from a row of a workgroup's to its next

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;   // [position][BLOCKS * 8]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [position][ROWS]

{memory}
@compute @workgroup_size({})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
{DENSE}    let tiles = (ROWS + {}u) / {n}u;
{}    let none = bitcast<f32>(zero);
{}    let r0 = tile * {n}u + g;
{}{}}}
"#,
        s.group,
        n - 1,
        blocks(&s),
        places(&apart).0,
        walk(&s, own, &before, &sum),
        totals(&s, 1, write)
    );
    [UNCLEARED, k::POS, DOT4, ADD, &text].concat()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{bytes, Gpu};
    use crate::kquants::tests::{input, random_blocks};
    use crate::kquants::Kq::*;
    use wgpu::Buffer;

    /// The shapes tried: of each number of threads, rows and positions some, and every option.
    const SHAPES: [&str; 26] = [
        "1x1x16g512/w8/from16", "1x1x16g256/w4/from16", "1x1x12g256/w4/from12",
        "1x1x16g128/ahead/from41",        "1x1x8", "1x2x8", "1x4x4", "1x2x8g128/exp", "1x1x16/ahead", "2x2x8", "2x4x4g128", "4x2x8", "4x4x8", "4x4x4/ahead", "4x4x8/apart", "8x4x4", "8x4x8g128/exp", "8x8x4/apart", "16x4x8/staged", "16x8x4g128/staged/exp", "8x8x8g128/staged", "32x4x4g128/staged", "32x8x2/staged/ahead",
        "32x4x8/apart", "16x2x8g256", "8x2x2",
    ];

    fn run(gpu: &Gpu, kernel: &wgpu::ComputePipeline, binds: &[&Buffer], groups: (u32, u32, u32), out: &Buffer, len: usize) -> Vec<u32> {
        let bind = gpu.bind(kernel, binds);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        let mut got = vec![0f32; len];
        gpu.finish(enc, out, &gpu.staging(len as u64 * 4), &mut got);
        got.iter().map(|v| v.to_bits()).collect()
    }

    fn differing(a: &[u32], b: &[u32]) -> usize {
        a.iter().zip(b).filter(|(a, b)| a != b).count()
    }

    /// Those that fit: all of them for a test's first matrix (`which` 0), every third for the others, as each is a kernel
    /// to compile (`kbench reads` checks every shape it times on the model's own matrices).
    fn shapes(gpu: &Gpu, which: usize, fits: impl Fn(&Reads) -> bool) -> Vec<Reads> {
        SHAPES.iter().enumerate().filter(|(i, _)| which == 0 || (i + which) % 3 == 0).map(|(_, s)| s.parse::<Reads>().unwrap()).filter(|s| s.runs_on(&gpu.device.limits()) && fits(s)).collect()
    }

    #[test]
    fn shapes_are_read_as_they_are_written() {
        for s in SHAPES {
            assert_eq!(s.parse::<Reads>().unwrap().to_string(), s);
        }
        for s in ["", "4x2", "3x2x8", "4x2x8g16", "4x2x8/other", "1x16x8", "128x1x1g128", "1x1x16g512/w8", "1x1x16g512/w8/from15", "2x1x16g512/w8/from16", "1x1x16g512/ahead/w8/from16", "1x1x16g256/w8/from16", "1x1x16/w1"] {
            assert!(s.parse::<Reads>().is_err(), "{s}");
        }
        let all = "q5k=4x2x8,q8@512=16x4x8,q8=64x4x8,gate=1x2x8,down=4x4x8/apart,built=2048";
        let asked: Asked = all.parse().unwrap();
        assert_eq!((asked.to_string().as_str(), asked.built), (all, Some(2048)));
        assert_eq!([512, 2048].map(|cols| asked.of("q8", cols).unwrap().threads), [16, 64]);
        assert!(asked.of("q6k", 256).is_none());
        for s in ["q7=4x2x8", "q5k", "q5k@x=4x2x8", "built=long", "q8=4x4x8/from48", "q8=1x1x16g512/w8/from16", "gate=1x1x16g512/w8/from16", "q5k=4x2x8/from", "q7=built"] {
            assert!(s.parse::<Asked>().is_err(), "{s}");
        }
        // A tune's entries over a card's own: by kind and rows, and `built` for as built.
        let own: Asked = "q5k@2048=1x1x16g128/ahead/from41,q6k@2048=2x2x8,q8@256=8x4x8,gate=8x4x4,down=8x4x8,built=2048".parse().unwrap();
        let tune: Asked = "q6k@2048=built,q8@256=16x4x8,down=4x4x8".parse().unwrap();
        let both = own.merged(&tune);
        assert_eq!((both.of("q6k", 2048), both.of("q8", 256).map(|s| s.threads), both.of("down", 512).map(|s| s.threads), both.of("gate", 2048).map(|s| s.threads), both.built), (None, Some(16), Some(4), Some(8), Some(2048)));
        assert_eq!(both.to_string().parse::<Asked>().unwrap().to_string(), both.to_string());
    }

    /// A card's own shapes are read as they are written and serve the rows they name, in every packing of the experts.
    #[test]
    fn a_cards_own_shapes_serve_what_they_name() {
        assert!(of_card(0x8086, &[[Iq4xs, Iq4xs, Q4k]]).is_none());
        let files: [Vec<[crate::kquants::Kq; 3]>; 5] = [vec![], vec![[Iq4xs, Iq4xs, Q4k], [Iq4xs, Iq4xs, Q5k]], vec![[Q5k, Q5k, Q6k]], vec![[Q6k, Q6k, Q6k]], vec![[Iq4xs, Iq4xs, Q4k], [Q4k, Q4k, Q5k]]];
        for (vendor, kinds) in [0x1002u32, 0x10DE].into_iter().flat_map(|v| files.iter().map(move |k| (v, k))) {
            let asked: Asked = of_card(vendor, kinds).unwrap().parse().unwrap();
            for (kind, cols, s) in &asked.shapes {
                let (cols, s) = (cols.unwrap_or(if kind == "gate" { 2048 } else { 512 }), s.expect("a card's own names shapes"));
                assert!(if kind == "q8" { s.fits_q8(cols) } else { s.fits(cols) }, "{vendor:x}: {kind}@{cols}={s}");
            }
            let same = |kq: crate::kquants::Kq| !kinds.is_empty() && kinds.iter().all(|k| k[0] == kq);
            let gate = match vendor {
                0x1002 => same(Iq4xs) || same(Q6k),
                _ => same(Iq4xs),
            };
            assert_eq!((asked.of("gate", 2048).is_some(), asked.built.is_some()), (gate, vendor == 0x1002 && same(Iq4xs)), "{vendor:x} {kinds:?}");
        }
    }

    /// A dense product's every shape for a run that ends inside a workgroup's positions, of rows that end inside its
    /// rows: the step kernel's bits; and its rows into a part of a longer row.
    #[test]
    fn the_products_of_a_batch_as_a_steps() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (rows, count) = (1037usize, 21usize);
        let mut other: Vec<String> = vec![];
        for (which, (kq, cols)) in [(Q5k, 2048usize), (Q6k, 256), (Iq4xs, 1024), (Q4k, 512), (Q6k, 2048)].into_iter().enumerate() {
            let mut packed = vec![0; kk::vram_bytes(kq, rows, cols)];
            kk::pack(kq, &random_blocks(kq, rows * cols / 256, 40), &mut packed);
            let x: Vec<f32> = (0..count as u64).flat_map(|t| input(cols, 41 + t)).collect();
            let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
            let (w_b, x_b) = (gpu.weights(&packed), gpu.weights(bytes(&x)));
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
            let y = gpu.storage((count * rows * 4) as u64);
            let want = run(&gpu, &gpu.kernel(&kk::product(kq, 1, 1), &constants), &[&pos, &w_b, &x_b, &y], kk::product_groups(rows, count, 1, 1), &y, count * rows);
            for s in shapes(&gpu, which, |s| s.fits(cols)) {
                let y = gpu.storage((count * rows * 4) as u64);
                let got = run(&gpu, &gpu.kernel_as(&product(kq, cols, s, rows, 0), &constants, false), &[&pos, &w_b, &x_b, &y], grid(s, rows, count), &y, count * rows);
                if got != want {
                    other.push(format!("{kq:?} {rows} x {cols} at {s}: {} of {} words", differing(&got, &want), got.len()));
                }
            }
            let (s, row) = ("4x2x8".parse::<Reads>().unwrap(), rows + 11);
            let y = gpu.storage((count * row * 4) as u64);
            let got = run(&gpu, &gpu.kernel_as(&product(kq, cols, s, row, 7), &constants, false), &[&pos, &w_b, &x_b, &y], grid(s, rows, count), &y, count * row);
            if (0..count).any(|t| got[t * row + 7..][..rows] != want[t * rows..][..rows]) {
                other.push(format!("{kq:?} {rows} x {cols} into a longer row"));
            }
        }
        assert!(other.is_empty(), "not the bits of a step's product:\n{}", other.join("\n"));
    }

    /// The same of Q8_0, rows of one word a sum and of more than one begin.
    #[test]
    fn the_q8_products_of_a_batch_as_a_steps() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let count = 21usize;
        let mut other: Vec<String> = vec![];
        for (which, (rows, cols)) in [(261usize, 2048usize), (1037, 256), (520, 512), (130, 8192)].into_iter().enumerate() {
            let mut next = crate::kquants::tests::input(rows * cols / 32, 50).into_iter();
            let stored: Vec<u8> = random_blocks(Q6k, (rows * cols).div_ceil(256) + 1, 51);
            // The rows' words of codes, then their scales as fp16, two to a word (kernels::split).
            let mut packed: Vec<u8> = stored.iter().cycle().take(rows * cols).copied().collect();
            packed.extend((0..rows * cols / 32).flat_map(|_| (((next.next().unwrap().abs() * 1023.0) as u16) | 0x1400).to_le_bytes()));
            packed.resize(packed.len().next_multiple_of(4), 0);
            let x: Vec<f32> = (0..count as u64).flat_map(|t| input(cols, 52 + t)).collect();
            let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
            let (w_b, x_b) = (gpu.weights(&packed), gpu.weights(bytes(&x)));
            let period = k::period(cols / 4);
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
            let y = gpu.storage((count * rows * 4) as u64);
            let want = run(&gpu, &gpu.kernel(&k::q8(1, 1), &constants[..2]), &[&pos, &w_b, &x_b, &y], (count as u32, 256, rows.div_ceil(256) as u32), &y, count * rows);
            let more = ["64x4x8", "64x8x8g128", "64x4x8g128/exp", "32x4x8g128"].map(|s| s.parse::<Reads>().unwrap());
            for s in shapes(&gpu, which, |s| s.fits_q8(cols)).into_iter().chain(more) {
                let y = gpu.storage((count * rows * 4) as u64);
                let got = run(&gpu, &gpu.kernel_as(&product_q8(cols, s), &constants, false), &[&pos, &w_b, &x_b, &y], grid_q8(s, rows, period, count), &y, count * rows);
                if got != want {
                    other.push(format!("{rows} x {cols} at {s}: {} of {} words", differing(&got, &want), got.len()));
                }
            }
        }
        assert!(other.is_empty(), "not the bits of a step's product:\n{}", other.join("\n"));
    }

    /// The same of bf16, the router's rows and the indexer's: every word of qwen4_kernels::bf16s's step kernel.
    #[test]
    fn the_bf16_products_of_a_batch_as_a_steps() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let count = 21usize;
        let mut other: Vec<String> = vec![];
        for (which, (rows, cols)) in [(257usize, 2048usize), (640, 2048), (133, 512)].into_iter().enumerate() {
            // Two weights a word, each the top half of a float of either sign, zeros and tiny ones among them.
            let halves: Vec<u16> = crate::search::bench::extreme(rows * cols, 55).into_iter().zip(input(rows * cols, 56)).map(|(e, v)| ((if e.abs() > 100.0 { v } else { e + v }).to_bits() >> 16) as u16).collect();
            let packed: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
            let x: Vec<f32> = (0..count as u64).flat_map(|t| input(cols, 57 + t)).collect();
            let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
            let (w_b, x_b) = (gpu.weights(&packed), gpu.weights(bytes(&x)));
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", 1.0)];
            let y = gpu.storage((count * rows * 4) as u64);
            let want = run(&gpu, &gpu.kernel(&k::bf16s(1, 1), &constants[..2]), &[&pos, &w_b, &x_b, &y], (count as u32, 256, rows.div_ceil(256) as u32), &y, count * rows);
            assert!(want.iter().any(|&word| word != 0), "the product is all zeros");
            let more = ["1x1x16g128", "1x2x8g128", "1x4x4", "1x1x32g256", "64x4x8"].map(|s| s.parse::<Reads>().unwrap());
            for s in shapes(&gpu, which, |s| s.fits_q8(cols) && !s.exponent).into_iter().chain(more) {
                let y = gpu.storage((count * rows * 4) as u64);
                let got = run(&gpu, &gpu.kernel_as(&product_bf16(cols, s), &constants, false), &[&pos, &w_b, &x_b, &y], grid_q8(s, rows, 1, count), &y, count * rows);
                if got != want {
                    other.push(format!("{rows} x {cols} at {s}: {} of {} words", differing(&got, &want), got.len()));
                }
            }
        }
        assert!(other.is_empty(), "not the bits of a step's product:\n{}", other.join("\n"));
    }

    /// The experts by expert at Qwen4-35B-A3B's shapes, experts of 1 to 19 pairs: experts_many's bits.
    #[test]
    fn the_experts_by_expert_as_kquant_kernels_have_them() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (cols, ff) = (2048usize, 512usize);
        let spans = [1usize, 8, 19, 5, 16, 3];
        let pairs: usize = spans.iter().sum();
        let mut other: Vec<String> = vec![];
        for (which, (gk, down)) in [(Iq4xs, Q4k), (Q5k, Q6k), (Q4k, Iq4xs)].into_iter().enumerate() {
            let layout = kk::Layout::new(cols, ff, [gk, gk, down]);
            let mut layer = vec![0u8; spans.len() * layout.bytes()];
            for e in 0..spans.len() as u64 {
                let m = [random_blocks(gk, ff * cols / 256, 60 + 3 * e), random_blocks(gk, ff * cols / 256, 61 + 3 * e), random_blocks(down, cols * ff / 256, 62 + 3 * e)];
                kk::pack_expert([(&m[0], gk), (&m[1], gk), (&m[2], down)], cols, ff, &mut layer[e as usize * layout.bytes()..][..layout.bytes()]);
            }
            let hot = gpu.weights(&layer);
            let words = |v: &[u32]| gpu.weights(&v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
            let columns = |most: usize| -> Vec<u32> {
                let mut first = 0;
                let mut all = vec![];
                for (e, &span) in spans.iter().enumerate() {
                    (0..span).step_by(most).for_each(|at| all.extend([(e * layout.expert) as u32, (first + at) as u32, (span - at).min(most) as u32, 0]));
                    first += span;
                }
                all
            };
            let xrow: Vec<u32> = (0..pairs as u32).map(|p| p * 7 % 23).collect();
            let xrow_b = words(&xrow);
            for (part, kq, rows, inputs, at) in [("up", gk, ff, cols, layout.gate), ("down", down, cols, ff, 2 * layout.gate)] {
                let x = gpu.weights(bytes(&(0..23).flat_map(|t| input(inputs, 70 + t)).collect::<Vec<f32>>()));
                let constants = [("ROWS", rows as f64), ("BLOCKS", (inputs / 256) as f64), ("AT", at as f64)];
                let compute = |source: &str, clear: bool, most: usize, groups: &dyn Fn(usize) -> (u32, u32, u32)| {
                    let (c, y) = (columns(most), gpu.storage((pairs * rows * 4) as u64));
                    run(&gpu, &gpu.kernel_as(source, &constants, clear), &[&words(&c), &hot, &x, &y, &xrow_b], groups(c.len() / 4), &y, pairs * rows)
                };
                let want = compute(&kk::experts_many(kq), true, kk::te(), &|n| kk::product_groups(rows, n, kk::RE, 1));
                for s in shapes(&gpu, which, |s| s.parts == 1 && s.fits(inputs) && rows % s.rows_a_group() == 0) {
                    let [y, z] = tiles(s, rows);
                    let got = compute(&by_expert(kq, inputs, s), false, s.positions, &|n| (n as u32, y, z));
                    if got != want {
                        other.push(format!("{part} in {kq:?} at {s}: {} of {} words", differing(&got, &want), got.len()));
                    }
                }
            }
        }
        assert!(other.is_empty(), "not the bits of experts_many:\n{}", other.join("\n"));
    }

    /// A mixer's up product and output in one, for a run that ends inside a workgroup's positions and streams that end
    /// inside its elements: every word that the product's step kernel and then qwen4_kernels' `combine` write, in each
    /// packing, with one, two and four of an element's rows to a thread.
    #[test]
    fn a_mixers_up_product_and_output_in_one_as_the_two_kernels() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (d, low, count) = (200usize, 256usize, 21usize);
        let rows = 4 * d;
        let limits = gpu.device.limits();
        let mut other: Vec<String> = vec![];
        for (which, kq) in [Q6k, Q4k, Q5k, Iq4xs].into_iter().enumerate() {
            let mut packed = vec![0; kk::vram_bytes(kq, rows, low)];
            kk::pack(kq, &random_blocks(kq, rows * low / 256, 90), &mut packed);
            let a: Vec<f32> = (0..count as u64).flat_map(|t| input(low, 91 + t)).collect();
            let n: Vec<f32> = (0..count as u64).flat_map(|t| input(rows, 130 + t)).collect();
            let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
            let (w_b, a_b, n_b) = (gpu.weights(&packed), gpu.weights(bytes(&a)), gpu.weights(bytes(&n)));
            let constants = [("ROWS", rows as f64), ("BLOCKS", (low / 256) as f64), ("D", d as f64)];
            let (g, h) = (gpu.storage((count * rows * 4) as u64), gpu.storage((count * d * 4) as u64));
            run(&gpu, &gpu.kernel(&kk::product(kq, 1, 1), &constants[..2]), &[&pos, &w_b, &a_b, &g], kk::product_groups(rows, count, 1, 1), &g, count * rows);
            let want = run(&gpu, &gpu.kernel(&k::combine(), &constants[2..]), &[&n_b, &g, &h], (d.div_ceil(64) as u32, count as u32, 1), &h, count * d);
            assert!(want.iter().any(|&w| w != 0), "{kq:?}: the mixer's output is all zeros");
            let all = ["1x2x16g128", "1x4x4", "1x1x16g128", "1x4x8g128", "1x2x8", "1x1x8g256/ahead", "1x2x8g128/exp", "1x4x2g32"];
            for s in all.iter().enumerate().filter(|(i, _)| which == 0 || (i + which) % 3 == 0).map(|(_, s)| s.parse::<Reads>().unwrap()) {
                if !serves_mixer(&s, low) || mixer_memory(&s) > limits.max_compute_workgroup_storage_size as usize || s.group > limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) as usize {
                    continue;
                }
                let h = gpu.storage((count * d * 4) as u64);
                let [t, y, z] = mixer_grid(s, d);
                let got = run(&gpu, &gpu.kernel_as(&mixer_up(kq, low, s), &constants, false), &[&pos, &w_b, &a_b, &h, &n_b], (count.div_ceil(t as usize) as u32, y, z), &h, count * d);
                if got != want {
                    other.push(format!("{kq:?} at {s}: {} of {} words", differing(&got, &want), got.len()));
                }
            }
        }
        assert!(other.is_empty(), "not the bits of the product and of combine:\n{}", other.join("\n"));
    }
}
