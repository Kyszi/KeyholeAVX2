//! A long piece's dense products on AMD's matrix units (`super::AMD`), written for the places in a tile of the components
//! each of a subgroup's threads holds: thread t of 64 holds the int32 sums of rows 4 j + t / 16 at column t % 16, j = 0
//! to 3, as the units' probe finds them on this PC's RX 7900 GRE (`super::probe`; `super::as_written` checks them at the
//! load). The arithmetic is `super::product`'s, the same operations in the same order for every output, so every output
//! has the same bits (`kbench mma exact` holds them against the CPU's arithmetic). What differs is how the work is laid
//! out:
//!
//! - Each tile's sums are added into its outputs as soon as its eight products are made, so that few of them are held in
//!   registers, and a subgroup can take more tiles: a workgroup takes more rows, and each position's limbs, made once for
//!   each workgroup, serve more of them.
//! - The rows' scales are kept in workgroup memory in the order of the components a thread holds, so that a thread reads
//!   its tile's four rows' scales at once, and a position's 2^-S (and Σx) once for its column.
//! - With two stages of workgroup memory, a block's weights and limbs are staged while the block before is multiplied, and
//!   a block takes one barrier.
//! - The packed codes are unpacked four weights at a time in a word.

use super::{op, Codes, Shape, Spv, LEVELS};

/// Whether a run's products take the placed kernels where AMD's units are as they are written for (`super::as_written`):
/// unless KEYHOLE_MMA_PLACED=0, or KEYHOLE_MMA_SHAPE names a shape for the engine's own kernels.
pub fn wanted() -> bool {
    std::env::var_os("KEYHOLE_MMA_PLACED").is_none_or(|v| v != "0") && std::env::var_os("KEYHOLE_MMA_SHAPE").is_none()
}

/// Two subgroups of 64 rows by 32 positions, tiles of 2 x 2 each: the fastest for most of Qwen4-35B-A3B's products on an
/// RX 7900 GRE (`kbench mma placed`).
pub const SHAPE: Shape = Shape { rt: 64, pt: 32, tr: 2, tp: 2 };

/// The 260-row products (the mixers' down): two subgroups of 64 rows by 16 positions, tiles of 2 x 1.
pub const FEW_ROWS: Shape = Shape { rt: 64, pt: 16, tr: 2, tp: 1 };

/// Four subgroups of 128 rows by 32 positions: the Q4_K and Q5_K products of 4,096 rows or more, whose positions' limbs
/// (with their sums) cost the more, served to twice the rows. Products of fewer than 512 rows: `FEW_ROWS`.
pub const WIDE_ROWS: Shape = Shape { rt: 128, pt: 32, tr: 2, tp: 2 };

/// The shape of a run's product over `rows` rows of `blocks` blocks in `codes`: KEYHOLE_MMA_PLACED's (rt,pt,tr,tp) where it
/// names one, else `rule`'s; `SHAPE` where it does not fit.
pub fn shape_for(codes: Codes, rows: u32, blocks: u32) -> Shape {
    let sh = switch().unwrap_or_else(|| rule(codes, rows));
    if fits(sh, blocks, codes, false).is_ok() { sh } else { SHAPE }
}

/// The shapes measured on an RX 7900 GRE (`kbench mma placed`): `WIDE_ROWS` for Q4_K and Q5_K of 4,096 rows or more,
/// `FEW_ROWS` for fewer than 512 rows, else `SHAPE`. A card's tune may name others for a class of products (`Asked`).
pub fn rule(codes: Codes, rows: u32) -> Shape {
    match Class::of(rows) {
        Class::Tall if matches!(codes, Codes::Q4k | Codes::Q5k) => WIDE_ROWS,
        Class::Few => FEW_ROWS,
        _ => SHAPE,
    }
}

/// KEYHOLE_MMA_PLACED's shape, where it names one: every product's, whatever a tune names.
fn switch() -> Option<Shape> {
    std::env::var("KEYHOLE_MMA_PLACED").ok().and_then(|v| v.parse::<Shape>().ok())
}

/// The shape of a run's product as a load with the shapes `asked` takes it (crate::tune::Set): KEYHOLE_MMA_PLACED's where
/// it names one, else `asked`'s for the product's class where it names one that fits, else `shape_for`'s.
pub fn shape_in(asked: &Asked, codes: Codes, rows: u32, blocks: u32) -> Shape {
    match (switch(), asked.of(codes, rows, blocks * 32)) {
        (None, Some(sh)) if fits(sh, blocks, codes, false).is_ok() => sh,
        _ => shape_for(codes, rows, blocks),
    }
}

/// The classes of a run's products by their rows, as `rule` takes a shape by them: fewer than 512 rows (the mixers' down
/// products, 260), 512 to 4,095, and 4,096 or more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Few,
    Mid,
    Tall,
}

impl Class {
    pub fn of(rows: u32) -> Class {
        match rows {
            0..512 => Class::Few,
            512..4096 => Class::Mid,
            _ => Class::Tall,
        }
    }

    /// Its word in a list of shapes (`Asked`).
    pub fn word(self) -> &'static str {
        match self {
            Class::Few => "few",
            Class::Mid => "mid",
            Class::Tall => "tall",
        }
    }

    /// Rows of a product of the class, as the tune's source hashes take one (crate::tune::sources).
    pub fn rows(self) -> u32 {
        match self {
            Class::Few => 256,
            Class::Mid => 1024,
            Class::Tall => 4096,
        }
    }
}

/// Codes' word in a list of shapes: those of the read's shapes (crate::kquant_reads::name_of), q8, and iq4 for IQ4_NL.
pub fn name_of(codes: Codes) -> &'static str {
    match codes {
        Codes::Q8 => "q8",
        Codes::Iq4 => "iq4",
        Codes::Iq4xs => "iq4xs",
        Codes::Q4k => "q4k",
        Codes::Q5k => "q5k",
        Codes::Q6k => "q6k",
    }
}

fn codes_of(word: &str) -> Option<Codes> {
    [Codes::Q8, Codes::Iq4, Codes::Iq4xs, Codes::Q4k, Codes::Q5k, Codes::Q6k].into_iter().find(|&c| name_of(c) == word)
}

/// The products a shape of a list is for: their codes, their rows' length in weights, and their class of rows; written
/// "q5k@2048:tall".
pub fn key(codes: Codes, cols: u32, class: Class) -> String {
    format!("{}@{cols}:{}", name_of(codes), class.word())
}

/// Shapes of the placed kernels in the place of `rule`'s, each for the products of one packing, length of row and class
/// of rows (`Class`), as a tune names them (crate::tune::Set): "q8@8192:few=64x16x2x1,q5k@2048:tall=128x64x2x2", a shape
/// as rows and positions a workgroup and tiles of 16 x 16 a subgroup along each. None: `rule`'s for every product.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Asked {
    entries: Vec<(Codes, u32, Class, Shape)>,
}

impl Asked {
    /// The shape it names for a product of `rows` rows of `cols` weights in `codes`, if it names one.
    pub fn of(&self, codes: Codes, rows: u32, cols: u32) -> Option<Shape> {
        let class = Class::of(rows);
        self.entries.iter().find(|e| (e.0, e.1, e.2) == (codes, cols, class)).map(|e| e.3)
    }

    /// This list with `over`'s entries in the place of its own of the same products.
    pub fn merged(&self, over: &Asked) -> Asked {
        let mut entries: Vec<(Codes, u32, Class, Shape)> = self.entries.iter().filter(|e| !over.entries.iter().any(|o| (o.0, o.1, o.2) == (e.0, e.1, e.2))).copied().collect();
        entries.extend(over.entries.iter().copied());
        Asked { entries }
    }

    /// Its entries, each as the list writes it.
    pub fn entries(&self) -> Vec<String> {
        self.entries.iter().map(|&(codes, cols, class, sh)| format!("{}={}", key(codes, cols, class), written(sh))).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// What keeps a card of these limits from running a shape it names, if anything does: its threads a workgroup, or its
    /// workgroup memory.
    pub fn too_large(&self, limits: &wgpu::Limits) -> Option<String> {
        self.entries.iter().find_map(|&(codes, cols, class, sh)| {
            let threads = sh.threads(super::AMD);
            let bytes = lds_bytes(sh, codes, false);
            (threads > limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) || bytes > limits.max_compute_workgroup_storage_size).then(|| format!("{}={} takes {threads} threads a workgroup and {bytes} bytes of workgroup memory, more than this card has", key(codes, cols, class), written(sh)))
        })
    }
}

/// A shape as a list of them writes it: rows x positions x tiles along the rows x tiles along the positions.
pub fn written(sh: Shape) -> String {
    format!("{}x{}x{}x{}", sh.rt, sh.pt, sh.tr, sh.tp)
}

/// A shape as `written` writes it.
pub fn shape_of(text: &str) -> Result<Shape, String> {
    let bad = || format!("{text}: a shape is ROWSxPOSITIONSxTILESxTILES, as 64x32x2x2");
    let n: Vec<u32> = text.split('x').map(|n| n.parse::<u32>().map_err(|_| bad())).collect::<Result<_, _>>()?;
    match n[..] {
        [rt, pt, tr, tp] => Ok(Shape { rt, pt, tr, tp }),
        _ => Err(bad()),
    }
}

impl std::str::FromStr for Asked {
    type Err = String;
    fn from_str(s: &str) -> Result<Asked, String> {
        let mut entries: Vec<(Codes, u32, Class, Shape)> = vec![];
        for entry in s.split(',').map(str::trim).filter(|e| !e.is_empty()) {
            let bad = || format!("{entry}: an entry is KIND@COLS:CLASS=SHAPE, as q5k@2048:tall=128x32x2x2 (KIND q8, iq4, iq4xs, q4k, q5k or q6k; CLASS few, mid or tall)");
            let (what, shape) = entry.split_once('=').ok_or_else(bad)?;
            let (kind, rest) = what.split_once('@').ok_or_else(bad)?;
            let (cols, class) = rest.split_once(':').ok_or_else(bad)?;
            let codes = codes_of(kind).ok_or_else(bad)?;
            let cols: u32 = cols.parse().map_err(|_| bad())?;
            let class = [Class::Few, Class::Mid, Class::Tall].into_iter().find(|c| c.word() == class).ok_or_else(bad)?;
            let sh = shape_of(shape)?;
            fits(sh, cols / 32, codes, false).map_err(|why| format!("{entry}: {why}"))?;
            if cols % 32 != 0 || entries.iter().any(|e| (e.0, e.1, e.2) == (codes, cols, class)) {
                return Err(format!("{entry}: rows of a whole number of blocks of 32, and one entry for each kind of product"));
            }
            entries.push((codes, cols, class, sh));
        }
        Ok(Asked { entries })
    }
}

impl std::fmt::Display for Asked {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.entries().join(","))
    }
}

/// Whether a product's workgroups take its tiles of rows first (`product`): where its rows are of 16 blocks or fewer (512
/// weights), unless KEYHOLE_PLACED_ACROSS says (0: never, 1: always).
fn across_rows(_rows: u32, blocks: u32) -> bool {
    match std::env::var("KEYHOLE_PLACED_ACROSS").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => blocks <= 16,
    }
}

/// Whether `product` writes a kernel of shape `sh` for `blocks` blocks in `codes`, and if not why.
pub fn fits(sh: Shape, _blocks: u32, codes: Codes, two: bool) -> Result<(), String> {
    let Shape { rt, pt, tr, tp } = sh;
    if [rt, pt, tr, tp].contains(&0) || rt % (16 * tr) != 0 || pt % (16 * tp) != 0 {
        return Err("rows and positions a workgroup in whole tiles of 16, tr and tp of them a subgroup".into());
    }
    let threads = 64 * (rt / (16 * tr)) * (pt / (16 * tp));
    if threads > 1024 {
        return Err(format!("{threads} threads a workgroup, more than 1,024"));
    }
    // A position's limbs are made by 1, 2, 4 or 8 threads; with more threads than 8 a position, by the first whole
    // subgroups, 8 a position.
    let per = (threads / pt).min(8);
    if threads % pt != 0 || ![1, 2, 4, 8].contains(&per) || (per * pt < threads && (per * pt) % 64 != 0) {
        return Err(format!("{threads} threads for {pt} positions: 1, 2, 4 or 8 a position, or whole subgroups of 8 a position"));
    }
    let bw = words(codes).0;
    if (rt * bw) % threads != 0 || rt > threads {
        return Err(format!("{rt} rows for {threads} threads: every thread as many code words, and one a row's scales"));
    }
    let bytes = lds_bytes(sh, codes, two);
    if bytes > 64 << 10 {
        return Err(format!("{bytes} bytes of workgroup memory, more than 64 KB"));
    }
    Ok(())
}

/// The limbs of rows of x ahead of `product_from` with `made`, for a product whose positions' limbs are made by `per` threads
/// each (`vals` = 32 / per numbers): `super::limbs`'s kernel and arithmetic (`super::block_limbs`, eight threads a block of 32,
/// each 4 numbers), each record of `super::RECORD` vec4 laid out by the product's parts: part P's bytes are the four limbs
/// of its numbers 8 P on, limb after limb (vals bytes each), then 2^-S and Σx at the record's ninth vec4.
pub fn limbs(blocks: u32, mins: bool, per: u32) -> Vec<u32> {
    assert!(blocks.is_multiple_of(32) || 32 % blocks == 0, "a workgroup's 32 blocks are whole rows or of one row");
    assert!([1, 2, 4, 8].contains(&per), "1, 2, 4 or 8 threads a position");
    let vals = 32 / per;
    let mut s = Spv::new([super::THREADS, 1, 1], &[op::GROUP_NON_UNIFORM, op::GROUP_NON_UNIFORM_ARITHMETIC, op::GROUP_NON_UNIFORM_CLUSTERED], &[]);
    let (u, f) = (s.u32t(), s.f32t());
    let v4 = s.ty(op::TYPE_VECTOR, &[f, 4]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let pp = s.uniform4(0);
    let x = s.storage(1, v4, 16);
    let out = s.storage(2, u, 4);
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let gx = s.op(op::COMPOSITE_EXTRACT, u, &[group, 0]);
    let gy = s.op(op::COMPOSITE_EXTRACT, u, &[group, 1]);
    let (c0, c1, c8) = (s.cu(0), s.cu(1), s.cu(8));
    let g = s.udiv(tid, c8);
    let part = s.umod(tid, c8);
    let (row, b) = if blocks >= 32 {
        let c32 = s.cu(32);
        let at = s.imul(gy, c32);
        (gx, s.iadd(at, g))
    } else {
        let (rows_c, blocks_c) = (s.cu(32 / blocks), s.cu(blocks));
        let r = s.imul(gx, rows_c);
        let within = s.udiv(g, blocks_c);
        (s.iadd(r, within), s.umod(g, blocks_c))
    };
    let count = s.field(pp, 1);
    let last = s.op(op::I_SUB, u, &[count, c1]);
    let inside = s.ult(row, count);
    let row = s.umin(row, last);
    let blocks_c = s.cu(blocks);
    let rec = s.imul(row, blocks_c);
    let rec = s.iadd(rec, b);
    let at = s.imul(rec, c8);
    let at = s.iadd(at, part);
    let px = s.at(op::STORAGE_BUFFER, v4, x, at);
    let v = s.load(v4, px);
    let xs: Vec<u32> = (0..4).map(|e| s.op(op::COMPOSITE_EXTRACT, f, &[v, e])).collect();
    let made = super::block_limbs(&mut s, &xs, 8, mins);
    s.when(inside, |s| {
        let words = s.cu(super::RECORD * 4);
        let base = s.imul(rec, words);
        // This thread's numbers 4 part on: the product's part P = 4 part / vals, at word P vals + j vals / 4 + part % (vals / 4).
        let (cv, cq) = (s.cu(vals), s.cu(vals / 4));
        let four = s.cu(4);
        let p4 = s.imul(part, four);
        let big = s.udiv(p4, cv);
        let big = s.imul(big, cv);
        let small = s.umod(part, cq);
        let mine = s.iadd(big, small);
        let mine = s.iadd(base, mine);
        for j in 0..4usize {
            let mut word = c0;
            for (e, four) in made.bytes.iter().enumerate() {
                let byte = match j {
                    3 => {
                        let top = s.bitcast(u, four[3]);
                        let c255 = s.cu(255);
                        s.op(op::BITWISE_AND, u, &[top, c255])
                    }
                    _ => four[j],
                };
                let at = s.cu(8 * e as u32);
                let byte = s.op(op::SHIFT_LEFT_LOGICAL, u, &[byte, at]);
                word = s.op(op::BITWISE_OR, u, &[word, byte]);
            }
            let cj = s.cu(j as u32 * (vals / 4));
            let at = s.iadd(mine, cj);
            let po = s.at(op::STORAGE_BUFFER, u, out, at);
            s.store(po, word);
        }
        let lead = s.ieq(part, c0);
        s.when(lead, |s| {
            let c32 = s.cu(32);
            let at = s.iadd(base, c32);
            let po = s.at(op::STORAGE_BUFFER, u, out, at);
            let down = s.bitcast(u, made.down);
            s.store(po, down);
            let c33 = s.cu(33);
            let at = s.iadd(base, c33);
            let po = s.at(op::STORAGE_BUFFER, u, out, at);
            let sum = match made.sum {
                Some(sum) => s.bitcast(u, sum),
                None => c0,
            };
            s.store(po, sum);
        });
    });
    s.finish()
}

/// Words of a row's block of codes, and of its scales.
fn words(codes: Codes) -> (u32, u32) {
    let bw = match codes {
        Codes::Q8 | Codes::Q4k | Codes::Q5k | Codes::Q6k => 8,
        Codes::Iq4 | Codes::Iq4xs => 4,
    };
    let sw = match codes {
        Codes::Q8 | Codes::Iq4 => 1,
        Codes::Iq4xs | Codes::Q6k => 2,
        Codes::Q4k | Codes::Q5k => 4,
    };
    (bw, sw)
}

/// The workgroup memory a kernel of shape `sh` takes.
pub fn lds_bytes(sh: Shape, codes: Codes, two: bool) -> u32 {
    let stages = if two { 2 } else { 1 };
    let halves = codes == Codes::Q6k;
    let mins = matches!(codes, Codes::Q4k | Codes::Q5k);
    let tables = matches!(codes, Codes::Iq4 | Codes::Iq4xs);
    let stage = sh.rt * 32 + 4 * sh.pt * 32 + sh.rt * 4 * if halves { 2 } else { 1 } + sh.pt * 4 + if mins { sh.rt * 4 + sh.pt * 4 } else { 0 };
    stages * stage + if tables { 64 } else { 0 }
}

/// The workgroups for `rows` rows and `count` positions, as the engine dispatches a product's batch kernel: the positions in
/// x, the rows' tiles in y and z, 256 a row of the grid (`Shape::grid`).
pub fn grid(sh: Shape, rows: usize, count: usize) -> [u32; 3] {
    sh.grid(rows, count)
}

/// The product y = W x of a run's positions on AMD's units, for `rows` rows of `blocks` blocks of 32 weights in `codes`,
/// x [position][blocks * 32] and y in f32, each workgroup `sh.rt` rows and `sh.pt` positions; a position's outputs are
/// elements `at` on of its row of `row` in y. The bindings of the products' batch kernel: the run's length in the
/// uniform's second word (binding 0), w, x, y. With `two`, two stages of workgroup memory (`blocks` even).
pub fn product(rows: u32, blocks: u32, sh: Shape, codes: Codes, row: u32, at: u32, two: bool) -> Vec<u32> {
    product_from(rows, blocks, sh, codes, row, at, two, false)
}

/// `product`, with `made`: binding 2 holds each position's limbs as `limbs` made them ahead for this shape (`super::RECORD`
/// vec4 a position and block: by each of its `threads / pt` parts the four limbs' bytes of the part's numbers, then 2^-S
/// and Σx), which the workgroup copies in, in place of x.
#[allow(clippy::too_many_arguments)]
pub fn product_from(rows: u32, blocks: u32, sh: Shape, codes: Codes, row: u32, at: u32, two: bool, made: bool) -> Vec<u32> {
    kernel(rows, blocks, sh, codes, row, at, two, made, false)
}

/// Whether `mixer` writes a kernel of shape `sh` for an up product of `rows` rows: a workgroup's rows are whole
/// elements, four rows each, and the streams' width a whole number of them.
pub fn mixes(sh: Shape, rows: u32) -> bool {
    rows.is_multiple_of(4) && sh.rt.is_multiple_of(16) && (rows / 4).is_multiple_of(sh.rt / 4)
}

/// A mixer's up product and its output in one kernel: `product`'s kernel for the up product's `rows` rows (the four
/// streams' rows of each of rows / 4 elements, a stream's a width D = rows / 4 after the one before), which then, in the
/// place of the product's writes, makes the mixer's output of each element and position as qwen4_kernels' `combine` does
/// from the product it reads, h = (1/4) Σ_s n_s σ(g_s): the same operations in the same order on the same numbers, so that
/// g is neither written nor read again. A tile of 16 rows is four elements' rows of the four streams, row 4 s + e of
/// the tile that of stream s of the tile's element e: a thread holds the four rows 4 j + g of a tile, which are then
/// its element's four streams. Each row's sums are `product`'s (a row's sums do not depend on the rows beside it).
/// Bindings: the run's uniform, w, a [position][blocks * 32], h [position][D], and n [position][4][D] at binding 4.
pub fn mixer(rows: u32, blocks: u32, sh: Shape, codes: Codes) -> Vec<u32> {
    assert!(mixes(sh, rows), "{sh} for a mixer's up product of {rows} rows: whole elements a workgroup");
    kernel(rows, blocks, sh, codes, rows / 4, 0, false, false, true)
}

/// `product_from`'s kernel, or with `mixed` `mixer`'s.
#[allow(clippy::too_many_arguments)]
fn kernel(rows: u32, blocks: u32, sh: Shape, codes: Codes, row: u32, at: u32, two: bool, made: bool, mixed: bool) -> Vec<u32> {
    if let Err(why) = fits(sh, blocks, codes, two) {
        panic!("{sh} for {rows} x {} in {codes:?}: {why}", blocks * 32);
    }
    let (wr, wp) = (sh.rt / (16 * sh.tr), sh.pt / (16 * sh.tp));
    let threads = 64 * wr * wp;
    let per = (threads / sh.pt).min(8); // threads a position takes while its limbs are made
    let limb_threads = per * sh.pt; // the first subgroups, where the workgroup has more threads than that
    let vals = 32 / per; // numbers of the block each of them takes
    let (bw, sw) = words(codes);
    let nb = blocks / 8; // a K-quant row's blocks of 256
    let tables = matches!(codes, Codes::Iq4 | Codes::Iq4xs);
    let mins = matches!(codes, Codes::Q4k | Codes::Q5k);
    let halves = codes == Codes::Q6k;
    let sets = if halves { 2 } else { 1 };
    let stages = if two { 2 } else { 1 };
    let ast = 32u32; // bytes of a row's block of weights, and of a position's of a limb
    // KEYHOLE_PLACED_SPLIT: each block's first 16 weights (and numbers) in a region of their own, the last 16 in another, so
    // that a matrix's 16 rows of 16 bytes are 256 bytes in a row of workgroup memory.
    let split = std::env::var_os("KEYHOLE_PLACED_SPLIT").is_none_or(|v| v != "0");
    let cut = super::CUT.load(std::sync::atomic::Ordering::Relaxed); // timing only (`super::cut`)
    let rs = if split { 16 } else { ast }; // bytes between rows (positions) in a region
    let mut s = Spv::new([threads, 1, 1], &[op::FLOAT16, op::INT8, op::GROUP_NON_UNIFORM, op::GROUP_NON_UNIFORM_ARITHMETIC, op::GROUP_NON_UNIFORM_CLUSTERED, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, i, f, h) = (s.u32t(), s.i32t(), s.f32t(), s.f16t());
    let (i8t, u8t) = (s.i8t(), s.ty(op::TYPE_INT, &[8, 0]));
    let v4 = s.ty(op::TYPE_VECTOR, &[f, 4]);
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let pp = s.uniform4(0);
    let w = s.storage(1, u, 4);
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let x = if made { s.storage(2, u4, 16) } else { s.storage(2, v4, 16) };
    let y = s.storage(3, f, 4);
    let normed = if mixed { s.storage(4, f, 4) } else { 0 };
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    // Workgroup memory, `stages` times over: the weights' bytes, the four limbs, the rows' scales (a vec4 for the four
    // rows of a tile a thread holds: row 16 T + 4 j + g at vec4 4 T + g, component j; Q6_K's second halves after the first
    // halves), the positions' 2^-S; Q4_K's and Q5_K's -dmin m by row, as the scales, and Σx by position.
    let aq = s.shared(i8t, stages * sh.rt * ast);
    let limbs = [s.shared(u8t, stages * sh.pt * ast), s.shared(u8t, stages * sh.pt * ast), s.shared(u8t, stages * sh.pt * ast), s.shared(i8t, stages * sh.pt * ast)];
    let dl = s.shared(v4, stages * sets * sh.rt / 4);
    let el = s.shared(f, stages * sh.pt);
    let ml = if mins { s.shared(v4, stages * sh.rt / 4) } else { 0 };
    let sl = if mins { s.shared(f, stages * sh.pt) } else { 0 };
    let nl = if tables { s.shared(i, 16) } else { 0 };
    let ma = s.mat(i8t, op::USE_A);
    let mbu = s.mat(u8t, op::USE_B);
    let mbi = s.mat(i8t, op::USE_B);
    let mc = s.mat(i, op::USE_ACC);
    let zero_i = s.ci(0);
    let zc = s.fill(mc, zero_i);
    let k256 = s.ci(256);
    let m256 = s.fill(mc, k256);
    let zero_f = s.cf(0.0);
    let nan = s.cf(f32::NAN);
    let (c0, c1, c2, c4, c8, c16) = (s.cu(0), s.cu(1), s.cu(2), s.cu(4), s.cu(8), s.cu(16));
    let gx = s.op(op::COMPOSITE_EXTRACT, u, &[group, 0]);
    let gy = s.op(op::COMPOSITE_EXTRACT, u, &[group, 1]);
    let gz = s.op(op::COMPOSITE_EXTRACT, u, &[group, 2]);
    let c256 = s.cu(256);
    let gz256 = s.imul(gz, c256);
    let tile = s.iadd(gy, gz256);
    let tiles = s.cu(rows.div_ceil(sh.rt));
    let live = s.ult(tile, tiles);
    // With `across`, the live workgroups in the order the device starts them take a position tile's every tile of rows
    // before the next position tile: workgroup L = x + X y of them (X the grid's width, the run's tiles of positions)
    // takes tile of rows L % tiles and tile of positions L / tiles. The products of few blocks a row (the mixers' up of
    // 8, the shared expert's down of 16) were 6 to 11% faster so on an RX 7900 GRE; the others slower.
    let across = across_rows(rows, blocks);
    let (gx, tile) = if across {
        let size = s.builtin(u3, op::NUM_WORKGROUPS);
        let width = s.op(op::COMPOSITE_EXTRACT, u, &[size, 0]);
        let l = s.imul(tile, width);
        let l = s.iadd(l, gx);
        (s.udiv(l, tiles), s.umod(l, tiles))
    } else {
        (gx, tile)
    };
    // Variables of the function: each tile's outputs, and the next block's words as they come.
    let tot: Vec<Vec<Vec<u32>>> = (0..sh.tr).map(|_| (0..sh.tp).map(|_| (0..4).map(|_| s.local(f)).collect()).collect()).collect();
    let wn = sh.rt * bw / threads; // code words a thread
    let next_w: Vec<u32> = (0..wn).map(|_| s.local(u)).collect();
    let next_h: Vec<u32> = (0..wn).filter(|_| matches!(codes, Codes::Q5k | Codes::Q6k)).map(|_| s.local(u)).collect(); // Q5_K's fifth bits (Q6_K's high two) of the same weights
    let next_d: Vec<u32> = (0..sw).map(|_| s.local(u)).collect();
    let next_x: Vec<u32> = (0..if made { 0 } else { vals / 4 }).map(|_| s.local(v4)).collect();
    // With `made`: the thread's words of each limb (vals / 4 a limb), and its position's 2^-S and Σx.
    let next_l: Vec<u32> = (0..if made { vals / 4 } else { 0 }).map(|_| s.local(u4)).collect();
    let next_e: Vec<u32> = (0..if made { 1 } else { 0 }).map(|_| s.local(u4)).collect();
    s.when(live, |s| {
        let rt_c = s.cu(sh.rt);
        let rbase = s.imul(tile, rt_c);
        let pt_c = s.cu(sh.pt);
        let first = s.imul(gx, pt_c);
        let count = s.field(pp, 1);
        let wr_c = s.cu(wr);
        let wrow = s.umod(wave, wr_c);
        let wpos = s.udiv(wave, wr_c);
        let g = s.udiv(lane, c16); // the rows 4 j + g of a tile a thread holds
        let n = s.umod(lane, c16); // its column
        if tables {
            let few = s.ult(tid, c16);
            s.when(few, |s| {
                let mut level = s.ci(LEVELS[15]);
                for (k, &v) in LEVELS.iter().enumerate().take(15).rev() {
                    let ck = s.cu(k as u32);
                    let is = s.ieq(tid, ck);
                    let cv = s.ci(v);
                    level = s.select(i, is, cv, level);
                }
                let pn = s.at(op::WORKGROUP, i, nl, tid);
                s.store(pn, level);
            });
            s.barrier();
        }
        for &v in tot.iter().flatten().flatten() {
            s.store(v, zero_f);
        }
        let len = s.op(op::COOPERATIVE_MATRIX_LENGTH, u, &[mc]);
        let ok = s.ieq(len, c4);
        let last_row = s.cu(rows - 1);
        // The matrix's row that is row `r` of the workgroup's: the one after the workgroup's first by as much, clamped to the
        // last; or with `mixed`, where a tile of 16 is four elements' rows of the four streams, that of stream r % 16 / 4 of
        // element r / 16 * 4 + r % 4 of the workgroup's rt / 4. (A product's kernel gets no word from this that it did not
        // have: a tune's entries are hashed from its words, crate::tune::sources.)
        let (width, ebase) = match mixed {
            true => {
                let quarter = s.cu(sh.rt / 4);
                (s.cu(rows / 4), s.imul(tile, quarter))
            }
            false => (0, 0),
        };
        let row_of = |s: &mut Spv, r: u32| -> u32 {
            if !mixed {
                let r = s.iadd(rbase, r);
                return s.umin(r, last_row);
            }
            let (c4, c16) = (s.cu(4), s.cu(16));
            let t16 = s.udiv(r, c16);
            let e = s.imul(t16, c4);
            let within = s.umod(r, c4);
            let e = s.iadd(e, within);
            let e = s.iadd(ebase, e);
            let in16 = s.umod(r, c16);
            let stream = s.udiv(in16, c4);
            let over = s.imul(stream, width);
            s.iadd(e, over)
        };
        let last_pos = s.op(op::I_SUB, u, &[count, c1]);
        let per_c = s.cu(per);
        let pl = s.udiv(tid, per_c); // the position whose limbs this thread makes
        let part = s.umod(tid, per_c);
        // A position past the run is computed again from the last one, and not written.
        let xr = s.iadd(first, pl);
        let xr = s.umin(xr, last_pos);
        let row4 = s.cu(blocks * 8);
        let xbase = s.imul(xr, row4);
        let q4 = s.cu(vals / 4);
        let pq = s.imul(part, q4);
        let xbase = s.iadd(xbase, pq);
        let row_words = s.cu(blocks * bw);
        let bw_c = s.cu(bw);
        let small = s.ult(tid, rt_c);
        let drow = row_of(s, tid);
        let blocks_n = s.cu(blocks);
        let dhalf0 = s.imul(drow, blocks_n);
        let scales = s.cu(rows * blocks * bw);
        let (kb, nb_c) = (s.cu(match codes { Codes::Q5k => 44, Codes::Q6k => 52, _ => 36 }), s.cu(nb)); // a K-quant block's words (Q6_K's without d)
        let tails = s.cu(if halves { rows * nb * 52 } else { 0 }); // Q6_K's d, after every block's other words
        // Where this thread's scales go: the vec4 of its row's tile and place g, its component.
        let c4_ = s.cu(4);
        let dtile = s.udiv(tid, c16);
        let dslot = s.imul(dtile, c4_);
        let dg = s.umod(tid, c4_);
        let dslot = s.iadd(dslot, dg);
        let dwithin = s.umod(tid, c16);
        let dcomp = s.udiv(dwithin, c4_);
        // A K-quant row's block of 256 that unit b is in, as its first word (Q4_K) or its number (IQ4_XS's tails).
        let block_of = |s: &mut Spv, r: u32, b: u32| {
            let rb = s.imul(r, nb_c);
            let b8 = s.udiv(b, c8);
            s.iadd(rb, b8)
        };
        // The words of block `b` this thread stages, asked of the memory into the variables.
        let fetch = |s: &mut Spv, b: u32| {
            let bb = s.imul(b, bw_c);
            for k in 0..if cut & super::CUT_WEIGHTS != 0 { 0 } else { wn } {
                let off = s.cu(threads * k);
                let wi = s.iadd(tid, off);
                let row = s.udiv(wi, bw_c);
                let kw = s.umod(wi, bw_c);
                let r = row_of(s, row);
                let at = match codes {
                    Codes::Q4k | Codes::Q5k => {
                        let blk = block_of(s, r, b);
                        let at0 = s.imul(blk, kb);
                        let j = s.umod(b, c8);
                        let g2 = s.udiv(j, c2);
                        let g8 = s.imul(g2, c8);
                        if codes == Codes::Q5k {
                            let at = s.iadd(at0, c4);
                            let at = s.iadd(at, kw);
                            let pw = s.at(op::STORAGE_BUFFER, u, w, at);
                            let word = s.load(u, pw);
                            s.store(next_h[k as usize], word);
                        }
                        let qs = s.cu(if codes == Codes::Q5k { 12 } else { 4 });
                        let at = s.iadd(at0, qs);
                        let at = s.iadd(at, g8);
                        s.iadd(at, kw)
                    }
                    Codes::Q6k => {
                        let blk = block_of(s, r, b);
                        let at0 = s.imul(blk, kb);
                        let j = s.umod(b, c8);
                        let half = s.udiv(j, c4);
                        let h8 = s.imul(half, c8);
                        let c32 = s.cu(32);
                        let at = s.iadd(at0, c32);
                        let at = s.iadd(at, h8);
                        let at = s.iadd(at, kw);
                        let pw = s.at(op::STORAGE_BUFFER, u, w, at);
                        let word = s.load(u, pw);
                        s.store(next_h[k as usize], word);
                        let h16 = s.iadd(h8, h8);
                        let odd = s.op(op::BITWISE_AND, u, &[j, c1]);
                        let o8 = s.imul(odd, c8);
                        let at = s.iadd(at0, h16);
                        let at = s.iadd(at, o8);
                        s.iadd(at, kw)
                    }
                    _ => {
                        let rw = s.imul(r, row_words);
                        let at = s.iadd(rw, bb);
                        s.iadd(at, kw)
                    }
                };
                let pw = s.at(op::STORAGE_BUFFER, u, w, at);
                let word = s.load(u, pw);
                s.store(next_w[k as usize], word);
            }
            s.when(small, |s| {
                for k in 0..sw {
                    let at = match codes {
                        Codes::Q8 | Codes::Iq4 => {
                            let half = s.iadd(dhalf0, b);
                            let hw = s.udiv(half, c2);
                            s.iadd(scales, hw)
                        }
                        Codes::Iq4xs => {
                            let blk = block_of(s, drow, b);
                            let at = s.imul(blk, c2);
                            let ck = s.cu(k);
                            let at = s.iadd(at, ck);
                            s.iadd(scales, at)
                        }
                        Codes::Q4k | Codes::Q5k => {
                            let blk = block_of(s, drow, b);
                            let at = s.imul(blk, kb);
                            let ck = s.cu(k);
                            s.iadd(at, ck)
                        }
                        Codes::Q6k => {
                            let blk = block_of(s, drow, b);
                            if k == 0 {
                                let at = s.imul(blk, kb);
                                let j = s.umod(b, c8);
                                let half = s.udiv(j, c4);
                                let h2_ = s.imul(half, c2);
                                let m = s.umod(j, c4);
                                let m2 = s.udiv(m, c2);
                                let c48 = s.cu(48);
                                let at = s.iadd(at, c48);
                                let at = s.iadd(at, h2_);
                                s.iadd(at, m2)
                            } else {
                                let hw = s.udiv(blk, c2);
                                s.iadd(tails, hw)
                            }
                        }
                    };
                    let pw = s.at(op::STORAGE_BUFFER, u, w, at);
                    let word = s.load(u, pw);
                    s.store(next_d[k as usize], word);
                }
            });
            if cut & super::CUT_LIMBS != 0 {
                return;
            }
            if made {
                // The record of (position, block): the thread's part's vec4 (vals / 4 of them), then 2^-S and Σx.
                let nine = s.cu(super::RECORD);
                let rec = s.imul(xr, blocks_n);
                let rec = s.iadd(rec, b);
                let rec = s.imul(rec, nine);
                let mine = s.cu(vals / 4);
                let mine = s.imul(part, mine);
                let mine = s.iadd(rec, mine);
                for (w4, &var) in next_l.iter().enumerate() {
                    let o = s.cu(w4 as u32);
                    let at = s.iadd(mine, o);
                    let p = s.at(op::STORAGE_BUFFER, u4, x, at);
                    let v = s.load(u4, p);
                    s.store(var, v);
                }
                let lead = s.ieq(part, c0);
                s.when(lead, |s| {
                    let c8_ = s.cu(8);
                    let at = s.iadd(rec, c8_);
                    let p = s.at(op::STORAGE_BUFFER, u4, x, at);
                    let v = s.load(u4, p);
                    s.store(next_e[0], v);
                });
                return;
            }
            let load_x = |s: &mut Spv| {
                let b8 = s.imul(b, c8);
                let xb = s.iadd(xbase, b8);
                for k4 in 0..vals / 4 {
                    let ck = s.cu(k4);
                    let at = s.iadd(xb, ck);
                    let px = s.at(op::STORAGE_BUFFER, v4, x, at);
                    let v = s.load(v4, px);
                    s.store(next_x[k4 as usize], v);
                }
            };
            if limb_threads < threads {
                let lt = s.cu(limb_threads);
                let mine = s.ult(tid, lt);
                s.when(mine, load_x);
            } else {
                load_x(s);
            }
        };
        // Block `b`'s words, fetched before, into stage `st` of workgroup memory: the weights as bytes, the rows' scales,
        // the positions' limbs and 2^-S (and Σx).
        let stage = |s: &mut Spv, b: u32, st: u32| {

            let aq_size = s.cu(sh.rt * ast);
            let aq_off_c = s.imul(st, aq_size);
            let j = s.umod(b, c8); // the unit's place in a K-quant block of 256
            for k in 0..if cut & super::CUT_WEIGHTS != 0 { 0 } else { wn } {
                let off = s.cu(threads * k);
                let wi = s.iadd(tid, off);
                let row = s.udiv(wi, bw_c);
                let kw = s.umod(wi, bw_c);
                let word = s.load(u, next_w[k as usize]);
                let rs_c = s.cu(rs);
                let dst = s.imul(row, rs_c);
                let dst = s.iadd(dst, aq_off_c);
                // Where byte k of the row's block goes: k itself, or with `split` its region and its place there.
                let place = |s: &mut Spv, dst: u32, k: u32| -> u32 {
                    if split {
                        let half = s.udiv(k, c16);
                        let within = s.umod(k, c16);
                        let region = s.cu(sh.rt * 16);
                        let off = s.imul(half, region);
                        let d = s.iadd(dst, off);
                        s.iadd(d, within)
                    } else {
                        s.iadd(dst, k)
                    }
                };
                // The word's four weights as bytes of a word (int8 each), weights 4 kw on.
                let store4 = |s: &mut Spv, q: u32| {
                    let kw4 = s.imul(kw, c4);
                    let base = place(s, dst, kw4);
                    for byte in 0..4u32 {
                        let o = s.cu(8 * byte);
                        let n8 = s.cu(8);
                        let v = s.op(op::BIT_FIELD_U_EXTRACT, u, &[q, o, n8]);
                        let v8 = s.op(op::U_CONVERT, u8t, &[v]);
                        let v8 = s.bitcast(i8t, v8);
                        let cb = s.cu(byte);
                        let d = s.iadd(base, cb);
                        let pd = s.at(op::WORKGROUP, i8t, aq, d);
                        s.store(pd, v8);
                    }
                };
                match codes {
                    Codes::Q8 => {
                        store4(s, word);
                    }
                    Codes::Q4k | Codes::Q5k => {
                        // The unit's nibble of each byte: the low one for an even unit of the block, else the high; Q5_K's
                        // fifth bit, bit (unit % 8) of the byte of fifth bits of the same weight.
                        let odd = s.op(op::BITWISE_AND, u, &[j, c1]);
                        let sh4 = s.imul(odd, c4);
                        let nib = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[word, sh4]);
                        let m0f = s.cu(0x0f0f_0f0f);
                        let mut q = s.op(op::BITWISE_AND, u, &[nib, m0f]);
                        if codes == Codes::Q5k {
                            let hw = s.load(u, next_h[k as usize]);
                            let bits = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[hw, j]);
                            let m01 = s.cu(0x0101_0101);
                            let bits = s.op(op::BITWISE_AND, u, &[bits, m01]);
                            let bits = s.op(op::SHIFT_LEFT_LOGICAL, u, &[bits, c4]);
                            q = s.op(op::BITWISE_OR, u, &[q, bits]);
                        }
                        store4(s, q);
                    }
                    Codes::Q6k => {
                        // Of each byte: the unit's nibble (the high one for the last two units of a half of 128) and two
                        // high bits (bits 2 (unit % 4) of the byte of qh), less 32: (q + 0x60) ^ 0x80 a byte, no carry.
                        let m = s.umod(j, c4);
                        let hi = s.udiv(m, c2);
                        let shift = s.imul(hi, c4);
                        let m2 = s.imul(m, c2);
                        let low = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[word, shift]);
                        let m0f = s.cu(0x0f0f_0f0f);
                        let low = s.op(op::BITWISE_AND, u, &[low, m0f]);
                        let hw = s.load(u, next_h[k as usize]);
                        let top = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[hw, m2]);
                        let m03 = s.cu(0x0303_0303);
                        let top = s.op(op::BITWISE_AND, u, &[top, m03]);
                        let top = s.op(op::SHIFT_LEFT_LOGICAL, u, &[top, c4]);
                        let q = s.op(op::BITWISE_OR, u, &[low, top]);
                        let k60 = s.cu(0x6060_6060);
                        let q = s.iadd(q, k60);
                        let k80 = s.cu(0x8080_8080);
                        let q = s.op(op::BITWISE_XOR, u, &[q, k80]);
                        store4(s, q);
                    }
                    Codes::Iq4 | Codes::Iq4xs => {
                        // Byte e of the word: weight 4 kw + e from its low nibble, weight 16 + 4 kw + e from its high one.
                        let j0 = s.imul(kw, c4);
                        for byte in 0..4u32 {
                            for (nib, plus) in [(0u32, 0u32), (4, 16)] {
                                let (o, n4) = (s.cu(8 * byte + nib), s.cu(4));
                                let code = s.op(op::BIT_FIELD_U_EXTRACT, u, &[word, o, n4]);
                                let pn = s.at(op::WORKGROUP, i, nl, code);
                                let level = s.load(i, pn);
                                let q8 = s.op(op::S_CONVERT, i8t, &[level]);
                                let cb = s.cu(byte + plus);
                                let jj = s.iadd(j0, cb);
                                let d = place(s, dst, jj);
                                let pd = s.at(op::WORKGROUP, i8t, aq, d);
                                s.store(pd, q8);
                            }
                        }
                    }
                }
            }
            // The rows' scales of the block, each at its place among the components a thread holds.
            s.when(small, |s| {
                let words: Vec<u32> = next_d.iter().map(|&v| s.load(u, v)).collect();
                let pair = s.bitcast(h2, words[0]);
                let lo = s.op(op::COMPOSITE_EXTRACT, h, &[pair, 0]);
                let hi = s.op(op::COMPOSITE_EXTRACT, h, &[pair, 1]);
                let put_scale = |s: &mut Spv, table: u32, set: u32, v: u32| {
                    let stride = s.cu(if table == ml { sh.rt / 4 } else { sets * sh.rt / 4 });
                    let base = s.imul(st, stride);
                    let within = s.cu(set * sh.rt / 4);
                    let base = s.iadd(base, within);
                    let slot = s.iadd(dslot, base);
                    let p = s.ptr(op::WORKGROUP, f);
                    let at = s.op(op::ACCESS_CHAIN, p, &[table, slot, dcomp]);
                    s.store(at, v);
                };
                let d = match codes {
                    Codes::Q8 | Codes::Iq4 => {
                        let half = s.iadd(dhalf0, b);
                        let odd = s.umod(half, c2);
                        let odd = s.ieq(odd, c1);
                        let d = s.select(h, odd, hi, lo);
                        s.op(op::F_CONVERT, f, &[d])
                    }
                    Codes::Iq4xs => {
                        // ls = ((scales_l[j / 2] >> 4 (j % 2)) & 15) | (((scales_h >> 2 j) & 3) << 4); d (ls - 32).
                        let d = s.op(op::F_CONVERT, f, &[lo]);
                        let high = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[words[0], c16]);
                        let half_j = s.udiv(j, c2);
                        let at = s.imul(half_j, c8);
                        let low_byte = s.op(op::BIT_FIELD_U_EXTRACT, u, &[words[1], at, c8]);
                        let odd = s.op(op::BITWISE_AND, u, &[j, c1]);
                        let at = s.imul(odd, c4);
                        let low = s.op(op::BIT_FIELD_U_EXTRACT, u, &[low_byte, at, c4]);
                        let at = s.imul(j, c2);
                        let top = s.op(op::BIT_FIELD_U_EXTRACT, u, &[high, at, c2]);
                        let top = s.op(op::SHIFT_LEFT_LOGICAL, u, &[top, c4]);
                        let ls = s.op(op::BITWISE_OR, u, &[low, top]);
                        let ls = s.bitcast(i, ls);
                        let k32 = s.ci(32);
                        let ls = s.op(op::I_SUB, i, &[ls, k32]);
                        let ls = s.op(op::CONVERT_S_TO_F, f, &[ls]);
                        s.fmul(d, ls)
                    }
                    Codes::Q4k | Codes::Q5k => {
                        // ggml's get_scale_min_k4 for unit j of the block's 12 bytes of scales.
                        let d = s.op(op::F_CONVERT, f, &[lo]);
                        let dmin = s.op(op::F_CONVERT, f, &[hi]);
                        let byte = |s: &mut Spv, k: u32| {
                            let wsel = s.udiv(k, c4);
                            let first = s.ult(wsel, c1);
                            let second = s.ult(wsel, c2);
                            let pick = s.select(u, second, words[2], words[3]);
                            let pick = s.select(u, first, words[1], pick);
                            let at = s.umod(k, c4);
                            let at = s.imul(at, c8);
                            s.op(op::BIT_FIELD_U_EXTRACT, u, &[pick, at, c8])
                        };
                        let j4 = s.iadd(j, c4);
                        let three = s.cu(3);
                        let jl = s.op(op::BITWISE_AND, u, &[j, three]);
                        let a = byte(s, j);
                        let bq = byte(s, j4);
                        let c = byte(s, jl);
                        let low = s.ult(j, c4);
                        let (k63, k15, c6) = (s.cu(63), s.cu(15), s.cu(6));
                        let sc_low = s.op(op::BITWISE_AND, u, &[a, k63]);
                        let m_low = s.op(op::BITWISE_AND, u, &[bq, k63]);
                        let b15 = s.op(op::BITWISE_AND, u, &[bq, k15]);
                        let c_hi = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[c, c6]);
                        let c_hi = s.op(op::SHIFT_LEFT_LOGICAL, u, &[c_hi, c4]);
                        let sc_high = s.op(op::BITWISE_OR, u, &[b15, c_hi]);
                        let b_top = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[bq, c4]);
                        let a_hi = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[a, c6]);
                        let a_hi = s.op(op::SHIFT_LEFT_LOGICAL, u, &[a_hi, c4]);
                        let m_high = s.op(op::BITWISE_OR, u, &[b_top, a_hi]);
                        let sc = s.select(u, low, sc_low, sc_high);
                        let m = s.select(u, low, m_low, m_high);
                        let sc = s.op(op::CONVERT_U_TO_F, f, &[sc]);
                        let m = s.op(op::CONVERT_U_TO_F, f, &[m]);
                        let dm = s.fmul(dmin, m);
                        let neg = s.cf(-1.0);
                        let dm = s.fmul(dm, neg);
                        put_scale(s, ml, 0, dm);
                        s.fmul(d, sc)
                    }
                    Codes::Q6k => {
                        // d sc for the unit's first 16 weights and for its last: the word's int8 scales 2 (unit % 2) and the next.
                        let pair_d = s.bitcast(h2, words[1]);
                        let blk = block_of(s, drow, b);
                        let odd_b = s.umod(blk, c2);
                        let odd_b = s.ieq(odd_b, c1);
                        let dlo = s.op(op::COMPOSITE_EXTRACT, h, &[pair_d, 0]);
                        let dhi = s.op(op::COMPOSITE_EXTRACT, h, &[pair_d, 1]);
                        let dh = s.select(h, odd_b, dhi, dlo);
                        let d = s.op(op::F_CONVERT, f, &[dh]);
                        let odd = s.op(op::BITWISE_AND, u, &[j, c1]);
                        let at = s.imul(odd, c16);
                        let ws = s.bitcast(i, words[0]);
                        let sa = s.op(op::BIT_FIELD_S_EXTRACT, i, &[ws, at, c8]);
                        let at8 = s.iadd(at, c8);
                        let sb = s.op(op::BIT_FIELD_S_EXTRACT, i, &[ws, at8, c8]);
                        let sa = s.op(op::CONVERT_S_TO_F, f, &[sa]);
                        let sb = s.op(op::CONVERT_S_TO_F, f, &[sb]);
                        let db = s.fmul(d, sb);
                        put_scale(s, dl, 1, db);
                        s.fmul(d, sa)
                    }
                };
                put_scale(s, dl, 0, d);
            });
            let limbs_now = |s: &mut Spv| {
                // The positions' numbers of the block as limbs: `super::block_limbs`'s arithmetic, as `super::product` has it.
                if cut & super::CUT_LIMBS != 0 {
                    return;
                }
                if made {
                    // The limbs as made ahead: each limb's words of this thread into its place, and 2^-S (and Σx).
                    let lead = s.ieq(part, c0);
                    let pt_c = s.cu(sh.pt);
                    let el_off = s.imul(st, pt_c);
                    let pslot = s.iadd(pl, el_off);
                    s.when(lead, |s| {
                        let e = s.load(u4, next_e[0]);
                        let down = s.op(op::COMPOSITE_EXTRACT, u, &[e, 0]);
                        let down = s.bitcast(f, down);
                        let pe = s.at(op::WORKGROUP, f, el, pslot);
                        s.store(pe, down);
                        if mins {
                            let sum = s.op(op::COMPOSITE_EXTRACT, u, &[e, 1]);
                            let sum = s.bitcast(f, sum);
                            let ps = s.at(op::WORKGROUP, f, sl, pslot);
                            s.store(ps, sum);
                        }
                    });
                    let lst_c = s.cu(rs);
                    let vals_c = s.cu(vals);
                    let dst = s.imul(pl, lst_c);
                    let pv = s.imul(part, vals_c);
                    let dst = if split {
                        let half = s.udiv(pv, c16);
                        let within = s.umod(pv, c16);
                        let region = s.cu(sh.pt * 16);
                        let off = s.imul(half, region);
                        let d = s.iadd(dst, off);
                        s.iadd(d, within)
                    } else {
                        s.iadd(dst, pv)
                    };
                    let limb_size = s.cu(sh.pt * ast);
                    let limb_off = s.imul(st, limb_size);
                    let dst = s.iadd(dst, limb_off);
                    let chunk: Vec<u32> = next_l.iter().map(|&v| s.load(u4, v)).collect();
                    for jl in 0..4usize {
                        let comp = if jl == 3 { i8t } else { u8t };
                        for w4 in 0..vals / 4 {
                            // Word jl vals / 4 + w4 of the part's chunk.
                            let wi = jl as u32 * (vals / 4) + w4;
                            let word = s.op(op::COMPOSITE_EXTRACT, u, &[chunk[(wi / 4) as usize], wi % 4]);
                            for e in 0..4u32 {
                                let byte = s.byte(word, 8 * e);
                                let l = s.op(op::U_CONVERT, u8t, &[byte]);
                                let l = if jl == 3 { s.bitcast(i8t, l) } else { l };
                                let ce = s.cu(4 * w4 + e);
                                let d = s.iadd(dst, ce);
                                let pl_ = s.at(op::WORKGROUP, comp, limbs[jl], d);
                                s.store(pl_, l);
                            }
                        }
                    }
                    return;
                }
                let mut xs = vec![];
                for k4 in 0..vals / 4 {
                    let v = s.load(v4, next_x[k4 as usize]);
                    for e in 0..4 {
                        xs.push(s.op(op::COMPOSITE_EXTRACT, f, &[v, e]));
                    }
                }
                let magnitude = s.cu(0x7fff_ffff);
                let mut most = c0;
                for &v in &xs {
                    let bits = s.bitcast(u, v);
                    let bits = s.op(op::BITWISE_AND, u, &[bits, magnitude]);
                    most = s.umax(most, bits);
                }
                if per > 1 {
                    let (scope, cluster) = (s.cu(3), s.cu(per));
                    most = s.op(op::GROUP_NON_UNIFORM_U_MAX, u, &[scope, 3, most, cluster]); // ClusteredReduce
                }
                let c23 = s.cu(23);
                let top = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[most, c23]);
                let top = s.bitcast(i, top);
                let k157 = s.ci(157);
                let shift = s.op(op::I_SUB, i, &[k157, top]);
                let k126 = s.ci(126);
                let boolean = s.boolean();
                let over = s.op(op::S_GREATER_THAN, boolean, &[shift, k126]);
                let shift = s.select(i, over, k126, shift);
                let k127 = s.ci(127);
                let up = s.op(op::I_ADD, i, &[shift, k127]);
                let up = s.op(op::SHIFT_LEFT_LOGICAL, i, &[up, c23]);
                let up = s.bitcast(f, up);
                let down = s.op(op::I_SUB, i, &[k127, shift]);
                let down = s.op(op::SHIFT_LEFT_LOGICAL, i, &[down, c23]);
                let down = s.bitcast(f, down);
                let lead = s.ieq(part, c0);
                let pt_c = s.cu(sh.pt);
                let el_off = s.imul(st, pt_c);
                let pslot = s.iadd(pl, el_off);
                s.when(lead, |s| {
                    let pe = s.at(op::WORKGROUP, f, el, pslot);
                    s.store(pe, down);
                });
                let lst_c = s.cu(rs);
                let vals_c = s.cu(vals);
                let dst = s.imul(pl, lst_c);
                let pv = s.imul(part, vals_c);
                let dst = if split {
                    // The thread's numbers are in one half of the block: its region, and its place there.
                    let half = s.udiv(pv, c16);
                    let within = s.umod(pv, c16);
                    let region = s.cu(sh.pt * 16);
                    let off = s.imul(half, region);
                    let d = s.iadd(dst, off);
                    s.iadd(d, within)
                } else {
                    s.iadd(dst, pv)
                };
                let limb_size = s.cu(sh.pt * ast);
                let limb_off = s.imul(st, limb_size);
                let dst = s.iadd(dst, limb_off);
                let c24 = s.cu(24);
                // Q4_K's and Q5_K's Σx: the sums over the thread's numbers of m >> 16 (arithmetic) and of m & 0xffff, which are
                // 2^8 Σ l3 + Σ l2 and 2^8 Σ l1 + Σ l0, the integers `super::product` makes from the four limbs' sums.
                let mut halves_sum = [zero_i, c0];
                let (c16_, ffff) = (s.cu(16), s.cu(0xffff));
                // KEYHOLE_PLACED_SWAR=0: each number's four bytes stored one by one, as `super::product` has them; else the
                // bytes of four numbers' m turned about in words, limb j's word the four numbers' byte j: the same bytes.
                let swar = std::env::var_os("KEYHOLE_PLACED_SWAR").is_none_or(|v| v != "0");
                let shuffled = std::env::var_os("KEYHOLE_PLACED_SWAR").is_some_and(|v| v == "2");
                let mut ms = vec![];
                for (k, &v) in xs.iter().enumerate() {
                    let scaled = s.fmul(v, up);
                    let m = s.op(op::CONVERT_F_TO_S, i, &[scaled]);
                    let mu = s.bitcast(u, m);
                    ms.push(mu);
                    if mins {
                        let high = s.op(op::SHIFT_RIGHT_ARITHMETIC, i, &[m, c16_]);
                        halves_sum[0] = s.op(op::I_ADD, i, &[halves_sum[0], high]);
                        let low = s.op(op::BITWISE_AND, u, &[mu, ffff]);
                        halves_sum[1] = s.iadd(halves_sum[1], low);
                    }
                    if !swar {
                        let ck = s.cu(k as u32);
                        let d = s.iadd(dst, ck);
                        for jl in 0..3u32 {
                            let byte = s.byte(mu, 8 * jl);
                            let l = s.op(op::U_CONVERT, u8t, &[byte]);
                            let pl_ = s.at(op::WORKGROUP, u8t, limbs[jl as usize], d);
                            s.store(pl_, l);
                        }
                        let topb = s.op(op::SHIFT_RIGHT_ARITHMETIC, i, &[m, c24]);
                        let l = s.op(op::S_CONVERT, i8t, &[topb]);
                        let pl_ = s.at(op::WORKGROUP, i8t, limbs[3], d);
                        s.store(pl_, l);
                    }
                }
                if swar && shuffled {
                    // Each m as four bytes (a vector of u8), turned about by shuffles of two vectors: one byte permute each.
                    let b4 = s.ty(op::TYPE_VECTOR, &[u8t, 4]);
                    for (k4, four) in ms.chunks(4).enumerate() {
                        let v: Vec<u32> = four.iter().map(|&m| s.bitcast(b4, m)).collect();
                        let shuffle = |s: &mut Spv, a: u32, b: u32, pick: [u32; 4]| s.op(op::VECTOR_SHUFFLE, b4, &[a, b, pick[0], pick[1], pick[2], pick[3]]);
                        let p01 = shuffle(s, v[0], v[1], [0, 4, 1, 5]);
                        let q01 = shuffle(s, v[0], v[1], [2, 6, 3, 7]);
                        let p23 = shuffle(s, v[2], v[3], [0, 4, 1, 5]);
                        let q23 = shuffle(s, v[2], v[3], [2, 6, 3, 7]);
                        let w = [shuffle(s, p01, p23, [0, 1, 4, 5]), shuffle(s, p01, p23, [2, 3, 6, 7]), shuffle(s, q01, q23, [0, 1, 4, 5]), shuffle(s, q01, q23, [2, 3, 6, 7])];
                        let base = s.cu(4 * k4 as u32);
                        let base = s.iadd(dst, base);
                        for (jl, &word) in w.iter().enumerate() {
                            let comp = if jl == 3 { i8t } else { u8t };
                            for e in 0..4u32 {
                                let l = s.op(op::COMPOSITE_EXTRACT, u8t, &[word, e]);
                                let l = if jl == 3 { s.bitcast(i8t, l) } else { l };
                                let ce = s.cu(e);
                                let d = s.iadd(base, ce);
                                let pl_ = s.at(op::WORKGROUP, comp, limbs[jl], d);
                                s.store(pl_, l);
                            }
                        }
                    }
                } else if swar {
                    let (lo8, hi8, lo16, hi16) = (s.cu(0x00ff_00ff), s.cu(0xff00_ff00), s.cu(0x0000_ffff), s.cu(0xffff_0000));
                    for (k4, four) in ms.chunks(4).enumerate() {
                        let and = |s: &mut Spv, a: u32, m: u32| s.op(op::BITWISE_AND, u, &[a, m]);
                        let or = |s: &mut Spv, a: u32, b: u32| s.op(op::BITWISE_OR, u, &[a, b]);
                        let shl = |s: &mut Spv, a: u32, n: u32| { let n = s.cu(n); s.op(op::SHIFT_LEFT_LOGICAL, u, &[a, n]) };
                        let shr = |s: &mut Spv, a: u32, n: u32| { let n = s.cu(n); s.op(op::SHIFT_RIGHT_LOGICAL, u, &[a, n]) };
                        // Pairs: [a.b0, b.b0, a.b2, b.b2] and [a.b1, b.b1, a.b3, b.b3].
                        let pair = |s: &mut Spv, a: u32, b: u32| {
                            let even_a = and(s, a, lo8);
                            let even_b = and(s, b, lo8);
                            let even_b = shl(s, even_b, 8);
                            let even = or(s, even_a, even_b);
                            let odd_a = shr(s, a, 8);
                            let odd_a = and(s, odd_a, lo8);
                            let odd_b = and(s, b, hi8);
                            let odd = or(s, odd_a, odd_b);
                            (even, odd)
                        };
                        let (t0, t1) = pair(s, four[0], four[1]);
                        let (t2, t3) = pair(s, four[2], four[3]);
                        let low = |s: &mut Spv, a: u32, b: u32| {
                            let a = and(s, a, lo16);
                            let b = shl(s, b, 16);
                            or(s, a, b)
                        };
                        let high = |s: &mut Spv, a: u32, b: u32| {
                            let a = shr(s, a, 16);
                            let b = and(s, b, hi16);
                            or(s, a, b)
                        };
                        let w = [low(s, t0, t2), low(s, t1, t3), high(s, t0, t2), high(s, t1, t3)];
                        let base = s.cu(4 * k4 as u32);
                        let base = s.iadd(dst, base);
                        for (jl, &word) in w.iter().enumerate() {
                            let comp = if jl == 3 { i8t } else { u8t };
                            for e in 0..4u32 {
                                let byte = s.byte(word, 8 * e);
                                let l = s.op(op::U_CONVERT, u8t, &[byte]);
                                let l = if jl == 3 { s.bitcast(i8t, l) } else { l };
                                let ce = s.cu(e);
                                let d = s.iadd(base, ce);
                                let pl_ = s.at(op::WORKGROUP, comp, limbs[jl], d);
                                s.store(pl_, l);
                            }
                        }
                    }
                }
                if mins {
                    // A position's sum of the block's numbers, from its halves' sums (exact integers) as its products are made.
                    if per > 1 {
                        let (scope, cluster) = (s.cu(3), s.cu(per));
                        for (jl, sum) in halves_sum.iter_mut().enumerate() {
                            let ty = if jl == 0 { i } else { u };
                            *sum = s.op(op::GROUP_NON_UNIFORM_I_ADD, ty, &[scope, 3, *sum, cluster]);
                        }
                    }
                    let (hi, lo) = (halves_sum[0], halves_sum[1]);
                    let hi = s.op(op::CONVERT_S_TO_F, f, &[hi]);
                    let lo = s.op(op::CONVERT_U_TO_F, f, &[lo]);
                    let k16 = s.cf(65536.0);
                    let t = s.fma(hi, k16, lo);
                    let sum = s.fmul(t, down);
                    s.when(lead, |s| {
                        let ps = s.at(op::WORKGROUP, f, sl, pslot);
                        s.store(ps, sum);
                    });
                }
            };
            if limb_threads < threads {
                let lt = s.cu(limb_threads);
                let mine = s.ult(tid, lt);
                s.when(mine, limbs_now);
            } else {
                limbs_now(s);
            }
        };
        // The subgroup's products of the block from stage `st`, each tile's sums added into its outputs at once. Where the
        // rows end inside a workgroup's tiles (`rows` not a whole number of `sh.rt`), a tile entirely past them is left out:
        // its weights are loaded where it is computed, under that condition, the same for every thread of the subgroup.
        let partial = rows % sh.rt != 0;
        let products = |s: &mut Spv, st: u32| {
            let (tr_c, tp_c) = (s.cu(sh.tr), s.cu(sh.tp));
            let rowt0 = s.imul(wrow, tr_c);
            let post0 = s.imul(wpos, tp_c);
            let k16 = s.cf(65536.0);
            let rs_c = s.cu(rs);
            // Tile t's weights, two steps of 16 along the block; its rows' scales (and -dmin m), four a thread.
            let tile = |s: &mut Spv, t: u32| -> ([u32; 2], Vec<u32>, u32) {
                let tc = s.cu(t);
                let rowt = s.iadd(rowt0, tc);
                let r16 = s.imul(rowt, c16);
                let at = s.imul(r16, rs_c);
                let asize = s.cu(sh.rt * ast);
                let aoff = s.imul(st, asize);
                let at = s.iadd(at, aoff);
                let a = [0u32, 1].map(|ks| {
                    let k0 = s.cu(if split { ks * sh.rt * 16 } else { 16 * ks });
                    let at = s.iadd(at, k0);
                    let pa = s.at(op::WORKGROUP, i8t, aq, at);
                    s.mload(ma, pa, op::ROW_MAJOR, rs_c)
                });
                let slot = s.imul(rowt, c4);
                let slot = s.iadd(slot, g);
                let dv = (0..sets)
                    .map(|set| {
                        let stride = s.cu(sets * sh.rt / 4);
                        let base = s.imul(st, stride);
                        let within = s.cu(set * sh.rt / 4);
                        let base = s.iadd(base, within);
                        let at = s.iadd(slot, base);
                        let pd = s.at(op::WORKGROUP, v4, dl, at);
                        s.load(v4, pd)
                    })
                    .collect();
                let mv = if mins {
                    let stride = s.cu(sh.rt / 4);
                    let base = s.imul(st, stride);
                    let at = s.iadd(slot, base);
                    let pm = s.at(op::WORKGROUP, v4, ml, at);
                    s.load(v4, pm)
                } else {
                    0
                };
                (a, dv, mv)
            };
            let steps: Vec<Vec<usize>> = if halves { vec![vec![0], vec![1]] } else { vec![vec![0, 1]] };
            // Tile (t, q): for each set of steps its two sums, limb 1 then limb 0, limb 3 then limb 2, 2^8 times the first
            // before the second; then each output's epilogue.
            let compute = |s: &mut Spv, t: usize, q: usize, a: [u32; 2], dv: &[u32], mv: u32, b: &[[u32; 2]], ev: u32, sv: Option<u32>| {
                let pairs: Vec<[u32; 2]> = steps
                    .iter()
                    .map(|set| {
                        [(1usize, 0usize), (3, 2)].map(|(hi, lo)| {
                            let flags_hi = if hi == 3 { op::ALL_SIGNED } else { 0xd };
                            let mut sum = zc;
                            for &ks in set {
                                sum = s.mma(mc, a[ks], b[hi][ks], sum, flags_hi);
                            }
                            sum = s.op(op::I_MUL, mc, &[sum, m256]);
                            for &ks in set {
                                sum = s.mma(mc, a[ks], b[lo][ks], sum, 0xd);
                            }
                            sum
                        })
                    })
                    .collect();
                for c in 0..4usize {
                    let var = tot[t][q][c];
                    let mut after = s.load(f, var);
                    if cut & super::CUT_EPILOGUE != 0 {
                        // Timing only: the int32 sums added as integers into the output's bits.
                        let mut bits = s.bitcast(i, after);
                        for sums in &pairs {
                            for &m in sums {
                                let v = s.op(op::COMPOSITE_EXTRACT, i, &[m, c as u32]);
                                bits = s.op(op::I_ADD, i, &[bits, v]);
                            }
                        }
                        let after = s.bitcast(f, bits);
                        s.store(var, after);
                        continue;
                    }
                    for (set, sums) in pairs.iter().enumerate() {
                        let low = s.op(op::COMPOSITE_EXTRACT, i, &[sums[0], c as u32]);
                        let high = s.op(op::COMPOSITE_EXTRACT, i, &[sums[1], c as u32]);
                        let low = s.op(op::CONVERT_S_TO_F, f, &[low]);
                        let high = s.op(op::CONVERT_S_TO_F, f, &[high]);
                        let t3 = s.fma(high, k16, low);
                        let scaled = s.fmul(t3, ev);
                        let d = s.op(op::COMPOSITE_EXTRACT, f, &[dv[set], c as u32]);
                        after = s.fma(d, scaled, after);
                    }
                    if let Some(sv) = sv {
                        let m = s.op(op::COMPOSITE_EXTRACT, f, &[mv, c as u32]);
                        after = s.fma(m, sv, after);
                    }
                    s.store(var, after);
                }
            };
            let tiles: Vec<([u32; 2], Vec<u32>, u32)> = if partial { vec![] } else { (0..sh.tr).map(|t| tile(s, t)).collect() };
            for q in 0..sh.tp {
                let qc = s.cu(q);
                let post = s.iadd(post0, qc);
                let p16 = s.imul(post, c16);
                let at0 = s.imul(p16, rs_c);
                let lsize = s.cu(sh.pt * ast);
                let loff = s.imul(st, lsize);
                let at0 = s.iadd(at0, loff);
                let (b, ev, sv): (Vec<[u32; 2]>, u32, Option<u32>) = {
                    let b = (0..4usize)
                        .map(|jl| {
                            let (comp, mat) = if jl == 3 { (i8t, mbi) } else { (u8t, mbu) };
                            [0u32, 1].map(|ks| {
                                let k0 = s.cu(if split { ks * sh.pt * 16 } else { 16 * ks });
                                let at = s.iadd(at0, k0);
                                let pb = s.at(op::WORKGROUP, comp, limbs[jl], at);
                                s.mload(mat, pb, op::COLUMN_MAJOR, rs_c)
                            })
                        })
                        .collect();
                    let col = s.iadd(p16, n);
                    let ptc = s.cu(sh.pt);
                    let eoff = s.imul(st, ptc);
                    let col = s.iadd(col, eoff);
                    let pe = s.at(op::WORKGROUP, f, el, col);
                    let ev = s.load(f, pe);
                    let sv = mins.then(|| {
                        let ps = s.at(op::WORKGROUP, f, sl, col);
                        s.load(f, ps)
                    });
                    (b, ev, sv)
                };
                for t in 0..sh.tr as usize {
                    if partial {
                        // Whether the tile has a row inside the product's.
                        let tc = s.cu(t as u32);
                        let rowt = s.iadd(rowt0, tc);
                        let r16 = s.imul(rowt, c16);
                        let r0 = s.iadd(rbase, r16);
                        let rows_c = s.cu(rows);
                        let inside = s.ult(r0, rows_c);
                        s.when(inside, |s| {
                            let (a, dv, mv) = tile(s, t as u32);
                            compute(s, t, q as usize, a, &dv, mv, &b, ev, sv);
                        });
                    } else {
                        let (a, dv, mv) = &tiles[t];
                        compute(s, t, q as usize, *a, dv, *mv, &b, ev, sv);
                    }
                }
            }
        };
        let last_block = s.cu(blocks - 1);
        fetch(s, c0);
        stage(s, c0, c0);
        s.barrier();
        let blocks_c = s.cu(blocks);
        if two {
            // Block b from stage b % 2 while block b + 1 is staged into the other.
            s.range(c0, blocks_c, c1, |s, b| {
                let cur = s.op(op::BITWISE_AND, u, &[b, c1]);
                let next = s.op(op::BITWISE_XOR, u, &[cur, c1]);
                let nb = s.iadd(b, c1);
                let nb = s.umin(nb, last_block);
                fetch(s, nb);
                products(s, cur);
                if std::env::var_os("KEYHOLE_PLACED_FENCE").is_some() {
                    // A barrier of the subgroup alone: no wait, but the compiler keeps the products and the staging apart.
                    let sg = s.cu(3);
                    s.act(op::CONTROL_BARRIER, &[sg, sg, c0]);
                }
                stage(s, nb, next);
                s.barrier();
            });
        } else {
            s.range(c0, blocks_c, c1, |s, b| {
                let nb = s.iadd(b, c1);
                let nb = s.umin(nb, last_block);
                fetch(s, nb);
                products(s, c0);
                if cut & super::CUT_SYNC == 0 {
                    s.barrier();
                }
                stage(s, nb, c0);
                if cut & super::CUT_SYNC == 0 {
                    s.barrier();
                }
            });
        }
        // The outputs, each where it falls inside the rows and the run.
        let rows_c = s.cu(rows);
        let (row_c, at_c) = (s.cu(row), s.cu(at));
        let (tr_c, tp_c) = (s.cu(sh.tr), s.cu(sh.tp));
        let rowt0 = s.imul(wrow, tr_c);
        let post0 = s.imul(wpos, tp_c);
        if mixed {
            // The mixer's output of the thread's element of each tile of rows, at its position of each tile of positions:
            // `combine`'s sum of the four streams, the gate of stream c that of the total the thread holds as component c.
            let (one, quarter_f) = (s.cf(1.0), s.cf(4.0));
            for t in 0..sh.tr {
                let tc = s.cu(t);
                let rowt = s.iadd(rowt0, tc);
                let e4 = s.imul(rowt, c4);
                let e = s.iadd(ebase, e4);
                let e = s.iadd(e, g);
                for q in 0..sh.tp {
                    let qc = s.cu(q);
                    let post = s.iadd(post0, qc);
                    let p16 = s.imul(post, c16);
                    let pos = s.iadd(p16, n);
                    let p = s.iadd(first, pos);
                    let inp = s.ult(p, count);
                    s.when(inp, |s| {
                        let p4 = s.imul(p, c4);
                        let mut sum = zero_f;
                        for c in 0..4u32 {
                            let v = s.load(f, tot[t as usize][q as usize][c as usize]);
                            let v = s.select(f, ok, v, nan);
                            let cc = s.cu(c);
                            let at = s.iadd(p4, cc);
                            let at = s.imul(at, width);
                            let at = s.iadd(at, e);
                            let pn = s.at(op::STORAGE_BUFFER, f, normed, at);
                            let stream = s.load(f, pn);
                            let minus = s.fneg(v);
                            let grown = s.exp(minus);
                            let under = s.fadd(one, grown);
                            let gate = s.fdiv(one, under);
                            sum = s.fma(gate, stream, sum);
                        }
                        let out = s.fdiv(sum, quarter_f);
                        let at = s.imul(p, width);
                        let at = s.iadd(at, e);
                        let py = s.at(op::STORAGE_BUFFER, f, y, at);
                        s.store(py, out);
                    });
                }
            }
        }
        for t in 0..if mixed { 0 } else { sh.tr } {
            let tc = s.cu(t);
            let rowt = s.iadd(rowt0, tc);
            let r16 = s.imul(rowt, c16);
            let r0 = s.iadd(rbase, r16);
            let r0 = s.iadd(r0, g);
            for q in 0..sh.tp {
                let qc = s.cu(q);
                let post = s.iadd(post0, qc);
                let p16 = s.imul(post, c16);
                let pos = s.iadd(p16, n);
                let p = s.iadd(first, pos);
                let inp = s.ult(p, count);
                let o = s.imul(p, row_c);
                let o = s.iadd(o, at_c);
                for c in 0..4u32 {
                    let c4c = s.cu(4 * c);
                    let r = s.iadd(r0, c4c);
                    let inr = s.ult(r, rows_c);
                    let inside = s.and(inr, inp);
                    let v = s.load(f, tot[t as usize][q as usize][c as usize]);
                    let v = s.select(f, ok, v, nan);
                    s.when(inside, |s| {
                        let at = s.iadd(o, r);
                        let py = s.at(op::STORAGE_BUFFER, f, y, at);
                        s.store(py, v);
                    });
                }
            }
        }
    });
    s.finish()
}
