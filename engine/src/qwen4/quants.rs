//! unsloth's files of Qwen4-35B-A3B (docs/quants.md): tensors in ggml's K-quants Q4_K, Q5_K and
//! Q6_K and in IQ4_XS (kquants.rs on the CPU, kquant_kernels.rs on the GPU), whose packing differs
//! by tensor and by layer. The routed experts' gate and up are of one packing and their down of
//! another, by layer (`Store::kinds`); some files hold fixed weights and the output matrix in them
//! too. What the load (`open.rs`) needs of them is here: the experts' kernels by layer
//! (`KExperts`) and the kernels of a fixed weight's product (`KProduct`); `load` lays such a
//! matrix out in VRAM. Everything after the load is as for the other packings: the store keeps each
//! layer's packings and sizes (store.rs), the CPU computes RAM's experts by them (cpu.rs), and the
//! moves pack and unpack them (`pack_to`, store.rs `copy_kq`).

use super::*;
use crate::kquant_kernels as kk;
use crate::kquant_reads as reads;
use crate::kquant_wide as kw;
use crate::kquants::Kq;

/// What the time of a product of `kind` is filed under (`time_gpu`).
fn products_of(kind: Kq) -> &'static str {
    match kind {
        Kq::Q4k => "Q4_K products",
        Kq::Q5k => "Q5_K products",
        Kq::Q6k => "Q6_K products",
        Kq::Iq4xs => "IQ4_XS products",
        Kq::Q2k => "Q2_K products",
        Kq::Q3k => "Q3_K products",
        Kq::Q20 => "Q2_0 products",
        Kq::Iq3s => "IQ3_S products",
        Kq::Iq3xxs => "IQ3_XXS products",
        Kq::Iq2xxs => "IQ2_XXS products",
        Kq::Iq2xs => "IQ2_XS products",
        Kq::Iq2s => "IQ2_S products",
        Kq::Iq1s => "IQ1_S products",
        Kq::Iq1m => "IQ1_M products",
    }
}

/// A product's kernels over a matrix of these packings (kquant_kernels.rs PRODUCT), as the load's
/// other products have theirs (`Product`, open.rs `prod_on`): a step's, a row a half-workgroup and a
/// position a workgroup, with its workgroups for all the rows (y and z, kquant_kernels::
/// product_groups); and for runs of more than one position, each with the most positions it serves
/// and its grid, x the positions a workgroup takes: runs of up to 2, 4, 5, 6 and SHORT positions in the
/// shapes kquant_kernels::run_shape gives the matrix, then a batch's in the shape and blocks
/// kquant_kernels::batch_shape gives it, or in kquant_reads' shape, where that begins at longer
/// pieces (`Reads::from`) with the former's before it (else 0 positions, for none). Each gives a row and a position the step's bits
/// (kquant_kernels.rs, the test `dense_products_of_a_step_and_of_a_batch`), so a batch gives a
/// step's numbers here as with the other packings.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct KProduct {
    pub(super) step: usize,
    pub(super) grid: [u32; 2],
    pub(super) runs: [(usize, usize, [u32; 3]); 7],
    /// A long piece's kernel (mma::long_in) for runs of mma::from() positions or more, with its
    /// grid as `runs` give theirs: where the device has matrix units, on them or in f32 off them.
    pub(super) mma: Option<(usize, [u32; 3])>,
}

impl KProduct {
    /// Its kernels for a step and the short runs, as open.rs `kjob_one` gives them to a job: for runs of up to 1, 2, 4,
    /// 5, 6 and SHORT positions, each with its grid (x: the positions a workgroup takes).
    pub(super) fn short_runs(&self) -> Vec<(usize, usize, [u32; 3])> {
        [(1, self.step, [1, self.grid[0], self.grid[1]])].into_iter().chain(self.runs.into_iter().filter(|run| run.0 > 0 && run.0 <= SHORT)).collect()
    }
}

/// The kernels of a product of `rows` rows of `cols` weights in `kind`, writing its rows from
/// element `at` on of a position's row of `row` elements (`row` equal to `rows`: the whole row).
#[allow(clippy::too_many_arguments)]
pub(super) fn kproduct(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, set: &crate::tune::Set, kind: Kq, rows: usize, cols: usize, row: usize, at: usize, units: bool, others: Option<&[(usize, usize, [u32; 3])]>) -> KProduct {
    kproduct_lying(make, set, kind, rows, cols, row, at, units, false, others)
}

/// `kproduct` for a matrix as it lies in VRAM: with `turned` as kquant_kernels::turn lays it out (`turning`), and its runs in
/// the shapes of kquant_kernels::TURNED.
#[allow(clippy::too_many_arguments)]
pub(super) fn kproduct_lying(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, set: &crate::tune::Set, kind: Kq, rows: usize, cols: usize, row: usize, at: usize, units: bool, turned: bool, others: Option<&[(usize, usize, [u32; 3])]>) -> KProduct {
    let name = products_of(kind);
    // Each kernel for the matrix as it lies: `turned` (kquant_kernels::turn), or in the file's order.
    let lies = |source: String| if turned { kk::turned(kind, source) } else { source };
    let constants = vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
    let placed = |source: String| lies(if row == rows { source } else { k::into(source, row, at) });
    // Rows of fewer than 32 units (kquant_kernels::narrow_rows): a step and a short run (up to SHORT
    // positions) by `step_as`, 8 threads a row, a position a workgroup.
    let narrow = (row == rows && kk::narrow_rows(cols)).then_some(kk::Shape { threads: 8, rows: 1 });
    let (_, y, z) = narrow.map_or_else(|| kk::product_groups(rows, 1, 1, 1), |shape| kk::groups_of(rows, 1, kk::rows_a_group(shape)));
    // Runs of 5 and 6 in shapes of their own (kquant_kernels::run_shape; KEYHOLE_FIVE_SIX=0: SHORT's, as before).
    let five_six = std::env::var_os("KEYHOLE_FIVE_SIX").is_none_or(|v| v != "0");
    // A batch's kernel in the set's read shape for these rows, if it names one (kquant_reads), where the matrix
    // units do not take the piece; but not the output matrix's, which a read computes for its last position alone.
    let read = reads::product_shape(set.read.as_ref(), reads::name_of(kind), cols).filter(|_| rows < 100_000);
    let before = read.filter(|s| s.from > SHORT + 1).map_or(0, |s| s.from - 1);
    // A step's and the short runs' in the shapes chosen for the card (step_shapes.rs), by length of run; `others`: the
    // runs that take other kernels altogether (`kmixer_up`), whose jobs of these have no workgroups (`Job::but`).
    let mut made: Vec<(kw::Dense, usize)> = vec![];
    let shaped = crate::step_shapes::LENGTHS.map(|length| {
        let shape: kw::Dense = match turned {
            true => kk::TURNED[crate::step_shapes::LENGTHS.iter().position(|&l| l == length)?].parse().expect("a shape"),
            false => set.step.shape(&crate::step_shapes::name_of(kind, rows, cols, false), length)?,
        };
        let kernel = made.iter().find(|m| m.0 == shape).map(|m| m.1).unwrap_or_else(|| {
            let source = kw::product_for(kind, cols, shape);
            make(name, (if row == rows { source } else { kw::into(source, row, at) }, constants.clone()))
        });
        made.push((shape, kernel));
        Some((kernel, shape.grid(rows)))
    });
    let bucket = |most: usize| crate::step_shapes::LENGTHS.iter().position(|&l| most <= l);
    let other = |most: usize| others.is_some_and(|o| o.iter().find(|f| most <= f.0).is_some_and(|f| f.2[1] > 0));
    // The batch's kernel first: it stands in for those that no run takes.
    let batch = match read {
        Some(shape) => {
            let (t, y, z) = reads::grid(shape, rows, 1);
            (make(name, (lies(reads::product(kind, cols, shape, row, at)), constants.clone())), [t * shape.positions as u32, y, z])
        }
        None => {
            let (r, t, br, bp) = kk::batch_shape(cols);
            let (_, y, z) = kk::product_groups(rows, 1, r, t);
            (make(name, (placed(kk::product_blocked(kind, r, t, br, bp)), constants.clone())), [t as u32, y, z])
        }
    };
    let own = |most: usize| most <= SHORT && !other(most) && bucket(most).is_some_and(|b| shaped[b].is_none());
    let step = match shaped[0] {
        Some((kernel, _)) if !other(1) => kernel,
        _ if own(1) || (narrow.is_some() && [2, 4, 5, 6, SHORT].into_iter().any(own)) => make(name, (placed(narrow.map_or_else(|| kk::product(kind, 1, 1), |shape| kk::step_as(kind, cols, shape))), constants.clone())),
        _ => batch.0,
    };
    let grid = shaped[0].map_or([y, z], |(_, [_, y, z])| [y, z]);
    let runs = [2, 4, 5, 6, SHORT, before, usize::MAX].map(|most| {
        if most == usize::MAX {
            return (most, batch.0, batch.1);
        }
        if let Some((kernel, grid)) = bucket(most).filter(|_| most > 0 && most <= SHORT).and_then(|b| shaped[b]) {
            return (most, kernel, grid);
        }
        // A turned matrix's runs of more than SHORT, up to a read's kernel: SHORT's, some columns of so many.
        if let Some((kernel, grid)) = shaped[4].filter(|_| turned && most > SHORT) {
            return (most, kernel, grid);
        }
        if most == 0 || (most <= SHORT && other(most)) {
            return (most, batch.0, [1, y, z]);
        }
        if narrow.is_some() && most <= SHORT {
            return (most, step, [1, y, z]);
        }
        let ((r, t), source) = match most > SHORT {
            true => {
                let (r, t, br, bp) = kk::batch_shape(cols);
                ((r, t), kk::product_blocked(kind, r, t, br, bp))
            }
            false => {
                let (r, t) = kk::run_shape(rows, cols, if five_six || !(5..=6).contains(&most) { most } else { SHORT });
                ((r, t), kk::product(kind, r, t))
            }
        };
        let (_, y, z) = kk::product_groups(rows, 1, r, t);
        (most, make(name, (placed(source), constants.clone())), [t as u32, y, z])
    });
    let codes = crate::mma::Codes::of(kind);
    let mma = units.then(|| {
        let ((source, constants), grid) = crate::mma::long_in(&set.placed, codes, rows, cols, row, at);
        (make(name, (lies(source), constants)), grid)
    });
    KProduct { step, grid, runs, mma }
}

/// The kernels of a mixer's low-rank step, its up product in `kind` and its output in one (kquant_wide::mixer_up_for),
/// for the runs with a shape of it (step_shapes.rs `fused`).
pub(super) fn kmixer_up(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, set: &crate::tune::Set, kind: Kq, d: usize, low: usize, inject: usize) -> Option<Vec<(usize, usize, [u32; 3])>> {
    let constants = vec![("ROWS", (4 * d) as f64), ("BLOCKS", (low / 256) as f64), ("D", d as f64), ("CROW", (low + inject) as f64), ("INJECT", inject as f64)];
    set.step.fused(&crate::step_shapes::name_of(kind, 4 * d, low, true), |shape: kw::Dense| (make(products_of(kind), (kw::mixer_up_for(kind, low, shape), constants.clone())), shape.elements(d)))
}

/// The fewest positions of a piece that the shader's kernel of a mixer's up product and output in one takes (`KMixed`):
/// shorter pieces keep the two kernels. On an RX 7900 GRE with UD-IQ4_XS's hc_attn_up (`kbench uplong`, KBENCH_COUNT)
/// a piece of 46 positions took it 0.031 ms for the two kernels' 0.027, one of 150 0.049 for 0.058, one of 300 0.087 for
/// 0.097.
pub(super) const MIXED_FROM: usize = 128;

/// The kernels that compute a mixer's up product and its output in one for a batch's pieces (`kmixer_long`), each with
/// its grid as a product's runs give theirs: the shader's (kquant_reads::mixer_up), for the pieces of MIXED_FROM
/// positions or more that take no long piece's kernel, and a long piece's (mma::long_mixer_in), for those that do.
#[derive(Clone, Copy, PartialEq, Default)]
pub(super) struct KMixed {
    pub(super) batch: Option<(usize, [u32; 3])>,
    pub(super) long: Option<(usize, [u32; 3])>,
}

/// A batch's pieces' kernels of a mixer's up product in `kind` and its output in one, which stand in for the product's
/// kernel and `combine` (the low-rank step keeps its own kernel): the shader's where the set's read shape for the
/// product's rows is of a thread a row (kquant_reads::serves_mixer; AMD's cards' `q6k@256=1x2x16g128`), in that shape;
/// and with `units` (the product's long pieces have a kernel of their own) a long piece's where there is one
/// (mma::long_mixer_in). Each writes the words the two kernels write, which the load checks on the card (open.rs
/// `fused_same`). On an RX 7900 GRE with UD-IQ4_XS's hc_attn_up, a piece of 2,048 positions (`kbench uplong`): 0.480 ms
/// for the product's 0.500 and combine's 0.308 in the read's shape, 0.636 for 0.617 and 0.308 on the units.
/// KEYHOLE_UP_FUSED=0: neither, the two kernels as before (to compare).
pub(super) fn kmixer_long(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, set: &crate::tune::Set, kind: Kq, d: usize, low: usize, units: bool, limits: &wgpu::Limits) -> KMixed {
    if std::env::var_os("KEYHOLE_UP_FUSED").is_some_and(|v| v == "0") {
        return KMixed::default();
    }
    let name = products_of(kind);
    let runs = |s: &reads::Reads| reads::serves_mixer(s, low) && reads::mixer_memory(s) <= limits.max_compute_workgroup_storage_size as usize && s.group <= limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) as usize;
    let batch = reads::product_shape(set.read.as_ref(), reads::name_of(kind), low).filter(runs).map(|shape| {
        let constants = vec![("ROWS", (4 * d) as f64), ("BLOCKS", (low / 256) as f64), ("D", d as f64)];
        (make(name, (reads::mixer_up(kind, low, shape), constants)), reads::mixer_grid(shape, d))
    });
    let long = units.then(|| crate::mma::long_mixer_in(&set.placed, crate::mma::Codes::of(kind), d, low)).flatten().map(|(kernel, grid)| (make(name, kernel), grid));
    KMixed { batch, long }
}

/// The same of an up product in Q8_0: a long piece's in f32 alone (mma::floats::mixer), where `units` (the product's long
/// pieces have a kernel of their own); the shorter ones keep the product's kernel and `combine`.
pub(super) fn q8_mixer_long(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, set: &crate::tune::Set, d: usize, low: usize, units: bool) -> KMixed {
    let wanted = units && std::env::var_os("KEYHOLE_UP_FUSED").is_none_or(|v| v != "0");
    let long = wanted.then(|| crate::mma::long_mixer_in(&set.placed, crate::mma::Codes::Q8, d, low)).flatten().map(|(kernel, grid)| (make("Q8_0 products", kernel), grid));
    KMixed { batch: None, long }
}

/// The packing of a fixed weight of the model's file, if it is one a product is written for
/// (`Kq::DENSE`; fit.rs gives a tensor of another one Q8_0). Such a tensor loads as
/// kquant_kernels::pack lays it out (open.rs `load`).
pub(super) fn kind_of(g: &Gguf, name: &str) -> Option<Kq> {
    g.tensors.get(name).and_then(|t| Kq::dense(t.typ))
}

/// The VRAM experts' kernels of a store of these packings, each layer's by its own
/// (`Store::kinds`): for a run of positions, gate and up with their activation
/// (kquant_kernels::experts_in) and down with the weighted sum (experts_out_sized), each with its
/// grid, whose y is the positions (`experts_out`, and `experts_in` with the positions together,
/// qwen4_kernels::positions_together; else its z); and for a long piece by
/// expert, the gate's, the up's and the down's (experts_many), on their grids for all the rows
/// (`tiles`, of gate and up, of down). Layers of the same packings and slots share their
/// kernels. An expert's slot is `ones[l]` bytes in VRAM (layout.rs `slot_sizes`): its layer's own
/// size where the layers' experts differ, else that of the largest of any layer
/// (Store::expert_bytes); the kernels step `ones[l] / 16` vec4 from an expert to the next
/// (EXPERT), and an expert smaller than its slot leaves the rest of it unused.
pub(super) struct KExperts {
    pub(super) run: Vec<[(usize, [u32; 3]); 2]>,
    pub(super) many: Vec<[usize; 3]>,
    pub(super) tiles: [[u32; 2]; 2],
    /// The most pairs a column of workgroups takes: of gate and up, of down.
    pub(super) column: [usize; 2],
    /// Where a long piece takes other kernels than `many`'s.
    pub(super) long: Option<KLong>,
}

/// The experts by expert's kernels of pieces of `from` positions and more, where `many` are in shapes such a piece does
/// not take: those as built in the place of the read's (kquant_reads `Asked::built`), or kquant_many's for full columns
/// (kquant_many::LONG).
pub(super) struct KLong {
    pub(super) from: usize,
    /// [layer]: gate's, up's and down's, as sources and constants, each for the bind groups of the one of `many` in its
    /// place; None: that one.
    pub(super) parts: Vec<[Option<(String, Vec<(&'static str, f64)>)>; 3]>,
    pub(super) tiles: [[u32; 2]; 2],
    pub(super) column: [usize; 2],
}

pub(super) fn kexperts(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, store: &Store, ones: &[usize], set: &crate::tune::Set) -> KExperts {
    let few = set.kq.fewer;
    let (d, ff, used) = (store.cols, store.ff, store.per_token);
    assert!(ones.iter().all(|&one| one % 16 == 0), "an expert's slot is not a whole number of vec4");
    let mut made: Vec<(([Kq; 3], usize), [(usize, [u32; 3]); 2], [usize; 3])> = vec![];
    let (mut run, mut many) = (vec![], vec![]);
    let thread_a_row = by_rows(store);
    // The experts by expert in kquant_many's kernels where the set names their shapes (the same bits as those below):
    // then in every piece by expert, the read's shapes and the kernels as built left aside.
    let own = set.many.shapes();
    let shapes = match own {
        Some(_) => [None, None],
        None => reads::expert_shapes(set.read.as_ref(), d, ff),
    };
    let as_built = |kind: Kq, cols: usize, part: usize| match own {
        Some(o) => crate::kquant_many::kernel(kind, cols, o[part / 2]),
        None if thread_a_row => crate::kquant_rows::experts_rows_for(kind, cols, crate::kquant_rows::ROW_PAIRS),
        None => kk::experts_many(kind),
    };
    let of_part = |part: usize, kind: Kq, rows: usize, cols: usize, at: usize| ((kind, cols), shapes[part / 2], vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64), ("AT", at as f64)]);
    let parts_of = |kinds: &[Kq; 3], gate: usize| [of_part(0, kinds[0], ff, d, 0), of_part(1, kinds[1], ff, d, gate), of_part(2, kinds[2], d, ff, 2 * gate)];
    for (kinds, &one) in store.kinds.iter().zip(ones) {
        if !made.iter().any(|m| m.0 == (*kinds, one)) {
            let layout = kk::Layout::new(d, ff, *kinds);
            let constants = vec![("COLS", d as f64), ("FF", ff as f64), ("GATE", layout.gate as f64), ("EXPERT", (one / 16) as f64)];
            // A short run's positions next to each other in the grid (qwen4_kernels::positions_together).
            let together = crate::qwen4_kernels::positions_together();
            // As built, with fewer threads a row (`few`), or in the card's own shape (kquant_wide): the same bits.
            let (gate_up, rows_in) = match set.kq.of(kinds[0], false) {
                Some(w) => (kw::experts_in(kinds[0], d, w, together), w.rows_a_group()),
                None => {
                    let (gate_up, rows_in) = kk::experts_in_sized(kinds[0], d, ff, few);
                    (if together { kk::together(&gate_up) } else { gate_up }, rows_in)
                }
            };
            let experts_in = make("VRAM experts", (gate_up, constants.clone()));
            let in_grid = if together { [used as u32, 1, (ff / rows_in) as u32] } else { [(ff / rows_in) as u32, used as u32, 1] };
            let (out, rows_out) = match set.kq.of(kinds[2], true) {
                Some(w) => (kw::experts_out(kinds[2], ff, w), w.rows),
                None => kk::experts_out_sized(kinds[2], ff, few),
            };
            assert!(ff % rows_in == 0 && d % rows_out == 0, "the VRAM experts' shapes {}: {ff} rows of gate and up and {d} of down are no whole number of such workgroups", set.kq);
            let experts_out = make("VRAM experts", (out, constants));
            let parts = [0, 1, 2].map(|part| {
                let ((kind, cols), shape, constants) = parts_of(kinds, layout.gate)[part].clone();
                make("experts by expert", (shape.map_or_else(|| as_built(kind, cols, part), |s| reads::by_expert(kind, cols, s)), constants))
            });
            made.push(((*kinds, one), [(experts_in, in_grid), (experts_out, [(d / rows_out) as u32, 1, 1])], parts));
        }
        let m = made.iter().find(|m| m.0 == (*kinds, one)).expect("made above");
        (run.push(m.1), many.push(m.2));
    }
    let tiles = |rows: usize, part: usize| match (own, by_rows(store)) {
        (Some(o), _) => crate::kquant_many::tiles(o[part], rows),
        (None, true) => crate::kquant_rows::rows_tiles(rows),
        (None, false) => {
            let (_, y, z) = kk::product_groups(rows, 1, kk::RE, 1);
            [y, z]
        }
    };
    // The parts of every layer whose long piece's kernel is another than `many`'s, by `source` of its packing, row length
    // and place.
    let others = |source: &dyn Fn(Kq, usize, usize) -> Option<String>| -> Vec<[Option<(String, Vec<(&'static str, f64)>)>; 3]> {
        let of = |kinds: &[Kq; 3]| {
            let parts = parts_of(kinds, kk::Layout::new(d, ff, *kinds).gate);
            [0, 1, 2].map(|part| source(parts[part].0 .0, parts[part].0 .1, part).map(|text| (text, parts[part].2.clone())))
        };
        store.kinds.iter().map(of).collect()
    };
    let column_of = |part: usize| match own {
        Some(o) => o[part].pairs,
        None if thread_a_row => crate::kquant_rows::ROW_PAIRS,
        None => kk::te(),
    };
    let column = [0, 1].map(|part| shapes[part].map_or(column_of(part), |s| s.positions));
    let in_shape = |part: usize, rows: usize| shapes[part].map_or_else(|| tiles(rows, part), |s| reads::tiles(s, rows));
    let built = set.read.as_ref().and_then(|a| a.built).filter(|_| shapes.iter().any(|s| s.is_some()));
    let long = match (own, built) {
        (Some(o), _) => {
            let parts = others(&|kind, cols, part| (o[part / 2].alt > 0).then(|| crate::kquant_many::kernel(kind, cols, o[part / 2].whole())));
            parts.iter().flatten().any(|p| p.is_some()).then(|| KLong { from: crate::kquant_many::LONG, parts, tiles: [tiles(ff, 0), tiles(d, 1)], column })
        }
        (None, Some(from)) => Some(KLong { from, parts: others(&|kind, cols, part| shapes[part / 2].map(|_| as_built(kind, cols, part))), tiles: [tiles(ff, 0), tiles(d, 1)], column: [column_of(0), column_of(1)] }),
        (None, None) => None,
    };
    KExperts { run, many, tiles: [in_shape(0, ff), in_shape(1, d)], column, long }
}

/// Whether a long piece's experts by expert take kquant_rows::experts_rows_for, a thread a row,
/// in columns of up to kquant_rows::ROW_PAIRS pairs: kquant_kernels::experts_many's sums, bit
/// for bit. Only where every layer's gate and up are IQ4_XS (unsloth's UD-IQ4_XS): there a layer
/// of 8,192 pairs took 6.09 ms for experts_many's 9.20 (gate and up each unit's codes read a sum
/// ahead, down each unit decoded a sum ahead; 7.45 with none read ahead), where with gate and up
/// in Q4_K or Q5_K it took 8.33 to 9.40 for 7.59 to 8.48 (kbench kqmany, every sum the same).
/// KEYHOLE_KQ_ROWS=0: experts_many for every store, as before (to compare).
pub(super) fn by_rows(store: &Store) -> bool {
    std::env::var_os("KEYHOLE_KQ_ROWS").is_none_or(|v| v != "0") && !store.kinds.is_empty() && store.kinds.iter().all(|k| k[0] == Kq::Iq4xs && k[1] == Kq::Iq4xs)
}
