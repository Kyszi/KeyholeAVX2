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
use crate::kquants::Kq;

/// What the time of a product of `kind` is filed under (`time_gpu`).
fn products_of(kind: Kq) -> &'static str {
    match kind {
        Kq::Q4k => "Q4_K products",
        Kq::Q5k => "Q5_K products",
        Kq::Q6k => "Q6_K products",
        Kq::Iq4xs => "IQ4_XS products",
    }
}

/// A product's kernels over a matrix of these packings (kquant_kernels.rs PRODUCT), as the load's
/// other products have theirs (`Product`, open.rs `prod_on`): a step's, a row a half-workgroup and a
/// position a workgroup, with its workgroups for all the rows (y and z, kquant_kernels::
/// product_groups); and for runs of more than one position, each with the most positions it serves
/// and its grid, x the positions a workgroup takes: runs of up to 2, 4, 5, 6 and SHORT positions in the
/// shapes kquant_kernels::run_shape gives the matrix, then a batch's in the shape and blocks
/// kquant_kernels::batch_shape gives it. Each gives a row and a position the step's bits
/// (kquant_kernels.rs, the test `dense_products_of_a_step_and_of_a_batch`), so a batch gives a
/// step's numbers here as with the other packings.
#[derive(Clone, Copy)]
pub(super) struct KProduct {
    pub(super) step: usize,
    pub(super) grid: [u32; 2],
    pub(super) runs: [(usize, usize, [u32; 3]); 6],
    /// A long piece's kernel on the card's matrix units (crate::mma) for runs of mma::from()
    /// positions or more, with its grid as `runs` give theirs: where the device has the units,
    /// for every packing.
    pub(super) mma: Option<(usize, [u32; 3])>,
}

/// The kernels of a product of `rows` rows of `cols` weights in `kind`, writing its rows from
/// element `at` on of a position's row of `row` elements (`row` equal to `rows`: the whole row).
pub(super) fn kproduct(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, kind: Kq, rows: usize, cols: usize, row: usize, at: usize, units: bool) -> KProduct {
    let name = products_of(kind);
    let constants = vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
    let placed = |source: String| if row == rows { source } else { k::into(source, row, at) };
    // Rows of fewer than 32 units (kquant_kernels::narrow_rows): a step and a short run (up to SHORT
    // positions) by `step_as`, 8 threads a row, a position a workgroup.
    let narrow = (row == rows && kk::narrow_rows(cols)).then_some(kk::Shape { threads: 8, rows: 1 });
    let step = make(name, (placed(narrow.map_or_else(|| kk::product(kind, 1, 1), |shape| kk::step_as(kind, cols, shape))), constants.clone()));
    let (_, y, z) = narrow.map_or_else(|| kk::product_groups(rows, 1, 1, 1), |shape| kk::groups_of(rows, 1, kk::rows_a_group(shape)));
    // Runs of 5 and 6 in shapes of their own (kquant_kernels::run_shape; KEYHOLE_FIVE_SIX=0: SHORT's, as before).
    let five_six = std::env::var_os("KEYHOLE_FIVE_SIX").is_none_or(|v| v != "0");
    let runs = [2, 4, 5, 6, SHORT, usize::MAX].map(|most| {
        if let (Some(_), true) = (narrow, most <= SHORT) {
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
    use crate::mma::{Codes, SHAPE};
    let codes = Codes::of(kind);
    let mma = units.then(|| {
        let tiles = rows.div_ceil(SHAPE.rt as usize);
        (make(name, (crate::mma::marker(codes, rows, cols, row, at), vec![])), [SHAPE.pt, 256, tiles.div_ceil(256) as u32])
    });
    KProduct { step, grid: [y, z], runs, mma }
}

/// The packing of a tensor of the model's file, if it is one of these. Such a tensor loads as
/// kquant_kernels::pack lays it out (open.rs `load`).
pub(super) fn kind_of(g: &Gguf, name: &str) -> Option<Kq> {
    g.tensors.get(name).and_then(|t| Kq::of(t.typ))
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
}

pub(super) fn kexperts(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, store: &Store, ones: &[usize], few: bool) -> KExperts {
    let (d, ff, used) = (store.cols, store.ff, store.per_token);
    assert!(ones.iter().all(|&one| one % 16 == 0), "an expert's slot is not a whole number of vec4");
    let mut made: Vec<(([Kq; 3], usize), [(usize, [u32; 3]); 2], [usize; 3])> = vec![];
    let (mut run, mut many) = (vec![], vec![]);
    let thread_a_row = by_rows(store);
    for (kinds, &one) in store.kinds.iter().zip(ones) {
        if !made.iter().any(|m| m.0 == (*kinds, one)) {
            let layout = kk::Layout::new(d, ff, *kinds);
            let constants = vec![("COLS", d as f64), ("FF", ff as f64), ("GATE", layout.gate as f64), ("EXPERT", (one / 16) as f64)];
            // A short run's positions next to each other in the grid (qwen4_kernels::positions_together).
            let together = crate::qwen4_kernels::positions_together();
            // In this card's shape (kquant_kernels::fewer_threads, `few`): the same bits.
            let (gate_up, rows_in) = kk::experts_in_sized(kinds[0], d, ff, few);
            let experts_in = make("VRAM experts", (if together { kk::together(&gate_up) } else { gate_up }, constants.clone()));
            let in_grid = if together { [used as u32, 1, (ff / rows_in) as u32] } else { [(ff / rows_in) as u32, used as u32, 1] };
            let (out, rows_out) = kk::experts_out_sized(kinds[2], ff, few);
            let experts_out = make("VRAM experts", (out, constants));
            let mut by = |kind: Kq, rows: usize, cols: usize, at: usize| {
                let source = if thread_a_row { crate::kquant_rows::experts_rows_for(kind, cols, crate::kquant_rows::ROW_PAIRS) } else { kk::experts_many(kind) };
                make("experts by expert", (source, vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64), ("AT", at as f64)]))
            };
            let parts = [by(kinds[0], ff, d, 0), by(kinds[1], ff, d, layout.gate), by(kinds[2], d, ff, 2 * layout.gate)];
            made.push(((*kinds, one), [(experts_in, in_grid), (experts_out, [(d / rows_out) as u32, 1, 1])], parts));
        }
        let m = made.iter().find(|m| m.0 == (*kinds, one)).expect("made above");
        (run.push(m.1), many.push(m.2));
    }
    let tiles = |rows: usize| match by_rows(store) {
        true => crate::kquant_rows::rows_tiles(rows),
        false => {
            let (_, y, z) = kk::product_groups(rows, 1, kk::RE, 1);
            [y, z]
        }
    };
    KExperts { run, many, tiles: [tiles(ff), tiles(d)] }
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
