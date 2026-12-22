//! A long piece's fixed products that the shader computes faster than AMD's matrix units: in f32, in the form of
//! kquant_many's kernels for a dense matrix (`dense`, `dense_q8`, `mixer`), a thread a row for 16 positions at once, each
//! position's input read once for a subgroup of threads. The units take a product in two limbs of int8 with their sums in
//! int32 (mma.rs); an RX 7900 GRE made 6 to 8.5 T multiply-adds a second of the model's products so, and 8.5 to 12.5 T in
//! this form (`kbench mma forms`; results/qwen-read.md, "Long pieces in f32"). The units stay ahead on the longest rows,
//! Q8_0's of 4,096 and 8,192 weights, and keep them.
//!
//! The bits: a K-quant's or IQ4_XS's rows get a step's, which the units' do not (their inputs are rounded into the limbs);
//! Q8_0's get sums made as a K-quant's are, neither a step's nor the units'. Beside f64's sums the f32 form's mean error is
//! about the units' on rows of 2,048 weights (1.0e-8 to 1.1e-8 of the sum of the sizes for 0.9e-8 to 1.5e-8), and larger
//! on rows of 256 and 512 (1.6e-8 to 2.3e-8 for 1.0e-8 to 1.4e-8).
//!
//! Only on RDNA3's cards (`CARDS`), where the placed kernels take the units (`super::Way::floats`); measured on an RX 7900
//! GRE alone. An RX 9070 XT's units make 2.6 times the int8 products of that card's a second (results/rx9070xt.md), and an
//! integrated GPU reads the weights, here again for every 16 positions, from the machine's RAM: both keep their units.

use super::Codes;
use crate::kquant_many::{self as km, Many, Way};

/// A kernel as the load's kernel maker takes it (qwen4/open.rs `make`: its source and constants), and its grid: the
/// positions a workgroup takes, then its workgroups in y and z.
pub type Kernel = ((String, Vec<(&'static str, f64)>), [u32; 3]);

/// RDNA3's cards by PCI device number, as the PCI ID list has them: Navi 31 (Radeon RX 7900 XT, XTX, GRE and 7900M), Navi
/// 32 (RX 7700 XT and 7800 XT), Navi 33 (RX 7600 and 7700S, Pro W7600).
const CARDS: [u32; 3] = [0x744C, 0x747E, 0x7480];

/// Whether a card of `vendor` and PCI `device` takes them: one of `CARDS`, unless KEYHOLE_MMA_FLOATS=0 (every product on the
/// units, as before: to compare) or KEYHOLE_MMA_PLACED names the units' shape for every product; with KEYHOLE_MMA_FLOATS=1
/// any card.
pub fn wanted(vendor: u32, device: u32) -> bool {
    match std::env::var("KEYHOLE_MMA_FLOATS").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => vendor == 0x1002 && CARDS.contains(&device) && std::env::var_os("KEYHOLE_MMA_PLACED").is_none(),
    }
}

/// The form of a long piece's product of rows of `cols` weights in `codes`, as measured on an RX 7900 GRE (`kbench mma
/// forms`); None: the units'.
pub fn rule(codes: Codes, cols: usize) -> Option<(Many, Way)> {
    let form = |shape: &str, by_column: bool, apart: bool| Some((shape.parse().expect("a shape"), Way { by_column, apart, few: false }));
    match (codes, cols) {
        (Codes::Iq4, _) => None,
        (_, 256) => form("16x1x256/w4", true, true),
        (_, 512) => form("16x1x512/w8", true, false),
        (Codes::Q8, 2048) => form("16x1x512/w8", true, true),
        (Codes::Q8, _) => None,
        (Codes::Q6k, 2048 | 4096) => form("16x1x512/w8", false, false),
        (Codes::Iq4xs, 2048 | 4096) => form("16x1x256/w4", true, true),
        (_, 2048) => form("16x1x512/w8", true, false),
        (_, 4096) => form("16x1x512/w8", true, true),
        _ => None,
    }
}

/// The kernel of a long piece's product over `rows` rows of `cols` in `codes`, its rows written from element `at` on of a
/// position's `row`, where `rule` has a form for it.
pub fn product(codes: Codes, rows: usize, cols: usize, row: usize, at: usize) -> Option<Kernel> {
    let (shape, way) = rule(codes, cols)?;
    let source = match codes.kq() {
        Some(kq) => km::dense(kq, cols, shape, row, at, way),
        None => km::dense_q8(cols, shape, row, at, way),
    };
    Some(((source, vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)]), km::dense_grid(shape, rows)))
}

/// The kernel of a mixer's up product over 4 `d` rows of `low` in `codes` with the mixer's output in one, where `rule` has
/// a form for the product: every word of `product`'s kernel and then qwen4_kernels::combine's.
pub fn mixer(codes: Codes, d: usize, low: usize) -> Option<Kernel> {
    let (shape, way) = rule(codes, low)?;
    let source = match codes.kq() {
        Some(kq) => km::mixer(kq, low, shape, way),
        None => km::mixer_q8(low, shape, way),
    };
    Some(((source, vec![("ROWS", (4 * d) as f64), ("BLOCKS", (low / 256) as f64), ("D", d as f64)]), km::mixer_grid(shape, d)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{bytes, Gpu};
    use crate::kquant_kernels as kk;
    use crate::kquants::{tests::{input, random_blocks}, Kq};
    use crate::qwen4_kernels as k;
    use crate::search::bench::read_back;
    use wgpu::{Buffer, ComputePipeline};

    const CODES: [Codes; 5] = [Codes::Q8, Codes::Iq4xs, Codes::Q4k, Codes::Q5k, Codes::Q6k];

    /// Which products the units keep: Q8_0's of 4,096 weights a row and more, and IQ4_NL's.
    #[test]
    fn the_units_keep_the_longest_rows() {
        for codes in CODES {
            assert_eq!([256, 512, 2048, 4096, 8192].map(|cols| rule(codes, cols).is_some()), [true, true, true, codes != Codes::Q8, false], "{codes:?}");
        }
        assert!(rule(Codes::Iq4, 2048).is_none());
        let small = wgpu::Limits { max_compute_workgroup_storage_size: 32768, max_compute_invocations_per_workgroup: 1024, max_compute_workgroup_size_x: 1024, ..Default::default() };
        assert!(CODES.iter().flat_map(|&c| [256, 512, 2048, 4096].map(|cols| rule(c, cols))).flatten().all(|(s, _)| s.runs_on(&small) && km::mixer_memory(s) <= 32768));
    }

    /// On the GPU: a K-quant's rows get a step's bits, in runs of 16 positions and more, written into a longer row too; and
    /// a mixer's kernel of the up product and the output in one writes the two kernels' words, Q8_0's too.
    #[test]
    fn the_words_of_the_kernels_they_stand_for() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let uniform = |count: usize| {
            let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
            pos
        };
        let run = |kernel: &ComputePipeline, on: &[&Buffer], grid: (u32, u32, u32), out: &Buffer, words: usize| read_back(&gpu, &[(kernel, &gpu.bind(kernel, on), grid)], out, words);
        let over = |[t, y, z]: [u32; 3], count: usize| (count.div_ceil(t as usize) as u32, y, z);
        let kernel = |((source, constants), _): &Kernel| gpu.kernel_as(source, constants, false);
        let (rows, count) = (1037usize, 37usize);
        let mut other: Vec<String> = vec![];
        for (kq, cols) in [(Kq::Q5k, 2048usize), (Kq::Q6k, 2048), (Kq::Q4k, 2048), (Kq::Iq4xs, 2048), (Kq::Q6k, 4096), (Kq::Iq4xs, 4096), (Kq::Q5k, 512), (Kq::Q6k, 256), (Kq::Q4k, 256)] {
            let mut packed = vec![0; kk::vram_bytes(kq, rows, cols)];
            kk::pack(kq, &random_blocks(kq, rows * cols / 256, 90), &mut packed);
            let x = input(count * cols, 91);
            let (pos, w, x) = (uniform(count), gpu.weights(&packed), gpu.weights(bytes(&x)));
            let y = gpu.storage((count * rows * 4) as u64);
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
            let want = run(&gpu.kernel(&kk::product(kq, 1, 1), &constants), &[&pos, &w, &x, &y], kk::product_groups(rows, count, 1, 1), &y, count * rows);
            for (row, at) in [(rows, 0), (rows + 11, 7)] {
                let long = product(Codes::of(kq), rows, cols, row, at).expect("a form");
                let y = gpu.storage((count * row * 4) as u64);
                let got = run(&kernel(&long), &[&pos, &w, &x, &y], over(long.1, count), &y, count * row);
                if (0..count).any(|t| got[t * row + at..][..rows] != want[t * rows..][..rows]) {
                    other.push(format!("{kq:?} {rows} x {cols} into {row} from {at}"));
                }
            }
        }
        let (d, low) = (328usize, 256usize);
        for codes in CODES {
            let packed = match codes.kq() {
                Some(kq) => {
                    let mut packed = vec![0; kk::vram_bytes(kq, 4 * d, low)];
                    kk::pack(kq, &random_blocks(kq, 4 * d * low / 256, 92), &mut packed);
                    packed
                }
                None => super::super::check::random(codes, 4 * d, low, 93, false).iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let (pos, w, x, n) = (uniform(count), gpu.weights(&packed), gpu.weights(bytes(&input(count * low, 94))), gpu.weights(bytes(&input(count * 4 * d, 95))));
            let (g, h, one) = (gpu.storage((count * 4 * d * 4) as u64), gpu.storage((count * d * 4) as u64), gpu.storage((count * d * 4) as u64));
            let up = product(codes, 4 * d, low, 4 * d, 0).expect("a form");
            let _ = run(&kernel(&up), &[&pos, &w, &x, &g], over(up.1, count), &g, count * 4 * d);
            let want = run(&gpu.kernel(&k::combine(), &[("D", d as f64)]), &[&n, &g, &h], (d.div_ceil(64) as u32, count as u32, 1), &h, count * d);
            let fused = mixer(codes, d, low).expect("a form");
            let got = run(&kernel(&fused), &[&pos, &w, &x, &one, &n], over(fused.1, count), &one, count * d);
            if got != want || want.iter().all(|&word| word == 0) {
                other.push(format!("{codes:?}: a mixer's up product and output in one, {} of {} words", got.iter().zip(&want).filter(|(a, b)| a != b).count(), got.len()));
            }
        }
        assert!(other.is_empty(), "other words:\n{}", other.join("\n"));
    }
}
