use super::*;
use crate::gpu::{bytes, Gpu};
use wgpu::Buffer;

/// A fixed sequence of numbers in [-1, 1).
fn numbers(count: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// One kernel run on these buffers, then `out` read back.
fn once(gpu: &Gpu, kernel: &wgpu::ComputePipeline, buffers: &[&Buffer], groups: (u32, u32, u32), out: &Buffer, len: usize) -> Vec<f32> {
    let bind = gpu.bind(kernel, buffers);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, groups.2);
    }
    let mut got = vec![0f32; len];
    gpu.finish(enc, out, &gpu.staging(len as u64 * 4), &mut got);
    got
}

fn uniform(gpu: &Gpu, at: usize, count: usize) -> Buffer {
    let b = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&b, 0, &pos(at, count));
    b
}

#[test]
fn every_kernel_compiles() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let sources: [(String, &[(&str, f64)]); 50] = [
        (batch(q8(RB, TB), 16480, 2560), &[("ROWS", 16480.0), ("BLOCKS", 80.0), ("PERIOD", 10.0)]),
        (batch(iq4(RB, TB), 10240, 320), &[("ROWS", 10240.0), ("BLOCKS", 10.0), ("PERIOD", 5.0)]),
        (experts_in_q8(), &[("COLS", 2560.0), ("FF", 640.0)]),
        (experts_out_q8(), &[("COLS", 2560.0), ("FF", 640.0)]),
        (experts_many_q8(), &[("ROWS", 640.0), ("BLOCKS", 80.0), ("PERIOD", 10.0), ("PART", 1.0), ("MATRIX", 435200.0)]),
        (idx_scores(), &[("BUDGET", 512.0), ("ROW", 32768.0)]),
        (head_in(), &[("D", 2560.0), ("EPS", 1e-6)]),
        (q4(RB, TB), &[("ROWS", 2560.0), ("BLOCKS", 80.0), ("PERIOD", 5.0)]),
        (q4_0(experts_in()), &[("COLS", 2560.0), ("FF", 640.0)]),
        (q4_0(experts_out()), &[("COLS", 2560.0), ("FF", 640.0)]),
        (experts_many(), &[("ROWS", 640.0), ("BLOCKS", 80.0), ("PERIOD", 5.0), ("PART", 1.0), ("MATRIX", 230400.0)]),
        (many_act(), &[("FF", 640.0)]),
        (many_sum(), &[("D", 2560.0), ("USED", 10.0)]),
        (idx_prep(), &[("EPS", 1e-6), ("RAW_RING", 1036.0)]),
        (idx_pool(), &[("EPS", 1e-6), ("RAW_RING", 1036.0)]),
        (idx_select(), &[("BUDGET", 512.0), ("ROW", 32768.0)]),
        (q8(1, 1), &[("ROWS", 16480.0), ("BLOCKS", 80.0)]),
        (iq4(1, 1), &[("ROWS", 10240.0), ("BLOCKS", 10.0)]),
        (f32s(1, 1), &[("ROWS", 513.0), ("BLOCKS", 80.0)]),
        (q8(RB, TB), &[("ROWS", 16480.0), ("BLOCKS", 80.0), ("PERIOD", 10.0)]),
        (iq4(RB, TB), &[("ROWS", 10240.0), ("BLOCKS", 10.0), ("PERIOD", 5.0)]),
        (f32s(RB, TB), &[("ROWS", 513.0), ("BLOCKS", 80.0), ("PERIOD", 1.0)]),
        (after_moe(), &[("D", 2560.0), ("EPS", 1e-6), ("FIRST", 0.0), ("GATE", 512.0)]),
        (after_mixer(), &[("D", 2560.0), ("EPS", 1e-6)]),
        (after_moe_at(2560).unwrap(), &[("D", 2560.0), ("EPS", 1e-6), ("FIRST", 0.0), ("GATE", 512.0)]),
        (after_mixer_at(2048).unwrap(), &[("D", 2048.0), ("EPS", 1e-6)]),
        (lowrank(), &[("LOW", 320.0), ("INJECT", 4.0), ("ROW", 324.0)]),
        (combine(), &[("D", 2560.0)]),
        (conv(), &[("CHANNELS", 10240.0), ("ROW", 16480.0)]),
        (delta(), &[("KEYS", 16.0), ("VALUES", 48.0), ("EPS", 1e-6), ("SCALE", 0.0883883476), ("ROW", 16480.0)]),
        (delta_runs(), &[("KEYS", 16.0), ("VALUES", 48.0), ("EPS", 1e-6), ("SCALE", 0.0883883476), ("ROW", 16480.0)]),
        (delta_relay(4), &[("KEYS", 16.0), ("VALUES", 48.0), ("EPS", 1e-6), ("SCALE", 0.0883883476), ("ROW", 16480.0)]),
        (delta_relay_each(4), &[("KEYS", 16.0), ("VALUES", 48.0), ("EPS", 1e-6), ("SCALE", 0.0883883476), ("ROW", 16480.0)]),
        (delta_chunk_prep(), &[("KEYS", 16.0), ("VALUES", 48.0), ("EPS", 1e-6), ("SCALE", 0.0883883476), ("ROW", 16480.0)]),
        (delta_chunk_walk(), &[("KEYS", 16.0), ("VALUES", 48.0), ("EPS", 1e-6), ("SCALE", 0.0883883476), ("ROW", 16480.0)]),
        (delta_chunk_norm(), &[("KEYS", 16.0), ("VALUES", 48.0), ("EPS", 1e-6), ("SCALE", 0.0883883476), ("ROW", 16480.0)]),
        (ahead(&q8(1, 4), 4).unwrap(), &[("ROWS", 260.0), ("BLOCKS", 256.0)]),
        (prep(), &[("HEADS", 24.0), ("KV", 2.0), ("EPS", 1e-6)]),
        (attend_scores(), &[("HEADS", 24.0), ("KV", 2.0), ("BUDGET", 512.0)]),
        (attend(), &[("HEADS", 24.0), ("KV", 2.0), ("BUDGET", 512.0), ("SHORT", 8.0)]),
        (attend_class(512, 32), &[("HEADS", 24.0), ("KV", 2.0), ("BUDGET", 512.0)]),
        (attend_join(), &[("HEADS", 24.0), ("KV", 2.0)]),
        (pick(), &[("EXPERTS", 512.0), ("USED", 10.0), ("SIZE", 512.0)]),
        (mixer_up(false, 1), &[("ROWS", 10240.0), ("BLOCKS", 10.0), ("PERIOD", 2560.0), ("D", 2560.0), ("CROW", 324.0), ("INJECT", 4.0)]),
        (mixer_up(true, 1), &[("ROWS", 10240.0), ("BLOCKS", 10.0), ("PERIOD", 2560.0), ("D", 2560.0), ("CROW", 320.0), ("INJECT", 0.0)]),
        (experts_in(), &[("COLS", 2560.0), ("FF", 640.0)]),
        (experts_out(), &[("COLS", 2560.0), ("FF", 640.0)]),
        (swiglu(), &[("N", 640.0)]),
        (ple_c(), &[("D", 2560.0), ("EPS", 1e-6), ("ROOT", 50.596443)]),
        (ple_x(), &[("D", 2560.0), ("EPS", 1e-6)]),
    ];
    for (source, constants) in &sources {
        gpu.kernel(source, constants);
    }
    gpu.kernel(&ple_hist(), &[("D", 2560.0)]);
    gpu.kernel(&copy_row(), &[("N", 8192.0)]);
    gpu.wait();
}

/// The VRAM experts' kernels of both of the model's files, IQ4_NL as its 4-bit file holds
/// experts and Q8_0 as its 8-bit file does, on three experts of random blocks for two
/// positions: what the CPU's experts give (mxfp4.rs; gate and up, silu, down), summed by
/// their weights, within the rounding of the order of the sums.
#[test]
fn vram_experts_compute_what_the_cpu_computes() {
    use crate::mxfp4::Format;
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (count, used) = (2usize, 3usize);
    let weights = [0.5f32, 0.3, 0.2];
    // Small matrices of both packings, and Qwen4-35B-A3B's experts' shape in its packing (2,048 by 512, Q8_0).
    for (format, sources, cols, ff) in [(Format::Iq4nl, [experts_in(), experts_out()], 512usize, 128usize), (Format::Q8, [experts_in_q8(), experts_out_q8()], 512, 128), (Format::Q8, [experts_in_q8(), experts_out_q8()], 2048, 512)] {
        let (head, body) = (format.head(), format.body());
        // A matrix as the file stores it: blocks of an fp16 scale of 1/64 to 1/32, then random bytes.
        let matrix = |seed: u64| -> Vec<u8> {
            let (codes, scales) = (numbers(ff * cols / 32 * body, seed), numbers(ff * cols / 32, seed + 100));
            let block = |b: usize| (0x2400u16 + ((scales[b] + 1.0) * 512.0) as u16).to_le_bytes().into_iter().chain(codes[b * body..][..body].iter().map(|&v| ((v + 1.0) * 128.0) as u8));
            (0..ff * cols / 32).flat_map(block).collect()
        };
        let stored: Vec<[Vec<u8>; 3]> = (0..used as u64).map(|e| [matrix(10 * e + 1), matrix(10 * e + 2), matrix(10 * e + 3)]).collect(); // gate, up, down
        let mut packed = vec![];
        for m in stored.iter().flatten() {
            let mut split = vec![0; m.len()];
            crate::kernels::split(m, &mut split, head, body);
            packed.extend(split);
        }
        let x = numbers(count * cols, 9);
        let mut want = vec![0f32; count * cols];
        for t in 0..count {
            for (e, [gate, up, down]) in stored.iter().enumerate() {
                let (mut g, mut u, mut out) = (vec![0f32; ff], vec![0f32; ff], vec![0f32; cols]);
                format.gemv(gate, &x[t * cols..][..cols], &mut g);
                format.gemv(up, &x[t * cols..][..cols], &mut u);
                let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
                format.gemv(down, &act, &mut out);
                want[t * cols..][..cols].iter_mut().zip(&out).for_each(|(w, o)| *w += weights[e] * o);
            }
        }
        // Every position's three experts at slots 0 to 2, with the same weights.
        let routed: Vec<u8> = (0..count).flat_map(|_| crate::kernels::routed(&[0, 1, 2], &weights)).collect();
        let constants = [("COLS", cols as f64), ("FF", ff as f64)];
        let (routeds, hot, xin) = (gpu.weights(&routed), gpu.weights(&packed), gpu.weights(bytes(&x)));
        let (act, mix) = (gpu.storage((count * 12 * ff * 4) as u64), gpu.storage((count * cols * 4) as u64));
        let rows = crate::kernels::NL_ROWS as u32;
        once(&gpu, &gpu.kernel(&sources[0], &constants), &[&routeds, &hot, &xin, &act], (ff as u32 / rows, used as u32, count as u32), &act, 1);
        let got = once(&gpu, &gpu.kernel(&sources[1], &constants), &[&routeds, &hot, &act, &mix], (cols as u32 / rows, count as u32, 1), &mix, count * cols);
        let scale = want.iter().map(|w| w.abs()).fold(0f32, f32::max);
        let worst = want.iter().zip(&got).map(|(w, g)| (w - g).abs()).fold(0f32, f32::max);
        assert!(scale > 0.0 && worst <= 1e-5 * scale, "{format:?}, {cols} by {ff}: off by {worst} of {scale}");
    }
}

/// The indexer's choice for two positions that see 37 complete blocks, 5 kept, and 1,000
/// blocks, 300 kept: the best scores as the CPU computes them, in order (IDX_SELECT's bitmap);
/// with all but 3 of the pooled keys zero, so that those chosen among the equal scores of 0
/// must be the lowest such blocks (its other way, by runs of blocks).
#[test]
fn indexer_keeps_the_best_blocks() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    for (count, nb, budget, zeros) in [(2, 37, 5, 0), (2, 37, 5, 34), (2, 1000, 300, 0), (2, 1000, 300, 997)] {
        let iq = numbers(count * 4 * 128, 5);
        let mut pooled = numbers(nb * 128, 6);
        pooled[..zeros * 128].iter_mut().for_each(|v| *v = 0.0);
        let (params, iq_gpu, pooled_gpu, row) = (uniform(&gpu, 4 * nb, count), gpu.weights(bytes(&iq)), gpu.weights(bytes(&pooled)), score_row(4 * nb + count));
        let constants = [("BUDGET", budget as f64), ("ROW", row as f64)];
        let (scores, chosen) = (gpu.storage((count * row) as u64 * 4), gpu.storage((count * budget) as u64 * 4));
        once(&gpu, &gpu.kernel(&idx_scores(), &constants), &[&params, &iq_gpu, &pooled_gpu, &scores], ((row / IDX_TILE) as u32, count as u32, 1), &scores, 1);
        let got = once(&gpu, &gpu.kernel(&idx_select(), &constants), &[&params, &scores, &chosen], (count as u32, 1, 1), &chosen, count * budget);
        for t in 0..count {
            let score = |b: usize| (0..4).map(|e| (0..128).map(|i| iq[(t * 4 + e) * 128 + i] * pooled[b * 128 + i]).sum::<f32>().max(0.0)).sum::<f32>();
            let mut best: Vec<usize> = (0..nb).collect();
            best.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
            let mut want: Vec<u32> = best[..budget].iter().map(|&b| b as u32).collect();
            want.sort();
            let got: Vec<u32> = got[t * budget..][..budget].iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, want, "{zeros} zero keys, position {t}");
        }
    }
}

/// The indexer's scores of 9 positions that see some 1,000 blocks (300 kept), in one run, in
/// runs of 2 and 4, and one at a time: the same bits, with a workgroup taking one position of
/// the run (SPREAD as built, 1,024 blocks) or up to four (SPREAD 0).
#[test]
fn indexer_scores_the_same_in_any_run() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (nb, budget, count) = (1000usize, 300usize, 9usize);
    let iq = numbers(count * 4 * 128, 7);
    let pooled = gpu.weights(bytes(&numbers((nb + 3) * 128, 8)));
    let at0 = 4 * nb - 1; // the first position that sees nb blocks
    let row = score_row(at0 + count);
    let mut each = vec![];
    for spread in [None, Some(0.0)] {
        let mut constants = vec![("BUDGET", budget as f64), ("ROW", row as f64)];
        constants.extend(spread.map(|s| ("SPREAD", s)));
        let kernel = gpu.kernel(&idx_scores(), &constants);
        let scored = |from: usize, n: usize| -> Vec<Vec<u32>> {
            let (params, queries, scores) = (uniform(&gpu, at0 + from, n), gpu.weights(bytes(&iq[from * 512..][..n * 512])), gpu.storage((n * row) as u64 * 4));
            let got = once(&gpu, &kernel, &[&params, &queries, &pooled, &scores], ((row / IDX_TILE) as u32, n as u32, 1), &scores, n * row);
            (0..n).map(|t| got[t * row..][..(at0 + from + t + 1) / 4].iter().map(|v| v.to_bits()).collect()).collect()
        };
        let whole = scored(0, count);
        assert!(whole.iter().all(|w| w.iter().filter(|&&s| s != 0).count() > nb / 2), "scores not written");
        for run in [1, 2, 4] {
            let parts: Vec<Vec<u32>> = (0..count).step_by(run).flat_map(|from| scored(from, run.min(count - from))).collect();
            assert_eq!(parts, whole, "runs of {run}, SPREAD {spread:?}");
        }
        each.push(whole);
    }
    assert_eq!(each[0], each[1], "SPREAD as built against 0");
    // By a thread a block (IDX_SCORES_LONG's form), one position a workgroup and two.
    for per in [1usize, 2] {
        let kernel = gpu.kernel(&idx_scores_short(per), &[("BUDGET", budget as f64), ("ROW", row as f64)]);
        for run in [1, 3, 8] {
            let scored = |from: usize, n: usize| -> Vec<Vec<u32>> {
                let (params, queries, scores) = (uniform(&gpu, at0 + from, n), gpu.weights(bytes(&iq[from * 512..][..n * 512])), gpu.storage((n * row) as u64 * 4));
                let got = once(&gpu, &kernel, &[&params, &queries, &pooled, &scores], (n.div_ceil(per) as u32, (row / LONG_WG) as u32, 1), &scores, n * row);
                (0..n).map(|t| got[t * row..][..(at0 + from + t + 1) / 4].iter().map(|v| v.to_bits()).collect()).collect()
            };
            let parts: Vec<Vec<u32>> = (0..count).step_by(run).flat_map(|from| scored(from, run.min(count - from))).collect();
            assert_eq!(parts, each[0], "runs of {run}, {per} positions a workgroup");
        }
    }
}

/// The ring of raw keys: forty positions in runs of 1 to 8, their raw keys in a ring of twelve
/// (it goes round three times) and in one that holds them all: every pooled key the same to
/// the bit.
#[test]
fn raw_keys_in_a_ring_pool_the_same() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let positions = 40;
    let (qnorm, knorm, rope) = (gpu.weights(bytes(&numbers(128, 21))), gpu.weights(bytes(&numbers(128, 22))), gpu.weights(bytes(&numbers(positions * 128, 23))));
    let keys = numbers(positions * 5 * 128, 24); // [position][4 query heads, the key][DIM]
    let pooled = |ring: usize| {
        let constants = [("EPS", 1e-6), ("RAW_RING", ring as f64)];
        let (prep, pool) = (gpu.kernel(&idx_prep(), &constants), gpu.kernel(&idx_pool(), &constants));
        let (raw, out, iq) = (gpu.storage(ring as u64 * 128 * 4), gpu.storage((positions / 4 * 128 * 4) as u64), gpu.storage(8 * 4 * 128 * 4));
        let (mut at, mut got) = (0, vec![]);
        for count in [1, 3, 4, 7, 8, 8, 1, 8] {
            let (params, iqk) = (uniform(&gpu, at, count), gpu.weights(bytes(&keys[at * 5 * 128..][..count * 5 * 128])));
            once(&gpu, &prep, &[&params, &iqk, &qnorm, &rope, &iq, &raw], (5, count as u32, 1), &iq, 1);
            got = once(&gpu, &pool, &[&params, &raw, &knorm, &rope, &out], (count as u32, 1, 1), &out, positions / 4 * 128);
            at += count;
        }
        assert_eq!(at, positions);
        got.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
    };
    let (ringed, whole) = (pooled(raw_ring(positions, 8)), pooled(positions));
    assert!(raw_ring(positions, 8) == 12 && whole.iter().all(|&w| w != 0), "a ring that does not go round, or keys that were not pooled");
    assert_eq!(ringed, whole);
}

/// The attention with its keys and values as 16-bit floats (`kv16`): the kernels compile,
/// PREP files what the kernel as it is files, rounded to 16 bits; and on keys and values
/// that 16 bits hold exactly, ATT_SCORES and ATTEND give what the kernels as they are give.
#[test]
fn keys_and_values_in_16_bits() {
    use crate::mxfp4::half;
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (heads, kv, budget, count, at) = (24usize, 2usize, 512usize, 2usize, 37usize);
    let constants = [("HEADS", heads as f64), ("KV", kv as f64), ("BUDGET", budget as f64)];
    let short = [constants[0], constants[1], constants[2], ("SHORT", 8.0)];
    let prep_constants = [("HEADS", heads as f64), ("KV", kv as f64), ("EPS", 1e-6)];
    let positions = at + count;
    // PREP: the same queries, keys and values filed both ways.
    let qkv = gpu.weights(bytes(&numbers(count * (2 * heads + 2 * kv) * 256, 31)));
    let (qnorm, knorm, rope) = (gpu.weights(bytes(&numbers(256, 32))), gpu.weights(bytes(&numbers(256, 33))), gpu.weights(bytes(&numbers(positions * 64, 34))));
    let params = uniform(&gpu, at, count);
    let filed = |source: String, words: usize| {
        let (q, keys, values) = (gpu.storage((count * heads * 256 * 4) as u64), gpu.storage((positions * kv * words * 4) as u64), gpu.storage((positions * kv * words * 4) as u64));
        let kernel = gpu.kernel(&source, &prep_constants);
        let k = once(&gpu, &kernel, &[&params, &qkv, &qnorm, &knorm, &rope, &q, &keys, &values], ((heads + 2 * kv) as u32, count as u32, 1), &keys, positions * kv * words);
        let v = once(&gpu, &kernel, &[&params, &qkv, &qnorm, &knorm, &rope, &q, &keys, &values], ((heads + 2 * kv) as u32, count as u32, 1), &values, positions * kv * words);
        (k, v)
    };
    let (whole, packed) = (filed(prep(), 256), filed(kv16(prep()), 128));
    for (whole, packed) in [(&whole.0, &packed.0), (&whole.1, &packed.1)] {
        let halves: Vec<f32> = packed.iter().flat_map(|w| [w.to_bits() as u16, (w.to_bits() >> 16) as u16]).map(half).collect();
        let from = at * kv * 256; // the run's positions; those before it were not filed
        assert!(whole[from..].iter().any(|&x| x != 0.0));
        for (x, h) in whole[from..].iter().zip(&halves[from..]) {
            assert!((x - h).abs() <= x.abs() / 1024.0 + 1e-7, "{x} filed as {h}");
        }
    }
    // ATT_SCORES and ATTEND on keys and values that are 16-bit floats to begin with.
    let mut state = 77u32;
    let mut bits = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 16) as u16 & 0x83ff) | (((state >> 8) % 3 + 13) as u16) << 10 // a sign, an exponent of 13 to 15, ten bits
    };
    let (key_bits, value_bits): (Vec<u16>, Vec<u16>) = ((0..positions * kv * 256).map(|_| bits()).collect(), (0..positions * kv * 256).map(|_| bits()).collect());
    let floats_of = |bits: &[u16]| gpu.weights(bytes(&bits.iter().map(|&h| half(h)).collect::<Vec<f32>>()));
    let words_of = |bits: &[u16]| gpu.weights(&bits.chunks_exact(2).flat_map(|p| (p[0] as u32 | (p[1] as u32) << 16).to_le_bytes()).collect::<Vec<u8>>());
    let q = gpu.weights(bytes(&numbers(count * heads * 256, 35)));
    let chosen = gpu.storage((count * budget * 4) as u64);
    let most = 4 * budget + 3;
    let attended = |scores_source: String, attend_source: String, keys: &Buffer, values: &Buffer| {
        let (scores, att) = (gpu.storage((8 * heads * most * 4) as u64), gpu.storage((count * heads * 256 * 4) as u64));
        once(&gpu, &gpu.kernel(&scores_source, &constants), &[&params, &q, keys, &chosen, &scores], (attend_groups(heads, kv, budget) as u32, count as u32, kv as u32), &scores, 1);
        once(&gpu, &gpu.kernel(&attend_source, &short), &[&params, &q, keys, values, &qkv, &att, &chosen, &scores], (heads as u32, count as u32, 1), &att, count * heads * 256)
    };
    let whole = attended(attend_scores(), attend(), &floats_of(&key_bits), &floats_of(&value_bits));
    let packed = attended(kv16(attend_scores()), kv16(attend()), &words_of(&key_bits), &words_of(&value_bits));
    assert!(whole.iter().any(|&x| x != 0.0));
    for (a, b) in whole.iter().zip(&packed) {
        assert!((a - b).abs() <= a.abs() * 1e-5 + 1e-6, "{a} and {b}");
    }
}

/// Each product's batch kernel on eleven positions and its step kernel on each of them alone:
/// the same to the bit, every row (301 rows: classes of rows of two sizes); and the IQ4_NL
/// one as the CPU computes it (mxfp4.rs), the Q4_0 one as the rows cpu::q4_row decodes give it.
#[test]
fn products_give_each_position_the_same() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (rows, cols, count) = (301, 640, 11);
    let blocks = rows * cols / 32;
    let (codes, scales) = (numbers(blocks * 32, 1), numbers(blocks, 2));
    // fp16 scales from 0.0625 to 0.125: 0x2C00 to 0x3000.
    let scale = |b: usize| (0x2C00u16 + ((scales[b] + 1.0) * 512.0) as u16).to_le_bytes();
    let (mut iq4_stored, mut q8_stored) = (vec![], vec![]);
    for b in 0..blocks {
        iq4_stored.extend(scale(b));
        iq4_stored.extend(codes[b * 32..][..16].iter().map(|&v| ((v + 1.0) * 128.0) as u8));
        q8_stored.extend(scale(b));
        q8_stored.extend(codes[b * 32..][..32].iter().map(|&v| (v * 127.0) as i8 as u8));
    }
    let split = |stored: &[u8], body: usize| {
        let mut packed = vec![0; stored.len()];
        crate::kernels::split(stored, &mut packed, 2, body);
        packed
    };
    let x = numbers(cols * count, 3);
    let cases: [(fn(usize, usize) -> String, Vec<u8>, usize); 4] = [
        (iq4, split(&iq4_stored, 16), period(cols / 8)),
        (q8, split(&q8_stored, 32), period(cols / 4)),
        (f32s, bytes(&numbers(rows * cols, 4)).to_vec(), 1),
        (q4, split(&iq4_stored, 16), period(cols / 8)), // the same blocks, read as Q4_0
    ];
    for (i, (source, weights, p)) in cases.into_iter().enumerate() {
        let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", p as f64)];
        let (step, batch) = (gpu.kernel(&source(1, 1), &constants[..2]), gpu.kernel(&source(RB, TB), &constants));
        let (w, xb, y) = (gpu.weights(&weights), gpu.weights(bytes(&x)), gpu.storage((rows * count) as u64 * 4));
        let all = once(&gpu, &batch, &[&uniform(&gpu, 0, count), &w, &xb, &y], (count.div_ceil(TB) as u32, 256, tiles(rows, p).div_ceil(256) as u32), &y, rows * count);
        // The batch's kernel as qwen4.rs makes it (`batch`: in blocks, its halving spread), and
        // blocks cut by the grid's edges, spread or not: the same, each into rows of its own.
        let made = [("batch", super::batch(source(RB, TB), rows, cols)), ("spread", spread(source(RB, TB))), ("spread, in blocks of 3x1", blocked(spread(source(RB, TB)), 3, 1)), ("in blocks of 7x2", blocked(source(RB, TB), 7, 2))];
        for (name, text) in made {
            let fresh = gpu.storage((rows * count) as u64 * 4);
            let got = once(&gpu, &gpu.kernel(&text, &constants), &[&uniform(&gpu, 0, count), &w, &xb, &fresh], (count.div_ceil(TB) as u32, 256, tiles(rows, p).div_ceil(256) as u32), &fresh, rows * count);
            assert!(got.iter().map(|v| v.to_bits()).eq(all.iter().map(|v| v.to_bits())), "{name}, period {p}");
        }
        // A short run's kernel, a row and TB positions a workgroup on the step's grid of rows: the same.
        let few = once(&gpu, &gpu.kernel(&source(1, TB), &constants[..2]), &[&uniform(&gpu, 0, count), &w, &xb, &y], (count.div_ceil(TB) as u32, 256, rows.div_ceil(256) as u32), &y, rows * count);
        assert!(few.iter().map(|v| v.to_bits()).eq(all.iter().map(|v| v.to_bits())), "a row and {TB} positions a workgroup, period {p}");
        for t in 0..count {
            let one = gpu.weights(bytes(&x[t * cols..][..cols]));
            let alone = once(&gpu, &step, &[&uniform(&gpu, 0, 1), &w, &one, &y], (1, 256, rows.div_ceil(256) as u32), &y, rows);
            assert_eq!(alone.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), all[t * rows..][..rows].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "period {p}, position {t}");
            if i == 0 || i == 3 {
                let mut want = vec![0f32; rows];
                match i {
                    0 => crate::mxfp4::Format::Iq4nl.gemv(&iq4_stored, &x[t * cols..][..cols], &mut want),
                    _ => want.iter_mut().zip(iq4_stored.chunks_exact(cols / 32 * 18)).for_each(|(w, row)| *w = crate::cpu::dot(&crate::cpu::q4_row(row), &x[t * cols..][..cols])),
                }
                let worst = want.iter().zip(&alone).map(|(w, g)| (w - g).abs()).fold(0f32, f32::max);
                let scale = want.iter().map(|w| w.abs()).fold(0f32, f32::max);
                assert!(worst <= 1e-5 * scale, "off by {worst} of {scale}");
            }
        }
        if i < 2 {
            // A long batch's experts (IQ4_NL, and Q8_0 for the 8-bit file): the matrix as the
            // second of an expert's (PART 1), the positions as pairs in another order and some
            // twice, in a full column and a short one: every pair gets its position's row, to the bit.
            let experts_many: fn() -> String = if i == 0 { experts_many } else { experts_many_q8 };
            let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
            let pairs: Vec<u32> = (0..count as u32).rev().chain([3, 3, 7]).collect();
            let columns: Vec<u32> = pairs.chunks(TB).enumerate().flat_map(|(c, group)| [0, (c * TB) as u32, group.len() as u32, 0]).collect();
            let constants = [&constants[..], &[("PART", 1.0), ("MATRIX", (weights.len() / 4) as f64)][..]].concat();
            let (two, y) = (gpu.weights(&[vec![0xa5; weights.len()], weights.clone()].concat()), gpu.storage((rows * pairs.len()) as u64 * 4));
            let buffers = [&gpu.weights(&words(&columns)), &two, &xb, &y, &gpu.weights(&words(&pairs))];
            let got = once(&gpu, &gpu.kernel(&experts_many(), &constants), &buffers, (columns.len() as u32 / 4, many_tiles(rows, p) as u32, 1), &y, rows * pairs.len());
            for (pair, &t) in pairs.iter().enumerate() {
                let want = &all[t as usize * rows..][..rows];
                assert!(got[pair * rows..][..rows].iter().map(|v| v.to_bits()).eq(want.iter().map(|v| v.to_bits())), "an expert's pair {pair}, of position {t}");
            }
        }
    }
    // A matrix's first 200 rows in IQ4_NL and the rest in Q8_0, each a product of its own into
    // one row of 311 from element 5 on (`into`): a batch's kernel and a step's give each
    // part's rows, in their places and nothing beside them, the bits of the whole matrix's
    // product in that format. (The cut is a multiple of both periods, so each row's walk
    // starts where it does in the whole; at another cut the sums' order differs.)
    let (cut, row, at) = (200, rows + 10, 5);
    let parts: [(fn(usize, usize) -> String, &[u8], usize, usize, usize, usize); 2] = [(iq4, &iq4_stored, 16, 0, cut, period(cols / 8)), (q8, &q8_stored, 32, cut, rows - cut, period(cols / 4))];
    let (xb, pp) = (gpu.weights(bytes(&x)), uniform(&gpu, 0, count));
    for (source, stored, body, from, part, p) in parts {
        let constants = |rows: usize| [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", p as f64)];
        let groups = |rows: usize| (count.div_ceil(TB) as u32, 256, tiles(rows, p).div_ceil(256) as u32);
        let per = cols / 32 * (2 + body); // a row's bytes
        let (whole, y) = (gpu.weights(&split(stored, body)), gpu.storage((rows * count) as u64 * 4));
        let want = once(&gpu, &gpu.kernel(&source(RB, TB), &constants(rows)), &[&pp, &whole, &xb, &y], groups(rows), &y, rows * count);
        let (w, y, y1) = (gpu.weights(&split(&stored[from * per..][..part * per], body)), gpu.storage((row * count) as u64 * 4), gpu.storage(row as u64 * 4));
        let batch = once(&gpu, &gpu.kernel(&into(source(RB, TB), row, at), &constants(part)), &[&pp, &w, &xb, &y], groups(part), &y, row * count);
        let step = once(&gpu, &gpu.kernel(&into(source(1, 1), row, at), &constants(part)[..2]), &[&uniform(&gpu, 0, 1), &w, &xb, &y1], (1, 256, part.div_ceil(256) as u32), &y1, row);
        for (t, got) in batch.chunks_exact(row).chain([&step[..]]).enumerate() {
            let want = &want[t % count * rows + from..][..part];
            assert!(got[at..][..part].iter().map(|v| v.to_bits()).eq(want.iter().map(|v| v.to_bits())), "rows {from} to {} into a row of {row}, position {t}", from + part);
            assert!(want.iter().any(|&v| v != 0.0) && got[..at].iter().chain(&got[at + part..]).all(|v| v.to_bits() == 0), "written beside its rows, position {t}");
        }
    }
    // Weights that are bf16 values, kept as f32 and as bf16: the same bits from either.
    let exact: Vec<f32> = numbers(rows * cols, 4).iter().map(|v| f32::from_bits(v.to_bits() & 0xffff_0000)).collect();
    let halves: Vec<u8> = exact.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
    let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64)];
    let (xb, y, groups) = (gpu.weights(bytes(&x[..cols])), gpu.storage(rows as u64 * 4), (1, 256, rows.div_ceil(256) as u32));
    let as_f32 = once(&gpu, &gpu.kernel(&f32s(1, 1), &constants), &[&uniform(&gpu, 0, 1), &gpu.weights(bytes(&exact)), &xb, &y], groups, &y, rows);
    let as_bf16 = once(&gpu, &gpu.kernel(&bf16s(1, 1), &constants), &[&uniform(&gpu, 0, 1), &gpu.weights(&halves), &xb, &y], groups, &y, rows);
    assert!(as_f32.iter().any(|&v| v != 0.0) && as_f32.iter().map(|v| v.to_bits()).eq(as_bf16.iter().map(|v| v.to_bits())), "bf16 weights against the same kept as f32");
}

/// The delta rule over two positions in one run, and in two runs of one, against the same
/// steps on the CPU in f64.
#[test]
fn delta_rule_as_written_down() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (keys, values, dk, eps) = (16, 48, 128, 1e-6);
    let (channels, row) = ((2 * keys + values) * dk, (2 * keys + 2 * values) * dk + 2 * values);
    let scale = 1.0 / (dk as f64).sqrt();
    let kernel = gpu.kernel(&delta(), &[("KEYS", keys as f64), ("VALUES", values as f64), ("EPS", eps), ("SCALE", scale as f32 as f64), ("ROW", row as f64)]);
    let a_neg: Vec<f32> = numbers(values, 4).iter().map(|v| -(v + 1.5)).collect();
    let dt = numbers(values, 5);
    let gamma: Vec<f32> = numbers(dk, 6).iter().map(|v| 1.0 + v / 4.0).collect();
    let (ab, dtb, gb) = (gpu.weights(bytes(&a_neg)), gpu.weights(bytes(&dt)), gpu.weights(bytes(&gamma)));
    let u: Vec<f32> = (0..2).flat_map(|t| numbers(channels, 10 + t)).collect();
    let mut p: Vec<f32> = (0..2).flat_map(|t| numbers(row, 20 + t)).collect();
    for t in 0..2 {
        p[t * row + (2 * keys + 2 * values) * dk + values..][..values].iter_mut().for_each(|a| *a *= 4.0); // a spans the softplus's range
    }
    let out = gpu.storage((2 * values * dk * 4) as u64);
    // Both positions in one run.
    let state = gpu.storage((values * dk * dk * 4) as u64);
    let (ub, pb) = (gpu.weights(bytes(&u)), gpu.weights(bytes(&p)));
    let both = once(&gpu, &kernel, &[&uniform(&gpu, 0, 2), &ub, &pb, &ab, &dtb, &gb, &state, &out], (values as u32, 1, 1), &out, 2 * values * dk);
    // One position at a time.
    let state = gpu.storage((values * dk * dk * 4) as u64);
    let mut each = vec![];
    for t in 0..2 {
        let (ub, pb) = (gpu.weights(bytes(&u[t * channels..][..channels])), gpu.weights(bytes(&p[t * row..][..row])));
        each.extend(once(&gpu, &kernel, &[&uniform(&gpu, t, 1), &ub, &pb, &ab, &dtb, &gb, &state, &out], (values as u32, 1, 1), &out, values * dk));
    }
    assert_eq!(both.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), each.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "a run of two against two of one");
    // The ring (RING), three copies of the state: a run of two from copy 1 gives the same
    // numbers, and taken back to its first position (`ring` says which copy holds the
    // state after it), the second position run again from there gives its own again.
    let constants = [("KEYS", keys as f64), ("VALUES", values as f64), ("EPS", eps), ("SCALE", scale as f32 as f64), ("ROW", row as f64), ("COPIES", 3.0)];
    let (ringed, state) = (gpu.kernel(&delta(), &constants), gpu.storage((3 * values * dk * dk * 4) as u64));
    let from = |at: usize, count: usize, slot: usize| {
        let b = uniform(&gpu, at, count);
        gpu.queue.write_buffer(&b, 0, &run(at, count, 0, slot));
        b
    };
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let two = once(&gpu, &ringed, &[&from(0, 2, 1), &ub, &pb, &ab, &dtb, &gb, &state, &out], (values as u32, 1, 1), &out, 2 * values * dk);
    assert_eq!(bits(&two), bits(&both), "a run of two through the ring");
    let (ub, pb) = (gpu.weights(bytes(&u[channels..])), gpu.weights(bytes(&p[row..])));
    let again = once(&gpu, &ringed, &[&from(1, 1, ring(1, 2, 1, 3)), &ub, &pb, &ab, &dtb, &gb, &state, &out], (values as u32, 1, 1), &out, values * dk);
    assert_eq!(bits(&again), bits(&both[values * dk..]), "the second position again, from the state the ring kept after the first");
    assert_eq!([ring(1, 2, 1, 3), ring(1, 2, 2, 3), ring(0, 5, 5, 1), ring(2, 9, 9, 4), ring(2, 9, 7, 4), ring(0, 4, 1, 4)], [5, 3, 0, 5, 7, 4], "the copy a run leaves its state in, and the other of the delta rule's two");
    let mut s = vec![0f64; values * dk * dk]; // [head][row][column]
    let mut worst = 0f64;
    for t in 0..2 {
        let (u, p) = (&u[t * channels..][..channels], &p[t * row..][..row]);
        for j in 0..values {
            let i = j % keys;
            let unit = |v: &[f32]| {
                let norm = (v.iter().map(|&x| x as f64 * x as f64).sum::<f64>() + eps).sqrt();
                v.iter().map(|&x| x as f64 / norm).collect::<Vec<f64>>()
            };
            let (q, k) = (unit(&u[i * dk..][..dk]), unit(&u[(keys + i) * dk..][..dk]));
            let v = &u[(2 * keys + j) * dk..][..dk];
            let gates = (2 * keys + 2 * values) * dk;
            let beta = 1.0 / (1.0 + (-(p[gates + j] as f64)).exp());
            let x = p[gates + values + j] as f64 + dt[j] as f64;
            let decay = (a_neg[j] as f64 * (1.0 + x.exp()).ln()).exp();
            let sj = &mut s[j * dk * dk..][..dk * dk];
            sj.iter_mut().for_each(|v| *v *= decay);
            let delta: Vec<f64> = (0..dk).map(|c| (v[c] as f64 - (0..dk).map(|r| sj[r * dk + c] * k[r]).sum::<f64>()) * beta).collect();
            (0..dk * dk).for_each(|e| sj[e] += k[e / dk] * delta[e % dk]);
            let o: Vec<f64> = (0..dk).map(|c| (0..dk).map(|r| sj[r * dk + c] * q[r]).sum::<f64>() * scale).collect();
            let rms = (o.iter().map(|v| v * v).sum::<f64>() / dk as f64 + eps).sqrt();
            for c in 0..dk {
                let z = p[(2 * keys + values) * dk + j * dk + c] as f64;
                let want = o[c] / rms * gamma[c] as f64 / (1.0 + (-z).exp());
                worst = worst.max((want - both[(t * values + j) * dk + c] as f64).abs());
            }
        }
    }
    assert!(worst < 1e-5, "off by {worst}");
}

/// The delta rule of a run of 75 positions by chunks (delta_chunk.rs), from a state that is not
/// zero, in a ring of three copies: its outputs and the copies of the state after its last three
/// positions against the same steps on the CPU in f64, as close as `delta_runs'` on the same run;
/// and the same bits run again.
#[test]
fn delta_rule_by_chunks_as_written_down() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (keys, values, dk, eps, count, copies, slot) = (16usize, 32usize, 128usize, 1e-6, 75usize, 3usize, 1usize);
    let (channels, row) = ((2 * keys + values) * dk, (2 * keys + 2 * values) * dk + 2 * values);
    let scale = 1.0 / (dk as f64).sqrt();
    let constants = [("KEYS", keys as f64), ("VALUES", values as f64), ("EPS", eps), ("SCALE", scale as f32 as f64), ("ROW", row as f64), ("COPIES", copies as f64), ("SLOT_OF", 1.0)];
    let [prep, walk, norm, runs] = [delta_chunk_prep(), delta_chunk_walk(), delta_chunk_norm(), delta_runs()].map(|source| gpu.kernel(&source, &constants));
    let a_neg: Vec<f32> = numbers(values, 4).iter().map(|v| -(v + 1.5)).collect();
    let dt = numbers(values, 5);
    let gamma: Vec<f32> = numbers(dk, 6).iter().map(|v| 1.0 + v / 4.0).collect();
    let (ab, dtb, gb) = (gpu.weights(bytes(&a_neg)), gpu.weights(bytes(&dt)), gpu.weights(bytes(&gamma)));
    let u: Vec<f32> = (0..count).flat_map(|t| numbers(channels, 10 + t as u64)).collect();
    let mut p: Vec<f32> = (0..count).flat_map(|t| numbers(row, 200 + t as u64)).collect();
    for t in 0..count {
        p[t * row + (2 * keys + 2 * values) * dk + values..][..values].iter_mut().for_each(|a| *a *= 4.0); // a spans the softplus's range
    }
    let start: Vec<f32> = numbers(values * dk * dk, 7).iter().map(|v| v / 4.0).collect();
    let mut states = vec![0f32; copies * values * dk * dk];
    states[slot * values * dk * dk..][..values * dk * dk].copy_from_slice(&start);
    let params = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &run(0, count, 0, slot));
    let read = |buffer: &Buffer, len: usize| {
        let mut got = vec![0f32; len];
        gpu.finish(gpu.device.create_command_encoder(&Default::default()), buffer, &gpu.staging(len as u64 * 4), &mut got);
        got
    };
    // The chunked kernels on fresh copies of everything (they write over u and p), then delta_runs.
    let chunked = || {
        let (ub, pb, sb, out) = (gpu.weights(bytes(&u)), gpu.weights(bytes(&p)), gpu.weights(bytes(&states)), gpu.storage((count * values * dk * 4) as u64));
        let binds = [gpu.bind(&prep, &[&params, &ub, &pb, &ab, &dtb]), gpu.bind(&walk, &[&params, &ub, &pb, &sb, &out]), gpu.bind(&norm, &[&pb, &gb, &out])];
        let grids = [(values as u32, (count.div_ceil(DELTA_CHUNK) + copies - 1) as u32), ((values * dk / DELTA_BLOCK) as u32, 1), (values as u32, count as u32)];
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for ((kernel, bind), (x, y)) in [&prep, &walk, &norm].into_iter().zip(&binds).zip(grids) {
                pass.set_pipeline(kernel);
                pass.set_bind_group(0, bind, &[]);
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        gpu.queue.submit([enc.finish()]);
        (read(&out, count * values * dk), read(&sb, copies * values * dk * dk))
    };
    let (out, kept) = chunked();
    let again = chunked();
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert!(bits(&again.0) == bits(&out) && bits(&again.1) == bits(&kept), "the chunks run again gave other bits");
    let (ub, pb, sb, ob) = (gpu.weights(bytes(&u)), gpu.weights(bytes(&p)), gpu.weights(bytes(&states)), gpu.storage((count * values * dk * 4) as u64));
    let walked = once(&gpu, &runs, &[&params, &ub, &pb, &ab, &dtb, &gb, &sb, &ob], (values as u32, 1, 1), &ob, count * values * dk);
    let walked_kept = read(&sb, copies * values * dk * dk);
    // The steps in f64, keeping the state after each of the last three positions.
    let mut s: Vec<f64> = start.iter().map(|&v| v as f64).collect(); // [head][row][column]
    let (mut want, mut want_kept) = (vec![0f64; count * values * dk], vec![vec![]; copies]);
    for t in 0..count {
        let (u, p) = (&u[t * channels..][..channels], &p[t * row..][..row]);
        for j in 0..values {
            let i = j % keys;
            let unit = |v: &[f32]| {
                let norm = (v.iter().map(|&x| x as f64 * x as f64).sum::<f64>() + eps).sqrt();
                v.iter().map(|&x| x as f64 / norm).collect::<Vec<f64>>()
            };
            let (q, k) = (unit(&u[i * dk..][..dk]), unit(&u[(keys + i) * dk..][..dk]));
            let v = &u[(2 * keys + j) * dk..][..dk];
            let gates = (2 * keys + 2 * values) * dk;
            let beta = 1.0 / (1.0 + (-(p[gates + j] as f64)).exp());
            let x = p[gates + values + j] as f64 + dt[j] as f64;
            let decay = (a_neg[j] as f64 * (1.0 + x.exp()).ln()).exp();
            let sj = &mut s[j * dk * dk..][..dk * dk];
            sj.iter_mut().for_each(|v| *v *= decay);
            let delta: Vec<f64> = (0..dk).map(|c| (v[c] as f64 - (0..dk).map(|r| sj[r * dk + c] * k[r]).sum::<f64>()) * beta).collect();
            (0..dk * dk).for_each(|e| sj[e] += k[e / dk] * delta[e % dk]);
            let o: Vec<f64> = (0..dk).map(|c| (0..dk).map(|r| sj[r * dk + c] * q[r]).sum::<f64>() * scale).collect();
            let rms = (o.iter().map(|v| v * v).sum::<f64>() / dk as f64 + eps).sqrt();
            for c in 0..dk {
                let z = p[(2 * keys + values) * dk + j * dk + c] as f64;
                want[(t * values + j) * dk + c] = o[c] / rms * gamma[c] as f64 / (1.0 + (-z).exp());
            }
        }
        let first = count - (copies - 1); // RING's ring_first
        if t + 1 >= first {
            want_kept[(slot + t + 1 - first) % copies] = s.clone();
        }
    }
    let worst = |got: &[f32], want: &[f64]| got.iter().zip(want).map(|(&g, &w)| (g as f64 - w).abs()).fold(0f64, f64::max);
    let (by_chunks, by_runs) = (worst(&out, &want), worst(&walked, &want));
    let state_off = |got: &[f32]| (0..copies).map(|c| worst(&got[c * values * dk * dk..][..values * dk * dk], &want_kept[c])).fold(0f64, f64::max);
    let (chunks_state, runs_state) = (state_off(&kept), state_off(&walked_kept));
    println!("outputs off by {by_chunks:.3e} by chunks, {by_runs:.3e} by delta_runs; the kept states by {chunks_state:.3e} and {runs_state:.3e}");
    assert!(by_chunks < 1e-5 && chunks_state < 1e-6, "the chunks off by {by_chunks} in the outputs, {chunks_state} in the kept states");
}

/// The ten best of 512, of equal logits the lower number first, and their softmax; those
/// VRAM holds (here every third expert) also in `routed`, in the same order; the ten wanted.
/// Then with only the even experts held: the ten best of those, and still the same wanted.
/// Each at the second position of a run of two.
#[test]
fn picks_the_ten_best() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let mut logits: Vec<f32> = (0..513).map(|e| ((e * 37) % 512) as f32 / 64.0).collect(); // every value once
    logits[100] = logits[(0..512).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap()]; // a tie for the best
    let mut order: Vec<usize> = (0..512).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let two: Vec<f32> = numbers(513, 9).into_iter().chain(logits.iter().copied()).collect();
    let slots: Vec<u32> = (0..512u32).map(|e| if e % 3 == 0 { 1000 + e } else { u32::MAX }).collect();
    let kernel = gpu.kernel(&pick(), &[("EXPERTS", 512.0), ("USED", 10.0), ("SIZE", 512.0)]);
    let (lb, out, sb, routed) = (gpu.weights(bytes(&two)), gpu.storage(240), gpu.weights(&slots.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>()), gpu.storage(224));
    let (all, even) = ([u32::MAX; 16], [0x5555_5555u32; 16]);
    // The weights of the ten wanted, were they all held: 0.106 twice, then 0.104, 0.102, 0.101, 0.099 and less.
    let wanted: f32 = order[..10].iter().map(|&e| (logits[e] - logits[order[0]]).exp()).sum();
    let weight = |j: usize| (logits[order[j]] - logits[order[0]]).exp() / wanted;
    // (mask, rule's stand, rule's wait, rule's share): every expert held; the even ones, each rule, waiting for
    // none, for the 3 heaviest, or for those of the ten whose weight is at least 0.1 (the first five).
    for (mask, stand, wait, share) in [(all, 0, 0, 0.0), (even, 0, 0, 0.0), (even, 0, 3, 0.0), (even, 1, 0, 0.0), (even, 2, 0, 0.0), (even, 1, 3, 0.0), (even, 0, 10, 0.1), (even, 1, 10, 0.1)] {
        let mb = gpu.weights(&mask.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        let rb = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&rb, 0, &rule(stand, wait, share));
        let got = once(&gpu, &kernel, &[&lb, &out, &sb, &routed, &mb, &rb], (2, 1, 1), &out, 60);
        let got = &got[30..];
        let held = |e: usize| mask[e / 32] >> (e % 32) & 1 == 1 || order[..wait as usize].iter().position(|&o| o == e).is_some_and(|j| weight(j) >= share);
        let (picks, top, over): (Vec<usize>, usize, Vec<usize>) = match stand {
            0 => {
                let picks: Vec<usize> = order.iter().copied().filter(|&e| held(e)).take(10).collect();
                (picks.clone(), picks[0], picks)
            }
            1 => (order[..10].iter().copied().filter(|&e| held(e)).collect(), order[0], order[..10].iter().copied().filter(|&e| held(e)).collect()),
            _ => (order[..10].iter().copied().filter(|&e| held(e)).collect(), order[0], order[..10].to_vec()),
        };
        let case = format!("stand {stand}, wait {wait}, share {share}");
        let none = vec![u32::MAX as usize; 10 - picks.len()];
        assert_eq!(got[..10].iter().map(|v| v.to_bits() as usize).collect::<Vec<_>>(), [picks.clone(), none].concat(), "{case}");
        assert_eq!(got[20..].iter().map(|v| v.to_bits() as usize).collect::<Vec<_>>(), order[..10], "wanted, {case}");
        let sum: f32 = over.iter().map(|&e| (logits[e] - logits[top]).exp()).sum();
        for j in 0..10 {
            let want = picks.get(j).map_or(0.0, |&e| (logits[e] - logits[top]).exp() / sum);
            assert!((got[10 + j] - want).abs() < 1e-6, "weight {j}, {case}");
        }
        let mut back = vec![0f32; 56];
        gpu.finish(gpu.device.create_command_encoder(&Default::default()), &routed, &gpu.staging(224), &mut back);
        let back = &back[28..];
        let in_vram: Vec<usize> = picks.iter().copied().filter(|e| e % 3 == 0).collect();
        assert_eq!(back[0].to_bits() as usize, in_vram.len(), "{case}");
        for (j, &e) in in_vram.iter().enumerate() {
            assert_eq!(back[4 + j].to_bits(), 1000 + e as u32);
            assert_eq!(back[16 + j], got[10 + picks.iter().position(|&o| o == e).unwrap()]);
        }
    }
}

/// BEST against sampling.rs `most_likely` on rows of Qwen4-35B-A3B's vocabulary, all four in one
/// dispatch: a row of numbers, a row whose greatest is at three places (the last is taken), a row
/// all below zero with the negative float nearest zero and an infinity among them, and a row whose
/// greatest is its last logit.
#[test]
fn best_is_the_most_likely() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (n, rows) = (248_320usize, 4usize);
    let (source, parts) = best();
    let kernels = [1.0, 0.0].map(|first| gpu.kernel(&source, &[("N", n as f64), ("FIRST", first)]));
    let mut logits = numbers(rows * n, 9);
    for at in [n + 5, n + 1_000, n + 200_000] {
        logits[at] = 3.0;
    }
    for l in &mut logits[2 * n..3 * n] {
        *l -= 2.0;
    }
    (logits[2 * n + 7], logits[2 * n + 8], logits[2 * n + 9]) = (f32::NEG_INFINITY, -1e-45, -0.5);
    logits[4 * n - 1] = 2.0;
    let (buffer, part, best) = (gpu.weights(bytes(&logits)), gpu.storage((rows * parts) as u64 * 8), gpu.storage(rows as u64 * 8));
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        for (kernel, groups) in kernels.iter().zip([parts as u32, 1]) {
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, &gpu.bind(kernel, &[&buffer, &part, &best]), &[]);
            pass.dispatch_workgroups(groups, rows as u32, 1);
        }
    }
    let mut got = vec![0f32; 2 * rows];
    gpu.finish(enc, &best, &gpu.staging(rows as u64 * 8), &mut got);
    for row in 0..rows {
        assert_eq!(got[2 * row].to_bits(), crate::sampling::most_likely(&logits[row * n..][..n]).0, "row {row}");
    }
}

/// HEAD_NEXT between two draft steps of a chain (qwen4/draft.rs `Chain`): the next step's token's
/// row of the head's embedding as cpu.rs decodes it, to the bit, in Q4_0 and Q8_0, among the fp16
/// scales subnormal ones, zeros of either sign and negative ones; the step's ten into its slot, its
/// flag, the next step's Pos and fan, and its workgroups, where the confidence keeps to the floor;
/// and where it then falls below, no workgroups and the embedding left as it was.
#[test]
fn head_next_decodes_rows_as_the_cpu() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (d, places, place) = (2048usize, 5usize, 3usize);
    let words = |got: &[f32]| got.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    let read = |buffer: &Buffer, len: usize| {
        let mut got = vec![0f32; len];
        gpu.finish(gpu.device.create_command_encoder(&Default::default()), buffer, &gpu.staging(len as u64 * 4), &mut got);
        words(&got)
    };
    let of = |v: &[u32]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>();
    for q8 in [false, true] {
        let size = if q8 { 34 } else { 18 };
        let row = d / 32 * size;
        let mut table: Vec<u8> = numbers(places * row, 11).iter().map(|v| ((v + 1.0) * 127.9) as u8).collect();
        let special = [0x0001u16, 0x03ff, 0x8000, 0x0000, 0x8001, 0x3c00, 0xbc00, 0x0400];
        for b in 0..places * d / 32 {
            let h = u16::from_le_bytes([table[b * size], table[b * size + 1]]);
            let h = if b % 3 == 0 { special[b / 3 % special.len()] } else if h >> 10 & 31 == 31 { h & !0x4000 } else { h };
            table[b * size..][..2].copy_from_slice(&h.to_le_bytes());
        }
        let kernel = gpu.kernel(&head_next(), &[("D", d as f64), ("Q8", q8 as u8 as f64), ("MARGIN", 0.999)]);
        let mut top = vec![place as u32, 1, 0, 2, 4, 6, 7, 8, 9, 10];
        top.extend([2.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0].map(f32::to_bits));
        let mut chain = vec![0u32; CHAIN_WORDS];
        (chain[0], chain[1], chain[2], chain[3]) = (100, 3, 0.4f32.to_bits(), 0.4f32.to_bits());
        let calls: Vec<u32> = (1..=12).collect();
        let [top_b, table_b, chain_b, calls_b] = [of(&top), table.clone(), of(&chain), of(&calls)].map(|v| gpu.weights(&v));
        let [state, e, args, run, fan, halt] = [16, d * 4, 48, 16, 16, 4].map(|n| gpu.storage(n as u64));
        let bind = gpu.bind(&kernel, &[&top_b, &table_b, &chain_b, &state, &e, &args, &calls_b, &run, &fan, &halt]);
        let next = |gpu: &Gpu| {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&kernel);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            gpu.queue.submit([enc.finish()]);
        };
        // The step's probability among its ten, 1 / (1 + e^-1 + 8 e^-2) = 0.408, at the floor of 0.4.
        next(&gpu);
        let want = if q8 { crate::cpu::q8_row(&table[place * row..][..row]) } else { crate::cpu::q4_row(&table[place * row..][..row]) };
        assert_eq!(read(&e, d), words(&want), "the row decoded, q8 {q8}");
        let got = read(&chain_b, CHAIN_WORDS);
        assert_eq!(&got[CHAIN_HEADER..][..20], &top[..], "the step's ten in its slot");
        assert_eq!(got[CHAIN_FLAGS + 2], 1, "the next step goes");
        assert_eq!(read(&args, 12), calls, "the next step's workgroups");
        assert_eq!((read(&run, 4), read(&fan, 4)), (vec![101, 1, 0, 0], vec![101, 4, 0, 0]));
        // Its confidence after a second step as sure, 0.166, below the floor: nothing more runs.
        next(&gpu);
        assert_eq!(read(&chain_b, CHAIN_WORDS)[CHAIN_FLAGS + 3], 0, "the step after does not go");
        assert_eq!(read(&args, 12), vec![0; 12], "no workgroups");
        assert_eq!(read(&e, d), words(&want), "the row left as it was");
    }
}

/// TOP10's ten are `head_top`'s on the CPU (largest first, of equal ones the first) over the
/// head's list of 65,569 tokens, the whole vocabulary and a short list: logits of few values
/// (many ties), zeros of both signs, infinities.
#[test]
fn top10_is_the_cpus() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (source, parts) = top10();
    for (round, n) in [65_569usize, 248_320, 20_011].into_iter().enumerate() {
        let kernels = [1.0, 0.0].map(|first| gpu.kernel(&source, &[("N", n as f64), ("FIRST", first)]));
        let mut logits: Vec<f32> = numbers(n, 11 + round as u64).iter().map(|x| (x * 40.0).round() * 0.25).collect();
        let specials = [f32::INFINITY, 1e30, 9.75, 9.75, -0.0, 0.0, 9.75];
        for (k, &special) in specials.iter().enumerate().take(2 + 2 * round) {
            logits[(k * 7_919 + 13) % n] = special;
        }
        let (buffer, part, top) = (gpu.weights(bytes(&logits)), gpu.storage((parts * 20) as u64 * 4), gpu.storage(80));
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (kernel, groups) in kernels.iter().zip([parts as u32, 1]) {
                pass.set_pipeline(kernel);
                pass.set_bind_group(0, &gpu.bind(kernel, &[&buffer, &part, &top]), &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
        let mut got = vec![0f32; 20];
        gpu.finish(enc, &top, &gpu.staging(80), &mut got);
        let mut cpu = [(f32::MIN, 0usize); 10];
        for (i, &l) in logits.iter().enumerate() {
            if l > cpu[9].0 {
                let at = cpu.iter().position(|&(best, _)| l > best).unwrap();
                cpu[at..].rotate_right(1);
                cpu[at] = (l, i);
            }
        }
        for k in 0..10 {
            assert_eq!((got[k].to_bits(), got[10 + k].to_bits()), (cpu[k].1 as u32, cpu[k].0.to_bits()), "n {n}, the {k}-th");
        }
    }
}

/// TOP10 over a list that grows (`top10_live`): the ten are the CPU's over the list's own logits, whatever stands in
/// the rows past its length (here the largest values of all), at two lengths of one kernel.
#[test]
fn top10_live_is_the_cpus_over_the_list() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (source, parts) = top10_live();
    let n = 24_609usize;
    let kernels = [1.0, 0.0].map(|first| gpu.kernel(&source, &[("N", n as f64), ("FIRST", first)]));
    let (part, top) = (gpu.storage((parts * 20 + 1) as u64 * 4), gpu.storage(80));
    for (round, live) in [16_417usize, 20_003, n].into_iter().enumerate() {
        let mut logits: Vec<f32> = numbers(n, 23 + round as u64).iter().map(|x| (x * 40.0).round() * 0.25).collect();
        logits[live..].iter_mut().for_each(|l| *l = 1e30);
        logits[live - 1] = 11.5; // the list's last token, among its ten
        gpu.queue.write_buffer(&part, (parts * 80) as u64, &(live as u32).to_le_bytes());
        let buffer = gpu.weights(bytes(&logits));
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (kernel, groups) in kernels.iter().zip([parts as u32, 1]) {
                pass.set_pipeline(kernel);
                pass.set_bind_group(0, &gpu.bind(kernel, &[&buffer, &part, &top]), &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
        let mut got = vec![0f32; 20];
        gpu.finish(enc, &top, &gpu.staging(80), &mut got);
        let mut cpu = [(f32::MIN, 0usize); 10];
        for (i, &l) in logits[..live].iter().enumerate() {
            if l > cpu[9].0 {
                let at = cpu.iter().position(|&(best, _)| l > best).unwrap();
                cpu[at..].rotate_right(1);
                cpu[at] = (l, i);
            }
        }
        for k in 0..10 {
            assert_eq!((got[k].to_bits(), got[10 + k].to_bits()), (cpu[k].1 as u32, cpu[k].0.to_bits()), "a list of {live}, the {k}-th");
        }
    }
}

/// A short piece's gate, up and activation by expert (`experts_in_by_expert`) against the step's by
/// position (`experts_in`, `experts_in_q8`), at Qwen4-35B-A3B's shapes (2,048 by 512), 8 picks of
/// 12 experts at 6 positions, IQ4_NL and Q8_0: every activation the same bits.
#[test]
fn experts_in_by_expert_gives_a_steps_activations() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (d, ff, count, used, n_experts) = (2048usize, 512usize, 6usize, 8usize, 12usize);
    let x: Vec<f32> = numbers(count * d, 31);
    let picks: Vec<Vec<u32>> = (0..count as u32).map(|t| (0..used as u32).map(|j| (t * 5 + j * 7) % n_experts as u32).collect()).collect();
    let weights: Vec<Vec<f32>> = (0..count).map(|t| (0..used).map(|j| 1.0 / (2.0 + j as f32 + t as f32 * 0.37)).collect()).collect();
    for eight in [false, true] {
        let (body, per_block) = if eight { (8usize, 34usize) } else { (4, 18) };
        let blocks = ff * d / 32; // of a matrix
        let matrix = blocks * per_block / 4; // its words
        let mut layer = vec![0u32; 3 * n_experts * matrix];
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for m in 0..3 * n_experts {
            let at = m * matrix;
            for w in &mut layer[at..at + blocks * body] {
                *w = next() as u32;
            }
            for w in &mut layer[at + blocks * body..at + matrix] {
                let half = |v: u64| (0x2000 + (v % 0x400)) as u32; // fp16 scales near 0.008
                *w = half(next()) | half(next()) << 16;
            }
        }
        let constants = [("COLS", d as f64), ("FF", ff as f64)];
        let layer: Vec<u8> = layer.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (w, xin) = (gpu.weights(&layer), gpu.weights(bytes(&x)));
        let routed: Vec<u8> = (0..count).flat_map(|t| crate::kernels::routed(&picks[t], &weights[t])).collect();
        let act = gpu.storage((count * 12 * ff * 4) as u64);
        let by_position = once(&gpu, &gpu.kernel(&if eight { experts_in_q8() } else { experts_in() }, &constants), &[&gpu.weights(&routed), &w, &xin, &act], ((ff / crate::kernels::NL_ROWS) as u32, used as u32, count as u32), &act, count * 12 * ff);
        let mut pairs: Vec<(u32, usize, usize)> = (0..count).flat_map(|t| (0..used).map(move |j| (t, j))).map(|(t, j)| (picks[t][j], t, j)).collect();
        pairs.sort_by_key(|p| p.0);
        let mut columns: Vec<u32> = vec![];
        let mut first = 0;
        for group in pairs.chunk_by(|a, b| a.0 == b.0) {
            for start in (0..group.len()).step_by(3) {
                columns.extend([group[0].0, (first + start) as u32, (group.len() - start).min(3) as u32, 0]);
            }
            first += group.len();
        }
        let xrow: Vec<u32> = pairs.iter().map(|&(_, t, j)| (16 * t + j) as u32).collect();
        let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let act2 = gpu.storage((count * 12 * ff * 4) as u64);
        let by_expert = once(&gpu, &gpu.kernel(&experts_in_by_expert(eight), &constants), &[&gpu.weights(&words(&columns)), &w, &xin, &act2, &gpu.weights(&words(&xrow))], ((ff / crate::kernels::NL_ROWS) as u32, (columns.len() / 4) as u32, 1), &act2, count * 12 * ff);
        for t in 0..count {
            let at = t * 12 * ff..(t * 12 + used) * ff;
            assert!(by_position[at.clone()].iter().any(|&v| v != 0.0 && v.is_finite()), "{eight}: position {t}'s activations");
            let differ = by_position[at.clone()].iter().zip(&by_expert[at]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(differ, 0, "{}: position {t}, {differ} of {} activations differ by expert", if eight { "Q8_0" } else { "IQ4_NL" }, used * ff);
        }
    }
}

/// The kernels with their shape as a parameter (shaped.rs) give the words of the kernels they stand in for: the products
/// over Q8_0 and Q4_0 and the shared expert's activation with its down product, for runs of 1, 3 and 8 positions.
#[test]
fn shaped_products_give_the_same() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let (rows, cols) = (301usize, 640usize);
    let blocks = rows * cols / 32;
    let mut packed = [vec![], vec![]]; // Q8_0, Q4_0
    for (stored, body) in packed.iter_mut().zip([32usize, 16]) {
        let mut raw = vec![];
        for (b, codes) in numbers(blocks * body, 5).chunks_exact(body).enumerate() {
            raw.extend((0x2C00u16 + (b % 1000) as u16).to_le_bytes());
            raw.extend(codes.iter().map(|&v| (v * 127.0) as i8 as u8));
        }
        *stored = vec![0; raw.len()];
        crate::kernels::split(&raw, stored, 2, body);
    }
    for count in [1usize, 3, 8] {
        let (pos, x, gu) = (uniform(&gpu, 0, count), gpu.weights(bytes(&numbers(cols * count, 6))), gpu.weights(bytes(&numbers(2 * cols * count, 7))));
        for (is_q8, weights) in [(true, &packed[0]), (false, &packed[1])] {
            let period = period(cols / if is_q8 { 4 } else { 8 });
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
            let (w, y, act) = (gpu.weights(weights), gpu.storage((count * rows * 4) as u64), gpu.storage((count * cols * 4) as u64));
            let step = gpu.kernel(&if is_q8 { q8(1, 1) } else { q4(1, 1) }, &constants[..2]);
            let run = |kernel: &wgpu::ComputePipeline, x: &Buffer, grid: (u32, u32, u32)| once(&gpu, kernel, &[&pos, &w, x, &y], grid, &y, count * rows);
            let all = (count as u32, 256, rows.div_ceil(256) as u32);
            let want = run(&step, &x, all);
            once(&gpu, &gpu.kernel(&swiglu(), &[("N", cols as f64)]), &[&gu, &act], (cols.div_ceil(64) as u32, count as u32, 1), &act, count * cols);
            let want_glu = run(&step, &act, all);
            assert!(want.iter().chain(&want_glu).all(|v| v.is_finite()) && want.iter().any(|&v| v != 0.0));
            for shape in ["1x1a2", "2x1a4", "1x4a1", "4x4a2", "2x8a3", "1x1a1/16", "2x4a2/16g128", "4x2a1/16g256"] {
                let tile: Tile = shape.parse().unwrap();
                assert_eq!(tile.to_string(), shape);
                let [t, y_, z] = tile.grid(rows, period);
                let grid = ((count as u32).div_ceil(t), y_, z);
                let product = gpu.kernel(&if is_q8 { q8_as(tile) } else { q4_as(tile) }, &constants);
                assert!(run(&product, &x, grid) == want, "{shape}, Q8_0 {is_q8}, {count} positions");
                assert!(run(&gpu.kernel(&glu_as(is_q8, tile), &constants), &gu, grid) == want_glu, "with the activation, {shape}, Q8_0 {is_q8}, {count} positions");
            }
        }
    }
    // bf16 rows: every row's walk starts at its first word.
    let weights = gpu.weights(&numbers(rows * cols, 8).iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<u8>>());
    let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64)];
    for count in [1usize, 3, 8] {
        let (pos, x, y) = (uniform(&gpu, 0, count), gpu.weights(bytes(&numbers(cols * count, 9))), gpu.storage((count * rows * 4) as u64));
        let run = |source: String, grid: (u32, u32, u32)| once(&gpu, &gpu.kernel(&source, &constants), &[&pos, &weights, &x, &y], grid, &y, count * rows);
        let want = run(bf16s(1, 1), (count as u32, 256, rows.div_ceil(256) as u32));
        for shape in ["1x1a2", "4x1a2", "2x4a1", "4x8a2", "1x1a2/16", "2x4a1/16g128"] {
            let tile: Tile = shape.parse().unwrap();
            let [t, y_, z] = tile.grid(rows, 1);
            assert!(run(bf16_as(tile), ((count as u32).div_ceil(t), y_, z)) == want, "{shape}, bf16, {count} positions");
        }
    }
    assert!("4x2".parse::<Tile>().is_err() && "0x1a1".parse::<Tile>().is_err() && "16x8a1".parse::<Tile>().is_err() && "8x4a1/16".parse::<Tile>().is_err());
}

/// The same of the write-backs, and of the attention's scores and sums, dense, sparse and across the edge of the indexer's
/// budget, with keys and values in 32 and in 16 bits.
#[test]
fn shaped_write_backs_and_attention_give_the_same() {
    let Some(gpu) = Gpu::of_a_test() else { return };
    let f = |v: usize| v as f64;
    for (d, experts, count) in [(2048usize, 256usize, 3usize), (2560, 512, 8)] {
        let rows = |width: usize, seed: u64| gpu.weights(bytes(&numbers(count * width, seed)));
        let (x0, n) = (numbers(count * 4 * d, 20), gpu.storage((count * 4 * d * 4) as u64));
        let (fsh, logits, vram, cpu, w, gamma) = (rows(d, 21), rows(experts + 1, 22), rows(d, 23), rows(d, 24), rows(4, 25), gpu.weights(bytes(&numbers(4 * d, 26))));
        for first in [0.0, 1.0, 2.0] {
            // 2: the write-back after the token mixer.
            let (was, four, mut constants) = match first == 2.0 {
                true => (after_mixer_at(d), after_mixer_four(d), vec![("D", f(d)), ("EPS", 1e-6)]),
                false => (after_moe_at(d), after_moe_four(d), vec![("D", f(d)), ("EPS", 1e-6)]),
            };
            if first < 2.0 {
                constants.extend([("FIRST", first), ("GATE", f(experts))]);
            }
            let left = |source: Option<String>| {
                let x = gpu.weights(bytes(&x0));
                let buffers: Vec<&Buffer> = if first == 2.0 { vec![&x, &cpu, &w, &gamma, &n] } else { vec![&x, &fsh, &logits, &vram, &cpu, &w, &gamma, &n] };
                let normed = once(&gpu, &gpu.kernel(&source.expect("its width"), &constants), &buffers, (4, count as u32, 1), &n, count * 4 * d);
                let mut written = vec![0f32; x0.len()];
                gpu.finish(gpu.device.create_command_encoder(&Default::default()), &x, &gpu.staging(x0.len() as u64 * 4), &mut written);
                (normed, written)
            };
            assert!(left(was) == left(four), "the write-back {first} at width {d}");
        }
    }
    let (heads, kv, blocks, count) = (16usize, 2usize, 8usize, 5usize);
    let most = 4 * blocks + 3;
    let constants = [("HEADS", f(heads)), ("KV", f(kv)), ("BUDGET", f(blocks))];
    for half in [false, true] {
        let form = |source: String| if half { kv16(source) } else { source };
        let width = if half { 2 } else { 4 };
        // (16-bit floats: any bits of an ordinary one.)
        let cached = |seed: u64| gpu.weights(&match half {
            false => bytes(&numbers(80 * kv * 256, seed)).to_vec(),
            true => numbers(80 * kv * 256, seed).iter().flat_map(|v| (((*v * 1000.0) as i16 as u16 & 0x83ff) | 0x3800).to_le_bytes()).collect(),
        });
        let (keys, values, q) = (cached(30), cached(31), gpu.weights(bytes(&numbers(count * heads * 256, 32))));
        assert_eq!(keys.size() as usize, 80 * kv * 256 * width);
        let chosen: Vec<u8> = (0..count).flat_map(|at| (0..blocks).map(move |b| (b + (b + at) % 3) as u32)).flat_map(|b| b.to_le_bytes()).collect();
        let chosen = gpu.weights(&chosen);
        for at in [3usize, 30, 60] {
            let pos = uniform(&gpu, at, count);
            let scored = |source: String, groups: usize| {
                let scores = gpu.storage((8 * heads * most * 4) as u64);
                let got = once(&gpu, &gpu.kernel(&form(source), &constants), &[&pos, &q, &keys, &chosen, &scores], (groups as u32, count as u32, kv as u32), &scores, count * heads * most);
                (scores, got)
            };
            let (scores, want) = scored(attend_scores(), attend_groups(heads, kv, blocks));
            for own in [1usize, 2, 4, 8] {
                assert!(scored(attend_scores_by(heads / kv, own), attend_scores_groups(heads / kv, blocks, own)).1 == want, "{own} heads a thread at {at}");
            }
            let summed = |source: String, groups: usize| {
                let (parts, sums) = (gpu.storage((8 * heads * 1024 * 4) as u64), gpu.storage((8 * heads * 4) as u64));
                let got = once(&gpu, &gpu.kernel(&form(source), &constants), &[&pos, &values, &chosen, &scores, &parts, &sums], (groups as u32, count as u32, 1), &parts, count * heads * 1024);
                let mut totals = vec![0f32; count * heads];
                gpu.finish(gpu.device.create_command_encoder(&Default::default()), &sums, &gpu.staging((count * heads * 4) as u64), &mut totals);
                (got, totals)
            };
            let want = summed(attend_class(blocks, 32), 4 * heads);
            assert!(want.0.iter().all(|v| v.is_finite()) && want.1.iter().all(|&v| v > 0.0));
            for (own, ahead) in [(1usize, 4usize), (2, 2), (4, 8)] {
                assert!(summed(attend_class_by(blocks, ahead, own), 4 * heads / own) == want, "{own} heads a workgroup, {ahead} values ahead, at {at}");
            }
            for ahead in [2usize, 8] {
                assert!(summed(attend_class_early(blocks, ahead), 4 * heads) == want, "{ahead} values asked for before the maximum, at {at}");
            }
        }
    }
}
