//! The delta rule of a layer in each of its forms on the GPU's clock, for the runs a written pass and a short piece have:
//!
//!   kbench deltat [ROUNDS] [FORM ...]    runs of 1 to 511 positions at Qwen4-35B-A3B's sizes (16 key heads, 32 value heads,
//!                                        two copies of the state): chunks (delta_chunks), pieces, runs, relay2, relay4,
//!                                        relay8 (delta_relay_hoisted), each2, each4, each8 (delta_relay_each), or a file of
//!                                        WGSL with delta's constants and bindings; with none given, chunks, runs and the
//!                                        relays. us a run, the median of ROUNDS, and whether every word of the output and
//!                                        of the state is the first form's.

use crate::model::{filled, Fill};
use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use keyhole_engine::search::bench::read_back;

const COUNTS: [usize; 10] = [1, 2, 3, 4, 5, 8, 16, 75, 150, 511];

pub fn run(rounds: usize, asked: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let (keys, values, dk) = (16usize, 32usize, 128usize);
    let channels = (2 * keys + values) * dk;
    let row = channels + values * dk + 2 * values;
    let copies = 2usize;
    let constants = [("KEYS", keys as f64), ("VALUES", values as f64), ("EPS", 1e-6), ("SCALE", (1.0 / (dk as f64).sqrt()) as f32 as f64), ("ROW", row as f64), ("COPIES", copies as f64), ("SLOT_OF", 1.0)];
    let most = COUNTS[COUNTS.len() - 1];
    let u = filled(&gpu, most * channels * 4, Fill::Floats(-1.0, 1.0), 901);
    let p = filled(&gpu, most * row * 4, Fill::Floats(-1.0, 1.0), 902);
    let a_neg = filled(&gpu, values * 4, Fill::Floats(-2.0, -0.1), 903);
    let dt = filled(&gpu, values * 4, Fill::Floats(-1.0, 1.0), 904);
    let gamma = filled(&gpu, dk * 4, Fill::Floats(0.5, 1.5), 905);
    let start = filled(&gpu, copies * values * dk * dk * 4, Fill::Floats(-0.1, 0.1), 906);
    let state = gpu.storage((copies * values * dk * dk * 4) as u64);
    let out = gpu.storage((most * values * dk * 4) as u64);
    let params: Vec<wgpu::Buffer> = COUNTS
        .iter()
        .map(|&count| {
            let b = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&b, 0, &k::run(0, count, 0, 0));
            b
        })
        .collect();
    let forms: Vec<String> = match asked.is_empty() {
        true => ["chunks", "runs", "each4", "relay2", "relay4", "relay8"].iter().map(|s| s.to_string()).collect(),
        false => asked.to_vec(),
    };
    let kernels: Vec<(wgpu::ComputePipeline, Vec<wgpu::BindGroup>)> = forms
        .iter()
        .map(|f| {
            let source = match f.as_str() {
                "chunks" => k::delta_chunks(),
                "pieces" => k::delta_pieces(),
                "runs" => k::delta_runs(),
                "relay2" => k::delta_relay_hoisted(2),
                "relay4" => k::delta_relay_hoisted(4),
                "relay8" => k::delta_relay_hoisted(8),
                "each2" => k::delta_relay_each(2),
                "each4" => k::delta_relay_each(4),
                "each8" => k::delta_relay_each(8),
                file => std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}")),
            };
            let kernel = gpu.kernel(&source, &constants);
            let binds = params.iter().map(|b| gpu.bind(&kernel, &[b, &u, &p, &a_neg, &dt, &gamma, &state, &out])).collect();
            (kernel, binds)
        })
        .collect();
    let groups = (values as u32, 1, 1);
    let bytes = (copies * values * dk * dk * 4) as u64;
    let begin = |enc: &mut wgpu::CommandEncoder| enc.copy_buffer_to_buffer(&start, 0, &state, 0, bytes);
    // Every word of the output and of the state against the first form's.
    let mut want: Vec<(Vec<u32>, Vec<u32>)> = vec![];
    let mut same = vec![true; forms.len()];
    for (f, (kernel, binds)) in kernels.iter().enumerate() {
        for (n, &count) in COUNTS.iter().enumerate() {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            begin(&mut enc);
            gpu.queue.submit([enc.finish()]);
            let got = read_back(&gpu, &[(kernel, &binds[n], groups)], &out, count * values * dk);
            let left = read_back(&gpu, &[], &state, copies * values * dk * dk);
            match f {
                0 => want.push((got, left)),
                _ => same[f] &= want[n].0 == got && want[n].1 == left,
            }
        }
    }
    let stamps = gpu.stamps(2 * COUNTS.len() as u32);
    let mut seen = vec![vec![vec![]; COUNTS.len()]; forms.len()];
    for round in 0..rounds + 1 {
        for (f, (kernel, binds)) in kernels.iter().enumerate() {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            for n in 0..COUNTS.len() {
                begin(&mut enc);
                crate::kq::pass(&mut enc, &[(kernel, &binds[0], (0, 1, 1))]);
                gpu.stamp(&mut enc, stamps, 2 * n as u32, if n == 0 { Some(2 * COUNTS.len() as u32) } else { None });
                crate::kq::pass(&mut enc, &[(kernel, &binds[n], groups)]);
                gpu.stamp(&mut enc, stamps, 2 * n as u32 + 1, None);
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(stamps, 2 * COUNTS.len() as u32);
            if round > 0 {
                (0..COUNTS.len()).for_each(|n| seen[f][n].push((at[2 * n + 1] - at[2 * n]) as f64 / 1e3));
            }
        }
    }
    println!("{}: the delta rule of a layer, {values} heads of {dk} x {dk}; us a run, the median of {rounds}", gpu.name);
    println!("  {:<28}{}", "positions", COUNTS.iter().map(|c| format!("{c:>13}")).collect::<String>());
    for (f, name) in forms.iter().enumerate() {
        let line: String = (0..COUNTS.len())
            .map(|n| {
                let v = &mut seen[f][n];
                v.sort_by(f64::total_cmp);
                let us = v[v.len() / 2];
                format!("{us:>13.1}")
            })
            .collect();
        let short = name.rsplit(['/', '\\']).next().unwrap_or(name);
        println!("  {short:<28}{line}  {}", if same[f] { "every word the first's" } else { "OTHER WORDS" });
    }
}
