//! A long piece's delta rule by chunks at Qwen4-35B-A3B's shapes (`kbench walk [COUNT] [ROUNDS] [FORMS...]`): the
//! prep, then the walk in each form, on random inputs; each form's outputs and states against the walk as built,
//! word for word, and its time on the GPU's clock right after the prep, as a layer runs them.

use crate::model::{filled, Fill};
use crate::step::encoder;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use wgpu::{Buffer, BufferUsages, ComputePipeline};

const KEYS: usize = 16;
const VALUES: usize = 32;
const DK: usize = 128;
const COPIES: usize = 8;

/// Words of a buffer, read back.
fn words(gpu: &Gpu, buffer: &Buffer) -> Vec<u32> {
    let staging = gpu.staging(buffer.size());
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    gpu.queue.submit([enc.finish()]);
    let mut out = vec![];
    gpu.read(&[&staging], |_, back| out = back.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect());
    out
}

/// The walk in a form, by name: "built" is delta_chunk_walk as it is, "main" as main had it, "rRkK" asks for R vec4s of
/// each row and K keys at once.
fn form(name: &str) -> Option<String> {
    // FORM+CUT: parts left out, to time the rest (wrong numbers): norows, nostate, noout.
    if let Some((first, cuts)) = name.split_once('+') {
        let mut source = form(first)?;
        for cut in cuts.split('+') {
            source = match cut {
                "norows" => source.replace("d0 < Q4;", "d0 < pp.slot;"),
                "nostate" => source.replace("for (; s0 + BATCH <= n; s0 += BATCH) {", "for (; s0 + BATCH <= pp.slot; s0 += BATCH) {").replace("for (; s0 < n; s0++) {", "for (; s0 < pp.slot; s0++) {"),
                "noout" => source.replace("for (var s = 0u; s <= r; s++) {", "for (var s = 0u; s < pp.slot; s++) {"),
                _ => return None,
            };
        }
        return Some(source);
    }
    let built = k::delta_chunk_walk();
    // rRkK: R vec4s of a row and K keys asked for at once.
    if let Some((r, k)) = name.strip_prefix('r').and_then(|rest| rest.split_once('k')) {
        return Some(k::delta_chunk_walk_mixed(r.parse().ok()?, k.parse().ok()?));
    }
    match name {
        "built" => Some(built),
        // As main had it: rows four vec4s at a time and Y through workgroup memory (118 VGPRs: three workgroups a
        // compute unit).
        "main" => Some(
            k::delta_chunk_walk_mixed(4, 4)
                .replace("var<workgroup> dl: array<vec4<f32>, HALF>;       // [C][NB4]: δ\n", "var<workgroup> dl: array<vec4<f32>, HALF>;       // [C][NB4]: δ\nvar<workgroup> oy: array<vec4<f32>, HALF>;       // [C][NB4]: Y\n")
                .replace("                yk = y;\n", "                oy[li] = y;\n")
                .replace("                var o = yk * th[r].x;\n", "                var o = oy[li] * th[r].x;\n"),
        ),
        _ => None,
    }
}

pub fn walk(count: usize, rounds: usize, forms: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let pool = gpu.stamps(4);
    let row = 12352usize;
    let channels = (2 * KEYS + VALUES) * DK;
    let f = |v: usize| v as f64;
    let constants = [("KEYS", f(KEYS)), ("VALUES", f(VALUES)), ("EPS", 1e-6), ("SCALE", 0.088_388_346_135_616_3), ("ROW", f(row)), ("COPIES", f(COPIES))];
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
    // The convolved channels q, k, v and the projection (b and a after q, k, v, z) of random numbers; ssm_a below 0.
    let u0 = filled(&gpu, count * channels * 4, Fill::Floats(-1.0, 1.0), 31);
    let p0 = filled(&gpu, count * row * 4, Fill::Floats(-1.0, 1.0), 32);
    let a_neg = gpu.weights(&(0..VALUES).flat_map(|j| (-0.05 - 0.01 * j as f32).to_le_bytes()).collect::<Vec<u8>>());
    let dt = gpu.weights(&(0..VALUES).flat_map(|j| (0.1 * (j % 5) as f32 - 0.2).to_le_bytes()).collect::<Vec<u8>>());
    let state0 = filled(&gpu, COPIES * VALUES * DK * DK * 4, Fill::Floats(-0.5, 0.5), 33);
    let (u, p, state, out) = (gpu.storage(u0.size()), gpu.storage(p0.size()), gpu.storage(state0.size()), gpu.storage((count * VALUES * DK * 4) as u64));
    // The walk's inputs from the prep as main had it, so that every form of either is compared with main's.
    let prep = gpu.kernel(&k::delta_chunk_prep_staged(), &constants);
    let chunks = count.div_ceil(k::DELTA_CHUNK) + COPIES;
    // Each run from the same inputs: u, p and the state copied in, then the prep, then the walk (timed).
    let run = |prep: &ComputePipeline, walk: &ComputePipeline| -> (f64, f64) {
        let mut enc = encoder(&gpu);
        enc.copy_buffer_to_buffer(&u0, 0, &u, 0, u0.size());
        enc.copy_buffer_to_buffer(&p0, 0, &p, 0, p0.size());
        enc.copy_buffer_to_buffer(&state0, 0, &state, 0, state0.size());
        gpu.stamp(&mut enc, pool, 0, Some(3));
        {
            let bind = gpu.bind(prep, &[&params, &u, &p, &a_neg, &dt]);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(prep);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(VALUES as u32, chunks as u32, 1);
        }
        gpu.stamp(&mut enc, pool, 1, None);
        {
            let bind = gpu.bind(walk, &[&params, &u, &p, &state, &out]);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(walk);
            pass.set_bind_group(0, &bind, &[]);
            let groups = std::env::var("KBENCH_WALK_GROUPS").ok().and_then(|v| v.parse().ok()).unwrap_or(VALUES * DK / k::DELTA_BLOCK);
            pass.dispatch_workgroups(groups as u32, 1, 1);
        }
        gpu.stamp(&mut enc, pool, 2, None);
        gpu.queue.submit([enc.finish()]);
        gpu.wait();
        let at = gpu.stamped(pool, 3);
        ((at[1] - at[0]) as f64 / 1e6, (at[2] - at[1]) as f64 / 1e6)
    };
    let names: Vec<String> = if forms.is_empty() { vec!["built".into()] } else { forms.to_vec() };
    let built = gpu.kernel(&k::delta_chunk_walk(), &constants);
    run(&prep, &built);
    let (want_out, want_state, want_u, want_p) = (words(&gpu, &out), words(&gpu, &state), words(&gpu, &u), words(&gpu, &p));
    let finite = want_out.iter().filter(|&&w| f32::from_bits(w).is_finite()).count();
    println!("a piece of {count}: the walk as built, {finite} of {} outputs finite", want_out.len());
    for name in &names {
        // prep:FORM: the prep in a form ("built", "staged": as main had it), the walk as built; its outputs, the
        // walk's after it, and the prep's time.
        if let Some(which) = name.strip_prefix("prep:") {
            let source = match which {
                "built" => k::delta_chunk_prep(),
                "staged" => k::delta_chunk_prep_staged(),
                _ => {
                    println!("  {name}: no such form");
                    continue;
                }
            };
            if let Some(dir) = std::env::var_os("KBENCH_SOURCE") {
                std::fs::write(std::path::Path::new(&dir).join(format!("prep-{which}.wgsl")), &source).expect("writing the source");
            }
            let pipe = gpu.kernel(&source, &constants);
            run(&pipe, &built);
            let differ = [(&out, &want_out), (&state, &want_state), (&u, &want_u), (&p, &want_p)].iter().map(|(b, want)| words(&gpu, b).iter().zip(want.iter()).filter(|(a, b)| a != b).count()).sum::<usize>();
            let mut t: Vec<f64> = (0..rounds).map(|_| run(&pipe, &built).0).collect();
            t.sort_by(f64::total_cmp);
            println!("  {name:<10} prep {:.3} ms best, {:.3} median of {rounds}: {:.2} us a position over 30 layers; {differ} words differ from main's prep", t[0], t[rounds / 2], t[rounds / 2] * 30.0 * 1e3 / count as f64);
            continue;
        }
        let Some(source) = form(name) else {
            println!("  {name}: no such form");
            continue;
        };
        if let Some(dir) = std::env::var_os("KBENCH_SOURCE") {
            std::fs::write(std::path::Path::new(&dir).join(format!("walk-{name}.wgsl")), &source).expect("writing the source");
        }
        let pipe = gpu.kernel(&source, &constants);
        run(&prep, &pipe);
        let (got_out, got_state) = (words(&gpu, &out), words(&gpu, &state));
        let differ = got_out.iter().zip(&want_out).filter(|(a, b)| a != b).count() + got_state.iter().zip(&want_state).filter(|(a, b)| a != b).count();
        let mut t: Vec<f64> = (0..rounds).map(|_| run(&prep, &pipe).1).collect();
        t.sort_by(f64::total_cmp);
        println!("  {name:<10} {:.3} ms best, {:.3} median of {rounds}: {:.2} us a position over 30 layers; {differ} words differ from the walk as built", t[0], t[rounds / 2], t[rounds / 2] * 30.0 * 1e3 / count as f64);
    }
}
