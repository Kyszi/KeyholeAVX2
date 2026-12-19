//! The kernels of a read that compute several rows from each fetch of the input (kquant_reads.rs)
//! beside those the engine reads with (`kbench reads MODEL [ROUNDS] [KIND=SHAPE ...]`), on the
//! model's own tensors: the fixed products of a batch by packing and length of row, and a layer's
//! experts by expert, for pieces of 64, 150, 300 and 1,024 positions (keyhole_engine::search::reads,
//! the search the engine runs for a card, here against the kernels as built and with every shape it
//! has). Every shape is checked for the bits of the kernel as built, then timed round after round in
//! turn, the close calls again; then the fastest two of a kind once more with each of their options.
//! At the end the value of KEYHOLE_READ_SHAPES that reads fastest on this card, a shape where it is
//! a clear win (search::TAKEN in two timings), and what it makes of a layer. With KIND=SHAPE given,
//! those shapes alone (`q5k@2048=4x2x8`, as in the variable; the experts as `gate=...` and `down=...`).

use crate::isa::Teller;
use crate::kq::{pass, Model};
use crate::step::timed;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::search::{self, model::Model as Searched, reads as r};
use std::path::Path;
use std::time::Instant;

pub(crate) use keyhole_engine::search::reads::Fixed;

/// The layers' matrices in K-quants, IQ4_XS and Q8_0, by packing and length of row.
pub(crate) fn fixed(model: &Model) -> Vec<Fixed> {
    r::fixed(&model.g, model.groups.iter().map(|g| g.1.len()).sum())
}

pub fn reads(path: &Path, rounds: usize, asked: &[String]) {
    let began = Instant::now();
    let gpu = Gpu::new().expect("a GPU");
    let limits = gpu.device.limits();
    let teller = Teller::new();
    let mut model = Searched::open(path).unwrap_or_else(|e| panic!("{e}"));
    println!("{}: {}", path.file_name().unwrap().to_string_lossy(), model.summary());
    println!("{}; {} KB of workgroup memory at most; {rounds} rounds, the median; a piece's time for one matrix of each kind", gpu.name, limits.max_compute_workgroup_storage_size / 1024);
    staged_rate(&gpu);
    let registers = |source: &str, constants: &[(&str, f64)]| teller.as_ref().and_then(|t| t.registers(source, constants)).unwrap_or_default();
    let (mut say, mut done) = (|line: String| println!("{line}"), || ());
    let plan = search::Plan { rounds, defaults: "", known: vec![], wide: true, only: None, every: true, given: asked.to_vec(), say: &mut say, done: &mut done, until: None };
    let found = r::search_with(&gpu, &mut model, plan, r::Own { registers: Some(&registers) });
    found.notes.iter().for_each(|n| println!("{n}"));
    println!("KEYHOLE_READ_SHAPES={}", found.proposals.iter().map(|p| p.entry.clone()).collect::<Vec<_>>().join(","));
    println!("({:.0} s)", began.elapsed().as_secs_f64());
}

/// How fast a thread group reads and writes vec4 of workgroup memory, for the shapes that stage the input there.
fn staged_rate(gpu: &Gpu) {
    const KERNEL: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

var<workgroup> held: array<vec4<f32>, 1024>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let k = lane % 32u;
    for (var e = lane; e < 1024u; e += 64u) {
        held[e] = vec4<f32>(f32(id.x + e));
    }
    workgroupBarrier();
    var a = vec4<f32>(0.0);
    for (var i = 0u; i < 512u; i++) {
        let b = i * 256u;
LOADS    }
    out[id.x & 65535u] = a.x + a.y + a.z + a.w;
}
"#;
    let pool = gpu.stamps(2);
    let out = gpu.storage(65536 * 4);
    let rate = |at: &str| {
        let loads: String = (0..8).map(|v| format!("        a += held[({}) & 1023u];\n", at.replace("{v}", &v.to_string()))).collect();
        let kernel = gpu.kernel(&KERNEL.replace("LOADS", &loads), &[]);
        let bind = gpu.bind(&kernel, &[&out]);
        let (_, s) = timed(gpu, pool, 5, |enc| pass(enc, &[(&kernel, &bind, (2048, 1, 1))]));
        2048.0 * 64.0 * 4096.0 / s / 1e9
    };
    println!("reads of a vec4 of workgroup memory, G a second: 32 threads in a row {:.1}, every 128 bytes {:.1}, all the same {:.1}", rate("b + {v}u * 32u + k"), rate("b + {v}u + k * 8u"), rate("b + {v}u"));
}
