//! The kernels of a written pass in other shapes (`kbench writes MODEL [HEAD] [ROUNDS] [only=NAMES] [all]`): for runs of
//! 1, 2, 4, 6 and 8 positions each kernel as the engine has it and in the shapes KEYHOLE_STEP_SHAPES takes
//! (keyhole_engine::step_shapes), on the model's own matrices, read cold, every one checked for the bits of the kernel
//! as built and timed in alternation, the close calls timed again (keyhole_engine::search::writes, the search the engine
//! runs for a card, here against the kernels as built and with every shape it has). It prints each kernel's time as
//! built and in its fastest shapes (with `all`, in every shape; a star marks a clear win), what the shapes taken save a
//! pass, and the variable's value for them: a shape where it is at least search::TAKEN faster than as built in two
//! timings, one for several lengths where it is within 2% of each one's fastest. And first what a draft step's
//! dispatches cost by how they are recorded (calls.rs).

use crate::kq::alternation;
use keyhole_engine::calls;
use keyhole_engine::gguf;
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::search::{self, bench::Stamps, writes as w};
use keyhole_engine::sources;
use std::path::Path;
use wgpu::{BindGroup, Buffer, BufferUsages};

/// What a draft step's dispatches cost by how they are recorded: 32 kernels of one workgroup, each on what the one
/// before it wrote. True where recording them past wgpu is worth it.
fn links(gpu: &Gpu, stamps: ash::vk::QueryPool, rounds: usize) -> bool {
    const N: usize = 32;
    let source = "@group(0) @binding(0) var<storage, read> a: array<f32>;\n@group(0) @binding(1) var<storage, read_write> b: array<f32>;\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {\n    b[id.x] = a[id.x] + 1.0;\n}\n";
    let kernel = gpu.kernel(source, &[]);
    let buffers: Vec<Buffer> = (0..=N).map(|_| gpu.weights(bytes(&[0f32; 256]))).collect();
    let binds: Vec<BindGroup> = (0..N).map(|i| gpu.bind(&kernel, &[&buffers[i], &buffers[i + 1]])).collect();
    let mut maker = calls::Maker::new(gpu);
    let raw: Vec<calls::Call> = (0..N).map(|i| maker.call(source, &[], true, &[&buffers[i], &buffers[i + 1]])).collect();
    let args = gpu.buffer(12 * N as u64, BufferUsages::INDIRECT | BufferUsages::STORAGE | BufferUsages::COPY_DST);
    gpu.load(&args, 0, &[1u32; 3 * N].iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>());
    let names = ["wgpu's, workgroups given", "wgpu's, workgroups from a buffer (a chain's draft step as built)", "past wgpu, workgroups given", "past wgpu, workgroups from a buffer (chain=raw)"];
    let work = |enc: &mut wgpu::CommandEncoder, way: usize| match way {
        0 | 1 => {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&kernel);
            for (i, bind) in binds.iter().enumerate() {
                pass.set_bind_group(0, bind, &[]);
                match way {
                    0 => pass.dispatch_workgroups(1, 1, 1),
                    _ => pass.dispatch_workgroups_indirect(&args, 12 * i as u64),
                }
            }
        }
        _ => {
            let list: Vec<_> = raw.iter().enumerate().map(|(i, c)| (c, if way == 2 { calls::Groups::Given([1, 1, 1]) } else { calls::Groups::From(12 * i as u64) })).collect();
            calls::record(gpu, enc, &list, Some(&args));
        }
    };
    let t = alternation(gpu, stamps, 2 * rounds + 5, names.len(), work, work);
    println!("a dispatch of one workgroup after the one it depends on, us ({N} in a row):");
    names.iter().zip(&t).for_each(|(name, t)| println!("  {:>6.2}  {name}", t.0 * 1e6 / N as f64));
    t[3].0 < 0.95 * t[1].0
}

pub fn writes(args: &[String]) {
    let t0 = std::time::Instant::now();
    let model = sources::read_model(Path::new(args.first().expect("the model's file"))).expect("the model's header");
    let head = args.get(1).filter(|a| a.ends_with(".gguf")).map(|path| gguf::read(Path::new(path)).expect("the head's header"));
    let rounds = args.iter().find_map(|a| a.parse().ok()).unwrap_or(3);
    let only: Option<Vec<String>> = args.iter().find_map(|a| a.strip_prefix("only=")).map(|o| o.split(',').map(|s| s.to_string()).collect());
    let gpu = Gpu::new().expect("a GPU");
    println!("{}: a written pass's kernels as built and in other shapes, each checked for the bits of the kernel as built; us on the GPU's clock at the median of {rounds} rounds in alternation, read cold", gpu.name);
    let raw = only.as_ref().is_none_or(|o| o.iter().any(|o| "chain".contains(o.as_str()))) && {
        let stamps = Stamps::new(&gpu, 2);
        links(&gpu, stamps.pool, rounds)
    };
    let (mut say, mut done) = (|line: String| println!("{line}"), || ());
    let plan = search::Plan { rounds, defaults: "", known: vec![], wide: true, only: None, every: args.iter().any(|a| a == "all"), given: vec![], say: &mut say, done: &mut done, until: None };
    let found = w::search_with(&gpu, &model, head.as_ref(), plan, w::Own { names: only });
    found.notes.iter().for_each(|n| println!("{n}"));
    if !found.not_bits.is_empty() {
        println!("not the bits of the kernel as built: {}", found.not_bits.join(" "));
    }
    println!("({} kernels, {:.0} s)", found.kernels, t0.elapsed().as_secs_f64());
    let mut chosen: Vec<String> = found.proposals.iter().map(|p| p.entry.clone()).collect();
    if raw {
        chosen.push("chain=raw".into());
    }
    println!("KEYHOLE_STEP_SHAPES={}", chosen.join(","));
}
