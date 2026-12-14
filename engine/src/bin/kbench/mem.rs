//! What this card's memory gives: copies, sums and Q8_0 products from 100 MB to 4 GB
//! (`kbench mem`), and the step's Q8_0 matrices shape by shape (`kbench chains`).

use crate::model::{filled, q8_bytes, Fill, D, VOCAB};
use crate::rewrites;
use crate::step::{encoder, timed};
use ash::vk;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

/// A read of every word of `src` (vec4 a load), LOADS loads in flight a thread, WG threads a workgroup:
/// GRID, the whole grid strides through the buffer; CHUNK, each workgroup reads a run of its own.
pub(crate) const SUM: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let len = arrayLength(&src);
    var acc = vec4<u32>(0u);
    if (GRID == 1u) {
        let threads = groups.x * WG;
        var i = id.x;
        for (; i + (LOADS - 1u) * threads < len; i += LOADS * threads) {
            for (var j = 0u; j < LOADS; j++) {
                acc += src[i + j * threads];
            }
        }
        for (; i < len; i += threads) {
            acc += src[i];
        }
    } else {
        let per = (len + groups.x - 1u) / groups.x;
        let first = group.x * per;
        let last = min(first + per, len);
        for (var i = first + lane; i < last; i += WG) {
            acc += src[i];
        }
    }
    out[id.x] = acc.x + acc.y + acc.z + acc.w;
}
"#;

/// A copy of `src` into `dst`, vec4 a load, the grid striding through it.
const COPY: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let threads = groups.x * 256u;
    for (var i = id.x; i < arrayLength(&src); i += threads) {
        dst[i] = src[i];
    }
}
"#;

/// The first `size` bytes of `b`, as a binding.
pub(crate) fn binding(b: &Buffer, size: u64) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset: 0, size: wgpu::BufferSize::new(size) })
}

pub fn mem() {
    let gpu = Gpu::new().expect("a GPU");
    let limits = gpu.device.limits();
    let (vram, window) = (gpu.vram_size(), gpu.bar_window());
    let bar = if window > 0 && window >= vram { "on" } else { "off" };
    println!("{}: largest binding {} bytes, largest buffer {}; VRAM {:.2} GB, {:.2} GB of it the CPU writes (Resizable BAR {bar})", gpu.name, limits.max_storage_buffer_binding_size, limits.max_buffer_size, vram as f64 / 1e9, window as f64 / 1e9);
    gpu.memory_lines().iter().for_each(|line| println!("  {line}"));
    // How much VRAM the card gives in buffers of 1 GiB, mapped for the CPU (`vram_mapped`, as the
    // load's shared buffers where Resizable BAR is on) and in VRAM alone (`vram_raw`), each made
    // until one is refused or they reach the VRAM's size, then given back.
    for (name, mapped) in [("mapped for the CPU", true), ("in VRAM alone", false)] {
        let mut held = vec![];
        while (held.len() as u64 + 1) << 30 <= vram {
            let made = match mapped {
                true => gpu.vram_mapped(1 << 30).map(|(buffer, _, memory, _)| (buffer, memory)),
                false => gpu.vram_raw(1 << 30).map(|(buffer, _, memory)| (buffer, memory)),
            };
            let Some(one) = made else { break };
            held.push(one);
        }
        let n = held.len();
        let (buffers, memories): (Vec<_>, Vec<_>) = held.into_iter().unzip();
        drop(buffers);
        gpu.wait();
        memories.into_iter().for_each(|memory| gpu.free(memory));
        println!("  buffers of 1 GiB {name}: {n} made, then {}", if (n as u64 + 1) << 30 <= vram { "one refused" } else { "the VRAM's size reached" });
    }
    let pool = gpu.stamps(2);
    let most = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size) / 256 * 256;
    let sizes: Vec<u64> = [100e6, 400e6, 1e9, 2e9, 4e9].iter().map(|&s| (s as u64).min(most) / 256 * 256).collect();
    let big = sizes.iter().copied().max().unwrap();
    let src = gpu.storage(big);
    let out = gpu.storage(64 << 20);
    // Fill src on the GPU (a copy kernel from a small random buffer would read the same lines): clear it, then write a pattern in pieces.
    {
        let piece = filled(&gpu, 64 << 20, Fill::Quant, 7);
        let mut enc = encoder(&gpu);
        let mut at = 0;
        while at < big {
            let n = (64u64 << 20).min(big - at);
            enc.copy_buffer_to_buffer(&piece, 0, &src, at, n);
            at += n;
        }
        gpu.queue.submit([enc.finish()]);
        gpu.wait();
    }
    let bind2 = |pipe: &ComputePipeline, a: wgpu::BindingResource, b: wgpu::BindingResource| {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: a }, wgpu::BindGroupEntry { binding: 1, resource: b }] })
    };
    println!("reads (GB/s, best and median of 5; a vec4 a load)");
    println!("{:<44} {}", "kernel", sizes.iter().map(|s| format!("{:>14}", format!("{:.1} GB", *s as f64 / 1e9))).collect::<String>());
    let shapes: Vec<(String, u32, u32, u32, u32)> = vec![
        // name, WG, GRID (1) or CHUNK (0), LOADS, workgroups
        ("grid, 64 a group, 1 load, 4 groups a CU".into(), 64, 1, 1, 320),
        ("grid, 64 a group, 1 load, 64 groups a CU".into(), 64, 1, 1, 5120),
        ("grid, 256 a group, 1 load, 4 groups a CU".into(), 256, 1, 1, 320),
        ("grid, 256 a group, 1 load, 16 groups a CU".into(), 256, 1, 1, 1280),
        ("grid, 256 a group, 4 loads, 4 groups a CU".into(), 256, 1, 4, 320),
        ("grid, 256 a group, 4 loads, 16 groups a CU".into(), 256, 1, 4, 1280),
        ("grid, 1024 a group, 4 loads, 4 groups a CU".into(), 1024, 1, 4, 320),
        ("chunk a group, 64 a group, 65,535 groups".into(), 64, 0, 1, 65535),
        ("chunk a group, 256 a group, 8,192 groups".into(), 256, 0, 1, 8192),
    ];
    for (name, wg, grid, loads, groups) in &shapes {
        let source = SUM.replace("WG", &format!("{wg}u")).replace("GRID", &format!("{grid}u")).replace("LOADS", &format!("{loads}u"));
        let pipe = gpu.kernel(&source, &[]);
        let mut line = format!("{name:<44}");
        for &size in &sizes {
            let bind = bind2(&pipe, binding(&src, size), out.as_entire_binding());
            let (best, median) = timed(&gpu, pool, 5, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(*groups, 1, 1);
            });
            line += &format!("{:>14}", format!("{:.0} {:.0}", size as f64 / best / 1e9, size as f64 / median / 1e9));
        }
        println!("{line}");
    }
    // Copies: read and write, so twice the bytes move; half of each size each way.
    println!("copies (GB/s of bytes read plus written)");
    let copy = gpu.kernel(COPY, &[]);
    let dst = gpu.storage(big / 2 / 256 * 256);
    let mut line_dma = format!("{:<44}", "copy_buffer_to_buffer");
    let mut line_k = format!("{:<44}", "a kernel, 256 a group, 16 groups a CU");
    for &size in &sizes {
        let half = (size / 2) / 256 * 256;
        let (best, median) = timed(&gpu, pool, 5, |enc| enc.copy_buffer_to_buffer(&src, 0, &dst, 0, half));
        line_dma += &format!("{:>14}", format!("{:.0} {:.0}", 2.0 * half as f64 / best / 1e9, 2.0 * half as f64 / median / 1e9));
        let bind = bind2(&copy, binding(&src, half), binding(&dst, half));
        let (best, median) = timed(&gpu, pool, 5, |enc| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&copy);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(1280, 1, 1);
        });
        line_k += &format!("{:>14}", format!("{:.0} {:.0}", 2.0 * half as f64 / best / 1e9, 2.0 * half as f64 / median / 1e9));
    }
    println!("{line_dma}\n{line_k}");
    // The step's Q8_0 product (qwen4_kernels PRODUCT, a row and a position a workgroup) over a
    // matrix of ROWS x 2560, and the same rows four to a workgroup of 256 (rewrites::Q8_WIDE).
    println!("Q8_0 products y = W x, W of rows x 2560 (GB/s of W, best and median of 5)");
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, 1));
    let x = filled(&gpu, D * 4, Fill::Floats(-1.0, 1.0), 8);
    let y = gpu.storage(most / 2720 * 4 + 1024);
    for (name, wide) in [("step kernel: a row a group of 64", 0usize), ("rewrites::q8_wide: 4 rows a group of 256", 4)] {
        let mut line = format!("{name:<44}");
        for &size in &sizes {
            let rows = (size / 2720) as usize / 4 * 4;
            let source = if wide == 0 { k::q8(1, 1) } else { rewrites::q8_wide(wide) };
            let pipe = gpu.kernel(&source, &[("ROWS", rows as f64), ("BLOCKS", 80.0)]);
            let entries = [params.as_entire_binding(), binding(&src, (rows * 2720) as u64), x.as_entire_binding(), y.as_entire_binding()];
            let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
            let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
            let groups = rows.div_ceil(wide.max(1));
            let (best, median) = timed(&gpu, pool, 5, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(1, 256, groups.div_ceil(256) as u32);
            });
            let b = (rows * 2720) as f64;
            line += &format!("{:>14}", format!("{:.0} {:.0}", b / best / 1e9, b / median / 1e9));
        }
        println!("{line}");
    }
    drop((src, dst, out, y));
    chains(&gpu, pool);
}

/// The step's Q8_0 product over distinct matrices of one of the step's shapes, one after another
/// in one pass and all writing one y, so that wgpu puts a barrier between them as between a
/// step's kernels; 4 GB of them (in four buffers of 1 GB: the allocator refuses one of 4), so
/// that no matrix is read again from the 64 MB cache before the whole has passed. Then the plain
/// read (SUM's best shape) over the same 4 GB, a dispatch a buffer.
pub fn chains(gpu: &Gpu, pool: vk::QueryPool) {
    let each = 1_000_000_000u64;
    let bufs: Vec<Buffer> = (0..4).map(|_| gpu.storage(each)).collect();
    {
        let piece = filled(gpu, 64 << 20, Fill::Quant, 9);
        let mut enc = encoder(gpu);
        for buf in &bufs {
            let mut at = 0;
            while at < each {
                let n = (64u64 << 20).min(each - at);
                enc.copy_buffer_to_buffer(&piece, 0, buf, at, n);
                at += n;
            }
        }
        gpu.queue.submit([enc.finish()]);
        gpu.wait();
    }
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, 1));
    let x = filled(gpu, 10240 * 4, Fill::Floats(-1.0, 1.0), 10);
    let y = gpu.storage(VOCAB as u64 * 4);
    let part = |b: usize, offset: u64, size: u64| wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &bufs[b], offset, size: wgpu::BufferSize::new(size) });
    println!("4 GB of distinct Q8_0 matrices of one shape, the step's product one after another in one pass (best and median of 3)");
    println!("{:<30} {:>13} {:>8} {:>6} {:>13} {:>11}", "matrix", "rows x cols", "MB", "of", "GB/s", "us a matrix");
    for (what, rows, cols) in [("shared: down", 2560, 640), ("shared: gate, up", 1280, 2560), ("hc_attn_down", 324, 10240), ("hc_attn_up", 10240, 320), ("linear and attention: out", 2560, 6144), ("attention: q, k, v", 13312, 2560), ("linear: q, k, v, z, b, a", 16480, 2560), ("output: logits", VOCAB, 2560)] {
        let bytes = q8_bytes(rows, cols) as u64;
        let stride = bytes.div_ceil(256) * 256;
        let per = (each / stride) as usize;
        let n = 4 * per;
        let pipe = gpu.kernel(&k::q8(1, 1), &[("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64)]);
        let binds: Vec<BindGroup> = (0..n)
            .map(|i| {
                let entries = [params.as_entire_binding(), part(i / per, (i % per) as u64 * stride, bytes), x.as_entire_binding(), y.as_entire_binding()];
                let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries })
            })
            .collect();
        let (best, median) = timed(gpu, pool, 3, |enc| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            for b in &binds {
                pass.set_bind_group(0, b, &[]);
                pass.dispatch_workgroups(1, 256, rows.div_ceil(256) as u32);
            }
        });
        let all = (n as u64 * bytes) as f64;
        println!("{what:<30} {:>13} {:>8.2} {n:>6} {:>13} {:>11.2}", format!("{rows}x{cols}"), bytes as f64 / 1e6, format!("{:.0} {:.0}", all / best / 1e9, all / median / 1e9), best / n as f64 * 1e6);
    }
    let source = SUM.replace("WG", "256u").replace("GRID", "1u").replace("LOADS", "1u");
    let pipe = gpu.kernel(&source, &[]);
    let out = gpu.storage(64 << 20);
    let half = each / 256 * 256;
    let binds: Vec<BindGroup> = (0..4)
        .map(|b| gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: part(b, 0, half) }, wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() }] }))
        .collect();
    let (best, median) = timed(gpu, pool, 3, |enc| {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        for b in &binds {
            pass.set_bind_group(0, b, &[]);
            pass.dispatch_workgroups(320, 1, 1);
        }
    });
    println!("the plain read, 256 a group, 4 groups a CU, 4 GB as four dispatches: {:.0} {:.0} GB/s", 4.0 * half as f64 / best / 1e9, 4.0 * half as f64 / median / 1e9);
}
