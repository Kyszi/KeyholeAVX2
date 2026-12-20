//! Kernels recorded into wgpu's command buffers past wgpu's own recording.
//!
//! wgpu checks the workgroups of every indirect dispatch on the GPU: before each it runs a kernel of its own that
//! copies them, with a barrier on either side, the second one from a kernel to the reading of the workgroups, which
//! no card overlaps with anything. A draft step of a chain (qwen4/draft.rs `Chain`) is some 33 small kernels, each
//! dispatched so, for workgroups that a kernel of the engine's own wrote. A `Call` is such a kernel with its buffers,
//! compiled by the same path from the same source (wgpu-hal, under wgpu), so the same machine code; `record`
//! dispatches a list of them with a barrier only before one that reads or writes what one before it wrote, or
//! writes what one before it read.
//!
//! wgpu knows nothing of these dispatches: `record` orders them with all that is before and after them by barriers
//! over all memory, the buffers are kept by the calls, and each must have been used by a dispatch or a write of
//! wgpu's before (a buffer wgpu has not seen used it would clear at its first use).

use crate::gpu::Gpu;
use ash::vk;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use wgpu::hal::{self, vulkan::Api as Vulkan, Api, CommandEncoder as _, Device as _};

struct Kernel {
    pipeline: <Vulkan as Api>::ComputePipeline,
    layout: <Vulkan as Api>::PipelineLayout,
    group: <Vulkan as Api>::BindGroupLayout,
    writes: Vec<bool>, // [binding]
}

/// A kernel and the buffers it runs on.
pub struct Call {
    kernel: Arc<Kernel>,
    set: <Vulkan as Api>::BindGroup,
    buffers: Vec<wgpu::Buffer>,
}

/// The workgroups of a dispatch: given, or three words of the list's buffer from a byte on.
#[derive(Clone, Copy)]
pub enum Groups {
    Given([u32; 3]),
    From(u64),
}

/// Makes calls, each kernel compiled once.
pub struct Maker<'a> {
    gpu: &'a Gpu,
    made: HashMap<(String, String), Arc<Kernel>>,
}

impl<'a> Maker<'a> {
    pub fn new(gpu: &'a Gpu) -> Maker<'a> {
        Maker { gpu, made: HashMap::new() }
    }

    /// The call of the kernel `source` with `constants` (as `Gpu::kernel` makes it) on `buffers`, its bindings 0, 1, ...
    /// of group 0 in order.
    pub fn call(&mut self, source: &str, constants: &[(&str, f64)], clear: bool, buffers: &[&wgpu::Buffer]) -> Call {
        let key = (source.to_string(), format!("{constants:?} {clear}"));
        let kernel = self.made.entry(key).or_insert_with(|| Arc::new(Kernel::new(self.gpu, source, constants, clear))).clone();
        assert_eq!(kernel.writes.len(), buffers.len(), "a kernel's buffers");
        let entries: Vec<hal::BindGroupEntry> = (0..buffers.len() as u32).map(|i| hal::BindGroupEntry { binding: i, resource_index: i, count: 1 }).collect();
        // Safety: each buffer is the device's, kept by the call for as long as its set; the set's layout is the kernel's.
        let set = unsafe {
            unsafe fn with<R>(left: &[&wgpu::Buffer], held: &mut Vec<*const <Vulkan as Api>::Buffer>, then: &mut dyn FnMut(&[*const <Vulkan as Api>::Buffer]) -> R) -> R {
                match left.split_first() {
                    None => then(held),
                    Some((first, rest)) => first.as_hal::<Vulkan, _, _>(|b| {
                        held.push(b.expect("a Vulkan buffer"));
                        with(rest, held, then)
                    }),
                }
            }
            with(buffers, &mut vec![], &mut |raw| {
                let bound: Vec<hal::BufferBinding<<Vulkan as Api>::Buffer>> = raw.iter().map(|&b| hal::BufferBinding { buffer: &*b, offset: 0, size: None }).collect();
                let desc = hal::BindGroupDescriptor { label: None, layout: &kernel.group, buffers: &bound, samplers: &[], textures: &[], entries: &entries, acceleration_structures: &[] };
                self.gpu.device.as_hal::<Vulkan, _, _>(|d| d.expect("a Vulkan device").create_bind_group(&desc)).expect("a set of a kernel's buffers")
            })
        };
        Call { kernel, set, buffers: buffers.iter().map(|&b| b.clone()).collect() }
    }
}

impl Kernel {
    fn new(gpu: &Gpu, source: &str, constants: &[(&str, f64)], clear: bool) -> Kernel {
        let source = if gpu.unrolled { crate::unroll::unroll(source, constants) } else { source.to_string() };
        let module = naga::front::wgsl::parse_str(&source).expect("a kernel's source");
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("a valid kernel");
        // [binding]: the kind of buffer, and whether the kernel writes it.
        let mut bindings: Vec<(u32, wgpu::BufferBindingType, bool)> = (module.global_variables.iter())
            .filter_map(|(_, v)| {
                let at = v.binding.as_ref()?;
                assert_eq!(at.group, 0, "a kernel's bindings are in group 0");
                Some(match v.space {
                    naga::AddressSpace::Uniform => (at.binding, wgpu::BufferBindingType::Uniform, false),
                    naga::AddressSpace::Storage { access } => {
                        let writes = access.contains(naga::StorageAccess::STORE);
                        (at.binding, wgpu::BufferBindingType::Storage { read_only: !writes }, writes)
                    }
                    _ => panic!("a kernel binds buffers alone"),
                })
            })
            .collect();
        bindings.sort_by_key(|b| b.0);
        assert!(bindings.iter().enumerate().all(|(i, b)| b.0 == i as u32), "a kernel's bindings are 0, 1, ...");
        let entries: Vec<wgpu::BindGroupLayoutEntry> = (bindings.iter())
            .map(|&(binding, ty, _)| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None })
            .collect();
        let constants = constants.iter().map(|&(k, v)| (k.to_string(), v)).collect();
        // Safety: the descriptions are those wgpu itself makes of such a kernel (wgpu-core's create_shader_module and
        // create_compute_pipeline), checked by the same validator.
        unsafe {
            gpu.device.as_hal::<Vulkan, _, _>(|d| {
                let d = d.expect("a Vulkan device");
                let group = d.create_bind_group_layout(&hal::BindGroupLayoutDescriptor { label: None, flags: hal::BindGroupLayoutFlags::empty(), entries: &entries }).expect("a kernel's bindings");
                let layout = d.create_pipeline_layout(&hal::PipelineLayoutDescriptor { label: None, flags: hal::PipelineLayoutFlags::empty(), bind_group_layouts: &[&group], push_constant_ranges: &[] }).expect("a kernel's layout");
                let shader = hal::ShaderInput::Naga(hal::NagaShader { module: std::borrow::Cow::Owned(module), info, debug_source: None });
                let shader = d.create_shader_module(&hal::ShaderModuleDescriptor { label: None, runtime_checks: wgpu::ShaderRuntimeChecks::unchecked() }, shader).expect("a kernel's module");
                let stage = hal::ProgrammableStage { module: &shader, entry_point: "main", constants: &constants, zero_initialize_workgroup_memory: clear };
                let pipeline = d.create_compute_pipeline(&hal::ComputePipelineDescriptor { label: None, layout: &layout, stage, cache: None }).expect("a kernel's pipeline");
                d.destroy_shader_module(shader);
                Kernel { pipeline, layout, group, writes: bindings.iter().map(|b| b.2).collect() }
            })
        }
    }
}

/// Which of `calls` need a barrier before them: those that read or write what a call since the last barrier wrote, or
/// write what one read.
fn after_barrier(calls: &[(Vec<wgpu::Buffer>, Vec<bool>)]) -> Vec<bool> {
    let (mut read, mut written): (HashSet<&wgpu::Buffer>, HashSet<&wgpu::Buffer>) = Default::default();
    calls
        .iter()
        .map(|(buffers, writes)| {
            let waits = buffers.iter().zip(writes).any(|(b, w)| written.contains(b) || (*w && read.contains(b)));
            if waits {
                read.clear();
                written.clear();
            }
            for (b, w) in buffers.iter().zip(writes) {
                if *w { &mut written } else { &mut read }.insert(b);
            }
            waits
        })
        .collect()
}

/// An order of `calls` with fewer barriers: each as early as what it depends on lets it run, those that may run at the
/// same time one after another. A call depends on those before it that write what it reads or writes, or read what it
/// writes, and comes after all of them in the new order too.
pub fn by_level(calls: &[&Call]) -> Vec<usize> {
    levels(&calls.iter().map(|c| (c.buffers.clone(), c.kernel.writes.clone())).collect::<Vec<_>>())
}

fn levels(calls: &[(Vec<wgpu::Buffer>, Vec<bool>)]) -> Vec<usize> {
    let depends = |a: usize, b: usize| calls[a].0.iter().zip(&calls[a].1).any(|(x, w)| calls[b].0.iter().zip(&calls[b].1).any(|(y, v)| x == y && (*w || *v)));
    let mut level = vec![0usize; calls.len()];
    for b in 0..calls.len() {
        level[b] = (0..b).filter(|&a| depends(a, b)).map(|a| level[a] + 1).max().unwrap_or(0);
    }
    let mut order: Vec<usize> = (0..calls.len()).collect();
    order.sort_by_key(|&i| level[i]); // stable: those of a level in their order
    order
}

/// Records `calls` in their order at this point of `encoder`, those with `Groups::From` by the workgroups in `args`.
pub fn record(gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, calls: &[(&Call, Groups)], args: Option<&wgpu::Buffer>) {
    let waits = after_barrier(&calls.iter().map(|(c, _)| (c.buffers.clone(), c.kernel.writes.clone())).collect::<Vec<_>>());
    let raw = gpu.raw();
    let (kernels, reads) = (vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::DRAW_INDIRECT);
    let (read, write) = (vk::AccessFlags::SHADER_READ | vk::AccessFlags::UNIFORM_READ, vk::AccessFlags::SHADER_WRITE);
    let barrier = |commands, from: (vk::PipelineStageFlags, vk::AccessFlags), to: (vk::PipelineStageFlags, vk::AccessFlags)| unsafe {
        raw.cmd_pipeline_barrier(commands, from.0, to.0, vk::DependencyFlags::empty(), &[vk::MemoryBarrier::default().src_access_mask(from.1).dst_access_mask(to.1)], &[], &[]);
    };
    // Safety: the calls' kernels and sets are the device's and live on in them; the barriers order the dispatches
    // among themselves and with every copy and kernel around them.
    unsafe {
        let mut dispatch = |args: Option<&<Vulkan as Api>::Buffer>| {
            encoder.as_hal_mut::<Vulkan, _, _>(|e| {
                let e = e.expect("a Vulkan encoder");
                let commands = e.raw_handle();
                let all = (kernels | vk::PipelineStageFlags::TRANSFER, write | vk::AccessFlags::TRANSFER_WRITE);
                barrier(commands, all, (kernels | reads, read | write | vk::AccessFlags::INDIRECT_COMMAND_READ));
                e.begin_compute_pass(&hal::ComputePassDescriptor { label: None, timestamp_writes: None });
                for ((call, groups), waits) in calls.iter().zip(&waits) {
                    if *waits {
                        barrier(commands, (kernels, write), (kernels, vk::AccessFlags::SHADER_READ | write));
                    }
                    e.set_compute_pipeline(&call.kernel.pipeline);
                    e.set_bind_group(&call.kernel.layout, 0, &call.set, &[]);
                    match *groups {
                        Groups::Given(n) => e.dispatch(n),
                        Groups::From(at) => e.dispatch_indirect(args.expect("the calls' workgroups"), at),
                    }
                }
                e.end_compute_pass();
                barrier(commands, (kernels, write), (kernels | reads | vk::PipelineStageFlags::TRANSFER, read | write | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::INDIRECT_COMMAND_READ));
            })
        };
        match args {
            Some(args) => args.as_hal::<Vulkan, _, _>(|b| dispatch(Some(b.expect("a Vulkan buffer")))),
            None => dispatch(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::BufferUsages;

    const ADD: &str = "@group(0) @binding(0) var<storage, read> a: array<f32>;\n@group(0) @binding(1) var<storage, read_write> b: array<f32>;\noverride BY: f32;\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {\n    b[id.x] = a[id.x] + BY;\n}\n";

    /// A chain of kernels, each on what the one before wrote, with their workgroups given and from a buffer, where a
    /// kernel of no workgroups leaves its buffer as it was; then a kernel of wgpu's on the last one's.
    #[test]
    fn calls_run_in_their_order_among_wgpus() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let buffers: Vec<wgpu::Buffer> = (0..6).map(|i| gpu.weights(crate::gpu::bytes(&vec![i as f32 * 100.0; 256]))).collect();
        let args = gpu.buffer(60, BufferUsages::INDIRECT | BufferUsages::STORAGE | BufferUsages::COPY_DST);
        let words: Vec<u8> = (0..5u32).flat_map(|i| [if i == 3 { 0 } else { 4 }, 1, 1]).flat_map(|n: u32| n.to_le_bytes()).collect();
        gpu.load(&args, 0, &words);
        let mut maker = Maker::new(&gpu);
        let calls: Vec<Call> = (0..4).map(|i| maker.call(ADD, &[("BY", (i + 1) as f64)], true, &[&buffers[i], &buffers[i + 1]])).collect();
        let last = gpu.kernel(ADD, &[("BY", 0.5)]);
        let bind = gpu.bind(&last, &[&buffers[4], &buffers[5]]);
        for (from, want) in [(false, 10.5f32), (true, 10.5)] {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let list: Vec<(&Call, Groups)> = calls.iter().enumerate().map(|(i, c)| (c, if from { Groups::From(12 * i as u64) } else { Groups::Given([4, 1, 1]) })).collect();
            record(&gpu, &mut enc, &list, Some(&args));
            crate::gpu::run(&mut enc.begin_compute_pass(&Default::default()), &last, &bind, (4, 1));
            let mut got = vec![0f32; 256];
            gpu.finish(enc, &buffers[5], &gpu.staging(1024), &mut got);
            // With the workgroups from the buffer the fourth kernel runs on none: what the first list left there stays.
            assert!(got.iter().all(|&v| v == want), "{from}: {:?}", &got[..4]);
        }
        let of = |list: &[(&wgpu::Buffer, &wgpu::Buffer)]| after_barrier(&list.iter().map(|(a, b)| (vec![(*a).clone(), (*b).clone()], vec![false, true])).collect::<Vec<_>>());
        let [a, b, c, d] = [&buffers[0], &buffers[1], &buffers[2], &buffers[3]];
        assert_eq!(of(&[(a, b), (a, c), (b, d), (c, a)]), [false, false, true, false], "a barrier before a read of what was written, which serves the one after it");
        assert_eq!(of(&[(a, b), (c, d), (d, a)]), [false, false, true]);
        assert_eq!(of(&[(a, b), (c, a)]), [false, true], "a barrier before a write of what was read");
        // a to b to c to d, and beside it a to e: that one comes with the first of the others.
        let of = |list: &[(&wgpu::Buffer, &wgpu::Buffer)]| levels(&list.iter().map(|(a, b)| (vec![(*a).clone(), (*b).clone()], vec![false, true])).collect::<Vec<_>>());
        assert_eq!(of(&[(a, b), (b, c), (a, &buffers[4]), (c, d)]), [0, 2, 1, 3]);
    }
}
