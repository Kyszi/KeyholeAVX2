//! Commands recorded once and given to the GPU again and again.
//!
//! wgpu's command buffers serve one submission. A written run of the model is some 2,000 dispatches whose commands
//! are the same for every run of its length (qwen4/encode.rs `Ahead`: what changes from run to run the kernels read
//! from buffers), so wgpu recorded the same commands anew for every pass, and kept 2 MiB of the driver's command
//! memory for every encoder it did it with. A `Reel` holds such a list in a command buffer of the engine's own (a
//! secondary one, which stays valid after a submission), and `play` has a wgpu encoder run it: wgpu's submission
//! still brings its own writes first, and knows when the work is done.
//!
//! wgpu 24 gives no raw handle of a pipeline, a bind group or a buffer. The engine makes the Vulkan device itself
//! (`Gpu::new`), so `watched` puts functions of its own in place of eight of the device's: each calls the driver's
//! and notes what it was given. So the engine knows which buffers a descriptor set binds, which of its bindings a
//! kernel may write (its SPIR-V says it of the others: NonWritable), and, while a tape runs on a thread (`taped`),
//! the pipeline, layout and set of every dispatch wgpu records there. The kernels are those wgpu made: none is
//! compiled again.
//!
//! wgpu knows nothing of what a reel runs. A reel begins and ends with a barrier over all memory, and within it a
//! kernel or copy waits for those before it only where it reads or writes what one of them wrote, or writes what one
//! read, by buffer and place (`Reeling::orders`). Every buffer must have been used through wgpu before a reel uses
//! it: one that wgpu has not seen used it would clear at its first use. And what a reel runs on must live as long as
//! the reel: it keeps the bind groups, which keep their buffers; the pipelines are the caller's to keep.
//!
//! Off unless KEYHOLE_RAW_RUNS=1. Measured on an RX 7900 GRE under Windows it wrote 2.4 to 2.6% faster, but there the GPU
//! was reset in each of three sessions once the context had passed 81,920 positions (KEYHOLE_KVRAM's cache in use), after
//! some 400 to 1,000 written runs; the same chat without it wrote on (results/qwen4-35b.md, "A pass's commands recorded
//! once and played again").

use crate::gpu::Gpu;
use ash::vk;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::sync::{Mutex, OnceLock};

/// Whether written runs go as reels (module documentation): with KEYHOLE_RAW_RUNS=1 alone. Otherwise they go through wgpu,
/// a run's commands made for it alone.
pub fn wanted() -> bool {
    asked(std::env::var("KEYHOLE_RAW_RUNS").ok().as_deref())
}

/// `wanted` by the switch's value.
fn asked(switch: Option<&str>) -> bool {
    switch.is_some_and(|v| !v.is_empty() && v != "0")
}

/// The driver's functions that `watched` stands before.
#[derive(Clone, Copy)]
struct Driver {
    module: vk::PFN_vkCreateShaderModule,
    pipelines: vk::PFN_vkCreateComputePipelines,
    update: vk::PFN_vkUpdateDescriptorSets,
    pipeline: vk::PFN_vkCmdBindPipeline,
    sets: vk::PFN_vkCmdBindDescriptorSets,
    dispatch: vk::PFN_vkCmdDispatch,
    copy: vk::PFN_vkCmdCopyBuffer,
    fill: vk::PFN_vkCmdFillBuffer,
}

impl Driver {
    /// Where they are, to tell another device's from the first one's.
    fn at(&self) -> [usize; 8] {
        [self.module as usize, self.pipelines as usize, self.update as usize, self.pipeline as usize, self.sets as usize, self.dispatch as usize, self.copy as usize, self.fill as usize]
    }
}

static DRIVER: OnceLock<Driver> = OnceLock::new();

/// A place of a buffer: from a byte on, up to another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub buffer: vk::Buffer,
    pub from: u64,
    pub to: u64,
}

impl Place {
    fn meets(&self, other: &Place) -> bool {
        self.buffer == other.buffer && self.from < other.to && other.from < self.to
    }
}

/// What the device was given since it was made: by module and by pipeline the bindings of group 0 a kernel may write
/// (a bit each), and by descriptor set the places it binds.
#[derive(Default)]
struct Noted {
    modules: HashMap<vk::ShaderModule, u64>,
    kernels: HashMap<vk::Pipeline, u64>,
    sets: HashMap<vk::DescriptorSet, Vec<(u32, Place)>>,
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

fn noted<R>(f: impl FnOnce(&mut Noted) -> R) -> R {
    f(NOTED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Noted::default))
}

/// A dispatch as wgpu recorded it.
#[derive(Clone, Copy, Debug)]
pub struct Ran {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
    groups: [u32; 3],
}

/// A copy between two buffers as wgpu recorded it.
#[derive(Clone, Copy, Debug)]
pub struct Copied {
    from: vk::Buffer,
    to: vk::Buffer,
    region: vk::BufferCopy,
}

/// What a thread's commands were while its tape ran.
#[derive(Default)]
pub struct Tape {
    now: (vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet),
    pub ran: Vec<Ran>,
    pub copied: Vec<Copied>,
    pub cleared: Vec<Place>,
}

thread_local! {
    static TAPE: RefCell<Option<Tape>> = const { RefCell::new(None) };
}

fn onto_tape(f: impl FnOnce(&mut Tape)) {
    TAPE.with(|t| {
        if let Some(t) = t.borrow_mut().as_mut() {
            f(t)
        }
    })
}

/// What wgpu records on this thread while `f` runs.
fn taped(f: impl FnOnce()) -> Tape {
    TAPE.with(|t| *t.borrow_mut() = Some(Tape::default()));
    f();
    TAPE.with(|t| t.borrow_mut().take()).expect("the tape that was started")
}

fn driver() -> &'static Driver {
    DRIVER.get().expect("a watched device's functions")
}

unsafe extern "system" fn module(device: vk::Device, info: *const vk::ShaderModuleCreateInfo<'_>, allocator: *const vk::AllocationCallbacks<'_>, made: *mut vk::ShaderModule) -> vk::Result {
    let result = (driver().module)(device, info, allocator, made);
    if result == vk::Result::SUCCESS {
        let words = std::slice::from_raw_parts((*info).p_code, (*info).code_size / 4);
        noted(|n| n.modules.insert(*made, writes(words)));
    }
    result
}

unsafe extern "system" fn pipelines(device: vk::Device, cache: vk::PipelineCache, count: u32, infos: *const vk::ComputePipelineCreateInfo<'_>, allocator: *const vk::AllocationCallbacks<'_>, made: *mut vk::Pipeline) -> vk::Result {
    let result = (driver().pipelines)(device, cache, count, infos, allocator, made);
    if result == vk::Result::SUCCESS {
        noted(|n| {
            for i in 0..count as usize {
                let writes = n.modules.get(&(*infos.add(i)).stage.module).copied().unwrap_or(!0);
                n.kernels.insert(*made.add(i), writes);
            }
        });
    }
    result
}

unsafe extern "system" fn update(device: vk::Device, count: u32, list: *const vk::WriteDescriptorSet<'_>, copies: u32, copied: *const vk::CopyDescriptorSet<'_>) {
    (driver().update)(device, count, list, copies, copied);
    if count == 0 {
        return;
    }
    let list = std::slice::from_raw_parts(list, count as usize);
    noted(|n| {
        // wgpu writes a set whole and in one call: what the handle bound before is gone.
        for w in list {
            n.sets.insert(w.dst_set, vec![]);
        }
        for w in list.iter().filter(|w| !w.p_buffer_info.is_null()) {
            for i in 0..w.descriptor_count as usize {
                let b = *w.p_buffer_info.add(i);
                let to = if b.range == vk::WHOLE_SIZE { u64::MAX } else { b.offset + b.range };
                n.sets.get_mut(&w.dst_set).expect("put there above").push((w.dst_binding, Place { buffer: b.buffer, from: b.offset, to }));
            }
        }
    });
}

unsafe extern "system" fn pipeline(commands: vk::CommandBuffer, point: vk::PipelineBindPoint, pipeline: vk::Pipeline) {
    onto_tape(|t| t.now.0 = pipeline);
    (driver().pipeline)(commands, point, pipeline)
}

unsafe extern "system" fn sets(commands: vk::CommandBuffer, point: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, count: u32, list: *const vk::DescriptorSet, offsets: u32, at: *const u32) {
    onto_tape(|t| {
        assert!(first == 0 && count == 1 && offsets == 0, "a kernel's bindings are in group 0");
        (t.now.1, t.now.2) = (layout, *list);
    });
    (driver().sets)(commands, point, layout, first, count, list, offsets, at)
}

unsafe extern "system" fn dispatch(commands: vk::CommandBuffer, x: u32, y: u32, z: u32) {
    onto_tape(|t| t.ran.push(Ran { pipeline: t.now.0, layout: t.now.1, set: t.now.2, groups: [x, y, z] }));
    (driver().dispatch)(commands, x, y, z)
}

unsafe extern "system" fn copy(commands: vk::CommandBuffer, from: vk::Buffer, to: vk::Buffer, count: u32, regions: *const vk::BufferCopy) {
    onto_tape(|t| {
        assert!(count == 1, "a copy of one region");
        t.copied.push(Copied { from, to, region: *regions });
    });
    (driver().copy)(commands, from, to, count, regions)
}

unsafe extern "system" fn fill(commands: vk::CommandBuffer, buffer: vk::Buffer, from: vk::DeviceSize, bytes: vk::DeviceSize, word: u32) {
    onto_tape(|t| {
        assert!(word == 0 && bytes != vk::WHOLE_SIZE, "a buffer cleared, its bytes given");
        t.cleared.push(Place { buffer, from, to: from + bytes });
    });
    (driver().fill)(commands, buffer, from, bytes, word)
}

/// The bindings of group 0 that a kernel's SPIR-V may write, a bit each: its storage buffers but those it names
/// NonWritable. Every bit where the words are not understood.
fn writes(words: &[u32]) -> u64 {
    const NON_WRITABLE: u32 = 24;
    const BINDING: u32 = 33;
    const STORAGE_BUFFER: u32 = 12;
    let (mut binding, mut fixed, mut storage) = (HashMap::new(), vec![], vec![]);
    let mut at = 5; // past the header
    while at < words.len() {
        let (code, count) = (words[at] & 0xffff, (words[at] >> 16) as usize);
        if count == 0 || at + count > words.len() {
            return !0;
        }
        match code {
            71 if words[at + 2] == BINDING => drop(binding.insert(words[at + 1], words[at + 3])), // OpDecorate
            71 if words[at + 2] == NON_WRITABLE => fixed.push(words[at + 1]),
            59 if words[at + 3] == STORAGE_BUFFER => storage.push(words[at + 2]), // OpVariable
            _ => {}
        }
        at += count;
    }
    storage.iter().filter(|v| !fixed.contains(v)).filter_map(|v| binding.get(v)).fold(0, |bits, &b| if b < 64 { bits | 1 << b } else { !0 })
}

/// `raw` with the engine's functions before eight of the driver's (module documentation); `raw` as it is where another
/// device of this process has other functions than the first one's, which then runs no reels.
pub fn watched(instance: &ash::Instance, raw: ash::Device) -> (ash::Device, bool) {
    let f = raw.fp_v1_0();
    let own = Driver { module: f.create_shader_module, pipelines: f.create_compute_pipelines, update: f.update_descriptor_sets, pipeline: f.cmd_bind_pipeline, sets: f.cmd_bind_descriptor_sets, dispatch: f.cmd_dispatch, copy: f.cmd_copy_buffer, fill: f.cmd_fill_buffer };
    if DRIVER.get_or_init(|| own).at() != own.at() {
        return (raw, false);
    }
    let handle = raw.handle();
    let load = |name: &CStr| -> *const c_void {
        match name.to_bytes() {
            b"vkCreateShaderModule" => module as vk::PFN_vkCreateShaderModule as *const c_void,
            b"vkCreateComputePipelines" => pipelines as vk::PFN_vkCreateComputePipelines as *const c_void,
            b"vkUpdateDescriptorSets" => update as vk::PFN_vkUpdateDescriptorSets as *const c_void,
            b"vkCmdBindPipeline" => pipeline as vk::PFN_vkCmdBindPipeline as *const c_void,
            b"vkCmdBindDescriptorSets" => sets as vk::PFN_vkCmdBindDescriptorSets as *const c_void,
            b"vkCmdDispatch" => dispatch as vk::PFN_vkCmdDispatch as *const c_void,
            b"vkCmdFillBuffer" => fill as vk::PFN_vkCmdFillBuffer as *const c_void,
            b"vkCmdCopyBuffer" => copy as vk::PFN_vkCmdCopyBuffer as *const c_void,
            // Safety: the device is the instance's, and the name one of Vulkan's own.
            _ => unsafe { instance.get_device_proc_addr(handle, name.as_ptr()) }.map_or(std::ptr::null(), |f| f as *const c_void),
        }
    };
    // Safety: every function is the device's own, or one above of the same type that calls it.
    (unsafe { ash::Device::load_with(load, handle) }, true)
}

/// A step of a reel, in order.
pub enum Act {
    /// A kernel on its bindings, with its workgroups.
    Run(wgpu::ComputePipeline, wgpu::BindGroup, [u32; 3]),
    /// Bytes from a place of a buffer to a place of another.
    Copy(wgpu::Buffer, u64, wgpu::Buffer, u64, u64),
    /// A buffer's every byte zeroed.
    Clear(wgpu::Buffer),
    /// The next kernel or copy waits for all before it, whatever it reads.
    After,
    /// The GPU sets the event once all before is done, what it wrote into the CPU's memory seen there (`Gpu::signal_cpu_written`).
    Signal(vk::Event),
    /// The GPU waits until the CPU sets the event, and then sees what the CPU wrote (`Gpu::wait_for_cpu_kernels`).
    Wait(vk::Event),
    /// The GPU's clock into a place of the pool once all before is done; the pool's places emptied first where given (`Gpu::stamp`).
    Stamp(vk::QueryPool, u32, Option<u32>),
    /// The pool's places into their room in RAM (`Gpu::copy_stamps`): the pool, the places, the room, its event.
    Stamps(vk::QueryPool, u32, vk::Buffer, vk::Event),
}

/// The command pool all of a device's reels are in, made with the first: the driver gives a pool memory in blocks of
/// megabytes, and a reel fills a part of one. It is locked while a reel is recorded or freed.
// shortcut: never destroyed, like the events.
pub type Pool = std::sync::Arc<Mutex<Option<vk::CommandPool>>>;

/// Commands that may be given to the GPU any number of times (`play`), one after another.
pub struct Reel {
    raw: ash::Device,
    pool: Pool,
    commands: vk::CommandBuffer,
    /// Its kernels and copies, and the barriers before them.
    pub counts: [usize; 2],
    _kept: Vec<wgpu::BindGroup>,
    _copied: Vec<wgpu::Buffer>,
    _device: wgpu::Device, // the raw device's owner, which must outlive the pool
}

// Safety: the pool is locked by whoever uses it, and a command buffer is used by the thread that has its reel alone.
unsafe impl Send for Reel {}

impl Drop for Reel {
    /// The GPU must be done with it: whoever drops a reel has waited (qwen4/twin.rs `afresh`).
    fn drop(&mut self) {
        let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = *pool {
            unsafe { self.raw.free_command_buffers(pool, &[self.commands]) }
        }
    }
}

const KERNELS: vk::PipelineStageFlags = vk::PipelineStageFlags::COMPUTE_SHADER;
const COPIES: vk::PipelineStageFlags = vk::PipelineStageFlags::TRANSFER;

/// A reel as it is recorded: what the kernels and copies since the last barrier read and wrote, and by which stages.
struct Reeling<'a> {
    raw: &'a ash::Device,
    commands: vk::CommandBuffer,
    read: Vec<Place>,
    written: Vec<Place>,
    stages: vk::PipelineStageFlags,
    after: bool, // the next one waits (`Act::After`)
    every: bool, // a barrier before every one, to compare (KEYHOLE_RAW_BARRIERS=every)
    counts: [usize; 2],
}

impl Reeling<'_> {
    fn barrier(&mut self, from: (vk::PipelineStageFlags, vk::AccessFlags), to: (vk::PipelineStageFlags, vk::AccessFlags)) {
        let over = vk::MemoryBarrier::default().src_access_mask(from.1).dst_access_mask(to.1);
        unsafe { self.raw.cmd_pipeline_barrier(self.commands, from.0, to.0, vk::DependencyFlags::empty(), &[over], &[], &[]) };
    }

    /// Before a kernel or copy (`stage`) that reads and writes these places: a barrier if it reads or writes what one
    /// since the last barrier wrote, or writes what one read.
    fn orders(&mut self, stage: vk::PipelineStageFlags, read: &[Place], written: &[Place]) {
        let met = |list: &[Place], places: &[Place]| places.iter().any(|p| list.iter().any(|q| p.meets(q)));
        if (self.every || std::mem::take(&mut self.after)) && !self.stages.is_empty() || met(&self.written, read) || met(&self.written, written) || met(&self.read, written) {
            let access = |s: vk::PipelineStageFlags, kernels: vk::AccessFlags, copies: vk::AccessFlags| {
                let a = if s.contains(KERNELS) { kernels } else { vk::AccessFlags::empty() };
                if s.contains(COPIES) { a | copies } else { a }
            };
            let to = KERNELS | COPIES; // what comes after the next one is ordered by this barrier too
            let wrote = access(self.stages, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::TRANSFER_WRITE);
            let sees = access(to, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::UNIFORM_READ, vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
            self.barrier((self.stages, wrote), (to, sees));
            self.counts[1] += 1;
            (self.read.clear(), self.written.clear());
            self.stages = vk::PipelineStageFlags::empty();
        }
        self.read.extend(read);
        self.written.extend(written);
        self.stages |= stage;
        self.counts[0] += 1;
    }
}

impl Gpu {
    /// `acts` as a reel (module documentation). None where this device's functions are not watched.
    pub fn reel(&self, acts: Vec<Act>) -> Option<Reel> {
        if !self.reels {
            return None;
        }
        // wgpu records every kernel and copy once, into an encoder that is dropped: the tape has their handles.
        let tape = taped(|| {
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for act in &acts {
                    if let Act::Run(kernel, bind, [x, y, z]) = act {
                        pass.set_pipeline(kernel);
                        pass.set_bind_group(0, bind, &[]);
                        pass.dispatch_workgroups(*x, *y, *z);
                    }
                }
            }
            for act in &acts {
                match act {
                    Act::Copy(from, at, to, to_at, bytes) => enc.copy_buffer_to_buffer(from, *at, to, *to_at, *bytes),
                    Act::Clear(buffer) => enc.clear_buffer(buffer, 0, None),
                    _ => {}
                }
            }
            drop(enc.finish()); // records the pass now, on this thread
        });
        let of = |kind: fn(&Act) -> bool| acts.iter().filter(|a| kind(a)).count();
        let given = (of(|a| matches!(a, Act::Run(..))), of(|a| matches!(a, Act::Copy(..))), of(|a| matches!(a, Act::Clear(..))));
        assert_eq!((tape.ran.len(), tape.copied.len(), tape.cleared.len()), given, "the tape has every kernel, copy and clear");
        let raw = self.raw();
        // Safety: the handles are the device's own; the command buffer is this function's until it is ended.
        let mut pool = self.reel_pool.lock().unwrap_or_else(|e| e.into_inner());
        let commands = unsafe {
            let pool = *pool.get_or_insert_with(|| raw.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(0), None).expect("the reels' command pool"));
            let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::SECONDARY).command_buffer_count(1);
            let commands = raw.allocate_command_buffers(&info).expect("a reel's command buffer")[0];
            let inherits = vk::CommandBufferInheritanceInfo::default();
            // A run may be submitted before the queue has retired the one before it, whose last event came first.
            let info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE).inheritance_info(&inherits);
            raw.begin_command_buffer(commands, &info).expect("beginning a reel");
            commands
        };
        let all = (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_WRITE);
        let sees = (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let every = std::env::var_os("KEYHOLE_RAW_BARRIERS").is_some_and(|v| v == "every");
        let mut r = Reeling { raw: &raw, commands, read: vec![], written: vec![], stages: vk::PipelineStageFlags::empty(), after: false, every, counts: [0; 2] };
        r.barrier(all, sees);
        let (mut ran, mut copied, mut cleared) = (tape.ran.iter(), tape.copied.iter(), tape.cleared.iter());
        let mut now = (vk::Pipeline::null(), vk::PipelineLayout::null(), vk::DescriptorSet::null());
        let host = vk::PipelineStageFlags::HOST;
        for act in &acts {
            unsafe {
                match act {
                    Act::Run(..) => {
                        let k = ran.next().expect("counted above");
                        let (mut read, mut written) = (vec![], vec![]);
                        noted(|n| {
                            let writes = n.kernels.get(&k.pipeline).copied().unwrap_or(!0);
                            for (binding, place) in n.sets.get(&k.set).expect("a set the device was given") {
                                if writes >> binding & 1 == 1 { &mut written } else { &mut read }.push(*place);
                            }
                        });
                        r.orders(KERNELS, &read, &written);
                        if now.0 != k.pipeline {
                            raw.cmd_bind_pipeline(commands, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                        }
                        if (now.1, now.2) != (k.layout, k.set) {
                            raw.cmd_bind_descriptor_sets(commands, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &[k.set], &[]);
                        }
                        now = (k.pipeline, k.layout, k.set);
                        raw.cmd_dispatch(commands, k.groups[0], k.groups[1], k.groups[2]);
                    }
                    Act::Copy(..) => {
                        let c = copied.next().expect("counted above");
                        let place = |buffer: vk::Buffer, from: u64| Place { buffer, from, to: from + c.region.size };
                        r.orders(COPIES, &[place(c.from, c.region.src_offset)], &[place(c.to, c.region.dst_offset)]);
                        raw.cmd_copy_buffer(commands, c.from, c.to, &[c.region]);
                    }
                    Act::Clear(..) => {
                        let c = *cleared.next().expect("counted above");
                        r.orders(COPIES, &[], &[c]);
                        raw.cmd_fill_buffer(commands, c.buffer, c.from, c.to - c.from, 0);
                    }
                    Act::After => r.after = true,
                    Act::Signal(event) => {
                        r.barrier((KERNELS | COPIES, vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE), (host, vk::AccessFlags::HOST_READ));
                        raw.cmd_set_event(commands, *event, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
                    }
                    Act::Wait(event) => {
                        let sees = vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ;
                        let over = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::HOST_WRITE).dst_access_mask(sees);
                        raw.cmd_wait_events(commands, &[*event], host, KERNELS | COPIES, &[over], &[], &[]);
                    }
                    Act::Stamp(pool, place, clear) => {
                        if let Some(count) = clear {
                            raw.cmd_reset_query_pool(commands, *pool, 0, *count);
                        }
                        raw.cmd_write_timestamp(commands, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *pool, *place);
                    }
                    Act::Stamps(pool, count, room, event) => {
                        raw.cmd_copy_query_pool_results(commands, *pool, 0, *count, *room, 0, 8, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT);
                        r.barrier((COPIES, vk::AccessFlags::TRANSFER_WRITE), (host, vk::AccessFlags::HOST_READ));
                        raw.cmd_set_event(commands, *event, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
                    }
                }
            }
        }
        r.barrier(all, sees);
        let counts = r.counts;
        unsafe { raw.end_command_buffer(commands) }.expect("ending a reel");
        drop(pool);
        let (mut kept, mut held) = (vec![], vec![]);
        for act in acts {
            match act {
                Act::Run(_, bind, _) => kept.push(bind),
                Act::Copy(from, _, to, _, _) => held.extend([from, to]),
                Act::Clear(buffer) => held.push(buffer),
                _ => {}
            }
        }
        Some(Reel { raw, pool: self.reel_pool.clone(), commands, counts, _kept: kept, _copied: held, _device: self.device.clone() })
    }

    /// At this point of `encoder` the GPU runs `reel`.
    pub fn play(&self, encoder: &mut wgpu::CommandEncoder, reel: &Reel) {
        self.record(encoder, |raw, commands| unsafe { raw.cmd_execute_commands(commands, &[reel.commands]) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADD: &str = "@group(0) @binding(0) var<storage, read> a: array<f32>;\n@group(0) @binding(1) var<storage, read_write> b: array<f32>;\noverride BY: f32;\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {\n    b[id.x] = a[id.x] + BY;\n}\n";

    /// A reel of kernels and a copy, played three times, each time on what the CPU wrote before it: the numbers of
    /// wgpu's own commands, with a barrier only where one kernel uses what another wrote.
    #[test]
    fn a_reel_plays_again_on_new_numbers() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        if !gpu.reels {
            eprintln!("not run: this device is not watched (KEYHOLE_RAW_RUNS=1 has it watched)");
            return;
        }
        let buffers: Vec<wgpu::Buffer> = (0..5).map(|_| gpu.weights(crate::gpu::bytes(&vec![0f32; 256]))).collect();
        let kernel = |by: f64| gpu.kernel(ADD, &[("BY", by)]);
        let run = |by: f64, from: usize, to: usize| {
            let k = kernel(by);
            let bind = gpu.bind(&k, &[&buffers[from], &buffers[to]]);
            (k, bind)
        };
        // 0 to 1 and 0 to 2 need nothing of each other; 1 to 3 waits for the first; the copy of 2 does not wait again.
        let runs = [run(1.0, 0, 1), run(2.0, 0, 2), run(4.0, 1, 3)];
        let mut acts: Vec<Act> = runs.iter().map(|(k, b)| Act::Run(k.clone(), b.clone(), [4, 1, 1])).collect();
        acts.push(Act::Copy(buffers[2].clone(), 0, buffers[4].clone(), 0, 1024));
        let reel = gpu.reel(acts).expect("a watched device's reel");
        assert_eq!(reel.counts, [4, 1], "three kernels and a copy, and one barrier");
        for given in [10f32, 20.0, 30.0] {
            gpu.queue.write_buffer(&buffers[0], 0, crate::gpu::bytes(&vec![given; 256]));
            for (at, want) in [(3, given + 5.0), (4, given + 2.0)] {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                gpu.play(&mut enc, &reel);
                let mut got = vec![0f32; 256];
                gpu.finish(enc, &buffers[at], &gpu.staging(1024), &mut got);
                assert!(got.iter().all(|&v| v == want), "{given} into {at}: {:?} for {want}", &got[..4]);
            }
        }
        gpu.wait();
    }

    /// Off unless the switch asks for them: they reset the GPU in long chats (module documentation).
    #[test]
    fn reels_are_off_unless_asked_for() {
        assert!(!asked(None) && !asked(Some("")) && !asked(Some("0")));
        assert!(asked(Some("1")));
    }

    /// A kernel's written bindings, from the words naga writes of it: the read one is not among them.
    #[test]
    fn a_kernels_words_say_what_it_writes() {
        let module = naga::front::wgsl::parse_str(&ADD.replace("override BY: f32;", "const BY = 1.0;")).unwrap();
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
        let words = naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None).unwrap();
        assert_eq!(writes(&words), 0b10);
        assert_eq!(writes(&[0; 9]), !0, "words not understood: every binding");
    }
}
