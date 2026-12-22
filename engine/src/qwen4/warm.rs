//! The cache warm-up (`WarmUp`): a kernel that reads the next layer's first weights into the
//! card's cache while the GPU waits for the CPU's sum.

use super::*;

/// The cache warm-up. In a step the GPU waits in every layer, from the end of its VRAM experts
/// until the CPU's sum is there (never waiting, some 110 to 220 µs a layer), and the next layer's
/// kernels up to its picks then read some 70 MiB of fixed weights from VRAM, more than the card's
/// 64 MB cache holds. So in that wait one kernel reads the first WARM_MIB of the next layer's
/// weights in the order its kernels read them, and they find those in the cache (`kbench
/// warmstep`: read from it at some 1.6 TB/s against 537 GB/s from VRAM). A read that outlasts
/// the wait makes the next layer start late, so it stops itself once the CPU's part of the layer
/// is done: the CPU says so in a word of RAM before it sets its event (`done`), one workgroup
/// watches that word and tells the others through VRAM, and the others take the weights a chunk
/// at a time, in order, and look before each whether they are to stop. The word is in memory the
/// GPU does not cache (`Gpu::host_word`): in memory it caches, the watcher saw the word only
/// as it was when the read began (of the reads it stopped, 94% within their first 4 MiB, and
/// the others ran to their end however soon the CPU's sum came). It writes nothing that a
/// kernel computes with: every bit is the same whatever it reads, and with KEYHOLE_WARM=0 it is
/// not made. Only a step's or short run's layers have it (`encode_layer`), and the last layer
/// none: the output comes after it.
///
/// Measured on the code reply of record (never waiting, 200 tokens), against the same build with
/// KEYHOLE_WARM=0 in one job: the layers up to their picks 9.95 ms a token for 7.86, 45.8 tok/s
/// for 48.4; the reads 36 MiB a layer in 75 µs, two thirds of them stopped by the CPU's word.
/// Workgroups that read: 40 read 2.35 µs a MiB, 80 and 160 some 2.07; at 160 the watcher looks
/// at the word half as often, and 5 MiB are under way before its first look. At 320, each also
/// looking at the word in RAM when it began, a read of 1 MiB took 30 µs. With the head (`write`)
/// the code reply ran 53.9 tok/s with it and 54.5 without: a pass's checking run of 4 gained
/// 0.8 ms of the GPU, and the CPU spent 1.8 ms more encoding, as its pass is encoded for the run
/// and again for the step made after it (`ahead_for`). So a model with the head has none unless
/// KEYHOLE_WARM asks for it. With KEYHOLE_WARM=share, a run has it only while the CPU computes SHARE
/// of the picks or more (`Qwen4::warming`): where VRAM holds few experts, as a long context leaves
/// Qwen4-35B-A3B's (results/qwen4-35b.md, "The cache warm-up where VRAM holds few experts").
pub(super) struct WarmUp {
    pipes: Vec<ComputePipeline>,     // by how many buffers a layer's read binds (`warm_kernel`)
    binds: Vec<(usize, BindGroup)>,  // [layer l]: the read in layer l's wait, of layer l + 1's weights
    pub(super) state: Buffer,                   // [layer], WARM_STRIDE bytes apart: the next chunk, stopped, readers done, the watcher's polls
    word: *mut u32,                  // the CPU's word in RAM: how many layers of the run have had their CPU part
    chunks: Vec<u64>,                // [layer]: the chunks its read takes at most
    pub(super) staging: Option<Buffer>,         // with KEYHOLE_TIMES: `state` at a run's end, read with its logits (`tally`)
}

/// The warm-up's read at most, a layer, unless KEYHOLE_WARM=MIB says otherwise; its chunks; and
/// the bytes between two layers' state and plan.
pub(super) const WARM_MIB: u64 = 64;
const WARM_CHUNK: u64 = 256 * 8 * 16;
const WARM_STRIDE: u64 = 256;
/// The warm-up's workgroups that read, one a compute unit, and one more that watches the CPU's
/// word: 80 chunks under way, 2.5 MiB, so that a read stops some 5 µs after the word at most.
const WARM_GROUPS: u32 = 80;

/// The warm-up's kernel for a layer whose read binds `sources` buffers (`WarmUp`). `plan`: the
/// layer, the chunks to read, then each buffer's last chunk and one, counted from the first
/// buffer's first. Workgroup 0 watches the CPU's word until it says the layer's CPU part is done,
/// then sets `state[1]`; or until every other workgroup is done, or after POLLS looks. The others
/// take chunks in order (`state[0]`) until it says to stop or none is left, each of the 256
/// threads 8 vec4s of a chunk 4 KiB apart, and count themselves done (`state[2]`). The words read
/// are xored and written only if they come to one value, so that the compiler keeps the loads.
fn warm_kernel(sources: usize) -> String {
    let mut s = String::from(
        "const LANES = 256u;
const LOADS = 8u;
const POLLS = 1048576u;
@group(0) @binding(0) var<storage, read_write> state: array<atomic<u32>, 4>;
@group(0) @binding(1) var<storage, read> plan: array<u32, 64>;
@group(0) @binding(2) var<storage, read_write> word: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> sink: array<u32>;
",
    );
    for i in 0..sources {
        s += &format!("@group(0) @binding({}) var<storage, read> s{i}: array<vec4<u32>>;\n", 4 + i);
    }
    s += "
var<workgroup> chunk: u32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let layer = plan[0];
    let total = plan[1];
    if (group.x == 0u) {
        if (lane == 0u) {
            var polls = 0u;
            loop {
                if (atomicLoad(&word[0]) > layer) {
                    atomicStore(&state[1], 1u);
                    break;
                }
                if (atomicLoad(&state[2]) + 1u >= groups.x || polls >= POLLS) {
                    break;
                }
                polls++;
            }
            atomicStore(&state[3], polls);
        }
        return;
    }
    if (lane == 0u) {
        chunk = atomicAdd(&state[0], 1u);
    }
    var acc = vec4<u32>(0u);
    loop {
        let c = workgroupUniformLoad(&chunk);
        if (c >= total) {
            break;
        }
";
    for i in 0..sources {
        let first = if i == 0 { "0u".to_string() } else { format!("plan[{}]", 1 + i) };
        let open = if i == 0 { "        if" } else { " else if" };
        s += &format!("{open} (c < plan[{}]) {{\n            let at = (c - {first}) * LANES * LOADS + lane;\n            for (var k = 0u; k < LOADS; k++) {{\n                let j = at + k * LANES;\n                if (j < arrayLength(&s{i})) {{\n                    acc ^= s{i}[j];\n                }}\n            }}\n        }}", 2 + i);
    }
    s += "
        workgroupBarrier();
        if (lane == 0u) {
            var next = total;
            if (atomicLoad(&state[1]) == 0u) {
                next = atomicAdd(&state[0], 1u);
            }
            chunk = next;
        }
    }
    if (lane == 0u) {
        atomicAdd(&state[2], 1u);
    }
    if (all(acc == vec4<u32>(0x9e3779b9u))) {
        sink[0] = acc.x;
    }
}
";
    s
}

// Safety: `word` is written only by `begin` and `done`, which the run's own thread calls; the thread
// that makes the next runs' commands meanwhile (`Qwen4::step_inner`) only records them (`encode_start`,
// `encode`), which reads the pipelines and bind groups alone.
unsafe impl Sync for WarmUp {}

impl WarmUp {
    /// The warm-up of a model whose layers' kernels up to the picks read `reads` ([layer]: its
    /// buffers of weights in the order the kernels read them), the first `bytes` of each; None
    /// for none.
    pub(super) fn new(gpu: &Gpu, reads: &[Vec<Buffer>], bytes: u64) -> Option<WarmUp> {
        let layers = reads.len();
        if bytes < WARM_CHUNK || layers < 2 {
            return None;
        }
        let words = (WARM_STRIDE / 4) as usize;
        let (mut plan, mut chunks) = (vec![0u32; layers * words], vec![0; layers]);
        for l in 0..layers - 1 {
            let p = &mut plan[l * words..][..words];
            let mut end = 0;
            for (i, b) in reads[l + 1].iter().enumerate() {
                end += b.size().div_ceil(WARM_CHUNK);
                p[2 + i] = end as u32;
            }
            chunks[l] = end.min(bytes / WARM_CHUNK);
            (p[0], p[1]) = (l as u32, chunks[l] as u32);
        }
        let plan = gpu.weights(&plan.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        let state = gpu.storage(layers as u64 * WARM_STRIDE);
        let (word_buffer, word) = gpu.host_word(WARM_STRIDE);
        // Safety: the word is the host buffer's first 4 bytes, mapped for the program's life.
        let word = word as *mut u32;
        unsafe { word.write_volatile(0) };
        let sink = gpu.storage(16);
        let most = reads.iter().map(|r| r.len()).max().unwrap_or(0);
        let pipes: Vec<ComputePipeline> = (0..=most).map(|n| gpu.kernel(&warm_kernel(n), &[])).collect();
        fn at(b: &Buffer, offset: u64, size: u64) -> wgpu::BindingResource<'_> {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset, size: wgpu::BufferSize::new(size) })
        }
        let binds = (0..layers - 1)
            .map(|l| {
                let sources = &reads[l + 1];
                let mut entries = vec![at(&state, l as u64 * WARM_STRIDE, 16), at(&plan, l as u64 * WARM_STRIDE, WARM_STRIDE), word_buffer.as_entire_binding(), sink.as_entire_binding()];
                entries.extend(sources.iter().map(|b| at(b, 0, b.size() / 16 * 16)));
                let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
                let pipe = sources.len();
                (pipe, gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipes[pipe].get_bind_group_layout(0), entries: &entries }))
            })
            .collect();
        let staging = std::env::var_os("KEYHOLE_TIMES").map(|_| gpu.staging(state.size()));
        Some(WarmUp { pipes, binds, state, word, chunks, staging })
    }

    /// A run's commands begin: no layer's read has begun.
    pub(super) fn encode_start(&self, enc: &mut wgpu::CommandEncoder) {
        enc.clear_buffer(&self.state, 0, None);
    }

    /// Layer `l`'s read, of the next layer's weights, where its VRAM experts are done.
    pub(super) fn encode(&self, enc: &mut wgpu::CommandEncoder, l: usize) {
        if let Some((pipe, bind)) = self.binds.get(l) {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipes[*pipe]);
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups(WARM_GROUPS + 1, 1, 1);
        }
    }

    /// `encode_start` for a reel (reels.rs).
    pub(super) fn start_act(&self) -> crate::reel::Act {
        crate::reel::Act::Clear(self.state.clone())
    }

    /// `encode` for a reel: the read waits for the layer's VRAM experts, as wgpu has it wait, or runs `beside` them.
    pub(super) fn acts(&self, l: usize, beside: bool) -> Vec<crate::reel::Act> {
        use crate::reel::Act;
        self.binds.get(l).map_or(vec![], |(pipe, bind)| {
            let wait = (!beside).then_some(Act::After);
            wait.into_iter().chain([Act::Run(self.pipes[*pipe].clone(), bind.clone(), [WARM_GROUPS + 1, 1, 1])]).collect()
        })
    }

    /// Before a run's first submission: no layer of it has had its CPU part.
    pub(super) fn begin(&self) {
        // Safety: `word` is mapped for the program's life, and no read of a run before is running.
        unsafe { self.word.write_volatile(0) };
    }

    /// The CPU's part of layer `l` is done (before its event is set): layer `l`'s read stops.
    pub(super) fn done(&self, l: usize) {
        // Safety: as in `begin`; the GPU only reads the word.
        unsafe { self.word.write_volatile(l as u32 + 1) };
    }

    /// With KEYHOLE_TIMES, a run's `state` as `staging` had it (`Qwen4::step_inner`): of its
    /// layers' reads, the MiB they read, how many the CPU's word stopped, how many, the
    /// watcher's looks at the word, and the MiB of those it stopped.
    pub(super) fn tally(&self, back: &[u8]) -> [f64; 5] {
        let mut got = [0.0; 5];
        for (l, state) in back.chunks_exact(WARM_STRIDE as usize).take(self.binds.len()).enumerate() {
            let word = |i: usize| u32::from_le_bytes(state[4 * i..][..4].try_into().unwrap()) as u64;
            let mib = (word(0).min(self.chunks[l]) * WARM_CHUNK) as f64 / (1 << 20) as f64;
            let stopped = word(1) as f64;
            for (sum, x) in got.iter_mut().zip([mib, stopped, 1.0, word(3) as f64, mib * stopped]) {
                *sum += x;
            }
        }
        got
    }
}
