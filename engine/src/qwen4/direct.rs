//! The scratch's experts read from RAM by the GPU itself (`Direct`). The store's RAM is memory the
//! GPU reaches over its link (`gpu::Importer`), so an expert of a long piece that goes through the
//! scratch (batch.rs `scratch_plan`, `through_scratch`) is copied from its slot in RAM by the copy
//! engine (`Staged`) or read by a kernel, and laid out as the scratch holds it by that kernel
//! (`SPLIT`), where the main thread used to pack it into memory the GPU then copied from (`pack`):
//! 2.2 to 3.3 ms a piece-layer of 1,024 positions at a full context's experts, beside the CPU's
//! experts on the same thread (results/qwen-read.md, "A read where VRAM holds few experts";
//! results/qwen4-35b.md, "The scratch's experts from RAM without the CPU's packing").
//!
//! On unless KEYHOLE_SCRATCH_RAM=0, which turns it off to compare: then nothing of it runs. On, nothing is taken at the load
//! either, and no VRAM set aside: the driver's taking of the RAM costs a thread some 5 to 7 s, so
//! it begins only when a long piece first meets VRAM holding less than half of the experts
//! (`Qwen4::scratch_take`, `few_in_vram`; a third until 2026-12-13), on a thread of its own; the read goes on packing the scratch as before meanwhile, and the pieces after the
//! thread is done take the scratch's experts from RAM. A session that never reads a long prompt
//! takes nothing. The pairs of pieces that
//! run beside the taking take 4 to 5% longer (some 0.25 s in all, once), and a reply written beside
//! it is 5% slower: taken more slowly, in smaller pieces with rests, the cost was spread thinner
//! but no smaller, and a read of 20,000 tokens ended before the taking; at a lower priority, or
//! held to one hardware thread, it was no smaller either (results/qwen4-35b.md, "The scratch's
//! RAM taken when a read first needs it").
//!
//! The scratch gets the bytes `pack` gives it, to the bit, and the same kernels compute from there:
//! at a given threshold every output is as before. The GPU reads a slot when it runs the copy or the
//! kernel, which may be some milliseconds after the CPU has gone on: the store writes nothing into a
//! slot the GPU may still read until an event says it has (`Store::gpu_reading`). Which expert takes
//! which slot is as it was, so RAM holds what it held; only a write into such a slot waits. A long
//! piece's scratch is laid out among the indexer's scores before its layer's VRAM experts, so that
//! the GPU reads RAM within some milliseconds of the picks.
//!
//! IQ4_NL experts as the file has them (`SPLIT`), and the K-quant files' experts (`KSPLIT`: IQ4_XS,
//! Q4_K, Q5_K in blocks of whole words, Q6_K's blocks of 210 bytes two at a time; every layer of
//! unsloth's files; `KEYHOLE_SCRATCH_Q6K=0` leaves a layer with Q6_K's packed as before); the 8-bit
//! file's, the 3-bit form's and experts from another file are packed as before (`Store::ram_pieces`).
//! And only where RAM holds three quarters of the model's experts or more (Qwen4-35B-A3B's at 16 GB,
//! where this was measured): Flash-Next's scratch is packed as before. Windows lets the GPU take
//! about half of the PC's RAM as its own: the store's RAM is
//! taken in pieces of a GiB from its first byte until RAM_GB or the driver's refusal, and an expert
//! in a slot past them is packed as before.

use super::*;

/// GB of the store's RAM the GPU takes at most: the driver of this PC's card took 16.1 GB of a 24 GB
/// store before it refused a piece (a measurement of 2026-11-30 that took RAM for the moves), and the
/// engine's own memory in RAM for the GPU counts against the same half of RAM.
const RAM_GB: f64 = 14.0;
/// Bytes of RAM the driver must still give after a piece is taken, for the host buffers made
/// later (a run's checkpoints, 118 MB each and eight at most; a queue's writes): a GiB.
const HOST_MARGIN: u64 = 1 << 30;

/// The kernel: an expert's three matrices from a piece of RAM, as the model file has them (each
/// block of 32 weights two bytes of scale, then sixteen of weights), into its slot of the scratch
/// as `kernels::split` lays a matrix out (all the bodies, then all the heads). A workgroup takes 64
/// pairs of blocks, nine whole words of the file's form each; z is the matrix. `at`: the word of the
/// piece where each matrix starts (x, y, z) and the word of the scratch where the slot starts (w).
/// The workgroup reads its 576 words of RAM a word a thread, so that each read of the wave is 256
/// bytes in a row over the card's link, and writes its bodies and heads so too: a thread that read
/// its own nine words, 36 bytes from its neighbour's, laid the chat prompt's scratch out at about
/// half the rate the copy from packed memory had (the GPU's clock, 4.2 ms a pair-layer for 2.4).
const SPLIT: &str = r#"
override PAIRS: u32; // pairs of blocks in a matrix: nine words of it in either form

@group(0) @binding(0) var<storage, read> ram: array<u32>;
@group(0) @binding(1) var<storage, read_write> to: array<u32>;
@group(0) @binding(2) var<uniform> at: vec4<u32>;

var<workgroup> words: array<u32, 576>; // the workgroup's pairs: as the file has them, then as laid out

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = 64u * group.x; // the workgroup's first pair
    let pairs = min(64u, PAIRS - first);
    let src = at[group.z] + 9u * first;
    for (var k = 0u; k < 9u; k++) {
        let i = lane + 64u * k;
        if (i < 9u * pairs) {
            words[i] = ram[src + i];
        }
    }
    workgroupBarrier();
    var w: array<u32, 9>;
    for (var i = 0u; i < 9u; i++) {
        w[i] = words[9u * lane + i];
    }
    workgroupBarrier();
    // The first block's body is bytes 2 to 17 of the nine words, the second's bytes 20 to 35;
    // their heads are bytes 0 and 1 and bytes 18 and 19.
    let body = 8u * lane;
    words[body] = (w[0] >> 16u) | (w[1] << 16u);
    words[body + 1u] = (w[1] >> 16u) | (w[2] << 16u);
    words[body + 2u] = (w[2] >> 16u) | (w[3] << 16u);
    words[body + 3u] = (w[3] >> 16u) | (w[4] << 16u);
    words[body + 4u] = w[5];
    words[body + 5u] = w[6];
    words[body + 6u] = w[7];
    words[body + 7u] = w[8];
    words[512u + lane] = (w[0] & 0xffffu) | (w[4] & 0xffff0000u);
    workgroupBarrier();
    let matrix = at.w + group.z * 9u * PAIRS;
    for (var k = 0u; k < 8u; k++) {
        let i = lane + 64u * k;
        if (i < 8u * pairs) {
            to[matrix + 8u * first + i] = words[i];
        }
    }
    if (lane < pairs) {
        to[matrix + 8u * PAIRS + first + lane] = words[512u + lane];
    }
}
"#;

/// The kernel for the K-quant files' experts: an expert's three matrices, each as the file has it
/// (whole blocks of 256 weights), into its slot of the scratch as kquant_kernels::pack_expert lays
/// it out. A packing VRAM holds as the file does (Q4_K, Q5_K) is copied word for word; IQ4_XS's is
/// split as kquant_kernels::pack splits it: each block's 32 words of codes (bytes 8 to 135) to the
/// matrix's first part, its first two words (d and the scales) to its second, block after block.
/// Q6_K's blocks of 210 bytes are whole words two at a time (105 words): each block's first 208
/// bytes (52 words; the second block's begin half a word in, so each is two halves) to the first
/// part, its d (the last two bytes) to the second, the two of a pair in one word. A workgroup takes
/// 16 blocks of a matrix (z), reads their words in order and writes them in order. `at`: the first
/// word of each matrix in `ram` (src) and of its place in `to` (dst); each matrix's form (form.xyz:
/// a block's words, or a pair's for Q6_K, and from bit 16 how it is laid out: 0 as stored, 1
/// IQ4_XS's split, 2 Q6_K's), and a matrix's blocks (form.w).
const KSPLIT: &str = r#"
const BLOCKS: u32 = 16u; // blocks a workgroup takes

struct At {
    src: vec4<u32>,
    dst: vec4<u32>,
    form: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> ram: array<u32>;
@group(0) @binding(1) var<storage, read_write> to: array<u32>;
@group(0) @binding(2) var<uniform> at: At;

var<workgroup> words: array<u32, 840>; // 16 blocks of Q6_K, 105 words a pair (of IQ4_XS 34 words a block)

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let z = group.z;
    let width = at.form[z] & 0xffffu;
    let how = at.form[z] >> 16u;
    let blocks = at.form.w;
    let first = BLOCKS * group.x; // the workgroup's first block
    let count = min(BLOCKS, blocks - first);
    if (how == 2u) {
        // Q6_K, a pair of blocks at a time: `first` and `count` are even (KqLayer::of).
        let pairs = count / 2u;
        let src = at.src[z] + width * (first / 2u);
        for (var k = 0u; k < 14u; k++) {
            let i = lane + 64u * k;
            if (i < 105u * pairs) {
                words[i] = ram[src + i];
            }
        }
        workgroupBarrier();
        let bodies = at.dst[z] + 52u * first;
        for (var k = 0u; k < 13u; k++) {
            let i = lane + 64u * k;
            if (i < 52u * count) {
                let b = i / 52u;
                let w = 105u * (b / 2u) + i % 52u;
                if (b % 2u == 0u) {
                    to[bodies + i] = words[w];
                } else {
                    to[bodies + i] = (words[w + 52u] >> 16u) | (words[w + 53u] << 16u);
                }
            }
        }
        if (lane < pairs) {
            let tails = at.dst[z] + 52u * blocks + first / 2u;
            to[tails + lane] = (words[105u * lane + 52u] & 0xffffu) | (words[105u * lane + 104u] & 0xffff0000u);
        }
        return;
    }
    let src = at.src[z] + width * first;
    if (how == 0u) {
        let dst = at.dst[z] + width * first;
        for (var k = 0u; 64u * k < width * BLOCKS; k++) {
            let i = lane + 64u * k;
            if (i < width * count) {
                to[dst + i] = ram[src + i];
            }
        }
        return;
    }
    for (var k = 0u; k < 9u; k++) {
        let i = lane + 64u * k;
        if (i < 34u * count) {
            words[i] = ram[src + i];
        }
    }
    workgroupBarrier();
    let bodies = at.dst[z] + 32u * first;
    for (var k = 0u; k < 8u; k++) {
        let i = lane + 64u * k;
        if (i < 32u * count) {
            to[bodies + i] = words[34u * (i / 32u) + 2u + i % 32u];
        }
    }
    let tails = at.dst[z] + 32u * blocks + 2u * first;
    if (lane < 2u * count) {
        to[tails + lane] = words[34u * (lane / 2u) + lane % 2u];
    }
}
"#;

/// How the kernel lays an expert out: IQ4_NL's matrices (`SPLIT`, its pairs of blocks a matrix and a
/// matrix's bytes, every layer alike), or the K-quants' (`KSPLIT`, by layer: None for a layer whose
/// packings it does not take).
enum Lays {
    Iq4nl { pairs: u32, matrix: usize },
    Kq(Vec<Option<KqLayer>>),
}

/// What `KSPLIT` needs of a layer whose experts it lays out: `At::form`, each matrix's bytes in the
/// file (in RAM, and in a room one after the other), and the byte of each one's place in a slot of
/// the scratch (kquant_kernels::Layout: gate, up after gate's place, down after up's).
#[derive(Clone, Copy)]
struct KqLayer {
    form: [u32; 4],
    sizes: [usize; 3],
    places: [usize; 3],
}

impl KqLayer {
    /// The layer's, where every matrix's packing comes in blocks of whole words (IQ4_XS's split,
    /// Q4_K's and Q5_K's as stored) or of whole words two at a time (Q6_K's split, in matrices of
    /// a multiple of 8 blocks) and its layout in VRAM takes no more bytes than the file and pads
    /// nothing, so that the kernel writes every byte `pack_expert` writes. Q6_K's only with
    /// KEYHOLE_SCRATCH_Q6K unset or not 0.
    fn of(kinds: [crate::kquants::Kq; 3], sizes: [usize; 3], cols: usize, ff: usize) -> Option<KqLayer> {
        use crate::kquants::Kq;
        let blocks = ff * cols / 256;
        let q6k = std::env::var_os("KEYHOLE_SCRATCH_Q6K").map_or(true, |v| v != "0");
        let form = |kq: Kq| match kq {
            Kq::Iq4xs => Some(34 | 1 << 16),
            Kq::Q4k | Kq::Q5k => Some(kq.block_bytes() as u32 / 4),
            Kq::Q6k => (q6k && blocks % 8 == 0).then_some(105 | 2 << 16),
            _ => None, // the kernel does not lay these out: their experts are packed as before
        };
        let [gate, up, down] = [form(kinds[0])?, form(kinds[1])?, form(kinds[2])?];
        let layout = crate::kquant_kernels::Layout::new(cols, ff, kinds);
        let exact = (0..3).all(|part| sizes[part] == blocks * kinds[part].block_bytes() && crate::kquant_kernels::vram_bytes(kinds[part], ff, cols) == sizes[part] && sizes[part] % 16 == 0);
        (exact && layout.bytes() == sizes.iter().sum::<usize>()).then_some(KqLayer { form: [gate, up, down, blocks as u32], sizes, places: [0, 16 * layout.gate, 32 * layout.gate] })
    }
}

impl Lays {
    /// Bytes of an expert's `at` in the kernel's table.
    fn at_bytes(&self) -> u64 {
        match self {
            Lays::Iq4nl { .. } => 16,
            Lays::Kq(_) => 48,
        }
    }

    /// Bytes of each matrix of an expert of layer `l` as the file has them.
    fn sizes(&self, l: usize) -> [usize; 3] {
        match self {
            Lays::Iq4nl { matrix, .. } => [*matrix; 3],
            Lays::Kq(layers) => layers[l].expect("a layer the kernel lays out").sizes,
        }
    }

    /// The `at` of an expert of layer `l`: the word where each of its matrices starts in what the
    /// kernel reads (`src`), and the word of the scratch where its slot starts.
    fn at(&self, l: usize, src: [usize; 3], slot: usize) -> Vec<u8> {
        let words: Vec<u32> = match self {
            Lays::Iq4nl { .. } => vec![src[0] as u32, src[1] as u32, src[2] as u32, slot as u32],
            Lays::Kq(layers) => {
                let k = layers[l].expect("a layer the kernel lays out");
                let dst = k.places.map(|place| (slot + place / 4) as u32);
                src.map(|w| w as u32).into_iter().chain([0]).chain(dst).chain([0]).chain(k.form).collect()
            }
        };
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// The kernel's workgroups for a matrix (x).
    fn groups(&self) -> u32 {
        match self {
            Lays::Iq4nl { pairs, .. } => pairs.div_ceil(64),
            Lays::Kq(layers) => layers.iter().flatten().next().map_or(0, |k| k.form[3].div_ceil(16)),
        }
    }
}

/// Experts a run's copy-engine room holds (`Staged`), 99 MB of VRAM each for Qwen4-35B-A3B's: a long
/// piece's scratch at a full context's experts takes some 30 a layer from 32 positions on
/// (results/qwen-read.md, "A read where VRAM holds few experts"), more from a lower threshold
/// (SCRATCH_FROM_COPIED); a layer's others are laid out from RAM by the kernel. The chat prompt read
/// at 971.80 tok/s with rooms of 56 from 24 positions, 908.75 with rooms of 32 (results/qwen4-35b.md).
pub(super) const STAGED: usize = 56;

/// The copy engine's part (`Gpu::dma`): it copies a long piece's scratch experts from the store's RAM
/// into VRAM of each run's own as the file has them, beside the kernels of wgpu's queue, and the
/// kernel lays them out from there; so the queue spends no time on the card's link for them, and
/// RAM's slots are read within some milliseconds of the picks. A thread waits for each copy and sets
/// the run's event, which the queue waits for before the kernel (`Gpu::wait_for_copies`).
struct Staged {
    dma: crate::gpu::Dma,
    rooms: [(Buffer, vk::Buffer, vk::DeviceMemory); 2], // [run]: STAGED experts as the file has them
    binds: [BindGroup; 2],                              // [run]: the kernel from there into the indexer's scores
    done: [vk::Event; 2],                               // [run]: set once its copies are in VRAM
    copies: Option<std::sync::mpsc::Sender<(crate::gpu::Copying, vk::Event)>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Staged {
    /// The copy engine's rooms, their kernel's bindings (`bind`) and the thread that waits for
    /// their copies: None where there is no copy engine (KEYHOLE_DMA=0) or VRAM has no room.
    fn new(gpu: &Gpu, one: usize, bind: impl Fn(&Buffer) -> BindGroup) -> Option<Staged> {
        let dma = gpu.dma.clone()?;
        let rooms = match [0, 1].map(|_| gpu.vram_raw((STAGED * one) as u64)) {
            [Some(a), Some(b)] => [a, b],
            rooms => {
                // Only where VRAM has no room for both: the GPU may still clear the one made.
                for (buffer, _, memory) in rooms.into_iter().flatten() {
                    drop(buffer);
                    gpu.wait();
                    gpu.free(memory);
                }
                return None;
            }
        };
        let binds = [0, 1].map(|who| bind(&rooms[who].0));
        let done = [gpu.event(), gpu.event()];
        let (copies, waiting) = std::sync::mpsc::channel::<(crate::gpu::Copying, vk::Event)>();
        let (engine, raw) = (dma.clone(), gpu.raw());
        let thread = std::thread::spawn(move || {
            for (copying, event) in waiting {
                engine.wait(copying);
                unsafe { raw.set_event(event) }.expect("setting an event");
            }
        });
        Some(Staged { dma, rooms, binds, done, copies: Some(copies), thread: Some(thread) })
    }
}

/// What the GPU takes of the store's RAM (`Direct::begin`): its pieces, each (where it starts, its
/// bytes), the device as the taking needs it, and the store's lock, which moves off each piece.
struct Asked {
    importer: crate::gpu::Importer,
    pieces: Vec<(usize, usize)>,
    holder: crate::store::Holder,
}

/// A piece of the store's RAM the driver took: its buffer, its raw buffer and its memory.
type Piece = (Buffer, vk::Buffer, vk::DeviceMemory);

/// The store's RAM as the GPU takes it: not yet (what to take), on a thread of its own since a
/// read's position, or done with (taken, or never to be). Going, the thread puts each piece it
/// took in `taken` at once, and ends with whether the store's lock moved off each as asked.
enum Taking {
    Not(Box<Asked>),
    Going { thread: std::thread::JoinHandle<bool>, stop: std::sync::Arc<std::sync::atomic::AtomicBool>, taken: std::sync::Arc<std::sync::Mutex<Vec<Piece>>>, began: Instant, at: usize, vram: Option<(u64, u64)> },
    Done,
}

/// What `Direct::adopt` reports of a taking that is done: its seconds, the position of the read
/// that began it, the GB taken in how many pieces, and the VRAM the process used more since it
/// began, in MB, where the driver says (its tables of RAM's pages).
pub(super) struct Took {
    pub secs: f64,
    pub at: usize,
    pub gb: f64,
    pub pieces: usize,
    pub vram_mb: Option<f64>,
}

/// What a run of a pair (`Part::who`) has the GPU still read from RAM: the slots (`Store::gpu_reading`),
/// and the events after its kernels, the last of them set once the GPU has read them all (the
/// kernels run in the queue's order).
#[derive(Default)]
struct Reading {
    slots: Vec<u32>,
    events: Vec<vk::Event>,     // made as they are first needed, and kept
    used: usize,                // of `events`, set by kernels not yet seen done
    staged: Option<vk::Event>, // the copy engine's, where it read RAM for the run since
    /// Each piece of work since (kernels or the copy engine's copies), its event and the slots it
    /// reads, until it is seen done: what `read` frees early (`Direct::read_done`).
    of: Vec<(vk::Event, Vec<u32>)>,
}

/// An expert the kernel lays out (`Direct::encode`, `encode_staged`): its layer, where its three
/// matrices start in the store's RAM (bytes from its first byte), and the byte where its slot
/// starts in the scratch or among the indexer's scores.
pub(super) type Place = (usize, [usize; 3], u64);

/// An expert the copy engine takes from memory of the engine's own, where the CPU put it as the file has it,
/// its three matrices one after another (`Direct::encode_staged`): that memory, the byte where the expert
/// starts there, its layer, and the byte where its slot starts among the indexer's scores.
pub(super) type Hosted = (vk::Buffer, u64, usize, u64);

/// The store's RAM as the GPU's own memory, and what the scratch needs to lay experts out from it.
pub(super) struct Direct {
    pieces: Vec<(Buffer, vk::Buffer, vk::DeviceMemory)>, // none until the taking is done (`adopt`)
    piece: usize, // bytes of every piece but the last
    reach: usize, // bytes of them all, from the store's first byte
    kernel: ComputePipeline,
    layout: wgpu::BindGroupLayout,
    binds: Vec<[BindGroup; 2]>, // [piece][the scratch, the indexer's scores]: it, that, and the experts' `at`
    params: Buffer,        // each expert's `at`, `stride` bytes apart, `room` of them
    stride: u64,
    room: usize,
    lays: Lays,
    one: usize, // bytes of an expert's place in a room of the copy engine: the store's largest expert
    reading: [Reading; 2],
    /// Of each run, the event its last kernels that read RAM set: what the store's writes into
    /// those slots wait for (`Store::gpu_reads_from`).
    last: std::sync::Arc<std::sync::Mutex<[Option<vk::Event>; 2]>>,
    staged: Option<Staged>, // the copy engine's part, made as the taking begins, where VRAM had the room
    taking: Taking,
}

impl Direct {
    /// At the load: the kernel and its table, and what the GPU is to take of the store's RAM, a GiB
    /// at most a piece (and no more than a kernel binds), up to RAM_GB. Nothing is taken here, and
    /// no VRAM set aside: a read takes it on a thread of its own once it needs it (`begin`). None
    /// with KEYHOLE_SCRATCH_RAM=0, and where the store holds experts the kernel cannot take as
    /// they are or the device cannot take RAM. `room`: the most experts the kernel lays out at a
    /// time, in the scratch or among the indexer's scores (`Grouped::big`). `given`: the experts the
    /// RAM given holds: the store's slots, and with KEYHOLE_KVRAM those of the RAM its pool takes
    /// (kvram.rs), which the experts the switch keeps in VRAM no longer need.
    pub(super) fn new(gpu: &Gpu, store: &mut Store, room: usize, given: usize) -> Option<Direct> {
        // Not with KEYHOLE_SCRATCH_RAM=0, and only where RAM holds most of the model's experts
        // (Qwen4-35B-A3B's files: 8,979 of 10,240 in 16 GB), where this was measured; Flash-Next's 24 GB
        // hold a third of its, and its long reads wait on the drive.
        if std::env::var_os("KEYHOLE_SCRATCH_RAM").is_some_and(|v| v == "0") || 4 * given < 3 * store.layers * store.experts {
            return None;
        }
        let importer = gpu.importer()?;
        let most = (1usize << 30).min(gpu.device.limits().max_storage_buffer_binding_size as usize);
        let mut pieces: Vec<(usize, usize)> = store.ram_pieces(most)?.into_iter().map(|(at, bytes)| (at as usize, bytes)).collect();
        let piece = pieces.first()?.1;
        let keep = pieces.iter().scan(0usize, |sum, p| {
            *sum += p.1;
            Some(*sum as f64 <= RAM_GB * 1e9)
        });
        let keep = keep.take_while(|&k| k).count();
        pieces.truncate(keep);
        if pieces.is_empty() {
            return None;
        }
        // IQ4_NL's matrices, or the K-quants' layers that the kernel lays out (`KqLayer::of`): with
        // none, nothing is taken.
        let lays = match store.kinds.is_empty() {
            true => Lays::Iq4nl { pairs: (store.matrix_bytes() / 36) as u32, matrix: store.matrix_bytes() },
            false => {
                let layers: Vec<Option<KqLayer>> = (0..store.layers).map(|l| KqLayer::of(store.kinds[l], [0, 1, 2].map(|part| store.layer_bytes(l, part)), store.cols, store.ff)).collect();
                if layers.iter().all(|l| l.is_none()) {
                    return None;
                }
                Lays::Kq(layers)
            }
        };
        let (kernel, layout) = match &lays {
            Lays::Iq4nl { pairs, .. } => split_kernel(gpu, *pairs),
            Lays::Kq(_) => kq_kernel(gpu),
        };
        let stride = lays.at_bytes().next_multiple_of(gpu.device.limits().min_uniform_buffer_offset_alignment as u64);
        let room = room.max(1);
        let params = gpu.buffer(room as u64 * stride, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        // A write into a slot the GPU may still read waits for the last event of each run.
        let last: std::sync::Arc<std::sync::Mutex<[Option<vk::Event>; 2]>> = Default::default();
        let (events, raw) = (last.clone(), gpu.raw());
        store.gpu_reads_from(Box::new(move || {
            for event in events.lock().unwrap().iter().flatten() {
                while !unsafe { raw.get_event_status(*event) }.expect("reading an event") {
                    std::hint::spin_loop();
                }
            }
        }));
        let taking = Taking::Not(Box::new(Asked { importer, pieces, holder: store.holder() }));
        Some(Direct { pieces: vec![], piece, reach: 0, kernel, layout, binds: vec![], params, stride, room, lays, one: store.expert_bytes(), reading: Default::default(), last, staged: None, taking })
    }

    /// The kernel's bindings: from `from` (RAM the GPU took, or a run's room) into `to`.
    fn bind(&self, gpu: &Gpu, from: &Buffer, to: &Buffer) -> BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: from.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: to.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.params, offset: 0, size: wgpu::BufferSize::new(self.lays.at_bytes()) }) },
            ],
        })
    }

    /// Whether the kernel lays out the experts of layer `l`: every layer's of IQ4_NL, the K-quants'
    /// where their packings allow (`KqLayer::of`). An expert it does not is packed as before.
    pub(super) fn lays_out(&self, l: usize) -> bool {
        match &self.lays {
            Lays::Iq4nl { .. } => true,
            Lays::Kq(layers) => layers.get(l).is_some_and(|k| k.is_some()),
        }
    }

    /// The GB of the store's RAM the GPU is to take, and in how many pieces: what `new` asked for,
    /// until the taking begins.
    pub(super) fn asked(&self) -> Option<(f64, usize)> {
        match &self.taking {
            Taking::Not(asked) => Some((asked.pieces.iter().map(|p| p.1).sum::<usize>() as f64 / 1e9, asked.pieces.len())),
            _ => None,
        }
    }

    /// The copy engine's rooms (`Staged`), unless they are made: whether they are.
    fn rooms(&mut self, gpu: &Gpu, one: usize, big: &Buffer) -> bool {
        if self.staged.is_none() {
            self.staged = Staged::new(gpu, one, |room| self.bind(gpu, room, big));
        }
        self.staged.is_some()
    }

    /// Begins the taking of the store's RAM, unless it has begun: first the copy engine's rooms in
    /// VRAM (`Staged`; without them nothing is taken), then a thread of its own has the driver take
    /// the RAM a piece at a time, the store's lock let go of each piece just before (`Holder`:
    /// the driver keeps what it takes in place, and the lock would count it twice), and taken back
    /// for one the driver refuses. Meanwhile the scratch is packed as before, and nothing waits for
    /// the thread: `adopt` takes what it took once it is done. `one`: an expert's bytes; `big`: the
    /// indexer's scores, where the rooms' experts are laid out; `at`: the read's position. Returns
    /// whether it began now.
    pub(super) fn begin(&mut self, gpu: &Gpu, one: usize, big: &Buffer, at: usize) -> bool {
        if !matches!(self.taking, Taking::Not(_)) {
            return false;
        }
        let Taking::Not(asked) = std::mem::replace(&mut self.taking, Taking::Done) else { return false };
        if !self.rooms(gpu, one, big) {
            return false;
        }
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let taken: std::sync::Arc<std::sync::Mutex<Vec<Piece>>> = Default::default();
        let (stopped, made) = (stop.clone(), taken.clone());
        let thread = std::thread::spawn(move || {
            let Asked { importer, pieces, holder } = *asked;
            let mut before = 0;
            for (at, bytes) in pieces {
                if stopped.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                // The driver gives a device RAM up to a limit its host buffers share, and pieces taken
                // until it refused one left what came after no room: with a KEYHOLE_KVRAM cache of
                // 10,240 slots (pools of 4.53 GB) ten pieces went as with 20,480, and a checkpoint's
                // buffer after the read stopped the run (ERROR_OUT_OF_DEVICE_MEMORY). So a piece is
                // taken only while the driver would give HOST_MARGIN more after it.
                if !importer.host_room(bytes as u64 + HOST_MARGIN) {
                    return true;
                }
                // Without this, a submission failed for want of memory soon after (results/qwen4-35b.md).
                if !holder.holds(before, before + bytes) {
                    let _ = holder.holds(before + bytes, before);
                    return false;
                }
                // Safety: the store's RAM lives, at the same place, until the model is dropped, and
                // `free` waits for this thread, and gives the memory back, before the store goes
                // (`Qwen4`'s Drop).
                match unsafe { importer.import(&[(at, bytes)]) }.pop() {
                    Some(piece) => {
                        made.lock().unwrap().push(piece);
                        before += bytes;
                    }
                    // The driver refused it: the lock takes it back, and the taking ends.
                    None => return holder.holds(before + bytes, before),
                }
            }
            true
        });
        self.taking = Taking::Going { thread, stop, taken, began: Instant::now(), at, vram: gpu.vram() };
        true
    }

    /// The pieces of RAM the thread `begin` started has taken since, with the kernel's tables for
    /// them, so that from now on the scratch's experts there are laid out from RAM (`ready`), those
    /// in pieces still to be taken packed as before (`reaches`): which way an expert goes changes
    /// neither the scratch's bytes nor its rounds, so the bits do not follow how far the taking
    /// has come. `to`: the scratch and the indexer's scores. Waits for nothing. Returns how many
    /// pieces it took up now, and once the thread is done, what it took in all.
    pub(super) fn adopt(&mut self, gpu: &Gpu, to: [&Buffer; 2]) -> (usize, Option<Took>) {
        let Taking::Going { thread, taken, .. } = &self.taking else { return (0, None) };
        let done = thread.is_finished(); // before the pieces, so that a done thread's last one is among them
        let new: Vec<Piece> = std::mem::take(&mut *taken.lock().unwrap());
        for piece in &new {
            self.binds.push(to.map(|to| self.bind(gpu, &piece.0, to)));
            self.reach += piece.0.size() as usize;
        }
        let count = new.len();
        self.pieces.extend(new);
        if !done {
            return (count, None);
        }
        let Taking::Going { thread, began, at, vram, .. } = std::mem::replace(&mut self.taking, Taking::Done) else { return (count, None) };
        if !thread.join().unwrap_or_default() {
            println!("  the scratch: the store's lock could not be moved off the RAM the GPU took; the store goes on as it is");
        }
        let vram_mb = vram.zip(gpu.vram()).map(|(before, now)| (now.1 as f64 - before.1 as f64) / 1e6);
        (count, Some(Took { secs: began.elapsed().as_secs_f64(), at, gb: self.reach as f64 / 1e9, pieces: self.pieces.len(), vram_mb }))
    }

    /// Whether the scratch takes its experts from RAM through the GPU: it took some RAM (a piece
    /// at least, `adopt`), and the copy engine has its rooms.
    pub(super) fn ready(&self) -> bool {
        self.staged.is_some() && !self.pieces.is_empty()
    }

    /// Whether the copy engine copies experts for the scratch, and how many a run's room holds.
    pub(super) fn staged(&self) -> usize {
        self.staged.as_ref().map_or(0, |_| STAGED)
    }

    /// Records into `enc` what lays out experts of run `who` among the indexer's scores through the
    /// copy engine (`Staged`): each a `Place` among the scores, at most STAGED. The copy engine copies them
    /// from RAM into the run's room at once, a thread sets the run's event once they are there, and
    /// the queue waits for it before the kernel lays them out from the room. Returns that event, set
    /// once the copy engine has read RAM: what the store's writes into their slots wait for.
    ///
    /// The run's room and event are free again: the kernels of its previous layer that read them
    /// came before that layer's next one in the queue, whose picks are in hand.
    pub(super) fn encode_staged(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, who: usize, experts: &[Place], hosted: &[Hosted], waited: impl FnOnce(&mut wgpu::CommandEncoder)) -> vk::Event {
        let s = self.staged.as_ref().expect("the copy engine's part");
        assert!(experts.len() + hosted.len() <= STAGED, "more experts than the copy engine's room holds");
        let who = who.min(1);
        // Each expert's matrices one after the other in its place of the room, `one` bytes apart.
        let mut regions = vec![];
        for (k, &(l, ram_at, _)) in experts.iter().enumerate() {
            let (p, sizes) = (ram_at[0] / self.piece, self.lays.sizes(l));
            for (part, &at) in ram_at.iter().enumerate() {
                regions.push((self.pieces[p].1, (at - p * self.piece) as u64, s.rooms[who].1, (k * self.one + sizes[..part].iter().sum::<usize>()) as u64, sizes[part] as u64));
            }
        }
        // Those from the engine's own memory after them: the three matrices are one run of bytes there.
        for (k, &(from, at, l, _)) in hosted.iter().enumerate() {
            regions.push((from, at, s.rooms[who].1, ((experts.len() + k) * self.one) as u64, self.lays.sizes(l).iter().sum::<usize>() as u64));
        }
        let experts: Vec<(usize, u64)> = experts.iter().map(|&(l, _, slot_at)| (l, slot_at)).chain(hosted.iter().map(|&(_, _, l, slot_at)| (l, slot_at))).collect();
        gpu.reset(s.done[who]);
        // Safety: the copies read RAM that stays as it is until the event is set (`Store::gpu_reading`)
        // and write the run's room, which nothing else uses until the kernel below has read it.
        let copying = unsafe { s.dma.copy(&regions, None) };
        s.copies.as_ref().expect("the copy engine's thread").send((copying, s.done[who])).expect("the copy engine's thread");
        gpu.wait_for_copies(enc, s.done[who]);
        waited(enc); // KEYHOLE_TIMELINE: the GPU's clock once the copies are there
        let mut params = vec![0u8; experts.len() * self.stride as usize];
        for (k, &(l, slot_at)) in experts.iter().enumerate() {
            let sizes = self.lays.sizes(l);
            let src = [0, 1, 2].map(|part| (k * self.one + sizes[..part].iter().sum::<usize>()) / 4);
            let at = self.lays.at(l, src, slot_at as usize / 4);
            params[k * self.stride as usize..][..at.len()].copy_from_slice(&at);
        }
        gpu.queue.write_buffer(&self.params, 0, &params);
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.kernel);
        for k in 0..experts.len() {
            pass.set_bind_group(0, &s.binds[who], &[(k as u64 * self.stride) as u32]);
            pass.dispatch_workgroups(self.lays.groups(), 1, 3);
        }
        s.done[who]
    }

    /// Whether the GPU reaches the expert whose matrices start these bytes into the store's RAM: its
    /// pieces are the first of RAM's, of whole slots, so its three matrices are in one piece.
    pub(super) fn reaches(&self, ram_at: usize) -> bool {
        ram_at < self.reach
    }

    /// Records into `enc` the kernels that lay out experts from RAM into the scratch (`to` 0) or the
    /// indexer's scores (1): each a `Place` there, with their `at` from entry `first` of the table on
    /// (the kernels of one submission each have entries of their own). At most `room` at a time.
    pub(super) fn encode(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, to: usize, first: usize, experts: &[Place]) {
        assert!(first + experts.len() <= self.room, "more experts than the scratch holds");
        let mut params = vec![0u8; experts.len() * self.stride as usize];
        for (k, &(l, ram_at, slot_at)) in experts.iter().enumerate() {
            let p = ram_at[0] / self.piece;
            assert!(ram_at.iter().all(|&at| at / self.piece == p && at % 4 == 0), "an expert's matrices in two pieces of RAM, or not on a word");
            let at = self.lays.at(l, ram_at.map(|at| (at - p * self.piece) / 4), slot_at as usize / 4);
            params[k * self.stride as usize..][..at.len()].copy_from_slice(&at);
        }
        gpu.queue.write_buffer(&self.params, first as u64 * self.stride, &params);
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.kernel);
        for (k, &(_, ram_at, _)) in experts.iter().enumerate() {
            pass.set_bind_group(0, &self.binds[ram_at[0] / self.piece][to], &[((first + k) as u64 * self.stride) as u32]);
            pass.dispatch_workgroups(self.lays.groups(), 1, 3);
        }
    }

    /// Tells the store that the kernels recorded next read `ids` (RAM holds them) for run `who`
    /// (`Store::gpu_reading`), and returns the event that `Gpu::kernels_done` should set after them:
    /// one of the run's own, not set by anything since it was last reset.
    pub(super) fn reading(&mut self, gpu: &Gpu, store: &mut Store, who: usize, ids: &[u32]) -> vk::Event {
        self.free_events(gpu, store, who);
        let r = &mut self.reading[who.min(1)];
        let slots = store.gpu_reading(ids);
        r.slots.extend(&slots);
        if r.used == r.events.len() {
            r.events.push(gpu.event());
        }
        r.used += 1;
        let event = r.events[r.used - 1];
        r.of.push((event, slots));
        self.last.lock().unwrap()[who.min(1)] = Some(event);
        event
    }

    /// `reading` of experts the copy engine reads (`encode_staged`), with `done`, its event, set once
    /// it has. Before any kernels that read RAM for the same run in that submission.
    pub(super) fn reading_staged(&mut self, gpu: &Gpu, store: &mut Store, who: usize, ids: &[u32], done: vk::Event) {
        self.free_events(gpu, store, who);
        let r = &mut self.reading[who.min(1)];
        let slots = store.gpu_reading(ids);
        r.slots.extend(&slots);
        r.of.push((done, slots));
        r.staged = Some(done);
        if r.used == 0 {
            self.last.lock().unwrap()[who.min(1)] = Some(done);
        }
    }

    /// What the GPU has read since frees its events; a run that keeps many waits, rarely.
    fn free_events(&mut self, gpu: &Gpu, store: &mut Store, who: usize) {
        self.read(gpu, store, who, false);
        if self.reading[who.min(1)].used >= 32 {
            self.read(gpu, store, who, true);
        }
    }

    /// If the GPU has read every expert run `who` had it read from RAM, tells the store so and makes
    /// the run's events ready again; or with `wait`, waits for that first. Without, a write into one
    /// of those slots waits instead (`Store::gpu_reading`). The copy engine's event is the run's own
    /// to reset (`encode_staged`): the queue may still have to pass its wait for it.
    pub(super) fn read(&mut self, gpu: &Gpu, store: &mut Store, who: usize, wait: bool) {
        let r = &mut self.reading[who.min(1)];
        // The kernels run in the queue's order, and after the copy engine's copies: the last is set last.
        let Some(last) = r.events[..r.used].last().copied().or(r.staged) else { return };
        match wait {
            true => gpu.wait_for_gpu(last),
            false if !gpu.is_set(last) => return self.read_done(gpu, store, who),
            false => {}
        }
        for &event in &r.events[..r.used] {
            gpu.reset(event);
        }
        (r.used, r.staged) = (0, None);
        r.of.clear();
        store.gpu_read(&std::mem::take(&mut r.slots));
        self.last.lock().unwrap()[who.min(1)] = None;
    }

    /// Where run `who`'s last work that reads RAM is not done yet (`read`): the slots of its work
    /// that is done are free for writing at once, but for those that work not yet done of either run
    /// still reads. Otherwise a slot the GPU read a layer or more before stayed marked until the GPU
    /// had caught up with all it was given, and a read from the drive into it (`Store::empty`) waited
    /// for the GPU's latest work: on UD-IQ4_XS's session-shaped read at 5,800 experts in VRAM, 1 to
    /// 1.6 ms more a piece-layer of waiting for the drive (results/qwen-read.md, "UD-Q5_K_M's long
    /// read: the scratch from RAM and the balance"). The events stay as they are until `read` sees all
    /// of the run's done. KEYHOLE_SCRATCH_EARLY=0: as before.
    fn read_done(&mut self, gpu: &Gpu, store: &mut Store, who: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("KEYHOLE_SCRATCH_EARLY").map_or(true, |v| v != "0")) {
            return;
        }
        let w = who.min(1);
        let (done, pending): (Vec<(vk::Event, Vec<u32>)>, Vec<(vk::Event, Vec<u32>)>) = std::mem::take(&mut self.reading[w].of).into_iter().partition(|(event, _)| gpu.is_set(*event));
        if done.is_empty() {
            self.reading[w].of = pending;
            return;
        }
        let busy: std::collections::HashSet<u32> = pending.iter().chain(&self.reading[1 - w].of).flat_map(|(_, slots)| slots.iter().copied()).collect();
        let free: Vec<u32> = done.into_iter().flat_map(|(_, slots)| slots).filter(|slot| !busy.contains(slot)).collect();
        store.gpu_read(&free);
        self.reading[w].of = pending;
    }

    /// Gives back the memory of the RAM the GPU took, and of the copy engine's rooms, once the GPU is
    /// idle. The buffers go with `Direct`; the store's RAM goes after it (`Qwen4`'s Drop). A taking
    /// still under way stops after its piece, and what it took goes too.
    pub(super) fn free(&mut self, gpu: &Gpu) {
        if let Taking::Going { thread, stop, taken, .. } = std::mem::replace(&mut self.taking, Taking::Done) {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = thread.join();
            self.pieces.extend(std::mem::take(&mut *taken.lock().unwrap()));
        }
        gpu.wait();
        self.binds.clear();
        for (buffer, _, memory) in self.pieces.drain(..) {
            drop(buffer);
            gpu.free(memory);
        }
        if let Some(mut s) = self.staged.take() {
            drop(s.copies.take()); // the thread ends once it has waited for every copy
            if let Some(thread) = s.thread.take() {
                let _ = thread.join();
            }
            let Staged { rooms, binds, .. } = s;
            drop(binds);
            for (buffer, _, memory) in rooms {
                drop(buffer);
                gpu.wait();
                gpu.free(memory);
            }
        }
    }
}

/// `SPLIT` for matrices of `pairs` pairs of blocks, and its bindings' layout: the RAM it reads, where
/// it writes, and each expert's `at` at a dynamic offset.
fn split_kernel(gpu: &Gpu, pairs: u32) -> (ComputePipeline, wgpu::BindGroupLayout) {
    lay_kernel(gpu, SPLIT, 16, [("PAIRS".to_string(), pairs as f64)].into())
}

/// `KSPLIT`, and its bindings' layout, as `split_kernel`'s.
fn kq_kernel(gpu: &Gpu) -> (ComputePipeline, wgpu::BindGroupLayout) {
    lay_kernel(gpu, KSPLIT, 48, Default::default())
}

/// A kernel that lays experts out (`source`), whose `at` takes `at` bytes, with its constants.
fn lay_kernel(gpu: &Gpu, source: &str, at: u64, constants: std::collections::HashMap<String, f64>) -> (ComputePipeline, wgpu::BindGroupLayout) {
    let entry = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
    let storage = |read_only: bool| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
    let uniform = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(at) };
    let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[entry(0, storage(true)), entry(1, storage(false)), entry(2, uniform)] });
    let pipeline_layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&layout], push_constant_ranges: &[] });
    let overrides: Vec<(&str, f64)> = constants.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let source = if gpu.unrolled { crate::unroll::unroll(source, &overrides) } else { source.to_string() }; // `crate::unroll`
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) });
    let kernel = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
        cache: None,
    });
    (kernel, layout)
}

impl Qwen4 {
    /// How many positions must have picked an expert of RAM for a long piece's scratch to take it now:
    /// --scratch-from N's; SCRATCH_FROM_COPIED where the copy engine copies the scratch's experts
    /// (`scratch_copied`); SCRATCH_FROM otherwise. Both are 32: a lower one moves a long read's last
    /// bits. A count of experts in VRAM, so what each piece takes follows from the calls alone.
    pub(super) fn scratch_threshold(&self) -> usize {
        self.scratch_from.unwrap_or(if self.scratch_copied() { SCRATCH_FROM_COPIED } else { SCRATCH_FROM }).max(1)
    }

    /// Whether a long piece's scratch takes its experts from RAM through the GPU now (`Direct`): where
    /// the GPU has taken the store's RAM (`Direct::ready`), at the count of experts in VRAM that
    /// `few_in_vram` allows. Otherwise the scratch is packed as before.
    pub(super) fn scratch_copied(&self) -> bool {
        self.direct.as_ref().is_some_and(|d| d.ready()) && self.few_in_vram()
    }

    /// Whether the scratch takes its experts from RAM through the GPU at this count of experts in VRAM
    /// (`scratch_copied`, `scratch_take`): while VRAM holds less than half of the model's experts.
    /// The balance sizes the scratch by what each side costs (batch.rs `scratch_choice`), and there,
    /// as on UD-Q5_K_M and UD-Q4_K_M at a context of 262,144 (4,171 and 4,776 of 10,240), a session's
    /// pairs wait for the CPU, which the packing then took 0.5 to 3.7 ms a piece-layer more of. Where
    /// VRAM holds more (UD-IQ4_XS's 5,800) the pairs wait for the GPU, the scratch takes few experts or
    /// none, and taking the RAM gave no gain (1,308.49 tok/s for 1,334.23 and 1,417.19 for 1,415.68;
    /// results/qwen-read.md, "UD-Q5_K_M's long read: the scratch from RAM and the balance").
    /// The half holds for K-quant files whose experts are larger than UD-IQ4_XS's, where it was
    /// measured; UD-IQ4_XS, which falls under half past some 82,000 positions, and the IQ4_NL
    /// experts keep a third, as before, since a read of theirs with fewer than half in VRAM and more
    /// than a third was not measured. KEYHOLE_SCRATCH_SHARE=N: while VRAM holds less than 1/N of
    /// them, for every file (3, a third: as before 2026-12-13, when the scratch had a fixed
    /// threshold; 1: at any count).
    fn few_in_vram(&self) -> bool {
        static SHARE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let set = *SHARE.get_or_init(|| std::env::var("KEYHOLE_SCRATCH_SHARE").ok().and_then(|v| v.parse().ok()));
        let larger = !self.store.kinds.is_empty() && self.store.expert_bytes() > 1_703_936; // UD-IQ4_XS's expert
        set.unwrap_or(if larger { 2 } else { 3 }) * self.in_vram < self.layers * self.experts
    }

    /// Before a piece, or a pair of them, of `count` positions (`pieces_begin`), once VRAM is made
    /// room in: the pieces of the store's RAM the GPU has taken since (`Direct::adopt`), from which
    /// the scratch takes its experts from this piece on; and the first long piece (`few_in_vram`)
    /// begins the taking (`Direct::begin`), while the read goes on
    /// packing the scratch's other experts as before. Only here, so that a piece's layers, and a
    /// pair's halves, all go one way. Waits for nothing.
    pub(super) fn scratch_take(&mut self, count: usize) {
        let few = self.few_in_vram();
        let (at, one, times) = (self.pos, self.store.expert_bytes(), std::env::var_os("KEYHOLE_TIMES").is_some());
        let Some(direct) = self.direct.as_mut() else { return };
        let (first, (adopted, took)) = (!direct.ready(), direct.adopt(&self.gpu, [&self.grouped.to, &self.grouped.big]));
        if times && first && adopted > 0 {
            println!("  the scratch: laid out from RAM from position {at}, from the {adopted} of its pieces the GPU has taken");
        }
        if let Some(took) = took.filter(|_| times) {
            let vram = took.vram_mb.map_or(String::new(), |mb| format!("; the process's VRAM {mb:+.0} MB since"));
            println!("  the scratch: the GPU took {:.1} GB of the store's RAM in {} pieces in {:.2} s, from the read at position {}, beside it{vram}; all of it laid out from RAM from position {at}", took.gb, took.pieces, took.secs, took.at);
        }
        if count >= self.long && few && direct.begin(&self.gpu, one, &self.grouped.big, at) && times {
            println!("  the scratch: the GPU takes the store's RAM from the read at position {at}, on a thread of its own");
        }
    }

    /// If the GPU has read from RAM every expert that run `who`'s scratch had it lay out (`Direct`),
    /// frees their slots for writing at once and the run's events for its next kernels. Waits for
    /// nothing: a write into such a slot waits instead (`Store::gpu_reading`).
    pub(super) fn scratch_read(&mut self, who: usize) {
        if let Some(direct) = self.direct.as_mut() {
            direct.read(&self.gpu, &mut self.store, who, false);
        }
    }
}

impl Drop for Qwen4 {
    /// The RAM the GPU took (`Direct`) is given back before any field goes, the store's RAM with it.
    fn drop(&mut self) {
        if let Some(direct) = self.direct.as_mut() {
            direct.free(&self.gpu);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel lays an expert's three matrices out from RAM the GPU took as `kernels::split` lays
    /// them out, to the byte: what `pack` gives the scratch.
    #[test]
    fn the_kernel_lays_out_what_split_does() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let Some(importer) = gpu.importer() else { return }; // a device that cannot take RAM: nothing to check
        // Three matrices of 64 rows of 256 IQ4_NL weights (18 bytes a block of 32), after a page's
        // first 640 bytes, in RAM of whole pages.
        let (matrix, skew): (usize, usize) = (64 * 256 / 32 * 18, 640);
        let bytes = (skew + 3 * matrix).div_ceil(4096) * 4096;
        let layout = std::alloc::Layout::from_size_align(bytes, 4096).unwrap();
        let ram = unsafe { std::alloc::alloc_zeroed(layout) };
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        // Safety: `bytes` bytes from `ram`, allocated above.
        let held = unsafe { std::slice::from_raw_parts_mut(ram, bytes) };
        for b in held.iter_mut() {
            (s ^= s << 13, s ^= s >> 7, s ^= s << 17);
            *b = (s >> 32) as u8;
        }
        // Safety: the RAM stays allocated until the memory made of it is given back below.
        let made = unsafe { importer.import(&[(ram as usize, bytes)]) };
        assert!(made.len() == 1, "the driver took the RAM");
        let (piece, _, memory) = made.into_iter().next().unwrap();
        let (kernel, binds) = split_kernel(&gpu, (matrix / 36) as u32);
        let to = gpu.storage(3 * matrix as u64);
        let at = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let words = [skew / 4, (skew + matrix) / 4, (skew + 2 * matrix) / 4, 0].map(|w| w as u32);
        gpu.queue.write_buffer(&at, 0, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &binds,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: piece.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: to.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &at, offset: 0, size: wgpu::BufferSize::new(16) }) },
            ],
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&kernel);
            pass.set_bind_group(0, &bind, &[0]);
            pass.dispatch_workgroups(((matrix / 36) as u32).div_ceil(64), 1, 3);
        }
        let mut got = vec![0f32; 3 * matrix / 4];
        gpu.finish(enc, &to, &gpu.staging(3 * matrix as u64), &mut got);
        let got: Vec<u8> = got.iter().flat_map(|w| w.to_bits().to_le_bytes()).collect();
        let mut want = vec![0u8; 3 * matrix];
        for part in 0..3 {
            kernels::split(&held[skew + part * matrix..][..matrix], &mut want[part * matrix..][..matrix], 2, 16);
        }
        (drop(bind), drop(piece), gpu.wait(), gpu.free(memory));
        unsafe { std::alloc::dealloc(ram, layout) };
        assert!(got == want, "the kernel's layout differs from split's");
    }

    /// The K-quants' kernel lays an expert's three matrices out as kquant_kernels::pack_expert lays
    /// them out, to the byte: IQ4_XS's gate and up split and Q4_K's down as stored (unsloth's
    /// UD-IQ4_XS), every matrix as stored (Q5_K, Q5_K, Q4_K), Q6_K's down split (UD-Q5_K_M) and every
    /// matrix of Q6_K (UD-Q6_K_XL), from matrices that start where the file's would and into a slot
    /// that is not the scratch's first.
    #[test]
    fn the_kq_kernel_lays_out_what_pack_expert_does() {
        use crate::kquants::Kq;
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (cols, ff) = (512, 256);
        for kinds in [[Kq::Iq4xs, Kq::Iq4xs, Kq::Q4k], [Kq::Q5k, Kq::Q5k, Kq::Q4k], [Kq::Q5k, Kq::Q5k, Kq::Q6k], [Kq::Q6k, Kq::Q6k, Kq::Q6k], [Kq::Iq4xs, Kq::Iq4xs, Kq::Q6k]] {
            let sizes = kinds.map(|kq| ff * cols / 256 * kq.block_bytes());
            let k = KqLayer::of(kinds, sizes, cols, ff).expect("packings the kernel lays out");
            // The three matrices after 96 bytes, one after the other, as the store's RAM may hold them.
            let skew = 96;
            let mut s = 0x9e37_79b9_7f4a_7c15u64;
            let held: Vec<u8> = (0..skew + sizes.iter().sum::<usize>())
                .map(|_| {
                    (s ^= s << 13, s ^= s >> 7, s ^= s << 17);
                    (s >> 32) as u8
                })
                .collect();
            let starts = [skew, skew + sizes[0], skew + sizes[0] + sizes[1]];
            let (kernel, layout) = kq_kernel(&gpu);
            let from = gpu.weights(&held);
            let bytes = crate::kquant_kernels::Layout::new(cols, ff, kinds).bytes();
            let slot = 3 * bytes; // the scratch's fourth slot
            let to = gpu.storage((slot + bytes) as u64);
            let lays = Lays::Kq(vec![None, Some(k)]);
            let at = gpu.buffer(48, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&at, 0, &lays.at(1, starts.map(|b| b / 4), slot / 4));
            let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: from.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: to.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &at, offset: 0, size: wgpu::BufferSize::new(48) }) },
                ],
            });
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&kernel);
                pass.set_bind_group(0, &bind, &[0]);
                pass.dispatch_workgroups(lays.groups(), 1, 3);
            }
            let mut got = vec![0f32; (slot + bytes) / 4];
            gpu.finish(enc, &to, &gpu.staging((slot + bytes) as u64), &mut got);
            let got: Vec<u8> = got[slot / 4..].iter().flat_map(|w| w.to_bits().to_le_bytes()).collect();
            let mut want = vec![0u8; bytes];
            let matrices = [0, 1, 2].map(|part| (&held[starts[part]..][..sizes[part]], kinds[part]));
            crate::kquant_kernels::pack_expert(matrices, cols, ff, &mut want);
            assert!(got == want, "the kernel's layout of {kinds:?} differs from pack_expert's");
        }
    }
}
