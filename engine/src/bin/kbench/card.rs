//! What a card's own operations cost, each alone (`kbench card`), for the reckoning of a kernel that
//! cannot be run on the PC it is written on: the arithmetic's pace and how soon the card is at its
//! clock, reads of a small input by the way a kernel's threads lie over it, lookups in workgroup
//! memory and between a subgroup's threads, bytes made floats, workgroups, and reads of experts
//! scattered over more and more of VRAM. No model file. With KEYHOLE_ROBUST=0 without the checks of
//! every buffer access, with KEYHOLE_SUBGROUPS=1 the subgroup's lookups too.

use crate::kq::PEAK;
use crate::model::Rng;
use crate::step::timed;
use ash::vk;
use keyhole_engine::gpu::Gpu;
use std::time::{Duration, Instant};
use wgpu::{BindGroup, Buffer, ComputePipeline};

/// One kernel's time for `groups` workgroups, seconds: the median of five, after one untimed.
fn alone(gpu: &Gpu, pool: vk::QueryPool, kernel: &ComputePipeline, bind: &BindGroup, groups: (u32, u32)) -> f64 {
    let run = |enc: &mut wgpu::CommandEncoder| {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
    };
    timed(gpu, pool, 1, run);
    timed(gpu, pool, 5, run).1
}

/// 4,096 vec4 read by a thread of an input of `SIZE` vec4 (a power of two): eight a round, at AT(v).
const READS: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let k = lane % 32u;
    var a = vec4<f32>(0.0);
    for (var i = 0u; i < 512u; i++) {
        let b = i * STEPu;
LOADS    }
    out[id.x & 65535u] = a.x + a.y + a.z + a.w;
}
"#;

/// 4,096 lookups of a thread in a table of 16 words, each of the place the one before gave.
const LOOKUPS: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

var<workgroup> t: array<u32, 16>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        t = array<u32, 16>(7u, 12u, 3u, 9u, 14u, 0u, 5u, 11u, 2u, 15u, 6u, 13u, 1u, 8u, 4u, 10u);
    }
    workgroupBarrier();
    var a = vec4<u32>(lane, lane + 3u, lane + 7u, lane + 9u) & vec4<u32>(15u);
    var b = vec4<u32>(lane + 1u, lane + 4u, lane + 8u, lane + 14u) & vec4<u32>(15u);
    for (var i = 0u; i < 512u; i++) {
        a = vec4<u32>(t[a.x], t[a.y], t[a.z], t[a.w]);
        b = vec4<u32>(t[b.x], t[b.y], t[b.z], t[b.w]);
    }
    out[id.x & 65535u] = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
}
"#;

/// The same lookups asked of the threads of a subgroup, each of which keeps one word of the table.
const PASSES: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

const T = array<u32, 16>(7u, 12u, 3u, 9u, 14u, 0u, 5u, 11u, 2u, 15u, 6u, 13u, 1u, 8u, 4u, 10u);

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32, @builtin(subgroup_invocation_id) sid: u32) {
    let own = T[sid & 15u];
    var a = vec4<u32>(lane, lane + 3u, lane + 7u, lane + 9u) & vec4<u32>(15u);
    var b = vec4<u32>(lane + 1u, lane + 4u, lane + 8u, lane + 14u) & vec4<u32>(15u);
    for (var i = 0u; i < 512u; i++) {
        a = vec4<u32>(subgroupShuffle(own, a.x), subgroupShuffle(own, a.y), subgroupShuffle(own, a.z), subgroupShuffle(own, a.w));
        b = vec4<u32>(subgroupShuffle(own, b.x), subgroupShuffle(own, b.y), subgroupShuffle(own, b.z), subgroupShuffle(own, b.w));
    }
    out[id.x & 65535u] = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
}
"#;

/// 4,096 bytes of a thread made floats, by the conversion or (EXPONENT) by putting the byte under an exponent.
const FLOATS: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

fn floats(q: u32) -> vec4<f32> {
    HOW
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var s = vec2<u32>(id.x * 2654435761u, id.x ^ 0x5bd1e995u);
    var a = vec4<f32>(0.0);
    for (var i = 0u; i < 512u; i++) {
        a += floats(s.x);
        a += floats(s.y);
        s = s.yx + vec2<u32>(0x01030507u, 0x0b0d1113u);
    }
    out[id.x & 65535u] = a.x + a.y + a.z + a.w;
}
"#;

/// A workgroup that does next to nothing: WORDS words of workgroup memory written, a barrier, one read.
const GROUPS: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

MEMORY
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
BODY}
"#;

/// Eight chunks of 1.7 MB a dispatch, each at a place of its own: what a layer's eight experts are, read and no more.
const CHUNKS: &str = r#"
@group(0) @binding(0) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> at: array<u32>;       // the chunks' first vec4
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let b = at[group.y] + group.x * 1024u + lane;
    var a = vec4<u32>(0u);
    for (var i = 0u; i < 16u; i += 4u) {
        a ^= w[b + i * 64u] ^ w[b + (i + 1u) * 64u] ^ w[b + (i + 2u) * 64u] ^ w[b + (i + 3u) * 64u];
    }
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x9e3779b9u) {
        out[lane] = a.x;
    }
}
"#;

pub fn card() {
    let gpu = Gpu::new().expect("a GPU");
    let limits = gpu.device.limits();
    println!("{} (vendor {:#06x}); subgroups of {} to {} threads, subgroup operations {}; buffer checks {}", gpu.name, gpu.vendor, limits.min_subgroup_size, limits.max_subgroup_size, if gpu.device.features().contains(wgpu::Features::SUBGROUP) { "on" } else { "off" }, if std::env::var_os("KEYHOLE_ROBUST").is_some_and(|v| v == "0") { "off" } else { "on" });
    gpu.memory_lines().iter().for_each(|line| println!("  {line}"));
    room(&gpu);
    let pool = gpu.stamps(2);
    let out = gpu.storage(2048 * 256 * 4);
    clock(&gpu, pool, &out);
    reads(&gpu, pool, &out);
    table(&gpu, pool, &out);
    scattered(&gpu, pool, &out);
}

/// The VRAM there is for one program more: by the driver's budget alone, and as the engine counts it (`Gpu::vram`); how
/// long a look takes, and how soon a look sees 2 GB taken and given back.
fn room(gpu: &Gpu) {
    let free = |vram: Option<(u64, u64)>| vram.map_or(f64::NAN, |(budget, used)| (budget as f64 - used as f64) / 1e9);
    let t0 = Instant::now();
    (0..10).for_each(|_| _ = gpu.vram());
    let ms = t0.elapsed().as_secs_f64() * 100.0;
    println!("  free for this program: {:.2} GB by the driver's budget, {:.2} GB as the engine counts it; {ms:.2} ms a look", free(gpu.vram_by_driver()), free(gpu.vram()));
    let watch = |what: &str| {
        let t0 = Instant::now();
        let said = [0u64, 50, 200, 1000].map(|ms| {
            std::thread::sleep(Duration::from_millis(ms).saturating_sub(t0.elapsed()));
            format!("{:.2} GB after {ms} ms (the driver: {:.2})", free(gpu.vram()), free(gpu.vram_by_driver()))
        });
        println!("  {what}: {}", said.join(", "));
    };
    let taken: Vec<_> = (0..4).filter_map(|_| gpu.vram_raw(500_000_000)).collect();
    gpu.wait();
    watch("free with 2 GB taken");
    let memories: Vec<_> = taken.into_iter().map(|(_buffer, _, memory)| memory).collect();
    gpu.wait();
    memories.into_iter().for_each(|memory| gpu.free(memory));
    watch("and given back");
}

/// The arithmetic's pace after the card has been left alone, while it runs on, and in short bursts.
fn clock(gpu: &Gpu, pool: vk::QueryPool, out: &Buffer) {
    let peak = gpu.kernel(PEAK, &[]);
    let bind = gpu.bind(&peak, &[out]);
    let once = |groups: u32| {
        timed(gpu, pool, 1, |enc| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&peak);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        })
        .0
    };
    let rate = |groups: u32, s: f64| groups as f64 * 256.0 * 32768.0 / s / 1e12;
    once(64); // compiled
    for idle in [2000u64, 300] {
        gpu.wait();
        std::thread::sleep(Duration::from_millis(idle));
        let (t0, mut at, mut next) = (Instant::now(), vec![], 0.0);
        while t0.elapsed().as_secs_f64() < 1.2 {
            let began = t0.elapsed().as_secs_f64() * 1e3;
            let s = once(1024);
            if began >= next {
                at.push(format!("{:.1} at {began:.0} ms", rate(1024, s)));
                next = if next == 0.0 { 2.0 } else { next * 2.0 };
            }
        }
        println!("fused multiply-adds, T a second, after {idle} ms of nothing: {}", at.join(", "));
    }
    let probe = gpu.kernel(keyhole_engine::kernels::CLOCK, &[]);
    let bind_probe = gpu.bind(&probe, &[out]);
    let row = |enc: &mut wgpu::CommandEncoder| {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&probe);
        pass.set_bind_group(0, &bind_probe, &[]);
        (0..100).for_each(|_| pass.dispatch_workgroups(keyhole_engine::kernels::CLOCK_GROUPS, 1, 1));
    };
    let (best, median) = timed(gpu, pool, 9, row);
    println!("  kernels::CLOCK, which KEYHOLE_JOBS times in the engine's runs: {:.1} us each, a hundred one after another ({:.1} at best)", median * 1e4, best * 1e4);
    for gap in [100u64, 1000, 5000] {
        let (t0, mut all) = (Instant::now(), vec![]);
        while t0.elapsed().as_secs_f64() < 1.0 {
            all.push(rate(128, once(128)));
            let t = Instant::now();
            while t.elapsed() < Duration::from_micros(gap) {
                std::hint::spin_loop();
            }
        }
        all.sort_by(f64::total_cmp);
        println!("  in bursts of some 0.1 ms, {gap} us of nothing after each: {:.1} at the median, {:.1} to {:.1} from the 10th to the 90th of a hundred", all[all.len() / 2], all[all.len() / 10], all[all.len() * 9 / 10]);
    }
}

/// Reads of an input small enough for the card's first cache, by where a thread group's reads lie.
fn reads(gpu: &Gpu, pool: vk::QueryPool, out: &Buffer) {
    println!("reads of a vec4 of an input of 8 KB (64 KB for the last two), G a second; what 32 threads beside each other read at once");
    let groups = 2048u32;
    for (what, size, step, at) in [
        ("all the same vec4", 512u32, 8u32, "b + {v}u"),
        ("32 vec4 in a row (512 bytes)", 512, 256, "b + {v}u * 32u + k"),
        ("4 threads a vec4, 64 bytes on", 512, 8, "b + {v}u + k / 4u * 4u"),
        ("every 64 bytes", 512, 4, "b + {v}u + k * 4u"),
        ("every 128 bytes (an IQ4_XS row's units)", 512, 8, "b + {v}u + k * 8u"),
        ("8 threads on one, then 128 bytes on", 512, 8, "b + {v}u + k / 8u * 8u"),
        ("as 8 threads a row: every 8th thread the same", 512, 8, "b + {v}u + k % 8u * 8u"),
        ("as 4 threads a row: every 4th thread the same", 512, 8, "b + {v}u + k % 4u * 8u"),
        ("every 1,024 bytes, 64 KB", 4096, 8, "b + {v}u + k * 64u"),
        ("every 2,048 bytes, 64 KB", 4096, 8, "b + {v}u + k * 128u"),
    ] {
        let loads: String = (0..8).map(|v| format!("        a += x[({}) & {}u];\n", at.replace("{v}", &v.to_string()), size - 1)).collect();
        let x = crate::model::filled(gpu, size as usize * 16, crate::model::Fill::Floats(-1.0, 1.0), 3);
        let kernel = gpu.kernel(&READS.replace("STEP", &step.to_string()).replace("LOADS", &loads), &[]);
        let s = alone(gpu, pool, &kernel, &gpu.bind(&kernel, &[&x, out]), (groups, 1));
        println!("  {what:<48} {:>8.1}", groups as f64 * 64.0 * 4096.0 / s / 1e9);
    }
}

/// Lookups, conversions and workgroups.
fn table(gpu: &Gpu, pool: vk::QueryPool, out: &Buffer) {
    let groups = 2048u32;
    let each = |s: f64| groups as f64 * 64.0 * 4096.0 / s / 1e9;
    let one = |source: &str, what: &str| {
        let kernel = gpu.kernel(source, &[]);
        println!("  {what:<48} {:>8.1}", each(alone(gpu, pool, &kernel, &gpu.bind(&kernel, &[out]), (groups, 1))));
    };
    println!("others, G a second");
    one(LOOKUPS, "lookups in 16 words of workgroup memory");
    if gpu.device.features().contains(wgpu::Features::SUBGROUP) {
        one(PASSES, "the same of a subgroup's threads");
    }
    one(&FLOATS.replace("HOW", "return vec4<f32>(unpack4xU8(q));"), "bytes made floats");
    one(&FLOATS.replace("HOW", "return bitcast<vec4<f32>>(unpack4xU8(q) | vec4<u32>(0x4b000000u)) - 8388608.0;"), "the same by an exponent and a subtraction");
    println!("workgroups of 64 threads, M a second");
    let memory = |words: usize| format!("var<workgroup> t: array<u32, {words}>;");
    let body = |words: usize| format!("    for (var i = lane; i < {words}u; i += 64u) {{\n        t[i] = i + group.x;\n    }}\n    workgroupBarrier();\n    if (lane == 0u) {{\n        out[group.x & 1023u] = t[(group.x & 63u) * {}u];\n    }}\n", words / 64);
    for (what, source, clear) in [
        ("with no workgroup memory".to_string(), GROUPS.replace("MEMORY", "").replace("BODY", "    if (lane == 0u) {\n        out[group.x & 1023u] = group.y;\n    }\n"), true),
        ("256 bytes of it, zeroed first, and a barrier".to_string(), GROUPS.replace("MEMORY", &memory(64)).replace("BODY", &body(64)), true),
        ("256 bytes of it, as it was, and a barrier".to_string(), GROUPS.replace("MEMORY", &memory(64)).replace("BODY", &body(64)), false),
        ("4 KB of it, zeroed first, and a barrier".to_string(), GROUPS.replace("MEMORY", &memory(1024)).replace("BODY", &body(1024)), true),
        ("4 KB of it, as it was, and a barrier".to_string(), GROUPS.replace("MEMORY", &memory(1024)).replace("BODY", &body(1024)), false),
    ] {
        let kernel = gpu.kernel_as(&source, &[], clear);
        let s = alone(gpu, pool, &kernel, &gpu.bind(&kernel, &[out]), (32768, 4));
        println!("  {what:<48} {:>8.1}", 32768.0 * 4.0 / s / 1e6);
    }
}

/// A layer's eight experts' bytes read from buffers of 256 of them, a dispatch a layer, over more
/// and more of the card's VRAM, as far as it has room with 3 GB left.
fn scattered(gpu: &Gpu, pool: vk::QueryPool, out: &Buffer) {
    const EXPERT: u64 = 1_703_936;
    let layer = 256 * EXPERT;
    let Some((budget, used)) = gpu.vram() else { return };
    let most = (budget.saturating_sub(used + 3_000_000_000) / layer).min(40) as usize;
    println!("eight experts of 1.7 MB a dispatch, read and no more, the dispatches one after another over layers of 256 experts (0.44 GB each); GB/s at the median");
    let mut held = vec![];
    while held.len() < most {
        let Some(one) = gpu.vram_raw(layer) else { break };
        held.push(one);
    }
    gpu.wait();
    let kernel = gpu.kernel(CHUNKS, &[]);
    let mut r = Rng::new(5);
    let mut spans: Vec<usize> = [1usize, 4, 10, 20, 30, 40].into_iter().filter(|&n| n < held.len()).collect();
    spans.push(held.len());
    for layers in spans.into_iter().filter(|&n| n > 0) {
        // 80 dispatches, each on the next of the layers, its experts at random.
        let binds: Vec<BindGroup> = (0..80)
            .map(|i| {
                let at: Vec<u8> = (0..8).flat_map(|_| ((r.next() % 256) as u32 * (EXPERT / 16) as u32).to_le_bytes()).collect();
                gpu.bind(&kernel, &[&held[i % layers].0, &gpu.weights(&at), out])
            })
            .collect();
        let groups = (EXPERT / 16 / 1024) as u32; // 1,024 vec4 a workgroup
        let (_, s) = timed(gpu, pool, 7, |enc| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&kernel);
            for b in &binds {
                pass.set_bind_group(0, b, &[]);
                pass.dispatch_workgroups(groups, 8, 1);
            }
        });
        let bytes = 80.0 * 8.0 * groups as f64 * 16384.0;
        println!("  over {layers:>2} layers, {:>5.2} GB: {:>7.1} GB/s, {:.2} us an expert", layers as f64 * layer as f64 / 1e9, bytes / s / 1e9, s * 1e6 / 640.0);
    }
    if let Some([budget, used, ram]) = gpu.heaps() {
        println!("  with them held: {:.2} GB used of a budget of {:.2}, {:.2} GB of this program's in RAM", used as f64 / 1e9, budget as f64 / 1e9, ram as f64 / 1e9);
    }
    let (buffers, memories): (Vec<_>, Vec<_>) = held.into_iter().map(|(buffer, _, memory)| (buffer, memory)).unzip();
    drop(buffers);
    gpu.wait();
    memories.into_iter().for_each(|memory| gpu.free(memory));
}
