//! Keys and values read from RAM by a kernel (`hostgather`), a probe for keeping a long
//! context's keys and values in RAM and only a cache of the blocks the indexer chooses in VRAM.
//!
//! A block is 4 positions of one attention layer's keys and values in f32 (2 key heads of 256
//! dims each): 16,384 bytes. GATHER copies a list of blocks, a workgroup a block, from a buffer
//! to the slots of a cache in VRAM. The source is in RAM (`Gpu::host_storage`, read over the
//! card's link) or, for comparison, in VRAM. Timed on the GPU's clock for lists of 1 to 2,048
//! blocks in one dispatch, and as a token would ask for them: twelve dispatches, one an attention
//! layer, in one pass. The copied words are checked against the source.

use crate::step::{encoder, timed};
use keyhole_engine::gpu::Gpu;
use wgpu::ComputePipeline;

const BLOCK: u64 = 16384; // bytes: 4 positions x (keys + values) x 2 heads x 256 dims x 4
const SOURCE_BLOCKS: u64 = 32768; // a layer's keys and values at a context of 131,072
const CACHE_BLOCKS: u64 = 2048;

const GATHER: &str = r#"
@group(0) @binding(0) var<storage, read> list: array<vec2<u32>>;      // [entry]: (source block, cache slot)
@group(0) @binding(1) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> cache: array<vec4<u32>>;

const VEC = 1024u; // vec4s in a block

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let e = list[group.x];
    let s = e.x * VEC + lane;
    let d = e.y * VEC + lane;
    let a = src[s];
    let b = src[s + 256u];
    let c = src[s + 512u];
    let f = src[s + 768u];
    cache[d] = a;
    cache[d + 256u] = b;
    cache[d + 512u] = c;
    cache[d + 768u] = f;
}
"#;

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn word(i: u64) -> u32 {
    (i as u32).wrapping_mul(2654435761).rotate_left(13) ^ 0x5bd1e995
}

pub fn host_gather(runs: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let bytes = SOURCE_BLOCKS * BLOCK;
    let (host, at) = gpu.host_storage(bytes, false);
    // Safety: `at` is the host buffer's `bytes` bytes, mapped for the program's life.
    let words = unsafe { std::slice::from_raw_parts_mut(at as *mut u32, (bytes / 4) as usize) };
    words.iter_mut().enumerate().for_each(|(i, w)| *w = word(i as u64));
    keyhole_engine::gpu::wrote_host();
    let vram = gpu.storage(bytes);
    let mut enc = encoder(&gpu);
    enc.copy_buffer_to_buffer(&host, 0, &vram, 0, bytes);
    gpu.queue.submit([enc.finish()]);
    gpu.wait();
    let cache = gpu.storage(CACHE_BLOCKS * BLOCK);
    let pipe: ComputePipeline = gpu.kernel(GATHER, &[]);
    // Blocks spread over the source as the indexer's choices are (a fixed scramble), each to a slot of its own.
    let list_of = |m: u64, salt: u64| -> Vec<u32> {
        let mut seen = std::collections::HashSet::new();
        let mut out = vec![];
        let mut x = 0x9e3779b97f4a7c15u64 ^ salt;
        while (out.len() as u64) < 2 * m {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let b = (x >> 33) % SOURCE_BLOCKS;
            if seen.insert(b) {
                out.push(b as u32);
                out.push((out.len() as u32 - 1) / 2);
            }
        }
        out
    };
    let pool = gpu.stamps(2);
    println!("a block is {BLOCK} bytes; the source holds {SOURCE_BLOCKS} blocks ({:.0} MB), the cache {CACHE_BLOCKS}", bytes as f64 / 1e6);
    println!("{:>8} {:>10} | {:>12} {:>12} {:>8} | {:>12} {:>12} {:>8}", "blocks", "MB", "RAM: best us", "median us", "GB/s", "VRAM: best", "median", "GB/s");
    for m in [1u64, 16, 64, 128, 256, 512, 1024, 2048] {
        let list = gpu.weights(&u32_bytes(&list_of(m, m)));
        let (from_host, from_vram) = (gpu.bind(&pipe, &[&list, &host, &cache]), gpu.bind(&pipe, &[&list, &vram, &cache]));
        let time = |bind: &wgpu::BindGroup| {
            timed(&gpu, pool, runs, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, bind, &[]);
                pass.dispatch_workgroups(m as u32, 1, 1);
            })
        };
        let ((hb, hm), (vb, vm)) = (time(&from_host), time(&from_vram));
        let mb = (m * BLOCK) as f64 / 1e6;
        println!("{m:>8} {mb:>10.2} | {:>12.1} {:>12.1} {:>8.1} | {:>12.1} {:>12.1} {:>8.1}", hb * 1e6, hm * 1e6, mb / 1e3 / hm, vb * 1e6, vm * 1e6, mb / 1e3 / vm);
    }
    // A token: twelve layers, each its own list, one dispatch each in one pass.
    println!("a token's twelve dispatches in one pass, blocks a layer:");
    for m in [16u64, 64, 128, 170] {
        let lists: Vec<_> = (0..12).map(|l| gpu.weights(&u32_bytes(&list_of(m, 1000 + 17 * l + m)))).collect();
        let (host_binds, vram_binds): (Vec<_>, Vec<_>) = lists.iter().map(|list| (gpu.bind(&pipe, &[list, &host, &cache]), gpu.bind(&pipe, &[list, &vram, &cache]))).unzip();
        let time = |binds: &[wgpu::BindGroup]| {
            timed(&gpu, pool, runs, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                for b in binds {
                    pass.set_bind_group(0, b, &[]);
                    pass.dispatch_workgroups(m as u32, 1, 1);
                }
            })
        };
        let ((hb, hm), (vb, vm)) = (time(&host_binds), time(&vram_binds));
        let mb = (12 * m * BLOCK) as f64 / 1e6;
        println!("  {m:>4} a layer, {mb:6.2} MB a token: from RAM best {:.1} us, median {:.1} ({:.1} GB/s); from VRAM best {:.1}, median {:.1}", hb * 1e6, hm * 1e6, mb / 1e3 / hm, vb * 1e6, vm * 1e6);
    }
    // The bits: the last list of 2,048 from RAM, read back against the source's words.
    let entries = list_of(2048, 2048);
    let list = gpu.weights(&u32_bytes(&entries));
    let bind = gpu.bind(&pipe, &[&list, &host, &cache]);
    let mut enc = encoder(&gpu);
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(2048, 1, 1);
    }
    let staging = gpu.staging(CACHE_BLOCKS * BLOCK);
    enc.copy_buffer_to_buffer(&cache, 0, &staging, 0, CACHE_BLOCKS * BLOCK);
    gpu.queue.submit([enc.finish()]);
    let mut bad = 0usize;
    gpu.read(&[&staging], |_, back| {
        for pair in entries.chunks_exact(2) {
            let (b, s) = (pair[0] as u64, pair[1] as u64);
            for w in 0..BLOCK / 4 {
                let got = u32::from_le_bytes(back[((s * BLOCK) + 4 * w) as usize..][..4].try_into().unwrap());
                bad += (got != word(b * BLOCK / 4 + w)) as usize;
            }
        }
    });
    println!("the bits: {} of {} words copied from RAM differ from the source", bad, 2048 * BLOCK / 4);
}

/// `resolve` and `gather` of KEYHOLE_KVRAM (qwen4_kernels/kvram.rs) as a written token of
/// Qwen4-35B-A3B runs them at a context of 262,144 in 16 bits with the cache's default of 20,480
/// slots: ten layers, each cache holding the latest 20,480 blocks at random ages and the pool every
/// older one; a token at position 200,000 that chose 512 blocks (128 of them the latest in a row),
/// `m` of them in the pool, and files a block of its own, which sends a slot's block to the pool.
/// Timed on the GPU's clock, the caches put back as they were before every run: one layer's
/// `resolve` (what a token waits for), the ten layers' (which overlap, each a workgroup), and the ten
/// layers' with `gather` after each.
pub fn kv_cache(runs: usize) {
    use keyhole_engine::qwen4_kernels as k;
    const CTX: usize = 262_144;
    const SLOTS: usize = 20_480;
    const BUDGET: usize = 512;
    const KEY: usize = 1024; // bytes of a position's keys of a layer: 2 heads of 256 in 16 bits
    const POOL: u32 = 0x4000_0000;
    // KBENCH_POS=199999: the token's own block is the latest one, which the cache holds.
    let pos_: usize = std::env::var("KBENCH_POS").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000);
    #[allow(non_snake_case)]
    let POS = pos_;
    let (blocks, layers, none) = (CTX / 4, 10, u32::MAX);
    let top = POS.div_ceil(4); // the block after the last one filed
    let (latest, pool_slots) = (top - SLOTS, blocks - SLOTS); // the first block the cache holds; the pool's slots
    let gpu = Gpu::new().expect("a GPU");
    let f = |v: usize| v as f64;
    let resolve = gpu.kernel(&k::resolve(SLOTS), &[("BUDGET", f(BUDGET)), ("SLOTS", f(SLOTS)), ("WORDS", f(blocks / 32))]);
    // KBENCH_GROUPS=N: `gather` in N workgroups for the engine's 256.
    let groups: u32 = std::env::var("KBENCH_GROUPS").ok().and_then(|v| v.parse().ok()).unwrap_or(k::GATHER_GROUPS);
    let gather = gpu.kernel(&k::gather(), &[("VEC", f(4 * KEY / 16)), ("GROUPS", groups as f64)]);
    let bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: usize| {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (x >> 33) as usize % n
    };
    // Before every run: block b of the latest in slot b - latest, stamped 1 to 999 runs ago at random;
    // an older one in the pool at slot b; the pool's other slots on its stack.
    let table: Vec<u32> = (0..blocks).map(|b| if b >= top { none } else if b >= latest { (b - latest) as u32 } else { POOL | b as u32 }).collect();
    let owner: Vec<u32> = (0..SLOTS).map(|s| (latest + s) as u32).collect();
    let stamp: Vec<u32> = (0..SLOTS).map(|_| 1 + next(999) as u32).collect();
    let free: Vec<u32> = (latest..pool_slots).rev().map(|s| s as u32).collect();
    // The queue of slots to give, as a run before made it (KBENCH_QUEUE=0: none, so that the run ranks
    // every slot): the 4,096 used least lately, all of them before the run's clock.
    let made = std::env::var("KBENCH_QUEUE").map_or(true, |v| v != "0");
    let mut by_age: Vec<u32> = (0..SLOTS as u32).collect();
    by_age.sort_by_key(|&s| (stamp[s as usize], s));
    let queue: Vec<u32> = by_age[..4096].to_vec();
    let state = [1000u32, SLOTS as u32, 0, 0, 0, 0, 0, 0, free.len() as u32, 0, 0, if made { 4096 } else { 0 }, 999, 0, 0, 0];
    let caches: Vec<[wgpu::Buffer; 9]> = (0..layers)
        .map(|_| {
            let pool = || gpu.host_storage((pool_slots * 4 * KEY) as u64, false).0;
            [gpu.storage(blocks as u64 * 4), gpu.storage(SLOTS as u64 * 4), gpu.storage(SLOTS as u64 * 4), gpu.storage(64), gpu.storage(SLOTS as u64 * 16), pool(), pool(), gpu.storage(pool_slots as u64 * 4), gpu.storage(SLOTS as u64 * 4)]
        })
        .collect();
    let cache = [gpu.storage((SLOTS * 4 * KEY) as u64), gpu.storage((SLOTS * 4 * KEY) as u64)];
    let params = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(POS, 1));
    let pool = gpu.stamps(2);
    let busy = [gpu.storage(256 << 20), gpu.storage(256 << 20)];
    println!("resolve and gather of a token at position {POS}: a cache of {SLOTS} blocks a layer holding the latest, 512 chosen (128 of them the latest in a row), m of them in the pool, and the token's own block new");
    // KBENCH_M=0,16,24: the counts of blocks in the pool to time.
    let counts: Vec<usize> = std::env::var("KBENCH_M").ok().map_or(vec![0, 8, 16, 32, 64, 128], |v| v.split(',').filter_map(|m| m.parse().ok()).collect());
    for m in counts {
        let mut chosen: std::collections::BTreeSet<u32> = (top - 128..top).map(|b| b as u32).collect();
        while chosen.len() < BUDGET - m {
            chosen.insert((latest + next(SLOTS)) as u32);
        }
        while chosen.len() < BUDGET {
            chosen.insert(next(latest) as u32);
        }
        let list = gpu.weights(&bytes(&chosen.into_iter().collect::<Vec<u32>>()));
        let binds: Vec<[wgpu::BindGroup; 2]> = caches
            .iter()
            .map(|c| [gpu.bind(&resolve, &[&params, &list, &c[0], &c[1], &c[2], &c[3], &c[4], &c[7], &c[8]]), gpu.bind(&gather, &[&c[3], &c[4], &c[5], &c[6], &cache[0], &cache[1]])])
            .collect();
        let put_back = || {
            for c in &caches {
                gpu.queue.write_buffer(&c[0], 0, &bytes(&table));
                gpu.queue.write_buffer(&c[1], 0, &bytes(&owner));
                gpu.queue.write_buffer(&c[2], 0, &bytes(&stamp));
                gpu.queue.write_buffer(&c[3], 0, &bytes(&state));
                gpu.queue.write_buffer(&c[7], 0, &bytes(&free));
                gpu.queue.write_buffer(&c[8], 0, &bytes(&queue));
            }
            gpu.wait();
        };
        let mut line = format!("  m {m:>3}:");
        for (what, ten, with_gather) in [("resolve, one layer", false, false), ("ten layers", true, false), ("with gather", true, true)] {
            let mut t = vec![];
            for _ in 0..runs {
                put_back();
                // Some 15 ms of copies first, which keep the card's clocks where a token's work keeps
                // them; the kernels wait for them (their lists are written last).
                let mut enc = encoder(&gpu);
                for _ in 0..16 {
                    enc.copy_buffer_to_buffer(&busy[0], 0, &busy[1], 0, busy[0].size());
                }
                for c in &caches {
                    enc.copy_buffer_to_buffer(&busy[0], 0, &c[4], 0, 16);
                }
                gpu.stamp(&mut enc, pool, 0, Some(2));
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for b in &binds[..if ten { layers } else { 1 }] {
                        pass.set_pipeline(&resolve);
                        pass.set_bind_group(0, &b[0], &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                        if with_gather {
                            pass.set_pipeline(&gather);
                            pass.set_bind_group(0, &b[1], &[]);
                            pass.dispatch_workgroups(groups, 1, 1);
                        }
                    }
                }
                gpu.stamp(&mut enc, pool, 1, None);
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                let at = gpu.stamped(pool, 2);
                t.push((at[1] - at[0]) as f64 / 1e9);
            }
            t.sort_by(f64::total_cmp);
            line += &format!(" {what} {:.1} us;", t[runs / 2] * 1e6);
        }
        // What the first layer's resolve did: its state after one more run.
        put_back();
        let mut enc = encoder(&gpu);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&resolve);
            pass.set_bind_group(0, &binds[0][0], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let staging = gpu.staging(64);
        enc.copy_buffer_to_buffer(&caches[0][3], 0, &staging, 0, 64);
        gpu.queue.submit([enc.finish()]);
        gpu.read(&[&staging], |_, back| {
            let w: Vec<u32> = back.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            line += &format!(" its state: listed {}, found {}, read {}, new {}, written {}, faults {}, the pool's free {} of {}", w[2], w[4], w[5], w[6], w[9], w[3], w[8], free.len());
        });
        println!("{line}");
    }
}
