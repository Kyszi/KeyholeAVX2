//! The copy engine fetching a few of a written layer's RAM experts into VRAM: what the GPU computing a share
//! of those experts would wait for (results/qwen4-35b.md, "The GPU's share of a written pass's RAM experts,
//! priced").
//!
//!   kbench dmashare [TRIALS]
//!
//! 1 GiB of RAM the process allocates, as the store does, taken by the GPU as memory of its own
//! (`Importer`, as direct.rs takes the store's); G experts of UD-Q5_K_M's size (2,301,952 bytes) at
//! random places in it, copied by the copy engine (`Dma::copy`) into VRAM. Timed on the CPU's clock from
//! the call to the CPU seeing the copies' event: alone, and beside a kernel on wgpu's queue that reads
//! 192 MB of VRAM (as a layer's VRAM experts read theirs), the copies given 30 us after that kernel was
//! submitted. Then 12 threads reading 4 GB of locked RAM, as the CPU's experts read the store: their rate
//! alone, and while the copy engine fetches G experts every 500 us (a layer of a pass of eight positions).

use crate::cpu::{readers_of, RamReading};
use keyhole_engine::gpu::Gpu;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::thread;
use std::time::{Duration, Instant};

const EXPERT: u64 = 2_301_952; // UD-Q5_K_M's: gate and up in Q5_K, down in Q6_K, 2,048 by 512
const SOURCE: usize = 1 << 30;

const READ: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    var acc = vec4<u32>(0u);
    let stride = n.x * 256u;
    for (var i = id.x; i < arrayLength(&src); i += stride) {
        acc ^= src[i];
    }
    out[id.x] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}
"#;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn spin(us: f64) {
    let t = Instant::now();
    while t.elapsed().as_secs_f64() * 1e6 < us {
        std::hint::spin_loop();
    }
}

pub fn dmashare(trials: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let dma = gpu.dma.clone().expect("a copy engine (KEYHOLE_DMA unset)");
    let layout = std::alloc::Layout::from_size_align(SOURCE, 1 << 16).unwrap();
    // Safety: a fresh allocation of SOURCE bytes, filled before the GPU takes it, freed never (the program ends).
    let at = unsafe { std::alloc::alloc(layout) };
    assert!(!at.is_null(), "no {SOURCE} bytes of RAM");
    unsafe { std::ptr::write_bytes(at, 0x5a, SOURCE) };
    let importer = gpu.importer().expect("a device that takes RAM the process allocated (VK_EXT_external_memory_host)");
    // Safety: `at` stays allocated for the program's life.
    let taken = unsafe { importer.import(&[(at as usize, SOURCE)]) };
    let source = taken.first().expect("the driver took the RAM").1;
    let (_dst_buffer, dst, _memory) = gpu.vram_raw(8 * EXPERT).expect("VRAM for 8 experts");
    let event = gpu.event();
    // The kernel that keeps wgpu's queue reading VRAM: 192 MB, some 350 us at the card's rate.
    let load = gpu.storage(192 << 20);
    let out = gpu.storage(1024 * 256 * 4);
    let kernel = gpu.kernel(READ, &[]);
    let bind = gpu.bind(&kernel, &[&load, &out]);
    let busy = || {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            keyhole_engine::gpu::run(&mut pass, &kernel, &bind, (1024, 1));
        }
        gpu.queue.submit([enc.finish()]);
    };
    let mut seed = 12345u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let slots = (SOURCE as u64 / EXPERT) as u64;
    // One fetch of `g` experts: the call's time and the time until the CPU sees the event, us.
    let mut fetch = |g: usize| -> (f64, f64) {
        let regions: Vec<_> = (0..g).map(|i| (source, (next() % slots) * EXPERT / 4096 * 4096, dst, i as u64 * EXPERT, EXPERT)).collect();
        let t0 = Instant::now();
        // Safety: the regions are within the imported RAM and the VRAM buffer, and nothing else touches them.
        let work = unsafe { dma.copy(&regions, Some(event)) };
        let called = t0.elapsed().as_secs_f64() * 1e6;
        while !gpu.is_set(event) {
            std::hint::spin_loop();
        }
        let seen = t0.elapsed().as_secs_f64() * 1e6;
        dma.wait(work);
        gpu.reset(event);
        (called, seen)
    };
    for _ in 0..5 {
        fetch(8); // the first touch of both
    }
    println!("the copy engine fetching G experts of {EXPERT} bytes from RAM the GPU took into VRAM, us on the CPU's clock, the median of {trials}:");
    println!("{:>4} {:>12} {:>12} {:>10} {:>14} {:>14} {:>10}", "G", "alone: call", "seen", "GB/s", "beside: call", "seen", "GB/s");
    for g in [1usize, 2, 3, 4, 6, 8] {
        let (mut a, mut b) = ((vec![], vec![]), (vec![], vec![]));
        for _ in 0..trials {
            let (c, s) = fetch(g);
            a.0.push(c);
            a.1.push(s);
            busy();
            spin(30.0);
            let (c, s) = fetch(g);
            b.0.push(c);
            b.1.push(s);
            gpu.wait();
        }
        let rate = |us: f64| g as f64 * EXPERT as f64 / us / 1e3;
        let (sa, sb) = (median(a.1), median(b.1));
        println!("{g:>4} {:>12.1} {:>12.1} {:>10.1} {:>14.1} {:>14.1} {:>10.1}", median(a.0), sa, rate(sa), median(b.0), sb, rate(sb));
    }
    // The CPU's readers alone, and with the copy engine fetching G experts every 500 us.
    let ram = RamReading::new(4 << 30);
    println!("12 threads reading 4 GB of locked RAM, GB/s: alone, and while the copy engine fetches G experts every 500 us");
    for g in [0usize, 1, 2, 3, 4] {
        let (stop, read) = (AtomicBool::new(false), AtomicU64::new(0));
        let mut rate = 0.0;
        thread::scope(|s| {
            readers_of(s, &ram, 12, &stop, &read);
            thread::sleep(Duration::from_millis(150));
            let (t0, b0) = (Instant::now(), read.load(Relaxed));
            while t0.elapsed() < Duration::from_millis(600) {
                let t = Instant::now();
                if g > 0 {
                    fetch(g);
                }
                while t.elapsed() < Duration::from_micros(500) {
                    std::hint::spin_loop();
                }
            }
            rate = (read.load(Relaxed) - b0) as f64 / t0.elapsed().as_secs_f64() / 1e9;
            stop.store(true, Relaxed);
        });
        println!("  G = {g}: {rate:.1}");
    }
}
