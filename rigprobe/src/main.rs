//! rigprobe: measures what this PC can deliver per token.
//!
//! - RAM read bandwidth at 1, 4, 8 and 16 threads (1 GiB buffer per thread)
//! - Per test directory: sequential and 4K random read, unbuffered, on a temporary
//!   file of random data that is deleted afterwards
//! - GPU (Vulkan via wgpu): adapter info, host-to-VRAM upload, naive GEMV throughput
//! - CPU kernel: GEMV over IQ4_NL weights held in RAM (AVX-512, or AVX2 where the CPU has no AVX-512)
//! - Model file (--model FILE, read-only): random reads of expert-sized pieces, unbuffered
//!
//! Writes results/rig.json and prints a per-token budget for 5, 10 and 20 tok/s.
//!
//! Usage: rigprobe [--out PATH] [--file-gb N] [--only ram,disk,gpu,kernel,model] [--model FILE] [TEST_DIR ...]
//! Sections not measured in this run are kept from the existing output file.

use keyhole_engine::mxfp4;
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::hint::black_box;
#[cfg(windows)]
use std::os::windows::fs::{FileExt, OpenOptionsExt};
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Barrier};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
#[cfg(windows)]
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
#[cfg(target_os = "linux")]
const FILE_FLAG_NO_BUFFERING: i32 = libc::O_DIRECT; // the Linux unbuffered flag, whose value is the architecture's

/// Windows' `seek_read` and `seek_write` on Linux: `read_at` and `write_at`, the same for
/// these callers (the cursor's move is not relied on).
#[cfg(target_os = "linux")]
trait SeekExt {
    fn seek_read(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize>;
    fn seek_write(&self, buf: &[u8], offset: u64) -> std::io::Result<usize>;
}
#[cfg(target_os = "linux")]
impl SeekExt for std::fs::File {
    fn seek_read(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
        std::os::unix::fs::FileExt::read_at(self, buf, offset)
    }
    fn seek_write(&self, buf: &[u8], offset: u64) -> std::io::Result<usize> {
        std::os::unix::fs::FileExt::write_at(self, buf, offset)
    }
}
const TOK_PER_S: [f64; 3] = [5.0, 10.0, 20.0];

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

/// splitmix64 step: maps a position to a pseudo-random word. Fills the test file (so
/// any block can be verified from its offset alone) and doubles as a cheap RNG.
fn mix(z: u64) -> u64 {
    let z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------- RAM

#[cfg(windows)]
#[repr(C)]
struct MemoryStatusEx {
    length: u32,
    memory_load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page_file: u64,
    avail_page_file: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended_virtual: u64,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
}

/// (total physical bytes, available physical bytes)
#[cfg(windows)]
fn mem_status() -> (u64, u64) {
    let mut m: MemoryStatusEx = unsafe { std::mem::zeroed() };
    m.length = std::mem::size_of::<MemoryStatusEx>() as u32;
    assert!(unsafe { GlobalMemoryStatusEx(&mut m) } != 0, "GlobalMemoryStatusEx failed");
    (m.total_phys, m.avail_phys)
}

/// (total physical bytes, available physical bytes), from /proc/meminfo.
#[cfg(target_os = "linux")]
fn mem_status() -> (u64, u64) {
    let meminfo = fs::read_to_string("/proc/meminfo").expect("read /proc/meminfo");
    let field = |name: &str| {
        meminfo
            .lines()
            .find_map(|l| l.strip_prefix(name))
            .and_then(|v| v.split_whitespace().next())
            .and_then(|v| v.parse::<u64>().ok())
            .map(|kb| kb * 1024)
            .unwrap_or_else(|| panic!("/proc/meminfo has no {name}"))
    };
    (field("MemTotal:"), field("MemAvailable:"))
}

/// Bytes per second read by `threads` threads, each summing its own 1 GiB buffer.
fn ram_read(threads: usize, passes: usize) -> f64 {
    let words = GIB / 8;
    let (ready, start) = (Barrier::new(threads + 1), Barrier::new(threads + 1));
    let t0 = std::thread::scope(|s| {
        for t in 0..threads as u64 {
            let (ready, start) = (&ready, &start);
            s.spawn(move || {
                // Writing every word commits the pages before the clock starts.
                let buf: Vec<u64> = (0..words).map(|i| (i ^ t) | 1).collect();
                ready.wait();
                start.wait();
                for _ in 0..passes {
                    black_box(black_box(&buf).iter().fold(0u64, |a, &v| a.wrapping_add(v)));
                }
            });
        }
        ready.wait();
        let t0 = Instant::now();
        start.wait();
        t0
    });
    (threads * passes) as f64 * GIB as f64 / t0.elapsed().as_secs_f64()
}

fn ram() -> Value {
    let (total, avail_at_start) = mem_status();
    let read: Vec<Value> = [1usize, 4, 8, 16]
        .iter()
        .map(|&threads| {
            // Buffers plus 1 GiB headroom: a run that pages out measures the pagefile.
            let need = (threads as u64 + 1) * GIB;
            let avail = mem_status().1;
            if avail < need {
                let why = format!(
                    "{:.1} GiB available, {:.1} GiB needed",
                    avail as f64 / GIB as f64,
                    need as f64 / GIB as f64
                );
                eprintln!("ram: {threads:>2} threads  SKIPPED ({why})");
                return json!({"threads": threads, "skipped": why});
            }
            let best = (0..3).map(|_| ram_read(threads, 6)).fold(0.0, f64::max);
            eprintln!("ram: {threads:>2} threads  {:.1} GiB/s", best / GIB as f64);
            json!({"threads": threads, "bytes_per_s": best})
        })
        .collect();
    json!({
        "unix_time": now(),
        "total_bytes": total,
        "avail_bytes_at_start": avail_at_start,
        "buffer_bytes_per_thread": GIB,
        "read": read,
    })
}

// ---------------------------------------------------------------- disk

/// Page-aligned memory, required by FILE_FLAG_NO_BUFFERING.
#[derive(Clone, Copy)]
#[repr(align(4096))]
struct Page(#[allow(dead_code)] [u8; 4096]); // only touched through page_bytes

fn pages(bytes: u64) -> Vec<Page> {
    vec![Page([0; 4096]); (bytes / 4096) as usize]
}

fn page_bytes(v: &mut [Page]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4096) }
}

/// Deletes the test file (and its directory, if empty) even when a benchmark panics.
struct TestFile(PathBuf);

impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        if let Some(dir) = self.0.parent() {
            let _ = fs::remove_dir(dir);
        }
    }
}

fn write_test_file(path: &Path, size: u64) -> std::io::Result<()> {
    let f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING)
        .open(path)?;
    f.set_len(size)?;
    let mut buf = pages(16 * MIB);
    let buf = page_bytes(&mut buf);
    let mut off = 0;
    while off < size {
        for (i, word) in buf.chunks_exact_mut(8).enumerate() {
            word.copy_from_slice(&mix(off / 8 + i as u64).to_le_bytes());
        }
        let n = f.seek_write(buf, off)?;
        assert_eq!(n, buf.len(), "short write at {off}");
        off += n as u64;
    }
    f.sync_all()
}

/// (bytes per second, reads per second) over `secs` seconds at queue depth `qd`.
/// `verify` checks each block against the test file's contents; off for any other file.
// shortcut: queue depth = that many blocking threads, each with its own handle. CPU-bound
// somewhere above ~1M IOPS; move to IOCP or IoRing if a drive ever saturates it.
fn disk_read(path: &Path, size: u64, block: u64, qd: usize, random: bool, secs: f64, verify: bool) -> (f64, f64) {
    let ops = AtomicU64::new(0);
    let start = Barrier::new(qd + 1);
    let t0 = std::thread::scope(|s| {
        for t in 0..qd as u64 {
            let (ops, start) = (&ops, &start);
            s.spawn(move || {
                let f = OpenOptions::new()
                    .read(true)
                    .custom_flags(FILE_FLAG_NO_BUFFERING)
                    .open(path)
                    .expect("open test file");
                let mut buf = pages(block);
                let buf = page_bytes(&mut buf);
                // Sequential: each thread streams through its own slice of the file.
                let blocks = size / block;
                let (first, span) = if random { (0, blocks) } else { (blocks / qd as u64 * t, blocks / qd as u64) };
                let (mut rng, mut next, mut done) = (mix(t), 0u64, 0u64);
                start.wait();
                let deadline = Instant::now() + Duration::from_secs_f64(secs);
                while Instant::now() < deadline {
                    let b = if random {
                        rng = mix(rng);
                        rng % span
                    } else {
                        next += 1;
                        (next - 1) % span
                    };
                    let off = (first + b) * block;
                    let n = f.seek_read(buf, off).expect("read test file");
                    assert_eq!(n as u64, block, "short read at {off}");
                    let got = u64::from_le_bytes(buf[..8].try_into().unwrap());
                    assert!(!verify || got == mix(off / 8), "wrong data at {off}");
                    done += 1;
                }
                ops.fetch_add(done, Ordering::Relaxed);
            });
        }
        let t0 = Instant::now();
        start.wait();
        t0
    });
    let per_s = ops.into_inner() as f64 / t0.elapsed().as_secs_f64();
    (per_s * block as f64, per_s)
}

fn disk(dir: &Path, size: u64) -> std::io::Result<Value> {
    fs::create_dir_all(dir)?;
    let file = TestFile(dir.join("rigprobe-test.bin"));
    eprintln!("disk {}: writing {} GiB test file", dir.display(), size / GIB);
    write_test_file(&file.0, size)?;
    let seq: Vec<Value> = [1usize, 8]
        .iter()
        .map(|&qd| {
            let (bytes_per_s, _) = disk_read(&file.0, size, MIB, qd, false, 4.0, true);
            eprintln!("disk {}: seq 1M QD{qd:<3} {:.0} MiB/s", dir.display(), bytes_per_s / MIB as f64);
            json!({"qd": qd, "bytes_per_s": bytes_per_s})
        })
        .collect();
    let rand: Vec<Value> = [1usize, 8, 32, 128]
        .iter()
        .map(|&qd| {
            let (bytes_per_s, iops) = disk_read(&file.0, size, 4096, qd, true, 4.0, true);
            eprintln!("disk {}: rand 4K QD{qd:<3} {iops:.0} IOPS", dir.display());
            json!({"qd": qd, "iops": iops, "bytes_per_s": bytes_per_s, "mean_latency_us": qd as f64 / iops * 1e6})
        })
        .collect();
    Ok(json!({
        "unix_time": now(),
        "dir": dir.display().to_string(),
        "file_bytes": size,
        "seq_1m": seq,
        "rand_4k": rand,
    }))
}

/// What a cache miss costs: unbuffered random reads of expert-sized pieces of the real
/// model file. Read-only. One gpt-oss expert is three 4.4 MB matrices, stored apart in
/// the GGUF (three reads); stored together it would be one 13.2 MB read.
fn model_read(path: &Path) -> std::io::Result<Value> {
    let size = fs::metadata(path)?.len();
    let reads: Vec<Value> = [("one matrix", 1076 * 4096u64), ("one expert", 3228 * 4096)]
        .iter()
        .flat_map(|&(what, block)| [1usize, 3, 8].map(|qd| (what, block, qd)))
        .map(|(what, block, qd)| {
            let (bytes_per_s, _) = disk_read(path, size, block, qd, true, 4.0, false);
            eprintln!("model file: {what} ({:.1} MB) at random, QD{qd}  {:.2} GB/s", block as f64 / 1e6, bytes_per_s / 1e9);
            json!({"what": what, "block_bytes": block, "qd": qd, "bytes_per_s": bytes_per_s})
        })
        .collect();
    Ok(json!({"unix_time": now(), "file": path.display().to_string(), "file_bytes": size, "reads": reads}))
}

// ---------------------------------------------------------------- GPU

const COLS: u64 = 4096;

/// y = W x, one row per invocation. Deliberately naive: this is a floor for how many
/// bytes of weights the GPU can pull through a dot product per second.
const GEMV_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base = gid.x * 4096u;
    var acc = vec4<f32>(0.0);
    for (var j = 0u; j < 4096u; j += 4u) {
        acc += vec4<f32>(w[base + j], w[base + j + 1u], w[base + j + 2u], w[base + j + 3u])
             * vec4<f32>(x[j], x[j + 1u], x[j + 2u], x[j + 3u]);
    }
    y[gid.x] = acc.x + acc.y + acc.z + acc.w;
}
"#;

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// Position -> f32 in [-1, 1).
fn unit(i: u64) -> f32 {
    (mix(i) >> 40) as f32 / 8_388_608.0 - 1.0
}

/// Blocks until everything submitted so far has finished on the GPU.
fn wait_idle(device: &wgpu::Device, queue: &wgpu::Queue) {
    let (tx, rx) = mpsc::channel();
    queue.on_submitted_work_done(move || {
        let _ = tx.send(());
    });
    while rx.try_recv().is_err() {
        device.poll(wgpu::Maintain::Wait);
    }
}

/// Upload by memcpy straight into mapped VRAM. With Resizable BAR the driver exposes
/// device-local memory that is also host-visible; wgpu never picks that memory type, so
/// this one measurement goes through ash on wgpu's own Vulkan device.
unsafe fn direct_upload(
    raw: &ash::Device,
    props: &ash::vk::PhysicalDeviceMemoryProperties,
    src: &[u8],
    when: &str,
) -> Result<Value, String> {
    use ash::vk;
    let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
    let index = (0..props.memory_type_count)
        .find(|&i| props.memory_types[i as usize].property_flags.contains(want))
        .ok_or("no host-visible device-local memory type (Resizable BAR off?)")?;
    let info = vk::MemoryAllocateInfo::default().allocation_size(src.len() as u64).memory_type_index(index);
    let mem = raw.allocate_memory(&info, None).map_err(|e| format!("allocate host-visible VRAM: {e}"))?;
    let result = raw
        .map_memory(mem, 0, src.len() as u64, vk::MemoryMapFlags::empty())
        .map_err(|e| format!("map VRAM: {e}"))
        .and_then(|p| {
            let dst = p as usize;
            let copy = |threads: usize| {
                let per = src.len() / threads;
                let t0 = Instant::now();
                std::thread::scope(|s| {
                    for (i, part) in src.chunks(per).enumerate() {
                        s.spawn(move || unsafe {
                            std::ptr::copy_nonoverlapping(part.as_ptr(), (dst + i * per) as *mut u8, part.len())
                        });
                    }
                });
                src.len() as f64 / t0.elapsed().as_secs_f64()
            };
            copy(1); // first touch
            // Two thread counts: if they match, the link is the limit, not the CPU.
            let rates: Vec<(usize, f64)> =
                [1usize, 8].iter().map(|&t| (t, (0..3).map(|_| copy(t)).fold(0.0, f64::max))).collect();
            // Read a slice back through the mapping. It checks the data, and its speed
            // tells real write-combined GPU memory (slow to read) from a RAM shadow (fast).
            let n = (4 * MIB as usize).min(src.len());
            let mut back = vec![0u8; n];
            let t0 = Instant::now();
            unsafe { std::ptr::copy_nonoverlapping(p as *const u8, back.as_mut_ptr(), n) };
            let readback = n as f64 / t0.elapsed().as_secs_f64();
            unsafe { raw.unmap_memory(mem) };
            if back != src[..n] {
                return Err("data read back from VRAM does not match".to_string());
            }
            let best = rates.iter().map(|r| r.1).fold(0.0, f64::max);
            eprintln!(
                "gpu: upload via direct memcpy, {when}: {:.1} GiB/s ({}), readback {:.2} GiB/s",
                best / GIB as f64,
                rates.iter().map(|(t, r)| format!("{t}T {:.1}", r / GIB as f64)).collect::<Vec<_>>().join(", "),
                readback / GIB as f64
            );
            Ok(json!({
                "memory_type_index": index,
                "memcpy": rates.iter().map(|(t, r)| json!({"threads": t, "bytes_per_s": r})).collect::<Vec<_>>(),
                "readback_bytes_per_s": readback,
                "bytes_per_s": best,
            }))
        });
    raw.free_memory(mem, None);
    result
}

/// One hand-off through raw Vulkan, on wgpu's own device and queue: submit a tiny copy
/// into a host-visible buffer that stays mapped, wait on a fence, read. Seconds per
/// hand-off: the floor once wgpu's bookkeeping is gone.
unsafe fn raw_handoff(
    raw: &ash::Device,
    props: &ash::vk::PhysicalDeviceMemoryProperties,
    queue: ash::vk::Queue,
    family: u32,
) -> Result<f64, String> {
    use ash::vk;
    let size = EXPERT_N as u64 * 4;
    let err = |what: &'static str| move |e: vk::Result| format!("{what}: {e}");
    let make = |usage: vk::BufferUsageFlags, want: vk::MemoryPropertyFlags| -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let buffer = raw.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).map_err(err("create buffer"))?;
        let need = raw.get_buffer_memory_requirements(buffer);
        let index = (0..props.memory_type_count)
            .find(|&i| need.memory_type_bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(want))
            .ok_or("no suitable memory type")?;
        let info = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(index);
        let memory = raw.allocate_memory(&info, None).map_err(err("allocate memory"))?;
        raw.bind_buffer_memory(buffer, memory, 0).map_err(err("bind memory"))?;
        Ok((buffer, memory))
    };
    let (src, src_mem) = make(vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED;
    let (dst, dst_mem) = make(vk::BufferUsageFlags::TRANSFER_DST, host)?;
    let mapped = raw.map_memory(dst_mem, 0, size, vk::MemoryMapFlags::empty()).map_err(err("map memory"))? as *const u8;
    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(family)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    let pool = raw.create_command_pool(&pool_info, None).map_err(err("command pool"))?;
    let cbs = raw
        .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
        .map_err(err("command buffer"))?;
    let fence = raw.create_fence(&vk::FenceCreateInfo::default(), None).map_err(err("fence"))?;
    let run = |n: usize| -> Result<f64, String> {
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let t0 = Instant::now();
        for _ in 0..n {
            raw.begin_command_buffer(cbs[0], &begin).map_err(err("begin"))?;
            raw.cmd_copy_buffer(cbs[0], src, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size }]);
            raw.end_command_buffer(cbs[0]).map_err(err("end"))?;
            raw.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).map_err(err("submit"))?;
            raw.wait_for_fences(&[fence], true, u64::MAX).map_err(err("wait"))?;
            raw.reset_fences(&[fence]).map_err(err("reset fence"))?;
            black_box(std::ptr::read_volatile(mapped));
        }
        Ok(t0.elapsed().as_secs_f64() / n as f64)
    };
    let result = run(10).and_then(|_| (0..3).map(|_| run(500)).collect::<Result<Vec<f64>, String>>());
    raw.destroy_fence(fence, None);
    raw.destroy_command_pool(pool, None);
    raw.unmap_memory(dst_mem);
    for (buffer, memory) in [(src, src_mem), (dst, dst_mem)] {
        raw.destroy_buffer(buffer, None);
        raw.free_memory(memory, None);
    }
    Ok(result?.into_iter().fold(f64::INFINITY, f64::min))
}

fn gpu() -> Result<Value, String> {
    use wgpu::BufferUsages as U;
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
    let describe = |a: &wgpu::Adapter| {
        let i = a.get_info();
        json!({
            "name": i.name,
            "vendor": format!("{:#06x}", i.vendor),
            "device": format!("{:#06x}", i.device),
            "type": format!("{:?}", i.device_type),
            "driver": i.driver,
            "driver_info": i.driver_info,
        })
    };
    let all: Vec<Value> = adapters.iter().map(describe).collect();
    // The engine's rule (gpu.rs): on Linux no CPU adapter, so the probe reports the adapter the engine takes.
    #[cfg(target_os = "linux")]
    let adapters: Vec<_> = adapters.into_iter().filter(|a| matches!(a.get_info().device_type, wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu)).collect();
    let adapter = adapters
        .into_iter()
        .max_by_key(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
        .ok_or("no Vulkan adapter found")?;
    let selected = describe(&adapter);
    eprintln!("gpu: {}", selected["name"]);

    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .map_err(|e| e.to_string())?;
    let buffer = |size: u64, usage: U| {
        device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
    };

    // A 1 GiB f32 matrix (fewer rows if the driver's limits are smaller), in whole workgroups.
    let cap = GIB.min(limits.max_buffer_size).min(limits.max_storage_buffer_binding_size as u64);
    let rows = cap / (COLS * 4) / 64 * 64;
    let bytes = rows * COLS * 4;
    let host: Vec<f32> = (0..rows * COLS).map(unit).collect();
    let x: Vec<f32> = (0..COLS).map(|j| unit(j + (1 << 40))).collect();

    // Upload: memcpy into a persistently allocated mapped staging buffer, then a GPU copy
    // into device-local memory. Run 0 pays first-touch page faults and is not timed.
    let chunk = (256 * MIB).min(bytes);
    let staging = buffer(chunk, U::MAP_WRITE | U::COPY_SRC);
    let w = buffer(bytes, U::STORAGE | U::COPY_DST | U::COPY_SRC);
    let mut best = (f64::INFINITY, f64::INFINITY);
    for run in 0..4 {
        let (mut host_s, mut gpu_s) = (0.0, 0.0);
        for (i, part) in f32_bytes(&host).chunks(chunk as usize).enumerate() {
            let t0 = Instant::now();
            let slice = staging.slice(..part.len() as u64);
            slice.map_async(wgpu::MapMode::Write, |r| r.expect("map staging buffer"));
            device.poll(wgpu::Maintain::Wait);
            slice.get_mapped_range_mut().copy_from_slice(part);
            staging.unmap();
            let t1 = Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&staging, 0, &w, i as u64 * chunk, part.len() as u64);
            queue.submit([enc.finish()]);
            wait_idle(&device, &queue);
            host_s += (t1 - t0).as_secs_f64();
            gpu_s += t1.elapsed().as_secs_f64();
        }
        if run > 0 && host_s + gpu_s < best.0 + best.1 {
            best = (host_s, gpu_s);
        }
    }
    let staged = bytes as f64 / (best.0 + best.1);
    eprintln!(
        "gpu: upload via staging copy {:.1} GiB/s (memcpy to staging {:.1}, staging to VRAM {:.1})",
        staged / GIB as f64,
        bytes as f64 / best.0 / GIB as f64,
        bytes as f64 / best.1 / GIB as f64
    );
    let raw = unsafe {
        device.as_hal::<wgpu::hal::api::Vulkan, _, _>(|hal| {
            hal.map(|h| {
                let instance = h.shared_instance().raw_instance();
                let props = instance.get_physical_device_memory_properties(h.raw_physical_device());
                (h.raw_device().clone(), props, h.raw_queue(), h.queue_family_index())
            })
        })
    }
    .ok_or("not a Vulkan device")?;
    let direct = |when: &str| {
        unsafe { direct_upload(&raw.0, &raw.1, f32_bytes(&host), when) }.unwrap_or_else(|e| {
            eprintln!("gpu: direct upload unavailable: {e}");
            json!({"error": e})
        })
    };
    let direct_idle = direct("GPU idle");

    // VRAM to VRAM copy of the same size through the same submit-and-wait path. It bounds
    // the harness overhead: if this is fast, a slow staging copy is the link, not the timer.
    let w2 = buffer(bytes, U::COPY_DST);
    let vram_copy = (0..3)
        .map(|_| {
            let t0 = Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&w, 0, &w2, 0, bytes);
            queue.submit([enc.finish()]);
            wait_idle(&device, &queue);
            bytes as f64 / t0.elapsed().as_secs_f64()
        })
        .fold(0.0, f64::max);
    drop(w2);
    eprintln!("gpu: VRAM to VRAM copy {:.0} GiB/s", vram_copy / GIB as f64);

    let mut upload = json!({
        "bytes": bytes,
        "staging": {
            "chunk_bytes": chunk,
            "host_to_staging_bytes_per_s": bytes as f64 / best.0,
            "staging_to_vram_bytes_per_s": bytes as f64 / best.1,
            "bytes_per_s": staged,
        },
        "bytes_per_s": staged.max(direct_idle["bytes_per_s"].as_f64().unwrap_or(0.0)),
        "direct": direct_idle,
        "vram_to_vram_copy_bytes_per_s": vram_copy,
    });

    // GEMV over the matrix that the upload test just put in VRAM.
    let xb = buffer(COLS * 4, U::STORAGE | U::COPY_DST);
    queue.write_buffer(&xb, 0, f32_bytes(&x));
    let y = buffer(rows * 4, U::STORAGE | U::COPY_SRC);
    let readback = buffer(rows * 4, U::MAP_READ | U::COPY_DST);
    let desc = wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(GEMV_WGSL.into()) };
    // Indices are in range by construction (rows is a whole number of workgroups), so the
    // bounds checks wgpu would add are skipped; the result is verified against the CPU below.
    let module = unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) };
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
    }
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[entry(0, &w), entry(1, &xb), entry(2, &y)],
    });
    // One dispatch per submission keeps each GPU job far below the 2 s watchdog.
    let gemv = |n: usize| {
        let t0 = Instant::now();
        for _ in 0..n {
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups((rows / 64) as u32, 1, 1);
            }
            queue.submit([enc.finish()]);
        }
        wait_idle(&device, &queue);
        t0.elapsed().as_secs_f64() / n as f64
    };
    gemv(1); // pipeline compile and first use
    let per_pass = (0..3).map(|_| gemv(20)).fold(f64::INFINITY, f64::min);

    // One GPU-to-CPU hand-off: one hidden state (2880 floats) copied out, mapped and read,
    // with or without a small compute job in front. An engine whose CPU computes some
    // experts pays this once per layer. Measured through wgpu and through raw Vulkan.
    let small = buffer(EXPERT_N as u64 * 4, U::MAP_READ | U::COPY_DST);
    let handoff = |n: usize, job: bool| {
        let t0 = Instant::now();
        for _ in 0..n {
            let mut enc = device.create_command_encoder(&Default::default());
            if job {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&y, 0, &small, 0, EXPERT_N as u64 * 4);
            queue.submit([enc.finish()]);
            let slice = small.slice(..);
            slice.map_async(wgpu::MapMode::Read, |r| r.expect("map hand-off buffer"));
            device.poll(wgpu::Maintain::Wait);
            black_box(slice.get_mapped_range()[0]);
            small.unmap();
        }
        t0.elapsed().as_secs_f64() / n as f64
    };
    handoff(10, true);
    let handoff_s = (0..3).map(|_| handoff(200, true)).fold(f64::INFINITY, f64::min);
    let handoff_copy_s = (0..3).map(|_| handoff(200, false)).fold(f64::INFINITY, f64::min);
    let handoff_raw = unsafe { raw_handoff(&raw.0, &raw.1, raw.2, raw.3) };
    eprintln!(
        "gpu: one GPU-to-CPU hand-off of 2880 floats: wgpu with a small job {:.0} us, wgpu copy only {:.0} us, raw Vulkan copy only {}",
        handoff_s * 1e6,
        handoff_copy_s * 1e6,
        handoff_raw.as_ref().map_or_else(|e| format!("unavailable ({e})"), |s| format!("{:.0} us", s * 1e6))
    );

    // Upload again while the GPU computes. Radeon cards can idle the PCIe link at a low
    // speed, and an engine uploads while the GPU is busy, so both states are recorded.
    let stop = AtomicBool::new(false);
    upload["direct_under_compute_load"] = std::thread::scope(|s| {
        s.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                gemv(4);
            }
        });
        std::thread::sleep(Duration::from_secs(2));
        let result = direct("GPU busy");
        stop.store(true, Ordering::Relaxed);
        result
    });

    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&y, 0, &readback, 0, rows * 4);
    queue.submit([enc.finish()]);
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("map readback buffer"));
    device.poll(wgpu::Maintain::Wait);
    let got = slice.get_mapped_range();
    for row in [0, 1, rows / 2, rows - 1] {
        let r = row as usize;
        let cpu: f64 = (0..COLS as usize).map(|j| host[r * COLS as usize + j] as f64 * x[j] as f64).sum();
        let gpu = f32::from_le_bytes(got[r * 4..r * 4 + 4].try_into().unwrap()) as f64;
        if (gpu - cpu).abs() > 1e-2 * (1.0 + cpu.abs()) {
            return Err(format!("GEMV mismatch at row {row}: gpu {gpu}, cpu {cpu}"));
        }
    }
    eprintln!(
        "gpu: GEMV {:.1} GiB/s of weights, {:.0} GFLOP/s (verified against CPU)",
        bytes as f64 / per_pass / GIB as f64,
        2.0 * (rows * COLS) as f64 / per_pass / 1e9
    );

    Ok(json!({
        "unix_time": now(),
        "adapters": all,
        "selected": selected,
        "max_buffer_size": limits.max_buffer_size,
        "max_storage_buffer_binding_size": limits.max_storage_buffer_binding_size,
        "upload": upload,
        "handoff_seconds": handoff_s,
        "handoff_copy_seconds": handoff_copy_s,
        "handoff_raw_seconds": handoff_raw.ok(),
        "gemv": {
            "rows": rows,
            "cols": COLS,
            "dtype": "f32",
            "bounds_checks": false,
            "seconds_per_pass": per_pass,
            "bytes_per_s": bytes as f64 / per_pass,
            "flop_per_s": 2.0 * (rows * COLS) as f64 / per_pass,
        },
    }))
}

// ---------------------------------------------------------------- kernel

// The kernel under test is the engine's own (engine/src/mxfp4.rs): IQ4_NL is how Qwen3.8-Flash-Next's
// experts are stored, 32 weights in 18 bytes. Its matrices here are 2880 x 2880, the size the probe was first written for.
const EXPERT_N: usize = 2880;
const ROW_BYTES: usize = mxfp4::Format::Iq4nl.row_bytes(EXPERT_N);

/// Bytes of IQ4_NL weights per second that `threads` threads turn into dot products, each
/// thread streaming through its own share of the matrices.
fn gemv_rate(w: &[u8], x: &[f32], threads: usize, passes: usize) -> f64 {
    let per = w.len() / ROW_BYTES / threads * ROW_BYTES;
    let (ready, start) = (Barrier::new(threads + 1), Barrier::new(threads + 1));
    let t0 = std::thread::scope(|s| {
        for part in w.chunks_exact(per).take(threads) {
            let (ready, start) = (&ready, &start);
            s.spawn(move || {
                let mut y = vec![0f32; per / ROW_BYTES];
                ready.wait();
                start.wait();
                for _ in 0..passes {
                    mxfp4::Format::Iq4nl.gemv(black_box(part), x, &mut y);
                    black_box(&y);
                }
            });
        }
        ready.wait();
        let t0 = Instant::now();
        start.wait();
        t0
    });
    (threads * passes * per) as f64 / t0.elapsed().as_secs_f64()
}

/// How fast this CPU turns IQ4_NL bytes held in RAM into dot products: what an expert that
/// lives in RAM costs if the CPU computes it there instead of uploading it to the GPU.
fn kernel() -> Result<Value, String> {
    let simd = keyhole_engine::simd::simd();
    if simd == keyhole_engine::simd::Simd::Scalar {
        return Err("this CPU has neither AVX-512 nor AVX2 with FMA and F16C".to_string());
    }
    // 256 expert-sized matrices (1.05 GiB): like a token's experts, far more than the caches hold.
    let matrices = 256;
    let mut w = vec![0u8; matrices * EXPERT_N * ROW_BYTES];
    for (i, chunk) in w.chunks_mut(8).enumerate() {
        chunk.copy_from_slice(&mix(i as u64).to_le_bytes()[..chunk.len()]);
    }
    for (i, block) in w.chunks_exact_mut(18).enumerate() {
        let exp = 1 + (mix(i as u64 + (1 << 50)) % 10) as u16; // fp16 scales of 2^-14 to 2^-5, as trained weights have
        block[..2].copy_from_slice(&(exp << 10 | (mix(i as u64) & 0x3ff) as u16).to_le_bytes());
    }
    let x: Vec<f32> = (0..EXPERT_N as u64).map(unit).collect();

    let rows = 64;
    let (mut want, mut got) = (vec![0f32; rows], vec![0f32; rows]);
    mxfp4::Format::Iq4nl.gemv_plain(&w[..rows * ROW_BYTES], &x, &mut want);
    mxfp4::Format::Iq4nl.gemv(&w[..rows * ROW_BYTES], &x, &mut got);
    let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    if want.iter().zip(&got).any(|(a, b)| (a - b).abs() > 1e-5 * scale) {
        return Err(format!("the {simd:?} IQ4_NL GEMV does not match the scalar reference"));
    }

    let gemv: Vec<Value> = [1usize, 4, 8, 16]
        .iter()
        .map(|&threads| {
            let best = (0..3).map(|_| gemv_rate(&w, &x, threads, 4)).fold(0.0, f64::max);
            eprintln!("kernel: IQ4_NL GEMV on CPU, {threads:>2} threads  {:.1} GiB/s of weights", best / GIB as f64);
            json!({"threads": threads, "bytes_per_s": best})
        })
        .collect();
    Ok(json!({
        "unix_time": now(),
        "what": format!("y = W x, W 2880 x 2880 IQ4_NL ({simd:?}, f32 activations), verified against scalar"),
        "bytes": w.len(),
        "iq4nl_gemv": gemv,
    }))
}

// ---------------------------------------------------------------- budget

fn budget(rig: &Value) -> Value {
    let best = |list: &Value, key: &str| {
        list.as_array().into_iter().flatten().filter_map(|e| e[key].as_f64()).fold(f64::NAN, f64::max)
    };
    let mut rows = vec![
        ("RAM read (best thread count)".to_string(), "bytes", best(&rig["ram"]["read"], "bytes_per_s")),
        ("RAM, IQ4_NL GEMV on CPU".to_string(), "bytes", best(&rig["kernel"]["iq4nl_gemv"], "bytes_per_s")),
        ("VRAM read (naive GEMV)".to_string(), "bytes", rig["gpu"]["gemv"]["bytes_per_s"].as_f64().unwrap_or(f64::NAN)),
        ("RAM to VRAM upload".to_string(), "bytes", rig["gpu"]["upload"]["bytes_per_s"].as_f64().unwrap_or(f64::NAN)),
    ];
    for d in rig["disks"].as_array().into_iter().flatten() {
        let dir = d["dir"].as_str().unwrap_or("?");
        rows.push((format!("{dir} sequential"), "bytes", best(&d["seq_1m"], "bytes_per_s")));
        rows.push((format!("{dir} 4K random reads"), "reads", best(&d["rand_4k"], "iops")));
    }
    rows.push(("Model file, expert-sized random reads".to_string(), "bytes", best(&rig["model_read"]["reads"], "bytes_per_s")));
    rows.retain(|r| r.2.is_finite());

    println!("\n{:<38}{:>14}{:>14}{:>14}", "Per-token budget", "5 tok/s", "10 tok/s", "20 tok/s");
    let mut out = vec![];
    for (source, unit, per_s) in rows {
        let cells: Vec<String> = TOK_PER_S
            .iter()
            .map(|tps| match unit {
                "bytes" if per_s / tps >= GIB as f64 => format!("{:.2} GiB", per_s / tps / GIB as f64),
                "bytes" => format!("{:.0} MiB", per_s / tps / MIB as f64),
                _ => format!("{:.0}", per_s / tps),
            })
            .collect();
        println!("{:<38}{:>14}{:>14}{:>14}", source, cells[0], cells[1], cells[2]);
        out.push(json!({
            "source": source,
            "unit": unit,
            "per_s": per_s,
            "per_token": {"5": per_s / 5.0, "10": per_s / 10.0, "20": per_s / 20.0},
        }));
    }
    json!(out)
}

fn main() {
    let (mut out, mut file_gb, mut only, mut dirs) = (PathBuf::from("results/rig.json"), 8u64, None, vec![]);
    let mut model: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out = args.next().expect("--out PATH").into(),
            "--file-gb" => file_gb = args.next().and_then(|v| v.parse().ok()).expect("--file-gb N"),
            "--only" => only = Some(args.next().expect("--only ram,disk,gpu,kernel,model")),
            "--model" => model = Some(args.next().expect("--model FILE").into()),
            _ if a.starts_with("--") => {
                eprintln!("usage: rigprobe [--out PATH] [--file-gb N] [--only ram,disk,gpu,kernel,model] [--model FILE] [TEST_DIR ...]");
                std::process::exit(2);
            }
            _ => dirs.push(PathBuf::from(a)),
        }
    }
    let want = |section: &str| only.as_deref().map_or(true, |o: &str| o.split(',').any(|p| p == section));

    let mut rig: Value = fs::read_to_string(&out)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));
    if want("ram") {
        rig["ram"] = ram();
    }
    if want("disk") {
        if dirs.is_empty() {
            eprintln!("disk: no TEST_DIR given, skipped");
        } else {
            let results: Vec<Value> = dirs
                .iter()
                .map(|d| disk(d, file_gb * GIB).unwrap_or_else(|e| json!({"dir": d.display().to_string(), "error": e.to_string()})))
                .collect();
            rig["disks"] = json!(results);
        }
    }
    if want("gpu") {
        rig["gpu"] = gpu().unwrap_or_else(|e| {
            eprintln!("gpu: FAILED: {e}");
            json!({"error": e})
        });
    }
    if want("kernel") {
        rig["kernel"] = kernel().unwrap_or_else(|e| {
            eprintln!("kernel: FAILED: {e}");
            json!({"error": e})
        });
    }
    if want("model") {
        match &model {
            None => eprintln!("model file: no --model FILE given, skipped"),
            Some(m) => {
                rig["model_read"] = model_read(m).unwrap_or_else(|e| json!({"file": m.display().to_string(), "error": e.to_string()}))
            }
        }
    }
    rig["budget"] = budget(&rig);

    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent).expect("create output directory");
    }
    fs::write(&out, serde_json::to_string_pretty(&rig).unwrap()).expect("write output file");
    println!("\nwrote {}", out.display());
}
