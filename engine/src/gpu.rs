//! The GPU: one Vulkan device through wgpu, and the few calls the engine makes on it.
//!
//! wgpu cannot let the GPU wait for the CPU in the middle of a submission, nor tell the CPU
//! that part of one is done, nor keep a buffer mapped while the GPU uses it. For those, a
//! few calls go to wgpu's own Vulkan device through ash: events, and buffers in RAM that
//! stay mapped.

use crate::mma;
use ash::vk;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wgpu::hal::api::Vulkan;
use wgpu::BufferUsages as U;

/// How long an allocation of VRAM waits for the card to have room (`Gpu::room`).
const WAIT: Duration = Duration::from_secs(10);

/// The device's copy engine (AMD's DMA engine): a queue of its family that only copies, beside
/// the one wgpu runs, with its pool of work. The buffers made here (`host_raw`, `vram_raw`,
/// `alias_raw`) are made for both families (CONCURRENT), so that either queue may use them. A
/// clone is the same engine, for another thread.
#[derive(Clone)]
pub struct Dma {
    families: [u32; 2], // wgpu's, then the copy engine's
    raw: ash::Device,
    queue: vk::Queue,
    pool: Arc<std::sync::Mutex<vk::CommandPool>>, // and the queue's: one thread at a time gives the engine work
}

/// Copies given to the copy engine (`Dma::copy`), until `Dma::wait` says they are done.
pub struct Copying {
    commands: vk::CommandBuffer,
    fence: vk::Fence,
}

impl Dma {
    /// Copies `regions` of raw buffers made here (`host_raw`, `vram_raw`, `alias_raw`), each (from,
    /// its byte, to, its byte, bytes), on the copy engine: after all it was given before is done,
    /// and with no barrier between them, so no region may be written by one and touched by another.
    /// With `event`, the engine then sets it, with what the copies wrote into RAM seen by the CPU,
    /// as `Gpu::signal_cpu`'s does. What they write into VRAM reaches wgpu's queue once `wait` has
    /// returned, at the next barrier (`Gpu::barrier`).
    ///
    /// Safety: no other work touches the regions until `wait` returns, and the buffers live until then.
    pub unsafe fn copy(&self, regions: &[(vk::Buffer, u64, vk::Buffer, u64, u64)], event: Option<vk::Event>) -> Copying {
        let pool = self.pool.lock().unwrap();
        let info = vk::CommandBufferAllocateInfo::default().command_pool(*pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let commands = self.raw.allocate_command_buffers(&info).unwrap_or_else(|e| stop::fatal("making work for the copy engine", e))[0];
        self.raw.begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap_or_else(|e| stop::fatal("recording copies", e));
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let after = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        self.raw.cmd_pipeline_barrier(commands, transfer, transfer, vk::DependencyFlags::empty(), &[after], &[], &[]);
        for &(from, a, to, b, bytes) in regions {
            self.raw.cmd_copy_buffer(commands, from, to, &[vk::BufferCopy { src_offset: a, dst_offset: b, size: bytes }]);
        }
        if let Some(event) = event {
            let seen = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            self.raw.cmd_pipeline_barrier(commands, transfer, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[seen], &[], &[]);
            self.raw.cmd_set_event(commands, event, transfer);
        }
        self.raw.end_command_buffer(commands).unwrap_or_else(|e| stop::fatal("recording copies", e));
        let fence = self.raw.create_fence(&vk::FenceCreateInfo::default(), None).unwrap_or_else(|e| stop::fatal("making a fence for copies", e));
        wrote_host(); // what the CPU packed into RAM, which the copies read
        self.raw.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&[commands])], fence).unwrap_or_else(|e| stop::fatal("giving the copy engine its copies", e));
        Copying { commands, fence }
    }

    /// Waits until the copies of `copy` are done, and frees their work.
    pub fn wait(&self, work: Copying) {
        unsafe {
            self.raw.wait_for_fences(&[work.fence], true, u64::MAX).unwrap_or_else(|e| stop::fatal("waiting for the copy engine", e));
            self.raw.destroy_fence(work.fence, None);
            self.raw.free_command_buffers(*self.pool.lock().unwrap(), &[work.commands]);
        }
    }
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
    /// The adapter is an integrated GPU, whose memory is the machine's RAM (qwen4/open.rs).
    pub integrated: bool,
    /// The card's maker by its PCI number (0x10DE NVIDIA, 0x1002 AMD, 0x8086 Intel).
    pub vendor: u32,
    /// The card's PCI device number (0x744C an RX 7900 GRE, XT or XTX; 0x2204 an RTX 3090): its family (crate::tune).
    pub device_id: u32,
    /// The driver as Vulkan names it and its version, as the driver says it (crate::tune: a tune is for one driver).
    pub driver: String,
    raw: ash::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    budget: bool, // the driver reports VRAM budgets (VK_EXT_memory_budget)
    /// The device has RAM that the GPU does not cache (VK_AMD_device_coherent_memory), which
    /// `host_word` gives.
    pub uncached: bool,
    /// The copy engine, where the device has a queue family that only copies (AMD's DMA engine) and
    /// KEYHOLE_DMA is not 0: copies on it run beside the queue wgpu runs (`dma`).
    pub dma: Option<Dma>,
    /// The device can take RAM the process allocated itself as memory of its own
    /// (VK_EXT_external_memory_host), which `import` makes buffers of.
    pub imports: bool,
    /// The device has its matrix units enabled for kernels the engine writes as SPIR-V
    /// (VK_KHR_cooperative_matrix, 16-bit floats, `spirv_kernel`): `crate::mma`.
    pub mma: bool,
    /// Kernels are compiled with their loops of a constant count written out (`crate::unroll`):
    /// where `loops_as_written` finds the driver computing an array that a loop indexes wrong, or
    /// with KEYHOLE_UNROLL=1; never with KEYHOLE_UNROLL=0.
    pub unrolled: bool,
    /// The threads of a subgroup, where the device has them one size and its subgroup operations on
    /// (KEYHOLE_SUBGROUPS=1): what a kernel that passes values among them is written for; else 0.
    pub wave: u32,
    /// `storage` gives a buffer of 1 to 32 MiB memory of its own (`own`). Qwen4 sets it while it
    /// loads, for the buffers that live as long as the model, and clears it again.
    pub own: bool,
    events: Arc<std::sync::Mutex<Vec<vk::Event>>>, // every event made (`event`), for a stop to set
    /// The pools of `stamps_in_ram`, each with the buffer in RAM its places are copied into, where
    /// that buffer is mapped (an address), and the event the GPU sets once they are there.
    rooms: std::sync::Mutex<Vec<(vk::QueryPool, vk::Buffer, usize, vk::Event)>>,
    period: f64, // nanoseconds a tick of the GPU's clock
    /// KEYHOLE_VRAM_WATCH=MB: `submit` prints every change of this process's VRAM use of MB or
    /// more since the last it printed, with the place that submitted (`watch`). 0: off.
    watch_mb: f64,
    watched: std::sync::Mutex<u64>, // the use `watch` printed last, in bytes
    /// What every program together holds of the card, where the driver's budget leaves the others out (`vram`).
    held: Option<Held>,
    first: bool, // VRAM is asked for at the highest priority (KEYHOLE_PRIORITY=1, `take`)
    /// The device notes what it is given, so that commands can be recorded once and played again (crate::reel).
    pub reels: bool,
    pub(crate) reel_pool: crate::reel::Pool,
}

/// What every program together holds of a card's VRAM now, as Windows counts it; on Linux, what amdgpu says the card
/// holds and what it moved out of VRAM for every program that wants it back (`bytes`).
struct Held {
    #[cfg(windows)]
    counter: std::sync::Mutex<crate::pdh::Query>,
    #[cfg(windows)]
    card: String, // how the card's counters begin: its LUID, as Windows writes it there
    #[cfg(target_os = "linux")]
    pci: String, // the card's PCI address as sysfs and amdgpu's fdinfo write it, "0000:28:00.0"
    #[cfg(target_os = "linux")]
    evicted: Arc<std::sync::atomic::AtomicU64>, // other programs' VRAM amdgpu moved out, as `linux_evicted` last counted it
}

impl Held {
    /// Of the card `physical`; None on another system, or where Windows does not count it.
    #[cfg(windows)]
    fn new(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Option<Held> {
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        unsafe { instance.get_physical_device_properties2(physical, &mut props) };
        let half = |at: usize| u32::from_le_bytes(id.device_luid[at..at + 4].try_into().unwrap());
        let counter = crate::pdh::Query::new(&["\\GPU Adapter Memory(*)\\Dedicated Usage"]).filter(|_| id.device_luid_valid == vk::TRUE)?;
        let held = Held { counter: counter.into(), card: format!("luid_0x{:08x}_0x{:08x}", half(4), half(0)) };
        held.bytes().is_some().then_some(held)
    }
    /// On Linux, of an amdgpu card that sysfs counts (`mem_info_vram_used`); None on another driver.
    #[cfg(target_os = "linux")]
    fn new(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Option<Held> {
        let offered = unsafe { instance.enumerate_device_extension_properties(physical) }.ok()?;
        if !offered.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::pci_bus_info::NAME)) {
            return None;
        }
        let mut bus = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut bus);
        unsafe { instance.get_physical_device_properties2(physical, &mut props) };
        let pci = format!("{:04x}:{:02x}:{:02x}.{:x}", bus.pci_domain, bus.pci_bus, bus.pci_device, bus.pci_function);
        // Counted here, before the engine has any work on the GPU, and then once a second on a thread of its own: reading
        // a program's fdinfo takes that program's VM lock in amdgpu, which the engine's own threads must never wait for
        // while a submission of theirs waits for an event they set (`bytes`).
        let evicted = Arc::new(std::sync::atomic::AtomicU64::new(linux_evicted(&pci)));
        let held = Held { pci: pci.clone(), evicted: evicted.clone() };
        held.bytes()?;
        std::thread::Builder::new()
            .name("vram held".into())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_secs(1));
                evicted.store(linux_evicted(&pci), std::sync::atomic::Ordering::Relaxed);
            })
            .ok()?;
        Some(held)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    fn new(_: &ash::Instance, _: vk::PhysicalDevice) -> Option<Held> {
        None
    }

    #[cfg(windows)]
    fn bytes(&self) -> Option<u64> {
        let counter = self.counter.lock().unwrap();
        let of: Vec<i64> = counter.collect().then(|| counter.read(0)).unwrap_or_default().into_iter().filter(|(name, _)| name.to_ascii_lowercase().starts_with(&self.card)).map(|(_, bytes)| bytes).collect();
        (!of.is_empty()).then(|| of.iter().sum::<i64>().max(0) as u64)
    }
    /// What the card holds now (sysfs' `mem_info_vram_used`: every program's VRAM and the kernel's own) and what amdgpu
    /// moved out of VRAM of the memory programs asked to have there (fdinfo's `amd-evicted-vram`, every client of this
    /// card whose fdinfo this user may read, each client once). The second part is why: right after another program
    /// filled the card, the desktop's programs hold part of their memory in RAM, the driver's budget counts it as free,
    /// and a load that takes it is overcommitted the moment they draw again. amdgpu then evicts the engine's buffers
    /// while a submission of the engine waits for an event the CPU sets (`wait_for_cpu`); the eviction holds the
    /// engine's VM lock until that submission ends, the engine's next submission waits for the lock before it sets the
    /// event, and the GPU is reset after 10 s ("ring gfx_0.0.0 timeout"; results/linux-gpu-reset.md).
    #[cfg(target_os = "linux")]
    fn bytes(&self) -> Option<u64> {
        let used: u64 = std::fs::read_to_string(format!("/sys/bus/pci/devices/{}/mem_info_vram_used", self.pci)).ok()?.trim().parse().ok()?;
        Some(used + self.evicted.load(std::sync::atomic::Ordering::Relaxed))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    fn bytes(&self) -> Option<u64> {
        None
    }
}

/// The sum of `amd-evicted-vram` of every other program's DRM client of the card at `pci` (fdinfo of /dev/dri files),
/// each client (`drm-client-id`) once, in bytes. Processes this user may not read, and this one, are left out.
#[cfg(target_os = "linux")]
fn linux_evicted(pci: &str) -> u64 {
    let mut seen = std::collections::HashSet::new();
    let mut sum = 0u64;
    let own = std::process::id().to_string();
    let Ok(procs) = std::fs::read_dir("/proc") else { return 0 };
    for proc in procs.flatten() {
        let name = proc.file_name();
        if !name.to_string_lossy().bytes().all(|b| b.is_ascii_digit()) || name.to_string_lossy() == own {
            continue;
        }
        let Ok(fds) = std::fs::read_dir(proc.path().join("fd")) else { continue };
        for fd in fds.flatten() {
            let Ok(target) = std::fs::read_link(fd.path()) else { continue };
            if !target.starts_with("/dev/dri/") {
                continue;
            }
            let Ok(info) = std::fs::read_to_string(proc.path().join("fdinfo").join(fd.file_name())) else { continue };
            let field = |key: &str| info.lines().find_map(|l| l.strip_prefix(key)).map(str::trim);
            if field("drm-pdev:") != Some(pci) {
                continue;
            }
            let (Some(client), Some(evicted)) = (field("drm-client-id:"), field("amd-evicted-vram:")) else { continue };
            if !seen.insert(client.to_string()) {
                continue;
            }
            let mut parts = evicted.split_whitespace();
            let n: u64 = parts.next().and_then(|n| n.parse().ok()).unwrap_or(0);
            sum += n * match parts.next() {
                Some("MiB") => 1 << 20,
                Some("GiB") => 1 << 30,
                Some("KiB") => 1 << 10,
                _ => 1,
            };
        }
    }
    sum
}

/// How long `wait_for_gpu` waits for one event before it takes the GPU's work as lost: KEYHOLE_GPU_WAIT_S, 30 s
/// unless set (0: forever, as before). A written pass takes milliseconds, and a long read's piece seconds.
fn gpu_wait_limit() -> Duration {
    static LIMIT: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| match std::env::var("KEYHOLE_GPU_WAIT_S").ok().and_then(|v| v.parse::<f64>().ok()) {
        Some(s) if s == 0.0 => Duration::MAX,
        Some(s) if s.is_finite() && s > 0.0 => Duration::from_secs_f64(s),
        _ => Duration::from_secs(30),
    })
}

/// What Windows keeps of a card's VRAM for itself, in bytes: programs together never held more than the heap less this
/// (25.01 of an RTX 3090's 25.51 GB; on an RX 7900 GRE the driver's budget, what others hold and this make the heap).
const WINDOWS_KEEPS: u64 = 500_000_000;

/// How the process ends without leaving the GPU waiting on it. A submission of the engine's waits,
/// in the middle, for events the CPU sets (`wait_for_cpu`); a process ended there (a script's
/// `kill`, a job's time limit, Ctrl+C's default) leaves its queue waiting on an event nobody will
/// set. Windows then takes seconds to end the process and often resets the GPU's engine (a live
/// kernel report of code 141): 2 of 4 such ends of a writing engine did (results/qwen-vram.md).
/// So a stop is asked for, and then made safe: KEYHOLE_STOP=FILE in the environment, the file made
/// or touched after the process began (one from before is no stop), or Ctrl+C, Ctrl+Break or the
/// console's closing (the first one asks, and does not end the process). Then no event is reset any more (`stopping`), every event the GPU may wait
/// on is set, again every 5 ms, until the device has nothing left to run (2 s at most), and the
/// process ends at once (TerminateProcess: nothing of the GPU's is waiting any more). A panic of
/// the main thread makes the same release before the process ends. A second Ctrl+C, or a script's
/// hard end some seconds after it asked (code.sh, rig.sh), ends it as before.
pub mod stop {
    use ash::vk;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    use std::sync::{Arc, Mutex, Once};
    use std::time::{Duration, Instant};

    static ASKED: AtomicBool = AtomicBool::new(false);
    static STOPPING: AtomicBool = AtomicBool::new(false);
    static WATCHED: Once = Once::new();
    static LISTENED: Once = Once::new();
    static BEFORE_END: std::sync::OnceLock<fn(bool)> = std::sync::OnceLock::new();

    #[cfg(windows)]
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
        fn GetCurrentProcess() -> isize;
        fn TerminateProcess(process: isize, code: u32) -> i32;
        fn GetProcessTimes(process: isize, creation: *mut FileTime, exit: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
    }
    /// Linux's stop signals: the first SIGINT or SIGTERM asks, as Ctrl+C does on Windows, and the
    /// watcher releases the GPU and ends the process. A second SIGINT goes to the default action.
    /// The handler only sets an atomic and, the second time, calls signal and raise, which a signal
    /// handler may call.
    #[cfg(target_os = "linux")]
    extern "C" fn signalled(kind: libc::c_int) {
        if ASKED.swap(true, SeqCst) && kind == libc::SIGINT {
            unsafe {
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                libc::raise(libc::SIGINT);
            }
        }
    }
    #[cfg(target_os = "linux")]
    #[allow(non_snake_case)]
    unsafe fn SetConsoleCtrlHandler(_h: Option<unsafe extern "system" fn(u32) -> i32>, _add: i32) -> i32 {
        let a = libc::signal(libc::SIGINT, signalled as extern "C" fn(libc::c_int) as usize);
        let b = libc::signal(libc::SIGTERM, signalled as extern "C" fn(libc::c_int) as usize);
        (a != libc::SIG_ERR && b != libc::SIG_ERR) as i32
    }
    #[cfg(target_os = "linux")]
    #[allow(non_snake_case)]
    unsafe fn GetCurrentProcess() -> isize { 0 }
    /// _exit, as TerminateProcess: no atexit handlers and no shared-library destructors (Mesa, the
    /// Vulkan loader) while other threads may still be inside the driver.
    #[cfg(target_os = "linux")]
    #[allow(non_snake_case)]
    unsafe fn TerminateProcess(_p: isize, code: u32) -> i32 { libc::_exit(code as i32) }

    /// When this process began, as the clock of files has it.
    #[cfg(windows)]
    fn started() -> Option<std::time::SystemTime> {
        let mut t = [FileTime::default(); 4];
        if unsafe { GetProcessTimes(GetCurrentProcess(), &mut t[0], &mut t[1], &mut t[2], &mut t[3]) } == 0 {
            return None;
        }
        let ticks = ((t[0].high as u64) << 32 | t[0].low as u64).checked_sub(116_444_736_000_000_000)?; // 100 ns since 1601
        Some(std::time::UNIX_EPOCH + Duration::from_nanos(ticks * 100))
    }

    /// When this process began, as the clock of files has it: /proc/self/stat's start time (field
    /// 22, clock ticks since the boot) on /proc/stat's btime, so a stop file touched before the
    /// device was made still counts, as on Windows.
    #[cfg(target_os = "linux")]
    fn started() -> Option<std::time::SystemTime> {
        let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
        // The name in parentheses may hold spaces; the fields after it begin at field 3.
        let ticks: u64 = stat.rsplit_once(") ")?.1.split_whitespace().nth(19)?.parse().ok()?;
        let boot: u64 = std::fs::read_to_string("/proc/stat").ok()?.lines().find_map(|l| l.strip_prefix("btime "))?.trim().parse().ok()?;
        let a_second = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        (a_second > 0).then(|| std::time::UNIX_EPOCH + Duration::from_secs(boot) + Duration::from_secs_f64(ticks as f64 / a_second as f64))
    }

    /// A Vulkan call of the engine's own that the driver refused, while doing `what`: an event's, the copy engine's.
    /// Where the device is lost (ERROR_DEVICE_LOST: the driver reset the GPU, which Windows does to a GPU that hung), nothing
    /// the process holds of the GPU works any more. One line on standard error says so (`fatal_line`), and the process
    /// ends at once with status 1 (TerminateProcess, as a stop ends it: no destructor runs in a driver whose device is
    /// gone), where it ended on a panic's lines.
    #[cold]
    #[inline(never)]
    pub fn fatal(what: &str, e: vk::Result) -> ! {
        eprintln!("{}", fatal_line(what, e));
        unsafe { TerminateProcess(GetCurrentProcess(), 1) };
        std::process::exit(1) // not reached: TerminateProcess has ended the process
    }

    /// `fatal`'s line: what the driver said, by its Vulkan name, and what to do.
    pub fn fatal_line(what: &str, e: vk::Result) -> String {
        match e {
            vk::Result::ERROR_DEVICE_LOST => format!("error: the GPU stopped answering (ERROR_DEVICE_LOST) while {what}: the driver reset it. Start the engine again"),
            e => format!("error: the GPU stopped answering ({e:?}) while {what}. Start the engine again"),
        }
    }

    /// Whether a stop has begun: from then on events stay set (`Gpu::reset`).
    pub fn stopping() -> bool {
        STOPPING.load(SeqCst)
    }

    /// Ctrl+C (0), Ctrl+Break (1), the console closing (2), a logoff or shutdown: the first asks for
    /// a stop; a second Ctrl+C or Ctrl+Break goes to the default handler, which ends the process.
    #[cfg(windows)]
    unsafe extern "system" fn console(kind: u32) -> i32 {
        if ASKED.swap(true, SeqCst) && kind <= 1 {
            return 0;
        }
        if kind > 1 {
            // Windows ends the process when this returns: the watcher ends it first.
            std::thread::sleep(Duration::from_secs(4));
        }
        1
    }

    /// Sets every event until the device has nothing left to run, or for 2 s.
    fn release(device: &wgpu::Device, raw: &ash::Device, events: &Mutex<Vec<vk::Event>>) -> bool {
        STOPPING.store(true, SeqCst);
        let t0 = Instant::now();
        loop {
            for &event in events.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone().iter() {
                let _ = unsafe { raw.set_event(event) };
            }
            if device.poll(wgpu::Maintain::Poll).is_queue_empty() {
                return true;
            }
            if t0.elapsed() > Duration::from_secs(2) {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Ctrl+C and the console's closing (Windows), SIGINT and SIGTERM (Linux) taken as a stop asked, once a process: by
    /// the watcher, or alone where a process opens no GPU and waits for others that do (`engine tune`'s, cli/tune.rs),
    /// which then asks `asked`.
    pub fn listen() {
        LISTENED.call_once(|| {
            #[cfg(windows)]
            unsafe { SetConsoleCtrlHandler(Some(console), 1) };
            #[cfg(target_os = "linux")]
            unsafe { SetConsoleCtrlHandler(None, 1) };
        });
    }

    /// Whether a stop was asked by Ctrl+C or a signal since `listen`.
    pub fn asked() -> bool {
        ASKED.load(SeqCst)
    }

    /// What a stop does before the process ends, once it has released the GPU or tried for 2 s: `f(idle)`, the first one
    /// given, idle where nothing of the GPU's was left waiting (crate::tune::file: the tune file's part this process was
    /// writing, and the crash marker of a new tune's first load, which goes only where the GPU was idle: one still busy
    /// may be a kernel of the tune that hangs).
    pub fn before_end(f: fn(bool)) {
        let _ = BEFORE_END.set(f);
    }

    /// Starts the watcher, once a process: it waits for a stop to be asked, releases the GPU and
    /// ends the process.
    pub(super) fn watch(device: wgpu::Device, raw: ash::Device, events: Arc<Mutex<Vec<vk::Event>>>) {
        WATCHED.call_once(|| {
            listen();
            let (on_panic, file) = ((device.clone(), raw.clone(), events.clone()), std::env::var_os("KEYHOLE_STOP").filter(|f| !f.is_empty()).map(std::path::PathBuf::from));
            let before = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                before(info);
                if std::thread::current().name() == Some("main") {
                    release(&on_panic.0, &on_panic.1, &on_panic.2);
                }
            }));
            std::thread::spawn(move || {
                // The file is a stop once it was made or touched after the process began, also before the
                // device was made (a stop asked during the load's first seconds); one left from before is not.
                let since = started().unwrap_or_else(std::time::SystemTime::now);
                let asked = || file.as_ref().and_then(|f| f.metadata().ok()).and_then(|m| m.modified().ok()).is_some_and(|at| at >= since);
                while !ASKED.load(SeqCst) && !asked() {
                    std::thread::sleep(Duration::from_millis(50));
                }
                let t0 = Instant::now();
                let idle = release(&device, &raw, &events);
                let how = if idle { "nothing of the GPU's was left waiting" } else { "the GPU was still busy after 2 s" };
                eprintln!("the engine stops as asked, in {:.0} ms: {how}", 1e3 * t0.elapsed().as_secs_f64());
                if let Some(f) = BEFORE_END.get() {
                    f(idle);
                }
                unsafe { TerminateProcess(GetCurrentProcess(), 0) };
            });
        });
    }

    #[cfg(test)]
    mod said {
        use ash::vk;

        /// A lost device's line (a driver's reset) and another refusal's, each by its Vulkan name: they ended in a panic's
        /// "reading an event: ERROR_DEVICE_LOST".
        #[test]
        fn a_lost_device_is_said_in_one_line() {
            let lost = super::fatal_line("reading an event", vk::Result::ERROR_DEVICE_LOST);
            assert_eq!(lost, "error: the GPU stopped answering (ERROR_DEVICE_LOST) while reading an event: the driver reset it. Start the engine again");
            let other = super::fatal_line("setting an event", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
            assert_eq!(other, "error: the GPU stopped answering (ERROR_OUT_OF_DEVICE_MEMORY) while setting an event. Start the engine again");
            assert!(!lost.contains('\n') && !other.contains('\n'));
        }
    }

    #[cfg(all(test, target_os = "linux"))]
    mod tests {
        #[test]
        fn the_process_began_before_now() {
            let began = super::started().expect("/proc says when this process began");
            assert!(began <= std::time::SystemTime::now());
        }
    }
}

/// The adapter the engine opens (`Gpu::new`): a discrete GPU before any other. On Linux a CPU adapter (llvmpipe) is never
/// taken silently: its binding limit is far below the output matrix, so it only panics later and less clearly. A missing
/// GPU adapter there usually means no access to /dev/dri/renderD* (the user is not in the render group, or the seat ACL
/// was lost), which Gpu::new's error says. Windows keeps the rule it had, virtual adapters and all.
pub fn chosen_adapter(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).into_iter();
    #[cfg(target_os = "linux")]
    let adapters = adapters.filter(|a| matches!(a.get_info().device_type, wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu));
    adapters.max_by_key(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
}

/// Whether the engine asks `adapter`'s device for subgroup operations, for the kernels that pass values among a
/// subgroup's threads (kquant_wide.rs, step_shapes.rs). With the feature on, wgpu leaves every kernel's subgroup size to
/// the driver, which may then choose another than it does without: so they are on where it has one size alone, NVIDIA's
/// 32 (an RTX 3090 wrote the same text with them and without), and elsewhere with KEYHOLE_SUBGROUPS=1 alone;
/// KEYHOLE_SUBGROUPS=0: off on every card.
pub fn subgroups_of(adapter: &wgpu::Adapter) -> bool {
    let asked = match std::env::var("KEYHOLE_SUBGROUPS").ok().as_deref() {
        Some("1") => true,
        Some(_) => false,
        None => adapter.get_info().vendor == 0x10DE,
    };
    asked && adapter.features().contains(wgpu::Features::SUBGROUP)
}

/// The threads of a subgroup whose operations the kernels use on `adapter`'s device (`Gpu::wave`): its one size, where
/// they are asked for (`subgroups_of`) and the device has one size alone; else 0.
pub fn wave_of(adapter: &wgpu::Adapter) -> u32 {
    let limits = adapter.limits();
    if subgroups_of(adapter) && limits.min_subgroup_size == limits.max_subgroup_size { limits.min_subgroup_size } else { 0 }
}

impl Gpu {
    /// The GPU of a unit test. None, and the test ends there, where KEYHOLE_NO_GPU=1 says that this machine has none, as
    /// the machines that build every change on GitHub; anywhere else a GPU that cannot be had fails the test.
    #[cfg(test)]
    pub(crate) fn of_a_test() -> Option<Gpu> {
        if std::env::var_os("KEYHOLE_NO_GPU").is_some_and(|v| v == "1") {
            eprintln!("not run: no GPU here (KEYHOLE_NO_GPU)");
            return None;
        }
        Some(Gpu::new().unwrap())
    }

    pub fn new() -> Result<Gpu, String> {
        // The driver now and then lists no adapter for a moment (seen once in three runs of the unit tests, whose sixteen
        // threads ask at once): it is asked again for two seconds before the engine says that there is none.
        let (_instance, adapter) = (0..20)
            .find_map(|again| {
                if again > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
                let adapter = chosen_adapter(&instance)?;
                Some((instance, adapter))
            })
            .ok_or(if cfg!(target_os = "linux") { "no Vulkan GPU adapter found (CPU/llvmpipe adapters are not used). Check access to /dev/dri/renderD*: the user may need the render group." } else { "no Vulkan adapter found" })?;
        // The matrix units (crate::mma) need kernels written as SPIR-V by the engine itself, which
        // wgpu takes only with SPIRV_SHADER_PASSTHROUGH; KEYHOLE_MMA=0 asks for nothing of them.
        let passthrough = mma::wanted() && adapter.features().contains(wgpu::Features::SPIRV_SHADER_PASSTHROUGH);
        if !passthrough {
            mma::refuse(if mma::wanted() { "wgpu takes no kernel as SPIR-V on this device" } else { "KEYHOLE_MMA=0" });
        }
        let subgroups = subgroups_of(&adapter);
        let descriptor = wgpu::DeviceDescriptor {
            label: None,
            required_features: if passthrough { wgpu::Features::SPIRV_SHADER_PASSTHROUGH } else { wgpu::Features::empty() } | if subgroups { wgpu::Features::SUBGROUP } else { wgpu::Features::empty() },
            required_limits: adapter.limits(), // the defaults stop at 128 MiB per binding; the output matrix is 587 MiB
            memory_hints: wgpu::MemoryHints::Performance,
        };
        // The device as wgpu opens it (wgpu-hal's vulkan Adapter::open), and where the GPU has it
        // with VK_AMD_device_coherent_memory beside: RAM the GPU does not cache, for a word the
        // CPU writes while a kernel reads it (`host_word`). It changes no other memory. Likewise
        // VK_KHR_cooperative_matrix with 16-bit floats in kernels, for the matrix units (`mma`):
        // they enable what a kernel may use and change none that does not use them.
        let coherent = ash::amd::device_coherent_memory::NAME;
        let host = ash::ext::external_memory_host::NAME;
        let opened = unsafe {
            adapter.as_hal::<Vulkan, _, _>(|a| {
                let a = a?;
                let uncached = a.physical_device_capabilities().supports_extension(coherent);
                let imports = a.physical_device_capabilities().supports_extension(host);
                let mma = passthrough && mma::offered(a.shared_instance().entry(), a.shared_instance().raw_instance(), a.raw_physical_device());
                let mut extensions = a.required_device_extensions(descriptor.required_features);
                if uncached {
                    extensions.push(coherent);
                }
                if imports {
                    extensions.push(host);
                }
                if mma {
                    extensions.push(ash::khr::cooperative_matrix::NAME);
                }
                // KEYHOLE_PRIORITY=1: VRAM at the highest priority (`take`), so that where the card is full Windows moves
                // other programs' out before the engine's, if the driver has both extensions.
                let orders = [ash::ext::memory_priority::NAME, ash::ext::pageable_device_local_memory::NAME];
                let first = std::env::var_os("KEYHOLE_PRIORITY").is_some_and(|v| v == "1") && orders.iter().all(|e| a.physical_device_capabilities().supports_extension(e));
                if first {
                    extensions.extend(orders);
                }
                let mut features = a.physical_device_features(&extensions, descriptor.required_features);
                // A queue of the family that only copies, if there is one, beside wgpu's: the copy engine (`Dma`).
                let kinds = a.shared_instance().raw_instance().get_physical_device_queue_family_properties(a.raw_physical_device());
                let only = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
                let off = std::env::var_os("KEYHOLE_DMA").is_some_and(|v| v == "0");
                let copier = (1..kinds.len() as u32).find(|&f| !off && kinds[f as usize].queue_flags & only == vk::QueueFlags::TRANSFER && kinds[f as usize].queue_count > 0);
                let mut families = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
                families.extend(copier.map(|f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&[1.0])));
                let names: Vec<_> = extensions.iter().map(|e| e.as_ptr()).collect();
                let mut on = vk::PhysicalDeviceCoherentMemoryFeaturesAMD::default().device_coherent_memory(true);
                let mut matrices = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
                let mut halves = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true).shader_int8(true);
                // The units' kernels of NVIDIA's arrangement in Vulkan's memory model, where KEYHOLE_MMA_MODEL=vulkan asks for it (mma::vulkan_model).
                let mut model = vk::PhysicalDeviceVulkanMemoryModelFeatures::default().vulkan_memory_model(true);
                let (mut ranked, mut pageable) = (vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true), vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default().pageable_device_local_memory(true));
                let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&families).enabled_extension_names(&names);
                if uncached {
                    info = info.push_next(&mut on);
                }
                if mma {
                    info = info.push_next(&mut matrices).push_next(&mut halves);
                    if mma::vulkan_model() {
                        info = info.push_next(&mut model);
                    }
                }
                if first {
                    info = info.push_next(&mut ranked).push_next(&mut pageable);
                }
                let mut info = features.add_to_device_create(info);
                // KEYHOLE_ROBUST=0: without Vulkan's checks of every access to a buffer against its end
                // (robustBufferAccess and VK_EXT_robustness2's, which wgpu turns on where the device has
                // them), to measure what they cost a card. Only for runs whose kernels stay inside their
                // buffers: an access past one may then end the device.
                let core;
                if std::env::var_os("KEYHOLE_ROBUST").is_some_and(|v| v == "0") && !info.p_enabled_features.is_null() {
                    core = (*info.p_enabled_features).robust_buffer_access(false);
                    info = info.enabled_features(&core);
                    let mut next = info.p_next as *mut vk::BaseOutStructure;
                    while !next.is_null() {
                        if (*next).s_type == vk::StructureType::PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT {
                            (*(next as *mut vk::PhysicalDeviceRobustness2FeaturesEXT)).robust_buffer_access2 = vk::FALSE;
                        }
                        next = (*next).p_next;
                    }
                }
                let raw = a.shared_instance().raw_instance().create_device(a.raw_physical_device(), &info, None).ok()?;
                let (raw, reels) = if crate::reel::wanted() { crate::reel::watched(a.shared_instance().raw_instance(), raw) } else { (raw, false) };
                let open = a.device_from_raw(raw, None, &extensions, descriptor.required_features, &descriptor.memory_hints, 0, 0).ok()?;
                Some((open, uncached, copier, imports, mma, first, reels))
            })
        };
        let ((device, queue), uncached, copier, imports, mma, first, reels) = match opened {
            Some((open, uncached, copier, imports, mma, first, reels)) => (unsafe { adapter.create_device_from_hal(open, &descriptor, None) }.map_err(|e| e.to_string())?, uncached, copier, imports, mma, first, reels),
            None => {
                // Said at the load, as the app shows it (app/host/status.mjs): each of these is a measured gain lost.
                eprintln!("the GPU is opened as wgpu opens it, not as the engine asks for it: no copy engine, no RAM the GPU reads in place, no memory it does not cache, no matrix units");
                (pollster::block_on(adapter.request_device(&descriptor, None)).map_err(|e| e.to_string())?, false, None, false, false, false, false)
            }
        };
        if first {
            eprintln!("VRAM is asked for at the highest priority (KEYHOLE_PRIORITY=1)");
        }
        let (raw, memory, instance, physical) = unsafe {
            device.as_hal::<Vulkan, _, _>(|d| {
                d.map(|d| {
                    let (instance, physical) = (d.shared_instance().raw_instance().clone(), d.raw_physical_device());
                    (d.raw_device().clone(), instance.get_physical_device_memory_properties(physical), instance, physical)
                })
            })
        }
        .ok_or("not a Vulkan device")?;
        // A physical device's budgets can be read without enabling the extension, if it has it.
        let budget = unsafe { instance.enumerate_device_extension_properties(physical) }
            .map_err(|e| e.to_string())?
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME));
        let events = Arc::new(std::sync::Mutex::new(vec![]));
        stop::watch(device.clone(), raw.clone(), events.clone());
        let dma = copier.and_then(|family| unsafe {
            let info = vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let pool = raw.create_command_pool(&info, None).ok()?;
            Some(Dma { families: [0, family], raw: raw.clone(), queue: raw.get_device_queue(family, 0), pool: Arc::new(std::sync::Mutex::new(pool)) })
        });
        let period = unsafe { instance.get_physical_device_properties(physical) }.limits.timestamp_period as f64;
        let watch_mb = std::env::var("KEYHOLE_VRAM_WATCH").ok().and_then(|v| v.parse::<f64>().ok()).filter(|mb| mb.is_finite() && *mb > 0.0).unwrap_or(0.0);
        let wave = wave_of(&adapter);
        let vendor = adapter.get_info().vendor;
        let held = match std::env::var("KEYHOLE_VRAM_HELD").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            // Linux: on every card amdgpu's sysfs counts (`Held::new`), for the reason `Held::bytes` gives.
            _ => vendor == 0x10DE || cfg!(target_os = "linux"),
        };
        let held = held.then(|| Held::new(&instance, physical)).flatten();
        let driver = crate::tune::driver_of(&adapter.get_info());
        let mut gpu = Gpu { device, queue, name: adapter.get_info().name, vendor, device_id: adapter.get_info().device, driver, integrated: adapter.get_info().device_type == wgpu::DeviceType::IntegratedGpu, raw, memory, instance, physical, budget, uncached, dma, imports, mma, unrolled: false, wave, own: false, events, rooms: Default::default(), period, watch_mb, watched: Default::default(), held, first, reels, reel_pool: Default::default() };
        // The matrix units' kernels are written for two kinds of subgroups (crate::mma::Units: AMD's
        // 64 threads each holding 4 components of a 16 x 16 matrix, NVIDIA's 32 holding 8) and write NaN
        // on others: where the probe finds other subgroups (another vendor's GPU or driver), the engine
        // keeps its own. Where it finds them, the units and their shapes are this process's (mma::way).
        let offered = gpu.mma;
        if gpu.mma && !mma::as_written(&gpu) {
            eprintln!("the matrix units stay off: {}", mma::refused().unwrap_or_default());
            gpu.mma = false;
        }
        // Where the device did not offer the units, the load says why, unless KEYHOLE_MMA=0 turned them off: the app's
        // "Measure this PC" puts it in its report (app/bench/lines.mjs), so that a card without them says what it lacks.
        if !offered && mma::wanted() {
            eprintln!("the matrix units are not taken: {}", mma::refused().unwrap_or_else(|| "the device was opened without them".into()));
        }
        gpu.unrolled = match std::env::var("KEYHOLE_UNROLL").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => !gpu.loops_as_written(),
        };
        if gpu.unrolled {
            eprintln!("this driver computes arrays that loops index wrong: kernels are compiled with their loops written out (crate::unroll; KEYHOLE_UNROLL=0: as written)");
        }
        Ok(gpu)
    }

    /// A compute kernel from SPIR-V words the engine wrote itself (`crate::mma`), with its
    /// bindings 0, 1, 2, ... of group 0 in order: a uniform buffer where `uniform[i]`, else a
    /// storage buffer (read and written). Its entry point is `main`. wgpu checks nothing of such a
    /// module: the words must be right for the device.
    pub fn spirv_kernel(&self, words: &[u32], uniform: &[bool]) -> wgpu::ComputePipeline {
        let group = self.uniform_layout(uniform);
        self.spirv_kernel_on(words, &group)
    }

    /// `spirv_kernel` with the bindings of `group`, another kernel's (`get_bind_group_layout(0)`):
    /// that kernel's bind groups serve this one.
    pub fn spirv_kernel_on(&self, words: &[u32], group: &wgpu::BindGroupLayout) -> wgpu::ComputePipeline {
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[group], push_constant_ranges: &[] });
        // Safety: the words are a module for this device (`mma`), as the caller promises.
        let module = unsafe { self.device.create_shader_module_spirv(&wgpu::ShaderModuleDescriptorSpirV { label: None, source: std::borrow::Cow::Borrowed(words) }) };
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    /// The bindings 0, 1, 2, ... of group 0: a uniform buffer where `uniform[i]`, else a storage
    /// buffer (read and written).
    fn uniform_layout(&self, uniform: &[bool]) -> wgpu::BindGroupLayout {
        let entries: Vec<wgpu::BindGroupLayoutEntry> = uniform
            .iter()
            .enumerate()
            .map(|(i, &u)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: if u { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: false } }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            })
            .collect();
        self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries })
    }

    /// Vulkan's device under wgpu's, for what is freed outside `Gpu` (`free`'s call, where no `Gpu` is at hand).
    pub fn raw(&self) -> ash::Device {
        self.raw.clone()
    }

    /// What `Importer::import` needs of the device, for a thread of the load's own: None where the
    /// device cannot take RAM the process allocated (VK_EXT_external_memory_host).
    pub fn importer(&self) -> Option<Importer> {
        let families = self.dma.as_ref().map(|d| d.families);
        self.imports.then(|| Importer { device: self.device.clone(), raw: self.raw.clone(), instance: self.instance.clone(), memory: self.memory, families })
    }
}

/// The device as `Importer::import` needs it (`Gpu::importer`), which a thread of its own may own:
/// the driver took 0.6 s a GB of RAM on this PC, and the engine goes on meanwhile.
pub struct Importer {
    device: wgpu::Device,
    raw: ash::Device,
    instance: ash::Instance,
    memory: vk::PhysicalDeviceMemoryProperties,
    families: Option<[u32; 2]>, // wgpu's and the copy engine's, where there is one: buffers for both
}

impl Importer {
    /// Pieces of RAM this process allocated, each `(at, bytes)`, as buffers the GPU copies from
    /// and kernels bind (VK_EXT_external_memory_host): the CPU goes on reading and writing them
    /// as before, cached, and the GPU reaches the same bytes over its link with no copy through
    /// other memory. The driver keeps what it takes in place, as a lock does. `at` and `bytes`
    /// are multiples of the device's alignment for this (4 KiB on this PC's driver). Takes the
    /// pieces in order until the driver refuses one, and returns those it took, each with its
    /// raw buffer and memory (`Gpu::free` gives the memory back once wgpu has dropped the buffer
    /// and the GPU is done with it).
    ///
    /// Safety: the memory stays allocated, at the same place, for as long as the buffers are used.
    pub unsafe fn import(&self, pieces: &[(usize, usize)]) -> Vec<(wgpu::Buffer, vk::Buffer, vk::DeviceMemory)> {
        let mut made = vec![];
        for &(at, bytes) in pieces {
            let Some((buffer, memory)) = self.import_one(at as *mut u8, bytes as u64) else { break };
            let desc = wgpu::BufferDescriptor { label: None, size: bytes as u64, usage: U::STORAGE | U::COPY_SRC | U::COPY_DST, mapped_at_creation: false };
            made.push((self.device.create_buffer_from_hal::<Vulkan>(wgpu::hal::vulkan::Device::buffer_from_raw(buffer), &desc), buffer, memory));
        }
        made
    }

    /// `import` of one piece: its buffer and memory; None where the driver refuses it.
    unsafe fn import_one(&self, at: *mut u8, bytes: u64) -> Option<(vk::Buffer, vk::DeviceMemory)> {
        use vk::ExternalMemoryHandleTypeFlags as H;
        let ext = ash::ext::external_memory_host::Device::new(&self.instance, &self.raw);
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        if (ext.fp().get_memory_host_pointer_properties_ext)(self.raw.handle(), H::HOST_ALLOCATION_EXT, at as *const _, &mut props) != vk::Result::SUCCESS {
            return None;
        }
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(H::HOST_ALLOCATION_EXT);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let info = vk::BufferCreateInfo::default().size(bytes).usage(usage).push_next(&mut external);
        let info = match &self.families {
            Some(families) => info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(families),
            None => info,
        };
        let buffer = self.raw.create_buffer(&info, None).ok()?;
        let need = self.raw.get_buffer_memory_requirements(buffer);
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        // Of the kinds the driver allows for this RAM, one the CPU caches if there is one.
        let index = (0..types.len()).filter(|&i| need.memory_type_bits & props.memory_type_bits & 1 << i != 0).max_by_key(|&i| types[i].property_flags.contains(vk::MemoryPropertyFlags::HOST_CACHED));
        let made = index.filter(|_| need.size <= bytes).and_then(|index| {
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(H::HOST_ALLOCATION_EXT).host_pointer(at as *mut _);
            let info = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(index as u32).push_next(&mut import);
            let memory = self.raw.allocate_memory(&info, None).ok()?;
            if self.raw.bind_buffer_memory(buffer, memory, 0).is_err() {
                self.raw.free_memory(memory, None);
                return None;
            }
            Some(memory)
        });
        match made {
            Some(memory) => Some((buffer, memory)),
            None => {
                self.raw.destroy_buffer(buffer, None);
                None
            }
        }
    }

    /// Whether the driver would still give `bytes` of RAM to buffers the CPU sees (`Gpu::host`):
    /// it takes them, in parts of a GiB at most, and gives them back at once. The RAM a device
    /// takes (`import`) and the RAM of its host buffers come out of one limit (on Windows, half
    /// the PC's RAM), which no query reports before an allocation fails.
    pub fn host_room(&self, bytes: u64) -> bool {
        use vk::MemoryPropertyFlags as M;
        const PART: u64 = 1 << 30;
        unsafe {
            let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let Ok(buffer) = self.raw.create_buffer(&vk::BufferCreateInfo::default().size(1 << 16).usage(usage), None) else { return false };
            let need = self.raw.get_buffer_memory_requirements(buffer);
            self.raw.destroy_buffer(buffer, None);
            let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
            let want = M::HOST_VISIBLE | M::HOST_COHERENT;
            let Some(index) = (0..types.len()).find(|&i| need.memory_type_bits & 1 << i != 0 && types[i].property_flags.contains(want) && !types[i].property_flags.contains(M::DEVICE_LOCAL)) else {
                return false;
            };
            let mut taken = vec![];
            let mut left = bytes;
            while left > 0 {
                let part = left.min(PART);
                match self.raw.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(part).memory_type_index(index as u32), None) {
                    Ok(memory) => taken.push(memory),
                    Err(_) => break,
                }
                left -= part;
            }
            let all = left == 0;
            for memory in taken {
                self.raw.free_memory(memory, None);
            }
            all
        }
    }
}

impl Gpu {
    /// A raw buffer's making: of `bytes` for `usage`, and for both queues where there is a copy engine.
    fn made(&self, bytes: u64, usage: vk::BufferUsageFlags) -> vk::BufferCreateInfo<'_> {
        let info = vk::BufferCreateInfo::default().size(bytes).usage(usage);
        match &self.dma {
            Some(d) => info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&d.families),
            None => info,
        }
    }

    /// The VRAM this process may use before Windows starts moving its memory out to shared
    /// memory in RAM (slow, and silent), and how much of it the process uses now, in bytes:
    /// the budget and usage of the heap VRAM's buffers come from (`vram_heap`; VK_EXT_memory_budget). None if
    /// the driver does not report them.
    ///
    /// NVIDIA's driver leaves most of what other programs hold out of its budget on Windows, so there the budget is at
    /// most what this process holds and what is free by Windows' own count (`Held`; KEYHOLE_VRAM_HELD=0: the driver's
    /// alone, =1: so on every card). On an RTX 3090 beside 2.1 GB of other programs' the budget read 24.70 GB, then
    /// 24.05: a load that filled it but for 0.6 GB asked the card for 1.1 GB more than it can hold, Windows moved as much
    /// into RAM, and a conversation's six prompts were read at 189 tokens a second for 451 with room left. On Linux the
    /// budget is likewise at most what this process holds and what is free once every program has its VRAM back
    /// (`Held::bytes`), on every card amdgpu's sysfs counts.
    pub fn vram(&self) -> Option<(u64, u64)> {
        let (budget, used) = self.vram_by_driver()?;
        // Windows keeps part of the card for itself outside every count; on Linux sysfs' count has the kernel's own.
        let keeps = if cfg!(windows) { WINDOWS_KEEPS } else { 0 };
        let free = self.held.as_ref().and_then(Held::bytes).map(|held| self.vram_size().saturating_sub(keeps + held));
        Some((free.map_or(budget, |free| budget.min(used + free)), used))
    }

    /// `vram` as the driver tells it.
    pub fn vram_by_driver(&self) -> Option<(u64, u64)> {
        if !self.budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        {
            let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            unsafe { self.instance.get_physical_device_memory_properties2(self.physical, &mut props) };
        }
        let heap = self.vram_heap()?;
        Some((budget.heap_budget[heap], budget.heap_usage[heap]))
    }

    /// `vram`, and how much of this process's GPU memory is in RAM: the usage of the largest
    /// heap that is not device-local, where Windows puts what it moves out of VRAM (bytes).
    pub fn heaps(&self) -> Option<[u64; 3]> {
        let (budget, used) = self.vram()?;
        let mut heaps = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let props = {
            let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut heaps);
            unsafe { self.instance.get_physical_device_memory_properties2(self.physical, &mut props) };
            props.memory_properties
        };
        let ram = props.memory_heaps[..props.memory_heap_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, h)| !h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, h)| h.size)
            .map_or(0, |(i, _)| heaps.heap_usage[i]);
        Some([budget, used, ram])
    }

    /// The size of the heap VRAM's buffers come from (`vram_heap`), in bytes: the card's VRAM as
    /// the driver gives it.
    pub fn vram_size(&self) -> u64 {
        self.vram_heap().map_or(0, |heap| self.memory.memory_heaps[heap].size)
    }

    /// The heap VRAM's buffers come from: that of the first memory type in VRAM alone
    /// (device-local and not host-visible, as `vram_raw` and `own` take), else the largest
    /// device-local heap. A driver may give the VRAM the CPU writes (Resizable BAR) a heap of its
    /// own beside it, whose budget and usage are not those of the buffers.
    fn vram_heap(&self) -> Option<usize> {
        use vk::MemoryPropertyFlags as M;
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let heaps = &self.memory.memory_heaps[..self.memory.memory_heap_count as usize];
        let alone = types.iter().find(|t| t.property_flags.contains(M::DEVICE_LOCAL) && !t.property_flags.contains(M::HOST_VISIBLE));
        alone.map(|t| t.heap_index as usize).or_else(|| heaps.iter().enumerate().filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|(_, h)| h.size).map(|(i, _)| i))
    }

    /// The device's memory as the driver gives it, a line a heap: its size, budget and use
    /// (VK_EXT_memory_budget, where the driver reports them), whether it is VRAM's (`vram_heap`),
    /// and the memory types on it with their flags (`kbench mem`).
    pub fn memory_lines(&self) -> Vec<String> {
        use vk::MemoryPropertyFlags as M;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        if self.budget {
            let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            unsafe { self.instance.get_physical_device_memory_properties2(self.physical, &mut props) };
        }
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let names = [(M::DEVICE_LOCAL, "device-local"), (M::HOST_VISIBLE, "host-visible"), (M::HOST_COHERENT, "coherent"), (M::HOST_CACHED, "cached"), (M::DEVICE_COHERENT_AMD, "AMD-coherent"), (M::DEVICE_UNCACHED_AMD, "AMD-uncached")];
        let gb = |bytes: u64| bytes as f64 / 1e9;
        (0..self.memory.memory_heap_count as usize)
            .map(|h| {
                let heap = self.memory.memory_heaps[h];
                let on: Vec<String> = types.iter().enumerate().filter(|(_, t)| t.heap_index as usize == h).map(|(i, t)| {
                    let flags: Vec<&str> = names.iter().filter(|(flag, _)| t.property_flags.contains(*flag)).map(|(_, name)| *name).collect();
                    format!("{i} {}", if flags.is_empty() { "plain".to_string() } else { flags.join("+") })
                }).collect();
                let what = if Some(h) == self.vram_heap() { "VRAM's" } else if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) { "device-local" } else { "RAM" };
                format!("heap {h}, {what}: {:.2} GB, budget {:.2} GB, used {:.2} GB; types {}", gb(heap.size), gb(budget.heap_budget[h]), gb(budget.heap_usage[h]), on.join(", "))
            })
            .collect()
    }

    /// What `vram` says while this process holds `bytes` more of VRAM. Windows gives a process a
    /// larger budget while it holds little (16.3 GB on this PC until 12 GB are taken, 15.4 after:
    /// results/archive/engine.md), so a load that will hold more learns its budget here first: the
    /// memory is made in pieces of at most a GiB (a driver may allow no larger one), the budget
    /// read, and the memory given back at once, the pieces in reverse order, so that what is
    /// made next finds the card as it was. Where the card has no room for a piece, the budget is
    /// read then: if what is held, what is left to make and `spare` are more than it, there will
    /// be none, and it says so at once (the budget and use then, and the bytes left); otherwise
    /// the card is still being given back, and it tries again as `room` does, for WAIT at most.
    /// None inside: the driver reports no budget.
    pub fn vram_holding(&self, bytes: u64, spare: u64) -> Result<(u64, u64), Option<(u64, u64, u64)>> {
        use vk::MemoryPropertyFlags as M;
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let index = (0..types.len()).find(|&i| types[i].property_flags.contains(M::DEVICE_LOCAL) && !types[i].property_flags.contains(M::HOST_VISIBLE)).ok_or(None)?;
        let t0 = Instant::now();
        loop {
            let (mut held, mut left) = (vec![], bytes);
            while left > 0 {
                let piece = left.min(1 << 30);
                let info = vk::MemoryAllocateInfo::default().allocation_size(piece).memory_type_index(index as u32);
                let Ok(memory) = (unsafe { self.raw.allocate_memory(&info, None) }) else { break };
                held.push(memory);
                left -= piece;
            }
            let vram = self.vram(); // holding what was made
            held.into_iter().rev().for_each(|memory| unsafe { self.raw.free_memory(memory, None) });
            let (budget, used) = vram.ok_or(None)?;
            if left == 0 {
                return Ok((budget, used));
            }
            if used + left + spare > budget || t0.elapsed() >= WAIT {
                return Err(Some((budget, used, left)));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    /// `make` until it makes what it makes, the VRAM for `bytes`: while the card has no room it
    /// tries again every quarter second, for WAIT at most, and says in a line how long it waited.
    /// A program that has just ended gives its VRAM back over some seconds (the card's use fell
    /// from 16.1 GB to 8.65 GB about 2 s after an engine ended, and to 1.4 GB a second later), and
    /// a load that began in them found no room. Past WAIT it panics, with the bytes and the place
    /// in the engine that asked for them.
    #[track_caller]
    fn room<T>(&self, bytes: u64, make: impl FnMut() -> Option<T>) -> T {
        let at = std::panic::Location::caller();
        match self.within(bytes, WAIT, at, make) {
            Ok(made) => made,
            Err((seconds, tries)) => panic!("VRAM has no room for {bytes} bytes ({at}), after {seconds:.1} s and {tries} tries"),
        }
    }

    /// `room`'s tries, for `wait` at most: what `make` made, or past `wait` the seconds and the
    /// tries it took (`room` panics then; `try_buffer`'s caller goes on without the buffer).
    fn within<T>(&self, bytes: u64, wait: Duration, at: &std::panic::Location, mut make: impl FnMut() -> Option<T>) -> Result<T, (f64, usize)> {
        let t0 = Instant::now();
        let mut tries = 0;
        loop {
            if let Some(made) = make() {
                if tries > 0 {
                    println!("  VRAM had no room for {bytes} bytes ({at}) until {:.1} s and {tries} tries later: the card was still being given back", t0.elapsed().as_secs_f64());
                }
                return Ok(made);
            }
            tries += 1;
            if t0.elapsed() >= wait {
                return Err((t0.elapsed().as_secs_f64(), tries));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    /// A buffer of wgpu's, as `room` makes it: an allocation that finds VRAM full is an error
    /// that wgpu's default handler turns into a panic, so it is made inside error scopes and
    /// tried again; any other error panics as before.
    #[track_caller]
    pub fn buffer(&self, bytes: u64, usage: U) -> wgpu::Buffer {
        let desc = wgpu::BufferDescriptor { label: None, size: bytes.max(4), usage, mapped_at_creation: false };
        self.room(bytes, || self.wgpu_buffer(&desc))
    }

    /// `buffer`'s buffer, or None where VRAM has no room for it within `wait`: for the VRAM a
    /// request makes, which must not end the engine and the context it holds (the pictures'
    /// encoder, qwen4_vision.rs).
    #[track_caller]
    pub fn try_buffer(&self, bytes: u64, usage: U, wait: Duration) -> Option<wgpu::Buffer> {
        let desc = wgpu::BufferDescriptor { label: None, size: bytes.max(4), usage, mapped_at_creation: false };
        self.within(bytes, wait, std::panic::Location::caller(), || self.wgpu_buffer(&desc)).ok()
    }

    /// `storage`'s buffer, or None (`try_buffer`); never on memory of its own.
    #[track_caller]
    pub fn try_storage(&self, bytes: u64, wait: Duration) -> Option<wgpu::Buffer> {
        self.try_buffer(bytes, U::STORAGE | U::COPY_DST | U::COPY_SRC, wait)
    }

    /// `weights`' buffer, or None (`try_buffer`).
    #[track_caller]
    pub fn try_weights(&self, data: &[u8], wait: Duration) -> Option<wgpu::Buffer> {
        let buffer = self.try_storage(data.len() as u64, wait)?;
        self.load(&buffer, 0, data);
        Some(buffer)
    }

    /// One try at a buffer of wgpu's: None where the card has no room for it.
    fn wgpu_buffer(&self, desc: &wgpu::BufferDescriptor) -> Option<wgpu::Buffer> {
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let buffer = self.device.create_buffer(desc);
        let (invalid, short) = (pollster::block_on(self.device.pop_error_scope()), pollster::block_on(self.device.pop_error_scope()));
        match (invalid, short) {
            (None, None) => Some(buffer),
            (Some(e), _) if !e.to_string().to_lowercase().contains("memory") => panic!("wgpu error: {e}"),
            _ => None, // "Not enough memory left": the card is full
        }
    }

    /// A buffer kernels read and write, `bytes` long, zeroed. Where `self.own` is set, one of 1
    /// to 32 MiB is on memory of its own, exactly its size (`own`): wgpu's allocator gives a
    /// buffer under 32 MiB a buddy block of the next power of two. Smaller ones stay with wgpu
    /// (they are many and lose little); larger ones it gives memory of their own already.
    // shortcut: an `own` buffer's memory is not freed when the buffer is dropped. Whoever sets `own` sets it only around buffers that are never dropped, and makes with `buffer` what it drops and makes again meanwhile.
    #[track_caller]
    pub fn storage(&self, bytes: u64) -> wgpu::Buffer {
        if self.own && bytes % 4 == 0 && (1 << 20..if self.first { u64::MAX } else { 32 << 20 }).contains(&bytes) {
            return self.own(bytes);
        }
        self.buffer(bytes, U::STORAGE | U::COPY_DST | U::COPY_SRC)
    }

    /// A buffer the CPU can read once the GPU has copied something into it.
    #[track_caller]
    pub fn staging(&self, bytes: u64) -> wgpu::Buffer {
        self.buffer(bytes, U::MAP_READ | U::COPY_DST)
    }

    /// A buffer in RAM that the GPU copies from or into, and that the CPU reads and writes
    /// through the returned pointer at any time, with no copy through wgpu. Ordering between
    /// the two is by events (`wait_for_cpu`, `signal_cpu`). `read`: memory the CPU caches,
    /// for what the GPU writes and the CPU reads.
    // shortcut: the memory is never freed, as the model lives until the program ends; free it in a Drop if models come and go.
    pub fn host(&self, bytes: u64, read: bool) -> (wgpu::Buffer, *mut u8) {
        let (buffer, at, _) = self.host_raw(bytes, read);
        (buffer, at)
    }

    /// `host`, and the buffer's raw handle, for `copies`.
    pub fn host_raw(&self, bytes: u64, read: bool) -> (wgpu::Buffer, *mut u8, vk::Buffer) {
        use vk::MemoryPropertyFlags as M;
        unsafe {
            let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = self.raw.create_buffer(&self.made(bytes, usage), None).expect("creating a host buffer");
            let need = self.raw.get_buffer_memory_requirements(buffer);
            let want = M::HOST_VISIBLE | M::HOST_COHERENT | if read { M::HOST_CACHED } else { M::empty() };
            let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
            let index = (0..types.len())
                .find(|&i| need.memory_type_bits & 1 << i != 0 && types[i].property_flags.contains(want) && !types[i].property_flags.contains(M::DEVICE_LOCAL))
                .expect("no memory type in RAM that the CPU sees");
            let info = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(index as u32);
            let memory = self.raw.allocate_memory(&info, None).expect("allocating a host buffer");
            self.raw.bind_buffer_memory(buffer, memory, 0).expect("binding a host buffer");
            let at = self.raw.map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty()).expect("mapping a host buffer") as *mut u8;
            let desc = wgpu::BufferDescriptor { label: None, size: bytes, usage: U::COPY_SRC | U::COPY_DST, mapped_at_creation: false };
            (self.device.create_buffer_from_hal::<Vulkan>(wgpu::hal::vulkan::Device::buffer_from_raw(buffer), &desc), at, buffer)
        }
    }

    /// A storage buffer in VRAM of `bytes` on memory of its own, zeroed, as `own` makes one, with
    /// its raw handle (for `copies`) and its memory, which `free` gives back once wgpu has
    /// dropped the buffer and the GPU is done with it (wgpu frees the buffer, not the memory).
    /// None where the card has no room: the driver refuses memory of its own past what VRAM
    /// holds, where it makes wgpu's buffers past the budget.
    pub fn vram_raw(&self, bytes: u64) -> Option<(wgpu::Buffer, vk::Buffer, vk::DeviceMemory)> {
        self.vram_on(bytes, false).map(|(buffer, raw, memory, _)| (buffer, raw, memory))
    }

    /// Whether the device has VRAM that the CPU writes too (`vram_mapped`).
    pub fn has_mapped_vram(&self) -> bool {
        self.memory.memory_types[..self.memory.memory_type_count as usize].iter().any(|t| Self::mapped_kind(t.property_flags))
    }

    /// How much VRAM the CPU writes, in bytes: the largest heap of a memory type `vram_mapped`
    /// takes (`mapped_kind`), 0 if none. All of the card's VRAM (`vram_size`) where Resizable BAR
    /// is on; without it a driver still gives such a type, on a window of its own, 256 MB on most
    /// cards.
    pub fn bar_window(&self) -> u64 {
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        types.iter().filter(|t| Self::mapped_kind(t.property_flags)).map(|t| self.memory.memory_heaps[t.heap_index as usize].size).max().unwrap_or(0)
    }

    /// A memory type `vram_mapped` takes: VRAM the CPU sees, and not the kinds the GPU does not
    /// cache (VK_AMD_device_coherent_memory), as kernels read the experts there.
    fn mapped_kind(f: vk::MemoryPropertyFlags) -> bool {
        use vk::MemoryPropertyFlags as M;
        f.contains(M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT) && !f.intersects(M::DEVICE_COHERENT_AMD | M::DEVICE_UNCACHED_AMD)
    }

    /// `vram_raw` on VRAM that the CPU writes too (Resizable BAR: memory both device-local and
    /// host-visible), mapped for as long as it lives, at the address returned last. What the
    /// CPU writes there goes over the card's link straight into VRAM, with no copy: the moves'
    /// packing writes it at 21 GB/s on this PC (results/qwen.md, "The moves packed straight into
    /// VRAM"). The memory is write-combined, for whole lines written in order and never read. None where the device has no such memory (`has_mapped_vram`), or the
    /// card no room.
    pub fn vram_mapped(&self, bytes: u64) -> Option<(wgpu::Buffer, vk::Buffer, vk::DeviceMemory, *mut u8)> {
        self.vram_on(bytes, true).map(|(buffer, raw, memory, at)| (buffer, raw, memory, at.expect("mapped VRAM")))
    }

    /// Memory of `bytes` of the type `index`, one of VRAM's: at the highest priority with KEYHOLE_PRIORITY=1.
    unsafe fn take(&self, bytes: u64, index: usize) -> ash::prelude::VkResult<vk::DeviceMemory> {
        let mut ranked = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
        let info = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(index as u32);
        unsafe { self.raw.allocate_memory(&if self.first { info.push_next(&mut ranked) } else { info }, None) }
    }

    /// `vram_raw`, or with `mapped` `vram_mapped`.
    fn vram_on(&self, bytes: u64, mapped: bool) -> Option<(wgpu::Buffer, vk::Buffer, vk::DeviceMemory, Option<*mut u8>)> {
        use vk::MemoryPropertyFlags as M;
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = self.raw.create_buffer(&self.made(bytes, usage), None).expect("creating a buffer in VRAM");
            let need = self.raw.get_buffer_memory_requirements(buffer);
            let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
            let kind = |f: M| if mapped { Self::mapped_kind(f) } else { f.contains(M::DEVICE_LOCAL) && !f.contains(M::HOST_VISIBLE) };
            // Of the types that fit, the first on the largest heap: a driver may give the VRAM the
            // CPU writes a window of its own of 256 MB beside a heap of all of it.
            let heap = |i: usize| self.memory.memory_heaps[types[i].heap_index as usize].size;
            let Some(index) = (0..types.len()).filter(|&i| need.memory_type_bits & 1 << i != 0 && kind(types[i].property_flags)).max_by_key(|&i| (heap(i), std::cmp::Reverse(i))) else {
                assert!(mapped, "no memory type in VRAM alone");
                self.raw.destroy_buffer(buffer, None);
                return None;
            };
            let Ok(memory) = self.take(need.size, index) else {
                self.raw.destroy_buffer(buffer, None);
                return None;
            };
            self.raw.bind_buffer_memory(buffer, memory, 0).expect("binding a buffer in VRAM");
            let at = mapped.then(|| self.raw.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).expect("mapping VRAM") as *mut u8);
            let desc = wgpu::BufferDescriptor { label: None, size: bytes, usage: U::STORAGE | U::COPY_DST | U::COPY_SRC, mapped_at_creation: false };
            let made = self.device.create_buffer_from_hal::<Vulkan>(wgpu::hal::vulkan::Device::buffer_from_raw(buffer), &desc);
            // wgpu takes a buffer it did not make for written, and Vulkan promises nothing of new memory.
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&made, 0, None);
            self.queue.submit([encoder.finish()]);
            Some((made, buffer, memory, at))
        }
    }

    /// Gives back the memory of a `vram_raw` buffer that wgpu has dropped and freed (`wait`).
    pub fn free(&self, memory: vk::DeviceMemory) {
        unsafe { self.raw.free_memory(memory, None) };
    }

    /// As `host`, a buffer in RAM mapped for the CPU, but one that kernels may bind as storage
    /// and read over the card's link (kbench `hostgather`, `ramgpu`). `cached`: memory the CPU
    /// caches, which its own reads need (the other kind is write-combined, and a read of it is
    /// not cached). Measurement only: the engine's one such buffer is `host_word`'s.
    // shortcut: never freed, like `host`'s memory.
    pub fn host_storage(&self, bytes: u64, cached: bool) -> (wgpu::Buffer, *mut u8) {
        self.host_bound(bytes, |flags| flags.contains(vk::MemoryPropertyFlags::HOST_CACHED) == cached)
    }

    /// `host_storage` in memory the CPU caches, for words the CPU writes while a running kernel
    /// reads them (qwen4.rs `WarmUp`). Where the device has it (`uncached`), memory the GPU does
    /// not cache either, so that a kernel that reads a word again finds what the CPU wrote since;
    /// elsewhere the GPU's cache may keep what a kernel read first.
    pub fn host_word(&self, bytes: u64) -> (wgpu::Buffer, *mut u8) {
        use vk::MemoryPropertyFlags as M;
        match self.uncached {
            true => self.host_bound(bytes, |flags| flags.contains(M::HOST_CACHED | M::DEVICE_COHERENT_AMD | M::DEVICE_UNCACHED_AMD)),
            false => self.host_storage(bytes, true),
        }
    }

    /// `host_storage` in the first memory type in RAM whose flags `kind` takes.
    fn host_bound(&self, bytes: u64, kind: impl Fn(vk::MemoryPropertyFlags) -> bool) -> (wgpu::Buffer, *mut u8) {
        use vk::MemoryPropertyFlags as M;
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = self.raw.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(usage), None).expect("creating a host storage buffer");
            let need = self.raw.get_buffer_memory_requirements(buffer);
            let want = M::HOST_VISIBLE | M::HOST_COHERENT;
            let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
            let index = (0..types.len())
                .find(|&i| need.memory_type_bits & 1 << i != 0 && types[i].property_flags.contains(want) && !types[i].property_flags.contains(M::DEVICE_LOCAL) && kind(types[i].property_flags))
                .expect("no memory type in RAM that a kernel may bind");
            let info = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(index as u32);
            let memory = self.raw.allocate_memory(&info, None).expect("allocating a host storage buffer");
            self.raw.bind_buffer_memory(buffer, memory, 0).expect("binding a host storage buffer");
            let at = self.raw.map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty()).expect("mapping a host storage buffer") as *mut u8;
            let desc = wgpu::BufferDescriptor { label: None, size: bytes, usage: U::STORAGE | U::COPY_SRC | U::COPY_DST, mapped_at_creation: false };
            (self.device.create_buffer_from_hal::<Vulkan>(wgpu::hal::vulkan::Device::buffer_from_raw(buffer), &desc), at)
        }
    }

    /// A storage buffer in VRAM on memory of its own, exactly as long as it is (a multiple of 4
    /// bytes), zeroed. wgpu gets a buffer under 32 MiB a buddy block of its allocator, the next
    /// power of two: a tensor of 22.5 MiB takes 32 there (gpu-alloc, Config::dedicated_threshold).
    ///
    /// **The rule: only for a buffer that lives as long as the model.** wgpu frees the buffer
    /// when it is dropped, not this memory, so a buffer made here for one request, one picture
    /// or one step and then dropped leaves its VRAM behind every time. Such buffers are made
    /// with `storage` while `self.own` is clear, or with `buffer`.
    // shortcut: the memory is never freed, like `host`'s; free it in a Drop of a type of our own if buffers of this kind ever come and go.
    #[track_caller]
    pub fn own(&self, bytes: u64) -> wgpu::Buffer {
        use vk::MemoryPropertyFlags as M;
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = self.raw.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(usage), None).expect("creating a buffer of its own");
            let need = self.raw.get_buffer_memory_requirements(buffer);
            let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
            let index = (0..types.len())
                .find(|&i| need.memory_type_bits & 1 << i != 0 && types[i].property_flags.contains(M::DEVICE_LOCAL) && !types[i].property_flags.contains(M::HOST_VISIBLE))
                .expect("no memory type in VRAM alone");
            let memory = self.room(need.size, || match self.take(need.size, index) {
                Ok(memory) => Some(memory),
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => None,
                Err(e) => panic!("allocating a buffer of its own: {e}"),
            });
            self.raw.bind_buffer_memory(buffer, memory, 0).expect("binding a buffer of its own");
            let desc = wgpu::BufferDescriptor { label: None, size: bytes, usage: U::STORAGE | U::COPY_DST | U::COPY_SRC, mapped_at_creation: false };
            let buffer = self.device.create_buffer_from_hal::<Vulkan>(wgpu::hal::vulkan::Device::buffer_from_raw(buffer), &desc);
            // wgpu takes a buffer it did not make for written, and Vulkan promises nothing of new memory.
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&buffer, 0, None);
            self.queue.submit([encoder.finish()]);
            buffer
        }
    }

    /// A block of VRAM of `bytes`, for buffers that share it (`alias`): a batch's rows and the
    /// experts their idle part holds (qwen4.rs `Lend`). Vulkan promises nothing of its bytes.
    // shortcut: never freed, like `own`'s memory; the buffers on it live as long as the model.
    #[track_caller]
    pub fn block(&self, bytes: u64) -> vk::DeviceMemory {
        use vk::MemoryPropertyFlags as M;
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let probe = self.raw.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(usage), None).expect("creating a buffer to size a block");
            let need = self.raw.get_buffer_memory_requirements(probe);
            self.raw.destroy_buffer(probe, None);
            let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
            let index = (0..types.len())
                .find(|&i| need.memory_type_bits & 1 << i != 0 && types[i].property_flags.contains(M::DEVICE_LOCAL) && !types[i].property_flags.contains(M::HOST_VISIBLE))
                .expect("no memory type in VRAM alone");
            self.room(bytes, || match self.take(need.size.max(bytes), index) {
                Ok(memory) => Some(memory),
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => None,
                Err(e) => panic!("allocating a block of VRAM: {e}"),
            })
        }
    }

    /// A storage buffer on `bytes` of `block` from byte `at` on. Buffers on one block may overlap,
    /// and wgpu, which sees each as a buffer of its own, orders nothing between them: whoever
    /// uses one where another was used orders the two (`barrier`).
    pub fn alias(&self, block: vk::DeviceMemory, at: u64, bytes: u64) -> wgpu::Buffer {
        self.alias_raw(block, at, bytes).0
    }

    /// `alias`, and the buffer's raw handle, for the copy engine (`dma`).
    pub fn alias_raw(&self, block: vk::DeviceMemory, at: u64, bytes: u64) -> (wgpu::Buffer, vk::Buffer) {
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = self.raw.create_buffer(&self.made(bytes, usage), None).expect("creating a buffer on a block");
            let need = self.raw.get_buffer_memory_requirements(buffer);
            assert!(at % need.alignment == 0, "a buffer at byte {at} of a block, where its kind must start on a multiple of {}", need.alignment);
            self.raw.bind_buffer_memory(buffer, block, at).expect("binding a buffer to a block");
            let desc = wgpu::BufferDescriptor { label: None, size: bytes, usage: U::STORAGE | U::COPY_DST | U::COPY_SRC, mapped_at_creation: false };
            (self.device.create_buffer_from_hal::<Vulkan>(wgpu::hal::vulkan::Device::buffer_from_raw(buffer), &desc), buffer)
        }
    }

    /// At this point of `encoder`, all that was submitted before is done and what it wrote is
    /// seen by all that follows: what orders buffers that share a block (`alias`), which wgpu
    /// does not.
    pub fn barrier(&self, encoder: &mut wgpu::CommandEncoder) {
        let all = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(all);
        self.record(encoder, |raw, commands| unsafe {
            let every = vk::PipelineStageFlags::ALL_COMMANDS;
            raw.cmd_pipeline_barrier(commands, every, every, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
        });
    }

    /// At this point of `encoder`, what the CPU wrote into memory the GPU uses before the submission
    /// (`vram_mapped`'s) is seen by all that follows, as `barrier` has the GPU's own writes seen. A
    /// submission makes such writes seen by itself; this says so to the driver in so many words.
    pub fn host_barrier(&self, encoder: &mut wgpu::CommandEncoder) {
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::HOST_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ);
        self.record(encoder, |raw, commands| unsafe {
            raw.cmd_pipeline_barrier(commands, vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
        });
    }

    /// An event: a flag the CPU and the GPU set, and wait for, in the middle of a submission.
    /// Every one is kept in `events`, so that a stop can set them all (`stop::release`).
    // shortcut: never destroyed, like the host buffers' memory.
    pub fn event(&self) -> vk::Event {
        let event = unsafe { self.raw.create_event(&vk::EventCreateInfo::default(), None) }.unwrap_or_else(|e| stop::fatal("creating an event", e));
        self.events.lock().unwrap().push(event);
        event
    }

    /// Sets `event`, which the GPU may be waiting on inside a submission (`wait_for_cpu`) to copy
    /// what this thread just wrote into a host buffer: `wrote_host` first.
    pub fn set(&self, event: vk::Event) {
        wrote_host();
        unsafe { self.raw.set_event(event) }.unwrap_or_else(|e| stop::fatal("setting an event", e))
    }

    /// Once the process is stopping (`stop`), events are no longer reset: what the GPU waits on stays set.
    pub fn reset(&self, event: vk::Event) {
        if !stop::stopping() {
            unsafe { self.raw.reset_event(event) }.unwrap_or_else(|e| stop::fatal("resetting an event", e))
        }
    }

    /// Whether `event` is set.
    pub fn is_set(&self, event: vk::Event) -> bool {
        unsafe { self.raw.get_event_status(event) }.unwrap_or_else(|e| stop::fatal("reading an event", e))
    }

    /// `is_set` of one event, as a check that needs nothing else of the Gpu (`Store::copies_from`).
    pub fn watcher(&self, event: vk::Event) -> Box<dyn Fn() -> bool> {
        let raw = self.raw.clone();
        Box::new(move || unsafe { raw.get_event_status(event) }.unwrap_or_else(|e| stop::fatal("reading an event", e)))
    }

    /// Waits, spinning, until the GPU sets `event` (`signal_cpu`).
    ///
    /// Once the process is stopping (`stop`), every event is set before the GPU has written what
    /// it stands for, and what follows a wait would read rows and picks that are not there yet: a
    /// stop in the middle of a reply ended in a panic that way (`Store::arrived` on an expert
    /// never asked for). The thread then waits for the watcher instead, which ends the process
    /// once the GPU is idle, or after 2 s.
    ///
    /// A GPU that has not set it after `gpu_wait_limit` (30 s) has had the submission ended under it: amdgpu resets a
    /// queue whose work runs 10 s ("ring gfx_0.0.0 timeout") without always losing the device, and the event is then never
    /// set. The process ends with a line that says so (`stop::fatal`), where before it spun on this event until it was killed.
    pub fn wait_for_gpu(&self, event: vk::Event) {
        // A lost device (the driver reset the GPU) ends the process with a line that says so (`stop::fatal`), off the
        // loop's own path; so does an event not set for `gpu_wait_limit`, where amdgpu reset the ring without losing the device.
        let mut spins = 0u32;
        let mut since: Option<Instant> = None;
        while !unsafe { self.raw.get_event_status(event) }.unwrap_or_else(|e| stop::fatal("reading an event", e)) {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins % (1 << 16) == 0 {
                let began = *since.get_or_insert_with(Instant::now);
                if began.elapsed() > gpu_wait_limit() && !stop::stopping() {
                    stop::fatal(&format!("waiting {:.0} s for an event, most likely after a reset of the GPU (`journalctl -k` says \"ring ... timeout\"; KEYHOLE_GPU_WAIT_S sets the wait)", began.elapsed().as_secs_f64()), vk::Result::TIMEOUT);
                }
            }
        }
        if stop::stopping() {
            loop {
                std::thread::park();
            }
        }
    }

    /// From this point of `encoder` on, the GPU waits until the CPU sets `event`; copies after
    /// it see what the CPU wrote into host buffers before setting it.
    pub fn wait_for_cpu(&self, encoder: &mut wgpu::CommandEncoder, event: vk::Event) {
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::HOST_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        self.record(encoder, |raw, commands| unsafe {
            raw.cmd_wait_events(commands, &[event], vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::TRANSFER, &[barrier], &[], &[]);
        });
    }

    /// From this point of `encoder` on, the GPU waits until the CPU sets `event`, which it does once
    /// copies of the copy engine (`Dma::copy`) are done: what they wrote is seen by all that follows,
    /// as after `barrier`.
    pub fn wait_for_copies(&self, encoder: &mut wgpu::CommandEncoder, event: vk::Event) {
        let all = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::HOST_WRITE | vk::AccessFlags::MEMORY_WRITE).dst_access_mask(all);
        self.record(encoder, |raw, commands| unsafe {
            raw.cmd_wait_events(commands, &[event], vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::ALL_COMMANDS, &[barrier], &[], &[]);
        });
    }

    /// `wait_for_cpu` where kernels after it, and not only copies, read what the CPU wrote before
    /// setting `event` (into VRAM it writes, `vram_mapped`, or into host buffers).
    pub fn wait_for_cpu_kernels(&self, encoder: &mut wgpu::CommandEncoder, event: vk::Event) {
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::HOST_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ);
        let to = vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER;
        self.record(encoder, |raw, commands| unsafe {
            raw.cmd_wait_events(commands, &[event], vk::PipelineStageFlags::HOST, to, &[barrier], &[], &[]);
        });
    }

    /// At this point of `encoder` the GPU sets `event` once all before it is done, with what
    /// copies wrote into host buffers visible to the CPU.
    pub fn signal_cpu(&self, encoder: &mut wgpu::CommandEncoder, event: vk::Event) {
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        self.record(encoder, |raw, commands| unsafe {
            let (transfer, host) = (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST);
            raw.cmd_pipeline_barrier(commands, transfer, host, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            raw.cmd_set_event(commands, event, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
        });
    }

    /// At this point of `encoder`, what the copies before it wrote into host buffers (`host_raw`) is seen by the CPU once
    /// the submission is done, as wgpu's own staging buffers are.
    pub fn copies_seen(&self, encoder: &mut wgpu::CommandEncoder) {
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        self.record(encoder, |raw, commands| unsafe {
            raw.cmd_pipeline_barrier(commands, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
        });
    }

    /// At this point of `encoder` the GPU writes `value` into the first word of `buffer` (a host
    /// buffer, `host_raw`) once all before it is done, and the CPU then sees it there: a count that
    /// tells a thread how far the queue has come, which needs no reset, where an event would need
    /// one that no wait still to come may miss.
    pub fn write_word(&self, encoder: &mut wgpu::CommandEncoder, buffer: vk::Buffer, value: u32) {
        let before = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
        let after = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        self.record(encoder, |raw, commands| unsafe {
            let (every, transfer) = (vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER);
            raw.cmd_pipeline_barrier(commands, every, transfer, vk::DependencyFlags::empty(), &[before], &[], &[]);
            raw.cmd_fill_buffer(commands, buffer, 0, 4, value);
            raw.cmd_pipeline_barrier(commands, transfer, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[after], &[], &[]);
        });
    }

    /// `signal_cpu` where kernels as well as copies wrote into host buffers (`host_storage`): the
    /// event is set once all before it is done, with what either wrote visible to the CPU.
    pub fn signal_cpu_written(&self, encoder: &mut wgpu::CommandEncoder, event: vk::Event) {
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        self.record(encoder, |raw, commands| unsafe {
            let (from, host) = (vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST);
            raw.cmd_pipeline_barrier(commands, from, host, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            raw.cmd_set_event(commands, event, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
        });
    }

    /// At this point of `encoder` the GPU sets `event` once the kernels before it are done, with
    /// what they wrote into host buffers visible to the CPU. Unlike `signal_cpu`'s, the event
    /// waits for no copy before it: a draft step's (qwen4 `head_run`) is not held back by the
    /// moves' copies the queue runs beside it.
    pub fn kernels_done(&self, encoder: &mut wgpu::CommandEncoder, event: vk::Event) {
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        self.record(encoder, |raw, commands| unsafe {
            let (kernels, host) = (vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST);
            raw.cmd_pipeline_barrier(commands, kernels, host, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            raw.cmd_set_event(commands, event, kernels);
        });
    }

    /// At this point of `encoder` the GPU sets `event` as soon as its commands reach it, waiting
    /// for nothing before it: for the CPU to see when a submission began to run.
    pub fn started(&self, encoder: &mut wgpu::CommandEncoder, event: vk::Event) {
        self.record(encoder, |raw, commands| unsafe { raw.cmd_set_event(commands, event, vk::PipelineStageFlags::TOP_OF_PIPE) });
    }

    /// `count` places for the GPU's clock (`stamp`), to measure where its time goes.
    // shortcut: never destroyed, like the events.
    pub fn stamps(&self, count: u32) -> vk::QueryPool {
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(count);
        unsafe { self.raw.create_query_pool(&info, None) }.expect("creating a pool of timestamps")
    }

    /// At this point of `encoder` the GPU writes its clock into place `index` of `pool`, once all
    /// before it is done. With `clear`, every place of the pool (`count` of them) is emptied first.
    pub fn stamp(&self, encoder: &mut wgpu::CommandEncoder, pool: vk::QueryPool, index: u32, clear: Option<u32>) {
        self.record(encoder, |raw, commands| unsafe {
            if let Some(count) = clear {
                raw.cmd_reset_query_pool(commands, pool, 0, count);
            }
            raw.cmd_write_timestamp(commands, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, index);
        });
    }

    /// The first `count` places of `pool` in nanoseconds, all of them written by work that is done.
    pub fn stamped(&self, pool: vk::QueryPool, count: u32) -> Vec<u64> {
        let mut ticks = vec![0u64; count as usize];
        unsafe { self.raw.get_query_pool_results(pool, 0, &mut ticks, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.expect("reading timestamps");
        ticks.iter().map(|&t| (t as f64 * self.period) as u64).collect()
    }

    /// `count` places of `pool` from `first` on in nanoseconds, all of them written by work that is done.
    pub fn stamped_from(&self, pool: vk::QueryPool, first: u32, count: u32) -> Vec<u64> {
        let mut ticks = vec![0u64; count as usize];
        unsafe { self.raw.get_query_pool_results(pool, first, &mut ticks, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.expect("reading timestamps");
        ticks.iter().map(|&t| (t as f64 * self.period) as u64).collect()
    }

    /// At this point of `encoder` the `count` places of `pool` from `first` on are emptied, for stamps after it.
    pub fn clear_stamps(&self, encoder: &mut wgpu::CommandEncoder, pool: vk::QueryPool, first: u32, count: u32) {
        self.record(encoder, |raw, commands| unsafe { raw.cmd_reset_query_pool(commands, pool, first, count) });
    }

    /// `stamps`, with room in RAM for its `count` places, which `copy_stamps` fills on the GPU and
    /// `stamped_in_ram` reads. Reading a run's 123 places from the driver (`stamped`) took the CPU
    /// some 0.34 ms after each run of Qwen4-35B-A3B, between its logits and its picks.
    pub fn stamps_in_ram(&self, count: u32) -> vk::QueryPool {
        let pool = self.stamps(count);
        let (buffer, at, raw) = self.host_raw(count as u64 * 8, true);
        std::mem::forget(buffer); // never freed, like the pool
        let event = self.event();
        self.rooms.lock().unwrap().push((pool, raw, at as usize, event));
        pool
    }

    /// At this point of `encoder`, once the places before it are written, the first `count` places
    /// of a pool of `stamps_in_ram` copied into its room in RAM, and its event set behind them.
    /// Nothing for another pool.
    pub fn copy_stamps(&self, encoder: &mut wgpu::CommandEncoder, pool: vk::QueryPool, count: u32) {
        let Some(&(_, room, _, event)) = self.rooms.lock().unwrap().iter().find(|r| r.0 == pool) else { return };
        self.record(encoder, |raw, commands| unsafe {
            raw.cmd_copy_query_pool_results(commands, pool, 0, count, room, 0, 8, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT);
        });
        self.signal_cpu(encoder, event);
    }

    /// `stamped` from the room in RAM that `copy_stamps` filled, once its event is set (and the
    /// event reset for the next copy); None for a pool of `stamps`.
    pub fn stamped_in_ram(&self, pool: vk::QueryPool, count: u32) -> Option<Vec<u64>> {
        let (at, event) = self.rooms.lock().unwrap().iter().find(|r| r.0 == pool).map(|r| (r.2 as *const u64, r.3))?;
        self.wait_for_gpu(event);
        // Safety: `count` words of mapped RAM, written by the GPU before the event.
        let at: Vec<u64> = (0..count as usize).map(|i| (unsafe { std::ptr::read_volatile(at.add(i)) } as f64 * self.period) as u64).collect();
        self.reset(event);
        Some(at)
    }

    /// The room in RAM of a pool of `stamps_in_ram`, and the event set once `copy_stamps` has filled it.
    pub fn stamps_room(&self, pool: vk::QueryPool) -> Option<(vk::Buffer, vk::Event)> {
        self.rooms.lock().unwrap().iter().find(|r| r.0 == pool).map(|r| (r.1, r.3))
    }

    /// Records raw Vulkan commands at this point of `encoder`.
    pub(crate) fn record(&self, encoder: &mut wgpu::CommandEncoder, commands: impl FnOnce(&ash::Device, vk::CommandBuffer)) {
        unsafe { encoder.as_hal_mut::<Vulkan, _, _>(|e| commands(&self.raw, e.expect("a Vulkan encoder").raw_handle())) }
    }

    /// Writes weights into a buffer and waits. In pieces, because wgpu keeps a host copy of
    /// every write until the GPU has taken it.
    pub fn load(&self, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
        const PIECE: usize = 64 << 20;
        for (i, part) in data.chunks(PIECE).enumerate() {
            self.queue.write_buffer(buffer, offset + (i * PIECE) as u64, part);
            self.queue.submit([]);
            self.device.poll(wgpu::Maintain::Wait);
        }
    }

    /// A storage buffer holding `data`.
    #[track_caller]
    pub fn weights(&self, data: &[u8]) -> wgpu::Buffer {
        let buffer = self.storage(data.len() as u64);
        self.load(&buffer, 0, data);
        buffer
    }

    /// Compiles one compute kernel. `constants` fill the shader's `override` declarations.
    #[track_caller]
    pub fn kernel(&self, source: &str, constants: &[(&str, f64)]) -> wgpu::ComputePipeline {
        self.kernel_as(source, constants, Gpu::clears())
    }

    /// Whether `kernel` has a kernel's workgroup memory zeroed first. KEYHOLE_CLEAR=0: no kernel's, to measure what it
    /// costs a card.
    pub fn clears() -> bool {
        static CLEAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CLEAR.get_or_init(|| std::env::var_os("KEYHOLE_CLEAR").is_none_or(|v| v != "0"))
    }

    /// `kernel`, and whether the device zeroes a workgroup's memory before its threads start
    /// (`clear`, as wgpu has it unless told otherwise). Without, a kernel must write every word of
    /// it before it reads it: for one that does, the same bits.
    #[track_caller]
    pub fn kernel_as(&self, source: &str, constants: &[(&str, f64)], clear: bool) -> wgpu::ComputePipeline {
        self.kernel_like(source, constants, clear, None)
    }

    /// `kernel_as`, with `like` on the bindings of another kernel, of the same kinds in the same order: that kernel's bind
    /// groups serve this one.
    #[track_caller]
    pub fn kernel_like(&self, source: &str, constants: &[(&str, f64)], clear: bool, like: Option<&wgpu::ComputePipeline>) -> wgpu::ComputePipeline {
        // KEYHOLE_KERNELS_DIR=DIR: each kernel's source into DIR/N.wgsl and a line of its constants and
        // of the place that made it into DIR/list.txt, for `kbench isascan DIR`: the registers each
        // uses and those it puts aside (results/qwen-vram.md, "The VRAM a session takes after the load").
        if let Some(dir) = std::env::var_os("KEYHOLE_KERNELS_DIR") {
            use std::io::Write;
            static N: AtomicUsize = AtomicUsize::new(0);
            let n = N.fetch_add(1, Ordering::SeqCst);
            let dir = std::path::PathBuf::from(dir);
            std::fs::write(dir.join(format!("{n}.wgsl")), source).unwrap();
            let line = constants.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ");
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("list.txt")).unwrap();
            writeln!(f, "{n} {line} @ {}", std::panic::Location::caller()).unwrap();
        }
        let source = if self.unrolled { std::borrow::Cow::Owned(crate::unroll::unroll(source, constants)) } else { std::borrow::Cow::Borrowed(source) };
        let desc = wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source) };
        // A kernel indexes within the sizes the load builds it with, from the model file's settings,
        // so wgpu's bounds checks are left out. The load checks the shapes of the embedding, the
        // experts, the indexer and the head against those settings, not every weight's: a weight
        // shorter than its settings say, in a damaged file, is read past its end, which Vulkan's robust
        // buffer access keeps inside the buffer where the device has it (wgpu asks for it).
        let module = unsafe { self.device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) };
        let constants: HashMap<String, f64> = constants.iter().map(|&(k, v)| (k.to_string(), v)).collect();
        let layout = like.map(|like| self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&like.get_bind_group_layout(0)], push_constant_ranges: &[] }));
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: layout.as_ref(),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, zero_initialize_workgroup_memory: clear },
            cache: None,
        })
    }

    /// Whether this device computes a function's array that a loop indexes as written: TOP10's first
    /// round (qwen4_kernels.rs), whose threads keep their ten largest in two such arrays, on 65,569
    /// logits of 81 values (many ties), against the same ten found on the CPU for each of its
    /// workgroups. An RX 9070 XT's driver (RDNA4) parted places from logits there in the threads
    /// after the first 64, and gave the products of runs of positions, which keep their sums in such
    /// arrays, other numbers (`crate::unroll`). Compiled as written: `new` calls it before it sets
    /// `unrolled`. (SPLIT's statements alone, which that driver also computed wrong inside SPLIT,
    /// came out right in a kernel of their own.)
    fn loops_as_written(&self) -> bool {
        let (source, parts) = crate::qwen4_kernels::top10();
        let (n, k) = (65_569usize, 10usize);
        let logits: Vec<f32> = (0..n as u64).map(|i| ((i * 2_654_435_761 % 4_294_967_291 % 81) as f32 - 40.0) * 0.25).collect();
        let kernel = self.kernel(&source, &[("N", n as f64), ("FIRST", 1.0)]);
        let bytes: Vec<u8> = logits.iter().flat_map(|l| l.to_le_bytes()).collect();
        let (input, part, top) = (self.weights(&bytes), self.storage((parts * 2 * k) as u64 * 4), self.storage(2 * k as u64 * 4));
        let bind = self.bind(&kernel, &[&input, &part, &top]);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            run(&mut pass, &kernel, &bind, (parts as u32, 1));
        }
        let mut got = vec![0f32; parts * 2 * k];
        self.finish(encoder, &part, &self.staging((parts * 2 * k) as u64 * 4), &mut got);
        let size = n.div_ceil(parts);
        (0..parts).all(|g| {
            let mut cpu: Vec<(f32, usize)> = (g * size..((g + 1) * size).min(n)).map(|i| (logits[i], i)).collect();
            cpu.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))); // no NaN or -0.0 among these
            (0..k).all(|j| got[(g * k + j) * 2].to_bits() == cpu[j].0.to_bits() && got[(g * k + j) * 2 + 1].to_bits() == cpu[j].1 as u32)
        })
    }

    /// Binds buffers to a kernel's bindings 0, 1, 2, ... in order.
    pub fn bind(&self, kernel: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        let entries: Vec<_> =
            buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &kernel.get_bind_group_layout(0), entries: &entries })
    }

    /// Submits `encoder` with a copy of `from` into `staging` at its end, waits for the GPU,
    /// and returns what arrived.
    pub fn finish(&self, mut encoder: wgpu::CommandEncoder, from: &wgpu::Buffer, staging: &wgpu::Buffer, out: &mut [f32]) {
        encoder.copy_buffer_to_buffer(from, 0, staging, 0, out.len() as u64 * 4);
        self.queue.submit([encoder.finish()]);
        self.read(&[staging], |_, back| {
            for (o, b) in out.iter_mut().zip(back.chunks_exact(4)) {
                *o = f32::from_le_bytes(b.try_into().unwrap());
            }
        });
    }

    /// Waits until the GPU has filled the `staging` buffers (copied into by work already
    /// submitted), then hands each one's bytes to `take`, with its index.
    pub fn read(&self, staging: &[&wgpu::Buffer], take: impl FnMut(usize, &[u8])) {
        let asked = self.read_ask(staging);
        self.read_take(staging, asked, take);
    }

    /// `read`'s first half: asks for the `staging` buffers to be mapped once the GPU has filled
    /// them; any poll of the device from then on maps them (`wait_polling`). Returns how many are
    /// not mapped yet, for `read_take`.
    pub fn read_ask(&self, staging: &[&wgpu::Buffer]) -> Arc<AtomicUsize> {
        let left = Arc::new(AtomicUsize::new(staging.len()));
        for buffer in staging {
            let left = left.clone();
            buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                r.expect("mapping a staging buffer");
                left.fetch_sub(1, Ordering::Release);
            });
        }
        left
    }

    /// `read`'s second half: waits until the buffers `read_ask` asked for are mapped, then hands
    /// each one's bytes to `take`, with its index.
    pub fn read_take(&self, staging: &[&wgpu::Buffer], left: Arc<AtomicUsize>, mut take: impl FnMut(usize, &[u8])) {
        // Spinning: Maintain::Wait would also wait for work submitted after these copies.
        while left.load(Ordering::Acquire) > 0 {
            self.device.poll(wgpu::Maintain::Poll);
        }
        for (i, buffer) in staging.iter().enumerate() {
            take(i, &buffer.slice(..).get_mapped_range());
            buffer.unmap();
        }
    }

    /// Waits, spinning, until the GPU sets `event`, polling the device meanwhile: the first poll
    /// after a submission is done lets go of what wgpu kept of it (on Qwen4-35B-A3B's run of 40
    /// layers in one command buffer, some 0.2 ms of the CPU) and maps what `read_ask` asked for,
    /// which would otherwise wait for the next poll or submission.
    pub fn wait_polling(&self, event: vk::Event) {
        while !self.is_set(event) {
            self.device.poll(wgpu::Maintain::Poll);
        }
        self.wait_for_gpu(event); // as it does once the process is stopping
    }

    /// Makes `count` of wgpu's command encoders at once, each with a command buffer of one command,
    /// and lets them go unsubmitted: wgpu keeps each encoder for the command buffers made after, and
    /// the driver keeps the block of command memory (2 MiB on this PC) it gave each at its first
    /// command buffer (`kbench cmdmem`, `kbench cmdkinds`). So the next `count` encoders that are
    /// alive at once, each holding up to a block's command buffers, find their memory made.
    pub fn make_pools(&self, count: usize) {
        // A compute pass of a dispatch of no workgroups, never submitted.
        let kernel = self.kernel("@group(0) @binding(0) var<storage, read_write> v: array<u32>;\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {\n    v[id.x] = 0u;\n}\n", &[]);
        let small = self.buffer(256, U::STORAGE);
        let bind = self.bind(&kernel, &[&small]);
        let made: Vec<wgpu::CommandBuffer> = (0..count)
            .map(|_| {
                let mut enc = self.device.create_command_encoder(&Default::default());
                run(&mut enc.begin_compute_pass(&Default::default()), &kernel, &bind, (0, 1));
                enc.finish()
            })
            .collect();
        drop(made);
        self.device.poll(wgpu::Maintain::Poll);
    }

    /// `queue.submit`, and with KEYHOLE_VRAM_WATCH the change of VRAM's use it made (`watch`); with KEYHOLE_SUBMITS=1
    /// counted by the place that called it (`submits_said`).
    #[track_caller]
    pub fn submit<I: IntoIterator<Item = wgpu::CommandBuffer>>(&self, commands: I) -> wgpu::SubmissionIndex {
        let at = std::panic::Location::caller();
        if self.watch_mb > 0.0 {
            self.watch(&format!("{at}, before it submits"));
        }
        if let Some(tally) = submits() {
            *tally.lock().unwrap().entry((at.file(), at.line())).or_insert(0) += 1;
        }
        let index = self.queue.submit(commands);
        if self.watch_mb > 0.0 {
            self.watch(&format!("{at}, as it submits"));
        }
        index
    }

    /// With KEYHOLE_VRAM_WATCH=MB, a line when this process's VRAM use (`vram`) has moved by MB or
    /// more since the last line: by how much, at `place`, and the use and budget now.
    pub fn watch(&self, place: &str) {
        if self.watch_mb <= 0.0 {
            return;
        }
        let Some((budget, used)) = self.vram() else { return };
        let mut last = self.watched.lock().unwrap();
        let moved = used as f64 - *last as f64;
        if moved.abs() >= self.watch_mb * 1e6 {
            println!("  VRAM {:+.1} MB at {place}: {:.3} GB used of a budget of {:.3}", moved / 1e6, used as f64 / 1e9, budget as f64 / 1e9);
            *last = used;
        }
    }

    /// Blocks until the GPU has finished everything submitted so far.
    pub fn wait(&self) {
        self.queue.submit([]);
        self.device.poll(wgpu::Maintain::Wait);
    }
}

/// One kernel run inside a compute pass.
pub fn run(pass: &mut wgpu::ComputePass, kernel: &wgpu::ComputePipeline, bind: &wgpu::BindGroup, groups: (u32, u32)) {
    pass.set_pipeline(kernel);
    pass.set_bind_group(0, bind, &[]);
    pass.dispatch_workgroups(groups.0, groups.1, 1);
}

pub fn bytes(v: &[f32]) -> &[u8] {
    // Safety: any f32 is four valid bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// Waits until what this thread wrote into VRAM over the card's link (`Gpu::vram_mapped`) is in
/// VRAM, given the last word it wrote there: drains the core's write-combining buffers onto the
/// link (`wrote_host`), then reads that word back. The link delivers a read after the writes sent
/// before it, so once the word has come back the writes are there; the fence after the read keeps
/// every later store, the event that tells the GPU among them, behind it. It added 0.3 us to a
/// round of `kbench barrace` of 4 rows and 1.4 us to one of a row.
///
/// Safety: `last` is mapped VRAM, readable as a u32.
pub unsafe fn landed(last: *const u8) {
    wrote_host();
    let _ = unsafe { std::ptr::read_volatile(last as *const u32) };
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_mfence()
    };
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

/// Ends this thread's writes into a host buffer that the GPU will copy from (`Gpu::host` with
/// `read` false: memory the CPU does not cache, which a driver gives as write-combined memory).
/// A store there can stay in the core's write-combining buffers after the write returns, and a
/// line that has not reached RAM when the GPU reads is copied as it was before the write: a
/// layer's CPU sum was taken with a few stale values once in some thousands of steps, whether
/// the GPU read 5 or 50 microseconds after its event (results/archive/ornith.md). A store fence drains
/// those buffers. Every thread that wrote calls it, since the buffers are each core's own,
/// before the GPU is told (`Gpu::set` does it for what an event hands over) or a submission
/// that copies from the buffer is made.
pub fn wrote_host() {
    // Safety: SSE is part of x86-64.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

type Submits = std::sync::Mutex<std::collections::HashMap<(&'static str, u32), u64>>;

/// With KEYHOLE_SUBMITS=1, how often each place has called `Gpu::submit`.
fn submits() -> Option<&'static Submits> {
    static TALLY: std::sync::OnceLock<Option<Submits>> = std::sync::OnceLock::new();
    TALLY.get_or_init(|| std::env::var_os("KEYHOLE_SUBMITS").is_some_and(|v| v == "1").then(Default::default)).as_ref()
}

/// With KEYHOLE_SUBMITS=1: prints the submissions since the last call by the place that made them, the most first,
/// after `what`, and starts the count again.
pub fn submits_said(what: &str) {
    let Some(tally) = submits() else { return };
    let mut counts: Vec<((&str, u32), u64)> = std::mem::take(&mut *tally.lock().unwrap()).into_iter().collect();
    counts.sort_by_key(|&(place, n)| (std::cmp::Reverse(n), place));
    let all: u64 = counts.iter().map(|c| c.1).sum();
    let places: Vec<String> = counts.iter().map(|((file, line), n)| format!("{}:{line} {n}", file.rsplit(['/', '\\']).next().unwrap_or(file))).collect();
    println!("submissions {what} (KEYHOLE_SUBMITS): {all}; {}", places.join(", "));
}
