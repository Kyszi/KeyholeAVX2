//! Takes VRAM in steps beside a running engine and gives it back: another program that asks for
//! GPU memory while the engine writes, under control (results/qwen-vram.md).
//!
//! ```text
//! vramtake [--step-mb 128] [--every 2] [--max-gb 8] [--wait 8] [--after 15] [--seconds 150]
//!          [--log ENGINE_LOG] [--halve] [--longest 0.5] [--stop FILE]
//! ```
//!
//! For `wait` seconds it takes nothing; then every `every` seconds it makes one more buffer of
//! `step-mb` MiB in VRAM and writes every byte of it, up to `max-gb` GB. Each second it clears a
//! few bytes of every buffer it holds, as a program that draws uses its memory, and prints a line:
//! what it holds; what Windows' counters say of the card and of the engine's process and its own
//! (dedicated and shared GPU memory); what the driver says to it (VK_EXT_memory_budget); and the
//! engine's last line of KEYHOLE_BUDGET from its log (the engine's budget, use and speed). It
//! gives everything back when FILE exists; with `--halve` when the engine's last two lines are at
//! half the speed of those before the first step, a token since the first step took more than
//! `longest` seconds, or no line has come for 3 s (Windows resets a GPU engine that does not
//! answer for 2 s); or at `seconds`;
//! then it goes on printing for `after` seconds and ends. GB are 1e9 bytes, as the engine's lines
//! have them. Whatever ends it, what it holds goes back to the card with the process.

#[cfg(windows)]
use keyhole_engine::gpu::Gpu;
#[cfg(windows)]
use std::io::{Read, Seek, SeekFrom};
#[cfg(windows)]
use std::time::{Duration, Instant};

/// Windows' performance counters (pdh.dll), as far as reading a few of them needs.
#[cfg(windows)]
mod pdh {
    #[repr(C)]
    struct Value {
        status: u32,
        large: i64,
    }
    #[repr(C)]
    struct Item {
        name: *const u16,
        value: Value,
    }
    #[link(name = "pdh", kind = "raw-dylib")]
    extern "system" {
        fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut isize) -> u32;
        fn PdhAddEnglishCounterW(query: isize, path: *const u16, user: usize, counter: *mut isize) -> u32;
        fn PdhCollectQueryData(query: isize) -> u32;
        fn PdhGetFormattedCounterArrayW(counter: isize, format: u32, size: *mut u32, count: *mut u32, items: *mut Item) -> u32;
    }
    const LARGE: u32 = 0x400;
    const MORE_DATA: u32 = 0x800007D2;

    pub struct Query {
        query: isize,
        counters: Vec<isize>,
    }

    impl Query {
        pub fn new(paths: &[&str]) -> Query {
            let mut query = 0;
            assert_eq!(unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query) }, 0, "PdhOpenQueryW");
            let counters = paths
                .iter()
                .map(|path| {
                    let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
                    let mut counter = 0;
                    let e = unsafe { PdhAddEnglishCounterW(query, wide.as_ptr(), 0, &mut counter) };
                    assert_eq!(e, 0, "PdhAddEnglishCounterW {path}: {e:#x}");
                    counter
                })
                .collect();
            Query { query, counters }
        }

        pub fn collect(&self) {
            unsafe { PdhCollectQueryData(self.query) };
        }

        /// Every instance of the `i`th counter as last collected, by name.
        pub fn read(&self, i: usize) -> Vec<(String, i64)> {
            let (mut size, mut count) = (0u32, 0u32);
            if unsafe { PdhGetFormattedCounterArrayW(self.counters[i], LARGE, &mut size, &mut count, std::ptr::null_mut()) } != MORE_DATA {
                return vec![];
            }
            let mut buffer = vec![0u64; (size as usize).div_ceil(8)]; // the items, then their names
            if unsafe { PdhGetFormattedCounterArrayW(self.counters[i], LARGE, &mut size, &mut count, buffer.as_mut_ptr() as *mut Item) } != 0 {
                return vec![];
            }
            let items = unsafe { std::slice::from_raw_parts(buffer.as_ptr() as *const Item, count as usize) };
            let name = |at: *const u16| unsafe { String::from_utf16_lossy(std::slice::from_raw_parts(at, (0..).take_while(|&k| *at.add(k) != 0).count())) };
            items.iter().filter(|item| item.value.status <= 1).map(|item| (name(item.name), item.value.large)).collect()
        }
    }
}

/// What the engine's log says: its last line of KEYHOLE_BUDGET, and the speeds of its lines.
#[derive(Default)]
#[cfg(windows)]
struct Engine {
    read: u64,          // bytes of the log read so far
    partial: String,    // a line not yet ended
    pid: Option<u32>,   // the engine's process, as its lines give it
    last: String,       // its last line, from its pid on
    speeds: Vec<(f64, f64)>, // each line's tok/s, with the second of this program it came in
    longest: f64,       // the longest token of all its lines
    longs: Vec<(f64, f64)>, // each line's longest token, with the second it came in
}

#[cfg(windows)]
impl Engine {
    fn read(&mut self, path: &str, t: f64) {
        let Ok(mut file) = std::fs::File::open(path) else { return };
        let mut fresh = vec![];
        if file.seek(SeekFrom::Start(self.read)).is_err() || file.read_to_end(&mut fresh).is_err() {
            return;
        }
        self.read += fresh.len() as u64;
        self.partial.push_str(&String::from_utf8_lossy(&fresh));
        while let Some(end) = self.partial.find('\n') {
            let line: String = self.partial.drain(..=end).collect();
            let Some(rest) = line.trim().strip_prefix("budget at ") else { continue };
            let Some(from) = rest.find("pid ") else { continue };
            self.pid = number(&rest[from + 4..]).map(|p| p as u32);
            self.last = rest[from..].to_string();
            if let Some(speed) = rest.find(" tok/s").and_then(|at| rest[..at].rsplit([' ', ',']).next()).and_then(|n| n.parse::<f64>().ok()) {
                self.speeds.push((t, speed));
            }
            if let Some(longest) = rest.find("the longest ").and_then(|at| number(&rest[at + 12..])) {
                self.longest = self.longest.max(longest);
                self.longs.push((t, longest));
            }
        }
    }

    /// The mean speed of the lines that came before `t`, but the first (which may hold a prompt's end).
    fn before(&self, t: f64) -> Option<f64> {
        let speeds: Vec<f64> = self.speeds.iter().filter(|&&(at, _)| at < t).skip(1).map(|&(_, s)| s).collect();
        (!speeds.is_empty()).then(|| speeds.iter().sum::<f64>() / speeds.len() as f64)
    }
}

/// The number a string starts with.
#[cfg(windows)]
fn number(s: &str) -> Option<f64> {
    let end = s.find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-')).unwrap_or(s.len());
    s[..end].parse().ok()
}

/// A buffer of VRAM, or None if the card has no room for it (an error wgpu would otherwise panic on).
#[cfg(windows)]
fn make(gpu: &Gpu, bytes: u64) -> Option<wgpu::Buffer> {
    gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    pollster::block_on(gpu.device.pop_error_scope()).is_none().then_some(buffer)
}

#[cfg(windows)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, default: f64| flag(name).map_or(default, |v| v.parse().unwrap_or_else(|_| panic!("{name} takes a number")));
    let (step, every, max, wait) = ((num("--step-mb", 128.0) * 1048576.0) as u64, num("--every", 2.0), num("--max-gb", 8.0) * 1e9, num("--wait", 8.0));
    let (after, seconds, halve, longest) = (num("--after", 15.0), num("--seconds", 150.0), args.iter().any(|a| a == "--halve"), num("--longest", 0.5));
    let (log, stop) = (flag("--log"), flag("--stop"));
    let gb = |b: f64| b / 1e9;
    let gpu = Gpu::new().expect("a Vulkan device");
    println!(
        "vramtake: {}, its largest device-local heap {:.3} GB; steps of {:.3} GB every {every} s from {wait} s on, up to {:.3} GB{}",
        gpu.name,
        gb(gpu.vram_size() as f64),
        gb(step as f64),
        gb(max),
        if halve { ", given back once the engine writes at half its speed" } else { "" }
    );
    let counters = pdh::Query::new(&[
        "\\GPU Adapter Memory(*)\\Dedicated Usage",
        "\\GPU Adapter Memory(*)\\Shared Usage",
        "\\GPU Process Memory(*)\\Dedicated Usage",
        "\\GPU Process Memory(*)\\Shared Usage",
    ]);
    let pattern = vec![0xA5u8; step as usize];
    let (me, t0) = (std::process::id(), Instant::now());
    let (mut held, mut engine) = (Vec::<wgpu::Buffer>::new(), Engine::default());
    let (mut next_step, mut next_line, mut first_step, mut released, mut refused) = (wait, 0.0, None::<f64>, None::<f64>, false);
    loop {
        let t = t0.elapsed().as_secs_f64();
        if let Some(path) = &log {
            engine.read(path, t);
        }
        if released.is_none() {
            let base = first_step.and_then(|f| engine.before(f));
            let late = engine.speeds.last().map_or(false, |&(at, _)| first_step.is_some() && t - at > 3.0);
            let slow = engine.speeds.iter().rev().take(2).filter(|&&(at, s)| first_step.is_some_and(|f| at > f) && base.is_some_and(|b| s < b / 2.0)).count() == 2;
            let worst = engine.longs.iter().filter(|&&(at, _)| first_step.is_some_and(|f| at > f)).map(|&(_, l)| l).fold(0.0, f64::max);
            let stalled = worst > longest;
            let why = if stop.as_ref().is_some_and(|f| std::path::Path::new(f).exists()) {
                Some("the stop file is there".to_string())
            } else if t >= seconds {
                Some("its time is up".to_string())
            } else if halve && (slow || late || stalled) {
                Some(match (late, stalled) {
                    (true, _) => format!("no line has come from the engine for {:.1} s", t - engine.speeds.last().unwrap().0),
                    (_, true) => format!("a token of the engine took {worst:.3} s, more than {longest} s"),
                    _ => format!("the engine's last two lines are under half of its {:.1} tok/s before the first step", base.unwrap()),
                })
            } else {
                None
            };
            if let Some(why) = why {
                let bytes = held.len() as u64 * step;
                held.drain(..).for_each(|b| b.destroy());
                gpu.device.poll(wgpu::Maintain::Wait);
                released = Some(t);
                println!("t {t:.1} s: gives back the {:.3} GB it held, as {why}", gb(bytes as f64));
            }
        }
        if released.is_some_and(|r| t >= r + after) {
            break;
        }
        if released.is_none() && !refused && t >= next_step && (held.len() as u64 + 1) * step <= max as u64 {
            match make(&gpu, step) {
                Some(buffer) => {
                    gpu.queue.write_buffer(&buffer, 0, &pattern);
                    gpu.device.poll(wgpu::Maintain::Wait);
                    held.push(buffer);
                    first_step.get_or_insert(t);
                }
                None => {
                    refused = true;
                    println!("t {t:.1} s: the card refused a buffer beyond {:.3} GB; holding that", gb((held.len() as u64 * step) as f64));
                }
            }
            next_step += every;
        }
        if t >= next_line {
            if !held.is_empty() {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                held.iter().for_each(|b| enc.clear_buffer(b, 0, Some(4096)));
                gpu.queue.submit([enc.finish()]);
                gpu.device.poll(wgpu::Maintain::Wait);
            }
            counters.collect();
            let [card, card_shared, dedicated, shared] = [0, 1, 2, 3].map(|i| counters.read(i));
            let (name, card_now) = card.iter().max_by_key(|(_, v)| *v).cloned().unwrap_or_default();
            let card_shared = card_shared.iter().find(|(n, _)| *n == name).map_or(0, |(_, v)| *v);
            let of = |pid: Option<u32>, set: &[(String, i64)]| pid.map_or(0, |pid| set.iter().filter(|(n, _)| n.starts_with(&format!("pid_{pid}_"))).map(|(_, v)| v).sum::<i64>());
            let mine = gpu.heaps().map_or(String::new(), |[b, u, r]| format!(", the driver to it: budget {:.3}, used {:.3}, in RAM {:.3}", gb(b as f64), gb(u as f64), gb(r as f64)));
            println!(
                "t {t:.1} s: holds {:.3} GB | card {:.3} GB dedicated, {:.3} shared | engine {:.3} dedicated, {:.3} shared | this {:.3} dedicated, {:.3} shared{mine} | engine: {}",
                gb((held.len() as u64 * step) as f64),
                gb(card_now as f64),
                gb(card_shared as f64),
                gb(of(engine.pid, &dedicated) as f64),
                gb(of(engine.pid, &shared) as f64),
                gb(of(Some(me), &dedicated) as f64),
                gb(of(Some(me), &shared) as f64),
                if engine.last.is_empty() { "no line yet" } else { &engine.last }
            );
            next_line += 1.0;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    println!("vramtake: done at {:.1} s; the engine's longest token over the run took {:.3} s", t0.elapsed().as_secs_f64(), engine.longest);
}

/// Windows' performance counters are the point of this program, so off Windows there is nothing to run.
#[cfg(not(windows))]
fn main() {
    eprintln!("vramtake is Windows only: it reads Windows' GPU performance counters.");
    std::process::exit(2);
}
