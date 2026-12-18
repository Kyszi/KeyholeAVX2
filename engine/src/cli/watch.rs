//! `engine watch PID [EVERY_MS]`: what process PID puts on this PC and holds of it, for the Keyhole app's panels
//! (app/pc.mjs): a line every EVERY_MS (500 by default, Task Manager's fastest pace) until PID ends or this command's
//! standard input closes (the app that started it has ended). Each line is one JSON object:
//!
//!   gpu    the GPU's load by PID in percent, as Task Manager counts a process's: its busiest engine
//!   cpu    the CPU's load in percent, all programs: its utility, as Task Manager says it
//!   drive  the drives' reads in bytes a second, all programs
//!   ram    PID's working set in bytes, as tasklist says it (the experts the engine locked among it)
//!   vram   PID's dedicated VRAM in bytes, on every card it uses
//!   card   the dedicated VRAM of all programs on the card that holds the most, in bytes
//!
//! `engine watch --users` instead prints one line and ends: every process's dedicated VRAM, summed over the cards, as
//! `{"users":[{"pid":1234,"bytes":5678},...]}` (those that hold none left out), for the app's look at what else holds the
//! GPU before a start (app/checks.mjs). It reads the counter by its English name, as the lines do: a PowerShell
//! `Get-Counter` takes the names of Windows' own language, which a Windows in another one does not know.
//!
//! A figure Windows does not give is null. The figures are Windows' own counters, by their English names, so that a
//! Windows in another language gives them too, read in this process as typeperf reads them; a rate is over the time
//! between two lines. The counters are taken anew at each line, so that a process that opens the GPU after this command
//! started is counted from then on. It runs below normal priority, so that it never takes a core from the engine's
//! threads, and it touches no model and no GPU: it only reads counters.

use keyhole_engine::pdh::Query;
use std::ffi::c_void;
use std::io::{self, Read, Write};
use std::time::{Duration, Instant};

type Handle = *mut c_void;

#[link(name = "kernel32")]
extern "system" {
    fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
    fn WaitForSingleObject(handle: Handle, ms: u32) -> u32;
    fn K32GetProcessMemoryInfo(process: Handle, counters: *mut Memory, size: u32) -> i32;
    fn GetCurrentProcess() -> Handle;
    fn SetPriorityClass(process: Handle, class: u32) -> i32;
    fn CloseHandle(handle: Handle) -> i32;
}
const SYNCHRONIZE: u32 = 0x0010_0000;
const QUERY_LIMITED: u32 = 0x1000; // PROCESS_QUERY_LIMITED_INFORMATION: enough for its memory's counts
const BELOW_NORMAL: u32 = 0x4000; // BELOW_NORMAL_PRIORITY_CLASS
const WAIT_TIMEOUT: u32 = 0x102;

/// PROCESS_MEMORY_COUNTERS.
#[repr(C)]
#[derive(Default)]
struct Memory {
    size: u32,
    faults: u32,
    peak_working_set: usize,
    working_set: usize,
    pools: [usize; 4],
    pagefile: usize,
    peak_pagefile: usize,
}

/// The counters, in the order `Sample::take` reads them.
const COUNTERS: [&str; 5] = [
    "\\GPU Engine(*)\\Utilization Percentage",
    "\\Processor Information(_Total)\\% Processor Utility",
    "\\PhysicalDisk(_Total)\\Disk Read Bytes/sec",
    "\\GPU Process Memory(*)\\Dedicated Usage",
    "\\GPU Adapter Memory(*)\\Dedicated Usage",
];

/// Whether a counter's instance, "pid_1234_luid_0x00000000_0x0000D3A2_phys_0_eng_3_engtype_Copy", is process `pid`'s.
fn of(instance: &str, pid: u32) -> bool {
    pid_of(instance) == Some(pid)
}

/// The process of a counter's instance, "pid_1234_luid_...": 1234.
fn pid_of(instance: &str) -> Option<u32> {
    instance.strip_prefix("pid_").and_then(|rest| rest.split_once('_')).and_then(|(n, _)| n.parse().ok())
}

/// `engine watch --users`' line: each process's dedicated VRAM, from the counter's instances (one a card it uses), summed
/// by process, those that hold none left out, in the order of their numbers.
fn users_line(instances: &[(String, i64)]) -> String {
    let mut by: std::collections::BTreeMap<u32, i64> = Default::default();
    for (name, bytes) in instances {
        if let Some(pid) = pid_of(name) {
            *by.entry(pid).or_default() += bytes;
        }
    }
    let users: Vec<String> = by.into_iter().filter(|&(_, bytes)| bytes > 0).map(|(pid, bytes)| format!("{{\"pid\":{pid},\"bytes\":{bytes}}}")).collect();
    format!("{{\"users\":[{}]}}", users.join(","))
}

/// `engine watch --users` (the module's documentation).
fn users() -> io::Result<()> {
    let query = Query::new(&[COUNTERS[3]]).ok_or_else(|| io::Error::other("Windows' counter of the GPU's memory by process (GPU Process Memory) could not be opened"))?;
    if !query.collect() {
        return Err(io::Error::other("Windows' counter of the GPU's memory by process (GPU Process Memory) could not be read"));
    }
    println!("{}", users_line(&query.read(0)));
    Ok(())
}

/// One line's figures (the module's documentation).
#[derive(Debug, Default, PartialEq)]
struct Sample {
    gpu: Option<f64>,
    cpu: Option<f64>,
    drive: Option<f64>,
    ram: Option<u64>,
    vram: Option<i64>,
    card: Option<i64>,
}

impl Sample {
    /// The figures of process `pid` (its handle `process`) as `query` last collected them.
    fn take(query: &Query, process: Handle, pid: u32) -> Sample {
        let mut memory = Memory { size: std::mem::size_of::<Memory>() as u32, ..Memory::default() };
        let ram = (unsafe { K32GetProcessMemoryInfo(process, &mut memory, memory.size) } != 0).then_some(memory.working_set as u64);
        Sample {
            gpu: query.values(0).into_iter().filter(|(name, _)| of(name, pid)).map(|(_, v)| v).reduce(f64::max),
            cpu: query.values(1).first().map(|v| v.1),
            drive: query.values(2).first().map(|v| v.1),
            ram,
            vram: query.read(3).into_iter().filter(|(name, _)| of(name, pid)).map(|(_, v)| v).reduce(|a, b| a + b), // its part on each card
            card: query.read(4).into_iter().map(|(_, v)| v).max(), // the card that holds the most: the engine's
        }
    }

    fn json(&self) -> String {
        let f = |v: Option<f64>, digits: usize| v.map_or("null".to_string(), |v| format!("{v:.digits$}"));
        let n = |v: Option<i64>| v.map_or("null".to_string(), |v| v.to_string());
        format!(
            "{{\"gpu\":{},\"cpu\":{},\"drive\":{},\"ram\":{},\"vram\":{},\"card\":{}}}",
            f(self.gpu, 1),
            f(self.cpu, 1),
            f(self.drive, 0),
            n(self.ram.map(|v| v as i64)),
            n(self.vram),
            n(self.card)
        )
    }
}

pub fn watch(args: &[String]) -> io::Result<()> {
    if args.get(1).map(String::as_str) == Some("--users") {
        return match args.len() {
            2 => users(),
            _ => Err(io::Error::new(io::ErrorKind::InvalidInput, "engine watch --users takes nothing more")),
        };
    }
    let wrong = |what: &str| io::Error::new(io::ErrorKind::InvalidInput, format!("{what}: engine watch PID [EVERY_MS] | engine watch --users"));
    let pid: u32 = args.get(1).and_then(|a| a.parse().ok()).ok_or_else(|| wrong("PID is a process's number"))?;
    let every = match args.get(2) {
        None => 500,
        Some(a) => a.parse::<u64>().ok().filter(|ms| (100..=60_000).contains(ms)).ok_or_else(|| wrong("EVERY_MS is 100 to 60000"))?,
    };
    unsafe { SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL) };
    let process = unsafe { OpenProcess(SYNCHRONIZE | QUERY_LIMITED, 0, pid) };
    if process.is_null() {
        return Err(io::Error::new(io::ErrorKind::NotFound, format!("no process {pid} to watch")));
    }
    // Its standard input closed, this ends: the app that started it is gone.
    std::thread::spawn(|| {
        let mut bytes = [0u8; 64];
        while matches!(io::stdin().read(&mut bytes), Ok(n) if n > 0) {}
        std::process::exit(0);
    });
    let query = Query::each(&COUNTERS).ok_or_else(|| io::Error::other("Windows' performance counters could not be opened"))?;
    query.collect(); // the rates' first reading: each line's are over the time since the one before
    let mut out = io::stdout().lock();
    let mut next = Instant::now();
    loop {
        // Behind its pace (the PC slept), it goes on from now rather than make up the lines missed.
        next = (next + Duration::from_millis(every)).max(Instant::now());
        let wait = next.saturating_duration_since(Instant::now()).as_millis() as u32;
        if unsafe { WaitForSingleObject(process, wait) } != WAIT_TIMEOUT {
            break; // PID has ended
        }
        if !query.collect() {
            continue;
        }
        if writeln!(out, "{}", Sample::take(&query, process, pid).json()).and_then(|_| out.flush()).is_err() {
            break; // nobody reads the lines any more
        }
    }
    unsafe { CloseHandle(process) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_counters_instance_is_its_process() {
        assert!(of("pid_1234_luid_0x00000000_0x0000D3A2_phys_0_eng_3_engtype_Copy", 1234));
        assert!(of("pid_1234_luid_0x00000000_0x0000D3A2_phys_0", 1234));
        assert!(!of("pid_12345_luid_0x00000000_0x0000D3A2_phys_0", 1234));
        assert!(!of("pid_123_luid_0x00000000_0x0000D3A2_phys_0", 1234));
        assert!(!of("luid_0x00000000_0x0000D3A2_phys_0", 1234));
    }

    #[test]
    fn the_users_are_each_process_s_vram_summed() {
        let instances = [("pid_1234_luid_0x00000000_0x0000D3A2_phys_0", 5_000_000_000), ("pid_1234_luid_0x00000000_0x0000E0F1_phys_0", 678), ("pid_88_luid_0x00000000_0x0000D3A2_phys_0", 0), ("pid_7_luid_0x00000000_0x0000D3A2_phys_0", 300_000_000), ("_Total", 9)].map(|(n, b)| (n.to_string(), b));
        assert_eq!(users_line(&instances), "{\"users\":[{\"pid\":7,\"bytes\":300000000},{\"pid\":1234,\"bytes\":5000000678}]}");
        assert_eq!(users_line(&[]), "{\"users\":[]}");
        assert_eq!(pid_of("pid_42_luid_0x0"), Some(42));
    }

    /// The command on this PC: one JSON line, its processes each with a number and bytes.
    #[test]
    fn the_users_are_read_from_windows_counter() {
        let query = Query::new(&[COUNTERS[3]]).expect("Windows' GPU Process Memory counter");
        assert!(query.collect());
        let line = users_line(&query.read(0));
        let parsed = keyhole_engine::json::Json::parse(&line).unwrap();
        assert!(matches!(parsed.get("users"), Some(keyhole_engine::json::Json::Array(_))), "{line}");
    }

    #[test]
    fn a_line_is_one_json_object_with_null_where_windows_says_nothing() {
        let s = Sample { gpu: Some(87.24), cpu: None, drive: Some(1.5e9), ram: Some(26_000_000_000), vram: Some(15_100_000_000), card: None };
        assert_eq!(s.json(), "{\"gpu\":87.2,\"cpu\":null,\"drive\":1500000000,\"ram\":26000000000,\"vram\":15100000000,\"card\":null}");
    }

    /// This test's own process, through the counters as `watch` reads them: its working set is had on any Windows, and the
    /// CPU's utility where the counter is there; the GPU's figures where the PC has a GPU that Windows counts.
    #[test]
    fn this_process_is_counted() {
        let pid = std::process::id();
        let process = unsafe { OpenProcess(SYNCHRONIZE | QUERY_LIMITED, 0, pid) };
        assert!(!process.is_null());
        let query = Query::each(&COUNTERS).expect("a query");
        assert!(query.collect());
        std::thread::sleep(Duration::from_millis(200));
        assert!(query.collect());
        let s = Sample::take(&query, process, pid);
        assert!(s.ram.is_some_and(|ram| ram > 1_000_000), "{s:?}");
        assert!(s.cpu.is_none_or(|cpu| (0.0..1000.0).contains(&cpu)), "{s:?}");
        assert!(s.drive.is_none_or(|drive| drive >= 0.0), "{s:?}");
        unsafe { CloseHandle(process) };
    }
}
