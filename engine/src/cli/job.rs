//! `engine job`: the Keyhole app's tools run their programs in Windows jobs (app/tools/job.mjs), so that what a
//! command leaves running in the background (a web server, a browser and its helpers) ends with the app, where it
//! ran on before, and a command killed takes all it started with it. The engine itself is in none of them: its stop
//! is the app's (app/engine/serve.mjs).
//!
//!   engine job keep NAME
//!       Makes the job NAME and holds it until its standard input ends, which is when the host that started it
//!       ends; then Windows ends every process in the job.
//!
//!   engine job run NAME PROGRAM [ARGS...]
//!       Runs PROGRAM, with this process's standard streams, folder and environment, in the job NAME (if it is
//!       there) and in a job of its own, and exits with its status. Killed, it takes PROGRAM and all it started
//!       with it (its own job ends them); ended by itself, it leaves what PROGRAM left running to the job NAME.
//!
//! A job here lets no process break away from it: Git's bash (its MSYS runtime) starts its programs breaking away
//! from any job that lets them, and they were not in the job.

use std::ffi::c_void;
use std::io;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::process::Command;

type Handle = *mut c_void;

const KILL_ON_JOB_CLOSE: u32 = 0x2000; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
const EXTENDED_LIMITS: i32 = 9; // JobObjectExtendedLimitInformation
const JOB_ACCESS: u32 = 0x0001 | 0x0010; // JOB_OBJECT_ASSIGN_PROCESS | JOB_OBJECT_SET_ATTRIBUTES
const CREATE_SUSPENDED: u32 = 0x4;
const SNAP_THREADS: u32 = 0x4; // TH32CS_SNAPTHREAD
const THREAD_SUSPEND_RESUME: u32 = 0x2;

/// JOBOBJECT_EXTENDED_LIMIT_INFORMATION, of which only the basic part's flags are set.
#[repr(C)]
#[derive(Default)]
struct Limits {
    per_process_user_time: i64,
    per_job_user_time: i64,
    flags: u32,
    minimum_working_set: usize,
    maximum_working_set: usize,
    active_processes: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
    io: [u64; 6],
    process_memory: usize,
    job_memory: usize,
    peak_process_memory: usize,
    peak_job_memory: usize,
}

/// THREADENTRY32.
#[repr(C)]
#[derive(Default)]
struct ThreadEntry {
    size: u32,
    usage: u32,
    thread: u32,
    owner: u32,
    base_priority: i32,
    delta_priority: i32,
    flags: u32,
}

#[link(name = "kernel32")]
extern "system" {
    fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> Handle;
    fn OpenJobObjectW(access: u32, inherit: i32, name: *const u16) -> Handle;
    fn SetInformationJobObject(job: Handle, class: i32, info: *const c_void, length: u32) -> i32;
    fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
    fn CreateToolhelp32Snapshot(flags: u32, process: u32) -> Handle;
    fn Thread32First(snapshot: Handle, entry: *mut ThreadEntry) -> i32;
    fn Thread32Next(snapshot: Handle, entry: *mut ThreadEntry) -> i32;
    fn OpenThread(access: u32, inherit: i32, thread: u32) -> Handle;
    fn ResumeThread(thread: Handle) -> u32;
    fn CloseHandle(handle: Handle) -> i32;
}

fn wide(name: &str) -> Vec<u16> {
    name.encode_utf16().chain([0]).collect()
}

fn checked(ok: bool) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// A job's limits: `flags`, KILL_ON_JOB_CLOSE or none.
fn limit(job: Handle, flags: u32) -> io::Result<()> {
    let limits = Limits { flags, ..Default::default() };
    checked(unsafe { SetInformationJobObject(job, EXTENDED_LIMITS, &limits as *const Limits as *const c_void, std::mem::size_of::<Limits>() as u32) } != 0)
}

/// A new job, named or not, whose processes end when its last handle is closed.
fn make(name: Option<&str>) -> io::Result<Handle> {
    let name = name.map(wide);
    let job = unsafe { CreateJobObjectW(std::ptr::null(), name.as_ref().map_or(std::ptr::null(), |n| n.as_ptr())) };
    checked(!job.is_null())?;
    limit(job, KILL_ON_JOB_CLOSE).inspect_err(|_| unsafe {
        CloseHandle(job);
    })?;
    Ok(job)
}

/// Resumes the threads of the process `pid`, made suspended: its one thread.
fn resume(pid: u32) -> io::Result<()> {
    let snapshot = unsafe { CreateToolhelp32Snapshot(SNAP_THREADS, 0) };
    checked(snapshot as isize != -1)?;
    let mut entry = ThreadEntry { size: std::mem::size_of::<ThreadEntry>() as u32, ..Default::default() };
    let (mut more, mut resumed) = (unsafe { Thread32First(snapshot, &mut entry) } != 0, false);
    while more {
        if entry.owner == pid {
            let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, entry.thread) };
            if !thread.is_null() {
                resumed |= unsafe { ResumeThread(thread) } != u32::MAX;
                unsafe { CloseHandle(thread) };
            }
        }
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    unsafe { CloseHandle(snapshot) };
    checked(resumed)
}

/// Puts `child` in a job of this process's own (`make`, one for all its children): this process holds the job's handle
/// to its end, however it ends (killed too), and Windows then ends `child` with it. `engine tune`'s parts (cli/tune.rs),
/// which hold the GPU and locked RAM until they finish. Where Windows refuses, `child` runs as before.
pub fn tie(child: &std::process::Child) {
    static JOB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let job = *JOB.get_or_init(|| make(None).map_or(0, |job| job as usize)) as Handle;
    if !job.is_null() {
        unsafe { AssignProcessToJobObject(job, child.as_raw_handle() as Handle) };
    }
}

/// `engine job keep NAME` and `engine job run NAME PROGRAM ARGS...` (the module's documentation).
pub fn job(args: &[String]) -> io::Result<()> {
    match (args.get(1).map(String::as_str), args.get(2)) {
        (Some("keep"), Some(name)) if args.len() == 3 => {
            let job = make(Some(name))?;
            io::copy(&mut io::stdin(), &mut io::sink())?; // until the host's end closes it
            unsafe { CloseHandle(job) }; // the last handle: Windows ends what is in the job
            Ok(())
        }
        (Some("run"), Some(name)) if args.len() >= 4 => {
            let host = unsafe { OpenJobObjectW(JOB_ACCESS, 0, wide(name).as_ptr()) }; // none without its keeper
            let own = make(None)?;
            let mut child = Command::new(&args[3]).args(&args[4..]).creation_flags(CREATE_SUSPENDED).spawn()?;
            let process = child.as_raw_handle() as Handle;
            // Into the host's job first, then its own, which so becomes one of the host's: the program is in both
            // before it runs, and so is all it starts. One that cannot be placed (a Windows that does not nest
            // jobs) still runs, as it did before the jobs.
            let _ = (host.is_null() || unsafe { AssignProcessToJobObject(host, process) } != 0) && unsafe { AssignProcessToJobObject(own, process) } != 0;
            if let Err(e) = resume(child.id()) {
                let _ = child.kill();
                return Err(e);
            }
            let status = child.wait()?;
            // Ended by itself: what it left running stays, in the host's job. Killed, this process's handle to its
            // own job closes with the limit still set, and Windows ends the program with all it started.
            let _ = limit(own, 0);
            unsafe {
                CloseHandle(own);
                if !host.is_null() {
                    CloseHandle(host);
                }
            }
            std::process::exit(status.code().unwrap_or(1));
        }
        _ => {
            eprintln!("usage: engine job keep NAME | engine job run NAME PROGRAM [ARGS...]   (cli/job.rs)");
            std::process::exit(2);
        }
    }
}
