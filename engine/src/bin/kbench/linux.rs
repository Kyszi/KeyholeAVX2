//! The Linux calls of the same names and signatures as the Win32 ones cpu.rs and kq.rs take from
//! kernel32, so that those files are one text for both systems, as store.rs does for the engine.
//! Only the benchmarks that run on Linux (main.rs) reach them; there the RAM they allocate is the
//! CPU benchmarks', which none of those five runs, so these are here for the modules to build.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::sync::Mutex;

// munmap needs the length mmap was given; it is kept by address, as several allocations may live at once.
static ALLOC_SIZES: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// Anonymous RAM, zeroed, as VirtualAlloc's committed pages are; null if the system refuses.
pub unsafe fn VirtualAlloc(_a: *mut u8, size: usize, _k: u32, _p: u32) -> *mut u8 {
    let r = libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) as *mut u8;
    if r as *mut libc::c_void == libc::MAP_FAILED {
        return std::ptr::null_mut();
    }
    ALLOC_SIZES.lock().unwrap().get_or_insert_with(HashMap::new).insert(r as usize, size);
    r
}

/// The whole allocation back, whatever size is given (the callers give 0, as MEM_RELEASE wants).
pub unsafe fn VirtualFree(addr: *mut u8, _size: usize, _k: u32) -> i32 {
    let size = ALLOC_SIZES.lock().unwrap().as_mut().and_then(|m| m.remove(&(addr as usize)));
    match size {
        None => 1,
        Some(size) => (libc::munmap(addr as *mut libc::c_void, size) == 0) as i32,
    }
}

/// A failed lock is a failure, as on Windows: the benchmark goes on with the RAM unlocked and its
/// line says so ("NOT locked"). Why it failed is said once here.
pub unsafe fn VirtualLock(addr: *mut u8, size: usize) -> i32 {
    if libc::mlock(addr as *const libc::c_void, size) == 0 {
        return 1;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    let err = std::io::Error::last_os_error();
    SAID.call_once(|| eprintln!("the benchmark's RAM could not be locked ({:.1} GB asked for: {err}); it runs unlocked. Raise RLIMIT_MEMLOCK (ulimit -l) to lock it.", size as f64 / 1e9));
    0
}

pub unsafe fn GetCurrentProcess() -> isize {
    0
}

pub unsafe fn GetCurrentThread() -> isize {
    0
}

/// Linux has no working set to raise; RLIMIT_MEMLOCK is the lock's bound.
pub unsafe fn SetProcessWorkingSetSize(_p: isize, _min: usize, _max: usize) -> i32 {
    1
}

/// This thread held to the processors of `mask`, by Linux's own numbering of them.
pub unsafe fn SetThreadAffinityMask(_thread: isize, mask: usize) -> usize {
    let mut set: libc::cpu_set_t = std::mem::zeroed();
    for lp in (0..usize::BITS as usize).filter(|lp| mask >> lp & 1 != 0) {
        libc::CPU_SET(lp, &mut set);
    }
    (libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0) as usize
}
