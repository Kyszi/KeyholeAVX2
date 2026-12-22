//! Experts in RAM, backed by the model file on the SSD.
//!
//! RAM holds a fixed number of experts in one locked allocation. An expert that is not
//! there is read straight from the GGUF, unbuffered, its three matrices in parallel, into
//! the place of the expert that has gone unused the longest. Reads can also be started
//! ahead of need (`prefetch`); `get` then waits only for what it asks for.
//!
//! An expert counts as held from the moment its read starts (`holds`), and which one makes
//! room follows from the calls alone, never from when reads finish: so what RAM holds after
//! a run of calls is the same on every run, which the model's mode that never waits for
//! the SSD relies on.
//!
//! Kept by worth (`keep_by_worth`; results/qwen-keep.md, tiers::Worth), the expert that makes
//! room is not the one unused the longest but the least worthy: every expert has a count of its
//! uses, in which a use counts 1 and fades to half in 400 tokens, and the token of its last
//! use, and its worth is (1 + count)^2 / (1 + tokens since). On recorded routing that reads 14%
//! fewer experts from the SSD. Until it is called the store is what it was, to the bit. Time is
//! counted in tokens, which only the caller knows. What the caller does:
//!
//! - Once, right after the warm-up's loads (`Qwen4::open`, after the loop that `get`s
//!   `recent`): `store.keep_by_worth(400)`. Every count starts at zero there, so the warm-up's
//!   experts leave in the order today's rule gives them, and before any the conversation uses.
//! - `store.token()` once a position, after everything the position asks of the store. A step:
//!   once, after its moves (`trade`: its `get` of experts the token used counts nothing more,
//!   and its read of the one that left VRAM holds that one as if used in the token). A short
//!   run of N positions (`step_inner`): N times, at the same place; an expert counts one use
//!   for the run however many of its positions picked it. A batch's piece: in its last loop,
//!   which touches each position's experts in order, once after each position's `touch`.
//! - A batch's piece must not touch every expert RAM holds at its start (`piece`'s first
//!   loop): that orders RAM for the rule of the one unused the longest, and here a touch is a
//!   use, so it would count one for every expert in RAM. Without the rule it stays.
//! - Nothing else. `ask`, `get` and `touch` count a use of what RAM holds, once a token however
//!   many calls name it (a piece's own calls count each expert it computes at its first
//!   position); `prefetch` holds an expert as if just used, with the count it had, and
//!   `prefetch_counted` with that many uses added to it; `uses` says an expert's count;
//!   `quiet` makes the calls but `touch` count none, and `count_unheld` counts the uses of
//!   experts RAM does not hold (both for Qwen's read rules, qwen4.rs `ReadRule`); `age` makes
//!   experts leave first, the least worthy of them first; a slot `give` empties is filled
//!   before any; `keep` and `restore` keep and put back the counts too. Without the rule
//!   `token` does nothing, so the calls can stay where they are when it is off.
//!
//! An expert that leaves VRAM need not come from the file (`prefetch_from`): the caller can
//! have the GPU copy its bytes, as VRAM holds them, into memory the CPU reads, and the store
//! puts them in place (`copy_some`, or whatever waits for the expert) once the caller's check
//! says they are there (`copies_from`). The expert takes the slot a read ahead would have given
//! it, at the same call, and is held and on its way from then on as a read ahead is: RAM holds
//! the same experts after the same calls, with the same bytes, and the drive reads less.
//!
//! Keep no buffered handle on the model file open while experts are read: measured on this
//! PC, one open handle that has done cached reads slows every unbuffered read of the file
//! from 5.58 to 4.3 GB/s, whether 64 MB or 1.7 GB went through it. Use `read` instead.
//!
//! Small RAM (`open` given a table of levels, `engine check --small-ram`): RAM holds every expert in
//! the 3-bit form (mxfp4.rs), so the same RAM holds 1.3 times as many. The file stays the only
//! source: a matrix read from it lands in its reader thread's own buffer and is converted from
//! there into its slot before the read is reported, so a slot only ever holds the 3-bit form. The
//! model's own load opens its store without it (qwen4/open.rs).
//!
//! What an expert is, the store reads from the file (`open`): the packing of its matrices
//! (IQ4_NL or Q8_0), their sizes (gate and up `ff` rows of the model's width `cols`, down `cols`
//! rows of `ff`), how many experts a layer has and a token uses, and from the architecture how
//! gate and up combine (cpu::Act). Qwen3.8-Flash-Next (qwen4exp): IQ4_NL (its 8-bit file: Q8_0,
//! 5,222,400 bytes an expert for 2,764,800), 2560 and 640, 512 experts of which 10.
//! Qwen4-35B-A3B: Q8_0, 2048 and 512, 256 of which 8. The files name the tensors as llama.cpp
//! does, `blk.N.ffn_{gate,up,down}_exps.weight`, each the layer's experts one after another;
//! the three matrices of an expert take the same bytes (`matrix_bytes`).
//!
//! A file whose experts are ggml's K-quants or IQ4_XS (kquants.rs: gate and up of one packing, down of another, by
//! layer) has experts of more than one size. The store then keeps each layer's packings (`kinds`)
//! and each matrix's bytes (`sizes`), and a slot sets aside room for the largest gate, up and down
//! of any layer (`regions`); everything else is as for the other packings. A file with a packing
//! under 4 bits has layers whose experts differ by half their bytes, so where KEYHOLE_RAM_ROOMS=1
//! asks for it (a PC whose RAM does not hold what VRAM lacks in whole slots) a slot keeps only the
//! pages its own expert takes (`rooms`, `settle`), and RAM of some bytes holds as many experts as
//! fit it whichever they are (`held`). RAM holds them as
//! stored, and no other file's experts (KEYHOLE_MIX). An expert that leaves VRAM comes back from
//! VRAM's copy of it (`prefetch_from`) in its layout there (kquant_kernels::pack_expert), put back
//! as the file has it (`copy_kq`).

// The paths are written out because ssdprobe takes this file in by `#[path]`, which looks for a
// module's files beside it rather than in a folder of its name.
#[path = "store/copy.rs"]
mod copy;
#[path = "store/readers.rs"]
mod readers;
#[path = "store/slots.rs"]
mod slots;
#[cfg(test)]
#[path = "store/tests.rs"]
mod tests;

pub use copy::mix;
use copy::{ns, smaller, Copy, Form, Mix, Read};
use readers::{Page, Readers};
use crate::cpu::Act;
use crate::gguf;
use crate::kquants::Kq;
use crate::mxfp4::{Format, Levels};
use crate::tiers::Worth;
use std::fs::{File, OpenOptions};
use std::io::{self, Write as _};
#[cfg(windows)]
use std::os::windows::fs::{FileExt, OpenOptionsExt};
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::Path;
use std::collections::VecDeque;
use std::time::Instant;

const PAGE: usize = 4096;
#[cfg(windows)]
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
#[cfg(target_os = "linux")]
const FILE_FLAG_NO_BUFFERING: i32 = libc::O_DIRECT; // the Linux unbuffered-read flag, whose value is the architecture's
const NONE: u32 = u32::MAX;

/// The three matrices of an expert, by their place in the tensor names.
pub const PARTS: [&str; 3] = ["gate", "up", "down"];

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn VirtualAlloc(address: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
    fn VirtualFree(address: *mut u8, size: usize, kind: u32) -> i32;
    fn VirtualLock(address: *mut u8, size: usize) -> i32;
    fn VirtualUnlock(address: *mut u8, size: usize) -> i32;
    fn GetCurrentProcess() -> isize;
    fn SetProcessWorkingSetSize(process: isize, min: usize, max: usize) -> i32;
}

// The Linux calls of the same names and signatures as the Win32 ones above, so the store below
// is one text for both systems. The constants and types are libc's, as they differ by architecture.
#[cfg(target_os = "linux")]
#[allow(non_snake_case)]
mod linux_shim {
    use std::collections::HashMap;
    use std::sync::Mutex;
    // munmap needs the length mmap was given; it is kept by address, as several allocations live at once.
    static ALLOC_SIZES: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
    /// With an address (Windows commits pages of a reservation), nothing: the mapping holds its pages from the
    /// first, each backed when it is first written. A reservation alone (0x2000, no commit) is mapped without
    /// counting against the system's memory, as its slots' unused ends are never written.
    pub unsafe fn VirtualAlloc(a: *mut u8, size: usize, k: u32, _p: u32) -> *mut u8 {
        if !a.is_null() { return a; }
        let reserve = if k & 0x1000 == 0 { libc::MAP_NORESERVE } else { 0 };
        let r = libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | reserve, -1, 0) as *mut u8;
        if r as *mut libc::c_void == libc::MAP_FAILED { return std::ptr::null_mut(); }
        ALLOC_SIZES.lock().unwrap().get_or_insert_with(HashMap::new).insert(r as usize, size);
        r
    }
    /// Pages given back inside an allocation (0x4000, Windows' decommit): their memory goes and the mapping stays.
    pub unsafe fn VirtualFree(addr: *mut u8, bytes: usize, k: u32) -> i32 {
        if k == 0x4000 { return if libc::madvise(addr as *mut libc::c_void, bytes, libc::MADV_DONTNEED) == 0 { 1 } else { 0 }; }
        let size = ALLOC_SIZES.lock().unwrap().as_mut().and_then(|m| m.remove(&(addr as usize)));
        match size { None => 1, Some(size) => if libc::munmap(addr as *mut libc::c_void, size) == 0 { 1 } else { 0 } }
    }
    /// A failed lock is a failure, as on Windows: the store then asks again, takes less room, or
    /// goes on unlocked and says so ("(NOT locked)"). Unlocked expert RAM can be paged out under
    /// memory pressure, which is exactly when the engine can least afford it. Said once.
    pub unsafe fn VirtualLock(addr: *mut u8, size: usize) -> i32 {
        if libc::mlock(addr as *const libc::c_void, size) == 0 { return 1; }
        static SAID: std::sync::Once = std::sync::Once::new();
        let err = std::io::Error::last_os_error();
        SAID.call_once(|| eprintln!("the expert RAM could not be locked ({:.1} GB asked for: {err}). Raise RLIMIT_MEMLOCK (ulimit -l, or LimitMEMLOCK in a systemd unit) to lock it.", size as f64 / 1e9));
        0
    }
    pub unsafe fn VirtualUnlock(addr: *mut u8, size: usize) -> i32 { if libc::munlock(addr as *const libc::c_void, size) == 0 { 1 } else { 0 } }
    pub unsafe fn GetCurrentProcess() -> isize { 0 }
    pub unsafe fn SetProcessWorkingSetSize(_p: isize, _min: usize, _max: usize) -> i32 { 1 } // Linux has no working set to raise; RLIMIT_MEMLOCK is the lock's bound
    /// The bytes this process may lock (RLIMIT_MEMLOCK), where the system says. The usual limit is
    /// 8 MiB, far under a store, so `Store::open` does not spend its retries on a lock that cannot be.
    pub fn memlock_limit() -> Option<u64> {
        let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        (unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) } == 0).then_some(limit.rlim_cur)
    }
}
#[cfg(target_os = "linux")]
use linux_shim::*;
/// Windows' `seek_read` on Linux: `read_at`, the same for these callers (the cursor's move is not relied on).
#[cfg(target_os = "linux")]
pub(crate) trait SeekReadExt {
    fn seek_read(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize>;
}
#[cfg(target_os = "linux")]
impl SeekReadExt for std::fs::File {
    fn seek_read(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
        std::os::unix::fs::FileExt::read_at(self, buf, offset)
    }
}

/// A model file opened for unbuffered reads. Linux O_DIRECT needs page-aligned buffers, offsets
/// and lengths; every caller here reads whole aligned pages (store/readers.rs, qwen4/rows.rs), which
/// satisfies it. A filesystem without O_DIRECT refuses the open with EINVAL, and then a buffered
/// handle serves instead, said once; every other error is the caller's, as it was.
pub(crate) fn open_unbuffered(path: &Path) -> io::Result<File> {
    match OpenOptions::new().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(path) {
        Ok(f) => Ok(f),
        #[cfg(target_os = "linux")]
        Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| eprintln!("this filesystem takes no unbuffered reads ({}: {e}), so the model is read buffered.", path.display()));
            OpenOptions::new().read(true).open(path)
        }
        Err(e) => Err(e),
    }
}

/// The store's RAM as its lock and the GPU's driver keep it in place (`Store::holder`): a thread of
/// its own may own it, and it is used only while the store's RAM lives (qwen4/direct.rs waits for
/// that thread before the store goes).
pub struct Holder {
    ram: usize, // the store's first byte
    all: usize, // its bytes
    locked: bool,
}

impl Holder {
    /// The store's first `bytes` of RAM kept in place by the GPU's driver (`Gpu::import`) and the
    /// rest by the store's lock, where the driver kept its first `before`: the lock is let go of,
    /// or taken again, for the bytes between the two. RAM the driver takes as its own it keeps in
    /// place, as a lock does, and counts against the same quota a second time: with both, the
    /// driver refused a piece after some GB of a 24 GB store and a later submission failed. The
    /// working set's least that the lock needed (`open`) keeps that much RAM for the process alone,
    /// so it follows the bytes the lock keeps, or those are held twice too. Returns whether it did as
    /// asked; a store that is not locked has nothing to do. The store's `locked` still says that
    /// the RAM is kept in place: by the lock, or by the driver.
    pub fn holds(&self, before: usize, bytes: usize) -> bool {
        if !self.locked {
            return true;
        }
        let (all, ram) = (self.all, self.ram as *mut u8);
        let (before, bytes) = (before.min(all), bytes.min(all));
        // Only the working set's least moves: its most stays where `open` set it. Lowered with the
        // least, Windows took the process's other pages from it while a read ran beside the
        // driver's taking, and the read lost 6.4% (results/qwen4-35b.md, "The scratch's RAM taken
        // when a read first needs it").
        let set = |locked: usize| unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), locked + (1 << 30), all + (2 << 30)) != 0 };
        // Safety: inside the store's own allocation, which lives while this is used.
        match bytes.cmp(&before) {
            std::cmp::Ordering::Greater => (unsafe { VirtualUnlock(ram.add(before), bytes - before) != 0 }) && set(all - bytes),
            std::cmp::Ordering::Less => set(all - bytes) && unsafe { VirtualLock(ram.add(bytes), before - bytes) != 0 },
            std::cmp::Ordering::Equal => true,
        }
    }
}

pub struct Store {
    readers: Readers,
    small: File, // unbuffered, for `read`
    offsets: [Vec<u64>; 3], // file offset of each layer's gate, up and down tensor
    pub layers: usize,
    pub experts: usize, // per layer
    pub per_token: usize, // experts a token uses in each layer
    pub cols: usize,    // the model's width: inputs of gate and up, outputs of down
    pub ff: usize,      // outputs of gate and up, inputs of down
    pub format: Format, // of the matrices in the file; for a file of K-quants (`kinds`) not used
    /// A file of K-quants: [layer] the packings of gate, up and down; empty for the formats of
    /// mxfp4.rs, which `format` names for every matrix.
    pub kinds: Vec<[Kq; 3]>,
    pub act: Act,       // how gate and up combine
    stored: usize,      // bytes of one matrix in the file (of K-quants: of a gate)
    matrix: usize,      // bytes of one matrix in RAM: as stored, or in the 3-bit form
    sizes: Vec<[usize; 3]>, // of K-quants: [layer] the bytes of an expert's gate, up and down in the file
    /// Bytes a slot sets aside for its gate, up and down: whole pages, with room for where a
    /// stored one starts in its first page; of K-quants as many as the largest of any layer needs.
    regions: [usize; 3],
    /// slot -> the bytes it keeps of its three regions, from each one's first: what its expert takes, none while
    /// it holds no expert. Empty where every slot keeps its regions whole (every file but those of `own_rooms`).
    rooms: Vec<[usize; 3]>,
    levels: Vec<Levels>, // small RAM: [layer * 3 + part], for the 3-bit form; otherwise none
    mix: Option<Mix>,   // KEYHOLE_MIX with `experts`: the experts read from another file
    ram: *mut u8,
    pub slots: usize,   // experts RAM holds
    pub locked: bool,   // whether Windows agreed to keep them from being paged out
    slot_of: Vec<u32>,  // expert -> slot
    owner: Vec<u32>,    // slot -> expert
    used: Vec<u64>,     // slot -> when it was last used
    pending: Vec<u8>,   // slot -> its reads not yet finished
    ahead: Vec<bool>,   // slot -> read ahead and not asked for since
    behind: bool,       // what is asked for now is read behind what is waited for (`prefetch_behind`)
    pinned: Vec<bool>,  // slot -> no other expert may take it (`pin`)
    now: u64,
    worth: Option<Worth>, // `keep_by_worth`: who makes room; None, the one unused the longest
    /// `quiet`: kept by worth, `ask`, `get` and their reads count no use, and hold what they name
    /// as if read ahead; only `touch` and `count_unheld` count.
    quiet: bool,
    /// Experts read ahead, and how many of them `get` asked for while they were still in RAM.
    pub read_ahead: [usize; 2],
    /// Experts `get` asked for that were on their way from the SSD but not there yet.
    pub late: usize,
    /// Reads moved to the front of the line because something waited for them, and reads of
    /// such experts that were already in a thread's hands (or done) and could not be hurried.
    pub hurried: [usize; 2],
    kept: (Vec<u32>, Vec<u64>, u64, Option<Worth>), // `keep`: each slot's expert and last use, `now`, and the rule's numbers
    /// The experts on their way from memory the GPU copied them into (`prefetch_from`), the
    /// first started first; and the caller's check of whether that memory holds them yet.
    copies: VecDeque<Copy>,
    copied: Option<Box<dyn Fn() -> bool>>,
    /// slot -> the GPU may still read its bytes (`gpu_reading`); and how to wait until it has.
    gpu_reads: Vec<bool>,
    gpu_read: Option<Box<dyn Fn()>>,
    gpu_waited: (usize, f64), // writes into a slot the GPU might still read that waited for it, and their seconds
    /// Experts put in RAM from such memory, not read from the file.
    pub from_vram: usize,
    t0: Instant,
    /// Kept only if KEYHOLE_SSD_LOG names a file (ssdprobe/ssdlog.py reads it): numbers only, in
    /// records of eight words after a first word of u64::MAX, the times in ns from `t0`. A
    /// finished read: 0, queued, taken, done, its report taken, when the blocking wait that took
    /// it began or u64::MAX, bytes, and its kind (FRONT, HURRIED, WAITED) with its slot from bit
    /// 8 up. A wait of `wait_for`: 1, began, ended, the slots it waited for, their reads still to
    /// come, and of those the ones it moved to the front. A position's end (`token`): 2, when.
    /// The records go to the file where a position ends and when the store is dropped: a server
    /// is not stopped but killed, and its store is never dropped.
    log: Option<(File, Vec<[u64; 8]>)>,
    /// Bytes of the file that holds the experts, for `loaded`.
    file_bytes: u64,
}

/// Bytes a matrix of `bytes` takes of RAM: whole pages, with room for where it starts in the first as the file has it.
fn room_of(bytes: usize) -> usize {
    (bytes + PAGE - 1).div_ceil(PAGE) * PAGE
}

/// Set by a reader thread whose lock of a read's pages failed (`carry_out`): `Store::settle` then says so once, and
/// the store stops asking for locks.
static LOCK_LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// For the tests: `bytes` of memory that end with their last page, with nothing after it (the page that follows
/// is reserved and never taken; on Linux, not to be read), as a matrix in a slot that keeps only its expert's
/// pages may end (`rooms`). A read past the last byte ends the process. The memory is never given back.
#[cfg(test)]
pub(crate) fn ending_its_page(bytes: usize) -> &'static mut [u8] {
    let pages = bytes.div_ceil(PAGE) * PAGE;
    // Safety: a fresh reservation of the pages and one more, of which the pages are taken.
    unsafe {
        let all = VirtualAlloc(std::ptr::null_mut(), pages + PAGE, 0x2000, 4);
        assert!(!all.is_null() && !VirtualAlloc(all, pages, 0x1000, 4).is_null());
        #[cfg(target_os = "linux")]
        assert_eq!(libc::mprotect(all.add(pages) as *mut libc::c_void, PAGE, libc::PROT_NONE), 0);
        std::slice::from_raw_parts_mut(all.add(pages - bytes), bytes)
    }
}

/// Whether RAM keeps each expert at its own size: asked for (KEYHOLE_RAM_ROOMS=1, `asked`), of a file of K-quants
/// with a packing under 4 bits (one the fixed weights have no product in, kquants::Kq::DENSE) whose layers' experts
/// take `each` bytes, not all the same. Such a file's layers differ by half their bytes (ISTA-DASLab's GSQ-RCO
/// Q3_K: 0.95 to 1.80 MB an expert), and slots of the largest's size take 1.53 times its experts' bytes. It is for a
/// PC whose RAM does not hold in whole slots the experts VRAM lacks, which is the launcher's to know (app/fit.mjs
/// sets the variable there): whole slots are locked once at the load and the GPU can take them as memory of its
/// own (`ram_pieces`), and a slot that keeps only its expert's pages takes and locks them as each expert enters.
/// The files of 4 bits and more keep their slots whole whatever is asked.
fn own_rooms(kinds: &[[Kq; 3]], each: &[usize], asked: bool) -> bool {
    asked && kinds.iter().flatten().any(|kq| !Kq::DENSE.contains(kq)) && each.iter().any(|&bytes| bytes != each[0])
}

/// How many experts RAM of `bytes` holds whichever they are, each at its own size: `experts` of each layer, a
/// layer's taking `each` bytes, the largest counted first. Past every expert of the model (RAM then holds them
/// all), slots of the largest's size `slot`, as a store of whole slots counts them: those hold nothing, and
/// what the model reckons with RAM's count stays as it was.
fn held(each: &[usize], experts: usize, slot: usize, bytes: usize) -> usize {
    let mut sizes = each.to_vec();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let (mut left, mut count) = (bytes, 0);
    for size in sizes {
        let fit = (left / size).min(experts);
        (left, count) = (left - fit * size, count + fit);
        if fit < experts {
            return count;
        }
    }
    count + left / slot
}

/// The refusal of a model whose expert matrix `name` is of ggml type `typ`, which the store does not compute.
fn other_experts(path: &Path, name: &str, typ: u32, why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("{}: {name} is {}: {why}", path.display(), gguf::type_name(typ)))
}

impl Store {
    /// Opens a GGUF of qwen4exp (any of its files if it is split) and sets aside `ram_bytes` of
    /// RAM for experts: as stored, or with `small` (a table of levels from `python lab/qwen4_lossy.py
    /// table`) in the 3-bit form.
    pub fn open(path: &Path, ram_bytes: usize, small: Option<&Path>) -> io::Result<Store> {
        let g = crate::sources::read_model(path)?; // a split's file that holds only the n-gram table may be missing, with --ple
        // What the file holds of its experts is checked here, before any RAM is taken: a file that falls short is an error
        // that names it and what it lacks.
        let bad = |what: String| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {what}: it is not a complete Qwen4-35B-A3B or Qwen3.8-Flash-Next file", path.display()));
        let int = |suffix: &str| g.ints.iter().find(|(key, _)| key.ends_with(suffix)).map(|(_, &n)| n as usize).ok_or_else(|| bad(format!("the model file has no {} setting", &suffix[1..])));
        let (layers, used, width) = (int(".block_count")?, int(".expert_used_count")?, int(".embedding_length")?);
        // A qwen4exp file that holds its head (Qwen4-35B-A3B's, docs/qwen4-35b.md) counts its drafting block among
        // its blocks: not a layer of the model.
        let drafting = g.ints.get("qwen4exp.nextn_predict_layers").map_or(0, |&n| n as usize);
        let layers = layers.checked_sub(drafting).filter(|&l| l > 0).ok_or_else(|| bad(format!("{layers} blocks, of which {drafting} drafting layers")))?;
        let tensor = |l: usize, part: &str, what: &str| {
            let name = format!("blk.{l}.ffn_{part}_exps.{what}");
            g.tensors.get(&name).ok_or_else(|| bad(format!("the model file has no tensor {name}")))
        };
        // Layer 0's gate says what every expert matrix is; the others must agree. Of K-quants, each
        // layer's gate and up are of one packing and its down of its own.
        let first = tensor(0, "gate", "weight")?;
        let kinds: Vec<[Kq; 3]> = match Kq::of(first.typ) {
            None => vec![],
            Some(_) => (0..layers).flat_map(|l| PARTS.map(|part| (l, part))).map(|(l, part)| {
                let t = tensor(l, part, "weight")?;
                Kq::of(t.typ).ok_or_else(|| other_experts(path, &format!("blk.{l}.ffn_{part}_exps.weight"), t.typ, "layer 0's gate is a K-quant, an IQ packing or Q2_0, and the engine reads every expert matrix in one of them then"))
            }).collect::<io::Result<Vec<Kq>>>()?.chunks_exact(3).map(|k| [k[0], k[1], k[2]]).collect(),
        };
        let format = match kinds.is_empty() {
            true => Format::of(first.typ).ok_or_else(|| other_experts(path, "blk.0.ffn_gate_exps.weight", first.typ, "the engine computes experts in Q8_0, IQ4_NL, Q2_0, the K-quants Q2_K to Q6_K and the IQ packings IQ1_S to IQ4_XS"))?,
            false => Format::Iq4nl, // not used: `kinds` says what each matrix is
        };
        if small.is_some() && (format == Format::Q8 || !kinds.is_empty()) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "--small-ram keeps 4-bit experts in 3 bits; this file's experts are Q8_0 or K-quants"));
        }
        let [cols, ff, experts] = first.dims[..] else { return Err(bad(format!("blk.0.ffn_gate_exps.weight is {:?}, where the experts' tensors are a width by a hidden size by the experts", first.dims))) };
        let (cols, ff, experts) = (cols as usize, ff as usize, experts as usize);
        let block = if kinds.is_empty() { 32 } else { 256 };
        if !(cols == width && cols % block == 0 && ff % block == 0 && used <= experts) {
            return Err(bad(format!("the experts' gate is {:?}, the model {width} wide, {used} experts a token", first.dims)));
        }
        if let Some(l) = kinds.iter().position(|k| k[0] != k[1]) {
            return Err(bad(format!("layer {l}'s experts' gate is {} and its up {}, where the engine reads both in one packing", kinds[l][0].name(), kinds[l][1].name())));
        }
        let mut offsets = [vec![], vec![], vec![]];
        for (p, part) in PARTS.iter().enumerate() {
            let dims = if *part == "down" { [ff, cols, experts] } else { [cols, ff, experts] };
            for l in 0..layers {
                let t = tensor(l, part, "weight")?;
                if !((t.typ == first.typ || !kinds.is_empty()) && t.dims == dims.map(|d| d as u64) && t.file == first.file) {
                    return Err(bad(format!("blk.{l}.ffn_{part}_exps.weight is {} {:?} in {}, where layer 0's gate is {} {:?} in {}", gguf::type_name(t.typ), t.dims, t.file.display(), gguf::type_name(first.typ), first.dims, first.file.display())));
                }
                offsets[p].push(t.offset);
            }
        }
        let act = match g.strings.get("general.architecture").map(String::as_str) {
            Some("qwen4exp") => Act::Silu,
            other => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: {}", path.display(), crate::server::not_served(other)))),
        };
        // The table: u32 layers, then per layer and matrix (gate, up, down) the level of each of the 16 codes, f32.
        let levels: Vec<Levels> = match small {
            None => vec![],
            Some(table) => {
                let bytes = std::fs::read(table)?;
                let floats = gguf::f32s(&bytes[4.min(bytes.len())..]);
                let count = bytes.get(..4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
                if !(count == Some(layers) && floats.len() == layers * 3 * 16) {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{} is not a table of levels for this model (python lab/qwen4_lossy.py table)", table.display())));
                }
                floats.chunks_exact(16).map(Levels::new).collect()
            }
        };
        // ff rows of cols, or cols rows of ff: the same bytes. Of K-quants each layer's own.
        let sizes: Vec<[usize; 3]> = kinds.iter().map(|k| [ff * k[0].row_bytes(cols), ff * k[1].row_bytes(cols), cols * k[2].row_bytes(ff)]).collect();
        let stored = sizes.first().map_or_else(|| ff * format.row_bytes(cols), |s| s[0]);
        let (matrix, region) = match levels.is_empty() {
            true => (stored, room_of(stored)),
            false => (ff * format.row3_bytes(cols), (ff * format.row3_bytes(cols)).div_ceil(PAGE) * PAGE), // written here, from the first byte
        };
        let regions = match kinds.is_empty() {
            true => [region; 3],
            false => [0, 1, 2].map(|part| sizes.iter().map(|s| room_of(s[part])).max().unwrap_or(0)),
        };
        let slot_bytes = regions.iter().sum::<usize>();
        // A file with a packing under 4 bits whose layers' experts differ in size: RAM keeps each expert at its own
        // size (`own_rooms`), and holds as many as fit it whichever they are (`held`).
        let each: Vec<usize> = sizes.iter().map(|s| s.iter().map(|&bytes| room_of(bytes)).sum()).collect();
        let own = own_rooms(&kinds, &each, std::env::var("KEYHOLE_RAM_ROOMS").as_deref() == Ok("1"));
        let holds = |bytes: usize| if own { held(&each, experts, slot_bytes, bytes) } else { bytes / slot_bytes };
        // The room: `ram_bytes`, locked. Locking needs the working set raised first, and Windows refuses while the
        // memory is not there. That was seen in 2 of 6 loads of a release check and in 3 of 36 real
        // sessions (results/qwen-check.md): right after another engine ended, its room is not free yet for some
        // seconds; or the PC holds a little less than was asked for. An unlocked store is paged, and its experts
        // then cost 74 to 79 us where a locked one's cost 44. So the lock is asked for again for up to 10 s; then
        // less room is taken, a GB at a time (`smaller`); only if nothing can be locked does the store go on with
        // all of its room unlocked, as it always did (the cache still works, it can just be paged out).
        let room = |bytes: usize| -> io::Result<(*mut u8, usize, usize)> {
            let slots = holds(bytes);
            if slots <= used {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{:.2} GB of RAM for experts hold {slots}, and a token uses {used} a layer: --ram-gb takes more", bytes as f64 / 1e9)));
            }
            // Each expert at its own size: the bytes asked for, which is what the experts will take at most.
            let size = if own { bytes / PAGE * PAGE } else { slots * slot_bytes };
            // Safety: a fresh, page-aligned, zeroed allocation that this Store owns until it is dropped or `release`d below.
            let ram = unsafe { VirtualAlloc(std::ptr::null_mut(), size, 0x3000, 4) }; // commit + reserve, read/write
            if ram.is_null() { Err(io::Error::last_os_error()) } else { Ok((ram, slots, size)) }
        };
        let lock = |ram: *mut u8, size: usize| unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), size + (1 << 30), size + (2 << 30)) != 0 && VirtualLock(ram, size) != 0 };
        let release = |ram: *mut u8| unsafe { VirtualFree(ram, 0, 0x8000) }; // MEM_RELEASE: the whole allocation
        let (mut ram, mut slots, mut size) = room(ram_bytes)?;
        // On Linux the lock's bound is known first (RLIMIT_MEMLOCK, 8 MiB unless raised): where even
        // the least room `smaller` would take is past it, no retry can lock anything, so none is made
        // and the store goes on unlocked, said in the load's line. Where the bound allows less room,
        // the asking and shrinking below run as on Windows.
        #[cfg(target_os = "linux")]
        let worth_asking = match memlock_limit() {
            Some(limit) if limit < (ram_bytes / 4 * 3) as u64 => {
                eprintln!("the expert RAM is not locked: RLIMIT_MEMLOCK allows {:.1} GB and the store asked for {:.1} GB. Raise it (ulimit -l, or LimitMEMLOCK in a systemd unit) to lock it.", limit as f64 / 1e9, ram_bytes as f64 / 1e9);
                false
            }
            _ => true,
        };
        #[cfg(not(target_os = "linux"))]
        let worth_asking = true;
        let asked = Instant::now();
        let mut locked = worth_asking && lock(ram, size);
        while worth_asking && !locked && asked.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(500));
            locked = lock(ram, size);
        }
        // Less room only while it still holds two layers' experts, which a model's load needs (qwen4/open.rs, a batch's
        // layer and the next one's read ahead): below that the load would be refused for room it had, unlocked. A store
        // asked for little (some GB of Flash-Next's, as on a PC whose VRAM holds every expert) goes on unlocked instead.
        let mut bytes = ram_bytes;
        let enough = |less: &usize| holds(*less) >= 2 * experts;
        while let (true, false, Some(less)) = (worth_asking, locked, smaller(ram_bytes, bytes).filter(enough)) {
            release(ram);
            bytes = less;
            (ram, slots, size) = room(bytes)?;
            locked = lock(ram, size);
        }
        if !locked && bytes != ram_bytes {
            release(ram);
            (ram, slots, _) = room(ram_bytes)?;
        } else if locked && (bytes != ram_bytes || asked.elapsed().as_secs_f64() > 1.0) {
            // Said only when the load was not the usual one: counts and seconds, as everything this engine prints.
            println!("  RAM: {:.1} GB locked of the {:.1} asked for, after {:.1} s of asking: the PC had no more free at first", size as f64 / 1e9, ram_bytes as f64 / 1e9, asked.elapsed().as_secs_f64());
        }
        // Each expert at its own size: what was taken and locked above was the trial of that much RAM, as for any
        // store. It goes back, and the store takes the addresses of its slots alone (Windows: reserved, nothing
        // committed); a slot's pages are taken as an expert enters it (`settle`), and locked, where the trial was,
        // by the thread that reads it (`carry_out`) or before its copy from VRAM (`copy_kq`).
        if own {
            release(ram);
            // Safety: a fresh reservation that this Store owns until it is dropped.
            ram = unsafe { VirtualAlloc(std::ptr::null_mut(), slots * slot_bytes, 0x2000, 4) };
            if ram.is_null() {
                return Err(io::Error::last_os_error());
            }
        }
        let mix = match mix() {
            Some((other, _, true)) if kinds.is_empty() => Some(Mix::open(&other, format, layers, experts, cols, ff)?),
            Some((_, _, true)) => panic!("KEYHOLE_MIX reads IQ4_NL experts from another file; this file's are K-quants"),
            _ => None,
        };
        let t0 = Instant::now();
        let file_bytes = std::fs::metadata(&first.file)?.len();
        Ok(Store {
            readers: Readers::new(&first.file, mix.as_ref().map(|m| m.path.as_path()), format, t0)?,
            small: open_unbuffered(&first.file)?,
            offsets,
            layers,
            experts,
            per_token: used,
            cols,
            ff,
            format,
            kinds,
            act,
            stored,
            matrix,
            sizes,
            regions,
            rooms: if own { vec![[0; 3]; slots] } else { vec![] },
            levels,
            mix,
            ram,
            slots,
            locked,
            slot_of: vec![NONE; layers * experts],
            owner: vec![NONE; slots],
            used: vec![0; slots],
            pending: vec![0; slots],
            ahead: vec![false; slots],
            behind: false,
            pinned: vec![false; slots],
            now: 0,
            worth: None,
            quiet: false,
            read_ahead: [0; 2],
            late: 0,
            hurried: [0; 2],
            kept: (vec![], vec![], 0, None),
            copies: VecDeque::new(),
            copied: None,
            gpu_reads: vec![false; slots],
            gpu_read: None,
            gpu_waited: (0, 0.0),
            from_vram: 0,
            t0,
            log: match std::env::var_os("KEYHOLE_SSD_LOG") {
                None => None,
                Some(path) => {
                    let mut file = File::create(path)?;
                    file.write_all(&u64::MAX.to_le_bytes())?;
                    Some((file, vec![]))
                }
            },
            file_bytes,
        })
    }

    /// Says what the drive gave the load, once the load's reads are done: the GB its matrices took of the file that
    /// holds the experts, and the rate while at least one read was in a thread's hands (`Drive`). Numbers only, in
    /// every load's output; the app's look at this PC (chat/checks.mjs) reads them, as a file that has come to read
    /// slowly as it aged makes the engine slow (results/qwen-read.md, "The file written anew").
    pub fn loaded(&self) {
        let drive = self.readers.drive.lock().unwrap();
        let (gb, busy) = (drive.bytes as f64 / 1e9, drive.busy as f64 / 1e9);
        let rate = if busy > 0.0 { gb / busy } else { 0.0 };
        println!("  the drive: {gb:.2} GB read from the model's file of {:.2} GB in {busy:.2} s of reading: {rate:.2} GB/s", self.file_bytes as f64 / 1e9);
    }

    /// Bytes an expert takes in VRAM: three matrices, the bytes they take in the file. Of K-quants
    /// the largest expert of any layer's as VRAM lays it out (kquant_kernels::Layout), which a slot
    /// of VRAM holds: the file's bytes too, but for a matrix in Q3_K or IQ3_S, which takes 112 bytes
    /// a block there for the file's 110.
    pub fn expert_bytes(&self) -> usize {
        match self.kinds.is_empty() {
            true => 3 * self.stored,
            false => self.kinds.iter().map(|&kinds| crate::kquant_kernels::Layout::new(self.cols, self.ff, kinds).bytes()).max().unwrap_or(0),
        }
    }

    /// Bytes of one matrix in the file, in RAM and in VRAM (split). Of K-quants, which differ by
    /// matrix and layer, a gate's: `layer_bytes` gives each.
    pub fn matrix_bytes(&self) -> usize {
        self.stored
    }

    /// Bytes of matrix `part` (0 gate, 1 up, 2 down) of an expert of layer `l` in the file.
    pub fn layer_bytes(&self, l: usize, part: usize) -> usize {
        self.sizes.get(l).map_or(self.stored, |s| s[part])
    }

    /// The RAM that holds the experts, in pieces of whole slots of at most `most` bytes, in
    /// order: where each starts and its bytes, for the GPU to take as memory of its own
    /// (`Gpu::import`), so that a kernel reads an expert from its slot itself. Each piece starts
    /// on a page. None where RAM does not hold the experts as the file has them in blocks of
    /// whole words: IQ4_NL's, in pairs of blocks, and the K-quants' (whose layers' packings decide
    /// which of them a kernel lays out, qwen4/direct.rs); not the 3-bit form, Q8_0, or experts from
    /// another file.
    pub fn ram_pieces(&self, most: usize) -> Option<Vec<(*mut u8, usize)>> {
        // Not where a slot keeps only its expert's pages (`rooms`): the driver takes whole pieces of RAM.
        let plain = self.rooms.is_empty() && !self.small() && self.mix.is_none() && (!self.kinds.is_empty() || (self.format == Format::Iq4nl && self.matrix % 36 == 0));
        let per = most / self.slot_bytes();
        if !plain || per == 0 {
            return None;
        }
        // Safety: every piece is inside the allocation, `slots` slots of `slot_bytes` from its start.
        Some((0..self.slots).step_by(per).map(|first| (unsafe { self.ram.add(first * self.slot_bytes()) }, (self.slots - first).min(per) * self.slot_bytes())).collect())
    }

    /// What moves the store's lock off RAM the GPU's driver takes (`Holder::holds`), for the
    /// thread that has the driver take it (qwen4/direct.rs).
    pub fn holder(&self) -> Holder {
        Holder { ram: self.ram as usize, all: self.slots * self.slot_bytes(), locked: self.locked }
    }

    /// Bytes a slot takes in RAM: its three matrices' regions.
    pub fn slot_bytes(&self) -> usize {
        self.regions.iter().sum::<usize>()
    }

    /// Where matrix `part` of `id`, which RAM holds, starts: bytes from the first byte of the store's RAM.
    pub fn ram_at(&self, id: u32, part: usize) -> usize {
        self.matrix(id, part).as_ptr() as usize - self.ram as usize
    }

    /// Where in RAM matrix `part` of slot `slot` starts its region.
    fn region_at(&self, slot: usize, part: usize) -> usize {
        slot * self.regions.iter().sum::<usize>() + self.regions[..part].iter().sum::<usize>()
    }

    /// Whether RAM holds experts in the 3-bit form (small RAM).
    pub fn small(&self) -> bool {
        !self.levels.is_empty()
    }

    /// The levels of matrix `part` of `id` in the 3-bit form; None if RAM holds experts as stored.
    pub fn levels(&self, id: u32, part: usize) -> Option<&Levels> {
        self.levels.get(id as usize / self.experts * 3 + part)
    }

    /// Bytes of one row of matrix `part` (0 gate, 1 up, 2 down) as RAM holds it.
    pub fn row_bytes(&self, part: usize) -> usize {
        self.matrix / if part == 2 { self.cols } else { self.ff }
    }

    fn offset(&self, id: u32, part: usize) -> u64 {
        let l = id as usize / self.experts;
        self.offsets[part][l] + (id as usize % self.experts * self.layer_bytes(l, part)) as u64
    }

    /// The read of matrix `part` of `id` from the file, to `to`, for slot `slot`.
    fn read_of(&self, id: u32, part: usize, to: usize, slot: u32, form: Form) -> Read {
        let (at, stored) = (self.offset(id, part), self.layer_bytes(id as usize / self.experts, part));
        let skew = (at % PAGE as u64) as usize;
        let other = self.mix.as_ref().filter(|m| m.take[id as usize]).map(|m| {
            let at = m.offsets[part][id as usize / self.experts] + (id as usize % self.experts * m.stored) as u64;
            let skew = (at % PAGE as u64) as usize;
            (at - skew as u64, (skew + m.stored).div_ceil(PAGE) * PAGE, skew, skew + m.stored)
        });
        Read { offset: at - skew as u64, len: (skew + stored).div_ceil(PAGE) * PAGE, skew, need: skew + stored, to, slot, form, queued: ns(self.t0), kind: 0, other, hold: !self.rooms.is_empty() && self.locked }
    }

    /// `out.len()` bytes of the model file that holds the experts at `offset`, read unbuffered
    /// (see the top of this file).
    pub fn read(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let skew = (offset % PAGE as u64) as usize;
        let mut pages: Vec<Page> = (0..(skew + out.len()).div_ceil(PAGE)).map(|_| Page([0; PAGE])).collect();
        // Safety: the pages are one allocation of plain bytes, aligned as unbuffered reads need.
        let bytes = unsafe { std::slice::from_raw_parts_mut(pages.as_mut_ptr() as *mut u8, pages.len() * PAGE) };
        let n = self.small.seek_read(bytes, offset - skew as u64)?;
        if n < skew + out.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("{n} bytes at {offset}")));
        }
        out.copy_from_slice(&bytes[skew..][..out.len()]);
        Ok(())
    }

    /// One matrix (0 gate, 1 up, 2 down) of an expert that `get` has put in RAM, packed as in
    /// the file, or with small RAM in the 3-bit form (`levels`).
    pub fn matrix(&self, id: u32, part: usize) -> &[u8] {
        let slot = self.slot_of[id as usize];
        assert!(slot != NONE && self.pending[slot as usize] == 0, "expert {id} is not in RAM");
        let skew = if self.small() { 0 } else { (self.offset(id, part) % PAGE as u64) as usize };
        let len = if self.kinds.is_empty() { self.matrix } else { self.layer_bytes(id as usize / self.experts, part) };
        // Safety: inside the allocation, filled by `get`, and not written again before the next `get` (&mut self).
        unsafe { std::slice::from_raw_parts(self.ram.add(self.region_at(slot as usize, part) + skew), len) }
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        // A copy on its way is dropped: its check may ask a GPU that is gone, and no reader writes for it.
        for c in std::mem::take(&mut self.copies) {
            self.pending[c.slot as usize] = 0;
        }
        // The reader threads may still be writing into the cache.
        self.readers.hold(false);
        while self.pending.iter().any(|&p| p > 0) {
            let _ = self.finish(true);
        }
        if self.hurried != [0; 2] {
            eprintln!("reads waited for: {} moved to the front of the line, {} already taken by a thread", self.hurried[0], self.hurried[1]);
        }
        if self.gpu_waited.0 > 0 {
            eprintln!("writes into slots the GPU might still read: {} waited for it, {:.1} ms in all", self.gpu_waited.0, 1e3 * self.gpu_waited.1);
        }
        if self.read_ahead[0] > 0 {
            eprintln!("read ahead: {} experts, {} of them asked for while still in RAM", self.read_ahead[0], self.read_ahead[1]);
        }
        if self.from_vram > 0 {
            eprintln!("put in RAM from VRAM's copies, not read: {} experts", self.from_vram);
        }
        self.log_out();
        unsafe { VirtualFree(self.ram, 0, 0x8000) }; // release
    }
}
