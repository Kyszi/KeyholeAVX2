//! The CPU's share of a layer: the experts that are in RAM, in the form RAM holds them (as stored,
//! or with small RAM in the 3-bit form, store.rs): what an expert is (its packing, its sizes, how
//! gate and up combine) the store reads from the file.

use crate::mxfp4::{half, Format, Levels};
use crate::store::Store;
use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

const ROWS: usize = 32; // rows of gate and up per task: small, so that the threads finish together
// Hardware threads left to the rest of the machine. A thread that the system takes away in
// the middle of a task holds up the whole call: with 15 of 16 busy, the slowest 1% of calls
// took 1.8 times the median; with 12, no call took more than 1.3 times.
const FREE: usize = 4;

/// How an expert's gate and up combine into the input of its down matrix.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
    /// qwen4exp: silu(gate) * up (llama.cpp's build_moe_ffn with LLM_FFN_SILU and no clamp).
    Silu,
}

impl Act {
    fn of(self, gate: f32, up: f32) -> f32 {
        match self {
            Act::Silu => gate / (1.0 + (-gate).exp()) * up,
        }
    }
}

/// One Q8_0 row as stored (34-byte blocks: an fp16 scale, then 32 int8) -> its weights.
pub fn q8_row(row: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(row.len() / 34 * 32);
    for block in row.chunks_exact(34) {
        let scale = half(u16::from_le_bytes([block[0], block[1]]));
        out.extend(block[2..].iter().map(|&q| q as i8 as f32 * scale));
    }
    out
}

/// One Q4_0 row as stored (18-byte blocks: an fp16 scale d, then 16 bytes of 4-bit codes in
/// IQ4_NL's order) -> its weights, (code - 8) * d (ggml-quants.c, dequantize_row_q4_0).
pub fn q4_row(row: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(row.len() / 18 * 32);
    for block in row.chunks_exact(18) {
        let scale = half(u16::from_le_bytes([block[0], block[1]]));
        out.extend((0..32).map(|i| ((if i < 16 { block[2 + i] & 15 } else { block[i - 14] >> 4 }) as f32 - 8.0) * scale));
    }
    out
}

/// One IQ4_NL row as stored (Q4_0's blocks, its codes' levels ggml's kvalues_iq4nl) -> its
/// weights, d * level (ggml-quants.c, dequantize_row_iq4_nl): exact, an 11-bit d times a level of
/// at most 7 bits. The n-gram table of unsloth's files of Qwen4-35B-A3B (docs/quants.md).
pub fn iq4nl_row(row: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(row.len() / 18 * 32);
    for block in row.chunks_exact(18) {
        let d = half(u16::from_le_bytes([block[0], block[1]]));
        out.extend((0..32).map(|i| d * crate::mxfp4::IQ4NL[(if i < 16 { block[2 + i] & 15 } else { block[i - 14] >> 4 }) as usize] as f32));
    }
    out
}

/// One Q5_1 row as stored (24-byte blocks: an fp16 d and m, 4 bytes of the codes' fifth bits,
/// then Q4_0's 16 bytes of nibbles; weight j's fifth bit is bit j) -> its weights, code * d + m
/// (ggml-quants.c, dequantize_row_q5_1): the product exact, so one rounding as ggml's. The n-gram
/// table of unsloth's 5-bit file of Qwen4-35B-A3B (docs/quants.md).
pub fn q5_1_row(row: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(row.len() / 24 * 32);
    for block in row.chunks_exact(24) {
        let (d, m) = (half(u16::from_le_bytes([block[0], block[1]])), half(u16::from_le_bytes([block[2], block[3]])));
        let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
        out.extend((0..32).map(|i| {
            let four = if i < 16 { block[8 + i] & 15 } else { block[i - 8] >> 4 };
            (four as u32 | ((qh >> i) & 1) << 4) as f32 * d + m
        }));
    }
    out
}

/// a . b, summed in 16 lanes so the compiler can vectorize it.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (a16, b16) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = a16.remainder().iter().zip(b16.remainder()).map(|(a, b)| a * b).sum();
    for (a, b) in a16.zip(b16) {
        for i in 0..16 {
            acc[i] += a[i] * b[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

// The thread pool: workers that live as long as the program, and one call at a time.
static CALL: Mutex<()> = Mutex::new(());
static JOB: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut()); // the call's &&(dyn Fn(usize) + Sync)
static TASKS: AtomicUsize = AtomicUsize::new(0);
static LEFT: AtomicUsize = AtomicUsize::new(0); // tasks of the call not yet taken
static DONE: AtomicUsize = AtomicUsize::new(0); // tasks of the call finished
static WORKERS: OnceLock<Vec<(Thread, &'static AtomicBool)>> = OnceLock::new(); // each with whether it sleeps, or is about to

/// Workers that look for the next call before they sleep, and for how long. The calls of a
/// token being written are 0.3 to 0.6 ms apart (the GPU's part of a layer), so those workers
/// are at work the moment the next one comes; they sleep through a token's output, a prompt's
/// piece and an idle engine. The other workers sleep as soon as they find nothing to take.
///
/// Measured on qwen4exp's code reply, never waiting, the same work in every run. With every
/// worker asleep between calls, waking the eleven took the caller 21 us of each call and the
/// last was back 30 us into it: a call cost 32 us beside its experts' bytes, the experts 8.55
/// ms of a token. With three that look, 23 us and 8.2 ms: three threads take 43 GB/s of the
/// bus's 63 from the first microsecond. With all eleven looking, 20 us and 8.1 ms, no better,
/// and everything the caller does alone ran slower beside them (encoding a token's layers 4.3
/// ms for 3.7, the wait for a read 1.4 ms for 1.1): the token as a whole was slower than with
/// none. Three cost it 0.1 ms of encoding, which it does while the GPU computes.
const LOOKERS: usize = 3;
const LOOK: Duration = Duration::from_millis(1);

/// The pool's shape. KEYHOLE_POOL_PIN=1: a worker for each core but one, worker i held to logical
/// processor 2(i + 1), a core's first thread (Windows numbers a core's two threads one after the
/// other), the first core left to the caller, and every worker looking for a call between calls.
/// On a Ryzen 9 5900X that took a call 14 to 16 us for 39 to 44 and wrote 163.05 tok/s for 153.65
/// (results/rx9070xt-host.md). Else, as before, the hardware threads but FREE and the caller's,
/// LOOKERS of them looking. Where each task runs, not what it computes: the same bits. Off by
/// default: on the RX 7900 GRE's PC (a Ryzen 7 7800X3D, 7 workers for 11) it wrote no faster
/// (218.57 tok/s for 219.16), and it is not measured on a CPU without two threads a core.
struct Shape {
    workers: usize,
    lookers: usize,
    pin: bool,
}

fn shape(threads: usize) -> Shape {
    let pin = std::env::var_os("KEYHOLE_POOL_PIN").is_some_and(|v| v == "1");
    let workers = if pin { (threads / 2).saturating_sub(1) } else { threads.saturating_sub(1 + FREE) };
    Shape { workers, lookers: if pin { workers } else { LOOKERS }, pin }
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
}

/// Holds this thread to one logical processor, where the platform takes it. The numbering is
/// the platform's own, so the pinned shape is measured on Windows only and stays off by default.
fn pin_to(lp: usize) {
    #[cfg(windows)]
    // Safety: this thread's own handle and a mask of one of the machine's processors.
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), 1 << lp);
    }
    #[cfg(target_os = "linux")]
    // Safety: a zeroed cpu_set_t with one processor set, passed with its own size for this thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(lp, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// A worker: runs the calls' tasks; between calls it sleeps until `run` wakes it, a looker
/// only once it has found nothing for LOOK.
fn worker(looks: bool, asleep: &'static AtomicBool) {
    loop {
        take();
        let since = Instant::now();
        while looks && LEFT.load(Relaxed) == 0 && since.elapsed() < LOOK {
            spin_loop();
        }
        if LEFT.load(Relaxed) > 0 {
            continue; // a call came meanwhile
        }
        // `run` sets LEFT and then reads this flag; this thread sets the flag and then reads
        // LEFT: one of the two sees the other, so a call never leaves a worker asleep.
        asleep.store(true, SeqCst);
        if LEFT.load(SeqCst) == 0 {
            thread::park(); // until `run` unparks it; a wake-up that came early makes this return at once
        }
        asleep.store(false, SeqCst);
    }
}

/// Runs tasks of the current call until none are left to take.
fn take() {
    // A task taken keeps the call open (DONE stays short of TASKS), so JOB and TASKS hold still meanwhile.
    while let Ok(left) = LEFT.fetch_update(Acquire, Relaxed, |n| n.checked_sub(1)) {
        let job = unsafe { *(JOB.load(Relaxed) as *const &(dyn Fn(usize) + Sync)) };
        let task = TASKS.load(Relaxed) - left;
        // A task that panics would leave the other threads using the caller's stack after it unwinds.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(task))).is_err() {
            std::process::abort();
        }
        DONE.fetch_add(1, Release);
    }
}

/// f(0), ..., f(tasks - 1) over the workers and the calling thread, taken in that order.
pub(crate) fn run(tasks: usize, f: &(dyn Fn(usize) + Sync)) {
    run_then(tasks, f, &|| {})
}

/// `run`, and `taken()` on the calling thread once every task is taken: what is left of the call
/// is then the tasks under way, a task's time at most.
pub(crate) fn run_then(tasks: usize, f: &(dyn Fn(usize) + Sync), taken: &dyn Fn()) {
    if tasks == 0 {
        taken();
        return;
    }
    let threads = thread::available_parallelism().map_or(1, |n| n.get());
    let workers = WORKERS.get_or_init(|| {
        let s = shape(threads);
        let one = |i: usize| {
            let asleep: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false))); // as long as the program, like its worker
            let (looks, pin) = (i < s.lookers, s.pin.then_some(2 * (i + 1) % threads));
            let body = move || {
                if let Some(lp) = pin.filter(|&lp| lp < usize::BITS as usize) {
                    pin_to(lp);
                }
                worker(looks, asleep)
            };
            (thread::spawn(body).thread().clone(), asleep)
        };
        (0..s.workers).map(one).collect()
    });
    let _one = CALL.lock().unwrap();
    JOB.store(&f as *const _ as *mut (), Relaxed);
    TASKS.store(tasks, Relaxed);
    DONE.store(0, Relaxed);
    LEFT.store(tasks, SeqCst);
    for (w, _) in workers.iter().filter(|(_, asleep)| asleep.load(SeqCst)) {
        w.unpark();
    }
    take();
    // A panic here, as in a task (`take`), would leave the workers running tasks through the
    // caller's `f` after its frame is gone.
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(taken)).is_err() {
        std::process::abort();
    }
    while DONE.load(Acquire) < tasks {
        spin_loop();
    }
}

/// y = W x for rows of a matrix as RAM holds it: as stored, or the 3-bit form with these levels.
fn gemv(format: Format, levels: Option<&Levels>, w: &[u8], x: &[f32], y: &mut [f32]) {
    match levels {
        None => format.gemv(w, x, y),
        Some(l) => format.gemv3(l, w, x, y),
    }
}

/// `gemv` for several vectors, each result the same to the bit as `gemv`'s.
fn gemv_many(format: Format, levels: Option<&Levels>, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    match levels {
        None => format.gemv_many(w, xs, ys),
        Some(l) => format.gemv3_many(l, w, xs, ys),
    }
}

/// Buffers for the experts of one layer.
pub struct Work {
    act: Vec<Vec<f32>>,
    pub out: Vec<Vec<f32>>, // [expert of the last call]: its output; there may be more than it had experts
}

impl Work {
    /// Room for four experts at first; a call for more makes more (`room`).
    pub fn new(cols: usize) -> Work {
        let four = || vec![vec![0f32; cols]; 4];
        Work { act: four(), out: four() }
    }
}

/// Makes `v` hold at least `count` vectors of at least `len` floats each.
fn room(v: &mut Vec<Vec<f32>>, count: usize, len: usize) {
    v.resize_with(v.len().max(count), Vec::new);
    v.iter_mut().for_each(|v| v.resize(v.len().max(len), 0.0));
}

/// Rows of down per task: as many bytes as ROWS rows of gate (ROWS when they are square).
fn down_rows(store: &Store) -> usize {
    (ROWS * store.row_bytes(0) / store.row_bytes(2)).max(1)
}

/// Runs the experts `ids` (all in RAM) on hidden state x: work.out[i] = down(act(gate x, up x)) for ids[i].
///
/// One call is one list of tasks: first gate and up of ROWS rows of an expert with their
/// activations, then down of `down_rows` rows, which waits until its expert's activations are all there.
pub fn experts(store: &Store, ids: &[u32], x: &[f32], work: &mut Work) {
    let (n, ff, format, kind) = (store.cols, store.ff, store.format, store.act);
    assert_eq!(x.len(), n, "the experts' input is not as wide as the model");
    room(&mut work.act, ids.len(), ff);
    room(&mut work.out, ids.len(), n);
    if !store.kinds.is_empty() {
        // K-quants: each expert on x alone, by `experts_many`.
        let mut many = Many::default();
        experts_many(store, &ids.iter().map(|&id| (id, vec![0])).collect::<Vec<_>>(), x, &mut many);
        work.out.iter_mut().zip(many.out.chunks_exact(n)).for_each(|(out, one)| out[..n].copy_from_slice(one));
        return;
    }
    let (row, rows_out) = ([0, 1, 2].map(|part| store.row_bytes(part)), down_rows(store));
    let (chunks_in, chunks_out) = (ff.div_ceil(ROWS), n.div_ceil(rows_out));
    let matrix: Vec<[&[u8]; 3]> = ids.iter().map(|&id| [0, 1, 2].map(|part| store.matrix(id, part))).collect();
    let levels: Vec<[Option<&Levels>; 3]> = ids.iter().map(|&id| [0, 1, 2].map(|part| store.levels(id, part))).collect();
    // The threads write disjoint rows of these, so they go as addresses.
    let act: Vec<usize> = work.act.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let out: Vec<usize> = work.out.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let ready: Vec<AtomicUsize> = ids.iter().map(|_| AtomicUsize::new(0)).collect(); // chunks of each expert's activations done
    let first = ids.len() * chunks_in;
    run(first + ids.len() * chunks_out, &|task| {
        if task < first {
            let (e, c) = (task / chunks_in, task % chunks_in);
            let rows = c * ROWS..(c * ROWS + ROWS).min(ff);
            let w = |part: usize| &matrix[e][part][rows.start * row[part]..rows.end * row[part]];
            let (mut gate, mut up) = ([0f32; ROWS], [0f32; ROWS]);
            gemv(format, levels[e][0], w(0), x, &mut gate[..rows.len()]);
            gemv(format, levels[e][1], w(1), x, &mut up[..rows.len()]);
            let act = unsafe { std::slice::from_raw_parts_mut((act[e] as *mut f32).add(rows.start), rows.len()) };
            for (j, a) in rows.clone().zip(act) {
                *a = kind.of(gate[j - rows.start], up[j - rows.start]);
            }
            ready[e].fetch_add(1, Release);
        } else {
            let (e, c) = ((task - first) / chunks_out, (task - first) % chunks_out);
            let rows = c * rows_out..(c * rows_out + rows_out).min(n);
            while ready[e].load(Acquire) < chunks_in {
                spin_loop(); // its gate and up tasks were all taken before this one
            }
            let act = unsafe { std::slice::from_raw_parts(act[e] as *const f32, ff) };
            let y = unsafe { std::slice::from_raw_parts_mut((out[e] as *mut f32).add(rows.start), rows.len()) };
            gemv(format, levels[e][2], &matrix[e][2][rows.start * row[2]..rows.end * row[2]], act, y);
        }
    });
}

/// Buffers for `experts_many`: per (expert, input) pair a row of activations and of the model's width.
#[derive(Default)]
pub struct Many {
    act: Vec<f32>,
    up: Vec<f32>,
    pub out: Vec<f32>, // [pair][the model's width]
    kq: crate::kquants::Many, // a store of K-quants' (kquants::experts_many)
}

/// Runs each expert of `jobs` (an expert in RAM, and the rows of `x` it takes, x being
/// [row][n]) on its inputs, reading its weights once for all of them. For the k-th (expert,
/// input) pair in the order of `jobs`, work.out[k] = down(act(gate x, up x)), the same to
/// the bit as `experts` gives for that input alone.
///
/// The same list of tasks as `experts`, each task taking all the inputs of its expert. A store
/// of K-quants has its experts computed by kquants::experts_many, the same list of tasks on that
/// file's packings, whose activation is this one's Act::Silu.
pub fn experts_many(store: &Store, jobs: &[(u32, Vec<usize>)], x: &[f32], work: &mut Many) {
    experts_many_then(store, jobs, x, work, &|| {})
}

/// `experts_many`, and `taken()` once every task of the call is taken (`run_then`; a store of
/// K-quants: once the call is done).
pub(crate) fn experts_many_then(store: &Store, jobs: &[(u32, Vec<usize>)], x: &[f32], work: &mut Many, taken: &dyn Fn()) {
    if !store.kinds.is_empty() {
        assert!(store.act == Act::Silu, "K-quant experts combine gate and up by silu");
        let kinds = |id: u32| store.kinds[id as usize / store.experts];
        let experts: Vec<crate::kquants::Expert> = jobs.iter().map(|(id, rows)| crate::kquants::Expert { matrices: [0, 1, 2].map(|part| (store.matrix(*id, part), kinds(*id)[part])), rows: rows.clone() }).collect();
        crate::kquants::experts_many(store.cols, store.ff, &experts, x, &mut work.kq);
        std::mem::swap(&mut work.out, &mut work.kq.out);
        taken();
        return;
    }
    let (n, ff, format, kind) = (store.cols, store.ff, store.format, store.act);
    let (row, rows_out) = ([0, 1, 2].map(|part| store.row_bytes(part)), down_rows(store));
    let (chunks_in, chunks_out) = (ff.div_ceil(ROWS), n.div_ceil(rows_out));
    let first: Vec<usize> = jobs.iter().scan(0, |at, (_, rows)| Some(std::mem::replace(at, *at + rows.len()))).collect();
    let pairs = jobs.iter().map(|(_, rows)| rows.len()).sum::<usize>();
    work.act.resize(pairs * ff, 0.0);
    work.up.resize(pairs * ff, 0.0);
    work.out.resize(pairs * n, 0.0);
    let matrix: Vec<[&[u8]; 3]> = jobs.iter().map(|&(id, _)| [0, 1, 2].map(|part| store.matrix(id, part))).collect();
    let levels: Vec<[Option<&Levels>; 3]> = jobs.iter().map(|&(id, _)| [0, 1, 2].map(|part| store.levels(id, part))).collect();
    let inputs: Vec<Vec<&[f32]>> = jobs.iter().map(|(_, rows)| rows.iter().map(|&r| &x[r * n..][..n]).collect()).collect();
    // The threads write disjoint rows of these, so they go as addresses.
    let (act, up, out) = (work.act.as_mut_ptr() as usize, work.up.as_mut_ptr() as usize, work.out.as_mut_ptr() as usize);
    let ready: Vec<AtomicUsize> = jobs.iter().map(|_| AtomicUsize::new(0)).collect(); // chunks of each expert's activations done
    let half = jobs.len() * chunks_in;
    run_then(half + jobs.len() * chunks_out, &|task| {
        let (e, c) = if task < half { (task / chunks_in, task % chunks_in) } else { ((task - half) / chunks_out, (task - half) % chunks_out) };
        let (rows, len) = if task < half { (c * ROWS..(c * ROWS + ROWS).min(ff), ff) } else { (c * rows_out..(c * rows_out + rows_out).min(n), n) };
        let w = |part: usize| &matrix[e][part][rows.start * row[part]..rows.end * row[part]];
        // The task's rows of each of its expert's pairs in a buffer of [pair][len].
        let mine = |buffer: usize| -> Vec<&mut [f32]> {
            let at = |i: usize| unsafe { (buffer as *mut f32).add((first[e] + i) * len + rows.start) };
            (0..inputs[e].len()).map(|i| unsafe { std::slice::from_raw_parts_mut(at(i), rows.len()) }).collect()
        };
        if task < half {
            let (mut gates, mut ups) = (mine(act), mine(up));
            gemv_many(format, levels[e][0], w(0), &inputs[e], &mut gates);
            gemv_many(format, levels[e][1], w(1), &inputs[e], &mut ups);
            for (gate, up) in gates.iter_mut().zip(&ups) {
                for (a, u) in gate.iter_mut().zip(up.iter()) {
                    *a = kind.of(*a, *u);
                }
            }
            ready[e].fetch_add(1, Release);
        } else {
            while ready[e].load(Acquire) < chunks_in {
                spin_loop(); // its gate and up tasks were all taken before this one
            }
            let acts: Vec<&[f32]> = (0..inputs[e].len()).map(|i| unsafe { std::slice::from_raw_parts((act as *const f32).add((first[e] + i) * ff), ff) }).collect();
            let mut ys = mine(out);
            gemv_many(format, levels[e][2], w(2), &acts, &mut ys);
        }
    }, taken);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_a_q8_block_by_hand() {
        // 0x3800 is 0.5 as a half; the weights are -16..15 times that.
        let mut block = vec![0x00, 0x38];
        block.extend((-16..16i8).map(|q| q as u8));
        assert_eq!(q8_row(&block), (-16..16).map(|q| q as f32 / 2.0).collect::<Vec<_>>());
        assert_eq!((half(0x3C00), half(0xC000), half(0x0001), half(0x7BFF)), (1.0, -2.0, 2f32.powi(-24), 65504.0));
    }

    #[test]
    fn decodes_a_q4_block_by_hand() {
        // 0xB800 is -0.5 as a half. Code j in the low nibble of byte j, 15 - j in the high one.
        let mut block = vec![0x00, 0xB8];
        block.extend((0..16u8).map(|j| j | (15 - j) << 4));
        let want: Vec<f32> = (0..32).map(|i| ((if i < 16 { i } else { 31 - i }) as f32 - 8.0) * -0.5).collect();
        assert_eq!(q4_row(&block), want);
        // IQ4_NL: the same block, each code's level.
        let want: Vec<f32> = (0..32).map(|i| crate::mxfp4::IQ4NL[if i < 16 { i } else { 31 - i }] as f32 * -0.5).collect();
        assert_eq!(iq4nl_row(&block), want);
    }

    #[test]
    fn decodes_a_q5_1_block_by_hand() {
        // d = 0.5 (0x3800), m = -1 (0xBC00); weight i's fifth bit is bit i of qh; code i in the low
        // nibble of byte i, 15 - i in the high one.
        let qh: u32 = 0xA5C3_0F96;
        let mut block = vec![0x00, 0x38, 0x00, 0xBC];
        block.extend(qh.to_le_bytes());
        block.extend((0..16u8).map(|j| j | (15 - j) << 4));
        let want: Vec<f32> = (0..32).map(|i| ((if i < 16 { i } else { 31 - i }) as u32 | ((qh >> i) & 1) << 4) as f32 * 0.5 - 1.0).collect();
        assert_eq!(q5_1_row(&block), want);
    }

    #[test]
    fn the_pool_runs_every_task_once() {
        for tasks in [0, 1, 5, 1000] {
            let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
            for _ in 0..100 {
                run(tasks, &|t| {
                    hits[t].fetch_add(1, Relaxed);
                });
            }
            assert!(hits.iter().all(|h| h.load(Relaxed) == 100), "{tasks} tasks");
        }
    }

    /// A panic in `run_then`'s `taken` ends the process, as one in a task does: unwound, it left
    /// `run_then` while workers still ran tasks that read the caller's closure through `JOB`. The
    /// test runs itself again as a child process, whose `taken` panics while the workers' tasks
    /// sleep; unwound, the panic would fail the child's test (exit status 101).
    #[test]
    fn a_panic_once_every_task_is_taken_ends_the_process() {
        if std::env::var_os("KEYHOLE_TEST_TAKEN_PANICS").is_some() {
            let caller = thread::current().id();
            let nap = |_: usize| thread::sleep(Duration::from_millis(if thread::current().id() == caller { 2 } else { 200 }));
            run_then(64, &nap, &|| panic!("taken() panics"));
            return;
        }
        let me = std::env::current_exe().unwrap();
        let child = std::process::Command::new(me).args(["--exact", "cpu::tests::a_panic_once_every_task_is_taken_ends_the_process", "--test-threads=1", "--nocapture"]).env("KEYHOLE_TEST_TAKEN_PANICS", "1").output().unwrap();
        let said = String::from_utf8_lossy(&child.stderr);
        assert!(said.contains("taken() panics"), "the child did not panic where asked: {said}");
        assert!(!child.status.success() && child.status.code() != Some(101), "the panic was unwound, not ended: {:?}", child.status);
    }
}
