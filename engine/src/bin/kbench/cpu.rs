//! kbench's CPU side (results/qwen-kernels.md, "The second pass"): what this PC's RAM gives a
//! read, the experts' kernel against it, and what a call of the experts costs beside its bytes.
//!
//! No model file. The experts are random IQ4_NL blocks in the store's layout (store.rs): one
//! locked allocation, an expert three regions of whole pages, each matrix a little into its
//! own; gate and up 640 rows of 2,560 weights, down 2,560 rows of 640, 921,600 bytes each.
//!
//!   kbench ram [GB]                 plain reads: one long stream and expert-sized blocks at scattered
//!                                   addresses, 1 to 16 threads, with and without software prefetch
//!   kbench kernel [GB]              the kernel's variants: their bits against mxfp4.rs's, their time
//!                                   on rows in the cache, and on experts from RAM as cpu::experts shares them out
//!   kbench pool [GB]                a call of the experts as cpu::experts makes it, by how its threads
//!                                   wait for the next: the call's fixed cost and an expert's
//!   kbench drift [SECONDS] [GB] [WINDOW] [GAP] [THREADS]   the plain read and the kernel on experts from RAM,
//!                                   again and again, a line a window with the time of day: a drift in a sitting
//!   kbench bits                     mxfp4.rs's kernel against the kernel as it was before the second pass,
//!                                   both packings, on random rows: the same bits
//!   kbench experts MODEL [GB] [GAP_US] [INPUTS]   the engine's own cpu::experts_many on the model's experts:
//!                                   calls of 1 to 10 of them, a call's fixed cost and an expert's
//!   kbench calls MODEL [GB] [GAP_US] [hot]   the same in a written pass's shapes: N experts of one layer
//!                                   (1 to 4), M inputs each (1, 2, 4, 8); `hot`: the same N every call
//!   kbench cached MODEL [GB] [GAP_US] [mixed]   the same on experts whose bytes are in the processor's
//!                                   cache: computed a second time, or read first by other threads;
//!                                   `mixed`: calls of which only some experts were read first
//!   kbench pcie [MB] [GB]           RAM copied into VRAM by the GPU, alone and beside the CPU's reads
//!   kbench argmax                   choosing a token from the vocabulary's logits: sampling.rs against the fold it replaced
//!   kbench argmax SAVED.bin         a draw as the server makes it, on every position of a run kept by `engine run --save`

use crate::model::Rng;
use keyhole_engine::mxfp4::{half, Format, IQ4NL};
use std::arch::x86_64::*;
use std::hint::{black_box, spin_loop};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
use std::thread::{self, Thread};
use std::time::Instant;

const D: usize = 2560;
const FF: usize = 640;
const BLOCK: usize = 18; // an IQ4_NL block of 32 weights: an fp16 scale, 16 bytes of codes
const MATRIX: usize = FF * D / 32 * BLOCK;
const REGION: usize = (MATRIX + 4095).div_ceil(4096) * 4096; // store.rs's: whole pages, with room for the skew
const SKEW: [usize; 3] = [1568, 2976, 352]; // where gate, up and down start in their regions: as in a file, multiples of 32
const ROWS: usize = 32; // cpu.rs's: rows of gate and up a task
const CHUNK: usize = ROWS * D / 32 * BLOCK; // a task's bytes of one matrix: 46,080
const CHUNKS: usize = MATRIX / CHUNK; // 20

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn VirtualAlloc(address: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
    fn VirtualLock(address: *mut u8, size: usize) -> i32;
    fn GetCurrentProcess() -> isize;
    fn GetCurrentThread() -> isize;
    fn SetProcessWorkingSetSize(process: isize, min: usize, max: usize) -> i32;
    fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
}
#[cfg(target_os = "linux")]
use crate::linux::*;

/// RAM as the store sets it aside for experts, filled with random blocks whose scales are
/// fp16 of 2^-7 to 2^-6.
struct Ram {
    at: usize,
    len: usize,
    slots: usize, // experts
    locked: bool,
}

impl Ram {
    fn new(bytes: usize) -> Ram {
        let slots = bytes / (3 * REGION);
        let len = slots * 3 * REGION;
        let at = unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 4) };
        assert!(!at.is_null(), "no {len} bytes of RAM");
        let locked = unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), len + (1 << 30), len + (2 << 30)) != 0 && VirtualLock(at, len) != 0 };
        let ram = Ram { at: at as usize, len, slots, locked };
        team(8, None, &|t| {
            let mut r = Rng::new(1000 + t as u64);
            for slot in (t..ram.slots).step_by(8) {
                for part in 0..3 {
                    let m = unsafe { std::slice::from_raw_parts_mut(ram.matrix(slot, part) as *mut u8, MATRIX) };
                    for block in m.chunks_exact_mut(BLOCK) {
                        let (a, b) = (r.next(), r.next());
                        block[..2].copy_from_slice(&(0x2000u16 | (a >> 50) as u16 & 0x3ff).to_le_bytes());
                        block[2..10].copy_from_slice(&a.to_le_bytes());
                        block[10..].copy_from_slice(&b.to_le_bytes());
                    }
                }
            }
        });
        ram
    }

    fn matrix(&self, slot: usize, part: usize) -> *const u8 {
        (self.at + (slot * 3 + part) * REGION + SKEW[part]) as *const u8
    }

    /// The experts in a fixed random order.
    fn order(&self, seed: u64) -> Vec<usize> {
        let mut r = Rng::new(seed);
        let mut order: Vec<usize> = (0..self.slots).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, (r.next() % (i as u64 + 1)) as usize);
        }
        order
    }
}

/// The logical processors for `threads` threads: a core each first (0, 2, ...), then the
/// cores' second threads (`kernel` checks that 0 and 1 are one core).
fn spread(threads: usize) -> Vec<usize> {
    (0..threads).map(|i| if i < 8 { 2 * i } else { 2 * (i - 8) + 1 }).collect()
}

fn pin_here(lp: usize) {
    unsafe { SetThreadAffinityMask(GetCurrentThread(), 1 << lp) };
}

/// Runs work(i) on `threads` threads let go together, thread i on logical processor pin[i] if
/// given: the seconds from the go until the last is done.
pub(crate) fn team(threads: usize, pin: Option<&[usize]>, work: &(dyn Fn(usize) + Sync)) -> f64 {
    let (ready, go, t0) = (AtomicUsize::new(0), AtomicBool::new(false), Instant::now());
    let ends: Vec<AtomicU64> = (0..threads).map(|_| AtomicU64::new(0)).collect();
    let mut start = 0;
    thread::scope(|s| {
        for i in 0..threads {
            let (ready, go, ends) = (&ready, &go, &ends);
            s.spawn(move || {
                if let Some(lp) = pin {
                    pin_here(lp[i]);
                }
                ready.fetch_add(1, Release);
                while !go.load(Acquire) {
                    spin_loop();
                }
                work(i);
                ends[i].store(t0.elapsed().as_nanos() as u64, Release);
            });
        }
        while ready.load(Acquire) < threads {
            spin_loop();
        }
        start = t0.elapsed().as_nanos() as u64;
        go.store(true, Release);
    });
    (ends.iter().map(|e| e.load(Relaxed)).max().unwrap() - start) as f64 / 1e9
}

/// "best median" of `bytes` over each of the seconds, in GB/s.
fn gbs(seconds: &[f64], bytes: usize) -> String {
    let mut s = seconds.to_vec();
    s.sort_by(f64::total_cmp);
    format!("{:.1} {:.1}", bytes as f64 / s[0] / 1e9, bytes as f64 / s[s.len() / 2] / 1e9)
}

pub(crate) fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// A plain read: every whole 64 bytes of `len` at `p` loaded and added up, with a prefetch
/// `ahead` bytes on if that is not 0. With AVX-512 where the CPU has it, else with AVX2 (a Ryzen
/// 9 5900X has none: there the AVX-512 form stopped kbench with an illegal instruction).
pub(crate) unsafe fn sum(p: *const u8, len: usize, ahead: usize) -> u64 {
    static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match *WIDE.get_or_init(|| is_x86_feature_detected!("avx512f")) {
        true => sum512(p, len, ahead),
        false => sum256(p, len, ahead),
    }
}

/// `sum` with AVX2: the same 64-byte lines, each as two loads of 32.
#[target_feature(enable = "avx2")]
unsafe fn sum256(p: *const u8, len: usize, ahead: usize) -> u64 {
    let skip = p.align_offset(64).min(len);
    let (p, len) = (p.add(skip), len - skip);
    let (mut a, mut b) = (_mm256_setzero_si256(), _mm256_setzero_si256());
    let mut at = 0;
    while at + 64 <= len {
        if ahead > 0 {
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(at + ahead) as *const i8);
        }
        a = _mm256_add_epi64(a, _mm256_load_si256(p.add(at) as *const _));
        b = _mm256_add_epi64(b, _mm256_load_si256(p.add(at + 32) as *const _));
        at += 64;
    }
    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut _, _mm256_add_epi64(a, b));
    lanes.iter().fold(0u64, |s, &l| s.wrapping_add(l))
}

/// `sum` with AVX-512.
#[target_feature(enable = "avx512f")]
unsafe fn sum512(p: *const u8, len: usize, ahead: usize) -> u64 {
    let skip = p.align_offset(64).min(len);
    let (p, len) = (p.add(skip), len - skip);
    let mut acc = _mm512_setzero_si512();
    let mut at = 0;
    while at + 64 <= len {
        if ahead > 0 {
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(at + ahead) as *const i8);
        }
        acc = _mm512_add_epi64(acc, _mm512_load_si512(p.add(at) as *const _));
        at += 64;
    }
    _mm512_reduce_add_epi64(acc) as u64
}

/// A task of a plain read: up to two runs of bytes (address, length), one after the other.
type Runs = [(usize, usize); 2];

/// The experts of `order` as runs of `chunk` bytes, matrix by matrix, each matrix's in order.
fn chunks(ram: &Ram, order: &[usize], chunk: usize) -> Vec<Runs> {
    let mut tasks = vec![];
    for &slot in order {
        for part in 0..3 {
            let m = ram.matrix(slot, part) as usize;
            tasks.extend((0..MATRIX.div_ceil(chunk)).map(|c| [(m + c * chunk, chunk.min(MATRIX - c * chunk)), (0, 0)]));
        }
    }
    tasks
}

/// The experts of `order` as cpu::experts shares them out, `per_call` a call: every expert's
/// tasks of ROWS rows of gate and of up, then every expert's tasks of as many bytes of down.
fn as_experts(ram: &Ram, order: &[usize], per_call: usize) -> Vec<Runs> {
    let mut tasks = vec![];
    for call in order.chunks(per_call) {
        for &slot in call {
            let (gate, up) = (ram.matrix(slot, 0) as usize, ram.matrix(slot, 1) as usize);
            tasks.extend((0..CHUNKS).map(|c| [(gate + c * CHUNK, CHUNK), (up + c * CHUNK, CHUNK)]));
        }
        for &slot in call {
            let down = ram.matrix(slot, 2) as usize;
            tasks.extend((0..CHUNKS).map(|c| [(down + c * CHUNK, CHUNK), (0, 0)]));
        }
    }
    tasks
}

/// Seconds for `threads` threads to read `tasks`, each taking the next as it finishes one.
fn read_tasks(tasks: &[Runs], threads: usize, pin: Option<&[usize]>, ahead: usize) -> f64 {
    let next = AtomicUsize::new(0);
    team(threads, pin, &|_| {
        let mut total = 0u64;
        loop {
            let i = next.fetch_add(1, Relaxed);
            if i >= tasks.len() {
                break;
            }
            for &(at, len) in tasks[i].iter().filter(|run| run.1 > 0) {
                total = total.wrapping_add(unsafe { sum(at as *const u8, len, ahead) });
            }
        }
        black_box(total);
    })
}

pub fn ram(gb: f64) {
    let ram = Ram::new((gb * 1e9) as usize);
    let pins = spread(16);
    println!("{:.2} GB of RAM{}, room for {} experts of 3 x {MATRIX} bytes; GB/s, best and median of 5 (3 for the blocks)", ram.len as f64 / 1e9, if ram.locked { ", locked" } else { ", NOT locked" }, ram.slots);
    println!("one long stream, each thread a run of its own, 64 bytes a load; prefetched: that many bytes ahead");
    println!("{:>8} {:>14} {:>14} {:>16} {:>16} {:>16}", "threads", "as Windows", "a core each", "prefetched 512", "prefetched 2048", "prefetched 4096");
    for t in [1, 2, 4, 6, 8, 12, 16] {
        let per = ram.len / t / 64 * 64;
        let run = |pin: Option<&[usize]>, ahead: usize| {
            let secs: Vec<f64> = (0..5).map(|_| team(t, pin, &|i| {
                    black_box(unsafe { sum((ram.at + i * per) as *const u8, per, ahead) });
                }))
                .collect();
            gbs(&secs, per * t)
        };
        let pin = Some(&pins[..]);
        println!("{t:>8} {:>14} {:>14} {:>16} {:>16} {:>16}", run(None, 0), run(pin, 0), run(pin, 512), run(pin, 2048), run(pin, 4096));
    }
    let order = ram.order(5);
    let all = ram.slots * 3 * MATRIX;
    println!("every expert once in a random order, cut into runs of so many bytes, each thread taking the next run");
    println!("{:>10} {:>14} {:>16} {:>14} {:>16} {:>14} {:>16}", "bytes", "12 as Windows", "prefetched 1024", "8, a core each", "prefetched 1024", "16", "prefetched 1024");
    for chunk in [4096, 16384, CHUNK, 4 * CHUNK, MATRIX] {
        let tasks = chunks(&ram, &order, chunk);
        let run = |threads: usize, pin: Option<&[usize]>, ahead: usize| gbs(&(0..3).map(|_| read_tasks(&tasks, threads, pin, ahead)).collect::<Vec<_>>(), all);
        let pin = Some(&pins[..]);
        println!("{chunk:>10} {:>14} {:>16} {:>14} {:>16} {:>14} {:>16}", run(12, None, 0), run(12, None, 1024), run(8, pin, 0), run(8, pin, 1024), run(16, pin, 0), run(16, pin, 1024));
    }
    let tasks = as_experts(&ram, &order, 5);
    println!("the same as cpu::experts shares a call of 5 experts out ({ROWS} rows of gate and of up a task, then as many bytes of down):");
    for (threads, pin) in [(6, None), (8, None), (8, Some(&pins[..])), (10, None), (12, None), (12, Some(&pins[..])), (14, None), (16, None), (16, Some(&pins[..]))] {
        let run = |ahead: usize| gbs(&(0..3).map(|_| read_tasks(&tasks, threads, pin, ahead)).collect::<Vec<_>>(), all);
        let rate = run(0);
        let us = 3.0 * MATRIX as f64 / (rate.split(' ').next().unwrap().parse::<f64>().unwrap() * 1e9) * 1e6;
        println!("{threads:>4} threads {:<14} {:>12} GB/s ({us:.1} us an expert at best), prefetched 1024: {:>12}, 4096: {:>12}", if pin.is_some() { "a core each" } else { "as Windows" }, rate, run(1024), run(4096));
    }
    // What the cache gives: 16 experts' bytes (44 MB of the 96 MB level-3 cache) read again and again.
    let few: Vec<usize> = order[..16].to_vec();
    let tasks: Vec<Runs> = (0..40).flat_map(|_| as_experts(&ram, &few, 5)).collect();
    for (threads, pin) in [(8, Some(&pins[..])), (12, None), (16, Some(&pins[..]))] {
        read_tasks(&tasks, threads, pin, 0);
        let rate = gbs(&(0..3).map(|_| read_tasks(&tasks, threads, pin, 0)).collect::<Vec<_>>(), 40 * 16 * 3 * MATRIX);
        println!("16 experts read 40 times over (from the cache), {threads} threads {}: {rate} GB/s", if pin.is_some() { "a core each" } else { "as Windows" });
    }
}

/// The codes of a block at `p` as weights in units of its scale, the low nibbles' then the high
/// nibbles': 0 as mxfp4.rs decodes them (a byte shuffle, then widened and converted); 1 by a
/// lookup of the 16 levels as floats, which takes the low four bits of each widened code.
#[inline(always)]
unsafe fn decode<const DECODE: usize>(p: *const u8, table: __m128i, levels: __m512) -> (__m512, __m512) {
    let q = _mm_loadu_si128(p as *const __m128i);
    if DECODE == 0 {
        let nibble = _mm_set1_epi8(15);
        let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, nibble));
        let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(q, 4), nibble));
        (_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)))
    } else {
        let wide = _mm512_cvtepu8_epi32(q);
        (_mm512_permutexvar_ps(wide, levels), _mm512_permutexvar_ps(_mm512_srli_epi32(wide, 4), levels))
    }
}

/// The scale of the block at `p`: 0 by mxfp4.rs's `half`, 1 by the processor's own conversion.
#[inline(always)]
unsafe fn scale<const SCALE: usize>(p: *const u8) -> __m512 {
    let h = (p as *const u16).read_unaligned();
    if SCALE == 0 {
        _mm512_set1_ps(half(h))
    } else {
        _mm512_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
    }
}

/// y[i] = W_i x for R runs of `rows` rows of `blocks` blocks at once: row r of each run in one
/// loop over the blocks, each row through the very operations of mxfp4.rs's gemv_avx512 in its
/// order, so every output has its bits. AHEAD: a prefetch that many bytes on in each run.
#[target_feature(enable = "avx512f,avx512bw,f16c")]
unsafe fn streams<const R: usize, const DECODE: usize, const SCALE: usize, const AHEAD: usize>(w: [*const u8; R], rows: usize, blocks: usize, x: *const f32, y: [*mut f32; R]) {
    let table = _mm_loadu_si128(IQ4NL.as_ptr() as *const __m128i);
    let levels = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(table));
    let row = blocks * BLOCK;
    for r in 0..rows {
        let mut acc = [_mm512_setzero_ps(); R];
        for b in 0..blocks {
            let xp = x.add(32 * b);
            let (x0, x1) = (_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16)));
            for i in 0..R {
                let p = w[i].add(r * row + BLOCK * b);
                if AHEAD > 0 && b % 3 == 0 {
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(AHEAD) as *const i8);
                }
                let (lo, hi) = decode::<DECODE>(p.add(2), table, levels);
                let dot = _mm512_fmadd_ps(lo, x0, _mm512_mul_ps(hi, x1));
                acc[i] = _mm512_fmadd_ps(dot, scale::<SCALE>(p), acc[i]);
            }
        }
        for i in 0..R {
            *y[i].add(r) = _mm512_reduce_add_ps(acc[i]);
        }
    }
}

/// A kernel: y[i] = W_i x for each of the runs of `rows` rows of `blocks` blocks it is given.
type Kernel = fn(&[*const u8], usize, usize, *const f32, &[*mut f32]);

fn variant<const R: usize, const DECODE: usize, const SCALE: usize, const AHEAD: usize>(w: &[*const u8], rows: usize, blocks: usize, x: *const f32, y: &[*mut f32]) {
    unsafe { streams::<R, DECODE, SCALE, AHEAD>(w.try_into().unwrap(), rows, blocks, x, y.try_into().unwrap()) }
}

/// mxfp4.rs's own kernel, as cpu::experts calls it.
fn stored(w: &[*const u8], rows: usize, blocks: usize, x: *const f32, y: &[*mut f32]) {
    unsafe { Format::Iq4nl.gemv(std::slice::from_raw_parts(w[0], rows * blocks * BLOCK), std::slice::from_raw_parts(x, blocks * 32), std::slice::from_raw_parts_mut(y[0], rows)) }
}

/// The variants: a name, how many runs of rows it takes at once, the kernel. The first is the
/// engine's; the second is what it was before the second pass (bytes shuffled, widened and
/// converted, the scale through `half`); "both" is what it is now, written here.
const VARIANTS: [(&str, usize, Kernel); 11] = [
    ("mxfp4.rs's gemv", 1, stored),
    ("as it was before the second pass", 1, variant::<1, 0, 0, 0>),
    ("the scale by F16C", 1, variant::<1, 0, 1, 0>),
    ("the levels by a float lookup", 1, variant::<1, 1, 0, 0>),
    ("both", 1, variant::<1, 1, 1, 0>),
    ("both, 2 runs of rows at once", 2, variant::<2, 1, 1, 0>),
    ("both, 4 runs of rows at once", 4, variant::<4, 1, 1, 0>),
    ("mxfp4.rs's decode, 2 runs at once", 2, variant::<2, 0, 0, 0>),
    ("both, prefetched 512", 1, variant::<1, 1, 1, 512>),
    ("both, 2 runs, prefetched 1024", 2, variant::<2, 1, 1, 1024>),
    ("both, 2 runs, prefetched 4096", 2, variant::<2, 1, 1, 4096>),
];

/// y = W x for `rows` rows at `w` by a kernel that takes `s` runs of rows at once: the rows in
/// s equal runs.
fn apply(kernel: Kernel, s: usize, w: *const u8, rows: usize, blocks: usize, x: *const f32, y: *mut f32) {
    let per = rows / s;
    let (mut ws, mut ys) = ([std::ptr::null(); 4], [std::ptr::null_mut(); 4]);
    for i in 0..s {
        (ws[i], ys[i]) = (unsafe { w.add(i * per * blocks * BLOCK) }, unsafe { y.add(i * per) });
    }
    kernel(&ws[..s], per, blocks, x, &ys[..s]);
}

/// The same rows of two matrices of one input (gate and up): with a kernel of one run one after
/// the other, of two both at once, of four each in two runs.
fn apply2(kernel: Kernel, s: usize, w: [*const u8; 2], rows: usize, blocks: usize, x: *const f32, y: [*mut f32; 2]) {
    match s {
        1 => (0..2).for_each(|i| kernel(&[w[i]], rows, blocks, x, &[y[i]])),
        2 => kernel(&w, rows, blocks, x, &y),
        _ => {
            let (half_rows, half_bytes) = (rows / 2, rows / 2 * blocks * BLOCK);
            unsafe { kernel(&[w[0], w[0].add(half_bytes), w[1], w[1].add(half_bytes)], half_rows, blocks, x, &[y[0], y[0].add(half_rows), y[1], y[1].add(half_rows)]) }
        }
    }
}

pub(crate) fn floats(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| 2.0 * r.unit() - 1.0).collect()
}

/// One task of an expert as cpu::experts computes it: ROWS rows of gate and up with their
/// activation (chunk c of the first CHUNKS), or as many bytes of down (of the next CHUNKS).
/// `act` is the expert's activations, `out` its output; `gate_up`: a thread's 2 ROWS floats.
unsafe fn expert_task(ram: &Ram, slot: usize, c: usize, kernel: Kernel, s: usize, x: *const f32, act: *mut f32, out: *mut f32) {
    if c < CHUNKS {
        let mut gate_up = [0f32; 2 * ROWS];
        let w = [ram.matrix(slot, 0).add(c * CHUNK), ram.matrix(slot, 1).add(c * CHUNK)];
        apply2(kernel, s, w, ROWS, D / 32, x, [gate_up.as_mut_ptr(), gate_up.as_mut_ptr().add(ROWS)]);
        for j in 0..ROWS {
            let (gate, up) = (gate_up[j], gate_up[ROWS + j]);
            *act.add(c * ROWS + j) = gate / (1.0 + (-gate).exp()) * up;
        }
    } else {
        let (c, rows) = (c - CHUNKS, D / CHUNKS);
        apply(kernel, s, ram.matrix(slot, 2).add(c * CHUNK), rows, FF / 32, act, out.add(c * rows));
    }
}

/// Seconds for `threads` threads to compute the experts of `order` as cpu::experts shares them
/// out, `per_call` a call, each thread taking the next task as it finishes one. Down takes a
/// fixed vector for its activations here, so that no task waits for another.
fn compute(ram: &Ram, order: &[usize], per_call: usize, threads: usize, pin: Option<&[usize]>, kernel: Kernel, s: usize, x: &[f32], act: &[f32]) -> f64 {
    let next = AtomicUsize::new(0);
    let (per, tasks) = (per_call * 2 * CHUNKS, order.len() / per_call * per_call * 2 * CHUNKS);
    team(threads, pin, &|_| {
        let (mut mine, mut out) = (vec![0f32; FF], vec![0f32; D]);
        loop {
            let i = next.fetch_add(1, Relaxed);
            if i >= tasks {
                break;
            }
            let (call, within) = (i / per, i % per);
            let (e, c) = if within < per / 2 { (within / CHUNKS, within % CHUNKS) } else { ((within - per / 2) / CHUNKS, CHUNKS + within % CHUNKS) };
            let slot = order[call * per_call + e];
            unsafe {
                if c < CHUNKS {
                    expert_task(ram, slot, c, kernel, s, x.as_ptr(), mine.as_mut_ptr(), out.as_mut_ptr());
                } else {
                    expert_task(ram, slot, c, kernel, s, x.as_ptr(), act.as_ptr() as *mut f32, out.as_mut_ptr());
                }
            }
        }
        black_box((&mine, &out));
    })
}

/// mxfp4.rs's AVX-512 kernel as it was before the second pass (main 655c3a7), for IQ4_NL, kept
/// verbatim to hold the bits of what replaced it: the levels as bytes, shuffled,
/// widened and converted, IQ4_NL's scale through `half`.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn before(format: Format, w: &[u8], x: &[f32], y: &mut [f32]) {
    let (head, levels) = match format {
        Format::Iq4nl => (2, IQ4NL),
        Format::Q8 => unreachable!("the kernel as it was is of the 4-bit packings"),
    };
    let table = _mm_loadu_si128(levels.as_ptr() as *const __m128i);
    let nibble = _mm_set1_epi8(15);
    for (row, out) in w.chunks_exact(x.len() / 32 * (head + 16)).zip(y) {
        let mut acc = _mm512_setzero_ps();
        for b in 0..x.len() / 32 {
            let p = row.as_ptr().add((head + 16) * b);
            let q = _mm_loadu_si128(p.add(head) as *const __m128i);
            let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, nibble));
            let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(q, 4), nibble));
            let xp = x.as_ptr().add(32 * b);
            let dot = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), _mm512_loadu_ps(xp), _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), _mm512_loadu_ps(xp.add(16))));
            let scale = match format {
                Format::Iq4nl | Format::Q8 => half((p as *const u16).read_unaligned()),
            };
            acc = _mm512_fmadd_ps(dot, _mm512_set1_ps(scale), acc);
        }
        *out = _mm512_reduce_add_ps(acc);
    }
}

/// Random rows of both packings in the files' shapes, with scales as the files have them and
/// the ones they could have (IQ4_NL: fp16 of every exponent but the last, of both signs, every
/// 16th a subnormal, every 64th zero),
/// through mxfp4.rs's `gemv` and its `gemv_many` of 11 inputs, against the kernel as it was.
pub fn bits() {
    let mut r = Rng::new(21);
    for (format, rows, cols) in [(Format::Iq4nl, 37, 2560), (Format::Iq4nl, 61, 640)] {
        let mut w: Vec<u8> = (0..rows * format.row_bytes(cols)).map(|_| r.next() as u8).collect();
        for (b, block) in w.chunks_exact_mut(format.head() + 16).enumerate() {
            let v = r.next();
            match format {
                Format::Iq4nl | Format::Q8 => {
                    let h = (v as u16 & 0x83ff) | if b % 64 == 0 { 0 } else if b % 16 == 0 { 1 } else { (1 + (v >> 20) as u16 % 30) << 10 };
                    block[..2].copy_from_slice(&(if b % 64 == 0 { h & 0x8000 } else { h }).to_le_bytes());
                }
            }
        }
        let xs: Vec<Vec<f32>> = (0..11).map(|i| floats(cols, 30 + i)).collect();
        let mut many = vec![vec![0f32; rows]; xs.len()];
        format.gemv_many(&w, &xs.iter().map(|x| x.as_slice()).collect::<Vec<_>>(), &mut many.iter_mut().map(|y| y.as_mut_slice()).collect::<Vec<_>>());
        for (x, many) in xs.iter().zip(&many) {
            let (mut want, mut one) = (vec![0f32; rows], vec![0f32; rows]);
            unsafe { before(format, &w, x, &mut want) };
            format.gemv(&w, x, &mut one);
            let same = |got: &[f32]| got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(want.iter().all(|v| v.is_finite()) && same(&one) && same(many), "{format:?}, {rows} rows of {cols}: other bits than the kernel as it was");
        }
        println!("{format:?}, {rows} rows of {cols}, 11 inputs: gemv and gemv_many give the bits of the kernel as it was");
    }
    println!("the same bits");
}

/// The engine's own cpu::experts_many on the model's experts: calls of 1 to 10 experts of
/// `inputs` inputs each (1: as a step makes them), taken at random among `gb` of them in RAM,
/// the caller spinning `gap_us` between two, as it does while the GPU computes a layer.
pub fn experts(model: &std::path::Path, gb: f64, gap_us: f64, inputs: usize) {
    use keyhole_engine::store::Store;
    let mut store = Store::open(model, (gb * 1e9) as usize, None).expect("the model's experts");
    let total = store.layers * store.experts;
    let held = store.slots.min(total) - 1;
    let ids: Vec<u32> = (0..held).map(|i| (i * (total / held)) as u32).collect();
    let t = Instant::now();
    for chunk in ids.chunks(16) {
        store.get(chunk).expect("reading experts");
    }
    println!("{held} experts of {} bytes in RAM{} in {:.1} s; calls of 1 to 10 of them at random, {inputs} input(s) each, the caller spinning {gap_us:.0} us between two; us at the median of 60 calls of each size, three times over", 3 * store.matrix_bytes(), if store.locked { ", locked" } else { ", NOT locked" }, t.elapsed().as_secs_f64());
    let x = floats(inputs * store.cols, 1);
    let mut many = keyhole_engine::cpu::Many::default();
    let mut r = Rng::new(11);
    println!("{:>9} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8}", "a call", "an expert", "of 1", "of 2", "of 3", "of 5", "of 10");
    for _ in 0..3 {
        let mut samples = vec![];
        for n in [5, 1, 2, 3, 4, 5, 6, 8, 10] {
            let mut times = vec![];
            for i in 0..70 {
                let t = Instant::now();
                while t.elapsed().as_secs_f64() * 1e6 < gap_us {
                    spin_loop();
                }
                let mut jobs: Vec<(u32, Vec<usize>)> = vec![];
                while jobs.len() < n {
                    let id = ids[(r.next() % held as u64) as usize];
                    if jobs.iter().all(|j| j.0 != id) {
                        jobs.push((id, (0..inputs).collect()));
                    }
                }
                let t = Instant::now();
                keyhole_engine::cpu::experts_many(&store, &jobs, &x, &mut many);
                if i >= 10 {
                    times.push(t.elapsed().as_secs_f64() * 1e6);
                }
            }
            samples.push((n as f64, median(&times)));
        }
        let (a, b) = fit(&samples[1..]);
        println!("{a:>9.1} {b:>9.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1}", samples[1].1, samples[2].1, samples[3].1, samples[5].1, samples[8].1);
    }
    black_box(&many.out);
}

/// The processor's cache as a tier (results/qwen-kernels.md, "The second pass", the CPU's
/// experts): what the engine's own cpu::experts_many takes for an expert whose bytes are already
/// in the 96 MB cache, against one it reads from RAM. Calls of 1 to 6 experts at random among
/// `gb` of the model's experts in RAM, one input each (as a step makes them), the caller spinning
/// `gap_us` before each, as it does while the GPU computes a layer up to its picks: a group from
/// RAM; the same group again; then fresh groups whose bytes 1, 2 or 4 other threads read during
/// the gap (what a pull ahead would do), and what that pull took. With `mixed`: fresh groups of
/// which only the first h were read first, by two threads that live through the run and sleep
/// between pulls as the pool's workers do: what a guess that names some of a layer's picks saves.
pub fn cached(model: &std::path::Path, gb: f64, gap_us: f64, mixed: bool) {
    use keyhole_engine::store::Store;
    let mut store = Store::open(model, (gb * 1e9) as usize, None).expect("the model's experts");
    let total = store.layers * store.experts;
    let held = store.slots.min(total) - 1;
    let ids: Vec<u32> = (0..held).map(|i| (i * (total / held)) as u32).collect();
    for chunk in ids.chunks(16) {
        store.get(chunk).expect("reading experts");
    }
    println!("{held} experts in RAM{}; calls of 1 to 6 at random, one input each, the caller spinning {gap_us:.0} us before each; us at the median of 60 calls of each size, three times over", if store.locked { ", locked" } else { ", NOT locked" });
    let store = &store;
    let x = floats(store.cols, 1);
    let mut many = keyhole_engine::cpu::Many::default();
    let mut call = |jobs: &[(u32, Vec<usize>)]| {
        let t = Instant::now();
        keyhole_engine::cpu::experts_many(store, jobs, &x, &mut many);
        t.elapsed().as_secs_f64() * 1e6
    };
    let mut r = Rng::new(13);
    let mut fresh = |n: usize| {
        let mut jobs: Vec<(u32, Vec<usize>)> = vec![];
        while jobs.len() < n {
            let id = ids[(r.next() % held as u64) as usize];
            if jobs.iter().all(|j| j.0 != id) {
                jobs.push((id, vec![0]));
            }
        }
        jobs
    };
    let spin = |us: f64| {
        let t = Instant::now();
        while t.elapsed().as_secs_f64() * 1e6 < us {
            spin_loop();
        }
    };
    // A group's bytes as runs of a plain read (`read_tasks`), CHUNK bytes each.
    let runs = |jobs: &[(u32, Vec<usize>)]| -> Vec<Runs> { jobs.iter().flat_map(|j| (0..3).flat_map(move |part| store.matrix(j.0, part).chunks(CHUNK).map(|c| [(c.as_ptr() as usize, c.len()), (0, 0)]))).collect() };
    let expert = 3.0 * store.matrix_bytes() as f64;
    if mixed {
        let (gen, done, stop, next) = (AtomicU64::new(0), AtomicUsize::new(0), AtomicBool::new(false), AtomicUsize::new(0));
        let work = std::sync::Mutex::new(Vec::<Runs>::new());
        thread::scope(|s| {
            let threads: Vec<Thread> = (0..2)
                .map(|_| {
                    s.spawn(|| {
                        let mut seen = 0;
                        loop {
                            while gen.load(Acquire) == seen {
                                if stop.load(Acquire) {
                                    return;
                                }
                                thread::park();
                            }
                            seen = gen.load(Acquire);
                            let runs = work.lock().unwrap().clone();
                            let mut total = 0u64;
                            loop {
                                let i = next.fetch_add(1, Relaxed);
                                if i >= runs.len() {
                                    break;
                                }
                                for &(at, len) in runs[i].iter().filter(|run| run.1 > 0) {
                                    total = total.wrapping_add(unsafe { sum(at as *const u8, len, 0) });
                                }
                            }
                            black_box(total);
                            done.fetch_add(1, Release);
                        }
                    })
                    .thread()
                    .clone()
                })
                .collect();
            // Wakes the two, has them read `runs`, and waits until both are done.
            let pull = |runs: Vec<Runs>| {
                *work.lock().unwrap() = runs;
                next.store(0, Relaxed);
                done.store(0, Relaxed);
                gen.fetch_add(1, Release);
                threads.iter().for_each(|t| t.unpark());
                while done.load(Acquire) < threads.len() {
                    spin_loop();
                }
            };
            println!("fresh groups of n, of which the first h were read first by 2 threads that sleep between pulls; us at the median of 60 calls:");
            for _ in 0..3 {
                for n in 1..=5 {
                    let (mut times, mut took) = (vec![vec![]; n + 1], vec![vec![]; n + 1]);
                    for i in 0..70 {
                        for h in 0..=n {
                            let group = fresh(n);
                            let t = Instant::now();
                            if h > 0 {
                                pull(runs(&group[..h]));
                            }
                            let pulled = t.elapsed().as_secs_f64() * 1e6;
                            spin(gap_us - pulled);
                            let us = call(&group[..]);
                            if i >= 10 {
                                times[h].push(us);
                                took[h].push(pulled);
                            }
                        }
                    }
                    let m: Vec<f64> = times.iter().map(|t| median(t)).collect();
                    println!(
                        "  n = {n}: the call with h = 0 to {n} read first {}; saved a hit {}; the pull of h {}",
                        m.iter().map(|us| format!("{us:.1}")).collect::<Vec<_>>().join(", "),
                        (1..=n).map(|h| format!("{:.1}", (m[0] - m[h]) / h as f64)).collect::<Vec<_>>().join(", "),
                        (1..=n).map(|h| format!("{:.0}", median(&took[h]))).collect::<Vec<_>>().join(", ")
                    );
                }
            }
            stop.store(true, Release);
            threads.iter().for_each(|t| t.unpark());
        });
        black_box(&many.out);
        return;
    }
    let ways = ["from RAM", "the same group again", "read first by 1 other thread", "read first by 2", "read first by 4"];
    let pullers = [1, 2, 4];
    for _ in 0..3 {
        let (mut med, mut pull) = (vec![vec![]; ways.len()], vec![vec![]; pullers.len()]);
        for n in 1..=6 {
            let (mut times, mut took) = (vec![vec![]; ways.len()], vec![vec![]; pullers.len()]);
            for i in 0..70 {
                let group = fresh(n);
                spin(gap_us);
                let mut row = vec![call(&group[..])];
                spin(gap_us);
                row.push(call(&group[..]));
                for (w, &k) in pullers.iter().enumerate() {
                    let group = fresh(n);
                    let t = Instant::now();
                    let secs = read_tasks(&runs(&group[..]), k, None, 0);
                    spin(gap_us - t.elapsed().as_secs_f64() * 1e6); // the gap as for the others, longer if the pull is
                    row.push(call(&group[..]));
                    if i >= 10 {
                        took[w].push(secs * 1e6);
                    }
                }
                if i >= 10 {
                    row.into_iter().enumerate().for_each(|(w, v)| times[w].push(v));
                }
            }
            times.iter().enumerate().for_each(|(w, t)| med[w].push((n as f64, median(t))));
            took.iter().enumerate().for_each(|(w, t)| pull[w].push(median(t)));
        }
        println!("{:<30} {:>8} {:>10}   {}", "", "a call", "an expert", "calls of 1, 2, 3, 4, 5, 6");
        for (way, m) in ways.iter().zip(&med) {
            let (a, b) = fit(m);
            println!("{way:<30} {a:>8.1} {b:>10.1}   {}", m.iter().map(|s| format!("{:.1}", s.1)).collect::<Vec<_>>().join(", "));
        }
        for (k, p) in pullers.iter().zip(&pull) {
            println!("the pull by {k} thread(s), us for 1 to 6 experts: {}; GB/s at 6: {:.1}", p.iter().map(|us| format!("{us:.0}")).collect::<Vec<_>>().join(", "), 6.0 * expert / p[5] / 1e3);
        }
    }
    black_box(&many.out);
}

pub fn kernel(gb: f64) {
    let ram = Ram::new((gb * 1e9) as usize);
    let pins = spread(16);
    let (x, act) = (floats(D, 1), floats(FF, 2));
    // The bits: 64 rows of gate and 256 of down, every variant against mxfp4.rs's.
    for (part, rows, blocks, input) in [(0, 64, D / 32, &x), (2, 256, FF / 32, &act)] {
        let w = ram.matrix(3, part);
        let mut want = vec![0f32; rows];
        stored(&[w], rows, blocks, input.as_ptr(), &[want.as_mut_ptr()]);
        for (name, s, kernel) in VARIANTS {
            let mut got = vec![0f32; rows];
            apply(kernel, s, w, rows, blocks, input.as_ptr(), got.as_mut_ptr());
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}: other bits than mxfp4.rs's gemv on {rows} rows of {blocks} blocks");
        }
    }
    println!("every variant gives mxfp4.rs's bits on 64 rows of gate and 256 of down");
    // In the cache, one thread on a core of its own: a task's bytes of gate and of down.
    pin_here(4);
    println!("in the cache, one thread: ns a block of 32 weights (best of 5), and the GB/s of weights that is");
    println!("{:<36} {:>22} {:>22}", "kernel", "32 rows of 2,560", "128 rows of 640");
    let timed = |kernel: Kernel, s: usize, part: usize, rows: usize, blocks: usize, input: &[f32]| {
        let w = ram.matrix(7, part);
        let mut y = vec![0f32; rows];
        let reps = 4000;
        let best = (0..5)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..reps {
                    apply(kernel, s, black_box(w), rows, blocks, input.as_ptr(), y.as_mut_ptr());
                }
                t.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min);
        black_box(&y);
        best / (reps * rows * blocks) as f64 * 1e9
    };
    for (name, s, kernel) in VARIANTS {
        let (wide, narrow) = (timed(kernel, s, 0, ROWS, D / 32, &x), timed(kernel, s, 2, D / CHUNKS, FF / 32, &act));
        println!("{name:<36} {:>22} {:>22}", format!("{wide:.3} ({:.1})", BLOCK as f64 / wide), format!("{narrow:.3} ({:.1})", BLOCK as f64 / narrow));
    }
    // Whether logical processors 0 and 1 are one core: two threads in the cache, on 0 and 1, then on 0 and 2.
    for pair in [[0, 1], [0, 2]] {
        let (reps, rows, blocks) = (4000, ROWS, D / 32);
        let secs = team(2, Some(&pair), &|i| {
            let mut y = vec![0f32; rows];
            for _ in 0..reps {
                apply(VARIANTS[0].2, 1, black_box(ram.matrix(7 + i, 0)), rows, blocks, x.as_ptr(), y.as_mut_ptr());
            }
            black_box(&y);
        });
        println!("two threads on logical processors {} and {}: {:.3} ns a block each", pair[0], pair[1], secs / (reps * rows * blocks) as f64 * 1e9);
    }
    // From RAM, as cpu::experts shares a call of 5 experts out.
    let order = ram.order(6);
    let experts = order.len() / 5 * 5;
    println!("from RAM, {experts} experts in a random order as cpu::experts shares them out, 5 a call: us an expert at best and at the median of 3 (GB/s of weights at best)");
    println!("{:<36} {:>22} {:>22} {:>22} {:>22}", "kernel", "8 threads, a core each", "12 as Windows", "16", "6, a core each");
    for (name, s, kernel) in VARIANTS {
        let run = |threads: usize, pin: Option<&[usize]>| {
            let mut secs: Vec<f64> = (0..3).map(|_| compute(&ram, &order, 5, threads, pin, kernel, s, &x, &act)).collect();
            secs.sort_by(f64::total_cmp);
            format!("{:.1} {:.1} ({:.1})", secs[0] / experts as f64 * 1e6, secs[1] / experts as f64 * 1e6, (experts * 3 * MATRIX) as f64 / secs[0] / 1e9)
        };
        println!("{name:<36} {:>22} {:>22} {:>22} {:>22}", run(8, Some(&pins)), run(12, None), run(16, Some(&pins)), run(6, Some(&pins)));
    }
}

/// Whether the RAM's rate and an expert's time drift over a sitting: for `seconds`, the same two
/// measurements again and again on `threads` threads (16), a core each first: every expert of `gb` read once as
/// cpu::experts shares a call of 5 out, and computed by mxfp4.rs's kernel the same way. A line
/// every `window` seconds, starting with the time of day in seconds since 1970 (to put beside
/// Windows' counters): the best and the median of the window's rounds, as GB/s of the plain read
/// and us an expert of both. With `gap` above 0, the threads rest that many seconds after a
/// round, as the engine's threads rest while the GPU works.
pub fn drift(seconds: f64, gb: f64, window: f64, gap: f64, threads: usize) {
    let ram = Ram::new((gb * 1e9) as usize);
    let pins = spread(16);
    let (x, act) = (floats(D, 1), floats(FF, 2));
    let order = ram.order(8);
    let experts = order.len() / 5 * 5;
    let tasks = as_experts(&ram, &order[..experts], 5);
    let bytes = experts * 3 * MATRIX;
    let (kernel, s) = (VARIANTS[0].2, VARIANTS[0].1);
    println!("{:.2} GB of RAM{}, {experts} experts; every {window:.0} s: the time of day, seconds since the start, rounds; best and median of the plain read in GB/s and us an expert; best and median of the kernel in us an expert; rest {gap:.2} s a round", ram.len as f64 / 1e9, if ram.locked { ", locked" } else { ", NOT locked" });
    let start = Instant::now();
    while start.elapsed().as_secs_f64() < seconds {
        let (mut read, mut kern) = (vec![], vec![]);
        let at = Instant::now();
        while at.elapsed().as_secs_f64() < window {
            read.push(read_tasks(&tasks, threads, Some(&pins), 0));
            kern.push(compute(&ram, &order, 5, threads, Some(&pins), kernel, s, &x, &act));
            if gap > 0.0 {
                thread::sleep(std::time::Duration::from_secs_f64(gap));
            }
        }
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
        let (rb, rm) = (read.iter().copied().fold(f64::INFINITY, f64::min), median(&read));
        let (kb, km) = (kern.iter().copied().fold(f64::INFINITY, f64::min), median(&kern));
        let us = |secs: f64| secs / experts as f64 * 1e6;
        println!("{now:.1} {:7.1} {:4} read {:5.1} {:5.1} GB/s {:5.2} {:5.2} us kernel {:5.2} {:5.2} us", start.elapsed().as_secs_f64(), read.len(), bytes as f64 / rb / 1e9, bytes as f64 / rm / 1e9, us(rb), us(rm), us(kb), us(km));
    }
}

/// cpu.rs's pool of threads, with the ways its workers may wait for the next call.
struct Pool {
    shared: &'static Shared,
    workers: Vec<Thread>,
}

struct Shared {
    job: AtomicPtr<()>, // the call's &&(dyn Fn(usize) + Sync)
    tasks: AtomicUsize,
    left: AtomicUsize,
    done: AtomicUsize,
    spin: AtomicU64,       // ns a worker with nothing to take looks for a call before it sleeps; 0: it sleeps at once
    asleep: Vec<AtomicBool>, // [worker]: it sleeps, or is about to
    first: Vec<AtomicU64>, // [worker]: when it took its first task of the call, in ns since t0; 0 if none
    stop: AtomicBool,
    t0: Instant,
}

impl Shared {
    fn ns(&self) -> u64 {
        self.t0.elapsed().as_nanos() as u64
    }

    fn take(&self, me: Option<usize>) {
        let mut first = true;
        while let Ok(left) = self.left.fetch_update(Acquire, Relaxed, |n| n.checked_sub(1)) {
            if let (true, Some(me)) = (std::mem::take(&mut first), me) {
                self.first[me].store(self.ns(), Relaxed);
            }
            let job = unsafe { *(self.job.load(Relaxed) as *const &(dyn Fn(usize) + Sync)) };
            job(self.tasks.load(Relaxed) - left);
            self.done.fetch_add(1, Release);
        }
    }

    fn worker(&self, me: usize) {
        loop {
            self.take(Some(me));
            if self.stop.load(Relaxed) {
                return;
            }
            let (spin, t) = (self.spin.load(Relaxed), Instant::now());
            let mut found = false;
            while spin > 0 && (t.elapsed().as_nanos() as u64) < spin {
                if self.left.load(Relaxed) > 0 {
                    found = true;
                    break;
                }
                spin_loop();
            }
            if found {
                continue;
            }
            self.asleep[me].store(true, SeqCst);
            if self.left.load(SeqCst) == 0 && !self.stop.load(SeqCst) {
                thread::park();
            }
            self.asleep[me].store(false, SeqCst);
        }
    }
}

impl Pool {
    fn new(workers: usize) -> Pool {
        let flags = |n: usize| (0..n).map(|_| AtomicBool::new(false)).collect::<Vec<_>>();
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            job: AtomicPtr::new(std::ptr::null_mut()),
            tasks: AtomicUsize::new(0),
            left: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            spin: AtomicU64::new(0),
            asleep: flags(workers),
            first: (0..workers).map(|_| AtomicU64::new(0)).collect(),
            stop: AtomicBool::new(false),
            t0: Instant::now(),
        }));
        let workers = (0..workers).map(|me| thread::spawn(move || shared.worker(me)).thread().clone()).collect();
        Pool { shared, workers }
    }

    /// Wakes the workers that sleep: they then look for a call for `spin` ns.
    fn wake(&self) {
        for (w, asleep) in self.workers.iter().zip(&self.shared.asleep) {
            if asleep.load(SeqCst) {
                w.unpark();
            }
        }
    }

    /// cpu.rs's `run`. Returns, in ns from its start: the workers woken, the caller out of tasks
    /// to take, all done; and each worker's first task (0: it took none).
    fn run(&self, tasks: usize, f: &(dyn Fn(usize) + Sync)) -> ([u64; 3], Vec<u64>) {
        let s = self.shared;
        let start = s.ns();
        s.first.iter().for_each(|f| f.store(0, Relaxed));
        s.job.store(&f as *const _ as *mut (), Relaxed);
        s.tasks.store(tasks, Relaxed);
        s.done.store(0, Relaxed);
        s.left.store(tasks, SeqCst);
        self.wake();
        let woken = s.ns() - start;
        s.take(None);
        let own = s.ns() - start;
        while s.done.load(Acquire) < tasks {
            spin_loop();
        }
        ([woken, own, s.ns() - start], s.first.iter().map(|f| f.load(Relaxed).saturating_sub(start)).collect())
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, SeqCst);
        self.workers.iter().for_each(|w| w.unpark());
    }
}

/// A call of the experts in `slots` as cpu::experts makes it: one list of tasks, every
/// expert's ROWS rows of gate and up with their activations, then down, which waits for its
/// expert's activations.
fn call(pool: &Pool, ram: &Ram, slots: &[usize], kernel: Kernel, s: usize, x: &[f32], act: &mut [f32], out: &mut [f32]) -> ([u64; 3], Vec<u64>) {
    let (act, out) = (act.as_mut_ptr() as usize, out.as_mut_ptr() as usize);
    let ready: Vec<AtomicUsize> = slots.iter().map(|_| AtomicUsize::new(0)).collect();
    let first = slots.len() * CHUNKS;
    pool.run(2 * first, &|task| {
        let (e, c) = if task < first { (task / CHUNKS, task % CHUNKS) } else { ((task - first) / CHUNKS, CHUNKS + (task - first) % CHUNKS) };
        if c >= CHUNKS {
            while ready[e].load(Acquire) < CHUNKS {
                spin_loop();
            }
        }
        unsafe { expert_task(ram, slots[e], c, kernel, s, x.as_ptr(), (act as *mut f32).add(e * FF), (out as *mut f32).add(e * D)) };
        if c < CHUNKS {
            ready[e].fetch_add(1, Release);
        }
    })
}

/// y = a + b x by least squares.
pub(crate) fn fit(samples: &[(f64, f64)]) -> (f64, f64) {
    let n = samples.len() as f64;
    let (sx, sy) = samples.iter().fold((0.0, 0.0), |(sx, sy), &(x, y)| (sx + x, sy + y));
    let (sxx, sxy) = samples.iter().fold((0.0, 0.0), |(sxx, sxy), &(x, y)| (sxx + (x - sx / n) * (x - sx / n), sxy + (x - sx / n) * (y - sy / n)));
    (sy / n - sxy / sxx * sx / n, sxy / sxx)
}

pub fn pool(gb: f64, gap_us: f64) {
    let ram = Ram::new((gb * 1e9) as usize);
    let (x, mut act, mut out) = (floats(D, 1), vec![0f32; 10 * FF], vec![0f32; 10 * D]);
    let order = ram.order(7);
    println!("calls of 1 to 10 experts from RAM as cpu::experts makes them, the caller spinning {gap_us:.0} us between two (the GPU's part of a layer); us at the median of 60 calls of each size");
    println!("{:<64} {:>9} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9}", "threads, and how a worker waits for the next call", "a call", "an expert", "of 5", "woken", "1st at", "last at", "own done", "workers");
    // (threads, ns a worker looks for a call before it sleeps, us before the call at which the caller wakes them or 0, kernel)
    let ways: Vec<(usize, u64, f64, usize)> = vec![
        (12, 0, 0.0, 0),
        (12, 0, 0.0, 0),
        (12, 50_000, 0.0, 0),
        (12, 400_000, 0.0, 0),
        (12, 2_000_000, 0.0, 0),
        (12, 200_000, 30.0, 0),
        (12, 200_000, 100.0, 0),
        (8, 0, 0.0, 0),
        (8, 2_000_000, 0.0, 0),
        (16, 0, 0.0, 0),
        (16, 2_000_000, 0.0, 0),
        (12, 2_000_000, 0.0, 5),
        (8, 2_000_000, 0.0, 5),
        (16, 2_000_000, 0.0, 5),
    ];
    let mut at = 0;
    for (threads, spin, lead, v) in ways {
        let pool = Pool::new(threads - 1);
        pool.shared.spin.store(spin, Relaxed);
        let (name, s, kernel) = VARIANTS[v];
        let (mut samples, mut of5) = (vec![], vec![]);
        for n in [5, 1, 2, 3, 4, 5, 6, 8, 10] {
            let mut times = vec![];
            for i in 0..70 {
                let t = Instant::now();
                let mut woke = lead == 0.0;
                while t.elapsed().as_secs_f64() * 1e6 < gap_us {
                    if !woke && t.elapsed().as_secs_f64() * 1e6 >= gap_us - lead {
                        pool.wake();
                        woke = true;
                    }
                    spin_loop();
                }
                let slots: Vec<usize> = (0..n).map(|j| order[(at + j) % order.len()]).collect();
                at += n;
                let got = call(&pool, &ram, &slots, kernel, s, &x, &mut act, &mut out);
                if i >= 10 {
                    times.push(got);
                }
            }
            samples.push((n as f64, median(&times.iter().map(|t| t.0[2] as f64 / 1e3).collect::<Vec<_>>())));
            if n == 5 {
                of5 = times;
            }
        }
        let (a, b) = fit(&samples[1..]);
        let col = |f: &dyn Fn(&([u64; 3], Vec<u64>)) -> f64| median(&of5.iter().map(f).collect::<Vec<_>>());
        let started = |t: &([u64; 3], Vec<u64>)| t.1.iter().filter(|&&f| f > 0).map(|&f| f as f64 / 1e3).collect::<Vec<f64>>();
        let way = format!("{threads}: {}{}, {name}", if spin == 0 { "sleeps at once".to_string() } else { format!("looks for {} us", spin / 1000) }, if lead > 0.0 { format!(", woken {lead:.0} us before") } else { String::new() });
        println!(
            "{way:<64} {a:>9.1} {b:>9.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>9.1}",
            col(&|t| t.0[2] as f64 / 1e3),
            col(&|t| t.0[0] as f64 / 1e3),
            col(&|t| started(t).into_iter().fold(f64::INFINITY, f64::min)),
            col(&|t| started(t).into_iter().fold(0.0, f64::max)),
            col(&|t| t.0[1] as f64 / 1e3),
            col(&|t| started(t).len() as f64),
        );
    }
}

/// Choosing a token from the vocabulary's logits, us a call at best of 200: the most likely one
/// by the fold as it was (`max_by` by `total_cmp`, kept here) and by sampling::most_likely; and
/// a draw at temperature 1 (Sampler::pick: the most likely, then the tokens within 25 of it),
/// beside its two passes over the vocabulary as they were. The logits are a model's in shape:
/// nearly all far below the best, one in a thousand within reach of it.
pub fn argmax() {
    use keyhole_engine::sampling::{most_likely, Sampler};
    const VOCAB: usize = 248_320;
    let mut r = Rng::new(9);
    let logits: Vec<f32> = (0..VOCAB).map(|i| -30.0 + 12.0 * r.unit() + if i % 997 == 0 { 30.0 * r.unit() } else { 0.0 }).collect();
    let best = |f: &mut dyn FnMut() -> u32| {
        let (mut least, mut got) = (f64::INFINITY, 0);
        for _ in 0..200 {
            let t0 = Instant::now();
            got = black_box(f());
            least = least.min(t0.elapsed().as_secs_f64());
        }
        (1e6 * least, got)
    };
    let fold = best(&mut || black_box(&logits).iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32);
    let new = best(&mut || most_likely(black_box(&logits)).0);
    assert_eq!(fold.1, new.1, "sampling::most_likely is not the fold's token");
    let floor = logits[new.1 as usize] as f64 - 25.0;
    let filter = best(&mut || black_box(&logits).iter().enumerate().filter(|(_, &l)| l as f64 >= floor).count() as u32);
    let mut sampler = Sampler::new(Some(1.0), None, None, 1);
    let draw = best(&mut || sampler.pick(black_box(&logits)));
    println!("the most likely of {VOCAB} logits, us a call at best of 200: the fold as it was {:.0}, sampling::most_likely {:.0}", fold.0, new.0);
    println!("a draw at temperature 1 among the {} within 25 of it: {:.0} in all; its two passes as they were: the fold {:.0}, the filter {:.0}", filter.1, draw.0, fold.0, filter.0);
}

/// A draw as the server makes it for Claude Code (temperature 1, top-p 0.95, top-k 20: the model file's), us
/// a call at best of 5, on each position of a run kept by `engine run --save` (qwen4.rs `Saved`), beside the
/// same draw without top-k, which weighs and sorts every token within 25 of the best as the top-k draw did
/// before results/qwen-served.md.
pub fn draws(saved: &std::path::Path) {
    use keyhole_engine::sampling::{most_likely, Sampler};
    let words: Vec<u32> = std::fs::read(saved).expect("a kept run").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let (p, w, v) = (words[0] as usize, words[1] as usize, words[2] as usize);
    let logits: Vec<f32> = words[3 + p + w..].iter().map(|&b| f32::from_bits(b)).collect();
    let best = |f: &mut dyn FnMut() -> u32| {
        let us = |_| {
            let t0 = Instant::now();
            black_box(f());
            1e6 * t0.elapsed().as_secs_f64()
        };
        (0..5).map(us).fold(f64::INFINITY, f64::min)
    };
    let (mut k20, mut whole, mut within) = (vec![], vec![], vec![]);
    for (i, l) in logits.chunks_exact(v).enumerate() {
        let floor = most_likely(l).1 as f64 - 25.0;
        within.push(l.iter().filter(|&&x| x as f64 >= floor).count());
        let mut s = Sampler::new(Some(1.0), Some(0.95), Some(20), i as u64);
        k20.push(best(&mut || s.pick(black_box(l))));
        let mut s = Sampler::new(Some(1.0), Some(0.95), None, i as u64);
        whole.push(best(&mut || s.pick(black_box(l))));
    }
    // The tokens the top-k draw takes, one draw a position from its own seed: the same with either
    // way of finding what it weighs (sampling.rs, KEYHOLE_PICK).
    let picks: u64 = logits.chunks_exact(v).enumerate().map(|(i, l)| (i as u64 + 1) * Sampler::new(Some(1.0), Some(0.95), Some(20), i as u64).pick(l) as u64).sum();
    println!("the top-k draws' tokens, summed by position: {picks}");
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let most = |x: &[f64]| x.iter().copied().fold(0.0, f64::max);
    println!("{} positions of {v} logits; within 25 of the best: {} to {}, {:.0} on average", within.len(), within.iter().min().unwrap(), within.iter().max().unwrap(), within.iter().sum::<usize>() as f64 / within.len() as f64);
    println!("a draw, us: with top-k 20 {:.0} on average, {:.0} at most; weighing and sorting all within 25 {:.0} on average, {:.0} at most", mean(&k20), most(&k20), mean(&whole), most(&whole));
}

/// `threads` threads reading the locked RAM over and over, each its own share, until `stop`:
/// the bytes they read go to `read`.
fn readers<'a>(s: &'a thread::Scope<'a, '_>, ram: &'a Ram, threads: usize, stop: &'a AtomicBool, read: &'a AtomicU64) {
    for i in 0..threads {
        s.spawn(move || {
            let (per, piece) = (ram.len / threads / 64 * 64, 4usize << 20);
            'reading: loop {
                for from in (0..per).step_by(piece) {
                    if stop.load(Relaxed) {
                        break 'reading;
                    }
                    let n = piece.min(per - from);
                    // Safety: within the thread's own share of the locked RAM.
                    black_box(unsafe { sum((ram.at + i * per + from) as *const u8, n, 0) });
                    read.fetch_add(n as u64, Relaxed);
                }
            }
        });
    }
}

/// `Ram` for the other parts of kbench (dmashare.rs): RAM set aside and locked as the store does.
pub(crate) struct RamReading(Ram);

impl RamReading {
    pub(crate) fn new(bytes: usize) -> RamReading {
        RamReading(Ram::new(bytes))
    }
}

/// `readers` on a `RamReading`.
pub(crate) fn readers_of<'a>(s: &'a thread::Scope<'a, '_>, ram: &'a RamReading, threads: usize, stop: &'a AtomicBool, read: &'a AtomicU64) {
    readers(s, &ram.0, threads, stop, read)
}

/// What the GPU can read of RAM over its own link while the CPU reads RAM as fast as it can:
/// `mb` MB that Vulkan set aside in RAM (gpu.host), copied into VRAM by the GPU, whole and in
/// pieces of one of an expert's matrices; alone, then beside 8 and 12 threads on `gb` GB of
/// locked RAM. The CPU's reads are bound by its die's link to the memory (63 GB/s), which the
/// GPU's reads do not pass through: if both rates hold side by side, an expert that the CPU
/// has no time for could reach VRAM during the CPU's part of a layer.
pub fn pcie(mb: usize, gb: f64) {
    use std::time::Duration;
    let gpu = keyhole_engine::gpu::Gpu::new().expect("a GPU");
    let bytes = (mb << 20) as u64;
    let (host, at) = gpu.host(bytes, false);
    // Safety: `at` is the host buffer's `bytes` bytes, mapped for the program's life.
    unsafe { std::ptr::write_bytes(at, 0x5a, bytes as usize) };
    let vram = gpu.storage(bytes);
    let pool = gpu.stamps(2);
    let copy = |piece: u64| {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        gpu.stamp(&mut enc, pool, 0, Some(2));
        for from in (0..bytes).step_by(piece as usize) {
            enc.copy_buffer_to_buffer(&host, from, &vram, from, piece.min(bytes - from));
        }
        gpu.stamp(&mut enc, pool, 1, None);
        gpu.queue.submit([enc.finish()]);
        gpu.wait();
        let at = gpu.stamped(pool, 2);
        (at[1] - at[0]) as f64 / 1e9
    };
    copy(bytes); // the first touch of both
    let ram = Ram::new((gb * 1e9) as usize);
    println!("{mb} MB of RAM copied into VRAM by the GPU, 6 times over, beside CPU threads reading {:.1} GB of locked RAM; GB/s, the GPU's at best and at the median", ram.len as f64 / 1e9);
    println!("{:>12} {:>22} {:>24} {:>18}", "CPU threads", "the GPU, one copy", "in pieces of 921,600", "the CPU meanwhile");
    for (threads, copies) in [(0usize, true), (8, true), (12, true), (8, false), (12, false)] {
        let (stop, read) = (AtomicBool::new(false), AtomicU64::new(0));
        let (mut whole, mut pieces, mut cpu) = (vec![0.0], vec![0.0], 0.0);
        thread::scope(|s| {
            readers(s, &ram, threads, &stop, &read);
            thread::sleep(Duration::from_millis(150)); // the readers at their rate
            let (t0, b0) = (Instant::now(), read.load(Relaxed));
            if copies {
                whole = (0..6).map(|_| copy(bytes)).collect();
                pieces = (0..6).map(|_| copy(MATRIX as u64)).collect();
            } else {
                thread::sleep(Duration::from_millis(400)); // the CPU's readers alone, the GPU idle
            }
            cpu = (read.load(Relaxed) - b0) as f64 / t0.elapsed().as_secs_f64() / 1e9;
            stop.store(true, Relaxed);
        });
        let gpu_rates = if copies { (gbs(&whole, bytes as usize), gbs(&pieces, bytes as usize)) } else { ("idle".to_string(), String::new()) };
        println!("{threads:>12} {:>22} {:>24} {:>18.1}", gpu_rates.0, gpu_rates.1, cpu);
    }
}

/// The engine's own cpu::experts_many in the shapes of a written pass's calls: N experts of one
/// layer (1 to 4), each taking M inputs (1, 2, 4, 8), taken at random among `gb` of the model's
/// experts in RAM, or (`hot`) the same N every call, whose bytes are then in the processor's
/// cache; the caller spinning `gap_us` between two, as it does while the GPU computes a layer. us
/// at the median of 150 calls a shape, and the bytes' rate.
pub fn calls(model: &std::path::Path, gb: f64, gap_us: f64, hot: bool) {
    use keyhole_engine::store::Store;
    let mut store = Store::open(model, (gb * 1e9) as usize, None).expect("the model's experts");
    let total = store.layers * store.experts;
    let held = store.slots.min(total) - 1;
    let ids: Vec<u32> = (0..held).map(|i| (i * (total / held)) as u32).collect();
    for chunk in ids.chunks(16) {
        store.get(chunk).expect("reading experts");
    }
    let mut by_layer: Vec<Vec<u32>> = vec![vec![]; store.layers];
    ids.iter().for_each(|&id| by_layer[id as usize / store.experts].push(id));
    let layers: Vec<usize> = (0..store.layers).filter(|&l| by_layer[l].len() >= 8).collect();
    println!("{held} experts in RAM{}; calls of N experts of one layer, M inputs each, {}, the caller spinning {gap_us:.0} us between two; us at the median of 150 calls a shape", if store.locked { ", locked" } else { ", NOT locked" }, if hot { "the same experts every call (in the cache)" } else { "at random" });
    println!("{:>2} {:>2} {:>8} {:>6}", "N", "M", "us", "GB/s");
    let x = floats(8 * store.cols, 1);
    let mut many = keyhole_engine::cpu::Many::default();
    let mut r = Rng::new(11);
    for n in [1, 2, 3, 4] {
        for m in [1, 2, 4, 8] {
            let (mut times, mut rates) = (vec![], vec![]);
            let same: Vec<(u32, Vec<usize>)> = by_layer[layers[0]][..n].iter().map(|&id| (id, (0..m).collect())).collect();
            for i in 0..160 {
                let t = Instant::now();
                while t.elapsed().as_secs_f64() * 1e6 < gap_us {
                    spin_loop();
                }
                let jobs = if hot {
                    same.clone()
                } else {
                    let l = layers[(r.next() % layers.len() as u64) as usize];
                    let mut jobs: Vec<(u32, Vec<usize>)> = vec![];
                    while jobs.len() < n {
                        let id = by_layer[l][(r.next() % by_layer[l].len() as u64) as usize];
                        if jobs.iter().all(|j| j.0 != id) {
                            jobs.push((id, (0..m).collect()));
                        }
                    }
                    jobs
                };
                let bytes: usize = jobs.iter().map(|j| (0..3).map(|p| store.matrix(j.0, p).len()).sum::<usize>()).sum();
                let t = Instant::now();
                keyhole_engine::cpu::experts_many(&store, &jobs, &x, &mut many);
                let us = t.elapsed().as_secs_f64() * 1e6;
                if i >= 10 {
                    times.push(us);
                    rates.push(bytes as f64 / us / 1e3);
                }
            }
            println!("{n:>2} {m:>2} {:>8.1} {:>6.1}", median(&times), median(&rates));
        }
    }
    black_box(&many.out);
}
