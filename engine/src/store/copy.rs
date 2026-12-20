//! One read of a matrix and what it puts in place; an expert copied from memory the GPU wrote; the other file
//! KEYHOLE_MIX reads experts from.

use super::readers::Page;
use super::{PAGE, PARTS};
use crate::gguf;
use crate::mxfp4::Format;
use std::fs::File;
use std::io;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
#[cfg(target_os = "linux")]
use super::SeekReadExt as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The room to try next when `now` bytes of the `asked` could not be locked: a GB less, down to three
/// quarters of what was asked. None when there is no less to try: the store then goes on unlocked.
pub(super) fn smaller(asked: usize, now: usize) -> Option<usize> {
    let less = now.checked_sub(1 << 30)?;
    (less > 0 && less >= asked / 4 * 3).then_some(less)
}

/// One unbuffered read of a matrix: `len` bytes at `offset`, both whole pages, of which the
/// matrix is bytes `skew..need` (a read that crosses the end of the file comes back short, but
/// never shorter than `need`). It goes to address `to`, as `form` says, for RAM slot `slot`. `queued`: when it
/// was pushed, for the log. `kind`: FRONT or HURRIED if something waits for it, 0 if it was read
/// ahead and nothing has asked since.
pub(super) struct Read {
    pub(super) offset: u64,
    pub(super) len: usize,
    pub(super) skew: usize,
    pub(super) need: usize,
    pub(super) to: usize,
    pub(super) slot: u32,
    pub(super) form: Form,
    pub(super) queued: u64,
    pub(super) kind: u64,
    /// With KEYHOLE_MIX (`Mix`): the same matrix read from the other file instead, in IQ4_NL, and
    /// widened into the bytes `skew..need` above: its offset, length, skew and need there.
    pub(super) other: Option<(u64, usize, usize, usize)>,
    /// A slot that keeps only its expert's pages (`Store::settle`), in a store that is locked: the pages this read
    /// fills were taken just now, and the thread that reads locks them first, which is when Windows makes them.
    pub(super) hold: bool,
}

/// KEYHOLE_MIX=OTHER.gguf, a file of the same model in another packing, and what KEYHOLE_MIX_TAKE
/// names of it, by commas: `fixed`, the tensors but the experts that the two files pack otherwise
/// (qwen4.rs), and `experts` (`Mix`). None unless KEYHOLE_MIX is set. For measuring how far each
/// part's packing moves the output (results/qwen-mixed.md); it changes nothing when unset.
pub fn mix() -> Option<(PathBuf, bool, bool)> {
    let path = std::env::var_os("KEYHOLE_MIX").filter(|p| !p.is_empty())?;
    let take = std::env::var("KEYHOLE_MIX_TAKE").unwrap_or_default();
    let words: Vec<&str> = take.split(',').map(str::trim).filter(|w| !w.is_empty()).collect();
    assert!(!words.is_empty() && words.iter().all(|w| ["fixed", "experts"].contains(w)), "KEYHOLE_MIX_TAKE names fixed, experts, or both by commas");
    Some((path.into(), words.contains(&"fixed"), words.contains(&"experts")))
}

/// KEYHOLE_MIX with `experts`: the run's file has Q8_0 experts and the other file IQ4_NL ones.
/// Every expert but those KEYHOLE_MIX_KEEP lists (a file of u32 ids, layer * experts + expert,
/// which stay the run's file's) is read from the other file and widened on its way into place
/// (mxfp4::widen): its weights are the other file's to the bit, and everything after the read is
/// the Q8_0 file's own path, its sizes and kernels.
pub(super) struct Mix {
    pub(super) path: PathBuf,         // the other file's that holds its experts
    pub(super) offsets: [Vec<u64>; 3], // there: each layer's gate, up and down tensor
    pub(super) stored: usize,         // there: bytes of one matrix
    pub(super) take: Vec<bool>,       // expert -> read from there
}

impl Mix {
    pub(super) fn open(other: &Path, format: Format, layers: usize, experts: usize, cols: usize, ff: usize) -> io::Result<Mix> {
        assert!(format == Format::Q8, "KEYHOLE_MIX widens IQ4_NL experts into a file whose experts are Q8_0");
        let g = gguf::read(other)?;
        let tensor = |l: usize, part: &str| {
            let name = format!("blk.{l}.ffn_{part}_exps.weight");
            g.tensors.get(&name).unwrap_or_else(|| panic!("KEYHOLE_MIX: the other file has no tensor {name}"))
        };
        let first = tensor(0, "gate");
        let offsets = PARTS.map(|part| {
            let dims = if part == "down" { [ff, cols, experts] } else { [cols, ff, experts] };
            let each = |l: usize| {
                let t = tensor(l, part);
                assert!(t.typ == gguf::IQ4_NL && t.dims == dims.map(|d| d as u64) && t.file == first.file, "KEYHOLE_MIX: the other file's blk.{l}.ffn_{part}_exps is not this model's in IQ4_NL");
                t.offset
            };
            (0..layers).map(each).collect::<Vec<_>>()
        });
        let mut take = vec![true; layers * experts];
        if let Some(keep) = std::env::var_os("KEYHOLE_MIX_KEEP").filter(|p| !p.is_empty()) {
            for id in std::fs::read(&keep)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize) {
                assert!(id < take.len(), "KEYHOLE_MIX_KEEP: expert {id} is not one of this model's {}", take.len());
                take[id] = false;
            }
        }
        let taken = take.iter().filter(|&&t| t).count();
        println!("KEYHOLE_MIX: {taken} experts of {} from {} (IQ4_NL, widened to Q8_0), {} of this file's", take.len(), other.display(), take.len() - taken);
        Ok(Mix { path: first.file.clone(), offsets, stored: ff * Format::Iq4nl.row_bytes(cols), take })
    }
}

/// An expert whose bytes come from memory the caller had the GPU copy them into, not from the
/// file (`Store::prefetch_from`): its slot, where its three matrices are, each split as VRAM
/// holds them (kernels::pack_expert), and how many of their blocks are in place, the gate's first.
pub(super) struct Copy {
    pub(super) slot: u32,
    pub(super) from: *const u8,
    pub(super) done: usize,
}

/// Nanoseconds since `t0`.
pub(super) fn ns(t0: Instant) -> u64 {
    t0.elapsed().as_nanos() as u64
}

/// What a read puts at its address.
#[derive(Clone, Copy)]
pub(super) enum Form {
    /// The pages as read, straight into place.
    File,
    /// The matrix in the 3-bit form (Format::pack3, each code to its level's number), from the thread's own buffer.
    Small([u8; 16]),
}

/// Carries out one read in a reader thread: into place, or into `own` and from there in its form.
pub(super) fn carry_out(file: &File, other: Option<&File>, format: Format, job: &Read, own: &mut Vec<Page>, narrow: &mut Vec<Page>) -> io::Result<()> {
    let direct = matches!(job.form, Form::File);
    if !direct && own.len() * PAGE < job.len {
        *own = (0..job.len / PAGE).map(|_| Page([0; PAGE])).collect();
    }
    // Safety: Store::fill hands every job its own region and reuses it only after the report;
    // `own` is this thread's and at least job.len long.
    // Safety: the job's own pages, taken by `Store::settle` before the job was queued.
    if job.hold && direct && unsafe { super::VirtualLock(job.to as *mut u8, job.len) } == 0 {
        super::LOCK_LOST.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let to = unsafe { std::slice::from_raw_parts_mut(if direct { job.to as *mut u8 } else { own.as_mut_ptr() as *mut u8 }, job.len) };
    let n = match (job.other, other) {
        // KEYHOLE_MIX: the other file's IQ4_NL matrix into this thread's `narrow`, then widened
        // to where this file's would have been.
        (Some((offset, len, skew, need)), Some(other)) => {
            if narrow.len() * PAGE < len {
                *narrow = (0..len / PAGE).map(|_| Page([0; PAGE])).collect();
            }
            // Safety: `narrow` is this thread's and at least len long.
            let bytes = unsafe { std::slice::from_raw_parts_mut(narrow.as_mut_ptr() as *mut u8, len) };
            let n = other.seek_read(bytes, offset)?;
            if n < need {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("{n} of {need} bytes at {offset} of the other file")));
            }
            crate::mxfp4::widen(&bytes[skew..need], &mut to[job.skew..job.need]);
            job.need
        }
        _ => file.seek_read(to, job.offset)?,
    };
    if n < job.need {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("{n} of {} bytes at {}", job.need, job.offset)));
    }
    if let Form::Small(number) = job.form {
        let matrix = &to[job.skew..job.need];
        let blocks = matrix.len() / (format.head() + format.body());
        // Safety: the slot's region, which this job alone writes, holds the 3-bit form from its first byte.
        format.pack3(matrix, &number, unsafe { std::slice::from_raw_parts_mut(job.to as *mut u8, blocks * (format.head() + 12)) });
    }
    crate::gpu::wrote_host(); // the CPU's writes, seen by a copy the GPU makes of this memory
    Ok(())
}
