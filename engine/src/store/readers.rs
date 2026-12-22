//! The reader threads: each with its own unbuffered handle on the file, taking reads from one line.

use super::copy::{carry_out, ns, Read};
use crate::mxfp4::Format;
use super::PAGE;
use std::collections::VecDeque;
use std::io;
use std::path::Path;
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// Reads the drive is given at once. Qwen's file, a matrix of 0.92 MB a read (`ssdprobe rawN`, 2026-11-27): alone
/// 1.15 GB/s and 0.80 ms a read; 3 in flight 3.14 and 0.88; 5, 3.93 and 1.17; 8, 4.4 to 4.7 and 1.6 to 1.7; 12 to
/// 32, 4.8 (2.3 ms a read at 12). The rate needs the depth and a read's time grows with it: fewer in flight
/// starve what is read ahead, more give nothing (results/qwen-served.md, "What a read that a token waits for costs").
const READERS: usize = 8;

/// A read's kind: pushed at the front of the line; moved there later (`hurry`); and, in the log
/// only, reported while the main thread waited for its slot (`wait_for`).
const FRONT: u64 = 1;
const HURRIED: u64 = 2;
pub(super) const WAITED: u64 = 4;
/// And read behind what is waited for: no thread takes it while the line is held (`Readers::hold`).
pub(super) const BEHIND: u64 = 8;

/// A finished read's slot, result, and when it was queued, taken by a thread and done, its kind,
/// and the bytes of its matrix.
type Report = (u32, io::Result<()>, [u64; 5]);

/// Blocking reads at a queue depth: each thread has its own unbuffered handle, because
/// Windows serializes the reads made through one synchronous handle. Each finished read
/// reports its slot.
pub(super) struct Readers {
    line: Arc<(Mutex<Line>, Condvar)>,
    pub(super) done: Receiver<Report>,
    pub(super) drive: Arc<Mutex<Drive>>,
}

/// What the drive has given the reader threads since the store opened: the bytes of their matrices, and the time
/// in which at least one read was in a thread's hands (`busy`; `flying` of them now, the first since `since`), in
/// ns from the store's `t0`. Bytes over that time is the rate "while reading" that ssdprobe/ssdlog.py reckons from
/// KEYHOLE_SSD_LOG, kept here without a log: `Store::loaded` says it.
#[derive(Default)]
pub(super) struct Drive {
    flying: usize,
    since: u64,
    pub(super) busy: u64,
    pub(super) bytes: u64,
}

impl Drive {
    /// A read is taken: returns when, read under the lock so that every thread's times are in one order.
    fn take(&mut self, t0: Instant) -> u64 {
        let now = ns(t0);
        if self.flying == 0 {
            self.since = now;
        }
        self.flying += 1;
        now
    }

    /// A read of `bytes` is done (0 if it failed): returns when.
    fn done(&mut self, t0: Instant, bytes: u64) -> u64 {
        let now = ns(t0);
        self.flying -= 1;
        self.bytes += bytes;
        if self.flying == 0 {
            self.busy += now.saturating_sub(self.since);
        }
        now
    }
}

/// The reads no thread has taken yet, in the order they will be taken, and whether the
/// store is gone. The lock is held only to push, take or reorder, never while a thread reads.
struct Line {
    waiting: VecDeque<Read>,
    closed: bool,
    held: bool, // the reads of kind BEHIND stay in the line
}

impl Line {
    /// The next read a thread may take.
    fn next(&mut self) -> Option<Read> {
        match self.held {
            true => self.waiting.iter().position(|r| r.kind & BEHIND == 0).and_then(|at| self.waiting.remove(at)),
            false => self.waiting.pop_front(),
        }
    }
}

#[repr(C, align(4096))]
pub(super) struct Page(pub(super) [u8; PAGE]);

impl Readers {
    pub(super) fn new(path: &Path, other: Option<&Path>, format: Format, t0: Instant) -> io::Result<Readers> {
        let line = Arc::new((Mutex::new(Line { waiting: VecDeque::new(), closed: false, held: false }), Condvar::new()));
        let (report, done) = channel();
        let drive = Arc::new(Mutex::new(Drive::default()));
        let open = |path: &Path| super::open_unbuffered(path);
        for _ in 0..READERS {
            let file = open(path)?;
            let other = other.map(open).transpose()?; // KEYHOLE_MIX's other file
            let (line, report, drive) = (line.clone(), report.clone(), drive.clone());
            let (mut own, mut narrow) = (vec![], vec![]); // where a read that is converted lands first; one widened, before that
            std::thread::spawn(move || loop {
                let job = {
                    let (lock, wake) = &*line;
                    let mut line = lock.lock().unwrap();
                    loop {
                        if let Some(job) = line.next() {
                            break job;
                        }
                        if line.closed {
                            return;
                        }
                        line = wake.wait(line).unwrap();
                    }
                };
                let started = drive.lock().unwrap().take(t0);
                let result = carry_out(&file, other.as_ref(), format, &job, &mut own, &mut narrow);
                let bytes = (job.need - job.skew) as u64;
                let ended = drive.lock().unwrap().done(t0, if result.is_ok() { bytes } else { 0 });
                if report.send((job.slot, result, [job.queued, started, ended, job.kind, bytes])).is_err() {
                    return;
                }
            });
        }
        Ok(Readers { line, done, drive })
    }

    /// Queues reads at the back of the line, or in their own order at the front.
    pub(super) fn push(&self, reads: [Read; 3], front: bool) {
        let (lock, wake) = &*self.line;
        let mut line = lock.lock().unwrap();
        if front {
            reads.into_iter().rev().for_each(|r| line.waiting.push_front(Read { kind: FRONT, ..r }));
        } else {
            line.waiting.extend(reads);
        }
        drop(line);
        wake.notify_all();
    }

    /// From now on the threads leave the reads of kind BEHIND in the line, or take them again.
    pub(super) fn hold(&self, on: bool) {
        let (lock, wake) = &*self.line;
        if std::mem::replace(&mut lock.lock().unwrap().held, on) && !on {
            wake.notify_all();
        }
    }

    /// Moves the reads into these slots that no thread has taken yet to the front of the line,
    /// keeping their order. Returns how many it moved.
    pub(super) fn hurry(&self, slots: &[u32]) -> usize {
        let mut line = self.line.0.lock().unwrap();
        let (mut first, rest): (VecDeque<Read>, VecDeque<Read>) = std::mem::take(&mut line.waiting).into_iter().partition(|r| slots.contains(&r.slot));
        let moved = first.len();
        first.iter_mut().filter(|r| r.kind & FRONT == 0).for_each(|r| r.kind = HURRIED);
        first.extend(rest);
        line.waiting = first;
        if line.held {
            self.line.1.notify_all(); // a thread may sleep beside reads that were held
        }
        moved
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        self.line.0.lock().unwrap().closed = true;
        self.line.1.notify_all();
    }
}
