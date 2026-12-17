//! A conversation's context parked in RAM and taken back (`park`, `unpark`): for a server whose
//! clients interleave two conversations, which would else read each other's whole prompt again
//! at every switch. A real Claude Code session on the 35B had two conversations taking turns that
//! differed at token 11, before the system text's checkpoint (`Stay::Start`): 14 reads from zero,
//! 433 s of its 585 s of prompt reading (results/park.md).
//!
//! What a context is, beside the tokens the caller holds: every attention layer's keys and values
//! of positions 0..pos (from byte 0 of the shared buffers, `key_bytes` a position), the indexer's
//! pooled keys of their blocks, the drafting head's own cache likewise, and what a checkpoint
//! carries at `pos` (`carried`: the recurrent layers' state, the n-gram history, the block's raw
//! keys, the head's residual). Parking copies those bytes into RAM; taking it back copies the
//! very same bytes into the same places, so the positions after it compute what they would have
//! computed had the conversation never left: exact, a stronger guarantee than reading the prompt
//! again, which is exact only where it is read in the same pieces. Parking leaves the context as it
//! is: the caller goes back to what the next prompt shares with it (`rewind`), as without parking.
//! The checkpoints past that place go with the parked context, so that it can still go back a little
//! within itself when it is taken back (a reply's held-back newline), and those up to it stay.
//!
//! The parked bytes are in the process's own pageable memory (`Vec<u8>`), not in memory the GPU sees:
//! pinned buffers count against Windows' budget of RAM shared with the GPU (about half of it), which the
//! store and the scratch already take, and a served session of 3.7 GB parked that way failed its next
//! submission ("Not enough memory left", results/park.md). They go through one staging buffer of STAGE
//! bytes each way.
//!
//! Not parked: a context that has seen a picture since the load (the rotary table's rows then follow the
//! pictures' places, which the other conversation overwrites), and the never-waiting mode (its `restart`
//! puts VRAM back to the switch). `park_refused` says which.
//!
//! With KEYHOLE_KVRAM a context that has not passed the cache's rows has every position's keys and values
//! at its own row of the shared buffers, as without the switch (kvram.rs), so it is parked and taken back
//! as one without it, and one that goes past them later puts the cache in use as any does
//! (`KvRam::spill`). A context past them holds its blocks in the cache's slots, which are the shared
//! buffers' rows up to the cache's, and in its pools in RAM: it parks those rows, every buffer of the cache's
//! that says where each block is and which slot goes next (`KvRam::parts`), and of the pools the slots below
//! the highest any block of it is in (`pool_used`). Taken back, the same bytes go to the same places and the
//! cache is in use again (`KvRam::taken_back_past`): the blocks are where they were, and so are the bits.
//! Taking back first puts the engine where its context starts again (`reset`, which takes the cache out of use).

use super::keep::{goes_on_from, Checkpoint};
use super::*;

/// A context parked in RAM (`Qwen4::park`).
pub struct Parked {
    /// Its positions: the next token was at this one.
    pub pos: usize,
    before: [Option<u32>; 2],
    /// Every part's bytes end to end in the order `parts` gives them: what `carried` holds at `pos`, the
    /// buffers filed by position up to `pos`, with KEYHOLE_KVRAM's cache in use its parts, then each
    /// checkpoint's state.
    bytes_held: Vec<u8>,
    /// With KEYHOLE_KVRAM's cache in use when it was parked: the pools' slots it took of them (`KvRam::parts`).
    past: Option<usize>,
    checkpoints: Vec<(usize, [Option<u32>; 2], u64)>, // each checkpoint kept: its place, n-gram tokens, state's bytes
    pinned: [Option<usize>; keep::STAYS],
    /// The RAM it takes.
    pub bytes: u64,
}

impl Parked {
    /// Where it would go on from, taken back, for a prompt that shares its first `shared` tokens (`goes_on_from`). Parked
    /// for a prompt that kept a part of it, it left the checkpoints of that part with the context (`Qwen4::park`): a
    /// prompt that shares no more than that part is read whole with it, however many tokens they share.
    pub fn goes_on_from(&self, shared: usize) -> usize {
        goes_on_from(self.checkpoints.iter().map(|c| c.0), self.pos, shared)
    }
}

/// The staging buffer's bytes through which parked bytes go, each way.
const STAGE: u64 = 64 << 20;

/// Why no context can be parked or taken back, or None: a picture seen since the load (`turned`: the
/// rotary table's rows follow the pictures' places from then on, for good), the never-waiting mode
/// (`no_wait`: its `restart` puts VRAM back to the switch).
pub(super) fn refused(turned: bool, no_wait: bool) -> Option<&'static str> {
    if turned {
        Some("a picture has been seen since the load")
    } else if no_wait {
        Some("the never-waiting mode")
    } else {
        None
    }
}

/// Copies `n` bytes, off Windows on the CPU pool's threads: on a Ryzen 9 5950X under Linux a park copied on one thread,
/// into memory whose every 4 KB page it touched first, at 1.7 GB/s, and took 0.41 s for 0.13 on the pool. On Windows one
/// thread copies: on the reference PC the pool took a third off the switches and the reads right after them lost as much
/// again (results/park.md).
///
/// # Safety
/// As `std::ptr::copy_nonoverlapping`: `n` bytes to read at `from` and to write at `to`, apart.
unsafe fn copy(from: *const u8, to: *mut u8, n: usize) {
    if cfg!(windows) {
        return unsafe { std::ptr::copy_nonoverlapping(from, to, n) };
    }
    const PIECE: usize = 2 << 20;
    let (from, to) = (from as usize, to as usize);
    crate::cpu::run(n.div_ceil(PIECE), &|i| {
        let at = i * PIECE;
        // Safety: the caller's, each task its own piece.
        unsafe { std::ptr::copy_nonoverlapping((from + at) as *const u8, (to + at) as *mut u8, PIECE.min(n - at)) };
    });
}

/// Asks for pages of 2 MB for the room of `v`, where the system has them (a hint: refused, nothing changes).
fn huge(v: &mut Vec<u8>) {
    #[cfg(target_os = "linux")]
    {
        const PAGE: usize = 2 << 20;
        let (from, to) = ((v.as_ptr() as usize).next_multiple_of(PAGE), (v.as_ptr() as usize + v.capacity()) / PAGE * PAGE);
        if from < to {
            // Safety: whole pages inside the vector's own room.
            unsafe { libc::madvise(from as *mut libc::c_void, to - from, libc::MADV_HUGEPAGE) };
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = v;
}

impl Qwen4 {
    /// Why the context cannot be parked or taken back now, or None (`refused`). `park` and `unpark`
    /// check it themselves: neither changes anything where it says why.
    pub fn park_refused(&self) -> Option<&'static str> {
        refused(self.turned, self.no_wait)
    }

    /// With KEYHOLE_KVRAM's cache in use, the pools' slots a park of the context takes of them: one past the
    /// highest slot any block of it is in by the tables (read back), each pool's slots being given from the
    /// lowest; None where the cache is not in use.
    fn pool_used(&self) -> Option<usize> {
        let kv = self.kvram.as_ref().filter(|kv| kv.past)?;
        let mut words = Vec::new();
        self.read_out(&kv.tables().into_iter().map(|t| (t, 0, t.size())).collect::<Vec<_>>(), &mut words);
        const POOL: u32 = 0x4000_0000; // in a table: the block's slot in the pool follows (qwen4_kernels/kvram.rs)
        let slot = |w: &[u8]| u32::from_le_bytes(w.try_into().expect("a word"));
        Some(words.chunks_exact(4).map(slot).filter(|&e| e != NONE && e & POOL != 0).map(|e| (e & !POOL) as usize + 1).max().unwrap_or(0))
    }

    /// The parts of KEYHOLE_KVRAM's cache a context past its rows parks, by `pool_used`.
    fn cache_parts(&self, past: Option<usize>) -> Vec<(&Buffer, u64, u64)> {
        match (&self.kvram, past) {
            (Some(kv), Some(used)) => kv.parts(used),
            _ => vec![],
        }
    }

    /// The buffers filed by position that a context of `pos` positions has written, each with the
    /// bytes from 0 that are its: the attention layers' keys and values, their pooled keys (a row
    /// of 128 a block of four, the last block's too where it is not whole), and the head's cache
    /// likewise, its raw keys where it files them whole (`keep::head_ring`).
    fn filed_upto(&self, pos: usize) -> Vec<(&Buffer, u64)> {
        let (keys, blocks) = (pos as u64 * self.key_bytes as u64, pos.div_ceil(4) as u64 * RAW_KEY);
        // With KEYHOLE_KVRAM's cache in use the shared buffers hold the cache's slots up to its rows, and no more.
        let rows = self.kvram.as_ref().filter(|kv| kv.past).map_or(keys, |kv| kv.cap() as u64 * self.key_bytes as u64);
        let mut filed: Vec<(&Buffer, u64)> = self.filed.iter().map(|b| (b, rows)).chain(self.pooled.iter().map(|b| (b, blocks))).collect();
        if let Some(head) = &self.head {
            filed.extend([(&head.state[0], keys), (&head.state[1], keys), (&head.state[3], blocks)]);
            if head.state[2].size() != self.raw_ring as u64 * RAW_KEY {
                filed.push((&head.state[2], (pos.next_multiple_of(4) as u64 * RAW_KEY).min(head.state[2].size())));
            }
        }
        filed.retain(|&(_, bytes)| bytes > 0);
        filed
    }

    /// The bytes a park of the context now would take in RAM, with its checkpoints past `shared`.
    pub fn park_bytes(&self, shared: usize) -> u64 {
        let state: u64 = self.carried(0).map(|(_, one, _, _)| one).sum();
        let filed: u64 = self.filed_upto(self.pos).iter().map(|&(_, b)| b).sum();
        let cache: u64 = self.cache_parts(self.pool_used()).iter().map(|&(_, _, b)| b).sum();
        state + filed + cache + self.checkpoints.iter().filter(|c| c.pos > shared).map(|c| c.size()).sum::<u64>()
    }

    /// The staging buffer of STAGE bytes for copies out (`read`, memory the CPU caches) or in, made the first time
    /// and kept: `Gpu::host`'s memory is never freed.
    fn stage(&self, read: bool) -> (&Buffer, *mut u8) {
        let (buffer, at) = self.stages[read as usize].get_or_init(|| {
            let (buffer, at) = self.gpu.host(STAGE, read);
            (buffer, at as usize)
        });
        (buffer, *at as *mut u8)
    }

    /// Copies `parts` (a buffer, the offset in it, the bytes) out of GPU-visible memory into `out`, in their
    /// order, through a staging buffer of STAGE bytes: each chunk copied by the GPU and waited for.
    fn read_out(&self, parts: &[(&Buffer, u64, u64)], out: &mut Vec<u8>) {
        let (stage, at) = self.stage(true);
        for &(buffer, from, bytes) in parts {
            let mut done = 0;
            while done < bytes {
                let n = (bytes - done).min(STAGE);
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(buffer, from + done, stage, 0, n);
                self.gpu.submit([enc.finish()]);
                self.gpu.wait();
                let (len, n) = (out.len(), n as usize);
                out.reserve(n);
                // Safety: `n` bytes of the staging buffer, which the GPU has written (waited for), into the room just made.
                unsafe {
                    copy(at, out.as_mut_ptr().add(len), n);
                    out.set_len(len + n);
                }
                let n = n as u64;
                done += n;
            }
        }
    }

    /// The reverse of `read_out`: `parts` filled from `bytes` in their order.
    fn write_in(&self, parts: &[(&Buffer, u64, u64)], bytes: &[u8]) {
        let (stage, at) = self.stage(false);
        let mut taken = 0usize;
        for &(buffer, to, size) in parts {
            let mut done = 0;
            while done < size {
                let n = (size - done).min(STAGE);
                // The slice's bounds are checked: a parked context shorter than its places panics here, before a copy.
                let from = &bytes[taken..taken + n as usize];
                unsafe { copy(from.as_ptr(), at, from.len()) };
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(stage, 0, buffer, to + done, n);
                self.gpu.submit([enc.finish()]);
                self.gpu.wait();
                (done, taken) = (done + n, taken + n as usize);
            }
        }
        assert!(taken == bytes.len(), "a parked context of another size");
    }

    /// Copies the context into RAM and gives it, with its checkpoints past `shared` (the positions
    /// the next prompt keeps, which stay the context's own; the memory of those that leave goes back
    /// to the engine's spare); the context is otherwise as it was. None, and nothing changed, where
    /// `park_refused` says why, or where the RAM for it is not there (`Vec::try_reserve`). Waits for
    /// the GPU: what was submitted before is in the copy.
    pub fn park(&mut self, shared: usize) -> Option<Parked> {
        if self.park_refused().is_some() {
            return None;
        }
        let pos = self.pos;
        let mut held = Vec::new();
        held.try_reserve_exact(self.park_bytes(shared) as usize).ok()?;
        huge(&mut held);
        self.gpu.wait();
        let past = self.pool_used();
        let after = self.checkpoints.iter().position(|c| c.pos > shared).unwrap_or(self.checkpoints.len());
        let leaving: Vec<(usize, [Option<u32>; 2], Buffer)> = self.checkpoints.split_off(after).into_iter().map(|c| c.parts()).collect();
        {
            let mut parts: Vec<(&Buffer, u64, u64)> = self.carried(pos).map(|(buffer, one, from, _)| (buffer, from, one)).collect();
            parts.extend(self.filed_upto(pos).into_iter().map(|(buffer, bytes)| (buffer, 0, bytes)));
            parts.extend(self.cache_parts(past));
            parts.extend(leaving.iter().map(|(_, _, state)| (state, 0, state.size())));
            self.read_out(&parts, &mut held);
        }
        let checkpoints = leaving.iter().map(|(p, b, state)| (*p, *b, state.size())).collect::<Vec<_>>();
        self.spare.extend(leaving.into_iter().map(|(_, _, state)| state));
        let pinned = self.pinned.map(|stay| stay.filter(|&p| checkpoints.iter().any(|c| c.0 == p)));
        self.pinned = self.pinned.map(|stay| stay.filter(|&p| p <= shared));
        let bytes = held.len() as u64;
        Some(Parked { pos, before: self.before, bytes_held: held, past, checkpoints, pinned, bytes })
    }

    /// Takes back a parked context, whatever the engine holds now (it is forgotten, as by
    /// `reset`): its keys' room is made in VRAM (`make_room`), its bytes go back where they were,
    /// and the sequence goes on from `parked.pos` with the checkpoints it had. `tokens`: the
    /// context's tokens, for the drafts copied from it (lookup.rs). Err where `park_refused`
    /// says why, the context then as it was.
    pub fn unpark(&mut self, parked: Parked, tokens: &[u32]) -> io::Result<()> {
        if let Some(why) = self.park_refused() {
            return Err(io::Error::other(format!("a parked context cannot be taken back: {why}")));
        }
        assert!(tokens.len() == parked.pos, "the parked context's tokens");
        // What written tokens used (`written`, which ranks a piece's trades) is the engine's, not the
        // conversation's: `reset` would put it back to the warm-up's, and the replies after a switch
        // then wrote 50 to 81 tok/s where they wrote 96 to 158 without parking (results/park.md).
        let written = self.written.clone();
        self.reset();
        self.written.copy_from_slice(&written);
        // Room for its positions, as a run to there makes it; from position 0 that would first
        // bring back the experts a longer context had sent away (`come_back`), so not from 0.
        self.pos = parked.pos;
        // Past KEYHOLE_KVRAM's rows the cache is in use again before the room is made, which then stops at the
        // rows and puts nothing in its buffers: their parked bytes give each of them.
        if let (Some(kv), Some(_)) = (self.kvram.as_mut(), parked.past) {
            kv.taken_back_past();
        }
        self.make_room(parked.pos)?;
        // Its checkpoints' memory: the spare's, of their size, or new.
        let states: Vec<Buffer> = parked.checkpoints.iter().map(|&(_, _, size)| match self.spare.iter().position(|s| s.size() == size) {
            Some(i) => self.spare.swap_remove(i),
            None => self.gpu.host(size, false).0,
        }).collect();
        self.gpu.wait();
        {
            // Each buffer's first copy gets the parked state, as `rewind` puts a checkpoint's.
            let mut parts: Vec<(&Buffer, u64, u64)> = self.carried(parked.pos).map(|(buffer, one, _, to)| (buffer, to, one)).collect();
            parts.extend(self.filed_upto(parked.pos).into_iter().map(|(buffer, bytes)| (buffer, 0, bytes)));
            parts.extend(self.cache_parts(parked.past));
            parts.extend(states.iter().map(|s| (s, 0, s.size())));
            self.write_in(&parts, &parked.bytes_held);
        }
        (self.before, self.ring, self.guess, self.broken) = (parked.before, 0, None, false);
        self.checkpoints = parked.checkpoints.iter().zip(states).map(|(&(pos, before, _), state)| Checkpoint::from_parts(pos, before, state)).collect();
        self.pinned = parked.pinned;
        if let Some(lookup) = &mut self.lookup {
            lookup.put(0, tokens);
        }
        Ok(())
    }
}

