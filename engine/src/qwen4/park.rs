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
//! Not parked: a context with KEYHOLE_KVRAM (its old positions live in its own pools), one that
//! has seen a picture since the load (the rotary table's rows then follow the pictures' places,
//! which the other conversation overwrites), and the never-waiting mode (its `restart` puts
//! VRAM back to the switch). `park_refused` says which.

use super::keep::Checkpoint;
use super::*;

/// A context parked in RAM (`Qwen4::park`).
pub struct Parked {
    /// Its positions: the next token was at this one.
    pub pos: usize,
    before: [Option<u32>; 2],
    /// Every part's bytes end to end in the order `parts` gives them: what `carried` holds at `pos`, the
    /// buffers filed by position up to `pos`, then each checkpoint's state.
    bytes_held: Vec<u8>,
    checkpoints: Vec<(usize, [Option<u32>; 2], u64)>, // each checkpoint kept: its place, n-gram tokens, state's bytes
    pinned: [Option<usize>; 2],
    /// The RAM it takes.
    pub bytes: u64,
}

/// The staging buffer's bytes through which parked bytes go, each way.
const STAGE: u64 = 64 << 20;

/// Why no context can be parked or taken back, or None: KEYHOLE_KVRAM (`kvram`: its old positions
/// live in its own pools, which parking does not copy), a picture seen since the load (`turned`: the
/// rotary table's rows follow the pictures' places from then on, for good), the never-waiting mode
/// (`no_wait`: its `restart` puts VRAM back to the switch).
pub(super) fn refused(kvram: bool, turned: bool, no_wait: bool) -> Option<&'static str> {
    if kvram {
        Some("KEYHOLE_KVRAM keeps old positions in its own pools")
    } else if turned {
        Some("a picture has been seen since the load")
    } else if no_wait {
        Some("the never-waiting mode")
    } else {
        None
    }
}

impl Qwen4 {
    /// Why the context cannot be parked or taken back now, or None (`refused`). `park` and `unpark`
    /// check it themselves: neither changes anything where it says why.
    pub fn park_refused(&self) -> Option<&'static str> {
        refused(self.kvram.is_some(), self.turned, self.no_wait)
    }

    /// The buffers filed by position that a context of `pos` positions has written, each with the
    /// bytes from 0 that are its: the attention layers' keys and values, their pooled keys (a row
    /// of 128 a block of four, the last block's too where it is not whole), and the head's cache
    /// likewise, its raw keys where it files them whole (`keep::head_ring`).
    fn filed_upto(&self, pos: usize) -> Vec<(&Buffer, u64)> {
        let (keys, blocks) = (pos as u64 * self.key_bytes as u64, pos.div_ceil(4) as u64 * RAW_KEY);
        let mut filed: Vec<(&Buffer, u64)> = self.filed.iter().map(|b| (b, keys)).chain(self.pooled.iter().map(|b| (b, blocks))).collect();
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
        state + filed + self.checkpoints.iter().filter(|c| c.pos > shared).map(|c| c.size()).sum::<u64>()
    }

    /// Copies `parts` (a buffer, the offset in it, the bytes) out of GPU-visible memory into `out`, in their
    /// order, through a staging buffer of STAGE bytes: each chunk copied by the GPU and waited for.
    fn read_out(&self, parts: &[(&Buffer, u64, u64)], out: &mut Vec<u8>) {
        let (stage, at) = self.gpu.host(STAGE, true);
        for &(buffer, from, bytes) in parts {
            let mut done = 0;
            while done < bytes {
                let n = (bytes - done).min(STAGE);
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(buffer, from + done, &stage, 0, n);
                self.gpu.submit([enc.finish()]);
                self.gpu.wait();
                out.extend_from_slice(unsafe { std::slice::from_raw_parts(at, n as usize) });
                done += n;
            }
        }
    }

    /// The reverse of `read_out`: `parts` filled from `bytes` in their order.
    fn write_in(&self, parts: &[(&Buffer, u64, u64)], bytes: &[u8]) {
        let (stage, at) = self.gpu.host(STAGE, false);
        let mut taken = 0usize;
        for &(buffer, to, size) in parts {
            let mut done = 0;
            while done < size {
                let n = (size - done).min(STAGE);
                // The slice's bounds are checked: a parked context shorter than its places panics here, before a copy.
                let from = &bytes[taken..taken + n as usize];
                unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), at, from.len()) };
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(&stage, 0, buffer, to + done, n);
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
        self.gpu.wait();
        let after = self.checkpoints.iter().position(|c| c.pos > shared).unwrap_or(self.checkpoints.len());
        let leaving: Vec<(usize, [Option<u32>; 2], Buffer)> = self.checkpoints.split_off(after).into_iter().map(|c| c.parts()).collect();
        {
            let mut parts: Vec<(&Buffer, u64, u64)> = self.carried(pos).map(|(buffer, one, from, _)| (buffer, from, one)).collect();
            parts.extend(self.filed_upto(pos).into_iter().map(|(buffer, bytes)| (buffer, 0, bytes)));
            parts.extend(leaving.iter().map(|(_, _, state)| (state, 0, state.size())));
            self.read_out(&parts, &mut held);
        }
        let checkpoints = leaving.iter().map(|(p, b, state)| (*p, *b, state.size())).collect::<Vec<_>>();
        self.spare.extend(leaving.into_iter().map(|(_, _, state)| state));
        let pinned = self.pinned.map(|stay| stay.filter(|&p| checkpoints.iter().any(|c| c.0 == p)));
        self.pinned = self.pinned.map(|stay| stay.filter(|&p| p <= shared));
        let bytes = held.len() as u64;
        Some(Parked { pos, before: self.before, bytes_held: held, checkpoints, pinned, bytes })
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

