//! A conversation's context parked in RAM and taken back (`park`, `unpark`): for a server whose
//! clients interleave two conversations, which would else read each other's whole prompt again
//! at every switch. A real Claude Code session on the 35B had two conversations taking turns that
//! differed at token 11, before the system text's checkpoint (`Stay::Start`): 14 reads from zero,
//! 433 s of its 585 s of prompt reading (the user's `results/cache/code.log`, 2026-12-10).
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
    state: Buffer,      // what `carried` holds at `pos`, as a checkpoint keeps it
    parts: Vec<Buffer>, // in RAM, the bytes of `filed(pos)`, in its order
    checkpoints: Vec<Checkpoint>,
    pinned: [Option<usize>; 2],
    /// The RAM it takes.
    pub bytes: u64,
}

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

    /// Copies the context into RAM and gives it, with its checkpoints past `shared` (the positions
    /// the next prompt keeps, which stay the context's own); the context is otherwise as it was.
    /// None, and nothing changed, where `park_refused` says why. The copies are submitted and not
    /// waited for: whatever runs next comes after them on the queue, and `unpark`'s copies back
    /// come after them too.
    pub fn park(&mut self, shared: usize) -> Option<Parked> {
        if self.park_refused().is_some() {
            return None;
        }
        let pos = self.pos;
        let one: u64 = self.carried(0).map(|(_, one, _, _)| one).sum();
        let state = self.spare.pop().filter(|s| s.size() == one).unwrap_or_else(|| self.gpu.host(one, false).0);
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let mut filled = 0;
        for (buffer, one, from, _) in self.carried(pos) {
            enc.copy_buffer_to_buffer(buffer, from, &state, filled, one);
            filled += one;
        }
        let mut parts = vec![];
        for (buffer, bytes) in self.filed_upto(pos) {
            let part = self.gpu.host(bytes, false).0;
            enc.copy_buffer_to_buffer(buffer, 0, &part, 0, bytes);
            parts.push(part);
        }
        self.gpu.submit([enc.finish()]);
        let after = self.checkpoints.iter().position(|c| c.pos > shared).unwrap_or(self.checkpoints.len());
        let checkpoints = self.checkpoints.split_off(after);
        let bytes = one + parts.iter().map(|p| p.size()).sum::<u64>() + checkpoints.iter().map(|c| c.size()).sum::<u64>();
        // The places that stay whatever `leaves` says go with the checkpoints they name.
        let pinned = self.pinned.map(|stay| stay.filter(|&p| checkpoints.iter().any(|c| c.pos == p)));
        self.pinned = self.pinned.map(|stay| stay.filter(|&p| p <= shared));
        Some(Parked { pos, before: self.before, state, parts, checkpoints, pinned, bytes })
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
        // then wrote 66 to 81 tok/s where they wrote 110 to 150 without parking (results/park.md).
        let written = self.written.clone();
        self.reset();
        self.written.copy_from_slice(&written);
        // Room for its positions, as a run to there makes it; from position 0 that would first
        // bring back the experts a longer context had sent away (`come_back`), so not from 0.
        self.pos = parked.pos;
        self.make_room(parked.pos)?;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for ((buffer, bytes), part) in self.filed_upto(parked.pos).into_iter().zip(&parked.parts) {
            assert!(part.size() == bytes, "a parked part of another size");
            enc.copy_buffer_to_buffer(part, 0, buffer, 0, bytes);
        }
        // Each buffer's first copy gets the parked state, as `rewind` puts a checkpoint's.
        let mut from = 0;
        for (buffer, one, _, to) in self.carried(parked.pos) {
            enc.copy_buffer_to_buffer(&parked.state, from, buffer, to, one);
            from += one;
        }
        self.gpu.submit([enc.finish()]);
        (self.before, self.ring, self.guess, self.broken) = (parked.before, 0, None, false);
        (self.checkpoints, self.pinned) = (parked.checkpoints, parked.pinned);
        self.spare.push(parked.state);
        if let Some(lookup) = &mut self.lookup {
            lookup.put(0, tokens);
        }
        Ok(())
    }
}
