//! The context kept and taken back: checkpoints of the recurrent layers' state, `rewind` and
//! `restart`.

use super::*;

/// What a sequence carries at `pos` that is not filed by position (`Qwen4::carried`), kept so
/// that `rewind` can go back there.
pub(super) struct Checkpoint {
    pub(super) pos: usize,
    before: [Option<u32>; 2], // the n-gram layer's two tokens
    state: Buffer,            // in RAM (`Gpu::host`): one copy of each buffer of `carried`, end to end
}

impl Checkpoint {
    /// The RAM it takes (`park`).
    pub(super) fn size(&self) -> u64 {
        self.state.size()
    }

    /// Its parts for `park`: where it is, the n-gram tokens, and its memory.
    pub(super) fn parts(self) -> (usize, [Option<u32>; 2], Buffer) {
        (self.pos, self.before, self.state)
    }

    /// One made again from `parts` (`unpark`).
    pub(super) fn from_parts(pos: usize, before: [Option<u32>; 2], state: Buffer) -> Checkpoint {
        Checkpoint { pos, before, state }
    }
}

/// Where a step's moves have the GPU copy the experts they take out of VRAM (`Qwen4::back`):
/// memory in RAM the CPU reads (`Gpu::host`), an expert's room for each move a call of `trade`
/// can make, as VRAM holds them (kernels::pack_expert); and the event the GPU sets once a
/// call's copies are all there, which the store asks (`Store::copies_from`).
pub(super) struct Back {
    pub(super) buffer: Buffer,
    pub(super) at: *const u8,
    pub(super) event: vk::Event,
    /// The copies of the last call that reset `event` set it once they are done (`reset`).
    pub(super) owed: bool,
}

impl Back {
    /// Readies `event` for a call's copies out of VRAM, which set it behind the last of them:
    /// once the copies of the call before have set it, resets it. Those may still run on the
    /// copy engine when the next call comes (`moves_dma`; a call whose experts arrive late has
    /// them waited for only by the mover), and their set after the reset would tell the store
    /// that this call's copies are there before they are. Where they are done, as they are by
    /// the next call but where the copy engine runs late, it waits for nothing.
    pub(super) fn reset(&mut self, gpu: &Gpu) {
        while self.owed && !gpu.is_set(self.event) {
            std::hint::spin_loop();
        }
        gpu.reset(self.event);
        self.owed = true;
    }
}

/// A checkpoint that stays whatever `leaves` says (`Qwen4::pin`), for a caller that knows where
/// its next prompts will differ far from the context's end: one of each kind at a time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stay {
    /// Where the system text and the tools end, which every conversation of a client starts
    /// with (server.rs): a new conversation is read from there.
    Start = 0,
    /// The edge of what a server has shed of a conversation's history (server.rs): the next
    /// shed is read from there.
    Edge = 1,
    /// Where the prompt left a conversation the server held, context or parked (server/generate.rs): the next
    /// prompt that starts with the same long head, as a program's requests from one template do, is read from there.
    Branch = 2,
}

/// The kinds of `Stay`.
pub(super) const STAYS: usize = 3;

/// Whether the head's layer keeps the indexer's raw keys in a ring as the model's attention
/// layers do (k::raw_ring: the positions of a run and a block more), where it filed every
/// position's: 512 bytes a position of the context, 134 MB at 262,144, for a key read once, when
/// its block of four is pooled (k::IDX_POOL). A checkpoint then carries the four of the head's
/// block as it carries the layers' (`carried`). KEYHOLE_HEAD_RING=0: every position's, as before.
pub(super) fn head_ring() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_HEAD_RING").is_none_or(|v| v != "0"))
}

/// Where a sequence of `end` positions goes on from for a prompt that shares its first `shared` tokens, as `rewind` finds
/// it: from its end where the prompt goes on there, else from the latest of its checkpoints (`at`, in order) at or before
/// the place where the two part; 0 with none there: the prompt is read whole.
pub(super) fn goes_on_from(mut at: impl DoubleEndedIterator<Item = usize>, end: usize, shared: usize) -> usize {
    if shared >= end {
        return end;
    }
    at.rfind(|&pos| pos <= shared).unwrap_or(0)
}

impl Qwen4 {
    /// Where the context would go on from for a prompt that shares its first `shared` tokens: what `rewind` would return.
    pub fn goes_on_from(&self, shared: usize) -> usize {
        goes_on_from(self.checkpoints.iter().map(|c| c.pos), if self.broken { usize::MAX } else { self.pos }, shared)
    }

    /// Forgets the context: the next token is at position 0, and the state is zero.
    pub fn reset(&mut self) {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        // The head's residual before position 0 is zero too; its cache is written before it is read.
        for buffer in self.state.iter().chain(self.head.as_ref().map(|head| &head.last)) {
            enc.clear_buffer(buffer, 0, None);
        }
        self.gpu.submit([enc.finish()]);
        self.kvram_back(0); // KEYHOLE_KVRAM: the attention's own kernels again
        self.gpu.wait(); // also what a run that failed half way left on the queue (`rewind`)
        (self.pos, self.before, self.broken, self.ring, self.guess) = (0, [None; 2], false, 0, None);
        self.behind_made = None;
        if let Some(lookup) = &mut self.lookup {
            lookup.cut(0);
        }
        self.written.copy_from_slice(&self.seeded);
        self.spare.extend(self.checkpoints.drain(..).map(|c| c.state));
        self.pinned = [None; STAYS];
    }

    /// The buffers that hold what a sequence at `pos` carries beside what is filed by position,
    /// each with the bytes of one copy of it, where in the buffer that copy is, and where
    /// `rewind` puts it back: the n-gram layer's history; every linear-attention layer's window
    /// and S (the ring's copy, and back to the first: k::RING); the head's residual of the
    /// position before; and of every attention layer, and of the head's where it keeps a ring
    /// (`head_ring`), the four raw keys of the block `pos` is in, which the indexer has not
    /// pooled yet and whose places in their ring the positions after them take (k::IDX_PREP):
    /// the same places going back.
    pub(super) fn carried(&self, pos: usize) -> impl Iterator<Item = (&Buffer, u64, u64, u64)> {
        let (copies, ring, two) = (self.copies as u64, self.ring as u64, self.replay.is_some());
        let state = self.state.iter().enumerate().map(move |(i, buffer)| {
            // The n-gram history, kept once; then each layer's window, in the ring's copies, and
            // its S, in two copies where a refused draft's positions are walked again (k::ring).
            let (held, at) = match (i, i % 2) {
                (0, _) => (1, 0),
                (_, 0) if two => (2, ring / copies),
                _ => (copies, ring % copies),
            };
            let one = buffer.size() / held;
            (buffer, one, at * one, 0)
        });
        let block = ((pos / 4 * 4) % self.raw_ring) as u64 * RAW_KEY;
        // The head's ring is the layers' length (`head_ring`); filed whole, its keys stay where they are.
        let head_raw = self.head.iter().map(|head| &head.state[2]).filter(|raw| raw.size() == self.raw_ring as u64 * RAW_KEY);
        let raws = self.raws.iter().chain(head_raw).map(move |raw| (raw, 4 * RAW_KEY, block, block));
        state.chain(self.head.iter().map(|head| (&head.last, head.last.size(), 0, 0))).chain(raws)
    }

    /// Keeps a checkpoint of the sequence where it is, for `rewind`, unless the last one is
    /// fewer than `apart` positions back (or at this very position): the GPU copies what the
    /// sequence carries into RAM, behind all that is submitted and waited for by nobody. Of
    /// more than CHECKPOINTS one leaves (`leaves`), and its memory holds the new one.
    pub(super) fn keep(&mut self, apart: usize) {
        if self.pos < self.checkpoints.last().map_or(0, |c| c.pos) + apart.max(1) {
            return;
        }
        let at: Vec<usize> = self.checkpoints.iter().map(|c| c.pos).chain([self.pos]).collect();
        let bytes = self.carried(0).map(|(_, one, _, _)| one).sum();
        let state = match at.len() > CHECKPOINTS {
            true => self.checkpoints.remove(leaves(&at, &self.pinned)).state,
            false => self.spare.pop().filter(|state| state.size() == bytes).unwrap_or_else(|| self.gpu.host(bytes, false).0),
        };
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let mut filled = 0;
        for (buffer, one, from, _) in self.carried(self.pos) {
            enc.copy_buffer_to_buffer(buffer, from, &state, filled, one);
            filled += one;
        }
        self.gpu.submit([enc.finish()]);
        self.checkpoints.push(Checkpoint { pos: self.pos, before: self.before, state });
    }

    /// Makes the memory of every checkpoint the engine will keep (CHECKPOINTS), so that no read
    /// pays for it: a server made its first eight as reads ended, 7 to 12 ms of each such read
    /// (results/client.md, "What a served request costs outside its read and its reply"). Returns
    /// the bytes of RAM they take. Their size is a checkpoint's as the model is now, the head
    /// included; `keep` makes another where it differs.
    pub fn checkpoints_ahead(&mut self) -> u64 {
        let bytes: u64 = self.carried(0).map(|(_, one, _, _)| one).sum();
        while self.checkpoints.len() + self.spare.len() < CHECKPOINTS {
            self.spare.push(self.gpu.host(bytes, false).0);
        }
        bytes * (self.checkpoints.len() + self.spare.len()) as u64
    }

    /// Keeps a checkpoint where the sequence is, and from now on that one stays, in place of
    /// the one of the same kind that stayed before, until the next call of that kind or until
    /// the context goes back before it. For a caller that knows where its next prompts will
    /// differ, far from the context's end, where `leaves` keeps few (`Stay`): the server's end
    /// of the system text and the tools, from which a new conversation is then read, and its
    /// edge of what it has shed of a conversation, from which the next shed is; not from an
    /// earlier checkpoint or from zero. They are among the CHECKPOINTS, so while both stay the
    /// others are six (`the_start_and_the_edge_stay`).
    pub fn pin(&mut self, stay: Stay) {
        self.keep(0);
        self.pinned[stay as usize] = self.checkpoints.last().map(|c| c.pos).filter(|&pos| pos == self.pos);
    }

    /// Goes back to position `pos`, or before it, and returns where the next token now is;
    /// the caller runs the tokens from there again. The state of the
    /// linear-attention layers and of the n-gram layer sums up every position before, so it
    /// goes back to the latest checkpoint at or before `pos` (`keep`; the later ones are gone
    /// with the positions they were of), or with none starts over (`reset`) and returns 0.
    /// After a step or batch that failed half way likewise: a checkpoint is all that reset
    /// zeroes, as it was at its position. A position past the current one is already gone back
    /// to.
    ///
    /// A run that failed half way returned with its work still on the GPU's queue: the layers
    /// after the one whose CPU part failed (which `cpu_part` let go by setting their events), and
    /// where its commands were made ahead, its output. The next run resets the events that work
    /// waits for and sets, and reads what it writes into RAM, so it is waited for here, before
    /// this returns; with it the commands made during that run for calls that did not come are
    /// let go. Only after a failure: going back otherwise waits for nothing.
    pub fn rewind(&mut self, pos: usize) -> usize {
        if pos < self.pos || self.broken {
            let failed = self.broken;
            if failed {
                self.behind_made = None;
            }
            while self.checkpoints.last().is_some_and(|c| c.pos > pos) {
                self.spare.extend(self.checkpoints.pop().map(|c| c.state));
            }
            self.pinned = self.pinned.map(|stays| stays.filter(|&p| p <= pos)); // gone with the positions they were of
            let Some(c) = self.checkpoints.last() else {
                self.reset();
                return 0;
            };
            // Each buffer's first copy gets the checkpoint's: the ring starts from there. The raw
            // keys of the checkpoint's block go where they were.
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            let mut from = 0;
            for (buffer, one, _, to) in self.carried(c.pos) {
                enc.copy_buffer_to_buffer(&c.state, from, buffer, to, one);
                from += one;
            }
            self.gpu.submit([enc.finish()]);
            if failed {
                self.gpu.wait(); // `reset` waits too, where there is no checkpoint
            }
            (self.pos, self.before, self.broken, self.ring, self.guess) = (c.pos, c.before, false, 0, None);
            self.kvram_back(self.pos); // KEYHOLE_KVRAM: the blocks taken back leave the cache
            if let Some(lookup) = &mut self.lookup {
                lookup.cut(self.pos);
            }
        }
        self.pos
    }

    /// Forgets the context. Exact, nothing else depends on the tokens
    /// before, so no expert is read back: returns 0. Never waiting, it also puts VRAM's and
    /// RAM's experts back to what they held when the mode was switched on, and forgets what was
    /// wanted (what was written, `reset` forgets in both modes), so that what follows depends
    /// on no token before it. Returns how many experts it read for that.
    pub fn restart(&mut self) -> io::Result<usize> {
        self.rewind(0);
        if !self.no_wait {
            return Ok(0);
        }
        self.copied(); // the moves that arrive late are VRAM's before the hot set is put back (moves.rs `Late`)
        self.switch_on()?;
        self.wants.fill(0);
        if let Some(rule) = &mut self.read_rule {
            rule.seen.fill(0);
        }
        self.left.clear();
        self.recent = tiers::Recent::new(self.slot.len());
        // Each VRAM slot that holds another expert than it held then gets that one back, through
        // RAM. First no expert is taken to be in those slots, or in VRAM at all if it is to go
        // to another; then each comes in, 16 at a time, the tables written after each 16: so
        // that a read that fails leaves the CPU's and the GPU's tables true, if not complete.
        // The context is empty, so the keys' room is what it was then too, and the experts
        // that left for it (`make_room`) come back with the others. The rows lent, if a long
        // piece had their whole room: their holes get back what they held then, after the rows'
        // last use of them (`lend_back`).
        (self.first, self.head_first) = (self.kept_first, self.kept_head_first);
        if let Some(lend) = self.lend.as_mut().filter(|lend| lend.out) {
            lend.out = false;
            let g = &mut self.grouped;
            (g.slots, g.room) = lend.scratch[0];
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            self.gpu.barrier(&mut enc);
            self.gpu.submit([enc.finish()]);
        }
        if let Some(lend) = self.lend.as_mut() {
            (lend.given, lend.coming) = (vec![], vec![]); // RAM goes back to what it held then (`Store::restore`)
        }
        let (experts, one) = (self.experts, self.store.expert_bytes());
        let wrong: Vec<(u32, u32)> = (0..self.slot.len()).filter(|&id| self.kept[id] != NONE && self.slot[id] != self.kept[id]).map(|id| (id as u32, self.kept[id])).collect();
        // A slot is one of its buffer's, which two layers share (`home`).
        let to_fill: std::collections::HashSet<(usize, u32)> = wrong.iter().map(|&(id, s)| (self.home[id as usize / experts], s)).collect();
        for id in 0..self.slot.len() {
            if self.slot[id] != NONE && (self.kept[id] != self.slot[id] || to_fill.contains(&(self.home[id / experts], self.slot[id]))) {
                self.slot[id] = NONE;
            }
        }
        let tables = |m: &Qwen4, layers: &mut dyn Iterator<Item = usize>| layers.for_each(|l| m.gpu.queue.write_buffer(&m.slots[l], 0, &slot_bytes(&m.slot[l * experts..][..experts])));
        tables(self, &mut (0..self.layers));
        let (mut read, mut packed) = (0, vec![0u8; 16.min(wrong.len()) * one]);
        for chunk in wrong.chunks(16) {
            let ids: Vec<u32> = chunk.iter().map(|&(id, _)| id).collect();
            read += self.store.get(&ids)?;
            pack(&self.store, &ids, &mut packed);
            for (k, &(id, s)) in chunk.iter().enumerate() {
                let size = self.ones[id as usize / experts]; // its layer's slot (`ones`)
                self.gpu.queue.write_buffer(&self.hot[id as usize / experts], s as u64 * size as u64, &packed[k * one..][..size]);
                self.slot[id as usize] = s;
            }
            let mut layers: Vec<usize> = chunk.iter().map(|&(id, _)| id as usize / experts).collect();
            layers.dedup();
            tables(self, &mut layers.into_iter());
            self.gpu.wait();
        }
        self.in_vram = self.slot.iter().filter(|&&slot| slot != NONE).count();
        let lent = self.lend.as_ref().map(|lend| lend.buffer); // the rows' block, which holds no keys
        assert!(self.slot.iter().enumerate().all(|(id, &slot)| slot == NONE || slot as usize >= below(self.first_of(self.home[id / experts]), one, self.ones[id / experts]) || Some(self.home[id / experts]) == lent), "an expert is back where the keys go");
        self.lent_right();
        Ok(read + self.store.restore()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Back::reset` resets `back`'s event only once the copies of the call before have set it: the
    /// first call's copies out of VRAM still on the copy engine (a copy of 256 MiB, some
    /// milliseconds) when the next call resets the event, the event is not set once they are done.
    /// Reset at once, the copy engine's set after it would say that the next call's copies are there.
    #[test]
    fn backs_event_is_reset_after_the_copies_before_have_set_it() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let Some(dma) = gpu.dma.as_ref() else { return }; // no copy engine: the copies out run on wgpu's queue, in order
        let bytes = 256 << 20;
        let (Some((a, from, a_memory)), Some((b, to, b_memory))) = (gpu.vram_raw(bytes), gpu.vram_raw(bytes)) else { return };
        let (buffer, at, _) = gpu.host_raw(4096, true);
        let mut back = Back { buffer, at: at as *const u8, event: gpu.event(), owed: false };
        back.reset(&gpu); // the first call: no copies before it
        // Safety: both buffers live until the copy is waited for below, and nothing else touches them.
        let first = unsafe { dma.copy(&[(from, 0, to, 0, bytes)], Some(back.event)) };
        back.reset(&gpu); // the next call, at once
        dma.wait(first);
        assert!(!gpu.is_set(back.event), "the first call's copies set the event after the next call reset it");
        (drop(a), drop(b), gpu.wait());
        (gpu.free(a_memory), gpu.free(b_memory));
    }

    /// A written token's run that fails half way, as a drive's error fails it, and the runs after
    /// it once `rewind` has gone back: the GPU's queue holds nothing of the failed run when `rewind`
    /// returns, and every token written after it gets the logits a fresh run of the same tokens
    /// gives, to the bit. Runs whose commands were made ahead (one submission) and runs whose
    /// commands are made as they go (submissions of 1, 2, 4, ... layers: those made ahead let go
    /// first), the first token after the prompt and later ones, each failing in an early layer, a
    /// middle one or the last. With no expert moving
    /// (`still`), as the gates run. Needs the model, so it runs only when asked:
    /// KEYHOLE_TEST_MODEL names a file of Qwen4-35B-A3B and KEYHOLE_TEST_WARM its warm-up's routing,
    /// then `cargo test --release --offline --manifest-path engine/Cargo.toml -- --ignored --exact
    /// qwen4::keep::tests::a_run_after_a_failed_one_computes_what_a_fresh_one_does --nocapture`.
    #[test]
    #[ignore]
    fn a_run_after_a_failed_one_computes_what_a_fresh_one_does() {
        use std::sync::atomic::Ordering::SeqCst;
        let named = |name: &str| std::env::var_os(name).unwrap_or_else(|| panic!("{name} names the file"));
        let (model, warm) = (named("KEYHOLE_TEST_MODEL"), named("KEYHOLE_TEST_WARM"));
        let mut m = Qwen4::open(Path::new(&model), &Trace::read(Path::new(&warm)).unwrap(), 9e9, 20_000_000_000, 4096, 64).unwrap();
        m.still = true;
        let prompt: Vec<u32> = (0..40).map(|i| 1000 + 997 * i).collect();
        let next: Vec<u32> = (0..6).map(|i| 2000 + 1009 * i).collect();
        let written = |m: &mut Qwen4| -> Vec<u64> { next.iter().map(|&t| fnv_f(m.step(t).unwrap())).collect() };
        let fresh = |m: &mut Qwen4| {
            m.reset();
            m.batch(&prompt, false).unwrap();
            written(m)
        };
        let want = fresh(&mut m);
        assert_eq!(fresh(&mut m), want, "two fresh runs of the same tokens differ: nothing to hold the others against");
        let last = m.layers - 1;
        for (k, l, ahead) in [(0, 1, true), (0, last, true), (1, 1, true), (1, 20, true), (1, last, true), (3, 0, true), (0, 1, false), (1, 20, false), (2, last, false)] {
            m.reset();
            m.batch(&prompt, false).unwrap();
            for i in 0..k {
                assert_eq!(fnv_f(m.step(next[i]).unwrap()), want[i]);
            }
            if !ahead {
                m.ahead.clear();
            }
            let made = m.ahead.iter().filter(|a| a.done == m.layers).count();
            cpu_part::FAIL.store(l + 1, SeqCst);
            let failed = m.step(next[k]).map(|_| ()).unwrap_err();
            assert_eq!(cpu_part::FAIL.load(SeqCst), 0, "the run failed before layer {l}: {failed}");
            let at = m.rewind(m.pos);
            assert!(m.gpu.device.poll(wgpu::Maintain::Poll).is_queue_empty(), "token {k}, layer {l}: the failed run's work is on the GPU's queue after `rewind`");
            assert_eq!(at, prompt.len(), "back to where the prompt ends");
            assert_eq!(written(&mut m), want, "token {k}, layer {l}: the tokens after the failure");
            println!("token {k} failed in layer {l} ({made} runs' commands made ahead for it): the GPU idle after `rewind`, the {} tokens after it as a fresh run's", next.len());
        }
    }
}
