//! Room for the keys in the shared buffers: the experts that leave as a context grows and
//! come back when it starts again, and the rows lent to the experts while a context is short.

use super::*;

/// The batch's rows lent (KEYHOLE_LEND; module documentation): made for more positions than
/// LEND_FROM, all of them in one block of VRAM, which is also the home of some layers' experts,
/// in the slots of the rows' part for positions from LEND_FROM on (`lay_out`, `lenders`).
pub(super) struct Lend {
    pub(super) holes: Vec<u32>,        // those slots, of the block's buffer (`buffer`), from its first byte
    pub(super) rows: Vec<(u64, u64)>,  // every row's first byte in the block, and its bytes a position (`clear_of`)
    pub(super) buffer: usize,          // which of the shared buffers (`home`) the block is: after the keys' and values'
    /// The rows have their whole room, and the block holds no expert (`lend_out`, `lend_back`).
    pub(super) out: bool,
    /// The scratch's experts and the pairs a round of a long piece's experts holds (`Grouped`),
    /// with the holes lent and with the rows' whole room: the scratch and the pairs' results
    /// are in the rows.
    pub(super) scratch: [(usize, usize); 2],
    pub(super) bytes: u64, // the block's
    /// The experts RAM gave up to read the slots' leavers back (`lend_out`), read again once the
    /// slots are filled (`lend_back`); then those reads, until all have arrived, and the tokens
    /// written meanwhile (`lent_reads`).
    pub(super) given: Vec<u32>,
    pub(super) coming: Vec<u32>,
    pub(super) since: usize,
}

/// Which checkpoint leaves when there is one too many, of those at the positions `at`, in
/// order, the last just kept: the one whose leaving opens the smallest gap for how far back it
/// lies, the gap between its neighbours over the earlier neighbour's distance from the last
/// (before the first is position 0); of equals the earliest. The last two never leave (the
/// one before the last scores 1, the others less), and neither do those at `stays`
/// (`Qwen4::pin`), which are among the CHECKPOINTS all the same.
pub(super) fn leaves(at: &[usize], stays: &[Option<usize>]) -> usize {
    let (end, before) = (at[at.len() - 1], |i: usize| if i == 0 { 0 } else { at[i - 1] });
    let score = |i: usize| (at[i + 1] - before(i)) as f64 / (end - before(i)) as f64;
    (0..at.len() - 1).filter(|&i| !stays.contains(&Some(at[i]))).min_by(|&i, &j| score(i).total_cmp(&score(j))).expect("two checkpoints or more")
}

/// Which layers, of `held` experts in VRAM each, the lent slots hold (`Lend`): whole layers, as
/// many of their experts as fit `room` slots, the most any choice gives; of equal sums the
/// choice the layers' order reaches first. A layer with no expert in VRAM is never chosen.
pub(super) fn lenders(held: &[usize], room: usize) -> Vec<bool> {
    let (mut reached, mut by) = (vec![false; room + 1], vec![0; room + 1]); // by[s]: the last layer of a choice that sums to s
    reached[0] = true;
    for (l, &h) in held.iter().enumerate().filter(|&(_, &h)| h > 0 && h <= room) {
        for s in (h..=room).rev() {
            if !reached[s] && reached[s - h] {
                (reached[s], by[s]) = (true, l);
            }
        }
    }
    let (mut chosen, mut s) = (vec![false; held.len()], (0..=room).rev().find(|&s| reached[s]).unwrap_or(0));
    while s > 0 {
        chosen[by[s]] = true;
        s -= held[by[s]];
    }
    chosen
}

/// Lent (`Lend`), the homes among `shared` buffers of the layers `order` names (by their counts
/// in `held`, the fewest first), which the rows' block does not hold: fewer than two a buffer are
/// left, so each, the most experts first, goes to the buffer that holds the fewest so far. Dealt
/// two by two as without the rows lent, some buffers got one small layer each, and where a buffer
/// is as long as its keys (a context of 131,072: 97 slots) such a one kept room for some 46
/// experts empty: 300 fewer at load where the layout leaves 25. Dealt so, no buffer as long as its
/// keys has room for a layer of one that its experts make longer
/// (`lent_layers_leave_no_room_another_buffer_could_use`).
pub(super) fn deal_lent(order: &[usize], held: &[usize], home: &mut [usize], shared: usize) {
    let mut total = vec![0; shared];
    for &l in order.iter().rev() {
        let b = (0..shared).min_by_key(|&b| (total[b], b)).expect("a shared buffer");
        (home[l], total[b]) = (b, total[b] + held[l]);
    }
}

impl Qwen4 {
    /// Makes room for the keys and values of the context's first `positions`, before a run
    /// files any of them (`first`). Where a shared buffer's keys reach slots that hold experts,
    /// its least worthy experts leave VRAM, as many as it then has no slot for: the ones used
    /// least lately, as a step's moves rank them (`recent`); of equals the one the warm-up used
    /// less, then the higher number, which is `plan`'s order. Those that stay and lie below the
    /// keys' reach move to the free slots above it, each through `mover`. The ones that leave
    /// are read back into RAM as a move's are, not waited for (`left`). Nothing is allocated or
    /// freed: the buffers are as the load made them, so no budget is crossed here. The room is
    /// not given back when the context goes back to a checkpoint, which then fills it again
    /// (in a real session a reply filled it); it is when a context starts again at
    /// position 0, and the experts come back (`come_back`); never waiting, `restart` puts the
    /// room and the mode's own experts back. Submitted and not waited for, but with
    /// KEYHOLE_TIMES, which says what it takes with the GPU's part.
    pub(super) fn make_room(&mut self, positions: usize) -> io::Result<()> {
        self.kvram_spill(positions); // KEYHOLE_KVRAM: the cache in use from the first run past its rows
        let (one, experts) = (self.store.expert_bytes(), self.experts);
        let need = reach(self.key_room(positions * self.room_x), self.ctx, self.key_bytes, one);
        // A run from position 0 starts a context: the room it and a batch after it reach, as
        // at the load (lent, a batch of the rows' own part). With `still` no expert moves into
        // VRAM, and the room stays as it is.
        let batch = if self.lend.is_some() { LEND_FROM } else { self.made };
        let start = need.max(reach(self.key_room(batch * self.room_x), self.ctx, self.key_bytes, one));
        // The head's keys and values where their buffers are homes of experts (`head_room`): every
        // position's whatever KEYHOLE_KVRAM caps, and some past a run's (`head_reach`).
        let head = |positions: usize| reach(head_reach(positions * self.room_x), self.ctx, self.key_bytes, one);
        let (need_head, start_head) = match self.head_room {
            Some(_) => (head(positions), head(positions).max(head(batch))),
            None => (0, 0),
        };
        let coming_back = self.pos == 0 && (start < self.first || start_head < self.head_first) && !self.still;
        if coming_back || need > self.first || need_head > self.head_first {
            // The moves that arrive late are VRAM's before slots change hands (moves.rs `Late`):
            // a slot one of them is to come into holds no expert until then.
            self.copied();
        }
        if coming_back {
            self.come_back(start, start_head)?;
        }
        if need <= self.first && need_head <= self.head_first {
            return Ok(());
        }
        let t0 = Instant::now();
        // [buffer]: its experts, each with its slot; the rows' block, which holds no keys, has none here.
        let lent = self.lend.as_ref().map(|lend| lend.buffer);
        let mut held = vec![vec![]; self.home.iter().max().map_or(0, |&b| b + 1)];
        for (id, &slot) in self.slot.iter().enumerate().filter(|&(id, &slot)| slot != NONE && Some(self.home[id / experts]) != lent) {
            held[self.home[id / experts]].push((id as u32, slot));
        }
        // Each buffer's keys' reach: the head's two have their own (`head_room`).
        let need_of = |b: usize| if self.head_room.is_some_and(|homes| homes.contains(&b)) { need_head } else { need };
        let (mut left, mut moved) = (0, 0);
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        // A buffer's own slots (`ones`): the keys' reach in them, `below` it.
        let own = |held: &[(u32, u32)]| self.ones[held[0].0 as usize / experts];
        for (b, held) in held.iter_mut().enumerate().filter(|(b, held)| held.iter().any(|&(_, slot)| (slot as usize) < below(need_of(*b), one, own(held)))) {
            held.sort_by(|a, b| self.recent.of(b.0).total_cmp(&self.recent.of(a.0)).then(self.warm[b.0 as usize].cmp(&self.warm[a.0 as usize])).then(a.0.cmp(&b.0)));
            let (buffer, size) = (&self.hot[held[0].0 as usize / experts], own(held));
            let (stay, moves) = vacate(held, below(need_of(b), one, size) as u32, (buffer.size() / size as u64) as u32);
            for &(i, to) in &moves {
                let (id, from) = held[i];
                enc.copy_buffer_to_buffer(buffer, from as u64 * size as u64, &self.mover, 0, size as u64);
                enc.copy_buffer_to_buffer(&self.mover, 0, buffer, to as u64 * size as u64, size as u64);
                self.slot[id as usize] = to;
            }
            for &(id, _) in &held[stay..] {
                self.slot[id as usize] = NONE;
                self.left.push((id, None));
            }
            (left, moved) = (left + held.len() - stay, moved + moves.len());
        }
        self.gpu.submit([enc.finish()]);
        for l in 0..self.layers {
            self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * experts..][..experts]));
        }
        (self.first, self.head_first, self.in_vram) = (self.first.max(need), self.head_first.max(need_head), self.in_vram - left);
        // The kernels check no index: an expert below the keys' reach would be written over in silence.
        assert!(self.slot.iter().enumerate().all(|(id, &slot)| slot == NONE || slot as usize >= below(self.first_of(self.home[id / experts]), one, self.ones[id / experts]) || Some(self.home[id / experts]) == lent), "an expert is left where the keys go");
        let head = if self.head_room.is_some() { format!(", the head's slot {} of its two", self.head_first) } else { String::new() };
        let line = |ms: f64| format!("  the context's keys reach slot {} of their buffers{head}: {left} experts left VRAM, {moved} moved to other slots, in {ms:.1} ms", self.first);
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            self.gpu.wait();
            println!("{} with the GPU's part", line(1e3 * t0.elapsed().as_secs_f64()));
        } else if std::env::var_os("KEYHOLE_TURNS").is_some() {
            eprintln!("{}", line(1e3 * t0.elapsed().as_secs_f64()));
        }
        Ok(())
    }

    /// A context starts again at position 0 after one that had grown (a server's prompt read
    /// from zero once Claude Code compacts or clears: in a real session a context of
    /// 64,500 fell to 18,500 and the 552 experts that had left stayed out for the rest of the
    /// process): the keys' room goes back to `first` slots, and each shared buffer gets back as
    /// many experts as it lost to the keys, up to the count the load gave it (`returning`). They
    /// are, of its layers' experts that RAM holds, the ones used most lately as a step's moves
    /// rank them (`recent`); of equals the one the warm-up used more, then the lower number:
    /// the mirror of who leaves (`make_room`). Only free slots are filled, so what the
    /// session's trades brought into VRAM stays there. Each comes from RAM, packed and written
    /// as a batch's move is, and leaves RAM as in every trade; none is read from the SSD (a
    /// read on its way is waited for), never waiting neither, so a buffer whose layers RAM
    /// holds too few of keeps free slots until the next start. Waited for, 16 experts at a
    /// time: wgpu keeps a host copy of every write until the GPU has taken it. (`engine back`
    /// at a full context of 65,536, a position counted 1,100 times: 1,080 experts came back in
    /// 0.31 s, VRAM held the load's 3,707 again, and the prompt from zero then read in 1.12 s
    /// for 1.57, the 0.31 s among them; one run each.)
    fn come_back(&mut self, first: usize, first_head: usize) -> io::Result<()> {
        let (t0, one, experts) = (Instant::now(), self.store.expert_bytes(), self.experts);
        let (mut comers, mut free) = (vec![], 0); // each with its slot; and the slots that stay free
        let lent = self.lend.as_ref().map(|lend| lend.buffer); // the rows' block, which holds no keys
        for b in (0..self.held.len()).filter(|&b| Some(b) != lent) {
            let layers: Vec<usize> = (0..self.layers).filter(|&l| self.home[l] == b).collect();
            let Some(&l) = layers.first() else { continue };
            let (size, slots) = (self.ones[l], (self.hot[l].size() / self.ones[l] as u64) as usize); // its own slots (`ones`)
            // The head's two buffers have their own reach (`head_room`).
            let reached = if self.head_room.is_some_and(|homes| homes.contains(&b)) { first_head } else { first };
            let first = below(reached, one, size);
            let ids: Vec<u32> = layers.iter().flat_map(|&l| (l * experts) as u32..((l + 1) * experts) as u32).collect();
            let taken: Vec<u32> = ids.iter().map(|&id| self.slot[id as usize]).filter(|&slot| slot != NONE).collect();
            let mut ram: Vec<u32> = ids.iter().copied().filter(|&id| self.slot[id as usize] == NONE && self.store.holds(id)).collect();
            ram.sort_by(|&a, &b| self.recent.of(b).total_cmp(&self.recent.of(a)).then(self.warm[b as usize].cmp(&self.warm[a as usize])).then(a.cmp(&b)));
            let back = returning(&taken, self.held[b], first as u32, slots as u32, &ram);
            free += self.held[b].min(slots.saturating_sub(first)).saturating_sub(taken.len() + back.len());
            comers.extend(back);
        }
        // From here on the keys' room is `first` slots (the head's, `first_head`): every expert is at or above it, whatever fails below.
        self.first = first;
        if self.head_room.is_some() {
            self.head_first = first_head;
        }
        let mut packed = vec![0u8; 16.min(comers.len()) * one];
        for chunk in comers.chunks(16) {
            let ids: Vec<u32> = chunk.iter().map(|&(id, _)| id).collect();
            self.store.get(&ids)?; // RAM holds them all, so it reads nothing and lets nothing go
            pack(&self.store, &ids, &mut packed);
            for (k, &(id, slot)) in chunk.iter().enumerate() {
                let size = self.ones[id as usize / experts];
                self.gpu.queue.write_buffer(&self.hot[id as usize / experts], slot as u64 * size as u64, &packed[k * one..][..size]);
                self.slot[id as usize] = slot;
                // Not pinned, as `give` would have it: no call since `get` could hand its slot to another.
                self.store.give(id);
            }
            let mut layers: Vec<usize> = ids.iter().map(|&id| id as usize / experts).collect();
            (layers.sort(), layers.dedup());
            for l in layers {
                self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * experts..][..experts]));
            }
            self.in_vram += chunk.len();
            self.gpu.wait();
        }
        // The kernels check no index: none came back below a buffer's keys (the head's: `head_first`).
        assert!(self.slot.iter().enumerate().all(|(id, &slot)| slot == NONE || slot as usize >= below(self.first_of(self.home[id / experts]), one, self.ones[id / experts]) || Some(self.home[id / experts]) == lent), "an expert came back where the keys go");
        let short = if free > 0 { format!(" ({free} slots stay free: RAM holds no more of their layers' experts)") } else { String::new() };
        let head = if self.head_room.is_some() { format!(", the head's to slot {first_head} of its two") } else { String::new() };
        let line = format!("  the context starts again: the keys' room goes back to slot {first} of their buffers{head}, {} experts came into VRAM from RAM{short}, {} are in VRAM, in {:.1} ms with the GPU's part", comers.len(), self.in_vram, 1e3 * t0.elapsed().as_secs_f64());
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            println!("{line}");
        } else if std::env::var_os("KEYHOLE_TURNS").is_some() {
            eprintln!("{line}");
        }
        Ok(())
    }

    /// Whether the keys and values of the context's first `positions` lie below every expert
    /// (`first`): what a run asserts before it files them, as the kernels check no index.
    pub(super) fn has_room(&self, positions: usize) -> bool {
        let one = self.store.expert_bytes();
        let head = self.head_room.is_none() || head_reach(positions).min(self.ctx) * self.key_bytes <= self.head_first * one;
        self.key_room(positions) * self.key_bytes <= self.first * one && head
    }

    /// The keys' room, in slots of the largest expert, of the shared buffer `b`: `first`, or for
    /// the head's two buffers where they are homes of experts, `head_first` (`head_room`).
    pub(super) fn first_of(&self, b: usize) -> usize {
        match self.head_room {
            Some(homes) if homes.contains(&b) => self.head_first,
            _ => self.first,
        }
    }

    /// The positions a run may file in the batch's rows now: all of theirs, or, lent
    /// (KEYHOLE_LEND, `Lend`), LEND_FROM while their part past it holds experts. What a run
    /// asserts before it writes its rows, as the kernels check no index.
    pub(super) fn rows_room(&self) -> usize {
        match &self.lend {
            Some(lend) if !lend.out => LEND_FROM,
            _ => self.made,
        }
    }

    /// Asserts of the rows lent what the kernels cannot see, as `make_room` does of the keys:
    /// every expert whose home is the rows' block lies inside it and clear of every row's
    /// positions a run may now file (`rows_room`, `clear_of`), no two share a slot, and while
    /// a long piece has the rows' whole room (`lend_out`) none is there.
    pub(super) fn lent_right(&self) {
        let Some(lend) = &self.lend else { return };
        let (one, room) = (self.store.expert_bytes() as u64, self.rows_room());
        let mut at: Vec<u32> = (0..self.slot.len()).filter(|&id| self.home[id / self.experts] == lend.buffer && self.slot[id] != NONE).map(|id| self.slot[id]).collect();
        let held = at.len();
        (at.sort(), at.dedup());
        let inside = at.iter().all(|&slot| (slot as u64 + 1) * one <= lend.bytes && clear_of(&lend.rows, room, one, slot));
        assert!(at.len() == held && (!lend.out || held == 0) && inside, "an expert of the rows' block where the rows go, or two in one slot");
    }

    /// Before a run of `count` positions that the rows lent have not the room for (`rows_room`):
    /// the experts in their holes leave VRAM, as those the keys reach do (`make_room`), counted
    /// as gone and read back into RAM behind, not waited for (`left`); the rows have their whole
    /// room until a token is written (`lend_back`). wgpu sees the rows and the experts' home as
    /// two buffers and orders nothing between them, so a barrier comes before the rows' writes:
    /// after everything that read those experts. With `still`, which keeps every expert where the
    /// load put it, such a piece is refused: KEYHOLE_LEND=0, or pieces of 1,024, run it.
    pub(super) fn lend_out(&mut self, count: usize) -> io::Result<()> {
        let (experts, t0) = (self.experts, Instant::now());
        let Some(lend) = self.lend.as_mut().filter(|lend| !lend.out && count > LEND_FROM) else { return Ok(()) };
        if self.still {
            return Err(io::Error::other(format!("a piece of {count} positions would take experts out of VRAM that --still keeps where they are, the batch's rows being lent (KEYHOLE_LEND): run it with KEYHOLE_LEND=0, or in pieces of {LEND_FROM}")));
        }
        let (b, scratch) = (lend.buffer, lend.scratch[1]);
        lend.out = true;
        let g = &mut self.grouped;
        (g.slots, g.room) = scratch;
        let mut leavers = vec![];
        for l in (0..self.layers).filter(|&l| self.home[l] == b) {
            for id in l * experts..(l + 1) * experts {
                if self.slot[id] != NONE {
                    self.slot[id] = NONE;
                    leavers.push(id as u32);
                }
            }
            self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * experts..][..experts]));
        }
        let left = leavers.len();
        self.in_vram -= left;
        // The leavers are read back into RAM behind what is waited for, as the keys' are (`left`),
        // and what RAM gives up for them is kept: it is read again once the slots are filled
        // (`lend_back`), so that VRAM and RAM hold again what they held.
        let before: Vec<bool> = (0..self.slot.len() as u32).map(|id| self.store.holds(id)).collect();
        self.store.prefetch(&leavers)?;
        let given = (0..self.slot.len() as u32).filter(|&id| before[id as usize] && !self.store.holds(id)).collect();
        self.lend.as_mut().expect("lent").given = given;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.gpu.barrier(&mut enc);
        self.gpu.submit([enc.finish()]);
        self.lent_right();
        let line = |ms: f64| format!("  a piece of {count} takes the batch's rows' whole room: {left} experts left VRAM, in {ms:.1} ms");
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            self.gpu.wait();
            println!("{} with the GPU's part", line(1e3 * t0.elapsed().as_secs_f64()));
        } else if std::env::var_os("KEYHOLE_TURNS").is_some() {
            eprintln!("{}", line(1e3 * t0.elapsed().as_secs_f64()));
        }
        Ok(())
    }

    /// Before the first token written after a piece took the rows' whole room (`lend_out`):
    /// their holes hold experts again, as many as there are holes, of the layers whose home the
    /// block is. Of those layers' experts that RAM holds, the ones written tokens used most
    /// (`written`, as a piece's trades rank them: `standing`), then those used most lately as a
    /// step's moves rank them (`recent`), then those the warm-up used more, then the lower
    /// number; none is read from the SSD (a read on its way is waited for). Each is packed and
    /// written as a context that starts again gets its experts back (`come_back`), 16 at a time
    /// and waited for, and leaves RAM (with `still` no piece took them: `lend_out`). A barrier
    /// comes first: the rows' last writes and reads are done before experts come where they were.
    pub(super) fn lend_back(&mut self) -> io::Result<()> {
        let (experts, one, t0) = (self.experts, self.store.expert_bytes(), Instant::now());
        if !self.lend.as_ref().is_some_and(|lend| lend.out) {
            return Ok(());
        }
        self.copied(); // the moves that arrive late are VRAM's first (moves.rs `Late`): one of them may be of these layers
        let Some(lend) = self.lend.as_mut().filter(|lend| lend.out) else { return Ok(()) };
        let (b, holes, scratch) = (lend.buffer, lend.holes.clone(), lend.scratch[0]);
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.gpu.barrier(&mut enc);
        self.gpu.submit([enc.finish()]);
        // From here on the rows keep to their own part: whatever fails below, no expert is in it.
        self.lend.as_mut().unwrap().out = false;
        let g = &mut self.grouped;
        (g.slots, g.room) = scratch;
        let ids: Vec<u32> = (0..self.layers).filter(|&l| self.home[l] == b).flat_map(|l| (l * experts) as u32..((l + 1) * experts) as u32).collect();
        let written = |id: u32| if self.written_first { self.written[id as usize] } else { 0 };
        let mut ram: Vec<u32> = ids.iter().copied().filter(|&id| self.slot[id as usize] == NONE && self.store.holds(id)).collect();
        ram.sort_by(|&x, &y| written(y).cmp(&written(x)).then(self.recent.of(y).total_cmp(&self.recent.of(x))).then(self.warm[y as usize].cmp(&self.warm[x as usize])).then(x.cmp(&y)));
        let taken: Vec<u32> = ids.iter().map(|&id| self.slot[id as usize]).filter(|&slot| slot != NONE).collect();
        let comers: Vec<(u32, u32)> = ram.into_iter().zip(holes.into_iter().filter(|slot| !taken.contains(slot))).collect();
        let mut packed = vec![0u8; 16.min(comers.len()) * one];
        for chunk in comers.chunks(16) {
            let ids: Vec<u32> = chunk.iter().map(|&(id, _)| id).collect();
            self.store.get(&ids)?; // RAM holds them all, so it reads nothing and lets nothing go
            pack(&self.store, &ids, &mut packed);
            for (k, &(id, slot)) in chunk.iter().enumerate() {
                // The rows' block is lent only where every slot is the largest (`slot_sizes`).
                self.gpu.queue.write_buffer(&self.hot[id as usize / experts], slot as u64 * one as u64, &packed[k * one..][..one]);
                self.slot[id as usize] = slot;
                // Not pinned, as `give` would have it: no call since `get` could hand its slot to another.
                self.store.give(id);
            }
            let mut layers: Vec<usize> = ids.iter().map(|&id| id as usize / experts).collect();
            (layers.sort(), layers.dedup());
            for l in layers {
                self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * experts..][..experts]));
            }
            self.in_vram += chunk.len();
            self.gpu.wait();
        }
        self.lent_right();
        // What RAM gave up for the slots' leavers is read again into the places the comers left,
        // behind the reply's own reads (`prefetch`), so that VRAM and RAM soon hold what they held
        // (113 to 131 experts, there within 1 to 3 tokens: results/qwen-read.md, "The refill that
        // leaves RAM whole"). `lent_reads` says when they are all there.
        let back: Vec<u32> = std::mem::take(&mut self.lend.as_mut().expect("lent").given).into_iter().filter(|&id| self.slot[id as usize] == NONE && !self.store.holds(id)).collect();
        self.store.prefetch(&back)?;
        let lend = self.lend.as_mut().expect("lent");
        (lend.coming, lend.since) = (back, 0);
        let line = format!("  a token is written: the batch's rows lend their part past {LEND_FROM} positions again, {} experts came into VRAM from RAM, {} are in VRAM, {} are read again into RAM behind, in {:.1} ms with the GPU's part", comers.len(), self.in_vram, lend.coming.len(), 1e3 * t0.elapsed().as_secs_f64());
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            println!("{line}");
        } else if std::env::var_os("KEYHOLE_TURNS").is_some() {
            eprintln!("{line}");
        }
        Ok(())
    }

    /// After a written token, while the experts `lend_back` read again into RAM are on their way:
    /// once all have arrived (or left RAM again), says how many tokens that took.
    pub(super) fn lent_reads(&mut self) {
        let Some(lend) = self.lend.as_mut().filter(|lend| !lend.coming.is_empty()) else { return };
        let store = &self.store;
        lend.since += 1;
        lend.coming.retain(|&id| store.holds(id) && !store.arrived(id));
        if !lend.coming.is_empty() {
            return;
        }
        let line = format!("  RAM holds again the experts it gave up for the slots' leavers: their reads arrived {} tokens after the slots were filled", lend.since);
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            println!("{line}");
        } else if std::env::var_os("KEYHOLE_TURNS").is_some() {
            eprintln!("{line}");
        }
    }

    /// What the load says of the batch's rows where KEYHOLE_LEND asked to lend them: lent or
    /// not, and the budget VRAM had holding all a lent load holds, found in how long.
    pub fn lending(&self) -> Option<String> {
        let (holding, secs) = self.probe?;
        let gb = |bytes: u64| bytes as f64 / 1e9;
        let found = match holding {
            Ok((budget, used)) => format!("holding all a lent load holds, {:.2} GB of VRAM, its budget was {:.2} GB (found in {secs:.2} s)", gb(used), gb(budget)),
            Err(Some((budget, used, left))) => format!("the card had no room for all a lent load holds, {:.2} GB of VRAM: holding {:.2} GB, its budget was {:.2} GB (found in {secs:.2} s)", gb(used + left), gb(used), gb(budget)),
            Err(None) => format!("the driver reports no VRAM budget to hold it against (found in {secs:.2} s)"),
        };
        let Some(lend) = self.lend.as_ref() else {
            let short = if holding.is_ok() { format!(", which leaves less than the {:.2} GB the load keeps free", spare() / 1e9) } else { String::new() };
            return Some(format!("  the batch's rows are not lent: {found}{short}; batches of up to {} positions, as without KEYHOLE_LEND", self.batch_max));
        };
        let held = (0..self.slot.len()).filter(|&id| self.home[id / self.experts] == lend.buffer && self.slot[id] != NONE).count();
        let layers = (0..self.layers).filter(|&l| self.home[l] == lend.buffer).count();
        Some(format!("  the batch's rows for {} positions share {:.2} GB of VRAM with {held} of the experts in VRAM, those of {layers} layers, in {} slots of the rows' part past {LEND_FROM} positions: a longer piece takes them while it runs; {found}", self.made, lend.bytes as f64 / 1e9, lend.holes.len()))
    }

    /// What the load says of the experts in VRAM that are where a full context's keys go
    /// (`make_room`), if there are any: how many leave as it fills, how often, how many stay;
    /// or that they all have a slot to move to and stay (a pinned hot set).
    pub fn leaving(&self) -> Option<String> {
        let (one, experts) = (self.store.expert_bytes(), self.experts);
        // A full context's reach in each buffer: the head's two have their own (`head_room`).
        let (full, full_head) = (reach(self.key_room(self.ctx), self.ctx, self.key_bytes, one), reach(self.ctx, self.ctx, self.key_bytes, one));
        let full_of = |b: usize| if self.head_room.is_some_and(|homes| homes.contains(&b)) { full_head } else { full };
        let lent = self.lend.as_ref().map(|lend| lend.buffer); // the rows' block, which holds no keys
        let keyed: Vec<usize> = (0..self.slot.len()).filter(|&id| self.slot[id] != NONE && Some(self.home[id / experts]) != lent).collect();
        let mut held = vec![(0, 0); self.home.iter().max().map_or(0, |&b| b + 1)]; // [buffer]: its experts, its slots
        let mut size = vec![one; held.len()]; // [buffer]: its slots' bytes (`ones`)
        for &id in &keyed {
            let b = self.home[id / experts];
            size[b] = self.ones[id / experts];
            held[b] = (held[b].0 + 1, (self.hot[id / experts].size() / size[b] as u64) as usize);
        }
        let stay: usize = held.iter().zip(&size).enumerate().map(|(b, (&(count, slots), &size))| count.min(slots.saturating_sub(below(full_of(b), one, size)))).sum();
        let under = keyed.iter().filter(|&&id| (self.slot[id] as usize) < below(full_of(self.home[id / experts]), one, self.ones[id / experts])).count();
        let keys = match stay < keyed.len() {
            true => Some(format!("  {} of the experts in VRAM are where a full context's keys and values go: they leave as it fills, a buffer's one every {} positions, and {stay} stay", keyed.len() - stay, one / self.key_bytes)),
            false if under > 0 => Some(format!("  {under} of the experts in VRAM are where a full context's keys and values go: each has a slot to move to as it fills, and all {stay} stay")),
            false => None,
        };
        // KEYHOLE_HEAD_ROOM: what the head's two buffers hold, or why they hold nothing but its keys and values.
        let head = match self.head_room {
            Some(homes) => {
                let layers = (0..self.layers).filter(|&l| homes.contains(&self.home[l])).count();
                let held = keyed.iter().filter(|&&id| homes.contains(&self.home[id / experts])).count();
                Some(format!("  the drafting head's keys and values share their buffers with {held} experts of {layers} layers (KEYHOLE_HEAD_ROOM): they leave as its keys reach them, all by a full context"))
            }
            None => self.head_room_note.clone(),
        };
        match (keys, head) {
            (Some(keys), Some(head)) => Some(format!("{keys}\n{head}")),
            (keys, head) => keys.or(head),
        }
    }

    /// Experts RAM holds, and whether Windows agreed to keep them from being paged out.
    pub fn ram(&self) -> (usize, bool) {
        (self.store.slots, self.store.locked)
    }

    /// With KEYHOLE_RAM_FILL=1, after the load, once the mode is set: where RAM has room for every expert VRAM does not
    /// hold (`held_whole`) and the mode waits for the drive, starts reading those RAM lacks, in the experts' order, and
    /// returns how many; they are not waited for (`ram_settled`). The load puts in RAM the experts the warm-up used
    /// lately, a part of them, and the copies of VRAM's that it read on their way there: a process's first read then
    /// waits for the drive at the others (the code prompt's 1,354 tokens, read as a process's first: the CPU's experts 6
    /// to 9 ms of a layer waiting for the drive and its moves 2 to 6 ms more, of 32 to 38 a layer). Off unless asked
    /// for: they take empty slots and then those of the copies of VRAM's experts read first, and which of VRAM's
    /// experts a long piece lends the CPU follows from the copies RAM holds (`scratch_choice`), so a long read's numbers
    /// are then others where the CPU takes such (`vram_to_cpu`). Never waiting, a pick's stand-in follows from what RAM
    /// holds: nothing is read there.
    pub fn ram_fill(&mut self) -> io::Result<usize> {
        if self.no_wait || !self.held_whole() || !std::env::var_os("KEYHOLE_RAM_FILL").is_some_and(|v| v == "1") {
            return Ok(0);
        }
        let ids: Vec<u32> = (0..(self.layers * self.experts) as u32).filter(|&id| self.slot[id as usize] == NONE && !self.store.holds(id)).collect();
        self.store.prefetch(&ids)?;
        Ok(ids.len())
    }

    /// Waits until RAM holds the experts `ram_fill` started reading.
    pub fn ram_settled(&mut self) -> io::Result<()> {
        self.store.settled()
    }
}
