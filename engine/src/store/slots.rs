//! What RAM's slots hold: filling them from the file or from VRAM's copies, reading ahead, waiting, counting
//! uses and keeping by worth, pinning, and keeping and putting back what they held.

use super::copy::{ns, Copy, Form};
use super::readers::{BEHIND, WAITED};
use super::{room_of, Store, VirtualAlloc, VirtualFree, VirtualLock, VirtualUnlock, NONE, PAGE};
use crate::mxfp4::join_streamed;
use crate::tiers::Worth;
use std::io::{self, Write as _};

impl Store {
    /// Puts `id` in the slot unused the longest (of equals, the first; never a pinned one), or
    /// kept by worth in the least worthy's (tiers::Worth::least), and starts its three reads;
    /// or with `from` (`prefetch_from`) its copy from there. Read ahead and kept by worth, it
    /// enters with `uses` more uses counted (`prefetch_counted`).
    fn fill(&mut self, id: u32, ahead: bool, from: Option<*const u8>, uses: f64) -> io::Result<()> {
        // Everything asked for in this call carries `now`, so the oldest slot is never one of them.
        let slot = match &mut self.worth {
            None => (0..self.slots).filter(|&s| !self.pinned[s]).min_by_key(|&s| self.used[s]),
            Some(w) => w.least(&self.owner, &self.used, &self.pinned, self.now),
        };
        let slot = slot.expect("RAM holds no experts");
        // Its last read may still be on its way: wait rather than take another slot, so that
        // which expert makes room does not depend on how fast the SSD is.
        self.empty(slot)?;
        self.settle(slot, Some(id as usize / self.experts))?;
        (self.used[slot], self.ahead[slot]) = (self.now, ahead);
        match from {
            // An expert the token needs now goes to the front of the line; one read ahead waits its turn.
            None => self.load(slot, id, !ahead),
            // Held and on its way as a read is, until `copy` has put its bytes in place.
            Some(from) => {
                (self.owner[slot], self.slot_of[id as usize], self.pending[slot]) = (id, slot as u32, 3);
                self.copies.push_back(Copy { slot: slot as u32, from, done: 0 });
                self.from_vram += 1;
            }
        }
        match &mut self.worth {
            Some(w) if ahead || self.quiet => {
                w.entered(id, slot);
                if uses > 0.0 {
                    w.credit(id, slot, uses);
                }
            }
            Some(w) => w.used(id, slot),
            None => {}
        }
        Ok(())
    }

    /// Where a slot keeps only its expert's pages (`rooms`): makes `slot`, which holds no expert and has no read on
    /// its way, keep what an expert of `layer` takes of its three regions, or nothing. Pages it lacks are taken
    /// (and locked by what fills them: the thread that reads them, `carry_out`, or `copy_kq` before its copy);
    /// those past the expert's are given back. So RAM's pages are those of the experts it holds, never more than
    /// the room it was opened with (`held`), and those of a slot whose expert left for VRAM (`give`) until the
    /// next expert in takes it, which is the first that comes.
    fn settle(&mut self, slot: usize, layer: Option<usize>) -> io::Result<()> {
        if self.rooms.is_empty() {
            return Ok(());
        }
        for part in 0..3 {
            let (have, want) = (self.rooms[slot][part], layer.map_or(0, |l| room_of(self.sizes[l][part])));
            // Safety: pages of this slot's region, inside the store's reservation.
            let at = |bytes: usize| unsafe { self.ram.add(self.region_at(slot, part) + bytes) };
            if want > have {
                if unsafe { VirtualAlloc(at(have), want - have, 0x1000, 4) }.is_null() {
                    return Err(io::Error::last_os_error());
                }
            } else if want < have {
                unsafe {
                    VirtualUnlock(at(want), have - want);
                    VirtualFree(at(want), have - want, 0x4000); // decommit: the pages go back, the addresses stay
                }
            }
            self.rooms[slot][part] = want;
        }
        if self.locked && super::LOCK_LOST.load(std::sync::atomic::Ordering::Relaxed) {
            self.locked = false; // said once: the pages that come from here on can be paged out
            eprintln!("  RAM: the experts' pages are no longer locked: the PC has less free than at the load");
        }
        Ok(())
    }

    /// Locks the pages `slot` keeps, before a copy from VRAM fills them (`copy_kq`), where the store is locked.
    fn hold(&mut self, slot: usize) {
        if self.rooms.is_empty() || !self.locked {
            return;
        }
        for part in 0..3 {
            // Safety: the slot's own pages, taken by `settle`.
            if unsafe { VirtualLock(self.ram.add(self.region_at(slot, part)), self.rooms[slot][part]) } == 0 {
                super::LOCK_LOST.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// Waits for the reads into `slot`, and for the GPU if it may still read the slot's bytes
    /// (`reading`), then makes it hold no expert: whatever goes into it next is written after.
    fn empty(&mut self, slot: usize) -> io::Result<()> {
        if self.gpu_reads[slot] {
            if let Some(wait) = self.gpu_read.as_ref() {
                let t0 = std::time::Instant::now();
                wait(); // every read the GPU was given is done: none of the marks holds any more
                self.gpu_waited = (self.gpu_waited.0 + 1, self.gpu_waited.1 + t0.elapsed().as_secs_f64());
            }
            self.gpu_reads.fill(false);
        }
        self.wait_for(&[slot as u32])?;
        if self.owner[slot] != NONE {
            self.slot_of[self.owner[slot] as usize] = NONE;
            self.owner[slot] = NONE;
        }
        Ok(())
    }

    /// Waits for every read into these slots, first moving those no thread has taken to the front of the line.
    /// A slot whose bytes are a copy's (`prefetch_from`) gets them here.
    fn wait_for(&mut self, slots: &[u32]) -> io::Result<()> {
        let slots: Vec<u32> = slots.iter().copied().filter(|&s| self.pending[s as usize] > 0).collect();
        if slots.is_empty() {
            return Ok(());
        }
        if self.copies.iter().any(|c| slots.contains(&c.slot)) {
            self.copy_where(|slot| slots.contains(&slot));
        }
        let slots: Vec<u32> = slots.into_iter().filter(|&s| self.pending[s as usize] > 0).collect();
        if slots.is_empty() {
            return Ok(());
        }
        let (began, from) = (ns(self.t0), self.log.as_ref().map_or(0, |log| log.1.len()));
        let moved = self.readers.hurry(&slots);
        let reads = slots.iter().map(|&s| self.pending[s as usize] as usize).sum::<usize>();
        self.hurried[0] += moved;
        self.hurried[1] += reads - moved;
        while slots.iter().any(|&s| self.pending[s as usize] > 0) {
            self.finish(true)?;
        }
        if let Some((_, log)) = &mut self.log {
            // The reads reported meanwhile into the slots waited for are the ones the wait was for.
            log[from..].iter_mut().filter(|r| slots.contains(&((r[7] >> 8) as u32))).for_each(|r| r[7] |= WAITED);
            log.push([1, began, ns(self.t0), slots.len() as u64, reads as u64, moved as u64, 0, 0]);
        }
        Ok(())
    }

    /// Where the bytes of copies come from (`prefetch_from`) is the caller's memory, and `copied`
    /// says whether it holds them yet; it is asked again while it says no, so it must come to say
    /// yes by itself (an event the GPU sets once its copy is done).
    pub fn copies_from(&mut self, copied: Box<dyn Fn() -> bool>) {
        self.copied = Some(copied);
    }

    /// Puts up to `blocks` more blocks of the first copy on its way in place, if its memory
    /// holds them yet (`copies_from`). Returns whether it did: false if there is none, or not yet.
    /// What `get` gave stays valid: a copy writes only into a slot nothing may read before it arrives.
    pub fn copy_some(&mut self, blocks: usize) -> bool {
        if self.copies.is_empty() || !self.copied.as_ref().is_some_and(|copied| copied()) {
            return false;
        }
        self.copy(0, blocks);
        true
    }

    /// Puts every copy on its way in place, once its memory holds them (waited for, spinning).
    pub fn copy_all(&mut self) {
        self.copy_where(|_| true);
    }

    /// Puts the copies into the slots `which` names in place, waiting, spinning, until their memory holds them.
    fn copy_where(&mut self, which: impl Fn(u32) -> bool) {
        if !self.copies.iter().any(|c| which(c.slot)) {
            return;
        }
        let copied = self.copied.as_ref().expect("a copy with nowhere to come from");
        while !copied() {
            std::hint::spin_loop();
        }
        let mut at = 0;
        while at < self.copies.len() {
            match which(self.copies[at].slot) {
                true => self.copy(at, usize::MAX), // it leaves the line
                false => at += 1,
            }
        }
    }

    /// Up to `most` more blocks of the copy at `at` in the line, as the file has them, into its
    /// slot's three matrices; once all of them are, its expert has arrived and leaves the line.
    fn copy(&mut self, at: usize, most: usize) {
        if !self.kinds.is_empty() {
            return self.copy_kq(at, most);
        }
        let (head, body) = (self.format.head(), self.format.body());
        let per = self.stored / (head + body); // blocks of one matrix
        let (slot, from, done) = (self.copies[at].slot, self.copies[at].from, self.copies[at].done);
        let (id, end) = (self.owner[slot as usize], done.saturating_add(most).min(3 * per));
        let mut now = done;
        while now < end {
            let (part, first) = (now / per, now % per);
            let last = per.min(first + (end - now));
            let skew = (self.offset(id, part) % PAGE as u64) as usize;
            // Safety: `from` holds the expert's three matrices, as `prefetch_from`'s caller promised,
            // until this copy has left the line; the slot's region is this store's, and nothing
            // reads it while its expert is on its way (`matrix`).
            let (src, dst) = unsafe {
                (std::slice::from_raw_parts(from.add(part * self.stored), self.stored), std::slice::from_raw_parts_mut(self.ram.add(self.region_at(slot as usize, part) + skew), self.stored))
            };
            // Past the caches: the CPU's experts read RAM's, and these lines would go to memory while they do.
            join_streamed(src, dst, head, body, first..last);
            now += last - first;
        }
        self.copies[at].done = now;
        if now == 3 * per {
            self.pending[slot as usize] = 0;
            self.copies.remove(at);
        }
    }

    /// `copy` of an expert of K-quants: its matrices from VRAM's layout (kquant_kernels::pack_expert:
    /// gate, up and down one after another, a split packing's bodies of every block before the
    /// blocks' tails) back into the file's, in its slot's three regions. `most` counts blocks of
    /// 32 weights, as for the other formats (COPY_BLOCKS's bytes): an eighth as many of 256.
    fn copy_kq(&mut self, at: usize, most: usize) {
        let (slot, from, done) = (self.copies[at].slot, self.copies[at].from, self.copies[at].done);
        if done == 0 {
            self.hold(slot as usize);
        }
        let (id, kq) = (self.owner[slot as usize], crate::kquant_kernels::vram_bytes);
        let (l, per) = (id as usize / self.experts, self.cols * self.ff / 256); // blocks of 256 in each of the three matrices
        let (kinds, gate) = (self.kinds[l], crate::kquant_kernels::Layout::new(self.cols, self.ff, self.kinds[l]).gate);
        let end = done.saturating_add(most.div_ceil(8)).min(3 * per);
        let mut now = done;
        while now < end {
            let (part, first) = (now / per, now % per);
            let last = per.min(first + (end - now));
            let skew = (self.offset(id, part) % PAGE as u64) as usize;
            // Safety: `from` holds the expert as VRAM holds it, as `prefetch_from`'s caller promised,
            // until this copy has left the line; the slot's region is this store's, and nothing
            // reads it while its expert is on its way (`matrix`).
            let (src, dst) = unsafe {
                (std::slice::from_raw_parts(from.add(part * 16 * gate), kq(kinds[part], per, 256)), std::slice::from_raw_parts_mut(self.ram.add(self.region_at(slot as usize, part) + skew), self.layer_bytes(l, part)))
            };
            crate::kquant_kernels::unpack_blocks(kinds[part], src, per, dst, first..last);
            now += last - first;
        }
        self.copies[at].done = now;
        if now == 3 * per {
            self.pending[slot as usize] = 0;
            self.copies.remove(at);
        }
    }

    /// Makes the empty `slot` hold `id` and starts its three reads, at the front of the line if `front`.
    fn load(&mut self, slot: usize, id: u32, front: bool) {
        (self.owner[slot], self.slot_of[id as usize], self.pending[slot]) = (id, slot as u32, 3);
        let kind = if self.behind { BEHIND } else { 0 };
        let reads = [0, 1, 2].map(|part| {
            let form = self.levels(id, part).map_or(Form::File, |l| Form::Small(l.number));
            super::copy::Read { kind, ..self.read_of(id, part, self.ram as usize + self.region_at(slot, part), slot as u32, form) }
        });
        self.readers.push(reads, front);
    }

    /// Takes the report of one finished read, waiting for it if `wait`. Returns whether there was one.
    /// A slot whose read failed is emptied; its other reads still finish before it is reused.
    pub(super) fn finish(&mut self, wait: bool) -> io::Result<bool> {
        let called = if wait { ns(self.t0) } else { u64::MAX };
        let (slot, result, [queued, started, done, kind, bytes]) = match wait {
            true => self.readers.done.recv().expect("reader threads are gone"),
            false => match self.readers.done.try_recv() {
                Ok(report) => report,
                Err(_) => return Ok(false),
            },
        };
        if let Some((_, log)) = &mut self.log {
            log.push([0, queued, started, done, ns(self.t0), called, bytes, kind | (slot as u64) << 8]);
        }
        let slot = slot as usize;
        self.pending[slot] -= 1;
        if result.is_err() && self.owner[slot] != NONE {
            self.slot_of[self.owner[slot] as usize] = NONE;
            self.owner[slot] = NONE;
        }
        result.map(|_| true)
    }

    /// Makes sure these experts (layer * experts + expert) are in RAM, reading the missing
    /// ones from the SSD and waiting for any still on their way. Returns how many it read
    /// itself. What it returns stays valid until the next call.
    pub fn get(&mut self, ids: &[u32]) -> io::Result<usize> {
        let missing = self.ask(ids)?;
        self.wait(ids)?;
        Ok(missing)
    }

    /// `get` without the wait: counts these experts as used now and starts reading the missing
    /// ones, at the front of the line. Returns how many those are. `arrived` then says which are
    /// there, and `wait` waits for the others; what RAM holds is as after `get`.
    pub fn ask(&mut self, ids: &[u32]) -> io::Result<usize> {
        self.now += 1;
        while self.finish(false)? {}
        for &id in ids {
            let slot = self.slot_of[id as usize];
            if slot != NONE {
                self.used[slot as usize] = self.now;
                match &mut self.worth {
                    Some(w) if self.quiet => w.entered(id, slot as usize),
                    Some(w) => w.used(id, slot as usize),
                    None => {}
                }
                self.read_ahead[1] += std::mem::take(&mut self.ahead[slot as usize]) as usize;
                self.late += (self.pending[slot as usize] > 0) as usize;
            }
        }
        let missing: Vec<u32> = ids.iter().copied().filter(|&id| self.slot_of[id as usize] == NONE).collect();
        for &id in &missing {
            self.fill(id, false, None, 0.0)?;
        }
        Ok(missing.len())
    }

    /// Waits for the reads of these experts, all held (`ask`), moving those no thread has taken
    /// to the front of the line. Changes nothing of what RAM holds.
    pub fn wait(&mut self, ids: &[u32]) -> io::Result<()> {
        let slots: Vec<u32> = ids.iter().map(|&id| self.slot_of[id as usize]).collect();
        self.wait_for(&slots)
    }

    /// Whether this expert, which RAM holds, had arrived at the store's last call.
    pub fn arrived(&self, id: u32) -> bool {
        self.pending[self.slot_of[id as usize] as usize] == 0
    }

    /// Starts reading these experts into RAM unless they are there or on their way, and
    /// returns at once. Each takes the place of the expert unused the longest (or least worthy).
    pub fn prefetch(&mut self, ids: &[u32]) -> io::Result<()> {
        let ids: Vec<(u32, Option<*const u8>)> = ids.iter().map(|&id| (id, None)).collect();
        self.prefetch_from(&ids)
    }

    /// Waits until every expert on its way into RAM has arrived: the reads started and not waited for (`prefetch`),
    /// and the copies (`prefetch_from`).
    pub fn settled(&mut self) -> io::Result<()> {
        self.readers.hold(false);
        self.copy_all();
        while self.pending.iter().any(|&reads| reads > 0) {
            self.finish(true)?;
        }
        Ok(())
    }

    /// `prefetch`, where an expert given with a place has its bytes there, as VRAM holds them
    /// (kernels::pack_expert: its three matrices split, one after another; the place stays
    /// valid until the expert has arrived, `copy_all` at the latest), and is copied from there
    /// once `copies_from`'s check says so, instead of read from the file. Each takes the slot,
    /// and counts, as `prefetch` would have. With small RAM it is read, as RAM holds another form.
    pub fn prefetch_from(&mut self, ids: &[(u32, Option<*const u8>)]) -> io::Result<()> {
        while self.finish(false)? {}
        for &(id, from) in ids {
            if self.slot_of[id as usize] == NONE {
                self.fill(id, true, from.filter(|_| !self.small() && self.copied.is_some()), 0.0)?;
                self.read_ahead[0] += 1;
            }
        }
        Ok(())
    }

    /// `prefetch_from`, where those read from the file are waited for by nobody: while `hold_behind` says so the drive is not
    /// given them, unless a call comes to wait for one. What RAM holds is as after `prefetch_from`.
    pub fn prefetch_behind(&mut self, ids: &[(u32, Option<*const u8>)]) -> io::Result<()> {
        self.behind = true;
        let done = self.prefetch_from(ids);
        self.behind = false;
        done
    }

    /// Whether the reads of `prefetch_behind` stay with the store for now: the drive has others the GPU waits for.
    pub fn hold_behind(&mut self, on: bool) {
        self.readers.hold(on);
    }

    /// `prefetch`, where kept by worth each expert it reads enters with `uses` more uses counted
    /// than it had: held as if just used, and as if used that many times more lately. Qwen's
    /// rules for what never waiting reads behind the token use it (qwen4.rs `ReadRule`).
    pub fn prefetch_counted(&mut self, ids: &[u32], uses: f64) -> io::Result<()> {
        while self.finish(false)? {}
        for &id in ids {
            if self.slot_of[id as usize] == NONE {
                self.fill(id, true, None, uses)?;
                self.read_ahead[0] += 1;
            }
        }
        Ok(())
    }

    /// From now on, kept by worth, the calls but `touch` count no use (`quiet`, qwen4.rs
    /// `ReadRule`): a batch's piece then counts each position's uses by its touches alone, as
    /// lab/qdrive.py counts them, not one more for each expert at the piece's first position.
    pub fn quiet(&mut self, on: bool) {
        self.quiet = on;
    }

    /// Kept by worth, counts a use of each of `ids` that RAM does not hold, as `touch` does of
    /// those it holds: so that a count is of every use, in RAM or not (a batch's piece whose
    /// experts RAM let go before its end, qwen4.rs `ReadRule`). Without the rule nothing.
    pub fn count_unheld(&mut self, ids: &[u32]) {
        if let Some(w) = &mut self.worth {
            ids.iter().filter(|&&id| self.slot_of[id as usize] == NONE).for_each(|&id| w.counted(id));
        }
    }

    /// Kept by worth, the uses of this expert, in RAM or not, faded to now; otherwise 0.
    pub fn uses(&self, id: u32) -> f64 {
        self.worth.as_ref().map_or(0.0, |w| w.count(id))
    }

    /// Whether RAM holds this expert, or its read has started.
    pub fn holds(&self, id: u32) -> bool {
        self.slot_of[id as usize] != NONE
    }

    /// Counts the experts of `ids` that RAM holds as just used, without waiting for any.
    pub fn touch(&mut self, ids: &[u32]) {
        self.now += 1;
        for &id in ids {
            let slot = self.slot_of[id as usize];
            if slot != NONE {
                self.used[slot as usize] = self.now;
                if let Some(w) = &mut self.worth {
                    w.used(id, slot as usize);
                }
            }
        }
    }

    /// `tokens` positions at once: each position's experts `touch`ed, then, with `outside` (the read rule's count of
    /// every use), those of them it names counted where RAM does not hold them (`count_unheld`), then `token`. Position
    /// t's k-th expert of layer l is `routed[(t * layers + l) * per_token + k]`. What a slot and an expert's numbers take
    /// follows from the expert's own uses alone, in the positions' order, so each layer's experts are counted by a task
    /// of the pool's and every number is the one those calls leave, one position after another. With KEYHOLE_SSD_LOG,
    /// which records each position's end, the calls themselves.
    pub fn touch_run(&mut self, tokens: usize, routed: &[u32], outside: Option<&(dyn Fn(u32) -> bool + Sync)>) {
        let (layers, experts, per) = (self.layers, self.experts, self.per_token);
        assert!(routed.len() >= tokens * layers * per, "the routing of {tokens} positions");
        if self.log.is_some() {
            for t in 0..tokens {
                let ids: Vec<u32> = (0..layers * per).map(|i| (i / per * experts) as u32 + routed[t * layers * per + i]).collect();
                self.touch(&ids);
                if let Some(outside) = outside {
                    self.count_unheld(&ids.iter().copied().filter(|&id| outside(id)).collect::<Vec<u32>>());
                }
                self.token();
            }
            return;
        }
        let (slot_of, used, slots, now) = (&self.slot_of, self.used.as_mut_ptr() as usize, self.used.len(), self.now);
        let worth = self.worth.as_mut().map(|w| w.run());
        crate::cpu::run(layers, &|l: usize| {
            for t in 0..tokens {
                for &e in &routed[(t * layers + l) * per..][..per] {
                    assert!((e as usize) < experts, "expert {e} of a layer of {experts}");
                    let id = (l * experts) as u32 + e;
                    let slot = slot_of[id as usize];
                    if slot != NONE {
                        assert!((slot as usize) < slots, "slot {slot} of {slots}");
                        // Safety: a slot holds one expert, here one of layer l, whose numbers and slot are this task's alone.
                        unsafe {
                            *(used as *mut u64).add(slot as usize) = now + t as u64 + 1;
                            if let Some(w) = &worth {
                                w.used(t as u32, id, Some(slot as usize));
                            }
                        }
                    } else if let (Some(w), true) = (&worth, outside.is_some_and(|outside| outside(id))) {
                        // Safety: an expert of layer l, whose numbers are this task's alone.
                        unsafe { w.used(t as u32, id, None) };
                    }
                }
                if let Some(w) = &worth {
                    // Safety: layer l's experts' counts are this task's alone.
                    unsafe { w.faded(l * experts, (l + 1) * experts) };
                }
            }
        });
        self.now += tokens as u64;
        if let Some(w) = &mut self.worth {
            w.ran(tokens as u32);
        }
    }

    /// What `touch`, `count_unheld` and `token` change: each slot's last use, the store's clock, and the numbers kept
    /// by worth (to hold `touch_run` against those calls: qwen4/batch.rs `pieces_touch`, KEYHOLE_TOUCH=check).
    pub fn touched(&self) -> (Vec<u64>, u64, Option<Worth>) {
        (self.used.clone(), self.now, self.worth.clone())
    }

    /// Puts back what `touched` gave.
    pub fn touched_back(&mut self, (used, now, worth): (Vec<u64>, u64, Option<Worth>)) {
        (self.used, self.now, self.worth) = (used, now, worth);
    }

    /// Counts the experts of `ids` that RAM holds as the least recently used of all: they make
    /// room first (a pinned one still never does), kept by worth the least worthy of them first.
    pub fn age(&mut self, ids: &[u32]) {
        ids.iter().map(|&id| self.slot_of[id as usize]).filter(|&s| s != NONE).for_each(|s| self.used[s as usize] = 0);
    }

    /// From now on the expert that makes room is the least worthy (module documentation), its
    /// count of uses fading to half in `half` tokens. Every count starts at zero.
    pub fn keep_by_worth(&mut self, half: u32) {
        self.worth = Some(Worth::new(self.layers * self.experts, self.slots, half));
    }

    /// A position is over (module documentation). Nothing, unless kept by worth or logged.
    pub fn token(&mut self) {
        if let Some(w) = &mut self.worth {
            w.token();
        }
        if let Some((_, log)) = &mut self.log {
            log.push([2, ns(self.t0), 0, 0, 0, 0, 0, 0]);
        }
        self.log_out();
    }

    /// The log's records so far go to its file.
    pub(super) fn log_out(&mut self) {
        if let Some((file, log)) = &mut self.log {
            if let Err(e) = file.write_all(&log.drain(..).flatten().flat_map(u64::to_le_bytes).collect::<Vec<u8>>()) {
                eprintln!("KEYHOLE_SSD_LOG: {e}");
            }
        }
    }

    /// Keeps `id`, which RAM holds, where it is: no other expert takes its slot until `give`
    /// or `unpin`. Waits for its read if it is still on its way. Its matrices (`matrix`) stay
    /// valid and unchanged meanwhile, whatever else is called.
    pub fn pin(&mut self, id: u32) -> io::Result<()> {
        let slot = self.slot_of[id as usize] as usize;
        self.wait_for(&[slot as u32])?;
        self.pinned[slot] = true;
        Ok(())
    }

    pub fn unpin(&mut self, id: u32) {
        self.pinned[self.slot_of[id as usize] as usize] = false;
    }

    /// The GPU reads the bytes of `ids`, which RAM holds, in work given to it (qwen4/direct.rs): no
    /// expert's bytes are written into their slots until `wait`, given before (`gpu_reads_from`),
    /// says that it has, whichever expert a call puts there. Which slot a call takes is as it was:
    /// only the writing waits. Returns the slots, for `gpu_read`.
    pub fn gpu_reading(&mut self, ids: &[u32]) -> Vec<u32> {
        let slots: Vec<u32> = ids.iter().map(|&id| self.slot_of[id as usize]).collect();
        slots.iter().for_each(|&s| self.gpu_reads[s as usize] = true);
        slots
    }

    /// The GPU has read the bytes of `slots` (`gpu_reading`).
    pub fn gpu_read(&mut self, slots: &[u32]) {
        slots.iter().for_each(|&s| self.gpu_reads[s as usize] = false);
    }

    /// How to wait until the GPU has read every slot `gpu_reading` named.
    pub fn gpu_reads_from(&mut self, wait: Box<dyn Fn()>) {
        self.gpu_read = Some(wait);
    }

    /// `id`, pinned, leaves RAM: its slot is left empty, to be filled before any other.
    pub fn give(&mut self, id: u32) {
        let slot = self.slot_of[id as usize] as usize;
        // Its pages stay (`rooms`): the GPU may still read them, as `empty` knows; the next expert in takes this
        // slot, and `settle` then makes its pages that expert's.
        (self.pinned[slot], self.ahead[slot], self.slot_of[id as usize], self.owner[slot], self.used[slot]) = (false, false, NONE, NONE, 0);
    }

    /// Remembers which expert each slot holds and when each was last used, for `restore`.
    pub fn keep(&mut self) {
        self.kept = (self.owner.clone(), self.used.clone(), self.now, self.worth.clone());
    }

    /// Puts back what RAM held at `keep`, slot by slot and with the same last uses (and counts,
    /// kept by worth), so that it goes on from there as it did then; reads the experts it no
    /// longer holds, and waits for them. Returns how many it read.
    pub fn restore(&mut self) -> io::Result<usize> {
        self.readers.hold(false);
        self.copy_all(); // no reader reports a copy
        let differ: Vec<usize> = (0..self.slots).filter(|&s| self.owner[s] != self.kept.0[s]).collect();
        for &slot in &differ {
            self.empty(slot)?;
            self.settle(slot, None)?;
        }
        let mut read = 0;
        for &slot in &differ {
            let id = self.kept.0[slot];
            if id != NONE {
                self.settle(slot, Some(id as usize / self.experts))?;
                self.load(slot, id, false);
                read += 1;
            }
        }
        self.used.copy_from_slice(&self.kept.1);
        (self.now, self.ahead, self.worth, self.quiet) = (self.kept.2, vec![false; self.slots], self.kept.3.clone(), false);
        while self.pending.iter().any(|&p| p > 0) {
            self.finish(true)?;
        }
        Ok(read)
    }
}
