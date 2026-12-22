//! A token's step (`step`, `write`): a run of the layers on the GPU and the CPU, and what
//! never waiting and recording switch on.

use super::*;

/// Whether a pass's guess (`Qwen4::guess_step`) is the caller's own draw where its draws are known
/// (`Qwen4::guess_drawn`). KEYHOLE_GUESS_DRAWN=0: the GPU's most likely token, as before.
fn guess_drawn() -> bool {
    static DRAWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DRAWN.get_or_init(|| std::env::var_os("KEYHOLE_GUESS_DRAWN").map_or(true, |v| v != "0"))
}

/// Whether a run whose commands were made ahead has the next runs' commands made by a thread of
/// its own (`step_inner`). KEYHOLE_MAKER=0: a layer of them between two of its CPU parts, as before.
fn maker() -> bool {
    static MAKER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MAKER.get_or_init(|| std::env::var_os("KEYHOLE_MAKER").map_or(true, |v| v != "0"))
}

/// The last layers of a run made ahead that go to the GPU in a submission of their own, after
/// the one of its other layers, or 0 for one submission of all (KEYHOLE_REAP=0, as before).
/// wgpu lets go of a submission's command buffers at the first submission or poll that finds it
/// done, which took the CPU some 1 ms of a pass on a Ryzen 9 5900X: on the main thread, at the
/// first submission after the run's last layer, while the logits waited. With the run in two
/// submissions, the thread that makes the next runs' commands polls once it has made them, and
/// lets go of the first submission's command buffers while this thread does the last layers'
/// CPU parts. The same commands in the same order, so the same bits.
fn reap_layers() -> usize {
    static REAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *REAP.get_or_init(|| std::env::var("KEYHOLE_REAP").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

/// Whether the thread that makes the next runs' commands also makes the head's chain's
/// (`draft::Chain`) once it has made those, where they were made after the run's last layer, while
/// the CPU had the logits to wait for (`Qwen4::guess_step`): some 0.7 ms of a pass's CPU on a Ryzen
/// 9 5900X. KEYHOLE_CHAIN_AHEAD=0: as before. The chain's command buffers are alike for every
/// chain, so the commands and the bits are the same.
fn chain_by_maker() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_CHAIN_AHEAD").map_or(true, |v| v != "0"))
}

/// `Enc` given to the thread that makes the next runs' commands (`step_inner`).
struct Making<'a>(Enc<'a>);

/// The head's chain given to that thread (`chain_by_maker`).
struct ChainMaking<'a>(&'a mut draft::Chain);

// Safety: the chain's pointers are to RAM that only the run's own thread reads and writes
// outside `Chain::encode`, which touches none of them; the thread has the chain alone meanwhile.
unsafe impl Send for ChainMaking<'_> {}

// Safety: every field of `Enc` is Sync, the cache warm-up's too (`WarmUp`).
unsafe impl Send for Making<'_> {}

/// Whether the commands behind a run's last layer (`guess_found`'s, `head_run`'s catch-up and
/// `guess_step`'s) go in one submission, not three: on an RX 9070 XT a submission of one small
/// command buffer took 446 us of the CPU at the median, in the time the CPU waits for the logits
/// (results/rx9070xt-host.md). The same commands in the same order; the queue's writes of `head_run`
/// go before the best's kernels, which read none of what they write. KEYHOLE_ONE_SUBMIT=0: as
/// before.
fn one_submit() -> bool {
    static ONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONE.get_or_init(|| std::env::var_os("KEYHOLE_ONE_SUBMIT").is_none_or(|v| v != "0"))
}

/// Whether the thread that makes the next runs' commands first makes this run's commands behind
/// its last layer (draft.rs `Behind`: `guess_found`'s best and `head_run`'s catch-up), so that the
/// CPU does not encode them after the last layer, where on an RX 9070 XT they took 130 to 300 us.
/// The same commands. KEYHOLE_BEHIND_AHEAD=0: as before.
fn behind_ahead() -> bool {
    static AHEAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var_os("KEYHOLE_BEHIND_AHEAD").is_none_or(|v| v != "0"))
}

impl Qwen4 {
    /// Whether a pass's checking run may go in halves (`Split::half`, `Split::by_share`), where the
    /// run has no cache warm-up (`step_inner`).
    pub(super) fn halving(&self) -> bool {
        self.split.as_ref().is_some_and(|s| s.half.is_some() && (!s.by_share || self.cpu_share >= SHARE))
    }

    /// Whether the next run has the cache warm-up (`WarmUp`; with KEYHOLE_WARM=share only while the
    /// CPU computes SHARE of the picks or more, `cpu_share`).
    pub(super) fn warming(&self) -> bool {
        self.warm_up.is_some() && (!self.warm_share || self.cpu_share >= super::warm_share_from() || self.warm_beside())
    }

    /// Whether the next run's cache warm-up runs beside each layer's VRAM experts, not behind them: with
    /// KEYHOLE_WARM=share, while the CPU computes less than SHARE of the picks, in runs that go as reels. There two
    /// layers in three do not wait for the CPU, and a read behind the experts became a wait of its own: 0.36 ms of a
    /// pass off the layers up to their picks, 0.45 more idle. Beside them it takes 0.29 off for 0.09 more in the
    /// experts. The same bits: the read writes nothing a kernel computes with. KEYHOLE_WARM_BESIDE=0: none below SHARE,
    /// as before.
    pub(super) fn warm_beside(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var_os("KEYHOLE_WARM_BESIDE").is_none_or(|v| v != "0"));
        on && self.gpu.reels && self.warm_up.is_some() && self.warm_share && self.cpu_share < super::warm_share_from() && !self.halving()
    }

    /// Writes a line to the trace, if one is kept.
    pub(super) fn traced(&mut self, line: impl FnOnce(&Qwen4) -> String) {
        if self.trace.is_some() {
            let line = line(self);
            let _ = writeln!(self.trace.as_mut().unwrap(), "{line}");
        }
    }

    /// From now on a step never waits for the SSD (module documentation): `ahead` must be 0
    /// (reading the next layer's guesses within a token is not
    /// built), `wanted` as its field says. Setting `no_wait` alone does the same at the next
    /// step, batch or restart.
    pub fn never_wait(&mut self, ahead: usize, wanted: usize) -> io::Result<()> {
        assert!(ahead == 0, "never waiting, reading ahead within a token is not built: --no-wait 0 only");
        (self.no_wait, self.wanted) = (true, wanted);
        self.switch_on()
    }

    /// What never waiting needs once: the embedding table in RAM (its row would wait behind the
    /// experts on their way), and what VRAM and RAM hold
    /// now, for `restart`.
    pub(super) fn switch_on(&mut self) -> io::Result<()> {
        if !self.no_wait || !self.kept.is_empty() {
            return Ok(());
        }
        if self.table.is_empty() {
            self.table = self.embed_table()?;
        }
        self.copied(); // the moves that arrive late are VRAM's before what VRAM holds is kept (moves.rs `Late`)
        self.store.keep();
        (self.kept, self.kept_first, self.kept_head_first) = (self.slot.clone(), self.first, self.head_first);
        Ok(())
    }

    /// Layer `l`'s mask for its router into mask_host, for the GPU to copy in: the experts VRAM
    /// or RAM holds (RAM from the moment a read starts).
    pub(super) fn mask_to_host(&self, l: usize) {
        mask_to_host(&self.slot, &self.store, self.experts, self.mask_out, l);
    }

    /// With `record`, room for h of every layer of RECORDED positions (126 MB), made the first
    /// time it is needed, so that VRAM holds it only for the commands that record.
    pub(super) fn record_room(&mut self) {
        let bytes = (self.layers * self.recorded() * self.d * 4) as u64;
        if self.record && self.record_buffer.size() < bytes {
            self.record_buffer = self.gpu.storage(bytes);
            self.rows.record_staging = self.gpu.staging(bytes);
            self.ahead.clear(); // commands made ahead copy into the buffers that were
            self.gpu.wait();
            self.reels.clear();
        }
    }

    /// Every router may pick every expert again: exact.
    pub(super) fn exact_mask(&mut self) {
        if !self.mask_exact {
            self.gpu.queue.write_buffer(&self.mask, 0, &vec![0xff; self.layers * MASKS as usize]);
            self.gpu.queue.write_buffer(&self.rule, 0, &k::rule(0, 0, 0.0));
            self.mask_exact = true;
        }
    }

    /// Runs one token through the model. Returns the logits of the token after it. After an
    /// error the sequence is half done, and every step and batch refuses to run until `rewind`
    /// or `restart` has started it over.
    pub fn step(&mut self, token: u32) -> io::Result<&[f32]> {
        let began = Instant::now();
        if let Some(t) = &mut self.times {
            t.enter();
        }
        self.fits(&[token])?;
        self.lend_back()?; // the rows lent: a read is over when a token is written
        self.begin()?;
        let tally = self.tally();
        self.step_inner(&[token], false, false)?;
        self.wrote(tally);
        self.lent_reads();
        if let Some(lookup) = &mut self.lookup {
            lookup.put(self.pos - 1, &[token]); // the context's tokens, for copies out of them (lookup.rs)
        }
        // The head, if it is loaded, keeps up: the position's entry in its cache.
        if self.head.is_some() {
            self.head_run(self.pos - 1, &[token], 1, false, Some(0), 1);
        }
        self.keep(EVERY);
        self.broken = false;
        if let Some(t) = &mut self.times {
            t.left = Some(Instant::now());
        }
        self.watched(1, began);
        Ok(&self.logits)
    }

    /// The picks so far by where their experts were, and those stood in for (`wrote`).
    pub(super) fn tally(&self) -> [usize; 4] {
        [self.stats.from_vram, self.stats.from_ram, self.stats.from_ssd, self.stats.substitutes]
    }

    /// Counts the positions whose picks `routed` holds as written: what written tokens use
    /// keeps its place in VRAM across a prompt's pieces (`piece`), and KEYHOLE_TURNS says where
    /// they found their experts (`tally` before their run; of a pass, the positions taken back
    /// are among the picks, not among the tokens).
    pub(super) fn wrote(&mut self, tally: [usize; 4]) {
        let (layers, used, experts) = (self.layers, self.used, self.experts);
        for (i, row) in self.routed.chunks(used).enumerate() {
            for &e in row.iter().filter(|&&e| e != NONE) {
                self.written[i % layers * experts + e as usize] += 1;
            }
        }
        let after = self.tally();
        self.turn[0] += self.routed.len() / (layers * used);
        (0..4).for_each(|i| self.turn[1 + i] += after[i] - tally[i]);
    }

    /// Writes on from `token`, the last token written and not yet run: runs it and hands `pick`
    /// the logits after it; `pick` returns the token written there and whether the reply goes
    /// on past it. Without the head (`draft` 0) that is a step. With it, a pass
    /// (docs/qwen4-mtp.md section 12): the head drafts the tokens it expects to follow
    /// (`drafts`), the model runs `token` and the drafts as one short run, each position with a
    /// step's bits while no expert moves, and `pick` is asked position by position: while its
    /// token is the draft that was run next and the reply goes on, that draft is the text and
    /// the logits after it follow. The first token of `pick` that is not the draft run next (or
    /// past which the reply does not go on) is the next call's `token`, and the positions run
    /// past it are taken back (`take_back`). So `pick` is called once for every token run that
    /// stays, in order, as `step`'s caller would call it: a sampler draws as it does without
    /// the head, and at temperature 0 the text is the text without it.
    ///
    /// `pick`'s second argument is the token the pass writes at that position where it decides
    /// (KEYHOLE_REJECT, a draft kept by rejection sampling or the token drawn in its place:
    /// `decided`), else None. A caller that draws writes that token in place of its own draw, and
    /// takes its draw's number all the same, so that the draws after it keep their numbers
    /// (`draws`). The token is distributed as the caller's draw.
    pub fn write(&mut self, token: u32, pick: &mut dyn FnMut(Row, Option<u32>) -> (u32, bool)) -> io::Result<()> {
        self.few_for(false);
        let done = self.pass(token, &mut |m: &Qwen4, at: usize| pick(m.row(at), m.decided(at, &m.logits)));
        self.few_done();
        done
    }

    /// `write` for a caller that writes the most likely token at every position, as sampling.rs's
    /// `most_likely` finds it. `go_on` is told each token written and says whether the reply goes
    /// on past it.
    pub fn write_most_likely(&mut self, token: u32, go_on: &mut dyn FnMut(u32) -> bool) -> io::Result<()> {
        self.few_for(true);
        let done = self.pass(token, &mut |m: &Qwen4, at: usize| {
            let best = m.row(at).most_likely();
            (best, go_on(best))
        });
        self.few_done();
        done
    }

    /// The logits of the last run's position `at` as a pick is given them.
    fn row(&self, at: usize) -> Row<'_> {
        let few = self.few.as_ref().and_then(|few| few.pairs.get(at));
        Row { logits: &self.logits[at * self.vocab..][..self.vocab], few: few.map(Vec::as_slice) }
    }

    /// Before a step or batch changes the sequence: refuses if one before it failed half way,
    /// and counts this one as failed until it is done.
    pub(super) fn begin(&mut self) -> io::Result<()> {
        if self.broken {
            return Err(io::Error::other("a step or batch before failed half way through the sequence: rewind or restart it first"));
        }
        self.broken = true;
        (self.ready, self.ready_ok) = ([false; 3], false);
        Ok(())
    }

    /// While a pass waits for a draft step of its chain (draft.rs `Chain`), a part of what the next
    /// run of the model does before its rows and needs no token of it (`step_inner`), where the
    /// pass's moves are planned and none is being packed (`ready_ok`): the moves' copies and the
    /// moves that arrive late (`arrive`), the leavers back into RAM from VRAM's copies of them
    /// (`send_back`, not where they would be read from the drive, which waits for the rows), the
    /// run before's events cleared. Each once; false where none is left. After the chain's last
    /// step they took a pass of four positions some 0.25 ms of the CPU before its first
    /// submission. KEYHOLE_READY=0: none, as before.
    pub(super) fn get_ready(&mut self) -> io::Result<bool> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !self.ready_ok || !*ON.get_or_init(|| std::env::var_os("KEYHOLE_READY").map_or(true, |v| v != "0")) {
            return Ok(false);
        }
        match self.ready {
            [false, ..] => self.arrive(),
            [true, false, _] if self.back.is_some() => self.send_back()?,
            [true, _, false] => {
                for &e in self.events.iter().chain(self.split.iter().flat_map(|s| s.events.iter())).flatten() {
                    self.gpu.reset(e);
                }
                if let Some((_, _, event)) = &self.logits_ram {
                    self.gpu.reset(*event);
                }
            }
            _ => return Ok(false),
        }
        let at = self.ready.iter().position(|&done| !done).expect("one is left");
        let at = if at == 1 && self.back.is_none() { 2 } else { at };
        self.ready[at] = true;
        Ok(true)
    }

    /// A step, or a short run: up to `short` tokens together, every layer for all of them with
    /// the step's hand-off (module documentation), then the output for the last, or with `all`
    /// for each, into `logits` ([position][vocab]). Each position gets what a step gives it
    /// alone, to the bit, while no expert moves. `routed` is then [position][layer][used], and
    /// with `record`, `inputs` and `mixed` [position][layer][d]. `checked`: a pass's checking
    /// run (`write`), of which some positions may be taken back: every position's output is
    /// computed on the run's own rows, which leaves its residual in x, and what only the
    /// positions that stay may do is left to `take_back`: the n-gram history's update, the
    /// moves, the count of tokens for what RAM keeps, the copy the recurrent state is in.
    pub(super) fn step_inner(&mut self, tokens: &[u32], all: bool, checked: bool) -> io::Result<()> {
        let (count, d, layers, used, vocab) = (tokens.len(), self.d, self.layers, self.used, self.vocab);
        let recorded = self.recorded(); // positions a layer has in the record buffer
        assert!(count <= self.short.min(self.rows_room()) && self.pos + count <= self.ctx, "{count} tokens at position {} do not fit a short run of {} in a context of {}", self.pos, self.short, self.ctx);
        assert!(!self.record || count <= recorded, "a run records at most {RECORDED} positions");
        // A pass's checking run of two positions or more goes in two halves (`Split`), its first
        // `split` positions and the others: by rule as near half of them as the card binds them;
        // a run that records, or keeps the router's scores, in one piece.
        let split = self.split.as_ref().and_then(|s| {
            let made = |h: usize| h >= 1 && h < count && s.jobs.get(h - 1).is_some_and(|jobs| jobs.is_some());
            match s.half? {
                0 => (1..count).filter(|&h| made(h)).min_by_key(|&h| (2 * h).abs_diff(count)),
                n => made(n).then_some(n),
            }
        });
        self.warm_now = self.warming();
        // With KEYHOLE_KVRAM a run longer than a part goes in one piece: its parts' `Pos` are its own (kvram.rs `rest`).
        let split = split.filter(|_| checked && self.halving() && !self.record && self.scores.is_none() && !self.warm_now && self.lend.is_none() && self.kvram.as_ref().is_none_or(|kv| count <= kv.part));
        if let Some(s) = &mut self.split {
            s.last = split;
        }
        let picks_before = [self.stats.from_vram, self.stats.from_ram + self.stats.from_ssd];
        self.moves_made()?; // a pass's, if no draft step came after it
        let entered = Instant::now(); // KEYHOLE_TIMES: what comes before the rows (`Times::unnamed`)
        // What a pass did of this run while it waited for its draft steps (`get_ready`), not again.
        let [arrived, sent, cleared] = std::mem::take(&mut self.ready);
        if !arrived {
            self.arrive(); // the moves' copies on the copy engine fill slots this run reads; those that arrive late, when due
        }
        self.record_room();
        self.make_room(self.pos + count)?;
        self.passes_begun(); // run --passes: VRAM's experts as this run's layers find them
        (self.routed.clear(), self.inputs.clear(), self.mixed.clear());
        self.routed.resize(count * layers * used, NONE);
        if self.record {
            self.inputs.resize(count * layers * d, 0.0);
        }
        let t0 = Instant::now();
        let before_rows = (t0 - entered).as_secs_f64();
        // The embeddings now; the n-gram rows are on their way, and the layer that needs them is
        // the model's second: `cpu_part` takes them where the layer before it ends. (Were the
        // n-gram layer the first, they would be waited for here.)
        let embeddings = self.rows_ask(tokens)?;
        let early = if self.hist.0 == 0 { Some(self.rows_take()?) } else { None };
        let rows_took = t0.elapsed().as_secs_f64();
        self.stats.ssd += rows_took;
        self.rows_waited = 0.0;
        if !sent {
            self.send_back()?;
        }
        let ahead_took = t0.elapsed().as_secs_f64() - rows_took;
        let t0 = Instant::now();
        // The run before is done (one that failed half way was waited for by `rewind`), so its
        // events can be cleared before this run's work goes.
        if !cleared {
            for &e in self.events.iter().chain(self.split.iter().filter(|_| split.is_some()).flat_map(|s| s.events.iter())).flatten() {
                self.gpu.reset(e);
            }
            if let Some((_, _, event)) = &self.logits_ram {
                self.gpu.reset(*event); // also where a run before failed after its logits and before they were read
            }
        }
        // Safety: start_host is 2 d floats a position of a short run, mapped for the program's
        // life: every position's embedding, then every position's n-gram rows. The GPU copies
        // the embeddings only in this run's first submission, after this write, and the n-gram
        // rows only behind the event that `cpu_part` sets after it has written them; the run
        // before is done.
        assert!(embeddings.len() == count * d && early.as_ref().map_or(true, |ngram| ngram.len() == count * d), "a row of another length");
        unsafe { std::ptr::copy_nonoverlapping(bytes(&embeddings).as_ptr(), self.start_out, count * d * 4) };
        if let Some(ngram) = &early {
            unsafe { std::ptr::copy_nonoverlapping(bytes(ngram).as_ptr(), self.start_out.add(count * d * 4), count * d * 4) };
        }
        crate::gpu::wrote_host(); // the run's first submission copies these
        self.few_ask(); // what the run's output sends into RAM (few.rs), before its first submission
        if let Some(w) = self.warm_up.as_ref().filter(|_| self.warm_now) {
            w.begin();
        }
        let rows = (count * d * 4) as u64; // a row of d floats for every position
        assert!(self.has_room(self.pos + count), "a run of {count} at position {} without room for its keys: they would be written over experts", self.pos);
        match (split, &self.split) {
            // In halves: A's `Pos` from the run's copy of the recurrent state, B's from the copy
            // A's last position leaves, and the whole run's for the output.
            (Some(h), Some(s)) => {
                self.gpu.queue.write_buffer(&self.params, 0, &k::run(self.pos, h, 0, self.ring));
                self.gpu.queue.write_buffer(&s.params, 0, &k::run(self.pos + h, count - h, 0, k::ring(self.ring, h, h, self.copies)));
                self.gpu.queue.write_buffer(&s.full, 0, &k::run(self.pos, count, 0, self.ring));
            }
            _ => self.gpu.queue.write_buffer(&self.params, 0, &k::run(self.pos, count, 0, self.ring)),
        }
        // Never waiting, each router picks among what VRAM and RAM hold: layer 0's mask now, each
        // later layer's at the end of the CPU's part of the layer before (`cpu_part`).
        match self.no_wait {
            true => {
                self.switch_on()?;
                self.gpu.queue.write_buffer(&self.rule, 0, &k::rule(self.stand, self.wait, self.share));
                self.mask_exact = false;
                self.mask_to_host(0);
            }
            false => self.exact_mask(),
        }
        // With KEYHOLE_TIMES, the GPU's clock at three points of every layer: where it starts (3 l),
        // where its picks are handed over (3 l + 1), where its experts are done (3 l + 2); then
        // before and after the output. And the CPU's time outside `cpu_part`: encoding, submitting.
        // In halves, seven a layer (`encode_split`).
        // In one piece, a place more: between the output's kernels and the logits' copy into RAM.
        let stamps = if split.is_some() { 7 * layers as u32 + 2 } else { 3 * layers as u32 + 3 };
        let clock = self.times.as_mut().map(|t| {
            // A run in one piece copies its places into RAM behind its last (`Enc::encode_end`).
            match split {
                Some(_) => (*t.split_pool.get_or_insert_with(|| self.gpu.stamps(stamps)), stamps),
                None => (*t.pool.get_or_insert_with(|| self.gpu.stamps_in_ram(stamps)), stamps),
            }
        });
        let pool = clock.map(|(pool, _)| pool);
        // A run goes to the GPU in one submission when the run before made its commands
        // (`Qwen4::ahead`) while that run's CPU waited for its picks: the GPU then waits for each
        // layer's CPU part inside the submission, where between two submissions it spends some
        // 49 µs whatever the CPU does (`kbench gaps`), and a layer a submission cost a written
        // token 40 of them. Such a run makes the next step's commands the same way (`ahead_for`),
        // and so does a pass's checking run, for whatever position the pass leaves. One that
        // finds none made, or made otherwise (`Ahead`), goes in submissions of 1, 2, 4, 8, ...
        // layers, the last of what is left, each made while the GPU runs the one before (below).
        // The commands are the same either way, so are the bits.
        let past = self.kvram.as_ref().is_some_and(|kv| kv.past);
        let (no_wait, record, warm) = (self.no_wait, self.record, self.warm_now);
        let key = move |pos: Option<usize>, count: usize, checked: bool| Ahead { pos, count, checked, no_wait, clock, record, warm, past };
        let found = self.ahead.iter().position(|m| m.done == layers && (m.of == key(Some(self.pos), count, checked) || m.of == key(None, count, checked)));
        // A run whose kind has its commands recorded (reels.rs) plays them; else one made ahead is taken.
        let wanted = if all { count } else { 1 };
        let reel = if split.is_none() { self.reel_of(key(None, count, checked), wanted) } else { None };
        let made = found.filter(|_| split.is_none() && reel.is_none()).map(|i| self.ahead.swap_remove(i));
        let one_submission = made.is_some() || reel.is_some();
        let encoder = |gpu: &Gpu| gpu.device.create_command_encoder(&Default::default());
        let one = (d * 4) as u64; // a position's row of d floats
        // The runs whose commands are kept made (`ahead_for`), each as far as it was made, first
        // the likeliest; the others are let go once this run's first commands are on their way.
        // Dropping them in wgpu took the CPU some 0.15 ms a pass of Qwen4-35B-A3B, and the GPU had
        // nothing to do meanwhile. A run in halves makes none: its CPU has no time to spare.
        let kept: Vec<Ahead> = self.ahead_for().into_iter().filter(|_| split.is_none() && !self.gpu.reels).map(|(pos, count, checked)| key(pos, count, checked)).collect();
        let (mut next, stale): (Vec<Made>, Vec<Made>) = std::mem::take(&mut self.ahead).into_iter().partition(|m| kept.contains(&m.of));
        let missing: Vec<Ahead> = kept.iter().filter(|&a| !next.iter().any(|m| m.of == *a)).copied().collect();
        for a in missing {
            let mut enc = encoder(&self.gpu);
            self.encode_start(&mut enc, a.count as u64 * one, self.hist.0 == 0, clock);
            next.push(Made { of: a, enc, done: 0, tail: None, pieces: vec![] });
        }
        next.sort_by_key(|m| kept.iter().position(|k| *k == m.of));
        let (mut since, mut encoding, mut mark) = (t0, 0.0, Instant::now());
        // When the first layer went to the GPU, and when the last layer's CPU part ended (`Times::around`).
        let (first_sent, mut layers_done);
        // Whether this run's first layers went in a submission of their own (`reap_layers`), and
        // whether wgpu has seen that submission done.
        let (mut reaping, reaped) = (false, std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)));
        match made {
            _ if one_submission => {
                if let Some(i) = reel {
                    let mut enc = encoder(&self.gpu);
                    self.gpu.play(&mut enc, self.reels.play(i));
                    self.gpu.submit([enc.finish()]);
                }
                if let Some(Made { of, enc, tail, mut pieces, .. }) = made {
                // The layers, then the last join and the output (`Made`): the GPU crosses from the
                // one to the other while it waits for the CPU's sum of the last layer. The layers
                // before the last `reap_layers` in a submission of their own where they fill whole
                // pieces, whose end `reaped` says once a poll has let go of them.
                let per = encode::piece_layers(of.warm);
                let cut = if per > 0 && reap_layers() > 0 { (layers.saturating_sub(reap_layers()) / per).min(pieces.len()) } else { 0 };
                if cut > 0 && maker() && (!self.warm_now || self.warm_share) {
                    let rest = pieces.split_off(cut);
                    self.gpu.submit(pieces);
                    let flag = reaped.clone();
                    self.gpu.queue.on_submitted_work_done(move || flag.store(true, std::sync::atomic::Ordering::Release));
                    reaping = true;
                    self.gpu.submit(rest.into_iter().chain([enc.finish()]));
                } else {
                    self.gpu.submit(pieces.into_iter().chain([enc.finish()]));
                }
                self.gpu.submit(tail.map(|tail| tail.finish()));
                }
                (first_sent, layers_done) = (Some(Instant::now()), None);
                drop(stale);
                // With the warm-up in every run (KEYHOLE_WARM=64, the 8-bit words) the commands are made
                // between the CPU parts, as they were before the warm-up could be chosen by share: with the
                // thread of their own there it was not measured.
                match maker() && (!self.warm_now || self.warm_share) {
                    // A thread of its own makes the next runs' commands while this one does the
                    // CPU's parts of the layers. Made between those parts, a layer's commands took
                    // the CPU over 150 us at 2.5% of layers, and it came late for its picks: 0.16 ms
                    // a run of one position, 0.29 of two, 0.52 of three, 0.89 of four.
                    true => {
                        let stop = std::sync::atomic::AtomicBool::new(false);
                        let (done, made, makes, behind) = {
                            let steps = self.draft.min(self.short.saturating_sub(1));
                            let most_after = self.floors(self.pos + count).len().min(steps);
                            let making = Making(enc!(self));
                            let mut cpu = cpu_view!(self);
                            let pass_step = self.pass_step;
                            let (chain, parts) = match self.head.as_mut() {
                                Some(draft::Head { chain, jobs, x, saved, last, guessing, params, fan, .. }) => {
                                    let clock = chain.as_ref().and_then(|c| c.clock);
                                    let step = guessing.as_ref().map(|g| draft::StepParts { jobs, params, fan, given: &g.given, row: &g.row, last_row: &g.last_row, events: g.events, clock });
                                    let best = guessing.as_ref().map(|g| (&g.jobs, g.events[0]));
                                    (chain.as_mut().filter(|_| chain_by_maker() && steps > 1).map(ChainMaking), Some(draft::BehindParts { jobs, x, saved, last, best, step }).filter(|_| behind_ahead()))
                                }
                                None => (None, None),
                            };
                            // Whether the next pass's first draft step has a chain behind it (`guess_step`).
                            let chained = most_after > 1;
                            let ple_in = &self.ple_in;
                            std::thread::scope(|scope| {
                                let maker = scope.spawn(|| {
                                    let (making, mut next, mut makes, mut chain) = (making, next, vec![], chain);
                                    // This run's commands behind its last layer first: they are wanted soonest.
                                    let state = chain.as_ref().filter(|_| chained).map(|c| &c.0.state);
                                    let behind = parts.map(|p| p.make(making.0.gpu, making.0.pipes, making.0.output_all, ple_in, d, count, checked, pass_step, state));
                                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                                        let one = Instant::now();
                                        if !making.0.ahead_one(&mut next, clock) {
                                            break;
                                        }
                                        makes.push(one.elapsed().as_secs_f64());
                                    }
                                    // The head's chain, as far as a chain may go (`chain_by_maker`).
                                    if let Some(ChainMaking(c)) = chain.as_mut() {
                                        while !stop.load(std::sync::atomic::Ordering::Relaxed) && c.encode_one(making.0.gpu, making.0.pipes, steps, steps) {}
                                    }
                                    // The run's first submission let go of here once it is done
                                    // (`reap_layers`), a poll every 20 us until then.
                                    while reaping && !stop.load(std::sync::atomic::Ordering::Relaxed) && !reaped.load(std::sync::atomic::Ordering::Acquire) {
                                        making.0.gpu.device.poll(wgpu::Maintain::Poll);
                                        let t = Instant::now();
                                        while t.elapsed().as_secs_f64() < 20e-6 {
                                            std::hint::spin_loop();
                                        }
                                    }
                                    (next, makes, behind)
                                });
                                let mut done = Ok(());
                                for l in 0..layers {
                                    encoding += mark.elapsed().as_secs_f64();
                                    if let Err(e) = cpu.layer(l, count, &mut since) {
                                        done = Err(e);
                                        break;
                                    }
                                    mark = Instant::now();
                                    layers_done = Some(mark);
                                }
                                stop.store(true, std::sync::atomic::Ordering::Relaxed);
                                let (made, makes, behind) = maker.join().expect("the thread that makes the next runs' commands");
                                (done, made, makes, behind)
                            })
                        };
                        next = made;
                        self.behind_made = behind;
                        if let Some(t) = &mut self.times {
                            t.makes.extend(makes);
                        }
                        done?;
                    }
                    false => {
                        for l in 0..layers {
                            encoding += mark.elapsed().as_secs_f64();
                            self.cpu_part(l, count, &mut since)?;
                            mark = Instant::now();
                            layers_done = Some(mark);
                            // A layer of the next runs' commands while the GPU computes this run's
                            // next layer up to its picks (some 145 us in a run of one position; a
                            // layer's commands take the CPU some 50 to 60). Each run uses one of them
                            // at most and makes it again meanwhile, so one a layer keeps them made.
                            let one = Instant::now();
                            if self.ahead_one(&mut next, clock) {
                                if let Some(t) = &mut self.times {
                                    t.makes.push(one.elapsed().as_secs_f64());
                                }
                            }
                        }
                    }
                }
            }
            // In halves: a thread of its own encodes and submits the run (`SplitRun`) while this
            // one does each layer's CPU part (`CpuSplit`).
            _ if split.is_some() => {
                let (h, s) = (split.expect("a run in halves"), self.split.as_deref().expect("a run in halves has its jobs"));
                let run = SplitRun {
                    gpu: &self.gpu,
                    kvram: self.kvram.as_ref(),
                    pipes: &self.pipes,
                    layer: &self.layer,
                    split: s,
                    events: &self.events,
                    output_all: &self.output_all,
                    cpu_host: &self.cpu_host,
                    cpu_in: &self.cpu_in,
                    start_host: &self.start_host,
                    ple_in: &self.ple_in,
                    mask_host: &self.mask_host,
                    mask: &self.mask,
                    hm: &self.hm,
                    x_host: &self.x_host,
                    picked: &self.picked,
                    params: &self.params,
                    logits_all: &self.logits_all,
                    logits_staging: &self.logits_staging,
                    hist: self.hist,
                    no_wait: self.no_wait,
                    layers,
                    d,
                    used,
                    experts: self.experts,
                    vocab,
                };
                let mut cpu = CpuSplit {
                    gpu: &self.gpu,
                    store: &mut self.store,
                    times: &mut self.times,
                    stats: &mut self.stats,
                    routed: &mut self.routed,
                    read_rule: &mut self.read_rule,
                    wants: &mut self.wants,
                    many: &mut self.many,
                    sum: &mut self.sum,
                    rows_waited: &mut self.rows_waited,
                    trace: &mut self.trace,
                    events: &self.events,
                    split: s,
                    slot: &self.slot,
                    row_reads: self.ngram_reads.as_ref().unwrap_or(&self.row_reads),
                    x_back: self.x_back,
                    cpu_out: self.cpu_out,
                    start_out: self.start_out,
                    mask_out: self.mask_out,
                    ngram: &self.ngram,
                    hist: self.hist,
                    no_wait: self.no_wait,
                    wanted: self.wanted,
                    pos: self.pos,
                    d,
                    used,
                    experts: self.experts,
                    layers,
                };
                let (mut done, early) = (None, early.is_some());
                let (sent, encoded) = std::thread::scope(|scope| {
                    let encoding = scope.spawn(|| run.run(h, count, early, clock));
                    let mut result = Ok(());
                    for l in 0..layers {
                        result = cpu.layer(l, h, count, &mut since);
                        if result.is_err() {
                            break;
                        }
                        done = Some(Instant::now());
                    }
                    let sent = encoding.join().expect("the thread that encodes a run in halves");
                    result.map(|_| sent)
                })?;
                // The CPU's encoding of a run in halves is the other thread's, not in `Times::cpu`.
                let _ = encoded;
                drop(stale); // while the GPU computes the run's last layers and its output
                (first_sent, layers_done, mark) = (Some(sent), done, Instant::now());
            }
            _ => {
                // In a few submissions, each of twice the layers and one more of the last (1, 2,
                // 4, 8, ...): the first goes at once; each next one is made while the GPU runs
                // the one before, a share of it before each of that one's CPU parts, and goes
                // before its last. Every layer is followed by its join, the last by the output.
                // A submission a layer, as such runs went before, cost a checking run of four
                // 40 of the GPU's gaps of some 49 µs between two submissions (`kbench gaps`).
                let mut ends: Vec<usize> = std::iter::successors(Some(1), |&e: &usize| Some(2 * e + 1)).take_while(|&e| e < layers).collect();
                ends.push(layers);
                // A chunk's layers in command buffers of `piece_layers` at most (`pieces`, made before `enc`'s).
                let mut pieces: Vec<wgpu::CommandBuffer> = vec![];
                let make = |m: &Qwen4, enc: &mut wgpu::CommandEncoder, pieces: &mut Vec<wgpu::CommandBuffer>, l: usize| {
                    m.encode_layer(enc, l, count, checked, clock);
                    m.encode_join(enc, l, rows, clock);
                    if l + 1 == layers {
                        m.encode_end(enc, count, wanted, checked, clock);
                    } else if encode::piece_layers(m.warm_now) > 0 && (l + 1) % encode::piece_layers(m.warm_now) == 0 {
                        pieces.push(std::mem::replace(enc, encoder(&m.gpu)).finish());
                    }
                };
                let mut enc = encoder(&self.gpu);
                self.encode_start(&mut enc, rows, early.is_some(), clock);
                (0..ends[0]).for_each(|l| make(self, &mut enc, &mut pieces, l));
                self.gpu.submit(pieces.drain(..).chain([std::mem::replace(&mut enc, encoder(&self.gpu)).finish()]));
                (first_sent, layers_done) = (Some(Instant::now()), None);
                drop(stale);
                let (mut made, mut k) = (ends[0], 1); // layers made, and the chunk being made
                for l in 0..layers {
                    if k < ends.len() {
                        // The running chunk is [from, ends[k - 1]); by its layer l, this share of the next.
                        let from = if k > 1 { ends[k - 2] } else { 0 };
                        let share = ((l - from + 1) * (ends[k] - ends[k - 1])).div_ceil(ends[k - 1] - from);
                        while made < (ends[k - 1] + share).min(ends[k]) {
                            make(self, &mut enc, &mut pieces, made);
                            made += 1;
                        }
                        if l + 1 == ends[k - 1] {
                            self.gpu.submit(pieces.drain(..).chain([std::mem::replace(&mut enc, encoder(&self.gpu)).finish()]));
                            k += 1;
                        }
                    }
                    // A layer of the next runs' commands while the GPU computes this one's up to
                    // its picks, the next step's first; a run of several positions that is not a
                    // pass's makes none.
                    if count == 1 || checked {
                        self.ahead_one(&mut next, clock);
                    }
                    encoding += mark.elapsed().as_secs_f64();
                    self.cpu_part(l, count, &mut since)?;
                    mark = Instant::now();
                    layers_done = Some(mark);
                }
            }
        }
        // Those not made to their end are made on by the next runs.
        self.ahead = next;
        encoding += mark.elapsed().as_secs_f64();
        let layers_done = layers_done.expect("a model of layers");
        self.layered(); // the moves that arrive late may be packed now (moves.rs `Late`)
        self.passes_picked(); // run --passes: every position's picks
        // A pass's head behind the output, while the CPU waits for the logits and picks (`behind`):
        // a checking run's catch-up of its every position after the first, as if all stay, with
        // the run's residuals saved for `take_back`; a run of one position's last layer written
        // back on its rows and its residual made `Head::last`, as `pass` did after its pick. And
        // after either, the next pass's first draft step where a pass that writes the most likely
        // token goes on (`guess_found`, `guess_step`, `guess_given`).
        // Their commands in one submission (`one_submit`), sent by `guess_step` or below.
        if one_submit() && (checked || self.pass_step) {
            self.behind_last = Some(vec![]);
        }
        let guessing = (checked || self.pass_step) && self.guess_found(count, checked);
        if checked && self.head.is_some() && behind() {
            self.head_run(self.pos + 1, &tokens[1..], 0, false, Some(ALL), 0);
        } else if self.pass_step {
            self.head_run(self.pos + 1, &[], 0, false, Some(0), 1);
        }
        if guessing {
            self.guess_step(count, checked);
        }
        if let Some(held) = self.behind_last.take().filter(|held| !held.is_empty()) {
            self.gpu.submit(held);
        }
        self.behind_made = None; // what was not taken was made for calls that did not come
        // The GPU computes the output now and the CPU has all the run's picks: the time for its
        // moves. A checking run's wait until it is known which positions stay (`take_back`). A
        // pass's run of one position (`behind`) leaves them to the next pass's first draft step,
        // which runs while they are made, unless that step is already on its way behind this
        // output (`guess_step`): then they are made here as a step makes them, their copies
        // behind it on the queue. Where moves arrive late (`moves::Late`), they are settled here
        // too, while the CPU waits for the output: the mover copies them once the next run's
        // layers are done, when this run reads no expert, and they arrive at the start of the
        // run after that.
        let mut moving = 0.0;
        if !checked {
            let late = self.late_on();
            match self.pass_step && !guessing && !late {
                true => self.moves_due = count,
                false => {
                    let made = match late {
                        true => self.moves_late(count),
                        false => self.trade(false),
                    };
                    if made.is_err() && guessing {
                        self.guess_given(tokens, checked); // the step waits for it on the GPU
                    }
                    moving = made?;
                    if !late {
                        (0..count).for_each(|_| self.store.token()); // each position is over, for what RAM keeps
                    }
                }
            }
            self.ring = k::ring(self.ring, count, count, self.copies);
        }
        let waiting = Instant::now(); // the guess's part waits for the output too
        // The logits, and the record's rows; with KEYHOLE_TIMES, what the cache warm-up read
        // (`WarmUp::tally`), in the same mapping.
        // A run in one piece leaves its logits in RAM under an event (`Qwen4::logits_ram`); one in
        // halves in `logits_staging`, mapped as the rest.
        let ram = self.logits_ram.as_ref().filter(|_| split.is_none()).map(|(_, at, event)| (*at, *event));
        let staged = |m: &Qwen4| -> Vec<wgpu::Buffer> {
            let mut staging = if ram.is_some() { vec![] } else { vec![m.logits_staging.clone()] };
            if m.record {
                staging.push(m.rows.record_staging.clone());
            }
            staging.extend(m.warm_up.as_ref().filter(|_| m.warm_now).and_then(|w| w.staging.clone()).filter(|_| pool.is_some()));
            staging
        };
        let staged = staged(self);
        let staging: Vec<&wgpu::Buffer> = staged.iter().collect();
        // The logits are asked for before the guess's part, whose wait for the GPU's most likely
        // token behind the output spins with no poll (draft.rs `guess_given`): the poll below, or
        // the read's first, lets go of the run's command buffers and maps the logits once the
        // guessed step is on its way.
        let asked = self.gpu.read_ask(&staging);
        // Where the caller's draws are known, the guess is its own draw, from the logits once they
        // are read (`guess_drawn`); else the GPU's most likely token's (`guess_given`).
        let drawn = self.draws.filter(|_| guessing && guess_drawn());
        if guessing && drawn.is_none() {
            self.guess_given(tokens, checked);
        }
        let mut given = Instant::now();
        let mut mapped = None;
        if let Some((at, event)) = ram {
            // One poll of the device while the GPU computes the output lets go of the run's layers'
            // command buffer, which is done (some 0.2 ms of the CPU, `Made`); then the event alone,
            // with no poll that could hold the CPU when the logits arrive. The guess's draw before
            // the logits are copied out, so that the next pass's first draft step starts as soon as
            // they are there.
            self.gpu.device.poll(wgpu::Maintain::Poll);
            while !self.gpu.is_set(event) && self.chain_ahead() {} // the next chain's commands meanwhile (draft.rs `Chain`)
            self.gpu.wait_for_gpu(event);
            mapped = Some(Instant::now());
            if self.few.is_some() {
                // The logits the pick needs, as the output's own jobs wrote them into RAM (few.rs).
                self.few_read(wanted);
                if few::checking() {
                    // Safety: as below; KEYHOLE_FEW=check copies the whole rows too.
                    let whole = unsafe { std::slice::from_raw_parts(at as *const f32, wanted * vocab) };
                    self.few_check(wanted, whole, self.draws);
                }
                if let Some(draws) = drawn {
                    let logits = std::mem::take(&mut self.logits);
                    self.guess_drawn(tokens, checked, draws, &logits);
                    self.logits = logits;
                    given = Instant::now();
                }
            } else {
                // Safety: `wanted` rows of the vocabulary's floats in mapped RAM, written by the run's
                // last copy before the event; the next run writes them only after this one's are read.
                let back = unsafe { std::slice::from_raw_parts(at as *const f32, wanted * vocab) };
                if let Some(draws) = drawn {
                    self.guess_drawn(tokens, checked, draws, back);
                    given = Instant::now();
                }
                self.logits.clear();
                self.logits.extend_from_slice(back);
            }
            self.gpu.reset(event);
        }
        let (logits, mixed, mut warm_state) = (&mut self.logits, &mut self.mixed, vec![]);
        if ram.is_none() {
            logits.clear();
        }
        let first = ram.is_some() as usize; // the logits' place among `staging`
        self.gpu.read_take(&staging, asked, |i, back| {
            let floats = |bytes: &[u8]| bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<f32>>();
            mapped.get_or_insert_with(Instant::now);
            match i + first {
                // Straight into `logits`, which keeps its room from run to run: a list of the run's
                // logits made first (4 MB for four positions) was new memory every time, and the
                // copy out took 1.1 to 1.2 ms of a pass of four.
                0 => logits.extend(back[..wanted * vocab * 4].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()))),
                // [layer][recorded][d] -> [position][layer][d]
                1 if self.record => {
                    let words = floats(back);
                    (0..count).for_each(|t| (0..layers).for_each(|l| mixed.extend_from_slice(&words[(l * recorded + t) * d..][..d])))
                }
                _ => warm_state.extend_from_slice(back),
            }
        });
        if let Some(draws) = drawn.filter(|_| ram.is_none()) {
            let logits = std::mem::take(&mut self.logits);
            self.guess_drawn(tokens, checked, draws, &logits);
            self.logits = logits;
            given = Instant::now();
        }
        let copied = Instant::now();
        self.stats.gpu += since.elapsed().as_secs_f64() - moving;
        if let (Some(t), Some(first), Some(mapped)) = (&mut self.times, first_sent, mapped) {
            // The rows: asking for them, and the wait for the n-gram rows where the layer before theirs ends.
            let parts = [0.0, rows_took + self.rows_waited, ahead_took, (first - t0).as_secs_f64(), (layers_done - first).as_secs_f64() - self.rows_waited, (mapped - waiting).as_secs_f64(), (copied - mapped).as_secs_f64()];
            (0..7).for_each(|i| t.around[i] += parts[i]);
            (t.unnamed[0], t.unnamed[1]) = (t.unnamed[0] + before_rows, t.unnamed[1] + (waiting - layers_done).as_secs_f64() - moving);
        }
        if let (Some(pool), Some(t)) = (pool, &mut self.times) {
            let at = self.gpu.stamped_in_ram(pool, stamps).unwrap_or_else(|| self.gpu.stamped(pool, stamps));
            let between = |a: usize, b: usize| (at[b] as f64 - at[a] as f64) / 1e9;
            let first = t.passes.len() - layers; // `cpu_part` left each layer's VRAM experts there
            let per = if split.is_some() { 7 } else { 3 }; // places a layer
            for l in 0..layers {
                // In halves (`encode_split`): A's runs up to the router, A's picks, B's runs up to
                // its picks; both halves' experts; the waits for the next layer's mask, for B's sum
                // and for A's.
                let b = per * l;
                let [up, vram, idle] = match split {
                    None => [between(b, b + 1), between(b + 1, b + 2), between(b + 2, b + 3)],
                    Some(_) => {
                        (0..7).for_each(|i| t.halves[i] += between(b + i, b + i + 1));
                        [between(b, b + 1) + between(b + 2, b + 3) + between(b + 4, b + 5), between(b + 5, b + 6), between(b + 1, b + 2) + between(b + 3, b + 4) + between(b + 6, b + 7)]
                    }
                };
                (t.gpu[0], t.gpu[1], t.gpu[2]) = (t.gpu[0] + up, t.gpu[1] + vram, t.gpu[2] + idle);
                t.passes[first + l].1 = vram;
            }
            let last = per * layers + if split.is_some() { 1 } else { 2 };
            (t.gpu[3], t.cpu[0], t.tokens, t.moving) = (t.gpu[3] + between(per * layers, last), t.cpu[0] + encoding, t.tokens + count, t.moving + moving);
            t.halves[11] += split.is_some() as usize as f64;
            if split.is_none() && t.hand.len() >= layers {
                // The hand-off's account (`Times::hand_report`): the GPU's clock at each layer's places.
                let (h0, s) = (t.hand.len() - layers, |i: usize| at[i] as f64 / 1e9);
                (0..layers).for_each(|l| t.hand[h0 + l].gpu = [s(3 * l), s(3 * l + 1), s(3 * l + 2), s(3 * l + 3)]);
                let (done, waiting, given, mapped) = (t.at(layers_done), t.at(waiting), t.at(given), mapped.map_or(0.0, |m| t.at(m)));
                t.runs.push(RunLog { count, made: one_submission, done, waiting, given, mapped, out: [s(3 * layers), s(3 * layers + 1), s(3 * layers + 2)] });
            }
            if let Some(w) = self.warm_up.as_ref().filter(|_| self.warm_now && !warm_state.is_empty()) {
                t.warm.iter_mut().zip(w.tally(&warm_state)).for_each(|(sum, got)| *sum += got);
            }
        }
        if split.is_none() {
            self.jobs_taken(count, checked);
        }
        self.traced(|m| format!("T {} logits {:016x}", m.pos, fnv_f(&m.logits)));
        let (vram, cpu) = (self.stats.from_vram - picks_before[0], self.stats.from_ram + self.stats.from_ssd - picks_before[1]);
        if vram + cpu > 0 {
            self.cpu_share += (cpu as f64 / (vram + cpu) as f64 - self.cpu_share) / 32.0;
        }
        self.stats.tokens += count;
        self.pos += count;
        if let Some(t) = &mut self.times {
            t.unnamed[2] += copied.elapsed().as_secs_f64();
        }
        Ok(())
    }
}
