//! A prompt's pieces two at a time (KEYHOLE_PAIRS): two pieces of a batch go through the
//! layers together, a layer at a time, so that the GPU runs one piece's layer up to its picks
//! while the CPU computes the other's experts.
//!
//! A piece of 1,024 positions is three things one after the other: the GPU's part of a layer
//! up to the picks, the scratch, the CPU's experts. The GPU idles while the CPU computes, and
//! the CPU while the GPU runs; the drive reads under both. In a pair, A (the first piece) and B
//! (the second) take turns: the GPU runs B's layer l while the CPU computes A's experts of l,
//! then A's layer l + 1 while the CPU computes B's experts of l. Each layer's experts are read
//! from the drive once for both: B's layer l comes right after A's, and RAM makes room in a
//! layer only once both are done with it (`Settle`).
//!
//! B's runs are A's jobs bound elsewhere where a row lives from one of B's layers to its next
//! while A's runs in between: x (the four streams), h′, the router's outputs, w′ of the MoE's
//! write-back, the picks and their table (`routed`); and B's `Pos`. Every other row (the
//! mixers', the experts' sums, the CPU's sum, the scratch) is used between a run's picks and its
//! next layer only, and B's runs and A's never overlap there in the GPU's one queue; but where the
//! CPU writes its sums into VRAM itself (batch.rs `piece_bar`), outside the queue's order, B has a
//! CPU sum of its own (`Pair::cpu_in`), its last layer's copied into A's once the pair is done. B's x and
//! h′, 50 KB of the 53.5 a position, wait in rows that no run uses meanwhile: up to the n-gram
//! layer (the second) in the attention's rows, qkv and q, which no layer before the first
//! attention layer (the fourth) uses; after it in the n-gram layer's rows, its outputs and c_s,
//! which no later layer uses. x moves from the one to the other at the end of B's n-gram layer.
//! The rest, 2.4 KB a position, is B's own, made at the load before the hot set is sized (some 1
//! expert's room at 1,024 positions). Where the model's layers do not allow that (another
//! model), no pairs are made.
//!
//! Each position goes through the same operations as when the two pieces go one after the
//! other: the kernels give a run's positions a step's numbers whatever the run (the linear
//! attention's state and the n-gram history run on from A's last position to B's first, a
//! layer at a time, in the same order), the trades are each piece's own by its own counts, and
//! a layer's experts in VRAM are where they would be (the moves are a layer's own). What
//! differs is what RAM holds when each layer runs, and the room the keys take at the start
//! (made for both pieces): a long piece's scratch takes RAM's experts first and the ones still
//! to be read after the CPU's, and a position's sum follows that split, as it already does
//! between any two reads of the same text (qwen4.rs, "The context goes back"). The picks are
//! the ones the model makes.

use super::batch::{settle_first, trading_halves, Joint, Settle};
use super::*;

/// The least piece that goes as a pair of its halves (`Qwen4::halves`).
const HALVES_FROM: usize = 32;

/// A pair's second piece's runs, rows and memory (module documentation).
pub(super) struct Pair {
    pub(super) jobs: Vec<Layer>, // [layer]: its mixer, rest, shared and VRAM experts and guesses, on its own rows
    pub(super) params: Buffer,   // its `Pos`
    pub(super) hm: Vec<Buffer>,  // [layer]: where its h′ is
    /// Its x moves from where it waits up to the n-gram layer to where it waits after it: that
    /// layer, the two buffers, the bytes of a position.
    pub(super) moved: (usize, Buffer, Buffer, u64),
    pub(super) picked: Buffer,   // its picks
    /// (the run's rows, B's own, bytes a position): B's are copied into the run's once the pair
    /// is done, where the output and the head find a piece's last layer.
    pub(super) own: Vec<(Buffer, Buffer, u64)>,
    pub(super) staging: [Buffer; 3], // its picks, h′ and guesses read back, as `Rows`
    pub(super) hot: Vec<[BindGroup; 3]>,     // as `Grouped`'s, on B's h′
    pub(super) scratch: Vec<[BindGroup; 3]>, // [layer]: likewise
    pub(super) scratch_big: Vec<[BindGroup; 3]>, // [layer]: likewise
    pub(super) sum: BindGroup,
    /// The scratch's way in for B, as `Grouped::from`: two buffers of its own, so that A's and
    /// B's packing wait each for its own copies only.
    pub(super) from: [(Buffer, *mut u8, vk::Event, bool); 2],
    pub(super) from_raw: [vk::Buffer; 2], // the same memory as the copy engine takes it (`Grouped::from_raw`)
    pub(super) rounds: usize,
    /// As `Grouped::short_in`, on its own h′.
    pub(super) short_in: Vec<BindGroup>,
    /// Its CPU sum of its own where A's is in VRAM the CPU writes (`Qwen4::cpu_bar`), mapped: its CPU part writes its sums
    /// there (batch.rs `piece_bar`), and its first layer's embedding goes there.
    pub(super) cpu_in: Option<(Buffer, *mut u8)>,
}

/// Whether a prompt's pieces go in pairs: yes unless KEYHOLE_PAIRS is 0 (the default since a 12,500-token
/// read took 24 to 25% less time in six alternating pairs; results/qwen-read.md).
pub(super) fn asked() -> bool {
    std::env::var("KEYHOLE_PAIRS").map_or(true, |v| v != "0")
}

/// `jobs` again, each bound to the same buffers but those `own` names, which it binds to their
/// pair's second. `bound` holds every job's buffers in their order (open.rs).
pub(super) fn rebound(gpu: &Gpu, pipes: &[ComputePipeline], bound: &std::collections::HashMap<BindGroup, Vec<Buffer>>, own: &[(&Buffer, &Buffer)], jobs: &[Job]) -> Vec<Job> {
    let bind = |bind: &BindGroup, kernel: usize| {
        let buffers = bound.get(bind).expect("every run of a layer binds buffers whose list is kept");
        let buffers: Vec<&Buffer> = buffers.iter().map(|b| own.iter().find(|(of, _)| *of == b).map_or(b, |(_, to)| *to)).collect();
        gpu.bind(&pipes[kernel], &buffers)
    };
    (jobs.iter())
        .map(|j| Job {
            kernel: j.kernel,
            bind: bind(&j.bind, j.kernel),
            grid: j.grid,
            per: j.per,
            bytes: j.bytes,
            batch: j.batch.as_ref().map(|many| many.iter().map(|(most, kernel, b, grid)| (*most, *kernel, bind(b, *kernel), *grid)).collect()),
            alt: None, // a load with two sets of shapes has no pairs (twin.rs)
        })
        .collect()
}

impl Qwen4 {
    /// Positions a layer has in the record buffer: a pair's two pieces with pairs.
    pub(super) fn recorded(&self) -> usize {
        RECORDED.min(self.made * if self.pair.is_some() { 2 } else { 1 })
    }

    /// How many pieces a server's call of `batch` should carry: two where they go in pairs, so that
    /// a pair is made; one otherwise. And how `batch` cuts a call (`pieces`): a piece's positions at
    /// most (`most`) and the shortest piece that goes in a pair. A checkpoint comes where a call ends.
    pub fn call_pieces(&self) -> (usize, usize, usize) {
        (if self.pair.is_some() { 2 } else { 1 }, self.most(), self.pair_from())
    }

    /// The shortest piece that goes in a pair (`pairs_with`).
    pub(super) fn pair_from(&self) -> usize {
        self.long.max(self.short + 1)
    }

    /// Whether pieces `a` and `b`, one after the other, go as a pair: both long (`long`), and
    /// with `record` their positions in the record buffer.
    pub(super) fn pairs_with(&self, a: &[u32], b: &[u32]) -> bool {
        self.pair.is_some() && [a, b].iter().all(|run| run.len() >= self.pair_from()) && (!self.record || a.len() + b.len() <= self.recorded())
    }

    /// Where a piece too short for pairs is cut into two that go as a pair, if it is: a piece of
    /// HALVES_FROM positions or more that trades nothing and computes its VRAM experts by position
    /// (shorter than `trades`, or `still`, and than `long`), each half longer than `short`. Its
    /// positions then get the operations they get in one piece, in the same order (module
    /// documentation), and what it leaves is the same: no expert moves in either, the keys' room
    /// is made for the whole piece before its first layer in both, and RAM makes its room after
    /// each layer by both halves' uses together. A session's reads are mostly such pieces (28 to
    /// 210 positions deep in a context), whose GPU waited for the CPU's experts 20 to 38% of a
    /// layer: in a pair one half's CPU experts run under the other's layer. KEYHOLE_HALVES_FROM=N
    /// sets the least piece (0: none).
    ///
    /// A piece that trades, of any length a piece has, goes as its halves too (`Joint`; true
    /// beside the place it is cut): its layer's choices are made once, by the whole's picks, so
    /// that each position is computed where the piece alone computes it and in the same order, and
    /// it leaves RAM and VRAM as the piece alone leaves them. Both halves' picks are waited for
    /// before the first half's experts; the second half's CPU experts still run under the first's
    /// next layer. Served sessions' lone pieces of 256 to 1,024 positions (a picture's 757, a
    /// file's few hundred) were 31 to 70% of their reading, their GPU idle 25 to 50% of a layer for
    /// the CPU's experts. Since the matrix units a long piece that trades (512 positions or more) goes alone
    /// where its products take them (`trading_halves`): only one of 256 to 511 positions goes as its halves.
    /// KEYHOLE_TRADING_HALVES=1: every piece that trades, as before; 0: none.
    pub(super) fn halves(&self, run: &[u32]) -> Option<(usize, bool)> {
        static FROM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let from = *FROM.get_or_init(|| std::env::var("KEYHOLE_HALVES_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(HALVES_FROM));
        let (n, at) = (run.len(), run.len() / 2);
        let quiet = n < self.trades || self.still;
        let fits = (quiet && n < self.long) || (!quiet && trading_halves(n >= self.long && n >= crate::mma::from() && self.gpu.mma));
        (self.pair.is_some() && from > 0 && n >= from && fits && at > self.short && (!self.record || n <= self.recorded())).then_some((at, !quiet))
    }

    /// Two pieces of a batch as a pair (module documentation): the logits after the last of
    /// `b`, or with `all` after each of both. The head's run on `a` is made here, between A's
    /// last layer and B's last experts; the caller makes B's, as a piece's. `following`: as
    /// `piece`'s. With `joint`, the two are a piece's halves that make its choices together
    /// (`Joint`).
    pub(super) fn pair(&mut self, a: &[u32], b: &[u32], all: bool, following: Next, joint: bool) -> io::Result<Vec<f32>> {
        let (t0, start, layers) = (Instant::now(), self.ring, self.layers);
        let mut parts = self.pieces_begin(&[a, b])?;
        let (mut second, mut first) = (parts.pop().expect("B"), parts.pop().expect("A"));
        match joint {
            true => (first.whole, second.whole) = (a.len() + b.len(), a.len() + b.len()),
            // Each one's CPU experts are computed while the GPU runs the other's layer (`scratch_choice`).
            false => (first.other, second.other) = (b.len(), a.len()),
        }
        if self.hist.0 == 0 {
            self.rows_ahead_of(following); // the rows were taken before the first layer
        }
        let begun = t0.elapsed().as_secs_f64();
        self.layer_up(&mut first, 0);
        self.layer_up(&mut second, 0);
        let mut logits = vec![];
        for l in 0..layers {
            // Each piece's RAM's room once its next layer is submitted (`layer_settle`), the
            // first's before the second's experts of the layer, as it was.
            let (ahead, uses) = self.layer_picks(&mut first, l)?;
            // A piece's halves: B's picks too before A's experts, the layer's choices the whole's.
            let (mut together, mut theirs) = (None, None);
            if joint {
                let (ahead, more) = self.layer_picks(&mut second, l)?;
                let uses = uses.iter().zip(&more).map(|(a, b)| a + b).collect();
                together = Some(Joint { uses, picks: [&first.picks[..], &second.picks[..]].concat(), split: first.count, made: None });
                theirs = Some((ahead, more));
            }
            let mut settling = Some(self.layer_experts(&mut first, l, ahead, &uses, Settle::First, together.as_mut())?);
            let mut used = None;
            if settle_first() || l + 1 == layers {
                used = self.layer_settle(&mut first, settling.take().expect("A's layer"))?;
            }
            if l + 1 < layers {
                self.rows_at_first(&mut first, &mut second, l + 1, following)?;
                self.layer_up(&mut first, l + 1);
            } else {
                // A is done: its outputs and the head's run on its rows, before B's last
                // experts write over the rows the two share (the experts' sums, the CPU's).
                if all {
                    logits = self.outputs(first.count, true, None)?;
                }
                if self.head.is_some() {
                    self.head_run(first.pos, a, 1, false, Some(a.len() - 1), a.len());
                }
            }
            if let Some(settling) = settling {
                used = self.layer_settle(&mut first, settling)?;
            }
            let used = used.expect("what A used of the layer");
            let (ahead, uses) = match theirs {
                Some(picked) => picked,
                None => self.layer_picks(&mut second, l)?,
            };
            let mut settling = Some(self.layer_experts(&mut second, l, ahead, &uses, Settle::Second(used), together.as_mut())?);
            if settle_first() {
                self.layer_settle(&mut second, settling.take().expect("B's layer"))?;
            }
            if l + 1 < layers {
                if second.rows_due {
                    self.rows_at(&mut [&mut second], l + 1, following)?;
                }
                self.layer_up(&mut second, l + 1);
            }
            if let Some(settling) = settling {
                self.layer_settle(&mut second, settling)?;
            }
        }
        let (count, looped) = (a.len() + b.len(), t0.elapsed().as_secs_f64());
        self.pieces_touch(count);
        // B's rows of its own into the run's, and B's `Pos` for the output's products, as a
        // piece read after A would leave them.
        let pair = self.pair.as_ref().expect("a pair");
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for (to, from, bytes) in &pair.own {
            enc.copy_buffer_to_buffer(from, 0, to, 0, second.count as u64 * bytes);
        }
        self.gpu.submit([enc.finish()]);
        let ring = k::ring(start, first.count, first.count, self.copies);
        self.gpu.queue.write_buffer(&self.params, 0, &k::run(second.pos, second.count, 0, ring));
        if self.times.is_some() {
            self.piece_times(&first, &format!("a pair's first piece of {}", first.count));
            self.piece_times(&second, &format!("its second piece of {}", second.count));
            println!("  the pair: {:.1} ms a layer, {:.2} s: before the first layer {:.2}, the layers {:.2}, after them {:.2}", 1e3 * t0.elapsed().as_secs_f64() / layers as f64, t0.elapsed().as_secs_f64(), begun, looped - begun, t0.elapsed().as_secs_f64() - looped);
        }
        logits.extend(self.outputs(second.count, all, self.record.then_some(count))?);
        self.stats.tokens += count;
        self.pos += count;
        self.ring = k::ring(ring, second.count, second.count, self.copies);
        Ok(logits)
    }
}
