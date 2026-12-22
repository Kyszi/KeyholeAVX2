//! Two sets of kernel shapes in one load (crate::tune): where `engine tune` asks for a second set (`tune::twin`), the
//! load makes every job whose kernel or grid differs in it twice, the second beside the first (`Job::alt`), and
//! `use_shapes` puts one set's in place between two runs. Its verdict runs a session with the two in turn, pass by pass
//! and piece by piece, on the GPU's clock (`gpu_work`; tune/verdict.rs). Every shape gives the same bits, so the session
//! writes the same tokens whichever set runs a pass.
//!
//! A load with two sets leaves out what holds kernels of its own beyond the jobs: a chain's draft steps recorded ahead
//! and the guessed first draft step (KEYHOLE_GUESS=0), a pair's second piece (KEYHOLE_PAIRS) and the old keys in RAM
//! (KEYHOLE_KVRAM). A piece's experts by expert in kquant_many's shapes (crate::kquant_many) are held for each set
//! (batch.rs `Grouped::alt`); the second set must have the first's of the read shapes (`gate`, `down` and `built`), and
//! where a long piece's experts take kernels of their own (the read shapes' `built`, or the matrix units'), all of them.

use super::*;

impl Qwen4 {
    /// How many sets of kernel shapes the load holds: 1, or 2 where `engine tune` asked for a second.
    pub fn shape_sets(&self) -> usize {
        self.shapes.len()
    }

    /// The card the load opened, as a tune knows it.
    pub fn card(&self) -> crate::tune::Card {
        crate::tune::Card::of(&self.gpu)
    }

    /// Set `which` of the load's kernel shapes: 0 its own, 1 the second where there is one.
    pub fn shape_set(&self, which: usize) -> &crate::tune::Set {
        &self.shapes[which]
    }

    /// The set of kernel shapes that runs now.
    pub fn shapes(&self) -> &crate::tune::Set {
        &self.shapes[self.shapes_now]
    }

    /// Puts set `which`'s kernels in place for the runs from now on (0 the first, 1 the second): once the GPU is done
    /// with what it was given, each job that differs in the other set swaps with its other self, and the commands made
    /// ahead with the set before are forgotten.
    pub fn use_shapes(&mut self, which: usize) {
        assert!(which < self.shapes.len(), "the load holds {} set of shapes", self.shapes.len());
        if which == self.shapes_now {
            return;
        }
        self.gpu.wait();
        let lists = self.layer.iter_mut().flat_map(|l| [&mut l.mixer, &mut l.rest, &mut l.vram, &mut l.guess]);
        for list in lists.chain([&mut self.output, &mut self.output_all]) {
            list.iter_mut().for_each(Job::swap);
        }
        for l in &mut self.layer {
            l.hand.iter_mut().for_each(Job::swap);
        }
        self.grouped.swap();
        if let Some(head) = &mut self.head {
            head.jobs.iter_mut().flatten().for_each(Job::swap);
        }
        if let Some(split) = &mut self.split {
            split.jobs.iter_mut().flatten().flatten().flatten().flatten().for_each(Job::swap);
        }
        self.shapes_now = which;
        self.afresh();
    }

    /// The next run starts as one after `use_shapes` does, whatever set ran before it: once the GPU is done with what it
    /// was given, without the commands made ahead (`ahead`, `behind_made`, and the head's next draft step's and a chain's,
    /// `draft::Head::ahead` and `draft::Chain::ahead`), which hold the kernels of the set they were made with. The
    /// verdict's runs all start so, so that a run after a change of set and one after none are timed alike.
    pub fn afresh(&mut self) {
        self.gpu.wait();
        self.ahead.clear();
        self.reels.clear();
        (self.behind_made, self.behind_last) = (None, None);
        if let Some(head) = &mut self.head {
            head.ahead = None;
            if let Some(chain) = &mut head.chain {
                chain.ahead.iter_mut().for_each(|made| *made = None);
            }
        }
    }

    /// A load's first run with a new tune (crate::tune::file, its crash marker): a piece (a read's kernels), a short run
    /// of 4 positions (a step's at a short run's lengths) and a written pass (a step's, and the head's draft steps),
    /// nothing moving, and then the context forgotten and the counts as the load left them. The piece is long enough that
    /// every read shape of the set serves it, past its `/from`, also where it goes as its two halves (pairs.rs `halves`):
    /// 16 positions at least, twice the largest `/from` and 2 more, and where the set names the placed kernels' shapes
    /// as long as the matrix units take (512), as the batch's buffers and the context hold. What does
    /// not fit the context is left out. A crash of the tune's kernels ends a run of each kind, before the marker goes.
    /// Says what ran, and whether it was all of it (a load whose batch or context is smaller runs less).
    pub fn first_run(&mut self) -> io::Result<(String, bool)> {
        let from = self.shapes().read.as_ref().map_or(0, |r| r.most_from());
        let (pass, short) = (self.short + 1, 4.min(self.short)); // a pass's checking run with its drafts; a short run
        // A set that names the placed kernels' shapes: a piece the matrix units take (crate::mma::from).
        let units = if !self.shapes().placed.is_empty() && crate::mma::way().placed { crate::mma::from() } else { 0 };
        let whole = (2 * (from + 1)).max(16).max(units);
        let piece = whole.min(self.most()).min(self.ctx.saturating_sub(short + pass));
        let (still, trace) = (std::mem::replace(&mut self.still, true), self.trace.take());
        let (stats, turn, drafted, chained) = (self.stats.clone(), self.turn, self.drafted, self.chained);
        let tokens: Vec<u32> = (0..piece + short).map(|t| (1000 + t as u32) % self.vocab as u32).collect();
        let mut run = || -> io::Result<(String, bool)> {
            let mut ran = vec![];
            if piece > self.short {
                self.batch(&tokens[..piece], false)?;
                ran.push(format!("a piece of {piece} positions"));
            }
            if self.pos + short + pass <= self.ctx {
                self.batch(&tokens[piece..], false)?;
                ran.push(format!("a short run of {short}"));
            }
            if self.pos + pass <= self.ctx {
                self.write_most_likely(tokens[0], &mut |_| false)?;
                ran.push("a written pass".into());
            }
            Ok((ran.join(", "), piece == whole && ran.len() == 3))
        };
        let ran = run();
        self.reset();
        (self.still, self.trace) = (still, trace);
        (self.stats, self.turn, self.drafted, self.chained) = (stats, turn, drafted, chained);
        if let Some(times) = &mut self.times {
            *times = Default::default();
        }
        ran
    }

    /// From now on a line of hashes per layer of every step and batch into `file` (KEYHOLE_TRACE's, `traced`), until
    /// it is given None, which writes out what is held.
    pub fn trace_to(&mut self, file: Option<std::fs::File>) {
        if let Some(mut was) = self.trace.take() {
            let _ = std::io::Write::flush(&mut was);
        }
        self.trace = file.map(io::BufWriter::new);
    }

    /// The GPU's own work so far on its clock, seconds, with KEYHOLE_TIMES set: of the written passes (a run's layers
    /// up to their picks, their shared and VRAM experts, the output, and the head's draft steps), and of a prompt's
    /// pieces (every layer's up to its picks and its shared and VRAM experts), the waits for the CPU left out of both.
    pub fn gpu_work(&self) -> Option<[f64; 2]> {
        self.times.as_ref().map(|t| [t.gpu[0] + t.gpu[1] + t.gpu[3] + t.head[0], t.piece_work])
    }
}
