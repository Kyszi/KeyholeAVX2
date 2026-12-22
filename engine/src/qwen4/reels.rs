//! A written run's commands recorded once for every length of run and played again, with KEYHOLE_RAW_RUNS=1 (crate::reel,
//! which says why it is off; otherwise they are made anew for every run): the same kernels on the same buffers in
//! the same order as `Enc::encode_layer` and its neighbours give wgpu, so the same bits. A run then costs the CPU one
//! small command buffer of wgpu's, goes to the GPU in one submission whatever its length, and leaves the next runs
//! nothing to make.
//!
//! What such commands depend on is `Ahead`'s, and how many positions' logits the run wants. The first run of each
//! kind goes through wgpu as before, so that wgpu has seen every buffer used before a reel uses it; the second
//! records the reel. A run that times its jobs, or keeps the router's scores or a trace, goes as before.

use super::encode::{chosen, Runs};
use super::*;
use crate::reel::{Act, Reel};

/// A kind of run: what its commands depend on, the positions whose logits it wants, and whether its cache warm-up runs
/// beside the VRAM experts (`Qwen4::warm_beside`).
type Kind = (Ahead, usize, bool);

/// The reels of a load, and the kinds of run that have gone through wgpu.
#[derive(Default)]
pub(super) struct Reels {
    seen: Vec<Kind>,
    made: Vec<(Kind, Reel)>,
    pub(super) played: usize, // runs that went as reels since the load
}

impl Reels {
    /// The reel of `Qwen4::reel_of`, for a run that plays it now.
    pub(super) fn play(&mut self, i: usize) -> &Reel {
        self.played += 1;
        &self.made[i].1
    }

    /// Without the reels, whose kernels or buffers may be others from now on. The GPU must be done with them.
    pub(super) fn clear(&mut self) {
        self.made.clear();
    }
}

/// The kernels a list of jobs runs, in order (`encode::dispatch`).
struct Listed<'a>(&'a mut Vec<Act>);

impl Runs for Listed<'_> {
    fn run(&mut self, pipes: &[ComputePipeline], jobs: &[Job], count: usize) {
        for j in jobs {
            let (kernel, bind, grid) = chosen(j, count);
            if !grid.contains(&0) {
                self.0.push(Act::Run(pipes[kernel].clone(), bind.clone(), grid));
            }
        }
    }
}

impl Enc<'_> {
    /// A run's commands from its first layer to its output, as `encode_start`, `encode_layer`, `encode_join` and
    /// `encode_end` give them to wgpu. None for a run they do more for.
    fn acts(&self, count: usize, wanted: usize, checked: bool, beside: bool, clock: Option<(vk::QueryPool, u32)>) -> Option<Vec<Act>> {
        let (_, logits_set) = self.logits_ram?;
        let parts = self.kvram.is_some_and(|kv| count > kv.part); // their `Pos` are written as the commands are made
        if self.seen.is_some() || self.jobs.is_some() || parts {
            return None;
        }
        let rows = (count * self.d * 4) as u64;
        let copy = |from: &Buffer, at: u64, to: &Buffer, to_at: u64, bytes: u64| Act::Copy(from.clone(), at, to.clone(), to_at, bytes);
        let mut acts: Vec<Act> = vec![];
        let stamp = |acts: &mut Vec<Act>, place: usize| {
            if let Some((pool, places)) = clock {
                acts.push(Act::Stamp(pool, place as u32, (place == 0).then_some(places)));
            }
        };
        acts.push(copy(self.start_host, 0, self.cpu_in, 0, rows));
        if self.hist.0 == 0 {
            acts.push(copy(self.start_host, rows, self.ple_in, 0, rows));
        }
        if self.no_wait {
            acts.push(copy(self.mask_host, 0, self.mask, 0, MASK));
        }
        acts.extend(self.warm_up.map(|w| w.start_act()));
        stamp(&mut acts, 0);
        for (l, layer) in self.layer.iter().enumerate() {
            self.mixer_jobs(&mut Listed(&mut acts), l, count, checked);
            if self.record {
                acts.push(copy(self.h, 0, self.record_buffer, (l * self.recorded) as u64 * self.d as u64 * 4, rows));
            }
            match layer.hand.as_ref().filter(|_| !self.whole) {
                Some(hand) => {
                    self.rest(&mut Listed(&mut acts), l, &layer.rest[..layer.rest.len() - 1], count);
                    Listed(&mut acts).run(self.pipes, std::slice::from_ref(hand), count);
                }
                None => {
                    self.rest(&mut Listed(&mut acts), l, &layer.rest, count);
                    acts.push(copy(self.hm, 0, self.x_host, 0, rows));
                    acts.push(copy(self.picked, 0, self.x_host, rows, (count * 12 * self.used) as u64));
                }
            }
            stamp(&mut acts, 3 * l + 1);
            acts.push(Act::Signal(self.events[l][0]));
            Listed(&mut acts).run(self.pipes, &layer.vram, count);
            stamp(&mut acts, 3 * l + 2);
            acts.extend(self.warm_up.iter().flat_map(|w| w.acts(l, beside)));
            acts.push(Act::Wait(self.events[l][1]));
            if !self.bar {
                acts.push(copy(self.cpu_host, 0, self.cpu_in, 0, rows));
            }
            if l + 1 == self.hist.0 {
                acts.push(copy(self.start_host, rows, self.ple_in, 0, rows));
            }
            if self.no_wait && l + 1 < self.layers {
                let at = (l + 1) as u64 * MASKS;
                acts.push(copy(self.mask_host, at, self.mask, at, MASK));
            }
            stamp(&mut acts, 3 * l + 3);
        }
        let into = self.logits_ram.map_or(self.logits_staging, |(buffer, _)| buffer);
        let (logits, sent) = match wanted == 1 && !checked {
            true => {
                acts.extend(self.rows_last.iter().map(|(from, to, size)| copy(from, (count - 1) as u64 * size, to, 0, *size)));
                Listed(&mut acts).run(self.pipes, self.output, 1);
                (self.logits_buffer, self.vocab)
            }
            false => {
                Listed(&mut acts).run(self.pipes, self.output_all, count);
                (self.logits_all, count * self.vocab)
            }
        };
        if let Some((_, places)) = clock {
            stamp(&mut acts, places as usize - 2);
        }
        if !self.few || few::checking() {
            acts.push(copy(logits, 0, into, 0, sent as u64 * 4));
        }
        // Before the event the CPU waits for: wgpu does not know that this run writes the staging buffer, and maps it
        // without waiting for the run.
        if self.record {
            acts.push(copy(self.record_buffer, 0, self.record_staging, 0, self.record_buffer.size()));
        }
        if let (Some(WarmUp { state, staging: Some(staging), .. }), Some(_)) = (self.warm_up, clock) {
            acts.push(copy(state, 0, staging, 0, state.size())); // what the warm-up read (`WarmUp::tally`)
        }
        acts.push(Act::Signal(logits_set));
        if let Some((pool, places)) = clock {
            stamp(&mut acts, places as usize - 1);
            let (room, event) = self.gpu.stamps_room(pool)?;
            acts.push(Act::Stamps(pool, places, room, event));
        }
        Some(acts)
    }
}

impl Qwen4 {
    /// The reel of a run of this kind (`of`, its position None), recorded now if the run before of its kind was the
    /// first (module documentation); None where the run goes through wgpu.
    pub(super) fn reel_of(&mut self, of: Ahead, wanted: usize) -> Option<usize> {
        if !self.gpu.reels || self.scores.is_some() || self.trace.is_some() {
            return None;
        }
        let kind = (of, wanted, self.warm_beside());
        if let Some(i) = self.reels.made.iter().position(|r| r.0 == kind) {
            return Some(i);
        }
        if !self.reels.seen.contains(&kind) {
            self.reels.seen.push(kind);
            return None;
        }
        let began = Instant::now();
        let acts = self.enc().acts(of.count, wanted, of.checked, kind.2, of.clock)?;
        let reel = self.gpu.reel(acts)?;
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            let [kernels, barriers] = reel.counts;
            println!("  a run of {}{}: its commands recorded in {:.1} ms, {kernels} kernels and copies, {barriers} barriers between them", of.count, if of.checked { " that checks drafts" } else { "" }, began.elapsed().as_secs_f64() * 1e3);
        }
        self.reels.made.push((kind, reel));
        Some(self.reels.made.len() - 1)
    }
}
