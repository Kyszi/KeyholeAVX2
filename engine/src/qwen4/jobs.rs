//! What every kernel of a written pass takes on the GPU's clock (KEYHOLE_JOBS=1), where KEYHOLE_TIMES
//! has a layer's two parts: to see on a card where its time goes. Each job of a layer then runs in a
//! compute pass of its own with the clock read behind it, which costs every job a little more than it
//! takes in the engine's own passes; the bits are the same. `run` prints the account at its end. The drafting
//! head's kernels are timed so too, and printed every 128 passes (draft.rs `Profile`): its steps then run one by one,
//! none of them behind a pass's output or in a chain.

use super::*;
use std::collections::BTreeMap;

/// The clock's places a layer has: where it starts, behind every job, and behind the hand-off's signal.
const PLACES: u32 = 128;

/// The account: by a run's positions, a job's place in its layer (the hand-off's signal after those before it) and its name.
pub(super) struct Jobs {
    pub(super) pool: vk::QueryPool,
    pub(super) clock: (ComputePipeline, BindGroup), // kernels::CLOCK
    runs: BTreeMap<usize, usize>,
    took: BTreeMap<(usize, bool, String), Took>,
}

/// A job's microseconds, every time it ran: [layer][run].
#[derive(Default, Clone)]
struct Took {
    layers: Vec<Vec<f32>>,
}

impl Took {
    /// By layer the median, of the layers that have the job.
    fn medians(&self) -> Vec<f64> {
        self.layers.iter().filter(|l| !l.is_empty()).map(|l| {
            let mut l = l.clone();
            l.sort_by(f32::total_cmp);
            l[l.len() / 2] as f64
        }).collect()
    }
}

/// Whether KEYHOLE_JOBS asks for the account.
pub(super) fn on() -> bool {
    std::env::var_os("KEYHOLE_JOBS").is_some_and(|v| v != "0")
}

/// The layers behind whose jobs the clock's probe runs.
fn probed(l: usize) -> bool {
    l % 8 == 7
}

impl Jobs {
    /// With KEYHOLE_JOBS=1, for a model of `layers` layers.
    pub(super) fn asked(gpu: &Gpu, layers: usize) -> Option<Jobs> {
        on().then(|| {
            let kernel = gpu.kernel(kernels::CLOCK, &[]);
            let bind = gpu.bind(&kernel, &[&gpu.storage(256)]);
            Jobs { pool: gpu.stamps(PLACES * layers as u32), clock: (kernel, bind), runs: BTreeMap::new(), took: BTreeMap::new() }
        })
    }

    /// The account, a run's length at a time: its jobs, those that took most first.
    pub(super) fn report(&self) {
        for (&count, &runs) in &self.runs {
            let mut all: Vec<(&(usize, bool, String), Vec<f64>)> = self.took.iter().filter(|(k, _)| k.0 == count).map(|(k, t)| (k, t.medians())).collect();
            let ms = |by: &[f64]| by.iter().sum::<f64>() / 1e3;
            all.sort_by(|a, b| ms(&b.1).total_cmp(&ms(&a.1)));
            let part = |after: bool| all.iter().filter(|(k, _)| k.1 == after).map(|(_, by)| ms(by)).sum::<f64>();
            println!("  job by job (KEYHOLE_JOBS, each in a pass of its own; a layer's job at its median), {runs} runs of {count} positions: up to the picks {:.2} ms a run, the shared and VRAM experts {:.2}", part(false), part(true));
            for (key, by) in all.iter().filter(|(_, by)| ms(by) >= 0.02) {
                let mut by = by.clone();
                by.sort_by(f64::total_cmp);
                println!("    {:>7.3} ms a run, {:>3} layers, us each {:>7.1} ({:.1} to {:.1} by layer)  {}", ms(&by), by.len(), by[by.len() / 2], by[0], by[by.len() - 1], key.2);
            }
        }
    }
}

impl Enc<'_> {
    /// Whether layer `l`'s jobs go one by one under the clock: with KEYHOLE_JOBS, in a run whose picks
    /// hand themselves over, without KEYHOLE_KVRAM (whose jobs kvram.rs chooses).
    pub(super) fn by_job(&self, l: usize) -> Option<(vk::QueryPool, &(ComputePipeline, BindGroup))> {
        self.jobs.filter(|_| self.kvram.is_none() && !self.whole && self.layer[l].hand.is_some())
    }

    /// Layer `l`'s jobs for a run of `count` positions in their order, as `encode_layer` dispatches
    /// them, and how many of them go before the hand-off.
    fn jobs_of(&self, l: usize, count: usize, checked: bool) -> (Vec<&Job>, usize) {
        let layer = &self.layer[l];
        let skip = if checked && l == self.hist.0 { self.hist.1 } else { layer.mixer.len() };
        let before = layer.mixer.iter().enumerate().filter(|(i, _)| *i != skip).map(|(_, j)| j).chain(&layer.rest[..layer.rest.len() - 1]).chain(&layer.hand);
        let runs = |j: &&Job| !chosen(j, count).2.contains(&0);
        let mut jobs: Vec<&Job> = before.filter(runs).collect();
        let hand = jobs.len();
        jobs.extend(layer.vram.iter().filter(runs));
        (jobs, hand)
    }

    /// `encode_layer` up to the cache warm-up, a pass a job, the clock behind each.
    pub(super) fn encode_by_job(&self, enc: &mut wgpu::CommandEncoder, l: usize, count: usize, checked: bool, clock: Option<(vk::QueryPool, u32)>, (pool, probe): (vk::QueryPool, &(ComputePipeline, BindGroup))) {
        let first = l as u32 * PLACES;
        let (jobs, hand) = self.jobs_of(l, count, checked);
        assert!(jobs.len() as u32 + 3 <= PLACES, "a layer of more jobs than the clock has places for");
        self.gpu.clear_stamps(enc, pool, first, PLACES);
        self.gpu.stamp(enc, pool, first, None);
        let mut next = first + 1;
        for (i, job) in jobs.iter().enumerate() {
            if i == hand {
                self.stamp(enc, clock, 3 * l + 1);
                self.gpu.signal_cpu_written(enc, self.events[l][0]);
                self.gpu.stamp(enc, pool, next, None);
                next += 1;
            }
            dispatch(&mut enc.begin_compute_pass(&Default::default()), self.pipes, std::slice::from_ref(job), count);
            self.gpu.stamp(enc, pool, next, None);
            next += 1;
        }
        if probed(l) {
            crate::gpu::run(&mut enc.begin_compute_pass(&Default::default()), &probe.0, &probe.1, (kernels::CLOCK_GROUPS, 1));
            self.gpu.stamp(enc, pool, next, None);
        }
        self.stamp(enc, clock, 3 * l + 2);
    }
}

impl Qwen4 {
    /// The clock's places of a run that is done, into the account.
    pub(super) fn jobs_taken(&mut self, count: usize, checked: bool) {
        let Some(mut jobs) = self.jobs.take() else { return };
        let enc = self.enc();
        // (kept apart from the account while the model is borrowed; its pool is what `by_job` asks for)
        let here: Vec<bool> = (0..self.layers).map(|l| Enc { jobs: Some((jobs.pool, &jobs.clock)), ..self.enc() }.by_job(l).is_some()).collect();
        for l in (0..self.layers).filter(|&l| here[l]) {
            let (list, hand) = enc.jobs_of(l, count, checked);
            let at = self.gpu.stamped_from(jobs.pool, l as u32 * PLACES, list.len() as u32 + 2 + probed(l) as u32);
            let mut names: Vec<(bool, String)> = list
                .iter()
                .enumerate()
                .map(|(i, job)| {
                    let kernel = chosen(job, count).0;
                    (i >= hand, format!("{} {}", self.kinds[kernel], self.labels[kernel].replace("(\"", "").replace("\", ", " ").replace(".0)", "").replace(')', "")))
                })
                .collect();
            names.insert(hand, (true, "the hand-off's signal".into()));
            if probed(l) {
                names.push((true, "(not the engine's: kernels::CLOCK, by whose time the card's clock is known)".into()));
            }
            // Two jobs of a layer by one name are told apart by their order.
            for i in 0..names.len() {
                let before = names[..i].iter().filter(|n| n.1.split(" #").next() == Some(names[i].1.as_str())).count();
                if before > 0 {
                    names[i].1 += &format!(" #{}", before + 1);
                }
            }
            for (i, (after, name)) in names.into_iter().enumerate() {
                let took = jobs.took.entry((count, after, name)).or_insert_with(|| Took { layers: vec![vec![]; self.layers] });
                took.layers[l].push((at[i + 1] as f64 - at[i] as f64) as f32 / 1e3);
            }
        }
        *jobs.runs.entry(count).or_default() += 1;
        self.jobs = Some(jobs);
    }
}
