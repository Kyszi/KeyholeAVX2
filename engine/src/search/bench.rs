//! What the searches time and check kernels with: kernels compiled several at a time as a load compiles them, runs of
//! them in one pass, what they wrote read back, inputs made the same on every PC, and work timed on the GPU's clock in
//! alternation.

use crate::gpu::{bytes, Gpu};
use crate::kquant_reads;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use wgpu::{BindGroup, Buffer, CommandEncoder, ComputePipeline};

/// A dispatch's workgroups.
pub type Grid = (u32, u32, u32);

/// A kernel's specialization constants.
pub type Constants = Vec<(&'static str, f64)>;

/// A kernel run: the kernel, its buffers, its workgroups.
pub type Step<'a> = (&'a ComputePipeline, &'a BindGroup, Grid);

/// Numbers from a seed (xorshift), the same on every PC.
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// In [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// `n` random numbers of about `scale`, as often below 0 as above.
pub fn numbers(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| (r.unit() + r.unit() + r.unit() - 1.5) * scale).collect()
}

/// `n` random numbers from -1 to 1.
pub fn floats(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| 2.0 * r.unit() - 1.0).collect()
}

/// `n` inputs of the kinds that a kernel's order of adding shows where random ones may not: zeros of both signs, large
/// magnitudes beside their negatives (whose sums cancel), tiny ones, numbers below the smallest normal float, and plain
/// ones of either sign, in an order of their own for each seed. No sum of them overflows a float in a product with a
/// model's weights.
pub fn extreme(n: usize, seed: u64) -> Vec<f32> {
    const KINDS: [f32; 14] = [0.0, -0.0, 1.0e6, -1.0e6, 3.0e5, -2.5e5, 1.0e-30, -1.0e-30, 5.0e-40, -5.0e-40, 1.0, -1.0, 0.33333334, -7.0e-3];
    let mut r = Rng::new(seed);
    (0..n).map(|_| KINDS[(r.next() % KINDS.len() as u64) as usize] * if r.next() % 16 == 0 { 0.5 } else { 1.0 }).collect()
}

/// Kernels compiled at once: the processor's threads, up to 16.
pub fn at_once() -> usize {
    std::thread::available_parallelism().map_or(8, |n| n.get().min(16))
}

/// `parts` (each a source and its constants) compiled, several at a time, as a load compiles them: workgroup memory
/// zeroed first where the load has it zeroed (qwen4/open.rs `make`; kquant_reads::uncleared).
pub fn compiled(gpu: &Gpu, parts: &[(&str, &[(&'static str, f64)])]) -> Vec<ComputePipeline> {
    let next = AtomicUsize::new(0);
    let made: Vec<OnceLock<ComputePipeline>> = parts.iter().map(|_| Default::default()).collect();
    std::thread::scope(|scope| {
        for _ in 0..at_once().min(parts.len().max(1)) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some((source, constants)) = parts.get(i) else { break };
                let _ = made[i].set(gpu.kernel_as(source, constants, Gpu::clears() && !kquant_reads::uncleared(source)));
            });
        }
    });
    made.into_iter().map(|m| m.into_inner().expect("compiled")).collect()
}

/// A kernel's source, its constants and its grid.
pub type Dispatch = (String, Constants, Grid);

/// Kernels compiled once each, by source and constants, and how many were.
#[derive(Default)]
pub struct Made {
    pipes: std::collections::HashMap<(String, String), ComputePipeline>,
    pub count: usize,
}

impl Made {
    /// The kernels of `parts` in order, those not made before compiled together.
    pub fn of(&mut self, gpu: &Gpu, parts: &[&Dispatch]) -> Vec<ComputePipeline> {
        let key = |p: &Dispatch| (p.0.clone(), format!("{:?}", p.1));
        let mut new: Vec<&Dispatch> = vec![];
        for p in parts {
            if !self.pipes.contains_key(&key(p)) && !new.iter().any(|n| key(n) == key(p)) {
                new.push(p);
            }
        }
        let made = compiled(gpu, &new.iter().map(|p| (p.0.as_str(), p.1.as_slice())).collect::<Vec<_>>());
        self.count += made.len();
        new.into_iter().zip(made).for_each(|(p, pipe)| _ = self.pipes.insert(key(p), pipe));
        parts.iter().map(|p| self.pipes[&key(p)].clone()).collect()
    }
}

/// Kernel runs in one pass.
pub fn pass(enc: &mut CommandEncoder, steps: &[Step]) {
    let mut pass = enc.begin_compute_pass(&Default::default());
    for (kernel, bind, g) in steps {
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, *bind, &[]);
        pass.dispatch_workgroups(g.0, g.1, g.2);
    }
}

/// `out`'s first `len` words after `steps`.
pub fn read_back(gpu: &Gpu, steps: &[Step], out: &Buffer, len: usize) -> Vec<u32> {
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    pass(&mut enc, steps);
    let mut got = vec![0f32; len];
    gpu.finish(enc, out, &gpu.staging((len * 4) as u64), &mut got);
    got.iter().map(|v| v.to_bits()).collect()
}

/// Whether two kernels wrote the same: every word the same bits, any NaN counting as any other.
pub fn same(a: &[u32], b: &[u32]) -> bool {
    let nan = |w: u32| f32::from_bits(w).is_nan();
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| x == y || (nan(x) && nan(y)))
}

/// A buffer of these floats, read by kernels.
pub fn input(gpu: &Gpu, values: &[f32]) -> Buffer {
    gpu.weights(bytes(values))
}

/// The middle of `v` (of an even number, the higher of the two).
pub fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// A pool of `count` timestamps, given back to the device when it is dropped.
pub struct Stamps<'a> {
    gpu: &'a Gpu,
    pub pool: ash::vk::QueryPool,
}

impl<'a> Stamps<'a> {
    pub fn new(gpu: &'a Gpu, count: u32) -> Stamps<'a> {
        Stamps { gpu, pool: gpu.stamps(count) }
    }
}

impl Drop for Stamps<'_> {
    fn drop(&mut self) {
        self.gpu.wait();
        unsafe { self.gpu.raw().destroy_query_pool(self.pool, None) };
    }
}

/// Each of `n` candidates' work timed in turn, `rounds` times over, each the best of 3 runs in a round, so that a drift
/// of the card's clock reaches all of them alike: per candidate the median over the rounds and the best, in seconds. A
/// run is `warm` (its work in the same submission, not timed: the card at its clock, and the cache filled with other
/// bytes) and then `work` between two timestamps.
pub fn alternation(gpu: &Gpu, stamps: ash::vk::QueryPool, rounds: usize, n: usize, mut warm: impl FnMut(&mut CommandEncoder, usize), mut work: impl FnMut(&mut CommandEncoder, usize)) -> Vec<(f64, f64)> {
    let mut all = vec![vec![]; n];
    for _ in 0..rounds.max(1) {
        for (c, times) in all.iter_mut().enumerate() {
            let mut best = f64::MAX;
            for _ in 0..3 {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                warm(&mut enc, c);
                gpu.stamp(&mut enc, stamps, 0, Some(2));
                work(&mut enc, c);
                gpu.stamp(&mut enc, stamps, 1, None);
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                let at = gpu.stamped(stamps, 2);
                best = best.min((at[1] - at[0]) as f64 / 1e9);
            }
            times.push(best);
        }
    }
    all.iter().map(|t| (median(t), t.iter().cloned().fold(f64::MAX, f64::min))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inputs_are_the_same_on_every_pc() {
        assert_eq!(Rng::new(5).next(), Rng::new(5).next());
        let e = extreme(4096, 3);
        assert!(e.iter().all(|v| v.is_finite()) && e.iter().any(|v| *v == 0.0 && v.is_sign_negative()) && e.iter().any(|v| v.is_subnormal()));
        assert!(same(&[f32::NAN.to_bits(), 1], &[(-f32::NAN).to_bits(), 1]) && !same(&[0.0f32.to_bits()], &[(-0.0f32).to_bits()]));
    }
}
