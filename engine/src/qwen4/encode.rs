//! A run's commands for the GPU: each layer's kernels in order, the commands made ahead, the
//! clock's stamps and the output.

use super::*;

/// What a run's commands made ahead (`Qwen4::ahead`) depend on beside the model and its
/// buffers: the position they were made for, the run's length and whether it is a pass's
/// checking run (its every output, and what it leaves to `take_back`), whether they copy the
/// routers' masks in (never waiting), the GPU's clock they stamp (KEYHOLE_TIMES) with its places,
/// and whether they copy every layer's h out (`record`). A run that finds others makes its own.
/// Everything else that changes from one run to the next is read by the kernels when they run
/// (`params`: the position, the run's length, the ring's copy; the masks; VRAM's slots), and a
/// run's grids follow its length alone (`Job::groups`, `dispatch`). So commands made where the
/// next run's position is not known yet (after a checking run, whose next position follows how
/// many of its drafts stay) serve any position (`pos` None); were a grid to follow the position,
/// those runs would make their own. A command that comes to depend on something else makes it
/// part of this.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Ahead {
    pub(super) pos: Option<usize>,
    pub(super) count: usize,
    pub(super) checked: bool,
    pub(super) no_wait: bool,
    pub(super) clock: Option<(vk::QueryPool, u32)>,
    pub(super) record: bool,
    pub(super) warm: bool, // with the cache warm-up (`Qwen4::warming`)
    pub(super) past: bool, // with KEYHOLE_KVRAM's cache in use, whose layers' jobs are others (kvram.rs `rest`)
}

/// A job's kernel for `count` positions, with its bindings and its grid: for more than one, a product's
/// kernel for a short run (up to SHORT positions) or for a batch.
pub(super) fn chosen(j: &Job, count: usize) -> (usize, &wgpu::BindGroup, [u32; 3]) {
    match &j.batch {
        Some(many) if count > 1 => {
            let (_, kernel, bind, [t, y, z]) = many.iter().find(|m| count <= m.0).expect("a product's kernel for every length of run");
            (*kernel, bind, [count.div_ceil(*t as usize) as u32, *y, *z])
        }
        _ => (j.kernel, &j.bind, j.groups(count)),
    }
}

/// Runs jobs for `count` positions inside a compute pass, each by its `chosen` kernel.
pub(super) fn dispatch(pass: &mut wgpu::ComputePass, pipes: &[ComputePipeline], jobs: &[Job], count: usize) {
    for j in jobs {
        let (kernel, bind, [x, y, z]) = chosen(j, count);
        if x == 0 || y == 0 || z == 0 {
            continue; // Per::Short: not for a run of this length
        }
        pass.set_pipeline(&pipes[kernel]);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups(x, y, z);
    }
}

/// What runs a layer's jobs where they may be timed kernel by kernel (`kvram::rest`): a compute pass (`dispatch`), or
/// with KEYHOLE_TIMES=3 a pass for each kernel with the GPU's clock after it (`Timed`).
pub(super) trait Runs {
    fn run(&mut self, pipes: &[ComputePipeline], jobs: &[Job], count: usize);
}

impl Runs for wgpu::ComputePass<'_> {
    fn run(&mut self, pipes: &[ComputePipeline], jobs: &[Job], count: usize) {
        dispatch(self, pipes, jobs, count);
    }
}

/// Jobs run each in a compute pass of its own, the GPU's clock written after each into the next place of `pool`, and
/// the kernel it ran and its layer noted in `names` (batch.rs `Kinds`, KEYHOLE_TIMES=3), as long as the pool has places.
/// A pass's end and a stamp cost the GPU a little each: what this measures is each part's share, not their sum.
pub(super) struct Timed<'a> {
    pub(super) gpu: &'a Gpu,
    pub(super) enc: &'a mut wgpu::CommandEncoder,
    pub(super) pool: vk::QueryPool,
    pub(super) names: &'a mut Vec<(usize, usize)>,
    pub(super) places: usize,
    pub(super) layer: usize,
}

impl Timed<'_> {
    /// A stamp that times no kernel: a layer's start (`usize::MAX` in `names`).
    pub(super) fn mark(&mut self) {
        if self.names.len() < self.places {
            self.gpu.stamp(self.enc, self.pool, self.names.len() as u32, None);
            self.names.push((usize::MAX, self.layer));
        }
    }
}

impl Runs for Timed<'_> {
    fn run(&mut self, pipes: &[ComputePipeline], jobs: &[Job], count: usize) {
        for j in jobs {
            let (kernel, _, [x, y, z]) = chosen(j, count);
            if x == 0 || y == 0 || z == 0 {
                continue;
            }
            dispatch(&mut self.enc.begin_compute_pass(&Default::default()), pipes, std::slice::from_ref(j), count);
            if self.names.len() < self.places {
                self.gpu.stamp(self.enc, self.pool, self.names.len() as u32, None);
                self.names.push((kernel, self.layer));
            }
        }
    }
}

/// A run's commands made ahead (`Qwen4::ahead`): what for, its layers as far as they are made
/// (`done` of them), and once all are, the last layer's join and the output in a command buffer
/// of their own (`tail`, unless KEYHOLE_TAIL=0). Submitted after the layers', the tail lets a
/// submission or poll while the GPU computes the output let go of the layers' command buffer,
/// which wgpu does once it sees it done: in one command buffer with the output, that took the
/// first poll after the output some 0.25 ms of the CPU before the logits were mapped.
pub(super) struct Made {
    pub(super) of: Ahead,
    pub(super) enc: wgpu::CommandEncoder,
    pub(super) done: usize,
    pub(super) tail: Option<wgpu::CommandEncoder>,
    pub(super) pieces: Vec<wgpu::CommandBuffer>, // the layers' commands before `enc`'s, `piece_layers` of them each
}

/// The layers a command buffer of a run's holds at most, or 0 for any number (KEYHOLE_PIECES=0, as
/// before; KEYHOLE_PIECES=N, N whatever the run). The driver gives each of wgpu's command encoders
/// memory of its own for its commands, blocks of 2 MiB that hold 32 of Vulkan's command buffers (and
/// of 1 MiB for what their dispatches bind), and keeps what an encoder took once for whatever it
/// records after; wgpu keeps every encoder it made, for the next command buffers, whichever they are.
/// So an encoder that once made a run's 40 layers in one (some ten blocks) kept them however little it
/// made after, and in a short session (a read of 3,404 tokens and a reply of 1,500) the engine's VRAM
/// grew by 327 MB over the reply, 100 MB with three layers a command buffer (results/qwen-vram.md,
/// "The VRAM a session takes after the load"). wgpu makes two of Vulkan's command buffers a compute
/// pass and one for what follows it: a layer of a step or a short run makes 8 of them, 11 with the
/// cache warm-up (`warm`), so that 3 layers, or 2 with the warm-up, and the one wgpu adds at the
/// submission fit a block.
pub(super) fn piece_layers(warm: bool) -> usize {
    static MOST: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    MOST.get_or_init(|| std::env::var("KEYHOLE_PIECES").ok().and_then(|v| v.parse().ok())).unwrap_or(if warm { 2 } else { 3 })
}

/// Whether a run made ahead has its tail apart (`Made`); KEYHOLE_TAIL=0: in its layers' command buffer.
fn tail_apart() -> bool {
    static APART: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *APART.get_or_init(|| std::env::var_os("KEYHOLE_TAIL").map_or(true, |v| v != "0"))
}

/// Whether a pass's CPU work between its run's last layer and the next run's first submission
/// goes as results/qwen4-35b.md, "A pass's CPU side between two runs", has it: a run in one piece
/// leaves its logits in RAM under an event (`Qwen4::logits_ram`), and the next run's n-gram rows
/// are read while the CPU waits for a draft step (`Qwen4::drafts`). KEYHOLE_BETWEEN=0: the
/// logits through the staging buffer and wgpu's mapping, and the rows asked for at the run's
/// start, as before.
pub(super) fn between() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_BETWEEN").map_or(true, |v| v != "0"))
}

/// Whether a step's or short run's CPU part in one piece writes its sum straight into the next
/// layer's input in VRAM (`Qwen4::cpu_bar`, VRAM the CPU writes), so that the join copies nothing
/// (`Enc::encode_join`). KEYHOLE_JOIN=0: into RAM, and the join copies it in, as before.
pub(super) fn join_bar() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_JOIN").map_or(true, |v| v != "0"))
}

/// Whether a step's or short run's hand-off in one piece has its picks write h′ and themselves
/// straight into the hand-off's memory in RAM (k::pick_host, `Layer::hand`). KEYHOLE_HAND=0: the
/// picks into VRAM and two copies into RAM behind them, as before.
pub(super) fn hand() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_HAND").map_or(true, |v| v != "0"))
}

/// Whether a layer of a step or short run in one piece puts its mixer's kernels and the rest up to
/// its picks in one compute pass, where nothing is copied between them (not `record`): a pass of
/// its own costs a dispatch some 2.9 us more than one after another in a pass (`kbench gaps`: 4.06
/// against 1.13). KEYHOLE_ONE_PASS=0: two passes, as before.
fn one_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_ONE_PASS").is_none_or(|v| v != "0"))
}

/// The longest pass's checking run whose commands are kept made ahead, or 1 for none of them
/// (KEYHOLE_MADE_RUNS, to compare). A checking run that finds its commands made goes to the GPU
/// in one submission, and its CPU does nothing but its parts of the layers: made as it runs, in
/// six submissions, the GPU lost some 70 us at each of the five later ones and the CPU came late
/// for its picks, by some 150 us, at 10 to 15% of a checking run's layers.
///
/// On Linux the default is 8, every checking run of `--draft 8`: a run made as it goes submits while its GPU work
/// waits for an event the CPU sets, and where another program's memory has amdgpu evict one of the engine's buffers
/// meanwhile, the eviction holds the engine's VM lock until that work ends, the submission waits for the lock, the
/// event is never set, and the GPU is reset after 10 s. Under a burst of 3 GB beside the engine: 4 resets in 10 runs
/// made as they go, 0 in 11 made ahead; and 1.8% more written (results/linux-gpu-reset.md).
fn made_runs() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let default = if cfg!(target_os = "linux") { 8 } else { 3 };
    *MOST.get_or_init(|| std::env::var("KEYHOLE_MADE_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(default))
}

/// What a run's commands are made of beside the model's weights (`Qwen4::enc`), borrowed apart from
/// what the CPU's part of a layer changes (`CpuPart`), so that one thread can make commands while
/// another does the CPU's parts (`step_inner`).
pub(super) struct Enc<'a> {
    pub(super) gpu: &'a Gpu,
    pub(super) pipes: &'a [ComputePipeline],
    pub(super) layer: &'a [Layer],
    pub(super) output: &'a [Job],
    pub(super) output_all: &'a [Job],
    pub(super) events: &'a [[vk::Event; 2]],
    pub(super) warm_up: Option<&'a WarmUp>,
    pub(super) start_host: &'a Buffer,
    pub(super) cpu_in: &'a Buffer,
    pub(super) ple_in: &'a Buffer,
    pub(super) mask_host: &'a Buffer,
    pub(super) mask: &'a Buffer,
    pub(super) h: &'a Buffer,
    pub(super) record_buffer: &'a Buffer,
    pub(super) record_staging: &'a Buffer,
    pub(super) hm: &'a Buffer,
    pub(super) x_host: &'a Buffer,
    pub(super) picked: &'a Buffer,
    pub(super) cpu_host: &'a Buffer,
    pub(super) logits_buffer: &'a Buffer,
    pub(super) logits_staging: &'a Buffer,
    pub(super) logits_ram: Option<(&'a Buffer, vk::Event)>,
    pub(super) few: bool, // the output's own jobs send the logits into RAM (few.rs), not a copy (but with KEYHOLE_FEW=check)
    pub(super) logits_all: &'a Buffer,
    pub(super) rows_last: &'a [(Buffer, Buffer, u64)],
    pub(super) hist: (usize, usize),
    pub(super) no_wait: bool,
    pub(super) bar: bool, // the CPU's sums written into cpu_in by the CPU (`Qwen4::cpu_bar`)
    pub(super) seen: Option<&'a Buffer>, // `Qwen4::seen`
    pub(super) record: bool,
    pub(super) whole: bool, // every layer's h′ to RAM, whatever the picks: `record`, the router's scores, the trace
    pub(super) recorded: usize,
    pub(super) layers: usize,
    pub(super) d: usize,
    pub(super) used: usize,
    pub(super) vocab: usize,
    pub(super) kvram: Option<&'a super::kvram::KvRam>, // KEYHOLE_KVRAM's caches (kvram.rs `rest`)
    pub(super) pos: usize,                              // the context's next position
    pub(super) jobs: Option<(vk::QueryPool, &'a (ComputePipeline, BindGroup))>, // KEYHOLE_JOBS' clock and its probe (jobs.rs)
}

/// `Enc` of a model (`$m`, a `Qwen4` or `self`), each field borrowed on its own.
macro_rules! enc {
    ($m:expr) => {
        Enc {
            recorded: $m.recorded(),
            kvram: $m.kvram.as_ref(),
            pos: $m.pos,
            jobs: $m.jobs.as_ref().map(|j| (j.pool, &j.clock)),
            gpu: &$m.gpu,
            pipes: &$m.pipes,
            layer: &$m.layer,
            output: &$m.output,
            output_all: &$m.output_all,
            events: &$m.events,
            warm_up: $m.warm_up.as_ref().filter(|_| $m.warm_now),
            start_host: &$m.start_host,
            cpu_in: &$m.cpu_in,
            ple_in: &$m.ple_in,
            mask_host: &$m.mask_host,
            mask: &$m.mask,
            h: &$m.h,
            record_buffer: &$m.record_buffer,
            record_staging: &$m.rows.record_staging,
            hm: &$m.hm,
            x_host: &$m.x_host,
            picked: &$m.picked,
            cpu_host: &$m.cpu_host,
            logits_buffer: &$m.logits_buffer,
            logits_staging: &$m.logits_staging,
            logits_ram: $m.logits_ram.as_ref().map(|(buffer, _, event)| (buffer, *event)),
            few: $m.few.is_some(),
            logits_all: &$m.logits_all,
            rows_last: &$m.rows.last,
            hist: $m.hist,
            no_wait: $m.no_wait,
            bar: $m.cpu_bar.is_some(),
            seen: $m.seen.as_ref().map(|(buffer, _)| buffer),
            record: $m.record,
            whole: $m.record || $m.scores.is_some() || $m.trace.is_some(),
            layers: $m.layers,
            d: $m.d,
            used: $m.used,
            vocab: $m.vocab,
        }
    };
}
pub(super) use enc;

impl Qwen4 {
    /// The runs whose commands are kept made (`Qwen4::ahead`), the likeliest first: the next
    /// step's, for any position (a checking run's next position follows how many of its drafts
    /// stay, `Ahead`), and with the head a pass's checking runs of two positions and more, up to
    /// `made_runs`. Each is made a layer at a time while the CPU would wait for its picks, and
    /// kept, as far as it was made, until a run of its kind uses it; one used is made again. On Ornith-1.5-35B-A3B, every length made anew in every run, the CPU making them
    /// whenever it could, cost the CPU more than their one submission saved
    /// (results/archive/ornith-draft.md, "Built").
    pub(super) fn ahead_for(&self) -> Vec<(Option<usize>, usize, bool)> {
        // A checking run in halves (`Split`) makes its own, on a thread of its own.
        let halves = self.halving();
        // With KEYHOLE_KVRAM, none longer than a part: its parts' `Pos` are written as its commands are made.
        let most = if self.head.is_some() && self.draft > 0 && !halves { made_runs().min(self.short.min(self.rows_room())).min(self.kvram.as_ref().map_or(usize::MAX, |kv| kv.part)) } else { 1 };
        std::iter::once((None, 1, false)).chain((2..=most).map(|count| (None, count, true))).collect()
    }

    /// What a run's commands are made of (`Enc`), borrowed from the model.
    pub(super) fn enc(&self) -> Enc<'_> {
        enc!(self)
    }

    pub(super) fn ahead_one(&self, next: &mut [Made], clock: Option<(vk::QueryPool, u32)>) -> bool {
        self.enc().ahead_one(next, clock)
    }

    pub(super) fn encode_start(&self, enc: &mut wgpu::CommandEncoder, rows: u64, early: bool, clock: Option<(vk::QueryPool, u32)>) {
        self.enc().encode_start(enc, rows, early, clock)
    }

    pub(super) fn encode_layer(&self, enc: &mut wgpu::CommandEncoder, l: usize, count: usize, checked: bool, clock: Option<(vk::QueryPool, u32)>) {
        self.enc().encode_layer(enc, l, count, checked, clock)
    }

    pub(super) fn encode_join(&self, enc: &mut wgpu::CommandEncoder, l: usize, rows: u64, clock: Option<(vk::QueryPool, u32)>) {
        self.enc().encode_join(enc, l, rows, clock)
    }

    pub(super) fn encode_end(&self, enc: &mut wgpu::CommandEncoder, count: usize, wanted: usize, checked: bool, clock: Option<(vk::QueryPool, u32)>) {
        self.enc().encode_end(enc, count, wanted, checked, clock)
    }

    pub(super) fn output(&self, enc: &mut wgpu::CommandEncoder, at: usize) {
        self.enc().output(enc, at)
    }
}

impl Enc<'_> {
    /// A layer of the first of the next runs' commands not made to their end, and after its
    /// last layer its tail (`Made`); false where all are made.
    pub(super) fn ahead_one(&self, next: &mut [Made], clock: Option<(vk::QueryPool, u32)>) -> bool {
        let Some(m) = next.iter_mut().find(|m| m.done < self.layers) else { return false };
        let (a, l) = (m.of, m.done);
        self.encode_layer(&mut m.enc, l, a.count, a.checked, clock);
        m.done += 1;
        let enc = match m.done == self.layers && tail_apart() {
            true => m.tail.insert(self.gpu.device.create_command_encoder(&Default::default())),
            false => &mut m.enc,
        };
        self.encode_join(enc, l, (a.count * self.d * 4) as u64, clock);
        if m.done == self.layers {
            self.encode_end(enc, a.count, if a.checked { a.count } else { 1 }, a.checked, clock);
        } else if piece_layers(a.warm) > 0 && m.done % piece_layers(a.warm) == 0 {
            let full = std::mem::replace(&mut m.enc, self.gpu.device.create_command_encoder(&Default::default()));
            m.pieces.push(full.finish());
        }
        true
    }

    /// With KEYHOLE_TIMES (`clock`: the pool and its places), the GPU's clock into place `index`
    /// once all before it is done; the first place empties the pool first.
    pub(super) fn stamp(&self, enc: &mut wgpu::CommandEncoder, clock: Option<(vk::QueryPool, u32)>, index: usize) {
        if let Some((pool, stamps)) = clock {
            self.gpu.stamp(enc, pool, index as u32, (index == 0).then_some(stamps));
        }
    }

    /// A run's commands before its first layer: the embeddings into the first layer's input,
    /// `rows` bytes (and, with `early`, the n-gram rows where the first layer is the n-gram one),
    /// never waiting the first router's mask, the clock's first place.
    pub(super) fn encode_start(&self, enc: &mut wgpu::CommandEncoder, rows: u64, early: bool, clock: Option<(vk::QueryPool, u32)>) {
        enc.copy_buffer_to_buffer(&self.start_host, 0, &self.cpu_in, 0, rows);
        if early {
            enc.copy_buffer_to_buffer(&self.start_host, rows, &self.ple_in, 0, rows);
        }
        if self.no_wait {
            enc.copy_buffer_to_buffer(&self.mask_host, 0, &self.mask, 0, MASK);
        }
        if let Some(w) = self.warm_up {
            w.encode_start(enc);
        }
        self.stamp(enc, clock, 0);
    }

    /// Layer `l`'s commands for a run of `count` positions, up to the join: its mixer, the rest up
    /// to the picks, the hand-off (every position's h′, then every position's picks, to RAM, and
    /// the CPU's event), then the shared expert and the picked experts VRAM holds, and the cache
    /// warm-up's read of the next layer's weights (`WarmUp`) while the CPU's sum is not there.
    /// Where the layer has them (`Layer::hand`), the picks write h′ and themselves into RAM: the
    /// two copies, and the barriers around them, are not made.
    pub(super) fn encode_layer(&self, enc: &mut wgpu::CommandEncoder, l: usize, count: usize, checked: bool, clock: Option<(vk::QueryPool, u32)>) {
        let (d, rows, recorded) = (self.d, (count * self.d * 4) as u64, self.recorded);
        let (rest, hand) = (&self.layer[l].rest, self.layer[l].hand.as_ref().filter(|_| !self.whole));
        if let Some(pool) = self.by_job(l) {
            self.encode_by_job(enc, l, count, checked, clock, pool);
            if let Some(w) = self.warm_up {
                w.encode(enc, l);
            }
            return;
        }
        match hand {
            // With the picks' hand-off and nothing copied between the mixer and the rest, both in
            // one compute pass (`one_pass`).
            Some(hand) if !self.record && one_pass() => {
                let mut pass = enc.begin_compute_pass(&Default::default());
                self.mixer_jobs(&mut pass, l, count, checked);
                self.rest(&mut pass, l, &rest[..rest.len() - 1], count);
                dispatch(&mut pass, &self.pipes, std::slice::from_ref(hand), count);
            }
            _ => {
                self.mixer_jobs(&mut enc.begin_compute_pass(&Default::default()), l, count, checked);
                if self.record {
                    enc.copy_buffer_to_buffer(&self.h, 0, &self.record_buffer, (l * recorded * d * 4) as u64, rows);
                }
                match hand {
                    Some(hand) => {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        self.rest(&mut pass, l, &rest[..rest.len() - 1], count);
                        dispatch(&mut pass, &self.pipes, std::slice::from_ref(hand), count);
                    }
                    None => {
                        self.rest(&mut enc.begin_compute_pass(&Default::default()), l, rest, count);
                        enc.copy_buffer_to_buffer(&self.hm, 0, &self.x_host, 0, rows);
                        enc.copy_buffer_to_buffer(&self.picked, 0, &self.x_host, rows, (count * 12 * self.used) as u64);
                    }
                }
            }
        }
        self.stamp(enc, clock, 3 * l + 1);
        match hand {
            Some(_) => self.gpu.signal_cpu_written(enc, self.events[l][0]),
            None => self.gpu.signal_cpu(enc, self.events[l][0]),
        }
        dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, &self.layer[l].vram, count);
        self.stamp(enc, clock, 3 * l + 2);
        if let Some(w) = self.warm_up {
            w.encode(enc, l);
        }
    }

    /// Layer `l`'s mixer for a run of `count` positions into `pass`. A checking run leaves the
    /// n-gram history as it found it (`take_back` moves it on).
    /// Layer `l`'s `rest` (or all of it but the last), as kvram.rs `rest` dispatches it: a run made
    /// ahead is never longer than a part (`Qwen4::ahead_for`), so the position given matters only
    /// to a run whose commands are made as it runs.
    fn rest(&self, pass: &mut wgpu::ComputePass, l: usize, rest: &[Job], count: usize) {
        super::kvram::rest(self.kvram, self.gpu, pass, self.pipes, l, (0, self.pos), rest, count);
    }

    fn mixer_jobs(&self, pass: &mut wgpu::ComputePass, l: usize, count: usize, checked: bool) {
        let mixer = &self.layer[l].mixer;
        let skip = if checked && l == self.hist.0 { self.hist.1 } else { mixer.len() };
        dispatch(pass, self.pipes, &mixer[..skip], count);
        dispatch(pass, self.pipes, &mixer[(skip + 1).min(mixer.len())..], count);
    }

    /// The join of layer `l`: the GPU waits for the CPU's sum and copies its `rows` bytes in for
    /// the next layer's first kernel; behind the same event, the n-gram rows where the next layer
    /// is the n-gram one (`cpu_part` wrote them before it), and never waiting the next router's mask.
    /// Where the CPU wrote its sum into VRAM itself (`bar`), there is nothing to copy.
    pub(super) fn encode_join(&self, enc: &mut wgpu::CommandEncoder, l: usize, rows: u64, clock: Option<(vk::QueryPool, u32)>) {
        match self.bar {
            true => self.gpu.wait_for_cpu_kernels(enc, self.events[l][1]),
            false => {
                self.gpu.wait_for_cpu(enc, self.events[l][1]);
                enc.copy_buffer_to_buffer(&self.cpu_host, 0, &self.cpu_in, 0, rows);
            }
        }
        // With `seen` (`engine back --trials`), the CPU's sum as the GPU has it now, into RAM.
        if let Some(seen) = self.seen {
            enc.copy_buffer_to_buffer(self.cpu_in, 0, seen, l as u64 * (seen.size() / self.layers as u64), rows);
        }
        if l + 1 == self.hist.0 {
            enc.copy_buffer_to_buffer(&self.start_host, rows, &self.ple_in, 0, rows);
        }
        if self.no_wait && l + 1 < self.layers {
            let at = (l + 1) as u64 * MASKS;
            enc.copy_buffer_to_buffer(&self.mask_host, at, &self.mask, at, MASK);
        }
        self.stamp(enc, clock, 3 * l + 3);
    }

    /// The output's commands, the logits of the last of `count` positions, or of `wanted` of
    /// them: of one position as a batch's piece computes it, of several all at once on the run's
    /// own rows, a checking run's on its rows whatever its length; then into RAM.
    pub(super) fn encode_end(&self, enc: &mut wgpu::CommandEncoder, count: usize, wanted: usize, checked: bool, clock: Option<(vk::QueryPool, u32)>) {
        let vocab = self.vocab;
        let into = self.logits_ram.map_or(self.logits_staging, |(buffer, _)| buffer);
        match wanted == 1 && !checked {
            true => {
                self.output(enc, count - 1);
                self.stamp_kernels(enc, clock);
                if !self.few || few::checking() {
                    enc.copy_buffer_to_buffer(&self.logits_buffer, 0, into, 0, vocab as u64 * 4);
                }
            }
            false => {
                let mut pass = enc.begin_compute_pass(&Default::default());
                dispatch(&mut pass, &self.pipes, &self.output_all, count);
                drop(pass);
                self.stamp_kernels(enc, clock);
                if !self.few || few::checking() {
                    enc.copy_buffer_to_buffer(&self.logits_all, 0, into, 0, (count * vocab * 4) as u64);
                }
            }
        }
        // The logits in RAM, for the CPU behind this event (`step_inner`); with few.rs's, written by kernels.
        if let Some((_, event)) = self.logits_ram {
            match self.few {
                true => self.gpu.signal_cpu_written(enc, event),
                false => self.gpu.signal_cpu(enc, event),
            }
        }
        if let Some((pool, places)) = clock {
            self.stamp(enc, clock, places as usize - 1); // the clock's last place
            self.gpu.copy_stamps(enc, pool, places); // the places into RAM (`Gpu::stamps_in_ram`)
        }
        if self.record {
            enc.copy_buffer_to_buffer(self.record_buffer, 0, self.record_staging, 0, self.record_buffer.size());
        }
        if let (Some(WarmUp { state, staging: Some(staging), .. }), Some(_)) = (self.warm_up, clock) {
            enc.copy_buffer_to_buffer(state, 0, staging, 0, state.size()); // what the warm-up read (`WarmUp::tally`)
        }
    }

    /// With KEYHOLE_TIMES, the clock's place before the last: the output's kernels done, before the
    /// logits are copied into RAM.
    fn stamp_kernels(&self, enc: &mut wgpu::CommandEncoder, clock: Option<(vk::QueryPool, u32)>) {
        if let Some((_, places)) = clock {
            self.stamp(enc, clock, places as usize - 2);
        }
    }

    /// Encodes the output (section 4.3) for position `at` of the run: its rows of the run's
    /// buffers copied to the output's own, then the output mixer and the output matrix.
    pub(super) fn output(&self, enc: &mut wgpu::CommandEncoder, at: usize) {
        for (from, to, size) in self.rows_last {
            enc.copy_buffer_to_buffer(from, at as u64 * size, to, 0, *size);
        }
        dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, &self.output, 1);
    }
}
