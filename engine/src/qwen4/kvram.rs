//! Old positions' keys and values in RAM (results/kv-ram.md), with KEYHOLE_KVRAM=1 in the environment
//! (off unless set).
//!
//! Each sparse-attention layer keeps a cache of KEYHOLE_KVRAM_SLOTS slots (20,480 unless set) of a
//! block of four positions each in VRAM, where its keys and values are without the switch: the shared
//! buffers' first rows, the experts after them (open.rs). The keys' room grows into the experts' as
//! without the switch (`make_room`) until it holds the cache's rows (`KvRam::cap`), and stops there:
//! past it no expert leaves VRAM for keys. The blocks the cache does not hold are in a pool in RAM that
//! the GPU reads and writes over the card's link (`Gpu::host_storage`): each block in one place, so the
//! pool and the experts that stay in VRAM take the RAM that those experts would take without the switch.
//!
//! While no run has passed the cache's rows, every position is at its own row, and a layer runs the
//! attention's own kernels, as without the switch: up to there the switch costs nothing. The first run
//! that would pass them gives each block filed so far the slot at its own place and the pool every slot
//! free (`KvRam::spill`). From then on each sparse layer of a run finds the blocks its positions read in
//! the cache (qwen4_kernels/kvram.rs: `resolve`), gives each it does not hold the slot used least
//! lately, whose block goes to the pool, and moves both over the link (`gather`); files the run's keys
//! and values in their slots (the cache's `prep`, moved after the indexer, which reads none of them),
//! and attends through the table. A run longer than a part (`KvRam::part`) has its attention in parts,
//! so that the blocks a part reads always fit the cache. Going back to a position within the cache's
//! rows puts every block before it at its own row again and the attention's own kernels return (`clear`,
//! `stage`, `unstage`); going back to one past them forgets the blocks taken back (`clear`). The numbers
//! the attention reads, and their order, are the same: so are the bits. The pool's RAM is taken from
//! what `--ram-gb` gives the experts. The head's own layer keeps its cache as it is.
//!
//! Past a context of LONG (262,144) positions the switch is on unless KEYHOLE_KVRAM=0: every
//! position's keys and values in VRAM would take 10.7 GB at 524,288 in 16 bits, more than the card
//! beside the model. There the load also checks what grows with the context and that wgpu 24 does
//! not: the workgroup memory of the indexer's choice (k::idx_select_rows: the same up to some 780,000) and
//! of `resolve` (its bitmap of the context's blocks) against the card's, and a pool's buffer against
//! its largest (`long_check`); and the pools' RAM against `--ram-gb` (`ram_left`). Where one does not
//! fit, the load stops with the largest context that does, where the driver would otherwise be left
//! to fail, or not. And there `resolve`'s bitmap is sized in its source rather than by its override,
//! and shares its array with the ranks' histogram (`resolve_source`, k::resolve_words): at 524,288
//! positions naga 24, which wgpu 24 compiles a kernel with, panicked on it (an override's array that
//! comes out as a type the kernel has already), and the two apart took more than the RX 9070 XT's
//! 32 KB. Up to LONG `resolve` is as it was.

use super::*;

/// A layer's cache's slots unless KEYHOLE_KVRAM_SLOTS says otherwise: 81,920 positions. At 230,000
/// positions of Qwen4-35B-A3B's 4-bit-experts file a cache of 10,496 slots read the prompt 7.1%
/// slower than the keys in VRAM, one of 20,480 as fast (results/kv-ram.md, "Ported").
pub(super) const SLOTS: usize = 20_480;

/// The context past which the switch is on unless KEYHOLE_KVRAM=0 (module documentation):
/// Qwen4-35B-A3B's modes' largest, the most whose keys and values fit VRAM in 16 bits.
pub(super) const LONG: usize = 262_144;

/// With KEYHOLE_KVRAM set (and not 0), or unset past LONG positions, for a context of `ctx`
/// positions: the slots of a layer's cache. None where the context fits the cache's rows: it would
/// never be used.
pub(super) fn asked(ctx: usize) -> Option<usize> {
    let var = std::env::var_os("KEYHOLE_KVRAM");
    let slots = std::env::var("KEYHOLE_KVRAM_SLOTS").ok().and_then(|s| s.parse().ok()).unwrap_or(SLOTS);
    asked_by(var.as_ref().map(|v| v.to_string_lossy()).as_deref(), slots, ctx)
}

/// `asked` by the switch's value (None: unset) and the slots.
fn asked_by(var: Option<&str>, slots: usize, ctx: usize) -> Option<usize> {
    let on = match var {
        Some("0") => false,
        None | Some("") => ctx > LONG,
        Some(_) => true,
    };
    (on && 4 * slots < ctx).then_some(slots)
}

/// The pool's slots for a context of `ctx` positions and a cache of `slots`: every block the cache
/// does not hold, and at least as many as it holds, for going back within its rows (`unstage`).
fn pool_slots(ctx: usize, slots: usize) -> usize {
    ctx.div_ceil(4).saturating_sub(slots).max(slots)
}

/// The RAM the pools take for a context of `ctx` positions, by the model file's header: every
/// sparse-attention layer's keys and values of `pool_slots` blocks, in 16 or 32 bits as KEYHOLE_KV16
/// says.
fn pool_bytes(g: &Gguf, ctx: usize, slots: usize) -> u64 {
    let int = |name: &str| g.ints.get(&format!("qwen4exp.{name}")).map_or(0, |&n| n as usize);
    let layers = int("block_count") - int("nextn_predict_layers");
    let sparse = (0..layers).filter(|l| g.tensors.contains_key(&format!("blk.{l}.attn_q.weight"))).count();
    let width = if std::env::var_os("KEYHOLE_KV16").is_some_and(|v| v != "0") { 2 } else { 4 };
    (2 * sparse * 4 * pool_slots(ctx, slots) * int("attention.head_count_kv") * int("attention.key_length") * width) as u64
}

/// `resolve`'s source for a cache of `slots` in a context of `ctx` positions: past LONG with its
/// bitmap sized in the source and shared with its histogram (`k::resolve_words`); up to LONG as it is.
fn resolve_source(ctx: usize, slots: usize) -> String {
    match ctx > LONG {
        true => k::resolve_words(slots, words(ctx)),
        false => k::resolve(slots),
    }
}

/// Words of `resolve`'s bitmap of a context's blocks.
fn words(ctx: usize) -> usize {
    ctx.div_ceil(4).div_ceil(32)
}

/// The largest context, in steps of 1,024 positions from `from` up to `ctx`, for which `fits`
/// holds (all of them fit at fewer positions); `from` where none does.
fn largest(from: usize, ctx: usize, fits: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (from / 1024, ctx / 1024 + 1); // fits at lo * 1024 (or nothing does), not at hi * 1024
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        match fits(mid * 1024) {
            true => lo = mid,
            false => hi = mid,
        }
    }
    lo * 1024
}

/// The RAM `--ram-gb` leaves the experts: all of it, or with the switch what the pools do not take.
/// Past the header's context the positions are beyond what the model was made for: said, not refused.
pub(super) fn ram_left(g: &Gguf, ctx: usize, ram_bytes: usize) -> io::Result<usize> {
    if let Some(&made) = g.ints.get("qwen4exp.context_length").filter(|&&n| n > 0 && ctx > n as usize) {
        println!("  a context of {ctx} positions: the model file's header gives {made}; past it the positions are beyond what the model was made for");
    }
    let Some(slots) = asked(ctx) else { return Ok(ram_bytes) };
    let pool = pool_bytes(g, ctx, slots) as usize;
    match ram_bytes > pool {
        true => Ok(ram_bytes - pool),
        false => {
            let most = largest(4 * slots, ctx, |n| (pool_bytes(g, n, slots) as usize) < ram_bytes);
            Err(io::Error::other(format!("KEYHOLE_KVRAM: the keys and values of {ctx} positions the cache does not hold take {:.2} GB of RAM, and --ram-gb gives {:.2}: at most {most} positions leave the experts any (KEYHOLE_KV16=1 halves the pool)", pool as f64 / 1e9, ram_bytes as f64 / 1e9)))
        }
    }
}

/// Bytes of workgroup memory a kernel's `source` takes with its `constants` (naga, which wgpu 24
/// compiles it with): each variable's size rounded up to 16.
fn workgroup_bytes(source: &str, constants: &[(&str, f64)]) -> Result<u64, String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).map_err(|e| format!("{e:?}"))?;
    let constants: naga::back::PipelineConstants = constants.iter().map(|&(k, v)| (k.to_string(), v)).collect();
    let (module, _) = naga::back::pipeline_constants::process_overrides(&module, &info, &constants).map_err(|e| format!("{e:?}"))?;
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).map_err(|e| format!("{e:?}"))?;
    Ok(module.global_variables.iter().filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup).map(|(_, v)| (layouter[v.ty].size as u64).next_multiple_of(16)).sum())
}

/// The kernels whose workgroup memory a context of `ctx` positions sizes, and the bytes each
/// takes: the indexer's choice (`budget` blocks chosen of a row of scores: the same up to some
/// 780,000 positions, k::SELECT_POOL, then a bit a block of the row) and, with a cache of `slots`,
/// `resolve` (a bit for each of the context's blocks).
fn growing(ctx: usize, budget: usize, slots: Option<usize>) -> Vec<(&'static str, u64)> {
    let f = |v: usize| v as f64;
    let mut kernels = vec![("the indexer's choice", workgroup_bytes(&k::idx_select_rows(k::score_row(ctx)), &[("BUDGET", f(budget)), ("ROW", f(k::score_row(ctx)))]))];
    if let Some(slots) = slots {
        kernels.push(("KEYHOLE_KVRAM's resolve", workgroup_bytes(&resolve_source(ctx, slots), &[("BUDGET", f(budget)), ("SLOTS", f(slots)), ("WORDS", f(words(ctx)))])));
    }
    kernels.into_iter().map(|(name, bytes)| (name, bytes.unwrap_or_else(|e| panic!("{name}'s source: {e}")))).collect()
}

/// Past LONG positions, before the kernels are made (module documentation): whether the kernels
/// whose workgroup memory grows with the context fit the card's (`limits`), and a pool's buffer of
/// `key_bytes` a position its largest. wgpu 24 checks neither. Up to LONG nothing is checked.
pub(super) fn long_check(limits: &wgpu::Limits, ctx: usize, budget: usize, slots: Option<usize>, key_bytes: usize) -> io::Result<()> {
    if ctx <= LONG {
        return Ok(());
    }
    let room = limits.max_compute_workgroup_storage_size as u64;
    let over = |n: usize| growing(n, budget, slots).into_iter().find(|&(_, bytes)| bytes > room);
    if let Some((name, bytes)) = over(ctx) {
        let most = largest(LONG, ctx, |n| over(n).is_none());
        return Err(io::Error::other(format!("a context of {ctx} positions: {name} takes {bytes} bytes of workgroup memory, and the card gives {room}: at most {most} positions")));
    }
    if let Some(slots) = slots {
        let biggest = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64);
        let buffer = |n: usize| (pool_slots(n, slots) * 4 * key_bytes) as u64;
        if buffer(ctx) > biggest {
            let most = largest(LONG, ctx, |n| buffer(n) <= biggest);
            return Err(io::Error::other(format!("KEYHOLE_KVRAM: a context of {ctx} positions: a layer's pool of keys (or values) takes {:.2} GB, and the card binds {:.2} GB at most: at most {most} positions (KEYHOLE_KV16=1 halves it)", buffer(ctx) as f64 / 1e9, biggest as f64 / 1e9)));
        }
    }
    Ok(())
}

/// The switch's kernels (qwen4_kernels/kvram.rs), and the attention's own kernels that the cache's
/// stand for (`through`).
pub(super) struct Kernels {
    resolve: usize,
    gather: usize,
    clear: usize,
    stage: usize,
    unstage: usize,
    prep: usize,
    own: [usize; 4],     // the attention's own: attend_scores, attend, attend_class, attend_group
    through: [usize; 4], // the same, reading through the table
}

impl Kernels {
    /// The kernels for a cache of `slots` in a context of `ctx`, made by `make` from the sources of
    /// the attention's own (`sources`: prep, attend_scores, attend, attend_class, attend_group, in the
    /// keys' width, with their constants), whose kernels are `own`; `block_vec4s` is a block's keys
    /// in vec4s, and its values'.
    pub(super) fn make(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, sources: [(String, Vec<(&'static str, f64)>); 5], own: [usize; 4], budget: usize, ctx: usize, slots: usize, block_vec4s: usize) -> Kernels {
        let f = |v: usize| v as f64;
        let vec = || vec![("VEC", f(block_vec4s))];
        let [prep, scores, attend, class, group] = sources;
        Kernels {
            resolve: make("kv cache", (resolve_source(ctx, slots), vec![("BUDGET", f(budget)), ("SLOTS", f(slots)), ("WORDS", f(words(ctx)))])),
            gather: make("kv cache", (k::gather(), vec![("VEC", f(block_vec4s)), ("GROUPS", k::GATHER_GROUPS as f64)])),
            clear: make("kv cache", (k::clear(), vec![("SLOTS", f(slots)), ("BLOCKS", f(ctx.div_ceil(4)))])),
            stage: make("kv cache", (k::stage(), vec())),
            unstage: make("kv cache", (k::unstage(), vec())),
            prep: make("attention", (k::kvram_prep(prep.0), prep.1)),
            own,
            // A part of a longer run attends by `attend_group` alone (`KvRam::jobs`), on its rows from `pp.shift` on.
            through: [(scores, false), (attend, false), (class, false), (group, true)].map(|((source, constants), shift)| make("attention", (k::kvram_attend(source, shift), constants))),
        }
    }
}

/// A sparse-attention layer's cache: the table of its blocks' places, each slot's block and stamp,
/// the state `resolve` keeps (qwen4_kernels/kvram.rs), the list of blocks it moved, its queue of the
/// slots to give, the pool in RAM of the blocks the cache does not hold and its stack of free slots; and once its layer's jobs are
/// made, the shared buffers in VRAM whose first rows are its slots, and the bind groups that go back
/// within the cache's rows (`clear`, `stage`, `unstage`).
struct Cache {
    table: Buffer,
    owner: Buffer,
    stamp: Buffer,
    state: Buffer,
    list: Buffer,
    pool: [Buffer; 2],
    free: Buffer,
    queue: Buffer,
    back: Option<[BindGroup; 3]>,
}

/// Where a sparse layer's attention is in its `rest` (open.rs puts it there): its sparse layer;
/// the attention's own `prep`, before the indexer; its own jobs after the indexer (`today` of
/// them from `attend` on); then the cache's (`cache` of them): `resolve`, `gather`, the cache's
/// `prep`, and the attention's own jobs through the table.
#[derive(Clone, Copy)]
pub(super) struct At {
    pub(super) a: usize,
    pub(super) prep: usize,
    pub(super) attend: usize,
    pub(super) today: usize,
    pub(super) cache: usize,
}

/// The switch's state (module documentation).
pub(super) struct KvRam {
    kernels: Kernels,
    slots: usize,
    pool_slots: usize,
    /// Positions a part of a run's attention takes at most: the blocks they read always fit the
    /// cache (each reads the indexer's budget and its own block).
    pub(super) part: usize,
    caches: Vec<Cache>,                             // [sparse layer]
    of: Vec<Option<At>>,                            // [layer]
    subs: [Vec<Buffer>; 2],                         // [who][part]: each part's `Pos`
    parts: [Vec<Vec<Vec<Job>>>; 2],                 // [who][sparse layer][part]: `resolve`, `gather`, `prep`, `attend_group` on that part's `Pos`
    written: [std::sync::Mutex<(usize, usize)>; 2], // [who]: the run (first position, positions) the parts' `Pos` hold
    forget: Buffer,                                 // `clear`'s and `unstage`'s uniform
    pool: u64,                                      // the pools' bytes
    key_bytes: usize,                               // a position's keys of a layer, and its values'
    blocks: usize,                                  // the context's blocks of four
    /// Whether the cache is in use: a run has passed its rows since the context last went back
    /// within them (`spill`, `back`). What a run's commands are made of depends on it (`Ahead`).
    pub(super) past: bool,
    spills: usize,
}

impl KvRam {
    /// The caches of `sparse` layers of a context of `ctx` positions (`key_bytes` a position's keys
    /// of a layer), with `kernels`, for runs of up to `most` positions and the indexer's `budget`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(gpu: &Gpu, kernels: Kernels, layers: usize, sparse: usize, ctx: usize, slots: usize, key_bytes: usize, budget: usize, most: usize) -> KvRam {
        // A position reads the budget's blocks and its own (or, dense, its own and every one before:
        // as many at most); a part of one position at least, of as many as always fit.
        assert!(slots >= budget + 2, "KEYHOLE_KVRAM_SLOTS {slots}: a cache holds fewer blocks than one position reads ({})", budget + 2);
        assert!(slots < 65_536, "KEYHOLE_KVRAM_SLOTS {slots}: `resolve` counts a cache's slots in 16 bits");
        let part = ((slots - 2) / (budget + 1)).max(1);
        let (blocks, pool_slots) = (ctx.div_ceil(4), pool_slots(ctx, slots));
        let caches: Vec<Cache> = (0..sparse)
            .map(|_| Cache {
                table: gpu.weights(&vec![0xff; blocks * 4]),
                owner: gpu.weights(&vec![0xff; slots * 4]),
                stamp: gpu.storage(slots as u64 * 4),
                state: gpu.storage(64),
                list: gpu.storage(slots as u64 * 16),
                pool: [0, 1].map(|_| gpu.host_storage((pool_slots * 4 * key_bytes) as u64, false).0),
                free: gpu.storage(pool_slots as u64 * 4),
                queue: gpu.storage(slots as u64 * 4),
                back: None,
            })
            .collect();
        let pool = (2 * sparse * pool_slots * 4 * key_bytes) as u64;
        let uniform = || gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let subs = [0, 1].map(|_| (0..most.div_ceil(part)).map(|_| uniform()).collect());
        println!("  KEYHOLE_KVRAM: in VRAM a cache of {slots} blocks of 4 positions a layer, {:.0} MB in all, in use once the context passes {} positions; in RAM the blocks it does not hold, {:.2} GB; a run's attention there in parts of {part} positions", (2 * sparse * slots * 4 * key_bytes) as f64 / 1e6, 4 * slots, pool as f64 / 1e9);
        KvRam { kernels, slots, pool_slots, part, caches, of: vec![None; layers], subs, parts: [vec![], vec![]], written: Default::default(), forget: uniform(), pool, key_bytes, blocks, past: false, spills: 0 }
    }

    /// Positions a layer's keys take in VRAM from the first on at most: the cache's rows.
    pub(super) fn cap(&self) -> usize {
        4 * self.slots
    }

    /// Each sparse layer's table (park.rs reads them for `parts`' `used`).
    pub(super) fn tables(&self) -> Vec<&Buffer> {
        self.caches.iter().map(|c| &c.table).collect()
    }

    /// What a context past the cache's rows parks of the cache beside the shared buffers' rows, whose slots hold its
    /// blocks (park.rs): of each sparse layer its table, owner, stamp, state, list, stack of free slots and queue,
    /// whole, and of its two pools the first `used` slots, below which every block of the context there lies.
    pub(super) fn parts(&self, used: usize) -> Vec<(&Buffer, u64, u64)> {
        let block = (4 * self.key_bytes) as u64;
        self.caches
            .iter()
            .flat_map(|c| [&c.table, &c.owner, &c.stamp, &c.state, &c.list, &c.free, &c.queue].into_iter().map(|b| (b, 0, b.size())).chain(c.pool.iter().map(move |p| (p, 0, used as u64 * block))))
            .filter(|&(_, _, bytes)| bytes > 0)
            .collect()
    }

    /// The cache in use again for a context taken back past its rows (park.rs), whose parts give its every buffer
    /// as they were: `spill` would give them as a context that has just passed the rows has them.
    pub(super) fn taken_back_past(&mut self) {
        self.past = true;
    }

    /// The cache's jobs for layer `l`'s `rest` at `at` (where open.rs puts them, after the
    /// attention's own): `resolve`, `gather`, the cache's `prep` (from the attention's own `prep`),
    /// and each of the attention's own jobs (`attention`) through the table, or as it is where it
    /// reads no key (`attend_join`, a fetch). `job` and `bound` are open.rs's, which keep each bind
    /// group's buffers, so that a pair's second piece and a half-run bind theirs as they bind the
    /// layer's. And the parts of a longer run, a pair's second piece's too (`rest`): `resolve`,
    /// `gather`, `prep` and `attend_group` on each part's `Pos`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn jobs(&mut self, gpu: &Gpu, pipes: &[ComputePipeline], job: &dyn Fn(usize, &[&Buffer], [u32; 3], Per) -> Job, bound: &dyn Fn(&BindGroup) -> Vec<Buffer>, l: usize, at: At, params: &Buffer, chosen: &Buffer, keys: [&Buffer; 2], prep: &Job, attention: &[Job]) -> Vec<Job> {
        self.of[l] = Some(at);
        let k = &self.kernels;
        let c = &mut self.caches[at.a];
        c.back = Some([
            gpu.bind(&pipes[k.clear], &[&self.forget, &c.table, &c.owner, &c.stamp, &c.state, &c.free]),
            gpu.bind(&pipes[k.stage], &[&c.table, &c.owner, &c.state, &c.free, &c.pool[0], &c.pool[1], keys[0], keys[1]]),
            gpu.bind(&pipes[k.unstage], &[&c.table, &c.owner, &c.stamp, &c.state, &c.free, &c.pool[0], &c.pool[1], keys[0], keys[1]]),
        ]);
        let c = &self.caches[at.a];
        // `j`'s buffers, `params` as `pos`, then `more`.
        let with = |j: &Job, pos: &Buffer, more: &[&Buffer]| -> Vec<Buffer> { bound(&j.bind).into_iter().map(|b| if b == *params { pos.clone() } else { b }).chain(more.iter().map(|&b| b.clone())).collect() };
        let resolve = |pos: &Buffer| -> Vec<Buffer> { [pos, chosen, &c.table, &c.owner, &c.stamp, &c.state, &c.list, &c.free, &c.queue].map(|b| b.clone()).to_vec() };
        let gather = job(k.gather, &[&c.state, &c.list, &c.pool[0], &c.pool[1], keys[0], keys[1]], [k::GATHER_GROUPS, 1, 1], Per::None);
        let again = |j: &Job| Job { kernel: j.kernel, bind: j.bind.clone(), grid: j.grid, per: j.per, bytes: j.bytes, batch: None, alt: None };
        let mut jobs = vec![
            job(k.resolve, &resolve(params).iter().collect::<Vec<&Buffer>>(), [1, 1, 1], Per::None),
            again(&gather),
            job(k.prep, &with(prep, params, &[&c.table]).iter().collect::<Vec<&Buffer>>(), prep.grid, prep.per),
        ];
        for j in attention {
            jobs.push(match k.own.iter().position(|&own| own == j.kernel) {
                Some(i) => job(k.through[i], &with(j, params, &[&c.table]).iter().collect::<Vec<&Buffer>>(), j.grid, j.per),
                None => again(j),
            });
        }
        let group = attention.iter().find(|j| j.kernel == k.own[3]).expect("KEYHOLE_KVRAM attends a run's parts by attend_group: not with KEYHOLE_GROUP=0");
        for who in 0..2 {
            let parts: Vec<Vec<Job>> = (self.subs[who].iter())
                .map(|sub| {
                    let on = |kernel: usize, buffers: Vec<Buffer>, grid: [u32; 3], per: Per| Job { kernel, bind: gpu.bind(&pipes[kernel], &buffers.iter().collect::<Vec<&Buffer>>()), grid, per, bytes: 0, batch: None, alt: None };
                    vec![on(k.resolve, resolve(sub), [1, 1, 1], Per::None), again(&gather), on(k.prep, with(prep, sub, &[&c.table]), prep.grid, prep.per), on(k.through[3], with(group, sub, &[&c.table]), group.grid, Per::Y)]
                })
                .collect();
            self.parts[who].push(parts);
        }
        jobs
    }

    /// The parts' `Pos` for a run of `count` positions from `pos` on (`who`: a pair's second
    /// piece's, 1, or not, 0), written where they hold another run's.
    fn write_parts(&self, gpu: &Gpu, who: usize, pos: usize, count: usize) {
        let mut written = self.written[who].lock().expect("the parts' `Pos`");
        if std::mem::replace(&mut *written, (pos, count)) == (pos, count) {
            return;
        }
        for (i, first) in (0..count).step_by(self.part).enumerate() {
            gpu.queue.write_buffer(&self.subs[who][i], 0, &k::run(pos, self.part.min(count - first), first, 0));
        }
    }

    /// The cache comes into use before a run that passes its rows (module documentation): each
    /// block of the `filed` positions so far, at its own row, is given the slot there; the other
    /// slots and every slot of the pool are free. Nothing is copied.
    fn spill(&mut self, gpu: &Gpu, filed: usize) {
        let blocks = filed.div_ceil(4);
        assert!(blocks <= self.slots, "KEYHOLE_KVRAM: {filed} positions filed outside the cache's rows");
        let words = |n: usize, held: usize| -> Vec<u8> { (0..n).flat_map(|b| if b < held { b as u32 } else { NONE }.to_le_bytes()).collect() };
        let (table, owner) = (words(self.blocks, blocks), words(self.slots, blocks));
        let free: Vec<u8> = (0..self.pool_slots).rev().flat_map(|s| (s as u32).to_le_bytes()).collect(); // the stack's top the lowest
        let state: Vec<u8> = [0u32, blocks as u32, 0].iter().flat_map(|w| w.to_le_bytes()).collect(); // the clock, the slots given so far, the list's length
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for c in &self.caches {
            enc.clear_buffer(&c.stamp, 0, None);
            gpu.queue.write_buffer(&c.table, 0, &table);
            gpu.queue.write_buffer(&c.owner, 0, &owner);
            gpu.queue.write_buffer(&c.free, 0, &free);
            gpu.queue.write_buffer(&c.state, 0, &state);
            gpu.queue.write_buffer(&c.state, 32, &(self.pool_slots as u32).to_le_bytes());
            gpu.queue.write_buffer(&c.state, 40, &[0u8; 12]); // no queue of slots to give: the first run makes it
        }
        gpu.submit([enc.finish()]);
        (self.past, self.spills) = (true, self.spills + 1);
    }

    /// The context goes back to position `pos` while the cache is in use (module documentation):
    /// the blocks from the first one not wholly before `pos` on are forgotten (`clear`); and where
    /// `pos` is within the cache's rows, every block before it goes to the pool (`stage`) and from
    /// there to its own row (`unstage`), and the attention's own kernels return.
    fn back(&mut self, gpu: &Gpu, pipes: &[ComputePipeline], pos: usize) {
        let (from, within) = (pos.div_ceil(4), pos <= self.cap());
        gpu.queue.write_buffer(&self.forget, 0, &k::run(from, 0, 0, 0));
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for c in &self.caches {
                let [clear, stage, unstage] = c.back.as_ref().expect("a cache's bind groups, from its layer's jobs");
                pass.set_pipeline(&pipes[self.kernels.clear]);
                pass.set_bind_group(0, clear, &[]);
                pass.dispatch_workgroups(self.slots.max(self.blocks).div_ceil(256) as u32, 1, 1);
                if within && from > 0 {
                    pass.set_pipeline(&pipes[self.kernels.stage]);
                    pass.set_bind_group(0, stage, &[]);
                    pass.dispatch_workgroups(self.slots as u32, 1, 1);
                    pass.set_pipeline(&pipes[self.kernels.unstage]);
                    pass.set_bind_group(0, unstage, &[]);
                    pass.dispatch_workgroups(from as u32, 1, 1);
                }
            }
        }
        gpu.submit([enc.finish()]);
        self.past = !within;
    }
}

/// Dispatches layer `l`'s `rest` (or a list made from it, as a pair's second piece's or a half-run's
/// are: the same jobs in the same places) for a run of `count` positions from `pos` on (`who`: a
/// pair's second piece's, 1, or not, 0). With KEYHOLE_KVRAM, in a sparse layer: until the cache is in
/// use, the attention's own jobs; once it is, the cache's in their place, a run longer than a part
/// in parts, each with its own `Pos`. A run in parts writes those `Pos` (`write_parts`): its
/// position must be known as its commands are made, so runs made ahead and half-runs are never
/// longer than a part (`Qwen4::ahead_for`, `step_inner`).
#[allow(clippy::too_many_arguments)]
pub(super) fn rest(kv: Option<&KvRam>, gpu: &Gpu, pass: &mut impl super::encode::Runs, pipes: &[ComputePipeline], l: usize, (who, pos): (usize, usize), rest: &[Job], count: usize) {
    let Some((kv, at)) = kv.and_then(|kv| kv.of[l].map(|at| (kv, at))) else {
        return pass.run(pipes, rest, count);
    };
    let (cache, after) = (at.attend + at.today, at.attend + at.today + at.cache);
    if !kv.past {
        pass.run(pipes, &rest[..cache], count);
        return pass.run(pipes, &rest[after..], count);
    }
    pass.run(pipes, &rest[..at.prep], count);
    pass.run(pipes, &rest[at.prep + 1..at.attend], count);
    if count <= kv.part {
        pass.run(pipes, &rest[cache..after], count);
    } else {
        kv.write_parts(gpu, who, pos, count);
        for (i, first) in (0..count).step_by(kv.part).enumerate() {
            pass.run(pipes, &kv.parts[who][at.a][i], kv.part.min(count - first));
        }
    }
    pass.run(pipes, &rest[after..], count);
}

/// The jobs `rest` dispatches for that run, in their order, each with the positions it runs for: to run them one by one
/// under the clock (jobs.rs).
#[allow(clippy::too_many_arguments)]
pub(super) fn listed<'a>(kv: Option<&'a KvRam>, gpu: &Gpu, l: usize, (who, pos): (usize, usize), rest: &'a [Job], count: usize) -> Vec<(&'a Job, usize)> {
    let whole = |jobs: &'a [Job]| jobs.iter().map(move |j| (j, count));
    let Some((kv, at)) = kv.and_then(|kv| kv.of[l].map(|at| (kv, at))) else {
        return whole(rest).collect();
    };
    let (cache, after) = (at.attend + at.today, at.attend + at.today + at.cache);
    if !kv.past {
        return whole(&rest[..cache]).chain(whole(&rest[after..])).collect();
    }
    let mut jobs: Vec<(&Job, usize)> = whole(&rest[..at.prep]).chain(whole(&rest[at.prep + 1..at.attend])).collect();
    if count <= kv.part {
        jobs.extend(whole(&rest[cache..after]));
    } else {
        kv.write_parts(gpu, who, pos, count);
        for (i, first) in (0..count).step_by(kv.part).enumerate() {
            jobs.extend(kv.parts[who][at.a][i].iter().map(|j| (j, kv.part.min(count - first))));
        }
    }
    jobs.extend(whole(&rest[after..]));
    jobs
}

impl Qwen4 {
    /// Positions of keys a run's first `positions` put in a layer's shared buffers, from the first
    /// on (`make_room`, `has_room`, `leaving`): as many, up to the context; with KEYHOLE_KVRAM whole
    /// blocks of four, up to the cache's rows.
    pub(super) fn key_room(&self, positions: usize) -> usize {
        match &self.kvram {
            Some(kv) => positions.next_multiple_of(4).min(kv.cap()),
            None => positions.min(self.ctx),
        }
    }

    /// With KEYHOLE_KVRAM, before a run that reaches `positions` (`make_room`): the first that
    /// passes the cache's rows puts the cache in use (`KvRam::spill`).
    pub(super) fn kvram_spill(&mut self, positions: usize) {
        let filed = self.pos;
        if let Some(kv) = self.kvram.as_mut().filter(|kv| !kv.past && positions > kv.cap()) {
            kv.spill(&self.gpu, filed);
            if std::env::var_os("KEYHOLE_TIMES").is_some() {
                println!("  KEYHOLE_KVRAM: the cache in use from position {filed} on");
            }
        }
    }

    /// With KEYHOLE_KVRAM, the context goes back to position `pos` (0: it starts again): while the
    /// cache is in use, `KvRam::back`.
    pub(super) fn kvram_back(&mut self, pos: usize) {
        if let Some(kv) = self.kvram.as_mut().filter(|kv| kv.past) {
            kv.back(&self.gpu, &self.pipes, pos);
        }
    }

    /// With KEYHOLE_KVRAM, what the caches did since the load: a line for the end of a run.
    pub fn kvram_report(&self) -> Option<String> {
        let kv = self.kvram.as_ref()?;
        let staging = self.gpu.staging(64 * kv.caches.len() as u64);
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for (a, c) in kv.caches.iter().enumerate() {
            enc.copy_buffer_to_buffer(&c.state, 0, &staging, 64 * a as u64, 64);
        }
        self.gpu.submit([enc.finish()]);
        let mut sums = [0u64; 16];
        self.gpu.read(&[&staging], |_, back| {
            for (i, w) in back.chunks_exact(4).enumerate() {
                sums[i % 16] += u32::from_le_bytes(w.try_into().unwrap()) as u64;
            }
        });
        let [faults, found, read, new, runs, _, written] = [sums[3], sums[4], sums[5], sums[6], sums[7], sums[8], sums[9]];
        let per = |n: u64| n as f64 / runs.max(1) as f64;
        let kb = |n: u64| per(n) * 2.0 * kv.key_bytes as f64 * 4.0 / 1e3;
        Some(format!(
            "  KEYHOLE_KVRAM since the load: the cache put in use {} times, now {}; a layer a run in use ({} runs of {} layers): blocks found in the cache {:.1}, read from RAM {:.2} ({:.1} KB of keys and values), written to RAM {:.2} ({:.1} KB), new {:.2}; {faults} faults; the pools {:.2} GB",
            kv.spills,
            if kv.past { "in use" } else { "not" },
            runs / kv.caches.len() as u64,
            kv.caches.len(),
            per(found),
            per(read),
            kb(read),
            per(written),
            kb(written),
            per(new),
            kv.pool as f64 / 1e9
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{asked_by, growing, k, largest, long_check, resolve_source, workgroup_bytes, words, LONG, SLOTS};

    /// A card as AMD's give it to wgpu on Vulkan (64 KB of workgroup memory, 4 GB a buffer), or as
    /// NVIDIA's (48 KB).
    fn card(workgroup: u32) -> wgpu::Limits {
        wgpu::Limits { max_compute_workgroup_storage_size: workgroup, max_buffer_size: u32::MAX as u64, max_storage_buffer_binding_size: u32::MAX, ..wgpu::Limits::default() }
    }

    /// The switch is on past 262,144 positions unless 0, and as before up to there.
    #[test]
    fn the_cache_is_on_past_long_contexts_unless_turned_off() {
        assert_eq!(asked_by(None, SLOTS, LONG), None, "up to LONG unset is off, as before");
        assert_eq!(asked_by(Some(""), SLOTS, 200_000), None);
        assert_eq!(asked_by(None, SLOTS, LONG + 4), Some(SLOTS));
        assert_eq!(asked_by(Some(""), SLOTS, 524_288), Some(SLOTS));
        assert_eq!(asked_by(Some("0"), SLOTS, 524_288), None, "KEYHOLE_KVRAM=0 turns it off anywhere");
        assert_eq!(asked_by(Some("1"), SLOTS, 100_000), Some(SLOTS), "set, as before");
        assert_eq!(asked_by(Some("1"), SLOTS, 4 * SLOTS), None, "a context its rows hold never uses it");
        assert_eq!(asked_by(Some("1"), 4, 64), Some(4));
    }

    #[test]
    fn largest_finds_the_last_step_that_fits() {
        assert_eq!(largest(0, 1 << 20, |n| n <= 917_504), 917_504);
        assert_eq!(largest(0, 1 << 20, |n| n <= 917_000), 916_480);
        assert_eq!(largest(LONG, 1 << 20, |_| true), 1 << 20);
        assert_eq!(largest(LONG, 1 << 20, |n| n <= LONG), LONG);
    }

    /// The workgroup memory naga lays out: the indexer's choice the same at every context and under
    /// the 32 KB the RX 9070 XT gives; `resolve` under it up to 524,288 and a bit a block past it.
    /// Past what a card gives, the load says so with the largest context that fits, where wgpu 24
    /// would hand the driver the kernel.
    #[test]
    fn what_grows_with_the_context_is_checked_against_the_card() {
        let budget = 512;
        let bytes = |ctx: usize| growing(ctx, budget, Some(SLOTS));
        let [(_, select), _] = bytes(4096)[..] else { panic!() };
        for ctx in [4096, 131_072, LONG, LONG + 4, 524_288, 1_048_576, 2_097_152] {
            let [(_, s), (_, r)] = bytes(ctx)[..] else { panic!() };
            println!("workgroup bytes at {ctx}: the indexer's choice {s}, resolve {r}");
            if ctx <= 524_288 {
                assert_eq!(s, select, "the indexer's choice at {ctx}: the same up to 524,288");
                assert!(s < 32_768 && r < 32_768, "at {ctx}: the indexer's choice {s} bytes, resolve {r}");
            }
        }
        let [_, (_, resolve_a)] = bytes(524_288)[..] else { panic!() };
        let [_, (_, resolve_b)] = bytes(1_048_576)[..] else { panic!() };
        assert_eq!(resolve_b - resolve_a, (524_288 / 4 / 8) as u64, "resolve past 524,288: a bit a block of the context");
        assert!(long_check(&card(32_768), 524_288, budget, Some(SLOTS), 1024).is_ok(), "524,288 fits 32 KB");
        let e = long_check(&card(32_768), 1_048_576, budget, Some(SLOTS), 1024).expect_err("does not fit").to_string();
        let most: usize = e.rsplit("at most ").next().and_then(|t| t.split(' ').next()).and_then(|n| n.parse().ok()).unwrap_or_else(|| panic!("{e}"));
        assert!(e.contains("the indexer's choice") && most > 524_288 && most < 1_048_576, "{e}");
        assert!(long_check(&card(32_768), most, budget, Some(SLOTS), 1024).is_ok(), "{most} fits");
        assert!(long_check(&card(32_768), most + 1024, budget, Some(SLOTS), 1024).is_err(), "{} does not", most + 1024);
        assert!(long_check(&card(65_536), 1_048_576, budget, Some(SLOTS), 1024).is_ok());
        let e = long_check(&card(16_384), 524_288, budget, None, 1024).expect_err("16 KB").to_string();
        assert!(e.contains("the indexer's choice") && e.contains("at most 262144"), "{e}");
        assert!(long_check(&card(16_384), LONG, budget, Some(SLOTS), 1024).is_ok(), "up to LONG nothing is checked");
        // A pool's buffer of 32-bit keys at 1,048,576 against a card that binds 1 GB at most.
        let small = wgpu::Limits { max_storage_buffer_binding_size: 1 << 30, ..card(1 << 20) };
        let e = long_check(&small, 1_048_576, budget, Some(SLOTS), 2048).expect_err("1.98 GB a pool").to_string();
        assert!(e.contains("pool") && e.contains("at most 606208 positions"), "{e}");
        assert!(long_check(&small, 1_048_576, budget, None, 2048).is_ok(), "without the switch no pool");
    }

    /// The indexer's choice sizes no array by an override now, and naga, which panicked at 524,288 on
    /// its bitmap and on `resolve`'s, takes both at every length tried; up to 262,144 `resolve` is as
    /// it was (no GPU: the same `process_overrides` wgpu 24 calls when it makes the pipeline).
    #[test]
    fn past_long_contexts_the_bitmaps_are_sized_where_naga_panicked() {
        assert_eq!(resolve_source(LONG, SLOTS), k::resolve(SLOTS));
        let constants = |ctx: usize| ([("BUDGET", 512.0), ("ROW", k::score_row(ctx) as f64)], [("BUDGET", 512.0), ("SLOTS", SLOTS as f64), ("WORDS", words(ctx) as f64)]);
        let quiet = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let (_, resolve) = constants(524_288);
        let old = std::panic::catch_unwind(|| workgroup_bytes(&k::resolve(SLOTS), &resolve)).is_err();
        std::panic::set_hook(quiet);
        assert!(old, "resolve as it was panics naga at 524,288 positions");
        for ctx in [4096, LONG, LONG + 4, 393_216, 524_160, 524_164, 524_288, 524_292, 786_432, 1_048_576, 2_097_152] {
            let (select, resolve) = constants(ctx);
            assert!(workgroup_bytes(&k::idx_select_rows(k::score_row(ctx)), &select).is_ok(), "the indexer's choice at {ctx}");
            assert!(workgroup_bytes(&resolve_source(ctx, SLOTS), &resolve).is_ok(), "resolve at {ctx}");
        }
    }
}
