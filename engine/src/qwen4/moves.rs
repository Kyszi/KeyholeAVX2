//! The moves: experts that trade places between RAM and VRAM as the tokens use them.

use super::*;

/// A call of `trade` settled but for its packing and its GPU commands (`Qwen4::trade_plan`):
/// where the matrices of the ones that come are in RAM, three each, as (address, bytes), and
/// each one's place in `moved_host`; and the copies in order, each (layer, slot, place).
///
/// `pack`'s safety: the sources stay as they are until it returns. RAM let go of the experts
/// they hold, and fills such slots first, but nothing fills a slot before `send_back`, which
/// comes after `trade_apply`, and so after the packing; every place is its own.
pub(super) struct TradePlan {
    sources: Vec<(usize, usize)>,
    places: Vec<usize>,
    copies: Vec<(usize, u32, usize)>,
    counts: bool, // moves were made (not `still`): the call counts as the CPU's time
    took: f64,    // seconds of the plan
    matrix: usize,
    head: usize,
    body: usize,
    kinds: Vec<[crate::kquants::Kq; 3]>, // of K-quants, each one's packings (`pack_from`); empty otherwise
    cols: usize,
    ff: usize,
    /// Moves that arrive late (`Late`): each one that comes, with the slot it comes into once it
    /// arrives; empty where each is VRAM's at once.
    arrive: Vec<(u32, u32)>,
    /// A read that failed after the moves of a position before had changed the tables (`trade_plan`
    /// with `each`): the plan holds the moves made until then, which the caller carries out as any
    /// plan, and then returns this.
    pub(super) failed: Option<io::Error>,
}

/// Whether a step's moves may arrive late (`Late`): KEYHOLE_LATE=0 in the environment makes
/// each one VRAM's for the next run of the model, as before.
fn late_wanted() -> bool {
    static LATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LATE.get_or_init(|| std::env::var_os("KEYHOLE_LATE").map_or(true, |v| v != "0"))
}

/// How a written token's moves choose (`trade_plan`, tiers::trades), settled at the load (`Rule::of`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Rule {
    pub(super) half: u32, // the tokens in which a use fades to half (tiers::Recent)
    lead: f32,            // an expert comes if it has this many uses more, lately, than the one it replaces
    most: usize,          // most experts a position moves where the moves arrive late (`Late`)
    per: usize,           // and of a layer
    /// The layers whose experts share a buffer (`Qwen4::home`) trade with each other: a buffer's slots are of
    /// one size, and an expert of any of its layers fits each. Otherwise a layer trades by itself, and keeps
    /// for good the number of experts in VRAM the load gave it (but for the keys', which take a buffer's least
    /// used and give back its most used of either layer: `make_room`, `come_back`).
    across: bool,
    /// The positions a pass took back count and move as those that stay do, but for the clock, which counts the
    /// written tokens: the CPU computes their experts all the same, and the next pass runs the same places of the
    /// text again.
    pub(super) back: bool,
}

impl Rule {
    /// The rule until 2026-12-22, and still where the moves do not arrive late: they are waited for there, and
    /// some of their experts read from the drive.
    const OWN: Rule = Rule { half: tiers::HALF, lead: tiers::LEAD, most: LATE_MOVES, per: 1, across: false, back: false };
    /// Where the moves arrive late: `OWN`, but that the layers of a buffer trade with each other. Replayed on eight
    /// recorded replies it left the CPU 0 to 13% fewer experts with no more moves; on a ninth, of 700 tokens, 1.6% more.
    const SHARED: Rule = Rule { across: true, ..Rule::OWN };
    /// KEYHOLE_TRADES=back. A longer memory and a larger lead move an expert only for a use that lasts: a move
    /// costs a pass some 0.09 ms of its own (planned on the main thread, packed over the pool beside the output and
    /// the next drafts, copied over the card's link both ways), and with the wider choice of who comes and who leaves
    /// a third to a half fewer of them keep about as much in VRAM. Faster where VRAM holds few experts (4,554 of
    /// Qwen4-35B-A3B's 10,240: 1.6 and 2.9%), not where it holds many (5,511: 0.2 and 1.5% slower): off unless asked for.
    const BACK: Rule = Rule { half: 64, lead: 4.0, most: 16, per: 2, across: true, back: true };

    /// The rule of a load whose moves arrive late, or do not; KEYHOLE_TRADES=own in the environment: `OWN` for both.
    pub(super) fn of(late: bool) -> Rule {
        match std::env::var("KEYHOLE_TRADES").as_deref() {
            _ if !late => Rule::OWN,
            Ok("own") => Rule::OWN,
            Ok("back") => Rule::BACK,
            _ => Rule::SHARED,
        }
    }
}

/// A call of `trade` whose experts arrive late: each one that comes with the slot it comes
/// into, the runs of the model begun when its job was given (`Late::runs`), the job's number,
/// and whether the CPU packed it straight into VRAM (`Copier::at`). `batch`: a prompt's
/// (`move_up_late`), which arrives at the next piece or run of the model, whichever is first.
struct Coming {
    ups: Vec<(u32, u32)>,
    at: u64,
    job: u64,
    into_vram: bool,
    batch: bool,
    settles: u64, // a prompt's: the settles after which the GPU is done with its layer (`Job::settles`)
}

/// The moves that arrive late (qwen4.rs, "The moves that arrive late"). A call of `trade` settles
/// which experts trade places, and the one that leaves VRAM leaves at once, as before: the CPU
/// computes it from then on, from the copy the GPU makes of it into `back`. The one that comes
/// stays RAM's, pinned there, and the CPU computes it from there as before, while a thread of
/// its own (`Mover`) packs it and the copy engine copies it into the slot the other left, which
/// no run reads. It becomes VRAM's at the start of the second run of the model after the run
/// whose picks moved it (`arrive`), one run later than before: a fixed point, whatever the
/// copies took, so that which experts VRAM holds at each token follows from the tokens alone;
/// a run waits there for a copy that is late. Before, a pass waited for the packing and the
/// copies of its moves every time (the packer, the copy engine, the moves in a pass of one
/// position: some 0.3 to 0.5 ms a pass at 2 moves a step, about a millisecond at 8). Before
/// anything else that reads or changes which slot an expert is in, every such move is made
/// VRAM's (`copied`). Only where RAM has room for every expert VRAM lacks and for the ones that
/// leave while the others still hold their places (`late_on`): there RAM gives up nothing for
/// them, and holds what it held before.
#[derive(Default)]
pub(super) struct Late {
    coming: Vec<Coming>,
    runs: u64, // runs of the model begun (`arrive`)
    jobs: u64, // jobs given to the mover
    mover: Option<Mover>,
    /// The runs whose layers are done (`Qwen4::layered`), and the last job to be done at once,
    /// whatever the runs (`settle_late`): what the mover waits for before it packs a job.
    layered: std::sync::Arc<std::sync::atomic::AtomicU64>,
    hurry: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// A run's layers are under way (`arrive` to `Qwen4::layered`): for KEYHOLE_TIMES, the jobs
    /// the mover packed beside them (`Mover::drop`).
    in_layers: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// A batch's layers settled (`settle`): a prompt's job waits for two more (`move_up_late`).
    settles: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// For KEYHOLE_TIMES (printed when the model goes), seconds of the main thread: planning
    /// (`trade_plan`), giving a job to the mover (`late_send`), settling what arrives
    /// (`settle_late`) and of that the wait for the mover; of the planning, the last moves'
    /// leavers put into RAM (`copy_all`), choosing the pairs and writing the tables; of the
    /// waits, those for a prompt's moves.
    spent: [f64; 8],
}

/// The thread that packs the moves that arrive late into `moved_host` and gives their copies
/// to the copy engine: a job at a time, in the order given, each one's copies waited for before
/// it packs the next, so that `moved_host` holds one job at a time. It packs a job once the
/// layers of the run after its planning are done (`Job::go`), while the GPU computes the output
/// and the head drafts the next pass, over the pool: then the CPU's experts do not run, and
/// neither they nor a run's rows share RAM's bus or the pool with the packing. Packed at once
/// on this thread alone, a first version, they did: a pass of one position waited 0.32 ms for
/// its rows for 0.14. `done`: the jobs it has finished.
struct Mover {
    jobs: Option<std::sync::mpsc::Sender<Job>>,
    done: std::sync::Arc<std::sync::atomic::AtomicU64>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// For KEYHOLE_TIMES: the jobs packed while a run's layers were under way, and the
    /// microseconds of packing and of copying (from the first chunk packed to the last copy done).
    tally: std::sync::Arc<[std::sync::atomic::AtomicU64; 3]>,
    hurry: std::sync::Arc<std::sync::atomic::AtomicU64>, // `Late::hurry`
}

/// A call of `trade`'s packing and copies, for the mover: the plan, its chunks (`moves_dma`) and
/// the copies out of VRAM already given to the copy engine; its number, and the runs whose
/// layers must be done before it is packed (`Late::layered`, `Qwen4::layered`). A prompt's
/// (`move_up_late`) is packed at once on the mover's thread alone (`alone`), the pool being the
/// CPU's experts', and its chunks go round `moved_host`: at most `ring` of their copies on their
/// way at a time, a chunk's places free again once the copy `ring` chunks before it is done.
struct Job {
    plan: TradePlan,
    chunks: Vec<Chunk>,
    outs: Vec<crate::gpu::Copying>,
    id: u64,
    go: u64,
    settles: u64,
    alone: bool,
    ring: usize,
}

impl Mover {
    fn new(dma: crate::gpu::Dma, late: &Late) -> Mover {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        let (jobs, given) = std::sync::mpsc::channel::<Job>();
        let done = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let tally: std::sync::Arc<[std::sync::atomic::AtomicU64; 3]> = std::sync::Arc::new(Default::default());
        let (finished, counts, layered, hurry, in_layers) = (done.clone(), tally.clone(), late.layered.clone(), late.hurry.clone(), late.in_layers.clone());
        let (hurried, settles) = (hurry.clone(), late.settles.clone());
        let work = move || {
            for job in given {
                while (layered.load(Acquire) < job.go || settles.load(Acquire) < job.settles) && hurry.load(Acquire) < job.id {
                    std::thread::park_timeout(std::time::Duration::from_millis(1)); // `Qwen4::layered`, `settle` and `settle_late` wake it
                }
                // A job that is waited for (`settle_late`) is packed over the pool: the main thread waits for it.
                let alone = job.alone && hurry.load(Acquire) < job.id;
                let began = std::time::Instant::now();
                counts[0].fetch_add(in_layers.load(Relaxed) as u64, Relaxed);
                let mut copying = std::collections::VecDeque::new();
                for chunk in job.chunks {
                    // Safety: as `moves_dma` says; the ones that come stay pinned in RAM until
                    // they arrive (`trade_plan`, `move_up_late`), which waits for this job. A
                    // chunk's places in `moved_host` are free once the copy `ring` before it is done.
                    unsafe {
                        if let Some(out) = chunk.out {
                            dma.wait(out);
                        }
                        if !chunk.places.is_empty() {
                            match alone {
                                true => job.plan.pack_into_alone(chunk.moves.clone(), &chunk.places),
                                false => job.plan.pack_into(chunk.moves.clone(), &chunk.places),
                            }
                            continue;
                        }
                        if copying.len() == job.ring {
                            dma.wait(copying.pop_front().expect("a copy on its way"));
                        }
                        match alone {
                            true => job.plan.pack_part_alone(chunk.moves.clone()),
                            false => job.plan.pack_part(chunk.moves.clone()),
                        }
                        copying.push_back(dma.copy(&chunk.regions, None));
                    }
                }
                counts[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
                job.outs.into_iter().chain(copying).for_each(|work| dma.wait(work));
                counts[2].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
                finished.store(job.id, Release);
            }
        };
        let thread = std::thread::Builder::new().name("moves".into()).spawn(work).expect("a thread for the moves");
        Mover { jobs: Some(jobs), done, thread: Some(thread), tally, hurry: hurried }
    }

    fn wake(&self) {
        if let Some(thread) = &self.thread {
            thread.thread().unpark();
        }
    }
}

impl Drop for Late {
    /// With KEYHOLE_TIMES, what the moves cost the main thread, ms a run of the model.
    fn drop(&mut self) {
        if std::env::var_os("KEYHOLE_TIMES").is_some() && self.runs > 0 {
            let [plan, give, settle, wait, back, choose, tables, prompt] = self.spent.map(|s| 1e3 * s / self.runs as f64);
            println!("the moves on the main thread, ms a run of the model: planning {plan:.3} (of it choosing {choose:.3}, the tables {tables:.3}, the last moves' leavers put into RAM {back:.3}), giving the mover its jobs {give:.3}, settling what arrives {settle:.3} (of it waiting for the mover {wait:.3}, {prompt:.3} of that for a prompt's); {} runs", self.runs);
        }
    }
}

impl Drop for Mover {
    /// Waits until the thread has done what it was given: its copies write into buffers that go
    /// with the model. A job whose run will not come (the model's last) is done at once: waiting
    /// for that run kept a program from ending.
    fn drop(&mut self) {
        self.hurry.store(u64::MAX, std::sync::atomic::Ordering::Release);
        self.jobs.take();
        self.wake();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            let [beside, packing, copied] = [0, 1, 2].map(|i| self.tally[i].load(std::sync::atomic::Ordering::Relaxed));
            let jobs = self.done.load(std::sync::atomic::Ordering::Relaxed).max(1);
            println!("the moves that arrive late: {jobs} jobs, {beside} of them packed while a run's layers were under way; {:.3} ms a job packing, {:.3} until its copies were done", packing as f64 / 1e3 / jobs as f64, copied as f64 / 1e3 / jobs as f64);
        }
    }
}

/// Whether a prompt's piece's moves go by the copy engine (`Pieces`): KEYHOLE_READ_MOVES_DMA=0 in the
/// environment writes them through wgpu's queue, as before.
fn pieces_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_READ_MOVES_DMA").map_or(true, |v| v != "0"))
}

/// Whether `Pieces`' thread packs a prompt's piece's moves of K-quant experts itself, so that the main
/// thread only reads them (`move_up`): KEYHOLE_MOVES_PACKER=0 packs them on the main thread over the
/// pool, as before. A moved expert stays in RAM, pinned, until the thread has packed it: it leaves at
/// the second layer's experts after (`pieces_gives`), a point that follows from the calls alone.
fn pack_on_thread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_MOVES_PACKER").map_or(true, |v| v != "0"))
}

/// Experts the copy engine's RAM for a piece's moves holds (`Pieces`): a pair of the 35B's pieces of
/// 1,024 has some 13 moves a piece's layer, and at most four calls' worth wait for their copies at a
/// time; the first pieces of a read move some 45.
const PIECE_ROOM: usize = 48;

/// Moves packed at a time into that RAM, each such chunk's copies given to the engine at once.
const PIECE_CHUNK: usize = 16;

/// The least experts of a chunk that `Pieces`' thread packs over threads started for them (`packers`): fewer, it
/// packs one after another, as it does a pair's few moves a layer in the middle of a read.
const PACK_SPLIT: usize = 4;

/// Threads that pack a chunk of PACK_SPLIT experts or more on `Pieces`' thread, itself among them. One thread packed
/// an expert of UD-IQ4_XS in some 0.23 ms, and a prompt's first piece moves some 30 a layer: the code prompt's 1,354
/// tokens, read as a process's first, had their layers' experts wait 7.7 ms a layer for the packing of the moves
/// before them, of 32 a layer on the GPU's clock. KEYHOLE_MOVES_PACKERS=N: N threads (1: one after another, as before).
fn packers() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("KEYHOLE_MOVES_PACKERS").ok().and_then(|v| v.parse().ok()).filter(|&n| n >= 1).unwrap_or(4))
}

/// A prompt's piece's moves (`move_up`) by the copy engine, beside the queue's work. Through wgpu's
/// queue, each move was a copy in the queue's line, before the experts that use its slot: on the
/// GPU's clock some 2.8 ms of a pair's layer of 40 for the 35B's UD-Q5_K_M experts read in pieces of
/// 1,024 (30 MB a piece's layer). Here the main thread packs each move into RAM of the engine's own
/// (`ring`, PIECE_ROOM places) and gives its copies to a thread, which has the engine copy them once
/// the queue has done all it was given before: a word the queue writes after each run's layer of
/// experts counts that (`mark`). So a slot is written only once every kernel before it in the queue
/// that might read it is done; and the next experts of the layer wait, on the GPU, for the event the
/// thread sets once the copies are done (`Qwen4::pieces_wait`). The bytes in each slot and the
/// tables are the ones the queue's copies wrote, at the same points of the computation. Every move
/// is copied before anything but a piece's layers reads or moves what VRAM holds (`pieces_done`).
pub(super) struct Pieces {
    ring: (wgpu::Buffer, usize, vk::Buffer), // in RAM: the moves packed for VRAM, `stride` bytes a place
    seen: (wgpu::Buffer, usize, vk::Buffer), // in RAM: the last mark the queue wrote
    stride: usize,
    used: Vec<u64>, // [place]: the job that last copies from it
    next: usize,    // the next place to take
    given: u64,     // jobs given to the thread
    waited: u64,    // of them, the ones `pieces_done` waited for
    done: std::sync::Arc<std::sync::atomic::AtomicU64>, // the thread's: the jobs whose copies are done, in order
    marks: u32,     // marks given to the queue (`mark`)
    /// [layer]: the last job that copies into its slots, and its event's place in `events`.
    layer: Vec<Option<(u64, usize)>>,
    /// Each event: its last job, and the mark after which the GPU is past every wait for it (`Qwen4::pieces_wait`).
    events: Vec<(vk::Event, u64, u32)>,
    jobs: Option<std::sync::mpsc::Sender<PieceJob>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub(super) armed: bool, // the piece or pair under way trades (`Qwen4::pieces_arm`)
    /// Its moves packed on the thread (`pack_on_thread`): only a long piece's. On a piece of 300 positions of
    /// UD-Q6_K_XL the GPU then waited for the thread's packing, and the wiki text in such pieces was read at 669.45 and
    /// 671.64 tok/s for 779.85 and 778.08 with them packed by the main thread.
    pub(super) long: bool,
    /// For KEYHOLE_TIMES: the main thread's waits for room in `ring`, and for every job (`pieces_done`),
    /// in seconds; the GPU's waits recorded; and the thread's (`tally`): jobs, moves, and the
    /// microseconds it waited for marks and for the engine.
    spent: [f64; 5], // and the main thread's packing (`move_up_dma`), its waits for the moves' reads (`move_up`) and for the thread's packing (`pieces_gives`)
    waits: u64,
    tally: std::sync::Arc<[std::sync::atomic::AtomicU64; 5]>, // and the thread's packing
    /// Where the thread packs (`pack_on_thread`): the last job it has packed, the moved experts kept in
    /// RAM until then with the job that packs the last of them, and the jobs given before the last
    /// piece's layer's experts began (`pieces_gives`).
    packed: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pending: std::collections::VecDeque<(u64, Vec<u32>)>,
    cut: u64,
}

/// An expert `Pieces`' thread packs into the ring before its job's copies (`pack_on_thread`): its three
/// matrices in the store's RAM (address, bytes, packing), its place in the ring, and the bytes its
/// layout takes of the layer's slot (`own`), whose rest is zero.
struct Packing {
    matrices: [(usize, usize, crate::kquants::Kq); 3],
    at: usize,
    bytes: usize,
    own: usize,
}

/// A chunk of a piece's moves for `Pieces`' thread: the copies, the mark the queue must have written
/// before them, the event to set once they are done, and its number.
struct PieceJob {
    regions: Regions,
    after: u32,
    event: Option<vk::Event>,
    id: u64,
    pack: Vec<Packing>, // packed first, where the thread packs (`pack_on_thread`)
}

impl Pieces {
    /// The engine's RAM for the moves of `layers` layers' experts of `stride` bytes at most, and the
    /// thread that has the engine copy them.
    fn new(gpu: &Gpu, layers: usize, stride: usize, cols: usize, ff: usize) -> Pieces {
        let dma = gpu.dma.clone().expect("the copy engine (`pieces_arm`)");
        let (ring, at, raw) = gpu.host_raw((PIECE_ROOM * stride) as u64, false);
        let (seen, word, seen_raw) = gpu.host_raw(64, true); // memory the CPU caches, as it reads it
        // Safety: the word is mapped and the GPU writes it only once given a mark.
        unsafe { std::ptr::write_volatile(word as *mut u32, 0) };
        let (jobs, given) = std::sync::mpsc::channel::<PieceJob>();
        let done = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let tally: std::sync::Arc<[std::sync::atomic::AtomicU64; 5]> = std::sync::Arc::new(Default::default());
        let packed = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let (finished, counts, device, at_word, packs) = (done.clone(), tally.clone(), gpu.raw(), word as usize, packed.clone());
        let work = move || {
            use std::sync::atomic::Ordering::{Relaxed, Release};
            let packers = packers();
            for job in given {
                let tp = Instant::now();
                let pack_one = |p: &Packing| {
                    // Safety: the matrices are pinned in RAM until `packed` says this job is packed
                    // (`pieces_gives`), and the place is the job's (`place`), its `own` bytes.
                    let matrices = p.matrices.map(|(at, len, kq)| (unsafe { std::slice::from_raw_parts(at as *const u8, len) }, kq));
                    let slot = unsafe { std::slice::from_raw_parts_mut(p.at as *mut u8, p.own) };
                    crate::kquant_kernels::pack_expert(matrices, cols, ff, &mut slot[..p.bytes]);
                    slot[p.bytes..].fill(0);
                };
                match job.pack.len() >= PACK_SPLIT && packers > 1 {
                    // A chunk of many (a read's first pieces move some 30 experts a layer): over threads started for
                    // it, each taking the next expert, this thread among them. The same bytes in the same places.
                    true => {
                        let next = std::sync::atomic::AtomicUsize::new(0);
                        let take = || {
                            while let Some(p) = job.pack.get(next.fetch_add(1, Relaxed)) {
                                pack_one(p);
                            }
                        };
                        std::thread::scope(|scope| {
                            for _ in 1..packers.min(job.pack.len()) {
                                scope.spawn(take);
                            }
                            take();
                        });
                    }
                    false => job.pack.iter().for_each(pack_one),
                }
                if !job.pack.is_empty() {
                    crate::gpu::wrote_host();
                    counts[4].fetch_add(tp.elapsed().as_micros() as u64, Relaxed);
                }
                packs.store(job.id, Release);
                let t0 = Instant::now();
                // Safety: the word stays mapped while `Pieces` lives, and its drop waits for this thread.
                while unsafe { std::ptr::read_volatile(at_word as *const u32) } < job.after {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
                let t1 = Instant::now();
                // Safety: as `Pieces` says: no kernel before the mark is still at work, none after it
                // reads the slots before the event, and the places are the job's until `done` says so.
                let copying = unsafe { dma.copy(&job.regions, None) };
                dma.wait(copying);
                if let Some(event) = job.event {
                    unsafe { device.set_event(event) }.expect("setting an event");
                }
                finished.store(job.id, Release);
                let n = [1, job.regions.len() as u64, (t1 - t0).as_micros() as u64, t1.elapsed().as_micros() as u64];
                counts.iter().zip(n).for_each(|(c, n)| _ = c.fetch_add(n, Relaxed));
            }
        };
        let thread = std::thread::Builder::new().name("piece moves".into()).spawn(work).expect("a thread for a piece's moves");
        Pieces {
            ring: (ring, at as usize, raw),
            seen: (seen, word as usize, seen_raw),
            stride,
            used: vec![0; PIECE_ROOM],
            next: 0,
            given: 0,
            waited: 0,
            done,
            marks: 0,
            layer: vec![None; layers],
            events: vec![],
            jobs: Some(jobs),
            thread: Some(thread),
            armed: false,
            long: false,
            spent: [0.0; 5],
            waits: 0,
            tally,
            packed,
            pending: Default::default(),
            cut: 0,
        }
    }

    /// The last mark the queue has written (`mark`).
    fn seen(&self) -> u32 {
        // Safety: the word is mapped while `Pieces` lives.
        unsafe { std::ptr::read_volatile(self.seen.1 as *const u32) }
    }

    /// A mark at the end of all the queue was given so far: once the GPU is done with it, the word in
    /// RAM says `marks`. A job given after this waits for it (`give`).
    fn mark(&mut self, gpu: &Gpu) {
        self.marks += 1;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        gpu.write_word(&mut enc, self.seen.2, self.marks);
        gpu.submit([enc.finish()]);
    }

    /// The next place in `ring` for the next job, once the copy engine is done with the one before.
    fn place(&mut self) -> usize {
        let k = self.next;
        self.next = (k + 1) % self.used.len();
        if self.done.load(std::sync::atomic::Ordering::Acquire) < self.used[k] {
            let t0 = Instant::now();
            while self.done.load(std::sync::atomic::Ordering::Acquire) < self.used[k] {
                std::thread::yield_now();
            }
            self.spent[0] += t0.elapsed().as_secs_f64();
        }
        self.used[k] = self.given + 1;
        k
    }

    /// Gives the thread a chunk of layer `l`'s moves, packed into `places`: their copies wait for the
    /// last mark given (`mark`). The `last` of a call of `move_up` has an event, which the layer's
    /// next experts wait for (`Qwen4::pieces_wait`): one free again (its job done, and the GPU past
    /// every wait for it), or a new one.
    fn give(&mut self, gpu: &Gpu, l: usize, places: &[usize], regions: Regions, last: bool, pack: Vec<Packing>) {
        self.given += 1;
        let id = self.given;
        debug_assert!(places.iter().all(|&k| self.used[k] == id), "the places are the job's (`place`)");
        let event = last.then(|| {
            let (done, seen) = (self.done.load(std::sync::atomic::Ordering::Acquire), self.seen());
            let i = match self.events.iter().position(|&(_, job, mark)| job <= done && mark <= seen) {
                Some(i) => {
                    gpu.reset(self.events[i].0);
                    i
                }
                None => {
                    self.events.push((gpu.event(), 0, 0));
                    self.events.len() - 1
                }
            };
            (self.events[i].1, self.events[i].2, self.layer[l]) = (id, 0, Some((id, i)));
            self.events[i].0
        });
        let job = PieceJob { regions, after: self.marks, event, id, pack };
        self.jobs.as_ref().expect("the thread takes jobs until `Pieces` is dropped").send(job).expect("the thread of a piece's moves");
    }
}

impl Drop for Pieces {
    /// Waits until the thread is done with what it was given: its copies read `ring`, and write into
    /// buffers that go with the model. With KEYHOLE_TIMES, what the moves on the copy engine took.
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if std::env::var_os("KEYHOLE_TIMES").is_some() && self.given > 0 {
            let [jobs, moves, marks, copies, packing] = [0, 1, 2, 3, 4].map(|i| self.tally[i].load(std::sync::atomic::Ordering::Relaxed));
            let per = |us: u64| us as f64 / 1e3 / jobs.max(1) as f64;
            println!("a prompt's moves by the copy engine (KEYHOLE_READ_MOVES_DMA): {jobs} chunks of {:.1} moves; a chunk waited {:.3} ms for the queue's mark and {:.3} ms for its copies; the GPU waited for them at {} layers' experts; the main thread waited {:.1} ms in all for room, {:.1} ms for every chunk to be done, {:.1} ms for the moves' reads, {:.1} ms for the thread's packing, and packed {:.1} ms; the thread packed {:.1} ms; {} events", moves as f64 / jobs.max(1) as f64, per(marks), per(copies), self.waits, 1e3 * self.spent[0], 1e3 * self.spent[1], 1e3 * self.spent[3], 1e3 * self.spent[4], 1e3 * self.spent[2], packing as f64 / 1e3, self.events.len());
        }
    }
}

/// The moves' buffers as the copy engine takes them (`Gpu::dma`): each layer's experts in VRAM
/// (the shared buffer or the rows' block its experts are in), `moved_host`, and `back`'s memory.
/// And where the CPU writes VRAM (Resizable BAR, `Gpu::vram_mapped`), the address of each layer's
/// buffer of experts in the CPU's view, for a pass's moves to be packed straight into their slots;
/// empty otherwise (KEYHOLE_BAR=0, the rows' block lent, or no such memory).
pub(super) struct Copier {
    pub(super) hot: Vec<vk::Buffer>,
    pub(super) moved: vk::Buffer,
    pub(super) back: Option<vk::Buffer>,
    pub(super) at: Vec<usize>,
}

/// Copies for the copy engine (`gpu::Dma::copy`), each (from, its byte, to, its byte, bytes).
pub(super) type Regions = Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)>;

/// Moves a chunk has (`Qwen4::moves_dma`): packed into RAM, its copies into VRAM go once it is
/// packed, the first some 0.7 ms after the planning where all of them waited for the whole packing
/// (3 to 4 ms); packed into VRAM, it is packed once the ones it replaces are copied out.
const CHUNK: usize = 7;

/// A chunk of a plan's moves (`Qwen4::moves_dma`): the moves; packed into `moved_host`
/// (`TradePlan::pack_part`), their copies into VRAM, for the copy engine; or packed into VRAM
/// (`TradePlan::pack_into`), the places of their slots in the CPU's view, and the copies out of
/// those slots to wait for first, where the ones that leave go into `back`.
pub(super) struct Chunk {
    pub(super) moves: std::ops::Range<usize>,
    pub(super) regions: Regions,
    pub(super) places: Vec<usize>,
    pub(super) out: Option<crate::gpu::Copying>,
}

impl TradePlan {
    /// The packings of the moves `moves`, of K-quants (`pack_from`).
    fn kq(&self, moves: std::ops::Range<usize>) -> super::Kinds<'_> {
        (!self.kinds.is_empty()).then(|| (&self.kinds[moves], self.cols, self.ff))
    }

    /// Packs the ones that come into their places (`pack_from`), on whatever thread calls it.
    ///
    /// Safety: as the type says.
    pub(super) unsafe fn pack(&self) {
        if !self.places.is_empty() {
            pack_from(&self.sources, &self.places, self.matrix, self.head, self.body, self.kq(0..self.places.len()));
        }
    }

    /// `pack` of the moves `moves` alone: a chunk of `Qwen4::moves_dma`'s.
    ///
    /// Safety: as the type says.
    pub(super) unsafe fn pack_part(&self, moves: std::ops::Range<usize>) {
        if !self.places.is_empty() {
            pack_from(&self.sources[3 * moves.start..3 * moves.end], &self.places[moves.clone()], self.matrix, self.head, self.body, self.kq(moves));
        }
    }

    /// `pack_part` into `places`, each an expert's slot in VRAM as the CPU sees it (`Copier::at`),
    /// instead of `moved_host`: a chunk of `Qwen4::moves_dma`'s packed straight into its slots.
    ///
    /// Safety: as the type says; and nothing reads or writes the slots until the caller is done,
    /// the copies out of them included.
    pub(super) unsafe fn pack_into(&self, moves: std::ops::Range<usize>, places: &[usize]) {
        pack_from(&self.sources[3 * moves.start..3 * moves.end], places, self.matrix, self.head, self.body, self.kq(moves));
    }

    /// `pack_part` on the calling thread alone (`pack_alone`): a prompt's moves, on the mover's.
    ///
    /// Safety: as the type says.
    unsafe fn pack_part_alone(&self, moves: std::ops::Range<usize>) {
        pack_alone(&self.sources[3 * moves.start..3 * moves.end], &self.places[moves.clone()], self.matrix, self.head, self.body, self.kq(moves));
    }

    /// `pack_into` on the calling thread alone (`pack_alone`).
    ///
    /// Safety: as `pack_into`'s.
    unsafe fn pack_into_alone(&self, moves: std::ops::Range<usize>, places: &[usize]) {
        pack_alone(&self.sources[3 * moves.start..3 * moves.end], places, self.matrix, self.head, self.body, self.kq(moves));
    }
}

impl Qwen4 {
    /// `moves_made`, its packing left to the caller and its GPU part to `moves_apply`: for a
    /// pass's first draft step, while a thread of its own packs them (`drafts`). None if no
    /// moves are due, or if they arrive late (`Late`): then the mover has them already.
    pub(super) fn moves_planned(&mut self) -> io::Result<Option<TradePlan>> {
        if self.moves_due == 0 {
            return Ok(None);
        }
        let (kept, late) = (std::mem::take(&mut self.moves_due), self.late_on());
        let mut plan = self.trade_plan(true, late)?;
        (0..kept).for_each(|_| self.store.token());
        if late {
            let failed = plan.failed.take();
            let moving = self.late_send(plan);
            if let Some(t) = &mut self.times {
                t.moving += moving;
            }
            return failed.map_or(Ok(None), Err);
        }
        Ok(Some(plan)) // the caller returns its `failed` once it has carried it out
    }

    /// `moves_planned`'s plan counted, once it is packed and submitted (`trade_commands`):
    /// `waited` the seconds the caller waited for that.
    pub(super) fn moves_counted(&mut self, plan: &TradePlan, waited: f64) {
        let moving = self.trade_counted(plan, waited);
        if let Some(t) = &mut self.times {
            t.moving += moving;
        }
    }

    /// The moves and RAM's count of the positions a checking run kept (`take_back`), left to be
    /// made while the next pass's first draft step runs on the GPU, where a step makes its own
    /// while its output does (`step_inner`); or first thing in the next run of the model, if
    /// that comes first. Up to two moves a position, each packed from RAM at some 0.13 ms of the
    /// CPU: in the pass itself they kept the GPU idle about a millisecond a pass of four.
    pub(super) fn moves_made(&mut self) -> io::Result<()> {
        if self.moves_due == 0 {
            return Ok(());
        }
        let kept = std::mem::take(&mut self.moves_due);
        if self.late_on() {
            // Settled here, packed and copied by the mover (`Late`).
            let mut plan = self.trade_plan(true, true)?;
            (0..kept).for_each(|_| self.store.token());
            let failed = plan.failed.take();
            let moving = self.late_send(plan);
            if let Some(t) = &mut self.times {
                t.moving += moving;
            }
            return failed.map_or(Ok(()), Err);
        }
        let moving = self.trade(true)?;
        (0..kept).for_each(|_| self.store.token());
        if let Some(t) = &mut self.times {
            t.moving += moving;
        }
        Ok(())
    }

    /// Counts a recorded routing's tokens as written ones: for a warm-up recorded from what the
    /// model wrote (`run --learn-written`), so that a session's first prompt already leaves
    /// those experts their places in VRAM.
    pub fn written_from(&mut self, warm: &Trace) {
        for t in 0..warm.tokens {
            for l in 0..warm.layers {
                warm.ids(t, l).for_each(|id| (self.written[id as usize], self.seeded[id as usize]) = (self.written[id as usize] + 1, self.seeded[id as usize] + 1));
            }
        }
    }

    /// A step's moves, once its layers are done and while the GPU computes the output: counts the
    /// token's picks as used (`recent`) and trades up to `moves` experts between RAM and VRAM
    /// (tiers::trades): in the layers where it gains most, the pick
    /// of this token in RAM that was used most lately takes the place of the layer's VRAM expert
    /// used least lately (or, as `Rule` says, of the least used of the layers that share its buffer),
    /// if it leads by more than tiers' lead. The one that leaves VRAM takes
    /// the other's place in RAM once the next run's rows are asked for (`left`): from the copy
    /// the GPU makes of it into `back` before the other takes its slot, or read. Nothing moves
    /// with `still`. A prompt's short run moves as an exact step does, never waiting too:
    /// `batch` runs it exact, as it runs a piece, whose own moves are many. With `each`, a
    /// pass's positions that stay (`take_back`): each moves as the step it stands for would,
    /// one after another, by its own picks, so that a pass of four tokens moves what four steps
    /// move. Returns the seconds it took, counted as the CPU's.
    pub(super) fn trade(&mut self, each: bool) -> io::Result<f64> {
        let mut plan = self.trade_plan(each, false)?;
        let t0 = Instant::now();
        // Safety: as `TradePlan` says.
        unsafe { plan.pack() };
        if let Some(commands) = self.trade_commands(&plan) {
            self.gpu.submit([commands]);
        }
        let moving = self.trade_counted(&plan, t0.elapsed().as_secs_f64());
        plan.failed.take().map_or(Ok(moving), Err)
    }

    /// `trade` but for its packing and its GPU commands, which `TradePlan::pack` and
    /// `trade_apply` make: what moves where is settled, in the CPU's tables and the GPU's (the
    /// tables reach the GPU with its next submission), and RAM has let go of the ones that come.
    /// Their bytes stay in their slots of RAM until RAM is next filled (`send_back`), which comes
    /// after `trade_apply`. Of K-quants too: each by its packings (`pack_from`). Packed here, as
    /// they were before, a pass's moves of UD-Q4_K_M (docs/quants.md) took its drafting 0.1 to 0.6 ms
    /// a pass more than the IQ4_NL-experts file's. With `late` the ones that come arrive late
    /// (`Late`): only the ones that leave are out of the tables, and the ones that come stay
    /// pinned in RAM until they arrive (`TradePlan::arrive`); none of them comes again meanwhile.
    pub(super) fn trade_plan(&mut self, each: bool, late: bool) -> io::Result<TradePlan> {
        // Moves that arrive late are VRAM's before any is made at once; a prompt's before a step's
        // are settled, as they were in VRAM when the step's were settled before (`move_up_late`).
        match late {
            false => self.settle_late(|_| true),
            true => self.settle_late(|c| c.batch),
        }
        let t0 = Instant::now();
        let (experts, layers, used) = (self.experts, self.layers, self.used);
        let (moves, rule) = (self.most_moves(late), self.trading);
        // The positions that stay, then the ones the pass took back where they count (`Rule::back`):
        // [position][layer][used].
        let (routed, unkept) = (self.routed.clone(), std::mem::take(&mut self.unkept));
        let stayed = routed.len() / (layers * used);
        let a_call = if each { layers * used } else { routed.len().max(1) }; // the picks that move at a time
        let homes = if rule.across { tiers::Homes::by(&self.home) } else { tiers::Homes::apart(layers) };
        let mut least = tiers::Least::new(layers);
        let (matrix, head, body) = (self.store.matrix_bytes(), self.store.format.head(), self.store.format.body());
        let mut plan = TradePlan { sources: vec![], places: vec![], copies: vec![], counts: !self.still && moves != 0, took: 0.0, matrix, head, body, kinds: vec![], cols: self.store.cols, ff: self.store.ff, arrive: vec![], failed: None };
        let mut moved = 0; // by this call: each mover has a place of its own in the memory they go through
        let mut logged: Vec<[u32; 3]> = vec![]; // run --passes: (position in the call, up, down)
        // The experts that came at once by this call: none leaves again in it. The copy engine copies a
        // call's leavers out of their slots before any that comes is in one (`moves_dma`): of one that
        // came and left in one call, RAM would get the bytes of the expert it had replaced.
        let mut came: Vec<u32> = vec![];
        let mut picks: Vec<u32> = vec![]; // a group's, by their numbers among all layers'
        let mut written = vec![false; layers]; // the layers whose tables change
        for (at, group) in routed.chunks(a_call).chain(unkept.chunks(layers * used)).enumerate() {
            picks.clear();
            for token in group.chunks(layers * used) {
                let from = picks.len();
                picks.extend(token.iter().enumerate().filter(|&(_, &e)| e != NONE).map(|(i, &e)| (i / used * experts) as u32 + e));
                match at * a_call < routed.len() {
                    true => self.recent.token(picks[from..].iter().copied()),
                    false => self.recent.also(picks[from..].iter().copied()),
                }
            }
            if self.still || moves == 0 {
                continue;
            }
            let choosing = Instant::now();
            // One that is on its way into VRAM (`Late`) is not a candidate again.
            let coming = |id: u32| plan.arrive.iter().chain(self.late.coming.iter().flat_map(|c| &c.ups)).any(|&(up, _)| up == id);
            let mut up: Vec<u32> = picks.iter().copied().filter(|&id| self.slot[id as usize] == NONE && self.store.holds(id) && !coming(id)).collect();
            if !each {
                (up.sort_unstable(), up.dedup()); // several positions' picks may name an expert twice
            }
            let pairs = tiers::trades(&self.recent, &up, &self.slot, &came, experts, &homes, &mut least, rule.lead, rule.per, moves.min(self.moved_room - moved));
            self.late.spent[5] += choosing.elapsed().as_secs_f64();
            if self.passes.is_some() {
                logged.extend(pairs.iter().map(|&(up, down)| [at as u32, up, down]));
            }
            if !pairs.is_empty() {
                // Each one that comes is packed from RAM straight into memory the GPU copies from, and
                // copied into the slot of the one that leaves behind the output, between two tokens.
                let (one, ups) = (self.store.expert_bytes(), pairs.iter().map(|&(up, _)| up).collect::<Vec<u32>>());
                // All are in RAM (a read on its way is waited for); past this nothing fails. The store
                // reports here a read of any expert that failed, not only of these. Where the moves of a
                // position before changed the tables, the plan ends with them (`TradePlan::failed`):
                // dropped, the tables would name slots that their copies never fill.
                if let Err(e) = self.store.get(&ups) {
                    if moved == 0 {
                        return Err(e);
                    }
                    plan.failed = Some(e);
                    break;
                }
                if late {
                    // Their bytes stay where they are until they arrive: the CPU computes them from
                    // there meanwhile, and the mover packs them from there.
                    for &id in &ups {
                        self.store.pin(id)?;
                    }
                }
                let places: Vec<usize> = (0..ups.len()).map(|k| self.moved_out as usize + (moved + k) * one).collect();
                // Where each one's matrices are in RAM, while RAM still has them, and of K-quants their packings.
                (plan.sources.extend(pack_sources(&self.store, &ups)), plan.places.extend(places));
                if !self.store.kinds.is_empty() {
                    plan.kinds.extend(ups.iter().map(|&id| self.store.kinds[id as usize / experts]));
                }
                // `back` is free once the copies the moves before made are in RAM, and its event says when these are.
                if let Some(back) = self.back.as_mut().filter(|_| moved == 0) {
                    let c = Instant::now();
                    self.store.copy_all();
                    self.late.spent[4] += c.elapsed().as_secs_f64();
                    back.reset(&self.gpu);
                }
                let tables = Instant::now();
                for (k, &(up, down)) in pairs.iter().enumerate() {
                    let (l, slot) = (up as usize / experts, self.slot[down as usize]);
                    plan.copies.push((l, slot, moved + k));
                    self.slot[down as usize] = NONE;
                    written[down as usize / experts] = true;
                    match late {
                        true => plan.arrive.push((up, slot)), // VRAM's once it arrives (`arrive`); RAM's till then
                        false => {
                            self.slot[up as usize] = slot;
                            written[l] = true;
                            came.push(up);
                            // Not pinned, as `give` would have it: no call since `get` could hand its slot to another,
                            // and none fills it before `send_back`.
                            self.store.give(up);
                        }
                    }
                }
                self.late.spent[6] += tables.elapsed().as_secs_f64();
                // The ones that left VRAM go back into the places in RAM the others left, not
                // waited for: left out of memory, each came back as a read waited for often enough to
                // cost more than the moves gain (the SSD's share of a 500-token reply 6.3% for 6.1%).
                // Not now but once the next run's rows are asked for (`left`): read from the file and
                // asked for here, eight of them held the drive while the next token read its 17 rows
                // (0.4 ms of rows became 2.2). Nor later, where the rows are taken: there they are in
                // the way of the layers' own reads (a token waited 1.51 ms for reads and 0.70 for its
                // rows; as it is, 1.09 and 0.36). From `back`, they are not the drive's at all.
                let copied = self.back.is_some();
                self.left.extend(pairs.iter().enumerate().map(|(k, &(_, down))| (down, copied.then_some(moved + k))));
                self.stats.moves += pairs.len();
                moved += pairs.len();
            }
        }
        // The GPU's tables, a layer's once a call: they reach it with the next submission.
        let tables = Instant::now();
        for l in (0..layers).filter(|&l| written[l]) {
            self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * experts..][..experts]));
        }
        self.late.spent[6] += tables.elapsed().as_secs_f64();
        self.passes_moved(stayed, &logged);
        plan.took = t0.elapsed().as_secs_f64();
        self.late.spent[0] += plan.took;
        Ok(plan)
    }

    /// Most experts a position moves into VRAM: `moves`, or by the mode the step writes in, whether the moves
    /// arrive late, and then by the rule they choose by.
    pub(super) fn most_moves(&self, late: bool) -> usize {
        let mode = MOVES[self.no_wait as usize];
        match (self.moves == BY_MODE, late) {
            (true, true) => mode.max(self.trading.most),
            (true, false) => mode,
            (false, _) => self.moves,
        }
    }

    /// The GPU's part of a `trade_plan`, to be submitted once it is packed (`TradePlan::pack`),
    /// and before the next run of the model: for each move, the one that leaves, as VRAM holds
    /// it, into memory RAM takes it from (`left`), and then the one that comes into its slot;
    /// then `back`'s event, behind every copy of the call's. None if nothing moves.
    pub(super) fn trade_commands(&self, plan: &TradePlan) -> Option<wgpu::CommandBuffer> {
        if plan.copies.is_empty() {
            return None;
        }
        // `moved_host` and `back` hold an expert in every `one` bytes; a slot of VRAM is its layer's (`ones`).
        let one = self.store.expert_bytes() as u64;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for &(l, slot, k) in &plan.copies {
            let own = self.ones[l] as u64;
            if let Some(back) = &self.back {
                enc.copy_buffer_to_buffer(&self.hot[l], slot as u64 * own, &back.buffer, k as u64 * one, own);
            }
            enc.copy_buffer_to_buffer(&self.moved_host, k as u64 * one, &self.hot[l], slot as u64 * own, own);
        }
        if let Some(back) = &self.back {
            self.gpu.signal_cpu(&mut enc, back.event);
        }
        Some(enc.finish())
    }

    /// `trade_commands` on the copy engine (`copier`, `gpu::Dma`), where there is one, in chunks of
    /// CHUNK moves for the caller to pack one after another, so that the copies run while later
    /// chunks are packed. The copies of the ones that leave VRAM go into `back`, with `back`'s
    /// event behind the last of them. Where the CPU writes VRAM (`Copier::at`), each chunk's copies
    /// out are given on their own, and the caller packs the chunk straight into the slots they
    /// free once they are done (`TradePlan::pack_into`): the copy engine carries only the ones
    /// that leave. Otherwise the copies out are given at once, and the caller packs a chunk into
    /// `moved_host` (`TradePlan::pack_part`) and gives the engine its copies from there into the
    /// slots; the engine runs them all in the order it is given them, so a slot is copied out
    /// before it is filled. Until the checking run waits for them (`copied`) nothing reads the
    /// slots: a pass's draft steps touch neither the model's experts nor RAM. None without the
    /// engine, or if nothing moves.
    pub(super) fn moves_dma(&mut self, plan: &TradePlan) -> Option<Vec<Chunk>> {
        let (copier, dma) = (self.copier.as_ref()?, self.gpu.dma.as_ref()?);
        if plan.copies.is_empty() {
            return None;
        }
        let (one, count, ones) = (self.store.expert_bytes() as u64, plan.copies.len(), &self.ones);
        let chunks: Vec<std::ops::Range<usize>> = (0..count).step_by(CHUNK).map(|a| a..(a + CHUNK).min(count)).collect();
        let back = copier.back.zip(self.back.as_ref().map(|b| b.event));
        let out = |moves: std::ops::Range<usize>, back: vk::Buffer| -> Regions { plan.copies[moves].iter().map(|&(l, slot, k)| (copier.hot[l], slot as u64 * ones[l] as u64, back, k as u64 * one, ones[l] as u64)).collect() };
        // Into VRAM where the caller packs them (`plan.sources`).
        if !copier.at.is_empty() && !plan.sources.is_empty() {
            let last = chunks.len() - 1;
            let chunk = |(c, moves): (usize, std::ops::Range<usize>)| Chunk {
                // Safety: as this function says; `back`'s places are free (`trade_plan`).
                out: back.map(|(back, event)| unsafe { dma.copy(&out(moves.clone(), back), (c == last).then_some(event)) }),
                places: plan.copies[moves.clone()].iter().map(|&(l, slot, _)| copier.at[l] + slot as usize * ones[l]).collect(),
                regions: vec![],
                moves,
            };
            return Some(chunks.into_iter().enumerate().map(chunk).collect());
        }
        if let Some((back, event)) = back {
            // Safety: as this function says; `back`'s places are free (`trade_plan`).
            self.copying.push(unsafe { dma.copy(&out(0..count, back), Some(event)) });
        }
        let chunk = |moves: std::ops::Range<usize>| Chunk {
            regions: plan.copies[moves.clone()].iter().map(|&(l, slot, k)| (copier.moved, k as u64 * one, copier.hot[l], slot as u64 * ones[l] as u64, ones[l] as u64)).collect(),
            places: vec![],
            out: None,
            moves,
        };
        Some(chunks.into_iter().map(chunk).collect())
    }

    /// Waits for the copies given to the copy engine (`moves_dma`), and has what they wrote seen by
    /// all that wgpu's queue runs after; and makes every move that arrives late VRAM's now
    /// (`Late`): before a batch, and before anything else that reads or changes which slot an
    /// expert is in (`make_room`, `lend_back`, `restart`'s hot set).
    pub(super) fn copied(&mut self) {
        self.copies_done();
        self.settle_late(|_| true);
    }

    /// At the start of a run of the model (`step_inner`): the copies of the moves made at once
    /// (`copies_done`), and the moves that arrive late whose job was given before the run
    /// before this one began, and a prompt's (`move_up_late`), VRAM's from this run on (`Late`).
    /// Then this run counts as begun.
    pub(super) fn arrive(&mut self) {
        self.copies_done();
        let runs = self.late.runs;
        self.settle_late(|c| c.batch || c.at < runs);
        self.late.runs += 1;
        self.late.in_layers.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether the moves of a call of `trade` made now arrive late (`Late`): not with KEYHOLE_LATE=0,
    /// nor without the copy engine, nor where RAM lacks the room for every expert VRAM does not
    /// hold and for the ones that leave while the others are on their way. RAM then gives up no
    /// expert for them, and the experts it holds are the ones it held before.
    pub(super) fn late_on(&self) -> bool {
        let lacking = (self.layers * self.experts).saturating_sub(self.in_vram);
        late_wanted() && !self.still && self.copier.is_some() && self.gpu.dma.is_some() && self.store.slots >= lacking + 2 * self.moved_room
    }

    /// A call of `trade` settled with `late` (`trade_plan`), given to the mover to pack and copy:
    /// its copies out of VRAM go to the copy engine now (`moves_dma`), the rest on the mover's
    /// thread. Counted as the CPU's time, its plan alone: returns its seconds (`trade_counted`).
    fn late_send(&mut self, plan: TradePlan) -> f64 {
        let t0 = Instant::now();
        let moving = self.late_give(plan);
        self.late.spent[1] += t0.elapsed().as_secs_f64();
        moving
    }

    /// `late_send` but for its clock.
    fn late_give(&mut self, plan: TradePlan) -> f64 {
        let moving = self.trade_counted(&plan, 0.0);
        if plan.copies.is_empty() {
            return moving;
        }
        let before = self.copying.len();
        let chunks = self.moves_dma(&plan).expect("moves that arrive late have the copy engine (`late_on`)");
        let outs = self.copying.split_off(before);
        let into_vram = chunks.iter().any(|chunk| !chunk.places.is_empty());
        if self.late.mover.is_none() {
            let dma = self.gpu.dma.clone().expect("the copy engine (`late_on`)");
            self.late.mover = Some(Mover::new(dma, &self.late));
        }
        let late = &mut self.late;
        late.jobs += 1;
        late.coming.push(Coming { ups: plan.arrive.clone(), at: late.runs, job: late.jobs, into_vram, batch: false, settles: 0 });
        // Packed once the next run's layers are done: the run that begins next, or that has
        // begun and not yet counted (`moves_made` comes before `arrive`).
        let job = Job { plan, chunks, outs, id: late.jobs, go: late.runs + 1, settles: 0, alone: false, ring: usize::MAX };
        let mover = late.mover.as_ref().expect("made above");
        mover.jobs.as_ref().expect("the mover takes jobs until it is dropped").send(job).expect("the moves' thread");
        moving
    }

    /// A run of `count` positions that all stay (`step_inner`, not a checking run), its moves
    /// settled while the GPU computes its output, to arrive late (`Late`), as `trade` settles a
    /// step's; each position is over for what RAM keeps. Returns the seconds of the plan,
    /// counted as the CPU's.
    pub(super) fn moves_late(&mut self, count: usize) -> io::Result<f64> {
        let plan = self.trade_plan(false, true)?;
        (0..count).for_each(|_| self.store.token());
        Ok(self.late_send(plan))
    }

    /// A run's layers are done (`step_inner`): the mover may pack what waited for them (`Mover`).
    pub(super) fn layered(&mut self) {
        self.late.in_layers.store(false, std::sync::atomic::Ordering::Relaxed);
        self.late.layered.store(self.late.runs, std::sync::atomic::Ordering::Release);
        if let Some(mover) = self.late.mover.as_ref().filter(|_| !self.late.coming.is_empty()) {
            mover.wake();
        }
    }

    /// The moves that arrive late of which `due` says so, VRAM's now: their jobs waited for
    /// (each one's copies done), what they wrote seen by what wgpu's queue runs next, and each
    /// one that came in its slot, out of RAM.
    fn settle_late(&mut self, due: impl Fn(&Coming) -> bool) {
        if !self.late.coming.iter().any(&due) {
            return;
        }
        let t0 = Instant::now();
        let (now, later): (Vec<Coming>, Vec<Coming>) = std::mem::take(&mut self.late.coming).into_iter().partition(|c| due(c));
        self.late.coming = later;
        let last = now.iter().map(|c| c.job).max().expect("one is due");
        // A prompt's moves of a layer the GPU may still be computing (the piece's last two) are
        // copied into its slots only once it is done with all it was given.
        let (settled, waiting) = (self.late.settles.load(std::sync::atomic::Ordering::Acquire), Instant::now());
        if now.iter().any(|c| c.batch && c.settles > settled) {
            self.gpu.wait();
        }
        let mover = self.late.mover.as_ref().expect("a job was given");
        if self.late.hurry.fetch_max(last, std::sync::atomic::Ordering::AcqRel) < last {
            mover.wake(); // a job whose run's layers are not done is packed now
        }
        while mover.done.load(std::sync::atomic::Ordering::Acquire) < last {
            std::thread::yield_now();
        }
        self.late.spent[3] += waiting.elapsed().as_secs_f64();
        if now.iter().any(|c| c.batch) {
            self.late.spent[7] += waiting.elapsed().as_secs_f64();
        }
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.gpu.barrier(&mut enc);
        if now.iter().any(|c| c.into_vram) {
            self.gpu.host_barrier(&mut enc);
        }
        self.gpu.submit([enc.finish()]);
        if let Some(t) = &mut self.times {
            t.drafting[5] += t0.elapsed().as_secs_f64();
        }
        let experts = self.experts;
        let mut layers = vec![];
        for (up, slot) in now.into_iter().flat_map(|c| c.ups) {
            self.slot[up as usize] = slot;
            self.store.give(up); // pinned since `trade_plan`
            layers.push(up as usize / experts);
        }
        (layers.sort(), layers.dedup());
        for l in layers {
            self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * experts..][..experts]));
        }
        self.late.spent[2] += t0.elapsed().as_secs_f64();
    }

    /// The copies given to the copy engine for moves made at once (`moves_dma`), waited for, and
    /// what they wrote seen by all that wgpu's queue runs after: before a run reads the slots they fill.
    fn copies_done(&mut self) {
        // And a prompt's piece's (`Pieces`).
        if !self.pieces_done() && self.copying.is_empty() {
            return;
        }
        let (dma, t0) = (self.gpu.dma.as_ref().expect("copies given to a copy engine"), Instant::now());
        self.copying.drain(..).for_each(|work| dma.wait(work));
        if let Some(t) = &mut self.times {
            t.drafting[5] += t0.elapsed().as_secs_f64();
        }
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.gpu.barrier(&mut enc);
        self.gpu.submit([enc.finish()]);
    }

    /// A call of `trade` counted as the CPU's time, its plan's and `more` (the packing and the
    /// submission, or the wait for them): returns its seconds, 0 where nothing could move.
    pub(super) fn trade_counted(&mut self, plan: &TradePlan, more: f64) -> f64 {
        if !plan.counts {
            return 0.0;
        }
        let took = plan.took + more;
        self.stats.cpu_experts += took;
        took
    }

    /// Once layer `l` of a batch is computed, the scratch's experts too: the moves that waited
    /// for it (`later`: their experts are in RAM now). Then the experts the layer is done with
    /// make room first, but for those it picked most, which stay for what follows: of each layer
    /// as many as RAM holds beside two layers' experts. Of those, the ones that just
    /// left VRAM are read back, not waited for. `ids`: the experts the CPU computed; `sent`:
    /// the scratch's, the most picked of all, which count here as the CPU's do. One that a move
    /// just took into VRAM is done with RAM.
    pub(super) fn settle(&mut self, l: usize, uses: &[usize], later: &[(usize, usize)], ids: &[u32], sent: &[bool], room: bool) -> io::Result<()> {
        let (experts, layers) = (self.experts, self.layers);
        // A piece's layer before this one is done on the GPU: the mover may copy into the slots
        // its moves left (`move_up_late`).
        self.late.settles.fetch_add(1, std::sync::atomic::Ordering::Release);
        if let Some(mover) = self.late.mover.as_ref().filter(|_| self.late.coming.iter().any(|c| c.batch)) {
            mover.wake();
        }
        if !later.is_empty() {
            // The layer's VRAM experts read the slots these moves fill, and nothing waits for them here: the
            // moves are copied by the copy engine once the queue's mark says those reads are done (`move_up`,
            // `Pieces`), or, with KEYHOLE_READ_MOVES_DMA=0, written through the queue (`write_buffer_with`),
            // after everything submitted before, behind a barrier wgpu puts between those reads and the copies.
            // So the GPU still runs the layer while the CPU packs the moves and submits what comes next, where
            // waiting for it left the card idle until the next layer was submitted (a pair of the 35B's pieces
            // of 1,024: 108.7 ms a layer, of which the GPU's clock counted some 83). Where moves arrive late,
            // those of a piece alone and of a pair's second go by the mover and the copy engine
            // (`move_up_late`): the next piece is the first to use the layer again, and they arrive before it.
            // A pair's first piece makes its moves at once: its second uses the layer next. Replayed on the
            // chat prompt, the first's arriving after the pair would have the CPU compute 11.68% of the
            // prompt's (expert, position) pairs for 9.17% (5,388 experts in VRAM). Nor do a piece's last two
            // layers' go late: the mover may copy into a layer's slots only two layers on (`move_up_late`), and
            // theirs had the next piece wait for the GPU and the mover at its start (KEYHOLE_TIMES: 12 ms at
            // each of the chat prompt's pairs).
            match room && l + 2 < layers && self.late_on() && self.late_room(later.len()) && late_prompts() {
                true => self.move_up_late(l, later)?,
                false => self.move_up(l, later)?,
            }
        }
        if !room {
            return Ok(()); // a pair's first piece: RAM makes room once its second is done with the layer (pairs.rs)
        }
        let left = later.iter().map(|&(_, down)| (l * experts + down) as u32);
        let through = (0..experts).filter(|&e| sent.get(e).is_some_and(|&s| s)).map(|e| (l * experts + e) as u32);
        // One on its way into VRAM (`move_up_late`) counts as VRAM's, as it would have been at once.
        let coming: std::collections::HashSet<u32> = self.late.coming.iter().filter(|c| c.batch).flat_map(|c| c.ups.iter().map(|&(up, _)| up)).collect();
        let mut done: Vec<u32> = ids.iter().copied().chain(left).chain(through).filter(|&id| self.slot[id as usize] == NONE && !coming.contains(&id)).collect();
        done.sort_by_key(|&id| (std::cmp::Reverse(uses[id as usize % experts]), id));
        done.dedup(); // a pair's: an expert both pieces used comes once
        let keep = (self.store.slots.saturating_sub(2 * experts) / layers).min(done.len());
        let back: Vec<u32> = done[..keep].iter().copied().filter(|&id| !self.store.holds(id)).collect();
        self.store.prefetch(&back)?;
        self.store.age(&done[keep..]);
        Ok(())
    }

    /// Moves into VRAM in layer `l` of a batch (module documentation): of each (up, down) pair
    /// of the layer's experts, up is read into RAM if it is not there, packed over the CPU's
    /// threads and written into the slot of down. The one that came leaves RAM
    /// and the one that left leaves memory.
    pub(super) fn move_up(&mut self, l: usize, pairs: &[(usize, usize)]) -> io::Result<()> {
        const MOVES: usize = 32; // packed at a time
        if pairs.is_empty() {
            return Ok(());
        }
        let (experts, one) = (self.experts, self.ones[l]); // the layer's slot (`ones`)
        let ups: Vec<u32> = pairs.iter().map(|&(up, _)| (l * experts + up) as u32).collect();
        // A layer's moves that arrive late have arrived before a piece trades in it again
        // (`move_up_late`): its slots and the tables would disagree otherwise.
        assert!(!self.late.coming.iter().flat_map(|c| &c.ups).any(|&(up, _)| up as usize / experts == l), "a layer trades with its moves still on their way");
        // Every read first: past it nothing fails, so that the CPU's table of where experts are
        // and the GPU's cannot come to disagree. (At most the layer's VRAM experts, and RAM
        // holds two layers'.)
        let t0 = Instant::now();
        self.store.get(&ups)?;
        let t1 = Instant::now();
        let by_engine = self.pieces.as_ref().is_some_and(|p| p.armed);
        if let Some(p) = self.pieces.as_mut().filter(|p| p.armed) {
            p.spent[3] += (t1 - t0).as_secs_f64();
        }
        // Packed by `Pieces`' thread (`pack_on_thread`): each stays in RAM, pinned, until it has.
        let threaded = by_engine && self.pieces.as_ref().is_some_and(|p| p.long) && pack_on_thread() && !self.store.kinds.is_empty();
        if threaded {
            for &id in &ups {
                self.store.pin(id)?;
            }
        }
        for (ups, pairs) in ups.chunks(MOVES).zip(pairs.chunks(MOVES)) {
            match by_engine {
                // Packed into the copy engine's RAM, which copies them beside the queue's work (`Pieces`).
                true => self.move_up_dma(l, ups, pairs, threaded),
                // Each packed over the threads straight into the memory wgpu copies it into its slot
                // from (`write_buffer_with`), where a packing of its own and a write had the main
                // thread copy it once more (some 100 MB a layer of a long piece of the 35B).
                false => {
                    let mut views: Vec<wgpu::QueueWriteBufferView> = pairs
                        .iter()
                        .map(|&(_, down)| {
                            let at = self.slot[l * experts + down] as u64 * one as u64;
                            self.gpu.queue.write_buffer_with(&self.hot[l], at, wgpu::BufferSize::new(one as u64).expect("an expert has bytes")).expect("staging memory for an expert")
                        })
                        .collect();
                    let places: Vec<usize> = views.iter_mut().map(|view| view.as_mut_ptr() as usize).collect();
                    // Safety: each view is `one` bytes of memory of its own, kept until the packing is done.
                    unsafe { pack_to(&self.store, ups, &places, one) };
                    drop(views);
                }
            }
            for &(up, down) in pairs {
                let (up, down) = (l * experts + up, l * experts + down);
                (self.slot[up], self.slot[down]) = (self.slot[down], NONE);
                if !threaded {
                    self.store.give(up as u32);
                }
            }
        }
        if threaded {
            let p = self.pieces.as_mut().expect("armed (`move_up`)");
            p.pending.push_back((p.given, ups.clone()));
        }
        self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * experts..][..experts]));
        self.stats.ssd += (t1 - t0).as_secs_f64();
        self.stats.cpu_experts += t1.elapsed().as_secs_f64();
        self.stats.moves += pairs.len();
        Ok(())
    }

    /// `move_up`'s packing and copies of `ups` into the slots of `pairs`' ones that leave, by the
    /// copy engine (`Pieces`): packed over the threads into its RAM, PIECE_CHUNK at a time, each
    /// chunk's copies given to its thread, which has the engine copy them once the GPU is done with
    /// all it was given before (`Pieces::mark`). The layer's experts wait for them on the GPU
    /// (`pieces_wait`). The tables are the caller's, as in `move_up`.
    fn move_up_dma(&mut self, l: usize, ups: &[u32], pairs: &[(usize, usize)], threaded: bool) {
        let (experts, own) = (self.experts, self.ones[l]);
        let hot = self.copier.as_ref().expect("the copy engine's part (`pieces_arm`)").hot[l];
        let p = self.pieces.as_mut().expect("armed (`move_up`)");
        let count = ups.len();
        for (c, (ups, pairs)) in ups.chunks(PIECE_CHUNK).zip(pairs.chunks(PIECE_CHUNK)).enumerate() {
            let places: Vec<usize> = (0..ups.len()).map(|_| p.place()).collect();
            let at: Vec<usize> = places.iter().map(|&k| p.ring.1 + k * p.stride).collect();
            let pack = match threaded {
                // The thread packs them, as `pack_to` would (`pack_on_thread`).
                true => ups
                    .iter()
                    .zip(&at)
                    .map(|(&id, &at)| {
                        let kinds = self.store.kinds[id as usize / experts];
                        let matrices = [0, 1, 2].map(|part| {
                            let m = self.store.matrix(id, part);
                            (m.as_ptr() as usize, m.len(), kinds[part])
                        });
                        Packing { matrices, at, bytes: crate::kquant_kernels::Layout::new(self.store.cols, self.store.ff, kinds).bytes(), own }
                    })
                    .collect(),
                false => {
                    // Safety: each place is `stride` bytes of the ring, its own, and no copy reads it (`place`).
                    let t0 = Instant::now();
                    unsafe { pack_to(&self.store, ups, &at, own) };
                    p.spent[2] += t0.elapsed().as_secs_f64();
                    vec![]
                }
            };
            let regions = pairs.iter().zip(&places).map(|(&(_, down), &k)| (p.ring.2, (k * p.stride) as u64, hot, self.slot[l * experts + down] as u64 * own as u64, own as u64)).collect();
            p.give(&self.gpu, l, &places, regions, (c + 1) * PIECE_CHUNK >= count, pack);
        }
    }

    /// The moved experts that `Pieces`' thread packs (`pack_on_thread`) leave RAM once it has: at the
    /// start of a piece's layer's experts (`layer_experts`), those whose jobs were given before the
    /// previous such start, so that the thread has had a layer's CPU experts' time; or with `all`,
    /// every one (`pieces_done`). One that left VRAM again meanwhile stays in RAM, unpinned. Waits for
    /// the thread where it has not packed them yet. The points follow from the calls alone, so RAM
    /// holds the same experts whatever the thread's speed.
    pub(super) fn pieces_gives(&mut self, all: bool) {
        let Some(p) = self.pieces.as_mut() else { return };
        let cut = if all { p.given } else { p.cut };
        while p.pending.front().is_some_and(|&(job, _)| job <= cut) {
            let (job, ups) = p.pending.pop_front().expect("one");
            if p.packed.load(std::sync::atomic::Ordering::Acquire) < job {
                let t0 = Instant::now();
                while p.packed.load(std::sync::atomic::Ordering::Acquire) < job {
                    std::thread::yield_now();
                }
                p.spent[4] += t0.elapsed().as_secs_f64();
            }
            // An expert moved twice is given once; one that left VRAM again stays in RAM, unpinned.
            let held: Vec<u32> = ups.into_iter().filter(|&up| self.store.holds(up)).collect();
            for up in held {
                match self.slot[up as usize] != NONE {
                    true => self.store.give(up),
                    false => self.store.unpin(up),
                }
            }
        }
        if !all {
            p.cut = p.given;
        }
    }

    /// At the end of `pieces_begin`, with the positions of its piece or pair: whether their moves go
    /// by the copy engine (`Pieces`), which then counts what the queue was given before (`Pieces::mark`).
    pub(super) fn pieces_arm(&mut self, count: usize) {
        let on = pieces_wanted() && !self.still && count >= self.trades && self.copier.is_some() && self.gpu.dma.is_some();
        if on && self.pieces.is_none() {
            let stride = self.ones.iter().copied().max().unwrap_or(0).max(self.store.expert_bytes());
            self.pieces = Some(Pieces::new(&self.gpu, self.layers, stride, self.store.cols, self.store.ff));
        }
        if let Some(p) = self.pieces.as_mut() {
            (p.armed, p.long) = (on, on && count >= self.long);
            if on {
                p.mark(&self.gpu);
            }
        }
    }

    /// At the start of `enc`, the experts of a piece's layer `l`: before they read its slots, the GPU
    /// waits for the copies of the last of the layer's moves given to the copy engine, and so of all
    /// given before it (`Pieces`), unless they are done.
    pub(super) fn pieces_wait(&mut self, enc: &mut wgpu::CommandEncoder, l: usize) {
        let Some(p) = self.pieces.as_mut().filter(|p| p.armed) else { return };
        if let Some((_, i)) = p.layer[l].filter(|&(job, _)| p.done.load(std::sync::atomic::Ordering::Acquire) < job) {
            self.gpu.wait_for_copies(enc, p.events[i].0);
            // Once the GPU has written the mark that ends this run's layer (`pieces_mark`), it is past this wait.
            (p.events[i].2, p.waits) = (p.marks + 1, p.waits + 1);
        }
    }

    /// The end of a run's layer, all its GPU's work on the layer's experts given: the queue counts
    /// it (`Pieces::mark`), where the moves go by the copy engine.
    pub(super) fn pieces_mark(&mut self) {
        if let Some(p) = self.pieces.as_mut().filter(|p| p.armed) {
            p.mark(&self.gpu);
        }
    }

    /// The end of a prompt's read (`batch`): every move of its pieces copied by the copy engine
    /// (`Pieces`), and seen by all that wgpu's queue runs after, so that none outlives the read.
    pub(super) fn pieces_end(&mut self) {
        if self.pieces_done() {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            self.gpu.barrier(&mut enc);
            self.gpu.submit([enc.finish()]);
        }
    }

    /// Waits until the copy engine has copied every move given to it (`Pieces`), and no longer sends
    /// moves there until `pieces_arm`: before anything other than a piece's layers reads or moves
    /// what VRAM holds. Returns whether it was given any since the last call.
    fn pieces_done(&mut self) -> bool {
        self.pieces_gives(true);
        let Some(p) = self.pieces.as_mut() else { return false };
        p.armed = false;
        if p.waited == p.given {
            return false;
        }
        let t0 = Instant::now();
        while p.done.load(std::sync::atomic::Ordering::Acquire) < p.given {
            std::thread::yield_now();
        }
        (p.waited, p.spent[1]) = (p.given, p.spent[1] + t0.elapsed().as_secs_f64());
        true
    }

    /// `move_up` of the moves that wait for their layer (`settle`'s `later`), arriving late
    /// (`Late`): they serve the pieces that follow and the reply, not the piece that made them.
    /// The one that leaves VRAM leaves the tables now, as `move_up` has it leave; the one that
    /// comes stays RAM's, pinned, until it arrives. The mover packs them on its own thread (the
    /// pool computes the CPU's experts meanwhile) once the GPU is done with the layer, which a
    /// settle two layers on says (`Late::settles`: the next layer's picks of this piece, or of a
    /// pair's other piece, are in hand), and the copy engine copies them into their slots; not
    /// the main thread over the pool, nor wgpu's queue, as before. They arrive at the next piece
    /// or run of the model, whichever is first (`Coming::batch`; `copied`, `arrive`), packed then
    /// over the pool if they are still on their way.
    fn move_up_late(&mut self, l: usize, pairs: &[(usize, usize)]) -> io::Result<()> {
        let (experts, one, own) = (self.experts, self.store.expert_bytes(), self.ones[l]);
        let ups: Vec<u32> = pairs.iter().map(|&(up, _)| (l * experts + up) as u32).collect();
        // Every read first, as `move_up`'s: past it nothing fails.
        let t0 = Instant::now();
        self.store.get(&ups)?;
        for &id in &ups {
            self.store.pin(id)?;
        }
        let t1 = Instant::now();
        // `moved_host` taken round in chunks (`Job::ring`).
        let ring = (self.moved_room / CHUNK).max(1);
        let kinds = match self.store.kinds.is_empty() {
            true => vec![],
            false => ups.iter().map(|&id| self.store.kinds[id as usize / experts]).collect(),
        };
        let (matrix, head, body) = (self.store.matrix_bytes(), self.store.format.head(), self.store.format.body());
        let mut plan = TradePlan { sources: pack_sources(&self.store, &ups), places: vec![], copies: vec![], counts: true, took: 0.0, matrix, head, body, kinds, cols: self.store.cols, ff: self.store.ff, arrive: vec![], failed: None };
        for (m, (&up, &(_, down))) in ups.iter().zip(pairs).enumerate() {
            let (down, k) = (l * experts + down, m % (ring * CHUNK));
            let slot = self.slot[down];
            plan.places.push(self.moved_out as usize + k * one);
            plan.copies.push((l, slot, k));
            plan.arrive.push((up, slot));
            self.slot[down] = NONE;
        }
        self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * experts..][..experts]));
        let copier = self.copier.as_ref().expect("moves that arrive late have the copy engine (`late_on`)");
        let into_vram = !copier.at.is_empty();
        let count = pairs.len();
        let chunks: Vec<Chunk> = (0..count)
            .step_by(CHUNK)
            .map(|a| {
                let moves = a..(a + CHUNK).min(count);
                let copies = &plan.copies[moves.clone()];
                Chunk {
                    regions: match into_vram {
                        true => vec![],
                        false => copies.iter().map(|&(l, slot, k)| (copier.moved, (k * one) as u64, copier.hot[l], slot as u64 * own as u64, own as u64)).collect(),
                    },
                    places: match into_vram {
                        true => copies.iter().map(|&(l, slot, _)| copier.at[l] + slot as usize * own).collect(),
                        false => vec![],
                    },
                    out: None,
                    moves,
                }
            })
            .collect();
        if self.late.mover.is_none() {
            let dma = self.gpu.dma.clone().expect("the copy engine (`late_on`)");
            self.late.mover = Some(Mover::new(dma, &self.late));
        }
        let late = &mut self.late;
        late.jobs += 1;
        let settles = late.settles.load(std::sync::atomic::Ordering::Relaxed) + 2;
        late.coming.push(Coming { ups: plan.arrive.clone(), at: late.runs, job: late.jobs, into_vram, batch: true, settles });
        let job = Job { plan, chunks, outs: vec![], id: late.jobs, go: 0, settles, alone: true, ring };
        let mover = late.mover.as_ref().expect("made above");
        mover.jobs.as_ref().expect("the mover takes jobs until it is dropped").send(job).expect("the moves' thread");
        self.stats.ssd += (t1 - t0).as_secs_f64();
        self.stats.cpu_experts += t1.elapsed().as_secs_f64();
        self.stats.moves += count;
        Ok(())
    }

    /// Whether RAM has the room for `more` experts that come late beside those on their way
    /// (`Late`): each holds its place in RAM until it arrives.
    fn late_room(&self, more: usize) -> bool {
        let lacking = (self.layers * self.experts).saturating_sub(self.in_vram);
        let coming: usize = self.late.coming.iter().map(|c| c.ups.len()).sum();
        self.store.slots >= lacking + coming + more + 2 * self.moved_room
    }

}

/// Whether a prompt's moves that wait for their layer arrive late (`move_up_late`) where the
/// moves do (`late_on`); KEYHOLE_LATE_PROMPTS=0 in the environment: they are made as before.
fn late_prompts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_LATE_PROMPTS").map_or(true, |v| v != "0"))
}
