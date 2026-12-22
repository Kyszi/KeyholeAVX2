//! A prompt in batches (`batch`): its pieces through the model, the experts read ahead, and
//! a long piece's experts on the GPU by expert (`Grouped`), through the scratch for those
//! VRAM does not hold.

use super::*;

/// Experts a batch's CPU part waits for at a time: it computes those while the SSD reads the next.
const CHUNK: usize = 16;

/// A batch reads ahead, of every position, the experts the next layer's router ranks first
/// on this layer's h′, this many; a long piece (`long`) more: its CPU has less to compute
/// while the SSD reads, so what is not asked for a layer ahead is waited for (the 1,354-token
/// code prompt: 123 tok/s with one, 145 with ten, of which 9% were read for nothing).
const GUESSES: usize = 1;
const LONG_GUESSES: usize = 10;

/// How a piece's positions' uses are counted (`Qwen4::pieces_touch`): each layer's experts by a task of the pool's, a
/// position at a time on the main thread (KEYHOLE_TOUCH=alone, as before), or both with every number compared
/// (KEYHOLE_TOUCH=check).
#[derive(Clone, Copy, PartialEq)]
enum Touch {
    Tasks,
    Alone,
    Check,
}

fn touch_way() -> Touch {
    static WAY: std::sync::OnceLock<Touch> = std::sync::OnceLock::new();
    *WAY.get_or_init(|| match std::env::var("KEYHOLE_TOUCH").as_deref() {
        Ok("alone") => Touch::Alone,
        Ok("check") => Touch::Check,
        _ => Touch::Tasks,
    })
}

/// With KEYHOLE_TIMELINE=L (and KEYHOLE_TIMES), the moments of layer L and of the next layer's
/// first submission of every piece or pair on the CPU's clock (`moment`), which `piece_times`
/// prints beside the GPU's stamps of that layer: who waits for whom inside a layer.
fn timeline() -> Option<usize> {
    static AT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *AT.get_or_init(|| std::env::var("KEYHOLE_TIMELINE").ok().and_then(|v| v.parse().ok()))
}

thread_local! {
    static LINE: std::cell::RefCell<Vec<(usize, usize, &'static str, Instant)>> = const { std::cell::RefCell::new(vec![]) };
}

/// Notes the moment `what` of run `who`'s layer `l` (`timeline`).
fn moment(l: usize, who: usize, what: &'static str) {
    if timeline().is_some() {
        LINE.with(|line| line.borrow_mut().push((who, l, what, Instant::now())));
    }
}

/// The GPU's moments of a piece or pair (`gpu_moment`): their places on the GPU's clock, and
/// each one's run, layer and name.
const GPU_MOMENTS: u32 = 4096;
thread_local! {
    static GPU_LINE: std::cell::RefCell<(Option<vk::QueryPool>, Vec<(usize, usize, &'static str)>)> = const { std::cell::RefCell::new((None, vec![])) };
    /// With KEYHOLE_TIMELINE, of each run of a piece or pair, summed over its layers: the experts
    /// its CPU computed and their (expert, position) pairs, those its scratch took and theirs.
    static COUNTED: std::cell::RefCell<[[usize; 4]; 2]> = const { std::cell::RefCell::new([[0; 4]; 2]) };
}

/// With KEYHOLE_TIMES=3, each kernel of a piece's layers up to their picks runs in a compute pass of its own with the
/// GPU's clock after it (encode.rs `Timed`): `piece_times` sums them by kernel, and the read's end says where those
/// layers' time went by kind, by kernel and by layer (`kinds_report`). The passes and stamps add some time of their own.
fn kinds_timed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("KEYHOLE_TIMES").is_ok_and(|v| v == "3"))
}

/// The places of `Kinds`'s pools: a run's layers, each its start and its kernels.
const KIND_PLACES: usize = 40 * 192;

/// `kinds_timed`'s record: each run of a pair's (A, B) pool and the kernel and layer each of its places stamped after
/// (usize::MAX: a layer's start); summed over the read, each kernel's seconds and each layer's, and the positions the
/// timed layers ran (a layer's positions once).
#[derive(Default)]
struct Kinds {
    pools: [Option<vk::QueryPool>; 2],
    names: [Vec<(usize, usize)>; 2],
    kernels: Vec<f64>,
    layers: Vec<f64>,
    positions: usize,
}

thread_local! {
    static KINDS: std::cell::RefCell<Kinds> = std::cell::RefCell::new(Kinds::default());
}

/// Whether a long read's pieces write their CPU sums straight into VRAM the CPU writes (`Qwen4::piece_bar`), where a
/// step's CPU part writes its own (`Qwen4::cpu_bar`), and a pair's second piece has a sum of its own there (pairs.rs
/// `Pair::cpu_in`): the GPU then copies none, where each piece-layer's copy of the sum through wgpu's queue took the GPU
/// some 0.7 to 1.0 ms at 2,048 positions. KEYHOLE_PIECE_BAR=0: through the queue, as before.
pub(super) fn piece_bar_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_PIECE_BAR").is_none_or(|v| v != "0"))
}

/// A long piece's h′ to the CPU into RAM it caches, mapped for the program's life (`Qwen4::long_x`), which the CPU's
/// experts read where it is: through a staging buffer the CPU copied it out first, some 1 ms of each piece-layer at 2,048
/// positions. [run of a pair]: the buffer and its address. (The copy engine, from VRAM, took the GPU's queue as long as its
/// copy into RAM: docs/negative-results.md.)
pub(super) struct LongX {
    pub(super) host: [(Buffer, usize); 2],
}

/// Whether a piece's layer leaves out the next layer's guesses where RAM holds every expert of that layer that VRAM lacks
/// (`Qwen4::guess_needed`): nothing would be read ahead by them. KEYHOLE_GUESS_ALL=1: every layer's, as before.
fn guess_skip_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_GUESS_ALL").is_none_or(|v| v != "1"))
}

/// Whether a long piece's h′ goes into RAM the CPU reads it from (`LongX`). KEYHOLE_LONG_X=0: through a staging buffer,
/// as before.
pub(super) fn long_x_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_LONG_X").is_none_or(|v| v != "0"))
}

/// The first `to.len()` 4-byte words of `back` into `to`, bytes as they are (a GPU's buffer and
/// this machine are both little-endian: what `from_le_bytes` gives).
fn copy_words<T: Copy>(back: &[u8], to: &mut [T]) {
    assert!(std::mem::size_of::<T>() == 4 && back.len() >= 4 * to.len(), "4-byte words, as many as asked");
    // Safety: `to` is `to.len()` words of plain 4 bytes (u32 or f32), `back` has at least as many bytes.
    unsafe { std::ptr::copy_nonoverlapping(back.as_ptr(), to.as_mut_ptr() as *mut u8, 4 * to.len()) }
}

/// Gate, up and down by expert for pieces of `from` positions and more, where they take other kernels than shorter ones, on
/// the same bind groups: the card's matrix units' (crate::mma), or where the shorter pieces' are in shapes that a long
/// one's full columns are slower in, those as built (kquant_reads `Asked::built`) or kquant_many's for such columns
/// (kquant_many::LONG).
pub(super) struct LongParts {
    pub(super) from: usize,
    pub(super) parts: Vec<[usize; 3]>, // [layer]
    pub(super) column: [usize; 2],     // most pairs a column of workgroups takes: of gate and up, of down
    pub(super) tiles: [[u32; 2]; 2],
}

/// What a long batch's experts on the GPU need (`grouped`): the kernels (k::experts_many for
/// gate, up and down, many_act, many_sum), their runs on a layer's VRAM experts and on the
/// scratch, their tables, and how much fits. The scratch and the pairs' results are in buffers
/// of the mixers that nothing else uses between a layer's router and the next layer.
pub(super) struct Grouped {
    pub(super) kernels: [usize; 5],          // gate, up, down, the activation, the sum
    pub(super) parts: Vec<[usize; 3]>,       // [layer]: its gate's, up's and down's kernels (of K-quants by the layer's packings)
    pub(super) hot: Vec<[BindGroup; 3]>,     // [layer]: gate, up and down on the layer's VRAM experts
    pub(super) scratch: Vec<[BindGroup; 3]>, // [layer]: the same on the experts sent to the scratch
    /// [layer]: the same on the indexer's scores (`big`), where the GPU lays a long piece's
    /// scratch out from RAM all at once (`scratch_plan`).
    pub(super) scratch_big: Vec<[BindGroup; 3]>,
    /// The indexer's scores, and the experts they hold: a layer's attention writes them before it
    /// reads them, and nothing else uses them, so between a run's picks and its next layer they
    /// hold its scratch's experts, every round of them in places of their own (`scratch_plan`).
    /// Of their rows only the batch's own part (LEND_FROM positions), whatever lends the rest.
    pub(super) big: Buffer,
    pub(super) big_slots: usize,
    pub(super) act: BindGroup,
    pub(super) sum: BindGroup,
    pub(super) columns: Buffer,      // [column of workgroups]: its expert's first word (or vec4, `unit`), its first pair, its pairs, 0
    /// Down's columns, where they take another number of pairs than gate's and up's (`column`); else the same buffer.
    pub(super) columns_down: Buffer,
    pub(super) xrow: Buffer,         // [pair]: its position
    pub(super) take: Buffer,         // [position][used]: the pair of that pick, or NONE
    pub(super) tiles: [[u32; 2]; 2], // a product's workgroups for all the rows in y and z: of gate and up, of down
    pub(super) unit: u32,            // a slot's first word (IQ4_NL, Q8_0) or vec4 (K-quants, kquant_kernels::experts_many) in the scratch
    pub(super) units_of: Vec<u32>,   // [layer]: the same in its VRAM buffer, whose slots are its own (`Qwen4::ones`)
    pub(super) column: [usize; 2],   // most pairs a column of workgroups takes: of gate and up, of down
    pub(super) long: Option<LongParts>,
    /// The least piece whose experts go by expert, alone and in a pair (BY_EXPERT_FROM, or KQ_BY_EXPERT_FROM where the
    /// kernels have a copy of their work for columns of few pairs).
    pub(super) short_from: [usize; 2],
    /// What the balance prices a GPU pair at where the experts by expert's kernels set it (kquant_many::PAIR_MS), ms.
    pub(super) pair_price: Option<f64>,
    /// A round of pairs holds every pair of its positions, so that a position's experts are
    /// added in the order of its picks in one run of the sum, as a step adds them (K-quants'
    /// kernels); otherwise rounds of `room` pairs by expert, whatever their positions (qwen4exp's).
    pub(super) whole: bool,
    pub(super) room: usize,     // pairs at a time: what the buffer of their outputs holds
    pub(super) slots: usize,    // experts the scratch holds
    pub(super) to: Buffer,      // the scratch
    pub(super) sums: Buffer,    // moe_gpu: [position][d], every position's sum of the experts the GPU computes
    /// The scratch's way in: two buffers in RAM, each as large as the scratch, that the experts
    /// are packed into and the GPU copies from, taken in turn; an event the GPU sets once it
    /// has copied one, and whether that copy was ever asked for.
    pub(super) from: [(Buffer, *mut u8, vk::Event, bool); 2],
    /// The same two as the copy engine takes them: an expert in RAM the GPU does not reach goes there as the
    /// file has it, and from there with the copy engine's others (`scratch_plan`, `staged_raw`).
    pub(super) from_raw: [vk::Buffer; 2],
    pub(super) rounds: usize, // how many times the scratch was filled
    /// Of a piece's first half (`Joint`), the layer's rounds of the scratch: their experts and the
    /// memory of `from` each was packed into, which its second half copies from where it is intact.
    pub(super) packed: Vec<(Vec<u32>, usize)>,
    /// Where the experts are IQ4_NL or Q8_0: the kernel of a short piece's gate, up and activation
    /// by expert (qwen4_kernels::experts_in_by_expert) and its bindings on each layer's VRAM experts.
    pub(super) short_in: Option<(usize, Vec<BindGroup>)>,
    /// Where the load holds a second set of kernel shapes whose experts by expert are other kernels (crate::tune,
    /// twin.rs): theirs, which `swap` puts in the place of these.
    pub(super) alt: Option<Box<Shaped>>,
}

/// The experts by expert's kernels of one set of shapes, and how they run: those of `Grouped` that a second set of
/// shapes may have otherwise (kquant_many's shapes).
pub(super) struct Shaped {
    pub(super) parts: Vec<[usize; 3]>,
    pub(super) hot: Vec<[BindGroup; 3]>,
    pub(super) scratch: Vec<[BindGroup; 3]>,
    pub(super) scratch_big: Vec<[BindGroup; 3]>,
    pub(super) tiles: [[u32; 2]; 2],
    pub(super) column: [usize; 2],
    pub(super) long: Option<LongParts>,
}

impl Grouped {
    /// The other set's experts by expert in the place of these, where the load holds two sets whose kernels differ
    /// (`Qwen4::use_shapes`).
    pub(super) fn swap(&mut self) {
        if let Some(alt) = self.alt.as_mut() {
            std::mem::swap(&mut self.parts, &mut alt.parts);
            std::mem::swap(&mut self.hot, &mut alt.hot);
            std::mem::swap(&mut self.scratch, &mut alt.scratch);
            std::mem::swap(&mut self.scratch_big, &mut alt.scratch_big);
            std::mem::swap(&mut self.tiles, &mut alt.tiles);
            std::mem::swap(&mut self.column, &mut alt.column);
            std::mem::swap(&mut self.long, &mut alt.long);
        }
    }
}

/// Where `grouped` finds the weights of the experts it computes: the layer's VRAM buffer, the
/// scratch, or the indexer's scores (`Grouped::big`).
#[derive(Clone, Copy, PartialEq)]
enum On {
    Hot,
    Scratch,
    Big,
}

/// A long piece's scratch for a layer, laid out by the GPU from RAM before the layer's VRAM
/// experts (`scratch_plan`): the experts RAM holds, the most picked first, each in its round's
/// place among the indexer's scores; those still to be read; and which go through the scratch.
pub(super) struct Plan {
    there: Vec<usize>,
    late: Vec<usize>,
    sent: Vec<bool>,
    cpu: Vec<usize>, // VRAM's experts the CPU computes instead (`scratch_choice`)
}

/// What a long piece's experts cost where they go, in ms (`Qwen4::scratch_choice`), as the reference PC
/// computes Qwen4-35B-A3B's at a full context's load (results/qwen-read.md, "A read's experts where the
/// GPU and the CPU each have the time"): on the CPU an expert and each of its pairs (the time of
/// `cpu_layer`'s products over a layer's experts, fitted to two splits of each file: IQ4_NL 13.6 to
/// 20.4 ms for 125 to 149 experts and 1,134 to 1,777 pairs, the K-quants 10.2 to 16.7 ms for 115 to
/// 150 and 859 to 1,735), on the GPU a pair of the experts by expert (0.68 to 0.71 us, 1.12 to 1.15).
/// The K-quants' CPU prices are UD-IQ4_XS's (`KQ_PRICED_BYTES`), and a layer whose expert takes more
/// bytes is priced that much higher (`Qwen4::balance`): UD-Q5_K_M's experts of 2,301,952 bytes took
/// the CPU 0.022 ms an expert and 0.0106 a pair (or 0.0119 a pair at 0.012 an expert, the byte's
/// price), where UD-IQ4_XS's prices said 0.009 and 0.0088, so the CPU, a pair's bound on a session's
/// text there, was given experts the scratch would have taken (results/qwen-read.md, "UD-Q5_K_M's
/// long read: the scratch from RAM and the balance").
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Balance {
    pub(super) cpu_expert: f64,
    pub(super) cpu_pair: f64,
    pub(super) gpu_pair: f64,
}

/// KEYHOLE_BALANCE_PRICES=CPU_EXPERT,CPU_PAIR,GPU_PAIR[,UP[,LAID[,BESIDE]]], in ms: `Balance`'s prices
/// and BALANCE_UP's, BALANCE_LAID's and BALANCE_BESIDE's for the PC the engine runs on, where the
/// built-in ones are the reference PC's (an RX 7900 GRE beside a CPU with AVX-512). A K-quant file's
/// CPU prices are an expert of UD-IQ4_XS's bytes, scaled by each layer's as the built-in ones
/// (`Qwen4::balance`). With KEYHOLE_TIMES each piece prints what the balance priced its layers at and
/// how many experts and pairs the CPU took, beside what the CPU measured, to fit them by. Unset: the
/// reference PC's, as before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Prices {
    pub(super) balance: Balance,
    pub(super) up: Option<f64>,
    pub(super) laid: Option<f64>,
    pub(super) beside: Option<f64>,
}

/// KEYHOLE_BALANCE_PRICES's value (`Prices`): three to six numbers, none negative; None otherwise.
pub(super) fn prices_asked(v: &str) -> Option<Prices> {
    let n: Vec<f64> = v.split(',').map(|s| s.trim().parse::<f64>()).collect::<Result<_, _>>().ok()?;
    if !(3..=6).contains(&n.len()) || n.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return None;
    }
    Some(Prices { balance: Balance { cpu_expert: n[0], cpu_pair: n[1], gpu_pair: n[2] }, up: n.get(3).copied(), laid: n.get(4).copied(), beside: n.get(5).copied() })
}

/// The prices KEYHOLE_BALANCE_PRICES gives (`Prices`); a value that does not parse is said once and
/// left out.
fn prices() -> Option<Prices> {
    static SET: std::sync::OnceLock<Option<Prices>> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var("KEYHOLE_BALANCE_PRICES").ok()?;
        let p = prices_asked(&v);
        if p.is_none() {
            eprintln!("KEYHOLE_BALANCE_PRICES={v}: not three to six numbers of ms (CPU_EXPERT,CPU_PAIR,GPU_PAIR[,UP[,LAID[,BESIDE]]]); the built-in prices");
        }
        p
    })
}
fn balance_laid() -> f64 {
    prices().and_then(|p| p.laid).unwrap_or(BALANCE_LAID)
}
fn balance_beside() -> f64 {
    prices().and_then(|p| p.beside).unwrap_or(BALANCE_BESIDE)
}

/// What the balance predicts a long piece's layer costs each side, in ms (`scratch_choice`): the CPU
/// its RAM experts (`picks`: how many positions picked each), the GPU the other piece's layer up to its
/// picks (`up` a position of its `other`), the VRAM experts' `vram` pairs, less what the CPU does
/// besides its experts for each of the piece's `positions`.
pub(super) fn priced(b: Balance, up: f64, beside: f64, picks: &[usize], vram: usize, other: usize, positions: usize) -> (f64, f64) {
    let cpu: f64 = picks.iter().map(|&n| b.cpu_expert + b.cpu_pair * n as f64).sum();
    (cpu, up * other as f64 + b.gpu_pair * vram as f64 - beside * positions as f64)
}

/// How many of RAM's experts (`picks`, the most picked first) the scratch takes, at most `most`: one
/// after another while the CPU's predicted time is longer than the GPU's, each moving its price from
/// the CPU to the GPU, laid out (`laid`) and computed there. Returns them and the two times after.
pub(super) fn balanced(b: Balance, laid: f64, picks: &[usize], most: usize, mut cpu: f64, mut gpu: f64) -> (usize, f64, f64) {
    let mut k = 0;
    while k < picks.len().min(most) && cpu > gpu {
        let n = picks[k] as f64;
        (cpu, gpu) = (cpu - b.cpu_expert - b.cpu_pair * n, gpu + laid + b.gpu_pair * n);
        k += 1;
    }
    (k, cpu, gpu)
}

thread_local! {
    /// With KEYHOLE_TIMES, per piece of a pair (A, B): the balance's choices summed over its layers
    /// (`scratch_choice`): calls; the CPU's and the GPU's predicted ms; the experts of RAM the CPU kept
    /// and their pairs; the scratch's; VRAM's experts lent to the CPU and their pairs. Printed and
    /// emptied by `piece_times`.
    static PRICED: std::cell::RefCell<[[f64; 9]; 2]> = const { std::cell::RefCell::new([[0.0; 9]; 2]) };
}

/// What the GPU does while a long piece of a pair has its CPU experts computed, besides its experts
/// (`scratch_choice`), in ms: the other piece's layer up to its picks, a position of it (15.0 to 17.1
/// us at 4,000 to 10,000 positions of context), and as much more for each 1,000 positions of context
/// (17.0 us at 4,000 to 19.1 at 96,000 on UD-IQ4_XS); each expert the scratch takes, laid out and its
/// share of the rounds. And what the CPU does besides its experts, a position of the piece (its picks
/// read back, the moves, the GPU's experts submitted, the sum written: 3.5 to 8 ms a piece of 1,024).
const BALANCE_UP: f64 = 0.016;
const BALANCE_DEPTH: f64 = 0.000023;
const BALANCE_LAID: f64 = 0.010;
const BALANCE_BESIDE: f64 = 0.005;
/// BALANCE_UP where the other piece's delta rule goes by chunks (`delta_chunk_from`): its layer up to
/// its picks took 8.98 us a position early in a read of 50,000 tokens at a full context's load and
/// 9.57 at 48,000 positions, on UD-IQ4_XS and UD-Q5_K_M alike, where BALANCE_UP and BALANCE_DEPTH
/// say 16.1 and 17.1 (results/qwen-read.md, "A long piece's delta rule by chunks"): priced so high,
/// the CPU was given experts the GPU would have finished sooner, and the pair waited for it.
const BALANCE_UP_CHUNKED: f64 = 0.0088;
/// The bytes of the expert whose CPU the K-quants' prices of `Balance` are: UD-IQ4_XS's.
const KQ_PRICED_BYTES: f64 = 1_703_936.0;

/// What the GPU's layer up to its picks costs a position of the other piece, at no context
/// (`BALANCE_UP`, `BALANCE_UP_CHUNKED`). KEYHOLE_BALANCE_UP=MS: MS for both.
fn balance_up(other: usize) -> f64 {
    static UP: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    let set = *UP.get_or_init(|| std::env::var("KEYHOLE_BALANCE_UP").ok().and_then(|v| v.parse().ok()));
    set.or_else(|| prices().and_then(|p| p.up)).unwrap_or(if super::delta_chunk_from().is_some_and(|from| other >= from) { BALANCE_UP_CHUNKED } else { BALANCE_UP })
}
/// What the CPU's predicted time is left short of the GPU's where it takes VRAM's experts (ms): a
/// misjudged expert there makes the CPU the bound, where the GPU was. KEYHOLE_BALANCE_SLACK=MS sets
/// another; a negative one gives the CPU every VRAM expert RAM holds whatever the scratch takes,
/// a check of that path (`verify ... --batch 23 --long 1`).
fn balance_slack() -> f64 {
    static SLACK: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *SLACK.get_or_init(|| std::env::var("KEYHOLE_BALANCE_SLACK").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0))
}

/// What an expert's place in VRAM is worth to a batch's piece of `positions` (`piece`'s trades,
/// tiers::bulk): how many of them picked it, and before any of that the tokens written with it
/// (module documentation): one written use leads every count of picks by more than tiers::LEAD.
/// tiers::bulk compares as f32, so written uses count as far as every score stays exact there
/// (below 2^24: 8,000 uses for a piece of 2,048). The one place to change if what VRAM should
/// hold while the model writes comes to be ranked otherwise.
pub(super) fn standing(written: u32, picked: usize, positions: usize) -> usize {
    let step = positions + 1 + tiers::LEAD as usize;
    (written as usize).min((1 << 24) / step - 1) * step + picked
}

/// Whether a piece's trades leave the experts that written tokens used where they are (`layer_experts`): yes
/// unless KEYHOLE_WRITTEN is `rank` (ranked first by their written uses, `standing`, as before) or 0 (the
/// piece's picks alone). Ranked, a piece's trades moved an expert written more often into VRAM over one
/// written less often, whatever the piece picked: once a session had written, the first piece of a read after
/// a reply put back what the reply's own moves (by the uses lately, `tiers::Recent`) had put out, some 800 to
/// 1,900 experts a read, each packed, copied and its leaver read from the drive again, and the pieces after
/// it moved nothing. Kept in place, a read after a reply moves none of them and the reply after it starts
/// from what the one before left (results/qwen-read.md, "A session's reads after its replies").
fn written_keep() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("KEYHOLE_WRITTEN").map_or(true, |v| v != "rank"))
}

/// The picks an expert out of VRAM must lead one in it by for a piece's trade, where the piece trades by its
/// picks (`written_keep`): a 64th of the piece's positions, 16 for a piece of 1,024, and tiers::LEAD (2) at
/// least, which is what a piece of 191 positions or fewer keeps; KEYHOLE_PICKS_LEAD=N: N for every piece (2: as
/// before). A move costs its packing, its copy and, for the one that leaves, a read from the drive when it is
/// next picked; with a lead of 2 a read of a session's 103,003 tokens in pieces of 1,024 made 116,008 moves and
/// waited 10.1 s for the drive, with 16 56,244 and 2.2 s, and took 94.3 s for 103.9 (32: 95.6 s; 64: 97.5 s;
/// results/qwen-read.md, "A session's reads after its replies").
fn picks_lead(positions: usize) -> f32 {
    static SET: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    SET.get_or_init(|| std::env::var("KEYHOLE_PICKS_LEAD").ok().and_then(|v| v.parse().ok())).unwrap_or(((positions / 64) as f32).max(tiers::LEAD))
}

/// Whether a long piece's scratch experts in RAM the GPU does not reach go through the copy engine as the file
/// has them (`scratch_plan`): yes unless KEYHOLE_SCRATCH_RAW=0 (packed over the threads and copied in the queue's
/// line, as before).
fn staged_raw() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_SCRATCH_RAW").map_or(true, |v| v != "0"))
}

/// A piece on its way through the layers (`piece`), or one of a pair's two (`pair`).
pub(super) struct Part {
    pub(super) who: usize,   // 0: on the run's buffers; 1: a pair's second piece, on its own where it has them (`Pair`)
    pub(super) pos: usize,   // its first position
    pub(super) count: usize, // its positions
    pub(super) first: usize, // its first position among the call's, in `routed`, `inputs` and the record
    /// The positions of the piece whose choices it makes: its own, or of a piece that goes as a
    /// pair of its halves and trades (`Joint`), the whole's.
    pub(super) whole: usize,
    /// Of a pair of long pieces, the other's positions: the GPU runs its layer while this piece's
    /// CPU experts are computed (`scratch_choice`). 0 for a piece alone and a piece's halves.
    pub(super) other: usize,
    embedding: Vec<f32>,     // its rows for the first layer, and for the n-gram layer (E)
    ngram: Vec<f32>,
    pub(super) rows_due: bool, // its n-gram rows are still on their way (`rows_due`)
    x: Vec<f32>,         // [position][d]: h′ of the layer
    xin: Option<(usize, usize)>, // or where the GPU copied it in RAM (`LongX`): its address and floats
    guessing: bool,      // the layer's guesses for the next were made (`Qwen4::guess_needed`)
    guesses: [usize; 2], // with KEYHOLE_TIMES: the layers whose guesses were left out, and of them those made late
    pub(super) picks: Vec<u32>, // [position][3 used]: the layer's picks, their weights, the wanted
    sums: Vec<f32>,      // [position][d]: the CPU's experts' sum
    guessed: Vec<u32>,   // what the layer before read ahead for this one
    laps: [f64; 10],     // with KEYHOLE_TIMES: where its layers spend their time, and the VRAM experts' pairs
    split: [f64; 2],     // of the CPU's experts (laps[6]): its waits for the drive, and `settle`
    moved: [usize; 3],   // with KEYHOLE_TIMES: its moves before its layers' experts, after them, and their bytes
    since: Instant,      // when its layer before was done
}

impl Part {
    /// h′ of the layer: where the GPU copied it in RAM (`LongX`), or the CPU's copy.
    fn h(&self) -> &[f32] {
        match self.xin {
            // Safety: the run's RAM of `LongX`, mapped for the program's life, which only the GPU's copy writes, done
            // before the CPU reads it, and again only once the run's next layer is submitted.
            Some((at, n)) => unsafe { std::slice::from_raw_parts(at as *const f32, n) },
            None => &self.x,
        }
    }
}

/// A piece that trades and goes as a pair of its halves (`Qwen4::halves`): a layer's choices are
/// made once, by the whole piece's picks, as the piece alone makes them. Both halves' picks are in
/// hand before the first half's experts; the first half chooses (the moves before the experts and
/// after them, the experts the scratch takes, those of them still to be read) and the second takes
/// its choices; a long piece's VRAM experts and scratch go in the whole piece's rounds, each half
/// its own pairs of each (`grouped`). So every position's experts are computed where the piece
/// alone computes them and added in the same order, and the moves after the layer are made once
/// the second half is done with it, as the piece's are once it is.
pub(super) struct Joint {
    pub(super) uses: Vec<usize>, // how many of the whole's positions picked each expert
    pub(super) picks: Vec<u32>,  // the whole's picks, [position][3 used]: the first half's, then the second's
    pub(super) split: usize,     // the second half's first position in the whole
    pub(super) made: Option<Made>,
}

/// What a piece's first half chose of a layer for both (`Joint`): whether experts moved before its
/// experts, the moves left for after the layer, the experts the scratch takes, and those of them
/// that were still to be read.
pub(super) struct Made {
    moved: bool,
    later: Vec<(usize, usize)>,
    sent: Vec<bool>,
    late: Vec<usize>,
}

/// The least piece shorter than `long` whose VRAM experts go by expert (`Qwen4::by_expert`). On
/// UD-IQ4_XS, the first 1,200 tokens of the wiki text read in pieces of S (halves from 32 as a
/// prompt goes) took by expert 357.41 tok/s for 516.06 by position at S = 28 (rounds of 112 pairs:
/// a short batch's room), 488.80 for 570.93 at 64 (halves of 32), 580.30 for 572.40 at 100 (halves
/// of 50), 675.57 for 561.37 at 150, 798.32 for 524.19 at 300 and 876.95 for 528.29 at 500.
/// KEYHOLE_BY_EXPERT_FROM=N: from N positions (0: none, by position as before).
pub(super) const BY_EXPERT_FROM: usize = 64;

/// The same where the experts by expert are kquant_many's with a copy of their work for columns of few pairs: of a piece
/// alone, and of one of a pair's two. The same 1,200 tokens on UD-IQ4_XS, by expert for by position: in pieces of 24, each
/// alone, 558.87 tok/s for 600.41; in halves of 16 564.74 for 569.22, of 20 611.31 for 605.87, of 24 695.58 for 663.14, of
/// 32 848.49 for 729.82.
pub(super) const KQ_BY_EXPERT_FROM: [usize; 2] = [32, 24];

/// KEYHOLE_BY_EXPERT_FROM's, where it is set.
fn by_expert_asked() -> Option<usize> {
    static FROM: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| std::env::var("KEYHOLE_BY_EXPERT_FROM").ok().and_then(|v| v.parse().ok()))
}

/// Whether a piece that trades goes as a pair of its halves (`Joint`). `units`: it is a long piece whose
/// products take the card's matrix units; such a piece goes alone. As halves, both halves' picks are waited
/// for before the first half's experts and the CPU computes the layer's experts once for each half, which
/// paid while a lone piece's layer up to its picks was slow (21.7 ms for a piece of 757 before the units,
/// with the card's clock slowed by its wait; results/qwen4-35b.md); with the units and the card kept busy
/// (`Busy`), a session's reads of 512 to 1,023 tokens took 13.9% less time alone on UD-Q5_K_M and 18.8% on
/// UD-IQ4_XS (results/qwen-read.md, "A long piece that trades goes alone"). A shorter piece that trades
/// (256 to 511 positions) keeps its halves. KEYHOLE_TRADING_HALVES=1: every piece that trades as halves, as
/// before; 0: none.
pub(super) fn trading_halves(units: bool) -> bool {
    static SET: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    SET.get_or_init(|| std::env::var("KEYHOLE_TRADING_HALVES").ok().map(|v| v != "0")).unwrap_or(!units)
}

/// How a run's layer makes RAM's room once its experts are computed (`layer_experts`).
pub(super) enum Settle {
    Alone,
    /// A pair's first piece: its moves only, and what it used kept for the second.
    First,
    /// A pair's second: RAM's room by what both used.
    Second(FirstUsed),
}

/// A run's layer whose experts are computed and whose RAM's room is still to be made
/// (`layer_settle`): the layer, how many moves it made before its experts, those left for after
/// them, the experts its CPU computed, those its scratch took, how many positions picked each
/// expert, how its room is made, what it read ahead for the next layer, and whether it is long.
pub(super) struct Settling {
    l: usize,
    moved: usize,
    later: Vec<(usize, usize)>,
    ids: Vec<u32>,
    sent: Vec<bool>,
    uses: Vec<usize>,
    with: Settle,
    ahead: Vec<u32>,
    long: bool,
}

/// Whether RAM's room after a layer is made before the next layer is submitted, as it was
/// (KEYHOLE_SETTLE_FIRST=1, to compare), rather than after it (`layer_settle`).
pub(super) fn settle_first() -> bool {
    static FIRST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FIRST.get_or_init(|| std::env::var("KEYHOLE_SETTLE_FIRST").is_ok_and(|v| v == "1"))
}

/// What a pair's first piece used of a layer: how many of its positions picked each expert,
/// the experts its CPU computed, those its scratch took, those its moves sent back to RAM, and
/// what was read ahead for it.
pub(super) struct FirstUsed {
    uses: Vec<usize>,
    ids: Vec<u32>,
    sent: Vec<bool>,
    left: Vec<u32>,
    guessed: Vec<u32>,
    joint: bool, // the first half of a piece that trades (`Joint`)
}

/// `Qwen4::gpu_moment` where parts of the model are borrowed: with `timed` (KEYHOLE_TIMES) and
/// KEYHOLE_TIMELINE, the GPU writes its clock at this point of `enc`.
fn gpu_mark(gpu: &Gpu, timed: bool, enc: &mut wgpu::CommandEncoder, l: usize, who: usize, what: &'static str) {
    if timeline().is_none() || !timed {
        return;
    }
    GPU_LINE.with(|line| {
        let mut line = line.borrow_mut();
        let pool = *line.0.get_or_insert_with(|| gpu.stamps(GPU_MOMENTS));
        let index = line.1.len() as u32;
        if index < GPU_MOMENTS {
            gpu.stamp(enc, pool, index, (index == 0).then_some(GPU_MOMENTS));
            line.1.push((who, l, what));
        }
    });
}

impl Qwen4 {
    /// With KEYHOLE_TIMELINE, the GPU writes its clock at this point of `enc` once all before it
    /// is done (`timeline`): the moment `what` of run `who`'s layer `l`.
    fn gpu_moment(&self, enc: &mut wgpu::CommandEncoder, l: usize, who: usize, what: &'static str) {
        gpu_mark(&self.gpu, self.times.is_some(), enc, l, who, what);
    }

    /// `gpu_moment` in a submission of its own.
    fn gpu_moment_alone(&self, l: usize, who: usize, what: &'static str) {
        if timeline().is_some() && self.times.is_some() {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            self.gpu_moment(&mut enc, l, who, what);
            self.gpu.submit([enc.finish()]);
        }
    }

    /// Runs `tokens` through the model from the current position on, `batch_max` at a time
    /// (module documentation), and returns the logits after the last, or with `all` after every
    /// one ([position][vocab]): the server's call for a prompt. `routed` is then
    /// [position][layer][used], and with `record`, `inputs` and `mixed` [position][layer][d].
    pub fn batch(&mut self, tokens: &[u32], all: bool) -> io::Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        // What a caller can send wrong is refused before anything changes.
        self.fits(tokens)?;
        let entered = Instant::now(); // with KEYHOLE_TIMES, the read's parts (the line at the end)
        // The first run's n-gram rows, on their way while what follows makes ready for it.
        if early() {
            let (first, cut) = self.first_rows(tokens);
            self.rows_ahead_of(Next { tokens: &tokens[..first], cut });
        }
        (self.scratch_read(0), self.scratch_read(1)); // what the GPU has read of the batch before frees its slots
        // The moves a pass left to the next one's first draft step (`moves_made`), by its own picks,
        // before a piece's picks take their place in `routed`.
        self.moves_made()?;
        self.copied(); // copies a pass left on the copy engine (`moves_dma`), which its run would have waited for
        // With KEYHOLE_TURNS, where the tokens written since the last prompt found their experts.
        // Never waiting, also the share of their picks that the mode stood in for (wanted, not
        // held and not waited for): how approximate the replies were. The line's beginning is
        // read by the app (app/host/status.mjs): append, do not change it.
        let [written, vram, ram, ssd, stood, passes, made, kept] = std::mem::take(&mut self.turn);
        // Of those drafts, the ones copied from the context and kept since the last prompt (lookup.rs).
        let copied = self.lookup.as_mut().map(|lookup| {
            let [now, then] = [lookup.counts, std::mem::replace(&mut lookup.told, lookup.counts)];
            (now[2] - then[2], now[3] - then[3])
        });
        if written > 0 && std::env::var_os("KEYHOLE_TURNS").is_some() {
            let share = |n: usize| 100.0 * n as f64 / (vram + ram + ssd).max(1) as f64;
            let stood = if self.no_wait { format!("; {:.1}% stood in for", share(stood)) } else { String::new() };
            // With the head: the passes that wrote them, and of the drafts those checked, the ones that were the text.
            let drafted = match (passes > 0, copied) {
                (true, Some((copies, stayed))) => format!("; {passes} passes, {made} drafts made, {kept} kept; of them {copies} copied from the context, {stayed} kept"),
                (true, None) => format!("; {passes} passes, {made} drafts made, {kept} kept"),
                _ => String::new(),
            };
            // Where the head's list grows (draft.rs `Seen`): the context's tokens it holds, and how often they left it for room.
            let seen = self.head.as_ref().and_then(|head| head.seen.as_ref().zip(head.list.as_ref())).filter(|_| passes > 0);
            let listed = seen.map_or(String::new(), |(seen, list)| format!("; the head's list holds {} of the context's tokens (renewed {} times)", list.len() - seen.fixed, seen.anew));
            eprintln!("  the {written} tokens written before this prompt: VRAM {:.1}%, RAM {:.1}%, SSD {:.1}% of their picks{stood}{drafted}{listed}", share(vram), share(ram), share(ssd));
        }
        // With KEYHOLE_TIMES, where all the tokens written so far spent their time: `run` says
        // it at its end, a server here, before each prompt after the first. The runs' own records
        // (the hand-off's, the draft steps') are of the reply just written, and go after it.
        let accounted = Instant::now();
        if let Some(times) = self.times.as_mut().filter(|times| times.tokens > 0) {
            times.report(self.layers);
            times.forget_runs();
            times.left = None; // a prompt is not the caller's time between two written tokens
        }
        let accounted = accounted.elapsed().as_secs_f64();
        self.switch_on()?; // never waiting, what `restart` goes back to is what the mode found
        self.begin()?;
        let (mut in_pieces, mut in_head, begun) = (0.0, 0.0, Instant::now());
        let start = self.pos;
        let (mut logits, mut routed, mut inputs, mut mixed) = (vec![], vec![], vec![], vec![]);
        // Pieces as long as the buffers hold, and with `record` as the record buffer holds, a lone one
        // and a short last one cut into a pair (`pieces`). A short one goes as a step does
        // (`step_inner`): a piece pays some 24 ms of hand-offs that a step does not (48 round trips
        // of a layer).
        let runs: Vec<&[u32]> = pieces(tokens, self.most(), self.pair_from());
        // The tokens the caller's next call starts with (`batch_next`), whose n-gram rows this
        // call's last piece reads ahead.
        let hinted = self.ngram_reader().hinted();
        let (mut next, mut taken) = (0, 0);
        while next < runs.len() {
            // Two pieces as a pair (`pair`, KEYHOLE_PAIRS) where both are long, or a piece's two
            // halves where it is short or trades (`halves`); the head's run below is then the
            // second's, the first's having been made inside `pair`.
            let paired = runs.get(next + 1).copied().filter(|&b| self.pairs_with(runs[next], b));
            let (first, run, joint) = match (paired, self.halves(runs[next])) {
                (Some(b), _) => (Some(runs[next]), b, false),
                (None, Some((at, joint))) => (Some(&runs[next][..at]), &runs[next][at..], joint),
                (None, None) => (None, runs[next], false),
            };
            next += 1 + paired.is_some() as usize;
            taken += first.map_or(0, |a| a.len()) + run.len();
            // What the next piece or pair will ask the n-gram rows of (`rows_ahead`).
            let following = match runs.get(next) {
                Some(_) => {
                    let (first, cut) = self.first_call(&runs[next..]);
                    Next { tokens: &tokens[taken..taken + first], cut }
                }
                None => Next { tokens: &hinted.0, cut: hinted.1 },
            };
            let piece_at = Instant::now();
            let out = match (first, run.len() <= self.short) {
                (Some(a), _) => self.pair(a, run, all, following, joint),
                (None, true) => {
                    // A prompt is routed exactly, never waiting too.
                    let never = std::mem::replace(&mut self.no_wait, false);
                    let times = self.times.take(); // KEYHOLE_TIMES is of the written tokens
                    let done = self.step_inner(run, all, false);
                    (self.no_wait, self.times) = (never, times);
                    done.map(|_| self.logits.clone())
                }
                (None, false) => self.piece(run, all, following),
            };
            self.store.hold_behind(false); // also where the run failed before its rows came (`send_back_behind`)
            let out = out?;
            in_pieces += piece_at.elapsed().as_secs_f64();
            // The head, if it is loaded, keeps up with the run: its positions' entries in its
            // cache. Only a short run with every output has written the last layer back on its rows.
            let head_at = Instant::now();
            if self.head.is_some() {
                let back = if all && run.len() > 1 && run.len() <= self.short { 0 } else { run.len() };
                self.head_run(self.pos - run.len(), run, 1, false, Some(run.len() - 1), back);
            }
            in_head += head_at.elapsed().as_secs_f64();
            if all || logits.is_empty() {
                logits.extend(out);
            } else {
                logits = out;
            }
            routed.extend_from_slice(&self.routed);
            inputs.extend_from_slice(&self.inputs);
            mixed.extend_from_slice(&self.mixed);
        }
        if !all {
            logits.drain(..logits.len() - self.vocab);
        }
        (self.routed, self.inputs, self.mixed) = (routed, inputs, mixed);
        self.pieces_end(); // the pieces' moves on the copy engine copied (moves.rs `Pieces`)
        if let Some(lookup) = &mut self.lookup {
            lookup.put(start, tokens); // the context's tokens, for copies out of them (lookup.rs)
        }
        self.head_seen_anew(start); // and for the head's list, where it grows (draft.rs `Seen`)
        self.head_seen(tokens);
        self.keep(0); // where a reply starts, and each piece of a server's prompt ends
        self.broken = false;
        if self.times.is_some() {
            let ms = |s: f64| 1e3 * s;
            let before = begun.duration_since(entered).as_secs_f64();
            println!(
                "  the read's parts, ms: before its pieces {:.1} (of it the account of the reply before {:.1}), its pieces {:.1}, the head's runs {:.1}, after them {:.1}",
                ms(before),
                ms(accounted),
                ms(in_pieces),
                ms(in_head),
                ms(entered.elapsed().as_secs_f64() - before - in_pieces - in_head)
            );
            self.kinds_report();
        }
        Ok(logits)
    }

    /// KEYHOLE_TIMES=3: where the read's layers up to their picks went, summed over its pieces (`Kinds`), us a position
    /// (all layers): by kind, the kernels that took the most, and by layer. Then the sums start again.
    fn kinds_report(&self) {
        KINDS.with(|k| {
            let mut k = k.borrow_mut();
            if k.positions == 0 {
                return;
            }
            let per = |s: f64| 1e6 * s / k.positions as f64;
            let all: f64 = k.kernels.iter().sum();
            let mut kinds: Vec<(&str, f64)> = vec![];
            for (kernel, &t) in k.kernels.iter().enumerate().filter(|e| *e.1 > 0.0) {
                match kinds.iter_mut().find(|e| e.0 == self.kinds[kernel]) {
                    Some(e) => e.1 += t,
                    None => kinds.push((self.kinds[kernel], t)),
                }
            }
            kinds.sort_by(|a, b| b.1.total_cmp(&a.1));
            println!("  the read's layers up to their picks and their shared experts, kernel by kernel (KEYHOLE_TIMES=3), {} positions: {:.2} us a position; by kind {}", k.positions, per(all), kinds.iter().map(|(n, t)| format!("{n} {:.2} ({:.1}%)", per(*t), 100.0 * t / all)).collect::<Vec<_>>().join(", "));
            let mut order: Vec<usize> = (0..k.kernels.len()).filter(|&i| k.kernels[i] > 0.0).collect();
            order.sort_by(|&a, &b| k.kernels[b].total_cmp(&k.kernels[a]));
            for &i in order.iter().take(40) {
                let label: String = self.labels[i].chars().take(110).collect();
                println!("    {:.3} us a position ({:.1}%): kernel {i}, {} {label}", per(k.kernels[i]), 100.0 * k.kernels[i] / all, self.kinds[i]);
            }
            println!("  by layer, us a position: {}", k.layers.iter().map(|s| format!("{:.2}", per(*s))).collect::<Vec<_>>().join(" "));
            let pools = k.pools;
            *k = Kinds { pools, ..Default::default() };
        });
    }

    /// Whether a piece of `n` positions, shorter than `long`, alone or one of a pair's two (`paired`),
    /// computes its VRAM experts by expert where a step's kernels compute them by position, keeping a
    /// step's bits. Where the experts are
    /// K-quants, all of it (`grouped`, every position's pairs in one round): their kernels give a pair
    /// a step's bits and their sum adds a position's picks in their order from zero
    /// (kquant_kernels.rs). Where they are IQ4_NL or Q8_0 (Qwen4-35B-A3B's 4-bit-experts and 8-bit
    /// files: 256 experts a layer), gate, up and the activation (`short_columns`,
    /// qwen4_kernels::experts_in_by_expert): the step's down shares out the words of all of a
    /// position's experts in one sum, which no way by expert keeps. Flash-Next (512 experts a
    /// layer) keeps the way by position: not measured.
    pub(super) fn by_expert(&self, n: usize, paired: bool) -> bool {
        let from = by_expert_asked().unwrap_or(self.grouped.short_from[paired as usize]);
        from > 0 && n >= from && (!self.store.kinds.is_empty() || (self.grouped.short_in.is_some() && self.experts == 256))
    }

    /// The tables of a short piece's gate and up by expert where the experts are IQ4_NL or Q8_0
    /// (qwen4_kernels::experts_in_by_expert), written for its submission: each VRAM expert of layer
    /// `l` that the piece's positions picked, its pairs (position, place among the position's VRAM
    /// picks, which is Routed's order) in columns of up to k::SHORT_PAIRS. Returns the columns, or
    /// None where the tables have no room for the pairs.
    fn short_columns(&self, l: usize, picks: &[u32], count: usize) -> Option<usize> {
        let (used, experts) = (self.used, self.experts);
        let mut pairs: Vec<(u32, u32)> = vec![]; // (slot, 16 position + place)
        for t in 0..count {
            let mut place = 0;
            for &e in &picks[t * 3 * used..][..used] {
                let slot = if e == NONE { NONE } else { self.slot[l * experts + e as usize] };
                if slot != NONE {
                    pairs.push((slot, (16 * t + place) as u32));
                    place += 1;
                }
            }
        }
        if pairs.len() > (self.grouped.xrow.size() / 4) as usize {
            return None;
        }
        pairs.sort_by_key(|p| p.0); // stable: each expert's pairs in the positions' order
        let (mut columns, mut first) = (vec![], 0);
        for group in pairs.chunk_by(|a, b| a.0 == b.0) {
            for start in (0..group.len()).step_by(k::SHORT_PAIRS) {
                columns.extend([group[0].0, (first + start) as u32, (group.len() - start).min(k::SHORT_PAIRS) as u32, 0]);
            }
            first += group.len();
        }
        let xrow: Vec<u32> = pairs.iter().map(|p| p.1).collect();
        if !columns.is_empty() {
            self.gpu.queue.write_buffer(&self.grouped.columns, 0, &slot_bytes(&columns));
            self.gpu.queue.write_buffer(&self.grouped.xrow, 0, &slot_bytes(&xrow));
        }
        Some(columns.len() / 4)
    }

    /// With KEYHOLE_TIMES, the GPU's clock at place `index` of the pool that times the VRAM experts
    /// by expert (2 l before a layer's, 2 l + 1 after them, as `long_experts` stamps it), of a piece
    /// or a pair's first: `piece_times` prints them.
    fn by_expert_stamp(&mut self, who: usize, index: usize) {
        let layers = self.layers as u32;
        let Some(pool) = self.times.as_mut().filter(|_| who == 0).map(|t| *t.pool.get_or_insert_with(|| self.gpu.stamps_in_ram(3 * layers + 3))) else {
            return;
        };
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.gpu.stamp(&mut enc, pool, index as u32, (index == 0).then_some(3 * layers + 2));
        self.gpu.submit([enc.finish()]);
    }

    /// Positions a piece of `batch` takes at most: as the buffers hold, and with `record` as the
    /// record buffer holds.
    pub(super) fn most(&self) -> usize {
        self.batch_max.clamp(1, if self.record { RECORDED.min(self.made) } else { self.made })
    }

    /// How many of `tokens` a call of `batch` with them takes into its first piece, or its first
    /// pair: the tokens whose n-gram rows it asks for first.
    /// And how many of them are the first of the two pieces they go in, if they do (`Next`).
    fn first_rows(&self, tokens: &[u32]) -> (usize, usize) {
        self.first_call(&pieces(tokens, self.most(), self.pair_from()))
    }

    /// `first_rows` of a call's pieces from one of them on.
    fn first_call(&self, runs: &[&[u32]]) -> (usize, usize) {
        match (runs.first(), runs.get(1)) {
            (Some(a), Some(b)) if self.pairs_with(a, b) => (a.len() + b.len(), a.len()),
            (Some(a), _) => (a.len(), self.halves(a).map_or(0, |(at, _)| at)),
            _ => (0, 0),
        }
    }

    /// Says what the next call of `batch` will start with, `tokens` from the position where this
    /// call ends (a server's prompt goes in calls of `call_pieces`): this call's last piece reads
    /// their n-gram rows while its layers run (`rows_ahead`). Taken by the next call of `batch`,
    /// whatever it is given; rows read for other tokens are dropped.
    pub fn batch_next(&mut self, tokens: &[u32]) {
        let (first, cut) = self.first_rows(tokens);
        self.ngram_reader().hint(&tokens[..first], cut);
    }

    /// Whether these tokens can go on from the current position: in the vocabulary, and room in
    /// the context.
    pub(super) fn fits(&self, tokens: &[u32]) -> io::Result<()> {
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(io::Error::other(format!("token {t} is not in the vocabulary")));
        }
        if self.pos + tokens.len() > self.ctx {
            return Err(io::Error::other(format!("{} tokens at position {} do not fit a context of {}", tokens.len(), self.pos, self.ctx)));
        }
        Ok(())
    }

    /// One piece of a batch, at most `batch_max` tokens: every layer for all of them, then the
    /// output for the last (or with `all` for each). `following`: the tokens the next piece or
    /// pair starts with, whose n-gram rows are read once this piece's are taken (`rows_ahead`).
    fn piece(&mut self, tokens: &[u32], all: bool, following: Next) -> io::Result<Vec<f32>> {
        let mut parts = self.pieces_begin(&[tokens])?;
        let p = &mut parts[0];
        self.rows_at(&mut [&mut *p], 0, following)?;
        self.layer_up(p, 0);
        for l in 0..self.layers {
            let (ahead, uses) = self.layer_picks(p, l)?;
            // RAM's room once the next layer is submitted (`layer_settle`).
            let mut settling = Some(self.layer_experts(p, l, ahead, &uses, Settle::Alone, None)?);
            if settle_first() {
                self.layer_settle(p, settling.take().expect("the layer"))?;
            }
            if l + 1 < self.layers {
                self.rows_at(&mut [&mut *p], l + 1, following)?;
                self.layer_up(p, l + 1);
            }
            if let Some(settling) = settling {
                self.layer_settle(p, settling)?;
            }
        }
        self.pieces_touch(p.count);
        self.piece_times(p, &format!("a piece of {}", p.count));
        let count = p.count;
        let logits = self.outputs(count, all, self.record.then_some(count))?;
        self.stats.tokens += count;
        self.pos += count;
        self.ring = k::ring(self.ring, count, count, self.copies);
        Ok(logits)
    }

    /// What a piece, or a pair of them (`pair`), does before its first layer: the room its
    /// positions need, its tokens' rows, the order in which RAM gives up experts; and each
    /// run's state, its `Pos` written.
    pub(super) fn pieces_begin(&mut self, runs: &[&[u32]]) -> io::Result<Vec<Part>> {
        let count: usize = runs.iter().map(|run| run.len()).sum();
        let (d, layers, used, experts) = (self.d, self.layers, self.used, self.experts);
        let begun = Instant::now();
        assert!(runs.iter().all(|run| run.len() <= self.made) && self.pos + count <= self.ctx, "{count} tokens at position {} do not fit a batch of {} in a context of {}", self.pos, self.made, self.ctx);
        let recorded = self.recorded(); // positions a layer has in the record buffer
        assert!(!self.record || count <= recorded, "a batch records at most {recorded} positions");
        self.moves_made()?; // a pass's, if no draft step came after it
        self.copied(); // and a short piece's that arrive late (moves.rs `Late`): VRAM's before this piece trades
        self.record_room();
        self.make_room(self.pos + count)?;
        self.scratch_take(count); // the scratch's experts from RAM (direct.rs): once VRAM is made room in
        self.lend_out(count)?; // the rows lent: before their next writes, which this piece's are
        assert!(runs.iter().all(|run| run.len() <= self.rows_room()), "a piece of {count} where the batch's rows have room for {}: they would be written over experts", self.rows_room());
        self.exact_mask(); // never waiting too, a batch routes exactly and waits for what it reads
        let t0 = Instant::now();
        let embedding = self.rows_ask_cut(&runs.concat(), if runs.len() > 1 { runs[0].len() } else { 0 })?;
        let asked = Instant::now();
        // The n-gram rows are taken where the n-gram layer is next (`rows_due`), read meanwhile
        // while the layers before it run; or here, where it is the first.
        let due = self.hist.0 > 0;
        let ngram = if due { vec![] } else { self.rows_take()? };
        self.stats.ssd += t0.elapsed().as_secs_f64();
        let rows_at = Instant::now();
        // What a step's moves and the keys took out of VRAM, behind the n-gram rows where those are still to come.
        match due {
            true => self.send_back_behind()?,
            false => self.send_back()?,
        }
        self.store.copy_all(); // a piece's calls of the store find none on its way from VRAM's copies
        // With a read rule, the piece's uses count at their positions only, in `pieces_touch`.
        self.store.quiet(self.read_rule.is_some());
        let since = Instant::now();
        if self.times.is_some() {
            println!("  before the first layer of {count} positions, ms: the room, the rows lent and the mask {:.1}, the embedding's rows and the n-gram layer's asked for {:.1}, the n-gram layer's read and decoded (if its layer is the first) {:.1}, the moves' leavers and the store {:.1}", 1e3 * (t0 - begun).as_secs_f64(), 1e3 * (asked - t0).as_secs_f64(), 1e3 * (rows_at - asked).as_secs_f64(), 1e3 * (since - rows_at).as_secs_f64());
        }
        assert!(self.has_room(self.pos + count), "a piece of {count} at position {} without room for its keys: they would be written over experts", self.pos);
        (self.routed.clear(), self.inputs.clear(), self.mixed.clear());
        self.routed.resize(count * layers * used, 0);
        if self.record {
            self.inputs.resize(count * layers * d, 0.0);
        }
        // RAM gives room first to the experts of layers the batch is done with (`settle` ages
        // them), then to those of the layers furthest ahead. Kept by worth, a touch is a use and
        // would count one for all that RAM holds: not then.
        for l in (0..layers).rev().filter(|_| !self.by_worth) {
            let held: Vec<u32> = (0..experts).map(|e| (l * experts + e) as u32).filter(|&id| self.store.holds(id)).collect();
            self.store.touch(&held);
        }
        let (mut parts, mut first, mut ring) = (vec![], 0, self.ring);
        // Each run's rows taken off the front of the lists (a copy of the rest's, none of a lone run's or the last's).
        let (mut embedding, mut ngram) = (embedding, ngram);
        let take = |all: &mut Vec<f32>, n: usize| if all.is_empty() { vec![] } else { let rest = all.split_off(n * d); std::mem::replace(all, rest) };
        for (who, run) in runs.iter().enumerate() {
            let n = run.len();
            let params = if who == 0 { &self.params } else { &self.pair.as_ref().expect("a pair's second piece").params };
            self.gpu.queue.write_buffer(params, 0, &k::run(self.pos + first, n, 0, ring));
            let (embedding, ngram) = (take(&mut embedding, n), take(&mut ngram, n));
            // h′'s list and the CPU's sums' are made where a layer first fills them (`layer_picks`, `layer_experts`):
            // a long piece's are mostly in RAM the GPU writes (`LongX`) and in VRAM the CPU writes (`piece_bar`).
            parts.push(Part { who, pos: self.pos + first, count: n, first, whole: n, other: 0, embedding, ngram, rows_due: due, x: vec![], xin: None, guessing: true, guesses: [0; 2], picks: vec![0; n * 3 * used], sums: vec![], guessed: vec![], laps: [0.0; 10], split: [0.0; 2], moved: [0; 3], since });
            ring = k::ring(ring, n, n, self.copies);
            first += n;
        }
        self.pieces_arm(count); // after all that moves or reads VRAM's experts before the first layer
        Ok(parts)
    }

    /// The n-gram rows of `parts` (a piece, or a pair's two), asked for by `pieces_begin` and read
    /// since, while the layers before the n-gram layer ran, taken before that layer is submitted:
    /// each part its rows. A pair of Qwen4-35B-A3B's pieces of 1,024 waited 180 to 320 ms for its
    /// 32,768 rows before its first layer, the GPU idle, where its first layer takes some 90.
    pub(super) fn rows_due(&mut self, parts: &mut [&mut Part]) -> io::Result<()> {
        if !parts.iter().any(|p| p.rows_due) {
            return Ok(());
        }
        let t0 = Instant::now();
        let ngram = self.rows_take_parts(&parts.iter().map(|p| (p.first, p.count)).collect::<Vec<_>>());
        if !self.ngram_reader().reading() {
            self.store.hold_behind(false); // the drive has given all the rows: what waited behind them is read now
        }
        let ngram = ngram?;
        for (p, rows) in parts.iter_mut().zip(ngram) {
            (p.ngram, p.rows_due) = (rows, false);
        }
        self.stats.ssd += t0.elapsed().as_secs_f64();
        if self.times.is_some() {
            let (read, asked, held, took) = self.ngram_reader().last();
            println!("  waited for the n-gram layer's rows {:.1} ms, after the layers before it; they were {read} reads for {asked} rows, done {:.1} ms after they were asked for; RAM held {held} of them", 1e3 * t0.elapsed().as_secs_f64(), 1e3 * took);
        }
        Ok(())
    }

    /// Each position's experts count as used in RAM in the order of the positions, as one
    /// token at a time leaves them: what follows needs those of the last positions most. And
    /// as used lately, for the moves of the steps that follow (`trade`).
    pub(super) fn pieces_touch(&mut self, count: usize) {
        let t0 = Instant::now();
        self.store.quiet(false);
        // A pair of 4,096 positions took the main thread some 18 to 20 ms a position at a time (the store's touches and
        // the fading of its counts the most of it), the GPU idle until the next piece: each layer's experts are counted
        // by a task of the pool's instead, with the same numbers (`Store::touch_run`, `Recent::tokens`).
        // KEYHOLE_TOUCH=alone: a position at a time; KEYHOLE_TOUCH=check: both, and every number held against the other's.
        let way = touch_way();
        let before = (way == Touch::Check).then(|| (self.store.touched(), self.recent.clone()));
        match way {
            Touch::Alone => self.pieces_touch_alone(count),
            _ => self.pieces_touch_tasks(count),
        }
        if let Some((store, recent)) = before {
            let (tasks_store, tasks_recent) = (self.store.touched(), std::mem::replace(&mut self.recent, recent));
            self.store.touched_back(store);
            self.pieces_touch_alone(count);
            let alone = self.store.touched();
            let worth = match (&alone.2, &tasks_store.2) {
                (Some(a), Some(b)) => a.same(b),
                (None, None) => true,
                _ => false,
            };
            assert!(alone.0 == tasks_store.0 && alone.1 == tasks_store.1 && worth && self.recent.same(&tasks_recent), "KEYHOLE_TOUCH=check: {count} positions' uses counted by layer are not those counted a position at a time");
        }
        if self.times.is_some() {
            println!("  the {count} positions' uses counted in RAM in {:.1} ms", 1e3 * t0.elapsed().as_secs_f64());
        }
    }

    /// `pieces_touch` a position at a time.
    fn pieces_touch_alone(&mut self, count: usize) {
        let (layers, used, experts) = (self.layers, self.used, self.experts);
        for t in 0..count {
            let ids: Vec<u32> = (0..layers * used).map(|i| (i / used * experts) as u32 + self.routed[t * layers * used + i]).collect();
            self.store.touch(&ids);
            if self.read_rule.is_some() {
                // The rule reads by counts of every use outside VRAM, as lab/qdrive.py counts them:
                // also of the experts the piece computed and RAM has let go since.
                self.store.count_unheld(&ids.iter().copied().filter(|&id| self.slot[id as usize] == NONE).collect::<Vec<u32>>());
            }
            self.store.token();
            self.recent.token(ids.iter().copied());
        }
    }

    /// `pieces_touch` a layer's experts a task.
    fn pieces_touch_tasks(&mut self, count: usize) {
        let (layers, used, experts) = (self.layers, self.used, self.experts);
        assert!((self.store.layers, self.store.per_token, self.store.experts) == (layers, used, experts), "the store's layers are the model's");
        let slot = &self.slot;
        let outside = |id: u32| slot[id as usize] == NONE;
        let outside: Option<&(dyn Fn(u32) -> bool + Sync)> = if self.read_rule.is_some() { Some(&outside) } else { None };
        self.store.touch_run(count, &self.routed[..count * layers * used], outside);
        self.recent.tokens(count, layers, used, experts, &self.routed[..count * layers * used]);
    }

    /// Layer `l` of a run up to its picks, submitted: its mixer, the rest, the next layer's
    /// router on its h′ (the guesses), and the picks, h′ and the guesses copied where the CPU
    /// reads them. The first layer takes the run's embeddings, the n-gram layer its rows E.
    pub(super) fn layer_up(&mut self, p: &mut Part, l: usize) {
        let (count, d, layers, used, experts) = (p.count, self.d, self.layers, self.used, self.experts);
        // With KEYHOLE_TIMES, the GPU's clock at four places a layer (`Times::piece_pool`), of a
        // piece or a pair's first.
        let clock = if p.who == 0 { self.times.as_mut().map(|t| *t.piece_pool.get_or_insert_with(|| self.gpu.stamps(4 * layers as u32))) } else { None };
        let queue = &self.gpu.queue;
        if l == 0 {
            // A pair's second piece's first layer takes its embedding where its CPU sums go (`Pair::cpu_in`).
            let into = self.pair.as_ref().and_then(|pair| pair.cpu_in.as_ref()).filter(|_| p.who > 0).map_or(&self.cpu_in, |own| &own.0);
            queue.write_buffer(into, 0, bytes(&p.embedding));
        }
        if l == self.hist.0 && !p.ngram.is_empty() {
            queue.write_buffer(&self.ple_in, 0, bytes(&p.ngram));
        }
        let (jobs, picked, hm, staging) = match p.who {
            0 => (&self.layer[l], &self.picked, &self.hm, [&self.rows.picked_staging, &self.rows.x_staging, &self.rows.guess_staging]),
            _ => {
                let pair = self.pair.as_ref().expect("a pair's second piece");
                (&pair.jobs[l], &pair.picked, &pair.hm[l], [&pair.staging[0], &pair.staging[1], &pair.staging[2]])
            }
        };
        // The next layer's guesses where they may make RAM read ahead (`guess_needed`).
        let guessing = !jobs.guess.is_empty() && self.guess_needed(l);
        (p.guessing, p.guesses[0]) = (guessing, p.guesses[0] + (!guessing && !jobs.guess.is_empty()) as usize);
        let guess: &[Job] = if guessing { &jobs.guess } else { &[] };
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        if let Some(pool) = clock {
            self.gpu.stamp(&mut enc, pool, 4 * l as u32, (l == 0).then_some(4 * layers as u32));
        }
        self.gpu_moment(&mut enc, l, p.who, "up begins");
        // KEYHOLE_TIMES=3: each kernel in a pass of its own, the clock after it (`Kinds`).
        let kinds = (self.times.is_some() && kinds_timed()).then(|| {
            KINDS.with(|k| {
                let mut k = k.borrow_mut();
                let pool = *k.pools[p.who.min(1)].get_or_insert_with(|| self.gpu.stamps(KIND_PLACES as u32));
                if l == 0 {
                    self.gpu.clear_stamps(&mut enc, pool, 0, KIND_PLACES as u32);
                    k.names[p.who.min(1)].clear();
                }
                (pool, std::mem::take(&mut k.names[p.who.min(1)]))
            })
        });
        match kinds {
            None => {
                dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, &jobs.mixer, count);
                if self.record {
                    enc.copy_buffer_to_buffer(&self.h, 0, &self.record_buffer, ((l * self.recorded() + p.first) * d * 4) as u64, (count * d * 4) as u64);
                }
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    super::kvram::rest(self.kvram.as_ref(), &self.gpu, &mut pass, &self.pipes, l, (p.who, p.pos), &jobs.rest, count);
                    dispatch(&mut pass, &self.pipes, guess, count);
                }
            }
            Some((pool, mut names)) => {
                let mut timed = super::encode::Timed { gpu: &self.gpu, enc: &mut enc, pool, names: &mut names, places: KIND_PLACES, layer: l };
                timed.mark();
                super::encode::Runs::run(&mut timed, &self.pipes, &jobs.mixer, count);
                if self.record {
                    enc.copy_buffer_to_buffer(&self.h, 0, &self.record_buffer, ((l * self.recorded() + p.first) * d * 4) as u64, (count * d * 4) as u64);
                }
                let mut timed = super::encode::Timed { gpu: &self.gpu, enc: &mut enc, pool, names: &mut names, places: KIND_PLACES, layer: l };
                super::kvram::rest(self.kvram.as_ref(), &self.gpu, &mut timed, &self.pipes, l, (p.who, p.pos), &jobs.rest, count);
                super::encode::Runs::run(&mut timed, &self.pipes, guess, count);
                KINDS.with(|k| k.borrow_mut().names[p.who.min(1)] = names);
            }
        }
        if let Some(pool) = clock {
            self.gpu.stamp(&mut enc, pool, 4 * l as u32 + 1, None);
        }
        self.gpu_moment(&mut enc, l, p.who, "picks done");
        // A pair's second piece's x, to where it waits after the n-gram layer (`Pair::moved`).
        if let Some((_, from, to, bytes)) = self.pair.as_ref().map(|pair| &pair.moved).filter(|moved| p.who > 0 && moved.0 == l) {
            enc.copy_buffer_to_buffer(from, 0, to, 0, count as u64 * bytes);
        }
        // The picks, h′ and the guesses back to the CPU: a long piece's h′ into RAM the CPU reads it from (`LongX`).
        enc.copy_buffer_to_buffer(picked, 0, staging[0], 0, (count * 3 * used * 4) as u64);
        match self.long_x.as_ref().filter(|_| count >= self.long) {
            Some(lx) => {
                enc.copy_buffer_to_buffer(hm, 0, &lx.host[p.who.min(1)].0, 0, (count * d * 4) as u64);
                self.gpu.copies_seen(&mut enc);
            }
            None => enc.copy_buffer_to_buffer(hm, 0, staging[1], 0, (count * d * 4) as u64),
        }
        if guessing {
            enc.copy_buffer_to_buffer(&self.rows.guess, 0, staging[2], 0, (count * (experts + 1) * 4) as u64);
        }
        self.gpu_moment(&mut enc, l, p.who, "picks copied back");
        self.gpu.submit([enc.finish()]);
        moment(l, p.who, "up to the picks submitted");
    }

    /// The picks of a run's layer `l`, h′ and the guesses, read back once the GPU has them: what
    /// to read ahead for the next layer, and how many positions picked each expert.
    pub(super) fn layer_picks(&mut self, p: &mut Part, l: usize) -> io::Result<(Vec<u32>, Vec<usize>)> {
        let (count, d, layers, used, experts) = (p.count, self.d, self.layers, self.used, self.experts);
        let staging = match p.who {
            0 => [&self.rows.picked_staging, &self.rows.x_staging, &self.rows.guess_staging],
            _ => {
                let s = &self.pair.as_ref().expect("a pair's second piece").staging;
                [&s[0], &s[1], &s[2]]
            }
        };
        let mut guessing = p.guessing;
        if !guessing && !self.layer[l].guess.is_empty() && self.guess_needed(l) {
            // RAM has let go of an expert of the next layer since this layer was submitted without its guesses: they
            // are made now, on h′, which the run's next layer has not been submitted to write over yet.
            self.guess_late(p, l);
            (guessing, p.guesses[1]) = (true, p.guesses[1] + 1);
        }
        let who = p.who;
        let mut guess = vec![0f32; if guessing { count * (experts + 1) } else { 0 }];
        moment(l, who, "waits for the picks");
        // Each copied as it is: 4-byte words of this machine's order (h′ alone 8 MB at 1,024
        // positions, which a word at a time took some 0.4 ms).
        let via = self.long_x.as_ref().filter(|_| count >= self.long).map(|lx| lx.host[who.min(1)].1);
        match via {
            None => {
                p.x.resize(count * d, 0.0);
                let (picks, x) = (&mut p.picks, &mut p.x);
                self.gpu.read(&staging[..2 + guessing as usize], |i, back| match i {
                    0 => {
                        moment(l, who, "picks mapped");
                        copy_words(back, picks)
                    }
                    1 => copy_words(back, x),
                    _ => copy_words(back, &mut guess),
                });
                p.xin = None;
            }
            // h′ in RAM (`LongX`), copied there in the submission that copies the picks: read where it is once they are.
            Some(at) => {
                let picks = &mut p.picks;
                let staged = [staging[0], staging[2]];
                self.gpu.read(&staged[..1 + guessing as usize], |i, back| match i {
                    0 => {
                        moment(l, who, "picks mapped");
                        copy_words(back, picks)
                    }
                    _ => copy_words(back, &mut guess),
                });
                p.xin = Some((at, count * d));
            }
        }
        moment(l, who, "picks read back");
        // What to read ahead: of every position, the first GUESSES experts the next layer's
        // router picks on this layer's h′ (a guess, computed by the GPU).
        let guesses = if p.whole >= self.long { LONG_GUESSES } else { GUESSES };
        // Each position's first, over the pool's threads where they are many (1,024 positions'
        // took the main thread some 0.5 ms), each as alone; then taken in the positions' order.
        let rows = guess.len() / (experts + 1);
        let mut best = vec![0u32; rows * guesses];
        let tasks = if rows >= 128 { 16 } else { 1 };
        let (per, to) = (rows.div_ceil(tasks).max(1), best.as_mut_ptr() as usize);
        let first = |task: usize| {
            let mut order: Vec<usize> = Vec::with_capacity(experts);
            for r in (task * per..(task * per + per).min(rows)).filter(|_| guesses > 0) {
                let row = &guess[r * (experts + 1)..][..experts + 1];
                (order.clear(), order.extend(0..experts));
                order.select_nth_unstable_by(guesses - 1, |&a, &b| row[b].total_cmp(&row[a]));
                // Safety: row r's `guesses` places of `best` are this task's alone.
                order[..guesses].iter().enumerate().for_each(|(i, &e)| unsafe { *(to as *mut u32).add(r * guesses + i) = e as u32 });
            }
        };
        match tasks {
            1 => first(0),
            _ => cpu::run(tasks, &first),
        }
        let mut ahead = vec![];
        let mut seen = vec![false; experts];
        for &e in &best {
            let (e, id) = (e as usize, ((l + 1) * experts + e as usize) as u32);
            if self.slot[id as usize] == NONE && !std::mem::replace(&mut seen[e], true) && !self.store.holds(id) {
                ahead.push(id);
            }
        }
        let mut uses = vec![0; experts]; // how many positions picked each of the layer's experts
        for t in 0..count {
            let picks = &p.picks[t * 3 * used..][..used];
            picks.iter().for_each(|&e| uses[e as usize] += 1);
            self.routed[((p.first + t) * layers + l) * used..][..used].copy_from_slice(picks);
            if self.record {
                self.inputs[((p.first + t) * layers + l) * d..][..d].copy_from_slice(&p.h()[t * d..][..d]);
            }
        }
        if let Some(scores) = self.scores.as_mut() {
            scores.layer(l, p.h(), &p.picks, count)?;
        }
        self.stats.gpu += p.since.elapsed().as_secs_f64();
        p.laps[0] += p.since.elapsed().as_secs_f64();
        moment(l, who, "picks used");
        Ok((ahead, uses))
    }

    /// The experts of a run's layer `l`, once its picks are in hand: the moves, the GPU's
    /// experts (the shared one and VRAM's; a long piece's by expert, with RAM's most picked
    /// through the scratch), the CPU's, and the CPU's sum where the next layer takes it. Returns
    /// what RAM's room after the layer needs (`layer_settle`). With `joint`, a half of a piece
    /// that trades: the layer's choices are the whole's (`Joint`).
    pub(super) fn layer_experts(&mut self, p: &mut Part, l: usize, ahead: Vec<u32>, uses: &[usize], with: Settle, joint: Option<&mut Joint>) -> io::Result<Settling> {
        let (count, d, experts, n) = (p.count, self.d, self.experts, p.whole);
        let clock = if p.who == 0 { self.times.as_ref().and_then(|t| t.piece_pool) } else { None };
        self.pieces_gives(false); // the moved experts the copy engine's thread has packed leave RAM (moves.rs)
        let mark = Instant::now();
        // A half of a piece that trades: the whole's counts and picks, and what the first half chose.
        let (all, whole, mut made, choice) = match joint {
            Some(j) => {
                let at = if p.who == 0 { 0 } else { j.split };
                (&j.uses[..], Some((&j.picks[..], at)), j.made.take(), Some(&mut j.made))
            }
            None => (uses, None, None, None),
        };
        // The moves (module documentation): now, or once the layer is computed.
        let (now, mut later): (Vec<_>, Vec<_>) = match (&mut made, self.still || n < self.trades) {
            (Some(m), _) => (vec![], std::mem::take(&mut m.later)),
            (None, true) => (vec![], vec![]),
            (None, false) => {
                let vram: Vec<bool> = (0..experts).map(|e| self.slot[l * experts + e] != NONE).collect();
                let written = |e: usize| if self.written_first { self.written[l * experts + e] } else { 0 };
                // Where RAM holds every expert VRAM lacks (`held_whole`; Flash-Next's reads, which wait for the
                // drive, keep the ranking: not measured there).
                let pairs: Vec<(usize, usize)> = match self.written_first && written_keep() && self.held_whole() {
                    // The experts written tokens used keep their places, in VRAM or out of it: the piece
                    // trades the others among themselves, by its picks (`written_keep`).
                    true => {
                        let free: Vec<usize> = (0..experts).filter(|&e| written(e) == 0).collect();
                        let (picked, held): (Vec<usize>, Vec<bool>) = free.iter().map(|&e| (all[e], vram[e])).unzip();
                        tiers::bulk(&picked, &held, picks_lead(n)).into_iter().map(|(up, down)| (free[up], free[down])).collect()
                    }
                    false => {
                        let score: Vec<usize> = (0..experts).map(|e| standing(written(e), all[e], n)).collect();
                        tiers::bulk(&score, &vram, tiers::LEAD)
                    }
                };
                pairs.into_iter().partition(|&(up, down)| all[down] == 0 || all[up] > all[down] + AGAIN)
            }
        };
        let moved = made.as_ref().map_or(!now.is_empty(), |m| m.moved);
        (p.moved[0], p.moved[2]) = (p.moved[0] + now.len(), p.moved[2] + now.len() * self.ones[l]);
        self.move_up(l, &now)?;
        moment(l, p.who, "moves made");
        // The GPU's experts, while the CPU computes its own. A long piece's by expert, and
        // with them the most picked of RAM's (`long_experts`): no longer a step's bits. The
        // GPU lays those out from RAM first, where it can (`scratch_plan`).
        let long = n >= self.long;
        // A shorter piece's VRAM experts by expert too, where that keeps a step's bits (`by_expert`).
        let by_expert = !long && self.by_expert(n, !matches!(with, Settle::Alone));
        // Where the experts are IQ4_NL or Q8_0, only gate, up and the activation go by expert; down
        // and the weighted sum stay the step's kernel by position (`Grouped::short_in`). Where the
        // tables have no room for the piece's pairs (a short batch's buffers), by position.
        let columns = match by_expert && self.store.kinds.is_empty() {
            true => self.short_columns(l, &p.picks, count),
            false => Some(0),
        };
        let (by_expert, gate_up_only, columns) = match columns {
            None => (false, false, 0),
            Some(c) => (by_expert, by_expert && self.store.kinds.is_empty(), c),
        };
        let planning = Instant::now();
        let chosen = made.as_ref().map(|m| (m.sent.clone(), m.late.clone()));
        let plan = if long { self.scratch_plan(p.who, l, all, p.other, whole.is_some(), chosen.as_ref(), &mut p.laps)? } else { None };
        let (since, planning) = (Instant::now(), planning.elapsed().as_secs_f64()); // the plan's time is the scratch's (laps 3 to 5)
        moment(l, p.who, "the scratch planned");
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.gpu_moment(&mut enc, l, p.who, "reaches its experts");
        self.pieces_wait(&mut enc, l); // the moves' copies on the copy engine (moves.rs `Pieces`)
        if let Some(pool) = clock {
            self.gpu.stamp(&mut enc, pool, 4 * l as u32 + 2, None);
        }
        self.gpu_moment(&mut enc, l, p.who, "experts begin");
        if long || (by_expert && !gate_up_only) {
            enc.clear_buffer(&self.grouped.sums, 0, Some((count * d * 4) as u64));
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let layer = match p.who {
                0 => &self.layer[l],
                _ => &self.pair.as_ref().expect("a pair's second piece").jobs[l],
            };
            let jobs = &layer.vram; // the shared expert's, then the VRAM experts' two
            if moved && !long {
                // The same picks again, with the experts that came among the GPU's.
                dispatch(&mut pass, &self.pipes, &layer.rest[layer.rest.len() - 1..], count);
            }
            match gate_up_only {
                true => {
                    let (kernel, binds) = self.grouped.short_in.as_ref().expect("a store of IQ4_NL or Q8_0 experts");
                    let bind = match p.who {
                        0 => &binds[l],
                        _ => &self.pair.as_ref().expect("a pair's second piece").short_in[l],
                    };
                    dispatch(&mut pass, &self.pipes, &jobs[..jobs.len() - 2], count);
                    if columns > 0 {
                        pass.set_pipeline(&self.pipes[*kernel]);
                        pass.set_bind_group(0, bind, &[]);
                        pass.dispatch_workgroups((self.store.ff / crate::kernels::NL_ROWS) as u32, columns as u32, 1);
                    }
                    dispatch(&mut pass, &self.pipes, &jobs[jobs.len() - 1..], count);
                }
                false if long && self.times.is_some() && kinds_timed() => {} // each kernel timed below (`Kinds`)
                false => dispatch(&mut pass, &self.pipes, &jobs[..jobs.len() - 2 * (long || by_expert) as usize], count),
            }
        }
        if long && !gate_up_only && self.times.is_some() && kinds_timed() {
            // KEYHOLE_TIMES=3: the shared expert's kernels and the VRAM experts' by position, each timed as the layer's
            // kernels up to its picks are, after a mark of their own (`Kinds`).
            let jobs = match p.who {
                0 => &self.layer[l].vram,
                _ => &self.pair.as_ref().expect("a pair's second piece").jobs[l].vram,
            };
            let taken = KINDS.with(|k| {
                let mut k = k.borrow_mut();
                k.pools[p.who.min(1)].map(|pool| (pool, std::mem::take(&mut k.names[p.who.min(1)])))
            });
            match taken {
                Some((pool, mut names)) => {
                    let mut timed = super::encode::Timed { gpu: &self.gpu, enc: &mut enc, pool, names: &mut names, places: KIND_PLACES, layer: l };
                    timed.mark();
                    super::encode::Runs::run(&mut timed, &self.pipes, &jobs[..jobs.len() - 2], count);
                    KINDS.with(|k| k.borrow_mut().names[p.who.min(1)] = names);
                }
                None => dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, &jobs[..jobs.len() - 2], count),
            }
        }
        if let Some(pool) = clock.filter(|_| !by_expert || gate_up_only) {
            self.gpu.stamp(&mut enc, pool, 4 * l as u32 + 3, None);
        }
        self.gpu_moment(&mut enc, l, p.who, "shared and VRAM experts done");
        self.gpu.submit([enc.finish()]);
        if by_expert && !gate_up_only {
            // Every pair of a position in one round, so that its experts are added in the order of
            // its picks from zero, as the step's kernel adds them (`Grouped::whole`).
            let hot: Vec<(usize, u32)> = (0..experts).filter(|&e| all[e] > 0 && self.slot[l * experts + e] != NONE).map(|e| (e, self.slot[l * experts + e])).collect();
            let rounds = std::mem::replace(&mut self.grouped.whole, true);
            self.by_expert_stamp(p.who, 2 * l);
            let pairs = self.grouped(p.who, l, count, &p.picks, &hot, On::Hot, whole);
            self.by_expert_stamp(p.who, 2 * l + 1);
            p.laps[8] += pairs as f64;
            self.grouped.whole = rounds;
            if let Some(pool) = clock {
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                self.gpu.stamp(&mut enc, pool, 4 * l as u32 + 3, None);
                self.gpu.submit([enc.finish()]);
            }
        }
        self.stats.gpu += since.elapsed().as_secs_f64();
        p.laps[1] += mark.elapsed().as_secs_f64() - planning;
        let (sent, late, lent) = if long { self.long_experts(p.who, l, count, &p.picks, all, p.other, &mut p.laps, whole, chosen, plan)? } else { (vec![], vec![], vec![]) };
        // A piece's first half leaves its choices to the second, and with them the moves after the
        // layer, which the piece makes once the second is done with it.
        if let Some(choice) = choice.filter(|_| made.is_none()) {
            *choice = Some(Made { moved, later: std::mem::take(&mut later), sent: sent.clone(), late: late.clone() });
        }
        moment(l, p.who, "the GPU's experts submitted");
        // The card kept busy until the CPU's experts are done, where its wait is long (`Busy`).
        if n >= busy::BUSY_FROM {
            self.busy_begin();
        }
        let (since, drive) = (Instant::now(), self.stats.ssd);
        let bar = self.piece_bar(p.who);
        if bar.is_none() {
            p.sums.resize(count * d, 0.0);
        }
        // Safety: h′ as `Part::h` gives it, which nothing writes until the run's next layer is submitted.
        let x = unsafe { std::slice::from_raw_parts(p.h().as_ptr(), p.h().len()) };
        let ids = self.cpu_layer(p.who, l, x, &p.picks, count, &ahead, &sent, &lent, &mut p.sums, bar);
        self.busy_end();
        let ids = ids?;
        p.laps[6] += since.elapsed().as_secs_f64();
        moment(l, p.who, "the CPU's experts done");
        p.split[0] += self.stats.ssd - drive;
        // Those of the scratch's experts that were still to be read, now that the CPU's are
        // done; their picks were the drive's (`cpu_layer` counted all the scratch's as RAM's).
        // Before the moves that waited for the layer: a move takes its expert out of RAM, and
        // one of these moved first would be read a second time.
        let mark = Instant::now();
        self.through_scratch(p.who, l, count, &p.picks, &late, &mut p.laps, whole)?;
        p.laps[7] += mark.elapsed().as_secs_f64();
        let read: usize = late.iter().map(|&e| uses[e]).sum();
        (self.stats.from_ram, self.stats.from_ssd) = (self.stats.from_ram - read, self.stats.from_ssd + read);
        self.gpu_moment_alone(l, p.who, "reaches the CPU's sum");
        if bar.is_none() {
            self.gpu.queue.write_buffer(&self.cpu_in, 0, bytes(&p.sums));
        }
        self.pieces_mark(); // the GPU's work on the layer's experts given: a move may copy into their slots once it is done
        self.gpu_moment_alone(l, p.who, "the CPU's sum copied in");
        moment(l, p.who, "the CPU's sum written");
        Ok(Settling { l, moved: now.len(), later, ids, sent, uses: uses.to_vec(), with, ahead, long })
    }

    /// RAM's room after a run's layer (`layer_experts`), as `with` says: once the next layer is
    /// submitted, so that the GPU need not wait for it. Nothing in between asks the store or
    /// moves an expert (the next layer's submission, the n-gram rows), so RAM and VRAM end as
    /// they would have. Off with KEYHOLE_SETTLE_FIRST=1 (`settle_first`). A pair's first piece
    /// returns what it used of the layer, for its second's `settle`.
    pub(super) fn layer_settle(&mut self, p: &mut Part, s: Settling) -> io::Result<Option<FirstUsed>> {
        let Settling { l, moved, later, ids, sent, uses, with, ahead, long } = s;
        let experts = self.experts;
        (p.moved[1], p.moved[2]) = (p.moved[1] + later.len(), p.moved[2] + later.len() * self.ones[l]);
        let mark = Instant::now();
        // What the GPU has read from RAM for the scratch frees its slots for the writes below.
        self.scratch_read(p.who);
        let first = match with {
            Settle::Alone => {
                self.settle(l, &uses, &later, &ids, &sent, true)?;
                (p.laps[6], p.split[1]) = (p.laps[6] + mark.elapsed().as_secs_f64(), p.split[1] + mark.elapsed().as_secs_f64());
                // A long piece guesses ten a position: what it read for nothing makes room first.
                if long {
                    self.store.age(&p.guessed.iter().copied().filter(|&id| uses[id as usize % experts] == 0).collect::<Vec<u32>>());
                }
                None
            }
            // A pair's first piece makes its moves; RAM makes room once the second is done with
            // the layer too, which needs most of the same experts.
            Settle::First => {
                self.settle(l, &uses, &later, &ids, &sent, false)?;
                (p.laps[6], p.split[1]) = (p.laps[6] + mark.elapsed().as_secs_f64(), p.split[1] + mark.elapsed().as_secs_f64());
                let left = later.iter().map(|&(_, down)| (l * experts + down) as u32).collect();
                Some(FirstUsed { uses, ids, sent, left, guessed: std::mem::take(&mut p.guessed), joint: p.whole > p.count })
            }
            Settle::Second(first) => {
                let uses: Vec<usize> = first.uses.iter().zip(&uses).map(|(a, b)| a + b).collect();
                let sent: Vec<bool> = match (first.sent.is_empty(), sent.is_empty()) {
                    (false, false) => first.sent.iter().zip(&sent).map(|(a, b)| *a || *b).collect(),
                    (true, _) => sent,
                    (false, true) => first.sent,
                };
                let ids: Vec<u32> = first.ids.iter().chain(&first.left).chain(&ids).copied().collect();
                self.settle(l, &uses, &later, &ids, &sent, true)?;
                (p.laps[6], p.split[1]) = (p.laps[6] + mark.elapsed().as_secs_f64(), p.split[1] + mark.elapsed().as_secs_f64());
                if long {
                    let mut idle: Vec<u32> = first.guessed.iter().chain(&p.guessed).copied().filter(|&id| uses[id as usize % experts] == 0).collect();
                    match first.joint {
                        // A piece's halves: in the order the piece alone reads them ahead.
                        true => {
                            let mut seen = std::collections::HashSet::new();
                            idle.retain(|&id| seen.insert(id));
                        }
                        false => (idle.sort_unstable(), idle.dedup()).1,
                    }
                    self.store.age(&idle);
                }
                None
            }
        };
        p.guessed = ahead;
        moment(l, p.who, "RAM's room made");
        if self.trace.is_some() {
            let (moved, xh, ph, sh, pos) = ((moved, later.len()), fnv_f(p.h()), fnv(p.picks.iter().copied()), fnv_f(&p.sums), p.pos);
            self.traced(|m| {
                let (slot, ram) = (fnv(m.slot[l * experts..][..experts].iter().copied()), fnv((0..experts).map(|e| m.store.holds((l * experts + e) as u32) as u32)));
                format!("B {pos} {l} x {xh:016x} picks {ph:016x} sums {sh:016x} slot {slot:016x} ram {ram:016x} moves {moved:?}")
            });
        }
        p.since = Instant::now();
        Ok(first)
    }

    /// The layer's n-gram rows where layer `l` is the one that takes them (`rows_due`), and
    /// then the next run's read ahead (`rows_ahead`).
    pub(super) fn rows_at(&mut self, parts: &mut [&mut Part], l: usize, following: Next) -> io::Result<()> {
        if l == self.hist.0 {
            self.rows_due(parts)?;
            self.rows_ahead_of(following);
        }
        Ok(())
    }

    /// `rows_at` before the layer of a pair's first piece: its rows alone where they were asked for apart from the
    /// second's (`Next`), so that the GPU has its layer while the drive reads the second's, which are taken before that
    /// one's layer.
    pub(super) fn rows_at_first(&mut self, first: &mut Part, second: &mut Part, l: usize, following: Next) -> io::Result<()> {
        if l == self.hist.0 && first.rows_due && self.rows_apart(first.count) {
            return self.rows_due(&mut [first]);
        }
        self.rows_at(&mut [first, second], l, following)
    }

    /// With KEYHOLE_TIMES, where a run's layers spent their time (`name` says which run).
    pub(super) fn piece_times(&mut self, p: &Part, name: &str) {
        let layers = self.layers;
        // KEYHOLE_TIMES=3: this run's kernels up to its picks, by kernel and by layer (`Kinds`).
        let taken = KINDS.with(|k| {
            let mut k = k.borrow_mut();
            let who = p.who.min(1);
            k.pools[who].map(|pool| (pool, std::mem::take(&mut k.names[who])))
        });
        if let Some((pool, names)) = taken.filter(|t| self.times.is_some() && kinds_timed() && !t.1.is_empty()) {
            let s = self.gpu.stamped(pool, names.len() as u32);
            let (mut kernels, mut by_layer) = (vec![0.0f64; self.pipes.len()], vec![0.0f64; layers]);
            for i in 1..names.len() {
                let (kernel, l) = names[i];
                if kernel != usize::MAX {
                    let t = s[i].saturating_sub(s[i - 1]) as f64 / 1e9;
                    (kernels[kernel] += t, by_layer[l] += t);
                }
            }
            let mut kinds: Vec<(&str, f64)> = vec![];
            for (kernel, &t) in kernels.iter().enumerate().filter(|e| *e.1 > 0.0) {
                match kinds.iter_mut().find(|e| e.0 == self.kinds[kernel]) {
                    Some(e) => e.1 += t,
                    None => kinds.push((self.kinds[kernel], t)),
                }
            }
            kinds.sort_by(|a, b| b.1.total_cmp(&a.1));
            let all: f64 = kinds.iter().map(|e| e.1).sum();
            println!("  {name}, up to the picks and the shared expert by kind (KEYHOLE_TIMES=3), ms a layer: all {:.2}; {}", 1e3 * all / layers as f64, kinds.iter().map(|(k, t)| format!("{k} {:.2}", 1e3 * t / layers as f64)).collect::<Vec<_>>().join(", "));
            KINDS.with(|k| {
                let mut k = k.borrow_mut();
                k.kernels.resize(kernels.len(), 0.0);
                k.layers.resize(layers, 0.0);
                kernels.iter().enumerate().for_each(|(i, t)| k.kernels[i] += t);
                by_layer.iter().enumerate().for_each(|(i, t)| k.layers[i] += t);
                k.positions += p.count;
            });
        }
        // The piece's work on the GPU's clock (`Times::piece_work`): of a pair, its first piece's.
        if let (Some(piece), 0) = (self.times.as_ref().and_then(|t| t.piece_pool), p.who) {
            let s = self.gpu.stamped(piece, 4 * layers as u32);
            let work: f64 = s.chunks_exact(4).map(|s| (s[1].saturating_sub(s[0]) + s[3].saturating_sub(s[2])) as f64 / 1e9).sum();
            if let Some(t) = self.times.as_mut() {
                t.piece_work += work;
            }
        }
        if let Some(t) = self.times.as_ref() {
            let [read, moves, hot, reads, pack, sent, cpu, late, pairs, room] = p.laps.map(|s| s / layers as f64);
            let [drive, settled] = p.split.map(|s| 1e3 * s / layers as f64);
            println!("  {name}, ms a layer: until the picks are read {:.1}, the moves and the shared expert {:.1}, the VRAM experts' tables {:.1}, for the scratch: reads {:.1}, until the GPU has copied what was packed before {:.1}, packing {:.1}, the copy and tables {:.1} (of all four {:.1} for experts that were still to be read); the CPU's experts {:.1} (waiting for the drive {drive:.1}, computing and adding {:.1}, the moves that waited for the layer and RAM's room {settled:.1})", 1e3 * read, 1e3 * moves, 1e3 * hot, 1e3 * reads, 1e3 * room, 1e3 * pack, 1e3 * sent, 1e3 * late, 1e3 * cpu, 1e3 * cpu - drive - settled);
            // The balance's prices against the CPU's time above (KEYHOLE_BALANCE_PRICES, `Prices`).
            let [calls, cpu_ms, gpu_ms, kept, kept_pairs, sent, sent_pairs, lent, lent_pairs] = PRICED.with(|q| std::mem::take(&mut q.borrow_mut()[p.who.min(1)]));
            if calls > 0.0 {
                let [cpu_ms, gpu_ms, kept, kept_pairs, sent, sent_pairs, lent, lent_pairs] = [cpu_ms, gpu_ms, kept, kept_pairs, sent, sent_pairs, lent, lent_pairs].map(|x| x / calls);
                let asked = if prices().is_some() { "KEYHOLE_BALANCE_PRICES's" } else { "the reference PC's" };
                println!("  {name}, the balance at {asked} prices, a layer: the CPU {cpu_ms:.1} ms for {kept:.1} experts of RAM, {kept_pairs:.0} pairs; the GPU {gpu_ms:.1} ms meanwhile; the scratch {sent:.1} experts, {sent_pairs:.0} pairs; then VRAM's lent to the CPU {lent:.1} experts, {lent_pairs:.0} pairs");
            }
            let [before, after, bytes] = p.moved.map(|n| n as f64 / layers as f64);
            println!("  {name}: moves a layer before its experts {before:.1}, after them {after:.1}; {:.1} MB a layer; the next layer's guesses left out at {} layers, made late at {}", bytes / 1e6, p.guesses[0], p.guesses[1]);
            if p.who > 0 {
                return; // the GPU's clock is of a pair's first piece
            }
            if let Some(pool) = t.piece_pool {
                let at = self.gpu.stamped(pool, 4 * layers as u32);
                let part = |a: usize, b: usize| at.chunks_exact(4).map(|s| (s[b] - s[a]) as f64 / 1e9).sum::<f64>() / layers as f64;
                println!("  on the GPU's clock, ms a layer: up to the picks {:.1}, the shared and VRAM experts {:.1}", 1e3 * part(0, 1), 1e3 * part(2, 3));
            }
            if let Some(pool) = t.pool.filter(|_| pairs > 0.0) {
                self.gpu.wait();
                let at = self.gpu.stamped(pool, 2 * layers as u32);
                let seconds = at.chunks_exact(2).map(|pair| (pair[1] - pair[0]) as f64 / 1e9).sum::<f64>() / layers as f64;
                println!("  on the GPU's clock: the VRAM experts by expert {:.1} ms a layer, {:.2} us a pair of {pairs:.0}", 1e3 * seconds, 1e6 * seconds / pairs);
                // The GPU's whole time from a layer's start to the next's, in the parts between
                // these stamps: each is written once all before it is done, so the parts add up
                // to the layer, the second piece's work of a pair, copies and idle included.
                if let Some(piece) = t.piece_pool {
                    let s = self.gpu.stamped(piece, 4 * layers as u32);
                    let mut parts = [0.0f64; 6];
                    for l in 0..layers - 1 {
                        let marks = [s[4 * l], s[4 * l + 1], s[4 * l + 2], s[4 * l + 3], at[2 * l], at[2 * l + 1], s[4 * l + 4]];
                        marks.windows(2).zip(parts.iter_mut()).for_each(|(w, part)| *part += w[1].saturating_sub(w[0]) as f64 / 1e9);
                    }
                    let [up, before, shared, tables, by_expert, after] = parts.map(|s| 1e3 * s / (layers - 1) as f64);
                    println!("  on the GPU's clock, ms from a layer's start to the next's: up to the picks {up:.1}, until the shared expert {before:.1} (copies, and a pair's second piece's experts and layer), the shared and VRAM experts {shared:.1}, until the experts by expert {tables:.1}, those {by_expert:.1}, until the next layer {after:.1}: {:.1}", up + before + shared + tables + by_expert + after);
                }
            } else if let Some(piece) = t.piece_pool {
                // A piece that is not long: the same parts without the experts by expert.
                let s = self.gpu.stamped(piece, 4 * layers as u32);
                let mut parts = [0.0f64; 4];
                for l in 0..layers - 1 {
                    s[4 * l..][..5].windows(2).zip(parts.iter_mut()).for_each(|(w, part)| *part += w[1].saturating_sub(w[0]) as f64 / 1e9);
                }
                let [up, before, experts, after] = parts.map(|s| 1e3 * s / (layers - 1) as f64);
                println!("  on the GPU's clock, ms from a layer's start to the next's: up to the picks {up:.2}, until the shared and VRAM experts {before:.2}, those {experts:.2}, until the next layer {after:.2}: {:.2}", up + before + experts + after);
            }
            // KEYHOLE_TIMES=2: each layer's, to see where in a read the GPU gets slower, with the PC's time.
            if let (Some(piece), true) = (t.piece_pool, std::env::var("KEYHOLE_TIMES").is_ok_and(|v| v == "2")) {
                let s = self.gpu.stamped(piece, 4 * layers as u32);
                let of = |us: Vec<f64>| us.iter().map(|us| format!("{us:.0}")).collect::<Vec<_>>().join(" ");
                let up = of(s.chunks_exact(4).map(|s| s[1].saturating_sub(s[0]) as f64 / 1e3).collect());
                let by_expert = t.pool.filter(|_| pairs > 0.0).map(|pool| of(self.gpu.stamped(pool, 2 * layers as u32).chunks_exact(2).map(|s| s[1].saturating_sub(s[0]) as f64 / 1e3).collect()));
                #[cfg(windows)]
                let at = format!("ended {}; ", crate::pdh::now());
                #[cfg(not(windows))]
                let at = "";
                println!("  each layer, us: {at}up to the picks {up}; the VRAM experts by expert {}", by_expert.unwrap_or("none".into()));
            }
            // KEYHOLE_TIMELINE: the layer's moments on the CPU's clock from the first, and its
            // stamps on the GPU's from its start.
            if let (Some(at), Some(piece)) = (timeline().filter(|&at| at + 1 < layers), t.piece_pool) {
                let s = self.gpu.stamped(piece, 4 * layers as u32);
                let gpu: Vec<String> = ["the picks done", "the shared and VRAM experts begin", "they end", "the next layer begins"].iter().enumerate().map(|(i, what)| format!("{what} {:.2}", s[4 * at + 1 + i].saturating_sub(s[4 * at]) as f64 / 1e6)).collect();
                println!("  layer {at} on the GPU's clock, ms from its start: {}", gpu.join(", "));
                let line = LINE.with(|line| std::mem::take(&mut *line.borrow_mut()));
                let shown: Vec<_> = line.iter().filter(|m| m.1 == at || m.1 == at + 1).collect();
                if let Some(&&(_, _, _, first)) = shown.first() {
                    let cpu: Vec<String> = shown.iter().map(|(who, l, what, when)| format!("{} {}{what} {:.2}", ["A", "B"][*who], if *l == at { String::new() } else { format!("layer {l}: ") }, 1e3 * (*when - first).as_secs_f64())).collect();
                    println!("  layer {at} on the CPU's clock, ms from its first moment: {}", cpu.join("; "));
                }
                // Every layer's: the CPU's time from each moment to the next of the same run and
                // layer, by the later one's name, ms a layer.
                for who in 0..2 {
                    let mut sums: Vec<(&str, f64)> = vec![];
                    let mine: Vec<_> = line.iter().filter(|m| m.0 == who).collect();
                    for w in mine.windows(2).filter(|w| w[0].1 == w[1].1) {
                        let seconds = (w[1].3 - w[0].3).as_secs_f64();
                        match sums.iter_mut().find(|(what, _)| *what == w[1].2) {
                            Some(sum) => sum.1 += seconds,
                            None => sums.push((w[1].2, seconds)),
                        }
                    }
                    if !sums.is_empty() {
                        let parts: Vec<String> = sums.iter().map(|(what, s)| format!("until {what} {:.2}", 1e3 * s / layers as f64)).collect();
                        println!("  {} on the CPU's clock, ms a layer: {}", ["A", "B"][who], parts.join(", "));
                        let [experts, pairs, sent, sent_pairs] = COUNTED.with(|c| std::mem::take(&mut c.borrow_mut()[who])).map(|n| n as f64 / layers as f64);
                        println!("  {} a layer: the CPU's experts {experts:.1}, their (expert, position) pairs {pairs:.0}; the scratch's {sent:.1}, theirs {sent_pairs:.0}", ["A", "B"][who]);
                    }
                }
                // The GPU's moments in the order it wrote them (one queue): layer `at`'s from
                // its first, then every layer's time from each moment to the next, by the later
                // one's run and name, ms a layer.
                let (pool, names) = GPU_LINE.with(|line| {
                    let mut line = line.borrow_mut();
                    (line.0, std::mem::take(&mut line.1))
                });
                if let Some(pool) = pool.filter(|_| !names.is_empty()) {
                    self.gpu.wait();
                    let s = self.gpu.stamped(pool, names.len() as u32);
                    if let Some(first) = names.iter().position(|m| m.1 == at) {
                        let shown: Vec<String> = (first..names.len()).filter(|&i| names[i].1 == at || names[i].1 == at + 1).map(|i| format!("{} {}{} {:.2}", ["A", "B"][names[i].0], if names[i].1 == at { String::new() } else { format!("layer {}: ", names[i].1) }, names[i].2, s[i].saturating_sub(s[first]) as f64 / 1e6)).collect();
                        println!("  layer {at} on the GPU's clock, ms from its first moment: {}", shown.join("; "));
                    }
                    let mut sums: Vec<(usize, &str, f64)> = vec![];
                    for i in 1..names.len() {
                        let seconds = s[i].saturating_sub(s[i - 1]) as f64 / 1e9;
                        let (who, _, what) = names[i];
                        match sums.iter_mut().find(|m| m.0 == who && m.1 == what) {
                            Some(sum) => sum.2 += seconds,
                            None => sums.push((who, what, seconds)),
                        }
                    }
                    let parts: Vec<String> = sums.iter().map(|(who, what, s)| format!("until {} {what} {:.2}", ["A", "B"][*who], 1e3 * s / layers as f64)).collect();
                    println!("  on the GPU's clock in its order, ms a layer: {}", parts.join(", "));
                }
            }
        }
    }

    /// The output for the last of the `count` positions on the run's rows, or with `all` for
    /// each; and with `record` (the call's positions) h of every layer read back into `mixed`.
    pub(super) fn outputs(&mut self, count: usize, all: bool, record: Option<usize>) -> io::Result<Vec<f32>> {
        let (since, layers, d, recorded) = (Instant::now(), self.layers, self.d, self.recorded());
        let mut logits = Vec::with_capacity(if all { count } else { 1 } * self.vocab);
        for at in if all { 0 } else { count - 1 }..count {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            self.output(&mut enc, at);
            enc.copy_buffer_to_buffer(&self.logits_buffer, 0, &self.logits_staging, 0, self.vocab as u64 * 4);
            let record = record.filter(|_| at + 1 == count);
            if record.is_some() {
                enc.copy_buffer_to_buffer(&self.record_buffer, 0, &self.rows.record_staging, 0, self.record_buffer.size());
            }
            self.gpu.submit([enc.finish()]);
            let (mixed, vocab) = (&mut self.mixed, self.vocab);
            self.gpu.read(&[&self.logits_staging, &self.rows.record_staging][..1 + record.is_some() as usize], |i, back| {
                let floats = |bytes: &[u8]| bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<f32>>();
                match i {
                    0 => logits.extend(floats(&back[..vocab * 4])), // the staging buffer has room for a short run's positions
                    // [layer][recorded][d] -> [position][layer][d]
                    _ => {
                        let words = floats(back);
                        (0..record.unwrap_or(0)).for_each(|t| (0..layers).for_each(|l| mixed.extend_from_slice(&words[(l * recorded + t) * d..][..d])))
                    }
                }
            });
        }
        self.stats.gpu += since.elapsed().as_secs_f64();
        self.traced(|m| format!("P {} logits {:016x}", m.pos, fnv_f(&logits)));
        Ok(logits)
    }

    /// The experts of layer `l` of a long piece that the GPU computes by expert: those VRAM
    /// holds, then through the scratch those of RAM and the SSD that `scratch_from` positions or
    /// more picked, the most picked first. The ones RAM lacks are asked for and left for later.
    /// Returns which of the layer's experts go through the scratch (the CPU computes the
    /// others, `cpu_layer`), and of those the ones that are left. `who`: as `Part`'s. A half of a
    /// piece that trades (`Joint`): `uses` are the whole's, `whole` its picks and the half's first
    /// position there, and `chosen` the first half's scratch and its experts that were still to be
    /// read, which the second half takes as they are. With a `plan`, the GPU has those RAM holds
    /// laid out already (`scratch_plan`), and computes them in the rounds the scratch would have
    /// taken them in, so in the same order.
    #[allow(clippy::too_many_arguments)]
    fn long_experts(&mut self, who: usize, l: usize, count: usize, picks: &[u32], uses: &[usize], other: usize, laps: &mut [f64; 10], whole: Option<(&[u32], usize)>, chosen: Option<(Vec<bool>, Vec<usize>)>, plan: Option<Plan>) -> io::Result<(Vec<bool>, Vec<usize>, Vec<bool>)> {
        let experts = self.experts;
        let since = Instant::now();
        // The scratch's experts and VRAM's that the CPU computes instead (`scratch_choice`): the plan's,
        // or chosen here.
        let (rest, cpu) = match &plan {
            Some(plan) => (vec![], plan.cpu.clone()),
            None => self.scratch_choice(who, l, uses, other),
        };
        let mut lent = vec![false; experts];
        cpu.iter().for_each(|&e| lent[e] = true);
        let hot: Vec<(usize, u32)> = (0..experts).filter(|&e| uses[e] > 0 && self.slot[l * experts + e] != NONE && !lent[e]).map(|e| (e, self.slot[l * experts + e])).collect();
        // With KEYHOLE_TIMES, the GPU's clock before and after the VRAM experts (2 l, 2 l + 1),
        // of a piece or a pair's first.
        // The pool a step's run uses after the prompt (`step_inner`): of its size, its places copied into RAM.
        let pool = self.times.as_mut().filter(|_| who == 0).map(|t| *t.pool.get_or_insert_with(|| self.gpu.stamps_in_ram(3 * self.layers as u32 + 3)));
        let stamp = |m: &Qwen4, index: usize| {
            if let Some(pool) = pool {
                let mut enc = m.gpu.device.create_command_encoder(&Default::default());
                m.gpu.stamp(&mut enc, pool, index as u32, (index == 0).then_some(3 * m.layers as u32 + 2));
                m.gpu.submit([enc.finish()]);
            }
        };
        stamp(self, 2 * l);
        self.gpu_moment_alone(l, who, "by expert begin");
        laps[8] += self.grouped(who, l, count, picks, &hot, On::Hot, whole) as f64;
        stamp(self, 2 * l + 1);
        self.gpu_moment_alone(l, who, "by expert done");
        self.stats.gpu += since.elapsed().as_secs_f64();
        laps[2] += since.elapsed().as_secs_f64();
        if let Some(Plan { there, late, sent, .. }) = plan {
            let (t0, slots) = (Instant::now(), self.grouped.slots);
            for (r, round) in there.chunks(slots).enumerate() {
                let places: Vec<(usize, u32)> = round.iter().enumerate().map(|(i, &e)| (e, (r * slots + i) as u32)).collect();
                self.grouped(who, l, count, picks, &places, On::Big, whole);
            }
            self.gpu_moment_alone(l, who, "the scratch's experts done");
            self.stats.cpu_experts += t0.elapsed().as_secs_f64();
            laps[5] += t0.elapsed().as_secs_f64();
            return Ok((sent, late, lent));
        }
        let mut sent = vec![false; experts];
        if self.grouped.slots == 0 {
            return Ok((sent, vec![], lent));
        }
        if whole.is_some() && who == 0 {
            self.grouped.packed.clear(); // a piece's first half: the layer's rounds to come (`Grouped::packed`)
        }
        rest.iter().for_each(|&e| sent[e] = true);
        if timeline().is_some() {
            let n = [rest.len(), rest.iter().map(|&e| uses[e]).sum::<usize>()];
            COUNTED.with(|c| c.borrow_mut()[who.min(1)][2..].iter_mut().zip(n).for_each(|(a, b)| *a += b));
        }
        // By what RAM holds, a read on its way too, not by what has arrived: that follows from the
        // calls alone, and so do the order of a position's sum and its bits. A piece's second half
        // takes the first's (`Joint`), as the piece alone has them.
        let (there, late): (Vec<usize>, Vec<usize>) = match chosen {
            Some((was, late)) => {
                debug_assert_eq!(was, sent, "a piece's halves send the same experts to the scratch");
                (rest.into_iter().filter(|e| !late.contains(e)).collect(), late)
            }
            None => {
                let (there, late): (Vec<usize>, Vec<usize>) = rest.into_iter().partition(|&e| self.store.holds((l * experts + e) as u32));
                self.store.prefetch(&late.iter().map(|&e| (l * experts + e) as u32).collect::<Vec<u32>>())?;
                (there, late)
            }
        };
        self.through_scratch(who, l, count, picks, &there, laps, whole)?;
        Ok((sent, late, lent))
    }

    /// What a long piece's experts of layer `l` cost where they go (`Balance`): where the GPU takes the
    /// store's RAM and the experts are Qwen4-35B-A3B's (2,048 by 512), IQ4_NL's or the K-quants', these
    /// priced by the layer's expert's bytes (KEYHOLE_BALANCE_BYTES=0: at UD-IQ4_XS's prices, as before).
    /// None with KEYHOLE_BALANCE=0, and for other experts, which no measurement here has priced.
    fn balance(&self, l: usize) -> Option<Balance> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static BYTES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("KEYHOLE_BALANCE").map_or(true, |v| v != "0"));
        let shape = self.store.cols == 2048 && self.store.ff == 512;
        // The CPU's prices of the K-quants by the layer's expert's bytes against UD-IQ4_XS's, whose they are.
        let bytes = *BYTES.get_or_init(|| std::env::var("KEYHOLE_BALANCE_BYTES").map_or(true, |v| v != "0"));
        let scale = if bytes { (0..3).map(|part| self.store.layer_bytes(l, part)).sum::<usize>() as f64 / KQ_PRICED_BYTES } else { 1.0 };
        // KEYHOLE_BALANCE_PRICES: the host's prices instead (`Prices`).
        let host = prices().map(|p| p.balance);
        match (on && shape, self.store.kinds.is_empty(), self.store.format) {
            (true, false, _) => Some(host.map_or(Balance { cpu_expert: 0.009 * scale, cpu_pair: 0.0088 * scale, gpu_pair: self.grouped.pair_price.unwrap_or(0.00113) }, |h| Balance { cpu_expert: h.cpu_expert * scale, cpu_pair: h.cpu_pair * scale, gpu_pair: h.gpu_pair })),
            (true, true, Format::Iq4nl) => Some(host.unwrap_or(Balance { cpu_expert: 0.019, cpu_pair: 0.0099, gpu_pair: 0.0007 })),
            _ => None,
        }
    }

    /// The experts of layer `l` that a long piece's scratch takes, the most picked first (`uses`: how
    /// many of the piece's positions picked each; `other`: as `Part`'s). With --scratch-from N, or
    /// for a piece alone or a piece's halves, those N positions or more picked (`scratch_threshold`).
    /// A long piece of a pair, where the GPU takes the store's RAM (`Direct`), takes as many of RAM's
    /// most picked as leave the CPU's experts no longer than what the GPU does meanwhile (`Balance`):
    /// by the counts alone, so the same calls take the same experts, whether the GPU has taken the
    /// RAM yet or not. Where the CPU's would be done before the GPU's work meanwhile even without a
    /// scratch, the CPU takes VRAM's experts that RAM holds as well, the most picked first, while
    /// they leave it `balance_slack` short of the GPU's (returned second): on a text whose picks VRAM
    /// serves well, the GPU is what a pair waits on. Off with KEYHOLE_BALANCE=0.
    fn scratch_choice(&self, who: usize, l: usize, uses: &[usize], other: usize) -> (Vec<usize>, Vec<usize>) {
        let experts = self.experts;
        let cold = |e: usize| uses[e] > 0 && self.slot[l * experts + e] == NONE;
        let balance = self.direct.as_ref().and_then(|_| self.balance(l)).filter(|_| other > 0 && self.scratch_from.is_none());
        let from = if balance.is_some() { 1 } else { self.scratch_threshold() };
        let mut rest: Vec<usize> = (0..experts).filter(|&e| uses[e] >= from && cold(e)).collect();
        rest.sort_by_key(|&e| (std::cmp::Reverse(uses[e]), e));
        if let Some(b) = balance {
            let positions = uses.iter().sum::<usize>() / self.used;
            let vram: usize = (0..experts).filter(|&e| self.slot[l * experts + e] != NONE).map(|e| uses[e]).sum();
            let picks: Vec<usize> = rest.iter().map(|&e| uses[e]).collect();
            let up = balance_up(other) + BALANCE_DEPTH * self.pos as f64 / 1e3;
            let (cpu, gpu) = priced(b, up, balance_beside(), &picks, vram, other, positions);
            // Where the rows leave the scratch no room (pieces of a few positions, a check's), none.
            let most = if self.grouped.slots == 0 { 0 } else { direct::STAGED };
            let (k, mut cpu, mut gpu) = balanced(b, balance_laid(), &picks, most, cpu, gpu);
            rest.truncate(k);
            let (before_cpu, before_gpu) = (cpu, gpu);
            let mut lent = vec![];
            if (k == 0 || balance_slack() < 0.0) && cpu + balance_slack() < gpu && self.vram_to_cpu() {
                let mut held: Vec<usize> = (0..experts).filter(|&e| uses[e] > 0 && self.slot[l * experts + e] != NONE && self.store.holds((l * experts + e) as u32)).collect();
                held.sort_by_key(|&e| (std::cmp::Reverse(uses[e]), e));
                for e in held {
                    let n = uses[e] as f64;
                    let (c, g) = (cpu + b.cpu_expert + b.cpu_pair * n, gpu - b.gpu_pair * n);
                    if c + balance_slack() <= g {
                        (cpu, gpu) = (c, g);
                        lent.push(e);
                    }
                }
            }
            if self.times.is_some() {
                let kept = &picks[k..];
                let row = [1.0, before_cpu, before_gpu, kept.len() as f64, kept.iter().sum::<usize>() as f64, k as f64, picks[..k].iter().sum::<usize>() as f64, lent.len() as f64, lent.iter().map(|&e| uses[e]).sum::<usize>() as f64];
                PRICED.with(|p| p.borrow_mut()[who.min(1)].iter_mut().zip(row).for_each(|(a, b)| *a += b));
            }
            return (rest, lent);
        }
        (rest, vec![])
    }

    /// Whether the CPU may take VRAM's experts that RAM holds where the GPU is a pair's bound
    /// (`scratch_choice`): where RAM holds every expert VRAM does not, as on the Qwen4-35B-A3B files
    /// it was measured on, and where the CPU's kernels run on AVX-512 (`simd::simd`), whose prices the
    /// balance has. KEYHOLE_VRAM_CPU=0: never; any other value: also on AVX2. Where some experts come
    /// from the drive (Flash-Next), the CPU's part of a piece has those to read as well, and the experts
    /// lent to it made the code prompt's read slower: 173.39 tok/s for 196.48 without them. On a Ryzen 9
    /// 5900X (AVX2) beside an RX 9070 XT the loan doubled the CPU's part of a long read, which then set
    /// the pace: a read of 17,814 tokens went at 1,396 tok/s without it for 1,072 with it
    /// (results/vram-scratch-balance.md); the reference PC on the AVX2 kernels (KEYHOLE_SIMD=avx2) read
    /// 1.5% faster without it, and on its own AVX-512 kernels as fast either way.
    fn vram_to_cpu(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.held_whole()
            && *ON.get_or_init(|| match std::env::var("KEYHOLE_VRAM_CPU") {
                Ok(v) => v != "0",
                Err(_) => crate::simd::simd() == crate::simd::Simd::Avx512,
            })
    }

    /// Whether the guesses of layer `l` (the next layer's router on its h′) may make RAM read an expert ahead: where the
    /// store holds every expert of the next layer that VRAM lacks, they ask it for nothing (`layer_picks`), and the layer
    /// leaves them out, kernel and copy (`guess_skip_asked`).
    pub(super) fn guess_needed(&self, l: usize) -> bool {
        let experts = self.experts;
        !guess_skip_asked() || l + 1 >= self.layers || (0..experts).map(|e| (l + 1) * experts + e).any(|id| self.slot[id] == NONE && !self.store.holds(id as u32))
    }

    /// The guesses of run `p`'s layer `l` made after the layer, where it left them out (`guess_needed`) and RAM let go of
    /// an expert of the next layer since: on the same h′, into the same staging buffer.
    fn guess_late(&self, p: &Part, l: usize) {
        let (count, experts) = (p.count, self.experts);
        let (jobs, staging) = match p.who {
            0 => (&self.layer[l], &self.rows.guess_staging),
            _ => {
                let pair = self.pair.as_ref().expect("a pair's second piece");
                (&pair.jobs[l], &pair.staging[2])
            }
        };
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, &jobs.guess, count);
        enc.copy_buffer_to_buffer(&self.rows.guess, 0, staging, 0, (count * (experts + 1) * 4) as u64);
        self.gpu.submit([enc.finish()]);
    }

    /// Where run `who`'s CPU part writes its sums straight into VRAM (`piece_bar_asked`): A's into `cpu_bar`, a pair's
    /// second piece's into its own (`Pair::cpu_in`). Each such row is read by the run's own next layer only, which the
    /// CPU submits after writing it, and was last read by its own layer before, whose picks the CPU has read: so a write
    /// there never meets a read. Where the second piece has none, A's sums go through the queue too, as both pieces read
    /// the one `cpu_in` there. None with KEYHOLE_TRACE, whose lines hash the sums the CPU holds.
    pub(super) fn piece_bar(&self, who: usize) -> Option<*mut u8> {
        if !piece_bar_asked() || self.trace.is_some() {
            return None;
        }
        match (who, self.pair.as_ref()) {
            (0, Some(pair)) => pair.cpu_in.as_ref().and(self.cpu_bar),
            (0, None) => self.cpu_bar,
            (_, pair) => pair.and_then(|pair| pair.cpu_in.as_ref()).map(|own| own.1),
        }
    }

    /// Whether RAM has room for every expert VRAM does not hold (Qwen4-35B-A3B's files in 4 to 6 bits at the
    /// launchers' RAM): no pick then waits for the drive but for an expert a move put out of memory.
    pub(super) fn held_whole(&self) -> bool {
        self.store.slots >= (self.layers * self.experts).saturating_sub(self.in_vram)
    }

    /// Where the GPU takes RAM's experts itself (direct.rs): the experts of layer `l` of a long piece
    /// that go through the scratch (`long_experts`), those RAM holds laid out from RAM among the
    /// indexer's scores (`Grouped::big`) before the layer's VRAM experts, each round's in places of
    /// their own, so that the GPU reads them within some milliseconds of the picks, and RAM's slots
    /// are free again long before the run's room needs them (`Store::gpu_reading`). An expert in RAM
    /// the GPU did not take is packed and copied there. The same calls of the store as
    /// `long_experts` and `through_scratch` make, in the same order, and the same bytes in each
    /// expert's place: `long_experts` computes them in the same rounds. `uses`, `whole` and `chosen`:
    /// as `long_experts`'s (a half of a piece that trades, `Joint`). None where the GPU took no RAM,
    /// the piece has no scratch, the scores hold too few, or `scratch_copied` says no (direct.rs): there
    /// the scratch is packed as before.
    #[allow(clippy::too_many_arguments)]
    fn scratch_plan(&mut self, who: usize, l: usize, uses: &[usize], other: usize, whole: bool, chosen: Option<&(Vec<bool>, Vec<usize>)>, laps: &mut [f64; 10]) -> io::Result<Option<Plan>> {
        let (experts, one, slots) = (self.experts, self.store.expert_bytes(), self.grouped.slots);
        if !self.scratch_copied() || slots == 0 {
            return Ok(None);
        }
        let (rest, cpu) = self.scratch_choice(who, l, uses, other);
        // By what RAM holds, a read on its way too (`long_experts`); a piece's second half takes the
        // first's (`Joint`).
        let (there, late): (Vec<usize>, Vec<usize>) = match chosen {
            Some((_, late)) => (rest.iter().copied().filter(|e| !late.contains(e)).collect(), late.clone()),
            None => rest.iter().partition(|&&e| self.store.holds((l * experts + e) as u32)),
        };
        if there.len() > self.grouped.big_slots {
            return Ok(None);
        }
        if whole && who == 0 {
            self.grouped.packed.clear(); // a piece's first half: the layer's rounds to come (`Grouped::packed`)
        }
        let mut sent = vec![false; experts];
        rest.iter().for_each(|&e| sent[e] = true);
        if timeline().is_some() {
            let n = [rest.len(), rest.iter().map(|&e| uses[e]).sum::<usize>()];
            COUNTED.with(|c| c.borrow_mut()[who.min(1)][2..].iter_mut().zip(n).for_each(|(a, b)| *a += b));
        }
        if chosen.is_none() {
            self.store.prefetch(&late.iter().map(|&e| (l * experts + e) as u32).collect::<Vec<u32>>())?;
        }
        // Every round's reads, in their order, as `through_scratch` makes them.
        let t0 = Instant::now();
        let ids: Vec<u32> = there.iter().map(|&e| (l * experts + e) as u32).collect();
        for round in ids.chunks(slots) {
            self.store.get(round)?;
        }
        let t1 = Instant::now();
        // Each expert's place among the scores is its place in `there`: round after round of `slots`.
        let (direct, packed): (Vec<usize>, Vec<usize>) = (0..ids.len()).partition(|&k| self.direct.as_ref().is_some_and(|d| d.lays_out(l) && d.reaches(self.store.ram_at(ids[k], 0))));
        let mut waited = 0.0;
        // Of the experts in RAM the GPU does not reach, as many as the copy engine's room still holds after the
        // ones it copies from RAM go there too, as the file has them (`staged_raw`): copied by the CPU into
        // memory of the engine's own, a matrix a task, and by the copy engine from there beside the queue's
        // work, where they were packed over the threads and copied in the queue's line (on a pair's first
        // piece after a reply 1.8 ms of the queue a layer). The kernel lays them out with the others, the same bytes.
        let room = self.direct.as_ref().filter(|d| d.lays_out(l)).map_or(0, |d| d.staged().saturating_sub(direct.len()));
        let (raw, packed) = packed.split_at(if staged_raw() { packed.len().min(room).min(slots) } else { 0 });
        let mut hosted: Vec<direct::Hosted> = vec![];
        let mut free = None; // the event that says the copy engine has read that memory
        for chunk in packed.chunks(slots) {
            let (rounds, from) = match who {
                0 => (self.grouped.rounds, &self.grouped.from),
                _ => self.pair.as_ref().map(|pair| (pair.rounds, &pair.from)).expect("a pair's second piece"),
            };
            let turn = rounds % 2;
            let (from, at, copied, asked) = from[turn].clone();
            let t = Instant::now();
            if asked {
                self.gpu.wait_for_gpu(copied); // its memory is free once the GPU has copied what it held
            }
            self.gpu.reset(copied);
            waited += t.elapsed().as_secs_f64();
            let these: Vec<u32> = chunk.iter().map(|&k| ids[k]).collect();
            // Safety: `from` holds as many experts as the scratch, is mapped for the program's life,
            // and the GPU reads it only in the copies below, waited for before the next use.
            pack(&self.store, &these, unsafe { std::slice::from_raw_parts_mut(at, these.len() * one) });
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            self.gpu_moment(&mut enc, l, who, "reaches the packed scratch");
            chunk.iter().enumerate().for_each(|(j, &k)| enc.copy_buffer_to_buffer(&from, (j * one) as u64, &self.grouped.big, (k * one) as u64, one as u64));
            self.gpu.signal_cpu(&mut enc, copied);
            self.gpu_moment(&mut enc, l, who, "the packed scratch copied");
            self.gpu.submit([enc.finish()]);
            match who {
                0 => {
                    let g = &mut self.grouped;
                    (g.from[turn].3, g.rounds) = (true, g.rounds + 1);
                }
                _ => {
                    let pair = self.pair.as_mut().expect("a pair's second piece");
                    (pair.from[turn].3, pair.rounds) = (true, pair.rounds + 1);
                }
            }
        }
        // The raw round after the packed ones: its memory is free again only once the submission at the end
        // of this call has had the copy engine read it, so no round of this call may come after it on that
        // memory (a second packed round there waited for it for good).
        if !raw.is_empty() {
            let (rounds, from, raws) = match who {
                0 => (self.grouped.rounds, &self.grouped.from, self.grouped.from_raw),
                _ => self.pair.as_ref().map(|pair| (pair.rounds, &pair.from, pair.from_raw)).expect("a pair's second piece"),
            };
            let turn = rounds % 2;
            let (_, at, copied, asked) = from[turn].clone();
            let t = Instant::now();
            if asked {
                self.gpu.wait_for_gpu(copied); // its memory is free once the GPU has taken what it held
            }
            self.gpu.reset(copied);
            waited += t.elapsed().as_secs_f64();
            // (from, bytes, to): each matrix as RAM holds it, an expert's three one after another in its place.
            let mut copies: Vec<(usize, usize, usize)> = vec![];
            for (j, &k) in raw.iter().enumerate() {
                let mut to = at as usize + j * one;
                for part in 0..3 {
                    let m = self.store.matrix(ids[k], part);
                    copies.push((m.as_ptr() as usize, m.len(), to));
                    to += m.len();
                }
                hosted.push((raws[turn], (j * one) as u64, l, (k * one) as u64));
            }
            // Safety: the places are in `from`'s memory, `one` bytes an expert and no two the same; RAM holds the matrices.
            cpu::run(copies.len(), &|i| unsafe {
                std::ptr::copy_nonoverlapping(copies[i].0 as *const u8, copies[i].2 as *mut u8, copies[i].1);
                crate::gpu::wrote_host();
            });
            free = Some(copied);
            match who {
                0 => {
                    let g = &mut self.grouped;
                    (g.from[turn].3, g.rounds) = (true, g.rounds + 1);
                }
                _ => {
                    let pair = self.pair.as_mut().expect("a pair's second piece");
                    (pair.from[turn].3, pair.rounds) = (true, pair.rounds + 1);
                }
            }
        }
        if !direct.is_empty() || !hosted.is_empty() {
            // The most picked through the copy engine's room, where there is one (direct.rs `Staged`);
            // the others laid out from RAM. Nothing is written into their slots until the GPU has
            // read them (`Store::gpu_reading`).
            let timed = self.times.is_some();
            let (d, store, gpu) = (self.direct.as_mut().expect("RAM the GPU took"), &mut self.store, &self.gpu);
            let (staged, other) = direct.split_at(d.staged().min(direct.len()));
            let place = |k: usize| (l, [0, 1, 2].map(|part| store.ram_at(ids[k], part)), (k * one) as u64);
            let (staged_at, other_at): (Vec<direct::Place>, Vec<direct::Place>) = (staged.iter().map(|&k| place(k)).collect(), other.iter().map(|&k| place(k)).collect());
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            gpu_mark(gpu, timed, &mut enc, l, who, "reaches the scratch from RAM");
            if !staged.is_empty() || !hosted.is_empty() {
                let done = d.encode_staged(gpu, &mut enc, who, &staged_at, &hosted, |enc| {
                    // The copy engine has read the engine's own memory too: it is free for the next round.
                    if let Some(free) = free {
                        gpu.signal_cpu(enc, free);
                    }
                    gpu_mark(gpu, timed, enc, l, who, "the scratch's copies there")
                });
                if !staged.is_empty() {
                    d.reading_staged(gpu, store, who, &staged.iter().map(|&k| ids[k]).collect::<Vec<u32>>(), done);
                }
            }
            gpu_mark(gpu, timed, &mut enc, l, who, "the scratch laid out from its room");
            if !other.is_empty() {
                let event = d.reading(gpu, store, who, &other.iter().map(|&k| ids[k]).collect::<Vec<u32>>());
                d.encode(gpu, &mut enc, 1, staged.len() + hosted.len(), &other_at);
                gpu.kernels_done(&mut enc, event);
                gpu_mark(gpu, timed, &mut enc, l, who, "the scratch's others laid out from RAM");
            }
            gpu.submit([enc.finish()]);
        }
        let read = (t1 - t0).as_secs_f64();
        (self.stats.ssd, self.stats.gpu, self.stats.cpu_experts) = (self.stats.ssd + read, self.stats.gpu + waited, self.stats.cpu_experts + t1.elapsed().as_secs_f64() - waited);
        (laps[3], laps[9], laps[4]) = (laps[3] + read, laps[9] + waited, laps[4] + t1.elapsed().as_secs_f64() - waited);
        Ok(Some(Plan { there, late, sent, cpu }))
    }

    /// `these` experts of layer `l` of a long piece through the scratch, as many at a time as it
    /// holds: read if RAM lacks them (waited for), laid out in the scratch by the GPU from RAM
    /// where it took the RAM that holds them (direct.rs,
    /// `scratch_copied`), or else packed into memory the GPU copies from, and computed there for the
    /// positions that picked them (`grouped`). Either way an expert's place in the scratch holds the
    /// same bytes. A pair's second piece packs into memory of its own (`Pair::from`), so that neither
    /// waits for the other's copies. `whole`: as `grouped`'s.
    #[allow(clippy::too_many_arguments)]
    fn through_scratch(&mut self, who: usize, l: usize, count: usize, picks: &[u32], these: &[usize], laps: &mut [f64; 10], whole: Option<(&[u32], usize)>) -> io::Result<()> {
        if these.is_empty() {
            return Ok(()); // a piece that is not long, or a layer with none
        }
        let (experts, one) = (self.experts, self.store.expert_bytes());
        let copied = self.scratch_copied();
        for round in these.chunks(self.grouped.slots.max(1)) {
            let ids: Vec<u32> = round.iter().map(|&e| (l * experts + e) as u32).collect();
            let places: Vec<(usize, u32)> = round.iter().enumerate().map(|(i, &e)| (e, i as u32)).collect();
            // A piece's second half copies a round its first half packed (the same experts, chosen
            // once by the whole piece, `Joint`), from the memory it was packed into, where no later
            // round of the first half's packed over it. That memory is not packed into again before
            // the first half's next layer, whose experts come after the second half's next layer up
            // to its picks, so after this copy.
            let intact = |packed: &[(Vec<u32>, usize)]| {
                let at = packed.iter().rposition(|(of, _)| *of == ids)?;
                let turn = packed[at].1;
                packed[at + 1..].iter().all(|&(_, t)| t != turn).then_some(turn)
            };
            if let Some(turn) = intact(&self.grouped.packed).filter(|_| who > 0 && whole.is_some()) {
                let t0 = Instant::now();
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(&self.grouped.from[turn].0, 0, &self.grouped.to, 0, (ids.len() * one) as u64);
                self.gpu.submit([enc.finish()]);
                self.grouped(who, l, count, picks, &places, On::Scratch, whole);
                self.stats.cpu_experts += t0.elapsed().as_secs_f64();
                laps[5] += t0.elapsed().as_secs_f64();
                continue;
            }
            let t0 = Instant::now();
            self.store.get(&ids)?;
            let t1 = Instant::now();
            // Each expert's place in the scratch is its place in the round: those the GPU reaches in
            // RAM it lays out there itself, the others are packed and copied there. A round the
            // first half of a piece packs whole is the second half's to copy (`Grouped::packed`).
            let (direct, packed): (Vec<usize>, Vec<usize>) = (0..ids.len()).partition(|&k| copied && self.direct.as_ref().is_some_and(|d| d.lays_out(l) && d.reaches(self.store.ram_at(ids[k], 0))));
            let mut waited = 0.0;
            if !packed.is_empty() {
                let (rounds, from) = match who {
                    0 => (self.grouped.rounds, &self.grouped.from),
                    _ => self.pair.as_ref().map(|pair| (pair.rounds, &pair.from)).expect("a pair's second piece"),
                };
                let turn = rounds % 2;
                let (from, at, copied, asked) = from[turn].clone();
                // The memory is free once the GPU has copied what it held the time before.
                if asked {
                    self.gpu.wait_for_gpu(copied);
                }
                self.gpu.reset(copied);
                waited = t1.elapsed().as_secs_f64();
                let these: Vec<u32> = packed.iter().map(|&k| ids[k]).collect();
                // Safety: `from` holds as many experts as the scratch, is mapped for the program's
                // life, and the GPU reads it only in the copies below, waited for before the next use.
                pack(&self.store, &these, unsafe { std::slice::from_raw_parts_mut(at, these.len() * one) });
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                match packed.len() == round.len() {
                    true => enc.copy_buffer_to_buffer(&from, 0, &self.grouped.to, 0, (these.len() * one) as u64),
                    false => packed.iter().enumerate().for_each(|(j, &k)| enc.copy_buffer_to_buffer(&from, (j * one) as u64, &self.grouped.to, (k * one) as u64, one as u64)),
                }
                self.gpu.signal_cpu(&mut enc, copied);
                self.gpu.submit([enc.finish()]);
                match who {
                    0 => {
                        let g = &mut self.grouped;
                        (g.from[turn].3, g.rounds) = (true, g.rounds + 1);
                        // A round packed in part is no round's to copy, but its memory was packed into.
                        if whole.is_some() {
                            g.packed.push((if packed.len() == round.len() { ids.clone() } else { vec![] }, turn));
                        }
                    }
                    _ => {
                        let pair = self.pair.as_mut().expect("a pair's second piece");
                        (pair.from[turn].3, pair.rounds) = (true, pair.rounds + 1);
                    }
                }
            }
            let t1 = t1 + std::time::Duration::from_secs_f64(waited);
            if !direct.is_empty() {
                // Nothing is written into their slots until the GPU has read them (`Store::gpu_reading`).
                let (d, store, gpu) = (self.direct.as_mut().expect("RAM the GPU took"), &mut self.store, &self.gpu);
                let event = d.reading(gpu, store, who, &direct.iter().map(|&k| ids[k]).collect::<Vec<u32>>());
                let places: Vec<direct::Place> = direct.iter().map(|&k| (l, [0, 1, 2].map(|part| store.ram_at(ids[k], part)), (k * one) as u64)).collect();
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                d.encode(gpu, &mut enc, 0, 0, &places);
                gpu.kernels_done(&mut enc, event);
                gpu.submit([enc.finish()]);
            }
            let t2 = Instant::now();
            self.grouped(who, l, count, picks, &places, On::Scratch, whole);
            self.gpu_moment_alone(l, who, "the late scratch's experts done");
            self.stats.ssd += (t1 - t0).as_secs_f64() - waited;
            self.stats.gpu += waited;
            self.stats.cpu_experts += t1.elapsed().as_secs_f64();
            (laps[3], laps[9], laps[4], laps[5]) = (laps[3] + (t1 - t0).as_secs_f64() - waited, laps[9] + waited, laps[4] + (t2 - t1).as_secs_f64(), laps[5] + t2.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// `these` experts of layer `l` for the positions of a long piece that picked them, on the
    /// GPU (k::experts_many, kquant_kernels::experts_many): each (expert, where its weights are:
    /// its slot in the layer's VRAM buffer, or with `scratch` its place there) is read once for up
    /// to `column` of its (position, pick) pairs, `room` pairs at a time, and each position's
    /// weighted sum of them is added to its sum of experts, in the order of its picks. A pair's
    /// numbers are its own, however the pairs are grouped; a position's sum still follows which
    /// of its experts the GPU computes, and in which of these calls, unless its pairs are all in
    /// one (`whole`): then VRAM's experts give a position by expert the bits they give it by
    /// position (kquant_kernels.rs, the test `experts_for_a_run_alone_and_by_expert`). With `whole`
    /// (a half of a piece that trades, `Joint`: the whole's picks and the half's first position
    /// there), the rounds are the whole piece's, each with the half's own pairs: a position's sum
    /// takes its experts in the order the piece alone gives it (k::many_sum leaves a position
    /// without pairs in a round as it was).
    #[allow(clippy::too_many_arguments)]
    fn grouped(&self, who: usize, l: usize, count: usize, picks: &[u32], these: &[(usize, u32)], on: On, whole: Option<(&[u32], usize)>) -> usize {
        let scratch = on != On::Hot;
        let (used, g) = (self.used, &self.grouped);
        let mut place = vec![NONE; self.experts];
        these.iter().for_each(|&(e, at)| place[e] = at);
        let (all, at) = whole.unwrap_or((picks, 0));
        // Every pair of theirs: (where its expert is, its position, which of the position's picks),
        // in rounds of at most `room`, each by expert, then by position: of `room` pairs whatever
        // their positions, or with `whole` of whole positions, in their order.
        let mut pairs: Vec<(u32, usize, usize)> = vec![];
        for t in 0..all.len() / (3 * used) {
            let row = &all[t * 3 * used..][..used];
            pairs.extend((0..used).filter(|&j| row[j] != NONE && place[row[j] as usize] != NONE).map(|j| (place[row[j] as usize], t, j)));
        }
        let rounds: Vec<Vec<(u32, usize, usize)>> = match g.whole {
            true => {
                let (mut rounds, mut start) = (vec![], 0);
                while start < pairs.len() {
                    let mut end = (start + g.room).min(pairs.len());
                    while end < pairs.len() && end > start && pairs[end].1 == pairs[end - 1].1 {
                        end -= 1; // back to the first pair of the position the room ends in
                    }
                    let mut round = pairs[start..end].to_vec();
                    round.sort_by_key(|pair| pair.0);
                    (rounds.push(round), start = end);
                }
                rounds
            }
            false => {
                pairs.sort_by_key(|pair| pair.0);
                pairs.chunks(g.room).map(|chunk| chunk.to_vec()).collect()
            }
        };
        // A half's own pairs of each of the whole's rounds, at its positions.
        let rounds: Vec<Vec<(u32, usize, usize)>> = match whole {
            None => rounds,
            Some(_) => (rounds.into_iter())
                .map(|round| round.into_iter().filter(|pair| (at..at + count).contains(&pair.1)).map(|(e, t, j)| (e, t - at, j)).collect::<Vec<_>>())
                .filter(|round| !round.is_empty())
                .collect(),
        };
        let total = rounds.iter().map(|round| round.len()).sum();
        // A pair's second piece's own: its h′ and its picks' weights.
        let (binds, sum) = match (who, self.pair.as_ref()) {
            (0, _) | (_, None) => ([&g.hot[l], &g.scratch[l], &g.scratch_big[l]], &g.sum),
            (_, Some(pair)) => ([&pair.hot[l], &pair.scratch[l], &pair.scratch_big[l]], &pair.sum),
        };
        let binds = binds[on as usize];
        let (column, parts, tiles) = match g.long.as_ref().filter(|long| count >= long.from) {
            Some(long) => (long.column, long.parts[l], long.tiles),
            None => (g.column, g.parts[l], g.tiles),
        };
        for chunk in &rounds {
            let mut take = vec![NONE; count * used];
            let of_up_to = |column: usize| {
                let (mut columns, mut first) = (vec![], 0);
                for expert in chunk.chunk_by(|a, b| a.0 == b.0) {
                    for start in (0..expert.len()).step_by(column) {
                        columns.extend([expert[0].0 * if scratch { g.unit } else { g.units_of[l] }, (first + start) as u32, (expert.len() - start).min(column) as u32, 0]);
                    }
                    first += expert.len();
                }
                columns
            };
            let columns = of_up_to(column[0]);
            let columns_down = (g.column[0] != g.column[1]).then(|| of_up_to(column[1])); // a buffer of their own then
            chunk.iter().enumerate().for_each(|(pair, &(_, t, j))| take[t * used + j] = pair as u32);
            let xrow: Vec<u32> = chunk.iter().map(|pair| pair.1 as u32).collect();
            self.gpu.queue.write_buffer(&g.columns, 0, &slot_bytes(&columns));
            if let Some(down) = &columns_down {
                self.gpu.queue.write_buffer(&g.columns_down, 0, &slot_bytes(down));
            }
            self.gpu.queue.write_buffer(&g.xrow, 0, &slot_bytes(&xrow));
            self.gpu.queue.write_buffer(&g.take, 0, &slot_bytes(&take));
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                let mut run = |kernel: usize, bind: &BindGroup, x: usize, [y, z]: [u32; 2]| {
                    pass.set_pipeline(&self.pipes[kernel]);
                    pass.set_bind_group(0, bind, &[]);
                    pass.dispatch_workgroups(x as u32, y, z);
                };
                let down = columns_down.as_ref().unwrap_or(&columns).len() / 4;
                let columns = columns.len() / 4;
                run(parts[0], &binds[0], columns, tiles[0]);
                run(parts[1], &binds[1], columns, tiles[0]);
                run(g.kernels[3], &g.act, self.store.ff / 64, [chunk.len() as u32, 1]);
                run(parts[2], &binds[2], down, tiles[1]);
                run(g.kernels[4], sum, self.d / 64, [count as u32, 1]);
            }
            self.gpu.submit([enc.finish()]);
        }
        total
    }

    /// The CPU's part of a batch's layer `l`: the picked experts VRAM does not hold, and those of
    /// VRAM's that `lent` gives it (`scratch_choice`), each read
    /// from RAM once for all the positions that picked it (cpu::experts_many, which gives each
    /// what cpu::experts gives it alone), and their weighted sums per position in the order of
    /// the picks, as a step adds them. First those RAM holds, while the SSD reads the others
    /// and then `ahead` (the next layer's), then the others CHUNK at a time as they arrive.
    /// Returns the experts it computed, for `settle`.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn cpu_layer(&mut self, who: usize, l: usize, x: &[f32], picks: &[u32], count: usize, ahead: &[u32], sent: &[bool], lent: &[bool], sums: &mut [f32], bar: Option<*mut u8>) -> io::Result<Vec<u32>> {
        let (d, used, experts) = (self.d, self.used, self.experts);
        let t1 = Instant::now();
        // The experts, those RAM holds and then those it lacks, each in the order first picked,
        // each with its positions; and every (position, pick) the CPU computes: its expert's
        // job, its place there, its weight.
        let (mut ids, mut seen): (Vec<u32>, _) = (vec![], vec![false; experts]);
        for t in 0..count {
            for &e in &picks[t * 3 * used..][..used] {
                let id = (l * experts + e as usize) as u32;
                let gone = sent.get(e as usize).is_some_and(|&s| s); // the GPU computes it from the scratch
                let mine = self.slot[id as usize] == NONE || lent.get(e as usize).is_some_and(|&c| c); // VRAM's that the CPU takes (`scratch_choice`)
                if mine && !gone && !std::mem::replace(&mut seen[e as usize], true) {
                    ids.push(id);
                }
            }
        }
        ids.sort_by_key(|&id| !self.store.holds(id)); // stable: each kind stays in the order first picked
        let held = ids.iter().filter(|&&id| self.store.holds(id)).count();
        let mut job_of = vec![usize::MAX; experts];
        ids.iter().enumerate().for_each(|(k, &id)| job_of[id as usize % experts] = k);
        let mut jobs: Vec<(u32, Vec<usize>)> = ids.iter().map(|&id| (id, vec![])).collect();
        let mut pairs = vec![];
        for t in 0..count {
            let row = &picks[t * 3 * used..][..3 * used];
            for j in 0..used {
                let k = job_of[row[j] as usize];
                if k == usize::MAX {
                    match sent.get(row[j] as usize) {
                        Some(true) => self.stats.from_ram += 1,
                        _ => self.stats.from_vram += 1,
                    }
                    continue;
                }
                pairs.push((t, k, jobs[k].1.len(), f32::from_bits(row[used + j])));
                jobs[k].1.push(t);
            }
        }
        let late = self.store.late;
        let mut ssd = Instant::now();
        self.store.get(&ids[..held])?;
        self.store.prefetch(&ids[held..])?;
        self.store.prefetch(ahead)?;
        let mut waited = ssd.elapsed();
        moment(l, who, "the CPU's experts asked for");
        let groups: Vec<std::ops::Range<usize>> = std::iter::once(0..held).chain((held..ids.len()).step_by(CHUNK).map(|s| s..(s + CHUNK).min(ids.len()))).collect();
        if self.many.len() < groups.len() {
            self.many.resize_with(groups.len(), Default::default);
        }
        for (g, range) in groups.iter().enumerate() {
            if g > 0 {
                ssd = Instant::now();
                self.store.get(&ids[range.clone()])?;
                waited += ssd.elapsed();
            }
            cpu::experts_many(&self.store, &jobs[range.clone()], x, &mut self.many[g]);
        }
        moment(l, who, "the CPU's experts computed");
        // Each position's sum in the order of its picks, as a step adds them: a pair's output is
        // in its group's results, after those of the group's experts before its own.
        let mut place = vec![(0, 0); jobs.len()];
        for (g, range) in groups.iter().enumerate() {
            range.clone().fold(0, |at, k| {
                place[k] = (g, at);
                at + jobs[k].1.len()
            });
        }
        // Over the pool's threads by positions where the pairs are many (some 0.7 ms on the main
        // thread for a piece of 1,024 at a full context's experts): `pairs` go in the positions'
        // order, so each task adds its positions' pairs as the main thread would, in that order.
        let tasks = if pairs.len() >= 512 { 16 } else { 1 };
        let per = count.div_ceil(tasks).max(1);
        let (many, to, bar) = (&self.many, sums.as_mut_ptr() as usize, bar.map(|b| b as usize));
        let add = |task: usize| {
            let positions = task * per..(task * per + per).min(count);
            if positions.is_empty() {
                return;
            }
            let from = pairs.partition_point(|pair| pair.0 < positions.start);
            let mine = pairs[from..].iter().take_while(|pair| pair.0 < positions.end);
            let Some(bar) = bar else {
                // Safety: these positions' rows of `sums` are this task's alone.
                let rows = unsafe { std::slice::from_raw_parts_mut((to as *mut f32).add(positions.start * d), positions.len() * d) };
                rows.fill(0.0);
                for &(t, k, i, w) in mine {
                    let (g, first) = place[k];
                    let out = &many[g].out[(first + i) * d..][..d];
                    for (sum, o) in rows[(t - positions.start) * d..][..d].iter_mut().zip(out) {
                        *sum += w * o;
                    }
                }
                return;
            };
            // Each position's sum added up in a row of the task's own, in the same order from zero, then written once into
            // VRAM over the card's link (a read of that memory would cross the link too), and its writes seen landed there
            // before the caller submits the layer that reads them (`gpu::landed`).
            let (mut row, mut mine) = (vec![0.0f32; d], mine.peekable());
            for t in positions.clone() {
                row.fill(0.0);
                while let Some(&&(_, k, i, w)) = mine.peek().filter(|pair| pair.0 == t) {
                    let (g, first) = place[k];
                    let out = &many[g].out[(first + i) * d..][..d];
                    for (sum, o) in row.iter_mut().zip(out) {
                        *sum += w * o;
                    }
                    mine.next();
                }
                // Safety: row t of the mapped sum is this task's alone, and the mapping holds `count` rows of d floats.
                unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), (bar as *mut f32).add(t * d), d) };
            }
            // Safety: the last word this task wrote, in VRAM mapped for the program's life.
            unsafe { crate::gpu::landed((bar as *const u8).add((positions.end * d - 1) * 4)) };
        };
        match tasks {
            1 => add(0),
            _ => cpu::run(tasks, &add),
        }
        let s = &mut self.stats;
        s.ssd += waited.as_secs_f64();
        s.cpu_experts += (t1.elapsed() - waited).as_secs_f64();
        s.from_ram += pairs.iter().filter(|p| p.1 < held).count();
        s.from_ssd += pairs.iter().filter(|p| p.1 >= held).count();
        if timeline().is_some() {
            COUNTED.with(|c| c.borrow_mut()[who.min(1)][..2].iter_mut().zip([ids.len(), pairs.len()]).for_each(|(a, b)| *a += b));
        }
        s.late += self.store.late - late;
        Ok(ids)
    }
}
