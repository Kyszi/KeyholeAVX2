//! The head (`--head`): its drafts, a pass that checks them in one run of the model, and that
//! run in two halves (`Split`).

use super::*;

/// Whether a pass's moves are packed beside its draft steps (`Qwen4::drafts`); with
/// KEYHOLE_PACK_BESIDE=0 in the environment, in the first step's shadow as before.
fn pack_beside() -> bool {
    static BESIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BESIDE.get_or_init(|| std::env::var_os("KEYHOLE_PACK_BESIDE").map_or(true, |v| v != "0"))
}

/// With KEYHOLE_HEAD_PROFILE=1 (and with KEYHOLE_JOBS, which times the model's kernels so, jobs.rs), every
/// kernel of a draft step on the GPU's clock, each in a pass of its own with a stamp after it (results/qwen-kernels.md, "The eleventh pass"); with =2, the step
/// as it runs, a stamp before and after it; with =3, as =2, and the CPU waits after the
/// submission until the GPU has begun the step (`Gpu::started`; results/qwen-kernels.md, "The
/// twelfth pass"). All: the CPU's seconds encoding and submitting it, and from its submission to
/// the CPU's seeing it done. A pass's first step and the later ones apart, averages printed
/// every 128 first steps.
struct Profile {
    pool: vk::QueryPool,
    start: vk::Event, // =3: set by the GPU where the step begins
    single: bool,     // the pass before had no draft: its first step comes after a step
    sums: [Vec<f64>; 3],
    steps: [usize; 3],
    cpu: [[f64; 3]; 3], // [kind]: encoding and submitting; from the submission to the step seen done; =3, to its start seen
    /// The step's kind (0: a pass's first), its places, when `head_run` began, when it submitted,
    /// and with =3 when the CPU saw the GPU begin it.
    pending: Option<(usize, u32, Instant, Instant, Option<Instant>)>,
}

/// The kernels of a draft step in the order `head_run` dispatches them (open.rs).
const PROFILED: [&str; 36] = [
    "input norms", "eh_proj, the embedding's half", "eh_proj, the streams' half (4 rows)",
    "attn mixer: x and its norm", "attn mixer: down", "(lowrank, a batch's)", "(up, a batch's)", "(combine, a batch's)", "attn mixer: up and output", "attention: q, k, v", "attention: prep and cache", "indexer: q and k", "indexer: prep", "indexer: pool",
    "indexer: scores", "indexer: select", "(attention scores, short runs')", "attention: attend, by class", "attention: the classes joined", "attention: out", "ffn mixer: x and its norm", "ffn mixer: down", "ffn mixer: up and output", "router", "picks", "shared expert: gate and up", "shared expert: swiglu", "shared expert: down", "experts: gate and up", "experts: down", "after the experts", "output mixer: down", "output mixer: up and output", "logits", "ten largest: parts", "ten largest: merge",
];

fn profile() -> &'static std::sync::Mutex<Option<Profile>> {
    static PROFILE: std::sync::OnceLock<std::sync::Mutex<Option<Profile>>> = std::sync::OnceLock::new();
    PROFILE.get_or_init(|| std::sync::Mutex::new(None))
}

/// Whether a draft step's commands are encoded during the wait for the step before (`Head::ahead`).
fn encode_ahead() -> bool {
    static AHEAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var_os("KEYHOLE_HEAD_AHEAD").map_or(true, |v| v != "0") && profiling() == 0)
}

fn profiling() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("KEYHOLE_HEAD_PROFILE").ok().and_then(|v| v.parse().ok()).unwrap_or(super::jobs::on() as u8))
}

/// The head's flags, for every command that writes: --head FILE loads the head that drafts
/// further tokens and writes with it (`Qwen4::write`); --draft K: at most K drafts a pass
/// (DRAFT; 0: the head is loaded and only keeps up); --sure P: a pass drafts on while the
/// head's confidence stays at P or above, at every depth (not given: BY_RULE). Returns the file,
/// the most drafts and the most a pass copies from the context (lookup.rs: by KEYHOLE_LOOKUP and
/// whether --no-wait is given; none where the head makes none), for `open_with`, and the
/// confidence, for `Qwen4::sure`.
pub fn head_flags(args: &[String]) -> io::Result<(Option<(std::path::PathBuf, usize, usize)>, f64)> {
    let head = value(args, "--head", "a value")?; // as mtp.rs `mode` says it
    let sure = match value(args, "--sure", "a number")? {
        None => BY_RULE,
        Some(p) => p.parse().ok().filter(|p: &f64| !p.is_nan()).ok_or_else(|| wrong(format!("--sure is {p}: it takes a number")))?,
    };
    let (draft, copied) = draft_counts(args)?;
    Ok((head.map(|file| (Path::new(file).to_path_buf(), draft, copied)), sure))
}

/// The text after flag `name`, if it is given; an error that says it needs `what` where nothing follows it.
fn value<'a>(args: &'a [String], name: &str, what: &str) -> io::Result<Option<&'a str>> {
    match args.iter().position(|a| a == name) {
        None => Ok(None),
        Some(i) => args.get(i + 1).filter(|v| !v.is_empty() && !v.starts_with("--")).map(|v| Some(v.as_str())).ok_or_else(|| wrong(format!("{name} needs {what} after it"))),
    }
}

fn wrong(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what)
}

/// The most drafts a pass makes (--draft, DRAFT) and the most it copies from the context (lookup.rs), with a head.
pub(super) fn draft_counts(args: &[String]) -> io::Result<(usize, usize)> {
    let draft = match value(args, "--draft", "a number")? {
        None => DRAFT,
        Some(k) => k.parse().map_err(|_| wrong(format!("--draft is {k}: it takes a whole number of drafts, such as 8")))?,
    };
    let copied = if draft > 0 { lookup::room(args.iter().any(|a| a == "--no-wait")) } else { 0 };
    Ok((draft, copied))
}

/// `head_flags`, with the head chosen by --mtp default|off|FILE or --no-mtp too (mtp.rs) for the model at `model`.
/// Without those flags, `head_flags` as it is.
pub fn head_choice(args: &[String], model: &Path) -> io::Result<(Option<(std::path::PathBuf, usize, usize)>, f64)> {
    let mode = super::mtp::mode(args)?;
    let (strict, sure) = head_flags(args)?;
    match mode {
        None | Some(super::mtp::Mode::Strict(_)) => Ok((strict, sure)),
        Some(_) => {
            let g = crate::sources::read_model(model)?;
            let (draft, copied) = draft_counts(args)?;
            Ok((super::mtp::choose(args, model, &g)?.map(|file| (file, draft, copied)), sure))
        }
    }
}

/// A copy out of the context for a pass (`Qwen4::copy_found`): where its match ends and how long
/// it is (`Lookup::find`), how many drafts it may make, and the floor they keep to.
struct Copy {
    end: usize,
    len: usize,
    room: usize,
    floor: f64,
}

/// The head's list where it grows (KEYHOLE_HEAD_SEEN=N beside KEYHOLE_HEAD_LIST=K): after the vocabulary's first K
/// tokens and the control tokens, each token the context comes to hold, in the order they come, up to N of them
/// (`Qwen4::head_seen`). A reply's rarer tokens are mostly ones its context already holds (a name, a path, a word of
/// the request), so a short list with them drafts what a long one does, and a draft step's output product reads fewer
/// rows. A draft is checked by the model whatever list it came from, so the text is the same. The rows past the
/// list's length are zeros, and the ten are found among the list's alone (k::top10_live). A row is written into VRAM
/// with the next commands sent, so a token is drafted from the pass after the one that first holds it.
pub(super) struct Seen {
    pub(super) room: usize,                   // rows the list may still take
    pub(super) place: Vec<u32>,               // [vocabulary]: a token's place in the list, or NONE
    pub(super) out: Vec<u8>,                  // the head's output matrix as its file has it, every token's row
    pub(super) logits: Buffer,                // the list's rows of it in VRAM, split (`mxfp4::split`), `rows_most` of them
    pub(super) rows: Option<*mut u8>,         // the list's rows of the head's embedding in RAM, by place (`Chain`)
    pub(super) count: Option<(Buffer, u64)>,  // where k::top10_live reads the list's length
    pub(super) blocks: usize,                 // blocks of 32 weights a row
    pub(super) body: usize,                   // bytes of a block's codes
    pub(super) rows_most: usize,              // the list at its longest
    pub(super) fixed: usize,                  // the list's tokens at the load: the first K and the control tokens
    pub(super) added: usize,                  // tokens the context gave the list
    pub(super) anew: usize,                   // times the context's tokens left it for room (`Qwen4::head_seen_anew`)
}

/// The share of its room the list keeps free where a prompt's piece begins: with less, the tokens the context gave it
/// leave, and its latest ones come back into half the room (`Qwen4::head_seen_anew`).
const SEEN_FREE: usize = 8;

/// The head that drafts further tokens (module documentation; docs/qwen4-mtp.md): its runs on
/// the layers' buffers (`head_run`), and what it keeps.
pub(super) struct Head {
    pub(super) seen: Option<Seen>, // its list where it grows with the context's tokens
    pub(super) table: Vec<u8>, // its token_embd as its file has it (Q4_0, or Q8_0 where `q8`): the CPU decodes a token's row
    pub(super) q8: bool,
    pub(super) params: Buffer, // its run's `Pos`; pad0: how many rows before its own a position's residual is in x (k::head_in)
    pub(super) fan: Buffer,    // the same run as four positions a position: the product over each stream's residual
    pub(super) x: Buffer,      // the layers' x, [position][4][d]: the residuals it reads, then its own
    pub(super) last: Buffer,   // [4][d]: the residual of the position before those whose residuals x holds
    /// Its normed inputs and the embedding's half of eh_proj; the streams' half (four positions
    /// a position); the first mixer and what the cache keeps of a position; the rest of the
    /// layer, the output mixer and the logits.
    pub(super) jobs: [Vec<Job>; 4],
    pub(super) state: [Buffer; 4], // its cache, as an attention layer's: keys, values, the indexer's raw keys and pooled keys
    /// Where a draft step's last job leaves its ten most likely tokens and their logits, and the
    /// staging buffer they are read from (k::TOP10). None: the CPU finds them in the logits
    /// (`head_top`).
    pub(super) top: Option<(Buffer, Buffer)>,
    /// Where `top` is in RAM (Flash-Next's head): the CPU reads the ten there once the GPU sets
    /// the event behind the step's kernels (`Gpu::kernels_done`), with no copy and no call into
    /// wgpu. Waiting through wgpu's mapping, a step's ten came 0.4 to 0.9 ms after its kernels,
    /// and the CPU's polling held back the moves' submission on the packer's thread.
    pub(super) top_host: Option<(*const u8, vk::Event)>,
    /// With KEYHOLE_HEAD_LIST, the tokens its logits are of, in their order (open.rs): its ten
    /// most likely are places in this list. None: all of the vocabulary.
    pub(super) list: Option<Vec<u32>>,
    /// A draft step's commands, encoded while the CPU waits for the step before (`head_top`), for
    /// the next one (`head_run`): every draft step's are the same, what changes is written into
    /// its buffers. Where the ten are in RAM (`top_host`); KEYHOLE_HEAD_AHEAD=0: encoded when
    /// the step is due, as before.
    pub(super) ahead: Option<wgpu::CommandBuffer>,
    /// [SHORT][4][d]: a checking run's residuals as its output left them in x, saved by the
    /// head's catch-up behind that output (`behind`), for `take_back` to make `last` of the
    /// last position that stays.
    pub(super) saved: Buffer,
    /// What the next pass's first draft step run behind a pass's output needs (`guess_step`);
    /// None where the ten are not in RAM (`top_host`), or with KEYHOLE_GUESS=0 or
    /// KEYHOLE_HEAD_PROFILE (`guessing`).
    pub(super) guessing: Option<Guessing>,
    /// What the next pass's further draft steps need to run on the GPU behind its first (`Chain`);
    /// None without `guessing`, without a list (`list`), or with KEYHOLE_CHAIN=0 (`chaining`).
    pub(super) chain: Option<Chain>,
}

/// Whether the next pass's further draft steps run on the GPU behind its first on the guess, with
/// no word from the CPU between two of them (`Chain`). KEYHOLE_CHAIN=0: each waits for the CPU to
/// read the step before and give it its token, as before.
pub(super) fn chaining() -> bool {
    static CHAIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CHAIN.get_or_init(|| std::env::var_os("KEYHOLE_CHAIN").map_or(true, |v| v != "0"))
}

/// KEYHOLE_REJECT=1: where the caller's draws are known (`Qwen4::draws`), the head's drafts are drawn
/// from its distribution and kept by rejection sampling (`Qwen4::reject_draft`, `Qwen4::decided`);
/// off unless set, since the text a seed gives is then another (its distribution is the same).
fn reject() -> bool {
    static REJECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REJECT.get_or_init(|| std::env::var_os("KEYHOLE_REJECT").is_some_and(|v| v == "1"))
}

/// The floors of the first three drafts (`Qwen4::floor`) in the mode the pass writes in (`no_wait`):
/// SURE, and SAMPLED where the caller draws and no call is being written. KEYHOLE_SURE=P sets the
/// first and KEYHOLE_SURE_DRAWN=P the second, in either mode: the app's, for the files whose
/// experts VRAM and RAM hold, where a draft taken back costs a pass a position and no read from the
/// drive.
fn first_floors(no_wait: bool) -> (f64, f64) {
    let [sure, drawn, ..] = floors_set();
    (sure.unwrap_or(SURE[no_wait as usize]), drawn.unwrap_or(SAMPLED[no_wait as usize]))
}

/// The floors past the third draft (`Qwen4::floor`): DEEP, and none where the caller draws and no
/// call is being written. For measurement, KEYHOLE_DEEP=P sets the first and KEYHOLE_DEEP_DRAWN=P
/// the second.
fn deep_floors() -> (f64, f64) {
    let [.., deep, deep_drawn] = floors_set();
    (deep.unwrap_or(DEEP), deep_drawn.unwrap_or(f64::INFINITY))
}

/// The floors the variables set, read once: KEYHOLE_SURE, KEYHOLE_SURE_DRAWN, KEYHOLE_DEEP and
/// KEYHOLE_DEEP_DRAWN, each a number where it is set. A value that is not one (`0,9`) is refused at
/// the load (`check_floors`), with the variable named, and not at the first reply that drafts.
fn floors_read() -> &'static Result<[Option<f64>; 4], String> {
    static FLOORS: std::sync::OnceLock<Result<[Option<f64>; 4], String>> = std::sync::OnceLock::new();
    FLOORS.get_or_init(|| floors_of(|name| std::env::var(name).ok()))
}

/// The floors of KEYHOLE_SURE, KEYHOLE_SURE_DRAWN, KEYHOLE_DEEP and KEYHOLE_DEEP_DRAWN as `var` gives them.
fn floors_of(var: impl Fn(&str) -> Option<String>) -> Result<[Option<f64>; 4], String> {
    let mut floors = [None; 4];
    for (floor, name) in floors.iter_mut().zip(["KEYHOLE_SURE", "KEYHOLE_SURE_DRAWN", "KEYHOLE_DEEP", "KEYHOLE_DEEP_DRAWN"]) {
        if let Some(v) = var(name) {
            *floor = Some(v.parse::<f64>().ok().filter(|p| !p.is_nan()).ok_or_else(|| format!("{name} is {v:?}: it takes a number, the confidence a draft needs, such as 0.9"))?);
        }
    }
    Ok(floors)
}

fn floors_set() -> [Option<f64>; 4] {
    *floors_read().as_ref().unwrap_or_else(|e| panic!("{e}"))
}

/// Refuses, at the load, a floor's variable set to what is not a number (`floors_read`).
pub(super) fn check_floors() -> io::Result<()> {
    floors_read().as_ref().map(drop).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.clone()))
}

/// A chain's next step runs on the GPU while the head's confidence there is at the floor less this
/// share of it (k::HEAD_NEXT, in f32): the CPU's own rule (`Qwen4::drafts`, in f64) then never
/// asks for a step the chain did not run, and a step the chain ran that the rule does not keep is
/// run on nothing the text needs.
pub(super) const MARGIN: f64 = 0.999;

/// The next pass's draft steps after its first, run on the GPU behind it on the guess
/// (`Qwen4::guess_step`): after each step k::HEAD_NEXT puts its ten into RAM and does what the CPU
/// did before the next step, which then runs with its workgroups from `args` (none where the pass
/// would draft no further). The CPU reads each step's ten from RAM behind the step's event and keeps
/// by its own rule what its own steps would have made (`drafts`; `head_run` takes a step the chain
/// ran, `head_top` reads it): every step the same kernels on the same inputs as the CPU gives them,
/// so the same drafts and the same bits. Where the chain stopped before the pass does (a copy out
/// of the context drafts on, lookup.rs), the pass runs the next step itself, as before.
pub(super) struct Chain {
    pub(super) next: Job,                         // k::HEAD_NEXT
    pub(super) calls: Vec<(usize, wgpu::BindGroup)>, // a draft step's kernels, each dispatched with its workgroups from `args`
    pub(super) args: Buffer,                      // [calls][3]: the next step's workgroups, or none
    pub(super) state: Buffer,                     // k::HEAD_NEXT's own words, cleared when a chain begins
    pub(super) at: *mut u32,                      // the chain's words in RAM (k::CHAIN_HEADER, CHAIN_SLOT, CHAIN_FLAGS)
    /// A word in RAM neither the CPU nor the GPU caches, read by every k::HEAD_NEXT: not 0 once
    /// the pass wants no further step of the chain (`Qwen4::chain_halt`), so that the steps after
    /// the one under way run on nothing.
    pub(super) halt: *mut u32,
    pub(super) events: Vec<vk::Event>,            // [step - 1]: set once the step's ten are in RAM
    pub(super) sent: usize,                       // the steps of the last chain sent, whose last event is still to be seen
    /// The chain's commands after its first step, encoded while the CPU waits for the GPU
    /// (`Qwen4::chain_ahead`) and kept until a chain sends them, in command buffers that are made
    /// alike for every chain: [2 (j - 1)] k::HEAD_NEXT after step j and its event, [2 j - 1] step
    /// j + 1 on the workgroups k::HEAD_NEXT gives it; a chain of n steps sends the first 2 n - 1.
    /// Encoded in the output's shadow as the chain is sent, 120 kernels took the CPU some 0.2 to
    /// 0.5 ms, and the logits and the guess came late by as much.
    pub(super) ahead: Vec<Option<wgpu::CommandBuffer>>,
    /// With KEYHOLE_STEP_SHAPES' `chain=raw`, `calls` again, for calls.rs to record past wgpu's checks.
    pub(super) raw: Option<Vec<crate::calls::Call>>,
    /// With KEYHOLE_TIMES, the GPU's clock around a chain's steps, and what it said of them so far.
    pub(super) clock: Option<vk::QueryPool>,
    pub(super) took: ChainTook,
}

/// Microseconds on the GPU's clock: a chain's first steps, its later ones, and what lies between two (k::HEAD_NEXT).
#[derive(Default)]
pub(super) struct ChainTook {
    first: Vec<f32>,
    later: Vec<f32>,
    between: Vec<f32>,
}

/// The clock's places a chain takes: before and after its first step; then after each k::HEAD_NEXT and each further step.
pub(super) const CHAIN_PLACES: u32 = 2 * (SHORT as u32 + 1);

impl ChainTook {
    /// A chain of `sent` steps whose places are `at` and whose step j + 1 ran where `ran(j + 1)`.
    fn take(&mut self, at: &[u64], sent: usize, ran: impl Fn(usize) -> bool) {
        let us = |from: usize, to: usize| (at[to] as f64 - at[from] as f64) as f32 / 1e3;
        self.first.push(us(0, 1));
        for j in (1..sent).take_while(|&j| ran(j + 1)) {
            self.between.push(us(2 * j - 1, 2 * j));
            self.later.push(us(2 * j, 2 * j + 1));
        }
    }

    /// For `run`'s account; None where no chain was timed.
    pub(super) fn said(&self) -> Option<String> {
        let median = |all: &[f32]| {
            let mut all = all.to_vec();
            all.sort_by(f32::total_cmp);
            all.get(all.len() / 2).copied().unwrap_or(0.0)
        };
        (!self.first.is_empty()).then(|| format!("on the GPU's clock, us at the median: a chain's first step {:.0} ({} of them), a later one {:.0} ({}), between two {:.0}", median(&self.first), self.first.len(), median(&self.later), self.later.len(), median(&self.between)))
    }
}

impl Chain {
    /// Command buffer `k` of `ahead`, where it is not made. False where it is.
    fn encode(&mut self, gpu: &Gpu, pipes: &[ComputePipeline], k: usize) -> bool {
        if self.ahead[k].is_some() {
            return false;
        }
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        match k % 2 {
            0 => {
                dispatch(&mut enc.begin_compute_pass(&Default::default()), pipes, std::slice::from_ref(&self.next), 1);
                gpu.kernels_done(&mut enc, self.events[k / 2]);
                self.clock.iter().for_each(|&clock| gpu.stamp(&mut enc, clock, k as u32 + 2, None));
            }
            _ if self.raw.is_some() => {
                use crate::calls::Groups;
                let raw: Vec<&crate::calls::Call> = self.raw.iter().flatten().collect();
                let calls: Vec<_> = crate::calls::by_level(&raw).into_iter().map(|i| (raw[i], Groups::From(12 * i as u64))).collect();
                crate::calls::record(gpu, &mut enc, &calls, Some(&self.args));
            }
            _ => {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for (i, (kernel, bind)) in self.calls.iter().enumerate() {
                    pass.set_pipeline(&pipes[*kernel]);
                    pass.set_bind_group(0, bind, &[]);
                    pass.dispatch_workgroups_indirect(&self.args, 12 * i as u64);
                }
            }
        }
        if k % 2 == 1 {
            self.clock.iter().for_each(|&clock| gpu.stamp(&mut enc, clock, k as u32 + 2, None));
        }
        self.ahead[k] = Some(enc.finish());
        true
    }

    /// `ahead` for chains of at most `steps` steps, made anew where it was for another number.
    fn steps(&mut self, steps: usize) {
        if self.ahead.len() != 2 * steps - 1 {
            self.ahead = (0..2 * steps - 1).map(|_| None).collect();
        }
    }

    /// The first command buffer `ahead` lacks (`encode`) for chains of at most `steps` steps, of
    /// those a chain of `most` sends; false where none lacks.
    pub(super) fn encode_one(&mut self, gpu: &Gpu, pipes: &[ComputePipeline], steps: usize, most: usize) -> bool {
        self.steps(steps);
        match self.ahead[..2 * most - 1].iter().position(|made| made.is_none()) {
            Some(k) => self.encode(gpu, pipes, k),
            None => false,
        }
    }
}

/// A chain sent behind the guess (`Chain`), as far as the pass has read it: the position of its
/// first step, the steps it runs at most, the steps read, and the most likely token of the last.
pub(super) struct ChainNow {
    pos: usize,
    steps: usize,
    read: usize,
    best: u32,
}

/// A draft step's kernels for one token in the order `step_kernels` dispatches them (`dispatch`'s
/// choice of kernel for each count), each with its workgroups; those with none left out. For a
/// chain (`Chain::calls`, and k::HEAD_NEXT's table of their workgroups).
pub(super) fn step_calls(jobs: [&[Job]; 4]) -> Vec<(usize, wgpu::BindGroup, [u32; 3])> {
    jobs.into_iter()
        .zip([1, 4, 1, 1])
        .flat_map(|(jobs, count)| jobs.iter().map(move |j| (j, count)))
        .filter_map(|(j, count)| {
            let (kernel, bind, groups) = match &j.batch {
                Some(many) if count > 1 => {
                    let (_, kernel, bind, [t, y, z]) = many.iter().find(|m| count <= m.0).expect("a product's kernel for every length of run");
                    (*kernel, bind.clone(), [count.div_ceil(*t as usize) as u32, *y, *z])
                }
                _ => (j.kernel, j.bind.clone(), j.groups(count)),
            };
            groups.iter().all(|&n| n > 0).then_some((kernel, bind, groups))
        })
        .collect()
}

/// The next pass's first draft step behind a pass's output, on a guess (`Qwen4::guess_found`,
/// `guess_step`, `guess_given`): the most likely token after each position of the run, found on
/// the GPU (k::BEST, two rounds); and in RAM, for the step, what the CPU makes of them: the step's
/// `Pos`, the row of the residual it starts from, and the token's row of the head's embedding.
pub(super) struct Guessing {
    /// k::BEST's two rounds on a step's logits (`logits_buffer`) and on a checking run's (`logits_all`).
    pub(super) jobs: [[Job; 2]; 2],
    pub(super) last_row: Job,        // k::COPY_ROW: `Head::saved`'s row `row` into `Head::last`
    pub(super) row: Buffer,          // that row's number, copied in from `given`
    pub(super) found: *const u32,    // in RAM: [position][2], k::BEST's places and their integers
    /// In RAM: the step's `Pos` (its run's and its fan's), the row, each in 16 bytes; then from
    /// byte GIVEN the token's row of the head's embedding. The GPU copies them in.
    pub(super) given: Buffer,
    pub(super) given_at: *mut u8,
    /// Set by the GPU once the best are in RAM; by the CPU once `given` is filled; by the GPU once
    /// the step's ten are in RAM (`Head::top_host`'s place, under an event of their own).
    pub(super) events: [vk::Event; 3],
}

/// Where the embedding's row starts in `Guessing::given`.
pub(super) const GIVEN: usize = 48;

/// Whether the next pass's first draft step runs behind a pass's output on a guess (`guess_step`;
/// results/qwen-kernels.md, "The thirteenth pass"). KEYHOLE_GUESS=0: as before; and not where
/// KEYHOLE_HEAD_PROFILE times the first step as it is submitted.
pub(super) fn guessing() -> bool {
    static GUESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *GUESS.get_or_init(|| std::env::var_os("KEYHOLE_GUESS").map_or(true, |v| v != "0") && profiling() == 0)
}

/// Whether a pass's work that waits for no pick runs behind its run's output, while the CPU
/// reads the logits and picks (results/qwen-kernels.md, "The twelfth pass"): the head's
/// catch-up of a checking run's positions, all of them as if every draft stays, and of a run of
/// one position its last layer's write-back; and a run of one position leaves its moves to the
/// next pass's first draft step, on the copy engine, as a checking run does. Before, the moves'
/// copies and the catch-up came after the picks on wgpu's queue, and the next pass's first
/// draft step waited for them. KEYHOLE_BEHIND=0: as before. The same kernels on the same
/// inputs: the same bits.
pub(super) fn behind() -> bool {
    static BEHIND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BEHIND.get_or_init(|| std::env::var_os("KEYHOLE_BEHIND").map_or(true, |v| v != "0"))
}

/// `head_run`'s `keep` for a catch-up behind a checking run's output (`behind`): every row of
/// the run's residuals into `Head::saved`, `last` left as it is.
pub(super) const ALL: usize = usize::MAX;

/// A run's commands behind its last layer, encoded by the thread that makes the next runs'
/// commands while the CPU computes the run's layers (step.rs, `behind_ahead`): `guess_found`'s
/// best, for (count, checked), and `head_run`'s catch-up, for (count, keep, back). Each is taken
/// only by the call it was made for; the same commands as those calls encode.
#[derive(Default)]
pub(super) struct Behind {
    pub(super) found: Option<((usize, bool), wgpu::CommandBuffer)>,
    pub(super) head: Option<((usize, Option<usize>, usize), wgpu::CommandBuffer)>,
    /// `guess_step`'s first command buffer, for (count, checked, a chain behind it).
    pub(super) step: Option<((usize, bool, bool), wgpu::CommandBuffer)>,
}

/// What `guess_step`'s first command buffer reads of the head and its guess.
pub(super) struct StepParts<'a> {
    pub(super) jobs: &'a [Vec<Job>; 4],
    pub(super) params: &'a Buffer,
    pub(super) fan: &'a Buffer,
    pub(super) given: &'a Buffer,
    pub(super) row: &'a Buffer,
    pub(super) last_row: &'a Job,
    pub(super) events: [vk::Event; 3],
    pub(super) clock: Option<vk::QueryPool>, // the chain's (`Chain::clock`)
}

/// `guess_step`'s first command buffer: once the CPU has filled `given` (`guess_given`), its
/// `Pos`, row and embedding copied in, after a checking run the residual of the position before
/// made `last`, then the step, and its event once its ten are in RAM. `chain_state`: the chain's
/// words, cleared, where a chain follows.
#[allow(clippy::too_many_arguments)]
pub(super) fn guess_first(gpu: &Gpu, pipes: &[ComputePipeline], s: &StepParts, chain_state: Option<&Buffer>, ple_in: &Buffer, d: usize, checked: bool) -> wgpu::CommandBuffer {
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    match chain_state {
        // The chain's kernels read what the CPU wrote into its words before the event.
        Some(state) => {
            enc.clear_buffer(state, 0, None);
            gpu.wait_for_cpu_kernels(&mut enc, s.events[1]);
        }
        None => gpu.wait_for_cpu(&mut enc, s.events[1]),
    }
    enc.copy_buffer_to_buffer(s.given, 0, s.params, 0, 16);
    enc.copy_buffer_to_buffer(s.given, 16, s.fan, 0, 16);
    enc.copy_buffer_to_buffer(s.given, GIVEN as u64, ple_in, 0, (d * 4) as u64);
    if checked {
        // After a run of one position its residual is `last` already (`step_inner`).
        enc.copy_buffer_to_buffer(s.given, 32, s.row, 0, 16);
        dispatch(&mut enc.begin_compute_pass(&Default::default()), pipes, std::slice::from_ref(s.last_row), 1);
    }
    let clock = s.clock.filter(|_| chain_state.is_some());
    clock.iter().for_each(|&clock| gpu.stamp(&mut enc, clock, 0, Some(CHAIN_PLACES)));
    step_kernels(&mut enc, gpu, pipes, s.jobs, s.events[2]);
    clock.iter().for_each(|&clock| gpu.stamp(&mut enc, clock, 1, None));
    enc.finish()
}

/// A draft step's kernels on the head's inputs as they are, then `event` (`Head::top_host`'s or
/// a guess's) once they are done.
pub(super) fn step_kernels(enc: &mut wgpu::CommandEncoder, gpu: &Gpu, pipes: &[ComputePipeline], jobs: &[Vec<Job>; 4], event: vk::Event) {
    dispatch(&mut enc.begin_compute_pass(&Default::default()), pipes, &jobs[0], 1);
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        dispatch(&mut pass, pipes, &jobs[1], 4);
        dispatch(&mut pass, pipes, &jobs[2], 1);
        dispatch(&mut pass, pipes, &jobs[3], 1);
    }
    gpu.kernels_done(enc, event);
}

/// What that thread reads of the head to make a `Behind`.
pub(super) struct BehindParts<'a> {
    pub(super) jobs: &'a [Vec<Job>; 4],
    pub(super) x: &'a Buffer,
    pub(super) saved: &'a Buffer,
    pub(super) last: &'a Buffer,
    pub(super) best: Option<(&'a [[Job; 2]; 2], vk::Event)>,
    pub(super) step: Option<StepParts<'a>>,
}

// Safety: the parts are read, not written, by the one thread meanwhile, as `Enc`'s are.
unsafe impl Send for BehindParts<'_> {}

impl BehindParts<'_> {
    /// The `Behind` of a run of `count` positions (step.rs: the calls after its last layer).
    /// `chain_state`: the chain's words where the next pass's first draft step has a chain behind it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn make(&self, gpu: &Gpu, pipes: &[ComputePipeline], output_all: &[Job], ple_in: &Buffer, d: usize, count: usize, checked: bool, pass_step: bool, chain_state: Option<&Buffer>) -> Behind {
        let row = (16 * d) as u64;
        let found = self.best.filter(|_| (checked || pass_step) && behind()).map(|(jobs, event)| ((count, checked), best_commands(gpu, pipes, &jobs[checked as usize], event, count)));
        let of = match (checked && behind(), pass_step) {
            (true, _) => Some((count - 1, Some(ALL), 0)),
            (false, true) => Some((0, Some(0), 1)),
            _ => None,
        };
        let head = of.map(|(n, keep, back)| {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            catch_up(&mut enc, pipes, output_all, self, row, n, keep, back, false, None);
            ((n, keep, back), enc.finish())
        });
        let step = self.step.as_ref().filter(|_| found.is_some()).map(|s| ((count, checked, chain_state.is_some()), guess_first(gpu, pipes, s, chain_state, ple_in, d, checked)));
        Behind { found, head, step }
    }
}

/// `guess_found`'s commands: k::BEST's two rounds on `count` positions, then `event` once done.
pub(super) fn best_commands(gpu: &Gpu, pipes: &[ComputePipeline], jobs: &[Job], event: vk::Event, count: usize) -> wgpu::CommandBuffer {
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    dispatch(&mut enc.begin_compute_pass(&Default::default()), pipes, jobs, count);
    gpu.kernels_done(&mut enc, event);
    enc.finish()
}

/// `head_run`'s kernels and copies of a run of `count` tokens (but a step's stamps and its ten).
/// `dump`: for `engine dump`, a buffer and a place in it for the model's residual of each of the
/// run's positions, which x holds after the first kernels.
#[allow(clippy::too_many_arguments)]
pub(super) fn catch_up(enc: &mut wgpu::CommandEncoder, pipes: &[ComputePipeline], output_all: &[Job], head: &BehindParts, row: u64, count: usize, keep: Option<usize>, back: usize, whole: bool, dump: Option<(&Buffer, u64)>) {
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        if back > 0 {
            dispatch(&mut pass, pipes, &output_all[..1], back);
        }
        if count > 0 {
            dispatch(&mut pass, pipes, &head.jobs[0], count);
        }
    }
    match keep {
        Some(ALL) => enc.copy_buffer_to_buffer(head.x, 0, head.saved, 0, (count + 1) as u64 * row),
        Some(at) => enc.copy_buffer_to_buffer(head.x, at as u64 * row, head.last, 0, row),
        None => {}
    }
    if let Some((dump, at)) = dump {
        enc.copy_buffer_to_buffer(head.x, 0, dump, at, count as u64 * row);
    }
    if count > 0 {
        let mut pass = enc.begin_compute_pass(&Default::default());
        dispatch(&mut pass, pipes, &head.jobs[1], 4 * count);
        dispatch(&mut pass, pipes, &head.jobs[2], count);
        if whole {
            dispatch(&mut pass, pipes, &head.jobs[3], count);
        }
    }
}

/// A pass's checking run as two half-runs (`step_inner`, `SplitRun`, `CpuSplit`). In a run in
/// one piece the GPU idles while the CPU computes a layer's experts from RAM, and the CPU while
/// the GPU runs the layer up to its picks. In halves, the run's first h positions (A) and the
/// others (B) each go through a layer as a run of their own: the GPU runs A's part up to its
/// picks, then B's, while the CPU computes A's experts; it runs A's part of the next layer while
/// the CPU computes B's. B's attention finds A's keys and values of the layer, which A's part
/// filed; B's recurrent state starts from the copy A's last position left (k::RING). Every
/// position's numbers come out of the same operations in the same order as in a run in one piece
/// (qwen4_kernels.rs: a run gives each position a step's bits), and the store is asked as for
/// a run in one piece (`CpuSplit::layer`), so the pass writes the same bytes.
///
/// B's runs are A's on the same buffers, each row of a position bound h rows further on, with
/// B's own `Pos`; the n-gram layer's B reads the history as A's positions leave it, made into a
/// buffer of its own, as the run leaves the history itself as it was (`take_back` moves it on).
///
/// Measured on the code reply of record with the head (never waiting, 200 tokens), against the
/// run in one piece in alternation: 56.3 tok/s for 53.1, a pass of four 59 ms for 65. The two
/// halves cost the GPU some 490 us a layer up to their picks, a run of four in one piece 340,
/// so a layer that needs little of the CPU gains nothing.
pub(super) struct Split {
    /// [h - 1][layer]: B's runs of the layer's mixer, rest and shared and VRAM experts, for a run
    /// whose first half has h positions; None where the card cannot bind a buffer h rows on.
    pub(super) jobs: Vec<Option<Vec<[Vec<Job>; 3]>>>,
    pub(super) params: Buffer,  // B's `Pos`
    pub(super) full: Buffer,    // the whole run's, copied into `params` for its output
    pub(super) history: Buffer, // the n-gram history (`Qwen4::state`), as the run finds it
    pub(super) hist: Buffer,    // the history B's first position sees: moved on by A's positions
    pub(super) hist_job: Job,   // that: k::PLE_HIST on `hist` with A's `Pos` and A's rows of c
    /// The router's outputs, the run's and B's, copied into the run's after the last layer for
    /// the output; and B's picks. Their rows of 513 and 30 words a card binds from a row's start
    /// only where its offsets may be as fine as 4 bytes, so B's have buffers of their own.
    pub(super) route: (Buffer, Buffer),
    pub(super) picked: Buffer,
    /// [layer]: B's events, as `Qwen4::events`: h′ and the picks are in x_host; the CPU's sum is
    /// in cpu_host. Never waiting, B's sum also says that the next layer's mask is there.
    pub(super) events: Vec<[vk::Event; 2]>,
    /// How many positions the first half takes: Some(0), of those `jobs` has, the nearest to
    /// half of the run's, of two the fewer; Some(n), n (KEYHOLE_HALVES=n); None, the run goes in
    /// one piece (KEYHOLE_HALVES=0).
    pub(super) half: Option<usize>,
    /// With `half`, only while the CPU computes a share of the picks of SHARE or more
    /// (`Qwen4::halving`, KEYHOLE_HALVES=share): where VRAM holds few of the experts, as a long
    /// context leaves it, the halves overlap the CPU's experts with the GPU's part; where it holds
    /// most, the GPU is the one waited for, and the halves' second pass over the layer's weights
    /// costs more than they hide (results/qwen4-35b.md, "The experts in 4 bits, and what a pass needs").
    pub(super) by_share: bool,
    pub(super) last: Option<usize>, // the first half of the checking run last made, for `take_back`
}

/// What a checking run in halves encodes (`Split`), borrowed from the model so that a thread of
/// its own encodes and submits the run's commands while the CPU's part of every layer runs
/// (`step_inner`): in halves the CPU computes experts nearly all the time, and encoding both
/// halves on its thread took 8 ms of a pass of four.
pub(super) struct SplitRun<'a> {
    pub(super) gpu: &'a Gpu,
    pub(super) kvram: Option<&'a super::kvram::KvRam>, // KEYHOLE_KVRAM's caches: a half-run is never longer than a part (`step_inner`)
    pub(super) pipes: &'a [ComputePipeline],
    pub(super) layer: &'a [Layer],
    pub(super) split: &'a Split,
    pub(super) events: &'a [[vk::Event; 2]],
    pub(super) output_all: &'a [Job],
    pub(super) cpu_host: &'a Buffer,
    pub(super) cpu_in: &'a Buffer,
    pub(super) start_host: &'a Buffer,
    pub(super) ple_in: &'a Buffer,
    pub(super) mask_host: &'a Buffer,
    pub(super) mask: &'a Buffer,
    pub(super) hm: &'a Buffer,
    pub(super) x_host: &'a Buffer,
    pub(super) picked: &'a Buffer,
    pub(super) params: &'a Buffer,
    pub(super) logits_all: &'a Buffer,
    pub(super) logits_staging: &'a Buffer,
    pub(super) hist: (usize, usize),
    pub(super) no_wait: bool,
    pub(super) layers: usize,
    pub(super) d: usize,
    pub(super) used: usize,
    pub(super) experts: usize,
    pub(super) vocab: usize,
}

impl Profile {
    /// Its pool of stamps and its event, for the step being encoded.
    fn clone_parts(&self) -> (vk::QueryPool, vk::Event) {
        (self.pool, self.start)
    }
}

impl Qwen4 {
    /// `write`'s pass, with `pick` asked of the run's output at a position (`logits` or `best`).
    pub(super) fn pass(&mut self, token: u32, pick: &mut dyn FnMut(&Qwen4, usize) -> (u32, bool)) -> io::Result<()> {
        if self.head.is_none() || self.draft == 0 {
            self.step(token)?;
            pick(self, 0);
            return Ok(());
        }
        let sums = self.times.as_ref().map(|t| (t.gpu, t.cpu, t.head, t.around, t.moving, t.unnamed));
        if let Some(t) = &mut self.times {
            t.enter();
        }
        self.fits(&[token])?;
        self.lend_back()?; // the rows lent: a read is over when a token is written
        self.begin()?;
        let (t0, tally, before, first) = (Instant::now(), self.tally(), self.before, self.pos);
        let mut run = vec![token];
        run.extend(self.drafts(token)?);
        self.chain_halt(); // what is left of the chain (`Chain`) the pass does not read
        let mut picked = vec![]; // the tokens written after each of the run's positions, for `couple_note`'s account
        let drafting = t0.elapsed().as_secs_f64();
        self.stats.gpu += drafting; // the head is the GPU's
        self.traced(|m| format!("D {}{}", m.pos, run[1..].iter().map(|t| format!(" {t}")).collect::<String>()));
        let (kept, picking, back) = if run.len() == 1 {
            // No draft: a step, as `step` runs it (with the commands made ahead for it), and the
            // head's state of the position before is this one's. Its entry in the head's cache is
            // the draft step's that fell short. With `behind`, that is done behind the output.
            self.pass_step = behind();
            let done = self.step_inner(&run, false, false);
            self.pass_step = false;
            done?;
            let picking = Instant::now();
            picked.push(pick(self, 0).0);
            let (picking, back) = (picking.elapsed().as_secs_f64(), Instant::now());
            if !behind() {
                self.head_run(self.pos, &[], 0, false, Some(0), 1);
            }
            self.passes_kept(1);
            (1, picking, back)
        } else {
            self.step_inner(&run, true, true)?;
            let (mut kept, picking) = (1, Instant::now());
            while let (next, true) = pick(self, kept - 1) {
                picked.push(next);
                if kept == run.len() || run[kept] != next {
                    break;
                }
                kept += 1;
            }
            let (picking, back) = (picking.elapsed().as_secs_f64(), Instant::now());
            self.passes_kept(kept);
            self.take_back(&run, kept, before)?;
            (kept, picking, back)
        };
        // KEYHOLE_REJECT: the drafts drawn from the head's distribution, and those kept.
        for (j, (_, other, _)) in std::mem::take(&mut self.rejecting).into_iter().enumerate().filter_map(|(j, r)| r.map(|r| (j, r))) {
            let n = [1, other as usize, (j + 1 < kept) as usize, (other && j + 1 < kept) as usize];
            (0..4).for_each(|i| self.rejects[i] += n[i]);
        }
        let (back, taken) = (back.elapsed().as_secs_f64(), Instant::now());
        // The copy's guard learns what the run kept, and the context's tokens go on.
        let after = self.tally();
        if let Some(lookup) = &mut self.lookup {
            lookup.picked((0..3).map(|i| after[i] - tally[i]).sum(), after[0] - tally[0]);
            lookup.learn(kept - 1);
            lookup.put(first, &run[..kept]);
        }
        self.head_seen(&run[..kept]);
        self.head_seen(&picked); // and the token the pass ends on, which the next pass runs
        self.wrote(tally);
        self.lent_reads();
        (self.turn[5], self.turn[6], self.turn[7]) = (self.turn[5] + 1, self.turn[6] + run.len() - 1, self.turn[7] + kept - 1);
        self.drafted[run.len() - 1][kept - 1] += 1;
        if let Some(p) = profile().lock().unwrap().as_mut() {
            p.single = run.len() == 1; // the next pass's first step comes after a step
        }
        if let Some(t) = &mut self.times {
            let (logits, vocab, draws) = (&self.logits, self.vocab, self.draws);
            let pairs = self.few.as_ref().map(|few| &few.pairs).filter(|pairs| !pairs.is_empty());
            // Where every draft of the pass was the head's (KEYHOLE_REJECT off): what the same drafts
            // keep on average and how many positions the run would check, by the engine's rule (the
            // head's most likely token, kept where the draw takes it: p of it) and by rejection
            // sampling (`reject_draft`: a draft drawn from q, kept with min(p, q) summed, and the
            // drafting goes on where it is the most likely and kept), from the model's distribution p
            // at each position, which the run gives along the head's most likely tokens.
            let made: Vec<&Couple> = t.steps_now.iter().filter(|s| s.depth < run.len()).collect();
            if let Some(draws) = draws.filter(|_| !reject() && run.len() > 1) {
                t.rejection[1] += 1.0;
                if made.len() == run.len() - 1 {
                    let of = |d: &[(u32, f64)], x: u32| d.iter().find(|e| e.0 == x).map_or(0.0, |e| e.1);
                    let (mut kept, mut drafted, mut reached, mut sums) = (1.0, 1.0, 1.0, [0.0, 0.0, 1.0, 1.0]);
                    for s in made {
                        let row = s.depth - 1;
                        let p = match pairs.and_then(|pairs| pairs.get(row)) {
                            Some(pairs) => draws.probabilities(pairs),
                            None => draws.probabilities(&draws.candidates(&logits[row * vocab..][..vocab])),
                        };
                        let q = if s.copy { vec![(s.best, 1.0)] } else { draws.probabilities(&s.ten) };
                        kept *= of(&p, s.best);
                        sums[0] += kept;
                        sums[1] += reached * q.iter().map(|&(x, w)| w.min(of(&p, x))).sum::<f64>();
                        sums[2] += 1.0;
                        sums[3] += drafted;
                        reached *= of(&q, s.best).min(of(&p, s.best));
                        drafted *= of(&q, s.best);
                    }
                    t.rejection[0] += 1.0;
                    (0..4).for_each(|i| t.rejection[2 + i] += sums[i]);
                }
            }
            for mut step in t.steps_now.drain(..) {
                (step.made, step.written) = (step.depth < run.len(), picked.get(step.depth - 1).copied());
                // The model's logits after the run's position before the step's: the distribution
                // the token written at the step's position was drawn from; the few the GPU sent hold all it weighs, and
                // the vocabulary gone through for this account alone cost 0.8% of a drawn reply.
                if let (Some(_), Some(draws)) = (step.written, draws) {
                    let (row, all) = (step.depth - 1, |row: usize| draws.candidates(&logits[row * vocab..][..vocab]));
                    let few = pairs.and_then(|pairs| pairs.get(row));
                    step.kept = Some(few.map_or_else(|| times::kept_on_average(&draws, &step.ten, step.best, &all(row)), |few| times::kept_on_average(&draws, &step.ten, step.best, few)));
                }
                t.steps.push(step);
            }
        }
        if let (Some(t), Some((gpu, cpu, head, around, moving, unnamed))) = (&mut self.times, sums) {
            t.unnamed[3] += taken.elapsed().as_secs_f64();
            let lap = &mut t.laps[run.len()];
            (0..4).for_each(|i| lap.unnamed[i] += t.unnamed[i] - unnamed[i]);
            (lap.passes, lap.kept, lap.drafting, lap.whole) = (lap.passes + 1, lap.kept + kept, lap.drafting + drafting, lap.whole + t0.elapsed().as_secs_f64());
            (lap.picking, lap.back, lap.moving) = (lap.picking + picking, lap.back + back, lap.moving + t.moving - moving);
            (0..4).for_each(|i| lap.gpu[i] += t.gpu[i] - gpu[i]);
            (0..6).for_each(|i| lap.cpu[i] += t.cpu[i] - cpu[i]);
            (0..2).for_each(|i| lap.head[i] += t.head[i] - head[i]);
            (0..7).for_each(|i| lap.around[i] += t.around[i] - around[i]);
            t.left = Some(Instant::now());
        }
        self.keep(EVERY);
        self.broken = false;
        self.watched(kept, t0);
        Ok(())
    }

    /// Tokens the context now holds, for the head's list where it grows (`Seen`): each one the list lacks takes its
    /// next place while there is room, its row of the head's embedding into the chain's rows in RAM and its row of the
    /// output matrix into VRAM with the list's new length, both by the queue's next submission.
    pub(super) fn head_seen(&mut self, tokens: &[u32]) {
        self.head_take(tokens.iter().copied(), usize::MAX);
    }

    /// Before a prompt's piece that begins at `start` gives the list its tokens (`head_seen`): where the context begins
    /// anew, or the list has less than a SEEN_FREE-th of its room left, the tokens the context gave it leave it, and of
    /// the context before `start` the latest come back, the newest first, into half the room. A conversation after
    /// another would otherwise fill the room with the tokens of the ones before. No draft step is under way then whose
    /// ten a pass will read (a chain is of the position it was sent for), so a place may change its token.
    pub(super) fn head_seen_anew(&mut self, start: usize) {
        let gpu = &self.gpu;
        let Some(Head { seen: Some(seen), list: Some(list), .. }) = self.head.as_mut() else { return };
        let room = seen.rows_most - seen.fixed;
        if start > 0 && seen.room * SEEN_FREE >= room {
            return;
        }
        if list.len() > seen.fixed {
            list[seen.fixed..].iter().for_each(|&t| seen.place[t as usize] = NONE);
            list.truncate(seen.fixed);
            (seen.room, seen.anew) = (room, seen.anew + 1);
            if let Some((buffer, at)) = &seen.count {
                gpu.queue.write_buffer(buffer, *at, &(list.len() as u32).to_le_bytes());
            }
        }
        let before: Vec<u32> = self.lookup.as_ref().map_or(vec![], |lookup| lookup.before(start).iter().rev().copied().collect());
        self.head_take(before.into_iter(), room / 2);
    }

    /// `head_seen` of at most `most` tokens the list lacks.
    fn head_take(&mut self, tokens: impl Iterator<Item = u32>, most: usize) {
        let gpu = &self.gpu;
        let Some(Head { seen: Some(seen), list: Some(list), table, .. }) = self.head.as_mut() else { return };
        let first = list.len();
        for t in tokens {
            if seen.room == 0 || list.len() - first == most {
                break;
            }
            if seen.place.get(t as usize) == Some(&NONE) {
                seen.place[t as usize] = list.len() as u32;
                list.push(t);
                seen.room -= 1;
            }
        }
        let added = list.len() - first;
        if added == 0 {
            return;
        }
        seen.added += added;
        let (codes, scales, row) = (seen.blocks * seen.body, seen.blocks * 2, seen.blocks * (2 + seen.body));
        let (mut bodies, mut heads) = (vec![0u8; added * codes], vec![0u8; added * scales]);
        for (i, &t) in list[first..].iter().enumerate() {
            crate::mxfp4::split_into(&seen.out[t as usize * row..][..row], &mut bodies[i * codes..][..codes], &mut heads[i * scales..][..scales], 2, seen.body);
            if let Some(rows) = seen.rows {
                // Safety: the chain's rows in RAM are `rows_most` rows of `row` bytes, and the list holds no more;
                // no kernel reads a place the list did not have when its step's ten were found.
                unsafe { std::ptr::copy_nonoverlapping(table[t as usize * row..][..row].as_ptr(), rows.add((first + i) * row), row) };
            }
        }
        gpu.queue.write_buffer(&seen.logits, (first * codes) as u64, &bodies);
        gpu.queue.write_buffer(&seen.logits, (seen.rows_most * codes + first * scales) as u64, &heads);
        if let Some((buffer, at)) = &seen.count {
            gpu.queue.write_buffer(buffer, *at, &(list.len() as u32).to_le_bytes());
        }
    }

    /// The head's drafts of the tokens that follow `token`, which is at the current position
    /// and not yet run (docs/qwen4-mtp.md section 12): its first step on `token` and the
    /// residual of the position before (`Head::last`), each further step on the draft before and
    /// its own residual, always its most likely token. It drafts on while its confidence in
    /// the drafts so far, the product of each one's probability among its own ten most likely,
    /// stays at `sure` or above, at most `draft` of them and as many as a short run and the
    /// context hold. The first step is also this position's entry in the head's cache; the
    /// entries of the further steps are overwritten before anything reads them (`take_back`).
    ///
    /// With a copy out of the context (`copy_found`, lookup.rs), the head and the copy combine.
    /// Where the copy's first draft is trusted (`lookup::TRUST`), the copy alone, and the head's
    /// step is its entry only. Else the head drafts as above, and while each of its drafts is the
    /// copy's next, the copy carries on: past the head's last step, or from a draft on that it
    /// trusts, with no step of the head's. A draft both make stays where the head's confidence
    /// or the copy's chance keeps it; the copy's own drafts while the chance that all of them are
    /// the text stays at the copy's floor. Where the head's draft is another, the head's as above.
    fn drafts(&mut self, token: u32) -> io::Result<Vec<u32>> {
        let floors = self.floors(self.pos);
        let (most, floor_at) = (floors.len(), |made: usize| floors[made]);
        // The n-gram rows of the run the pass would check if drafting stopped here, read while the
        // CPU waits for the draft step (`rows_ahead`; again with each draft): the checking run
        // finds them asked for. Asked for at the run's start they took the CPU some 0.1 to 0.14 ms
        // before its first submission.
        if super::encode::between() {
            self.rows_ahead(&[token]);
        }
        let (first, copy) = (token, self.copy_found(token));
        if let Some(lookup) = &mut self.lookup {
            lookup.pending.clear();
        }
        self.rejecting.clear();
        let (mut drafts, mut sure, mut token) = (vec![], 1.0, token);
        // The copy trusted from its first draft: the entry alone, then the copy.
        if let Some(c) = copy.as_ref().filter(|c| c.room > 0 && self.chance(c.len) >= lookup::TRUST.max(c.floor)) {
            self.head_run(self.pos, &[token], 1, false, None, 0);
            self.moves_made()?;
            self.copy_on(c, first, &mut drafts, 1.0);
            if let Some(lookup) = self.lookup.as_mut().filter(|_| !drafts.is_empty()) {
                lookup.counts[1] += 1;
            }
            return Ok(drafts);
        }
        // No room for a draft, or a floor no confidence reaches: the entry alone, not waited for.
        if most == 0 {
            self.head_run(self.pos, &[token], 1, false, None, 0);
            self.moves_made()?;
            return Ok(drafts);
        }
        if !pack_beside() {
            while drafts.len() < most {
                self.head_run(self.pos + drafts.len(), &[token], drafts.is_empty() as usize, true, None, 0);
                self.moves_made()?; // the last pass's, while the GPU drafts
                let (best, p) = self.head_top();
                self.couple_note(drafts.len() + 1, best, p);
                sure *= p;
                if sure < floor_at(drafts.len()) {
                    break;
                }
                token = self.reject_draft(drafts.len(), best);
                drafts.push(token);
                if token != best {
                    break; // the head's next step would run on its most likely token
                }
            }
            return Ok(drafts);
        }
        // The last pass's moves: settled while the GPU runs the first draft step, then packed by
        // a thread of their own while the head drafts on (`moves_planned`); the checking run, which
        // reads their slots, comes after. Packed in the first step's shadow alone, they kept the
        // steps after it waiting: 4.0 ms of a pass of four on the code reply, 5.3 in a session.
        // The head's steps touch neither RAM nor the model's experts. With the copy engine
        // (`moves_dma`) the copies out of VRAM run on it from the planning on, and those into VRAM
        // chunk by chunk as the packer packs them, beside the draft steps; without it, the packer
        // submits them all to wgpu's one queue once they are packed, and the draft steps after them
        // wait until they are done (results/qwen.md, "The moves on the copy engine").
        let mut parts = [0.0f64; 7]; // KEYHOLE_TIMES: `Times::drafting`
        fn lap(parts: &mut [f64; 7], i: usize, clock: &mut Instant) {
            parts[i] += clock.elapsed().as_secs_f64();
            *clock = Instant::now();
        }
        self.head_run(self.pos, &[token], 1, true, None, 0);
        let mut clock = Instant::now();
        let mut plan = self.moves_planned()?;
        let into = plan.as_ref().and_then(|p| self.moves_dma(p));
        let commands = plan.as_ref().filter(|_| into.is_none()).and_then(|p| self.trade_commands(p));
        lap(&mut parts, 0, &mut clock);
        let (queue, dma) = (self.gpu.queue.clone(), self.gpu.dma.clone());
        let into_vram = into.as_ref().is_some_and(|chunks| chunks.iter().any(|chunk| !chunk.places.is_empty()));
        // The copy while every draft so far is its own, and the chance that all of them are the text.
        let (mut live, mut likely) = (copy.as_ref(), 1.0);
        // With the moves planned and none being packed, the next run's work that needs no token of
        // it is done while the CPU waits for a step of the chain (`get_ready`).
        (self.ready_ok, self.ready) = (plan.is_none() && self.chain_now.is_some(), [false; 3]);
        let mut failed = None;
        let (waited, copying) = std::thread::scope(|s| {
            // Safety: as `TradePlan` says; nothing below fills RAM.
            let packer = plan.as_ref().filter(|_| commands.is_some() || into.is_some()).map(|p| {
                s.spawn(move || match (into, dma) {
                    // Each chunk packed straight into its slots once the ones it replaces are copied
                    // out; or packed into RAM, and its copies into VRAM given to the copy engine (`moves_dma`).
                    // Safety: as `moves_dma` says.
                    (Some(chunks), Some(dma)) => chunks
                        .into_iter()
                        .filter_map(|chunk| unsafe {
                            if let Some(out) = chunk.out {
                                dma.wait(out);
                            }
                            if !chunk.places.is_empty() {
                                p.pack_into(chunk.moves.clone(), &chunk.places);
                                return None;
                            }
                            p.pack_part(chunk.moves.clone());
                            Some(dma.copy(&chunk.regions, None))
                        })
                        .collect(),
                    _ => {
                        unsafe { p.pack() };
                        if let Some(commands) = commands {
                            queue.submit([commands]);
                        }
                        vec![]
                    }
                })
            });
            loop {
                clock = Instant::now();
                if let Some(wait) = self.head_wait.filter(|_| self.ready_ok) {
                    while !self.gpu.is_set(wait) {
                        match self.get_ready() {
                            Ok(true) => {}
                            Ok(false) => break,
                            Err(e) => {
                                failed = Some(e);
                                break;
                            }
                        }
                    }
                }
                let (best, p) = self.head_top();
                lap(&mut parts, 1 + drafts.len().min(2), &mut clock);
                self.couple_note(drafts.len() + 1, best, p);
                sure *= p;
                let made = drafts.len();
                live = live.filter(|c| self.copy_next(c, first, &drafts) == best);
                if let Some(c) = live {
                    if let Some(step) = self.times.as_mut().and_then(|t| t.steps_now.last_mut()).filter(|_| self.draws.is_some()) {
                        step.copy = true;
                    }
                    // The head's draft is the copy's: it stays where either would keep it.
                    let both = likely * p.max(self.chance(c.len + made));
                    if both < c.floor && sure < floor_at(made) {
                        break;
                    }
                    (likely, token) = (both, best);
                    drafts.push(best);
                    self.pending_draft(0);
                    if drafts.len() == c.room {
                        break;
                    }
                    // Past the head's last step, or where the copy is trusted, the copy carries on alone;
                    // and past the third, where the head would draft deeper (`DEEP_FROM`): a copied
                    // draft costs nothing, a step of the head 0.45 ms. With eight drafts and the copy
                    // carrying on only past the seventh, the 4-bit-experts file's code reply was
                    // written 3.5% slower than with three.
                    if drafts.len() == most.min(DEEP_FROM) || self.chance(c.len + made + 1) >= lookup::TRUST {
                        self.copy_on(c, first, &mut drafts, likely);
                        break;
                    }
                    self.head_run(self.pos + drafts.len(), &[token], 0, true, None, 0);
                    if super::encode::between() {
                        self.rows_ahead(&[&[first][..], &drafts].concat()); // while the step runs, as above
                    }
                    continue;
                }
                if sure < floor_at(made) {
                    break;
                }
                token = self.reject_draft(made, best);
                drafts.push(token);
                self.pending_draft(0);
                // A step's probability is at most 1, so a confidence already below the next draft's
                // floor (DEEP past the third, where it is higher) keeps no further draft: the step
                // that would say so is not run. The same drafts. With KEYHOLE_REJECT, a draft other
                // than the head's most likely is the last: the chain's steps ran on that one.
                if drafts.len() == most || sure < floor_at(drafts.len()) || token != best {
                    break;
                }
                self.head_run(self.pos + drafts.len(), &[token], 0, true, None, 0);
                if super::encode::between() {
                    self.rows_ahead(&[&[first][..], &drafts].concat()); // while the step runs, as above
                }
            }
            let t0 = Instant::now();
            let copying = packer.map_or(vec![], |h| h.join().expect("packing the moves"));
            (t0.elapsed().as_secs_f64(), copying)
        });
        self.ready_ok = false;
        // A failure while the head drafted (`get_ready`), or a read that failed after part of the
        // moves' plan was made (`TradePlan::failed`), is returned once the plan is carried out: the
        // copies the packer gave the copy engine go where the next run waits for them
        // (`copies_done`), and what it packed into the slots is handed to the queue.
        let failed = failed.or_else(|| plan.as_mut().and_then(|p| p.failed.take()));
        // The n-gram rows of the run the pass checks, its drafts all known: the read ahead of the
        // drafts before the last, extended by the rest (`rows_ahead`), so that the run finds them begun.
        if failed.is_none() && super::encode::between() && super::rows::extending() {
            self.rows_ahead(&[&[first][..], &drafts].concat());
        }
        self.copying.extend(copying);
        if into_vram {
            // What the packer wrote into the slots, seen by the checking run (`Gpu::host_barrier`).
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            self.gpu.host_barrier(&mut enc);
            self.gpu.submit([enc.finish()]);
        }
        if let Some(e) = failed {
            return Err(e);
        }
        if let Some(t) = &mut self.times {
            (parts[4], parts[6]) = (waited, 1.0);
            (0..7).for_each(|i| t.drafting[i] += parts[i]);
        }
        if let Some(plan) = &plan {
            self.moves_counted(plan, waited);
        }
        Ok(drafts)
    }

    /// With KEYHOLE_TIMES and a caller that says what its draws will be (`draws`): what the head's
    /// draft step at `depth` (1: the pass's first) gives, its most likely token `best` of
    /// probability `p` among its ten, and the token the caller's draw at that position would take
    /// from the head's ten with the number it will draw with (`Draws::pick`), for
    /// `Times::couple_report`.
    fn couple_note(&mut self, depth: usize, best: u32, p: f64) {
        let (Some(t), Some(draws)) = (self.times.as_mut(), self.draws) else { return };
        let (coupled, margin) = draws.pick(depth, &self.head_ten);
        t.steps_now.push(Couple { depth, made: false, p, best, coupled, margin, u: draws.number(depth), written: None, ten: self.head_ten.clone(), kept: None, call: self.sampled, copy: false });
    }

    /// The draft after `made` drafts, at a step whose most likely token is `best`: `best`; or with
    /// KEYHOLE_REJECT, where the caller's draws are known, a token drawn from the head's ten as the
    /// draw weighs them (`Draws::probabilities`), with a number of the position's own
    /// (`Draws::own_numbers`), kept or not by `decided` once the run gives the model's distribution
    /// there. A draft other than `best` is the pass's last: the chain of draft steps on the GPU goes
    /// on from `best`. Whether a step drafts at all depends on the head's ten and the tokens before
    /// only, never on the model's distribution, which keeps the token written distributed as that.
    fn reject_draft(&mut self, made: usize, best: u32) -> u32 {
        let Some(draws) = self.draws.filter(|_| reject()) else { return best };
        let q = draws.probabilities(&self.head_ten);
        let x = crate::sampling::drawn(&q, draws.own_numbers(made + 1)[0]);
        self.rejecting.resize(made, None);
        self.rejecting.push(Some((x, x != best, q)));
        x
    }

    /// With KEYHOLE_REJECT, the token written after the run's position `at` where the draft there was
    /// drawn from the head's distribution q (`reject_draft`), from the run's `logits`: the draft x,
    /// kept with probability min(1, p(x) / q(x)), else a token drawn from max(p - q, 0) made a
    /// distribution (`sampling::rejected`), each with a number of the position's own; p the
    /// distribution the caller's draw takes its token from there (`Draws::candidates`, or the pairs
    /// few.rs sent, which hold every token the draw weighs). None where the position is drawn as
    /// without the switch.
    pub(super) fn decided(&self, at: usize, logits: &[f32]) -> Option<u32> {
        let (x, _, q) = self.rejecting.get(at)?.as_ref()?;
        let draws = self.draws?;
        let [_, a, r] = draws.own_numbers(at + 1);
        Some(crate::sampling::rejected(&self.drawn_from(&draws, at, logits), q, *x, a, r))
    }

    /// The distribution the caller's draw takes its token from after the run's position `at`.
    fn drawn_from(&self, draws: &crate::sampling::Draws, at: usize, logits: &[f32]) -> Vec<(u32, f64)> {
        match self.few.as_ref().and_then(|few| few.pairs.get(at)) {
            Some(pairs) => draws.probabilities(pairs),
            None => draws.probabilities(&draws.candidates(&logits[at * self.vocab..][..self.vocab])),
        }
    }

    /// The confidence the head must keep for a further draft when `made` are made: `sure`, or the
    /// mode's (SURE; where the caller draws and no call is being written, SAMPLED), and past the
    /// third draft DEEP where that is higher (none where SAMPLED holds).
    pub fn floor(&self, made: usize) -> f64 {
        let deep = made >= DEEP_FROM;
        match (self.sure.is_nan(), self.sampled) {
            (false, _) => self.sure,
            (true, Some(false)) if deep => deep_floors().1,
            (true, Some(false)) => first_floors(self.no_wait).1,
            _ if deep => first_floors(self.no_wait).0.max(deep_floors().0),
            _ => first_floors(self.no_wait).0,
        }
    }

    /// The floor of each further draft of a pass at `pos`, as many as it may make; none past one
    /// that no confidence reaches.
    pub(super) fn floors(&self, pos: usize) -> Vec<f64> {
        let mut floors: Vec<f64> = (0..self.draft.min(self.short - 1).min(self.ctx - pos - 1)).map(|made| self.floor(made)).collect();
        floors.truncate(floors.iter().position(|&floor| floor > 1.0).unwrap_or(floors.len()));
        floors
    }

    /// How a pass drafts, for a load's account: the most drafts and the confidence they need.
    pub fn drafting(&self) -> String {
        let (first, deep) = (self.floor(0), self.floor(DEEP_FROM));
        let past = if self.draft > DEEP_FROM && deep != first { format!(", and from draft {} on at {deep}", DEEP_FROM + 1) } else { String::new() };
        let copied = match &self.lookup {
            Some(lookup) if !self.no_wait || lookup.everywhere => format!("; and up to {} copied from the context (KEYHOLE_LOOKUP)", (self.copies - 1).min(self.short - 1)),
            _ => String::new(),
        };
        // KEYHOLE_REJECT: said at the load, so that a served engine's log tells whether the switch reached it.
        let rejecting = if reject() { "; a drawn reply's drafts drawn from the head's ten and kept by rejection sampling (KEYHOLE_REJECT)" } else { "" };
        format!("at most {} drafts a pass, while its confidence in them stays at {first} or above{past}{copied}{rejecting}", self.draft)
    }

    /// The copy out of the context for a pass on `token` (lookup.rs), where copying is on for the
    /// mode the pass writes in: never waiting only where KEYHOLE_LOOKUP asks for it.
    fn copy_found(&self, token: u32) -> Option<Copy> {
        let lookup = self.lookup.as_ref().filter(|lookup| (!self.no_wait || lookup.everywhere) && pack_beside())?;
        let (end, len) = lookup.find(self.pos, token)?;
        let room = lookup::MOST.min(self.short - 1).min(self.copies - 1).min(self.ctx - self.pos - 1);
        Some(Copy { end, len, room, floor: lookup.floor() })
    }

    /// How often a copied draft drafted at a match of `len` tokens was the text (`Lookup::chance`).
    fn chance(&self, len: usize) -> f64 {
        self.lookup.as_ref().map_or(0.0, |lookup| lookup.chance(len))
    }

    /// The copy's next draft after `drafts`, of the pass on `token` (`Lookup::next`).
    fn copy_next(&self, c: &Copy, token: u32, drafts: &[u32]) -> u32 {
        self.lookup.as_ref().expect("a copy has its lookup").next(self.pos, token, c.end, drafts)
    }

    /// A draft of the pass: the match's length where the copy alone made it, 0 where the head did.
    fn pending_draft(&mut self, len: usize) {
        if let Some(lookup) = &mut self.lookup {
            lookup.pending.push(len);
        }
    }

    /// The copy's drafts after `drafts`, while the chance that all of them are the text (`likely`
    /// so far) stays at the copy's floor and there is room.
    fn copy_on(&mut self, c: &Copy, token: u32, drafts: &mut Vec<u32>, mut likely: f64) {
        while drafts.len() < c.room {
            let len = c.len + drafts.len();
            if likely * self.chance(len) < c.floor {
                break;
            }
            likely *= self.chance(len);
            drafts.push(self.copy_next(c, token, drafts));
            self.pending_draft(len);
        }
    }

    /// Of the head's draft step just run (`head_run`, whole): its most likely token, and that
    /// token's probability among the head's ten most likely (llama.cpp's --spec-draft-p-min
    /// quantity). Waits for the step.
    fn head_top(&mut self) -> (u32, f64) {
        let mut top = [(f32::MIN, 0u32); 10];
        let vocab = self.head.as_ref().and_then(|head| head.list.as_ref()).map_or(self.vocab, |list| list.len());
        let host = self.head.as_ref().and_then(|head| head.top_host);
        let chained = self.head_read.is_some();
        match (host, self.head.as_ref().and_then(|head| head.top.as_ref())) {
            // The GPU found them and wrote them into RAM: ten places, then their logits.
            (Some((at, event)), _) => {
                if encode_ahead() && self.head.as_ref().is_some_and(|head| head.ahead.is_none()) {
                    let commands = self.step_commands(event);
                    self.head.as_mut().expect("the head is loaded").ahead = Some(commands);
                }
                // A first step run behind the last pass's output sets an event of its own (`guess_step`),
                // and a step of a chain has its ten in a slot of its own (`Chain`). The next chain's
                // commands are made while the step runs.
                let wait = self.head_wait.take().unwrap_or(event);
                while !self.gpu.is_set(wait) && self.chain_ahead() {}
                self.gpu.wait_for_gpu(wait);
                let at = self.head_read.take().unwrap_or(at as *const u32);
                // Safety: 80 bytes of mapped RAM that the GPU wrote before the event was set.
                let word = |i: usize| unsafe { std::ptr::read_volatile(at.add(i)) };
                (0..10).for_each(|k| top[k] = (f32::from_bits(word(10 + k)), word(k)));
            }
            // The GPU found them (k::TOP10): ten places, then their logits.
            (None, Some((_, staging))) => self.gpu.read(&[staging], |_, back| {
                let word = |i: usize| u32::from_le_bytes(back[4 * i..][..4].try_into().unwrap());
                (0..10).for_each(|k| top[k] = (f32::from_bits(word(10 + k)), word(k)));
            }),
            (None, None) => self.gpu.read(&[&self.logits_staging], |_, back| {
                for (id, bytes) in back[..vocab * 4].chunks_exact(4).enumerate() {
                    let logit = f32::from_le_bytes(bytes.try_into().unwrap());
                    if logit > top[9].0 {
                        let at = top.iter().position(|&(best, _)| logit > best).unwrap();
                        top[at..].rotate_right(1);
                        top[at] = (logit, id as u32);
                    }
                }
            }),
        }
        // With KEYHOLE_TIMES, the step on the GPU's clock: not with the ten in RAM, whose stamps
        // would wait for the moves' copies where those run on wgpu's queue beside the step.
        if let Some((t, pool)) = self.times.as_mut().filter(|_| host.is_none()).and_then(|t| t.head_pool.map(|pool| (t, pool))) {
            let at = self.gpu.stamped(pool, 2);
            (t.head[0], t.head[1]) = (t.head[0] + (at[1] - at[0]) as f64 / 1e9, t.head[1] + 1.0);
        }
        let seen = Instant::now();
        if let Some(p) = profile().lock().unwrap().as_mut() {
            if let Some((kind, places, began, submitted, started)) = p.pending.take() {
                let at = self.gpu.stamped(p.pool, places);
                (1..places as usize).for_each(|i| p.sums[kind][i] += (at[i] - at[i - 1]) as f64 / 1e6);
                p.cpu[kind][0] += (submitted - began).as_secs_f64() * 1e3;
                p.cpu[kind][1] += (seen - submitted).as_secs_f64() * 1e3;
                p.cpu[kind][2] += started.map_or(0.0, |s| (s - submitted).as_secs_f64() * 1e3);
                p.steps[kind] += 1;
                if kind != 1 && (p.steps[0] + p.steps[2]) % 128 == 0 {
                    let mean = |k: usize, i: usize| p.sums[k][i] / p.steps[k].max(1) as f64;
                    let all = |k: usize| (1..places as usize).map(|i| mean(k, i)).sum::<f64>();
                    let cpu = |k: usize, i: usize| p.cpu[k][i] / p.steps[k].max(1) as f64;
                    println!("  the head's draft step (KEYHOLE_HEAD_PROFILE), ms: a pass's first step after a step ({} of them), after a checking run ({}), a later one ({}), at position {}", p.steps[0], p.steps[2], p.steps[1], self.pos);
                    println!("    on the CPU's clock, encoding and submitting {:.4} {:.4} {:.4}; from the submission to the step seen done {:.4} {:.4} {:.4}; on the GPU's clock {:.4} {:.4} {:.4}", cpu(0, 0), cpu(2, 0), cpu(1, 0), cpu(0, 1), cpu(2, 1), cpu(1, 1), all(0), all(2), all(1));
                    if profiling() == 3 {
                        println!("    from the submission to the step's start seen (=3) {:.4} {:.4} {:.4}", cpu(0, 2), cpu(2, 2), cpu(1, 2));
                    }
                    // Where the step is not the list PROFILED names (KEYHOLE_STEP_SHAPES makes one kernel of two), by what each is.
                    let jobs: Vec<&Job> = self.head.iter().flat_map(|head| head.jobs.iter().flatten()).collect();
                    let name = |i: usize| match jobs.len() == PROFILED.len() {
                        true => PROFILED[i].to_string(),
                        false => jobs.get(i).map_or("?".to_string(), |j| format!("{} {}", self.kinds[j.kernel], self.labels[j.kernel])),
                    };
                    for i in (1..places as usize).filter(|_| places > 2) {
                        println!("    {:<40} {:.4} {:.4} {:.4}", name(i - 1), mean(0, i), mean(2, i), mean(1, i));
                    }
                }
            }
        }
        if let Some(list) = self.head.as_ref().and_then(|head| head.list.as_ref()) {
            top.iter_mut().for_each(|t| t.1 = list[t.1 as usize]); // a place in the list: its token
        }
        if let Some(c) = self.chain_now.as_mut().filter(|_| chained) {
            (c.read, c.best) = (c.read + 1, top[0].1); // the token the chain's next step ran on
        }
        self.head_ten.clear();
        self.head_ten.extend(top.iter().map(|&(logit, token)| (token, logit)));
        (top[0].1, 1.0 / top.iter().map(|&(logit, _)| ((logit - top[0].0) as f64).exp()).sum::<f64>())
    }

    /// After a checking run of `run` (`step_inner`, checked), of whose positions the first
    /// `kept` are the text: the others are taken back, and what a step does when it is done is
    /// done for those that stay. What a position leaves (docs/qwen4-mtp.md section 12's table):
    /// the recurrent layers' state, which the run kept after each of its positions (k::RING);
    /// the n-gram layer's two tokens and its history, moved on now by the c of the positions
    /// that stay, which the run left in its buffer; the attention layers' keys and values and
    /// the indexer's keys, which the positions that follow write again before any reads them
    /// (a block's pooled key is made when its last position is run). Only the text moves
    /// experts into VRAM (`trade`) and counts as used in RAM. The head's cache gets the drafts
    /// that stay as it gets the model's own tokens, each with the residual the run left for
    /// the position before it, and the residual of the last position that stays goes with the
    /// next pass's token.
    fn take_back(&mut self, run: &[u32], kept: usize, before: [Option<u32>; 2]) -> io::Result<()> {
        let (count, layers, used, d) = (run.len(), self.layers, self.used, self.d);
        let first = self.pos - count;
        self.replay(count, kept);
        // In halves (`Split`), each half moved the copies on as a run of its own.
        self.ring = match self.split.as_ref().and_then(|s| s.last) {
            Some(h) if kept > h => k::ring(k::ring(self.ring, h, h, self.copies), count - h, kept - h, self.copies),
            Some(h) => k::ring(self.ring, h, kept, self.copies),
            None => k::ring(self.ring, count, kept, self.copies),
        };
        self.before = run[..kept].iter().fold(before, |b, &t| [Some(t), b[0]]);
        // The next pass's first draft step run on a guess inside what the run kept (`guess_given`
        // stops where the most likely token would, and a draw may keep a draft that token would
        // not): it wrote over the head's catch-up of that position, and the steps of a chain behind
        // it (`Chain`) over the positions after it, which no later run of the head writes again.
        // Written again here as a catch-up of those positions writes them, each from the residual
        // of the position before (`last` for the first, the rows of x after it); `last` is made below.
        if let Some(at) = self.guess.filter(|&(at, _, after)| after && at < first + kept).map(|(at, _, _)| at) {
            self.guess = None;
            let head = self.head.as_ref().expect("a pass has its head");
            let (row, n) = ((16 * d) as u64, (first + kept - at).min(head.chain.as_ref().map_or(1, |c| c.sent.max(1))));
            let mut again = self.gpu.device.create_command_encoder(&Default::default());
            again.copy_buffer_to_buffer(&head.saved, (at - first - 1) as u64 * row, &head.last, 0, row);
            if n > 1 {
                again.copy_buffer_to_buffer(&head.saved, (at - first) as u64 * row, &head.x, 0, (n - 1) as u64 * row);
            }
            self.gpu.submit([again.finish()]);
            self.head_run(at, &run[at - first..][..n], 1, false, None, 0);
        }
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let history = self.layer.get(self.hist.0).map(|layer| &layer.mixer[self.hist.1..self.hist.1 + 1]);
        if let Some(mixer) = history {
            // The n-gram history.
            self.gpu.queue.write_buffer(&self.params, 0, &k::pos(first, kept));
            dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, mixer, kept);
        }
        if behind() {
            // The head's catch-up ran behind the output, every position as if it stays
            // (`step_inner`): the entries of those that stay are what a catch-up of them alone
            // writes, and the others are written again before anything reads them, as a draft
            // step's are. `last` is the residual of the last that stays, as the run left it; in
            // one submission with the history's.
            let (head, row) = (self.head.as_ref().expect("a pass has its head"), (16 * d) as u64);
            enc.copy_buffer_to_buffer(&head.saved, (kept - 1) as u64 * row, &head.last, 0, row);
        }
        if behind() || history.is_some() {
            self.gpu.submit([enc.finish()]);
        }
        (self.pos, self.stats.tokens) = (first + kept, self.stats.tokens - (count - kept));
        self.unkept = self.routed.split_off(kept * layers * used); // the moves count them too (moves.rs `Rule::back`)
        if !self.trading.back {
            self.unkept.clear();
        }
        self.inputs.truncate(kept * layers * d);
        self.mixed.truncate(kept * layers * d);
        self.moves_due = kept; // made while the next pass's first draft step runs (`moves_made`)
        if !behind() {
            self.head_run(first + 1, &run[1..kept], 0, false, Some(kept - 1), 0);
        }
        Ok(())
    }

    /// A draft step's commands as `head_run` encodes them for one token, with the ten into RAM and
    /// `event` set behind its kernels (`Head::ahead`).
    fn step_commands(&self, event: vk::Event) -> wgpu::CommandBuffer {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.step_kernels(&mut enc, event);
        enc.finish()
    }

    /// A draft step's kernels for one token, as `head_run` dispatches them, and `event` set behind them.
    fn step_kernels(&self, enc: &mut wgpu::CommandEncoder, event: vk::Event) {
        let head = self.head.as_ref().expect("the head is not loaded");
        step_kernels(enc, &self.gpu, &self.pipes, &head.jobs, event);
    }

    /// Behind a pass's run of `count` positions (`step_inner`; `checked`: a checking run, else a
    /// pass's run of one position), the first part of the next pass's first draft step on a
    /// guess (`guess_step`): the most likely token after each of the run's positions, found on the
    /// GPU (k::BEST) and left in RAM, an event set behind them. Submitted at once, so that it runs
    /// right behind the run's output. False where no guess is made: none for this head
    /// (`guessing`), the catch-up not behind the output (`behind`), or no room in the context for
    /// the next pass after every position of the run.
    pub(super) fn guess_found(&mut self, count: usize, checked: bool) -> bool {
        if !behind() || self.pos + count >= self.ctx || self.head.as_ref().is_none_or(|head| head.guessing.is_none()) {
            return false;
        }
        // The last guess's step is seen done before its events are cleared for this one: on a
        // guess that held its ten were read behind its event, and on one that did not, the steps
        // after it are done, and it before them.
        let out = std::mem::take(&mut self.guess_out);
        // So are the steps of a chain behind it (`Chain`), its last event the last of its commands.
        if let Some(c) = self.head.as_mut().and_then(|head| head.chain.as_mut()) {
            let sent = std::mem::take(&mut c.sent);
            if sent > 0 {
                self.gpu.wait_for_gpu(c.events[sent - 1]);
                if let Some(clock) = c.clock {
                    // Safety: the chain's flags, which the GPU wrote before the last event.
                    let ran = |step: usize| unsafe { std::ptr::read_volatile(c.at.add(k::CHAIN_FLAGS + step)) } == 1;
                    c.took.take(&self.gpu.stamped(clock, 2 * sent as u32), sent, ran);
                }
                c.events[..sent].iter().for_each(|&e| self.gpu.reset(e));
            }
        }
        self.chain_now = None;
        let g = self.head.as_ref().and_then(|head| head.guessing.as_ref()).expect("found above");
        if out {
            self.gpu.wait_for_gpu(g.events[2]);
        }
        g.events.iter().for_each(|&e| self.gpu.reset(e));
        // Made during the run where it could be (`Behind`).
        let made = self.behind_made.as_mut().and_then(|b| b.found.take()).filter(|(of, _)| *of == (count, checked));
        let commands = match made {
            Some((_, commands)) => commands,
            None => best_commands(&self.gpu, &self.pipes, &g.jobs[checked as usize], g.events[0], count),
        };
        self.send(commands);
        true
    }

    /// Commands submitted, or held for the one submission behind a run's last layer (`behind_last`).
    pub(super) fn send(&mut self, commands: wgpu::CommandBuffer) {
        match self.behind_last.as_mut() {
            Some(held) => held.push(commands),
            None => _ = self.gpu.submit([commands]),
        }
    }

    /// The rest of `guess_found`'s guess: the next pass's first draft step, on the token and at
    /// the position where a pass that writes the most likely token goes on, with the residual of
    /// the position before as `last`, as `take_back` leaves it. Submitted behind the head's catch-up
    /// of the run, it waits on the GPU for the CPU to fill `Guessing::given` (`guess_given`),
    /// copies its `Pos`, the residual's row and the token's embedding from there, and sets an
    /// event of its own once its ten are in RAM. So the GPU runs it while the CPU reads the run's
    /// logits and picks. Where the next pass's token is the one guessed for that position,
    /// `head_run` runs nothing again: the same kernels on the same inputs, the same bits. Where it
    /// is another, the step is run again as before, and what this one wrote into the head's cache
    /// is written again before anything reads it, as a draft that is not kept leaves it.
    pub(super) fn guess_step(&mut self, count: usize, checked: bool) {
        let d = self.d;
        // A chain's steps (`Chain`): as many as a pass drafts at most, and as many as the next pass
        // may draft (`floors`, at the farthest position the guess may take), so that no step runs on
        // nothing where the floors stop it; none where that is one step.
        let steps = self.draft.min(self.short - 1);
        let most = self.floors(self.pos + count).len().min(steps);
        let head = self.head.as_ref().expect("guess_found found the head");
        let g = head.guessing.as_ref().expect("guess_found found it");
        let chain = head.chain.as_ref().filter(|_| most > 1);
        // Made during the run where it could be (`Behind`).
        let made = self.behind_made.as_mut().and_then(|b| b.step.take()).filter(|(of, _)| *of == (count, checked, chain.is_some()));
        let first = match made {
            Some((_, commands)) => commands,
            None => {
                let s = StepParts { jobs: &head.jobs, params: &head.params, fan: &head.fan, given: &g.given, row: &g.row, last_row: &g.last_row, events: g.events, clock: chain.and_then(|c| c.clock) };
                guess_first(&self.gpu, &self.pipes, &s, chain.map(|c| &c.state), &self.ple_in, d, checked)
            }
        };
        let chained = chain.is_some();
        // After the first step, the chain's (`Chain`): after each step its ten into RAM and what the
        // next one needs, then the next step on the workgroups k::HEAD_NEXT gave it; encoded ahead
        // as far as the CPU had time to (`chain_ahead`), the rest now.
        let rest: Vec<wgpu::CommandBuffer> = match self.head.as_mut().and_then(|head| head.chain.as_mut()).filter(|_| chained) {
            Some(c) => {
                c.steps(steps);
                (0..2 * most - 1).for_each(|k| _ = c.encode(&self.gpu, &self.pipes, k));
                c.sent = most;
                c.ahead[..2 * most - 1].iter_mut().map(|made| made.take().expect("encoded above")).collect()
            }
            None => vec![],
        };
        let held = self.behind_last.take().unwrap_or_default();
        self.gpu.submit(held.into_iter().chain([first]).chain(rest));
    }

    /// While the CPU would wait for the GPU: a step more of the next chain's commands (`Chain::ahead`),
    /// where they are not all there. False where there is nothing to encode.
    pub(super) fn chain_ahead(&mut self) -> bool {
        // As far as the floors let the next pass draft (`floors`): the rest where a chain asks for it.
        let steps = self.draft.min(self.short - 1);
        let most = self.floors(self.pos).len().min(steps);
        match self.head.as_mut().and_then(|head| head.chain.as_mut()).filter(|_| most > 1) {
            Some(c) => c.encode_one(&self.gpu, &self.pipes, steps, most),
            None => false,
        }
    }

    /// The chain under way (`Chain`) is of no further use to the pass: its steps after the one the
    /// GPU runs now run on nothing.
    pub(super) fn chain_halt(&mut self) {
        if let Some(c) = self.head.as_ref().and_then(|head| head.chain.as_ref()).filter(|c| c.sent > 0) {
            // Safety: a word of RAM the GPU only reads.
            unsafe { c.halt.write_volatile(1) };
        }
        self.chain_now = None;
    }

    /// The CPU's part of `guess_step`, which the step waits for on the GPU. Once the GPU has found
    /// the most likely token after each position of the run (`guess_found`), the positions a pass
    /// that writes it keeps of the run's `tokens`, as `pass` keeps them; the next token, the most
    /// likely after the last of those; then into `Guessing::given` the step's `Pos` at the position
    /// after them, the row of `Head::saved` of the last of them, and the token's row of the head's
    /// embedding, decoded as `head_run` decodes it; then the event. Called whatever happens after
    /// `guess_step`, so that the GPU never waits for it in vain.
    pub(super) fn guess_given(&mut self, tokens: &[u32], checked: bool) {
        // Spinning, with no poll of the device: a poll that lets go of the run's command buffers
        // takes the CPU some 0.2 ms, and where the GPU found the tokens meanwhile, the step waited
        // for the poll (as `wait_polling` did here). The poll after the guess lets go of them
        // (`step_inner`), where the CPU has the time: the GPU runs the guessed step then.
        let head = self.head.as_ref().expect("guess_found found the head");
        let g = head.guessing.as_ref().expect("guess_found found it");
        self.gpu.wait_for_gpu(g.events[0]);
        // Safety: words of mapped RAM that k::BEST wrote before the event was set.
        let best = |at: usize| unsafe { std::ptr::read_volatile(g.found.add(2 * at)) };
        let mut kept = 1;
        while kept < tokens.len() && best(kept - 1) == tokens[kept] {
            kept += 1;
        }
        let token = best(kept - 1);
        self.guess_set(token, kept, checked);
    }

    /// `guess_given` where the caller's draws are known (`Qwen4::draws`): the positions of the run's
    /// `tokens` the caller will keep and the token it will draw after them, from the run's logits
    /// (`logits`, read before this) with the numbers its draws will take, one a position in order
    /// (`Draws::pick_logits`) from `logits`, the run's as `step_inner` reads them: the caller's own
    /// picks where it draws so, where the GPU's most likely token is what a draw takes at some 87% of
    /// passes.
    pub(super) fn guess_drawn(&mut self, tokens: &[u32], checked: bool, draws: crate::sampling::Draws, logits: &[f32]) {
        let vocab = self.vocab;
        // From each position's pairs where the logits came into RAM as few (few.rs): the same draw
        // as from the whole row (`Draws::pick`), which they hold every token of that it weighs.
        let pairs = self.few.as_ref().map(|few| &few.pairs).filter(|pairs| !pairs.is_empty());
        let rows = pairs.map_or(logits.len() / vocab, |pairs| pairs.len());
        // With KEYHOLE_REJECT, where the draft was drawn from the head's distribution, the token
        // its rule writes there (`decided`).
        let pick = |k: usize, t: usize| {
            self.decided(t, logits).unwrap_or_else(|| match pairs {
                Some(pairs) => draws.pick(k, &pairs[t]).0,
                None => draws.pick_logits(k, &logits[t * vocab..][..vocab]),
            })
        };
        let mut kept = 1;
        let mut token = pick(1, 0);
        while kept < tokens.len() && token == tokens[kept] && kept + 1 <= rows {
            kept += 1;
            token = pick(kept, kept - 1);
        }
        if kept < tokens.len() && token == tokens[kept] {
            // The run's logits stop short of its positions: the most likely token's guess.
            return self.guess_given(tokens, checked);
        }
        self.guess_set(token, kept, checked);
    }

    /// The rest of the guess's part (`guess_given`, `guess_drawn`): the step's `Pos` at the position
    /// after the run's first `kept`, the row of `Head::saved` of the last of them, `token`'s row of the
    /// head's embedding; then the event.
    fn guess_set(&mut self, token: u32, kept: usize, checked: bool) {
        let d = self.d;
        let head = self.head.as_ref().expect("guess_found found the head");
        let g = head.guessing.as_ref().expect("guess_found found it");
        let pos = self.pos + kept;
        let len = d / 32 * if head.q8 { 34 } else { 18 };
        let decode = if head.q8 { cpu::q8_row } else { cpu::q4_row };
        let embedding = decode(&head.table[token as usize * len..][..len]);
        let given = [k::run(pos, 1, 1, 0), k::pos(pos, 4), k::pos(kept - 1, 0)].concat();
        // Safety: `given`'s memory, which the GPU reads only after the event below, and the last
        // guess's step is done (`guess_found`).
        unsafe {
            std::ptr::copy_nonoverlapping(given.as_ptr(), g.given_at, GIVEN);
            std::ptr::copy_nonoverlapping(bytes(&embedding).as_ptr(), g.given_at.add(GIVEN), d * 4);
        }
        // A chain behind the step (`guess_step`): its first step's position, the drafts the pass
        // there may make and the confidence each needs, as `drafts` will find them.
        if let Some(c) = head.chain.as_ref().filter(|c| c.sent > 0) {
            let floors = self.floors(pos);
            // Safety: the chain's words, which its kernels read only after the event below, and
            // the last chain is done (`guess_found`).
            unsafe {
                c.halt.write_volatile(0);
                c.at.write_volatile(pos as u32);
                c.at.add(1).write_volatile(floors.len().min(c.sent) as u32);
                for (i, &floor) in floors.iter().enumerate() {
                    c.at.add(2 + i).write_volatile((floor as f32).to_bits());
                }
            }
            self.chain_now = Some(ChainNow { pos, steps: c.sent, read: 0, best: token });
        }
        self.gpu.set(g.events[1]);
        (self.guess, self.guess_out) = (Some((pos, token, checked)), true);
        self.guessed[checked as usize][0] += 1;
    }

    /// The head on `tokens` at positions `pos` on (docs/qwen4-mtp.md section 3), each with the
    /// residual x holds `shift` rows before its own (0 or 1; with 1 the first takes
    /// `Head::last`). As far as its cache, which is all a position the model has run owes it
    /// (the catch-up: a position's keys and values are made of its first mixer's output); or
    /// with `whole`, for one token, the layer and the logits too, which go to the logits'
    /// staging buffer: a draft step, whose residual is then row 0 of x. `back`: the model's run
    /// of that many positions left its last layer not written back on its rows (its output
    /// was of one position, on rows of its own): that is done first, so that x holds every
    /// position's residual. `keep`: the row of x whose residual becomes `Head::last`, once the
    /// head has read its inputs and before it writes its own x over them; ALL: every row of a
    /// checking run, from 0 to `tokens.len()`, into `Head::saved` instead. Submits and waits
    /// for nothing; the layers' buffers it runs on are free between two of the model's runs.
    pub(super) fn head_run(&mut self, pos: usize, tokens: &[u32], shift: usize, whole: bool, keep: Option<usize>, back: usize) {
        // A pass's first draft step on this token at this position, or the entry in the head's
        // cache that it writes, run behind the last pass's output on a guess (`guess_step`):
        // nothing is run again, and a step's ten are read behind its event (`head_top`). Any
        // other run of the head leaves the guess behind.
        if let Some((at, token, after)) = self.guess.take() {
            if (at, tokens, shift, keep, back) == (pos, &[token][..], 1, None, 0) {
                self.guessed[after as usize][1] += 1;
                if whole {
                    self.head_wait = self.head.as_ref().and_then(|head| head.guessing.as_ref()).map(|g| g.events[2]);
                    // With a chain behind it, the step's ten in the chain's first slot.
                    if let Some(c) = self.head.as_ref().and_then(|head| head.chain.as_ref()).filter(|_| self.chain_now.is_some()) {
                        (self.head_wait, self.head_read) = (Some(c.events[0]), Some(c.at.wrapping_add(k::CHAIN_HEADER) as *const u32));
                    }
                } else {
                    self.chain_halt(); // the pass makes no step of the head's: the chain's are of no use
                }
                return;
            }
            self.chain_halt(); // the guess did not hold: nor do the steps of the chain behind it
        }
        // A further step of the chain behind the guess (`Chain`): on the token the chain's step
        // before found most likely, at the position after it, where the chain went on to it.
        if let Some(c) = self.chain_now.take() {
            let step = c.read + 1;
            let words = self.head.as_ref().and_then(|head| head.chain.as_ref()).map(|chain| chain.at);
            // Safety: the chain's flag of the step, which the GPU wrote before the event of the step before, read by `head_top`.
            let ran = |at: *mut u32| unsafe { std::ptr::read_volatile(at.add(k::CHAIN_FLAGS + step)) } == 1;
            if let Some(at) = words.filter(|&at| whole && (shift, keep, back) == (0, None, 0) && tokens == [c.best] && pos == c.pos + c.read && c.read > 0 && step <= c.steps && ran(at)) {
                let event = self.head.as_ref().and_then(|head| head.chain.as_ref()).map(|chain| chain.events[step - 1]);
                (self.head_wait, self.head_read) = (event, Some(at.wrapping_add(k::CHAIN_HEADER + (step - 1) * k::CHAIN_SLOT) as *const u32));
                self.chained[0] += 1;
                self.chain_now = Some(c);
                return;
            }
            if whole && shift == 0 && c.read > 0 {
                self.chained[1] += 1; // a step the pass runs itself where the chain did not go on
            }
            self.chain_halt();
        }
        if whole {
            self.head_wait = None; // this step's ten come behind `Head::top_host`'s event
        }
        let (began, mode) = (Instant::now(), if whole { profiling() } else { 0 });
        let ahead = self.head.as_mut().filter(|_| whole).and_then(|head| head.ahead.take());
        let head = self.head.as_ref().expect("the head is not loaded");
        // A row of the residual it keeps: four streams.
        let (count, row) = (tokens.len(), (16 * self.d) as u64);
        assert!(count <= self.rows_room() && pos + count <= self.ctx && (!whole || count == 1), "{count} tokens at position {pos} do not fit the head's run");
        let rows: Vec<f32> = {
            let (d, len) = (self.d, self.d / 32 * if head.q8 { 34 } else { 18 });
            let decode = if head.q8 { cpu::q8_row } else { cpu::q4_row };
            match tokens.len() >= 256 {
                // A prompt's piece's rows over the pool's threads, each row as alone, in its place: a piece of 2,048 took
                // the main thread some milliseconds before its head's run.
                true => {
                    let mut rows: Vec<f32> = Vec::with_capacity(count * d);
                    let (table, to, per) = (&head.table, rows.as_mut_ptr() as usize, count.div_ceil(16));
                    cpu::run(16, &|task: usize| {
                        for (i, &t) in tokens.iter().enumerate().skip(task * per).take(per) {
                            let row = decode(&table[t as usize * len..][..len]);
                            // Safety: row i is this task's alone, and `rows` holds `count` rows of d.
                            unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), (to as *mut f32).add(i * d), d) };
                        }
                    });
                    // Safety: every row was written above.
                    unsafe { rows.set_len(count * d) };
                    rows
                }
                false => tokens.iter().flat_map(|&t| decode(&head.table[t as usize * len..][..len])).collect(),
            }
        };
        let queue = &self.gpu.queue;
        if count > 0 {
            queue.write_buffer(&self.ple_in, 0, bytes(&rows));
            queue.write_buffer(&head.params, 0, &k::run(pos, count, shift, 0));
            queue.write_buffer(&head.fan, 0, &k::pos(pos, 4 * count));
        }
        // A catch-up's commands made during the run (`Behind`), held or submitted as below; not
        // while `engine dump` copies the run's residuals, which those commands leave out.
        if !whole && mode == 0 && self.dump.is_none() {
            if let Some((_, commands)) = self.behind_made.as_mut().and_then(|b| b.head.take()).filter(|(of, _)| *of == (count, keep, back)) {
                match self.behind_last.as_mut() {
                    Some(held) => held.push(commands),
                    None => _ = queue.submit([commands]),
                }
                return;
            }
        }
        // A draft step's commands encoded while the CPU waited for the one before (`Head::ahead`).
        if let (Some(commands), Some((_, event))) = (ahead, head.top_host) {
            self.gpu.reset(event);
            queue.submit([commands]);
            return;
        }
        // With KEYHOLE_TIMES, the GPU's clock around a draft step (read by `head_top`).
        let pool = self.times.as_mut().filter(|_| whole).map(|t| *t.head_pool.get_or_insert_with(|| self.gpu.stamps(2)));
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        if let Some(pool) = pool {
            self.gpu.stamp(&mut enc, pool, 0, Some(2));
        }
        // With KEYHOLE_HEAD_PROFILE (`Profile`), a stamp before the step, and after each kernel or the whole step.
        let profiled = (mode > 0).then(|| profile().lock().unwrap().get_or_insert_with(|| Profile { pool: self.gpu.stamps(64), start: self.gpu.event(), single: false, sums: [vec![0.0; 64], vec![0.0; 64], vec![0.0; 64]], steps: [0; 3], cpu: [[0.0; 3]; 3], pending: None }).clone_parts());
        let (profiled, start) = (profiled.map(|(pool, _)| pool), profiled.map(|(_, start)| start).filter(|_| mode == 3));
        let mut place = 0;
        if let Some(p) = profiled {
            self.gpu.stamp(&mut enc, p, 0, Some(64));
        }
        if let Some(start) = start {
            self.gpu.reset(start);
            self.gpu.started(&mut enc, start);
        }
        match profiled.filter(|_| mode == 1) {
            Some(p) => {
                for (jobs, n) in [(&head.jobs[0], count), (&head.jobs[1], 4 * count), (&head.jobs[2], count), (&head.jobs[3], count)] {
                    for j in jobs {
                        dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, std::slice::from_ref(j), n);
                        place += 1;
                        self.gpu.stamp(&mut enc, p, place, None);
                    }
                }
            }
            None => {
                let parts = BehindParts { jobs: &head.jobs, x: &head.x, saved: &head.saved, last: &head.last, best: None, step: None };
                // `engine dump`: the model's residual of each of the run's positions into the dump's rows.
                let dump = self.dump.as_ref().filter(|_| count > 0 && !whole).map(|(dump, first)| (dump, (pos - first) as u64 * row));
                catch_up(&mut enc, &self.pipes, &self.output_all, &parts, row, count, keep, back, whole, dump);
                if let Some(p) = profiled {
                    place += 1;
                    self.gpu.stamp(&mut enc, p, place, None);
                }
            }
        }
        match (&head.top, head.top_host) {
            (_, Some((_, event))) if whole => {
                self.gpu.reset(event);
                self.gpu.kernels_done(&mut enc, event);
            }
            (Some((top, staging)), None) if whole => enc.copy_buffer_to_buffer(top, 0, staging, 0, 80),
            _ if whole => enc.copy_buffer_to_buffer(&self.logits_buffer, 0, &self.logits_staging, 0, self.vocab as u64 * 4),
            _ => {}
        }
        if let Some(pool) = pool {
            self.gpu.stamp(&mut enc, pool, 1, None);
        }
        // Held for the run's one submission (`behind_last`), but where the profile waits for it below.
        match self.behind_last.as_mut().filter(|_| mode == 0) {
            Some(held) => held.push(enc.finish()),
            None => _ = queue.submit([enc.finish()]),
        }
        if mode > 0 {
            let submitted = Instant::now();
            let started = start.map(|start| {
                self.gpu.wait_for_gpu(start);
                Instant::now()
            });
            let mut p = profile().lock().unwrap();
            let p = p.as_mut().expect("made above");
            p.pending = Some((if shift == 0 { 1 } else if p.single { 0 } else { 2 }, place + 1, began, submitted, started));
        }
    }
}

impl SplitRun<'_> {
    /// The checking run's commands, encoded and submitted as `step_inner` submits a run in one
    /// piece, in submissions of 1, 2, 4, ... layers and one more of the last: the first at once,
    /// each next one while the GPU runs the one before. Returns when the first one went, and the
    /// seconds the encoding took.
    pub(super) fn run(&self, h: usize, count: usize, early: bool, clock: Option<(vk::QueryPool, u32)>) -> (Instant, f64) {
        let (rows, t0) = ((count * self.d * 4) as u64, Instant::now());
        let encoder = || self.gpu.device.create_command_encoder(&Default::default());
        let mut ends: Vec<usize> = std::iter::successors(Some(1), |&e: &usize| Some(2 * e + 1)).take_while(|&e| e < self.layers).collect();
        ends.push(self.layers);
        let (mut enc, mut first, mut from) = (encoder(), None, 0);
        self.start(&mut enc, rows, early, clock);
        for end in ends {
            (from..end).for_each(|l| self.encode_split(&mut enc, l, h, count, clock));
            if end == self.layers {
                self.end(&mut enc, count, clock);
            }
            self.gpu.submit([std::mem::replace(&mut enc, encoder()).finish()]);
            first.get_or_insert_with(Instant::now);
            from = end;
        }
        (first.expect("a model of layers"), t0.elapsed().as_secs_f64())
    }

    /// With KEYHOLE_TIMES, the GPU's clock into place `index` (`Qwen4::stamp`).
    fn stamp(&self, enc: &mut wgpu::CommandEncoder, clock: Option<(vk::QueryPool, u32)>, index: usize) {
        if let Some((pool, stamps)) = clock {
            self.gpu.stamp(enc, pool, index as u32, (index == 0).then_some(stamps));
        }
    }

    /// `Qwen4::encode_start` for a run in halves, which has no warm-up.
    fn start(&self, enc: &mut wgpu::CommandEncoder, rows: u64, early: bool, clock: Option<(vk::QueryPool, u32)>) {
        enc.copy_buffer_to_buffer(self.start_host, 0, self.cpu_in, 0, rows);
        if early {
            enc.copy_buffer_to_buffer(self.start_host, rows, self.ple_in, 0, rows);
        }
        if self.no_wait {
            enc.copy_buffer_to_buffer(self.mask_host, 0, self.mask, 0, MASK);
        }
        self.stamp(enc, clock, 0);
    }

    /// `Qwen4::encode_end` for a checking run: every position's logits on the run's own rows. A run
    /// in halves records nothing.
    fn end(&self, enc: &mut wgpu::CommandEncoder, count: usize, clock: Option<(vk::QueryPool, u32)>) {
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            dispatch(&mut pass, self.pipes, self.output_all, count);
        }
        enc.copy_buffer_to_buffer(self.logits_all, 0, self.logits_staging, 0, (count * self.vocab * 4) as u64);
        if let Some((_, places)) = clock {
            self.stamp(enc, clock, places as usize - 1);
        }
    }

    /// Layer `l` of a checking run of `count` positions in two halves (`Split`), A its first `h`
    /// and B the others: A's join of the layer before (its rows of the CPU's sum, and where this
    /// is the n-gram layer the whole run's n-gram rows), A's runs up to its picks and their
    /// hand-off; B's join, B's runs and hand-off; then both halves' shared and VRAM experts. The
    /// CPU computes A's experts while the GPU runs B's part, and B's while it runs A's part of the
    /// next layer. Never waiting, A's router waits for its layer's mask, which the CPU makes once
    /// the layer before is done for B too, as for a run in one piece. After the last layer, both
    /// joins, and the whole run's `Pos` for the output. A half's runs up to its picks go in one
    /// pass (the encoding of a pass costs the CPU, which a run in halves keeps busy), A's in two
    /// where its picks wait for the mask. The clock's places, seven a layer from 7 l: A's start,
    /// A before its router waits for the mask, A's picks, A's hand-off, B's start, B's hand-off,
    /// the experts; and 7 layers before the output.
    fn encode_split(&self, enc: &mut wgpu::CommandEncoder, l: usize, h: usize, count: usize, clock: Option<(vk::QueryPool, u32)>) {
        let s = self.split;
        let b_jobs = &s.jobs[h - 1].as_ref().expect("a run in halves where the card binds its rows")[l];
        let (one, picks, n) = ((self.d * 4) as u64, (12 * self.used) as u64, count - h);
        let (a_rows, b_rows) = (h as u64 * one, n as u64 * one);
        let at = h as u64 * (one + picks); // B's place in x_host: after A's rows and picks
        // A layer's runs up to its picks, but the n-gram history's update: a checking run leaves
        // the history as it found it (`take_back` moves it on).
        let runs = |pass: &mut wgpu::ComputePass, mixer: &[Job], rest: &[Job], count: usize| {
            let skip = if l == self.hist.0 { self.hist.1 } else { mixer.len() };
            dispatch(pass, &self.pipes, &mixer[..skip], count);
            dispatch(pass, &self.pipes, &mixer[(skip + 1).min(mixer.len())..], count);
            super::kvram::rest(self.kvram, self.gpu, pass, self.pipes, l, (0, 0), rest, count);
        };
        if l == 0 {
            enc.copy_buffer_to_buffer(&s.history, 0, &s.hist, 0, s.hist.size()); // B's history starts as the history
        }
        if l > 0 {
            self.gpu.wait_for_cpu(enc, self.events[l - 1][1]);
            enc.copy_buffer_to_buffer(&self.cpu_host, 0, &self.cpu_in, 0, a_rows);
            if l == self.hist.0 {
                enc.copy_buffer_to_buffer(&self.start_host, count as u64 * one, &self.ple_in, 0, count as u64 * one);
            }
            self.stamp(enc, clock, 7 * l);
        }
        // Never waiting, A's picks (the last of the rest) wait for the mask; exact, they go with the rest.
        let rest = &self.layer[l].rest;
        let (route, pick) = rest.split_at(rest.len() - self.no_wait as usize);
        runs(&mut enc.begin_compute_pass(&Default::default()), &self.layer[l].mixer, route, h);
        self.stamp(enc, clock, 7 * l + 1);
        if self.no_wait {
            if l > 0 {
                self.gpu.wait_for_cpu(enc, s.events[l - 1][1]);
                let at = l as u64 * MASKS;
                enc.copy_buffer_to_buffer(&self.mask_host, at, &self.mask, at, MASK);
            }
            self.stamp(enc, clock, 7 * l + 2);
            dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, pick, h);
        } else {
            self.stamp(enc, clock, 7 * l + 2);
        }
        enc.copy_buffer_to_buffer(&self.hm, 0, &self.x_host, 0, a_rows);
        enc.copy_buffer_to_buffer(&self.picked, 0, &self.x_host, a_rows, h as u64 * picks);
        self.gpu.signal_cpu(enc, self.events[l][0]);
        self.stamp(enc, clock, 7 * l + 3);
        if l > 0 {
            if !self.no_wait {
                self.gpu.wait_for_cpu(enc, s.events[l - 1][1]); // never waiting, waited for above
            }
            enc.copy_buffer_to_buffer(&self.cpu_host, a_rows, &self.cpu_in, a_rows, b_rows);
        }
        self.stamp(enc, clock, 7 * l + 4);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            if l == self.hist.0 {
                // The history as B's first position sees it: moved on by A's positions.
                dispatch(&mut pass, &self.pipes, std::slice::from_ref(&s.hist_job), h);
            }
            runs(&mut pass, &b_jobs[0], &b_jobs[1], n);
        }
        enc.copy_buffer_to_buffer(&self.hm, a_rows, &self.x_host, at, b_rows);
        enc.copy_buffer_to_buffer(&s.picked, 0, &self.x_host, at + b_rows, n as u64 * picks);
        self.gpu.signal_cpu(enc, s.events[l][0]);
        self.stamp(enc, clock, 7 * l + 5);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            dispatch(&mut pass, &self.pipes, &self.layer[l].vram, h);
            dispatch(&mut pass, &self.pipes, &b_jobs[2], n);
        }
        self.stamp(enc, clock, 7 * l + 6);
        if l + 1 == self.layers {
            self.gpu.wait_for_cpu(enc, self.events[l][1]);
            enc.copy_buffer_to_buffer(&self.cpu_host, 0, &self.cpu_in, 0, a_rows);
            self.gpu.wait_for_cpu(enc, s.events[l][1]);
            enc.copy_buffer_to_buffer(&self.cpu_host, a_rows, &self.cpu_in, a_rows, b_rows);
            let route = (self.experts + 1) as u64 * 4; // a position's router outputs
            enc.copy_buffer_to_buffer(&s.route.1, 0, &s.route.0, h as u64 * route, n as u64 * route);
            enc.copy_buffer_to_buffer(&s.full, 0, self.params, 0, 16);
            self.stamp(enc, clock, 7 * self.layers);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A floor's variable set to what is not a number is refused with its name; unset, it is none.
    #[test]
    fn a_floor_that_is_not_a_number_is_named() {
        let set = |pairs: &'static [(&'static str, &'static str)]| move |name: &str| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string());
        assert_eq!(floors_of(set(&[("KEYHOLE_SURE", "0.5"), ("KEYHOLE_DEEP", "0.9")])), Ok([Some(0.5), None, Some(0.9), None]));
        assert_eq!(floors_of(set(&[])), Ok([None; 4]));
        for (name, value) in [("KEYHOLE_SURE", "0,9"), ("KEYHOLE_SURE_DRAWN", ""), ("KEYHOLE_DEEP", "high"), ("KEYHOLE_DEEP_DRAWN", "NaN")] {
            let said = floors_of(|n: &str| (n == name).then(|| value.to_string())).unwrap_err();
            assert!(said.starts_with(&format!("{name} is \"{value}\"")), "{said}");
        }
    }
}
