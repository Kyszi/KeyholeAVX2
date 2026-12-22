//! kbench: where the GPU's part of a written token of Qwen3.8-Flash-Next goes, kernel by
//! kernel, and what this card's memory gives our kind of read (results/qwen-kernels.md).
//!
//! It needs no model file. The fixed weights are random numbers in the file's shapes
//! (docs/qwen4exp.md section 3) and in the layouts qwen4.rs gives them; every kernel is
//! qwen4_kernels.rs's, built with qwen4.rs's constants and dispatched as qwen4.rs's `dispatch`
//! does. So the GPU does a step's work on other numbers: the same bytes, the same grids.
//!
//! On Linux it runs five of these, those that find a card's fastest kernel shapes: `card`, `mma wide`,
//! `kqwide`, `reads` and `writes`. The others are Windows' only yet (kernel32, a completion port).
//!
//!   kbench mem                          the memory's rate: copies, sums and Q8_0 products, 100 MB to 4 GB
//!   kbench chains                       its last part alone: 4 GB of the step's Q8_0 matrices, shape by shape
//!   kbench gaps                         what a dispatch, a barrier and the step's hand-off cost alone
//!   kbench barrace [ROUNDS] [PER] [ROWS] [read] [busy=MIB] [yield|sleep]   the CPU's sum written into VRAM over the BAR, as a race test (gaps.rs)
//!   kbench step POS [COUNT] [RUNS]      every kernel of a step of COUNT positions at POS, timestamped one by one
//!   kbench kinds POS                    each kind of kernel of a step alone, and what leaving it out of the step takes off
//!   kbench context | ramp               why a product was slower in a step than alone (what ran before it)
//!   kbench engine POS [COUNT] [RUNS] [CPU_US]  the step as qwen4.rs submits it, its hand-off included,
//!                                       the CPU's part of a layer taking CPU_US: KEYHOLE_TIMES's parts
//!   kbench rewrites [routed|attention|products|picks|select|experts|mixer|delta|conv|writes|nl|group|class]   each rewrite's bits against the kernel it replaced
//!   kbench ram | kernel | pool          the CPU's side: this PC's RAM, the experts' kernel, a call's cost (cpu.rs)
//!   kbench drift [SECONDS] [GB] [WINDOW] [GAP] [THREADS]   the RAM's rate and an expert's time, again and again over a sitting (cpu.rs)
//!   kbench experts | cached MODEL       the engine's own experts' call on the model's experts, from RAM and from the cache (cpu.rs)
//!   kbench calls MODEL [GB] [GAP_US] [hot]   the engine's own experts' call in a written pass's shapes: 1 to 4 experts of a layer, 1 to 8 inputs each (cpu.rs)
//!   kbench pcie [MB] [GB]               what the GPU reads of RAM over its own link beside the CPU's reads (cpu.rs)
//!   kbench dmashare [TRIALS]            the copy engine fetching 1 to 8 experts of UD-Q5_K_M's size into VRAM, alone and beside a kernel, and the CPU's reads meanwhile (dmashare.rs)
//!   kbench request MODEL SOURCES [MB]   what a served request costs before its read: a conversation of MB parsed, rendered, encoded, its kept prefix (request.rs)
//!   kbench pictures N PNG...            a request holding N pictures: parsed, its pictures looked at by bytes and by text (request.rs)
//!   kbench argmax                       choosing a token from the logits: sampling.rs against the fold as it was (cpu.rs)
//!   kbench argmax SAVED.bin             a draw as the server makes it, on the real logits of a run kept by `engine run --save`
//!   kbench narrow | batchshape          a step's products asking ahead; a batch's product in other shapes (gpu2.rs)
//!   kbench kq MODEL [GB] [GAP_US] [INPUTS]   a file's Q4_K and Q6_K experts on the CPU from RAM, beside a plain read of their bytes (kq.rs)
//!   kbench kqcore MODEL                 the CPU kernels of the file's experts in the core's cache, 1 to 8 inputs (kq.rs)
//!   kbench kqtiles MODEL [gate|down|both] [PLAN...] [n=COUNTS]   the K-quant kernel over the columns in tiles, by plan, against the kernel as built (kq.rs)
//!   kbench kqgpu MODEL                  the same file's experts on the GPU from VRAM, and the products of its dense matrices (kq.rs)
//!   kbench kqnarrow MODEL [ROUNDS]       the file's dense K-quant products of rows of fewer than 32 units, as built and in shapes (kq.rs)
//!   kbench kqruns MODEL TRACE [LAYER] [ROUNDS]   a short run's VRAM experts on real routing, read cold: as built, the positions together, each expert once, at random (kq.rs)
//!   kbench card                         what a card's own operations cost, each alone: its clock, reads by their pattern, lookups,
//!                                       workgroups, experts read all over VRAM; no model file (card.rs)
//!   kbench watch [EVERY_MS] [SECONDS]   beside another run: who holds the card's memory and who keeps it busy, the engine and
//!                                       all other programs, a line a time by Windows' counters (watch.rs)
//!   kbench kqwide MODEL [ROUNDS] [in:SHAPE ...] [out:SHAPE ...]   the VRAM experts' kernels that read each input once for several
//!                                       rows (kquant_wide.rs), beside those as built, for 1 and 8 positions (wide.rs)
//!   kbench reads MODEL [ROUNDS] [KIND=SHAPE ...]   the kernels of a read that compute several rows from each fetch of the
//!                                       input (kquant_reads.rs) beside those as built, for pieces of 64, 150, 300 and
//!                                       1,024 positions, and the KEYHOLE_READ_SHAPES that reads fastest on this card (reads.rs)
//!   kbench writes MODEL [HEAD] [ROUNDS] [only=NAMES]   a written pass's kernels as built and in the shapes KEYHOLE_STEP_SHAPES
//!                                       takes, for runs of 1 to 8, and that variable's value for the fastest (writes.rs)
//!   kbench search MODEL [HEAD] [ROUNDS] [neighbours]   the search the engine runs for a card (keyhole_engine::search),
//!                                       against this card maker's sets, AMD's and NVIDIA's as the known ones (search.rs)
//!   kbench kqstep | kqshort | kqlong | kqbatch | kqmany MODEL ...   the K-quant kernels' second pass: a step's,
//!                                       a short run's, a piece's, the ceiling, the experts by expert (kq.rs)
//!   kbench qlong [COUNT] [ROUNDS]       a piece's dense products of this model by candidate, the halving
//!                                       spread over the threads and in blocks of workgroups, each a step's bits (qread.rs)
//!   kbench qmany [COUNT] [ROUNDS] [EXPERTS]   a piece's VRAM experts by expert at Qwen4-35B-A3B's shapes, by
//!                                       candidate shape of the kernel, each checked for the positions' sums (qread.rs)
//!   kbench qshapes [COUNT] [ROUNDS] [flash]   a piece's dense products at Qwen4-35B-A3B's shapes (or Flash-Next's)
//!                                       by rows x positions a workgroup, each checked for the step kernel's bits (qread.rs)
//!   kbench qshort [ROUNDS]              a step's and short runs' dense products at those shapes by rows x positions a workgroup (qread.rs)
//!   kbench qtiles MODEL                 an IQ4_NL expert's gate on the CPU for 4 to 16 vectors: the kernel that
//!                                       passes over every vector a row, against the columns in tiles (qread.rs)
//!   kbench pages FILE [READS] [THREADS...]   random reads of a row of the n-gram table, unbuffered, by threads
//!                                       each a read at a time and through a completion port: the drive's reads a second (qread.rs)
//!   kbench warm [ROUNDS]                a layer's products cold, and with part of its weights read first into the card's cache (warm.rs)
//!   kbench warmstep POS [RUNS] [CPU_US] the step as `engine` submits it, that read in the GPU's idle window before each layer (warm.rs)
//!   kbench kvpass POS [ROUNDS]          the indexer and the attention of a run of 1 and of 4 positions at POS, 12 layers (warm.rs)
//!   kbench hostgather [RUNS]            blocks of keys and values gathered by a kernel from RAM into VRAM (kvroom.rs)
//!   kbench kvcache [RUNS]               KEYHOLE_KVRAM's resolve and gather as a written token runs them (kvroom.rs)
//!   kbench ramgpu MODEL [GB] [RUNS] [direct|gather] [PARTS]   the GPU computing a share of a layer's experts in RAM
//!                                       over its link while the CPU computes the rest; their bits (ramgpu.rs)
//!   kbench indexer POS [ROUNDS]         the indexer's scores and choice, their bits and time against the kernels as they were at main b758312 (idx.rs)
//!   kbench indexerlong [COUNT] [ROUNDS] a long run's scores and choice deep in a context: IDX_SCORES against IDX_SCORES_LONG, their words and time (idx.rs)
//!   kbench bar [MOVES] [ROUNDS]         a pass's moves packed into RAM for the copy engine, or into VRAM through the BAR (bar.rs)
//!   kbench outputs [ROWS] [q4]          the output matrix (or in Q4_0, the head's) for runs of 1 to 8 positions, by each short run's kernel (fuse.rs)
//!   kbench mma probe | wide | rate | q8 | kq | short | isa   the card's matrix units (mma.rs)
//!   kbench mma exact [COUNT]            every kind of the units' kernel against the CPU's arithmetic, bit for bit (units.rs, mma/check.rs)
//!   kbench mma read MODEL [ROUNDS]      the model's long products on the units against the kernels a read takes now (units.rs)
//!   kbench mma shapes MODEL [ROUNDS]    the units' kernels of those products in every shape, and the fastest (units.rs)
//!   kbench mma parts MODEL [ROUNDS]     where the units' time goes in those products: limbs made ahead, parts cut out (units.rs)
//!   kbench xpeak | xtile                the card's pace of fused multiply-adds in the experts' form (xmany.rs)
//!   kbench xmany MODEL [ROUNDS] [SHAPE ...]   a layer's experts by expert in kquant_many's kernels against the read's (xmany.rs)
//!   kbench attn DIR [ROUNDS] [FORMS...]   a long piece's attention on a real read's numbers (engine run with KEYHOLE_DUMP_ATTN=DIR), by form (attn.rs)
//!   kbench attnscores DIR [ROUNDS] [FORMS...]   that attention's scores alone, into a buffer, by form: each, keyUxW (attn.rs)
//!   kbench kqturned MODEL TRACE [LAYER] [ROUNDS] [IN+DOWN ...]   a short run's VRAM experts with their rows turned, each read once (turned.rs)
//!   kbench uplong MODEL [ROUNDS] [SHAPE ...]   a long piece's up product of a mixer and its output in one kernel against the two it stands for (uplong.rs)
//!   kbench deltat [ROUNDS] [FORM ...]   the delta rule of a layer in each of its forms, runs of 1 to 511 positions, on the GPU's clock (deltat.rs)
//!   kbench bfrows MODEL [ROUNDS] [SHAPE ...]   a batch's products of bf16 rows (the router, the indexer) in the read's shapes against the kernel as built (bfrows.rs)
//!   kbench walk [COUNT] [ROUNDS] [FORMS...]   a long piece's delta rule by chunks, the prep and the walk by form, every word against main's (walk.rs)
//!   kbench isa KERNEL [CONSTANT=VALUE ...]   a kernel's machine code as the driver compiles it, through VK_AMD_shader_info (isa.rs)
//!   kbench stats                        what the driver counts of the K-quants' and Q8_0's kernels as it compiled them (isa.rs)
//!
//! Switches for the model the step commands build (the kernels before a rewrite are kept here,
//! verbatim, so that both can be timed in one job): KBENCH_ROUTED=old, KBENCH_ATTEND=old,
//! KBENCH_PICK=old, KBENCH_SELECT=old (each kernel as it was before its rewrite); KBENCH_SHORT=0
//! (a short run's products on the batch's kernel, as before main 77d4b7f); KBENCH_ATTEND=split
//! (the attention in two kernels), KBENCH_NL=shared, KBENCH_PICK=serial|rank (parts cut out, to
//! time them); KBENCH_ONLY=A|B (only the kernels so named, in `step`). The second pass's:
//! KBENCH_AHEAD=1 (a step's products asking for one step of a thread's walk at a time),
//! KBENCH_WRITE=old (the write-backs so), KBENCH_SELECT=one (the indexer's choice in one kernel),
//! KBENCH_ATTEND=one (the attention in one kernel), each as it was before its rewrite; and
//! gpu2.rs's cuts and trials. The ninth pass's: KBENCH_MODEL=35b or 35b-q8 (the step commands in
//! Qwen4-35B-A3B's shapes, its experts in IQ4_NL or Q8_0; KBENCH_VRAM=N of its picks in VRAM, 7 or
//! 6 unless set); KBENCH_EXPERTS=plain (the VRAM experts' gate and up as before they asked ahead)
//! or a number (that many steps ahead); KBENCH_EXPERT_ROWS=N (their rows a workgroup);
//! KBENCH_SHORTS=plain (a run of 2's products asking for one step at a time); KBENCH_SIX=short (runs
//! of 5 and 6 by the kernel of 8 positions, as before), KBENCH_SHORT_BY=short|pair (runs of 7 and 8
//! by the kernel of 8 or 2), KBENCH_QUAD_BY=pair (runs of 3 and 4 by the kernel of 2); and
//! `rewrites experts` (with KBENCH_STEPS, the forms of a step's add tried). The tenth pass's: KBENCH_FUSE=0 (the
//! mixers' low-rank step, up product and output in three kernels, as before) or two (in one kernel of two
//! positions a workgroup); KBENCH_PICK=ac13066 (the picks as they were before
//! it); runs of 7 and 8 by the kernel of 4 unless KBENCH_SHORT_BY says otherwise. The fourteenth pass's:
//! KBENCH_WRITE=main (the write-backs five elements at a time, as before), KBENCH_DELTA=plain or held
//! (DELTA, or the held delta rule of runs, for every run; by default a step's DELTA and a run's held
//! one), fetch (the state asked for first) and cut1, cut2, cutw, cutn (parts of it cut out, to time
//! the rest); `rewrites writes` and `rewrites delta`. The fifteenth pass's: KBENCH_PICK=fdc1dd6 (the
//! picks by a sort of all places in every call, as before), KBENCH_DELTA=split (a step's delta rule
//! with a head's columns among four workgroups, without its norm: wrong numbers, to time it). The
//! sixteenth pass's: KBENCH_NL=const (the VRAM experts' IQ4_NL levels in a constant array, as before
//! they took them from workgroup memory), lds, poly or cut (rewrites::nl_form; cut: wrong numbers);
//! KBENCH_COPIES=N (the recurrent layers' state in N copies, as the engine with a head of N - 1
//! drafts keeps it); KBENCH_DELTA=nowrite (the delta rule without its writes of the state: wrong
//! numbers, to time them); KBENCH_AHEAD=all or allN (a step's Q8_0 products asking for a thread's
//! whole walk at once, at most N steps); `rewrites nl`; `isa` of experts_in, experts_out, their
//! _plain forms, NAME:FORM, q8, q8_pair, q8_quad and delta_runs_nowrite. The seventeenth pass's:
//! a batch's mixers by their three kernels and its attention by key head (k::attend_group), as the
//! engine runs a piece; KBENCH_GROUP=0 (ATTEND for every run, as before); KBENCH_DELTA=heldcutn (the
//! delta rule of runs without its norms' sums: wrong numbers, to time them); `rewrites group`;
//! `isa attend` and `attend_group`. The eighteenth pass's: `qforms` (a piece's Q8_0 products by the
//! batch kernel's form, `qwen4_kernels::batch_form`); KEYHOLE_TRADE=0 (the halving spread as before,
//! read by `qwen4_kernels::batch`, so for `engine` and `step` too); KEYHOLE_NORMS=0 (a piece's delta
//! rule with its norms inside the walk, as a short run's); `rewrites delta` with `delta_pieces` and
//! runs of 9 and 300; `isa q8_batch`, `q8_batch_trade`, `q8_batch_up` and `q8_batch_up_trade`. The
//! nineteenth pass's: a step's and a run of up to 4's delta rule by a relay down a head's rows, and a
//! step's and a short run's attention by class, as the engine has them; KEYHOLE_RELAY=0 (DELTA or
//! delta_runs, as before), KBENCH_DELTA=relay, relay2 or relay8 (the relay of 4, 2 or 8 threads a
//! column, for every run), relaynowrite (the relay of 4 without its writes of the state: wrong
//! numbers, to time them); KEYHOLE_CLASS=0 (ATTEND, as before), KBENCH_AHEAD_CLASS=N (values a
//! thread of the attention by class asks for at once, 32 unless set); `rewrites delta` with the
//! relays and `rewrites class`; `isa delta_relay`, `attend_class` and `attend_join`. The twentieth
//! pass's: a run of 3 and 4's Q8_0 products of 300 rows or fewer asking ahead, as the engine has them
//! (KEYHOLE_QUAD_AHEAD=0: none, as before; KBENCH_QUAD_AHEAD=N: those of N rows or fewer);
//! KBENCH_PAIR_ROWS=R and KBENCH_QUAD_ROWS=R (a run of 2's and of 3 and 4's products with R rows a
//! workgroup); the relay with a run's norms and inputs outside its walk, as the engine has it
//! (KEYHOLE_HOIST=0 or KBENCH_DELTA=each: a position at a time, as before); `rewrites delta` with
//! both; `isa attend_scores`. The twenty-first pass's: the engine's fetches (k::fetch) and a layer's
//! mixer and the rest in one pass, as the engine has them (KEYHOLE_FETCH=0, KEYHOLE_ONE_PASS=0 or
//! KBENCH_PASSES=2: as before); KBENCH_FETCH=PLACE:MIB[@W],... (fetches at other places: model.rs
//! `fetch_plan`), KBENCH_FETCH_GROUPS=G (their workgroups, 16 unless set); KBENCH_VRAM_ORDER=1|2|3 (the
//! shared expert's products beside the VRAM experts'); KBENCH_IDX_FIRST=1 (the indexer's product before
//! the attention's). The twenty-second pass's: a short run's VRAM experts' gate and up with the run's
//! positions together in the grid, as the engine has it (KEYHOLE_TOGETHER=0: as before);
//! KBENCH_COPIES=1 against 4 for runs (a run that writes only its last position's state);
//! KBENCH_SHARED=early (the shared expert's gate and up right after the router's product, before the
//! picks); `kqruns` (a short run's VRAM experts of a K-quant file on real routing, read cold) and
//! `kqnarrow` (a K-quant file's products of short rows, as built and by `step_as`; the engine takes
//! 8 threads a row unless KEYHOLE_NARROW=0).

#[cfg(windows)]
use gaps::{gaps, race, ramp};
#[cfg(windows)]
use mem::{chains, mem};
#[cfg(windows)]
use step::{context, engine, kinds, profile};
#[cfg(any(windows, target_os = "linux"))]
use keyhole_engine::gpu::bytes;
#[cfg(windows)]
use keyhole_engine::gpu::Gpu;

#[cfg(windows)]
mod attn;
#[cfg(windows)]
mod walk;
#[cfg(windows)]
mod bar;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod card;
#[cfg(windows)]
mod cmdmem;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod cpu;
#[cfg(windows)]
mod dmashare;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod fuse;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod gaps;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod gpu2;
#[cfg(windows)]
mod idx;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod isa;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod kq;
#[cfg(windows)]
mod kvroom;
#[cfg(target_os = "linux")]
#[allow(dead_code)]
mod linux;
#[cfg(windows)]
mod mem;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod mma;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod model;
#[cfg(windows)]
mod qread;
#[cfg(windows)]
mod ramgpu;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod reads;
#[cfg(windows)]
mod request;
#[cfg(windows)]
mod units;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod rewrites;
#[cfg(any(windows, target_os = "linux"))]
mod search;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod step;
#[cfg(windows)]
mod warm;
#[cfg(windows)]
mod bfrows;

mod deltat;
#[cfg(windows)]
mod uplong;
#[cfg(windows)]
mod xmany;
#[cfg(windows)]
mod turned;
#[cfg(windows)]
mod watch;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod wide;
#[cfg(any(windows, target_os = "linux"))]
#[cfg_attr(not(windows), allow(dead_code))]
mod writes;

#[cfg(windows)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, default: usize| args.get(i).map_or(default, |a| a.parse().expect("a number"));
    let float = |i: usize, default: f64| args.get(i).map_or(default, |a| a.parse().expect("a number"));
    match args.first().map(|s| s.as_str()) {
        Some("mem") => mem(),
        Some("card") => card::card(),
        Some("watch") => watch::watch(num(1, 500) as u64, float(2, 3600.0)),
        Some("kqwide") => wide::wide(std::path::Path::new(&args[1]), num(2, 9), args.get(3..).unwrap_or(&[])),
        Some("reads") => reads::reads(std::path::Path::new(&args[1]), num(2, 5), args.get(3..).unwrap_or(&[])),
        Some("writes") => writes::writes(&args[1..]),
        Some("search") => search::search(&args[1..]),
        Some("chains") => {
            let gpu = Gpu::new().expect("a GPU");
            let pool = gpu.stamps(2);
            chains(&gpu, pool)
        }
        Some("gaps") => gaps(),
        Some("race") => race(num(1, 100_000), num(2, 256), args.get(3).is_some_and(|a| a == "fence")),
        Some("barrace") => gaps::bar_race(num(1, 100_000), num(2, 256), num(3, 4), args.iter().any(|a| a == "read"), args.iter().find_map(|a| a.strip_prefix("busy=")).map_or(0, |m| m.parse().expect("busy=MIB")), args.iter().map(|a| a.as_str()).find(|a| ["yield", "sleep"].contains(a))),
        Some("step") => profile(num(1, 2000), num(2, 1), num(3, 10)),
        Some("kinds") => kinds(num(1, 2000)),
        Some("context") => context(),
        Some("ramp") => ramp(),
        Some("engine") => engine(num(1, 2000), num(2, 1), num(3, 10), args.get(4).map_or(0.0, |a| a.parse().expect("a number"))),
        Some("rewrites") => rewrites::all(&args[1..]),
        Some("ram") => cpu::ram(float(1, 4.0)),
        Some("drift") => cpu::drift(float(1, 60.0), float(2, 4.0), float(3, 5.0), float(4, 0.0), num(5, 16)),
        Some("kernel") => cpu::kernel(float(1, 4.0)),
        Some("pool") => cpu::pool(float(1, 4.0), float(2, 250.0)),
        Some("bits") => cpu::bits(),
        Some("narrow") => gpu2::narrow(),
        Some("batchshape") => gpu2::batch_shapes(),
        Some("pcie") => cpu::pcie(num(1, 512), float(2, 4.0)),
        Some("pictures") => request::pictures(num(1, 9), &args[2..]),
        Some("request") => request::request(std::path::Path::new(&args[1]), std::path::Path::new(&args[2]), float(3, 1.0)),
        Some("argmax") if args.len() > 1 => cpu::draws(std::path::Path::new(&args[1])),
        Some("argmax") => cpu::argmax(),
        Some("experts") => cpu::experts(std::path::Path::new(&args[1]), float(2, 8.0), float(3, 250.0), num(4, 1)),
        Some("calls") => cpu::calls(std::path::Path::new(&args[1]), float(2, 4.0), float(3, 120.0), args.get(4).is_some_and(|a| a == "hot")),
        Some("cached") => cpu::cached(std::path::Path::new(&args[1]), float(2, 8.0), float(3, 200.0), args.get(4).is_some_and(|a| a == "mixed")),
        Some("kq") => kq::cpu(std::path::Path::new(&args[1]), float(2, 4.0), float(3, 250.0), num(4, 1)),
        Some("kqcore") => kq::core(std::path::Path::new(&args[1])),
        Some("kqtiles") => {
            // kqtiles MODEL [gate|down|both] [PLAN ...] [n=COUNT,COUNT,...]
            let counts: Vec<usize> = args.iter().find_map(|a| a.strip_prefix("n=")).map_or(vec![1, 2, 3, 4, 6, 8, 16, 32], |l| l.split(',').map(|c| c.parse().expect("a count")).collect());
            let plans: Vec<String> = args.iter().skip(3).filter(|a| !a.starts_with("n=")).cloned().collect();
            kq::tiles(std::path::Path::new(&args[1]), args.get(2).map(|s| s.as_str()).filter(|s| *s != "both"), &plans, &counts)
        }
        Some("kqgpu") => kq::gpu(std::path::Path::new(&args[1])),
        Some("kqnarrow") => kq::narrow(std::path::Path::new(&args[1]), num(2, 9)),
        Some("kqruns") => kq::runs(std::path::Path::new(&args[1]), std::path::Path::new(&args[2]), num(3, 20), num(4, 9)),
        Some("kqstep") => kq::step(std::path::Path::new(&args[1]), num(2, 15), args.get(3).map_or(true, |a| a != "experts"), args.get(3).map_or(true, |a| a != "dense")),
        Some("kqbatch") => kq::batch(std::path::Path::new(&args[1]), num(2, 1354), num(3, 5)),
        Some("kqshort") => kq::short(std::path::Path::new(&args[1]), num(2, 7), &args.get(3).map_or(vec![2, 3, 4, 8], |c| c.split(',').map(|n| n.parse().expect("COUNTS: numbers by commas")).collect::<Vec<usize>>())),
        Some("kqlong") => kq::long(std::path::Path::new(&args[1]), num(2, 1354), num(3, 5)),
        Some("kqmany") => kq::many(std::path::Path::new(&args[1]), num(2, 1354), num(3, 5)),
        Some("qlong") => qread::long(num(1, 1024), num(2, 5)),
        Some("qmany") => qread::many(num(1, 1024), num(2, 5), num(3, 136)),
        Some("qshort") => qread::short(num(1, 5)),
        Some("qshapes") => qread::shapes(num(1, 1024), num(2, 5), args.get(3).is_some_and(|a| a == "flash")),
        Some("qforms") => qread::forms(num(1, 1024), num(2, 5)),
        Some("qtiles") => qread::tiles(std::path::Path::new(&args[1])),
        Some("pages") => qread::pages(std::path::Path::new(&args[1]), num(2, 32_768), &args.get(3..).filter(|a| !a.is_empty()).map_or(vec![16, 64, 128, 256], |a| a.iter().map(|n| n.parse().expect("a number of threads")).collect())),
        Some("warm") => warm::warm(num(1, 7)),
        Some("warmstep") => warm::warm_step(num(1, 2000), num(2, 10), float(3, 240.0)),
        Some("kvpass") => warm::kv_pass(num(1, 32764), num(2, 7)),
        Some("hostgather") => kvroom::host_gather(num(1, 9)),
        Some("kvcache") => kvroom::kv_cache(num(1, 15)),
        Some("dmashare") => dmashare::dmashare(num(1, 40)),
        Some("ramgpu") => ramgpu::ramgpu(std::path::Path::new(&args[1]), float(2, 4.0), num(3, 200), args.get(4).map_or("direct", |a| a.as_str()), args.get(5).map_or("1234", |a| a.as_str())),
        Some("indexer") => idx::bench(num(1, 131_000), num(2, 7)),
        Some("indexerlong") => idx::long(num(1, 1024), num(2, 3)),
        Some("bar") => bar::bar(num(1, 26), num(2, 9)),
        Some("outputs") => fuse::outputs(num(1, 248_320), args.get(2).is_some_and(|a| a == "q4")),
        Some("mma") if args.get(1).is_some_and(|a| a == "probe") => mma::probe(),
        Some("mma") if args.get(1).is_some_and(|a| a == "wide") => mma::wide(),
        Some("mma") if args.get(1).is_some_and(|a| a == "wide-alone") => mma::wide_alone(),
        Some("mma") if args.get(1).is_some_and(|a| a == "rate") => mma::rate(num(2, 2000), num(3, 8)),
        Some("mma") if args.get(1).is_some_and(|a| a == "mix") => mma::mix(num(2, 3)),
        Some("mma") if args.get(1).is_some_and(|a| a == "isa") => mma::isa(args.get(2).map(|s| s.as_str()), args.get(3).map(|s| s.as_str()), args.get(4).map(|s| s.as_str())),
        Some("mma") if args.get(1).is_some_and(|a| a == "q8") => mma::q8(num(2, 1024), num(3, 5), args.get(4).is_some_and(|a| a == "all")),
        Some("mma") if args.get(1).is_some_and(|a| a == "kq") => mma::kq(&args[2], num(3, 1024), num(4, 5), args.get(5).is_some_and(|a| a == "all")),
        Some("mma") if args.get(1).is_some_and(|a| a == "short") => mma::short(num(2, 12352), num(3, 2048), num(4, 9)),
        Some("mma") if args.get(1).is_some_and(|a| a == "exact") => units::exact(num(2, 150)),
        Some("mma") if args.get(1).is_some_and(|a| a == "read") => units::read(std::path::Path::new(&args[2]), num(3, 5)),
        Some("mma") if args.get(1).is_some_and(|a| a == "shapes") => units::shapes(std::path::Path::new(&args[2]), num(3, 5)),
        Some("mma") if args.get(1).is_some_and(|a| a == "parts") => units::parts(std::path::Path::new(&args[2]), num(3, 5)),
        Some("xpeak") => xmany::peak(),
        Some("xtile") => xmany::tile(),
        Some("kqturned") => turned::runs(std::path::Path::new(&args[1]), std::path::Path::new(&args[2]), num(3, 16), num(4, 5), args.get(5..).unwrap_or(&[])),
        Some("xmany") => xmany::many(std::path::Path::new(&args[1]), num(2, 5), args.get(3..).unwrap_or(&[])),
        Some("mma") if args.get(1).is_some_and(|a| a == "forms") => units::forms(std::path::Path::new(&args[2]), num(3, 5), args.get(4..).unwrap_or(&[])),
        Some("mma") if args.get(1).is_some_and(|a| a == "placed") => units::placed(std::path::Path::new(&args[2]), num(3, 5)),
        Some("walk") => walk::walk(num(1, 2048), num(2, 5), args.get(3..).unwrap_or(&[])),
        Some("attn") => attn::attn(std::path::Path::new(&args[1]), num(2, 5), args.get(3..).unwrap_or(&[])),
        Some("attnscores") => attn::scores(std::path::Path::new(&args[1]), num(2, 5), args.get(3..).unwrap_or(&[])),
        Some("uplong") => uplong::uplong(std::path::Path::new(&args[1]), num(2, 5), args.get(3..).unwrap_or(&[])),
        Some("deltat") => deltat::run(num(1, 7), args.get(2..).unwrap_or(&[])),
        Some("bfrows") => bfrows::bfrows(std::path::Path::new(&args[1]), num(2, 5), args.get(3..).unwrap_or(&[])),
        Some("isa") => isa::isa(&args[1..]),
        Some("stats") => isa::stats(),
        Some("isascan") => isa::scan(std::path::Path::new(&args[1])),
        Some("scratchring") => cmdmem::scratch_ring(),
        Some("cmdkinds") => cmdmem::kinds(num(1, 200)),
        Some("cmdmem") => cmdmem::cmdmem(num(1, 100), num(2, 3), num(3, 1)),
        _ => {
            eprintln!("usage: kbench mem | gaps | step POS [COUNT] [RUNS] | engine POS [COUNT] [RUNS] [CPU_US] | rewrites [NAME] | isa KERNEL [CONSTANT=VALUE ...]");
            std::process::exit(2);
        }
    }
}

/// On Linux, the five benchmarks a card's test runs to find its fastest kernel shapes: `card`,
/// `mma wide`, `kqwide`, `reads` and `writes`. The modules they take helpers from build there too
/// (cpu.rs's and kq.rs's kernel32 calls through linux.rs), the rest of their benchmarks unreached.
#[cfg(target_os = "linux")]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, default: usize| args.get(i).map_or(default, |a| a.parse().expect("a number"));
    match args.first().map(|s| s.as_str()) {
        Some("card") => card::card(),
        Some("kqwide") => wide::wide(std::path::Path::new(&args[1]), num(2, 9), args.get(3..).unwrap_or(&[])),
        Some("reads") => reads::reads(std::path::Path::new(&args[1]), num(2, 5), args.get(3..).unwrap_or(&[])),
        Some("writes") => writes::writes(&args[1..]),
        Some("search") => search::search(&args[1..]),
        Some("mma") if args.get(1).is_some_and(|a| a == "wide") => mma::wide(),
        Some("mma") if args.get(1).is_some_and(|a| a == "wide-alone") => mma::wide_alone(), // `mma wide`'s probe, in a process of its own
        _ => {
            eprintln!("usage on Linux: kbench card | mma wide | kqwide MODEL [ROUNDS] | reads MODEL [ROUNDS] | writes MODEL [HEAD] [ROUNDS] | search MODEL [HEAD] [ROUNDS] [neighbours]. The other benchmarks are Windows only yet: they use kernel32 and a completion port.");
            std::process::exit(2);
        }
    }
}

/// Elsewhere none: cpu.rs's kernels are x86's and its RAM calls Windows' or Linux's.
#[cfg(not(any(windows, target_os = "linux")))]
fn main() {
    eprintln!("kbench runs on Windows, and in part on Linux. The engine itself runs on Linux.");
    std::process::exit(2);
}
