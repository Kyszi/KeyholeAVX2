//! Keyhole engine. Every command takes a model file of the architecture qwen4exp: Qwen3.8-Flash-Next
//! or Qwen4-35B-A3B (any of its files if it is split).
//!
//!   engine verify | run | against | back | timing | mtp MODEL.gguf ...
//!       The model's own commands (qwen4/commands.rs): the whole model against the lab's reference
//!       (`verify`), writing text and its speed (`run`), against llama.cpp's logits (`against`), the
//!       context going back (`back`), the GPU's kernels timed (`timing`), the drafting head against
//!       its reference (`mtp`).
//!
//!   engine check MODEL.gguf CHECK.bin [--small-ram LEVELS.bin]
//!       One expert on one input, against what the lab's reference computed (CHECK.bin from
//!       `python lab/qwen_experts.py check`). With --small-ram, RAM holds the experts in 3 bits,
//!       each code one of 8 levels per layer and matrix (the table and its CHECK.bin from
//!       `python lab/qwen4_lossy.py table`; store.rs).
//!
//!   engine keep TRACE.bin WARM.bin [--ram N] [--vram N] [--prompt N] [--rule lru|worth] [--back]
//!       No model: recorded routing (`run --learn`) through the store's rule of which expert
//!       leaves RAM (store.rs; worth: tiers::Worth), as `python lab/qkeep.py C engine` replays
//!       it (RAM 8642 experts, VRAM 2560, a prompt of 1000); prints the experts read from the
//!       SSD a token, and what choosing who makes room for a read costs.
//!
//!   engine kernels MODEL.gguf
//!       The GPU's expert kernels and a Q8_0 product on the model's own weights: checked against
//!       the CPU, then timed; then the CPU's experts timed.
//!
//!   engine vision ...
//!       The vision encoder alone (qwen4_vision.rs).
//!
//!   engine tokens MODEL.gguf TEXT [OUT.bin]
//!       Prints the tokens of TEXT (@FILE: the text of FILE); special tokens written out in it
//!       (`<|im_start|>`) are single tokens. With OUT.bin, writes them there too (u32 each), as
//!       `run` reads a prompt.
//!
//!   engine tokcheck MODEL.gguf FILE.bin...
//!       Tokenizes the text of each recorded token sequence in the files (engine/fixtures) and
//!       counts those that give the recorded tokens.
//!
//!   engine chat MODEL.gguf WARM.bin [--reasoning none|low|medium|high|xhigh] [--temperature T] [--top-p P] [--top-k K]
//!               [--seed S] [--tokens N] [--show-reasoning] [--ctx N] [--vram-gb G] [--ram-gb G] [--batch N]
//!       A conversation: reads a line from standard input, answers it while writing it, reads the
//!       next. The model sees the whole conversation so far, in the file's chat format (qwen.rs);
//!       only the tokens that differ from what the context holds are run again. An empty line or the
//!       end of input ends it; `/reset` starts a new conversation. Sampling not given is the model
//!       file's (Flash-Next: temperature 1, top-p 0.95, top-k 20), drawn from a seeded generator
//!       (--seed, default 1), so one seed gives one conversation. Prints the answer only, or with
//!       --show-reasoning the reasoning too; the speed of each answer goes to standard error.
//!       --tokens (default 1000) counts reasoning and answer; --ctx defaults to 4096. --reasoning none
//!       turns the reasoning off; none given is the template's default.
//!
//!   engine serve MODEL.gguf WARM.bin [--port N] [--ctx N] [--vram-gb G] [--ram-gb G]
//!       OpenAI's chat-completions API, with streaming and calls to tools, on http://127.0.0.1:N/v1
//!       (default 8080), for other programs (server.rs), and Anthropic's Messages API for Claude Code
//!       (code.sh). One request at a time; what the context holds of a conversation is kept for its
//!       next request. --ctx defaults to 4096. It also takes --batch N (default 1024), --still and
//!       --moves N (experts a written token moves into VRAM: qwen4.rs); and --vision MMPROJ.gguf, the
//!       model's vision part, with which it sees the pictures of a request, each resized to
//!       --picture-tokens N at most (1024); without it a picture is a line of text. And --shed MARK
//!       [--shed-whole K] [--shed-whole-tokens T]: when a conversation's prompt would hold MARK tokens
//!       or more, all but its newest steps are rendered short from then on (their reasoning gone, a
//!       long argument as `…` with a line in its result, a long result's middle as a line that says
//!       how much is no longer shown: server.rs; a call the model writes with such a mark is never
//!       sent), K (4) of them whole at most, and only as many as leave T (4096) tokens or fewer out of
//!       their short form, the newest one whatever it holds (a T of 0: no such bound); without the
//!       flag, or with a MARK of 0, a history leaves the context never.
//!
//!   engine servecheck MODEL.gguf REQUESTS.json TOKENS.bin
//!       Whether chat-completions requests with tools (engine/fixtures, from `python lab/qwenfixture.py
//!       prompts`) render into the tokens llama.cpp's server gives.
//!
//!   engine make RECIPE IN OUT [--threads N]   (or RECIPE IN --against REF [--tensors FROM..TO])
//!       A model file made from another, byte for byte as llama.cpp's llama-quantize made it (make.rs).
//!
//!   engine job keep NAME | engine job run NAME PROGRAM [ARGS...]
//!       The Keyhole app's tools run their programs in Windows jobs, so that what they leave running ends
//!       with the app (cli/job.rs).
//!
//!   engine gpu
//!       The GPU the engine runs on, as one JSON object: its name, its memory, what the driver grants of it now, whether
//!       it is an integrated one, and the path the CPU's kernels take on this processor (simd: avx512, avx2 or scalar);
//!       where no GPU can be had, {"error": ..., "simd": ...} and status 1 (cli/tools.rs; the app asks, app/pc-linux.mjs).
//!
//!   engine watch PID [EVERY_MS]
//!       What process PID puts on this PC and holds of it, a line of JSON every EVERY_MS (500): the GPU's load by it, the
//!       CPU's, the drives' reads, its working set, its VRAM and the card's, by Windows' own counters, until PID ends or
//!       the standard input closes (cli/watch.rs; the app's panels, app/pc.mjs). Reads no model; Windows only.
//!
//!   engine watch --users
//!       Every process's dedicated VRAM, one JSON line, `{"users":[{"pid":1234,"bytes":5678},...]}`, by the same counters'
//!       English names (the app's look at what else holds the GPU, app/checks.mjs). Windows only.
//!
//!   engine inspect MODEL.gguf [--ple PLE.gguf] [--mtp default|off|FILE | --head FILE] [--vision MMPROJ.gguf] [--warm WARM.bin] [serve's flags] [--json]
//!       What a start of MODEL would find, from the files' headers alone (no GPU, nothing loaded): its architecture and
//!       packings, its n-gram table (in the file, from --ple, or missing), the tensors the load would repack in Q8_0,
//!       whether it holds every setting and tensor the load reads, its tokenizer and the chat format's special tokens,
//!       the drafting head the flags choose and whether it fits, the vision file, the warm-up trace given with --warm
//!       and the values of serve's flags given after MODEL. With --json, one JSON object, for the app's "Use own model"
//!       (cli/inspect.rs). Ends with status 1 where the start would stop.
//!
//! Every command that reads a model takes --ple FILE: the model's n-gram (engram, PLE) table from a file of its own,
//! for the fine-tunes whose files leave it out (sources.rs). run, chat and serve take --mtp default|off|FILE and
//! --no-mtp beside --head: which drafting head writes, a head that does not fit said and left out (qwen4/mtp.rs).
//! serve takes --name NAME, the model's id in /v1/models (default: its file's name, without a split's -00001-of-0000N).
//!
//! WARM.bin is recorded routing: the experts it used most start in VRAM, those it used last start in
//! RAM. Experts take what VRAM's budget leaves free beside the rest of the model; --vram-gb G caps
//! that. run, chat and serve take --no-wait K [--wanted W]: a reply never waits for the SSD
//! (qwen4.rs), and --head HEAD.gguf [--draft K] [--sure P]: they write with the head that drafts
//! further tokens.

use cli::chat::chat;
use cli::flags::{count, flag, word};
use cli::inspect::inspect;
use cli::checks::{check, kernel_checks, servecheck, tokcheck};
use cli::job::job;
use cli::serve::serve;
use cli::tools::{gpu, keep, tokens};
use cli::watch::watch;
use std::io;
use std::path::Path;

mod cli;

/// An error ends the engine with its message on a line of its own, `error: ...`, and status 1.
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // --ple FILE: the n-gram table for every model this run reads (sources.rs), set before the first is read.
    if let Some(i) = args.iter().position(|a| a == "--ple") {
        let file = args.get(i + 1).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "--ple needs a file after it"))?;
        keyhole_engine::sources::use_ple(Path::new(file))?;
    }
    // The commands that run the model are its own (qwen4/commands.rs); its text side goes on below.
    if args.len() >= 2 && ["verify", "run", "against", "back", "timing", "mtp", "dump"].contains(&args[0].as_str()) && keyhole_engine::qwen4::runs(Path::new(&args[1]))? {
        return keyhole_engine::qwen4::command(&args);
    }
    let flag = |name: &str, default: f64| flag(&args, name, default);
    let count = |name: &str, default: usize, least: usize, most: usize| count(&args, name, default, least, most);
    let word = |name: &str, what: &str| word(&args, name, what);
    match args.first().map(String::as_str) {
        Some("tokens") if args.len() == 3 || args.len() == 4 => tokens(Path::new(&args[1]), &args[2], args.get(3).map(Path::new)),
        Some("tokcheck") if args.len() >= 3 => tokcheck(Path::new(&args[1]), &args[2..]),
        Some("check") if args.len() >= 3 => check(Path::new(&args[1]), Path::new(&args[2]), word("--small-ram", "a file")?.map(Path::new)),
        Some("keep") if args.len() >= 3 => keep(
            Path::new(&args[1]),
            Path::new(&args[2]),
            count("--ram", 8642, 0, usize::MAX)?,
            count("--vram", 2560, 0, usize::MAX)?,
            count("--prompt", 1000, 0, usize::MAX)?,
            match word("--rule", "lru or worth")? {
                None | Some("lru") => false,
                Some("worth") => true,
                Some(other) => return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("--rule is {other}: it takes lru or worth"))),
            },
            args.iter().any(|a| a == "--back"),
        ),
        Some("kernels") if args.len() == 2 => kernel_checks(Path::new(&args[1])),
        Some("inspect") if args.len() >= 2 => inspect(Path::new(&args[1]), &args),
        Some("tune") if args.len() >= 2 => cli::tune::tune(&args),
        Some("vision") => keyhole_engine::qwen4_vision::command(&args),
        Some("make") => keyhole_engine::make::command(&args),
        Some("job") => job(&args),
        Some("gpu") if args.len() == 1 => gpu(),
        Some("watch") if (2..=3).contains(&args.len()) => watch(&args),
        Some("servecheck") if args.len() == 4 => servecheck(Path::new(&args[1]), Path::new(&args[2]), Path::new(&args[3])),
        Some("serve") if args.len() >= 3 => serve(
            Path::new(&args[1]),
            Path::new(&args[2]),
            count("--port", 8080, 1, u16::MAX as usize)? as u16,
            flag("--vram-gb", f64::INFINITY)?,
            flag("--ram-gb", 20.0)?,
            count("--ctx", 4096, 1, u32::MAX as usize)?,
        ),
        Some("chat") if args.len() >= 3 => chat(
            Path::new(&args[1]),
            Path::new(&args[2]),
            flag("--vram-gb", f64::INFINITY)?,
            flag("--ram-gb", 20.0)?,
            count("--ctx", 4096, 1, u32::MAX as usize)?,
            word("--reasoning", "a word (none, low, medium, high or xhigh)")?,
            count("--tokens", 1000, 0, usize::MAX)?,
            args.iter().any(|a| a == "--show-reasoning"),
            [flag("--temperature", f64::NAN)?, flag("--top-p", f64::NAN)?, flag("--top-k", f64::NAN)?].map(|v| (!v.is_nan()).then_some(v)),
            flag("--seed", 1.0)? as u64,
        ),
        _ => {
            eprintln!("usage: engine verify | run | against | back | timing | mtp MODEL.gguf ...   (qwen4/commands.rs)");
            eprintln!("       engine check MODEL.gguf CHECK.bin [--small-ram LEVELS.bin]");
            eprintln!("       engine keep TRACE.bin WARM.bin [--ram N] [--vram N] [--prompt N] [--rule lru|worth] [--back]");
            eprintln!("       engine kernels MODEL.gguf");
            eprintln!("       engine inspect MODEL.gguf [--ple PLE.gguf] [--mtp default|off|FILE | --head FILE] [--vision MMPROJ.gguf] [--warm WARM.bin] [serve's flags] [--json]");
            eprintln!("       engine tune MODEL.gguf [--check | --forget] [--json] [--warm WARM.bin] [--rounds N] [--session-rounds N] [--neighbours] [--search-s S] [serve's flags]   (cli/tune.rs)");
            eprintln!("       engine vision ...   (qwen4_vision.rs)");
            eprintln!("       engine tokens MODEL.gguf TEXT|@FILE [OUT.bin]");
            eprintln!("       engine tokcheck MODEL.gguf FILE.bin...");
            eprintln!("       engine chat MODEL.gguf WARM.bin [--reasoning none|low|medium|high|xhigh] [--temperature T] [--top-p P] [--top-k K] [--seed S] [--tokens N] [--show-reasoning] [--ctx N] ...");
            eprintln!("       engine serve MODEL.gguf WARM.bin [--port N] [--ctx N] [--vram-gb G] [--ram-gb G] [--vision MMPROJ.gguf [--picture-tokens N]] [--shed MARK [--shed-whole K] [--shed-whole-tokens T]]");
            eprintln!("       engine servecheck MODEL.gguf REQUESTS.json TOKENS.bin");
            eprintln!("       engine make head-q4|experts-iq4nl|uncensored-iq4nl IN OUT [--threads N]   (or IN --against REF [--tensors FROM..TO]: make.rs)");
            eprintln!("       engine job keep NAME | engine job run NAME PROGRAM [ARGS...]   (the app's tools: cli/job.rs)");
            eprintln!("       engine watch PID [EVERY_MS]   (what PID puts on this PC, for the app's panels: cli/watch.rs)");
            eprintln!("       engine watch --users   (every process's dedicated VRAM, one JSON line: cli/watch.rs)");
            eprintln!("       run, chat and serve also take --no-wait K [--wanted W]: never wait for the SSD; --still: experts stay where they start;");
            eprintln!("       --head HEAD.gguf [--draft K] [--sure P]: write with the head that drafts further tokens (qwen4.rs); --batch N: a prompt N tokens at a time");
            eprintln!("       --mtp default|off|FILE, --no-mtp: the head chosen, one that does not fit left out (qwen4/mtp.rs); --ple FILE: the n-gram table from its own file (sources.rs)");
            std::process::exit(2);
        }
    }
}
