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
//!       --moves N (experts a written token moves into VRAM: qwen4.rs), --post-read N (after a read of
//!       N positions or more the reply's first tokens move more experts, qwen4.rs; 0: none); and --vision MMPROJ.gguf, the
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
//! WARM.bin is recorded routing: the experts it used most start in VRAM, those it used last start in
//! RAM. Experts take what VRAM's budget leaves free beside the rest of the model; --vram-gb G caps
//! that. run, chat and serve take --no-wait K [--wanted W]: a reply never waits for the SSD
//! (qwen4.rs), and --head HEAD.gguf [--draft K] [--sure P]: they write with the head that drafts
//! further tokens.

use cli::chat::chat;
use cli::checks::{check, kernel_checks, servecheck, tokcheck};
use cli::job::job;
use cli::serve::serve;
use cli::tools::{keep, tokens};
use std::io;
use std::path::Path;

mod cli;

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // The commands that run the model are its own (qwen4/commands.rs); its text side goes on below.
    if args.len() >= 2 && ["verify", "run", "against", "back", "timing", "mtp", "dump"].contains(&args[0].as_str()) && keyhole_engine::qwen4::runs(Path::new(&args[1])) {
        return keyhole_engine::qwen4::command(&args);
    }
    let flag = |name: &str, default: f64| {
        let at = args.iter().position(|a| a == name);
        at.map_or(default, |i| args[i + 1].parse().unwrap_or_else(|_| panic!("{name} needs a number")))
    };
    let word = |name: &str| args.iter().position(|a| a == name).map(|i| args.get(i + 1).unwrap_or_else(|| panic!("{name} needs a value")).clone());
    match args.first().map(String::as_str) {
        Some("tokens") if args.len() == 3 || args.len() == 4 => tokens(Path::new(&args[1]), &args[2], args.get(3).map(Path::new)),
        Some("tokcheck") if args.len() >= 3 => tokcheck(Path::new(&args[1]), &args[2..]),
        Some("check") if args.len() >= 3 => check(Path::new(&args[1]), Path::new(&args[2]), word("--small-ram").as_deref().map(Path::new)),
        Some("keep") if args.len() >= 3 => keep(
            Path::new(&args[1]),
            Path::new(&args[2]),
            flag("--ram", 8642.0) as usize,
            flag("--vram", 2560.0) as usize,
            flag("--prompt", 1000.0) as usize,
            match word("--rule").as_deref() {
                None | Some("lru") => false,
                Some("worth") => true,
                Some(other) => panic!("--rule is lru or worth, not {other}"),
            },
            args.iter().any(|a| a == "--back"),
        ),
        Some("kernels") if args.len() == 2 => kernel_checks(Path::new(&args[1])),
        Some("vision") => keyhole_engine::qwen4_vision::command(&args),
        Some("make") => keyhole_engine::make::command(&args),
        Some("job") => job(&args),
        Some("servecheck") if args.len() == 4 => servecheck(Path::new(&args[1]), Path::new(&args[2]), Path::new(&args[3])),
        Some("serve") if args.len() >= 3 => serve(
            Path::new(&args[1]),
            Path::new(&args[2]),
            flag("--port", 8080.0) as u16,
            flag("--vram-gb", f64::INFINITY),
            flag("--ram-gb", 20.0),
            flag("--ctx", 4096.0) as usize,
        ),
        Some("chat") if args.len() >= 3 => chat(
            Path::new(&args[1]),
            Path::new(&args[2]),
            flag("--vram-gb", f64::INFINITY),
            flag("--ram-gb", 20.0),
            flag("--ctx", 4096.0) as usize,
            word("--reasoning").as_deref(),
            flag("--tokens", 1000.0) as usize,
            args.iter().any(|a| a == "--show-reasoning"),
            ["--temperature", "--top-p", "--top-k"].map(|f| word(f).map(|v| v.parse().unwrap_or_else(|_| panic!("{f} needs a number")))),
            flag("--seed", 1.0) as u64,
        ),
        _ => {
            eprintln!("usage: engine verify | run | against | back | timing | mtp MODEL.gguf ...   (qwen4/commands.rs)");
            eprintln!("       engine check MODEL.gguf CHECK.bin [--small-ram LEVELS.bin]");
            eprintln!("       engine keep TRACE.bin WARM.bin [--ram N] [--vram N] [--prompt N] [--rule lru|worth] [--back]");
            eprintln!("       engine kernels MODEL.gguf");
            eprintln!("       engine vision ...   (qwen4_vision.rs)");
            eprintln!("       engine tokens MODEL.gguf TEXT|@FILE [OUT.bin]");
            eprintln!("       engine tokcheck MODEL.gguf FILE.bin...");
            eprintln!("       engine chat MODEL.gguf WARM.bin [--reasoning none|low|medium|high|xhigh] [--temperature T] [--top-p P] [--top-k K] [--seed S] [--tokens N] [--show-reasoning] [--ctx N] ...");
            eprintln!("       engine serve MODEL.gguf WARM.bin [--port N] [--ctx N] [--vram-gb G] [--ram-gb G] [--vision MMPROJ.gguf [--picture-tokens N]] [--shed MARK [--shed-whole K] [--shed-whole-tokens T]]");
            eprintln!("       engine servecheck MODEL.gguf REQUESTS.json TOKENS.bin");
            eprintln!("       engine make head-q4|experts-iq4nl|uncensored-iq4nl IN OUT [--threads N]   (or IN --against REF [--tensors FROM..TO]: make.rs)");
            eprintln!("       engine job keep NAME | engine job run NAME PROGRAM [ARGS...]   (the app's tools: cli/job.rs)");
            eprintln!("       run, chat and serve also take --no-wait K [--wanted W]: never wait for the SSD; --still: experts stay where they start;");
            eprintln!("       --head HEAD.gguf [--draft K] [--sure P]: write with the head that drafts further tokens (qwen4.rs); --batch N: a prompt N tokens at a time");
            std::process::exit(2);
        }
    }
}
