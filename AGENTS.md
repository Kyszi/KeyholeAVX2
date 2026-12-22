# Working on Keyhole

For anyone about to change this repository, a person or a coding agent. Read this page first: it
says where things are, which page to read next for a task, and the rules every change keeps.

## What Keyhole is

An engine, written from scratch in Rust, that runs two families of mixture-of-experts models on one
gaming PC with a 16 GB GPU and 32 GB of RAM. Qwen4-35B-A3B (35 billion weights, 40 layers of 256
experts; the 8-bit file, unsloth's UD files, ISTA-DASLab's GSQ-RCO files, an IQ4_NL-experts file made locally, and the uncensored
copy) is the fast and exact one: in 4 or 5 bits all its experts fit VRAM and RAM, so no token reads
the drive. Qwen3.8-Flash-Next (125 billion weights, 48 layers of 512 experts, 102 GB in 4 bits, and an
8-bit file) is the big one. The GPU (Vulkan, through wgpu) holds the fixed weights and the most used
experts; the CPU (AVX-512, or AVX2 where the processor has no AVX-512) computes the experts held in
24 GB of locked RAM; for Flash-Next the rest are read from the NVMe drive when a token picks them. It
serves the models to its own app, to Claude Code, and to any program that speaks OpenAI's or
Anthropic's API. Windows 11, and Linux ([docs/linux-app.md](docs/linux-app.md)); every number was measured on one PC
(`results/rig.json`) unless its record names another.

## Where things are

| Path | What |
|---|---|
| `engine/src/` | The engine; [docs/architecture.md](docs/architecture.md) has a line for every file. `main.rs` and `cli/`: the commands. `gpu.rs`: wgpu and the raw Vulkan it needs. `qwen4.rs` and `qwen4/`: the model, Qwen4-35B-A3B and Flash-Next alike (the load `open.rs`, a written token `step.rs` and its GPU commands `encode.rs`, a prompt `batch.rs` with `pairs.rs` and `direct.rs`, the drafting head `draft.rs`, drafts copied from the context `lookup.rs`, the experts' moves `moves.rs`, the CPU's part `cpu_part.rs`, old keys and values in RAM `kvram.rs`, the checks `commands.rs`, timings `times.rs`). `qwen4_kernels.rs` and `qwen4_kernels/`: its GPU kernels (WGSL); `mma.rs`: a long piece's products on the card's matrix units (SPIR-V), or off them in f32 where that is faster (`mma/floats.rs`). `tune.rs` and `tune/`: which kernel shapes a load takes (this card's tune, its family's, its maker's) and `engine tune`'s verdict; `search.rs` and `search/`: the search for a card's fastest shapes. `store.rs` and `store/`: experts in RAM and reads from the drive. `tiers.rs`: which experts move. `cpu.rs`: the CPU's share of a layer and the thread pool. `mxfp4.rs`: IQ4_NL and Q8_0 experts on the CPU. `simd.rs`: which path (AVX-512, AVX2, plain) the CPU kernels take. `kquants.rs`, `kquant_kernels.rs` and `kquant_rows.rs`: the K-quants and IQ4_XS of unsloth's files, on the CPU and the GPU. `make.rs` and `make/`: `engine make`, the model files made on this PC, byte for byte as llama-quantize made them. `server.rs` and `server/`: the HTTP server. `qwen.rs` and `qwen/`: the chat format. `qwen4_vision.rs`, `lora.rs`, `tokenizer.rs`, `sampling.rs`. |
| `engine/src/bin/kbench/` | Micro-benchmarks: `kbench.exe NAME [ARGS]` (`main.rs` lists the names). |
| `engine/fixtures/` | Small tracked inputs: warm-ups, prompts, the tokenizer's and chat format's fixtures. |
| `app/` | The Keyhole app, a part a file: `main.mjs` starts it; `host/` holds the conversation and serves the page (`start.mjs` wires the parts; `updates.mjs` and `update-install.mjs` update a release in place); `tools/` are the model's tools; `app.mjs` owns the engine and `engine/` starts it with no shell (`modes.mjs` turns a file and mode into the engine's flags as `chat.sh` does, `serve.mjs` runs and stops it, `rig.mjs` takes the rig's lock, `watch.mjs` stops it if the app is gone); `cli.mjs` is `keyhole-cli`, the models listed, downloaded and served without the window; `settings.mjs` keeps the settings, `checks.mjs` looks at this PC, `fit.mjs` reckons this PC's defaults, `models/` lists the model files (`catalog.mjs`), downloads them one at a time (`download.mjs`) and has the engine make the ones made on this PC (`make.mjs`); `mcp/` links the chat window to the MCP servers switched on (where they come from, how each is reached, the protocol's client, what the model is offered) and `mcp.mjs` gives them to Claude Code; `web/` is the page (`ui/` the frame and the chat, `screens/` the Start page with the settings and the models, `pane/` the preview pane beside the chat: a file, its changes, a page run sandboxed, `styles/`); `claude/tools-server.mjs` gives Claude Code web search and a file writer; `native/` is `Keyhole.exe` (Rust, WebView2; `Keyhole` on Linux, WebKitGTK) and `release/` packs the release's zip (`pack-linux.mjs` the Linux `.tar.gz`); `pc.mjs` reads this PC for the panels (`pc-linux.mjs` on Linux); `tests/` are its checks (`node app/tests/NAME.mjs`; `preview.mjs` draws every screen). |
| `chat.sh`, `code.sh`, `serve.sh` | The launchers from a terminal. `chat.sh` turns a mode's word (`qwen`, `qwen4-35b-iq4xs`, ...) into the engine's files and flags; the app has the same table in `app/engine/modes.mjs`. `code.sh` runs Claude Code on the engine (its tools' servers in `code-mcp.json`). |
| `rig.sh`, `refresh.sh` | `rig.sh` runs a build, test or benchmark as the machine's one job; `refresh.sh` writes a model's large files anew, in order, where the drive has slowed reading them. |
| `Keyhole.cmd` | The double-click start on Windows: the Keyhole app (`app/native`'s `Keyhole.exe` where it is built, else an Edge window). |
| `keyhole-cli.cmd` | `keyhole-cli` in a terminal: `app/cli.mjs`, on a release's own Node.js or the one on the PATH. |
| `lab/` | Python: the 32-bit reference (`qwen4.py`), the tier simulator (`sim.py`), session log tables (`logparts.py`), analyses. |
| `ssdprobe/`, `rigprobe/` | Probes of the drive and the machine. |
| `docs/` | The documentation; [docs/README.md](docs/README.md) says what each page is for. `node docs/check-links.mjs` checks every relative link of the Markdown files. |
| `results/` | Measurements with their commands. Start with [results/now.md](results/now.md) (where things stand), then [results/README.md](results/README.md) (how to read and repeat them). |
| `results/archive/`, `lab/archive/` | Records and scripts of models the engine no longer runs (gpt-oss, Ornith-1.5, the first OLMoE studies), kept as written, each with a README: history, not current. |
| `results/cache/`, `models/` | Local inputs, outputs and model files. Not in git. |
| `assets/banners/` | The project's banners: `keyhole/hero-banner-dark.svg` (the README's), and `keyhole/tiers-1280x640.png` (GitHub's link preview) and `tiers-1280x320.png` (the README's strip before it), drawn from `src/tiers.html` by `node assets/banners/keyhole/src/render.mjs`. |
| `assets/diagrams/` | `architecture.svg`: one layer of Qwen4-35B-A3B, its two compute paths (the README's "How it works"). |
| `assets/screenshots/` | The README's pictures of the app (`chat.png`, `engine.png`, `preview.png`, `start.png`, `models.png`): the real app against its scripted engine, which says the lines of a real session's log (`src/session.log`: counts and timings, made by `src/session.mjs`), paths put as stand-ins, drawn by `node assets/screenshots/src/capture.mjs`. |

## Read next, by task

- **Using it:** [README.md](README.md), [docs/setup.md](docs/setup.md), [docs/app.md](docs/app.md).
- **Changing the engine:** [docs/architecture.md](docs/architecture.md) (how a token is computed, file by file), then [docs/modes.md](docs/modes.md) (what each mode promises about its output).
- **Making it faster:** [results/now.md](results/now.md) (the numbers and what limits them now), then [docs/negative-results.md](docs/negative-results.md): what was tried and lost, with numbers. Read it before proposing an idea.
- **Exactness:** [CONTRIBUTING.md](CONTRIBUTING.md), "The gates": the checks and the hashes they must print (the K-quant files' gate is in [results/quants.md](results/quants.md)).
- **Changing a document:** [docs/README.md](docs/README.md), then `node docs/check-links.mjs` before the change goes in.
- **A model's own notes:** [docs/qwen4exp.md](docs/qwen4exp.md) (Flash-Next), [docs/qwen4-mtp.md](docs/qwen4-mtp.md) (its drafting head), [docs/qwen4-vision.md](docs/qwen4-vision.md) (pictures), [docs/qwen4-35b.md](docs/qwen4-35b.md) (Qwen4-35B-A3B), [docs/quants.md](docs/quants.md) (unsloth's files of it, with their measurements in [results/quants.md](results/quants.md)).
- **Whether an idea is new:** [docs/prior-art.md](docs/prior-art.md). It is long: search it, do not read it whole.

## Rules

1. **Every claim has a number and the command that made it.** A negative result with its numbers
   is a result; it goes into `docs/negative-results.md`.
2. **Exact mode's bits do not move.** The gates print what they print today. A change that moves
   the output on purpose stays behind a switch that is off unless set.
3. **One job on the machine at a time.** Builds, runs and benchmarks go through
   `bash rig.sh WHO SECONDS COMMAND ...` (at most 180 seconds a job). A running launcher holds the
   machine for as long as it runs: wait for it.
4. **Offline.** `cargo` with `--offline`; no downloads, no installs.
5. **Python with `python -I`**, from the repository's root.
6. **Plain, full sentences** in code comments and documents. A record says what was run, its
   output, what was not checked, and what did not work.

## Build, test, measure

```
cargo build --release --offline --manifest-path engine/Cargo.toml     # about 20 s once built before
cargo test --release --offline --manifest-path engine/Cargo.toml      # every line "0 failed"
```

Both through `rig.sh`. The gates are in `CONTRIBUTING.md`; the variables the records' commands use
(`E`, `MFLASH`, `C`, ...) in `results/README.md`. `KEYHOLE_TIMES=1` makes `run` print where a
token's time went; `python -I lab/logparts.py results/cache/code.log` turns a Claude Code session's
log into a table by context length. Compare two builds back to back in one sitting, never against
a number from another day.

## Switches

The engine reads `KEYHOLE_*` variables from the environment: the users' ones are in
[docs/setup.md](docs/setup.md); the ones that turn a measured feature off (to compare) are named
where the feature is, in the code and in its record.
