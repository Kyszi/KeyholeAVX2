# The lab

Python (and a little bash and Rust) beside the engine: the 32-bit reference the engine is checked
against, the references for its text side, and the studies behind every record in `results/`.
Run the Python with `python -I` from the repository's root, in the environment of
`docs/setup.md`, step 3. Most scripts read prepared inputs from `results/cache/`, which is not in
git; a script's own docstring says what it reads and how it is run.

Two naming habits: `qwen4` means Qwen3.8-Flash-Next (its architecture is `qwen4exp` in the model
file), and a script named `q<topic>.py` is a study of Qwen3.8-Flash-Next by replay of recorded
routing: counts only, no model and no GPU, unless its line says otherwise.

## Qwen3.8-Flash-Next: the reference and its checks

| Script | What it does |
|---|---|
| `qwen4.py` | the model read straight from its GGUF file, exact on the CPU in 32-bit floats: the reference of exact mode; makes the engine's check files (`model-check`, `expert-check`) |
| `qwen4-check.sh` | `qwen4.py` against llama.cpp on one prompt, in short jobs |
| `qwen_experts.py` | the routed experts decoded and computed on their own, for the engine's store and kernels to be checked against |
| `qwen4_mtp.py` | the model's drafting head on top of `qwen4.py` |
| `qwen4_mtp_check.py` | the drafting head's check file: its layout, and what can be read from it alone |
| `qwen4-mtp-check.sh` | makes the drafting head's check file for one text, in short jobs |
| `qwen4-mtp-lab.sh` | the lab's model and head on a sequence llama.cpp wrote, in short jobs |
| `qwen4_vision.py` | the vision encoder read from its projector file: a picture to the rows the text model reads, exact on the CPU; Flash-Next's file and Qwen4-35B-A3B's, and any projector of the same encoder (it was also checked on the BF16 files of a model since removed) |
| `qwen4_vision_llama.py` | llama.cpp's own answers about a picture, for `qwen4_vision.py` to be checked against, on any of the three vision parts; and prompts with pictures cut as llama.cpp cuts them (`cut`) |
| `qwen4-vision-check.sh` | `qwen4_vision.py` against llama.cpp, in short jobs |
| `vision_proof.py` | a picture in a Messages request reaches the model, from end to end, without Claude Code |

## References for the engine's text side

| Script | What it does |
|---|---|
| `qwenfixture.py` | Qwen3.8-Flash-Next's tokens, rendered requests and replies as llama.cpp gives them: `engine/fixtures/qwen-*`, and `engine/src/tokenizer/letters.rs`; what the text side reads of two files' headers, compared (`same`) |

## Fewer bits

| Script | What it does |
|---|---|
| `qwen4_lossy.py` | what storing Qwen3.8-Flash-Next's weights in fewer bits costs its output, class by class; makes the 4-bit copies (`prep`) |
| `qwen4_finer.py` | which layers get a 4-bit copy (`plan`: the set `qwen-lean` uses), and rounding against a tensor's input (`pilot`) |
| `qwen4_outrows.py` | the output matrix in two steps: how many stored rows would keep the sampler's draw exact |
| `qfixed8.py` | the 100 tensors every token uses, as the model's 8-bit file holds them, copied into a file of their own for the 4-bit file to run with (`KEYHOLE_FIXED8`) |
| `qshrink.py` | what holding the 4-bit experts smaller without a new rounding would give: the entropy of their indices, and the error of a factored or Kronecker form at their size (`results/qwen-lossy.md`, "What no rounding gives") |
| `qlora.py` | a LoRA adapter merged into the model's Q8_0 tensors with numpy, as ggml rounds: the reference for `KEYHOLE_LORA`, written as a side file that `KEYHOLE_FIXED8` and `qwen4.py --fixed8` read (`results/qwen-lora.md`) |

## Where experts are: replays of recorded routing

| Script | What it does |
|---|---|
| `qtiers.py` | what each tier policy would serve, from recorded routing alone |
| `qroute.py` | what the routing looks like: how flat the ten weights are, how early a layer's picks can be told |
| `qnowait.py` | what never waiting would stand in for, from an exact pass's routing |
| `qram.py` | which expert should leave RAM: reads from the SSD a token under several rules |
| `qkeep.py` | the same question at length, and what the warm-up file is worth |
| `qkeep_texts.py` | the texts `qkeep.py` replays, built from this repository |
| `qmixed.py` | experts of the 8-bit file beside those of the 4-bit file: the set the engine would choose, saved runs against each other, and what a split of memory would cost |
| `kvcache.py` | the sparse attention's chosen blocks, as an engine of 2026-12-05 wrote them down (`KEYHOLE_CHOICES`, which this engine does not have), against VRAM holding the recent positions and a cache of chosen blocks: what keeping old keys and values in RAM would read over the card's link (`results/kv-ram.md`) |
| `qquants.py` | a file of Qwen4-35B-A3B in other packings (unsloth's, `docs/quants.md`) against the 8-bit file, tensor by tensor: each packing within its rounding of the same weights, which holds the decoders to a reading through another |
| `qhot.py` | which experts VRAM should hold while the model writes in a session, and with what warm-up |
| `qhot_sessions.py` | the sessions `qhot.py` replays, each token marked as read or written; `lines`: the same with the line numbers of Claude Code's Read taken out |
| `qcoact.py` | whether knowing which experts are picked together would put more of a reply in VRAM |
| `qstart.py` | what a reply finds in memory when it starts, and what could be put there |
| `qdrive.py` | what never waiting reads from the drive behind a written token, how much of it is wasted, and what a faster token leaves the drive |
| `qcache.py` | the processor's cache as a tier: how well a guess names the experts the CPU will compute |
| `qcachetrace.py` | the same question on a run's recorded routing (`engine run --learn`), with the engine's rule for what VRAM holds replayed: the layer's lately used RAM experts as the guess |
| `foresight.py` | whether a small network on h′ could name a written token's misses (the picks VRAM does not hold) a token or a layer ahead, on traces of `engine run --foresight` (`results/foresight.md`: no gain) |
| `placement.py` | the moves' rule replayed on a recording of `engine run --passes` (every run's picks, the positions taken back too, VRAM's experts, the moves), checked call by call against the engine's, and rules that count an expert once a pass or count the positions taken back: the RAM experts a written token each leaves the CPU (`results/qwen4-35b.md`: no gain) |
| `qlookup.py` | drafts copied from the context: what a checking pass would have accepted; `lines`: and copied from the context without Read's line numbers too (`docs/negative-results.md`: at most 1.3%) |
| `qparts.py` | where two traces of the engine (`KEYHOLE_TRACE`) first part in their picks, and whether it is a tie |
| `tiersim.py` | a routing trace replayed through this PC's tiers, for gpt-oss (whose engine is gone: kept as it was, a text the Qwen sessions read) |
| `sim.py` | the tier rules and a clock fitted to this PC: a recorded run of gpt-oss's engine (gone) replayed under other settings; kept as it was, a text the Qwen sessions read (`qkeep_texts.py`, `qquality.py`) |

## Sessions, clients and tasks

| Script | What it does |
|---|---|
| `session.py`, `session.sh` | a scripted session of Claude Code's shape against `engine serve`, and where its seconds go (`check`: its parsing, no model) |
| `client.py` | what a coding client sends to a model, recorded without a model |
| `window.py` | one session of Claude Code against the recorder, to find when it compacts |
| `qcalls.py` | which tool the model calls to write or change a file, and whether the call is well formed |
| `serve.py` | talks to `engine serve` as another program would, through chat completions |
| `pagecheck.mjs`, `pageprobe.mjs` | a page a session wrote, opened in this PC's Edge without a window: its console, its controls worked one by one, frames a second, pictures; and whether its canvas answers a drag and its own buttons, pixel by pixel over time |
| `session_log.py` | what a session's context was made of, from the server's log alone: by request, by kind of token, by the context held; and what taking stale parts out of the history would have cost (arithmetic, not a run) |
| `logparts.py` | where a served session's written tokens went, from the engine's log: the milliseconds a token by part, by the context held and by the session's thirds |
| `shareprice.py` | the GPU computing a share of a written run's RAM experts, priced on a session's log: its hand-off tables by run length, and what the share would save with the copy engine's measured times (`results/qwen4-35b.md`) |
| `logpasses.py` | a served session's passes by the positions they checked, its drafts made and kept, and its reads by the tokens run, from the same log |
| `logdepth.py` | the same log by the context its requests had: what was written by kind, the passes by their length with their parts, the blocks the cache of old keys read from RAM, and the reads; for setting two sessions side by side (`results/qwen4-35b.md`, "A real session on the half cache and the pinned pool") |
| `readcycle.py` | a session's reads after its replies for `engine run` with `KEYHOLE_READS`: `make`, a cycle of replies and reads of six sizes from a session's tokens; `sum`, a run's reads by size, several logs side by side; `session`, a served session's reads by size from its log's request lines, and the first log's reads at the last's speeds |
| `chatcalls.py` | what the model's tools did in a conversation of the app's chat, from its file, counts only: the calls by tool and how each ended, the replies that only looked at a page through a command or read a picture, what Write refused, how much of each page WebFetch gave, the pictures' share of the file ([results/client.md](../results/client.md), "The app's tools in a session that built a site") |
| `adlclocks.py` | the GPU's clocks, activity, power and temperatures as its driver reads them, every tenth of a second while a run goes on: whether the card boosts while the engine writes (`docs/benchmarks.md`, "The reference PC") |
| `adltuning.py` | what the driver's tuning page allows on the card and what is set now, read from the driver and nothing set: the core's and the memory's highest clocks, the power limit, the memory's timing |
| `interleave.py` | Two conversations interleaved against a served engine, as an editor's client sends them: each request's seconds and tokens kept, parked or not ([results/park.md](../results/park.md)) |
| `headlist.py` | what a list of tokens costs the drafting head in drafts, counts only: `cover`, of the tokens a conversation wrote, those a list of the vocabulary's first K tokens lacks, alone and with the tokens the context held before; `drafts`, the same of the drafts a traced run kept; `kept`, a run's prompt and reply as a conversation that `engine run` with `KEYHOLE_READS` writes again whatever the drafts (`results/qwen4-35b.md`, "The drafting head's list with the tokens the context holds") |
| `agent.py`, `agent.sh` | a yardstick of what a coding agent needs, asked through `engine serve` |
| `tasks.py` | a yardstick of questions whose answers are known by construction, made from a seed (`check`: its self-check) |
| `serve-tasks.sh` | sends yardstick tasks to `engine serve` in short jobs |
| `same.py` | how close two runs of `engine chats --save` (a command of gpt-oss's engine, gone) are; kept as it was, a file the scripted sessions read (`qhot_sessions.py`, `qkeep_texts.py`) |

## llama.cpp and the model that fits in VRAM

| Script | What it does |
|---|---|
| `chat.py`, `prompts.json` | the lab's chat prompts through a running llama.cpp server: baseline speed and token sequences |
| `qwen4_mtp_llama.py` | llama.cpp's server on a few requests, with or without a drafting head |
| `qwen4-mtp.sh` | llama.cpp on Qwen3.8-Flash-Next with and without its head |

## The first studies

| Script | What it does |
|---|---|
| `gguf_bytes.py` | a GGUF file's bytes by tensor group, and what a token reads |
| `gguf_compare.py` | two GGUF files' headers side by side, from their first bytes alone: each tensor's name, packing and shape, and the settings that differ |
| `kquants.py` | ggml's K-quants Q2_K to Q6_K, its IQ packings IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS, and its Q2_0, dequantized in numpy as ggml-quants.c does it, to the bit, and their products; writes the engine's fixture of real rows; `against-ggml` checks every packing against ggml's own C decoders (`results/kernels-kq.md`, `results/quants.md`) |
| `kquant_grids.py`, `make_grids.py` | the IQ packings' lookup tables, generated by `make_grids.py` from llama.cpp's ggml-common.h, which writes `engine/src/kquant_grids.rs` too (`results/quants.md`, "Ten low-bit packings against ggml's own decoders") |
| `ggml_rows.c`, `ggml_rows.sh` | ggml's own `dequantize_row_*` functions as a command, built with gcc from llama.cpp's ggml-quants.c unchanged: the reference `kquants.py against-ggml` compares with |

## Archive

Scripts of models the engine no longer runs (gpt-oss, Ornith-1.5, Qwen3.8-27B) and the first studies on
OLMoE-1B-7B are in [archive/](archive/README.md); nothing current reads them. Their commands name
paths and files of their time.

| Script | What it does |
|---|---|
| `archive/lab.py` | the first harness: a trick that reads fewer weights, scored against exact OLMoE-1B-7B |
| `archive/tricks.py` | the tricks `lab.py` scores, one class an idea |
| `archive/frontier.py` | the sweep of bytes read a token against how far the output moves (`results/archive/frontier.csv`) |
| `archive/routing_stats.py` | how OLMoE spreads its routing weight, and how concentrated its expert use is |
| `archive/memfit.py` | whether this PC really gives the memory a tier simulation assumes |
| `archive/qwen27-mtp.sh` | Qwen3.8-27B in VRAM on llama.cpp, with and without its own head |
