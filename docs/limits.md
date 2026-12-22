# Limits

What is not built, what was never tested, and what is known to be weak. Where the records have a number, it is here
with its record; where they have none, this page says so rather than guess. The README's "Limits" is the short form
of this page.

## One PC, and a few others

- **Every number of record was measured on one PC** ([benchmarks.md](benchmarks.md), "The reference PC"): an RX 7900
  GRE (16 GB, driver Adrenalin 26.11.2), a Ryzen 7 7800X3D, 32 GB of DDR5-6000, one NVMe drive.
- **Other PCs have run the engine**; those measured are in [benchmarks.md](benchmarks.md), "Other PCs". A contributor's RX 9070 XT (RDNA4, drivers 32.0.31044.16 and 32.0.32029.2010)
  with a Ryzen 9 5900X (no AVX-512) and 32 GB of DDR4. There five of the GPU's unit tests failed (four on the later
  driver) until kernels' loops over function arrays were written out, which the engine now chooses at start
  (`engine/src/unroll.rs`; [results/rx9070xt.md](../results/rx9070xt.md)). UD-IQ4_XS's code reply of 600 tokens was
  written there at 140.00 to 164.21 tok/s ([results/rx9070xt-host.md](../results/rx9070xt-host.md), "The checks
  run"). The model gates' check files were not on that PC, so its gates were not run.
- **A second RX 9070 XT, with a Ryzen 7 9800X3D** (Zen 5, AVX-512) and 63 GB of RAM, ran release 0.1.19 from the
  app. There **Measure this PC** wrote UD-IQ4_XS's code reply at 328.3 tok/s where the reference PC wrote 274.42 with 0.1.19
  ([benchmarks.md](benchmarks.md), "Other PCs"). Its unit tests and gates were not run there.
- **NVIDIA:** an RTX 3090 ran 0.1.19's kernels in test runs, the same text as here, and wrote a code reply of 1,500
  tokens at 245.5 and 249.2 tok/s ([results/rtx3090.md](../results/rtx3090.md));
  an RTX 4070 ran an earlier version ([results/rtx4070.md](../results/rtx4070.md)). No NVIDIA card ran the gates.
- **Not verified:** any other card (Intel was never tried), a card with less VRAM, less RAM, another drive, another driver. [setup.md](setup.md) has not been followed on a fresh PC (`docs/setup.md`, "Not recorded").
- **The speeds depend on the PC's parts.** VRAM sets how many experts are fast; the RAM's rate to the CPU (61 to 63
  GB/s here) sets the experts the CPU computes; for Qwen3.8-Flash-Next the drive sets a prompt's floor and exact
  mode's wait. With 64 GB of RAM nearly every expert a Flash-Next text uses would be held: an argument in
  `results/qwen.md`, "Exact mode's SSD part", not a measurement.
- **The CPU's kernels** pick AVX-512 where the processor has it, else AVX2 with FMA and F16C (the same bits), else
  plain code, far slower. Forced on the reference PC the AVX2 path wrote 3 to 5% slower (`results/avx2.md`;
  `KEYHOLE_SIMD`, [setup.md](setup.md)). On the Ryzen 9 5900X its UD-IQ4_XS kernel took about 46 to 49 us an expert,
  near that PC's RAM rate; the three K-quant tests whose harness then asserted AVX-512 failed there, and the harness
  now checks the AVX2 path alone on such a CPU, not run on one since ([results/rx9070xt.md](../results/rx9070xt.md)).
  The two paths were not compared on one processor without AVX-512.
- **A model's file can slow as it ages on the drive.** On the project's drive Flash-Next's file, a few days old, read
  its single matrices at 3.39 to 3.82 GB/s where a fresh copy of the same bytes read 6.61 to 6.66, and its code prompt
  at 84.6 to 93.0 tok/s where the file written anew gave 136.41 to 147.21 (`results/qwen-read.md`, "A fresh copy" and
  "The file written anew"). Why is not known, nor whether other drives do it. Each load prints the rate it got; `bash
  refresh.sh WORD` writes a word's files anew in order, with the same bytes (`docs/setup.md`, step 4).
- **The PC must be quiet.** Another program drawing on the GPU made the GPU's part about 20% slower (one evening, a
  browser was enough), and the VRAM the driver gives moved from 15.46 GB on one load to 15.86 on another
  (`docs/setup.md`, "What can go wrong").
- **Another program's GPU memory stalls the engine.** The engine sizes VRAM once, at the load. Beside an engine that
  left 0.5 GB free, another program could take 1.07 GB before Windows began to move the engine's memory, and from then
  on each token waited 0.6 to 2.0 s. The launchers and the app leave 0.6 GB (`KEYHOLE_SPARE_GB`); a browser's first
  seconds with a video page took 1.2 GB, which the app's "Room left on the GPU for other programs" can keep. Once,
  Windows logged a timeout of the GPU's engine a moment after a browser was opened beside an idle engine; that is not
  explained (`results/qwen-vram.md`).
- **End an engine through its script.** Ended in the middle of its GPU work (by bash's `kill`, for one), a writing
  engine made Windows reset the GPU's engine 2 times in 4; asked to stop first (`KEYHOLE_STOP`), as the scripts and the
  app do, 0 times in 10. Ctrl+C in a terminal asks the same way but was not measured (`results/qwen-vram.md`, "How an
  engine ends"). On Windows an engine the app or `keyhole-cli` started ends with their process when that is ended
  hard (in the Task Manager, for one), not asked: Windows ends what Node.js started with it. Elsewhere the engine's
  watcher asks it.
- **Locking RAM can fail** right after another engine or a large program ended: 2 of 6 loads in a release check, 3 of
  36 earlier session logs. The engine then takes less RAM, and a session with RAM not locked at all wrote its first
  reply at 26.3 tok/s where the records had 30.8 (`results/qwen-check.md`).

## Windows

- **Windows, and Linux on two AMD GPUs.** The store reads the model file unbuffered and locks RAM with `VirtualLock`;
  pictures are decoded by Windows' own decoder (`engine/src/qwen4_vision.rs`). The launchers are bash scripts for Git
  for Windows. On Linux the engine, pictures (the `image` crate: no TIFF, and a JPEG sent to the API may come out a few
  pixel values from Windows') and the app's window (WebKitGTK, `docs/linux-app.md`) run, checked on an AMD integrated
  GPU and an RX 9070 XT only (`docs/setup.md`, "Linux"; `results/linux.md`). There, `kbench` and
  `vramtake` do not run; the GPU's figures need the amdgpu driver; RAM is locked only where RLIMIT_MEMLOCK allows; and
  on the RX 9070 XT under RADV a step and a prompt's batch round differently (every pick the same, the hashes not:
  `results/linux.md`). macOS was never tried.
- **Vulkan on AMD cards.** The hand-off between the GPU and the CPU uses Vulkan events that the CPU sets while the GPU
  waits inside work already submitted: tested on the two AMD cards above only.

## Two models of one architecture

- **The engine runs Qwen3.8-Flash-Next and Qwen4-35B-A3B** (with its uncensored copy and its fine-tune Swift), which share one architecture and
  one forward pass (`engine/src/qwen4.rs`). Another model, even another mixture of experts, needs its own. gpt-oss,
  Ornith-1.5 and Qwen3.8-27B ran on earlier versions; their code is gone, and their records are in
  [results/archive/](../results/archive/README.md).
- **The weight types it reads** are those of these files (`engine/src/gguf.rs`, `engine/src/kquants.rs`): F32, F16,
  BF16, Q4_0, Q5_1, Q8_0, IQ4_NL, IQ4_XS, Q4_K, Q5_K and Q6_K, and under 4 bits Q2_0, Q2_K, Q3_K and the IQ packings
  from IQ1_S to IQ3_S ([quants.md](quants.md)). A file of another quantization is refused at the load, with its first
  such tensor and type named; UD-Q8_K_XL was not tried.
- **Qwen4-35B-A3B's answers were measured as distances, not as tasks.** Every file was held to the lab's 32-bit
  reference and measured against the model's 8-bit file on two kept replies; no task was answered with any of its
  files. Its drafting head of 2026-12-07 was not held to the lab's, and the never-waiting word (`qwen4-35b`) has no
  distance from exact measured (`results/qwen4-35b.md` and `results/quants.md`, "Not checked").
- **Past a context of 131,072 Qwen4-35B-A3B's output moves a little.** It takes a context of 262,144 only with the
  attention's keys and values in 16 bits (`KEYHOLE_KV16`, which the app and the launchers set there), because in 32
  bits they would take 10.7 GB of VRAM. At 120,000 positions the same most likely token as with 32-bit keys came at
  237 of 249 positions (95.2%), KL 8.31e-3, the only length the two were compared at (`results/qwen4-35b.md`, "16-bit
  keys and values at 120,000 positions"). Keeping the old positions' keys in RAM (`KEYHOLE_KVRAM`) moves no bit.
- **A reply's last bits depend on the experts VRAM holds.** Where an expert is computed (GPU or CPU) depends on what
  VRAM holds, so two exact runs agree to the bit only with the hot set pinned, and where two experts of a layer stand
  within those last bits the other one can be picked: on a 49-token text, 1 pick of 2,352 with 36 experts fewer in
  VRAM (`results/qwen.md`, "A hot set of another size moves a pick"). A prompt's piece of 512 positions or more adds
  some sums in an order that follows what RAM holds: such a piece does not repeat to the bit, though its picks do
  (`results/qwen-read.md`, "What holds today").
- **A request sent again** keeps, on these models with recurrent layers, the context up to the latest checkpoint at or
  before where it differs: a short question asked twice is read again whole, and a long one from the last checkpoint
  before its end. A prompt that differs in its first tokens (the system prompt changed) is read from zero
  (`engine/src/qwen4.rs`, `rewind`; `results/qwen.md`, "The context goes back").
- **One LoRA adapter, merged at the load** (`KEYHOLE_LORA`, for either model, each with an adapter made for its own
  tensors): no second adapter, no switch between requests, no scale but the file's alpha / rank. It is merged into the
  tensors the GPU holds in Q8_0, F32, F16 or BF16; one the file holds in a K-quant (UD-IQ4_XS's and UD-Q5_K_M's 30
  `attn_qkv_gate`) is taken in Q8_0 to merge it into, 183 to 283 MB more of VRAM there. Refused at the load: the routed experts; the two tables the CPU reads
  from the model file (`token_embd`, `per_layer_token_embd`); Flash-Next's 4-bit file's IQ4_NL mixers (merged in Q8_0
  on the 8-bit file, or with `KEYHOLE_FIXED8`); tensors of one dimension; an adapter's norm vectors, which llama.cpp
  skips; `KEYHOLE_IQ4`'s copies. On the models a rank-1 adapter (Flash-Next, Q8_0), a rank-3 one (Qwen4-35B-A3B's
  4-bit-experts file) and one of ranks 32 to 64 for 250 tensors (UD-IQ4_XS and UD-Q5_K_M, 64 tokens written) ran; the other packings, higher ranks and an alpha other than the rank are
  tested on small adapters only, and the drafting head with an adapter not at all (`results/qwen-lora.md`;
  `results/qwen4-35b.md`, "A LoRA adapter on the 4-bit-experts file").

## The server

- **One request at a time**, one engine at a time on the PC (`engine/src/server.rs`; the lock of `chat.sh`). The others
  wait, but for what needs no model: whether the server is up and which model it serves (`engine/src/server/door.rs`). So
  a write of a reply that waits 60 s for a client that does not read ends the reply as if the client had gone: it could
  otherwise hold every other one back. A request's head must come within 10 s of its connection and its body within 60 s
  after that (`engine/src/server/http.rs`, `WRITE_WAIT` and `WAITS`).
- **No authentication on the PC itself.** It listens on 127.0.0.1 unless told, but any program on the PC can use it.
  Where other devices of the network are let in, their programs need a key, and nothing is encrypted on the way
  ([SECURITY.md](../SECURITY.md)).
- **Programs only, no web pages.** A request with an `Origin` header gets 403, and the server sends no CORS headers,
  so a client that runs inside a browser cannot use it (`results/client.md`, "A web page cannot reach the server"). It
  was not tested with a real browser.
- **What a request may make the server hold is bounded** (`engine/src/server/http.rs`, `HELD_MOST` and
  `READ_AT_ONCE`; `server/request.rs`, `most_values`; `tokenizer.rs`, `bound`). A body is 512 MB at most; the bodies held
  at once (being read, waiting in the line, with the model) 1 GiB by what their heads announce, and eight are read at
  once: a request past either gets 503 and may be sent again. A body may hold eight JSON values for each of the
  context's tokens, and never fewer than 1,048,576; a conversation may hold as much text as a prompt of the context
  could (its tokens times 128 bytes); more is refused with 400 before it is held whole or tokenized. The bounds were
  chosen to leave room for any conversation that fits the context several times over, and for a history that `--shed`
  makes shorter; no real client's requests were measured against them ([results/client.md](../results/client.md),
  "Requests the server should not hold whole").
- **At most 256 pictures in a request** where the server sees pictures (`--vision`): each new one is decoded and held
  at the size the encoder takes until the prompt's pictures are encoded, so a request with more is refused with a
  message that says so (`engine/src/server/pictures.rs`, `MOST_PICTURES`). A context of 262,144 tokens holds 255
  pictures at the cap of 1,024 tokens; smaller pictures could be more.
- **Not understood:** `n`, `stop`, `response_format`, `logprobs`, and parts of a message that are neither text nor
  pictures (`engine/src/server.rs`). A conversation that ends with an assistant's message is taken as finished, not
  continued.
- **One set of sampling values, with thinking on or off.** The model's makers recommend temperature 1.0, top-p 0.95
  and top-k 20 with thinking on, which is what the model file carries and the server uses, and temperature 0.7, top-p
  0.8, top-k 20 and a presence penalty of 1.5 with thinking off (`https://huggingface.co/Qwen/Qwen3.8-Flash-Next`,
  "Best Practices"; [prior-art.md](prior-art.md), "Sampling for code"). Where a request names none, the server draws
  with the file's values in both cases, and it has no presence penalty.
- **A call whose value quotes the template's closer** (a whole call shown in a file, a closer written twice) cannot be
  told from its end. Such a call goes out with arguments that are not JSON, so that no client runs it: Claude Code
  2.1.332 tells the model to send it again, and the chat window tells it to write the file in parts. Other clients
  were not measured (`results/client.md`, "Calls the model writes in other shapes").
- **The guard against a reply that only repeats itself sees exact repeats only** (`engine/src/server.rs`). A loop that
  changes a token on every pass, or whose passage is longer than 400 tokens, is not caught. Honest text made of one
  short cycle and nothing else is taken for a loop: 600 tokens of it in the thinking close the thinking early, and
  2,000 anywhere else end the reply with `length`. The guard was checked on token sequences and on 71,157 tokens of
  honest text, never on a real model caught in a loop; `KEYHOLE_LOOP_GUARD=0` turns it off.

## MCP servers

The chat window's model, and Claude Code through `code.sh` with `KEYHOLE_MCP`, can use the tools of the MCP servers
switched on (`docs/app.md`, "MCP servers"). Within limits:

- **Where they come from**: the app's own list and Claude Code's `~/.claude.json` (its own servers and those it keeps
  for the working folder). A folder's `.mcp.json`, and Claude Desktop's and VS Code's configurations, are not read; their
  entries can be pasted into the app's own list.
- **No sign-in.** A server on the web that asks for one (OAuth, HTTP 401) cannot be used: a key in a header can, where
  the server takes one. Its row says so.
- **Tools only.** The servers' prompts and resources are not asked for, and the client offers a server nothing of its
  own: no sampling, no roots, no questions to the person. A tool that asks a question back fails in words.
- **Pictures** reach the chat's model where it sees pictures: PNG, JPEG, GIF or BMP, four a call. Other kinds, sounds and
  resources that are not text are named and left out; in Claude Code every picture is.
- **The search across servers is plain**: it ranks by the words of the tools' names, their descriptions and their
  servers' names, with no sense of what they mean. A tool it does not find by the words the model chose is not offered.
- **A server whose start failed stays failed** until Restart, a change of its entry, or a switch off and on: it is not
  tried again at each message. A message waits 30 s at most for a server still starting; a slower one joins a later
  message.
- **A server switched on or off, or a changed list,** changes the prompt's start: the engine reads the conversation
  again whole at the next message.
- **The revision 2026-07-28** is spoken where a server answers `server/discover` with it, for tools alone: a tool's
  `input_required` with questions is not answered, and the revision's tasks are not used. An answer's stream broken
  before its end is asked for again only from a server of the revision 2025-11-25, which numbers its events.
- **In Claude Code** each server goes through its own `serve`, offered by its share of the context's room, so a search
  there is of one server, not across them; allowing `call_tool` for the session allows every tool of a large server
  behind it, since Claude Code asks by the tool it sees.
- **Keys are kept as plain text** in the app's `mcp-servers.json`, as Claude Code keeps them in `~/.claude.json`.

## What a full context costs

- **Qwen4-35B-A3B.** Its context's keys take the VRAM of experts as it fills. Past 131,072 its exact modes keep the old
  positions' keys and values in RAM, and two sessions in the app at a context of 262,144 wrote 168 to 175 tok/s on the
  4-bit-experts file and 127 to 130 on UD-Q6_K_XL from 132,000 to 255,000 tokens held, where a session on the 4-bit-experts
  file without that wrote 156.1 tok/s at 132,000 to 180,000 and 134.9 at 230,000 to 255,000
  ([results/kv-ram.md](../results/kv-ram.md), "Two sessions in the app"). A 100,000-token prompt is read at 1,857
  tok/s on UD-IQ4_XS ([benchmarks.md](benchmarks.md)). The never-waiting word keeps every position's keys in VRAM: its
  restart was not tried with the cache.
- **Qwen3.8-Flash-Next** has no such cache. In a real session at 131,072 the replies wrote 40.1 tok/s while the
  context held up to 20,500 tokens, and 24 to 29 tok/s at 115,000 to 127,000 held (`results/client.md`, S8). A reply
  after a long read starts slow: after a 16,458-token prompt its first 60 tokens were written at 20.2 tok/s (context
  32,768) and 17.1 (131,072), because the read leaves the prompt's experts in VRAM (`results/qwen-kernels.md`).
- **Reading a whole context again** goes at the speed of any prompt: Flash-Next's code prompt at 213.25 tok/s on
  release 0.1.3 ([results/now.md](../results/now.md)), 138.5 for the 18,513 tokens after a compaction in an earlier
  session (`results/client.md`).
- **Not run:** Flash-Next with its context full. The most a Flash-Next session held was 127,000 tokens, and the longest
  prompt read was 20,480 tokens of a 27,874-token prompt, read from zero in 162 s (`results/qwen.md`, "The context goes
  back"; `results/client.md`). Qwen4-35B-A3B's sessions above reached about 255,000 of 262,144.
- **Going back to a checkpoint keeps the room** the context had taken in VRAM, and the context fills it again. When a
  context starts again at position 0 (a prompt read from zero after a compaction or a clear), the experts come back
  (`engine/src/qwen4.rs`, `make_room` and `come_back`). A second conversation between two requests of the first
  overwrites the first's positions (`results/qwen.md`), unless `KEYHOLE_PARK=N` parks them in RAM (the launchers set 2 for the exact modes, since 2026-12-16;
  [results/park.md](../results/park.md): the same bits, a switch in 0.3 to 1.4 s, 50 KB of RAM a position, 30 with
  `KEYHOLE_KV16`; it parks only where 1.5 GB of RAM stays free, which on a 32 GB PC took `--ram-gb 12`; not with
  `--shed` or after a picture; with `KEYHOLE_KVRAM`, the cache's slots and the pools' blocks are parked too).

## What a compaction costs

When the context is full, Claude Code replaces the conversation with a summary and goes on. Once on Flash-Next at
65,536 that took about nine minutes: a first summary cut at its room after 147 s, a shorter try of 207 s, and the new
context of 18,513 tokens read in 134 s (`results/client.md`, "Real sessions of Claude Code on the engine", S7).
Qwen4-35B-A3B's two sessions at 262,144 compacted at about 255,000 tokens and went on, the cache of old keys going
back within its rows with 0 faults ([results/kv-ram.md](../results/kv-ram.md)); what the compactions took was not
recorded there.

## What is known to be weak

- **Flash-Next's default mode changes the output** (`qwen`, never waiting): the most likely token is exact's at 233 to
  244 of 249 positions ([modes.md](modes.md)), and 5.2% of a session's picks were stood in for without the head, 5.9
  and 6.7% with it ([results/now.md](../results/now.md)). Short replies start in the worst state: in one session,
  replies of 150 to 400 tokens had 12 to 15% of their picks stood in for (`results/client.md`).
- **`qwen-lean` is measured on one code text and one prose text**, under exact routing; with never waiting together its
  distance from exact was not measured (`results/qwen-lossy.md`, "Not done").
- **`qwen-exact` was not in the release check** (`results/qwen-check.md`). **`qwen-fixed8` is not shown to answer
  better than the default** (with thinking on it passed every check in 6 of 8 modules, as the default did:
  `results/qwen-code-by-mode.md`), **and no task was answered with `qwen-q8`**: its one session was cut off at a reset
  of the GPU's driver (`results/qwen-q8.md`; `results/client.md`, "One job on every Qwen mode").
- **The server's shed** (`--shed`) is off unless `KEYHOLE_SHED` or the app's "Stale steps leave from" names a mark: a
  step held in its short form is one the model no longer sees whole (`code.sh`, `app/settings.mjs`). In a session of
  149 requests nine sheds read 146,503 tokens again in 1,233 s, 17% of its turn; what a shortened history does to the
  model's work is not known (`results/client.md`, "Nine sheds in one session" and "Stale parts of a history leave the
  prompt").
- **Long prompts in pieces of 2,048** (`KEYHOLE_LEND=2048`) read faster, but the reply after such a read was slower
  than replies differ among themselves in six jobs of eight, so no launcher word sets it (`results/qwen-read.md`, "The
  refill that leaves RAM whole").
- **No model or mode is shown to write code better or worse than another.** No coding benchmark was run on the engine.
  Twelve modules a mode of Flash-Next, written to a spec with thinking off: exact passed every check in 3 of 12, the
  default in 3, `qwen-lean` in 4; twelve modules tell two modes apart only by a gap like 0 against 5
  (`results/qwen-code-by-mode.md`). Against Qwen3.8-27B, a dense sibling the engine no longer runs, both solved every
  small task put to both (`results/qwen-quality.md`).
- **Pictures**: PNG and JPEG were tested (the decoder also takes GIF, BMP and TIFF), at most 1,024 tokens each; each
  screenshot stays in the context until a compaction (14 screenshots were 11% of a 127,000-token context). Not tested:
  video, a photograph, a scanned PDF or one of many pages (`results/client.md`, "A picture reaches the model"). A
  message with two text parts and a picture differs from llama.cpp's rendering by one newline
  (`docs/qwen4-vision.md`, section 13).
- **Web search** is DuckDuckGo's HTML page, which may refuse automated requests; a fetched page is untrusted text
  (`results/client.md`, "Web search and fetch"; [SECURITY.md](../SECURITY.md)).

## What the records cannot tell you

- How fast it runs on a PC that nobody has measured; whether Windows on the RX 9070 XT gives the gates' hashes.
- How long the downloads take, and a first build while Cargo still fetches its crates (`docs/setup.md`, "Not
  recorded").
- Power, heat and noise under load.
- How it holds up over many hours: the longest sessions in the records are 262 requests on Qwen4-35B-A3B
  (`results/qwen4-35b.md`, "What a long context costs a token") and a turn of 149 requests in 7,148 s on Flash-Next
  (`results/client.md`, "Nine sheds in one session").
- A score on a public coding benchmark, on this engine.
- How the warm-up file was first recorded: the repository carries it because no recorded command can make the first
  one (`docs/setup.md`, "Not recorded"). Which revision of `engine/src/tiers.rs` gave the code prompt's first 4,200
  bytes is not recorded either (`results/qwen.md`, "Prompts in batches").
- **The model gates cannot be rerun from a fresh clone alone.** The unit tests, the tokenizer, the chat format and the
  speeds of record run from git with the model downloaded ([benchmarks.md](benchmarks.md), "How to repeat one"). The
  gates' check files are not tracked: the lab's 32-bit reference writes them again from the model, in pieces that
  resume, and how long that takes for 46 tokens is not recorded ([CONTRIBUTING.md](../CONTRIBUTING.md)).
- **The gates' hashes are the reference PC's.** The second PC had no gate's check files, so it is not known whether
  another GPU gives the same hashes. The proof of exactness is the agreement with the 32-bit reference (every pick the
  same, a KL of about 1e-9), which a hash only pins on one PC.
- **Why the same prompt was read at different speeds.** Flash-Next's 1,354-token code prompt was read at 148 to 155
  tok/s in one record (`results/qwen.md`, "A long prompt"), at 110.0 and 109.4 in a later one
  (`results/qwen-read.md`, "1. The split of a piece of 1,024"), at 145.34 with the file written anew and at 190.36 to
  213.25 on the releases' engines ([results/now.md](../results/now.md)); the file's age on the drive explains part of
  it ("A model's file can slow as it ages", above), and the records do not settle the rest.
