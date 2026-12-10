# Limits

What is not built, what was never tested, and what is known to be weak. Where the records have a
number, it is here with its record; where they have none, this page says so rather than guess.

## One PC

- **Everything was measured on one PC** ([benchmarks.md](benchmarks.md)): one Radeon RX 7900 GRE,
  one driver (Adrenalin 26.11.2), one NVMe drive, 32 GB of RAM. One other PC has run the engine
  since: an RX 9070 XT (RDNA4, drivers 32.0.31044.16 and 32.0.32029.2010) with a Ryzen 9 5900X (no AVX-512) and DDR4,
  where five GPU tests failed (four on the later driver) until kernels' loops over function arrays were written out
  ([results/rx9070xt.md](../results/rx9070xt.md)); no gate's check files were on it, and no other
  GPU, driver, drive or RAM size has been tried. [setup.md](setup.md) has not been followed on a
  fresh PC (`docs/setup.md`, "Not recorded").
- **The speeds depend on that PC's parts.** The drive sets a prompt's floor and exact mode's wait;
  the RAM's rate to the CPU ([benchmarks.md](benchmarks.md), "The reference PC") sets the CPU's experts; VRAM sets how many experts are fast. A slower drive,
  less RAM or a card with less VRAM was not measured. With 64 GB of RAM, nearly every expert a text
  uses would be held: an argument in `results/qwen.md`, "Exact mode's SSD part", not a measurement.
- **A model's file can slow as it ages on the drive.** On the project's drive, files a few days old
  read at half the drive's rate (2.6 to 3.5 GB/s where a fresh copy of the same bytes read at 5 to
  6.6), and the engine was as much slower: a prompt read at 85 to 93 tok/s where the copy gave 137
  to 147 (`results/qwen-read.md`, "The file written anew" and "The other large files"). Why is not
  known, nor whether other drives do it. Each load says the rate it got; under 4 GB/s, `bash
  refresh.sh WORD` writes the word's files anew in order, with the same bytes (`docs/setup.md`,
  step 4), and the app's look at this PC says so.
- **One CPU without AVX-512 was tried.** The CPU's kernels pick AVX-512 where the processor has it, else AVX2
  with FMA and F16C (the same bits), else plain code, far slower. The AVX2 path was run on the reference PC
  only forced on a processor that has AVX-512, where it wrote 3 to 5% slower (`results/avx2.md`; `KEYHOLE_SIMD`,
  [setup.md](setup.md)). On a Ryzen 9 5900X its UD-IQ4_XS kernel took about 46 to 49 us an expert, near that PC's RAM rate,
  and the unit tests passed but the three K-quant tests whose harness asserted AVX-512
  ([results/rx9070xt.md](../results/rx9070xt.md)); that harness now checks the AVX2 path alone on such a CPU,
  not run on one since. It was not compared with AVX-512 on one PC.
- **The PC must be quiet.** Another program drawing on the GPU made the GPU's part about 20% slower
  (one evening, a browser was enough), and the VRAM the driver gives moved from 15.46 GB on one load
  to 15.86 on another (`docs/setup.md`, "What can go wrong").
- **Another program's GPU memory stalls the engine.** The engine sizes VRAM once, at the load, and
  gives none back while it runs. Beside an engine that left 0.5 GB free, another program could take
  1.07 GB before Windows began to move the engine's memory, and from then on each token waited 0.6
  to 2.0 s, until the memory was given back. The launch scripts and the app leave 0.6 GB
  (`KEYHOLE_SPARE_GB`), which stays free while the engine runs; a browser's first seconds with a video page took
  1.2 GB, which the app's "Room left on the GPU for other programs" can keep. Once, in a real
  session, Windows logged a timeout of the GPU's engine a moment after a browser was opened beside
  an idle engine; that is not explained (`results/qwen-vram.md`).
- **End an engine through its script.** Ended in the middle of its GPU work (by bash's `kill`, for
  one), a writing engine made Windows reset the GPU's engine 2 times in 4. The scripts and the
  app ask it to stop first (`KEYHOLE_STOP`), and then it did so 0 times in 10; Ctrl+C in a terminal
  asks the same way, but was not measured (`results/qwen-vram.md`, "How an engine ends").
- **Locking 24 GB of RAM can fail** right after another engine or a large program ended: 2 of 6
  loads in the release check, 3 of 36 earlier session logs. The engine then takes less RAM, and a
  session with RAM not locked at all wrote its first reply at 26.3 tok/s where the records have 30.8
  (`results/qwen-check.md`; `docs/setup.md`).

## Windows

- **Windows only.** The store reads the model file unbuffered and locks RAM with `VirtualLock`
  (`results/archive/engine.md`, "Limits of this version"); pictures are decoded by Windows' own decoder
  (`engine/src/qwen4_vision.rs`). The launchers are bash scripts for Git for Windows and PowerShell
  7. Linux and macOS were never tried.
- **Vulkan on one AMD card.** The hand-off between the GPU and the CPU uses Vulkan events that the CPU
  sets while the GPU waits inside work already submitted: tested on this card and driver only
  (`results/archive/engine.md`). No NVIDIA or Intel card was tried.

## Two models of one architecture

- **The engine runs Qwen3.8-Flash-Next and Qwen4-35B-A3B** (with its uncensored copy), which share one
  architecture and one forward pass (`engine/src/qwen4.rs`). Another model, even another mixture of experts,
  needs its own. gpt-oss-20b and gpt-oss-120b, Ornith-1.5 and Qwen3.8-27B ran on earlier versions; their code and
  words are gone, and their records are in [results/archive/](../results/archive/README.md).
- **Qwen4-35B-A3B's answers were measured as distances, not as tasks.** Every file was held to the lab's 32-bit
  reference and measured against the model's 8-bit file on two kept replies; no task was answered with the
  unsloth files, and none was run in a session (`results/quants.md`, "Not checked"). The drafting head
  was not checked against the lab's on those files, and the never-waiting word (`qwen4-35b`) has no distance from
  exact measured (`results/qwen4-35b.md`, "Not checked").
- **A context past 131,072 moves the output.** The 35B's modes take 262,144 only with the attention's keys and
  values in 16 bits (`KEYHOLE_KV16`, which the app and the launchers set there), because in 32 bits they would
  take 10.7 GB of VRAM. At 120,000 positions the same most likely token as with 32-bit keys came at 237 of 249
  positions (95.2%), KL 8.3e-3 (`results/qwen4-35b.md`, "16-bit keys and values at 120,000 positions"). In one
  session of 262 requests at 262,144, prompts of up to 253,611 tokens, the 4-bit-experts word wrote 119.43
  tok/s and 108.6 for the 42 requests of 200,000 tokens or more, as the keys take the room of experts in VRAM
  (`results/qwen4-35b.md`, "What a long context costs a token"). The 16-bit keys were compared with 32-bit ones at 120,000 positions only.
- **A request sent again** keeps, on a model with recurrent layers (both), the context up to the latest
  checkpoint at or before where it differs from it, not all of it but its last token: a short question asked twice
  is read again whole, and a long one from the last checkpoint before its end (`engine/src/qwen4.rs`, `rewind`;
  `results/qwen.md`, "The context goes back").
- **The file formats** the engine reads are those of these files: experts in IQ4_NL or Q8_0 (the two models'
  4-bit and 8-bit files), or in IQ4_XS, Q4_K, Q5_K and Q6_K (unsloth's UD files of Qwen4-35B-A3B,
  [quants.md](quants.md)); fixed weights in Q8_0, Q4_0, Q5_K, Q6_K, BF16, F16 and F32, and the embedding and
  n-gram tables in those and in IQ4_NL and Q5_1 (`engine/src/gguf.rs`, `engine/src/kquants.rs`). A file of
  the same model in another quantization would not load; UD-Q8_K_XL was not tried (`results/quants.md`, "Not
  checked").
- **One LoRA adapter, merged at the load** (`KEYHOLE_LORA`, for Qwen3.8-Flash-Next or for Qwen4-35B-A3B, each
  with an adapter made for its own tensors): no second adapter, no switch between requests, no scale but the
  file's alpha / rank. It is merged into the tensors the GPU holds in Q8_0, F32, F16 or BF16, each put back into
  its own packing. Refused at the load: the routed experts; the two tables the CPU reads from the model file
  (`token_embd`, `per_layer_token_embd`); Flash-Next's 4-bit file's IQ4_NL mixers (in Q8_0 on the 8-bit file, or
  with `KEYHOLE_FIXED8`, they are merged); tensors of one dimension; an adapter's norm vectors, which llama.cpp
  skips; `KEYHOLE_IQ4`'s copies. On Flash-Next only the Q8_0 merge ran on the model, with one adapter of rank 1; on
  Qwen4-35B-A3B's 4-bit-experts file one of rank 3; the other packings, higher ranks and an alpha other than the
  rank are tested on small adapters only, and the drafting head with an adapter not at all
  (`results/qwen-lora.md`; `results/qwen4-35b.md`, "A LoRA adapter on the 4-bit-experts file").

## The server

- **One request at a time**, one engine at a time on the PC (`engine/src/server.rs`; the lock of
  `chat.sh`).
- **No authentication.** It listens on 127.0.0.1 only, but any program on the PC can use it
  ([SECURITY.md](../SECURITY.md)).
- **Programs only, no web pages.** A request with an `Origin` header gets 403, and the server sends
  no CORS headers, so a client that runs inside a browser cannot use it (`results/client.md`, "A web
  page cannot reach the server"). It was not tested with a real browser.
- **Not understood:** `n`, `stop`, `response_format`, `logprobs`, and parts of a message that are
  neither text nor pictures (`engine/src/server.rs`). A conversation that ends with an assistant's
  message is taken as finished, not continued.
- **One set of sampling values, with thinking on or off.** The model's makers recommend temperature
  1.0, top-p 0.95 and top-k 20 with thinking on, which is what the model file carries and the server
  uses, and temperature 0.7, top-p 0.8, top-k 20 and a presence penalty of 1.5 with thinking off
  (`https://huggingface.co/Qwen/Qwen3.8-Flash-Next`, "Best Practices"; [prior-art.md](prior-art.md),
  "Sampling for code"). Where a request names none, the server draws with the file's values in both
  cases, and it has no presence penalty. The module trials of `results/qwen-code-by-mode.md` ran with
  thinking off at the file's values (one arm at temperature 0.6).
- **A call whose value quotes the template's closer** (a whole call shown in a file, a closer written
  twice) cannot be told from its end. Such a call goes out with arguments that are not JSON, so that
  no client runs it: Claude Code 2.1.332 tells the model to send it again, and the chat window tells
  it to write the file in parts. Other clients were not measured (`results/client.md`, "Calls the
  model writes in other shapes").
- **The guard against a reply that only repeats itself sees exact repeats only**
  (`engine/src/server.rs`). A loop that changes a token on every pass (a counter, a number that
  grows) is not caught, nor is one whose passage is longer than 400 tokens: such a reply runs to the
  thinking's cap and to its limit as before. Honest text made of one short cycle and nothing else is
  taken for a loop: 600 tokens of it in Qwen's thinking (an empty grid written out) close the
  thinking early, and 2,000 anywhere else (an array of hundreds of zeros written out, a file of one
  line written many times) end the reply with `length`. A call ended so is cut where it stands, even
  to a tool that takes a call cut short. The guard was checked on token sequences and on 71,157
  tokens of honest text, never on a real model caught in a loop; `KEYHOLE_LOOP_GUARD=0` turns it off.

## An MCP server

The chat window's model, and Claude Code through `code.sh` with `KEYHOLE_MCP`, can use the tools of
one MCP server of Claude Code's configuration (`docs/app.md`, "An MCP server"). Within limits:

- **One server at a time**, chosen by its name in `~/.claude.json` (its top-level `mcpServers`; a
  project's own servers there are not offered), and used as its entry is written: nothing in it
  such as `${VAR}` is expanded.
- **stdio only.** A server of type `http` or `sse` cannot be chosen: the setting says so.
- **Tools only.** The server's prompts and resources are not asked for, and the client offers it
  nothing of its own: no sampling, no roots, no questions to the person. A list of tools that the
  server changes later is taken only when the server is started again.
- **Text results only.** Of a call's result the model gets its text, the first 16,000 characters;
  a picture, a sound or a resource in it is named and left out. A call has 600 s.
- **The search of a large server is plain**: it ranks by the words of the tools' names and
  descriptions, with no sense of what they mean. A tool it does not find by the words the model
  chose is not offered.
- In Claude Code, allowing `call_tool` for the session allows every tool of a large server behind
  it, since Claude Code asks by the tool it sees.

## What a full context costs

- **Speed.** In a real session at 131,072, the replies wrote 40.1 tok/s while the context held up to
  20,500 tokens, and 24 to 29 tok/s at 115,000 to 127,000 tokens held (`results/client.md`). A
  stand-in for a full context (a load that takes the whole context's room at once, then a short
  reply) writes 21% slower at 131,072 than at the default context, and 2 to 11% at the sizes between
  (`results/client.md`, "A choice of context"); it leaves out what the attention adds as positions
  are held, 2.0 ms a token at 131,000 ([modes.md](modes.md)).
- **A reply after a long read starts slow**: after a 16,458-token prompt, its first 60 tokens were
  written at 20.2 tok/s (context 32,768) and 17.1 (131,072), because the read leaves the prompt's
  experts in VRAM (`results/qwen-kernels.md`). Built and not yet measured: after a read of
  4,096 positions or more (`--post-read N`, 0 for the way before) the read's uses are faded for
  the steps' moves and the reply's first 256 positions move up to the moves' room each where
  moves arrive late (`engine/src/qwen4.rs`, "The hand-off from a long read").
- **Reading a whole context again** goes at the speed of any prompt: 109 to 155 tok/s in the records
  of that time (170 to 176 on the code prompt now, [results/now.md](../results/now.md)), 138.5 for the 18,513 tokens after a compaction (`results/qwen-read.md`;
  `results/client.md`); none of 131,072 tokens was read. A prompt that differs from the context in
  its first tokens (the system prompt changed) cannot use a checkpoint and is read from zero
  (`results/qwen.md`, "The context goes back").
- **Not run:** a real context filled to its end. The full context was checked with each position
  counted 1,000 times for the room it takes. The longest prompt read in a session was 20,480 tokens
  of a 27,874-token prompt, read from zero in 162 s before the session was closed; the most a session
  held was 127,000 tokens (`results/qwen.md`, "The context goes back"; `results/client.md`).
- **Going back to a checkpoint keeps the room** the context had taken in VRAM, and the context fills
  it again. When a context starts again at position 0 (a prompt read from zero after a compaction or
  a clear), the experts come back (`engine/src/qwen4.rs`, `make_room` and `come_back`). A second
  conversation between two requests of the first overwrites the first's positions
  (`results/qwen.md`).

## What a compaction costs

When the context is full, Claude Code replaces the conversation with a summary and goes on. Once,
at 65,536, that took about nine minutes: a first summary cut at its room after 147 s, a shorter try
of 207 s, and the new context of 18,513 tokens read in 134 s. In that session 18 requests asked for
more room than was left and were sent again smaller (`results/client.md`, "Real sessions of Claude Code
on the engine", S7). A compaction at 131,072 has not been seen: the one session that reached it ended as the
compaction began.

## What is known to be weak

- **Never waiting changes the output** (`qwen`): the most likely token is exact's at 233 to 244 of
  249 positions, and 6 to 10% of a reply's picks are stood in for in a session. Short replies start in
  the worst state: in one session, replies of 150 to 400 tokens had 12 to 15% of their picks stood
  in for (`results/client.md`).
- **`qwen-lean` is measured on one code text and one prose text**, under exact routing; with never
  waiting together its distance from exact was not measured (`results/qwen-lossy.md`, "Not done").
- **Exact is exact in its picks but at a near tie, and not always in its last bits.** Where an
  expert is computed (GPU or CPU) depends on what VRAM holds, so two exact runs agree to the bit
  only with the hot set pinned, and where two experts of a layer stand within those last bits the
  other one can be picked: on a 49-token text, 1 pick of 2,352 with 36 experts fewer in VRAM
  (`results/qwen.md`, "A hot set of another size moves a pick");
  and in a prompt piece of 512 positions or more, the RAM experts that 32 or more positions picked go
  through a scratch on the GPU and add their sums in an order that follows what RAM holds: such a
  piece does not repeat to the bit, though its picks do (`results/qwen.md`, "A long prompt" and "The
  context goes back").
- **`qwen-exact` was not in the release check** (`results/qwen-check.md`). Its drafting head, drawn
  as the server draws, was measured in one run of each pair: 3 to 10% faster on two replies and 6% in
  a scripted session, where at temperature 0 the session was 22% faster ([qwen4-mtp.md](qwen4-mtp.md),
  section 14).
- **`qwen-fixed8` is not shown to answer better than the default, and `qwen-q8` is measured as
  distances and speeds only.** With thinking on `qwen-fixed8` passed every check in 6 of 8 modules, as
  the default did on those eight (`results/qwen-code-by-mode.md`), and it ran two sessions in the app
  at the default's speed (`results/client.md`, "Three more sessions in the app, and the first shed in
  one"). No task was answered with `qwen-q8`: its one session was cut off at a reset of the GPU's
  driver (`results/qwen-mixed.md`; `results/qwen-q8.md`; `results/client.md`, "One job on every Qwen
  mode").
- **The server's shed** (`--shed`, for Qwen3.8-Flash-Next and Qwen4-35B-A3B) is off unless `KEYHOLE_SHED` or the
  app's "Stale steps leave from" names a mark: a step held in its short form is a step the model no longer sees
  whole, and the default was turned off on 2026-12-05 (`code.sh`, `app/settings.mjs`). It has run in
  scripted checks and in two real sessions: in one a prompt of 51,295 tokens was shed to 14,984 in
  124 s and the session went on for five requests; in a session of 149 requests nine sheds read
  146,503 tokens again in 1,233 s, 17% of its turn, 76% of that the four steps each shed left whole
  (`results/client.md`, "Three more sessions in the app, and the first shed in one" and "Nine sheds
  in one session"). The steps left whole are now bounded by what they hold beyond their short form
  (4,096 tokens), which by that session's arithmetic reads 78,023 tokens again for 142,721; no real
  session has run with the bound yet. What a shortened history does to the model's work is not known
  (`results/client.md`, "Stale parts of a history leave the prompt").
- **Long prompts in pieces of 2,048** (`KEYHOLE_LEND=2048`) read faster, but the reply after such a
  read was slower than replies differ among themselves in six jobs of eight, so no launcher word sets
  it (`results/qwen-read.md`, "The refill that leaves RAM whole").
- **Flash-Next is not shown to answer better than a smaller model.** The one comparison, with Qwen3.8-27B, a dense
  sibling that fits in VRAM and that the engine no longer runs, found no wrong answer from the 27B in 44
  arithmetic and string tasks (it only ran long), and both solved all of the small tasks put to both; the tasks
  that would separate them (knowledge, long chains of state) were not built (`results/qwen-quality.md`).
- **No mode is shown to write code as well as exact, or worse.** No coding benchmark was run on the
  engine. One small comparison was: twelve modules a mode, written to a spec with thinking off and
  run against the spec's checks. Exact passed every check in 3 of 12, the default in 3,
  `qwen-lean` in 4; twelve modules tell two modes apart only by a gap like 0 against 5. A sign
  against `qwen-lean` in the first six did not come again in the next six, and nothing in it holds
  more than 9,300 tokens of context (`results/qwen-code-by-mode.md`).
- **Pictures**: PNG and JPEG were tested (the decoder also takes GIF, BMP and TIFF), at most 1,024
  tokens each; each screenshot stays in the context until
  a compaction (14 screenshots were 11% of a 127,000-token context). Not tested: video, a photograph,
  a scanned PDF or one of many pages (`results/client.md`, "A picture reaches the model").
- **A message with two text parts and a picture** is rendered as the model's template writes it, the
  parts one after the other; llama.cpp's server puts a newline between them there (and only there), so
  such a prompt differs from llama.cpp's by that newline (`docs/qwen4-vision.md`, section 13).
- **Web search** is DuckDuckGo's HTML page, which may refuse automated requests; a fetched page is
  untrusted text (`results/client.md`, "Web search and fetch"; [SECURITY.md](../SECURITY.md)).

## What the records cannot tell you

These are questions a reader will ask that no record answers:

- How fast it runs on any other PC, or on Linux.
- How long the 102 GB download takes, and a first build while Cargo still fetches its crates
  (`docs/setup.md`, "Not recorded").
- What Claude Code asks the first time it runs on a new PC, started as `code.sh` starts it.
- Power, heat and noise under load.
- How it holds up over many hours: the longest sessions in the records are 110 requests in 56
  minutes and 57 requests in 50.
- A score on a public coding benchmark, on this engine.
- How the warm-up file was first recorded: the repository carries the file because no recorded
  command can make the first one (`docs/setup.md`, "Not recorded", item 1).
- **The model gates cannot be rerun from a fresh clone alone.** The speed of record, the unit tests,
  the tokenizer and the chat format run from git with the model downloaded: the prompts and the
  warm-up files are tracked fixtures ([benchmarks.md](benchmarks.md), "How to repeat one"). The
  gates' check files are not: the gate's file, 90,955,088 bytes on the reference PC
  (`results/models.md`), is written again by the lab's 32-bit reference from the model, in pieces
  that resume, and how long that takes for its 46 tokens is not recorded
  ([CONTRIBUTING.md](../CONTRIBUTING.md)). Which revision of `engine/src/tiers.rs` gave the code
  prompt's first 4,200 bytes is not recorded (`results/qwen.md`, "Prompts in batches").
- **The gates' hashes are the reference PC's.** The one other GPU tried had no gate's check files,
  so it is not known whether another gives the same hashes. The engine's own proof of exactness is its agreement with
  the 32-bit reference (every pick the same, a KL of about 1e-9), which a hash only pins on one PC.
- **Why the same prompt was read at different speeds.** The 1,354-token code prompt was read at 148 to 155
  tok/s in one record (`results/qwen.md`, "A long prompt"), at 109 to 112 tok/s in later ones
  (`results/qwen-read.md`; `results/qwen-kernels.md`, the third pass) and at 170 to 176 on 2026-11-30
  ([results/now.md](../results/now.md)); the records do not explain the differences.
