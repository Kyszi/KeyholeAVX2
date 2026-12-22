# Contributing

Thank you for looking. Keyhole has three rules, and the rest of this page is how to keep them.

1. **Every claim has a number and the command that produced it.** A change that makes something
   faster, closer or smaller says by how much, on what, measured how. A negative result with its
   numbers is as welcome as a gain: `docs/negative-results.md` is part of the project.
2. **Exact mode's bits do not move.** The gates below must print what they print today. A change
   that moves the output's bits on purpose (a lossy mode, a new kernel order) stays behind a switch
   that is off unless a flag or the environment sets it, as `--no-wait`, `KEYHOLE_IQ4` and
   `KEYHOLE_KV16` are.
3. **Check what exists before calling anything new.** `docs/prior-art.md` records, idea by idea, who
   had it first. Add to it what you read, with where you read it.

## Build and test

On a PC set up as in [docs/setup.md](docs/setup.md):

```
cargo build --release --manifest-path engine/Cargo.toml       # 30 to 60 s on the reference PC once the crates are there
cargo test --release --manifest-path engine/Cargo.toml        # about 10 s there; runs the GPU's kernels too
```

(The times are `docs/setup.md`'s, step 5.) The tests also check the GPU and its driver. Every
`test result:` line must say `0 failed`. The lab is Python 3.12 with torch and numpy
(`docs/setup.md`, step 3); run its scripts with `python -I`.

Every push and pull request is built on GitHub's machines, on Windows and on Linux
(`.github/workflows/build.yml`): the engine and its tests that need no GPU, the app's window, the
app's checks (`app/tests/`: first those that need no browser, then those that drive the page in the
Chrome or Edge those machines have; each runs to its end, and the step names those that failed), and
the documents' links. Before you send a change to the app, run the checks of what it touches:
`node app/tests/NAME.mjs`; [docs/app.md](docs/app.md), "Checking it", says what each covers.

Only one engine fits in the PC's memory, and a build or a run beside a measurement makes the
measurement wrong: run one thing at a time. `bash rig.sh WHO SECONDS COMMAND ...` queues jobs so
that they do: it waits up to 4 minutes for its turn, runs the command for at most SECONDS (180 at
most), and WHO is any name of yours, which keeps your place in the queue.

## The gates

`results/README.md` says how to read the records: the variables their commands use (`E`,
`MFLASH`, `C` below), the gates with their hashes, how far a timing can be trusted, and that
`results/cache/` is not shipped. In short: `E` is `engine/target/release/keyhole-engine.exe`,
`MFLASH` the model's first file, `F` `engine/fixtures`, `C` `results/cache`, and `HEAD` the drafting
head's file (`models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf`).

**What runs from a fresh clone, and what must be made first.** The unit tests, the tokenizer and
the chat format run from git alone, with the model downloaded; so do the gates' warm-up
(`$F/qwen-warm-wiki-300.bin`), the code prompt of the speed of record (`$F/qwen-code-prompt.bin`) and
the gates' two small prompts (`$F/qwen-ref-prose-tokens.*`, 46 tokens; `$F/qwen-ref-code-tokens.*`,
55). The model gates also need the lab's check files, which are not tracked. The lab's 32-bit
reference writes them from the model:

```
python -I lab/qwen4.py run $MFLASH $F/qwen-ref-prose-tokens.json STATE SECONDS     # again until it says done
python -I lab/qwen4.py model-check STATE $C/model-check-qwen.bin                    # 90,955,088 bytes on the reference PC
python -I lab/qwen4.py run $MFLASH QA-TOKENS.json STATE-K8 SECONDS --top-k 8       # the sparse-attention gate's pass
python -I lab/qwen4.py model-check STATE-K8 $C/qwen-engine/model-check-qa-k8.bin
python -I lab/qwen4.py expert-check $MFLASH $C/expert-check-qwen.bin               # one expert's input and output
```

A pass reads tens of GB and goes in pieces that resume (`lab/qwen4.py`); the 2,150-token pass of
record took seven jobs and 8 GB of state (`results/qwen.md`, "The indexer"); how long the 46-token
pass takes is not recorded. The check file's size is in `results/models.md`. The 49 tokens of the
sparse-attention gate's question and answer (`QA-TOKENS.json`) are not tracked.

**The hashes are the reference PC's, and its driver's.** The proof of exactness is the agreement with
the reference: every pick the same and the KL about 1e-9. The hash pins one PC's own runs to each
other: a batch against a step, a change against the build before it. A driver compiles the kernels
its own way, and may round the last bits its own way: when the reference PC's went from AMD's
32.0.32029.2010 to 32.0.32031.5009 on 2026-12-17, the hashes of Flash-Next's file and of
Qwen4-35B-A3B's 8-bit file moved, for release 0.1.16's engine as for a newer one, and those of
unsloth's six files did not. Every pick and KL stayed, and a batch still gives a step's bits. The table has the newer
driver's hashes; the older one's, which the records name, stand after them as "was". So before a
hash that differs is taken for a fault, run the build before the change on the same PC. A tune of the card
([docs/setup.md](docs/setup.md#tune-for-this-card)) changes only shapes that give the same bits, so the gates print the
same with it; `KEYHOLE_TUNED=0` leaves it out. On an RX 9070 XT
under Linux a step and a batch of 9 or more gave two hashes ([results/linux.md](results/linux.md)). The CPU's AVX2 kernels give the AVX-512 kernels' bits:
with `KEYHOLE_SIMD=avx2` on the reference PC, the gates of Flash-Next (46 tokens, the budget of 8,
going back with the head) and of Qwen4-35B-A3B's 4-bit experts printed the hashes they print without
it ([results/avx2.md](results/avx2.md)).

| Gate | Command | Must print |
|---|---|---|
| Unit tests | `cargo test --release --manifest-path engine/Cargo.toml` | every line `0 failed` |
| Tokenizer | `$E tokcheck $MFLASH $F/qwen-texts.bin` | every text of the fixture (329 of 329), as llama.cpp cuts them |
| Chat format | `$E servecheck $MFLASH $F/qwen-requests.json $F/qwen-requests.bin` | 27 of 27 requests, as llama.cpp's server renders them |
| One expert | `$E check $MFLASH $C/expert-check-qwen.bin` | the largest difference from the reference at most 1e-4 of the largest output, or the command fails (7.85e-7 of record; 8.07e-7 on releases 0.1.14 and 0.1.15, with AVX-512 and AVX2 alike) |
| The whole model, 46 tokens, nothing moving | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still` | all 2,208 picks the same, KL about 1e-9, hash `16771c64595339a2` (was `f6619eb5c28cdb77`) |
| The same in short runs and as a batch | the same with `--batch 2` to `--batch 8`, and `--batch 46` | `16771c64595339a2` (was `f6619eb5c28cdb77`) |
| Experts moving | the same without `--still` | `a18b7017a82183b6` (was `17824bbef4fa73ec`); the picks and the KL as above |
| A batch's trades | `--batch 46 --trades 0`, without `--still` | `b46ac21c46049e4f` (was `af0aea7703ac6ea4`) |
| The sparse attention (a budget of 8 positions) | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/qwen-engine/model-check-qa-k8.bin --vram-gb 9 --top-k 8 --still`, and with `--batch 49` | all 2,352 picks, `9018b3c0d1e85688` (was `0887f49479e0968f`) |
| Going back to a checkpoint | `$E back $MFLASH $F/qwen-warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40` | `the same bits at 9 of 9 rows`, `bed271fa4548b25b` (was `2ccb92608d152a86`); at `--vram-gb 5`, with and without `--head $HEAD`: `fe964cc49b300f4f` (was `44fb1d4e934ae8fc`) |
| Qwen4-35B-A3B, 46 tokens | `$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose.bin --vram-gb 9 --still`, and with `--batch 46` (`MQ4`, `C4`: `results/README.md`) | all 1,840 picks the same, KL about 1e-9, `e93550f604997915` (was `c01cb1a95f03ab1d`) |
| unsloth's files of Qwen4-35B-A3B | `$E verify $MU4 $C4/warm-wiki-300.bin $CQ/q4km/model-check-prose.bin --vram-gb 9 --still`, and with `--batch 46`; the same for `$MU5` (`q5km`), `$MUX` (`iq4xs`) and the XL files (`q4kxl`, `q5kxl`, `q6kxl`) | all 1,840 picks the same, KL about 1e-9, `60a33d67c58763ac`, `bca5f6ec7b18dfa3`, `ccedd55e2892fec9`, `381635b3faf68f69`, `5cf04e8ebdc5db2d`, `0327825f23a1ce3d` |
| The files with packings under 4 bits | the same command with `$R/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` and `$CQ/Q3_K/model-check-prose.bin` (`R`, and the other ten: `results/quants.md`, "The files with packings under 4 bits"), and with `--batch 46` | all 1,840 picks the same, KL about 1e-9, each file its hash of that section's table: UD-Q3_K_XL `daf2f2585054ae49`, GSQ-RCO Q3_K `4adf4dfd6a50d748` (was `5173a54e56540389`, its fixed weights in Q8_0) |
| The lab's reference | `python -I lab/qwen4.py selfcheck` | its self-check passes |
| Kernel rewrites | `engine/target/release/kbench.exe rewrites` | ends with "the same bits" |
| The tools for Claude Code | `node app/tests/claude-tools.mjs` | `ok` |

(The hashes and counts are those of `results/qwen.md`, `results/qwen-kernels.md` and
`results/qwen-served.md`, where the gates were last run together.)

**Why the bits hold.** Every product's multiply-add in the kernels is one explicit `fma` in a fixed
order, so a batch of positions gives each the bits of a single step (`engine/src/qwen4.rs`,
"Traps"). The exception is a prompt piece of 512 positions or more whose RAM experts go through the
GPU's scratch: its sums follow what RAM holds, and its gate is the picks and the KL, not the hash. Such a
piece's delta rule also goes by chunks (`KEYHOLE_DELTA_CHUNK_FROM=9` puts the 46-token gates on them),
and its fixed products take kernels of their own, on the card's matrix units or off them in f32, with bits
of their own (`KEYHOLE_MMA_FROM=16` with `--long 1` puts the gates on them; `results/README.md` has the hashes).
A new kernel that should agree with another needs the same. A hash pins only when the hot set is pinned
(`--vram-gb`) and there is room for it; the engine says when a pin does not hold.
`KEYHOLE_TIMES=1` prints where a token's time went, and `KEYHOLE_TRACE=FILE` every layer's hashes:
`cmp` two such files to find the first layer where two runs part.

**A mode that changes the output** is checked by its distance from exact on the same 250 tokens: an
exact run keeps its tokens (`run --save KEPT.bin`), the mode follows them (`run --follow KEPT.bin`),
and the engine prints the share of positions with exact's most likely token and the mean KL. A
change to such a mode may move its output only if that distance is no worse. Judge on 250 tokens or
more: short prompts flatter every lossy variant by a factor of 40 to 140
(`results/qwen-lossy.md`).

## Measuring speed

How far a timing can be trusted is in `results/README.md`. The two rules that matter most:

- Read the parts that repeat (the GPU's clock, the shares of picks by tier) before the tok/s, and
  take a difference under about 0.5 tok/s for none (`results/qwen.md`, "A token outside the drive",
  its part on a step's moves).
- Compare two builds back to back in one sitting, in both orders, never against a number from
  another hour or day.

And one rule for the simulator:

- A change to the tier rules (`store.rs`, `tiers.rs`, the tier logic of `model.rs`) changes
  `lab/sim.py` with it; the simulator replays recorded runs and must still say "the same at N of N
  tokens".

## Runs on other hardware

Every number in `results/` comes from a few PCs: the reference PC (`results/rig.json`), an RTX 4070
([results/rtx4070.md](results/rtx4070.md)), an RX 9070 XT
([results/rx9070xt-host.md](results/rx9070xt-host.md)) and an RTX 3070 Laptop GPU's kernels
([results/kernels-kq.md](results/kernels-kq.md)). What the engine does on any other card is not known
until someone runs it there, and a run of yours is a contribution in itself, with no code: above all
an NVIDIA desktop card, a card of 8, 10 or 12 GB, an Intel card, and integrated graphics that share
the processor's memory (Ryzen AI and the like), which no one has run yet.

The quickest is one click: the app's Engine page, **Measure this PC**, measures the README's own test on your
Qwen4-35B-A3B file (about a minute) and shows each number beside the reference PC's; **Share on GitHub** opens a new
issue with the report filled in, which you read and send (it holds your PC's parts and the numbers, no folder or name
of yours). From a terminal in Keyhole's folder, `node app/bench.mjs` prints the same report. Beyond that:

1. **A session in the app as you use it.** Its log is `results\cache\code.log` in Keyhole's folder,
   the earlier ones in `results\cache\logs\`: counts and seconds of each request, never what was
   said. Say the GPU with its memory, the CPU, the RAM, the model file and the context.
2. **On an NVIDIA card, the same work twice:** once as it starts, once with `KEYHOLE_KQ_SHAPE` set
   to `0` in the app's Further switches (the VRAM experts' kernels as they were before 0.1.14). The
   two logs say what the kernels' shape gives the writing on that card.
3. **If you build the engine** ("Build and test", above): `engine\target\release\kbench.exe mem`
   (the card's memory: its heaps, their budget, Resizable BAR) and `kbench.exe kqstep` (the VRAM
   experts' kernels in each shape, with the same bits or not).

Open an issue with the logs, or a pull request with a record of its own in `results/`, as
`results/rtx4070.md` is.

## Changing the documentation

A change to a Markdown file must pass `node docs/check-links.mjs`, run from anywhere in the
repository: it checks every relative link, image and `#anchor` of the tracked Markdown files as
GitHub reads them (the letter case of a path included), prints one line for each broken one and a
summary, and exits with 1 if any is broken. [docs/README.md](docs/README.md) says what each page is
for. The records of models the engine no longer runs are in `results/archive/` and `lab/archive/`:
a current page links to them only as history.

## Sending a change

- Small commits; the first line says why.
- Code comments and documents in plain, full sentences.
- The smallest change that does the job; no options nobody asked for.
- Say in the description what you ran, with its output, what you did not check, and what you tried
  that did not work.
- By contributing you agree that your contribution is licensed under the Apache License 2.0, as the
  rest of the repository is (`LICENSE`).
