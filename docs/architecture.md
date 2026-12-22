# How Keyhole computes a token

The path from a prompt to the next token, one level deep: what each part does, the sizes and times that explain it,
and the file that does it. The engine runs two models of one architecture (`qwen4exp`) on one path: Qwen4-35B-A3B,
the main one, and Qwen3.8-Flash-Next, the large one. Numbers are from the records in `results/`, named in brackets;
[results/now.md](../results/now.md) has the current ones, [benchmarks.md](benchmarks.md) the commands, and
[modes.md](modes.md) what each mode promises about its output.

## The idea in one paragraph

A token does not read the whole model: each layer picks a few of its experts, Qwen4-35B-A3B 8 of 256 in each of 40
layers, Flash-Next 10 of 512 in each of 48. So the fixed weights and the most used experts live in VRAM, where the
GPU computes them, the next ones in locked RAM, where the CPU computes them, and the rest on the drive until a token
picks them. Qwen4-35B-A3B in 4 to 6 bits fits VRAM and RAM whole, so no token reads the drive (`results/now.md`).
Flash-Next's 4-bit file is 102 GB: a token reads 4.61 GB of fixed weights and 480 experts of 2.76 MB out of 68 GB of
experts, and most experts stay on the drive (`results/qwen.md`, "What holds today").

## The models, as far as the engine needs them

| Part | Qwen4-35B-A3B | Flash-Next | Where it runs |
|---|---|---|---|
| linear-attention layers (Gated DeltaNet: a state of fixed size, no keys and values) | 30 | 36 | GPU |
| sparse-attention layers: past 2,050 positions an indexer picks the best 512 blocks of four positions | 10 | 12 | GPU |
| experts a layer, picked a token, beside one shared expert | 256, 8 | 512, 10 | GPU for those in VRAM, CPU for those in RAM |
| width | 2,048 | 2,560 | |
| four residual streams (hyper-connections), mixed into each block's input | | | GPU |
| an n-gram table, rows looked up by the last tokens | its own file, Q8_0 | the main file, Q4_0 | CPU reads 16 rows a token |
| the output matrix, 248,320 tokens | | | GPU |
| the drafting head, one more layer | its own file (block 40 of the main file is left on the drive) | its own file | GPU |

(`docs/qwen4-35b.md`, sections 2 and 3; the models are written down in [qwen4exp.md](qwen4exp.md) and
[qwen4-35b.md](qwen4-35b.md), and `engine/src/qwen4.rs` follows the first one's sections and names.) An expert is three
matrices, whose packing and sizes the store reads from the file (`engine/src/store.rs`): Qwen4-35B-A3B's 8-bit file
3,342,336 bytes in Q8_0, its 4-bit-experts file made on this PC 1.77 MB in IQ4_NL (`docs/qwen4-35b.md`, sections 2
and 9), unsloth's UD files Q4_K, Q5_K, Q6_K and IQ4_XS by layer ([quants.md](quants.md)); Flash-Next 2,764,800 bytes
in IQ4_NL (32 weights in 18 bytes), 5,222,400 in its 8-bit file (`results/qwen-q8.md`).

## Where the experts sit

| | Qwen4-35B-A3B, UD-IQ4_XS as the app starts it | Flash-Next, the 4-bit file |
|---|---|---|
| VRAM | the fixed weights, the head, 6,216 to 6,220 of the 10,240 experts | the fixed weights (4.6 GB), the head, 2,307 to 2,775 of the 24,576 experts |
| locked RAM | 16 GB: every expert VRAM does not hold | 24 GB: 8,642 experts |
| the drive | nothing a token reads | the rest, read when a token picks them |

(`results/now.md`; `results/qwen.md`, "What holds today".) Qwen4-35B-A3B's 8-bit file is started with 24 GB, and VRAM
and RAM hold nearly all of its experts (`docs/qwen4-35b.md`, section 2).

**VRAM.** At load a recorded warm-up decides which experts start in VRAM: those 1,200 tokens of a Wikipedia article
used most (`engine/fixtures/qwen-warm-wiki-1200.bin`, `qwen4-35b-warm-wiki-1200.bin`: routing only). The hot set takes
what VRAM leaves beside everything else, but for a spare: 500 MB of the engine's own, so that Windows does not move its
memory into RAM (`results/qwen-kernels.md`, "What VRAM holds, by kind"), and 0.6 GB from the launchers and the app
(`KEYHOLE_SPARE_GB`; `results/qwen-vram.md`). The load makes the memory a session takes later, so the spare stays free.
Buffers of 1 to 32 MiB get memory of exactly their size, where wgpu would round up to a power of two: 122 experts more
(`results/qwen-kernels.md`, "Exact-size memory"). Files: `engine/src/tiers.rs`, `engine/src/qwen4/open.rs`
(`open_with`), `qwen4/layout.rs`, `engine/src/gpu.rs`.

**RAM.** Locked, Windows cannot page the experts out; if it refuses the lock, the engine asks again for up to 10 s,
then takes a GB less at a time down to three quarters of what was asked, and says so (`engine/src/store.rs`, `open`;
`store/copy.rs`, `smaller`). The expert that leaves RAM is the least worthy: each use counts 1 and fades to half in 400
tokens, and the worth is (1 + count)^2 / (1 + tokens since the last use); on recorded routing it read 14% less from
the drive than "the one unused the longest" (`results/qwen-keep.md`). The CPU reads RAM at 61 to 63 GB/s, where two
channels carry 96, and why is not known (`results/now.md`). Files: `store.rs` and `store/`, `engine/src/cpu.rs`,
`engine/src/mxfp4.rs` and `engine/src/kquants.rs` (the formats on the CPU).

**The drive.** An expert neither holds is read from the model file, unbuffered, its three matrices in parallel, by 8
reader threads (`store/readers.rs`); one matrix a read is the best size (`results/qwen-read.md`, "What holds today"). A
layer that misses n experts waits 0.23 + 0.47 n ms: bytes over the drive's rate (`results/qwen.md`, "Exact mode's SSD
part"). A file that has lain on this drive for days reads at about half the rate, and written anew in order reads as
new (`results/now.md`; `refresh.sh`). An expert counts as held from the moment its read starts, never from when it
ends, so what RAM holds after the same calls is the same on every run: that is what lets two runs that never wait
write the same text.

## A written token

A written token is part of a pass: the drafting head guesses the next few tokens, and the model runs the last written
token and the drafts as one short run of up to 8 positions (`SHORT`), each position getting the bits a single step
gives it (`engine/src/qwen4/step.rs`, `step_inner`). Without the head a pass is a step of one position.

```
  GPU   [ layer up to the picks ]--picks-->[ shared + VRAM experts ]--wait--[ next layer ...
  CPU                                      [ RAM experts ][ missing experts, when they arrive ]
                                                                    \
                                                   the CPU's sum ----> into the next layer's first kernel
```

- **The GPU** runs each layer up to the experts' input h′ and the router's picks, then the shared expert and the picks
  VRAM holds (`engine/src/qwen4_kernels.rs` and `qwen4_kernels/`, in WGSL; `qwen4/encode.rs`, `encode_layer`).
- **The CPU** computes the picks RAM holds, then the ones missing from RAM as they arrive, asked for the moment the
  layer's picks are known; and reads each token's embedding row and 16 n-gram rows (`qwen4/cpu_part.rs`,
  `qwen4/rows.rs`, `engine/src/cpu.rs`).
- **The hand-off.** The picks' kernel writes h′ and the picks into RAM, the CPU writes its sum into VRAM where the card
  lets it, and the next layer's first kernel adds it (`encode.rs`, `encode_join`; `KEYHOLE_HAND=0` and `KEYHOLE_JOIN=0`
  copy instead). The GPU waits for each layer's CPU sum on a Vulkan event inside one submission: between two
  submissions this GPU spends some 49 µs whatever the CPU does (`kbench gaps`).
- **Commands made ahead.** A written run's commands are the same for every run of its length: what changes, the kernels
  read from buffers. While the CPU waits for a run's picks, a thread of its own makes the next runs' (`Qwen4::ahead`,
  `ahead_for`; `KEYHOLE_MAKER=0`), the next step's, and with the head the checking runs' of 2 and 3 positions
  (`KEYHOLE_MADE_RUNS`). Such a run goes to the GPU in one submission; a run that finds none made (the first token after a
  prompt, a longer checking run) goes in submissions of 1, 2, 4, 8 and more layers, each made while the GPU runs the one
  before (`step_inner`). The commands, and so the bits, are the same. With `KEYHOLE_RAW_RUNS=1` the engine records them
  once for each length, into a command buffer of its own that stays valid, and a run submits one small command buffer of
  wgpu's that plays it (`engine/src/reel.rs`, `qwen4/reels.rs`): 2.4 to 2.6% faster, and off, because on an RX 7900 GRE
  under Windows it had the driver reset the GPU in long chats (`results/qwen4-35b.md`, "A pass's commands recorded once
  and played again").
- **The card's cache.** While the GPU waits for a CPU sum, one kernel reads the next layer's first weights into the
  card's 64 MB cache (`qwen4/warm.rs`; `KEYHOLE_WARM`, which the launchers set by file). With `KEYHOLE_WARM=share` a run
  has it once the CPU computes a fifth of the picks; below that only a run whose commands were recorded once has it, beside
  the layer's VRAM experts and not behind them (`KEYHOLE_WARM_BESIDE=0`: none there). The large products run at the
  memory's rate: a plain read gets 565 to 568 GB/s of the rated 576, a product's floor is taken at 540
  (`results/now.md`).
- **The bits.** Every product's multiply-add is one explicit `fma` in a fixed order (`qwen4_kernels.rs`, `DOT4`), so a
  run of positions gives each position a single step's numbers, to the bit, when every expert is where it was
  (`qwen4.rs` header, "Traps"). A new kernel that must agree with another needs the same.

**Where a pass's time goes** (`KEYHOLE_TIMES=1`, `qwen4/times.rs`). Qwen4-35B-A3B on UD-IQ4_XS, the code reply: 711
passes of 16.8 ms, 4.22 tokens a pass, VRAM serving 96.5% of the picks; a pass of four positions, 14.9 ms: the layers
up to their picks 7.19, the shared and VRAM experts 4.08, drafting 1.42, the output 0.92, the wait for the CPU's sums
0.47. Flash-Next's code reply without the head, ms a token: the layers up to their picks 8.0, the shared and VRAM
experts 3.1, idle until the CPU's sums 5.9, the output 1.2; the CPU's experts 6.3, 45.7 µs an expert
(`results/now.md`).

## The drafting head and the drafts

**The head** (`--head FILE`, passed by the launchers and the app wherever its file is; `KEYHOLE_HEAD=0` leaves it out)
is one more layer, all on the GPU, that drafts the tokens it expects after the last one written. Its experts are in
VRAM: it takes the room of 847 of Flash-Next's experts ([qwen4-mtp.md](qwen4-mtp.md)), and its 4-bit copy, which
Qwen4-35B-A3B's 4-bit words use where it is made, 385 fewer than its 8-bit file (`docs/qwen4-35b.md`, section 9). A
pass drafts while the head's confidence stays at a floor, at most `--draft` drafts: 3 by default, and the words of
Qwen4-35B-A3B's files in 4 to 6 bits pass `--draft 8`, which the run of 8 positions caps at 7. The model checks every
draft. What was run past the first refused draft is taken back: the recurrent state is kept in two copies and the kept
positions walked again (`qwen4/replay.rs`), and only the positions that stay move experts. Exact, the text and every
logit are those without the head. Around it, each on unless its switch is 0 (`qwen4/draft.rs`, `step.rs`): the next
pass's first draft step runs behind a pass's output on a guess (`KEYHOLE_GUESS`) and its further steps follow on the GPU
with no word from the CPU (`KEYHOLE_CHAIN`); the head's catch-up runs behind the output (`KEYHOLE_BEHIND`).

The launchers and the app set for Qwen4-35B-A3B, some by file (`chat.sh`, `app/engine/modes.mjs`): the head's drafts
over the vocabulary's first 65,536 tokens and the special ones (`KEYHOLE_HEAD_LIST`; in the exact words of the files
in 4 to 6 bits its first 32,768 and up to 4,096 tokens the context comes to hold, below), a checking run in one piece
(`KEYHOLE_HALVES=0`), only the logits a pick needs sent into RAM (`KEYHOLE_FEW=1`, `qwen4/few.rs`), and in the exact
words, where the reply is drawn, drafts drawn from the head's distribution and kept by rejection sampling
(`KEYHOLE_REJECT=1`: the reply's distribution is the same, a seed gives another text). Where the reply is drawn a pass
keeps about 2 tokens: 142 to 174 tok/s with 1.8 to 2.2 tokens a pass on the 4-bit-experts file, where the code reply
has 4.2 (`results/now.md`). With `KEYHOLE_HEAD_SEEN=N` (the launchers set 4,096 for the exact words of the files in 4
to 6 bits; the engine alone has it off) the head's list also takes the tokens the context comes to hold, up to N of
them (`qwen4/draft.rs`, `Seen`): a reply's rarer tokens are mostly ones its context already holds, so a list of half
the rows drafts as much, 1.5% more written on the code reply and 2.4% deep in a long session
(`results/qwen4-35b.md`, "The drafting head's list with the tokens the context holds"). The head's own page is
[qwen4-mtp.md](qwen4-mtp.md).

**Drafts copied from the context** (wherever a pass writes exactly; `KEYHOLE_LOOKUP=0` none, `1` never waiting too):
the engine holds the context's tokens and where each run of 2 to 32 of them last ended; a pass looks up the longest run
its token ends, and the tokens that followed its latest earlier place are drafts too, as far as a guard that counts by
the match's length how often such copies were kept lets them go. Where the match is long the copy drafts alone. A file
written again: 240 tok/s for 125 on the 4-bit-experts file (`qwen4/lookup.rs`; `results/qwen.md`, "Drafts copied from
the context").

## How VRAM's hot set changes

What the model reads (a tool's result, a file) and what it writes use different experts: in recorded sessions the best
hot set for the read tokens served 19.8% of the written picks (`results/qwen-hot.md`, "What the kinds share").

1. **A prompt's piece trades by its own counts** once a layer's picks are known: the experts it picked most that VRAM
   lacks take the places of those it picked least (`tiers.rs`, `bulk`). Where RAM holds every expert VRAM lacks, the
   experts written tokens used keep their places and the others trade among themselves, for a lead of a 64th of the
   piece's positions (`batch.rs`, `written_keep`, `picks_lead`; `KEYHOLE_WRITTEN=rank`, `KEYHOLE_PICKS_LEAD=2`), and
   only a piece of 1,024 positions trades (`TRADES_HELD`): a read after a reply then leaves the reply's experts where
   they are (`results/qwen-read.md`, "A session's reads after its replies"). Elsewhere an expert written tokens used
   outranks every expert they did not (`standing`; `KEYHOLE_WRITTEN=0`: the picks alone), and a piece of fewer than
   256 positions (`TRADES`) trades nothing. The CPU packs each move into RAM of the copy engine's own, and the engine copies it into
   its slot beside the queue's work once a count the queue writes after each layer's experts says the slot is no
   longer read; the layer's next experts wait for those copies on the GPU (`moves.rs`, `move_up`, `Pieces`;
   `KEYHOLE_READ_MOVES_DMA=0`: wgpu's queue, in the line before the experts). On UD-Q5_K_M's 50,000 tokens at a full
   context's load a pair's layer of 39.2 ms took 37.6 (`results/qwen-read.md`, "A long piece's moves by the copy
   engine").
2. **A written token moves experts**: a pick RAM holds, used most lately, takes the place of its layer's VRAM expert
   used least lately (`tiers.rs`, `trades`; `moves.rs`, `trade`): 2 a token writing exactly, 8 never waiting (`MOVES`,
   `--moves`). The one that leaves goes back into RAM from VRAM's copy of it, not from the drive (`store/slots.rs`,
   `prefetch_from`; `KEYHOLE_BACK=0`). On Flash-Next, never waiting, 8 moves a token raised VRAM's share of a session's
   written picks from 40.1% to 49.7% (`results/qwen.md`, "What holds today").

The card's copy engine (AMD's DMA engine, a queue beside wgpu's) copies the experts that leave and come while the head
drafts (`moves.rs`, `moves_dma`; `KEYHOLE_DMA=0`: wgpu's queue). On Flash-Next the CPU packs those that come straight
into their slots through the window the card opens on its memory (Resizable BAR); Qwen4-35B-A3B's words set
`KEYHOLE_BAR=0`, since with the experts' buffers mapped, past about 2,900 of them the GPU's experts took twice as long
(`results/qwen4-35b.md`, "VRAM the CPU writes"). Where RAM holds every expert VRAM lacks (Qwen4-35B-A3B in 4 to 6
bits), **the moves arrive late**: the one that comes stays RAM's, pinned, while a thread of its own packs it and the
copy engine copies it, and it becomes VRAM's at the start of the second run after the one that moved it; a run waits
for a copy that is late, so the hot set follows from the tokens alone. A step then moves up to 8 in exact mode too
(`LATE_MOVES`; `moves.rs`, `Late`, `move_up_late`; `KEYHOLE_LATE=0`, `KEYHOLE_LATE_PROMPTS=0`), and the two layers whose
experts share a buffer of VRAM trade with each other: the one that comes takes the place of the least used of both, so a
layer does not keep for good the number of experts in VRAM that the load gave it (`moves.rs`, `Rule`;
`KEYHOLE_TRADES=own`: each layer by itself; `back`: the positions a run takes back count too, a use fades to half in 64
tokens for 32, and one that comes must lead by 4 uses for 2, a third to a half fewer moves, which pays where VRAM holds
few experts).

## Never waiting

`--no-wait 0`, the mode of Flash-Next's `qwen` (the default word) and of `qwen4-35b` on Qwen4-35B-A3B's 8-bit file:
while writing, the router picks only among experts VRAM and RAM hold, through a mask a layer that the CPU writes. A
wanted expert neither holds is stood in for by the best one held, with its own weight; only a layer's heaviest missing
pick is waited for (`qwen4.rs` header; `qwen4_kernels/router.rs`, `PICK`). Which stood-in experts are read into RAM
behind the token follows a rule on the past alone (`cpu_part.rs`, `ReadRule`, `c2count2rank5`;
`KEYHOLE_READ_RULE=off` reads each one). A prompt is always routed exactly. Qwen4-35B-A3B's files in 4 to 6 bits miss
no expert, and the app runs them exact only (`app/models/catalog.mjs`).

## A prompt: positions in pieces

A prompt is read in pieces of up to 1,024 positions (`--batch`), a piece of 1,024 that would go alone before a last piece too short to pair cut with it into two even pieces that pair (`qwen4.rs`, `pieces`; `KEYHOLE_EVEN=0`), layer by layer: the fixed weights are read once for
all positions of a piece, each expert once for all positions that picked it. Two pieces of 512 or more go through the
layers as a pair, the GPU on one piece's layer up to its picks while the CPU computes the other's experts, the drive
reading a layer's experts once for both (`qwen4/pairs.rs`; `KEYHOLE_PAIRS=0`): Flash-Next's 12,500-token read took 24
to 25% less time. A shorter piece of 32 or more goes as its two halves, one half's CPU experts under the other's layer
(`pairs.rs`, `halves`; `KEYHOLE_HALVES_FROM`), a piece that trades too where it is not long, its layer's choices
made once by the whole piece's picks (`batch.rs`, `Joint`); a long piece that trades goes alone
(`KEYHOLE_TRADING_HALVES=1`: as its halves). By length (a piece read as halves counts a half's
positions; `results/qwen-read.md`, "What holds today"):

| positions | how the experts are computed | bits |
|---|---|---|
| up to 8 | as a step (`step_inner`) | a step's |
| 9 to 31, or to 63 | VRAM's position by position | a step's |
| from there to 511 | VRAM's by expert, each expert's rows read once for its positions: all the experts' work on the K-quant files, on AMD's cards from 32 positions (24 in one of a pair's two pieces) and elsewhere from 64; gate and up from 64 on Qwen4-35B-A3B's IQ4_NL and Q8_0 files; Flash-Next by position (`batch.rs`, `by_expert`; `KEYHOLE_BY_EXPERT_FROM`) | a step's |
| 512 or more | a long piece, below | its own |

**A long piece** (`LONG`, `--long`) computes VRAM's experts by expert, and RAM's most picked too, through a scratch
buffer: those 32 positions or more picked (`--scratch-from`), as many as leave the CPU no longer than the GPU
(`batch.rs`, `scratch_choice`, `Balance`, the CPU's prices of the K-quants by an expert's bytes; `KEYHOLE_BALANCE=0`,
`KEYHOLE_BALANCE_BYTES=0`); the CPU computes the rest, and where RAM holds every
expert VRAM lacks and a pair waits for the GPU, VRAM's experts RAM holds too, where the CPU's kernels run on AVX-512 (`KEYHOLE_VRAM_CPU=0` never, `=1` on AVX2 as well); the balance's prices are the reference PC's unless `KEYHOLE_BALANCE_PRICES` gives a PC's own. Where RAM holds
three quarters of the experts or more (Qwen4-35B-A3B), the GPU takes the store's RAM as its own memory and lays the
scratch out from it, the CPU packing nothing (`qwen4/direct.rs`, `SPLIT`, `KSPLIT`, Q6_K's blocks two at a time;
`KEYHOLE_SCRATCH_RAM=0`, `KEYHOLE_SCRATCH_Q6K=0`); the driver takes that RAM, some 5 s on a thread of its own, when a
long piece first meets VRAM holding less than half of the experts (`KEYHOLE_SCRATCH_SHARE=N`: less than 1/N; a third
until 2026-12-13). On Qwen4-35B-A3B the dense products (but the output matrix) and the experts by expert run on the
card's matrix units where those are the faster, in kernels the engine writes as SPIR-V since wgpu's shader language has no
cooperative matrices (`engine/src/mma.rs`; `KEYHOLE_MMA=0`, `KEYHOLE_MMA_FROM`; on AMD's units a run's products in
`engine/src/mma/placed.rs`'s kernels, `KEYHOLE_MMA_PLACED=0`): a position's blocks are summed exactly in int32, then in one
fixed order in f32, so its bits do not depend on the piece it is in, nor on the units: NVIDIA's, whose int8 products are of
16 x 16 x 32, have kernels of the same arithmetic, taken once the load's own check has found one product of every kind the
CPU's to the bit (`engine/src/mma/check.rs`), and with them UD-IQ4_XS's experts by expert, in pieces of 1,024 positions or
more (`KEYHOLE_MMA_MANY_FROM`). On RDNA3's cards the shader is faster in f32 for every product but Q8_0's of 4,096 weights a
row and more, and for the K-quants' experts by expert (`engine/src/mma/floats.rs`, `KEYHOLE_MMA_FLOATS=0`: on the units):
a thread a row, a row's 32 sums in eight subgroups (or four), each position's input read once for a subgroup
(`engine/src/kquant_many.rs`; `KEYHOLE_KQ_MANY=0`: the experts' kernels before it). On AMD's other cards that form takes the
K-quants' experts by expert where the units do not; elsewhere UD-IQ4_XS's take a thread a row with the sums in one
(`engine/src/kquant_rows.rs`, `KEYHOLE_KQ_ROWS=0`). A mixer's up product has the mixer's output in the same kernel
(`KEYHOLE_UP_FUSED=0`). Flash-Next is started with `KEYHOLE_MMA=0`. Its delta rule goes by
chunks of 32 positions (`qwen4_kernels/delta_chunk.rs`; `KEYHOLE_DELTA_CHUNK=0`, `KEYHOLE_DELTA_CHUNK_FROM`): one kernel
computes for every value head and chunk at once the part of a chunk that does not depend on the state before it, a
second walks the chunks in order with a block of 16 of a head's 128 columns of the state a workgroup, and a third takes
the gated norm; the balance prices the GPU's layer at what it then takes (`BALANCE_UP_CHUNKED`), and 50,000 tokens at a
full context's load read 17.0% faster on UD-IQ4_XS (UD-Q5_K_M, whose pairs wait for the CPU's experts, no faster) (`results/qwen-read.md`, "A long piece's delta rule by chunks"). The
indexer's scores have a kernel of their own (`qwen4_kernels/long_scores.rs`; `KEYHOLE_LONG_SCORES=0`; a written run's too:
`KEYHOLE_SHORT_SCORES=0`, `KEYHOLE_STEP_SCORES=0`), and while a piece of 128
or more waits for its CPU experts one workgroup keeps the card busy, so that its clock does not drop (`qwen4/busy.rs`,
`KEYHOLE_BUSY=0`; only where the card has memory it does not cache, `VK_AMD_device_coherent_memory`, for the CPU's word
that ends the wait). A long piece's sums follow what RAM holds and how the work is split, so its last bits are not a
step's; its picks are the model's. `KEYHOLE_LEND=N` (off unless set): pieces of up to N positions, the rows' part past
1,024 holding experts while no longer piece runs (`room.rs`, `Lend`; `results/qwen-read.md`, "The batch's rows lent to
experts"). A piece's CPU part writes its sums straight into VRAM the CPU writes, a pair's second piece into a sum of its
own (`batch.rs`, `piece_bar`; `KEYHOLE_PIECE_BAR=0`), and a long piece's h′ is copied into RAM that the CPU's experts read
it from (`LongX`; `KEYHOLE_LONG_X=0`); a long run's convolution goes a thread a channel and position
(`qwen4_kernels/delta.rs`, `conv_long`; `KEYHOLE_CONV_LONG=0`), and a layer leaves out the next layer's guesses where RAM
holds every expert of it that VRAM lacks (`guess_needed`; `KEYHOLE_GUESS_ALL=1`): every word as before
(`results/qwen-read.md`, "A long read's hand-offs"). `KEYHOLE_TIMES=3` times each kernel of a piece's layers up to their
picks.

**What it gives.** Qwen4-35B-A3B, release 0.1.8, on UD-IQ4_XS, UD-Q4_K_XL and UD-Q6_K_XL: 1,200 tokens in pieces of
300 at 818.39, 865.48 and 788.45 tok/s; 100,000 tokens at a context of 131,072 at 1,276.57, 1,230.12 and 1,158.04
(`results/now.md`). On Flash-Next a piece of 1,024 picks most of a layer's experts and the drive bounds the read: the
code prompt of 1,354 tokens at 190.36 tok/s on release 0.1.5's engine (`results/qwen-read.md`). Files: `qwen4/batch.rs`
(`batch`, `piece`), `pairs.rs`, `direct.rs`, `moves.rs`, `tiers.rs`.

## The context: positions take VRAM only as it fills

Only the sparse-attention layers keep keys and values: on Flash-Next 49 KB of the 52 KB a position takes
(`results/qwen-kernels.md`, the fourth pass). Their room is shared with experts: each key and value buffer also holds
the VRAM experts of two expert layers in the part the context has not reached. On Flash-Next an expert is 1,350
positions of a buffer: every 1,350 positions the keys reach one more slot, the buffer's least worthy expert leaves VRAM
and the one in the keys' way takes its slot; nothing is allocated or freed after the load. Every run checks on the CPU
that its keys lie below the first expert, since the kernels check no index (`qwen4/room.rs`, `make_room`, `has_room`).
A context that starts again at position 0 (a prompt read from zero after a compaction) gets its experts back
(`come_back`). Flash-Next held 3,537 experts at load and 2,385 at a full context of 65,536, 3,470 and 1,142 at 131,072
(`results/qwen-kernels.md`, the fourth pass, one run each); the layers up to their picks take 0.015 ms more for
every 1,000 positions held (the same record).

Past a context of 131,072 the launchers and the app hold Qwen4-35B-A3B's keys and values in 16 bits (`KEYHOLE_KV16=1`),
and its exact words keep old positions' in RAM (`KEYHOLE_KVRAM=1`; `qwen4/kvram.rs`, `qwen4_kernels/kvram.rs`): each
sparse-attention layer keeps a cache of 20,480 blocks of four positions in VRAM (`KEYHOLE_KVRAM_SLOTS`), and the blocks
it does not hold are in a pool in RAM that the GPU reads and writes over the card's link. Up to 81,920 positions it
changes nothing; past them no expert leaves VRAM for keys, and the attention reads the same numbers in the same order,
so the bits are the same. A full context of 262,144 had left the 4-bit-experts file 1,899 experts in VRAM; with the
switch two sessions wrote 168 to 175 tok/s from 132,000 to 255,000 tokens (`results/qwen4-35b.md`, "What holds today";
`results/kv-ram.md`).

## Checkpoints: where a context goes back to

The linear-attention layers sum up every position before into their state, so a context cannot be cut back by dropping
positions: when a prompt differs from what the context holds (a reply sent back changed, a retry, an interrupted turn),
the engine goes back to a copy of the state.

- **A checkpoint** is what is summed over every position before: the linear-attention layers' state and convolution
  windows, the n-gram layer's history, the head's residual of the position before, the indexer's raw keys of the block
  not yet pooled. 118 MB on Flash-Next, in RAM (`qwen4.rs` header, "The context goes back").
- **Up to eight** (`CHECKPOINTS`): one where each call of a prompt's read ends, where a reply starts, and one every
  1,024 written positions (`EVERY`). One too many, and the one leaves whose leaving opens the smallest gap for how far
  back it lies (`room.rs`, `leaves`). Two may be held in place (`pin`, `Stay`): where the system text and the tools
  end, so that a new conversation is read from there (19 tokens in 0.81 s where 1,526 took 17.29 s from zero:
  `results/client.md`, "The start of every conversation is read once"), and with `--shed` at the edge of the history's
  short form.
- **Cost and gain:** 4.7 to 4.8 ms to keep one, 4.3 to 4.5 to go back; a reply sent back with a word changed read 47
  tokens in 0.97 s (`results/qwen.md`, "The context goes back").
- **Exact:** after going back the engine computes what a fresh read of the same tokens computes, to the bit wherever
  that read repeats to the bit (no piece through the scratch).

- **Another conversation** overwrites the context's positions, unless `KEYHOLE_PARK=N` (off unless set) parks the
  context in RAM first and puts the same bytes back in the same places when its conversation returns: the bits of a
  context never parked, not with `KEYHOLE_KVRAM` in use (`results/park.md`).

Files: `qwen4/keep.rs` (`keep`, `rewind`, `restart`), `room.rs` (`leaves`), `qwen4/park.rs` and `server/park.rs`
(`park`, `unpark`, the switch before a read), `engine/src/server.rs`.

## Pictures

With `--vision` the server reads the vision part when the first picture comes that it has not seen, and keeps it from
then on: 834 MB of RAM and 224 MB of VRAM for Flash-Next's (`docs/qwen4-vision.md`; `server/pictures.rs`, `Eyes`),
0.06 to 0.47 s to encode a picture of 64 to 1,008 tokens ([qwen4-vision.md](qwen4-vision.md), section 16). A picture is at most 1,024
tokens (`--picture-tokens`), its rows kept by the hash of its bytes while the conversation sends it again; the text
model reads them where `<|image_pad|>` stands, turned by M-RoPE positions (`qwen4/picture.rs`). Qwen4-35B-A3B's vision
part is the same encoder with F16 matrices and rows of 2,048; the server refuses at its start one whose rows are not the
model's width (`docs/qwen4-35b.md`, "Pictures"). Files: `engine/src/qwen4_vision.rs`, [qwen4-vision.md](qwen4-vision.md).

## The server and its two APIs

`engine serve` (`engine/src/server.rs`) listens on 127.0.0.1, port 8080 unless told, and gives the model one request
at a time. It answers programs, not web pages: a request with an `Origin` header, or under a `Host` that is not this PC's,
gets 403. With `KEYHOLE_LAN_KEY` set it listens on the PC's other addresses too (those `KEYHOLE_LAN_AT` names, where it is
set), and a request from another device gets 401 unless it carries that key (`server/http.rs`, `refused`; [SECURITY.md](../SECURITY.md)). It runs no tools: the client runs
the model's calls.

- **The door** (`server/door.rs`) takes each connection and reads its request on a thread of its own, so that what needs
  no model is answered while a reply is written: `GET /health` (503 while the model loads, then 200 and whether a request
  is with the model), `GET /v1/models`, every refusal, and from this PC's own programs alone `POST /keyhole/lan`, which
  lets the network's other devices in with a key, on the addresses of this PC it names at the door's port and no other,
  or shuts them out again, while the engine runs (the app sends it as its setting changes, and again as this PC's
  addresses change: the listeners on addresses no longer named end, new ones open). The other requests wait in the model's line, in the order they
  came; one whose client went away meanwhile is dropped, before it takes the context from the conversation that holds it.
- **The APIs**: OpenAI's chat completions (`POST /v1/chat/completions`, `GET /v1/models`) and Anthropic's Messages API
  (`POST /v1/messages`, `/v1/messages/count_tokens`; `server/messages.rs`), which Claude Code and the app speak. Both
  stream and carry tool calls. `GET /v1/models` gives the context's tokens as `context_length`, `context_window` and
  `max_model_len`, the names other servers give them, for clients that size a conversation by its window.
- **Only what is new is read.** A request is rendered whole in the model's chat format (`engine/src/qwen.rs` and
  `qwen/`; the file's template picks Flash-Next's or Qwen4-35B-A3B's, `server/format.rs`) and cut into tokens
  (`engine/src/tokenizer.rs`, which keeps the long texts of the render before with their tokens, `encode_text_kept`: 5 ms
  for 79 at 250,000 tokens, `results/qwen4-35b.md`, "What holds today"). Only what follows the longest start it shares
  with the context is run, or what follows the latest checkpoint before a difference.
- **A client that goes ends the read**: between a prompt's pieces the server looks whether it is still there
  (`server/http.rs`, `gone`); the context keeps what was read.
- **The model's own turns are kept as written**: a reply sent back unchanged in meaning is rendered as the tokens the
  model wrote, so a `false` the client writes for the model's `False` does not send the prompt through again.
- **Thinking runs up to half of the reply's room**, whatever the effort (the template's instruction; the makers set no
  cap): there the server writes the end of thinking as if the model had (`server/request.rs`, `think_cap`;
  `KEYHOLE_THINK=N`).
- **A call the limit would cut** is ended by the server for a tool that declares it takes such a call
  (`app/claude/tools-server.mjs`'s `write` does), so the client gets whole JSON.
- **A reply that only repeats itself is stopped**: for every period up to 400 tokens the server counts how many of the
  last tokens in a row equal the token that period before; 600 with a period of 200 or less close the thinking, 2,000
  with one of 400 or less elsewhere end the reply with finish_reason `length`. 0.24 µs a token (`server/repeats.rs`;
  `KEYHOLE_LOOP_GUARD=0`).
- **Calls in other shapes are read**: where the model drifts from its template's form, the reader takes the call for a
  tool the request declares, and the log counts each shape (`qwen/reader.rs`, `qwen/markup.rs`; `results/client.md`,
  "Calls the model writes in other shapes").
- **Stale steps leave the prompt** only with `--shed MARK`, which `code.sh` and the app pass where `KEYHOLE_SHED=N` names
  a mark: past MARK tokens all but the newest steps lose their reasoning, long arguments and long results; the
  person's words and the model's answers stay whole (`server/shed.rs`; `results/client.md`, "Stale parts of a history
  leave the prompt").
- **Sampling** is the model file's own where a request names none (`general.sampling.*`; Flash-Next's temperature 1,
  top-p 0.95, top-k 20), drawn by `engine/src/sampling.rs` in 56 µs (`results/qwen-served.md`).
- **The log** has one line of record a request, counts and seconds only, never text; the app reads it
  (`app/host/status.mjs`). Words go into it only with `KEYHOLE_TEXT`.

## The app and the launchers

```
  Keyhole.exe (app/native) or Keyhole.cmd -> node app/main.mjs --app (the host) -> engine serve (app/engine/serve.mjs)
                                                   |                                     ^
                                                   +-> "Claude Code": a terminal: code.sh (KEYHOLE_SERVED=1)
                                                                                -> claude --bare (on the engine)

  From a terminal: code.sh -> chat.sh -> engine serve, then claude --bare on it
                   serve.sh -> chat.sh -> engine serve;  chat.sh alone: engine chat
                   keyhole-cli serve (app/cli.mjs) -> engine serve, as the app starts it
```

- **The app** (`app/`, [app.md](app.md)): its host starts, stops and restarts the engine itself, with no shell, a mode's
  files and flags taken from `app/engine/modes.mjs` as `chat.sh` has them for its words; it takes the same lock as
  `chat.sh` and `rig.sh` (`app/engine/rig.mjs`), and if the host is gone a watcher frees the rig and stops the engine
  (`app/engine/watch.mjs`; on Windows the engine ends with the host's process, which Node.js keeps its children tied to). The host holds the conversation, talks to the Messages API, runs the model's tool calls
  (`app/tools/`; [SECURITY.md](../SECURITY.md) says what it asks first) in Windows jobs that end with the app (`engine
  job`, `engine/src/cli/job.rs`), and summarises a conversation when a reply would have too little room
  (`app/host/turn.mjs`). The MCP servers switched on in its settings add their tools (`app/mcp/`: where they come from
  `config.mjs`, how each is reached `wire.mjs`, the protocol's client `client.mjs`, the servers that run `pool.mjs`,
  what the model is offered `offer.mjs`; the host's link `app/host/mcp-link.mjs`). Its page is `app/web`. A release
  updates itself in place (`app/host/updates.mjs`, `update-install.mjs`).
- **`chat.sh`** turns a mode's word into the engine's files and flags for the terminal (`bash chat.sh models`), takes the
  lock that keeps one engine running at a time (`.git/rig.lock`), and starts the engine: a context of 32,768 unless
  `KEYHOLE_CTX` says more, RAM by file (24 GB for Flash-Next), the vision part when serving.
- **`keyhole-cli`** (`app/cli.mjs`) is the app's catalog, downloads, settings and starts without its window: the models
  listed, for a person or as JSON, downloaded and served ([other-tools.md](other-tools.md), "A program that starts the
  engine itself").
- **`code.sh`** starts the server, then Claude Code with `--bare` (no plugins, hooks, memory or long system prompt), the
  tools Bash, Edit and Read, and `app/claude/tools-server.mjs`'s `mcp__files__write`, `mcp__web__search` and
  `mcp__web__fetch` (`code-mcp.json`), and with `KEYHOLE_MCP` the MCP servers it names, each through `app/mcp.mjs
  serve`. With `KEYHOLE_SERVED=1` it starts only Claude Code, on the app's engine.
- **Stopping.** The app and the scripts ask an engine to end first: once the file `KEYHOLE_STOP` names is there, it ends
  between its GPU submissions; ended in the middle of one, it made Windows reset the GPU (`gpu.rs`;
  `results/qwen-vram.md`).

## Other weights and adapters

- **Unsloth's files** hold experts and some fixed weights in ggml's Q4_K, Q5_K, Q6_K and IQ4_XS, which the load reads
  by tensor and layer (`qwen4/quants.rs`) and the engine computes on the CPU (`engine/src/kquants.rs`) and the GPU
  (`engine/src/kquant_kernels.rs`); the store keeps each layer's packings and sizes, a slot holding the largest. The
  files with packings under 4 bits (unsloth's UD-Q3_K_XL, UD-Q2_K_XL and UD-IQ2_XXS, ISTA-DASLab's GSQ-RCO builds) add
  Q2_0, Q2_K, Q3_K and the IQ packings from IQ1_S to IQ3_S among the experts, a decode step each (the IQ packings'
  lookup tables in `engine/src/kquant_grids.rs`); where a start asks (`KEYHOLE_RAM_ROOMS=1`), RAM keeps each of their
  experts at its own size, a slot taking only its expert's pages (`store.rs`, `own_rooms`). Each
  weight is ggml's f32 value; the CPU kernel gives its scalar reference's bits and a batch a step's. The rows' loop, the
  batch, the threads and the reductions are written once, and only the step that decodes a block differs by format. In
  VRAM a Q4_K or Q5_K matrix is as stored, a Q6_K one with its blocks' scales in an array of their own
  ([quants.md](quants.md); `results/kernels-kq.md`).
- **AVX2.** A processor without AVX-512 computes the CPU's experts with AVX2 kernels that give the same bits
  (`engine/src/simd.rs`; `KEYHOLE_SIMD=avx2` or `scalar` forces a lower path; `results/avx2.md`).
- **The 8-bit files** (`qwen-q8`, `qwen4-35b-exact`): Q8_0 experts, on the GPU by kernels made from the IQ4_NL ones by
  their reads alone, on the CPU in the 4-bit kernel's order of operations (`results/qwen-q8.md`).
- **Flash-Next's experimental words**: lighter weights (`KEYHOLE_IQ4`, `qwen-lean`: two projections from 4-bit copies,
  keys and values in 16 bits) and the always-used tensors in 8 bits (`KEYHOLE_FIXED8=FILE`, `qwen-fixed8`: 100 tensors
  taken in Q8_0 from a file of their own; `results/qwen-mixed.md`).
- **A LoRA adapter** (`KEYHOLE_LORA=FILE`): as the loader reads a tensor the adapter names, W + (alpha / rank) · B·A is
  put back into the tensor's own packing, so the kernels and VRAM's room are as without it (`engine/src/lora.rs`, called
  by `gguf.rs`; `results/qwen-lora.md`); a tensor the file holds in a K-quant is taken in Q8_0 instead (`promote`). `chat.sh` leaves a Flash-Next adapter out of Qwen4-35B-A3B's words.
- **The files made on this PC** (the 4-bit-experts file, its uncensored copy): `engine make` writes them byte for byte as
  llama.cpp's llama-quantize did (`engine/src/make.rs` and `make/`; `results/made-files.md`).

## Where each thing is

The names say little by themselves: `qwen4` in a file's name means the architecture the model files call `qwen4exp`,
both models, and `qwen.rs` is their chat format. One line a source file of `engine/` (each file's header says more):

| File | What it does |
|---|---|
| `engine/src/main.rs` | reads the command line and calls `engine/src/cli/`; the model's own commands (`verify`, `run`, `against`, `back`, `timing`, `mtp`) are in `qwen4/commands.rs` |
| `engine/src/cli/` | `checks.rs` (`check`, `kernels`, `tokcheck`, `servecheck`), `tools.rs` (`keep`, `tokens`), `chat.rs`, `serve.rs` (each with the flags it reads, checked before the load), `flags.rs` (a flag's value read and checked, or an error that names it), `inspect.rs` (`inspect`: what a start of a model file would find, from its files' headers alone), `tune.rs` (`tune`: the search and the verdict, each a process of its own that ends with it, and the tune file written), `job.rs` (the app's tools in Windows jobs, and the tune's parts in one), `watch.rs` (`watch PID`: what a process puts on the PC and holds of it, a line of JSON twice a second from Windows' counters, for the app's panels; `watch --users`: every process's VRAM) |
| `engine/src/lib.rs` | the list of the engine's modules |
| `engine/src/qwen4.rs` | the model's type, its constants, and the header that explains the whole path (read it first) |
| `engine/src/qwen4/` | a part a file: `open.rs` (the load), `layout.rs` (VRAM's layout), `step.rs` (a step or short run, commands made ahead), `encode.rs` (a run's GPU commands), `reels.rs` (with `KEYHOLE_RAW_RUNS=1`, a written run's commands recorded once for each length and played again), `cpu_part.rs` (the CPU's experts, the read rule), `draft.rs` (the head and its checking run), `replay.rs` (a refused draft's kept positions walked again), `lookup.rs` (drafts copied from the context), `few.rs` (the logits a pick needs), `moves.rs` (experts trading places, by the rule of `Rule`: `KEYHOLE_TRADES`), `batch.rs` (a prompt in pieces), `pairs.rs` (pieces two at a time, halves), `direct.rs` (the scratch from RAM), `busy.rs` (the card kept busy), `warm.rs` (the cache warm-up), `room.rs` (the keys' room, checkpoints' order, rows lent, the head's keys and values as homes of experts: `KEYHOLE_HEAD_ROOM`), `kvram.rs` (old keys and values in RAM; on by itself past a context of 262,144), `keep.rs` (checkpoints), `park.rs` (a context parked in RAM and taken back, `KEYHOLE_PARK`), `rows.rs` (embeddings and n-gram rows, and those read lately held in RAM: `KEYHOLE_ROWS_CACHE`), `quants.rs` (unsloth's files at the load), `fit.rs` (a file's packings the load has no product for, repacked in Q8_0 as they load; `open.rs`'s `ByPacking` holds the products of each packing the load has for a place), `shape.rs` (what a model file must hold for the load, checked from its header before it, a warm-up trace against the model, and the products a load gives the card's matrix units, for the tune's search), `mtp.rs` (the head a start writes with: `--head`, `--mtp`, `--no-mtp`), `picture.rs`, `times.rs` (`KEYHOLE_TIMES`), `jobs.rs` (`KEYHOLE_JOBS` with `KEYHOLE_TIMES`: every kernel of a written run timed, each product beside what its weights' bytes take), `foresight.rs` (`run --foresight`: a written position's h′, picks and VRAM's experts, for `lab/foresight.py`; `run --passes`: every run's picks, VRAM's experts and the moves, for `lab/placement.py`), `twin.rs` (two sets of kernel shapes in one load, each job's other self beside it and the experts by expert's kernels of each set, swapped between runs: `engine tune`'s verdict; and a new tune's first run at its load), `commands.rs`; `tests.rs` |
| `engine/src/qwen4_kernels.rs` and `qwen4_kernels/` | the GPU kernels, in WGSL: `products.rs`, `mixer.rs`, `delta.rs` (the linear attention), `delta_chunk.rs` (a long run's delta rule by chunks), `attention.rs`, `indexer.rs`, `long_scores.rs` (the indexer's scores by a thread a block), `kvram.rs`, `ple.rs` (the n-gram update), `router.rs` (the picks), `experts.rs` (VRAM's experts, a long piece's by expert), `few.rs`, `joined.rs` (the two products of a projection in two packings as one kernel); `tests.rs` |
| `engine/src/kquant_wide.rs` | K-quant kernels that read each input once for several rows and positions: the experts' with `KEYHOLE_KQ_SHAPE`, a written token's products with `KEYHOLE_STEP_SHAPES` |
| `engine/src/step_shapes.rs`, `qwen4_kernels/shaped.rs` | the kernels of a step and a short run in shapes of their own, the same bits, by card: AMD's take the set `kbench writes` found on an RX 7900 GRE (`KEYHOLE_STEP_SHAPES=0`: as built; any other value: that set) |
| `engine/src/tune.rs` and `tune/` | which shapes a load's kernels take, a value of the loaded model (`Set`, five parts: a step's, a read's, the VRAM experts', the placed kernels' and the experts by expert's): this card's tune, its family's built-in set by PCI device, its maker's, or as built, and the line a load and `inspect` say where a tune could matter (one rule, `layered`); `file.rs` (the tune file, its lock and the crash marker), `sources.rs` (the hash of an entry's kernels' sources), `verdict.rs` (a session with two sets on the GPU's clock, every third piece read by each from one position, judged by the runs' own spread, and long rounds where the placed kernels' shapes are judged; and the bits under both) |
| `engine/src/search.rs` and `search/` | the search for a card's fastest kernel shapes against the defaults: `writes.rs` (a written pass's kernels), `reads.rs` (a read's), `wide.rs` (the VRAM experts'), `placed.rs` (the placed kernels', by kind of product), `many.rs` (kquant_many's of gate and up and of down), `bench.rs` (timing in alternation, inputs, the bits), `model.rs` (the file's tensors and experts); `engine tune` and `kbench writes`, `reads` and `kqwide` call it |
| `engine/src/calls.rs` | kernels recorded past wgpu, whose checks of an indirect dispatch cost a chain's draft steps a kernel and two barriers each |
| `engine/src/reel.rs` | with `KEYHOLE_RAW_RUNS=1`, commands recorded once and given to the GPU again and again (a `Reel`): eight of the Vulkan device's functions wrapped to know what each descriptor set binds and which bindings a kernel writes, a barrier only where a kernel or copy needs one, and a wgpu encoder that plays it |
| `engine/src/mma.rs` and `mma/` | a long piece's products on the card's matrix units: a small emitter of SPIR-V and the kernels written with it, for AMD's units (int8 products of 16 x 16 x 16) and NVIDIA's (16 x 16 x 32), with the same arithmetic; `mma/placed.rs`: a run's products on AMD's units in kernels written for the components each thread holds, each product in a shape of its own (a rule, or a tune's for its packing, row length and class of rows), the default where the load's probe finds the threads' components as written (`KEYHOLE_MMA_PLACED=0`: the kernels of `mma.rs`), and a mixer's up product with its output in one (`placed::mixer`); `mma/floats.rs`: the products that the shader computes faster in f32 on RDNA3's cards, and their kernels (`KEYHOLE_MMA_FLOATS=0`: on the units); `mma/check.rs`: the units' own check at the load, one product of every kind against the CPU's arithmetic, without which units other than AMD's stay off; `mma/tests.rs`: AMD's kernels word for word |
| `engine/src/kernels.rs` | the experts' kernels in VRAM and a Q8_0 product over packed weights, and their layout |
| `engine/src/kquant_reads.rs` | a read's products and experts by expert with several rows from each fetch of the input, in shapes: the card's maker's (`of_card`; for AMD's K-quant products of 512 to 4,096 weights a row the experts' form, kquant_many's), its tune's, or KEYHOLE_READ_SHAPES'; and a piece's up product of a mixer with the mixer's output in one kernel (`mixer_up`) |
| `engine/src/kquant_wide.rs` | the K-quants' VRAM experts with each input read once for several rows, in shapes; the shapes of a load by packing (`Asked`: the card's maker's, its tune's, or `KEYHOLE_KQ_SHAPE`'s) |
| `engine/src/kquants.rs`, `kquant_kernels.rs`, `kquant_rows.rs` | the K-quants, IQ4_XS and, of the experts, Q2_0 and the IQ packings from IQ1_S to IQ3_S on the CPU (AVX-512 or AVX2), on the GPU with their VRAM layout (a matrix's units laid turned for RDNA3's cards: `turn`, `KEYHOLE_TURN`), and a long piece's by expert a thread a row |
| `engine/src/kquant_many.rs` | a piece's K-quant experts by expert a thread a row, a row's sums in parts of a subgroup each and a pair's input read once for a subgroup, with kquant_rows' bits: on AMD's cards every K-quant file's, in AMD's shape or a tune's (`KEYHOLE_KQ_MANY`), with a copy of the work for an expert that few positions picked; a dense matrix for a piece's positions in the same form (`dense`, `dense_q8`), and a turned one for a written run's (`dense_short`), and a mixer's up product with the mixer's output in one (`mixer`) |
| `engine/src/kquant_grids.rs` | the lookup tables of ggml's IQ packings, generated from llama.cpp's ggml-common.h by `lab/make_grids.py`, with a test that pins a hash of each |
| `engine/src/mxfp4.rs` | IQ4_NL and Q8_0 experts and their products on the CPU (AVX-512 or AVX2); the small RAM's 3-bit form |
| `engine/src/simd.rs` | which vector instructions the CPU's kernels use; `KEYHOLE_SIMD` lowers the choice |
| `engine/src/unroll.rs` | constant loops written out, for drivers that compute a kernel's arrays wrong where a loop indexes them |
| `engine/src/cpu.rs` | the CPU's share of a layer, and the thread pool |
| `engine/src/store.rs` and `store/` | experts in locked RAM, in whole slots or each at its own size (`KEYHOLE_RAM_ROOMS`), reads from the drive, kept by worth: `slots.rs`, `readers.rs` (the reader threads), `copy.rs` (one read of a matrix) |
| `engine/src/tiers.rs` | which experts start where, and which trade places later |
| `engine/src/gpu.rs` | the Vulkan device through wgpu, the raw Vulkan beside it (events, mapped and imported memory, the copy engine, SPIR-V), the stop `KEYHOLE_STOP` asks for |
| `engine/src/pdh.rs` | a few of Windows' performance counters, by their English names: what all programs hold of a card's memory (`Gpu::vram` on NVIDIA's cards), the lines of `engine watch` (the app's panels), and those of `vramtake` and `kbench watch` |
| `engine/src/gguf.rs` | the model file's header: tensors, settings, vocabulary; split files read as one |
| `engine/src/sources.rs` | where a model's tensors come from: its files, and with `--ple` the n-gram table from a file of its own; the name a server gives the model |
| `engine/src/lora.rs` | with `KEYHOLE_LORA=FILE`, an adapter checked against the model and merged as the tensors load |
| `engine/src/scores.rs` | with `KEYHOLE_SCORES=FILE`, the router's best experts and their logits written for a study |
| `engine/src/qwen4_vision.rs` | the vision encoder: a picture to the rows the text model reads |
| `engine/src/qwen.rs` and `qwen/` | the chat format: `template.rs` (both models' templates), `reader.rs` (a reply into thinking, text and calls), `markup.rs` (the call shapes the model drifts into) |
| `engine/src/tokenizer.rs` and `tokenizer/` | text to tokens and back, as llama.cpp gives them; `letters.rs`, the Unicode classes it needs |
| `engine/src/sampling.rs` | the next token from the logits, the whole vocabulary's or the few the GPU sent (`Row`): the most likely, or a draw with temperature, top-k and top-p |
| `engine/src/json.rs` | a JSON parser and writer of the engine's own |
| `engine/src/server.rs` and `server/` | `engine serve`: `door.rs` (the connections, and the answers that need no model), `http.rs` (with a pass's events gathered for one write to the client, `Outbox`), `request.rs`, `conversation.rs`, `generate.rs` (a reply written), `format.rs`, `pictures.rs`, `shed.rs`, `repeats.rs` (the turns the context holds, a reply that repeats itself), `park.rs` (conversations parked in RAM while another is served, `KEYHOLE_PARK`); `messages.rs` and `messages/convert.rs`, Anthropic's Messages API |
| `engine/src/make.rs` and `make/` | `engine make`: the files made on this PC, byte for byte as llama-quantize made them |
| `engine/src/bin/kbench/` | the kernel benchmark: a token's GPU part without the model file, RAM's rate, each rewrite's bits against the kernel it replaced (`main.rs` lists the names) |
| `engine/src/bin/vramtake.rs` | takes the GPU's memory in steps beside an engine and prints Windows' counters (`results/qwen-vram.md`) |

Two files of the lab matter most to the engine: `lab/qwen4.py`, the 32-bit reference that exact mode is checked
against, and `lab/sim.py`, the tier rules and a clock to try a policy on a recorded run without the model.
`lab/README.md` lists every script of the lab.
