# Old positions' keys and values in RAM: how the indexer's choices repeat, and a design (2026-12-05)

A long context's keys and values take the VRAM that would hold experts. On Qwen4-35B-A3B's 4-bit-experts
file at a context of 262,144 with 16-bit keys, 3,020 of the 4,934 experts in VRAM at load leave as the
context fills, and a real session of Claude Code on the engine wrote 130.6 tok/s under 16k positions and
108.6 past 200k (below). But the sparse attention reads at most 2,051 positions a layer a token: its indexer's
512 best blocks of four, and the tail of the position's own block (docs/qwen4exp.md, section 7). So the keys
and values of old positions need not all be in VRAM: they can be kept in RAM, with VRAM holding the recent
positions and a cache of the blocks the indexer chooses, a miss read over the card's link inside the layer,
by the GPU. The attention then reads the same numbers in the same order: exact mode's bits do not move.

This page first records the indexer's choices on real text, replays them against such a cache, prices a
miss by a measured kernel, and lays out the design, file by file, with what it would cost and buy; the
switch that writes the choices down (`KEYHOLE_CHOICES`, off unless set) and the replay (`lab/kvcache.py`)
are for that. Then the design built for Qwen4-35B-A3B behind `KEYHOLE_KVRAM=1`, off unless set: its probe of
the memory, its gates, a pair of runs at 64,000 positions with the same bits, its costs, and its speed at
96,000 ([Built: KEYHOLE_KVRAM](#built-keyhole_kvram-2026-12-05)). Last, the switch as the engine has it now,
built again on the engine of 2026-12-10: free until the context passes its cache, the pool holding only the
blocks the cache does not, and its speed at 96,000, 128,000 and 230,000 positions
([Ported](#ported-free-below-its-cache-and-a-pool-of-the-blocks-it-does-not-hold-2026-12-10)). The engine of
2026-12-05 had `KEYHOLE_CHOICES` and the memory's probe (`KEYHOLE_KVRAM_PROBE`); this one has neither, and its
`kbench kvcache` is the one that section describes.

Sections: [In short](#in-short) ·
[The problem in a session's numbers](#the-problem-in-a-sessions-numbers) ·
[The choices written down](#the-choices-written-down) · [The runs](#the-runs) ·
[How the choices repeat](#how-the-choices-repeat) · [The replay](#the-replay) ·
[What a miss costs](#what-a-miss-costs) · [The design](#the-design) ·
[What it would cost and buy](#what-it-would-cost-and-buy) ·
[Longer contexts: 524,288 and 1,048,576](#longer-contexts-524288-and-1048576) ·
[Qwen3.8-Flash-Next](#qwen38-flash-next) · [Prior art](#prior-art) ·
[Built: KEYHOLE_KVRAM](#built-keyhole_kvram-2026-12-05) ·
[Not checked, and the risks](#not-checked-and-the-risks) ·
[Ported](#ported-free-below-its-cache-and-a-pool-of-the-blocks-it-does-not-hold-2026-12-10) ·
[The cache's size against the experts it keeps in VRAM](#the-caches-size-against-the-experts-it-keeps-in-vram-under-3-on-ud-q5_k_m-2026-12-13)

## In short

- **The choices repeat, but over the whole context.** At 100,000 positions a written token's 512 blocks a
  layer were 54% the token before's, 78% among the 8 tokens before and 91.5% among the 64 before; every one
  had been chosen before (by the prompt's positions or earlier tokens). Only 30% start within the last 8,192
  positions and 49% within the last 32,768: a window of recent positions does not serve them, a cache by
  choice does.
- **Replayed against VRAM holding the last 8,192 positions and a cache of B blocks a layer** (least used
  lately leaves): at 100,000 positions, 20.5 misses a layer a written token with B = 8,192 (32,768
  positions), 1.68 MB a token over the link in 16 bits, and 4.3 with B = 16,384; at 64,000, 9.0 and 0.6; at
  32,000, 0.4. Belady's rule, which knows the future, would miss 7.9 and 0.8 at 100,000: a better rule than
  least-used-lately has room to gain. The drafting head's checking runs (1.6 tokens a run) miss 27.0 a layer
  a run at 90,000 positions.
- **A prompt's piece of 1,024** chooses 9,566 blocks a layer on average at 100,000 (21,323 at most); with
  B = 8,192 it misses 2,322 a layer, 190 MB a piece in 16 bits: some 7 ms of a piece's 1.4 s.
- **A miss costs** 2.7 µs a layer plus 0.575 µs a block of 16 KB (32-bit keys) by `kbench hostgather`
  today, 28.5 GB/s for long lists; a token at 100,000 positions would spend some 0.09 ms gathering in 16
  bits, and 0.15 to 0.25 ms with the kernel that finds the misses (not built, estimated).
- **What it frees**: with the keys' part of VRAM capped at 41,984 positions, at a full 262,144 context about
  4,450 experts stay in VRAM where 1,914 do today (+2,540; the session's load with the head), +1,020 at
  131,072 and +260 at 65,536.
- **Expected**, by the session's own parts: past 200k positions 108.6 tok/s would become some 115 to 118
  (+6 to 8%), at 100k to 200k 119.9 some 122 to 124 (+1.6 to 3.5%), and the session as a whole 119.4 some
  121.5 to 123 (+1.7 to 2.8%). Under some 42k positions nothing changes.
- **Longer contexts** (Qwen4-35B-A3B): 524,288 fits only in 16 bits (10.7 GB of RAM for the keys), with
  1,000 to 2,500 experts left to the drive and 1.5 ms a token for the indexer's reading alone; 1,048,576 does
  not fit this PC in either width (21.5 GB of RAM in 16 bits, 43 GB in 32).
- **Qwen3.8-Flash-Next**: +1,580 experts in VRAM at a full 131,072 with 32-bit keys, but its 6.4 GB of keys
  in RAM would push 2,330 experts out of RAM to the drive: whether that wins is a question for a replay of
  its routing, before anything is built for it.
- **The idea is not new**: a search found systems that keep a GPU-side cache of KV blocks over host memory
  ([Prior art](#prior-art)). What is particular here is the model's own indexer choosing the blocks, exact
  arithmetic, and the GPU finding and fetching the misses inside the layer.
- **Ported (2026-12-10), behind `KEYHOLE_KVRAM=1`** ([Ported](#ported-free-below-its-cache-and-a-pool-of-the-blocks-it-does-not-hold-2026-12-10)):
  until the context passes the cache's rows the attention runs its own kernels, as without the switch; the
  pool holds only the blocks the cache does not (3.69 GB at 262,144 positions where every position's copy took
  5.37, so the experts keep their RAM); the slots given come from a queue of the oldest; the cache is 20,480
  blocks (81,920 positions). Qwen4-35B-A3B's 4-bit-experts file at a context of 262,144 with its head: at
  230,000 positions written 10.6% faster (160.32 tok/s for 144.94; the passes 9.6% shorter on the same mix)
  and the prompt read as fast (1,194.34 tok/s for 1,195.91 and 1,184.75); at 128,000 even (the passes 0.3%
  longer, the prompt 1.4% slower, within the runs' noise); at 96,000 the passes 1.9% longer and the prompt
  1.9% slower. Qwen4-35B-A3B's exact modes turn it on past a context of 131,072; elsewhere off unless set.
- **Built since, behind `KEYHOLE_KVRAM=1`**, for Qwen4-35B-A3B ([Built](#built-keyhole_kvram-2026-12-05)):
  the gates print their hashes with caches of 4 and 6 slots, and a pair at 64,000 positions writes the same
  bits when both runs hold the same experts in the same slots. A written token at 96,000 reads 10.9 blocks
  a layer from RAM. The switch costs 0.22 ms a token on the card and 0.23 on the CPU, and at 96,000 it does
  not pay: 86.96 tok/s against 90.67 without the head, 21.4 ms a pass against 20.7 with it. Past 200,000
  positions it was not run.

## The problem in a session's numbers

A real session of Claude Code on the engine: the 4-bit-experts file, a context of 262,144 with
`KEYHOLE_KV16=1`, the drafting head (262 requests, prompts up to 253,611 tokens). Its load said "4934
experts in VRAM ... 3020 of the experts in VRAM are where a full context's keys and values go: they leave
as it fills, a buffer's one every 1728 positions, and 1914 stay".

```
python -I lab/logparts.py --bands 16384,100000,200000 C/code-2026-12-05-256k.log
```

| ms a written token, by the prompt's length | under 16k | 16k-100k | 100k-200k | 200k and more |
|---|---|---|---|---|
| tokens written | 16,951 | 115,211 | 83,577 | 53,955 |
| written tok/s | 130.60 | 123.24 | 119.92 | 108.63 |
| ms a token by the request lines | 7.66 | 8.11 | 8.34 | 9.21 |
| GPU: layers up to their picks | 3.40 | 3.62 | 3.51 | 3.72 |
| GPU: shared and VRAM experts | 1.38 | 1.40 | 1.26 | 1.24 |
| GPU: idle until the CPU's sums | 0.53 | 0.55 | 1.12 | 1.67 |
| CPU: the experts that are there | 0.76 | 1.05 | 1.71 | 2.33 |

(`--bands` is new on this page; the script's other groups are as they were, and `results/qwen4-35b.md`,
"What a long context costs a token", has the same session in them.) The layers up to their picks grow by
0.32 ms from the first band to the last: the indexer scores every block there is. The rest of the growth is
the experts the keys pushed out of VRAM: the CPU computes three times as long, and the GPU waits for it. In
a controlled pair at 120,000 positions (the same page), 16-bit keys wrote 89.47 tok/s with VRAM serving
95.1% of the picks where 32-bit keys wrote 80.06 with 87.9%. And `kbench step` with the 35B's shapes
(`KBENCH_MODEL=35b kbench step POS 1 5`, all ten sparse layers) gives the indexer's scores 0.055, 0.427 and
0.695 ms at positions 1,000, 131,072 and 250,000 (its pooled keys read at 393 and 461 GB/s), its select
0.056, 0.272 and 0.270, the attention 0.283, 0.535 and 0.485: the kernels grow little. VRAM's room is the
lever.

## The choices written down

`KEYHOLE_CHOICES=FILE` (engine/src/qwen4/choices.rs, off unless set) writes, for every run of the model (a
written token's step, a pass's checking run, a prompt's short run or piece) and every sparse-attention layer,
the blocks the indexer chose at each of the run's positions past its budget. The choice is copied out of the
one buffer every layer's select writes, right after the layer's runs, into memory the CPU reads once the run
is done; nothing the model computes reads it. A pass's checking run goes in one piece while it is set. The
head's own layer is not written. The file's layout is in the module's documentation; `lab/kvcache.py` reads
it.

The bits do not move, and a step and a batch write the same choices (one job, the gate's own command three
times):

```
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-qa-k8.bin --vram-gb 9 --top-k 8 --still
KEYHOLE_CHOICES=gate-step.bin   (the same)
KEYHOLE_CHOICES=gate-batch.bin  (the same) --batch 49
```

All three: "all 1960 picks of 8 experts are the same", KL −2.7e-9, the hash `ab9d8fa397960c8b` of
`results/qwen4-35b.md`. The two files hold the same choices for the 38 positions of each of the ten layers
past the budget of 2 blocks (read back with `kvcache.read`: equal arrays). The unit tests: every line "0
failed" (150 passed).

## The runs

The 4-bit-experts file (`MQ4E`, `results/qwen4-35b.md`), the first N tokens of the 120,000 of that page's
16-bit record (`p120k.bin`: this repository's docs and the engine's source), a context of 131,072, 16-bit
keys, the most likely token, one run each (2026-12-05):

```
head -c $((4 * N)) p120k.bin > pN.bin
KEYHOLE_CHOICES=choices-N.bin KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin pN.bin --tokens W --ctx 131072 --ram-gb 16 --batch 1024
# with the head: KEYHOLE_HEAD_LIST=65536 and --head $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

| N, W | head | loaded | experts in VRAM | the prompt read | written | the file |
|---|---|---|---|---|---|---|
| 32,000, 250 | no | 17.3 s | 6,226 | 757.9 tok/s | 86.78 tok/s | 309 MB |
| 64,000, 400 | no | 10.2 s | 6,224 | 747.0 tok/s | 91.91 tok/s | 638 MB |
| 100,000, 400 | no | 10.4 s | 6,217 | 738.5 tok/s | 90.63 tok/s | 1,007 MB |
| 90,000, 400 | the 4-bit head | 12.8 s | 5,438 | 660.0 tok/s | 115.03 tok/s in 249 passes (110 with no draft; 109, 28 and 2 with 1, 2 and 3) | 905 MB |

The same file read 120,000 tokens at 714.1 tok/s without the switch (`results/qwen4-35b.md`); no pair was
run, so what the switch costs a read is not measured, beyond being small.

## How the choices repeat

```
python -I lab/kvcache.py choices-N.bin --repeat
```

A layer a written run (a step, or a checking run's positions together), averaged over the runs and the ten
layers:

| written after | blocks a run | chosen by the run before | by one of the 8 before | of the 64 before | ever before | starting within the last 2,048 positions | 8,192 | 32,768 | blocks never chosen before, a run |
|---|---|---|---|---|---|---|---|---|---|
| 32,000 | 512 | 61.3% | 83.6% | 94.3% | 100.0% | 31.3% | 53.8% | 100.0% | 0.25 |
| 64,000 | 512 | 50.7% | 76.9% | 91.9% | 100.0% | 21.9% | 47.2% | 76.0% | 0.25 |
| 100,000 | 512 | 54.1% | 78.1% | 91.5% | 100.0% | 23.0% | 29.6% | 49.1% | 0.25 |
| 90,000, the head | 657.5 | 56.0% | 78.4% | 91.9% | 99.9% | 30.4% | 45.0% | 55.4% | 0.40 |

A prompt's pieces of 1,024: the blocks their positions chose together, a layer (mean, and the most):

| pieces | 1 position | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|---|
| 28, up to position 32,000 | 512 | 1,579 (3,209) | 2,527 (5,540) | 3,549 (7,017) | 4,274 (7,763) |
| 59, up to 64,000 | 512 | 1,830 (3,716) | 3,256 (7,838) | 5,133 (11,020) | 6,837 (14,011) |
| 94, up to 100,000 | 512 | 1,998 (4,076) | 3,807 (9,196) | 6,533 (15,846) | 9,566 (21,323) |

What this says: a written token reaches far back (half of its blocks lie more than 32,768 positions
behind at 100,000), but mostly to blocks chosen lately; and a piece's positions together touch much of
the context, more than any cache would hold at once.

## The replay

`lab/kvcache.py` replays each layer on its own: VRAM holds the R positions before a run and the run's own (R
= 8,192 here), and a cache of B old blocks; a run needs every old block its positions chose, and those the
cache does not hold are misses, read from RAM and then held. Before each run the cache gives up what is over
B by its rule: `lru` (the blocks used least lately), `fifo` (those that came in first: the simplest rule on
the GPU), `worth` (the rule RAM keeps experts by, `(1 + count)^2 / (1 + positions since the last use)`, the
count halving in 400 positions), `min` (Belady's: the furthest next use; a bound no rule reaches). A block is
16,384 bytes in 32 bits, 8,192 in 16. The runs are replayed in order, the prompt's pieces first, so the
written tokens start with the cache the prompt left.

```
python -I lab/kvcache.py choices-N.bin --ring 8192 --blocks 2048,4096,8192,16384 --policies lru,fifo,worth,min
```

Misses a layer a written run (the old blocks it needs, a layer: 236.6, 270.2, 360.4 and 365.8 in the four
runs):

| written after | B = 2,048 blocks: lru, worth, min | 4,096 | 8,192 | 16,384 |
|---|---|---|---|---|
| 32,000 | 19.13, 16.06, 7.73 | 3.17, 2.24, 0.88 | 0.41, 0, 0 | 0.41, 0, 0 |
| 64,000 | 65.09, 82.08, 32.66 | 32.20, 38.54, 12.99 | 9.02, 9.65, 3.48 | 0.55, 0, 0 |
| 100,000 | 68.70, 86.23, 37.00 | 38.91, 44.50, 18.34 | 20.48, 17.18, 7.93 | 4.28, 3.45, 0.77 |
| 90,000, the head (a run: 1.6 tokens) | 97.23, 121.63, 51.43 | 59.72, 68.20, 23.03 | 27.00, 26.92, 8.60 | 3.22, 2.85, 0.63 |

- `fifo` misses 16 to 111% more than `lru` in the three runs without the head (at 100,000: 83.0, 48.0, 24.0
  and 8.8).
- At 100,000 with `lru`, the misses a layer a token have a 99th percentile of 302, 209, 131 and 37, and at
  most 434, 318, 201 and 108; the share of (token, layer) with no miss is 0.1, 1.2, 4.5 and 28.3%. Over the
  400 tokens, in windows of 50, they do not fall: at B = 8,192 they are 27.9, 12.4, 21.0, 17.7, 20.4, 24.4,
  18.1, 21.9 (`--blocks 8192 --policies lru --windows 50`).
- Bytes a written token (`lru`, ten layers): at 100,000, 3.19, 1.68 and 0.35 MB in 16 bits for B = 4,096,
  8,192 and 16,384 (twice that in 32); at 64,000, 2.64, 0.74 and 0.05 MB.
- A ring of 2,048 positions in place of 8,192: 23.43 misses for 20.48 at 100,000 and B = 8,192 (`--ring
  2048`).
- Pieces at 100,000 (`lru`, 7,239 old blocks a layer a piece): 4,330, 2,322 and 507 misses a layer for B =
  4,096, 8,192 and 16,384: 355, 190 and 42 MB a piece in 16 bits.

Read together: the misses follow the share of the old context the cache holds, and fall steeply once it holds
most of it (32,000 with B = 4,096: 3.2; 100,000 with B = 16,384: 4.3), but a context several times the cache
misses some tens of blocks a layer a token, and keeps doing so. Belady's rule shows a better rule than least
used lately could miss 2.6 times less (20.48 against 7.93 at 100,000).

## What a miss costs

`kbench hostgather` (`engine/src/bin/kbench/kvroom.rs`): a kernel copies blocks of 16 KB from memory in RAM
that it binds (`Gpu::host_storage`) into a cache in VRAM, a workgroup a block; on the GPU's clock, 15 runs:

```
bash rig.sh WHO 30 engine/target/release/kbench.exe hostgather 15
```

| blocks | MB | from RAM, median µs | GB/s | from VRAM, median µs |
|---|---|---|---|---|
| 1 | 0.02 | 3.3 | 5.0 | 2.5 |
| 16 | 0.26 | 11.8 | 22.3 | 2.6 |
| 64 | 1.05 | 39.5 | 26.6 | 3.0 |
| 128 | 2.10 | 76.0 | 27.6 | 5.2 |
| 256 | 4.19 | 151.7 | 27.7 | 7.0 |
| 512 | 8.39 | 295.6 | 28.4 | 15.4 |
| 1,024 | 16.78 | 589.2 | 28.5 | 28.9 |
| 2,048 | 33.55 | 1,172.0 | 28.6 | 69.6 |

Twelve dispatches in one pass, as a token of Flash-Next's twelve layers would ask: 16 blocks a layer 128.1
µs (24.6 GB/s), 64 a layer 458.0, 128 894.2, 170 1,181.9. "0 of 8388608 words copied from RAM differ from
the source." So a layer with m misses of 16 KB waits about 2.7 + 0.575 m µs (3.3 µs for one, 39.5 for 64);
16-bit blocks of 8 KB are taken at the same rate, 0.29 µs a block (not measured at that size).

At 100,000 positions with B = 8,192 (`lru`): 95.5% of (token, layer) have misses, 20.48 on average, so a
written token waits 10 × (0.955 × 2.7 + 20.48 × 0.29) = 85 µs in 16 bits and 144 µs in 32.

## The design

### Where the keys and values live

- **RAM: a pool of every position**, a buffer of keys and one of values a sparse layer, as the kernels file
  them: 1 KB and 1 KB a position a layer in 16 bits, twice that in 32. Qwen4-35B-A3B's ten layers take 20 KB
  a position in 16 bits (5.37 GB at 262,144), Flash-Next's twelve 24 KB (48 KB in 32 bits: 6.44 GB at
  131,072). The GPU reads it over the link, so it is memory Vulkan maps: `Gpu::host_storage` (host-visible,
  host-coherent, which `hostgather` reads at 28.5 GB/s), or the engine's own locked RAM imported into Vulkan
  (VK_EXT_external_memory_host; whether this card's driver offers it was not checked). The experts' RAM
  shrinks by the pool's size: the launchers' `--ram-gb` and the app's setting give the store that much less.
- **VRAM: a cache of slots**, in each sparse layer's two shared buffers where the keys and values are today:
  S slots of a block of four positions, then the experts. A block table a layer (a word for every block of
  the context: the slot that holds it, or none; 1 byte a position a layer) and a stamp a slot (the last run
  that used it). New blocks take free slots in order, so while the context is shorter than the slots (4 S
  positions, the cap) every block sits at its own place as today, the keys' room grows into the experts'
  slots as today (`make_room`), and nothing is ever read from RAM. Past the cap no expert leaves any more: a
  run's new blocks and its misses take the slots of the blocks used least lately, the blocks of the last R
  positions never leaving. The replay's R = 8,192 and B = 8,192 are S = 10,496 slots, a cap of 41,984
  positions: 86 MB a layer in 16 bits (172 in 32), 860 MB for the 35B's ten layers, the room of 480 experts.

### A sparse layer of a run

Today: the query and key products, `prep` (keys and values filed at their positions), the indexer's
`idx_in`, `idx_prep`, `idx_pool`, `idx_scores`, `idx_select`, then `attend_scores`, `attend`. With the scheme:

1. the indexer as today (its pooled keys stay in VRAM: every token scores every block);
2. **resolve** (new, a workgroup a layer): for every block the run's positions chose, its slot from the
   table, and for the run's own new blocks a slot; hits get the run's stamp; the misses and the new blocks
   take the slots of the least used lately (a selection over S stamps, like `idx_select`'s over scores, or
   in buckets of age); it writes the table, a list of misses with their slots and its length (an indirect
   dispatch's), and for every chosen block of every position the row it is at;
3. **gather** (new: `hostgather`'s kernel, keys and values): each miss's four positions from the pool into
   its slot, dispatched by the misses' count;
4. `prep`, moved here (its outputs are read by nothing before the attention; the indexer has its own keys):
   the run's keys and values filed at their slots' rows, and into the pool, written over the link (2 KB a
   position a layer in 16 bits);
5. `attend_scores` and `attend`, whose `place` now reads the rows `resolve` wrote where it read the chosen
   blocks' positions, and the table for the tail of the position's own block.

The numbers the attention reads and their order are the same, so are its sums: exact. The way that was
weighed and not chosen: the attention reading the misses through a table straight from RAM. `attend` reads a
key head's values once for each of its eight query heads, so the link would carry the values eight times, and
the link's microseconds would sit inside the attention's loops. And the CPU computing the old blocks' share
of the attention would put a hand-off before every sparse layer's attention.

### A prompt's pieces

A piece's positions together choose more blocks than a cache holds (21,323 at most at 100,000 positions).
The indexer runs on the whole piece as today; the attention runs in sub-runs of B/512 positions (16 for B =
8,192: their 16 x 512 chosen blocks at most always fit beside the slots of the last positions), each after
its own resolve and gather, each with its own `Pos` (a uniform a sub-run). At 100,000 positions a piece's gathers
carry some 190 MB in 16 bits (`lru`, B = 8,192): 6.7 ms of the link, plus 640 resolves and gathers of some
10 µs each, against a piece's 1.4 s: about 1%. A pair of pieces (`pairs.rs`) does each piece's layer as its
own run, as now.

### The drafting head

- **Its checking runs** are short runs (up to four positions, up to 2,048 chosen blocks): one resolve and
  gather a layer, as a step. At 90,000 positions they need 658 blocks a layer a run and miss 27.0 (`lru`, B
  = 8,192), 1.6 tokens a run.
- **Its own layer** keeps every position's keys and values in VRAM today (`cache_k`, `cache_v`: 2 KB a
  position in 16 bits) and every position's raw indexer key (512 bytes): 0.70 GB at 262,144, 2.8 GB at
  1,048,576. It is an attention layer of the same kernels, so it can take the same scheme (an eleventh
  pool and cache; its draft steps are runs of one position), and its raw keys can go into a ring as the
  model's layers' did (`k::raw_ring`). Until then it stays as it is.

### Going back, starting again

- **`rewind`** to a checkpoint at position c: the pool needs nothing (positions from c on are written again).
  The blocks from c/4 on lose their slots (the table's range cleared and their slots freed, by a small
  kernel or a write of the table); the next run's blocks take slots as new blocks do. Checkpoints hold no
  keys, as today.
- **A context that starts again at position 0** (`come_back`): every slot free, the table cleared; the
  experts come back as they do today.

### Both widths, both models

The pool, the slots and a gathered block are in the kernels' width (`KEYHOLE_KV16`: 8 KB a block; without it
16 KB); `k::kv16`'s swaps cover `prep`'s second store and `place`'s new read. Qwen4-35B-A3B has ten sparse
layers (20 shared buffers), Flash-Next twelve (24): the same code.

### The experts' budget

`open.rs` sizes each shared buffer for the cap's keys (or more) and its experts; the room the keys have not
reached is lent to experts as today, up to the cap; past the cap the keys' room does not grow. `layout.rs`'s
`reach` stops at the cap; `room.rs`'s `make_room` and `leaving` likewise ("N leave until the context reaches
the cap, M stay"). The load counts the block tables (1 byte a position a layer), the stamps and the lists in
VRAM, and gives the store `--ram-gb` less the pool.

### The files

- `engine/src/qwen4_kernels/attention.rs`: `prep` files at its slot's rows and into the pool; `place` reads
  rows. `engine/src/qwen4_kernels/kvram.rs` (new): `resolve`, `gather`.
- `engine/src/qwen4/open.rs`: the pools, tables, stamps, lists; the jobs of a sparse layer in their new order;
  the head's layer if it joins. `layout.rs`, `room.rs`: the cap.
- `engine/src/qwen4/batch.rs`, `pairs.rs`: a piece's attention in sub-runs. `step.rs`, `draft.rs`,
  `encode.rs`: nothing beyond the jobs (a step or a checking run is one sub-run).
- `engine/src/qwen4/keep.rs`: `rewind` frees the slots of the positions it takes back.
- `engine/src/gpu.rs`: the pool's memory. `app/settings.mjs`, `chat.sh`: the RAM setting less the pool.
- A switch at first (off unless set), and a gate that makes the cache miss: the budget-of-8 files with a cap
  of a few slots must give their hashes (`ab9d8fa397960c8b` for Qwen4-35B-A3B, `0887f49479e0968f` for
  Flash-Next), and a long run with `--save` and `--follow`, the pool against the keys in VRAM, the same
  tokens at KL 0.

## What it would cost and buy

Qwen4-35B-A3B, 16-bit keys, S = 10,496 slots (R = 8,192, B = 8,192): VRAM 860 MB for the cap, and the
pool's RAM.

**A written token's cost**: the gather by `hostgather`'s rates (above) and the misses of the replay;
`resolve` is not built, and by its work (a workgroup over 512 to 2,048 chosen blocks and 10,496 stamps) it is
taken as 5 to 15 µs a layer; two more dispatches a layer some 2 µs.

| context | misses a layer a token | the gather, ms a token | resolve and dispatches | in all |
|---|---|---|---|---|
| 100,000 (replayed) | 20.5 | 0.085 | 0.07 to 0.17 | 0.15 to 0.25 ms |
| 262,144 (not replayed) | 45 to 95 | 0.16 to 0.30 | 0.07 to 0.17 | 0.25 to 0.45 ms |

The 262,144 row is an extrapolation, not a measurement: there the cache would hold 13% of the old blocks
(63,488 a layer), and the replay's runs at a similar share (100,000 with B = 2,048 and 4,096; 64,000 with
2,048) missed 11 to 24% of the 360 to 400 old blocks a token needs. With no cache at all every old block
would come over (some 400 a layer, 1.2 ms a token in 16 bits): the cache is what makes this cheap.

**Experts in VRAM at a full context** (the load's experts less those the keys reach: today a buffer's one
every 1,728 positions, 20 buffers; with the cap, 24 slots a buffer at most). With the head: the session's
load at 262,144 (4,934) and the run's at 131,072 (5,438); without it, the runs' 6,226 at 131,072; the other
loads by the VRAM their context adds (pooled keys, the scores' buffer, the rotary table, the head's cache):

| context | with the head: today, with the scheme | without the head: today, with the scheme |
|---|---|---|
| 65,536 | about 4,890, 5,150 (+260) | about 5,580, 5,840 (+260) |
| 131,072 | 3,938 (the load's line), 4,958 (+1,020) | 4,726 (the load's line), 5,746 (+1,020) |
| 262,144 | 1,914 (the session's line), 4,454 (+2,540) | about 3,016, 5,556 (+2,540) |

The RAM: at 262,144 the pool takes 5.37 GB; the experts VRAM does not hold (5,786 with the head) take 10.2 GB:
15.6 GB in all, within today's 16 GB, so every expert stays in memory.

**Written tok/s**, by the session's parts: the scheme gives back what the experts that left cost (the GPU's
idle until the CPU's sums falls to its value under 100k, 0.55 ms, and the shared and VRAM experts rise to
1.40 as more picks are VRAM's), and adds its own cost:

| band | today | given back | the scheme's cost | then |
|---|---|---|---|---|
| under 16k | 130.60 tok/s, 7.66 ms | nothing (under the cap) | none | 130.6 |
| 16k-100k | 123.24, 8.11 | little: the cap is 41,984 | 0 to 0.15 | about 123 |
| 100k-200k | 119.92, 8.34 | 0.57 − 0.14 = 0.43 ms | 0.15 to 0.30 | 8.06 to 8.21 ms: 122 to 124 tok/s |
| 200k and more | 108.63, 9.21 | 1.12 − 0.16 = 0.96 ms | 0.25 to 0.45 | 8.50 to 8.70 ms: 115 to 118 tok/s |
| the session | 119.43 | | | 121.5 to 122.8 (+1.7 to 2.8%) |

The bands hold different work (the 16k-100k band's layers up to their picks are 0.2 ms slower than the 100k-
200k band's), so these are estimates of size, not predictions to the decimal.

## Longer contexts: 524,288 and 1,048,576

Qwen4-35B-A3B's header gives a context of 1,048,576; the engine offers at most 262,144 today. With the old
keys in RAM, what each would take (the cap's VRAM as above; the PC's 32 GB less some 12 GB that the rest of
the PC used in a session, less some 2 GB of the engine's own beside the experts, leaves about 18 GB for the
pool and the experts):

| | 262,144 | 524,288 | 1,048,576 |
|---|---|---|---|
| the pool in RAM, 16 bits and 32 | 5.37 and 10.74 GB | 10.74 and 21.47 GB | 21.47 and 42.95 GB |
| VRAM that grows with the context: the indexer's pooled keys (1,280 bytes a position), the scores' buffer at batches of 1,024 (1,024 bytes), the rotary table (256 bytes) | 0.34 + 0.27 + 0.07 GB | 0.67 + 0.54 + 0.13 GB | 1.34 + 1.07 + 0.27 GB |
| the head's own cache, as it is today | 0.70 GB | 1.41 GB | 2.82 GB |
| experts in VRAM at a full context, without the head and with it | about 5,560 and 4,450 | about 5,180 and 3,680 | about 4,420 and 2,120 |
| RAM left for experts (16 bits) | 12.6 GB: 7,130 | 7.3 GB: 4,100 | none: the pool alone is more than 18 GB |
| experts in neither, without the head and with it | none | about 960 and 2,460 | does not fit |
| the indexer's pooled keys read a written token, at the 460 GB/s of `kbench step` at 250,000 positions (0.32 GB in 0.695 ms) | 0.73 ms | 1.46 ms | 2.92 ms |

Plainly:

- **262,144 fits**, in 16 bits, with every expert in memory, at the speeds of the table above (115 to 118
  tok/s at a full context with the head). In 32 bits the pool is 10.7 GB, the experts' RAM about 7 GB, and
  1,000 to 2,500 experts would be left to the drive: not worth it.
- **524,288 fits in 16 bits only**, with 960 (no head) to 2,460 (with the head, as it is today) experts left
  to the drive, the indexer at 1.5 ms a token, and misses above 262,144's. By arithmetic, not measured: a
  token of some 8.6 ms at 262,144, plus 0.7 ms of indexer, 0.1 to 0.2 of misses, and the drive's waits for
  the experts in neither (if they are 0.5 to 2% of the picks, 1.6 to 6.4 a token of 320, each a wait of some
  0.5 ms: 0.8 to 3.2 ms): 10 to 13 ms, 75 to 100 tok/s in exact mode. The head's layer would have to join
  the scheme (its cache 1.4 GB in VRAM), and the scores' buffer should then be made for 64 positions of a
  batch at a time (`results/qwen-kernels.md`, "If old positions are to cost less VRAM": 16 times less).
- **1,048,576 does not fit** this PC in either width: the pool alone is 21.5 GB in 16 bits and 43 GB in 32,
  more than the 32 GB leave beside the rest; and the indexer alone would read 1.34 GB a token (2.9 ms).

### Past 262,144 in the engine (2026-12-11; run on the RX 9070 XT)

Read in the code before a single run past 262,144 positions, four things stood in the way:

- **naga panicked at 524,288.** `wgpu` 24 fills a kernel's `override`s with naga's `process_overrides`,
  which replaces each array sized by one with its constant length and asserts that no type of that length
  is in the kernel already (`UniqueArena::replace`). The indexer's choice sized its bitmap of a row's
  blocks by `ROW / 32` and `resolve` its bitmap of the context's blocks by `WORDS`: at a context of
  524,288 both come to 4,096 words, the length of each kernel's `hist`, and the load stopped in a panic at
  the first pipeline (main on the card: `assertion failed: added && index == self.set.len() - 1`, exit
  101). The indexer's choice now sizes its one array in the source (`k::idx_select_rows`), and past
  262,144 so does `resolve` (`k::resolve_words`; qwen4/kvram.rs `resolve_source`). `qwen4::kvram::tests`
  runs `resolve` as it was into the panic at 524,288 and both kernels through naga at 4,096 to 2,097,152
  positions.
- **Workgroup memory over what the card gives.** The RX 9070 XT's driver gives 32,768 bytes
  (`maxComputeSharedMemorySize`, vulkaninfo, driver 32.0.32029.2010). The indexer's choice took 36,912
  bytes and a bit a block of the row more (by naga's layout): 41,008 at 131,072, 45,104 at 262,144,
  53,296 at 524,288, over that at every context, though it ran. Its first round's 4,096 bins, the bitmap,
  and the bin's kept scores and their blocks (CAP 2,048 each) had an array each; they are now one array
  of 7,136 words, as none of them is used beside the first round's bins, and the bitmap is cleared once
  that round is done: **32,688 bytes at every context up to some 780,000 positions.** The kept scores
  take what the bitmap leaves: CAP stays 2,048 up to some 258,000 positions, 2,032 at 262,144, 1,008 at
  524,288, and a bin of more scores than that takes the way that reads the scores again, as one of more
  than CAP always did. The same blocks are chosen, in the same order. `resolve` past 262,144 shares
  its bitmap with its histogram of the slots' ranks, which it uses only after the last read of the
  bitmap: 20,576 bytes at 262,148 to 524,288 for some 36.9 KB (up to 262,144 it is as it was, 28,768
  bytes there). The load measures both kernels with naga against `max_compute_workgroup_storage_size`
  past 262,144, and a layer's pool buffer against the largest the card binds, and stops with the
  largest context that fits (`long_check`): on a 32 KB card some 780,000 positions, by the indexer's choice.
- **The switch had to be asked for.** Every position's keys and values in VRAM take 10.7 GB at 524,288 in
  16 bits: more than the card beside the model. Past 262,144 `KEYHOLE_KVRAM` is on unless 0; the RAM
  check (`ram_left`) names the largest context whose pool leaves the experts any RAM. A context past
  the model file's header (1,048,576) is said at the load, not refused.

**The same choice, and its time** (`kbench indexer 131000 15`: the choice against the CPU's on the new
scores, with CAP 64, and on six shapes of scores, all four runs "ALL THE SAME"; then us for 12 layers,
each after 256 MiB of other reads, medians of 15 rounds), main and this build in turn:

| run of | main | this build | this build | main |
|---|---|---|---|---|
| 1 | 227.8 | 242.2 | 236.5 | 241.2 |
| 4 | 260.1 | 237.1 | 257.6 | 259.2 |
| 8 | 235.1 | 263.2 | 241.0 | 465.4 (a run disturbed by another program) |

About 20 us a layer either way, 0.19 to 0.20 ms a written token over Qwen4-35B-A3B's ten sparse layers.
A first form that kept a list of the chosen blocks in place of the bitmap, sorted, took 26 to 32 us a
layer (the list's one counter and the sort); one that always wrote the chosen blocks by reading the
scores again, 28 to 30. Neither was kept.

**524,288 on the card.** UD-IQ4_XS, `KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0
KEYHOLE_TABLE=1 $E run $MUX $C4/warm-wiki-1200.bin PROMPT --tokens 64 --ctx N --ram-gb 16`, PROMPT
17,814 tokens of this repository's text, `KEYHOLE_KVRAM=1` at 262,144 (past it the default):

- With the hot set pinned and pieces under the scratch's 512 (`--batch 256 --still --vram-gb 6`, 3,521
  experts in VRAM in every run), in one job: main at 262,144 twice, this build at 262,144 once and at
  524,288 twice: **every run the same text** (the `written:` line's md5 `8b7724aa4fb1`). At 524,288 VRAM
  held 11.26 GB of a budget of 13.57, the pool in RAM 9.06 GB, RAM room for 4,043 experts (7,172 at
  262,144), and the drive served 0.8% of the picks (0.1%).
- As the app loads (no pin, batches of 1,024): this build at 524,288 loaded and wrote 73.57 and 76.18 tok/s
  (the prompt at 1,196 and 1,017 tok/s), 4,237 and 4,182 experts in VRAM; at 262,144 89.25 and 91.42,
  main 98.47. A read of 17,814 tokens in pieces of 1,024 does not repeat to the bit (`docs/limits.md`):
  the five runs that loaded gave four texts; one of 524,288's two was a 262,144 run's of the same job
  (`8b7724aa4fb1`), the other the text the build before wrote at 262,144 the night before (`0626fcce3d4a`).
- With the cache in use (`KEYHOLE_KVRAM_SLOTS=4096`, 16,384 positions of rows, the same pinned load, 32
  tokens written), so that `resolve` ran at every sparse layer of 244 runs: main at 262,144, this build at
  262,144 (`resolve` as it was) and at 524,288 twice (its histogram in its bitmap): **every run the same
  text** (`1af950faf66a`) and the same `KEYHOLE_KVRAM since the load` line (blocks found in the cache
  1,053.6 a layer a run, read from RAM 1.56, written to RAM 3.06, new 1.50, 0 faults; the pools 5.03 GB at
  262,144, 10.40 GB at 524,288).
- `cargo test --release` on the card: 191 passed, 0 failed.
- **A prompt of 300,000 tokens at 524,288** (the same command, PROMPT the first 300,000 tokens of this
  repository's results, docs and engine sources, `--tokens 128`, no pin, the switch on by itself):
  loaded, read the prompt in 402.3 s (745.6 tok/s) and wrote 128 tokens at 42.11 tok/s, exit 0. The cache
  was put in use once and stayed in use for all 5,772 runs: blocks found in the cache 3,759.0 a layer a
  run, read from RAM 464.90 (3,808.5 KB of keys and values), written to RAM 474.35, new 9.45; 0 faults;
  the pools 9.06 GB. No text to compare it with: main cannot load 524,288, and 262,144 does not hold the
  prompt.

**On the reference PC** (2026-12-12; this build against main at 0.1.10, in one sitting). The RX 7900 GRE's
driver (2.0.416) gives 32,768 bytes of workgroup memory too (`maxComputeSharedMemorySize`, `vulkaninfo`), so
main's indexer's choice took more than it gives there as well, and ran.

- main at 524,288 (UD-IQ4_XS, the code prompt): the same panic, exit 101.
- The gates print their hashes: UD-IQ4_XS `ccedd55e2892fec9` and UD-Q4_K_M `60a33d67c58763ac` (batches of 46),
  the 4-bit-experts file `7b1ae35bde8da98a` (moving: `8186ed5c33755dce`), Flash-Next `f6619eb5c28cdb77`, the
  tokenizer 329 of 329, the chat format 27 of 27. The budget of 8, where the indexer's choice runs, in a step
  and in a batch of 49: Flash-Next `0887f49479e0968f`, Qwen4-35B-A3B's 8-bit file `ab9d8fa397960c8b`; with
  `KEYHOLE_KVRAM=1` and 4 or 6 slots the same two, and going back to 40 with the head `9aef1ff30e0ac980` (the
  same bits at 9 of 9 rows). `kbench rewrites`: the same bits. `cargo test --release`: 225 passed, 0 failed.
- `kbench indexer 131000 7` and `kbench indexer 250000 7`: "ALL THE SAME" with both programs. The choice, us
  for 12 layers in runs of 1, 4 and 8: at 131,000, 179.2, 183.1, 182.4 for main's 176.8, 180.5, 179.6; at
  250,000, 233.9, 236.7, 240.6 for main's 231.5, 233.8, 237.4. Some 1.3% more, 0.2 us a layer.
- UD-Q5_K_M at 262,144 as the app loads it, a prompt of 100,000 tokens (`p100k.bin`,
  [vs-llamacpp.md](vs-llamacpp.md)) and 256 tokens written: **the same text** (the `written:` line's
  sha256 `94ad67389f15`); read at 1,375.94 tok/s for main's 1,369.98, written at 129.05 for 126.55.
- The speed of record (the code reply, 3,000 tokens, UD-IQ4_XS as the app runs it, `KEYHOLE_TIMES=1`):
  247.78 and 246.32 tok/s for main's 246.48 and 247.43 in turn, the same text.
- **524,288**, UD-IQ4_XS, the switch on by itself (`KEYHOLE_KVRAM` not set), a prompt of the first 280,000
  tokens of this repository's text, 128 tokens written: loaded (4,261 experts in VRAM, room for 4,043 in RAM),
  read the prompt in 209.3 s (1,337.90 tok/s) and wrote at 120.98 tok/s, exit 0. The cache was put in use
  once and stayed in use for all 5,175 runs: blocks found in it 3,494.0 a layer a run, read from RAM 255.96,
  written to RAM 265.53, new 9.58; 0 faults; the pools 9.06 GB.

The runs' command: `KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1
KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1
KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 $E run MODEL $C4/warm-wiki-1200.bin PROMPT --tokens N --ctx N --ram-gb 16 --head
$HEAD4Q --draft 8` (pieces of 2,048; at 524,288 without `KEYHOLE_KVRAM=1`). The speed of record: the same
without `KEYHOLE_KV16` and `KEYHOLE_KVRAM`, with `KEYHOLE_TURNS=1 KEYHOLE_TIMES=1`, on
`engine/fixtures/qwen-code-prompt.bin` with `--tokens 3000 --ctx 32768`.

**A session in the app at 524,288** (2026-12-12, UD-IQ4_XS, exact, Claude Code through the app; the log's request
lines). The load held 4,941 experts in VRAM (3,961 once the cache fills), and the RAM set, 20 GB, gave the pools their
9.06 GB and room for 6,374 more: 10,335, every expert. 147 requests, prompts up to 388,292 tokens, no error line; the
cache in use for 59,886 runs, 0 faults. Written: 161,824 tokens at 162.6 tok/s; 178.5 under 131,072 (19 requests),
167.6 from 131,072 to 262,144 (50), **157.6 from 262,144 to 388,292** (78). Read: 227,908 tokens at 1,083 tok/s;
1,273 under 131,072, 1,024 from 131,072 to 262,144, 809 past 262,144. The app's figure for this file at 524,288 is 21 GB
(app/fit.mjs).

**The drafting head past 262,144, on the RX 9070 XT** (2026-12-12; `bfb8c2c`, whose engine is main's at
`8f1c8f4` but for `--foresight`). The runs above with the head (the reference PC's) had no run without it beside
them, and none checked that the drafts a pass takes back leave the cache's blocks as they were. Each long prompt
was read once without the head and kept (`--save`), then followed (`--follow`) with the head and, for how far two
loads differ, without it, in one sitting; the most likely token, 524,288, the switch on by itself:

| prompt, tokens written | the head | read | written | drafts kept of made (tokens a pass) | against the kept run: the same most likely token, KL | experts in VRAM |
|---|---|---|---|---|---|---|
| 261,888, 512 (past 262,144 at the 257th) | kept, without | 1,035.47 | 46.51 | | | 4,573 |
| | with | 829.43 | 52.14 | 271 of 347 (2.12) | 506 of 511, 1.79e-3 | 3,467 |
| | without | 1,247.83 | 62.13 | | 509 of 511, 1.15e-3 | 4,532 |
| 300,000, 128 | kept, without | 1,129.84 | 60.56 | | | 4,586 |
| | with | 936.90 | 66.62 | 55 of 66 (1.75) | 121 of 127, 9.85e-3 | 3,553 |
| | without | 1,158.37 | 68.96 | | 119 of 127, 5.47e-3 | 4,618 |

- With the head the reply is as far from the kept one as a second load without it: a read this long does not
  repeat to the bit from load to load (`docs/limits.md`), and nothing points at the blocks taken back. Not to the
  bit: a pinned load that holds such a prompt was not run.
- Every run exit 0, no panic and no line from naga or the driver; the cache put in use once and in use to the
  end, 0 faults, the pools 9.06 GB.
- The head read the prompts some 20% slower: its runs over the prompt, and 1,033 to 1,106 experts fewer in VRAM.
  Written tok/s here keep every token's logits (`--save`, `--follow`), slower than the app's way; past 262,144
  the head kept 1.75 to 2.12 tokens a pass.
- Windows' counters, every 2 s: the engine's VRAM at most 13.43 GB with the head and 13.26 without; its memory
  shared with the GPU 15.49 GB with the head at both prompts and 9.89 without (the pools 9.06). The 5.6 GB more
  is the scratch taking the expert store's RAM (`direct.rs`), not new memory: `Direct::begin` imports the RAM the
  experts already lie in, in pieces of a GiB, and the GPU lays the scratch's experts out from it. The engine takes
  it only where fewer than a third of the experts are in VRAM (`few`: under 3,414 of 40 × 256). With the head
  2,507 and 2,593 stay in VRAM once a full context's keys and values have taken their 960; without it 3,572 and
  3,658. `KEYHOLE_TIMES` printed, in both runs with the head and in neither without it, `the scratch: the GPU took
  5.4 GB of the store's RAM in 5 pieces in 3.54 s, from the read at position 4096, beside it; the process's VRAM
  +1 MB since; all of it laid out from RAM from position 8192` (the 300,000-token prompt: 3.37 s, from 12288, laid
  out from 16384), before the cache was in use (from position 81,920 in every run). Not measured: that Windows'
  counter of memory shared with the GPU counts the imported pieces again, beside the store's own RAM; and where the
  rest of the 5.6 GB goes (five GiB is 5.37 GB).
- At 32,768 on the code prompt (600 tokens, as the app runs it, without and with the head in turn): the same text
  in all four runs, 75.09 and 84.81 tok/s without the head, 111.66 and 119.58 with it, 333 drafts kept of 421
  (2.25 tokens a pass); and pinned (`--batch 256 --still --vram-gb 6`, 300 tokens) the same text, 37.34 and 53.17.
- Other programs held some 3.6 GB of the card's VRAM throughout.

The runs' command: `KEYHOLE_KV16=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_TIMES=1 KEYHOLE_BAR=0 KEYHOLE_TABLE=1
KEYHOLE_HEAD_LIST=65536 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5
KEYHOLE_FEW=1 $E run $MUX $C4/warm-wiki-1200.bin PROMPT --tokens N --ctx 524288 --ram-gb 16 [--head $HEAD4Q --draft 8]
--save KEPT | --follow KEPT`; PROMPT the first 261,888 or 300,000 tokens of the 300,000-token run's. At 32,768 the
same without `KEYHOLE_KV16`, with `KEYHOLE_SPARE_GB=1.2`, on `engine/fixtures/qwen-code-prompt.bin`.

Not checked: the text of a prompt that fills 524,288 against another build's; the head's own layer (1.41 GB in VRAM at 524,288) and the scores' buffer (0.54 GB at
batches of 1,024), which still grow with the context; Flash-Next; a 48 KB or 64 KB card.

## Qwen3.8-Flash-Next

Twelve sparse layers, 32-bit keys by default: 48 KB a position (24 KB in 16 bits); an expert of 2,764,800
bytes is a shared buffer's slot every 1,350 positions (2,700 in 16 bits), 24 buffers. At a full 131,072
today VRAM holds 1,142 experts of the load's 3,470 (`docs/architecture.md`); with a cap of 41,984 positions it
would hold some 2,724 (+1,582), and in 16 bits 3,097 where it holds 2,305 (+792). But the pool, 6.44 GB in 32
bits and 3.22 in 16, comes out of the 24 GB that hold 8,642 of its 24,576 experts: 2,330 and 1,165 fewer in
RAM, and those are read from the drive when picked (0.23 + 0.47 n ms a layer for n of them, exact). The
scheme moves experts from RAM to VRAM for this model, it does not add any; whether the VRAM's share is worth
the drive's reads is for a replay of recorded routing (as `lab/qkeep.py` and `lab/qhot.py` replay it) to say
before anything is built for it. Its choices were not recorded: its prompts read at some 100 to 180 tok/s,
too slow to reach 100,000 positions in a job.

## Prior art

Searched on 2026-12-05 (the search's summaries only; the papers were not read), and `docs/prior-art.md`
holds nothing on it yet: keeping a sparse attention's keys and values in host memory with a GPU-side cache of
blocks is published work. RetroInfer keeps a GPU-side block cache of the KV cache, with the replacement done
asynchronously (https://arxiv.org/html/2505.02922v2); HGCA keeps recent blocks on the GPU and moves the
oldest to CPU memory, first in first out (https://arxiv.org/pdf/2507.03153); OasisKV prefetches sparse blocks
ahead of the decode (https://arxiv.org/pdf/2608.08097); HERALD retrieves KV blocks for block-diffusion models
by the CPU and the GPU together (https://arxiv.org/pdf/2606.21633). Nothing here is claimed new. What differs
is the setting: the model's own trained indexer chooses the blocks (DeepSeek's sparse attention,
`docs/prior-art.md`), the arithmetic stays exact, and the GPU resolves and gathers the misses inside the layer
with no CPU in the loop. OasisKV's lookahead prefetching is the kind of rule that "A better rule", below,
asks about.

## Built: KEYHOLE_KVRAM (2026-12-05)

The design above, built for Qwen4-35B-A3B behind `KEYHOLE_KVRAM=1` (off unless set), with the cache's
slots in `KEYHOLE_KVRAM_SLOTS` (10,496 unless set). The head's own layer keeps its cache as it is.

### The pool's memory, probed first

`KEYHOLE_KVRAM_PROBE=GB` (`run` only, off unless set): beside the loaded model, GB of RAM that kernels
read (`Gpu::host_storage`) in 20 buffers, written once by the CPU; then the GPU reads it in blocks of 8
KB (a block's keys and values in 16 bits) and 16 KB (in 32 bits), a list a layer in ten dispatches as a
token asks, timed on the GPU's clock as `kbench hostgather` times them; every block of the pool once; and
the words read back. At the load and again after the run, with the process's memory, the PC's and the
driver's heap in RAM. The 4-bit word's settings with its 4-bit head, 16-bit keys, a context of 131,072,
`--ram-gb` 16 less the pool:

```
KEYHOLE_KVRAM_PROBE=5.4 KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin p60k.bin --tokens 400 --ctx 131072 --ram-gb 10.6 --batch 1024 --head $HEAD4Q
KEYHOLE_KVRAM_PROBE=10.7 (the same) p40k.bin ... --ram-gb 5.3
```

(`HEAD4Q=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf`; `pN.bin`: the first N tokens of `p120k.bin`.)

| pool | made, written by the CPU | the heap in RAM: size, this process's budget, its use before the pool and with it | the PC's free RAM before the pool, with it, after the run |
|---|---|---|---|
| 5.40 GB | 0.78 s, 0.17 s | 16.96, 16.15; 0.60, 6.00 GB | 11.68, 6.27, 5.56 GB |
| 10.70 GB | 1.97 s, 0.33 s | 16.96, 16.15; 0.60, 11.30 GB | 16.98, 6.21, 5.31 GB |

| µs for ten layers' lists of m blocks (both pools, at the load and after the run, alike) | m = 1 | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|---|
| 8 KB blocks | 36.6 to 41.2 | 70.5 to 73.3 | 229.3 to 257.5 | 792.0 to 805.2 | 2,975.7 to 2,996.8 (28.1 GB/s) |
| 16 KB blocks | 54.0 to 61.5 | 141.2 to 190.2 | 423.4 to 442.9 | 1,521.3 to 1,532.7 | 5,898.0 to 5,916.0 (28.4 GB/s) |

Every block of the pool read once: 5.40 GB in 0.188 s and 10.70 GB in 0.373 s, 28.7 GB/s, the slowest of
the 20 buffers at 28.7 too, at the load and after the run: no part of either pool was moved out while the
engine read 60,000 and 40,000 tokens beside it (655.0 and 655.7 tok/s) and wrote 400 (135.6 and 166.5
tok/s). The words: 0 of 4,194,304 read back differ. VK_EXT_external_memory_host is offered (pointers
aligned to 4,096 bytes), but the pool in memory the driver gives works as measured, so an import of the
store's locked RAM was not built.

### What was built

`engine/src/qwen4/kvram.rs`, its kernels in `engine/src/qwen4_kernels/kvram.rs`, and small hooks where the
model loads (`open.rs`), makes room (`room.rs`), records a layer's run (`encode.rs`, `batch.rs`), goes back
(`keep.rs`) and reports (`commands.rs`). With the switch, each sparse-attention layer of a run does this:

1. The indexer chooses its blocks, as without the switch.
2. `resolve` (one workgroup) finds the blocks the run reads (the indexer's choices, every block while the
   attention is dense, and the run's own) in the layer's table, stamps those in the cache, and gives a slot
   to each of the others: an empty one first, then the one read least lately (ages in runs, up to 4,094).
3. `gather` (256 workgroups) reads the ones filed before from the pool in RAM into their slots.
4. `prep` files the run's keys and values at their slots' rows and at their positions in the pool.
5. The attention reads its rows through the table. A run of more positions than the cache always holds at
   once (`part`: 20 at the default cap) is attended in parts of that many, each part with its own `Pos`.

The keys' room in the layers' shared buffers stops at 4 × S positions (41,984 at the default S of 10,496),
so `make_room` moves no expert out for keys past that. The pool is memory the driver gives in RAM
(`Gpu::host_storage`); the experts' store gets `--ram-gb` less the pool. `rewind` and `reset` forget the
blocks from the position gone back to (`clear`). The drafting head's own layer keeps its keys in VRAM as
before. `KEYHOLE_KVRAM_SLOTS` sets S: at least the indexer's budget in blocks and 2 (514 at the file's
budget of 2,048 positions; 4 at the gates' budget of 8), under 65,536. `run` prints the caches' counts after
the prompt and at its end, `verify` and `back` at their end, for example:

```
  KEYHOLE_KVRAM since the load, a layer a run (3450 runs of 10 layers): blocks found in the cache 1829.3, read from RAM 10.52 (86.2 KB of keys and values), new 4.65; 0 runs found too few slots; the pools 2.68 GB
```

### The gates

On the final code (with the load of K-quant files, which came in the same day): `cargo test`, 152 passed and 0 failed.
Without the switch, the gates of `CONTRIBUTING.md` print what they printed before: Flash-Next's `verify
--still` `f6619eb5c28cdb77` and its budget of 8 `0887f49479e0968f`; Qwen4-35B-A3B's 4-bit file `verify
--still` `7b1ae35bde8da98a`, its 8-bit file's budget of 8 `ab9d8fa397960c8b` in a step and in a batch of 49,
and going back with the head `ef9e70d34fde17a3`, the same bits at 9 of 9 rows.

With the switch, the same commands with `KEYHOLE_KVRAM=1` before them; with `KEYHOLE_KVRAM_SLOTS=4` or `6`
the cache is made so small that blocks leave it and come back from RAM within the gate's 49 tokens (the
budget of 8 is the indexer's, `--top-k 8`: 2 blocks, so the attention is sparse from position 11 on):

| gate | slots | the cache, a layer a run: found, read from RAM, new | hash |
|---|---|---|---|
| Qwen4-35B-A3B, 8-bit file, budget of 8, a step | 4 | 2.2, 0.15, 0.27 | `ab9d8fa397960c8b` |
| the same, a batch of 49 | 4 | 2.2, 0.15, 0.27 | `ab9d8fa397960c8b` |
| the same, a step | 6 | 2.3, 0.04, 0.27 | `ab9d8fa397960c8b` |
| the same, a batch of 49 | 6 | 2.3, 0.04, 0.27 | `ab9d8fa397960c8b` |
| Qwen4-35B-A3B, 4-bit file, `--still` | 10,496 | 6.0, 0, 0.26 | `7b1ae35bde8da98a` |
| Flash-Next, budget of 8 | 6 | 2.3, 0.06, 0.27 | `0887f49479e0968f` |
| going back with the head | 10,496 | 10.1, 0, 0.73 | `ef9e70d34fde17a3`, the same bits at 9 of 9 rows |
| going back to 40 with the head, budget of 8, batches of 4 | 4 | 2.2, 0.28, 0.26 | `9aef1ff30e0ac980`, as without the switch; the same bits at 9 of 9 rows |

The last row's command, with and without the switch:

```
KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4 $E back $MQ4 $C4/warm-wiki-300.bin engine/fixtures/qwen-ref-code-tokens.bin \
  --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --top-k 8 --head $HEAD4
```

The gates hold the keys in 32 bits; the pair and the speed runs below in 16.

### 64,000 positions: keys in RAM against keys in VRAM

```
KEYHOLE_ROOM_X=1000 KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin p64k.bin --tokens 200 --ctx 131072 --batch 1024 --still --vram-gb 4 --ram-gb 16 --save keep.bin
KEYHOLE_KVRAM=1 (the same) ... --ram-gb 18.68435456 --follow keep.bin   # the store gets the same 16 GB: 18.68 less the pool's 2.68
```

The run with the switch, against the kept one, on the 199 tokens it wrote after the first: the same most likely
token at 199 (100.0%), KL 0. Its caches found 1,829.3 blocks a layer a run, read 10.52 from RAM (86.2 KB) and
filed 4.65 new, in 3,450 runs of 10 layers, and never found too few slots.

| 64,000 positions, 16-bit keys | keys in VRAM | keys in RAM |
|---|---|---|
| VRAM used at the load | 10.14 GB | 8.34 GB |
| the prompt | 659.11 tok/s | 665.95 tok/s |
| written (200 tokens) | 69.78 tok/s | 69.41 tok/s |
| ms a token on the card's clock: the layers up to their picks | 3.93 | 4.18 |
| their shared and VRAM experts | 1.26 | 1.23 |
| idle until the CPU's sums | 6.62 | 6.51 |
| the output | 1.00 | 1.00 |

Both runs hold the keys' room for the whole context from the load (`KEYHOLE_ROOM_X=1000`) and the same
experts in VRAM (`--vram-gb 4`, `--still`). Without that, the two runs place the experts in VRAM differently
(with the switch the keys take less room at the load and stop growing at 41,984 positions), and a long
piece's VRAM experts are summed in rounds in the order of their slots (`batch.rs`, `grouped`): the same pair
without `KEYHOLE_ROOM_X` and `--vram-gb` gave the same most likely token at 195 of 199, KL 1.60e-3 on
average, its traces first apart in layer 1 of the piece from position 8,192. The attention's numbers are the
same either way; those experts' sums are added in another fixed order.

### `resolve` and `gather`: what they cost

`kbench kvcache 15`: ten layers as a written token at position 100,000 runs them, each a cache of 10,496
blocks at random ages and the pool in RAM; the token chose 512 blocks, 128 of them in a row (the indexer's
choices crowd the latest positions) and m of them not in the cache, and files a block of its own. Timed on
the card's clock after 15 ms of copies that keep its clocks up, the median of 15, in µs:

| m blocks not in the cache | 0 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| one layer's `resolve`, as first written | 42.0 | 41.7 | 41.2 | 41.0 | 41.2 | 41.6 |
| the same, now | 31.9 | 31.9 | 31.7 | 32.3 | 32.8 | 33.8 |
| ten layers' `resolve` and `gather` in turn, as first written | 267.5 | 276.0 | 270.0 | 404.5 | 488.7 | 658.8 |
| the same, now | 168.2 | 169.9 | 176.8 | 325.2 | 404.6 | 589.6 |

The two kernel files were built and run back to back. One layer alone includes the wait after the copies;
in turn, kbench's layers do not depend on each other, so a layer's `resolve` overlaps the `gather` before
it, which the engine's layers do not. `gather` with nothing listed: 17.5 µs for ten layers in turn, with the
pool in RAM or in VRAM, with 256 workgroups or 1. Past 16 blocks the time grows with the blocks read over the
link (a block of four positions is 4 KB of keys and 4 KB of values in 16 bits): 0.25 to 0.3 µs a block a
layer from 32 blocks to 128, and a step of 148 µs between 16 and 32 that was not looked into.

What the rewrite changed: the blocks a run reads are looked up across the threads (each thread every 1,024th
block), where a thread had looked up a word's 32 blocks one after another; each thread's slots are ranked once
into registers, where they were read three times; one sum counts the slots above the cut and at it. The same
slots are given: the 64,000-position pair above reports the same counts before and after.

In the engine, at 64,000 positions (the pair above), the layers up to their picks took 3.96 ms a token with
the keys in VRAM and 4.26 with the switch as first written, in one sitting; on the final code, 3.93 and 4.18:
some 0.25 ms of a token's 13 for ten layers' `resolve`, `gather`, the pool's writes, the parts and the
attention's reads through the table.

### Speed at 96,000 positions

The 4-bit word as the app runs it: a context of 262,144, 16-bit keys, its 4-bit head, `--ram-gb 16` (with
the switch the store gets 16 GB less the pools' 5.37), 96,000 tokens of the text above, then a reply. One run
each, back to back, on the final code:

```
KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin p96k.bin --tokens 512 --ctx 262144 --ram-gb 16 --batch 1024 --head $HEAD4Q
KEYHOLE_KVRAM=1 (the same)
# without the head: no --head, --tokens 256
```

| 96,000 positions | keys in VRAM | keys in RAM |
|---|---|---|
| **with the head** | | |
| experts in VRAM at the load; at the end (those that left for the keys) | 5,044; 3,944 (1,100) | 5,044; 4,564 (480) |
| room for experts in RAM | 8,979 | 5,966 |
| the prompt | 652.50 tok/s | 642.64 tok/s |
| written, 512 tokens | 167.49 tok/s | 178.27 tok/s |
| tokens a pass; drafts made, kept | 3.46; 381, 364 | 3.82; 387, 378 |
| ms a pass (the reply's time over its passes) | 20.7 | 21.4 |
| the experts' reads while writing: VRAM, RAM | 82.5%, 17.5% | 86.1%, 13.8% |
| ms a token on the card's clock: the layers up to their picks; their shared and VRAM experts; idle until the CPU's sums; the output | 2.58; 1.09; 1.00; 0.34 | 2.57; 1.09; 0.78; 0.32 |
| ms a token on the CPU's clock: encoding and submitting; the experts that are there | 1.55; 1.55 | 1.51; 1.26 |
| **without the head** | | |
| experts in VRAM at the load; at the end | 6,028; 4,928 | 6,024; 5,544 |
| the prompt | 728.93 tok/s | 709.17 and 709.06 tok/s |
| written, 256 tokens | 90.67 tok/s | 86.96 and 86.68 tok/s |
| the experts' reads while writing: VRAM, RAM, the drive | 93.2%, 6.8%, 0 | 92.8%, 7.2%, 0.1% |
| ms a token on the card's clock, as above | 5.96; 2.11; 0.85; 1.00 | 6.18; 2.08; 1.10; 1.00 |
| ms a token on the CPU's clock, as above | 2.79; 0.98 | 3.02; 1.06 |

Without the head the run with the switch was made twice (the second after a line was added that prints the
caches' counts after the prompt too). Its caches, a layer a run: after the prompt (4,875 runs) 2,046.6 blocks
found, 75.24 read from RAM and 4.92 new; at the end (5,131 runs) 1,969.5, 72.03 and 4.69. So a written token
at 96,000 found some 501 of its blocks in the cache and read 10.9 from RAM (±0.2 by the rounding), 893 KB a
token for ten layers, where the replay of the design priced 20.5 at 100,000 for a cache of 8,192 blocks beside
the last 8,192 positions.

At 96,000 positions the switch does not pay. Without the head, where a pass is a token, it wrote 4.1% slower
(86.96 tok/s against 90.67): the 616 more experts it kept in VRAM are ones the reply rarely reads (VRAM
served 92.8% of the reads against 93.2%), the store, 3,013 experts smaller, read a few from the drive (0.1%),
and the switch's work cost 0.22 ms a token on the card (the layers up to their picks: `resolve`, `gather`,
the pool's writes, the reads through the table) and 0.23 ms on the CPU (encoding and submitting two more
dispatches a sparse layer); the card's idle until the CPU's sums grew by 0.25 ms. With the head, the reads
VRAM served rose from 82.5% to 86.1% (the head's own room in VRAM leaves less to experts, so those the keys
take are ones that are used), and it wrote 6.4% faster, but at 3.82 tokens a pass against 3.46: the two
replies are not the same tokens (the experts sit in other slots: the pair above), and a pass took 21.4 ms
against 20.7. The prompt read 1.5 to 2.7% slower. Past 200,000 positions, where 3,020 experts leave VRAM
without the switch, was not run here.

## Not checked, and the risks

- **Misses at 262,144** are extrapolated; with the switch built, a written token at 96,000 read 10.9 blocks a
  layer (above). A job of the rig reads some 120,000 positions in 180 s; a recording
  at 262,144 takes some 6 minutes of one job, or `KEYHOLE_CHOICES` set on the server through a real session
  (which also answers the next point).
- **A session is not one long text and a reply**: Claude Code's prompts add tool results of a few thousand
  tokens between replies. The written tokens here follow 32,000 to 100,000 positions of one text.
- **The pool's memory**, probed above: 5.4 and 10.7 GB were made and stayed where the card reads them at
  full rate through runs of a few minutes beside the engine. Not checked: other programs pressing on the PC's
  RAM (the pool is the driver's memory, which the engine does not lock), and hours of use.
- **8 KB blocks** are measured above: 28.1 GB/s for lists of 1,024 blocks, as 16 KB blocks.
- **`resolve`** is built, its cost measured above. Its rule is least used lately by ages in runs up to 4,094,
  the lowest slot first among equals; its misses were not compared with the replay's `lru` on the same
  choices.
- **The switch where it was not run**: the server and the app, a Claude Code session, pictures in the
  context, the never-waiting mode's `restart`, 32-bit keys past the gates' 49 tokens, and Flash-Next past its
  gate of 49 tokens with 6 slots.
- **A better rule**: Belady's bound is 2.6 times under `lru` at 100,000. Keeping, or fetching after the
  attention and off the critical path, the blocks the indexer scored just below its cut might close part of
  that; the dump does not record those scores (`idx_select` finds the best 512 only).
- **The link is shared** with the moves' copies (some 2 to 8 experts of 1.77 MB a token) and the CPU's sums.
- **The expected tok/s** assume that the GPU's idle and the VRAM experts' time return to their values under
  100k and nothing else changes; the session's bands hold different work.
- **The head's own layer** is left as it is in all the figures above but the 524,288 row.
- **No pair** measured what the dump switch costs a run (one run read 100,000 tokens at 738.5 tok/s with it,
  and another 120,000 at 714.1 without it, on another day).
- **Flash-Next**: nothing recorded or replayed.

## Ported: free below its cache, and a pool of the blocks it does not hold (2026-12-10)

The switch built again on the engine of 2026-12-10, whose attention had become five kernels: for a step and a
short run `attend_scores`, then `attend_class` and `attend_join` (or `attend` with `KEYHOLE_CLASS=0`); for a
longer run `attend_group`. Each of them that reads keys or values has a twin that reads them through the
table (qwen4_kernels/kvram.rs `kvram_attend`), and a run longer than a part attends part by part by
`attend_group`'s twin, on each part's `Pos`. Off unless `KEYHOLE_KVRAM=1`, and only where the context is
longer than the cache's rows; the cache's slots in `KEYHOLE_KVRAM_SLOTS` (20,480 unless set).

### What changed against the first build

- **Free until the context passes the cache.** A sparse layer's `rest` holds the attention's own jobs and,
  after them, the cache's (`resolve`, `gather`, the cache's `prep`, the attention's twins); every dispatch of a
  layer's jobs (a step's, a piece's, a pair's second piece's, a half-run's) goes through one function
  (qwen4/kvram.rs `rest`), which runs the attention's own until the cache is in use and the cache's after. The
  first run that would pass the cache's rows puts it in use (`spill`): every block filed so far is at its own
  row already, so each is given the slot there, and nothing is copied. Going back within the rows puts every
  block before that position at its own row again (`clear`, `stage`, `unstage`) and the attention's own jobs
  return; going back past them forgets the blocks from there on. The key of the commands made ahead says
  whether the cache is in use, so commands made for one are never run in the other; runs made ahead and
  half-runs are never longer than a part.
- **Each block in one place.** The first build kept every position in the pool and wrote each new one twice;
  the pool took 5.37 GB of the 16 the experts were given, and the experts' store (10.6 GB, 5,966 slots) read
  experts from the drive all through a prompt: 1 to 3 ms a layer a piece, against 0.1 with every expert in RAM.
  Now a block is in the cache or in the pool: `resolve` sends the block of each slot it gives to the pool, to
  the slot there that the block coming in leaves, or else to one off a stack of the pool's free slots; `gather`
  moves both over the link, each read before either is written. The pool is every block the cache does not
  hold, and no fewer than it holds (for `stage`): 45,056 blocks a layer at 262,144 positions, 3.69 GB in 16 bits.
  The pool and the experts the switch keeps in VRAM then take the RAM that those experts take without it.
- **The scratch kept.** A long read lays a piece's RAM experts out on the GPU from the store's RAM (the
  scratch, qwen4/direct.rs) where RAM holds most of the model's experts: three quarters of the slots. The
  store of 12.3 GB (6,908 slots) fell under that, and 128,000 tokens read 1.3% slower below the cache's rows,
  where the GPU runs the same jobs. The rule now counts the pool's RAM as RAM given; without the switch it
  counts the store's slots, as before.
- **Slots from a queue.** `resolve` ranked every slot of the cache by age whenever a run needed one, which a
  written token does every fourth position for its own new block: at 20,480 slots, 31 us a layer of `resolve`
  and `gather` against 14.5 with no slot to give. Now a ranking fills a queue of the 4,096 slots used least
  lately (those that hold nothing first), and the runs after it take theirs from it in order, passing over
  any a run has read since; a run that finds it short ranks again and takes all its slots from the new queue.
- **20,480 slots.** At 230,000 positions a cache of 10,496 slots (41,984 positions) read the prompt 7.1%
  slower than keys in VRAM: a part of a 1,024-position piece is 20 positions, and the parts read 419 blocks a
  layer each from RAM, the cache too small for a piece's choices. One of 20,480 read it as fast, its parts 39
  positions and 367 blocks; one of 32,768 as fast too, but its passes gained less (below).

`kbench kvcache [RUNS]`: ten layers' `resolve` and `gather` in turn, as a written token at position 200,000 of
262,144 in 16 bits runs them, each cache holding the latest 20,480 blocks at random ages and the pool every
older one; the token chose 512 blocks (128 of them the latest in a row), m of them in the pool. On the card's
clock, the median of 15, after 15 ms of copies that keep its clocks up:

| ten layers' `resolve` and `gather` | no slot to give | its own new block | m = 8 | m = 32 | m = 128 |
|---|---|---|---|---|---|
| every slot ranked in every run | 145.2 us | 311.3 us | 342.1 us | 483.5 us | 795.8 us |
| from the queue (`KBENCH_QUEUE=0`: the first, which ranks) | 146.9 us | 181.6 us | 204.7 us | 274.8 us | 631.0 us |

`KBENCH_POS=199999` is a token whose own block the cache holds (no slot to give at m = 0).

### The gates

On the final code (`62d00b5` and its records): without the switch, Qwen4-35B-A3B's 46 tokens `c01cb1a95f03ab1d`
in a step and a batch of 46, its budget of 8 `ab9d8fa397960c8b` in a step and as a pair of 24 and 25, going back
with the head `ef9e70d34fde17a3`, the same bits at 9 of 9 rows; Flash-Next's `f6619eb5c28cdb77` and budget of 8
`0887f49479e0968f`. `cargo test`: 180 passed, 0 failed; `kbench rewrites`: the same bits. With
`KEYHOLE_KVRAM=1`: the budget of 8 with 4 and 6 slots (the cache in use from position 16 or 24, blocks written
to RAM and read back in every run), `ab9d8fa397960c8b` in a step and as the pair, 0 faults; going back with the
head, a budget of 8 and batches of 4, to position 40 (past the cache: `clear`) `9aef1ff30e0ac980` and to 12
(within it: `stage` and `unstage`) `862ba84bffe32454`, the same bits at 9 of 9 rows as without the switch;
Flash-Next's budget of 8 with 6 slots `0887f49479e0968f`. The commands are the gates' own
(`results/qwen4-35b.md`, "The gate"; `CONTRIBUTING.md`) with `--top-k 8` for the going back, and
`KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4` (or 6) before them. One gate caught a slot given twice: an early queue
handed out again, when it was made anew in the same run, the slots taken from the old one (the same bits at 0
of 9 rows going back to 40); the run now takes them all from the new one.

**unsloth's files** (2026-12-10, after the cache became the default of every exact mode past a context of 131,072):
each file's gate with the indexer's budget of 8 (`verify --vram-gb 9 --still --top-k 8` against the file's own check
file of `results/quants.md`, a step and a batch of 46) and going back to 40 with the head (the command above, with
`$HEAD4Q`), without the switch and with `KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4`, which read blocks back from RAM in
every run (0.13 to 0.39 a layer a run). Each pair printed the same hashes, a step the batch's, and going back the same
bits at 9 of 9 rows either way:

| file | verify, a step and a batch | going back: after it, and the second prompt's reply |
|---|---|---|
| UD-IQ4_XS | `b898f3de4d09daaf` | `0090e05aeb01b28a`, `2bec6866dc5271f0` |
| UD-Q4_K_M | `9ee6e79fbe8f14da` | `55016f06d099f9e0`, `16d9503da1cf69bf` |
| UD-Q5_K_M | `caaebae34a9bce03` | `0bdd9c7981d6625e`, `7a6b0cd753b16387` |
| UD-Q6_K_XL | `41079ad4dac43af9` | `30cb30faaeb7a113`, `c347a34b131b83ee` |
| UD-Q4_K_XL | `470902bf6b1c8f86` | `98c2119bf9a6e68c`, `ad6b75c59ce56904` |
| UD-Q5_K_XL | `c3c2c584c71696cc` | `79d3c960307061d2`, `6bbfb54aedb1699d` |
| the 4-bit-experts file (its gate's check file, `$C4/iq4/model-check-prose.bin`) | `3525b4f31b95ecf9` | `05a322c56847e110`, `e44919d50f47493a` |

```
CQ=$C/quants; for n in iq4xs q4km q5km q6kxl q4kxl q5kxl; do   # the file of each: $MUX, $MU4, $MU5, the XL files' first parts
  [KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4] $E verify FILE $C4/warm-wiki-300.bin $CQ/$n/model-check-prose.bin --vram-gb 9 --still --top-k 8 [--batch 46]
  [KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4] $E back FILE $C4/warm-wiki-300.bin engine/fixtures/qwen-ref-code-tokens.bin \
    --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --top-k 8 --head $HEAD4Q
done
```

Every file the app runs in an exact mode now has these with 4 slots; the 8-bit file's are the ones above. The
budget of 8 is the indexer's (`--top-k 8`), so these hashes are not the files' gates of `results/quants.md`.

### Speed

The 4-bit-experts file as the app runs its word at a context of 262,144 (16-bit keys, its 4-bit head, drafts
up to 8), each run a rig job of its own:

```
KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_FEW=1 [KEYHOLE_KVRAM=1 [KEYHOLE_KVRAM_SLOTS=S]] \
  $E run $MQ4E $C4/warm-wiki-1200.bin PROMPT --tokens 400 --ctx 262144 --ram-gb 16 --batch 1024 --head $HEAD4Q --draft 8
```

PROMPT: the first 96,000 (512 tokens written), 128,000 or 230,000 of the 443,921 tokens of 1.32 million
characters of this repository's text (`results/qwen4-35b.md`, `results/qwen-kernels.md`, `results/qwen.md`,
`docs/negative-results.md`, `docs/architecture.md`, then `engine/src/qwen4/*.rs` in order), made by `$E tokens
$MQ4E @TEXT OUT`. The replies are the most likely tokens, and where the experts sit in other slots a long
piece adds its VRAM experts in another order (above, "64,000 positions"), so two builds write other text
after a while: tok/s then compares two texts. "The passes" compares the work: the keys-in-VRAM run's passes,
each at the other run's ms for a pass that checked as many positions.

| | the prompt, tok/s | written, tok/s | tokens a pass | the passes | the prompt's pairs below 81,920 positions, past them |
|---|---|---|---|---|---|
| **96,000**, keys in VRAM | 1,258.49 | 165.10 | 2.17 | | |
| the first build, 10,496 slots | 1,188.78 | 166.25 | 2.19 | +0.1% | +3.43 s, +1.10 s |
| this one | 1,234.64 | 159.43 | 2.13 | +1.9% | +1.48 s, -0.01 s |
| **128,000**, keys in VRAM | 1,267.70 | 158.39 | 2.22 | | |
| 20,480 slots, every position in the pool | 1,221.57 | 185.11 | 2.76 | -1.0% | +2.36 s, +1.47 s |
| the same, `--ram-gb 19.5` (the store 14.1 GB) | 1,258.59 | 170.75 | 2.45 | -0.0% | -0.01 s, +0.74 s |
| each block in one place, no scratch | 1,245.84 | 169.59 | 2.61 | +2.4% | +0.83 s, +0.97 s |
| the same with the scratch | 1,260.40 | 166.02 | 2.41 | +2.2% | +0.67 s, -0.11 s |
| this one (the queue) | 1,250.41 | 169.40 | 2.41 | +0.3% | +1.00 s, +0.42 s |
| **230,000**, keys in VRAM | 1,195.91 | 144.94 | 2.25 | | |
| the same again | 1,184.75 | 145.26 | 2.25 | -0.3% | +0.83 s, +0.96 s |
| the first build, 10,496 slots | 1,110.50 | 153.84 | 2.19 | -9.6% | +3.70 s, +11.10 s |
| 20,480 slots, every position in the pool | 1,192.41 | 155.78 | 2.21 | -9.5% | -0.16 s, +0.75 s |
| 32,768 slots, every position in the pool | 1,206.55 | 165.78 | 2.61 | -5.7% | +0.49 s, -2.20 s |
| each block in one place, no scratch | 1,206.40 | 158.87 | 2.26 | -10.4% | -0.09 s, -1.61 s |
| this one (the queue) | 1,194.34 | 160.32 | 2.33 | -9.6% | -1.19 s, +1.40 s |

The prompt's first 40 pairs (81,920 positions) are the same work with or without the switch, as the cache is
not in use there: two runs of keys in VRAM at 230,000 differ there by 0.83 s of 64.9 (1.3%), and the builds
with the scratch by -1.19 to +1.48 s, so a prompt's tok/s here is within some 2% of noise. The 230,000 runs'
passes, on the same mix, took 9.5 to 10.4% less time in all four builds of 20,480 slots or fewer, where the two
runs of keys in VRAM agreed within 0.3%: written with the experts' reads 92 to 95% from VRAM for 81%. In this
build a pass of two positions at 230,000 waited 0.43 ms for the CPU's sums for 1.83, and its layers up to
their picks took 6.89 ms for 6.45 (`resolve`, `gather`, the reads through the table, the pool's link); at
128,000, 0.57 for 0.76 and 6.45 for 6.18: the wait it saves there is the cache's own work. At 96,000, 14,000
positions past the cache's rows, it keeps some 160 experts in VRAM and costs a little more than they give.

### Not checked, and where it stands

- A real session: the server and the app with the switch, Claude Code's prompts of tool results between
  replies, a compaction going back within the cache's rows, pictures. Every run above is one long text and a
  reply.
- unsloth's files: their experts are larger, the store's RAM fills differently, and the pool's 3.69 GB comes
  from the same `--ram-gb`; not run. Flash-Next past its gate of 49 tokens; 32-bit keys past the gates; the
  never-waiting mode's `restart`.
- One run of each build at each length; the prompt's numbers within some 2% of noise (above).
- A better rule for the cache than least used lately (Belady's bound, above, "The replay"); the head's own
  layer, which keeps every position's keys in VRAM.

It pays where a context is long: past some 150,000 positions of the 4-bit-experts file, a reply's passes some
10% shorter at 230,000 for the same prompt speed; up to the cache's 81,920 positions it costs nothing, and between
there and 128,000 it is within 2% either way. The experts held in all are the same with it and without it: the RAM
the blocks take is the RAM VRAM's keys gave back, so as many experts more sit in VRAM as fewer sit in RAM. So the
launchers and the app turn it on in Qwen4-35B-A3B's exact modes past a context of 131,072, where the keys are held in
16 bits (`chat.sh`, `app/engine/modes.mjs`; `KEYHOLE_KVRAM=0` turns it off, in the app among the further switches);
the never-waiting mode has it only where it is set, its restart not tried with the cache.

**Two sessions in the app, at a context of 262,144.** The 4-bit-experts file, with the switch: written 168 to 175
tok/s from 132,000 to 255,000 tokens of the conversation, where a session on the same file without it had written
156.1 tok/s at 132,000 to 180,000, 140.5 at 180,000 to 230,000 and 134.9 at 230,000 to 255,000. UD-Q6_K_XL, with the
switch (its load: 3,560 experts in VRAM, room for 6,675 in RAM): 122.3 tok/s at 82,000 to 132,000 tokens, 130.4 at
132,000 to 200,000 and 127.2 at 200,000 to 255,000, where a session without it had written 123.5 and 114.8 (three
requests past 132,000). Both compacted at about 255,000 tokens and went on; the cache went back within its rows, 0
faults. The sessions' replies differ, so these are not one prompt's speeds.

**Served.** `engine serve` with that word's settings and the switch (`--ctx 262144 --ram-gb 16 --head $HEAD4Q
--draft 8`), three requests: a question after 258,000 characters of this repository's text (97,550 tokens read in
77.85 s, 1,253.0 tok/s; the cache in use from position 81,920 of it, 484 runs of 10 layers, 0 faults), the same
conversation with one more question (97,582 tokens kept), and a short new one (13 kept: the context went back within
the cache's rows, and the attention's own kernels ran again). Each answer read as the question asked. After each
request the server writes the cache's counts (`msg_N: KEYHOLE_KVRAM since the load: ...`).

## The cache's size against the experts it keeps in VRAM: under 3% on UD-Q5_K_M (2026-12-13)

The cache's 20,480 slots a layer take 1,678 MB of VRAM in 16 bits, the room of 720 of UD-Q5_K_M's experts (2,301,952
bytes): at the app's load of a context of 262,144 (4,029 to 4,180 experts in VRAM), those 720 leave as the context
passes 81,920 positions, and 3,309 to 3,456 stay. A real session of Claude Code on the engine on that file wrote
contexts up to 153,000 with 16.2% of its written picks from RAM below 81,920 positions and 21.2% past them (weighted by
the tokens written), and its GPU waited for the CPU's sums 26% of its writing ([qwen4-35b.md](qwen4-35b.md), "The
GPU's share of a written pass's RAM experts, priced"). So the question was whether a smaller cache, which keeps more
experts in VRAM and misses more blocks, writes faster. `KEYHOLE_KVRAM_SLOTS` sets the size; the gates' own runs set it
(4 or 6), so the gates do not depend on its default.

The runs: the app's settings for the file past a context of 131,072, one run a rig job unless said, the reply drawn and
followed from the first run's kept text (`--save`, then `--follow`):

```
ENV="KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
  KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1"
env $ENV [KEYHOLE_KVRAM_SLOTS=S] $E run $MU5 engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens N --ctx 262144 \
  --ram-gb 20 --batch 1024 --head $HEAD4Q --draft 8 --temperature 1 --top-p 0.95 --top-k 20 --seed 1 [--vram-gb V] --save|--follow KEPT
```

`--ram-gb 20` is what the app gave the file on this PC (16.3 GB of experts beside the pool's 3.69 GB); with 16, RAM held
5,318 experts and 0.7% of the written picks came from the drive.

**First, what an expert in VRAM is worth, emulated.** The 10,000-token session-like prompt (`$C/qwen-keep/chat.bin`),
600 tokens, with `--vram-gb` pinning the count a full context leaves (7.6172: 3,309), half of it (8.4459: 3,669) and the
load's (9.2746: 4,029), two rig jobs of three runs in turn:

| experts in VRAM | written, tok/s | RAM's share of the written picks | the GPU idle until the CPU's sums, ms a token |
|---|---|---|---|
| 3,309 | 107.37, 109.12 | 24.0% | 2.37, 2.27 |
| 3,669 | 118.80, 116.89 | 16.3% | 1.46, 1.54 |
| 4,029 | 122.02, 112.97 | 14.0% | 1.22, 1.53 |

360 experts more gave 8.9% there. But `--vram-gb` pins the experts the warm-up's plan names, where a long context keeps
those the moves brought in and the keys left (the least used lately leave): the runs at a real context below are what
decide, and they gave a quarter of that.

**At 128,000 positions of this repository's text** (`PROMPT` its first 128,000 tokens as the "Ported" runs above had
them, 400 tokens), 20,480 slots and then 10,240:

| slots | experts that stay | the prompt, tok/s | written, tok/s | RAM's share | the GPU's ms a token: in all, idle | a written run's blocks from RAM a layer |
|---|---|---|---|---|---|---|
| 20,480 | 3,456 | 1,293.31 | 81.75 (211 passes) | 9.9% | 6.27, 1.24 | some 9 |
| 10,240 | 3,820 | 1,265.61 | 78.98 (218 passes) | 8.0% | 6.07, 0.94 | some 44 |

The two texts' passes differ; the first run's passes priced at the second's ms for a pass that checked as many
positions took 0.5% longer. Where RAM serves a tenth of the picks the experts kept save 0.3 ms a token of the GPU's
wait, and the misses and the prompt's shorter parts (19 positions for 39) take it back.

**At 106,000 positions ending in the session-like prompt** (`PROMPT` the first 96,000 tokens above, then the 10,000 of
`chat.bin`; 600 tokens), in the order 20,480, 10,240, 10,240, 20,480:

| slots | experts that stay | the prompt, tok/s | written, tok/s | RAM's share | the GPU's ms a token: in all, idle | the four runs' passes of 1 to 4 positions priced at each run's ms |
|---|---|---|---|---|---|---|
| 20,480 | 3,456 and 3,451 | 1,301.06, 1,276.11 | 90.74, 94.48 | 17.1% | 6.07, 2.20; 5.58, 1.74 | 6,567 and 6,191 ms |
| 10,240 | 3,820 | 1,271.08, 1,231.28 | 90.99, 96.94 | 15.0% | 5.79, 1.89; 5.45, 1.54 | 6,487 and 6,077 ms |

A written run read some 10 blocks a layer from RAM with 10,240 slots and 1 with 20,480. Two runs of one build on the
same passes differed by 4.1 and 6.5%; side by side in the order run, the smaller cache's passes took 1.2 and 1.8% less,
the prompt 2.3 and 3.5% more.

**At 138,000 positions ending in the session-like prompt** (the first 128,000 tokens above, then `chat.bin`; 600
tokens), the same order:

| slots | experts that stay | the prompt, tok/s | written, tok/s | RAM's share | the GPU's ms a token: in all, idle | passes, tokens a pass | the four runs' passes of 1 to 4 positions priced at each run's ms |
|---|---|---|---|---|---|---|---|
| 20,480 | 3,451 | 1,281.35, 1,278.28 | 77.49, 77.47 | 13.3% | 6.80, 1.77; 6.76, 1.72 | 327, 1.83 | 7,836 and 7,835 ms |
| 10,240 | 3,815 | 1,218.79, 1,205.61 | 77.40, 76.78 | 11.0% | 6.38, 1.30; 6.47, 1.38 | 338, 1.78 | 7,572 and 7,636 ms |

Here a pass of as many positions was 2.5 to 3.4% shorter with the smaller cache, but its runs took 338 passes for 327:
with other experts in VRAM the model's sums differ in their last bits, the head drafts from them, and on this text it
kept 262 drafts for 273. So the reply was written no faster, and the prompt was read 4.9 to 5.7% slower.

So a cache of half the size gives a reply's passes some 1.5% at 106,000 positions and 3% at 138,000 where RAM serves a
sixth to an eighth of the picks, nothing where it serves a tenth, and costs a long prompt's read 2 to 6%, more the
longer the context; the replies' tok/s moved within their runs' spread. A session spends some nine tenths of its time
writing and reads mostly short pieces past the cache's rows, so on balance some 1 to 2.5% at contexts past 100,000 and
less below: under the 3% that would make it the default. The 20,480 slots stay.

**The buffers sized for the whole context, emulated.** Beside the cache, the load makes some buffers for every position
of `--ctx` whatever the context holds: the drafting head's keys and values (2 x 268 MB at 262,144 in 16 bits; its layer
is not in the cache), the indexer's pooled keys of the ten sparse layers and the head (11 x 33.5 MB, 32-bit) and the
rotary table (67 MB). Grown with the context instead, as the keys of the sparse layers are, they would leave the
experts some 3.7 KB a position not yet reached. The same 106,000-token run with `--ctx 131072` (one run, after the four
above) loads as such buffers would stand at 131,072: 4,444 experts in VRAM for 4,176, 3,724 staying for 3,451 to 3,456,
the pool 1.68 GB for 3.69. It wrote 91.34 tok/s, RAM 15.6% of the picks for 17.1%, the GPU 5.74 ms a token (idle
1.86), and its passes on the four runs' mix took 6,480 ms, inside the 6,191 to 6,567 of the 20,480-slot runs. Some 270
experts more are worth at most what the cache's 360 were: not built.

**Not checked.** Contexts past 138,000 (a prompt of 230,000 does not fit a rig job of 180 s with its load), where the
cache holds a smaller share of the old blocks and misses more; files with smaller experts, where VRAM holds more; a
rule that sets the size by the load or by the CPU's share of the picks, which the gain here, at most some 1.5%, did
not warrant; the emulation's gap (8.9% from pinned experts against 1.5% at a real context) beyond the reason given.
All of it ran on the engine before the CPU's experts' call was made cheaper ([qwen4-35b.md](qwen4-35b.md), "A call of
the CPU's experts"): with it the GPU waits less for the CPU, and more experts in VRAM are worth less than here.

## Half the cache where the experts are large (2026-12-13)

**Taken back the same day:** a real session did not show the gain, and every file has 20,480 slots again (the end of
this section, and [qwen4-35b.md](qwen4-35b.md#a-real-session-on-the-half-cache-and-the-pinned-pool-no-gain-both-off-again-2026-12-13-later)).

The section above weighed the smaller cache on a drawn chat reply, whose passes are short: 1.2 to 3.4% of a pass. A
session's time is mostly its calls, in passes of 8 positions, and there the GPU waits for the CPU's experts a third of
a pass: a real session of Claude Code on the engine on UD-Q5_K_M took 40.2 ms a pass of 8 with 13.1 idle, where RAM
served 17.6 to 18.0% of the picks past 100,000 positions
([qwen4-35b.md](qwen4-35b.md), "What a session's calls cost deep in a context, and a reply that copies its context").
Measured on a reply shaped so (it copies eight pieces of its context; the commands and the whole table are there):

| file, positions | slots | written, tok/s | the prompt, tok/s | RAM's share of the picks |
|---|---|---|---|---|
| UD-Q5_K_M, 85,354 | 20,480 | 187.33, 188.26, 190.49 | 1,414.40, 1,372.18, 1,399.63 | 18.4% |
| | 15,360 | 194.43 | 1,383.33 | 16.9% |
| | 10,240 | 199.11 | 1,328.77 | 15.6% |
| | 5,120 | 198.93 | 1,154.48 | 14.5% |
| UD-Q5_K_M, 150,000 | 20,480 | 182.50 | 1,330.47 | 19.5% |
| | 10,240 | 191.86 | 1,252.90 | 16.7% |
| UD-IQ4_XS, 85,354 | 20,480 | 260.61 | 1,443.86 | 9.9% |
| | 10,240 | 266.27 | 1,370.62 | 7.9% |

Half the cache writes UD-Q5_K_M's reply 5.5 and 5.1% faster and reads its prompt 4.8 and 5.8% slower; a session reads
for an eighth of the time it writes (89 s for 657 in that session). A quarter gives the writing nothing more and takes
17.5% of the reading. On UD-IQ4_XS, whose experts are 1.70 MB and of which VRAM holds 5,821, the half gives 2.2% for
5.1%.

**The rule** (`kvram.rs`, `SLOTS_LARGER`): 10,240 slots where an expert of the model's largest layer takes more than 2
MB (UD-Q5_K_M and UD-Q4_K_M 2.30 MB, the XL files, the 8-bit file 3.34), 20,480 elsewhere (UD-IQ4_XS, the 4-bit-experts
file 1.77); `KEYHOLE_KVRAM_SLOTS` sets it as before. The pools are then 4.53 GB at 262,144 for 3.69, out of `--ram-gb`,
and 360 experts fewer need RAM once the context is full: the same RAM in all (`app/fit.mjs`). `chat.sh` gives UD-Q5_K_M
20 GB past 131,072, as the app reckons it on a PC of 32 GB.

The first run with 10,240 slots stopped after its read for want of RAM the driver would give (the GPU's pieces of the
store's RAM had been taken until it refused one); that is repaired in the same change, and told in the section named
above.

**Not checked:** UD-Q4_K_M, the XL files and the 8-bit file, which take the half by their experts' size; contexts past
150,000; a real session.

**A real session did not show it, and the rule is taken out (2026-12-13, later).** A session of Claude Code on the
engine with this cache (and the pool pinned) beside one of the same day with 20,480 slots, a kind of pass at a time:
0.4 to 4.2% slower from 40,960 to 81,920 positions, where 20,480 slots are not yet in use and cost nothing, and 1.5 to
5.7% faster from 81,920 to 136,000. The 360 experts gave the GPU's wait what they had promised (13.11 ms of a pass of 8
for 15.05, RAM's share of the picks 13.9% for 18.8%), and the cache took most of it back: 80.3 blocks a layer a run
read from RAM for 13.3, the layers up to their picks 12.07 ms a pass of 8 for 10.60. The copy benchmark's misses come
when a copied piece begins and not in its passes of 8, so it priced them low. Every file has 20,480 slots again; the
tables and what is not explained are in [qwen4-35b.md](qwen4-35b.md), "A real session on the half cache and the pinned
pool".
