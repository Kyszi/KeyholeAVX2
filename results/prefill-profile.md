# Where a long prompt's read goes on the RX 9070 XT (2026-12-13, read-only)

A profile, no code changed: main `249a3b0`, UD-IQ4_XS as the app starts it (the head, `--draft 8`, `--ctx 32768`,
`--ram-gb 16`, SPARE 1.2), the 17,814-token prompt of this repository's text, 8 tokens written; `KEYHOLE_TIMES=1
KEYHOLE_TIMELINE=20`, whose stamps on the GPU's clock (one queue, in its order) and moments on the CPU's clock cover
the whole of a layer. Each switch below is the engine's own; two runs each in one job, alternated. The prompt is read
in pairs of pieces of 2,048 (A and B, `KEYHOLE_PAIRS`): while the CPU computes one piece's experts from RAM, the GPU
runs the other's layer. Numbers are ms a layer of a pair (4,096 positions), averaged over the 40 layers of its four
pairs after the first (the first warms up).

## A layer of a pair: 72.6 ms

| | read tok/s | a pair's layer |
|---|---|---|
| as the app reads (two runs) | 1,105.58, 1,133.76 | 72.7, 72.6 ms |

**The GPU, in its order** (sums to the layer):

| Part | ms |
|---|---|
| A: the layer up to its picks (projections, attention or the delta rule, the indexer, the router) | 13.2 |
| A: the picks copied back | 1.1 |
| **idle: waiting for B's layer to be submitted** (B's CPU part of the layer before) | **10.9** |
| B: up to its picks, the picks copied back | 13.2 + 1.1 |
| A: its shared and VRAM experts (0.5), the experts by expert (8.0), gaps (0.9) | 9.4 |
| **idle: waiting for A's next layer** (A's CPU experts) | **11.6** |
| B: its experts, as A's | 10.2 |

The GPU works some 48 ms of the 72.6 and **waits 22.5 (31%) for the CPU**. Copies over the link are not on this
path: the moves go on the copy engine, and the picks' copy back is 1.1 ms a piece.

**The CPU, the thread that drives a piece** (each piece's moments, in order; A 36.0 ms, B 38.9):

| Part | A | B |
|---|---|---|
| the picks: their fence mapped, read back, used | 3.2 | 6.4 (B first waits 1.8 for its picks) |
| the moves made (`trade`, RAM's and VRAM's tables) | 3.7 | 3.8 |
| the GPU's experts submitted, the CPU's asked for | 1.3 | 1.2 |
| **the CPU's experts computed** (the pool, ~110 experts, ~2,440 expert-position pairs a piece) | **24.5** | **24.4** |
| the pool's last tasks done, the sum written for the GPU | 3.1 | 3.1 |

The two pieces' CPU parts follow each other (75 ms a pair of 72.6, a little overlapped): **the read is bound by the
CPU** — its RAM experts (49 ms of the pair, 67%) and the hand-off around them (about 11 to 14 ms a piece, 25 a
pair: the picks back, the moves' bookkeeping, the submissions, the pool's tail, the sum's write). Dispatching the
GPU's work is about 0.9 ms a piece. Attention is inside the GPU's 13.2 ms up to the picks, and the GPU waits anyway.

## What the switches move

| Run | read tok/s | pair's layer | GPU up to the picks, a piece | experts by expert | GPU waiting |
|---|---|---|---|---|---|
| as the app | 1,105.58, 1,133.76 | 72.7, 72.6 | 13.1, 13.2 | 8.0, 8.1 | 22.9, 22.1 |
| `KEYHOLE_MMA=0` (no matrix units) | 1,053.82, 1,025.47 | 78.4, 82.5 | 25.1, 26.5 | 7.6, 8.0 | 4.4, 4.5 |
| `KEYHOLE_DELTA_CHUNK=0` (the delta rule walked) | 802.59, 793.39 | 102.9, 104.1 | 15.2, 15.8 | 7.0, 7.5 | 50.2, 48.8 |
| `--batch 1024` (a pair of 1,024: per 2,048 positions) | 1,058.79, 1,005.99 | 44.6, 47.2 | 7.4, 7.7 | 5.0, 5.4 | 15.2, 16.3 |

- **The GPU has slack.** Without the matrix units its part up to the picks doubles (+12 ms a piece), and the read is
  only 5 to 9% slower: the GPU spends the time it waited (22.5 ms to 4.5). A faster GPU kernel shortens the GPU's
  part and lengthens its wait; on this PC it would not move the read.
- **The delta rule walked** costs the GPU 2 to 3 ms more a piece, but the CPU's experts went from 24.5 to 50.4 ms a
  piece (A's moments), and the GPU waited 49 ms a pair. Not explained here; it is not the GPU's own time.
- **Pieces of 1,024** read 4 to 11% slower than 2,048: 91.8 ms of pair for 4,096 positions against 72.6, the GPU
  waiting 31.5 ms of it.

## What it means for later work (not built)

The remaining time is the CPU's: its RAM experts (24.5 ms a piece) and the hand-off (11 to 14 ms a piece), the GPU
idle 31% of the read for them. In order of size: fewer experts from RAM (VRAM's room for experts; the scratch takes
none at this load, `results/qwen-read.md`); the CPU experts' own speed (about 10 us an expert-position pair here, AVX2,
no AVX-512); the moves' bookkeeping (3.7 ms a piece) and the picks' read back (2.3 to 4.2) on the path between the
two. A GPU kernel, the link (PCIe 3.0) and the dispatch are not where this read waits.

**Not checked:** a context past 32,768 (attention's share grows with it); other model files; the walked delta rule's
effect on the CPU's experts; the instrumentation's own cost (the switches add stamps and a wait at the run's end).
The Phase 0 session of the same day read this prompt at 862 to 866 tok/s, its GPU part up to the picks 33 ms a piece:
another program was taking the card then; compare runs within one job.
