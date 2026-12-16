# A long read on the RX 9070 XT: the balance's prices and the scratch's room (2026-12-13)

The question (after [rx9070xt.md](rx9070xt.md), "Tried here and not kept"): a long read on this PC
waits for the CPU (a piece-layer of 2,048: the CPU's experts 54 to 60 ms, the GPU's part 26), the
scratch gets no room in VRAM so no expert of RAM goes through the GPU, and the balance of a long piece's
experts (`engine/src/qwen4/batch.rs`, `Balance`, `scratch_choice`) is priced for the reference PC's CPU.
Proposed: give the scratch VRAM, and price the balance for the CPU it runs on.

Found: the balance's prices are the problem, though not in the direction expected. At the reference PC's
prices the balance takes **the GPU** for a pair's bound on this PC and **lends the CPU some 4 of VRAM's
hottest experts every piece-layer** (about 1,300 expert-position pairs, as many again as its own RAM
experts), which doubles the CPU's part. Priced for this PC, the CPU keeps its own experts, the scratch
takes 5 to 7 of RAM's, and a read of 17,814 tokens goes **31% faster** (1,409 tok/s for 1,072, three
runs each, alternated, on `6584162`; 21% in two rounds on `c956b67`, which this change is on). The scratch's own room in VRAM is not needed for that and costs more than it gives.

## The PC and the commands

RX 9070 XT (16 GB, PCIe 3.0 on this board), Ryzen 9 5900X (AVX2, no AVX-512), 32 GB DDR4; driver
32.0.32029.2010. UD-IQ4_XS as the qwen4-35b-iq4xs word runs it, with the head:

```
KEYHOLE_TIMES=1 KEYHOLE_BAR=0 KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_SPARE_GB=1.2 \
$E run $MUX $F/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens N --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

`PROMPT` is the 17,814-token prompt of this repository's text (`N` 64, or 32 in the sweeps) or the code
prompt (`$F/qwen-code-prompt.bin`, 1,354 tokens, `N` 256). Peak VRAM and RAM were sampled every ~1.5 s
by Windows' GPU memory counters beside each run. Other programs held about 4.2 GB of the card throughout
(a browser, the desktop, Steam): the budget at the load gave 4,112 to 4,524 experts in VRAM. Every
comparison below is within one rig job, its settings alternated.

## Before: where a piece-layer goes

Main (`6584162`), two runs each:

| | read tok/s | written tok/s | engine VRAM, peak | card, peak |
|---|---|---|---|---|
| 17,814 tokens | 921.45, 944.49 | 81.79, 84.06 | 11.82, 11.86 GB | 15.30, 15.25 GB |
| code prompt | 548.20, 546.70 | 119.36, 107.50 | 11.86, 12.51 GB | 15.24, 15.87 GB |

From the read's `KEYHOLE_TIMES` lines (pieces of 2,048 in pairs, the four whole pairs): the CPU's experts
**37.6 to 50.4 ms** a piece-layer; on the GPU's clock the other piece's layer up to its picks 18.6 to
20.3 ms and the VRAM experts by expert 11.3 to 12.2 ms (0.81 to 0.87 us a pair of some 13,900); a pair's
layer 92.7 to 125.1 ms; **for the scratch: reads 0.0**.

The balance's own numbers (printed by the change below): the CPU priced at 9.9 to 13.1 ms for its 102 to
124 RAM experts and 1,016 to 1,374 pairs, the GPU at 24.8 to 25.5 ms meanwhile. With the CPU that much
"shorter", `scratch_choice` gives it VRAM's experts that RAM holds as well ("the CPU taking VRAM's
experts", `docs/negative-results.md`, kept on 2026-12-08 for a gain within noise on the reference PC):
2.5 to 4.8 experts a piece-layer, 1,097 to 1,588 pairs, the most picked of VRAM's. Fitted to the CPU's
measured time over 40 piece-layers, a pair costs this CPU about **0.0135 ms** (the reference price
0.0088) and an expert about 0.04 (0.009); the GPU's pair about **0.0008 ms** (1.13 us) and its layer up to
the picks about 0.0085 ms a position (BALANCE_UP_CHUNKED 0.0088). The CPU is 1.5 times the price the
balance thinks, the GPU 0.7 times: the balance lends work in the wrong direction.

## The change: `KEYHOLE_BALANCE_PRICES` (off unless set)

`KEYHOLE_BALANCE_PRICES=CPU_EXPERT,CPU_PAIR,GPU_PAIR[,UP[,LAID[,BESIDE]]]`, in ms, replaces the balance's
prices (and BALANCE_UP's, BALANCE_LAID's, BALANCE_BESIDE's) with the host's; the K-quant files' CPU
prices are still scaled by each layer's expert bytes against UD-IQ4_XS's. Unset, nothing changes: the
arithmetic of the choice is the old loop's, moved into `priced` and `balanced` so the tests can reach it.
With `KEYHOLE_TIMES` each piece now prints a line such as

```
  a pair's first piece of 2048, the balance at KEYHOLE_BALANCE_PRICES's prices, a layer: the CPU 18.1 ms for 106.4 experts of RAM, 1064 pairs; the GPU 21.7 ms meanwhile; the scratch 4.5 experts, 226 pairs; then VRAM's lent to the CPU 0.6 experts, 87 pairs
```

beside the measured "the CPU's experts ... computing and adding" of the line above it, which is what
the prices are fitted by: least squares of the measured ms on (experts, pairs) over a read's
piece-layers for the CPU, and the GPU's "VRAM experts by expert ... us a pair" and "up to the picks".
For this PC: `KEYHOLE_BALANCE_PRICES=0.04,0.0135,0.0008,0.0085`.

## The result

One rig job, three rounds, each round in the order OFF, ON, ON with the room, lending off (`KEYHOLE_VRAM_CPU=0`,
the engine's existing switch), then the code prompt OFF, ON, ON with the room. ON is
`KEYHOLE_BALANCE_PRICES=0.04,0.0135,0.0008,0.0085`.

**17,814 tokens, 64 written:**

| | read tok/s | written tok/s | CPU's experts, ms a piece-layer | the scratch / lent, experts a piece-layer | a pair's layer, ms | engine VRAM / host-visible, peak GB |
|---|---|---|---|---|---|---|
| OFF | 991.50, 1,102.39, 1,121.45 | 102.93, 104.30, 107.37 | 39.5, 35.5, 34.2 | 0.0 / 3.4 to 3.9 | 96.0, 86.9, 84.4 | 11.62 to 12.02 / 1.0 to 1.07 |
| **ON** | **1,410.83, 1,417.66, 1,399.74** | 98.38, 100.72, 85.67 | **17.5, 17.0, 17.7** | 5.1 to 7.5 / 0.4 to 0.6 | **66.3, 66.1, 67.2** | 11.54 to 11.90 / 1.0 to 1.07 |
| ON + room 56 | 925.38, 1,167.73, 1,070.54 | 97.61, 92.02, 82.95 | 27.5, 19.3, 21.7 | 5.8 to 7.4 / 0.4 to 0.6 | 97.2, 74.6, 80.7 | 11.87 to 12.15 / **13.88 to 15.02** |
| lending off | 1,373.75, 1,483.09, 1,332.76 | 99.82, 118.34, 89.45 | 20.5, 18.1, 20.8 | 0.0 / 0 | 68.6, 63.3, 69.4 | 11.82 to 12.04 / 1.07 |

Mean read: OFF 1,071.8, ON 1,409.4 (+31.5%), lending off 1,396.5 (+30.3%), ON with the room 1,054.6.
The GPU's own parts barely move (up to the picks 15.7 to 17.4 ms, experts by expert 10.2 to 10.7): the
pair's layer shortens by what the CPU no longer does.

**The code prompt, 256 written** (one piece, which is not a pair: the balance does not run, and the text is
the same in all nine runs):

| | read tok/s | written tok/s | engine VRAM / host-visible, peak GB |
|---|---|---|---|
| OFF | 568.03, 649.38, 548.49 | 114.91, 133.36, 130.61 | 11.82 to 11.86 / 0.93 |
| ON | 610.77, 629.31, 585.93 | 94.15, 133.93, 126.88 | 11.66 to 11.86 / 0.93 |
| ON + room 56 | **392.59, 400.16, 333.53** | **43.27, 67.14, 63.65** | 12.01 to 12.13 / 6.30 to 7.37 |

ON leaves the code prompt as it was (its spread is the runs'). Earlier sweeps of the same kind (two runs
each, 32 tokens written): OFF 1,016.50 and 1,007.03, prices `0.03,0.014,0.00084,0.0093` 1,356.12 and
1,548.53, lending off 1,298.13 and 1,544.88, those prices with the room 1,165.58 and 1,138.76.

### Again on newer upstream: `dcd2b02` and `c956b67`

The runs above are on `6584162`; upstream moved twice while this was written up, and this change now sits
on `c956b67` (a long trading piece alone, the scratch's unreachable experts through the copy engine, the
copy engine's round after the packed ones). Each base built and checked in one rig job of its own:

- the code prompt, pinned as under "Exactness" below, upstream's `--save` against upstream, this change
  OFF and ON: KL 0.00e0, 63 of 63 each, at both bases;
- the 17,814 tokens, two rounds of upstream, ON, OFF (same settings as above):

| base | | read tok/s | written tok/s | CPU's experts, ms a piece-layer | scratch / lent | a pair's layer, ms |
|---|---|---|---|---|---|---|
| `dcd2b02` | upstream | 953.87, 1,005.71 | 82.20, 87.63 | 41.4, 39.7 | – | 98.8, 94.5 |
| | ON | **1,107.37, 1,305.18** | 88.41, 86.23 | 22.9, 18.8 | 5.3, 6.7 / 0.5, 0.4 | 84.8, 70.8 |
| | OFF | 1,056.82, 1,065.52 | 85.64, 85.20 | 38.0, 37.6 | 0.1, 0.0 / 3.5, 3.7 | 90.8, 89.5 |
| `c956b67` | upstream | 1,013.97, 1,005.58 | 99.52, 91.48 | 39.9, 40.1 | – | 95.0, 95.4 |
| | ON | **1,235.06, 1,213.94** | 94.58, 82.70 | 22.0, 19.1 | 5.6, 5.6 / 0.6, 0.5 | 75.6, 75.8 |
| | OFF | 914.47, 966.19 | 73.97, 62.91 | 44.6, 39.7 | 0.0, 0.0 / 3.7, 3.6 | 106.0, 97.6 |

The same mechanism at every base. On `c956b67` ON reads 21% faster than upstream (1,224.5 mean for
1,009.8). OFF runs upstream's code (unset, the choice is the same; bit-identical where checked), so its
slower runs there (914.47 and 966.19, its replies 62.91 and 73.97) are not the switch; it ran last in
each round, and why those runs were slower was not looked into. ON's replies after the read were again a little slower than
upstream's (82.70 to 94.58 for 91.48 to 99.52), as on `6584162`.

## The scratch's own room in VRAM: built, measured, taken out

Not part of this change. Built for the measurement as a switch (`KEYHOLE_SCRATCH_ROOM=N`, since
removed) that made a VRAM buffer of N experts for the scratch that the GPU lays out from RAM itself
(`direct.rs`; until now among the indexer's scores, which at a context of 32,768 hold none, the "no slots" of rx9070xt.md), counts it in the load's ledger so it is taken from VRAM's
experts (56 experts = 95.4 MB, some 56 experts fewer in VRAM), and takes that path at any count of
experts in VRAM. It works (the scratch was laid out from RAM from position 4,096 of the read on), but:

- **The room was not what was missing.** The scratch the CPU packs already has room in the batch's rows
  (`Grouped::to`): with the host's prices and no room the scratch took 5 to 7 experts a piece-layer that
  way, packing 1.1 to 1.6 ms of the CPU's time. The "no slots" applied only to the GPU-from-RAM path.
- **That path costs this PC more than it saves.** It has the GPU take the store's RAM (13.9 GB in 13
  pieces, on a thread, from the first long piece): the engine's host-visible GPU memory went from about
  1 GB to 13.9 to 15.0 GB, the read lost 25% against the same prices without it, and on the code prompt,
  where the taking runs beside the reply, the reply was written at half the speed. Reading RAM over
  PCIe 3.0 (13.5 GB/s, 0.13 ms an expert) is fast enough; taking the RAM for it is the cost.

So the switch was dropped; its numbers are kept here and in `docs/negative-results.md`. The "ON + room 56"
rows above are that switch's runs.

## Exactness

`--save` with main, `--follow` with each build, the experts held still:

| check | main → main | OFF → main | ON → main |
|---|---|---|---|
| code prompt, `--tokens 64 --still --batch 256 --vram-gb 9` (no head) | KL 0.00e0, 63 of 63 | **KL 0.00e0, 63 of 63** | KL 0.00e0, 63 of 63 |
| 17,814 tokens, `--tokens 32 --still --vram-gb 12` (no head) | KL 1.45e-3 (96.8%), 5.86e-4 (100%) | 1.59e-3, 3.09e-3 (96.8%) | 3.84e-3 (93.5%), 1.74e-3, 3.07e-3 (96.8%) |
| the same with `KEYHOLE_VRAM_CPU=0` in every run | 9.11e-4 (96.8%) | 9.90e-4 (96.8%) | 6.60e-4 (96.8%) |

Off, the code prompt is bit-identical with main; the long read is not repeatable even main against main
(its pairs read RAM's experts through the scratch and the moves as RAM holds them when they get there),
so OFF and ON there are judged against that floor: both lie inside main's own spread. ON is not exact by
design: experts computed by the GPU instead of the CPU, and the CPU no longer computing VRAM's lent
experts, sum in another order. The plain runs' 64-token replies after the long prompt differ between any
two runs, OFF included (text hashes repeat only by chance), for the same reason.

`cargo test --release --offline --no-fail-fast` (manifest `engine/Cargo.toml`), this change on `c956b67`:
233 passed, 0 failed, 1 ignored. Two new unit tests: the prices' parsing; the balance on a piece-layer
shaped as this PC's (the reference prices send nothing, this PC's send the most picked until the CPU is
no longer the bound, at most `most`, nothing where the GPU is the bound). No new build warning.

## What it means

- **The gain is in the prices, and most of it is stopping the loan.** Lending off alone gives 1,396 tok/s
  of the prices' 1,409: on this PC the CPU should never take VRAM's experts in a long read. The prices
  also let the scratch take the few most-picked RAM experts the CPU would otherwise compute.
- **The reply after a long read:** ON 94.9 tok/s mean for OFF's 104.9, lending off 102.5. Within the
  runs' spread (85.67 to 118.34) and not explained; the code prompt's replies, where the balance does not
  run, are unchanged. Worth a longer check before anything is turned on by default.
- **What this change ships:** `KEYHOLE_BALANCE_PRICES`, off by default (unset, the choice and the bits are
  as before), and the balance's line under `KEYHOLE_TIMES`; not the room. Two ways a default could follow, both
  to be judged on the reference PC: prices fitted at the load (the CPU's expert kernel timed on a few
  experts, the GPU's on its stamps) instead of a variable, or the loan turned off where the host has no
  AVX-512. The balance's choice then follows timing, so a read's bits would vary more between PCs; within
  one PC, fixed prices keep the choice a function of the counts alone, as now.
- **For this PC today**, with no new code: `KEYHOLE_VRAM_CPU=0` in the app's switches gives the same
  read speed.

**Not checked:** the reference PC (its CPU is the one the built-in prices fit, so it should see nothing
from OFF and the same as before from its own prices); other model files (UD-Q5_K_M's larger experts move
the prices); contexts past 32,768 (BALANCE_DEPTH not refitted); a served session; with the browser and
Steam closed (about 4.2 GB of other programs' VRAM, the same for every run of a job).

## On the reference PC, and the default since (2026-12-14)

The reference PC (RX 7900 GRE, Ryzen 7 7800X3D with AVX-512), UD-Q5_K_M as the app starts it at a context of
262,144 (`KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`, `--ram-gb 20`, the head), the first 20,000 tokens of the 50,000-token
text of [qwen-read.md](qwen-read.md) read from a fresh context, `KEYHOLE_TIMES=1`; each comparison one rig job, its
runs alternated:

- **Unset, nothing moves:** the chat prompt of 10,000 tokens and 250 tokens written (`--vram-gb 9.5`), the build
  before this change keeping its reply (`--save`) and runs following it (`--follow`): the build before again, 249 of
  249, KL 0.00e0; this change, 249 of 249, KL 0.00e0. `cargo test`: 233 passed, 0 failed.
- **The balance's line** for a pair's first piece of 1,024 past the first pairs: the CPU priced at 4.3 to 5.5 ms for
  70 to 72 experts of RAM, then 3.4 to 4.0 of VRAM's lent (385 to 505 pairs), the GPU at 12.8 ms; the CPU measured
  10.0 to 11.2 ms, the pair 34.5 ms a layer, the GPU's: the built-in prices fit this PC's CPU.
- **Prices:** the built-in ones 1,374.94 (the job's first run) and 1,339.09 tok/s; this document's
  (`0.04,0.0135,0.0008,0.0085`) 1,291.35 and 1,295.45, 4.7% slower: the scratch takes 10 to 16 of RAM's experts to a
  GPU that already sets the pace, and none are lent; the built-in ones with `UP` 0.0109, so that the GPU's prediction
  meets its 15 ms, 1,339.48 and 1,339.97: as the built-in ones.
- **The loan:** on this PC's AVX-512 kernels, lending 1,369.70 (the job's first) and 1,329.47, not lending
  (`KEYHOLE_VRAM_CPU=0`) 1,346.18 and 1,351.62: as fast either way. On the AVX2 kernels (`KEYHOLE_SIMD=avx2`), lending
  1,348.21 and 1,323.05, not lending 1,354.55 and 1,357.21: 1.5% faster without, the CPU's experts 9.0 to 11.1 ms a
  layer for 14.3 to 15.3.

So the default now follows the CPU: the CPU takes VRAM's experts in a long read only where its kernels run on AVX-512,
whose prices the balance has (`batch.rs`, `vram_to_cpu`; `KEYHOLE_VRAM_CPU=1` lends on AVX2 as well, `=0` never). On
this PC nothing changes; on the AVX2 kernels the balance's line says 0.0 of VRAM's experts lent in each of the 20
pieces, and 2.4 to 3.9 with `KEYHOLE_VRAM_CPU=1`. On this document's PC that is the 1,396 tok/s of lending off.
`KEYHOLE_BALANCE_PRICES` stays a choice for a PC's own prices. Not checked here: a PC that has AVX2 alone (this
PC's CPU on the AVX2 kernels stands in for one), and the reply after a long read.
