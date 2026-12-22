# Where a prompt's time goes, and what could halve it

**Status:** A study of where a prompt's time goes (2026-11-26), written as measurement with nothing built, then extended. Where its first sections say a lever was not built, the later sections report what was: see "The batch's rows lent to experts" and, for the drive after the file was written anew, "The file written anew" and "The drive by read size" (2026-11-29). Numbers of the day: [now.md](now.md).

In this file: [In short](#in-short) · [The ranked list](#3-the-ranked-list) · [The batch's rows lent to experts](#the-batchs-rows-lent-to-experts-2026-11-27) · [The file written anew](#the-file-written-anew) · [The drive by read size](#the-drive-by-read-size-one-matrix-a-read-stays-2026-11-29) · [Two pieces a layer at a time](#two-pieces-a-layer-at-a-time-2026-12-04) · [Qwen4-35B-A3B's read: the GPU's part](#qwen4-35b-a3bs-read-the-gpus-part-2026-12-04) · [A long piece's products on the card's matrix units](#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09) · [A long piece's delta rule by chunks](#a-long-pieces-delta-rule-by-chunks-2026-12-12) · [A session's reads after its replies](#a-sessions-reads-after-its-replies-2026-12-14)

A study of 2026-11-26. A prompt is read in
pieces of up to 1,024 positions; the kernel work of the last two days went into a written token. The
question: where a piece's time goes, and what each way of making it shorter would give, cost and risk.
Nothing was built: every run is main's engine as built at 18:15 (main 2d2c8fd's code, `208bb6e` now).
Outputs are in `results/cache/qwen-read/` (not shipped) (a1 to a4 the runs; `run.sh` holds every
engine run's command, `drive.py` splits a run's SSD log by piece, `route.py` counts what pieces of each
size pick; `session-*.txt` are a real session's count lines, below). Every number is one run.

## What holds today

How the engine reads a prompt as it stands (release 0.1.8, 2026-12-11), in the order a piece goes. The sections below
are appended by date; where two disagree the later one holds, and the table after this section gives each one's standing.

**The cut.** Pieces of up to 1,024 positions (`--batch`). Two pieces of 512 or more go through the layers as a pair, the
GPU on one piece's layer up to its picks while the CPU computes the other's experts, the drive reading a layer's experts
once for both: the default since 2026-12-04 (`KEYHOLE_PAIRS=0` off), Flash-Next's 12,500-token read 24 to 25% shorter
([2026-12-04](#two-pieces-a-layer-at-a-time-2026-12-04)); a server's call carries a pair, so checkpoints come every 2,048
positions. A shorter piece of 32 or more goes as its two halves, one half's CPU experts under the other's layer
(`KEYHOLE_HALVES_FROM=N`, 0: none; [2026-12-06](#what-a-session-reads-2026-12-06)); from 2026-12-07 to 2026-12-14 one that trades
too, which now goes alone where it is long.

**The path, by length** (a piece read as halves counts a half's positions). Up to 8 positions: as a step goes
(`step_inner`). 9 to 63: the VRAM experts position by position, with a step's bits. 64 to 511: by expert, each expert's
rows read once for the positions that picked it, a step's bits still (`KEYHOLE_BY_EXPERT_FROM=N`, 0: by position); a K-quant
file's on AMD's cards from 32, or 24 in halves, and with a piece's K-quant products and delta rule in faster kernels, the
same bits ([2026-12-22](#short-pieces-in-the-experts-form-and-long-pieces-in-f32-2026-12-22)): all of
the experts' work on unsloth's K-quant files, UD-IQ4_XS in pieces of 300 at 798.32 tok/s for 524.19
([2026-12-10](#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10)), gate and up alone on the 4-bit-experts and
8-bit files, 3.8 to 10.0% on the first ([2026-12-11](#the-4-bit-experts-and-8-bit-files-short-pieces-gate-and-up-by-expert-with-a-steps-bits-2026-12-11));
Flash-Next keeps the way by position. 512 or more, a long piece: the VRAM experts by expert; RAM's most picked through a
scratch the GPU lays out from RAM, as many as leave the CPU no longer than the GPU (`KEYHOLE_BALANCE=0`: from 32
positions), the RAM taken at the first long piece and the CPU's K-quant experts priced by their bytes, so that unsloth's
files with Q6_K get it too ([2026-12-13](#ud-q5_k_ms-long-read-the-scratch-from-ram-and-the-balance-2026-12-13)); where a pair waits for the GPU and RAM holds every expert VRAM lacks, the CPU takes VRAM's experts that RAM
holds (`KEYHOLE_VRAM_CPU=0`); the indexer's scores in a kernel of their own (`KEYHOLE_LONG_SCORES=0`); UD-IQ4_XS's
experts a thread a row (`KEYHOLE_KQ_ROWS=0`; [2026-12-08](#a-long-read-deep-in-a-context-the-scratch-from-ram-the-indexers-scores-the-k-quant-experts-2026-12-08)).
On Qwen4-35B-A3B the dense products (but the output matrix) and the experts by expert (but UD-IQ4_XS's) go on the
matrix units (`KEYHOLE_MMA=0` off, `KEYHOLE_MMA_FROM=N`, 512), +13.2 to +24.2% on 50,000 tokens at a full context's load
([2026-12-09](#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09)); on RDNA3's cards all but Q8_0's longest rows,
and the K-quants' experts, are faster in f32 off them (`KEYHOLE_MMA_FLOATS=0`: on them; [2026-12-22](#short-pieces-in-the-experts-form-and-long-pieces-in-f32-2026-12-22));
Flash-Next is started with `KEYHOLE_MMA=0`.
A long piece's delta rule goes by chunks of 32 positions, every chunk's own part at once, and a pair's balance prices the
GPU's layer at what it then takes (`KEYHOLE_DELTA_CHUNK=0` off, `KEYHOLE_DELTA_CHUNK_FROM=N`, 512): 50,000 tokens at a
full context's load +17.0% on UD-IQ4_XS and +7.9% on the 4-bit-experts file; UD-Q5_K_M, whose pairs wait for the
CPU's experts, no faster in the last pairs ([2026-12-12](#a-long-pieces-delta-rule-by-chunks-2026-12-12)). Its walk
and prep hold fewer registers and less workgroup memory, so that the card runs more of their workgroups at once: 0.79
and 0.46 ms a layer-piece of 2,048 for 1.04 and 0.63, the same words
([2026-12-19](#a-long-pieces-delta-rule-with-every-workgroup-at-once-and-where-the-attentions-time-goes-2026-12-19)).
**Its trades.** A piece of 1,024 positions trades experts between RAM and VRAM, a shorter one nothing, where RAM holds
every expert VRAM lacks (`--trades N`; elsewhere from 256); the experts written tokens used keep their places
(`KEYHOLE_WRITTEN=rank`: ranked first by their written uses), and the others trade by the piece's picks for a lead of a
64th of its positions (`KEYHOLE_PICKS_LEAD=2`: of 2). A long piece that trades goes alone (`KEYHOLE_TRADING_HALVES=1`: as its halves), and a long
piece's scratch experts in RAM the GPU does not reach go through the copy engine as the file has them
(`KEYHOLE_SCRATCH_RAW=0`): reads after a reply 8.4% shorter in a cycle of them on UD-Q5_K_M, a fresh 50,000 tokens 8.2%
faster, and in real sessions the reads 6.4% shorter on UD-IQ4_XS and 7.8% on UD-Q5_K_M on the same mix of reads
([2026-12-14](#a-sessions-reads-after-its-replies-2026-12-14)).
A long piece's last bits are not a step's: its sums follow what RAM holds and how the work is split. A piece that trades
has its moves copied by the card's copy engine beside the queue's work, the layer's next experts waiting on the GPU for
them (`KEYHOLE_READ_MOVES_DMA=0` off): UD-Q5_K_M's 50,000 tokens at a full context's load +3.6%, a pair's layer 1.6 ms
shorter ([2026-12-12](#a-long-pieces-moves-by-the-copy-engine-2026-12-12)).

**The speeds that stand**, release 0.1.8 as the app starts each file ([now.md](now.md); [vs-llamacpp.md](vs-llamacpp.md#keyhole-018-three-of-unsloths-files-2026-12-11)),
tok/s for UD-IQ4_XS, UD-Q4_K_XL and UD-Q6_K_XL: 1,200 tokens in pieces of 150, 669.40, 827.90 and 814.14; in pieces of
300, 818.39, 865.48 and 788.45; 100,000 tokens at a context of 131,072, 1,276.57, 1,230.12 and 1,158.04. A scripted
session: 9.2 s on UD-IQ4_XS, 4.5 of it reading. Not measured on 0.1.8, this record's latest: the 4-bit-experts and 8-bit
files in pieces of 300, 908.38 and 740.09 (2026-12-11); 50,000 tokens at a full context's load (16-bit keys, 262,144),
the 4-bit-experts file 1,317.58 (2026-12-09). Flash-Next's code prompt:
last on 0.1.5's engine, 190.36 with the CPU's VRAM experts limited as they now are (2026-12-09).

**Deep in a context**, at a full context's load, UD-IQ4_XS's pair-layer took 46.3-46.9 ms at the start of 100,000 tokens
and 48.2-49.8 at the end, where before 2026-12-08's six changes it went from 56.9-58.5 to 63.1-64.5. **Right after a
load** a read waits for the drive, since RAM's experts are still being read from it: the code prompt at 998.97 tok/s on
0.1.8 ([qwen4-35b.md](qwen4-35b.md), "Where a written pass's time goes on release 0.1.8"). The embedding table (515 MB)
is read during the load, where a process's first call paid 207 to 225 ms (2026-12-06); where VRAM holds under a third of
the experts, the first long piece has the driver take the store's RAM, some 5 s, its pairs 4 to 5% slower meanwhile.

**Measured and not built or not kept**: batches of 2,048 as the default, 176.5 tok/s for 150.7 but 247 experts out of
VRAM; `KEYHOLE_LEND`, reads 17 to 26% shorter but the exact reply after one 3.7 to 6.0% slower ([the refill](#the-refill-that-leaves-ram-whole));
the scratch from 8 positions, Flash-Next's code prompt 13.7 s for 12.3, and at 1,899 experts from 16 and 8, 653.97 and
680.40 tok/s for 732.05; neighbouring matrices read together, 1.94 GB/s for 3.61; Flash-Next's experts on the matrix
units, 1.50 and 1.91 µs a pair for 1.12 and 1.15; the step's gate and up looped pair after pair, 685 tok/s for 804; four
pieces a layer at a time, estimated at about 80 s for 133.7. [What a written run would need](#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10)
was priced since and does not pay: down's cost follows its pairs, gate and up gain only from 6 positions ([qwen4-35b.md](qwen4-35b.md#a-written-runs-experts-each-read-once-down-follows-its-pairs-gate-and-up-gain-from-six-positions-2026-12-11-not-built)).

**Overtaken.** The 2026-11-26 study's drive as the floor and its 110.0 tok/s, by [The file written anew](#the-file-written-anew)
(145.34); its items 1 and 3 and its 20 ms a layer not timed apart, by "Two pieces a layer at a time" (the GPU's own, 66
to 74 of 70 to 78 ms); the lent rows' first verdict, by [In the launchers' modes](#in-the-launchers-modes); Qwen4-35B-A3B's
read figures, by each later section (668.82 tok/s on 2026-12-04, 847.97 on 2026-12-06); 2026-12-06's short piece by expert, not taken, by 2026-12-10.

**Not checked**: a real session on the 4-bit-experts and 8-bit files' short path, or deep in a context by expert;
Flash-Next by expert; the threshold below halves of 32; on 0.1.8, those files' short reads, Flash-Next and a context of
262,144; why Flash-Next's experts are slower on the matrix units, and whether the units help its read; 254,000 tokens.

## The sections, by date

| Date | Section | Result | Standing |
|---|---|---|---|
| 2026-11-26 | [In short](#in-short) | Flash-Next's piece of 1,024: 111 to 165 ms a layer, the drive busy 73 to 97% | overtaken by "The file written anew" and "Two pieces a layer at a time" |
| 2026-11-26 | [A real session, by its count lines](#a-real-session-by-its-count-lines) | reading 13% of a session, long reads at 138 tok/s | history |
| 2026-11-26 | [1. The split of a piece of 1,024](#1-the-split-of-a-piece-of-1024) | the code prompt at 110.0 tok/s | overtaken by "The file written anew" and "Two pieces a layer at a time" |
| 2026-11-26 | [2. What it could become](#2-what-it-could-become) | batches of 2,048: 176.5 tok/s for 150.7, 247 experts out of VRAM | negative (a flag); the pairs took its place |
| 2026-11-26 | [3. The ranked list](#3-the-ranked-list) | two pieces a layer at a time first, about 102 s for 133.7 | overtaken by "Two pieces a layer at a time" |
| 2026-11-26 | [What is not tested](#what-is-not-tested) | every number one run | history |
| 2026-11-27 | [The batch's rows lent to experts](#the-batchs-rows-lent-to-experts-2026-11-27) | `KEYHOLE_LEND`: the exact reply after a lent read 3.7 to 6.0% slower | negative: a switch no launcher sets |
| 2026-11-29 | [The drive by read size](#the-drive-by-read-size-one-matrix-a-read-stays-2026-11-29) | joined reads 1.94 GB/s for 3.61; the file written anew, 145.34 tok/s | holds (joined reads negative) |
| 2026-12-04 | [Two pieces a layer at a time](#two-pieces-a-layer-at-a-time-2026-12-04) | a read 24 to 25% shorter | holds: the default |
| 2026-12-04 | [Qwen4-35B-A3B's read: the GPU's part](#qwen4-35b-a3bs-read-the-gpus-part-2026-12-04) | 483.46 to 668.82 tok/s | holds; its numbers overtaken by the later sections |
| 2026-12-06 | [Qwen4-35B-A3B's read by length](#qwen4-35b-a3bs-read-by-length-and-where-a-layer-waits-2026-12-06) | its three changes, the n-gram rows read ahead among them: 800.39 to 847.97 tok/s | holds; its numbers overtaken |
| 2026-12-06 | [What a session reads](#what-a-session-reads-2026-12-06) | halves: a session's reading 6.2 s for 6.7 | holds; its numbers overtaken by 0.1.8's |
| 2026-12-06 | [A read where VRAM holds few experts](#a-read-where-vram-holds-few-experts-2026-12-06) | at 1,899 experts 755.33 tok/s for 727.91 | holds; overtaken by the tiles and the later sections |
| 2026-12-06 | [The CPU's product in tiles](#the-cpus-product-of-an-expert-over-its-columns-in-tiles-2026-12-06) | at 1,899 experts 822.29 tok/s for 736.20 | holds |
| 2026-12-08 | [A long read deep in a context](#a-long-read-deep-in-a-context-the-scratch-from-ram-the-indexers-scores-the-k-quant-experts-2026-12-08) | UD-IQ4_XS, 100,000 tokens: 1,059.98 tok/s for 838.37 | holds; its speeds overtaken by the matrix units |
| 2026-12-09 | [A long piece's products on the matrix units](#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09) | the 4-bit-experts file 1,317.58 tok/s for 1,116.23 | holds, on Qwen4-35B-A3B |
| 2026-12-09 | [Flash-Next on the 0.1.5 release's engine](#flash-next-on-the-015-releases-engine-the-cpus-vram-experts-and-the-matrix-units-2026-12-09) | the CPU's VRAM experts limited: 190.36 tok/s for 173.39 | holds |
| 2026-12-10 | [A short piece's experts by expert](#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10) | pieces of 300: 798.32 tok/s for 524.19 | holds; its written run priced since, negative |
| 2026-12-11 | [The 4-bit-experts and 8-bit files' short pieces](#the-4-bit-experts-and-8-bit-files-short-pieces-gate-and-up-by-expert-with-a-steps-bits-2026-12-11) | pieces of 300: 908.38 tok/s for 825.58 | holds |
| 2026-12-12 | [Even pieces](#even-pieces-a-lone-piece-and-a-short-last-one-cut-into-a-pair-2026-12-12) | 1,300 and 1,500 tokens: 906.6 and 966.0 tok/s for 769.2 and 773.0; the code prompt in pieces of 1,024 960.28 for 810.45 | holds |
| 2026-12-12 | [A long piece's moves by the copy engine](#a-long-pieces-moves-by-the-copy-engine-2026-12-12) | UD-Q5_K_M's 50,000 tokens: 1,251.41 tok/s for 1,208.35; UD-IQ4_XS +1.4% | holds: the default |
| 2026-12-12 | [A long piece's products on the matrix units: where the time goes](#a-long-pieces-products-on-the-matrix-units-where-the-time-goes-and-the-limbs-made-once-2026-12-12) | limbs made once: Q8_0's and Q5_K's largest product 9.5 and 12.6% faster, Q6_K and IQ4_XS not; some 2% of a read | negative: not taken |
| 2026-12-12 | [A long piece's delta rule by chunks](#a-long-pieces-delta-rule-by-chunks-2026-12-12) | 50,000 tokens: UD-IQ4_XS 1,441.09 tok/s for 1,231.47; UD-Q5_K_M no faster | holds: the default |
| 2026-12-13 | [UD-Q5_K_M's long read: the scratch from RAM and the balance](#ud-q5_k_ms-long-read-the-scratch-from-ram-and-the-balance-2026-12-13) | a session-shaped 50,000 tokens: UD-Q5_K_M 1,124.1 tok/s for 1,068.3, UD-Q4_K_M 1,329.7 for 1,268.8; UD-IQ4_XS as before | holds: the default |
| 2026-12-13 | [A long piece's moves packed on the copy engine's thread](#a-long-pieces-moves-packed-on-the-copy-engines-thread-2026-12-13) | a session-shaped 50,000 tokens: UD-Q5_K_M 1,154.48 and 1,162.71 tok/s for 1,101.10 and 1,108.48, UD-Q4_K_M 1,303.15 for 1,238.12, UD-IQ4_XS 1,344.39 and 1,346.54 for 1,285.52 and 1,297.73 | holds: the default |
| 2026-12-14 | [A session's reads after its replies](#a-sessions-reads-after-its-replies-2026-12-14) | after a reply, with the replies written: the cycle's 24 reads 22.28 s for 24.32 on UD-Q5_K_M (reads of 330 and 700 tokens 21 and 19% shorter, a whole pair as before), 20.75 for 22.11 on UD-IQ4_XS; a fresh 50,000 tokens 1,269 tok/s for 1,173; in real sessions, the reads of the session before 6.4% shorter at its speeds by size on UD-IQ4_XS, 7.8% on UD-Q5_K_M | holds: the defaults |
| 2026-12-18 | [A long piece's products on NVIDIA's matrix units](#a-long-pieces-products-on-nvidias-matrix-units-the-same-arithmetic-in-products-of-16-x-16-x-32-2026-12-18) | the kernels for int8 products of 16 x 16 x 32, every output the CPU's on this card in NVIDIA's arrangement and on an RTX 3070 Laptop GPU; AMD's kernels word for word as before | on by default on NVIDIA's cards where the load's own check passes: the laptop's read of 8,192 tokens 40% faster |
| 2026-12-19 | [UD-IQ4_XS's experts by expert a thread a row](#ud-iq4_xss-experts-by-expert-a-thread-a-row-a-rows-sums-in-eight-parts-2026-12-19) | 0.298 us a pair for 0.563 in pieces of 2,048, every output the read's kernel's; 100,000 tokens 1,787.65 tok/s for 1,666.05 and 1,686.73; pieces of 150 and 300 3 to 9% faster | on by default on AMD's cards where gate and up are IQ4_XS; slower on the other files' short pieces |
| 2026-12-19 | [A run's products on AMD's units in kernels placed for their threads](#a-runs-products-on-amds-units-in-kernels-placed-for-their-threads-2026-12-19) | a layer's fixed products 5.79 us a position at 2,048 positions for 6.74 (-14%), -20% at 512; the 100,000-token read 1,583.56 and 1,591.17 tok/s for 1,522.59 and 1,525.86 | holds: the default on AMD's units |
| 2026-12-19 | [A long read's hand-offs, its convolution and where its time goes kernel by kernel](#a-long-reads-hand-offs-its-convolution-and-where-its-time-goes-kernel-by-kernel-2026-12-19) | the CPU's sums into VRAM, the convolution a thread a channel and position, h′ read where the GPU copied it, the guesses left out where they ask for nothing, a piece's rows and the head's over the pool: the long read 1,597.65 and 1,585.77 tok/s for 1,529.94 and 1,525.99, the app's 1,603.53 for 1,546.89; `KEYHOLE_TIMES=3` | holds: the defaults; the copy engine's h′ not kept |
| 2026-12-19 | [A long piece's delta rule with every workgroup at once](#a-long-pieces-delta-rule-with-every-workgroup-at-once-and-where-the-attentions-time-goes-2026-12-19) | the walk 0.79 ms a layer-piece of 2,048 for 1.04, the prep 0.46 for 0.63, the same words; the attention's time measured on a real read, not changed | holds: the default |
| 2026-12-19 | [The four sections together](#the-four-sections-of-2026-12-19-together) | 100,000 tokens 1,857.82 and 1,856.99 tok/s for 1,531.67 and 1,547.84 (+20.0 to +21.3%), the app's configuration +19.4%, pieces of 150 and 300 +4.9 and +4.5%, UD-Q5_K_M's long read +7.7%, writing as before; every gate as before | holds: the default |
| 2026-12-22 | [Short pieces in the experts' form, and long pieces in f32](#short-pieces-in-the-experts-form-and-long-pieces-in-f32-2026-12-22) | on UD-IQ4_XS, UD-Q5_K_M, UD-Q4_K_M and GSQ-RCO Q3_K pieces of 150 19 to 26% faster with the same bits, 16,384 tokens 10 to 25% with other last bits; a chat's reads of 96 and 330 tokens 28 and 21% shorter | holds: the default on AMD's cards, the long pieces' on RDNA3's |
| 2026-12-22 | [A prompt's n-gram rows: held, asked for first, and before the experts that leave](#a-prompts-n-gram-rows-held-asked-for-first-and-before-the-experts-that-leave-2026-12-22) | a chat's reads of 330 and 700 tokens 7 and 6% shorter, waiting 12 and 33 ms for their rows for 29 and 61; 16,384 tokens 0.5%; where a served long read is slower than `run`'s | holds: the default |

## In short

- **A piece of 1,024 is three things one after the other, with the drive under all of them**: the
  GPU's fixed part and the read-back of the picks (58 to 64 ms a layer), the moves (0 to 25), the CPU's
  experts (52 to 76); 111 to 165 ms a layer, 5.3 to 7.9 s a piece. The GPU's kernels alone take 37 of
  those 58 to 64 ms (`engine timing`); 20 to 26 ms a layer are the hand-off and the CPU's work on what
  comes back, not timed apart.
- **The drive is the floor, and it is nearly reached.** A piece reads 6,600 to 12,800 experts (18 to 35
  GB) from the SSD at 4.6 to 4.8 GB/s: the drive is busy 73 to 97% of the piece. The code prompt's
  first piece: 7.66 s of 7.93. The records' "SSD 2.4 to 4.6% of the picks" are only the picks whose
  read had not begun when they were wanted: the read-ahead brings the rest into RAM first, and they
  count as RAM's. So anything that makes the GPU or the CPU faster gains at most what the drive leaves:
  0.3 s of the code piece's 7.9, 0.7 to 1.5 s of an encyclopedia piece's 5.2 to 7.0.
- **What moves the floor is reading each expert for more positions.** Batches of up to 2,048 (a flag,
  measured): the 2,743-token text in 15.5 s for 18.2 and 17.7 (176 tok/s for 151 and 155), the code
  prompt in 9.5 s for 12.3 and 12.4 (143 for 110 and 109); the drive read 25% fewer experts in both.
  But it takes 247 experts from VRAM, and over real1 that costs the replies about what
  it gives the reading: not worth it as a default. (Built since, behind a switch: the rows' part past
  1,024 positions holds experts while no longer piece runs, which keeps that read's speed for all but
  13 to 30 experts: "The batch's rows lent to experts", below.)
- **What could halve it**, by these numbers (estimated, nothing built): a piece read layer by layer
  over several pieces of 1,024 positions (the rows stay as they are; each expert read from the drive
  once for all of them), with the GPU's fixed part of one piece under the CPU's experts of another.
  Ranked list and its seconds below. The one to build first is the first half of that: two pieces of
  1,024 a layer at a time, whose gain the batch of 2,048 has already measured (24% of a piece),
  without its VRAM.

## A real session, by its count lines

The server's log (`results/cache/code.log`) holds a line of record for each request
and a line where each piece ends ("now msg_N: read D of F in S s"): counts and seconds only, which is
all that was read of it (`grep -E` on those two forms; `session-requests.txt`, `session-pieces.txt`).
47 requests, context 65,536, `KEYHOLE_IQ4` and `KEYHOLE_KV16` (3,766 experts in VRAM at load):

| reads | requests | tokens | seconds | tok/s |
|---|---|---|---|---|
| fewer than 256 tokens (a tail: one piece that trades nothing, the old way) | 33 | 1,801 | 51.4 | 35 |
| 256 to 1,023 | 7 | 4,286 | 44.5 | 96 |
| 1,024 or more | 7 | 36,924 | 267.7 | 138 |
| all | 47 | 43,011 | **363.5** | 118 |

Writing took 2,358.9 s (86,940 tokens): reading is 13% of the session, and the long reads three
quarters of it. The read of 18,513 tokens after Claude Code compacted the conversation, by piece:
9.5 and 9.3 s for the first two, then 5.7 to 8.2 s (7.0 on average, 146 tok/s) for the next 16 out to
position 18,432, and 3.1 s for the tail of 81. The pieces do not slow as the context grows past 2,050
positions (where the indexer starts choosing). The first request of 1,682 tokens: 8.5 s for its first
1,024 and 7.3 s for the other 658.

## 1. The split of a piece of 1,024

The `read` and `code` words of `results/cache/qwen-read/run.sh` (the `read` word of an earlier study as it
was, plus the SSD log and the routing):

```
KEYHOLE_TIMES=1 KEYHOLE_SSD_LOG=OUT.bin $E run $MFLASH $WARMQ $C/qwen-engine/wiki-tokens.bin --tokens 20 --ctx 32768 --batch 1024 --ram-gb 24 --no-wait 0 --learn ROUTE.bin
KEYHOLE_TIMES=1 KEYHOLE_SSD_LOG=OUT.bin $E run $MFLASH $WARMQ $C/qwen-engine/code.bin      --tokens 20 --ctx 32768 --batch 1024 --ram-gb 24 --no-wait 0 --learn ROUTE.bin
python -I ssdprobe/ssdlog.py OUT.bin          # where the run starts in the log's clock (its longest idle gap)
python -I results/cache/qwen-read/drive.py OUT.bin START SECONDS...    # each piece's reads, from its ms a layer x 48
```

(`a1-split.txt`; the same two runs again in `a2-timing-repeat.txt`: 17.7 s for 18.2 and 12.4 for
12.3, the drive's reads 24,144 for 23,729 and 17,973 for 18,039.) The code prompt's split was already
in the records (`d3-code-mine.txt` of another study: the same build at a context of 65,536, 58.3,
21.6 and 77.6 ms a layer where this run has 59.6, 24.6 and 75.6); what is new is the drive under it
and the text.

| ms a layer (x 48 = the piece) | the text, 0 to 1,024 | the text, 1,024 to 2,048 | the text, 2,048 to 2,743 | the code, 0 to 1,024 | the code, 1,024 to 1,354 |
|---|---|---|---|---|---|
| until the picks are read: the GPU's fixed part, the read-back, the CPU's look at it | 57.6 | 63.5 | 49.5 | 59.6 | 23.5 |
| the moves (and the shared expert's submission) | 0.1 | 9.0 | 5.6 | 24.6 | 0.8 |
| the scratch (RAM's experts that 32 positions or more picked, through the GPU) and VRAM's experts' tables | 1.4 | 5.1 | 1.4 | 5.4 | 0 |
| the CPU's experts, with the waits for the drive | 51.8 | 67.2 | 50.9 | 75.6 | 59.5 |
| a layer | 110.9 | 144.8 | 107.4 | 165.2 | 83.8 |
| the piece, s | 5.32 | 6.95 | 5.16 | 7.93 | 4.02 |
| VRAM's experts on the GPU's clock (by expert) | 16.0 ms, 2.11 us a pair | 15.1, 2.34 | 11.6, 2.38 | 23.2, 3.36 | (the old way) |
| of the piece's picks, VRAM's | 74.0% | 62.7% | 69.9% | 67.4% | |
| the drive: experts read during the piece | 6,737 (18.6 GB) | 9,412 (26.0) | 7,580 (21.0) | 12,819 (35.4) | 5,220 (14.4) |
| the drive busy | 3.86 s, 73% | 5.48, 79% | 4.50, 87% | 7.66, 97% | 3.16, 79% |
| the main thread waited for it | 0.02 s | 0.05 | 0.18 | 1.07 | 1.51 |

The prompts as a whole: the text 2,743 tokens in 18.2 s = 150.7 tok/s, picks VRAM 68.7%, RAM 28.9%,
SSD 2.4%; the code 1,354 in 12.3 s = 110.0 tok/s, picks 67.7%, 27.7%, 4.6%. Experts in VRAM 3,473 (the
budget read 15.61 GB on that load) and 3,570.

- **The GPU's fixed part**: `engine timing $MFLASH $WARMQ --ctx 4096 --batch 1024` (`a2-timing-repeat.txt`):
  a run of 1,024 from position 0 alone takes 2.06 ms a position, of which 0.35 are VRAM's experts the
  old way (a piece of 512 or more computes them by expert instead) and 1.15 the Q8_0 products (2.8 T
  multiply-adds a second, a quarter of the card's fp32 rate); the delta rule 0.28, the IQ4_NL products
  0.29, the attention 0.07, all else 0.11. So 36.5 ms a layer for 1,024 positions, and about 0.9 more
  for the router run ahead on h′ (the guesses); the piece measures 57.6. **The other 20 ms a layer were
  not timed apart.** By reading `piece`: the copies of the picks, h′ and the guesses to RAM (12.7 MB,
  some 0.5 ms), turning 2.6 million words of h′ into floats, and choosing the ten guesses of each of
  1,024 positions (a sort of 512 a position) are all on the main thread, perhaps 7 to 9 ms; the rest
  is not accounted for (the GPU's clock between two layers, its kernels slower after 50 ms idle, or
  something else). At 2,048 positions it is 111.1 ms for some 78 by the kernels: it grows with the
  positions, so it is not a fixed latency. One timing line (GPU timestamps around a piece's first
  submission of a layer, the CPU's clock around the parse and the guesses) would settle it.
- **The CPU's experts**: 2,300 to 2,700 picks a layer outside VRAM and the scratch, 22 to 27 us a pick
  with the expert's read from RAM (45 us, shared by its picks) included: the records' 24. The waits
  for the drive are inside this line: 1 to 4 ms a layer on the text, 22 on the code's first piece.
- **The drive**: 921,600-byte reads, eight in flight, 4.6 to 4.8 GB/s (4.2 to 4.3 in the runs of 2,048, beside
  other work). The read-ahead (the next layer's router on this layer's h′, ten guesses a
  position) asks for 25,858 experts in the text's run, 20,211 of them already in RAM. A piece needs
  about 280 experts a layer that VRAM lacks (`route.py`: the text 278, the code 273, with VRAM holding
  each piece's own most picked); RAM, 8,642 experts for all 48 layers, cannot keep a piece's 13,000:
  as the piece goes through the layers RAM makes room with the layers it is done with, so the next
  piece finds the first layers' experts gone and reads them again.
- **The moves** are worth their time when the text is unlike what VRAM holds: on the code (a warm-up of
  encyclopedia text) VRAM holds 10% of the picks by the warm-up's own choice and 67% after the moves
  (`route.py`, the warm-up's hot set against the piece's own); they cost 1.2 s of the 7.9.
- **A piece under 512 positions goes the old way** (VRAM's experts by position, no scratch) and re-reads
  what the piece before read: the code's last 330 positions take 4.0 s (82 tok/s), 5,220 experts read;
  in the session, 490 positions in 7.7 s and 329 in 6.6.

## 2. What it could become

### A batch's RAM experts on the GPU

It is half built: a piece of 512 or more sends RAM's experts that 32 positions or more picked
through a scratch to the GPU (qwen4.rs, "A long piece"). The premise, an expert serving about
20 positions in a batch of 1,024, holds for all of a layer's picked experts (26 on the text, 19 on the
code); **for those VRAM lacks it is 7 to 10** (`route.py`, VRAM holding each piece's most picked): of
their picks, 83% (text) and 73% (code) are of experts picked 8 times or more, 14% and 11% of 32 or more.

What an expert costs each way, from these runs and the records: on the CPU 45 us and 17 to 22 us a
pick; through the scratch 0.09 ms of packing on the CPU (from the store into memory the GPU copies
from: the memory's rate, both ways) and 0.096 ms of the GPU's copy (2.76 MB at 28.8 GB/s), then 2.1
to 3.4 us a pick on the GPU. The scratch is packed before the CPU starts its own experts and each round
waits for the copy of the one before, so it is on the layer's path: it pays for an expert of 8 picks
or more on the CPU's side, and the GPU idles 36 to 52 ms a layer while the CPU works.

**Where the scratch's room comes from** is not the question: it lives in the mixers' and the VRAM
experts' rows, idle between a layer's router and the next layer, and holds 32 experts at 1,024
positions (more at 2,048: the rows grow). The 500 MB kept free (`MARGIN`) are for Windows and the
allocator; a batch's rows (620 MB) are what a batch of 2,048 doubles.

**What it can give: the drive's slack, no more.** The code's first piece has 0.3 s of it; the text's
pieces 0.7 to 1.5 s.

**Measured with the switch that exists** (`read:--scratch-from,8 code:--scratch-from,8`,
`a4-scratch8.txt`): RAM's experts of 8 picks or more through the scratch.

| ms a layer | the text's three pieces: from 32 (a1) | from 8 | the code's first piece: from 32 | from 8 |
|---|---|---|---|---|
| until the picks are read | 57.6, 63.5, 49.5 | 49.8, 57.9, 47.3 | 59.6 | 57.9 |
| the scratch: waiting for the GPU's copy before, packing, the rest | 0, 0.9, 0.5; 0.2, 4.1, 0.8; 0, 1.0, 0.4 | 16.0, 17.7, 1.9; 16.3, 23.0, 4.0; 8.0, 13.6, 3.6 | 0, 3.7, 1.7 | 26.4, 22.1, 7.5 |
| the CPU's experts | 51.8, 67.2, 50.9 | 20.6, 30.5, 37.2 | 75.6 | 46.3 |
| a layer | 110.9, 144.8, 107.4 | 106.1, 139.1, 114.1 | 165.2 | 181.5 |
| the prompt | 18.2 s (17.7 the repeat) | 18.1 | 12.3 (12.4) | **13.7** |

The CPU's part falls by 30 to 34 ms a layer and the scratch's takes all of it back. Two things put the
scratch on the layer's path: the CPU packs every scratch expert before it starts its own (0.09 to 0.11
ms each, at the memory's rate), and a round's copy waits in the GPU's one queue behind the layer's VRAM
experts, so the next round's packing waits for it (16 to 26 ms a layer). On the code, where the drive
is the path, it is 11% slower, as the record said of 16 and 8 before. The cure would be RAM the GPU
copies from by itself (the store's 24 GB as `Gpu::host` memory in VRAM's layout, the second pass's
"What a token spends in no layer": no packing, the copy alone), and even then it gives the drive's
slack: not worth its 24 GB in the driver's hands at 1,024. At 2,048 and more an expert serves twice
as many positions and the scratch already pays as it is (the batch of 2,048 below).

One thing this run shows beside its question: "until the picks are read" is 2 to 8 ms a layer shorter
when the GPU computes the scratch's experts while the CPU works. The GPU then idles less before the
next layer's kernels. That fits part of the 20 ms being the GPU's state after 50 ms idle; one run,
a hint and not a measurement.

### Which experts VRAM holds while a long prompt is read

Every piece of 256 positions or more trades by `standing`: the experts written tokens used, then the
piece's own most picked. After a compaction the read starts from zero and `reset` puts the written
counts back to the seeded ones (none), so the 18,513-token read traded by its own pieces' counts.
That is right for the read itself: the moves are what makes VRAM serve two thirds of a piece's picks
on a text it was not warmed for (the code: 10% by the warm-up's set, 67% after the moves; the moves
cost 1.2 s of 7.9), and on text it was warmed for they cost nothing (0.1 to 9 ms a layer). Trading
only in a read's last piece would save the moves' 0 to 1.2 s a piece and lose that share. No change
priced here gains; what VRAM should hold for the reply after a long read is the hot-set study's
question (`results/qwen-hot.md`), not the read's.

### The batch's size

Measured, the same build, both prompts in batches of up to 2,048 (`read:--batch,2048 code:--batch,2048`,
`a3-batch2048.txt`):

| | text, 1,024 (two runs) | text, 2,048 | code, 1,024 (two runs) | code, 2,048 |
|---|---|---|---|---|
| experts in VRAM | 3,473; 3,570 | 3,323 | 3,570 | 3,323 |
| the prompt | 18.2 s, 17.7 | **15.5** | 12.3, 12.4 | **9.5** |
| tok/s | 150.7, 154.8 | 176.5 | 110.0, 109.4 | 143.0 |
| experts read from the drive | 23,729; 24,144 | 17,968 | 18,039; 17,973 | 13,467 |
| the drive busy | 13.8 s; 14.4 | 11.7 | 10.8; 10.8 | 8.6 |

The piece of 2,048 of the text, ms a layer: until the picks 111.1, the moves 3.0, the scratch 20.5,
the CPU's experts 60.3: 195 ms for 2,048 positions where two pieces of 1,024 take 256. The CPU's part
halves because the scratch takes more (experts picked 32 times or more carry 50% of the outside picks
at 2,048, 15% at 1,024). The code as one piece of 1,354: 9.0 s where 7.9 + 4.0 were.

Smaller batches, measured in another study: 512 and 256 read the code at 77.9 and 63.7 tok/s.

**Against the replies**: a batch's rows are 605 KB a position (at 65,536 positions 637: the scores' row
grows with the context), so 2,048 takes 247 experts from VRAM, worth 0.3 to 0.9 ms of a written token by
the records (100 experts are 0.13 to 0.35 ms): 1.3 to 3.7% of the session's 2,359 s of writing, 31 to
87 s, against 20 to 25% of its 268 s of long reads, 54 to 67 s. A wash; not a default. (The written
tokens of the 2,048 runs are not comparable: other work ran beside them, 81 us a call.)

## 3. The ranked list

Seconds on a real session's 18,513-token read (133.7 s; 130.6 of it in 18 pieces of 1,024) and on a first
request of 1,700 tokens (1,682: 15.8 s, a piece of 1,024 and one of 658). Estimates scale each piece
by what the runs above measured; "the same bits" is exact mode's: routing exact and waited for, the
lab's picks, the `--still` gates' hashes unmoved (a piece of fewer than 512 positions keeps a step's
bits; a longer one has given a sum order that follows what RAM holds since the long way was built,
and keeps that).

| | what it could give | cost to build | what could go wrong |
|---|---|---|---|
| **1. Two pieces of 1,024 read a layer at a time** (layer-major: the GPU's fixed part of each, then each expert read and computed once for both; the rows stay at 1,024, the second piece's residual, 40 KB a position, waits in a buffer of its own) | the batch of 2,048's 24% of a piece, without its 247 experts: the 18,513 read 133.7 → about 102 s (−31); the first request 15.8 → about 12 (−3.9, one call of 1,682 as the code's 1,354 measured) | high: `piece` becomes a loop of sub-pieces inside each layer (their own read-backs, the trades by both counts, the indexer's ring and the rows' liveness per sub-piece); the server's `feed` sends two pieces a call, so checkpoints and "read D of F" come every 2,048 | a liveness misread hides where only picks and KL guard; checkpoints twice as far apart (a prompt that differs reads up to 2,047 positions again, not 1,023); the head and pictures run through the same functions |
| **2. The same over four pieces** | `route.py`: experts needed outside VRAM fall from 14.6 a position (1,024) to 10.3 (2,048) and 6.2 (4,096); by the measured share the drive reads (0.6 to 0.85 of what is needed), about half of today's; with the scratch taking 75 to 80% of the outside picks the CPU's part falls again. About 4.1 s per 1,024 positions where the text's middle piece takes 6.95 (the session's pieces 7.0): the 18,513 read about 80 s (−54); the first request as item 1 (1,682 positions are two sub-pieces) | item 1's, with 120 MB more for the waiting residuals (about 45 experts) | as item 1; RAM must hold a layer's 355 outside experts at once (1 GB: it does) |
| **3. The GPU's fixed part under the CPU's experts** (the second sub-piece's or the next layer's GPU work while the CPU computes) | at 1,024 today only the drive's slack: 0.3 s of the code's piece, 0.7 to 1.5 s of the text's; over items 1 and 2, where the drive has room, a layer would take about the larger of the GPU's 75 to 80 ms (fixed part and its experts) and the CPU's 20 to 30: about 3.7 s per 1,024 positions, the 18,513 read about 73 s (−61: **the half**); the first request about 9 s (−7), where the drive's reads for 1,682 positions in one go, some 14,500 experts, take 8.7 s | medium on top of item 1 (two sub-pieces' state in flight, events between them) | the CPU's sums reach the next layer later than they are ready; a CPU expert computed for one sub-piece and again for the other is read from RAM twice (45 us each, cheap) |
| **4. The 20 ms a layer between the GPU's kernels and the picks in hand** | up to 0.96 s a piece of 1,024 where the drive leaves room (the text's pieces, not the code's): the 18,513 read 0 to −17 s | small for the timing line that says what it is; small to medium for the cure (the guesses' sort and h′'s parse over the pool's threads, if that is it) | none to the bits (bookkeeping), if the read-ahead keeps its order |
| **5. RAM's experts of 8 picks or more through the scratch** (`--scratch-from 8`, a flag) | measured: nothing on the text (18.1 s for 18.2 and 17.7), 11% slower on the code (13.7 for 12.3); with RAM the GPU copies from by itself, at most the drive's slack (0.3 to 1.5 s a piece) | none as a flag; high for the RAM the GPU reads (24 GB of `Gpu::host`, a second layout) | the packing and the GPU's one queue put the scratch on the layer's path |
| **6. A tiled kernel for the batch's Q8_0 products** (1.15 of the GPU's 1.71 ms a position, at a quarter of the card's fp32 rate) | about 12 ms a layer per 1,024 (−0.6 s a piece) once items 1 to 3 make the GPU the path; nothing before | medium: a kernel, each output's sum in the step kernel's order (the fma rule) | tiling the inner dimension would break a batch's bits against a step's; the batch's and the step's kernels then differ in code |
| **7. Batches of 2,048 (a flag)** | measured: 24% of a piece, the 18,513 read −31 s, a first request −3.9 s | none | the replies lose 247 experts: 31 to 87 s of the session's writing against 54 to 67 s of its reading |
| **8. Tails (33 reads of fewer than 256 tokens, 51 s of the session)** | nothing found: a tail's expert serves one or two positions, which the CPU computes for less than the GPU's copy alone (45 + 22 us against 96) | | |
| **9. No trades in a long read but its last piece** | negative on text unlike VRAM's (the code's VRAM share 10% for 67%); 0 to 1.2 s a piece saved | | |

**The one I would build first: item 1**, two pieces of 1,024 positions a layer at a time. Of all
the list, it is the only gain that is already measured (the batch of 2,048: 24% of a piece, 25% fewer
reads from the drive), it reaches the code-like reads where the drive leaves nothing for items 3 to
6, and it is the frame that items 2 and 3, which together make the half, are built in. Before it, the
timing line of item 4 (one rig job), since it says what an eighth to a sixth of every piece is. Not before it:
anything that only makes the GPU or the CPU faster at 1,024.

## What is not tested

- **Every number is one run** (the 1,024 runs twice, within 3%). Item 1's to item 3's seconds are
  estimates scaled from the batch of 2,048 and `route.py`'s counts; nothing of them is built. The 4,096
  case's drive reads are a ratio carried over from 1,024 and 2,048, not measured.
- **The real session's configuration** (`KEYHOLE_IQ4`, `KEYHOLE_KV16`, a context of 65,536) was not run: the
  runs are at 32,768 without switches. The session's pieces (7.0 s for 1,024) were taken from its log
  with nothing of its text or its routing, so the drive's share in a session's piece is not known; the
  two texts here bracket it (73 to 97% busy).
- **The 20 ms a layer** in "until the picks are read" are not taken apart (it needs a build; none was
  made).
- **Contexts past 2,743 positions** were not run: the session's pieces out to 18,432 positions (5.7 to
  8.2 s, no slower late than early) are the only evidence that a piece costs the same deep in a context.
- **The bits of items 1 to 3** are argued, not shown: the batch kernels give a step's numbers whatever
  the run's length, and the sub-pieces of a layer would run in the order its pieces run now.
- **A batch of 2,048's replies** were not measured beside other work; their cost is the
  records' rate for experts in VRAM.
- No control was run.

## The batch's rows lent to experts (2026-11-27)

The question: pieces of 2,048 read a long prompt faster, but their rows keep experts out of VRAM for
good ("The batch's size", above). Could the rows' part for positions past 1,024 hold experts while no
long piece runs, give them up when one comes and take them back when the reply starts, and what would
that cost the reply's first tokens? Outputs are in `results/cache/read-lend/` (not shipped); `run.sh`
holds every engine run's command.

### The batch's size on the engine as it stands

Main 1b7674e, with one line added to `run` (when the reply's 1st, 10th and 50th tokens were written, and
VRAM's share of their picks so far), one rig job each (`a1` to `a4`):

```
KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/wiki-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --no-wait 0 --batch 1024
KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/wiki-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --no-wait 0 --batch 2048
# and the same two on $C/qwen-engine/code.bin
```

| | text, 1,024 | text, 2,048 | code, 1,024 | code, 2,048 |
|---|---|---|---|---|
| experts in VRAM at load | 3,368 | 3,120 | 3,409 | 3,161 |
| the prompt (2,743 and 1,354 tokens) | 19.5 s, 140.9 tok/s | **16.6 s**, 165.7 | 14.4 s, 94.2 | **10.5 s**, 128.8 |
| the reply, 200 tokens | 35.1 tok/s | 32.7 | 38.1 | 39.1 |
| VRAM's share of the reply's picks | 55.3% | 53.1% | 73.2% | 73.0% |
| the reply's 1st, 10th and 50th token written at | 59, 541, 1,953 ms | 55, 558, 2,050 | 35, 235, 1,263 | 42, 241, 1,243 |
| VRAM's share of the picks up to them | 17.3, 15.1, 37.1% | 16.0, 14.5, 36.0% | 70.2, 80.2, 72.3% | 61.0, 77.8, 74.7% |

- **The gain holds**: 2.9 s of the text's 19.5 (15%) and 3.9 s of the code's 14.4 (27%), where the
  study above had 14 to 17% and 23%. Both prompts read slower than then at either size (18.2 and
  12.3 s at 1,024 then): the hour's PC, not the size.
- **What it costs**: 248 experts fewer in VRAM at both loads, 224 of them the rows' room (1,024
  positions more at 605 KB) and 24 the keys' (at load the keys' room is a batch's, and 2,048 positions
  reach a second slot of each of the 24 shared buffers). After the text the reply found 2.2 points fewer
  of its picks in VRAM, some 10 picks a token more for the CPU: 0.5 ms a token at its 46 to 51 µs an
  expert. It wrote 2.4 tok/s slower, most of it the CPU's rate (45.7 µs an expert in the first run, 51.1
  in the second, with other work on the PC). After the code, 0.2 points fewer and no slower.
- **What a long read leaves the reply.** After the encyclopedia text VRAM held 15 to 17% of the first
  ten tokens' picks at either size: the read's trades fill VRAM with what the text picked, and the
  reply's moves bring in its own (37% by the 50th token, 53 to 55% over 200). After the code, 61 to 80%.

### Built: `KEYHOLE_LEND=N`

A switch, off unless the environment sets it, read where a command asks for pieces of 1,024 or more
(`run`, `serve`, `chat`, `back`; `verify` with `--batch 1024`): the batch's rows are made for N positions
(at most the context's) and a prompt goes in pieces of up to N (`engine/src/qwen4.rs`, the module's
text, `Lend`).

- **Where the rows are.** The rows are 33 buffers (605 KB a position in all), so their part for
  positions past 1,024 is not one piece of memory but 33. All of them go on one block of VRAM, each a
  buffer of its own over the block's memory (`Gpu::block`, `Gpu::alias`), laid out so that each row's
  part past 1,024 positions starts on an expert's slot of 2.76 MB, the shorter rows in the gaps
  (`lay_out`). The slots wholly inside those parts, 208 of them at 2,048 with a context of 32,768 (the
  parts' 224 less what each row's part leaves of a slot), hold experts while no longer piece runs: the
  block is one more home after the 24 shared buffers, of whole layers whose VRAM experts fill the slots,
  the most that any choice of layers fits (`lenders`; 3 layers at 2,048). The kernels are unchanged:
  a layer's experts are in one buffer, as before.
- **Taking and giving back.** A piece of more than 1,024 positions first empties the slots: their
  experts leave VRAM as the ones the keys reach do, counted as gone and read back into RAM behind
  (`lend_out`). The first token written after it fills them again from RAM, of those layers' experts
  the ones written tokens used most, then the ones used most lately (`lend_back`, as `come_back` gets a
  context's experts back): nothing is read from the drive for it. The keys' first room is a piece of
  1,024 positions', and a longer piece makes more (`make_room`).
- **What orders it.** To wgpu the rows and the block's home are separate buffers, so it orders nothing
  between them: a Vulkan barrier (all that was submitted before is done and seen) comes at each change
  of hands, before the rows' first write over the slots and before the first expert written back.
- **The guard.** The kernels check no index. Every run asserts that it files no more positions than
  the rows have room for now (1,024 while the slots are lent: `rows_room`), and after every change the
  table of where experts are is checked against the rows' layout: every expert of the block lies
  inside it and clear of every row's positions a run may file, and none is there while a long piece
  has the room (`lent_right`, `clear_of`). Unit tests: the layout on 2,000 random sets of rows (no two
  rows over each other; every slot lent clear of the first 1,024 positions of every row and in the way
  of some row's whole run; as many slots as the parts hold), the overlap rule at its edges, and the
  choice of layers against every choice on 3,000 small cases (`cargo test`: all 110 pass).

Measured: a prompt and a reply of 200 tokens with the rows lent and as the engine reads by default,
in one rig job each pair, never waiting, a context of 32,768, 24 GB of RAM (`run2.sh`'s words
`text-pair`, `code-pair`, `code-pair2`; outputs `b1` to `b3`):

```
KEYHOLE_LEND=2048 KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/wiki-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --no-wait 0 --batch 2048
KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/wiki-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --no-wait 0 --batch 1024
# and on $C/qwen-engine/code.bin: 1,024 first then lent, and again lent first
```

| | text: lent | text: 1,024 | code: 1,024 | code: lent | code: lent | code: 1,024 |
|---|---|---|---|---|---|---|
| order in the job | first | second | first | second | first | second |
| experts in VRAM at load | 3,383 (208 in the rows' block) | 3,413 | 3,406 | 3,392 (208) | 3,383 (208) | 3,396 |
| the prompt | **16.3 s**, 167.9 tok/s | 19.6 s, 139.8 | 13.9 s, 97.1 | **11.0 s**, 123.2 | **10.5 s**, 128.6 | 14.2 s, 95.6 |
| the slots emptied; filled again from RAM | 0.5 ms; 69.1 ms | | | 0.5 ms; 87.1 ms | 0.6 ms; 68.1 ms | |
| the reply | 31.9 tok/s | 31.1 | 40.0 | 31.8 | 36.4 | 36.9 |
| VRAM's share of the reply's picks | 53.6% | 54.3% | 73.2% | 72.5% | 72.1% | 72.7% |
| the reply's 1st, 10th, 50th token at | 122, 617, 2,060 ms | 55, 543, 2,017 | 30, 226, 1,255 | 145, 396, 1,677 | 111, 323, 1,406 | 32, 299, 1,402 |
| the GPU idle until the CPU's sums, ms a token | 15.95 | 17.10 | 9.74 | 15.52 | 11.83 | 11.77 |

- **The read is the batch of 2,048's.** 16.3 s for the text (16.6 at `--batch 2048` an hour before),
  10.5 and 11.0 s for the code (10.5): 17% and 21 to 26% less than at 1,024 in the same job.
- **The load keeps all but 13 to 30 experts** of what it holds at 1,024, where `--batch 2048` gives up 248:
  the rows' 224 slots less the 208 lent, and the gaps of the block's layout (1.27 GB for 1.24 GB of rows).
- **What the refill costs the reply: its first token, 68 to 87 ms**, the time of writing 208 experts
  from RAM back into the slots (the 1st token at 111 to 145 ms for 30 to 55). Past it the reply finds
  VRAM as the default does, less those 13 to 30 experts: 0.6 to 0.7 points less of its picks in VRAM in
  all three pairs, which by the records' rate (a point is about 0.5 ms a token) is 0.3 ms of a 25 to 32
  ms token. That is under what a run can tell: the reply wrote 0.8 tok/s faster lent on the text and
  0.5 slower on the code when the lent run came first. In the one pair where the lent run came second
  it wrote 31.8 tok/s for 40.0, with the GPU's part the same to 0.1 ms and VRAM's share 0.7 points less;
  what grew was the CPU's experts (54.6 µs an expert for 46.1) and the waits for the drive (7.1 ms a
  token for 3.6, though fewer picks were read from it): the PC in that minute, which the same pair the
  other way round does not show.
- **Why the 12 to 18% of decode that another engine's notes give for a large loan does not hold here**
  (`docs/prior-art.md`, "Strata": a loan of 3.5 GB or more out of 16 GB, its slots also copied into host
  RAM): this loan is 0.57 GB at 2,048, it is given back before the first token is written, and nothing
  of it stays in RAM. The reply then runs with the hot set the load made, less 13 to 30 experts.

**What is the same, and what is not.**

- Without the switch nothing of it is made: the rows are made as before, in the same order and sizes,
  and the gates this can touch hold with their values (`gates.sh`, `g3` and `g4`, on the branch with
  main 9db23e2 merged): `cargo test` 110 passed; `verify ... --vram-gb 9 --still`: 3,255 experts in VRAM,
  all 2,208 picks, `f6619eb5c28cdb77`; the budget-of-8 file: 3,255, all 2,352 picks, `0887f49479e0968f`;
  `back ... --vram-gb 9 --still --batch 4 --tokens 8 --at 40`: the same bits at 9 of 9 rows,
  `2ccb92608d152a86`.
- With the rows lent and their slots holding experts (no piece longer than 1,024), the step's gate
  holds to the bit (`run2.sh verify-lent`, `c1`): `KEYHOLE_LEND=2048 $E verify $MFLASH
  $C/qwen-engine/warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still --batch 1024 --ctx 2048`:
  3,255 experts in VRAM, 196 of them in the rows' block (3 layers), all 2,208 picks, KL 1.3e-9,
  `f6619eb5c28cdb77`; the same command without the switch, the control at that context, the same.
- With long pieces, which add their sums in an order that follows what RAM holds whether lent or not,
  the picks are what must hold (`run2.sh back-lent`, `c2`): `KEYHOLE_LEND=2048 $E back $MFLASH $WARMQ
  $C/qwen-engine/code.bin --tokens 8 --ctx 32768 --ram-gb 24`, three reads of 1,354 tokens, each taking
  the slots (0.1 to 0.8 ms) and each reply giving them back (63.5 to 70.0 ms): all 64,992 picks after
  going back are those of the read from zero, all 56,880 of the control (the first read against the
  last), and the reply's logits the same most likely token at 9 of 9 rows, KL 2.7e-12 (not the same
  bits, as for any read through the scratch).

**A shed's re-read** (`run2.sh shed-lent` and `shed`, `c3` and `c4`, one job each, ten minutes apart):
`KEYHOLE_LEND=2048 python -I lab/shed.py $E $MFLASH $WARMQ --ctx 32768 --ram-gb 24 --no-wait 0`, and the
same without the switch. All checks passed both times (in 119 s and 137 s), with the gate's counts: 4,352
tokens shed to 2,570, and 5,280 to 3,426 with 2,177 read again from token 1,249.

| request | tokens read | lent | not lent |
|---|---|---|---|
| 1 | 1,734 | 11.5 s | 17.8 s |
| 2 | 1,302 | 8.7 | 12.4 |
| 3: the first shed, read from zero | 2,570 | **19.7** | 26.2 |
| 4 | 1,354 | 10.3 | 13.0 |
| 5: the second shed, read from its edge | 2,177 | **15.4** | 19.5 |
| the five | 9,137 | 65.6 s | 88.8 s |

The five requests whose prompts are the same in both runs read in 26% less time, the two sheds' reads
in 25 and 21% less. (These two runs were before the server kept a checkpoint where the system text and
the tools end. With that merged in, main 9db23e2, the run with the rows lent passes all its checks again
with the gate's new counts, `c5`: the first shed read again from token 416, 2,154 tokens in 16.2 s, the
second 2,177 tokens from token 1,249 in 16.1 s.)

**What did not hold: a checkpoint is where a piece ends.** The sixth request's prompt differed from the
context 4 tokens before the end of the fifth's read, and the context went back to its latest checkpoint
before that: 2,065 lent, where the rest of that read (1,361 tokens after the shed's edge, which is kept)
had been one piece, and 3,089 without the switch (pieces of 1,024 and 337). Lent it read 1,392 tokens
again in 8.1 s, for 368 in 4.4. That is a cost of pieces of 2,048, lent or not: a prompt that differs
inside a read's last piece reads up to 2,047 positions again, where pieces of 1,024 read up to 1,023
(the ranked list above names it for its item 1). Here it took back 3.7 s of the 23.2 s the five
requests saved.

**Larger loans** (`run3.sh`, `d2`, one job: `KEYHOLE_LEND=4096`, then `3072` on both prompts, as above).

- **4,096 positions do not fit.** The rows would take 2,525,036,544 bytes of their block, and a buffer,
  here the home of the block's experts, binds at most 2,147,483,647 bytes on this card: the load stops
  with that line before anything is made of it. The largest N that fits is about 3,480. The block's
  slots split over two homes would lift it; that is not built.
- **3,072**:

| | text, lent 3,072 | code, lent 3,072 |
|---|---|---|
| experts in VRAM at load | 3,346 (432 in the rows' block, 5 layers) | 3,341 (432) |
| the prompt | **13.4 s**, 204.0 tok/s (one piece) | 11.6 s, 116.7 |
| the slots filled again | 141.2 ms | 144.5 ms |
| the reply | 32.1 tok/s, VRAM 51.8% of its picks | 39.3 tok/s, 73.4% |
| the reply's 1st, 10th, 50th token at | 192, 634, 1,916 ms | 192, 396, 1,424 ms |

  The text in one piece of 2,743 reads 18% faster than lent at 2,048 (16.3 s) and 32% faster than at
  1,024 (19.6), both from the job of the text pair, 40 minutes before. The code prompt is one piece at
  either size and gains nothing (11.6 s for 10.5 and 11.0), while it does without 432 experts in its
  read rather than 208. The refill doubles with the slots (141 and 145 ms), a checkpoint can be 3,071
  positions back, and the loads held 3,341 and 3,346 experts where the loads lent at 2,048 held 3,383 to
  3,392 (on budgets of 15.30 and 15.41 GB for 15.41 to 15.44: not one job, not taken apart).

**Whether a launcher should set it** (as first judged by these numbers; see "In the launchers' modes"
below for the verdict). A long read takes 17 to 26% less (the shed session 26%); what is written after
it is as fast as without the switch within what a run can tell (VRAM's share of the reply's picks 0.6
to 0.7 points less, about 0.3 ms a token); the first token after a long read comes 68 to 87 ms later;
the picks are the default's. Against it, a prompt that differs inside a long read's last piece reads up
to 1,024 tokens more again (once in the shed session: 3.7 s, where the session saved 23.2). At 3,072 a
read of more than 2,048 tokens gains about a fifth more, a read of fewer nothing, and the refill and the
checkpoints' distance grow: not without a session that shows which reads it serves.

### In the launchers' modes

The modes as the launch scripts start them, each a pair in one rig job, lent first (`run4.sh`'s words;
outputs `e1` to `e7`). **The drive:** from 12:46 to about 14:15 a download wrote to the same drive at
about 30 MB/s, which read at about half its usual speed meanwhile (one expert in 1.31 ms, ten in 7.78).
A pair in one job is slowed alike on both sides, so its ratio stands and its seconds do not; every run
in this part and the run of 3,072 above were taken in that time.

**A context of 131,072, never waiting** (the text; `ctx131k`).

- **What did not hold at first: the dealing** (`e1`). The lent load held 2,898 experts where the same
  load without the switch held 3,198. With 4 layers homed in the rows' block, the other 44 were dealt to
  the 24 shared buffers two at a time, as 48 are without the switch, and 4 buffers got one small layer
  each. At 131,072 a buffer is as long as its keys, 97 slots of an expert, so such a buffer held some 45
  experts and kept the rest of its length empty: room for about 185. At 32,768 the keys are 24 slots
  and no buffer is that short of experts. Mended on the lending path alone: each layer, the most experts
  first, goes to the buffer that holds the fewest so far (`deal_lent`); without the switch the dealing
  is as before. A unit test holds it to the load's own arithmetic at 32,768 and 131,072, keys of 32 and
  16 bits and experts of 4 and 8 bits: no buffer as long as its keys keeps whole slots free that a layer
  of a buffer its experts make longer could take.
- **After the mend** (`e2`):

| | lent | not lent |
|---|---|---|
| experts in VRAM at load (budget) | 3,226 (244 in the rows' block, 3 layers; 15.27 GB) | 3,252 (15.23 GB) |
| the prompt | 18.2 s | 20.1 s |
| the slots filled again | 86.8 ms | |
| the reply | 30.2 tok/s, VRAM 51.4% of its picks | 29.7 tok/s, 52.8% |
| the reply's 1st, 10th, 50th token at | 156, 680, 2,208 ms | 62, 582, 2,170 ms |

  The load keeps all but 26 experts and the reply writes as fast. VRAM's share of its picks is 1.4
  points less, more than the 0.6 to 0.7 at 32,768 and near what two loads without the switch differed
  by there (1.0). The read's gain, 9.5% here, waits for a quiet drive.
- **The shed session** (`shed131k` and `shed131k-off`, `e6` and `e7`). Lent, every check of the sheds
  passed, with the gate's counts (the first shed read again from token 416, the second from 1,249), but
  the session's last check failed: asked for a line of a file, at temperature 0, the model spent its 400
  tokens thinking (the server closed the thinking at 200) and answered nothing. Without the switch every
  check passed (the line, in 62 tokens). The loads held 3,250 experts lent and 3,315 not; the server's
  log does not give the budget. One run each: a never-waiting reply's text follows what memory holds,
  and at 32,768 the lent session passed the same check twice.

**`qwen-exact`: exact, with the drafting head** (the code prompt, a context of 32,768; `exact`,
`exact-gate`; `e4`, `e3`):

| | lent | not lent |
|---|---|---|
| experts in VRAM at load | 2,542 (208 in the block, 4 layers), the head loaded | 2,560 |
| the prompt | 10.2 s | 14.8 s |
| the slots filled again | 96.7 ms | |
| the reply | 26.37 tok/s, VRAM 64.2% of its picks | 26.54 tok/s, 64.7% |
| passes, tokens a pass, drafts kept | 63, 3.17, 137 of 144 | 63, 3.17, 137 of 144 |

The gate written with the head, its pieces short (`verify ... --head MTP --steps 46 --batch 1024 --ctx
2048 --vram-gb 7 --still`), lent and not: 2,531 experts each (196 in the block lent), 18 passes with 28
of 30 drafts kept, all 2,208 picks, the same bits (`f1cf5e16b255d9c3`).

**`qwen-lean`** (`KEYHOLE_IQ4`, `KEYHOLE_KV16=1`; the text, a context of 32,768; `lean`, `e5`):

| | lent | not lent |
|---|---|---|
| experts in VRAM at load (budget) | 3,584 (208 in the block; 15.35 GB) | 3,613 (15.40 GB) |
| the prompt | 16.3 s | 30.5 s |
| the slots filled again | 71.9 ms | |
| the reply | 33.5 tok/s, VRAM 55.5% of its picks | 31.0 tok/s, 55.4% |

The second run's read (30.5 s, where reads of this text at 1,024 took 19.5 to 20.3 s in the hours
before) was slowed by the drive: not a number of the switch.

**`--still`.** With the rows lent a piece of more than 1,024 positions would empty the slots, which
`--still` then never fills again: such a piece is refused, with the way round in the message
(`KEYHOLE_LEND=0`, or pieces of 1,024). Short pieces run lent, as the gates above did.

**A load that found VRAM full** (`e3`, `f1` to `f3`). Once a lent load, first in its job, ended at a
buffer with "Not enough memory left". It did not happen again in 9 loads, 5 of them lent, in two jobs
that tried for it, and a load elsewhere met it without the switch. A load that begins within about two
seconds of another engine's end finds the card still held: Windows' counter of the card's dedicated
memory read 16.1 GB while an engine ran, 8.65 GB about 2 s after it ended and 1.41 GB a second later.
Every allocation of VRAM now waits for room up to ten seconds and says so (`docs/setup.md`, "What can
go wrong"): a load started while another still held the card waited 4.5 s and 4 tries at its first
shared buffer (417 MB) and then held 3,385 experts, as the same load does on a free card.

**Never waiting is lossy as built.** In that mode a reply's text follows what VRAM and RAM hold, and
the share of a reply's picks that the mode stood in for (`run`'s "picks wanted and not held") was
higher lent in all five pairs: 4.9% for 4.8% (the text at 32,768), 5.1% for 4.9% (the code, in both
orders), 5.2% for 5.1% (the text at 131,072), 4.8% for 4.7% (qwen-lean). Every run filled all its slots
at the first written token (208 of 208, 244 at 131,072, 432 at 3,072), but from RAM, which the comers
then leave: right after the refill VRAM and RAM together hold some 230 to 240 experts fewer than without
the switch, and never waiting stands in for what neither holds. So the launchers do not set it for
`qwen` and `qwen-lean`.

**`qwen-exact` on a quiet drive** (`exact` again after the download, the engine of 9afcb9f; `h1` at the
download's end, while its file was still read for its hash, and `h2` after):

| | `h1` lent | `h1` not lent | `h2` lent | `h2` not lent |
|---|---|---|---|---|
| experts in VRAM at load (budget) | 2,537 (208 in the block; 15.44 GB) | 2,564 (15.43 GB) | 2,534 (15.41 GB) | 2,559 (15.41 GB) |
| the prompt, 1,354 tokens | **10.4 s** | 14.8 s | **10.4 s** | 14.4 s |
| the slots filled again | 81.1 ms | | 119.6 ms | |
| the reply, 200 tokens | 25.15 tok/s | 25.66 tok/s | 26.82 tok/s | 27.27 tok/s |
| VRAM's and the drive's share of its picks | 64.1%, 5.8% | 64.7%, 5.6% | 64.1%, 5.8% | 64.7%, 5.6% |
| the reply's 1st, 12th, 53rd token at | 217, 641, 2,182 ms | 86, 479, 2,106 ms | 248, 643, 2,096 ms | 82, 443, 1,816 ms |

Both ways the head made 144 drafts in 63 passes and kept 137, and the text was the same. The read takes
28 to 30% less; the reply's first token comes 131 to 166 ms later, and over 200 tokens it writes 0.45 to
0.5 tok/s slower (2%), the same both times. In exact mode the RAM the refill takes costs no stand-in but
reads from the drive: 5.8% of the reply's picks for 5.6%.

**`qwen-exact` at a context of 131,072** (`exact131k`, the same engine; `h3`): the lent load held 2,329
experts (244 in the block, 5 layers) and used **15.42 GB of a budget of 15.42**; without the switch
2,257, and 14.95 of 15.42. At that context, with the head in VRAM, the 24 key and value buffers are as
long as their keys (6.44 GB in all) whatever the budget, so they could not give the rows' block its
extra 0.75 GB, and it came out of the 0.5 GB the load keeps free. The read took 11.1 s for 15.5, and the
reply wrote the same text and drafts 5% slower (23.81 tok/s for 25.10), its first token at 258 ms for 92.

**Lent only where the budget keeps its margin.** So the load now reckons, before it makes anything,
what it will hold lent (`beside`: the file's tensors it loads, the head's with its experts, the rows'
block, the context's tables) and the shared buffers at their least length, and lends only where that
leaves MARGIN of the budget; otherwise it loads as without the switch. The budget is the one the load
will have: Windows reports 16.31 GB before a load and lowers it to 15.41 once about 12 GB are taken
(`results/archive/engine.md`), and the rule held against the budget read before the load still lent at 131,072
(`g1`: 15.41 GB used of 15.41). So the load makes the reckoned VRAM for a moment, in pieces of a GiB,
reads the budget, and gives the memory back in reverse order before it makes anything else
(`Gpu::vram_holding`); where the card has no room for a piece and the budget then has none either, it
stops at once. Its line says what it found and in how long, lent or not. With `KEYHOLE_TIMES=1` the load
prints the sum beside the card's use before the shared buffers: high by 31 to 39 MB in every load
(8.535 GB for 8.504 unlent at 131,072, 8.728 for 8.690 lent at 65,536, 8.445 for 8.407 lent at 32,768).
A unit test (`the_rows_are_lent_only_where_the_budget_keeps_its_margin`) runs the sum at contexts of
32,768 to 131,072 in steps of 4,096, with and without the head, keys of 32 and 16 bits, experts of 4
and 8 bits: wherever it lends, MARGIN is left, and no context lends that a smaller one does not. On the
budget of 15.41 GB a load with the head lends up to about 117,000 positions, one without it at every
context to 131,072.

`qwen-exact` as launched (`run14.sh`: the code prompt, `--batch 1024` as `chat.sh`'s loads, the head;
three loads a job, the switch asked in the middle; `g3` a pair, the switch asked first):

| context | the load's line, asked | experts in VRAM, asked / not | the load, asked / not (s) | the read (s) | the reply (tok/s) |
|---|---|---|---|---|---|
| 32,768 (`g4`) | lent; holding 10.06 GB the budget was 16.31; 0.30 s | 2,536 / 2,562 | 24.6 / 25.5, 24.7 | 10.8 / 15.8, 15.3 | 24.46 / 25.47, 25.97 |
| 65,536 (`g3`, `g5`, `g7` to `g9`) | lent; holding 11.95 GB the budget was 16.31; 0.34 to 0.40 s | 2,446 to 2,447 / 2,472 to 2,473 | 25.3 to 26.3 / 23.9 to 26.3 | 10.2 to 11.0 / 15.1 to 15.9 | 23.77 to 25.95 / 24.68 to 25.51 |
| 131,072 (`g6`) | not lent; no room for 15.73 GB, holding 15.05 with a budget of 15.41; 0.44 s | 2,257 / 2,257 | 25.0 / 24.8, 26.4 | 15.0 / 15.5, 15.9 | 24.70 / 24.69, 23.83 |

Every run wrote the same text, the head making 144 drafts in 63 passes and keeping 137. Every lent load
used 14.91 or 14.92 GB of its budget of 15.41, and the refused one is the load without the switch, to
its 14.95 GB. At 32,768 and 131,072 the load with the switch asked came within the loads without it;
at 65,536 in one job of five (`g9`: 25.5 s for 25.9 and 26.3), and in the other four 1.1 to 1.5 s over
their mean, where the loads without it ranged from 23.9 to 26.3 s. `g9`'s times put 0.45 to 0.53 s of
the lent load beside the probe's 0.34 in filling VRAM's experts (3.23 s for 2.70 and 2.79). The reply
after a lent read wrote 1.7 to 5.8% slower in six of seven jobs (`h1`, `h2`, `g4`, `g5`, `g7`, `g8`)
and 1.7% faster in one (`g3`); the replies without the switch differ among themselves by up to 3.5%.
The step's gate with the head (`exact-gate`, the switch asked, so the probe ran: 0.25 s) gave the same
bits lent and not (`f1cf5e16b255d9c3`).

With the switch, then, the load decides by itself: lent at 32,768 and 65,536 (and by the sum at 49,152
and 98,304, not run), not at 131,072. The launcher sets it for no word (below).

### The refill that leaves RAM whole

When a long piece takes the rows' whole room, the experts in its slots go to RAM, and RAM gives up as
many of its own for them. Those are now kept, and read again from the drive behind the reply's own reads
once the slots are filled at the first written token, into the RAM slots the experts going back to VRAM
leave (`lend_back`). With `KEYHOLE_TIMES=1` a run says when they are all there: 113 to 131 experts, within
1 to 3 tokens, in every run below.

Every job is three runs with `--batch 1024`, as `chat.sh`'s loads are: without the switch, with it asked,
without again, or the other order where it says so (`run15.sh`, `run16.sh`). Never waiting, the first
run keeps its reply (`--save`) and the two after it write that reply (`--follow`): all three write the
same tokens, so their shares of picks stood in for compare. Exact writes the same text anyway, and the
head made 144 drafts in 63 passes and kept 137 in every run. "Stood in" is the reply's share of picks
never waiting stood in for; "the drive" is exact's share read from it.

| job | the reply, tok/s: without (spread) / lent | stood in, or the drive | the read (s): without / lent | the load (s): without / lent |
|---|---|---|---|---|
| `qwen`, text, 32,768 (`m1`) | 32.28, 31.62 (2.1%) / **29.11** | 5.1%, 5.1% / **5.2%** | 19.8, 19.3 / 17.2 | 24.7, 26.5 / 25.0 |
| `qwen`, code, 32,768 (`m-code`) | 39.82, 39.08 (1.9%) / 39.78 | 4.8%, 4.8% / 4.8% | 14.6, 14.5 / 10.8 | 23.6, 24.2 / 24.6 |
| `qwen`, code, lent first (`m-code2`) | 41.48 / **36.68, 40.06** | 4.4% / **4.5%, 4.6%** | 14.2 / 10.2, 11.0 | 24.4 / 25.9, 26.2 |
| `qwen`, text, 131,072 (`m-ctx131k`, its third run a job of its own) | 31.33, 33.82 (7.9%) / 31.28 | 4.4%, 4.4% / **4.5%** | 20.2, 18.8 / 17.2 | 25.3, 24.2 / 25.2 |
| `qwen-lean`, text, 32,768 (`m-lean`) | 33.87, 30.14 (11.7%) / 32.77 | 5.1%, 5.1% / 5.1% | 19.5, 19.6 / 17.7 | 26.2, 24.4 / 24.6 |
| `qwen-lean`, lent first (`m-lean2`) | 34.32 / **32.08, 31.93** | 5.0% / **5.1%, 5.1%** | 19.8 / 16.9, 16.7 | 25.7 / 26.4, 24.3 |
| `qwen-exact`, code, 32,768 (`m-exact`) | 25.44, 25.29 (0.6%) / **24.16** | 5.5%, 5.5% / **5.8%** | 15.3, 15.7 / 11.2 | 25.6, 25.0 / 25.9 |
| `qwen-exact`, code, 65,536 (`m-exact65k`) | 24.68, 25.30 (2.5%) / **23.77** | 5.6%, 5.6% / **5.9%** | 15.6, 15.9 / 11.0 | 27.6, 25.5 / 25.7 |

So RAM is whole again within three tokens, and the reply after a lent read is still slower than the
spread of the replies without the switch, or its share higher, in six jobs of eight (bold). In exact
mode it wrote 3.7 to 6.0% slower and read 0.3 points more of its picks from the drive. There VRAM held
24 to 28 experts fewer lent (2,598 for 2,624 and 2,626 at 32,768; 2,510 for 2,536 and 2,534 at 65,536), and
VRAM's share of the reply's picks was 0.7 to 0.8 points lower: what the block costs beside its holes, and
the experts the refill puts back, which are those RAM holds of the block's layers and not the ones that
left. Never waiting, the code reply and `qwen-lean` met both bars in their first order and not with
the switch first (the code 3 to 12% slower, `qwen-lean` 6.5 to 7.0%, each standing in for 0.1 to 0.2
points more); the text at 32,768 wrote 8 to 10% slower. One lent text run spent 13.33
ms a token on the CPU's experts against 11.52 and 11.61, at 65 µs a call for 24 and 30 (the workers'
wake-up: `Times::fit`); the code runs did not (27 µs for 22 and 27). So the launchers set the switch for
no word, and what is left is VRAM's side: the experts it holds fewer, and which ones come back.

**The load's extra second at 65,536** (`KEYHOLE_TIMES=1`'s four parts; the fill of VRAM's experts split
into reading them and packing and writing them, and the pieces into the rows' block counted apart). It did
not come back in these jobs: the lent load at 65,536 took 25.7 s for 27.6 and 25.5. Writing costs the same
lent and not (0.75 s for 0.77 and 0.77 in 157 to 159 pieces of 16 experts; the block's 16 pieces 0.09 s),
so the dealing places no more or smaller fills; where a lent load was slower it was in reading the hot set
from the drive (2.41 s for 2.01 and 2.18 at 32,768) and in learning the budget (0.25 to 0.44 s). Beyond
that, measured and unexplained.

### Not tested

- The measurement on the engine as it stands is one run each, the two sizes not run in turn in one
  job; the pairs with the switch are one job each, three pairs in all; 3,072 once, beside nothing.
- A real session; `qwen-exact` at 49,152 and 98,304, and its replies drawn with the server's sampling
  (the pairs wrote the most likely token); a card other than this one, whose budget may move otherwise.
- How often a client's prompt differs inside the last piece of the read before it, which decides what
  the checkpoints' distance costs a session.
- The layout's gaps (the block is 2.5% larger than its rows) were not packed tighter, and the choice of
  which layers the block homes was not weighed by what long reads pick.
- No control was run.

## The drive by read size: one matrix a read stays (2026-11-29)

The question: a piece of 1,024 reads most experts of a layer, and a tensor holds a layer's gates (or
ups, or downs) one after another, so many of a piece's reads are neighbours in the file. On
Ornith-1.5-122B's file, whose matrices are 1.77 and 2.58 MB, the same drive gave 6.12 GB/s with eight
reads in flight (`results/archive/ornith.md`, "The engine on the 122B"), where the run of record's reads of
0.92 MB get 3.39 (`results/qwen-kernels.md`, the seventh pass). Would neighbours read together, each
matrix into its own slot, give more bytes a second? Measured with `ssdprobe` on the model's file,
unbuffered as the store reads; outputs in `results/cache/drive/` (not shipped). Nothing in the engine
changed, so no gate was run. No control was run.

```
P=ssdprobe/target/release/ssdprobe.exe     # cargo build --release --offline --manifest-path ssdprobe/Cargo.toml
bash $MAIN/rig.sh WHO 120 $P $MFLASH --secs 3 raw8x1 raw8x16 raw8x2 raw8x8 raw8x4 scat8x1 scat8x16 scat8x4 scat8x2 win1 win3 raw8x1 raw8x16   # a1
bash $MAIN/rig.sh WHO 120 $P $MFLASH --secs 3 raw8 part16x2 raw16 part8x2 part32x4 raw12 part16x4 raw8x2 raw4 raw8                              # a2
```

`rawNxK`: N threads, each reading K neighbouring matrices of one tensor at once, from a random first
one; `scatNxK`: the same reads, each matrix into a place of its own as slots in RAM would hold it
(ReadFileScatter: every page straight into its place, a page two matrices share copied once);
`partNxP`: one of P pieces of a matrix a read. Each figure is one phase of 3 s, the sizes in
alternation within each job, the two jobs three minutes apart.

**In short:**
- **Neighbours read together halve the drive's rate on this file.** Eight reads in flight give 3.61
  GB/s at one matrix a read (0.92 MB), 1.94 at two, 1.55 at four, 1.51 at eight, 1.57 to 1.66 at
  sixteen. Read into their own places they give the same at each size (3.62, 1.89, 1.55, 1.69): the
  cost is the read's size, not where it lands. Not built: the store keeps one matrix a read.
- **The same bytes in flight in reads of one matrix are twice as fast**: 16 reads of 0.92 MB give 3.89
  GB/s, where 8 of 1.84 MB give 1.94. Depth gives a little: 12 in flight 3.71, 16 in flight 3.89 (8%
  over 8); halves and quarters of a matrix at the bytes in flight of 8 whole ones 3.75 and 3.54.
- **The store already gets that rate in a piece**: the run of record's piece of 1,024, by the fifth
  pass's log of 2026-11-28, kept the drive busy 10.10 of its 10.2 s, 99% of that with 8 reads in flight,
  at 3.53 GB/s, idle 0.06 s. The piece of 330 stood idle 0.69 of its 4.8 s, in 66 gaps of 10 ms on
  average, the longest 17 to 19: about one a layer, and as long as the GPU's part of such a layer up
  to its picks (20.9 ms on its clock before the seventh pass, 17.3 since), so by their size between
  layers, which only a read-ahead further ahead than the next layer would fill.
- **The drive gives this file less than it did**: 3.61 GB/s today to the reads that gave 4.43 (4.06 to
  4.70) on 2026-11-27 (`results/qwen-served.md`), and 4.6 to 4.8 in the engine's pieces on 2026-11-26
  (section 1). Not heat, not the volume's layout (below). **It is the file as it lies in the drive**: a
  fresh copy of 8 GB of it reads at 6.6 GB/s, single matrices and pairs alike, where the same bytes of
  the file give 3.4 to 3.6 and 1.5 ("A fresh copy", below).

### The drive by read size

At eight reads in flight (`a1-probe.txt`, `a2-probe.txt`):

| a read | as one read into one buffer, GB/s | each matrix into its own place |
|---|---|---|
| one matrix, 0.92 MB | 3.61 (a1, last), 3.61 (a2, last) | 3.62 |
| two neighbours, 1.84 MB | 1.94 (a1), 1.94 (a2) | 1.89 |
| four, 3.69 MB | 1.56 | 1.55 |
| eight, 7.37 MB | 1.51 | |
| sixteen, 14.75 MB | 1.57, 1.66 (a1, last) | 1.69 |

By depth, and by pieces of a matrix (`a2-probe.txt`):

| reads in flight, of | bytes in flight | GB/s |
|---|---|---|
| 4, a matrix | 3.7 MB | 2.91 |
| 8, half a matrix (0.46 MB) | 3.7 MB | 3.12 |
| 16, a quarter (0.23 MB) | 3.7 MB | 3.16 |
| 8, a matrix | 7.4 MB | 3.32 (its first second 2.96), 3.61 |
| 16, half a matrix | 7.4 MB | 3.75 |
| 32, a quarter | 7.4 MB | 3.54 |
| 12, a matrix | 11.1 MB | 3.71 |
| 16, a matrix | 14.7 MB | **3.89** |
| 8, two neighbours | 14.7 MB | **1.94** |

Where the reads fall barely matters today: eight reads of a matrix within 1 GB of the file gave 3.72,
within 3 GB 3.62, across all of it 3.61 (`win1`, `win3`; on gpt-oss-120b's file on 2026-11-25 it was
4.87 within 1 GB against 3.1 to 3.6 across it, `results/archive/engine.md` section 13).

**What a piece would have joined**, an estimate from the records' counts, not measured: a piece of
1,024 reads some 267 experts a layer from the drive (12,819 in the code prompt's first piece, section
1). If they fell at random among a layer's 512, an expert's neighbour would be read in the same piece
about half the time: runs of some 2.1 experts, joined reads of 1.9 MB on average, which this file
gives at about half the rate of single ones.

### The drive under the run of record's prompt

The fifth pass's log of the run of record (`results/qwen-kernels.md`, "A short read, part by part")
read again with `ssdlog.py`, which now says how long the drive stood idle between a part's first read
and its last (`a2-2-ssdlog.txt`):

```
python -I ssdprobe/ssdlog.py results/cache/tokens/a2-2.ssd --at 19.70 29.867 34.807
```

| part | GB read | the drive busy | its rate then; 8 in flight | idle |
|---|---|---|---|---|
| the load | 32.97 | 10.70 of 11.9 s | 3.08 GB/s; 86% of that time | 1.16 s, in 206 gaps of 1 to 9 ms |
| the piece of 1,024 | 35.69 | 10.10 of 10.2 s | **3.53**; 99% | 0.06 s |
| the piece of 330 | 15.10 | 4.12 of 4.8 s | 3.66; 96% | **0.69 s, in 66 gaps of 1 ms or more, the longest 17 to 19 ms** |
| 200 tokens written | 17.79 | 5.24 of 5.4 s | 3.39; 95% | 0.13 s |

### The drive itself

- `ssdprobe/nvmehealth.ps1 -Drive 2` (the volume's drive, a 2 TB NVMe drive): 44 C (sensors 44 and 28),
  no minute above its warning temperature and no throttle event of either level in its life;
  `nvmequery.ps1 -Drive 2`: in its full-power state (PS0); PS0 to PS2 operational at 6.5, 5.8 and
  3.6 W with no exit latency, PS3 and PS4 idle, exiting in 10 and 45 ms; a host memory buffer of 40
  MiB, its own memory none. 689 GB of the volume's 2,000 are free.
- `ssdprobe/extents.ps1`: Flash-Next's file of experts, 102.0 GB in 66 extents (median 208 MB), was
  written on 2026-11-25 between 14:36 and 15:43; the 122B's, 75.8 GB in 8 (median 457 MB), on
  2026-11-28 between 16:36 and 17:20. Neither is fragmented on the volume.
- **A slow start after the file was left alone**: a job's first phase ran its first one or two seconds
  at 1.02 to 1.04 GB/s some 20 and 8 minutes after the file's last read (`a1-probe.txt`,
  `a3-check.txt`), at 2.96 two minutes after (`a2-probe.txt`), and at 3.2 to 3.7 from then on. Power
  states that exit in 45 ms at most do not explain seconds; not studied further. A prompt served after
  a pause would meet it; the run of record does not, as its load reads first.

### A fresh copy

Bytes 46,999,273,472 to 54,999,908,352 of the shard that holds the experts (8.00 GB, 8,236 of their
matrices) were copied in order, unbuffered, in writes of 64 MiB (6.2 s; 3 extents), and a minute later
read by the same phases as the same bytes of the file, in turn in one job (`b1-copy.txt`,
`b2-fresh.txt`): single matrices at 8 in flight 6.61 and 6.63 GB/s against 3.57 and 3.39, pairs at 8
6.49 and 6.49 against 1.50 and 1.47, single matrices at 16 6.66 and 6.65 against 3.82 and 3.59.
Ornith-1.5-122B's file, written a day before, gave 5.46 to 5.81 by the same phases (its own matrices
of 1.77 MB at 16 in flight, half of one at 8, pairs at 8; its first phase, its own at 8, 4.32: 2.86,
4.46 and 5.63 by second). So the halved rate and the cost of larger reads are this file's, as it lies
in the drive, not the drive's or the store's; a copy read two minutes after its writing may still sit
in the drive's fast cache, so the day-old file's 5.5 to 5.8 is the safer figure for a rewritten one.

```
bash $MAIN/rig.sh WHO 150 $P $MFLASH --span 47:55 --copy results/cache/drive/span.bin write              # b1, then a minute of quiet
$P $MFLASH --span 47:55 [--copy results/cache/drive/span.bin] --secs 3 raw8 | raw8x2 | raw16             # b2: one run a phase, in turn
$P $MORN --secs 3 raw8 part8x2 raw8x2 raw16                                                             # b2, after them
```

### The file written anew

Then the whole of it. The experts' shard (`Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf`,
102,037,963,584 bytes) was copied in order beside itself with `robocopy . rewrite-tmp FILE /J` (unbuffered,
the size set first; 80 s, 1.28 GB/s), compared with the file byte for byte (`cmp`: the same, 239 s), and
put in the file's place; the file as it was downloaded keeps its bytes under another name. Nothing in
the engine changed (main `e1917da`'s build). One rig job a few minutes later:

```
$E verify $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still
for mode in "--no-wait 0" ""; do
  $E run $MFLASH $WARMQ engine/fixtures/qwen-code-prompt.bin --tokens 150 --ctx 32768 --batch 1024 --ram-gb 24 $mode
done
```

| | the file as downloaded (the day's runs on the same build and its neighbours) | written anew |
|---|---|---|
| the gate | `f6619eb5c28cdb77`, loaded in 20.6 to 24.4 s | `f6619eb5c28cdb77`, 18.8 s |
| the code prompt read, never waiting | 84.6 to 93.0 tok/s (seventeen runs) | 145.34 tok/s |
| the reply after it, never waiting | 43.2 to 46.2 tok/s | 48.08 |
| the code prompt read, exact mode | 85.6 and 91.2 | 146.87 |
| the reply after it, exact mode | 20.9 and 21.2 | 31.25 |
| the same a quarter of an hour later, never waiting: read, written | | 147.21, 48.16 |
| the same two and a quarter hours later (07:33), after a session of 106 requests on the file | | 136.75, 47.60 |
| exact mode with its drafting head, as `qwen-exact` starts it (`--head MTP`): read, written | 15.1 to 15.9 s for the prompt (85 to 90 tok/s), 24.5 to 26.0 tok/s written (2026-11-27, "In the launchers' modes" above) | 136.41, **40.31** (45 passes, 3.33 tokens a pass, 105 of 111 drafts kept) |

A prompt reads two thirds faster, exact mode writes half again as fast, the default mode a tenth
faster, with the same bytes and so the same output. With its drafting head exact mode now writes
at 40 tok/s, about what the never-waiting mode wrote before. The drive was the floor of a piece, and the floor
moved. Each figure on the right is one run, minutes after the copy was written: the 8 GB copy's doubt
(the drive's fast write cache) holds for it too, and the 122B's day-old file, at 5.5 to 5.8 GB/s, is
the safer guide to where this settles. No control was run.

### The other large files

The same question for two more files on the same drive, each by one run of the engine with the
store's log (`KEYHOLE_SSD_LOG=FILE`, then `python -I ssdprobe/ssdlog.py FILE`):

- **The 8-bit file** (`Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf`, 163 GB, downloaded two days
  after the 4-bit one), as `qwen-q8` runs it (`$E run $MQ8 $WARMQ engine/fixtures/qwen-code-prompt.bin
  --tokens 60 --ctx 32768 --batch 1024 --ram-gb 24`): its load read 33.44 GB at 5.24 GB/s (5.64 with
  eight reads in flight), the prompt at 52.80 tok/s, the reply at 11.95. It is near a fresh copy's rate
  already, and was left as it is.
- **gpt-oss-120b's file** (`gpt-oss-120b-MXFP4.gguf`, 63 GB, five days old), in its gate's run (`$E
  verify $M120 $C/wiki-120b.bin $C/model-check-120b.bin --still`): the load read 31.25 GB at 2.58 GB/s
  (2.62 with eight reads in flight, 3.48 with three: larger reads slower, as on Flash-Next's file), the
  run after it at 3.15. Written anew the same way (`robocopy /J`, 38 s; `cmp`: the same bytes, 122 s),
  the same job: 5.01 and 5.20 GB/s, the gate's hash `9a9fa6ab5cf22dd9` as before. Exact mode (`$E run
  $M120 $C/wiki-120b.bin $C/prompt-0.bin --tokens 60`), before and after: loaded in 24.3 and 17.6 s, the
  94-token prompt read at 13.09 and 30.06 tok/s, 60 tokens written at 13.28 and **19.12 tok/s**.

So two of the three large files that the engine reads experts from had come to read at half the
drive's rate, and one had not; their ages (five, four and two days) are the one thing that tells them
apart here. Each figure is one run. No control was run.

### Not done, not checked

- **Joined reads in the store**: not built, by the first table.
- **A deeper line for a piece's reads** (16 in flight: 3.89 GB/s for 3.61 in the probe, at most 8% of
  a piece's drive time): not built. A written token's waited read takes longer the more reads fly
  beside it (`results/qwen-served.md`), and a store that cannot tell a piece's reads from a token's
  would need a rule that keeps a token's reads at 8.
- The engine's own log of today's run of record, and the neighbours a piece's calls queue, counted:
  the probe answered first.
- What the rewritten file gives a day or more after its writing, and what made the downloaded file
  slow: "The file written anew", above, was measured within minutes. On the 8 GB copy neither joined
  reads nor a deeper line gave anything (pairs 6.49, 16 in flight 6.66, for 6.62 at 8 single matrices).
- Ornith-1.5-122B's downs by read size (the probe reads its gates, ups and Q4_K downs: 1.77 MB each).
- Every figure is one phase of one run.
- No control was run.

## Two pieces a layer at a time (2026-12-04)

Items 1 and 3 of the ranked list, built behind a switch: `KEYHOLE_PAIRS=1` (off unless set;
`engine/src/qwen4/pairs.rs`). Every figure is one run; the outputs were not kept. No control was run.

**The default since the merge** (`KEYHOLE_PAIRS=0` turns it off). The read's gain is clear, and its
one clean pair of replies after a read was not slower (52.82 tok/s for 50.20, the same VRAM share).
The two things below that are not fully settled were weighed before it was made the default:
- **The other pairs of replies.** Their loads held other hot sets, and the first build cost 20
  experts, where the build merged costs about one.
- **The long read's bits.** They follow where experts sit, as the long way's do without pairs at
  another hot set (169 picks from the lab's at `--vram-gb 6.9`, 11 with pairs at 7).

A check run once on the merged default is below, under "On by default".

### Today's split of a long piece

The engine as it stood (main `be574dd`), the launchers' setup, one rig job:

```
KEYHOLE_SPARE_GB=1.2 KEYHOLE_TIMES=1 KEYHOLE_SSD_LOG=OUT.ssd $E run $MFLASH $WARMQ LONG.bin --tokens 60 --ctx 65536 --batch 1024 --ram-gb 24 --no-wait 0 --head $MTP
python -I ssdprobe/ssdlog.py OUT.ssd
```

`LONG.bin`: 12,500 tokens, `$C/qwen-keep/chat.bin` (10,000) and the first 2,500 of
`$C/qwen-keep/rust.bin`. 99.2 s, 126.0 tok/s. A piece of 1,024, ms a layer, over its 12 pieces:

| part | ms a layer |
|---|---|
| until the picks are read | 70.2 to 78.0 (on the GPU's clock 65.6 to 73.7) |
| the scratch: waiting for the GPU's copy before, packing | 0.3 to 12.7, 5.6 to 9.5 |
| the CPU's experts | 59.3 to 84.8 (waiting for the drive 2.7 to 4.7) |
| the VRAM experts by expert, on the GPU's clock, while the CPU works | 14.3 to 17.8 |

The drive read 421 GB during the read, busy 73.8 of its 100.3 s at 5.71 GB/s. So the study's
premise has moved: the 20 ms a layer that were not timed apart are now the GPU's own (its clock
says 66 to 74 of 70 to 78), and the drive is busy three quarters of the read, not all of it. The GPU
and the CPU each take about half of a layer, one after the other: the overlap of item 3 pays.

### What was built

A batch's pieces go two at a time where both are long (`long`, 512 positions): A and B. The GPU runs
B's layer up to its picks while the CPU computes A's experts of that layer, then A's next layer while
the CPU computes B's. RAM makes room in a layer once both are done with it, so the drive reads a
layer's experts once for both. B's runs are A's jobs bound to other rows where a row waits from one
of B's layers to its next: x and h′ wait in rows no other run uses meanwhile (the attention's up to
the n-gram layer, the n-gram layer's after it), the router's outputs, w′ and the picks in rows of B's
own (2.4 KB a position, about one expert's VRAM). A server sends two pieces a call
(`Qwen4::call_size`), so its checkpoints come every 2,048 positions.

### The long read

The same command without `KEYHOLE_TIMES` and the log, `--tokens 100`; main `7823075`'s engine
against the branch's with `KEYHOLE_PAIRS=1`, one rig job each, in turn; from the second pair on
every run writes the same 100 tokens (`--save` in one, `--follow` in the other).

| pair | main: the read | pairs: the read | main: the reply, VRAM's share of its picks, experts in VRAM at load | pairs: the same |
|---|---|---|---|---|
| 1 | 94.4 s, 132.5 tok/s | 71.8 s, 174.1 | (another text) | |
| 2 | 92.1 s | 69.5 s | 52.54 tok/s, 59.6%, 2,215 | 48.52, 58.7%, 2,196 |
| 3 (pairs first) | 91.6 s | 69.6 s | 51.70, 59.3%, 2,180 | 46.11, 58.9%, 2,194 |
| 4, the Swift LoRA | 92.8 s | 69.5 s | 56.22, 61.2%, 2,215 | 53.97, 60.8%, 2,177 |
| 5 | 92.6 s | 70.6 s | 51.24, 59.6%, 2,215 | 49.08, 58.8%, 2,179 |
| 6, the LoRA, `--vram-gb 5.8` | 92.7 s | 69.6 s | 50.20, 55.9%, 2,097 | **52.82, 55.9%, 2,097** |

- **The read takes 24 to 25% less** in every pair: 69.5 to 71.8 s for 91.6 to 94.4 (174 to 180 tok/s
  for 132 to 136). The 2,743-token text in a pair and a piece of 695: 12.7 to 13.3 s for 16.8 and 16.9
  (`--vram-gb 7`).
- **The reply after it.** Pairs 1 to 4 ran a first build whose B kept x and h′ in rows of its own
  (53.5 KB a position, 20 experts); pair 5 and 6 the build described above. In pairs 2 to 5 the reply
  after a pair was 4 to 11% slower, with 0.4 to 0.9 points less of its picks in VRAM; but those loads
  held different hot sets (Windows' budget read 15.31 to 15.41 GB from load to load), and main wrote
  its own text in pairs 2, 3 and 5, which favours its head's drafts (34 passes for the pairs' 35 and
  36). In pair 6, with the hot set pinned to the same 2,097 experts and the pairs' run writing its own
  text, the reply after a pair wrote 52.82 tok/s for main's 50.20, the same share in VRAM and the same
  30 passes. One clean pair: the reply is not shown slower, nor shown not to be.

### Exactness

- **Switched off** (the default), the gates print today's hashes: `verify --vram-gb 9 --still`, with
  `--batch 4` and `--batch 46`: `f6619eb5c28cdb77`; without `--still`: `17824bbef4fa73ec`; `--batch 46
  --trades 0`: `af0aea7703ac6ea4`; the budget of 8, still and `--batch 49`: `0887f49479e0968f`; `back`:
  the same bits at 9 of 9 rows, `2ccb92608d152a86`; `cargo test`: 154 passed.
- **On, the same bits as two pieces read one after the other** wherever the keys reach no new slot:
  `verify --vram-gb 9 --still --batch 23 --long 8` (a pair of 23 and 23) gives `eccea516af648095`
  with and without pairs, and `--steps 10 --batch 18 --long 8 --trades 0` (1,731 experts moved)
  `818c785252d843b4` both ways, all 2,208 picks, KL 1.3e-9. 1,024 tokens of the encyclopedia text in
  pieces of 512, `--vram-gb 7 --still`, `--save`: the same bytes of every logit with and without
  pairs, with the scratch and without it (`--scratch-from 100000`), and with the head, its drafts the
  same (24 passes, 27 made, 16 kept).
- **On a long read the bits are not two pieces' bits**, for two reasons, both in where experts are:
  the keys' room is made for both pieces before A's first layer (so 24 experts move to other slots
  before A runs, and a long piece's VRAM experts go in rounds by slot); and the scratch takes RAM's
  experts first and the ones still to be read after the CPU's, a split that follows what RAM holds,
  which a pair changes (the sums are added in the same order as before, by that split). On the
  2,743-token text (`run ... --batch 1024 --vram-gb 7 --tokens 40 --learn`): 11 of the 103,200
  (position, layer) picks of the first 2,150 positions differ from the lab's, all ninth or tenth
  picks, the first at position 78, layer 41; two runs give the same bytes; without pairs, 0 differ,
  and without pairs at `--vram-gb 6.9` (another hot set) 169, the first at the same (78, 41). The
  40 tokens written are the same with and without pairs.

### On by default

Made the default at the merge (`engine/src/qwen4/pairs.rs`, `asked`: on unless `KEYHOLE_PAIRS=0`), and
checked once on that build, one rig job each:
- `verify $MFLASH ... model-check-qwen.bin --vram-gb 9 --still`: f6619eb5c28cdb77.
- `back ... --batch 4 --tokens 8 --at 40 --head $MTP`: 44fb1d4e934ae8fc.
- `cargo test`: 154 passed.
- Qwen4-35B-A3B, the same build (`KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 $E run $MQ4
  engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-engine/wiki-tokens.bin --tokens 20 --ctx 32768
  --ram-gb 24`):

  | | the 2,743-token prompt | the 20 tokens written |
  |---|---|---|
  | pairs on | 5.0 s, 543.34 tok/s | the same text either way |
  | `KEYHOLE_PAIRS=0` | 5.3 s, 513.11 tok/s | |

  Most of that model's experts are in VRAM and RAM, so there is less for the CPU to hide under the
  GPU.

### Not done, not checked

- The reply after a read has one clean pair (above).
- Item 2 (four pieces); the never-waiting check (`--save`, then `--follow ... --no-wait 0`); a real
  session through the server, and what checkpoints every 2,048 positions cost when a prompt differs
  inside a pair's second piece; pairs with `KEYHOLE_LEND` (none are made then) and on other models (none
  are made where the attention's and the n-gram layer's rows cannot hold B's x and h′).
- No control was run.

## Qwen4-35B-A3B's read: the GPU's part (2026-12-04)

On Qwen4-35B-A3B's 4-bit-experts file, RAM and VRAM hold nearly every expert, so a read waits for the
GPU, not the drive. Every figure is one run; outputs are not kept. No control was run. The read of
record, 10,000 tokens of a chat (`$C/qwen-keep/chat.bin`) in pairs of pieces of 1,024:

```
D=models/Qwen4-35B-A3B-GGUF
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 $E run $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 50 --ctx 65536 --ram-gb 16 --batch 1024 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
K=engine/target/release/kbench.exe
$K qmany 1024 5        # a piece's VRAM experts by expert at this model's shapes, by the kernel's shape
$K qshapes 1024 5      # a piece's dense products at this model's shapes, by rows x positions a workgroup ([flash]: Flash-Next's)
```

**Where a pair's layer went** (main, the GPU's clock where it says so; `KEYHOLE_TIMES` now prints the
GPU's whole time from a layer's start to the next, and the wait before a pair's first layer):

| part | main | now |
|---|---|---|
| a pair, a layer | 104.5 to 106.1 ms | 75.4 to 76.3 |
| a piece's layer up to its picks, on the GPU's clock | 26.1 to 30.8 | 23.1 to 27.9 |
| the VRAM experts by expert, a piece's layer | 11.9 ms, 1.60 to 1.64 us a pair | 5.0 to 5.2 ms, 0.69 us |
| the GPU idle while the CPU made a layer's moves | some 13 ms a pair's layer | none: the CPU waits for the picks |
| the n-gram layer's rows, a pair (32,768 reads of a page) | 290 to 520 ms before the first layer, the GPU idle | 140 to 290 ms, of which the first layer hides some 70 |

**What was changed**, each with the same sums in the same order:
- **The moves after a layer no longer wait for the GPU** (moves.rs `settle`). They are written through
  wgpu's queue, which runs them after the layer's VRAM experts behind a barrier; the wait left the card
  idle until the CPU had packed them and submitted the next layer. 469 → 491 to 505 tok/s alone.
- **The VRAM experts by expert in blocks, spread, and 4 rows a workgroup** (`experts_many`). The
  kernel's halving of 64 sums by 32 to 1 threads was most of down's time (its rows are a word a
  thread), and a workgroup of 8 rows and 8 pairs took 16 KB of workgroup memory. `qmany`, 8,192 pairs
  among 136 experts: as built 13.3 ms (gate 2.4, up 2.4, down 8.3); in blocks and spread 8.9 (down 4.5);
  with 4 rows so 5.6 (gate 1.5, up 1.5, down 2.2). 8 × 4 gave 6.5, 4 × 4 6.8, 4 × 16 9.4, 2 × 8 7.5 to 9.0.
- **A batch's products 4 rows a workgroup, not 8** (`qwen4_kernels::RB`), the same: `qshapes`, a
  piece's products 635 ms with 8 × 8, 424 with 4 × 8 (8 × 4 448, 4 × 4 522, 4 × 16 601, 2 × 8 683;
  each matrix in its fastest 406). The bf16 routers went from 600 to 187 us a run, the mixers' up
  (8,192 × 256) from 1,738 to 754, the linear layers' input from 6,587 to 4,949. Flash-Next's shapes:
  1,156 → 932 ms a piece. Every product of both kept a step's bits at every position.
- **The n-gram rows are taken before the n-gram layer**, not before the first layer, so that the first
  layer runs while they are read; a row the text asks for twice is read once (28 to 40% of a chat's
  rows in pieces of 2,048), and 64 readers read them, not 16. The readers and the reads read once were
  measured together: the wait varied from 140 to 320 ms between runs of the same build, so what each
  gives was not taken apart.

**The read, main against this build, in turn in one job** (main's executable first, then this build's):

| | main | this build |
|---|---|---|
| Qwen4-35B-A3B, 10,000 tokens (command above) | 20.7 s, **483.46 tok/s** | 15.0 s, **668.82 tok/s** |
| the same, the 50 tokens written after it | 108.86 tok/s | 108.49 tok/s, the same tokens |
| Flash-Next, the code prompt (`$E run $MFLASH $F/qwen-warm-wiki-1200.bin $C/qwen-engine/code.bin --tokens 20 --ctx 32768 --ram-gb 24 --no-wait 0`) | 7.9 s, 172.10 tok/s | 7.2 s, 187.56 tok/s |

Earlier single runs of the 35B read in the same session: main 469.25 tok/s, this build 669.75. On
Flash-Next's code prompt, one piece of 1,354, its VRAM experts by expert took 14.0 ms a layer for 27.7
and its layer up to the picks 59.4 for 67.7 on the GPU's clock; the drive takes most of the rest.

**The bits.** A long read's logits are the same bytes on main and on this build: the 2,743-token text
(`$C/qwen-engine/wiki-tokens.bin`, a pair of 1,024 and a piece of 695) with `--vram-gb 7 --still
--tokens 8 --batch 1024 --save`, 7,957,256 bytes, `cmp` silent (and 586.55 → 817.83 tok/s read). The
gates, on this build: Flash-Next `f6619eb5c28cdb77` (`--still --batch 46` and `--batch 8`),
`af0aea7703ac6ea4` (`--batch 46 --trades 0`), `17824bbef4fa73ec` (no `--still`), `0887f49479e0968f`
(the budget of 8, `--batch 49`), `back` the same bits at 9 of 9 rows, `2ccb92608d152a86`, and at
`--vram-gb 5 --head` `44fb1d4e934ae8fc`; Qwen4-35B-A3B `c01cb1a95f03ab1d` (8-bit file, `--batch 46`),
`7b1ae35bde8da98a` (4-bit file, `--batch 46`), `29eeef05169b0f04` (no `--still`), `15ee193a62a6592b`
(`--batch 46 --trades 0`), `0de40592d5e2ce7e` (`model-check-prose-written.bin --vram-gb 4 --ram-gb 4
--still --batch 94`); every pick the lab's. `cargo test`: 150 passed. The unit test
`products_give_each_position_the_same` holds the experts' kernel (now in blocks, spread, 4 rows) and
every batch product (4 rows) to a step's bits.

**What is left of a pair's layer** (75 ms, this build): each piece's layer up to its picks 23 to 28 ms
on the GPU's clock (of which the linear layers' delta rule some 7.5 ms, one workgroup a head walking
the positions in order; the products some 10.6), its experts by expert 5, the copies after the picks
(h′ to the CPU, the CPU's sums and the moves to the GPU) some 5, and the n-gram rows' wait, 0.07 to
0.15 s a pair.

### Not done, not checked

- **The n-gram rows of the next call read ahead.** A server's prompt goes in calls of 2,048 positions,
  so a call cannot read the next one's rows while it computes unless the server says what comes next;
  with it, the 140 to 290 ms a pair would go under the layers (some 5% of a pair).
- **The delta rule over more workgroups** (a head's value columns are independent): its bits are a
  minefield (`delta_held` gave none of 24 forms its bits), not tried.
- **Per-matrix shapes**: 8 × 4 was the fastest on the wide products (2,048 × 4,096: 1,617 us for 1,984),
  4 × 8 on the rest; one shape for all gave 424 ms a piece of the 406 the fastest of each would.
- The 8-bit file's experts by expert (`experts_many_q8`, now the same shape) were checked by the unit
  test and its gate only, not timed. A real session through the server was not run.

## Qwen4-35B-A3B's read by length, and where a layer waits (2026-12-06)

The 4-bit-experts file, the settings of the launch word `qwen4-35b-q4` (the head's 4-bit copy, 16 GB of
RAM, a context of 65,536, `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`), the most likely
token, 20 to 50 tokens written; every figure is one run unless a line says otherwise, the load holding
5,388 experts in VRAM. No control was run.

```
D=models/Qwen4-35B-A3B-GGUF
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT \
  --tokens 50 --ctx 65536 --ram-gb 16 --batch 1024 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

PROMPT is the first N tokens of `$C/qwen-keep/chat.bin` (`head -c $((4*N))`: a prompt file is its tokens,
four bytes each).

### The read by length (main)

| tokens | read | tok/s | of it before the first layer | the n-gram rows waited for | a layer |
|---|---|---|---|---|---|
| 100 | 0.69 s | 145.29 | 225 ms | 3 ms | 11.1 ms (CPU's experts 7.4, of it 2.8 waiting for the drive) |
| 400 | 1.44 | 276.94 | 207 | 18 | 30.3 (on the GPU's clock: up to the picks 10.8, the VRAM experts by position 9.2) |
| 1,000 | 2.08 | 480.65 | 211 | 76 | 45.6 |
| 2,048 | 2.56 | 799.77 | 211 | 157 | a pair: 63.6 |
| 4,096 | 5.09 | 804.99 | 211 | 2 x 155 to 190 | a pair: 63.5 |
| 10,000 | 12.5 | 798.70 | 216 | 5 x 146 to 179 | a pair: 62.7 to 64.6 |
| the code prompt, 1,354 | 2.27 | 596.68 | | | 1,024 alone, then 330 |

The 207 to 225 ms before the first layer are the embedding table's one read into RAM (`KEYHOLE_TABLE=1`,
515 MB), which the first call of a process pays: the 10,000-token read pays it too. A short read from
position 0 is mostly that and a cold RAM (the 100-token read waited 2.8 ms a layer for the drive).

A short read deep in a context, as a session's requests are: the first 8,192 tokens, then N more in a
piece of their own (`chat8292.bin`, `chat8492.bin`, `chat9192.bin`):

| the piece | ms a layer | on the GPU's clock | the n-gram rows |
|---|---|---|---|
| 100 | 4.2 | up to the picks 1.90, until the experts 0.22, the shared and VRAM experts (by position) 1.58, until the next layer 0.14: busy 91% | 1 ms |
| 300 | 13.9 | 6.06, 1.65, 4.71, 1.24: busy 79% | 25 ms |
| 1,000 | 37.5 | up to the picks 21.3, the copies back 0.3, until the experts 2.2, the shared and VRAM 0.7, by expert 5.4, idle 7.7: busy 74% | 81 ms |

### Where a layer waits

`KEYHOLE_TIMELINE=L` (with `KEYHOLE_TIMES=1`) prints, for every piece or pair, layer L's moments on the
CPU's clock and the GPU's clock in its queue's order, and every layer's mean time between them.

**A pair's layer** (the first pair of the 2,048-token read; ms a pair-layer, the GPU's clock in its order):
A up to its picks 15.95; its picks, h' and guesses copied back 0.34; B's experts of the layer before (the
moves' copies 1.86, the shared and VRAM experts 0.72, the tables 0.12, by expert 5.30); idle 1.68; B up
to its picks 17.78; copied back 0.34; A's moves' copies 1.94; A's shared and VRAM experts 0.72; tables
0.18; A's by expert 5.24; idle 6.29 until A's next layer is submitted: 58.0. The CPU, A and B: waiting
for the picks 8.44 and 6.61; reading them back 0.66, 0.71; the guesses and counts 0.77, 0.78; the moves
2.76, 2.10; submitting the GPU's experts 0.80, 0.49; asking the store 0.79, 0.25; the CPU's experts
12.04, 10.15; their sums 0.55, 0.48; RAM's room 2.08, 1.93; the sum written for the GPU 0.97, 0.31. So
the CPU is busy 38.6 of 58 ms and the GPU 50 (the moves' copies 3.8 of it); each waits for the other
some 8 to 15 ms.

**A short piece's layer** (300 positions at 8,192, layer 20, ms from its start on the GPU's clock): the
picks done 4.32, the shared and VRAM experts begin 5.59 (1.27 idle: the read-back, 0.67 ms of the CPU's
work, the moves 0.39 of it, and the submission), they end 9.66, the next layer begins 10.09. The CPU's
experts, 2.85 ms, hide under the GPU's VRAM experts by position, 4.07.

### What was changed

- **The n-gram rows read ahead.** A piece or pair asks for the next one's rows (`rows_ahead`) once its
  own are taken, at its n-gram layer, so that they are read during its other 39 layers; `rows_ask` takes
  them where it is asked for the same tokens after the same two (the rows depend on nothing else). A
  server's prompt goes in calls of 2,048 (`call_size`): the server says what the next call starts with
  (`Qwen4::batch_next`), and the call reads its rows. Rows read for tokens that do not come are dropped
  (`RowReads::cancel`). `KEYHOLE_ROWS_AHEAD=0` turns it off.
- **The rows decoded over 8 threads** where a run has 4,096 or more (`rows_take`): a pair's 32,768 took
  the main thread some 17 ms, the GPU idle.
- **RAM's room after a layer made once the next layer is submitted** (`layer_settle`): nothing between
  the two asks the store or moves an expert, so RAM and VRAM end as before. `KEYHOLE_SETTLE_FIRST=1`
  turns it off.

**The merged engine (97ceee3)** against the one before (1563cf3), both run from one folder, in turn in
one rig job, each following one kept drawn reply of 600 tokens to the 10,000-token chat prompt
(`--follow`): the read at 799.3 and 800.0 tok/s → 848.1 with 5,410 experts in VRAM, and at 784.9 and
785.6 → 827.8 and 827.8 with 3,955 (`--vram-gb 7`). That build holds other changes of the same day
beside these (the VRAM experts' kernels, the moves of a written token); this section's changes alone
are measured below. **The bits:** with 5,086 experts pinned, the 10,000-token
read with its moves and 20 tokens written, the two engines kept the same 19,905,692 bytes of the 20
tokens' logits (`--save`), reading at 798.35 and 844.63 tok/s.

**This build on main 1563cf3** (that executable against this build, in turn in one rig job, 5,388 experts
in VRAM in all four runs): the 10,000-token read 12.5 s, 800.39 tok/s → 11.8 s, **847.97**, the same 20
tokens written; the benchmark's command with a draw (600 tokens, `--temperature 1 --top-p 0.95 --top-k 20
--seed 1`): the read 800.33 → 846.37 tok/s, the same 600 tokens written, the reply's passes the same (261,
2.30 tokens a pass, 411 drafts made, 339 kept, VRAM 88.5%, 84.9% and 86.7% of the first 2, 10 and 51
tokens' picks), written at 139.79 and 135.77 tok/s (main first; the GPU's parts of a pass the same to
0.01 ms).

**Before the merge** (main 8c85b42's executable against this build, in turn, one run each, 20 tokens
written; the logs give 5,388 experts in VRAM, main's 5,389 in three of the four; every pair wrote the
same 20 tokens):

| prompt | main | this build | the n-gram rows waited for, main and this build | ms a layer |
|---|---|---|---|---|
| 10,000 tokens | 12.6 s, 793.54 tok/s | 11.9 s, **840.03** | 153 to 186 ms each pair; 144 ms the first pair, then 2.8 to 3.6 | |
| 8,192, then a piece of 1,000 | 777.14 | **828.03** | the piece 81 ms; 1.8 | a pair 63.1 to 63.9 → 58.4 to 59.6; the piece of 1,000 on the GPU's clock 37.7 → 32.9 |
| 8,192, then a piece of 300 | 790.21 | **832.03** | the piece 24 ms; 0.8 | a pair 62.1 → 57.7 on the GPU's clock |
| the code prompt, 1,354 | 591.61 | **618.39** | the piece of 330 29 ms; 0.8 | the piece of 1,024 37.1 → 36.0 |

The rows read ahead alone (a build without the threads' decoding and with RAM's room first): 10,000
tokens 795.46 → 830.94, 8,192 + 1,000 778.99 → 817.09 (the pairs after the first waited 16 to 21 ms for
the decoding, a pair-layer 58.5 to 60.2 ms). So the rows give most of a pair's gain, and RAM's room
after the next submission most of a single piece's (its "until the next layer" 6.4 → 3.5 ms).

### Exactness

The gates on this build (merged with main 1563cf3), one run each: Qwen4-35B-A3B's 8-bit file
`c01cb1a95f03ab1d` a token at a time, with `--batch 4` and `--batch 46` (2,692 experts in VRAM, all 1,840
picks, KL −1.2e-9); the 4-bit-experts file `7b1ae35bde8da98a`, also `--batch 46` (5,086); its head's
`mtp`, the cache `eed15236e4922751` both ways; UD-IQ4_XS `ccedd55e2892fec9` (5,281); UD-Q4_K_M
`60a33d67c58763ac` (3,909); Flash-Next `f6619eb5c28cdb77`, also `--batch 46` (3,255, all 2,208 picks, KL
1.3e-9), and its `back` the same bits at 9 of 9 rows, `2ccb92608d152a86`; `cargo test` 168 passed. A long
read's logits, the 2,743-token text (`$C/qwen-engine/wiki-tokens.bin`: a pair of 1,024 and a piece of 695;
`run $MQ4E ... --tokens 8 --ctx 32768 --ram-gb 16 --vram-gb 7 --still --batch 1024 --save`): the same
7,957,256 bytes on main and on this build (3,955 experts in VRAM).

### Tried and not kept

- **More reader threads, and readers without a lock.** `kbench pages FILE` (32,768 random rows of the
  n-gram table's file, unbuffered): 64 threads 250,000 to 268,000 reads a second, 128 260,000, 256
  208,000 to 215,000, 16 102,000 to 149,000; one thread through a completion port 133,000 to 172,000. In
  the engine the same 32,768 rows (22,230 reads) were done 200 to 228 ms after they were asked for,
  some 105,000 a second, with 16, 64, 128 or 256 threads alike (285, 215, 220, 228 ms), with the reads
  taken under a lock or by an atomic count (the build keeps the atomic count, which lets rows read for
  tokens that do not come be dropped at once). The drive also reads experts during a read; that was not
  measured apart.
- **A short piece's VRAM experts by expert** (`--long 64`, which changes the sums' order): a piece of 300
  at 8,192, 12.7 ms a layer for 13.66 (the VRAM experts 2.2 ms for 4.71, but the CPU's experts then
  wait); a piece of 100, 4.8 for 3.84. Not taken.

### Not done, not checked

- A real session through the server: `feed` now says each call's next (`batch_next`), so a long prompt's
  calls after the first read their rows ahead; a request's first call, and a short request, still wait
  for theirs (25 ms for 300 tokens deep in a context, 1 ms for 100).
- Flash-Next's speed (its gates were run; its rows share the embedding's readers unless the table is in
  RAM, and are then not read ahead).
- The first pair of a read still waits some 145 ms for its rows, and the first call of a process some
  210 ms for the embedding table (`KEYHOLE_TABLE=1`); reading the table during the load would take the
  second off a session's first request.
- What is left of a pair's layer (58 ms): the GPU busy some 50 (its moves' copies 3.8 of it), the CPU
  some 39, of which the CPU's experts 22, the moves 4.9, RAM's room 4.0, the read-backs, guesses and sums
  4.2. No control was run.

## What a session reads (2026-12-06)

A scripted session of Claude Code's shape against `engine serve` (`lab/session.py session`: eight
requests, temperature 0) on the 4-bit-experts file with the launch word's settings (`KEYHOLE_TABLE=1
KEYHOLE_HEAD_LIST=65536 KEYHOLE_HALVES=0`, the 4-bit head, 16 GB of RAM, a context of 32,768):

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 \
  $PYCPU -I lab/session.py session $E OUT $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin \
  --ctx 32768 --ram-gb 16 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

It reads for as long as it writes (main 97ceee3: 13.5 s, reading 6.7, writing 6.7), and what it reads are
pieces of 9 to 1,024 positions deep in a context, not a long prompt's pairs:

| request | read | how it is cut | ms a layer on the GPU's clock, and where the GPU waits |
|---|---|---|---|
| 1: 1,241 from zero | 2.32 to 2.36 s | the system text and tools end at 1,033, where a checkpoint stays: a piece of 1,024 alone, one of 9, one of 208 | before the first layer the embedding table, 214 ms (the first call of a process); the 1,024: 35.0 (up to the picks 16.5, until its experts 6.7: the read-back and the moves, until the next layer 4.4), the n-gram rows 66 ms; the 208: 15.7 (up to the picks 6.2, its experts 3.05, idle 6.0 while the CPU computes its experts, 8.3 ms) |
| 2: 2,103 after 1,303 kept | 2.62 to 2.64 | a pair of 1,024, a piece of 55 | the pair 61 to 62 a pair-layer, the n-gram rows 159 ms; the 55: 2.8 (idle 0.7 + 0.2) |
| 3: 630 | 1.10 to 1.12 | a piece alone | 26.9 to 27.3 (up to the picks 14.6, until its experts 2.1, by expert 3.9, idle 5.7), the n-gram rows 54 ms |
| 4, 5, 7: 28 each | 0.06 to 0.09 | a piece | 1.4 to 1.6 (up to the picks 0.6, its experts 0.43, idle 0.2 to 0.6) |
| 6: 153 | 0.32 to 0.34 | a piece | 7.7 to 8.1 (up to the picks 3.7, its experts 2.1, idle 1.5 + 0.3) |
| 8: 15 | 0.04 to 0.05 | a piece | 0.8 to 1.1 |

So in a session's pieces the GPU waits for the CPU's experts 20 to 38% of a layer, where after 8,192
tokens of the chat prompt (whose experts the warm-up's hot set serves better) a piece of 208 waited 5%
(7.38 ms a layer, its experts 2.55). The hot set comes from the warm-up's text, and a session's text is
another.

### What was changed

- **A short piece as a pair of its halves** (`pairs.rs`, `halves`): a piece of 32 positions or more that
  trades nothing and computes its VRAM experts by position (fewer than `trades` positions, or `--still`,
  and fewer than `long`) goes through the layers as a pair of its two halves (`pair`), one half's CPU
  experts under the other's layer. Each position gets the operations it gets in one piece, in the same
  order; nothing moves in either; the keys' room is made for the whole piece before its first layer in
  both; RAM makes its room after a layer by both halves' uses together, as by the whole's.
  `KEYHOLE_HALVES_FROM=N` sets the least piece (0: none).
- **The embedding table read during the load** (`RowReads::span_ahead`, called by `open`): with
  `KEYHOLE_TABLE=1`, a thread of its own reads the 515 MB while the experts load, and the first prompt takes
  it (`embed_table`). The load took 11.4 s for 11.6.

### The session, main's executable against this build

One rig job, this build, main 97ceee3's, this build again (the same 1,018 tokens written in each, 5,542
experts in VRAM at each load):

| | this build | main | this build |
|---|---|---|---|
| the session | 12.9 s | 13.6 | 13.1 |
| reading | **6.2** | 6.7 | **6.2** |
| writing | 6.6 | 6.8 | 6.8 |
| request 1 (1,241) | 1.94 | 2.32 | 1.95 |
| request 6 (153) | 0.25 | 0.34 | 0.26 |
| request 2 (2,103) | 2.62 | 2.64 | 2.62 |
| a layer of the piece of 208, of 153, of 55 (GPU's clock) | 11.39, 6.07, 2.37 | 15.66, 8.13, 2.82 | |

The pieces of 28 and 15 are not halved; their reads moved by ±0.02 s between runs of one build. Where the
CPU's experts are quick, halves cost a little: after 8,192 tokens of the chat prompt a piece of 208 took
7.7 ms a layer as halves for 7.38 as one piece (8,400 tokens read at 821.91 tok/s for 825.85, one run each).

### Exactness

The gates a piece's halves reach, on this build: `verify ... --still --batch 46` (now a pair of 23 and
23) prints `c01cb1a95f03ab1d` on the 8-bit file, `7b1ae35bde8da98a` on the 4-bit-experts file,
`60a33d67c58763ac` on UD-Q4_K_M, `ccedd55e2892fec9` on UD-IQ4_XS and `f6619eb5c28cdb77` on Flash-Next, all
picks the lab's; the head's `mtp` `eed15236e4922751`; `cargo test` 168 passed. The read of 8,192 tokens of
the chat prompt and a piece of 208 (halved), 8 tokens written, `--vram-gb 7 --save`: the same 7,979,884
bytes of logits on main and on this build (3,955 experts in VRAM), read at 834.82 and 858.99 tok/s.

### Not done, not checked

- A request's first call still waits for its own n-gram rows (159 ms in request 2's pair, 54 ms in request
  3, 66 ms in request 1's first piece): they are asked for when the call starts, and only the first layer
  runs before the n-gram layer.
- The lone long pieces (request 1's 1,024, cut so by the checkpoint where the system text ends, and request
  3's 630): the GPU idles 7.8 to 11 ms of their 27 to 35 ms layers, the moves (2.3 ms on the CPU and their
  copies on the GPU) and the CPU's experts. Halves of such pieces would trade by each half's counts, and
  move other experts.
- Flash-Next's speed with halves; a real session. No control was run.

## A read where VRAM holds few experts (2026-12-06)

In a served session at a context of 262,144 with 16-bit keys, reads of 1,024 tokens or more were 77 to
86% of the reading, and the keys take the experts' VRAM as the context fills: of the 4-bit-experts file's
4,919 experts in VRAM at the load, 1,899 stay at a full context. The chat prompt read with those 1,899
(`KEYHOLE_KV16=1 ... --ctx 262144 --vram-gb 3.361`) and at the default load (`--ctx 65536`), on main
6da9918, the most likely token, `KEYHOLE_TIMES=1 KEYHOLE_TIMELINE=20`, one run each in one rig job:
**720.20 tok/s with 1,899 experts, 987.21 with 5,407**; VRAM served 62.5% of the read's picks for 90.5%.

**What the 27% is made of** (the fourth pair, ms a pair-layer, and of a piece-layer where it says so):

| | 5,407 experts | 1,899 experts |
|---|---|---|
| a pair-layer | 50.5 | 71.5 |
| the GPU: up to the picks, A and B | 16.6, 16.5 | 18.4, 18.9 |
| the GPU: the VRAM experts by expert, A and B | 5.4, 5.3 | 3.7, 3.6 |
| the GPU idle, waiting for a piece's next layer | 1.0 | 19.9 |
| a piece-layer's CPU experts (experts, their pairs) | 9.6 to 12.5 ms | 22 to 26 ms (145 to 150 experts, 1,650 to 1,780 pairs) |
| a piece-layer's scratch (RAM's experts that 32 positions or more picked, on the GPU) | none | 32 to 33 experts, 1,370 to 1,510 pairs, packed in 3.0 ms |
| the CPU's other work a piece-layer: the read-back and the guesses, the moves, submitting, the sums | 3.7 to 6.0 | 7.0 to 7.3 |

So at the full context's experts a pair's layer waits for the CPU: two pieces' CPU experts, some 48 ms,
and their bookkeeping, some 14, against the GPU's 49. An expert on the CPU costs 0.17 ms there (11.5
positions on average; 27.5 us an expert alone at RAM's rate): the CPU's experts are bound by their
arithmetic, not by RAM. The GPU computes an (expert, position) pair in 0.72 us by expert in VRAM.

**What was changed**, with the same sums in the same order: the picks, h′ and the guesses are copied
back with a copy each instead of a word at a time; each position's guesses are chosen over the pool's
threads (each as alone, then taken in the positions' order: 0.7 to 0.9 ms a piece-layer → 0.2); the
positions' sums of the CPU's experts are added over the pool's threads by positions (each its positions'
pairs in their order: 0.65 to 0.83 ms → 0.4). The timeline counts a run's CPU experts and pairs.

**Main's executable against this build**, in turn in one rig job, the same 20 tokens written:

| load | main 6da9918 | this build |
|---|---|---|
| 1,899 experts (full context) | 727.91 tok/s; pair-layers 66.0 to 71.0 ms | **755.33**; 64.8 to 66.9 |
| 5,407 experts (default) | 992.63 | 994.17 |

and in the bit check's job 732.81 and 754.64. **The bits:** at the full context's experts (`--vram-gb
3.361`, 1,899 pinned alike), the read with its moves and 20 tokens written kept the same 19,905,692 bytes
(`--save`) on main and on this build. The gates a piece's path reaches, on this build: `verify ... --still
--batch 46` `c01cb1a95f03ab1d` (8-bit file), `7b1ae35bde8da98a` (4-bit experts), `f6619eb5c28cdb77`
(Flash-Next); `cargo test` 169 passed.

**The scratch at 1,899 experts** (`--scratch-from N`, which changes which experts the GPU computes and the
sums' order; a flag): from 32 positions (as built) 732.05 tok/s, from 16 653.97, from 8 680.40. From 8 the
CPU computes 61 to 63 experts a piece-layer (212 to 220 pairs, 3.7 ms) and the scratch 115 to 120 (2,870
to 2,980 pairs), but packing them and waiting for their copies takes 26 to 28 ms a piece-layer on the
main thread.

**What the position costs a read** (a prompt of 100,000 tokens of this repository's text, the default load
at a context of 131,072: 5,137 experts in VRAM; this build, one run): 104.6 s, 955.75 tok/s. A pair-layer
takes 49.7 ms at 2,000 positions, 52.5 at 50,000, 56.0 at 95,000; a piece's layer up to its picks on the
GPU's clock 16.6, 18.3 and 19.0 ms.

### Not done, not checked

- The CPU's experts of a piece where VRAM holds few experts: 0.17 ms an expert of 11.5 positions; the
  next section takes a part of it.
- The scratch's packing on a thread of its own beside the CPU's experts: the store's RAM a call hands out
  stays valid only until its next call, which the CPU's experts make meanwhile.
- A served session at a full context with this build. No control was run.

## The CPU's product of an expert over its columns in tiles (2026-12-06)

The CPU's product of an IQ4_NL matrix for several vectors (`mxfp4.rs`, `many_avx512`) decodes a block
of 32 weights once for up to 8 vectors and passes over all of every vector for each row: 8 vectors of
2,048 floats are 64 KB, twice a core's first-level cache, so each row reads them again from the second.
Written instead for a group of rows over tiles of the columns (`tiled_avx512`): for each tile, each row
of the group, each block of the tile in ascending order, each vector, the same three operations, a row
and vector's accumulator kept from tile to tile. For a row and a vector the blocks come in the same order
into the same operations, so every result has the kernel's bits: the unit test
`tiles_give_the_kernel_s_bits` holds them against `many_avx512` for 1 to 16 vectors, row groups and
tiles that divide neither the rows nor the blocks.

**Sized in a core's cache** (`kbench qtiles MODEL`: 32 rows of layer 0's gate of the 4-bit-experts file
and 128 of its down, a task of the engine's experts; the best of 5 runs of 2,000 products on one core's
first thread; ns a block and vector, the kernel as built against 4 vectors a decode in tiles of 8 KB for
16 rows):

| vectors | 1 | 2 | 3 | 4 | 8 | 11 | 16 |
|---|---|---|---|---|---|---|---|
| gate (2,048 columns), as built | 1.389 | 0.857 | 0.831 | 0.945 | 1.057 | 0.953 | 1.037 |
| gate, tiled, 4 a decode | 1.240 | 0.897 | 0.901 | 0.846 | **0.677** | **0.684** | **0.670** |
| down (512 columns), as built | 1.275 | 0.871 | 0.835 | 0.784 | 0.708 | 0.720 | 0.715 |
| down, tiled, 4 a decode | 1.245 | 0.892 | 0.888 | 0.922 | 0.704 | 0.740 | 0.747 |

More vectors a decode lose: 11 and 16 in one decode took 1.54 and 2.91 ns (the accumulators leave the
registers; `docs/negative-results.md`). So `gemv_many` takes a row of 2,048 columns or more (the gate
and up) 4 vectors at a time through the tiles, and one alone, and 2 or 3 and the down as before
(`mxfp4.rs`, `TILES`); `KEYHOLE_TILES=0` gives the kernel as built everywhere. The K-quants' kernel
(`kquants.rs`) has the same shape and falls the same way at 8 inputs; it would take the same step.

**In the engine** (the base: main 70547e4 built from the same kind of folder; one rig job each, in turn):

| | main 70547e4 | this build |
|---|---|---|
| the chat prompt at the full context's experts (1,899) | 736.20 tok/s | **822.29** |
| its CPU experts, ms a piece-layer | 23.6 to 27.9 | 20.2 to 24.7 |
| at the default load (5,407) | 993.66 | 997.69 |
| its CPU experts, ms a piece-layer | 10.1 to 16.7 | 9.1 to 15.1 |

At the full context's experts a pair's layer waits for the CPU's experts, so a tenth off them is a tenth
off the read; at the default load it waits for the GPU, and the read does not move.

**The bits:** at the full context's experts, pinned alike, the read with its moves and 20 tokens kept the
same 19,905,692 bytes (`--save`) on main 70547e4 and on this build. The gates whose CPU experts take this
product with several vectors, on this build: `verify ... --still --batch 46` `c01cb1a95f03ab1d` (8-bit
file, whose Q8_0 experts keep their kernel) and `7b1ae35bde8da98a` (4-bit experts), every pick the lab's;
`cargo test` 171 passed. The AVX2 path is as it was. No control was run.

## A long read deep in a context: the scratch from RAM, the indexer's scores, the K-quant experts (2026-12-08)

A long prompt read at a full context's load (16-bit keys, a context of 262,144, 3.361 GB of experts in
VRAM: 1,899 of the 4-bit-experts file's experts, 1,972 of UD-IQ4_XS's) slowed as it went: on main
`306a229`, UD-IQ4_XS's pair-layer took 56.9 to 58.5 ms at the start of a prompt of 100,000 tokens of this
repository's text and 63.1 to 64.5 at its end. Six changes went in, in this order:

1. **UD-IQ4_XS's scratch laid out by the GPU from RAM** (`7d14a5b`), as the 4-bit-experts file's was
   (direct.rs): a kernel splits an IQ4_XS matrix into codes and factors as `pack_expert` does, to the
   byte, and copies Q4_K and Q5_K as stored; a Q6_K matrix (blocks of 210 bytes) is packed as before.
   The chat prompt of 10,000 tokens: 867.48 and 868.46 tok/s for 853.91, the same saved logits.
2. **The scratch takes as many experts as leave the CPU no longer than the GPU** (`4cd3519`), RAM's
   most picked first, by the counts alone and costs measured on this PC (`Balance` in batch.rs); with
   a fixed threshold of 32 the scratch made a text whose picks VRAM serves well (84%) 3.8% slower than
   no scratch. Switch on against off (`KEYHOLE_BALANCE=0`), one job each: chat 10,000 4-bit experts
   922.18 for 875.86 tok/s, UD-IQ4_XS 862.25 for 845.26; code 20,000 UD-IQ4_XS 912.62 for 881.59,
   4-bit experts 1,046.26 for 1,031.43; at the default load 1,008.65 for 987.50 and 883.45 for
   874.61. Another split between the GPU and the CPU, so a long piece's last bits are other ones.
3. **The store's RAM given to the scratch piece by piece as the GPU takes it** (`ff6e303`): the scratch
   reads RAM from position 2,048, where it waited for all 13 pieces until 6,144. Chat 10,000: 939.69
   for 927.89 (4-bit experts), 873.04 for 861.68 (UD-IQ4_XS), the same bytes.
4. **The CPU takes VRAM's experts that RAM holds where a pair waits for the GPU** (`f7d6934`,
   `fbb06aa`; `KEYHOLE_VRAM_CPU=0` off): code 20,000 UD-IQ4_XS 922.85 for 913.02; the 4-bit-experts
   file 1,026.36 for 1,027.27, whose GPU pair costs a fourteenth of the CPU's.
5. **The indexer's scores of a long run in a kernel of their own** (`10a97ac`, long_scores.rs;
   `KEYHOLE_LONG_SCORES=0` off). IDX_SCORES took a piece of 1,024 in two million workgroups, nearly all
   empty, each key read 256 times: 4.76 ms a layer at position 4,096, 13.40 at 131,072 and 21.83 at
   261,120 (`kbench indexerlong 1024 3`, each kernel after 256 MiB of other reads); IDX_SCORES_LONG,
   a thread a block holding its key, the queries read at one address for all threads: 0.25, 2.30 and
   4.40, every word IDX_SCORES's (0 of 1.2 to 67 million differ at each of five places). Of what grew
   with the context it was most: 8.6 ms of the 11.6 by which a layer of attention had its picks later at
   137,000 positions than at 4,096; the choice took 0.15 to 0.65 ms.
6. **A long piece's K-quant experts by expert a thread a row** (`d56cb24`, `747c6d1`, `c44e7bc`;
   kquant_rows.rs; `KEYHOLE_KQ_ROWS=0` off): experts_many's sums bit for bit (the same 32 partial sums
   of each row and pair, added in the same tree as they come), each unit decoded once for 16 pairs and
   read a sum ahead. A layer of 8,192 pairs (`kbench kqmany`): 6.09 ms for experts_many's 9.20 on
   UD-IQ4_XS. Only where every gate and up is IQ4_XS: on Q4_K and Q5_K it lost (negative-results).

**Measured**, `KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_WARM=share $E run MODEL
engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 1 --ctx 262144 --ram-gb 16 --batch 1024
--head $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf --vram-gb 3.361 --save OUT`, the
prompts the first N tokens of this repository's text (its docs and the engine's source, put into tokens
with `$E tokens`), one run each, the two of a line in one rig job but for 100,000 and 140,000 tokens
(a job each):

| | before | after |
|---|---|---|
| UD-IQ4_XS, 100,000 tokens: main `306a229` against `c44e7bc` | 838.37 tok/s, pair-layers 56.9-58.5 to 63.1-64.5 ms | **1,059.98**, 46.3-46.9 to 48.2-49.8 |
| UD-IQ4_XS, 120,000 tokens, `c44e7bc` | | 1,037.83, 47.0 to 50.5-51.6 |
| 4-bit experts, 140,000 tokens: `fbb06aa` against `10a97ac` | 996.52, 46.9-47.5 to 54.1-55.8 | **1,070.39**, 44.7-46.0 to 48.2-49.4 |
| UD-IQ4_XS, 50,000 tokens, `10a97ac`: `KEYHOLE_LONG_SCORES=0` against on | 915.36 | 949.25 |
| UD-IQ4_XS, 50,000 tokens, `d56cb24`: `KEYHOLE_KQ_ROWS=0` against on | 880.12 (949.25 in a run an hour before) | 1,020.96 |
| UD-IQ4_XS, 50,000 tokens: the row kernel (`747c6d1`) against it read ahead (`c44e7bc`) | 1,033.89 | 1,055.43 (1,064.52 run again) |

At 137,000 positions a layer of attention had its picks 29.03 ms into the layer before `10a97ac` and
17.13 after (17.40 and 12.69 at 4,096). What a pair-layer of UD-IQ4_XS is now (50,000 tokens, the last pair):
each piece's layer up to its picks 16.5 to 16.7 ms, its experts by expert 3.9, the CPU's experts 19 to 20
ms a piece's layer beside them: the GPU's dense part is the bound.

**Exactness.** Items 1, 3, 5 and 6 keep every sum and its order: the saved logits of the reads above were
the same bytes with each switch on and off (882bf6dd6ac6 for the 50,000 tokens of UD-IQ4_XS; one run of
`c44e7bc` gave others and its next run and two at 20,000 tokens the same, on a build without `7ef6dd6`,
whose race gives such a run). Items 2 and 4 move a long piece's last bits; the reply after a read of the
chat prompt kept the same most likely token at 597 of 599 positions (4-bit experts, KL 3.9e-3) and 593 of
599 (UD-IQ4_XS, KL 1.3e-3) against main's. `verify ... --vram-gb 9 --still --batch 23 --long 1`, on
`c44e7bc`: UD-IQ4_XS every one of 1,840 picks the lab's, KL −1.0e-9, `a1f2936bbd439681`, and with
`KEYHOLE_BALANCE_SLACK=-1000` (the CPU takes every VRAM expert RAM holds) `e218805667bbaf7a`; the
4-bit-experts file KL 1.3e-9, `a906e5add8298ef9` and `30ba9cb9711a6419`; the same as before the kernels.

### Not done, not checked

- A read of 254,000 tokens: a rig job is at most 180 s, and 120,000 tokens take 116 s.
- The written reply after a deep read on the final build; the gates (run on the merged build).
- The row kernel on UD-Q4_K_M and the XL files (they keep experts_many); Q6_K's scratch from RAM.
- The attention's own growth with the context (a layer of attention's picks 4.4 ms later at 137,000
  positions than at 4,096, of which the long scores take about 2.3 and the choice 0.37).
- The K-quant dense products of a piece. `KEYHOLE_KV16=1 KEYHOLE_SPARE_GB=1.2 $E timing MUX
  engine/fixtures/qwen4-35b-warm-wiki-1200.bin --ctx 262144 --ram-gb 16 --batch 1024 --vram-gb 3.361`
  (a piece of 1,024 at position 0, ms a position over the 40 layers): the layers up to their picks take
  0.60, and UD-IQ4_XS's K-quant products 0.26 of it. Its two Q6_K mixer-up products (8,192 rows of 256
  inputs, 80 runs) take 0.124 at 1.35 T multiply-adds a second: the batch kernel gives a row 32 threads,
  and with 8 units a row only 8 of them have one. Its Q5_K attn_qkv_gate (12,288 rows of 2,048) takes
  0.138 at 5.5 T. A thread a row (kquant_rows.rs) would fit both with PRODUCT's sums; by an estimate, not
  a measurement, it is worth about a tenth of the read while the GPU is its bound. Not built here.

## A long piece's products on the card's matrix units (2026-12-09)

At a full context's load (Qwen4-35B-A3B, 16-bit keys, a context of 262,144: some 1,900 experts in VRAM) a
long read waits for the GPU, and the GPU's part of a piece is mostly products: WGSL's fused multiply-adds
on f32, some 5 T multiply-adds a second (1.35 T for UD-IQ4_XS's Q6_K products of 256 inputs, by the
previous section), where the card's matrix units do 47.7 T. This section puts a long piece's products on
the units (`VK_KHR_cooperative_matrix`), each block's numbers summed exactly in integers before one fixed
sum in f32.

**In short:**
- **The units from SPIR-V the engine writes itself.** wgpu's shader language has no cooperative
  matrices and no shader compiler is part of the engine, so `engine/src/mma.rs` writes these kernels as
  SPIR-V words with a small emitter of its own, and wgpu takes them as they are (`Gpu::spirv_kernel`, its
  SPIR-V passthrough). The device enables the extension, 16-bit floats and 8-bit integers in kernels
  where it offers them. `KEYHOLE_MMA=0` enables nothing and every product keeps its kernel;
  `KEYHOLE_MMA=dense` keeps the experts by expert off the units; `KEYHOLE_MMA_FROM=N` is the shortest run
  that takes them (512).
- **Int8 limbs, int32 sums.** A position's 32 numbers of a block share one power of two and become int32s
  (every number within 2^-7 of the block's largest keeps its 24 bits); their four bytes are limbs, which
  the units multiply by the int8 weights and sum in int32 exactly, in any order. Each output then adds its
  blocks in one fixed order in f32. A position's output has the same bits whatever the piece, the tile
  or the number of positions computed with it.
- **Runs of 512 positions or more** take the units: every dense product in Q8_0, Q4_K, Q5_K, Q6_K or
  IQ4_XS but the output matrix, and Qwen4-35B-A3B's experts by expert, in IQ4_NL, Q8_0 and the K-quants
  of every UD file but UD-IQ4_XS, whose experts keep the row kernel: on the units its read was no faster
  (below). Flash-Next's experts keep theirs too: on the units they were slower (below, not understood).
  Steps, short runs and shorter pieces keep their kernels, so every gate prints its hash as before.
- **The read of 50,000 tokens at a full context's load,** against the same build with `KEYHOLE_MMA=0`:
  the 4-bit-experts file 1,116.23 → **1,317.58** tok/s (+18.0%), UD-IQ4_XS 1,089.09 → **1,232.75**
  (+13.2%), UD-Q4_K_M 912.57 → **1,133.84** (+24.2%), UD-Q5_K_M 898.54 → **1,100.67** (+22.5%).
- **The bits:** with every product of the 46-token gates on the units (`KEYHOLE_MMA_FROM=9`), all picks
  are the lab's and the KL is as before, on seven files. On a long read the units' distance from the
  build without them is of the size of that build's own with its sums in another order (one sample each,
  from below the controls to above them), and two runs with them keep the same bytes.

### The units on this card

`kbench mma probe` runs one product of each kind from words `mma.rs` writes, against the CPU:

- The driver lists products of 16 × 16 × 16 at a subgroup's scope: f16 into f16 or f32, and int8 or uint8
  on either side into int32. It runs these kernels in subgroups of 64 threads, each thread holding 4 of a
  16 × 16 matrix of 32-bit numbers (thread t the components (4j + t / 16, t % 16)).
- int8 × int8 into int32: 256 of 256 components as the CPU's. f16 × f16 into f32: 70 of 256, on inputs
  whose every product and sum is exact in f32 (-0.12500018 for -0.125): the card's f16 products do not
  add as f32 does, so f16 limbs were not taken (`docs/negative-results.md`).
- `kbench mma rate 2000 8`: 47.7 T multiply-adds a second for int8 and for f16 alike, 31 clocks a product
  of 16 × 16 × 16 on a SIMD; the f32 fused multiply-adds' floor is 11.5 T (the seventeenth pass of
  [qwen-kernels.md](qwen-kernels.md)).

### The arithmetic

For a block of 32 weights, each its block's scale times an integer q of int8 (Q8_0's quants; IQ4_NL's and
IQ4_XS's levels, -127 to 113; Q4_K's and Q5_K's codes, 0 to 31; Q6_K's codes less 32), and a position's 32
numbers x of f32:

- E, the largest exponent among the block's 32 numbers, gives S = 157 - E (at most 126), and
  m = x 2^S becomes an int32 toward zero: |m| < 2^31. A number within 2^-7 of the block's largest keeps
  all of its 24 bits; a smaller one is cut at 2^-31 of the largest.
- m = l3 2^24 + l2 2^16 + l1 2^8 + l0, its four bytes, l3 signed. The units sum q l1 over the block, then
  2^8 times that plus the sum of q l0 in the same int32, and likewise for l3 and l2: each sum below 2^31,
  exact in any order.
- Each output then adds, block after block in their order:
  `t = fma(f32(2^8 s3 + s2), 2^16, f32(2^8 s1 + s0))`, `y = fma(d, t 2^-S, y)`, with d the block's scale
  (IQ4_XS's d (ls - 32), Q4_K's and Q5_K's d sc). Q4_K and Q5_K add `fma(-dmin m, Σx, y)`, Σx the
  position's sum of the block's numbers made from its limbs' integer sums in the same way. Q6_K's scales
  are of 16 weights: each half of a block is summed apart (the same limbs, one step of 16 each), and each
  output adds the first half's, then the second's.

Numbers cut into slices whose products integer units sum exactly are the Ozaki scheme's
([prior-art.md](../docs/prior-art.md#exact-products-of-floating-point-numbers-on-integer-matrix-units-2026-12-09));
here only the inputs are cut, the weights being integers already.

The same operations in the same order for every position, so a position's bits do not depend on the
others: `kbench mma q8` gives the same bits run again, with the positions moved by 5, and in every shape
of workgroup; the gates below print the same hashes with the experts' columns of 64 pairs or 32, and the
dense products' tiles of 64 rows or 128. A step or a short run computed this way would have its batch's
bits; they keep their kernels, which would change the gates' hashes.

### A product in kbench

`kbench mma q8 1024 5`, the linear layers' input product (12,352 × 2,048 Q8_0) of a piece of 1,024: random
int8 quants, inputs of 2^-6 to 2^6 a position with one number in 64 thirty times larger, eight positions
against the CPU in f64 (the error over the sum of the products' magnitudes):

| | us | T multiply-adds a second | error: largest, mean |
|---|---|---|---|
| the batch's kernel as built | 5,175 | 5.01 | 3.92e-8, 5.99e-9 |
| the units, 128 rows × 64 positions a workgroup (the engine's: 64 × 64) | 3,490 (3,549) | 7.42 (7.30) | 1.28e-7, 8.46e-9 |

The units' larger error is their sum over a row's 64 blocks: one chain of fused multiply-adds, where the
batch's kernel sums a row over 64 threads by halving. Both are within f32's rounding of the sum. On the
units' clock the kernel does 64 products of 16 × 16 × 16 a subgroup and block, then 2 conversions, 2 fused
multiply-adds and a multiply an output (`kbench mma isa 64,64,2,2`: 116 registers, no scratch): 63% of
the units' rate. The experts by expert take workgroups of 128 rows and 32 pairs (an expert's pairs in a
piece are fewer than a run's positions): on the 4-bit-experts file 0.58 us a pair → 0.55 and 0.57, the read
1,212.76 → 1,230.33 tok/s (one run each, in two jobs).

### The read

A prompt of 50,000 tokens of code at a full context's load, with the app's flags, `KEYHOLE_MMA=0` and with
the units in turn in one rig job (one run each):

```
export KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_KV16=1 KEYHOLE_SPARE_GB=0.6
KEYHOLE_TIMES=1 KEYHOLE_MMA=0 $E run $MQ4E $C4/warm-wiki-1200.bin PROMPT --tokens 2 --ctx 262144 --ram-gb 16 --vram-gb 3.361 --head $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
# then KEYHOLE_MMA=1; and the same with $MUX
```

On the build with the previous section's row kernel and scratch from RAM:

| | 4-bit-experts file, without / with | UD-IQ4_XS, without / with |
|---|---|---|
| the read | 1,116.23 / **1,317.58** tok/s | 1,089.09 / **1,232.75** tok/s |
| experts in VRAM | 1,899 | 1,972 |
| a piece's layer up to its picks, on the GPU's clock (pieces of 2,048) | 28.8 / 20.7 ms | 31.9 / 22.1 ms |
| the VRAM experts by expert | 0.69 and 0.70 / 0.53 and 0.54 us a pair | 0.59 / 0.58 (the row kernel in both) |
| a pair of pieces' layer (the first two pairs) | 97.1 and 88.7 / 88.6 and 74.5 ms | 98.7 and 90.7 / 91.6 and 80.0 ms |

How it came, on the builds before (each step one rig job, `KEYHOLE_MMA=0` then the units):

| the units take | 4-bit-experts file | UD-IQ4_XS |
|---|---|---|
| the dense Q8_0 products | 1,028.05 → 1,196.98 (+16.4%) | 829.79 → 871.04 (+5.0%) |
| and the IQ4_NL experts by expert | 1,018.97 → 1,212.76 (+19.0%) | |
| and UD-IQ4_XS's IQ4_XS and Q4_K experts | | 831.37 → 987.82 (+18.8%) |
| and attn_qkv_gate in Q5_K | | 833.06 → 1,018.53 (+22.3%) |
| and the mixers' up products in Q6_K | | 837.49 → 1,151.77 (+37.5%) |

The other UD files' experts by expert take kquant_kernels' experts_many without the units (UD-Q5_K_M:
gate and up Q5_K, down Q6_K; UD-Q4_K_M: gate and up IQ4_XS, Q4_K or Q5_K by layer, down Q5_K or Q6_K),
and VRAM holds fewer of them at a full context's load:

| | UD-Q4_K_M, without / with | UD-Q5_K_M, without / with |
|---|---|---|
| the read | 912.57 / **1,133.84** tok/s | 898.54 / **1,100.67** tok/s |
| experts in VRAM | 1,460 | 1,460 |
| a piece's layer up to its picks, on the GPU's clock | 28.3 / 20.8 ms | 28.4 / 22.0 ms |
| the VRAM experts by expert | 0.91 / 0.61 us a pair | 0.93 / 0.63 us a pair |

With the dense products alone on the units (`KEYHOLE_MMA=dense`), in a job of its own, UD-Q4_K_M read at
1,059.02 tok/s and with its experts too at 1,147.80 (its experts 0.88 and 0.89 us a pair, then 0.60 and
0.61).

The 8-bit file (`$MQ4`), whose experts are Q8_0, at the same load with the chat prompt of 10,000 tokens
(`$C/qwen-keep/chat.bin`; VRAM holds 1,005 experts), `KEYHOLE_MMA=dense` then 1 in one job: 652.42 and
655.82 tok/s, its experts by expert 0.70 and 0.71 us a pair, then 0.52 and 0.54; its read waits for the
CPU's experts and the drive.

**UD-IQ4_XS's experts on the units against the row kernel.** On the build with the row kernel, the dense
products on the units and the experts by expert on the row kernel (`KEYHOLE_MMA=dense`) or on the units
too, two rig jobs, one in each order: 1,218.03 and 1,228.63 tok/s with the row kernel, 1,185.93 and
1,217.21 with the units. The units' experts took 0.55 and 0.56 us a pair on the GPU's clock for the row
kernel's 0.57 and 0.58, a third of a millisecond a piece-layer, and the read was no faster: the K-quants'
experts keep their kernels (`docs/negative-results.md`).

**Flash-Next.** Its experts, 640 wide (Qwen4-35B-A3B's are 512), were slower on the units than on the
batch's kernel: in the chat prompt's pieces of 2,048 (`--batch 2048`, `KEYHOLE_MMA=dense` then 1, one rig
job) 1.50 and 1.91 us a pair for 1.12 and 1.15, and in the code prompt's pieces of 677 3.13 for 1.54,
about 136 and 65 pairs a VRAM expert (a layer's pairs over its experts in VRAM), where Qwen4-35B-A3B's
pieces of 2,048 have about 250: a column's unfilled end costs the narrower runs more, but why the units
are slower in pieces of 2,048 is not known. So its experts by
expert keep the batch's kernel, and its dense products take the units: a piece's layer up to its picks
15.7 → 10.4 ms on the GPU's clock. Its code prompt (`engine/fixtures/qwen-code-prompt.bin`, the default
mode's flags of [now.md](now.md), two tokens written) read as fast either way, the first run of a job at
202.97 and 202.89 tok/s and the second at 179.47 and 179.53, `KEYHOLE_MMA=0` and on in each order: the
read waits for the CPU's experts and the drive.

### The bits

- **The gates at the default** (runs below 512 positions keep their kernels), on the final build:
  `verify ... --vram-gb 9 --still --batch 46` the 4-bit-experts file's `7b1ae35bde8da98a`, UD-IQ4_XS's
  `ccedd55e2892fec9`, UD-Q4_K_M's `60a33d67c58763ac`, UD-Q5_K_M's `bca5f6ec7b18dfa3`, UD-Q4_K_XL's
  `381635b3faf68f69`, the 8-bit file's `c01cb1a95f03ab1d` and Flash-Next's `f6619eb5c28cdb77`, as of
  record.
- **Every product of the 46-token gates on the units** (`KEYHOLE_MMA_FROM=9`: runs of 9 positions or more;
  `--long 1`: the experts by expert too), against the lab's reference, on the final build:

| | picks | KL | hash (with `KEYHOLE_MMA=0`) |
|---|---|---|---|
| the 4-bit-experts file: the dense products, its IQ4_NL experts | all 1,840 | 1.3e-9 | `1d9f9214cf99d95d` (`37ceb692196c63f4`) |
| UD-IQ4_XS: the dense products, attn_qkv_gate in Q5_K and the mixers' up in Q6_K among them | all 1,840 | -1.0e-9 | `4bfc8bdcc1a1ae7e` (`b1ebbd1b4c0f5633`) |
| UD-Q4_K_M: the dense products, its experts in IQ4_XS, Q4_K, Q5_K and Q6_K | all 1,840 | -6.7e-10 | `70767f1bb25a9f1b` |
| UD-Q5_K_M: the dense products (attn_qkv_gate in Q6_K), its Q5_K and Q6_K experts | all 1,840 | -2.2e-10 | `354251452ab99502` |
| UD-Q4_K_XL: the dense products, its Q4_K, Q5_K and Q6_K experts | all 1,840 | 3.2e-11 | `2e3103faa7f3597a` |
| the 8-bit file (`$MQ4`): the dense products, its Q8_0 experts | all 1,840 | -1.2e-9 | `49b733641abe33a2` (`7808730638d0570a`) |
| Flash-Next: the dense products | all 2,208 | 1.3e-9 | `de6f68694a8b33ab` (with its experts on the units too, as they were for a while, `76ea91b0df88dc6f`) |

- **A long read** (the chat prompt of 10,000 tokens, `$C/qwen-keep/chat.bin`, pieces of up to 2,048, then
  250 tokens written; the read's flags above): a run with `KEYHOLE_MMA=0` keeps its reply (`--save`), and
  runs follow it (`--follow`: the share of its most likely token and the mean KL over the 249 tokens after
  the first). The controls are the build without the units with only its sums in another order. On the
  final build:

| following the kept run without the units | 4-bit-experts file | UD-IQ4_XS | UD-Q4_K_M |
|---|---|---|---|
| with the units | 98.4%, KL 6.87e-3 | 98.0%, 4.04e-3 | 97.2%, 8.60e-3 |
| with the units, pieces of 1,024 | 99.2%, 3.98e-3 | 98.4%, 2.58e-3 | 98.0%, 2.88e-3 |
| without them, pieces of 1,024 (`--batch 1024`) | 98.4%, 3.90e-3 | 98.8%, 2.33e-3 | 98.0%, 4.95e-3 |
| without them, `KEYHOLE_PAIRS=0` | 97.6%, 1.31e-2 | 99.2%, 3.23e-3 | 98.0%, 5.53e-3 |

  A long read's last bits move with any change of order (a near tie among a layer's picks then goes the
  other way), and each line is one sample. On the 4-bit-experts file the units fall inside the controls;
  on UD-IQ4_XS and UD-Q4_K_M in pieces of 2,048 above both of them, in pieces of 1,024 below; on the
  build before the row kernel UD-IQ4_XS's fell between them (98.8%, 4.91e-3 for 5.12e-3 and 4.48e-3). Two
  runs with the units kept the same 248,361,012 bytes, on each file.

### Not done, not checked

- UD-IQ4_XS's experts by expert keep the row kernel: on the units they were measured (above) and taken
  out for that file. The other UD files' reads were timed on UD-Q4_K_M and UD-Q5_K_M, their long read
  followed on UD-Q4_K_M alone.
- The units' sum over a row's blocks is one chain of fused multiply-adds, with a larger error than the
  batch kernel's halving (kbench's largest 1.28e-7 for 3.92e-8); two or four chains added at the end would
  make it smaller, for more registers. Not tried.
- The output matrix keeps its kernel: a piece computes it for its last position.
- Why Flash-Next's experts are slower on the units was not looked into.
- Steps and short runs on the units, which would give a step's and a batch's positions the same bits on
  the new arithmetic, and change the gates' hashes once.
- The kernel at 63% of the units' rate: its work around the products (each output's conversions and sums
  a block) and the experts' down product's short walk (16 blocks).
- The kernels are written for this driver's subgroups of 64 threads, 4 components a thread; a kernel that
  finds another number writes NaN for every output, which a read shows at once. No other driver was
  tried. A served session, the unit tests and the gates beyond the 46-token ones above were not run here.

## Flash-Next on the 0.1.5 release's engine: the CPU's VRAM experts and the matrix units (2026-12-09)

Flash-Next's code prompt (1,354 tokens, read as one piece) and 3,000 tokens never waiting, as the app starts the file
(`results/cache/lead/flash014.sh`: `$E run $MFLASH $WARMQ $P --tokens 3000 --ctx 32768 --ram-gb 24 --no-wait 0 --head
$HF`, spare 0.6), one run a rig job, the release engine of 0.1.5 against 0.1.4's (`Keyhole-0.1.4/bin`), the drive at
5.54 to 5.67 GB/s at each load:

| Engine, switches | the prompt, tok/s | written, tok/s |
|---|---|---|
| 0.1.4 | 194.99 | 59.42 |
| 0.1.5 | 173.39 | 55.92 |
| 0.1.5, `KEYHOLE_MMA=0` | 181.05 | 55.90 |
| 0.1.5, the round's fourteen new switches at 0 | 193.29 | 59.12 |
| 0.1.5, `KEYHOLE_BALANCE`, `VRAM_CPU`, `LONG_SCORES`, `MMA` at 0 | 183.99 | 58.79 |
| 0.1.5, `KEYHOLE_VRAM_CPU=0` | 196.48 | 57.54 |
| 0.1.5 with the CPU's VRAM experts only where RAM holds every expert VRAM does not (`batch.rs` `vram_to_cpu`) | 190.36 | 51.72 |

The CPU taking VRAM's experts that RAM holds, priced on Qwen4-35B-A3B's files where RAM holds every expert VRAM lacks,
made Flash-Next's read 12% slower: its CPU also reads the experts only the drive holds. It now applies only where RAM
holds them all. Never waiting, a run's written speed follows the drive's timing (the text is its own; 0.1.4's sitting
had two runs of one engine 24% apart, `results/vs-llamacpp.md`), so exact mode, which writes the same text every run,
compared the writing (`results/cache/lead/flashx.sh`, 1,000 tokens, one rig job): 0.1.5 32.59 tok/s, 0.1.4 32.25.

The matrix units on the same prompt in exact mode, 200 tokens, in turn in one rig job (the same text in all three): on
181.23 tok/s (the job's first load, the drive at 5.20 GB/s), off 193.14 (5.64), the dense products alone 185.80 (5.63).
The units were measured a gain on Qwen4-35B-A3B's files only; the app and the launchers start Flash-Next with
`KEYHOLE_MMA=0`. Not settled: a run's spread here is near the difference, and the first load of a rig job reads the
drive slower.

## A short piece's experts by expert, with a step's bits (2026-12-10)

A tool's result is a read of a few dozen to a few hundred tokens, and such a read went through the model at about
half a long read's rate ([client.md](client.md#what-a-served-request-costs-outside-its-read-and-its-reply-2026-12-10)):
a piece under 512 positions (`LONG`) computed each position's VRAM experts apart, as a step computes them, at 20 to
23 µs a position a layer, where a long piece computes them by expert, each expert's rows read once for all the
positions that picked it, at 8.3 µs. The long way was kept from short pieces because it does not give a step's bits.

**Where the long way parted from a step.** UD-IQ4_XS's gate as a batch of 46 (`$E verify $MUX $C4/warm-wiki-300.bin
$CQ/iq4xs/model-check-prose.bin --vram-gb 9 --still --batch 46`) printed `ccedd55e2892fec9`, and with the long way
forced on short pieces and nothing through the scratch (`--long 9 --scratch-from 100000`) `10c42b97c632d27a`, all
1,840 picks the same both ways. With `KEYHOLE_TRACE`, the first layer's h′, picks and CPU sums were the same and the
second layer's h′ not; the GPU's sum of the first layer's VRAM experts, read back, differed in 39,395 of its 94,208
words, by one to a few units of the last place, at 44 of the 46 positions. The kernels were not the cause: a new unit
test (`kquant_kernels.rs`, `experts_by_expert_at_the_models_shapes`) runs the engine's kernels for a run of
positions (`experts_in_together`, `experts_out_sized`) and by expert (`kquant_rows::experts_rows_for` and
`experts_many`, `many_act`, `many_sum`) at Qwen4-35B-A3B's shapes, 2,048 by 512 and 8 picks of 12 experts at 6
positions, gate and up in IQ4_XS or Q4_K and down in IQ4_XS, Q4_K, Q5_K or Q6_K: every activation, every pick's down
and every sum the same bits. The cause was the rounds: the long way takes its pairs (position, pick) in rounds of
as many as the buffer of their outputs holds (`room`, four times the batch's positions: 256 at the gate's context of
64), each round by expert, and `many_sum` adds a round's picks to what the rounds before left. A position whose
picks fall into two rounds has its experts added in another order than its picks' (`Grouped::whole`, rounds of whole
positions, was written for this and never set). With rounds of whole positions the gate printed the step's
`ccedd55e2892fec9`.

**Built.** A piece of 64 positions or more and under `LONG` whose experts are K-quants (unsloth's files) computes its
VRAM experts by expert, every position's pairs in one round, so a position's experts are added in its picks' order
from zero as the step's kernel adds them; the CPU's experts, the scratch (none for such a piece) and the moves are as
before (`Qwen4::by_expert`; `KEYHOLE_BY_EXPERT_FROM=N` sets the least piece, 0: by position as before). A piece
that goes as two halves (32 positions and more) counts each half. The 4-bit-experts and 8-bit files' experts (IQ4_NL,
Q8_0) keep the way by position: by expert with rounds of whole positions their gate gave `6bbda8d62e4ab4a9` for
`7b1ae35bde8da98a`. Their kernels by expert give a pair the batch product's rows to the bit (the test in
`qwen4_kernels/tests.rs`), but a step's VRAM experts are another walk (`experts.rs` `gate_up`, a word's two
levels' sums fused with its scale), whose rounding differs.

**The bits**, every load line without "NOT pinned", the path forced on from 9 positions (`KEYHOLE_BY_EXPERT_FROM=9`;
the gate's halves of 23 are under the default):

| file | `verify ... --vram-gb 9 --still --batch 46` |
|---|---|
| UD-IQ4_XS (5,281 experts in VRAM), as one piece of 46 and as halves | `ccedd55e2892fec9`, `ccedd55e2892fec9` |
| UD-Q4_K_M (3,909) | `60a33d67c58763ac` |
| UD-Q5_K_M (3,909) | `bca5f6ec7b18dfa3` |
| UD-Q4_K_XL (3,909) | `381635b3faf68f69` |
| UD-Q5_K_XL (3,487) | `5cf04e8ebdc5db2d` |
| UD-Q6_K_XL (3,487) | `0327825f23a1ce3d` |
| the 4-bit-experts file (5,086; not taken) | `7b1ae35bde8da98a` |
| the 8-bit file (2,692; not taken) | `c01cb1a95f03ab1d` |

All 1,840 picks the same in each. A pass with drafts, at the default ([rx9070xt-host.md](rx9070xt-host.md), "The
bits of a pass with drafts": the code prompt in pieces of 256, so halves of 128 by expert, and 64 tokens written with
the head, `KEYHOLE_TRACE`): the trace `cbf93aa453454d4b` (1,326 lines, the same file as main's engine's in the same
job) and the same 64 tokens. `cargo test`: 184 passed. The chat format's gate: 27 of 27.

**The speed.** The first 1,200 tokens of the wiki text read in pieces of S tokens (halves from 32, as a prompt
goes), UD-IQ4_XS, a context of 4,096, by position (`KEYHOLE_BY_EXPERT_FROM=0`) then by expert from 9, both in one
rig job for each three sizes:

    KEYHOLE_TABLE=1 KEYHOLE_WARM=share KEYHOLE_BAR=0 KEYHOLE_BY_EXPERT_FROM=[0|9] \
        $E run $MUX $C4/warm-wiki-1200.bin $C4/wiki-1200.bin --tokens 1 --ctx 4096 --ram-gb 16 --batch S

| S (a half's positions) | by position, tok/s | by expert, tok/s | a piece's share of the read over its 40 layers, ms a layer, by position and by expert |
|---|---|---|---|
| 28 (one piece; rounds of 112 pairs, a short batch's room) | 516.06 | 357.41 | 1.36, 1.96 |
| 64 (32) | 570.93 | 488.80 | 2.80, 3.27 |
| 100 (50) | 572.40 | 580.30 | 4.37, 4.31 |
| 150 (75) | 561.37 | 675.57 | 6.68, 5.55 |
| 300 (150) | 524.19 | 798.32 | 14.31, 9.40 |
| 500 (250) | 528.29 | 876.95 | 23.66, 14.25 |

By expert pays from a half of some 50 positions, hence 64. Under it the way by expert costs more than its reads
save: its pairs are laid out by the CPU and go in a submission of their own, five kernels with a clear, where the way
by position is two kernels in the layer's submission. The scripted session of eight requests
([client.md](client.md#a-scripted-session-the-benchmark-2026-11-26), the command of
[client.md](client.md#what-a-served-request-costs-outside-its-read-and-its-reply-2026-12-10) with `--vram-gb 10`, so
that both loads hold the same 5,868 experts), by position then at the default in one rig job: the same blocks in all
eight replies (1,329 tokens), and its one read in this range, 153 tokens as halves of 76 and 77, 274.5 ms of pieces
for 241.9; the reads of 15 and 28 tokens are under the threshold, the 630 and 2,103 over `LONG`.

A check of the merged build, each pair of numbers two runs: with every piece trading (`--batch 46 --trades 0`, no
`--still`), by position and from 9 positions print the same hash, UD-IQ4_XS `4f2f1d4867e48014` and UD-Q4_K_M
`98d8563afc15f84a`; with the app's switches and the drafting head, the wiki text in pieces of 150 went from 557.39
and 556.66 tok/s to 667.85 and 668.21 at a context of 32,768, and from 559.55 and 559.91 to 674.30 and 674.26 at
262,144 with `KEYHOLE_KVRAM=1`; the code prompt in pieces of 300 from 420.85 and 419.49 to 542.20 and 542.15; the
same text written each time.

Deeper and on the real sessions' file: the 10,000-token chat prompt (`$C/qwen-keep/chat.bin`) read in pieces of
300 (halves of 150), so from the context's start to 9,700 tokens deep, a context of 16,384, by position then at the
default, in one rig job (the command above with `--ctx 16384 --batch 300`, `--ram-gb 17` for UD-Q6_K_XL):

| file, experts in VRAM | by position, tok/s | by expert, tok/s |
|---|---|---|
| UD-IQ4_XS, 7,032 | 450.15 | 590.98 (+31%) |
| UD-Q6_K_XL, 4,464 | 483.09 | 508.35 (+5%) |

Where VRAM holds fewer of the experts the CPU's take the time the GPU saves: UD-Q6_K_XL's GPU waits for them.

**Where the time goes.** The same reads with `KEYHOLE_TIMES=1` (one rig job, every pair of pieces averaged; "the
pair" is the wall clock of both halves' layer; "by expert" the GPU's clock from before the first of its calls to
after the last; the CPU's grouping of the pairs, their three tables and the submission are in the CPU's "moves and
the shared expert"):

| pieces of S (halves) | the pair, ms a layer: by position, by expert | a half's VRAM experts on the GPU's clock, ms: by position (with the shared expert), by expert | by expert, µs a pair (pairs a half) | the CPU's grouping and submission, ms a layer a half |
|---|---|---|---|---|
| 64 (32) | 2.72, 3.34 | 0.68, 0.95 | 3.81 (253) | 0.1 |
| 150 (75) | 6.58, 5.65 | 1.80, 1.29 | 2.16 (600) | 0.1 |
| 300 (150) | 14.15, 9.12 | 4.38, 1.68 | 1.40 (1,199) | 0.1 to 0.2 |

The way by expert costs some 0.76 ms a call on the GPU's clock whatever its pairs (a line through the three: 0.76 ms
+ 0.77 µs a pair), where by position a pair costs some 2.3 µs and nothing else; they meet near 500 pairs, a half of
some 62 positions. The CPU's part is 0.1 ms. The fixed part is the GPU's: the call goes in a submission of its own
after the shared expert's, with a clear and five kernels, three of them on few columns. Made on the GPU from the
picks in its memory (a count of each expert's pairs and their places, then the kernels dispatched indirectly in the
layer's own submission), the grouping would take the CPU's 0.1 ms and the submission's gap off; the five kernels'
own cost would stay.

**What a written run would need.** A checking run of 2 to 8 positions (`step_inner`) pays some 2.4 µs for each of
its (position, pick) pairs: 77 µs a layer for 4 positions and 154 for 8. Consecutive positions share experts (on
the check file's picks, a run of 4 has 0.586 distinct experts a pair and a run of 8 has 0.45), so reading each
expert's rows once would save some 1.3 ms of a pass of 4 positions and 3.4 of a pass of 8. The way above cannot get
there: its fixed 0.76 ms a layer is five times a run of 8's whole VRAM experts. It would need one kernel in the
run's commands, made ahead as they are, that takes an expert's rows and every position of the run that picked it,
from the picks in the GPU's memory with no table from the CPU, each pair's sums in a step's order and written apart,
so that the step's sum over the picks stays as it is. Measured since: the bound above takes down to follow its
experts' bytes, and it follows its pairs; kernels that read each expert once gain only in gate and up and only from 6
positions ([qwen4-35b.md](qwen4-35b.md#a-written-runs-experts-each-read-once-down-follows-its-pairs-gate-and-up-gain-from-six-positions-2026-12-11-not-built)).

**Not checked:** a session deep in a context, where the attention's part of a layer is larger and the experts'
smaller; a real session's reads (in the logs of the real sessions above the reads of 32 to 2,048 tokens averaged
476 to 564 tokens; those of 128 to 511 go as halves of 64 to 255, where the table gives up to 1.66 times the rate);
Flash-Next, whose experts are IQ4_NL and so keep the way by position.

## The 4-bit-experts and 8-bit files' short pieces: gate and up by expert, with a step's bits (2026-12-11)

The section above left Qwen4-35B-A3B's 4-bit-experts file (IQ4_NL experts) and its 8-bit file (Q8_0) by position.
They part from a step in two places, found by reading the kernels and settled by a unit test:

- **Gate and up.** The long way's `experts_many` is the batch product's walk: 64 threads a row, a word's two
  dot products chained in fused multiply-adds and then multiplied by the scale in one more. A step's gate and up
  (`experts.rs` `gate_up`) take 32 threads a row, each on every 32nd word, and add a word by `level`: the scale
  fused with the sum of the word's two dot products. The two round otherwise at every word.
- **Down and the weighted sum.** A step's down (`kernels.rs` `DOWN_NL`) shares out the words of all of a
  position's experts among its 64 threads: each thread adds the weighted products of its word of every expert, one
  expert after another, and the 64 sums are halved. A position's experts are summed inside each thread's sum, so
  no way that computes an expert's down apart from the others' keeps those bits.

**Built.** On these two files (256 experts a layer; Flash-Next's 512 not taken, not measured) a piece of 64
positions or more and under `LONG` computes gate, up and the activation by expert, and keeps the step's down and
weighted sum by position (`qwen4_kernels::experts_in_by_expert`, `Qwen4::short_columns`): a workgroup takes R rows
of one expert for a column of up to 4 of its (position, pick) pairs, each thread asks for its word of the rows and
its scale once for the column and adds it into each pair's sums by the step's `level`, in the step's order of
words; each pair's 32 sums are halved as the step halves them, and its activation goes where the step's goes
(position, place among the position's VRAM experts), for the step's down to read. The test
`experts_in_by_expert_gives_a_steps_activations` (2,048 by 512, 8 picks of 12 experts at 6 positions) gives every
activation the step's bits, IQ4_NL and Q8_0. Where the tables have no room for a piece's pairs (a short batch's
buffers: four times its positions) the piece goes by position.

**The bits** (load lines without "NOT pinned"; the path forced on from 9 positions, the gate's halves of 23):

| check | hash |
|---|---|
| the 4-bit-experts gate as a batch of 46, from 9 | `7b1ae35bde8da98a` |
| the same as a step | `7b1ae35bde8da98a` |
| every piece trading (`--batch 46 --trades 0`, no `--still`), by position and from 9 | `401d9f82e94733f6`, `401d9f82e94733f6` |
| the long way (`--batch 46 --long 1`), the build before and this one | `37ceb692196c63f4`, `37ceb692196c63f4` |
| the 8-bit file's gate as a batch of 46, from 9 | `c01cb1a95f03ab1d` |

A pass with drafts at the default ([rx9070xt-host.md](rx9070xt-host.md), "The bits of a pass with drafts", on the
4-bit-experts file: the code prompt in pieces of 256, so halves of 128 by expert, then 64 tokens with the head,
`KEYHOLE_TRACE`): the trace `54b7040b3fc80081` (1,284 lines) and the same 64 tokens from the build before and this
one, the files the same. `cargo test`: 185 passed.

**The speed**, by position then by expert from 9, one rig job for each file (the command of the section
above, on the file; `--ram-gb 24` for the 8-bit file):

| pieces of S (halves) | the 4-bit-experts file, tok/s | the 8-bit file, tok/s |
|---|---|---|
| 64 (32) | 752.49, 780.80 (+3.8%) | |
| 150 (75) | 810.17, 875.94 (+8.1%) | 707.97, 738.18 (+4.3%) |
| 300 (150) | 825.58, 908.38 (+10.0%) | 679.89, 740.09 (+8.9%) |
| the 10,000-token chat prompt in pieces of 300, a context of 16,384 | 601.35, 633.74 (+5.4%) | |

Less than the K-quants' gain: down, a third of an expert's weights, is still read by position, and gate and up
keep the step's words of 32 threads a row. It wins already at halves of 32, so the threshold of 64 holds and could
be lower; it was not lowered (not measured below 32).

**Tried:** the step's own kernel looped over a column's pairs one after another in one workgroup, each pair as the
step computes it: the same bits, but 685 tok/s for 804 at S 150 and 720 for 801 at 300, the expert's rows read
from the cache after the first pair but no less work for the card, and fewer workgroups. A pair's sums must be
zeroed where the loop begins: the shader compiler zeroes a variable declared in a loop once, at the function's
start (the first such kernel gave the step's bits for a column's first pair only).

**Not checked:** a real session on these files; Flash-Next with the path (its experts are IQ4_NL at a width of 2,560).

## Even pieces: a lone piece and a short last one cut into a pair (2026-12-12)

A prompt went through the model in pieces of `--batch` (1,024 as the app serves) and then the rest, and the server's
calls took a request's tokens 2,048 at a time. A read of 1,300 tokens was thus a piece of 1,024 with no other to go
with it as a pair (it goes as its two halves) and a last piece of 276, read the short way, the GPU's work of each
position several times a long piece's (a pair of pieces of 300 reads at half a long read's rate, [now.md](now.md)).
Requests of 1,024 to 2,047 tokens held 23.5% of the read time of a recent served session on UD-Q5_K_M (14 of its 93
requests, 868 tok/s), and half of such requests end that way.

**Built** (`qwen4.rs`, `pieces`; `qwen4/batch.rs`; `server/request.rs`, `feed`): where the pieces of `--batch` would
leave a piece of 1,024 alone, followed by a last piece shorter than the shortest that goes in a pair (512), those two
are cut into two even ones, which go as a pair. Nothing else moves: pieces that pair already, and a short last piece
after a pair, are cut as before. The server's calls take the same pieces two at a time, so a request is cut as `run`
cuts the same tokens, and the next call's n-gram rows are read ahead for the pieces it will run. `KEYHOLE_EVEN=0`
cuts as before.

**The speed**, UD-IQ4_XS as the app starts it (`ENV` of [docs/benchmarks.md](../docs/benchmarks.md)), the first N
tokens of the chat prompt from position 0 (`head -c $((4*N)) $C/qwen-keep/chat.bin`), two runs each in turn in one
rig job, the release 0.1.9 engine and this build:

```
env $ENV $E run $MUX $C4/warm-wiki-1200.bin FIRST-N.bin --tokens 2 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --batch B
```

| N | 0.1.9, `--batch 1024` (1,024 alone, the rest short) | 0.1.9, two even pieces by hand (`--batch` N/2) | this build, `--batch 1024` |
|---|---|---|---|
| 1,300 | 796.42, 741.91 tok/s | 844.63, 901.95 | **889.08, 924.18** |
| 1,500 | 785.39, 760.67 | 906.03, 862.15 | **958.98, 973.10** |

Each read includes the process's first read of the embedding table (some 0.2 s), so the reads' own gain is larger
than the 18 to 25% the table gives.

The code prompt (`engine/fixtures/qwen-code-prompt.bin`, 1,354 tokens) in the app's pieces of 1,024, the release 0.1.9
engine then main with this and the copy engine's moves (below), one rig job: 810.45 and 960.28 tok/s (a piece of 1,024
and the last 330, then two of 677). The chat prompt in pieces of 300, which this does not touch: 587.42 and 587.51.

**Tried and not kept:** every prompt in the fewest pieces of up to 1,024 as even as they can be. In a scripted session
(`lab/session.py session`, eight requests of Claude Code's shape, served as the app serves UD-IQ4_XS) its read of
2,103 tokens became three pieces of 701 (a pair and one alone) and took 2.10 s for 1.90 (a pair of 1,024 and a last 55
read the short way); with the rule above it is cut as before (1.98 s, the spread of two runs). Those 2,103 tokens
from position 0 read at 1,039.26 and 1,016.19 tok/s as a pair of 1,024 and a last 55, at 909.83 and 917.29 as two
pairs of 526. A pair whose pieces
differ is not slower: 1,600 tokens read at 995.88 and 975.80 tok/s as 1,024 and 576, 980.13 and 980.19 as two of 800;
1,900 at 1,038.23 and 1,045.50 as 1,024 and 876, 1,045.87 and 1,044.00 as two of 950.

**The bits:** the gate's batch of 46 is one piece either way: UD-IQ4_XS `verify ... --vram-gb 9 --still --batch 46`
printed `ccedd55e2892fec9`. A read cut otherwise is a long read whose last bits are its own (a long piece's sums
follow how the work is split, [docs/architecture.md](../docs/architecture.md)): in the session above the replies part
from the fourth request on, after a first read of 1,241 tokens that the server's places cut differently. Reads whose
pieces pair already (the 10,000-token chat prompt in pieces of 1,024, the reads of 50,000 and 100,000 tokens, the code
prompt in one piece) are cut as before, to the token.

**Deep in a context, UD-Q5_K_M** as the app starts it at a context of 262,144 (`KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`,
`--ctx 262144`, 4,017 experts in VRAM), the first 50,452 tokens of the 100,000-token prompt in pieces of 1,024, so that
its last 1,300 tokens are read after 49,152, `KEYHOLE_EVEN=0` then this build's cut, in one rig job: those last tokens
took 1.06 s as a lone piece of 1,024 and 0.38 s as a last piece of 276 (its halves), 1.44 s in all, and 1.16 s as a
pair of two of 650, a fifth less (the whole read 43.3 and 43.2 s).

**Not checked:** the other files (the rule is the same for each); a served session's reads beside its writing.

## A long piece's moves by the copy engine (2026-12-12)

**The question.** A piece that trades moves experts into VRAM at each layer (`moves.rs`, `move_up`): the ones it
picked most that VRAM lacks take the slots of the ones it picked least, some before the layer's experts and the rest
once the layer is computed (`settle`). Each move was packed by the CPU into wgpu's staging memory and copied by
wgpu's queue at its next submission (`write_buffer_with`): a copy in the queue's line, before the experts that read
its slot, while the queue computed nothing.

**Counted first.** `KEYHOLE_TIMES` now prints, for each piece, its moves a layer before its experts and after them,
and their MB a layer. UD-Q5_K_M with the app's settings at a context of 262,144 (`KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`;
12.3 GB of RAM locked, the PC having no more free, so 4,017 experts in VRAM and room for 5,318 in RAM: no move
arrives late, `late_on`), a prompt of 50,000 tokens of code in pieces of 1,024: 4.9 moves a piece's layer before its
experts and 8.1 after them on average over the 50 pieces, 29.9 MB a piece's layer at 2.3 MB an expert (the first
pair's first piece 31.5 and 12.5, 101 MB). With `KEYHOLE_TIMELINE=20`, the GPU's clock from the end of one piece's
layer up to its picks to the start of the other's experts, where the queue's copies stood, at the read's fifth pair:
1.11 ms before a pair's first piece's experts (its moves before them, and the second piece's after its layer before)
and 1.66 ms before the second's (the first's after the layer, the second's before), of a pair's layer of 39.99 ms:
2.8 ms, 7%, at some 21 GB/s.

**Built** (on by default; `KEYHOLE_READ_MOVES_DMA=0` gives the queue's copies, as before). Where the card has a copy
engine, a piece or pair that trades packs each move over the threads into RAM of the engine's own (room for 48
experts, 110 MB for UD-Q5_K_M's, taken at the first piece that trades), 16 at a time, and gives each chunk's copies to
a thread of its own (`moves.rs`, `Pieces`). The queue writes a count into a word in RAM after each run's layer of
experts and before each piece's or pair's first layer (`Gpu::write_word`); the thread has the engine copy a chunk once
the word says the queue has done all it was given before the chunk, so that no kernel before that point still reads a
slot the chunk writes, and sets an event once the copies are done. A layer's next experts, of either piece, wait on the
GPU for the event of the layer's last chunk (`pieces_wait`). Every move is copied before anything but a piece's layers
reads or moves what VRAM holds: before a piece or pair begins (`copied`), before a step (`arrive`), and at the end of a
read (`pieces_end`). The tables are written as before and at the same points, and each slot holds the bytes the
queue's copy wrote, packed by the same function, so every output is the same.

**The bits.**

| check | result |
|---|---|
| the chat prompt (10,000 tokens) in pieces of 1,024, context 16,384, 20 tokens written, `--save`: the build before (main `1566dd4` with the count line alone), this one with the switch off, and on; each with 4,515 experts in VRAM | the three files the same (`f36ed191d5001461`, md5's first 16 digits) |
| UD-Q5_K_M's gate as a batch of 46 (`--still`) | `bca5f6ec7b18dfa3`, all 1,840 picks |
| the same with every piece trading (`--batch 46 --trades 0`), the switch on (340 moves in 40 chunks through the engine) and off | `ecc2dbba54576305` both, all 1,840 picks |
| Flash-Next, `--batch 46 --trades 0` and `--still --batch 46` (3,255 experts in VRAM) | `af0aea7703ac6ea4` and `f6619eb5c28cdb77`, all 2,208 picks, KL 1.3e-9 |
| `cargo test` | 217 passed |

A first trio of the chat prompt's runs, where the build before had loaded 4,516 experts and the others 4,515, gave
the build before other bytes, as a hot set of another size does.

**The speed.** UD-Q5_K_M, the 50,000 tokens as above, one run in each of two rig jobs, the drive at 5.41 GB/s in the
load of both:

| | off | on |
|---|---|---|
| the read | 1,208.35 tok/s | **1,251.41** (+3.6%) |
| a pair's layer on the GPU's clock (`KEYHOLE_TIMES`, pairs 2 to 9) | 39.2 ms | 37.6 |
| of it from the first piece's picks to its shared expert (the copies, the second piece's experts and layer) | 21.0 | 19.2 |
| the CPU's experts waiting for the drive, ms a piece's layer, over the read | 1.42 | 1.59 |

A read this long on this file waits for the drive in some of its pairs, and how much moves from run to run by more than
the change does. Two runs in one rig job, the switch off then on: 1,210.49 and 1,202.68 tok/s, the second waiting for
the drive 2.42 ms a piece's layer for 1.35, from its twelfth pair on; on then off, the drive at 4.74 and 4.70 GB/s in
the loads: 1,181.73 and 1,133.87, waiting 2.95 and 3.60. In the pairs 2 to 9 the pair's layer is 37.6 to 38.4 ms in the
three runs on, 39.2 and 39.3 in two runs off, and 41.3 off in the job whose drive was slow. With
`KEYHOLE_TIMELINE=20` at the fifth pair, the build before against this one: 1.11 and 0.12 ms before the first piece's
experts, 1.66 and 0.38 before the second's, a pair's layer 39.99 and 38.35 ms. The rest of the 2.8 ms did not come
back: the layers up to their picks take 0.1 to 0.3 ms longer each while the engine copies beside them (11.37 and
11.40 ms against 11.57 and 11.55), and the GPU waits for each event and each count behind a barrier.

UD-IQ4_XS, the same read, off then on in one rig job: 1,178.42 and 1,194.59 tok/s (+1.4%), a pair's layer 40.1 and
40.0 ms. Its pairs wait for the CPU's experts (the GPU idle 2.3 to 3.0 ms a layer before the next layer), and the moves
after a pair's second piece's layer already went to the copy engine by the mover (RAM holds every expert VRAM lacks:
`move_up_late`), so the 0.3 ms less on the GPU before the shared expert shows little in the read.

The chat prompt in pieces of 1,024 (the runs of the bits above): 1,151.04 and 1,143.30 tok/s on, 1,105.51 and
1,106.19 off, 1,114.73 and 1,101.77 the build before (the mean on +3.6% over the mean of the other four).

```
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1
KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 KEYHOLE_TIMES=1 $E run $MU5 $C4/warm-wiki-1200.bin PROMPT --tokens 2 --ram-gb 16 --head $HEAD4Q --draft 8 --ctx 262144 --batch 1024
# with KEYHOLE_READ_MOVES_DMA=0 for off; KEYHOLE_TIMELINE=20 for the GPU's moments; and the same with $MUX
KEYHOLE_TIMES=1 $E run $MU5 $C4/warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 20 --ram-gb 16 --head $HEAD4Q --draft 8 --ctx 16384 --batch 1024 --save OUT.bin
$E verify $MU5 $C4/warm-wiki-300.bin $CQ/q5km/model-check-prose.bin --vram-gb 9 --batch 46 --trades 0     # and --still
$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --batch 46 --trades 0      # and --still
```

**Not checked:** Flash-Next's long reads (its gates alone), and the 4-bit-experts and 8-bit files' (Flash-Next's gate
covers the IQ4_NL experts' packing); a real session; a card without a copy engine, where nothing changes. The main
thread never waited for room in the engine's RAM over the 50,000 tokens, and 7 ms in all over the chat prompt.

## A long piece's products on the matrix units: where the time goes, and the limbs made once (2026-12-12)

The units' products of the section from 2026-12-09 run at some 55% of what four limbs allow: `kbench mma rate` gives
the units 49.1 T int8 multiply-adds a second, so a product of f32 inputs in four limbs could do some 12.3 T, and `kbench
mma q8 1024 5 all` gives the Q8_0 products of a piece of 1,024 5.5 to 6.7 T. A workgroup makes its positions' limbs
(the block's power of two, each number's int32, its four bytes, and for Q4_K and Q5_K the block's Σx) for every block
it multiplies, so each position's limbs are made once for each tile of 64 rows: 193 times for a product of 12,352 rows.
This section measures where the kernel's time goes and builds the limbs made once, ahead of the products, with the same
bits. They pay on some packings and not on others; the engine does not take them.

**In short:**
- **Where the time goes.** The driver's machine code of the engine's Q8_0 kernel (`kbench mma isa`): a block's loop is,
  for each subgroup, 32 products of 16 × 16 × 16 on the units and some 230 other vector instructions. Some 65 make the
  limbs; some 112 add the block into the outputs (each output's two conversions from int32 to f32, its fma, multiply
  and fma, and the int32 sums' shifts by 2^8: 7 instructions an output a block, 14 for Q6_K, whose two halves of a
  block are added apart); the rest are addresses and the weights' bytes. Each subgroup also loads 20 operands of 1 KB a
  block from workgroup memory. 116 registers.
- **The limbs made once** (`mma::limbs`, then `mma::product` with `made`): every output the same bits as the engine's
  kernel, on every product shape and packing measured. The largest product, 12,352 × 2,048 for a piece of 1,024: Q8_0
  3,765 → 3,408 us (-9.5%), Q5_K 4,225 → 3,692 (-12.6%), Q4_K 4,069 → 3,655 (-10.2%), but Q6_K 4,167 → 4,249 (+2.0%)
  and IQ4_XS 3,488 → 3,542 (+1.5%). Q5_K gains on every product but the 260-row ones; Q8_0's products of 2,048 rows
  gain about what the extra pass costs; every packing's 260-row products lose.
- **Not taken.** On Qwen4-35B-A3B's files the products that gain are a small part of a long read: from kbench's piece
  totals it would take some 18 ms off a piece of 1,024 on the 4-bit-experts file and on UD-IQ4_XS (2.3% and 2.2% of a
  read at their 1,317.58 and 1,232.75 tok/s), and some 3 ms on UD-Q5_K_M (0.4%), whose attn_qkv_gate is Q6_K. The
  engine's kernels are left as they were, to the word.

### Where the time goes

`kbench mma isa [SHAPE] [made|limbs] [CODES]` prints the driver's code of the kernel for the product of 12,352 rows of
2,048 (`made`: the product that copies limbs made ahead in; `limbs`: the kernel that makes them). Counted over the loop
of one block of the engine's Q8_0 kernel, for a subgroup: 32 `v_wmma_i32_16x16x16_iu8`; 32 `v_cvt_f32_i32`, 32
`v_fmac_f32` and 16 of its 24 `v_mul_f32`, the outputs' sums; 32 of its 33 `v_lshlrev_b32`, the shifts by 2^8; 8
`v_mul_f32`, 8 `v_cvt_i32_f32`, 12 `v_perm_b32` and some 20 16-bit and logic instructions, the limbs; 20
`ds_load_b128`, the operands; 2 barriers. The compiler already stores a word of Q8_0 codes as one word, and gathers
four numbers' bytes of a limb into one word before storing it.

Where the time goes was measured by a build with parts of the kernel cut out (the outputs then wrong, the time
alone read; the build not kept), `kbench mma q8 1024 5` and `kbench mma kq KIND 1024 5` on the product of 12,352 ×
2,048, in one rig job each:

| packing | the engine's kernel, us | the outputs' sums cut (an integer add each) | the shifts cut | the limbs made ahead | made ahead, the outputs' sums cut |
|---|---|---|---|---|---|
| Q8_0 | 3,913 | 3,633 (-7.2%) | 3,802 (-2.8%) | 3,630 (-7.2%) | 3,262 (-16.6%) |
| Q5_K | 4,189 | 3,868 (-7.7%) | 4,043 (-3.5%) | 3,690 (-11.9%) | 3,675 (-12.3%) |
| Q6_K | 4,260 | 3,753 (-11.9%) | 3,917 (-8.1%) | 4,233 (-0.6%) | 3,911 (-8.2%) |
| IQ4_XS | 3,504 | 3,342 (-4.6%) | 3,347 (-4.5%) | 3,566 (+1.8%) | 3,246 (-7.4%) |

The parts do not add up: what bounds the kernel differs by packing. Q6_K's outputs' sums are twice the others' and
cost it 12%; its limbs cost it nothing. With Q8_0's limbs made ahead and its outputs' sums cut, the product does 7.94 T,
65% of what four limbs allow: what is left is the units fed from workgroup memory and the block's two barriers. The
outputs' sums are the arithmetic that gives the bits (two conversions, fma, multiply, fma an output a block); no way
to do them in fewer instructions with the same roundings was found.

### The limbs made once

`mma::limbs` makes the limbs of every row of x (a position's, or a pair's) once: eight threads a block of 32 numbers,
the same arithmetic as the product's own (`block_limbs`), written as a record of 9 vec4 a row and block: the four limbs'
32 bytes each, the block's 2^-S and its Σx. `mma::product` with `made` takes these records where x was and copies each
block's chunks of 16 bytes into its limbs in workgroup memory, a limb a subgroup; the rest of the kernel is the
engine's. A piece of 1,024 rows of 2,048 takes 16 us to make; of 8,192, 67.

`kbench mma q8 1024 5 all` (Q8_0) and `kbench mma kq KIND 1024 5 all` (the K-quants and IQ4_XS: random blocks with sane
scales packed as the engine lays them out), each product's outputs from the limbs made ahead compared with the
engine's kernel's at every output, one rig job each; the engine's kernel and the made ahead in the engine's shape, us:

| product (runs a piece) | Q8_0 | Q5_K | Q6_K | IQ4_XS |
|---|---|---|---|---|
| hc_attn_down, hc_ffn_down 260 × 8,192 (80) | 418 → 510 | 555 → 563 | 512 → 598 | 418 → 511 |
| hc_attn_up, hc_ffn_up 8,192 × 256 (80) | 301 → 293 | 354 → 315 | 376 → 380 | 300 → 289 |
| linear: q, k, v, z, b, a 12,352 × 2,048 (30) | 3,889 → 3,430 | 4,147 → 3,658 | 4,314 → 4,243 | 3,524 → 3,536 |
| linear: out 2,048 × 4,096 (30) | 1,261 → 1,255 | 1,541 → 1,352 | 1,489 → 1,497 | 1,248 → 1,271 |
| attention: q, k, v 9,216 × 2,048 (10) | 2,875 → 2,600 | 3,117 → 2,751 | 3,075 → 3,179 | 2,609 → 2,631 |
| attention: out 2,048 × 4,096 (10) | 1,288 → 1,277 | 1,537 → 1,348 | 1,494 → 1,508 | 1,264 → 1,295 |
| shared: gate, up 1,024 × 2,048 (40) | 376 → 366 | 451 → 410 | 448 → 447 | 373 → 377 |
| shared: down 2,048 × 512 (40) | 167 → 163 | 212 → 184 | 208 → 200 | 169 → 168 |
| the piece, ms | 275.4 → 264.7 | 316.4 → 285.3 | 317.0 → 323.2 | 261.0 → 269.3 |

Every output was the engine's kernel's on every line. Q4_K's largest product: 3,888 → 3,641 us. Made ahead, other
shapes were tried beside the engine's (64 × 64, tiles of 2 × 2 a subgroup): 64 × 128 (2 × 4) was slower on every
product of every packing; 128 × 64 (4 × 2) was faster on a few, by 2 to 7% (Q8_0's 8,192 × 256 and 1,024 × 2,048,
Q5_K's attention q, k, v and shared gate and up, IQ4_XS's three largest) and slower on the rest; for Q8_0, 64 × 64
with 4 × 1 and 128 × 64 with 8 × 1 were slower or the same. The copy's choice of limb follows the subgroup
(`SubgroupId`), so that the compiler branches once a subgroup; chosen by thread, every branch was masked.

Q8_0, Q4_K and Q5_K gain where the rows are many (Q4_K and Q5_K make Σx for each tile too); Q6_K and IQ4_XS do not:
what bounds them is elsewhere (above). Made ahead for the products of 1,024 rows or more, the Q8_0 piece would go from
275.4 to 257.4 ms, some 18 ms. On the files: the 4-bit-experts file's dense products are Q8_0 (18 ms of a piece's 777
at 1,317.58 tok/s: 2.3%); UD-IQ4_XS's attn_qkv_gate is Q5_K and most of the rest Q8_0 (some 18 ms of 831: 2.2%);
UD-Q5_K_M's attn_qkv_gate is Q6_K, which does not gain (its Q8_0 attention and shared expert some 3 ms of 930: 0.4%).
These are kbench's numbers, one run each, not the engine's. Under a twentieth of the units' time, the limbs made ahead
were not taken into the engine.

### The bits

- The limbs made ahead, then the product: every output of every product above the engine's kernel's, to the bit, at
  every shape tried, for Q8_0, Q4_K (the largest product), Q5_K, Q6_K and IQ4_XS; again on the final code for the
  largest product of each.
- The engine's kernels: the code that writes them is as it was. A test (run once with `cargo test`, not kept)
  compared the SPIR-V words of 576 kernels (six packings, four shapes, six sizes, four ways of taking rows) and of
  three markers with those the code before writes: every word the same. So the engine runs the same kernels; no gate,
  read or comparison of saved replies was run for it. `cargo test`: 219 passed, 1 ignored.

### Not done, not checked

- The experts by expert with their limbs made ahead: not measured. Each (position, pick) pair's limbs are made for
  every tile of 128 rows, for gate and for up (8 times for an expert 512 wide); made once a position they would serve
  every pick. On UD-Q5_K_M (gate and up Q5_K, down Q6_K) gate and up are some two thirds of the experts' 5.3 ms of a
  piece's layer; at the dense products' 12% that is some 0.4 ms of a pair of pieces' 41.1 ms layer.
- Q6_K's outputs' sums, twice the others' (its scales are of 16 weights), cost it 12%; the arithmetic that gives the
  bits needs them all.
- The IQ4_NL and IQ4_XS codes' levels are read from a table in workgroup memory, two reads a byte; not looked at.
- The 260-row products (the mixers' down) keep their kernel in any case: the limbs of 8,192 numbers made ahead cost
  more than the 5 tiles of rows save.

## A long piece's delta rule by chunks (2026-12-12)

At a full context's load a long read of Qwen4-35B-A3B waits for the GPU on its pairs' layers, and of the GPU's part of a
piece of 2,048 positions the delta rule took 0.101 ms a position of 0.95 (`engine timing`, below): 6.9 ms of each of
the 30 linear-attention layers. Its kernel for pieces (`delta_chunks`) walks a run's positions one after another, a
workgroup a value head: 32 workgroups for the card's 80 compute units, each waiting at every position for the one
before. This section computes it in chunks (`engine/src/qwen4_kernels/delta_chunk.rs`), the form the delta rule's
paper gives for long sequences (Yang et al., arXiv 2406.06484, in [prior-art.md](../docs/prior-art.md)) and the
model's own reference code takes (transformers' `torch_chunk_gated_delta_rule`).

**In short:**
- **Three kernels for runs of 512 positions or more** (`KEYHOLE_DELTA_CHUNK=0`: never; `KEYHOLE_DELTA_CHUNK_FROM=N`,
  at least 9: from N positions): for every value head and chunk of 32 positions at once, the part of a chunk that
  does not depend on the state before it; then a workgroup a value head and block of 16 of its 128 columns (256
  workgroups on Qwen4-35B-A3B, 384 on Flash-Next) walks the chunks in order with that block of the state; then the
  gated norm, a workgroup a position and head. Steps, checking runs and pieces under 512 positions keep their
  kernels, so every gate prints its hash as before. No VRAM is taken: the chunks' numbers go where the convolution
  has already read the projection's q, k and v.
- **The GPU's part** of a piece of 2,048: the delta rule 0.101 → **0.025** ms a position (6.9 → 1.7 ms a layer), the
  whole 0.95 → 0.90.
- **A pair's balance priced anew.** A long piece of a pair gives the GPU's scratch as many of RAM's experts as leave
  the CPU no longer than the GPU (`BALANCE_UP`, 2026-12-08, before the matrix units), which priced a piece's layer up to
  its picks at 16 to 17 µs a position; it took 11.0 µs before this change and 9.0 to 9.6 µs with it, so the CPU was
  given experts the GPU would have finished sooner, and with the chunks the pair waited for the CPU. Where the other piece's delta rule
  goes by chunks it is priced at 8.8 µs (`BALANCE_UP_CHUNKED`; `KEYHOLE_BALANCE_UP=MS` sets it).
- **The read of 50,000 tokens at a full context's load**, without the chunks and with them and the new price, on the
  code of this record's last runs (with a long piece's moves by the copy engine, two sections before): UD-IQ4_XS
  1,231.47 → **1,441.09** tok/s (+17.0%; +15.2% and +17.9% on the code before). UD-Q5_K_M no faster there (1,214.63 and
  1,240.16 without, 1,208.30 and 1,231.81 with), where one pair on the code before gave +14.6% and four pairs before the
  copy engine's moves +0.9 to +5.6%: its pair waits for the CPU's experts, and the GPU's shorter layer turns into a
  longer wait. The 4-bit-experts file 1,281.62 → 1,383.49 (+7.9%, before the copy engine's moves). The new price alone,
  without the chunks, read UD-IQ4_XS at 1,311.64.
- **The bits:** in a unit test the chunks' outputs and states are nearer f64 than `delta_runs'`, over 75 positions
  and over 1,024; with the chunks forced from 9 positions the 46-token gates keep every pick with the KL of record on
  UD-IQ4_XS, UD-Q5_K_M and Flash-Next; a long read with them follows the build without them within the controls before
  the copy engine's moves and above them after (KL 1.05e-2 for 2.6e-3 to 4.3e-3); two runs keep the same bytes.

### The arithmetic

Within a chunk of n positions from the state S₀ before it, with g_r = A softplus(a_r + dt) the log of position r's
decay, β_r, q̂_r and k̂_r as the walk takes them, γ_r = exp(g_0 + ... + g_r) and e_rs = exp(g_{s+1} + ... + g_r):

- δ_r = β_r (v_r − γ_r S₀ᵀk̂_r − Σ_{s<r} e_rs (k̂_r·k̂_s) δ_s), a lower-triangular system: (I + A) Δ = B V − B Γ K̂ S₀,
  with A_rs = β_r e_rs (k̂_r·k̂_s) below the diagonal. With T = (I + A)⁻¹, U = T B V and W = T B Γ K̂: Δ = U − W S₀.
- o_r = γ_r S₀ᵀq̂_r + Σ_{s≤r} e_rs (q̂_r·k̂_s) δ_s, and the state after the chunk is γ_{n−1} S₀ + Σ_s e_{n−1,s} k̂_s δ_sᵀ.

T, U, W and the products e_rs (q̂_r·k̂_s) depend on the chunk alone, so `delta_chunk_prep` computes every chunk of
every head at once (256 threads a head and chunk; T by forward substitution, a thread a column held in registers).
Only Δ, the outputs and the state follow the chunks in order, and each of a head's 128 columns of the state goes its
own way through them, so `delta_chunk_walk` holds 16 columns a workgroup. Each decay is the exponential of a sum of
logs of one sign (every g is at most 0), added from the position nearest r: nothing overflows, and no factor is the
difference of two large running sums (the reference code subtracts them). Every sum is added in one fixed order, so a
run gives the same bits every time; they are not a step's bits, nor `delta_chunks'`.

The ring of the state's copies (what a run can be taken back to, `RING`) is kept as `delta_runs` writes it: a run's
positions before the ring's first go in chunks of 32, the last perhaps shorter, and each position from there is a
chunk of one, so the state after each position the ring keeps is a chunk's, written into its copy.

The numbers go over what nothing reads after the delta rule: W, a row of the chunk's products and three numbers
(γ_r / |q_r|, e_{n−1,r} / |k_r| and γ_{n−1}) over the projection's q, k and v, 164 of its 256 floats a value head on
Qwen4-35B-A3B (213 on Flash-Next), and U over the convolved v. The load takes the chunks only where the projection has
that room.

### The kernels' cost

`engine timing`, `KEYHOLE_DELTA_CHUNK=0` and the default in one rig job, on UD-IQ4_XS (it now prints the delta rule's
kernels apart, as it prints the products'):

```
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share
KEYHOLE_DELTA_CHUNK=0 $E timing $MUX $C4/warm-wiki-1200.bin --batch 2048 --ctx 8192 --ram-gb 16    # then without the switch
```

| a piece of 2,048, ms a position over the 30 layers | without the chunks | with them |
|---|---|---|
| the delta rule | 0.101 (`delta_chunks`) | 0.025: `delta_chunk_prep` 0.009, `delta_chunk_walk` 0.014, `delta_chunk_norm` 0.002 |
| the GPU's part of the piece | 0.95 | 0.90 |

How it came, each a timing of this kind:
- The first build: the prep 0.013, the walk 0.028.
- The walk with each chunk's keys, products and numbers in workgroup memory (33 KB a workgroup): 0.035. The card then
  held fewer of the walk's 256 workgroups at once. Laid out to take 17 KB (half the threads on the positions' X and Y,
  the other half on the chunk's numbers, then on the state): 0.025.
- With parts of the kernels cut out one at a time (wrong numbers, for the timing alone): the walk's update of the state
  cost 0.013 of its 0.025, the prep's triangular solve 0.004 of its 0.013. The driver's machine code (`kbench isa
  delta_chunk_walk`) waited for each key's read before its terms, the reads being behind conditions; read four at a
  time with no condition between, the walk took 0.014. The prep's reads asked for at once and its solve a column in
  registers, with no barrier a row: 0.009.
- Eight reads at a time in place of four: the walk 0.016.

### The read

A prompt of 50,000 tokens of code at a full context's load, the app's flags, two tokens written:

```
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1
KEYHOLE_TIMES=1 KEYHOLE_DELTA_CHUNK=0 $E run $MU5 $C4/warm-wiki-1200.bin PROMPT --tokens 2 --ctx 262144 --batch 1024 --ram-gb 16 --head $HEAD4Q --draft 8
# and without KEYHOLE_DELTA_CHUNK=0, in the order the table gives, one rig job a line; the same with $MUX and $MQ4E
```

With the chunks and the balance as it was (the first build), tok/s:

| UD-Q5_K_M, in this order | without | with |
|---|---|---|
| without, then with | 1,149.13 | 1,194.07 |
| with, then without | 1,185.16 | 1,195.68 |
| without, then with | 1,156.70 | 1,220.93 |

The pairs point the same way, +3.4% on their means; the second run of a job was the faster by a few percent whichever
it was. UD-IQ4_XS read at 1,194.57 without and 1,195.59 with: no gain. On the GPU's clock (KEYHOLE_TIMES, the means of
the read's 25 pairs) a piece's layer up to its picks took 9.4 ms for 11.4, but the time from a pair's experts by
expert to its next layer, where the GPU waits for the CPU's experts, grew from 2.8 to 4.6 ms: the balance had given
the CPU the experts the GPU now had time for. With the price of its layer at 9.2 µs a position
(`KEYHOLE_BALANCE_UP=0.0092`), UD-IQ4_XS read at 1,430.14 tok/s for 1,204.42 in the same job, and that wait was 0.84
ms. The price taken (8.8 µs and the depth's as before) is fitted to the read's pairs, whose layer up to its picks took
8.98 µs a position at 3,000 positions and 9.57 at 48,000.

The final build, the default against `KEYHOLE_DELTA_CHUNK=0` (which keeps the price as it was), tok/s and the means of
the pairs' layers on the GPU's clock:

| 50,000 tokens | without | with | a pair's layer, ms | up to the picks (piece A), ms | the wait for the CPU, ms |
|---|---|---|---|---|---|
| UD-IQ4_XS (with, then without) | 1,199.97 | **1,415.34** (+17.9%) | 39.88 → 33.92 | 11.37 → 9.74 | 2.74 → 0.99 |
| the 4-bit-experts file (without, then with) | 1,281.62 | **1,383.49** (+7.9%) | 37.54 → 34.76 | 10.71 → 8.96 | 1.00 → 1.00 |
| UD-Q5_K_M (without, then with) | 1,149.82 | **1,188.69** (+3.4%) | 42.33 → 40.86 | 11.27 → 9.40 | 2.58 → 3.34 |

Of UD-IQ4_XS's gain, the price alone gives part: without the chunks and the price at that build's own layer
(`KEYHOLE_DELTA_CHUNK=0 KEYHOLE_BALANCE_UP=0.0106`), 1,311.64 tok/s, and the default after it in the same job 1,404.32.
UD-Q5_K_M's pairs still wait 3.3 ms a layer for the CPU with the new price: why was not looked into.

**On the code with the copy engine's moves** (the section before this one), the same commands, the default against
`KEYHOLE_DELTA_CHUNK=0` in one rig job each:

| 50,000 tokens | without | with | a pair's layer, ms | up to the picks (piece A), ms | the wait for the CPU, ms |
|---|---|---|---|---|---|
| UD-IQ4_XS (without, then with) | 1,237.49 | **1,426.14** (+15.2%) | 38.63 → 33.62 | 11.41 → 9.88 | 2.38 → 1.29 |
| UD-Q5_K_M (with, then without) | 1,161.17 | **1,330.85** (+14.6%) | 41.97 → 36.30 | 11.39 → 9.55 | 2.96 → 2.04 |

And on the code after main's next commits (the matrix units' limbs made once, measured and not taken), the last runs
of this record:

| 50,000 tokens | without | with | a pair's layer, ms | up to the picks (piece A), ms | the wait for the CPU, ms |
|---|---|---|---|---|---|
| UD-IQ4_XS (without, then with) | 1,231.47 | **1,441.09** (+17.0%) | 38.83 → 33.31 | 11.46 → 9.94 | 2.53 → 0.97 |
| UD-Q5_K_M (without, then with) | 1,214.63 | 1,208.30 (-0.5%) | 40.05 → 40.22 | 11.42 → 9.49 | 2.18 → 3.78 |
| UD-Q5_K_M (with, then without) | 1,240.16 | 1,231.81 (-0.7%) | 39.16 → 39.45 | 11.52 → 9.52 | 1.74 → 3.41 |

UD-IQ4_XS's gain holds over every pair. UD-Q5_K_M's does not: its run without the chunks went from 1,161.17 to 1,214.63
and 1,240.16 between those two codes, and in its last pairs the 1.9 ms its piece's layer saves become as much more wait
for the CPU's experts. Its one pair of +14.6% is not repeated; why its wait moves so was not looked into.

### The bits

- **A unit test** (`delta_rule_by_chunks_as_written_down`): a run of 75 positions from a state that is not zero, in a
  ring of three copies, at Qwen4-35B-A3B's shapes, against the steps in f64: the outputs off by 1.31e-6 at most and the
  copies of the state after the last three positions by 4.08e-8, where `delta_runs` on the same run is off by 2.32e-6
  and 5.13e-8; the same bits run again.
- **The gates at the default**, on the final build: `verify ... --vram-gb 9 --still --batch 46` UD-IQ4_XS's
  `ccedd55e2892fec9` (and so a token at a time), UD-Q5_K_M's `bca5f6ec7b18dfa3`, Flash-Next's `f6619eb5c28cdb77`, as of
  record; on the first build also Flash-Next's going back (`engine back ... --batch 4 --tokens 8 --at 40`), the same
  bits at 9 of 9 rows and `2ccb92608d152a86`.
- **The 46-token gates with the chunks forced** (`KEYHOLE_DELTA_CHUNK_FROM=9`) against the lab's reference. A piece of
  46 goes as its two halves of 23 by default, so the chunks were checked both on runs of 23 (one chunk each, the second
  from the first's state; `--batch 23` with `KEYHOLE_DELTA_CHUNK_FROM=23` gave the same) and on one run of 46
  (`KEYHOLE_HALVES_FROM=0`: chunks of 32 and 14):

| | UD-IQ4_XS | UD-Q5_K_M | Flash-Next |
|---|---|---|---|
| one run of 46 | all 1,840 picks, KL -1.0e-9, `01a11c67db17c1b3` | all 1,840, -2.2e-10, `5c6f3752855d2a8c` | all 2,208, 1.3e-9, `76806f05fe70cb5b` |
| runs of 23 | all 1,840, -1.0e-9, `8b62c19f58948749` | all 1,840, -2.2e-10, `4926f4708ad141b7` | all 2,208, 1.3e-9, `dc22329ad37975de` |

  The final build gave UD-IQ4_XS's one run of 46 the same hash as the first build; the others ran on the first build,
  whose kernels' sums the final build keeps (it names four of the prep's terms by their components and changes the
  balance, which no 46-token gate reaches).
- **A long read** (UD-IQ4_XS, the chat prompt of 10,000 tokens, `$C/qwen-keep/chat.bin`, pieces of 1,024 at the read's
  flags above, then 250 tokens written; `--tokens 250` in place of 2): a run with `KEYHOLE_DELTA_CHUNK=0` keeps its reply
  (`--save`), and runs follow it (`--follow`: the share of its most likely token and the mean KL over the 249 tokens
  after the first). The controls are the build without the chunks with only its sums in another order:

| following the kept run without the chunks | the same most likely token | KL |
|---|---|---|
| the final build | 96.8% | 1.58e-2 |
| the final build, pieces of 2,048 | 97.2% | 1.66e-2 |
| the chunks with the balance as it was | 98.4% | 1.45e-2 |
| the same, pieces of 2,048 | 98.0% | 1.99e-2 |
| without the chunks, `KEYHOLE_PAIRS=0` | 98.0% | 1.48e-2 |
| without the chunks, pieces of 2,048 | 97.6% | 1.57e-2 |
| without the chunks, the price of the balance at 10.6 µs | 97.2% | 1.30e-2 |

  Each line is one sample. The final build's KL falls inside the controls' and its share one token below their lowest
  once. This reply's distances are larger than the matrix units' section's on the same prompt (2.3e-3 to 4.0e-3 on
  UD-IQ4_XS, there with fewer of the app's flags), for the controls as for the change; which flag makes the
  difference was not looked into. Two runs of the final build kept the same 248,361,012 bytes, and two of the first
  build.

  On the code with the copy engine's moves, which holds a few more experts in VRAM (5,707 to 5,710 for 5,591) and so
  reads other bits, the same check from a kept run of that code without the chunks:

| following the kept run without the chunks, with the copy engine's moves | the same most likely token | KL |
|---|---|---|
| the chunks | 97.6% | 1.05e-2 |
| the chunks, pieces of 2,048 | 96.0% | 1.15e-2 |
| without the chunks, `KEYHOLE_PAIRS=0` | 98.8% | 4.31e-3 |
| without the chunks, pieces of 2,048 | 99.2% | 2.60e-3 |
| without the chunks, the price of the balance at 10.6 µs | 98.8% | 4.23e-3 |

  Here the chunks are above every control, at 2.4 to 4.4 times their KL: the walk and the chunks round differently in
  every linear-attention layer, where the controls change only the order of the experts' sums. Which of the two is
  nearer the model on a long text was not measured. In the unit test, on random inputs, the chunks are the nearer to f64
  over 1,024 positions as over 75 (outputs off by 2.06e-6 for `delta_runs'` 3.11e-6, the kept states by 4.30e-8 for
  4.46e-8; over 300, 1.92e-6 for 3.11e-6; the test's count set by hand for those runs). That code's load holds a count
  of VRAM experts that varies from run to run (5,697 to 5,710 in these runs, with the chunks or without), and two loads
  of 5,697 and 5,708 gave other bytes, as any two hot sets do; with the hot set pinned (`--vram-gb 9`: 5,281 experts)
  two runs with the chunks kept the same 248,361,012 bytes.

### Not done, not checked

- UD-Q5_K_M's read waits for the CPU's experts, with the new price or without it, and gains nothing in the last pairs;
  whether the balance reaches its experts, and why its wait moves from run to run, was not looked into.
- Whether the chunks or the walk is nearer the model on a long real text: the lab's reference was not run past the
  46-token gates.
- The price of the build without the chunks (`BALANCE_UP`) is the old one: at its own layer's time it read UD-IQ4_XS at
  1,311.64 tok/s for 1,199.97. That build is now what `KEYHOLE_DELTA_CHUNK=0` turns back to, and was left as it was.
- Flash-Next's long reads take the chunks too (the balance is not used on its experts): only its 46-token gates were
  run with them; its read, which waits for the CPU's experts and the drive, was not timed or followed.
- The 8-bit file was not run; the 4-bit-experts file's read was timed but not followed; reads of other lengths and
  pieces (`KEYHOLE_LEND`), deeper contexts, a served session and the app were not run.
- The chunk of 32 positions and the block of 16 columns were not varied: the kernels' threads are laid out for them.
- Other cards and drivers. The prep takes 42 KB of workgroup memory a workgroup; no subgroup operations.

## UD-Q5_K_M's long read: the scratch from RAM and the balance (2026-12-13)

The section before this one left UD-Q5_K_M's 50,000-token read no faster with the delta rule by chunks: its pairs waited
for the CPU's experts, and why was not looked into. The balance (`scratch_choice`, 2026-12-08), which gives a long
piece's scratch as many of RAM's experts as leave the CPU no longer than the GPU, never ran on this file. It runs only
where the GPU lays the scratch out from the store's RAM itself (`Direct`, `qwen4/direct.rs`), and the lay-out kernel took
no Q6_K, whose blocks of 210 bytes are not whole words: UD-Q5_K_M's experts' down is Q6_K in every layer
([docs/quants.md](../docs/quants.md)). So every long piece of this file went with the fixed threshold of 32 positions,
its scratch packed by the CPU.

**In short:**
- **Four changes**, each on by default with a switch: the lay-out kernel takes Q6_K's blocks two at a
  time (`KEYHOLE_SCRATCH_Q6K=0`), so UD-Q5_K_M, UD-Q5_K_XL, UD-Q6_K_XL and all of UD-Q4_K_M's layers get the scratch from
  RAM and the balance; the balance prices the CPU's K-quant experts by their bytes (`KEYHOLE_BALANCE_BYTES=0`), since
  UD-Q5_K_M's took the CPU more than UD-IQ4_XS's prices said; the scratch is laid out from RAM while VRAM holds less
  than half of the experts, not only below a third, on the K-quant files whose experts are larger than UD-IQ4_XS's (UD-IQ4_XS
  and the IQ4_NL experts keep the third; `KEYHOLE_SCRATCH_SHARE=N` sets 1/N for every file); and RAM's slots the GPU
  has read are freed as each piece of its work is done (`KEYHOLE_SCRATCH_EARLY=0`).
- **A session-shaped read of 50,000 tokens** (the chat prompt five times over) at a context of 262,144, with the RAM the
  app gives UD-Q5_K_M on this PC, against main `bfe0dd5`'s code (this build with the switches): UD-Q5_K_M 1,068.3 →
  **1,124.1** tok/s on the means of four rig jobs, two in each order (+5.2%; the pair's layer 45.0 to 48.1 ms → 43.3 to
  44.3, the GPU's wait for the CPU 5.8 to 7.1 → 3.9 to 4.3), UD-Q4_K_M 1,268.8 → **1,329.7** (+4.8%, two jobs). Against
  main `6c309e3`'s executable, before its cheaper call of the CPU's experts, the same changes but the fourth gave
  UD-Q5_K_M +10.5% and +6.9% and UD-Q4_K_M +11.0%.
- **Where the GPU is a pair's bound** nothing moves: UD-Q5_K_M on 50,000 tokens of this repository's text read at
  1,388.43 tok/s for main's behaviour's 1,373.40 in one rig job (the CPU, with VRAM's experts lent to it, computing 11.5
  ms a piece-layer for 9.3). UD-IQ4_XS, 5,800 experts in VRAM at that load, its pairs waiting for the GPU, keeps main's
  path: its prices are as before, and the RAM is not taken above half the experts in VRAM (one read of the
  session-shaped text at 1,342.70 tok/s, where main's behaviour read it at 1,334.23 and 1,389.98 in two other jobs).
- **The record's own command** (`--ram-gb 16`) leaves UD-Q5_K_M's store 12.3 GB, 5,318 experts, and 827 of the model's
  experts in neither VRAM nor RAM: that read waits for the drive (3.1 and 5.0 ms a piece-layer in the runs of the
  section before), and RAM then holds under three quarters of the experts, where `Direct` is not made. Nothing changes
  there.

### Where the time went

The commands are the section before's, with `--ram-gb 20`: what the app gives UD-Q5_K_M at a context of 262,144 on this
PC (`app/fit.mjs`; a real session in the app's chat locked 16.3 GB for experts and 3.69 GB for the
old keys, the same split).
`PROMPT` is the first 50,000 tokens of this repository's text (as before), or the session-shaped text: the 10,000-token
chat prompt (`$C/qwen-keep/chat.bin`: a system prompt with tools, a conversation, tools' results) five times over
(`for i in 1 2 3 4 5; do cat $C/qwen-keep/chat.bin; done > chat5.bin`), whose picks VRAM serves at 80 to 87% a piece where it
serves 87 to 96% of the repository's text's, nearer a session's long pieces (60 to 76%).

```
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1
KEYHOLE_TIMES=1 $E run $MU5 $C4/warm-wiki-1200.bin PROMPT --tokens 2 --ctx 262144 --batch 1024 --ram-gb 20 --head $HEAD4Q --draft 8
# UD-Q4_K_M the same; UD-IQ4_XS with --ram-gb 16, as the section before; KEYHOLE_TIMELINE=20 for the counts of each side's experts
# main's behaviour: KEYHOLE_SCRATCH_Q6K=0 KEYHOLE_BALANCE_BYTES=0 KEYHOLE_SCRATCH_SHARE=3 (KEYHOLE_SCRATCH_EARLY changes nothing there)
```

On main's executable (`6c309e3`), the means of the pairs whose pieces are both 1,024 positions, from the fifth pair on
(ms a layer; on the GPU's clock the pair's layer and the time from a piece's experts by expert to its next layer, where
the GPU waits for the CPU; on the CPU's clock the CPU's experts of a piece, and of it the computing):

| read | tok/s | a pair's layer | the GPU's wait | the CPU's experts (computing) | the scratch's packing |
|---|---|---|---|---|---|
| UD-Q5_K_M, this repository's text | 1,380.49 | 35.8 | 0.95 | 10.3 (9.3) | 0.2 |
| UD-IQ4_XS, the same (`--ram-gb 16`) | 1,426.04 | 34.7 | 0.79 | 11.4 (10.5) | 0.0 |
| UD-Q5_K_M, the session-shaped text | 1,037.26 | 47.6 | 7.02 | 18.2 (15.3) | 1.0 |
| UD-Q5_K_M, 100,000 tokens of this repository's text: its pairs past 84,000 positions | 1,315.09 (the read) | 44.0 | 4.46 | 16.1 (13.7) | 0.7 |
| a real session in the app's chat, this file, its 17 pairs of 1,024 positions and more | | 45.1 | 6.32 | 14.4 (13.3) | 3.0 |

So at the app's RAM the repository's text keeps UD-Q5_K_M's pairs on the GPU, as UD-IQ4_XS's, and a session's text, or
a context past the cache of 81,920 positions, puts them on the CPU. With `KEYHOLE_TIMELINE`, the CPU's clock of the
session-shaped read (on a build with changes 1 and 3 below and the prices as before) showed the CPU never idle: a
pair's layer of 44 ms was the CPU's two pieces' experts (15.2 and 16.5 ms), the second piece's moves into VRAM before its experts (4.9 ms) and some 7 ms of
picks read back, tables, the scratch and sums written, while the GPU waited 3.8 and 8.4 ms for the two pieces' sums.

### What was built

1. **Q6_K in the lay-out kernel** (`direct.rs`, `KSPLIT`, `KqLayer::of`). Two blocks of Q6_K are 420 bytes, 105 whole
   words: a workgroup takes 16 blocks as 8 such pairs, writes each block's first 208 bytes to the matrix's first part (the
   second block's shifted by half a word) and the two d's in one word of its second part, as `kquant_kernels::pack` lays
   them out. The unit test `the_kq_kernel_lays_out_what_pack_expert_does` checks the bytes against `pack_expert` for
   Q5_K, Q5_K, Q6_K, for Q6_K three times and for IQ4_XS, IQ4_XS, Q6_K. Where RAM holds three quarters of the experts or
   more (`Direct::new`, as before), `Direct` is now made for these files, and with it the balance runs on their pairs.
2. **The CPU's prices by an expert's bytes** (`batch.rs`, `Qwen4::balance`). With `KEYHOLE_TIMELINE=20` the
   session-shaped read's 48 piece-layers gave the CPU's experts and pairs a piece-layer (113 to 127 experts, 1,046 to
   1,278 pairs) and their time computing (14.0 to 16.5 ms): fitted, 0.0221 ms an expert and 0.0106 a pair (0.22 ms off
   at the root of the mean square), or 0.0119 a pair at 0.009 an expert (0.26 off); the balance priced 0.009 and 0.0088,
   UD-IQ4_XS's. So it saw the CPU done 3 to 4 ms sooner than it was and gave the scratch 2 to 12 experts a piece-layer.
   The K-quants' CPU prices are now UD-IQ4_XS's times the layer's expert's bytes over UD-IQ4_XS's 1,703,936: 1.351 for
   UD-Q5_K_M (0.0122 and 0.0119), 1 for UD-IQ4_XS, whose split is as before. The GPU's price was not changed (below).
3. **The scratch from RAM below half the experts in VRAM** (`direct.rs`, `few_in_vram`). Since 2026-12-07 the GPU took
   the store's RAM and laid the scratch out from it only while VRAM held less than a third of the experts, a rule made
   before the balance, when a fixed threshold of 24 or 32 positions lost 1.6 to 3.5% at the default load. UD-Q5_K_M
   holds 4,171 of 10,240 at a context of 262,144 (UD-Q4_K_M 4,776), so the CPU packed its scratch, 0.5 to 3.7 ms a
   piece-layer. Now the RAM is taken at the first long piece below half, and the balance sizes the scratch. At any count
   (`KEYHOLE_SCRATCH_SHARE=1`) UD-IQ4_XS, 5,800 in VRAM, its pairs waiting for the GPU and its scratch near empty,
   gained nothing: 1,417.19 tok/s for 1,415.68 on this repository's text; on the session-shaped one 1,358.75 for
   1,369.59 and 1,286.56 for 1,389.98 without change 4, 1,308.49 for 1,334.23 with it (one rig job each, the first two
   before the merge with `bfe0dd5`). The driver took
   10.7 GB of the 13.9 asked for, in 10 pieces in 4.6 to 6.0 s on its thread beside the read's first 6,144 positions:
   with the old keys' 3.69 GB of RAM the GPU reaches no more, and an expert in a slot past it is packed.
4. **RAM's slots freed as the GPU's work is done** (`direct.rs`, `Direct::read_done`). A run's slots that the GPU reads
   for the scratch stayed marked until the GPU had done all the run was given, which in a pipelined read it seldom has,
   so that a read from the drive into such a slot (`Store::empty`) would wait for the GPU's latest work. Each piece of
   work now keeps its event and slots, and the slots of the work that is done are freed at once, but for those that work
   of either run not yet done still reads. Which slot an expert takes is as before. Measured at any count
   (`KEYHOLE_SCRATCH_SHARE=1` then), where UD-IQ4_XS read at 1,286.56 tok/s for main's 1,389.98, waiting 2.0 and 3.0 ms
   a piece-layer for the drive for 0.9 and 1.4: in one rig job, 1,274.50 with `KEYHOLE_SCRATCH_EARLY=0` (waiting 2.1
   and 3.0) and 1,373.26 with the change (1.0 and 1.5); in another job with the change, 1,308.49 (1.9 and 2.7). What it
   removes is not settled: a count of the store's writes that waited for the GPU (`writes into slots the GPU might still
   read`, printed at the end of a run) gave 2 in each run of the first job, 4.5 ms in all, so the waits are not those
   writes'; on UD-Q5_K_M the drive's waits stayed where they were with it (below). It moves no bit and is kept; below
   half the experts in VRAM, where the scratch is now laid out from RAM, it was not measured apart.

### The read

This build (merged with main `bfe0dd5`, the CPU's experts' call made cheaper) with main's behaviour by the switches
against its default, one rig job a line, the two runs of a line in its order; tok/s and, on the clocks, the means of the
pairs from the fifth on:

| 50,000 tokens | first | second | a pair's layer, ms | the GPU's wait, ms | the CPU computing, ms a piece | waiting for the drive, ms a piece |
|---|---|---|---|---|---|---|
| UD-Q5_K_M, session-shaped, main's then this (changes 1 to 3) | 1,091.14 | **1,148.32** (+5.2%) | 45.8 → 43.3 | 6.2 → 3.9 | 15.3 → 12.2 | 0.9, 1.2 → 2.5, 2.7 |
| the same, this then main's | **1,114.93** | 1,040.47 (+7.2%) | 47.7 → 44.2 | 7.0 → 4.3 | 14.9 → 12.1 | 2.2, 2.5 → 2.9, 3.2 |
| the same, main's then this (changes 1 to 4) | 1,107.17 | 1,110.78 (+0.3%) | 45.0 → 44.3 | 5.8 → 4.2 | 15.0 → 12.2 | 0.9, 1.2 → 2.8, 3.4 |
| the same, this then main's (changes 1 to 4) | **1,122.38** | 1,034.59 (+8.5%) | 48.1 → 44.1 | 7.1 → 4.3 | 14.9 → 12.2 | 2.4, 2.7 → 2.8, 3.1 |
| UD-Q4_K_M, session-shaped, this then main's (changes 1 to 3) | **1,330.90** | 1,271.11 (+4.7%) | 39.2 → 37.1 | 3.2 → 2.0 | 12.9 → 11.7 | 1.1, 1.3 → 1.2, 1.5 |
| the same, main's then this (the final build) | 1,266.50 | **1,328.56** (+4.9%) | 39.3 → 37.2 | 3.3 → 1.9 | 12.9 → 11.7 | 1.1, 1.4 → 1.2, 1.5 |
| UD-Q5_K_M, this repository's text, this then main's (the final build) | 1,388.43 | 1,373.40 (+1.1%) | 36.1 → 35.5 | 1.0 → 0.8 | 9.3 → 11.5 | 0.4, 1.1 → 0.3, 0.6 |
| UD-IQ4_XS, session-shaped, the final build alone (main's path at 5,794 experts in VRAM) | 1,342.70 | | 37.3 | 1.6 | 11.2 | 1.5, 2.2 |

The columns after the second give main's behaviour → this build's, whichever ran first; the drive's waits are the
first and second pieces'. The builds of the lines: "changes 1 to 3" laid the scratch out from RAM at any count of
experts in VRAM, which for these two files (4,171 and 4,776 of 10,240) is what the final rule of a half does; "changes
1 to 4" added the early freeing; the final build is this record's last commit. Main's behaviour is each build's own with
its switches. UD-Q5_K_M's four reads: main's behaviour 1,068.3 tok/s on their mean, this build 1,124.1
(+5.2%). In every one of them this build's pairs are 0.7 to 4.0 ms a layer shorter, the GPU waits 1.6 to 2.8 ms a layer
less for the CPU, and the CPU computes 2.7 to 3.1 ms a piece-layer less, but waits for the drive 0.4 to 2.2 ms more: with
less of its own to compute beside them, more of the drive's reads (1.9% of the read's picks, the same experts read
ahead in both: 40,437 to 40,486) arrive after the CPU asks for them (29,801 reads waited for in the first job's run of
this build, 24,603 in main's behaviour's), which is the next limit of this file's read on this text.

How the build came, each one run of the session-shaped read on UD-Q5_K_M before the merge with `bfe0dd5`, in rig jobs of
their own (main `6c309e3`'s executable read it at 1,037.26 tok/s in the first of them):

| build | tok/s |
|---|---|
| the Q6_K lay-out alone (the balance at UD-IQ4_XS's prices, the third kept: the scratch packed by the CPU) | 1,095.40 |
| the same, the third set aside | 1,107.11 |
| the third set aside, the prices fitted (0.022 ms an expert, 0.0106 a pair), the GPU's pair at 1.13 us | 1,198.22 |
| the same, the GPU's pair at its measured 0.74 us | 1,180.24 |
| the third set aside, the prices by bytes | 1,092.49 (its drive's waits those of a first run in a job, 2.7 and 3.2 ms) |

And that build (changes 1 to 3) against main `6c309e3`'s executable, one rig job a line: UD-Q5_K_M session-shaped
1,064.84 → 1,176.26 (main first) and 1,032.03 ← 1,103.55 (this first); this repository's text 1,371.34 → 1,368.08;
UD-Q4_K_M session-shaped 1,136.26 → 1,261.31; UD-IQ4_XS session-shaped 1,369.59 ← 1,358.75, this repository's text
1,415.68 ← 1,417.19. Main `bfe0dd5`'s cheaper call of the CPU's experts made main's own reads of the session-shaped text
faster (UD-Q5_K_M 1,040.47 and 1,091.14, UD-Q4_K_M 1,271.11), and so the gain smaller.

How long a read waits for the drive moves from run to run by up to 2 ms a piece-layer, more than the changes do; the
GPU's wait and the CPU's computing above repeat better than the tok/s.

### The bits

A long piece's last bits follow its split between the GPU and the CPU, and these changes move that split on UD-Q5_K_M and
the other files with Q6_K; UD-IQ4_XS's split is as before, since its prices are. Changes 3 and 4 move no bit: whether the
GPU lays an expert out from RAM or the CPU packs it, the scratch holds the same bytes, and which slot an expert takes is
as it was. The 46-token gates run no long piece and print their hashes as before:

| gate (`verify ... --vram-gb 9 --still`, a token at a time and `--batch 46`), the final build | the load | picks, KL | hash |
|---|---|---|---|
| UD-Q5_K_M, `$MU5 $C4/warm-wiki-300.bin $CQ/q5km/model-check-prose.bin` | 3,909 experts in VRAM | all 1,840, -2.2e-10 | `bca5f6ec7b18dfa3` both |
| UD-IQ4_XS, `$MUX ... $CQ/iq4xs/...` | 5,281 | all 1,840, -1.0e-9 | `ccedd55e2892fec9` both |
| UD-Q4_K_M, `$MU4 ... $CQ/q4km/...` | 3,909 | all 1,840, -6.7e-10 | `60a33d67c58763ac` both |

These loads take 20 GB of RAM (room for 8,642 of UD-Q5_K_M's experts), so `Direct` is made for UD-Q5_K_M there now, as
it was not before; a piece of 46 positions has no scratch and takes no RAM, and the hashes are those of record. The
same six printed the same on the build of changes 1 to 3 before the merge with `bfe0dd5`. `cargo test`: 224 passed, 0
failed, on that build, on it merged and on the final build.

A long read's distance from main's (`CONTRIBUTING.md`, "A mode that changes the output"): the chat prompt of 10,000
tokens in pieces of 1,024 at a context of 262,144 and the app's flags as above, 250 tokens written (`--tokens 250`), on
UD-Q5_K_M; main `6c309e3`'s executable keeps its reply (`--save`), and runs follow it (`--follow`: the share of its most
likely token and the mean KL over the 249 tokens after the first), all three in one rig job:

| following main's kept run | the same most likely token | KL |
|---|---|---|
| this build with changes 1 to 3, before the merge | 99.2% (247 of 249) | 2.45e-3 |
| main with `KEYHOLE_PAIRS=0`, a control that changes only the order of the experts' sums | 98.4% (245) | 5.62e-3 |

The control's load held 4,172 experts in VRAM for the others' 4,171, which moves bits as any two hot sets do. One sample
each; the merged build was not followed.

### Not done, not checked

- A served session on this build, and the app; reads of other lengths and depths but the 100,000-token profile above
  (on main only).
- The GPU's price of a pair (1.13 us) where UD-Q5_K_M's experts by expert take 0.74 to 0.78: one run at 0.74 read no
  faster (above), and on UD-IQ4_XS a lower price lost (negative-results). BALANCE_BESIDE and BALANCE_LAID were not fitted
  to this file; the CPU's prices were fitted before main's cheaper call of the CPU's experts, not after it.
- UD-Q5_K_XL and UD-Q6_K_XL were not read; their Q6_K lay-out is the unit test's.
- The driver's limit of 10.7 GB: a third of UD-Q5_K_M's 16.3 GB store is still packed when the scratch takes it.
- The record's command at `--ram-gb 16` waits for the drive and gets no `Direct`; nothing was done for it.
- A load with little spare VRAM: the copy engine's rooms take 2 × 56 experts of VRAM (258 MB for UD-Q5_K_M) when the
  RAM is first taken, now below half the experts in VRAM where before only below a third.
- UD-IQ4_XS past some 82,000 positions of a context of 262,144, where its old keys leave VRAM 5,080 experts or so,
  under half: a read there with the scratch from RAM was not measured, so UD-IQ4_XS and the IQ4_NL experts keep the
  rule of a third (`few_in_vram`), and the half holds only for the larger K-quant experts it was measured on.
- The second piece's moves into VRAM, packed by the CPU before its experts (4.9 ms of a pair's layer on the
  session-shaped text), are the next part of the CPU's side.

## A long piece's moves packed on the copy engine's thread (2026-12-13)

The section before left UD-Q5_K_M's session-shaped read waiting for the CPU, and named the next part of the CPU's side:
the moves into VRAM that a piece makes before its layer's experts, packed by the main thread. Since 2026-12-12 a long
piece's moves go by the copy engine (["A long piece's moves by the copy engine"](#a-long-pieces-moves-by-the-copy-engine-2026-12-12)):
the main thread packs each into RAM of the engine's own over the pool's threads, and a thread has the engine copy them
into their slots once the queue's mark says no kernel before still reads those slots.

**Counted first.** `KEYHOLE_TIMES` now prints, on the line of the moves by the copy engine, the main thread's time packing
them and waiting for their experts' reads from the drive. The session-shaped 50,000 tokens on UD-Q5_K_M as the section
before reads them (`--ram-gb 20`, a context of 262,144), main `d11da7b`'s behaviour: 3,371 chunks of 9.2 moves, the
main thread packing them for 3,007.4 to 3,020.9 ms of a read of 44.6 to 45.4 s and waiting 2,160.9 to 2,291.9 ms for
their reads: 3.0 and 2.2 ms of each of the read's 1,000 pair-layers, on the side the pairs wait for.

**Weighed and not built.** The GPU could lay the moves out itself from the store's RAM, as it does the scratch's
experts now that the lay-out kernel takes Q6_K (`direct.rs`, `KSPLIT`), in either of two ways. The kernel reading RAM
over the card's link in wgpu's queue costs the queue about what the copy of packed memory did (2026-12-07,
`results/qwen4-35b.md`, "The scratch's experts from RAM without the CPU's packing"), some 0.1 ms an expert of 2.3 MB:
about 3 ms of a pair's layer for some 31 moves, which a pair that waits for the GPU (this repository's text, UD-IQ4_XS)
would add to its read. The copy engine copying the experts as the file has them into a room of VRAM, a kernel laying
them out from there, costs the queue little but takes rooms of VRAM (two of 32 experts, 147 MB for UD-Q5_K_M) beside
the scratch's. Either way the moved expert's slot in RAM must stay until the GPU has read it, where the store gives it
back at once and fills it first. The engine's thread needs none of that: it already waits for the queue's mark before
each chunk, and packing on it costs no VRAM and no GPU time.

**Built** (`moves.rs`, `Pieces`, `pack_on_thread`; on by default, `KEYHOLE_MOVES_PACKER=0` packs on the main thread
as before). Where the experts are K-quants, the main thread gives `Pieces`' thread each chunk's experts (where each of
their matrices is in the store's RAM, its packing and its place in the engine's RAM), and the thread packs them with
`kquant_kernels::pack_expert`, as `pack_to` does, before it waits for the queue's mark and has the engine copy them.
The main thread still reads the moved experts from the drive and keeps the tables as before. A moved expert stays in
RAM, pinned, until the thread has packed it: it leaves at the start of the second layer's experts after its move
(`pieces_gives`), or when the moves are all copied (`pieces_done`), points that follow from the calls alone, so that
RAM holds the same experts whatever the thread's speed; one that left VRAM again meanwhile stays in RAM. The thread
packed the read's moves in 7,765.3 ms on its one core, for the pool's 3,007.4; the main thread waited for it 0.0 ms,
and 44.2 ms for room in the engine's RAM.

**The read**, the build with `KEYHOLE_MOVES_PACKER=0` against its default, one rig job a line, the two runs in its
order; tok/s, and the means of the pairs from the fifth on (ms):

| 50,000 tokens | first | second | a pair's layer | the GPU's wait | waiting for the drive, a piece |
|---|---|---|---|---|---|
| UD-Q5_K_M, session-shaped, as before then this | 1,101.10 | **1,154.48** (+4.8%) | 44.7 → 42.7 | 4.5 → 4.0 | 3.1, 3.5 → 2.9, 2.5 |
| the same, this then as before | **1,162.71** | 1,108.48 (+4.9%) | 44.8 → 42.3 | 4.4 → 3.7 | 3.0, 3.4 → 2.8, 2.4 |
| UD-Q4_K_M, session-shaped, as before then this | 1,238.12 | **1,303.15** (+5.3%) | 40.4 → 38.4 | 3.2 → 2.5 | 2.5, 3.1 → 1.9, 2.2 |
| UD-IQ4_XS, session-shaped (`--ram-gb 16`), this then as before | **1,344.39** | 1,285.52 (+4.6%) | 38.8 → 36.9 | 2.1 → 1.6 | 2.1, 3.2 → 1.3, 1.7 |
| the same, as before then this | 1,297.73 | **1,346.54** (+3.8%) | 38.7 → 37.2 | 2.3 → 1.7 | 2.2, 3.0 → 1.4, 1.9 |
| UD-Q5_K_M, this repository's text, this then as before | **1,355.72** | 1,300.69 (+4.2%) | 38.0 → 36.0 | 1.8 → 1.0 | 1.6, 2.1 → 0.8, 1.2 |

The columns after the second give the read as before → with the thread packing. Every pair of runs is faster with it,
by 3.8 to 5.3%, on every file and both texts, the GPU's wait for the CPU shorter and the pair's layer 1.5 to 2.5 ms
shorter. The CPU also waits less for the drive in every pair, 0.2 to 1.5 ms a piece-layer: a moved expert now stays
in RAM for some two layers, where before its slot was the first the next read filled, and an expert moved into VRAM by
one piece and out again by the other no longer has to be read back. Which of the two gives how much of the gain was not
taken apart. UD-Q5_K_M's read of this repository's text, as before, read at 1,300.69 here where the same code read at
1,371.34 to 1,388.43 in other jobs of the section before: its drive waited longer in that run.

**The bits.** The slots hold the bytes `pack_to` wrote, and the tables change at the same points, so where RAM's content
does not reach the output the bits are those of record: UD-Q5_K_M's gate with every piece trading (`verify ... --vram-gb
9 --batch 46 --trades 0`) printed `ecc2dbba54576305` with the thread packing and without,
as of record, and UD-IQ4_XS's `4f2f1d4867e48014` both ways; the 46-token gates of record, below. A long piece's last
bits follow what RAM holds, which the experts kept pinned change: the chat prompt of 10,000 tokens and 250 tokens written,
UD-Q5_K_M as above with the hot set pinned (`--vram-gb 9.5`: 4,126 experts in VRAM; unpinned, loads held 4,166 or
4,167 and so other bits), `KEYHOLE_MOVES_PACKER=0` kept its reply (`--save`), and runs followed it (`--follow`):

| following the kept run without the thread's packing | the same most likely token | KL |
|---|---|---|
| with it | 98.8% (246 of 249) | 1.05e-2 |
| without it and with `KEYHOLE_PAIRS=0`, a control that changes only the experts' sums' order | 98.8% (246) | 1.08e-2 |
| without it, as the kept run | 100% | 0 |

Two runs with the thread's packing kept the same 236.9 MB, and two without it the same, at that hot set. One sample
each.

The 46-token gates of record on this build (`verify ... --vram-gb 9 --still`, a token at a time and `--batch 46`): UD-Q5_K_M
`bca5f6ec7b18dfa3`, UD-IQ4_XS `ccedd55e2892fec9`, UD-Q4_K_M `60a33d67c58763ac`, all 1,840 picks each, at 3,909, 5,281 and
3,909 experts in VRAM; `cargo test`: 224 passed, 0 failed.

**Not done, not checked:**
- Flash-Next, the 4-bit-experts file and the 8-bit file: their IQ4_NL and Q8_0 experts are packed on the main thread as
  before (`pack_on_thread` takes K-quants only), and so the gates of those files are untouched.
- The main thread's waits for the moved experts' reads from the drive (2.2 ms a pair's layer) stay; the thread cannot
  ask the store for them.
- The two GPU lay-outs above, a served session, reads of other lengths and the app.

**Only a long piece's** (added before the 0.1.11 release). The thread packed the moves of every piece that trades, and
on a piece of 300 positions of UD-Q6_K_XL the GPU then waited for it: the first 1,200 tokens of the wiki text read in
pieces of 300 (the command of [vs-llamacpp.md](vs-llamacpp.md), "Keyhole 0.1.8") went at 669.45 and 671.64 tok/s with
it for 779.85 and 778.08 with the engine before it, the same in both orders, the drive at the same 6 GB/s, the GPU's
time a token 1.8 ms for 1.2; with `KEYHOLE_MOVES_PACKER=0` 778.21, with the other read changes off and the thread on
672.21. A piece shorter than the long pieces (`self.long`) packs its moves on the main thread again (`Pieces::long`):
779.82 and 775.13 tok/s for the engine before's 779.46; UD-IQ4_XS's pieces of 300 802.09 and 802.74 for 784.95 and
803.50. Pieces of 150 never changed (806 to 812 on UD-Q6_K_XL).

## A session's reads after its replies (2026-12-14)

Every read measured in this record so far was a prompt read into a fresh context. A session's reads are not that:
each comes after a reply, deep in a context, and most are short. This section measures them as a session has them,
finds what they cost that a fresh read does not, and changes four rules and one copy.

**In short:**
- **A benchmark with the replies in it.** `engine run` with `KEYHOLE_READS=@KINDS` replays a session: each run of
  tokens the model read is a read of its own, timed, and with `KEYHOLE_READS_WRITE=1` each reply is written token by
  token as the session wrote it, the head's drafts kept where they are its tokens. `lab/readcycle.py` makes a cycle from
  a session's tokens: after a prefix of 40,000, 24 times 300 tokens written and then a read of 2,048, 3,000, 700, 330,
  96 or 43 tokens in turn. Without the replies the same session's reads misled: a change that took 7.9% off them
  there took nothing off them with the replies written.
- **Once a session has written, a read's trades undid the reply's.** A piece ranked the experts written tokens
  used by how often (`standing`), so the first piece of a read after a reply put back the experts written most
  often over the ones the reply's own moves had just brought in: 800 to 1,900 experts moved for one read, each
  packed, copied, and its leaver read from the drive again, and the pieces after it moved nothing. A read of
  330 tokens took 750 to 890 ms so, where one of 249 tokens, which trades nothing, took 412.
- **Five changes**, each with a switch that gives the behaviour before. Where RAM holds every expert VRAM lacks: a
  piece of fewer than 1,024 positions trades nothing (`--trades 256`); the experts written tokens used keep their
  places in a piece's trades (`KEYHOLE_WRITTEN=rank`); and a piece that trades by its picks moves an expert for a
  lead of a 64th of its positions, 16 picks for a piece of 1,024, not 2 (`KEYHOLE_PICKS_LEAD=2`). On every file: a long piece that trades goes alone, not as its
  halves (`KEYHOLE_TRADING_HALVES=1`); and a long piece's scratch experts in RAM the GPU does not reach go through
  the copy engine as the file has them, the same bytes in the scratch (`KEYHOLE_SCRATCH_RAW=0`).
- **The cycle, in one sitting on the final build** (UD-Q5_K_M as the app starts it at a context of 262,144; this
  build, the behaviour before by the switches twice, this build): the 24 reads in 21.59 and 22.97 s for 23.75 and
  24.88, **8.4% less** on the means; by size, reads of 700 tokens 19.0% less, of 330 21.3% less, of 3,000 (a pair and
  a piece of 952) 7.9% less, of 2,048 (one pair) 0.6% less, of 96 and 43 as before; the 7,200 tokens written in
  48.27 and 48.64 s for 48.15 and 48.64. UD-IQ4_XS, the behaviour before then this build: 20.75 s for 22.11 (6.1%
  less), the reads of 700 tokens 28.3% less, of 2,048 8.0% more in that order and 1.5% less in the other.
- **A fresh read of 50,000 tokens** (the session-shaped text, nothing written before it), UD-Q5_K_M, two rig jobs,
  one in each order: 1,280.63 and 1,258.20 tok/s for 1,202.53 and 1,144.24, 8.2% more on the means, with 23,900
  moves for 40,800.
- **In real sessions** in the app's chat, against the last one on the same file before these rules: on UD-IQ4_XS (80
  requests, to a prompt of 120,620 tokens) reads of 256 to 1,023 tokens 23 to 48% faster by their size, of 4,096 and
  more 6%, a whole pair and the reads under 256 tokens as before, and the reads of the session before take 6.4% less
  at these speeds, some 0.9% of a session; on UD-Q5_K_M (134 requests, after the mending below) 7.8% less, reads of
  1,024 to 4,095 tokens 9 to 12% faster too.
- **The bits.** The 46-token gates print their hashes; the copy engine's raw path gives the reply the packed path
  gives, to the bit (249 of 249 tokens, KL 0.00e0); all five together are as far from the behaviour before as a
  control that changes only the order of the experts' sums (98.0% and KL 2.07e-3 for 97.6% and 3.11e-3).

### What a session reads

A real session in the app's chat (UD-Q5_K_M, exact, a context of 262,144; 94 requests, its
log's request lines; no token of it was read twice, every request kept what the one before left):

| tokens a read | requests | tokens | seconds | tok/s |
|---|---|---|---|---|
| under 32 | 8 | 157 | 0.69 | 228 |
| 32 to 63 | 33 | 1,424 | 4.26 | 334 |
| 64 to 127 | 15 | 1,228 | 2.78 | 442 |
| 128 to 255 | 7 | 1,284 | 2.35 | 546 |
| 256 to 511 | 5 | 1,769 | 3.70 | 478 |
| 512 to 1,023 | 3 | 2,543 | 3.54 | 718 |
| 1,024 to 2,047 | 10 | 12,441 | 12.20 | 1,020 |
| 2,048 to 4,095 | 10 | 23,440 | 22.89 | 1,024 |
| 4,096 and more | 3 | 25,482 | 21.23 | 1,200 |
| all | 94 | 69,768 | 73.6 | 947 |

It wrote 68,797 tokens in 428.4 s: reading was 14.7% of the two. Three quarters of the reading is in reads of 1,024
tokens or more, mostly one or two pairs of pieces and a shorter last piece, each right after a reply.

### The benchmark

`KEYHOLE_READS` in `engine run` (`qwen4/commands.rs`, `generate`), three forms:

- `KEYHOLE_READS=N,N,...`: the prompt's last tokens as reads of their own after the rest, each timed.
- `KEYHOLE_READS=@KINDS.bin`, a byte a token as `lab/qhot_sessions.py tokens` writes it (0 a token the model read, 1
  of its thinking, 2 of its answer, 3 of a call): each run of tokens it read is a read of its own, timed
  (`read of N tokens after P: MS ms`), and each reply is read as a prompt of its own (`text of ...`).
- With `KEYHOLE_READS_WRITE=1` a reply is written instead (`written of ...`): each token run as the file has it
  (`Qwen4::write`, no draw), the head drafting with a call's floors where the pass begins in a call, a draft kept
  where it is the file's token. `KEYHOLE_READS_FROM=N`: the calls that end at position N or before are one prompt.

```
# the cycle's files, from Claude Code's own record of a session as lab/qhot_sessions.py rendered it (not shipped)
python -I lab/readcycle.py make $C/qwen-hot/cc-engine.bin OUT        # 72,068 tokens, 24 reads
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1
KEYHOLE_TIMES=1 KEYHOLE_READS=@OUT/cycle-kinds.bin KEYHOLE_READS_WRITE=1 $E run $MU5 $C4/warm-wiki-1200.bin OUT/cycle.bin \
  --tokens 2 --ctx 262144 --batch 1024 --ram-gb 20 --head $HEAD4Q --draft 8 > LOG       # UD-IQ4_XS: $MUX, --ram-gb 16
# the behaviour before: --trades 256 KEYHOLE_SCRATCH_RAW=0 KEYHOLE_TRADING_HALVES=1 KEYHOLE_WRITTEN=rank KEYHOLE_PICKS_LEAD=2
python -I lab/readcycle.py sum LOG_BEFORE LOG
# the session itself, its first 60,000 tokens read as one prompt:
KEYHOLE_READS=@$C/qwen-hot/cc-engine-kinds.bin KEYHOLE_READS_WRITE=1 KEYHOLE_READS_FROM=60000 $E run $MU5 ... $C/qwen-hot/cc-engine.bin ...
```

The replay of the session without its replies written reads its 56 reads at the real session's speeds by size (235,
322, 398, 616, 516, 747 and 1,035 tok/s for the table's first seven rows), and with them written it writes 32,709
tokens at 157 tok/s, as the real session did. But the two do not agree on a change. A lead of 16 picks for every
trade took 7.9% off the reads without the replies (26.57 s for 28.84, the drive waited for 2.2 s for 10.1) and
nothing with them (15.07 s for 15.10): between two reads a reply gives the drive the time to catch up, and with the
ranking below a session's pieces hardly trade by picks at all. Every number below is with the replies written.

**The same build runs slower right after another run.** Two runs of one build of the cycle computed the same pairs
(the same counts of VRAM pairs a piece, the CPU's experts in the same 9.4 to 11.5 ms) at 36.8 to 40.0 ms a
pair's layer in a run made right after a build and at 39.6 to 46.7 in a run made right after another run. So two
behaviours are compared in both orders, and a difference of 5% between two single runs is not one.

### What a read after a reply pays

With `KEYHOLE_TIMELINE`, which now stamps the GPU's clock around the scratch's copies, its lay-out and its experts,
the wait for the moves' copies and the CPU's sum (`batch.rs`, `gpu_mark`): the first pair of a read of 4,859 tokens
after a reply, at 63,826 positions, ms a pair's layer of 42.8.

- **The GPU is what the pair waits for.** Its clock runs 12 to 14 ms behind the CPU's submissions (a layer up to its
  picks submitted at 0.00 begins at 14.75), and the CPU waits 4.87 and 2.98 ms for the two pieces' picks. On the
  GPU: the two layers up to their picks 19.87 and their picks copied back 0.68; the first piece's VRAM experts 4.06
  for 4,895 of its 8,192 (expert, position) pairs, where the second pair's VRAM serves 5,917; its scratch's experts
  1.99 for 37.6 experts and 2,222 pairs; its scratch's experts packed by the CPU copied in the queue's line 1.06 (the
  second piece's 0.40); the CPU's sums copied in 0.45 and 0.43; 2.80 until the first piece's next layer begins.
- **The trades.** With the ranking by written uses the first piece of each read moved 7.8 experts a layer before
  its experts and 11.4 after (the read of 4,859 tokens: 792 in all), a read of 867 tokens 1,863, reads of 327 to 383
  tokens 1,364 to 1,716 each; the pieces after a read's first 0.0 to 0.5 a layer. The reply before had brought its
  own experts in by their uses lately (`tiers::Recent`, 8 a position), and the reply after did so again.
- **A piece's halves.** A piece of 256 to 1,023 positions that trades went as its two halves with both halves'
  picks waited for before the first half's experts (`Joint`), the CPU computing the layer's experts once for each
  half: 16.6 to 19 ms a layer for 330 positions with no expert moved, where 249 positions as halves that trade
  nothing (each half's experts under the other's layer) took 10.2.

### What was built

1. **A piece under 1,024 positions trades nothing where RAM holds every expert VRAM lacks** (`qwen4.rs`,
   `TRADES_HELD`, `trades_from`; Flash-Next and a file RAM does not hold keep 256). It then goes as halves that trade
   nothing, or alone if it is long. The session replayed from 60,000 with its replies written: its four reads of 329
   to 383 tokens in 2.37 s for 3.29 (530.8, 557.5, 640.7 and 636.4 ms for 749.4, 791.6, 862.0 and 890.9), its read of
   867 in 973 ms for 1,075, the 32,709 tokens written in 207.37 s for 208.04.
2. **A long piece that trades goes alone** (`batch.rs`, `trading_halves`; `pairs.rs`, `halves`), where its products
   take the matrix units. Measured before the first change, on the session's reads without its replies: those of 512
   to 1,023 tokens in 4.00 s for 4.64 on UD-Q5_K_M (13.9% less) and 3.91 for 4.82 on UD-IQ4_XS (18.8% less); those of
   256 to 511, which are not long, 3.0% more and 8.5% less, and they keep their halves. With the first change only a
   whole piece of 1,024 alone still trades.
3. **The experts written tokens used keep their places** (`batch.rs`, `written_keep`): a piece trades only the
   experts no written token has used, among themselves, by its picks. A read after a reply then moves none of the
   others, and the reply after it starts from what the one before left. On the session: its reads of 329 to 383
   tokens 11 to 16% shorter with nothing else changed, its two reads of 4,859 and 4,286 tokens 1% and 5% longer
   (inside the runs' spread), the writing as before (208.55 s for 208.04). With `KEYHOLE_WRITTEN=0`, the piece's
   picks alone, the reads took 15.12 s for 15.10 and the writing 209.81 s for 208.04: not taken.
4. **A lead of a 64th of the piece's positions** for a trade by picks (`batch.rs`, `picks_lead`): 16 picks for a
   piece of 1,024, and 2 as before for a piece of 191 or fewer, so that the gates that trade in pieces of 46 print
   their hashes. With the third change a trade by picks is a fresh context's: a first prompt, a conversation read
   again after it was compacted. Measured as a lead of 16 for every piece (`KEYHOLE_PICKS_LEAD=16`). The session's 103,003 tokens read
   with no reply written: 94.3 s for 103.9, 56,244 moves for 116,008, 2.2 s waiting for the drive for 10.1; a lead
   of 32 95.6 s, of 64 97.5 s.
5. **The scratch's experts in RAM the GPU does not reach, through the copy engine** (`batch.rs`, `scratch_plan`,
   `staged_raw`; `direct.rs`, `encode_staged`, `Hosted`). The driver gives the GPU 9.6 GB of UD-Q5_K_M's 16.3 GB of
   experts; an expert past that was packed over the threads and copied in the queue's line. Now the CPU copies its
   three matrices as RAM holds them into memory of the engine's own, a matrix a task, the copy engine takes them
   from there with the ones it takes from RAM, and the lay-out kernel lays them out from the room, as many as the
   room holds after those. The scratch holds the bytes `pack` wrote (below). On the cycle its gain is inside the
   runs' spread (whole pairs: 1,554 and 1,653 ms with it, 1,654 to 1,724 without, in runs of other builds).

### The reads

The cycle on the final build, one rig job a run, in the order run (this build, the behaviour before twice, this
build); the mean of each size's four reads, ms, and the seconds of the 24 reads and of the 24 replies:

| | this build | before | before | this build | the means |
|---|---|---|---|---|---|
| a read of 3,000 tokens | 2,473.9 | 2,708.1 | 2,800.8 | 2,602.1 | 2,538.0 for 2,754.5 (-7.9%) |
| of 2,048 | 1,587.9 | 1,571.3 | 1,691.2 | 1,656.1 | 1,622.0 for 1,631.3 (-0.6%) |
| of 700 | 688.6 | 884.4 | 921.8 | 773.7 | 731.2 for 903.1 (-19.0%) |
| of 330 | 382.4 | 506.8 | 524.9 | 429.5 | 406.0 for 515.9 (-21.3%) |
| of 96 | 167.6 | 171.7 | 178.4 | 180.2 | 173.9 for 175.1 |
| of 43 | 96.5 | 96.2 | 103.9 | 100.7 | 98.6 for 100.1 |
| a reply of 300 tokens | 2,011.0 | 2,006.4 | 2,026.6 | 2,026.8 | 2,018.9 for 2,016.5 |
| the reads, s | 21.59 | 23.75 | 24.88 | 22.97 | 22.28 for 24.32 (**-8.4%**) |
| the replies, s | 48.27 | 48.15 | 48.64 | 48.64 | 48.46 for 48.40 |

Runs of builds on the way, each a rig job, with what each had: the behaviour before 24.88, 24.74 and 25.21 s; the
first two changes and the fifth 21.75 and 22.87; with the third 21.24 and 22.83; the final build 22.03.

UD-IQ4_XS (5,803 experts in VRAM), the final build, the behaviour before and then this build: the reads 22.11 s →
20.75 (-6.1%); of 3,000 tokens 2,514.9 → 2,312.3 ms, of 2,048 1,475.9 → 1,593.6, of 700 817.3 → 585.8, of 330 447.1 →
424.0, of 96 and 43 as before; the replies 40.38 → 40.58 s. A build before the fourth change, this build first: the
reads 19.72 s for 22.46 (-12.2%), of 2,048 tokens 1,474.2 ms for 1,497.3.

The session from 60,000 positions with its replies written (25 reads of 12,506 tokens, 25 replies of 32,709), one
rig job each, not in one sitting, this build's before its fourth change: the reads 13.87 s for 15.10 (-8.2%), the 24 after the first 9.70 for 10.88
(-10.8%), the replies 206.79 s for 208.04. Its first 57,788 tokens, read as one fresh prompt, took 45.64 s for 43.59
in those two runs and waited 2.60 ms a piece's layer for the drive for 1.35: a fresh read's time moves with the drive.

A fresh read of 50,000 tokens (the session-shaped text of the sections before, `--ram-gb 20`), two rig jobs:

| | first | second |
|---|---|---|
| this build, then the behaviour before | **1,280.63** tok/s, 23,848 moves, 3.3 s waiting for the drive | 1,202.53, 40,736 moves, 4.0 s |
| the behaviour before, then this build | 1,144.24, 40,884 moves, 6.5 s | **1,258.20**, 23,916 moves, 4.0 s |

### The bits

- The 46-token gates (`verify ... --vram-gb 9 --still`, a token at a time and `--batch 46`) on the final build:
  UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS `ccedd55e2892fec9`, 46 of 46 each way; with every piece trading (`--batch
  46 --trades 0`, no `--still`) `ecc2dbba54576305` and `4f2f1d4867e48014`, as of record. `cargo test`: 231 passed,
  0 failed. Flash-Next's gates were not run: its trades, halves and scratch take none of the five.
- The chat prompt of 10,000 tokens in pieces of 1,024 and 250 tokens written, UD-Q5_K_M with the hot set pinned
  (`--vram-gb 9.5`: 4,126 experts in VRAM); the run with `KEYHOLE_SCRATCH_RAW=0` keeps its reply (`--save`) and
  runs follow it (`--follow`), in one rig job:

| following the kept run (this build, the scratch packed) | the same most likely token | KL |
|---|---|---|
| this build | 100% (249 of 249) | 0.00e0 |
| the behaviour before (`KEYHOLE_SCRATCH_RAW=0 KEYHOLE_TRADING_HALVES=1 KEYHOLE_WRITTEN=rank KEYHOLE_PICKS_LEAD=2`) | 98.0% (244) | 2.07e-3 |
| this build with `KEYHOLE_SCRATCH_RAW=0 KEYHOLE_PAIRS=0`, a control that changes only the order of the experts' sums | 97.6% (243) | 3.11e-3 |

  The rules change which experts VRAM holds while a prompt is read, which moves a long read's last bits as any two
  hot sets do; none changes a pick's arithmetic. A piece that trades nothing, or goes alone where it went as its
  halves, gives its positions the operations they had.

### In a real session

A real session in the app's chat on this build (UD-IQ4_XS, exact, a context of 262,144, the head drafting,
`KEYHOLE_HEAD_ROOM=1`; 80 requests, to a prompt of 120,620 tokens), against the last real session on the same file
before it (2026-12-13: 111 requests, to 141,058 tokens, without `KEYHOLE_HEAD_ROOM`), each read by its size
from the two logs' request lines (`python -I lab/readcycle.py session BEFORE.log AFTER.log`):

| tokens a read | before: requests | tokens | tok/s | this build: requests | tokens | tok/s |
|---|---|---|---|---|---|---|
| under 32 | 6 | 122 | 349 | 7 | 167 | 388 |
| 32 to 63 | 36 | 1,553 | 446 | 25 | 1,085 | 450 |
| 64 to 127 | 19 | 1,617 | 556 | 11 | 858 | 546 |
| 128 to 255 | 8 | 1,397 | 662 | 2 | 416 | 705 |
| 256 to 511 | 7 | 2,444 | 661 | 2 | 690 | 812 |
| 512 to 1,023 | 7 | 4,991 | 759 | 6 | 5,189 | 1,121 |
| 1,024 to 2,047 | 17 | 20,479 | 1,218 | 17 | 18,977 | 1,228 |
| 2,048 to 4,095 | 7 | 19,570 | 1,298 | 7 | 17,940 | 1,327 |
| 4,096 and more | 4 | 18,027 | 1,311 | 3 | 14,680 | 1,384 |
| all | 111 | 70,200 | 1,084 | 80 | 60,002 | 1,199 |

The two sessions were different tasks with different reads, so the speeds by size are what compares: the reads of the
session before at this build's speeds by size take 60.62 s for 64.78, **6.4% less**. Reading was 14.4% of each
session's reading and writing, so that is some 0.9% of a session. The gain is in the reads of 256 to 1,023 tokens,
at like depths: 525 tokens at a context of 86,474 at 921 tok/s for 543 at 87,512 at 679; four reads of 992 tokens
at 108,364 to 111,896 at 1,115 to 1,181 tok/s for one of 963 at 135,254 at 777. The reads of 4,096 tokens and more
went 6% faster, deeper in the context than before (13,016 to 39,412 for 7,756 to 21,810); a whole pair and the reads
under 256 tokens went as before, as the cycle said.

The replies went at 206.4 tok/s for 186.0, but that is mostly the task's: 3.709 tokens a pass for 3.443, 80.2% of the
drafts kept for 78.8%, and 17.97 ms a pass for 18.51 (2.9% less, with 5,994 experts in VRAM at the load for 5,582, 163
of them in the drafting head's buffers). The cycle wrote its replies as fast with these rules as without them.

**On UD-Q5_K_M the first build of these rules stopped for good** in the first prompt of a real session in the app:
the second read (1,844 tokens after 1,337) after the GPU had taken 2 of the 13 pieces of the store's RAM, one thread
spinning, twice. In `scratch_plan` the experts in RAM the GPU did not reach yet went through the copy engine first and
the rest were packed in rounds of the scratch's experts after them; the copy engine's memory is free only once the
call's last submission has it read, and a second packed round came back to that memory and waited for it. A run that
takes every expert picked twice or more into the scratch (`--scratch-from 2`), three reads of 1,100 tokens after
2,048 (a lone piece of 1,024 each), stopped the same way, at 100 s by the rig; with the copy engine's round after the
packed ones it reads them in 1.36, 1.20 and 1.20 s, and the chat prompt's reply through the copy engine's path is the
packed path's to the bit (249 of 249 tokens, KL 0.00e0). The replays above did not reach it, nor a run of the app's
first prompt's shape on another text (a pair's scratch takes at most the copy engine's room of experts, and there the
balance took none).

On UD-Q5_K_M with the mended build, a real session in the app's chat (the same settings, without
`KEYHOLE_HEAD_ROOM`; 134 requests, 152,215 tokens held at its end), against the session of 2026-12-13 on the build
before these rules ([What a session reads](#what-a-session-reads), with `KEYHOLE_HEAD_ROOM`, which changed nothing
measurable there; 94 requests), by `lab/readcycle.py session`:

| tokens a read | before: requests | tokens | tok/s | mended build: requests | tokens | tok/s |
|---|---|---|---|---|---|---|
| under 32 | 8 | 157 | 228 | 8 | 175 | 269 |
| 32 to 63 | 33 | 1,424 | 334 | 42 | 1,774 | 346 |
| 64 to 127 | 15 | 1,228 | 442 | 25 | 2,099 | 442 |
| 128 to 255 | 7 | 1,284 | 546 | 18 | 3,263 | 558 |
| 256 to 511 | 5 | 1,769 | 478 | 11 | 4,200 | 624 |
| 512 to 1,023 | 3 | 2,543 | 718 | 4 | 2,654 | 769 |
| 1,024 to 2,047 | 10 | 12,441 | 1,020 | 9 | 9,816 | 1,108 |
| 2,048 to 4,095 | 10 | 23,440 | 1,024 | 13 | 29,602 | 1,142 |
| 4,096 and more | 3 | 25,482 | 1,200 | 4 | 20,842 | 1,259 |
| all | 94 | 69,768 | 947 | 134 | 74,425 | 955 |

The reads of the session before at these speeds by size take 67.92 s for 73.64, **7.8% less** (against the twelve
requests of that evening's session without `KEYHOLE_HEAD_ROOM`, 8.1% less); reading was 13.6% of this session's
reading and writing, so some 1.1% of a session. Unlike the cycle, the reads of 1,024 to 4,095 tokens, one or two pairs
and a last piece, went 9 to 12% faster, deeper in the context on the means than before (90,241 positions for 82,048);
the reads of 4,096 and more 5%, shallower (16,668 for 28,254); the reads under 256 tokens as before. The replies
went at 156.9 tok/s for 160.6: 3.474 tokens a pass for 3.663 (the task's drafts, 79.1% kept for 80.4%), 22.14 ms a
pass for 22.81. The next session, with `KEYHOLE_HEAD_ROOM=1` as the session before had it (105 requests): the reads of
the session before 7.0% less at its speeds by size, and 1.8% more than the session above without the switch
([qwen4-35b.md](qwen4-35b.md), "The drafting head's keys and values as homes of experts").

### The README's reads on the mended build

The README's read rows (docs/benchmarks.md, "Qwen4-35B-A3B": its commands and `ENV`, each file as the app starts it),
release 0.1.11's own engine and the mended build back to back in one sitting, each file a rig job, the order turned
from one file to the next; one run each, but the pieces of 150 on UD-Q5_K_M three times each, alternating:

| | this build | 0.1.11, the same sitting | the README (0.1.11, 2026-12-13) |
|---|---|---|---|
| 100,000 tokens at a context of 131,072, UD-IQ4_XS | 1,448.18 tok/s | 1,440.06 | 1,443.74 |
| the same, UD-Q4_K_XL | 1,373.43 | 1,376.23 | 1,366.25 |
| the same, UD-Q5_K_M | 1,316.42 | 1,302.19 | 1,306.91 |
| the same, UD-Q6_K_XL | 1,281.63 | 1,282.15 | 1,274.74 |
| the same, the 4-bit-experts file | 1,494.23 | 1,483.55 | 1,469.04 |
| a tool's result, 1,200 tokens in pieces of 150: UD-IQ4_XS | 665.75 | 663.45 | 652.93 to 663.40 |
| UD-Q4_K_XL | 816.82 | 814.38 | 819.30 |
| UD-Q5_K_M (three runs each) | 788.86, 791.27, 790.61 | 787.44, 789.78, 792.15 | 783.51 |
| UD-Q6_K_XL | 803.87 | 799.68 | 808.28 to 810.98 |
| in pieces of 300: UD-IQ4_XS | 826.45 | 805.57 | 802.09 to 802.74 |
| UD-Q4_K_XL | 927.94 | 860.70 | 851.78 |
| UD-Q5_K_M | 897.81 | 798.80 | 778.41 |
| UD-Q6_K_XL | 920.87 | 735.23 | 775.1 |

A fresh long read is as it was, within 1.1%: nothing has been written before it, and its pieces of 1,024 trade as
before. The pieces of 150 trade nothing on either build and read as fast. The pieces of 300 trade nothing now where
RAM holds every expert VRAM lacks, as it does for each file at a context of 32,768: 2.6% faster on UD-IQ4_XS, 7.8% on
UD-Q4_K_XL, 12.4% on UD-Q5_K_M, 25.2% on UD-Q6_K_XL (one run each). The first run of the pieces of 150 on UD-Q5_K_M
in its file's job, this build's, read at 762.27 tok/s, where the six runs after read at 787 to 792.

### Not done, not checked

- The gates were not run again after the mending: pieces of 46 positions take no scratch, so they do not reach it. The other files (UD-Q4_K_M, UD-Q6_K_XL, the 4-bit-experts and 8-bit files) were not run;
  Flash-Next keeps its trades (its RAM does not hold its experts) and its halves (its products are not on the units).
- A whole pair right after a reply is no faster: its GPU's layers up to their picks and VRAM experts are 30 of its
  42 ms, and VRAM serves 55 to 60% of the first piece's picks where it serves 72% a pair later.
- The CPU's sums and the picks copied in the queue's line (0.9 and 0.7 ms a pair's layer) and the 2.8 ms until a
  piece's next layer begins were measured and not changed.
- Reads under 256 tokens (a quarter of a session's reading) are as before: 2.3 to 4.7 ms a token where a long read
  takes 0.9, their CPU reading each expert's 2.3 MB for one or two positions.
- What was tried here and did not gain is in [docs/negative-results.md](../docs/negative-results.md), "Prompts".

## A long piece's products on NVIDIA's matrix units: the same arithmetic in products of 16 x 16 x 32 (2026-12-18)

The matrix units' kernels of 2026-12-09 were written for AMD's units: int8 products of 16 × 16 × 16, in subgroups of 64
threads each holding 4 of a 16 × 16 matrix of 32-bit numbers. NVIDIA's cards list int8 products of 16 × 16 × 32 and 16 ×
8 × 32 alone (an RTX 3090's list: `results/cache/rtx3090/first-test/05-units.txt`), in subgroups of 32 holding 8, so the
engine left their units off. `kbench mma wide` had measured 305.5 T int8 multiply-adds a second on an RTX 3090 and 153.6 T
on an RTX 3070 Laptop GPU ([rtx3090.md](rtx3090.md)) with a kernel that kept one component of each product: the driver
computes only the half of a product that component is in, and with every component kept the laptop's units measure 76.1 T
(below), what 40 SMs of 1,024 int8 multiply-adds a clock give at 1.9 GHz; NVIDIA gives the 3090 284 int8 TOPS, 142 T
multiply-adds a second. This PC's RX 7900 GRE measures 47.5 T, near the 46 T of AMD's 91.96 TOPS at 2,245 MHz. Over a
block's four limb products the laptop's units compute 19 T of a product's multiply-adds, twice its 9.0 T of f32 fused
multiply-adds (`kbench card`). This section writes the same kernels for NVIDIA's units, with the same arithmetic, so that
each output has the bits AMD's units give; checks them on this PC in NVIDIA's arrangement and on an RTX 3070 Laptop GPU;
and takes them by default on NVIDIA's cards where the load's own check of them passes.

**In short:**
- **The kernels** (`engine/src/mma.rs`, `mma::Units`): a block of 32 weights is one product of 16 × 16 × 32 a limb where
  AMD's units take two of 16 × 16 × 16, the same int32 sums. They multiply int8 by int8 alone, which every list of NVIDIA's
  has (an RTX 3070 Laptop GPU's driver lists no int8 by uint8): the low limbs are taken less 128, and each row's sum of
  the block's integers Σq puts back what that takes, (2^8 128 + 128) Σq and 128 Σq, so the int32 sums are AMD's. Q6_K's scales are of 16 weights: each half of a block is a
  product of its own, over the half's 16 weights and 16 zeros (its rows of weights in workgroup memory 64 bytes apart,
  the zeros written once), which gives each half's sum as AMD's two steps of 16 give it. A component's row and column
  come from a matrix of 16 r + c loaded into the accumulators' type, as on AMD, so no layout of NVIDIA's is assumed; a
  thread holds 8 components, a workgroup has a subgroup for each place of tiles (128 to 512 threads), and each tile's
  sums go into its outputs as soon as they are made, an output's operations and their order unchanged. `mma::as_written`
  finds the units by a probe of their own (an int8 product of 16 × 16 × 32, the components a thread holds) and keeps
  them off where a driver refuses it.
- **The units' own check at the load**: where a device's units are not AMD's, one product of every kind (each packing, a
  run's positions and the experts by expert, in the shapes taken) is held against the CPU's arithmetic at every output
  before the units are taken; on any other bits they stay off and the load says why (`mma::check`). 13 ms on this card
  with NVIDIA's arrangement and 17 ms on an RTX 3070 Laptop GPU once its kernels are in the driver's cache (2.6 to 3.7 s
  on the laptop the first time).
- **AMD's kernels did not move**: the words of 4,205 kernels of every kind, packing, shape and size AMD's units take, and
  of the engine's markers, hash as the code before wrote them (the test `mma::tests::amd_words_as_before`), and the six
  files' 46-token gates print their hashes.
- **The same bits as the CPU's**: `kbench mma exact` holds every output of every kind of the units' kernel against the
  arithmetic done on the CPU (`engine/src/mma/check.rs`): on this card 192 of 192 kernels, AMD's and NVIDIA's
  arrangement of them (`mma::WIDE_ON_AMD`: two products of 16 × 16 × 16 for each of 16 × 16 × 32), every output the CPU's
  to the bit, in GLSL's memory model and in Vulkan's; on the RTX 3070 Laptop GPU 102 of 102. NVIDIA's arrangement in the
  engine gives the 46-token gates' hashes of AMD's.
- **On an RTX 3070 Laptop GPU** (below): a text of 8,192 tokens read at 549.53 and 550.67 tok/s with the units, for 391.90
  without them; 4,096 tokens read four times with the units, every layer's hashes the same where VRAM's experts are
  pinned. The reads without the units lost time to slow layers, all four of them; none of the eight with the units did.
- **NVIDIA's defaults** (`mma::WIDE_BY_DEFAULT`): the units taken wherever the load's check passes (`KEYHOLE_MMA=0`:
  never), a run's products from 512 positions on in workgroups of 64 rows by 64 positions, and the experts by expert,
  UD-IQ4_XS's too, in pieces from 1,024 on in 128 by 32; Flash-Next's words keep them off, as on AMD's cards.
- **Switches**: `KEYHOLE_MMA_SHAPE` and `KEYHOLE_MMA_MANY` (rows and positions a workgroup, tiles a subgroup along each:
  `128,64,2,2`) for the dense products and the experts by expert, on any card; `KEYHOLE_MMA=all` puts UD-IQ4_XS's experts
  by expert on the units too (NVIDIA's units do so unless `KEYHOLE_MMA=dense`, `mma::WIDE_OVER_ROWS`);
  `KEYHOLE_MMA_MODEL=vulkan` writes NVIDIA's kernels in Vulkan's memory model; `KEYHOLE_MMA_UNITS=wide` takes NVIDIA's
  arrangement on AMD's units, to check it; `KEYHOLE_MMA_MANY_FROM=N` puts the experts by expert on the units in pieces of N
  positions or more (1,024 on NVIDIA's units, `KEYHOLE_MMA_FROM`'s 512 on AMD's).

### The words of AMD's kernels

`cargo test --release --offline --manifest-path engine/Cargo.toml --lib mma::tests`: the test hashes the words of the probe,
`limbs` (12), `rate` (4), `rate_int8` (3), `q8` (81) and of `product` for every packing, a run's positions (two ways of
placing the outputs) and the experts by expert (two places in the expert), with and without the limbs made ahead, in nine
shapes and nine sizes (3,888), and of 216 markers the engine's load makes (`from_marker`): 4,205 kernels in 30 groups,
each group's hash that of the code at 9720e35e. So the engine runs the same kernels on this card, and no AMD speed run was
needed. `cargo test`: every line 0 failed, the library's 271 passed and 1 ignored with the two new tests. The gates as of record (`verify ... --vram-gb 9
--still`): UD-IQ4_XS `ccedd55e2892fec9`, UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_XL
`381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d`, all 1,840 picks each.

### Every kind against the CPU

`kbench mma exact` makes random weights of each packing with sane scales, packed as the engine packs them, and inputs
spread as a layer's (a scale of 2^-6 to 2^6 a position, one number in 64 thirty times larger, one block in 16 all zero);
then for each packing a run of 150 positions over 1,040 rows of 2,048 (the last tiles of rows and of positions cut), in five
shapes and into a wider row, the limbs made ahead where the shape allows it, and three experts of 37, 70 and 5 pairs by
expert over 512 rows of 2,048 and 2,048 rows of 512 in three shapes; every output against the CPU's. On the RX 7900 GRE
(two runs, `KEYHOLE_MMA_MODEL` unset and `vulkan`): `192 of 192 kernels gave every output the CPU's`, AMD's arrangement
and NVIDIA's on AMD's units, with workgroups of 128, 256 and 512 threads. The CPU's arithmetic is that of the section of
2026-12-09: so a card whose units agree with it agrees with this one.

The 46-token gates with every product on the units (`KEYHOLE_MMA_FROM=9`, `--batch 46 --long 1`, `--vram-gb 9 --still`),
AMD's arrangement against NVIDIA's on AMD's units (`KEYHOLE_MMA_UNITS=wide`, also with `KEYHOLE_MMA_SHAPE=128,64,2,2
KEYHOLE_MMA_MANY=64,32,2,2` and with `KEYHOLE_MMA_MODEL=vulkan`): UD-IQ4_XS `4bfc8bdcc1a1ae7e` (of record; its experts by
expert on the row kernel), with them on the units too (`KEYHOLE_MMA=all`) `86977eee325d3eba` in each arrangement and
shape; UD-Q4_K_M `70767f1bb25a9f1b` and UD-Q5_K_M `354251452ab99502` (of record) in both; all 1,840 picks and the KL of
record each time.

### The units' own check at the load

`mma::as_written` (in `Gpu::new`) takes units other than AMD's only once `mma::check::run` has passed: twelve products, each
packing a run's positions in the dense shape and the experts by expert (two experts, a column and part of one, and five
pairs) in the experts' shape, over two tiles of rows of 256 inputs the last cut short, random weights with sane scales and
one f16 scale below its normal range, inputs spread as a layer's; every output against the CPU's, the kernels compiled
several at a time and run in one submission. On the RX 7900 GRE with NVIDIA's arrangement (`KEYHOLE_MMA_UNITS=wide`, `kbench
mma probe`): `12 kinds of product, every output the CPU's`, 13, 13 and 14 ms in three runs, 131 ms with shapes whose kernels
the driver had not compiled before, the same in Vulkan's memory model; on AMD's own arrangement (`KEYHOLE_MMA_CHECK=1`) 142
ms the first time. With one input changed after the CPU's product was made (`KEYHOLE_MMA_CHECK=corrupt`): `Q8, a run's
positions, in 64,64,2,2 gave 80 of 5520 outputs other than the CPU's ...: they stay off`, and `kbench mma probe` says the
units are not enabled. AMD's units are not checked unless asked (their kernels' words are as before and checked here).
The f16 scale below its normal range passes on this card: its units take such a scale as the CPU does.

### What an RTX 3070 Laptop GPU's driver lists, and int8 by int8 alone

The test's first run on an RTX 3070 Laptop GPU (driver 616.92, 2026-12-18) stopped at its probe: that driver lists int8
products of 16 × 16 × 32 and 16 × 8 × 32 only as int8 by int8 into int32 and uint8 by uint8 into uint32, where an RTX
3090's lists int8 by uint8 too (`results/cache/rtx3090/first-test/05-units.txt`), and the kernels then multiplied each
low limb, a byte of 0 to 255, as uint8. So the units were not offered, and the probe said only that they were not
enabled. Now NVIDIA's arrangement takes every limb as a signed byte, l0, l1 and l2 less 128 (their top bit turned), and
each row adds back per block what that takes from its two int32 sums: 2^8 s1 + s0 lacks (2^8 128 + 128) Σq = 32,896 Σq and
2^8 s3 + s2 lacks 128 Σq, Σq the row's integers' sum over the block (each half's, for Q6_K), made while its weights are
staged (a subgroup's threads of the row's words summed in a cluster). The sums are AMD's to the bit before they are
made f32. One arrangement serves every NVIDIA list. When the units are not taken the probe and the load say why (`mma::refused`).

On the RX 7900 GRE with NVIDIA's arrangement forced (`mma::WIDE_ON_AMD`, AMD's units offer int8 by int8 too): `kbench mma
exact` 192 of 192 kernels every output the CPU's (AMD's own arrangement and this one), in GLSL's and Vulkan's memory model;
with `KEYHOLE_MMA_UNITS=wide` the engine's 46-token gates with every product on the units print AMD's hashes (UD-IQ4_XS
`86977eee325d3eba` with its experts on the units, UD-Q4_K_M `70767f1bb25a9f1b`, UD-Q5_K_M `354251452ab99502` in Vulkan's
model), and the test's own gates (`34286109e22fc77f`, `9f24dfccda66138d`, `fb625e3b9c85290b`) with every line of their
traces. AMD's own kernels' words are as before.

The same run measured the units' int8 rate (`kbench mma wide`, the clock at 1,890 MHz): 151.1 T multiply-adds a second
with chains of a B each and 153.4 T with chains alike, both a component of each kept. So the chains were not computed as
one, and both are still twice the 77 T that 40 SMs of 1,024 int8 multiply-adds a clock give at 1,890 MHz. A thread kept one
component of each chain's 16 × 16 sum, and a driver that computes such a product as two of 16 × 8 may leave out the half
nobody reads; `kbench mma wide` now also measures chains of a B each with every component kept, and A and B loaded anew each
round from places that vary with it (`mma::rate_int8_whole`), all four side by side. On the RX 7900 GRE: 47.8, 48.4, 48.7
and 45.8 T. Which of NVIDIA's holds is the test's to show. Its memory's watch (`kbench watch`) had stopped at its start on
that PC, a counter of Windows' missing there; it now reads the counters the PC has, as the engine's watch does.

### The RTX 3070 Laptop GPU's second run: exact, and a long read 40% faster

The test's second run on the RTX 3070 Laptop GPU (2026-12-18, `results/cache/rtx3070-laptop/int8-2`, every step ended):

- **The units taken and exact.** The probe found subgroups of 32 holding 8 components (thread t's first (16 r + c):
  0, 1, 8, 9, 128, 129, 136, 137), the load's own check passed its 12 kinds and refused the units with one input changed,
  and `kbench mma exact` gave 102 of 102 kernels every output the CPU's.
- **The rate.** `kbench mma wide`: 153.5 T with eight chains alike and 152.4 T with a B each, a component of each kept;
  76.1 T with a B each and every component kept, and 76.1 T with A and B loaded anew each round. So with one component
  kept the driver computes half of each product, and the units' rate is 76 T, what 40 SMs of 1,024 int8 multiply-adds a
  clock give at 1.9 GHz.
- **The 46-token gates** (`--vram-gb 3 --ram-gb 6 --still --batch 46 --long 1`): all 1,840 picks the reference's and a KL of
  -1.0e-9 in all three, h′ within 1.4e-6, 1.8e-6 and 1.9e-6 of the lab's 32-bit reference (this PC: 2.5e-6, 2.1e-6, 2.2e-6).
  The hashes are not this PC's (without the units `0837812795a3ad78` for `34286109e22fc77f`): the traces part from the first
  layer on, the experts in the same places, in every run, the units' or not. So NVIDIA's other kernels already round
  otherwise (an `exp` or a root is the driver's own); the units' kernels gave the CPU's bits in every kind (`exact`).
- **A text of 8,192 tokens read at once** (the app's settings, the card's own read shapes, A B B A): 391.90 tok/s without
  the units, 549.53 and 550.67 with them, 171.05 without them again. A layer up to its picks on the GPU's clock 61.4, 42.2,
  42.3 and 87.4 ms; the experts by expert 1.51, 1.12, 1.12 and 6.68 us a pair. The last run lost seconds in bursts: some
  layers took 0.26 to 1.22 s where they take 0.05 (up to their picks) and 0.25 to 0.50 s where they take 0.015 (the experts),
  the card 100% busy at 1,650 to 1,860 MHz meanwhile, as the RTX 3090 did (results/rtx3090.md, "Not explained"). The first
  run without the units had a shorter burst (layers at 0.24 to 0.27 s, its last at 0.86); the runs with them had none. The
  card held 7.00 to 7.02 GB through the runs without the units and 6.72 to 6.79 with them (Windows' counters; its budget
  7.60). Not settled; the card near full, Windows moving some of its memory to RAM, would fit.
- **The products alone** (`kbench mma read`, the units in 64 × 64, 2 × 2 and 128 × 32, 2 × 2), us a position of a layer's
  fixed products by piece of 150, 512, 1,024 and 2,048: the read's kernels 24.4, 22.9, 22.5 and 22.3, the units 32.6, 19.2,
  17.1 and 17.0; the experts by expert, us a pair: 2.61, 1.71, 1.55 and 1.45 against 6.50, 1.93, 1.36 and 1.18. So the
  units' products run at 2.3 to 3.5 T of their multiply-adds, where the units' 76 T give 19 over a block's four limb
  products (below, "Where the units' time goes on NVIDIA's card"): below 512 positions they lose, and the experts by expert
  gain only from 1,024 on (`mma::many_from`: 1,024 on `WIDE` units, `from` on AMD's).
- **The load's check** took 2.6 to 3.7 s where its kernels were new to the driver for that program (the first probe, the
  Vulkan model's, new shapes in kbench, the engine's first load with them), and 15 to 18 ms on every load after: the driver
  keeps them. The engine's first load with new shapes took 24.4 s for 12.5 without the units, its own units' kernels made
  then as well.

### Every read the same numbers, where the same experts are in VRAM

With the units, the two reads of the 8,192 tokens wrote the same first 24 of their 32 tokens, where the two without them
wrote the same 32. Their loads held 1,515 and 1,516 experts in VRAM, the two without the units 1,517 and 1,517: an expert
the CPU computes in one run and the GPU in another changes the last bits (`qwen4.rs`, "an expert the CPU computes in one run
and the GPU in another shows in the last bits"; the gates pin VRAM's experts for this). A load whose experts are not pinned
by `--vram-gb` holds what its VRAM has room for, which varies by an expert or two. On this card with NVIDIA's arrangement
forced (`KEYHOLE_MMA_UNITS=wide`, the 8,192 tokens, 8 written, `KEYHOLE_TRACE` for every layer's hashes): not pinned, three
loads held 6,459, 6,496 and 6,499 experts, and their traces part at layer 5, in the CPU's sum and the experts' places first;
pinned (`--vram-gb 9`), three loads with the units, every line of their 490 the same, as two without them, with the experts
moving (`--vram-gb 9`) and kept still (`--still`) alike. So the reads with the units are deterministic where the same experts
are in VRAM; the laptop's two counted one apart. A short check (`internal/int8-check`) reads 4,096 tokens on such a card four
times with the units and twice without, VRAM pinned, and twice with the units not pinned, every layer's hashes compared,
then times the units' products with parts cut out (`kbench mma parts`). Rehearsed here forced: the four the same in every
line of 245, the two without the same, the two not pinned (6,495 and 6,494 experts) parting at layer 15 in the experts'
places first.

On the RTX 3070 Laptop GPU (2026-12-18, `results/cache/rtx3070-laptop/int8-check-1`; 4,096 tokens read at once and 4
written, `KEYHOLE_TRACE` for every layer's hashes, `--vram-gb 2.4` to pin VRAM's experts): with the units and VRAM's 1,408
experts pinned, four reads every line of their 245 the same, the read's logits hashing to `2d21a46ab7f5d091`, at 579.67,
576.34, 580.62 and 577.72 tok/s; without the units, pinned, two the same (`e88470614f0b27bb`), at 195.73 and 262.88 tok/s;
with the units, not pinned, two loads of 1,975 experts each, the same (`ee248a380592fdcc`), at 548.32 and 546.78 tok/s.
The load's check took 17 ms (the CPU's products 7, the kernels made 5, run and read 6). So on NVIDIA's card too the reads
with the units are deterministic where the same experts are in VRAM.

The two reads without the units were slow again. On the GPU's clock a layer up to its picks took 165.6 and 105.1 ms (the
read's averages) and the VRAM experts by expert 4.52 and 3.55 us a pair, where with the units, pinned, the layer took 42.1
to 42.5 and the experts 1.08 to 1.09, and where the second run's first read without the units took 61.4 and 1.51. The card was busy
throughout (100%), at a higher clock than with the units (1,785 and 1,695 MHz at the median, for 1,590 to 1,665; its
memory at 6,001 MHz for 5,501; 96 and 93 W for 84 to 88), and held 6.99 GB for 6.71 to 6.79 with the units (Windows'
counters of the whole card; the engine's budget 7.60). All four reads without the units on this laptop lost time so, the
first only in one burst; none of the eight with them did. Not explained.

### Where the units' time goes on NVIDIA's card

`kbench mma parts MODEL 4` times the units' products of UD-IQ4_XS's tensors (random inputs) as the engine takes them, and
with a part of the kernel left out (`mma::cut`; the outputs are then wrong): the limbs made ahead by a kernel of their own
(`mma::limbs`); the epilogue cut, each output's int32 sums added as integers without their conversions, scales and f32
sums; the limbs cut, no input read and no limbs made; and both. On the RTX 3070 Laptop GPU (2026-12-18,
`results/cache/rtx3070-laptop/int8-check-1/10-parts.txt`, 64 × 64 with tiles of 2 × 2, the core at 1,545 MHz at the
median), us a position of a layer's fixed products by piece:

| | 150 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| as the engine takes them | 32.524 | 18.915 | 16.457 | 16.425 |
| the limbs made ahead | 34.973 | 21.224 | 19.217 | 19.973 |
| the epilogue cut | 30.275 | 16.475 | 14.681 | 14.218 |
| the limbs cut | 19.658 | 11.421 | 10.156 | 9.906 |
| both cut | 14.957 | 8.000 | 7.008 | 6.586 |

At 2,048 positions the limbs take 40% of the time (6.519 of 16.425 us), the epilogue 13% (2.207), the two 60% (9.839):
with one cut, part of the other is hidden. Q5_K's 12,288 × 2,048, 43% of the products' multiply-adds, took 19.978 ms at
2,048 positions, 2.58 T of its multiply-adds where the units give 19: 13.136 ms without the limbs, 18.184 without the
epilogue, 8.531 without both (6.04 T). Its 2.06 × 10^11 int8 multiply-adds take the units 2.71 ms at 76.1 T: a seventh of
its time as taken, a third with both parts cut. The rest is the weights' staging into workgroup memory (each tile of 64
rows decoded again for each tile of 64 positions), the matrices' loads from there and the barriers between. An estimate
made before these timings put the epilogue first (NVIDIA's programming guide gives compute capability 8.6 16 conversions
of int32 to f32 a clock an SM, an eighth of its 128 f32 operations); it is the smaller part.

On this PC's RX 7900 GRE, in one sitting (`kbench mma read MODEL 3`, the same with `KEYHOLE_MMA_UNITS=wide`, then
`KEYHOLE_MMA_UNITS=wide kbench mma parts MODEL 4`), NVIDIA's arrangement took the fixed products at 8.066 us a position at
2,048 positions where AMD's own took 6.765 (8.498 and 7.049 at 1,024; the read's kernels 7.651 to 7.858); by parts at
2,048, 8.158 as taken, 6.979 without the limbs (14% less), 6.753 without the epilogue (17%), 5.616 without both (31%), and
9.138 with the limbs made ahead. There the limbs are the smaller part. The inputs that every tile of rows reads again,
16.8 MB at 2,048 positions, fit in that card's 64 MB Infinity Cache and not in the laptop's 4 MB L2, which would fit the
laptop's limbs costing some three times the share; not checked further.

What an exact way past them would take, estimated and not built:
- **The epilogue's** operations and their order are fixed by the bits: two int32 sums an output a block (four for Q6_K's
  two halves), each converted, combined and added in AMD's order. The 2^23 trick converts only values below 2^23, and the
  sums reach 2^27: by halves it takes more operations than the one conversion. Its 13% (27% for the Q6_K product) is the
  most there is to take, and no exact way to take it is known here.
- **The limbs** are made again by each of a product's tiles of rows: 192 times for Q5_K's 12,288 rows, which read 3.2 GB of
  inputs at 2,048 positions where the weights are 17 MB. Made once ahead they lose (19.973 us for 16.425): the limbs are
  four bytes a number, as many as the input, and every tile still copies them into workgroup memory. A workgroup that kept
  one tile of positions' limbs in workgroup memory and walked a band of tiles of rows, eight say, would make them once for
  the band, each output's operations and their order unchanged. Were the limbs' 40% cut to an eighth, the fixed products
  would take some 10.7 us a position at 2,048 for 16.4.
- **A shape for each product.** The shape search (`kbench mma shapes`, the second run's `07-shapes.txt`) found the largest
  products faster in workgroups of 128 rows (Q5_K's at 2,048 positions 15.930 ms in 128 × 64 with tiles of 4 × 2 for 19.899
  in 64 × 64; the Q8_0 products of 2,048 and 4,096 columns 8.056 and 4.240 ms in 128 × 128 for 10.782 and 5.602) and
  Q6_K's and the 260-row products slower there, so one shape for all is 64 × 64. Each product in its fastest shape, as the
  read's kernels have theirs (`KEYHOLE_READ_SHAPES`), would take some 19% off the fixed products at 2,048 positions and 16%
  at 1,024 (weighed by each product's time), the same bits in every shape (`kbench mma exact`).
- With the fixed products some 80% of a layer up to its picks (33.6 of 42.3 ms at 2,048), the shapes alone would take the
  layer to some 36 ms, and the read of 4,096 tokens at most some 8% faster: the two pieces' layers up to their picks are
  half of a pair's 173.8 ms on the GPU's clock, 28.4 ms of which pass between its experts by expert and the next layer.

### NVIDIA's defaults

The engine takes NVIDIA's units without being asked (`mma::WIDE_BY_DEFAULT`), wherever the load's own check gives every
output the CPU's bits; `KEYHOLE_MMA=0` keeps them off, and Flash-Next's words keep them off as on AMD's cards. As the
laptop's numbers give:
- **The shapes**: a run's products in workgroups of 64 rows by 64 positions with tiles of 2 × 1 (`mma::WIDE_SHAPE`), the
  experts by expert in 128 by 32 with 2 × 2 (`mma::WIDE_MANY`). The laptop's search chose tiles of 2 × 2, with which the runs
  here were made; an RTX 3090's chose 2 × 1, which takes 0.4 to 1.7% longer on the laptop where 2 × 2 takes 20 to 23% longer
  on the 3090 ([rtx3090.md](rtx3090.md), "The shapes, on two cards"). Both chose 128 × 32 with 2 × 2 for the experts.
- **From how many positions**: a run's products from 512 on (`KEYHOLE_MMA_FROM`), where the units took 19.2 us a position
  for the read's kernels' 22.9 (at 150, 32.6 for 24.4); the experts by expert from 1,024 on (`mma::WIDE_MANY_FROM`,
  `KEYHOLE_MMA_MANY_FROM`), 1.36 us a pair for 1.55 there, 1.93 for 1.71 at 512.
- **UD-IQ4_XS's experts by expert** on the units too (`mma::WIDE_OVER_ROWS`; on AMD's units they keep their row kernel):
  1.12 us a pair in the long read for the row kernel's 1.51, and 1.18 for 1.45 in pieces of 2,048 alone.

The laptop's reads of 549.53 and 550.67, and of 576.34 to 580.62 tok/s, ran with these, but with tiles of 2 × 2. The words of
AMD's kernels, and what AMD's units take, are as before.

### On this card, against a read's kernels

`kbench mma read MODEL 3` and `kbench mma shapes MODEL 3` time the model's own long products (UD-IQ4_XS's tensors, the
inputs random) in pieces of 150, 512, 1,024 and 2,048 positions: the kernels a read takes without the units, in this card's
shapes, against the units' in this process's; the units' outputs held against the CPU's at six positions of every
product (every one the CPU's). On the RX 7900 GRE, us a position and layer of the fixed products and us a pair of the experts
by expert (gate, up and down):

| | 150 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| fixed products, the read's kernels | 8.761 | 7.665 | 7.636 | 7.735 |
| fixed products, the units (64 × 64, 2 × 2) | 15.139 | 8.217 | 7.035 | 6.777 |
| experts by expert, the read's kernels (gate 8x4x4, down 8x4x8) | 1.136 | 0.610 | 0.554 | 0.542 |
| experts by expert, the units (128 × 32, 2 × 2) | 5.171 | 1.590 | 0.957 | 0.612 |

So on AMD's units a run's products gain from 1,024 positions and UD-IQ4_XS's experts by expert not at all, as the engine
takes them. The units' columns of 32 pairs are mostly empty in short pieces (a piece of 150 gives an expert some 5 pairs).
The shape search found 64 × 64 with tiles of 2 × 4 a little faster than the engine's 2 × 2 (6.769 and 6.416 us at 1,024 and
2,048 for 6.868 and 6.648, one run): not taken, AMD's words stay. Of the shapes within 3% of the fastest, the search takes
the one with the most workgroups where it has the fewest (a product's at 1,024 positions; for the experts by expert, by
their rows and columns a tile), so that a card of more SMs than the one measured is kept as busy: the shapes a laptop of 40
SMs finds are to serve NVIDIA's cards of 82 too.

### The test on an NVIDIA card

`internal/int8-pack` (a folder and a zip; about 15 minutes) runs on an RTX 3070 Laptop GPU: the probe (in GLSL's memory
model and in Vulkan's, taking the first that runs), with the load's check; the units' int8 rate with chains of a B each
(`mma::rate_int8_apart`, 47.5 T here as with the chains alike); the check refusing the units with one input changed;
`kbench mma exact`, `kbench mma read` with the card's own read shapes,
`kbench mma shapes` and the read again in the fastest, the 46-token gate of UD-IQ4_XS without the units, with the dense
products on them and with every product (`--vram-gb 3 --ram-gb 6 --still --batch 46 --long 1`, beside this PC's hashes
and traces of the same: `34286109e22fc77f`, `9f24dfccda66138d`, `fb625e3b9c85290b`), and a long text of 8,192 tokens read
at once without the units and with them in turn (A B B A), with `KEYHOLE_TIMES` for the GPU's own time. Rehearsed on the RX
7900 GRE with its own build, in two rig jobs: every step ran, the check refused the units with one input changed, the three
hashes and every line of the traces as above, and the long read at 1,466.82 and 1,462.98 tok/s without the units, 1,533.71
and 1,531.88 with them (a layer up to its picks 20.6 and 20.8 ms, 18.6 and 18.7), the 32 tokens written after it the same in
each pair of runs and the same first 24 between the two.

### Not done, not checked

- Two NVIDIA cards have run the units: an RTX 3070 Laptop GPU (driver 616.92) and an RTX 3090 (driver 621.01,
  [rtx3090.md](rtx3090.md), "The matrix units on the RTX 3090"). Another card's or driver's units are taken only where the
  load's check gives every output the CPU's bits; their speed there is not measured, and the shapes are the two cards'.
- On the laptop the 46-token gates print other hashes than this PC's, with the units and without them (NVIDIA's other
  kernels round otherwise from the first layer on); the picks and the KL are the reference's. The hashes of record are
  this PC's.
- The slow layers of the reads without the units (above) are not explained. The reads with the units never showed them,
  which does not show that they cannot.
- The first load after an update compiles the units' kernels and their check's: 24.4 s for 12.5 on the laptop, once; the
  driver keeps them after.
- NVIDIA's arrangement on AMD's units is slower than AMD's own (with UD-IQ4_XS's experts by expert on the units too, the
  test's long read at 1,361.47 and 1,355.40 tok/s for 1,460.75 and 1,461.84 without the units, a layer up to its picks
  21.5 ms for 20.7): AMD's units never take it.
- A shape for each product, and the limbs made once for a band of tiles of rows, are estimates (above), not built.
- Flash-Next's products on NVIDIA's units are not measured; its words keep `KEYHOLE_MMA=0` as on AMD's cards.
- Steps, short runs and pieces of fewer than 512 positions keep their kernels on both kinds of units.

## UD-IQ4_XS's experts by expert a thread a row, a row's sums in eight parts (2026-12-19)

A piece's experts by expert on UD-IQ4_XS took the read's kernels (`kquant_reads`, gate and up `8x4x4`, down `8x4x8` on
this card) or, in pieces of 2,048, `kquant_rows`' thread a row: some 5.4 T fused multiply-adds a second for gate and up
and 6.2 for down, 0.54 to 0.56 us a pair of gate, up and down in pieces of 1,024 and 2,048. This section measures what
the card's arithmetic gives in their form and builds kernels with the same sums, bit for bit
(`engine/src/kquant_many.rs`): a thread a row of an expert's matrix for a column of 16 of its pairs, the row's 32 sums
made by 8 subgroups, so that every thread of a subgroup takes the same pair and unit at once and the compiler reads a
pair's input once for the subgroup into scalar registers. The engine takes them on AMD's cards where every layer's gate
and up are IQ4_XS (`KEYHOLE_KQ_MANY=0`: the kernels before), and the balance prices such a pair at 0.0004 ms for 0.00113.

**In short:**
- **The card's pace.** `kbench xtile`: a thread's own weight times an input the same in every thread, read from memory
  as it goes, 22.9 T fused multiply-adds a second with a row and 16 pairs a thread in workgroups of 256 (the compiler
  reads the input with `s_buffer_load`); the same input from workgroup memory 4.2 T a row a thread, 8.3 at two rows, 11.1
  at four rows by eight pairs. So the 11.5 T taken for the floor before (the seventeenth pass of
  [qwen-kernels.md](qwen-kernels.md)) is that kernel's form, with two constants, not the card's.
- **The kernels.** 0.637, 0.580, 0.570 and 0.563 us a pair of gate, up, the activation and down in pieces of 150, 512,
  1,024 and 2,048 (the read's kernels, on layer 20's picks of the routing trace `$C4/warm-wiki-1200.bin`) become
  0.434, 0.335, 0.315 and 0.298, every output of every pair the read's kernel's.
- **The engine.** UD-IQ4_XS, 100,000 tokens at 131,072, against main with the first form of these kernels (four parts)
  in one sitting: 1,666.05 and 1,686.73 tok/s for main, 1,787.65 for this build (+6.7%); against main before them
  (c5b9cf84), the first form alone took the read from 1,539.00 to 1,605.05. Pieces of 150: 926.75 and 929.73 for 868.18
  and 873.87 (c5b9cf84); pieces of 300: 1,038.73 and 1,035.67 for 964.76 and 937.61. The same tokens written each time.
- **Not taken elsewhere.** On UD-Q5_K_M and UD-Q4_K_XL the engine's short pieces were slower with these kernels, though
  kbench timed them faster alone; their long pieces keep the matrix units' kernels, whose bits these kernels do not give.

### The card's pace

`kbench xpeak` and `kbench xtile` (new, `engine/src/bin/kbench/xmany.rs`), one rig job, 4,096 workgroups:

| form (`kbench xtile`) | workgroups of 64 | of 256 |
|---|---|---|
| a row, 8 pairs a thread, inputs over 256 vec4, read by the subgroup | 9.38 T | 20.38 T |
| a row, 16 pairs, inputs over 256 vec4 | 13.23 | 22.93 |
| a row, 16 pairs, inputs over 65,536 vec4 | 9.82 | 22.88 |
| two rows, 16 pairs, inputs over 65,536 vec4 | 14.88 | 21.88 |
| four rows, 8 pairs, inputs over 65,536 vec4 | 15.33 | 20.07 |
| a row, 16 pairs, inputs from workgroup memory | 3.97 | 4.19 |
| two rows, 16 pairs, from workgroup memory | 7.93 | 8.35 |
| four rows, 8 pairs, from workgroup memory | 9.76 | 11.08 |

The workgroups of 64 hold 16 KB of workgroup memory each in this kernel, which leaves a compute unit fewer of them.
`kbench xpeak`: 16 sums of a thread's own two operands 14.8 T, of one operand read by the subgroup 17.5 T.

### The kernels

`engine/src/kquant_many.rs`. A row of a pair is 32 sums, sum j of the units j and j + 32 in order (a unit's 8 vec4 by
DOT4's four fused multiply-adds), from a zero the compiler cannot know, then the sums by halves, j and j + 16, then 8,
4, 2 and 1 on: kquant_rows' and kquant_reads' order. A workgroup of 512 threads takes 64 rows of one expert's matrix
for a column of up to 16 of its pairs, eight subgroups of 64 threads, a thread a row; subgroup k makes the row's sums j
of j % 8 = k (four, in the halving's order among them, two levels waiting in registers) and the halvings between
subgroups (k and k + 4, then 2, 1) go through workgroup memory at the end, the first subgroup's threads adding their
own to the others'. As every thread of a subgroup takes the same pair and unit at once, a pair's input is the same for
all of them, and the compiler reads it with `s_buffer_load`: a fused multiply-add takes it from a scalar register,
the weight from the thread's own. Which subgroup a thread is in is not known to the compiler: each subgroup's work
goes in a loop over the parts, taken where the part is the loop's, the test through the unknown zero (the plain test
let the compiler put the thread's own part for the loop's, and read the inputs thread by thread). A column's pairs
past its last are computed again as its last, and not written. The driver's code (`kbench isa
xmany_iq4xs@2048@16x1x512/w8 ROWS=512 BLOCKS=8 AT=0`): 95 registers a thread, a sum's loop 1,008 `v_fmac_f32` with a
scalar operand and 16 `v_fma_f32` among some 280 other vector instructions, 128 `s_buffer_load_b256`, 64 `ds_load_b32`
(IQ4_XS's levels).

`kbench xmany MODEL [ROUNDS] [SHAPE ...]` times a layer's experts by expert (the file's first layer's, packed as VRAM
holds them) in pieces of 150, 512, 1,024 and 2,048 positions, the read's kernels on this card against these, and
holds every output of the piece of 2,048 against the read's kernel's; `KBENCH_TRACE=FILE:LAYER` takes a routing
trace's picks (a piece past the trace's 1,200 tokens takes them again from the first), else 8 experts at random. On
layer 20's picks (`KBENCH_TRACE=$C4/warm-wiki-1200.bin:20 $K xmany $MUX 3 ...`), us a pair of gate, up, the activation
and down:

| kernels | 150 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| the read's (gate `8x4x4`, down `8x4x8`) | 0.637 | 0.580 | 0.570 | 0.563 |
| as built (`kquant_rows`, 16 pairs a column) | 0.826 | 0.605 | 0.532 | 0.468 |
| a thread a row, 16 pairs, the sums in 4 parts (`16x1x256/w4`, main's since its merge) | 0.447 | 0.360 | 0.336 | 0.319 |
| the same in 8 parts (`16x1x512/w8`, taken) | 0.434 | 0.335 | 0.315 | 0.298 |

With 8 experts at random (`$K xmany $MUX 3 ...`) the read's 1.174, 0.651, 0.587 and 0.557, the taken 0.999, 0.404,
0.336 and 0.313. Where the time goes, from kernels with a part cut out (their outputs wrong), the same run at random:
without decoding the weights 0.303 us a pair at 2,048, without reading the inputs as it goes 0.296, without both 0.231;
the fused multiply-adds alone at 22.9 T would take 0.138.

Other packings (gate and up of UD-Q4_K_XL's first layers Q4_K, of UD-Q5_K_M Q5_K, of UD-Q6_K_XL Q6_K), the same command
on each file, us a pair for the read's kernels as the engine takes them and for these in the shapes measured fastest
by packing (`kquant_many::amd`: gate and up of Q4_K and Q5_K in 4 parts, every other matrix in 8):

| file | the read's | these |
|---|---|---|
| UD-Q4_K_XL | 0.912, 0.819, 0.776, 0.751 | 0.482, 0.372, 0.353, 0.331 |
| UD-Q5_K_M | 0.997, 0.881, 0.835, 0.806 | 0.610, 0.419, 0.383, 0.355 |
| UD-Q6_K_XL | 1.701, 1.492, 1.421, 1.365 | 0.557, 0.414, 0.376, 0.346 |

But in the engine (below) these files' short pieces were slower with them, and their long pieces take the matrix units.

### The bits

- kbench: every output of every pair of the piece of 2,048 the read's kernel's, for every shape and packing timed here
  (the lines "the same bits"); gate and up with the activation in one kernel gave every activation many_act's.
- The gates (`CONTRIBUTING.md`), this build on the newer driver: UD-IQ4_XS as a step and with `--batch 46`
  `ccedd55e2892fec9`; with `KEYHOLE_BY_EXPERT_FROM=9` (its halves of 23 by expert, through these kernels)
  `ccedd55e2892fec9`; with `--batch 46 --long 1` `b1ebbd1b4c0f5633`, main's in the same sitting. A build
  that took these kernels on every K-quant file, in the shapes of `kquant_many::amd`, by expert from 9: every file of
  unsloth's printed its gate's hash through them: UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_XL
  `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d`; all 1,840 picks the same in each.
- `cargo test`: 302 passed, 1 ignored; `mma::tests::amd_words_as_before` failed in the full run and passed alone (its
  markers' words follow the process's `mma::way`, which a test on the GPU sets first: not this change's).

### The engine's reads

0.1.19's commands ([vs-llamacpp.md](vs-llamacpp.md), "Keyhole 0.1.19"), one rig job a run. UD-IQ4_XS, 100,000 tokens at
131,072 (`--ram-gb 16`):

| engine | tok/s (experts in VRAM) |
|---|---|
| main at c5b9cf84, before this work | 1,539.00 (5,441) |
| the first form (4 parts) on it | 1,605.05 (5,441) |
| main at cba30450 (with the first form, the placed kernels and the CPU's sums into VRAM) | 1,686.73 (5,480), 1,666.05 (5,551) |
| 8 parts on it, the balance's price as before | 1,730.39, 1,725.38 (5,551) |
| and the balance's GPU pair at 0.0004 ms (taken) | 1,787.65 (5,551) |

`KEYHOLE_BALANCE_PRICES=0.009,0.0088,0.0005` gave 1,782.43, `...,0.0003` 1,780.76. Timed (`KEYHOLE_TIMES=2
KEYHOLE_TIMELINE=20`, the GPU's queue summed over the pairs): the first form's experts by expert 0.0991 ms a token,
where main at c5b9cf84 timed the same way took 0.151, but its GPU waited for the CPU's sum 0.0232 ms a token for 0.015;
the build taken, 1,782.8 tok/s timed: the experts by expert 0.1006 ms a token, with more of the pairs (VRAM's and the
scratch's 89% of the expert reads for 84%), and the waits for the CPU's sum 0.0059.

At the app's configuration (50,000 session-shaped tokens at 262,144 with `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`, `--ram-gb 14`,
`KEYHOLE_TUNED=0`; two jobs, main then this build, then the other order): main at cba30450 1,750.33 and 1,777.39 tok/s,
this build 1,751.07 and 1,801.12 (+0.7% on the means; 5,280 to 5,286 experts in VRAM, the expert reads from VRAM 87.6% for
84.7%). There the first form, which main has, takes most of what these kernels give; this build's eight parts and price
add little.

Pieces of 150 and 300 (1,200 tokens, `--ctx 32768`, each build twice, in the order main, this, this, main):

| | pieces of 150 | pieces of 300 |
|---|---|---|
| main at c5b9cf84 | 868.18, 873.87 | 964.76, 937.61 |
| 8 parts, on c5b9cf84 | 926.75, 929.73 | 1,038.73, 1,035.67 |
| main at cba30450 | 895.69, 876.50 | 1,032.04, 1,034.01 |
| 8 parts on it | 932.56, 909.96 | 1,064.45, 1,063.78 |

**The other files.** UD-Q5_K_M in pieces of 150, this build with and without these kernels (`KEYHOLE_KQ_MANY=0`) in one
job: 768.09 and 765.49 tok/s with, 845.61 and 845.96 without; the experts by expert 1.0 ms a layer for 0.8
(`KEYHOLE_TIMES=1`). In 8 parts throughout 815.65, 4 pairs a column 738.20. Pieces of 300: 919.27 with, 977.69
without. UD-Q4_K_XL in pieces of 150: 788.19 with, 868.70 without, 830.86 in 8 parts. So the engine takes them where gate
and up are IQ4_XS alone; the others' pieces of 150 went back to 843.81 (UD-Q5_K_M) and 876.59 (UD-Q4_K_XL). Main at
cba30450 has them on every K-quant file (its UD-Q5_K_M in pieces of 150: 756.87 and 756.97). Why the engine and kbench
disagree on these packings was not found: kbench's weights are partly in the card's cache from its rounds, and Q4_K's
and Q5_K's units read their block's scales again for each unit.

UD-Q5_K_M's long read (100,000 tokens, its long pieces' experts on the matrix units, which these kernels do not stand in
for): main at cba30450 1,430.56 (4,000 experts in VRAM), this build 1,415.10 (3,998). With `KEYHOLE_MMA=dense` (the
units for the dense products alone, so these kernels for every piece's experts, at the balance's new price) 1,482.02:
+4.2%, but a long piece's experts then have these kernels' bits and not the units'. With the units' experts in columns
of 16 pairs (`KEYHOLE_MMA_MANY=128,16,4,1`, every output the CPU's in `kbench mma exact`) 1,436.08; in kbench 0.939 and
0.647 us a pair at 1,024 and 2,048 for 128,32,2,2's 1,064 and 0.744.

### Not done, not checked

- NVIDIA's cards: not measured, they keep the read's kernels.
- The 4-bit-experts and 8-bit files (IQ4_NL, Q8_0): their short pieces' arithmetic is the step's word by word, not these
  sums; their long pieces take the units. Not served.
- The app's configuration against main before this work (c5b9cf84), a real session, UD-IQ4_XS's reads of 512 to 1,023
  tokens.
- Whether `KEYHOLE_MMA=dense` should be the default for unsloth's other files (it moves their long pieces' bits).
- `engine tune` and Tune for this card do not search these shapes; where they are taken, a tune's gate and down entries
  are set aside.
- Gate and up in one kernel (`kbench xmany ... fused:SHAPE`): every activation many_act's, 3.545 ms for 3.605 at 2,048
  in kbench; not tried in the engine.
## A run's products on AMD's units in kernels placed for their threads (2026-12-19)

The units' products of [2026-12-09](#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09) took a layer's fixed
products of UD-IQ4_XS at 6.78 us a position in pieces of 2,048, some 55% of what four limbs allow (12.3 T multiply-adds
a second). On this card the vector unit's other instructions add to the units' time rather than hide under it, so the
instructions around the products are what to cut. This section writes new kernels for AMD's units,
`engine/src/mma/placed.rs`, with the arithmetic of 2026-12-09 to the operation, laid out for the places of the components
each thread holds. The engine takes them by default; a layer's fixed products take 5.79 us a position at 2,048 positions
for 6.74, and the 100,000-token read is 4% faster.

**In short:**
- **What the card does** (`kbench mma mix`, new): 8 f32 fused multiply-adds beside each int8 product of 16 x 16 x 16 in the
  same subgroup take a product from 31.3 clocks of a SIMD to 40.2; 8 int32 shift-and-adds or conversions to 47.3. An f32
  operation costs a clock of a subgroup of 64, an integer operation or a conversion two.
- **The placed kernels** (`mma::placed`): each tile's sums added into its outputs as soon as its eight products are made;
  the rows' scales in workgroup memory in the order of the components a thread holds (four rows a vec4); workgroups of
  two subgroups of 64 rows by 32 positions; each block's first and last 16 weights and numbers in regions of their own;
  the packed codes unpacked four weights a word; Q4_K's and Q5_K's Σx from the sums of each number's two 16-bit halves;
  a shape for each product (below). The same integers and the same roundings in the same order, so every output's bits.
- **The fixed products of a layer** (`kbench mma read $MUX 3`, the engine's own kernels, the inputs random), us a position
  at 150, 512, 1,024 and 2,048 positions: **10.028, 6.612, 5.986, 5.792** for 2026-12-09's kernels' 14.991, 8.314, 7.025,
  6.735 (`KEYHOLE_MMA_PLACED=0`), -33%, -20%, -15% and -14%. UD-Q5_K_M, whose attn_qkv_gate is Q6_K (`kbench mma placed`):
  5.970 for 6.675 at 2,048, 6.085 for 6.876 at 1,024.
- **The long read**, 100,000 tokens at a context of 131,072 on UD-IQ4_XS, the first of these builds against main's
  executable of c5b9cf84 in one rig job each, both orders: **1,583.56** tok/s then 1,522.59, and 1,525.86 then **1,591.17**
  (+4.0% and +4.3%), the same two tokens written.
- **The bits**: `kbench mma exact` holds every output of every placed kernel against the CPU's arithmetic (every packing,
  six shapes, a run's outputs in their own row and placed in a wider one, rows of 2,048, 8,192 and 256). The 46-token gates
  with every product of the run on the units (`KEYHOLE_MMA_FROM=9`) print c5b9cf84's hashes on UD-IQ4_XS, UD-Q4_K_M,
  UD-Q5_K_M, UD-Q6_K_XL, the 8-bit file and the 4-bit-experts file; without it, the hashes of record.
- **Switches**: `KEYHOLE_MMA_PLACED=0` (or a `KEYHOLE_MMA_SHAPE` for the old kernels) runs 2026-12-09's kernels;
  `KEYHOLE_MMA_PLACED=rt,pt,tr,tp` one shape for every product.

### What the card does beside its products

`kbench mma mix [ROUNDS]` (`mma::rate_mix`): eight chains of int8 products of 16 x 16 x 16 a subgroup, 100 rounds, 2,048
workgroups of 256 threads, with N other instructions for each product on variables no product reads; clocks a product
slot of a SIMD at 2,245 MHz, 3 rounds, the median:

| beside each product | in the same subgroup | alone (no products) |
|---|---|---|
| nothing | 31.3 | |
| 8 f32 fma | 40.2 | 8.2 |
| 8 int32 shift and add | 47.3 | 15.2 |
| 8 conversions of int32 to f32 | 47.2 | 15.4 |
| 16 f32 fma | 44.8 | 18.3 |

In the same subgroup the other instructions take their own time beside the products'. With the products in half the
workgroups and the other instructions in the other half, a SIMD holding subgroups of both, 16 fma took 24.7 clocks for
the products' 15.65 alone on half the workgroups, nearer the sum than the larger of the two (the halves were not even:
with one fma, 21.1). So a kernel's other instructions are counted against its products.

### Where the time went in 2026-12-09's kernel

`kbench mma parts $MUX 3` with AMD's arrangement (the cuts had been NVIDIA's arrangement's alone; the outputs of a cut
kernel are wrong, its time alone read): a layer's fixed products at 2,048 positions 6.692 us a position as taken, 5.899
with the epilogue cut (each output's int32 sums added as integers), 5.821 with the limbs cut (no x read, none made), 4.965
with both, 6.230 with the two barriers of a block cut, 4.543 with all three, and 7.651 with the limbs made once ahead
(`mma::limbs` and the product that copies them in). The driver's code of the Q8_0 kernel (`kbench mma isa`): a block's
loop is 32 products, 207 other vector instructions, 40 instructions of workgroup memory and 2 barriers; Q5_K's 349
other instructions (the codes' bits extracted a weight at a time, each output's Σx from four limbs' sums), Q6_K's 380.

### The placed kernels

`mma::placed::product` writes the kernel of a run's product for a shape (rows and positions a workgroup, tiles of 16 x 16 a
subgroup along each); `mma::from_marker` gives it for the engine's markers where `Way::placed` is set, and
`mma::run_shape` the shape its grid takes (qwen4.rs, qwen4/open.rs and qwen4/quants.rs take it from there). The load sets
`Way::placed` where the units' probe finds thread t of 64 holding the components (4 j + t / 16, t % 16), j = 0 to 3, as
it does on this card; elsewhere the engine's own kernels stay, and the load says so. What changed, the arithmetic
apart:

- **Each tile's outputs at once.** The eight products of a tile and block, then its outputs' epilogue, before the next
  tile's: few sums held in registers (the Q8_0 kernel 121 registers in workgroups of 64 x 32, Q5_K's 118 in 128 x 32).
- **The scales where the threads read them.** Row 16 T + 4 j + g of a tile's rows is stored as component j of vec4 4 T + g,
  so that a thread reads its four rows' scales (and Q4_K's and Q5_K's -dmin m) in one load, and a position's 2^-S (and Σx)
  once for its column, for eight scalar loads before.
- **Workgroups of two subgroups.** 64 rows by 32 positions (tiles of 2 x 2 a subgroup), one stage of workgroup memory and
  two barriers a block: with five or six subgroups a SIMD from several workgroups, a barrier's wait is another
  workgroup's turn (the barriers cut: 5.975 us for 5.954 as taken). Over a layer at 2,048 positions four subgroups were
  4 to 8% slower (64 x 64: 6.238 us for 5.933; 128 x 32: 6.415), eight 29% (128 x 64: 7.648), but Q5_K's products gain
  from 128 x 32 (below).
- **Regions of 16.** A block's first 16 weights of every row (and numbers of every position) in one region, its last 16
  in another, so that a matrix's 16 rows of 16 bytes are 256 bytes in a row of workgroup memory: 1.3 to 2.8% faster.
- **Unpacked four at a time.** Q4_K's and Q5_K's nibbles and fifth bits, and Q6_K's nibbles and two high bits less 32
  (`(q + 0x60) ^ 0x80` a byte, with no carry), each word's four weights at once.
- **Σx by halves.** Q4_K's and Q5_K's Σx from the sums of m >> 16 and of m & 0xffff, which are 2^8 Σ l3 + Σ l2 and
  2^8 Σ l1 + Σ l0, the integers the four limbs' sums made: Q5_K's 12,288 x 2,048 at 2,048 positions 4.4% faster in
  64 x 32 (A B A B), 2.5% in 128 x 32.
- **A shape for each product** (`placed::shape_for`): Q4_K's and Q5_K's products of 4,096 rows or more in four subgroups of
  128 x 32, whose limbs (with their sums) are then made for twice the rows; products of fewer than 512 rows (the mixers'
  down, 260 rows of 8,192) in 64 x 16 with tiles of 2 x 1, more workgroups for few rows; the rest 64 x 32. Products of 16
  blocks a row or fewer (the mixers' up of 8, the shared expert's down of 16) take a position tile's row tiles one after
  another (workgroup L of those the device starts, in its order, takes tile of rows L % tiles of the position tile
  L / tiles): 6% and 11% faster; for the others it was slower, their weights read again from further off.
- **Rows past the product's.** A tile whose rows all lie past the product's is left out (the 260-row products' last tile
  of 64): no faster, the full workgroups setting the time, and kept.

`kbench mma placed MODEL [ROUNDS]` times each of the model's fixed products in the engine's 2026-12-09 kernel and in the
placed kernels of the shapes `KBENCH_PLACED` names (`own`: the engine's choice for each), every output of a piece of 2,048
held against the engine's kernel's; `@CUT` cuts parts of a placed kernel (`mma::CUT_*`, `CUT_WEIGHTS` new). UD-IQ4_XS, 5
rounds, the median, ms at 150, 512, 1,024 and 2,048 positions:

| product (rows x columns, packing) | 2026-12-09's kernel, 64 x 64 | placed, the engine's shape |
|---|---|---|
| attn_qkv_gate 12,288 x 2,048, Q5_K | 0.848, 2.127, 4.167, 8.322 | 128 x 32: 0.545, 1.761, 3.395, **6.723** |
| attn_q (and the linear layers') 8,192 x 2,048, Q8_0 | 0.472, 1.167, 2.275, 4.510 | 64 x 32: 0.703, 1.070, 2.057, **4.100** |
| ssm_out (and attn_output) 2,048 x 4,096, Q8_0 | 0.377, 0.722, 1.231, 2.264 | 64 x 32: 0.269, 0.704, 1.078, **2.100** |
| hc_attn_down, hc_ffn_down 260 x 8,192, Q8_0 | 0.408, 0.423, 0.439, 0.783 | 64 x 16: 0.187, 0.251, 0.409, **0.722** |
| hc_attn_up, hc_ffn_up 8,192 x 256, Q6_K | 0.077, 0.194, 0.387, 0.815 | 64 x 32, row tiles first: 0.054, 0.160, 0.314, **0.635** |
| ffn_down_shexp 2,048 x 512, Q8_0 | 0.047, 0.089, 0.157, 0.312 | 64 x 32, row tiles first: 0.027, 0.072, 0.130, **0.258** |
| a layer's, us a position | 14.818, 8.047, 6.937, 6.773 | **9.841, 6.566, 5.906, 5.763** |

On UD-Q5_K_M (its attn_qkv_gate Q6_K, 64 x 32: 7.544 ms for 8.604 at 2,048; its mixers' up Q8_0) the layer's 10.076,
6.716, 6.085, 5.970 for 14.842, 8.119, 6.876, 6.675. The attn_q product at 150 positions is slower (0.703 ms for 0.472):
the units take runs of 512 or more (`KEYHOLE_MMA_FROM`), where it is faster.

Where the placed kernel's time goes (64 x 32 for every product, the cuts as above, 2,048 positions): 5.954 us as is,
5.599 with the epilogue cut, 5.148 with the limbs cut, 5.975 with the barriers cut, 5.821 with the weights' loads and
staging cut, 4.721 with the epilogue and the limbs, 4.488 with all. Making each position's limbs is the largest part left:
each tile of rows makes them again.

### The read

The 0.1.19 records' variables with `KEYHOLE_TUNED=0` (`ENV` of "Keyhole 0.1.19" in [vs-llamacpp.md](vs-llamacpp.md)),
`--head $HEAD4Q --draft 8 --tokens 2 --ram-gb 16`, main's executable of c5b9cf84 and the build with the placed kernels
(68afa569, the first in the engine), one rig job each pair:

```
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $HEAD4Q --draft 8   # the long read
env $ENV $E run $MUX $C4/warm-wiki-1200.bin P8830 --tokens 2 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8                # the first 8,830 tokens of p100k
```

| read | c5b9cf84 | placed |
|---|---|---|
| 100,000 tokens at 131,072, placed first | 1,522.59 tok/s | 1,583.56 |
| the same, c5b9cf84 first | 1,525.86 | 1,591.17 |
| 8,830 tokens at 32,768 (A B B A) | 1,521.39, 1,438.03 | 1,588.09, 1,518.02 |

VRAM held 5,489 to 5,492 experts in each long read, 5,939 and 5,940 in the short ones; both wrote [277, 85679] after the
long read and [328, 760] after the short one. The later kernel changes (the 260-row shape, Σx by halves, row tiles first
for few blocks) take some 1% off a long read's GPU time by kbench's numbers; the long read did not see it in one run each
(1,598.01 tok/s for the first build's 1,597.38, one job). The final build (9c62e42f) against c5b9cf84, an hour later
(5,563 and 5,564 experts in VRAM): 1,607.53 then 1,528.57, and 1,520.15 then **1,574.56** (+5.2% and +3.6%). UD-Q5_K_M's
long read (`--ram-gb 16`, 4,007 experts in VRAM), one job, the final build first: **1,386.51** for 1,350.98 (+2.6%); it
waits on the CPU's experts and the drive for more of its time.

### The bits

- `kbench mma exact` (the placed kernels in `KBENCH_PLACED`'s shapes, default seven, and the rows of 1,040 x 2,048, 260 x
  8,192 and 8,192 x 256, a run of 150 positions): every output of every kernel the CPU's (`mma::check`'s arithmetic), on
  every build of this section; on the final one 264 of 264 kernels with three shapes, among them 2026-12-09's 192.
- The 46-token gates, `verify ... --vram-gb 9 --still --batch 46`, c5b9cf84's executable and this build in one job: with
  `KEYHOLE_MMA_FROM=9` (every product of the run on the units) UD-IQ4_XS `f33cd26bc28fb37a`, UD-Q4_K_M `c42b423530e5061c`,
  UD-Q5_K_M `d3cd0fcc3e56e0e7`, UD-Q6_K_XL `dd93438a7ad289db`, the 8-bit file `368572e493765b72`, the 4-bit-experts file
  `5139c259293c4604` (its own check), all 1,840 picks each and the same hash from both; without it UD-IQ4_XS
  `ccedd55e2892fec9`, UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q6_K_XL `0327825f23a1ce3d`.
- `cargo test`: 304 passed, 0 failed, 1 ignored. `mma::tests::amd_words_as_before` hashes 2026-12-09's kernels as before; it
  now writes the markers' kernels for AMD's units in their own shapes whatever the process's device took (in the full run a
  test's device took the placed kernels first, and the markers' group failed). `placed_kernels_are_written`: every
  packing and product size in each placed shape, and the engine's marker giving the placed kernel of its own shape.

### Not done, not checked

- The limbs made once ahead for the placed kernels (`placed::limbs`, `kbench mma placed`'s `+m`): Q5_K's 12,288 x 2,048 at
  2,048 positions 6.414 ms for 7.150 in 64 x 32 (both before Σx by halves), the Q8_0 products the same or slower, the
  260-row products 80% slower (their pass reads 67 MB of x). Some 1% of a read for 19 MB of VRAM and a pass of its own
  in the engine's jobs: not built into the engine.
- The placed kernels are AMD's units' alone (subgroups of 64, products of 16 x 16 x 16); NVIDIA's keep theirs. Other AMD
  cards and drivers take them only where the probe finds the threads' components as written; none was tried.
- The experts by expert keep 2026-12-09's kernels (`Rows::Expert`).
- Each product's shape is this card's; `engine tune` does not search them.
- The other files' long reads were not run (UD-Q5_K_M's fixed products 10.6% faster at 2,048 by kbench).
## A long read's hand-offs, its convolution and where its time goes kernel by kernel (2026-12-19)

UD-IQ4_XS, the release 0.1.19 records' variables (`results/vs-llamacpp.md`, "Keyhole 0.1.19") with `KEYHOLE_TUNED=0`, the
head's 4-bit copy and `--draft 8 --tokens 2`; the long read is `$C/lead/p100k.bin` at `--ctx 131072 --ram-gb 16`. A read
goes in pieces of 2,048 positions and pairs of 4,096 (`qwen4.rs` MAX). The card's VRAM budget was 15.05 GB at the start
of this sitting (15.68 in 0.1.19's), so the long read's load held 5,441 experts where 0.1.19's held 5,817. Every speed
below is one run, and every comparison two builds back to back in one rig job.

**In short:**
- **Where the time goes** (main `c5b9cf84`, `KEYHOLE_TIMES=2 KEYHOLE_TIMELINE=20`, 1,494.33 tok/s, 0.669 ms a token): of
  the GPU's queue in its order, the layers up to their picks 0.402 ms a token (62%), the experts by expert 0.151 (23%),
  the shared expert and VRAM's by position 0.022, h′ and the picks copied back 0.013, the CPU's sums copied in 0.017, the
  GPU idle for the CPU 0.033. Kernel by kernel (`KEYHOLE_TIMES=3`, below), the layers up to their picks are the fixed
  products 0.269 ms a token (Q5_K 0.124 in one kernel on the units, Q8_0 0.109, Q6_K 0.033), the attention 0.045, the
  norms and write-backs 0.028, the delta rule 0.027, the indexer 0.014, the convolution 0.010 and the router 0.008. The
  attention layers take 12.0 to 12.7 µs a position at this read's depth, the others 8.8 to 9.4.
- **Five changes**, each its own commit, every word as before: each piece's CPU sums written by the CPU straight into
  VRAM (Resizable BAR), a pair's second piece with a sum of its own there, where wgpu's queue copied 16.8 MB in 0.7 to 1.0
  ms of every piece-layer (`KEYHOLE_PIECE_BAR=0`: as before); the linear attention's convolution a thread a channel and
  position for pieces of 512 positions or more, where a thread walked every position of a channel in 128 workgroups
  (`KEYHOLE_CONV_LONG=0`, `KEYHOLE_CONV_FROM=N`): 10.0 → 3.4 µs a token; a long piece's h′ copied into RAM the CPU
  reads it from where it is, where the CPU copied it out of a staging buffer (some 1 ms a piece-layer; `KEYHOLE_LONG_X=0`),
  and the next layer's guesses left out where RAM holds every expert of it that VRAM lacks (`KEYHOLE_GUESS_ALL=1`); a
  piece's embedding and n-gram rows decoded over the pool's threads into lists of their own (before a pair's first layer
  and at its n-gram layer the GPU waited 6 to 10 and 10 to 17 ms for them, now 1.4 and 3.0); and the head's rows of a
  piece's tokens, for its run after the piece, decoded over the pool too (the read of 8,830 tokens: the head's runs 5.4
  ms for 58.4).
- **The long read**, this build against main's executable in one rig job each: 1,597.65 tok/s for 1,529.94 (main first)
  and 1,585.77 for 1,525.99 (this build first): +4.2% on the means, 0.628 ms a token for 0.654. The app's configuration
  (50,000 tokens of the chat prompt five times over at a context of 262,144, `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 --ram-gb
  14`): 1,603.53 and 1,596.84 run before and after main's 1,546.89 (+3.5%). UD-Q5_K_M's long read, the build before the
  last two changes: 1,365.15 for 1,356.54 (+0.6%: past 80,000 positions its pairs wait for the CPU and the drive).
- **The bits**: 8,830 tokens of the long read's text read at `--ctx 32768 --vram-gb 9` and 16 tokens written, every
  logit kept (`--save`): 15,927,876 bytes, `3811eeaa0529cf90`, for main and for each build of this section. The
  convolution's kernels give every word of the walk's (`kbench rewrites conv`), and UD-IQ4_XS's 46-token gate prints
  `ccedd55e2892fec9` with them from 9 positions on (`KEYHOLE_CONV_FROM=9`). `cargo test`: 303 passed, 0 failed.
- **Not kept**: h′ brought into RAM by the copy engine from VRAM of its own, the CPU waiting only before its own experts:
  the read no faster (1,563.88 and 1,558.99 tok/s for 1,560.43 and 1,545.03), since while the copy engine copied, wgpu's
  queue began its next work some 0.6 ms later (`docs/negative-results.md`).

```
# E: main's executable of 2026-12-19 (the engine of c5b9cf84) against this section's build, each with these variables
ENV="KEYHOLE_TUNED=0 KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $HEAD4Q --draft 8
# the app's configuration: chat5.bin (cat $C/qwen-keep/chat.bin five times), --ctx 262144 --ram-gb 14, KEYHOLE_KV16=1 KEYHOLE_KVRAM=1
# the bits: the first 8,830 tokens of p100k.bin, --tokens 16 --ctx 32768 --vram-gb 9 --save RUN.bin, without KEYHOLE_REJECT ... KEYHOLE_PARK
```

### Where the time goes

`KEYHOLE_TIMELINE=L` stamps the GPU's queue at each part of a pair's work, in the queue's order; summed over the 25 runs of
the long read (`KEYHOLE_TIMES=2 KEYHOLE_TIMELINE=20`), seconds of 64.53 in the queue and ms a token:

| part | main | this build |
|---|---|---|
| the layers up to their picks | 40.19, 0.402 | 40.02, 0.400 |
| the experts by expert | 15.05, 0.151 | 15.27, 0.153 |
| the shared expert and VRAM's by position | 2.23 | 2.24 |
| h′, the picks and the guesses copied back | 1.27 | 0.12 |
| the CPU's sums copied in | 1.66 | 0.25 |
| idle for the CPU's sums | 1.49 | 1.02 |
| idle for a submission | 1.77 | 2.23 |
| the scratch | 0.66 | 0.49 |
| in all | 64.53 | 61.87 |

(this build: the one before the section's last change, at 1,559.43 tok/s timed.) A pair's layer in the middle of the read
takes 62 to 63 ms for 4,096 positions: each piece up to its picks 20.7 to 20.9, its experts by expert 7.8 to 7.9, the shared
expert 1.1. The CPU computes a piece's experts in 23 to 25 ms of the 31 the GPU spends on the other's work; past 80,000
positions, with fewer experts in VRAM (the keys take their room), the CPU takes 29 to 31 ms and the GPU waits 2 to 4.5 ms
a pair-layer for its sums. The balance prices the CPU's part there at 23.9 ms for 32.0 measured (pair 22).

**Kernel by kernel.** With `KEYHOLE_TIMES=3` each kernel of a piece's layer up to its picks, and of its shared expert, runs
in a compute pass of its own with the GPU's clock after it (`encode.rs` `Timed`, `batch.rs` `Kinds`), and the read's end
says where those layers' time went by kind, by kernel and by layer. The passes and stamps cost some 1%. The long read on
main's code (us a token, the layers up to their picks):

| kind | 100,000 tokens at 131,072 | 8,830 fresh at 32,768 | 50,000 at 262,144 (KV16, KVRAM) |
|---|---|---|---|
| all | 401.7 | 383.4 | 390.7 |
| Q5_K products (one kernel on the units) | 124.4 | 124.6 | 125.4 |
| Q8_0 products | 108.9 | 110.6 | 110.0 |
| Q6_K products | 32.8 | 32.8 | 33.0 |
| attention (one kernel) | 45.1 | 35.5 | 37.0 |
| norms and write-backs (`combine` 12.7, `after_moe` 8.0, `after_mixer` 6.7) | 28.3 | 27.6 | 28.3 |
| delta rule (walk 14.5, prep 9.4, norm 2.9) | 26.9 | 26.7 | 27.0 |
| indexer | 13.8 | 4.2 | 8.6 |
| convolution | 10.0 | 10.0 | 10.0 |
| router (the router and the next layer's guess) | 7.8 | 7.8 | 7.8 |

The shared expert's two products on the units take 21.4 µs a token more (the fresh read, this build). The attention's cost
a position is nearly flat past 2,050 positions, where the indexer's budget of 512 blocks bounds what a query reads; its
kernel (`attend_group`) holds 217 VGPRs a thread and 29.7 KB of workgroup memory (`kbench isa attend_group`).

### What was built

- **The CPU's sums straight into VRAM** (`batch.rs` `piece_bar`, `cpu_layer`; `pairs.rs` `Pair::cpu_in`; `open.rs`). A
  step's CPU part already wrote its sum into `cpu_in` where it is in VRAM the CPU writes; a piece's went through
  `queue.write_buffer`, a copy of 16.8 MB at 2,048 positions that took the GPU 0.7 to 1.0 ms of each piece-layer and the
  CPU some 0.9 ms. Now the tasks that add each position's sum (16 of them) add it in a row of their own, in the same
  order from zero, and write the row into VRAM over the card's link, each task reading its last word back before it
  ends (`gpu::landed`). A pair's two pieces read `cpu_in` in turns outside the queue's order now, so the second has a sum
  of its own (16.8 MB of VRAM, some 10 experts), its first layer's embedding written there, and its last layer's copied
  into the first's once the pair is done, for the output.
- **The convolution of a long run** (`qwen4_kernels/delta.rs` `conv_long`, `conv_ring`; `open.rs`). `conv` gives each of
  the 8,192 channels a thread that walks the run's positions: 128 workgroups each waiting on its loads one position after
  another, 0.68 ms of each linear layer of a piece of 2,048. For runs of 512 positions or more `conv_long` takes a
  thread a channel and position, each u by `conv`'s own text from the projection or, before the run, the state's three,
  and `conv_ring` then writes the state's copies the ring keeps, one thread a channel reading what it needs of the state
  before it writes. Written with the position's own value read after the three before it, the driver of 2026-12-17
  gave the positions that read the state a value of 0 for it (`kbench rewrites conv` with `KBENCH_CONV_FORM=late`: every
  word of the first three positions' u wrong); read first, every word of u and of the state is the walk's for runs of 1
  to 2,048 positions, from one copy and from a ring of eight.
- **h′ into RAM the CPU reads it from** (`batch.rs` `LongX`, `Part::h`; `gpu.rs` `copies_seen`). A long piece's h′ went into
  a staging buffer, which the CPU mapped and copied out (some 1 ms a piece-layer): wgpu's queue now copies it into RAM
  the CPU caches, mapped for the program's life (16.8 MB for each of a pair's pieces), in the submission that copies the
  picks, and the CPU's experts read it there.
- **The next layer's guesses left out where they ask for nothing** (`batch.rs` `guess_needed`, `guess_late`). A layer's
  guesses (the next layer's router on its h′, a kernel and 2.1 MB copied back, then each position's first ten on the
  CPU) serve only to read ahead what RAM lacks. Where the store holds every expert of the next layer that VRAM lacks
  when the layer is submitted, they are left out; where it has let one go by the time the picks are read, they are made
  then, on the same h′, so that what is read ahead is what it was. On the long read they were left out at 0 to 21 of a
  piece's 39 layers, none made late.
- **The head's run of a piece** (`draft.rs` `head_run`): after each piece the head keeps its cache up with it, and the
  main thread first decoded the head's table row of each of the piece's tokens, one after another, the GPU idle; now over
  the pool's 16 threads from 256 tokens on.
- **A piece's start** (`rows.rs` `rows_ask`, `rows_take_parts`; `batch.rs` `pieces_begin`, `rows_due`). The embedding rows of
  a piece from the table in RAM (`KEYHOLE_TABLE=1`), and at the n-gram layer the rows read ahead, are decoded over the
  pool's 16 threads, each run's into a list of its own made without zeros, where the main thread decoded the first (6 to
  10 ms for a pair, the GPU idle) and the second went into one list of zeros over threads started for it, each run's
  part then copied out (10 to 17 ms). A long piece's h′ and its CPU sums no longer get lists of their own unless a layer
  fills them (they are in RAM the GPU writes and in VRAM the CPU writes).

### The reads

One run each, the order as given, in one rig job a line, each build against the one before it or against main's executable:

| read | first | second |
|---|---|---|
| 100,000 at 131,072, the CPU's sums into VRAM alone | main 1,521.57 | 1,536.02 (5,431 experts for 5,441) |
| the same, with the convolution | 1,568.62 | main 1,516.10 |
| the same, the copy engine's h′ (waited at once) | previous 1,560.43 | 1,563.88 |
| the copy engine's h′ waited only before the CPU's experts | 1,558.99 | previous 1,545.03 |
| and the guesses left out | 1,576.99 | previous 1,564.52 |
| h′ into RAM by the queue in place of the copy engine | 1,576.10 (5,551 experts) | previous 1,577.40 (5,530) |
| a piece's start over the pool | 1,592.78 | previous 1,579.88 |
| the head's rows over the pool | 1,600.18 | previous 1,545.22 |
| the same, the other order | previous 1,561.55 | 1,581.62 (5,503 experts for 5,556) |
| main against this build | main 1,529.94 | 1,597.65 |
| this build against main | 1,585.77 | main 1,525.99 |
| 50,000 at 262,144, the app's | 1,603.53, then main 1,546.89 | then 1,596.84 |
| UD-Q5_K_M, 100,000 at 131,072 (one job each) | 1,365.15 | main 1,356.54 |

A read of 8,830 tokens at 32,768 varies by up to 9% from run to run in one job: its first pair waits 205 to 475 ms for
its n-gram rows, which the drive read in 287 to 561 ms after they were asked for, later runs of a job slower (`KEYHOLE_TIMES`
on six runs of three builds); its numbers here are left out for that.

### Not done, not checked

- The gates of the other files, a token at a time and with `--batch 46` (UD-IQ4_XS's with `--batch 46` was run, with
  `KEYHOLE_CONV_FROM=9`); the 8-bit and 4-bit-experts files' reads; Flash-Next, whose long reads take the convolution's
  kernels too.
- The reads a session makes after its replies (`KEYHOLE_READS`): pieces under 512 positions take the CPU's sums into VRAM,
  the guesses left out and the rows over the pool, not the convolution's kernels or h′ in RAM.
- After each piece the main thread counts its positions' uses in RAM one position after another, some 18 ms for a pair
  of 4,096 (`KEYHOLE_TIMES`), the GPU idle: each expert's counts follow its own uses alone, so they could be counted an
  expert a thread with the same words; not built.
- Why the copy engine's copies held wgpu's queue back; whether the moves' copies of a long piece do the same (a piece's
  experts begin some 0.7 to 1.2 ms after the layer before them in the queue where its moves are 5 or 6, 0.1 to 0.5 where
  they are 2).
- The attention, the delta rule's walk and the write-backs, together a fifth of the layers up to their picks, were timed,
  not changed.
## A long piece's delta rule with every workgroup at once, and where the attention's time goes (2026-12-19)

The long read (100,000 tokens of UD-IQ4_XS at a context of 131,072, pieces of 2,048, the 0.1.19 records' variables)
took 0.669 ms a token on main c5b9cf84, of which 0.402 the layers up to their picks, and of those 0.132 the kernels
that are not products: the attention 45.1 us a token, the norms and gates 28.3, the delta rule 26.9 (its walk 14.5, its
prep 9.4, its norm 2.9), the indexer 13.8, the convolution 10.0, the router 7.8 (each kernel timed in a pass of its own
by a build that prints them with KEYHOLE_TIMES=3, which is not part of this change). This section makes the delta
rule's walk and prep faster with the same words, and records what was measured of the attention and of the indexer's
long scores and not changed.

**In short:**
- **The walk** (`delta_chunk_walk`) asked for four vec4s of a row at once and passed Y through workgroup memory: 118
  VGPRs, so a compute unit held three of its workgroups of 256 threads, and of its 256 workgroups the last 16 waited
  for a second round (0.65 ms a piece of 2,048 with up to 240 dispatched, 1.00 from 241). Two vec4s of a row at a time
  and Y in a register: 71 VGPRs, every workgroup at once, **0.79 ms for 1.04** (-24%).
- **The prep** (`delta_chunk_prep`) staged q̂ and v in workgroup memory beside k̂: 41 KB, one workgroup a compute
  unit. Without them (q̂ taken as q times 1 / |q| where the products read it, v where U reads it, U written once every
  thread has read its v): 25 KB, two, **0.46 ms for 0.63** (-27%).
- **The same words**: every word of the prep's U, W, products and three numbers, and of the walk's outputs and
  states, at pieces of 2,048, 1,000 and 75; the gates that force the chunks print the hashes of record.
- Together about 6 us of the read's 669 a token (0.9%). On a read of 50,000 tokens at the app's configuration, one run
  each in one rig job, the GPU's layer up to its picks took 18.769 ms on average for main's 18.985 (-1.1%); the read's
  rate (1,515.08 tok/s for 1,539.68) is inside what one run of a read tells apart.
- **The attention** of a long piece, on a real read's numbers, is held by the queries' broadcasts out of workgroup
  memory and by the keys' reads alike, and its values come near what the caches give: no rewrite of the kernel tried
  was faster (all with the same words; `docs/negative-results.md`). Neighbouring positions share 62% of their blocks:
  reading the blocks a piece's positions share once is what is left, not built.

### The tools

- `kbench walk [COUNT] [ROUNDS] [FORMS...]`: the prep, then the walk, on random inputs at Qwen4-35B-A3B's shapes (16 key
  heads, 32 value heads, a projection of 12,352 floats a position, a ring of 8 copies of the state), each form against
  main's prep and walk word for word, and its time on the GPU's clock right after the prep, as a layer runs them.
  Forms: `built`, `main` (the walk as main had it), `rRkK` (R vec4s of a row and K keys asked for at once), `prep:built`,
  `prep:staged` (main's prep), and `+norows`, `+nostate`, `+noout` (parts left out, wrong numbers, for the time).
  KBENCH_WALK_GROUPS=N dispatches N of the walk's workgroups.
- `engine run ... KEYHOLE_DUMP_ATTN=DIR` (without `--head`: the head's own run over the same positions would leave its
  rows there): after the read, the last sparse-attention layer's rows of the read's last piece (its queries, the
  projection with its gates, the indexer's choice, the attention's output) and that layer's keys and values, each a
  file of DIR. `kbench attn DIR [ROUNDS] [FORMS...]` runs the long piece's attention on them by form, each word against
  the engine's own output, and says how much the piece's positions share the blocks the indexer chose.
- `KBENCH_LONG=FORM,... kbench indexerlong`: forms of the indexer's long scores beside IDX_SCORES_LONG.

### The walk

```
kbench walk 2048 7 main built main built        # and with 1000 and 75 in place of 2048
KBENCH_WALK_GROUPS=N kbench walk 2048 5 main r2k2
```

| a piece of | main's walk, ms | this one, ms | VGPRs |
|---|---|---|---|
| 2,048 | 1.031 to 1.036 (best of 7) | 0.787 to 0.789 | 118 for 71 |
| 1,000 | 0.478 (median of 3) | 0.379 | |
| 75 | 0.078 | 0.061 | |

By the workgroups dispatched (of 256; a piece of 2,048, best of 5, ms):

| dispatched | 200 | 232 | 240 | 241 | 248 | 256 |
|---|---|---|---|---|---|---|
| main's walk (118 VGPRs) | 0.632 | 0.650 | 0.651 | 1.001 | 1.007 | 1.003 |
| rows and keys two at a time (72 VGPRs) | 0.811 | 0.829 | 0.832 | 0.894 | 0.881 | 0.884 |

The walk kept asks for two vec4s of a row and four keys at once. The other batches, and two positions a thread or the
next chunk asked for ahead, lost (`docs/negative-results.md`, "The delta rule's walk in other forms"). Without Y in
workgroup memory alone (14,848 bytes of it for 16,896) the walk still took 102 VGPRs and 1.012 to 1.020 ms. Parts of
main's walk left out (wrong numbers): without the rows of X and Y 0.60 ms, without the state's update 0.91, without the
outputs 1.03, without all three 0.33.

### The prep

```
kbench walk 2048 7 prep:staged prep:built prep:staged prep:built    # and with 1000 and 75
```

| a piece of | main's prep, ms | this one, ms |
|---|---|---|
| 2,048 | 0.621 to 0.625 (best of 7) | 0.457 to 0.459 |
| 1,000 | 0.322 (median of 3) | 0.241 |
| 75 | 0.039 | 0.026 |

`kbench isa` of both: 140 and 142 VGPRs, 41,984 and 25,600 bytes of workgroup memory.

### The bits

- `kbench walk`: 0 words of U, W, the products, the three numbers, the walk's outputs and its states differ from main's
  at pieces of 2,048, 1,000 and 75 (chunks shorter than 32, and the ring's last seven positions as chunks of one).
- The 46-token gates with the chunks forced (`KEYHOLE_DELTA_CHUNK_FROM=9`; `verify ... --vram-gb 9 --still --batch 46`),
  this build and main's executable: UD-IQ4_XS as runs of 23 `8b62c19f58948749`, as one run of 46
  (`KEYHOLE_HALVES_FROM=0`) `01a11c67db17c1b3` (the KL -1.0e-9), UD-Q5_K_M as one run of 46 `5c6f3752855d2a8c`, every
  top token of 46 the reference's: the hashes of record ("A long piece's delta rule by chunks"). The default gates never
  reach the chunks (pieces under 512 positions).
- `cargo test --release --offline --manifest-path engine/Cargo.toml`: 303 passed and 13 passed, 0 failed, 1 ignored.

### The read

```
bash run.sh EXE NAME xs app KEYHOLE_TIMES=1     # main's executable, then this build's, in one rig job
```

A session-shaped prompt of 50,000 tokens at the app's configuration (`--ctx 262144`, `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`,
`--ram-gb 14`, the head, the 0.1.19 records' variables): the GPU's layer up to its picks, the mean over the read's 13
pieces' lines "on the GPU's clock, ms a layer: up to the picks", 18.985 ms for main and 18.769 for this build; the read
1,539.68 and 1,515.08 tok/s. A fresh read of 8,830 tokens, main, this build, this build, main: 1,467.86, 1,471.03,
1,505.38, 1,518.09 tok/s. The kernels' own times give the delta layers 0.42 ms a piece-layer less, about 6 us a token:
below what one run of a read tells apart. Not run: the long read in both orders.

### Where the attention's time goes (measured, not changed)

```
KEYHOLE_DUMP_ATTN=DIR bash run.sh EXE dump xs long      # without --head
kbench attn DIR 5 group group+cut_values group+cut_values+noload group+cut_values+noq group+cut_values+noq+noload group+cut_scores group@same group~16
```

The long read's last piece (1,696 positions from 98,304, layer 39): ATTEND_GROUP 7.15 to 7.33 ms (4.32 us a
position-layer, the profile's 44 us a token over ten layers), every one of its 6,946,816 words the engine's.

| ATTEND_GROUP with (wrong numbers but the first row) | ms |
|---|---|
| everything | 7.15 to 7.33 |
| no values' sums (the scores, their maxima and sums) | 4.33 to 4.41 |
| ... and no key loads (a key's first vec4 for all its dimensions) | 3.75 to 3.97 |
| ... and no query loads, the keys read | 3.93 to 4.07 |
| ... neither | 1.09 |
| no scores' sums (the values) | 2.56 to 2.61 |
| every position on the first one's blocks | 5.93 to 6.11 |
| keys and values in 16 bits (KEYHOLE_KV16's kernels) | 5.95 |

So the scores' 256 multiply-adds a key and head take a third of their time; each dimension's queries, broadcast out
of workgroup memory to the wave (eight loads of 16 bytes for 32 multiply-adds), and the keys' reads each take about
2.8 ms over them, mostly at once. The values come near what the caches give: every position on the same blocks, or
values half the size, takes 0.3 ms off them. The kernel holds 217 VGPRs and 29,696 bytes of workgroup memory: one
workgroup a compute unit. Its rewrites, each with every word the same, lost (`docs/negative-results.md`, "A long
piece's attention in other forms").

How much a piece's positions share (the same piece): of a position's 512 blocks the next position chose 61.9%, the
fourth after it 41.5%, the sixteenth 29.9%, the 1,024th 13.1%; a tile of 2, 4, 8, 16 and 64 neighbouring positions
reads 707, 1,003, 1,448, 2,099 and 4,182 distinct blocks for 1,024 to 32,768; the piece reads 14,417 of the context's
25,000. A kernel that reads each block a tile shares once, each position's sums in its own order (a score is a chain
over 256 dimensions on one thread, the values' sums a chain over the position's blocks in order, which a walk of the
tile's blocks in order keeps), could take the keys' and values' bytes from the caches down by 2 to 3 times at tiles of
4 to 8; its queries' broadcasts are not fewer. Not built.

At the app's configuration (100,000 tokens of the same prompt at a context of 262,144, `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`,
the build that times each kernel in a pass of its own): the attention 38.5 us a token (the long kernel 30.3, the same
through the cache's table past 81,920 positions 7.1), the indexer 14.0 (its long scores 10.0), the cache's resolve
and gather 2.2.

### The indexer's long scores (measured, not changed)

`kbench indexerlong 2048 3`: IDX_SCORES_LONG 0.298, 2.757, 4.955 and 6.038 ms a layer at 4,096, 65,536, 131,072 and
196,608 positions, 4.5 to 8.6 T multiply-adds a second. Its machine code takes each head's queries by scalar loads in
batches of 1 to 12, each waited for before its multiply-adds (98 SGPRs, 134 VGPRs); asking for them in larger batches
in the source changed nothing (`docs/negative-results.md`).

### Not done, not checked

- The attention by tiles of a piece's positions (above); the norms and gates (the mixers' output `combine`, 12.7 us a
  token, reads n and g, 64 KB a position at 455 GB/s: in the up product's epilogue it would save g's write and read);
  the router; the indexer's long scores in another form.
- The long read in both orders, the other files (only the gates above), Flash-Next's reads (the same kernels), and
  reads deeper than 100,000 positions were not run with this build. The change is in the kernels' text, for every
  card; only this RX 7900 GRE ran it.

## The four sections of 2026-12-19 together

The four sections above, each measured against main's engine of the morning (`c5b9cf84`), merged into one build
(`b086d234`), against that same engine of the morning, back to back in one rig job a pair, the records' variables of
release 0.1.19 with `KEYHOLE_TUNED=0`, UD-IQ4_XS unless a row says otherwise. Other programs held some of the card that
day, so both engines held 5,552 to 5,563 experts in VRAM on the long read where release 0.1.19's records held 5,817.

```
ENV="KEYHOLE_TUNED=0 KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $HEAD4Q --draft 8          # the long read
env $ENV KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 $E run $MUX $C4/warm-wiki-1200.bin chat5.bin --tokens 2 --ctx 262144 --ram-gb 14 --head $HEAD4Q --draft 8   # the app's configuration
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C4/wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --batch S   # pieces of S
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8    # writing
```

(`chat5.bin`: the chat prompt five times over, as in "UD-Q5_K_M's long read" above.)

| read, tok/s | the morning's engine | the four together | |
|---|---|---|---|
| 100,000 tokens at 131,072, this build first | 1,531.67 | 1,857.82 | +21.3% |
| the same, the morning's engine first | 1,547.84 | 1,856.99 | +20.0% |
| 50,000 session-shaped tokens at 262,144, KV16 and KVRAM, 14 GB of RAM | 1,542.85 | 1,842.17 | +19.4% |
| the 1,354-token code prompt (the writing run's) | 928.54 | 1,038.38 | +11.8% |
| a tool's result, pieces of 150 | 876.92 | 920.15 | +4.9% |
| the same, pieces of 300 | 983.72 | 1,028.14 | +4.5% |
| UD-Q5_K_M, 100,000 tokens at 131,072 | 1,343.30 | 1,446.95 | +7.7% |
| writing: the code reply of 3,000 tokens | 273.15 | 273.07 | as before |

Every run of a pair wrote the same tokens. The 1,900 tok/s of the morning's aim on the long read is 2.3% further.

**The bits.** On this build: `cargo test` 304 and 13 passed, 0 failed; the gates of CONTRIBUTING.md, a token at a time
and with `--batch 46` where named: UD-IQ4_XS `ccedd55e2892fec9` (both), UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M
`bca5f6ec7b18dfa3`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d`, the
8-bit file `e93550f604997915` (both), Flash-Next `16771c64595339a2` (both); the 4-bit-experts file with `--batch 46`
printed the morning's engine's hash on the same check file.

**In a session in the app** on this build (UD-IQ4_XS, exact, a context of 262,144): 46 requests to 116,768 tokens; the
13 reads of 1,024 tokens or more, 78,338 tokens, at 1,557 tok/s (the fastest 1,701), the 3 of 256 to 1,023 at 1,298;
35,047 tokens written at 230.6 tok/s, most of them tools' calls. One session, not set against another.

**Not taken:** `KEYHOLE_MMA=dense` (the experts by expert of the other K-quant files' long pieces in the read's kernels
rather than on the units) read UD-Q5_K_M's 100,000 tokens at 1,482.02 tok/s for 1,415.10 and 1,430.56 (+4.2%), but its
long pieces' bits are then others than today's: off.

**Not done:** the other files' long reads with this build but UD-Q5_K_M; reads deeper than 100,000 positions; NVIDIA
(the convolution of a long piece and the delta rule's walk and prep run there too, in the same order of their sums;
their speed there is not measured); the kernels' shapes in the card's tune (the placed kernels and the experts' are this
card's measured choices).

## What a read waits for beside its kernels: a pair's uses, a first piece's moves and rows, and what RAM holds after a load (2026-12-20)

UD-IQ4_XS, the variables of "The four sections of 2026-12-19 together" (`KEYHOLE_TUNED=0`), main's engine of 2026-12-20
(release 0.1.21's kernels) against the builds of this section, back to back in one rig job a pair; every speed one run.
Besides the long read (100,000 tokens at 131,072) and the app's configuration (50,000 session-shaped tokens at 262,144),
three shorter reads, each a process's first: the first 16,384 tokens of the long prompt at 32,768 (`engine/fixtures/qwen-long-16k.bin`,
what Measure this PC reads), the code prompt's 1,354 tokens as one piece, and a tool's result in pieces of 300.

```
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $HEAD4Q --draft 8          # the long read
env $ENV KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 $E run $MUX $C4/warm-wiki-1200.bin chat5.bin --tokens 2 --ctx 262144 --ram-gb 14 --head $HEAD4Q --draft 8   # the app's configuration
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-long-16k.bin --tokens 2 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8          # 16,384 tokens
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 32 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8      # the code prompt
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C4/wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --batch 300  # pieces of 300
```

**In short:**
- **Where the time goes now.** The long read at 1,870.07 tok/s (0.535 ms a token; 5,525 experts in VRAM). Of the GPU's
  queue (timed, 53.63 s of 54.7): the layers up to their picks 0.366 ms a token (the fixed products 0.244 with the
  shared expert's, the attention 0.046, the norms and write-backs 0.029, the delta rule 0.022, the indexer 0.014, the
  router 0.007), the experts by expert 0.101, the picks and h′ copied back 0.013, idle for a submission 0.017, idle for
  the CPU's sum 0.008. Between two pairs the GPU did nothing for 18 to 20 ms of a pair's 2.16 s, while the main thread
  counted the pair's uses.
- **A process's first read waits for the drive, not for its kernels.** The load puts in RAM the experts the warm-up used
  lately (some 830 of the 4,047 that VRAM lacks at a context of 32,768) and the copies of VRAM's that it read on their
  way; the others come from the drive when the prompt first picks them. The code prompt's 1,354 tokens took 1.30 s, of
  which the GPU computed 0.58: a layer of 32.3 ms held 14.5 of kernels, 7.7 waiting for one thread to pack the 34
  experts the piece moved into VRAM, 2.3 for their copies, 2.4 for the drive to read them, and its CPU's experts waited
  6.0 ms for the drive; the n-gram layer's rows kept the GPU idle 103 ms more. The first pair of the long read took 76.6
  ms a layer where the pairs after it took 54.2.
- **Three changes, each with the same numbers as before** (the pinned read below): a pair's uses counted a layer's
  experts a task of the pool's (18 to 20 ms a pair become 2.6 to 2.8; `KEYHOLE_TOUCH=alone`: as before); a chunk of
  four moved experts or more packed by four threads (`KEYHOLE_MOVES_PACKERS=1`: as before); a run's n-gram rows read in
  the file's order (`KEYHOLE_ROWS_SORT=0`: as before).
- **A switch, off: `KEYHOLE_RAM_FILL=1`** reads every expert VRAM lacks into RAM behind the load (a server does not
  wait for them; `run` does, before its prompt's time begins: 3,214 experts in 1.21 s). With it and `KEYHOLE_VRAM_CPU=0`
  the code prompt read at 1,395, 1,386 and 1,231 tok/s for 1,010, 879 and 893, the 16,384 tokens at 1,864.67 and 1,851.99
  for 1,772.15 and 1,794.48, the long read at 1,878.94 and 1,864.66 for 1,846.25 and 1,844.41.
- **Why it is off.** In a long piece the CPU takes some of VRAM's experts where it would otherwise idle, those RAM holds
  copies of (`scratch_choice`; AVX-512 only), and the CPU and the GPU round an expert's sums differently. So a long
  read's numbers follow from what RAM holds: with RAM filled alone, the pinned read's logits are others than before (the
  same 16 tokens written, each one's most likely token the same, the worst KL divergence 4.3e-3). With `KEYHOLE_VRAM_CPU=0`
  they are others too, by as much (3.2e-3), and then the same with RAM filled or not, bit for bit: what RAM holds no
  longer reaches them. The loan itself no longer pays here since release 0.1.21's experts' kernel: without it the long
  read went at 1,866.99 and 1,860.04 tok/s for 1,846.66 and 1,855.06 with it.

- **A second switch, off: `KEYHOLE_MMA_UP=0`** keeps a long piece's up products of the mixers (8,192 rows of 256
  weights, Q6_K) on the batch's kernel, off the matrix units: 21.0 us a position of the 16,384 tokens for the units'
  26.3, and the read at 1,893.21 and 1,798.61 tok/s for 1,862.48 and 1,774.69 (one job, alternating, the first pair of
  runs then the second). A product of so few weights a row is better off the units. Off because a long piece's bits are
  then a step's for that product, not the units' (the pinned read below: the same tokens, the worst KL 4.3e-3).

### Where the time goes

`KEYHOLE_TIMES=2 KEYHOLE_TIMELINE=20`, the GPU's queue in its order summed over a read's pairs, ms a token (the long
read timed at 1,826.80 tok/s, the app's configuration at 1,821.69, the 16,384 tokens at 1,850.58):

| part | the long read | the app's configuration | 16,384 tokens |
|---|---|---|---|
| a piece's layer up to its picks | 0.3655 | 0.3502 | 0.3483 |
| the experts by expert | 0.1010 | 0.1003 | 0.1047 |
| the shared expert and VRAM's by position | 0.0194 | 0.0192 | 0.0193 |
| the picks and h′ copied back | 0.0128 | 0.0128 | 0.0128 |
| idle for a submission | 0.0169 | 0.0157 | 0.0262 |
| idle for the CPU's sum | 0.0083 | 0.0157 | 0.0155 |
| the scratch | 0.0077 | 0.0208 | 0 |
| the experts' tables, the CPU's sums copied in | 0.0047 | 0.0048 | 0.0041 |

Kernel by kernel (`KEYHOLE_TIMES=3`, the long read, us a position of the layers up to their picks and the shared
expert, 386.55 in all): Q8_0 products 128.82 (five kernels: 44.63, 39.40, 24.31, 13.21, 5.71), Q5_K products 105.28 (one
kernel), the attention 46.21, the norms and write-backs 29.21 (`combine` 13.16, `after_moe` 8.16, `after_mixer` 6.66),
Q6_K products 26.50, the delta rule 21.66 (11.62, 7.04, 3.00), the indexer 14.22 (its long scores 10.01), the router
7.35, the convolution 3.44, BF16 products 3.21, the picks 0.64. On the 16,384 tokens 368.60 in all, the attention 39.23
and the indexer 5.13.

The queue's order in a pair is X's layer up to its picks, Y's experts of the layer before, Y's layer, X's experts, X's
next layer: a piece's experts follow the other piece's layer. In the middle of the long read the CPU is ahead of the
GPU: it waits some 9.8 ms of a piece's layer for the picks, and its sum is there some 14 ms before the GPU reaches it.
Outside its layers a pair of 4,096 positions spent (the long read, mean of the pairs after the first) 19.7 ms counting
its uses and 3.1 ms waiting for its n-gram rows. The 17.9 ms that `KEYHOLE_TIMES` prints for making room where the
context's keys reach (some 100 experts leave VRAM and 99 move to the slots they free) are the queue's work before it,
which that line waits for; the moves themselves take a millisecond or two (below).

`KEYHOLE_SUBMITS=1` (new): `run` says how often each place submitted work to the GPU. The 16,384 tokens: 1,941
submissions, six a piece's layer (the layer up to its picks, the shared and VRAM experts, two rounds by expert, the
card kept busy, the mark the moves' copies wait for).

### The three changes

- **A pair's uses a layer's experts a task** (`qwen4/batch.rs` `pieces_touch`, `store/slots.rs` `touch_run`, `tiers.rs`
  `Recent::tokens`, `WorthRun`). After each piece or pair the main thread counted every position's experts as used, in
  the store and in the counts the moves go by, a position at a time, fading 10,240 counts a position. An expert's
  numbers follow from its own uses alone, so each layer's experts are counted by a task of the pool's in the positions'
  order. `KEYHOLE_TOUCH=check` counts both ways in a read and holds every number of the one against the other's (a
  read of 16,384 tokens: the same); two tests do so on made-up routing. 18.4 to 21.8 ms a pair became 2.6 to 2.8. The
  long read, this build first then main's, and the other order: 1,857.34 then 1,845.71, and 1,839.54 then 1,849.08.
- **A chunk of moved experts packed over threads** (`qwen4/moves.rs`). The thread that gives a long piece's moves to
  the copy engine packed them one after another, some 0.23 ms an expert. A chunk of four or more is packed by four
  threads started for it (eight packed no faster): the code prompt's 308 ms of packing became 120 to 123, and it read at
  1,052.19, 1,053.40 and 1,050.92 tok/s for 991.92 and 1,033.37 (one job, alternating). With RAM filled (below), where the
  packing is more of what is left: 1,296.10 and 1,310.53 for 1,187.20 and 1,120.84, the 16,384 tokens 1,921.08 for 1,873.45.
- **The n-gram rows in the file's order** (`qwen4/rows.rs` `publish`). A run's 16 rows a token are scattered over the
  table by their hashes and were read in the tokens' order. Taken in the file's order, the code prompt's 15,942 reads
  were done 96.6, 99.4 and 104.3 ms after they were asked for, for 124.3, 124.7 and 200.2 (one job, alternating; with RAM
  filled), and the prompt read at 1,415.78, 1,425.39 and 1,432.16 tok/s for 1,288.24, 1,388.30 and 1,390.05. With the
  drive idle beside them they still took 97 ms and more: some 165,000 reads a second, where the same drive gives 250,000
  and more to reads of one small region. By reader threads, in the file's order (two runs each but the first and
  last): 16, 231 ms; 32, 238 and 249; 64, 102 and 165; 128, 96 and 122; 256, 146. The 64 stay.

### RAM after a load, and the CPU's loan of VRAM's experts

`KEYHOLE_RAM_FILL=1` (`qwen4/room.rs` `ram_fill`): where RAM has room for every expert VRAM does not hold and the mode
waits for the drive, the end of the load asks the store for those RAM lacks; they take its empty slots and then those
of the copies of VRAM's experts read first. `chat` and `serve` do not wait for them; `run` does, before it starts its
prompt's clock. One job each, the switch with `KEYHOLE_VRAM_CPU=0` first, then neither, alternating:

| read | with both | with neither |
|---|---|---|
| the code prompt | 1,395.00, 1,385.99, 1,231.28 | 1,010.48, 879.27, 892.69 |
| 16,384 tokens | 1,864.67, 1,851.99 | 1,772.15, 1,794.48 |
| the long read (both orders) | 1,878.94, 1,864.66 | 1,846.25, 1,844.41 |
| pieces of 300 | 1,068.54 | 1,059.92 |

The code prompt's layer then took 23.7 ms for 32.4: the moves' reads 0.1 ms in all for 94 to 224, the CPU's experts
waiting for the drive 0.4 ms a layer for 6.0 to 9.1, and the next layer's guesses left out at every layer (RAM holds
every expert they could ask for).

**The pinned read** (the first 8,830 tokens of the long prompt at `--ctx 32768 --vram-gb 9 --ram-gb 16`, 16 tokens
written, every logit kept with `--save`; 15,927,876 bytes, the first 16 hex digits of the file's SHA-256):

| engine | hash |
|---|---|
| main's of 2026-12-20, and this section's build | `528bd5ccac503d7e` |
| this build with `KEYHOLE_VRAM_CPU=0` | `0ed29de3f3e99132` |
| with `KEYHOLE_VRAM_CPU=0 KEYHOLE_RAM_FILL=1` | `0ed29de3f3e99132` |
| with `KEYHOLE_RAM_FILL=1` alone | `d196565750c0250c` |
| with `KEYHOLE_MMA_UP=0` alone | `8a6ed4b3c681ccc6` |
| with `KEYHOLE_MMA_UP=0 KEYHOLE_VRAM_CPU=0 KEYHOLE_RAM_FILL=1` | `bef2f694b021c883` |

All six wrote the same 16 tokens, and each token's most likely one is the same in all. Against the first, over the 16
tokens: without the loan the worst KL divergence is 3.2e-3 and a token's probability moves by 0.024 at most; with RAM
filled alone 4.3e-3 and 0.017; with the mixers' up products off the units 4.3e-3 and 0.017; with all three switches
6.0e-3 and 0.022. A long piece's routers pick eight of 256 experts, and a sum rounded otherwise changes a
pick where two are nearly equal: that is what carries a rounding to the logits.

### Measured, not kept

- **The short runs' fused kernel for a long piece's mixers.** A step and a run of up to eight positions make a mixer's
  low-rank step, up product and output in one kernel (`kquant_wide::mixer_up_for`), which saves the output's own kernel
  (`combine`, 13.2 us a position). Given to the long pieces in the shape of the runs of eight, with the three kernels
  it stands in for left out: the up products 147.30 us a position for the units' 26.25 and the batch kernel's 21.0, and
  the 16,384 tokens at 1,618.46, 1,624.43 and 1,549.49 tok/s for 1,800.66 in the same job; the norms and write-backs
  15.91 us a position for 29.27, as `combine` no longer ran. That shape holds the positions' inputs in workgroup memory;
  a long piece would need a kernel of its own for it, not built.
- **The mark in the next layer's submission.** The word the queue writes after a piece's layer's experts, which the
  moves' copies wait for, went into the next layer's submission: 1,629 submissions for 1,941 on the 16,384 tokens, and
  the pairs after the first took 52.03 and 52.07 ms a layer for 52.10 and 52.17. A submission's boundary costs under
  0.05 ms; the 0.1 to 0.15 ms between two parts in `KEYHOLE_TIMELINE`'s lines are its own clocks' submissions.
- **The experts that stay where the keys' room grows, moved by one copy.** Each goes from its slot to a free one by two
  of wgpu's copies through a second buffer. Written as one raw copy command within the buffer for all of a buffer's
  moves, the line "the context's keys reach slot ..." said 19.3, 17.4 and 16.7 ms for 19.2, 18.5 and 16.3 (the 16,384
  tokens' three pairs after the first): its time is the wait for what the queue was given before. The first pair's 40
  moves, with nothing before them in the queue: 1.4 ms and 1.5.
- **The large Q5_K product's limbs made once**, priced again on release 0.1.21's kernels (`KBENCH_PLACED="own;128,32,2,2/1+m"
  kbench mma placed $MUX 5`): 6.490 ms a layer at 2,048 positions for 6.629, 0.4% of a read. The fixed products of a
  layer: 5.715 us a position as the engine takes them.
- **The attention's scores by a thread a key** (`kbench attnscores DIR 5 each key1x256 ... key64x256`, new, on the long
  read's last piece as `kbench attn` takes it; into a buffer of 222.6 MB): a thread one key and its key head's eight
  query heads' sums, the queries at addresses the same in every thread (the driver reads them into scalar registers:
  44 registers a thread for the kernel's 217). With 1, 2, 4, 8, 16, 32 and 64 dimensions asked for at a time: 46 to 49,
  18 to 20, 13 to 14, 7.2 to 7.4, 7.0 to 7.4, 7.1 and 6.6 to 6.7 ms (the last with 122,661 of 55,655,936 words others than
  the kernel's), every other form with every word; the short runs' kernel, a thread a score: 11.3. The scores take 4.33
  ms inside the long piece's kernel. A position's two key heads read 4 MB of keys, 7 GB a layer of this piece: with more
  workgroups at work at once, fewer of those bytes are still in the card's caches when the next position asks for them.

### The bits

The gates of CONTRIBUTING.md on this section's build: UD-IQ4_XS `ccedd55e2892fec9` a token at a time and with `--batch
46`, UD-Q5_K_M `bca5f6ec7b18dfa3` with `--batch 46`. `cargo test`: 312 and 13 passed, 0 failed, 1 ignored. The pinned read
as above.

### Not done, not checked

- The other files, NVIDIA, Linux and reads past 100,000 positions with this build; the app's own first request after a
  start (it reads as `run`'s first, by the same code; not timed in the app).
- `KEYHOLE_RAM_FILL` where RAM has no room for every expert VRAM lacks (the larger files at a long context): it reads
  nothing there. Never waiting it reads nothing either, as a pick's stand-in follows from what RAM holds.
- The 0.65 ms a piece's layer of h′ copied to RAM at the link's rate; the n-gram rows' wait of a request's first piece
  (55 to 65 ms of the code prompt with all of the above).

## A mixer's up product and its output in one kernel, on the matrix units and off them (2026-12-20)

UD-IQ4_XS, the variables and the reads of the section before (`KEYHOLE_TUNED=0`). Each read is this section's build
against itself with `KEYHOLE_UP_FUSED=0`, which keeps the kernels as they were, in alternation in one rig job; every
speed is one run. The kernels alone:

```
$K uplong $MUX 5                                  # a piece of 2,048 positions: the two kernels and the two in one, 18 shapes
$K uplong $MUX 5 1x2x16g128 1x2x16g256            # the shapes named alone; KBENCH_UP_WHERE=1 says where words differ
KBENCH_COUNT=150 $K uplong $MUX 7 1x2x16g128      # a shorter piece (also 300 and 46)
```

**In short:**
- **What changed.** A layer has two mixers, and for a piece of a prompt each ends in three kernels: the low-rank step,
  the up product g = W_u a (8,192 rows of 256 weights, Q6_K in this file: a row for each of the four streams of each of
  2,048 elements), and `combine`, which makes the mixer's output of each element, h = (1/4) Σ_s n_s σ(g_s). For a piece
  of 2,048 positions g is 67 MB that one kernel writes and the next reads again. The product's kernel now makes the
  output itself: the threads that hold an element's four rows add its four streams as `combine` does, and g never
  leaves their registers. There are two such kernels. One is on the matrix units (`mma::placed::mixer`), for the pieces
  the units take, of 512 positions or more. The other is in the shader language (`kquant_reads::mixer_up`), for shorter
  pieces of 128 positions or more, and for every long piece where the units do not take the product.
- **The numbers are the same.** Each kernel writes every word that the product's kernel and `combine` write (4,194,304
  words of a piece, each of the two), the pinned read has the hash it had, and the gates print what they printed.
- **The reads.** The 16,384 tokens at 1,914.26 and 1,907.77 tok/s for 1,876.09 and 1,873.83; the long read at 1,898.55 and
  1,891.75 for 1,875.91 and 1,870.02; the app's configuration at 1,882.22, 1,875.88 and 1,858.55 for 1,844.13, 1,810.46
  and 1,810.72. Pieces of 150 and 300, the code prompt and writing as they were.
- **`KEYHOLE_UP_FUSED=0`**: the product's kernel and `combine`, as before.

### The two kernels

`kbench uplong` on `blk.20.hc_attn_up` (Q6_K, 8,192 x 256), a piece of 2,048 positions, the median of 5 rounds in
alternation; a read's 80 such products a position are the last column.

| | ms a piece | us a position of a read |
|---|---|---|
| off the units: the product (`q6k@256=1x2x16g128`), then `combine` | 0.803 | 31.36 |
| the product alone | 0.500 | 19.54 |
| `combine` alone | 0.308 | 12.03 |
| the two in one, `1x2x16g128` | 0.480 | 18.75 |
| on the units: the product (64 rows by 32 positions), then `combine` | 0.955 | 37.29 |
| the product alone | 0.617 | 24.09 |
| the two in one | 0.636 | 24.85 |

The shader's kernel is the read's product kernel of a thread a row (`kquant_reads::product`), with a thread's rows a
stream apart, so that a thread holds rows of one element. In `1x2x16g128` a thread takes two of an element's four rows
and 16 positions, as the product's does; the element's second thread puts its two gates of each position into workgroup
memory, and the first adds the four streams. The units' kernel is the placed kernel (`mma::placed::product`) with each
tile of 16 rows made of four elements' rows of the four streams: a thread of a subgroup holds the sums of rows 4 j + g
of a tile, which are then the four streams of its element, and it adds them where the product's kernel wrote them out.
A row's sums do not depend on the rows beside it in a tile, so they are the product's. The low-rank step keeps its own
kernel: its input would have to be made again by every thread.

The other shapes of the shader's kernel, ms a piece of 2,048 positions and the registers a thread takes: `1x2x16g256`
0.482 (183), `1x2x16` 0.533 (184), `1x2x16g128/exp` 0.507 (184), `1x2x16g128/ahead` 0.529 (203), `1x1x16g256` 0.508 (102),
`1x1x16g128` 0.535 (102), `1x1x32g128` 0.568 (162), `1x1x32g256` 0.586 (162), `1x4x8g128` 0.824 (230), `1x2x8g128` 0.854
(119), `1x4x8` 0.881 (230), `1x4x16g128` 0.881 (256), `1x2x8` 0.902 (119), `1x4x4` 1.253 (143), `1x4x4g128` 1.338 (144).
With all four rows of an element to a thread no workgroup memory is needed, but each weight then serves 8 positions
where it served 16, and the kernel takes longer than the two it stands in for.

Shorter pieces, ms (the median of 7 rounds):

| positions | off the units: the two | in one | on the units: the two | in one |
|---|---|---|---|---|
| 46 | 0.027 | 0.031 | 0.030 | 0.029 |
| 150 | 0.058 | 0.049 | 0.066 | 0.057 |
| 300 | 0.097 | 0.087 | 0.119 | 0.103 |

So the shader's kernel takes pieces of 128 positions or more (`qwen4/quants.rs` `MIXED_FROM`), and shorter ones keep
the two kernels.

A load takes the shader's kernel where its read shape for the product's rows is of a thread a row (AMD's cards' set;
NVIDIA's has four threads a row there, and keeps the two kernels), and the units' where the placed kernels take the
product. At the load each is run for 16 positions on the model's own matrix beside the product's kernel and `combine`
(`qwen4/open.rs` `fused_same`): a kernel that writes another word on a card or with a driver is left out, with a line
that says so.

### The bits

- `kbench uplong`: every word of the piece's output, 4,194,304, the two kernels', for each of the two kernels in one.
  The units' and the batch's products differ in 1,735,405 of those words, which is why `KEYHOLE_MMA_UP=0` is a switch.
- The sum of the four streams is written as four fused multiply-adds from zero, which is what the driver makes of
  `combine`'s `sum += gate * n`. Written as `combine` has it, the shader's kernel gave other words at the first
  position of every workgroup's positions, and only there, where a thread computes two or four of the gates itself:
  51,573 words in `1x2x16g128`, 271,644 in `1x4x8g128`, 543,998 in `1x4x4`, each a last bit; none where a thread
  computes one gate.
- The pinned read (the section before): `528bd5ccac503d7e` with this build, with `KEYHOLE_UP_FUSED=0`, and with main's
  engine; `8a6ed4b3c681ccc6` with `KEYHOLE_MMA_UP=0`, as before. The same read in pieces of 300 (`--batch 300`, where
  every piece takes the shader's kernel): `b7e12352d579a7dc` with this build, twice, and with `KEYHOLE_UP_FUSED=0`.
- The words of the 864 placed kernels a product can take (Qwen4-35B-A3B's nine products, six packings, four shapes,
  one and two stages of workgroup memory) are those of the code before: one hash of them all, pinned by a test
  (`mma::tests::placed_words_as_before`). A tune's entries are hashed from those words.
- The gates of CONTRIBUTING.md: UD-IQ4_XS `ccedd55e2892fec9` a token at a time and with `--batch 46`, UD-Q5_K_M
  `bca5f6ec7b18dfa3` with `--batch 46`. `cargo test`: 314 and 13 passed, 0 failed, 1 ignored; the new tests hold the
  shader's kernel to the two kernels' words in Q4_K, Q5_K, Q6_K and IQ4_XS, in eight shapes, for a run that ends inside
  a workgroup's positions and streams that end inside its elements.

### The reads

Kernel by kernel (`KEYHOLE_TIMES=3`), us a position of the layers up to their picks:

| | this build | `KEYHOLE_UP_FUSED=0` |
|---|---|---|
| the 16,384 tokens, all | 357.17 | 368.25 |
| its Q6_K products | 26.99 | 26.27 |
| its `combine` | none | 13.13 |
| the long read, all | 374.07 | 386.69 |
| its Q6_K products | 27.12 | 26.55 |
| its `combine` | none | 13.10 |

The reads, tok/s, in the order they ran:

| read | this build | `KEYHOLE_UP_FUSED=0` |
|---|---|---|
| 16,384 tokens (one job) | 1,914.26, 1,907.77 | 1,876.09, 1,873.83 |
| the long read (four jobs, a pair each) | 1,888.11, 1,876.81, 1,898.55, 1,891.75 | 1,871.44, 1,866.70, 1,875.91, 1,870.02 |
| the app's configuration (two jobs) | 1,882.22, 1,875.88, 1,858.55 | 1,844.13, 1,810.46, 1,810.72 |
| pieces of 300 | 1,077.48, 1,080.22 | 1,071.20, 1,080.02 |
| pieces of 150 | 939.35, 948.99, 948.07, 944.40 | 943.62, 946.25, 942.23, 939.27 |
| the code prompt | 949.69, 962.20 | 942.43, 1,016.41 |
| 3,000 tokens written after it | 268.28, 267.14 | 271.17, 267.17 |

The long read's last two pairs and the pieces of 150 are of the build as it is; the others of a build whose shader's
kernel took every piece past the short runs, which is the same for pieces of 128 positions and more. The long read
gains less than its kernels' 12.6 us a position would give (0.535 ms a token: 2.3%): 1.0% over the four pairs. With the
queue's parts timed (`KEYHOLE_TIMES=2 KEYHOLE_TIMELINE=20`) it has the whole of it: 1,899.47 tok/s for 1,852.06, the
layers up to their picks 0.3525 ms a token for 0.3656 and every other part of the queue the same to 0.2 us. What holds
the rest without the clocks was not found. It is not the price the balance of a piece's experts gives the GPU's layers
(`scratch_choice`), which is now 1.1 us a position above what they take: with `KEYHOLE_BALANCE_UP=0.0077` the long read
went at 1,906.69 and 1,898.80 tok/s for 1,909.00 and 1,895.95.

With `KEYHOLE_MMA_UP=0` (the bits then others, as the section before has it) the shader's kernel takes the long pieces
too: the 16,384 tokens at 1,928.30 tok/s for 1,906.81 with the units (a job's first two runs; its later three were
slower whatever they ran, 1,828.88, 1,780.02 and 1,780.91), the long read at 1,912.09 for 1,887.96.

### Not done, not checked

- NVIDIA's cards and Linux: no such kernel runs there yet. NVIDIA's read shape for these rows has four threads a row,
  and its matrix units take other kernels than the placed ones.
- The files whose mixers' up products are Q8_0 (UD-Q5_K_M, the 8-bit file): their long pieces keep the product's
  kernel on the units and `combine`. The placed kernel has Q8_0 too; a mixer's kernel of it was not built.
- The load's check on another card or driver: here both kernels pass it, so the line it prints where one fails has
  not been seen.
- A load with two sets of shapes (`engine tune`'s verdict) with these kernels.
- Reads past 100,000 positions, and the other files, with this build.
- The attention by tiles of positions that share their blocks' reads ("Where the attention's time goes", 2026-12-19) was
  priced again from that section's numbers and not built. With every position on the same 512 blocks the kernel took
  5.93 to 6.11 ms a layer of the piece for 7.15 to 7.33: 1.2 ms where no block is read twice. A tile of 8 neighbours
  reads 181 distinct blocks a position for 512, a tile of 4 251, so such a kernel leaves out a half to two thirds of the
  reads and could gain 0.6 to 0.8 ms of the 7.2 at most, before what the tile's own work costs; each position's
  queries are read as often as now, and those reads alone hold the scores at 3.75 to 3.97 ms of their 4.33 to 4.41.
  That is 3.5 to 4.7 us a token of 527 over the ten attention layers, for the largest rewrite left.

## Short pieces in the experts' form, and long pieces in f32 (2026-12-22)

Every file's fixed products and experts by expert had grown kernels of different speeds: a pair of UD-IQ4_XS's experts
ran at 10.6 T multiply-adds a second in kquant_many's form (2026-12-19), its largest fixed product at 5 T in a short piece
and at 6.5 to 7.2 T on the matrix units in a long one. This section gives most of a piece's products that form, takes the
K-quant experts of every file into it on AMD's cards, and lets a short piece's delta rule go as a short run's does.

The variables are those of "The four sections of 2026-12-19 together" (`KEYHOLE_TUNED=0`). "Before" is release 0.1.23's
engine (its kernels are 0.1.22's), "after" this section's build, one run each, alternating in one rig job. Both with
`KEYHOLE_TIMES=1`, as the app starts the engine; its line "waited for the n-gram layer's rows" is the drive's part of a
read, which moves from run to run (0.28 to 0.60 s of a long read here), so each speed is also given without it.

```
env $ENV KEYHOLE_TIMES=1 $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-long-16k.bin --tokens 2 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8              # 16,384 tokens; $MU5, $MU4 the same
env $ENV KEYHOLE_TIMES=1 $E run $MUX $C4/warm-wiki-1200.bin $C4/wiki-1200.bin --tokens 2 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --batch 150     # 1,200 tokens in pieces of 150
head -c 163840 $C/lead/p100k.bin > p40k.bin
env $ENV KEYHOLE_TIMES=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 $E run $MUX $C4/warm-wiki-1200.bin p40k.bin --tokens 2 --ctx 262144 --ram-gb 14 --head $HEAD4Q --draft 8   # 40,960 tokens, the app's configuration
```

**In short:**

| read | file | before, tok/s | after | before, without the drive's wait | after | |
|---|---|---|---|---|---|---|
| 1,200 tokens in pieces of 150 | UD-IQ4_XS | 915.65, 911.75 | 1,132.53, 1,093.34 | 921.2, 924.3 | 1,144.3, 1,149.0 | +24% |
| | UD-Q5_K_M | 803.85, 830.64 | 1,028.10, 1,029.32 | 812.3, 841.7 | 1,039.3, 1,045.6 | +26% |
| | UD-Q4_K_M | 856.14, 850.70 | 1,039.38, 1,043.62 | 866.5, 861.0 | 1,055.5, 1,057.9 | +22% |
| | GSQ-RCO Q3_K | 880.31, 902.54 | 1,076.35, 1,073.33 | 919.1, 915.3 | 1,095.3, 1,092.6 | +19% |
| 16,384 tokens | UD-IQ4_XS | 1,757.42, 1,708.10 | 1,934.00, 1,882.68 | 1,859.6, 1,830.9 | 2,067.5, 2,006.9 | +10% |
| | UD-Q5_K_M | 1,438.88, 1,457.78 | 1,756.08, 1,722.20 | 1,503.8, 1,531.5 | 1,848.9, 1,812.4 | +21% |
| | UD-Q4_K_M | 1,527.94, 1,610.36 | 1,990.60, 1,890.31 | 1,604.1, 1,654.9 | 2,085.1, 1,995.2 | +25% |
| | GSQ-RCO Q3_K | 1,876.69, 1,878.77 | 2,070.75, 2,069.81 | 1,934.0, 1,936.0 | 2,140.8, 2,139.1 | +11% |
| 40,960 tokens, the app's configuration | UD-IQ4_XS | 1,902.44, 1,892.00 | 2,092.44, 2,031.39 | 1,950.6, 1,938.2 | 2,125.7, 2,093.8 | +9% |
| 100,000 tokens at 131,072 | UD-IQ4_XS | 1,913.71, 1,906.14 | 2,062.88, 2,061.28 | 1,926.4, 1,918.7 | 2,077.7, 2,075.9 | +8% |

A chat's reads, with the replies written between them (`lab/readcycle.py`'s cycle, 24 reads after a first one of 40,000
tokens, on UD-IQ4_XS at the app's configuration; "A session's reads after its replies" has the commands), the mean of two
runs each, ms a read, whole and without the drive's wait:

| tokens read | before | after | without the drive's wait | |
|---|---|---|---|---|
| 43 | 83.3 | 76.9 | 82.5, 76.5 | -7% |
| 96 | 151.2 | 108.6 | 148.6, 107.3 | -28% |
| 330 | 318.1 | 252.3 | 303.4, 239.7 | -21% |
| 700 | 521.0 | 498.1 | 495.2, 477.2 | -4% |
| 2,048 | 1,331.3 | 1,250.2 | 1,242.0, 1,176.4 | -5% |
| 3,000 | 1,778.0 | 1,602.9 | 1,604.6, 1,486.2 | -7% |

Its replies of 300 tokens as before: 37.63 and 37.74 s in all for 37.75 and 38.03. The code prompt's reply of 900 tokens (`--ctx
32768`, drawn): 232.79 and 232.97 tok/s for 231.33 and 232.25.

- **Four changes**, below: the delta rule of a piece of 9 to 511 positions by the short runs' relay, in a better form; the
  K-quants' fixed products of a piece of 16 to 511 in the experts' form; the K-quant experts by expert in kquant_many's
  kernels for every file on AMD's cards, with a copy of the work for columns of few pairs; and the products of a long
  piece in f32 where that is faster than the matrix units, on RDNA3's cards.
- **The bits**: the first three write every word that the kernels before them wrote, so steps and pieces of up to 511
  positions keep their bits (the gates' hashes). A long piece's last bits move: they were the units', and are a step's
  now for the K-quants' products and sums of their own for Q8_0's. All 1,840 picks of the 46-token gates and the most
  likely token at 46 of 46 positions are the lab's with every product in the long pieces' kernels, KL about 1e-9 as before.

### The delta rule

A piece past a short run's 8 positions held a column's 128 rows of the state in one thread (`delta_chunks`), more than a
thread's registers: the driver put the rest aside. The relay of the short runs (128 threads a group, a group's rows of a
column in 32 registers, the sums handed from group to group) takes any run now, and has one relay a position where it had
two: a position's Sᵀq̂ and the next one's Sᵀk̂ both read the state the position leaves. Eight positions a chunk, their
norms side by side. `kbench deltat 11`, us a layer (the median of 11), every word the same in every form:

| positions | 1 | 2 | 4 | 5 | 8 | 16 | 75 | 150 | 511 |
|---|---|---|---|---|---|---|---|---|---|
| a piece's before (`chunks`) | 17.1 | 24.9 | 35.0 | 40.8 | 57.3 | 103.4 | 444.1 | 875.8 | 2,975.0 |
| a short run's before that (`runs`) | 12.2 | 18.7 | 27.8 | 32.3 | 46.2 | 83.3 | 359.6 | 709.2 | 2,414.2 |
| the relay, 4 groups | 8.5 | 11.6 | 13.6 | 14.9 | 17.7 | 28.2 | 107.0 | 204.2 | 680.0 |

With two relays a position, as steps and short runs had it, a run of 1, 2, 4, 5 and 8 took 8.8, 12.7, 16.2, 19.6 and 24.8
(another sitting). 2 and 8 groups are slower. On a K-quant file no kernel that runs puts registers aside any more (`kbench
isascan` over the kernels of a load), where `delta_chunks` had 44.8 MB of VRAM for it (`KEYHOLE_TIMES`, "VRAM made ahead"):
20 to 26 more experts stay in VRAM. Long pieces keep their chunks' kernels (`delta_chunk.rs`), which split the work over
the whole card. On other makers' cards a piece keeps `delta_chunks` until one is measured
(`KEYHOLE_RELAY_PIECES=1`: the relay on any card; `0`: on none).

### A short piece's fixed products

`kquant_many::dense`: a thread a row for 16 positions, a row's 32 sums in eight subgroups (kquant_many's head), each
position's input read once for a subgroup; a tile of rows takes all of the piece's columns of 16 positions one after
another, so that its weights are read again while the cache holds them; the last column ends at the piece's last
position, and every column's inputs lie at constant steps from its first. As a read's shape, `q5k@2048=1x1x16g512/w8/from16`
(kquant_reads.rs), on AMD's cards for the K-quants' and IQ4_XS's rows of 512 to 4,096 weights. `kbench reads MODEL 5
KIND=SHAPE ...`, us a position of a layer's products of the kind, weighted over pieces of 64 to 1,024:

| products | file | before | after |
|---|---|---|---|
| Q5_K, 2,048 a row | UD-IQ4_XS | 4.8 | 2.8 |
| Q6_K, 2,048 | UD-Q5_K_M | 5.1 (`2x2x8`; 5.4 as built) | 3.1 |
| Q4_K, 2,048 | UD-IQ2_XXS | 4.6 | 2.6 |
| IQ4_XS, 2,048 | GSQ-RCO-IQ2_S | 9.2 | 2.8 (`1x1x16g256/w4`) |
| Q4_K, 256 | UD-IQ2_XXS | 1.6 | 0.3 (`1x2x16g128`, Q6_K's shape there) |
| Q5_K, 512 | UD-Q2_K_XL | 0.4 | 0.1 |
| Q5_K, IQ4_XS and Q4_K, 4,096 | GSQ-RCO-IQ2_S | 1.8, 2.9, 1.7 | 1.3, 1.2, 1.1 |

### The experts by expert

On AMD's cards kquant_many's kernels took UD-IQ4_XS's experts and those of the files under 4 bits; the other K-quant
files' short pieces were slower with them (docs/negative-results.md, 2026-12-19: "why the two disagree was not found"),
and their long pieces went on the matrix units. Two things held them back:

- **Columns of few pairs.** A column of 16 pairs that holds two computes 16. In a piece of 75 positions an expert is
  picked some two times. A second copy of the kernel's work, for columns of up to three pairs, serves pieces of up to
  1,023 positions (`/alt3`, `kquant_many::LONG`).
- **A register the driver ran out of.** Q4_K's and Q5_K's inputs lie apart by the unit's place in its block of eight,
  which in 8 parts is the part's number alone. The driver took each pair's address with it out of the loop over the
  sums, 16 scalar registers more, and then had to put aside what it had read (`kbench isa`: 319 `v_readlane` for 35 in 4
  parts). The part's number joined with the loop's counter, through a zero the compiler cannot know, stays in the loop.

`kbench xmany MODEL 3 SHAPE ...` with the picks of layer 20 of a routing trace (`KBENCH_TRACE`), us a pair of gate, up, the
activation and down, every output the read's kernel's:

| file (gate and up, down) | positions | before | after |
|---|---|---|---|
| UD-Q5_K_M (Q5_K, Q6_K) | 48 / 150 / 1,024 | 0.935 / 0.697 / 0.603 | 0.764 / 0.460 / 0.335 |
| UD-Q4_K_M's layers 8 to 31 (Q4_K, Q5_K) | 48 / 150 / 1,024 | 0.883 / 0.662 / 0.581 | 0.608 / 0.402 / 0.312 |
| UD-IQ4_XS (IQ4_XS, Q4_K) | 38 / 75 / 150 / 300 | 0.765 / 0.562 / 0.420 / 0.367 | 0.658 / 0.467 / 0.379 / 0.333 |

(Before, for the first two: the read's kernels; for UD-IQ4_XS the same kernel without the copy.) With them a piece goes by
expert from 32 positions, and one of a pair's two from 24, where it went from 64: the 1,200 tokens on UD-IQ4_XS in pieces
of 48 (halves of 24) 695.58 tok/s for 663.14, in pieces of 64 848.49 for 729.82.

A long piece's K-quant experts leave the units on RDNA3's cards, and its balance prices a GPU pair at kquant_many's 0.4 us
as UD-IQ4_XS's did (`PAIR_MS`): the 16,384 tokens, this alone, at 1,721.90 and 1,710.98 tok/s for 1,532.86 and 1,521.11 on
UD-Q5_K_M (both orders), 1,841.93 for 1,616.79 on UD-Q4_K_M, 1,799.08 for 1,552.68 on UD-Q6_K_XL (18 GB for experts).

### A long piece's fixed products in f32

`mma/floats.rs`: on RDNA3's cards a product of a long piece (512 positions or more) takes `dense` or, in Q8_0, `dense_q8`
where that is faster than the units; a column of 16 positions then takes all the tiles of rows one after another (the
other way round for Q6_K). Q8_0 has the K-quants' order of sums there (32 of whole blocks, each weight its scale times its
code), not a step's. A mixer's up product has the mixer's output in its kernel (`mixer`), now also for the files whose up
products are Q8_0. `kbench mma forms MODEL 5`, T multiply-adds a second in pieces of 512, 1,024 and 2,048, the units in the
shapes the engine takes; the errors are the largest and mean distance from f64's sums over the sum of the terms' sizes:

| product | the units | in f32 | errors, the units | errors, in f32 |
|---|---|---|---|---|
| Q5_K, 12,288 x 2,048 (UD-IQ4_XS) | 6.9, 7.4, 7.6 | 9.6, 10.0, 9.7 | 1.01e-7, 1.52e-8 | 4.55e-8, 1.10e-8 |
| Q6_K, 12,288 x 2,048 (UD-Q5_K_M) | 6.5, 6.7, 6.5 | 8.2, 8.6, 8.7 | 7.52e-8, 1.20e-8 | 5.15e-8, 1.01e-8 |
| Q4_K, 12,288 x 2,048 (GSQ-RCO IQ2_S) | 6.7, 7.3, 7.6 | 10.3, 10.7, 10.6 | 1.02e-7, 1.62e-8 | 4.84e-8, 1.15e-8 |
| IQ4_XS, 12,288 x 2,048 (GSQ-RCO IQ2_S) | 7.1, 7.7, 7.7 | 10.4, 10.8, 10.9 | 5.49e-8, 9.09e-9 | 4.74e-8, 1.16e-8 |
| Q8_0, 8,192 x 2,048 | 7.7, 8.3, 8.1 | 9.7, 10.2, 10.3 | 7.09e-8, 8.58e-9 | 4.10e-8, 1.00e-8 |
| Q8_0, 2,048 x 512 | 7.5, 8.2, 8.5 | 9.5, 10.1, 9.9 | 7.18e-8, 9.86e-9 | 7.54e-8, 1.61e-8 |
| Q6_K, 8,192 x 256 (a mixer's up, UD-IQ4_XS) | 6.3, 6.4, 6.4 | 10.3, 10.6, 10.6 | 9.33e-8, 1.38e-8 | 1.32e-7, 2.29e-8 |
| Q8_0, 8,192 x 256 (a mixer's up, UD-Q5_K_M) | 7.5, 7.7, 7.7 | 11.8, 12.1, 12.0 | 7.78e-8, 1.05e-8 | 1.34e-7, 2.06e-8 |
| Q5_K, 2,048 x 4,096 (GSQ-RCO IQ2_S) | 6.4, 7.1, 7.3 | 8.3, 8.7, 8.7 | 1.17e-7, 1.60e-8 | 4.39e-8, 1.13e-8 |
| Q6_K, 2,048 x 4,096 (GSQ-RCO IQ2_S) | 6.0, 6.6, 6.7 | 6.6, 7.2, 8.2 | 7.32e-8, 1.17e-8 | 4.56e-8, 9.72e-9 |
| Q8_0, 2,048 x 4,096 | 6.3, 8.2, 8.2 | 6.9, 7.1, 7.5: the units keep it | 6.67e-8, 9.82e-9 | 6.18e-8, 1.14e-8 |
| Q8_0, 260 x 8,192 (a mixer's down) | 4.4, 5.5, 6.3 | 2.9, 3.3, 4.4: the units keep it | 4.23e-8, 8.78e-9 | 4.81e-8, 1.11e-8 |

All of UD-IQ4_XS's products of a layer: 4.8 us a position in pieces of 2,048 for the units' 5.8, each product in its faster way.
Kernel by kernel in the engine (`KEYHOLE_TIMES=3`, the 16,384 tokens, us a position of the layers up to their picks and the
shared expert): 316.85 in all, the Q5_K products 76.9, the two Q8_0 products left on the units 46.7 and 40.9, the attention
39.3, the attention layers' projection 19.3, the mixers' up products with their outputs 17.7, the delta rule 22.3. In the
middle of a long read a pair's layer takes 46.9 ms for 50.9, and the GPU's kernels fill 43.8 of them.

RDNA4's units make 2.6 times an RX 7900 GRE's int8 products ([rx9070xt.md](rx9070xt.md)) and an integrated GPU reads the
weights from the machine's RAM, so the choice goes by PCI device number: the RX 7600s, 7700 XT, 7800 XT and 7900s.
`KEYHOLE_MMA_FLOATS=0` puts every product and the experts back on the units, `=1` takes the f32 kernels on any AMD card
whose units the load knows.

### The bits

The gates of CONTRIBUTING.md and results/quants.md on this section's build, a token at a time and with `--batch 46`: every
one of the nineteen files of Qwen4-35B-A3B prints its hash of record (UD-IQ4_XS `ccedd55e2892fec9`, UD-Q5_K_M
`bca5f6ec7b18dfa3`, UD-Q4_K_M `60a33d67c58763ac`, the 8-bit file `e93550f604997915`, the IQ4_NL-experts file
`2aeeb9fab5c7f800`, the three XL files and the eleven under 4 bits as in quants.md), and Flash-Next `16771c64595339a2`.
`kbench rewrites delta`: the same bits, with `delta_relay_once` and `delta_replay`. `cargo test`: 326 and 13
passed, 0 failed, 1 ignored.

Every product and expert by expert of the 46 tokens in a long piece's kernels (`KEYHOLE_MMA_FROM=16 ... --batch 46 --long 1`):
all 1,840 picks the lab's, the same most likely token at 46 of 46, KL as at the default (-2.2e-9 to 1.3e-9):

| file | on the units (`KEYHOLE_MMA_FLOATS=0`) | in f32 |
|---|---|---|
| IQ4_NL experts | `1d9f9214cf99d95d` | `d4c1b3aaeb358355` |
| UD-IQ4_XS | `4bfc8bdcc1a1ae7e` | `8f8134b1e8640777` |
| UD-Q4_K_M | `70767f1bb25a9f1b` | `313cab5529024f77` |
| UD-Q5_K_M | `354251452ab99502` | `4571eb81cb520eb3` |
| the 8-bit file | `49b733641abe33a2` | `3b5addfe27f26683` |
| UD-IQ2_XXS | | `13947f0f16e99b7f` |
| UD-Q2_K_XL | | `55e4e1a4a0df39a7` |
| GSQ-RCO Q3_K | | `e19d2bbbced0b4a9` |
| GSQ-RCO IQ2_S | | `cf30b6e5f47383ef` |

The f32 kernels are held against the kernels they stand for on the GPU by a test (`mma/floats.rs`): a K-quant's rows
against a step's product, a mixer's kernel in one against its product and `combine`, word for word.

### Not done, not checked

- Any card but the RX 7900 GRE: the RX 7600s, 7700 XT and 7800 XT take the f32 kernels and AMD's other cards the short
  pieces' kernels unmeasured, as they took AMD's set before. A tune names none of the f32 forms; its search leaves those
  products out.
- NVIDIA's cards: nothing here runs there but the delta rule's relay in its new form for a step and a short run.
- The IQ4_NL-experts and 8-bit files' experts stay on the units (their K-quants' form would need a decode of IQ4_NL).
- Reads past 100,000 positions, Linux, and the app's own window with this build.

## A prompt's n-gram rows: held, asked for first, and before the experts that leave (2026-12-22)

Each token of a prompt asks the drive for 16 rows of the model's n-gram table, each on a page of its own. The line
"waited for the n-gram layer's rows" says how long a read stood still for them. UD-IQ4_XS at the app's settings
(`--ctx 262144 --ram-gb 14`) but for one: `run` reads in pieces of up to 2,048 positions, with 5,512 experts in VRAM,
and `serve`, and so the app, in pieces of up to 1,024, with 5,957. The reads are a cycle of `lab/readcycle.py` ("A
session's reads after its replies"): 8,000 tokens as one prompt, then three rounds of 2,048, 3,000, 700, 330, 96 and
43 tokens, each after a reply of 60 tokens written as the text has it.

```
python -I lab/readcycle.py make TOKENS OUT 8000 60 2048,3000,700,330,96,43 3
env $ENV KEYHOLE_TIMES=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 KEYHOLE_READS=@OUT/cycle-kinds.bin KEYHOLE_READS_WRITE=1 \
  $E run $MUX $C4/warm-wiki-1200.bin OUT/cycle.bin --tokens 2 --ctx 262144 --ram-gb 14 --head $HEAD4Q --draft 8
```

**What held a read up.** Not single slow reads: each took 0.2 to 0.35 ms with 64 under way at once, 250,000 to 276,000
a second, the drive's own rate. But a read's new keys take the VRAM of 20 to 40 experts, and those 34 to 68 MB came
back into RAM from the drive at the same moment, in some 200 reads of 2 to 6 ms each, though nobody waits for them:
from 700 tokens on that cost 15 to 25 ms.

**What was built**, each with a switch:

1. The rows read lately are held in RAM, 64 MB beside the experts' own (`KEYHOLE_ROWS_CACHE=MB`; `0`: none; `check`:
   held rows are read all the same and compared).
2. A read asks for its first run's rows as it begins, and the first of two pieces taken together does not wait for the
   second's (`KEYHOLE_ROWS_EARLY=0`: as before).
3. The experts that leave VRAM for the keys are read back once the drive has given the rows (`KEYHOLE_ROWS_FIRST=0`:
   as before). What RAM counts as held changes where it did.
4. No more reader threads are woken than there are reads.

Before and after, ms a read, the mean of three texts (in brackets each text's own), a rig job a text, the new engine
first in two of them. "Before" is the engine with the kernels of the section above:

| tokens read | before | after | | waiting for the rows, before | after |
|---|---|---|---|---|---|
| 3,000 | 1,603.5 (1,553.9, 1,699.7, 1,556.9) | 1,483.1 (1,460.8, 1,549.0, 1,439.4) | -7.5% | 191.6 | 90.5 |
| 2,048 | 1,185.3 (1,166.3, 1,257.7, 1,132.0) | 1,137.3 (1,120.0, 1,221.5, 1,070.4) | -4.1% | 131.6 | 84.0 |
| 700 | 477.8 (462.4, 510.9, 460.2) | 450.7 (435.8, 506.8, 409.6) | -5.7% | 61.4 | 33.1 |
| 330 | 271.0 (268.8, 286.2, 257.9) | 252.2 (260.0, 255.6, 241.1) | -6.9% | 29.4 | 11.6 |
| 96 | 111.3 | 110.2 | within the spread | 4.8 | 2.4 |
| 43 | 76.8 | 77.9 | within the spread | 2.1 | 2.6 |

- Of the rows a read of 2,048 tokens asks for, 54 to 66% come from the drive, for 73 to 82% before (an n-gram twice in
  a read was read once already).
- The third change alone took the wait of a read of 700 tokens from 26.3 to 8.5 ms, of 3,000 from 71.8 to 56.2 (one
  job).
- 16,384 tokens as a process's first read: 8,129.7 and 8,150.9 ms for 8,178.8 and 8,181.3 (+0.5%), since only its
  first pair waits.
- With every change of that day: 16,384 tokens at 2,103, 2,107 tok/s for 2,036, 2,038, 2,048 at 1,388, 1,303 for
  1,345, 1,204, 300 at 437, 450 for 455, 436 (two runs each, each a process's first read, by `run`).

Reads of 700 tokens and fewer are cut the same in the app, so those rows hold there as they are. The longer ones are
`run`'s: 2,048 tokens are one piece alone here and a pair of 1,024 in the app, 3,000 a pair of 2,048 and 952 here and
a pair of 1,024 with a piece of 952 alone there. No read past 700 tokens was compared before and after in pieces of
1,024. Served long reads waited 1.8% of their time for the rows (below), so they can gain 1% or so.

**What it is worth.** The wait was 1.5% of all the reading in 877 requests of the app's logs, and reading 13% of the
time they read and wrote. What a person sees of it is a tool's result read some hundredths of a second sooner.

**The bits.** The same rows, so the same values: UD-IQ4_XS `ccedd55e2892fec9` a token at a time and in batches of 4, 8
and 46; UD-Q5_K_M `bca5f6ec7b18dfa3`, the IQ4_NL-experts file `2aeeb9fab5c7f800`, the 8-bit file `e93550f604997915`
and GSQ-RCO Q3_K `4adf4dfd6a50d748` a token at a time and in a batch of 46. 8,830 tokens read and 16 written
(`--save`, a context of 32,768, 9 GB of VRAM) hash to `86f2815c4c62c98e` on both engines, and a cycle with
`KEYHOLE_ROWS_CACHE=check KEYHOLE_ROWS_EXTEND=check` found no difference. `cargo test`: 329 and 13 passed, none
failed.

**Not checked:** Linux and its readers; Flash-Next; NVIDIA's cards; contexts past 28,000 positions; how full the 64 MB
get in a long session (they hold some 116,000 n-grams, two a token); reads past 700 tokens before and after in pieces
of 1,024; a session in the app.

### A served long read beside `run`

The app's log of one long conversation, on the engine before this section's change: its ten reads of more than 2,048
tokens took 49.9 s for 88,263 tokens, 1,769 tok/s, where `run` reads such lengths at 2,040 to 2,060. Against `run` on
the first 20,000 tokens of a prompt of 100,000 at the app's settings:

| part | |
|---|---|
| the server's work, the checkpoints and the head between the pieces | 0.19 s of the 49.9, 0.4% |
| waiting for the n-gram rows | 0.92 s, 1.8% |
| pieces of 1,024 for 2,048 | some 4% |
| a pair of 1,024 through a layer | 27.0 ms for 24.0, some 12% |

(The parts were taken each by itself, and do not add up to the digit.)

**The last part is the CPU's.** In a layer of a piece it computed 771 pairs of an expert and a position over 72.8 of
RAM's experts, where `run` had 176 over 46.9, and the GPU waited 2.00 ms until the next layer for 0.25; the GPU's own
way to the picks was as long, 7.83 and 7.59 ms. Its part grows with the depth, 588 pairs a layer from position 3,894,
733 from 11,422, 846 from 58,388 and 914 from 89,711, while 980 experts left VRAM for the context's keys. But at
11,422 it was far above the 165 to 284 of `run`'s text between 8,300 and 25,000, so the depth is a part of it and not
all.

**It is not the replies between the reads.** `run --batch 1024`: 8,000 tokens read, then twice a reply of 300 tokens
written as the text has it and 8,192 tokens read, in two jobs in the orders a, c, b and a, b, c, b, a (the second job
wrote a last reply too, and read once in c):

| | the reads, tok/s: first job | second job | the reply after each, tok/s |
|---|---|---|---|
| a. as the engine is | 2,097, 2,085 | 2,071, 2,068, 2,059, 2,062 | 153.5, 148.3, 155.4, 146.2 |
| b. with `KEYHOLE_WRITTEN=0`, a piece's trades by its own picks alone | 2,027, 2,082 | 1,936, 2,049, 2,046, 2,008 | 146.2, 147.9, 149.4, 147.6 |
| c. the replies read and not written | 2,066, 2,068 | 2,102 | 151.2 |

A written reply before a read cost it nothing that shows (c 1.2% slower than a in one job, 1.8% faster in the other).
`KEYHOLE_WRITTEN=0` lost in both jobs: its reads 1.7 and 2.7% slower, its replies 2.0%, for 16 to 18 MB moved a layer
where a moved 0.1 to 0.9.

**Why the server's pieces stay at 1,024.** 20,000 tokens read and 500 drawn after them, one job, in the order 2,048,
1,024, 1,024, 2,048, and the last row:

| pieces of up to | experts in VRAM | the read, tok/s | the reply, tok/s |
|---|---|---|---|
| 2,048 | 5,511 | 2,038, 2,034 | 165.3, 171.9 |
| 1,024 | 5,957 | 1,950, 1,954 | 164.5, 160.7 |
| 1,024 with `KEYHOLE_LEND=2048` | 5,936 | 1,762 | 155.1 |

Longer pieces read a long prompt 4% faster, but their rows keep 446 experts out of VRAM; a read of 2,048 tokens goes
as one piece alone, 1,078.9 ms without the drive's wait for 949.0 as a pair of 1,024 (one job); and the server looks
for a client that has gone after each pair, every 1.9 s for 1.0. These replies do not show what the experts cost, two
runs each and 4 to 5% apart, and a whole conversation in pieces of 2,048 was not measured.

**Still open:** why the CPU computed so many more experts a layer in that conversation. The two texts are not the
same, and the conversation's tokens were not kept, so this says where the time goes and not why. `run` on a prompt
read past 80,000 positions would tell: 28 to 30 ms a layer for a pair there would put it on the experts that leave
VRAM for the keys. Replies longer than 300 tokens and reads past 25,000 positions were not tried in the three cases.
