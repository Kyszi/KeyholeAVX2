# Kernels for Q4_K and Q6_K

**Status:** kernels for ggml's Q4_K and Q6_K, the packings of the two Ornith-1.5 files, measured on 2026-11-28 and 2026-11-29: exactness, the order of the sums, speed against the memory's floor, and the interface. Its first part says no forward pass uses the kernels yet; the 35B's forward pass came after, in [ornith.md](archive/ornith.md) ("The engine on the 35B"). "The second pass" at the end corrects two figures of the first part (see its opening paragraph). Numbers of the day: [now.md](now.md).

Main sections: [In short](#in-short) · [Speed](#speed) · [The interface](#the-interface) · [The second pass](#the-second-pass-ornith-15-35b-a3bs-own-shapes)

2026-11-28. The two Ornith-1.5 files (architecture `qwen35moe`) hold every expert and every fixed
weight in ggml's K-quants Q4_K and Q6_K, two packings the engine did not read. This record says what
was built for them: their products on the CPU and on the GPU on one skeleton, exact in a stated
order; how a matrix lies in VRAM; the tests; the speed against the memory's floor; and the interface
a forward pass calls. No forward pass of either model uses them yet.

A second pass (2026-11-29, "The second pass" at the end) tuned them on Ornith-1.5-35B-A3B's own
shapes inside its forward pass: a short run's and a batch's products and the experts by expert. It
also corrects two figures of this first part: its experts' and small products' times were taken
after an idle card (they read 15 to 30% high), and "the arithmetic's pace" of a batch was the
cache's.

`MAIN`, `C`, `PYCPU`, `MORN` (Ornith-1.5-122B), `MORN35` (Ornith-1.5-35B-A3B) as in `results/README.md`; and `K=engine/target/release/kbench.exe`.

| | Ornith-1.5-122B (`$MORN`, 75.8 GB) | Ornith-1.5-35B-A3B (`$MORN35`, 21.7 GB) |
|---|---|---|
| width, expert's inner size | 3,072, 1,024 | 2,048, 512 |
| layers with experts (down in Q4_K, in Q6_K) | 49 (24, 25) | 41 (20, 21) |
| an expert, Q4_K down / Q6_K down | 5,308,416 / 6,119,424 bytes | 1,769,472 / 2,039,808 bytes |

(The counts are the file headers', as `kbench kq` prints them; they include each file's drafting
layer. 256 experts a layer, 8 used a token.)

## In short

- **Exact, in a stated order.** Every weight is ggml's f32 value: on 276 real rows of nine tensors
  of the 122B file the engine's weights are a numpy transliteration of ggml-quants.c's to the bit
  (`lab/kquants.py`). The CPU's AVX-512 kernel gives its scalar reference's bits on random blocks,
  edge cases and real rows; on both processors a batch gives each position the bits of the position
  alone; on the GPU a long batch computed by expert gives a run's bits. The GPU and the CPU agree to
  1e-5 of a row's largest value, as the engine's other formats do.
- **The CPU's experts are at RAM's rate.** An expert takes what a plain read of its bytes on 12
  threads takes: 85.6 to 86.9 µs for the 122B's 5.31 MB against 85.2 (Q4_K down), 97.7 to 100.1
  against 97.6 (Q6_K down); 28.4 to 30.3 µs for the 35B's 1.77 MB against 28.9, 32.9 to 34.2 against
  33.1. A call costs 8 to 24 µs beside its experts.
- **The GPU's experts in VRAM**: a layer's 8 picks for a step take 90.9 µs on the 122B with a Q4_K
  down and 100.9 with a Q6_K one, 467 and 485 GB/s against floors of 78.6 and 90.7 µs at 540 GB/s;
  the 35B's take 40.1 and 45.7 µs, 353 and 357 GB/s against 26.2 and 30.2 (its short rows leave
  threads idle; not changed here). For scale, Qwen3.8-Flash-Next's IQ4_NL experts read 435 GB/s.
  A long batch by expert runs at the arithmetic's pace, 2.2 T multiply-adds a second. A large dense
  product's step is at the floor (the output matrices at 541 and 544 GB/s).
- **A matrix takes in VRAM the bytes it takes in the file.** Q4_K's blocks are 144 bytes, whole words,
  and stay as stored; Q6_K's 210-byte blocks are split into 208 bytes of codes and scales and an
  array of the blocks' 2-byte scales. An expert in VRAM is the four sizes above, to the byte.
- **Not built here**: the forward pass (the store's experts of two sizes and two packings in one
  file, the router, the attention). What a forward pass calls, and what it does not have yet, is
  below ("The interface").

## The two formats, and why every weight is exact

Both are ggml's (`ggml-common.h`: `block_q4_K`, `block_q6_K`; `ggml-quants.c`:
`dequantize_row_q4_K`, `get_scale_min_k4`, `dequantize_row_q6_K`, read in llama.cpp b12675's
source). A row is a run of blocks of 256 weights.

- **Q4_K**, 144 bytes: an fp16 `d`, an fp16 `dmin`, 12 bytes of eight 6-bit scales and eight 6-bit
  minimums, 128 bytes of 4-bit codes. Chunk c of 64 weights is code bytes 32c to 32c + 31, the low
  nibbles its first 32 weights (sub-block 2c), the high nibbles the next 32 (sub-block 2c + 1).
  Weight = (d · scale) · code − (dmin · min).
- **Q6_K**, 210 bytes: 128 bytes of the codes' low 4 bits, 64 of their top 2 bits, 16 signed scales,
  an fp16 `d`. Weight j = (d · scale[j / 16]) · (code − 32).

d · scale is an 11-bit number times one of 6 or 8 bits, and times a code of 4 or 6 bits it stays within
f32's 24 bits: exact. The one rounding is Q4_K's subtraction of the minimum, once, as ggml's. The
kernels compute it as a fused multiply-subtract, whose product is exact, so the value is ggml's.

## One skeleton, two decode steps

**On the CPU** (`engine/src/kquants.rs`), the format is a trait, `Decode`: its block's size, the
block's 256 weights in plain Rust (`block`, the reference, which is ggml's code line for line), and
the same with AVX-512 (`head`: the block's 16 factors, d · scale and dmin · min of its sub-blocks or
d · scale of its 16 groups; `chunk::<C>`: weights 64C to 64C + 63 as four vectors of 16). Q4_K's codes
become floats by a lookup that reads the low four bits of each widened byte; Q6_K's 64 codes of a
chunk are put together as bytes (the nibbles and their two bits, less 32) and widened 16 at a time.
Written once and compiled for each format: the rows' loop with up to 8 vectors at once, each block
decoded once for all of them (`rows`); the scalar reference (`plain`); the reduction; the
checks and the dispatch on the batch's size (`many`); the threads, for a dense matrix (`matmul`) and
for an expert's three matrices (`experts_many`, the task list of `cpu.rs`'s experts). The format is
chosen once, at the top of a call, so the hot loop has no test of it.

**On the GPU** (`engine/src/kquant_kernels.rs`), the format is a WGSL text: `matrix` (vec4 of a
matrix), `struct Unit` and `unit` (what a unit of 32 weights needs: its 16 bytes of codes and its
two sub-blocks' or groups' factors), `weights` (the unit's i-th vec4 of weights, i = 0 to 7) and
`place` (the vec4 of the row's input it multiplies). Each kernel is one text that takes either:
`PRODUCT` (a dense matrix, a step's shape or a batch's, and by expert for a long batch), `EXPERTS_IN`
(gate, up and their activation for a run of positions) and `EXPERTS_OUT` (down and the weighted sum).

**What the skeleton does not take yet.** IQ4_NL, Q8_0 and MXFP4 would each be a `Decode` and a WGSL
step of 32-weight blocks; that is all a move would write. But their kernels apply a block's scale
after the block's dot product, where this skeleton multiplies decoded weights: on it their sums
would round otherwise, so a move would give the gates new hashes. They were not moved: their
kernels, packing and gates are as they were.

**Not used, and why.** The CPU has AVX512-VNNI and VBMI (`kbench kq` prints the CPU's extensions:
F, BW, DQ, VL, CD, VBMI, VBMI2, VNNI, BF16, IFMA, BITALG, VPOPCNTDQ, GFNI, VAES, VPCLMULQDQ). VNNI
multiplies 8-bit integers, which would round the activations to 8 bits, as llama.cpp does: not
lossless. VBMI's byte permutes are not needed: Q6_K's bits are put together by 16-bit shifts and
masks on 64 bytes at a time. The kernels use F, BW, F16C and FMA.

## The order of the sums

- **CPU**: a row's dot product is 16 partial sums; partial l takes w_j x_j for j = l, l + 16,
  l + 32, ... in that order, each by one fused multiply-add from zero; then l + (l + 8) for l < 8,
  l + (l + 4), l + (l + 2), l + (l + 1). The AVX-512 kernel and `gemv_plain` do exactly that (the
  reduction is written out, not left to `_mm512_reduce_add_ps`). A vector of a batch goes through the
  same operations, and the threads split rows only.
- **GPU**: 32 threads a row; thread k takes units k, k + 32, ...; each unit's 8 vec4 of weights go
  into the thread's sum by four fused multiply-adds each (x, y, z, w) in order; then the 32 sums by
  halving (16, 8, 4, 2, 1). Every kernel sums a row so, which is why a batch gives a step's bits and a
  long batch by expert gives a run's. Down's sum over a position's experts is one fused multiply-add
  per expert from zero, in the order of its picks: `qwen4_kernels::many_sum`'s on a long batch's
  pairs.

## What lies in VRAM

- **Q4_K**: as the file stores it. A block is 9 vec4: d and dmin, the 12 bytes of scales, 8 vec4 of
  codes; unit a of a block is its code vec4 1 + a.
- **Q6_K**: split by `pack`: every block's ql, qh and scales (13 vec4), then the blocks' d, eight to
  a vec4. `vram_bytes` rounds the d's up to 16 bytes; no matrix of the two files needs it.
- **An expert**: gate, up and down one after another (`Layout::new(cols, ff, packings)`: `gate`, the
  vec4 of gate and of up; `expert`, of the whole), packed by `pack_expert` and given back as the
  file stores it by `unpack_expert` (for an expert going back from VRAM to RAM).

## Tests

`cargo test --release --offline --manifest-path engine/Cargo.toml kquant`, 11 tests, on this PC's
CPU and GPU (11 passed; the whole suite 137, of which 126 were there before). With
`KEYHOLE_KQ_FIXTURE=$C/kq/fixture.bin` (`$PYCPU -I lab/kquants.py fixture $MORN $C/kq/fixture.bin`: 276
rows of nine tensors) the two tests of real rows check them; without it they say so and check
nothing.

| test | what it holds |
|---|---|
| `decodes_blocks_by_hand` | a block of each format made by hand (Q4_K's scales and minimums of 0 to 63, high bits used; Q6_K's scales −8 to 7, every 6-bit code) decodes to the weights its bits say |
| `the_fast_kernel_gives_the_reference_to_the_bit` | rows of 1, 2, 4, 8, 12 and 32 blocks of random codes, with zero, negative, subnormal and negative-zero d and dmin, all-zero and all-63 scales, Q6_K scales of −128, 0 and 127: AVX-512 and `gemv_plain` the same bits, and both within 1e-5 of the f64 sum of the decoded weights |
| `a_batch_gives_each_vector_its_own_bits` | 11 vectors (a pass of 8 and one of 3) by `gemv_many` and by `matmul` on the threads: each vector `gemv_plain`'s bits |
| `a_matrix_of_many_tasks_on_the_threads` | 300 rows in five tasks: the reference's bits |
| `experts_compute_their_three_products` | `experts_many` on three experts (Q4_K, Q6_K and Q4_K down) of 1, 2 and 3 inputs: each pair the bits of its three products and the activation one after another |
| `real_blocks_of_the_file` | the fixture's rows: the weights the lab's (numpy, as ggml) to the bit; AVX-512 the reference's bits; both within 1e-5 of the lab's f64 W x. "9 matrices, 276 rows, the same bits as the reference and the lab's weights" |
| `the_layout_in_vram_gives_the_file_back` | `pack` then `unpack` of both formats (13 blocks: the d's rounded up), and of an expert: every byte back; an expert of either model in VRAM is its bytes in the file |
| `every_kernel_compiles` | every kernel of both formats at the 122B's sizes |
| `dense_products_of_a_step_and_of_a_batch` | 37 rows of 512 to 1,024 for 11 positions: the batch's kernel (8 rows a half-workgroup, 4 positions) the step's bits; within 1e-5 of the CPU |
| `experts_for_a_run_alone_and_by_expert` | three experts of each kind (Q4_K, Q6_K down), 1,024 wide with experts of 512, for three positions picking 3, 2 and 1: within 1e-5 of the CPU's experts; each position alone the run's bits; the kernels with 1, 2 or 4 rows a workgroup the same bits; by expert (the long batch's path: gate, up, `many_act`, down, `many_sum`) the run's bits, activations included |
| `real_blocks_on_the_gpu` | the fixture's rows through the step's product: within 1e-5 of the CPU and of the lab |

The lab's own check: `$PYCPU -I lab/kquants.py selfcheck` ("Q4_K and Q6_K blocks decode as their bits
say", no model). Not tested: fp16 scales that are NaN or infinite (no file has them; the scalar
reference reads an infinite one where the AVX-512 conversion keeps a NaN).

## Speed

### The CPU's experts against RAM's rate

`$K kq $MORN 4 250 1` and `$K kq $MORN35 4 250 1` (one rig job each, about 40 s; `results/cache/kq/cpu-*.txt`):
4 GB of the file's experts of each packing of down in locked RAM as the store lays them out; a plain
read of all their bytes once in a random order on 12 threads (best of 3); then `experts_many` on calls
of 1 to 10 experts at random, one input each, the caller spinning 250 µs between two as a step's does
while the GPU computes; µs at the median of 150 calls of each size, a straight line fitted, three
times over.

| | expert | plain read | its floor | an expert, by the fit | a call | 8 experts | 10 experts |
|---|---|---|---|---|---|---|---|
| 122B, Q4_K down | 5,308,416 B | 62.3 GB/s | 85.2 µs | 85.6, 86.6, 86.9 | 10.3 to 21.2 µs | 688 to 696 µs | 890 to 897 |
| 122B, Q6_K down | 6,119,424 B | 62.7 GB/s | 97.6 µs | 97.7, 99.7, 100.1 | 9.5 to 24.1 µs | 783 to 811 µs | 1,014 to 1,019 |
| 35B, Q4_K down | 1,769,472 B | 61.3 GB/s | 28.9 µs | 28.4, 29.9, 30.3 | 7.6 to 23.1 µs | 244 to 249 µs | 312 to 330 |
| 35B, Q6_K down | 2,039,808 B | 61.6 GB/s | 33.1 µs | 32.9, 33.2, 34.2 | 10.8 to 15.4 µs | 270 to 291 µs | 338 to 358 |

For scale, the IQ4_NL expert of Qwen3.8-Flash-Next (2,764,800 bytes) takes 44.5 µs for a floor of
44.0 (`results/qwen-kernels.md`, the fifth pass). A token of the 122B whose 8 experts in each of 48
layers were all in RAM would spend some 35 ms on them, of the 35B's 40 layers some 10 ms; the
drafting layer is not counted.

### The GPU's experts in VRAM

`$K kqgpu $MORN` and `$K kqgpu $MORN35` (one rig job each, under 170 s; `results/cache/kq/gpu-*.txt`):
96 experts of one layer of each packing of down, as the file has them, in VRAM (170 to 590 MB, more
than twice the card's 64 MB cache); µs on the GPU's clock. A run is 12 layers' picks in one pass,
every expert once a run, so that the kernels run one after another as a token's do (timed one layer
at a time after an idle GPU, the same kernels read 15 to 30% slower at the median); best and median
of 20 runs. The floor is a layer's 8 experts' bytes at 540 GB/s, what a product of the engine gets
from this card's memory (`results/qwen-kernels.md`).

| a layer's 8 picks, a step | bytes | floor | as built (gate and up 1 row a workgroup, down 2): best, median | GB/s | gate and up at 2 rows: median |
|---|---|---|---|---|---|
| 122B, Q4_K down | 42.5 MB | 78.6 µs | 90.9, 91.1 µs | 467 | 95.4 |
| 122B, Q6_K down | 49.0 MB | 90.7 µs | 100.9, 101.3 µs | 485 | 105.7 to 106.0 |
| 35B, Q4_K down | 14.2 MB | 26.2 µs | 40.1, 40.1 µs | 353 | 42.0 to 42.1 |
| 35B, Q6_K down | 16.3 MB | 30.2 µs | 45.7, 45.8 µs | 357 | 48.4 to 48.5 |

(The last runs of `kqgpu`; the column "at 2 rows" from these and from the run before, where 2 rows
was the default.) For scale, Qwen3.8-Flash-Next's IQ4_NL experts in VRAM read 796 MB a token in 1.83
ms in its step, 435 GB/s (`results/qwen-kernels.md`, the first table: gate and up 1.13 ms, down
0.70). A token whose every pick were in VRAM would spend some 4.5 ms on the 122B's experts (48
layers) and 1.7 ms on the 35B's (40), the drafting layer not counted.

**Shapes tried for a step**, each the same bits as the kernels as built (checked in the run and by
the tests): gate and up at 1, 2 or 4 rows a workgroup, down at 1, 2 or 4, and gate and up asking for
two units of each row before using either. Gate and up at 1 row is 4 to 6% faster than at 2 by the
median in both runs of both files, which is why it was taken; the rest is not settled. The shapes
were timed one after another in a run, and in the last run of the 122B each was faster than the one
before (medians 95.4, 91.1, 86.8, 85.1 µs for its four shapes): a drift as large as the differences
sought. Down at 1 row was 1 to 5% slower than at 2 on all four kinds with gate and up at 2 rows,
and 5 to 9% faster on three of the four with gate and up at 1, timed last; asking two units ahead
was 3 to 6% faster than the kernels at 2 rows, about what 1 row gives. An A/B in alternation would
tell; it was not run. The 35B's experts stay at 65% of their floor: its rows of down have 16
units, so half of each row's 32 threads have none, and its gate and up give each thread 2 units of a
row; neither was changed here.

**Runs of 2 to 8 positions** (each position its own 8 picks, the first position's those of the
layer's window, the others' at random among the 96; the kernels as built; every expert read by
each position that picks it, which the card's cache partly serves; best of 20):

| µs a layer | 1 | 2 | 4 | 8 positions |
|---|---|---|---|---|
| 122B, Q4_K down | 90.9 | 149.5 | 284.2 | 531.9 |
| 122B, Q6_K down | 100.9 | 174.5 | 327.8 | 617.7 |
| 35B, Q4_K down | 40.1 | 47.9 | 86.8 | 162.7 |
| 35B, Q6_K down | 45.7 | 56.8 | 101.4 | 193.4 |

**A long batch by expert** (256 positions of 8 picks among the 96: 2,048 pairs, 296 columns of up to
8 pairs; gate, up, `many_act`, down, `many_sum`): 8,678 µs a layer for the 122B with a Q4_K down and
8,156 with a Q6_K one (33.9 and 31.9 µs a position), 2,656 and 2,593 for the 35B (10.4 and 10.1);
earlier runs gave 2 to 6% more. That is the arithmetic's pace, not the memory's: the 122B's pair is
9.4 million multiply-adds and takes 4.2 µs, 2.2 T a second; Qwen3.8-Flash-Next's IQ4_NL pair of 4.9
million takes 2.9 µs (`qwen4_kernels::experts_many`), 1.7 T a second. Columns of up to 4 pairs (8 rows
a half-workgroup) made twice the columns and took 27% longer on the 35B (3,554 µs for 2,804), so the
by-expert kernel keeps 4 rows and 8 pairs (`RE`, `TE`) where a dense batch takes 8 and 4.

### The GPU's dense products

Every shape and packing of the files' matrices but the embedding, each in copies filling 256 MB (or
once, if larger) and a run the product over all copies in one pass; a step and a batch of 64
positions (8 rows a half-workgroup, 4 positions a workgroup: the matrix read once for every 4).

| matrix | packing, rows x cols | MB | floor | a step | GB/s | 64 positions | a position |
|---|---|---|---|---|---|---|---|
| 122B `output` | Q6_K 248,320 x 3,072 | 625.8 | 1,158.8 µs | 1,157.6 µs | 541 | 13,061 µs | 204 µs |
| 122B `attn_q` | Q4_K 16,384 x 3,072 | 28.3 | 52.4 | 56.2 | 503 | 827 | 12.9 |
| 122B `attn_qkv` | Q6_K 12,288 x 3,072 | 31.0 | 57.3 | 61.0 | 508 | 647 | 10.1 |
| 122B `attn_qkv` | Q4_K 12,288 x 3,072 | 21.2 | 39.3 | 43.3 | 490 | 636 | 9.9 |
| 122B `attn_gate` | Q4_K 8,192 x 3,072 | 14.2 | 26.2 | 31.1 | 455 | 408 | 6.4 |
| 122B `ssm_out` | Q4_K 3,072 x 8,192 | 14.2 | 26.2 | 34.0 | 417 | 429 | 6.7 |
| 122B `nextn.eh_proj` | Q4_K 3,072 x 6,144 | 10.6 | 19.7 | 24.8 | 428 | 320 | 5.0 |
| 122B `ffn_down_shexp` | Q6_K 3,072 x 1,024 | 2.6 | 4.8 | 8.2 | 316 | 60 | 0.9 |
| 122B `ffn_gate_shexp` | Q4_K 1,024 x 3,072 | 1.8 | 3.3 | 6.5 | 274 | 61 | 1.0 |
| 122B `attn_v` | Q6_K 512 x 3,072 | 1.3 | 2.4 | 5.6 | 231 | 37 | 0.6 |
| 122B `attn_k` | Q4_K 512 x 3,072 | 0.9 | 1.6 | 5.0 | 178 | 39 | 0.6 |
| 122B `ssm_alpha` | Q4_K 64 x 3,072 | 0.1 | 0.2 | 2.4 | 46 | 34 | 0.5 |
| 35B `output` | Q6_K 248,320 x 2,048 | 417.2 | 772.6 | 767.0 | 544 | 8,812 | 138 |
| 35B `attn_qkv` | Q6_K 8,192 x 2,048 | 13.8 | 25.5 | 29.6 | 465 | 293 | 4.6 |
| 35B `attn_q` | Q4_K 8,192 x 2,048 | 9.4 | 17.5 | 22.1 | 426 | 287 | 4.5 |
| 35B `attn_gate`, `ssm_out` | Q4_K 4,096 x 2,048, 2,048 x 4,096 | 4.7 | 8.7 | 13.2, 13.1 | 358, 361 | 145, 147 | 2.3 |
| 35B shared expert, `attn_v` | 0.6 to 0.9 MB | | 1.1 to 1.6 | 3.2 to 4.5 | 150 to 190 | 26 to 39 | 0.4 to 0.6 |

(The run before the last, with the same dense kernels; the last, in `results/cache/kq/gpu-*.txt`,
gave every step within 1% of these and every batch within 5%, `ssm_alpha`'s aside: 21 µs for 34.)
A large matrix's step is at the floor (the output matrices 541 and 544 GB/s) and a matrix of 10 to 30
MB within 7 to 30% of it. Below 3 MB a step takes 2 to 8 µs whatever its bytes: too few workgroups to
hide a load's wait. The batch's shape was chosen on two matrices of each file, 64 positions, every
shape the step's bits (µs, best of 20):

| shape (rows a half-workgroup x positions) | 1x8 | 2x8 | 4x8 | 8x4 | 2x16 | 1x32 | 4x4 |
|---|---|---|---|---|---|---|---|
| 122B `attn_gate`, Q4_K | 1,683 | 920 | 555 | **412** | 1,370 | 2,803 | 419 |
| 122B `attn_qkv`, Q6_K | 2,432 | 1,333 | 773 | **649** | 1,403 | 2,713 | 717 |
| 35B `attn_qkv`, Q6_K | 845 | 526 | 317 | 308 | 556 | 1,044 | **288** |
| 35B `attn_q`, Q4_K | 845 | 533 | 335 | 287 | 691 | 1,376 | **244** |

8x4 is taken: within 8 to 18% of 4x4 on the 35B, 2% faster and 10% faster on the 122B, and 16 to
26% faster than 4x8 on both.

## The interface

For the forward pass. Every size comes from the caller: rows of any multiple of 256 weights.

**CPU** (`engine/src/kquants.rs`):

| call | takes | gives |
|---|---|---|
| `Kq::of(ggml type)` | 12 (Q4_K) or 14 (Q6_K) | the packing; `row_bytes(cols)`, `block_bytes()` |
| `kq.dequantize(row, out)` | a row (or rows) as the file stores them | its weights, ggml's f32 values: the embedding's row of a token |
| `kq.gemv(w, x, y)`, `kq.gemv_many(w, xs, ys)` | y.len() rows as stored; x of their width | y = W x, for up to any number of vectors, W read once for every 8; each vector the bits of one alone |
| `kq.gemv_plain(w, x, y)` | the same | the scalar reference, the same bits (and the fallback without AVX-512) |
| `kq.matmul(w, xs, ys)` | the same | `gemv_many` on the engine's threads (`cpu::run`), 64 rows a task |
| `experts_many(cols, ff, jobs, x, work)` | `Expert { matrices: [(gate, Kq), (up, Kq), (down, Kq)], rows }` each as stored (gate and up ff rows of cols, down cols rows of ff), x [row][cols] | `work.out` [pair][cols]: down(silu(gate x) · up x) per (expert, input) pair, in the order of `jobs` |

**GPU** (`engine/src/kquant_kernels.rs`; buffers of f32 unless said):

| call | bindings, in order | constants | dispatch |
|---|---|---|---|
| `product(kq, 1, 1)`, `product(kq, RB, TB)`: a dense matrix, a step's or a batch's | `Pos` (`qwen4_kernels::pos`), the matrix as `pack` lays it out, x [position][cols], y [position][rows] | ROWS, BLOCKS (cols / 256) | `product_groups(rows, count, r, t)` |
| `experts_in(kq of gate and up)`: a run of positions | one `Routed` a position (`kernels::routed`: up to 12 slots and weights), the layer's experts (`pack_expert`, one after another), x [position][cols], act [position][12][ff] | `Layout::constants(cols, ff)`: COLS, FF, GATE, EXPERT | (ff / ROWS_IN, used, count) |
| `experts_out(kq of down)` | the Routed, the layer's experts, act, mix [position][cols] | the same | (cols / ROWS_OUT, count) |
| `experts_many(kq)`: a long batch by expert | columns (vec4: the expert's first vec4, the column's first pair, its pairs, 0), the layer's experts, x, y [pair][rows], xrow [pair] | ROWS, BLOCKS, AT (0 gate, `layout.gate` up, twice that down) | `product_groups(rows, columns, RE, 1)`, columns of up to TE pairs; then `qwen4_kernels::many_act` (gate and up) and `many_sum` (down's rows into mix) |

Packing: `vram_bytes(kq, rows, cols)`, `pack`, `unpack`; `Layout::new(cols, ff, [Kq; 3])` with
`gate`, `expert` (in vec4) and `bytes()`; `pack_expert(matrices, cols, ff, dst)` and
`unpack_expert(src, kinds, cols, ff, dst)`. Gate and up must have one packing (both files' are
Q4_K); down may have either, so a layer's experts have one layout and one pair of kernels (`experts_out`
compiled for the layer's down).

**Not covered**, of the files' tensors:
- The F32 tensors (norms, the router `ffn_gate_inp`, the small state tensors): not K-quants; the
  engine's f32 product (`qwen4_kernels::f32s`) is of that kind.
- The embedding (`token_embd`, Q4_K): read a row at a time, by `dequantize` of the token's row (1,728
  bytes at the 122B's width); nothing multiplies it.
- The output matrix's rows one at a time (a short list of candidates): the dense product computes all
  248,320 rows; a product of chosen rows is not written.
- The store (`store.rs`) knows experts of one packing and one size a file; these files have two of
  each, by layer. `gguf.rs`'s `Tensor::bytes` does not know Q4_K or Q6_K (the kernels and kbench
  compute bytes themselves). The 3-bit form of `--small-ram` is IQ4_NL's and MXFP4's only.
- The GPU's step products do not ask for loads ahead as `qwen4_kernels`'s `step_walk` does: a step
  on a matrix under 3 MB takes 2 to 8 µs whatever its bytes, where asking ahead halved the time of
  the IQ4_NL and Q8_0 products of few rows. Not tried here.

## The engine's gates, run once on this work

Nothing of the engine's existing kernels, packings or paths changed (two new modules, kbench, the
lab). The gates as `results/README.md` gives them, one rig job each:

| gate | measured |
|---|---|
| `cargo test` | 137 passed (126 before, 11 new) |
| `verify $MFLASH ... model-check-qwen.bin --vram-gb 9 --still` | 3,255 experts in VRAM; all 2,208 picks the same; KL 1.3e-9; `f6619eb5c28cdb77` |
| the budget-of-8 file, `--top-k 8 --still` | all 2,352 picks the same; KL -4.3e-9; `0887f49479e0968f` |
| `back ... --at 40` | the same bits at 9 of 9 rows; `2ccb92608d152a86` |
| gpt-oss-20b, all experts in VRAM, and on the CPU | all 3,840 picks the same, KL 2.4e-7; `c1c4771a51453915`, `d8bafb6830d244c0` |
| gpt-oss-120b, `--still` | all 864 picks the same, KL 3.2e-7; `9a9fa6ab5cf22dd9` |

## Not done, not checked

- No forward pass, so no model-level gate and no tok/s: the kernels are checked against the CPU, the
  lab's numpy and their own other kernels, not against a run of the model.
- No control was run.
- The GPU's kernels were timed with nothing else on the GPU; the CPU's with the rig to themselves.
- The experts on the CPU for a batch (`experts_many` with more than one input an expert) are tested
  for their bits but not timed.

# The second pass: Ornith-1.5-35B-A3B's own shapes

2026-11-29. The 35B runs on the default model's path (`results/archive/ornith.md`), and what is its own is
these kernels, written once for any size and first timed mostly on the 122B's shapes. This pass took
them on the 35B's real shapes: a step's VRAM experts and dense products, a short run's products, a
batch's, and the experts by expert. Every kernel gives the bits it gave: each row's 32 thread-sums of
units k, k + 32, ... by fused multiply-adds in their order, halved 16, 8, 4, 2, 1, a sum with no unit
0.0 and added; each position of a run or a batch what it gets alone. The commands are kbench's on
`$MORN35` (`K` as above), one rig job each, the card warmed up by an untimed run in the same
submission and every candidate timed in turn, round after round (`alternation`, kq.rs).

## In short

- **A step's kernels run at the memory's rate, plus what a dispatch costs.** Out of the card's cache
  and with its clock up, every product of a step takes about 2.0 µs plus its bytes at 532 to 536
  GB/s: `attn_gate` (4.72 MB) 10.9 µs, `attn_q` (9.44 MB) 19.6, `attn_qkv` (13.76 MB) 27.9, the
  shared expert's gate (0.59 MB) 2.9, `ssm_alpha` (0.04 MB) 2.3. The 2 µs is the dispatch after a
  barrier, not the kernel: below 3 MB a product costs it whatever its bytes. The first part's figures
  (`attn_qkv` 29.6, a layer's 8 picks 40.1 and 45.7 µs: 65% of the floor) were timed after an idle
  card. Its VRAM experts take a layer's 8 picks in 33.1 µs with a Q4_K down and 38.1 with a Q6_K one,
  for floors of 26.2 and 30.2; gate and up are on the line, down was 2 µs above it. Two changes in
  down: every pick's slot read before its loop (with a Q4_K down 33.1 → 32.6 µs), and a Q6_K down of
  rows of 16 units on 8 threads a row (38.1 → 37.4). In the engine (`results/archive/ornith.md`, the two in
  turn in one job) a written token's shared and VRAM experts went 1.93 → 1.91 ms on the GPU's clock
  and its 7.49 ms to 7.48; a piece's, position by position, 25.3 → 23.4 ms a layer.
- **A short run's products** computed 8 positions whatever the run's length. A shape for 2, 4 and 8
  positions by matrix (`run_shape`) takes a token's products from 7.15, 7.52, 7.63 and 8.11 ms for
  runs of 2, 3, 4 and 8 to 3.03, 3.53, 3.60 and 4.62. In the engine a pass of 2 positions went 13.38
  → 10.23 ms, of 4 15.94 → 13.15, a step 7.03 and 6.97.
- **A batch was not at the arithmetic's pace but at the cache's.** The card does 15.3 T fused
  multiply-adds a second in registers; the engine's batch kernel (4 rows a half-workgroup by 8
  positions) did 1.3 to 1.7 on 1,354 positions, because each tile of rows read every position's input
  again from beyond the L2. Taken in blocks of workgroups whose weights and inputs fit the L2
  (`product_blocked`), the same kernel does 4.3 to 5.4. A piece of 1,354 positions: the layers'
  products 1,032 → 407 ms (kbench), the GPU's part 1.71 → 1.05 ms a position, the code prompt of
  record read at 397.73 → 526.09 tok/s (the engine, two executables in turn in one job).
- **The experts by expert**, in the same blocks: a piece's 10,832 pairs, 15.67 → 11.56 ms a layer.
- **What is left of a step** above its bytes is mostly dispatches: 552 a token, some 2 µs each. The
  VRAM experts and the shared expert are five a layer; fused into two they would save some 5 µs a
  layer, 0.2 ms a token (computed from these numbers, not built: it changes the forward pass's jobs).

## A step's VRAM experts

`$K kqstep $MORN35 21 experts` (`results/cache/kq35/step7.txt`): a layer's 256 experts in VRAM (453 or
522 MB, eight times the card's 64 MB cache), 32 layers' picks of 8 in a shuffled order, a run the first
16 untimed and the last 16 timed; µs a layer at the median of 21 rounds, each the best of 3. The
floor is the bytes at 540 GB/s.

| a layer's 8 picks | floor | before | after |
|---|---|---|---|
| gate and up (9.4 MB) | 17.5 | 19.8 | 19.8 (as built) |
| down, Q4_K (4.7 MB) | 8.7 | 13.0 | 12.4: every pick's slot read before the loop |
| down, Q6_K (6.9 MB) | 12.7 | 18.6 | 17.4: 8 threads a row (`experts_out_sized`) |
| both in the step's order, Q4_K down | 26.2 | 33.1 | 32.6 |
| both in the step's order, Q6_K down | 30.2 | 38.1 | 37.4 |

The shapes (`Shape`: threads a row, rows a group), every one the bits of the kernel as built:

| µs a layer | 32x1 | 32x2 | 16x1 | 16x2 | 8x1 | 8x2 | 4x1 or 4x2 |
|---|---|---|---|---|---|---|---|
| gate and up (as built 19.8) | 20.0 | 20.7 | 21.6 | 21.0 | 24.3 | 23.1 | 26.0 |
| down, Q4_K (as built 12.4) | | | 13.6 | 14.5 | 13.4 | 15.6 | 16.8 |
| down, Q6_K (as built 18.6) | | | 18.5 | 20.3 | 17.4 | 19.5 | 21.7 |

(Down at 16 rows of 4 and at 8 of 4: 15.4 and 18.7 µs with a Q4_K down, 20.9 and 22.4 with a Q6_K
one.) More threads to a unit or more units to a thread do not help gate and up: they are on the line.
What the parts of down cost, from a run of kqstep with them cut out of the kernel as it was
(`step4.txt`; the cuts, which do not give the bits, are not kept in kbench): without its halving
12.3 µs for 13.0, without loads of its input 13.9, with a quarter of its decoding and neither 10.8;
at 1 and 4 rows a workgroup 13.9 and 20.7. So down is its memory's
time, and most of it waits: 1,024 workgroups, all resident at once, each asking for a pick after the
pick before was in.

**Two things that do not keep the bits, and one that cost speed.** A thread that holds two sums of a
row (16 threads a row or fewer) must not add them in its registers: the driver's compiler folds such
an add into the fused multiply-add that made one of them, and the row's bits change (seen on every
such shape in the first run). Every sum goes through workgroup memory and is halved there. And each
thread's sums in a column of their own (`parts[(row * S + sum) * 64 + lane]`): with a row's 32 sums
side by side, four to eight groups' threads hit one bank, and the shaped kernels ran 1 to 2 µs slower.

### On an NVIDIA card: fewer threads a row

`kbench kqstep $MUX 21 experts` on an RTX 3070 Laptop GPU (8 GB, Ampere; its reads 391 GB/s in every
shape of `kbench mem`), round 2 of a run of two (round 1 was up to 7% slower; a second run gave the same
within 3%), against the RX 7900 GRE's; µs a layer, each floor the bytes at the card's own reads:

| µs a layer, UD-IQ4_XS | RTX 3070 Laptop GPU | its floor | RX 7900 GRE | its floor |
|---|---:|---:|---:|---:|
| gate and up, as built | 88.0 | 22.8 | 27.3 | 15.7 |
| gate and up, 4x1 | 47.9 | | 46.2 | |
| down (Q4_K), as built | 41.4 | 12.0 | 12.4 | 8.3 |
| down (Q4_K), 16x1 | 30.3 | | 13.4 | |
| the 8 picks in the step's order, as built | 131.9 | 34.8 | 40.1 | 24.0 |
| the 8 picks, 4x1 and 16x1 | 79.7 | | | |

Every shape gave the bits of the kernel as built on both cards. The NVIDIA card is fastest with fewer
threads a row where this card is fastest with 32. IQ4_XS's levels in a constant array
(`KEYHOLE_XS_LEVELS=0`) took 199 µs for gate and up in every shape there, so the table in workgroup
memory stays on both. The load now takes 4 threads a row for gate and up and 16 for down on NVIDIA's
cards (`kquant_kernels::fewer_threads`; a Q6_K down of 16 units keeps its 8), and AMD's keep the
kernels as built; `kqstep` times the load's choice beside the rest. `KEYHOLE_KQ_SHAPE=0` keeps the
kernels as built on every card, and `=1` takes the shapes on every card. On the RTX 3070 Laptop GPU the
load's choice took 47.6 µs for gate and up, 30.1 for down and 77.9 for the 8 picks (as built 87.6, 40.5
and 128.4), the same bits. With `=1` on the RX 7900 GRE,
the gates of unsloth's files (CONTRIBUTING.md, "The gates") printed their hashes, all 1,840 picks the
same: UD-IQ4_XS `ccedd55e2892fec9` a token at a time, in runs of 4 and as a batch of 46; UD-Q4_K_M
`60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL
`5cf04e8ebdc5db2d` and UD-Q6_K_XL `0327825f23a1ce3d` a token at a time. Not run: a writing run on an
NVIDIA card with the shapes, the other packings' gate and up timed on one, and Ada (the RTX 4070 of
[rtx4070.md](rtx4070.md)).

### By card and packing: each input read once for several rows (2026-12-17)

In the kernels above every row's threads read the row's input for themselves. `engine/src/kquant_wide.rs` has the same sums
with each input read once for `ROWS` rows that a thread computes side by side (of gate and as many of up at once); a shape is
`THREADSxROWS`, with `gN` threads a workgroup where that is not 64, and `/gather` where one thread adds up a row's 32 sums after
one barrier, not all of them by halves. `kbench kqwide MODEL [ROUNDS]` times 46
shapes beside the kernels as built and ends with the fastest pair as `KEYHOLE_KQ_SHAPE`. Gate and up, and down, of a
layer's 8 picks, read cold, µs a layer at the median of 7 rounds, UD-IQ4_XS:

| | RTX 3090, 1 position | 8 positions |
|---|---:|---:|
| gate and up, as built | 41.6 | 328.7 |
| gate and up, fewer threads (the section above) | 27.0 | 173.3 |
| gate and up, 32x4/gather | 18.4 | 100.4 |
| down, as built | 23.2 | 134.9 |
| down, fewer threads | 16.4 | 97.5 |
| down, 16x2 | 12.0 | 64.4 |

On the RX 7900 GRE the best shape differs by packing. 9 rounds on each of unsloth's files; gate and up as built, then in
32x1g32 (one read for a row of gate and the same row of up, 32 threads a workgroup):

| gate and up, µs a layer | 1 position | 8 positions |
|---|---:|---:|
| IQ4_XS | 29.1 to 21.0 | 159 to 148 |
| Q5_K | 25.8 to 26.0 | 240 to 194 |
| Q4_K | 21.6 to 22.3 | 152 to 160 |
| Q6_K | 29.2 to 30.1 | not faster |

Down in 16x2 is faster than as built or level with it in every packing there. So the load chooses by card and packing
(`kquant_wide::shape`): NVIDIA's cards take 32x4/gather and 16x2; AMD's take 32x1g32 for gate and up in IQ4_XS and Q5_K, the
kernel as built for them in Q4_K and Q6_K, and 16x2 for down; other cards keep the kernels as built. `KEYHOLE_KQ_SHAPE=0` keeps
those everywhere, `=1` takes the fewer threads of the section above, and two shapes (`32x4/gather+16x2`) name others. The load
says which it took.

A reply of 1,500 tokens written on the RX 7900 GRE (the code prompt, 32,768 positions, 14 GB for experts in RAM), the kernels
as built and the load's choice in the order A, B, B, A, the same tokens each time; tokens a second, the mean of two runs:

| File | as built | the load's choice |
|---|---:|---:|
| UD-IQ4_XS | 224.0 | 228.6 |
| UD-Q5_K_M | 197.2 | 202.0 |
| UD-Q4_K_M | 250.2 | 253.9 |

The gates of all six of unsloth's files print their hashes with the load's choice on this card and with NVIDIA's
(`KEYHOLE_KQ_SHAPE=32x4/gather+16x2`), a token at a time and in runs of 4, all 1,840 picks the same.

## A step's dense products

`$K kqstep $MORN35 11` (`step5.txt`): each matrix of the file's in copies filling 256 MB, a run over
every copy after one untimed. µs a matrix, the median of 11 rounds; as built (32 threads a row, one
row a half) and the shapes, every one its bits.

| matrix | MB | floor | as built | fastest shape |
|---|---|---|---|---|
| `attn_qkv` Q6_K 8,192 x 2,048 | 13.76 | 25.5 | 27.9 | as built (32x2 28.3) |
| `attn_q` Q4_K 8,192 x 2,048 | 9.44 | 17.5 | 19.6 | as built (32x1 20.1) |
| `attn_gate` Q4_K 4,096 x 2,048 | 4.72 | 8.7 | 10.9 | as built (32x1 11.7) |
| `ssm_out` Q4_K 2,048 x 4,096 | 4.72 | 8.7 | 11.1 | 32x2 10.9 |
| `ffn_down_shexp` Q6_K 2,048 x 512 | 0.86 | 1.6 | 3.5 | 16x1 3.3 |
| `attn_v` Q6_K 512 x 2,048 | 0.86 | 1.6 | 3.4 | as built (32x1 3.5) |
| `ffn_down_shexp` Q4_K 2,048 x 512 | 0.59 | 1.1 | 2.8 | 16x1 2.6 |
| `ffn_gate_shexp` Q4_K 512 x 2,048 | 0.59 | 1.1 | 2.9 | as built (32x1 2.9) |
| `ssm_alpha` Q4_K 32 x 2,048 | 0.04 | 0.1 | 2.3 | 32x1 2.2 |

The line through them is 2.0 to 2.2 µs plus the bytes at 536 GB/s. The 0.2 µs the faster shapes give
(`ssm_out`, the shared down) were not taken: some 16 µs a token. The engine's own `timing` puts each
product a little higher (`ssm_out` 12.9 µs), its runs being many submissions in a row.

## A short run's products

A run of 2 to 8 positions (the prompt in pieces of K, and every pass of a drafting block) took for
every product the kernel of 1 row a half-workgroup and 8 positions, which computes 8 positions
whatever the run. `$K kqshort $MORN35 5` (`short1.txt`): every product a token of the layers has, as
the engine stacks them, and the output matrix, for runs of 2, 3, 4 and 8, in eleven shapes, each the
step kernel's bits at every position. The token's products, ms:

| run of | 1x8 (as it was) | 1x1 (the step's once a position) | 4x4 | each matrix its fastest | `run_shape` |
|---|---|---|---|---|---|
| 2 | 7.15 | 3.07 | 3.51 | 3.00 | **3.03** |
| 3 | 7.52 | 3.79 | 3.81 | 3.51 | **3.53** |
| 4 | 7.63 | 4.69 | 3.84 | 3.59 | **3.60** |
| 8 | 8.11 | 9.28 | 4.90 | 4.61 | **4.62** |

`run_shape(rows, cols, count)`: for 2 positions the step's kernel once a position (its second
position's weights come from the cache), 1 x 2 for the output matrix; for 3 and 4, 4 x 4 on matrices
of 4,096 rows or more, 8 x 4 on the output, 2 x 2 on 2,048 rows of 2,048 or more, 1 x 4 on rows of
512, else 1 x 1; for 5 to 8, 4 x 8 from 8,192 rows, 4 x 4 from 2,048, else 2 x 2 or 1 x 4. A product's
job now holds a kernel for runs of up to 2, 4 and 8 positions and one for a batch, each with the
positions a workgroup of it takes (qwen4.rs `Job::batch`, `dispatch`).

In the engine (the drafting study's run, `results/archive/ornith-draft.md` section 3: its 480-token code
prompt in pieces of K, `--vram-gb 12 --still`; the engine before and after in turn in one job):

| K | before: tok/s, a pass | after |
|---|---|---|
| 1 | 142.34, 7.03 ms | 143.46, 6.97 ms |
| 2 | 149.44, 13.38 ms | 195.58, 10.23 ms |
| 3 | 205.83, 14.58 ms | 252.78, 11.87 ms |
| 4 | 251.02, 15.94 ms | 304.15, 13.15 ms |

```
for K in 1 2 3 4; do KEYHOLE_SPARE_GB=1.2 $E run $MORN35 $D/code-routing.bin $D/code-480.bin --tokens 0 --batch $K --ctx 2048 --ram-gb 10 --vram-gb 12 --still; done
```

## A batch

**The ceiling.** `$K kqbatch $MORN35 1354 5` (`batch1.txt`, `batch2.txt`): the card's fused
multiply-adds in registers (eight chains a thread, 2,048 workgroups of 256), 15.3 and 15.4 T a
second. The products' skeleton over plain f32 rows (a 4 MB matrix of 512 x 2,048, no decoding, every
row and input in the card's cache), 1,354 positions: 0.58 T a second at 4 rows a half-workgroup by 8
positions, 1.16 at 8 x 4. With no decoding at all the skeleton was slower than the K-quant kernels:
what a batch's product spent was not arithmetic.

**Why.** The grid's order takes a tile of rows for every tile of positions before the next tile of
rows, so every tile of rows reads every position's input once more. For `attn_qkv` and 1,354
positions at 4 x 8: 1,024 tiles of rows each read the 11 MB of inputs, 11.3 GB, beside 2.3 GB of
weights, and the 64 MB cache beyond the L2 served it at about 1 TB/s. Taken in blocks of 64 tiles of
rows by 16 tiles of positions (`product_blocked`: a workgroup computes what it did, in another
order), a block's weights and inputs (some 2 MB) stay in the 6 MB L2 while the card runs its 1,024
workgroups. T multiply-adds a second, 1,354 positions, each the step's bits:

| | 4x8 | 8x4 | 4x4 | 4x8 in blocks of 64x16 | 4x4 in blocks of 64x16 | 8x4 in blocks of 64x16 |
|---|---|---|---|---|---|---|
| `attn_qkv` Q6_K 8,192 x 2,048 | 1.64 | 3.42 | 2.02 | **4.29** | 3.83 | 3.82 |
| `attn_q` Q4_K 8,192 x 2,048 | 1.65 | 3.82 | 3.22 | **5.42** | 4.49 | 4.12 |
| `ssm_out` Q4_K 2,048 x 4,096 | 1.38 | 4.32 | 2.28 | 4.81 | **5.53** | 4.45 |

`$K kqlong $MORN35 1354 5` (`long1.txt`): every product of a piece's layers but the output, 12
candidates. A piece's products, ms: 4 x 8 in the grid's order (as it was) 1,032; 8 x 4 545; 4 x 8 in
blocks of 64x16 407, of 32x16 444, of 64x8 428, of 128x16 430, of 32x32 458; 4 x 4 in blocks 431 to
436; 2 x 8 in blocks 703 to 798; each matrix its fastest 395. `batch_shape` takes 4 x 8 in blocks of
64x16, and 2 x 8 in blocks of 128x16 for rows of 512 inputs (the shared expert's down: 552 µs for 766).

In the engine (the speed of record's command, `results/archive/ornith.md`; the engine before and after in
turn in one job; `timing --batch 1354` the GPU's part alone):

| | before | after |
|---|---|---|
| the GPU's part of a piece of 1,354, a position | 1.71 ms | 1.05 |
| of it the Q4_K products (0.645 GB of weights) | 0.72 ms, 897 GB/s | 0.22, 2,895 |
| the Q6_K products (0.215 GB) | 0.20 ms | 0.06 |
| the VRAM experts, position by position | 0.64 ms | 0.65 |
| a piece's layer on the GPU's clock: up to the picks, the shared and VRAM experts | 38.7, 28.5 ms | 21.0, 25.3 |
| the CPU's experts, a layer | 35.0 ms | 31.8 |
| the code prompt (1,354 tokens) read | 397.73 tok/s | 526.09 |
| 100 tokens written (`KEYHOLE_TIMES` on) | 121.95 tok/s | 120.79 |

The piece's layer is now its GPU's 21 ms up to the picks, then the longer of the GPU's experts and
the CPU's. llama.cpp's Vulkan build reads the same prompt at 610 tok/s (`results/archive/ornith.md`).

## The experts by expert

`$K kqmany $MORN35 1354 5` (`many2.txt`): 1,354 positions of 8 picks at random among a layer's 256
experts in VRAM, 10,832 pairs in 1,466 columns of up to 8; gate, up, the activation, down and the sum
in the engine's order. A layer, ms, and T multiply-adds a second:

| | the grid's order (as it was) | `experts_many`: blocks of 64x16 | 64x32 | 128x16 | 32x16 |
|---|---|---|---|---|---|
| Q4_K down | 15.67, 2.17 | **11.56, 2.95** | 11.60 | 11.65 | 11.78 |
| Q6_K down | 15.75, 2.16 | **11.61, 2.93** | 11.66 | 11.69 | 11.78 |

The same positions' sums in every order (`experts_for_a_run_alone_and_by_expert` holds the kernel,
the grid's order and blocks cut by the grid's edges to a run's bits). The engine does not compute a
35B piece's experts by expert yet.

## A read's kernels with several rows from each fetch (2026-12-17)

`engine/src/kquant_reads.rs`, off unless `KEYHOLE_READ_SHAPES` names shapes. An RTX 3090 (another PC's, `kbench card`)
fetches 468 G vec4 of input a second where the 32 threads of a subgroup fetch the same one, 437 where eight neighbours
share one, and 60 where each fetches 128 bytes from the next, as the 32 threads of a row do in this page's products: its
K-quants' product took 0.40, 0.76 and 1.50 T multiply-adds a second at 1, 2 and 4 rows a thread (`kbench kqmany`). A shape
is `THREADSxROWSxPOSITIONS`: threads a row, rows a thread computes from each fetch, positions (or pairs) it computes with
each weight; with `gGROUP` threads a workgroup (64), `/apart` (a row's threads beside each other; else the threads that
fetch the same), `/staged` (the input in workgroup memory first), `/ahead` (the next weights fetched early) and `/exp`
(codes made floats by an exponent).

`kbench reads MODEL [ROUNDS]` times some 25 to 35 shapes of each kind on the model's own tensors for pieces of 150, 512 and
1,024 positions, then the two fastest with their options, checks each for the bits of the kernel as built, and prints the
fastest set as `KEYHOLE_READ_SHAPES`. On the RX 7900 GRE with UD-IQ4_XS (4 rounds, 10 s, every shape the same bits), T
multiply-adds a second by length of piece:

| Kind | As built | Fastest | Its shape |
|---|---|---|---|
| Q5_K, rows of 2,048 | 4.84, 4.97, 4.90 | 4.90, 6.00, 6.10 | 1x1x16g128/ahead |
| Q6_K, rows of 256 | 1.17, 1.21, 1.20 | 6.90, 8.26, 8.35 | 1x2x16g128 |
| Q8_0, rows of 512 | 4.52, 5.02, 4.96 | 4.43, 5.19, 5.19 | 8x4x8 |
| Q8_0, rows of 2,048 | 4.74, 4.78, 4.89 | 5.56, 5.72, 5.74 | 16x4x8g128 |
| Q8_0, rows of 4,096 | 4.21, 4.19, 4.12 | 5.73, 6.08, 6.10 | 32x4x8g128/exp |
| Q8_0, rows of 8,192 | 3.53, 4.03, 4.13 | as built | |
| gate and up by expert, IQ4_XS | 1.54, 3.58, 4.29 | 2.78, 4.94, 5.40 | 8x4x4 |
| down by expert, Q4_K | 1.16, 3.39, 5.14 | 2.80, 5.69, 6.11 | 8x4x8/exp |

In the engine, with that value (tokens a second; the matrix units keep the dense products of pieces of 512 and more):

| Read | Without | With |
|---|---|---|
| 1,200 tokens in pieces of 300, without, with, with, without | 780.42, 753.13 | 963.21, 975.95 |
| 8,192 tokens, the same order | 1,392.47, 1,445.23 | 1,497.27, 1,424.81 |
| 1,354 tokens, `KEYHOLE_MMA=0`, one run each | 794.97 | 907.18 |
| 8,192 tokens, `KEYHOLE_MMA=0`, one run each | 1,153.76 | 1,404.28 |

The reads of 8,192 tokens with the units are inside their own spread; a pair by expert took 0.60 and 0.61 us there for 0.56
and 0.57, in pieces of 2,048.

**The bits.** UD-IQ4_XS's gate (`verify ... --vram-gb 9 --still --batch 46`) prints `ccedd55e2892fec9` without the switch,
with the value above (on the units and with `KEYHOLE_MMA=0`) and with two other sets of shapes, staged, apart and ahead among
them; the 200 tokens after reads of 1,354 and 8,192 tokens are the same without it (twice), with two sets, and with and
without the units.

**Not checked.** No shape here has run on an NVIDIA card. Shapes of more than 32 KB of workgroup memory do not run on the
RX 7900 GRE (the benchmark leaves them out, the engine refuses them with a message). Only UD-IQ4_XS's file was read with them.
`kbench mma wide`, the rate of int8 on matrix units of an inner size of 32, ran here at 16 alone: 47.8 T multiply-adds a
second, for 47.5 by `kbench mma rate`.

## A written token's kernels in shapes of their own (2026-12-18)

`engine/src/step_shapes.rs`, `engine/src/qwen4_kernels/shaped.rs` and `kquant_wide::product_for` and `mixer_up_for`: the
kernels of a step and of a short run (up to 8 positions) with their shape as a parameter, every shape the same bits as the
kernel it stands in for. A card takes its maker's set (`step_shapes::of_card`; AMD's below, none yet for another maker);
`KEYHOLE_STEP_SHAPES=0` keeps every kernel as built, and any other value is the set itself. What the shapes are:

- the Q8_0, Q4_0 and bf16 products: rows and positions a workgroup, and the steps of a thread's walk asked for before the
  first is used (`4x2a8`), or sixteen threads a row each with four words in one fetch (`4x2a2/16g128`);
- the K-quant products: kquant_wide's threads a row and rows a thread, with positions a workgroup (`16x2t4`) and the input
  in workgroup memory (`/local`);
- the mixers' up product in a K-quant with its low-rank step and its output in one kernel (`up-q6k`), and the shared
  expert's activation with its down product in one (`glu8`, `glu4`): a kernel and a barrier a mixer fewer;
- the attention's scores with several query heads a thread, each key read once for them, and its sums with several heads a
  workgroup (`scores`, `class`); the write-backs with four elements a thread (`back`); the delta rule's relay with 2 or 8
  threads a column (`delta`).

`kbench writes MODEL HEAD [ROUNDS] [only=NAMES] [all]` times each kernel as built and in some 15 to 60 shapes for runs of
1, 2, 4, 6 and 8 positions on the model's own matrices, read cold (copies that fill 160 MB), each shape checked for the
bits of the kernel as built; a fastest within 3% of the line of taking is timed again. It takes a shape where it is at least
3% faster than as built, one shape for several lengths where it is within 2% of each one's fastest, and one shape for every
length of the kernels named for no matrix. It ran on all six of unsloth's UD files and the 8-bit file, each with its head
(the Q4_0 copy, and the 8-bit file's own), 3 rounds, 42 to 48 s a file, 1,856 to 2,001 kernels, not one shape with other
bits; the set is the same rule on the times summed over the files that have each matrix (60 entries). On the RX 7900 GRE,
us a matrix as built and in the set (one file's, or the mean of those that have it):

| Kernel | Positions: as built, in the set |
|---|---|
| Q8_0, 260 x 8,192 (the mixers' down, 80 a pass) | 2: 6.9, 5.8; 4: 8.7, 7.7; 6: 9.7, 7.8; 8: 10.1, 9.6 |
| Q8_0, 2,048 x 4,096 | 2: 21.3, 18.6; 6: 25.8, 21.6; 8: 28.0, 22.9 |
| Q8_0, 9,216 x 2,048 | 2: 41.5, 39.4; 6: 58.4, 42.7; 8: 58.1, 44.7 |
| Q8_0, 12,352 x 2,048 (five files) | 6: 75.7, 55.9; 8: 80.1, 58.4 |
| Q5_K, 12,288 x 2,048 | 4: 50.3, 46.3; 6: 57.5, 51.6 |
| Q6_K, 12,288 x 2,048 | 2: 48.5, 44.0; 4: 59.1, 53.1; 6: 66.7, 55.9 |
| the output, Q6_K | 2: 853, 790; 6: 1,141, 943 |
| the output, Q8_0 (five files) | 2: 1,042, 993; 6: 1,321, 1,044; 8: 1,583, 1,099 |
| the router, bf16 257 x 2,048 | 1: 6.6, 3.4; 4: 6.8, 3.8; 8: 8.1, 4.2 |
| the indexer's product, bf16 640 x 2,048 | 1: 14.4, 6.0; 4: 14.6, 7.0; 8: 16.8, 8.0 |
| the n-gram product, bf16 10,240 x 2,048 | 1: 151.5, 76.5; 4: 145.6, 80.8; 8: 121.1, 86.0 |
| a mixer's up step, Q6_K (three kernels, one) | 1: 6.7, 5.6; 4: 9.6, 7.1; 8: 13.7, 9.7 |
| the shared expert's activation and down | 1: 4.5, 3.3; 4: 4.9, 4.5; 6: 6.3, 5.7 |
| the attention's scores, at position 2,036 | 1: 20.5, 18.7; 4: 52.4, 28.9; 8: 79.1, 50.2 |
| its sums | 1: 28.8, 22.9; 4: 31.2, 24.0; 8: 61.1, 43.0 |
| the head's 2,048 x 4,096, Q4_0 | 1: 12.3, 9.7 |
| the head's eh_proj, streams' half, Q4_0 | 4: 16.1, 8.9 |

A pass's matrices of these kinds, ms by its positions as built and in the set (UD-IQ4_XS's run): 1: 5.91 and 5.42; 2:
6.62 and 5.70; 4: 7.57 and 6.57; 8: 9.60 and 8.13. A draft step's: 189 and 163 us.

In the engine, 1,500 tokens of the code reply (`run ... --tokens 1500 --ctx 32768 --head ... --draft 8` with the app's
settings), as built (`KEYHOLE_STEP_SHAPES=0`), the set, the set, as built:

| File | As built | The set | Text |
|---|---|---|---|
| UD-IQ4_XS | 226.22, 225.75 | 240.57, 240.61 | the same in all four |
| UD-Q4_K_M | 254.59, 256.00 | 271.93, 272.12 | the same |
| UD-Q5_K_M, `--ram-gb 17` | 203.60, 203.77 | 211.30, 210.62 | the same |

The set takes 219 kernels of the load where as built takes 199: of the kernels as built, one that no length of run takes is
no longer made, nor one asked for twice (before this change the load made 244). An earlier set of the same kernels wrote the same
text at 262,144 positions with `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1` and the experts in VRAM held at one count (`--vram-gb 9.8`):
229.88, 230.61 tok/s as built, 244.50, 243.83 with it; left to the budget, the kernels' room moved one or two experts out
of VRAM, and the text followed which the CPU computed, as it does for any build.

**What was slower, and left out.** The write-backs with four elements a thread: 43% slower summed over the lengths (3.2 us
for 1.7 after the MoE). The delta rule's relay with 8 threads a column 6% slower, with 2 no faster. Most Q8_0 products of
one position and of four were within 3%, as were Q5_K's of one and two and the output's of one, four and eight. A chain's
draft steps recorded past wgpu (`chain=raw`, calls.rs): a dispatch 1.02 us for 1.85 through wgpu in `kbench writes`, but
on top of the set 240.00 and 237.92 tok/s for 240.60 and 236.30, 0.2%, under the 1% it would need; it stays a switch.

**The bits.** Every UD file's gate (`verify ... --vram-gb 9 --still`) prints its hash with no flag and with `--batch 1`, 2,
4, 6, 8 and 46 (`ccedd55e2892fec9`, `60a33d67c58763ac`, `bca5f6ec7b18dfa3`, `381635b3faf68f69`, `5cf04e8ebdc5db2d`,
`0327825f23a1ce3d`); the 8-bit file's prints `e93550f604997915` with the set and with `KEYHOLE_STEP_SHAPES=0`, with no flag
and with `--batch 46` and 4; UD-IQ4_XS's with `KEYHOLE_UNROLL=1` (the loops written out, as on a card whose driver needs
them) with no flag and with `--batch 4` and 46. Flash-Next's gate prints `16771c64595339a2` with the set and without, with
no flag and with `--batch 46` and 4: its matrices have other sizes and its attention other heads, so no entry fits it.

**Not checked.** No other AMD card ran the set: an RX 9070 XT, an integrated Radeon or an older card takes it as measured on
the RX 7900 GRE, and a card with less workgroup memory or fewer threads a workgroup than a shape asks for takes none of it.
No reply longer than 1,500 tokens, and no read, was run with the set (a read's pieces past 8 positions do not use these
kernels). The sets were measured in one sitting each; the attention's times hold the keys and values of 40 copies of a
layer, at one position.

## The 122B's shapes

Two of the 122B's kernels changed with this pass: down reads its slots before its loop (its rows of
32 units keep the kernel as built), and the experts by expert take their workgroups in blocks.

- `$K kqgpu $MORN` (`kqgpu-122b.txt`), the first part's command: a layer's 8 picks for a step 90.2
  µs best and 91.0 at the median with a Q4_K down (the first part: 90.9 and 91.1), 100.4 and 101.2 with
  a Q6_K one (100.9, 101.3); runs of 2, 4 and 8 positions 149.7, 285.4, 530.3 and 175.1, 327.8, 617.4
  µs (149.5, 284.2, 531.9 and 174.5, 327.8, 617.7); every dense product's step within 1 µs or 1% of
  the first part's; 256 positions by expert 5,050 and 4,895 µs best (8,678 and 8,156), its median
  7,496 and 7,332 (this command times it after an idle card).
- `$K kqstep $MORN 21 experts` (`step-122b.txt`), in alternation: down as it was and as built 30.1 and
  30.1 µs with a Q4_K down, 41.1 and 41.0 with a Q6_K one; the 8 picks in the step's order 83.9 and
  84.0, 95.0 and 94.8 (floors 78.6 and 90.7); gate and up 53.6 µs for a floor of 52.4. No shape is
  faster on these rows (8 threads a row 34.4 and 44.5).
- `$K kqmany $MORN 1354 5` (`many-122b.txt`): 1,354 positions by expert, 53.28 → 27.93 ms a layer with
  a Q4_K down and 52.27 → 26.67 with a Q6_K one (1.9 to 3.8 T multiply-adds a second).

## What was tried and did not help

| tried | what it gave |
|---|---|
| gate and up at 16, 8 or 4 threads a row, one or two rows a group | 20.7 to 26.0 µs for 19.8 |
| gate and up with its slot read beside the count of picks | 19.8 for 19.8 |
| down at 16 threads a row (all threads busy) | Q4_K 13.6 for 12.4; Q6_K 18.5 for 18.6 |
| down at 8 threads a row with a Q4_K down | 13.4 for 12.4 (taken for Q6_K only) |
| down's halving over the picks it has only (a loop bound the compiler cannot see) | 14.0 for 13.0 |
| a thread's two sums of a row added in its registers | not the bits |
| a row's 32 sums side by side in workgroup memory | bank conflicts, 1 to 2 µs a kernel |
| a step's products at 16 or 8 threads a row | 0.5 to 6 µs slower on every matrix but the shared down |
| a batch at 2 x 16, 1 x 32, 2 x 8 in the grid's order | 0.27 to 0.82 T a second |
| a batch at 8 x 4 in blocks | 3.8 to 4.5 T a second, for 4.3 to 5.4 at 4 x 8 |

## Not done, not checked

- The shared expert in the VRAM experts' kernels (three dispatches a layer fewer): not built; it
  needs the forward pass's jobs to differ for a step and for a batch.
- The 122B's matrices in the short runs' and the batch's shapes and blocks: not run in a forward pass
  (it has none); `kqgpu` on its file checks the step's kernels and the by-expert one.
- The shapes for runs of 5 to 7 positions were timed at 8.
- No control was run.
