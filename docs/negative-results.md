# What was tried and did not pay

Every idea below was built, measured, replayed or priced, and lost or gained too little to keep.
Each has its number and its record, so that nobody has to try it again blind, and so that whoever
does try it again knows what it has to beat. Each item says how it was judged: "measured" means run
in the engine, "measured in the lab" run in the lab's 32-bit reference, "replayed" counted on
recorded routing without the model, and "priced" worked out by reading the code.

## At a glance

One row an entry, in the order of the entries below. The number in a row is copied from its entry; the entry has the rest.

### Reading from the drive

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| Reading experts ahead on the next layer's router | measured | lost | 20.3 tok/s for 21.6 | — |
| Each expert in one piece in the file | measured | not built | 0.77 to 0.85 ms for 0.70 to 0.79 | — |
| Guessing a token's misses from what the same token used last time | replayed | no gain | 2.2 of 25.6 misses caught, for 11.8 reads | — |
| Reading ahead the router's runners-up, the experts it ranks just below its ten | replayed | no gain | saves only 2.5 to 4.0 of 17 to 30 | — |
| Making a waited read faster by holding reads ahead to five in flight | measured | lost | 6.16 ms in all instead of 4.76 | — |
| The moves' leavers put back into RAM with ordinary stores | measured | kept in part | 47.2 us an expert for 44.9 | — |
| A deeper line of reads for a short prompt's pieces | priced | not built | could not take 15% off a short read | — |
| Counting an expert as held only from the second token after its read | measured | lost | 0.4 to 1.8 points more picks were stood in for | — |

### What RAM and VRAM hold

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| Rules for which expert leaves RAM beyond the one the engine uses | replayed | no gain | 27.8 reads a token to 23.9 | — |
| The router's scores as an expert's worth in what RAM keeps | replayed | too small | 17.0 a token to 16.7 on code | — |
| A warm-up recorded from the kind of text to be served | replayed | too small | 0.3 to 0.5 points | — |
| A table of which experts are picked together | replayed | too small | about 0.15 ms a token | — |
| The processor's cache as a tier | measured | too small | about 1.06 ms a token | — |
| The processor's cache as a tier, built | measured | too small | 1.1 to 1.7% faster where 3.7% promised | — |
| Leaving out a layer's lightest experts | counted | no gain | 90% of the weight needs 8.8 of the ten | — |
| The same benchmark for every question | measured | no gain | 32.7 tok/s without, 31.9 and 32.3 with 2 and 4 | — |
| Fewer moves a token | measured | no gain | 33.3 tok/s for 31.0; 35.8 for 37.4 | — |
| 8 moves a token in exact mode | measured | lost | slower on every request | — |
| Sharing a batch's buffers between kinds of layer | priced | not built | 0.1 to 0.3 ms a token | — |
| The moves that arrive late, packed at once on a thread of their own | measured | lost | 0.32 ms for its rows where it waited 0.14 | 2026-12-06 |
| 16 moves a step for 8, where they arrive late | measured | no gain | +1.5% at 5,388, -3.1% at 2,825 | — |
| The processor's cache as a tier on Qwen4-35B-A3B, by a layer's lately used experts | replayed | not built | 25.4% of RAM's picks where VRAM holds 5,388 experts | 2026-12-06 |
| A pair's first piece's moves arriving late | replayed | lost | 11.68% of the prompt's (expert, position) pairs for 9.17% | 2026-12-06 |
| The driver's command memory made at the load for fewer encoders | measured | lost; 30 are enough where a run's commands are recorded once, which is off | 80 encoders' blocks (161.5 MB): grew by 178 MB; 110 (224.4 MB): by 43 | 2026-12-08 |
| The encoders made at the load with a dispatch that binds | measured | no gain | 42 MB for 43 | — |
| No runs made ahead, for less command memory | measured | lost | 253 MB for 352 | — |
| A learned guess of a token's misses, from h′ | replayed | no gain | 39.2% of the misses with four a layer, a layer ahead; a token ahead no better than the picks now | 2026-12-11 |
| The processor's cache keeping the CPU's experts from one pass to the next, on UD-Q5_K_M | priced | no gain | 96 MB or more of other experts read between two reads of one | 2026-12-13 |
| The moves counting an expert once a pass, or the positions taken back, on UD-Q5_K_M | replayed | lost; the positions taken back built on 2026-12-22: no gain at the app's load | once a pass +0.8 to +2.7% RAM experts a written token; the best -4.4% on the chat with 16% more moves; priced in time with the positions taken back, 0.2 to 0.8% of a written token at the app's load | 2026-12-13 |
| The drafting head's idle keys and values as a second home of every layer's experts | measured | too small | a recorded session wrote 1.5 to 3.1% faster at a context of 524,288, where a context of 262,144 writes 5.9% faster | 2026-12-17 |
| RAM's experts each at its own size as every start's way, of the files with packings under 4 bits | measured | kept as asked for | the code prompt after a load read at 1,020 to 1,256 tok/s for 1,318 to 1,555 in whole slots (793 to 1,010 with the pages locked by the model's thread) | 2026-12-20 |
| The moves' rule with the positions taken back counted: up to 16 moves a position at the margin it had; a longer memory and a larger margin (`KEYHOLE_TRADES=back`) | measured | no gain; faster with few experts in VRAM, a switch | the first: the GPU's wait 0.2 ms a pass shorter, the pass as long, some 0.09 ms a move; the second: 168.70 and 170.76 tok/s for 166.03 with 4,554 experts in VRAM, 183.7 and 187.9 for 186.4 and 188.2 with 5,511 | 2026-12-22 |
| The moves' counts at two time scales; RAM keeping a copy of what moves into VRAM; four layers or all of them sharing a buffer | replayed | not built | no better at as many moves; 2 to 33% of the leavers found in RAM; 1 to 4 points fewer RAM experts than two layers | 2026-12-22 |
| A layer's likely experts in RAM read into the processor's cache while the GPU computes the layer up to its picks, on UD-IQ4_XS | measured, built and left out | too small | with 2.6 RAM experts a layer, runs of 4 +0.2% and of 8 -1.1%; with 4.0, -1.2 and -1.9%, -2.9 and -2.2%; whole replies 231.96 to 236.97 tok/s for 233.01 to 238.58 | 2026-12-22 |
| 12 of wgpu's encoders made at the load, where a written run's commands are recorded once | measured | not taken: 30 | 23 more experts in VRAM than with 30, and 98 MB of growth after the load for 58 | 2026-12-22 |

### Fewer bits

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| All fixed weights in 4 bits | measured in the lab | kept in part | KL 0.27 | — |
| The experts RAM holds in 3 bits | measured in the lab | not built | KL 2.7e-2 for 2.9e-2 | — |
| The output matrix in two steps | measured in the lab | not built | 80 to 430 rows a token | — |
| The output matrix in two steps with a bound by proof | measured | kept in part | 283.03 tok/s against 283.50 | 2026-12-08 |
| Rounding a 4-bit copy against what its input is | measured in the lab | not built | 21% and 24% less | — |
| Experts of the 8-bit file beside the 4-bit ones | measured | not built | 15 to 21% of the written speed | — |
| `qwen-lean`'s lighter weights as the default | measured | no gain | 4 of 12 passed every check, for 3 | — |
| Q4_0 instead of IQ4_NL, or a table of levels per class | measured in the lab | lost | 0.99% for 0.70% | — |
| The 4-bit experts packed without loss | measured | no gain | saves 5.4% | — |
| The fixed weights and the experts coded without loss, UD-IQ4_XS | counted on the file, priced | not built | at most 0.9% and 0.7% of a pass with the decoding free | 2026-12-11 |
| An expert as factors or as a tensor network | measured | lost | 55 to 59% from the weights where the 4-bit rounding is 7.7% | — |

### Several tokens a pass

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| The DFlash 2 draft model in place of Qwen4-35B-A3B's drafting head | measured in llama.cpp | not built | 3.21 tokens a pass on code for 4.15 | 2026-12-11 |
| The model as its own block drafter (SoloSpec: a LoRA on its attention and recurrent projections) | priced from its paper and our pass costs | not built | no adapter for this model; a draft pass costs about one written step here, the head's draft step 0.05: drawn text about 126 to 138 tok/s at best for 142 to 174 | 2026-12-16 |
| A pass past 8 positions | measured | not built | 0.5 to 2.2% of the reply | 2026-12-11 |
| The head's list with the tokens the model writes | measured | not built | 221.53 and 221.06 tok/s | 2026-12-11 |
| The head's list cut to its first 16,384 tokens, with the tokens the context holds | measured | lost | 244.13 tok/s against 244.34 to 245.69 | 2026-12-15 |
| Qwen4-35B-A3B's drafting head trained on the model's own replies | measured | no gain | +0.7% on average | 2026-12-10 |
| The drafting head in the default mode | measured | overturned | 24.6 tok/s with the head in the session, 31.9 without | 2026-11-30 |
| A lighter drafting head for the default mode | priced | not built | some 5 ms of a 96 ms pass | — |
| Drafts copied from the context | replayed | kept in part | 1.46 to 1.54 tokens a pass alone | 2026-12-04 |
| More drafts a pass | measured | no gain | 45.3 and 42.5 tok/s for 45.24 | — |
| A lower floor or deeper drafts for Qwen4-35B-A3B's 4-bit experts | measured | no gain | 121.87, 121.66, 120.83 and 119.64 tok/s | 2026-12-04 |
| Six drafts a pass by default, past the third only where the head is sure | measured | lost | 63.0 against 64.2 | 2026-12-04 |
| The moves' copies out of VRAM on a compute queue | measured | lost | 52.7 and 52.6 tok/s against 54.1 and 55.8 | 2026-12-01 |
| Streaming stores for the moves packed into VRAM | measured | lost | 3.94 and 4.13 ms against 3.43 and 3.62 | 2026-12-02 |
| The head's output over a list of tokens as the default | measured | no gain | 49.81 to 53.84 tok/s against 53.20 and 54.90 | 2026-12-04 |
| The next layer's mask made before B's experts | measured | no gain | 41.51 and 42.80 ms a pass against 42.07 and 43.42 | 2026-12-04 |
| B computing A's experts first | measured | lost | 18.07 ms a run against 17.78 | 2026-12-04 |
| The draft the head's distribution gives the number the draw will use | measured | not built | 36.4% of 426 steps, the head's most likely at 35.7% | 2026-12-06 |
| Drafts drawn from the head's distribution and kept by rejection sampling | measured | kept in part: built, off in the engine, set by the app | +1.7% (a standard error of 1.3%) and +5.6% (4.8%), inside their spread | 2026-12-09 |
| Drafts made by the draw's number as well as the head's probability | measured | not built | some 0.6% of a thinking reply's speed | 2026-12-10 |
| Drafts past the third from a confidence of 0.8 | measured | lost | 243.07 tok/s against 246.43 | 2026-12-09 |
| Block verification of a drawn chain of drafts | priced | not built | +1.3 and +1.7% tokens a pass in a model of the engine's rule | 2026-12-11 |
| Copies from the context chosen by counts, kept across sessions, or put over the head's chain | priced | not built | 0.4 to 0.9%, 0 to 2%, under 1% | 2026-12-11 |
| Copies from the context that run on past a file's line numbers | replayed | not built | calls 3.16 to 3.20 tokens a pass at most (+1.3%), nothing on two sessions served by the engine | 2026-12-13 |
| The head's floors raised deep in a context | measured | no gain | 135.84 tok/s for 137.56 at 0.75; the same 359 passes at 0.95 | 2026-12-13 |
| Draft trees: a second candidate beside the head's first draft | priced | not built | some 0.07 tokens a further position, where 0.3 to 0.65 pay deep in a context and 0.44 at a short one | 2026-12-13 |
| Lower floors for a drawn reply's drafts, with rejection sampling | measured | no gain | 184.46 tok/s, and 185.12 with 0.3 for the first three and 0.8 past them: 10% more tokens a pass in 9% more time | 2026-12-22 |
| Block verification of a drawn chain, on the lower floors | replayed, written and taken out | too small | +0.2% at today's floors, +0.5 to 0.6% at the lower ones | 2026-12-22 |
| The head's ten most likely weighed at another temperature; a chain that goes on from the token drawn | replayed | no gain | -0.1 to -2.2% from 0.85 down to 0.3; 0.0 and -0.1% | 2026-12-22 |
| When to draft on, by the head's entropy or the squares of its probabilities | counted | no gain | they tell a kept draft from a refused one as its largest probability does: 0.812 and 0.812 for 0.811 | 2026-12-22 |

### The mode that never waits

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| Waiting less than for a layer's heaviest missing pick | measured | lost | 2 to 6 of a session's eight replies ran to their limit | — |
| Other stand-ins | measured | lost | KL 5.2e-2 on the code reply, for 2.3e-2 | — |
| Never waiting on Qwen4-35B-A3B | measured | no gain | 73.0 to 73.8 tok/s for exact mode's 71.6 to 72.4 | 2026-12-04 |
| The experts' VRAM buffers mapped for the CPU, on Qwen4-35B-A3B | measured | lost | 52.7 tok/s for 72.9 and 73.4 | 2026-12-04 |
| The experts' VRAM buffers mapped, again on UD-IQ4_XS | measured | no gain | 246.24 and 240.28 tok/s against 246.67 and 247.64 | 2026-12-11 |
| Drafts copied from the context, never waiting | measured | lost | 59.60 against 60.16 tok/s | 2026-12-04 |

### Prompts

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| Smaller batches, to give VRAM to experts | measured | lost | 78 and 64 tok/s instead of 112 | — |
| Larger batches as the default | measured | kept in part | 176.5 tok/s for 150.7 and 154.8 | — |
| Those lent rows in the launchers' modes | measured | lost | 3.7 to 6.0% slower | — |
| Rows of its own for a pair's second piece | measured | kept in part | 4 to 11% slower | — |
| Other shapes of a batch's workgroups | measured | no gain | 635, 424, 448, 522, 683 and 601 ms | — |
| More threads for a prompt's n-gram rows | measured | no gain | some 105,000 a second whatever the threads | — |
| The row readers without a lock | measured | no gain | 789.57 tok/s for 798.74 | — |
| A short piece's VRAM experts by expert | measured | overturned | 12.7 ms a layer for 13.66 by position | 2026-12-10 |
| The step's gate and up looped pair after pair, for a short piece by expert | measured | lost | 685 tok/s for 804 | 2026-12-11 |
| The scratch for a piece's RAM experts where VRAM holds few experts | measured | lost | 732.05 tok/s with the scratch from 32 positions, 653.97 from 16 | 2026-12-06 |
| The scratch laid out by a kernel that reads the store's RAM itself, on wgpu's queue | measured | too small | 904.62 tok/s for 862.94 | 2026-12-07 |
| The CPU's sums of a piece written for the GPU over the pool's threads | measured | lost | 1.06 to 1.15 ms a piece-layer, where write_buffer alone took 0.72 to 1.13 | 2026-12-06 |
| A prompt's moves before their layer, copied a chunk at a time | measured | lost | 982.69 tok/s against 994.17 | 2026-12-06 |
| The card kept busy where its wait is short | measured | kept in part | 3.2 ms a layer for 3.1 | 2026-12-07 |
| The scratch's RAM taken beside a read more gently | measured | no gain | 809.96, 791.77 and 789.09 tok/s for 764.79 as built | 2026-12-07 |
| A long read's scratch from fewer positions | measured | lost | 926.85 tok/s from 24 positions, 843.14 from 16 | 2026-12-08 |
| Pieces of 8,192 positions for a long read | priced | not built | 0.57 MB a position | 2026-12-08 |
| The CPU taking VRAM's experts where a pair waits for the GPU | measured | too small | 922.85 tok/s for 913.02 | 2026-12-08 |
| The balance fitted to the faster experts by expert | measured | lost | 1,047.77 tok/s for 1,057.98 | 2026-12-08 |
| The indexer's scores of a long run in other forms | measured | kept in part | 0.25 to 4.40 (ms a layer) | 2026-12-08 |
| K-quant experts by expert a thread a row in other packings and shapes | measured | lost | 8.33 to 10.94 ms for experts_many's 7.02 to 8.48 | 2026-12-08 |
| The GPU taking the store's RAM for a long read's scratch at any load | measured | overturned in part | 1,233.37 tok/s for 1,262.84 on UD-IQ4_XS; below half the experts in VRAM, UD-Q5_K_M +5% | 2026-12-12, 2026-12-13 |
| The balance's GPU pair at its measured 0.74 us on UD-Q5_K_M | measured | no gain | 1,180.24 tok/s for 1,198.22 | 2026-12-13 |
| A long piece's moves laid out by the GPU from the store's RAM | priced | not built | some 3 ms of the queue a pair's layer, or 147 MB of VRAM | 2026-12-13 |
| A long read that trades no experts | measured | lost | 1,084.74 tok/s for 1,216.45 | 2026-12-12 |
| Every prompt in the fewest pieces, as even as they can be | measured | kept in part | 2.10 s for 1.90 on a read of 2,103 | 2026-12-12 |
| Two pairs of even pieces for a pair and a short last piece | measured | lost | 909.83 and 917.29 tok/s for 1,039.26 and 1,016.19 | 2026-12-12 |
| A pair's two pieces made even | measured | no gain | 980.13 and 980.19 tok/s for 995.88 and 975.80 | 2026-12-12 |
| A checkpoint at any position, by replaying the delta rule | priced | not built | a real session's reads: 67.4 s of 573.7, the longest 9,171 tokens, most of it new text | 2026-12-13 |
| RAM keeping the bytes of an expert a piece moves into VRAM | counted | not built | the spare slots would serve 6.5% more of 88,000 leaving experts | 2026-12-14 |
| A long piece alone with its scratch sized by the balance | measured | no gain | reads of 512 to 1,023 tokens 3.97 s for 4.00 | 2026-12-14 |
| A piece alone making all its moves after the layer | measured | lost | 4.16 s for 3.97 to 4.00 | 2026-12-14 |
| The experts a piece's moves put out of VRAM read back into RAM at once | measured | not kept | a pair after a reply 36.7 to 44.4 ms a layer for 39.1 to 43.2, the drive waited for longer | 2026-12-14 |
| A piece's trades by its picks alone in a session (`KEYHOLE_WRITTEN=0`) | measured | no gain | reads 15.12 s for 15.10, replies 209.81 s for 208.04 | 2026-12-14 |
| Pieces of 256 positions and more as long ones | measured | no gain | reads of 256 to 511 tokens 3.48 s for 3.61 and 3.72 | 2026-12-14 |
| A short piece alone, not as its halves | measured | lost | reads of 32 to 63 tokens 14.5% longer | 2026-12-14 |
| A lead of 16 picks for a session's trades | measured | no gain there; kept for a fresh context's | reads 15.07 s for 15.10 with the replies written | 2026-12-14 |
| The card kept busy while a piece waits, on the RX 7900 GRE's driver of 2026-12-17 | measured | no gain today; kept | a piece of 757: 6.5 to 6.6 ms a layer up to its picks with it and without, 21.7 without on 2026-12-07 | 2026-12-18 |
| An NVIDIA card kept busy while a piece waits (an RTX 3070 Laptop GPU) | measured | no gain; not kept | a piece of 757 read at 466 to 478 tok/s with it and without, 10.8 ms a layer up to its picks | 2026-12-18 |
| A long piece's h′ brought into RAM by the copy engine | measured | no gain; not kept | the long read 1,563.88 tok/s for 1,560.43; the queue's next work 0.64 ms after each layer up to its picks, 0.17 with a copy of 4 bytes | 2026-12-19 |
| A piece's next layer's commands made before its CPU experts | measured | no gain; not kept | the long read 1,566.56 tok/s for 1,557.82 run second, 1,566.34 for 1,573.24 run first | 2026-12-19 |
| A long piece's attention reading its queries from the run's buffer, not workgroup memory | measured | lost | 300 positions at 8,000 in 4.62 ms for 3.39 | 2026-12-19 |
| A piece's layer's mark written by the next layer's submission, not one of its own | measured | too small | 52.03 and 52.07 ms a pair's layer for 52.10 and 52.17 | 2026-12-20 |
| The large Q5_K product's limbs made once, on release 0.1.21's kernels | measured | too small | 6.490 ms a layer for 6.629 | 2026-12-20 |
| A long piece's attention's scores by a thread a key, into a buffer | measured | lost | 6.6 to 49 ms for the 4.33 inside the kernel | 2026-12-20 |
| The short runs' fused kernel (low-rank step, up product, output) for a long piece's mixers, in the shape of runs of eight | measured | lost | the up products 147.30 us a position for the units' 26.25 | 2026-12-20 |
| The experts that stay where the keys' room grows, moved by one copy within their buffer | measured | no gain | 19.3, 17.4 and 16.7 ms for 19.2, 18.5 and 16.3: the line's time is the queue's earlier work | 2026-12-20 |
| A mixer's up product and output in one kernel with all four rows of an element to a thread | measured | lost | 0.824 to 1.338 ms a piece for the two kernels' 0.803, and for 0.480 with two rows a thread | 2026-12-20 |
| That kernel for pieces shorter than 128 positions | measured | lost | a piece of 46 positions 0.031 ms for the two kernels' 0.027 | 2026-12-20 |
| A batch's bf16 products (the routers, the indexer's projections) in the read's shapes | measured | too small | the router 0.176 ms a piece for 0.197, the indexer's 0.335 for 0.407: 0.4 us a position of a read each; a thread a row 2.3 to 6.9 times as long | 2026-12-20 |
| The experts by expert as built, and in the read's tuned shape, for the packings under 4 bits | measured | lost | 0.77 to 1.46 us a pair for 0.31 to 0.42 in AMD's `kquant_many` shape; a read of 16,384 tokens 1,211 tok/s for 1,896 | 2026-12-20 |
| Three int8 limbs of an input for four, on the matrix units | measured | not taken | 9.2 T multiply-adds a second for 7.7, the mean error 1.6 to 2.5 times as large; in f32 off the units 10.0 T with a smaller one | 2026-12-22 |
| Q8_0's products of 4,096 and 8,192 weights a row in f32 off AMD's units | measured | lost | 7.5 T for 8.3 to 8.5; 3.0 to 5.7 for 5.4 to 6.3 | 2026-12-22 |
| Q8_0's products of a short piece a thread a row, in a step's order of sums | measured | lost | 300 positions of 8,192 x 2,048 in 1.161 ms for the read's shape's 0.810 | 2026-12-22 |
| The K-quant experts by expert in ten more shapes, and an expert's tiles of rows first | measured | lost | 0.349 to 0.385 us a pair for 0.300; the gate 1.823 ms for 1.582 | 2026-12-22 |
| Pieces of 24 positions alone, and halves of 16, by expert | measured | lost | 558.87 tok/s for 600.41, 564.74 for 569.22 | 2026-12-22 |
| A lower price for the GPU's layer in a pair's balance, after faster kernels | measured | no gain | a pair's layer 46.8 to 48.4 ms for 46.6 to 47.3 | 2026-12-22 |
| A piece's n-gram rows through completion ports | measured | no gain | 310 to 320 thousand reads a second alone for the threads' 111 to 257, in the engine 210 for 203 | 2026-12-22 |
| A read's last piece of 1,024 positions or more with no other to go with it, cut into an even pair | measured, built and taken out | no use in the app | in `run`'s pieces of up to 2,048, 951.0 ms for 1,052.1 at 2,048 tokens; the app's pieces of 1,024 pair already | 2026-12-22 |
| Around a prompt's n-gram rows: a list of common ones held from the load, asked for before the read begins, 1,024 positions as a long piece | measured or priced | not built | some 10 ms of a read of 2,048 tokens for 800,000 reads a load; 2 ms; 3% of a read of 700, with other last bits | 2026-12-22 |

### Small things on the GPU

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| Several positions of a run sharing the keys and values their attention loads | priced by its ceiling | not built | 0.60 ms of twelve layers where a run of four shares every block (Flash-Next's shapes) | 2026-12-15 |
| IQ4_XS's levels from workgroup memory for a prompt's read | measured | no gain | 728.4 tok/s for 728.0 | 2026-12-06 |
| Q4_K's codes by one mask a word in the read's experts by expert | measured | no gain | 808.8 and 813.5 tok/s for 816.4 and 809.1 | 2026-12-06 |
| IQ4_XS's levels picked from four words of signed bytes | measured | lost | 9.41 ms a layer for the table's 9.23 | 2026-12-06 |
| A written run's VRAM experts each read once for every position that picked them | measured | not built | some 0.65 ms of a pass of 8 | 2026-12-11 |
| A K-quant sub-block's scale and minimum taken out of its sum | priced | not built | 0.1 ms of a pass of four positions and 0.3 of a pass of eight | 2026-12-11 |
| The delta rule's two sums as each group's own chain | priced | not built | at most 0.14 ms of a pass of eight positions | 2026-12-11 |
| The next layer's weights read into the card's cache from a second queue, or read past the caches | priced | not built | 0.3 to 1% at most | 2026-12-11 |
| Short runs on the card's matrix units | measured | lost | 700 to 715 us against 118 to 126 | 2026-12-10 |
| f16 limbs on the card's matrix units | measured | lost | 186 of 256 components differed from the CPU's | — |
| Larger tiles a subgroup on the matrix units | measured | lost | 12,504 us in the first build and 4,210 in the second, against 3,490 for 128 × 64 | — |
| A block's four limbs summed apart on the matrix units | measured | kept in part | 3,987 us at 64 × 64, taken to 3,549 | — |
| UD-IQ4_XS's experts by expert on the matrix units | measured | lost | 1,185.93 and 1,217.21 tok/s for 1,218.03 and 1,228.63 | — |
| Flash-Next's experts by expert on the matrix units | measured | lost | 1.50 and 1.91 us a pair for the batch kernel's 1.12 and 1.15 | — |
| Other workgroups for the matrix units' dense products | measured | no gain | 1,315.67 tok/s for 1,317.58 | — |
| A long piece's limbs made once, ahead of the matrix units' products | measured | not taken | the largest product 3,408 us for 3,765 in Q8_0 and 3,692 for 4,225 in Q5_K, 4,249 for 4,167 in Q6_K; some 2% of a read at most | 2026-12-12 |
| NVIDIA's matrix units for a run's products of fewer than 512 positions | measured | lost | 32.6 us a position for 24.4 in pieces of 150 | 2026-12-18 |
| NVIDIA's matrix units for the experts by expert in pieces of fewer than 1,024 positions | measured | lost | 1.93 us a pair for 1.71 in pieces of 512 | 2026-12-18 |
| A long piece's limbs made once, ahead of NVIDIA's matrix units' products | measured | lost | 19.973 us a position for 16.425 at 2,048 positions | 2026-12-18 |
| NVIDIA's arrangement of the units' products on AMD's units | measured | lost | 8.066 us a position for 6.765 at 2,048 positions | 2026-12-18 |
| A piece's K-quant experts a thread a row, its 32 sums in one thread | measured | no gain | gate 4.82 T a second for the read's kernel's 5.35 in pieces of 2,048 | 2026-12-19 |
| Those experts a thread a row with the next unit's codes asked for ahead | measured | lost | 0.619 us a pair for 0.577 in pieces of 2,048 | 2026-12-19 |
| Two rows a thread for the experts a thread a row in parts | measured | lost | 0.363 to 0.419 us a pair for 0.344 in pieces of 2,048 | 2026-12-19 |
| More pairs a column (24, 32) for the experts a thread a row in parts | measured | lost | 0.358 and 0.392 us a pair for 0.303 in pieces of 2,048 | 2026-12-19 |
| A unit's weights decoded before its products, in those kernels | measured | lost | the gate 2.157 ms for 1.613 in pieces of 2,048 | 2026-12-19 |
| The next unit's inputs read a word a line ahead, for the scalar cache | measured | lost | 0.350 us a pair for 0.297 in pieces of 2,048 | 2026-12-19 |
| A pair's inputs read a vec4 at a time, an exclusive or for an add | measured | no gain | 0.308 us a pair for 0.298 in pieces of 2,048 | 2026-12-19 |
| Down's inputs at the pairs' own rows, without their table | measured | lost | 1.712 ms for 1.645 in pieces of 2,048 | 2026-12-19 |
| The pairs past a column's left out by branches in the loops | measured | lost | 0.366 and 0.447 us a pair for 0.295 in pieces of 2,048 | 2026-12-19 |
| A second copy of the kernel for columns of few pairs | measured | not taken | 0.398 us a pair for 0.431 at 150 positions, 0.306 for 0.296 at 2,048 | 2026-12-19 |
| Gate and up in one kernel with the activation | measured | no gain | 3.545 ms for 3.605 in pieces of 2,048 (kbench) | 2026-12-19 |
| The experts a thread a row on UD-Q5_K_M's and UD-Q4_K_XL's short pieces | measured | lost | pieces of 150 768.1 tok/s for 845.6 (UD-Q5_K_M), 788.19 for 868.70 (UD-Q4_K_XL) | 2026-12-19 |
| The matrix units' experts in columns of 16 pairs | measured | no gain | UD-Q5_K_M's 100,000 tokens 1,436.08 tok/s for 1,415.10 and 1,430.56 | 2026-12-19 |
| Two stages of workgroup memory for AMD's placed kernels | measured | lost | 185 to 249 registers for 135; a layer 8.331 us a position for 6.085 | 2026-12-19 |
| Tiles of 4 x 2 a subgroup, or workgroups of eight subgroups, for the placed kernels | measured | lost | 4 x 2: 14.767 us for 6.238 (four subgroups), 6.151 for 5.973 (two); eight subgroups 7.648 for 5.933 | 2026-12-19 |
| Each limb's sum begun at the bits of 1.5 2^23 (no shifts or conversions) | measured | no gain | +24 registers; 5.993 us for 6.047 and 5.996 | 2026-12-19 |
| A placed kernel's B loaded by the units from the limbs made ahead in memory | measured | lost | Q5_K's largest product 6.891 ms for 6.414 with the limbs copied through workgroup memory | 2026-12-19 |
| The limbs made once ahead for the placed kernels | measured | not taken | Q5_K's largest product -10%, the others the same or slower; some 1% of a read for 19 MB of VRAM | 2026-12-19 |
| Every product's row tiles first across its positions | measured | lost | a layer 6.520 us for 5.940; kept for products of 16 blocks a row or fewer | 2026-12-19 |
| The limbs' bytes turned about as SWAR words or as shuffles of byte vectors | measured | no change | the driver emits the same 189 instructions a block | 2026-12-19 |
| Padded rows for the units' tiles in workgroup memory | looked at | not needed | a 16 x 16 tile of limbs or weights is already 256 bytes in a row of workgroup memory, read by `ds_load_b128` | 2026-12-21 |
| The limbs stored as words, not bytes | looked at | nothing to do | the driver already stores them as `ds_store_b32` and `ds_store_2addr_stride64_b32`, none of 8 bits | 2026-12-21 |
| Workgroups of 256 and 320 rows for the placed kernels, the limbs made by their first subgroups | measured | lost | the 260-row products 0.767 ms for 0.714; a layer 6.492 to 7.403 us for 5.726 | 2026-12-19 |
| A long piece's attention with several keys a thread, its keys read several vec4s at a time, its queries by scalar loads | measured | lost | 7.5 to 39.7 ms for 7.2 on a real read's last piece | 2026-12-19 |
| A long piece's attention with its keys laid out by blocks of four positions | measured | no gain | 7.29 ms for 7.27 | 2026-12-19 |
| A long piece's attention asking for 1, 2, 4 or 16 values at a time | measured | lost | 7.8 to 14.3 ms for 7.2 | 2026-12-19 |
| The indexer's long scores with their queries asked for in batches | measured | no gain | the driver makes the same code | 2026-12-19 |
| The delta rule's walk in other batches, two positions a thread, or the next chunk asked for ahead | measured | lost | 0.81 to 1.78 ms for 0.79 | 2026-12-19 |
| A turned product's units asked for ahead, or several rows a thread | measured | lost | 274 us a layer for 44.6 with the units ahead | 2026-12-22 |
| UD-IQ4_XS's VRAM experts with their rows turned, as the linear layers' input matrix is | priced in kbench | not built | a layer 69.2 us for 72.3 at 4 positions, 102.9 for 125.8 at 8, but 32.3 for 31.2 at 1 and 48.7 for 44.6 at 2; a read's 0.347 us a pair for 0.334: some 0.2 to 0.4% of the writing | 2026-12-22 |
| Other parts of the next weights read beside a mixer's down product | measured | lost | 5.78 to 6.00 ms up to the picks for 5.75 beside the up product and 5.84 with none | 2026-12-22 |
| The mixers' down products with 2 or 4 rows a workgroup in a short run | measured | no gain | 7.5 us for 7.6 at 4 positions, 9.9 for 9.5 at 8 | 2026-12-22 |

The unnamed lists at the head of this area, one a pass of kernel rewrites that kept the bits and did not pay, have no title and no row here.

### A step's commands and a prompt's trades

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| Encoders filled with a step's commands at the load | measured | no gain | 10.1 to 10.5 ms | — |
| The next step's commands made all at once after the first step's layers | measured | no gain | 11.9 ms | — |
| The prompt's last piece making the next step's commands | measured | no gain | 18 ms after the prompt | — |
| The scratch for the 35B's pieces | measured | lost | 429.43 tok/s at 32, 422.79 at 16, 413.04 at 8, where none gave 429.06 | — |
| The delta rule with its state in registers | measured, priced | not built | 519.72 tok/s for 485.81 to 490.20 | — |
| A prompt's piece that trades nothing with VRAM | measured | lost | 285 tok/s for 395 | — |

### Small things in the server

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| Qwen's own sentence before the end of thinking at the cap | — | no gain | 22 more tokens | — |
| Temperature 0.6 for code | — | no gain | changed no call and no task | — |
| A history written by a script, to show the model copying the server's note into a new call | measured | no gain | the script's histories 0 of 5, 0 of 12, 0 of 6; the real session 5 of 23 calls | — |
| A parked conversation copied on the CPU pool's threads, on Windows | measured | no gain | 17 switches in 3.1 s for 4.7, the reads after them 1.5 s longer | 2026-12-17 |

### The machine

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| Heat as why the CPU's experts slow in a sitting | measured | no gain | 66.3 to 66.8 GB/s at its start and at its end | — |
| The fabric clock at 2,133 MHz | measured | no gain | 45.2 us an expert against 45.7 | — |
| The engine's work on the card's compute-only queue | measured | lost | 227.46 and 216.09 tok/s for 241.08 and 230.09; 219.80 at the driver's high priority | 2026-12-22 |
| The engine's process at a higher class for the GPU or the CPU, beside other windows' drawing | measured | nothing clear | 207.15 and 217.86 tok/s for 214.85 | 2026-12-22 |

### The CPU's kernels

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| A decode by shifts for the AVX2 path | measured | lost | 2.124 ns a block in the cache for 1.680 | 2026-12-05 |
| A K-quant expert's call of one on the CPU: rows one at a time, or down in as many tasks as gate and up | measured | no gain | 45 to 57 us for 45 to 59 | 2026-12-06 |
| The CPU's product of an IQ4_NL expert in tiles with all of its vectors in one decode | measured | kept in part | 16 vectors 0.993 to 2.913 | 2026-12-06 |
| A K-quant call's tasks in other sizes | measured | no gain; overturned in part on 2026-12-13 | 128 to 179 us for 121 to 164 | 2026-12-08 |
| A K-quant call's tasks of 16 or 64 rows with the wake-ups shared | measured | no gain | a call of four 170.8 and 158.2 us for 160.3 | 2026-12-13 |
| K-quant codes widened within each 128-bit lane | measured | lost | 51.0 to 51.3 for 33.0 to 33.6 | 2026-12-08 |
| K-quant tiles on the down's rows, and at four vectors | measured | kept in part | 10.12 in tiles for 8.65 without | 2026-12-08 |

### A pass's first draft step

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| The drafting head reading the latest positions alone | measured | lost | 171.94 and 171.67 tok/s against 181.05; 11,288 passes for 10,240 | 2026-12-16 |
| A chain of fewer draft steps after a short run | measured | no gain | 246.66 tok/s against 246.27 and 245.65 | 2026-12-15 |
| The moves' copies and the head's catch-up as what delays a pass's first draft step | measured | no gain | the catch-up 0.05 ms of it, the moves' copies none | — |
| The first draft step on a guess behind the output, as the 3.6% it was priced at | measured | kept in part | 1 to 2% for 3.6% priced | — |
| The head's draft step: its ten largest merged in workgroup memory, its attention in 16 parts a head | measured | lost | 110.17 against 111.09 | 2026-12-07 |

### A long context's old keys and values in RAM

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| Keeping every position's keys and values in RAM and a cache of the indexer's chosen blocks in VRAM | — | kept in part | 104.12 tok/s against 100.85 at 230,000 positions | 2026-12-05 |
| The cache's blocks found in fewer steps | measured | no gain | 157.35 tok/s for main's 156.28 | 2026-12-10 |
| The indexer's scores in chunks of a piece | measured | lost | 184.54 and 192.91 tok/s for main's 188.16 and 195.75 | 2026-12-10 |
| A sparse layer taking a neighbour's indexer choice (lossy) | priced | not built | some 0.7% of a session | 2026-12-11 |
| A run that finds every block in the cache stopping its slots' choice there | measured | too small | 92.0 us for 144.2 over ten layers, where a run seldom misses none | 2026-12-11 |
| A cache of half the size, for 360 more experts in VRAM, on UD-Q5_K_M | measured, a real session too | no gain: off again | a drawn chat's passes 1.5% shorter at 106,000 positions and 3% at 138,000; a reply that copies its context 5.5% faster at 85,354 and 5.1% at 150,000; a real session's passes 0.4 to 4.2% longer from 40,960 to 81,920 and 1.5 to 5.7% shorter past them | 2026-12-13 |
| The buffers sized for the whole context grown with it | measured by emulation | too small on a drawn chat; overturned on a reply that copies its context | 270 more experts: a drawn chat's passes inside the spread of the runs without; the copied reply 200.20 tok/s for 183.21 | 2026-12-13 |

### A pass's commands and the CPU's pool

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| A checking run's commands made only while its picks were not there | measured | lost | 1,283 late layers in 97 runs of two, for 611 | — |
| A run made ahead in one command buffer with its output | measured | lost | 1.415 ms after the CPU's last sum against 1.235 | — |
| Two layers of the next runs' commands after a CPU part, where the time seemed to allow | measured | lost | 7% of their layers (281 in 97 runs of two) | — |
| Every worker of the CPU's pool looking for the next call | measured | lost | 108.75 tok/s against 111.24 | — |
| Smaller tasks for the CPU's experts | measured | no gain | 37.4 to 44.1 us and 39.2 to 53.5 against 40.7 to 47.8 | — |
| A run's read-ahead and n-gram rows after its first submission | measured | lost | 0.174 ms a run of one position against 0.058 | — |
| Every worker of the pool looking through a written run's layers | measured | lost | 87.99 tok/s against 90.67 | 2026-12-07 |
| A checking run of two positions in halves | looked at | not built | a multiple of 32 bytes; padding those rows was not tried | 2026-12-07 |
| A pass of eight positions in halves, where the GPU waits a third of it for the CPU | measured | no gain | its layers 27.26 ms for 27.82, the reply 187.56 tok/s for 199.80 | 2026-12-13 |
| The thread that makes the next runs' commands waiting out the pool's calls | measured | lost | 87.08 against 94.40 and 94.70 | 2026-12-07 |
| The CPU taking some of VRAM's experts in a written pass; a layer's late experts added a layer later (lossy) | priced | not built | about 1%, 2.4% at most; 1 to 1.5% | 2026-12-11 |
| A run of four's commands made ahead | measured | lost; every length with the output in the layers' command buffer 1% more for 150 MB of VRAM (0.85% for 222 MB at a context of 262,144), not the default | 211.60 and 212.93 tok/s against 213.72 and 213.86; 251.74 and 251.75 against 248.75 and 249.38; 196.10 and 196.12 against 195.01 and 193.91 | 2026-12-08, 2026-12-15 |
| A long checking run's commands behind its last layer made during its layers | measured | too small | 0.05 ms of a pass of 15 to 19 | 2026-12-10 |
| The app's engine without its timing (`KEYHOLE_TIMES`) | measured | no gain; corrected on 2026-12-22: a drawn reply lost 0.8% by it, mended | 219.91 and 220.24 tok/s without, 222.84 and 222.70 with | 2026-12-12 |
| The cache warm-up in every run on the files in 4 or 5 bits | measured | no gain; beside the experts it pays only with recorded commands, which are off | 168.66 tok/s against 168.72 by the CPU's share | 2026-12-13 |
| The pinned pool (`KEYHOLE_POOL_PIN=1`) by default, after the shared wake-ups | measured, a real session too | no gain beside the app: off again | UD-Q5_K_M written 1.3 and 2.3% more, its long read 2% less within a 7% spread; on a reply that copies its context at 85,354 positions 192.72 tok/s for 187.8, UD-IQ4_XS 268.33 for 260.61; in a real session an expert 43.1 us for 43.4 and a call 18 us for 22: under 1% | 2026-12-13 |
| The pool's wake-ups shared, alone, outside the engine | measured | no gain there; kept, as it gains in the engine | a call of one 68.5 us for 64.1 | 2026-12-13 |
| The GPU's share of a written pass's RAM experts, fetched by the copy engine (built and taken out) | measured | no gain | the same 1,100 tokens 182.27 and 185.81 tok/s with it, 182.24 and 187.20 without | 2026-12-13 |
| The moves kept out of the CPU's expert window | measured | not built | the CPU's experts some 2.5% slower beside the moves: at most 0.3 ms of a pass of 8 of 38.0 | 2026-12-13 |
| A written pass's commands recorded once and played again (`KEYHOLE_RAW_RUNS=1`) | measured, in real chats too | off: 2.4 to 2.6% faster, but it had the GPU reset in long chats | four chats past 81,920 positions died after 400 to 4,702 passes; one without it went on for 34,387 | 2026-12-22 |
| The cache warm-up behind the VRAM experts in every run, with recorded commands | measured | lost; beside them it is kept there, and the recorded commands are off | 170.47 and 170.35 tok/s for 171.42 and 171.95; beside them 173.64 and 172.97 for 171.74 and 172.44 | 2026-12-22 |
| A recorded run's kernels put in another order, those that need nothing of each other under one barrier | measured | too small | 621 barriers for 632, 5.86 ms up to the picks for 5.89 | 2026-12-22 |
| A recorded run's barriers for the next stage alone | measured | no gain | 5.86 ms for 5.86 | 2026-12-22 |

### A picture's encoder

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| The attention through workgroup memory without the rescale where the maximum stays | measured | no gain | 317 to 320 ms of a screenshot's attention for 316 | 2026-12-17 |
| Four keys' sums side by side in that attention | measured | too small; the scalar loads took its place | 305 ms for 316 | 2026-12-17 |
| 128 and 256 queries on one tile of keys | measured | no gain | 295 and 316 ms for 305 | 2026-12-17 |
| Eight numbers a scalar load in the attention | measured | no gain; one way of writing it ends the driver's compiler | 150 to 153 ms for 152 | 2026-12-17 |
| A product's next block asked for before a block's multiply-adds | measured | too small | the four products 236 to 241 ms for 245 to 247 | 2026-12-17 |

### Tuning a card's kernel shapes

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| Q5_K's batch product as built on the RX 7900 GRE (`q5k@2048=built`) | measured | no gain | reading +0.4% and +0.6% in the first verdict's session, -0.6% to -1.3% in this one's, for 7% to 13% in the search | 2026-12-19 |
| The verdict's runs timed as they come after a change of set | measured | lost | the defaults against themselves -1.24% (noise 1.12%) | 2026-12-19 |
| The bits compared from the first run after the timed session | measured | lost | the defaults against themselves parted at position 312 | 2026-12-19 |
| The verdict's pieces each read once, the arm by its place in its text | measured | lost | the defaults' first arm's pieces 8.6% cheaper than its second's: the depths, not the PC | 2026-12-19 |
| Every piece of the verdict read by the three arms | measured | too slow for what it tells | 49.5 s of session for a reading noise of 0.11%; every third piece, 29.7 s for 0.14% | 2026-12-19 |

### On an RX 9070 XT and a Ryzen 9 5900X

| Idea | How judged | Verdict | The number that decided it | When |
|---|---|---|---|---|
| The CPU's pool on fewer threads | measured | no gain | 0.8 tok/s faster: the runs' spread | — |
| UD-IQ4_XS's experts by expert on the matrix units | measured | no gain | 778.13 and 750.42 tok/s for the row kernel's 774.17 and 766.93 | — |
| The scratch from RAM at the default load | measured | lost | 759.71 and 772.05 tok/s for 781.97 and 768.56 | — |
| The scratch's own room in VRAM (a switch, built and taken out) | measured | lost | 1,054.6 tok/s for 1,409.4; the code reply 58.0 for 118.3 | 2026-12-13 |

## Index by area

One line an area; every entry is below, in the order listed. Overturned ones are marked.

- [Reading from the drive](#reading-from-the-drive): reading ahead on the next layer's router; one-piece experts; guessing misses from the last token; reading ahead the runners-up; five reads in flight; ordinary stores for the moves' leavers; a deeper line for a short prompt's pieces; counting an expert as held a token late.
- [What RAM and VRAM hold](#what-ram-and-vram-hold): rules for what leaves RAM; the router's scores as worth; a warm-up from the served text; a table of experts picked together; the processor's cache as a tier (priced, then built); leaving out the lightest experts; one benchmark for every question; fewer moves, and 8 moves in exact mode (Flash-Next's; Qwen4-35B-A3B's 4-bit-experts file moves 8 since 2026-12-06); shared batch buffers; the moves that arrive late packed at once on their own thread, and 16 of them a step; the cache as a tier on Qwen4-35B-A3B by a layer's lately used experts; a pair's first piece's moves arriving late; the driver's command memory made at the load for fewer encoders, or with a dispatch that binds; no runs made ahead, for less command memory; a learned guess of a token's misses; the processor's cache keeping the CPU's experts between passes on UD-Q5_K_M; the moves counting an expert once a pass, or the positions taken back; the drafting head's idle keys and values as a second home of every layer's experts; RAM's experts each at its own size as every start's way; the moves' rule with more moves, with counts at two time scales, with copies left in RAM, or with four layers a buffer; 12 encoders at the load; a layer's likely experts read into the processor's cache ahead, on UD-IQ4_XS.
- [Fewer bits](#fewer-bits): all fixed weights in 4 bits; 3-bit experts in RAM; the output matrix in two steps, in the lab and with a bound by proof; GPTQ-style rounding; 8-bit experts beside 4-bit ones; `qwen-lean` as the default; Q4_0 or a table of levels; lossless packing; factored experts; the fixed weights and experts coded without loss (UD-IQ4_XS).
- [Several tokens a pass](#several-tokens-a-pass): **the drafting head in the default mode (overturned on 2026-11-30: the default mode now takes it)**; a lighter head; drafts copied from the context; more drafts a pass; the head's output over a list as the default; the next layer's mask before B's experts; B computing A's experts first; drafts coupled to the sampler's draw; drafts kept by rejection sampling; drafts by the draw's number; the head's list with the tokens the model writes; the head's list cut to its first 16,384 tokens, with the tokens the context holds; a pass past 8 positions; block verification of a drawn chain; copies by counts, across sessions, or over the head's chain; copies past a file's line numbers; the head's floors raised deep in a context; draft trees; lower floors for a drawn reply's drafts; block verification on them; the head's ten at another temperature; other numbers than the head's probability to stop by.
- [The mode that never waits](#the-mode-that-never-waits): waiting less than for the heaviest missing pick; other stand-ins; never waiting on Qwen4-35B-A3B; its experts in mapped VRAM; drafts copied from the context.
- [Prompts](#prompts): smaller and larger batches; lent rows in the launchers' modes; more threads for a prompt's n-gram rows, and its readers without a lock; a short piece's VRAM experts by expert; the scratch where VRAM holds few experts; a piece's CPU sums written over the pool; a piece's moves before their layer copied a chunk at a time; the card kept busy where its wait is short; the card kept busy on today's AMD driver, and on an NVIDIA card; the scratch's RAM taken beside a read more gently; a long read's scratch from fewer positions; pieces of 8,192; the CPU taking VRAM's experts; the balance fitted to faster experts by expert; the long run's indexer scores in other forms; K-quant experts a thread a row in other packings; the scratch from RAM at any load (overturned in part); the balance's GPU pair at 0.74 us on UD-Q5_K_M; a long piece's moves laid out by the GPU; a checkpoint at any position by replaying the delta rule; around a session's reads after its replies: RAM's copies of moved experts, a piece alone balanced or moving after its layer, the leavers read back at once, trades by picks alone, pieces of 256 as long ones, a short piece without its halves, a lead of 16 in a session; the experts by expert as built for the packings under 4 bits; around a prompt's n-gram rows: a list held from the load, asked for before the read, pieces of 1,024 as long ones; a read's lone last piece cut into an even pair.
- [Small things on the GPU](#small-things-on-the-gpu): several positions of a run sharing the keys and values their attention loads; kernel rewrites that kept the bits and did not pay, four on Flash-Next and seven at Qwen4-35B-A3B's shapes, and the sixteenth pass's; the twenty-first pass's fetches of more bytes, of other weights and beside other kernels; IQ4_XS's levels from workgroup memory for a prompt's read, and Q4_K's codes by one mask a word; IQ4_XS's levels picked from four words of signed bytes; the seventeenth and eighteenth passes' (a piece's attention with its queries read where used; a product's walk asking a word ahead; the halving by pairs on long rows); the nineteenth pass's (the convolution folded into the delta rule's relay; the indexer's product beside the attention's with no barrier; the attention by class reading its scores in loops, and its classes joined in registers; the relay of 2 or 8 threads a column; a step's new state written behind its picks); the twentieth pass's (a step's state written in place; a short run's products with several rows a workgroup; runs of 3 and 4 asking ahead in the larger products; the relay of Sᵀq̂ carrying the next position's Sᵀk̂); a written pass's hand-off written into RAM by its kernels in other forms (memory the card does not cache; every h′; h′ by hc_ffn_up's kernel); a K-quant sub-block's scale and minimum taken out of its sum; the delta rule's two sums as each group's own chain; the twenty-second pass's (a short run's experts each read once by kernels that scan its picks; down with the positions together, or asking for all its picks at once, or by eight threads a row; the shared expert's gate and up before the picks); a written run's experts each read once by kernels that find its shared experts on the GPU (down in three forms, and gate and up under six positions); on the matrix units, f16 limbs, larger tiles a subgroup, a block's four limbs summed apart, UD-IQ4_XS's and Flash-Next's experts by expert, other workgroups, and the limbs made once ahead of the products; on NVIDIA's units, pieces of fewer than 512 positions, the experts by expert in pieces of fewer than 1,024, and the limbs made ahead; NVIDIA's arrangement on AMD's units; for AMD's placed kernels, two stages of workgroup memory, tiles of 4 x 2 and workgroups of eight subgroups, the limbs' sums begun at the bits of 1.5 2^23, B loaded from the limbs made ahead, the limbs made ahead, every product's row tiles first, the limbs' bytes as SWAR words, and workgroups of 256 and 320 rows; the next layer's weights into the card's cache from a second queue, and loads past the caches (priced); a long piece's chunked delta rule with its chunk in workgroup memory, and its reads eight at a time; a piece's experts a thread a row in other forms (its 32 sums in one thread, the next unit's codes asked ahead, two rows a thread, more pairs a column, a unit decoded first, the next inputs read ahead for the scalar cache, a vec4 at a time, down's inputs without their table, the pairs past a column left out by branches, a second copy for few pairs, gate and up in one) and on UD-Q5_K_M's and UD-Q4_K_XL's short pieces; the units' experts in columns of 16 pairs; a turned product's units ahead, or several rows a thread; other fetches beside the mixers' products; the mixers' down products with more rows a workgroup; UD-IQ4_XS's VRAM experts with their rows turned.
- [A step's commands and a prompt's trades](#a-steps-commands-and-a-prompts-trades): encoders filled at the load; the next step's commands made early; scratch for the 35B's pieces; the delta rule in registers; a piece that trades nothing.
- [Small things in the server](#small-things-in-the-server): Qwen's own sentence at the thinking cap; temperature 0.6 for code; a scripted history to show the note copied into a call; a parked conversation copied on the CPU pool's threads, on Windows.
- [The machine](#the-machine): heat as why the CPU slows in a sitting; the fabric clock raised; the card's compute-only queue; a higher class for the engine's process.
- [The CPU's kernels](#the-cpus-kernels): a decode by shifts for the AVX2 path; a K-quant expert's call of one, rows one at a time or down in fewer tasks; an IQ4_NL expert's product in tiles with all of its vectors in one decode; **a K-quant call's tasks in other sizes (overturned in part on 2026-12-13: a task a thread, with the wake-ups shared, is kept)**, and of 16 or 64 rows with the wake-ups shared; K-quant codes widened within each 128-bit lane; K-quant tiles on the down's rows and at four vectors.
- [A pass's first draft step](#a-passs-first-draft-step): the drafting head reading the latest positions alone; a chain of fewer draft steps after a short run; the moves' copies and the head's catch-up as what delays it; the first draft step on a guess behind the output.
- [A long context's old keys and values in RAM](#a-long-contexts-old-keys-and-values-in-ram): every position's keys in RAM with a cache of the indexer's blocks in VRAM (`KEYHOLE_KVRAM`); built again since, free below its cache, it pays past some 150,000 positions; its blocks found in fewer steps; the indexer's scores in chunks of a piece; a neighbour layer's indexer choice (lossy, priced); its slots' choice stopped where a run misses no block; a cache of half the size for more experts in VRAM; the buffers sized for the whole context grown with it.
- [A pass's commands and the CPU's pool](#a-passs-commands-and-the-cpus-pool): a checking run's commands made only while its picks are not there; a made run in one command buffer with its output; two layers of commands a CPU part; every worker of the pool looking; smaller tasks; a run's read-ahead and n-gram rows after its first submission; every worker looking through a written run's layers; a checking run of two in halves; a pass of eight in halves; the commands' thread waiting out the pool's calls; a run of four's commands made ahead; a long run's commands behind its last layer made during its layers; the CPU taking some of VRAM's experts in a written pass; late experts a layer later (lossy); the cache warm-up in every run on the files in 4 or 5 bits; the pool's wake-ups shared, alone, outside the engine; the GPU's share of a written pass's RAM experts; the pinned pool by default; the moves kept out of the CPU's expert window; the cache warm-up behind the VRAM experts in every run; a recorded run's kernels in another order, and its barriers for the next stage alone.
- [A picture's encoder](#a-pictures-encoder): the attention through workgroup memory without its rescale, with four keys' sums side by side, with more queries a tile; eight numbers a scalar load; a product's next block asked for early
- [Tuning a card's kernel shapes](#tuning-a-cards-kernel-shapes): Q5_K's batch product as built on the RX 7900 GRE; the verdict's runs timed as they come after a change of set; the bits compared from the first run after the timed session; the verdict's pieces read once each, at their own depths; every piece read by the three arms.
- [On an RX 9070 XT and a Ryzen 9 5900X](#on-an-rx-9070-xt-and-a-ryzen-9-5900x): the CPU's pool on fewer threads; UD-IQ4_XS's experts by expert on RDNA4's matrix units; the scratch from RAM at the default load; the scratch's own room in VRAM.

## Reading from the drive

- **Reading experts ahead on the next layer's router** (measured, exact mode). The next layer's
  router, applied one layer early, finds 62% of that layer's ten picks, but of the experts it names
  that RAM lacks, only 18 to 31% are then picked. Reading 5 a layer ahead gave 20.3 tok/s for 21.6;
  10 a layer, two layers ahead, 14.0 for 20.3. Taken out. (`results/qwen.md`, "Exact mode's SSD
  part".)
- **Each expert in one piece in the file** (measured on the model file's reads). One read of 2,764,800
  bytes takes 0.77 to 0.85 ms, three reads of 921,600 take 0.70 to 0.79: the time is bytes over the
  drive's rate however they are asked for. The 68 GB file was never written. (`results/qwen.md`.)
- **Guessing a token's misses from what the same token used last time** (replayed): 2.2 of 25.6
  misses caught, for 11.8 reads. (`results/qwen.md`.)
- **Reading ahead the router's runners-up, the experts it ranks just below its ten** (replayed on the
  router's recorded best 64 of four texts, exact mode). Of the 11th and 12th that memory lacks, 4 to 6%
  are picked at the next token and a quarter within 32. Read in the drive's idle time and never in the
  way of a waited read, the best rule (the 11th to 20th that the text has used lately, 33 to 53 reads a
  token) catches 8 to 11 misses a token but saves only 2.5 to 4.0 of 17 to 30, because its reads push
  other experts out of RAM: +4 to 6% on that ideal clock. Charged what the drive measured for a waited
  read beside reads ahead (1.72 ms for 1.07), the cheapest row is worth -0.1 to +0.2 tok/s and every
  larger one is slower. Knowing the next token's picks, the same idle time would give 34 tok/s: the
  budget is there, the foresight is not. (`results/qwen-ahead.md`.)
- **Making a waited read faster by holding reads ahead to five in flight** (measured, a scripted
  session). The waited read took 1.54 ms instead of 2.23, but five in flight give the drive too
  little: experts read ahead arrived late, a token waited for them 2.37 times instead of 0.87, and a
  token waited 6.16 ms in all instead of 4.76. Taking the newest read ahead first was worse too (5.17
  ms). The store stays as it is. (`results/qwen-served.md`, "What a read that a token waits for
  costs".)
- **The moves' leavers put back into RAM with ordinary stores** (measured, the code reply). Taking
  the experts a written token's moves push out of VRAM back from the GPU's copy instead of the
  drive gains with any stores, but joined into place with ordinary ones the lines went to memory
  while the next layers' CPU experts read RAM: 47.2 us an expert for 44.9, and the main thread's
  encoding 4.72 ms a token for 4.37. Stores that bypass the caches keep both where they were (44.3
  us, 4.40 ms), and that is what is built (`results/qwen-kernels.md`, the fifth pass).
- **A deeper line of reads for a short prompt's pieces** (priced, not built). A piece of 330
  positions keeps the drive busy 86% of its 4.8 s at 8 reads in flight, at 3.7 GB/s; 12 to 32 in
  flight give 4.8 GB/s to the drive alone where 8 give 4.4 to 4.7, and a read that a written token
  waits for then takes 2.3 ms for 1.7. The two together could not take 15% off a short read.
  (`results/qwen-kernels.md`, the fifth pass; `results/qwen-served.md`.)
- **Counting an expert as held only from the second token after its read** (measured). A token
  waited 4.71 ms instead of 4.76, and 0.4 to 1.8 points more picks were stood in for: the router
  wanted the expert again a token later, and it was still on its way. From the fourth token it was
  worse on every count. (`results/qwen-served.md`, "Two trials outside the store".)

## What RAM and VRAM hold

- **Rules for which expert leaves RAM beyond the one the engine uses** (replayed). The rule the
  engine keeps, a count of uses weighed against the time unused, reads 14% fewer experts than "the
  one unused the longest" on recorded routing (27.8 reads a token to 23.9), where a rule that knew the
  future would read 12.4. Nothing else tried closed more of that gap: what is missing is foresight,
  not a better rule. And in the engine, on two 250-token replies, the kept rule itself was worth a few
  percent either way. (`results/qwen-keep.md`; `results/qwen.md`, "A long prompt".)
- **The router's scores as an expert's worth in what RAM keeps** (replayed). An expert ranked 11th to
  12th (or 20th, or 32nd) counted as part of a use: 1.8% fewer reads at best (17.0 a token to 16.7 on
  code), worse as the runners-up weigh more. Being ranked just below the cut does not make an expert
  one that will be picked. (`results/qwen-ahead.md`.)
- **A warm-up recorded from the kind of text to be served** (replayed). Worth less than half a read
  a token of what is written, whatever its kind or length; the first prompt sets VRAM by its own
  picks and washes the start out. Under the moves the engine makes, the warm-up file moves VRAM's
  share by 0.3 to 0.5 points. (`results/qwen-keep.md`, "What the warm-up file is worth";
  `results/qwen-hot.md`, "The warm-up".)
- **A table of which experts are picked together** (replayed). At 8 moves a token it adds 0.3 points
  of VRAM's share on a real session, about 0.15 ms a token. It knows the next token; a move needs the
  next hundred. (`results/qwen-hot.md`, "Co-activation".)
- **The processor's cache as a tier** (measured): pull the next layer's likely experts from RAM into
  the CPU's cache while the GPU works. In the cache an expert takes 23 to 27 us instead of 44 to 46,
  but the best guess names only 48 to 51% of the CPU's picks with four read a layer. That would save
  about 1.06 ms a token on the code reply (0.83 with the lighter weights) before the tier's own costs:
  a second hand-off a layer, the next layer's router on the GPU, and two to four threads reading
  beside the rest. With those to pay, it was judged short of the 1 ms it had to clear, by a thin
  margin. It would come back with a guess that names 70%. (`results/qwen-kernels.md`, "The
  processor's cache as a tier, measured again".)
- **The processor's cache as a tier, built** (measured, the code reply, three jobs). The pool's
  lookers read a layer's first 3 experts by the next router run one layer early (41% of the CPU's
  experts named) into the cache while the GPU computes the layer's picks. The CPU's experts lost
  0.5 to 1.4 ms a token (43.8 us an expert for 45.6), but the main thread's encoding gained 0.7 to
  1.2: the token was 1.1 to 1.7% faster where the product of the hit rate and the cache's saving
  promised 3.7%. Not kept (`results/qwen-kernels.md`, the sixth pass).
- **Leaving out a layer's lightest experts** (counted on the router's weights). The ten weights are
  flat, from 22.6% of a layer's mixture down to 5.8%, and 90% of the weight needs 8.8 of the ten in
  every layer: there are no light ones to drop. (`results/qwen.md`, "What routing looks like".)
- **The same benchmark for every question** (a lesson, measured). On a reply that continues its own
  code prompt, VRAM already served 60 to 66% of the picks and moves gained nothing (32.7 tok/s
  without, 31.9 and 32.3 with 2 and 4), so moves were left off in the default mode. Replayed on a
  real session's routing, that left VRAM serving 16% of the written picks; the replay of sessions and
  then a scripted session showed what the code benchmark hid. (`results/qwen.md`, "Real sessions".)
- **Fewer moves a token** (measured). 4 moves for 8 made a session of short replies 7% faster (33.3
  tok/s for 31.0) and a long reply 4% slower (35.8 for 37.4): no number is better than 8 everywhere.
  (`results/qwen-served.md`, "Two trials outside the store".)
- **8 moves a token in exact mode** (measured): slower on every request, because each expert that
  leaves VRAM is read back on a drive the token waits for. Exact keeps 2. (`results/qwen.md`.) Where
  RAM holds every expert VRAM lacks (Qwen4-35B-A3B's 4-bit-experts file at 16 GB) none that leaves is
  read from the drive, and since 2026-12-06 a step there moves up to 8, which arrive late
  (`results/qwen4-35b.md`, "The moves that arrive late").
- **Sharing a batch's buffers between kinds of layer** (priced). It would give about 80 experts'
  room, 0.1 to 0.3 ms a token. Against it: a mistake about which buffer is in use when would hide in a
  long piece, where the bits cannot be held against each other and only the picks and the KL stand
  guard. Not taken. (`results/qwen-kernels.md`, "A batch's rows".)
- **The moves that arrive late, packed at once on a thread of their own** (measured, 2026-12-06):
  the thread that packs a written token's moves packed each job as soon as it was given, alone,
  beside whatever the run did. A pass of one position then waited 0.32 ms for its rows where it
  waited 0.14, and the GPU waited 0.95 ms a token for the CPU's sums where the build before waited
  0.73 (113.35 tok/s against 105.23 in one sitting where the build before ran slow, so the tok/s
  says little). Packed instead once the next run's layers are done, over the pool, while the GPU
  computes the output, the thread packed beside a run's layers in 1 of 249 to 404 jobs, and the
  rows took 0.14 ms again. (`results/qwen4-35b.md`, "The moves that arrive late".)
- **16 moves a step for 8, where they arrive late** (measured, one run each beside 8 in the same
  job): RAM's share of the written picks 7.7% for 8.0% at 5,388 experts in VRAM, 16.5% for 18.0% at
  2,825, 12.1% for 13.5% at 3,955 drawn; but planning took 0.22 ms a pass for 0.12, the packing 1.1
  ms a job for 0.9, and a run's wait for a late copy 0.11 ms for 0.06. Written: +1.5% at 5,388, -3.1%
  at 2,825, +1.1% and +1.9% drawn at 5,388 and 3,955, inside the runs' spread (3 to 5%). Kept 8.
  (`results/qwen4-35b.md`, "The moves that arrive late".)
- **The processor's cache as a tier on Qwen4-35B-A3B, by a layer's lately used experts** (replayed,
  2026-12-06: `lab/qcachetrace.py` on the routing of the session-like prompt's 10,000 tokens and
  1,200 drawn ones, with the engine's rule for what VRAM holds and 8 moves a token). The experts RAM
  holds that a layer used most lately, read into the cache before the layer's picks are known, name
  few of the experts the CPU then computes: four a layer name 25.4% of RAM's picks where VRAM holds
  5,388 experts, 22.7% at 3,955 and 19.6% at 1,899 (what a full context of 262,144 leaves), 0.17,
  0.29 and 0.54 experts used of the 4 read; eight a layer 36.2%, 33.0% and 29.4%. Of RAM's picks
  11.8 to 18.0% were experts the layer had used at the token before, 37.8 to 53.5% within the last
  16. The tier comes back with a guess that names 70% (the two entries above). Not built.
- **A pair's first piece's moves arriving late** (replayed, the chat prompt, 2026-12-06): the moves
  a prompt's piece makes once a layer is computed serve the next piece to use the layer, and in a
  pair that is the pair's second piece, a few milliseconds later. Arriving after the pair instead,
  they would leave the CPU 11.68% of the prompt's (expert, position) pairs for 9.17% at 5,388
  experts in VRAM and 19.27% for 16.67% at 3,955. So only a piece alone's and a pair's second
  piece's go by the moves' thread. (`results/qwen4-35b.md`, "A prompt's moves off the read's
  critical path".)
- **The driver's command memory made at the load for fewer encoders** (measured, 2026-12-08, a
  served session of Qwen4-35B-A3B's 4-bit-experts word as the app loads it, `lab/vramgrow.py`): with
  80 encoders' blocks made at the load (161.5 MB), the session's VRAM still grew by 178 MB, 155 of
  them over the first reply; with 110 (224.4 MB), by 43. 110 kept. (`results/qwen-vram.md`, section 6.) Written runs
  whose commands are recorded once (`KEYHOLE_RAW_RUNS=1`, off) take no encoder, and 30 are made there: 97 more experts in
  VRAM, 44 MB of growth over a session for 37 (`results/qwen4-35b.md`, "A pass's commands recorded once and played
  again").
- **The encoders made at the load with a dispatch that binds** (measured, the same session): the
  steps of 1 MB that still come in a session looked like the driver's second kind of block, for
  what a dispatch binds, which an encoder of a dispatch of no workgroups does not take. The 45
  encoders wgpu hands out first made with a dispatch of one workgroup instead: the load made the
  same 224.4 MB, and the session grew by 42 MB for 43. Not kept.
- **No runs made ahead, for less command memory** (`KEYHOLE_MADE_RUNS=1`, measured, a read of 3,404
  tokens and a reply of 1,500): the reply grew the engine's VRAM by 253 MB for 352. The runs made
  ahead were a third of it; the rest was each encoder keeping the most it ever made, which command
  buffers of three layers fixed (99 MB over the reply). Runs made ahead stay.
- **A learned guess of a token's misses, from h′** (replayed, 2026-12-11: `engine run ... --foresight`
  and `lab/foresight.py` on two traces of UD-IQ4_XS on an RX 9070 XT without the head, 1,500 written
  positions, the last 375 held out). A linear probe and a two-layer MLP a layer, on h′ and the picks, rank
  the experts VRAM does not hold; VRAM held 94 to 96% of the picks, 0.3 misses a layer a token. The next
  token's misses: with sixteen a layer the linear probe names 33.4%, the MLP 28.9%, the experts picked now
  35.6%. The same token's at the next layer (the cache tier's horizon): the linear probe 39.2% with four a
  layer, under the next layer's router run one layer early (48 to 51%, above), and 60.6% with sixteen, under
  the 70% the tier needs, for 47 MB of weights read a token. The probes overfit on so few positions; more
  traces of more kinds of text before it comes back. (`results/foresight.md`.)
- **The processor's cache keeping the CPU's experts from one pass to the next, on UD-Q5_K_M** (priced, 2026-12-13).
  The Ryzen 7 7800X3D's 96 MB L3 holds some 41 of the file's experts (2,301,952 bytes). The CPU reads each RAM expert a
  run picked once for all the run's positions (`cpu::experts_many`), so a pick could be served from the cache only by a
  read of the same layer's expert in an earlier pass, and between the two the CPU reads the RAM experts of the other 39
  layers of at least one pass. In a real session in the app's chat at contexts up to 153,000 (its hand-off
  tables, `python -I lab/shareprice.py LOG 610`), a pass read 1.07 RAM experts a layer in runs of one position (98 MB a
  pass), 2.14 in runs of two (197 MB), 4.46 in runs of four (411 MB) and 10.39 in runs of eight (956 MB), and a step's
  moves read some 8 more (18 MB). So between two reads of one expert the CPU read 96 MB or more of others even in runs
  of one position, and 190 to 930 MB in the rest: a cache of the L3's size that keeps the latest serves none of the
  written picks, and the L3, which keeps what the cores' own caches evict, keeps in that order. A fixed set kept there,
  the rest read past it, would add at most 41 experts to VRAM's 3,309 to 3,456 at that load, and 360 more in VRAM
  moved the writing by 1.5% at most ([results/kv-ram.md](../results/kv-ram.md), "The cache's size against the experts
  it keeps in VRAM"). Reading the next layer's likely experts into the cache: the entries above. Not built.
- **The moves counting an expert once a pass, or the positions taken back, on UD-Q5_K_M** (replayed, 2026-12-13:
  `engine run ... --passes` and `lab/placement.py` on replies of 6,000 tokens, a code one and a drawn chat one, at the
  app's load for 262,144, and the chat with 3,475 experts in VRAM for a deep context's count). The CPU reads a RAM expert
  once a pass however many positions picked it, but `tiers::Recent` counts it once a position. The replay chose the
  engine's pairs at every call but one of 5,312 and held its VRAM run by run. With the same 8 moves a position, counting
  an expert once a pass left the CPU 0.8 to 2.7% more RAM experts a written token (the further picks of a pass are the
  locality the moves live on); 1 for the first pick and 0.5 or 0.25 for the others, -0.2 to +1.6%. Counting the
  positions a pass takes back as positions that stayed, and moving on them, cut 6.2% on the code, 4.4% on the chat and
  8.0% at the deep context's count, with 16 to 23% more moves a token; the engine's own rule with 16 moves a position
  cut 2.6 to 5.2% with 6 to 15% more, and 16 moves a step was measured before with no gain (the entry above). Priced, the
  best is some 1.3% of the writing at the app's load and 2.4% at the deep context's count before its moves' cost. Not
  built. (`results/qwen4-35b.md`, "Counting an expert once a pass in the moves' rule".) The two together, counting once
  a pass and moving on the positions taken back (4.39, 3.09 and 6.19% fewer RAM experts with 0.7 to 3.5% more moves),
  were priced in time on recordings made again, against a bar of about 1% at the app's load set first: 0.41% on the code
  reply and 0.19% on the chat as a session begins, 1.91% at the deep context's count; the best rule of the table on those
  texts 0.78%, 0.41% and 2.14%. Not built (`results/qwen4-35b.md`, "Two losing rules together, priced in time before
  building"). Built on 2026-12-22 with trades across
  the two layers of a buffer, the positions taken back gave nothing at the app's load ("The moves' rule with the
  positions taken back counted", below).
- **The drafting head's idle keys and values as a second home of every layer's experts** (measured, 2026-12-17, in a
  build that was not kept, `KEYHOLE_SECOND_HOME=1`). At a context of 524,288 the head's keys and values past the
  context's end are the room of 526 experts of UD-IQ4_XS 85,000 tokens deep. One block of VRAM under both, bound as a
  fifth buffer of every layer's two expert kernels of a written run, held the experts a step's moves took out of the
  layers' own homes, copied there inside VRAM; the same bits from either home, and the same bytes as RAM's when read
  back. A recorded coding session's requests from position 80,000 on (19 reads, 19 replies of 20,039 tokens) wrote
  191.92 and 192.98 tok/s with it against 189.16 and 187.16 on main, 1.5 to 3.1%, and took 1.1 to 2.7% less time; a
  context of 262,144 wrote 200.28 and took 5.3% less. It has 526 slots for the 731 the shorter context gives the
  layers' own homes, and a prompt's piece cannot read it: either the moves keep the layers' own homes as they are
  without it, and it serves 2.2% of the written picks, or its experts stay in it (17.0% of them) and the reads lose
  the pairs those experts had on the GPU (424 a layer for 476, 880 for 998). A first form of its kernels, the
  decode's loop written twice under a branch, made the driver ask for one copy's loads one at a time (a layer's gate
  and up 35.1 us for 27.4). Not kept; the batch's rows as more slots and a piece's kernels reading it were not tried.
  (`results/qwen4-35b.md`, "A second home for experts on the drafting head's idle keys and values".)
- **RAM's experts each at its own size as every start's way** (measured, 2026-12-20, RX 7900 GRE): the layers of a
  file with packings under 4 bits differ by half their bytes, and a slot of RAM holds the largest (19.5 GB for
  GSQ-RCO Q3_K's 12.8 GB of experts). A store whose slots keep only their own expert's pages holds 3,584 of them in
  5 GB for 2,625 and gives the same bits. But each expert that enters has its pages made then: with the model's
  thread locking them, the code prompt right after a load read at 793 tok/s on UD-Q3_K_XL for 1,370 in whole slots,
  1,010 for 1,564 on GSQ-RCO Q3_K, 943 for 1,454 on GSQ-RCO IQ3_S (25.0 ms a layer "waiting for the drive" for 3.9);
  with the thread that reads the expert locking them, 1,051, 1,256 and 1,215 (15 to 23% under whole slots' reads
  of that sitting). A load takes 3 s longer (the lock is
  tried on the whole room, then given back), and the GPU cannot take such RAM as memory of its own. So it is a
  switch a start sets (`KEYHOLE_RAM_ROOMS=1`), which the app sets only where whole slots of the start's RAM would not
  hold the experts VRAM lacks; elsewhere slots are whole, as before. Not tried: taking the pages before the load's
  end, behind it. (`results/quants.md`, "RAM at each expert's own size".)
- **The moves' rule with the positions taken back counted** (measured, 2026-12-22, UD-IQ4_XS). With the two layers of
  a buffer trading with each other, which is kept, and the positions a pass takes back counted as uses that may move
  too, a replay of five recordings left the CPU 5.5 to 9.3% fewer RAM experts a token and the GPU 8.6 to 11.9% less of
  its wait, for 5 to 31% more moves. In the engine, with up to 16 moves a position (11,925 on one text for 9,022), the
  wait fell by 0.2 ms a pass, as the replay said, and the pass took as long as before: over 11 runs of one text the
  rest of a pass grew by some 0.09 ms for each move in it. With a longer memory (a use at half in 64 tokens for 32)
  and a larger lead (4 uses for 2) the same rule makes a third to a half fewer moves for about as many picks served
  from VRAM: 168.70 and 170.76 tok/s for 166.03 on 3,600 followed tokens with 4,554 experts in VRAM, as a full context
  leaves, but 183.7 for 186.4 and 187.9 for 188.2 with the 5,511 of a short context. So it is a switch,
  `KEYHOLE_TRADES=back`, and not the default ([results/qwen4-35b.md](../results/qwen4-35b.md), "Which experts trade
  places").
- **Other counts and places for the moves** (replayed, 2026-12-22, the same recordings). Counts at two time scales, a
  use at half in 16 or 24 tokens and in 128 or 256: 1 to 5 points fewer RAM experts at the same lead, for more moves,
  and at as many moves no better than one scale of 64. A least-squares fit of the next 96 tokens' uses on eight
  half-lives and the drafts taken back explained 53% of their variance, where the one of 32 explains 50%. RAM keeping
  a copy of the experts that move into VRAM, in the 470 to 1,280 slots it has to spare, so that they need no copy
  back: 2 to 15% of the leavers found there first in, first out, 19 to 33% with the most used let go first. Four
  layers a buffer 1 to 3 points fewer RAM experts than two, and all of them 2 to 4: two layers' keys would have to lie
  in one buffer.
- **A layer's likely experts in RAM read into the processor's cache ahead of its picks, on UD-IQ4_XS** (measured,
  2026-12-22, on a Ryzen 7 7800X3D with 96 MB of L3, with every run's commands made ahead). Between two CPU parts the
  RAM's link has nothing to do for some 150 us. The next layer's router, run by the CPU in 8 bits on this layer's h′,
  named six experts outside VRAM, and three workers of the pool read their weights until the picks were there; a call
  then took the experts in the cache in between those from RAM. Six names held 35 to 80% of the RAM experts a layer
  then picked, in runs of eight positions to runs of one; of the experts the CPU computed 28% were there in time. But
  an expert of this file (1.71 MB) takes 21 to 25 us from the cache for 27 to 28 from RAM, since its arithmetic takes
  20 of them (Flash-Next's 2.76 MB saved 16.5 us an expert: the entry on that file). Alternated run by run in one
  process, a layer's time on the GPU's clock, the middle 90%: with 2.6 RAM experts a layer, as at a context of 150,000
  tokens, runs of four +0.2% and of eight -1.1%; with 4.0 (`--vram-gb 7`) -1.2 and -1.9%, and -2.9 and -2.2%. Six
  replies of 3,000 tokens: 231.96, 236.97 and 233.49 tok/s with it, 238.58, 233.08 and 233.01 without. The same bits.
  Some 0.3% of the writing for 660 lines and three busy cores: left out. Copying only the rows of h′ that the CPU
  needs out of the hand-off, once: nothing with the commands made ahead. Nine names for six and four workers for
  three: no faster.
- **12 of wgpu's encoders made at the load, where a written run's commands are recorded once** (measured, 2026-12-22).
  With `KEYHOLE_RAW_RUNS=1` (off) written runs take none of wgpu's encoders ([results/qwen4-35b.md](../results/qwen4-35b.md),
  "A written pass, on the CPU, on the GPU and in the app's window"), so the load makes 30 for 110. With 12, VRAM held
  23 more experts than with 30, but over a served session (reads of 31,227 and 75,228 tokens, a reply of 1,500, a new
  conversation) the engine's VRAM grew by 98 MB after the load, for 58 with 30 in that build. 30 kept.

## Fewer bits

- **All fixed weights in 4 bits** (measured in the lab). KL 0.27 on 400 tokens of Wikipedia and the
  same most likely token at 88% of positions: six times llama.cpp's own rounding, and 70% of that
  damage comes from the last 41% of the bytes. Only two projections are cheap for their size, and
  `qwen-lean` takes those. (`results/qwen-lossy.md`, "Recommendation".)
- **The experts RAM holds in 3 bits** (measured in the lab; the engine computes the form). As far
  from exact as never waiting (KL 2.7e-2 for 2.9e-2 on the same tokens) for half of what never
  waiting saves; under never waiting it saves no time. Not built for this model.
  (`results/qwen-lossy.md`, "The experts in 3 bits".)
- **The output matrix in two steps** (measured in the lab): 4-bit scores, then the stored rows of
  the best candidates. A 4-bit score is off by up to 2.6 logits while the 20 best lie about half a
  logit apart, so no count of candidates is safe by argument; a rule that is safe given a measured
  bound needs 80 to 430 rows a token. Worth about 0.75 ms, and it would move every gate. Not built.
  (`results/qwen-kernels.md`, the third pass.)
- **The output matrix in two steps with a bound by proof** (measured, 2026-12-08, Qwen4-35B-A3B's 4-bit-experts
  file, whose output matrix is Q8_0, with the head of 2026-12-07, `--draft 8`, `KEYHOLE_DEEP=0.9`; on and off in turn
  in one rig job each, the same text). Every row's score from an IQ4_NL copy made at the load (286 MB of VRAM, 4.3 s),
  each row's bound (|e| + 1e-4 (|w8| + |w4|)) |h| with e the copy's error, the threshold from the rows' lower bounds,
  and the rows whose upper bound reaches it computed again with the product kernel's own sums, over the scores. The
  same text on and off, but a bound by proof takes the row's whole error as if it all lay along h, some 45 times (the
  square root of 2,048) a score's error by arithmetic (its median 0.061 of |h|, about 12 logits): 1,747 rows a position computed again where the most likely token is written, 184,304 of 248,320 where
  the text is drawn with top-k 20. The code prompt's 3,000 tokens of the most likely token: the output on the GPU's
  clock 1.10 to 0.80 ms a run of one, 1.25 to 1.07 a run of four, 1.80 to 2.14 a run of eight; 167 fewer experts in
  VRAM; 283.03 tok/s against 283.50. A reply of 1,000 tokens drawn: the output 1.25 to 3.31 ms a run of four, 172.73
  tok/s against 195.11. Not kept; what was kept of it is the threshold on the exact logits, so that only the rows a
  pick needs go into RAM (`KEYHOLE_FEW`, `results/qwen4-35b.md`, "The logits a pick needs sent into RAM alone").
- **Rounding a 4-bit copy against what its input is** (GPTQ on the file's IQ4_NL blocks, in the
  lab). On text it was not fitted on it moved the output 21% and 24% less than plain rounding (the
  diagonal alone, which is llama.cpp's importance matrix: 10% and 12%), and with less shrinking it
  learned its own text and did worse elsewhere. A fifth of a KL is less than choosing the layers
  gave. No copy was made. (`results/qwen-lossy.md`, "Rounding against the tensor's input".)
- **Experts of the 8-bit file beside the 4-bit ones** (measured on two kept replies; the speed
  replayed). With the 8-bit file's always-used tensors (`qwen-fixed8`), 1,715 experts in 8 bits, what
  VRAM holds of them, take the KL from the 8-bit file from 2.3e-2 to 1.5e-2 (code) and from 1.7e-2 to
  0.9e-2 (prose); the hot set in 8 bits would hold 36 to 56% of the picks and cost 15 to 21% of the
  written speed, and 8-bit experts in RAM cost more for fewer. Not built: the always-used tensors held
  most of the distance. (`results/qwen-mixed.md`.)
- **`qwen-lean`'s lighter weights as the default** (measured: one real job in the app, one run a
  mode). It wrote a token as fast as the default and was stopped unfinished after 13 minutes, having
  written 80% more than the default's whole job, which was done in 7; twelve modules a mode written
  to a spec told it from the default by nothing (4 of 12 passed every check, for 3). One job is not
  a verdict, but nothing measured makes it the default; it stays experimental. (`results/client.md`,
  "One job on every Qwen mode, in the app"; `results/qwen-code-by-mode.md`.)
- **Q4_0 instead of IQ4_NL, or a table of levels per class** (measured in the lab). Q4_0 moves the
  weights 0.99% of their energy where IQ4_NL moves them 0.70%, and the KL is a third higher; a
  fitted table would gain half a percent. (`results/qwen-lossy.md`, "In short".)
- **The 4-bit experts packed without loss** (measured on the file). An index holds 3.90 bits of its
  4: the best static code saves 5.4%, general compressors 0 to 2%, and a code of varying length
  cannot be read in place by the kernels. (`results/qwen-lossy.md`, "What no rounding gives".)
- **An expert as factors or as a tensor network** (measured on the file). At the 4-bit matrix's
  size, two factors are 55 to 59% from the weights and a sum of Kronecker products 59 to 60%, where
  the 4-bit rounding is 7.7%; a factored form as close as the rounding is 2.3 times as large. The
  singular values fall only from about 1.5 to 0.3. (`results/qwen-lossy.md`, "What no rounding
  gives".)
- **The fixed weights and the experts coded without loss, UD-IQ4_XS** (counted on the file and priced, 2026-12-11; a read of a few
  MB of each kind of tensor, the codes' zeroth-order entropy). Q8_0's codes carry 7.61 bits of 8 (7.24 to 7.65 by tensor,
  every block's largest code 127), a block of 272 bits some 259.6, 4.6% less; Q5_K's codes 4.86 of 5, Q6_K's 5.77 of 6,
  the experts' IQ4_XS and Q4_K nibbles 3.86 to 3.90 of 4. A pass of four positions would read some 71 MB less of the
  fixed weights (0.13 ms, 0.9% of its 14.9) and some 0.1 ms less of the experts (0.7%), were decoding free; it is not on a
  GPU at batch 1 (the published coders are several times slower than plain reads there,
  [prior-art.md](prior-art.md#faster-decoding-for-one-user-a-search-of-2026-12-11)). Not built.

## Several tokens a pass

- **The model as its own block drafter: SoloSpec** (priced, 2026-12-16; not built). NVIDIA's SoloSpec (arXiv 2612.23239,
  https://github.com/NVlabs/SoloSpec) puts a LoRA on the target's attention and recurrent projections (never the
  experts, routers or head) and drafts a block of B tokens in one pass of the whole model with it on: inside the block
  every row sees every other, the recurrent layers run over the block from the committed state and are put back after,
  and all the block's rows share one set of 8 experts; the same weights with the LoRA off verify a chain or a small
  tree, so only the verifier decides the text. On Qwen3.6-35B-A3B at batch size 1 the paper keeps 5.0 to 6.5 tokens a
  pass at temperature 1 and 5.6 to 7.8 greedy, for 1.46 to 1.82 times plain decoding: a block costs about 3.5 plain
  steps there. Here the head already writes the code reply at 2.26 times plain decoding (252.6 tok/s for 111.8, 4.2
  tokens a pass) and drawn text at 1.8 to 2.2 tokens a pass (142 to 174 tok/s). Priced with this engine's pass costs on
  UD-IQ4_XS at 32,768 positions ([qwen4-35b.md](../results/qwen4-35b.md), a verify pass about 8.2 ms plus 1.42 ms a
  position; a draft pass about one plain step of 8.94 ms, plus 0.54 ms a row and about 1 ms for the LoRA): two passes
  with blocks of 8 take about 33 ms, so even 8 tokens kept a block is 4.2 ms a token for the code reply's 3.96 today;
  drawn text would need 4.7 to 5.8 kept where blocks of 8 keep about 4.2 to 4.6, about 126 to 138 tok/s; blocks of 16
  with a tree about 150 to 185 on code and 102 to 133 drawn. Deep in a context (UD-Q5_K_M at 99,820 positions) both
  passes pay the context: about 72 tok/s for the head's 137.6. One pass (verify one block, draft the next) needs an
  adapter trained for it: about 120 drawn. Why it loses here and not on the paper's cards: a pass's rows each bring
  their own experts (a 16-row verify costs about 3.5 plain steps here, about 2 there), and a full draft pass costs about
  one plain step where the head's draft step costs about 0.05. And no adapter fits: NVIDIA's three (Qwen3.8-27B,
  Nemotron 3.5 Lightning, DiffusionGemma) are other models, and the Qwen3.6-35B-A3B one it announces is fitted to
  another model's weights (its config qwen3_5_moe; this one's qwen4_moe, with the n-gram layer and the indexer); one
  trained here would be a file users do not get from the model's makers. Its other parts are already priced here: its
  hedge is "Drafts made by the draw's number as well as the head's probability" and its trees are "Draft trees: a
  second candidate beside the head's first draft" (both below). What would change the verdict: an
  official adapter for Qwen4-35B-A3B's own weights, and drawn text keeping about 6 tokens a block of 8 with it.
- **The DFlash 2 draft model in place of Qwen4-35B-A3B's drafting head** (measured in llama.cpp, 2026-12-11). unsloth's
  repository gained `dflash-Qwen4-35B-A3B-*.gguf` on 2026-12-09: a model of its own of 5 layers and 395 million weights
  that reads the main model's states at five layers and drafts 7 tokens in one pass. In llama.cpp b12977 on UD-IQ4_XS,
  greedy, 7 drafts a pass for both, its drafts were kept less often than the head's at every depth of every request:
  a pass wrote 1.65 tokens of prose for the head's 2.13, 3.21 of code for 4.15, 3.78 of code with thinking for 4.90,
  2.32 of a tool call for 4.40 (first draft kept at 0.47 to 0.79 for 0.62 to 0.92). llama.cpp wrote faster with it all
  the same (code 43.09 tok/s for 23.67), since there the head's seven drafts are seven passes of the head; in the
  engine the head's three draft steps are 1.42 ms of a pass of 14.9 ms, so a drafter that cost nothing would give a tenth at most,
  and this one would take 23 to 47% of the tokens a pass writes. Not built. One run each; its Q8_0 file and
  drawn text were not tried ([qwen4-35b.md](../results/qwen4-35b.md#the-dflash-2-draft-model-of-2026-12-09-against-the-drafting-head-fewer-tokens-a-pass-at-every-depth-2026-12-11-not-built)).
- **A pass past 8 positions** (measured, 2026-12-11, Qwen4-35B-A3B, UD-IQ4_XS as the app starts it, the code reply of
  3,000 tokens). 137 of 711 passes made all 7 drafts a run of 8 holds and 92 kept them all, but with the cap lifted to
  16 (a counter not kept in the engine, `KEYHOLE_PAST_CAP=8`: the head's chain, or the copy from the context, going on under the same rule, unchecked,
  scored against the text) those 92 would have made 2.54 further drafts and kept 1.83 (a second load: 94, 2.35, 1.67);
  22 would have made none. At some 1.75 ms a further position against 2.8 to 4.0 a token written elsewhere, that is 0.5
  to 2.2% of the reply, before what longer runs take (larger buffers, fewer experts in VRAM). Not built ([qwen4-35b.md](../results/qwen4-35b.md#a-pass-past-8-positions-a-capped-pass-would-keep-under-2-further-drafts-2026-12-11-not-built)).
- **The head's list with the tokens the model writes** (measured, 2026-12-11, Qwen4-35B-A3B, UD-IQ4_XS as the app
  starts it). The head drafts over the vocabulary's first 65,536 tokens and the control tokens (`KEYHOLE_HEAD_LIST`), and
  a token outside the list is never drafted. Counted with the engine's `tokens` command: 2.44% of 272,639 tokens of the
  model's own replies (147 requests of `lab/headtrain.py corpus`) and 1.38% of 2,942,976 tokens of this repository's text
  files are outside the list, 3,992 distinct tokens. With those added to the list (4.6 MB more of the head's output
  matrix, 69,545 rows), the replies of 12 requests held out from the count have 0.46% of their 25,150 tokens outside
  it for 2.76%, and the code reply 1.40% of 3,000 for 1.67% (24 of its 50 were written earlier in the same reply, none
  is in its prompt). Built behind a switch and timed on one kept text (`--save`, then `--follow` with each list, the most
  likely token, 1,500 tokens, one job a text): the code reply 413 passes and 1,087 drafts kept with the list as it is,
  412 and 1,088 with the tokens added (221.53 and 221.06 tok/s); a held-out request's reply 596 passes and 904 kept,
  595 and 905 (158.86 and 165.74 tok/s, and 165.62 for the run that kept the text: one run's spread). Where a token
  outside the list is written the head would seldom have drafted it: a pass in 400 to 600. Not built in the engine.
  Without a kept text the two lists' runs of the code reply wrote two texts from token 204 on (6,370 and 6,369 experts
  in VRAM, a near tie) and 244.41 and 243.99 tok/s against 249.36 and 248.61, which is the texts' difference (32 and
  64 passes with drafts copied from the context), not the list's. Not checked: drawn text, text in other languages.
  The list's tokens taken from the context as it grows were built since (`KEYHOLE_HEAD_SEEN`, 2026-12-15, off unless
  set): some 1% more written, since what the list lacks is mostly tokens the reply's own context holds
  (`results/qwen4-35b.md`, "The drafting head's list with the tokens the context holds").
- **The head's list cut to its first 16,384 tokens, with the tokens the context holds** (measured, 2026-12-15,
  UD-IQ4_XS as the app starts it, the code reply written again as kept; `KEYHOLE_HEAD_LIST=16384 KEYHOLE_HEAD_SEEN=8192`).
  A draft step's output product over a quarter of the rows takes 0.024 ms for 0.144 (`kbench outputs ROWS q4`), and a
  pass of four's drafting 1.02 ms for 1.32; but the reply's kept drafts that such a list cannot make are 64 for the 32
  of the list as it is (`lab/headlist.py drafts`), and it takes 730 passes for 712: 244.13 tok/s for 244.34, 245.69
  and 245.45. With the first 24,576: 725 passes, 246.81. From 32,768 on the context's tokens make up for the rows
  (`results/qwen4-35b.md`, the same section).
- **Qwen4-35B-A3B's drafting head trained on the model's own replies** (measured, 2026-12-10): distilled from the
  model on 247,209 written positions of 159 drawn replies (52 million of block 40's weights, through the 4-bit grid
  of the head's copy), the head's KL to the model fell by 21% at a chain's first step and 27% at its second, but its
  most likely token was the draw 77.99% of the time against 77.14%: most of the change was its confidence, which came
  nearer the model's. At the app's floor of 0.5 it made 10 to 17% fewer drafts and kept fewer; each head at its own
  best floor (0.5, and 0.4 for the trained one), five like-for-like prompts +0.7% on average, inside one run's
  spread. The head is near what its one layer can do; `lab/headtrain.py` and `engine dump` stay, for a model whose
  head is not its own (an adapter), not tried (`results/qwen4-35b.md`, "The drafting head trained on the model's own
  replies").
- **The drafting head in the default mode** (overturned on 2026-11-30, see the end of this entry) (measured, a scripted session and two replies, drawn as
  the server draws). 24.6 tok/s with the head in the session, 31.9 without (on 2026-11-26: 29.9 and
  30.3); 37.5 and 38.8, 30.4 and 37.8 in two pairs of a code reply. The server's sampling keeps 72%
  of the session's drafts, so it is not the drafts: a pass of four positions costs 3.7 steps in
  this mode, because the CPU's experts and the waits for reads, 59 of its 96 ms, are paid again for
  every position it checks, and only the GPU's part is shared. The head's room (847 experts) is
  about 8 ms of that. The head stayed on in
  exact mode only, where drawn as the server draws it gains 6% in the session's first five
  requests and 3 to 10% on two replies. (`results/qwen.md`, "The head in a session";
  `docs/qwen4-mtp.md`, section 14.) **No longer so since 2026-11-30:** with the checking run in two
  halves (the GPU on one half while the CPU computes the other's experts) and the moves packed
  beside the draft steps, the head is faster here too (the code reply about 61 tok/s for 51, a
  session about 47 for 42), and the default mode takes it.
- **A lighter drafting head for the default mode** (priced from the measured parts): its output
  over a list of tokens, about 100 to 115 experts' room back and shorter draft steps; no second
  embedding to take out of VRAM (the head's copy is in RAM); its experts in 2 bits, 228 to 256
  more. Together some 5 ms of a 96 ms pass, where breaking even on the code reply needs 17 (its
  3.05 tokens at a step's 26 ms) and costing a step needs 70: not built. A pass could only cost
  near one step if its further positions skipped the CPU's part, which makes their logits another
  computation and the text another mode's. (`docs/qwen4-mtp.md`, section 14.) Its output over a
  list was built and measured on 2026-12-04, below.
- **Drafts copied from the context** (prompt lookup, replayed on recorded sessions): 1.46 to 1.54
  tokens a pass alone, where the head gives 2.4 to 3.7 on llama.cpp. No substitute for the head.
  (`results/qwen.md`, "The head that proposes further tokens".) Beside the head it was built on
  2026-12-04 and kept: where a reply repeats the context it writes nearly twice as fast, and
  elsewhere as fast as before (`results/qwen.md`, "Drafts copied from the context"). Never waiting
  it lost and stays off (below, "The mode that never waits").
- **More drafts a pass** (measured): 5 and 7 drafts gained nothing on code (45.3 and 42.5 tok/s for
  45.24 with 3), because the CPU's part per position does not fall with a pass's length.
  (`results/qwen.md`.)
- **A lower floor or deeper drafts for Qwen4-35B-A3B's 4-bit experts** (measured, 2026-12-04): there a
  further position costs 1.8 to 4.0 ms against a token's 8 to 9, so drafting more looked cheap. On
  600 tokens after the code prompt (the most likely token, `qwen4-35b-q4`'s settings, one run each):
  three drafts at a floor of 0.7, 0.5, 0.35 and 0.2 wrote 121.87, 121.66, 120.83 and 119.64 tok/s
  (2.01 to 2.33 tokens a pass); five drafts at 0.3, 121.09; seven at 0.3 and 0.15, 119.76 and 114.68
  (2.36 and 2.45 tokens a pass). The head's later drafts are kept too rarely, and a pass's fifth
  position cost 4.4 ms. Its drafts are kept about as often as llama.cpp keeps them with the same
  head (always three drafts there: 52% kept; here 55 to 57% at a floor of 0.2), so its acceptance
  is the head's own, not a different way of chaining its steps. (`results/qwen4-35b.md`.) With the head
  of 2026-12-07 deeper drafts pay on code and are what the 4-bit and 5-bit files start with (`results/qwen4-35b.md`,
  "Deeper drafts with the head of 2026-12-07"). On drawn text with rejection sampling: "Lower floors for a drawn
  reply's drafts", below.
- **Six drafts a pass by default, past the third only where the head is sure** (measured,
  2026-12-04): since the checking run went in halves a pass costs less, and on the code reply
  never waiting six drafts at a floor of 0.7 past the third wrote 67.4 tok/s against 64.3 with
  three, the same text in three alternating pairs. But with the Swift adapter the same reply was
  2% slower (63.0 against 64.2), prose and the scripted session were no faster (the session 44.5
  and 41.2 tok/s against 43.5 to 48.1: the tokens past a pass's fourth cost 25.5 and 36.5 ms each
  there, more than a written token's 22.5 and 24.3), and the three further copies of the state
  (354 MB of VRAM, 129 experts) stood in for 5.8% of the code reply's picks against 5.6%. Also
  lost: seven drafts (65.4 to 65.8 against six's 66.8 to 68.0), five (65.75), seven with no floor
  (50.98); and a gate that drafted past three only while the passes' own times said it paid (three
  sessions 44.8, 43.4, 45.7 tok/s). The default stays three; the floor past the third holds for
  `--draft` above three. (`results/qwen.md`, "Deeper passes where the head is sure".)
- **The moves' copies out of VRAM on a compute queue** (measured, 2026-12-01): a second lane beside
  the copy engine, the copies out in chunks on an async compute queue, each chunk's copies into
  VRAM on the copy engine waiting for its own by a semaphore, so that both directions run at
  once. The checking run's wait for the copies fell from 1.5 to 0.4 ms, but the draft steps
  slowed from 6.6 to 8.1 ms a pass: the compute queue's copies run on the units the steps run on.
  The code reply with the head, 52.7 and 52.6 tok/s against 54.1 and 55.8 with the copy engine
  alone. Taken out; the copy engine alone stays. (`results/qwen.md`, "The moves on the copy
  engine".)
- **Streaming stores for the moves packed into VRAM** (measured, 2026-12-02, `kbench bar`): stores
  that skip the CPU's caches, into the VRAM the CPU maps, packed a pass's 26 experts in 3.94 ms at
  15 threads (18.2 GB/s) and 4.13 at 8, against 3.43 and 3.62 with plain stores. Plain stores
  stay. (`results/qwen.md`, "The moves packed straight into VRAM".)
- **The head's output over a list of tokens as the default** (measured, 2026-12-04,
  `KEYHOLE_HEAD_LIST`): the first 65,536 tokens by number and the special ones, never waiting. The
  code reply 66.26 to 67.16 tok/s against 62.35 to 64.29 (three jobs), from shorter draft steps and
  96 more experts in VRAM; but prose wrote 2.64 to 2.74 tokens a pass against 2.75 and 3.00 and was no
  faster (49.81 to 53.84 tok/s against 53.20 and 54.90), and the code reply with the Swift adapter
  59.25 against 59.29 (3.16 tokens a pass against 3.26). At 32,768 the code reply lost (61.77 tok/s,
  3.17 tokens a pass). A list by number covers prose too thinly; a list ranked by counts needs a
  corpus the records do not have. The switch stays, off unless set. (`results/qwen.md`, "The head's
  drafts over a list of tokens".)
- **The next layer's mask made before B's experts** (measured, 2026-12-04): in a pass's checking run
  in halves, never waiting, B's part wrote the next layer's mask, with an event of its own, before
  computing B's experts (the store's state there is the one after them, so the bits held). The GPU's
  wait for the mask fell from 6.1 to 7.0 ms a run to 0.1, but A's runs of the next layer then stood
  where B's CPU part is short: the layers 41.51 and 42.80 ms a pass against 42.07 and 43.42, inside
  the 0.8 ms that two runs of the same schedule differ by. Taken out. (`results/qwen.md`, "A pass's
  checking run, part by part".)
- **B computing A's experts first** (measured, 2026-12-04): in halves an expert both halves pick is
  read twice (a pass of four in one piece computes its experts in 25.6 ms, in halves 28.8). B took
  A's experts first, the last A computed first, while they might still be in the processor's cache:
  B's part 18.07 ms a run against 17.78 without. Taken out. (The same section.)
- **The draft the head's distribution gives the number the draw will use** (measured on
  Qwen4-35B-A3B, 2026-12-06, not built). A caller that draws one number a token from a known state
  (`sampling.rs`) says which number the k-th next token will be drawn with, so a draft can be the
  token that number takes from the head's ten most likely tokens in the sampler's way
  (`Draws::pick`); were the head's distribution the model's, every such draft would be kept however
  flat the distribution. Following the kept drawn reply of the session-like prompt (600 tokens,
  temperature 1, top-p 0.95, top-k 20, seed 1), at a pass's first draft step that token was the
  token written at 36.4% of 426 steps, the head's most likely at 35.7%: 68.7% and 68.2% where the
  head was sure enough to draft (179 steps), 13.0% and 12.1% where it was not (247). The model's own
  ten most likely, drawn from in the same way, would have given 91.5% (its most likely 76.7%), its
  twenty 599 of 600: the head's distance from the model is what the drafts lack, not the draw. A
  draft below the floor, kept at some 13%, costs a pass's second position (3.7 ms) to save a pass
  (11.5 ms), where 32% kept breaks even. With no floor at all (`--sure 0`, three drafts at every
  pass) the same text was written at 79.34 tok/s for 104.47: 1,180 drafts made, 211 kept, a pass of
  four positions 19.4 ms for 1.50 tokens. (`results/qwen4-35b.md`, "The head's drafts against the
  sampler's draws".)
- **Drafts drawn from the head's distribution and kept by rejection sampling** (measured on
  Qwen4-35B-A3B, 2026-12-09; built on 2026-12-10 behind `KEYHOLE_REJECT=1`, off). Kept with probability Σ min(p, q) where the engine's draft is kept with p of the
  head's most likely token; both computed at every draft step of a thinking reply drawn with seed 1: 67.8% against
  63.0% on average, the same where the head is sure (0.95 or more: 91.8% both), 44.8% against 28.0% from 0.3 to 0.5. A
  few percent of a thinking reply's speed (an estimate), and the text for a seed would no longer be the text without
  the head. What paid instead was the floor: drafts from a confidence of 0.5 on these files, the same text, 158.8 to
  165.2 tok/s. (`results/qwen4-35b.md`, "The head's drafts kept by rejection sampling".) Built, on the same passes
  (`KEYHOLE_TIMES`): a pass that drafted keeps 1.242 drafts for 1.216 and checks 2.946 positions for 3.072 on the thinking
  reply (nine seeds), 1.784 for 1.750 and 3.324 for 3.431 on a code reply (five seeds), some 2.5% of a reply's speed by
  an estimate, most of it from the shorter runs where the draft drawn is not the head's most likely. Direct runs, each
  seed's text another: +1.7% (a standard error of 1.3%, nine seeds a side) and +5.6% (4.8%, eight), inside their
  spread. Off in the engine unless set, since the text for a seed changes with it; `chat.sh` and the app set it for
  Qwen4-35B-A3B's exact words with the head since 2026-12-11. (`results/qwen4-35b.md`, "The head's drafts kept
  by rejection sampling, built".)
- **Drafts made by the draw's number as well as the head's probability** (measured on Qwen4-35B-A3B, 2026-12-10, not
  built). The number each drafted position will be drawn with is known before the pass; the head's most likely token
  is kept at 76.3% of steps where the number is under a quarter of the head's probability of it, at 16.2% where it is
  1.5 to 3 times that probability. A rule on both would add drafts below the floor kept at 42.4% (99 of 2,733 steps)
  and drop drafts above it kept at 11.6% (43): some 0.6% of a thinking reply's speed. (`results/qwen4-35b.md`, "The
  draw's number in the drafting rule".)
- **Drafts past the third from a confidence of 0.8** (measured on Qwen4-35B-A3B, 2026-12-09). The app's 0.9 against
  0.8 on the code reply: 246.43 tok/s against 243.07, though 0.8 wrote it in 698 passes for 711. (`results/qwen4-35b.md`,
  "The head's floor on the files VRAM and RAM hold".)
- **Block verification of a drawn chain of drafts** (priced, 2026-12-11). Sun, Mendlovic, Leviathan et al. keep a drafted
  chain by one test over the whole block in place of a test a token, with the same distribution: +3.5% tokens a pass
  at 4 drafts and +8.3% at 8 for their drafter at temperature 1, nothing when greedy ([prior-art.md](prior-art.md#faster-decoding-for-one-user-a-search-of-2026-12-11)). The engine's
  drawn chain ends after a draft other than the head's most likely (`draft.rs`, `reject_draft`), and a copied draft is a
  point mass, which cannot gain: an exact enumeration on a toy vocabulary kept the output's distribution, and a model of
  the engine's rule (the head's most likely, the chain ended at another draw, a floor of 0.5) gave +1.3 and +1.7% tokens
  a pass, against +6 to 25% for chains drawn whole. On thinking at 173 tok/s that is 2 to 3 tok/s; greedy code and calls
  gain nothing. Under 2%: not built.
- **Copies from the context chosen by counts, kept across sessions, or put over the head's chain** (priced, 2026-12-11). The
  copy takes the latest place of the longest match (`lookup.rs`); SuffixDecoding and llama.cpp's `ngram-map-k4v` take the
  continuation seen most often, and keep a store of earlier requests' text. Priced on the session's mix (thinking some 42%
  of the time, where the copy gives 1.24 tokens a pass alone): a continuation by counts +0.05 to 0.1 tokens a pass on
  thinking, 0.4 to 0.9% in all; a store across sessions 0 to 2%, bounded by the passes that have no copy today and would
  get one kept at 0.44 or more (an added position costs 1.74 ms, 10.4% of a pass of 16.8, so it must bring 0.44 tokens);
  the copy put over the head's chain in mid-pass, where its match is long and the head unsure, under 1%. Each can be
  replayed on recorded sessions with `lab/qlookup.py` before anything is built. Not built ([prior-art.md](prior-art.md#faster-decoding-for-one-user-a-search-of-2026-12-11)).
- **Copies from the context that run on past a file's line numbers** (replayed, 2026-12-13). Claude Code's Read puts
  each line's number and a tab before it (`12\t`), so a copy of a file's lines into a call meets the next line's number
  at each line's end and stops there. Replayed with a second context to copy from, the same conversation with those
  numbers taken out of the tools' results (`python -I lab/qhot_sessions.py lines MODEL OUT NAME=RECORD.jsonl`, beside
  `tokens`; then `python -I lab/qlookup.py C lines`: each pass copies from the longer of the two runs, from the
  numberless one where they tie), on four Claude Code sessions cut into Qwen4-35B-A3B's tokens. Two sessions served by
  the engine that wrote programs from scratch (86,660 and 79,068 tokens written) gain nothing: calls 2.37 and 1.94
  tokens a pass with 7 drafts either way, since the text they edit is their own, written earlier without numbers. Two
  sessions on this repository with a hosted model, which read and edited existing code: the one with 76 Reads and 72
  Edits (330 line ends in their old strings; 125,532 tokens written) calls 3.16 to 3.20 (+1.3%), 3.20 to 3.24 in all;
  the other 2.76 either way. The copies alone, without the head's drafts, which take some of those line starts
  already. At most 1.3%: not built.
- **The head's floors raised deep in a context** (measured, 2026-12-13, Qwen4-35B-A3B UD-Q5_K_M with the app's
  settings at 262,144). Papers on drafting for offloaded MoE models set a pass's length by its cost, and here a further
  position costs more deep in a context. The prompt: the first 99,820 tokens of a Claude Code session served by the
  engine (`lab/qhot_sessions.py tokens`: its tools, calls and their results), then 1,500 tokens drawn as the app draws
  (temperature 1, top-p 0.95, top-k 20, seed 1, `KEYHOLE_REJECT=1`) kept with `run --save` and followed by every run:
  the same text each time, the passes cut by the floors. At this depth a pass of 1 position took 17.6 ms, of 2 21.0, of
  4 29.4, of 8 38.0, a token 7.3 ms on average: a further position costs 2.2 to 4.7 ms (less in the longer passes), so
  a draft pays from a chance of keeping it of some 0.3 to 0.65, about where the floor of 0.5 already stands. The app's floors: 137.56 tok/s written, 359
  passes. The first three drafts' floors at 0.75 (`KEYHOLE_SURE=0.75 KEYHOLE_SURE_DRAWN=0.75`): 135.84, 389 passes (81
  passes of 4 that wrote 3.25 tokens each became 47 and shorter ones). Drafts past the third at 0.95 (`KEYHOLE_DEEP`):
  138.87 with the very same 359 passes, so some 1% between two runs is the runs' own. Not built: the floors set at
  short contexts hold at 100,000. A run that follows a kept text undercounts the drafts that rejection sampling would
  keep, the unsure ones most: this says nothing about lower floors, which were timed on free replies on 2026-12-22
  ("Lower floors for a drawn reply's drafts", below).
- **Draft trees: a second candidate beside the head's first draft** (priced, 2026-12-13, the same run). Papers on
  hybrid models of linear attention check a tree of drafts, a second candidate where the first may fail. On the drawn
  reply above the head's first draft was kept 86.3% of the time by rejection sampling (208 steps), so a second
  candidate at that position wins only where the first fails, 13.7% of the passes, and only where it is right: some
  0.07 tokens for the position it adds if it is right half the time. A further position costs 2.2 to 4.7 ms of a pass
  of 4 of 29.4 ms at that depth, so it must bring 0.3 to 0.65 tokens; at a short context 0.44 (1.74 ms, 10.4% of a
  pass of 16.8 that writes 4.2 tokens: the copies' entry above). A tree would also need a recurrent state a branch in
  the 30 layers of the delta rule. Not built.
- **Lower floors for a drawn reply's drafts, with rejection sampling** (measured, 2026-12-22, UD-IQ4_XS as the app
  starts it). The floors of 0.5 were set while a draft was kept only where the draw took the head's most likely token.
  With rejection sampling (`KEYHOLE_REJECT=1`) a draft that the head gives 0.3 to 0.5 is kept more often: 49.7% of the
  time for 30.1%, summed over 642 requests of the app's logs (`KEYHOLE_TIMES`, "text drawn"). A first draft pays from
  some 0.32 there, a second or third from 0.41. A replay of those numbers, with a pass's cost by its positions,
  promised 2.6% more for a floor of 0.3 and 4.5% with drafts past the third from 0.8. Served, six general questions
  with two seeds, 900 tokens a reply: 184.46 tok/s with the app's floors, 185.12 with `KEYHOLE_SURE_DRAWN=0.3
  KEYHOLE_DEEP_DRAWN=0.8`; reply by reply +1.1% with a standard error of 1.7%. A pass wrote 2.41 tokens for 2.19 and
  took 12.87 ms for 11.79. The replay was right about both runs' tokens and time once it had those replies' own rates:
  there rejection sampling keeps 37.3% from 0.3 to 0.5, not 49.7%. It then says +0.6% for a floor of 0.3, +1.6 to 1.8%
  with 0.9 past the third and +1.9 to 2.1% with 0.8. Text is drawn in about half of the writing of the app's logs, so
  that is 1% of it at most. Calls are best at the floors they have (0.5, and 0.9 past the third): every other one
  tried in the replay gave -3 to +0.5%. The app's floors stay. Not timed: the lower floors on a long conversation's
  own texts, where the replay's first numbers come from.
- **Block verification of a drawn chain, on the lower floors** (replayed, 2026-12-22). Sun, Mendlovic, Leviathan et
  al.'s test over a whole chain, priced on 2026-12-11 at 1.3 to 1.7% more tokens a pass (the entry above), was written
  with a test that the text keeps its distribution. A second replay, on distributions fitted to the rates in the same
  logs, gives +0.2% tok/s at the app's floors and +0.5 to 0.6% on top of the lower ones: a chain ends at the first
  draft that is not the head's most likely, and there the two tests differ little. Taken out, not timed.
- **The head's ten most likely weighed at another temperature, and a chain that goes on from the token drawn**
  (replayed, 2026-12-22, the same way). Published work finds up to 10% longer accepted chains with the draft's own
  temperature ([arXiv 2611.33111](https://arxiv.org/abs/2611.33111), its search summary read). Here the head's ten at
  0.85, 0.7, 0.5 and 0.3 for the reply's 1 give -0.1, -0.5, -1.3 and -2.2%. A chain on the GPU that went on from the
  token it drew, where it ends today at one that is not the head's most likely, gives 0.0 and -0.1%: such a token is
  kept half the time, too seldom to pay for the next position.
- **When to draft on, by the head's entropy or the squares of its probabilities** (counted, 2026-12-22). Other engines
  stop a draft by its entropy (AdaEDL, [arXiv 2410.18351](https://arxiv.org/abs/2410.18351); SVIP, [arXiv
  2411.18462](https://arxiv.org/abs/2411.18462)). Over 2,733 draft steps of a thinking reply (`KEYHOLE_COUPLES`) the
  head's largest probability tells a kept draft from a refused one with an area under the curve of 0.811; with the
  entropy or the sum of the squares of its two largest beside it, 0.812; with the second largest, 0.814. Nothing to
  build.

## The mode that never waits

- **Waiting less than for a layer's heaviest missing pick** (measured, scripted sessions). The
  rules that wait 2.2 ms a token or less made the session a fifth faster, but part of that gain was
  replies that thought longer, and thinking writes faster a token than calls. And 2 to 6 of a
  session's eight replies then ran to their limit without a tool call, against 0 or 1 under the
  rules that wait 3.3 ms or more. Judged by hand on one request in each mode, the model did worse
  under the fast rule. The flags stay in the engine; no launcher uses them. (`results/qwen-kernels.md`,
  "What a token that never waits still waits for"; `results/qwen.md`.)
- **Other stand-ins** (measured on 250 tokens). Leaving a missing expert out and rescaling the other
  nine: KL 5.2e-2 on the code reply, for 2.3e-2 with the best held expert standing in. Leaving it
  out without rescaling: 3.4e-2. (`results/qwen.md`, "Never waiting for the SSD".)
- **Never waiting on Qwen4-35B-A3B** (measured, 2026-12-04, 250 tokens). VRAM and 24 GB of RAM hold
  9,834 to 10,379 of its 10,240 experts, so a written token reads under one expert from the drive
  and never waiting has almost nothing to stand in for: 73.0 to 73.8 tok/s for exact mode's 71.6 to
  72.4 on the code reply, and with the head 73.1 to 77.0 for exact mode's 77.8 to 80.3, with another
  reply. Exact mode with the head is the faster of the four there. (`results/qwen4-35b.md`, "Speeds".)
- **The experts' VRAM buffers mapped for the CPU, on Qwen4-35B-A3B** (measured, 2026-12-04). Past
  about 2,900 of its experts (9.7 GB) in mapped buffers, the GPU's experts take twice as long (9.34
  ms a token for 4.32) and the code reply is written at 52.7 tok/s for 72.9 and 73.4 with
  `KEYHOLE_BAR=0`; under that size the mapped buffers are as fast. Its `chat.sh` words set
  `KEYHOLE_BAR=0`; why the size matters was not looked into. (`results/qwen4-35b.md`, "VRAM the CPU
  writes".)
- **The experts' VRAM buffers mapped, again on UD-IQ4_XS** (measured, 2026-12-11, release 0.1.9's engine as the
  app starts the file, the code reply, the order 0, 1, 1, 0). The slowdown above is gone: with 6,233 experts mapped (some
  10.6 GB) the GPU's experts take 4.08 and 4.09 ms of a pass of 4 positions, as unmapped. But nothing is faster: 246.24
  and 240.28 tok/s mapped against 246.67 and 247.64, since this model's moves arrive late on a thread of their own and
  nothing waits for them (a move is there 0.3 ms sooner and packed 0.08 ms slower). `KEYHOLE_BAR=0` stays
  ([qwen4-35b.md](../results/qwen4-35b.md#the-experts-vram-buffers-mapped-again-on-ud-iq4_xs-the-slowdown-is-gone-and-they-gain-nothing-2026-12-11)).
- **Drafts copied from the context, never waiting** (measured, 2026-12-04, `KEYHOLE_LOOKUP=1`
  against 0). On Flash-Next their four further copies of the recurrent state take 170 experts'
  room, and more picks are stood in for on every text: the code reply 5.9% against 5.7% and further
  from exact (241 of 249 positions with exact's most likely token against 242, KL 2.04e-2 against
  1.47e-2), prose 6.4% against 6.2%, the scripted session 10.83% against 10.09%; and it was slower
  there (59.60 against 60.16 tok/s, 42.31 against 43.32, the session 39.9 and 41.8 against 42.8 and
  44.3). Faster only where a whole file is written again (56.08 against 54.79, an edit's old lines
  61.24 against 57.53), as a pass's fifth to eighth positions cost 13 to 14 ms each in this mode.
  Capped at the head's own three drafts (no state copy more) they changed nothing on code and prose
  and gained nothing on the file written again, where the head alone keeps 3.97 tokens of a pass of
  four. On Qwen4-35B-A3B's 8-bit file the code reply moved further from exact with them (246 against
  248, KL 2.60e-3 against 2.24e-3; capped, 248 and 2.43e-3), though a file written again was 14 to
  33% faster. Off unless set. (`results/qwen.md`, "Copied drafts never waiting".)

## Prompts

- **Smaller batches, to give VRAM to experts** (measured). Batches of 512 and 256 positions free 116
  and 173 experts' room, but read the code prompt at 78 and 64 tok/s instead of 112 (111.8). A reply
  would have to be 13,000 tokens long for 512 to pay. (`results/qwen-kernels.md`, "A batch's size".)
- **Larger batches as the default** (measured). Batches of 2,048 read a 2,743-token text at 176.5
  tok/s for 150.7 and 154.8 (15.5 s for 18.2 and 17.7: 14 to 17% faster) and the code prompt at 143
  tok/s for 110 and 109; one piece of 2,048 takes 24% less than two of 1,024, and the drive reads 25%
  fewer experts. But a batch of 2,048 takes 247 experts from VRAM, which costs a session's replies
  about what it gives its reading. It is a flag. (`results/qwen-read.md`, "The batch's size".) The way
  round it is a switch: with `KEYHOLE_LEND` the rows' part past 1,024 positions holds experts while no
  longer piece runs, which keeps all but 13 to 30 of the experts (`results/qwen-read.md`, "The batch's
  rows lent to experts").
- **Those lent rows in the launchers' modes** (measured, three runs a job). The reply after a lent
  read was slower than the replies without the switch differ among themselves, or stood in for more
  of its picks, in six jobs of eight: in exact mode 3.7 to 6.0% slower, with VRAM holding 24 to 28
  experts fewer, and even after RAM was made whole again within three tokens. No launcher word sets
  it. (`results/qwen-read.md`, "The refill that leaves RAM whole".)
- **Rows of its own for a pair's second piece** (measured, then replaced). Two pieces a layer at a
  time (`KEYHOLE_PAIRS`) read a 12,500-token prompt in 24 to 25% less time, but the first build kept
  the second piece's x and h′ in rows of its own, 20 experts' VRAM: in three pairs of runs the reply
  after the read wrote 4 to 11% slower, with 0.4 to 0.9 points less of its picks in VRAM (on loads
  whose hot sets also differed by Windows' budget). Those rows now wait in the attention's and the
  n-gram layer's rows, which no run uses meanwhile; the switch was off until the reply after a read was
  shown no slower; it is on by default since (`KEYHOLE_PAIRS=0` turns it off). (`results/qwen-read.md`, "Two pieces a
  layer at a time".)

- **Other shapes of a batch's workgroups** (measured, kbench `qshapes` and `qmany`, a piece of 1,024 at
  Qwen4-35B-A3B's shapes, every one a step's bits). Of rows x positions 8 × 8, 4 × 8, 8 × 4, 4 × 4, 2 × 8
  and 4 × 16, a piece's products took 635, 424, 448, 522, 683 and 601 ms; the experts by expert 8.9,
  5.6, 6.5, 6.8, 7.5 to 9.0 and 9.4 ms (2 × 32 24.9, 32 × 2 15.8). 4 × 8 is built for both.
  (`results/qwen-read.md`, "Qwen4-35B-A3B's read: the GPU's part".)
- **More threads for a prompt's n-gram rows** (measured). A pair of Qwen4-35B-A3B's pieces of 1,024 asks
  for 32,768 rows of its n-gram table (22,230 reads once the rows asked for twice are read once), and
  waited 146 to 190 ms for them after its first layer. `kbench pages FILE` (random rows of the table's
  file, unbuffered, the machine idle): 16 threads 102,000 to 149,000 reads a second, 64 250,000 to
  268,000, 128 260,000 to 264,000, 256 208,000 to 215,000; one thread through a completion port 133,000
  to 172,000. In the engine the 22,230 reads took 285, 215, 220 and 228 ms after they were asked for with
  16, 64, 128 and 256 threads (`KEYHOLE_ROW_READS`): some 105,000 a second whatever the threads, where the
  drive also reads experts (not measured apart). What paid instead: the next piece's rows read during
  this piece's layers (`rows_ahead`).
- **The row readers without a lock** (measured). The 64 threads took each read and put each row under
  one lock; taken by an atomic count and put straight into place, the 10,000-token read gave 12.7 s for
  main's 12.5 (789.57 tok/s for 798.74, one run each in one rig job) and its five pairs waited 152 to 171
  ms for their rows, main's 157 to 190. The lock was not what held the reads back. The atomic count is kept for another reason: rows
  read ahead for tokens that do not come are dropped at once (`RowReads::cancel`).
- **A short piece's VRAM experts by expert** (measured, a flag: `--long 64`, which adds a position's
  experts in another order). Deep in a context (the first 8,192 tokens of the chat prompt, then a piece of
  its own), a piece of 300 took 12.7 ms a layer for 13.66 by position: its VRAM experts 2.2 ms on the
  GPU's clock for 4.71, but the GPU then waited for the CPU's experts (until the next layer 2.1 ms for
  1.24); a piece of 100 took 4.8 for 3.84 (the experts by expert 1.2 ms, 1.61 us a pair of 741, their
  tables and submissions dearer than the work). Not taken: 7% on a piece of 300, a loss below.
  Overturned on 2026-12-10 for unsloth's files (K-quants): the long way had parted from a step's bits only
  because a position's pairs fell into two rounds of its sum, and with every position's pairs in one round
  the way by expert gives a step's bits. On that day's kernels it is faster end to end from a piece or half
  of some 50 positions: UD-IQ4_XS read 1,200 tokens in pieces of 150 at 675.57 tok/s for 561.37 and of 300
  at 798.32 for 524.19, and lost at halves of 32 (488.80 for 570.93); it is the default from 64 positions
  ([qwen-read.md](../results/qwen-read.md#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10)).
  On the 4-bit-experts and 8-bit files the long way's kernels give a pair the batch product's rounding, not the
  step's; there a short piece's gate and up go by expert with the step's own walk since 2026-12-11 (4 to 10%), and
  down stays by position ([qwen-read.md](../results/qwen-read.md#the-4-bit-experts-and-8-bit-files-short-pieces-gate-and-up-by-expert-with-a-steps-bits-2026-12-11)).
- **The step's gate and up looped pair after pair, for a short piece by expert** (measured, 2026-12-11, the
  4-bit-experts file). The step's kernel in a loop over a column's pairs of one expert in one workgroup gave the
  step's bits but read 1,200 tokens in pieces of 150 at 685 tok/s for 804 by position and of 300 at 720 for 801:
  the expert's rows came from the cache after the first pair, but the card did no less work, on fewer
  workgroups. What won: each word asked for once for the column and added into every pair's sums
  ([qwen-read.md](../results/qwen-read.md#the-4-bit-experts-and-8-bit-files-short-pieces-gate-and-up-by-expert-with-a-steps-bits-2026-12-11)).
- **The scratch for a piece's RAM experts where VRAM holds few experts** (measured, 2026-12-06, a
  flag: `--scratch-from N`, which changes which experts the GPU computes and the order of a
  position's sum). Qwen4-35B-A3B's 4-bit-experts file at a full context's experts (262,144
  positions with 16-bit keys, `--vram-gb 3.361`: 1,899 experts in VRAM), the 10,000-token chat
  prompt: 732.05 tok/s with the scratch from 32 positions (as built), 653.97 from 16, 680.40 from
  8. From 8 the CPU computes 61 to 63 experts a piece-layer for 145 to 150 (3.7 ms for 24), but the
  scratch's 115 to 120 experts are packed into memory the GPU copies from and copied, round after
  round, 26 to 28 ms a piece-layer on the main thread. It lost at 5,400 experts too: the cure would
  be RAM's experts the GPU reads without packing. (`results/qwen-read.md`, "A read where VRAM holds
  few experts".) Built since, with the copy engine (`results/qwen4-35b.md`, "The scratch's experts
  from RAM without the CPU's packing").
- **The scratch laid out by a kernel that reads the store's RAM itself, on wgpu's queue** (measured,
  2026-12-07; the store's RAM taken by the GPU as its own, the same bytes as packed, the same hashes).
  At the full context's experts the chat prompt read 1 to 5% faster than the packing (904.62 tok/s
  for 862.94; 888.94 for 879.47; 901.17 and 874.64 for 869.77, each pair in one rig job): the CPU
  packed nothing (2.2 to 3.3 ms a piece-layer less), but the kernel's reads over the card's link took
  wgpu's queue as long as the copy from packed memory had, a thread reading its own nine words at
  about half the copy's rate (the GPU's clock until a layer's shared expert 31.7 ms a pair-layer for
  27.5; read through workgroup memory 29.7 for 27.1), and RAM's slots wait for the kernel's reads,
  which come after the layer the GPU is running: waited for before RAM's room, the CPU waited 1.0 to
  3.3 ms a piece-layer for 0.7; left to the writes into those slots, the other piece's moves waited
  (its moves and shared expert 4.2 to 4.6 ms for 2.4 to 2.6). The copy engine took both off: it reads
  RAM within some milliseconds of the picks and beside the queue's kernels.
- **The CPU's sums of a piece written for the GPU over the pool's threads** (measured,
  2026-12-06): `write_buffer_with` and eight tasks copying 8 MB into its memory took 1.06 to 1.15
  ms a piece-layer, where `write_buffer` alone took 0.72 to 1.13. Not kept. (The same section.)
- **A prompt's moves before their layer, copied a chunk at a time** (measured, 2026-12-06): the
  moves a piece makes before its layer's experts were packed four at a time instead of 32, each
  chunk's copies given to the GPU by a submission of their own, so that the GPU would copy one
  chunk while the next was packed. The bits held (the chat prompt read with 20 tokens written at
  `--vram-gb 9` gave the same bytes, and the gates with experts moving printed their hashes). The
  read was slower where VRAM holds most experts: 982.69 tok/s against 994.17 at 5,086 experts,
  980.73 against 991.69 at the default load, every one of the five pairs of pieces 0.1 to 0.8 ms a
  layer longer; at 1,899 experts 710.43 against 706.04, inside the spread. The extra submissions
  cost more than the overlap gave: a pair's layers already keep the GPU busy with the other piece's
  work while one piece's moves are packed. Taken out. (`engine/src/qwen4/moves.rs`, `move_up`.)
- **The card kept busy where its wait is short** (measured, 2026-12-07): the workgroup that keeps the
  card busy while a piece's CPU experts are computed (`engine/src/qwen4/busy.rs`), also from a layer's
  last submission up to its picks until the next layer's experts are submitted, and for pieces of any
  length. At a full context's experts (1,899 in VRAM), the chat prompt's first 8,232 tokens, whose last
  40 go as halves of 20: 3.2 ms a layer for 3.1 without it, the card's waits there a fraction of a
  millisecond and each one a submission more. The halves of a lone piece of 757 (`Joint`): 31.4 ms a
  layer with the second wait, 30.8 with the first alone. Kept: the wait for the CPU's experts alone,
  for pieces of 128 positions or more. (`results/qwen4-35b.md`, "A lone piece of a prompt as its
  halves".)
- **The scratch's RAM taken beside a read more gently** (measured, 2026-12-07, `KEYHOLE_SCRATCH_RAM=1`
  at a full context's experts, the chat prompt). The driver's taking of 13.9 GB of the store's RAM on
  a thread of its own makes the pairs of pieces beside it 4 to 5% longer, and a reply written beside
  it 5% slower. At the thread's lowest priority, in Windows' background mode, or held to one
  hardware thread, a read of 2,048 tokens was 809.96, 791.77 and 789.09 tok/s for 764.79 as built and
  main's 838.76, and the reply after it 97.9 to 98.2 tok/s for main's 103.55: not the processor's
  time. In pieces of 256 MiB, each followed by a rest as long as it took, the pairs were 0.01 to
  0.3 s longer for the whole of a 20,000-token read (867.15 and 863.35 tok/s for 897.87) and the
  taking did not end within it: spread thinner, not smaller. Kept: pieces of a GiB one after the
  other, done in some 5 s. (`results/qwen4-35b.md`, "The scratch's RAM taken when a read first needs
  it".)
- **A long read's scratch from fewer positions** (measured, 2026-12-08, main `306a229`, the chat prompt of
  10,000 tokens at a full context's load, one job a file, `--scratch-from N`): the 4-bit-experts file
  926.85 tok/s from 24 positions, 843.14 from 16, 782.52 from 8; UD-IQ4_XS 794.26 from 64, 688.51 from
  16. Past the copy engine's rooms the experts are laid out over the link in the GPU's queue, and the
  pair-layer grew from 50 to 57 ms. On 20,000 tokens of this repository's code, where VRAM serves 84% of
  the picks, the scratch from 32 positions made UD-IQ4_XS 3.8% slower than none (881.47 tok/s for
  915.38). A fixed threshold cannot be right for both: the scratch is now sized by a balance of the
  CPU's and the GPU's predicted time (`results/qwen-read.md`, "A long read deep in a context").
- **Pieces of 8,192 positions for a long read** (priced, 2026-12-08): the rows take about 0.57 MB a
  position, more than a full context's 3.36 GB of experts at that size, and the GPU's part of the experts
  is already about 6.5 us a position where all of them on the GPU would be about 7.5. Not built.
- **The CPU taking VRAM's experts where a pair waits for the GPU** (measured, 2026-12-08): kept, but it
  gives little: on 20,000 tokens of code UD-IQ4_XS 922.85 tok/s for 913.02, the 4-bit-experts file
  1,026.36 for 1,027.27 (its GPU pair costs a fourteenth of the CPU's). (`batch.rs`, `scratch_choice`.)
- **The balance fitted to the faster experts by expert** (measured, 2026-12-08): with UD-IQ4_XS's GPU pair
  at 0.75 us (the row kernel) for 1.13, and the GPU's part up to the picks growing 0.010 us a position for
  each 1,000 of context for 0.023 (the long scores), the scratch took more and the CPU less (16.5 ms a
  piece-layer for 19.0): 1,047.77 tok/s for 1,057.98 on 50,000 tokens, the pairs 0.1 to 0.8 ms longer.
  The GPU is a pair's bound there; the constants stay as they were. (`batch.rs`, `Balance`.)
- **The indexer's scores of a long run in other forms** (measured, 2026-12-08, `kbench indexerlong`, a
  piece of 1,024 at 4,096 to 261,120 positions): IDX_SCORES's own lines with its tile of keys read once
  for 64 positions gave its words in 0.40 to 17.60 ms a layer (the reads of workgroup memory bound it);
  the queries read through workgroup memory, 0.41 to 9.02; the key in registers with the first head's
  chain first, 0.23 to 4.76 but 7% of the words one to three units in the last place apart (the compiler
  added the heads' sums from the last), as with the four chains side by side and with the sums named
  from the last. Kept: the last head's chain first, 0.25 to 4.40, every word the same
  (`engine/src/qwen4_kernels/long_scores.rs`).
- **K-quant experts by expert a thread a row in other packings and shapes** (measured, 2026-12-08, `kbench
  kqmany 1024`, a layer of 8,192 pairs, every sum the same): with gate and up in Q4_K, Q5_K or Q6_K 8.33
  to 10.94 ms for experts_many's 7.02 to 8.48 (with and without each unit read a sum ahead), so those
  files keep experts_many; 8 pairs a column 11.55 ms on UD-IQ4_XS for 16 pairs' 7.50; the row kernel for
  gate and up with experts_many's down on its own columns 9.05 for the row kernel's 7.51
  (`engine/src/kquant_rows.rs`).
- **The GPU taking the store's RAM for a long read's scratch at any load** (measured, 2026-12-12). The GPU lays a
  long piece's scratch out from the store's RAM itself only while VRAM holds less than a third of the experts
  (`qwen4/direct.rs`). With that rule set aside by a switch, UD-IQ4_XS at a context of 262,144 (`KEYHOLE_KV16=1
  KEYHOLE_KVRAM=1`, 5,590 experts in VRAM) read 50,000 tokens in pieces of 1,024 at 1,233.37 tok/s for 1,262.84 in one
  rig job; the RAM was taken in 3.91 s beside the read. The rule stays, and the switch was taken out again. (The
  measurements of 2026-12-07 in `results/qwen4-35b.md`, "The scratch's experts from RAM without the CPU's packing",
  found the same at the default load.) Overturned in part on 2026-12-13: UD-Q5_K_M, whose pairs on a session's text
  wait for the CPU at 4,171 experts in VRAM of 10,240, read faster with its scratch laid out from RAM and sized by the
  balance, and the rule is now a half (`KEYHOLE_SCRATCH_SHARE=N`: 1/N). UD-IQ4_XS at 5,800 experts in VRAM, its pairs
  waiting for the GPU, gained nothing at any load (1,417.19 tok/s for 1,415.68 on this repository's text, 1,308.49 for
  1,334.23 on a session-shaped one, one rig job each) and stays below the half (`results/qwen-read.md`, "UD-Q5_K_M's long
  read: the scratch from RAM and the balance").
- **The balance's GPU pair at its measured 0.74 us on UD-Q5_K_M** (measured, 2026-12-13). The balance prices a pair of
  the K-quants' experts by expert at 1.13 us on the GPU, where UD-Q5_K_M's took 0.74 to 0.78 (`KEYHOLE_TIMES`). With the
  CPU's prices fitted to UD-Q5_K_M (0.022 ms an expert, 0.0106 a pair), the session-shaped read of 50,000 tokens at a
  context of 262,144 went at 1,180.24 tok/s with the GPU's pair at 0.74 us and 1,198.22 at 1.13, one run each in one rig
  job: the CPU computed 10.5 ms a piece-layer for 12.5, and the GPU's wait for the CPU was 2.96 ms for 2.93 a layer, so
  the scratch's experts cost the GPU more than the price of their pairs says. The GPU's price stays.
  (`results/qwen-read.md`, "UD-Q5_K_M's long read: the scratch from RAM and the balance".)
- **A long piece's moves laid out by the GPU from the store's RAM** (priced, 2026-12-13). The main thread packed a
  session-shaped read's moves for 3.0 ms of each of UD-Q5_K_M's pair-layers. Laid out by the lay-out kernel reading RAM
  in wgpu's queue, some 31 moves of 2.3 MB would take the queue some 3 ms of a pair's layer (its reads over the link
  cost the queue what the copy of packed memory did, 2026-12-07), which a pair that waits for the GPU adds to its read;
  copied by the copy engine into a room of VRAM and laid out from there, they would take two rooms of 32 experts, 147
  MB, beside the scratch's; and either way the moved expert's slot in RAM, which the store gives back at once, would have
  to wait for the GPU. Built instead: the copy engine's thread packs them (`results/qwen-read.md`, "A long piece's moves
  packed on the copy engine's thread": 3.8 to 5.3% on every file and both texts).
- **A long read that trades no experts** (measured, 2026-12-12). UD-Q5_K_M at a context of 262,144 (4,017 experts in
  VRAM) read 50,000 tokens in pieces of 1,024 at 1,084.74 tok/s with `--trades 1000000` and 1,216.45 as it trades:
  the moves into VRAM pay, though their copies sit in the GPU's queue (some 4.7 ms of a pair's layer of 41.1 on the
  GPU's clock, with the second piece's idle).
- **Every prompt in the fewest pieces, as even as they can be** (measured, 2026-12-12). It made a lone piece of
  1,024 and a short last one into a pair (kept: `results/qwen-read.md`, "Even pieces"), but a read of 2,103 tokens
  became three of 701, a pair and a piece alone, and took 2.10 s for 1.90 as a pair of 1,024 and a last 55 in a
  scripted session; only the lone piece and its short last one are cut anew. Two pairs of 526 for those 2,103 tokens
  read at 909.83 and 917.29 tok/s for 1,039.26 and 1,016.19; a pair's two pieces made even (two of 800 for 1,024 and
  576) read at 980.13 and 980.19 for 995.88 and 975.80.
- **A checkpoint at any position, by replaying the delta rule** (priced, 2026-12-13). FrontierReplay (arXiv
  2611.26020) rebuilds a hybrid model's recurrent state at any position from a checkpoint before it, so that a prompt
  that parts from the context in mid-history is read from where it parts and not from the checkpoint before. Here the
  eight checkpoints and the one pinned at the end of the system text and tools bound that already. In a real Claude
  Code session of 2026-12-13 on UD-Q5_K_M (93 requests, a context up to 136,000 positions; `lab/logdepth.py`) reading
  took 67.4 s of the model's 573.7 and its longest read was 9,171 tokens, most of it new text: such a checkpoint
  could save a part of those 12% at most. Not built.
- **Around a session's reads after its replies** (2026-12-14; the replays and the cycle of
  [results/qwen-read.md](../results/qwen-read.md#a-sessions-reads-after-its-replies-2026-12-14), UD-Q5_K_M as the app
  starts it at a context of 262,144; what was kept is there). Each a rig job against the run beside it:
  - **RAM keeping the bytes of an expert a piece moves into VRAM** (counted, not built), so that it need not be read
    from the drive when it leaves again: RAM has some 980 slots more than the experts VRAM lacks. Over the 88,000
    moves of the session read with no reply written, the expert leaving had itself been moved in within the last
    1,000 moves at 18% of them (11% within 62, which the packing thread's pin holds already; RAM still held 15%), in
    1,001 to 2,000 at 28%, longer ago at 47%: the spare slots would hold what 6.5% more of them need.
  - **A long piece alone with its scratch sized by the balance**, as a pair's piece has (measured, no gain): the
    session's reads of 512 to 1,023 tokens in 3.97 s for 4.00. The piece's layer was not waiting for the CPU's experts
    (4.6 ms) but for its moves' packing and copies before its VRAM experts (7.0 ms of 18.2 for 19 moves a layer).
  - **A piece alone making all its moves after the layer** (measured, lost): those reads in 4.16 s for 3.97 to 4.00,
    and those of 256 to 511 tokens in 3.90 s for 3.61. With no move before its experts the GPU still waited 5.6 ms a
    layer between a piece's picks and its experts, for the scratch's copies, which now carried the moved experts' work.
  - **The experts a piece's moves put out of VRAM read back into RAM at once** (measured, not kept), where a pair's
    second piece waited 1.2 to 1.6 ms of its layer for the drive to bring back what its first piece's moves had just
    put out: the cycle's first pairs after a reply at 36.7 to 39.6 ms a layer for six and 43.8 and 44.4 for two, for
    39.1 to 43.2 before, and both pieces waited longer for the drive on average (1.21 and 2.24 ms for 0.21 and 1.18).
    Leaving the written experts in place removed those moves instead.
  - **A piece's trades by its picks alone in a session** (`KEYHOLE_WRITTEN=0`; measured, no gain): the session's
    reads 15.12 s for 15.10, its replies 209.81 s for 208.04.
  - **Pieces of 256 positions and more as long ones** (`--long 256` with the matrix units and the delta rule's
    chunks from 256; measured, no gain): the session's reads of 256 to 511 tokens, read with no reply written, in
    3.48 s for 3.61 and 3.72.
  - **A short piece alone, not as its halves** (`KEYHOLE_HALVES_FROM=0`; measured, lost): reads of 32 to 63 tokens
    14.5% longer, of 64 to 127 12.7%, of 128 to 255 25.8% (two reads). A piece that trades nothing keeps its halves.
  - **A lead of 16 picks for a session's trades** (measured, no gain there): with the replies written the reads took
    15.07 s for 15.10; it is kept for the trades by picks of a fresh context, where it gains.

- **The card kept busy while a piece waits, on the RX 7900 GRE's driver of 2026-12-17** (measured, 2026-12-18, driver
  32.0.32031.5009): a piece of a prompt waits at each layer for the CPU's experts, and since 2026-12-07 one workgroup
  keeps the card busy meanwhile (`engine/src/qwen4/busy.rs`), because its clock then dropped: that day a lone piece of
  757 took 21.7 ms a layer up to its picks without it. Today the same takes what it takes with it. The wiki text's first
  757 tokens (the first 3,028 bytes of `engine/fixtures/qwen4-35b-wiki-1200.bin`), in the order off, on, on, off,
  `KEYHOLE_TIMES=2 [KEYHOLE_BUSY=0] $E run $MUX engine/fixtures/qwen4-35b-warm-wiki-1200.bin wiki-757.bin --tokens 1
  --ctx 8192 --ram-gb 16`: 6.6, 6.5, 6.6 and 6.5 ms a layer up to the picks, 1,306.6, 1,302.4, 1,274.1 and 1,283.1 tok/s;
  the code prompt the same way, 12.2, 12.3, 12.3 and 12.3 ms. The word the CPU writes must be in AMD's memory that the
  card does not cache (`VK_AMD_device_coherent_memory`): in this card's other host-visible memory a waiting kernel saw
  the write never, or in up to 38 of 84 tries and 70 µs to 5.5 ms late. It stays on by default on AMD's cards: it costs
  nothing that shows here, and a card or driver whose clock still drops in these waits keeps its gain. Which change
  took the slowdown away, the engine's or the driver's, was not looked for.
- **A long piece's h′ brought into RAM by the copy engine** (measured, 2026-12-19, UD-IQ4_XS's long read of 100,000
  tokens at a context of 131,072, the RX 7900 GRE's driver of 2026-12-17). A long piece's h′ (16.8 MB at 2,048
  positions) went through wgpu's queue into a staging buffer, a copy that took the GPU 0.65 ms of each piece-layer. Built
  in its place: the queue copied h′ into VRAM of its own (made for both queues), 0.04 ms, and set an event; the CPU,
  seeing it, had the copy engine bring h′ into RAM it caches and read it there. The read went at 1,563.88 tok/s for
  1,560.43 without it, and at 1,558.99 for 1,545.03 with the CPU's wait for the copy put just before its own experts
  (one rig job each). `KEYHOLE_TIMELINE` showed why: after each layer up to its picks, the queue's next work began some
  0.64 ms later while the copy engine copied, and 0.17 ms later with a copy of 4 bytes in its place, the queue's own
  stamps 0.05 ms apart before it; with the barrier that makes the copy seen by the copy engine taken out (its words then
  unsure, for the time alone), 0.66. So the copy engine's copy cost the queue what the queue's own copy did, and 33.6 MB of
  VRAM besides. Kept instead: the queue's copy into RAM the CPU reads it from where it is, which takes the CPU's copy out
  of a staging buffer away (`results/qwen-read.md`, "A long read's hand-offs"). Why the copy engine's copy holds the
  queue back was not looked into; the moves' copies of a long piece may do the same (a piece's experts begin 0.7 to 1.2
  ms after the layer before them where its moves are 5 or 6, 0.1 to 0.5 where they are 2).
- **A piece's next layer's commands made before its CPU experts** (measured, 2026-12-19, UD-IQ4_XS's long read of
  100,000 tokens). At the boundary where the GPU has done a piece's experts and waits for its CPU sum, the main thread
  writes the sum and then makes the next layer's commands up to its picks (some 0.13 ms) before it submits them, and the
  GPU's queue began that layer 0.3 to 0.5 ms after the sum's mark. Made while the GPU ran the layer's experts, before the
  CPU's, and submitted once the sum was written (not for the first and the n-gram layers): 1,566.56 tok/s for 1,557.82
  with this build run first, and 1,566.34 for 1,573.24 with it run second, one rig job each: no gain, and the second
  run of each job the slower. Not kept.
- **A long piece's attention reading its queries from the run's buffer** (measured, 2026-12-19, `kbench rewrites group`).
  `attend_group` reads a position's queries for its eight heads once into workgroup memory and each thread reads them
  there for every key: eight reads of workgroup memory for each key's 16 bytes. Read instead from the run's buffer at an
  address the same for every thread of the workgroup, which a driver may load once a wave, every word stayed the same
  but 300 positions at 8,000 took 4.62 ms for 3.39 with 16 heads over 2 key heads, and 4.65 for 4.70 with 24.
- **An NVIDIA card kept busy while a piece waits** (measured, 2026-12-18, an RTX 3070 Laptop GPU with 8 GB, driver
  616.92, a test build not kept): NVIDIA's cards have no memory the card does not cache. A kernel that waited for the
  CPU's word saw it, every time and 15 µs after the write at the median, only in the card's VRAM reached through the
  bus (its device-local, host-visible, coherent type); in host RAM's coherent types, cached or not, it never saw it and
  each wait lasted all its 65,536 looks (8.8 to 9.1 ms). Kept busy that way, the runs above in the same order: the
  piece of 757 read at 467.0 and 477.8 tok/s without and 466.2 and 477.2 with, 10.8 ms a layer up to its picks both
  ways; the code prompt at 286.1 and 271.0 without and 252.7 and 336.2 with, the laptop at its power limit (one run's
  layers 28.0 ms, the others 16.9 to 20.9). The core clock stayed at 1,905 MHz at the median in every run, and bursts of
  work after gaps of 2 to 25 ms ran no slower than back to back. NVIDIA's clock does not drop in these waits, so there
  is nothing to keep busy; the engine keeps none on NVIDIA's cards, as before.
- **A read's lone last piece cut into an even pair** (measured, 2026-12-22, UD-IQ4_XS, without the drive's wait). A
  piece of over 1,023 positions that no other goes with leaves the GPU idle for 5.5 to 7.6 of a layer's 29 to 30 ms,
  where in a pair the CPU computes one piece's experts while the GPU runs the other. Cut in two, a read of 2,048
  tokens took 951.0 ms for 1,052.1, of 1,800 840.1 for 925.5, of 1,500 716.8 for 789.8, of 1,100 565.1 for 623.0 (one
  job, one order), with other last bits. But that is `engine run`, whose pieces are of up to 2,048 positions; the
  server's are of 1,024 at most, so there such a read is a pair already. Taken out.
- **Around a prompt's n-gram rows** (2026-12-22; what was kept is in [results/qwen-read.md](../results/qwen-read.md),
  "A prompt's n-gram rows"). A list of common n-grams held from the load: other texts held 24% of a text's pairs of
  tokens and 14% of its triples, some 10 ms of a read of 2,048 tokens, for some 800,000 reads at each load (counted).
  Asking for the rows when the server has the prompt, before the read begins: 2 ms at most, since the server's part is
  that short (measured). A read's pieces of 1,024 positions taken as long ones: a read of 700 tokens 418.8 ms for
  433.4 without the drive's wait, with other last bits. Trading in both halves of a short piece
  (`KEYHOLE_TRADING_HALVES=1`): 1,068.2 ms for 1,078.9 at 2,048 tokens and 432.7 for 425.3 at 700. The rows of a
  written pass: they come 0.25 ms after they are asked for and are needed after 0.7 to 0.9; 20 of 248 passes waited
  more than 0.1 ms.

## Small things on the GPU

Each of these kept the bits and did not pay, or moved the bits for nothing
(`results/qwen-kernels.md`, "What was tried and did not help" and "Tried on the GPU's side and not
kept"):

- IQ4_NL's table of levels in workgroup memory: the small products 0.27 ms faster, the VRAM experts
  0.6 ms slower.
- A layer's two GPU passes as one: 10.83 ms for 10.90, inside the runs' spread.
- The delta rule's walks asked for 8 rows at a time: 11.95 ms for 11.97, and the bits moved.
- The attention's scores a key a workgroup: 0.43 ms for 0.46 alone, and not the same sums.
- At Qwen4-35B-A3B's shapes (`results/qwen-kernels.md`, the ninth pass; kbench, ms a step or a run
  on the GPU's clock):
  - A step's attention with a head's columns cut among four workgroups: the same bits, 7.09 ms for
    7.09 up to the picks, a run of 4 9.52 for 9.36.
  - The VRAM experts' gate and up asking for 2 or 4 steps of a thread's walk at a time: 3.10 and
    2.88 ms for 2.65 as it was (all 8 at once: 2.27, kept); with 4 rows a workgroup: 2.55 for 2.27.
  - The same 8 steps ahead with the add left to the compiler: 14,322 of 49,152 words other than the
    kernel's; written as one `fma`, the same bits.
  - A run of 4's products asking ahead: 9.52 + 4.06 ms for 9.09 + 3.74.
  - The router's bf16 product asking for all 8 steps: 7.03 ms for 7.09, a run of 2 7.78 for 7.62.
- At Qwen4-35B-A3B's shapes, the tenth pass (`results/qwen-kernels.md`; kbench, 30 runs, ms up to
  the picks):
  - The write-backs with all of a thread's elements asked for at once, held in registers for the
    norm: 6.29 and 6.27 ms a step for 6.49 and 6.43, but the sum of squares did not keep its adds
    (Qwen4-35B-A3B's 4-bit gate moved at its ninth token; with γ, or x and γ, asked for before the
    fold, a third of n's words moved). Only the norm's loads asked for at once kept the bits, and
    gained nothing: 6.39 and 6.30 for 6.36 and 6.35. (Built with the bits kept in the fourteenth
    pass, once the driver's machine code showed the order of its adds and of the norm's products.)
  - The mixers' low-rank step, up product and output in one kernel of two positions a workgroup for
    a short run: 7.02 and 7.15 ms a run of 2 for 7.07 and 7.10 as three kernels (one workgroup a
    position: 6.97 and 7.01, kept); of four positions a workgroup it gave other bits.
- At Qwen4-35B-A3B's shapes, the fourteenth pass (`results/qwen-kernels.md`; kbench, 30 runs, ms a
  step up to the picks):
  - A step's delta rule with each column of the state held in registers (the kernel runs of more
    than one position now take): the same bits, 6.47 and 6.55 for 6.38 and 6.52. It uses 256
    registers and spills 64 to 80 bytes a thread; alone, 30 of them took 0.31 ms for 0.35, in the step
    0.60 for 0.57.
  - A step's delta rule with its state asked for at the kernel's start, every row of a thread's
    column at once, its walks as they were: the same bits, 6.48 and 6.49 for 6.41 and 6.44.
  - The written-out write-backs with each n written (x scale) γ as the source has it: the driver,
    with γ asked for before the fold, made it (x γ) scale, and a third of n's words moved (2,814 of
    8,192 on a step); a select on a condition no workgroup fails (s < 4) did not stop it, the
    driver saw through the select. A second use of each x scale did.
- At Qwen4-35B-A3B's shapes, the fifteenth pass (`results/qwen-kernels.md`; kbench, ms):
  - A step's delta rule with a head's 128 columns among four workgroups of 32 threads (128
    workgroups for 32), each making the head's q and k norms itself, the output's norm left out
    (it would need a dispatch of its own): 0.342 alone for 0.357, 0.572 and 0.576 in the step for
    0.562 and 0.586; the layers up to their picks 6.33 and 6.40 for 6.32 and 6.29. Four times the
    workgroups read the state no faster: what a step's delta rule waits for is in each thread's own
    walks, not in how many of the card's units read the state.
  - The router's picks by ranks and merges (built): the picks 0.06 ms a step less in the step, but
    `kbench engine` read a step's layers up to their picks at 6.47 and 6.41 for 6.40 and 6.38, inside
    its spread.
- At Qwen4-35B-A3B's shapes, the sixteenth pass (`results/qwen-kernels.md`; kbench at the model's shapes,
  ms on the GPU's clock, and the engine on the 4-bit word):
  - The delta rule of a short run with every position's q̂ and k̂ norms taken before its walk down the
    positions and every output's norm after it, so that the walk meets no barrier and a position's copy
    of the state for `take_back` is written while the next is computed (each barrier waits for all of
    the workgroup's stores: `kbench isa delta_runs`). Every bit of DELTA's, outputs and copies, one to
    eight positions. kbench with the engine's four copies, the layers up to their picks: a run of two
    7.29 and 7.24 for 7.49 and 7.37, of three 8.43 and 8.47 for 8.49 and 8.42, of four 8.53 and 8.66 for
    8.66 and 8.59; on the engine 6.85 and 6.87 ms a pass of two for 6.90 and 6.93, 7.89 and 7.91 of three
    for 7.90 and 7.90, 8.35 and 8.36 of four for 8.45 and 8.45. The copies are bandwidth (2 MB a copy a
    layer), not waits: overlapping them with the next position's work gives little. Taken out; the
    copies behind the hand-off are priced in the record.
  - A step's Q8_0 products asking for a thread's whole walk at once (up to 32 steps, or 16, or 8, where
    they ask for 4): the same bits, and the layers up to their picks 6.93, 6.85 and 6.86 ms (32), 6.71
    and 6.99 (16), 6.50 and 6.60 (8) for 6.55, 6.42 and 6.50 as they are (`KBENCH_AHEAD=all`, `all16`,
    `all8`). As the second pass found for the mixers at Flash-Next's shapes.
  - The VRAM experts' IQ4_NL levels computed from the code instead of looked up: as the nearest whole
    number to a polynomial of degree 4 in the code (within 0.477 of every level in f32, so the same
    bits) the shared and VRAM experts took 2.33 and 2.37 ms a step for 2.22 and 2.23, 2.98 and 2.97 a run
    of two for 2.62 and 2.62, 4.32 and 4.35 a run of four for 3.63 and 3.71; as the code less 8 (Q4_0's
    levels, wrong numbers, to time a kernel with no lookup at all) 2.24 and 2.26, 2.64 and 2.62, 3.58
    and 3.54. Without the lookups' loads the driver asked for the weights a few at a time (56 to 59
    VGPRs and 54 waits, where the table in workgroup memory has 87 and asks for all of them first).
    The table in workgroup memory is kept (2.01 and 2.04 a step, 3.12 and 3.13 a run of four).
  - That table in Flash-Next's step products (its mixers are IQ4_NL): the layers up to their picks 10.32
    and 10.23 ms a step for 10.33 and 10.48, 11.02 and 11.04 a run of two for 11.09 and 10.65: nothing.
    The products keep the constant array.
- **Several positions of a run sharing the keys and values their attention loads** (priced by its ceiling,
  2026-12-15, not built). Neighbouring positions choose many of the same blocks, and each position's workgroups load
  its own. `kbench kvpass 10300` (Flash-Next's shapes, twelve attention layers, us for all of them): a run of four
  whose positions choose blocks of their own 1,347.8 for its scores and 496.6 for its sums, the same blocks for all
  four 820.5 and 422.0, one position 310.7 and 414.5. So whole-run sharing is worth 0.60 ms by the card's cache
  alone; on real choices, which share about half, a kernel that walked the shared blocks once could gain part of it,
  some 1% of a written pass at most, for a workgroup that holds several positions' scores. Not measured on
  Qwen4-35B-A3B's shapes ([prior-art.md](prior-art.md#flashattention-attention-whose-scores-stay-in-fast-memory-2026-12-15)).
- **IQ4_XS's levels from workgroup memory for a prompt's read** (measured, 2026-12-06, UD-IQ4_XS,
  the drawn and the most likely kept text, one job). The table that made the GPU's VRAM experts 8%
  shorter in a written pass (1.74 ms a token to 1.60, kept) left the read's experts by expert where
  they were: 1.20 us an (expert, position) pair for 1.21, the read 728.4 tok/s for 728.0. In that
  kernel each unit's weights serve four pairs, so the levels' loads are not what it waits for. What
  its 1.20 us are made of (against IQ4_NL's 0.71 for experts 4% larger) was not found.
  (`results/quants.md`, "IQ4_XS's levels from workgroup memory".)
- **Q4_K's codes by one mask a word in the read's experts by expert** (measured, 2026-12-06,
  UD-Q4_K_XL, the kept drawn text, the build and the change in turn, two of each). The driver turns
  each Q4_K weight into a four-bit extraction, a conversion and a fused multiply-subtract (`kbench
  isa many_q4k`: 144 `v_bfe_u32` in a loop of 1,158 instructions); with the mask read from workgroup
  memory, which it cannot fold, 49 were left, the loop 93 instructions shorter, 119 registers for
  131, the same bits (the by-expert gates `c09200d20c5c058d` and `df8e07a8ebf5956c`). The kernel
  went from 0.95 and 0.96 us an (expert, position) pair to 0.94 and 0.93; the read 808.8 and 813.5
  tok/s for 816.4 and 809.1, the written speed as before (97.00 and 95.80 for 95.76 and 97.31). A
  kernel that loses 8% of its instructions for 2% of its time does not wait for its instructions.
  Backed out. (`results/quants.md`, "What the read's experts by expert are made of on K-quants".)
- **IQ4_XS's levels picked from four words of signed bytes** (measured, 2026-12-06, `kbench kqmany`
  on UD-IQ4_XS's file, a layer of 1,024 positions, one run each). In place of a load from the
  workgroup table for each weight, the word chosen by the code's top two bits and the byte by its
  low two, sign-extended: the same values and bits (`891f4e9347a00485` by expert,
  `ccedd55e2892fec9` a step), 392 `v_cndmask` and 187 registers in the kernel, and 9.41 ms a layer
  for the table's 9.23 at 6 pairs a column (10.80 for 9.44 at 8). The selects cost more than the
  loads they replace. (`results/quants.md`, "6 pairs a read".)
- At Qwen4-35B-A3B's shapes, a prompt's piece, the seventeenth pass (`results/qwen-kernels.md`;
  kbench, a piece of 1,024 positions at 8,192, ms of its 40 layers up to their picks):
  - The batch's attention by key head with each head's queries read from memory where they are used
    (4,608 loads of a query a thread): 707 and 705 ms for ATTEND's 823 and 824; with the queries read
    once into workgroup memory, 662 and 662 (kept). The same bits either way.
- At Qwen4-35B-A3B's shapes, a piece's products, the eighteenth pass (`results/qwen-kernels.md`;
  kbench qforms, a piece of 1,024, us a matrix, every form checked for the step kernel's bits at
  every position):
  - The batch's Q8_0 walk asking for each word's weights, scales and inputs before the adds of the
    word before it (two sets of registers by turns): the same bits, and the compiler did not keep the
    order. Asked for in a branch, it waited for every load at the branch's end, the next word's too;
    asked for without one (a word past the walk read as its last), it moved the weights' loads back
    down to their adds (`kbench isa q8_batch_next`). The linear layers' input product 5,529 and 5,639
    for 5,704 and 5,740 in two jobs, the attention's q, k, v 4,090 and 4,196 for 4,296 and 4,144: 1
    to 3%, inside the runs' spread (the shared expert's gate and up, the same kernel in both forms,
    measured 711 and 660 in one job). 140 VGPRs for 106. Taken out.
  - The halving by pairs of threads (`k::trade`) on rows of more than 512 weights: 2 to 7% slower
    than the halving spread over the threads (the linear layers' input product 5,861 for 5,689, their
    output 2,126 for 2,005, the mixers' down products 592 for 552, the shared expert's gate and up
    502 for 444), where on rows of 256 and 512 it took 820 for 1,155 and 285 for 341. Kept for rows
    of 512 or fewer.
- At Qwen4-35B-A3B's shapes, a written pass, the nineteenth pass (`results/qwen-kernels.md`; kbench at
  position 10,300 with the engine's four copies of the recurrent state, ms on the GPU's clock up to the
  picks):
  - The convolution folded into the delta rule's relay (`k::delta_relay`), each thread computing its
    column's q, k and v channels by CONV's statements and leaving CONV's window, so that a run of up to
    4 positions has no convolution kernel: a step 6.60 and 6.78 for 6.45 and 6.59 without it, and the
    bits moved (of a step's output 1,210 of 4,096 words, of its state 43,390 of 524,288; the window's
    the same): in the larger kernel the driver compiled CONV's sum of four products or its silu
    otherwise. Taken out.
  - The indexer's q and k product right after the attention's, into a buffer of the layer's own that
    nothing before it in the command buffer used, so that wgpu puts no barrier between the two products
    and the card may run them side by side: a step 6.34 and 6.32 for 6.35 and 6.40, a run of 2 7.04 and
    7.11 for 7.06 and 7.09. Nothing. Taken out.
  - A step's attention by class (`k::attend_class`) with each class's workgroup reading the scores from
    memory in loops, one score at a time, for the maximum, the 256 lanes' sums and each chunk's
    numerators: a step 6.91 and 6.84 for 6.47 and 6.68 by ATTEND, a run of 2 7.59 and 7.62 for 7.21 and
    7.17. Each loop waited for memory once a score. With the scores read once into workgroup memory and
    32 values asked for at once it is kept (0.38 ms of the attention's kernels in the step for 0.50).
  - Its classes joined in registers as `(p0 + p2) + (p1 + p3)`: the driver added them as
    `((p2 + p0) + p1) + p3` (`kbench isa attend_join`) and 28% of the output's words differed from
    ATTEND's; each step of the tree through workgroup memory, as ATTEND's, gives every word.
  - A step's new recurrent state written behind its picks: the relay leaving each value head's terms
    of the update (Sᵀk̂ and v of each column, k̂, β, the decay) in place of its writes of the state, and
    a kernel of its own writing the new state from them with the VRAM experts, where the GPU waits for
    the CPU's experts. The same bits (checked in kbench against the relay, every word of the output
    and of the state at 32 and 48 value heads, one copy of the state and four; the check went with it).
    The relay without its writes took 0.285 ms of a step's 30 layers in the step for 0.533, but the
    writing kernel took 0.526 in the step (0.257 alone): the writes cost what they cost wherever they
    go. On the engine at the word's load (this build ran first, then the build without it, the kept
    drawn reply): a pass of one position's layers up to their picks 5.72 ms for 5.84, its shared and
    VRAM experts 2.37 for 1.96, the GPU idle until the CPU's sums 0.62 for 0.83, the pass 11.0 ms for
    10.9; written 107.95 tok/s for 107.73. Backed out. (The writing kernel there read each row of the
    state just before writing its new value; read all first, it took as long in kbench.)
  - The delta rule's relay with 2 threads a column (64 rows each) or 8 (16 rows each), where 4 is kept:
    in the step 0.587 and 0.581 ms (2) for 0.521 (4); a step's layers up to their picks 6.28 (2) and 6.35
    (8) for 6.35 and 6.40 (4) in one job.
- At Qwen4-35B-A3B's shapes, a written pass, the twentieth pass (`results/qwen-kernels.md`; kbench at
  position 10,300 with the engine's four copies of the recurrent state, `kbench engine 10300 N 15`, ms
  on the GPU's clock up to the picks, each pair in one job):
  - A step's new recurrent state written over the copy it read, where the ring writes the next copy
    (`KBENCH_COPIES=1`, every position in place, against 4): a step 6.45 and 6.48 for 6.54 and 6.39.
    Writing in place costs the card what writing elsewhere does. Not built.
  - A short run's products with 2 or 4 rows a workgroup (PRODUCT's R, rows `period` apart, so that a
    load of a position's input serves them all), where they take one: a run of 4 8.80 and 8.91 (2 rows)
    and 9.01 and 8.94 (4 rows) for 8.73 and 8.68; a run of 2 7.78 (2 rows) and 8.08 (4 rows) for 7.23.
    The same logits. Fewer workgroups, and their halvings of 8 or 16 sums a thread, cost more than the
    inputs' reads they save. Not built.
  - Runs of 3 and 4 with every Q8_0 product of 2,048 rows or fewer asking ahead (the linear layers'
    and the attention's output products, the shared expert's): a run of 4 8.65 for 8.65 with none;
    the mixers' down products of 260 rows alone took 8.49 and 8.38 (kept). The products of 1,024 and
    2,048 rows lose there what those gain.
  - The delta rule's relay with a position's relay of Sᵀq̂ carrying the next position's Sᵀk̂ beside it
    (both read the state the position leaves), so that a run has one relay a position and one more,
    on top of its norms and inputs taken outside the walk (`k::delta_relay`, kept): every word of
    DELTA's (`kbench rewrites delta`, relays of 2, 4 and 8, runs of 1 to 300, one copy and eight), and
    in one job a run of 4 8.77 and 8.61 for 7.86 without it (8.57 a position at a time, as before), a
    run of 2 7.40 for 7.18 (7.43), a step 6.65 for 6.51. Taken out.
- At Qwen4-35B-A3B's shapes, a written pass's hand-off into RAM without the GPU's copies of h′ and the picks
  (`results/qwen-kernels.md`, "A written pass's hand-off without its copies"; the round's like-for-like
  command at the word's load, each form against the copies, `KEYHOLE_HAND=0`, in one job; us a layer of a run
  of one position up to the picks, the GPU's shared and VRAM experts, and the CPU's way to its picks past the
  run's quickest layer; the copies 146.1 to 146.3, 50.7, 1.1 to 1.6). Kept: the picks' kernel writing the
  picks, and h′ where the CPU computes one of a position's picks, into memory the card caches. Not kept:
  - Every h′ copied by the picks' kernel into memory the card caches: 145.5, 49.6, 4.8 (the barrier to the
    CPU writes the card's cache back); a pass of one position 10.4 ms either way, 114.78 tok/s for 115.02.
  - The memory of the kind the card does not cache (`Gpu::host_word`), so that the barrier has nothing to write
    back: every h′ by the picks' kernel 151.4, 45.3, 0.7, a pass of one position's layers up to their picks
    6.05 ms for 5.84 and its experts 1.74 for 1.95, 115.26 tok/s for 115.02; h′ only where the CPU needs it
    148.5 (the picks alone), 45.3, 0.6, 115.42 tok/s for 114.84; at a full context's load 95.10 tok/s for
    97.06 with the kept form. The writing kernel waits for its writes over the link: 2.3 us a layer for the
    picks alone, 5 with h′.
  - Every h′ written by hc_ffn_up's kernel beside its own output (`k::mixer_up` with a second output), so
    that its writes go while the router and the picks run: in uncached memory 153.5, 45.7, 0.6 (each of its
    2,048 workgroups waits for its one word), 111.91 tok/s for 114.17; in cached memory 144.9, 50.0, 4.9,
    116.58 tok/s, as the kept form, which needs no second form of the mixer's kernel.
  - The event's barrier for the hand-off's buffer alone (`VkBufferMemoryBarrier`) in place of all memory:
    the CPU saw its picks 1.1 to 1.5 us past the quickest layer, as with the copies, and the GPU's experts
    took 2 to 2.5 us a layer longer; 116.04 and 116.08 tok/s for 116.84 at the word's load, 96.55 for 95.74
    at a full context's (first place against second). The join's wait with a buffer's barrier on cpu_in:
    95.45 for 95.74 at a full context's load.
- At Qwen4-35B-A3B's shapes, a written pass's weights read into the card's cache beside the kernels that wait, the
  twenty-first pass (`results/qwen-kernels.md`; `kbench engine 10300 1 15` with `KBENCH_FETCH`, ms of a step's layers
  up to their picks on the GPU's clock, each against the step without it in the same job). Kept: five fetches of 16
  workgroups (the router's, the indexer's, three parts of the token mixers' output products). Not kept:
  - Fetches of 48 workgroups: 4 MiB of the linear layers' output product beside the delta rule 5.95 and 5.93 for 5.87,
    2 MiB 5.92 and 5.94 for 5.88 (with 16: 5.84 and 5.85 for 4 MiB); with fetches beside the indexer's choice, the
    attention's scores and its classes as well 6.00 and 6.01. A fetch that outlasts the kernel beside it holds the next
    kernel's barrier, and many workgroups slow the kernel they run beside.
  - More bytes beside the write-back after the token mixer: the router's with the shared expert's first 1, 2 and 4.5
    MiB, 5.80, 5.88 and 5.97 for 5.75 with the router's alone, the shared and VRAM experts 0.05 to 0.10 ms shorter.
    The shared expert's gate and up beside the delta rule and the attention's classes (2 and 4.4 MiB): 5.85 and 5.94
    for 5.75, its products 1.78 and 1.80 for 1.88; the two mixers of the feed-forward half and the router (5.5 MiB)
    there: 5.97 and 5.94 for 5.88 and 5.86.
  - The delta rule's state (2 MiB, the copy a step reads) beside the convolution: 5.74 and 5.73 for 5.73 and 5.71.
    The delta rule waits for its walks, not for its state's reads.
  - The next layer's mixer (2.2 and 4.4 MiB) beside the VRAM experts' gate and up: the layers up to their picks 0.07
    and 0.21 ms shorter, the shared and VRAM experts 0.12 and 0.29 longer. In the engine a layer whose CPU part
    outlasts the GPU's experts would hide it, but the commands are made before the picks say which layers those are;
    the cache warm-up (`KEYHOLE_WARM`) reads in that wait and stops when the CPU is done.
  - The shared expert's gate and up beside the VRAM experts' with no barrier between them (`KBENCH_VRAM_ORDER`): a
    step's shared and VRAM experts 1.93 to 2.04 ms for 1.89, a run of 3's 2.60 to 2.67 for 2.54. Both read at the
    memory's rate and share it.
  - The indexer's q and k product before the attention's, with no barrier between them (`KBENCH_IDX_FIRST=1`): 5.85
    and 5.87 for 5.88 and 5.86.
- At Qwen4-35B-A3B's shapes, a written pass's short runs and VRAM experts, the twenty-second pass (`results/qwen-kernels.md`;
  `kbench kqruns` on UD-IQ4_XS's experts with the warm-up's routing of consecutive tokens, each run's experts read cold, us
  a layer, every form against the kernels as built in the same job; `kbench engine 10300` at the 4-bit-experts file's
  shapes, ms on the GPU's clock). Kept: a short run's gate and up with its positions together in the grid. Not kept:
  - Each expert a run picked read once, by kernels that scan the run's picks: gate and up with a workgroup whose expert an
    earlier position picked doing nothing and the others computing the expert for every later position that picked it;
    down with the first workgroup of a block of rows taking every position, the run's experts listed in workgroup memory
    and dealt to the workgroup's quarters. Every word the same. A run of four (17.3 experts for 32 pairs a layer): gate
    and up 77.4 for 62.3, down 62.5 (a row a workgroup) and 89.6 (two) for 34.4; a step: gate and up 36.3 for 24.6, down
    22.8 and 30.8 for 11.6. Scanned one pick at a time, down took 225 to 255; scanned by scalar loads without barriers,
    gate and up took 84.5. The bound, only each expert's first pair computed (wrong numbers): 49.2 and 23.7. The gate and
    up kernel's workgroups take a row each, some 2 us; the scan's loads and barriers lengthen every one of them more than
    the reads they save, and down's work in one workgroup a block of rows runs one expert after another. Taken out; the
    positions together in the grid (kept) take a run of four's gate and up to 50.7 with no scan.
  - Down with the run's positions together in the grid, as gate and up have it: a run of four 37.3 for 36.6, of three
    28.3 for 28.0. Down's workgroups are not waiting on the expert's bytes.
  - Down asking for all its picks' weights before it uses any (its guard on a pick past the position's n taken off, that
    pick reading pick n - 1's weights, its loops to 4 picks a half where they went to 6): the same bits, a step 14.0 for
    11.7, a run of four 39.9 for 36.7.
  - The shared expert's gate and up right after the router's product, with no barrier between them, before the picks
    (`KBENCH_SHARED=early`): a step's layers up to their picks 5.78 and 5.78 ms for 5.63 and 5.64, its shared and VRAM
    experts 1.69 and 1.69 for 1.91 and 1.92; a run of four 7.83 for 7.67 and 2.14 for 2.41. The GPU's part 0.07 to 0.11
    ms shorter and the CPU's picks some 0.15 ms later a pass, which the layers where the CPU computes three experts or
    more would pay again as a wait. Not built in the engine.
  - A short run's Q4_K down by eight threads a row, its positions together (`KBENCH_DOWN=8x1` in `kbench kqruns`): the
    same bits, a run of four 36.7 for 29.4, of three 27.1 for 22.8, of two 19.3 for 16.8. Built in the engine (a short
    run's down by its job's runs) and timed in one job, off, on, off, on, the same tokens (UD-IQ4_XS, the code prompt): a
    pass of four's shared and VRAM experts 4.13 and 4.14 ms off, 4.12 and 4.12 on; written 222.18 and 221.68 tok/s off,
    219.29 and 220.32 on. Taken out.
- **A written run's VRAM experts each read once for every position that picked them** (measured, 2026-12-11, `kbench
  kqruns` on UD-IQ4_XS's experts and the warm-up's routing, each run's experts read cold; which pairs share an expert
  found on the GPU from the picks, by a kernel that cost nothing that showed; every form the same bits). Computing only
  each expert's first pair would take a run of 4's VRAM experts from 88.1 us a layer to 75.3 and a run of 8's from
  171.2 to 112.8, but down follows its pairs, not its experts' bytes: 32 pairs on 17.3 experts took 37.3 us and on
  30.4 (the later positions' picks at random) 39.3. Down with each expert's rows read once took 52.6 us a run of 4
  for 37.7 and 97.5 a run of 8 for 74.9 (a pair a workgroup, 16 threads a row, its rows summed by a kernel after it),
  91.1 and 181.1 with two rows a thread, and 92.0 and 155.0 a thread a row on the run's experts as columns. Gate and
  up with the positions together are already at the bound up to 4 positions (50.7 for 49.9); read once, a unit decoded
  once for every pair, they took 50.0 at 4 for 50.8, 66.2 at 5 for 60.1, 66.0 at 6 for 74.1 and 82.4 at 8 for 98.4
  (by the run's experts as columns, dispatched indirect: 62.6, 69.9, 78.6, 94.9). Built for runs of 6 to 8 alone,
  that would be some 0.65 ms of a pass of 8 on the GPU's clock and under 1% of the README's writing benchmark. Not
  built ([qwen4-35b.md](../results/qwen4-35b.md#a-written-runs-experts-each-read-once-down-follows-its-pairs-gate-and-up-gain-from-six-positions-2026-12-11-not-built)).

- **A K-quant sub-block's scale and minimum taken out of its sum** (priced, 2026-12-11, not built). The experts' kernels
  give every weight its value before they multiply it ((d scale) code - dmin min for Q4_K, d level for IQ4_XS), as ggml
  does, so every weight takes that operation besides its multiply-add. A sub-block's sum can be written as d scale times
  the sum of code times input, less dmin min times the sum of the inputs, with other roundings. Priced by a timing-only
  kernel that scales two of a unit's eight vec4 and leaves the others as their codes (wrong numbers, the operations of
  such a kernel), `kbench kqruns` on the warm-up's routing with the positions together, us a layer, as built and so:
  a run of 1 position 39.2 and 39.7, of 2 55.4 and 55.1, of 4 88.5 and 86.0 (gate and up 50.7 and 50.8, down 37.7 and
  34.1), of 8 170.3 and 163.1 (gate and up 97.8 and 97.6, down 73.6 and 65.5). Down gains a tenth and gate and up
  nothing: 0.1 ms of a pass of four positions and 0.3 of a pass of eight, under 1% of a written reply, for bits that
  would move. The kernels' time in a run is not in that operation.
- **The delta rule's two sums as each group's own chain** (priced, 2026-12-11, not built). A run's delta rule keeps a
  column of the state among four groups of threads, and its sums Sᵀk̂ and Sᵀq̂ are each one chain of 128 fused
  multiply-adds handed from group to group behind a barrier, so that they round as the step's kernel rounds them: ten
  barriers a position. With each group summing its own 32 rows and the four sums added behind one barrier (other
  roundings; a timing-only kernel), `kbench step 4000 N` at Qwen4-35B-A3B's shapes, the delta rule's 30 layers in ms: a
  step 0.409 as built and 0.367 so, a run of 4 0.532 and 0.503, a run of 8 0.850 and 0.714; the whole step's median
  14.64 and 14.35, 14.82 and 14.61, 17.17 and 17.10. At most 0.14 ms of a pass of eight positions, for bits that would
  move in every kernel of the delta rule and every gate. Since its norms were taken out of the walk (the twentieth
  pass) a further position costs the delta rule 0.06 ms, not the 0.27 of before.
- **Short runs on the card's matrix units** (measured, `kbench mma short`, 2026-12-10). The long piece's Q8_0 kernel in a
  shape of 32 positions a workgroup against the engine's kernels of a step and of runs of 2, 4 and 8, at
  Qwen4-35B-A3B's largest dense products: 700 to 715 us against 118 to 126 for the 12352 x 2048, about 6 times
  slower at every length; the engine's kernels hardly grow from 1 position to 8 alone. A pass's further positions
  cost their experts' reads (`results/qwen4-35b.md`, "What a pass's further positions cost").
- **f16 limbs on the card's matrix units** (measured, `kbench mma probe`). Each number as three f16
  limbs with sums in f32 would take three products where int8 limbs take four, at the same rate (47.7 T
  multiply-adds a second for both, `kbench mma rate`). But the card's f16 products into f32 do not add as
  f32 does: on inputs whose every product and sum is exact in f32, 186 of 256 components differed from
  the CPU's (-0.12500018 for -0.125). Int8 limbs with exact int32 sums were taken instead
  (`results/qwen-read.md`, "A long piece's products on the card's matrix units").
- **Larger tiles a subgroup on the matrix units** (measured, `kbench mma q8 1024 5`, the linear layers'
  input product of 12,352 × 2,048 for a piece of 1,024). A workgroup of 128 rows by 128 positions, 16
  tiles of 16 × 16 a subgroup, needs 256 registers and spills: 12,504 us in the first build and 4,210 in
  the second, against 3,490 for 128 × 64 and 3,549 for 64 × 64 (the batch's kernel: 5,175).
- **A block's four limbs summed apart on the matrix units** (measured, the same). The first build summed
  each limb into an int32 of its own (four a tile), combined them in f32 at every block, and asked for a
  block's weights and numbers only once the block before was done: 3,987 us at 64 × 64, 1.32 times as fast
  as the batch's kernel (5,256 in that job). Summing 2^8 l1 + l0 and 2^8 l3 + l2 in one int32 each, and
  asking for the next block's words before the products, took it to 3,549.
- **UD-IQ4_XS's experts by expert on the matrix units** (measured: the 50,000-token read at a full
  context's load, two rig jobs, one in each order). Written and checked (all 1,840 picks of the gate, KL
  -1.0e-9), its IQ4_XS gate and up and Q4_K down took 0.55 and 0.56 us a pair on the GPU's clock for the
  row kernel's 0.57 and 0.58 (`kquant_rows.rs`), but the read was no faster: 1,185.93 and 1,217.21 tok/s
  for 1,218.03 and 1,228.63 with the dense products alone on the units (`KEYHOLE_MMA=dense`). Taken out.
  (`results/qwen-read.md`, "A long piece's products on the card's matrix units".)
- **Flash-Next's experts by expert on the matrix units** (measured, one rig job each). Its experts, 640
  wide, took 1.50 and 1.91 us a pair on the units for the batch kernel's 1.12 and 1.15 in pieces of 2,048,
  and 3.13 for 1.54 in pieces of 677, where Qwen4-35B-A3B's, 512 wide, took 0.55 for 0.69. Not
  understood; Flash-Next's experts keep the batch's kernel. (`results/qwen-read.md`, "A long piece's
  products on the card's matrix units".)
- **Other workgroups for the matrix units' dense products** (measured). Tiles of 128 rows by 64 positions
  in the engine for 64 by 64: the same bits, the read 1,315.67 tok/s for 1,317.58 on the 4-bit-experts
  file and 1,223.80 for 1,232.75 on UD-IQ4_XS, a piece's layer up to its picks 20.6 and 22.3 ms for 20.7
  and 22.1. In `kbench mma q8 1024 5`: 256 by 32 and 128 by 32 took 3,436 and 3,522 us where 128 by 64
  took 3,420 and 64 by 64 3,647; each row of workgroup memory padded from 32 bytes to 48, 3,782 for 3,555
  at 64 by 64 and 3,476 for 3,522 at 128 by 64. For the experts by expert, workgroups of 256 rows by 32
  pairs for 128 by 32: the same bits, 0.52 us a pair for 0.53 and 0.54 on the 4-bit-experts file but 0.64
  for 0.60 and 0.61 on UD-Q4_K_M (one read each at a full context's load).
- **A long piece's limbs made once, ahead of the matrix units' products** (measured, 2026-12-12, `kbench mma q8 1024 5
  all` and `kbench mma kq KIND 1024 5 all`). The units' kernel makes each position's limbs (and for Q4_K and Q5_K the
  block's Σx) for every tile of 64 rows; a kernel of their own made them once a row of x (`mma::limbs`) and the product
  copied them in (`mma::product` with `made`), every output the engine's kernel's to the bit. The product of 12,352 ×
  2,048 for a piece of 1,024: Q8_0 3,408 us for 3,765, Q5_K 3,692 for 4,225, Q4_K 3,655 for 4,069; but Q6_K 4,249 for
  4,167 and IQ4_XS 3,542 for 3,488, whose time goes elsewhere (Q6_K's outputs' sums are twice the others', 12% of its
  kernel); Q8_0's products of 2,048 rows gained little (1,255 us for 1,261, the pass itself 31), and the 260-row ones
  lost. On the
  files the products that gain are a small part of a read: some 18 ms of a piece of 1,024 on the 4-bit-experts file and
  on UD-IQ4_XS (2.3% and 2.2%), some 3 ms on UD-Q5_K_M (0.4%), from kbench's piece totals. Not taken into the engine;
  the experts by expert, whose gate and up make each pair's limbs 8 times, were not measured.
  (`results/qwen-read.md`, "A long piece's products on the matrix units: where the time goes".)
- **NVIDIA's matrix units for a run's products of fewer than 512 positions** (measured, 2026-12-18, an RTX 3070 Laptop GPU,
  `kbench mma read MODEL 5` on UD-IQ4_XS with the card's own read shapes). A layer's fixed products took 32.6 us a position
  on the units in pieces of 150 for the read's kernels' 24.4, and 19.2 for 22.9 in pieces of 512: on NVIDIA's cards as on
  AMD's the units start at 512 positions (`KEYHOLE_MMA_FROM`). (`results/qwen-read.md`, "The RTX 3070 Laptop GPU's second
  run".)
- **NVIDIA's matrix units for the experts by expert in pieces of fewer than 1,024 positions** (measured, the same run).
  1.93 us a pair for the read's kernels' 1.71 in pieces of 512, 6.50 for 2.61 in pieces of 150, where in pieces of 1,024
  they took 1.36 for 1.55: an expert's column of 32 pairs is mostly empty in short pieces. On NVIDIA's units the experts by
  expert start at 1,024 (`mma::WIDE_MANY_FROM`, `KEYHOLE_MMA_MANY_FROM`).
- **A long piece's limbs made once, ahead of NVIDIA's matrix units' products** (measured, 2026-12-18, `kbench mma parts
  MODEL 4`). On the RTX 3070 Laptop GPU a layer's fixed products took 19.973 us a position at 2,048 positions with the
  limbs made ahead, for 16.425 with each tile making its own, and 21.224 for 18.915 at 512; on the RX 7900 GRE, in
  NVIDIA's arrangement, 9.138 for 8.158. The limbs are four bytes a number, as many as the input's, and every tile of rows
  still copies them into workgroup memory. Lost at every length of piece. (`results/qwen-read.md`, "Where the units' time
  goes on NVIDIA's card".)
- **NVIDIA's arrangement of the units' products on AMD's units** (measured, 2026-12-18, `kbench mma read MODEL 3` and the
  same with `KEYHOLE_MMA_UNITS=wide`, one sitting on the RX 7900 GRE). Products of 16 × 16 × 32 as two of 16 × 16 × 16,
  int8 by int8 with the low limbs less 128, the same bits: a layer's fixed products 8.066 us a position at 2,048 positions
  for AMD's own arrangement's 6.765, 8.498 for 7.049 at 1,024, the experts by expert 0.670 us a pair for 0.617. One
  arrangement for both kinds of units would cost AMD's cards some 19% of these products; each keeps its own.
- **Two stages of workgroup memory for AMD's placed kernels** (measured, 2026-12-19, `kbench mma placed`). Block b + 1's
  weights and limbs staged into one stage while block b is multiplied from the other, one barrier a block, the same bits.
  With the products and the staging in one barrier's span the driver interleaves them and holds more at once: 185 registers
  for one stage's 135 (Q5_K, 64 x 64), 249 with the loop written out by two; a layer's fixed products 8.331 us a position
  at 2,048 positions for one stage's 6.085. The barriers of the one stage cost nothing measurable in the kernels that were
  taken (cut, 5.975 us for 5.954). (`results/qwen-read.md`, "A run's products on AMD's units in kernels placed for their
  threads".)
- **Tiles of 4 x 2 a subgroup, or workgroups of eight subgroups, for the placed kernels** (measured, the same). More tiles a
  subgroup make each limb serve more rows but take 194 to 216 registers: in workgroups of four subgroups (128 x 64) a
  layer 14.767 us a position for 64 x 64's 6.238, in two (128 x 32) 6.151 for 64 x 32's 5.973. Eight subgroups of 2 x 2
  tiles (128 x 64): 7.648 for 5.933; two subgroups of 64 x 32 were taken.
- **Each limb's sum begun at the bits of 1.5 2^23** (measured, the same). An int32 that starts at 0x4b400000 and gathers a
  limb's sum (below 2^22 in magnitude) is, as an f32, 1.5 2^23 + the sum exactly: one f32 subtraction in the place of a
  conversion, and fma(s1, 2^8, s0) in the place of the shift by 2^8, f32(2^8 s1 + s0) with its one rounding: every output
  the same bits, two fewer clocks an output a block. Four sums a tile for two took 24 more registers, and the layer was
  no faster: 5.993 us for 6.047 and 5.996.
- **A placed kernel's B loaded by the units from the limbs made ahead in memory** (measured, the same). The limbs made once
  ahead (`mma::placed::limbs`) and each B matrix loaded by the units from those records, nothing of the limbs through
  workgroup memory: as written the outputs were wrong (an 8-bit matrix through a buffer of 32-bit words), and the time
  told against it anyway: Q5_K's 12,288 x 2,048 at 2,048 positions 6.891 ms for 6.414 with the records copied through
  workgroup memory.
- **The limbs made once ahead for the placed kernels** (measured, the same, `kbench mma placed`'s `+m`). A pass of its own
  makes each position's limbs once (records laid out by the product's threads), the product copies them in: Q5_K's
  12,288 x 2,048 at 2,048 positions 6.414 ms for 7.150 (-10%; before Σx by halves, which took the in-kernel limbs to
  6.723 in 128 x 32), the Q8_0 products of 2,048 columns the same, those of 4,096 slower, the 260-row products 80% slower
  (their pass reads and writes 67 MB). Some 1% of a read, for 19 MB of VRAM and a pass of its own in the engine's jobs:
  not built in.
- **Every product's row tiles first across its positions** (measured, the same). Workgroup L of those the device starts
  taking tile of rows L % tiles of the position tile L / tiles: the products of few blocks a row 6 and 11% faster (taken
  for 16 blocks or fewer), the large ones much slower (Q8_0's 8,192 x 2,048 at 2,048 positions 4.638 ms for 4.132), their
  weights read again from further off; a layer 6.520 us for 5.940. The 260-row products, whose x of 67 MB is past the
  card's last cache, no faster (0.729 ms for 0.728).
- **The limbs' bytes turned about as SWAR words or as shuffles of byte vectors** (measured, the same, `kbench mma isa`).
  Four numbers' m into four words of their limbs' bytes, written as masks and shifts, or as shuffles of u8vec4: the driver
  makes of either the same 189 instructions a block (Q8_0, 64 x 32) that it makes of the bytes stored one by one.
- **Where the placed kernels' time goes, by parts cut out, and two layouts looked at** (measured, 2026-12-21,
  `KEYHOLE_TUNED=0 KBENCH_PLACED="own;64,32,2,2/1;64,32,2,2/1@1;64,32,2,2/1@2;64,32,2,2/1@8;64,32,2,2/1@4" kbench mma
  placed $MUX 5`, UD-IQ4_XS; a kernel with a part cut gives wrong numbers). A layer's fixed products at 2,048 positions,
  us a position: 5.890 in 64 x 32 (the engine's shapes 5.739); without the epilogue (each output's conversions and scales
  a block) 5.450, 7.5% less; without the limbs (the inputs' four bytes made and stored) 5.178, 12.1% less; without the
  weights' staging 5.779, 1.9% less; without the barriers 5.954. The largest product, Q5_K's attn_qkv_gate (12,288 x
  2,048), went at 7.68 T multiply-adds a second in the engine's 128 x 32: some 64% of the 11.9 T that the units' measured
  int8 rate of 47.7 T gives at four bytes a number. Its machine code (`KBENCH_ROWS=12288 kbench mma isa 128,32,2,2
  placed1 Q5k`): 32 `v_wmma_i32_16x16x16_iu8` a block, the tiles read by 24 `ds_load_b128`, the limbs stored by 9
  `ds_store_2addr_stride64_b32` and 6 `ds_store_b32`, no store of 8 bits. So padded rows have nothing to mend (each
  tile is already 256 bytes in a row, `KEYHOLE_PLACED_SPLIT`), and stores of words are what the driver makes of the
  bytes already. The vector work beside the units' products is not hidden behind them; the ways tried to make less of
  it (the limbs made ahead, more rows a workgroup) are in this list. Not checked: the other files, NVIDIA's card.
- **Workgroups of 256 and 320 rows for the placed kernels, the limbs made by their first subgroups** (measured, the same).
  A position's limbs made once for all of a workgroup's rows (eight threads a position, the subgroups past them idle
  meanwhile), so that the 260-row products' x is made limbs once (320 x 16, five subgroups of 4 x 1 tiles) and the large
  products' limbs serve 256 rows: every output the CPU's, but slower on every product but one: the 260-row products
  0.767 ms at 2,048 positions for 64 x 16's 0.714; Q8_0's 8,192 x 2,048 4.036 for 4.194 in 256 x 32 (tiles 4 x 2), its
  2,048 x 4,096 2.173 for 2.027; a layer 6.492 to 7.403 us a position for the engine's shapes' 5.726.
- **The next layer's weights read into the card's cache from a second queue, or read past the caches** (priced, 2026-12-11).
  A queue of its own that reads the next layer's fixed weights into the 64 MB Infinity Cache while the short kernels
  wait would avoid the barrier that held the reads ahead in one queue, but competes with them for VRAM: some 0.5 ms a step
  of the short kernels' time above their floor, 0.3 to 1% of tok/s after the usual discount, if a read cached so is read
  faster, which no measurement here shows. Loads that skip the caches (RDNA's GLC, SLC and DLC bits) cannot be written in
  WGSL, and whether the driver maps SPIR-V's `Nontemporal` to them was not found; a layer streams over 100 MB, so little
  of it is kept anyway. Not built.
- **A long piece's delta rule by chunks: its walk in other forms** (2026-12-12; `results/qwen-read.md`, "A long piece's
  delta rule by chunks"). `engine timing` at Qwen4-35B-A3B's shapes, a piece of 2,048, ms a position over the 30 layers,
  where the walk kept is 0.014 (0.025 as first laid out): each chunk's keys, products and numbers held in workgroup
  memory, 33 KB a workgroup, 0.035 for 0.028, the card then holding fewer of the 256 workgroups at once; the keys and
  each position's rows asked for eight vec4s at a time in place of four, 0.016.
- **A piece's K-quant experts a thread a row, its 32 sums in one thread** (measured, 2026-12-19, `kbench xmany MODEL 3`
  and `kbench mma read MODEL 3` with `KEYHOLE_READ_SHAPES=gate=1x1x16g256,...`, UD-IQ4_XS, 8 experts at random). A thread
  a row for 16 pairs, its input read once for the subgroup (`kquant_many`'s first form, or `kquant_reads`' shapes of
  one thread a row in workgroups of 128 to 512): gate and up 4.82 to 5.07 T a second in pieces of 2,048 for the read's
  kernel's 5.35, down 6.4 to 6.6 for 6.2. With neither the weights decoded nor the inputs read (outputs wrong) the gate
  still ran at 6.9 T: a row's units are 16 bytes of a line of 128, its rows a kilobyte apart, and taken in the halving's
  order each unit's read is a line of its own. The row's sums in parts, one subgroup each, took it to 9.2 T and the parts
  taken (`results/qwen-read.md`, "UD-IQ4_XS's experts by expert a thread a row").
- **Those experts a thread a row with the next unit's codes asked for ahead** (measured, the same): 0.619 us a pair of
  gate, up and down in pieces of 2,048 for 0.577, and 3.217 for 2.798 at 150; in four parts 0.350 for 0.344.
- **Two rows a thread, and more pairs a column, for the experts a thread a row in parts** (measured, the same, and on
  layer 20's picks of the routing trace with `KBENCH_TRACE`): two rows a thread `8x2x256/w4`, `12x2x256/w4` and
  `16x2x256/w4` 0.406, 0.363 and 0.419 us a pair in pieces of 2,048 for one row's 0.344 (16 pairs, 4 parts); 24 and 32
  pairs a column in 8 parts 0.358 and 0.392 for 16 pairs' 0.303 (the trace's picks).
- **A unit's weights decoded before its products, in those kernels** (measured, the trace's picks): its 8 vec4 of weights
  first, then the products, so that the levels' loads come back before the inputs': the gate 2.157 ms in pieces of 2,048
  for 1.613, 116 registers for 95.
- **The next unit's inputs read a word a line ahead, for the scalar cache** (measured, the same): each pair's next unit
  asked for a word of each of its lines while this unit is multiplied, the words kept in a sum the kernel tests at the
  end: 0.350 us a pair for 0.297 in pieces of 2,048, 0.462 for 0.431 at 150.
- **A pair's inputs read a vec4 at a time** (measured, the same): an input's place an exclusive or of its unit's first
  vec4's and its step, so that the compiler does not join two vec4 into one read of eight words: 0.308 us a pair for
  0.298 in pieces of 2,048. The compiler kept taking the pairs four at a time (`kbench isa xmany_...`: 106 scalar
  registers either way).
- **Down's inputs at the pairs' own rows, without their table** (measured, the same): down's input of a column's pair t
  read at the column's first pair's row and t further (its rows are the pairs), xrow left unread: 1.712 ms in pieces of
  2,048 for 1.645.
- **The pairs past a column's left out by branches in the loops** (measured, the same): a branch on the column's count
  around each group of 8 (or 4) pairs' reads and products: 0.366 (0.447) us a pair in pieces of 2,048 for 0.295, where
  the pairs computed again are 6 to 9% of the work there; at 150 positions 0.463 (0.521) for 0.428.
- **A second copy of the kernel for columns of few pairs** (measured, the same, `kquant_many` `/altN`): the kernel's
  whole work written again for columns of at most 8 pairs, a branch of the whole kernel on the column's count: 0.398 us a
  pair at 150 positions for 0.431, 0.331 for 0.334 at 512, 0.306 for 0.296 at 2,048. Not taken then; since 2026-12-22
  pieces of up to 1,023 positions take a copy for columns of up to three pairs, and longer ones the kernel without
  (`results/qwen-read.md`, "Short pieces in the experts' form, and long pieces in f32").
- **Gate and up in one kernel with the activation** (measured, the same, `kbench xmany ... fused:SHAPE`): a thread a row
  of gate and of up for the same pairs, their input read once for both, the activation written as many_act writes it
  (every activation its bits): 3.545 ms in pieces of 2,048 for gate, up and many_act's 3.605, 1.870 for 1.916 at
  1,024, in 4 parts and 16 pairs (8 parts do not fit the workgroup's memory). Not tried in the engine.
- **The experts a thread a row on UD-Q5_K_M's and UD-Q4_K_XL's short pieces** (measured, 2026-12-19, 0.1.19's command
  for pieces of S, each build in one rig job). kbench timed these kernels alone faster on these files' packings
  (UD-Q5_K_M 0.610 us a pair at 150 positions for 0.997), but the engine read slower with them: UD-Q5_K_M in pieces of
  150 768.09 and 765.49 tok/s for 845.61 and 845.96 with `KEYHOLE_KQ_MANY=0`, the experts by expert 1.0 ms a layer for
  0.8, in pieces of 300 919.27 for 977.69; UD-Q4_K_XL in pieces of 150 788.19 for 868.70. So they were taken where gate
  and up are IQ4_XS alone. Why the two disagree was found on 2026-12-22: a short piece's columns hold few pairs each, and
  computed 16; and in 8 parts the driver ran out of scalar registers on gate and up in Q4_K and Q5_K. With both mended
  every K-quant file takes them on AMD's cards (`results/qwen-read.md`, "Short pieces in the experts' form, and long
  pieces in f32").
- **The matrix units' experts in columns of 16 pairs** (measured, 2026-12-19, `KEYHOLE_MMA_MANY=128,16,4,1`, every output
  the CPU's in `kbench mma exact`): `kbench mma read` on UD-Q5_K_M 0.939 and 0.647 us a pair at 1,024 and 2,048 for 1.064
  and 0.744, but its 100,000-token read 1,436.08 tok/s for 1,415.10 and 1,430.56 (one run each): within the runs' spread.
  The engine keeps 128 rows by 32 pairs.
- **A long piece's attention in other forms** (measured, 2026-12-19, `kbench attn DIR 5 FORMS`; `results/qwen-read.md`,
  "A long piece's delta rule with every workgroup at once, and where the attention's time goes"). On a real read's last
  piece (1,696 positions from 98,304, layer 39, the rows `engine run` leaves with KEYHOLE_DUMP_ATTN=DIR), ATTEND_GROUP
  takes 7.15 to 7.33 ms; every form below gave every one of its 6,946,816 words. A thread's eight first keys side by
  side, each dimension's queries read once for them (`s8`): 39.7 ms; four, two (`s4`, `s2`): 33.9 and 28.6: the card's
  first cache no longer held the lines of a thread's keys from one dimension to the next. The keys read 2, 4 or 8 vec4s
  at a time with 1, 2 or 4 keys a thread (`c1x8`, `c2x4`, `c2x8`, `c4x2`, `c4x4`): 8.2 to 21.9; the scores alone (the
  values left out) 4.04 to 7.13 for 4.33. The queries by scalar loads where the threads read them from workgroup memory
  (`q1`, `q1x8`, `q2x4`): 10.5, 7.5, 11.5: the driver waits for every scalar load before the multiply-adds that take
  it. The keys laid out by blocks of four positions, a block's four keys' same dimensions side by side, so that a
  wave's load touches a quarter of the lines (`blk`, the dump's keys converted): 7.29 for 7.27, the scores alone with
  no query loads 4.26 for 4.07. The values asked for 1, 2, 4 or 16 at a time where it asks for 8 (`v1`, `v2`, `v4`,
  `v16`): 9.3, 11.2, 14.3, 7.8 (168 VGPRs for 217 with 1 to 4, which gave the card two workgroups a compute unit, and
  did not pay).
- **The indexer's long scores with their queries asked for in batches** (measured, 2026-12-19, `KBENCH_LONG=b4,b8,b16,b32
  kbench indexerlong 2048 3`). IDX_SCORES_LONG takes each head's queries by scalar loads, and the driver waits for them
  in batches of 1 to 12 (98 SGPRs). Written as 4 to 32 loads before the multiply-adds that take them, every word the
  same: the driver made the same code (1,084 lines, 134 VGPRs, 98 SGPRs) and the same times, 0.302 to 0.303, 2.750 to
  2.754, 5.00 to 5.05 and 5.94 to 6.20 ms a layer at 4,096, 65,536, 131,072 and 196,608 positions for 0.298, 2.757,
  4.955 and 6.038.
- **A long piece's attention's scores by a thread a key** (measured, 2026-12-20, `kbench attnscores DIR 5 each key1x256
  key2x256 key4x256 key8x256 key16x256 key32x256 key64x256`; `results/qwen-read.md`, "What a read waits for beside its
  kernels"). The long piece's kernel holds 217 registers a thread and 29.7 KB of workgroup memory, one workgroup a
  compute unit, and its scores take 4.33 ms of its 7.2 on the long read's last piece. A kernel of the scores alone,
  into a buffer of [position][head][2,051] (222.6 MB), a thread one key and its key head's eight query heads' sums, the
  queries at addresses the same in every thread (scalar loads, 44 registers a thread): 46 to 49 ms with a dimension
  asked for at a time, 18 to 20 with two, 13 to 14 with four, 7.2 to 7.4 with eight, 7.0 to 7.4 with sixteen, 7.1 with
  thirty-two, and 6.6 to 6.7 with all sixty-four, where 122,661 of the 55,655,936 words were no longer the kernel's;
  the short runs' kernel (a thread a score) 11.3. Asked for all at once before the sums that take them, the queries
  were more than the scalar registers hold and the driver kept them in the lanes of a vector register (135 writes and
  135 reads of a lane for 256 multiply-adds); asked for where they are used, the code was as wanted (four waits for
  64 loads) and no faster. A position's two key heads read 4 MB of keys, 7 GB a layer of the piece: what holds the
  scores is how many of those bytes the card's caches still have, and more workgroups at once leave them fewer.
- **A piece's layer's mark in the next layer's submission** (measured, 2026-12-20; the same section). A read of 16,384
  tokens makes 1,941 submissions, six a piece's layer (`KEYHOLE_SUBMITS=1`); one of them is the word the queue writes
  after a layer's experts, which the copy engine's moves wait for. Written at the start of the next layer's
  submission (and in one of its own before any move that waits for it): 1,629 submissions, and the pairs after the
  first took 52.03 and 52.07 ms a layer for 52.10 and 52.17. A submission's boundary costs under 0.05 ms here; the
  0.1 to 0.15 ms between two parts of `KEYHOLE_TIMELINE`'s lines are its own clocks' submissions.
- **The short runs' fused kernel for a long piece's mixers** (measured, 2026-12-20; the same section). A step and a
  run of up to eight positions make a mixer's low-rank step, its up product and its output in one kernel; a long piece
  makes them in three, the product on the matrix units. With the fused kernel of the runs of eight given to the long
  pieces too (and the three left out), a read of 16,384 tokens went at 1,618.46, 1,624.43 and 1,549.49 tok/s for 1,800.66:
  the up products took 147.30 us a position for 26.25, though the output's kernel (13.2 us) no longer ran. That shape
  keeps a workgroup's positions' inputs in its memory and is made for a few positions. What did pay is the up product
  alone off the units, on the batch's kernel (`KEYHOLE_MMA_UP=0`: 21.0 us a position for 26.3), which a switch kept
  off, as it gives a long piece a step's bits there; since 2026-12-22 it is off the units on RDNA3's cards in a kernel of
  its own, with the output in it (17.7).
- **The experts that stay where the keys' room grows, moved by one copy** (measured, 2026-12-20; the same section).
  `KEYHOLE_TIMES` says a pair of 4,096 positions' room (some 100 experts leaving VRAM, 99 moving to the slots they
  free) takes 17 to 18.5 ms "with the GPU's part". The moves are two of wgpu's copies each, through a second buffer;
  as one raw copy command within the buffer for all of them, that line said 19.3, 17.4 and 16.7 ms for 19.2, 18.5 and
  16.3. The line waits for all the queue was given before, a pair's last experts among it, and that wait is its time:
  the first pair's 40 moves, with nothing before them, took 1.4 ms and 1.5. Nothing is waited for without
  `KEYHOLE_TIMES`.
- **The large Q5_K product's limbs made once, again** (measured, 2026-12-20, `KBENCH_PLACED="own;128,32,2,2/1+m" kbench
  mma placed $MUX 5`). On 2026-12-19, before the kernel took Σx by halves and its shape of 128 by 32, the limbs made
  by a kernel of their own took the product from 7.150 ms a layer at 2,048 positions to 6.414; on release 0.1.21's
  kernel 6.629 to 6.490, 0.4% of a read for 19 MB of VRAM and a pass more.
- **A mixer's up product and output in one kernel, in the shapes that lost** (measured, 2026-12-20, `kbench uplong $MUX
  5`; [results/qwen-read.md](../results/qwen-read.md#a-mixers-up-product-and-its-output-in-one-kernel-on-the-matrix-units-and-off-them-2026-12-20)).
  The kernel that is kept takes two of an element's four rows a thread and 16 positions (0.480 ms a piece of 2,048
  positions for the product's kernel and `combine`'s 0.803). With all four rows to a thread it needs no workgroup
  memory, but a decoded weight then serves 8 positions or 4 for 16: 0.824 and 0.881 ms at 8 positions (230 registers a
  thread), 1.253 and 1.338 at 4, 0.881 at 16 (256 registers). With one row a thread and 16 or 32 positions: 0.508 to
  0.586. For a piece of 46 positions the kept shape took 0.031 ms for the two kernels' 0.027, so pieces shorter than
  128 positions keep the two kernels.
- **A batch's bf16 products in the read's shapes** (measured, 2026-12-20, `kbench bfrows $MUX 5`, a piece of 2,048
  positions, every shape the words of the kernel as built). The routers (257 rows of 2,048 weights, a layer each) and
  the indexer's projections (640 rows) keep the batch's kernel of 4 rows and 8 positions a workgroup, 64 threads a
  row. `kquant_reads::product_bf16` writes the same sums in Q8_0's shapes. A thread a row, which made the K-quants'
  rows of 256 weights seven times as fast, is slower here: 0.458 to 0.656 ms for the router's 0.197 with 16 positions
  a thread, 0.487 and 0.547 with 32 sums a thread (one row and 32 positions, two and 16; 237 registers), 0.909 with
  two rows and 8 positions, 1.358 with four and 4, and the indexer's 0.966 to 4.601 for 0.407. Why a thread a row
  loses on rows of 2,048 weights was not looked into. With several threads a row: `16x4x8g128` 0.176 ms for the
  router and 0.335 for the indexer's, `8x4x8` 0.183 and 0.369, `4x2x8g128` 0.206 and 0.643. The best is 0.4 us a
  position of a read for the routers and as much for the indexer's: not taken.
- **The delta rule's walk in other forms** (measured, 2026-12-19, `kbench walk 2048 7 FORMS`, a piece of 2,048, ms a
  layer; kept: rows two vec4s at a time, keys four, 0.77 to 0.79). Rows and keys asked for R vec4s and K keys at a time
  (`rRkK`): r1k4 0.81, r2k2 0.91, r8k4 0.96, r2k8 0.97, r1k8 1.00, r2k16 1.03, r4k4 1.01 to 1.02, r8k2 1.22, r4k2
  1.27, r4k1 1.78. A chunk's rows computed by a quarter of the workgroup, two positions a thread, so that each element
  of the state read out of workgroup memory serves both: 1.25 and 1.33 (rows of 2 and 4 vec4s) where the walk as it was
  took 1.04. The next chunk's 480 lines asked for at the start of each chunk, their values used only under a condition
  no run meets: 1.12 to 1.20 where it took 1.03. All with every word the same.
- **Three int8 limbs of an input for four, on AMD's matrix units** (measured, 2026-12-22, a build not kept). A long
  piece's product cuts a block's inputs into limbs of 8 bits, four for 32-bit integers; with three, for 24 bits, UD-IQ4_XS's
  attn_qkv_gate (12,288 rows of 2,048 weights in Q5_K) ran at 9.2 T multiply-adds a second in a piece of 2,048 for 7.7,
  its outputs' mean error beside f64's sums 1.6 to 2.5 times the four limbs'. The shader in f32 makes 10.0 T there with a
  smaller error than four limbs (`results/qwen-read.md`, "Short pieces in the experts' form, and long pieces in f32").
- **Q8_0's longest rows in f32 off the units** (measured, 2026-12-22, `kbench mma forms MODEL 5`, the best of eleven forms, two
  kinds of them in a build not kept, T a second in pieces of 1,024 and 2,048): rows of 4,096 weights 7.2 to 7.6 for the units' 8.3 to 8.5; rows of 8,192 (the
  mixers' down products, 260 rows) 5.4 to 5.7 for 5.4 to 6.3, faster than the units in pieces of 512 alone (5.5 for 4.4).
  The units keep both.
- **A short piece's Q8_0 products a thread a row** (measured, 2026-12-22, a build not kept). In the K-quants' form with
  a step's order of sums (64 of four weights each, the scale after them), the bits right: 8,192 rows of 2,048 weights took
  0.192, 0.282, 0.614 and 1.161 ms in pieces of 38, 75, 150 and 300 for 0.114, 0.216, 0.403 and 0.810 in the read's shape
  (`q8@2048=16x4x8g128`).
- **A run of 1 to 8 positions in that form** (measured, 2026-12-22, a build not kept): the Q5_K product above in its best
  shape for each length took 52, 70, 71 and 68 us at 1, 2, 4 and 8 positions for 27, 44, 46 and 67 in the written token's.
- **The experts by expert in ten more shapes** (measured, 2026-12-22, `kbench xmany`, the trace's picks, UD-IQ4_XS, us a
  pair of gate, up, the activation and down in pieces of 2,048, 0.300 in 16x1x512/w8): 16x1x256/w2 0.349, 16x1x512/w4
  0.357, 16x1x256/w1 0.360, 16x1x1024/w8 0.378, 8x2x512/w8 0.385, the others slower. An expert's tiles of rows first, all
  of its columns one after another in each, as a short piece's fixed products go: the gate 1.823 ms for 1.582.
- **Two or four vec4 of a pair's input read at once in those kernels** (measured, 2026-12-22, `/r2` and `/r4`, a build not
  kept): gate and up in four parts 1.626 ms for 1.850 in Q4_K and 1.740 for 1.984 in Q5_K (pieces of 2,048), but eight
  parts with a unit's number kept in the loop over the sums are as fast there and faster in short pieces; every other
  packing was slower by it (down in Q6_K 2.070 and 3.328 for 1.824, the gate in IQ4_XS 2.077 and 1.980 for 1.611).
- **A unit's number kept in that loop for the packings that do not need it** (measured, 2026-12-22, a build not kept): 1 to
  6% slower on the gate in IQ4_XS, Q6_K, Q2_0, IQ1_M, IQ2_XXS and IQ3_XXS and down in eight packings.
- **Gate and up in one kernel for a short piece** (measured, 2026-12-22): 0.640 us a pair for 0.480 in pieces of 75.
- **The delta rule's sums handed from group to group inside a subgroup**, not through workgroup memory (measured,
  2026-12-22, a build not kept): 169 to 184 us a layer in a piece of 75 for 131.
- **By expert from fewer positions** (measured, 2026-12-22, `KEYHOLE_BY_EXPERT_FROM=16`, the 1,200 tokens of the wiki text on
  UD-IQ4_XS): in pieces of 24, each alone, 558.87 tok/s for 600.41 by position; in halves of 16 564.74 for 569.22; in
  halves of 20 611.31 for 605.87. The default is 32 for a piece alone and 24 for one of a pair's two.
- **The balance's price of the GPU's layer lowered with its kernels** (measured, 2026-12-22, `KEYHOLE_BALANCE_UP`, 40,960
  tokens at a context of 262,144 on UD-IQ4_XS): at 0.0070, 0.0060 and 0.0050 ms a position a pair's layer took 46.8 to
  47.5, 47.0 to 47.9 and 47.3 to 48.4 ms for 46.6 to 47.3 at 0.0088, though a layer up to its picks now takes 0.0076.
- **A piece's n-gram rows through completion ports, past the file's cache filter** (measured, 2026-12-22, a build not
  kept): `kbench pages` alone 310 to 320 thousand reads a second for the 64 reader threads' 111 to 257, but in the
  engine, the two ways alternating in one run, 210 thousand for 203.
- **A turned product's units asked for ahead, or several rows a thread** (measured, 2026-12-22, `kbench writes`,
  UD-IQ4_XS's largest fixed product in a short run, whose matrix lies turned in VRAM since:
  [results/qwen4-35b.md](../results/qwen4-35b.md), "The kernels up to the picks"). 2, 4 or 8 units of a row asked for
  before the first is used took 274 us a layer for 44.6: a workgroup of 1,024 threads leaves a thread 96 registers,
  and the driver put 544 bytes a thread aside. Two and four rows a thread were slower too, and so was the form in the
  file's order in 8 parts of a row or fewer.
- **UD-IQ4_XS's VRAM experts with their rows turned, as the linear layers' input matrix is** (priced, 2026-12-22,
  `kbench kqturned $MUX $C4/warm-wiki-1200.bin 16 9` and `kbench xmany` with `/t` behind a shape, every output
  today's). The turn took the linear layers' Q5_K matrix from 44.5 to 38.5 us a layer at four positions
  ([results/qwen4-35b.md](../results/qwen4-35b.md), "The kernels up to the picks"), so the experts' matrices were laid
  out the same way. A written pass's experts, us a layer: 32.3 for 31.2 at one position, 48.7 for 44.6 at two, 69.2
  for 72.3 at four and 102.9 for 125.8 at eight; a read's experts by expert 0.347 us a pair for 0.334 at 300 positions
  and 0.294 for 0.294 at 1,354. Today's kernels are within 1.2 to 1.5 times what the experts' bytes take, since IQ4_XS
  keeps a row's codes in one stretch of 1 KB. In most layers the CPU's sums come after the GPU's experts, so 0.03 to
  0.08 ms of a pass of four and some 0.4 to 0.6 of one of eight would stay: 0.2 to 0.4% of the writing, for every
  place that packs an expert written anew and a packing on the CPU that takes twice as long (235 to 261 us an expert
  for 120 to 130).
- **Other parts of the next weights read beside a mixer's down product** (measured, 2026-12-22, UD-IQ4_XS on an RX
  7900 GRE, 800 drawn tokens in one rig job, ms up to the picks in a pass of four positions). Kept: 2 MiB of the token
  mixer's input matrix beside the mixer's up product before it, 5.75 for 5.84 with none (1 and 4 MiB there 5.82 and
  5.81, 3 MiB 5.75). Beside the down product before that one, 5.86; 2 MiB beside each, 5.80; 1 and 3, 5.78; the up
  matrix beside the down product, 5.89; the second up matrix beside the second down product, 5.87; the shared expert's
  gate and up there, 6.00.
- **The mixers' down products with 2 or 4 rows a workgroup in a short run** (measured, 2026-12-22, `kbench writes`):
  7.5 us for 7.6 at four positions and 9.9 for 9.5 at eight. The attention's values asked for 32 at a time and not 16,
  beside its loads at the start: no faster.

## A step's commands and a prompt's trades

Measured on Ornith-1.5-35B-A3B's code prompt, after a step became one submission made during the step
before (`results/archive/ornith.md`, "One submission a step"), whose first step after a prompt still goes a
layer at a time and comes 18 to 22 ms after it where it came after 12 to 14:

- **Encoders filled with a step's commands at the load** (measured). Eight, dropped unsubmitted: each
  took 12.4 to 14.6 ms to fill, and the first step after the prompt still spent 10.1 to 10.5 ms making
  the next one's commands, where a later step spends 1.4 to 2.0. Run once on the GPU before they were
  dropped (every event set first, the state zeroed after): 10.9 ms. The driver records slowly until a
  large submission has run, whatever wgpu's encoders hold. Not kept.
- **The next step's commands made all at once after the first step's layers** (measured): 11.9 ms,
  as between them. **The first step's own commands made at once and sent as one submission**: 13.3 ms
  for its own, after which the next step's took 2.4; the token no sooner. Not kept.
- **The prompt's last piece making the next step's commands** while it waits for its readbacks
  (measured): the first token 18 ms after the prompt, as without it. Not kept.
- **The scratch for the 35B's pieces** (measured, the code prompt by expert): RAM's experts that 2 to
  32 of a piece's positions picked, computed on the GPU through the scratch as Flash-Next's long pieces
  do. 429.43 tok/s at 32, 422.79 at 16, 413.04 at 8, 394.18 at 4, 384.69 at 2, where none gave 429.06:
  each round's copy from RAM waits in the queue behind the VRAM experts, and the packing takes the main
  thread. The 35B has no scratch, and its pieces keep a step's bits (`results/archive/ornith.md`, "Reading a
  prompt").
- **The delta rule with its state in registers** (measured, priced): each thread's column of a value
  head's state held across a piece's positions instead of read from VRAM twice a position. The layers
  up to their picks 34.5 ms a layer of a piece of 1,354 for 37.6, the prompt 519.72 tok/s for 485.81 to
  490.20; but no form of its three sums gives the kernel's bits (24 tried, `kbench rewrites delta`),
  so every hash of both models would move. Not taken. (Taken for runs of more than one position in
  the fourteenth pass: the driver never forms the source's δ, and the row written as its machine
  code has it gives every bit; `results/qwen-kernels.md`.)
- **A prompt's piece that trades nothing with VRAM** (`--trades 100000`, measured): the prompt read at
  285 tok/s for 395 (the CPU's experts 66.6 ms a layer for 35.2, the trades' own 7 ms a layer saved),
  and the reply after it at 84 for 121, VRAM holding 41.6% of its first token's picks for 96.2%. The
  trades stay.

## Small things in the server

- **Qwen's own sentence before the end of thinking at the cap**, instead of the bare end tag: no
  difference in what the model did in three pairs, and 22 more tokens. The close is bare.
  (`results/client.md`, "A cap on how long a reply thinks".)
- **Temperature 0.6 for code**, the setting Qwen3.6's card gives for precise coding: it changed no
  call and no task; the server samples at the model file's 1.0. (`results/client.md`, "A tool that
  writes a file"; `docs/prior-art.md`, "Sampling for code".)
- **A history written by a script, to show the model copying the server's note into a new call**
  (measured, on the build before the note left the call, `lab/shed_copy.py`). In a real session the
  model wrote the note a shed step showed in place of a long argument as the whole command of 5 of 23
  calls; that session's own request, replayed, did so in 3 of 17 replies. Three histories of the same
  shape written by the script, a page of this repository's app written into a folder with a patch
  script in a heredoc among the short steps, did not: the model checked the modules' syntax or read a
  file (0 of 5 replies), fixed a slip with Edit (0 of 12), and after a write cut by the limit and
  finished as that session's was (0 of 6). What in the real history drew the copy was not found; its
  record measures on the real request. (`results/client.md`, "The server's note in a new call".)
- **A parked conversation copied on the CPU pool's threads, on Windows** (measured, 2026-12-17). Under Linux it parks
  a conversation in 0.13 s for 0.41 on a contributor's PC, and it is on there. On the reference PC the 17 switches of two
  interleaved conversations' requests took 3.14 and 3.13 s for 4.66 and 4.71, and the reads right after them were 5 to 6%
  slower, which took the gain back: 44.85 and 46.53 s in all for 44.85 and 46.91. With one thread copying, the reads were
  as fast as before. The reason was not found. (`results/park.md`, "Copied on the CPU pool's threads, off Windows
  alone".)

## The machine

- **Heat as why the CPU's experts slow in a sitting** (measured): 33 minutes of `kbench drift`,
  every expert of 4 GB read and computed again and again on 16 threads, 15 of those minutes with
  the GPU busy beside it, read 66.3 to 66.8 GB/s (41.3 to 41.6 us an expert) at its start and at
  its end, the processors' clock steady. The guess that DDR5 refreshes twice as often above 85 °C
  did not show; the temperatures were not read (HWiNFO64 needs an administrator). What did slow
  the CPU's experts by 7 to 8%: the drive reading into RAM beside them (5.3 to 6 GB/s took 4.8 of
  the CPU's 67), which the never-waiting mode does through a whole reply. (`results/qwen-kernels.md`,
  "Whether the rate drifts in a sitting".)
- **The fabric clock at 2,133 MHz** (measured): the RAM read 61 to 63 GB/s as at 2,000, and the
  engine's CPU took 45.2 us an expert against 45.7. (`results/qwen-kernels.md`, "The RAM's rate".)
- **The engine's work on the card's compute-only queue** (measured, 2026-12-22, a switch that was built and taken
  out). The engine computes on the queue family that draws too, the one Windows' desktop and the app's window use. An
  RX 7900 GRE has a second one that only computes. 1,200 most likely tokens as the app starts UD-IQ4_XS, one rig job:
  241.08 and 230.09 tok/s on the first, 227.46 and 216.09 on the second, 219.80 there with the driver's high priority
  (`VK_KHR_global_priority`). Beside two windows of 3440 x 1440 drawn 132 times a second: 214.85 on the first, 215.59
  on the second with the engine's process at a higher class for the CPU and the GPU too. So nothing is gained while
  the desktop draws, and 6% lost while it does not. Why the compute-only queue is slower was not looked into.
  llama.cpp's reports go both ways: on Linux its writing was faster on the queue that draws, and one user on Windows
  lost some 40% there ([its issue 20597](https://github.com/ggml-org/llama.cpp/issues/20597)).
- **The engine's process at a higher class for the GPU or the CPU** (measured, 2026-12-22, beside the same two
  windows, one run each). Its GPU work at the class HIGH (`D3DKMTSetProcessSchedulingPriorityClass`, which Windows
  gives without administrator's rights) 207.15 tok/s, its threads above normal 217.86, for 214.85 as it is. Equal runs
  of that job spread by 5%, so neither says anything, and neither is set.

## The CPU's kernels

- **A decode by shifts for the AVX2 path** (measured, 2026-12-05, on the reference PC with
  `KEYHOLE_SIMD=avx2`): one byte shuffle placing every weight's code where shifts of 32-bit lanes
  take out each vector of 8, then one lookup of all 32 levels, for the kernel's two lookups, two
  moves and four widenings. The same bits, and slower: 2.124 ns a block in the cache for 1.680, 49.1
  us an expert from RAM on 8 threads for 42.7. Taken out. (`results/avx2.md`, "Tried and dropped".)
- **A K-quant expert's call of one on the CPU: rows one at a time, or down in as many tasks as gate
  and up** (measured, 2026-12-06, with `kbench kq` on UD-Q4_K_M's file: calls of 1 to 10 experts of
  one input in 3 GB of locked RAM, the caller spinning 250 us between two, the median of 150 calls a
  size, three fits). A call of one expert takes 52 to 58 us on the file's Q4_K and Q5_K experts
  (1.84 and 1.90 MB) where the IQ4_NL-experts file's (1.77 MB) takes 36 to 45 through the engine's
  own call (`kbench experts`): 4 to 7% more bytes, 30 to 40% more time, as in the engine (a written
  layer whose one expert the CPU computes: 67 us for 54). Neither of two causes tried: one row at a
  time (`KEYHOLE_KQ_ROWS=1`) gave the same, 45 to 57 us for 45 to 59; down in 16 tasks of 128 rows,
  as the IQ4_NL call splits it, for 20 of 104 gave 42 to 60 us for 45 to 57 (two runs of each). The
  cause was not found. (`results/quants.md`, "The CPU's call of one K-quant expert".)
- **The CPU's product of an IQ4_NL expert in tiles with all of its vectors in one decode**
  (measured, 2026-12-06). The product over the columns in tiles (`tiled_avx512`,
  `results/qwen-read.md`, "The CPU's product of an expert over its columns in tiles") with every
  vector of a call sharing a block's decoding, up to 16: on 32 rows of layer 0's gate of the
  4-bit-experts file, in the core's cache (`kbench qtiles`), ns a block and vector, the kernel as
  built against the best of six groups and tiles (4 to 16 rows, 8 to 24 KB): 8 vectors 1.025 to
  0.947, 11 vectors 0.989 to 1.542, 16 vectors 0.993 to 2.913. With more than 8 vectors a decode the
  accumulators no longer stay in registers. What is built takes 4 vectors a decode in tiles (0.677
  at 8 vectors, 0.670 at 16), and keeps the kernel as built for 2 or 3 vectors (tiled 0.897 and
  0.901 for 0.857 and 0.831) and for the down's rows of 512 columns (within 2% from 8 vectors, the
  tiles slower at 3 and 4: 0.888 and 0.922 for 0.835 and 0.784).
- **A K-quant call's tasks in other sizes** (measured, 2026-12-08, `kbench kq $MU4 1.5 250 1` on UD-Q4_K_M,
  one input, a switch of a build that was not kept). A call of one expert's gate and up go in tasks of 32 rows
  and its down in tasks of as many bytes, 16 and 20 tasks on the pool's 12 threads, so a call's second round of
  gate and up has 4 threads at work. Tasks of 16 rows, of 8, and each expert's gate, up and down in as many
  tasks as make the call's a multiple of 12 (12 for a call of one, 6 an expert for two, ...): a call of one 39
  to 60 us by group with 16 rows, 43 to 62 with 8, 41 to 66 at a multiple of 12, for 44 to 62 at 32, within
  the spread of the runs; a call of four slower with each (16 rows 128 to 179 us, 8 rows 146 to 194, a multiple
  of 12 141 to 173, for 121 to 164). Tasks of 32 rows kept. (`results/quants.md`, "The CPU's call of one K-quant
  expert, again".) Overturned in part on 2026-12-13: with the wake-ups shared by the caller and the lookers, so that
  the other threads are there in time for it, a task a thread (12 tasks of an expert's matrix on this PC) shortens a
  call of one expert and is kept ([results/qwen4-35b.md](../results/qwen4-35b.md#a-call-of-the-cpus-experts-its-wake-ups-shared-a-task-a-thread-nothing-allocated-2026-12-13)).
- **A K-quant call's tasks of 16 or 64 rows with the wake-ups shared** (measured, 2026-12-13, `kbench calls $MU5 4 120`
  on UD-Q5_K_M, a build with switches that was not kept, one job). With the caller and the lookers sharing the
  wake-ups, gate and up in tasks of 16 rows (32 an expert) or of 64 (8 an expert), down in as many bytes: a call of one
  expert of one input 63.5 and 69.7 us for 67.5 at 32 rows, of four 170.8 and 158.2 for 160.3, within the spread of
  some 4 us. 16 rows took a call of one expert of 2 and 4 inputs to 65.1 and 91.9 us for 76.0 and 106.7, which a task
  a thread (44 rows) gave too, 67.2 and 92.9, without the loss at four experts; a task a thread was kept.
- **K-quant codes widened within each 128-bit lane** (measured, 2026-12-08, `kbench kqtiles`, the two builds
  in turn, twice). Each `_mm512_cvtepu8_epi32` of Q4_K's, Q5_K's and IQ4_XS's codes (a shuffle across the
  vector's lanes) replaced by the 16 bytes loaded into each 128-bit lane and a byte shuffle within it: the same
  values, slower with one input (ns a block, each of a core's two threads): IQ4_XS's gate 21.5 and 25.7 for 19.2
  and 20.1, Q4_K's gate 29.3 and 30.3 for 28.2, Q4_K's down 30.0 and 32.3 for 29.3, Q5_K's gate and down 51.0 to
  51.3 for 33.0 to 33.6. Taken out. (`results/quants.md`, "The CPU's K-quant experts over their columns in
  tiles".)
- **K-quant tiles on the down's rows, and at four vectors** (measured, 2026-12-08, `kbench kqtiles`, in a core's
  cache, each of both threads, ns a block and vector). The down's rows are 512 columns, 16 KB of 8 vectors,
  which the first-level cache holds without tiles: at 32 vectors Q4_K's down 10.12 in tiles for 8.65 without,
  Q6_K's 11.10 for 9.63 (Q5_K's 11.66 for 13.01). With four vectors Q5_K's gate 13.20 for 12.44. The down and
  four vectors or fewer keep the kernel as it was; the gate and up of five or more go in tiles.
  (`results/quants.md`, "The CPU's K-quant experts over their columns in tiles".)

## A pass's first draft step

- **The drafting head reading the latest positions alone** (measured, 2026-12-16, UD-IQ4_XS as the app starts it with
  the head's list of 32,768 tokens and those the context holds; built behind a switch, `KEYHOLE_HEAD_NEAR`, and taken
  out). A draft needs no exactness, since the model checks it, and a sixth of a draft step deep in a context is the
  head's indexer: of a step's 0.37 ms at 100,000 positions, its q and k 0.013, its scores 0.027 to 0.032 and its
  choice 0.014 (`KEYHOLE_HEAD_PROFILE=1`). With the last 512 blocks in place of the indexer's choice (2,048 positions
  and the tail, no kernel of the indexer run), a session of Claude Code written again from its 60,000th token on
  (`results/qwen4-35b.md`, "The drafting head's list with the tokens the context holds") took 11,288 passes for
  10,240 and was written at 171.94 and 171.67 tok/s for 181.05 between them in one sitting: a pass of four's drafting
  1.44 ms for 1.66, and 1,532 passes of eight positions for 1,829, of which 845 kept every draft for 1,076. The head's
  long runs of kept drafts come from what it reads far back; and its keys and values of the whole context (537 MB at
  262,144 positions in 16 bits) are so not to be had for the experts.
- **A chain of fewer draft steps after a short run** (measured, 2026-12-15, UD-IQ4_XS as the app starts it, the code
  reply written again as kept, `lab/headlist.py kept`; built behind a switch, `KEYHOLE_CHAIN_SHORT=N`, and taken out).
  A pass's chain of draft steps is sent as far as the floors let the pass draft, seven steps on these files, and the
  steps the pass does not draft with still go through the GPU's queue before its checking run, each of their
  kernels dispatched on no workgroups. By `KEYHOLE_TIMES` (the time to a run's first submission, plus its layers'
  time on the CPU's clock less their time on the GPU's), the GPU began a run's first layer some 0.30 ms after the
  run began where the pass had made three drafts (287 to 289 passes), 0.13 ms where it had made all seven (137), and
  0.10 ms after three drafts with `--draft 4`, whose chains are of four steps. With a chain of at most four steps
  after a run of at most four positions (a pass that drafts past its chain runs those steps itself, the same drafts):
  0.20 ms and 0.07, and the reply at 246.66 tok/s for 246.27 and 245.65, a pass of eight's drafting 2.79 ms for 2.66.
  Nothing beyond the runs' spread: what the short passes gain, the deep ones that follow a short one pay. At most
  three steps, with a made run's first three layers in a submission of their own: 245.77. Not checked: the steps
  skipped whole (Vulkan's conditional rendering, which wgpu's passes do not take); a drawn reply, whose chains are
  of three steps at most.
- **The moves' copies and the head's catch-up as what delays a pass's first draft step** (measured):
  Qwen4-35B-A3B's 4-bit word with its head, an event the GPU sets as the step begins. As main, the
  first step began 0.143 ms after its submission after a pass of one position, 0.209 after a checking
  run, a later step 0.012. With the catch-up behind the output and a pass of one position's moves on the
  copy engine, 0.163 and 0.157: the catch-up was 0.05 ms of it, the moves' copies none. The rest is the
  GPU beginning late after the idle of the CPU's picks. (`results/qwen-kernels.md`, "The twelfth pass".)
- **The first draft step on a guess behind the output, as the 3.6% it was priced at** (measured): built
  and kept (`KEYHOLE_GUESS`), the guess holding at 360 of 361 passes with the most likely token on
  `chat.bin`. The first step's wait went from about 0.5 to 0.01 ms a pass and drafting 0.23 to 0.51 ms
  shorter, but a pass of `chat.bin` only 0.0 to 0.3 ms: the moves' packing, which ran in the first
  step's shadow, is waited for (0.02 to 0.05 ms a pass to 0.13 to 0.17), and the checking runs of two and
  three positions left the GPU waiting 0.1 to 0.4 ms longer for the CPU's sums, not explained. On
  `chat.bin` 116.02 tok/s against 115.59 and 114.25 in one job, on the code prompt 136.69 and 134.62
  against 135.02 and 130.83: 1 to 2%. (`results/qwen-kernels.md`, "The thirteenth pass".)
- **The head's draft step: its ten largest merged in workgroup memory, its attention in 16 parts a head**
  (measured, 2026-12-07, kept on a branch). The ten largest by lists merged two by two (8 barriers for about 100):
  0.0131 + 0.0057 ms for 0.0253 + 0.0184; the step's attention in 16 parts a head and a join: 0.0133 + 0.0023 ms
  for 0.0330 (the head's sums in another order, which can change a draft, never the text). A whole step 0.441,
  0.419, 0.446 ms for 0.481, 0.459, 0.487 (`KEYHOLE_HEAD_PROFILE=1`, the word's load), the first step's wait 0.19
  to 0.20 ms a pass for 0.23; but the written speed did not follow, in three jobs the other way: 110.17 against
  111.09 and 109.90 against 111.07 at the word's load, 91.33 against 91.80 at a full context's, while the CPU's
  experts moved by some 0.1 ms a pass between runs of one build. Not merged. Also measured there: the drawn
  guess from a top 20 found on the GPU behind the output, the guess drawn 1.315 and 1.386 ms after the CPU's last
  sum for 1.257 (the lists' merges and the wait behind the logits' copy); the scores with the keys loaded ahead,
  0.0217 ms for 0.0215; 32 parts, 0.0137 + 0.0035. What is left in a step: some 16 small kernels of 5 to 7 us each
  where their data take 1 to 2, and the output's product over the list (0.151 ms).

## A long context's old keys and values in RAM

- **Keeping every position's keys and values in RAM and a cache of the indexer's chosen blocks in VRAM**
  (`KEYHOLE_KVRAM`, as first built, 2026-12-05). The sparse attention reads at most
  2,048 positions a layer a token, and the choices repeat: of a written token's 512 blocks a layer at
  100,000 positions, 91.5% were chosen by one of the 64 tokens before. So a cache of 8,192 blocks beside
  the last 8,192 positions misses about 11 blocks a layer a token, fetched over the card's link by the
  GPU (25 to 28 GB/s), and no expert leaves VRAM for the keys past 41,984 positions. Exact: the
  attention reads the same numbers. Qwen4-35B-A3B's 4-bit-experts file with its head, a context of
  262,144 with 16-bit keys, 400 tokens written after the prompt, one run each:

  | positions | keys | experts in VRAM at the end | written | VRAM's share of picks | ms a pass | the prompt read |
  |---|---|---|---|---|---|---|
  | 96,000 | in VRAM | 3,944 | 167.49 tok/s | 82.5% | 20.7 | |
  | 96,000 | in RAM | 4,564 | 178.27 tok/s (other text) | 86.1% | 21.4 | 1.5 to 2.7% slower |
  | 230,000 | in VRAM | about 2,365 | 100.85 tok/s, 1.56 a pass | 78.8% | 15.5 | 620.27 tok/s |
  | 230,000 | in RAM | about 4,565 | 104.12 tok/s, 1.53 a pass | 91.9% | 14.7 | 600.16 tok/s |

  At 230,000 positions a pass is 5% shorter: the GPU waits for the CPU's experts 0.69 ms a token for
  1.58, against 0.22 ms more of its own layers (the choice of each block's slot and the fetch) and 0.25
  of the CPU's encoding of two more dispatches a layer. At 96,000 the cost is there and the experts kept
  are seldom read: without the head 86.96 and 86.68 tok/s against 90.67. A real session at 262,144
  spent about half of its writing under 100,000 positions, a fifth past 200,000: on balance no gain.
  What it would need: the fetch and the slots' choice skipped while every block is in VRAM, so that it
  costs nothing until the context passes its cache, and contexts past 262,144, where keys in VRAM no longer
  fit (`results/qwen4-35b.md`, "What a long context costs a token"). Built again since with the first
  (2026-12-10; `results/kv-ram.md`, "Ported"), and with a pool of only the blocks the cache does not hold, so
  that the experts keep their RAM, a cache of 20,480 blocks and its slots from a queue: at 230,000 positions a
  reply's passes some 10% shorter for the same prompt speed, at 128,000 even, at 96,000 some 2% slower. In the
  engine behind `KEYHOLE_KVRAM=1`, which Qwen4-35B-A3B's exact modes set past a context of 131,072.
  Commands: the 230,000-token prompt is the 120,000 tokens of this repository's text of
  `results/qwen4-35b.md` ("16-bit keys and values at 120,000 positions") and 110,000 more of its
  records and code; `KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0
  KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 [KEYHOLE_KVRAM=1] $E run MQ4E WARM PROMPT --tokens 400 --ctx
  262144 --ram-gb 16 --batch 1024 --head HEAD`. The written tokens part after a few (with the switch
  the experts sit in other slots, and a long piece adds its VRAM experts in slot order), so tok/s
  compares two texts; ms a pass and the parts compare the work.
- **The cache's blocks found in fewer steps** (measured, 2026-12-10, not merged): the kernels that find a layer's
  blocks in the cache and gather those it lacks, rewritten to resolve in fewer steps with the same slots given (the
  8-bit file at a budget of 8 with 4 slots printed main's `ab9d8fa397960c8b`). The 4-bit-experts file with
  `KEYHOLE_KVRAM=1` on this repository's long text: 512 tokens at 96,000 positions 157.35 tok/s for main's 156.28,
  on the same 261 passes (+0.7%); 400 tokens at 128,000, 182.30 for 183.21 on 146 passes each. Inside one run's
  spread, so not kept. (Main with the cache off at 96,000: 161.00 in 252 passes.) A later form was built and not run.
- **The indexer's scores in chunks of a piece** (measured, 2026-12-10, not merged): the long scores of a prompt's
  piece of 1,024 kept 64 positions at a time (some 17 MB) for the 268 MB of a whole piece, so that VRAM holds more
  experts. The 4-bit-experts file, a 128,000-token prompt, `KEYHOLE_KVRAM=1`, following main's own kept reply
  (`--follow`): 133 to 143 experts more in VRAM at the load, the prompt read no faster (1,200.36 and 1,221.97
  tok/s; main's runs in the same jobs 1,218.89 to 1,256.52), and the reply no faster: 184.54 and 192.91 tok/s for
  main's 188.16 and 195.75 following the same text, on 167 and 181 passes for 165 and 181. It also did not give main's bits: main following its own text gave the same
  token at every position and a KL of 0, the chunks 97.5 to 98.5% and a KL of 1.8e-3 to 5.8e-3, also with the
  experts pinned to main's 5,299 (where it wrote 124.98 for 119.99). Whether the experts' places or the chunks moved
  the sums was not settled; with no speed to win, it was left there. Command: `KEYHOLE_KV16=1 KEYHOLE_TIMES=1
  KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 KEYHOLE_DEEP=0.9
  KEYHOLE_SURE=0.5 KEYHOLE_FEW=1 KEYHOLE_KVRAM=1 KEYHOLE_WARM=share $E run $MQ4E $C4/warm-wiki-1200.bin PROMPT
  --tokens 600 --ctx 262144 --ram-gb 16 --batch 1024 --head $HEAD4Q --draft 8 --save KEPT` (main), then
  `--follow KEPT` with each build.
- **A sparse layer taking a neighbour's indexer choice** (priced, 2026-12-11; lossy). IndexCache keeps a full indexer in one
  layer of four and has the others reuse its top-k, reporting 70 to 100% overlap between adjacent layers (search
  summary only). The indexer's scores and choice take some 0.97 ms a token at 250,000 positions in 32-bit keys
  ([results/qwen4-35b.md](../results/qwen4-35b.md)); keeping one layer in four would save some 0.5 ms, 3% of a pass there
  and 1.8% at 131,072, some 0.7% of a session weighed by the time past 131,072. Another layer's choice changes the
  attention's output: lossy, and small. Not built ([prior-art.md](prior-art.md#faster-decoding-for-one-user-a-search-of-2026-12-11)).
- **A run that finds every block in the cache stopping its slots' choice there** (`KEYHOLE_KVRAM_FAST`, measured,
  2026-12-11, not merged; UD-IQ4_XS on an RX 9070 XT). The first entry of this part asked for the fetch and the slots'
  choice skipped while every block is in VRAM; below the cache's rows `rest` skips them already, so this was the part
  past them: `resolve` stops once a run's blocks are stamped and none is missing, leaving the same state (its clock,
  limit, list, counts; the queue and the pool's stack untouched). The same bits: `back` with a cache of 4 slots, the
  switch off and on, the same rows (9 of 9) and the same `KEYHOLE_KVRAM since the load` line. `kbench kvcache` at
  position 199,999, ten layers with the gather: 92.0 us for 144.2 where nothing is missing; with 8 blocks missing, or
  a new one, as before (212.8 for 210.2, 201.5 for 212.4). But a run seldom misses none: at 96,000 positions a run read
  13.6 blocks a layer from RAM and made 7.4 new, and the reply, the switch off, on, off, on, wrote 86.58, 100.53,
  105.20 and 102.92 tok/s (four texts: a read that large does not repeat to the bit), no difference beyond the
  noise. Not merged: it would save about 0.05 ms a token where it applies, and adds a way out of a kernel.
  Commands: `KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4 KEYHOLE_KVRAM_FAST=0|1 $E back $MUX $C4/warm-wiki-1200.bin
  engine/fixtures/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --top-k 8 --head $HEAD4Q`;
  `KBENCH_POS=199999 kbench kvcache 15`; `KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0
  KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_FEW=1
  KEYHOLE_KVRAM=1 $E run $MUX $C4/warm-wiki-1200.bin PROMPT --tokens 256 --ctx 262144 --ram-gb 16 --batch 1024
  --head $HEAD4Q --draft 8`, PROMPT 96,000 tokens.
- **A cache of half the size, for 360 more experts in VRAM, on UD-Q5_K_M** (`KEYHOLE_KVRAM_SLOTS=10240`, measured,
  2026-12-13). The cache's 20,480 slots a layer take the room of 720 of the file's experts, which leave VRAM as a
  context passes 81,920 positions; with 10,240, 360 leave and 3,820 stay. Emulated by pinning 3,309 and 3,669 experts
  (`--vram-gb`) under a prompt of 10,000 tokens, the 360 gave a drawn reply 8.9%; at real contexts with the app's
  settings they gave much less. At 106,000 positions ending in that prompt, four runs in the order 20,480, 10,240,
  10,240, 20,480: RAM's share of the written picks 15.0% for 17.1%, the passes 1.2 and 1.8% shorter than the runs
  beside them (the same build's two runs differed by 4 to 6%), the prompt read 2.3 and 3.5% slower (parts of 19
  positions for 39); at 138,000 so ending, RAM 11.0% for 13.3%, a pass 2.5 to 3.4% shorter but 338 passes for 327 (the
  head drafted otherwise from sums that differ in their last bits), the reply no faster, the prompt 4.9 to 5.7% slower;
  at 128,000 positions of this repository's text, where RAM served 9.9%, the passes 0.5% longer. A written run read
  some 10 blocks a layer from RAM for 1. Weighed by a session's writing and reading, some 1 to 2.5% past 100,000
  positions: under the 3% that would make it the default; a rule by the load or by the CPU's share of the picks was
  not tried for so little. Commands and tables:
  [results/kv-ram.md](../results/kv-ram.md), "The cache's size against the experts it keeps in VRAM".
  **Overturned the same day**, on a reply shaped as a session's calls are: those runs wrote a drawn chat, in passes of 1
  to 4 positions, and a session's time is mostly its calls, in passes of 8 where the GPU waits for the CPU's experts a
  third of a pass (40.2 ms with 13.1 idle in a real session). A reply that copies eight pieces of its context wrote
  199.11 tok/s for 187.33 to 190.49 at 85,354 positions and 191.86 for 182.50 at 150,000 with the half cache, and read
  its prompt 4.8 and 5.8% slower, where a session reads for an eighth of the time it writes. It is the default where
  an expert is larger than 2 MB ([results/kv-ram.md](../results/kv-ram.md), "Half the cache where the experts are
  large"); UD-IQ4_XS, 2.2% for 5.1%, keeps the whole cache.
  **And not shown by a real session, the same day:** a session in the app's chat with the half cache (and
  the pinned pool), beside the morning's with the whole one, a kind of pass at a time (`lab/logdepth.py`): 0.4 to
  4.2% longer from 40,960 to 81,920 positions, where the whole cache is not in use and costs nothing, and 1.5 to 5.7%
  shorter from 81,920 to 136,000; 154.15 tok/s for 152.10 in all. The GPU waited less for the CPU as the experts
  promised (13.11 ms of a pass of 8 for 15.05), and the layers up to their picks took 12.07 ms for 10.60, with 80.3
  blocks a layer a run read from RAM for 13.3. The benchmark's reply misses when a copied piece begins, not in its
  passes of 8, and so priced the misses low. Every file has 20,480 slots again, `KEYHOLE_KVRAM_SLOTS` sets it as before
  ([results/qwen4-35b.md](../results/qwen4-35b.md), "A real session on the half cache and the pinned pool").
- **The buffers sized for the whole context grown with it** (measured by emulation, 2026-12-13). The drafting head's
  keys and values, the indexer's pooled keys and the rotary table are made at the load for every position of `--ctx`
  (some 3.7 KB a position at 262,144 in 16 bits, 973 MB), where the sparse layers' keys take the experts' room only as
  the context fills. Grown so, they would keep some 270 experts more in VRAM at 106,000 positions: the same run with
  `--ctx 131072` loaded 4,444 for 4,176 and kept 3,724 for 3,451, and its reply's passes (RAM 15.6% of the picks for
  17.1%) took 6,480 ms on the four runs' mix above, inside their 6,191 to 6,567. One run; not built.
  **Overturned the same day** on the passes a session writes: the reply that copies its context after 85,354
  positions, with `--ctx 131072` standing in again (4,470 experts at the load for 4,197), wrote 200.20 tok/s for
  183.21 in one sitting, a pass of 8 in 36.9 ms for 40.3 with the GPU idle 8.65 for 10.99 and the layers up to their
  picks 10.47 for 10.61, the prompt read as fast: experts kept with no cache's misses to pay for them
  ([results/qwen4-35b.md](../results/qwen4-35b.md), "A real session on the half cache and the pinned pool").

## A pass's commands and the CPU's pool

Measured on the 4-bit word's settings, the session-like prompt, 600 tokens, the most likely token unless said,
each build against main in turn in one rig job (`results/qwen4-35b.md`, "A checking run's commands made ahead").

- **A checking run's commands made only while its picks were not there** (measured): a run that made its own
  commands made a share of the next submission's layers before each of its CPU parts, and came late for its picks
  at the layer before each submission was due. Made instead a layer at a time only while the layer's picks were
  not there, and a submission sent as soon as it was made, the CPU came late at nearly every early layer
  instead (1,283 late layers in 97 runs of two positions, for 611): a layer's commands take some 60 us, and the
  one under way when the picks came made the CPU late by part of that. The GPU's wait for the CPU's sums 2.16 ms
  a run of two against 2.24. Taken out; the commands are kept made ahead instead.
- **A run made ahead in one command buffer with its output** (measured): the run's logits came 0.19 ms later
  (1.415 ms after the CPU's last sum against 1.235 for a run that made its own in six submissions): wgpu lets go
  of a submission's command buffers at the first poll or submission after it is done, which for 40 layers takes
  the CPU some 0.2 to 0.25 ms, and the read of the logits was that poll. Polling the device while the CPU waits
  for the guess's token gave back 0.04 ms; the output in a command buffer of its own gave back the rest.
- **Two layers of the next runs' commands after a CPU part, where the time seemed to allow** (measured, a second
  one started while the first one's time and the time since the CPU's sum stayed under 90 or 125 us): in runs of
  one position the GPU's wait for the CPU's sums 0.15 ms longer, and checking runs late for their picks at 7% of
  their layers (281 in 97 runs of two). A layer a CPU part keeps every kind made, since a run uses one at most.
- **Every worker of the CPU's pool looking for the next call** (measured, 11 for 3): `kbench experts` (calls 200 us
  apart, one input) one expert 36.4 to 39.0 us against 40.7 to 47.8, two 61.7 to 62.7 against 63.9 to 69.0. In
  the engine, the same text: 108.75 tok/s against 111.24, a pass of one position 12.2 ms against 12.0 (encoding
  3.18 ms against 2.72, drafting 0.50 against 0.45), of two 15.8 against 15.2: what the main thread does alone runs
  slower beside the looking workers, as on Flash-Next (`engine/src/cpu.rs`, `LOOKERS`).
- **Smaller tasks for the CPU's experts** (measured, 16 and 8 rows of gate and up a task for 32): `kbench experts`
  one expert 37.4 to 44.1 us and 39.2 to 53.5 against 40.7 to 47.8: no gain beyond the spread. Not kept.
- **A run's read-ahead and n-gram rows after its first submission** (measured, drawn, the kept reply followed, against
  main `8b63c8f` in one job): the read-ahead (`send_back`, 0.08
  ms a pass) and the reads of the n-gram rows asked for (0.12 to 0.14) went after the run's first submission, so
  that the GPU began the run some 0.2 ms sooner. The CPU then reached layer 0's picks late: late for its picks
  0.174 ms a run of one position against 0.058, and asking for the rows took 0.33 ms a pass where it had taken
  0.14. A pass of one position 11.3 ms either way. Taken out: the rows are read while the CPU waits for a draft
  step instead (`results/qwen4-35b.md`, "A pass's CPU side between two runs").
- **Every worker of the pool looking through a written run's layers** (measured, 2026-12-07, where a full context
  leaves VRAM 1,899 experts and the CPU computes some 28% of the picks): the workers that sleep between calls woken
  at the run's first submission and looking until its last CPU part, so that no call waits for a wake-up. The
  kept drawn reply, main against the build in turn in one job (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`): a
  call of 1, 2 and 3 experts took 42.0, 69.1 and 101.9 us against 43.5, 68.7 and 95.6; the CPU saw its picks
  later (4 to 6 us from the GPU's handing them over, against 1.7 to 2.0) and the GPU waited 2.57 ms a run of one
  position for the CPU's sums against 2.31: 87.99 tok/s against 90.67. At this load a call's fixed cost is not its
  wake-ups. Taken out.
- **A checking run of two positions in halves** (looked at, 2026-12-07): the card binds a buffer from a multiple of
  32 bytes on, and a first half of one position binds B's rows one position on. `routed` (112 bytes a position)
  in a buffer of B's own, as its router outputs and picks are, was not enough: the rows of w′ and the n-gram
  gates (4 floats a position) and of c (the low rank and 4) are not multiples of 32 bytes a position either. Runs
  of two stay in one piece; padding those rows was not tried.
- **A pass of eight positions in halves, where the GPU waits a third of it for the CPU** (measured, 2026-12-13). In a
  real session's passes of 8 on UD-Q5_K_M the GPU idles 13.1 of 40.2 ms for the CPU's experts, and a run in halves
  puts one half's layer under the other's CPU experts. The code reply with VRAM held to 3,301 experts
  (`--vram-gb 7.6`, the app's settings for 262,144), `KEYHOLE_HALVES` unset against 0: a pass of 8 took 27.26 ms of
  layers for 27.82 (up to the picks 12.10 for 9.45: the layers' weights read twice; the GPU idle 6.42 for 9.64; the
  CPU's experts 17.54 for 15.22: an expert both halves pick is read twice), and the reply 187.56 tok/s for 199.80, a
  run in halves having neither the state in two copies nor `KEYHOLE_FEW`. As built it does not pay; with no waits the
  halves' layers would take some 21 ms. (`results/qwen4-35b.md`, "What a session's calls cost deep in a context".)
- **The thread that makes the next runs' commands waiting out the pool's calls** (measured, 2026-12-07, at the
  full context's load): it made a layer of commands only between two calls of the CPU's experts, spinning
  meanwhile. Without the cache warm-up the reply was written at 91.79 and 91.34 tok/s against 91.00, inside the
  spread; with the warm-up by share at 87.08 against 94.40 and 94.70 without the wait, the CPU's experts 34.5 us
  against 30.3. Taken out (`results/qwen4-35b.md`, "The cache warm-up where VRAM holds few experts").
- **A run of four's commands made ahead** (measured, 2026-12-08, UD-IQ4_XS as the app starts it, the code prompt, 3,000
  tokens of the most likely token with the head of 2026-12-07, `KEYHOLE_MADE_RUNS=4` against the default 3, in turn in one
  job, the same tokens; `results/qwen-kernels.md`, the twenty-second pass). With that head 557 of 898 passes check four
  positions, and a run of four makes its own commands in six submissions. Made ahead, its layers up to their picks took
  7.52 and 7.53 ms a pass against 7.81 and 7.83 (the five later submissions' gaps gone), but the GPU waited for the CPU's
  sums 0.69 and 0.62 ms against 0.44 and 0.45, its first submission came 0.27 ms after the pass's start against 0.13, and
  the pass took 16.4 and 16.3 ms against 16.2 and 16.2: 211.60 and 212.93 tok/s against 213.72 and 213.86. The CPU,
  remaking a run of four's commands a layer after each of its parts, came to its sums later once the gaps went.
  Measured again on 2026-12-10, after the commands behind a made run's last layer left the main thread's path (1,000
  tokens, the same text, in turn in one job): 217.64 and 209.16 tok/s against 218.58 and 218.82, the GPU's wait for the
  CPU's sums 1.03 and 1.42 ms a run of four against 0.79 and 0.77.
  Measured a third time on 2026-12-15, on release 0.1.14's engine, with every length of run made ahead
  (`KEYHOLE_MADE_RUNS=8`; the command of `results/qwen4-35b.md`, "Where a written pass's time goes on release 0.1.8",
  a run a rig job, every run the same 3,000 tokens in the same 711 passes). As built, with a made run's last join and
  output in a command buffer of their own: 249.49 tok/s against 248.75 and 249.38 for the default, a run of four's
  layers up to their picks 7.00 ms for 7.21, the GPU's wait for the CPU's sums 0.73 for 0.60, and its output begun
  0.212 ms after the CPU's last sum for 0.074. With the join and the output in the layers' command buffer
  (`KEYHOLE_TAIL=0`, which alone changes nothing: 249.59): 251.74 and 251.75 tok/s, a pass of four 14.8 ms for 15.0 to
  15.1, the output begun at 0.075 ms again and the wait for the CPU's sums 0.59: 1% more written. It is not made the
  default: the commands kept made for eight lengths of run take the driver's command memory, and the engine's VRAM
  grew by 182 MB over the reply where it grows by 33 (`KEYHOLE_VRAM_WATCH=16`), the room of some 90 of this file's
  experts, which a long context needs more than this 1%. Measured at a long context on 2026-12-16 (the file as the app
  starts it at a context of 262,144, with 16-bit keys and the old ones in RAM and the head's list of 32,768 tokens
  with the context's; a session of Claude Code written again from its 60,000th token on, 32,709 tokens at 60,000 to
  103,003 positions; the default, `KEYHOLE_MADE_RUNS=8 KEYHOLE_TAIL=0` twice, the default, in one sitting): 196.10 and
  196.12 tok/s for 195.01 and 193.91, 0.85% more, a pass of four 15.8 ms for 16.0 and 16.1; the engine's VRAM grew to
  15.04 GB of a budget of 15.38 where it stays at 14.81 (`KEYHOLE_VRAM_WATCH=32`), 222 MB the load had not taken from
  the experts' room. With that room taken at the load, some 127 of this file's experts fewer in VRAM, it was not
  measured; it stays off. A made run's first three layers sent in a submission of
  their own, before its others (built and taken out that day): 252.02 tok/s for 251.75, the first submission 0.06 ms
  after the pass's start for 0.30 and the layers 11.88 ms for 11.64, the same sum: only the place where the time is
  counted moved. The GPU was not waiting for that submission: until some 0.3 ms after the run began its queue held
  the steps of the pass's chain of drafts that the pass did not draft with ("A chain of fewer draft steps after a
  short run", below). With that chain cut to four steps too: 246.34 tok/s for 246.66 without the first piece apart.
  With every length's commands recorded once and played again nothing is made ahead, and some 2.5% more was written, but
  the GPU was reset in long chats ("A written pass's commands recorded once and played again", below).
- **A long checking run's commands behind its last layer made during its layers** (measured, 2026-12-10, UD-IQ4_XS as
  the app starts it, the code prompt, 1,000 tokens of the most likely token with `--head`, `--draft 8` and
  `KEYHOLE_TIMES=1`, in turn in one job, the same tokens and every layer's trace the same, `cbf93aa453454d4b`). A run of
  four to eight positions makes its own commands as it goes, and after its last layer still encoded the guess's most
  likely tokens, the head's catch-up, the guessed first draft step and the head's chain, and submitted them: 0.71 to
  0.77 ms of the CPU a pass (of a pass of four: the four parts' commands 39, 113, 105 and 84 us, the catch-up's rows
  82, the submission 287, 111 of them wgpu letting go of the run's chunks that were done). Made by the run's own thread
  during its layers 30 to 36, a part at a layer after its last chunk was sent, with a poll of the device there, the
  time from the layers' end to the wait for the logits went from 0.74, 0.78, 0.72, 0.65 and 0.85 ms (runs of four to
  eight) to 0.41, 0.36, 0.47, 0.39 and 0.50, and drafting with all that follows the layers from 3.151 to 3.188 ms a
  pass (twelve runs) to 3.103 to 3.117 (ten runs): 0.05 ms of a pass of 15 to 19, since the GPU had lost only 0.1 ms
  a pass there. In tokens a second it does not show: 219.07 and 219.04 against 218.50 and 218.42, 219.77 and 219.92
  against 219.11 and 219.43, 217.42 and 217.24 against 218.12 and 217.83; a drawn text 205.24 and 203.47 against
  205.60 and 202.80. The same parts made by a thread of their own, spawned at the run's first submission, took from
  the layers what they gave (the layers 13.07 and 12.98 ms a pass against 12.97, the GPU's wait for the CPU's sums 0.87
  and 0.80 ms a run of four against 0.77 and 0.78: 217.88 and 218.89 tok/s against 218.39 and 218.34). Not taken.
- **The CPU taking some of VRAM's experts in a written pass; a layer's late experts added a layer later** (priced, 2026-12-11).
  Giving the CPU one or two of the some 22 experts a layer that VRAM holds for a pass of four positions (llama.cpp's
  `--moe-cache-cpu-share` does it for its cache's hits) would shorten the GPU's 102 us a layer by some 9 us at best, 0.35
  ms of a pass, 2.4%; but the GPU already waits 0.6 ms a pass for the CPU's sums, so more of them on the CPU likely
  lengthens that wait: about 1%, and it needs RAM copies of VRAM's experts kept in step with the moves. KTransformers'
  expert deferral (a layer's experts that come late added to a later layer, a change to the model's computation, so
  lossy; up to 1.45x and under 0.5% loss of accuracy in its paper) has 0.47 ms of idle GPU a pass to take here, 3.2% at
  most, 1 to 1.5% expected. Neither built ([prior-art.md](prior-art.md#faster-decoding-for-one-user-a-search-of-2026-12-11)).
- **The app's engine without its timing** (measured, 2026-12-12). The app starts the engine with `KEYHOLE_TIMES=1`
  (its log's parts of a reply), and a drawn pass then also reckons what rejection sampling would keep. UD-IQ4_XS's
  code reply of 3,000 tokens as the app starts it, two runs each in turn in one rig job: the most likely token
  247.13 and 245.32 tok/s with it, 247.34 and 247.09 without; drawn (temperature 1, seed 1, the same text in all
  four) 222.84 and 222.70 with it, 219.91 and 220.24 without. Nothing to gain by turning it off. Corrected on
  2026-12-22: a drawn reply was then written at 220.58 and 220.38 tok/s with it and at 222.42 and 222.23 without,
  since its account of the drafts went through the whole vocabulary for every draft. The account takes the few logits
  the GPU sends now, 0.01 ms a pass (`results/qwen4-35b.md`, "The end of a pass on the CPU").
- **The cache warm-up in every run on the files in 4 or 5 bits** (measured, 2026-12-13). With `KEYHOLE_WARM=share`,
  which the 4- and 5-bit words set, a written run has the cache warm-up (`engine/src/qwen4/warm.rs`) only while the
  CPU computed a fifth of the picks or more. `KEYHOLE_WARM_SHARE=X` sets that share; at 0 every run has it, and the
  next runs' commands are still made on their own thread (`KEYHOLE_WARM=64`, the 8-bit words' setting, makes them
  between the CPU parts instead, `engine/src/qwen4/step.rs`). UD-Q5_K_M at the load of a context of 262,144 (4,074
  experts in VRAM), the code reply of record, 1,500 tokens, one rig job in this order: Kept in part since: from
  2026-12-22 a run that plays recorded commands has it below that share too, beside the layer's VRAM experts and not
  behind them, +0.7% ("The cache warm-up behind the VRAM experts in every run", below).

  ```
  KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_REJECT=1 KEYHOLE_TIMES=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 KEYHOLE_WARM=share [KEYHOLE_WARM_SHARE=0] \
    $E run $MU5 $C/qwen4-35b/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 1500 --ctx 262144 --ram-gb 16 --head $HEAD4Q --draft 8
  ```

  | the warm-up | written, tok/s | on the GPU's clock, ms a token: the layers up to their picks | idle until the CPU's sums | in all | the CPU's encoding, ms a token |
  |---|---|---|---|---|---|
  | by the CPU's share (the default) | 168.72 | 1.62 | 1.44 | 4.39 | 0.57 |
  | in every run (`KEYHOLE_WARM_SHARE=0`) | 168.66 | 1.48 | 1.55 | 4.38 | 0.67 |
  | none (`KEYHOLE_WARM=0`) | 166.51 | 1.66 | 1.46 | 4.46 | 0.54 |

  In every run the cache takes 0.14 ms a token off the layers up to their picks, and the GPU waits as much longer
  for the CPU's sums: the CPU's experts, read at close to the RAM's rate, are what a written token waits on, so the
  GPU's time saved is spent waiting. `KEYHOLE_WARM=64` in two jobs of the same three runs (its commands made between
  the CPU parts): the CPU's encoding 0.87 and 0.93 ms a token, 169.58 and 141.76 tok/s, the others 164.75 to 168.92.
  The share stays at a fifth.
- **The pinned pool (`KEYHOLE_POOL_PIN=1`) by default, after the shared wake-ups** (measured, 2026-12-13). The pool's
  shape with a worker a core but one, each held to a core's first thread and all looking between calls, is off by
  default: on this PC it wrote no faster before (`engine/src/cpu.rs`, `shape`). With the call's wake-ups shared
  (`results/qwen4-35b.md`, "A call of the CPU's experts: its wake-ups shared, a task a thread, nothing allocated"),
  the code reply on UD-Q5_K_M, each setting twice in one rig job in the order without, with, with, without: at the
  load of a context of 262,144 (the command of "The cache warm-up in every run" above, 1,500 tokens) 173.43 and 174.52
  tok/s with it for 171.98 and 171.26; at 32,768 (`docs/benchmarks.md`'s command, 2,000 tokens) 214.44 and 212.56 for
  208.90 and 208.46, the GPU's wait for the CPU's sums 0.67 and 0.71 ms a token for 0.78 and 0.79. UD-IQ4_XS at 32,768:
  236.82 and 240.15 for 237.46 and 239.73. A session-shaped long read on UD-Q5_K_M (`results/qwen-read.md`, "UD-Q5_K_M's
  long read", 50,000 tokens at `--ram-gb 20`), two rig jobs in both orders: 1,131.81 and 1,119.12 tok/s with it for
  1,190.19 and 1,105.67, a read that waits for the CPU and has 8 threads for 12; again with a long piece's moves
  packed on the copy engine's thread (`moves.rs`), 1,174.79 and 1,248.85 for 1,242.04 and 1,229.11. It stays off: under 2.5% on writing
  where the CPU is the bound, perhaps a loss on that read, and its shape is measured only on processors with two
  threads a core that Windows numbers side by side. Again on release 0.1.11's engine (2026-12-13, later), each order in
  its own rig job: the long read 1,254.34 tok/s with it for 1,256.78, and 1,162.61 for 1,167.21 (-0.2 and -0.4%; the
  two jobs 7.7% apart): the read's loss did not come back. The code reply at the load of 262,144, 1,500 tokens, in the
  order without, with, with, without: at `--ram-gb 16` (0.8% of the picks from the drive) 185.39, 179.42, 174.24 and
  174.20 tok/s, the GPU's wait for the CPU growing through the job from 1,144 to 1,536 us a token; at `--ram-gb 20`
  (the app's: 0.1% from the drive) 188.50, 188.15, 185.19 and 177.77, the last run's text parted from the others (12.6%
  of its later picks from RAM for 10.8%), its passes of 8 positions 30.8 and 32.3 ms without, 31.2 and 31.7 with, the
  CPU's experts in them 4.5% shorter with it. At the load the app uses for 262,144 the writing gain is inside the runs'
  spread; it stays off. **Overturned the same day**, where the text is the same in every run: a reply that copies eight
  pieces of its context after 85,354 positions (`results/qwen4-35b.md`, "What a session's calls cost deep in a
  context") wrote 192.72 tok/s with it for 187.33 to 190.49 on UD-Q5_K_M, the CPU's experts of a pass of 8 14.46 ms for
  15.47, and 268.33 for 260.61 on UD-IQ4_XS, the prompts read as fast (1,372.01 tok/s for 1,372.18 to 1,414.40;
  1,463.44 for 1,443.86). The launchers set it for Qwen4-35B-A3B's exact modes, and the engine takes it only where
  every core has two threads numbered side by side (`cpu.rs`, `paired`). **And not shown by a real session, the same
  day:** over a session in the app's chat with it, a call of the CPU's experts took 18 us for the morning
  session's 22 and an expert 43.1 us for 43.4, where the benchmark, with nothing else running, has 16 to 17 us a call
  and 39.4 to 39.6 an expert for 20 to 21 and 41.8 to 42.4; under 40,960 positions, where it was the one difference,
  the passes were 0.6 to 3.6% longer. Beside the app and Claude Code it is worth under 1%, for seven cores that never
  rest while the engine writes: the launchers no longer set it
  ([results/qwen4-35b.md](../results/qwen4-35b.md), "A real session on the half cache and the pinned pool").
- **The pool's wake-ups shared, alone, outside the engine** (measured, 2026-12-13, `kbench calls $MU5 4 120` on
  UD-Q5_K_M, a build with switches and timers that was not kept, one job). The caller had woken the eight sleeping
  workers alone, 17 to 22 us of each call before its first task. Shared with the workers that find the call awake
  (`engine/src/cpu.rs`, `wake`), the caller's wake-ups took 4 to 7 us and the last worker was in 10 to 16 us into the
  call, where it had been 21 to 27; but a call of one expert of one input took 68.5 us for 64.1, and of four 161.4 for
  166.3, within the spread of some 4 us: the call's critical path was the lookers' two rounds of gate and up, which
  earlier wake-ups do not shorten. In the engine it gains alone (the code reply 205.66 tok/s for 199.85, one run
  each), and with a task a thread it is kept: outside the engine a call of one then took 59.3 us, and the engine
  wrote 3.2 and 5.3% more on UD-Q5_K_M in two sittings ([results/qwen4-35b.md](../results/qwen4-35b.md#a-call-of-the-cpus-experts-its-wake-ups-shared-a-task-a-thread-nothing-allocated-2026-12-13)).

- **The GPU's share of a written pass's RAM experts** (measured, 2026-12-13; built behind `KEYHOLE_GPU_SHARE=N` and
  taken out). Priced at some 4.6% of a long session's writing, the GPU computes a few
  of a layer's RAM experts in runs of 3 positions or more: the copy engine copies them from the store's RAM, which
  the GPU takes at the load, a thread relays the copies' end to the GPU's queue, and the VRAM experts' kernels compute
  them after the GPU's own. Every pick the model's and the KL about 1e-9; a run's bits follow which experts went
  where. UD-Q5_K_M, the code reply at the app's load for a context of 262,144, the same 1,100 tokens in every run
  (on 1,500 the text parts at token 1,178 and the 322 tokens after it made the share look 7% faster): 182.27 and
  185.81 tok/s with up to 3 experts a layer, 182.24 and 187.20 without (one rig job, with 2 and 4 a layer at 184.95
  and 184.62); at `--vram-gb 7.6`, 1,200 tokens, 169.82, 170.40 and 175.30 for 174.47, 171.92 and 175.48. The
  share's commands with no expert given cost a pass 0.56 to 0.63 ms of 21.6 (the GPU's wait and pass for it, the
  CPU's encoding of them); the experts given (5.8 a token, 2.6% of the picks, copied in 130, 208 and 288 us for 1, 2
  and 3) won back 0.14 to 0.53 ms, the CPU's own experts 8% slower beside the copies. The share after the layer's
  join, with no wait of its own, put it and a stronger join on the critical path: 173.38 to 179.04 tok/s for 182.60
  and 185.74. Taken out. ([results/qwen4-35b.md](../results/qwen4-35b.md#the-gpus-share-of-a-written-passs-ram-experts-built-no-gain-on-the-same-text-2026-12-13))
- **The moves kept out of the CPU's expert window** (measured, 2026-12-13, the drawn reply after 99,820 positions of
  the floors' entry above). While the GPU copies RAM into VRAM the CPU's threads read 53.4 to 54.5 GB/s for 62.0 to
  62.2 alone (`results/qwen-kernels.md`, `kbench pcie`), and the CPU reads 54 to 58 GB/s in sessions, so the moves'
  copies might slow the CPU's experts. The engine packs no move while a run's layers are under way already (1,850
  jobs, none packed then; a job's copies done 0.7 ms after its packing). Without moves (`--still`), the same text,
  the CPU's time an expert in runs of 4 positions was 46.2 and 45.9 us at 4 and 5 RAM experts a layer, against 47.9
  and 47.0 with them, though its layers held more positions (6.9 and 8.8 pairs for 5.3 and 6.5): the moves cost the
  CPU's experts some 2.5% at most. All of it back would make a pass of 8 (CPU's experts 12.21 ms, the GPU idle 7.43)
  some 0.3 ms shorter of 38.0, under 1%, and the moves themselves cannot go: without them the reply wrote at 80.11
  tok/s for 137.56. Not built.
- **A written pass's commands recorded once and played again** (measured, 2026-12-22, UD-IQ4_XS on an RX 7900 GRE under
  Windows; `KEYHOLE_RAW_RUNS=1`). A pass gives the GPU the same 825 kernels and copies every time, and wgpu records them
  anew. Recorded once for each length of pass into a secondary command buffer, a pass of four positions costs the CPU
  0.16 ms for 3.10, and 2.4 to 2.6% more is written, with the same tokens. But once a chat had passed 81,920 positions
  the driver reset the GPU in each of three sessions of the app, after some 400 to 1,000 passes, and in a fourth from the
  command line after 4,702; without it the same chat went on for 34,387 passes. The GPU stopped in the middle of a pass,
  at a plain product, with nothing else of the pass under way. Why was not found. Off
  ([results/qwen4-35b.md](../results/qwen4-35b.md), "A pass's commands recorded once and played again").
- **The cache warm-up behind the VRAM experts in every run, with recorded commands** (measured, 2026-12-22, UD-IQ4_XS,
  the same 3,600 tokens written by all, 5.7% of the picks the CPU's). Where the CPU computes few picks two layers in
  three do not wait for it, and there the read of the next layer's weights became a wait: 170.47 and 170.35 tok/s for
  171.42 and 171.95 with none. Beside the experts it takes 0.29 ms a pass off the way to the picks for 0.09 more in
  the experts, 173.64 and 172.97 tok/s for 171.74 and 172.44, and is kept there; the recorded commands are off (above)
  ([results/qwen4-35b.md](../results/qwen4-35b.md), "A pass's commands recorded once and played again"). It also
  answers a question that two runs of one text raised, whose kernels up to the picks differed by 1 ms a pass: the one
  computed 28% of its picks on the CPU and had the warm-up, the other 5.7% and had none. A layer after no wait is not
  slower by itself (0.5 us by the medians of 61,600 layers a run), so neither the clock nor how the commands are read
  is worth work there.
- **A recorded run's kernels put in another order** (measured, 2026-12-22). With a run's commands recorded once
  ([results/qwen4-35b.md](../results/qwen4-35b.md), "A pass's commands recorded once and played again") their order
  costs nothing to choose: those that need nothing of each other went under one barrier, the hand-off to the CPU
  first. 621 barriers for 632 and 5.86 ms up to the picks for 5.89 in a pass of four positions: a layer is a chain, in
  which nearly every kernel reads what the one before it wrote. What was left to move were the fetches into the card's
  cache, and behind the hand-off they made the experts' part 3.41 ms for 3.29. The kernels go in the order they are
  given.
- **A recorded run's barriers for the next stage alone** (measured, 2026-12-22). A barrier for kernels where a kernel
  follows, and for copies where a copy does, in place of one for both: 5.86 ms for 5.86. What a barrier costs is the
  wait: one before every kernel, 824 for 621, took 6.15 ms up to the picks for 5.86 and 3.46 for 3.30 in the experts,
  some 2.2 us a barrier.

## A picture's encoder

The vision encoder's kernels on a screenshot of 1,008 tokens (`engine/src/qwen4_vision.rs`; the command and what
was kept are in [qwen4-vision.md](qwen4-vision.md#16-the-encoders-kernels-a-second-pass-2026-12-17)). Each was a
kernel's text given to the engine in the kernel's place, three runs, milliseconds of the 27 blocks on the GPU's clock.

- **The attention through workgroup memory without the rescale where the maximum stays.** A branch a key: where the
  score is no new maximum, the sums are not multiplied by exp(0). 317 to 320 ms for 316: the 72 products it saves a
  key were not what the kernel waited for.
- **Four keys' sums side by side in that attention.** A score was one chain of 72 multiply-adds, each waiting for
  the one before; with four keys' chains side by side (workgroup memory laid out by dim, a vec4 four keys) and the
  rescale left out where none of the four is a new maximum, 305 ms for 316, the same bytes. With the general path
  forced for every four keys 532 to 540 ms, and with the path that never rescales forced 498 to 508 (its machine
  code, at 248 registers a thread, waits for each load from workgroup memory before it asks for the next): what
  the kernel waited for was its loads. Not kept; the kernel that loads a key once a wave takes 152.
- **128 and 256 queries on one tile of keys** (two and four waves a workgroup on the same 18 KB of workgroup
  memory): 295 and 316 ms for 305. How many waves share the tile was not the limit.
- **Eight numbers a scalar load in the attention.** The driver loads a key's numbers 16 bytes at a time. Read as
  a struct of two vec4 it still loads them so: 150 to 153 ms for 152. Read as `array<array<vec4<f32>, 2>>`, the
  process ends in the driver's compiler when the pipeline is made (a segmentation fault, in `kbench isa` and in
  the engine alike): not a type to give this driver.
- **A product's next block asked for before a block's multiply-adds**, so that its loads are on their way during
  them: the driver asked for them a third of the way through. The four products 236 to 241 ms for 245 to 247 in
  the same sitting, 2 to 4%, which is 1% of the encode, for a second way of loading each kind of weights. Not kept.

## A written token's kernels in other shapes

Measured with `kbench writes` on unsloth's six UD files and the 8-bit file (results/kernels-kq.md, "A written token's
kernels in shapes of their own"); each of these gives the same bits, and none was taken for the RX 7900 GRE.

- **The write-backs with four elements a thread** (`back=4`), a quarter of the threads and of their reads: 3.2 us for 1.7
  after the MoE, 1.9 for 1.6 after the mixer, at every length of run.
- **The delta rule's relay with 8 or 2 threads a column**, for 4: 6% slower over the lengths with 8, no faster with 2.
- **A chain's draft steps recorded past wgpu** (`chain=raw`), which leaves out wgpu's check of every indirect dispatch: a
  dispatch 1.02 us for 1.85, but on top of the other shapes UD-IQ4_XS wrote 240.00 and 237.92 tok/s for 240.60 and 236.30.
- **The Q8_0 products with sixteen threads a row and four words a fetch**: no faster than one word a thread on this card,
  whose reads are limited by their bytes; kept as shapes for cards whose reads are limited by their number.

## Tuning a card's kernel shapes

`keyhole-engine tune` on the RX 7900 GRE with UD-IQ4_XS ([results/tune.md](../results/tune.md)).

- **Q5_K's batch product as built** (`q5k@2048=built`, attn_qkv_gate's product in a read, where AMD's set takes
  `1x1x16g128/ahead/from41`), measured 2026-12-19. The search proposed it in two runs of three: 145.8 and 154.5 us a
  piece's weighted position for the default's 164.4 and 167.3, a close call that its second timing takes or not. In
  the session it saved 0.4% (noise 0.2%) and 0.6% (noise 0.4%) of reading's GPU time, under the 2% a part must gain;
  the verdict of pieces read at one depth (below) found it 0.6% to 1.3% slower (noise 0.3% to 0.4%), in four runs. The
  design's caution held: a bench's gain does not carry into a session.
- **The verdict's runs timed as they come after a change of set** (measured 2026-12-19). A change of set drops the
  commands made ahead with the set before, and in threes of arms the second and third come after a change more often
  than the first: the defaults against themselves (both sets the same) gave writing -1.24% (noise 1.12%) over 133
  runs. With every timed run starting without them (`Qwen4::afresh`), +0.09% (noise 0.33%).
- **The bits compared from the first run after the timed session** (measured 2026-12-19). The session moves experts,
  and moves arrive late (moves.rs `Late`), so VRAM changed during the first run of the check: the defaults against
  themselves parted at position 312, layer 0, the hash of what the layer handed the CPU (which says where its picks
  are), the picks and their weights the same. A first run with the defaults not compared, then the two, gave 584 of
  584 lines the same, with the defaults against themselves and with a candidate.
- **The verdict's pieces each read once, the arm by its place in its text** (measured 2026-12-19). The arms took a
  text's pieces in turn from its first, so the defaults' first arm always read position 0 and the others deeper pieces,
  whose attention costs more: with the defaults against themselves its pieces took 113.9 ms of the GPU's work a run for
  the second arm's 121.5 and the candidate's 124.7. The gain and the noise each carried a depth of their own, and the
  noise, one draw of the distance between two medians, said nothing of the runs' spread. Each third piece read by the
  three arms from the same position (the context taken back between them) gave 127.0, 127.0 and 126.9 ms, and the noise
  is now the width of the gain's interval from the runs' own spread.
- **Every piece of the verdict read by the three arms** (measured 2026-12-19): the defaults against themselves 121.0,
  120.9 and 120.9 ms, reading +0.03% (noise 0.11%) of 54 runs, but the session took 49.5 s for the first form's 19.5,
  which put `--check` past a minute. Every third piece: +0.01% (noise 0.14%) of 18 runs in 29.7 s, a noise far under the
  1% at which the verdict can no longer tell 2%.

## On an RX 9070 XT and a Ryzen 9 5900X

Measured on a second PC (RDNA4, Zen 3 with no AVX-512, DDR4), UD-IQ4_XS with the qwen4-35b-iq4xs word's
settings; the commands and every number are in [results/rx9070xt.md](../results/rx9070xt.md).

- **The CPU's pool on fewer threads** (a `KEYHOLE_THREADS` switch, built and taken out). 20 threads
  (24 less FREE), 16, 12, 10 and 8 in one job: the code reply 120.23 and 120.71, 120.88, 121.37 and
  121.17, 118.60 and 117.16 tok/s. Twelve threads, one a core, 0.8 tok/s faster: the runs' spread.
- **UD-IQ4_XS's experts by expert on the matrix units** (`KEYHOLE_KQ_ROWS=0`). RDNA4's units do 125.8 T
  int8 multiply-adds a second where the RX 7900 GRE's did 47.7, but a read of 17,814 tokens went at
  778.13 and 750.42 tok/s for the row kernel's 774.17 and 766.93: as on RDNA3, a read does not wait
  for that kernel.
- **The scratch from RAM at the default load** (a share for `scratch_copied`'s third, built and taken
  out). A read there waits for the CPU (a piece-layer of 2,048: the CPU's experts 54 to 60 ms, the
  GPU's part 26), but at this load the scratch has no slots in VRAM: no expert went through it, and the
  read was 759.71 and 772.05 tok/s for 781.97 and 768.56.
- **The scratch's own room in VRAM** (a `KEYHOLE_SCRATCH_ROOM` switch, built and taken out, 2026-12-13). 95.4 MB of VRAM
  taken from its experts for the scratch the GPU lays out from RAM, that path taken at any load, with the
  balance priced for this PC (`KEYHOLE_BALANCE_PRICES`): the read of 17,814 tokens 925.38, 1,167.73 and
  1,070.54 tok/s for 1,410.83, 1,417.66 and 1,399.74 with the same prices and no room; the code prompt read
  392.59, 400.16, 333.53 for 610.77, 629.31, 585.93 and wrote 43.27, 67.14, 63.65 for 94.15, 133.93, 126.88.
  The packed scratch already has room in the batch's rows, and the path's taking of the store's RAM (6.3 to
  15.0 GB host-visible) is the cost. [results/vram-scratch-balance.md](../results/vram-scratch-balance.md).
