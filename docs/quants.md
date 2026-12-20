# unsloth's GGUF files of Qwen4-35B-A3B

The engine runs the files most people download of Qwen4-35B-A3B ([qwen4-35b.md](qwen4-35b.md)): unsloth's "UD"
quantizations, whose tensors are in ggml's K-quants and IQ4_XS, of a packing that changes by tensor and by layer. It
computes each weight as ggml's f32 value, and its output is the lab's reference of the same file's weights, as for the
model's other files. This page says which files run, what they hold, how the engine reads them, how close each is to
the model's 8-bit file and how fast each is. The measurements and their commands are in
[results/quants.md](../results/quants.md); the files' bytes and SHA-256 in [results/models.md](../results/models.md).
The files of the model with packings under 4 bits, three more of unsloth's and ISTA-DASLab's GSQ-RCO builds, have a
[section of their own](#the-files-with-packings-under-4-bits).

## The files

From `unsloth/Qwen4-35B-A3B-GGUF` (revision `85a51187`), each in two parts, the second the n-gram table alone; put
them in `models/Qwen4-35B-A3B-UD-GGUF/` and name the first part. The model's 8-bit file and the file made on this PC
from it with its routed experts in IQ4_NL ([qwen4-35b.md](qwen4-35b.md), section 9) are in the table for scale.

| file | the first part (the second), GB | the routed experts, GB | distance from the 8-bit file: mean KL on code, prose | written like for like, tok/s, and against the IQ4_NL-experts file | written on release 0.1.11, tok/s |
|---|---|---|---|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-0000N-of-00002.gguf` | 20.5 (11.5) | 17.4 | 1.77e-2, 3.64e-2 | 134.91, +1% | **247.57** |
| `Qwen4-35B-A3B-UD-Q4_K_M-0000N-of-00002.gguf` | 23.7 (11.5) | 20.2 | 1.20e-2, 3.41e-2 | 118.21, −12% | |
| `Qwen4-35B-A3B-UD-Q4_K_XL-0000N-of-00002.gguf` | 24.7 (11.5) | | 9.44e-3, 2.73e-2 | 119.24, −11% | **246.43** |
| `Qwen4-35B-A3B-UD-Q5_K_M-0000N-of-00002.gguf` | 27.0 (15.4) | 23.6 | 5.90e-3, 2.01e-2 | 114.99, −14% | **227.46** |
| `Qwen4-35B-A3B-UD-Q5_K_XL-0000N-of-00002.gguf` | 27.8 (15.4) | | 4.70e-3, 1.16e-2 | 106.47, −20% | |
| `Qwen4-35B-A3B-UD-Q6_K_XL-0000N-of-00002.gguf` | 30.5 (21.8) | 26.4 | 5.38e-3, 6.23e-3 | 103.76, −22% | **192.92** |
| the IQ4_NL-experts file, made on this PC | 21.7 (21.8) | 18.1 | 1.37e-2, 3.86e-2 | 133.87 | |

- **The distance**: the 8-bit file's exact run of 250 tokens after the code prompt and after the prose prompt kept,
  each file following it (`results/quants.md`, "How far from the 8-bit file" and "The XL files, and every file like
  for like"). The same most likely token came at 239 to 243 of 249 positions on code and 241 to 247 on prose.
- **Like for like** (2026-12-05, evening): every file writes the IQ4_NL-experts file's kept reply of 600 tokens after
  the code prompt, with the drafting head and the 4-bit word's settings of that day, every token's logits kept, which
  costs each some 10% (`results/quants.md`, "The CPU's experts of several inputs, and an AVX2 path"). What the K-quant
  files lose there is mostly how many of their picks fall to the CPU: VRAM holds fewer and larger experts (78.6 to
  82.1% of the written picks in VRAM for 88.3%), and the CPU's experts take 2.4 to 3.2 ms a written token for the
  IQ4_NL file's 1.4.
- **Release 0.1.11** (2026-12-13): the code prompt's reply of 3,000 tokens as the app starts each file, the most likely
  token ([results/vs-llamacpp.md](../results/vs-llamacpp.md), "Keyhole 0.1.11"; its reads and commands:
  [benchmarks.md](benchmarks.md)). UD-Q4_K_M, UD-Q5_K_XL and the IQ4_NL-experts file were not measured on 0.1.11.

The second parts are shared: UD-IQ4_XS's and UD-Q4_K_XL's are UD-Q4_K_M's byte for byte, UD-Q5_K_XL's UD-Q5_K_M's,
and UD-Q6_K_XL's the 8-bit file's. What each holds where the model's 8-bit file holds Q8_0:

| | UD-IQ4_XS | UD-Q4_K_M | UD-Q4_K_XL | UD-Q5_K_M | UD-Q5_K_XL | UD-Q6_K_XL |
|---|---|---|---|---|---|---|
| experts: gate and up | IQ4_XS | IQ4_XS (layers 0 to 7), Q4_K (8 to 31), Q5_K (32 to 39) | Q4_K (0 to 23), Q5_K (24 to 39) | Q5_K | Q5_K (0 to 31), Q6_K (32 to 39) | Q6_K |
| experts: down | Q4_K | Q5_K (0 to 31), Q6_K (32 to 39) | Q5_K (0 to 15), Q6_K (16 to 39) | Q6_K | Q6_K | Q6_K |
| attn_qkv_gate | Q5_K | Q8_0 | Q8_0 | Q6_K | Q8_0 | Q8_0 |
| the mixers' up products (hc_attn_up, hc_ffn_up) | Q6_K | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 |
| the output matrix | Q6_K | Q8_0 | Q6_K | Q8_0 | Q8_0 | Q8_0 |
| the embedding | Q5_K | Q5_K | IQ4_NL | Q5_K | Q6_K | Q8_0 |
| the n-gram layer's ple_key and ple_value | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 |
| the n-gram table | IQ4_NL | IQ4_NL | IQ4_NL | Q5_1 | Q5_1 | Q8_0 |

## How the engine reads them

- **The packings.** Q5_K (Q4_K with a fifth bit a code) and IQ4_XS (IQ4_NL's levels with a 6-bit scale for every 32
  weights) are decode steps of the K-quant kernels that hold Q4_K and Q6_K, on the CPU (`engine/src/kquants.rs`, on
  AVX-512 or on AVX2 with FMA and F16C, the same bits) and on the GPU (`kquant_kernels.rs`). A matrix takes in VRAM the
  bytes it takes in the file.
- **The experts by layer.** The store keeps each layer's packings and sizes. In VRAM each layer's experts sit in slots
  of their own size (`engine/src/qwen4/layout.rs`; `KEYHOLE_SLOTS=0` makes every slot the largest): 5 to 9% more
  written on UD-Q4_K_M and UD-Q4_K_XL, whose experts differ by layer (`results/quants.md`, "Slots of each layer's
  size"). A slot of RAM still holds the largest expert of any layer. The GPU's kernels go by the layer's packings
  (`qwen4/quants.rs`); the CPU computes RAM's experts within 0 to 10% of a plain read of their bytes for one and two
  inputs (a few rows side by side, Q4_K's and IQ4_XS's weights by lookup), an expert's gate and up for five inputs or
  more over tiles of the columns (`results/quants.md`, "The CPU's K-quant experts over their columns in tiles").
- **The rest.** attn_qkv_gate in a K-quant is a product of its own beside ssm_beta_alpha's (Q8_0); the mixers' up
  products in Q6_K go through the three kernels the fused one stands for; the output matrix, the embedding's rows
  (Q8_0, IQ4_NL or a K-quant), BF16's products and the n-gram rows of IQ4_NL and Q5_1 each by its type.

## Exact

As for every file of the model ([qwen4-35b.md](qwen4-35b.md), section 6): on each of the six files every one of the
1,840 picks of the 46-token prose prompt is the lab's, the most likely token too at 46 of 46 positions, the KL about
1e-9, and a step and a batch give the same bits. The hashes are in [results/now.md](../results/now.md) and
[benchmarks.md](benchmarks.md). The decoders were held to the lab's to the bit on real rows of every packing, and to
the 8-bit file's weights through its own decoder: each tensor within its packing's rounding of the same weights.

## Running them

Each file has a launcher word, and the Keyhole app lists the files it finds on this PC and starts them by the same
words ([modes.md](modes.md)):

| file | launcher word | RAM `chat.sh` locks |
|---|---|---|
| UD-IQ4_XS | `qwen4-35b-iq4xs` | 16 GB |
| UD-Q4_K_M | `qwen4-35b-q4km` | 16 GB; 21 past a context of 131,072 |
| UD-Q4_K_XL | `qwen4-35b-q4kxl` | 16 GB; 21 past a context of 131,072 |
| UD-Q5_K_M | `qwen4-35b-q5km` | 16 GB |
| UD-Q5_K_XL | `qwen4-35b-q5kxl` | 17 GB |
| UD-Q6_K_XL | `qwen4-35b-q6kxl` | 17 GB |

(`app/models/catalog.mjs` lists the words and `chat.sh` turns each into the engine's flags; the app reckons the RAM
from this PC's and the context's size, `app/fit.mjs`.) Every word is exact to
its file and runs it as the 4-bit word `qwen4-35b-q4` runs its file ([qwen4-35b.md](qwen4-35b.md), section 9), with the
head's 4-bit copy where it has been made; [results/now.md](../results/now.md), "The defaults", lists the switches. The
drafting head is the model's own file (`mtp-Qwen4-35B-A3B-Q8_0.gguf` or its 4-bit copy), which these downloads do not
hold; the drafting layer in each first part is left on the drive.

**RAM.** At 16 GB every expert of UD-IQ4_XS, UD-Q4_K_M, UD-Q4_K_XL and UD-Q5_K_M is in VRAM or RAM, so no token reads
the drive. UD-Q5_K_XL's and UD-Q6_K_XL's experts take 2.58 MB, and 16 GB leave some 180 of them to the drive; 17 GB
hold every one (3,885 in VRAM and 6,556 in RAM), and the code reply was as fast either way, the drive serving 0.3 and
0.2% of its picks. All of UD-Q6_K_XL's experts in RAM alone would take 26.4 GB. Past a context of 131,072 a full
context's keys take the VRAM of experts: of UD-Q4_K_M and UD-Q4_K_XL 1,666 and 1,642 then stay in VRAM, 16 GB of RAM
leave 1,661 and 1,685 to the drive, and 21 GB hold them all with the room the moves need: UD-Q4_K_XL wrote 74.13 tok/s
there for 70.55 at 16 GB, the IQ4_NL-experts file 88.41 at 16 GB (`results/quants.md`, "A context of 262,144 with
16-bit keys").

## The files with packings under 4 bits

For a PC whose VRAM and RAM do not hold a 4-bit file's experts, the engine runs eleven smaller files of the model:
three more of unsloth's (the same repository, revision `3260a77d`), and the eight builds of ISTA-DASLab's GSQ-RCO
(`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, revision `38e9fe26`, in `models/Qwen4-35B-A3B-GSQ-RCO-GGUF/`), which give each
tensor a packing of its own by a search and fit the codes to the model. Their experts are in Q2_0, Q2_K, Q3_K and the
IQ packings from IQ1_S to IQ3_S, by layer and by matrix, beside IQ4_XS, Q4_K and Q5_K. UD-IQ4_XS stays the file the app
starts with; these are smaller, and further from the 8-bit file. The measurements and their commands:
[results/quants.md](../results/quants.md), "The files with packings under 4 bits".

| file | launcher word | the first part (the second), GB | the routed experts, GB | distance from the 8-bit file: mean KL on code, prose | written like for like, tok/s (against UD-IQ4_XS's 198) | against the lab's reference of the file as stored: picks of 1,840 that differ; KL |
|---|---|---|---|---|---|---|
| UD-Q3_K_XL | `qwen4-35b-q3kxl` | 19.4 (11.5) | 16.1 | 1.53e-2, 3.03e-2 | 194 (−2%) | every pick, KL −7.0e-10 |
| UD-Q2_K_XL | `qwen4-35b-q2kxl` | 16.2 (11.5) | 13.3 | 2.93e-2, 5.58e-2 | 204 (+3%) | 167; 2.7e-4 |
| UD-IQ2_XXS | `qwen4-35b-iq2xxs` | 11.9 (11.5) | 9.3 | 6.78e-2, 1.12e-1 | 222 (+12%) | 282; 6.2e-4 |
| GSQ-RCO Q4_K_S (4.5 bits) | `qwen4-35b-gsq-q4ks` | 20.9 (21.8) | 16.9 | 1.55e-2, 3.66e-2 | 197 (0%) | 182; 2.3e-4 |
| GSQ-RCO Q3_K_XL (4.0) | `qwen4-35b-gsq-q3kxl` | 18.8 (21.8) | 14.8 | 2.14e-2, 2.54e-2 | 205 (+4%) | 242; 6.3e-4 |
| GSQ-RCO Q3_K (3.5), its makers' recommended | `qwen4-35b-gsq-q3k` | 16.6 (21.8) | 12.6 | 5.16e-2, 3.66e-2 | 208 (+5%) | 190; 2.6e-3 |
| GSQ-RCO Q3_K_XXS (3.0) | `qwen4-35b-gsq-q3kxxs` | 14.5 (21.8) | 10.6 | 9.02e-2, 1.13e-1 | 224 (+13%) | 102; 1.9e-3 |
| GSQ-RCO IQ3_S (3.5) | `qwen4-35b-gsq-iq3s` | 16.6 (21.8) | 13.1 | 3.21e-2, 2.80e-2 | 194 (−2%) | 328; 5.4e-4 |
| GSQ-RCO IQ3_XXS (3.25) | `qwen4-35b-gsq-iq3xxs` | 15.5 (21.8) | 12.1 | 3.84e-2, 4.05e-2 | 200 (+1%) | 365; 1.5e-3 |
| GSQ-RCO Q2_K_XL (3.0) | `qwen4-35b-gsq-q2kxl` | 14.5 (21.8) | 11.1 | 5.73e-2, 6.06e-2 | 202 (+2%) | 212; 1.7e-3 |
| GSQ-RCO IQ2_S (2.75) | `qwen4-35b-gsq-iq2s` | 13.4 (21.8) | 10.1 | 1.06e-1, 9.24e-2 | 218 (+10%) | 275; 7.4e-4 |

- **The second parts.** unsloth's three have UD-IQ4_XS's n-gram table. A GSQ-RCO build's is the table its repository
  keeps once for every build, in Q8_0 (`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`): the 8-bit file's second part byte for
  byte, which the app links where that file is here and which goes under the build's name with `-00002-of-00002`. Its
  makers measured with their table in BF16 (41 GB), which the engine does not read.
- **The distance and the speed**: as the first table's, the speed on 2026-12-20, every file writing UD-IQ4_XS's kept
  reply of 600 tokens after the code prompt with the head's 4-bit copy, one run in each of two orders. On an RX 7900 GRE
  with 16 GB these files write about as fast as UD-IQ4_XS, whose experts VRAM and RAM hold too; what they are for is
  a PC where they do not. Measure's read of 16,384 tokens: 1,896 tok/s on GSQ-RCO Q3_K, 1,903 on UD-Q3_K_XL and 1,836 on
  GSQ-RCO IQ2_S for UD-IQ4_XS's 1,902.
- **Their makers' figures.** ISTA-DASLab report the GSQ-RCO builds against the model at full precision on tasks:
  Q3_K at 99.8% of its average over AIME25, GPQA-Diamond, LiveCodeBench v6 and DeepSWE 1.1, Q3_K_XXS at 96.9%; IQ3_XXS at
  100.2% and IQ2_S at 95.3% with Terminal-Bench 2.1 too. By the KL from the 8-bit file on two replies of 250 tokens,
  unsloth's files are nearer than the GSQ-RCO builds of their size. Neither is an answer to a task, and none was
  run here.

**How the engine reads them.** Each of the ten packings is a decode step of the kernels the K-quants have, on the CPU
(AVX-512, AVX2 and one weight at a time give the same bits) and on the GPU, where the IQ packings' lookup tables are
constants of the kernel's text; each weight is ggml's f32 value, held to ggml's own C decoders to the bit on real rows
of all eleven files. In VRAM a matrix takes the bytes it takes in the file, but for Q3_K and IQ3_S (112 bytes a block
for 110), and each layer's experts sit in slots of their own size. A long piece's experts are computed by expert in
the shape a tune finds for UD-IQ4_XS on AMD's cards, since the card's matrix units have codes for the 4- to 6-bit
packings alone; on another maker's card they take the kernels as built, or a tune's.

**Exact to each file.** A step and a batch give the same bits on every one of them, and each is the lab's reference
of its own weights, as the six files above: every pick the lab's, a KL of about 1e-9. The fixed weights these files
hold outside Q8_0 have products in their own packings: a GSQ-RCO build's attn_k, attn_v, ssm_beta_alpha and output
mixer (BF16), an IQ build's attn_q, attn_output and ssm_out too (K-quants by layer), UD-Q2_K_XL's shared expert
(Q5_K), UD-IQ2_XXS's attention (Q6_K). Until 2026-12-20 the load computed them in Q8_0 (102 to 365 of 1,840 picks
apart); the products cost 1 to 2% of the speed written ([results/quants.md](../results/quants.md), "The fixed weights
in their files' packings"), and `KEYHOLE_FIT_Q8=1` brings the repack back, to compare.

**RAM.** A slot of RAM holds the largest expert of any layer, and these files' layers differ by half their bytes:
GSQ-RCO Q3_K's 12.8 GB of experts would take 19.5 GB in such slots. A start can ask the engine to keep each expert in
RAM at its own size (`KEYHOLE_RAM_ROOMS=1`), which holds as many as fit whichever they are: 3,584 of GSQ-RCO Q3_K's
in 5 GB for 2,625, the same bits. The app and `keyhole-cli` ask for it where whole slots of the start's RAM would not
hold the experts VRAM lacks, and nowhere else, since the first read after a load is then 15 to 23% slower: GSQ-RCO
Q3_K fits a PC of 24 GB with an 8 GB card in 14 GB of RAM that way. `chat.sh` locks 16 GB for each of these words.

## Not checked

The files with packings under 4 bits: on another card than an RX 7900 GRE, on Linux, on a PC that needs their RAM kept
at each expert's own size, with never waiting, and on any task
([results/quants.md](../results/quants.md), "The files with packings under 4 bits", has their list). For the six files
above: the head against the lab's on these files (the indexer at a budget of 8 and going back to a checkpoint were run on
each of them, with and without the old keys in RAM: [results/kv-ram.md](../results/kv-ram.md), "The gates"); answers
to tasks; never waiting's distance from exact on them (at these amounts of RAM it stands in for no expert);
UD-Q8_K_XL; llama.cpp on any of them but UD-IQ4_XS ([results/vs-llamacpp.md](../results/vs-llamacpp.md)); the gates at
a long context. [results/quants.md](../results/quants.md), "Not checked", has the full list.
