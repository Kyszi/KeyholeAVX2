# unsloth's GGUF files of Qwen4-35B-A3B

The engine runs the files most people download of Qwen4-35B-A3B ([qwen4-35b.md](qwen4-35b.md)): unsloth's "UD"
quantizations, whose tensors are in ggml's K-quants and IQ4_XS, of a packing that changes by tensor and by layer. It
computes each weight as ggml's f32 value, and its output is the lab's reference of the same file's weights, as for the
model's other files. This page says which files run, what they hold, how the engine reads them, how close each is to
the model's 8-bit file and how fast each is. The measurements and their commands are in
[results/quants.md](../results/quants.md); the files' bytes and SHA-256 in [results/models.md](../results/models.md).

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

## Not checked

The head against the lab's on these files (the indexer at a budget of 8 and going back to a checkpoint were run on
each of them, with and without the old keys in RAM: [results/kv-ram.md](../results/kv-ram.md), "The gates"); answers
to tasks; never waiting's distance from exact on them (at these amounts of RAM it stands in for no expert);
UD-Q8_K_XL; llama.cpp on any of them but UD-IQ4_XS ([results/vs-llamacpp.md](../results/vs-llamacpp.md)); the gates at
a long context. [results/quants.md](../results/quants.md), "Not checked", has the full list.
