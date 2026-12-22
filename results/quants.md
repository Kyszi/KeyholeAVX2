# unsloth's GGUF files of Qwen4-35B-A3B on the engine: the gate, the distance from the 8-bit file, the speeds

**Status:** measured on 2026-12-05, one rig job at a time on the PC of `rig.json`. The engine runs
the three files below exactly, and the three XL files of the last section, each against the lab's
f32 reference of its own weights; the files the engine ran before keep their gates' hashes. The
speeds are single runs of each file; no control was run. The last two sections' speeds are like
for like (every file writing the same tokens) and supersede the comparison of "Speeds"; the last
section's, of a later sitting, supersede the one before it. The section "Ten low-bit packings against
ggml's own decoders" (2026-12-20) is the lab's alone: its decoders of the two- and three-bit files'
packings, checked against ggml's C code, with no engine run. The section "The files with packings under 4
bits" (2026-12-20) is the engine on eleven such files: three more of unsloth's and ISTA-DASLab's GSQ-RCO builds. The
last, "Two more distances from the 8-bit file, and the loads against the catalog" (2026-12-21), measures the
uncensored copy and Flash-Next against their own 8-bit files, and each start's load against the count of experts in
VRAM that the app's catalog reckons from.
[docs/quants.md](../docs/quants.md) says what the files hold and how the engine reads them.

Variables as in [README.md](README.md), and:

```
U=$MAIN/models/Qwen4-35B-A3B-UD-GGUF
MU4=$U/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
MU5=$U/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
MUX=$U/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
MQ4E=$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf   # results/qwen4-35b.md, "The experts in 4 bits"
HEAD4Q=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf                           # the head's 4-bit copy, the same
CQ=$C/quants
```

## The files

`unsloth/Qwen4-35B-A3B-GGUF` at revision `85a51187d937d87d799be9a10fa30732ee31432c`, the hub's
SHA-256 of each file checked at the download:

| file | bytes | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` |
| `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf` | 27,017,822,816 | `413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e` |
| `Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf` | 15,360,344,256 | `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | the UD-Q4_K_M file's second part, byte for byte | |

Each second part is the n-gram table alone (`per_layer_token_embd`, IQ4_NL in UD-Q4_K_M and
UD-IQ4_XS, Q5_1 in UD-Q5_K_M). What each first part holds, by the headers (block 40 is the drafting
layer, which the engine takes from the head's own file):

| | UD-Q4_K_M | UD-Q5_K_M | UD-IQ4_XS |
|---|---|---|---|
| experts' gate and up | IQ4_XS in layers 0 to 7, Q4_K in 8 to 31, Q5_K in 32 to 39 | Q5_K | IQ4_XS |
| experts' down | Q5_K in layers 0 to 31, Q6_K in 32 to 39 | Q6_K | Q4_K |
| an expert | 1,835,008, 1,900,544 and 2,301,952 bytes by layer | 2,301,952 | 1,703,936 |
| attn_qkv_gate | Q8_0 | Q6_K | Q5_K |
| hc_attn_up, hc_ffn_up | Q8_0 | Q8_0 | Q6_K |
| output | Q8_0 | Q8_0 | Q6_K |
| token_embd | Q5_K | Q5_K | Q5_K |
| ple_key, ple_value | BF16 | BF16 | BF16 |
| every other matrix | Q8_0, as the 8-bit file | the same | the same |

(The 8-bit file's expert is 3,342,336 bytes, the IQ4_NL-experts file's 1,769,472.)

## The decoders against the lab and against the 8-bit file

The two new packings, Q5_K and IQ4_XS, are decode steps on the K-quant kernels' skeletons
(`engine/src/kquants.rs`, `kquant_kernels.rs`) and numpy transliterations of ggml-quants.c in
`lab/kquants.py`; Q5_1 (the 5-bit file's n-gram rows) is `cpu::q5_1_row` and a branch of
`lab/qwen4.py`'s `decode`. Each weight is ggml's f32 value, exactly.

```
$PYCPU -I lab/kquants.py fixture $MU4 $CQ/q4km/fixture.bin          # and $MUX $CQ/iq4xs/fixture.bin
KEYHOLE_KQ_FIXTURE=$CQ/q4km/fixture.bin cargo test --release --offline --manifest-path engine/Cargo.toml kquant -- --nocapture
$PYCPU -I lab/qquants.py $MU4 $MQ4                                   # and $MU5, $MUX
```

- **Against the lab, to the bit**: the fixtures' real rows of every packing (UD-Q4_K_M: 10
  matrices, 384 rows; UD-IQ4_XS: 10, 336), the engine's weights the lab's bits; the CPU's fast
  kernel its scalar reference's bits; the GPU's step product within 1e-5 of the CPU's and of the
  lab's f64 product. The CPU's product is 0.7e-8 to 2.4e-8 of its row's sum of |w x| from the f64
  one, for each packing alike. `fixture.bin`: 2,685,852 bytes, `229a8c63...`; and 2,240,124,
  `d73ac11b...`.
- **Against the 8-bit file's weights** (`lab/qquants.py`, a reading of the same weights through
  Q8_0's decoder, which is not theirs): each tensor decoded from either file is the same matrix
  within the coarser packing's rounding, |a - b| / |b|: Q6_K 0.019 to 0.028, Q5_K 0.037 to 0.042,
  Q5_1 0.038, Q4_K 0.076 to 0.080, IQ4_XS 0.085 to 0.086, IQ4_NL 0.076, BF16 0.005. The largest block of 32
  is at most 0.45 of its row's size off, 0.16 of its own; a misread scale or code bit would put
  whole blocks far off. Left out of the blocks: 11 of the embedding's 512 rows compared, the
  reserved tokens at the vocabulary's end, some 1e-6 a weight, where Q5_K's fp16 d rounds to 0.

## The gate

The lab's reference over each file's own weights, the 46-token prose prompt of Flash-Next's gate
(a rig job each: 71, 93 and 69 s), then the engine against it:

```
$PYCPU -I lab/qwen4.py run $MU4 engine/fixtures/qwen-ref-prose-tokens.json STATE 160
$PYCPU -I lab/qwen4.py model-check STATE $CQ/q4km/model-check-prose.bin            # and q5km, iq4xs
$E verify $MU4 $C4/warm-wiki-300.bin $CQ/q4km/model-check-prose.bin --vram-gb 9 --still [--batch N]
$PYCPU -I lab/qwen4.py expert-check $MU4 $CQ/q4km/expert-check-L.bin L 7           # L = 5, 20, 35
$E check $MU4 $CQ/q4km/expert-check-L.bin
```

| file in `$CQ` | bytes | SHA-256 |
|---|---|---|
| `q4km/model-check-prose.bin` | 75,867,088 | `f3dbf976cbc4179ed7672d02533e21ac84c2370d312cee0d5ebf888a2bbb348c` |
| `q5km/model-check-prose.bin` | 75,867,088 | `772ca04e81943215cb85f611659f783f499f6842d159191b67afbd060cc3996e` |
| `iq4xs/model-check-prose.bin` | 75,867,088 | `e37470bcb2ddeb3faef6cace10a9c1200b7fbf1a65667083ee27235fa936a0dd` |
| `q4km/expert-check-5.bin`, `-20`, `-35` | 16,392 each | `3c6627c7...`, `fe8425bf...`, `b3fe2e62...` |

On one build, with `main` at `1a36efd` (the runs with experts moving also after the change of "A
pass's moves" below, which nothing else here reaches):

| check | result | hash |
|---|---|---|
| UD-Q4_K_M, a step at a time and `--batch 46` (on an earlier build also 3 and 8) | all 1,840 picks of 8 the lab's; the same most likely token at 46 of 46; KL −6.7e-10; h′ within 1.2e-5 of its size; 3,909 experts in VRAM | `60a33d67c58763ac` |
| the same without `--still` (88 experts moved) | the same picks, tokens and KL; h′ within 3.1e-6 | `21dc5e3f7572de96`; since the moves arrive late (2026-12-06, `results/qwen4-35b.md`) 306 experts move and the hash is `1473da52e9df4fdb`, the same picks and KL; `KEYHOLE_LATE=0` gives the line as it was |
| `--batch 46 --long 1 --scratch-from 1` (every expert on the GPU by expert, RAM's through the scratch) | the same picks, tokens and KL; h′ within 5.1e-6 | `df8e07a8ebf5956c`; the same command on UD-Q4_K_XL `c09200d20c5c058d` and on UD-IQ4_XS `891f4e9347a00485` (2026-12-06, all picks the lab's) |
| UD-Q5_K_M, a step and `--batch 46` (on an earlier build also 4) | all 1,840 picks; 46 of 46; KL −2.2e-10; h′ within 3.0e-5 | `bca5f6ec7b18dfa3` |
| UD-IQ4_XS, a step and `--batch 46` (on an earlier build also 4) | all 1,840 picks; 46 of 46; KL −1.0e-9; h′ within 1.9e-6; 5,281 experts in VRAM | `ccedd55e2892fec9` |
| one expert of UD-Q4_K_M on the CPU: layers 5 (IQ4_XS, Q5_K), 20 (Q4_K, Q5_K), 35 (Q5_K, Q6_K) | 7.15e-7, 7.71e-7, 7.86e-7 of the largest output from the lab's | |

Exact with the drafting head (its 4-bit copy, the speed runs below) and never waiting
(`--no-wait 0`, with the head: 131.74 tok/s on the code prompt on an earlier build, nothing stood in
for, as VRAM and RAM hold every expert) load and write.

**h′ against the lab.** On UD-Q4_K_M and UD-Q5_K_M a step's h′ is up to 1.2e-5 and 3.0e-5 of its
size from the lab's, at token 41 and layer 30, where the 8-bit file's and the IQ4_NL-experts
file's are 1.6e-6 and 1.7e-6 and UD-IQ4_XS's 1.9e-6. It falls to 3.1e-6 with the experts moving
(more of them on the GPU) and is 5.1e-6 with all of them on the GPU. The CPU's products are no
further from the f64 product for Q5_K than for the other packings (above), so this was not
explained; the picks, the tokens and the KL are the lab's.

**The files the engine ran before**, the same build (with experts moving after that change too):
Flash-Next's `verify` `f6619eb5c28cdb77` a
step and as a batch of 46, `17824bbef4fa73ec` with experts moving, the budget of 8
`0887f49479e0968f`, `back` "the same bits at 9 of 9 rows" `2ccb92608d152a86`; Qwen4-35B-A3B's 8-bit
file `c01cb1a95f03ab1d` a step and as a batch, `29eeef05169b0f04` moving; its IQ4_NL-experts file
`7b1ae35bde8da98a`. The unit tests: 152 passed; with each fixture the 13 named `kquant`;
`kbench rewrites`: "the same bits"; `lab/qwen4.py selfcheck` passes.

## How far from the 8-bit file

As `results/qwen4-35b.md` measures the IQ4_NL-experts file: the 8-bit file's exact run kept, 250
tokens after the code prompt and after the prose prompt, the most likely token, no head, and each
file following it. The IQ4_NL-experts file again beside them, as the control of the same kept runs:

```
$E run $MQ4 engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --save KEPT.bin
$E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --follow KEPT.bin
```

(and `engine/fixtures/qwen-ref-prose-tokens.bin` for prose)

| file | experts' bytes | code: the same most likely token, KL | prose |
|---|---|---|---|
| IQ4_NL experts (the control) | 18.1 GB | 240 of 249 (96.4%), 1.37e-2 | 243 (97.6%), 3.86e-2 |
| UD-IQ4_XS | 17.4 GB | 240 (96.4%), 1.77e-2 | 242 (97.2%), 3.64e-2 |
| UD-Q4_K_M | 20.2 GB | 239 (96.0%), 1.20e-2 | 241 (96.8%), 3.41e-2 |
| UD-Q5_K_M | 23.6 GB | 243 (97.6%), 5.90e-3 | 242 (97.2%), 2.01e-2 |

UD-Q4_K_M is a little closer to the 8-bit file than the IQ4_NL-experts file by the KL (12% on
both texts), UD-Q5_K_M half as far, and UD-IQ4_XS about as far (29% further on code, 6% nearer on
prose). The shares of the same token move by a token or two in 249
and tell them apart less. The control's own record (`results/qwen4-35b.md`) has 96.8% and 1.68e-2
on code: the 8-bit file's kept code run differs from that day's.

## Speeds

The 4-bit-experts word's settings (`results/qwen4-35b.md`; exact, the head's 4-bit copy, a
checking run in one piece, the head's list), 600 tokens, the most likely token, one run each:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 32768 --ram-gb 16 --batch 1024 --head $HEAD4Q
```

After the code prompt (`$C/qwen-engine/code.bin`, 1,354 tokens):

| file | experts in VRAM | read, tok/s | written, tok/s | tokens a pass | VRAM's share of the written picks | ms a pass of 1, 2, 3, 4 positions |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,688 | 532.40 | 138.02 | 2.11 | 88.9% | 12.2, 14.7, 17.1, 19.1 |
| UD-Q4_K_M | 4,372 | 484.55 | 138.18 | 2.47 | 84.0% | 13.5, 15.7, 19.1, 20.7 |
| UD-Q5_K_M | 4,452 | 485.71 | 134.88 | 2.12 | 91.8% | 12.5, 14.8, 17.7, 20.5 |
| UD-IQ4_XS | 6,159 | 519.19 | 140.18 | 2.11 | 92.6% | 11.7, 14.5, 17.4, 18.4 |

After the session-like prompt (`$C/qwen-keep/chat.bin`, 10,000 tokens):

| file | experts in VRAM | read, tok/s | written, tok/s | tokens a pass | VRAM's share | ms a pass of 1, 2, 3 positions |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,688 | 671.66 | 120.91 | 1.68 | 91.3% | 11.5, 14.2, 17.2 |
| UD-Q4_K_M | 4,374 | 639.75 | 140.24 | 2.41 | 83.1% | 12.4, 16.0, 19.1 |

Each file writes its own text, and how often the head's drafts are kept follows the text: UD-Q4_K_M's
replies kept more (2.41 and 2.47 tokens a pass for 1.68 and 2.11), so its tok/s is the IQ4_NL file's
or more although its passes cost more. With the IQ4_NL file's passes (the same number of each
length) at each file's costs, the code reply would be written at 125.6 tok/s by UD-Q4_K_M, 133.6 by
UD-Q5_K_M and 137.9 by UD-IQ4_XS for 136.4 by the IQ4_NL file, and the session-like reply at about
109 by UD-Q4_K_M for 121: UD-Q4_K_M 8 to 10% slower for the same text, UD-Q5_K_M 2%, UD-IQ4_XS the
same.

**Where UD-Q4_K_M's time goes.** On the GPU its VRAM experts cost what IQ4_NL's do (2.7 and 2.9 us
a VRAM expert for 2.6 and 2.8, the experts 11% larger); its passes cost more because the CPU
computes more of the picks (16 to 17% for 9 to 11%) and each takes longer (32.9 and 33.4 us for
27.1 and 26.6: its experts are larger, and at RAM's rate, below). VRAM holds fewer of its experts
because they are larger on average (1.97 MB for 1.77) and because a slot of VRAM and of RAM holds
the largest expert of any layer (2.30 MB): 17 to 20% of the room in a slot of layers 0 to 31 is
unused. What slots of each layer's size would give, measured on the IQ4_NL file at the two numbers
(the code prompt, `--vram-gb 7.736` and `9.024`): 4,371 experts in VRAM wrote 132.15 tok/s and
5,099 wrote 135.14, both 2.05 tokens a pass, passes 0.2 to 0.6 ms cheaper: some 2%. Not built: VRAM's
slots are one size in every shared buffer, and the keys' room (`first`) is counted in that size.

**The CPU's experts at RAM's rate** (`kbench kq $MU4 2 250 1`, 1,045 to 1,082 experts of a kind in
2 GB of locked RAM, calls of 1 to 10 at random, a call's cost and an expert's fitted):

| gate and up, down | an expert's bytes | a plain read of them on 12 threads | us an expert, 3 fits |
|---|---|---|---|
| IQ4_XS, Q5_K | 1,835,008 | 66.7 GB/s: 27.5 us | 26.3, 26.4, 26.7 |
| Q4_K, Q5_K | 1,900,544 | 66.6 GB/s: 28.5 us | 28.3, 29.1, 28.5 |
| Q5_K, Q6_K | 2,301,952 | 66.6 GB/s: 34.6 us | 34.2, 34.4, 34.4 |

**A long piece's experts by expert** (`kbench kqmany $MU4 1024 5`, a layer's 256 experts in VRAM,
1,024 positions of 8 picks, 8,192 pairs; all the same bits): rows a half-workgroup by pairs a
column, 4x4 for the 4x8 the kernels had, ms a layer:

| gate and up, down | 4x8 | 4x4 | 8x4 | 2x8 | 2x4 | 1x8 |
|---|---|---|---|---|---|---|
| IQ4_XS, Q5_K | 11.63 | **9.79** | 9.97 | 18.19 | 19.27 | 36.72 |
| Q4_K, Q5_K | 9.19 | **7.78** | 10.70 | 11.20 | 12.59 | 20.70 |
| Q5_K, Q6_K | 9.41 | **8.58** | 10.14 | 11.22 | 13.34 | 21.77 |

In the engine, reading the session-like prompt: 6.7 to 6.8 ms a layer of a piece of 1,024, 0.98 us
a pair, for 7.6 to 8.0 and 1.11 with 4x8 (the IQ4_NL file's kernel: 5.3 to 5.5 and 0.71). The prompt
read at 639.75 tok/s for 631.92. The `--long 1` gate's hash is the same with either shape.

**A pass's moves.** A pass's experts that move into VRAM were packed while the moves were planned
when they are K-quants, on the way of the first draft step: on UD-Q4_K_M's code reply planning took
0.58 ms a pass and drafting 0.68, 1.21, 1.75 and 1.84 ms a pass of 1 to 4 positions (the IQ4_NL
file: 0.18; 0.55, 0.87, 1.24, 1.27). Packed on the packer's thread as IQ4_NL's are: 0.16 ms, and
0.68, 0.91, 1.28, 1.29; the same 600 tokens, at 138.18 tok/s for 136.92.

## The XL files, and every file like for like (2026-12-05, later)

Three more of the same repository's files, each second part a hard link to a file already there
with the same hub hash:

| file | bytes | SHA-256 | its second part |
|---|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` | UD-Q4_K_M's (the n-gram table in IQ4_NL) |
| `Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf` | 27,838,636,640 | `763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a` | UD-Q5_K_M's (Q5_1) |
| `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | 30,450,999,392 | `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d` | the 8-bit file's (Q8_0) |

| | UD-Q4_K_XL | UD-Q5_K_XL | UD-Q6_K_XL |
|---|---|---|---|
| experts' gate and up | Q4_K in layers 0 to 23, Q5_K in 24 to 39 | Q5_K in 0 to 31, Q6_K in 32 to 39 | Q6_K |
| experts' down | Q5_K in 0 to 15, Q6_K in 16 to 39 | Q6_K | Q6_K |
| an expert | 1,900,544, 2,039,808 and 2,301,952 bytes by layer | 2,301,952 and 2,580,480 | 2,580,480 |
| output | Q6_K | Q8_0 | Q8_0 |
| token_embd | IQ4_NL | Q6_K | Q8_0 |
| every other matrix | Q8_0 but ple_key and ple_value (BF16), as UD-Q4_K_M | the same | the same |

What was new to the engine: the embedding's rows in IQ4_NL (the load keeps the embedding's ggml
type and decodes its rows by it), and experts with Q6_K gate and up, which the kernels computed
already (the CPU's and the GPU's experts tests now hold them too).

**Room.** A slot of RAM holds the largest expert of any layer: 2,314,240 bytes for UD-Q4_K_XL,
2,592,768 for the other two (whole pages a matrix). At the 4-bit word's settings (a context of
32,768, the head's 4-bit copy, 1.2 GB left to other programs) VRAM holds 4,411 of UD-Q4_K_XL's
experts and 3,885 of the others'; 16 GB of RAM holds 6,913 and 6,171 more, so UD-Q4_K_XL's 10,240
all fit and the other two's fit but some 180. 17 GB holds 6,556 of the 2.58 MB slots (10,441 with
VRAM's), which is every expert; the 10,240 experts of UD-Q6_K_XL alone take 26.4 GB, more than the
24 GB the 8-bit words lock of the PC's 32. Measured, the code reply below at 16 GB and at 17 GB:
UD-Q5_K_XL 101.25 and 101.57 tok/s, UD-Q6_K_XL 103.65 and 103.87, the drive 0.3 and 0.2% of the
written picks either way (experts the warm-up never used, read once).

**The gate**, as above (`lab/qwen4.py run`, 95, 100 and 96 s; `verify --vram-gb 9 --still`, a step
and `--batch 46`; one expert of the layer named):

| file | picks, top token, KL | h′ within | hash | one expert |
|---|---|---|---|---|
| UD-Q4_K_XL | 1,840 of 1,840, 46 of 46, 3.2e-11 | 1.8e-6 | `381635b3faf68f69` (3,909 experts in VRAM) | layer 20 (Q4_K, Q6_K): 8.12e-7 |
| UD-Q5_K_XL | the same, 1.9e-9 | 1.8e-6 | `5cf04e8ebdc5db2d` (3,487) | layer 35 (Q6_K, Q6_K): 8.79e-7 |
| UD-Q6_K_XL | the same, 6.9e-10 | 1.8e-6 | `0327825f23a1ce3d` (3,487) | layer 5 (Q6_K, Q6_K): 4.91e-7 |

`$CQ/q4kxl`, `q5kxl`, `q6kxl` hold the check files (75,867,088 bytes each) and the experts'.
`lab/qquants.py` against the 8-bit file: each packing within its rounding as before (Q6_K 0.019 to
0.021, Q5_K 0.038 to 0.041, Q4_K 0.080 to 0.082, Q5_1 0.038, IQ4_NL 0.076 and the embedding's
0.078, BF16 0.005; the largest block 0.57 of its row's size off in the IQ4_NL embedding, 0.15 of
its own). On the same build the files the engine ran before keep their hashes: Flash-Next's
`f6619eb5c28cdb77` a step and as a batch, the 8-bit 35B's `c01cb1a95f03ab1d`, the IQ4_NL-experts
35B's `7b1ae35bde8da98a`, and the three files above `60a33d67c58763ac`, `bca5f6ec7b18dfa3`,
`ccedd55e2892fec9`; the unit tests 152 passed. With `main` at `64223f8` (the router's picks of the
fifteenth kernel pass) merged too: Flash-Next's `f6619eb5c28cdb77` as a batch, the IQ4_NL-experts
file's `7b1ae35bde8da98a`, the XL files' three hashes, and the unit tests again; the speeds below
were not measured again there.

**How far from the 8-bit file**, the same kept runs as above:

| file | code: the same most likely token, KL | prose |
|---|---|---|
| UD-Q4_K_XL | 241 of 249 (96.8%), 9.44e-3 | 244 (98.0%), 2.73e-2 |
| UD-Q5_K_XL | 243 (97.6%), 4.70e-3 | 245 (98.4%), 1.16e-2 |
| UD-Q6_K_XL | 242 (97.2%), 5.38e-3 | 247 (99.2%), 6.23e-3 |

Each XL file is nearer than the file of its name without XL (UD-Q4_K_M 1.20e-2 and 3.41e-2, UD-Q5_K_M
5.90e-3 and 2.01e-2), and UD-Q6_K_XL, whose fixed weights are the 8-bit file's, the nearest on prose.

**Like for like.** The speeds above are each file's own reply. Here every file writes the same 600
tokens: the IQ4_NL-experts file's reply after the code prompt and after the session-like prompt,
kept (`--save`), and each file following it (`--follow`) with the head and the 4-bit word's
settings, its drafts kept while they are the kept tokens. Every run keeps every token's logits for
the comparison, which costs some 10% of the speed of a run that does not, the same for every file.
After `main` at `02337af` (the write-backs and the delta rule of that day's kernels):

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 32768 --ram-gb 16 --batch 1024 --head $HEAD4Q --follow KEPT.bin
```

The code reply (2.11 to 2.16 tokens a pass for every file):

| file | experts in VRAM | written, tok/s | against the IQ4_NL file | VRAM's share of the written picks | ms a pass of 1, 2, 3, 4 positions | the CPU's experts, us each |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,666 | 128.34 | | 88.8% | 12.9, 15.6, 19.3, 20.1 | 28.8 |
| UD-IQ4_XS | 6,138 | 127.03 | −1% | 90.8% | 12.5, 15.4, 20.4, 20.4 | 30.8 |
| UD-Q4_K_M | 4,358 | 111.85 | −13% | 81.5% | 14.6, 17.8, 22.4, 23.4 | 35.8 |
| UD-Q5_K_M | 4,436 | 107.19 | −16% | 82.6% | 15.1, 18.4, 23.5, 26.0 | 40.8 |
| UD-Q4_K_XL | 4,411 | 102.63 | −20% | 82.2% | 14.6, 19.0, 25.4, 29.3 | 31.4 |
| UD-Q5_K_XL | 3,885 | 101.25 | −21% | 79.1% | 15.9, 19.3, 25.6, 26.2 | 40.9 |
| UD-Q6_K_XL | 3,885 | 103.65 | −19% | 79.0% | 15.7, 19.3, 24.1, 27.2 | 43.0 |

The session-like reply (1.74 to 1.76 tokens a pass): the IQ4_NL file 114.28 tok/s (passes 12.4,
16.1, 17.9 ms), UD-Q4_K_M 103.04 (−10%; 13.7, 17.7, 21.0), UD-Q4_K_XL 103.56 (−9%; 13.6, 17.7,
20.2). It read the 10,000-token prompt at 802.80, 755.73 and 763.09 tok/s.

**Where the K-quant files lose.** On the GPU's clock their passes cost what the IQ4_NL file's do;
the difference is the CPU's experts, which the GPU waits for: more picks fall to the CPU (VRAM holds
fewer and larger experts, in slots of the largest), and each costs more in a pass of several
positions, where an expert is computed for two to four inputs at once. Calls of 1 to 10 experts of
each kind at random in 1.5 to 2 GB of locked RAM, an expert's cost fitted three times: one input on
UD-Q4_K_M's file (`kbench kq $MU4 2 250 1`, above), three on UD-Q4_K_XL's (`kbench kq FILE 1.5 250
3`); the IQ4_NL file through the engine's own call (`kbench experts $MQ4E 2 250 1`, and `3`):

| gate and up, down | bytes | one input, us | three inputs, us | a plain read of the bytes, us |
|---|---|---|---|---|
| IQ4_NL | 1,769,472 | 25.4 to 27.5 | 30.1 to 32.1 | |
| Q4_K, Q5_K | 1,900,544 | 28.3 to 29.1 | 33.9 to 41.8 | 29.4 |
| Q4_K, Q6_K | 2,039,808 | | 44.6 to 46.3 | 31.4 |
| Q5_K, Q6_K | 2,301,952 | 34.2 to 34.4 | 46.3 to 47.3 | 35.5 |

So with three inputs the K-quants' CPU kernel is 11 to 27% slower per byte than IQ4_NL's (Q6_K's
down the most), where with one it reads at RAM's rate. The cause given here then, that decoding a
Q6_K block takes more instructions, was a guess; the next section measures the kernel itself, and
finds that most of what the K-quant files lose is elsewhere.

## The CPU's experts of several inputs, and an AVX2 path (2026-12-05, evening)

With `main` at `076baf4` merged. Two changes to the K-quants' CPU kernel (`kquants.rs`), each
keeping every product's bits (the unit tests against the scalar reference; the six files' gates
keep their hashes, a step and as a batch, and one expert of each kind its difference from the
lab's):

- **Rows side by side**: 4 rows at once for one input and 2 for two to four, each block of a row
  decoded once and each piece of an input loaded once for those rows; each of a row's 16 partial
  sums is still its own chain of fused multiply-adds in the same order. R rows read side by side are
  R streams, which the CPU's own prefetching did not follow: without asking for the next R rows'
  bytes ahead (a block of each a step) the experts from RAM were up to a third slower than one row
  at a time. Down's tasks take rows in fours. `KEYHOLE_KQ_ROWS=1` takes one row at a time.
- **Lookups**: Q4_K's and IQ4_XS's weights come out of a lookup in each sub-block's 16 values,
  made once by the fused multiply-subtract (Q4_K) or the product (IQ4_XS) that made each weight
  before, so the same values.

**The kernel in the core's cache** (`kbench kqcore FILE`: the first 64 rows of a layer's gate and
256 of its down, of each packing the file's experts have, through `gemv_many` for 1, 2, 3, 4 and 8
inputs; the best of 5 runs of 2,000 products, on one core's first thread and then on both of its
threads; GB/s of weights). The kernel as merged (`09d4719`) and now, back to back, on UD-Q4_K_XL's,
UD-Q6_K_XL's and UD-IQ4_XS's matrices:

| matrix | | 1 input | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|---|
| Q4_K gate | as merged | 7.9, 9.1 | 7.2, 8.9 | 7.0, 6.2 | 4.6, 4.8 | 2.1, 2.1 |
| | now | 11.7, 12.3 | 9.6, 9.9 | 8.1, 8.5 | 6.6, 7.0 | 2.4, 2.2 |
| Q5_K gate | as merged | 10.0, 9.5 | 8.8, 9.2 | 7.6, 7.5 | 6.7, 5.9 | 2.5, 2.3 |
| | now | 9.9, 10.7 | 9.3, 9.5 | 8.0, 8.5 | 6.8, 7.2 | 2.5, 2.3 |
| Q6_K gate | as merged | 10.2, 13.1 | 10.2, 11.4 | 9.1, 8.9 | 8.4, 7.1 | 3.5, 3.2 |
| | now | 11.0, 13.4 | 10.7, 10.3 | 9.9, 9.6 | 8.5, 9.1 | 3.4, 3.1 |
| IQ4_XS gate | as merged | 9.9, 11.7 | 8.8, 9.5 | 6.9, 5.8 | 4.6, 4.3 | 2.0, 2.0 |
| | now | 10.8, 11.2 | 9.2, 9.2 | 7.5, 7.8 | 5.8, 6.5 | 2.3, 2.1 |
| Q4_K down | as merged | 9.6, 8.9 | 6.8, 8.9 | 7.0, 7.4 | 5.6, 6.4 | 3.6, 3.0 |
| | now | 11.1, 11.9 | 9.0, 9.7 | 6.6, 8.2 | 6.4, 7.0 | 3.2, 3.4 |
| Q5_K down | as merged | 9.9, 9.3 | 8.5, 9.3 | 7.0, 8.1 | 6.6, 7.2 | 4.3, 3.6 |
| | now | 10.0, 10.6 | 9.0, 9.0 | 7.8, 8.1 | 6.8, 7.1 | 4.3, 4.5 |
| Q6_K down (UD-Q4_K_XL's layer 16) | as merged | 11.3, 12.7 | 9.6, 10.5 | 8.1, 9.4 | 7.5, 8.7 | 5.1, 5.1 |
| | now | 11.5, 13.1 | 10.5, 10.0 | 9.3, 10.1 | 8.0, 8.5 | 5.2, 4.4 |
| IQ4_NL gate (the 4-bit-experts file's kernel, not changed; an earlier run that day) | | 12.8, 15.0 | 10.8, 10.5 | 8.4, 6.7 | 6.4, 4.8 | 2.4, 2.2 |

Runs of one build differ by up to some 15%. To read RAM at its rate (66 GB/s on 12 threads) each of
the 8 cores must take some 8.3 GB/s: every kernel now has room for that in the cache with one and
two inputs, about that with three, and only Q6_K's (the fewest weights a byte) with four; IQ4_NL's
falls short from three inputs. The change raised Q4_K's one-input rate the most (the lookups, 35 to
48%) and the rates of two to four inputs by 0 to 40%.

**From RAM** (`kbench kq FILE 3 250 N`: 3 GB of a kind's experts in locked RAM, calls of 1 to 10 at
random, an expert's cost fitted three times; the median of the three, us an expert; the two builds
back to back):

| file, gate and up and down | a plain read | 1 input: as merged, now | 2 | 3 | 4 |
|---|---|---|---|---|---|
| UD-Q4_K_XL, Q4_K and Q5_K | 28.8 to 29.5 | 31.8, 29.8 | 30.8, 28.4 | 40.1, 37.0 | 40.1, 36.5 |
| UD-Q4_K_XL, Q4_K and Q6_K | 30.7 to 31.9 | 36.7, 34.1 | 37.3, 33.8 | 41.5, 38.1 | 52.3, 47.4 |
| UD-Q4_K_XL, Q5_K and Q6_K | 34.6 to 35.6 | 36.2, 36.8 | 40.4, 38.7 | 47.2, 43.9 | 57.0, 52.1 |
| UD-Q6_K_XL, Q6_K and Q6_K | 38.9 to 40.4 | 43.4, 42.2 | 44.3, 40.2 | 47.6, 42.9 | 52.6, 47.6 |
| UD-IQ4_XS, IQ4_XS and Q4_K | 25.8 to 26.4 | 26.7, 28.0 | 29.4, 28.6 | 33.8, 33.9 | 48.1, 39.4 |
| the IQ4_NL file (`kbench experts`, an earlier run that day) | | 24 to 26 | 23 to 25 | 27 to 31 | 35 to 39 |

So with one and two inputs the K-quants' experts now come from RAM within 0 to 10% of a plain read
of their bytes (as merged, up to 20%; UD-IQ4_XS's one-input 28.0 for 26.7 is within what repeats of
one build differ by, 24.8 to 25.4 in another run that day), with three 9 to 29% above it (IQ4_NL's
2 to 17%), and with four 20 to 53% (IQ4_NL's 32 to 47%): with three and four 0 to 18% sooner than
as merged.

**In the engine** the change is worth little. Like for like as in the section before (each file
writing the IQ4_NL file's kept code reply, with the head and the 4-bit word's settings), in one
sitting:

| file | experts in VRAM | written, tok/s | against the IQ4_NL file | VRAM's share of the written picks | ms a pass of 1, 2, 3, 4 positions | the CPU's experts, ms a written token |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,558 | 133.87 | | 88.3% | 12.5, 14.8, 18.5, 19.4 | 1.4 |
| UD-IQ4_XS | 6,024 | 134.91 | +1% | 90.2% | 11.8, 14.6, 19.0, 19.4 | 1.2 |
| UD-Q4_K_M | 4,276 | 118.21 | −12% | 81.0% | 13.8, 16.7, 21.0, 24.4 | 2.4 |
| UD-Q5_K_M | 4,355 | 114.99 | −14% | 82.1% | 14.1, 17.2, 21.8, 24.5 | 2.7 |
| UD-Q4_K_XL | 4,328 | 119.24 | −11% | 81.7% | 13.8, 16.5, 21.4, 22.2 | 2.4 |
| UD-Q5_K_XL | 3,811 | 106.47 | −20% | 78.6% | 15.5, 18.4, 24.0, 25.2 | 3.1 |
| UD-Q6_K_XL | 3,810 | 103.76 | −22% | 78.6% | 15.6, 19.2, 24.1, 27.3 | 3.2 |

In the same sitting, the engine with the kernel as merged: UD-Q4_K_XL 116.78 tok/s (the CPU's
experts 2.6 ms a written token), UD-Q4_K_M 119.01 (2.4); with `KEYHOLE_KQ_ROWS=1` (the lookups, one
row at a time): UD-Q4_K_M 119.43, UD-Q4_K_XL 119.76, UD-Q6_K_XL 105.22, the CPU's experts' times
the same as with rows side by side. So 2% on UD-Q4_K_XL, from the lookups (its layers with Q4_K
gate and up and a Q6_K down were the one group that did not read at RAM's rate with one input), and
nothing measurable on the others. A written token's CPU experts are mostly computed for one input:
an expert VRAM does not hold is seldom picked by two positions of one pass. The other differences
from the section before (UD-Q4_K_XL −20% there, −11% here) come from what else changed in between;
the IQ4_NL file itself wrote 128.34 tok/s there.

What still sets the K-quant files apart is how many picks fall to the CPU and the bytes of each:
VRAM holds fewer and larger experts (78.6 to 82.1% of the written picks in VRAM for 88.3%), and the
CPU's experts take 2.4 to 3.2 ms a written token for the IQ4_NL file's 1.4, at RAM's rate.

**Slots of each layer's size: not built.** VRAM holds each layer's experts in slots of its own, but
every slot, and the stride the kernels and the moves step by, is the largest expert's size
(`Store::expert_bytes`, in `room.rs`, `moves.rs`, `layout.rs` and `open.rs`), and the keys' room is
counted in slots of that size. Slots of each layer's size would hold 17% more of UD-Q4_K_M's
experts in the same bytes (1.97 MB on average for slots of 2.30), 10% more of UD-Q4_K_XL's (2.09
for 2.30) and 9% more of UD-Q5_K_XL's (2.36 for 2.58); the other three files' experts are of one
size. By the IQ4_NL file's measurement under "Speeds" (17% more experts in VRAM, 2.3% faster), that
is some 2% on UD-Q4_K_M and about 1.3% on the two XL files. It changes how VRAM's room is laid out
and lent to the keys, which other work on the keys' room changes at the same time.

### The AVX2 path

A CPU without AVX-512 computed the K-quant experts with the scalar reference. `kquants.rs` now has
a path on AVX2 with FMA and F16C: each of a row's 16 partial sums is the same lane's chain of fused
multiply-adds, in two vectors of 8, folded the same way, and every weight the same value (Q4_K's and
Q5_K's by the fused multiply-subtract, Q6_K's codes and IQ4_XS's levels as signed bytes, the levels
by a lookup of bytes), so its bits are the AVX-512 path's and the reference's. It takes two rows at
once for one input. `engine/src/simd.rs` picks the path, the best this CPU has, which
`KEYHOLE_SIMD=avx2` or `KEYHOLE_SIMD=scalar` lowers (the same switch picks `mxfp4.rs`'s and
`sampling.rs`'s paths).

- The unit tests take each path whatever the switch says (`the_fast_kernel_gives_the_reference_to_the_bit`;
  `a_batch_gives_each_vector_its_own_bits`, 1 to 8 vectors and 11, on 7 rows), and pass with
  `KEYHOLE_SIMD=avx2` and with `scalar` set; both fixtures' real blocks give the same bits on each
  (`real_blocks_of_the_file: 10 matrices, 384 rows` and `336 rows, the same bits as the reference
  and the lab's weights`).
- With `KEYHOLE_SIMD=avx2` the gates give the hashes they give on AVX-512: UD-Q4_K_M
  `60a33d67c58763ac` a step and as a batch, UD-Q5_K_M `bca5f6ec7b18dfa3` both, UD-IQ4_XS
  `ccedd55e2892fec9` both, UD-Q5_K_XL `5cf04e8ebdc5db2d` as a batch, UD-Q6_K_XL `0327825f23a1ce3d`
  both; `check` on UD-Q4_K_M's layers 5, 20 and 35, UD-Q5_K_XL's 35 and UD-Q6_K_XL's 5: 7.15e-7,
  7.71e-7, 7.86e-7, 8.79e-7 and 4.91e-7 of the largest output from the lab's, as on AVX-512.
- Its speed here, the path forced on this PC's Zen 4: in the core's cache (as above) Q4_K's gate 8.7
  and 9.3 GB/s with one input, 6.4 with two, 4.9 and 5.1 with three, 4.5 and 4.1 with four; Q6_K's
  gate 11.5 and 11.9, 10.7 and 10.3, 9.2 and 9.0, 6.1 and 6.9; IQ4_XS's 8.7 and 9.1, 7.9, 6.5 and 6.0,
  4.8 and 4.6. From RAM, UD-Q4_K_XL's three groups with one input 32.3, 32.8 and 35.6 us an expert
  for plain reads of 29.9, 31.5 and 34.7 (one row at a time: 36.1, 37.9 and 38.2); with two, 41.4,
  44.9 and 42.2.

On the same build the files the engine ran before keep their hashes (the IQ4_NL-experts 35B's
`7b1ae35bde8da98a`, Flash-Next's `f6619eb5c28cdb77`), and the unit tests: 152 passed.

## Slots of each layer's size: 5 to 9% on the files whose experts differ by layer (2026-12-06)

Every slot of VRAM was as large as the largest expert of any layer. UD-Q4_K_M's experts are 1.84,
1.90 and 2.30 MB by layer, so 17% of a slot of its layers 0 to 31 held nothing; UD-Q4_K_XL and
UD-Q5_K_XL are alike. Each shared buffer of VRAM now holds layers of one expert size, in slots of
that size (`engine/src/qwen4/layout.rs`: `slot_sizes`, `deal_by_size`), so the same bytes hold
more experts. The keys' room is still counted in slots of the largest expert, and a buffer's
first expert lies past it (`below`); the kernels step from an expert to the next by its layer's
slot (`quants.rs`, `EXPERT`; a batch's `units`), and the moves, the keys' room and the checkpoints
copy a slot of the layer's size. It applies where each size fills whole buffers and the batch's
rows are not lent (`KEYHOLE_LEND` keeps slots of the largest). A file with one expert size
(UD-Q5_K_M, UD-Q6_K_XL, UD-IQ4_XS, the IQ4_NL-experts file, Flash-Next) is laid out as before.
`KEYHOLE_SLOTS=0`: every slot the largest, as before.

`--vram-gb G` still counts experts of the largest size, so the gates pin the same experts and
print the same hashes (below). Without it, as the launch words and the app load, VRAM holds more.

**Like for like.** Each file follows the 600 tokens the IQ4_NL-experts file wrote after the
session-like prompt (`--save`, then `--follow`: every file writes that text and keeps every
token's logits, which costs each run alike some 10% of its speed). The 4-bit word's settings, a
context of 65,536, the build before and this one back to back in one rig job:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 \
  --head $HEAD4Q --follow KEPT.bin          # KEPT.bin: the same command on $MQ4E with --save KEPT.bin
```

| file, pair | experts in VRAM, before and now | VRAM's share of the written picks | the GPU's wait for the CPU's sums, ms a token | written, tok/s |
|---|---|---|---|---|
| UD-Q4_K_M, the old build first | 4,143 and 4,838 | 79.6% and 84.7% | 2.48 and 1.86 | 89.70 and **95.18** (+6.1%) |
| UD-Q4_K_M, the new build first | 4,143 and 4,838 | 79.6% and 84.7% | 2.20 and 1.69 | 92.14 and **97.07** (+5.4%) |
| UD-Q4_K_XL, one pair | 4,197 and 4,635 | 80.3% and 83.3% | 2.42 and 1.65 | 91.66 and **99.94** (+9.0%) |

- A pass of UD-Q4_K_M that checked one position took 13.4 and 13.2 ms for 14.1 and 13.9; of two,
  17.4 and 17.5 for 19.0 and 18.6; of three, 21.1 and 19.9 for 22.2 and 20.9.
- The distance from the kept text did not move: the same most likely token at 551 of 599
  positions either way, a mean KL of 5.97e-2 for 5.98e-2.
- The prompt was read 1% slower on UD-Q4_K_M (744.2 and 741.1 tok/s for 751.1 and 751.3): VRAM's
  experts take more of a piece's (expert, position) pairs (7,027 a layer for 6,716, at 0.98 us
  each), and the GPU is what limits the read. On UD-Q4_K_XL it went the other way in its one pair
  (757.6 for 730.6).
- The IQ4_NL-experts file loads and writes as before (5,388 experts both builds, the same text,
  106.03 and 107.79 tok/s in one pair).
- What the profile said before the change, on the old build: on each file's own text the files
  cannot be compared (UD-Q5_K_M 62.9 us an expert of the CPU's and UD-Q4_K_M 34.0: the passes of
  2 to 8 positions differ with the text); following one text UD-Q4_K_M takes 37 to 40 us. From
  RAM the CPU's kernel reads at the rate of a plain read of the same bytes with one input and with
  two (`kbench kq FILE 3 250 N`: UD-Q4_K_M's three groups 27.3 to 28.1, 28.3 to 30.1 and 33.7 to
  39.6 us an expert for reads of 28.3, 29.7 and 34.6; UD-Q5_K_M 32.8 to 37.4 with one input and
  35.6 to 36.8 with two, for 35.1 and 34.6). So the kernel was not what held these files back:
  it was how many of a token's picks fall to the CPU, which the experts VRAM holds decide.

**The gates on this build** (`results/README.md`, "The gates"): the unit tests 168 passed; the
`kquant` tests with the two fixtures as before (13 passed each, "the same bits", the GPU "within
1e-5"); the 8-bit file `c01cb1a95f03ab1d` a token at a time, `--batch 4` and `--batch 46`, and
its head's cache `eed15236e4922751`; the IQ4_NL-experts file `7b1ae35bde8da98a` (also `--batch
46`); UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M `60a33d67c58763ac`
(also `--batch 46`), with experts moving `21dc5e3f7572de96`, and `--batch 46 --long 1
--scratch-from 1` `df8e07a8ebf5956c`; UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL
`5cf04e8ebdc5db2d` (both also `--batch 46`), UD-Q6_K_XL `0327825f23a1ce3d`; Flash-Next
`f6619eb5c28cdb77` (also `--batch 46`) and its `back` `2ccb92608d152a86`. Every load pinned its
hot set.

**The keys' room with slots of two sizes**, on UD-Q4_K_M (`KEYHOLE_ROOM_X=X` counts a position X
times for the room, so that the gate's few tokens reach the experts' slots; `--vram-gb 9 --still`
in each):

| check | what happened | result |
|---|---|---|
| `verify ... --ctx 32768`, X = 100, and with `--batch 46` | the keys reach slots 2 to 6; 20 experts move to other slots at each, none leaves | `60a33d67c58763ac`, the gate's hash |
| the same, X = 1,000 | the context fills; every expert in its way moves | `60a33d67c58763ac` |
| `verify ... --ctx 131072`, X = 1,000 | 40 steps of the keys to slot 41, experts move, none has left yet | `60a33d67c58763ac` |
| the same, X = 3,000 | the context fills and experts leave VRAM | all 1,840 picks, KL -6.7e-10, `13ffb46ad665b686` |
| `back $MU4 $C4/warm-wiki-300.bin $C/qwen-ref/code-tokens.bin --batch 4 --tokens 8 --at 40 --ctx 32768`, X = 100 | 5 steps of the keys, a checkpoint taken up again, the context started again | "the same bits at 9 of 9 rows", `a72705f942b1802a` |
| `back ... --ctx 131072`, X = 1,000 | 21 steps of the keys | "the same bits at 9 of 9 rows", `a72705f942b1802a` |
| `back ... --ctx 131072`, X = 2,500 | experts leave and come back when the context starts again | all 600 and all 1,600 picks, "the same bits at 9 of 9 rows", `d0b2c97494f4e6ce` |

Not measured: UD-Q5_K_XL's speed; a context past 65,536 in a run; a reply drawn as the server
draws; the batch's rows lent with these files; `back` on these files without the room's switch.

## The files after the round on reading and writing, and at a full context (2026-12-06, night)

The build before (1563cf3, with slots of each layer's size) and 97ceee3 (moves that arrive late and up
to 8 a step, the read's waits gone, a checking run's commands made ahead), both run from one folder,
one after the other in one job, each file following one kept text: the IQ4_NL-experts file's reply to
the session-like prompt with the most likely token (`--follow`, `GREEDY=1`), and its drawn reply
(`--follow`, temperature 1, top-p 0.95, top-k 20, seed 1). A context of 65,536, the 4-bit head, 16 GB
of RAM, `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`, every token's logits kept (which
costs every run alike). One run of each:

| file, text | experts in VRAM | written, tok/s | read, tok/s | RAM's share of the written picks | a pass of 1, 2, 3 positions, ms |
|---|---|---|---|---|---|
| UD-Q4_K_M, most likely | 4,859 | 99.13 → 105.50 (+6.4%) | 765.6 → 792.4 | 15.2% → 9.9% | 13.0, 17.3, 19.2 → 12.3, 15.6, 18.5 |
| UD-Q4_K_M, drawn | 4,859 | 93.28 → 98.86 (+6.0%) | 761.2 → 789.9 | 12.5% → 9.2% | 12.7, 17.2, 19.9 → 12.1, 16.0, 18.3 |
| UD-Q4_K_XL, most likely | 4,654 | 98.17 → 105.72 (+7.7%) | 763.9 → 792.1 | 16.2% → 10.6% | 13.2, 17.5, 19.6 → 12.2, 16.1, 18.2 |
| UD-Q4_K_XL, drawn | 4,654 | 93.07 → 97.65 (+4.9%) | 749.6 → 759.5 | 13.5% → 10.0% | 12.6, 17.5, 19.9 → 12.2, 16.6, 18.6 |
| UD-IQ4_XS, most likely | 5,871 | 106.08 → 107.23 (+1.1%) | 700.9 → 726.0 | 9.6% → 6.7% | 12.0, 15.9, 18.4 → 12.0, 15.3, 18.2 |
| UD-IQ4_XS, drawn | 5,871 | 96.07 → 102.73 (+6.9%) | 700.3 → 726.4 | 7.7% → 5.9% | 12.2, 16.8, 19.9 → 11.5, 15.5, 18.4 |
| UD-Q5_K_M, most likely | 4,239 | 88.71 → 90.59 (+2.1%) | 739.4 → 770.2 | 19.6% → 12.2% | 14.2, 19.1, 23.4 → 14.5, 18.9, 19.9 |
| UD-Q5_K_M, drawn | 4,239 | 86.65 → 86.28 (−0.4%) | 733.4 → 768.3 | 16.3% → 12.0% | 13.3, 18.9, 22.4 → 13.7, 18.3, 23.1 |

The moves that arrive late are made on every one of these files at these settings: 16 GB of RAM holds
every expert VRAM lacks and twice the moves' room (370 to 414 jobs in 600 tokens), and RAM's share of
the written picks falls by a quarter to a third. The read is 3 to 5% faster on every file but one
drawn run of UD-Q4_K_XL (+1.3%).

**UD-Q5_K_M's runs repeat less.** Two runs of 97ceee3 on one text wrote 90.59 and 95.74 tok/s (most
likely) and 86.28 and 87.73 (drawn), where two runs of one build on the IQ4_NL-experts file differ by
0.3%. With `KEYHOLE_LATE=0` the same job gave 87.40 and 74.57. The CPU's experts are what varies:
a layer whose one expert the CPU computes took it 89 to 135 us with late moves and 94 to 190 without
(UD-Q4_K_M's: 67 us; the same expert's bytes read from RAM, 36 us; `kbench kq` on this file's
experts, a call of one: 52 to 58 us). Not explained here.

**The read's experts by expert** (the GPU's clock, 97ceee3, a piece of 1,024 positions, the drawn
text): the IQ4_NL-experts file 5.2 ms a layer, 0.71 us an (expert, position) pair; UD-Q4_K_M 7.0 ms,
0.98 us; UD-Q4_K_XL 6.8 ms, 0.95 us; UD-IQ4_XS 9.0 ms, 1.20 us, for experts smaller than the
IQ4_NL file's (1.70 MB for 1.77). A pair of pieces takes 58 to 64 ms a layer on the IQ4_NL-experts
file, 63 to 67 on UD-Q4_K_M and 69 to 71 on UD-IQ4_XS.

### A context of 262,144 with 16-bit keys

Each file's load at `--ctx 262144` with `KEYHOLE_KV16=1` and the word's settings (16 GB of RAM), on
97ceee3, and what the load says of a full context's keys:

| file | experts in VRAM at the load | at a full context | RAM's slots | experts VRAM then lacks | left to the drive at 16 GB | RAM that holds them all |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 4,919 | 1,899 | 8,979 | 8,341 | none | 16 GB |
| UD-Q4_K_M | 4,390 | 1,666 | 6,913 | 8,574 | 1,661 | 20 GB (19.84) |
| UD-Q4_K_XL | 4,214 | 1,642 | 6,913 | 8,598 | 1,685 | 20 GB (19.90; 8,642 slots) |

A RAM slot of either K-quant file is 2,314,240 bytes, the largest expert's; the moves that arrive late
also want twice the moves' room beside every expert VRAM lacks, so 21 GB keeps them on through a full
context. RAM's slots are still of the largest expert's size: slots of each layer's size would hold
some 7,650 of UD-Q4_K_XL's experts in 16 GB, still some 950 short. Not built.

Its speed there (4d0280d, one job, each run following the kept drawn reply of the session-like
prompt with the drawn flags, `--ctx 262144`, `KEYHOLE_KV16=1`, the word's settings; VRAM held what a
full context leaves each file, by `--vram-gb 3.78`, 1,642 of UD-Q4_K_XL's experts, and `--vram-gb
3.361`, 1,899 of the IQ4_NL-experts file's; `--vram-gb` counts experts of a file's largest size):

| file, RAM | written, tok/s | read, tok/s | the written picks: VRAM, RAM, the drive | moves that arrive late | a pass of 1, 2, 3 positions, ms | the GPU idle for the CPU's sums, ms a token | the CPU's experts, ms a token |
|---|---|---|---|---|---|---|---|
| UD-Q4_K_XL, 16 GB | 70.55 | 599.3 | 57.6%, 41.8%, 0.6% (2.1 picks a token) | off: RAM holds 6,913 of the 8,598 VRAM lacks | 16.1, 22.4, 28.9 | 5.04 | 4.88 |
| UD-Q4_K_XL, 21 GB | 74.13 | 587.9 | 66.5%, 33.5%, 0 | on (624 jobs) | 15.1, 22.5, 27.1 | 3.80 | 4.34 |
| IQ4_NL experts, 16 GB | 88.41 | 694.5 | 70.2%, 29.8%, 0 | on (627 jobs) | 13.2, 18.3, 21.4 | 2.42 | 2.89 |

At 21 GB UD-Q4_K_XL wrote 5% faster than at 16, most of it the moves that arrive late, which 16 GB
leaves off (VRAM's share 57.6% to 66.5%); the drive's reads at 16 GB were few (none waited for). At a
full context it stays 16% slower to write and 14 to 15% slower to read than the IQ4_NL-experts file:
the CPU's experts, 4.3 to 4.9 ms a written token for 2.9. Single runs.

### IQ4_XS's levels from workgroup memory

The GPU's kernels that decode IQ4_XS (UD-IQ4_XS's experts, UD-Q4_K_M's in layers 0 to 7) took a
code's level from a constant array, which this card's driver reads from memory with the weights'
loads; they now take it from a table in workgroup memory that each workgroup's first thread fills
(`kquant_kernels.rs` `shared`, as `qwen4_kernels/products.rs` `levels_shared` does for IQ4_NL). The
same levels, so the same bits: UD-IQ4_XS's gate `ccedd55e2892fec9` a step and as a batch of 46, its
experts by expert (`--batch 46 --long 1 --scratch-from 1`) `891f4e9347a00485` on both builds,
UD-Q4_K_M's `df8e07a8ebf5956c`; the `kquant` tests with UD-IQ4_XS's rows. `KEYHOLE_XS_LEVELS=0` takes
them from the constant array as before.

UD-IQ4_XS, 97ceee3 and the change in turn in one job, following the drawn and the most likely kept
texts: the GPU's shared and VRAM experts 1.74 and 1.69 ms a written token for 1.60 and 1.56 (8%
shorter, 3.0 us a VRAM expert for 2.9 and 2.8); written 104.38 → 105.01 and 110.41 → 111.94 tok/s
(+0.6%, +1.4%), passes of one position 11.5 and 11.6 ms for 11.4. A pass waits for the CPU's experts
after its picks, so only its layers whose experts are all in VRAM gain. The read is as fast as before
(728.4 and 728.0 tok/s): the experts by expert of a piece take 1.20 us a pair with either table.

### What the read's experts by expert are made of on K-quants

`kbench isa` (the machine code the driver makes, as the engine's kernels are built) of the experts by
expert at the 35B's shapes: IQ4_NL's gate (`many`, ROWS=512 BLOCKS=64 PERIOD=9) and Q4_K's
(`many_q4k`, ROWS=512 BLOCKS=8), Q5_K's and Q6_K's down (ROWS=2048 BLOCKS=2):

| kernel | registers | workgroup memory | its loop | multiply-adds in it | the loop's instructions a weight and pair |
|---|---|---|---|---|---|
| IQ4_NL gate (4 rows, 8 pairs a workgroup) | 154 | 8,704 B | 480 instructions | 224 `v_fmac`, 32 `v_fma_mix`, 32 `v_mul` | 1.9 |
| Q4_K gate (8 rows, 4 pairs) | 131 | 4,096 B | 1,158 | 520 `v_fmac`, 120 `v_fma_f32` (the weights) | 2.3 |

Each IQ4_NL weight is a level looked up (32 `global_load_b32` a loop: its constant table, which the
experts by expert still read from memory) and the block's scale multiplies a dot product of 8, so its
decoding is shared by 8 pairs; each Q4_K weight is a four-bit extraction, a conversion and a fused
multiply-subtract of its own (144 `v_bfe_u32`, 144 `v_cvt_f32_ubyte0`, 120 `v_fma_f32` a loop), shared
by 4 pairs, and a weight's value must be that multiply-subtract for the step's bits. The loops'
density differs by a fifth, the pairs' cost by 35 to 40% (0.95 to 0.98 us for 0.71). Taking the
extractions away (the mask from workgroup memory, 49 of 144 left, the same bits) made the kernel 1
to 2% faster (0.94 us for 0.95 and 0.96 on UD-Q4_K_XL, the read unchanged): the kernel does not wait
for its instructions. Backed out (`docs/negative-results.md`). Its 4 pairs a column are the measured
best of 4x8, 8x4, 2x8, 2x4 and 1x8 (above, "Speeds"); what else it waits for, its loads' order or the
workgroups a compute unit holds, was not found in this sitting. (It is the bytes: below, "6 pairs a
read".)

### The CPU's call of one K-quant expert

In a written pass a layer whose one expert the CPU computes waits 67 us for it on UD-Q4_K_M and 54 on
the IQ4_NL-experts file (`KEYHOLE_TIMES`'s table of the GPU's wait by layer, on 4d0280d), for experts 4 to 7% larger. `kbench kq` gives the
same gap outside the engine (calls of 1 to 10 experts of one input in 3 GB of locked RAM, the caller
spinning 250 us between two, the median of 150 calls a size): a call of one 52 to 58 us on
UD-Q4_K_M's Q4_K and Q5_K experts, 59 to 70 on its Q5_K and Q6_K ones (2.30 MB), 36 to 45 on the
IQ4_NL-experts file's (`kbench experts`); an expert more in a call costs at about RAM's rate on both
(29 to 34 us on 1.84 and 1.90 MB, a plain read of them 28.6 and 29.3; 25 to 29 on 1.77). So the excess is a call's, not its bytes': taking
a K-quant expert's rows one at a time (`KEYHOLE_KQ_ROWS=1`) or its down in 16 tasks as the IQ4_NL call
does, for 20, changed nothing (`docs/negative-results.md`). Not found.

### 6 pairs a read: the experts by expert's loop written out

A piece of 1,024 positions on UD-Q4_K_M has some 7,150 (expert, position) pairs a layer on the GPU;
at 4 pairs a column a layer reads an expert's 1.90 MB some 1,790 times, 3.4 GB, 6.3 ms at the card's
540 GB/s of the 7.0 the layer takes; the IQ4_NL-experts file's kernel serves 8 pairs a read (3.0 ms
of bytes in 5.2). The shapes of 8 pairs had lost in `kbench kqmany` (Q4_K 4x8 9.16 ms a layer for
4x4's 8.01) with half the bytes: they were bound by something else. `kbench isa many_q4k@4x8` says
what: at 4 pairs the driver writes the loop over a unit's 8 vec4 out by itself, at 6 and 8 it does
not, and then picks a unit's words by a run-time index (20 `v_cndmask` a vec4) and waits for each
vec4's inputs as they come (12 `s_waitcnt` a vec4); no registers spill (149 at 4x8, 131 at 4x4,
`many` 154).

The kernel's text now writes that loop out, a copy for each vec4 with its number a constant
(`kquant_kernels.rs` `unrolled`): the same operations in the same order, so the same bits. `kbench
kqmany` on UD-Q4_K_M's file, a layer of 1,024 positions (gate, up, the activation, down and the sum),
in one run:

| gate and up, down | 4x4 | 4x6 | 4x8 | before, 4x4 |
|---|---|---|---|---|
| IQ4_XS, Q5_K | 10.44 ms | **8.93** | 9.34 | 10.10 |
| Q4_K, Q5_K | 8.28 | **7.56** | 8.91 | 8.01 |
| Q5_K, Q6_K | 8.83 | **8.43** | 8.98 | 8.56 |

Written out, 4x8 takes 218 registers, and 4x6 is the fastest: the columns are now of up to 6 pairs
(`kquant_kernels::TE`; `KEYHOLE_KQ_UNROLL=0`: the loop and 4 pairs, as before). Every shape gave
the grid order's sums to the bit, and the engine's gates of the experts by expert keep their hashes:
UD-Q4_K_XL `c09200d20c5c058d`, UD-Q4_K_M `df8e07a8ebf5956c`, UD-IQ4_XS `891f4e9347a00485`
(`verify ... --vram-gb 9 --still --batch 46 --long 1 --scratch-from 1`); the `kquant` tests with
both fixtures.

In the engine (one build, `KEYHOLE_KQ_UNROLL=0` and not in turn, each run following the kept drawn
reply of the session-like prompt): UD-Q4_K_XL's experts by expert 0.89 to 0.92 us a pair for 0.95 to
0.98, 6.3 to 6.6 ms a piece's layer for 6.7 to 7.0; the read 906.5 and 920.8 tok/s for 894.5 and
897.2 (+1 to 3%); the written speed as before (94.40 and 95.99 for 94.37 and 93.24).
UD-IQ4_XS, the same way: 1.12 to 1.14 us a pair for 1.21 to 1.23, 8.3 to 8.7 ms a piece's layer for
9.0 to 9.4; the read 855.6 and 856.4 tok/s for 834.4 and 826.1 (+3%); the written speed as before
(103.43 and 104.63 for 105.19 and 104.09).

**IQ4_XS beyond its bytes.** At 6 pairs a column UD-IQ4_XS's experts by expert still take a layer
some 1.4 ms more than UD-Q4_K_M's Q4_K ones in `kbench kqmany` (8.93 ms for 7.56) for fewer bytes
(1.70 MB for 1.90). Its loop looks each weight's level up in the workgroup table one load at a time
(`kbench isa many_iq4xs@4x6`: 249 `ds_load_b32` and 244 `s_waitcnt` in the kernel, for Q4_K's
conversions with no loads). Each level picked instead from four words of signed bytes by the code's
bits (no memory, the same values and bits: `891f4e9347a00485` by expert, `ccedd55e2892fec9` a step)
gave 392 `v_cndmask` and 187 registers, and a layer of 9.41 ms for the table's 9.23 at 4x6 (10.80
for 9.44 at 4x8, UD-IQ4_XS's file, one run each): not kept (`docs/negative-results.md`).

## The CPU's K-quant experts over their columns in tiles (2026-12-08)

With `main` at `13057a4`. Two changes to the CPU's K-quant and IQ4_XS kernel (`engine/src/kquants.rs`), each
keeping every product's bits:

- **Tiles.** A product of five vectors or more on rows of 2,048 columns or more (the experts' gate and up)
  goes as the IQ4_NL kernel's does since "The CPU's product of an expert over its columns in tiles"
  (`results/qwen-read.md`): for a group of rows (the task's 32), for each tile of the columns (12 KB of the
  vectors: two blocks of 256 at six vectors), each block of each row decoded once for up to six vectors, two
  rows side by side on AVX-512 and one on AVX2, each row and vector's 16 partial sums kept from tile to tile
  (`tiled`, `tiled8`, `Tiles`). A partial sum takes its products in the same order through the same
  operations as before, so every result has the kernel's bits (the unit test `tiles_give_the_kernel_s_bits`:
  37 rows of 8 blocks, groups of 1 to 32, tiles of 1 to 8 blocks, 1 to 8 vectors a decode, every packing, both
  paths). The vectors go in runs of sizes that differ by one at most (32 vectors: four runs of 5 and two of
  6). The group's rows are as many streams of RAM, which the processor's prefetching does not follow, so each
  step asks for the bytes the same step of the next tile or group reads. `KEYHOLE_TILES=0` takes the kernel
  as before (it turns the IQ4_NL tiles off too).
- **The factors of a block in one vector.** IQ4_XS's eight sub-block factors on AVX-512, and every packing's
  on the AVX2 path, were computed a sub-block at a time in plain Rust; they are now eight lanes at once, the
  same integers times the same d, so the same values (`head`, `head8`).

**Sized in a core's cache** (`kbench kqtiles FILE gate PLAN... n=COUNTS`: the first layer of each packing's
gate, a task's 32 rows, or the down's 128 rows; ns a block of 256 weights and vector, the best of 3 runs, on
one core's first thread / each of both of its threads; every plan checked for the kernel's bits; plans as
vectors a decode x rows side by side, rows a group, KB of the vectors a tile; this sizing took runs of six and
what was left, where the build balances the runs):

| matrix, vectors | as before | 4x2, 32, 8 KB | 6x2, 32, 12 KB (built) |
|---|---|---|---|
| Q4_K gate, 4 | 5.35 / 12.29 | 5.26 / 10.58 | 5.33 / 10.58 |
| 6 | 7.88 / 18.40 | 5.87 / 11.68 | 4.67 / 9.56 |
| 8 | 8.37 / 22.19 | 5.27 / 10.85 | 5.46 / 11.39 |
| 32 | 7.37 / 17.03 | 5.17 / 10.16 | 4.87 / 9.44 |
| Q5_K gate, 4 | 5.95 / 12.44 | 6.85 / 13.29 | 6.74 / 13.20 |
| 6 | 7.66 / 23.05 | 7.80 / 16.24 | 5.44 / 12.35 |
| 32 | 8.48 / 21.47 | 6.78 / 14.46 | 5.48 / 12.57 |
| IQ4_XS gate, 4 | 5.66 / 12.75 | 5.34 / 11.20 | 5.34 / 10.83 |
| 6 | 7.38 / 17.73 | 5.97 / 12.38 | 4.85 / 10.26 |
| 32 | 7.05 / 14.33 | 5.28 / 11.12 | 4.90 / 10.20 |

A round before it, 8 vectors a decode at 8 vectors: one row at a time 6.3 to 11.0 ns (both threads 16.5 to
20.0), two rows side by side 5.2 to 6.0 (11.4 to 15.0); tiles of 16 or 24 KB within 4% of 8 or 12 KB's. On the
down's rows (512 columns, 16 KB of 8 vectors) the kernel as before was faster for Q4_K and Q6_K and slower for
Q5_K: at 32 vectors Q4_K 4.88 / 8.65 for 5.19 / 10.12 in tiles, Q6_K 5.07 / 9.63 for 5.64 / 11.10, Q5_K 6.06 /
13.01 for 5.67 / 11.66; the down keeps it. Q5_K's gate with four vectors was faster as before (above), so the tiles begin at five. On
the AVX2 path (`KEYHOLE_SIMD=avx2`, one row at a time, 6 vectors a decode, 32 rows, 12 KB): Q4_K's gate at 32
vectors 8.70 / 18.01 for 10.38 / 27.39, at 8 7.84 / 16.97 for 9.21 / 27.57; Q5_K's 7.80 / 16.24 for 9.43 /
22.09 and 8.60 / 18.65 for 9.65 / 28.51.

The factors in one vector, one input (the same command, the kernel as before against with the change, in
turn, twice): IQ4_XS's gate 10.13 / 19.14 and 10.14 / 19.21 ns for 12.83 / 26.16 and 12.48 / 25.40, two inputs
6.54 / 12.34 for 7.29 / 14.33; Q4_K's (whose factors were already a vector) as before. On the AVX2 path, one
input, each of both threads: IQ4_XS's gate 29.0 and 29.4 for 31.6 and 31.3, Q4_K's gate 29.3 and 30.5 for 35.2
and 36.2, Q4_K's down 28.9 and 29.0 for 30.9 and 31.5, Q5_K's down 35.0 for 39.7 and 38.7, Q5_K's gate 35.1
and 35.2 for 38.1 and 37.6, Q6_K's down 35.4 and 35.2 for 36.1 and 35.8; Q4_K's down with two inputs 16.8 and
16.7 for 24.8 and 22.4.

**From RAM** (`kbench kq $MUX 3 250 32`: UD-IQ4_XS's experts in 3 GB of locked RAM, calls of 1 to 10 experts
of 32 inputs each, as a prompt's piece gives the CPU's experts; `KEYHOLE_TILES=0` and the tiles in turn, twice;
a plain read of an expert 25.6 us): an expert 362 to 364 us and 328 to 342 as before, 298 to 327 and 260 to 267
in tiles; a call of 10, 3,696 to 3,724 us and 3,458 to 3,522 for 3,052 to 3,415 and 2,727 to 2,740.

**In the engine, like for like.** `13057a4` against the build (`79d4e7b`: the tiles, from four vectors; `2a0c759`: and the
factors; `9af60b8`: the tiles from five), both executables in one folder, in turn in one rig job a row, each run following the kept drawn
reply of 600 tokens to the session-like prompt of 10,000 (kept by the new build's run with `--save`), the
command of "A round on reading and writing" (`results/qwen4-35b.md`) with `KEYHOLE_WARM=share`:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_WARM=share \
  $E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --batch 1024 --head $HEAD4Q \
  --temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT.bin --ctx 65536 --ram-gb 16     # the word's load
# a full context's: KEYHOLE_KV16=1 ... --ctx 262144 --vram-gb 3.787 --ram-gb 16 (UD-IQ4_XS), --vram-gb 3.78 --ram-gb 21 (UD-Q4_K_XL)
```

| file, load | pair (first, then second) | read, tok/s | written, tok/s | the CPU's experts, ms a piece's layer |
|---|---|---|---|---|
| UD-Q4_K_XL, a full context's (1,642 experts in VRAM) | `13057a4`, `79d4e7b` | 732.60 → **812.08** | 102.24, 102.01 | 23.1, 18.4 |
| | `79d4e7b`, `13057a4` | 728.24 → **800.54** | 101.50, 100.61 | 23.3, 19.1 |
| | `9af60b8`, `13057a4` | 719.69 → **788.03** | 97.38, 97.27 | 23.7, 19.7 |
| | `13057a4`, `9af60b8` | 708.59 → **790.29** | 97.00, 94.13 (below) | 24.2, 19.7 |
| UD-IQ4_XS, a full context's (2,222) | `13057a4`, `79d4e7b` | 839.38 → 850.82 | 104.65, 104.57 | 20.9, 17.0 |
| | `79d4e7b`, `13057a4` | 832.69 → 846.76 | 104.02, 104.60 | 20.8, 16.9 |
| | `13057a4`, `9af60b8` | 831.71 → 847.50 | 103.79 → **105.08** | 21.2, 16.2 |
| | `9af60b8`, `13057a4` | 832.41 → 850.45 | 103.71 → **106.04** | 20.9, 16.2 |
| UD-Q4_K_XL, the word's (4,693) | `79d4e7b`, `13057a4` | 932.09 → 968.74 | 146.40, 145.67 | 15.9, 12.5 |
| | `13057a4`, `79d4e7b` | 967.98 → 968.76 | 147.64, 148.22 | 14.2, 12.2 |
| | `9af60b8`, `13057a4` | 963.73 → 971.27 | 149.89, 147.96 | 13.9, 11.8 |
| UD-IQ4_XS, the word's (5,919) | `13057a4`, `79d4e7b` | 875.23 → 873.11 | 126.59, 126.15 | 8.8, 7.9 |
| | `13057a4`, `9af60b8` | 873.87 → 873.30 | 126.23, 126.28 | 8.9, 7.7 |

(Each row: the build before, then the build after, whatever order they ran in.)

- **The read** where VRAM holds few experts: UD-Q4_K_XL 9.5 to 11.5% faster, its CPU experts 17 to 20% shorter a
  piece's layer, which is what a pair's layer waited for (68 to 70 ms for 61 to 63); UD-IQ4_XS 1.4 to 2.2% faster,
  its CPU experts 19 to 24% shorter, its layers waiting mostly for the GPU (a pair's layer 58.4 to 58.7 ms for 59.2
  to 59.7). At the word's load the GPU is what a read waits for, and it moved by −0.2 to +3.9%.
- **The written reply**: on UD-IQ4_XS, 1.2 and 2.2% faster with the factors (its CPU's call of one expert in a
  run of one position 44.8 and 43.6 us for 49.2 and 48.5; the factors alone, `79d4e7b` against `2a0c759` in a
  sitting of their own, 101.36 → 102.31 and 101.24 → 101.69); on UD-Q4_K_XL, whose one-input kernel did not change, the same within the runs'
  spread: −0.1 to −1.3% and +0.4%, −0.4% on average over six pairs. The fourth pair's second run had its written
  passes' CPU experts 70% slower (a call of one expert 100.6 us for 58.8) and is left out of that average; the
  kernel's one-input calls through `kbench kq FILE 1 250 1` on UD-Q4_K_XL, the two builds in turn twice, gave the
  same: its Q4_K and Q5_K experts (1.90 MB) 27.2 to 30.0 us an expert for 27.6 to 30.0, a call of one 44.2 to
  52.4 for 43.6 to 50.4.
- **The AVX2 path** (`KEYHOLE_SIMD=avx2`, the read below): UD-Q4_K_XL at a full context's load read 649.73
  tok/s for 569.72, its CPU experts 27.1 ms a piece's layer for 33.0.

**The bits.** The 10,000-token read with its moves and 20 tokens of the most likely token, every token's output
kept (`--save`, `--tokens 20`, a full context's load, the experts pinned by `--vram-gb`): UD-Q4_K_XL the same
19,905,692 bytes (md5 `a46a8baa0224bdf750bac74f8ad11ff1`) on `13057a4` with AVX-512 and with AVX2, `79d4e7b` both,
`2a0c759` both and `9af60b8`; UD-IQ4_XS the same (`1e5fc8bee8eb10ef08180037b3890aee`) on `13057a4`, `79d4e7b`
both and `2a0c759` both. The gates (`--vram-gb 9 --still`, all 1,840 picks the lab's in each): on `79d4e7b` UD-Q4_K_M
`60a33d67c58763ac` a step and `--batch 46`, with experts moving `1473da52e9df4fdb`, by expert `df8e07a8ebf5956c`;
UD-IQ4_XS `ccedd55e2892fec9` both, by expert `891f4e9347a00485`; UD-Q5_K_M `bca5f6ec7b18dfa3` both; UD-Q4_K_XL
`381635b3faf68f69` both, by expert `c09200d20c5c058d`; UD-Q5_K_XL `5cf04e8ebdc5db2d` as a batch; UD-Q6_K_XL
`0327825f23a1ce3d`; and with `KEYHOLE_SIMD=avx2` UD-Q4_K_M, UD-Q5_K_M, UD-IQ4_XS and UD-Q6_K_XL a step and as a
batch, UD-Q5_K_XL and UD-Q4_K_XL as a batch, each its hash. On `2a0c759` UD-IQ4_XS a step, as a batch and by
expert, UD-Q4_K_M a step, as a batch and moving, UD-Q4_K_XL and UD-Q5_K_M as a batch, UD-Q6_K_XL a step, and the
ten with AVX2 again; on `9af60b8` UD-Q4_K_M, UD-IQ4_XS, UD-Q5_K_M and UD-Q4_K_XL as a batch, UD-IQ4_XS and
UD-Q6_K_XL as a batch with AVX2, and `check` on UD-Q4_K_M's layers 5, 20 and 35 on both paths, 7.15e-7, 7.71e-7
and 7.86e-7 of the largest output from the lab's: every hash as recorded. `cargo test`: 176 passed (with
`KEYHOLE_SIMD=avx2` too); the `kquant` tests with each fixture, 14 passed, "the same bits". The other models'
files do not reach this kernel; their gates were not run.

### The CPU's call of one K-quant expert, again

"The CPU's call of one K-quant expert" above found a call of one 30 to 40% dearer than IQ4_NL's for 4 to 7% more
bytes, comparing `kbench kq` on UD-Q4_K_M with `kbench experts` on the IQ4_NL-experts file. With one benchmark
for both, the engine's own call through its store (`kbench experts FILE 3 250 1`, one input, in turn in one job,
on `79d4e7b`): a call of one expert 36.6 to 41.6 us on the IQ4_NL-experts file (1.77 MB), 40.5 to 47.8 on
UD-IQ4_XS (1.70 MB), 44.8 to 48.1 on UD-Q4_K_M (1.84 to 2.30 MB by layer): 22, 25 and 24 us a MB. `kbench kq` and
`kbench experts` give the same call on the same file (UD-IQ4_XS, two runs each: 38.4 to 44.9 but for one call
of 63.3, and 38.7 to 45.4); on UD-Q4_K_M `kbench kq` gave 42.3 to 49.4, 46.6 to 53.4 and 55.3 to 58.4 us by its
three groups (1.84, 1.90 and 2.30 MB), 25 to 26 us a MB. So the excess is some 10 to 18% a byte, not 30 to 40%,
and it follows the decode's speed: with the slower AVX2 path forced, UD-IQ4_XS's call of one took 49.0 to 59.9 us
for AVX-512's 40.6 to 47.8 (an expert in a call 30 to 37 us for 25 to 29), where IQ4_NL's moved less (39.3 to
53.1, an expert 24 to 31). A
call of one is not at RAM's rate all through (the threads start, wait for the gate and up, and end apart), and
there a thread's decoding is what it takes. With IQ4_XS's factors in one vector its call of one fell from 41.8 to
48.1 us to 37.5 to 42.7 (the two builds in turn, twice), IQ4_NL's 38.8 to 40.9 in the same job. Q4_K's, Q5_K's
and Q6_K's decoding of one input stayed as it was (in the cache, each of both threads of a core, ns a block:
Q4_K's gate 23.4, Q5_K's down 33.3, Q6_K's down 32.0, IQ4_XS's gate now 19.1 to 20.1), and so does the rest of
the gap on those packings. Two ways to shorten it did not
(`docs/negative-results.md`): other sizes of a call's tasks, and widening the codes within each 128-bit lane.

## Not checked

- **The tiles on a CPU without AVX-512**: the AVX2 path was forced on this PC's Zen 4 only.
- **A prompt of 100,000 tokens** with the tiles: at the word's load a read waits for the GPU (above); not run.
- **The drafting head against the lab's on these files** (`engine mtp` needs the lab's check file of
  each); the head drafts and the model checks every draft, as for the other files.
- **The indexer at a budget of 8** on these files: its code is the other files', but it was not
  run. (`back` was run on UD-Q4_K_M on 2026-12-06: "Slots of each layer's size".)
- **Any of these files on tasks or in a session.**
- **Never waiting's distance from exact** on these files; every expert fits VRAM and RAM at 16 GB of
  RAM (the XL files of 2.58 MB experts at 17), so it stands in for none; nor never waiting on the XL
  files at all.
- **A long context**: every check here is under 1,400 positions; the speeds at a full context of
  262,144 were run with VRAM held to what a full context leaves, not with 262,144 positions read.
- **The session-like reply like for like** on files other than UD-Q4_K_M and UD-Q4_K_XL.
- **UD-Q8_K_XL**, whose fixed weights are BF16 and its experts Q8_0: about the 8-bit file.
- **llama.cpp on these files**: not run.
- **The AVX2 path on a CPU without AVX-512**: it was run here only, forced on a CPU that has
  AVX-512; its speed on another CPU is not known, nor the scalar path's (which did not finish
  `kqcore`'s runs of 2,000 products in a minute).
- **Rows side by side for five to eight inputs** (a prompt's batch) on the down: one row at a time as before (the
  gate and up go two rows side by side over tiles since "The CPU's K-quant experts over their columns in tiles").

## Ten low-bit packings against ggml's own decoders (2026-12-20)

The lab decodes ten more of ggml's packings, those of the two- and three-bit files of Qwen4-35B-A3B:
Q2_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S (`lab/kquants.py`, numpy in
float32, each function following ggml-quants.c line by line). They are held to ggml's own C code, not
to a second reading of it: `lab/ggml_rows.c` is linked with llama.cpp's ggml-quants.c, compiled
unchanged, and turns packed blocks into floats with ggml's `dequantize_row_*` functions. Every weight
compared, on random blocks and on real rows of thirteen model files, has the same 32-bit pattern from
both. Nothing here ran the engine or the GPU; the engine's decoders of these packings are not part of
this section, and `engine/src/kquant_grids.rs` (below) was not compiled when it was written.

```
G=$C/ggml/cd2112da                          # llama.cpp's files at commit cd2112da81ab533ee19315bb1dc94c128f368a44
H=$C/ggml/ggml_rows                         # ggml's decoders as a program (lab/ggml_rows.c)
R=$MAIN/models/Qwen4-35B-A3B-GSQ-RCO-GGUF
```

**The source.** llama.cpp at commit `cd2112da81ab533ee19315bb1dc94c128f368a44`: `ggml/src/ggml-quants.c`
(238,282 bytes, SHA-256 `dcaf2b907467d7a1...`), `ggml/src/ggml-common.h` (136,206 bytes, `ff5e1db99778d9d4...`),
and the headers ggml-quants.c includes (`ggml/src/ggml-quants.h`, `ggml/src/ggml-impl.h`,
`ggml/src/ggml-cpu/ggml-cpu-impl.h`, `ggml/include/ggml.h`, `gguf.h`, `ggml-cpu.h`, `ggml-backend.h`,
`ggml-alloc.h`), each fetched from
`https://raw.githubusercontent.com/ggml-org/llama.cpp/cd2112da81ab533ee19315bb1dc94c128f368a44/PATH` to
`$G/PATH`, with its `LICENSE`. At this commit `ggml.h` numbers Q2_0 42: a block of 64 weights (`QK2_0`)
in 18 bytes, an fp16 `d` and 16 bytes of 2-bit codes, weight j = (code j - 1) d, code j in bits
2 (j % 4) of byte j / 4; so its levels are -d, 0, d and 2d. `lab/kquants.py`'s `BLOCK` gives bytes of
256 weights for every packing, Q2_0's four blocks included.

**The harness.** Built with gcc 15.2.0 (Ubuntu 15.2.0-16ubuntu1) in WSL's Ubuntu, on x86-64:

```
bash lab/ggml_rows.sh $G $H        # in WSL, $G and $H as their /mnt/c/... paths
$H list                            # 14 types: number, name, weights and bytes a block
```

The flags are `-std=c11 -O2 -ffp-contract=off -fno-strict-aliasing`, without `-ffast-math` and
without `-march`, so float arithmetic is SSE's, in float (`FLT_EVAL_METHOD` 0), subnormals kept.
`-fno-strict-aliasing` because the IQ1_M decoder reads its `uint8_t` scales through a `uint16_t`
pointer. The four functions of ggml.c that ggml-quants.c's quantizers call (`ggml_abort`,
`ggml_row_size`, `ggml_type_size`, `ggml_type_name`) are stubs that stop the program; no decoder
calls them. ggml-quants.c compiled without a warning under `-Wall -Wno-unused-function`.

Whether fused multiply-add could change a result: of these decoders only Q2_K's, Q4_K's and Q5_K's
have a product followed by an addition (`dl * q - ml`); the others multiply alone, or add before they
multiply (IQ1_S and IQ1_M: `dl * (grid[j] + delta)`). It cannot change any of them, because every
product in every one of these decoders is exact in float: an fp16 `d` has at most 11 significant
bits, and the integer scales, codes and grid values it meets add at most 12 more (Q6_K and IQ4_XS),
within float's 24; nothing comes near float's subnormals or its largest values.
So `fma(a, b, c)` rounds the same sum that `a * b + c` rounds once. Measured: three other builds,
`bash lab/ggml_rows.sh $G OUT EXTRA` with `EXTRA` `-O0`, `-mfma -ffp-contract=fast` (objdump shows
8 fused multiply-add instructions in each of `dequantize_row_q2_K`, `_q4_K` and `_q5_K`; the harness
has none) and `-std=gnu11 -march=x86-64-v3` (after `-ffp-contract=off`, so nothing fused), each run
as `against-ggml OUT` on all thirteen files of the table below, gave the same bits as the lab on
every random block and every real row there (76 lines of 0 differing weights each). `-ffp-contract=off` stays, so that the build is the C code as
written whatever a decoder holds.

**The tables.** The IQ packings' lookup tables are never typed by hand:

```
$PYCPU -I lab/make_grids.py $G/ggml/src/ggml-common.h      # writes lab/kquant_grids.py and engine/src/kquant_grids.rs
```

It takes `iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`, `iq3xxs_grid`, `iq3s_grid`, `iq1s_grid`,
`ksigns_iq2xs` and `kmask_iq2xs` from between ggml-common.h's `GGML_TABLE_BEGIN` and
`GGML_TABLE_END`, checks each count against its declared size (`NGRID_IQ1S` is 2048) and each value
against its type, and `IQ1S_DELTA` and `IQ1M_DELTA` (`0.125f` both). Run again, it wrote the same
bytes. FNV-1a (64 bits) of each table's values as little-endian bytes, pinned in the Rust file's test
`the_tables_are_ggmls` and in `lab/kquants.py`'s `GRID_HASHES`:

| table | values | FNV-1a |
|---|---|---|
| `iq2xxs_grid` | 256 `uint64_t` | `0xbb4ee025b5ac6e8e` |
| `iq2xs_grid` | 512 `uint64_t` | `0xc9b1ee61e79909bd` |
| `iq2s_grid` | 1,024 `uint64_t` | `0x123edd38a3b62b90` |
| `iq3xxs_grid` | 256 `uint32_t` | `0xdfa5dc83d6a155d5` |
| `iq3s_grid` | 512 `uint32_t` | `0xfa37020c25b44829` |
| `iq1s_grid` | 2,048 `uint64_t` | `0x6703ed863501ae2e` |
| `ksigns_iq2xs` | 128 `uint8_t` | `0xf19ba8f8c3292ba5` |
| `kmask_iq2xs` | 8 `uint8_t` | `0x0af7003a53c25e16` |

**The decoders by hand.** `$PYCPU -I lab/kquants.py selfcheck` (numpy 2.5.5): "ggml-common.h's tables
have their hashes; Q4_K, Q5_K, Q6_K, IQ4_XS, Q2_0, Q2_K, Q3_K, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S,
IQ1_S and IQ1_M blocks decode as their bits say". Each new packing has a block made by hand (grid
indices, signs, scales and codes chosen, packed as the block's layout says) and each of its weights
written out from that layout and the tables, apart from the decoder.

**Against ggml.**

```
$PYCPU -I lab/kquants.py against-ggml $H MODEL [MODEL ...]
```

- **Random blocks**, first, of each of the 14 packings the lab decodes: 16,384 blocks of 256 weights
  (Q2_0: 65,536 of 64), 4,194,304 weights a packing, every byte drawn uniformly from 0 to 255
  (numpy's `default_rng(20261220 + type number)`), then each fp16 scale made finite: where its five
  exponent bits were all ones, its bit 14 was cleared (exponent 0b01111), the other fifteen bits as
  drawn. IQ1_M's scale is the top nibbles of its four `uint16_t` scales, so there its exponent is bits
  4 to 6 of byte 55 and bits 6 and 7 of byte 53, and bit 6 of byte 55 is the one cleared. Every
  packing: 0 weights differ. The blocks look up every entry of every table, by the decoders' own
  index formulas (the command counts them): `iq3s_grid` 512 of 512, `iq3xxs_grid` 256 of 256,
  `iq2xxs_grid` 256, `iq2xs_grid` 512, `iq2s_grid` 1,024, `iq1s_grid` 2,048 (from IQ1_S's blocks and
  again from IQ1_M's), `ksigns_iq2xs` 128 of 128; every lookup reads all of an entry's bytes and all 8
  of `kmask_iq2xs`.
- **Real rows**, then, of each packing the lab decodes among each file's routed experts
  (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`): 128 rows, the packing's tensors in turn by
  layer with a random expert and row of each (`default_rng(type number)`), and one whole expert of
  each kind (gate, up, down) the packing has, from the middle of its tensors of that kind by layer,
  expert (37 layer + 11) mod 256. A gate's or up's expert is 512 rows of 2,048; a down's, 2,048 rows
  of 512.

| file | packing | its tensors (layers) | rows: 128 sampled, then whole experts | weights | differ |
|---|---|---|---|---|---|
| UD-IQ4_XS | Q4_K | 40 (40) | 2,176 (whole: down) | 1,114,112 | 0 |
| UD-IQ4_XS | Q5_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| UD-IQ4_XS | IQ4_XS | 80 (40) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| UD-Q6_K_XL | Q6_K | 120 (40) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-Q3_K | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-Q3_K | Q5_K | 2 (1) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-Q3_K | Q2_0 | 5 (3) | 3,200 (whole: gate, up, down) | 3,369,472 | 0 |
| GSQ-RCO-Q3_K | Q2_K | 42 (21) | 3,200 (whole: gate, up, down) | 3,367,936 | 0 |
| GSQ-RCO-Q3_K | Q3_K | 71 (34) | 3,200 (whole: gate, up, down) | 3,317,248 | 0 |
| UD-Q3_K_XL | Q4_K | 43 (41) | 3,200 (whole: gate, up, down) | 3,218,944 | 0 |
| UD-Q3_K_XL | IQ4_XS | 32 (16) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| UD-Q3_K_XL | IQ3_S | 48 (24) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ2_S | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-IQ2_S | IQ3_S | 30 (20) | 3,200 (whole: gate, up, down) | 3,300,352 | 0 |
| GSQ-RCO-IQ2_S | IQ3_XXS | 2 (2) | 2,176 (whole: down) | 1,114,112 | 0 |
| GSQ-RCO-IQ2_S | IQ2_XXS | 33 (18) | 3,200 (whole: gate, up, down) | 3,389,440 | 0 |
| GSQ-RCO-IQ2_S | IQ2_XS | 28 (17) | 3,200 (whole: gate, up, down) | 3,335,680 | 0 |
| GSQ-RCO-IQ2_S | IQ2_S | 15 (11) | 3,200 (whole: gate, up, down) | 3,288,064 | 0 |
| GSQ-RCO-IQ2_S | IQ1_S | 6 (3) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ2_S | IQ1_M | 6 (3) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-Q3_K_XXS | Q4_K | 4 (2) | 3,200 (whole: gate, up, down) | 3,309,568 | 0 |
| GSQ-RCO-Q3_K_XXS | Q2_0 | 24 (11) | 3,200 (whole: gate, up, down) | 3,389,440 | 0 |
| GSQ-RCO-Q3_K_XXS | Q2_K | 87 (36) | 3,200 (whole: gate, up, down) | 3,337,216 | 0 |
| GSQ-RCO-Q3_K_XXS | Q3_K | 8 (6) | 3,200 (whole: gate, up, down) | 3,260,416 | 0 |
| UD-Q2_K_XL | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| UD-Q2_K_XL | IQ4_XS | 16 (16) | 2,176 (whole: down) | 1,114,112 | 0 |
| UD-Q2_K_XL | IQ3_S | 24 (24) | 2,176 (whole: down) | 1,114,112 | 0 |
| UD-Q2_K_XL | IQ3_XXS | 80 (40) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| UD-IQ2_XXS | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| UD-IQ2_XXS | IQ3_XXS | 8 (8) | 2,176 (whole: down) | 1,114,112 | 0 |
| UD-IQ2_XXS | IQ2_XXS | 48 (24) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| UD-IQ2_XXS | IQ2_XS | 40 (32) | 3,200 (whole: gate, up, down) | 3,284,992 | 0 |
| UD-IQ2_XXS | IQ2_S | 24 (16) | 3,200 (whole: gate, up, down) | 3,334,144 | 0 |
| GSQ-RCO-Q3_K_XL | Q4_K | 6 (4) | 3,200 (whole: gate, up, down) | 3,275,776 | 0 |
| GSQ-RCO-Q3_K_XL | IQ4_XS | 39 (26) | 3,200 (whole: gate, up, down) | 3,275,776 | 0 |
| GSQ-RCO-Q3_K_XL | Q2_K | 8 (4) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-Q3_K_XL | Q3_K | 70 (33) | 3,200 (whole: gate, up, down) | 3,375,616 | 0 |
| GSQ-RCO-Q4_K_S | Q4_K | 22 (15) | 3,200 (whole: gate, up, down) | 3,280,384 | 0 |
| GSQ-RCO-Q4_K_S | IQ4_XS | 91 (37) | 3,200 (whole: gate, up, down) | 3,346,432 | 0 |
| GSQ-RCO-Q4_K_S | Q2_K | 2 (1) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-Q4_K_S | Q3_K | 8 (4) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ3_XXS | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-IQ3_XXS | IQ3_S | 66 (31) | 3,200 (whole: gate, up, down) | 3,317,248 | 0 |
| GSQ-RCO-IQ3_XXS | IQ3_XXS | 10 (6) | 3,200 (whole: gate, up, down) | 3,328,000 | 0 |
| GSQ-RCO-IQ3_XXS | IQ2_XXS | 11 (6) | 3,200 (whole: gate, up, down) | 3,389,440 | 0 |
| GSQ-RCO-IQ3_XXS | IQ2_XS | 9 (5) | 3,200 (whole: gate, up, down) | 3,384,832 | 0 |
| GSQ-RCO-IQ3_XXS | IQ2_S | 22 (11) | 3,200 (whole: gate, up, down) | 3,372,544 | 0 |
| GSQ-RCO-IQ3_XXS | IQ1_M | 2 (1) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ3_S | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-IQ3_S | IQ3_S | 91 (39) | 3,200 (whole: gate, up, down) | 3,321,856 | 0 |
| GSQ-RCO-IQ3_S | IQ3_XXS | 16 (9) | 3,200 (whole: gate, up, down) | 3,383,296 | 0 |
| GSQ-RCO-IQ3_S | IQ2_XXS | 4 (2) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ3_S | IQ2_XS | 2 (1) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ3_S | IQ2_S | 5 (3) | 3,200 (whole: gate, up, down) | 3,367,936 | 0 |
| GSQ-RCO-IQ3_S | IQ1_M | 2 (1) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-Q2_K_XL | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-Q2_K_XL | IQ3_S | 44 (27) | 3,200 (whole: gate, up, down) | 3,298,816 | 0 |
| GSQ-RCO-Q2_K_XL | IQ3_XXS | 5 (4) | 3,200 (whole: gate, up, down) | 3,288,064 | 0 |
| GSQ-RCO-Q2_K_XL | IQ2_XXS | 21 (11) | 3,200 (whole: gate, up, down) | 3,380,224 | 0 |
| GSQ-RCO-Q2_K_XL | IQ2_XS | 19 (10) | 3,200 (whole: gate, up, down) | 3,378,688 | 0 |
| GSQ-RCO-Q2_K_XL | IQ2_S | 28 (16) | 3,200 (whole: gate, up, down) | 3,364,864 | 0 |
| GSQ-RCO-Q2_K_XL | IQ1_S | 3 (2) | 3,200 (whole: gate, up, down) | 3,343,360 | 0 |

Every line: 0 weights differ; every command exited 0. Q6_K is not among the experts of the other
files, so its real rows are the UD-Q6_K_XL file's (unsloth's, of "The XL files"). The files whose
names begin GSQ-RCO are in `$R`, the others in `$U`; their sizes:

| file | bytes |
|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 |
| `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | 30,450,999,392 |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` | 16,614,736,160 |
| `Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf` | 19,360,743,520 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` | 13,386,391,840 |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf` | 14,460,526,880 |
| `Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf` | 16,161,538,144 |
| `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` | 11,876,524,128 |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf` | 18,772,705,568 |
| `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf` | 20,924,383,520 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 16,613,949,728 |
| `Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf` | 14,462,927,136 |

**The fixtures for the engine's tests.** `fixture` writes, of each packing a file holds, the rows it
always wrote (expert 5's first 48 rows and the last expert's last 24 of a gate or up, an expert's last
72 of a down, and a dense matrix's middle 16 and last 8, from the first layer that has one), now for
the new packings too; given the harness, it decodes each matrix with it as well and writes nothing
unless every weight is the same bits. The layout is the one the engine's tests read, unchanged (its
test `real_blocks_of_the_file` stops at the first matrix of a packing its `Kq::of` does not know, so
it takes these files once the engine decodes the new packings): the
UD-Q4_K_M and UD-IQ4_XS files' fixtures written anew are the same bytes as `$CQ/q4km/fixture.bin` and
`$CQ/iq4xs/fixture.bin` (`cmp`), and the GSQ-RCO-Q3_K, UD-Q3_K_XL and GSQ-RCO-IQ2_S fixtures were the
same bytes written from numpy 2.4.4 and from 2.5.5.

```
$PYCPU -I lab/kquants.py fixture $R/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf $CQ/lowbit/GSQ-RCO-Q3_K.kqfix $H
```

| fixture | bytes | SHA-256 | matrices | weights, ggml's bits |
|---|---|---|---|---|
| `$CQ/lowbit/GSQ-RCO-Q3_K.kqfix` | 4,525,372 | `17a418f330e59ea9...` | 18 | 983,040 |
| `$CQ/lowbit/UD-Q3_K_XL.kqfix` | 2,710,280 | `6e8e5a1cc663a9c6...` | 11 | 577,536 |
| `$CQ/lowbit/GSQ-RCO-IQ2_S.kqfix` | 7,040,756 | `92c098a8808bc422...` | 28 | 1,548,288 |
| `$CQ/lowbit/GSQ-RCO-Q3_K_XXS.kqfix` | 3,810,660 | `a4395b5612c557f9...` | 16 | 835,584 |
| `$CQ/lowbit/UD-Q2_K_XL.kqfix` | 2,600,832 | `8405d0c14c49923b...` | 13 | 552,960 |
| `$CQ/lowbit/UD-IQ2_XXS.kqfix` | 4,290,428 | `b95d4d7a4e56d626...` | 18 | 933,888 |
| `$CQ/lowbit/GSQ-RCO-Q3_K_XL.kqfix` | 3,701,080 | `1092278d5e2096c3...` | 15 | 798,720 |
| `$CQ/lowbit/GSQ-RCO-Q4_K_S.kqfix` | 3,535,148 | `b03718d55c8fb356...` | 14 | 761,856 |
| `$CQ/lowbit/GSQ-RCO-IQ3_XXS.kqfix` | 6,821,236 | `ce5a771d0b858265...` | 28 | 1,499,136 |
| `$CQ/lowbit/GSQ-RCO-IQ3_S.kqfix` | 6,741,532 | `6661bc60462d2754...` | 26 | 1,474,560 |
| `$CQ/lowbit/GSQ-RCO-Q2_K_XL.kqfix` | 6,975,072 | `d91727dc90395682...` | 29 | 1,536,000 |

**Found on the way.**
- IQ1_M's decoder takes its shift from `IQ1S_DELTA`, not `IQ1M_DELTA`; both are `0.125f`.
- Q3_K's decoder copies its 12 scale bytes into `uint32_t aux[4]`, shuffles them as words and reads
  the scales back as `int8_t` through the same array; IQ1_M's reads its scales as `uint16_t`. Both
  give these values on a little-endian processor only, and the lab follows them as little-endian.
- The comment over `dequantize_row_iq3_s` says 3.3125 bits a weight; `block_iq3_s` is 110 bytes,
  3.4375, as its own comment says.
- These files hold more packings among their experts than their names say (by their headers):
  block 40's (the drafting layer's) gate, up and down are Q4_K in each of the eleven; GSQ-RCO-Q3_K has
  Q5_K in one layer's gate and up; UD-Q3_K_XL, UD-Q2_K_XL, GSQ-RCO-Q3_K_XL and GSQ-RCO-Q4_K_S have
  IQ4_XS experts. Every packing among their experts is one the lab decodes, and none of them holds a
  dense matrix in any of the ten new packings.

**Not checked.**
- The engine's decoders of these packings, on the CPU or the GPU; `engine/src/kquant_grids.rs` was
  written but not compiled, nor its test run.
- Blocks whose fp16 scale is infinite or a NaN: left out of the random blocks.
- ggml built by another compiler (clang, MSVC) or for another processor (AArch64), or with the
  CPU backend's own decoders (ggml-cpu's vector paths); only the reference functions of ggml-quants.c
  were built. By the argument above, a fused build would give the same bits; it was not run on another
  processor.
- A big-endian processor, on which Q3_K's and IQ1_M's C code reads its scales otherwise.
- Dense matrices in these packings: none of the files has one, so the fixtures' dense rows are of the
  older packings.
- `lab/qwen4.py`, the 32-bit reference, on these files: it takes its decoders and block sizes from
  `lab/kquants.py`, so it should read them, but it was not run.
- The model files' SHA-256 against their source: not checked here; the sizes are those the download
  expected.

## The files with packings under 4 bits (2026-12-20)

The engine runs eleven more files of Qwen4-35B-A3B: three of unsloth's (UD-Q3_K_XL, UD-Q2_K_XL, UD-IQ2_XXS) and the
eight builds of ISTA-DASLab's GSQ-RCO, of 2.75 to 4.5 bits a weight by their makers' count. Their routed experts are
in the ten packings of the section above (Q2_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S),
by layer and by matrix, beside IQ4_XS, Q4_K and Q5_K. This section is the engine's: its decoders against ggml's
bits on real rows, each file's gate, how far each is from the 8-bit file, how fast each writes and reads, and what
they take of VRAM and RAM. One PC (`rig.json`), an RX 7900 GRE with its driver 26.12.1, one rig job at a time.

```
R=$MAIN/models/Qwen4-35B-A3B-GSQ-RCO-GGUF     # a build: $R/Qwen4-35B-A3B-GSQ-RCO-NAME-00001-of-00002.gguf
U=$MAIN/models/Qwen4-35B-A3B-UD-GGUF          # unsloth's: $U/Qwen4-35B-A3B-UD-NAME-00001-of-00002.gguf
MQ8=$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
```

### The files

From `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` at revision `38e9fe264223145a2c0b52e77d569da0a1161e9f` (license tag
`apache-2.0`) and `unsloth/Qwen4-35B-A3B-GGUF` at revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`; each first part's
SHA-256 was checked against the Hub's record after the download ([models.md](models.md) has every size and hash). A
GSQ-RCO build's second part is the n-gram table its repository keeps once for every build, in Q8_0
(`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, 21,760,487,616 bytes): the 8-bit file's second part byte for byte, here a hard
link to it under the build's name. Its makers recommend their table in BF16 (40.96 GB), with which they measured;
the engine does not read a BF16 n-gram table, and the Q8_0 one is the alternative their card names. unsloth's three
have UD-IQ4_XS's second part.

| file | bits a weight, its makers' | the first part, bytes | the routed experts, GB: in the file; as VRAM lays them out | experts: gate and up | experts: down | fixed weights in BF16 or a K-quant where the model's own files have Q8_0 |
|---|---|---|---|---|---|---|
| GSQ-RCO Q4_K_S | 4.50 | 20,924,383,520 | 16.94; 16.96 | IQ4_XS (32 layers), Q4_K (3), Q3_K (4), Q2_K (1) | IQ4_XS, Q4_K | 51 |
| GSQ-RCO Q3_K_XL | 4.00 | 18,772,705,568 | 14.79; 14.94 | Q3_K (29), IQ4_XS (7), Q2_K (4) | Q3_K, IQ4_XS, Q4_K | 51 |
| GSQ-RCO Q3_K (its makers' recommended) | 3.50 | 16,614,736,160 | 12.64; 12.78 | Q3_K (20), Q2_K (17), Q2_0 (2), Q5_K (1) | Q2_0, Q2_K, Q3_K | 51 |
| GSQ-RCO Q3_K_XXS | 3.00 | 14,460,526,880 | 10.55; 10.57 | Q2_K (28), Q2_0 (11), Q3_K (1) | Q2_0, Q2_K, Q3_K, Q4_K | 51 |
| GSQ-RCO IQ3_S | 3.50 | 16,613,949,728 | 13.12; 13.31 | IQ3_S (27), IQ3_XXS (7), IQ2_S (2), IQ2_XXS (2), IQ2_XS (1), IQ1_M (1) | IQ3_S, IQ3_XXS, IQ2_S | 95 |
| GSQ-RCO IQ3_XXS | 3.25 | 15,537,914,144 | 12.11; 12.25 | IQ3_S (18), IQ2_S (9), IQ2_XXS (5), IQ2_XS (4), IQ3_XXS (3), IQ1_M (1) | IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS | 101 |
| GSQ-RCO Q2_K_XL | 3.00 | 14,462,927,136 | 11.08; 11.17 | IQ2_S (11), IQ3_S (10), IQ2_XXS (9), IQ2_XS (8), IQ3_XXS (1), IQ1_S (1) | IQ1_S to IQ3_S | 101 |
| GSQ-RCO IQ2_S | 2.75 | 13,386,391,840 | 10.08; 10.14 | IQ2_XXS (15), IQ2_XS (9), IQ3_S (7), IQ1_M (3), IQ1_S (3), IQ2_S (3) | IQ2_XXS to IQ3_S | 101 |
| UD-Q3_K_XL | | 19,360,743,520 | 16.14; 16.24 | IQ3_S (24), IQ4_XS (16) | Q4_K | none |
| UD-Q2_K_XL | | 16,161,538,144 | 13.27; 13.32 | IQ3_XXS | IQ3_S (24), IQ4_XS (16) | 120 |
| UD-IQ2_XXS | | 11,876,524,128 | 9.31; 9.31 | IQ2_XXS (24), IQ2_XS (8), IQ2_S (8) | IQ2_XS (24), IQ2_S (8), IQ3_XXS (8) | 70 |

Beside their experts, every GSQ-RCO build holds attn_k, attn_v, ssm_beta_alpha, output_hc_up and the embedding in
BF16, and a drafting block (`blk.40`) in Q4_K, which the engine leaves on the drive as it does unsloth's (the head is
the stock model's own file). Its IQ builds hold attn_q, attn_output and ssm_out in IQ4_XS, Q4_K, Q5_K and Q6_K by
layer. UD-Q2_K_XL holds the shared expert's three matrices in Q5_K; UD-IQ2_XXS the attention's four projections and
ssm_out in Q6_K.

### What the engine gained

- **The ten packings on the CPU** (`engine/src/kquants.rs`): a decode step each in the frame the K-quants have, 16
  partial sums a row by fused multiply-add, the same bits on AVX-512, on AVX2 and one weight at a time. Each weight
  is ggml's f32 value: every product in these decoders is exact in f32 (the section above).
- **On the GPU** (`engine/src/kquant_kernels.rs`): a decode step each in the kernels' text, for a written token, a
  batch and a long piece's experts by expert; the IQ packings' lookup tables (256 to 2,048 entries, generated from
  ggml's header, `engine/src/kquant_grids.rs`) are constants of the kernel's text. A matrix takes in VRAM the bytes
  it takes in the file, but for Q3_K and IQ3_S: 112 bytes a block of 256 weights for the file's 110, so that a
  block's words fall on whole vectors.
- **VRAM's slots by layer** (`engine/src/qwen4/layout.rs`) where the layers' sizes do not fill whole buffers: a
  size's layers past its last whole buffer take the next size up. GSQ-RCO Q3_K's eight sizes of expert then put
  8,186 experts in VRAM at a context of 32,768 where slots of the largest held 5,696.
- **A long piece's experts by expert in the tuned shape** (`engine/src/kquant_many.rs`), below.
- **RAM at each expert's own size**, where a start asks for it (`KEYHOLE_RAM_ROOMS=1`; `engine/src/store.rs`,
  `own_rooms`), below.
- **A BF16 embedding**, read a row at a time as the other packings' rows are.
- **The fixed weights in their files' packings** (`engine/src/qwen4/open.rs`, `ByPacking`): products in BF16 and in
  the K-quants for the attention's projections, ssm_beta_alpha, ssm_out, output_hc_up and the shared expert, so that
  every file is exact to itself ("The fixed weights in their files' packings", below). Until then the load computed
  them in Q8_0 (`engine/src/qwen4/fit.rs`), which `KEYHOLE_FIT_Q8=1` still does.
- **`engine tune`'s search** read a file's header as the store has it, and stopped on a GSQ-RCO build ("not a whole
  number of blocks": BF16 attn_k and attn_v read as Q8_0 beside attn_q). It now reads the header as the load fits
  it (`engine/src/search/model.rs`): `engine tune` on GSQ-RCO Q3_K ended with exit 0 in 25 s, 111 kernels tried, "the
  defaults are best here". A projection whose parts are in two packings is searched by part, as the load computes it
  (`engine/src/search/writes.rs`).

### The decoders on real rows

`lab/kquants.py fixture` writes real rows of every packing a file holds, each weight ggml's own bits (the section
above). The engine's tests read such a file where `KEYHOLE_KQ_FIXTURE` names one:

```
KEYHOLE_KQ_FIXTURE=$CQ/lowbit/GSQ-RCO-Q3_K.kqfix cargo test --release --offline --manifest-path engine/Cargo.toml --lib real_blocks -- --nocapture
```

Over the eleven fixtures: 216 matrices, 7,824 rows, every weight the same bits from the engine's decoders as from
ggml's, and each row's product on the three CPU paths the same bits; the GPU's products of the same rows within 1e-5
of the CPU's, as for the older packings. A second test makes a matrix of each of the fourteen packings end with its
last page, the next page not there, and runs every CPU path over it with 1 to 9 inputs (`no_path_reads_past_its_matrix`):
none reads past its matrix's last byte, on Windows and on Linux (WSL).

### The gate

The lab's reference of each file as stored (`lab/qwen4.py` reads BF16 as BF16 and every K-quant as itself), over the
46-token prose prompt, 71 to 159 s a file as a rig job (one in two slices); then the engine against it, a step at a
time and as a batch:

```
$PYCPU -I lab/qwen4.py run $R/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf engine/fixtures/qwen-ref-prose-tokens.json $CQ/Q3_K/state 150
$PYCPU -I lab/qwen4.py model-check $CQ/Q3_K/state $CQ/Q3_K/model-check-prose.bin
KEYHOLE_TUNED=0 $E verify $R/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf $C4/warm-wiki-300.bin $CQ/Q3_K/model-check-prose.bin --vram-gb 9 --still [--batch 46]
```

| file | against its own reference: picks of 1,840 that differ; KL; the same most likely token of 46 | against the 8-bit file's reference: KL; the same token of 46 | hash, a step and `--batch 46` | its check file in `$CQ` (75,867,088 bytes), SHA-256 |
|---|---|---|---|---|
| UD-Q3_K_XL | none; −7.0e-10; 46 | 8.7e-3; 45 | `daf2f2585054ae49` | `UD-Q3_K_XL/`, `09955197...b88916` |
| UD-Q2_K_XL | none; 2.3e-10; 46 | 1.8e-2; 45 | `a924dbce46f8426d` | `UD-Q2_K_XL/`, `d574af2b...714b56` |
| UD-IQ2_XXS | none; 5.4e-10; 46 | 2.5e-2; 46 | `acb35a8928417615` | `UD-IQ2_XXS/`, `35d973d0...d83bad` |
| GSQ-RCO Q4_K_S | none; 1.3e-9; 46 | 7.0e-3; 45 | `032586e621ce7fbd` | `Q4_K_S/`, `631fab8f...9046c6` |
| GSQ-RCO Q3_K_XL | none; 1.2e-9; 46 | 1.2e-2; 45 | `75cd273a91991297` | `Q3_K_XL/`, `2d6916d6...62a067` |
| GSQ-RCO Q3_K | none; −2.2e-9; 46 | 1.9e-2; 43 | `4adf4dfd6a50d748` | `Q3_K/`, `446e0b08...91de20` |
| GSQ-RCO Q3_K_XXS | none; 1.2e-9; 46 | 2.0e-2; 44 | `f301e0d66b569e62` | `Q3_K_XXS/`, `b9702e99...637d20` |
| GSQ-RCO IQ3_S | none; 2.5e-9; 46 | 9.2e-3; 46 | `45d7fa331a63d7af` | `IQ3_S/`, `e9c0521c...60c292` |
| GSQ-RCO IQ3_XXS | none; −1.1e-9; 46 | 9.9e-3; 45 | `e73214eb4b1653b3` | `IQ3_XXS/`, `75c0ce7a...010706` |
| GSQ-RCO Q2_K_XL | none; 2.4e-9; 46 | 2.7e-2; 45 | `0f73c25812215d8b` | `Q2_K_XL/`, `0c2c62d7...bf216c` |
| GSQ-RCO IQ2_S | none; 2.3e-10; 46 | 2.6e-2; 45 | `da95289ab7c01991` | `IQ2_S/`, `44c12435...5fb618` |

On every file a step and a batch of 46 print the same hash. These are the hashes of the fixed weights in their files'
packings ("The fixed weights in their files' packings", below; 2026-12-20): every file is exact to itself. Beside
the 8-bit file's reference the GSQ-RCO K builds are a little further than with those weights in Q8_0 (Q3_K 1.9e-2 for
1.4e-2): the 8-bit file holds attn_k, attn_v and ssm_beta_alpha in Q8_0, and a build's BF16 ones are the model's
own, which the repack had made nearly that file's (rounded to nearest in numpy, GSQ-RCO Q3_K's blk.3.attn_k has the
8-bit file's scale in all 32,768 blocks and its codes in 32,595; blk.0.ssm_beta_alpha in 4,096 and 4,082 of 4,096). The
files the engine ran before keep theirs on this build, a step and `--batch 46` each:
UD-IQ4_XS `ccedd55e2892fec9`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_M `60a33d67c58763ac`, the 8-bit file
`e93550f604997915`, the IQ4_NL-experts file `2aeeb9fab5c7f800`. `cargo test`: 319 and 13 passed, none failed.

### The fixed weights in their files' packings

Until 2026-12-20 the load computed in Q8_0 every fixed weight it found in BF16 or a K-quant at a place where the
engine had a product in Q8_0 alone (`fit.rs`), and ten of the eleven files had some: a GSQ-RCO K build 51 tensors
(attn_k and attn_v, 10 layers each; ssm_beta_alpha, 30; output_hc_up), an IQ build 95 to 101 (the same, and attn_q,
attn_output and ssm_out in IQ4_XS to Q6_K by layer), UD-Q2_K_XL the shared expert's 120 (Q5_K), UD-IQ2_XXS the
attention's four and ssm_out, 70 (Q6_K). It cost 102 to 365 of the 1,840 picks and a KL of 2.3e-4 to 2.6e-3 from the
lab's reference of the file as stored.

Each such place now has a product of each packing a file has there (`open.rs`, `ByPacking`): BF16's (the router's
kernels, `k::bf16s`), each K-quant's (`quants::kproduct`, on the matrix units where the packing has codes there) and
Q8_0's as before. A layer's projection whose parts are in two packings (a GSQ-RCO build's Q8_0 attn_q beside its BF16
attn_k and attn_v, its attn_qkv_gate beside its BF16 ssm_beta_alpha) is a product of each part into the one row, the
Q8_0 part in the step's shapes chosen for the whole projection where a card's set has none for the part; the output
mixer's kernel of its three steps in one takes BF16 (`k::mixer_up_bf16`); a shared expert in a K-quant runs its
activation and its down product apart, the kernel of the two in one being Q8_0's. BF16 products take no matrix units
(their int8 codes cannot hold a BF16 weight): a long piece takes the batch's kernel, with a step's bits. A layer whose
tensors are all Q8_0 keeps its products and its bits. `KEYHOLE_FIT_Q8=1` repacks those tensors in Q8_0 as before, to
compare.

Every file is now exact to itself, as UD-Q3_K_XL was: every pick the lab's, the most likely token the lab's at 46 of
46 positions, a step and a batch of 46 the same hash (the gate's commands above):

| file | before, in Q8_0: picks of 1,840 apart; KL | now: KL | hash, a step and `--batch 46` |
|---|---|---|---|
| GSQ-RCO Q4_K_S | 182; 2.3e-4 | 1.3e-9 | `032586e621ce7fbd` |
| GSQ-RCO Q3_K_XL | 242; 6.3e-4 | 1.2e-9 | `75cd273a91991297` |
| GSQ-RCO Q3_K | 190; 2.6e-3 | −2.2e-9 | `4adf4dfd6a50d748` |
| GSQ-RCO Q3_K_XXS | 102; 1.9e-3 | 1.2e-9 | `f301e0d66b569e62` |
| GSQ-RCO IQ3_S | 328; 5.4e-4 | 2.5e-9 | `45d7fa331a63d7af` |
| GSQ-RCO IQ3_XXS | 365; 1.5e-3 | −1.1e-9 | `e73214eb4b1653b3` |
| GSQ-RCO Q2_K_XL | 212; 1.7e-3 | 2.4e-9 | `0f73c25812215d8b` |
| GSQ-RCO IQ2_S | 275; 7.4e-4 | 2.3e-10 | `da95289ab7c01991` |
| UD-Q2_K_XL | 167; 2.7e-4 | 2.3e-10 | `a924dbce46f8426d` |
| UD-IQ2_XXS | 282; 6.2e-4 | 5.4e-10 | `acb35a8928417615` |

The files the engine ran before keep their hashes, a step and `--batch 46` each: UD-IQ4_XS `ccedd55e2892fec9`,
UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_M `60a33d67c58763ac`, the 8-bit file `e93550f604997915`, the IQ4_NL-experts file
`2aeeb9fab5c7f800`, UD-Q3_K_XL `daf2f2585054ae49`. With `KEYHOLE_FIT_Q8=1` GSQ-RCO Q3_K prints `5173a54e56540389`,
GSQ-RCO IQ3_S `2d4ed39d6f7f58fc` and UD-Q2_K_XL `613093c230bdf562`, their hashes in Q8_0, with the load's line of
before ("repacked in Q8_0 as they load, 51 tensors ...").

What it costs, like for like: the third command of the next section (UD-IQ4_XS's kept 600 tokens after the code
prompt, with the head), the build before the products, then this one twice, then the one before:

| file | written, tok/s: before | now | experts in VRAM: before; now | the code prompt's read, tok/s: before; now |
|---|---|---|---|---|
| GSQ-RCO Q3_K | 215.77, 215.73 | 211.19, 211.85 (−2.0%) | 8,685; 8,669 | 1,601.03, 1,638.43; 1,623.39, 1,629.17 |
| GSQ-RCO IQ3_S | 197.11, 197.71 | 193.82, 193.97 (−1.8%) | 8,589; 8,701 | 1,522.14, 1,527.97; 1,522.14, 1,519.21 |
| UD-IQ2_XXS | 223.07, 222.19 | 219.96, 220.91 (−1.0%) | 10,240; 10,240 | 1,852.86, 1,939.32; 1,892.19, 1,887.60 |
| UD-Q2_K_XL | 208.97, 209.09 | 206.68, 204.54 (−1.6%) | 8,548; 8,579 | 1,649.85, 1,651.06; 1,621.07, 1,633.57 |

With `KEYHOLE_TIMES=1`, GSQ-RCO Q3_K's layers took 0.26 ms more a pass of one position (7.98 for 7.72) and 0.27 to
0.62 ms more a pass of two to eight. A projection in two packings is two products where it was one: 40 dispatches more
a pass on a GSQ-RCO build (its 10 attention layers and 30 linear ones), most of them small. The BF16 tensors take 25
MB more of VRAM than in Q8_0 (54 MB for 28.7). On the IQ builds and UD-IQ2_XXS the K-quant tensors take less than in
Q8_0 (IQ3_S: 112 experts more in VRAM), and their products take longer a byte in a step than Q8_0's; the shared
expert in Q5_K runs two kernels where Q8_0's runs one. The reads are the same within the spread of two runs, but
UD-Q2_K_XL's, 1.4% slower. One kernel for a projection's two packings is the next section. Not tried: `engine tune`'s
shapes for the new products (none was searched: they take the whole projection's or the defaults).

### A projection in two packings as one kernel

A projection whose parts a file holds in two packings was two kernels, so two dispatches of every step and of every
short run, and wgpu puts a barrier between two dispatches that write one buffer, here the projection's row: the card
ends the first before it starts the second. Those are the 40 dispatches more a pass of the section above. Some of
unsloth's files have had them since they ran: UD-IQ4_XS holds attn_qkv_gate in Q5_K and UD-Q5_K_M in Q6_K, each
beside a Q8_0 ssm_beta_alpha, two products in each of the 30 linear layers (UD-Q4_K_M and UD-Q3_K_XL hold both in
Q8_0, one product).

`k::joined` (`qwen4_kernels/joined.rs`) makes one kernel of the two parts' kernels, for a step and for each length of
short run (up to 8 positions): the first kernel's source as it is, the second's with the names it declares renamed and
its matrix at a fifth binding, and an entry point that gives the grid's first layers of z to the first kernel's code
and the rest to the second's, each workgroup at the place it has in a dispatch of its own. Each part's rows are
computed by the code that computed them, in the shape chosen for the part, so the bits are the same. Two kernels join
where their workgroups have the same number of threads; a length of run whose two do not join keeps its two kernels.
A batch's pieces (a prompt's read) keep the two kernels, whose dispatches are few and large there. The load says what
it joined ("a projection in two packings as one kernel for a step and a short run: the attention's for 6 of 6 lengths
of run; the linear attention's for 6 of 6 lengths of run", a count for each pair of packings its layers hold), and
`KEYHOLE_JOINED=0` gives each part its kernel, as before.

The gate's command, a step and `--batch` 2, 4, 5, 6 and 8 (UD-IQ4_XS and GSQ-RCO Q3_K also 46), each the file's hash:
UD-IQ4_XS `ccedd55e2892fec9` (its linear layers' projection joined at 6 of 6 lengths), UD-Q5_K_M `bca5f6ec7b18dfa3`
(5 of 6), GSQ-RCO Q3_K `4adf4dfd6a50d748` (the attention's and the linear attention's, 6 of 6 each), UD-IQ2_XXS
`acb35a8928417615` (6 of 6 each), GSQ-RCO IQ3_S `45d7fa331a63d7af` (its layers hold the parts in four pairs of
packings a projection: 6 of 6 for each but one of the linear attention's, 5). The other files a step each, their
hashes of the tables above: UD-Q2_K_XL and GSQ-RCO Q4_K_S, Q3_K_XL, Q3_K_XXS, IQ3_XXS, Q2_K_XL and IQ2_S (6 of 6 for
every pair of packings), and the files with nothing to join, UD-Q4_K_M, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q3_K_XL, the 8-bit
file and the IQ4_NL-experts file. `cargo test`: 323 and 13 passed.

Written, with the head: the app's Measure's writing run (`app/bench.mjs`: the code prompt's reply of 3,000 tokens, the
most likely token, the file as the app starts it at a context of 32,768), the build before, this one twice, the one
before. The bits are the same, so both builds write the same reply:

| file | written, tok/s: before | now | ms a pass: before; now | tokens a pass |
|---|---|---|---|---|
| UD-IQ4_XS | 264.29, 264.26 | 267.43, 267.66 (+1.2%) | 15.97; 15.77 | 4.22 |
| GSQ-RCO Q3_K | 349.79, 350.57 | 355.84, 356.05 (+1.6%) | 16.41; 16.15 | 5.75 |

**Measure's writing does not compare two builds whose bits differ**, as it does not compare two files: each writes
its own reply, and the head's drafts stay more in one text than in another. GSQ-RCO Q3_K with its fixed weights in
Q8_0 (`KEYHOLE_FIT_Q8=1`) wrote Measure's reply at 394.18 and 392.64 tok/s, 6.56 tokens a pass, and with them in their
packings at 354.40 and 353.82, 5.75 tokens a pass (both before the joined kernels): 10% apart. Each build was then made
to write the other's reply (`--save` and `--follow`, which keep every token's logits and are slower for it): the Q8_0
build's reply went at 344.03 tok/s from the Q8_0 build and 339.24 from the other (6.56 and 6.61 tokens a pass), the
other build's reply at 321.21 and 314.47 (5.78 and 5.75). On the same text the fixed weights in their packings cost
1.4 and 2.1%, about what the joined kernels give back; the rest of the 10% is the reply each build writes.

Drawn as the app's chat draws (`--temperature 1 --top-p 0.95 --top-k 20 --seed S` on the same command, seeds 1, 2 and
3, each seed on both builds), the replies went the other way twice:

| seed | fixed weights in Q8_0: tok/s; tokens a pass | in their packings: tok/s; tokens a pass |
|---|---|---|
| 1 | 262.33; 3.52 | 293.85; 4.20 |
| 2 | 226.06; 2.80 | 328.86; 4.85 |
| 3 | 257.33; 3.36 | 239.51; 3.19 |

Of the four replies, the most likely tokens' and three drawn, each build drafted two better: the head does not draft
worse with the weights in their packings. The text alone moved GSQ-RCO Q3_K's writing from 226 to 394 tok/s on one
prompt, so Measure's writing tells two builds apart only where their bits are the same.

Not checked: another card than the RX 7900 GRE (the joined kernel calls each part's code as a function, and a
compiler that gave a function other bits than an entry point would show at the gate); Linux; which lengths of run do
not join and why (one of UD-Q5_K_M's, one of GSQ-RCO IQ3_S's); the other files at the short runs' lengths; the reads,
which keep their kernels.

### How far from the 8-bit file, and how fast, like for like

The 8-bit file's exact run of 250 tokens after the code prompt and after the prose prompt kept, and each file
following it, as in "How far from the 8-bit file" above; then every file writing UD-IQ4_XS's kept reply of 600 tokens
after the code prompt with the drafting head's 4-bit copy, every token's logits compared, so that each writes the
same tokens. These runs are of the build before the fixed weights had their own products: with `KEYHOLE_FIT_Q8=1` a
file has the bits it had in them, and the section above says what the products cost:

```
KEYHOLE_TUNED=0 $E run $MQ8 $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --save KEPT-CODE     # and qwen-ref-prose-tokens.bin
KEYHOLE_TUNED=0 $E run FILE $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 16 --follow KEPT-CODE
KEYHOLE_TUNED=0 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 \
  $E run FILE $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 600 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --follow KEPT-600   # KEPT-600: UD-IQ4_XS's own run with --save
```

| file | KL from the 8-bit file on code (the same most likely token of 249) | on prose | experts in VRAM at the load, of 10,240 | written, tok/s: one order, then the other |
|---|---|---|---|---|
| UD-IQ4_XS | 1.77e-2 (240) | 3.64e-2 (242) | 6,156 | 196.56, 199.86 |
| UD-Q3_K_XL | 1.53e-2 (238) | 3.03e-2 (243) | 6,422 | 192.07, 195.59 (−2%) |
| UD-Q2_K_XL | 2.93e-2 (238) | 5.58e-2 (237) | 8,046 | 202.51, 204.91 (+3%) |
| UD-IQ2_XXS | 6.78e-2 (235) | 1.12e-1 (234) | 10,240 | 221.21, 223.26 (+12%) |
| GSQ-RCO Q4_K_S | 1.55e-2 (240) | 3.66e-2 (243) | 6,095 | 195.06, 199.42 (0%) |
| GSQ-RCO Q3_K_XL | 2.14e-2 (237) | 2.54e-2 (244) | 6,976 | 204.38, 206.53 (+4%) |
| GSQ-RCO Q3_K | 5.16e-2 (231) | 3.66e-2 (242) | 8,187 | 203.77, 212.59 (+5%) |
| GSQ-RCO Q3_K_XXS | 9.02e-2 (227) | 1.13e-1 (239) | 9,845 | 224.57, 224.26 (+13%) |
| GSQ-RCO IQ3_S | 3.21e-2 (231) | 2.80e-2 (244) | 8,097 | 194.57, 193.09 (−2%) |
| GSQ-RCO IQ3_XXS | 3.84e-2 (238) | 4.05e-2 (242) | 8,815 | 198.78, 200.77 (+1%) |
| GSQ-RCO Q2_K_XL | 5.73e-2 (232) | 6.06e-2 (241) | 9,584 | 200.72, 202.54 (+2%) |
| GSQ-RCO IQ2_S | 1.06e-1 (230) | 9.24e-2 (240) | 10,240 | 217.23, 217.85 (+10%) |

UD-IQ4_XS's 1.77e-2 and 3.64e-2 are the table's of "How far from the 8-bit file" again, to the digit. The speeds are
one run of each file in each order, in one sitting on the final build; in an earlier sitting three and four runs of
one file spread over 5 to 8%. The files under 4 bits write from 2% under UD-IQ4_XS to 13% over it on this card, where
VRAM holds 60% to all of each file's experts and RAM the rest: what a smaller file gains is the picks that VRAM
serves (94.2% of UD-IQ4_XS's written picks, 99.6% of GSQ-RCO Q3_K_XXS's, all of GSQ-RCO IQ2_S's and UD-IQ2_XXS's). A
reply of 3,000 tokens free-running does not compare two files: past the end of the code each model writes another
text, and one wrote the same Go file five times at 373 tok/s. The code prompt's 1,354 tokens, one piece, were read
in these runs at 1,047.61 and 1,062.38 tok/s by UD-IQ4_XS and faster by every other file: 1,259.84 and 1,272.45 by
GSQ-RCO Q4_K_S, the slowest of them, 1,521.02 and 1,555.03 by GSQ-RCO Q3_K, 1,840.51 and 1,859.02 by UD-IQ2_XXS,
whose experts are all in VRAM.

By the KL on these two replies unsloth's files are nearer the 8-bit file than the GSQ-RCO builds of their size
(UD-Q2_K_XL, 13.3 GB of experts: 2.93e-2 on code; GSQ-RCO IQ3_S, 13.1 GB: 3.21e-2; GSQ-RCO Q3_K, 12.6 GB: 5.16e-2). The
KL from an 8-bit file's output on 250 tokens is not what GSQ-RCO is fitted to: its makers report their builds
against the model at full precision on tasks (Q3_K 99.8% of its average over AIME25, GPQA-Diamond, LiveCodeBench v6
and DeepSWE 1.1, Q3_K_XXS 96.9%; IQ3_XXS 100.2% and IQ2_S 95.3% with Terminal-Bench 2.1 too, by their card). No task
was run here, on any file.

### A long prompt's read

Measure's read of 16,384 tokens (`engine/fixtures/qwen-long-16k.bin`, as the app starts a file, the kernels' times
on):

| file | read, tok/s: its experts by expert as built | in the tuned shape |
|---|---|---|
| UD-IQ4_XS | | 1,908 and 1,902 |
| GSQ-RCO Q3_K | 1,211 | 1,896 |
| UD-Q3_K_XL | 1,404 | 1,903 |
| GSQ-RCO IQ2_S | | 1,836 |

A long piece's experts go to the card's matrix units where every layer's packings have codes there (IQ4_XS, Q4_K,
Q5_K, Q6_K); a file with any other packing computes them by expert in the shader language. As built, those kernels
took 1.30 us an (expert, input) pair on GSQ-RCO Q3_K where UD-IQ4_XS's take 0.36 on the units. The shape a tune finds
for UD-IQ4_XS on AMD's cards (`kquant_many`'s `Many { pairs: 16, per: 1, group: 512, parts: 8 }`) serves the ten
packings unchanged, their decode steps in its text: `kquant_many::of_card` now gives it to a file with a packing the
units have no codes for. In `kbench xmany FILE 5` (`KBENCH_GROUP=N` picks the layers of one pair
of packings), a piece of 2,048 positions, the same bits in each shape:

| layers | us a pair: as built | the read's shape | AMD's shape |
|---|---|---|---|
| GSQ-RCO Q3_K's Q2_0 and Q3_K | 0.818 | 0.769 | 0.313 |
| GSQ-RCO IQ2_S's twelve pairs of packings | 0.963 to 1.132 | 1.194 to 1.455 | 0.322 to 0.419 |

A read of 8,830 tokens with its hot set pinned hashes the same with the tuned shape and with `KEYHOLE_KQ_MANY=0` on
GSQ-RCO Q3_K (`c2c6ed9595b407dc`) and GSQ-RCO IQ2_S (`26e89f225ec9f0ce`). On UD-Q3_K_XL it does only with
`KEYHOLE_BALANCE=0` (`a79d588a0dff5c7d`): the batch's balance prices a GPU pair by the kernels it has (0.0004 ms
for 0.00113), and sends other pairs to the CPU; a piece of 512 or more whose RAM experts go through the GPU's
scratch follows the balance, as on every file ([CONTRIBUTING.md](../CONTRIBUTING.md), "The gates").

### At the app's long context

A context of 262,144 with 16-bit keys and the old positions' keys in RAM, 14 GB of RAM for experts, the head: a
session-shaped read of 50,000 tokens ([qwen-read.md](qwen-read.md)), then 200 tokens of each file's own text:

| file | experts in VRAM | read, tok/s | written, tok/s | written picks in VRAM |
|---|---|---|---|---|
| UD-IQ4_XS | 5,218 | 1,883 | 124 | 75.2% |
| GSQ-RCO Q3_K | 6,820 | 1,899 | 160 | 87.6% |
| GSQ-RCO IQ2_S | 9,124 | 1,862 | 206 | 94.7% |

Each wrote its own 200 tokens, so the written speeds are not like for like; a long context's keys take VRAM from
the experts, and a smaller file keeps more of its experts there.

### RAM at each expert's own size

A slot of RAM set aside room for the largest gate, up and down of any layer. These files' layers differ by half
their bytes (GSQ-RCO Q3_K: 0.95 to 1.80 MB an expert, by `engine/src/store.rs`'s count of whole pages), so RAM's
experts would take up to 1.53 times their bytes:

| file | every expert in RAM, GB: at its own size | in slots of the largest |
|---|---|---|
| GSQ-RCO Q3_K | 12.76 | 19.50 |
| GSQ-RCO Q3_K_XXS | 10.67 | 15.39 |
| GSQ-RCO IQ2_S | 10.20 | 13.97 |
| GSQ-RCO Q2_K_XL | 11.21 | 13.97 |
| GSQ-RCO Q3_K_XL | 14.92 | 17.57 |
| UD-IQ2_XXS | 9.44 | 11.11 |
| GSQ-RCO IQ3_XXS | 12.23 | 13.97 |
| UD-Q3_K_XL | 16.27 | 17.57 |
| GSQ-RCO Q4_K_S | 17.07 | 18.25 |
| GSQ-RCO IQ3_S | 13.25 | 13.97 |
| UD-Q2_K_XL | 13.40 | 14.05 |

Where a start asks for it (`KEYHOLE_RAM_ROOMS=1`), for a file with a packing under 4 bits whose layers differ, the
store takes only the addresses of its slots (reserved, nothing committed), and a slot keeps the pages its own expert
takes: taken as the expert enters, locked by the thread that reads it from the drive (or before its copy from VRAM),
given back past the next expert's size. The RAM asked for holds as many experts as fit it whichever they are (the
largest counted first: `held`), so what the model reckons with RAM's count holds as before, and RAM's pages never
pass what was asked for. The lock is tried on that much RAM at the load as before, and given back. Unasked, and for
the files of 4 bits and more whatever is asked, every slot is whole as before: whole slots are locked once at the
load, and the GPU can take them as memory of its own for a long piece.

GSQ-RCO Q3_K with little of both, so that experts leave RAM for the drive: the code prompt read and 64 tokens written
with the head, every written token's logits kept.

```
KEYHOLE_RAM_ROOMS=1 KEYHOLE_TUNED=0 KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
  $E run $R/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 64 --ctx 32768 --ram-gb 5 --vram-gb 2 --head $HEAD4Q --draft 8 --save OUT
```

| | experts RAM holds | the prompt read, tok/s | written, tok/s | picks read from the drive |
|---|---|---|---|---|
| 5 GB, each expert at its own size (`KEYHOLE_RAM_ROOMS=1`) | 3,584 | 822.32 | 89.41 | 6.4% |
| 5 GB, whole slots | 2,625 | 794.50 | 74.47 | 9.6% |
| 6.8263 GB, whole slots | 3,584 | 843.76 | 90.87 | 6.4% |

The first and the third hold the same count, and their kept logits are the same file (`cmp`): where a slot's pages
are does not reach the output. At the same 5 GB the store holds 959 experts more, and the reply is written 20%
faster. (The third row is its second run: the first read the prompt at 384.55 tok/s, the same bits, its reads from
the drive slow that once; why was not looked for.)

What it costs is the first read after a load, when the experts a prompt uses and the load did not are read from
the drive and each one's pages are made as it comes: 15 to 23% of it here. The code prompt read right after the
load, whole slots and each expert at its own size, at 16 GB of RAM where either holds every expert:

| file | the code prompt read after the load, tok/s: whole slots (two runs) | each expert at its own size |
|---|---|---|
| UD-Q3_K_XL | 1,358.48, 1,377.54 | 1,051.13 |
| GSQ-RCO Q3_K | 1,521.02, 1,555.03 | 1,256.37 |
| GSQ-RCO Q3_K_XL | 1,318.44, 1,329.75 | 1,019.66 |
| GSQ-RCO IQ3_S | 1,423.74, 1,450.07 | 1,214.89 |

So it is not the engine's default: a PC whose RAM holds what VRAM lacks in whole slots loses that and gains
nothing. The app and `keyhole-cli` ask for it where whole slots of the start's RAM do not hold the experts VRAM lacks
(`app/fit.mjs`, `ramVars`); from a terminal `KEYHOLE_RAM_ROOMS=1` does. By the app's reckoning (with 1 GB to spare),
GSQ-RCO Q3_K then asks 14 GB of RAM on a PC of 24 GB with an 8 GB card and holds every expert; in slots of its largest
expert 4 GB of them were left to the drive there. A PC of 16 GB of RAM with a card of 6 to 12 GB still leaves 1 GB of
the smallest files' experts to the drive (UD-IQ2_XXS, GSQ-RCO Q3_K_XXS, Q2_K_XL, IQ2_S): the app gives the engine 8 GB
of RAM there.

### What did not work

- **The by-expert kernels as built, and the read's tuned shape, on the new packings**: 0.77 to 1.46 us a pair where
  AMD's `kquant_many` shape takes 0.31 to 0.42; the long read 25 to 35% slower than UD-IQ4_XS's until the shape
  was given to them (above).
- **A free-running reply as a speed comparison** between files (above).
- **Step kernels' shapes of their own**: `engine tune` on GSQ-RCO Q3_K found none clearly faster than the defaults.
- **A slot's pages locked as its expert enters, by the thread that asks for it**: the code prompt right after a load
  read at 793 tok/s on UD-Q3_K_XL for 1,370 in whole slots (1,010 for 1,564 on GSQ-RCO Q3_K, 943 for 1,454 on
  GSQ-RCO IQ3_S), the model's thread making each expert's pages while the card waited: 25.0 ms a layer "waiting for
  the drive" for 3.9. The reading thread locks them now, and the mode is asked for (above).
- **A slot's pages given back as its expert leaves for VRAM**: the GPU's copy of that expert may still read them, and
  the first run ended with a fault. Such a slot keeps its pages until the next expert takes it.

### Not checked

- The products of the fixed weights in their files' packings on another card, and in shapes `engine tune` found
  for them. OpenUncensored's 8-bit file, whose 30 BF16 ssm_beta_alpha tensors now take BF16's product (its 121 BF16
  mixer tensors are still repacked in Q8_0), beyond one run.
- The files on an NVIDIA card, on Linux, or on a PC without AVX-512: the CPU's three paths give the same bits in
  the tests, and the store's memory calls and the test of reads past a matrix pass in WSL; no file was run there.
  The tuned shape for a long piece's experts is AMD's: another maker's card takes the kernels as built, or a tune's.
- RAM at each expert's own size on a PC that needs it: run here only with `--ram-gb` and `--vram-gb` set low, and
  on Linux not at all (its memory calls are tested by themselves). A load with it takes about 3 s longer, the lock's
  trial; a long piece's RAM experts then never go to the GPU from their slots.
- The matrix units for the layers of a mixed file that have codes there (GSQ-RCO Q4_K_S's 32 layers of IQ4_XS): the
  whole file computes a long piece's experts by expert.
- Never waiting, the head against the lab's, a budget of 8, going back to a checkpoint, on any of the eleven.
- Answers to tasks, on any file; the makers' figures are theirs.
- GSQ-RCO's n-gram table in BF16, and the drafting block inside the GSQ-RCO files.
- The 1-bit files of unsloth (UD-IQ1_S, UD-IQ1_M): their packings are among the ten, and the files were not
  downloaded.

## Two more distances from the 8-bit file, and the loads against the catalog (2026-12-21)

The engine of release 0.1.22, one job at a time on the PC of `rig.json`, one run of each command unless a second is
named. Besides the variables above:

```
E=$C/release/target/release/keyhole-engine.exe                        # the engine of release 0.1.22
UNC=$MAIN/models/Qwen4-35B-A3B-Uncensored-GGUF                         # the uncensored copy's two files (results/qwen4-35b.md)
# MQ8 and MFLASH: Flash-Next's 8-bit and IQ4_NL files, MQ4 and MQ4E Qwen4-35B-A3B's, as README.md defines them
```

### The uncensored copy and Flash-Next, each against its own 8-bit file

As in "How far from the 8-bit file" above: the 8-bit file's exact run of 250 tokens after the code prompt and after the
prose prompt kept, the most likely token, no head, and the file with 4-bit experts following it. The engine prints, for
the 249 positions after the first, how many have the same most likely token in both files, and the mean of KL(8-bit
file ‖ 4-bit file):

```
KEYHOLE_TUNED=0 $E run $UNC/Qwen4-35B-A3B-Uncensored-Q8_0.gguf $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --save KEPT-CODE
KEYHOLE_TUNED=0 $E run $UNC/Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 16 --follow KEPT-CODE
# the stock pair the same way, $MQ4 and $MQ4E, in the same sitting

KEYHOLE_MMA=0 KEYHOLE_SPARE_GB=0.6 $E run $MQ8 $WARMQ $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --save KEPT-CODE
KEYHOLE_MMA=0 KEYHOLE_SPARE_GB=0.6 $E run $MFLASH $WARMQ $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --follow KEPT-CODE
# each again with $F/qwen-ref-prose-tokens.bin for prose
```

Flash-Next's runs have the variables and flags of the words `qwen-q8` and `qwen-exact` (`chat.sh`): exact, 24 GB of
RAM, a long piece's products off the card's matrix units. `qwen-exact` drafts with the head, which does not change
exact mode's text; these runs did without it, as every distance on this page did.

| files | code: the same most likely token of 249, KL | prose |
|---|---|---|
| Qwen4-35B-A3B-Uncensored: the IQ4_NL-experts file from its 8-bit file | 244 (98.0%), 9.37e-3 | 239 (96.0%), 2.31e-2 |
| Qwen4-35B-A3B: the IQ4_NL-experts file from the 8-bit file, the same sitting | 240 (96.4%), 1.67e-2 | 243 (97.6%), 3.86e-2 |
| Qwen3.8-Flash-Next: the IQ4_NL file from the Q8_0 file | 242 (97.2%), 3.23e-2 | 232 (93.2%), 2.54e-2 |

- The stock pair's prose figure is this page's to the digit. Its code figure is the one of that file's own record
  (`results/qwen4-35b.md`: 241 of 249, 1.68e-2), not the 1.37e-2 of the table above, whose kept 8-bit run was another
  day's (that table says so); the catalog's `kl` for the IQ4_NL-experts file is the table's 1.37e-2.
- The uncensored 8-bit file following its own kept code run: 249 of 249, KL 3.29e-13. Its load held 3,349 experts in
  VRAM for the kept run's 3,359, and a long piece's sums follow what RAM holds, hence not 0: the kept runs are what this
  build computes.
- The uncensored pair is nearer than the stock pair on both texts: 44% less KL on code, 40% less on prose. Each pair
  follows its own 8-bit file's reply, so the two rows differ in their replies as well as in their files. The uncensored
  file's expert gate and up matrices are the stock file's IQ4_NL bytes; its down matrices differ in 26 layers
  (`results/qwen4-35b.md`, "An uncensored copy in the 4-bit-experts layout").
- `results/qwen-q8.md` measured Flash-Next the other way: the 8-bit file following the IQ4_NL file's kept replies, 234
  of 249 (94.0%) and KL(4-bit ‖ 8-bit) 8.04e-2 on code, 226 (90.8%) and 3.74e-2 on prose. Those are other replies and
  the KL the other way round, so the numbers do not compare one for one.
- Flash-Next's 8-bit file wrote the kept replies at 10.40 tok/s (code) and 8.99 (prose), 11.1% and 13.1% of the
  written picks read from the drive; each run took 71 and 56 s, its load included. The IQ4_NL file followed them at 29.90
  and 30.00 tok/s.

### The loads against the catalog's counts

`app/models/catalog.mjs` gives each file `fit.vram`, the experts the records' loads held in VRAM on a 16 GB card at a
context of 32,768, and `app/fit.mjs` reckons a PC's RAM default, the experts left to the drive, and whether a file fits,
from it. Each start word of the catalog whose file is on this PC (the six Swift files other than IQ4_XS are not) was
started as the app's Measure starts its first run, writing 1 token for its 3,000: `plan` of `app/engine/modes.mjs` for
the word, `ramVars` of `app/fit.mjs` for this PC, a context of 32,768, the code prompt (`app/bench.mjs`, `runArgs`).
Just before each, the VRAM other programs held, read as Measure reads it (`othersNow`). The load line gives the count
and the VRAM used of the driver's budget:

| file | word | `fit.vram` | the load | difference | VRAM used of the budget, GB | other programs, GB | RAM asked, GB |
|---|---|---|---|---|---|---|---|
| UD-IQ4_XS | `qwen4-35b-iq4xs` | 6,159 | 6,359 | +3.2% | 14.90 of 15.52 | 1.11 | 10 |
| UD-Q3_K_XL | `qwen4-35b-q3kxl` | 6,422 | 6,607 | +2.9% | 14.84 of 15.53 | 1.08 | 10 |
| UD-Q5_K_M | `qwen4-35b-q5km` | 4,452 | 4,590 | +3.1% | 14.92 of 15.52 | 1.31 | 16 |
| UD-Q4_K_M | `qwen4-35b-q4km` | 4,372 | 5,209 | +19.1% | 14.80 of 15.51 | 1.13 | 16 |
| Q8_0-experts-IQ4_NL | `qwen4-35b-q4` | 5,400 | 5,779 | +7.0% | 14.72 of 15.52 | 1.22 | 11 |
| UD-Q4_K_XL | `qwen4-35b-q4kxl` | 4,411 | 5,020 | +13.8% | 14.87 of 15.52 | 1.12 | 16 |
| UD-Q5_K_XL | `qwen4-35b-q5kxl` | 3,885 | 4,387 | +12.9% | 14.92 of 15.52 | 1.10 | 19 |
| UD-Q6_K_XL | `qwen4-35b-q6kxl` | 3,885 | 4,020 | +3.5% | 14.92 of 15.44 | 1.03 | 19 |
| UD-Q2_K_XL | `qwen4-35b-q2kxl` | 8,046 | 8,351 | +3.8% | 14.91 of 15.49 | 1.18 | 8 |
| UD-IQ2_XXS | `qwen4-35b-iq2xxs` | 10,240 | 10,240 | 0 (all) | 14.45 of 15.55 | 1.27 | 8 |
| GSQ-RCO Q3_K | `qwen4-35b-gsq-q3k` | 8,187 | 8,477 | +3.5% | 14.95 of 15.55 | 1.06 | 8 |
| GSQ-RCO Q3_K_XL | `qwen4-35b-gsq-q3kxl` | 6,976 | 7,240 | +3.8% | 14.93 of 15.55 | 1.08 | 9 |
| GSQ-RCO Q4_K_S | `qwen4-35b-gsq-q4ks` | 6,095 | 6,284 | +3.1% | 14.88 of 15.42 | 1.18 | 10 |
| GSQ-RCO Q3_K_XXS | `qwen4-35b-gsq-q3kxxs` | 9,845 | 10,091 | +2.5% | 14.83 of 15.63 | 1.26 | 8 |
| GSQ-RCO IQ3_XXS | `qwen4-35b-gsq-iq3xxs` | 8,815 | 9,321 | +5.7% | 15.02 of 15.63 | 0.54 | 8 |
| GSQ-RCO IQ3_S | `qwen4-35b-gsq-iq3s` | 8,097 | 8,551 | +5.6% | 15.01 of 15.63 | 0.54 | 8 |
| GSQ-RCO Q2_K_XL | `qwen4-35b-gsq-q2kxl` | 9,584 | 10,155 | +6.0% | 15.03 of 15.63 | 0.54 | 8 |
| GSQ-RCO IQ2_S | `qwen4-35b-gsq-iq2s` | 10,240 | 10,240 | 0 (all) | 15.02 of 15.63 | 0.54 | 8 |
| Q8_0 | `qwen4-35b-exact` | 2,680 | 2,887 | +7.7% | 15.03 of 15.63 | 0.54 | 21 |
| Q8_0 | `qwen4-35b` (never waiting) | 2,680 | 2,964 | +10.6% | 15.02 of 15.63 | 0.54 | 21 |
| Uncensored Q8_0 | `qwen4-35b-unc-q8` | 2,680 | 2,848 | +6.3% | 14.98 of 15.52 | 0.55 | 21 |
| Uncensored Q8_0-experts-IQ4_NL | `qwen4-35b-unc` | 5,207 | 5,820 | +11.8% | 14.79 of 15.55 | 0.79 | 12 |
| Swift IQ4_XS | `qwen4-35b-swift` | 6,159 | 6,344 | +3.0% | 14.87 of 15.54 | 0.76 | 10 |
| Flash-Next IQ4_NL | `qwen` (never waiting) | 3,400 | 2,390 | −29.7% | 14.98 of 15.57 | 0.76 | 21 |
| Flash-Next IQ4_NL | `qwen-exact` | 3,400 | 2,201 | −35.3% | 14.93 of 15.57 | 0.83 | 21 |
| Flash-Next Q8_0 | `qwen-q8` | 1,800 | 1,649 | −8.4% | 14.92 of 15.56 | 0.79 | 21 |

Four of them loaded again a quarter of an hour later, other programs holding 0.67 to 0.82 GB: UD-IQ4_XS 6,397,
UD-Q4_K_M 5,298, UD-Q5_K_M 4,562, GSQ-RCO IQ3_S 8,409, within 1.7% of the first loads, the budget 15.53 to 15.59 GB.

Every file of Qwen4-35B-A3B whose experts do not all fit held more than the catalog says: 2.5% to 19.1% more, the most
on UD-Q4_K_M, UD-Q4_K_XL and UD-Q5_K_XL. Why was not looked into. Flash-Next's files held fewer: its two words with
the head 30% and 35% fewer, where this section's distance runs, without the head, held 3,198 and 3,519 experts of the
IQ4_NL file (batches of up to 1,354 and of up to 46), near the catalog's 3,400; the Q8_0 file, whose word has no head,
8% fewer: its loads for the code prompt held 1,649 here and 1,657 in the distance run, its load for the prose prompt
1,806, near the catalog's 1,800.

Then `fit(file, pc, ctx)` of `app/fit.mjs`, each file's object copied with the load's count as `fit.vram` (the catalog
not changed), against the same with the catalog's count: on this PC as `app/pc.mjs` reads it (33.91 GB of RAM, a card
of 17.16 GB), and on made-up PCs `{ ram, gpu: { bytes } }` of 16 GiB of RAM and an 8 GiB card, 24/8, 32/12, 32/16 and
64/24; at each PC's own context (Qwen4-35B-A3B's: 49,152 on the 8 GiB cards, 131,072 on the others), at 32,768 and
at 262,144.

`fits` changes for no file, on no PC, at none of the three contexts. The RAM default or the experts left to the drive
change in 178 of the 468 cases, by 1 to 3 GB but for one of 4 (below); 1 GB less in most. At each PC's own context
(blank: no change; GB):

| file (word) | this PC | 16/8 | 24/8 | 32/12 | 32/16 | 64/24 |
|---|---|---|---|---|---|---|
| UD-IQ4_XS | RAM 14 to 13 | | | | RAM 14 to 13 | |
| UD-Q5_K_M | | | | | | RAM 12 to 11 |
| UD-Q4_K_M | RAM 20 to 18 | drive 14 to 12 | drive 8 to 6 | drive 2 to 1 | RAM 20 to 18 | RAM 12 to 10 |
| Q8_0-experts-IQ4_NL | | | | RAM 20 to 19 | | |
| UD-Q4_K_XL | RAM 20 to 19 | drive 14 to 13 | drive 8 to 7 | drive 2 to 1 | RAM 20 to 19 | RAM 12 to 10 |
| UD-Q5_K_XL | | drive 17 to 16 | drive 11 to 10 | drive 5 to 4 | | RAM 15 to 13 |
| UD-Q6_K_XL | | | | | | RAM 15 to 14 |
| UD-Q2_K_XL | | | RAM 16 to 15 | RAM 15 to 14 | | |
| GSQ-RCO Q3_K | RAM 14 to 13 | | | | RAM 14 to 13 | |
| GSQ-RCO Q4_K_S | RAM 15 to 14 | | | | RAM 15 to 14 | |
| GSQ-RCO IQ3_XXS | RAM 10 to 9 | | | | RAM 10 to 9 | |
| GSQ-RCO IQ3_S | RAM 10 to 9 | | | RAM 15 to 14 | RAM 10 to 9 | |
| GSQ-RCO Q2_K_XL | RAM 9 to 8 | | | | RAM 9 to 8 | |
| Q8_0 (both words), Uncensored Q8_0 | drive 10 to 9 | | | | drive 10 to 9 | RAM 24 to 23 |
| Uncensored Q8_0-experts-IQ4_NL | RAM 16 to 15 | | | RAM 20 to 19 | RAM 16 to 15 | |
| Swift IQ4_XS | | | | | RAM 14 to 13 | |
| Flash-Next IQ4_NL (both words) | drive 45 to 47 | | | | drive 45 to 47 | drive 2 to 5 |
| Flash-Next Q8_0 | drive 105 to 106 | | | | drive 105 to 106 | drive 62 to 63 |

UD-Q3_K_XL, UD-IQ2_XXS, GSQ-RCO Q3_K_XL, Q3_K_XXS and IQ2_S change nothing there. At 32,768 and 262,144 the changes are
of the same kind and size, with one the other way: GSQ-RCO Q3_K_XXS on 24/8 at 32,768, RAM 12 to 16 GB. With more of
its experts in VRAM, whole slots of RAM hold the rest within that PC's room, so the reckoning no longer keeps each
expert at its own size (`KEYHOLE_RAM_ROOMS`) and asks for whole slots, which take more. With the counts of the second
loads the changes are the same but for a few cells at a whole GB's edge: UD-Q4_K_M leaves 1 GB less to the drive on
16/8 and 24/8 at 32,768 and 262,144 than with its first load's count; GSQ-RCO IQ3_S's RAM change on this PC and on
32/16 at their own context, and its drive's on 16/8 at 32,768, are gone; UD-IQ4_XS's drive on 16/8 at 32,768 goes
from 7 to 6.

### An 8 GB laptop's count, and the VRAM other programs hold (2026-12-21)

A laptop of 16 GB (15.4 GiB as Windows counts it) with an RTX 3070 Laptop GPU of 8 GB beside the Radeon of its Ryzen 9
5900HS showed the app's Models page as a PC of a 16 GB card would see it. `app/pc.mjs` read the GPU from the registry
alone, and took the engine's answer (`keyhole-engine gpu`) only for an integrated GPU; that laptop's registry gave no
memory for the RTX, so the app had no GPU, its side bar named none, its VRAM bar was drawn on the engine's budget of
7.60 GB, and `app/fit.mjs` reckoned a 16 GB card for every file: UD-IQ4_XS fits with 10 GB of RAM, 6,159 experts in VRAM
at the load, an auto context of 131,072. The app's start of UD-IQ4_XS at 49,152 there, with the vision file and the
head, held 1,746 experts in VRAM, 5,826 in RAM (10 GB locked) and 2,668 on the drive (its side bar).

With the GPU read, the reckoning gave 1,118 at the load: the catalog's 6,159 less the 8 GiB the card lacks, at 1,703,936
bytes a slot (5,041). A load of the same file at 32,768 as Measure starts it, with other programs holding none of that
card's VRAM, held 1,731 (`app/tests/bench-runs/rtx-3070-laptop-write.txt`). The 613 experts between them are about
1.04 GB: the catalog's counts carry the VRAM the records' card had in other programs' hands, 1.11 GB in the loads above.
`app/fit.mjs` now moves a count by what this PC's own other programs hold (`gpu.others`, read as Measure reads it, while
no engine runs) against 1.0 GB, the same where they are not measured. The figures it gives for UD-IQ4_XS, in `node`
with `fit()` of `app/fit.mjs` and `{ ram: 15.4 * 2 ** 30, gpu: { bytes: 8 * 2 ** 30, others } }`:

| on that laptop, at 49,152 | experts in VRAM at the load | with the context full | RAM default | drive |
|---|---|---|---|---|
| no GPU read, as the app saw it | 6,159 (a 16 GB card's) | 4,981 | 10 GB | 0: fits |
| the GPU read, other programs not measured | 1,118 | 0 | 10 GB | 7 GB |
| the GPU read, other programs holding none | 1,705 | 527 | 10 GB | 7 GB |
| its own load, 1,746 (`fitHere`, this PC's loads.json) | 1,746 | 568 | 10 GB | 6 GB |

The same reckoning keeps its 1 GB more for the RAM default and no longer for whether a file fits: UD-IQ2_XXS's 10,240
experts take 9.5 GB, the laptop leaves 10, and the page said "reads 1 GB from the drive" (its `need` of 11 GB, and a
drive figure of at least 1). Without the GPU's memory the reckoning no longer stands in a 16 GB card: no file fits or
not, the context is 32,768, the RAM default what the PC leaves.

Not checked: a laptop whose RTX drives its screen (other programs then hold its VRAM, which the app now reads); the
counts of loads at other contexts on that laptop; cards other than these two.

### Not checked

- The distances once only, on two texts, with the most likely token; the uncensored pair against the stock pair on
  the same reply; Flash-Next's head with `--follow`; answers to tasks.
- The loads at contexts other than 32,768, with settings other than the app's defaults, on another card, and through
  the app's own Measure (its plan and flags were run from a terminal here).
- Why the loads hold more experts than the catalog's counts, and whether the catalog should take them.

### What did not work

Nothing failed: every `--save` and `--follow` ran to its end and every load to its first token.
