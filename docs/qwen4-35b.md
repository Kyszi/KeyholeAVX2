# Qwen4-35B-A3B on the engine

Qwen4-35B-A3B is Qwen3.8-Flash-Next's architecture (`qwen4exp`, [qwen4exp.md](qwen4exp.md)) made smaller:
the same layers in the same order, hyper-connections, the n-gram layer, the sparse attention's
indexer and a drafting head, with fewer and narrower parts. The engine runs it on Flash-Next's path,
exact and never waiting, with and without its head; this page says what differs from Flash-Next,
what the engine does about it, how the result was checked against the lab's reference, and what was
not checked. The speeds of the day are in [results/now.md](../results/now.md); every measurement is in
[results/qwen4-35b.md](../results/qwen4-35b.md), read from its "What holds today". This page cites
[qwen4exp.md](qwen4exp.md) as "Flash §n".

Sections:

- [1. The files](#1-the-files)
- [2. Against Flash-Next](#2-against-flash-next)
- [3. What the engine reads differently](#3-what-the-engine-reads-differently)
- [4. The tokenizer](#4-the-tokenizer)
- [5. The chat format](#5-the-chat-format)
- [6. The gate](#6-the-gate)
- [7. The drafting head](#7-the-drafting-head)
- [8. Pictures](#8-pictures)
- [9. The experts in 4 bits](#9-the-experts-in-4-bits)
- [10. An uncensored copy](#10-an-uncensored-copy)
- [11. Swift-Qwen4-35B-A3B](#11-swift-qwen4-35b-a3b)
- [12. Not checked](#12-not-checked)

## 1. The files

unsloth's Q8_0 conversion, `unsloth/Qwen4-35B-A3B-GGUF` at revision
`85a51187d937d87d799be9a10fa30732ee31432c`, license Apache-2.0 (the header's `general.license`), in
`models/Qwen4-35B-A3B-GGUF/`. Each file's SHA-256, computed here with Python's `hashlib` over the
whole file, is the one the hub lists:

| file | bytes | SHA-256 | what it holds |
|---|---|---|---|
| `Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` | 38,232,743,776 | `f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8` | everything but the n-gram table, the drafting layer (block 40) included |
| `Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` | the n-gram table (`per_layer_token_embd`) alone |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2,006,805,984 | `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6` | the drafting head: block 40, the embedding and the output matrix; its release of 2026-12-07, at the repository's revision `252c8a4` (the release before it, `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89`, is the one the measurements before 2026-12-08 used: [results/qwen4-35b.md](../results/qwen4-35b.md), "The drafting head of 2026-12-07") |
| `mmproj-F16.gguf` | 899,283,200 | `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` | the vision part (not read, section 8) |

Every tensor is Q8_0 but for the norms, the router, the convolutions and the recurrent layers' small
vectors (F32), the n-gram layer's convolution (`ple_conv1d`, F16) and the indexer's two projections
(BF16): 553 Q8_0 tensors, 335 F32, 22 BF16 and one F16 in the first file. No type is new to the
engine: Flash-Next's 8-bit file has the same ones ([results/qwen-q8.md](../results/qwen-q8.md)).
The same repository's six smaller files, unsloth's UD files, hold the experts and some fixed weights
in K-quants and IQ4_XS: [quants.md](quants.md) says what they hold, how close and how fast each is.

`MQ4` in the commands below is the first file, `HEAD4` the head's file, `C4` is
`results/cache/qwen4-35b`; the other variables are those of [results/README.md](../results/README.md).

## 2. Against Flash-Next

Every size from the files' headers (`qwen4exp.*`):

| | Qwen4-35B-A3B | Flash-Next |
|---|---|---|
| layers (linear attention, sparse attention) | 40 (30, 10), and block 40 the drafting layer | 48 (36, 12); the head in its own file |
| width d, the mixers' low rank | 2048, 256 | 2560, 320 |
| attention heads (key-value), head size | 16 (2), 256 | 24 (2), 256 |
| linear attention: key heads, value heads | 16, 32 | 16, 48 |
| experts, used, width; one expert | 256, 8, 512; 3 × 1,114,112 = 3,342,336 bytes (Q8_0) | 512, 10, 640; 2,764,800 bytes (IQ4_NL) |
| all experts | 10,240, 34.2 GB | 24,576, 67.9 GB |
| shared expert width | 512 | 640 |
| n-gram table: heads × rows, row width, type | 16 × about 1e7, 128, Q8_0: 21.8 GB in its own file | 16 × about 1e7, 160, Q4_0, in the file with the embedding |
| indexer | 4 heads of 128, top 2,048, blocks of 4 | the same |
| rotary dims, base | 64 of 256, 1e7 | the same |
| vocabulary, end token | 248,320, 248,046 | the same |
| context | 1,048,576 (header) | the same |

The rest is Flash-Next's arithmetic with these sizes: the mixers (Flash §5), the linear attention with
its σ output gate (Flash §6), the attention and its indexer (Flash §7), the n-gram lookup at layer 1
(Flash §8, with 16 heads of 128 rows where Flash-Next's rows are 160), the MoE (Flash §9) and the
output mixer. The lab's reference (`lab/qwen4.py`) reads every size from the header and computes the
same formulas; the engine's kernels take the sizes as constants of each kernel.

A token reads all of its fixed weights (about 2.5 GB at Q8_0, by the tensor table: some 50 MB a
linear-attention layer, 45 MB an attention layer, 0.54 GB the output matrix; Flash-Next's 4-bit file
4.6 GB) and 8 experts in each of 40 layers (320 picks, 1.07 GB; Flash-Next 480 picks, 1.33 GB). VRAM
and 24 GB of RAM hold nearly all of the 10,240 experts, so few tokens read the drive
(results/qwen4-35b.md).

## 3. What the engine reads differently

Four things, each in `engine/src/qwen4/open.rs` unless named; none of them changes what Flash-Next's
files load.

- **The drafting layer is in the model's file.** `block_count` is 41 and `nextn_predict_layers` 1:
  the model's layers are the blocks less that one (also in `store.rs`, which counts the experts' layers,
  and `lab/qwen4.py`). Block 40's tensors are left on the drive: they are the head's, which comes from
  the head's file when one is given. Flash-Next's main file has no `nextn_predict_layers` key.
- **The n-gram table is Q8_0 and in a file of its own.** The rows of the n-gram layer are read from the
  drive for every token (Flash §8, the engine's `rows_ask`); here a row is 128 weights in 136 bytes
  (Q8_0) where Flash-Next's is 160 in 90 (Q4_0), and the rows are read from the second file with
  readers of their own (`ngram_reads` beside `row_reads`, `rows.rs`). Flash-Next's rows still come from
  the embedding's file through the one set of readers.
- **The head is Q8_0.** Flash-Next's head file is Q4_0 throughout but for its norms and indexer; this
  one is Q8_0. The head's products, its experts' two kernels, its eh_proj halves and its embedding rows
  take the type of the file's `eh_proj` (`draft.rs` decodes the embedding's rows as Q8_0 or Q4_0).
- **The experts are Q8_0.** The engine computes Q8_0 experts already (Flash-Next's 8-bit file); a test
  now holds the VRAM experts' kernels against the CPU on this model's shape too, width 2048 and experts
  of 512 (`qwen4_kernels/tests.rs`, `vram_experts_compute_what_the_cpu_computes`).

## 4. The tokenizer

The two files' token lists and merges are the same arrays (248,320 tokens, 247,587 merges). Six
tokens have another type: `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`
and `</think>` are control tokens here, user-defined in Flash-Next's file; the engine treats both
types as special, so nothing changes. The file has no `bos_token_id` and no `normalizer.nfc` key, as
the file of Ornith-1.5-122B (a model the engine no longer runs) had none (results/archive/ornith.md).

Its pre-tokenizer is `qwen4`, which Flash-Next's file names `qwen35`. llama.cpp (master, December 2026)
splits `qwen4` text with the same expression as `qwen35` and sets `ignore_merges`: a piece that is a
token of the vocabulary as a whole is that token, without its merges. The engine does the same for
`qwen4` (`tokenizer.rs`, `whole`). Its tokens were not compared with llama.cpp's (section 12).

## 5. The chat format

The file's chat template (11,373 bytes, FNV-1a `0xae90f9368635a80a`) is another text than
Flash-Next's (9,004 bytes). The engine picks it by its hash (`qwen::qwen4exp`, `Template::Qwen4`); a
`qwen4exp` file of any other template is rendered as Flash-Next's, as before. What differs:

| | Qwen4-35B-A3B | Flash-Next |
|---|---|---|
| the first turn | always a system turn, `Reasoning effort is set to E.`, then the tools block if any | a system turn only for an effort's instructions, the tools block or a first system message |
| efforts E | `xhigh`, `high` (the default), `low`, `off`, the one sentence above; the API's words map as `max`, `xhigh` to xhigh, `medium`, `high` or none to high, `low`, `minimal` to low, `none` to off (`qwen::effort_in`) | `xhigh` (the default), `medium`, `low`, xhigh and low with a sentence of instructions each, and thinking off (`qwen::effort`) |
| the tools block | `# Tools`, "You may call one or more functions ...", one JSON line a tool, a short note on the call's format | `# Tools`, "You have access to the following functions", the format with an example and four reminders |
| system and developer messages | each a system turn where it stands, its text as sent | the first joins the first turn, trimmed; one later is refused |
| user and tool text | as sent; a tool result is `<|im_start|>tool\nTEXT\n<|im_end|>\n`, a turn of its own | trimmed; results inside one user turn, each in `<tool_response>` |
| an assistant turn | `<think>REASONING</think>CONTENT` (both trimmed, nothing between), the calls right after, then `<|im_end|>` | `<think>\nREASONING\n</think>\n\nCONTENT`, and a blank line before the first call after text |
| reasoning kept | in every assistant turn, by default | the same |
| a call | `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`, a value not a string written as JSON | the same |
| the prompt's end | `<|im_start|>assistant\n<think>`, and `</think>` after it at effort off | `<|im_start|>assistant\n<think>\n`, or `<think>\n\n</think>\n\n` with thinking off |

The engine renders these as transformers renders the file's template: the test
`qwen4_renders_its_own_template` (`engine/src/server/messages/tests.rs`) holds the engine's text for
six conversations (no effort, each effort, system and developer turns, tools with a call and two
results) to the text of `transformers`' `_compile_jinja_template(TEMPLATE).render(add_generation_prompt=True, ...)`
on the same conversations. One thing the engine does not do: the template sorts a run of tool results
by the order of the calls they answer when every result names a call of the turn before; the engine
keeps the order they were sent in (clients send them in that order).

When a reply thinks to its cap, the server closes the thinking with Flash-Next's close,
`\n</think>\n\n` (`qwen::CLOSE`); section 12 says what was not checked about it.

## 6. The gate

As Flash-Next's (Flash §14, [CONTRIBUTING.md](../CONTRIBUTING.md), "The gates"): the lab's reference
`lab/qwen4.py` computes the model in 32 bits on the CPU from the file's own weights, and `engine
verify` holds the engine's experts' inputs, picks and log-probabilities at every position and layer
against it. The reference reads every size from the header (section 2); nothing else in it changed.
The commands, the files' hashes and every result are in
[results/qwen4-35b.md](../results/qwen4-35b.md), "The gate"; each file's gate hash is in
[results/now.md](../results/now.md). In short, for the 8-bit file:

- the 46-token prose prompt of Flash-Next's gate: all 1,840 picks of 8 the lab's, the same most
  likely token at 46 of 46, KL −1.2e-9, the experts' input within 1.6e-6 of its size; one token at a
  time and in batches of 2 to 8 and 46 the same bits (`c01cb1a95f03ab1d` at `--vram-gb 9 --still`);
- the indexer choosing (the 49-token question at a budget of 8 positions, as Flash-Next's gate):
  all 1,960 picks, 49 of 49, KL −2.7e-9, step and batch the same bits;
- the prompt and the 48 tokens the engine wrote after it, exact: every written token the lab's
  most likely, and all 3,760 picks, with up to 26% of the picks read from the drive;
- one expert: 5.1e-7 of its largest output from the lab's;
- going back in a prompt (`back`): the same bits as reading it from zero, with and without the head.

## 7. The drafting head

The head's file holds block 40 (one sparse-attention layer, its 256 experts, its mixers), `eh_proj`
and the output mixer, and copies of the model's embedding and output matrix, all Q8_0 but the norms,
the router and the indexer: 32 tensors, the same names as Flash-Next's head file with this model's
sizes. The model's first file holds the same block 40 as well (without the copies). The engine
loads the head from the head's file, as for Flash-Next (`--head`); reading it from the model's
file was not tried.

The lab's reference of the head (`lab/qwen4_mtp.py`, now with this model's 16 heads) made its
check file over the prose prompt and the engine's reply (94 positions, 3 steps), and `engine mtp`
meets it: every draft, every list of ten in order and every set of experts at every step,
log-probabilities within 5.2e-5. In exact mode the head does not move the output: with the VRAM
pinned, the code reply with it and without it are the same 250 tokens.

What the model accepts, on the same 94 positions (`lab/qwen4_mtp_check.py accept`): α₁ = 41/47 =
0.872, α₂ = 15/41 = 0.366, α₃ = 3/15 = 0.200; walked along the reply, drafts of one write 1.88
tokens a pass, of two or three 2.14. Flash-Next's head has 0.766, 0.600 and 0.700 on its own prose
request ([qwen4-mtp.md](qwen4-mtp.md) §7): this one's first draft was better and its later ones
much worse.

That check and those figures are of the head's release before 2026-12-07. The release of 2026-12-07, which the app
downloads (section 1), keeps its later drafts more often: 13.8% more was written on a drawn chat reply than with the
release before ([results/qwen4-35b.md](../results/qwen4-35b.md), "The drafting head of 2026-12-07"); the record does
not hold it against the lab's. The words of the files in 4 to 6 bits draft up to 7 tokens a pass while the head is
confident (`--draft 8`; [results/now.md](../results/now.md), "The defaults"); on release 0.1.8, UD-IQ4_XS's code reply
kept 2,289 of 2,796 drafts, 4.22 tokens a pass ([results/qwen4-35b.md](../results/qwen4-35b.md), "Where a written
pass's time goes on release 0.1.8"). The 8-bit file's words draft up to three.

Trained further on the model's own replies (`lab/headtrain.py`, with the engine's `dump`), the head's drafts were kept
under a point more often (77.99% for 77.14%) and the engine wrote no faster with it; the app keeps the stock head
([results/qwen4-35b.md](../results/qwen4-35b.md), "What holds today").

## 8. Pictures

The vision part (`mmproj-F16.gguf`, 899,283,200 bytes) is Flash-Next's encoder (27 blocks of width
1152, patches of 16, `qwen3vl_merger`, merges of 2 × 2) with rows of 2048 for this model
(`projection_dim`), its matrices and its patch embedding in F16 and its biases and norms in F32 (334
tensors); Flash-Next's is Q8_0. The model's chat template writes a picture with Flash-Next's macro,
`<|vision_start|><|image_pad|><|vision_end|>`, so the server places it as for Flash-Next.

**Built (2026-12-04).** The encoder reads F16 matrices and vectors as stored, each weight its exact
f32, held to the bit by a unit test ([qwen4-vision.md](qwen4-vision.md) section 14); `chat.sh`'s words
and the app's give the engine `--vision` where the file is.

| the four test pictures (tokens) | the engine against the lab: relative difference, smallest cosine |
|---|---|
| shapes (64) | 2.1e-5, 1.000000 |
| odd 300 x 200, resized (54) | 1.5e-5, 1.000000 |
| OCR (64) | 9.4e-6, 1.000000 |
| page (240) | 9.0e-6, 1.000000 |

```
$PYCPU -I lab/qwen4_vision.py embed $VQ35 PICTURE LAB.npy                 # the lab's rows in f32
$E vision $VQ35 PICTURE OUT.bin --runs 2 --against LAB.npy                # the engine; the gate 1e-4
```

`VQ35` is `models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf`; the pictures are those of
[qwen4-vision.md](qwen4-vision.md) section 11. The encoder holds 836 MB of weights in RAM while it is
open; VRAM 184 MB after its load and 186 to 253 MB at the end of a picture (64 to 240 tokens), the
GPU's time 0.075 to 0.171 s. Served (`exact` with the head, `--vision`), the question "What shapes are
in this picture, and what colour is each?" on the shapes picture was answered "There is a red circle,
a green triangle, and a blue square." (thinking off); the server read the vision part in 0.83 s at
the first picture and encoded it in 0.15 s, VRAM 14.30 GB before and 14.46 at the most.

Not checked: a picture in the prompt's pass against the lab's (the text side is Flash-Next's code,
checked there and for this model's text), video, and llama.cpp's rows for this file.

## 9. The experts in 4 bits

The launchers' word `qwen4-35b-q4` (the app's "Exact, 4-bit experts") runs the model from a file made
once on this PC out of the 8-bit one: the routed experts in IQ4_NL, the packing Flash-Next's own file
holds its experts in, and every other tensor as the 8-bit file has it: the 123 tensors of the experts
change and nothing else. Its first part, `Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf`, is
21.7 GB for the 8-bit file's 38.2, and its second is the 8-bit file's n-gram table, byte for byte.
The drafting head has a 4-bit copy too, which the word uses where it is there (a draft step 1.0 to 1.2
ms for 1.7, 5,143 experts in VRAM for 4,758: 385 more).

The engine makes both files itself, and the app's **Make** runs it (no llama.cpp needed): `keyhole-engine
make experts-iq4nl $D/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf OUT` (33 s here; its second part is the
8-bit file's own, which the app links) and `keyhole-engine make head-q4 $D/mtp-Qwen4-35B-A3B-Q8_0.gguf
OUT` (under a second), `D` being `models/Qwen4-35B-A3B-GGUF`. Its IQ4_NL and Q4_0 follow ggml's own C
code step for step, and each file was compared whole with what llama.cpp's `llama-quantize` (b12977)
makes from the same file ([results/made-files.md](../results/made-files.md); the files' SHA-256 are in
[results/models.md](../results/models.md)), by these commands (445 s and 3.5 s):

```
llama-quantize --allow-requantize --keep-split --tensor-type ffn_gate_exps=iq4_nl --tensor-type ffn_up_exps=iq4_nl --tensor-type ffn_down_exps=iq4_nl $D/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL Q8_0 16
llama-quantize --allow-requantize --output-tensor-type q4_0 --token-embedding-type q4_0 $D/mtp-Qwen4-35B-A3B-Q8_0.gguf $D/mtp-Qwen4-35B-A3B-Q4_0.gguf Q4_0 16
```

What it changes for the engine: nothing in the code (it reads IQ4_NL experts as Flash-Next's), and
where the experts are. An expert is 1.77 MB for 3.34, so VRAM holds 4,758 to 6,047 of the 10,240
where it held 2,519 to 3,202, and serves 86 to 93% of a token's picks for 62 to 77%; RAM holds every
other expert in 16 GB, and no token reads the drive. The CPU's experts fell from 6.0 to 6.9 ms a pass
of one position to 0.7 to 2.3, and on the day it was made the reply was written at 98 to 120 tok/s for
the 8-bit file's 66 to 77 (600 tokens after a session-like prompt and after the code prompt;
[results/qwen4-35b.md](../results/qwen4-35b.md), "The experts in 4 bits"). Its speeds since are in
[results/now.md](../results/now.md).

What it costs: the experts are no longer the 8-bit file's. Against the lab's reference of the same
file the engine is exact as for any file (the gate: all 1,840 picks, KL 1.3e-9, `7b1ae35bde8da98a`).
Against the 8-bit file's own run the most likely token is the same at 96.8% of the positions on
code and 97.6% on prose, with a mean KL of 1.68e-2 and 3.86e-2: about what never waiting costs
Flash-Next against its exact mode ([quants.md](quants.md) has it beside unsloth's files, on a later
kept run). What that means for the model's work was not measured.

With it the word sets `KEYHOLE_HALVES=0` (a pass's checking run in one piece: with little left for the
CPU, a run in two halves reads the layers' weights twice for nothing) and, as the 8-bit words do,
`KEYHOLE_HEAD_LIST=65536` (the head's drafts over the vocabulary's first 65,536 tokens and the special
ones: a draft step reads a quarter of its output matrix; the model checks every draft, so the text is
the same; since 2026-12-16 the exact words of the files in 4 to 6 bits take the first 32,768 and, with
`KEYHOLE_HEAD_SEEN=4096`, the tokens the context comes to hold: `results/qwen4-35b.md`, "The drafting
head's list with the tokens the context holds"). The 8-bit words set `KEYHOLE_WARM=64`: there the GPU waits for the CPU in every layer and
reads the next layer's weights into its cache meanwhile. The files in 4 to 6 bits set
`KEYHOLE_WARM=share`: the same warm-up, but only in the runs where the CPU computes a fifth of the
picks or more, which is where a long context's keys have taken most of the experts' VRAM
(`results/qwen4-35b.md`, "The cache warm-up where VRAM holds few experts"); it changes no bit. The
words' other switches are listed in [results/now.md](../results/now.md), "The defaults".

Past a context of 131,072 the word also sets `KEYHOLE_KVRAM=1`, as every exact mode of this model does: the old
positions' keys and values in RAM past a cache of 81,920 positions, exact, so that no more experts leave VRAM for
keys; at 230,000 positions a reply's passes some 10% shorter for the same prompt speed ([kv-ram.md](../results/kv-ram.md), "Ported").

## 10. An uncensored copy

The word `qwen4-35b-unc` (the app's "Exact, 4-bit experts, uncensored") runs OpenUncensored's
Qwen4-35B-A3B-Uncensored, in the layout of section 9. Its maker took a two-dimensional refusal
direction out of every weight that writes to the residual stream in layers 8 to 33 (`W - 1.5 B Bᵀ W`:
the attention's and the linear attention's output projections, the shared expert's down projection
and the routed experts'), and reports refusals of harmful requests going from 97 in 100 to 2, with
MMLU unchanged; none of that was measured here.

Its 8-bit file (`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`, revision `81a0b3d8`,
`Qwen4-35B-A3B-Uncensored-Q8_0.gguf`, 59,402,710,592 bytes) has the stock file's tensors, names and
shapes, in one file with its n-gram table and without the drafting layer, which the stock head's file
gives. Eleven kinds of small tensors are BF16 where the stock file has them in Q8_0 (the
hyper-connections' `hc_*` and `output_hc_*`, `ssm_beta_alpha`) or F16 (`ple_conv1d`).
`lab/gguf_retype.py` writes them as the stock file has them, quantized as llama.cpp's converter
quantizes; `llama-quantize` then puts the experts in IQ4_NL:

```
D=models/Qwen4-35B-A3B-Uncensored-GGUF
python -I lab/gguf_retype.py $D/Qwen4-35B-A3B-Uncensored-Q8_0.gguf $D/retyped.gguf \
    hc_attn_down_inject=q8_0 hc_attn_up=q8_0 hc_ffn_down_inject=q8_0 hc_ffn_up=q8_0 ssm_beta_alpha=q8_0 \
    output_hc_down=q8_0 output_hc_up=q8_0 ple_conv1d=f16
llama-quantize --allow-requantize --tensor-type ffn_gate_exps=iq4_nl --tensor-type ffn_up_exps=iq4_nl \
    --tensor-type ffn_down_exps=iq4_nl $D/retyped.gguf $D/Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf Q8_0 16
```

The two take about 9 minutes and leave a file of 42,971,934,272 bytes; `retyped.gguf` (59 GB) may
be deleted then. The engine does both in one pass, with no file between them, and writes the same bytes:
`keyhole-engine make uncensored-iq4nl $D/Qwen4-35B-A3B-Uncensored-Q8_0.gguf OUT`, 49 s here, which the
app's **Make** runs ([results/made-files.md](../results/made-files.md)). A tensor the edit leaves alone comes out as the stock file's byte for byte: of the
882 tensors, 793 are the stock 4-bit file's bytes, and the others are the edit's (the attention's,
the linear attention's and the shared and routed experts' down projections, in layers 8 to 33 only)
and `ssm_a`, one unit in the last place apart in a few of its values. The word uses the stock
model's 4-bit head and vision part. It wrote 138.48 and 139.93 tok/s on the code reply on 2026-12-04,
the stock file 129.37 in the same sitting on another text ([results/qwen4-35b.md](../results/qwen4-35b.md),
"An uncensored copy"). It has no gate hash of its own in the record.

## 11. Swift-Qwen4-35B-A3B

ukisai's fine-tune of Qwen4-35B-A3B, `ukisai/Swift-Qwen4-35B-A3B-GGUF` at revision
`13978aa0c053a7fc10fd10b8e68daf6bb4627f10`, in `models/Swift-Qwen4-35B-A3B-GGUF/`. The app offers seven of its files,
those of the stock model's card but the IQ4_NL-experts file made on this PC, each from the repository's folder of its
packing (`IQ4_XS/`, `Q8_0/`, ...) in two parts, and each with a word that runs it as the stock word of the same packing
runs unsloth's file, flag for flag and variable for variable (`app/tests/app.mjs` compares every pair at a context of
32,768 and of 262,144; `chat.sh` and `app/engine/modes.mjs` agree):

| Word | Runs as | First file | Bytes | SHA-256 | Second file: unsloth's of |
|---|---|---|---:|---|---|
| `qwen4-35b-swift` | `qwen4-35b-iq4xs` | `Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf` | 20,516,282,336 | `5789d454f5edafd01ad383212d223d30ed7c6859c1525f98f8c251adb45bb2b3` | UD-IQ4_XS |
| `qwen4-35b-swift-exact` | `qwen4-35b-exact` | `Swift-Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` | 38,232,743,904 | `657e8f1d7e59073bb6edef638c4e0e0faf53c667aba64ffe1b3c1303037a6e30` | Q8_0 |
| `qwen4-35b-swift-q5km` | `qwen4-35b-q5km` | `Swift-Qwen4-35B-A3B-Q5_K_M-00001-of-00002.gguf` | 27,017,822,688 | `63ea07fc18077a07c8fc7d778da0fbf7116a24659e9d4ef4b292134d707ce88d` | UD-Q5_K_M |
| `qwen4-35b-swift-q4km` | `qwen4-35b-q4km` | `Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf` | 23,664,328,672 | `0ff258f1acaa79f95d713c1e2b9fdb20bbe8d149ec5928cb4d30a5882916961a` | UD-Q4_K_M |
| `qwen4-35b-swift-q4kxl` | `qwen4-35b-q4kxl` | `Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,016 | `c0b1a1570b8bb9bc44d91f6b7782e509ca9dedd73da0858c1530a78b507df712` | UD-Q4_K_XL |
| `qwen4-35b-swift-q5kxl` | `qwen4-35b-q5kxl` | `Swift-Qwen4-35B-A3B-Q5_K_XL-00001-of-00002.gguf` | 27,838,636,512 | `11ca43e5dde00db9f9249f20ccf2215b2781161c6487a26d7352c0f9c01bd1f4` | UD-Q5_K_XL |
| `qwen4-35b-swift-q6kxl` | `qwen4-35b-q6kxl` | `Swift-Qwen4-35B-A3B-Q6_K_XL-00001-of-00002.gguf` | 30,450,999,264 | `f9b59c41bfce41578a0b5b2fcce34d2f6cd4969afc10caabd5c78e6d92c21a30` | UD-Q6_K_XL |

Each file is unsloth's recipe of its packing ([quants.md](quants.md)): each first file's header, read from its first 12
MB (an HTTP range request at the revision above, beside unsloth's at the catalog's), holds the same 911 tensors as
unsloth's file of the same packing, each of the same packing and shape, and its tensors' data takes the same bytes
([results/swift.md](../results/swift.md), "The headers"). The 8-bit file keeps them in unsloth's order, each at the same
offset; the six others keep them in another order. Their settings differ in the file's name (`Src`) and unsloth's
tags, and the 8-bit file's also in the importance matrix it names, which Q8_0 does not use; each first file is 128 bytes
smaller than unsloth's, the 8-bit one 128 larger. Each second file, the n-gram table alone, is unsloth's of the same
packing byte for byte (the same SHA-256, `419b9385...`, `93667399...` or `537fac73...`): where one of the two is here, a
download of the other links its second part to it rather than fetch it again ([app.md](app.md), "Models"). The 8-bit
file has the exact word alone: the stock 8-bit file's never-waiting word (`qwen4-35b`) has no Swift twin, as the
uncensored copy's 8-bit file has none.

The words draft with the stock model's head, its 4-bit copy where it is made but for the 8-bit word, which takes the
8-bit head as `qwen4-35b-exact` does, and serve pictures through the stock vision file: `inspect --mtp default
--vision models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf` on the IQ4_XS file chooses the head `mtp-Qwen4-35B-A3B-Q4_0.gguf`
and finds the vision file fits. Swift's files hold a drafting layer of their own (block 40, 30 tensors), as unsloth's
do; the words do not read it, and whether it drafts better for Swift was not tried.

Its publisher's own figures, at full precision (BF16 in vLLM), effort xhigh, five seeds, against the stock model; none
of them was measured here:

| | Swift-Qwen4-35B-A3B | Qwen4-35B-A3B |
|---|---:|---:|
| Terminal-Bench 2.1 | 77.12 | 70.11 |
| LiveCodeBench | 72.16 | 65.03 |
| GPQA-D | 87.17 | 87.07 |
| MMLU-Pro | 84.48 | 84.91 |

and 54.2% fewer thinking tokens, by the median, on Terminal-Bench.

Measured here on the IQ4_XS file alone ([results/swift.md](../results/swift.md)), with "Measure this PC"'s runs: it
reads as fast as unsloth's UD-IQ4_XS (the article in pieces of 300 at 982 to 988 tok/s, against 976 to 984), and each
load held as many experts in VRAM (6,156 and 6,472). It wrote the 3,000 tokens it finds most likely after the code prompt at 322 to 324
tok/s, 5.28 tokens a pass, where the stock file wrote 264 to 265, 4.22 a pass. That is the texts' doing, not the
model's: the two texts part at their 54th token; from about its 550th token Swift's repeats one pattern, which drafts
easily, while the stock model's reply ends at its 298th and the run goes on with unrelated files. On each model's own
reply, its first 290 tokens, the stock head drafted as well for Swift as for the stock model: 3.33 tokens a pass on
both, 203 drafts kept of 270 and of 281, 223 tok/s against 220 and 221. Drawn at the model's settings (seed 1), 2.97
tokens a pass against 3.14.

## 12. Not checked

- **The tokenizer against llama.cpp or transformers.** The model's own tokenizer files were not
  downloaded, and llama.cpp's tokens were not compared. Whether `ignore_merges` gives other ids than
  Flash-Next's tokenizer on real text was not counted; `tokcheck` was not run on this file.
- **The head's later drafts against the lab's**, with the release of 2026-12-07 (section 7). The
  earlier release's check followed Flash-Next's reading of steps two and three (the head's own
  residual fed back), as the lab does.
- **The close of a reply's thinking at its cap.** The server writes Flash-Next's `\n</think>\n\n`; this
  template writes `</think>` with nothing around it. What the model writes there itself was not seen.
- **The order of tool results** (section 5): the template's sorting is not done.
- **The gates at a long context**: every gate is under 1,400 positions; the indexer chose only where
  its budget was set to 8. Long contexts were measured for speed and for the 16-bit keys' distance
  from 32-bit ones at 120,000 positions ([results/qwen4-35b.md](../results/qwen4-35b.md), "What holds
  today"), and run in sessions to 255,000 tokens ([results/kv-ram.md](../results/kv-ram.md), "Two
  sessions in the app").
- **The model's answers**: no task was given to it. Nor to Swift-Qwen4-35B-A3B (section 11): its publisher's figures
  were not checked, no session was run on it, and it has no gate hash of its own. Of its files only the IQ4_XS one was
  downloaded and run; the six others were read by their headers alone.
