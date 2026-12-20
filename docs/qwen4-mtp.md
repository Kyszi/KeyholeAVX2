# Qwen3.8-Flash-Next's multi-token-prediction head

This page is the reference for the model's multi-token-prediction (drafting) head: what it is, how
llama.cpp uses it, what it bought there, and what it costs and gives in this engine. Its sections are dated
records, and the early ones were written before the engine had the head. Current: since 2026-11-30 the default
mode `qwen` runs with the head wherever its file is (`KEYHOLE_HEAD=0` turns it off); today's speeds are in
[results/now.md](../results/now.md) and "The head in a session" in [results/qwen.md](../results/qwen.md).

## What holds today

As of 2026-12-11, checked against the engine's code (`engine/src/qwen4/draft.rs`, `lookup.rs`, `step.rs`, `open.rs`)
and the launchers (`chat.sh`, `app/engine/modes.mjs`); the numbers are those of [results/now.md](../results/now.md) and of
"What holds today" in [results/qwen4-35b.md](../results/qwen4-35b.md#what-holds-today) and
[results/qwen.md](../results/qwen.md#what-holds-today). The table after this section gives each section's standing.

**The head** is one sparse-attention layer with experts of its own, run on the model's last residual and the next
token's embedding, and again on its own residual for each further draft ([section 3](#3-what-it-computes)). The engine
runs it on the GPU with the model's own kernels (`head_run`), keeps its cache as an attention layer's, and the CPU
decodes a token's row of its embedding from the head's file in RAM. Both models have one:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| the head's file | `mtp-Qwen3.8-Flash-Next-Q4_0.gguf` ([section 2](#2-the-file)) | `mtp-Qwen4-35B-A3B-Q8_0.gguf`, unsloth's release of 2026-12-07 (a file of its size or its 4-bit copy's with other bytes, the release before, drafts fewer tokens a pass and is said at the load and by `engine inspect`); the words of the files in 4 to 6 bits take its 4-bit copy made on this PC, where it is there ([qwen4-35b.md](qwen4-35b.md) sections 7 and 9) |
| where it is on | `qwen` (never waiting, the default) and `qwen-exact`, where its file is (`KEYHOLE_HEAD=0`: off) | every word, where its file is |
| drafts a pass | 3 at most (`DRAFT`, `engine/src/qwen4.rs`) | 3 on the 8-bit files; up to 7 on the files in 4 to 6 bits (`--draft 8`, cut to a run of 8 positions less the pass's own token) |
| the confidence a pass drafts on at (the product of its drafts' probabilities among the head's ten best) | 0.3 never waiting; exact 0.7, and 0.8 where the reply is drawn and no call is being written (`SURE`, `SAMPLED`) | the 8-bit files as Flash-Next; the files in 4 to 6 bits the first three drafts from 0.5 (`KEYHOLE_SURE`, `KEYHOLE_SURE_DRAWN`), the later ones at 0.9 (`KEYHOLE_DEEP`), and none past the third where the reply is drawn and no call is being written |
| the head's logits over a list of tokens | no: over all 248,320 (measured, and not kept as the default) | the first 65,536 and the special tokens (`KEYHOLE_HEAD_LIST=65536`); the first 32,768 where the row below holds |
| the list also holding the tokens the context comes to hold | off, not tried | in the exact words of the files in 4 to 6 bits (`KEYHOLE_HEAD_SEEN=4096` beside a list of the first 32,768): 1.5% more written on the code reply and 2.4% deep in a long session, one text written again ([results/qwen4-35b.md](../results/qwen4-35b.md), "The drafting head's list with the tokens the context holds") |
| drafts copied from the context | in `qwen-exact` | in every exact word |
| rejection sampling where the reply is drawn | off | in the exact words (`KEYHOLE_REJECT=1`) |

- **A pass** ([section 12](#12-the-drivers-rules-for-the-engine); `Qwen4::write` in `step.rs`, `Qwen4::drafts` in
  `draft.rs`): the head drafts while its confidence holds; the model checks the pass's token and its drafts in one run
  of up to 8 positions, each with a step's bits ([section 13](#13-a-checking-run-as-the-engine-now-runs-it-and-what-it-shares-2026-11-25-night)).
  The pass keeps the drafts that the model's own token, or the caller's draw, agrees with, in order, and writes the
  model's token where they part. What is not kept is taken back: its positions leave the caches, and the recurrent
  layers' state is the copy kept after the last position that stays, one copy a draft (`k::RING`). With a step's
  logits and a fixed seed the text is the text without the head ([section 14](#14-the-head-under-the-servers-sampling-and-what-a-pass-costs-where-a-token-never-waits-2026-11-27)).
  With `KEYHOLE_REJECT=1` a drawn reply's drafts are drawn from the head's ten best and kept by rejection sampling: the
  reply is distributed as without the head, and a seed gives another text.
- **Behind the output**: the head's catch-up of a checking run's positions runs on the GPU behind the run's output,
  while the CPU reads the logits; so does the next pass's first draft step, on a guess of the most likely token
  (`KEYHOLE_GUESS`, both models; [results/qwen-kernels.md](../results/qwen-kernels.md#built-the-first-draft-step-on-a-guess-keyhole_guess)).
  Where the head's list is used, its further steps run on the GPU one after another with no word from the CPU between
  them (`Chain`, `KEYHOLE_CHAIN`; [results/qwen4-35b.md](../results/qwen4-35b.md#a-passs-draft-steps-in-a-chain-on-the-gpu-and-the-turnaround-between-two-passes-2026-12-08)).
  The CPU keeps by its own rule exactly the drafts it would have made.
- **Drafts copied from the context** (`lookup.rs`, built on 2026-12-04, section 13): where the context's last 2 to 32
  tokens were seen before, the tokens that followed are proposed, up to 7 a pass, while the chance the engine counts by
  the match's length stays at its floor; a long match drafts with no step of the head's.

**The numbers that stand.** Qwen4-35B-A3B's UD-IQ4_XS file, release 0.1.8, the code prompt's reply of 3,000 tokens:
249.40 tok/s with the head, 111.82 without; 711 passes of 16.8 ms, 4.22 tokens a pass; of a pass of four positions'
14.9 ms, drafting 1.42; on the code reply at 0.1.8, 2,289 of the head's 2,796 drafts kept. Where the reply is drawn,
1.8 to 2.2 tokens a pass, 142 to 174 tok/s on the 4-bit-experts file; rejection sampling some 2.5% more on the same
passes. Flash-Next, release 0.1.3 (2026-12-08): the code reply of 3,000 tokens at 61.47 tok/s never waiting and 36.00
exact, with the head; Claude Code sessions 53.8 tok/s, 3.19 tokens a pass, 79% of the drafts kept (2026-12-04); the
code reply of 250 tokens without the head 50.6 to 50.9 (2026-11-30).

## The sections, by standing

"Holds": what the engine does today, as the section says. What lost has its record in
[negative-results.md](negative-results.md), "Several tokens a pass".

| section | standing |
|---|---|
| [1. In one paragraph](#1-in-one-paragraph) | holds as a description of the head; its "In short" is the estimate of 2026-11-25 |
| [2. The file](#2-the-file) | holds: Flash-Next's head file; Qwen4-35B-A3B's is in [qwen4-35b.md](qwen4-35b.md) section 7 |
| [3. What it computes](#3-what-it-computes) | holds (`draft.rs`, `head_run`) |
| [4. How llama.cpp uses it](#4-how-llamacpp-uses-it) | a reading of llama.cpp b12675, which section 12 turned into the engine's rules |
| [5. The DFlash draft, and how it differs](#5-the-dflash-draft-and-how-it-differs) | a study, not built: measured once in llama.cpp (section 6) and not pursued ([results/models.md](../results/models.md)) |
| [6. Measured with llama.cpp](#6-measured-with-llamacpp) | history: llama.cpp's runs of 2026-11-25 |
| [7. The lab's reference of the head, and what our exact model accepts](#7-the-labs-reference-of-the-head-and-what-our-exact-model-accepts) | holds: `lab/qwen4_mtp.py` is the head's reference |
| [8. What it would buy in our engine, and what it would take](#8-what-it-would-buy-in-our-engine-and-what-it-would-take) | history: the plan of 2026-11-25, built since |
| [9. Not checked](#9-not-checked) | of 2026-11-25; sampling was measured since (section 14), and rejection sampling built for Qwen4-35B-A3B |
| [10. Recommendation](#10-recommendation) | history: what was advised before the head was built |
| [11. The head's check file, for the engine](#11-the-heads-check-file-for-the-engine) | holds: what `engine mtp` meets; Qwen4-35B-A3B's in [qwen4-35b.md](qwen4-35b.md) section 7 |
| [12. The driver's rules, for the engine](#12-the-drivers-rules-for-the-engine) | holds as the engine's rules; the floors and the depth as above, rejection sampling built where the reply is drawn |
| [13. A checking run as the engine now runs it, and what it shares (2026-11-25, night)](#13-a-checking-run-as-the-engine-now-runs-it-and-what-it-shares-2026-11-25-night) | its short runs hold; its arithmetic is of its day; the copied drafts it proposed were built on 2026-12-04 (`lookup.rs`) |
| [14. The head under the server's sampling, and what a pass costs where a token never waits (2026-11-27)](#14-the-head-under-the-servers-sampling-and-what-a-pass-costs-where-a-token-never-waits-2026-11-27) | history: its loss in the default mode was overturned on 2026-11-30; of the lighter head it priced, the list of tokens was built (`KEYHOLE_HEAD_LIST`) and the experts in 2 bits were not |

Sections:

- [What holds today](#what-holds-today)
- [The sections, by standing](#the-sections-by-standing)
- [1. In one paragraph](#1-in-one-paragraph)
- [2. The file](#2-the-file)
- [3. What it computes](#3-what-it-computes)
- [4. How llama.cpp uses it](#4-how-llamacpp-uses-it)
- [5. The DFlash draft, and how it differs](#5-the-dflash-draft-and-how-it-differs)
- [6. Measured with llama.cpp](#6-measured-with-llamacpp)
- [7. The lab's reference of the head, and what our exact model accepts](#7-the-labs-reference-of-the-head-and-what-our-exact-model-accepts)
- [8. What it would buy in our engine, and what it would take](#8-what-it-would-buy-in-our-engine-and-what-it-would-take)
- [9. Not checked](#9-not-checked)
- [10. Recommendation](#10-recommendation)
- [11. The head's check file, for the engine](#11-the-heads-check-file-for-the-engine)
- [12. The driver's rules, for the engine](#12-the-drivers-rules-for-the-engine)
- [13. A checking run as the engine now runs it, and what it shares (2026-11-25, night)](#13-a-checking-run-as-the-engine-now-runs-it-and-what-it-shares-2026-11-25-night)
- [14. The head under the server's sampling, and what a pass costs where a token never waits (2026-11-27)](#14-the-head-under-the-servers-sampling-and-what-a-pass-costs-where-a-token-never-waits-2026-11-27)

What the head that ships beside the model is, how llama.cpp uses it to write more than one
token per pass of the main model, what that bought on this PC, and what it would buy in our
engine. Written in the terms of `docs/qwen4exp.md` (the model), whose sections are cited as
"model §n".

**Status (2026-11-25).** Written from code, then checked by running it: llama.cpp b12675 with
the head on three chat requests (§6), and `lab/qwen4_mtp.py`, the lab's reference of the head
on top of `lab/qwen4.py`, which drafts what llama.cpp drafted (§7). Added the same evening,
for the engine that will build it: the head's check file and what agreement to expect (§11),
the driver's rules with a rule for how many to draft (§12), and §8's arithmetic again with
main's numbers of that evening. Later, with the head in the engine: a checking run as the engine
runs it (§13), and the head under the server's sampling, with where a pass's time goes where a
token never waits (§14, 2026-11-27). Sources:

- llama.cpp b12675 (`tools/llama.cpp/src-b12675`): `src/models/qwen4exp.cpp` (`load_arch_tensors`,
  `graph_mtp`, the trunk's `h_nextn`), `common/speculative.cpp` (`common_speculative_impl_draft_mtp`,
  the DFlash drivers), `common/sampling.cpp` (`common_sampler_sample_and_accept_n`),
  `tools/server/server-context.cpp` (drafting, verifying, checkpoints), `src/llama-graph.cpp`
  and `common/common.h` (`n_rs_seq`, the recurrent snapshots), `conversion/qwen4exp.py` and
  `conversion/qwen.py` (`_QwenMtpMixin`: what the converter did to the `mtp.*` tensors),
  `src/models/dflash.cpp`, `src/models/dflash2.cpp`, `docs/speculative.md` (llama.cpp's own files).
- The sidecar's header, read with `lab/gguf_bytes.py` `header()` (§2).
- The model's `config.json` and transformers' `modeling_qwen4_exp.py` in `tools/qwen4exp-ref/`:
  the config describes the head (`"mtp": {"num_hidden_layers": 1, "layer_types":
  ["full_attention"], "hybrid": true}`, `mtp_use_dedicated_embeddings: false`); the modelling
  file has no head at all and drops the checkpoint's `mtp.*` weights on load
  (`_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]`). So there is no reference forward of the
  head in transformers; llama.cpp's is the only one read here. vLLM's and SGLang's were not read.
- The model card (https://huggingface.co/Qwen/Qwen3.8-Flash-Next, fetched 2026-11-25): "MTP: 1
  layer, trained with multi-steps", "4B MTP" parameters beside 125B and 51B of n-gram table. It
  gives no acceptance figures and no serving flags for speculative decoding.

## 1. In one paragraph

The head is a 49th layer. It takes the main model's four-stream residual after its last layer
at position q − 1 and the embedding of the token at q, mixes the two into a new four-stream
residual, runs one sparse-attention layer with its own 512 experts on it, and gives logits for
the token at q + 1: the token the main model will write from q, guessed without running the
main model on the token at q. It also gives its own residual, which takes the place of the
main model's in its next step, so the same layer applied again guesses q + 2, then q + 3. The
main model then checks all the guesses in one batch of positions and keeps the longest run it
agrees with, plus one token of its own. At temperature 0 the result is the main model's own
text (up to arithmetic, §4); what it saves is passes of the main model, and what it costs is a
batch of positions in each pass and a few passes of the head.

**In short.** The head is 2.2 GB (its own 512 experts, 1.42 GB, and copies of the embedding
and the output matrix). In llama.cpp on this PC it made code 1.6 to 1.7 times faster and
prose slower (3.62 and 2.42 tokens a pass); the control, Qwen3.8-27B (a model the engine no longer runs), gains 2 times on code with its
own. The lab's reference drafts what llama.cpp drafts. In our engine, by arithmetic on
measured parts, it would give +7 to +16% on prose and +31 to +61% on code in exact mode,
because a verify batch of 4 positions reads 2.7 times the experts of one (§8). With main's
parts of the evening and the head's confidence choosing how many to draft: exact 21.3 tok/s
to 26.8 on prose and 33.0 on code, never waiting 32.3 to 41.9 and 52.8, once a batch call
no longer pays 24 ms of hand-offs (§8, §12).

## 2. The file

`models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf`, 2,199,652,640 bytes, the
head as llama.cpp's converter writes it (`convert_hf_to_gguf.py --mtp`, "Export only the
multi-token prediction (MTP) head as a separate GGUF": the `mtp.*` tensors plus the embedding
and the output matrix, nothing of the 48 layers, no n-gram table). Architecture `qwen4exp`,
`block_count` 49, `nextn_predict_layers` 1, `recurrent_layers` ending in False (layer 48 is
attention; the converter writes `compress_ratios` 4 for it, so it has an indexer), the same
constants as the model otherwise; no `ple.*` keys. Every tensor (dims innermost first, as
model §1):

| tensor | dims | type | bytes |
|---|---|---|---|
| `token_embd.weight` | [2560, 248320] | Q4_0 | 357,580,800 |
| `output.weight` | [2560, 248320] | Q4_0 | 357,580,800 |
| `blk.48.nextn.enorm.weight` | [2560] | F32 | 10,240 |
| `blk.48.nextn.hnorm.weight` | [10240] | F32 | 40,960 |
| `blk.48.nextn.eh_proj.weight` | [5120, 2560] | Q4_0 | 7,372,800 |
| `blk.48.hc_attn_norm.weight` | [10240] | F32 | 40,960 |
| `blk.48.hc_attn_down_inject.weight` | [10240, 324] | Q4_0 | 1,866,240 |
| `blk.48.hc_attn_up.weight` | [320, 10240] | Q4_0 | 1,843,200 |
| `blk.48.attn_q.weight` | [2560, 12288] | Q4_0 | 17,694,720 |
| `blk.48.attn_k.weight`, `attn_v.weight` | [2560, 512] | Q4_0 | 737,280 each |
| `blk.48.attn_q_norm.weight`, `attn_k_norm.weight` | [256] | F32 | 1,024 each |
| `blk.48.attn_output.weight` | [6144, 2560] | Q4_0 | 8,847,360 |
| `blk.48.indexer.q_proj.weight` | [2560, 512] | BF16 | 2,621,440 |
| `blk.48.indexer.k_proj.weight` | [2560, 128] | BF16 | 655,360 |
| `blk.48.indexer.q_norm.weight`, `k_norm.weight` | [128] | F32 | 512 each |
| `blk.48.hc_ffn_norm.weight` | [10240] | F32 | 40,960 |
| `blk.48.hc_ffn_down_inject.weight` | [10240, 324] | Q4_0 | 1,866,240 |
| `blk.48.hc_ffn_up.weight` | [320, 10240] | Q4_0 | 1,843,200 |
| `blk.48.ffn_gate_inp.weight` (router) | [2560, 512] | F32 | 5,242,880 |
| `blk.48.ffn_gate_exps.weight`, `ffn_up_exps.weight` | [2560, 640, 512] | Q4_0 | 471,859,200 each |
| `blk.48.ffn_down_exps.weight` | [640, 2560, 512] | Q4_0 | 471,859,200 |
| `blk.48.ffn_gate_shexp.weight`, `ffn_up_shexp.weight` | [2560, 640] | Q4_0 | 921,600 each |
| `blk.48.ffn_down_shexp.weight` | [640, 2560] | Q4_0 | 921,600 |
| `blk.48.ffn_gate_inp_shexp.weight` | [2560] | F32 | 10,240 |
| `blk.48.nextn.hc_head_norm.weight` | [10240] | F32 | 40,960 |
| `blk.48.nextn.hc_head_down.weight` | [10240, 320] | Q4_0 | 1,843,200 |
| `blk.48.nextn.hc_head_up.weight` | [320, 10240] | Q4_0 | 1,843,200 |
| **32 tensors** | | | **2,188,705,792** |

By kind: the 512 experts 1,415,577,600 (2,764,800 each, the main model's size: Q4_0 and
IQ4_NL both store 32 weights in 18 bytes); the embedding and the output matrix 357,580,800
each; everything else 57,966,592. That is 3.9 billion weights, the card's "4B MTP".

- **The embedding and the output matrix are copies of the main model's** (the checkpoint's
  `mtp_use_dedicated_embeddings: false`; the converter keeps `embed_tokens` and `lm_head` in
  an MTP-only file), here at Q4_0 where the main file has Q8_0. The head's own parts are the
  normalizations, `eh_proj`, the layer and the last mixer.
- Norm weights are used as stored, as in the main file (model §1): llama.cpp multiplies by
  them directly.

`bash "$MAIN/rig.sh" qwen-mtp 60 $PYCPU -I lab/gguf_bytes.py MTP_FILE` lists the same tensors
(as groups `blk.N.*`, one tensor each here) with their types and sizes; the bytes above are
dims × the type's bytes per 32 weights (model §2), and sum to the file's tensor data.

## 3. What it computes

Position q of the head is the main model's position q; the head reads:

- the token t_q (an id), and
- H = the main model's residual x after layer 47 at position q − 1 (model §4.2 step 7 of the
  last layer, before the output mixer of model §4.3), all four streams, 10,240 numbers.
  At q = 0 there is none: llama.cpp gives zeros to its first request, and to every later one
  the last residual the request before left behind (`pending_h` is never reset); the lab
  gives zeros.

```
e      = row t_q of the head's token_embd                (Q4_0 [2560, 248320])
ê      = RMS(e) ⊙ enorm                                  enorm [2560]
Ĥ_s    = RMS(H_s) ⊙ hnorm_s                              s = 0..3, hnorm [10240] per stream (model §1)
x_s    = W_eh · [ê ; Ĥ_s]                                eh_proj [5120 → 2560]: inputs 0..2559 take ê
```

The four streams start different here (the main model's start equal, model §4.1): each is the
same embedding beside its own stream of H. (The checkpoint has two matrices, `fc_embedding`
and `fc_hidden`; the converter concatenates them, so W_eh·[ê; Ĥ_s] = fc_embedding·ê +
fc_hidden·Ĥ_s.)

Then one layer, numbered 48, exactly as a sparse-attention layer of the model (model §4.2
steps 2 to 7, without the n-gram step): the mixer before the token mixer (`hc_attn_*`, model
§5), the sparse attention and its indexer (model §7, with the head's own cache of keys,
values and indexer keys, RoPE at position q), the write-back, the mixer before the MoE
(`hc_ffn_*`), the MoE with its own router, 10 of its own 512 experts and its shared expert
(model §9), the write-back. Then:

```
R      = x after the layer                               four streams, 10,240: the head's residual
h_out  = mixer of R with nextn.hc_head_norm, hc_head_down [10240 → 320], hc_head_up
                                                         (as the output mixer, model §4.3: no inject rows)
logits = W_out · h_out                                   the head's output.weight
```

**Drafting k tokens** from position p₀, where t_{p₀} is the token the main model has just
written from p₀ − 1 and h_{p₀−1} its residual there:

```
step 1:  the head at p₀       on (t_{p₀},  h_{p₀−1})  →  d₁ = argmax logits,  R₁
step j:  the head at p₀+j−1   on (d_{j−1}, R_{j−1})   →  d_j,                R_j
```

d_j guesses the token at p₀ + j. Every step puts its own entry into the head's cache at its
position; the layer is the same at every step (the card's "trained with multi-steps").

**The head's cache.** For its attention to see the context, every position the main model
runs (the prompt, and every token it accepts) also runs through the head as (t_q, h_{q−1}),
in a batch and without logits (`process()` in `common_speculative_impl_draft_mtp`, the
"catch-up"). So when a draft starts at p₀, the head's cache holds exactly the pairs (t_q,
h_{q−1}) of q < p₀ with the main model's h, and the first draft step is that same pair at p₀.
The cache is one attention layer: 2 × 256 keys, 2 × 256 values and an indexer key of 128 a
position, and a pooled key per 4 (model §11): 2.4 KB a position in f16, 78 MB at 32,768
positions (84 MB as llama.cpp lays it out). It has no recurrent state.

## 4. How llama.cpp uses it

`llama-server -m MODEL -md mtp-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-mtp`
(`common_speculative_types_from_gguf` also detects it: a file whose last block has
`nextn.eh_proj`). The head is loaded as a second model with a context of type MTP
(`LLAMA_CONTEXT_TYPE_MTP`, which builds only `graph_mtp`); the main model's context is told to
keep `h_nextn`, its residual after layer 47 at every position of a batch. One pass, greedy:

1. **Draft** k tokens as in §3 (k = `--spec-draft-n-max`, default 3; the server cuts it to
   what is left of the reply). Each step takes the best of the head's top 10 (a top-k sampler
   of 10); with `--spec-draft-p-min P` (default 0) drafting stops when that token's
   probability over the top 10 is below P. Each step is a pass of the head over one position:
   its 58 MB of fixed weights, 10 of its experts (27.6 MB) and its 357.6 MB output matrix.
   The draft's cache entries are removed again afterwards.
2. **Verify** in one batch of k + 1 positions through the main model: [t_{p₀}, d₁, …, d_k] at
   p₀ … p₀ + k. Not k + 1 passes: one pass over a batch, as a prompt is run. Its logits at
   p₀ + i − 1 check d_i: the main model samples its own token there (argmax at temperature 0)
   and d_i is accepted while the two are equal (`common_sampler_sample_and_accept_n`); the
   first mismatch's own token, or the token after d_k when all are accepted, ends the pass.
   With `--spec-draft-sampling probabilistic` the draft is sampled and checked by rejection
   sampling against the head's top-10 distribution instead; not used here.
3. **Catch up** the head on the batch: its k + 1 positions with the main model's h shifted by
   one (§3). The head's next draft starts from h at the last accepted position.
4. **Roll back** what was rejected. Attention caches drop the positions. The 36 recurrent
   layers cannot drop a position, so the main context keeps n_rs_seq = k extra copies of every
   recurrent layer's state (`need_n_rs_seq()` returns `draft.n_max` for MTP): a batch writes
   the state after each of its last k + 1 positions, and rolling back r positions reads copy r
   (`build_rs` in `src/llama-graph.cpp`, tag `TAG_RECURRENT_ROLLBACK_SPLITS`; qwen4exp is in
   `llm_arch_supports_rs_rollback`). A draft longer than n_rs_seq falls back to a full copy of
   the state, taken before the batch and restored after it (`spec_ckpt`).

A pass writes 1 + a tokens, a = 0 … k accepted drafts. llama.cpp reports the mean of 1 + a as
"mean len" and the share of passes that accepted at least i drafts as "acc per pos".

**Is the output the main model's?** By construction, at temperature 0 every token written is
the main model's argmax given the tokens before it; with sampling (greedy drafts, the default)
every token is a sample of the main model's distribution. What differs is arithmetic: the
verify batch runs the main model over k + 1 positions at once, and llama.cpp's batched
products round differently from one position at a time. On this model, which amplifies
rounding (model §14), that flipped a near tie in one of three requests (§6). The engine's
rule for batches is the same numbers to the bit as one token at a time (`results/README.md`; first built for
gpt-oss, which the engine no longer runs); if this model's batches keep it, the head's output there is exactly the plain
output.

## 5. The DFlash draft, and how it differs

The model's repository also offers `dflash-Qwen3.8-Flash-Next-Q4_0.gguf` (350,635,552 bytes,
downloaded for this work; ggml-org's page calls it "a DFlash2 draft sidecar", from
`incoai/Qwen3.8-Flash-Next-DFlash2`). Its header (`general.size_label` 603M, 81 tensors,
339,686,400 bytes of weights) and llama.cpp's `src/models/dflash.cpp`, `dflash2.cpp` and the
DFlash drivers of `common/speculative.cpp` say what it is:

- **A separate small dense model, not a layer of the main one:** 5 layers of width 2,560 (32
  query heads and 8 key-value heads of 128, a SwiGLU feed-forward of 7,680), all Q4_0, with
  attention that is **not causal** inside a block and a window of 2,048. No embedding and no
  output matrix of its own: it uses the main model's (Q8_0, 675 MB each), through the main
  context.
- **What it reads:** the main model's input to layers 6, 16, 26, 36 and 46 at every position,
  the four streams averaged (`hc_stream_mean` in `qwen4exp.cpp`), concatenated (12,800
  numbers) and projected by its `fc` [12800 → 2560] into its own cache, one entry per position
  the main model ran (the "injection"). The MTP head reads one state, the residual after the
  last layer, unaveraged.
- **How it drafts:** one pass over a block of 8 positions, [t_{p₀}, mask, …, mask] at p₀ …
  p₀ + 7, gives logits at the 7 masked positions at once (`dflash.block_size` 8: at most 7
  drafts; `--spec-draft-n-max` is clamped to it). DFlash 2 adds a two-tap dynamic convolution
  around each sublayer and a *candidate selector*: the 16 best tokens of each position and a
  score for every pair of neighbours (`selector_predecessor`, `selector_successor`: rank-256
  tables over the vocabulary), walked greedily on the CPU for the most coherent path
  (`build_dflash2_selector`).
- **What a draft costs:** one pass of a 340 MB dense model over 8 positions and one read of
  the 675 MB output matrix for all of them, against k passes of the MTP head (58 MB, 10 of 512
  experts and a 358 MB output matrix each). Verification is the same: one batch of k + 1
  positions through the main model.

So DFlash makes long drafts cheap. That is the right trade where a draft's cost is the
problem. Here the problem is the verify batch, whose experts grow with its length (§8); a
longer draft is worth it only if it is accepted far enough.

## 6. Measured with llama.cpp

Three chat requests, each rendered by the model's own template with thinking off
(`lab/qwen4_mtp_llama.py`, which holds them): **prose** ("one paragraph, about 150 words, on
why lighthouses were built where they were", 34 prompt tokens), **code** (a Python
`merge_intervals` with a docstring and a test, 43 tokens), **tool** (two tools, `read_file`
and `run_command`, and "What does the main function in src/main.rs do?", 360 tokens; the
reply is the call). Temperature 0, 48 tokens written (tool: until the call ends, 27). One rig
job per server; the server's log at verbosity 5 holds every draft with its three best
candidates, and `lab/qwen4_mtp_llama.py drafts` lines them up with the reply (its counts equal
llama.cpp's own in every run).

**The big model.** Flags common to both: `-m Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
-ngl 99 --cpu-moe -c 4096 -t 8 -fit off -np 1 --jinja` (the dense part on the GPU, every
expert on the CPU from the page cache, as for the reference runs of model §14). With the head:
`-md mtp-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 -ngld 99`
(the whole head on the GPU).

```
PY=$PYCPU bash lab/qwen4-mtp.sh flash-none-pc-a prose,code 48 none        # one rig job each
PY=$PYCPU bash lab/qwen4-mtp.sh flash-mtp3-pc-a prose,code 48 mtp 3
PY=$PYCPU bash lab/qwen4-mtp.sh flash-mtp3-tool-a tool 64 mtp 3
PY=$PYCPU bash lab/qwen4-mtp.sh flash-none-tool-a tool 64 none
```

| request | passes | drafted | accepted | at least 1, 2, 3 accepted | tokens a pass | tok/s without the head | tok/s with it | the same reply |
|---|---|---|---|---|---|---|---|---|
| prose | 19 | 56 | 27 | 0.737, 0.368, 0.316 | **2.42** | 3.97, 4.16 | 3.80, 3.80 | no, from token 7 on |
| code | 13 | 37 | 34 | 1.000, 0.846, 0.769 | **3.62** | 4.08, 4.51 | 7.06, 7.14 | yes, 48 of 48 |
| tool | 7 | 21 | 19 | 1.000, 0.857, 0.857 | **3.71** | 4.62 | 4.56 | yes, 27 of 27 |

(2026-11-25, with other work on the PC; tok/s is llama.cpp's `predicted_per_second` of the
reply. Prose and code ran twice each way, without then with the head and then with then
without (`-a`, `-b`); the drafts and acceptances were identical in both runs with the head,
token for token. "At least i accepted" is llama.cpp's "acc per pos": the share of passes
whose first i drafts were all accepted.)

- **Code: 1.6 to 1.7 times the speed (1.73 and 1.58 in the two paired runs). Prose: 0.96
  and 0.91, slower. The tool call: the same** (7 passes only, 27 tokens). The head drafts code and the call's syntax well
  (every first draft accepted) and prose poorly (one pass in three accepted nothing).
- **A pass costs 2.2 to 2.5 times a token here.** Code: 3.62 tokens a pass at 7.1 tok/s is
  0.51 s a pass, against 0.23 s a token without the head; prose: 0.64 s against 0.25 s. With
  every expert on the CPU, a pass of 4 positions reads the experts all 4 positions picked, and
  those overlap only in part: our exact model's picks say 4 consecutive positions pick 2.69
  times the distinct experts of one (§8). So the speed-up is about tokens a pass divided by
  that, not by 1: 3.62 / 2.2 = 1.6 for code, 2.42 / 2.5 = 0.97 for prose. This is the effect
  the MoE papers of `docs/prior-art.md` measure ("verification time by 2-3x").
- **The reply with the head is not always the reply without it.** Prose parted at reply token
  7 ("critical" without, "the" with), the same on both runs with the head; llama.cpp's
  verify batch rounds differently from one position at a time, and the token was a near tie
  (our exact model: 0.09 nats between the two, for "critical", §7). Each setting repeats
  itself token for token (two runs each, with and without), and the prose reply is one of
  three texts depending on the shape of the verify batches (DFlash 2 below wrote the head's
  with 7 drafts and a third one with 3). Code and the tool call came out the same in every
  setting. All are greedy text of the model within llama.cpp's arithmetic.

**The control, Qwen3.8-27B all in VRAM, with its own head** (a model the engine no longer runs; Rule 2's control,
`results/qwen.md`). Its head is unsloth's `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` from the 27B's
repository (1,369,590,656 bytes, the size the repository gives; downloaded for this work; 18
tensors: one dense layer of width 5,120 with a feed-forward of 17,408 at Q4_K and Q6_K,
`eh_proj` [10240 → 5120], its own copies of the embedding and the output matrix at Q3_K).
Flags: `-m Qwen3.8-27B-UD-Q3_K_XL.gguf -ngl 99 -c 4096 -fit off -np 1 --jinja`, with the head
`-md MTP/mtp-Qwen3.8-27B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 -ngld 99`. 128
tokens a request; one rig job each.

```
PY=$PYCPU bash lab/archive/qwen27-mtp.sh q27-none prose,code,tool 128 none
PY=$PYCPU bash lab/archive/qwen27-mtp.sh q27-mtp3 prose,code,tool 128 mtp 3
```

| request | passes | at least 1, 2, 3 accepted | tokens a pass | tok/s without | with | the same reply |
|---|---|---|---|---|---|---|
| prose | 60 | 0.633, 0.317, 0.167 | 2.12 | 31.1 | 38.1 (1.23×) | no, from token 14 on |
| code | 36 | 0.917, 0.806, 0.778 | 3.50 | 31.0 | **61.6 (1.98×)** | yes |
| tool | 7 | 1.000, 0.857, 0.857 | 3.71 | 31.0 | 64.4 (2.08×) | yes |

The control's head accepts about what the big model's does (slightly less on prose), and
there it nearly doubles the speed of code: in VRAM a pass of 4 positions costs little more
than one (3.50 tokens a pass at 1.98×: a pass is 1.77 times a token). **Rule 2's bar for code
is about 60 tok/s, not 31**, once the control is given its own head.

**The DFlash 2 draft on the big model**, the same flags as the head's runs with `-md
dflash-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-dflash --spec-draft-n-max N -ngld 99`
(llama.cpp picks its DFlash 2 driver from the file). Its driver logs no candidates, so the
counts are llama.cpp's own:

```
PY=$PYCPU bash lab/qwen4-mtp.sh flash-dflash7-pc prose,code 48 dflash 7
PY=$PYCPU bash lab/qwen4-mtp.sh flash-dflash3-pc prose,code 48 dflash 3
```

| request, drafts | at least 1, 2, … accepted | tokens a pass | tok/s | the head's, 3 drafts |
|---|---|---|---|---|
| prose, 7 | 0.714, 0.286, 0.143, 0.048, 0, 0, 0 | 2.19 | **2.02** | 2.42 at 3.80 |
| code, 7 | 0.889, 0.778, 0.667, 0.556, 0.444, 0.444, 0.333 | **5.11** | 4.29 | 3.62 at 7.06 to 7.14 |
| prose, 3 | 0.636, 0.318, 0.136 | 2.09 | 3.75 | 2.42 at 3.80 |
| code, 3 | 0.923, 0.846, 0.769 | 3.54 | 4.92 | 3.62 at 7.06 to 7.14 |

(Without a draft: prose 3.97 and 4.16, code 4.08 and 4.51. One run each with DFlash 2.)

- Over the first three positions the MTP head drafts as well as DFlash 2 or better, on both
  requests.
- DFlash 2 reaches further on code (5.11 tokens a pass with 7 drafts), and on this PC that
  buys nothing: a pass of 8 positions reads 4.3 times the experts of one (§8), so code ran at
  the speed it runs without a draft, and prose at half of it.
- With 3 drafts DFlash 2 made as many tokens a pass on code as the head (3.54 against 3.62)
  and ran 30% slower (4.92 against 7.06 and 7.14). Drafting itself is not the cause (llama.cpp
  counts 4.3 ms a draft for DFlash 2, 5.4 ms for the head); what is, was not found. One run.

The figures others report for the head, 1.3 to 1.7 times and "an accept length of 1.78",
fit what was measured here: 1.6 to 1.7 times on code in llama.cpp, and 1.78 tokens a pass
with one draft on prose on our exact model (§7). Whether they turn into speed depends on what
a pass of several positions costs, which is the subject of §8.

## 7. The lab's reference of the head, and what our exact model accepts

`lab/qwen4_mtp.py` is §3 on top of `lab/qwen4.py`: the head's weights from the sidecar,
decoded to f32, its layer run by `Qwen4`'s own mixer, attention, indexer and MoE (the head is
layer 48 to them), its input and output parts new. Given a finished `lab/qwen4.py` pass over
a sequence (its residual after layer 47 at every position, and its logits), `run` gives for
every position q what llama.cpp drafts from q: step 1 is the head over the whole sequence at
once, each position paired with the residual of the one before (zeros at 0), its cache filled
as llama.cpp's catch-up fills it; steps 2 and 3 run every chain at once, each reading the
cache up to its start and its own earlier steps (`chain_attention`, checked by `selfcheck`
against the cache's own attention: a chain step equals the next position when its input is
the same). Dense attention only: it refuses positions past 2,050.

```
PY=$PYCPU bash lab/qwen4-mtp-lab.sh prose      # lab/qwen4.py over llama.cpp's prompt and reply (1 rig job), then the head,
PY=$PYCPU bash lab/qwen4-mtp-lab.sh code       # its drafts against llama.cpp's, and acceptance (1 rig job)
bash "$MAIN/rig.sh" qwen-mtp 60 $PYCPU -I lab/qwen4_mtp.py selfcheck
```

The sequences are llama.cpp's own with the head (§6, `flash-mtp3-pc-a`), so that llama.cpp's
drafts can be lined up with the lab's position by position.

**Against llama.cpp's drafts**, every round llama.cpp drafted, step by step while the two
chains agree:

| request | first draft the same | second | third | where not |
|---|---|---|---|---|
| prose | 18 of 19 | 18 of 18 | 14 of 17 | near ties: our first two within 0.04, 0.07, 0.22 and 0.42 nats; llama.cpp's choice is our second or third |
| code | 13 of 13 | 12 of 12 | 12 of 12 | |

The probability llama.cpp gives the drafted token (over the head's top 10) and ours differ by
−0.011 on average, 0.18 at most (prose, 50 drafts), +0.001 and 0.08 (code, 37 drafts). The
two do not feed the head the same state: llama.cpp rounds the main model's activations to 8 bits, which moves its residual 10 to
20% by the last layer (model §14), and the head then runs on that. Near ties are where the
two may part, and they do; nowhere else.

**What our exact main model accepts**, teacher-forced on the same tokens (`accept`): α_i is
the share of positions where the head's i-th draft is our main model's argmax, among those
where the drafts before it were (counted only where the tokens of the sequence are our
model's argmax, so that our logits on them check the chain; llama.cpp's text left our argmax
at 3 of 47 prose positions, each a near tie: 0.09, 0.12, 0.15 nats; at the first of them,
reply token 7, llama.cpp without the head wrote our token):

| request (reply positions) | α₁ | α₂ | α₃ | tokens a pass, drafts of 1, 2, 3 (α) | the same, rounds walked along the reply |
|---|---|---|---|---|---|
| prose (47) | 36/47 = 0.766 | 21/35 = 0.600 | 14/20 = 0.700 | 1.77, 2.23, 2.55 | 1.78, 2.29, 2.29 |
| code (47) | 47/47 = 1.000 | 44/46 = 0.957 | 39/43 = 0.907 | 2.00, 2.96, 3.83 | 2.00, 3.00, 3.69 |

(Tokens a pass from α: 1 + α₁ + α₁α₂ + …. The walk runs the rounds greedy decoding would
run, from the first reply token, and goes on from the sequence's own token where our model
would have written another.) llama.cpp measured 2.42 and 3.62 with 3 drafts on the same
requests; our exact model gives 2.29 to 2.55 and 3.69 to 3.83: the same, within what 47
positions can tell. The head's confidence says
when: drafts it gave 0.95 or more (over its top 10) were accepted 49 times in 49; below 0.8,
20 of 29.

```
PY=$PYCPU; bash "$MAIN/rig.sh" qwen-mtp 60 $PY -I lab/qwen4_mtp.py accept $C/qwen-mtp/prose-head.pt 34   # 43 for code
```

## 8. What it would buy in our engine, and what it would take

*History (2026-11-25): the plan, priced before the head was built; the head is in the engine since, and what it does today is in "What holds today" at the top of this page.*

**Where a token's time goes now** (`results/qwen.md`, the run of stages 2 and 3, exact):
57 ms, 17.3 tok/s: GPU and hand-offs G = 15.4 ms (8.4 of it the fixed 4.61 GB at 488 GB/s),
CPU experts C = 17.8 ms (311 experts of RAM), SSD S = 23.8 ms (31 experts read and waited
for). 41.6 of the 57 ms are the token's own experts.

**What a verify batch of w = k + 1 positions costs.** The fixed weights are read once for
the batch; the experts are read once per distinct expert. How many distinct experts w
consecutive positions pick, per layer, from the picks of our exact model on three prompts
(the prose, code and question prompts of model §14: 150 positions, 48 layers, every window
of w consecutive positions; `lab/qwen4_mtp.py share`):

| positions w | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| distinct experts a layer | 10 | 16.5 | 21.9 | 26.9 | 35.5 | 43.1 |
| m(w), against one position | 1 | 1.649 | 2.192 | 2.686 | 3.552 | 4.314 |

```
PY=$PYCPU; bash "$MAIN/rig.sh" qwen-mtp 60 $PY -I lab/qwen4_mtp.py share $C/qwen-ref/prose-exact $C/qwen-ref/code-exact $C/qwen-ref/qa-exact
```

So a pass of 4 positions reads 2.7 times the experts of one, and the experts are 73% of a
token. The model of a pass, in exact mode:

```
T(k) = G + g·k + (C + S)·m(k+1) + H(k)
       g    = the GPU's extra time per extra position: the recurrent state's update (113 MB read
              and written) and its snapshot (118 MB, below), attention, the mixers; not measured
              (no batches yet): 1 ms taken, 2 ms as a check
       H(k) = the head: k draft steps of about 1.5 ms each (58 MB of fixed weights, a 358 MB
              output matrix, 10 experts and some 20 dispatches) and a catch-up batch, 0.5 ms
E(k) = 1 + (share of passes with at least 1 accepted) + … + (… at least k)
speed = E(k) / T(k)
```

It assumes the extra positions' experts are found in the tiers in the same shares as one
position's, and that the CPU and the SSD take time by the expert, not by the position (a CPU
expert serves the batch's positions from one read; the SSD reads a layer's misses one after
the other, which is the pessimistic case: in parallel, 10 take 4.5 ms against 0.65 for one,
which would shave 5 to 10% of S·m). One position alone: 1000 / 57 = 17.5 tok/s.

The parts of T(k), in ms:

| k drafts | GPU 15.4 + g·k | experts 41.6 · m(k+1) | head H(k) | T(k) |
|---|---|---|---|---|
| 1 | 16.4 | 68.6 | 2.0 | 87.0 |
| 2 | 17.4 | 91.2 | 3.5 | 112.1 |
| 3 | 18.4 | 111.7 | 5.0 | 135.1 |

With our exact model's acceptance (§7):

| | k | tokens a pass E(k) | T(k) | tok/s | against 17.5 | with g = 2 ms and 2.5 ms a step |
|---|---|---|---|---|---|---|
| prose | 1 | 1.766 | 87.0 | 20.3 | +16% | 19.7 |
| prose | 2 | 2.226 | 112.1 | 19.9 | +13% | 19.1 |
| prose | 3 | 2.547 | 135.1 | 18.8 | +7% | 18.0 |
| code | 1 | 2.000 | 87.0 | 23.0 | +31% | 22.3 |
| code | 2 | 2.957 | 112.1 | 26.4 | +50% | 25.4 |
| code | 3 | 3.825 | 135.1 | 28.3 | +61% | 27.0 |

(e.g. code, k = 3: E = 1 + 1.000 + 1.000·0.957 + 1.000·0.957·0.907 = 3.825; T = 15.4 + 3 +
41.6 · 2.686 + 5.0 = 135.1 ms; 1000 · 3.825 / 135.1 = 28.3 tok/s.)

- **It gains little on prose and a good deal on code, in exact mode: 19 to 20 tok/s on prose
  (+7 to +16%), 23 to 28 on code (+31 to +61%), from 17.5.** Not llama.cpp's 1.6 to 1.7 on
  code nor the 27B's 2, because 73% of our token is its own experts, and a pass of k + 1
  positions reads m(k+1) times them: what an accepted token saves is the GPU's 15.4 ms and the
  experts it shares with its neighbours in the batch (a third, for 4 positions), nothing
  more. The best k is 1 on prose and 3 (or more) on code; the head's confidence (§7) can
  choose it pass by pass, as Cascade does (`docs/prior-art.md`).
- A session of agentic coding is mostly the model's thinking, which is prose-like: half
  prose at k = 1 and half code at k = 3 gives 2 / (1/20.3 + 1/28.3) = 23.6 tok/s, +35%.
- **Never waiting for the SSD** (`--no-wait 0`, built for gpt-oss and not yet for this model when this was
  written; the default mode has had it for this model since, with the head; not exact): without S, a token is 33.2 ms (30.1 tok/s), and the head would give 36 to 37
  tok/s on prose and 42 to 54 on code by the same arithmetic. The SSD is the part that a
  longer verify batch multiplies most; without it the head is worth more.
- **What shrinks C or S raises the head's gain**, since T(k) multiplies them by m(k+1) and
  the plain token does not. `results/qwen.md` (main, "What each tier policy would serve")
  counts that moving the prompt's experts into VRAM would cut the CPU's part by about 40%;
  with C = 10.7 ms the same arithmetic gives code at k = 3 32.9 tok/s against 20.0 plain,
  +64%. (Its count for 8 tokens read together, 44 experts a layer, is this table's 43.1.)
- **Rule 2.** Even at 28 tok/s on code, the big model with its head stays below the control
  without one (31.0), and the control with its own head writes code at 61.6 (§6). The head
  does not change the verdict; it raises the bar.

**With main's numbers of 2026-11-25, evening** (`results/qwen.md`: "24 GB of RAM", "Prompts in
batches"). A written token after the code prompt, 24 GB of RAM for experts: GPU 21 ms, of it
F = 12.0 ms without experts (measured, `results/qwen.md`) and V = 9 ms of experts in VRAM at 25 us
each; CPU experts C = 9; SSD S = 17 exact, 1 never waiting. 47 ms exact (21.3 tok/s; the
lead measured 21.1), 31 ms never waiting (32.3; measured 31.7). A pass of k drafts:

```
T(k) = F + g·k + (V + C + S)·m(k+1) + H(k)          g = 1 ms, H(k) = 1.5·k + 0.5 ms, as above
     + 24 ms a batch call, today (48 round trips to the CPU; to be removed before the head)
```

Two lines a mode: as today, the hand-offs removed; and an expert in VRAM at its kernel's 7
us (V = 2.5 ms), the cut in work. Tokens a pass from §7's α for fixed k; for the rule of §12
(draft while the product of the head's p is at least 0.7), the walk along the two texts.

| tok/s | plain | prose, k = 1, 2, 3 | prose, the rule | code, k = 1, 2, 3 | code, the rule | T(1), T(2), T(3) ms | draft 1, 2, 3 pays above |
|---|---|---|---|---|---|---|---|
| exact | 21.3 | 24.3, 23.6, 22.3 | **26.8** | 27.5, 31.4, 33.5 | **33.0** | 72.7, 94.2, 114.0 | 0.55, 0.59, 0.63 |
| exact, an expert in VRAM at 7 us | 24.7 | 28.5, 27.8, 26.4 | **31.4** | 32.2, 37.0, 39.6 | **38.9** | 62.0, 80.0, 96.6 | 0.53, 0.58, 0.62 |
| never waiting | 32.3 | 38.1, 37.6, 35.9 | **41.9** | 43.2, 50.0, 53.8 | **52.8** | 46.3, 59.1, 71.0 | 0.49, 0.55, 0.60 |
| never waiting, an expert in VRAM at 7 us | 40.8 | 49.5, 49.5, 47.5 | **54.3** | 56.1, 65.8, 71.3 | **69.7** | 35.6, 44.9, 53.6 | 0.45, 0.52, 0.58 |

(e.g. exact, code, k = 3: X = V + C + S = 35 ms; T = 12.0 + 3 + 35 · 2.686 + 5.0 = 114.0 ms;
E = 3.825; 1000 · 3.825 / 114.0 = 33.5 tok/s.)

```
python -I lab/qwen4_mtp_check.py speed $C/qwen-mtp/mtp-check-prose.bin $C/qwen-mtp/mtp-check-code.bin [24]   # numpy only; 24: with today's hand-offs
```

- **When a draft stops paying.** The first draft pays while its acceptance exceeds the time it
  adds over a plain token's: (T(1) − T(0)) / T(0) = 0.55 exact, 0.49 never waiting. A further
  draft pays while the chance that it and all before it are accepted exceeds the time it adds
  over what a written token costs in the pass so far: 0.59 and 0.63 exact, 0.55 and 0.60 never
  waiting (taking the drafts before it as accepted). Prose's first draft clears it (α₁ 0.77);
  its third (0.77 · 0.60 · 0.70 = 0.32) does not, which is why prose is slower at k = 3 than at
  1 and why the rule drafts nothing at 12 of prose's 26 passes.
- **With today's 24 ms a batch call**, paid once a pass: one draft alone never pays (it would
  need an acceptance of 1.06 exact, 1.27 never waiting), and prose gains almost nothing (the
  rule: 22.6 exact against 21.3, 32.4 never waiting against 32.3). Code's three drafts still
  pay (27.7 exact, 40.2 never waiting), but their gain over the plain token is a half and a
  third of what it is without the hand-offs (33.5 and 53.8).
- **Rule 2.** Never waiting, the big model with its head passes the control with its head on
  prose (41.9, and 54.3 at 7 us, against 37.9) and on code once an expert in VRAM costs its
  kernel's time (69.7 against 61.7). Exact reaches it on neither.

**What the engine must have first.**

1. **Batches with an output at every position** (in work: prompt batches, `engine/src/qwen4.rs`):
   logits at each of the k + 1 positions and the residual after layer 47 at each (the head's
   input). A verify batch is small and comes every pass, so what a batch costs beyond its
   weights (dispatches, the mixers' shapes) counts more than for a prompt.
2. **Taking back what was rejected.** The attention caches and the indexer's keys only drop
   positions. The 36 recurrent layers' state (118 MB: S 113.2 MB, conv 4.4 MB; model §11) and
   the n-gram layer's (the last two tokens and nine c vectors, 0.37 MB) cannot: keep the state
   after each of the batch's last k + 1 positions, as llama.cpp does (k extra copies, 118 MB
   of VRAM each, (k + 1) × 118 MB written a pass: about 0.25 ms a position at 490 GB/s), which
   needs the recurrence kernel to write its state mid-batch. The other way, a copy before the
   batch and the accepted positions run again, costs a second pass.
3. **The head** as a 49th layer of kernels the engine has (the mixers, the attention with its
   indexer, the MoE, the output mixer) plus `eh_proj` and two norms; its weights are Q4_0
   (the CPU's 4-bit kernel takes any table of 16 values; the GPU needs a Q4_0 product or the
   head converted); its own cache; and its catch-up over every batch the main model runs,
   the prompt's included.
4. **A place for it.** On the GPU: its 58 MB and an output matrix (the main model's Q8_0 one,
   already there, at 1.4 ms a step; or the sidecar's Q4_0 copy, 358 MB more VRAM, at 0.7 ms).
   Its 512 experts (1.42 GB) are a 49th layer to the tier rules: 10 a step, chosen like any
   layer's, hot ones in VRAM, the rest in RAM. With k = 3 the snapshots (354 MB), the head's
   fixed part and its cache at 32K (78 MB) take 0.5 GB of VRAM, 180 experts' worth (6% of
   the 3,021 now there), about 0.5 ms a token more on the CPU (a computed guess).

## 9. Not checked

- vLLM's and SGLang's code for the head (not on disk, not read); transformers has none. The
  head's forward here is llama.cpp's reading, confirmed only by the lab drafting what
  llama.cpp drafts.
- Positions past 2,050, where the head's indexer would pick blocks (the lab refuses them).
- Sampling at a temperature, and `--spec-draft-sampling probabilistic`. (Since: the head drawn as the server draws, §14;
  rejection sampling built for Qwen4-35B-A3B's exact words, "What holds today" above.)
- Thinking on: every request had thinking off, and a reasoning model writes most of a coding agent's
  tokens as thinking, which reads like prose.
- Acceptance beyond these short replies: 39 passes of the big model in llama.cpp, 94 reply
  positions in the lab (prose and code; the tool call was not run in the lab). The rates
  carry the uncertainty of such counts: α₂ on prose is 21 of 35.
- llama.cpp with the head at 1 or 2 drafts on the big model: only 3 was run (acceptance at 1
  and 2 follows from it, speed does not).
- Why DFlash 2 at 3 drafts ran 30% slower than the head at the same tokens a pass (§6).
- Everything in §8 that depends on batches in our engine: g, the CPU's cost of an expert for
  several positions, the SSD's for a layer's several misses. Computed, not measured.
- The check files cover positions below 2,051 only (82 and 91 positions): the head's indexer
  never picks blocks in them, and a refusal that cuts a block of four is not exercised. The
  rule for how many to draft rests on 48 written tokens a text and 95 drafts of llama.cpp;
  its threshold was not tried in an engine. Never waiting's stand-ins in a checking batch
  were not looked at.

## 10. Recommendation

*History (2026-11-25): the head is in the engine since, and on by default in `qwen` since 2026-11-30; this is what was advised before it was built.*

Build it, but third: after batches (in work) and after the recurrent state can be kept
mid-batch, since a verify pass is a batch of 2 to 4 positions and a rejected draft must be
taken back. The head is one more layer of kernels the engine already has, so it is the cheap
part. Expect, in exact mode, about +15% on prose with one draft and +30 to +60% on code and
tool calls with two or three (19 to 20 and 23 to 28 tok/s from 17.5), with the draft length
chosen pass by pass from the head's confidence; not llama.cpp's 1.6 to 1.7 times and not
the 27B's 2, because three quarters of our token is its own experts and a verify batch reads
most of them again for every position it adds. It will not pass Rule 2 by itself: the
control writes code at 61.6 tok/s with its own head. It multiplies whatever cuts the
experts' bytes: never waiting for the SSD would lift its gain to +20 to +80%.

## 11. The head's check file, for the engine

What `engine verify` is to the model (`lab/qwen4.py model-check`), this is to the head: the
lab's reference at every position of two texts, so that the engine's head can be compared
with it before the head drafts anything. Two files, in `results/cache/qwen-mtp/`:

| file | text | positions (prompt + written) | bytes |
|---|---|---|---|
| `mtp-check-prose.bin` | the prose request of §6: the prompt and llama.cpp's reply with the head | 82 (34 + 48) | 18,499,232 |
| `mtp-check-code.bin` | the code request of §6 | 91 (43 + 48) | 20,529,632 |

Both rest on exact passes made today with today's `lab/qwen4.py` (rotary angles in f32, as
transformers computes them): `prose-main-r32/`, `code-main-r32/` beside them.

**Layout**, little-endian, blocks in this order (T positions, S = 3 draft steps, H = 4
streams, D = 2,560, K = 10 tokens kept, U = 10 experts used; `lab/qwen4_mtp_check.py` holds
it as code, `blocks()`):

```
8 u32   T, S, H, D, vocabulary (248320), K, U, F (the first written position: the prompt's length)
u32     [T]          tokens      t_q
f32     [T][H][D]    h_in        what step 1 at q reads beside t_q: the main model's residual after
                                 layer 47 at q - 1, all four streams (zeros at q = 0)
u32     [T][2]       main_ids    the main model's two most likely next tokens at q (its argmax at q
                                 is what it writes at q + 1)
f32     [T][2]       main_logp   their natural log-probabilities over the vocabulary
then for each step s = 1, 2, 3 of the chain started at q:
u32     [T][K]       ids_s       the head's ten most likely tokens at step s, best first; ids_s[q][0] is the draft d_s
f32     [T][K]       logp_s      their natural log-probabilities over the vocabulary
f32     [T][D]       mix_s       the head's token-mixer input h (its first mixer's output, §3)
u16     [T][U]       picks_s     its experts, best first
f32     [T][D]       moe_s       its MoE input h'
f32     [T][H][D]    out_s       the residual it hands to step s + 1 (R_s of §3)
```

**What each row means.** Step s of row q sits at position q + s − 1 and reads (d_{s−1},
out_{s−1}) of the same row, with d_0 = t_q and out_0 = h_in[q]. Its attention reads the
head's cache at positions 0 … q, whose entry at q′ is step 1 of row q′ (the pair (t_q′,
h_in[q′]), as llama.cpp's catch-up fills it, §3), and the entries of steps 2 … s of its own
row. So the file is self-contained: an engine fed `tokens` and `h_in` alone computes every
block of it, without running the main model. The main model's own residuals are compared by
`engine verify`; here they are given, so that the head is compared alone.

**Commands.**

```
PY=$PYCPU bash lab/qwen4-mtp-check.sh prose           # exact pass (1 rig job) and the file (1 rig job); code the same
python -I lab/qwen4_mtp_check.py show $C/qwen-mtp/mtp-check-code.bin        # numpy only: no rig
python -I lab/qwen4_mtp_check.py accept $C/qwen-mtp/mtp-check-code.bin      # acceptance from the file alone
python -I lab/qwen4_mtp_check.py compare REFERENCE.bin OTHER.bin            # two implementations
python -I lab/qwen4_mtp_check.py selfcheck                                  # the layout read back
```

`accept` on the files alone gives §7's numbers exactly (prose α 36/47, 21/35, 14/20; code
47/47, 44/46, 39/43; the same walks). An engine that writes its own outputs in the same
layout (the inputs copied) is compared by `compare`; or the engine reads the file and makes
the same comparison in Rust, as `verify` does.

**What agreement to expect between two f32 implementations.** Measured with the lab against
itself, the head run on the prose pass made before today's change (rotary angles in f64):
its inputs `h_in` are 3.0e-6 apart (root of the mean square difference over the root of the
mean square, as `verify` measures, at most over the rows).

```
python -I lab/qwen4_mtp_check.py compare $C/qwen-mtp/mtp-check-prose.bin $C/qwen-mtp/prose-main.bin
```

| step | the same draft | the same ten, in order | the same experts | log-probabilities off by at most | mixer input, MoE input, residual out, off by at most |
|---|---|---|---|---|---|
| 1 | 82 of 82 | 82 of 82 | 82 of 82 | 6.0e-5 | 2.4e-6, 8.3e-6, 8.9e-6 |
| 2 | 82 of 82 | 82 of 82 | 82 of 82 | 1.5e-4 | 7.3e-6, 9.6e-6, 9.0e-6 |
| 3 | 82 of 82 | 82 of 82 | 82 of 82 | 1.9e-4 | 7.5e-6, 9.9e-6, 1.0e-5 |

So an engine fed the file's own inputs should meet it within about 1e-5 in every vector and
2e-4 nats in every log-probability, with every draft, every list of ten and every expert the
same, **except at ties**: where the file's own two candidates are closer than about 1e-3
nats, either is right. The files hold few: the smallest gap between a draft and the second
token is 1.9e-4 nats (prose, step 2, row 69: a tie), then 0.024 (code, step 2); inside the
lists of ten, neighbours come as close as 9e-5 (prose, step 3), so the order of the lower
ranks may swap. The experts' weights are not in the file; a differing pick at the tenth
rank is a tie if its weight and the eleventh's are within a few parts in a million (the
model's gate on 2,150 tokens met its first such tie at token 1,845, `results/qwen.md`).
`compare` prints, for every differing draft, how far apart the reference's first two were.

**What is not a tie.**

- *The main model's Q8_0 embedding and output matrix in place of the head's Q4_0 copies*
  (`lab/qwen4_mtp.py check ... --main-io`; a design the engine might choose, §8): another
  head. On prose: 4 of 82 first drafts differ, 6 of 78 second, 3 of 72 third; the lists of
  ten agree in order at 3 of 82; log-probabilities up to 0.98 nats apart, vectors 5e-2; 16
  rows pick other experts at step 1. It accepts no better (α 0.723, 0.697, 0.682 against
  0.766, 0.600, 0.700; drafts of 1: 1.66 tokens a pass against 1.78). The engine must use the
  sidecar's own `token_embd` and `output` to meet the file, or the file must be made again
  with `--main-io`.
- *A deliberate bug*: the head's logits taken through the main model's output mixer
  (`output_hc_*`) instead of its own (`nextn.hc_head_*`), a slip that reusing the main
  model's code invites (a scratch script, in the report). 13 of 82 first drafts differ, at
  gaps of the reference up to 2.2 nats; no list of ten agrees in order; log-probabilities up
  to 6.4 nats apart; acceptance falls (α₁ 0.660 for 0.766). Its vectors agree to 5e-6, its
  experts at every row: the file's blocks say where an error is, here after the residual.
- *llama.cpp* (§7), whose head reads a residual 10 to 20% away from ours because of its 8-bit
  activations: 4 drafts of 54 differ on prose, all at gaps under 0.42 nats.

## 12. The driver's rules, for the engine

What llama.cpp's MTP driver does (§4), written as the rules an implementation needs, with
what this document measured behind the choices.

**Writing at temperature 0.** A pass from position p₀, where t_{p₀} is the token the main
model wrote last and has not yet run: draft d₁ … d_k with the head (k by the rule below),
then run the main model once over the k + 1 positions p₀ … p₀ + k holding [t_{p₀}, d₁, …,
d_k]. Draft d_i is accepted when it equals the main model's argmax at position p₀ + i − 1
and every draft before it was accepted. The pass writes the accepted drafts d₁ … d_a and the
main model's own argmax at p₀ + a (the token after d_k when all k are accepted). That token
is t_{p₀′} of the next pass, p₀′ = p₀ + a + 1. The argmax must be the one a single step
takes (the same function, the same ties), and the batch must give the single step's bits,
as the engine's batches do (`results/qwen.md`: a step and a batch hash the same): then the
text is exactly the text without the head.

**Writing with sampling.** Keep the drafts greedy and check them by sampling: at each
position p₀ + i − 1 in order, draw the main model's token with the request's sampler from
its logits there; accept d_i if the draw equals it; at the first draw that differs, write
the draw and end the pass; after d_k, draw once more. Every written token is then a draw of
the main model given the tokens before it, the distribution is exactly the main model's, and
if the sampler takes one random number per written token, in order, the text is the same as
without the head for the same seed (llama.cpp's `common_sampler_sample_and_accept_n`; the
rejected draft takes no draw of its own). The other way, rejection sampling against the
head's distribution (llama.cpp's `--spec-draft-sampling probabilistic`, Leviathan et al. and
Chen et al. in `docs/prior-art.md`), keeps the distribution too but not the seed's text and
needs the head's probabilities; not needed. Acceptance at a temperature was not measured. (Built since
2026-12-10 behind `KEYHOLE_REJECT=1`, which the app and `chat.sh` set for Qwen4-35B-A3B's exact words with the head:
some 2.5% more written on the same passes; [results/qwen4-35b.md](../results/qwen4-35b.md), "What holds today".)

*What sampling leaves of it, measured without the head (2026-11-26).* A greedy
draft can only be accepted where the main model's draw is its most likely token. The
server now counts that for every request (`engine/src/server.rs`: a line after the
request's line of record, by kind of token). The scripted session
(`KEYHOLE_SAMPLE=1 bash lab/session.sh qwen session OUT`, the server's sampling as Claude
Code leaves it: temperature 1, top_p 0.95, top_k 20; never waiting; 1,713 tokens written):
**in calls the draw is the most likely token at 791 of 797 tokens (99.2%), in thinking at
760 of 916 (83.0%)**; the session had no answer text. So in calls, half of what real
sessions write, sampling takes nothing from the head; in thinking each draft is accepted
at most 83% as often as at temperature 0, and there rejection sampling against the head's
distribution would be the way to more, if thinking turns out to matter.

**The head's own cache.** One attention layer, the main model's positions: keys and values
(2 × 256 each), the indexer's raw key (128) and the pooled key of every complete block of
four, exactly as one of the main model's attention layers keeps them. The entry at position
q is always step 1 on (t_q, the main model's residual after layer 47 at q − 1), zeros at q =
0, whoever wrote t_q: never a draft step's entry (which reads the head's own residual R).

- During a draft, steps 2 … k put entries at p₀ + 1 … p₀ + k − 1 (step 1's entry at p₀ is
  the true one and may stay). They are scratch: drop them when the draft is done.
- After the checking batch, the head runs once more over the accepted positions (the
  **catch-up**): p₀ + 1 … p₀ + a, each pairing the token there with the main model's residual
  at the position before, which the checking batch just produced. llama.cpp runs it over all
  k + 1 positions and drops the refused ones; the same.
- The next draft's step 1 pairs t_{p₀′} with the main model's residual at p₀ + a.
- Refused positions leave nothing in the head's cache. If a refusal cuts into a block of four,
  that block's pooled key must not exist (it is complete only when its four positions are).

**The catch-up over positions the main model ran without the head.** Every position the main
model runs goes through the head's catch-up, so that its cache has no hole: the prompt (one
batch over its positions, paired with the prompt batch's residuals shifted by one, zeros at
position 0), and any token written by a plain step (when the rule drafts nothing, below). It
needs no logits, so not the output matrix: one layer of the head over the batch, about one
48th of the main model's work on it. The main model's batches must therefore keep the
residual after layer 47 at every position, not only at the last. (llama.cpp pairs a new
request's first position with the last residual of the request before, `pending_h`, a
leftover; use zeros, as the check file does.)

**The checking batch.** k + 1 positions, [t_{p₀}, d₁, …, d_k] at p₀ … p₀ + k, through the
whole main model as a prompt batch runs, routed as single steps would be (exact mode: the
same experts; never waiting: the same stand-in rule). It must return the logits (the argmax;
all of them for sampling) and the residual after layer 47 at every one of its positions.
Experts are counted once per distinct expert (§8); moves of experts into VRAM should count
only accepted positions (refused tokens are not the text).

**What a refusal takes back** (a of k accepted: positions p₀ + a + 1 … p₀ + k go):

| state | how |
|---|---|
| keys, values and indexer keys of the 12 attention layers, and of the head | drop the positions; a pooled block key whose block loses a position is dropped |
| the 36 recurrent layers: S (113.2 MB) and the conv window (4.4 MB) | the state as it was after position p₀ + a: keep it after each of the batch's positions but the last (k copies of 118 MB), or after the last only and run the accepted positions again (a second pass: no) |
| the n-gram layer: the last two tokens and the last nine c vectors (0.37 MB) | the tokens follow from the text; keep the batch's c vectors per position and cut them at p₀ + a |
| the sampler's history (penalties), the counts that move experts | only accepted tokens enter them |

**How many to draft.** The head's confidence in its draft, p = its probability over its own
ten best (the softmax of `logp_s` of the check file, llama.cpp's `--spec-draft-p-min`
quantity), says how likely the draft is accepted. Rule: **draft step j while the product of
p over steps 1 … j stays at 0.7 or above, at most 3; when p₁ is below 0.7, draft nothing and
take a plain step** (no batch at all). (The engine's floors today: 0.7 exact and 0.3 never waiting (`SURE`), 0.8 exact
where a drawn reply is not a call (`SAMPLED`), and 0.5 on Qwen4-35B-A3B's files in 4 to 6 bits; "What holds today" above.)

- Why 0.7: a further draft pays when the chance that it and all before it are accepted
  exceeds the time it adds over the time a written token costs in the pass so far. With §8's
  parts (today's numbers, below) that is 0.55, 0.59 and 0.63 for drafts 1, 2 and 3 in exact
  mode, 0.49, 0.55 and 0.60 never waiting. 0.7 sits above all six, because the head's
  confidence is only roughly a probability.
- How good a probability it is (`python -I lab/qwen4_mtp_check.py calibrate ...`, stored runs
  only):

| drafts checked | product of p at least 0.7 | below 0.7 | product at least 0.95 |
|---|---|---|---|
| llama.cpp's own drafts on the big model (§6: prose, code, tool; 95) | 65 of 66 accepted | 15 of 29 | 47 of 47 |
| the lab's head on our exact model (the two check files; 238) | 144 of 150 | 57 of 88 | 98 of 98 |
| the 27B control's head, for comparison (233) | 154 of 165 | 22 of 68 | 116 of 116 |

  On code the head is underconfident (a product of 0.5 to 0.7: 18 of 20 accepted); on prose
  its middle range means what it says (0.3 to 0.7: 27 of 48).
- What the rule did on the two texts, walked as greedy decoding would (`accept CHECK --rule
  0.7`): prose 26 passes for 48 tokens, 12 of them drafting nothing (with 3 drafts always:
  21 passes); code 14 passes, 9 of them drafting 3 (always 3: 13). By §8's arithmetic its
  speed is the best, or within 3% of the best, of θ = 0.5, 0.6, 0.7, 0.8, 0.9 and of every
  fixed k, in all four lines of §8's last table; on prose it beats every fixed k by 7 to 10%
  (its plain steps cost no batch), on code it is the same as 3 always.
- At most 3: the files and llama.cpp's runs cover three steps; the card says the head was
  "trained with multi-steps", but how far its fourth draft goes was not measured.
- Past three (measured on 2026-12-04, `results/qwen.md`, "Deeper passes where the head is
  sure"): on the code reply never waiting, the fourth to seventh drafts are kept about as often
  as the first three (0.87, 0.87, 0.73, 0.86 by depth with seven always drafted). With `--draft
  K` above three, a pass drafts past the third only while the product stays at 0.7 or above
  (`DEEP`, or the mode's floor where that is higher), and not at all where the caller draws and
  no call is being written. Six drafts so wrote the code reply 5% faster than three, but with the
  Swift adapter 2% slower, and prose and the scripted session no faster; the default stays three.
  On Qwen4-35B-A3B with the head of 2026-12-07, whose later drafts are kept more often, up to 8 at
  a floor of 0.9 (`--draft 8`; the engine makes 7 at most, a run of 8 positions less the pass's token) wrote the code
  reply 3 to 4.6% faster, and the app starts the files in 4 to 6
  bits so (`results/qwen4-35b.md`, "Deeper drafts with the head of 2026-12-07"); the engine's
  default stays three.

## 13. A checking run as the engine now runs it, and what it shares (2026-11-25, night)

Short runs are in the engine (`results/qwen.md`, "A token outside the drive"): up to 8
positions go through the step's hand-off, every position's output at once, each with a
step's bits. So the cost of a checking run can be measured instead of assumed, and section
8's model needs one correction.

**What a run's positions share**, from 2,150 recorded tokens replayed through the tiers
(VRAM 2,564 experts, RAM 8,642, least recently used; the 1,150 tokens after a 1,000-token
prompt; a replay of `C/qwen-long/wiki-2150-routing.npz`, no clock):

| run of w positions | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| different experts a layer | 10 | 16.2 | 21.5 | 26.3 | 35.0 | 42.7 |
| picks outside VRAM, different ones a position | 286 | 237 | 215 | 199 | 180 | 167 |
| against one position's | 1 | 0.83 | 0.75 | 0.70 | 0.63 | 0.59 |
| experts read from the SSD, a position | 23.2 | 23.2 | 23.2 | 23.2 | 23.2 | 23.1 |

The CPU's bytes are shared as section 8 took them to be (the engine reads an expert of RAM
once for all the positions of a run that picked it). **The drive's are not.** An expert is
missed because nothing used it lately, so the positions beside it did not pick it either,
and where two positions of a run do pick the same missing expert, one token at a time
reads it once too. Section 8 multiplied the drive's part by m(w) (2.69 at 4 positions); it
is w, less what a deeper queue and one wait a layer give back.

**Measured in the engine** (the prose prompt read in runs, hot set pinned and still): GPU and hand-offs 15.3 ms for a step, 22.4 for a run of 2, 24.0 for 4, 26.4
for 8; the CPU's experts a position 0.86, 0.71 and 0.64 of a step's; the drive's part a
position 21.9, 19.0 and 18.1 ms at 2, 4 and 8 (a cold prompt, 43.5 misses a position).

**The arithmetic again**, with today's parts of a written token (24 GB of RAM; code: GPU
18.1, CPU 10.3, SSD 13.8 exact or 1.3 never waiting; prose: 15.5, 14.3, 13.0 or 1.3) and

```
T(k) = GPU(k+1) + H(k) + (k+1) * C * c(k+1) + (k+1) * S * 0.9
       GPU(w) = 22.4, 23.2, 24.0 ms for 2, 3, 4 positions (3 interpolated)
       H(k)   = 1.5 k + 0.5 ms for the head's drafts and its catch-up (assumed, as in section 8)
       c(w)   = 0.86, 0.78, 0.71 (measured at 2 and 4)
       0.9    = the drive's part a position in a run against a step's (estimated from one wait a layer)
```

| tok/s | plain (measured) | k = 1 | k = 2 | k = 3 |
|---|---|---|---|---|
| exact, code | 23.2 | 29.9 | 33.6 | **35.4** |
| exact, prose | 22.9 | **24.4** | 23.4 | 21.9 |
| never waiting, code | 34.0 | 46.6 | 56.6 | **63.3** |
| never waiting, prose | 33.1 | 36.3 | **37.0** | 36.3 |

(e.g. exact, code, k = 3: 24.0 + 5.0 + 4 x 10.3 x 0.71 + 4 x 13.8 x 0.9 = 108.0 ms for
3.825 tokens; never waiting, prose, k = 1: 22.4 + 2.0 + 2 x 12.8 x 0.86 + 2 x 1.3 x 0.9 =
48.7 ms for 1.766.) The control with its head writes 37.9 (prose) and 61.7 (code).

- **Code gains what section 8 said and prose less.** In exact mode the drive is now half
  of an accepted token and no run shares it: what cuts misses (a better rule for what RAM
  keeps, more experts held) is worth more with the head than without.
- **The first extra position costs the GPU 7 ms** (22.4 against 15.3), the next two 0.8
  each. A step's kernels read the fixed weights at 489 GB/s; a run of 2 pays for
  something a run of 8 uses. That, not the experts, is why one draft barely pays on
  prose: with a run of 2 at 17 ms, never waiting prose at k = 1 would be 41 tok/s. To be
  looked at when the head is built.
- **How many to draft should follow the mode.** A further draft pays while the chance
  that it and all before it are accepted exceeds what a further position adds over what a
  plain token costs: in exact mode about 0.6 (a position adds its own misses), never
  waiting about 0.3, where runs of more than 4 pay too. Section 12's 0.7 is right for
  exact mode and too careful for never waiting.
- **A second source of drafts** for the same run: tokens copied from the context (the
  last few tokens found earlier in the conversation, the tokens that followed them
  proposed; "prompt lookup decoding", `docs/prior-art.md`). Claude Code's replies repeat
  paths, code and whole blocks of what the model has just read, and a run of up to 8 has
  the room. No probability comes with such a draft: the length of the match and whether
  the head's first draft agrees stand in for it. After the head works.
  *Built on 2026-12-04* (`engine/src/qwen4/lookup.rs`; `KEYHOLE_LOOKUP=0` turns it off): the
  match's length stands in as a chance the engine counts as copies are kept, starting from a
  replay of the recorded sessions; a long match drafts alone, with no step of the head's, a
  shorter one carries on where the head's drafts are its own; up to 7 drafts a pass. On
  Qwen4-35B-A3B's 4-bit file a file written again went from 2.73 tokens a pass to 7.41 (125.4
  tok/s to 239.8), and the prompts of record that repeat little wrote as fast as before
  (`results/qwen.md`, "Drafts copied from the context").

## 14. The head under the server's sampling, and what a pass costs where a token never waits (2026-11-27)

*History: this section's "the default mode loses" is the result of 2026-11-27. Since 2026-11-30 the default mode `qwen` runs with the head wherever its file is, at 59.8 to 61.3 tok/s on the code reply against 50.6 to 50.9 without it (`results/now.md`; `results/qwen.md`, "The head in a session").*

The head was measured at temperature 0, and drawn as the server draws only in a session of
the default mode, where it gained nothing; its room in VRAM was named as the cause
(`results/qwen.md`, "The head in a session"). Another engine for the same model keeps its head
in 0.7 to 1 GiB by computing the head's output over a list of tokens, keeping no second
embedding in VRAM and holding the head's experts in 2 bits ([prior art](prior-art.md),
"Strata"). Before any of that was built, this section measured what the head costs and gives
when the tokens are drawn as the server draws them (temperature 1, top-p 0.95, top-k 20, as
Claude Code leaves them), and where a pass's time goes. In short: the server's sampling keeps
72 to 95% of the drafts; the head pays in exact mode (+3 to +10% on two replies, +6% in the
scripted session); in the default mode it loses (−3% and −20% in two pairs of runs of the code
reply, −23% in the session),
because a pass of four positions costs 3.7 steps there and most of that is per position, not
the head's room. A lighter head was priced, not built: it cannot close that gap.

**How it was measured.** `run` draws its tokens as the server does when it is given the
server's sampling: one number of the sampler's generator a written token, in order, with the
head or without it (sampling.rs; without these flags it takes the most likely token, as
before). The build is main 1b7674e with that change; 24 GB of RAM for experts and a context of
32,768 positions, as the launchers have them; each pair in one rig job, the run without the
head first, one run each. MTP is `models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf`.

```
$E run $MFLASH $WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 [--no-wait 0] --temperature 1 --top-p 0.95 --top-k 20 --seed 1 [--head MTP]
$E run $MFLASH $WARMQ C/qwen-ref/prose-tokens.bin --tokens 250 ...        (the same flags)
KEYHOLE_SAMPLE=1 KEYHOLE_TURNS=1 bash lab/session.sh qwen session OUT ENGINE [--head MTP]
KEYHOLE_SAMPLE=1 KEYHOLE_TURNS=1 bash lab/session.sh qwen-exact short OUT ENGINE [--head MTP]
KEYHOLE_TIMES=1 $E run ...                                                (where a pass's time goes, below)
```

**A fault in the two replies drawn with `run`, found on 2026-12-06.** `run` read the sampler's
`--top-k 20` as the indexer's budget as well, so those runs kept 20 positions of the sparse
attention's 2,048 ([results/README.md](../results/README.md), "The drawn runs' budget"). The two
sessions went through the server and did not have it. Each pair of replies ran with it on both
sides, so the head against no head stands as a comparison; the share of drafts kept and the tok/s
of the two replies are of a model with that budget, and were not measured again.

**Where the head's VRAM goes**, from the file's table of tensors (§2) and the buffers the
engine makes for the head (`Qwen4::open_with`), at a context of 32,768 and three drafts at most;
an expert is 2,764,800 bytes:

| part | MB | experts' room |
|---|---|---|
| its 512 experts, gate, up and down (Q4_0) | 1,415.6 | 512.0 |
| its output matrix, a row for each of the 248,320 tokens (Q4_0) | 357.6 | 129.3 |
| three more copies of the 36 recurrent layers' state, one for each draft a pass can take back (k::RING) | 353.0 | 127.7 |
| its cache: keys, values and the indexer's keys of one attention layer, at 32,768 positions | 155.2 | 56.1 |
| attn_q, attn_k, attn_v and attn_output (Q4_0) | 28.0 | 10.1 |
| the two mixers' down and up and its output mixer's (Q4_0) | 11.1 | 4.0 |
| eh_proj, as its two halves (Q4_0) | 7.4 | 2.7 |
| the indexer (BF16), the router (as bf16), the shared expert, the norms | 8.9 | 3.2 |
| **all** | **2,336.7** | **845** |

Measured at the load: 847 experts fewer in VRAM with the head on both replies (3,312 and 2,465
after the code prompt, 3,627 and 2,779 after the prose prompt, whose batches are shorter), and
819 and 820 fewer in the two sessions. The head keeps no embedding in VRAM: the CPU decodes a
token's row from the head's own copy in RAM (357.6 MB of RAM), so there is no second embedding
to take out. What the lighter head of another engine takes out would give back here, by the same
arithmetic: its output over a list of the 30,000 to 60,000 tokens English and code text uses,
about 100 to 115 experts' room (a row is 1,440 bytes, 1,920 rows an expert); its experts in 2
bits with a scale per 32 or 64 weights, 228 to 256 more; together 330 to 370 of the 847.

**What the server's sampling keeps, and what it costs** (one run each):

| | written, tok/s: without, with | experts in VRAM: without, with | tokens a pass | drafts kept | the same text |
|---|---|---|---|---|---|
| exact, code reply | 20.89, **23.08** (+10%) | 3,312, 2,465 | 2.66 | 156 of 175 (89%) | yes, 250 of 250 tokens |
| exact, prose reply | 20.70, 21.36 (+3%) | 3,627, 2,779 | 1.81 | 112 of 134 (84%) | yes, 250 of 250 |
| exact, the session's first five requests | 17.0, **18.1** (+6%) | 3,389, 2,569 | 3.21 | 536 of 562 (95%) | no: the server draws from the clock |
| default, code reply | 38.79, 37.50 (−3%) | 3,284, 2,465 | 3.47 | 178 of 212 (84%) | no, from token 56 on |
| default, prose reply | 29.75, 32.46 (+9%) | 3,626, 2,779 | 1.92 | 120 of 251 (48%) | no, from token 7 on |
| **default, the session** | **31.9, 24.6 (−23%)** | 3,381, 2,562 | 2.82 | 948 of 1,320 (72%) | no |

- **Drafts are kept under sampling**: 84 to 95% of them in exact mode, where a pass drafts on while
  the head's confidence stays at 0.8 or above where drawn tokens are not a call's (`SAMPLED`; 0.7 in
  a call), and 48 to 84% in the default mode, which drafts down to 0.3 (72% over the session's first seven requests, 67
  to 95% request by request: the server counts a request's passes when the next prompt comes).
- **Exact mode gains** 10% on the code reply, 3% on the prose reply and 6% in the session's first
  five requests (it wrote 1,079 tokens with the head and 707 without, so the two runs are two
  texts), where at temperature 0 the same session gained 22% (`results/qwen.md`). The launchers'
  `qwen-exact` keeps the head.
- **The default mode loses**: 3% on the code reply and 23% in the session, slower in each of its
  eight requests (21.0 to 29.9 tok/s with the head, 26.7 to 37.1 without; 1,725 and 1,378 tokens
  written). A second pair of the code reply, the one timed below, lost 20% (37.82 and 30.44 tok/s;
  2.81 tokens a pass, 161 of 242 drafts kept): in this mode every run of a reply is another text,
  and in that one the drafts were kept less. On 2026-11-26 the same session had 29.9 and 30.3
  tok/s; why the loss is larger on today's build was not traced. The text with the head parts from
  the text without it at the first stand-in that differs (the head's room changes what VRAM
  holds), so the prose pair, which parts at its seventh token, compares two replies more than two
  engines: its +9% is not the head's.
- **Following a kept text does not measure the head here.** The code reply drawn without the head
  and kept (`--save`), then written again with the head (`--follow`): 26.90 tok/s, 2.94 tokens a
  pass, 165 of 246 drafts kept (67%), where the head's own drawn run kept 84%. A run in this mode
  draws from logits of its own (the same most likely token as the kept run at 92.4% of positions,
  KL 1.28e-1 on average), and the head drafts toward those, not toward another run's draws. The
  same reply followed without the head: 39.67 tok/s.

**The text is the text without the head, drawn as well.** At each position of a checking run the
caller's sampler draws once from the model's logits there, with the next number of its
generator; a draft stays while it is the draw, the first draw that is not ends the pass and is
written, and the positions after it are taken back with no draw of their own (`Qwen4::write`). So
every written token is a draw from the model's distribution given the tokens written before it,
with the number a step would have used for it, whatever the drafts were: with a fixed seed and
logits that are a step's to the bit (exact mode, the hot set pinned and still: a batch gives a
step's bits), the text is the same token for token, and over seeds the distribution is the
model's. The head decides only which positions are computed ahead. Tested: exact, seed 1, the
same 250 tokens with and without the head on both replies, though the two hot sets differed by
847 experts (their logits then differ in the last bits, and no draw moved); and with the hot set
pinned and still, the same bytes, every written token's logits included (below, "Checks").

**Where a pass's time goes where a token never waits.** `KEYHOLE_TIMES=1` on the code reply drawn
as above, the run with the head and the run without it in one job, and the prose reply with the
head (`run` prints a written token's parts, and with the head every pass's by the positions it
checked). Milliseconds:

| | a step, code (without the head) | a pass of 4 positions, code (with it) | × | a pass of 1 position, prose (with it) | a pass of 4, prose | × |
|---|---|---|---|---|---|---|
| how many, tokens written by each | 250, 1 | 74, 3.05 | | 9, 1 | 47, 2.72 | |
| all of it | 26.1 | 96.1 | 3.7 | 33.1 | 71.5 | 2.2 |
| drafting (three steps of the head, 0.97 ms each on the GPU's clock) | | 5.1 | | 2.2 | 4.9 | |
| GPU: the layers up to their picks | 9.7 | 15.4 | 1.6 | 10.2 | 15.2 | 1.5 |
| GPU: shared and VRAM experts | 3.1 | 6.2 | 2.0 | 2.8 | 6.0 | 2.2 |
| GPU: the output | 1.2 | 1.5 | 1.2 | 1.2 | 1.5 | 1.2 |
| GPU: idle until the CPU's sums | 11.3 | 60.9 | 5.4 | 14.3 | 37.9 | 2.7 |
| CPU: the experts RAM holds | 7.4 | 31.8 | 4.3 | 11.2 | 27.3 | 2.4 |
| CPU: waiting for reads | 3.6 | 27.2 | 7.6 | 3.5 | 8.4 | 2.4 |
| CPU: encoding and submitting | 4.4 | 5.6 | 1.3 | 4.8 | 5.0 | 1.0 |
| the rows, the moves, the rest of the CPU's part, taking back | 2.5 | 11.2 | 4.4 | 2.7 | 10.5 | 3.9 |

(The code step is the run without the head, with its own hot set, 3,312 experts in VRAM against
2,463. The prose step is a pass of one position, a step through `write` whose first draft fell
below the floor, in the run with the head and so with its hot set; the code reply had only three
of those. The GPU's parts and the CPU's run side by side: the GPU idles while the CPU computes
RAM's experts and waits for reads.)

- **Shared between a pass's positions**: the GPU's part, 23 ms for four positions against 14 for
  one (its fixed weights read once), and the encoding.
- **Not shared**: the CPU's experts, whose time is by the expert (48.6 to 49.6 us each, the RAM's
  bandwidth over an expert's 2.76 MB) and whose number grows with the positions, since four
  positions pick few experts in common; the waits for reads; the rows and the moves, which are by
  the position. Of the code pass's 70 ms above a step, 24 are the CPU's experts and 24 the waits:
  6.8 ms of waiting a position in a pass against 3.6 in a step. On the prose reply the waits are
  2.1 ms a position against 3.5, and there the pass of four costs 2.2 of its own steps and wins
  (2.72 tokens). What makes the code reply's waits so much longer in a pass was not traced: a
  pass moves the experts of its three or four kept tokens into VRAM at once, and what leaves VRAM
  is read back into RAM as the next pass begins, where the mask already counts it as held
  (`mask_to_host`: RAM holds an expert "from the moment a read starts").
- The head's room is the smaller part: with its 847 experts fewer, VRAM served 64.7% of the code
  reply's written picks instead of 73.8% (the session: 50.0% instead of 59.7%), and RAM the rest;
  at the CPU's time by the expert that is about 8 ms of the code pass's 32 ms of the CPU's experts.

**What would have to change for a pass to cost near one step here.** Only the GPU's part of a
pass is shared; the CPU's experts and the waits for reads, 59 of the code pass's 96 ms, are paid
again for every position, because the CPU's time is by the expert and four positions pick nearly
four times the experts of one. To break even, the code pass would have to cost what its 3.05
tokens cost as steps, 80 ms, 16 less than it does; to cost near one step, 70 less. A pass can
come near one step only if its further positions find their picks in VRAM, or skip the CPU's
part.

- *Their picks in VRAM* needs room the head itself takes. Even with all of its 847 experts given
  back (−8 ms of the CPU's experts), its draft steps over a list of tokens (−2 ms) and the code
  pass's waits brought down to a step's for each position (−13 ms), a pass of four would cost
  about 73 ms for 3.05 tokens: 42 tok/s against 37.8, +10% on the code reply, and less in a
  session, whose passes write 2.8 tokens. That is the ceiling of a lighter head in this mode on
  this PC, and more than half of it rests on waits whose cause is not known; the lighter head
  alone (about 360 experts back, and the list) is worth some 5 ms of the 96.
- *Skipping the CPU's part*: a checking run's further positions computing only the experts VRAM
  holds and those its first position picked would bring the CPU's part of a pass near a step's,
  about 50 to 60 ms for the code pass, 50 to 60 tok/s against 38 (an estimate from the parts
  above; acceptance against such logits not measured). But the logits the drafts are checked
  against are then another computation, and the text is not the default mode's text: it is a mode
  of its own, to be judged as never waiting was, by its distance from exact on 250 tokens or more
  (`results/README.md`). That, not a lighter head, is the idea this measurement leaves.

**Checks** of the change to `run`, on main 1b7674e with it: `cargo test`, 105 passed; `verify ...
--vram-gb 9 --still`, 3,255 experts in VRAM, all 2,208 picks the same, `f6619eb5c28cdb77`; the
budget-of-8 file, all 2,352 picks, `0887f49479e0968f`; `back`, the same bits at 9 of 9 rows,
`2ccb92608d152a86` (none of them runs `generate`). And `run` on the prose prompt, 60 tokens, the
hot set pinned and still (`--vram-gb 6 --still`, 2,170 experts in VRAM, `--save`): without the
new flags, this build and a build of main of the same day without the change write the same
bytes (the prompt, the tokens and every written token's logits, 59,597,236 bytes); drawn with
seed 1, without the head and with it (29 passes, 31 of 41 drafts kept), the same bytes again.

```
$E run $MFLASH $WARMQ C/qwen-ref/prose-tokens.bin --tokens 60 --ctx 32768 --ram-gb 24 --vram-gb 6 --still [--temperature 1 --top-p 0.95 --top-k 20 --seed 1 [--head MTP]] --save RUN.bin
```

**What did not hold.** That the head's room in VRAM is most of what it costs in the default mode
(`results/qwen.md`, "The head in a session", and the prior-art note on Strata): measured, the room
is about 8 ms of a code pass's 96, and the pass's own per-position parts are the rest.

**Not tested.** A breakdown of a session's pass (the session's passes took 89 to 176 ms by
request, against the code reply's 96); the moves' share of the code pass's waits (`--moves 0`
beside the default); more than one run of each pair but the code reply's in the default mode
(each pair there is two texts); the head with fewer than three drafts at most under sampling;
thinking against calls at the server's sampling; anything past 5,800 positions; the lighter head
itself (priced above, not built; its output over a list of tokens was built since,
`KEYHOLE_HEAD_LIST`, on by default for Qwen4-35B-A3B's words only, and its experts in 2 bits were not).
