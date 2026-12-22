# How to read these records

Every file here is a measurement with the command that made it, a negative result with its
numbers, or the raw output of a tool. They were written as the work went, in the order it went,
on one PC (`rig.json`; a second PC's are `rx9070xt.md` and `rx9070xt-host.md`, a third's
`rtx4070.md`); later sections may correct earlier ones, and say so. A number of record names the
commit it was measured on.

**Where to start.** [now.md](now.md) holds the numbers of the day, each with the record it comes
from. The long records (`qwen4-35b.md`, `qwen.md`, `qwen-read.md`, `qwen-kernels.md`) open with
"What holds today", what still stands and what was overtaken, and then a table of their sections
by date with each one's standing: read those before any section. `vs-llamacpp.md` holds each
release's runs beside llama.cpp's.

## The names the commands use

Commands are run from the repository's root. A record written in a git worktree names the main
checkout `MAIN`; in a plain clone `MAIN` is the repository itself. A record that names other
variables (`P`, `H`, `U`, ...) defines them at its top or in the section that uses them, and its
own definition holds there.

```
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
C=$MAIN/results/cache                                          # prepared inputs and outputs: not in git (below)
E=engine/target/release/keyhole-engine.exe                     # after `cargo build --release --offline --manifest-path engine/Cargo.toml`
PY=$MAIN/.venv-rocm/Scripts/python                             # torch on the GPU, numpy (the lab)
PYCPU=$MAIN/.venv/Scripts/python                               # torch on the CPU, numpy (docs/setup.md, step 3)
LLAMA=$MAIN/tools/llama.cpp/b12675-vulkan                      # llama.cpp's prebuilt tools, the baseline and the reference
MFLASH=$MAIN/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf   # 102 GB in two shards; name either
MQ8=$MAIN/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf       # the same model's 8-bit file, 162.6 GB (results/qwen-q8.md)
HEAD=$MAIN/models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf                # its drafting head
WARMQ=$C/qwen-engine/warm-wiki-1200.bin                        # warm-up routing for Qwen3.8-Flash-Next
F=engine/fixtures                                              # tracked inputs: warm-ups, prompts, the tokenizer's and chat format's fixtures
L=$MAIN/tools/llama.cpp/b13358-vulkan                          # llama.cpp b13358, the newest build of vs-llamacpp.md (2026-12-16); b12977-vulkan for its older sections (b12675 does not know Qwen4-35B-A3B's pre-tokenizer)
MQ4=$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf   # Qwen4-35B-A3B (qwen4exp), 60 GB in two shards (results/qwen4-35b.md)
HEAD4=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf           # its drafting head
HEAD4Q=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf          # the head's 4-bit copy, made on this PC (results/models.md)
MQ4E=$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf   # its 4-bit-experts file, made on this PC (results/models.md)
C4=$C/qwen4-35b                                                              # its gate's files
MU4=$MAIN/models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf   # unsloth's files of it (docs/quants.md); also MU5 (UD-Q5_K_M), MUX (UD-IQ4_XS); the XL files are named in full
CQ=$C/quants                                                                 # their gate's files
VFLASH=$MAIN/models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf    # Flash-Next's vision part (docs/qwen4-vision.md; MMPROJ in older records)
```

The records of the models the engine no longer runs ([archive/](archive/README.md)), and the older
sections of some current records, name `M20`, `M120`, `M27`, `MORN`, `MORN35`, `VORN` and `VORN35`:
the files of gpt-oss-20b, gpt-oss-120b, Qwen3.8-27B, Ornith-1.5-122B and Ornith-1.5-35B-A3B and
their vision parts, which are not in [models.md](models.md) any more. The archive's page defines
them ([archive/README.md](archive/README.md#the-variables-of-that-time)).

Short forms in the records: `C/...` is `$C/...`; `W` is `MAIN`; `FN` is `MFLASH`; `WHO` in
`bash rig.sh WHO SECONDS COMMAND` is any name, a place in the queue of jobs (`rig.sh`: one job at
a time on the PC, at most 180 seconds; a launcher holds it for as long as it runs).

## What `results/cache/` held, and what a clone has of it

`results/cache/` is not shipped. These of its files have a tracked twin, the same bytes:

| in the cache | tracked as | what it is |
|---|---|---|
| `qwen-engine/warm-wiki-1200.bin` | `engine/fixtures/qwen-warm-wiki-1200.bin` | Qwen's warm-up: which experts 1,200 tokens of an article used (`chat.sh` falls back to it) |
| `qwen-engine/warm-wiki-300.bin` | `engine/fixtures/qwen-warm-wiki-300.bin` | the gate's warm-up |
| `qwen-engine/code.bin` | `engine/fixtures/qwen-code-prompt.bin` | the code prompt of the speed of record: 1,354 tokens |
| `qwen-ref/prose-tokens.bin`, `.json` | `engine/fixtures/qwen-ref-prose-tokens.bin`, `.json` | the gate's prompt: 46 tokens of prose |
| `qwen-ref/code-tokens.bin`, `.json` | `engine/fixtures/qwen-ref-code-tokens.bin`, `.json` | the second reference prompt: 55 tokens of code |
| `qwen4-35b/warm-wiki-1200.bin` | `engine/fixtures/qwen4-35b-warm-wiki-1200.bin` | Qwen4-35B-A3B's warm-up, 384,016 bytes (the words `qwen4-35b` and `qwen4-35b-exact` fall back to it) |

Four prompts are tracked alone: `engine/fixtures/qwen4-35b-copy-again.bin` and
`qwen4-35b-copy-edit.bin`, Qwen4-35B-A3B asked to write a tracked file again with a change and to
give an edit's old lines (`results/qwen.md`, "Drafts copied from the context", says what they hold),
and `qwen-copy-again.bin` and `qwen-copy-edit.bin`, the same two texts in Flash-Next's chat format
("Copied drafts never waiting" in the same section).

The routing in Qwen's warm-up files is in those files alone (gpt-oss's routing traces, tracked in
`results/archive/traces/`, belong to a model the engine no longer runs). What a clone still lacks,
and what makes it (each from the model files; a pass of the lab reads tens of GB and resumes
across rig jobs):

- **The gate's check file**, `$C/model-check-qwen.bin` (91 MB: the lab's values at every layer
  of the 46 tokens): `$PYCPU -I lab/qwen4.py run $MFLASH engine/fixtures/qwen-ref-prose-tokens.json
  STATE 170` until it says done, then `$PYCPU -I lab/qwen4.py model-check STATE $C/model-check-qwen.bin`.
  The budget-of-8 file `$C/qwen-engine/model-check-qa-k8.bin` the same way with `--top-k 8` on its
  prompt, 49 tokens of a question and its answer, which is not tracked (`results/qwen.md`, "The
  indexer").
- **One expert's check**, `$C/expert-check-qwen.bin`: `lab/qwen4.py expert-check`.
- **Real rows of the K-quant tensors**, `$CQ/q4km/fixture.bin` (2,685,852 bytes: real rows of
  UD-Q4_K_M's tensors, their weights and W x as the lab computes them; also `$CQ/iq4xs/fixture.bin`
  from UD-IQ4_XS): `$PYCPU -I lab/kquants.py fixture $MU4 $CQ/q4km/fixture.bin` (and `$MUX
  $CQ/iq4xs/fixture.bin`; `results/quants.md`, "The gate"). The tests read it through
  `KEYHOLE_KQ_FIXTURE`; without it, those tests say so and check nothing. (`results/kernels-kq.md`
  used rows of Ornith-1.5-122B's tensors, `$C/kq/fixture.bin`, which a clone cannot make now.)
- **The 8-bit file's gate**, `$C/q8-file/model-check-q8.bin`, and its expert's check
  `$C/q8-file/expert-check-q8.bin`: the same commands with `$MQ8` for `$MFLASH` (`results/qwen-q8.md`,
  "The gate"; the pass reads about twice the 4-bit pass's bytes).
- **The 8-bit file's always-used tensors**, `$C/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf`
  (378,108,576 bytes, SHA-256 `63337a727792a2d1bc2a5aa950f2aeb0be87a861461a548b92b1e5cfda42541b`):
  `$PYCPU -I lab/qfixed8.py $MQ8 $MFLASH FILE`, or without the 8-bit file `$PYCPU -I lab/qfixed8.py
  --fetch $MFLASH FILE` (its 100 tensors by range requests, `docs/setup.md`, step 6); and the gate
  of the 4-bit file with them,
  `$C/qwen-fixed8/model-check-fixed8.bin`: the 4-bit file's gate commands with `--fixed8 FILE` on
  `lab/qwen4.py run` (`results/qwen-mixed.md`, "The gate").
- **The gate with the LoRA adapter**, `$C/qwen-lora/model-check-lora.bin`: `$PYCPU -I lab/qlora.py ADAPTER
  $MFLASH $C/qwen-lora/merged.gguf` (the adapter merged by the lab: 96 tensors, SHA-256
  `40a207e46b28e131158600e6d067bac9f38ce44e88baed0e15bac48f135ce687`), then the 4-bit file's gate commands
  with `--fixed8 $C/qwen-lora/merged.gguf` on `lab/qwen4.py run`; ADAPTER is the file of
  `results/models.md` (`results/qwen-lora.md`, "The gate").
- **llama.cpp's logits for `against`**, `$C/qwen-ref/*-llama-*.gguf`: `llama-results` of
  llama.cpp's tools (`lab/qwen4.py`'s header).
- **Qwen4-35B-A3B's check, expert-check, warm-up and head files**, `$C4/`: `lab/qwen4.py` passes
  over the prose prompt, the prompt with the engine's exact reply, the indexer's question with
  `--top-k 8` and the warm-up's 1,200 tokens, then `model-check`, `expert-check`, `warm` and
  `lab/qwen4_mtp.py check`; the commands, sizes and SHA-256 are in `results/qwen4-35b.md`.
- **Pictures' rows**, `$C/qwen-vision/` (`embd/`: the lab's and llama.cpp's rows of the four test
  pictures of `$C/qwen-vision/images/`, which `lab/qwen4_vision.py images` draws): `lab/qwen4_vision.py`
  and `lab/qwen4_vision_llama.py`, as `docs/qwen4-vision.md` gives them.
- **What the archived models' records need** (Ornith-1.5's and gpt-oss's check, warm-up and routing
  files, their pictures' rows and chats): their commands are in [archive/](archive/README.md), and
  name lab scripts that moved to `lab/archive/` or are gone.
- **Everything a study wrote** (`$C/qwen-hot/`, `$C/session/`, the logs named in a record): its
  own commands, in the record. The server logs of real sessions are not shipped and cannot be
  made again; a record names them `session-N.log`.

## The gates: what must not move

A change is not ready until these still hold. Each is one rig job; the seconds are about what each
took on the reference PC (only `back`'s and the tests' are in a record).

```
cargo test --release --offline --manifest-path engine/Cargo.toml                                       # 10
$E verify $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still [--batch N]   # 45
$E verify $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/qwen-engine/model-check-qa-k8.bin --vram-gb 9 --top-k 8 --still [--batch 49]
$E back $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/qwen-ref/code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40   # 25
$E check $MFLASH $C/expert-check-qwen.bin                                                              # 5
$E verify $MQ8 $C/qwen-engine/warm-wiki-300.bin $C/q8-file/model-check-q8.bin --vram-gb 9 --still [--batch 46]   # 35: the 8-bit file
KEYHOLE_FIXED8=$C/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf $E verify $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/qwen-fixed8/model-check-fixed8.bin --vram-gb 9 --still [--batch 46]   # 45: qwen-fixed8's mix
KEYHOLE_LORA=ADAPTER $E verify $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/qwen-lora/model-check-lora.bin --vram-gb 9 --still [--batch 46]   # 45: the LoRA adapter merged
$E tokcheck $MFLASH engine/fixtures/qwen-texts.bin                                                     # 2
$E servecheck $MFLASH engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin             # 2
$E vision $VFLASH $C/qwen-vision/images/ocr.png OUT.bin --against $C/qwen-vision/embd/ocr-ours.npy      # 3: the encoder on a picture (also shapes, odd-300x200, page)
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose.bin --vram-gb 9 --still [--batch N]          # 15: Qwen4-35B-A3B
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-qa-k8.bin --vram-gb 9 --top-k 8 --still [--batch 49]   # 15
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose-written.bin --vram-gb 9 --still [--batch 94]   # 15
$E mtp $MQ4 $C4/warm-wiki-300.bin $HEAD4 $C4/mtp-check-prose.bin --vram-gb 9 --ram-gb 10                # 15: its head
$E check $MQ4 $C4/expert-check.bin                                                                     # 1
$E verify $MQ4E $C4/warm-wiki-300.bin $C4/iq4/model-check-prose.bin --vram-gb 9 --still [--batch 46]    # the 4-bit-experts file (results/qwen4-35b.md, "The experts in 4 bits")
KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4 $E back $MQ4 $C4/warm-wiki-300.bin engine/fixtures/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --top-k 8 --head $HEAD4   # the old keys in RAM: 9 of 9 rows, 9aef1ff30e0ac980 (kv-ram.md, "The gates")
$E verify $MU4 $C4/warm-wiki-300.bin $CQ/q4km/model-check-prose.bin --vram-gb 9 --still [--batch 46]  # 12: unsloth's files (also $MU5 with q5km, $MUX with iq4xs, the XL files with q4kxl, q5kxl, q6kxl)
KEYHOLE_KQ_FIXTURE=$CQ/q4km/fixture.bin cargo test --release --offline --manifest-path engine/Cargo.toml kquant   # 1: their packings on real rows (also iq4xs/)
$PYCPU -I lab/qwen4.py selfcheck                                                                       # no rig
```

The hashes below are those of the reference PC's driver until 2026-12-17 (AMD's 32.0.32029.2010), which the records name.
Under the next one, 32.0.32031.5009, Flash-Next's file and Qwen4-35B-A3B's 8-bit file print others, with the same picks and
KL; [CONTRIBUTING.md](../CONTRIBUTING.md), "The gates", has both.

| gate | holds | what it proves |
|---|---|---|
| `verify ... --vram-gb 9 --still` | all 2,208 picks the same as the lab's f32 reference, KL about 1e-9, the hash `f6619eb5c28cdb77`, one token at a time, in runs of 2 to 8 (`--batch 2` to `8`) and as a batch (`--batch 46`) | the whole model is the lab's model, experts in three tiers; a batch and a step add every product in the same order, to the bit |
| the same without `--still` | the picks and the KL; the hash follows the hot set (`17824bbef4fa73ec` a token at a time); `--batch 46 --trades 0`: `af0aea7703ac6ea4` | experts that move change where a product is computed, not what is picked |
| the budget-of-8 file, `--top-k 8 --still` (also `--batch 49`) | all 2,352 picks, `0887f49479e0968f` | the indexer's sparse attention past its budget, as the model has it |
| `back` | "the same bits at 9 of 9 rows", `2ccb92608d152a86` (at `--vram-gb 5`: `44fb1d4e934ae8fc`) | going back to a checkpoint of the recurrent state gives the bits of a read from zero |
| `check`, `tokcheck`, `servecheck` | one expert against the lab; every text cut into llama.cpp's tokens; every request rendered as llama.cpp renders it | the CPU's expert, the tokenizer and the chat format |
| Qwen4-35B-A3B's `verify ... model-check-prose.bin --vram-gb 9 --still` (also `--batch 2` to `8` and `46`) | all 1,840 picks the same as the lab's f32 reference, KL −1.2e-9, the hash `c01cb1a95f03ab1d`; the budget-of-8 file `ab9d8fa397960c8b`; the prompt with the engine's reply `46df262d3e0cafc5`; its head's `mtp` every draft the lab's, cache `eed15236e4922751` | Flash-Next's architecture at this model's sizes is the lab's model, with its n-gram table in its own file and Q8_0 experts and head (`results/qwen4-35b.md`, "The gate") |
| the 4-bit-experts file of Qwen4-35B-A3B, `verify $MQ4E ... $C4/iq4/model-check-prose.bin --vram-gb 9 --still` (also `--batch 46`, and with `KEYHOLE_SIMD=avx2`) | all 1,840 picks the same as the lab's f32 reference of that file, the same most likely token at 46 of 46, KL 1.3e-9, the hash `7b1ae35bde8da98a`; without `--still` the same picks and KL and `8186ed5c33755dce` (217 moves; with `KEYHOLE_LATE=0` `ff090eeae4de6577`, 87 moves) | the file made on this PC from the 8-bit one is exact as any file (`results/qwen4-35b.md`, "The experts in 4 bits"; `results/avx2.md`) |
| unsloth's files of Qwen4-35B-A3B, `verify $MU4 ... $CQ/q4km/model-check-prose.bin --vram-gb 9 --still` (also `--batch 46`; `$MU5` with `q5km`, `$MUX` with `iq4xs`) | all 1,840 picks the same as the lab's f32 reference of each file's weights, KL about 1e-9, the hashes `60a33d67c58763ac`, `bca5f6ec7b18dfa3` and `ccedd55e2892fec9` with 3,909, 3,909 and 5,281 experts in VRAM; UD-Q4_K_M with experts moving `1473da52e9df4fdb` (306 moves; `21dc5e3f7572de96` and 88 moves until 2026-12-06 and with `KEYHOLE_LATE=0`: the moves that arrive late, `results/qwen4-35b.md`); the XL files UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d` (3,909, 3,487 and 3,487); each the same with `KEYHOLE_SIMD=avx2`, the CPU's K-quant kernels on AVX2 | the experts by layer in Q4_K, Q5_K, Q6_K and IQ4_XS, attn_qkv_gate, the mixers' up products and the output in K-quants, the embedding in Q5_K, ple_key and ple_value in BF16, the n-gram table in IQ4_NL and Q5_1 (`results/quants.md`, "The gate") |
| `vision` against the lab's rows (`--against`, its first file is the gate) | under 1e-4 relative: Flash-Next's file 7.8e-6 to 2.8e-5, on the four pictures | the encoder computes what the lab's f32 reference computes, in the file's formats and width (`docs/qwen4-vision.md`) |
| the tests named `kquant`, with `KEYHOLE_KQ_FIXTURE` | 13 passed; with the two fixtures "real_blocks_of_the_file: 10 matrices, 384 rows" and "336 rows, the same bits as the reference and the lab's weights" on the CPU, and the GPU's "within 1e-5 of the CPU and of the lab" (`results/quants.md`, "The gate" and "The AVX2 path") | the K-quant kernels: each weight ggml's, the CPU's fast kernel its reference's bits; on the GPU a run's and a batch's every shape and block a step's bits, a long batch by expert a run's, the VRAM experts' every shape the same bits (`results/kernels-kq.md`) |
| the 8-bit file's `verify $MQ8 ... --vram-gb 9 --still` (also `--batch 46`) | all 2,208 picks the same as the lab's f32 reference on that file, KL 1.0e-9, the hash `c275fb8359f772a7` with 1,723 experts in VRAM, a token at a time and as a batch | the 8-bit file runs as the lab's model too, its experts in Q8_0 on the GPU and the CPU (`results/qwen-q8.md`) |
| `KEYHOLE_FIXED8=$C/qwen-fixed8/... verify $MFLASH ... model-check-fixed8.bin --vram-gb 9 --still` (also `--batch 46`) | all 2,208 picks the same as the lab's f32 reference of the 4-bit file with the 8-bit file's always-used tensors (`lab/qwen4.py --fixed8`), KL about 1e-9 (-3.3e-9 a token at a time), the hash `ea412485abac5386` with 3,255 experts in VRAM; written with the drafting head (`--head MTP --steps 46 --batch 1024 --ctx 2048 --vram-gb 7`) `988cdcb6b7e7df73`, where unset it is `f1cf5e16b255d9c3` | `qwen-fixed8`'s mix: 100 tensors in Q8_0 from a file of their own, the experts as the 4-bit file has them |
| `KEYHOLE_LORA=ADAPTER verify $MFLASH ... model-check-lora.bin --vram-gb 9 --still` (also `--batch 46`) | all 2,208 picks the same as the lab's f32 reference with the lab's merge of the adapter (`lab/qlora.py`), KL 3.7e-9, the hash `e9f28ab299af01f7` with 3,255 experts in VRAM, which `KEYHOLE_FIXED8=$C/qwen-lora/merged.gguf` gives too; on the 8-bit file the adapter and the lab's bytes both give `64126888008857da` | a LoRA adapter merged at the load as llama.cpp applies it, each tensor requantized as ggml rounds: the engine's merged tensors give the bits of the lab's (`results/qwen-lora.md`) |
| `python -I lab/shed.py $E $MFLASH $C/qwen-engine/warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0` (for a change to the server's shed) | "all checks passed"; sheds 4,352 tokens to 2,570 and 5,280 to 3,426, the first with 2,154 read from token 416 (where the system text and the tools end), the second with 2,177 from token 1,249 | `serve --shed`: what leaves a prompt, that the prompt's start stays, and that a shed is read again from its edge, the first from the start's end (`results/client.md`, "Stale parts of a history leave the prompt") |
| `KEYHOLE_TRACE=FILE python -I lab/start.py short $E $MFLASH $WARMQ --ctx 4096 --ram-gb 24 --vram-gb 6 --still --batch 256` (for a change to the server's checkpoints) | "all checks passed"; the second conversation's first request keeps 1,507 tokens and reads 19; from there on 816 of 816 lines of the trace the same bits as after a read from zero | a new conversation is read from where the system text and the tools end, and what it reads from there is what a read from zero computes (`results/client.md`, "The start of every conversation is read once") |
| `KEYHOLE_TRACE=FILE python -I lab/gone.py $E $MQ4E $C4/warm-wiki-300.bin --ctx 32768 --vram-gb 9 --still` (for a change to how the server reads a prompt) | "all checks passed"; a read whose client goes 3 s in ends after 4,096 tokens, another conversation sent at once is answered in 1.69 s, and the same prompt again keeps the 4,347 tokens read and gives the reply of a whole read | a client that goes ends the read, the context keeps what was read, and a read in two parts computes what a read in one does (`results/client.md`, "A client that goes ends the prompt's read") |
| `python -I lab/bounds.py $E $MUX $F/qwen4-35b-warm-wiki-1200.bin $MAIN/models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf` (for a change to what the server holds of a request, or to how it renders calls and pictures sent back oddly; also with `--ctx 131072`) | no check of its own: for a build and the one before it; at 8,192 a call with arguments of `""` or cut off 200, a count of 10 MB of digits 400 holding +26 MB, 16 million zeros 400 holding +110 MB, six connections announcing 500 MB +4 MB, one picture four times "pictures new to the server: 1"; at 131,072 the count 200 with 10,485,782 tokens holding +200 MB | what a request makes the engine hold stays within its bounds, and a conversation that was refused for good is rendered (`results/client.md`, "Requests the server should not hold whole") |
| `KEYHOLE_MMA_FROM=16 verify $MQ4E $C4/warm-wiki-300.bin $C4/iq4/model-check-prose.bin --vram-gb 9 --still --batch 46 --long 1` (for a change to `engine/src/mma.rs`, `mma/floats.rs` or `kquant_many.rs`; also `$MUX` with `$CQ/iq4xs`, `$MU4` with `$CQ/q4km`, `$MQ4` with `$C4/model-check-prose.bin`, Flash-Next's gate) | all 1,840 picks the same as the lab's, KL as at the default, the hashes `d4c1b3aaeb358355`, `8f8134b1e8640777`, `313cab5529024f77`, `3b5addfe27f26683` on an RDNA3 card, and with `KEYHOLE_MMA_FLOATS=0` those with every product on the units, `1d9f9214cf99d95d`, `4bfc8bdcc1a1ae7e`, `70767f1bb25a9f1b`, `49b733641abe33a2`; Flash-Next all 2,208 picks, `de6f68694a8b33ab` (on the units) | every dense product and expert by expert that a long piece has a kernel of its own for, on the card's matrix units or in f32 off them, computes what the lab does (`results/qwen-read.md`, "A long piece's products on the card's matrix units"); without the units (`KEYHOLE_MMA=0`, or a device without the extension) the hashes of `--long 1` alone (`37ceb692196c63f4` on `$MQ4E`) |

**A gate's hash holds for its hot set.** `--vram-gb 9` pins 3,255 experts in VRAM, and the load
line says so ("3255 experts in VRAM"). The gates run the engine by itself, which leaves 0.5 GB of
VRAM free; `KEYHOLE_SPARE_GB`, which the launch scripts set to 0.6, stays unset for them
(`results/qwen-vram.md`, "The spare"). If the GPU's memory is short at the load (another program
on the GPU, or an engine that ended a second before), fewer fit: the engine then prints "the hot
set is NOT pinned", the hash is another, and a pick at a near tie can be another (`results/qwen.md`,
"A hot set of another size moves a pick": 1 of 2,352 with 36 experts fewer). Read both lines
before a hash, and run a gate again by itself before taking a difference for a fault.

A mode that changes the output (never waiting, lighter weights) is judged by its distance from
exact on the same text (`run --save`, then `run --follow`), on 250 tokens or more: short prompts
flatter every lossy variant. llama.cpp is not the gate: it rounds activations to 8 bits, which puts
it 4e-4 to 3e-2 in KL from the exact model on three short prompts (its own two backends are 5.4e-4
apart on one; two exact implementations are 7e-12 apart).

## How far a timing can be trusted

- The GPU's part of a token repeats to 0.2 ms. The drive's and the CPU's parts move by one to two
  milliseconds between runs of the same thing while other work runs on the PC, so a difference
  under about 0.5 tok/s is not one: read the parts that do not vary (`KEYHOLE_TIMES=1`, the shares
  of picks by tier, the experts read a token), or run the pair in alternation in one job.
- Another program drawing on the GPU (a browser was enough) puts every GPU column about 20% high.
  Compare two builds back to back in one rig job, in both orders, never against a number from
  another hour.
- The drive's speed moves from day to day (on gpt-oss-120b's file, archived, 5.5 GB/s one day, 3.6 the next:
  `results/archive/engine.md` section 13), and a model's file reads slower as it ages on the drive (`qwen-read.md`,
  "The file written anew"). Each load prints the rate it got; `rigprobe --only model --model FILE` says which drive a
  number was taken on.
- A simulated number (`lab/sim.py`, `results/archive/sim.md`) is what is worth building, never a result.
- "No control was run": the early records' control (a small model that fits in VRAM) was stopped on
  2026-11-26; a record says so where a result would have needed it.

## The drawn runs' budget: a fault until 2026-12-06

`engine run` knows `--top-k K` in two meanings. To the checks it is the indexer's budget: the
sparse attention keeps K positions in place of the file's 2,048 (the budget-of-8 gate gives
`--top-k 8` on purpose). Since `run` draws its tokens as the server does, it is also the
sampler's top-k. Until 2026-12-06 `run` took it both ways at once: a run drawn with
`--temperature 1 --top-p 0.95 --top-k 20 --seed 1` kept 20 positions of its attention's budget,
so it computed a cheaper model than the file's, and another text. Measured on Qwen4-35B-A3B's
4-bit-experts file after the 10,000-token prompt (the command of `qwen4-35b.md`, "The experts
in 4 bits", with `--ctx 65536 --ram-gb 16`, the head's 4-bit copy and
`KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`; two runs each, one text a pair):

| the attention's budget | the prompt read | the layers up to their picks, a pass of one position | written | passes; tokens a pass |
|---|---|---|---|---|
| 20 positions (the fault) | 936.4 and 937.5 tok/s | 5.65 ms | 120.25 and 118.23 tok/s | 392; 1.53 |
| the file's 2,048 | 797.6 and 799.5 tok/s | 6.13 and 6.14 ms | 131.52 and 135.37 tok/s | 261; 2.30 |

With the fault the prompt read 17% faster than the model allows, and the reply was a text the head
drafted less of. `run` now opens the model with the file's budget whatever its `--top-k`
(`open_budget` in `engine/src/qwen4/commands.rs`).

- **What it touched:** the runs drawn with `engine run`, in `qwen4-35b.md` ("The experts in 4
  bits", the paragraph "Drawn as the server draws"), `qwen.md` ("Drafts copied from the context",
  the two drawn rows), `qwen-kernels.md` (the drawn paragraphs of "Built: a pass's work behind its
  output" and of "Main against the branch" after it) and `docs/qwen4-mtp.md` section 14 (the two
  replies drawn with `run`). Each says so where it stands. Each compared two runs under the same
  fault, so what it concluded about a change stands; the tok/s and the counts of kept drafts are
  not the model's.
- **What it did not touch:** every run that writes the most likely token (it gives no `--top-k`);
  the gates; the server, `chat` and the app, which never took the sampler's top-k for a budget
  (`open_qwen` in `engine/src/cli/chat.rs`), so no session and no served measurement.

## Names in the records

- **Commit hashes** ("main 77d4b7f") name the development history, which is not published: a
  hash dates a number, and the code it names is what this tree holds or an ancestor of it.
- **Real sessions**: counts and timings of real sessions of Claude Code on the engine, from the
  server's own lines (counts and seconds, never text). `results/client.md` names eight of them
  S1 to S8; `real1` and `real2` are two of them rebuilt as recordings of token ids, kinds and
  picks for the lab (`results/qwen-hot.md`).
- **Studies**: a record's sections that open with a date and a question are studies of that day;
  "not repeated" marks a number measured once.

## The records

| file | what it holds |
|---|---|
| `now.md` | where things stand: the numbers of the day for both models, each with its record, and the launchers' defaults; read it first |
| `vs-llamacpp.md` | Keyhole and llama.cpp in one sitting on the same files and prompt (Qwen4-35B-A3B's UD-IQ4_XS, Qwen3.8-Flash-Next's IQ4_NL), llama.cpp at the best of its placements tried; then releases' runs (0.1.3, 0.1.4, 0.1.5, 0.1.8, 0.1.11, 0.1.12, 0.1.15, 0.1.19, 0.1.22, 0.1.24) |
| `rig.json` | this PC measured: RAM, drives, GPU, the per-token budget (`rigprobe`) |
| `models.md` | the model files the engine runs, with their revisions, sizes and SHA-256, and the files made on this PC from them |
| `made-files.md` | `engine make`: the files made on this PC, byte for byte as llama-quantize makes them, its gate and its time |
| `qwen4-35b.md` | Qwen4-35B-A3B on the engine: its gate against the lab, its head, its 4-bit-experts and uncensored files, and every round on its speed; opens with "What holds today" |
| `quants.md` | unsloth's GGUF files of Qwen4-35B-A3B (UD-IQ4_XS, UD-Q4_K_M and _XL, UD-Q5_K_M and _XL, UD-Q6_K_XL): their decoders against the lab's and the 8-bit file's weights, their gate, how far each is from the 8-bit file, their speeds against the IQ4_NL-experts file like for like, the CPU's and the by-expert kernels on them |
| `kv-ram.md` | a long context's old keys and values in RAM (`KEYHOLE_KVRAM`): how the indexer's choices repeat, the design, its gates and its speed, and the sessions with it |
| `custom-models.md` | other people's files of the same models (fine-tunes): the bits without `--ple` and with it, what `inspect` says of a fine-tune's files and of the published n-gram tables, the Fable-5 distill's Q4_K_M with the stock head and without, on the RX 9070 XT |
| `swift.md` | Swift-Qwen4-35B-A3B (ukisai's fine-tune, in the catalog) against unsloth's files: its seven files' headers beside unsloth's of the same packing, what `inspect` says of the IQ4_XS files, "Measure this PC"'s runs in turn on them, and the stock drafting head on each model's own reply |
| `park.md` | a served conversation's context parked in RAM while another is served, and taken back (`KEYHOLE_PARK`): what it copies, its bits, where it refuses, the RAM it takes, a Claude Code-style session on the RX 9070 XT |
| `avx2.md` | the CPU's kernels with AVX2 where a processor has no AVX-512: why they give the AVX-512 kernels' bits, the gates both ways, their speed on the reference PC, and a decode tried and dropped |
| `rx9070xt.md` | a second PC (RX 9070 XT, Ryzen 9 5900X without AVX-512): its matrix units, five GPU tests that failed on its driver and the change that makes them pass, its RAM and PCIe |
| `linux.md` | Linux on the RX 9070 XT: the gates (every pick the lab's; a step's hash and a batch's differ there), pictures through the API and the app, the app's tests |
| `rx9070xt-host.md` | the same PC: where a written token's CPU time went, the changes that moved commands off the critical path, and the same changes on the reference PC |
| `linux-gpu-reset.md` | the same PC under Linux: the GPU reset when the card fills during a pass (amdgpu's eviction against a submission that waits for the CPU), the budget, room and commands made ahead that make it rarer, the gates both ways, and a day it could not be reproduced |
| `rtx4070.md` | a third PC, the first NVIDIA card (RTX 4070 of 12 GB, Ryzen 7 9800X3D): UD-IQ4_XS's writing and reads on release 0.1.12 beside the reference PC's, where a written token's time goes on it, the unit tests, and `kbench rewrites`, whose delta rule's rewrites give other bits there |
| `qwen.md` | Qwen3.8-Flash-Next: the numbers, stage by stage; opens with "What holds today" |
| `qwen-quality.md` | the yardstick for Qwen3.8-Flash-Next against its control |
| `qwen-code-by-mode.md` | code and exact copying by mode and temperature (`lab/qquality.py`, whose prompts are tracked files as they were in one commit) |
| `qwen-lossy.md` | what fewer bits cost this model's output |
| `qwen-q8.md` | the same model from its 8-bit file: what differs, its gate, exact mode's speed, and how far the 4-bit file is from it |
| `qwen-lora.md` | one LoRA adapter merged into the model at the load (`KEYHOLE_LORA`): what is merged and refused, its gate, its distance beside the adapter's card, its cost |
| `qwen-mixed.md` | the 4-bit and the 8-bit file mixed: where the 4-bit file's distance from the 8-bit file is (the always-used tensors), `KEYHOLE_FIXED8` and `qwen-fixed8`, and what experts in 8 bits would give and cost |
| `qwen-keep.md` | which experts RAM should keep |
| `qwen-hot.md` | which experts VRAM should hold in a session, and with what warm-up |
| `qwen-kernels.md` | the GPU's and the CPU's part of a written token, kernel by kernel, at both models' shapes; opens with "What holds today" |
| `kernels-kq.md` | the kernels for ggml's Q4_K and Q6_K (written for the Ornith-1.5 files, whose records are archived; unsloth's files of Qwen4-35B-A3B use them now): their skeleton, their order of sums, their tests, their speed against the memory's floor, and the interface a forward pass calls |
| `qwen-read.md` | where a prompt's time goes on both models, and what was built for it; opens with "What holds today" |
| `qwen-served.md` | a served token against the benchmark's; the drive's waits |
| `qwen-vram.md` | another program's GPU memory beside the engine, the spare the launchers leave for it, and how an engine ends without a GPU reset |
| `qwen-ahead.md` | reading experts ahead in exact mode by the router's runners-up, and its scores in what RAM keeps |
| `foresight.md` | a learned guess of a written token's misses (the picks VRAM does not hold) from h′, a token or a layer ahead, on traces of `engine run --foresight`: no gain |
| `qwen-check.md` | a release check of main 57da17f (Flash-Next) |
| `client.md` | Claude Code as the client: what it sends, what the server does, the real sessions |
| `tune.md` | `keyhole-engine tune` on the RX 7900 GRE: its search and its verdict on UD-IQ4_XS (the defaults best here), the verdict's noise with the defaults against themselves and against the kernels as built, the load with a tune file, the gates |

## Archive

The records and data of models the engine no longer runs (gpt-oss-20b, gpt-oss-120b, Ornith-1.5-35B-A3B,
Ornith-1.5-122B, and the first studies on OLMoE-1B-7B) are in [archive/](archive/README.md). Their
commands name code and files of their time, which may no longer exist.

| file | what it holds |
|---|---|
| `archive/README.md` | what each archived file holds, and the variables of that time (`M20`, `M120`, `M27`, `MORN`, ...) |
| `archive/now-qwen4-35b-to-0.1.7.md` | now.md's Qwen4-35B-A3B section as it stood on 2026-12-10, round by round from 2026-12-05 |
| `archive/targets.md` | what gpt-oss reads per token, against the rig's budget |
| `archive/frontier.csv` | the OLMoE lab: bytes per token against output drift, per trick |
| `archive/reference.md` | whether the lab's gpt-oss is right |
| `archive/baselines.md`, `archive/baselines/` | llama.cpp on this PC, and its raw output |
| `archive/tiers.md`, `archive/tiers-120b-chat.txt`, `archive/tiers-engine.txt` | where gpt-oss's experts are when a token needs them; the tier simulation |
| `archive/prebuild.md`, `archive/missing-120b.txt` | five checks that fixed the engine's design |
| `archive/engine.md` | the engine on gpt-oss, section by section: exactness, speed, the modes, the server |
| `archive/quality.md` | the task yardstick on gpt-oss |
| `archive/sim.md` | the simulator of the tier rules, and how close it comes |
| `archive/shrink.md` | smaller experts: what is free and what fewer bits cost |
| `archive/ornith.md` | Ornith-1.5 (the 35B-A3B and the 122B): the lab's reference of its architecture against llama.cpp, the check and warm-up files it made for an engine, its routing beside Qwen3.8-Flash-Next's, the engine's forward pass of the 35B-A3B (its gates, where its experts are, its speed and where a token's time goes), its long context (the proof at 4,352 positions, what a full context costs), its server, chat window and launcher word, the engine's forward pass of the 122B (its gate, its tiers, exact and never waiting, where the memory should go), the engine's text side for both files (the vocabulary, the two chat templates, the reader, the sampling), and their pictures |
| `archive/ornith-draft.md` | Ornith-1.5-35B-A3B's drafting block: the lab's reference of it against llama.cpp's drafts, how often its drafts are the model's next token (greedy and drawn), what a pass of several positions costs in the engine, and the tok/s it would give |
| `archive/traces/` | routing traces of gpt-oss (numpy), and the chats they were recorded on (tokens) |
