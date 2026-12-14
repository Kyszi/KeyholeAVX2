# Other people's model files: --ple, repacking, --mtp

What was run for [docs/custom-models.md](../docs/custom-models.md) on 2026-12-13, on the RX 9070 XT PC (Ryzen 9 5900X,
32 GB; [rx9070xt.md](rx9070xt.md)), branch `feat/custom-models-ple-mtp`, first on its base 4dce70b and again after
it was rebased on 0eed395. `E0` is the base's engine, `E1` the branch's, `M` `models/Qwen4-35B-A3B-UD-GGUF`, `F`
`engine/fixtures`.

## What holds today

- Without the new flags the branch loads unsloth's UD-IQ4_XS as the base does, to the bit, and with `--ple` naming the
  file the table is in anyway, to the bit too.
- `engine inspect` read the headers of the Fable-5 distill's Q8_0, Q6_K, Q4_K_M and IQ4_XS files and of both published tables
  (fetched as their first 16 MiB, the rest of each file left empty), and said what the load does with them.
- The Fable-5 Q4_K_M file, loaded whole with UD-IQ4_XS's second file as its table, writes the same 512 tokens with the
  stock head drafting and without it: 73.17 against 56.04 tok/s on the rebased branch, 50.54 against 28.16 on its base
  before (below; one pair each, with other programs' VRAM and RAM not the same).
- On `rig.json`'s PC the catalog's files keep their gates' hashes and load with nothing repacked, UD-Q5_K_M follows a run
  kept before the branch at KL 0.00e0, and OpenUncensored's 8-bit file, which had never started, runs with 151 tensors
  repacked ("On the reference PC").
- Not measured: the Q8_0 file loaded and run, any Fable output against llama.cpp's, and the Q4_K_M pair repeated in one
  job. The commands are in "Not yet run".

## The bits, without --ple and with it

```
COMMON="$F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ctx 32768 --still --batch 256 --vram-gb 9 --tokens 64"
$E0 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --save KEPT.bin
$E1 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --follow KEPT.bin
$E1 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --ple $M/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --follow KEPT.bin
$E0 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --follow KEPT.bin
```

One rig job each, in that order, on base 4dce70b and on base 0eed395 (the branch rebased):

| Run | Against the kept run (63 tokens after the first), 4dce70b | the same, 0eed395 | `written:` |
|---|---|---|---|
| E1, no flag | 63 the same (100.0%), KL 0.00e0 | 63 the same (100.0%), KL 0.00e0 | the same 64 tokens |
| E1, `--ple` the second file | 63 the same (100.0%), KL 0.00e0 | 63 the same (100.0%), KL 4.41e-13 | the same |
| E0 again (the floor) | 63 the same (100.0%), KL 0.00e0 | 63 the same (100.0%), KL 4.41e-13 | the same |

On 0eed395 the base's own second run is 4.41e-13 from its first, and the `--ple` run sits on that floor exactly. The
`--ple` run's load said `the n-gram (engram, PLE) table from .../Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf (IQ4_NL,
11.52 GB), given with --ple`; no run repacked a tensor. `cargo test --release` on the branch, on this PC: 244 passed,
0 failed, 1 ignored on 4dce70b; 247 passed, 0 failed, 1 ignored on 0eed395 (with its test of a LoRA on K-quant
tensors); every other target 0 failed.

## What inspect says of the files

`engine inspect FILE [--ple TABLE] [--mtp default]`, on the files' headers:

| File | Table | Repacked in Q8_0 | Head by `--mtp default` |
|---|---|---|---|
| UD-IQ4_XS, first file | its second file | none | `mtp-Qwen4-35B-A3B-Q4_0.gguf` beside, Q4_0 |
| Flash-Next IQ4_NL | its second file | none | `mtp-Qwen3.8-Flash-Next-Q4_0.gguf`, Q4_0 |
| Fable-5 Q8_0, no `--ple` | missing: refused, status 1 | 220 F16 | |
| Fable-5 Q8_0, `--ple` engram IQ4_NL | the `.gguf_file`, IQ4_NL | 220 F16 | its own head layer, Q8_0 |
| Fable-5 Q4_K_M, `--ple` PLE-Q8_0 | Q8_0 | 344 Q4_K and Q6_K | none: its own head layer is Q4_K |
| Fable-5 IQ4_XS, `--ple` engram | IQ4_NL | 344 IQ4_XS and Q5_K | none in its folder |
| Fable-5 Q6_K, `--ple` engram | IQ4_NL | 220 F16 | none in its folder |

"None in its folder": these files were inspected in a folder of their own, with no `mtp-*.gguf` beside it; in the app's
`models` folder `--mtp default` finds `Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf` beside it, as for UD-IQ4_XS. The
220 are the attention's q, k, v and output (10 layers each), `attn_qkv_gate` and `ssm_out` (30 each) and the shared
expert's three (40 each), as the model card counts the tensors its LoRA touched. The 344 of Q4_K_M: the same layers'
tensors in Q4_K and Q6_K, `ssm_beta_alpha` (30), `hc_attn_down_inject` (40), `hc_ffn_up` with `output_hc_up` (41),
`hc_ffn_down_inject` (40, in two packings), `output_hc_down`, `ple_key` and `ple_value`. Refused as they should be:
Qwen4-35B-A3B's head for Flash-Next (its shapes), Qwen4-35B-A3B's vision file for Flash-Next (rows of 2,048 for 2,560),
a `--ple` file without the table, `--head` on a Q4_K head.

## Fable-5 Q4_K_M loaded, with the head and without

The file is `Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF-Q4_K_M.gguf` from
`banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF`, 21,997,876,448 bytes, SHA-256
`a4190e24de5923275d6521e2587f9408b363cafb4348f3d8f4f2ab4f203cf00d` (the hash Hugging Face lists for it), kept in
`models/Qwen4-35B-A3B-Fable-GGUF`. `T` is `$M/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, the table alone (IQ4_NL),
since the Fable file has none; `Q4KM` the Fable file. Same PC; `E1` the branch, once on 4dce70b and once rebased on
0eed395.

```
$E1 inspect Q4KM --ple T --mtp default
KEYHOLE_HEAD_LIST=65536 KEYHOLE_SURE=0.5 KEYHOLE_DEEP=0.9 KEYHOLE_FEW=1 KEYHOLE_HALVES=0 \
$E1 run Q4KM $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ple T --ctx 32768 --ram-gb 16 --tokens 512 --mtp default --draft 8
$E1 run Q4KM $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ple T --ctx 32768 --ram-gb 16 --tokens 512 --no-mtp
```

`inspect` said: `the engine runs it (qwen4exp, 33.51 GB)`, the table from `--ple` (IQ4_NL), the head
`Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf` (Q4_0) by `--mtp default`, and the 344 tensors of the table above
repacked in Q8_0 as they load (the same on both bases). Each pair one rig job, the head's run first:

| | head, 0eed395 | no head, 0eed395 | head, 4dce70b | no head, 4dce70b |
|---|---|---|---|---|
| loaded in | 29.7 s | 24.5 s | 58.9 s | 35.8 s |
| experts in VRAM after the load | 4,757 | 5,210 | 4,000 | 4,460 |
| VRAM used of the budget | 13.19 of 13.72 GB | 13.21 of 13.72 GB | 11.75 of 12.63 GB | 11.78 of 12.61 GB |
| prompt, 1,354 tokens | 342.42 tok/s | 563.94 tok/s | 287.40 tok/s | 272.41 tok/s |
| **written, 512 tokens** | **73.17 tok/s** | **56.04 tok/s** | **50.54 tok/s** | **28.16 tok/s** |
| ms a token: GPU and hand-offs, SSD, CPU experts | 9.0, 0.6, 3.9 | 13.0, 1.1, 3.5 | 12.5, 0.7, 6.2 | 26.8, 1.4, 7.0 |
| first 50 tokens written in | 1,201 ms (53) | 813 ms | 908 ms (53) | 2,416 ms |
| expert reads written: VRAM, RAM, SSD | 89.7%, 10.1%, 0.2% | 91.8%, 8.0%, 0.2% | 86.6%, 13.3%, 0.2% | 89.2%, 10.6%, 0.2% |
| the head: passes, tokens a pass, drafts kept of made | 190, 2.69, 322 of 384 | | 190, 2.69, 322 of 381 | |
| copied from the context: kept of made | 101 of 108 | | 100 of 105 | |
| peak VRAM, the engine / the whole card | 13.01 / 16.45 GB | 12.72 / 16.19 GB | 11.66 / 15.87 GB | 11.63 / 15.82 GB |

All four runs wrote the same 512 tokens: the head drafts and the model decides, on either base. With the head 1.31 times
as fast on 0eed395 and 1.79 times on 4dce70b; with the head loaded 453 and 460 fewer experts fit in VRAM. The two pairs
are not a measure of the rebase: between them the PC was restarted, and the 4dce70b pair ran beside other programs that
held about 4.4 GB of VRAM (a browser 1.1 GB, the desktop 0.8 GB), so its budget was 1.1 GB smaller; the no-head run moved
most (28.16 to 56.04 tok/s). One pair each, so neither ratio has a spread. The drive read the file at 3.35 to 3.39 GB/s.
Every run exited with status 0 and printed no error.

The PC went down twice around these runs on 0eed395, neither inside the engine's own output: once frozen during a first
try at the head's run (reset by hand; no dump), and once with a bugcheck 0x50 (`nt!CmpCallCallBacksEx`, in a Radeon
Software call) 10 s after the pair above had ended. This PC's AMD driver (32.0.32029.2010) has bugchecked and timed out
in `amdkmdag.sys` before, under other runs of the engine. Not found: what in the load sets it off; a 22 GB file with
VRAM, 16 GB of locked RAM and the GPU's shared memory near full is the heaviest load run here.

What it wrote: after the prompt's Rust it ends the file with `<|endoftext|>` and then writes a Spring Boot
`DemoApplication.java` again and again under "Step 3", "Step 4"; the same in both runs, so it is the model's and not
the head's. Not checked: the same prompt in llama.cpp, whether a chat-templated prompt writes better, and the pair run
again or alternated in one job.

## On the reference PC (2026-12-14)

`rig.json`'s PC (RX 7900 GRE, Ryzen 7 7800X3D). `E0` is the engine of main before the branch (`9f29051`), `E1` that of
main with the branch merged (`c4542cc`) and the two changes named at the end; variables as in [README.md](README.md),
`MU5` unsloth's UD-Q5_K_M; one rig job at a time.

**The catalog's files load as before.**

```
cargo test --release --offline --manifest-path engine/Cargo.toml     # 247 passed, 0 failed, 1 ignored; the binary's 2 passed
$E1 verify FILE WARM CHECK --vram-gb 9 --still                       # the gates of CONTRIBUTING.md, a file each
$E1 inspect FILE                                                     # each of the twelve model files here
```

Every gate printed its hash of record: the 8-bit file `c01cb1a95f03ab1d`, the 4-bit-experts file `7b1ae35bde8da98a`,
UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3` (also with `--batch 46`), UD-IQ4_XS `ccedd55e2892fec9`, the
XL files `381635b3faf68f69`, `5cf04e8ebdc5db2d` and `0327825f23a1ce3d`, Flash-Next `f6619eb5c28cdb77`, and `back` with
Flash-Next's head `44fb1d4e934ae8fc`; `tokcheck` 329 of 329, `servecheck` 27 of 27. No load said that it repacked a
tensor. `inspect` says of eleven of the twelve files that the engine runs them with nothing repacked (both models'
8-bit and 4-bit files, unsloth's six, the uncensored copy with 4-bit experts); the twelfth is below.

**A run kept before the branch, followed after it.**

```
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share"
COMMON="$F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ctx 32768 --still --batch 256 --vram-gb 9 --tokens 128"
env $ENV $E0 run $MU5 $COMMON --head $HEAD4Q --save KEPT.bin
env $ENV $E1 run $MU5 $COMMON --head $HEAD4Q --follow KEPT.bin
env $ENV $E1 run $MU5 $COMMON --mtp default --follow KEPT.bin
env $ENV $E1 run $MU5 $COMMON --head $HEAD4Q --ple SECOND --follow KEPT.bin     # SECOND: the file's own -00002-of-00002.gguf
env $ENV $E0 run $MU5 $COMMON --head $HEAD4Q --follow KEPT.bin
```

Each of the four that follow said "same most likely token at 127 (100.0%), KL 0.00e0 on average". `--mtp default` took
the 4-bit head of the folder beside the model's (`MTP: default, models\Qwen4-35B-A3B-GGUF\mtp-Qwen4-35B-A3B-Q4_0.gguf
(Q4_0)`), and `--ple` said the table came from the second file (Q5_1, 15.36 GB). They wrote at 93.33 (the job's first
run), 94.53, 100.80, 100.74 and 100.57 tok/s. These five ran before the second change below; the gates of the 8-bit,
4-bit-experts, UD-Q4_K_M, UD-Q5_K_M, UD-IQ4_XS and Flash-Next files and `back` were run again after it, with the same
hashes.

**OpenUncensored's 8-bit file.** `Qwen4-35B-A3B-Uncensored-Q8_0.gguf` (the catalog's, 59,402,710,592 bytes) holds 213
tensors in BF16. `E0` stops at its load ("blk.0.hc_attn_down_inject.weight is stored as BF16, where the engine reads
Q8_0"): the launcher's word `qwen4-35b-unc-q8` had never started. With the branch the load repacks 151 of them and
stopped at the next ("blk.1.ple_conv1d.weight is stored as BF16, where the engine reads F16"), where `inspect` had said
that the engine runs the file. With the second change below it runs:

```
env KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_WARM=64 \
$E1 run $MAIN/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0.gguf $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ctx 32768 --ram-gb 24 --tokens 200 --head $HEAD4
```

```
  repacked in Q8_0 as they load, 151 tensors the engine has no product for in their file's packing there: 30 ssm_beta_alpha.weight (BF16); 40 hc_attn_down_inject.weight (BF16); 40 hc_attn_up.weight (BF16); 41 hc_ffn_up.weight and output_hc_up.weight (BF16)
loaded in 18.7 s: 2812 experts in VRAM, room for 7154 in RAM (locked)
prompt, in batches of up to 1354: 1354 tokens in 2.2 s = 616.77 tok/s
written: 200 tokens in 1.5 s = 134.41 tok/s
  with the head: 64 passes, 3.12 tokens a pass; 153 drafts made, 136 kept
```

One run. The stock model's head keeps 136 of its 153 drafts on it, which a model computed wrong would not allow.

**Two changes after the merge.** The layers a load repacks for are the header's blocks less its head's by a subtraction
that saturates, and `fit` walks no more layers than the file has tensors: a header whose `nextn_predict_layers` is above
its `block_count` made the count wrap. And `load` (open.rs) widens a BF16 tensor to f32 where it is asked for F16
widened to f32, which is the n-gram layer's convolution: each weight is exactly its BF16 value, so nothing is rounded.

**Not checked.** The uncensored file's text against llama.cpp's, and a gate for it: the lab has no reference of this
file. `inspect` does not look at the tensors the load reads in one fixed packing (the norms and gates in F32, the
linear attention's convolution in F32, the indexer's projections in BF16), so a file that holds one of them otherwise
is still said to run and stops at the load. The Fable files are not on this PC.

## Not yet run

The Q8_0 file loaded and its drafts with and without a head, alternated in one rig job; `Q8` is the file:

```
KEYHOLE_HEAD_LIST=65536 KEYHOLE_SURE=0.5 KEYHOLE_DEEP=0.9 KEYHOLE_FEW=1 KEYHOLE_HALVES=0 \
$E1 run Q8 $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ple T --ctx 32768 --ram-gb 16 --tokens 512 --mtp default --draft 8
$E1 run Q8 $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ple T --ctx 32768 --ram-gb 16 --tokens 512 --no-mtp
```

and the same with `--mtp models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf` in place of its own head layer, which
`--mtp default` takes. Each pair's `written:` lines must match (the head drafts, the model decides); the head's line says
drafts made and kept.
