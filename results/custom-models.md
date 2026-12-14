# Other people's model files: --ple, repacking, --mtp

What was run for [docs/custom-models.md](../docs/custom-models.md) on 2026-12-13, on the RX 9070 XT PC (Ryzen 9 5900X,
32 GB; [rx9070xt.md](rx9070xt.md)), branch `feat/custom-models-ple-mtp` against its base 4dce70b. `E0` is the base's
engine, `E1` the branch's, `M` `models/Qwen4-35B-A3B-UD-GGUF`, `F` `engine/fixtures`.

## What holds today

- Without the new flags the branch loads unsloth's UD-IQ4_XS as the base does, to the bit, and with `--ple` naming the
  file the table is in anyway, to the bit too.
- `engine inspect` read the headers of the Fable-5 distill's Q8_0, Q6_K, Q4_K_M and IQ4_XS files and of both published tables
  (fetched as their first 16 MiB, the rest of each file left empty), and said what the load does with them.
- The Fable-5 Q4_K_M file, loaded whole with UD-IQ4_XS's second file as its table, writes 50.54 tok/s with the stock
  head drafting and 28.16 tok/s without it, the same 512 tokens both times (below, one run each).
- Not measured: the Q8_0 file loaded and run, any Fable output against llama.cpp's, and the Q4_K_M pair repeated.
  The commands are in "Not yet run".

## The bits, without --ple and with it

```
COMMON="$F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ctx 32768 --still --batch 256 --vram-gb 9 --tokens 64"
$E0 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --save KEPT.bin
$E1 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --follow KEPT.bin
$E1 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --ple $M/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --follow KEPT.bin
$E0 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --follow KEPT.bin
```

One rig job, in that order:

| Run | Against the kept run (63 tokens after the first) | `written:` |
|---|---|---|
| E1, no flag | 63 the same (100.0%), KL 0.00e0 | the same 64 tokens |
| E1, `--ple` the second file | 63 the same (100.0%), KL 0.00e0 | the same |
| E0 again (the floor) | 63 the same (100.0%), KL 0.00e0 | the same |

The `--ple` run's load said `the n-gram (engram, PLE) table from .../Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf (IQ4_NL,
11.52 GB), given with --ple`; no run repacked a tensor. `cargo test --release` on the branch, on this PC: 244 passed,
0 failed, 1 ignored, and every other target 0 failed.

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
since the Fable file has none; `Q4KM` the Fable file. Same PC and engine (`E1`, the branch at aed631b).

```
$E1 inspect Q4KM --ple T --mtp default
KEYHOLE_HEAD_LIST=65536 KEYHOLE_SURE=0.5 KEYHOLE_DEEP=0.9 KEYHOLE_FEW=1 KEYHOLE_HALVES=0 \
$E1 run Q4KM $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ple T --ctx 32768 --ram-gb 16 --tokens 512 --mtp default --draft 8
$E1 run Q4KM $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ple T --ctx 32768 --ram-gb 16 --tokens 512 --no-mtp
```

`inspect` said: `the engine runs it (qwen4exp, 33.51 GB)`, the table from `--ple` (IQ4_NL), the head
`Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf` (Q4_0) by `--mtp default`, and the 344 tensors of the table above
repacked in Q8_0 as they load. The two runs, one rig job, in that order:

| | `--mtp default --draft 8` | `--no-mtp` |
|---|---|---|
| loaded in | 58.9 s | 35.8 s |
| experts in VRAM after the load | 4,000 | 4,460 |
| VRAM used of the budget | 11.75 of 12.63 GB | 11.78 of 12.61 GB |
| prompt, 1,354 tokens | 287.40 tok/s | 272.41 tok/s |
| **written, 512 tokens** | **50.54 tok/s** | **28.16 tok/s** |
| ms a token: GPU and hand-offs, SSD, CPU experts | 12.5, 0.7, 6.2 | 26.8, 1.4, 7.0 |
| first 50 tokens written in | 908 ms (53 tokens) | 2,416 ms |
| expert reads written: VRAM, RAM, SSD | 86.6%, 13.3%, 0.2% | 89.2%, 10.6%, 0.2% |
| the head | 190 passes, 2.69 tokens a pass; 381 drafts made, 322 kept; copied from the context 105 made, 100 kept | |
| `written:` | 512 tokens | the same 512 tokens |

With the head the 512 tokens came 1.79 times as fast, and the model chose every one of them as it did alone: the
`written:` lines are the same to the token. With the head loaded 460 fewer experts fit in VRAM. Windows' GPU
counters gave the engine at most 11.66 and 11.63 GB of VRAM and the whole card 15.87 and 15.82 GB of its 16: other
programs held about 4.4 GB of it before the job (a browser 1.1 GB, the desktop 0.8 GB), so with them closed more experts
would fit. The drive read the file at 3.35 GB/s. Both runs exited with status 0 and printed no error.

What it wrote: after the prompt's Rust it ends the file with `<|endoftext|>` and then writes a Spring Boot
`DemoApplication.java` again and again under "Step 3", "Step 4"; the same in both runs, so it is the model's and not
the head's. Not checked: the same prompt in llama.cpp, whether a chat-templated prompt writes better, and the pair run
again or alternated (one run each, so the 1.79 has no spread).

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
