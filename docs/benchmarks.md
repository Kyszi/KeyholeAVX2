# Benchmarks

Each number with the command that made it and the record that holds it, measured on the reference PC unless it is under
"Other PCs". [results/now.md](../results/now.md) is the page of record and wins where the two differ;
[results/README.md](../results/README.md) says how to read the records. Most numbers are one run: a difference under
about 0.5 tok/s is not one.

## The reference PC

| Part | What | Measured |
|---|---|---|
| GPU | AMD Radeon RX 7900 GRE, 16 GB, through Vulkan; driver Adrenalin 26.11.2, and since 2026-12-17 the one Windows names 32.0.32031.5009 (Qwen4-35B-A3B's numbers below ran on it) | a plain read 565 to 568 GB/s of its rated 576 (`results/qwen-kernels.md`, "What holds today"); 15.46 to 15.86 GB of its VRAM for the engine (`docs/setup.md`). Writing UD-IQ4_XS (244.73 tok/s, 2026-12-12; `python -I lab/adlclocks.py`): the core at 2,406 to 2,595 MHz, past its rated boost of 2,245, and down to about 2,420 as it warms, held by the power limit (282 to 295 W), not heat; the memory at its top clock, 2,238 MHz; 98 to 99% busy. The driver's tuning at its defaults (`python -I lab/adltuning.py`): the memory's highest clock 2,250 MHz (up to 3,000 allowed), the core's 2,540 (up to 2,803), the power limit 0 (-10 to +15%); no number was measured with any changed |
| CPU | AMD Ryzen 7 7800X3D, 16 threads, AVX-512 | |
| RAM | 32 GB of DDR5-6000, two channels | 61 to 63 GB/s to the CPU of the 96 two channels carry; why is not known (`results/qwen-kernels.md`, "The RAM's rate") |
| Drive | Fanxiang S790, 2 TB, NVMe | 6.5 GB/s on Flash-Next's file with 8 readers (`results/qwen.md`); random reads of 0.92 MB, 8 in flight, 4.06 to 4.70 GB/s (`results/qwen-served.md`); a file reads slower as it ages ([limits.md](limits.md)) |
| PCIe | Gen4, set in the BIOS | uploads to the GPU at 19.1 GB/s, 7 times slower at the BIOS's Auto (`docs/setup.md`) |
| OS | Windows 11 | |

## The variables

`E` is the engine (`engine/target/release/keyhole-engine.exe`), `F` `engine/fixtures` (tracked), `C` `results/cache`
(the lab's inputs, not shipped) and `C4` `$C/qwen4-35b`. The model files, as `results/README.md` names them:

- `MUX`: Qwen4-35B-A3B's UD-IQ4_XS, `models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (the
  other UD files the same with their names); `MQ4` its 8-bit file; `HEAD4Q` its drafting head,
  `models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf`.
- `MFLASH`: Qwen3.8-Flash-Next, `models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf`
  (`ggml-org/Qwen3.8-Flash-Next-GGUF` at revision `a3e717e66206`, 102 GB); `MQ8` its 8-bit file; `HEAD` its drafting
  head, `models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf`; `WARMQ` its warm-up,
  `$F/qwen-warm-wiki-1200.bin`.
- `P`: the code prompt, `$F/qwen-code-prompt.bin` (1,354 tokens). `$C4/warm-wiki-1200.bin` is the tracked
  `$F/qwen4-35b-warm-wiki-1200.bin`.
- `L`: llama.cpp's prebuilt Vulkan build for Windows, b13358, in `tools/llama.cpp/b13358-vulkan`.

## Qwen4-35B-A3B

Release 0.1.24's engine (2026-12-22), each file as the app starts it at a context of 32,768, the most likely token
written; the writing and UD-IQ4_XS's reads are the faster of two runs
([results/vs-llamacpp.md](../results/vs-llamacpp.md), "Keyhole 0.1.24", which also gives 0.1.23's numbers of the same
sitting). `R` is 16, 17 for UD-Q6_K_XL:

```
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $ENV $E run MODEL $C4/warm-wiki-1200.bin $P --tokens 3000 --ctx 32768 --ram-gb R --head $HEAD4Q --draft 8                                 # writing
env $ENV $E run MODEL $C4/warm-wiki-1200.bin $C4/wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb R --head $HEAD4Q --draft 8 --batch S   # a tool's result in pieces of S
env $ENV $E run MODEL $C4/warm-wiki-1200.bin p100k.bin --tokens 2 --ctx 131072 --ram-gb R --head $HEAD4Q --draft 8                     # a long read
```

`$C4/wiki-1200.bin` (the warm-up article's first 1,200 tokens) and `p100k.bin` (the first 100,000 tokens of `docs/*.md`
then `engine/src/`'s Rust files, in the order of their names, through `$E tokens $MUX @TEXT OUT`) are not tracked.

| File | Writing the code reply of 3,000 tokens, tok/s | Experts in VRAM, of 10,240 | A tool's result of 1,200 tokens in pieces of 150 / 300, tok/s | 100,000 tokens read at 131,072, tok/s |
|---|---:|---:|---:|---:|
| UD-IQ4_XS | **290.96** | 6,386 | 1,248.00 / 1,485.01 | **2,126.42** |
| UD-Q4_K_XL | **268.25** | 5,058 | 1,060.88 / 1,271.45 | 1,952.49 |
| UD-Q5_K_M | **227.95** | 4,602 | 1,020.34 / 1,265.41 | 1,847.79 |
| UD-Q6_K_XL | **198.36** | 4,031 | 966.91 / 1,211.31 | 1,807.50 |
| the 4-bit-experts file | | | | 1,855.85 |

**llama.cpp b13358** on the same files on 2026-12-16, on the AMD driver before 32.0.32031.5009 (on which Keyhole 0.1.24
ran), on Vulkan at the best of its placements: 250 tokens written from
an empty context, and the code prompt read (`$L/llama-bench.exe -m $MUX -ngl 99 -ncmoe 12,14,16 -p 1354 -n 250 -r 1`;
the others in `results/vs-llamacpp.md`, "llama.cpp b13358"):

| File | Written, tok/s | Keyhole, times as fast | The code prompt, tok/s | A tool's result in pieces of 150 / 300, tok/s |
|---|---:|---:|---:|---:|
| UD-IQ4_XS | 54.98 | **5.3x** | 622.92 | 258.01 / 420.26 |
| UD-Q4_K_XL | 43.94 | **6.1x** | 530.44 | 279.52 / 442.11 |
| UD-Q5_K_M | 36.76 | **6.2x** | 381.12 | 176.37 / 297.07 |
| UD-Q6_K_XL | 34.34 | **5.8x** | 238.81 | 139.24 / 166.26 |

Its 100,000-token read on UD-IQ4_XS: 196.76 tok/s, Keyhole's 10.8 times as fast. Its server on UD-IQ4_XS wrote 46.12
tok/s without a draft, 34.47 with the MTP head, 38.13 with the DFlash draft. Not run: its ROCm build.

| What | Result | Command or record |
|---|---|---|
| A chat's replies, which are drawn, so that fewer drafts are kept: twenty-four of 800 tokens on UD-IQ4_XS, served with the app's settings at a context of 262,144 (0.1.24) | **197.4 tok/s**, 2.21 tokens a pass; 189.8 on 0.1.23 in the same sitting | `results/vs-llamacpp.md`, "Keyhole 0.1.24" |
| Without the drafting head, UD-IQ4_XS (release 0.1.8) | **111.82 tok/s**; with it in the same sitting 251.20, 4.22 tokens a pass | `results/qwen4-35b.md`, "Where a written pass's time goes on release 0.1.8" |
| A scripted agent session: eight requests, each adding a tool's result (0.1.8) | UD-IQ4_XS **9.2 s** (4.5 reading, 4.5 writing), UD-Q6_K_XL 15.1 s | `lab/session.py session` at temperature 0 (`results/vs-llamacpp.md`, "Keyhole 0.1.8") |
| Sessions in the app at a context of 262,144 (old keys in RAM past 131,072) | the 4-bit-experts file 168 to 175 tok/s, UD-Q6_K_XL 127 to 130, from 132,000 to 255,000 tokens held | `results/kv-ram.md`, "Two sessions in the app" |
| Exactness: each file against the lab's 32-bit reference of its own weights, 46 tokens | all 1,840 picks the lab's; the 8-bit file KL −1.2e-9, the same most likely token at 46 of 46, hash `c01cb1a95f03ab1d`; the 4-bit-experts file KL 1.3e-9, `7b1ae35bde8da98a`; UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS `ccedd55e2892fec9`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d` | `$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose.bin --vram-gb 9 --still`; the others in `results/README.md`, "The gates" |
| How far each file is from the 8-bit file (mean KL on the code reply) | the 4-bit-experts file 1.37e-2, UD-IQ4_XS 1.77e-2, UD-Q4_K_M 1.20e-2, UD-Q4_K_XL 9.44e-3, UD-Q5_K_M 5.90e-3, UD-Q5_K_XL 4.70e-3, UD-Q6_K_XL 5.38e-3 | [quants.md](quants.md); `results/quants.md`, "How far from the 8-bit file" |
| 16-bit keys and values against 32-bit at 120,000 positions, the 4-bit-experts file | the same most likely token at 237 of 249 (95.2%), KL 8.31e-3; written at 89.47 tok/s for 80.06 | `results/qwen4-35b.md`, "16-bit keys and values at 120,000 positions" |

**Without AVX-512** the CPU's AVX2 kernels give the same bits (every gate prints the same hash). Forced on this PC
(`KEYHOLE_SIMD=avx2`), the 4-bit-experts file wrote 136.07 and 134.02 tok/s for 142.25 and 142.49, and Flash-Next 61.79
for 63.69 (`results/avx2.md`).

## Other PCs

Measured on each PC by the person who runs it, with the app's **Measure this PC** ([app.md](app.md), "The Engine
screen"), and posted as an issue under the benchmark template: the code reply above with its prompt read, then a tool's
result in pieces of 300, then (since the release after 0.1.21) a long read of 16,384 tokens, the app's own settings, one
run. The reference row is the one the app compares with (`app/bench.mjs`), its prompt's read from the faster writing run
above. The rows are of the catalog's files only: Measure also takes a file of one's own, and its report says that it does
not compare. Other PCs that have run the engine: [limits.md](limits.md).

| PC | Release, file | Writing, tok/s | Tokens a pass | The code prompt, tok/s | Pieces of 300, tok/s | A long read of 16,384, tok/s | Experts in VRAM | Record |
|---|---|---:|---:|---:|---:|---:|---:|---|
| The reference PC: RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB of DDR5 | 0.1.24, UD-IQ4_XS | 290.96 | 4.22 | 841.3 | 1,485.01 | 2,088.07 | 6,386 | above |
| The same PC | 0.1.19, UD-IQ4_XS | 274.42 | 4.22 | 926.7 | 973.54 | 1,880.87 (below) | 6,471 | [vs-llamacpp.md](../results/vs-llamacpp.md), "Keyhole 0.1.19" |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 9800X3D, 63 GB of RAM | 0.1.19, UD-IQ4_XS | **328.3** | 4.21 | **1,166.6** | **1,201.1** | – | 5,432 | [issue #14](https://github.com/iTroy0/Keyhole/issues/14#issuecomment-7825975093) |
| The same PC | 0.1.21, UD-IQ4_XS, the card's own tune | **336.7** | 4.21 | **1,481.7** | **1,342.8** | – | 5,830 | [issue #14](https://github.com/iTroy0/Keyhole/issues/14#issuecomment-7876504961) |
| Radeon 890M, integrated in a Ryzen AI 9 HX PRO 370, 96 GB of DDR5-5600 (32 GB of it set aside for the GPU), Linux | 0.1.18, UD-IQ4_XS | **46.8** | 4.21 | **187.1** | **110.7** | – | 10,240 | [issue #17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7823217281) |
| RX 9070 XT 16 GB (Mesa 26.3.2), Ryzen 9 5900X, 31 GB of DDR4, Linux | 0.1.20, UD-IQ4_XS | **274.1** | 4.22 | **899.1** | **1,162.5** | – | 6,652 | [issue #24](https://github.com/iTroy0/Keyhole/issues/24) |
| Radeon 890M, integrated in a Ryzen AI 9 HX PRO 370, 62 GB of RAM (the GPU up to 42 GB of it), Linux | 0.1.22, UD-IQ2_XXS, the card's own tune | **73.1** | 4.87 | **281.9** | **254.4** | **262.4** | 10,240 | [issue #17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7915450344) |
| Radeon 890M, integrated in a Ryzen AI 9 HX PRO 370, one 48 GB module of RAM (16 GB of it set aside for the GPU), Linux | 0.1.22, UD-IQ2_XXS, the card's own tune | **40.8** | 4.87 | **205.2** | **194.7** | **178.7** | 10,240 | [issue #28](https://github.com/iTroy0/Keyhole/issues/28) |

The long read is the first 16,384 tokens of the README's long prompt (`engine/fixtures/qwen-long-16k.bin`: `p100k.bin`'s
first 16,384, [results/rtx4070.md](../results/rtx4070.md) says how that is made), read in the engine's own pieces of up to
2,048 as the app reads a long prompt, at the context of 32,768. The reference PC's, which the app compares with, are
release 0.1.24's, the faster of two runs of each file: UD-IQ4_XS 2,088.07 (and 1,996.54) with 6,154 experts in VRAM,
UD-Q4_K_XL 1,960.06 (1,937.61) with 4,897, UD-Q5_K_M 1,884.92 (1,848.21) with 4,456, UD-Q6_K_XL 1,913.43 (1,911.64) with
3,901. In 0.1.19's row it is the engine's of 2026-12-20, after release 0.1.21, with 5,859 experts in VRAM. The code
prompt is read right after a load, when half of its time is a wait for the drive: it moves by up to a fifth from run to
run on one engine.

Each PC ran the release its row names. Against the reference PC on 0.1.19 too, and with nearly the same tokens a
pass (4.21 for 4.22), the RX 9070 XT's passes took about 17% less time; it read the code prompt 26% faster and the pieces of 300 23% faster, with 1,039 fewer experts in VRAM. With 0.1.16 (driver
32.0.32029.2010) the same PC wrote 309.3 tokens a second and read 1,312.0 and 1,026.9 with 5,795 experts in VRAM ([issue #14](https://github.com/iTroy0/Keyhole/issues/14)): 0.1.19 wrote 6.1% faster and read the
pieces of 300 17% faster with 363 fewer experts in VRAM, while the code prompt's read was 11% slower. That drop is not
explained: fewer experts in VRAM (other programs were open during the run), the newer driver and read kernels chosen on
an RDNA3 card are each possible, none measured. Where the 17% comes from is not measured either: by the makers'
ratings it moves 640 GB/s to the RX 7900 GRE's 576 at a higher clock, and the Ryzen 7 9800X3D (Zen 5) runs AVX-512 at
full width where the 7800X3D (Zen 4) takes it in two halves.

With 0.1.21 and the card's own tune (2026-12-19: reading +2.9% of the GPU's time kept, writing left at the defaults; the
matrix units on), the same PC wrote 2.6% faster than with 0.1.19, read the code prompt 27.0% faster and the pieces of 300
11.8% faster, with 398 more experts in VRAM. On the reference PC the release's prompt kernels gave 11.8% and 4.5% on those
two reads, without a tune ([results/qwen-read.md](../results/qwen-read.md), "The four sections of 2026-12-19 together").
How much of the RX 9070 XT's gain is the kernels', the tune's and the extra experts' is not measured apart.

The Radeon 890M has no memory of its own: it holds all 10,240 experts, but in the PC's RAM, which moves at most 89.6 GB/s by its
rating to the RX 7900 GRE's 576. So its passes take 5.8 times as long (on 0.1.18, without 0.1.19's kernel shapes for AMD's cards). Before 32 GB were set aside for it in the BIOS and the
processor's cores were set to Linux's `performance` governor, the same PC wrote 34.2 tokens a second and read 174.4 and 101.6
([issue #17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7818575888)).

On Linux, an RX 9070 XT beside a Ryzen 9 5900X (Zen 3, DDR4-3200, PCIe 3.0) wrote as fast as the reference PC on 0.1.19
(274.1 tokens a second for 274.42), read the code prompt 3% slower and the pieces of 300 19% faster, with 181 more experts in VRAM. On
that PC two exact switches wrote 3.1% more together, `KEYHOLE_POOL_PIN=1` and `KEYHOLE_MADE_RUNS=8` (271.8 for 263.6 on
0.1.19's engine), and a drafting head of the release before 2026-12-07 cost a fifth of the writing (2.62 tokens a pass
for 4.21; [issue #24](https://github.com/iTroy0/Keyhole/issues/24)).

## Qwen3.8-Flash-Next

Release 0.1.15's engine (2026-12-16) as the app starts the file, the code prompt and a reply of 3,000 tokens with the
head ([results/vs-llamacpp.md](../results/vs-llamacpp.md), "Keyhole 0.1.15"). Its best, 0.1.3's of 2026-12-08, ran hours
after the file was written anew, when the drive read it at 6.21 GB/s ("Keyhole 0.1.3"):

```
env KEYHOLE_SPARE_GB=0.6 KEYHOLE_MMA=0 $E run $MFLASH $WARMQ $P --tokens 3000 --ctx 32768 --ram-gb 24 [--no-wait 0] --head $HEAD
```

| What | Result | Command or record |
|---|---|---|
| Writing, never waiting (`qwen`, the default) | **52.25 tok/s**; 61.47 on 0.1.3 | above, with `--no-wait 0` |
| Writing, exact (`qwen-exact`) | **29.58 tok/s**; 36.00 on 0.1.3 | above |
| Reading the code prompt | **196.03 tok/s** never waiting, 197.83 exact; 213.25 on 0.1.3 | above |
| Claude Code sessions, never waiting, with the head (2026-12-04) | **53.8 tok/s** over 26 requests and 58,032 tokens; 42.0 without the head | the server's log, summed ("How to repeat one"; `results/client.md`) |
| The 8-bit file, exact (`qwen-q8`), 250 tokens | **11.3 tok/s**; the 4-bit file the same way, 21.6 | `KEYHOLE_TIMES=1 $E run $MQ8 $WARMQ $P --ctx 32768 --ram-gb 24 --follow KEPT.bin` (`results/qwen-q8.md`) |
| llama.cpp b13358 on the same file | **5.36 tok/s** written (every expert on the CPU), the prompt read at 17.58: Keyhole writes 9.7 times as fast never waiting, 5.5 times exact, and reads 11 times as fast | `$L/llama-bench.exe -m $MFLASH -ngl 99 -ncmoe 48 -p 0 -n 64 -r 1 --no-warmup` (`results/vs-llamacpp.md`) |
| Exactness: 46 tokens against the lab's 32-bit reference | all 2,208 expert picks the same, KL 1.3e-9, hash `f6619eb5c28cdb77` | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still` ([CONTRIBUTING.md](../CONTRIBUTING.md) says how the check file is made) |
| Against llama.cpp on the same tokens | KL 8.42e-4 (its CPU backend) and 7.09e-4 (Vulkan), its two backends 5.42e-4 apart; the same most likely token at 46 of 46 | `$E against $MFLASH $WARMQ $F/qwen-ref-prose-tokens.bin PROSE-LLAMA-CPU.gguf PROSE-LLAMA-GPU.gguf` (`results/qwen.md`, "Stage 1") |

Never waiting stands in for the experts neither VRAM nor RAM holds: 5.2% of a session's picks without the head, 5.9 to
6.7% with it; the mean KL from exact on the code reply is 1.58e-2 without the head, 1.63e-2 with it
([results/now.md](../results/now.md), "How far from exact"). What each mode promises: [modes.md](modes.md).

## How to repeat one

**The quickest:** the app's **Measure this PC** on the Engine page, or `node app/bench.mjs` from a terminal, runs the
Qwen4-35B-A3B test above on your PC and gives a report to share ("Other PCs").

**From a terminal**, on a fresh clone with the model downloaded ([setup.md](setup.md), steps 1 to 5), with the tracked
fixtures and `ENV` from "Qwen4-35B-A3B" above:

```
E=engine/target/release/keyhole-engine.exe
F=engine/fixtures
MUX=models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
HEAD4Q=models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
MFLASH=models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
env $ENV $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8   # 290.96 tok/s on 0.1.24
$E tokcheck $MFLASH $F/qwen-texts.bin                              # every text of the fixture (329 of 329) cut into tokens as llama.cpp cuts them
$E servecheck $MFLASH $F/qwen-requests.json $F/qwen-requests.bin   # 27 of 27 requests rendered as llama.cpp renders them
env KEYHOLE_SPARE_GB=0.6 KEYHOLE_MMA=0 $E run $MFLASH $F/qwen-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 24 --no-wait 0 --head models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf   # 52.25 tok/s on 0.1.15
```

The code prompt is the first 4,200 bytes of an earlier `engine/src/tiers.rs`. `KEYHOLE_TIMES=1` prints, before the
tok/s, the experts in VRAM, the picks by tier and the GPU's clock: compare those first. Never waiting, other experts in
VRAM write another text, and the text moves the tok/s (`results/qwen-kernels.md`, "What a token that never waits still
waits for").

**Your own session's speed**, from the engine's log, `results/cache/code.log` (the app empties it at each start and
keeps the last one in `results/cache/logs`: [app.md](app.md)). It holds counts and seconds, never what was said:

```
python -I lab/logparts.py results/cache/code.log                               # a table by context length
grep -E '^(msg_|chatcmpl-)[0-9]+: [0-9]+ prompt tokens' results/cache/code.log   # a line a request: prompt tokens, kept, run in s, written in s, how it ended
awk 'match($0, /; [0-9]+ written in [0-9.]+ s/) { split(substr($0, RSTART + 2, RLENGTH - 2), f, " "); w += f[1]; s += f[4] } END { printf "%d tokens in %.0f s = %.1f tok/s\n", w, s, w / s }' results/cache/code.log
```

**llama.cpp on the same file.** Download `llama-b13358-bin-win-vulkan-x64.zip` from llama.cpp's release b13358 on
GitHub (SHA-256 `08af870f7cb0737cbf145788b9729a9685e4712ef1579928b710ee9ca75af2b8`), unpack it into
`tools/llama.cpp/b13358-vulkan`, then run the `llama-bench` lines above.
