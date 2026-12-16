# Benchmarks

The numbers a reader asks for first, each with the command that made it and the record that holds it. Every one was
measured on one PC, but for "Other PCs", which people measured on their own. [results/now.md](../results/now.md) is the
page of record for the day's numbers and wins where the two differ; [results/README.md](../results/README.md) says how
to read the records (the variables their commands use, the gates, how far a timing can be trusted, and that their
commit hashes name the development history before publication). Most numbers are one run: a difference under about
0.5 tok/s is not one (`results/README.md`, "How far a timing can be trusted").

## The reference PC

The PC every number below was measured on, but for "Other PCs". Other PCs that have run the engine:
[limits.md](limits.md).

| Part | What | Measured |
|---|---|---|
| GPU | AMD Radeon RX 7900 GRE, 16 GB, through Vulkan; driver Adrenalin 26.11.2 | a plain read gets 565 to 568 GB/s of the card's rated 576 (`results/qwen-kernels.md`, "What holds today"); the driver gives the engine 15.46 to 15.86 GB of it (`docs/setup.md`). While the engine writes (the code reply on UD-IQ4_XS, 244.73 tok/s, 2026-12-12), the driver's own readings every 0.1 s (`python -I lab/adlclocks.py`): the core at 2,406 to 2,595 MHz, a second's median, past the card's rated boost of 2,245; the memory at its top clock, 2,238 MHz; 98 to 99% busy; 282 to 295 W on the board. As the card warmed (its hot spot from 66 to 72 °C) the core's clock sank from 2,590 to about 2,420 MHz at the same power, so the power limit holds it, not heat. Idle: the core at 70 to 175 MHz, the memory at 909, 43 W. The driver's tuning (`python -I lab/adltuning.py`, 2026-12-15) stands at its defaults: the memory's highest clock 2,250 MHz where the page allows up to 3,000, its timing the default one, the core's highest clock 2,540 MHz of up to 2,803, the power limit 0 of -10 to +15%. No number in the records was measured with any of them changed |
| CPU | AMD Ryzen 7 7800X3D, 16 hardware threads, AVX-512 | |
| RAM | 32 GB of DDR5-6000, two channels | 61 to 63 GB/s to the CPU from two threads on, whatever reads it, where two channels carry 96. The link between one core die and the memory controller (64.29 GB/s in a public measurement on a 7950X3D) was the suspect, but with the fabric clock raised from 2,000 to 2,133 MHz the rate stayed the same, so the cause is not known (`results/qwen-kernels.md`, "The RAM's rate"; [results/now.md](../results/now.md)) |
| Drive | Fanxiang S790, 2 TB, NVMe | 6.5 GB/s on Flash-Next's file with 8 readers (`results/qwen.md`, 2026-11-25); random reads of 0.92 MB with 8 in flight 4.43 GB/s (three more runs: 4.06, 4.54, 4.70), 4.84 at most with more in flight (`results/qwen-served.md`). A file read slower as it aged on the drive ([limits.md](limits.md)) |
| PCIe | slot set to Gen4 in the BIOS | uploads to the GPU at 19.1 GB/s; at the BIOS's Auto setting they were 7 times slower (`docs/setup.md`) |
| OS | Windows 11 | |

## The variables

`E` is the engine (`engine/target/release/keyhole-engine.exe`), `F` is `engine/fixtures` (tracked), `C` is
`results/cache` (the lab's prepared inputs: not shipped). The model files, as `results/README.md` and
`results/quants.md` name them:

- `MUX`: Qwen4-35B-A3B's UD-IQ4_XS, `models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
  (UD-Q4_K_XL and UD-Q6_K_XL the same names with their own); `MQ4` the 8-bit file, `MQ4E` the 4-bit-experts file made
  on this PC; `HEAD4Q` the drafting head's 4-bit copy, `models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf`; `C4`
  is `$C/qwen4-35b`, `CQ` `$C/quants`.
- `MFLASH`: Qwen3.8-Flash-Next, `models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf`
  (`ggml-org/Qwen3.8-Flash-Next-GGUF` at revision `a3e717e66206`, 102 GB in two files); `HEAD` its drafting head,
  `models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf`; `WARMQ` its warm-up, `$F/qwen-warm-wiki-1200.bin`.
- `P` is the code prompt, `$F/qwen-code-prompt.bin` (1,354 tokens). `$C/qwen4-35b/warm-wiki-1200.bin` is the tracked
  `$F/qwen4-35b-warm-wiki-1200.bin`, the same bytes.
- `L` is llama.cpp's prebuilt Vulkan build for Windows, b13358 (its newest on 2026-12-16), unpacked into
  `tools/llama.cpp/b13358-vulkan`; the older rows' b12977 (its latest release marked stable, v1.1.1) into
  `tools/llama.cpp/b12977-vulkan`.

## Qwen4-35B-A3B

Release 0.1.15's engine (2026-12-16), each file as the app starts it, a context of 32,768 unless a row says otherwise,
the most likely token written, one run each unless a row says more ([results/vs-llamacpp.md](../results/vs-llamacpp.md),
"Keyhole 0.1.15"). The rows that were not measured on 0.1.15 say which release their numbers are from. The app's
settings for these files, `ENV` below (since 0.1.15 the drafting head's list is 32,768 tokens and the context's tokens,
`KEYHOLE_HEAD_LIST` and `KEYHOLE_HEAD_SEEN`; `KEYHOLE_PARK` is read by the server alone):

```
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $P --tokens 3000 --ctx 32768 --ram-gb R --head $HEAD4Q --draft 8                                    # writing
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $C/qwen4-35b/wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb R --head $HEAD4Q --draft 8 --batch S   # a tool's result in pieces of S
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin p100k.bin --tokens 2 --ctx 131072 --ram-gb R --head $HEAD4Q --draft 8   # a long read
```

`R` is 16 GB, 17 for UD-Q6_K_XL; the engine is the release's own build, as `app/release/pack.mjs` makes it. `$C/qwen4-35b/wiki-1200.bin` (the first 1,200 tokens of the warm-up's article) and
`p100k.bin` (the first 100,000 tokens of this repository's `docs/*.md` and then `engine/src/`'s Rust files, each in
the order of their names, put into tokens with `$E tokens $MUX @TEXT OUT`; `results/vs-llamacpp.md`, "Keyhole 0.1.4")
are not tracked.

| What | Result | Command or record | Not checked |
|---|---|---|---|
| Writing: the code prompt's reply of 3,000 tokens | UD-IQ4_XS **251.19** and **252.61 tok/s** (6,305 and 6,306 experts in VRAM), UD-Q4_K_XL 240.37 and **249.84** (4,984; 5,013), UD-Q5_K_M 220.37 and **221.56** (4,540; 4,541), UD-Q6_K_XL 190.43 and **193.72** (3,976; 3,996). Release 0.1.14's engine with its settings in the same jobs: UD-IQ4_XS 249.03 and 248.32 (1.3% less, the same text, 4.20 to 4.22 tokens a pass on both), UD-Q4_K_XL 247.83, UD-Q6_K_XL 191.92 (the same text in each pair); UD-Q5_K_M 211.20 with another text from the reply's 1,022nd token on, which 0.1.15's engine writes too with 0.1.14's settings, at 212.82: the head's shorter list leaves room for other experts in VRAM, and those move a product's last bits | writing, above | drawn text; the other files on 0.1.12 |
| The same without the drafting head, UD-IQ4_XS (release 0.1.8) | **111.82 tok/s**; with it in the same sitting 251.20, 711 passes of 16.8 ms, 4.22 tokens a pass | `results/qwen4-35b.md`, "Where a written pass's time goes on release 0.1.8" | a second run |
| A tool's result: 1,200 tokens read in pieces of 150, and of 300 | UD-IQ4_XS **668.73** and **832.06 tok/s**, UD-Q4_K_XL 817.92 and 917.10, UD-Q5_K_M 790.28 and 903.00, UD-Q6_K_XL 810.23 and 929.20; on 0.1.12 669.48 and 829.78, 822.31 and 930.03, 790.92 and 900.10, 811.73 and 926.28 | a tool's result, above | the 4-bit-experts and 8-bit files on 0.1.12 |
| A long read: 100,000 tokens at a context of 131,072 | UD-IQ4_XS **1,445.45 tok/s**, UD-Q4_K_XL 1,371.54, UD-Q5_K_M 1,315.23, UD-Q6_K_XL 1,274.13; the 4-bit-experts file 1,479.97 (on 0.1.12 1,448.18, 1,373.43, 1,316.42, 1,281.63, 1,494.23). On 0.1.12, a session-shaped read of 50,000 tokens at 262,144 on UD-Q5_K_M: 1,280.63 and 1,258.20 for the rules before's 1,202.53 and 1,144.24 (0.1.11: 1,167.7) | a long read, above; `results/qwen-read.md`, the sections of 2026-12-13 | a context of 262,144 on the other files on 0.1.11 |
| A scripted agent session: eight requests, each adding a tool's result (release 0.1.8) | UD-IQ4_XS **9.2 s** (4.5 reading, 4.5 writing), UD-Q6_K_XL 15.1 s; the same replies as 0.1.7's, 0 faults | `lab/session.py session` at temperature 0 (`results/vs-llamacpp.md`, "Keyhole 0.1.8") | a served session of Claude Code on 0.1.8 |
| Drawn replies (a chat, a session's thinking), the 4-bit-experts file (before 0.1.8) | 142 to 174 tok/s, 1.8 to 2.2 tokens a pass | [results/now.md](../results/now.md); `results/qwen4-35b.md`, "The drafting head trained on the model's own replies" | on 0.1.11's engine |
| Sessions in the app at a context of 262,144, the exact words (old positions' keys in RAM past 131,072) | the 4-bit-experts file 168 to 175 tok/s and UD-Q6_K_XL 127 to 130 from 132,000 to 255,000 tokens held | `results/kv-ram.md`, "Two sessions in the app" | the replies differ, so these are not one prompt's speeds |
| llama.cpp b13358, 250 tokens written from an empty context and the code prompt's 1,354 read, each file at the best of its placements (2026-12-16) | written: UD-IQ4_XS **54.98 tok/s** (`-ngl 99 -ncmoe 14`), UD-Q4_K_XL 43.94, UD-Q5_K_M 36.76, UD-Q6_K_XL 34.34; the prompt 622.92, 530.44, 381.12, 238.81; pieces of 150 and 300: 258.01 and 420.26, 279.52 and 442.11, 176.37 and 297.07, 139.24 and 166.26; 100,000 tokens on UD-IQ4_XS 196.76. Its server on UD-IQ4_XS: 46.12 without a draft, 34.47 with the MTP head, 38.13 with the DFlash draft. Keyhole 0.1.15 writes **4.6 to 6.0 times** as fast, reads the long prompt 7.3 times. b12977 on 2026-12-05: UD-IQ4_XS 45.53 written (`-ncmoe 18`), the prompt 674.49 | `$L/llama-bench.exe -m $MUX -ngl 99 -ncmoe 12,14,16 -p 1354 -n 250 -r 1` and the other lines of `results/vs-llamacpp.md`, "llama.cpp b13358" | its ROCm build, other batch sizes; the long read on the other files |
| Exactness: each file against the lab's 32-bit reference of its own weights, 46 tokens | all 1,840 picks the lab's: the 8-bit file KL −1.2e-9, the same most likely token at 46 of 46, hash `c01cb1a95f03ab1d`; the 4-bit-experts file KL 1.3e-9, `7b1ae35bde8da98a`; UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS `ccedd55e2892fec9`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d` | `$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose.bin --vram-gb 9 --still`; the others in `results/README.md`, "The gates" | the gates at a long context; the uncensored copy has no gate hash |
| How far each file is from the 8-bit file (mean KL on the code reply) | the 4-bit-experts file 1.37e-2, UD-IQ4_XS 1.77e-2, UD-Q4_K_M 1.20e-2, UD-Q4_K_XL 9.44e-3, UD-Q5_K_M 5.90e-3, UD-Q5_K_XL 4.70e-3, UD-Q6_K_XL 5.38e-3 | [quants.md](quants.md); `results/quants.md`, "How far from the 8-bit file" | the files on tasks |
| A context past 131,072: 16-bit keys and values against 32-bit at 120,000 positions, the 4-bit-experts file | the same most likely token at 237 of 249 (95.2%), KL 8.31e-3; written 89.47 tok/s for 80.06 | `results/qwen4-35b.md`, "16-bit keys and values at 120,000 positions" | other lengths |

**On a processor without AVX-512.** The CPU's AVX2 kernels give the AVX-512 kernels' bits (every gate prints the same
hash). Forced on the reference PC (`KEYHOLE_SIMD=avx2`) the 4-bit-experts file wrote 136.07 and 134.02 tok/s for 142.25
and 142.49, and Flash-Next's default mode 61.79 for 63.69 (`results/avx2.md`, 2026-12-05). A Ryzen 9 5900X with an
RX 9070 XT has run the AVX2 path ([limits.md](limits.md)).

## Other PCs

Measured on each PC by the person who runs it, with the app's **Measure this PC** ([app.md](app.md), "The Engine
screen"), and posted as an issue under the benchmark template: the file as the app starts it, at a context of 32,768
and the app's own settings, the code prompt's reply of 3,000 tokens after its 1,354 tokens are read, then 1,200 tokens
of an article read 300 at a time; one run each. The reference PC's row is the one the app compares with
(`app/bench.mjs`): release 0.1.15's runs above, the prompt's read as the writing command printed it. Release 0.1.16
changed no speed ([CHANGELOG.md](../CHANGELOG.md)).

| PC | Release, file | Writing, tok/s | Tokens a pass | Reading the code prompt, tok/s | A tool's result in pieces of 300, tok/s | Experts in VRAM, of 10,240 | Record |
|---|---|---:|---:|---:|---:|---:|---|
| The reference PC: RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB of DDR5 | 0.1.15, UD-IQ4_XS | 252.61 | 4.20 | 951.2 | 832.06 | 6,306 | above |
| RX 9070 XT 16 GB (driver 32.0.32029.2010), Ryzen 7 9800X3D, 63 GB of RAM (21 GB locked for experts), Windows 11 | 0.1.16, UD-IQ4_XS | **309.3** | 4.21 | **1,312.0** | **1,026.9** | 5,795 | [issue #14](https://github.com/iTroy0/Keyhole/issues/14), 2026-12-16 |

On the RX 9070 XT the drafting head kept as many tokens a pass, so the gain is in the passes themselves: each took
about 18% less time (252.61 / 309.3 = 0.817). Not checked: where that time was saved. By the makers' ratings the RX 9070
XT moves 640 GB/s to the RX 7900 GRE's 576 and runs at a higher clock, and the Ryzen 7 9800X3D (Zen 5) computes AVX-512
at its full width where the 7800X3D (Zen 4) takes it in two halves; none of these was measured on that PC.

## Qwen3.8-Flash-Next

Its latest measured, release 0.1.3's engine on 2026-12-08, with the head, as the app starts the file, the code prompt's
reply of 3,000 tokens, the file just written anew (the drive read it at 6.21 GB/s); not run again for the releases
since, whose engines printed its gate's hash ([results/vs-llamacpp.md](../results/vs-llamacpp.md), "Keyhole 0.1.3"):

```
$E run $MFLASH $WARMQ $P --tokens 3000 --ctx 32768 --ram-gb 24 [--no-wait 0] --head $HEAD
```

| What | Result | Command or record | Not checked |
|---|---|---|---|
| Writing, never waiting (`qwen`, the default) | **61.47 tok/s**; over 250 tokens 68.51 | above, `--no-wait 0`; `--tokens 250` | why 3,000 tokens write slower than 250 |
| Writing, exact (`qwen-exact`) | **36.00 tok/s**; over 250 tokens 42.92 | above, without `--no-wait 0` | |
| Reading the code prompt | **213.25 tok/s** never waiting, 210.58 exact; 190.36 on 0.1.5's engine with the CPU's VRAM experts limited as they now are (2026-12-09, the drive at 5.54 to 5.67 GB/s) | above; `results/qwen-read.md`, "Flash-Next on the 0.1.5 release's engine" | the read on 0.1.8 |
| Writing exact without the head, 250 tokens (2026-11-25) | 22.8 to 23.5 tok/s (eight runs) | `$E run $MFLASH $WARMQ $P --tokens 250 --ctx 32768 --ram-gb 24` (`results/qwen.md`, "A token outside the drive") | not run since the kernel work |
| Claude Code sessions, never waiting, with the head | **53.8 tok/s** on 2026-12-04, 26 requests and 58,032 tokens (`results/client.md`); 42.0 without the head (51 requests, 2026-11-30; `results/qwen.md`, "The head that proposes further tokens") | the server's log, summed (below) | the sessions did different work, so they compare roughly |
| The 8-bit file, exact (`qwen-q8`): the 4-bit file's kept exact code reply written again, 250 tokens | **11.3 tok/s**; the 4-bit file the same way in the same hour, 21.6 | `KEYHOLE_TIMES=1 $E run $MQ8 $WARMQ $P --ctx 32768 --ram-gb 24 --follow KEPT.bin` (`results/qwen-q8.md`, "How fast exact mode writes") | tasks: its one session was cut off at a reset of the GPU's driver |
| llama.cpp b13358 on the same file (2026-12-16) | **5.36 tok/s** written (every expert on the CPU), 4.61 with its automatic fit; the prompt read at 17.58 (b12977 on 2026-12-05: 5.28, 4.32, 21.52). Keyhole 0.1.15 on that day writes 9.7 times as fast never waiting (52.25), 5.5 times exact (29.58), and reads the prompt 11 times as fast | `$L/llama-bench.exe -m $MFLASH -ngl 99 -ncmoe 48 -p 0 -n 64 -r 1 --no-warmup`; `-fitt 1024 -p 1354 -n 0 -r 1 --no-warmup` for the prompt (`results/vs-llamacpp.md`) | a longer reply on llama.cpp; its drafting head on this model |
| Exactness: 46 tokens against the lab's 32-bit reference | all 2,208 expert picks the same, KL 1.3e-9, hash `f6619eb5c28cdb77` | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still` | the check file is not tracked: [CONTRIBUTING.md](../CONTRIBUTING.md) says how the lab writes it |
| Against llama.cpp on the same file and tokens | KL 8.42e-4 (its CPU backend) and 7.09e-4 (Vulkan); its two backends 5.42e-4 apart; the same most likely token at 46 of 46 | `$E against $MFLASH $WARMQ $F/qwen-ref-prose-tokens.bin PROSE-LLAMA-CPU.gguf PROSE-LLAMA-GPU.gguf` (`results/qwen.md`, "Stage 1") | |
| A long text: 2,150 tokens against the reference | no pick differs in the first 1,845 tokens; then a tie of one part in a million, and about 1% of later picks differ | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin CHECK.bin --vram-gb 9 --ram-gb 12 --still --batch 64` (`results/qwen.md`, "The indexer"), the check file of that pass made in seven jobs and deleted after | |

Never waiting stands in for the experts neither VRAM nor RAM holds: 5.2% of a session's picks without the head, 5.9 and
6.7% with it, and on the kept code reply a mean KL from exact of 1.58e-2 without the head and 1.63e-2 with it
([results/now.md](../results/now.md), "How far from exact"). The modes and what each promises: [modes.md](modes.md).

## How to repeat one

**On a fresh clone, with the model downloaded.** After [setup.md](setup.md), steps 1 to 5. The code prompt and the
warm-up files are tracked fixtures:

```
E=engine/target/release/keyhole-engine.exe
F=engine/fixtures
MUX=models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
HEAD4Q=models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
MFLASH=models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
# Qwen4-35B-A3B's code reply as the app writes it: 247.57 tok/s on 0.1.11
env KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 \
  $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
$E tokcheck $MFLASH $F/qwen-texts.bin                              # every text of the fixture (329 of 329) cut into tokens as llama.cpp cuts them
$E servecheck $MFLASH $F/qwen-requests.json $F/qwen-requests.bin   # 27 of 27 requests rendered as llama.cpp renders them
$E run $MFLASH $F/qwen-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 24 --no-wait 0 --head models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf   # 61.47 tok/s on 0.1.3
```

The code prompt is the 1,354 tokens of the first 4,200 bytes of an earlier `engine/src/tiers.rs`. `KEYHOLE_TIMES=1`
prints, before the tok/s, the experts in VRAM, the shares of picks by tier and the GPU's clock: compare those first.
Never waiting, a run with other experts in VRAM writes another text, and the text moves the tok/s. What a speed run
can and cannot tell: `results/qwen-kernels.md`, "What a token that never waits still waits for".

**Your own session's speed.** Work in a session started by the Keyhole app or `code.sh`, then read the engine's log,
`results/cache/code.log` (the app empties it at each start of the engine and keeps the last one in
`results/cache/logs`: [app.md](app.md)):

```
python -I lab/logparts.py results/cache/code.log   # a table by context length
grep ^msg_ results/cache/code.log                  # a line a request: prompt tokens, kept, run in s, written in s, finish_reason
awk 'match($0, /; [0-9]+ written in [0-9.]+ s/) { split(substr($0, RSTART + 2, RLENGTH - 2), f, " "); w += f[1]; s += f[4] } END { printf "%d tokens in %.0f s = %.1f tok/s\n", w, s, w / s }' results/cache/code.log
```

(`results/client.md`, "Real sessions of Claude Code on the engine", has the `awk` line.) The log holds counts and
seconds, never what was said.

**llama.cpp on the same file.** Download `llama-b13358-bin-win-vulkan-x64.zip` from llama.cpp's release b13358 on
GitHub (SHA-256 `08af870f7cb0737cbf145788b9729a9685e4712ef1579928b710ee9ca75af2b8`), unpack it into
`tools/llama.cpp/b13358-vulkan`, then run the `llama-bench` lines of the tables above.
