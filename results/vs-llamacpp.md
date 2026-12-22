# Keyhole and llama.cpp on the same PC, the same files and the same prompt (2026-12-05 and 2026-12-16; Keyhole also 2026-12-08 to 2026-12-22)

Both engines on the reference PC (`rig.json`) in one sitting, one run each, on the two models'
files that the app offers first: Qwen4-35B-A3B's UD-IQ4_XS (unsloth's, 32 GB) and
Qwen3.8-Flash-Next's IQ4_NL (102 GB). The prompt is the code prompt (`engine/fixtures/qwen-code-prompt.bin`,
1,354 tokens), and the reply is the most likely token each time (temperature 0). Keyhole is `main` at
`bc029ff`, as the app starts each file; llama.cpp is build b12977 (`1579b0254`), its prebuilt Vulkan
release for Windows (`tools/llama.cpp/b12977-vulkan`, as in `qwen4-35b.md`, "On llama.cpp"), on the
same AMD driver (Vulkan, with cooperative matrices). Keyhole's side was run again for 0.1.3, 0.1.4, 0.1.5 and 0.1.8, with replies
of 3,000 tokens (the next sections); llama.cpp's was not, its build being the same. llama.cpp was given the placements it offers:
its automatic fit, and experts kept on the CPU layer by layer (`-ncmoe`) over a sweep; the table
gives its best of each. llama.cpp's newest build, b13358, was measured on 2026-12-16 on four of unsloth's files (the next
section).

## Keyhole 0.1.24, the release's engine, beside 0.1.23's (2026-12-22)

The engine of the 0.1.24 release's zip (`keyhole-engine.exe`, SHA-256 `434469b2618188d1...`), each Qwen4-35B-A3B file as
that release's app starts it at a context of 32,768 (UD-Q6_K_XL with 17 GB of RAM, the others 16), on the files and inputs
of "Keyhole 0.1.19" below; and release 0.1.23's own engine (`e4e4dd197f5f420e...`) in the same sitting, on two of them. The
app's variables for these files (`app/engine/modes.mjs`) are 0.1.19's. AMD's driver is 32.0.32031.5009, as for 0.1.19's
runs. Rig jobs of up to eight runs, the app closed.

```
E=results/cache/release/target/release/keyhole-engine.exe     # the 0.1.24 zip's engine; 0.1.23's: its own zip's bin/keyhole-engine.exe
H=models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $P --tokens 3000 --ctx 32768 --ram-gb R --head $H --draft 8                                  # writing
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $C/qwen4-35b/wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb R --head $H --draft 8 --batch S   # pieces of S
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $F/qwen-long-16k.bin --tokens 2 --ctx 32768 --ram-gb R --head $H --draft 8                    # 16,384 tokens
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb R --head $H --draft 8                     # 100,000 tokens
env $ENV KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 KEYHOLE_TIMES=1 $E serve $MUX $C/qwen4-35b/warm-wiki-1200.bin --ctx 262144 --ram-gb 14 --head $H --draft 8  # the drawn replies
```

| File | writing, the code reply of 3,000 tokens (experts in VRAM; tokens a pass; the 1,354-token prompt read) | pieces of 150; of 300 | 16,384 tokens (experts in VRAM) | the 100,000-token prompt at 131,072 |
|---|---|---|---|---|
| UD-IQ4_XS | **290.96, 289.01** tok/s (6,386; 4.22; 841.29, 880.75) | 1,248.00, 1,247.29; 1,485.01, 1,483.10 | 2,088.07, 1,996.54 (6,154, 6,155) | **2,126.42, 2,121.68** (5,719, 5,720) |
| UD-Q4_K_XL | **267.65, 268.25** (5,058; 4.69; 989.20, 980.86) | 1,060.88; 1,271.45 | 1,960.06, 1,937.61 (4,897) | **1,952.49** (4,525) |
| UD-Q5_K_M | **227.35, 227.95** (4,601, 4,602; 5.56, 5.57; 733.32, 743.16) | 1,020.34; 1,265.41 | 1,848.21, 1,884.92 (4,456) | **1,847.79** (4,122) |
| UD-Q6_K_XL | **198.36, 198.27** (4,031; 5.19; 867.63, 868.45) | 966.91; 1,211.31 | 1,913.43, 1,911.64 (3,901, 3,900) | **1,807.50** (3,604) |
| the 4-bit-experts file | | | | **1,855.85** (5,247) |

**Against 0.1.23's engine in the same sitting**, tok/s. UD-IQ4_XS in the order 0.1.23, 0.1.24, 0.1.24, 0.1.23 within a job
(the long read in two jobs); UD-Q5_K_M's 0.1.23 one run a cell, after 0.1.24's:

| | UD-IQ4_XS, 0.1.23 | 0.1.24 | the means | UD-Q5_K_M, 0.1.23 | 0.1.24 | |
|---|---|---|---|---|---|---|
| twenty-four drawn replies served, each side | 189.84 | 197.39 | **+4.0%** | | | |
| the code reply, written | 283.81, 283.12 | 290.96, 289.01 | **+2.3%** | 222.27 | 227.35, 227.95 | +2.4%, other texts |
| pieces of 150 | 944.72, 947.43 | 1,248.00, 1,247.29 | **+31.9%** | 856.80 | 1,020.34 | +19.1% |
| pieces of 300 | 1,099.80, 1,099.73 | 1,485.01, 1,483.10 | **+34.9%** | 991.36 | 1,265.41 | +27.6% |
| 16,384 tokens | 1,891.96, 1,794.70 | 2,088.07, 1,996.54 | **+10.8%** | 1,521.38 | 1,848.21, 1,884.92 | +22.7% |
| 100,000 tokens at 131,072 | 1,909.66, 1,900.43 | 2,126.42, 2,121.68 | **+11.5%** | 1,461.00 | 1,847.79 | +26.5% |

UD-IQ4_XS's code reply is one text in all four runs: 711 passes, of 14.55 ms for 14.89. UD-Q5_K_M's three runs are three
texts, of 549 passes on 0.1.23 and 540 and 539 on 0.1.24, and a pass took 24.43 ms for 24.59. The drawn replies are six
general questions with four seeds, thinking on, 800 tokens each, in two jobs (0.1.23 then 0.1.24, and the other order): 2.21
tokens a pass on both engines, and 11.07 ms a pass for 11.57 at the same passes. They gain more than the code reply because
a drawn token and a served one cost the CPU less now, which `run` with the most likely token does not show
([qwen4-35b.md](qwen4-35b.md), "The end of a pass on the CPU").

**The code prompt right after a load waits for the drive.** RAM takes each expert from the drive at its first use, and
half of that read is the wait for them (`KEYHOLE_TIMES=1`: 0.5 to 0.7 of a token's 1.0 to 1.2 ms). Over six runs each on
UD-IQ4_XS, the writing's two and four with two tokens written, 0.1.23 read it at 834.63 to 1,020.24 tok/s, 963.94 on
average, and 0.1.24 at 841.29 to 967.36, 903.77 on average; whether that difference is the drive's or the engine's is not
settled. With every expert in RAM before it (`KEYHOLE_RAM_FILL=1`) 0.1.24 reads it at 1,573.05 and 1,465.74 for 1,393.40
and 1,360.58 (+10.3%).

**Against 0.1.19's table** below, which the README had until this release, on the same driver, with 1.3 to 1.4% fewer
experts in VRAM: written +6.0% on UD-IQ4_XS, +3.0% on UD-Q4_K_XL, +1.0% on UD-Q5_K_M and +1.4% on UD-Q6_K_XL; the pieces of
150 +17 to +43%, of 300 +25 to +53%; the 100,000 tokens +36 to +38%, +19% on the 4-bit-experts file.

**The gates.** This engine printed the hash of record on all nineteen files of Qwen4-35B-A3B's stock weights, a token at a
time and in a batch of 46, and in batches of 8 on UD-IQ4_XS, UD-Q5_K_M, GSQ-RCO Q3_K and IQ3_S (42 runs of `verify --vram-gb 9
--still`), and Flash-Next's `16771c64595339a2` both ways.

**Not checked:** a second run of the reads on the three other files; drawn replies on another file than UD-IQ4_XS;
Flash-Next's speed; llama.cpp again, whose numbers below are b13358's of 2026-12-16 on the older driver; other PCs. The logs
and the scripts that ran them are in `results/cache/release/0.1.24-measure/` (not in git).

## Keyhole 0.1.22's engine beside 0.1.21's, and GSQ-RCO IQ3_S on Keyhole and on llama.cpp (2026-12-21)

Release 0.1.22's engine (built as the release's is, into `results/cache/release/target`) and release 0.1.21's own
`keyhole-engine.exe`, each run as Measure this PC runs a file (`app/bench.mjs`: the file as the app starts it at a context
of 32,768; the code prompt's 1,354 tokens read and 3,000 tokens written, each the most likely; then the long prompt's
16,384 tokens read), a rig job a run. UD-IQ4_XS in the order 0.1.21, 0.1.22, 0.1.22, 0.1.21; then GSQ-RCO IQ3_S, which
0.1.21 does not run, twice on 0.1.22's.

```
U=models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
G=models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
W=results/cache/qwen4-35b/warm-wiki-1200.bin; H=models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
V="KEYHOLE_CTX=32768 KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $V KEYHOLE_RAM_GB=10 $E run $U $W engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 10 --head $H --draft 8   # the writing
env $V KEYHOLE_RAM_GB=10 $E run $U $W engine/fixtures/qwen-long-16k.bin --tokens 2 --ctx 32768 --ram-gb 10 --head $H --draft 8         # the long read
# GSQ-RCO IQ3_S: $G in $U's place, KEYHOLE_RAM_GB=8 and --ram-gb 8
```

| | UD-IQ4_XS, 0.1.21 | UD-IQ4_XS, 0.1.22 | GSQ-RCO IQ3_S, 0.1.22 |
|---|---|---|---|
| written, tok/s (tokens a pass) | 264.43, 259.04 (4.21) | 266.41, 264.89 (4.21) | 328.33, 332.94 (6.26) |
| the code prompt's 1,354 tokens read, tok/s | 960.41, 844.93 | 1,048.43, 882.34 | 1,356.36, 1,398.11 |
| the long prompt's 16,384 tokens read, tok/s | 1,690.09, 1,746.65 | 1,766.38, 1,845.76 | 1,765.65, 1,763.53 |
| experts in VRAM at the load: the writing's, the long read's | 6,423; 6,206 | 6,422; 6,206 | 8,545 and 8,549; 8,282 |

UD-IQ4_XS writes the same reply on both engines (4.21 tokens a pass): the faster of two runs 266.41 for 264.43 tok/s, the
means 265.65 for 261.74 (+1.5%). The long read, the faster of two, is 1,845.76 for 1,746.65 tok/s (+5.7%); the means,
1,806 for 1,718 (+5.1%). The code prompt's read moved more between two runs of one engine (845 to 960, 882 to 1,048) than
between the engines: the faster of two is 1,048 for 960, and no gain is claimed from it. GSQ-RCO IQ3_S writes its own
reply, which the head drafts at 6.26 tokens a pass for UD-IQ4_XS's 4.21: its 333 tok/s is that reply's, not a lighter
kernel's (on one text the two files write within 2% of each other: [quants.md](quants.md), "How far from the 8-bit file,
and how fast, like for like"). Its prompt reads faster as its load holds more experts in VRAM.

**llama.cpp b13358 on GSQ-RCO IQ3_S**, its prebuilt Vulkan build as in the next section, one run a placement:

```
L=tools/llama.cpp/b13358-vulkan
$L/llama-bench.exe -m $G -fitt 1024 -p 1354 -n 250 -r 1
$L/llama-bench.exe -m $G -ngl 99 -ncmoe 8,11,14 -p 1354 -n 250 -r 1
```

| Placement | reading the 1,354-token prompt, tok/s | writing 250 tokens, tok/s |
|---|---|---|
| its automatic fit | 917.82 | 48.64 |
| `-ncmoe 8` | **1,062.48** | **57.78** |
| `-ncmoe 11` | 839.40 | 49.06 |
| `-ncmoe 14` | 743.92 | 43.84 |

Its best was the fewest layers of experts on the CPU that were tried. Keyhole 0.1.22 on the same file and PC: 332.94 /
57.78 = **5.8x** written, and 1,398.11 / 1,062.48 = 1.3x on the prompt's read. As in the sections below, Keyhole's writing
is its own reply of 3,000 tokens after the prompt with its drafting head, and `llama-bench`'s is from an empty context
without drafting, which is llama.cpp's best writing here: its server's drafting wrote slower on UD-IQ4_XS ("Its server's
drafting", below).

**Not checked:** more than two runs a cell, and one for llama.cpp; llama.cpp with fewer than 8 layers of experts on the
CPU, which may write faster; llama.cpp's server and its drafting on this file; a long read or a tool's pieces on llama.cpp
for this file; any other GSQ-RCO build on llama.cpp.

## llama.cpp b13358 (2026-12-16)

llama.cpp build b13358 (`08c00f2be`), the newest on this day, its prebuilt Vulkan build for Windows
(`tools/llama.cpp/b13358-vulkan`); its latest release marked stable, v1.1.1, is b12977, the build of the sections below. The
AMD driver of the day, Vulkan with cooperative matrices (`KHR_coopmat`), llama.cpp's CPU code for Zen 4 and its default of 8
threads. Four of unsloth's Qwen4-35B-A3B files and Flash-Next's IQ4_NL, one run a cell, as in "The sitting of 2026-12-05",
the same day as "Keyhole 0.1.15" below. `llama-bench` times the prompt (`pp`) and the writing (`tg`) as separate tests, the
writing from an empty context.

```
L=tools/llama.cpp/b13358-vulkan
# each Qwen4-35B-A3B file (MUX): its automatic fit, then experts on the CPU for some layers, three placements a rig job
$L/llama-bench.exe -m MUX -fitt 1024 -p 1354 -n 250 -r 1
$L/llama-bench.exe -m MUX -ngl 99 -ncmoe A,B,C -p 1354 -n 250 -r 1
# a tool's result in pieces of 150 and of 300, at the file's best placement for the prompt (one rig job a file)
$L/llama-bench.exe -m MUX PLACEMENT -p 1200 -n 0 -b 150 -ub 150 -r 1
$L/llama-bench.exe -m MUX PLACEMENT -p 1200 -n 0 -b 300 -ub 300 -r 1
# the long read, UD-IQ4_XS only (a long rig job)
$L/llama-bench.exe -m MUX -ngl 99 -ncmoe 16 -p 100000 -n 0 -r 1 --no-warmup
# Qwen3.8-Flash-Next, IQ4_NL (a long rig job each)
$L/llama-bench.exe -m MFLASH -fitt 1024 -p 1354 -n 0 -r 1 --no-warmup
$L/llama-bench.exe -m MFLASH -fitt 1024 -p 0 -n 128 -r 1 --no-warmup
$L/llama-bench.exe -m MFLASH -ngl 99 -ncmoe 48 -p 0 -n 64 -r 1 --no-warmup
```

### The numbers

| File | writing 250 tokens, its best | reading the 1,354-token prompt, its best | a tool's result in pieces of 150, 300 | the 100,000-token prompt |
|---|---|---|---|---|
| UD-IQ4_XS | **54.98** tok/s (`-ncmoe 14`); b12977 45.53 (`-ncmoe 18`) | **622.92** (`-ncmoe 16`); b12977 674.49 (its fit) | 258.01, 420.26 (`-ncmoe 16`) | **196.76** (`-ncmoe 16`) |
| UD-Q4_K_XL | **43.94** (`-ncmoe 20`) | **530.44** (its fit) | 279.52, 442.11 (its fit) | not run |
| UD-Q5_K_M | **36.76** (`-ncmoe 22`) | **381.12** (`-ncmoe 24`) | 176.37, 297.07 (`-ncmoe 24`) | not run |
| UD-Q6_K_XL | **34.34** (`-ncmoe 24`) | **238.81** (`-ncmoe 24`) | 139.24, 166.26 (`-ncmoe 24`) | not run |

**Against Keyhole 0.1.15** (the next section, the same day; Keyhole's writing is the code reply of 3,000 tokens after the
prompt, with its drafting head, the better of two runs; its pieces follow a warm-up prompt; its long read is at a context of
131,072):

| File | writing | pieces of 150 | pieces of 300 | the 100,000-token prompt |
|---|---|---|---|---|
| UD-IQ4_XS | 252.61 / 54.98 = **4.6x** | 668.73 / 258.01 = **2.6x** | 832.06 / 420.26 = **2.0x** | 1,445.45 / 196.76 = **7.3x** |
| UD-Q4_K_XL | 249.84 / 43.94 = **5.7x** | 817.92 / 279.52 = **2.9x** | 917.10 / 442.11 = **2.1x** | |
| UD-Q5_K_M | 221.56 / 36.76 = **6.0x** | 790.28 / 176.37 = **4.5x** | 903.00 / 297.07 = **3.0x** | |
| UD-Q6_K_XL | 193.72 / 34.34 = **5.6x** | 810.23 / 139.24 = **5.8x** | 929.20 / 166.26 = **5.6x** | |

The Keyhole 0.1.15 section has no 1,354-token prompt read of these files, so the prompt has no ratio here. The long reads of
UD-Q4_K_XL, UD-Q5_K_M and UD-Q6_K_XL were not run this time; UD-IQ4_XS's took 508 s, and its placement was the prompt's
best at 1,354 tokens, not swept at 100,000. The README's table divides Keyhole 0.1.24's numbers of 2026-12-22 ("Keyhole
0.1.24", above) by these, which ran on the AMD driver before the one 0.1.24's runs had: 290.96 / 54.98 = 5.3x, 268.25 /
43.94 = 6.1x, 227.95 / 36.76 = 6.2x and 198.36 / 34.34 = 5.8x written, 2.9x (UD-Q4_K_XL's pieces of 300) to 7.3x
(UD-Q6_K_XL's) on the pieces, and 2,126.42 / 196.76 = 10.8x on the long read. Until that release it divided 0.1.19's: 5.0x,
5.9x, 6.1x and 5.7x written, 2.2x to 5.9x on the pieces, 7.9x on the long read (9.4x with 0.1.21's).

### Every placement

The prompt (`pp1354`) and the writing (`tg250`) in tok/s, in the order of the placements, not the order run. "Its fit" is
`-fitt 1024`; at a context of 2,048, `llama-fit-params` gives it as every layer on the GPU with the experts of the last
layers on the CPU: of layers 29 to 39 and two of layer 28's three matrices for UD-IQ4_XS, 25 to 39 and all of 24 for
UD-Q4_K_XL, 21 to 39 and layer 20's down matrix for UD-Q5_K_M, 18 to 39 for UD-Q6_K_XL. (Its list names layer 40 too, the
next-token layer these files carry, which llama.cpp does not load without its drafting.) `-ncmoe N` keeps the experts of
the first N layers on the CPU.

| UD-IQ4_XS | the prompt | written | b12977, the prompt | b12977, written |
|---|---|---|---|---|
| its fit | 280.26 | 38.05 | **674.49** | 28.74 |
| `-ngl 99 -ncmoe 12` | 247.14 | 51.57 | | |
| `-ncmoe 14` | 230.17 | **54.98** | 535.99 | 38.27 |
| `-ncmoe 16` | **622.92** | 53.21 | | |
| `-ncmoe 18` | 555.22 | 48.52 | 470.17 | **45.53** |
| `-ncmoe 20` | 541.92 | 47.72 | | |
| `-ncmoe 22` | 415.91 | 43.84 | 472.53 | 39.77 |

| UD-Q4_K_XL | the prompt | written |
|---|---|---|
| its fit | **530.44** | 21.94 |
| `-ngl 99 -ncmoe 16` | 176.74 | 35.31 |
| `-ncmoe 18` | 181.20 | 36.69 |
| `-ncmoe 20` | 172.65 | **43.94** |
| `-ncmoe 22` | 443.04 | 41.95 |
| `-ncmoe 24` | 399.97 | 38.72 |
| `-ncmoe 26` | 434.03 | 37.70 |

| UD-Q5_K_M | the prompt | written |
|---|---|---|
| its fit | 162.14 | 19.97 |
| `-ngl 99 -ncmoe 20` | 143.97 | 36.10 |
| `-ncmoe 22` | 333.21 | **36.76** |
| `-ncmoe 24` | **381.12** | 35.45 |
| `-ncmoe 26` | 334.27 | 33.54 |
| `-ncmoe 28` | 311.00 | 32.55 |

| UD-Q6_K_XL | the prompt | written |
|---|---|---|
| its fit | 135.79 | 14.49 |
| `-ngl 99 -ncmoe 20` | 115.13 | 28.76 |
| `-ncmoe 22` | 104.36 | 27.94 |
| `-ncmoe 24` | **238.81** | **34.34** |
| `-ncmoe 26` | 211.98 | 32.71 |
| `-ncmoe 28` | 214.10 | 30.79 |
| `-ncmoe 32` | 177.98 | 28.76 |

Against b12977 on UD-IQ4_XS, the best writing is 20.8% faster (54.98 for 45.53), at a placement with four fewer layers'
experts on the CPU, and the best prompt 7.6% slower (622.92 for 674.49); the automatic fit reads the prompt at 280.26, 58%
below b12977's fit, and writes 32% faster than it. On each file, one or two layers fewer on the CPU than the prompt's best
placement, the prompt reads at a third to a half of its best (UD-IQ4_XS at `-ncmoe 14`, UD-Q4_K_XL at 20, UD-Q5_K_M at 20,
UD-Q6_K_XL at 22), while the writing there is at or near its best: a placement that writes fastest reads a prompt slowly. That
the card's memory then spills into system memory (Windows lends a card system memory, read over PCIe) is a guess; it was not
looked into. The automatic fit of UD-Q5_K_M and UD-Q6_K_XL wrote at 19.97 and 14.49 tok/s, half of their `-ncmoe`
placements; why was not looked into either. UD-Q6_K_XL's file (48.62 GiB) is larger than the PC's 32 GB of RAM; whether
its CPU part was read from the drive during the runs was not checked.

### Qwen3.8-Flash-Next

| llama.cpp, Flash-Next IQ4_NL | b13358 | b12977 | Keyhole 0.1.15 / b13358 |
|---|---|---|---|
| `-fitt 1024`, the prompt of 1,354 tokens | 17.58 tok/s | 21.52 | 196.03 to 197.83 / 17.58 = **11.2 to 11.3x** |
| `-fitt 1024`, 128 tokens written | 4.61 | 4.32 | |
| `-ngl 99 -ncmoe 48` (every expert on the CPU), 64 tokens written | **5.36** | 5.28 | never waiting 52.25 / 5.36 = **9.7x**; exact 29.58 / 5.36 = **5.5x** |

The prompt read 18.3% slower than b12977's, the writing 6.7% and 1.5% faster. The drive's rate was not measured with these
runs.

### Its server's drafting

`llama-bench` does not draft; its server does. UD-IQ4_XS at its best writing placement, the code prompt's tokens sent once
to `/completion` (`{"prompt": [the 1,354 tokens], "n_predict": 250, "temperature": 0, "cache_prompt": false}`), a rig job
each, the drafting at the server's defaults (3 tokens drafted at most):

```
$L/llama-server.exe -m MUX -ngl 99 -ncmoe 14 -c 4096 -np 1 --port 8097
$L/llama-server.exe -m MUX -ngl 99 -ncmoe 14 -c 4096 -np 1 --port 8097 -md $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf -ngld 99 --spec-type draft-mtp
$L/llama-server.exe -m MUX -ngl 99 -ncmoe 14 -c 4096 -np 1 --port 8097 -md $MAIN/models/Qwen4-35B-A3B-GGUF/dflash-Qwen4-35B-A3B-Q4_K_M.gguf -ngld 99 --spec-type draft-dflash
```

| llama-server, UD-IQ4_XS, `-ncmoe 14` | the prompt, tok/s | written, tok/s | drafts kept |
|---|---|---|---|
| without a draft | 216.83 | **46.12** | |
| the 4-bit drafting head (`draft-mtp`) | 289.39 | 34.47 | 168 of 242 |
| the DFlash draft (`draft-dflash`; the server took it as `draft-dflash2`, block size 8) | 155.69 | 38.13 | 146 of 305 |

Neither draft writes faster than the server without one, nor than `llama-bench`'s 54.98, which stays llama.cpp's best
writing here. b12977's server at `-ncmoe 18` wrote 43.86 without a draft and 32.43 with the 4-bit head. Without a draft the
server writes after the 1,354-token prompt, where `llama-bench` writes from an empty context: 46.12 against 54.98 at the same
placement. The two drafted replies part from the undrafted one at the same place, the 185th character, and agree with each
other over the 600 characters kept. Before loading the DFlash draft the server logged that the draft's memory could not be
measured and that it fitted without it.

## Keyhole 0.1.19, the release's engine (2026-12-18)

The engine of the 0.1.19 release's zip (`keyhole-engine.exe`, SHA-256 `bb2491bb842ad579...`), each Qwen4-35B-A3B file
as that release's app starts it at a context of 32,768 (UD-Q6_K_XL with 17 GB of RAM, the others 16), on the same four
of unsloth's files and the 4-bit-experts file as "Keyhole 0.1.15" below, with its commands and inputs. Since 0.1.15 the
engine computes the VRAM experts' products, a written token's reads and a prompt's reads in kernels of shapes chosen for
the card's maker (its log names them: on this card gate and up in IQ4_XS `32x1g32`, down in Q4_K `16x2`, and the
`KEYHOLE_READ_SHAPES` and `KEYHOLE_STEP_SHAPES` lists). The app's variables for these files (`app/engine/modes.mjs`,
which "Measure this PC", `app/bench.mjs`, uses too) are 0.1.15's and one more, `KEYHOLE_SAMPLING=model`, which only the
server reads: `run` writes the most likely token with or without it. The card's driver is AMD's 32.0.32031.5009
(`Get-CimInstance Win32_VideoController`), installed by Windows on 2026-12-17; 0.1.15's runs and llama.cpp's of
2026-12-16 ran on 32.0.32029.2010. One run a cell, the writing twice, in rig jobs of up to four runs (a job a file for
the writing and the pieces, a job each for the long reads); where a file has two, both are given in the order run.

```
E=results/cache/release/target/release/keyhole-engine.exe     # the 0.1.19 zip's engine
H=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $P --tokens 3000 --ctx 32768 --ram-gb R --head $H --draft 8                                  # writing
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $C/qwen4-35b/wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb R --head $H --draft 8 --batch S   # pieces of S
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb R --head $H --draft 8                     # the long read
```

| File | writing, the code reply of 3,000 tokens (experts in VRAM; tokens a pass; the 1,354-token prompt read) | a tool's result in pieces of 150, 300 | the 100,000-token prompt at 131,072 |
|---|---|---|---|
| UD-IQ4_XS | **274.42, 274.19** tok/s (6,471, 6,479; 4.22, 4.21; 926.74, 957.57) | 869.95, 973.54 | **1,545.37** (5,817) |
| UD-Q4_K_XL | **259.78, 260.51** (5,132, 5,126; 4.69, 4.69; 933.27, 901.79) | 867.87, 993.27 | **1,437.56** (4,601) |
| UD-Q5_K_M | **225.33, 225.73** (4,667, 4,669; 5.57, 5.57; 800.46, 793.47) | 834.47, 963.20 | **1,338.73** (4,194) |
| UD-Q6_K_XL | **195.54, 194.97** (4,089, 4,089; 5.20, 5.20; 672.63, 653.65) | 824.87, 970.76 | **1,323.41** (3,660) |
| the 4-bit-experts file | | | **1,561.80** (5,360) |

**Against 0.1.15's table**, below, of 2026-12-16, the faster writing run of each file and every other cell:

| File | writing | pieces of 150 | pieces of 300 | the 100,000-token prompt | the reply's text |
|---|---|---|---|---|---|
| UD-IQ4_XS | 252.61 to 274.42, **+8.6%** | 668.73 to 869.95, +30.1% | 832.06 to 973.54, +17.0% | 1,445.45 to 1,545.37, +6.9% | 0.1.15's in the second run; the first parts from it at the 2,277th token |
| UD-Q4_K_XL | 249.84 to 260.51, **+4.3%** | 817.92 to 867.87, +6.1% | 917.10 to 993.27, +8.3% | 1,371.54 to 1,437.56, +4.8% | 0.1.15's, the same 639 passes |
| UD-Q5_K_M | 221.56 to 225.73, **+1.9%** | 790.28 to 834.47, +5.6% | 903.00 to 963.20, +6.7% | 1,315.23 to 1,338.73, +1.8% | another, from the 304th token (539 passes for 526) |
| UD-Q6_K_XL | 193.72 to 195.54, **+0.9%** | 810.23 to 824.87, +1.8% | 929.20 to 970.76, +4.5% | 1,274.13 to 1,323.41, +3.9% | 0.1.15's, the same 577 passes |
| the 4-bit-experts file | | | | 1,479.97 to 1,561.80, +5.5% | |

That table compares two days. Every load of this sitting held 2.3 to 3.3% more experts in VRAM than 0.1.15's did (6,471
for 6,306 on UD-IQ4_XS's writing, 5,817 for 5,641 on its long read), because the engine found more of the card free: a
VRAM budget of 15.67 to 15.69 GB in every log, where 0.1.15's logs give 15.37. What else used the card on either day was
not looked at. So 0.1.15's engine was run again in this sitting, `results/cache/release/Keyhole-0.1.15/bin/keyhole-engine.exe`
with the same variables (it does not read `KEYHOLE_SAMPLING`), in two rig jobs of four writing runs, 0.1.15 first and
last:

| Same sitting, the code reply, in the order run | 0.1.15 | 0.1.19 | 0.1.19 | 0.1.15 | 0.1.19 against 0.1.15, the means |
|---|---|---|---|---|---|
| UD-IQ4_XS | 248.85 (6,475) | 269.57 (6,479) | 274.30 (6,470) | 248.84 (6,472) | **+9.3%** |
| UD-Q5_K_M | 213.50 (4,668) | 221.53 (4,672) | 220.69 (4,672) | 214.25 (4,664) | **+3.4%** |

On the same day and driver 0.1.15's engine wrote UD-IQ4_XS's reply at 248.8, 1.5% under its 252.61 of 2026-12-16 with
169 more experts in VRAM, and UD-Q5_K_M's at 213.5 to 214.3, 3.4% under its 221.56: so the table above, day against day,
gives 0.1.19 less than it gains here. Why 0.1.15's engine writes slower on this day was not looked into; the driver is
one difference, what else used the card another.

**The texts.** The writing is the most likely token each time. Which experts VRAM holds decides where a product is
computed, and so its last bits ("Keyhole 0.1.15" below, on UD-Q5_K_M; the gates pin the experts in place). In this
sitting UD-IQ4_XS's reply came out as 0.1.15's text (713 passes) in the loads with 6,472 to 6,479 experts in VRAM, 0.1.15's
engine's included, and as a text that parts from it at the 2,277th of 3,000 tokens (711 passes) in the two loads of 0.1.19
with 6,470 and 6,471. UD-Q5_K_M's reply was one text in all six runs, both engines' (539 passes, 5.57 tokens a pass): it
parts at the 304th token from 0.1.15's text of 2026-12-16 (526 passes, 5.70) and from 0.1.14's (540 passes, 5.56). So on
UD-Q5_K_M the text follows the day's load, not the release, and the other text takes more passes: a pass took 24.66 ms
here and 25.74 ms on 2026-12-16, 4.2% less, where the reply took 1.9% less time. The UD-Q4_K_XL and UD-Q6_K_XL replies
are 0.1.15's, token for token. The pieces' and the long reads' tokens written are 0.1.15's on every file.

Not checked here: the gates on this driver with 0.1.19's engine (`CONTRIBUTING.md` gives the newer driver's hashes, which
unsloth's files kept); drawn replies; a context of 262,144; the prompt read in a writing run against 0.1.15's (it varies by
up to 6.7% between runs of one engine on one file here, 782.00 and 732.87 on UD-Q5_K_M); Qwen3.8-Flash-Next, whose numbers below are
0.1.15's; llama.cpp, whose numbers above are b13358's of 2026-12-16, on the older driver. The logs and the script that
ran them are in `results/cache/readme-0119/` (not in git).

## Keyhole 0.1.15, the release's engine (2026-12-16)

The 0.1.15 release's engine, built as `app/release/pack.mjs` says, each file as the app starts it at a context of
32,768 (UD-Q6_K_XL with 17 GB of RAM, the others 16). The app's variables for the exact Qwen4-35B-A3B files are 0.1.12's
with two changes: the drafting head's list of tokens is 32,768 long (`KEYHOLE_HEAD_LIST`, 65,536 before) and takes in up
to 4,096 more, tokens the context holds (`KEYHOLE_HEAD_SEEN`, new in this release); `KEYHOLE_PARK` is set as well, which
only the server reads. The 100,000-token reads ran with the same variables and the head. One run a cell, in rig jobs of up
to five runs; where a file has two, both are given in the order run.

```
E=results/cache/release/target/release/keyhole-engine.exe
H=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $P --tokens 3000 --ctx 32768 --ram-gb R --head $H --draft 8                                  # writing
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $C/qwen4-35b/wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb R --head $H --draft 8 --batch S   # pieces of S
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin p100k.bin --tokens 2 --ctx 131072 --ram-gb R --head $H --draft 8                             # the long read
```

| File | writing, the code reply of 3,000 tokens | a tool's result in pieces of 150, 300 | the 100,000-token prompt at 131,072 |
|---|---|---|---|
| UD-IQ4_XS | **251.19, 252.61** tok/s (6,305 and 6,306 experts in VRAM) | 668.73, 832.06 | **1,445.45** (5,641) |
| UD-Q4_K_XL | **240.37, 249.84** (4,984; 5,013) | 817.92, 917.10 | **1,371.54** (4,460) |
| UD-Q5_K_M | **220.37, 221.56** (4,540; 4,541) | 790.28, 903.00 | **1,315.23** (4,064) |
| UD-Q6_K_XL | **190.43, 193.72** (3,976; 3,996) | 810.23, 929.20 | **1,274.13** (3,551) |
| the 4-bit-experts file | | | **1,479.97** (5,188) |

**Against 0.1.14's release engine**, run with 0.1.14's variables (`KEYHOLE_HEAD_LIST=65536`, no `KEYHOLE_HEAD_SEEN`) in
the same rig jobs, writing the code reply. UD-IQ4_XS, 0.1.14 first in one job and the order mirrored in the next: 249.03
and 248.32 tok/s on 0.1.14, 251.19 and 252.61 here, 1.3% more on average, the same text, at the same 4.20 to 4.22 tokens
a pass, with 19 and 20 more experts in VRAM (6,305 and 6,306 for 6,286): the head's output matrix over the shorter list
takes 42.5 MB for 75.5. UD-Q4_K_XL 247.83 on 0.1.14 then 249.84 here (4,996 and 5,013 experts), UD-Q6_K_XL 193.72 here
then 191.92 on 0.1.14 (3,996 and 3,984), one pair each, the same text in each pair. UD-Q4_K_XL's first run here, 240.37
tok/s, wrote the same text in the same 639 passes as its second with 29 fewer experts in VRAM; why it took 4% longer was
not looked into.

On UD-Q5_K_M, 0.1.14's engine wrote 211.20 tok/s (4,526 experts in VRAM, 540 passes) and this one 220.37 and 221.56
(4,540 and 4,541; 526 passes), but another text from the reply's 1,022nd token on. This engine with 0.1.14's variables
wrote 0.1.14's text, to the token, at 212.82 tok/s with 4,526 experts in VRAM: the engine computes what 0.1.14's did, and
what differs is which experts VRAM holds, which changes where a product is computed and so its last bits (the gates'
hashes with experts moving differ from those of a pinned hot set); the reply's margin where the two texts part was not
looked at. So a part of UD-Q5_K_M's 4.6% is the other text's longer passes (5.70 tokens a pass for 5.56), not a pass's
speed.

Against 0.1.12's table, which is of another day: the pieces and the long reads within 1.4%, the writing from 2.8% less
(UD-Q4_K_XL's first run) to 1.6% more. The writing runs and the long reads loaded 2.2 to 2.8% fewer experts in VRAM than
then, 0.1.14's engine as few in this sitting (6,286 on UD-IQ4_XS for 0.1.12's 6,469, with the same variables), at a VRAM budget of 15.37 GB; why
was not looked into.

**Qwen3.8-Flash-Next** (IQ4_NL, 102 GB), as the app starts it, the code prompt and 3,000 tokens with the head, a rig job
each:

```
env KEYHOLE_SPARE_GB=0.6 KEYHOLE_MMA=0 $E run $MFLASH $WARMQ $P --tokens 3000 --ctx 32768 --ram-gb 24 [--no-wait 0] --head $HEAD
```

| Run, in the order run | loaded | the prompt | written |
|---|---|---|---|
| 0.1.15, never waiting | 2,325 experts in VRAM; the drive 5.50 GB/s | 196.03 tok/s | 3,000 in 57.4 s = **52.25** tok/s |
| 0.1.15, exact | 2,155; 5.52 | 197.50 | 3,000 in 110.9 s = 27.05 |
| 0.1.14, exact | 2,154; 5.51 | 198.15 | 3,000 in 101.3 s = 29.61 |
| 0.1.15, exact | 2,154; 5.28 | 197.83 | 3,000 in 101.4 s = **29.58** |

The three exact runs wrote the same text with the same picks and moves (46.8 picks a token read from the drive, 5,998
experts moved into VRAM, 745 passes); the drive's part of a token was 23.2 ms in the first and 20.0 in the other two. So
0.1.15 writes as 0.1.14 does, and the first run waited longer for the drive. All four are below the README's rows, 0.1.3's
of 2026-12-08 (61.47 never waiting, 36.00 exact, the prompt read at 213.25 tok/s): those ran hours after the file was
written anew, when the drive read it at 6.21 GB/s, and left the engine's own 0.5 GB of VRAM free (2,534 experts in VRAM),
where the app leaves 0.6 GB since 0.1.4. The same evening 0.1.4's engine wrote 31.69 exact on this command ("Keyhole 0.1.4", below), with
these same 5,998 moves and 745 passes and the drive's part 17.5 ms a token in its log, the load at 5.68 GB/s; never
waiting, that evening's runs gave 53.28 to 69.60, and this sitting's 52.25 is 2% under the lowest. The drive on the
file's experts just after these runs (`ssdprobe $MFLASH --secs 3 raw8 raw16 raw8`): 8 reads in flight of one matrix
(0.92 MB) 4.23 GB/s (its seconds 1.65, 5.23, 5.80), 16 in flight 5.91, 8 again 5.83: above the aged file's 3.61 of
2026-11-29 and below a fresh copy's 6.6 ([qwen-read.md](qwen-read.md), "The drive by read size"). The file was not
written anew for these runs.

The release's engine printed the gates' hashes (`CONTRIBUTING.md`, "The gates", and [quants.md](quants.md), "The gate"):
Flash-Next `f6619eb5c28cdb77` a token at a time, in runs of 2 to 8 and as a batch of 46 (all 2,208 picks, KL 1.3e-9),
`17824bbef4fa73ec` with experts moving, `af0aea7703ac6ea4` with every piece trading, the budget of 8 `0887f49479e0968f`
(also as a batch of 49), `back` "the same bits at 9 of 9 rows" `2ccb92608d152a86` and at `--vram-gb 5`, with the head
and without, `44fb1d4e934ae8fc`; Qwen4-35B-A3B's 8-bit file `c01cb1a95f03ab1d`, the 4-bit-experts file
`7b1ae35bde8da98a` and moving `8186ed5c33755dce`; UD-IQ4_XS `ccedd55e2892fec9`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_M
`60a33d67c58763ac`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d`, the
8-bit, 4-bit-experts and unsloth's files each also as a batch of 46, all 1,840 picks; with every piece trading
(`--batch 46 --trades 0`) UD-Q5_K_M `ecc2dbba54576305` and UD-IQ4_XS `4f2f1d4867e48014`. One expert of Flash-Next 8.07e-7
of the largest output from the lab's, where `CONTRIBUTING.md` gives 7.85e-7 of record (0.1.14's engine, and this one with
`KEYHOLE_SIMD=avx2`, print 8.07e-7 too); of UD-Q4_K_M 7.15e-7, 7.71e-7 and 7.86e-7 at layers 5, 20 and 35. `tokcheck` 329
of 329, `servecheck` 27 of 27. The unit tests: every line 0 failed (248 and 2 passed, 1 ignored); the tests named
`kquant` with each fixture 15 passed (384 and 336 rows, the same bits as the reference); `kbench rewrites` "the same
bits"; `lab/qwen4.py selfcheck` passes; `node app/tests/claude-tools.mjs` ok.

Not checked here: drawn replies, a context of 262,144, a scripted agent session (`lab/session.py`), the drafting head's
own gate (`engine mtp`), Flash-Next's 8-bit file.

## Keyhole 0.1.12, the release's engine (2026-12-14)

The 0.1.12 release's engine, built as `app/release/pack.mjs` says, each file as the app starts it at a context of
32,768 (UD-Q6_K_XL with 17 GB of RAM, the others 16): the commands of "Keyhole 0.1.8" below, with
`E=results/cache/release/target/release/keyhole-engine.exe`. One run a file. The 100,000-token reads are of the same
night's build before the release's last two engine commits (`KEYHOLE_BALANCE_PRICES`, unset, and no loan of VRAM's
experts to a CPU without AVX-512), which leave this PC's runs to the bit, each against 0.1.11's engine in the same
sitting ([qwen-read.md](qwen-read.md), "The README's reads on the mended build").

| File | writing, the code reply of 3,000 tokens | a tool's result in pieces of 150, 300 | the 100,000-token prompt at 131,072 |
|---|---|---|---|
| UD-IQ4_XS | **249.84** tok/s (6,469 experts in VRAM) | 669.48, 829.78 | **1,448.18** (5,797) |
| UD-Q4_K_XL | **247.23** (5,124) | 822.31, 930.03 | **1,373.43** (4,585) |
| UD-Q5_K_M | **218.03** (4,661) | 790.92, 900.10 | **1,316.42** (4,179) |
| UD-Q6_K_XL | **194.31** (4,084) | 811.73, 926.28 | **1,281.63** (3,654) |
| the 4-bit-experts file | | | **1,494.23** (5,339) |

Against 0.1.11: writing as before on UD-IQ4_XS, UD-Q4_K_XL and UD-Q6_K_XL; on UD-Q5_K_M the reply is another text from
its 303rd token on (the prompt's last bits moved by the read rules, at a near tie), 543 passes for 527, each as fast
(25.0 ms for 25.2; 0.1.11's engine in the same sitting 225.08 and 222.07 tok/s, this one 219.80 and 216.61, with
`--trades 256` 220.23 and 219.65). A tool's result in pieces of 300 2.6 to 25% faster: such a piece trades nothing
now where RAM holds every expert VRAM lacks. The long reads as before.

The release's engine printed the gates' hashes: UD-IQ4_XS `ccedd55e2892fec9`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_M
`60a33d67c58763ac`, each also as a batch of 46; with every piece trading (`--batch 46 --trades 0`) UD-Q5_K_M
`ecc2dbba54576305`, UD-IQ4_XS `4f2f1d4867e48014`; the 4-bit-experts file `7b1ae35bde8da98a` and moving
`8186ed5c33755dce`; Flash-Next `f6619eb5c28cdb77`; `tokcheck` 329 of 329, `servecheck` 27 of 27.

## Keyhole 0.1.11, the release's engine (2026-12-13)

The 0.1.11 release's engine, built as `app/release/pack.mjs` says, each file as the app starts it at a context of
32,768 (UD-Q6_K_XL with 17 GB of RAM, the others 16): the commands of "Keyhole 0.1.8" below, with
`E=results/cache/release/target/release/keyhole-engine.exe`. One run a file; the long reads a rig job each.

| File | writing, the code reply of 3,000 tokens | a tool's result in pieces of 150, 300 | the 100,000-token prompt at 131,072 |
|---|---|---|---|
| UD-IQ4_XS | **247.57** tok/s (6,380 experts in VRAM) | 652.93 to 663.40, 802.09 to 802.74 | **1,443.74** (5,704) |
| UD-Q4_K_XL | **246.43** (5,048) | 819.30, 851.78 | **1,366.25** (4,513) |
| UD-Q5_K_M | **227.46** (4,588) | 783.51, 778.41 | **1,306.91** (4,109) |
| UD-Q6_K_XL | **192.92** (4,024) | 808.28 to 810.98, 775.13 to 779.82 | **1,274.74** (3,593) |
| the 4-bit-experts file | | | **1,469.04** (5,249) |

Against 0.1.8 (below): writing as before on UD-IQ4_XS and UD-Q4_K_XL, UD-Q6_K_XL 2.5% more; a tool's result as before;
the long reads 11 to 13% faster (0.1.10's delta rule by chunks and even pieces, 0.1.11's moves packed on the copy
engine's thread and, on the K-quant files, the balance with Q6_K laid out from RAM). The engine first built for the
release read UD-Q6_K_XL's pieces of 300 at 669.45 and 671.64 tok/s for the engine before's 779.85 and 778.08: its
moves' packing thread made a short piece's GPU wait ([qwen-read.md](qwen-read.md), "A long piece's moves packed on
the copy engine's thread"); the release packs a short piece's moves on the main thread, and the table is its.

The release's engine printed the gates' hashes: UD-IQ4_XS `ccedd55e2892fec9`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_M
`60a33d67c58763ac`, each also as a batch of 46; the 4-bit-experts file `7b1ae35bde8da98a` and moving
`8186ed5c33755dce`; Flash-Next `f6619eb5c28cdb77`; `tokcheck` 329 of 329, `servecheck` 27 of 27.

## Keyhole 0.1.8, three of unsloth's files (2026-12-11)

The 0.1.7 release's engine (the zip's `bin/keyhole-engine.exe`) and 0.1.8's code (`main` at `044ba00`, the version
number aside; the release's own build is checked against it below), copied into one folder, each
file as the app starts it at a context of 32,768 (UD-Q6_K_XL with 17 GB of RAM, the others 16), with
`KEYHOLE_REJECT=1` as `main`'s app sets it for the exact words (it changes nothing where the most likely token is
written; 0.1.7's engine does not read it). Runs in turn in each rig job, the order mirrored where an engine ran twice;
llama.cpp was not run again. What `main` changed since 0.1.7 that these runs reach: a prompt's piece of 64 to 511
positions computes its VRAM experts by expert, with a step's bits ([qwen-read.md](qwen-read.md), "A short piece's
experts by expert, with a step's bits"); a written pass and a piece of 512 positions or more compute as before.

```
E=results/cache/lead/bench/{old,new}.exe       # 0.1.7's release engine, main's
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1"
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $P --tokens 3000 --ctx 32768 --ram-gb R --head $H --draft 8                            # writing
env $ENV $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin $C/qwen4-35b/wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb R --head $H --draft 8 --batch S   # reads in pieces of S
KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share   $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin p100k.bin --tokens 2 --ctx 131072 --ram-gb R --head $H
```

**Writing**, the code prompt's 3,000-token reply, the most likely token, tok/s; every pair wrote the same text:

| File | 0.1.7 | `main` |
|---|---|---|
| UD-IQ4_XS (6,216 to 6,220 experts in VRAM) | 250.01, 249.32 | **249.40, 249.32** |
| UD-Q4_K_XL (4,874; 4,895) | 239.12 | **244.56** |
| UD-Q6_K_XL (3,919) | 186.56 | **188.15** |

UD-Q4_K_XL's and UD-Q6_K_XL's are one run each, 0.1.7's first in its job; nothing a written pass computes changed.

**A tool's result**, the first 1,200 tokens of the wiki text read in pieces of 150 and of 300 tokens (each as two
halves, as a prompt goes), tok/s; every pair wrote the same 32 tokens after it:

| File | pieces of 150: 0.1.7 | `main` | pieces of 300: 0.1.7 | `main` |
|---|---|---|---|---|
| UD-IQ4_XS | 558.09 | **669.40** (+20%) | 521.05 | **818.39** (+57%) |
| UD-Q4_K_XL | 651.62 | **827.90** (+27%) | 639.86 | **865.48** (+35%) |
| UD-Q6_K_XL | 634.56 | **814.14** (+28%) | 592.91 | **788.45** (+33%) |

**A long read**, the 100,000-token prompt at a context of 131,072, as a long prompt goes (pairs of pieces of up to 1,024, by expert before and after):
UD-IQ4_XS 1,270.32 tok/s on 0.1.7 and **1,276.57** on `main` (5,556 and 5,554 experts in VRAM); on `main`
UD-Q4_K_XL **1,230.12** (4,385) and UD-Q6_K_XL **1,158.04** (3,494). One rig job each.

**A scripted agent session** (`lab/session.py session` at temperature 0: eight requests, each adding a tool's result to
the conversation, served by each engine, every reply's stream checked): the same replies on both engines, 0 faults.
UD-IQ4_XS 9.3 s (reading 4.7, writing 4.5) on 0.1.7 and 9.2 s (4.5, 4.5) on `main`; UD-Q6_K_XL 15.1 s (6.1, 8.9) on both.
Of its eight reads only one falls in the new range: 153 tokens, read in 0.30 s and 0.25 s on UD-IQ4_XS, 0.28 and 0.26 on
UD-Q6_K_XL. Its reads of 630 tokens and more were long pieces before.

**The release's own engine** (built as `app/release/pack.mjs` says, with the version 0.1.8) printed the gates' hashes:
UD-IQ4_XS `ccedd55e2892fec9` and UD-Q4_K_M `60a33d67c58763ac` as a batch of 46, the 4-bit-experts file
`7b1ae35bde8da98a`, the 8-bit file `c01cb1a95f03ab1d`, going back with the old keys in RAM `9aef1ff30e0ac980` (9 of
9 rows), Flash-Next `f6619eb5c28cdb77`. In one rig job it wrote the code reply on UD-IQ4_XS at 250.41 tok/s (the
same text) and read the pieces of 300 at 816.27 (UD-IQ4_XS), 866.08 (UD-Q4_K_XL) and 790.10 tok/s (UD-Q6_K_XL).

Not checked here: drawn replies (the head's drafts kept by rejection sampling: [qwen4-35b.md](qwen4-35b.md)), the
4-bit-experts and 8-bit files' short reads (in [qwen-read.md](qwen-read.md)), Flash-Next, a context of 262,144.

## Keyhole 0.1.5, writing 3,000 tokens (2026-12-09)

The 0.1.5 release's engine, built as `app/release/pack.mjs` says, as the app starts each file: for UD-IQ4_XS and the
other files in 4 or 5 bits that is now also up to 8 drafts a pass (`--draft 8`, `KEYHOLE_DEEP=0.9`), the first three
from a confidence of 0.5 (`KEYHOLE_SURE`, `KEYHOLE_SURE_DRAWN`), and only the logits a pick needs sent into RAM
(`KEYHOLE_FEW=1`); 0.6 GB of VRAM left to other programs. The same files, prompt, head and 100,000-token prompt as
0.1.4's runs below; Flash-Next was not run again. Two runs of the code reply in one rig job, each 100,000-token read a
rig job of its own.

```
E=results/cache/release/target/release/keyhole-engine.exe       # 0.1.5's
KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share   $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin $P --tokens 3000 --ctx 32768 --ram-gb 16 --head $H --draft 8
KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share   $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $H
```

| Run | loaded | the prompt | written |
|---|---|---|---|
| UD-IQ4_XS, exact, with the head, 0.1.5 | 6,444; 6,434 experts in VRAM | 1,354 tokens at 957.24, 934.09 tok/s | 3,000 at **244.37, 243.76 tok/s** |
| UD-IQ4_XS, 100,000 tokens, 0.1.5 | 5,782 | 100,000 in 82.0 s = **1,219.30** | |
| the 4-bit-experts file, 100,000 tokens, 0.1.5 | 5,313 | 100,000 in 76.4 s = **1,308.08** | |

Against 0.1.4's runs below: writing 14% faster (214.43 and 214.00 tok/s), the code prompt read 24% faster (762.04 and
763.45), 100,000 tokens 47% faster on UD-IQ4_XS (830.31) and 33% on the 4-bit-experts file (987.07). The two code
replies were written in 711 passes each (4.22 tokens a pass). What changed is in `CHANGELOG.md`, 0.1.5. Before these
runs, the same engine printed the gates' hashes: still `f6619eb5c28cdb77`, the 35B file's `c01cb1a95f03ab1d`,
UD-IQ4_XS's `ccedd55e2892fec9` and UD-Q4_K_M's `60a33d67c58763ac` at a batch of 46, and going back with the head
`44fb1d4e934ae8fc`.

## Keyhole 0.1.4, writing 3,000 tokens (2026-12-08)

The 0.1.4 release's engine, built as `app/release/pack.mjs` says, with 0.1.3's release engine kept beside it, as the
app starts each file: its flags, and the VRAM it leaves to other programs, 0.6 GB in 0.1.4 and 1.2 GB in 0.1.3.
(The 0.1.3 runs of the next section left the engine's own 0.5 GB.) The same files and prompt, a reply of 3,000
tokens, Qwen4-35B-A3B only; Flash-Next was not run again. Both engines draft with the head of 2026-12-07, the only one
now on the PC (`results/qwen4-35b.md`, "The drafting head of 2026-12-07"); 0.1.3's own runs below had the head before
it. The 100,000-token prompt is the first 100,000 tokens of this repository's text as of this day, its `docs/*.md` and
then `engine/src/`'s Rust files, each in the order of their names, put into tokens with `$E tokens $MUX @TEXT OUT`:
0.1.3's file of the kind was not kept, so the two reads compare loosely.

```
E=results/cache/release/target/release/keyhole-engine.exe       # 0.1.4's; 0.1.3's beside it as keyhole-engine-0.1.3.exe
P=engine/fixtures/qwen-code-prompt.bin
H=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf   # the 4-bit copy of the head of 2026-12-07
# writing, with the head and without (--head left out); S is 0.6 for 0.1.4 and 1.2 for 0.1.3; A B A B in one rig job
KEYHOLE_SPARE_GB=S KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share   $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin $P --tokens 3000 --ctx 32768 --ram-gb 16 --head $H
# the 100,000-token prompt, two tokens written, a rig job each file
KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share   $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $H
```

| Run | loaded | the prompt | written |
|---|---|---|---|
| UD-IQ4_XS, exact, with the head, 0.1.4 | 6,087; 6,088 experts in VRAM | 1,354 tokens at 762.04, 763.45 tok/s | 3,000 at **214.43, 214.00 tok/s** |
| the same on 0.1.3's engine | 5,896; 5,898 | 749.47, 748.50 | 209.58, 209.22 |
| UD-IQ4_XS, exact, without the head, 0.1.4 | 6,789 | 728.37 | 109.76 |
| the same on 0.1.3's engine | 6,587 | 688.68 | 106.78 |
| UD-IQ4_XS, 100,000 tokens, 0.1.4 | 5,407 | 100,000 in 120.4 s = **830.31** | |
| the 4-bit-experts file, 100,000 tokens, 0.1.4 | 4,959 | 100,000 in 101.3 s = **987.07** | |

0.1.4 writes 2.3% faster than 0.1.3's engine with the same head, and reads the code prompt 1.8% faster; without the
head, 2.8% and 5.8%. The new head itself is most of the change from 0.1.3's table: 0.1.3's engine wrote 177.53 tok/s
with the head before it (the next section) and 209.4 with the new one, on the same prompt. The 100,000-token reads are
0.1.3's (831.50 and 987.54) within a run's spread, on another text. llama.cpp's numbers are the sitting's below.

**Flash-Next on the two engines, later the same day.** The README's Flash-Next rows stay 0.1.3's, measured hours after
the file was written anew, when the drive read it at 6.21 GB/s. By the evening it read 5.52 to 5.70 GB/s
(`results/qwen-read.md`, "The file written anew": the drive ages a file), and both releases' engines were run on it
in one sitting, each as its app starts the file (0.1.4 leaves 0.6 GB of VRAM to other programs, 0.1.3 the engine's
own 0.5), the same prompt, 3,000 tokens, one run a rig job:

```
KEYHOLE_SPARE_GB=S $E run $MFLASH $WARMQ $P --tokens 3000 --ctx 32768 --ram-gb 24 [--no-wait 0] --head $MAIN/models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf
```

| Run, in the order run | loaded | the prompt | written |
|---|---|---|---|
| 0.1.4, never waiting | 2,323 experts in VRAM; the drive 5.68 GB/s | 197.18 tok/s | 3,000 in 43.1 s = 69.60 tok/s |
| 0.1.4, exact | 2,153; 5.68 | 195.32 | 3,000 in 94.7 s = 31.69 |
| 0.1.3, exact | 2,284; 5.70 | 198.22 | 3,000 in 97.4 s = 30.80 |
| 0.1.3, never waiting | 2,455; 5.70 | 194.93 | 3,000 in 56.3 s = 53.28 |
| 0.1.3, never waiting | 2,454; 5.70 | 185.73 | 3,000 in 54.5 s = 55.06 |
| 0.1.4, never waiting | 2,322; 5.52 | 189.45 | 3,000 in 53.4 s = 56.23 |

Exact, 0.1.4 writes 2.9% faster than 0.1.3 in this sitting, and both write slower than on the README's day (36.00):
exact mode waits for the drive, which read 8% slower. Never waiting, 0.1.4 wrote 69.60 and 56.23 tok/s and 0.1.3
53.28 and 55.06: 0.1.4 ahead in both pairs, by 2% in the pair run last and by 31% in the first, and two runs of one
engine 24% apart, so these runs give no figure for the README. Why 0.1.4's first run was that much faster was not
looked into; a never-waiting run's text is its own (which experts are stood in for depends on the reads' timing), so
the two engines did not write the same tokens.

## Keyhole 0.1.3, writing 3,000 tokens (2026-12-08)

The 0.1.3 release's engine (`results/cache/release/target`, built as `app/release/pack.mjs` says), as the app starts
each file, on the same files and prompt, a reply of 3,000 tokens; one run each, one rig job each. llama.cpp was not run
again: its build is the same, and its numbers below stand (its replies of 250 tokens, 64 on Flash-Next, where 3,000
at its 5 tok/s would take ten minutes, past a rig job). The README's table holds these against them.

```
E=results/cache/release/target/release/keyhole-engine.exe
P=engine/fixtures/qwen-code-prompt.bin
# Qwen4-35B-A3B, UD-IQ4_XS, exact, with the head and without (one rig job)
KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share   $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin $P --tokens 3000 --ctx 32768 --ram-gb 16 [--head $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf]
# Qwen3.8-Flash-Next, IQ4_NL, with the head, never waiting then exact (a rig job each)
$E run $MFLASH $WARMQ $P --tokens 3000 --ctx 32768 --ram-gb 24 [--no-wait 0] --head $MAIN/models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf
# A prompt of 100,000 tokens (this repository's text, as results/qwen4-35b.md's), two tokens written (a rig job each file)
KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share   $E run MODEL $C/qwen4-35b/warm-wiki-1200.bin p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

| Run | loaded | the prompt | written |
|---|---|---|---|
| UD-IQ4_XS, exact, with the head | 6,388 experts in VRAM | 1,354 tokens in 1.7 s = 787.16 tok/s | 3,000 in 16.9 s = **177.53 tok/s** |
| UD-IQ4_XS, exact, without the head | 7,106 | 1,354 in 1.8 s = 732.60 | 3,000 in 27.4 s = 109.55 |
| Flash-Next, never waiting, with the head | 2,534; the drive 6.21 GB/s | 1,354 in 6.3 s = 213.25 | 3,000 in 48.8 s = **61.47** |
| Flash-Next, exact, with the head | 2,363; 6.21 GB/s | 1,354 in 6.4 s = 210.58 | 3,000 in 83.3 s = **36.00** |
| UD-IQ4_XS, 100,000 tokens | 5,715 | 100,000 in 120.3 s = **831.50** | |
| the 4-bit-experts file, 100,000 tokens | 5,257 | 100,000 in 101.3 s = **987.54** | |

The same runs with replies of 250 tokens, as the sitting below wrote them: UD-IQ4_XS 158.93 tok/s with the head and
106.77 without (read 781.68 and 722.09); Flash-Next 68.51 never waiting and 42.92 exact (read 213.15 and 212.64).
Before them, Flash-Next's file read 4.76 and 5.20 GB/s at the loads and the same two runs wrote 63.76 and 34.85 (read
172.56 and 179.91), a third 64.94 at 4.57 GB/s: the file was written anew (the app's Models page, 79 s), after which
it read 6.26 GB/s and the runs above were made (`results/qwen-read.md`, "The file written anew").
Flash-Next writes slower over 3,000 tokens than over 250 (61.47 against 68.51 never waiting, 36.00 against 42.92
exact); why was not looked into. The 4-bit-experts file's 100,000 tokens: 992.00 tok/s on `4963b5f`
(results/qwen4-35b.md), 987.54 here.

## The sitting of 2026-12-05

Both engines in one sitting, as this page's first paragraph says, replies of 250 tokens.

### The numbers

| Model, file | What | Keyhole | llama.cpp, its best here | Keyhole / llama.cpp |
|---|---|---|---|---|
| Qwen4-35B-A3B, UD-IQ4_XS | writing 250 tokens | **145.04 tok/s** exact, with the drafting head; 103.68 exact without it | **45.53** (`-ngl 99 -ncmoe 18`); with its own drafting head 32.43 | **3.2x** (2.3x without the head) |
| Qwen4-35B-A3B, UD-IQ4_XS | reading the 1,354-token prompt | 636.96 and 670.88 tok/s | **674.49** (its automatic fit) | about 1x |
| Qwen3.8-Flash-Next, IQ4_NL | writing 250 tokens | **69.74 tok/s** never waiting (the default), with the head; **36.99** exact, with the head | **5.28** (every expert on the CPU: `-ngl 99 -ncmoe 48`); 4.32 with its automatic fit | **13.2x** never waiting; **7.0x** exact |
| Qwen3.8-Flash-Next, IQ4_NL | reading the 1,354-token prompt | 175.71 and 182.82 tok/s | **21.52** (its automatic fit) | **8.2 to 8.5x** |

llama.cpp computes every expert a token picks, as Keyhole's exact mode does; Keyhole's default mode
on Flash-Next stands in for the experts neither VRAM nor RAM holds ([docs/modes.md](../docs/modes.md)).

### Keyhole

The app's settings for each file (`app/engine/modes.mjs`): for UD-IQ4_XS exact mode, 16 GB of RAM,
the 4-bit copy of the drafting head; for Flash-Next 24 GB of RAM, never waiting by default.

```
E=engine/target/release/keyhole-engine.exe
P=engine/fixtures/qwen-code-prompt.bin
# Qwen4-35B-A3B, UD-IQ4_XS (one rig job)
KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 \
  $E run $MAIN/models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $C/qwen4-35b/warm-wiki-1200.bin $P \
  --tokens 250 --ctx 32768 --ram-gb 16 [--head $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf]
# Qwen3.8-Flash-Next, IQ4_NL (one rig job)
$E run $MFLASH $WARMQ $P --tokens 250 --ctx 32768 --ram-gb 24 [--no-wait 0] --head $MAIN/models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf
```

| Run | the prompt | written |
|---|---|---|
| UD-IQ4_XS, exact, with the head | 1,354 tokens in 2.1 s = 636.96 tok/s | 250 tokens in 1.7 s = 145.04 tok/s |
| UD-IQ4_XS, exact, without the head | 1,354 in 2.0 s = 670.88 | 250 in 2.4 s = 103.68 |
| Flash-Next, never waiting, with the head | 1,354 in 7.7 s = 175.71 | 250 in 3.6 s = 69.74 |
| Flash-Next, exact, with the head | 1,354 in 7.4 s = 182.82 | 250 in 6.8 s = 36.99 |

The two UD-IQ4_XS runs wrote the same tokens (exact mode: the head drafts, the model decides). VRAM
held 97.1 to 98.8% of the 35B's picks over the first tokens. On Flash-Next the drive read 5.31 and
5.33 GB/s at the loads.

### llama.cpp

`L=tools/llama.cpp/b12977-vulkan`. `llama-bench` times the prompt (`pp`) and the writing (`tg`) as
separate tests, the writing from an empty context; Keyhole's writing follows the prompt.

```
# Qwen4-35B-A3B, UD-IQ4_XS: its automatic fit, then experts on the CPU for 10 to 32 of the 40 layers (three rig jobs)
$L/llama-bench.exe -m MUX -fitt 1024 -p 1354 -n 250 -r 1
$L/llama-bench.exe -m MUX -ngl 99 -ncmoe 10,14,18 -p 1354 -n 250 -r 1
$L/llama-bench.exe -m MUX -ngl 99 -ncmoe 22,26,32 -p 1354 -n 250 -r 1
# Qwen3.8-Flash-Next, IQ4_NL: the prompt, then the writing (two rig jobs; shorter replies, to fit a job)
$L/llama-bench.exe -m MFLASH -fitt 1024 -p 1354 -n 0 -r 1 --no-warmup
$L/llama-bench.exe -m MFLASH -fitt 1024 -p 0 -n 128 -r 1 --no-warmup
$L/llama-bench.exe -m MFLASH -ngl 99 -ncmoe 48 -p 0 -n 64 -r 1 --no-warmup
```

| llama.cpp, UD-IQ4_XS | the prompt, tok/s | written, tok/s |
|---|---|---|
| `-fitt 1024` (its automatic fit) | **674.49** | 28.74 |
| `-ngl 99 -ncmoe 10` | 626.07 | 32.29 |
| `-ncmoe 14` | 535.99 | 38.27 |
| `-ncmoe 18` | 470.17 | **45.53** |
| `-ncmoe 22` | 472.53 | 39.77 |
| `-ncmoe 26` | 439.14 | 36.37 |
| `-ncmoe 32` | 388.27 | 33.66 |

Fewer layers' experts on the CPU wrote slower, not faster: the GPU's memory past its 16 GB was not
looked into (Windows lends a card system memory, read over PCIe).

| llama.cpp, Flash-Next IQ4_NL | tok/s |
|---|---|
| `-fitt 1024`, the prompt of 1,354 tokens | 21.52 |
| `-fitt 1024`, 128 tokens written | 4.32 |
| `-ngl 99 -ncmoe 48` (every expert on the CPU), 64 tokens written | **5.28** |

**With llama.cpp's drafting head.** `llama-bench` does not draft; its server does. The same tokens
sent to `/completion` (`{"prompt": [the 1,354 tokens], "n_predict": 250, "temperature": 0,
"cache_prompt": false}`), the server started with its best placement above:

```
$L/llama-server.exe -m MUX -ngl 99 -ncmoe 18 -c 4096 -np 1 --port 8097 [-md $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf -ngld 99 --spec-type draft-mtp]
```

| llama-server, UD-IQ4_XS, `-ncmoe 18` | the prompt, tok/s | written, tok/s |
|---|---|---|
| without a head | 283.29 | 43.86 |
| with the 4-bit head (`draft-mtp`: 154 of 283 drafts kept) | 205.43 | 32.43 |

Its head made it slower here, so the table above gives it without. Its reply and Keyhole's agree
for their first six tokens and then part: llama.cpp's sums are not the 32-bit reference's
([benchmarks.md](../docs/benchmarks.md) has how far llama.cpp is from it on Flash-Next).

## Not tried

- llama.cpp's ROCm build (`tools/llama.cpp/b12675-rocm-10.0`), batch sizes other than its defaults,
  and its `--load-mode` choices.
- A longer reply on llama.cpp for Flash-Next (64 and 128 tokens, to fit a rig job), and llama.cpp's
  drafting head on Flash-Next.
- Repeats: one run each, so the numbers carry a run's noise (a few per cent between runs of the
  same build elsewhere in these records).
