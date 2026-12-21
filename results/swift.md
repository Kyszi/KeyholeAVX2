# Swift-Qwen4-35B-A3B against the stock model

What was run for [docs/qwen4-35b.md](../docs/qwen4-35b.md), section 11, on 2026-12-19, on `rig.json`'s PC (Radeon RX
7900 GRE 16 GB, driver 32.0.32031.5009; Ryzen 7 7800X3D; 32 GB of DDR5; Windows 11). The engine was release 0.1.20's
code (commit `49815913`, built 2026-12-18; the release's own commit after it changed only the version numbers). `E` is
that engine, `M` the models' folder, `F` `engine/fixtures`, `HEAD4Q` the stock model's 4-bit drafting head
(`$M/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf`). The two files:

- **stock**: unsloth's UD-IQ4_XS, `$M/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, the word
  `qwen4-35b-iq4xs`;
- **Swift**: ukisai's `$M/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf` (revision `13978aa0`
  of `ukisai/Swift-Qwen4-35B-A3B-GGUF`), the word `qwen4-35b-swift`.

Its six other files that the app offers (Q8_0, Q5_K_M, Q4_K_M, Q4_K_XL, Q5_K_XL, Q6_K_XL) were not downloaded: their
headers were read from their first 12 MB and compared with unsloth's ("The headers").

## What holds today

- Swift's file is UD-IQ4_XS's recipe: `engine inspect` counts the same tensors of each packing in both, and its second
  file is UD-IQ4_XS's byte for byte. The app starts it with the same flags and variables as UD-IQ4_XS, and the stock
  model's head and vision file fit it.
- Its six other files are unsloth's recipes too: each first file's header holds the same 911 tensors as unsloth's file of
  the same packing, each of the same packing and shape, and the same bytes of data; each second file is unsloth's byte
  for byte by its SHA-256.
- It reads as fast as the stock file, and each load held as many experts in VRAM.
- On "Measure this PC"'s writing run it wrote 322 to 324 tok/s where the stock file wrote 264 to 265, 5.28 tokens a pass
  against 4.22. That is the two texts, not the models: from about its 550th token Swift's text repeats one pattern,
  while the stock model's reply ends at its 298th token and the run writes unrelated files after it.
- On each model's own reply, cut before either ends, the stock head drafts as well for Swift as for the stock model:
  3.33 tokens a pass on both on the first 290 tokens written most likely, 223 tok/s against 220 and 221. Drawn at the
  model's own settings with one seed, 2.97 tokens a pass against 3.14.
- Not checked: the model's answers and its publisher's figures, a session, long contexts, a gate hash (end of page).

## The files

```
E inspect $M/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf --mtp default
E inspect $M/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp default
```

```
Swift-Qwen4-35B-A3B-IQ4_XS: the engine runs it (qwen4exp, 32.03 GB)
  packings: {"BF16":24,"F16":1,"F32":335,"IQ4_NL":1,"IQ4_XS":80,"Q4_K":40,"Q5_K":48,"Q6_K":81,"Q8_0":302}
  n-gram table: in the model's file, .../Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf (IQ4_NL)
  drafting head: default, .../Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf (Q4_0)
Qwen4-35B-A3B-UD-IQ4_XS: the engine runs it (qwen4exp, 32.03 GB)
  packings: {"BF16":24,"F16":1,"F32":335,"IQ4_NL":1,"IQ4_XS":80,"Q4_K":40,"Q5_K":48,"Q6_K":81,"Q8_0":302}
  n-gram table: in the model's file, .../Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf (IQ4_NL)
  drafting head: default, .../Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf (Q4_0)
```

With `--vision $M/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf --json` the first gives `"ok":true`, `"family":"Qwen4-35B-A3B"`
and `"vision":{"fits":true}`. The SHA-256 of Swift's two files are those of `app/models/catalog.mjs` (first file
`5789d454...`, checked when it was downloaded); the second's, `419b9385...`, is the one the catalog has for UD-IQ4_XS's
second file. Swift's first file is 20,516,282,336 bytes, unsloth's 20,516,282,464.

## The headers

The first 12 MB of each first file, which hold its header (it ends at about 11.0 MB), from both repositories at their
revisions, and each compared with `lab/gguf_compare.py`:

```
R=13978aa0c053a7fc10fd10b8e68daf6bb4627f10   # ukisai/Swift-Qwen4-35B-A3B-GGUF
U=85a51187d937d87d799be9a10fa30732ee31432c   # unsloth/Qwen4-35B-A3B-GGUF, the catalog's
curl -sS -L -r 0-12582911 -o swift-Q5_K_M.bin \
    https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/$R/Q5_K_M/Swift-Qwen4-35B-A3B-Q5_K_M-00001-of-00002.gguf
curl -sS -L -r 0-12582911 -o unsloth-UD-Q5_K_M.bin \
    https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$U/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
python -I lab/gguf_compare.py compare swift-Q5_K_M.bin unsloth-UD-Q5_K_M.bin
```

and the same for Q8_0 (unsloth's `Q8_0/`), Q4_K_M, Q4_K_XL, Q5_K_XL and Q6_K_XL (unsloth's `UD-...`). Every request was
answered 206 with 12,582,912 bytes, and unsloth's six were the same bytes as the first 12 MB of the files of the catalog
on this PC (`cmp`). The IQ4_XS files are both on this PC: their first 32 MB were compared (`head -c 33554432`). In every
pair the status was 0, and the line `tensors: every name, type and shape the same`:

| Swift's file | unsloth's | Its header ends at, unsloth's at | The table's order | The tensors' data, each, bytes | First file, Swift's less unsloth's |
|---|---|---|---|---:|---:|
| IQ4_XS | UD-IQ4_XS | 11,006,432; 11,006,560 | another; no tensor at the same offset | 20,505,275,904 | -128 |
| Q8_0 | Q8_0 | 11,006,432; 11,006,304 | the same; all 911 at the same offset | 38,221,737,472 | +128 |
| Q5_K_M | UD-Q5_K_M | 11,006,432; 11,006,560 | another; none | 27,006,816,256 | -128 |
| Q4_K_M | UD-Q4_K_M | 11,006,432; 11,006,560 | another; none | 23,653,322,240 | -128 |
| Q4_K_XL | UD-Q4_K_XL | 11,006,432; 11,006,560 | another; none | 24,708,099,584 | -128 |
| Q5_K_XL | UD-Q5_K_XL | 11,006,432; 11,006,560 | another; none | 27,827,630,080 | -128 |
| Q6_K_XL | UD-Q6_K_XL | 11,006,432; 11,006,560 | another; none | 30,439,992,832 | -128 |

(The data's bytes: each file's size in the repository's tree less the end of its header.) The packings, the same in each
pair: IQ4_XS 24 BF16, 1 F16, 335 F32, 80 IQ4_XS, 40 Q4_K, 48 Q5_K, 81 Q6_K, 302 Q8_0; Q8_0 22 BF16, 1 F16, 335 F32, 553
Q8_0; Q5_K_M 24 BF16, 1 F16, 335 F32, 81 Q5_K, 87 Q6_K, 383 Q8_0; Q4_K_M 24 BF16, 1 F16, 335 F32, 16 IQ4_XS, 48 Q4_K, 66
Q5_K, 8 Q6_K, 413 Q8_0; Q4_K_XL 24 BF16, 1 F16, 335 F32, 1 IQ4_NL, 48 Q4_K, 65 Q5_K, 25 Q6_K, 412 Q8_0; Q5_K_XL 24 BF16,
1 F16, 335 F32, 64 Q5_K, 74 Q6_K, 413 Q8_0; Q6_K_XL 24 BF16, 1 F16, 335 F32, 120 Q6_K, 431 Q8_0. Every file holds the 30
tensors of a drafting layer (block 40), as unsloth's do.

The settings that differ, the same five in the six files of unsloth's UD recipes: `general.name` (Swift's `Src`,
unsloth's `Qwen4-35B-A3B`), `general.quantized_by` and `general.repo_url` (unsloth's alone), `general.tags` (another list
of one), and `quantize.imatrix.file` (`imatrix_unsloth.gguf` against `Qwen4-35B-A3B-GGUF/imatrix_unsloth.gguf`). In the
8-bit file, the first four, and an importance matrix that Swift's names and unsloth's does not
(`quantize.imatrix.file`, `.dataset` `unsloth_calibration_Qwen4-35B-A3B.txt`, `.entries_count` 632, `.chunks_count`
93), which Q8_0 does not use. The other settings are the same values.

The second files were not read: their SHA-256 in Swift's tree are those the catalog has for unsloth's second files
of the same packing (`419b9385...` for IQ4_XS, Q4_K_M and Q4_K_XL, `93667399...` for Q5_K_M and Q5_K_XL, `537fac73...`
for Q6_K_XL and Q8_0).

## Measure this PC's runs, in turn

"Measure this PC" (`app/bench.mjs`) measures the stock model's own files alone, so its two runs were built from its
functions for both words (`runArgs` of `app/engine/modes.mjs`'s `plan` at a context of 32,768, the RAM `app/fit.mjs`
gives this PC, 10 GB) and run by hand, one rig job each, in the order stock, Swift, Swift, stock. Both words gave the
same variables and flags but the file:

```
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 \
    KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2
# writing: the code prompt (1,354 tokens) read, then 3,000 tokens, each the most likely
bash rig.sh WHO 180 $E run FILE $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 10 --head $HEAD4Q --draft 8
# reading: 1,200 tokens of an article in pieces of 300, then 32 written
bash rig.sh WHO 180 $E run FILE $F/qwen4-35b-warm-wiki-1200.bin $F/qwen4-35b-wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb 10 --head $HEAD4Q --draft 8 --batch 300
```

The writing run's lines (`loaded in`, `prompt`, `written`, `expert reads`, `with the head`):

| Run | Loaded: experts in VRAM | Code prompt read, tok/s | Written, tok/s | Tokens a pass | Drafts made, kept | The written tokens' picks: VRAM, RAM, SSD |
|---|---:|---:|---:|---:|---|---|
| 1 stock | 6,156 | 944.32 | 265.12 | 4.22 | 2,806, 2,289 (81.6%) | 95.9%, 4.0%, 0.1% |
| 2 Swift | 6,156 | 990.63 | 323.71 | 5.28 | 2,855, 2,432 (85.2%) | 96.4%, 3.6%, 0.1% |
| 3 Swift | 6,156 | 990.74 | 321.84 | 5.28 | 2,855, 2,432 (85.2%) | 96.4%, 3.6%, 0.1% |
| 4 stock | 6,156 | 943.59 | 263.62 | 4.22 | 2,806, 2,289 (81.6%) | 95.9%, 4.0%, 0.1% |

The reading run's:

| Run | Loaded: experts in VRAM | The article in pieces of 300, tok/s | Its picks from VRAM | Its 32 tokens: tokens a pass, drafts made, kept |
|---|---:|---:|---:|---|
| 1 stock | 6,472 | 984.44 | 99.8% | 6.40, 34, 27 |
| 2 Swift | 6,472 | 987.65 | 99.8% | 6.40, 34, 27 |
| 3 Swift | 6,472 | 982.35 | 99.8% | 6.40, 34, 27 |
| 4 stock | 6,472 | 976.10 | 99.8% | 6.40, 34, 27 |

Each model wrote the same tokens in both its runs, and both models the same 32 after the article (the `written:` lists
compared). The code prompt read 5% faster on Swift in these runs, but not in the short runs below (stock 827 to 941,
Swift 900 to 932, two engines a job): not explained, and not taken as a difference.

**What the 3,000 tokens are.** The two texts part at their 54th token. The stock model's reply ends at its 298th token
(`<|endoftext|>`, token 248044); a run does not stop there, and the rest is other files (a Java class, a React
component). Swift's text has no end in 3,000 tokens; from about its 550th token (1,778 of the text's 9,754 characters)
it repeats one pattern, functions whose names and argument lists grow by one word each time, which the head and the
copies from the context draft easily. So the writing speeds and tokens a pass above are of two different texts, mostly
not replies, and do not say that Swift writes faster.

## Each model's own reply

The same writing run cut before either reply ends or repeats itself: 290 tokens, each the most likely (the stock
model's reply ends at its 298th), and 270 drawn at the model's own settings with seed 1 (the stock model's drawn reply
ends at its 278th). Both in one rig job a model, in the order stock, Swift, Swift, stock:

```
bash rig.sh WHO 180 bash -c '$E run FILE ... --tokens 290 --ctx 32768 --ram-gb 10 --head $HEAD4Q --draft 8;
    $E run FILE ... --tokens 270 --ctx 32768 --ram-gb 10 --head $HEAD4Q --draft 8 --temperature 1.0 --top-p 0.95 --top-k 20 --seed 1'
```

| Run | Most likely, 290: tok/s | Tokens a pass | Drafts made, kept | Drawn, 270: tok/s | Tokens a pass | Drafts made, kept | Of them by rejection sampling, made, kept |
|---|---:|---:|---|---:|---:|---|---|
| 1 stock | 220.42 | 3.33 | 281, 203 (72.2%) | 236.01 | 3.14 | 215, 184 (85.6%) | 191, 164 |
| 2 Swift | 223.46 | 3.33 | 270, 203 (75.2%) | 212.71 | 2.97 | 236, 179 (75.8%) | 169, 131 |
| 3 Swift | 223.34 | 3.33 | 270, 203 (75.2%) | 214.02 | 2.97 | 236, 179 (75.8%) | 169, 131 |
| 4 stock | 221.13 | 3.33 | 281, 203 (72.2%) | 217.69 | 3.14 | 215, 184 (85.6%) | 191, 164 |

VRAM served 96.4% of the stock model's written picks and 96.5% of Swift's most likely, 96.7% and 96.2% drawn. Neither
reply reached its end in these tokens. The most likely texts part at their 54th token, the drawn ones at their 13th.
The two drawn runs of the stock model took 1.1 and 1.2 s for the same tokens and passes (236.01 and 217.69 tok/s):
replies this short time to a tenth of a second, so only the tokens a pass are compared here.

**What did not work.** A first drawn run of 3,000 tokens on the stock file (340.40 tok/s, 5.48 tokens a pass) ended its
reply at its 278th token and then wrote a list of imports that differ by a number each, which drafts as easily as
Swift's repeated pattern: that is why the drawn runs above stop at 270 tokens, and it was not run on Swift.

## Its publisher's own distances (2026-12-21)

The records here have no distance of Swift's files from an 8-bit file of its own: only its IQ4_XS file is on this PC.
Its publisher's card has one for every file, and the app's catalog takes those for the Models screen, under their own
name (`kld` in `app/models/catalog.mjs`; the screen's column reads "From BF16"). The card at the revision the catalog
pins:

```
curl -sL https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/13978aa0c053a7fc10fd10b8e68daf6bb4627f10/README.md
```

Its section "Quantization Quality: Full 18-Quant KLD (vs Swift BF16 Parent)" says how they were made: `llama-perplexity
--kl-divergence` against the BF16 parent, WikiText-2's test set, 100 chunks of 512 tokens. The seven files the catalog
lists:

| File | Mean KLD from BF16 | Same most likely token |
|---|---|---|
| Q8_0 | 0.026738 ± 0.000461 | 93.46% |
| Q6_K_XL | 0.029099 ± 0.000507 | 93.21% |
| Q5_K_XL | 0.033635 ± 0.000620 | 92.67% |
| Q5_K_M | 0.034657 ± 0.000584 | 92.31% |
| Q4_K_XL | 0.045778 ± 0.000855 | 91.35% |
| Q4_K_M | 0.048831 ± 0.000829 | 90.70% |
| IQ4_XS | 0.066827 ± 0.001114 | 89.28% |

They are another yardstick than the stock files' `kl` ([quants.md](quants.md), "How far from the 8-bit file"): that one
counts from the 8-bit file, on 250 tokens after a code prompt, by this engine; these count from the BF16 parent, on
WikiText-2, by llama.cpp, and put the 8-bit file itself at 0.027. So the two are never set side by side, and the
page's "nearest the 8-bit file" does not read these. Not checked: none of these numbers was made again here.

## Not checked

- Swift's six other files beyond their headers: none was downloaded, loaded or run, and their tensors' bytes were not
  read.

- The model's answers, and its publisher's figures (Terminal-Bench 2.1, LiveCodeBench, GPQA-D, MMLU-Pro, the shorter
  thinking): no task was given to it here.
- A session in the app, and contexts past 32,768 (the app's own default reaches 262,144 with the old keys in RAM,
  `KEYHOLE_KVRAM`); the speeds of a long session.
- A gate hash of its own, and pictures through the stock vision file (only `inspect`'s `fits`).
- Other seeds; the stock 8-bit head on it (the app takes the 4-bit copy where it is made).
- The app's own start of it: the words' flags and variables were compared with UD-IQ4_XS's (`app/tests/app.mjs`,
  `chat.sh`'s dry line beside `node app/engine/modes.mjs`), and these runs used them, but no start from the app's
  window was made with the real engine.
