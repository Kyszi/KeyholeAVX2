# Qwen4-35B-A3B on the engine: the gate and the first speeds

**Status:** measured from 2026-12-04 to 2026-12-13, each later section dated in its title, one rig job at a time on
the PC of `rig.json`, on the files of [docs/qwen4-35b.md](../docs/qwen4-35b.md) section 1. The engine runs the model
exactly against the lab's reference, with and without its drafting head, and never waiting. The first sections'
speeds are first measurements of each mode, not a speed of record; no control was run.

The model is Flash-Next's architecture smaller ([docs/qwen4-35b.md](../docs/qwen4-35b.md)). Variables
as in [README.md](README.md), and:

```
MQ4=$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
HEAD4=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf
C4=$C/qwen4-35b
```

## What holds today

As of release 0.1.8 (2026-12-11), following [now.md](now.md); the table after this section gives each section's
standing, and a number not of release 0.1.8 names its build or date. **The model:** 40 layers of 256 experts, 8 of them
a token, 35 billion weights; block 40 is the drafting layer, which the engine reads from the head's own file.

**The files and their gates** (`verify ... --vram-gb 9 --still`, every pick the lab's; [The gate](#the-gate)): the 8-bit
file `c01cb1a95f03ab1d` (its head's cache `eed15236e4922751`, the budget of 8 `ab9d8fa397960c8b`, the engine's reply
`46df262d3e0cafc5`); the 4-bit-experts file made on this PC (its routed experts in IQ4_NL) `7b1ae35bde8da98a`, with
experts moving `8186ed5c33755dce`; unsloth's UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS
`ccedd55e2892fec9`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d`
([quants.md](quants.md)). The uncensored copy of the 4-bit-experts file has no gate hash in this record.

**The speeds that stand**, release 0.1.8, the most likely token, a context of 32,768, each file as the app starts it
([now.md](now.md), [vs-llamacpp.md](vs-llamacpp.md#keyhole-018-three-of-unsloths-files-2026-12-11)):
- The code prompt's reply of 3,000 tokens: UD-IQ4_XS 249.40 and 249.32 tok/s (250.41 by the release's own build),
  UD-Q4_K_XL 244.56, UD-Q6_K_XL 188.15; llama.cpp (b12977) 45.5 on UD-IQ4_XS. This record's last section, one run:
  251.20 tok/s, 711 passes of 16.8 ms, 4.22 tokens a pass, VRAM serving 96.5% of the picks; 111.82 without the head.
- Reads, the same three files: 1,200 tokens in pieces of 300 at 818.39, 865.48 and 788.45 tok/s; 100,000 tokens at a
  context of 131,072 at 1,276.57, 1,230.12 and 1,158.04.
- Drawn text keeps fewer drafts: 142 to 174 tok/s, 1.8 to 2.2 tokens a pass, on the 4-bit-experts file ([now.md](now.md)).
  That file and the 8-bit file were not measured on 0.1.8; the 8-bit file's exact word, drawn on the code reply on
  2026-12-11: 98.89 tok/s, and 104.65 with `KEYHOLE_REJECT=1` (two texts).

**The launch settings** of the app and `chat.sh` ("4 to 6 bits" is now.md's; sections of 2026-12-08 say 4 or 5):

| setting | files | measured | section |
|---|---|---|---|
| `KEYHOLE_BAR=0`, the experts' VRAM not mapped for the CPU | all | 72.90 tok/s for 52.68 mapped | [VRAM the CPU writes](#vram-the-cpu-writes) |
| the head's list of 65,536 tokens; a checking run in one piece (`KEYHOLE_HALVES=0`) | all; 4 to 6 bits | 120.30 tok/s for 110.81; 98.46 for 94.36 | [The experts in 4 bits](#the-experts-in-4-bits-and-what-a-pass-needs-98-to-120-toks-2026-12-04) |
| `KEYHOLE_WARM=64`, the 8-bit head, three drafts a pass, 24 GB of RAM | 8 bits | 77.28 tok/s for 66.54 | the same |
| `KEYHOLE_WARM=share`, the cache warm-up by the CPU's share | 4 to 6 bits | 4.4 and 5.5% at a full context's load | [The cache warm-up](#the-cache-warm-up-where-vram-holds-few-experts-5-more-written-at-a-full-contexts-load-2026-12-07) |
| `--draft 8`, past the third draft at 0.9 (`KEYHOLE_DEEP`) | 4 to 6 bits | 220.48 and 216.86 tok/s for 211.45 and 212.39 | [Deeper drafts](#deeper-drafts-with-the-head-of-2026-12-07-up-to-8-a-pass-where-the-head-is-sure-2026-12-08) |
| the first three drafts from 0.5 (`KEYHOLE_SURE`, `KEYHOLE_SURE_DRAWN`) | 4 to 6 bits | 165.2 tok/s for 158.8, the same text | [The head's floor](#the-heads-floor-on-the-files-vram-and-ram-hold-05-2026-12-09) |
| `KEYHOLE_FEW=1`, only the logits a pick needs into RAM | 4 to 6 bits | 194.39 tok/s for 189.57 drawn | [The logits a pick needs](#the-logits-a-pick-needs-sent-into-ram-alone-2026-12-08-night) |
| `KEYHOLE_REJECT=1`, drafts kept by rejection sampling where the text is drawn (since 2026-12-11) | exact, with the head | some 2.5% on the same passes | [built](#the-heads-drafts-kept-by-rejection-sampling-built-some-25-on-the-same-passes-inside-the-spread-of-direct-runs-2026-12-10) |
| `KEYHOLE_KV16=1` past a context of 131,072 | all | 95.2% the same most likely token, KL 8.31e-3 | [16-bit keys](#16-bit-keys-and-values-at-120000-positions-952-the-same-most-likely-token-kl-83e-3-2026-12-05) |
| `KEYHOLE_KVRAM=1` past 131,072, old positions' keys in RAM | exact | in [kv-ram.md](kv-ram.md) | |

What the other sections built is on in the engine unless the section says otherwise, with the switch named there.

**The drafting head**: unsloth's release of 2026-12-07 (revision `252c8a4`) and its 4-bit copy, 13.8% more written on a
drawn chat reply than the release before; on the code reply at 0.1.8, 2,289 of its 2,796 drafts kept. Trained on the
model's own replies it kept under a point more (77.99% for 77.14%) and wrote no faster; the app keeps the stock head.

**A long context's cost.** Before the old keys went to RAM, a session at 262,144 (2026-12-05) wrote 130.60 tok/s at
prompts under 16k and 115.22 from 100k, and a full context left the 4-bit-experts file 1,899 experts in VRAM. With them
in RAM, two sessions at 262,144 wrote 168 to 175 tok/s on that file and 127 to 130 on UD-Q6_K_XL from 132,000 to
255,000 tokens ([now.md](now.md)). A request is rendered before its read: 79 ms at 250,000 tokens, 5 with tokens kept.

**Measured and not built** (also in [docs/negative-results.md](../docs/negative-results.md), "Several tokens a pass"):
- The draw's number as the draft: where the head drafts nothing its most likely is written at 12.1%; 32% breaks even.
- The draw's number in the drafting rule: about 0.6%. A head trained on the model's replies: +0.7%, inside the spread.
- The matrix units on runs of 1 to 8 positions: 714 us for the engine's 121 on a product of 12352 x 2048.
- A written run's experts each read once: under 1% of the reply. A pass past 8 positions: 0.5 to 2.2%.

**Overtaken** (the later section holds):
- "Speeds" (the 8-bit file, 71.6 to 72.4 tok/s on code) and "The experts in 4 bits" (120.30 on code; a fault in its
  drawn runs, which it records): by "After the ninth kernel pass" (103.73 and 129.86); the 4-bit file and settings hold.
- "A session on the 4-bit word" (deeper drafts did not pay, 121.87 at three): by "Deeper drafts with the head of
  2026-12-07"; the 0.7 and 0.8 floors there and in "The drafting head of 2026-12-07": by "The head's floor" (0.5).
- The rounds, each by the next on a kept drawn reply: "A round on reading and writing" (107.51 written), "A second
  round" (109.81), "A fourth round" (114.73), "Weights read into the card's cache" (122.18).
- "Not checked" of 2026-12-04 (no session, no long context): by "What a long context costs a token".
- "...rejection sampling: a few points" (not built): by "..., built"; "The scratch's experts from RAM without the
  CPU's packing" (taken at the load): by "The scratch's RAM taken when a read first needs it" (on by default).

**Not checked** ([now.md](now.md), the latest sections): on 0.1.8 drawn text, the other files, a served session, a second
run; rejection sampling when never waiting; answers on tasks; the gates at a long context; the uncensored copy's quality.

## The sections, by date

A row a section, in the file's order. "Holds": its result stands as the engine runs today. "Overtaken": a later
section replaced its numbers. "Negative": measured and not built. "History": of an earlier build or setting, with no
later section of the same measure.

| date | section | result | standing |
|---|---|---|---|
| 2026-12-04 | [The files the gate reads](#the-files-the-gate-reads) | the lab's 32-bit check files; a pass of 46 tokens in 17 s | holds |
| 2026-12-04 | [The gate](#the-gate) | the 8-bit file exact: all 1,840 picks the lab's, `c01cb1a95f03ab1d` | holds |
| 2026-12-04 | [Speeds](#speeds) | the 8-bit file, exact, 71.6 to 72.4 tok/s on code | overtaken by "After the ninth kernel pass" |
| 2026-12-04 | [VRAM the CPU writes](#vram-the-cpu-writes) | mapped VRAM experts 52.68 tok/s, not mapped 72.90 | holds (`KEYHOLE_BAR=0`) |
| 2026-12-04 | [Two sessions in the app, exact mode: 75.5 and 67.4 tok/s (2026-12-04)](#two-sessions-in-the-app-exact-mode-755-and-674-toks-2026-12-04) | two sessions of the 8-bit word, 75.53 and 67.35 tok/s | history |
| 2026-12-04 | [The experts in 4 bits, and what a pass needs: 98 to 120 tok/s (2026-12-04)](#the-experts-in-4-bits-and-what-a-pass-needs-98-to-120-toks-2026-12-04) | the 4-bit-experts file and its settings, 120.30 tok/s on code | file, gate and settings hold; speeds overtaken by "After the ninth kernel pass" |
| 2026-12-04 | [A session on the 4-bit word: 115.8 tok/s (2026-12-04)](#a-session-on-the-4-bit-word-1158-toks-2026-12-04) | 115.84 tok/s; deeper drafts did not pay (121.87 at three) | overtaken by "Deeper drafts with the head of 2026-12-07" |
| 2026-12-04 | [After the ninth kernel pass and drafts copied from the context: 7.70 ms a token on code (2026-12-04)](#after-the-ninth-kernel-pass-and-drafts-copied-from-the-context-770-ms-a-token-on-code-2026-12-04) | 129.86 tok/s on code; 267.94 on a file written again | copied drafts hold; speeds overtaken by "A round on reading and writing" |
| 2026-12-04 | [On llama.cpp](#on-llamacpp) | llama.cpp b12977 on the 8-bit file, 13.8 tok/s, 19.0 with the head | history ([vs-llamacpp.md](vs-llamacpp.md)) |
| 2026-12-04 | [Not checked](#not-checked) | sessions, a long context and answers not run | overtaken by "What a long context costs a token"; answers still not checked |
| 2026-12-04 | [A LoRA adapter on the 4-bit-experts file (2026-12-04)](#a-lora-adapter-on-the-4-bit-experts-file-2026-12-04) | rank 3, merged in 0.2 s, 132.58 tok/s | holds (one run) |
| 2026-12-04 | [An uncensored copy in the 4-bit-experts layout: 138.5 and 139.9 tok/s (2026-12-04)](#an-uncensored-copy-in-the-4-bit-experts-layout-1385-and-1399-toks-2026-12-04) | the same cost a token as the stock file (129.37 tok/s on another text) | holds |
| 2026-12-05 | [16-bit keys and values at 120,000 positions: 95.2% the same most likely token, KL 8.3e-3 (2026-12-05)](#16-bit-keys-and-values-at-120000-positions-952-the-same-most-likely-token-kl-83e-3-2026-12-05) | KL 8.31e-3; written 89.47 tok/s for 80.06 | holds (`KEYHOLE_KV16=1`) |
| 2026-12-05 | [What a long context costs a token: the experts the keys push out of VRAM (2026-12-05)](#what-a-long-context-costs-a-token-the-experts-the-keys-push-out-of-vram-2026-12-05) | 130.60 tok/s under 16k, 115.22 from 100k | history: the exact words now hold old keys in RAM ([kv-ram.md](kv-ram.md)) |
| 2026-12-06 | [A round on reading and writing: 848 tok/s read, 5% more written, like for like (2026-12-06)](#a-round-on-reading-and-writing-848-toks-read-5-more-written-like-for-like-2026-12-06) | 848.05 tok/s read, 107.51 written | overtaken by "A second round on reading and writing" |
| 2026-12-06 | [The moves that arrive late (2026-12-06)](#the-moves-that-arrive-late-2026-12-06) | 8 moves a step, late: 112.90 tok/s for 107.84 | holds |
| 2026-12-06 | [A checking run's commands made ahead, and the logits no longer held up (2026-12-06)](#a-checking-runs-commands-made-ahead-and-the-logits-no-longer-held-up-2026-12-06) | 111.00 and 108.05 tok/s for 108.04 | holds |
| 2026-12-06, evening | [The head's drafts against the sampler's draws: the head is the limit (2026-12-06, evening)](#the-heads-drafts-against-the-samplers-draws-the-head-is-the-limit-2026-12-06-evening) | undrafted steps: the head's most likely written at 12.1% | negative |
| 2026-12-06, night | [What a drawn pass spends around its layers: three fixed costs down (2026-12-06, night)](#what-a-drawn-pass-spends-around-its-layers-three-fixed-costs-down-2026-12-06-night) | the guess drawn: 106.14 tok/s for 104.24 | holds |
| 2026-12-06 | [A prompt's moves off the read's critical path (2026-12-06)](#a-prompts-moves-off-the-reads-critical-path-2026-12-06) | a read's pairs 0.1 to 3.2 ms a layer shorter, about 1% | holds |
| 2026-12-06 | [What the moves cost a written pass, and a cheaper planning (2026-12-06)](#what-the-moves-cost-a-written-pass-and-a-cheaper-planning-2026-12-06) | read 993.70 tok/s for 976.99 | holds |
| 2026-12-06, night | [What a served request costs before its read: 79 ms at 250,000 tokens, 5 with the last render's tokens kept (2026-12-06, night)](#what-a-served-request-costs-before-its-read-79-ms-at-250000-tokens-5-with-the-last-renders-tokens-kept-2026-12-06-night) | a turn more rendered in 6.4 ms for 101.2 from nothing | holds |
| 2026-12-06, night | [A second round on reading and writing: 1,029 tok/s read, 2% more written, like for like (2026-12-06, night)](#a-second-round-on-reading-and-writing-1029-toks-read-2-more-written-like-for-like-2026-12-06-night) | 1,028.95 tok/s read, 109.81 written | overtaken by "A fourth round on reading and writing" |
| 2026-12-07 | [A served session's account of its runs, reply by reply (2026-12-07)](#a-served-sessions-account-of-its-runs-reply-by-reply-2026-12-07) | no line a draft step: a log of 160,240 bytes for 364,678 | holds |
| 2026-12-07 | [A pass's CPU side between two runs: the clock's places, the logits under an event, the n-gram rows read ahead (2026-12-07)](#a-passs-cpu-side-between-two-runs-the-clocks-places-the-logits-under-an-event-the-n-gram-rows-read-ahead-2026-12-07) | a pass of one position 0.22 to 0.29 ms shorter | holds |
| 2026-12-07 | [A lone piece of a prompt as its halves, the card kept busy while it waits, and a request's pictures known by their text (2026-12-07)](#a-lone-piece-of-a-prompt-as-its-halves-the-card-kept-busy-while-it-waits-and-a-requests-pictures-known-by-their-text-2026-12-07) | a lone piece of 757: 30.4 ms a layer for 42.5 | holds |
| 2026-12-07 | [The cache warm-up where VRAM holds few experts: 5% more written at a full context's load (2026-12-07)](#the-cache-warm-up-where-vram-holds-few-experts-5-more-written-at-a-full-contexts-load-2026-12-07) | 4.4 and 5.5% more written at a full context's load | holds (`KEYHOLE_WARM=share`) |
| 2026-12-07 | [The scratch's experts from RAM without the CPU's packing (2026-12-07)](#the-scratchs-experts-from-ram-without-the-cpus-packing-2026-12-07) | read 927.16 tok/s for 861.73, the RAM taken at the load | overtaken by "The scratch's RAM taken when a read first needs it" |
| 2026-12-07, morning | [A fourth round on reading and writing: 10.6% more written at a full context's load, like for like (2026-12-07, morning)](#a-fourth-round-on-reading-and-writing-106-more-written-at-a-full-contexts-load-like-for-like-2026-12-07-morning) | 114.73 tok/s written, 102.21 at a full context's load | overtaken by "Weights read into the card's cache beside the kernels that wait" |
| 2026-12-07 | [The scratch's RAM taken when a read first needs it (2026-12-07)](#the-scratchs-ram-taken-when-a-read-first-needs-it-2026-12-07) | on by default: read 908.86 tok/s for 890.97 | holds |
| 2026-12-08 | [The drafting head of 2026-12-07: 7 to 14% more written where the text is drawn (2026-12-08)](#the-drafting-head-of-2026-12-07-7-to-14-more-written-where-the-text-is-drawn-2026-12-08) | 147.26 tok/s on the chat for 129.85 | holds; its floor overtaken by "The head's floor" |
| 2026-12-08 | [Weights read into the card's cache beside the kernels that wait: 5% off the layers up to their picks (2026-12-08)](#weights-read-into-the-cards-cache-beside-the-kernels-that-wait-5-off-the-layers-up-to-their-picks-2026-12-08) | the layers up to their picks 5.2% shorter; 122.18 tok/s for 117.29 | holds |
| 2026-12-08 | [A short run's experts with its positions together, and UD-IQ4_XS's short rows by eight threads: 4% more written (2026-12-08)](#a-short-runs-experts-with-its-positions-together-and-ud-iq4_xss-short-rows-by-eight-threads-4-more-written-2026-12-08) | 3.9 to 4.1% more written on UD-IQ4_XS | holds |
| 2026-12-08 | [Deeper drafts with the head of 2026-12-07: up to 8 a pass where the head is sure (2026-12-08)](#deeper-drafts-with-the-head-of-2026-12-07-up-to-8-a-pass-where-the-head-is-sure-2026-12-08) | 220.48 and 216.86 tok/s for 211.45 and 212.39 | holds (`--draft 8`); its 0.7 floor overtaken by "The head's floor" |
| 2026-12-08 | [Deep passes as cheap a position as short ones, and the recurrent state in two copies (2026-12-08)](#deep-passes-as-cheap-a-position-as-short-ones-and-the-recurrent-state-in-two-copies-2026-12-08) | 6,512 experts in VRAM for 6,297; 206.64 tok/s for 203.46 | holds |
| 2026-12-08 | [A pass's draft steps in a chain on the GPU, and the turnaround between two passes (2026-12-08)](#a-passs-draft-steps-in-a-chain-on-the-gpu-and-the-turnaround-between-two-passes-2026-12-08) | 212.01 and 211.23 tok/s for 210.75 and 210.15 | holds |
| 2026-12-08, night | [The logits a pick needs sent into RAM alone (2026-12-08, night)](#the-logits-a-pick-needs-sent-into-ram-alone-2026-12-08-night) | drawn, 194.39 tok/s for 189.57 | holds (`KEYHOLE_FEW=1`) |
| 2026-12-08, night | [A pass's n-gram rows read ahead draft by draft (2026-12-08, night)](#a-passs-n-gram-rows-read-ahead-draft-by-draft-2026-12-08-night) | 236.32 tok/s for 234.36 | holds |
| 2026-12-09 | [The head's floor on the files VRAM and RAM hold: 0.5 (2026-12-09)](#the-heads-floor-on-the-files-vram-and-ram-hold-05-2026-12-09) | 165.2 tok/s for 158.8 on one drawn text | holds |
| 2026-12-09 | [The head's drafts kept by rejection sampling: a few points, where the head is unsure (2026-12-09, not built)](#the-heads-drafts-kept-by-rejection-sampling-a-few-points-where-the-head-is-unsure-2026-12-09-not-built) | kept 67.8% for 63.0% on average | overtaken by "The head's drafts kept by rejection sampling, built" |
| 2026-12-10 | [The draw's number in the drafting rule: about 0.6%, not built (2026-12-10)](#the-draws-number-in-the-drafting-rule-about-06-not-built-2026-12-10) | about 0.6% | negative |
| 2026-12-10 | [What a pass's further positions cost, and the matrix units on short runs: 6 times slower (2026-12-10)](#what-a-passs-further-positions-cost-and-the-matrix-units-on-short-runs-6-times-slower-2026-12-10) | 714 us for 121 on 12352 x 2048 | negative |
| 2026-12-10 | [The drafting head trained on the model's own replies: drafts kept a point more, no faster (2026-12-10)](#the-drafting-head-trained-on-the-models-own-replies-drafts-kept-a-point-more-no-faster-2026-12-10) | +0.7% on average, inside one run's spread | negative |
| 2026-12-10 | [The head's drafts kept by rejection sampling, built: some 2.5% on the same passes, inside the spread of direct runs (2026-12-10)](#the-heads-drafts-kept-by-rejection-sampling-built-some-25-on-the-same-passes-inside-the-spread-of-direct-runs-2026-12-10) | some 2.5% on the same passes | holds (`KEYHOLE_REJECT=1` in the exact words since 2026-12-11) |
| 2026-12-11 | [A written run's experts each read once: down follows its pairs, gate and up gain from six positions (2026-12-11, not built)](#a-written-runs-experts-each-read-once-down-follows-its-pairs-gate-and-up-gain-from-six-positions-2026-12-11-not-built) | under 1% of the reply | negative |
| 2026-12-11 | [A pass past 8 positions: a capped pass would keep under 2 further drafts (2026-12-11, not built)](#a-pass-past-8-positions-a-capped-pass-would-keep-under-2-further-drafts-2026-12-11-not-built) | 0.5 to 2.2% of the reply | negative |
| 2026-12-11 | [Where a written pass's time goes on release 0.1.8 (2026-12-11)](#where-a-written-passs-time-goes-on-release-018-2026-12-11) | 251.20 tok/s, 4.22 tokens a pass | holds |
| 2026-12-11 | [The DFlash 2 draft model of 2026-12-09 against the drafting head: fewer tokens a pass at every depth (2026-12-11, not built)](#the-dflash-2-draft-model-of-2026-12-09-against-the-drafting-head-fewer-tokens-a-pass-at-every-depth-2026-12-11-not-built) | 3.21 tokens a pass on code for the head's 4.15 | negative |
| 2026-12-11 | [The experts' VRAM buffers mapped again, on UD-IQ4_XS: the slowdown is gone, and they gain nothing (2026-12-11)](#the-experts-vram-buffers-mapped-again-on-ud-iq4_xs-the-slowdown-is-gone-and-they-gain-nothing-2026-12-11) | 246.24 and 240.28 tok/s mapped, 246.67 and 247.64 not | negative |
| 2026-12-13 | [The GPU's share of a written pass's RAM experts, priced: some 4.6% of the writing at a long context (2026-12-13, not built)](#the-gpus-share-of-a-written-passs-ram-experts-priced-some-46-of-the-writing-at-a-long-context-2026-12-13-not-built) | 4.6% of a real session's writing, priced; a fetch of 1 to 4 experts 147 to 454 us | priced; built after it and taken out: no gain on the same text |
| 2026-12-13 | [A call of the CPU's experts: its wake-ups shared, a task a thread, nothing allocated (2026-12-13)](#a-call-of-the-cpus-experts-its-wake-ups-shared-a-task-a-thread-nothing-allocated-2026-12-13) | UD-Q5_K_M 199.76 and 201.85 tok/s for 188.45 and 193.00 | holds |
| 2026-12-13 | [The GPU's share of a written pass's RAM experts, built: no gain on the same text (2026-12-13)](#the-gpus-share-of-a-written-passs-ram-experts-built-no-gain-on-the-same-text-2026-12-13) | the same 1,100 tokens 182.27 and 185.81 tok/s with it, 182.24 and 187.20 without | negative |
| 2026-12-15 | [The drafting head's list with the tokens the context holds (`KEYHOLE_HEAD_SEEN`, 2026-12-15, off unless set)](#the-drafting-heads-list-with-the-tokens-the-context-holds-keyhole_head_seen-2026-12-15-off-unless-set) | 1.0 to 1.5% more written on one text written again, 1.6 to 2.9% deep in a long session | holds, off unless set |
| 2026-12-22 | [A written pass, on the CPU, on the GPU and in the app's window (2026-12-22)](#a-written-pass-on-the-cpu-on-the-gpu-and-in-the-apps-window-2026-12-22) | drawn replies served at 199.19 tok/s for 184.19; the layers of a pass of four up to their picks 5.76 ms for 6.23; a pass's commands recorded once, 2.4 to 2.6%; the app's Measure without that 282.3 for 257.3 and 261.6 | holds, but for the recorded commands: off, they had the GPU reset in long chats |

## The files the gate reads

Made by the lab's reference (`lab/qwen4.py`, which reads every size from the header) on the CPU in
32 bits. A pass of the 46-token prose prompt took 17 s, one of the 1,200 tokens of the warm-up's
article 67 s (a rig job each).

| file in `$C4` | bytes | SHA-256 | what |
|---|---|---|---|
| `model-check-prose.bin` | 75,867,088 | `6489764190888fc8fac96a3462959290238c032d6a09d8e70cd2a8a87b7a0e9e` | the pass over the 46-token prose prompt of Flash-Next's gate (`$F/qwen-ref-prose-tokens.json`) |
| `model-check-prose-written.bin` | 155,032,720 | `4184c22e7c311b85982dbb6d596dd7ebd85ed1a6810f6d9e4b62ab37042ee748` | the same prompt and the 48 tokens the engine wrote after it, exact (94 positions) |
| `model-check-qa-k8.bin` | 80,814,940 | `3c42be2d54c4f1dbf56ee1f655163e7fb283536142be8d6dfcbedb6a5dcdbd85` | the 49-token question of Flash-Next's indexer gate with a budget of 8 positions (`--top-k 8`), so that the indexer chooses |
| `expert-check.bin` | 16,392 | `3638f84c772f9952bdde849efb22eba3d194a6b39316259cd564e7ba2de0adcc` | expert 7 of layer 5 on the input sin(0.1 i) |
| `mtp-check-prose.bin` | 16,970,040 | `c9b361e5584ee336413a8aafba11cb00d548b3deae9252965aafca5125e3a27b` | the head's check file over the 94 positions (`lab/qwen4_mtp.py check`) |
| `warm-wiki-300.bin` | 96,016 | `11542464084d5a31bd615887de2d3e9c4be51535c0134d624bf96c28b0db3293` | the experts the article's first 300 tokens use (one byte a pick: 256 experts) |
| `warm-wiki-1200.bin` | 384,016 | `adfcf0ea03c0bcfbfaeb02670a9eab96f3aa161df7c22448946abde7f46a19d7` | the same for its 1,200 tokens; tracked as `engine/fixtures/qwen4-35b-warm-wiki-1200.bin` |

```
$PYCPU -I lab/qwen4.py run $MQ4 $F/qwen-ref-prose-tokens.json $C4/prose-exact 160          # 17 s
$PYCPU -I lab/qwen4.py model-check $C4/prose-exact $C4/model-check-prose.bin
$PYCPU -I lab/qwen4.py run $MQ4 $C4/qa-tokens.json $C4/qa-k8 160 --top-k 8                  # the question's 49 tokens, from $C/qwen-engine/model-check-qa-k8.bin
$PYCPU -I lab/qwen4.py model-check $C4/qa-k8 $C4/model-check-qa-k8.bin
$PYCPU -I lab/qwen4.py run $MQ4 $C4/wiki-1200-tokens.json $C4/wiki-exact 160               # the first 1,200 tokens of $C/qwen-engine/wiki-tokens.bin; 67 s
$PYCPU -I lab/qwen4.py warm $C4/wiki-exact $C4/warm-wiki-300.bin 300
$PYCPU -I lab/qwen4.py warm $C4/wiki-exact $C4/warm-wiki-1200.bin
$PYCPU -I lab/qwen4.py expert-check $MQ4 $C4/expert-check.bin
$E run $MQ4 $C4/warm-wiki-1200.bin $F/qwen-ref-prose-tokens.bin --tokens 48 --ctx 4096      # the 48 tokens: " 1889. Locally nicknamed ..."
$PYCPU -I lab/qwen4.py run $MQ4 $C4/prose-written-tokens.json $C4/prose-written 160        # the prompt and those 48
$PYCPU -I lab/qwen4.py model-check $C4/prose-written $C4/model-check-prose-written.bin
$PYCPU -I lab/qwen4_mtp.py check $MQ4 $HEAD4 $C4/prose-written $C4/prose-written-head.pt $C4/mtp-check-prose.bin 46
```

(The expert's check here was made by the same code reading the first file alone, while the second
was still on its way: `Qwen4(MQ4, tensors_path=MQ4)`, then `expert-check`'s lines.)

## The gate

Each line one rig job; every one held.

```
$E check $MQ4 $C4/expert-check.bin
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose.bin --vram-gb 9 --still [--batch N]
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-qa-k8.bin --vram-gb 9 --top-k 8 --still [--batch 49]
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose-written.bin --vram-gb 9 --still [--batch 94]
$E mtp $MQ4 $C4/warm-wiki-300.bin $HEAD4 $C4/mtp-check-prose.bin --vram-gb 9 --ram-gb 10
$E back $MQ4 $C4/warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40 [--head $HEAD4]
```

| check | result | hash |
|---|---|---|
| the expert | 5.1e-7 of the largest output from the lab's | |
| the prose prompt, 46 positions, one at a time and in batches of 2, 3, 4, 5, 6, 7, 8 and 46 | all 1,840 picks of 8 the lab's; the same most likely token at 46 of 46; KL −1.2e-9 on average; the experts' input within 1.6e-6 of its size; VRAM, RAM and the drive 65, 24 to 31 and 4 to 11% of the picks | `c01cb1a95f03ab1d` at every batch size |
| the same without `--still` (experts move between VRAM and RAM as they run) | the same picks, tokens and KL | `29eeef05169b0f04` |
| the same, `--batch 46 --trades 0` | the same | `15ee193a62a6592b` |
| the indexer at a budget of 8, 49 positions, step and `--batch 49` | all 1,960 picks; 49 of 49; KL −2.7e-9; within 3.0e-6 | `ab9d8fa397960c8b` both |
| the prose prompt and the engine's exact reply, 94 positions, step and `--batch 94` | all 3,760 picks; 94 of 94; KL −7.2e-10; within 4.5e-6. The 48 tokens the engine wrote are the lab's most likely at each of the 48 positions (the first leads the second by 1.02 nats at least) | `46df262d3e0cafc5` both, and with `--ram-gb 4` (7% of the picks from the drive) |
| the same at `--vram-gb 4 --ram-gb 4 --batch 94` (26% of the picks from the drive) | the same | `0de40592d5e2ce7e` |
| the head on its check file, 94 rows of 3 steps | every draft, every list of ten in order and every set of experts the lab's at every step; log-probabilities within 5.2e-5; the GPU's ten best the CPU's at 282 of 282 steps; its cache the same bits filled by the chains and in runs of 8 | cache `eed15236e4922751` |
| going back to position 40 of the code prompt, without and with the head | the same picks and the same bits of the reply's logits as from zero | `ef9e70d34fde17a3` both |

A wrong engine looks different: the indexer's file read without `--top-k 8` (a budget of 2,048,
so every position is read where the lab's pass read 8) gives 1,172 of 1,960 picks other than the lab's,
the first at token 11, layer 4, and KL 0.14.

**Flash-Next's gates** print the hashes `CONTRIBUTING.md` lists, on the same commit (that section's
commands): the loader's changes do not reach its files (its main file has no
`nextn_predict_layers`, its n-gram table is Q4_0 in the embedding's file, its head Q4_0, its template
Flash-Next's).

## Speeds

`$E run` writes 250 tokens after a prompt, the most likely each time, as chat.sh's words start the
engine: a context of 32,768, 24 GB of RAM for experts, 1.2 GB of VRAM left to other programs, and the
experts' VRAM buffers not mapped for the CPU (`KEYHOLE_BAR=0`, next section):

```
KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_TIMES=1 $E run $MQ4 $C4/warm-wiki-1200.bin PROMPT --tokens 250 --ctx 32768 --ram-gb 24 [--no-wait 0] [--head $HEAD4]
```

The code reply three rounds, the four modes in turn (the second round in the other order); the
prose reply two:

| mode | the code reply (`$F/qwen-code-prompt.bin`, 1,354 tokens) | the prose reply (`$F/qwen-ref-prose-tokens.bin`, 46) |
|---|---|---|
| exact | 71.6, 72.4, 71.9 tok/s | 67.6, 69.5 |
| exact, with the head | 80.2, 80.3, 77.8 (2.14 tokens a pass, 133 of 146 drafts kept) | 70.3, 72.5 (2.00 a pass) |
| never waiting (`--no-wait 0`) | 73.8, 73.0, 72.8 | 73.8, 74.1 |
| never waiting, with the head | 77.0, 76.9, 73.1 (2.55 tokens a pass, 152 of 209 to 217 kept) | 73.9, 74.4 (2.36 a pass) |

The code prompt was read at 387 to 452 tok/s. At the load VRAM held 3,225 experts without the head
and 2,680 with it, RAM 7,154: 9,834 to 10,379 of the 10,240, so a written token read 0.0 to 0.7
experts a token from the drive, and never waiting has almost nothing to stand in for. It gains 2%
without the head on the code reply and 8% on the prose one; with the head it drafts more (up to
three a pass where exact mode drafts fewer) and is no faster than exact mode with the head on the code
reply.

**The tokens.** Exact mode wrote the same 250 tokens in every round of the code reply and of the
prose reply. With the head it wrote them in two rounds of three on the code reply and in both of the
prose reply; in the third it parted from them at written token 162 (10027 for 75). The VRAM held
other experts in that run (the moves follow the reads), and an expert computed by the GPU and by
the CPU differ in their last bits; with the VRAM pinned (`--vram-gb 8`, one run each) the reply with
the head and without it are the same 250 tokens. Never waiting without the head wrote exact mode's
code reply three times and another prose reply; with the head another reply each time.

**Where a token's time goes**, exact, the code reply, round 1 (`KEYHOLE_TIMES=1`): on the GPU's
clock 12.6 ms a token: the layers up to their picks 5.65, the shared and VRAM experts 4.27 (14.1 us a
VRAM expert), idle until the CPU's sums 1.71, the output 1.00; on the CPU's, 51.6 us an expert of RAM.

## VRAM the CPU writes

Where the GPU has a copy engine and the CPU may write VRAM, the engine makes the experts' buffers
mapped so that a move is packed straight into its slot (`Qwen4::moves_dma`, results/qwen.md, "The
moves packed straight into VRAM"). For this model, past about 2,900 experts in VRAM (9.7 GB) the
mapped buffers make the GPU's experts slow: exact, the code reply, VRAM as full as the budget allows
(`--vram-gb 15`, 0.5 GB spare, 3,404 to 3,435 experts), two rounds each:

| | tok/s | the GPU's shared and VRAM experts, ms a token |
|---|---|---|
| mapped | 52.68, 52.71 | 9.34 (107 to 112 us a layer, 16.7 to 17.5 us a VRAM expert) |
| not mapped (`KEYHOLE_BAR=0`) | 72.90, 73.42 | 4.31, 4.33 (5 us a layer, 14.1 to 14.2 us a VRAM expert) |

With the buffers mapped, one run each at a VRAM pin (`--vram-gb G`, 0.5 GB spare): without the head
2 GB 55.2, 4 GB 65.9, 6 GB 69.7, 7 GB 70.5, 8 GB 71.3 and 71.5, 9 GB 72.1, 10 GB 52.9, all 52.8 tok/s;
with it 6 GB 77.9, 7 GB 78.9, 8 GB 80.6, 9 GB 71.6, all (2,890 experts) 68.8. Never waiting with
the head at chat.sh's spare: not mapped 77.2 and 78.0 tok/s, mapped at 8 GB 75.5 and 75.3. So
`chat.sh`'s words for this model start the engine with `KEYHOLE_BAR=0`. Why a mapped buffer of
this size is slow was not looked into; Flash-Next's experts in VRAM take about 9.8 GB, near the
same size, and were not measured here.

## Two sessions in the app, exact mode: 75.5 and 67.4 tok/s (2026-12-04)

Two real sessions in the Keyhole app's own chat window, both in the mode `qwen4-35b-exact` (exact,
with the drafting head; `KEYHOLE_BAR=0`). The app's record of its loads names the mode and the
context of each; the engine's line "never waiting, the reads behind the token by ..." is printed in
every mode and says nothing of it (an exact session's lines of picks have no "stood in for"). Their
engine logs are kept as `results/cache/code-2026-12-04-app.log` and `code-2026-12-04-app2.log` (not
shipped) and read by `python -I lab/logparts.py`.

| | the first session | the second session |
|---|---|---|
| the engine as built at | `a58e47f` | `1a621e0` |
| context; experts in VRAM at the load | 98,304; 2,614 | 131,072; 2,531 |
| requests; tokens written | 20; 25,062 | 109; 81,097 |
| **written, tok/s** | **75.53** | **67.35** |
| at prompts under 16k, 16k to 32k, 32k to 48k | 78.16, 70.95, none | 70.67, 66.06, 66.85 |
| the longest prompt; sheds | 26,896; none | 49,014; 3 |
| passes; tokens a pass; drafts kept | 11,487; 2.12; 87.1% | 47,286; 1.71; 87.6% |
| the CPU's experts, us an expert | 56.1 | 55.0 |
| read | 2,556 tokens in 11.9 s | 73,400 tokens in 255.2 s (three re-reads after sheds) |

The second session is slower in the same bands by 7 to 10%: its larger context leaves 83 fewer experts
in VRAM at the load and takes more of them back as it fills, and it went deeper. Both are one mode, so
they say nothing of exact against never waiting.

**By the positions a pass checked**, ms a pass (the head drafts while its confidence stays at 0.7 or
above, so a pass checks one position when it drafts nothing):

| the first session | passes | tokens a pass | ms a pass | ms a token | drafting | the layers up to their picks | the GPU's experts | the GPU idle for the CPU's sums | the output |
|---|---|---|---|---|---|---|---|---|---|
| 1 position | 2,818 | 1.00 | 18.6 | 18.6 | 1.76 | 6.71 | 3.71 | 3.65 | 1.02 |
| 2 positions | 4,055 | 1.96 | 26.6 | 13.6 | 3.44 | 8.26 | 6.35 | 5.69 | 1.05 |
| 3 positions | 3,138 | 2.75 | 33.5 | 12.2 | 5.04 | 12.17 | 8.96 | 3.46 | 1.10 |
| 4 positions | 1,476 | 3.36 | 37.6 | 11.2 | 5.06 | 13.60 | 11.06 | 3.74 | 1.17 |

| the second session | passes | tokens a pass | ms a pass | ms a token | drafting | the layers up to their picks | the GPU's experts | the GPU idle for the CPU's sums | the output |
|---|---|---|---|---|---|---|---|---|---|
| 1 position | 20,705 | 1.00 | 18.0 | 18.0 | 1.77 | 6.79 | 3.90 | 2.91 | 1.02 |
| 2 positions | 16,883 | 1.94 | 27.4 | 14.1 | 3.47 | 8.35 | 6.29 | 6.32 | 1.05 |
| 3 positions | 7,551 | 2.70 | 36.3 | 13.4 | 5.12 | 12.36 | 8.37 | 6.51 | 1.10 |
| 4 positions | 2,147 | 3.27 | 42.7 | 13.1 | 5.09 | 13.83 | 9.91 | 9.64 | 1.18 |

- **Most passes are short.** 60% of the first session's passes and 80% of the second's checked one or
  two positions. A pass of one position takes 18.0 to 18.6 ms where a step without the head takes
  about 13.9 (72 tok/s on the code reply, above): the head's one step that drafts nothing (1.8 ms),
  and the path of a short run, on which the CPU encodes and submits the run's commands while it runs
  (3.3 to 3.6 ms a pass of one position, 6.2 to 6.4 of two, none in a run in halves).
- **A further position costs most of a step.** 8.0 to 9.4 ms for the second, 6.9 to 8.9 for the third,
  4.1 to 6.4 for the fourth: its experts are its own (8 of 256 a layer), a third of them computed
  by the CPU from RAM at 55 us each.
- **In the long passes both sides are busy.** A run in halves of the second session: the GPU 21.1 ms
  of work (the two halves' layers 12.4, their experts 8.7) and the CPU 20.8 (the experts RAM holds).

## The experts in 4 bits, and what a pass needs: 98 to 120 tok/s (2026-12-04)

The two sessions above say where a token's time goes on the 8-bit file: the CPU computes a third of a
token's experts from RAM at 55 us each (5 ms a token, the RAM's rate), and most passes are short.
What follows was measured with `engine run`, one run each, a rig job each; no control was run.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 [SWITCHES] $E run MODEL engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT \
    --tokens 600 --ctx 131072 --ram-gb 24 --batch 1024 [--head $HEAD4] [--temperature 1 --top-p 0.95 --top-k 20 --seed 1]
```

PROMPT is `$C/qwen-keep/chat.bin` (10,000 tokens of a session in the chat format: a system prompt
with tools, questions, calls, results, answers) or `$C/qwen-engine/code.bin` (the code prompt, 1,354
tokens). Without the sampling flags a run writes the most likely token.

**The file.** `MQ4E`, the 8-bit file with its routed experts in IQ4_NL and every other tensor as it
was, made by llama.cpp's own tool (b12977) in 445 s:

```
llama-quantize --allow-requantize --keep-split --tensor-type ffn_gate_exps=iq4_nl --tensor-type ffn_up_exps=iq4_nl \
    --tensor-type ffn_down_exps=iq4_nl $MQ4 $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL Q8_0 16
```

| file | bytes | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf` | 21,723,963,232 (38,232,743,776 in 8 bits) | `216a378946c5bd49c14f0da25df02e9c0d517d7b6b2e49779d7366453b8ad145` |
| `...-00002-of-00002.gguf`, the n-gram table | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`, the 8-bit file's own second part |

Its dry run converts the 123 tensors of the experts (41 blocks of three, the drafting block's
among them) and nothing else; the engine loads it with no change (it reads IQ4_NL experts as
Flash-Next's). An expert is 1.77 MB for 3.34.

**The gate**, against the lab's pass over the same file (`lab/qwen4.py run MQ4E
$F/qwen-ref-prose-tokens.json`, 16 s; `model-check`): `verify MQ4E $C4/warm-wiki-300.bin
$C4/iq4/model-check-prose.bin --vram-gb 9 --still` gives all 1,840 picks, the same most likely
token at 46 of 46, KL 1.3e-9, hash `7b1ae35bde8da98a`.

**How far from the 8-bit file.** The 8-bit file's exact run kept (`--save`, 250 tokens after the
code prompt and after the prose prompt, the most likely token, no head, `--ctx 32768`) and followed
by this file (`--follow`): the same most likely token at 241 of 249 positions (96.8%) with a mean KL
of 1.68e-2 on code, and at 243 of 249 (97.6%) with 3.86e-2 on prose. For scale, Flash-Next never
waiting against its exact mode: 97.2% and 94.8%, KL 1.35e-2 to 1.76e-2 (`results/qwen.md`). The
experts were requantized from the 8-bit file with no importance matrix; from the BF16 original, or
with one, was not tried.

**Speed.** The most likely token, 600 tokens, a context of 131,072 (the passes' costs are of one
position, two, three, four):

| after the session-like prompt | tok/s | experts in VRAM | picks from VRAM | ms a pass |
|---|---|---|---|---|
| 8 bits, no head | 72.67 | 3,202 | 77.3% | |
| 8 bits, the head as the launchers had it (halves, no warm-up) | 66.54 | 2,519 | 61.7% | 19.9, 27.6, 33.7, 38.6 |
| 8 bits, the head, `KEYHOLE_WARM=64 KEYHOLE_HEAD_LIST=65536` | **77.28** | 2,638 | 70.8% | 16.9, 23.6, 29.0, 35.4 |
| 4-bit experts, no head | 87.52 | 6,047 | 92.1% | |
| 4-bit experts, the head (halves) | 94.36 | 4,758 | 85.6% | 13.9, 18.7, 25.8, 28.6 |
| 4-bit experts, the head, `KEYHOLE_HALVES=0` | 98.46 | 4,758 | | 14.0, 18.6, 22.1, 24.0 |
| the same with `KEYHOLE_WARM=64` | 98.35 | 4,757 | | 14.0, 18.7, 21.8, 23.4 |
| 4-bit experts, the head, one piece, `KEYHOLE_HEAD_LIST=65536` | **101.61** | 4,982 | | 13.3, 17.0, 19.6, 21.0 |

| after the code prompt | tok/s | experts in VRAM | picks from VRAM | ms a pass |
|---|---|---|---|---|
| 4-bit experts, no head | 88.73 | 6,047 | 92.5% | |
| 4-bit experts, the head, `KEYHOLE_HALVES=0` | 110.81 | 4,758 | 88.0% | 14.7, 18.2, 22.0, 24.7 |
| the same with `KEYHOLE_HEAD_LIST=65536` | **120.30** | 4,982 | 88.9% | 13.9, 16.6, 19.6, 22.4 |
| the same as the first with the experts' VRAM mapped (`KEYHOLE_BAR=1`) | 107.56 | 4,758 | | 15.6, 18.7, 22.5, 25.2 |

Drawn as the server draws (seed 1), after the session-like prompt: 8 bits with the head 63.45
tok/s and without it 66.20; 4-bit experts without the head 91.02, with it 112.63, with
`KEYHOLE_HEAD_LIST=65536` 109.32 and with 32,768 104.33. Drawn texts part from run to run (a run's
sums follow where its experts sit, and a draw near a boundary falls the other way), and with the
text how often the head drafts: 15 to 49% of these runs' passes checked one position. So the
drawn runs are compared by what a pass of each length costs, not by their tok/s.

**A fault in these drawn runs, found on 2026-12-06.** `run` read the sampler's `--top-k 20` as the
attention's budget too, so they kept 20 positions of its 2,048 (`results/README.md`, "The drawn
runs' budget"): their tok/s are not the model's. With the file's budget, the 4-bit experts, the
head's 4-bit copy and its list of 65,536, at `--ctx 65536 --ram-gb 16` with `KEYHOLE_TABLE=1`:
131.52 and 135.37 tok/s after the session-like prompt, 261 passes of 2.30 tokens (44 of one
position, 112 of two, 73 of three), the same text both times with 5,388 and 5,387 experts in VRAM.
Two drawn runs of one build did not part here; the six above were not measured again.

- **The experts in 4 bits take the CPU out of the way.** VRAM holds 4,758 to 6,047 of the 10,240
  experts for 2,519 to 3,202 and serves 86 to 93% of the picks for 62 to 77%; the CPU's experts fall
  from 6.0 to 6.9 ms a pass of one position to 0.7 to 2.3. Without the head 87.5 tok/s for 72.7.
- **Then a run in halves loses.** With little left for the CPU to compute, the second half's read
  of the layers' weights is paid for nothing: a pass of three 25.8 ms in halves for 22.1 in one
  piece, of four 28.6 for 24.0. On the 8-bit file the halves and the piece are level (33.5 to 36.3
  ms a pass of three either way).
- **The head's drafts over 65,536 tokens** (`KEYHOLE_HEAD_LIST`): a draft step 0.9 to 1.0 ms for
  1.7 (its 508 MB output matrix is most of a step), 224 experts more in VRAM. On code the drafts
  are kept as before (1.93 tokens a pass of two for 1.94) and the reply gains 8.6%; after the
  session-like prompt a pass of two keeps 1.78 for 1.93 and the reply gains 3.2%.
- **The cache warm-up with the head** (`KEYHOLE_WARM=64`, which also puts a checking run in one
  piece): on the 8-bit file, where the GPU waits for the CPU in every layer, with the list a pass
  3 to 4 ms shorter and the reply 16% faster; on the 4-bit one, where it has no such wait, nothing.
- **Mapped VRAM** costs this file 3% as well (0.5 to 0.9 ms a pass).

**The head in 4 bits too** (`mtp-Qwen4-35B-A3B-Q4_0.gguf`, 1,069,870,560 bytes for 2,006,805,984:
`llama-quantize --allow-requantize --output-tensor-type q4_0 --token-embedding-type q4_0 ... Q4_0`,
3.5 s; the engine reads a Q4_0 head as Flash-Next's). With the 4-bit experts, one piece, the most
likely token: after the code prompt 115.00 tok/s for the 8-bit head's 110.81 (a pass 14.1, 17.1,
20.0 and 22.4 ms; a draft step 1.0 to 1.2 ms for 1.7; 5,143 experts in VRAM for 4,758), and with
the list 121.49 for 120.30 (13.6, 16.5, 19.3, 21.4 ms; 5,262 experts); after the session-like prompt
with the list 103.35 for 101.61 (12.9, 16.4, 19.5, 20.6 ms). Its drafts are kept about as often (a
pass of two wrote 1.91 to 1.95 tokens on code, 1.82 after the session-like prompt). Not checked:
this head against the lab's (`engine mtp` needs the lab's file for it); a wrong draft costs time,
not text.

So the launchers' and the app's words: `qwen4-35b-q4` (this file, with the head's 4-bit copy where it
is there, exact, the head,
`KEYHOLE_HALVES=0`, `KEYHOLE_HEAD_LIST=65536`, 16 GB of RAM, which hold every expert VRAM does not),
and for the 8-bit words `KEYHOLE_WARM=64` and `KEYHOLE_HEAD_LIST=65536`. With the 4-bit word's
settings and a context of 32,768 the engine loads 5,400 experts into VRAM.

**Where a token's time goes now** (4-bit experts, the head, one piece, the list; the most likely
token after the session-like prompt; 9.82 ms a token, 1.62 tokens a pass): the layers up to their
picks 4.33, the GPU's experts 2.11, drafting 0.96, the GPU idle for the CPU 0.92, the output 0.64,
the rest 0.87. Weighted by the second session's passes (44% of one position, 36% of two, 16% of
three, 4.5% of four), the costs of a pass without the list give 10.2 ms a token and with it 8.9;
by the first session's (25, 35, 27 and 13%), 9.0 and 7.9.

Not measured: a session with these settings; the files' answers on tasks; the never-waiting word
with the new switches.

## A session on the 4-bit word: 115.8 tok/s (2026-12-04)

A real session through the Keyhole app on `qwen4-35b-q4` at `eb49ac6` (the experts in 4 bits, the
head's 4-bit copy, one piece, the head's list; a context of 32,768), drawn as the server draws. Its
engine log, kept as `results/cache/code-2026-12-04-app3.log` (not shipped), read by `python -I
lab/logparts.py`: 5,502 experts in VRAM at the load; 20 requests wrote 31,096 tokens at **115.84
tok/s**, 8.63 ms a token (117.89 at prompts under 16k tokens, 113.46 from 16k to 32k; one shed). Per
token on the GPU's clock: the layers up to their picks 3.81, the experts 1.88, idle for the CPU 0.28,
the output 0.48. The CPU's experts 28.6 us each. The head: 15,250 passes, 2.00 tokens a pass, 85% of
its drafts kept. Prompts: 8,276 tokens read in 18.9 s.

| positions a pass checked | passes | tokens a pass | ms a pass | ms a token | drafting | layers | experts | idle | output |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3,949 | 1.00 | 13.1 | 13.1 | 0.89 | 6.70 | 2.67 | 0.47 | 1.01 |
| 2 | 6,010 | 1.93 | 17.1 | 8.9 | 1.48 | 8.36 | 4.00 | 0.52 | 1.03 |
| 3 | 4,025 | 2.68 | 20.1 | 7.5 | 2.15 | 9.22 | 5.03 | 0.75 | 1.08 |
| 4 | 1,266 | 3.22 | 21.9 | 6.8 | 2.16 | 9.87 | 5.79 | 1.00 | 1.14 |

A further position cost 4.0, 3.0 and 1.8 ms and wrote 0.93, 0.75 and 0.54 tokens more: 3.3 to 4.3 ms a
token gained, against the session's 8.63. So drafting deeper should pay on this file, where the
floor the head must keep (0.7, set for Flash-Next's exact mode, whose further positions read the
drive) stops most passes at one or two.

It does not: the later drafts are kept too rarely. The 4-bit word's settings, 600 tokens after the
code prompt, the most likely token, `--sure P` (one floor at every depth) and `--draft K`, one run
each (a context of 65,536):

| drafts, floor | tok/s | tokens a pass | ms a pass by the positions it checked (1, 2, 3, 4, 5) |
|---|---|---|---|
| 3, 0.7 (the word's) | 121.87 | 2.01 | 13.4, 16.2, 18.7, 21.1 |
| 3, 0.5 | 121.66 | 2.17 | 13.9, 16.5, 19.3, 20.7 |
| 3, 0.35 | 120.83 | 2.23 | 14.9, 16.2, 19.1, 20.5 |
| 3, 0.2 | 119.64 | 2.33 | 18.7, 16.1, 19.1, 20.5 |
| 5, 0.3 | 121.09 | 2.36 | 15.1, 16.3, 19.4, 21.5, 25.9 |
| 7, 0.3 | 119.76 | 2.36 | 16.1, 16.5, 19.6, 21.6, 26.1 |
| 7, 0.15 | 114.68 | 2.45 | (2) 17.0, 19.3, 21.6, 25.2 |

At a floor of 0.2, 55 to 57% of the drafts were kept; llama.cpp, which always drafts three with the
same head, kept 52% on the code reply's first 250 tokens (above: 2.57 tokens a pass). So the head's
acceptance is its own, not a different way of chaining its steps (llama.cpp's graph feeds a further
step the block's own hc-wide residual, as the engine does).

## After the ninth kernel pass and drafts copied from the context: 7.70 ms a token on code (2026-12-04)

`main` at `ac13066`: the kernels' ninth pass ([qwen-kernels.md](qwen-kernels.md)) and drafts copied
from the context ([qwen.md](qwen.md), "Drafts copied from the context"), both on by default. The
4-bit word's settings (exact, the head's 4-bit copy, one piece, the head's list, `--ram-gb 16`,
`--ctx 65536`), 600 tokens, the most likely token, one run each:

| prompt | tok/s | ms a token | tokens a pass | experts in VRAM |
|---|---|---|---|---|
| the code prompt (two runs) | 129.86, 129.89 | 7.70, 7.72 | 2.10 | 5,370 |
| the session-like prompt | 108.24 | 9.26 | 1.59 | 5,370 |
| the same, `KEYHOLE_LOOKUP=0` | 108.46 | 9.23 | 1.59 | 5,369 |
| `engine/fixtures/qwen4-35b-copy-again.bin` (a file written again) | 267.94 | 3.74 | 7.31 | 5,369 |
| `engine/fixtures/qwen4-35b-copy-edit.bin` (an edit's old lines) | 255.04 | 3.92 | 7.14 | 5,369 |

The code prompt meets the target of 7.7 ms a token; the session-like prompt, where little repeats
and the head's drafts are kept less, does not. There a pass of two positions costs 15.2 ms, of which
drafting is 1.32, the GPU's idle wait for the CPU's sums 1.00 (the CPU's experts are at RAM's rate,
some 29 us each), and the CPU's own steps between two runs (the rows, the first submission, the
picks, taking back) some 0.6.

**A scripted Claude Code session** (`lab/session.py session`: eight requests as Claude Code sends
them, its tools, fixed results, temperature 0, replies of 384 tokens at most), the 4-bit word's
settings with the embedding table in RAM (`a1cd186`, which also lets go of unused commands after a
run's first submission), against the engine before the night's merges (`9a12c15`), the same 1,018
tokens written:

```
KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_BAR=0 KEYHOLE_SPARE_GB=1.2 python -I lab/session.py session ENGINE OUT     $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf engine/fixtures/qwen4-35b-warm-wiki-1200.bin --ctx 32768 --ram-gb 16 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

| engine | written | the eight replies, tok/s |
|---|---|---|
| `9a12c15` | **123.8 tok/s** (8.2 s) | 101.6, 124.5, 115.8, 131.2, 135.7, 139.9, 130.6, 113.2 |
| `a1cd186` | **152.2 tok/s** (6.7 s, 6.57 ms a token) | 95.4, 156.4, 139.7, 166.3, 190.0, 215.1, 146.9, 120.0 |

Its replies are calls, edits of a file it has read among them, where copied drafts pay most.

At `4d5c1ad` (with the tenth kernel pass and the prompt's read of the same night), the same
session: 14.5 s in all where `9a12c15` took 17.9; reading 7.7 s for 9.6, and the 1,018 tokens
written at **154.2 tok/s** (6.48 ms a token). The same build on 600 tokens, the most likely token:
the code prompt 131.12 tok/s (7.63 ms a token by the passes), the session-like prompt 109.73 (9.11
ms); the session-like prompt's 10,000 tokens read at 679.26 tok/s, the code prompt's 1,354 at
571.92.

**The 8-bit word** (`qwen4-35b-exact`'s settings: `KEYHOLE_WARM=64 KEYHOLE_HEAD_LIST=65536
KEYHOLE_TABLE=1`, the 8-bit head, `--ram-gb 24`, `--ctx 65536`), the same build, 600 tokens, the
most likely token: the code prompt 103.73 tok/s, the session-like one 81.36 (2,695 experts in VRAM;
VRAM served 71.5 and 66.7% of the picks). The evening's runs of the same word wrote 66.5 to 77.3.

Flash-Next in exact mode with its head (the code prompt, 250 tokens, the most likely token): copied
drafts on, 32.75 tok/s; off, 33.14. Their further copies of the recurrent state take 170 experts of
VRAM there (2,205 to 2,035), and this prompt has nothing to copy.

## On llama.cpp

The same prompt and length on llama.cpp's server, one run each (2026-12-04), with llama.cpp's own
placement (`-fitt 1024`: it fits what it can into VRAM with 1,024 MiB spare and maps the rest of
the experts from the file), the code prompt's 1,354 tokens sent as tokens, 250 written at
temperature 0:

```
llama-server -m $MQ4 -fitt 1024 -c 4096 -np 1 --port 8091 [-md $HEAD4 --spec-type draft-mtp]
POST /completion {"prompt": [the 1,354 tokens], "n_predict": 250, "temperature": 0, "cache_prompt": false}
```

| llama.cpp | the prompt, tok/s | written, tok/s |
|---|---|---|
| b12675, with `--override-kv tokenizer.ggml.pre=str:qwen35` (it does not know the pre-tokenizer `qwen4`) | 31.5 | 14.9 |
| b12977 | 35.4 | 13.8 |
| b12977 with the head (`--spec-type draft-mtp`: 52% of its drafts kept, 2.57 tokens a pass) | 30.0 | 19.0 |

The engine on the same prompt (above) reads it at 387 to 452 tok/s and writes at 72 tok/s exact and
78 to 80 exact with the head. llama.cpp leaves the drafting block in the main file unused
("unused tensor blk.40.nextn...") and takes the head from its own file with `-md`. Not run: other
placements by hand (`--n-cpu-moe N`), or `--load-mode none`, which its log suggests but which would
load the 22 GB n-gram table into RAM.

## Not checked

- The model's answers: no task was given to it here, and the chat window, the server and Claude
  Code were not run with it (the launchers were edited, not run).
- Sessions: every speed here is of one prompt and a 250-token reply; a long context was not
  measured (its keys take VRAM from the experts, and then never waiting may matter more).
- How near the never-waiting replies are to exact mode's in KL; only whether the tokens are the same.
- The lab's lead of 10027 over 75 at the code reply's token 162, where two exact runs parted.

## A LoRA adapter on the 4-bit-experts file (2026-12-04)

`UnderTides/Qwen4-35B-A3B-Heretic-LoRA` at revision `5890aaed`, its file
`Qwen4-35B-A3B-Heretic-LoRA-f16.gguf` (2,101,024 bytes, SHA-256 `1a57b0cc…5664da4`): llama.cpp's
adapter format, architecture `qwen4exp`, rank 3, alpha 3, F16; 80 pairs on layers 0 to 39, for
`attn_output` (10), `ssm_out` (30) and `ffn_down_shexp` (40). None is a routed expert's, so every pair
merges into a tensor the GPU holds in Q8_0.

```
MODEL=Qwen4-35B-A3B-Q8_0-experts-IQ4_NL HEAD=mtp-Qwen4-35B-A3B-Q4_0.gguf RAM=16 CTX=32768 GREEDY=1 \
  run.sh heretic-q4 code 200 KEYHOLE_LORA=models/Qwen4-35B-A3B-Heretic-LoRA/Qwen4-35B-A3B-Heretic-LoRA-f16.gguf \
  KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1
KEYHOLE_LORA: 80 tensors merged from ...: rank 3, scale 1 (alpha 3), in 0.2 s
loaded in 10.8 s: 5212 experts in VRAM, room for 8979 in RAM (locked)
written: 200 tokens in 1.5 s = 132.58 tok/s
```

One run, the code prompt, the most likely token: as fast as without the adapter. Not checked: what it
changes in the replies, and how many of the head's drafts are kept over a session with it.

## An uncensored copy in the 4-bit-experts layout: 138.5 and 139.9 tok/s (2026-12-04)

OpenUncensored's `Qwen4-35B-A3B-Uncensored-Q8_0.gguf` (revision `81a0b3d8`, 59,402,710,592 bytes, SHA-256
`5bfd1e957ebb901c1737ba6253f1fa1aa4bf1047355a06c4903d48028eb3580f`, as its page gives it and as computed
here in 130 s), made into the layout of `qwen4-35b-q4` by the two commands of
[docs/qwen4-35b.md](../docs/qwen4-35b.md), section 10: `lab/gguf_retype.py` retyped 193 of 882
tensors in 90 s, and `llama-quantize` (b12977) put the 120 expert tensors (40 layers of three; the
file has no drafting block) in IQ4_NL in 434 s. Its quantization summary: 56,330.73 MiB (8.51 bits a
weight) to 40,970.73 MiB (6.19).

| file | bytes | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf` | 42,971,934,272 | `2272e6c6eff61aaab005379e8b380002aa876e73b1a5b20cb8548f32aebbb602` |

**Against the stock file in the same layout**, tensor by tensor (the stock file's two parts against
this one; a script that reads both headers and compares each tensor's bytes, 43 s): the 882 tensors
all have the stock file's names, shapes and types (the stock file has 30 more, the drafting block
`blk.40.*`). 793 are the stock file's bytes. The ones that are not:

| tensor | layers that differ | identical |
|---|---|---|
| `attn_output.weight` | 6: 11, 15, 19, 23, 27, 31 (the attention layers of 8 to 33) | 4 |
| `ssm_out.weight` | 20, in 8 to 33 (the linear attention's layers there) | 10 |
| `ffn_down_shexp.weight` | 26: 8 to 33 | 14 |
| `ffn_down_exps.weight` | 26: 8 to 33 | 14 |
| `ssm_a` | 11, from 0 to 36 | 19 |

The first four are the edit as its maker describes it: every weight that writes to the residual
stream in layers 8 to 33, and no other. The routed experts' gate and up matrices, which the edit
leaves alone, came out of `llama-quantize` as the stock file's IQ4_NL bytes in all 40 layers. `ssm_a`
(32 values a layer, F32) differs by one unit in the last place in one to three of its values in 11
layers: a rounding of the converter that made the copy, a relative difference under 1.1e-7.

**Speed**, the code prompt, the most likely token, 600 tokens, back to back in one sitting (the
command of this page's other 4-bit runs: `--ctx 65536 --ram-gb 16 --batch 1024 --head mtp-Qwen4-35B-A3B-Q4_0.gguf`,
`KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0`):

| file | loaded | experts in VRAM | prompt | written | the head's drafts kept |
|---|---|---|---|---|---|
| uncensored | 14.9 s | 5,207 | 518.9 tok/s | 138.48 tok/s | 310 of 346, 2.07 tokens a pass |
| stock | 10.9 s | 5,210 | 519.4 tok/s | 129.37 tok/s | 307 of 351, 2.05 tokens a pass |
| uncensored again | 10.2 s | 5,207 | 530.8 tok/s | 139.93 tok/s | 310 of 346, 2.07 tokens a pass |

The two runs of the uncensored file wrote the same 600 tokens. Its reply is another one than the
stock file's from the seventh token on, so the difference in speed is the replies', not the files':
the two files cost the same a token. The stock model's head keeps as many of its drafts on the edited
model as on the stock one. Not checked: refusals (the maker's figures are not repeated here), the
copy's quality on any benchmark, a session in the app.

## 16-bit keys and values at 120,000 positions: 95.2% the same most likely token, KL 8.3e-3 (2026-12-05)

The app's Qwen4-35B-A3B modes take a context of 262,144 only with `KEYHOLE_KV16=1`: 32-bit keys and
values there would take 10.7 GB of VRAM. How far 16 bits move the output, at a context both take:
the 4-bit-experts file, a prompt of the first 120,000 tokens of this repository's text (its docs and
the engine's source, put into tokens with `$E tokens MQ4E @FILE OUT`), a context of 131,072, 250
tokens written, the most likely token, no head:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 \
  $E run MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin p120k.bin --tokens 250 --ctx 131072 --ram-gb 16 --batch 1024 --save kv32.save
KEYHOLE_KV16=1 (the same) --follow kv32.save
```

| keys and values | loaded | VRAM used | the prompt | written | against 32 bits |
|---|---|---|---|---|---|
| 32 bits | 10.1 s, 6,100 experts in VRAM | 14.31 of 15.51 GB | 708.7 tok/s | 80.06 tok/s | |
| 16 bits | 10.5 s, 6,250 experts in VRAM | 14.54 of 15.74 GB | 714.1 tok/s | 89.47 tok/s | the same most likely token at 237 of 249 (95.2%), KL 8.31e-3 |

The KL is about half what the 4-bit experts cost against the 8-bit file on this page (1.68e-2 and
3.86e-2), and above Flash-Next's 16-bit keys at short contexts (5.2e-3 on code, 3.7e-3 on prose:
`results/qwen-lossy.md`). Written, 16 bits are 12% faster at this length, and not by the attention's
reads: the GPU's layers up to their picks took 5.88 ms a token with 32-bit keys and 6.13 with 16-bit
(`KEYHOLE_TIMES`). The difference is the experts. A load gives the keys of a full context the VRAM of
experts that leave as the context fills: 3,000 of the 32-bit load's 6,100, 1,500 of the 16-bit load's
6,250. At 120,000 positions VRAM served 87.9% of the written picks with 32-bit keys and 95.1% with
16-bit, the CPU's experts took 2.7 and 1.0 ms a token, and the GPU waited for them 2.08 and 0.69 ms.
One run each. Not checked: positions past 131,072, where 32 bits do not fit; prose or a conversation
in the chat format as the prompt.

The same runs' timings give the GPU's longest work at this length: a layer of a piece of 1,024
positions took at most 75.8 ms from its start to the next layer's (a pair of pieces 3.09 s for all 40
layers), and each layer's work is submitted on its own, as the CPU reads each layer's picks before
the next. Windows resets a GPU engine whose work runs past 2 s (TDR): the engine's reading of a long
prompt stays far under it, which makes the engine's own work an unlikely cause of the resets seen on
this PC on 2026-12-04, some of which came with no engine running.

## What a long context costs a token: the experts the keys push out of VRAM (2026-12-05)

A real session of Claude Code on the engine: the 4-bit-experts word with its head, a context of
262,144 with 16-bit keys, no shed; 262 requests, 269,694 tokens written at 119.43 tok/s, prompts of
up to 253,611 tokens. Its load: 4,934 experts in VRAM, "3020 of the experts in VRAM are where a full
context's keys and values go: they leave as it fills, a buffer's one every 1728 positions, and 1914
stay". By the prompt's length (`python -I lab/logparts.py LOG`; ms a token):

| prompt | under 16k | 16k to 32k | 32k to 48k | 48k to 100k | 100k and more |
|---|---|---|---|---|---|
| requests | 9 | 34 | 24 | 55 | 140 |
| written, tok/s | 130.60 | 121.59 | 116.40 | 126.09 | 115.22 |
| GPU: the layers up to their picks | 3.40 | 3.72 | 3.93 | 3.48 | 3.59 |
| GPU: idle until the CPU's sums | 0.53 | 0.44 | 0.41 | 0.62 | 1.34 |
| CPU: the experts that are there | 0.76 | 0.92 | 0.91 | 1.13 | 1.95 |

The 42 requests with prompts of 200,000 tokens or more wrote 108.6 tok/s. The GPU's own layers grew
by 0.19 ms a token from the shortest prompts to the longest; the GPU's wait for the CPU's experts
grew by 0.81, and the CPU's experts by 1.19, as the keys took the room of experts that VRAM had
served (the middle columns mix replies of other kinds: code is written faster than prose).

The kernels that grow with the context, alone (kbench, random weights in this model's shapes, a step
of one position with a timestamp after every kernel, 32-bit keys; `KBENCH_MODEL=35b kbench step POS 1
5`), ms for all ten sparse-attention layers:

| position | 1,000 | 131,072 | 250,000 |
|---|---|---|---|
| the indexer's scores | 0.055 | 0.427 | 0.695 |
| the indexer's choice | 0.056 | 0.272 | 0.270 |
| the attention's scores | 0.184 | 0.282 | 0.247 |
| the attention's sums | 0.283 | 0.535 | 0.485 |

The indexer reads every block's pooled key, 167.8 MB at 131,072 and 320 MB at 250,000 (393 and 461
GB/s); past 2,050 positions the attention reads its 2,048 chosen positions however long the context.
At 250,000 the step's other kernels were slower too (32.5 ms in all against 15.7 at 131,072): keys
and values for 250,065 positions in 32 bits do not fit the card beside the weights, so that total is
not a figure of the engine.

A kernel reads blocks of keys and values from RAM over the card's link at 25 to 28 GB/s for lists of
64 blocks of 16 KB or more, 5 us for a single block, and copies them exactly (`kbench hostgather`, 0
of 8,388,608 words different): the rate a context's old positions kept in RAM would be fetched at.

## A round on reading and writing: 848 tok/s read, 5% more written, like for like (2026-12-06)

Five changes went in together, each with its own section or record: a prompt's read no longer
waits for the next piece's n-gram rows nor for RAM's room (`results/qwen-read.md`, "Qwen4-35B-A3B's
read by length, and where a layer waits"); the moves that arrive late (the next section); a
checking run's commands made ahead (the section after it); the VRAM experts' IQ4_NL levels from
workgroup memory (`results/qwen-kernels.md`, "The sixteenth pass"); and for unsloth's files the
slots of each layer's size (`results/quants.md`). This section is all of them measured at once:
the build before them (`1563cf3`, which has the slots) against the build with all (`97ceee3`). No
control was run.

**How two builds are compared here: both follow one kept text.** A written text depends on which
experts VRAM holds: where an expert is computed moves the last bits, and now and then a near tie
among a router's picks falls the other way. What VRAM holds depends on the GPU memory that is free
at the load, even with `--vram-gb` set, because the room the context's keys move experts into
differs: two runs of one build with the same 5,312 experts in VRAM at the load wrote two texts (at
the keys' fifth slot one had 20 experts leave VRAM and the other none), and the texts drawn from
this one prompt ran from 106 to 147 tok/s on one build, by how many of their passes carry drafts.
The late moves change what VRAM holds at every token, so the two builds never write the same text
of themselves. So one run keeps its text (`--save`) and every run compared writes that text
(`--follow`, with the drawn flags, so that the head's floor is the drawn one): the passes are then
the same passes. Keeping every token's logits costs each run alike. Two such runs of one build
differ by 0.3%. Both executables are run from the same folder: one run from a git worktree's own
target folder read prompts 3% slower than the same code run from elsewhere (cause not found).

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 \
  --head $HEAD4Q --temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT.bin [--vram-gb 7]
# KEPT.bin: the new build's run of the same command with --save KEPT.bin in place of --follow
```

The two builds in turn in one rig job, the session-like prompt of 10,000 tokens, 600 tokens:

| build | experts in VRAM | written, tok/s | read, tok/s | RAM's share of the written picks | ms a pass of 1, 2, 3, 4 positions | the GPU idle for the CPU's sums, ms a token |
|---|---|---|---|---|---|---|
| before | 5,410 | 102.27, 102.58 | 799.29, 800.03 | 9.5% | 11.8, 15.5, 17.6, 18.4 | 0.68, 0.67 |
| after | 5,410 | **107.51** (106.70 in the run that kept the text) | **848.05** (824.68) | 7.1% | 11.3, 14.5, 16.8, 18.5 | 0.60 |
| before, `--vram-gb 7` | 3,955 | 97.16, 97.20 | 784.93, 785.56 | 17.1% | 12.2, 16.4, 18.9, 20.4 | 1.19, 1.19 |
| after, `--vram-gb 7` | 3,955 | **102.37, 102.50** | **827.82, 827.84** | 12.4% | 11.8, 15.3, 18.0, 19.3 | 0.96, 0.96 |

- Written 5.0% faster with VRAM's usual share and 5.4% with 3,955 experts in VRAM, which is where a
  long context leaves it ("What a long context costs a token"); the read 6.0% and 5.4%.
- The kept text is one with few drafts: 427 passes of 1.41 tokens (247 of one position, 123 of two,
  41 of three, 11 of four). A drawn text of the same prompt with more (273 passes of 2.20 tokens)
  was written at 131.28 tok/s by the build before and at 139.11 and 137.55 by a build with all but
  the late moves (`5f26ffd`), the same text in those three runs: its passes of one, two, three and
  four positions 13.3, 15.6, 17.9 and 20.0 ms before and 13.0, 14.6, 17.0 and 19.7 after.
- A pass of the new build on the kept text, ms (the GPU's clock, then what is around the layers on
  the CPU's):

| positions | passes | drafting | the layers up to their picks | shared and VRAM experts | idle for the CPU's sums | the output | the rows, the read-ahead, to the first submission, the moves, until the logits are in RAM, copying them |
|---|---|---|---|---|---|---|---|
| 1 | 247 | 0.29 | 6.13 | 1.95 | 0.75 | 1.04 | 0.14, 0.08, 0.19, 0.12, 0.55, 0.05 |
| 2 | 123 | 0.82 | 6.67 | 2.65 | 1.08 | 1.06 | 0.15, 0.08, 0.21, 0.08, 0.60, 0.09 |
| 3 | 41 | 1.37 | 7.76 | 3.28 | 1.66 | 1.11 | 0.16, 0.10, 0.25, 0.11, 0.54, 0.14 |
| 4 | 11 | 1.23 | 8.45 | 3.98 | 1.99 | 1.16 | 0.25, 0.09, 0.14, 0.04, 0.94, 0.22 |

  A pass's first position costs 11.3 ms and each further one 2 to 3: the tokens a pass writes are
  what multiplies. The CPU's experts took 25 us a call and 27.5 us an expert (RAM's rate), and
  after its picks a pass waits for them in every layer where the token picked one of RAM's
  or more: a run of one position idled 0.75 ms, of it 0.39 where the CPU's part was longer than the
  GPU's experts, 0.15 where the CPU came late for its picks, and 0.22 the hand-off itself.

**A scripted session against the server** (`lab/session.py`'s eight requests of Claude Code's
shape, temperature 0, a context of 32,768, the same eight replies from both builds):

```
KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 \
  bash rig.sh WHO 170 $PYCPU -I lab/session.py session $E OUT $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin \
  --ctx 32768 --ram-gb 16 --head $HEAD4Q
```

| build | the session | reading | writing | written |
|---|---|---|---|---|
| before | 13.6 s | 7.0 s | 6.5 s | 1,018 tokens at 157.3 tok/s |
| after | 13.0 s | 6.6 s | 6.3 s | 1,018 tokens at 161.8 tok/s |

Its reads are 1,241 tokens from zero (2.49 to 2.31 s), 2,103 (2.65 to 2.61 s), 630 (1.34 to 1.14 s),
153 (0.30 and 0.34 s) and four of 15 to 28 tokens (0.04 to 0.07 s each): a session reads pieces of
tens to two thousand tokens, at 450 to 800 tok/s, and reading takes as long as writing.

**The gates on `97ceee3`**, one run each unless said (`results/README.md`, "The gates"): the unit
tests 168 passed; the 8-bit file `c01cb1a95f03ab1d` a token at a time, `--batch 4` and `--batch
46`, its head's cache `eed15236e4922751`, the budget of 8 `ab9d8fa397960c8b`, the prompt with the
engine's reply `46df262d3e0cafc5`; the 4-bit-experts file `7b1ae35bde8da98a` (also `--batch 46`);
UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M `60a33d67c58763ac` (also
`--batch 46`) and `df8e07a8ebf5956c` with `--batch 46 --long 1 --scratch-from 1`; UD-Q4_K_XL
`381635b3faf68f69` and UD-Q5_K_XL `5cf04e8ebdc5db2d` (both also `--batch 46`), UD-Q6_K_XL
`0327825f23a1ce3d`; Flash-Next `f6619eb5c28cdb77` (also `--batch 46`), with experts moving
`17824bbef4fa73ec`, `--batch 46 --trades 0` `af0aea7703ac6ea4`, `back` `2ccb92608d152a86`, the
budget of 8 `0887f49479e0968f`. With experts moving, the 35B's two files print the late moves'
hashes, twice each the same (the next section).

**Not checked:** unsloth's files on this build; a real session at a long context; Flash-Next's
speed (its gates hold, and its moves are as they were); the drawn profile of a served session.

## The moves that arrive late (2026-12-06)

A written token's moves held its pass up. Before a checking run the pass waited for the packer and
the copy engine; a pass of one position packed its moves behind its output, on the CPU's path to
the logits. On the chat prompt (10,000 tokens, 600 written, the head, the 4-bit word's settings)
that was 0.3 to 0.5 ms a pass at 2 moves a step, and about a millisecond at 8.

Where RAM holds every expert VRAM lacks (this file at 16 GB of RAM: 8,979 slots for 4,852 to 7,415
lacking), a call of `trade` now settles its moves where it did, by the same rule. The expert that
leaves VRAM leaves the tables at once, as before. The one that comes stays RAM's, pinned there, and
the CPU computes it from RAM meanwhile. A thread of its own packs it over the pool once the next
run's layers are done (while the GPU computes the output and the head drafts the next pass, when
the CPU's experts do not run), and the copy engine copies it into the slot the other left, which
no run reads. It becomes VRAM's at the start of the second run of the model after the run whose
picks moved it: one run later than before, at a fixed point whatever the copies took, so that
which experts VRAM holds at each token follows from the tokens alone. A run waits there for a copy
that is late. Before anything else that reads or changes which slot an expert is in (a batch and
each of its pieces, the keys' room, the rows lent back, a restart), every move on its way is made
VRAM's at once. With RAM holding every expert, none that leaves is read from the drive again, so a
step moves up to 8 in exact mode too (`LATE_MOVES`). Elsewhere (Flash-Next, the 8-bit file, a small
RAM) the moves are as before. `KEYHOLE_LATE=0` gives the old timing everywhere
(`engine/src/qwen4/moves.rs`, `Late`).

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 \
  --head $HEAD4Q [--temperature 1 --top-p 0.95 --top-k 20 --seed 1] [--vram-gb G] [--moves N] [--follow KEPT.bin]
```

**Like for like on one kept drawn text** (`--follow`, both builds run from the same folder, in turn
in one rig job; the build before against the build with the late moves, as merged with the
session's other changes of the day):

| experts in VRAM | written, tok/s | read, tok/s | RAM's share of the written picks | a pass of 1, 2, 3 positions, ms |
|---|---|---|---|---|
| 5,410, before | 102.27, 102.58 | 799.3, 800.0 | 9.5% | 11.8, 15.5, 17.6 |
| 5,410, after | 107.51 (106.70 keeping the text) | 848.1 | 7.1% | 11.3, 14.5, 16.8 |
| 3,955, before | 97.16, 97.20 | 784.9, 785.6 | 17.1% | 12.2, 16.4, 18.9 |
| 3,955, after | 102.37, 102.50 | 827.8, 827.8 | 12.4% | 11.8, 15.3, 18.0 |

(The read and part of the written speed come from the other changes merged beside this one; RAM's
share of the written picks is this change's.)

**The late moves alone**, one run each beside the build before in the same job, the most likely
token (each run its own text, so read the shares and the passes' parts before the tok/s):

| experts in VRAM | 2 a step at once | 8 a step, late | 16 a step, late |
|---|---|---|---|
| 5,388 | 107.84 tok/s, RAM 11.9% of the picks | 112.90, 8.0% | 114.53, 7.7% |
| 3,955 | 92.44, 20.1% | 100.30, 13.4% | |
| 2,825 | 94.67, 27.4% | 104.98, 18.0% | 101.72, 16.5% |

Drawn as the server draws: 3,955 experts 107.30 tok/s (13.5%) against 99.38 (23.4%); 5,388 141.94
(11.0%) against 142.05 (11.7%), a reply that gains little from any move. With 8 a step on both
sides (3,955): the late moves 104.86 tok/s against 99.48, a pass of 1, 2, 3 positions 11.7, 15.1,
18.0 ms against 12.4, 15.9, 19.0; the pass waited 0.00 ms for the packer and 0.05 for the copy
engine against 0.49 and 0.16.

- **A pass of one position** drafts in 0.08 to 0.10 ms where it took 0.36 to 0.47, and spends 1.06
  to 1.10 ms after its layers where it spent 1.42 to 1.51.
- **The packing stays out of the CPU's experts' way.** KEYHOLE_TIMES counts the thread's jobs
  packed while a run's layers were under way: 1 of 249 to 404 in every run. A job packed in 0.5 to
  1.1 ms and its copies were done 1.0 to 1.7 ms after it began; a run waited 0.04 to 0.06 ms a pass
  for one that was late (0.11 at 16 a step).
- **What arriving a run later costs**, replayed through a copy of the rule on recorded routing (the
  passes' sizes as the engine wrote them): 0.2 to 0.6 points of the written picks on the most likely
  token's text, 0.3 to 1.0 on a drawn one. The replay's 8.21% at 5,388 experts against the engine's
  8.0%.
- **Exact.** Where an expert is computed moves the last bits and no pick. The `--still` gates print
  their hashes. With experts moving, UD-Q4_K_M prints `1473da52e9df4fdb` (306 moves; `KEYHOLE_LATE=0`
  `21dc5e3f7572de96`, 88 moves) and the 4-bit-experts file `8186ed5c33755dce` (217 moves;
  `KEYHOLE_LATE=0` `ff090eeae4de6577`, 87 moves), each twice, every one of the 1,840 picks the lab's
  and the KL as without moves (-6.7e-10, 1.3e-9). Going back with moves on their way (`back $MQ4E
  ... --vram-gb 9 --batch 4 --tokens 8 --at 40` without `--still`): all 600 and all 1,600 picks the
  same, KL 3.7e-13, `caaf998d712c834d` twice (before: `8fa68682b17d37be`). The keys' room with experts
  moving (`KEYHOLE_ROOM_X=100 verify $MQ4E ... --vram-gb 9 --ctx 32768`): all 1,840 picks, KL 1.3e-9,
  `1d6181e634248dc2` twice (the room's steps make the moves on their way VRAM's at once, so the hash is
  not the gate's; with 1,000: `f5cf17a022b9b4db`). Flash-Next's gates with experts moving are
  unchanged (`17824bbef4fa73ec`, `af0aea7703ac6ea4`): RAM lacks the room there. A scripted session of
  Claude Code against `engine serve` ran.
- **Not measured:** a session at a long context, where the gain is largest (the keys take VRAM's
  room); the K-quant files' speed; the moves packed straight into VRAM (`KEYHOLE_BAR=1`).

## A checking run's commands made ahead, and the logits no longer held up (2026-12-06)

KEYHOLE_TIMES now prints where the GPU's wait for the CPU's sums goes, layer by layer (`Times::hand_report`:
by the positions of the run and the experts the CPU computed in the layer). On the 4-bit word's settings, the
session-like prompt, 600 tokens, the most likely token, main `8c85b42`:

| run | the GPU idle for the CPU, ms a run | of it: the CPU's experts longer than the GPU's | the CPU late for picks already there | the rest (the event there and back) |
|---|---|---|---|---|
| one position (its commands made ahead, one submission) | 0.80 to 1.06 | 0.59 to 0.83 | 0.035 to 0.04 | 0.17 to 0.20 |
| a checking run of two (made as it ran, in six submissions) | 1.82 to 2.24 | 0.92 to 1.25 | 0.69 to 0.75 | 0.21 to 0.25 |
| of three | 1.19 to 1.42 | 0.60 to 0.77 | 0.34 to 0.40 | 0.25 |

- The event there and back cost 9.4 to 11 us a layer where the GPU waited.
- A checking run's CPU came late at the layer before each of its own submissions was due: layers 2, 6 and 14
  were late in 78, 75 and 75 of 97 runs of two, where the CPU spent 275 us between two of its parts (the rest of
  the next submission's layers, and the submission) for the GPU's 156.
- Each of the five later submissions cost the GPU some 70 us: up to the picks at layers 1, 3, 7, 15 and 31, a
  run of two took 79 to 81 us more than a run of one position at the same layer (12.4 more at the other layers),
  a run of three 106 to 115 (36 elsewhere): 0.34 to 0.37 ms a checking run.
- The CPU's experts, one position: 41.3 us for one expert, 64.2 for two, 91.1 for three, 117.8 for four, 145.3
  for five, where the GPU's shared and VRAM experts take some 51 us a layer: the CPU's part is longer at the
  layers where two or more of the picks are in RAM.
- After a run of one position the output ended 1.03 ms after the CPU's last sum, the guess's part was done at
  1.14 and the logits were mapped at 1.32: the first poll of the device after the run let go of its finished
  command buffer of 40 layers (wgpu does so once it sees a submission done), some 0.2 to 0.25 ms of the CPU.

Built (main `97ceee3`):

- The next step's commands and those of a pass's checking runs of two and three positions are kept made ahead,
  for any position, a layer of them after each of a run's CPU parts; each run uses one at most and makes it again
  meanwhile (`KEYHOLE_MADE_RUNS=1`: the next step's only, as before). A checking run that finds its commands made
  goes to the GPU in one submission, and its CPU does nothing but its parts of the layers: 96 of 97 runs of two
  and 64 of 65 of three found them.
- A run made ahead has its last layer's join and its output in a command buffer of their own, submitted after its
  layers' (`KEYHOLE_TAIL=0`: in one), so that a submission while the GPU computes the output lets go of the
  layers' buffer, not the read of the logits after it.
- The logits are asked for before the guess's part, whose wait for the GPU's most likely token now polls the
  device.

The same commands in the same order: every gate prints its hash.

Main (`8c85b42` with the `run --top-k` fix) against the build, in turn in one job, the same written tokens:

| | tok/s | ms a pass of one, two, three positions | layers up to the picks, runs of two and three | ms from the layers to the logits in RAM, one, two, three |
|---|---|---|---|---|
| main | 108.04, 108.04 | 12.1, 15.9, 17.5; 12.2, 16.1, 17.0 | 6.94, 7.92; 6.91, 7.92 | 0.80, 0.93, 1.00 |
| the build | 111.00, 108.05 | 12.0, 15.0, 16.8; 12.0, 16.2, 17.4 | 6.61, 7.61 | 0.42, 0.67 to 0.69, 0.80 |

On the code prompt 133.08 and 129.64 tok/s against 130.94 and 134.94. The CPU's experts moved by up to 1.4 ms a
pass between runs of one job that day, so pairs of tok/s differ by up to 5%. Following one kept drawn text
(`--follow`) with every change of that night merged, a pass of two positions went from 15.5 to 14.5 ms (one 11.8
to 11.3, three 17.6 to 16.8), the reply from 102.3 and 102.6 tok/s to 107.5.

What the build costs: the next pass's first draft step, which starts once the GPU has found the most likely token
behind the output, is now waited for (0.00 to 0.07 ms a pass to 0.09 to 0.12), and the tail's own submission
starts the output 0.035 ms later where the GPU did not wait for the last sum anyway. What is left: a layer of the
next runs' commands takes the CPU a median 52 to 66 us, but over 150 us at 2 to 2.3% of them (the longest 1 to
1.5 ms), and the CPU is then late for its picks; a run made ahead was still late 0.07 to 0.67 ms.

Not checked: the server's sessions, the never-waiting word, Flash-Next's speed (its gates pass).

## The head's drafts against the sampler's draws: the head is the limit (2026-12-06, evening)

Where the tokens are drawn, a sampler that takes one number a token from a known state says ahead which number
the k-th next token will be drawn with (`Sampler::draws`, `Draws::pick`: over a whole vocabulary the sampler's
own token, a unit test). `engine run` gives the engine those numbers before each pass, from the seed, also where
it follows a kept text (whose tokens were drawn with the same numbers: drawn again from a follow run's logits,
599 of 600 are the kept tokens), and with KEYHOLE_TIMES every draft step of the head is set against the token
then written (`Times::couple_report`).

The kept drawn reply of the session-like prompt (600 tokens, temperature 1, top-p 0.95, top-k 20, seed 1),
followed on main `97ceee3` with this account, the head's floor where tokens are drawn (0.8):

| the pass's first draft step | steps | the head's most likely was written | the token the draw takes from the head's ten was written |
|---|---|---|---|
| a draft made (the head at 0.8 or more) | 179 | 68.2% | 68.7% |
| none made | 247 | 12.1% | 13.0% |
| all | 426 | 35.7% | 36.4% |

At the second step, where a draft was made: 78.7% and 72.3% (47 steps). By the head's probability of its most
likely token among its ten: under 0.3, 2%; 0.3 to 0.5, 8.5% and 9.2%; 0.5 to 0.8, 25.8% and 21.4%; 0.8 to 0.95,
48.1% both; 0.95 or more, 86.8% both. The model's own ten most likely tokens at each position, as a drafter whose
distribution were the model's: its most likely was written at 460 of 600, the draw's token from its ten at 549,
from its twenty at 599. So the draw's number would make a perfect drafter's drafts nearly always stay, but this
head's distribution is too far from the model's where it is unsure for the number to help: its most likely is
written at 12% of those steps where the model's own is written at 77% of all. A draft there costs a pass's second
position (3.7 ms) and saves a pass (11.5 ms) where it stays, so it pays from some 32% kept. Not built.

## What a drawn pass spends around its layers: three fixed costs down (2026-12-06, night)

A served session of 262 requests at a context of 262,144 with 16-bit keys, drawn as the server draws, made
131,664 passes for 269,308 tokens: 2.05 tokens a pass, and a pass's first position costs four of its further
ones, so 0.1 ms off every pass is 0.6% of its writing. Three of a pass's fixed costs were taken down, each with a
switch that turns it off. The kept drawn reply of the session-like prompt (600 tokens, temperature 1, top-p 0.95,
top-k 20, seed 1) followed with `--follow`, main `97ceee3` and the build in turn in one job, both with 5,407
experts in VRAM; and the same prompt drawn at seed 1 without following, where both builds wrote the same text
(md5 `940f362a2fa9`).

- **The next runs' commands on a thread of their own** (`KEYHOLE_MAKER=0`: between the run's CPU parts, as
  before). Made a layer at a time between a run's CPU parts, they took the CPU over 150 us at 2.5% of layers
  (99th percentile 322 us, the longest 1.05 ms), and the CPU then came late for its picks: 0.16 ms a run of one
  position, 0.29 of two, 0.52 of three, 0.89 of four. A thread of its own makes them now, the encoders and the
  CPU's part borrowing the model's fields apart (`Enc`, `CpuPart`); the run's own thread does nothing but its
  CPU parts. Late 0.06, 0.16, 0.38 and 0.26 ms a run; the GPU's wait for the CPU's sums 1.11, 1.55, 2.20, 2.56 to
  0.91, 1.35, 2.19, 1.58 ms; a pass 11.7, 15.2, 17.4, 19.4 to 11.5, 15.0, 17.4, 18.4 ms; 103.41 to 104.52 tok/s.
- **A drawn token's pick in one pass over the logits** (`KEYHOLE_PICK=0`: three, as before). `pick_and_best`
  went over the 248,320 logits three times (the most likely, the k-th largest, the ones it weighs); one pass finds
  all three (`drawn_in_one_pass`): a run of 64 logits below the floor so far is passed over at once, and the floor
  only rises. The same places, weights, order and number, so the same token (a unit test against the three passes
  on logits with ties at the top and at the k-th place, zeros of both signs, infinities and NaN; NaN logits take
  the three passes). `kbench argmax` on the 600 positions of the kept run: 26 to 27 us a draw for 66 to 68, the
  most 54 to 55 for 152 to 159, the same tokens. In the engine the caller's picks went from 0.09, 0.15, 0.21, 0.30
  ms a pass of one to four positions to 0.04, 0.07, 0.09, 0.11.
- **A pass's guess drawn** (`KEYHOLE_GUESS_DRAWN=0`: the most likely token, as before). The next pass's first
  draft step runs behind the output on a guess of the token the pass will end on (`KEYHOLE_GUESS`), which was the
  GPU's most likely token: where tokens are drawn the draw is another at 13 to 33% of passes, and the step then
  ran again. A caller that draws one number a token says which numbers its next draws will take
  (`Sampler::draws`; `run`, `chat` and the server where no token is forced), and the guess is now the caller's own
  draw from the run's logits once they are read (`Draws::pick_logits`). On the kept text it held at 425 of 427
  passes for 286, drawn at 267 of 268 for 233; the wait for the first draft step went from 0.18 to 0.04 ms a pass,
  drafting in a pass of one position from 0.28 to 0.10 ms; a pass of one to four positions 11.5, 14.9, 17.6, 20.8
  to 11.2, 14.9, 17.2, 18.9 ms; 104.24 to 106.14 tok/s.

**The thread of its own, on and off in turn** (`KEYHOLE_MAKER=1` and `0`, one build with all three, each run
following the kept text, one job a load): at the default load 105.91 and 104.16 tok/s on, 104.89 and 106.88 off
(a pass of one to four positions 11.2, 15.4, 16.9, 18.5 and 11.6, 15.0, 17.4, 18.6 ms on; 11.4, 15.1, 17.3, 18.8
and 11.2, 14.7, 17.1, 19.6 off); with the 1,899 experts a full context of 262,144 leaves VRAM (`KEYHOLE_KV16=1
--ctx 262144 --vram-gb 3.361`) 87.24 and 89.63 on, 87.59 and 87.96 off (13.3, 18.4, 22.5, 24.3 and 13.0, 18.0,
21.3, 24.1 ms on; 13.1, 18.7, 21.8, 25.2 and 13.2, 18.2, 22.2, 24.9 off). The run's own thread no longer makes
commands (0.3 to 0.9 ms a pass on the CPU's clock for 2.9 to 4.8) and is late for its picks less often, but the
reply's speed does not show it beyond what two runs of one setting differ by (1 to 2.5%): with the pair above,
+1.1%, +1.0% and -2.5%, and -0.4% and +1.9% at a full context. It stays on.

Where "until the logits are in RAM" goes on this build, a drawn run made ahead (ms after the CPU's last sum, a run
of one, two and four positions): the output starts at 0.09, 0.10 and 0.06 (its own submission), its kernels end at
1.12, 1.13 and 1.12, the logits' copy into RAM (1 MB a position) is done at 1.13, 1.15 and 1.21, and the CPU has
them at 1.26, 1.32 and 1.38, after the GPU's most likely token and the guess's part. The copy is 0.01 to 0.08 ms:
bringing back fewer bytes would gain little.

Not checked: Flash-Next's speed with these (its gates pass), the never-waiting mode.

## A prompt's moves off the read's critical path (2026-12-06)

A prompt's piece trades experts between RAM and VRAM in each layer (module documentation of
`engine/src/qwen4.rs`, "A batch's moves and reads"). Those made once the layer is computed (the
newcomer does not lead the leaver by more than AGAIN picks) were packed by the main thread over the
pool and copied by wgpu's queue, which is the one that computes the layers. Replayed on the chat
prompt's routing, these are 6,225 of the 10,013 trades (5,388 experts in VRAM), and the next piece
is the first to use the layer again.

Where moves arrive late (RAM holds every expert VRAM lacks), those of a piece alone and of a pair's
second piece now arrive late too (`move_up_late`; KEYHOLE_LATE_PROMPTS=0: as before):

- The leaver leaves the tables at once.
- The newcomer stays RAM's, pinned there.
- The moves' thread packs it on its own thread once the GPU is done with the layer (two layers
  on), and the copy engine copies it into its slot.
- It arrives before the next piece, the next run of the model, or the next settling of a step's
  moves, whichever comes first.

No piece uses the layer in between, so every use of it finds VRAM holding what it held before, and
the read and the reply keep their bits.

A pair's first piece still makes these moves at once, because its second piece uses the layer next.
Replayed with the first piece's moves arriving only after the pair, the CPU would compute 11.68% of
the prompt's (expert, position) pairs instead of 9.17% at 5,388 experts in VRAM, and 19.27% instead
of 16.67% at 3,955.

**Exact, to the byte.** At `--vram-gb 9` (5,086 experts in VRAM, both builds), the chat prompt read
and 20 tokens written with `--save` give the same bytes as the build before (19,905,692 bytes, md5
`2fe90cc09dd787fcc23a3be3ae59ebbd`: the two runs' `--save` files, byte for byte). On the gate prompt as one piece with every
piece trading (`verify $MQ4E ... --vram-gb 9 --batch 46 --trades 0`), both builds give all 1,840
picks, KL 1.3e-9 and `401d9f82e94733f6`. Flash-Next's `--batch 46 --trades 0` still gives
`af0aea7703ac6ea4` (its moves are made as before). With the chat prompt followed by the kept drawn
reply, both builds wrote the same text.

**Speed, one sitting, both executables from the same folder, in turn** (the chat prompt, 10,000
tokens in five pairs of pieces of 1,024; the kept drawn reply followed):

| | read, tok/s | a pair's layer, ms (pairs 1 to 5) | written, tok/s |
|---|---|---|---|
| the build before | 842.62, 829.68 | 64.8 58.3 58.8 59.5 53.3; 67.4 60.6 58.7 59.5 53.2 | 103.65, 103.62 |
| moves late | 856.72, 813.73 | 62.9 57.5 58.0 58.9 52.5; 77.8 57.4 58.2 59.3 52.6 | 105.32, 102.60 |

- **Pairs 2 to 5 are 0.1 to 3.2 ms a layer shorter in all 8 comparisons.** That is about 1% of the
  read.
- **The first pair varies by more than that** (62.9 to 77.8 ms a layer), so the read's tok/s does
  not separate the two builds in two runs.
- **Here only a pair's second piece's moves leave the critical path.** In a session, where the
  prompt pieces come alone (28 to 2,100 tokens), every move made after its layer does.
- **The thread packed 200 prompt jobs** beside the written tokens' 389, at 7.1 ms a job on its own
  thread. None of them was packed while a written token's layers ran.
- **Not measured:**
  - a session's prompts (pieces alone);
  - `KEYHOLE_BAR=1`, where the moves are packed straight into VRAM;
  - the K-quant files' prompts.

## What the moves cost a written pass, and a cheaper planning (2026-12-06)

With KEYHOLE_TIMES the engine now prints, when the model goes, what the moves cost the main thread
in ms a run of the model: planning (with its parts), giving the moves' thread its jobs, and
settling what arrives (with the wait for the thread, and the part of that wait spent on a prompt's
moves).

The measurement: the chat prompt, then a kept drawn reply of 600 tokens followed (`--follow`), at
the default load (5,407 experts in VRAM) and at a full context's room (`KEYHOLE_KV16=1 --ctx 262144
--vram-gb 3.361`: 1,899 experts, where a step's 8 moves are all used).

The build before:

| | planning | of it choosing the pairs | the tables | giving the jobs | settling | of it waiting | of that for a prompt's |
|---|---|---|---|---|---|---|---|
| 5,407 experts | 0.108 | 0.083 | 0.010 | 0.024 | 0.204 | 0.151 | 0.145 |
| 1,899 experts | 0.097 | 0.059 | 0.019 | 0.029 | 0.270 | 0.201 | 0.179 |

So a written pass's own wait for its moves was 0.006 to 0.022 ms. Most of the wait was a prompt's:
a piece's last two layers' moves, which the moves' thread may copy only two layers on, were waited
for at the next piece's start and at the reply's (62 ms over the chat prompt's read).

Two changes, each keeping the same moves and the same bits:

- **A step's choosing weighs only the layers that have one to come.** It reads VRAM's experts of
  those layers alone, instead of scanning all 10,240 slots. `tiers::trades` weighs no other layer,
  so it chooses the same pairs.
- **A piece's last two layers make their moves at once**, as before the prompts' moves arrived late.

After them, in the same sitting as the build before (ms a run of the model):

| | planning | of it choosing | settling | of it waiting | of that for a prompt's |
|---|---|---|---|---|---|
| 5,407 experts | 0.067 | 0.042 | 0.060 | 0.007 | 0.000 |
| 1,899 experts | 0.098 | 0.057 | 0.091 | 0.020 | 0.000 |

At a full context nearly every layer has an expert to come, so choosing costs what it did.

- **The read:** 993.70 tok/s against 976.99 at 5,407 experts, and 727.38 against 716.93 at 1,899.
  The pairs of pieces took the same or less time a layer.
- **The written passes:** level within one pair. A pass of 1, 2, 3, 4 positions took 11.7, 15.1,
  17.4, 18.2 ms against 11.4, 14.7, 17.4, 17.8 at 5,407 experts. That run's CPU experts were slower
  (42 us a call against 29), and the GPU waited 1.10 ms for them in a pass of one position against
  0.76. At 1,899 experts: 13.3, 18.7, 22.2, 26.5 against 13.5, 18.6, 22.2, 25.2.
- **Written tok/s:** 103.82 against 106.34, and 86.58 against 86.10.
- **"The moves"** in a pass of one position: 0.08 ms against 0.13.
- **The checking run's wait** for the copy engine and the moves: 0.05 and 0.07 ms a pass against
  0.19 and 0.25.

**Exact:**

- The chat prompt read and 20 tokens written at `--vram-gb 9` (5,086 experts in VRAM): the same
  19,905,692 bytes as the build before (md5 `2fe90cc09dd787fcc23a3be3ae59ebbd`).
- The moving gates print their hashes: UD-Q4_K_M `1473da52e9df4fdb` (306 moves), the 4-bit-experts
  file `8186ed5c33755dce` (217 moves).
- The unit tests: 169 passed.

## What a served request costs before its read: 79 ms at 250,000 tokens, 5 with the last render's tokens kept (2026-12-06, night)

A served session of 262 requests at a context of 262,144 sent prompts that sum to 30.8 million tokens, 117,000 a
request, and the server parses, renders and encodes each request's whole conversation before it finds the prefix
the context keeps. `kbench request MODEL SOURCES MB` measures that without the model's weights (its file's header
only): a conversation of Claude Code's shape in OpenAI's chat-completions form (a system message, a dozen tools,
a task, then turns of a call and its result, 3 KB of this repository's sources each) through the server's own
functions. At 1 MB of body (299 turns, rendered to 973,160 bytes and 320,741 tokens), the best of three, ms:

| part | ms | at 250,000 tokens |
|---|---|---|
| the body parsed (`Json::parse`) | 1.7 | 1.3 |
| the conversation rendered and encoded (`server::prompt`) | 101.2 | 78.9 |
| the same, with the context checked at each assistant turn (`repeats::own`) | 103.9 | 81.0 |
| the rendered text encoded whole with `Tokenizer::encode`, for scale | 168.6 | 131.4 |
| the kept prefix found | 0.09 | 0.07 |

At 0.3 MB (97,683 tokens) the same per token: 1.3, 73.1, 74.8, 131.0 and 0.06 ms at 250,000 tokens. Nearly all of it
is the encoding: the rendering encodes the text between two of the template's special tokens with `encode_text`,
and most of that text is the request before's.

Built: the tokenizer keeps the texts of 256 bytes or more that a render encoded, with their tokens, and the next
render takes the tokens of the texts it finds there (`Tokenizer::encode_text_kept`; `KEYHOLE_KEPT_TOKENS=0`: every
text encoded again). A kept text's tokens are what `encode_text` gave that same text, so the prompt's tokens are the
same: a unit test against `encode_text` over renders of edited, shortened, prefixed and repeated texts, and
`kbench request` asserts that the tokens of a render after another are those of a render from nothing. What it
holds: the texts of the last render and their tokens, about a megabyte of text and a megabyte and a quarter of
tokens at 320,000 tokens. At 1 MB, after the render of the conversation without its last turn: a turn more 6.4 ms
(101.2 from nothing), an edit inside the system message 6.3, a conversation one turn shorter 5.4; at 0.3 MB 1.8,
2.4 and 1.5. So some 75 ms of a request at 250,000 tokens, before its first token.

With KEYHOLE_TIMES the server now prints each request's parts before its read (Anthropic's Messages API): "msg_N:
before its read, ms: the body parsed P, the conversation rendered into T tokens R, K of them kept S". A scripted
Claude Code session of eight requests (a context of about 5,000 tokens) wrote the same 1,018 tokens with the texts
kept and without them, every request's prompt and kept tokens the same; the rendering took 1.8 to 2.2 ms a request
without and 0.2 to 0.3 with, from the third request on.

Not checked: a long served session with it; the chat-completions API's requests (`/chat/completions`) have no such
line, though they render through the same code.

## A second round on reading and writing: 1,029 tok/s read, 2% more written, like for like (2026-12-06, night)

What a served session spends its time on set the round's aims (`python -I lab/logpasses.py LOG`, on the log of a
session of 262 requests at a context of 262,144 with 16-bit keys): 131,664 passes wrote 269,308 tokens, 2.05 a
pass, 30.7% of the passes with no draft and 39.3% with one, so a pass's fixed cost is what writing is made of
(0.1 ms a pass is 0.6% of the writing); reading was 20.6% of that session's time and 35 to 39% of two others',
77 to 86% of it in reads of 1,024 tokens or more; and at a full context the keys leave VRAM 1,899 of the
4-bit-experts file's 4,919 experts.

What went in, each with its own section or record, every one keeping the sums and their order:

- **The read's kernels**: a piece's attention by a workgroup a position and key head, the halving of a
  product's sums by pairs of threads where a row has 512 weights or fewer, the delta rule's norms eight
  positions at a time (`results/qwen-kernels.md`, the seventeenth and eighteenth passes).
- **The read's CPU side**: a short piece as a pair of its halves, the embedding table read during the load, a
  piece's picks copied back as they are and its guesses and sums over the pool, and the CPU's product of an
  expert's gate and up over its columns in tiles, 4 vectors a decode (`results/qwen-read.md`, "What a session
  reads", "A read where VRAM holds few experts", "The CPU's product of an expert over its columns in tiles").
- **The moves**: a prompt's moves that arrive late, a step's planning by the layers with an expert to come
  (above, "A prompt's moves off the read's critical path", "What the moves cost a written pass").
- **A pass's fixed costs**: the next runs' commands on a thread of their own, a drawn token's pick in one pass
  over the logits, the pass's guess by the caller's own draw (above, "What a drawn pass spends around its
  layers").
- **The server**: a request's conversation takes the tokens of the texts the render before encoded (above,
  "What a served request costs before its read").
- **unsloth's files**: IQ4_XS's levels from workgroup memory, a K-quant expert's read serving 6 pairs of a
  piece (`results/quants.md`, "The files after the round on reading and writing, and at a full context").

What was measured and not built is in `docs/negative-results.md`: the head's drafts coupled to the sampler's
draw, the processor's cache as a tier by a layer's lately used experts, a piece's moves in chunks, the scratch
where VRAM holds few experts, all of an expert's vectors in one decode, and the kernels' rewrites that did not
pay.

**Like for like.** The build before the first round (`1563cf3`), the first round's (`97ceee3`) and this
round's (`4963b5f`), each from the same folder, in turn in one rig job a row, every run following the kept
drawn reply of 600 tokens to the session-like prompt of 10,000 (the command of "A round on reading and
writing", above; a context of 65,536 unless the row says otherwise). No control was run.

| load | build | written, tok/s | read, tok/s | ms a pass of 1, 2, 3, 4 positions |
|---|---|---|---|---|
| the word's (5,404 experts in VRAM) | `1563cf3` | 102.44 | 767.73 | 11.8, 15.5, 17.8, 18.3 |
| | `97ceee3` | 106.99, 107.48 | 846.67, 845.24 | 11.3, 14.5 to 14.7, 16.7 to 16.8, 18.3 to 18.5 |
| | `4963b5f` | **109.81, 109.66, 109.97** | **1,028.95, 1,029.94, 1,026.11** | 10.9 to 11.0, 14.3 to 14.4, 16.5 to 16.6, 18.0 |
| `--vram-gb 7` (3,955) | `97ceee3` | 101.89, 102.84 | 805.25, 823.88 | 11.7, 15.2 to 15.4, 17.8 to 18.4 |
| | `4963b5f` | **104.01, 104.97** | **975.96, 1,015.42** | 11.4 to 11.6, 14.9 to 15.1, 17.7 to 17.8 |
| a full context's experts (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`: 1,899) | `97ceee3` | 90.28, 91.03 | 666.31, 658.10 | 12.8 to 12.9, 17.8, 20.9 to 21.1 |
| | `4963b5f` | **91.83, 92.61** | **823.13, 838.99** | 12.6 to 12.7, 17.4, 20.9 |

- **The read**: 21.6% faster at the word's load, 22% at 3,955 experts, 25.5% where a full context leaves 1,899;
  against the build before the first round, 34% at the word's load.
- **The written reply**: 2.4% faster at the word's load, 2.1% at 3,955 experts, 1.7% at a full context's;
  against the build before the first round, 7.2%. A pass of one position takes 11.0 ms for 11.3.
- **A prompt of 100,000 tokens** (this repository's text, a context of 131,072, the word's load, one run each):
  100.8 s, 992.00 tok/s, for 122.8 s, 814.36 tok/s on `97ceee3`; a pair's layer 53.3, 51.2 and 55.1 ms at the
  first, the 25th and the 48th pair for 63.9, 62.7 and 65.7.
- **A scripted session** of eight requests against `engine serve` (`lab/session.py session`, the two builds in
  turn, twice): 11.8 and 11.7 s (reading 5.5 and 5.4, writing 6.2) for 13.1 and 13.0 (reading 6.7, writing
  6.3), the same 1,018 tokens.
- **unsloth's files at what a full context leaves them** (`--ctx 262144`, 16-bit keys, the same kept text,
  `97ceee3` then `4963b5f`): UD-IQ4_XS with 2,222 experts in VRAM (`--vram-gb 3.787`) wrote 88.35 then 90.04
  and 89.54 tok/s and read at 700.74 then 786.12 and 797.69; UD-Q4_K_XL with 1,642 (`--vram-gb 3.78`, 21 GB of
  RAM) wrote 78.16 then 79.48 and read at 580.09 then 640.28. The 4-bit-experts file is the fastest of the
  three there (92 tok/s written, 830 read).

**What a full context still costs**: against the word's load the reply is written 16% slower (92 tok/s for
110) and the prompt read 19% slower (831 for 1,029). The GPU waits 2.1 ms a written token for the CPU's sums
(0.5 at the word's load): the CPU computes 30% of the picks there, at RAM's rate, 2.9 ms a pass of one position
for 111 experts of 1.77 MB. Kernels do not reach that; holding more of the experts in VRAM at a full context
would (old positions' keys and values in RAM, `docs/negative-results.md`, "A long context's old keys and
values in RAM", measured before these rounds).

**The bits.** The 10,000-token read with its moves and 20 tokens written with the most likely token, kept
with `--save`, on `97ceee3` and on `4963b5f`: the same 19,905,692 bytes with 5,086 experts pinned (`--vram-gb
9`; md5 `2fe90cc09dd787fcc23a3be3ae59ebbd`), read at 847.22 and 1,030.56 tok/s; and the same 19,905,692 bytes
at a full context's 1,899 experts (md5 `dada4b5741d0965d2893ca48e996d45c`), read at 664.80 and 850.40.

**The gates on `4963b5f`**, each recorded hash: the 8-bit file `c01cb1a95f03ab1d` a token at a time, with
`--batch 4` and `--batch 46`, its head's cache `eed15236e4922751` both ways, the budget of 8
`ab9d8fa397960c8b`, the reply `46df262d3e0cafc5`, with experts moving `29eeef05169b0f04`; the 4-bit-experts file
`7b1ae35bde8da98a` (also `--batch 46`), with experts moving `8186ed5c33755dce` twice (`KEYHOLE_LATE=0`
`ff090eeae4de6577`), `--batch 46 --trades 0` `401d9f82e94733f6`; UD-IQ4_XS `ccedd55e2892fec9` (also `--batch
46`), by expert `891f4e9347a00485`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M `60a33d67c58763ac` (also `--batch
46`), with experts moving `1473da52e9df4fdb` three times (`KEYHOLE_LATE=0` `21dc5e3f7572de96`), by expert
`df8e07a8ebf5956c`; UD-Q4_K_XL `381635b3faf68f69` (also `--batch 46`), by expert `c09200d20c5c058d`; UD-Q5_K_XL
`5cf04e8ebdc5db2d` (also `--batch 46`); UD-Q6_K_XL `0327825f23a1ce3d`; Flash-Next `f6619eb5c28cdb77` (also
`--batch 46`), with experts moving `17824bbef4fa73ec` and `af0aea7703ac6ea4`, `back` `2ccb92608d152a86`, the
budget of 8 `0887f49479e0968f`; every pick the lab's in each `verify`. `cargo test`: 172 passed.

**Not checked:** a served session at a full context with this build (the full context's rows above hold VRAM
to what a full context leaves, they do not read 262,144 positions); Flash-Next's speed (its gates pass); the
never-waiting word; UD-Q5_K_M's, UD-Q5_K_XL's and UD-Q6_K_XL's speed on this build.

## A served session's account of its runs, reply by reply (2026-12-07)

With KEYHOLE_TIMES, which the app and `code.sh` set for every served session, a server prints where the written
tokens' time went before each prompt's read after the first (`batch`). Two sessions served through the app on
0.1.2's engine as first drafted, at a context of 262,144 with 16-bit keys:

- The 4-bit-experts file, 70 requests, 80,165 tokens written: a log of 3,532,488 lines and 186,559,233 bytes,
  3,520,903 of the lines draft steps (`wc`, `grep -c '^    step '`; the next start emptied the log before its
  reads were counted). Its last request read 170 tokens in 0.81 s, 0.34 s of it the pair of pieces.
- UD-Q4_K_XL with 20 GB of RAM, 32 requests, 61,282 tokens written: 1,116,044 lines, 1,111,086 of them draft
  steps. `python -I lab/logreads.py LOG`: a read of some 40 tokens took 0.14 s at the 4th request, 6,323 lines of
  draft steps printed inside it, its pair 0.10 s; 0.30 to 0.49 s from the 17th on, 42,000 to 55,000 lines inside
  each, its pair 0.09 to 0.14 s. The rest grew with the lines, some 5 to 7 us a line. The 32nd read 109 tokens
  in 0.63 s, 0.18 s of it its pair, 61,439 lines inside it.

The cause: `Times::couple_report` (the head's drafts against the sampler's draws, above) printed every draft step
since the load at each report, a line a step, so the lines grew with the square of the requests; and the records
behind the hand-off's account (`Hand`, `RunLog`, the next runs' commands) and the two fits' samples (`passes`,
`calls`) were kept from the load on, by their sizes some 5.5 KB a pass (not measured), each report going over
all of them. 0.1.1, before the hand-off's records, kept the fits' samples alone, some 1.3 KB a pass.

Now a server's account keeps the reply's own runs (`Times::forget_runs`, after each report): the fits' samples
are folded into running sums (Welford's; a unit test against the closed form), so the two fits stay the
session's, as the running sums of the other lines do, which `lab/logparts.py` and `lab/logpasses.py` read; the
hand-off's and the draft steps' records go, and their lines say "since the last prompt". No line a draft step
is printed.

The check: the scripted session of eight requests (`lab/session.py session`, the command of "A second round on
reading and writing" with KEYHOLE_TIMES=1 and KEYHOLE_TURNS=1 as the app sets them), the build before
(`4963b5f`) then this one, in one rig job for each kind of reply (`python -I lab/logreads.py` on the server's
logs):

| the replies | build | draft-step lines | lines inside a read, the 2nd to the 8th | the log, bytes |
|---|---|---|---|---|
| drawn (KEYHOLE_SAMPLE=1: the engine knows the draws) | `4963b5f` | 3,003 (132 inside the 2nd read, 677 inside the 8th) | 218 to 806 | 364,678 |
| | this build | none | 84 to 123 | 160,240 |
| the most likely token | `4963b5f` | none | 96 to 137 | 202,273 |
| | this build | none | 72 to 93 | 150,997 |

The most likely token's sessions wrote the same 1,018 tokens in 11.9 s each; the drawn ones drew apart (no seed is
given) and are not set side by side. Eight requests are too few for the reads' time to show the difference: the
rest of each read but the 3rd (a whole piece, which prints no pair line) was 0.01 to 0.08 s either way. The gates
on this build: the 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4` and with `--batch 46`, its
head's cache `eed15236e4922751` both ways; `cargo test`: 173 passed.

**Not checked:** the memory the records took (the sizes above are the structures', not a measurement); a long
served session on this build.

## A pass's CPU side between two runs: the clock's places, the logits under an event, the n-gram rows read ahead (2026-12-07)

What the main thread does between a run's last layer and the next run's first submission was timed mark by
mark (a temporary account, not kept), on main `8b63c8f`, the kept drawn reply of the session-like prompt
followed as in "A round on reading and writing" above (the word's load, 5,356 experts in VRAM). A pass of one
position, ms a pass:

| part | ms |
|---|---|
| the run's 123 places of the GPU's clock read from the driver (`vkGetQueryPoolResults`, KEYHOLE_TIMES), between the logits and the caller's pick | 0.33 to 0.34 |
| the logits seen through wgpu's mapping: done copying into RAM 1.147 ms after the CPU's last sum, mapped at 1.250 | 0.10 |
| the logits copied out of the mapping, then the guess's draw from them; the next pass's first draft step began after it, 1.356 ms after the last sum | 0.08 and 0.04 |
| the next run's n-gram rows asked for at its start (a checking run's 0.13 to 0.14) | 0.12 to 0.13 |
| the read-ahead (`send_back`) | 0.08 |
| the run's first submission, wgpu's submit of its 40 layers (finishing the encoder: 0.002) | 0.15 to 0.17 |

The app sets KEYHOLE_TIMES for every served session (`app/engine/serve.mjs`), so the first line is a served
pass's too. A run began on the GPU some 0.01 ms after its submission returned: no late start, unlike a draft
step's after the picks' idle (`results/qwen-kernels.md`, "The twelfth pass").

Built, each keeping every bit (the same commands on the same inputs; the logits are the same bytes, read from
other memory):

- **The clock's places copied into RAM on the GPU.** Behind a run's last place the GPU copies the pool into RAM
  the CPU caches (`vkCmdCopyQueryPoolResults`) and sets an event; the CPU reads that RAM (`Gpu::stamps_in_ram`,
  `copy_stamps`, `stamped_in_ram`): 0.33 ms a pass to 0.001. The prompt had made the pool with 122 places, and
  a run wrote and read 123 of it; now one pool of 123.
- **The logits into RAM under an event** (`Qwen4::logits_ram`). A run in one piece copies its logits into RAM
  the CPU caches and sets an event behind the copy; the CPU polls the device once while the output is computed
  (that lets go of the layers' command buffer), then waits for the event alone, and draws the guess from that
  RAM before the logits are copied out. The copy takes the GPU 0.05 ms where the staging buffer's took 0.01,
  but the CPU has them 0.02 ms after it, and the guess's part is done 1.26 ms after the last sum for 1.33 to
  1.36. A run in halves keeps the staging buffer.
- **The n-gram rows read while the CPU waits for a draft step** (`Qwen4::drafts`, `rows_ahead`): those of the
  pass's token before the first step is waited for, those of the token and the drafts so far before each later
  one; the next run finds them asked for. A run's rows went from 0.12 to 0.34 ms a pass to 0.01 to 0.03.
- KEYHOLE_BETWEEN=0: the logits through the staging buffer and the rows asked for at the run's start, as before.
  The clock's places have no switch: only KEYHOLE_TIMES reads them.

With the clock's 0.33 ms gone, a pass of one position now waits for its first draft step (0.44 ms on the GPU):
0.21 to 0.23 ms a pass against 0.05 to 0.09 on main. So what a pass gains is the guess's earlier start (some
0.07 ms) and the rows (0.1 to 0.3), not the clock's time.

**Like for like** (the command of "A round on reading and writing" with `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536
KEYHOLE_TABLE=1`, following the kept drawn reply; the full context's load with `KEYHOLE_KV16=1 --ctx 262144
--vram-gb 3.361`; main `8b63c8f` and this build from the same folder, in turn in one rig job a pair; "less the
CPU's" is a pass less the GPU's idle while the CPU's experts took longer than its own, a part that moved by up to
0.7 ms a pass between runs of one build):

| load, order | written, tok/s: main, this build | ms a pass of 1, 2, 3, 4 positions: main; this build | the same less the CPU's: main; this build |
|---|---|---|---|
| the word's, main first (this build with the account compiled in and off) | 102.99, 106.27 | 11.6, 15.1, 18.3, 20.3; 11.1, 14.9, 17.9, 19.4 | 10.78, 13.85, 15.72, 18.10; 10.50, 13.94, 16.56, 18.14 |
| the word's, this build first | 107.41, 107.42 | 11.2, 14.7, 16.7, 18.8; 10.9, 14.8, 16.9, 17.9 | 10.67, 13.77, 15.56, 17.26; 10.40, 13.57, 15.45, 17.35 |
| the word's, main first, the final code | 102.74, 107.30 | 11.6, 15.2, 18.4, 22.7; 11.1, 14.7, 17.5, 19.0 | 10.74, 13.78, 15.55, 17.42; 10.52, 13.54, 15.46, 17.57 |
| a full context's (1,899 experts), this build first | 85.38, 85.86 | 13.7, 18.4, 22.9, 26.7; 13.5, 18.6, 23.3, 24.9 | 10.92, 13.81, 15.39, 17.17; 10.63, 13.46, 15.07, 16.76 |
| a full context's, main first, the final code | 86.73, 87.27 (read 856.81, 855.17) | 13.3, 19.0, 21.8, 24.3; 13.0, 18.8, 23.3, 24.1 | not taken |

A pass of one position, less the CPU's, is 0.22 to 0.29 ms shorter in every pair (about 2.5%); passes of two
to four positions moved by -0.35 to +0.8 ms, too few of them to say. The written tok/s differ within what
runs of one build differ by today (main wrote 102.7 to 107.4 at the word's load, against 110.62 at 05:56).

**The bits.** On this build (the code before its last commit, which only resets the logits' event with the others):
the 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4` and with `--batch 46`, all 1,840 picks; its
head's cache `eed15236e4922751` both ways, the GPU's ten the CPU's at 282 of 282 steps; the 4-bit-experts file
`7b1ae35bde8da98a` (also `--batch 46`); UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`. On the
final code: with experts moving, UD-Q4_K_M `1473da52e9df4fdb` twice and the 4-bit-experts file
`8186ed5c33755dce` twice; the reply `46df262d3e0cafc5`; `cargo test`: 173 passed.

**Tried and taken out:** the read-ahead and the n-gram rows after the run's first submission
(`docs/negative-results.md`, "A pass's commands and the CPU's pool").

**Priced, not built:**
- The guess's token found by the GPU behind the output (the top 20 of the logits, then the CPU's draw from
  those 20): the first draft step would begin some 0.05 ms sooner, the logits' copy into RAM and the draw over
  248,320 of them (0.05 + 0.06 ms) against a kernel of some 0.03 to 0.05.
- The read-ahead and the arrival of the moves (0.15 ms a pass after the first step's ten) while the CPU waits
  for the step: the read-ahead reads leavers from VRAM's copies, which must have arrived, and when the moves
  arrive moves what VRAM holds at the next run, so the written text.
- The first draft step itself, 0.44 ms on the GPU against a floor of 0.25 (`results/qwen-kernels.md`, "The
  eleventh pass"), now what a pass of one position waits for.

**Not checked:** a served session; Flash-Next's speed (its head runs the same code); a run in halves; at the
full context's load the CPU saw the logits' event 0.09 ms after their copy (0.02 at the word's load), not
explained.

## A lone piece of a prompt as its halves, the card kept busy while it waits, and a request's pictures known by their text (2026-12-07)

**What sessions read.** Three sessions served through the app at a context of 262,144 with 16-bit keys, on the
4-bit-experts file (`python -I lab/logreads.py LOG`; a request's read is what it ran): the reads of 256 to 1,024
tokens that go through the layers as one piece (a picture's 757 tokens with its line of text, a file's 330 to
480) were 53.1 of 75.6 s of reading in one session (27,507 of its 37,932 tokens), 45.4 of 85.3 s in a second and
6.2 of 19.9 s in a third, at 450 to 620 tok/s; a piece of 256 positions or more trades experts, and `halves` took
only pieces that trade nothing, so such a piece went alone. In its layers the GPU waited for the CPU's experts: a
piece of 757 at 78,085 positions 7.1 ms of a layer of 28.3 on the GPU's clock, the first request of a new chat
(331 tokens after the system text's checkpoint) 14.4 ms of 29.4. Reads under 256 tokens were 9.4 to 15.1 s of
each session. Before its read a request's body was parsed in 26 and 44 ms on the mean (at most 79 and 184 ms) in
the two sessions with pictures, whose conversations held up to nine, every one sent again with each request.

**The command**: as the round's other measures at a full context's experts (16-bit keys, a context of 262,144,
`--vram-gb 3.361`: 1,899 experts in VRAM), the most likely token, PROMPT the first N tokens of the session-like
chat prompt, so that its last piece is read 8,192 positions deep after four pairs of 1,024:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 20 --ctx 262144 --ram-gb 16 --batch 1024 \
  --head $HEAD4Q --vram-gb 3.361
# PROMPT: head -c $((4*N)) $C/qwen-keep/chat.bin; N = 8,949 (then a piece of 757), 8,523 (331), 8,232 (40), 6,000 (pairs only)
```

**Where the time went, main `8b63c8f`** (`KEYHOLE_TIMES`'s piece lines; `KEYHOLE_TIMELINE=20` for the moments):

- The lone piece of 757: 42.1 to 42.7 ms a layer on the GPU's clock: up to its picks 21.7, to its shared expert
  1.8, the shared expert 1.0, its VRAM experts by expert 5.1 to 5.2, then idle 12.3 to 12.9 until the next layer,
  while the CPU computed its experts (17.1 ms a layer, of which 1.1 packing the scratch). The piece of 331: 21.0
  and 24.8 ms in two runs (up to its picks 9.67, its shared and VRAM experts 5.0, idle 5.4 and 9.0; its CPU
  experts 10.3 and 14.0).
- Up to the picks, the lone piece of 757 took 21.7 ms where a pair's piece of 1,024 took 14.9 to 16.6: 28.7 us a
  position for 14.6 to 16.2. An idle card slows its clock, and the kernels after the wait run slower
  (`results/qwen-kernels.md`, "After an idle card": a linear layer's products 33.5 ms warm, 47.0 after 100 ms).
- The 6,000-token read (pairs of 1,024 only): 816.56 and 842.79 tok/s, a pair's layer 52.5 to 57.8 ms after the
  first (62.0 to 71.3). Bound by the CPU: a piece's layer computes 153 experts, 1,795 (expert, position) pairs, on
  the CPU in 14 to 21 ms (the scratch takes 30.6 experts, 1,321 pairs), beside 5 to 8 ms of its other work (the
  moves 0.7 to 3.2, the GPU's experts submitted with the scratch packed 1.9 to 3.7, the sum written 0.3 to 2.1),
  and the GPU idles 6 to 15 ms of a pair's layer. Not changed here: the CPU's experts are the kernels' and the
  tiers' to take; the GPU computing them from streamed copies (the scratch for all) lost already at this load
  (`docs/negative-results.md`, "The scratch for a piece's RAM experts where VRAM holds few experts").

### What was built

- **A piece that trades goes as a pair of its halves, its choices the whole's** (`batch.rs`, `Joint`; `pairs.rs`,
  `halves`). Both halves' picks are read before the first half's experts. The first half makes the layer's choices
  by the whole piece's counts, as the piece alone makes them: the moves before its experts and after them, whether
  it is long (by expert, with the scratch), which of RAM's experts the scratch takes and which of those were still
  to be read; the second half takes them. A long piece's VRAM experts and scratch go in the whole piece's rounds
  (`grouped`), each half with its own pairs of each round, so that a position's sum takes its experts in the same
  order (`k::many_sum` leaves a position without pairs in a round as it was); the read-ahead's guesses are ten a
  position as the whole's; the moves after the layer are made once the second half is done with it, and RAM makes
  its room by both halves' uses. The second half's CPU experts run under the first half's next layer, and it
  copies the scratch's rounds from the memory the first half packed them into, where that is intact
  (`Grouped::packed`), instead of packing the same experts again (1.1 ms a layer of its CPU's part for the piece
  of 757). KEYHOLE_TRADING_HALVES=0: such a piece goes alone, as before.
- **The card kept busy while it waits for the CPU's experts** (`busy.rs`, `Busy`). Behind a piece's VRAM experts
  one workgroup waits on the GPU for a word in RAM that the CPU writes once its experts are done (memory neither
  caches, `Gpu::host_word`, as the cache warm-up's watcher reads it), or for 65,536 looks; the next layer is
  submitted after the CPU writes it. It writes nothing a kernel computes with. A piece of 128 positions or more
  has it (for a piece's halves, of a piece that long). KEYHOLE_BUSY=0: not made.
- **A request's pictures known by their text** (`server/pictures.rs`, `TEXTS`): the hash of a picture's bytes
  (the picture's name in the context) is kept for the base64 texts the server decoded lately, so that a picture
  the server holds rows of is not decoded and hashed again with every request. KEYHOLE_PICTURE_TEXTS=0: every
  picture decoded and hashed again. And a JSON string's text is passed over eight bytes at a time where it was a
  byte at a time (`json.rs`, `plain`; KEYHOLE_JSON_WORDS=0: a byte at a time).

### The reads, main against this build

Main `8b63c8f` and this build in turn in one rig job (this build, main, this build, main), the command above at
the full context's experts, the most likely token; ms a layer of the last piece, the piece alone on main and its
halves on this build:

| the last piece | build | a layer, ms | on the GPU's clock: up to the (first half's) picks | idle for the CPU's experts | the read, tok/s |
|---|---|---|---|---|---|
| 757 | main | 42.5 (GPU's clock) | 21.7 | 12.6 | 801.58 |
| | this build | **30.4** (29.3) | 5.7 | 8.4 | 815.03 |
| 331 | main | 24.8 (GPU's clock) | 9.67 | 9.03 | 783.11 |
| | this build | **16.2** (15.4) | 2.59 | 4.17 | 850.31 |

The piece of 757 read in 1.22 s for some 1.70, the piece of 331 in 0.65 for some 0.99: 28% and 35% less. The
tok/s are of the whole prompt, of which the four pairs before the last piece are 8,192 tokens. Each part, from
builds made on the way (each beside main in a job of its own, not side by side with the table): the halves alone,
the piece of 757 at 37.1 ms a layer (its first half 10.3 ms up to its picks) for main's 42.1 in that job, the piece
of 331 at 18.6 for 21.0; with the card kept busy in the CPU's wait, the piece of 757 at 30.8; kept busy also
between a layer's picks and its experts and for pieces of every length (the negative result in
`docs/negative-results.md`), 31.4 and 17.4. The table, the verdict, the session and the gates below are of the
build before one last part (`bd0aad0`): the second half copying the first's packed scratch. Against that build,
the piece of 757 in turn in one job: 29.9 and 29.4 ms a layer for 30.2 and 30.6; in another, 32.5 for 32.9.

**A request's pictures** (`kbench pictures 9 assets/screenshots/chat.png assets/screenshots/models.png assets/screenshots/start.png`: nine pictures in
a conversation of the Messages API, each its own base64 text, a body of 4.33 MB; the best of three, ms):

| | the body parsed | its pictures looked at | the two |
|---|---|---|---|
| as before (`KEYHOLE_JSON_WORDS=0 KEYHOLE_PICTURE_TEXTS=0`) | 4.51 | 22.39 | 26.90 |
| this build | 1.65 | 0.71 | **2.36** |

A megabyte of this repository's sources as a conversation (`kbench request MODEL engine/src/qwen4 1`) parses in
1.5 ms for main's 1.6: text has escapes every line, base64 none. A session's screenshots are larger than these
three (287 to 436 KB of PNG each), so its requests should gain more; not measured in a session.

At the default load (a context of 65,536, 5,357 experts in VRAM) the lone piece of 757 is the GPU's: 19.9 ms a
layer on main's GPU clock, 20.1 as halves (19.3 on its clock); the read 1,015.73 and 1,016.11 tok/s.

**The round's verdict** (`verdict.sh`: the session-like prompt of 10,000 tokens in pairs of 1,024, the kept drawn
reply of 600 tokens followed; the full load main first, the default load this build first):

| load | build | read, tok/s | written, tok/s | ms a pass of 1, 2, 3, 4 positions |
|---|---|---|---|---|
| full (1,899 experts) | main | 843.15 | 87.05 | 13.2, 18.5, 22.9, 25.3 |
| | this build | 853.80 | 89.76 | 12.9, 18.0, 21.3, 24.2 |
| default (5,357) | this build | 1,027.65 | 107.03 | 11.2, 14.7, 17.2, 18.8 |
| | main | 1,028.74 | 106.53 | 11.2, 15.0, 17.3, 18.3 |

A prompt read in pairs of 1,024 hardly moves: no piece of it goes alone, and at the full load its pairs wait for
the CPU's experts, not for the card. The written path is not changed; the 3% written at the full load came with
main run first, which is sometimes slower.

**The scripted session** (`lab/session.py session`, eight requests of Claude Code's shape at temperature 0, with
`KEYHOLE_TIMES=1 KEYHOLE_KV16=1` and `--ctx 262144 --vram-gb 3.361`; main, then this build, in one rig job): the
same 1,054 tokens written; reading 7.8 s for 8.2. Its first request (1,241 tokens from position 0: a piece of
1,024 that trades, now halves, then 9 and 208) 2.59 s for 2.82, its third (a lone piece of 630) 1.32 for 1.59;
its second (a pair of 1,024 and a piece of 55) 2.89 for 2.75; the five short ones the same within 0.01 s. Writing
took 10.4 s for 9.7, of which 0.28 s in the second request's 61 tokens; one run each, and the written path is the
same code (the verdict above writes alike), so that is the spread of one run, not checked further.

### Exactness

Every position is computed where the piece alone computes it, in the same order, and RAM and VRAM end as the
piece alone leaves them; the card kept busy writes nothing a kernel reads. Checked: the prompts above read with 20
tokens written, the most likely token, kept with `--save`, at the full context's experts (1,899 in VRAM in both):
the same bytes on main and on this build, 19,901,488 bytes (md5 `1863e9ace72e344d644b4b9fe8fb9016`) after the lone
piece of 757 (a long piece: by expert, with the scratch) and 19,899,784 (`f8297214849ae705b8bcbae6a6101d7a`) after
the piece of 331 (by position), with the halves alone and again with the card kept busy. And a piece of each
kind at the gate prompt's size, with no recorded hash but main's to match: `verify ... --vram-gb 9 --batch 46
--trades 0 --long 1 --scratch-from 1` (every piece of 46 trading, by expert, RAM's experts through the scratch
from one position on; now as halves of 23) gives `1109b5a92c62cd3e` on the 4-bit-experts file and
`e662763a2ace3a7e` on Flash-Next on main and on this build, every pick the lab's in all four; Flash-Next's RAM
does not hold every expert (14.7 picks a token from the drive). With the last part (the second half copying the
first's packed scratch): the same 19,901,488 bytes after the piece of 757, `1109b5a92c62cd3e`, `e662763a2ace3a7e`,
and Flash-Next's `--batch 46 --trades 0` `af0aea7703ac6ea4`.
The gates on this build (`results/README.md`, "The gates"), each its recorded
hash and every pick the lab's: the two whose pieces trade, now as halves, `verify $MQ4E ... --vram-gb 9 --batch 46
--trades 0` `401d9f82e94733f6` (234 experts moved into VRAM) and Flash-Next's `--batch 46 --trades 0`
`af0aea7703ac6ea4` (939 moved); Flash-Next with experts moving `17824bbef4fa73ec`; the 8-bit file
`c01cb1a95f03ab1d` a token at a time, with `--batch 4` and `--batch 46`, its head's cache `eed15236e4922751`; the
4-bit-experts file `7b1ae35bde8da98a` (also `--batch 46`); UD-IQ4_XS `ccedd55e2892fec9` (also `--batch 46`), by
expert `891f4e9347a00485`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_XL by expert `c09200d20c5c058d`; UD-Q4_K_M `60a33d67c58763ac`
(also `--batch 46`), with experts moving `1473da52e9df4fdb`, by expert `df8e07a8ebf5956c`; UD-Q4_K_XL
`381635b3faf68f69` and UD-Q5_K_XL `5cf04e8ebdc5db2d` (both also `--batch 46`). `cargo test`: 174 passed (one more:
`plain_stops_where_the_bytes_do`, the JSON scan's stops against every special byte at every place).

### Not checked

- A served session in the app with this build; the sessions' reads above were replayed by their kinds of
  piece, not served again. Pictures larger than the README's screenshots in `kbench pictures`.
- Flash-Next's speed: a piece of its that trades goes as halves too (its gate with every piece trading holds), and
  its CPU part may wait for the drive, where the card kept busy stops after 65,536 looks of the word.
- The K-quant files' lone pieces (their gates with `--batch 46` hold; no read was timed).
- A read of 1,536 to 2,048 tokens still goes as a pair of a piece of 1,024 and the rest, each trading by its own
  counts, as before; of 1,025 to 1,535, as a lone piece of 1,024 and the rest, now each as its halves.

## The cache warm-up where VRAM holds few experts: 5% more written at a full context's load (2026-12-07)

At a context of 262,144 with 16-bit keys the keys take the VRAM of experts, and the 4-bit-experts file keeps 1,899 of
its 10,240 there ("What a long context costs a token", above). The CPU then computes some 28% of a written token's
picks at RAM's rate (27.5 to 31 us an expert), and in a pass of one position the GPU waits 2.7 to 3.0 ms for the CPU's
sums, against 0.75 at the word's load of 5,356 experts; the reply is written 16% slower. This section is what was
tried on that wait, the one change that pays, and what did not.

The measurement: the kept drawn reply of the session-like prompt followed (`--follow`, the command of "A round on
reading and writing", above), at a full context's load (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`, 1,899 experts)
or the word's (`--ctx 65536`, 5,356), the builds in turn in one rig job, `KEYHOLE_HALVES=0` unless said. Every run
printed the same agreement with the kept run (572 of 599 positions, KL 7.30e-3): nothing below moves a sum. The rig
was shared with other jobs that day, and a build's runs moved by up to 6% from one job to another (main at the full
load: 85.61 to 91.46 tok/s), so only runs of one job are set side by side.

**What the wait is made of.** At the full load a pass of one position spends, on the GPU's clock, 6.0 ms in the
layers up to their picks, 1.7 in the shared and VRAM experts, 2.7 to 3.0 idle for the CPU's sums and 1.1 in the
output. Of the idle, 2.2 to 2.6 ms is the CPU's part being longer than the GPU's experts (a layer with 1, 2, 3, 4 of
the CPU's experts: 43 to 64, 68 to 100, 96 to 118, 123 to 155 us against the GPU's 47, 44, 41, 37), 0.37 to 0.39 the
hand-off itself (some 10 us a layer there and back) and the rest the CPU late for its picks. The CPU's experts are
RAM's rate: the fit over a run's calls gives 9 to 36 us a call (it moved with the job) and 27.6 to 31.3 us an
expert of 1.77 MB.

**The GPU's cache warm-up, chosen by the CPU's share** (built and kept). The warm-up (`WarmUp`,
`engine/src/qwen4/warm.rs`) reads the next layer's weights into the card's 64 MB cache while the GPU waits for the
CPU's sums, and stops once the CPU says its part is done. The 8-bit words had it; the 4-bit words did not, because
at their load the GPU seldom waits. Now:

- `KEYHOLE_WARM=share` makes the warm-up at the load and puts it in a run's commands only while the CPU computed
  20% or more of the picks of the runs before (`Qwen4::cpu_share`, a running mean in which a run weighs 1/32;
  `SHARE`). The 4-bit and 5-bit words set it (`chat.sh`, the app's `modes.mjs`); `KEYHOLE_WARM=0` turns it off.
- The thread that makes the next runs' commands makes them with the warm-up too (`WarmUp` is shared with it: it only
  records commands). Before, a run with the warm-up made them between its own CPU parts, and the 8-bit words, whose
  every run has the warm-up (`KEYHOLE_WARM=64`), still do: the thread was not measured there.
- The CPU says its part is done once the last call's tasks are all taken (`cpu::run_then`), not with its sum: the
  read stops some 5 us after the word, and said with the sum it held the GPU's join that long (there and back 10.8 to
  13.2 us a layer with 2 to 4 of the CPU's experts before, 10.3 to 11.2 after; 10.1 to 10.3 without the warm-up).

At the full load the layers up to their picks take 5.0 ms a pass of one position for 6.0 (the reads 25 to 27 MiB a
layer, 63% of them stopped by the CPU), 5.1 for 6.5 in a pass of two, 6.2 for 7.5 in a pass of three, 6.7 for 8.4 in
a pass of four. The whole reply, the build before (`8b63c8f`) against this branch, in turn:

| load | job | `8b63c8f`, tok/s | this branch, `KEYHOLE_WARM=share`, tok/s |
|---|---|---|---|
| full | 1 | 86.43, 88.57 | **92.29** (`cfbf46a`) |
| full | 2 | 88.88, 89.74 | **93.28** (`aa953f1`) |
| the word's | 3 | 107.46 | 105.55, 107.90 (`cfbf46a`) |
| the word's | 4 | 110.74 | 110.35, 109.73 (`aa953f1`) |

So 4.4 and 5.5% more written at the full load: a pass of one position 12.4 ms for 13.2, of two 17.5 for 18.2 to
18.8, of four 22.5 for 24.2 to 27.8 (of three 22.0 for 21.6 to 22.4). At the word's load the warm-up stays off (no
read in job 3) and the reply is written as before: 107.90 tok/s against 107.46, where the job's first run, 105.55,
had the CPU's experts at 1.09 ms a token against 0.90 to 0.95 (a job's first run is sometimes the slower one). The
read of the prompt does not change (the warm-up is a written run's). Of the GPU's 1.0 ms a pass of one position
saved up to the picks, 0.2 came back as idle (job 1): the CPU's part longer than the GPU's experts 2.35 ms against 2.21
and 2.25, the hand-off 0.47 against 0.39 and 0.40; the CPU late for its picks 0.06 as before.

`aa953f1` weighed a run 1/8 in the CPU's share. At the word's load, where the CPU computes some 6% of the picks, a
few runs in a row of rare experts then put the warm-up on and off: its reads showed in two runs of job 4, the CPU was
late for its picks 0.12 to 0.14 ms a pass of one position against 0.05, and 5 and 6 runs of one position found no
commands made for them against 3, each change of the warm-up having made the next runs' commands for the other kind.
`cfbf46a` weighs a run 1/32. At the full load that also took back the CPU's coming late for its picks (the late layers
were among the first 16, where a run whose commands were not made ahead makes its own between its CPU parts):
`aa953f1` came late in 231 layers of the passes of one
position (0.26 ms a pass, against 0.01 to 0.04 for `8b63c8f` in its job), `cfbf46a` in 51 (0.06, against 0.05 and
0.06). How often the warm-up went on and off at the full load was not counted.

**The thread that makes the commands waiting out the pool's calls** (built, measured, taken out). It made a layer
of the next runs' commands only between two calls of the CPU's pool, spinning meanwhile, so as not to slow the CPU's
experts. Without the warm-up it looked like a small gain at the full load (91.79 and 91.34 tok/s against 91.00, a call
of 1, 2, 3 experts 43.4, 68.4, 96.9 us against 44.8, 72.2, 107.3); with the warm-up it lost 8%: 87.08 tok/s against
94.40 and 94.70 without the wait (`9219a5f`, one job), the CPU's experts 34.5 us against 30.3 and the CPU late for
its picks in 276 layers of the passes of one position against 177. With the wait, the warm-up had given 2.8 to 5.3%
in four jobs (89.12 against 86.64 and 86.69; 90.58 against 85.61 and 86.47; 91.87 and 92.26 against 87.91; 88.84 and
88.17 against the same build without the warm-up, 84.53).

**Two more trials with the warm-up, not kept** (one job, the full load, the build with the wait): the moves' leavers
put into RAM in pieces of 37 KB for 147 (`COPY_BLOCKS`), so that the CPU looks for its picks more often while it
copies them, 90.97 tok/s against 92.27 (the way there 4.0 to 4.2 us for 4.8 to 5.1, the late layers 222 for 240);
and only the next step's commands made ahead, none of the checking runs' (`KEYHOLE_MADE_RUNS=1`), 89.24.

**The checking run in halves at the full load** (measured, not kept as the words' setting). With `KEYHOLE_HALVES`
unset (the nearest to half of a run's positions that the card binds: 2 of 3 and 2 of 4) the reply was written at
93.10 tok/s against 91.46 in one piece in one job; passes of three took 20.2 ms for 21.2, of four 21.5 for 23.9, of
one 12.5 for 12.7 (the commands' thread made fewer runs' commands). A checking run of two cannot be split (a first
half of one position binds B's rows one position on, `docs/negative-results.md`). `KEYHOLE_HALVES=share` puts a
checking run in halves only while the CPU's share is 20% or more, as the warm-up; the warm-up wins over the halves
where both apply (a run in halves has none), and the words keep `KEYHOLE_HALVES=0`.

**Exact.** The gates on `cfbf46a` (and on `aa953f1` and `9219a5f` before it), each its recorded hash with every pick
the lab's: the 4-bit-experts file `7b1ae35bde8da98a` (also `--batch 46`), with experts moving `8186ed5c33755dce`
twice; UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M with experts moving `1473da52e9df4fdb`
twice; the 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4` and `--batch 46`, its head's cache
`eed15236e4922751`, the prompt with the engine's reply `46df262d3e0cafc5`. `cargo test` on `cfbf46a`: 173 passed. `node app/tests/app.mjs` (the
words' settings, `KEYHOLE_WARM=share` for unsloth's files among them), on `9219a5f`: ok. The gates run without the head, where a run's warm-up is the one it had before (`verify` makes it in
every run); the followed runs above are what put the warm-up by share and the commands' thread through a written
reply.

**unsloth's files at what a full context leaves them** (merged main `09d919f`, the same build without and with
`KEYHOLE_WARM=share` in turn in one rig job a file, following the kept drawn reply; `--ctx 262144`, 16-bit keys):
UD-IQ4_XS with 2,224 experts in VRAM (`--vram-gb 3.79`) wrote 90.18 tok/s without, 94.77 with, a pass of one
position 12.7 and 12.0 ms; UD-Q4_K_XL with 1,642 (`--vram-gb 3.78`, 21 GB of RAM) 79.02 without, 86.15 with, 14.0 and
12.4 ms, its prompt read at 702.52 and 704.55 tok/s. One run each.

**Not checked:** a served session at a long context; where between 1,899 and 5,356 experts in VRAM the warm-up
begins to pay (the 20% was not tuned; at 5,356 the share is some 6%); Flash-Next, which has none of this unless
`KEYHOLE_WARM=share` is set.

**Not checked:** unsloth's files at a full context with the warm-up (the words set it for them too); a served
session at a long context; where between 1,899 and 5,356 experts in VRAM the warm-up begins to pay (the 20% was not
tuned; at 5,356 the share is some 6%); Flash-Next, which has none of this unless `KEYHOLE_WARM=share` is set.

## The scratch's experts from RAM without the CPU's packing (2026-12-07)

At a full context's experts (262,144 positions with 16-bit keys, `--vram-gb 3.361`: 1,899 experts in VRAM) a long
read's pair of pieces waits for the CPU: of a piece-layer of 1,024 positions the CPU's experts took 18 to 22 ms, and
the main thread packed the scratch's experts (RAM's that 32 positions or more picked, some 30 a piece-layer) into
memory the GPU copies from, 2.2 to 3.3 ms more (`results/qwen-read.md`, "A read where VRAM holds few experts").

**Off by default: on with `KEYHOLE_SCRATCH_RAM=1`.** Off, nothing of it runs: no RAM is taken at the load, no VRAM
set aside, the load as fast as without it, every output as before. On, the output is the same to the bit too
(from 32 positions, as without it); the cost is some 4 s of the load and 198 MB of VRAM's spare. What would make it
a default: the RAM taken lazily, once a long read first has a scratch of some size. On, at the full load, the chat
prompt read at 927.16 tok/s for main 09d919f's 861.73 (7.6% faster), written 92.72 for 92.96 (below).

What was built (`engine/src/qwen4/direct.rs`, `batch.rs` `scratch_plan`, `gpu.rs` `Importer`, `store.rs`):

- **The store's RAM is the GPU's own memory too** (VK_EXT_external_memory_host): 13.9 GB of the 16 GB store in 13
  pieces of whole slots, from its first byte (RAM_GB, 14). The driver keeps what it takes in place, so the store's
  lock and the working set it asked for let go of those bytes (`Store::driver_holds`), as a measurement of 2026-11-30
  found they must; nothing more of RAM is held. The driver's tables of RAM's pages took less VRAM than shows at a
  thousandth of a GB. The taking costs the load some 4 s: until the shared buffers were sized 11.50 and 11.82 s
  for main's 7.18 to 7.81 at the full load, a build's later runs; on a thread of its own beside the pipelines'
  making, which then took as long. A build's first run on this PC also has the driver compile its kernels anew
  (12.51 s with the switch off, 15.37 with it on): any new executable pays that once.
- **A long piece's scratch is laid out among the indexer's scores** (`Grouped::big`): a layer's attention writes
  them before it reads them, and between a run's picks and its next layer nothing reads them, so each round of the
  scratch's experts gets places of its own there (151 experts at a context of 262,144), the GPU lays all of them out
  before the layer's VRAM experts, and `long_experts` computes them in the same rounds, in the same order, as before.
- **The copy engine copies the 56 most picked** of them from RAM into a room of the run's own (A's and B's, 99 MB of
  VRAM each, beside the experts' room), as the file has them; a thread waits for each copy and sets the run's
  event, wgpu's queue waits for it (`Gpu::wait_for_copies`), and a kernel lays them out from the room as
  `kernels::split` lays a matrix out (a unit test: the same bytes). It lays any others out from RAM itself, a
  workgroup reading its 576 words in order. An expert in a slot past the RAM the GPU took is packed as before.
- **RAM's slots the GPU still reads are not written until it has** (`Store::gpu_reading`): which expert takes which
  slot is as it was, so RAM holds what it held; only a write into such a slot waits for the event.
- **All of it only while VRAM holds less than a third of the experts** (`scratch_copied`): there the CPU's experts
  are what a pair waits on. Otherwise the GPU is, and the scratch is packed as before (the default load: 5,356
  experts in VRAM). The rule counts experts in VRAM, so what each piece takes follows from the calls alone.
- **From 32 positions, as without it** (`SCRATCH_FROM_COPIED`). From 24 the read was faster still (below), but a
  long piece's sums then follow another split between the GPU and the CPU and its last bits move: measured, not a
  default.

Only for IQ4_NL experts as the file has them, and where RAM holds three quarters of the model's experts or more
(this file at 16 GB: 8,979 of 10,240), where it was measured: Flash-Next, the 8-bit file and unsloth's files take
no RAM and pack as before, also with the switch. `--scratch-from N` sets the threshold for every piece.

### The speed

Each build follows one kept drawn reply of 600 tokens to the 10,000-token chat prompt (`--follow`), both run from
one folder, in turn in one rig job; the full load adds `KEYHOLE_KV16=1`, `--ctx 262144` and `--vram-gb 3.361`:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --ctx 65536 \
  --ram-gb 16 --batch 1024 --head $HEAD4Q --temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT.bin
```

As it is, merged with main 09d919f, against that main in one rig job (one run each): with the switch off, the full
load's long read with 20 tokens written (`--tokens 20 --save`, the most likely token) kept the same 19,905,692
bytes on both; with `KEYHOLE_SCRATCH_RAM=1` (from 32 positions), at the full load, read 927.16 tok/s for 861.73,
written 92.72 for 92.96, the same passes.

As first built, on and from 24 positions (measured, not a default), merged with main 84b5b16, against that main,
in turn in one rig job each:

| load | build | read, tok/s | written, tok/s |
|---|---|---|---|
| full: 262,144 positions, 16-bit keys, `--vram-gb 3.361` (1,899 experts in VRAM) | main 84b5b16 | 877.16, 865.33 | 93.46, 92.08 |
| | this build | **973.14, 969.87** | 94.09, 89.84 |
| default: 65,536 positions (5,356 experts in VRAM) | main 84b5b16 | 1,025.31, 992.91 | 112.15, 110.00 |
| | this build | 996.40, 1,020.69 | 109.28, 111.01 |

Merged again with main 09d919f (the GPU's cache warm-up by the CPU's share), so, at the full load in one rig job:
read 973.77 and 938.78 tok/s for 856.29 and 859.40, written 93.74 and 91.37 for 93.22 and 92.57; the long read's
bytes the same as that main's from 24 positions, and the IQ4_NL file's scratch gate `1d3fc418c1c8fda7` on both.

At the default load VRAM holds more than a third of the experts, so the build packs as main does, to the bit; the
two read and wrote alike within what two runs of one build differ by. From 24 the read at the full load was 11.5%
faster, but its written passes were not quite the same ones: the read's last bits differ there, and three of the
reply's drafts were taken otherwise (passes of 3 and 4 positions: 3 and 2 for 1 and 3); a pass of one position
took 12.1 and 12.5 ms for 12.2 and 12.3.

What each step gave at the full load (read, tok/s; each against the build before in the same rig job):

| build | this build | the one before (8b63c8f) |
|---|---|---|
| the kernel lays the scratch out from RAM, in place; RAM's room waits for its reads | 904.62 | 862.94 |
| among the scores before the VRAM experts; writes into read slots wait instead | 888.94, 884.51 | 879.47, 832.55 |
| the kernel's reads through workgroup memory | 901.17, 874.64 | 869.77 |
| the copy engine, rooms of 32, from 32 positions | 929.62, 917.35 | 854.36, 853.43 |
| rooms of 56 from 24; rooms of 32 from 24; rooms of 32 from 32 | 971.80; 908.75; 894.17 | 855.08 |
| rooms of 56 from 24 (alone in a job, the first run of it) | 969.24 | |
| rooms of 96 from 16; rooms of 128 from 10 (the same job) | 935.86; 890.67 | |

Why the kernel alone gave little (`docs/negative-results.md`): its reads over the card's link took wgpu's queue as
long as the copy from packed memory had, and RAM's slots wait for them, which come after the layer the GPU is
running. The copy engine reads RAM within some milliseconds of the picks, beside the queue's kernels. Below 24
positions the GPU's part of a pair-layer grows past the CPU's (on the GPU's clock a pair-layer took 49.1 ms from
24, 51.0 from 16, 52.7 from 10; the CPU's experts of a piece-layer 14.6 to 15.3 ms, 9.7 to 10.6, 6.8 to 7.4). At
the default load (5,356 experts in VRAM) the GPU is the one waited on already: with the copy engine from 24
positions the read lost 1.6 and 3.5% (1,015.90 and 986.71 tok/s for 1,032.66 and 1,022.68), and from 32, one run
of each, 2.2% (1,005.79 for 1,028.05): hence the third, from which up none of it runs.

### Exactness

- At a given threshold the scratch holds the same bytes and the same kernels compute them. The long read with its
  moves and 20 tokens written (the full load's command with the most likely token, `--tokens 20 --save FILE`) kept
  the same 19,905,692 bytes on the build before and on this one from 32 positions (the scratch among the scores,
  with and without the copy engine), and from 24 positions on this build and on the build before with
  `--scratch-from 24` (packing); so did this build merged with main 84b5b16 and that main from 24. Two runs of
  this build kept the same bytes. At the default load (a context of 65,536, 5,356 experts in VRAM, the same command
  without `KEYHOLE_KV16` and `--vram-gb`) the merged build packs as main does: the same 19,905,692 bytes on both.
  The IQ4_NL file's scratch gate, `verify $MQ4E $C4/warm-wiki-300.bin $C4/iq4/model-check-prose.bin --vram-gb 9
  --still --batch 46 --long 1 --scratch-from 1` (5,086 experts in VRAM, so the merged build packs there):
  `1d3fc418c1c8fda7`, all 1,840 picks, on the build before, on this one as built before the rule of a third (the
  kernel laying every round out from RAM, with and without the copy engine), and merged. A read that ends in a lone piece of 757 positions
  (the chat prompt's first 8,949 tokens), which goes as its halves of 378 and 379 (`Joint`), kept the same
  19,901,488 bytes at the full load on main 84b5b16 from 24 positions and on the merged build.
- From 24 positions at a full context's experts the GPU computes experts the CPU computed before, so a long piece's
  sums follow another split, as at any other threshold: that read's logits differ from the build before's from the
  first token written (the largest difference 1.25, the KL 1.45e-3 on average and 1.1e-2 at most, the most likely
  token the same at 20 of 20).
- No gate runs a piece of 512 positions or more but the `long` group's, which sets `--scratch-from 1`. On this
  build merged with main 84b5b16: the 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4` and with
  `--batch 46`, its head's `mtp` `eed15236e4922751`, its reply `46df262d3e0cafc5` (all 3,760 picks); the 4-bit-experts
  file `7b1ae35bde8da98a` (also `--batch 46`), `--trades 0` `401d9f82e94733f6`, its experts moving
  `8186ed5c33755dce` twice; UD-IQ4_XS `ccedd55e2892fec9` (also `--batch 46`) and its long `891f4e9347a00485`;
  UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M `60a33d67c58763ac` (also `--batch 46`), moving `1473da52e9df4fdb` (three
  times), its long `df8e07a8ebf5956c`; UD-Q4_K_XL's long `c09200d20c5c058d`; the 8-bit file moving `29eeef05169b0f04`;
  `KEYHOLE_LATE=0` `21dc5e3f7572de96` (UD-Q4_K_M) and `ff090eeae4de6577` (4-bit experts); Flash-Next `f6619eb5c28cdb77`
  (also `--batch 46`), moving `17824bbef4fa73ec` and `af0aea7703ac6ea4` (`--batch 46 --trades 0`), its `back` the same
  bits at 9 of 9 rows, `2ccb92608d152a86`. `cargo test`: 175 passed.

### Not done, not checked

- Flash-Next with this path (its 24 GB of RAM hold a third of its experts, and its long reads wait on the drive);
  a kernel for the 8-bit file's and unsloth's experts (not built); a served session at a full context; reads of
  other lengths; VRAM holding between a third and a half of the experts. No control was run.
- The load's 4 s: the taking could wait until a long read first has a scratch of some size.
- The rooms' 198 MB are VRAM beside the experts' room: at the default load the experts are as many as before, and
  the spare (KEYHOLE_SPARE_GB) is that much smaller.

## A fourth round on reading and writing: 10.6% more written at a full context's load, like for like (2026-12-07, morning)

What went in, each in its own section above and each keeping every bit (the 36 gates print their hashes):

- **A pass's CPU side between two runs** (above): the clock's places copied into RAM on the GPU, so that a served
  pass no longer reads them from the driver (0.33 ms of KEYHOLE_TIMES, which the app sets), the logits into RAM
  under an event, the n-gram rows read while the CPU waits for a draft step.
- **A lone piece of a prompt as its halves, the card kept busy while it waits, and a request's pictures known by
  their text** (above): a piece of 256 to 1,024 tokens read 28 to 35% faster at a full context's load; a request
  with nine pictures 26.9 ms before its read to 2.4.
- **The nineteenth and twentieth kernel passes** (`results/qwen-kernels.md`): the delta rule by a relay, a step's
  attention by class, runs of 3 and 4 asking ahead in the down products, the relay's norms outside its walk.
- **The cache warm-up where VRAM holds few experts** (above): the next layer's weights read while the GPU waits
  for the CPU's experts, chosen by the CPU's share (`KEYHOLE_WARM=share`, which the 4-bit and 5-bit words set).
- **The scratch's experts from RAM without the CPU's packing** (above): off unless `KEYHOLE_SCRATCH_RAM=1`; with it
  a long read at a full context's load is 7.6% faster, for some 4 s more at the load.

**Like for like.** Main `8b63c8f` (the round's start) and main `2442db6` (its merges) from the same folder, A B A in
one rig job a load, following the kept drawn reply of the session-like prompt (the command of "A round on reading
and writing", `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`, with `KEYHOLE_WARM=share` as the words set
it, which `8b63c8f` does not read):

| load | build | written, tok/s | read, tok/s | ms a pass of 1, 2, 3, 4 positions |
|---|---|---|---|---|
| the word's (5,356 experts in VRAM) | `8b63c8f` | 110.72 | 1,030.07 | 10.9, 14.2, 16.3, 17.9 |
| | `2442db6` | **114.73, 114.72** | 1,028.06, 1,026.98 | 10.4, 13.8 to 13.9, 15.7 to 15.8, 17.2 to 17.5 |
| a full context's (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`: 1,899) | `8b63c8f` | 92.02 | 897.97 | 12.6, 17.6, 20.8, 23.5 |
| | `2442db6` | **102.21, 101.64** | 898.80, 898.42 | 11.2 to 11.3, 15.9, 19.1 to 19.4, 21.7 to 21.8 |

The reply is written 3.6% faster at the word's load and 10.6% faster where a full context leaves VRAM 1,899 experts;
a read of 10,000 tokens in pieces of 1,024 is as fast as before at both (the lone pieces' and the scratch's gains are
in their own sections). unsloth's files at a full context's load, the same build without and with the warm-up:
UD-IQ4_XS 90.18 to 94.77 tok/s, UD-Q4_K_XL 79.02 to 86.15 ("The cache warm-up where VRAM holds few experts").

**The gates on `2442db6`**, every group of `CONTRIBUTING.md` and `results/quants.md`: all 36 print their recorded
hashes (the 8-bit file a token at a time, with `--batch 4` and `--batch 46`, its head's cache both ways, the budget
of 8, the reply, with experts moving; the 4-bit-experts file, also `--batch 46`, with experts moving and without the
late moves, `--batch 46 --trades 0`; UD-IQ4_XS, also by expert and `--batch 46`; UD-Q5_K_M; UD-Q4_K_M, also `--batch
46`, by expert, with experts moving and without the late moves; UD-Q4_K_XL, also `--batch 46`, by expert; UD-Q5_K_XL,
also `--batch 46`; UD-Q6_K_XL; Flash-Next, also `--batch 46`, with experts moving, `back`, the budget of 8). `cargo
test`: 175 passed.

**Measured and not merged** (`docs/negative-results.md`): the head's draft step 0.04 ms shorter on the GPU (its ten
largest merged in workgroup memory, its attention in 16 parts), the written speed not up; the drawn guess from a top
20 found on the GPU; streaming a read's RAM experts to the GPU with the CPU's packing; halves at a full context in
place of the warm-up; every worker of the pool looking through a run.

**Not checked:** a served session on this build; Flash-Next's speed; where between 1,899 and 5,356 experts the
warm-up begins to pay.

## The scratch's RAM taken when a read first needs it (2026-12-07)

"The scratch's experts from RAM without the CPU's packing" (above) had the GPU take the store's RAM at the load:
some 4 s more of every load with `KEYHOLE_SCRATCH_RAM=1`, also of a session that never reads a long prompt where
VRAM holds few experts, and 198 MB of VRAM's spare from the start. Now nothing is taken at the load, and no VRAM
set aside. Still off unless `KEYHOLE_SCRATCH_RAM=1`; off, nothing of it runs.

What was built (`engine/src/qwen4/direct.rs` `Direct::begin`, `adopt`, `Qwen4::scratch_take`; `store.rs` `Holder`;
`batch.rs` `pieces_begin`):

- **Begun by a read.** Before each piece, or pair of pieces, of a read, once VRAM is made room in: the first piece
  of 512 positions or more that meets VRAM holding less than a third of the experts makes the copy engine's two
  rooms (198 MB of VRAM) and starts a thread that has the driver take the store's RAM, 13.9 GB in 13 pieces of a
  GiB, one after the other. The read packs the scratch as before meanwhile. Before each later piece the thread is
  looked at, never waited for; once it is done, the pieces after it take the scratch's experts from RAM. Only
  there, so that a piece's layers, and both halves of a pair, all go one way. A session that never meets the
  condition takes nothing: at the default load (5,356 experts in VRAM) not until the context's keys leave VRAM
  fewer than 3,413 experts.
- **The store's lock moves with each piece**: let go of just before the driver takes it, taken again for a piece
  the driver refuses, which ends the taking (`Holder::holds`, what `Store::driver_holds` was). Only the working
  set's least moves with it, not its most (below).
- A model dropped while the thread runs stops it after its piece and gives back what it took.

What was found on the way, at the full load (262,144 positions, 16-bit keys, `--vram-gb 3.361`: 1,899 experts in
VRAM), the chat prompt with 20 tokens written (the most likely token), every row of a block in one rig job, each
variant a build made for the measurement and not kept:

| what | read, tok/s | without the switch, same job |
|---|---|---|
| the working set's most lowered with its least, as at the load | 859.22; 838.73 | 896.06; 895.64 |
| the same, the thread at the lowest priority (-15) | 843.92 | 896.06 |
| the most where the store set it | 892.91 (taken in 7.28 s) | 895.64 |
| the most kept, the rooms made at the load | 941.95 (taken in 4.80 s) | 917.38 |
| the most kept, the rooms made at the load, pieces of 256 MiB each followed by a rest as long as it took | 905.59 (not done within the read) | 917.38 |

Lowered with the least, the most had Windows take the process's other pages from its working set as each piece
lowered it: the CPU's experts took 1 to 7 ms a piece-layer more while the thread ran. Without the lock moved at all
(the driver and the lock both holding the RAM), the read failed after its first pair: "Not enough memory left" in
`Queue::submit`, as the measurement of 2026-11-30 had found at the load. Paced, the cost was spread thinner but
not smaller: pieces of 256 MiB with rests made the pairs 0.01 to 0.05 s longer each for the whole read and did not
end within it; nor within a read of 20,000 tokens (the chat prompt twice), where, the rooms made as the taking
began, the read was 867.15 and 863.35 tok/s for main's 897.87 in the same job, its pairs 2.18 to 2.46 s for 2.15
to 2.22 all through, and no faster pair after. A thread that only waited 7.3 s, the rooms made and nothing taken: the pairs as without the switch but the first,
0.40 s longer, in that executable's first run, where the driver compiles anew (not repeated). The process's VRAM
grew 179 to 200 MB during each read, also where nothing was taken: not the driver's tables of RAM's pages.

### The speed

As built (the most kept, pieces of a GiB one after the other, the rooms made as the taking begins), against main
`2442db6` (the same engine code without this change) from the same folder, in one rig job, the full load, a
prompt of 20,000 tokens (the chat prompt twice), one token written (`--tokens 1`):

| build | read, tok/s | s a pair of pieces of 1,024, in order |
|---|---|---|
| main, without the switch | 899.68 | 2.45 2.15 2.20 2.22 2.17 2.24 2.25 2.23 2.24 1.92 |
| main with the switch (the RAM taken at the load, 14.7 s) | 974.11 | 2.37 2.00 2.02 2.04 2.03 2.04 2.03 2.04 2.04 1.77 |
| this build with the switch (loaded in 10.7 s) | 945.79 | **2.60 2.24** 2.04 2.08 2.03 2.05 2.07 2.04 2.05 1.80 |

The thread took 13.9 GB in 13 pieces in 4.88 s, from the read's position 0; the copy path from position 4,096.
The eight pairs after it took 16.16 s, for 16.01 with the RAM taken at the load (0.9% more) and 17.47 without the
switch (7.5% less). The two pairs beside the thread took 4.84 s for main's 4.60: **5.2% longer**, so a read beside
the taking is slower than main's, not as fast; the read as a whole was 5.1% faster than main's. With the chat
prompt alone (10,000 tokens, `--tokens 20 --save`, that executable's first run), 922.73 tok/s for main's 899.85.

The load, three each in turn in one rig job (a prompt of 16 tokens, after a first run had compiled the kernels):
loaded in 10.8, 10.8 and 10.8 s with the switch, for main's 10.9, 10.8 and 10.8 without it ("until the shared
buffers are sized" 7.06 s for 7.03 to 7.04); main with the switch 14.9 s (11.10).

The bits: with `--tokens 20 --save` at the full load (the copy path from position 4,096 of the chat prompt), the
same 19,905,692 bytes (MD5 `dada4b5741d0965d2893ca48e996d45c`) from main `2442db6` without the switch and from this
build with it and without it.

Following the kept drawn reply of the chat prompt (600 tokens written, `--follow`; the command of "A round on
reading and writing" with `KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`), in one rig job: main without the switch
read 899.28 tok/s and wrote 95.92; this build with it read 898.52 and wrote 94.96 (the thread done in 5.14 s, the
copy path from position 4,096); main with it (taken at the load) read 968.16 and wrote 95.69. Again, this build
first and last in one rig job: read 923.43 and 921.12 (the thread done in 4.89 and 4.94 s) for main's 899.92,
wrote 96.29 and 96.02 for main's 96.29. A read of 10,000 tokens with the taking in it is as fast as main's to 2.6%
faster (what its last three pairs gain, less what its first two lose), not as fast as with the RAM taken at the
load; the reply after it is written as fast as main's.

**The gates** on this build (the switch off, as they run): iq4 (the 4-bit-experts file `7b1ae35bde8da98a`, also
`--batch 46`; UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`), long (UD-Q4_K_XL by expert
`c09200d20c5c058d`, UD-IQ4_XS by expert `891f4e9347a00485` and `--batch 46`, the 4-bit-experts file `--trades 0`
`401d9f82e94733f6`), late (UD-Q4_K_M `1473da52e9df4fdb` twice, the 4-bit-experts file `8186ed5c33755dce` twice),
q4km (`60a33d67c58763ac`, also `--batch 46`, moving `1473da52e9df4fdb`, by expert `df8e07a8ebf5956c`): all 16
print their recorded hashes, every pick the same. `cargo test`: 175 passed, 0 failed.

### What would still argue against turning it on

- **The read beside the taking is slower than main's**, once a session: its pairs 4 to 5% longer for the 5 to
  7 s the thread runs (0.24 s in the read above). A read that ends before the thread does is that much slower than
  main's, and so is the reply written beside the rest of it: the first 2,048 tokens of the chat prompt with 300
  tokens written (the most likely token; the same tokens in every run), A B A B in one rig job, read at 801.73 and
  799.60 tok/s for main's 837.48 and 838.35 and wrote 98.15 and 98.81 for 103.80 and 104.06 (5.3% less; a pass of
  one position 13.2 and 13.3 ms for 12.7). The pieces after the thread gain some 7%. Taken more slowly, it cost as
  much or more, spread over longer (above). Nor is it the processor's time: in another such job (a build made for
  the measurement), the thread at the lowest priority read 809.96 tok/s, in Windows' background mode 791.77, held
  to one hardware thread 789.09, as built 764.79 and 759.63, for main's 838.76; every one wrote 97.46 to 98.24 for
  main's 103.55.
- **The lock's moves bear weight.** Without them a submission failed for want of memory; if Windows refuses a
  move, the taking stops there and says so, and the store goes on as it is. Measured on this PC's driver only.
- **198 MB of VRAM's spare** go to the copy engine's rooms from the taking on (KEYHOLE_SPARE_GB is that much
  smaller), and 13.9 GB of the store's RAM are the driver's for the rest of the session.

### Not checked

- A served session; the default load reaching the condition as a long context's keys leave VRAM (the taking then
  begins in the middle of a session);
  Flash-Next and the files other than the 4-bit-experts one (they take nothing, as before); VRAM holding between a
  third and a half of the experts. No control was run.

### On by default

Turned on on 2026-12-07 (`KEYHOLE_SCRATCH_RAM=0` turns it off): what it costs comes once a session, in the first
long read at such a load, and what it gains comes in every long read after it. Checked on the merged build, in one
rig job at the full load (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`, the chat prompt, `--tokens 20 --save`,
the most likely token): without the variable the thread took the RAM from the read's position 0 and the read went
at 908.86 tok/s; with `KEYHOLE_SCRATCH_RAM=0`, 890.97; both kept the same 19,905,692 bytes, MD5
`dada4b5741d0965d2893ca48e996d45c`, as above. The 36 gates on the same build print their recorded hashes, every
pick the same (the 4-bit-experts file's gates at `--vram-gb 9` hold more than a third of the experts in VRAM, so
they reach the load's part of it and not the taking). `cargo test`: 175 passed, 0 failed. Still not checked: a
served session.

## The drafting head of 2026-12-07: 7 to 14% more written where the text is drawn (2026-12-08)

On 2026-12-07 unsloth published a new release of the drafting head, `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (the
repository's commits "Official Qwen4 MTP update"; its revision `252c8a4`): the same name and size, 2,006,805,984
bytes, and other bytes, `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6` where the release before it
was `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89`. By the repository's own benchmark (llama.cpp,
three drafts a pass) its second and third drafts are kept more often: 0.68 and 0.54 of them, for 0.49 and 0.16.

The same commits gave the first part of every model file a new SHA-256: those files hold the head too, as their
block 40. The repository's `graft_mtp.py` (read, not run) turns a file of the earlier release into the new one only
where the file's header is the new release's header byte for byte, and only in the byte range of the tensors whose
names begin `blk.40.`: the new model files differ from the earlier ones in their own copy of the head alone. The
engine never reads that copy (`engine/src/qwen4/open.rs`: the layers are `block_count` less `nextn_predict_layers`;
the head is read from its own file), so no model file needs to be downloaded again: the app's catalog keeps the model
files at the earlier revision (`85a5118`) and takes the head from `252c8a4`.

The head's 4-bit copy made of the new head (`$E make head-q4`, 1 s) is
`f4d475ad5dfb93a65c66a454fcb35ffa0fb6004278104513bdcdd9c05eb39988`, the SHA-256 that llama.cpp's `llama-quantize`
(b12977) gives too, with the flags of [made-files.md](made-files.md).

**The two heads on the same passes.** The 4-bit-experts file, each prompt of 10,000 tokens followed by 600 tokens
drawn as the app draws them, the head's 4-bit copy of either release. One run with the earlier head kept its text
(`--save`), and every run compared wrote that text (`--follow`), so that both heads draft at the same positions. The
confidence a further draft needs is the engine's own for drawn text (0.8) where `--sure` is not given. The new head's
runs at that floor on all three prompts, and the earlier head's 129.85 on the chat, are of one rig job; each prompt's
other runs are of a job of its own.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 KEYHOLE_WARM=share \
  $E run $MQ4E $C/qwen4-35b/warm-wiki-1200.bin $C/qwen-keep/PROMPT.bin --tokens 600 --ctx 262144 --ram-gb 18 --batch 1024 \
  --head HEAD --temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT.bin [--sure P | --draft K]
# HEAD: $HEAD4Q made of either release; KEPT.bin: the earlier head's run of the same command with --save KEPT.bin
```

| prompt | head | written, tok/s | tokens a pass | drafts made, kept |
|---|---|---|---|---|
| chat | earlier | 126.45 (the run that kept the text), 127.86, 129.85 | 1.76 | 296, 260 |
| chat | new | **147.26, 145.95**, and 119.56 (below) | 2.25 | 381, 333 |
| prose | earlier | 131.97 (kept), 137.14, 139.51 | 1.65 | 305, 237 |
| prose | new | **148.58** | 1.92 | 396, 288 |
| python | earlier | 136.44 (kept), 137.53 | 1.63 | 275, 231 |
| python | new | **149.94** | 1.99 | 427, 299 |

- Written 13.8% faster on the chat, 7.4% on the prose and 9.0% on the code: the new head's runs against the mean of the
  earlier head's runs but the one that kept the text. Within one job, the chat's 147.26 and 145.95 against 129.85; and
  at the floor 0.85 (below), 144.13 and 144.32 against 127.49 and 128.43.
- The new head's first run on the chat wrote 119.56 tok/s on the same passes as its two later runs (267 of them, 2.25
  tokens a pass): its passes of four positions took 27.7 ms each, where the earlier head's took 19.0, its CPU spending
  11.69 ms of such a pass on the experts in RAM for 4.62, and one pass of seven positions took 92.6 ms. The later two
  runs of the same command wrote 147.26 and 145.95. The cause of the slow run was not found.
- Other floors with the new head, on the same passes. Chat: 0.85 wrote 144.05, 143.50, 144.13, 144.32; 0.9 143.40,
  142.76, 138.46, 143.34; `--draft 2` 135.54, 141.02. Prose: 0.9 146.54, 145.08. Code: 0.85 146.50, 0.9 145.43, 0.95
  142.53. None was faster than the engine's own floor, which stays. The earlier head at 0.85 on the chat: 124.43,
  127.49, 128.43.

**Served, as Claude Code asks.** `lab/session.py drawn` (a prompt of Claude Code's shape, 1,161 tokens, and one reply
of 1,500 tokens drawn with seed 1) and `lab/session.py session` (eight requests of Claude Code's shape at temperature
0, tool calls among the replies), against `engine serve` with the same file and flags:

```
KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 KEYHOLE_WARM=share \
  python -I lab/session.py drawn|session $E OUT $MQ4E $C/qwen4-35b/warm-wiki-1200.bin --ctx 262144 --ram-gb 18 --head HEAD [--sure 0.85]
```

| run | earlier head | new head |
|---|---|---|
| the drawn reply, written, tok/s | 152.6 | **174.2** (172.6 with `--sure 0.85`) |
| the session at temperature 0, written, tok/s (tokens) | 180.2 (1,310) | 179.3 (1,257) |

The drawn reply was written 14.2% faster. The session at temperature 0 was not faster; its two runs wrote texts of
their own (what VRAM holds differs from run to run, above), so its passes are not the same passes. Why its drafts gain
nothing was not looked into.

Not measured: the 8-bit file with the 8-bit head (the app's `qwen4-35b` and `qwen4-35b-exact`), unsloth's UD files,
contexts past 10,000 tokens. Flash-Next's head is another file, ggml-org's, and is not changed. The app reads the head
on a PC once to know its release by its SHA-256, and offers the new one where the earlier one is there
([docs/app.md](../docs/app.md), "Models").

## Weights read into the card's cache beside the kernels that wait: 5% off the layers up to their picks (2026-12-08)

A written pass of one position spent 5.74 to 5.75 ms in its layers up to their picks at the word's load, on the GPU's
clock, for some 3.6 ms of bytes. Most of the rest is a few microseconds a kernel, small kernels after the ones they
depend on; and a small product read cold from VRAM waits on its first loads: the router's 40 runs took 0.272 ms of a
step and 0.141 alone with their weights in the card's 64 MB cache (`results/qwen-kernels.md`, "The twenty-first
pass", which has every trial). What went in, neither of which changes a kernel's arithmetic:

- **Fetches** (`k::fetch`; `KEYHOLE_FETCH=0` turns them off): a kernel of 16 workgroups that reads weights and writes
  nothing a kernel reads, dispatched with no barrier before it beside a kernel that waits more than it reads, so that
  a product a few kernels on finds its weights in the cache. The router's beside the write-back after the token
  mixer; in the attention layers the indexer's q and k projections beside the mixer's down product, the attention's
  output product's first 2 MiB beside the indexer's choice and its next 4 MiB beside the attention by class; in the
  linear layers their output product's first 4 MiB beside the delta rule. Steps and short runs only.
- **A layer's mixer and the rest up to its picks in one compute pass** where nothing is copied between them
  (`KEYHOLE_ONE_PASS=0`: two passes, as before).

**Like for like.** Main `13057a4` and this build from one folder, in turn in one rig job, following the kept drawn
reply of the session-like prompt (the command of "A round on reading and writing", `KEYHOLE_HALVES=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_WARM=share`); every run the same most likely token at 599 of 599
positions as the kept run and KL 0.00e0:

| load | build | written, tok/s | read, tok/s | ms a pass of 1, 2, 3, 4 positions | of it the layers up to their picks |
|---|---|---|---|---|---|
| the word's (5,457 experts in VRAM) | `13057a4` | 117.29, 117.69 | 989.17, 1,026.15 | 10.8, 14.0, 17.4 to 17.6, 18.3 to 18.5 | 5.74 to 5.75, 6.35 to 6.36, 7.28 to 7.29, 8.17 to 8.23 |
| | this build | **122.18, 119.89** | 992.17, 1,027.62 | 10.3 to 10.5, 13.3 to 13.7, 16.9 to 17.6, 18.1 to 18.5 | **5.44 to 5.45, 6.09, 7.06 to 7.07, 7.85** |
| a full context's (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`: 1,899) | `13057a4` | 107.03, 103.43, 100.17 | 873.62 to 884.27 | 11.6 to 12.1, 16.0 to 17.5, 20.2 to 21.1 | 4.45 to 4.51, 4.73 to 4.75, 5.56 to 5.60 |
| | this build | 102.50, 105.58, 103.86 | 873.95 to 882.70 | 11.5 to 12.0, 16.4 to 16.9, 20.3 to 21.4 | **4.28 to 4.30, 4.63 to 4.64**, 5.54 to 5.55 |

- **At the word's load** the layers up to their picks take 0.30 ms less a pass of one position (5.2%), 0.26 of two, 0.22
  of three, 0.32 to 0.38 of four, and the reply is written 1.9 to 4.2% faster in that job (pairs in turn). An earlier
  job with the first build of this change (the router's and the indexer's fetches and the one pass) wrote 122.23 and
  122.12 tok/s for main's 121.24 and 119.83, its layers up to their picks 5.60 for 5.74 to 5.75. Part of the GPU's
  time saved goes to waiting for the CPU's sums, whose experts from RAM took 1.07 to 1.17 ms a pass of one position.
- **At a full context's load** the CPU's experts set the pass (the GPU waits 2.9 to 3.5 ms a pass of one position for
  them) and the cache warm-up already reads the next layer's weights in that wait: the layers up to their picks take
  0.15 to 0.23 ms less a pass of one position, and the written speed went with the run's place in the job (two jobs,
  this build first in one and main first in the other; the run in the middle wrote the fastest in each).
- **The read** is as it was: a prompt's pieces take neither change.

**The gates** on this build's engine (`6ed81ba`): every group of `CONTRIBUTING.md` and `results/quants.md`, 35 runs,
print their recorded hashes with every pick the lab's (the list in `results/qwen-kernels.md`, "The twenty-first
pass"). `cargo test`: 175 passed, 0 failed.

**Not checked:** a served session on this build; the other files' speeds (their gates ran); never waiting.

## A short run's experts with its positions together, and UD-IQ4_XS's short rows by eight threads: 4% more written (2026-12-08)

With the head of 2026-12-07 most of a written reply's passes check four positions (557 of 898 on the code prompt), and two
of their kernels did more than their bytes (`results/qwen-kernels.md`, "The twenty-second pass"):

- **A short run's VRAM experts' gate and up** read an expert's rows again for every position of the run that picked it; their
  workgroups now go with the run's positions together in the grid (`KEYHOLE_TOGETHER=0`: as before), so that those reads
  come at once and the card serves them once: a pass of four positions' shared and VRAM experts 4.51 to 4.14 ms on
  UD-IQ4_XS, 3.80 to 3.60 on the 4-bit-experts file. Every file takes it.
- **UD-IQ4_XS's hc_attn_up and hc_ffn_up**, Q6_K rows of 256 weights, ran a step at 218 GB/s with 24 of a row's 32 threads
  idle; a step and a short run now take them by eight threads a row (`KEYHOLE_NARROW=0`: as before): a pass's layers up to
  their picks 0.12 ms shorter at one position, 0.35 at two, 0.30 at three, 0.25 at four. UD-Q4_K_M and UD-Q5_K_M hold those
  matrices in Q8_0 (`results/quants.md`, "The files"); the XL files' were not looked at.

Neither changes a kernel's arithmetic: the gates that ran print their hashes, in runs of two to eight positions as a token
at a time. UD-IQ4_XS as the app starts it, the code prompt, 3,000 tokens of the most likely token with the head, both off
and on in turn, two jobs, each pair writing the same tokens:

| | written, tok/s | a pass of four: ms, of it up to the picks; the shared and VRAM experts |
|---|---|---|
| both off | 210.69, 209.50, 211.42, 210.35 | 16.4 to 16.6; 7.84 to 7.88; 4.51 to 4.53 |
| this build | **218.09, 219.34, 220.06, 218.34** | **15.8 to 15.9; 7.61 to 7.62; 4.14** |

3.9 to 4.1% more written. Not checked: the drawn text, a served session, never waiting, a full context's load; the other
files' speeds (their gates ran).

## Deeper drafts with the head of 2026-12-07: up to 8 a pass where the head is sure (2026-12-08)

With the head before this one a fourth draft and further ones did not pay ("A lower floor or deeper drafts", in
`docs/negative-results.md`): its later drafts were kept too rarely. The head of 2026-12-07 is kept more often, so the
question was put again: unsloth's UD-IQ4_XS as the app starts it, the code prompt, 3,000 tokens of the most likely
token, 0.1.4's release engine (`KEYHOLE_TIMES=1` for the counts):

```
KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share   $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16   --head $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf [--draft N] [KEYHOLE_DEEP=P before it]
```

- **What the head's drafts are worth by depth.** With three drafts a pass: 898 passes, 3.34 tokens a pass, 2,424 drafts
  made and 2,102 kept. Of the 557 passes that made three drafts, 22 kept none, 26 one, 30 two and 479 all three: a
  draft the rule lets through is kept 96, 95 and 94% of the time at depths one to three, and a step drafts on 88% of
  the time. The copies out of the context kept 142 of 269.
- **Up to 8 drafts, past the third at a floor of 0.7** (four runs in one rig job; the same text at 3, 6 and 8, another
  from token 2,276 on at 5): 216.92 tok/s with `--draft 3`, 219.65 with 5, 220.73 with 6, 222.05 with 8 (702 passes,
  4.27 tokens a pass, 2,843 drafts made, 2,298 kept). The drafts past the third are kept about 69% of the time, and a
  position past a pass's fourth costs 2.8 ms where the first four cost 2.1.
- **Up to 8 at a floor of 0.9, on the build with the chain of draft steps** (in turn in one rig job): 220.48 and 216.86
  tok/s for 211.45 and 212.39 with three drafts, 3 to 4.6% more. The 4-bit-experts file's reply to the same prompt:
  280.90 and 267.19 for 279.25 and 281.57, no difference beyond its runs' spread. A drawn text keeps three drafts
  under the rule (past the third a pass drafts on only where the most likely token is written or a call is being
  written); with the deeper drafts forced there at 0.9, 151.65 and 151.46 tok/s for 151.40 and 151.41.

**What went in.** The app and the launchers start the files in 4 or 5 bits with `--draft 8` and `KEYHOLE_DEEP=0.9`:
up to 8 drafts a pass, past the third only while the head's confidence stays at 0.9 or above, and never while a
reply's text is drawn. The engine's own default stays three; the 8-bit file, whose further positions cost more on the
CPU, and Flash-Next keep three.

**Not checked:** a full context's load, where a position costs more; a served session; the other unsloth files; the
8-bit file with deeper drafts.


## Deep passes as cheap a position as short ones, and the recurrent state in two copies (2026-12-08)

With up to 8 drafts a pass (above), passes of five to eight positions are common, and two of their kernels were the
dearer ones of runs of 2 to 4; and every pass wrote a copy of the recurrent state for each of its positions
(`results/qwen-kernels.md`, "The twenty-second pass"):

- **Runs of 5 to 8 positions take the delta rule's relay** (as runs of up to 4 did; `KEYHOLE_RELAY_SHORT=0`: as before),
  and **K-quant runs of 5 and 6 shapes of their own** on matrices of 8,192 rows or more (4 x 5 and 2 x 6 where 4 x 8
  computed eight positions; `KEYHOLE_FIVE_SIX=0`: as before): the layers up to their picks 0.40 to 0.49 ms shorter a
  pass of five to eight positions.
- **A pass writes its last position's state alone, and a refused draft's kept positions are walked again** from the
  copy the pass started from (`KEYHOLE_REPLAY=0`: a copy a position, as before). So the delta rule's state is held in two
  copies where it was held in eight with `--draft 8`, and the six others' VRAM, 378 MB, goes to the experts.

Each gives every word as before (`kbench rewrites delta`, `kbench kqshort`). UD-IQ4_XS, `--draft 8` with
`KEYHOLE_DEEP=0.9`, 600 tokens, off and on in turn in one job, the same tokens both ways:

| | experts in VRAM | written, tok/s |
|---|---|---|
| the code prompt, runs of 5 to 8 off, twice | | 199.36, 201.65 |
| the same, on, twice | | **202.45, 202.31** |
| the code prompt, the replay off | 6,297 | 203.46 |
| the same, on | **6,512** | **206.64** |
| a full context's load (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`), the chat prompt, the replay off | 1,972 | 127.29 |
| the same, on | 1,972 | **133.48** |

A drawn text (`--temperature 1 --top-p 0.95 --top-k 20 --seed 1`) is the same with the replay off and on, and with 6,294
experts in VRAM or 6,512. **Not checked:** the app's own full context (how its `--vram-gb` is reckoned was not looked
at); a served session; the other files; Flash-Next (a checking run in halves, `KEYHOLE_HALVES` other than 0, keeps a copy
a position).

## A pass's draft steps in a chain on the GPU, and the turnaround between two passes (2026-12-08)

At 0.1.4 a pass of four positions took 16.0 ms, of which the layers 12.56 and 3.4 outside them; its first draft step
ran behind the output on a guess, and each further step waited for the CPU to read the step before and submit it.

**What went in.** The further draft steps run on the GPU behind the first (`KEYHOLE_CHAIN=0`: as before). Between two
steps k::HEAD_NEXT copies the step's ten into RAM, says whether the pass may draft on (the rule's floors, written by the
CPU, with a margin of 0.999 so that it never stops a step the CPU would run), and writes the next step's input: its
position, and its token's row of the head's embedding, decoded from the list's rows (75.5 MB in RAM, none of VRAM), the
same bits as the CPU's decode. The CPU still applies the rule to the ten it reads and keeps exactly the drafts it kept;
where the guess fails, where the pass copies drafts from the context, or where it reads no more, a word in RAM stops the
steps that are not wanted. A step's commands are a buffer of their own, made while the CPU waits and sent only as far
as the floors let the pass draft; a step whose draft could not reach a rising floor is not run, the same drafts. Then,
with it: while the CPU waits for a step, the next run's work that needs no token of it (the moves' copies,
the leavers back into RAM from VRAM's copies, the run before's events cleared; `KEYHOLE_READY=0`: as before); the
head's ten largest by merges of sorted lists in workgroup memory, the same ten (its test `top10_is_the_cpus`); and the
guess's wait for the most likely tokens spinning on its event, with no poll of the device.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share [KEYHOLE_CHAIN=0]   $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q
the same with --tokens 1000 --temperature 1 --top-p 0.95 --top-k 20 --seed 1   (drawn)
```

- **The chain, on and off in turn in one rig job** (the same text, 898 passes, 2,424 drafts made, 2,102 kept): 212.01
  and 211.23 tok/s against 210.75 and 210.15; drafting a pass of four 1.27 ms against 1.44 to 1.46. Drawn (the same
  text, 534 passes): 158.06 and 157.73 against 156.89 and 157.01.
- **Where a pass of four's time went with the chain** (ms from the CPU's last sum): the output's kernels ended at 0.957,
  its logits were in RAM at 1.121 and the guess's part was done at 1.232; the three steps then ran about 0.45 ms each
  on the GPU while the CPU copied the logits out (0.16), picked (0.12), took back (0.05) and waited; after the last
  step the next run's CPU work came before its first submission: 0.09 before its rows, the rows 0.17, the read-ahead
  0.11, 0.16 to the submission. The 0.5 ms the table did not name was the head's work behind the output (its catch-up
  and the guessed step's commands, 0.56 to 0.62 ms a pass of four), done while the GPU computes the output.
- **The turnaround's pieces** (one job, the same text and passes): before the rows 0.08 to 0.02 ms and the read-ahead
  0.11 to 0.00 with `KEYHOLE_READY`; drafting 1.27 to 1.20 ms with the ten largest by merges; with the wait spinning
  too, 213.22 to 216.56 tok/s and a pass of four 16.2 to 16.0 ms.
- **Why a position past the fourth costs more**: the layers up to their picks take 7.82, 9.67, 10.26, 10.90 and 11.32
  ms for runs of 4 to 8 positions. Products of fewer than 100,000 rows give runs of 5 and 6 the kernel of runs of 2
  (three workgroups a row, the weights read three times) and runs of 7 and 8 the kernel of runs of 4 (twice).
- **Gates, on the build with the chain and before the turnaround's pieces**: `verify --still` `f6619eb5c28cdb77` (KL 1.3e-9, 46 of 46),
  the 35B's gate `c01cb1a95f03ab1d`, Flash-Next's `back --vram-gb 5 --head` the same bits at 9 of 9 rows
  (`44fb1d4e934ae8fc`), the 35B's `back` with the head and its list the same bits at 9 of 9 rows (`21e51a8162a2ba3e`),
  `cargo test --release` 177 passed. The pieces after it were not gated here.

**Not checked:** Flash-Next's speed with the chain; a served session; the 8-bit head; a full context's load.

## The logits a pick needs sent into RAM alone (2026-12-08, night)

A run's output sent all its logits into RAM, 1 MB a position, and the CPU copied them out; the chain's first step waited
on the GPU behind that copy (0.165 ms a run of four, 0.33 of eight), and where the text is drawn, behind the drawn
guess's scans of every logit. With `KEYHOLE_FEW=1` (off unless set; only with a checking run in one piece,
`KEYHOLE_HALVES=0`, as the app starts the files in 4 or 5 bits), where the caller writes the most likely token or draws
with top-k (64 at most), the GPU finds after the output's product each position's threshold T, which at least k of its
logits reach (k = 1, or top-k: the largest by an atomic maximum, then bins of half a logit below it), and writes into RAM
only the rows at T less 0.01 + 1e-4 temperatures or above, as pairs of row and logit; the other logits read minus
infinity. The draw weighs nothing more than 1e-4 temperatures below the k-th logit (sampling.rs), so the pick is the
same. A caller that may read every logit (`step`, a batch, a pass whose tokens are forced, top-k 0, the run command
with `--follow` or `--save`), or a position with more than 4,096 such rows, has its rows written whole, as before. `KEYHOLE_FEW=check` copies the whole rows too and
holds each position's most likely token and its draws from the few against them.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_DEEP=0.9 [KEYHOLE_FEW=1|check]   $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --tokens 1000 --temperature 1 --top-p 0.95 --top-k 20 --seed 1
the same with --tokens 3000 and no sampling flags (the most likely token)
```

| one rig job each, on and off in turn | tok/s on | off | the same tokens | a pass of four | rows sent a position |
|---|---|---|---|---|---|
| drawn, 1,000 tokens | 194.39 | 189.57 | 396 passes, 737 drafts made, 604 kept | 15.2 ms against 15.7 | 30.1, 96 at most |
| the most likely token, 3,000 tokens | 233.93 | 231.58 | 742 passes, 2,676 drafts made, 2,258 kept | 15.7 against 15.8 | 1.0, 2 at most |

- Drawn, a pass of four's next draft step had its guess 1.047 ms after the CPU's last sum against 1.266; the output's
  kernels took 0.03 ms more for the threshold and the pairs.
- `KEYHOLE_FEW=check` in the same jobs: the picks differed at none of 1,109 positions drawn and none of 3,433 of the
  most likely token (each on a run whose hot set gave the other text of a near tie).

**Not checked:** Flash-Next; a served session (the server's passes whose tokens are forced, and its requests at
temperature 0, which go through `write`, are sent whole); top-k other than 20; a full context's load.

**What went in.** The app and the launchers set `KEYHOLE_FEW=1` for the files in 4 or 5 bits, beside `--draft 8`; the
engine's own default stays off.

## A pass's n-gram rows read ahead draft by draft (2026-12-08, night)

A pass's drafts come one by one, and while the CPU waited for each draft step it read ahead the checking run's n-gram
rows (`rows_ahead`; 16 reads a token at this model's shapes) for the drafts so far. Each such read dropped the reads
begun for the drafts before it and started them all again, and the last draft had none: the checking run dropped them
once more and started its own at its start, between the chain's last step and its first submission. Now a read ahead
whose tokens begin a later list, after the same context, is kept and the rest follow it as a batch of their own
(`RowReads::extend`: the readers take every batch in flight in order, and `finish` gives them end to end), the drafts'
final list is read ahead once they are all known, and a checking run that finds its first tokens begun adds the rest.
`KEYHOLE_ROWS_EXTEND=0`: as before; `=check`: where a run takes reads begun ahead, the rows they read, in order, are held
against those it would ask for itself, and a difference stops the engine.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_DEEP=0.9 KEYHOLE_FEW=1 [KEYHOLE_ROWS_EXTEND=0|check]   $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

- **On and off in turn in one rig job** (the same tokens: 742 passes, 2,676 drafts made, 2,258 kept): 236.32 tok/s
  against 234.36. The rows before a run's first submission took 0.05 ms a pass of four against 0.11, and 0.10 a pass of
  eight against 0.33; a pass of four 15.5 ms against 15.6, of eight 23.8 against 24.0. The wait for the rows where the
  first layer ends stayed as it was (0.21 and 0.15 ms). A first pair wrote two texts that part at a near tie, its
  hot sets 6,251 and 6,262 experts.
- `KEYHOLE_ROWS_EXTEND=check`, a run of its own: the whole reply with no difference; its text and passes those of the
  first pair's run without the change (746 passes).

**Not checked:** a prompt's batches, which start their own reads as before; Flash-Next, whose n-gram rows share the
embedding's readers and are not read ahead; a served session.

## The head's floor on the files VRAM and RAM hold: 0.5 (2026-12-09)

A pass drafts on while the head's confidence in its drafts so far stays at a floor: 0.7 (`SURE`), and 0.8 where the
caller draws and no call is being written (`SAMPLED`, thinking and answers). Both were measured on Flash-Next's exact
mode, where a draft taken back costs a pass its reads from the drive. The Qwen4-35B-A3B files in 4 or 5 bits read no
expert from the drive, and a further position costs a pass about 2 ms. A served session of 97 requests on the
4-bit-experts file (round six's final build, the app's settings): passes that checked 1, 2, 3 and 4 positions took
10.54, 12.58, 14.97 and 17.10 ms. At its draft steps where no draft was made, the head's most likely token was the
token written at 42.6% of 8,178 first steps; by the head's probability, at 50.1% of 9,119 steps from 0.5 to 0.8, 31.1%
of 4,734 from 0.3 to 0.5, 20.3% of 1,091 below 0.3 (`Times::couple_report`, summed over the session's requests).

`KEYHOLE_SURE=P` and `KEYHOLE_SURE_DRAWN=P` set the two floors in either mode (draft.rs `first_floors`). A reply drawn
with a fixed seed and thought about at length: `lab/session.py long` with `KEYHOLE_SEED=1` and `KEYHOLE_ASK` (a question
on a Rust server that hangs under load while a handler awaits under a std Mutex; effort medium; 1,500 tokens, 753 of
thinking and 747 of answer), served from the 4-bit-experts file as the app starts it, one run each, two to a rig job
(`results/cache/lead/floors.sh`):

| floors (calls and exact text, drawn text) | written tok/s | passes in thinking | passes in the answer |
|---|---|---|---|
| 0.7, 0.8 (the engine's) | 158.8 | 470 | 396 |
| 0.5, 0.5 | 165.2 | 386 | 347 |
| 0.3, 0.3 | 164.3 | 351 | 332 |
| 0.3, 0.3, and drafts past the third in drawn text at 0.9 (`KEYHOLE_DEEP_DRAWN`) | 162.1 | 347 | 326 |

The four wrote the same text (each kind's count of tokens and of most likely tokens written are the same; the head's
drafts are checked by the draw, which they do not move). Below 0.5 the further positions cost what the passes saved.
The code reply at temperature 0 on UD-IQ4_XS as the app starts it (`results/cache/lead/now.sh xs`, one job, the two in
turn): 243.26 tok/s with the engine's floors, 244.75 with 0.5 and 0.5 (746 and 713 passes, 4.02 and 4.21 tokens a
pass), the same 3,000 tokens (the md5 of their list the same). The app and `chat.sh` start the files in 4 or 5 bits
with 0.5 and 0.5 now.

Past the third draft, 0.8 for the 0.9 the app gives (`KEYHOLE_DEEP`), with the floors at 0.5, on the code reply (one
job, the two in turn): 243.07 tok/s for 246.43, 698 passes for 711 (4.30 and 4.22 tokens a pass); the text the same
to token 2,276, where a near tie fell the other way at that load (6,432 and 6,446 experts in VRAM; the record above
met the same token at 5 drafts). A position past a pass's fourth costs more than the drafts there keep: 0.9 stays.

**Not checked:** the 8-bit file, where a further position costs the CPU more experts; Flash-Next, whose floors stay;
a served session of calls; one run each, so differences under 1% are not settled.

## The head's drafts kept by rejection sampling: a few points, where the head is unsure (2026-12-09, not built)

Where the reply is drawn, a draft drawn from a distribution q over the head's ten most likely tokens and kept by
rejection sampling (kept with probability min(1, p/q), else the token drawn from what the model's distribution p has
above q; Leviathan et al. and Chen et al. in `docs/prior-art.md`) keeps p, and is kept with probability Σ min(p, q).
The engine's draft (the head's most likely token, kept where the draw takes it) is kept with p of that token. With
KEYHOLE_TIMES and a caller whose draws are known, each draft step is now given both, from the model's logits at its
position (times.rs `kept_on_average`; q the ten as the draw weighs them, or at temperature 0.7 or 0.5 over the ten),
and the report splits drawn text from calls.

On the thinking reply above, with the engine's floors (1,408 steps of drawn text): the engine's drafts kept 63.0% on
average, by rejection 67.8% (67.6 at 0.7, 66.9 at 0.5). By the head's probability: 0.3 to 0.5, 28.0% and 44.8% (197
steps); 0.5 to 0.8, 45.4% and 52.2% (418); 0.8 to 0.95, 65.4% and 66.4% (253); 0.95 or more, 91.8% both (517). With
the floors at 0.5, the first drafts made: 68.5% and 71.9% (610 steps). On Claude Code's request of the page (`lab/session.py
drawn`, 123 tokens): its thinking 73.6% and 80.7% (80 steps), its call 94.7% and 95.1% (32). Where the head is sure the
two are the same; below, rejection gains a few points of what a draft keeps, by the passes above some 2 to 3% of a
thinking reply's speed (an estimate), and the text for a seed would no longer be the text without the head. Not built.

## The draw's number in the drafting rule: about 0.6%, not built (2026-12-10)

The head drafts its most likely token while the product of its probabilities stays at the floor (draft.rs `drafts`);
where the reply is drawn, the number the draw at each drafted position will take is known before the pass
(`Draws::number`), and the draft is kept only where that number falls in the model's share of the token. With
KEYHOLE_TIMES, `KEYHOLE_COUPLES=FILE` now appends each draft step to FILE (times.rs `couple_report`): its depth, whether a
draft was made, the head's two largest probabilities among its ten, the number u, its margin, and whether the head's most
likely and the draw's own pick were written.

The thinking reply of the floor's record above, served from the 4-bit-experts file with the app's floors (0.5 and 0.5),
seed 1 and seed 2 (1,500 tokens at 167.6 tok/s, 1,481 at 166.7; 2,733 draft steps, 1,478 of them a pass's first):

```
KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_COUPLES=FILE [KEYHOLE_SEED=2] bash results/cache/lead/floors.sh NAME=
# floors.sh: KEYHOLE_ASK, KEYHOLE_SEED=1, KEYHOLE_TIMES=1, the app's switches, lab/session.py long on the 4-bit-experts file
```

The head's most likely token written, by its probability p and r = u / p (r under 1: the number falls in the head's
own share of that token), at every depth:

| p | r under 0.5 | 0.5 to 1 | 1 to 1.5 | 1.5 or more |
|---|---|---|---|---|
| under 0.5 | 42.4% of 99 | 22.7% of 88 | 30.2% of 96 | 16.7% of 210 |
| 0.5 to 0.7 | 50.0% of 140 | 41.5% of 164 | 38.0% of 179 | 11.6% of 43 |
| 0.7 to 0.9 | 67.1% of 246 | 57.2% of 222 | 34.9% of 109 | |
| 0.9 or more | 89.4% of 566 | 86.3% of 546 | 60.0% of 25 | |

By r alone: 76.3% under 0.25, 65.3% from 0.75 to 1, 36.7% from 1 to 1.5, 16.2% from 1.5 to 3. The number separates the
drafts that stay from those that do not, but mostly where p already does. A position costs these passes about 2 ms
(1, 2, 3 and 4 positions: 10.0, 11.8, 14.3, 16.0 ms) at 167 tok/s, so a draft pays where it is kept at about a third.
A rule on p and r would make the drafts below p 0.5 with r under 0.5 (42.4% kept, 99 steps) and leave those from 0.5 to
0.7 with r of 1.5 or more (11.6%, 43 steps): about 18 tokens' worth of the 2,981 written, some 0.6%. The draw's own pick
from the head's ten in place of its most likely, where r is 1 to 1.5: kept 28.4% against 36.7% (409 steps). Not built:
the head's distance from the model stays the limit (above, "The head's drafts against the sampler's draws").

## What a pass's further positions cost, and the matrix units on short runs: 6 times slower (2026-12-10)

In a served session on the 4-bit-experts file (results/cache/code-2026-12-09-2155.log, 140 requests to 255,155 tokens),
passes that checked 1, 4 and 8 positions took 11.7, 19.5 and 35.0 ms. On the GPU's clock, the layers up to their
picks 6.01, 8.38 and 11.97 ms, the shared and VRAM experts 2.04, 3.52 and 5.36, the wait for the CPU's sums 0.95, 3.54
and 10.64, the output 1.06, 1.14 and 1.57 (`Times`, summed over the session).

`kbench step POS N` in Qwen4-35B-A3B's shapes (`KBENCH_MODEL=35b`, random weights, the experts in IQ4_NL's shapes, 7 of 8
picks in VRAM, no CPU part): runs of 1, 4 and 8 positions take 12.19, 13.35 and 16.96 ms at position 4,000, and 13.24,
14.27 and 18.52 at 200,000. From 1 position to 8 at 4,000: the VRAM experts 1.57 ms more, the attention's scores and
attend by class 1.04, the large dense products (the linear layers' 12352 x 2048 and 2048 x 4096, the attention's
9216 x 2048 and 2048 x 4096, the shared expert) 1.45, the mixers' 260-row products and fused jobs 0.88, the delta rule
0.44. At 200,000 the indexer's scores add 0.75 more at 8 positions.

**The matrix units on short runs** (`kbench mma short ROWS COLS 9`: the engine's kernel of each run's length, as qwen4.rs
makes and dispatches it, against `mma::q8` in a shape of 64 rows and 32 positions a workgroup, each read after 256 MB
cleared, us at the median of 9 rounds):

| product | the engine's kernel, 1 / 2 / 4 / 8 positions | the matrix units |
|---|---|---|
| 12352 x 2048 | 121 / 120 / 126 / 118 | 714 / 715 / 711 / 700 |
| 9216 x 2048 | 91 / 90 / 94 / 90 | 550 / 547 / 552 / 556 |
| 2048 x 4096 | 42 / 43 / 43 / 51 | 208 / 204 / 203 / 202 |

A position's bits on the units are the same in a run of 1 as in a run of 8, but the units are about 6 times slower at
these lengths, and the engine's own kernels hardly grow from 1 position to 8 alone. A pass's further positions cost
what their experts cost: each brings its own picks, read by the GPU from VRAM and by the CPU from RAM at their memory's
rates. In the session, RAM's share of the picks was 6.1% under 64,000 positions and 18.6 to 19.2% past 192,000, as the
keys and values take the experts' room in VRAM; written tok/s 185.6 and 134.9. At 8 positions a further one costs some
3.9 ms where a token costs 5.0 on average, so passes past 8 would hardly pay. Not built.

## The drafting head trained on the model's own replies: drafts kept a point more, no faster (2026-12-10)

The head (block 40, [docs/qwen4-mtp.md](../docs/qwen4-mtp.md)) learned from the model itself, on replies the model
wrote: at every written position, the KL divergence from the model's distribution over the next token (its 32 most
likely tokens and the rest's mass, given the 65,569 tokens the head drafts from with `KEYHOLE_HEAD_LIST=65536`) to the
head's, at a chain's first and second step. The routed experts, the indexer, the embedding and the output matrix stay;
the other 52,007,424 weights of block 40 learn through the Q4_0 grid the head's 4-bit copy stores them in (a
straight-through estimate), so that the file written holds what was trained and judged. `lab/headtrain.py` holds
every step; the engine's new `dump` command gives it the model's residual at every position.

**The corpus.** 159 requests of the kinds a coding assistant is asked (`headtrain.py prompts`: functions in 12
languages, explanations, programs with a bug, plans of a change, sums), each asked once of the 4-bit-experts file
served as the app serves it, with a chat window's system text, drawn as the app draws (temperature 1, top-p 0.95,
top-k 20, seed 1), 2,500 tokens at most: 297,910 tokens written in 1,560 s (191 tok/s), 62 of the 159 replies cut at the
limit.
The server's lines counted 2.26 tokens a pass in thinking (144,067 tokens in 63,641 passes) and 2.82 in answers
(153,746 in 54,579).

```
KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
  $E serve $MQ4E $C4/warm-wiki-1200.bin --port 8099 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
python -I lab/headtrain.py prompts PROMPTS.json
python -I lab/headtrain.py corpus PROMPTS.json CORPUS.jsonl 1                     # 27 min
python -I lab/headtrain.py seqs CORPUS.jsonl $MQ4E RUN --seed 1                  # 159 sequences, the first 2,048 tokens of each: 271,865, 247,209 written
$E dump $MQ4E $C4/warm-wiki-1200.bin RUN.bin RUN.dump --head $HEAD4Q --ram-gb 16 --batch 256   # 556 s, 8.9 GB
python -I lab/headtrain.py teacher RUN $MQ4E                                     # 511 s
python -I lab/headtrain.py train RUN $MQ4E $HEAD4Q T.pt --steps 400 --lr 5e-5    # 944 s on the CPU's 8 cores
python -I lab/headtrain.py write $HEAD4Q T.pt HEAD.gguf
```

The teacher's most likely token was the text's next at 85.6% of the written positions (the text was drawn), which
checks that the residuals and the tokens line up. 400 steps of 256 positions of one sequence each, chains of two
steps, AdamW at 5e-5 down a cosine to a tenth; the 12 last prompts held out (10,293 of their written positions, every
second one, judged). "The draw kept" is the sampler's probability of the head's most likely token (temperature 1, top-k
20, then top-p 0.95, as `sampling.rs` weighs them); "both" that of the first and the second step together.

| held out | KL, step 1 | the draw kept | the most likely kept | confidence | KL, step 2 | the draw kept | both |
|---|---|---|---|---|---|---|---|
| the head as it is | 0.4254 | 77.14% | 81.57% | 0.833 | 0.8935 | 71.23% | 58.36% |
| after 100 steps | 0.3478 | 77.63% | 82.42% | 0.796 | 0.6783 | 71.54% | 58.86% |
| after 400 steps | 0.3342 | 77.99% | 82.74% | 0.802 | 0.6519 | 72.01% | 59.44% |

The file written and read back judges the same (77.99%, 59.44%). The KL fell by a fifth at the first step and by a
quarter at the second; the drafts kept rose by under a point. Most of the change is the head's confidence, which came
nearer the model's: the head as it is was over-sure.

**In the engine, at the app's floor of 0.5.** The same file and settings, each written token drawn, the head as it is
against the trained one, one run each and in turn in one job:

```
KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
  $E run $MQ4E $C4/warm-wiki-1200.bin PROMPT.bin --tokens N --ram-gb 16 --head HEAD --draft 8 --temperature 1 --top-p 0.95 --top-k 20 --seed S
```

| prompt | the head as it is: tok/s, tokens a pass, drafts made, kept | trained |
|---|---|---|
| held-out request 147 (1,500 tokens, seed 7) | 162.01, 2.21, 1,250, 820 | 160.60, 2.11, 1,060, 788 (another text) |
| held-out request 155 | 158.32, 2.22, 1,267, 824 | 159.34, 2.15, 1,095, 803 |
| held-out request 158 | 154.49, 2.20, 1,396, 819 | 156.40, 2.12, 1,160, 793 |
| `$C/qwen-keep/chat.bin` (10,000 tokens; 600 written, seed 1) | 142.15, 1.90, 573, 284 | 140.97, 1.89, 509, 283 |
| `prose.bin` (5,000) | 149.61, 1.80, 452, 266 | 150.56, 1.75, 400, 257 |
| `python.bin` (5,000) | 173.53, 2.23, 507, 331 | 172.22, 2.11, 424, 316 |

Five of the six pairs wrote the same text (the md5 of the written tokens' list); request 147's did not, a near tie
falling the other way (which experts VRAM holds differs from run to run). On the five: +0.6, +1.2, -0.8, +0.6 and
-0.8%. At this floor the trained head made 10 to 17% fewer drafts, its confidence under 0.5 more often, and kept 0.4
to 5% fewer: no faster.

**At lower floors, like for like.** Request 155, the head as it is writing 1,500 tokens with seed 7 and keeping them
(`--save`), then each head writing that text again (`--follow`, which keeps every token's logits, so every run is
slower than above) at the floor given to `KEYHOLE_SURE` and `KEYHOLE_SURE_DRAWN`, in turn in one job:

| floor | the head as it is: tok/s, passes, drafts made, kept | trained |
|---|---|---|
| 0.5 | 150.58, 676, 1,267, 824 | 152.63, 697, 1,095, 803 |
| 0.4 | 149.89, 655, 1,426, 845 | **154.30**, 659, 1,254, 841 |
| 0.3 | 149.14, 635, 1,592, 865 | 154.01, 632, 1,414, 868 |

The head as it is is fastest at 0.5, as the floor's record of 2026-12-09 found; the trained head at 0.4 and 0.3, 2.5
and 2.3% above that: it keeps as many drafts as the head as it is at the same floor with 11 to 12% fewer made, so its passes
check fewer positions. One prompt, one run each: the same sweep on request 158 was stopped before its first run ended,
the machine short of memory (a `--follow` run of 1,500 tokens holds two copies of 1.5 GB of logits beside the
engine's 16 GB).

**Each head at its own floor**, the other prompts: the head as it is at 0.5, the trained one at 0.4, the first
table's command (no kept text), in turn in two jobs:

| prompt | the head as it is at 0.5: tok/s, passes, drafts made, kept | trained, at 0.4 |
|---|---|---|
| held-out request 147 | 161.84, 680, 1,250, 820 | 161.71, 684, 1,223, 816 (another text) |
| held-out request 158 | 154.82, 681, 1,396, 819 | 155.75, 684, 1,324, 816 |
| chat | 142.11, 316, 573, 284 | 142.16, 312, 591, 288 |
| prose | 152.44, 334, 452, 266 | 153.64, 327, 467, 273 |
| python | 175.18, 269, 507, 331 | 174.59, 273, 482, 327 |

With request 155 above, the five like-for-like prompts: +2.5, +0.6, 0.0, +0.8 and -0.3%, +0.7% on average, inside
what one run each settles. Request 147 was written as one text by the head as it is (twice, at 0.5) and as another by
the trained head (at 0.5 and at 0.4): the passes differ, and with them the experts their picks move into VRAM, which
may decide a near tie; not looked into. The trained head is not faster; it stays out of the app.

**Not checked:** the trained head at 0.4 on more prompts and in a served session; its experts trained too; more data
(a second seed of the same requests); the 8-bit file with the 8-bit head; contexts past 2,048 positions in training
(the long prompts above were drafted at 5,000 and 10,000). A head distilled from the model in use may gain more where
the head is not that model's own (a LoRA adapter, the uncensored copy): not tried.

## The head's drafts kept by rejection sampling, built: some 2.5% on the same passes, inside the spread of direct runs (2026-12-10)

`KEYHOLE_REJECT=1` (off in the engine unless set; `chat.sh` and the app set it for Qwen4-35B-A3B's exact words with the
head since 2026-12-11) builds what the record of 2026-12-09 above measured. Where the caller's draws are
known (`Qwen4::draws`: the reply is drawn, no token forced), each draft step that drafts draws its draft x from q, the
head's ten most likely tokens as the draw weighs them (`Draws::probabilities`: temperature, then top-p over the ten),
with a number of the position's own (`Draws::own_numbers`: three numbers a position, apart from the one the draw
takes). Whether a step drafts is the floor's rule as before, on the head's probabilities alone. Where x is the head's
most likely token, the pass drafts on as before; where it is another, x is the pass's last draft, since the chain of
draft steps on the GPU goes on from the most likely token (draft.rs `reject_draft`). Once the run gives the model's
distribution p at a drafted position (`Draws::candidates`, or the pairs `KEYHOLE_FEW` sends, which hold every token the
draw weighs), x is kept where the second number is below p(x) / q(x); else the token written is drawn with the third
from max(p - q, 0) made a distribution, and the pass ends there (sampling.rs `rejected`, draft.rs `decided`). `write`'s
caller is told that token and writes it in place of its own draw, whose number it takes all the same, so that the
positions after keep their numbers; drafts copied from the context are checked by the draw as before, and the guess of
the next pass's first step (`guess_drawn`) follows the rule. The token written at each position is distributed as the
draw's, so the reply is distributed as without the head; the text a seed gives is another, which is why it is a switch.

**Checks.**
- `sampling::tests::rejection_writes_p`: the token written, integrated over the three numbers piece by piece where the
  rule's own functions (`drawn`, `rejected`) are constant, against p, for seven made-up pairs (q with tokens p lacks, p
  with tokens q lacks, the two the same, q all on one token of p's or on one p lacks, p all on one token): within 1e-6
  of p, and the draft kept with Σ min(p, q) within 1e-6. `candidates_are_what_the_draw_weighs`: the distribution of the
  tokens `Draws::candidates` gives is the draw's over the whole vocabulary. `cargo test --release`: 185 passed, 0 failed.
- The switch off: `verify $MUX $C4/warm-wiki-300.bin $CQ/iq4xs/model-check-prose.bin --vram-gb 9 --still --batch 46`
  hashes to `ccedd55e2892fec9` (5,281 experts in VRAM); `back $MUX $C4/warm-wiki-300.bin
  engine/fixtures/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --head $HEAD4Q`, 9 of 9 rows,
  `2e3cf5d115934423` and `d7afd732ecd24384`. The code reply below with seed 1 writes the text the engine wrote before
  the change (the md5 of its `written:` line the same, 357 passes), and seed 2 of the thinking reply wrote 1,481 tokens
  as in the record above (the text itself not compared).
- The switch on, a check in the run (not kept in the code): at every written position, the model's probability of the
  token written against Σ p², its expectation where the token is drawn from p. Where the rule decided the token, on
  three runs of the code reply (628, 476 and 563 positions): -0.0078, +0.0075 and -0.0039 (each with a standard error
  of about 0.005); where the draw did, +0.0006, +0.0003, +0.0097. No lean towards likely tokens.
- The first draft of a pass kept, against what the rule keeps on average at those steps (`KEYHOLE_TIMES`): 88.1% for
  88.0%, 88.6 for 88.7, 89.3 for 89.5, 89.5 for 90.2, 84.7 for 85.1 on five runs of the code reply; the engine's rule
  would have kept 86.9, 87.7, 87.2, 88.3 and 80.8% there.

**Direct runs.** The code reply on UD-IQ4_XS with the app's settings, each run in turn, the order mirrored from one
seed to the next (off and on for seed 1, on and off for 2, and so on), three to five runs a job (the two runs of
seeds 4 and 6 in two jobs):

```
env KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
  KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share [KEYHOLE_REJECT=1] \
  $E run $MUX $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 1000 --ctx 32768 --ram-gb 16 \
  --head $HEAD4Q --draft 8 --temperature 1 --top-p 0.95 --top-k 20 --seed N
```

| seed | off: tok/s, tokens a pass | on: tok/s, tokens a pass | on: drafts drawn by the rule, kept; of them another than the head's most likely, kept |
|---|---|---|---|
| 1 | 206.24, 2.80 | 216.91, 3.01 | 676, 546; 44, 22 |
| 2 | 203.90, 2.77 | 233.06, 3.36 | 509, 415; 29, 11 |
| 3 | 189.84, 2.53 | 214.99, 2.99 | 615, 471; 47, 23 |
| 4 | 195.24, 2.72 | 203.98, 2.84 | 579, 429; 36, 8 |
| 5 | 253.74, 3.73 | 212.75, 3.02 | 597, 492; 43, 17 |
| 6 | 188.88, 2.56 | 195.09, 2.44 | 620, 485; 58, 33 |
| 7 | 168.15, 2.14 | 217.58, 2.96 | 566, 440; 35, 15 |
| 8 | 200.84, 2.66 | 201.92, 2.56 | 638, 496; 53, 27 |
| mean | 200.9 (sd 24.5), 2.74 | 212.0 (sd 11.7), 2.90 | 4,800, 3,774; 345, 156 |

The thinking reply of the floor's record above (`lab/session.py long` with `KEYHOLE_ASK`, effort medium, 1,500 tokens
at most, served from the 4-bit-experts file as the app starts it, `KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5
KEYHOLE_TIMES=1 KEYHOLE_SEED=N [KEYHOLE_REJECT=1]` and the app's switches), two or three runs a job, mirrored (the
two runs of seeds 5 and 8 in two jobs):

| seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| off, tok/s | 167.0 | 164.2 | 172.6 | 163.1 | 166.6 | 160.6 | 164.2 | 160.0 | 176.9 | 166.1 (sd 5.5) |
| on, tok/s | 163.8 | 171.0 | 166.8 | 170.0 | 169.3 | 163.7 | 168.6 | 173.2 | 173.9 | 168.9 (sd 3.7) |

(seeds 2 and 3 off wrote 1,481 and 1,491 tokens, the others 1,500.) +5.6% on the code reply with a standard error of
4.8%, +1.7% on the thinking reply with one of 1.3%: each text is another, and the texts' own spread (168 to 254 tok/s
on the code reply) is larger than what the rule can change. Neither settles it.

**On the same passes.** With `KEYHOLE_TIMES` and the switch off, the report now gives, over the passes whose drafts
were all the head's, the drafts a pass keeps on average and the positions it checks by the engine's rule and by
rejection sampling of the same drafts (`Times::couple_report`, from the model's distribution at each drafted position,
which the run gives along the head's most likely tokens either way): what the rule would do on the same text.

| text (runs) | drafts kept a pass: the engine's rule, rejection | positions checked: the engine's rule, rejection |
|---|---|---|
| thinking reply, seeds 1 to 9 (5,313 passes of 5,399 that drafted) | 1.216, 1.242 (+0.001 to +0.036 by seed) | 3.072, 2.946 (-0.107 to -0.148) |
| code reply, seeds 1, 2, 6, 7, 8 (1,557 of 1,669) | 1.750, 1.784 (+0.018 to +0.062) | 3.431, 3.324 (-0.085 to -0.124) |

A position costs a pass about 2.1 ms in the thinking reply and 1.7 in the code reply (passes of 1 to 4 positions:
10.0, 11.9, 14.5, 16.2 and 9.6, 11.3, 13.2, 14.6 ms), so a pass that drafted writes 1.2% more tokens in 1.8% less
time in the thinking reply, 1.2% more in 1.3% less in the code reply: some 3.1% and 2.6% of such a pass's speed, an
estimate; of the reply's, with the passes that drafted nothing as they were (14% and 9% of the time), 2.6 and 2.4%.
Most of it is the shorter run: where the draw takes another token than the head's most likely, the drafts that would
have followed it, kept seldom where the head is unsure, are not checked. Only 7.2% of the drafts were another token
(345 of 4,800 on the code reply), and 45% of those were kept.

In the engine the switch stays off unless set (`chat.sh` and the app set it for this model's exact words, as said above): the gain is a few percent by the estimate and within the spread of the direct runs, and a seed's
text changes with it.

**A served session with calls.** `lab/session.py session` (eight requests as Claude Code sends them, with its three
tools and seven fixed results; effort low, 384 tokens a reply at most), with `KEYHOLE_SAMPLE=1`, so that each request
is drawn with the file's settings (temperature 1, top-p 0.95, top-k 20) and a seed from the clock, served from UD-IQ4_XS
with the app's switches as in the commands above, five sessions with the switch and five without, two or four to a
rig job in mirrored order, each reply's stream checked as it came: every event parses, every block that starts
stops, every call's arguments are valid JSON, and the stop reason is the one the blocks call for (`tool_use` after a
call, `end_turn` or `max_tokens` without one, `max_tokens` for a call the limit cut).

| | sessions | replies | faults | written tok/s a session | mean |
|---|---|---|---|---|---|
| off | 5 | 40: 38 `tool_use`, 2 `max_tokens` | 0 | 245.4, 232.2, 228.8, 211.4, 196.4 | 222.8 |
| on | 5 | 40: 38 `tool_use`, 1 `end_turn`, 1 `max_tokens` | 0 | 246.3, 192.0, 260.4, 241.6, 219.7 | 232.0 |

By request, 152 to 308 tok/s with the switch off and 166 to 313 with it on. +4% on the means, inside a spread of 49
and 68 tok/s: the first reply, a call of 62 tokens in seven of the ten sessions, was another text in two sessions
without the switch and one with it, and a session that begins otherwise reads the fixed results against other calls
and writes more thinking, which drafts worse (192.0 and 196.4 tok/s). The thinking's cap closed a reply in four
sessions (two with the switch), its tokens forced by the server.

What the server does with the rule, from `server/generate.rs`:
- A token the server forces (the thinking's cap, the end of a call the limit would cut): at a pass's start, no draws
  are given (`Qwen4::draws` is None), so the rule drafts the most likely token and decides nothing. In the middle of a
  pass, the forced token is written in place of the decided one, and the pass keeps its drafts only while they are the
  tokens written, as before. A forced token takes no number of the sampler, so past one in the same pass the rule's own
  numbers, counted by the pass's positions, would be those the next pass's first positions take again: the server now
  writes no decided token past a forced one in a pass, and checks those drafts by its draw (a fix after the sessions
  above with the switch on, the last two of which ran with it).
- The end token or a stop at a drafted position: the decided token is written and said as a drawn one is; where it ends
  the reply, the pass stops there, as before.
- A call being written (`sampled`): the rule applies as in thinking and answers; only the floors differ.
- Temperature 0: the sampler gives no draws, and the rule is off.
- A request's own top_p or top_k: the draws carry them, so q (the head's ten) and p are weighed with the request's
  settings. A top-k of none or above 64 has every row sent whole, and p is taken from the whole row: correct, slower.

**The 8-bit file** (2026-12-11), as its exact word starts it (`KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1
KEYHOLE_WARM=64`, `--ram-gb 24`, the 8-bit head, three drafts a pass), the code reply drawn with seed 1, 400 tokens, one
run each in one job: 98.89 tok/s without the switch and 104.65 with it (218 drafts drawn by the rule, 208 kept, 2 of them
another token than the head's most likely, both kept); two texts, so the pair says that it runs there, not what it gains.
Since that day `chat.sh` and the app set the switch for the model's exact words; the never-waiting word stays without it.

**Not checked:** Flash-Next, where a position not checked also spares its experts' reads from the drive; other
temperatures and top-k 0 in a run; never waiting; a long served session. The server's lines do not count the rule's
drafts (only `run`'s summary does). The estimate takes the passes to begin where the engine's rule began them; under
the rule, a pass begins after a token drawn from what the model has above the head, where the head may be less sure.

## A written run's experts each read once: down follows its pairs, gate and up gain from six positions (2026-12-11, not built)

A checking run of 2 to 8 positions computes each (position, pick) of its VRAM experts apart, and consecutive positions
share experts. On the warm-up's routing of consecutive tokens at layers 16 to 23, a run of 4 has 32 pairs a layer on
17.3 experts and a run of 8 has 64 on 26.1. Computing only each expert's first pair (wrong numbers: what the run
would cost if each expert it picked were read once by today's kernels) takes a run of 4's VRAM experts from 88.1 us a
layer to 75.3 and a run of 8's from 171.2 to 112.8, some 0.5 ms of a pass of 4 and 2.3 of a pass of 8
([qwen-read.md](qwen-read.md#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10), "What a written run would
need", put it at 1.3 and 3.4 ms from the check files' sharing). Several kernels that read each expert once were written
and priced against today's (gate and up with the positions together, down as built) before any went into the engine.
Every one gives today's bits: kqruns compares every word of every window's sums with today's kernels at every length.

    K=engine/target/release/kbench.exe
    MUX=models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
    $K kqruns $MUX $C4/warm-wiki-1200.bin 16 9
    KBENCH_COUNTS=2,3,4,5,6,8 KBENCH_CASES="positions together,shared up,columns,each expert once,together again" $K kqruns $MUX $C4/warm-wiki-1200.bin 16 9

UD-IQ4_XS's experts (gate and up IQ4_XS, down Q4_K), 64 windows of consecutive tokens a length, each window's experts
read cold; us a layer on the GPU's clock, the median of 9 rounds. "At random": the positions after the first pick at
random, so they share almost nothing.

| run | pairs (experts) | together: gate and up, down | each expert once: gate and up, down | at random (experts): gate and up, down |
|---|---|---|---|---|
| 2 | 16 (11.8) | 34.4, 19.4 | 35.7, 15.7 | (15.7) 44.2, 21.2 |
| 3 | 24 (14.8) | 41.7, 28.5 | 43.7, 20.3 | (23.3) 59.9, 31.0 |
| 4 | 32 (17.3) | 50.7, 37.3 | 49.9, 24.8 | (30.4) 75.1, 39.3 |
| 5 | 40 (19.4) | 59.8, 46.6 | 54.5, 29.3 | (37.8) 90.2, 47.9 |
| 6 | 48 (21.9) | 73.9, 55.6 | 61.3, 33.6 | (44.5) 104.9, 56.4 |
| 8 | 64 (26.1) | 97.9, 73.5 | 72.4, 41.4 | (57.5) 134.5, 73.1 |

**Down follows its pairs, not its experts' bytes.** 32 pairs on 17.3 experts took 37.3 us, and 32 pairs on 30.4 experts
39.3, 7.7 MB more read for 2 us; at 8 positions 73.5 on 26.1 experts and 73.1 on 57.5. The bound's 24.8 is the cost of
17.3 pairs, not of 17.3 experts read for 32 pairs: a down that reads each expert once still has every pair's inputs,
products and sums to make. **Gate and up with the positions together are at the bound up to 4 positions** (50.7 for
49.9), as the twenty-second pass found ([qwen-kernels.md](qwen-kernels.md)): the card serves a second position's
reads of an expert from its cache. From 5 positions they are above it (97.9 for 72.4 at 8).

**The forms tried**, each against today's in the same job (us a layer):

| form | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|
| gate and up shared (`experts_in_shared`), each position's sums in an array in a loop | 47.8 | 59.8 | 71.3 | 98.3 | 100.1 | 135.7 |
| the same, each position's sums in variables of their own, a unit decoded once, a pair's 8 inputs asked for together | 35.6 | 43.0 | 50.0 | 66.2 | 66.0 | 82.4 |
| gate and up by the run's experts as columns, dispatched indirect (`experts_in_columns`) | 43.9 | 53.5 | 62.6 | 69.9 | 78.6 | 94.9 |
| gate and up together, in the same job | 34.4 | 41.7 | 50.8 | 60.1 | 74.1 | 98.4 |
| down a pair a workgroup, 16 threads a row, its rows written apart and summed by a kernel after it (`experts_out_shared`, `run_weighted`) | 27.4 | | 52.6 | 65.5 | 75.9 | 97.5 |
| down a thread a row on the run's experts as columns (`kquant_rows::run_rows`, `run_weighted_taken`) | 53.1 | | 92.0 | 108.1 | 125.7 | 155.0 |
| down as built, in the same job | 18.8 | | 37.7 | 46.9 | 57.3 | 74.9 |

Which pairs share an expert is found on the GPU from the picks, in a kernel of one workgroup after them (`run_shares`,
or `run_columns` for the columns): gate and up together took 34.3, 50.8 and 95.3 us at 2, 4 and 8 positions with it
before them, 34.3, 50.8 and 98.3 without, so it costs nothing that shows. Down a pair a workgroup with two rows a thread
took 47.7, 91.1 and 181.1 at 2, 4 and 8. Gate and up shared with each position's sums in an array indexed in a loop (which the driver
writes out at 4 sums and not at 8, `kquant_kernels::unrolled`; its registers were not looked at); written out, with each
pair's input asked for inside its own branch and used at once, it took 42.5, 66.7 and 131.2 at 2, 4 and 8, and with a
pair's 8 inputs asked for together the row above (89 registers, none put aside, `kbench isascan`). The do-nothing workgroups of the pairs whose expert an earlier
position picked leave before IQ4_XS's levels are put in workgroup memory.

**The form a build would take**, gate and up shared and down as built, both together on the GPU's clock (us a layer,
one job; "together again" is the first column's case run again at the end of each length's cases):

| run | together | gate and up shared | together again |
|---|---|---|---|
| 2 | 55.3 | 56.6 | 54.9 |
| 3 | 71.1 | 71.8 | 69.7 |
| 4 | 88.7 | 87.5 | 86.7 |
| 5 | 107.1 | 111.0 | 104.7 |
| 6 | 130.0 | 121.3 | 127.1 |
| 8 | 171.3 | 154.1 | 169.0 |

A form's place among the cases moves it by 2 to 3 us (down as built 74.1 first and 71.6 last at 8 positions). From 6
positions on, gate and up shared take 6 to 17 us a layer off; at 2 to 5 they tie or lose. On the README's writing
benchmark (release 0.1.8's engine, `KEYHOLE_TIMES=1`) passes that checked 6, 7 and 8 positions were 69, 37 and 137 of
711: at some 0.3, 0.45 and 0.65 ms a pass, about 0.1 s of the reply's 11.9 s, under 1%, before the layers where the
CPU's experts outlast the GPU's give part of it back as waiting. A run of 4 cannot get 0.3 ms by reading its experts
once: gate and up's bound is some 1 us a layer under today's, and down does not follow its experts' bytes. Not built.

**Not checked:** any form in the engine (no end-to-end run); runs of 7 in kbench; the 4-bit-experts and 8-bit files'
kernels (IQ4_NL and Q8_0, whose step is another walk) and Flash-Next; deep in a context; why down's time follows its
pairs (its inputs' reads, its decoding and its halving a pair were not timed apart); a down that reads each pair's
input once for more than two rows of a thread without holding them all.

## A pass past 8 positions: a capped pass would keep under 2 further drafts (2026-12-11, not built)

A pass checks at most 8 positions: the head's 7 drafts and the token it drafts from (`SHORT`). On the README's writing
benchmark (UD-IQ4_XS as the app starts it, the code prompt, 3,000 tokens of the most likely token, release 0.1.8's
engine with `KEYHOLE_TIMES=1`), 137 of 711 passes made all 7 drafts and 94 of them kept all 7. Passes of 1 to 8
positions took 10.1 to 22.3 ms, some 1.75 ms a further position, so two passes of 8 (44.6 ms) would be one of 16 at
some 37: up to 8 ms for each capped pass that went on to keep 8 more drafts. That bound is reached only if those passes
go on far, and a chain's later steps run on the head's own residual.

**Measured.** With a counter built for this count and not kept in the engine (`KEYHOLE_PAST_CAP=N`, in draft.rs), where a pass's drafts stop only at the cap (its last draft
the head's, with the confidence still at the floor; or the copy from the context going on to the cap), the head's chain
goes on for up to N more drafts under the same rule (the product of the drafts' probabilities at 0.9 or above from the
fourth draft on), each step on the head's own residual as in a longer run, or the copy goes on by its own rule. Nothing
checks them; `run` scores them against the text it wrote. N = 8, a run of up to 16 positions:

    KEYHOLE_PAST_CAP=8 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 \
        $E run $MUX $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD --draft 8

| run: experts in VRAM, text | passes stopped only by the cap (by the copy) | of them, kept every draft | further drafts a pass made | further drafts a pass kept |
|---|---|---|---|---|
| 6,355, `ddb992be7a3c` | 137 (32) | 92 | 2.54 | 1.83 |
| 6,354, `0498570cb82c` | 137 (29) | 94 | 2.35 | 1.67 |

In the first run, the 92 passes by the further drafts they made, 0 to 8: 22, 20, 12, 11, 7, 6, 5, 3 and 6; by those that
were the text: 28, 21, 17, 11, 5, 6, 1, 0 and 3. Of the passes that kept every draft, 22 would have made no eighth (its
step's probability took the confidence under the floor), and 3 would have kept all eight more. Counted on the passes
where no copy was found (the count's first form, `ddb992be7a3c`): 51 passes, 2.88 made, 2.20 kept. The two texts are
the two loads' (6,354 and 6,355 experts in VRAM part at a near tie); with the count off and on in turn in one job, at
6,355 experts both, the same 713 passes and the same text.

**What it would give.** A further draft kept saves what a token costs where it would otherwise be written, some 2.8
ms in passes of 8 and 4.0 on the reply's average, less the 1.75 ms of its position; a further draft made and not kept
costs its position. At 1.83 kept and 0.71 not: 0.7 to 2.9 ms a capped pass, 0.06 to 0.26 s of the reply's 11.9 s, 0.5
to 2.2%, the upper end valuing each token saved at the reply's average, where the text after a capped pass that kept
every draft is mostly written in long passes; and before what runs past 8 positions would take (larger buffers, fewer
experts in VRAM, kernels made for up to 16 positions, a slope past the eighth position not measured). Not built; the cost of a run of 12 and 16 on the short run's kernels was not priced.

**Not checked:** drawn text (no draft past the third there); other prompts and a served session (in a real session's
log, passes of 8 wrote 6.97 tokens each and 28% of all tokens, on UD-Q6_K_XL deep in a context); Flash-Next; a floor
of its own for drafts past the seventh.

## Where a written pass's time goes on release 0.1.8 (2026-12-11)

The 0.1.8 release's engine, UD-IQ4_XS as the app starts it, the code prompt's reply of 3,000 tokens at the most likely
token, with `KEYHOLE_TIMES=1`, one run; and the same reply without the drafting head.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 \
  $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
  $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16
```

With the head: 251.20 tok/s, 6,381 experts in VRAM serving 96.5% of the picks (RAM 3.4%, the drive 0.1%), 711 passes
of 16.8 ms and 4.22 tokens a pass, 2,796 drafts made and 2,289 kept. Without it: 111.82 tok/s, 6,880 experts in VRAM
(the head's file takes the room of some 500). The passes by the positions they checked, and on the GPU's clock the
layers up to their picks, the shared and VRAM experts, the wait for the CPU's sums and the output, in ms:

| positions | passes | tokens a pass | ms a pass | up to the picks | experts | idle for the CPU | output | drafting |
|---|---|---|---|---|---|---|---|---|
| 1 | 33 | 1.00 | 10.1 | 5.33 | 2.11 | 0.61 | 0.85 | 0.46 |
| 2 | 31 | 1.68 | 11.7 | 5.82 | 2.77 | 0.62 | 0.86 | 0.74 |
| 3 | 44 | 2.64 | 13.7 | 6.60 | 3.37 | 0.77 | 0.91 | 1.19 |
| 4 | 289 | 3.26 | 14.9 | 7.19 | 4.08 | 0.47 | 0.92 | 1.42 |
| 5 | 71 | 4.56 | 16.9 | 7.84 | 4.92 | 0.48 | 0.91 | 2.04 |
| 6 | 69 | 5.19 | 18.8 | 8.51 | 5.80 | 0.41 | 0.96 | 2.26 |
| 7 | 37 | 5.70 | 20.7 | 9.30 | 6.65 | 0.33 | 0.99 | 2.62 |
| 8 | 137 | 7.03 | 22.3 | 9.79 | 7.65 | 0.29 | 1.02 | 2.75 |

A pass costs some 8.3 ms and 1.75 ms a position. The layers up to their picks are half of a pass of four and the VRAM
experts a quarter (22 us a layer and 2.7 us an expert). 137 passes made all 7 drafts a run of 8 holds, and 94 of them
kept every one. A prompt read right after a load waits for the drive, since RAM's experts are still being read then:
the code prompt's 1,354 tokens went at 998.97 tok/s here, and a read is timed on text the warm-up covers or after the
load's first seconds.

**Not checked:** drawn text, the other files, a served session, a second run (one run's spread is about 1%).

## The DFlash 2 draft model of 2026-12-09 against the drafting head: fewer tokens a pass at every depth (2026-12-11, not built)

unsloth's repository of the model gained a second drafter on 2026-12-09: `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf`
(240,357,440 bytes, SHA-256 `6105d544...b4ca`, revision `3260a77d6f04`) and a Q8_0 copy, GGUF conversions of
`RadixArk/Qwen4-35B-A3B-Dflash2` (Apache 2.0). The file's header says what it is: a model of its own of 5 layers of
width 2,048 (16 query heads and 2 key-value heads of 128, a feed-forward of 6,144, a window of 2,048 positions), 395
million weights in Q4_K and Q6_K, which reads the main model's states at five layers (`dflash.target_layers` 20, 24,
28, 32, 36; `fc` [10240, 2048]) at every position and drafts a block of 8 positions in one pass, 7 drafts, with a
selector of rank 256 over each position's 16 best tokens. It has no embedding and no output matrix: it uses the main
model's. ([docs/qwen4-mtp.md](../docs/qwen4-mtp.md#5-the-dflash-draft-and-how-it-differs) describes Flash-Next's.) Its
card reports 4.66 tokens a verification pass greedy and 4.35 at temperature 1 over six sets of tasks (the BF16
weights, an NVFP4 file of the model in SGLang, thinking on).

Measured in llama.cpp b12977, which runs both drafters, on UD-IQ4_XS, greedy, 7 drafts a pass for both, the requests
of `lab/qwen4_mtp_llama.py` (200 tokens with thinking off, 300 with it on; the tool request ends after 45), one run
each:

```
S=$L/llama-server.exe; D=$MAIN/models/Qwen4-35B-A3B-GGUF
python -I lab/qwen4_mtp_llama.py $S OUT prose,code 200 -m $MUX -ngl 99 -ncmoe 18 -c 4096 -md $D/dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-type draft-dflash --spec-draft-n-max 7 -ngld 99
python -I lab/qwen4_mtp_llama.py $S OUT prose,code 200 -m $MUX -ngl 99 -ncmoe 18 -c 4096 -md $D/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 7 -ngld 99
THINK=1 python -I lab/qwen4_mtp_llama.py $S OUT code,tool 300 ...          # each drafter again, the model thinking
```

| Request | DFlash 2: drafts kept at depth 1 to 7 | Tokens a pass | The head: drafts kept at depth 1 to 7 | Tokens a pass |
|---|---|---|---|---|
| prose | 0.469, 0.124, 0.044, 0.009, 0, 0, 0 | 1.65 | 0.624, 0.301, 0.129, 0.032, 0.022, 0.011, 0.011 | **2.13** |
| code | 0.790, 0.565, 0.403, 0.226, 0.113, 0.065, 0.048 | 3.21 | 0.875, 0.729, 0.542, 0.354, 0.250, 0.229, 0.167 | **4.15** |
| code, thinking | 0.772, 0.658, 0.519, 0.342, 0.253, 0.139, 0.101 | 3.78 | 0.918, 0.787, 0.639, 0.525, 0.475, 0.344, 0.213 | **4.90** |
| a tool call, thinking | 0.579, 0.474, 0.211, 0.053, 0, 0, 0 | 2.32 | 0.900, 0.600, 0.600, 0.400, 0.300, 0.300, 0.300 | **4.40** |

("Kept at depth" and "tokens a pass" are llama.cpp's `acc per pos` and `mean len`. Drafted and kept: DFlash 2 791 and
73, 419 and 137, 545 and 220, 133 and 25; the head 639 and 105, 325 and 151, 419 and 238, 70 and 34.)

- **The head's drafts are kept more often at every depth of every request**: its first draft at 0.62 to 0.92 for 0.47
  to 0.79, and a pass writes 1.3 to 1.9 times the tokens.
- llama.cpp itself wrote faster with DFlash 2 on all four (code 43.09 tok/s for 23.67, prose 16.72 for
  10.35, code with thinking 34.72 for 29.24, the tool call 34.46 for 28.15), because there the head's seven drafts are
  seven passes of the head and DFlash 2's are one pass. In the engine the head's three draft steps are 1.42 ms of a pass of four positions, 14.9 ms
  ([the pass's time](#where-a-written-passs-time-goes-on-release-018-2026-12-11)): a drafter that cost nothing
  would give a tenth at most, and this one would take 23 to 47% of the tokens a pass writes.
- A port would be a model of its own in the engine: its file, five layers with a two-tap convolution, the main
  model's states copied at five layers for every position of every prompt and reply, a selector on the CPU.

Not built. **Not checked:** the drafter's Q8_0 file; drawn text; replies longer than 300 tokens; SGLang's block
verification, under which its card's figures were made; whether b12977, which is older than the file, runs it as its
makers' code does (its first draft kept at 0.47 to 0.79 says the states it reads are the right ones).

## The experts' VRAM buffers mapped again, on UD-IQ4_XS: the slowdown is gone, and they gain nothing (2026-12-11)

[VRAM the CPU writes](#vram-the-cpu-writes) found the GPU's experts twice as slow in mapped buffers past about 2,900
experts of the 8-bit file (9.7 GB), and the app and `chat.sh` start this model with `KEYHOLE_BAR=0` since. Again on
release 0.1.9's engine, UD-IQ4_XS as the app starts it (`ENV` of [docs/benchmarks.md](../docs/benchmarks.md) with
`KEYHOLE_BAR` 0 or 1, and `KEYHOLE_TIMES=1`), the code reply of 3,000 tokens, in the order 0, 1, 1, 0, one sitting:

```
$E run $MUX $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

| | mapped (`KEYHOLE_BAR=1`) | not mapped (`KEYHOLE_BAR=0`) |
|---|---|---|
| experts in VRAM at the load | 6,234 and 6,233 | 6,236 and 6,236 |
| written, tok/s | 240.28 and 246.24 | 246.67 and 247.64 |
| passes | 713 and 713 | 711 and 711 |
| a pass of 4 positions, ms: in all; the layers up to their picks; the shared and VRAM experts | 15.7, 15.2; 7.25, 7.25; 4.08, 4.09 | 15.2, 15.1; 7.26, 7.27; 4.08, 4.09 |
| a move that arrives late: packed, ms; until its copies are done | 0.95, 0.94; 0.95, 0.94 | 0.87, 0.87; 1.25, 1.25 |

- **The slowdown is gone.** With 6,233 experts mapped (some 10.6 GB, past the 9.7 GB of then), the GPU's experts take
  what they take unmapped, to the hundredth of a millisecond. What changed since 2026-12-04 (the files' packing, the
  driver, the engine's layout) was not looked into.
- **Mapped, nothing is faster.** A move is packed straight into its slot and is there 0.3 ms sooner, but nothing waits
  for it: this model's moves arrive late, on a thread of their own (4 of 688 jobs were packed while a run's layers were
  under way). Packing over the link takes 0.08 ms more a move, and the mapped buffers hold 2 or 3 experts fewer.
- **The text parts at a near tie.** With 2 or 3 experts fewer in VRAM, a few more are the CPU's, whose sums round
  otherwise, and the reply parts from the other after some 2,000 tokens (713 passes for 711), as a hot set of another size
  does ([results/qwen.md](qwen.md), "A hot set of another size moves a pick"). The gates, which run with the buffers
  mapped, print their hashes.

`KEYHOLE_BAR=0` stays in the app's and `chat.sh`'s words for this model: one moving part fewer, for no speed. Outputs
in `results/cache/lead/bar/` (not shipped).

## The GPU's share of a written pass's RAM experts, priced: some 4.6% of the writing at a long context (2026-12-13, not built)

Where VRAM holds few experts, the CPU's experts are what a written pass waits for. In a real session of Claude Code
on the engine (UD-Q5_K_M as the app starts it, `--ctx 262144` with `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`, 102 requests up to
153,251 tokens, 91,159 tokens written at 149.34 tok/s, `KEYHOLE_TIMES=1`), the GPU was idle until the CPU's sums for
160 s of the 610 s of writing. The CPU's link to RAM gives it some 66 GB/s, and the GPU's copies from RAM do not pass
through that link ([qwen-kernels.md](qwen-kernels.md), "RAM that the GPU can read by itself"): so the GPU could fetch
a few of a layer's RAM experts over its own link and compute them while the CPU computes the rest. This section prices
that on the session's own numbers with copy times measured today. Nothing of it is built.

**What a written layer holds.** The session's log has, after each reply, the hand-off by run length and by the count
of the CPU's experts in a layer. Summed over the session (`python -I lab/shareprice.py LOG 610`; LOG is the session's
log, not shipped), us a layer:

| run length | layers | the CPU's experts a layer | the CPU's part | its experts | the GPU's experts | the GPU idle |
|---|---|---|---|---|---|---|
| 1 | 101,272 | 1.07 | 66.9 | 58.7 | 54.0 | 47.4 |
| 2 | 171,771 | 2.14 | 119.6 | 108.5 | 73.6 | 77.9 |
| 3 | 111,710 | 3.23 | 167.6 | 153.9 | 91.8 | 106.0 |
| 4 | 261,958 | 4.46 | 220.6 | 203.6 | 108.4 | 143.9 |
| 5 | 25,685 | 5.63 | 280.8 | 259.4 | 128.8 | 180.7 |
| 6 | 41,820 | 7.13 | 335.7 | 313.2 | 147.4 | 215.7 |
| 7 | 51,879 | 8.54 | 389.9 | 364.8 | 167.3 | 248.1 |
| 8 | 210,987 | 10.39 | 479.5 | 450.3 | 190.9 | 313.2 |
| all | 977,083 | 5.20 | 252.3 | 234.2 | 117.9 | 164.1 |

(A count of six experts or more is the CPU's experts' time over the session's 41.9 us an expert.)

**What a fetch takes.** `kbench dmashare 40` (`engine/src/bin/kbench/dmashare.rs`, one rig job): 1 GiB of RAM the
process allocated, taken by the GPU as the store's RAM is (`gpu::Importer`), and G experts of 2,301,952 bytes at random
places in it copied by the copy engine (`Dma::copy`) into VRAM; on the CPU's clock from the call to the CPU seeing the
copies' event, the median of 40; "beside": the copies given 30 us after a kernel that reads 192 MB of VRAM was
submitted. The call itself took 7.4 to 9.4 us.

| G | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| alone, us | 109.3 | 191.6 | 268.3 | 346.5 | 505.8 | 667.3 |
| beside a kernel reading VRAM, us | 146.9 | 265.2 | 373.1 | 454.1 | 614.0 | 776.4 |
| beside, GB/s | 15.7 | 17.4 | 18.5 | 20.3 | 22.5 | 23.7 |

Twelve threads reading 4 GB of locked RAM (as the CPU's experts read the store) read 65.9 GB/s alone, and 64.6, 64.3,
62.9 and 62.3 GB/s while the copy engine fetched 1, 2, 3 and 4 experts every 500 us: some 6 to 7% slower while the
copies run, not the 18% of copies at their full rate (28.8 GB/s, [qwen-kernels.md](qwen-kernels.md)).

**The price.** `lab/shareprice.py` takes each (run length, count) of the table above: before, a layer after its picks
waits for the larger of the GPU's experts and the CPU's part; with g of the CPU's n experts given to the GPU, the CPU
sees the picks and calls the copy engine (5 us), the copies take the "beside" time of g, the CPU tells the GPU (10 us),
the GPU computes them after its own VRAM experts (5 us an expert; the runs of this file's VRAM experts took 3.0 to 3.4
us an expert), while the CPU computes the other n - g, 1.07 times slower for as long as the copies run; every layer
of a run length where the share is on pays 8 us more for its dispatch and wait, and a run length where it saves
nothing keeps it off. The best g for each:

| runs of | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| us a layer saved | (off: -5.5) | 2.4 | 9.7 | 19.2 | 31.4 | 37.5 | 53.5 | 76.6 |
| s of the session | | 0.42 | 1.08 | 5.04 | 0.81 | 1.57 | 2.77 | 16.16 |

27.85 s of 610: **4.6% of the writing**, most of it in runs of 4 and 8 positions. With nothing paid for the share's
dispatch, 5.8%; with copies at the "alone" times, 7.3%; with the CPU 1.2 times slower while the copies run, 2.0%; with
copies a third slower than measured (200 us for one, 120 more each), 2.5% (the same command with `COPIES SLOW OVER`
after 610). So it pays where runs are long and the CPU's experts many: at the load of a long context, on a file whose
experts are large. The same model on single replies' own tables (`run` prints the hand-off table too; the runs of
[kv-ram.md](kv-ram.md), "The cache's size against the experts it keeps in VRAM"): 4.0% and 2.5% of the writing for a
reply of 600 tokens drawn at 106,000 positions where RAM served 17.1% of the picks, 0.7% for one of 400 tokens at
128,000 where it served 9.9%.

**What it needs, by the code as it is.**

1. **The store's RAM taken by the GPU.** `direct.rs` takes it for a long read, in pieces of a GiB up to `RAM_GB` (14 GB
   of UD-Q5_K_M's 16.3), on a thread of its own (5 to 7 s, a reply beside it some 5% slower). The share would take it
   the same way and give the GPU only experts whose slots lie in the part taken; the store already holds back its
   writes into a slot the GPU may still read (`Store::gpu_reading`).
2. **The experts laid out as the GPU's K-quant kernels read them.** The copy engine copies an expert's bytes as RAM
   holds them into a slot of VRAM, and a kernel splits them into the packing the VRAM experts have
   (`kquant_kernels.rs`: each block's body, then its tail). `direct.rs`'s `KSPLIT` does this for IQ4_XS, Q4_K and Q5_K;
   UD-Q5_K_M's down is Q6_K (its body the first 208 bytes of a block, its tail its d), which no kernel lays out yet.
3. **The written run.** On a layer's picks the CPU gives the GPU g of its experts by a rule of the run length and the
   count (the table above: none in runs of one position); writes a table of the share's picks for the GPU in the VRAM
   experts' `routed` form (the share's experts at their slots, every other pick none); calls the copy engine with an
   event; and sets the share's event once the copies' is set (an event set by the copy engine's queue is not one
   wgpu's queue may wait on). The layer's commands, and those of the runs made ahead, have after the VRAM experts a
   wait for that event, the VRAM experts' kernels bound to the share's slots and table, and the share's sum added to
   the layer's beside the CPU's. The CPU leaves those experts out of its own call.

**Exactness.** The GPU's K-quant kernels and the CPU's do not give the same bits for an expert (`results/quants.md`:
within 1e-5), so a run's sums would follow the share's rule as they follow the hot set. It would be behind a switch,
off unless set, the gates run with it off as they are, and with it on a `--still` gate of its own.

**Not checked.** The model takes each (run length, count)'s mean, not each layer's; the share's own kernels were not
timed (5 us an expert taken from the VRAM experts'), nor the CPU's 10 us to relay the copies' end; the copies were
timed from RAM the process allocated, not the store's own, beside a kernel reading VRAM rather than the VRAM experts'
kernels, and not beside the moves, whose leavers the same copy engine copies (a share's copy given behind them waits);
the CPU's time an expert was taken as the same whatever the count. Measured in November on Flash-Next's 4-bit experts
(2,764,800 bytes), a share of a layer's RAM experts copied after its picks lost (one expert a submission 160 us alone
and 250 to 360 beside a queue reading VRAM, where the CPU computed a layer's RAM experts in 130 to 185 us); here a pass
of eight positions leaves the CPU 450 us of experts a layer, which is what makes room for the copies. The session and
the runs priced here predate the cheaper call of the CPU's experts (the next section): with it the CPU's part of a
layer is shorter by some of its call's cost, the GPU waits less, and the share would save somewhat less than priced.

## A call of the CPU's experts: its wake-ups shared, a task a thread, nothing allocated (2026-12-13)

On UD-Q5_K_M as the app starts it, the code reply's fit of the CPU's experts (`KEYHOLE_TIMES`) gave 43 to 72 us a
call beside 41 to 47 us an expert (four runs in two sittings, below), and the GPU was idle 0.96 to 1.33 ms of a
token's 3.7 to 4.1 until the CPU's sums. An
expert of this file is 2.30 MB (gate and up in Q5_K, down in Q6_K or Q5_K), read at about RAM's rate; what a call
costs beside its experts is what was taken apart here.

**Where a call's time went.** `kbench calls`, a new command: the engine's own `cpu::experts_many` on 1,727 of the
file's experts in 4 GB of locked RAM, calls of N experts of one layer (1 to 4) with M inputs each (1, 2, 4, 8), the
experts at random (with `hot`, the same ones every call, whose bytes are then in the processor's cache), the caller
spinning 120 us between two calls as it does while the GPU computes a layer; us at the median of 150 calls a shape.
With timers in the pool and in the call, in a build that was not kept:

```
kbench calls $MU5 4 120
kbench calls $MU5 4 120 hot
```

- The call's lists before the pool's call (7 + 2N vectors, and two more in every task): 1.4 to 2.9 us.
- The three workers that look for a call between calls (cpu.rs `LOOKERS`) took their first task 0.1 to 0.2 us in.
- The caller then woke the eight sleeping workers one at a time, 17.2 to 22.4 us of every call before it took a task
  of its own, some 2.2 us an unpark; the last of them took its first task 20.8 to 27.1 us into the call.
- From the last task's end to the caller's return, 0.1 us.
- A call of one expert of one input took 68.9 us from RAM and 64.0 from the cache for its 2.30 MB, 34 GB/s: it is
  not bound by RAM. Its gate and up went in 16 tasks of 32 rows on 12 threads, two rounds, the second on 4 threads
  while the others held a task of down that waited for the last of them. Four experts took 173.2 us, 54 GB/s.

**What was built** (`engine/src/cpu.rs`, `engine/src/kquants.rs`). Every product is the one it was, on the same
rows, in the same order, so the bits do not move; where each task runs and how many rows it takes changed.

1. **Nothing allocated in a call.** Each expert's place in RAM, its pairs and its readiness count are kept in the
   call's buffers (`cpu::Many`, `kquants::Many`) from call to call, and a task's rows of its pairs are on the stack
   for up to 8 pairs (`cpu::on_rows`; a prompt's pieces, with more, take a Vec as before). The engine's K-quant call no
   longer makes a list of its experts with their rows copied (`kquants::experts_by`).
2. **The wake-ups shared.** The caller and the lookers that find the call each wake sleepers from their own place in
   the list, a sleeper claimed by a swap of its flag (`cpu::wake`). The caller still looks at every flag after it set
   the call, as before, so no worker is left asleep; the lookers only take wake-ups off it. With timers: the caller's
   wake-ups 4.1 to 7.4 us, the last worker in 9.4 to 15.8 us into the call, the lookers' first task 4.3 to 6.0 us in.
3. **A task a thread.** Each matrix of an expert goes in as many tasks as a call has threads (`cpu::task_rows`, 12 on
   this PC: gate and up 44 rows a task, down 172), where gate and up went in 16 tasks of 32 rows and down in 20 of
   104 rows (16 of 128 where down is Q5_K). A call of one expert is then one round of gate and up and one of down.

**`kbench calls` by part** (a build with a switch for each part, not kept, in one job in this order; the allocations
gone in all five; "as before" is gate and up in tasks of 32 rows and down in as many bytes, 104 rows of Q6_K, and a
task of down of 44 rows' bytes is 144 rows; from RAM, us at the median of 150 calls; two runs of one shape differed
by up to some 4 us):

| N x M | as before | wake-ups shared | tasks of 44 rows, down 144 | both | both, down in tasks of 172 (as built) |
|---|---|---|---|---|---|
| 1 x 1 | 64.1 | 68.5 | 70.3 | 61.9 | 59.3 |
| 1 x 2 | 71.6 | 75.5 | 73.3 | 69.6 | 60.7 |
| 1 x 4 | 102.2 | 100.2 | 109.4 | 95.8 | 84.2 |
| 1 x 8 | 192.4 | 192.4 | 188.6 | 172.7 | 157.2 |
| 2 x 1 | 98.3 | 91.7 | 95.6 | 94.1 | 96.4 |
| 2 x 2 | 95.4 | 101.9 | 99.1 | 95.0 | 97.2 |
| 3 x 1 | 127.2 | 125.0 | 126.4 | 122.5 | 122.4 |
| 3 x 4 | 183.7 | 174.4 | 185.1 | 183.6 | 167.7 |
| 4 x 1 | 166.3 | 161.4 | 165.9 | 161.8 | 163.3 |
| 4 x 4 | 238.5 | 229.0 | 241.4 | 219.3 | 221.9 |
| 4 x 8 | 488.4 | 505.4 | 489.8 | 488.0 | 485.3 |

Outside the engine neither part alone gains, and together they gain on calls of one expert only: there the call's
time is its critical path, the lookers' two rounds of gate and up, which shared wake-ups do not shorten and which a
task a thread shortens only once the other threads are there in time for it. From two experts on, a call is near
RAM's rate (four of one input 54 to 58 GB/s) in every form.

**The engine.** The code reply of record ([docs/benchmarks.md](../docs/benchmarks.md), `ENV` as given there), 3,000
tokens with `KEYHOLE_TIMES=1`, the build of `6c309e3` and this one in turn, before, after, after, before, in one rig
job; in the first sitting the build with switches (above) set as built, in the second the build as committed:

```
env $ENV KEYHOLE_TIMES=1 $E run $MU5 $C/qwen4-35b/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

| | before | this change |
|---|---|---|
| written, first sitting, tok/s | 203.89, 204.96 | 211.68, 210.07 |
| written, second sitting, tok/s | 188.45, 193.00 | 199.76, 201.85 |
| the CPU's experts' fit, us a call and us an expert (second sitting) | 72 and 46.8, 68 and 46.7 | 66 and 42.0, 51 and 42.9 |
| the same, first sitting | 46 and 41.4, 43 and 42.8 | 30 and 41.1, 35 and 41.1 |
| the GPU idle until the CPU's sums, ms a token of (second sitting) | 1.33 of 4.07, 1.23 of 3.96 | 1.07 of 3.80, 1.02 of 3.75 |
| the same, first sitting | 0.99 of 3.72, 0.96 of 3.69 | 0.83 of 3.56, 0.86 of 3.59 |

All eight runs wrote the same 3,000 tokens in 540 passes, with 4,532 experts in VRAM at the load. The GPU's own parts
did not move (the layers up to their picks 1.39 to 1.40 ms a token, the shared and VRAM experts 1.12): the gain, 3.2%
and 5.3% on each sitting's means, is the GPU's wait for the CPU, 0.13 and 0.24 ms a token shorter. The two sittings
differ by some 8% in both builds (an expert 41 to 43 us in the first, 42 to 47 in the second), which is why only runs
of one job are compared.

By the RAM experts a layer's CPU computes (`KEYHOLE_TIMES`'s hand-off table, weighted over all the runs' layers), the
CPU's experts in us a layer, the second sitting, before and after:

| RAM experts in the layer | 1 | 2 | 3 | 4 | 5 | 6 or more |
|---|---|---|---|---|---|---|
| layers of the reply | 2,769 | 2,588 | 2,416 | 2,030 | 1,816 | 7,648 |
| before | 122.1, 108.1 | 162.9, 157.6 | 235.1, 203.7 | 260.7, 256.6 | 303.2, 306.5 | 515.6, 516.8 |
| this change | 96.9, 89.8 | 148.8, 135.7 | 196.2, 177.4 | 245.5, 231.1 | 281.1, 262.7 | 461.7, 456.5 |

In the engine every size of call gains, where outside it only calls of one expert did. Why was not taken apart (in
the engine the sleepers sleep through the GPU's part of a layer, and the caller, the main thread, has its own work
between calls). The parts in the engine, with the switches' build, one run each in this order in one job, the same
reply and tokens:

| the build with switches | written, tok/s | us a call and us an expert | the GPU idle, ms a token | a layer of 1, 2, 3 RAM experts, us |
|---|---|---|---|---|
| no allocations alone | 199.85 | 67 and 41.9 | 1.07 | 104.5, 149.4, 183.5 |
| and the wake-ups shared | 205.66 | 40 and 42.7 | 0.94 | 87.5, 123.6, 167.0 |
| and a task a thread (not shared) | 204.07 | 51 and 42.2 | 0.99 | 87.6, 137.9, 180.5 |
| all three | 206.25 | 38 and 43.0 | 0.93 | 75.4, 121.1, 171.4 |

So in the engine the shared wake-ups give most of it and a task a thread a part, unlike outside it; one run each,
so the order of the middle two is within the spread.

**UD-IQ4_XS**, the same reply, before, after, after, before in one job: 237.70 and 235.26 tok/s before, 239.16 and
236.14 after, the same 3,000 tokens in 711 passes, 6,294 experts in VRAM at the load. Here VRAM serves nearly all the
picks: the CPU's experts take 0.46 to 0.55 ms a token and the GPU waits 0.24 to 0.30 ms of 3.03 to 3.08 for them, and
the gain, 0.5% on the means, is inside one run's spread. A layer whose CPU computed 2 or 3 experts took 93.8 and 107.7,
120.1 and 132.4 us after, for 100.4 and 107.1, 139.9 and 151.1 before; one of one expert 62.9 and 82.4 for 67.9 and
74.6 (7,962 such layers in the reply).

```
env $ENV KEYHOLE_TIMES=1 $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

**At a full context's load** (UD-Q5_K_M, `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1` beside `ENV`, `--ctx 262144`, 1,500 tokens,
before, after, after, before in one job; 4,069 experts in VRAM): 164.00 and 157.88 tok/s before, 165.74 and 166.89
after, 3.3% on the means, the same 1,500 tokens in 384 passes; the GPU idle until the CPU's sums 1.64 and 1.84 ms a
token before, 1.58 and 1.54 after. A layer whose CPU computed 1, 2 or 3 experts took 80.1 and 80.3, 120.5 and 123.7,
163.3 and 164.3 us after, for 90.4 and 104.1, 126.8 and 150.4, 175.7 and 202.2 before.

```
env $ENV KEYHOLE_TIMES=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 $E run $MU5 $C/qwen4-35b/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 1500 --ctx 262144 --ram-gb 16 --head $HEAD4Q --draft 8
```

**The bits.** `cargo test --release --offline` every line 0 failed (`kquants`'s test of an expert's three products
now makes three calls with the same buffers, the plan of one kept for the next, and an expert of 11 inputs, whose
rows go in a Vec). The gates, the build as committed with the day's other changes merged:

```
$E verify $MU5 $C4/warm-wiki-300.bin $CQ/q5km/model-check-prose.bin --vram-gb 9 --still [--batch 46]
$E verify $MUX $C4/warm-wiki-300.bin $CQ/iq4xs/model-check-prose.bin --vram-gb 9 --still [--batch 46]
$E verify $MQ4E $C4/warm-wiki-300.bin $C4/iq4/model-check-prose.bin --vram-gb 9 --still [--batch 46]
engine/target/release/kbench.exe rewrites
```

UD-Q5_K_M with 3,909 experts in VRAM: all 1,840 picks the same, KL −2.2e-10, `bca5f6ec7b18dfa3` a token at a time and
as a batch of 46; UD-IQ4_XS with 5,281: all 1,840, KL −1.0e-9, `ccedd55e2892fec9` both; the 4-bit-experts file
(IQ4_NL, `cpu.rs`'s own call) with 5,086: all 1,840, KL 1.3e-9, `7b1ae35bde8da98a` both; `rewrites` "the same bits".

**Not checked:** a CPU of more or fewer threads (on the Ryzen 9 5900X of [rx9070xt-host.md](rx9070xt-host.md) a call
has 20 threads, so an expert's gate and up would go in 19 tasks of 28 rows); `KEYHOLE_POOL_PIN=1`, where every
worker looks and none sleeps; `KEYHOLE_SIMD=avx2` (the same rows on the same kernels, so the same bits are expected,
not run); drawn text, a served session; Flash-Next; a prompt's read, which goes through the
same call with more inputs an expert (the code prompt was read at 822 to 872 tok/s with this change for 745 to 873
without, right after the load, where a read waits for the drive). The call of one expert of many inputs is slow for
another reason, its products: 8 inputs took 157 to 207 us of an expert's 2.30 MB, where its bytes take some 40.

## The GPU's share of a written pass's RAM experts, built: no gain on the same text (2026-12-13)

The share priced in the section before was built behind a switch, `KEYHOLE_GPU_SHARE=N` (a module of its own and hooks
in the written run's CPU part, its commands and the load), measured as below, and taken out: the engine as shipped
has none of it, and the commands below that set its switches ran on that build. At the load the GPU takes the store's RAM as its own (`direct.rs`, `take_now`: 13.9 GB
in 13 pieces in 3.0 to 3.9 s at `--vram-gb 9`, 10.7 GB in 10 pieces in 1.6 s at the app's load of a context of 262,144,
where the driver took no more). In a run of 3 positions or more (`KEYHOLE_GPU_SHARE_FROM`), once the CPU has a layer's
picks it gives the GPU up to N of its RAM experts, the most picked first, as many as end the layer soonest by
measured times (the copies', the CPU's experts', the GPU's own); the copy engine copies them from RAM into VRAM as
the file stores them, and the VRAM experts' kernels compute them, Q6_K read as stored (`kquant_kernels::as_stored`,
the same weights and so the same bits as VRAM's layout gives) and the down adding into the VRAM experts' sum
(`experts_out_adding`). UD-IQ4_XS's layers are laid out from a room by `direct.rs`'s kernel instead. The CPU leaves
the GPU's experts out of its own sum.

The parts, in order of a layer: the CPU sees the picks, chooses (`Sharing::give`: the experts RAM holds whole in the
RAM the GPU took, the most picked first, ties by id), writes the share's routed table into VRAM it writes, and gives
the copy engine the experts' bytes with an event; a thread of its own sees that event and sets the layer's event
for the GPU's queue, which cannot wait on one the copy engine sets. The layer's commands (`encode_layer`, so the runs
made ahead too) have, after the VRAM experts, a wait for that event and a pass of the share's two kernels, four rows
a workgroup. A layer where the CPU gives nothing sets the event at once and writes no table when the last one held
no pick.

**The bits.** With the switch off every gate prints its hash (below). With it on, the Q5 gate in runs of 8 with the
share in every layer it may (`KEYHOLE_GPU_SHARE=3 KEYHOLE_GPU_SHARE_FROM=1 KEYHOLE_GPU_SHARE_RULE=all`, 12.9% of all
picks computed by the share, 14.04 experts a token): all 1,840 picks the same, KL −2.2e-10, the same most likely
token at 46 of 46, `404f834f37e19379` on five runs of four builds (the layout from a room and the files' form read
as stored both gave it); a token at a time (18.3% of the picks) `7bdd0800297f59f4`, in runs of 4 (15.0%)
`1d513f6ed2cd6f3e`, each with every pick and the same KL. UD-IQ4_XS, its layers laid out from the room: all 1,840 picks, KL −1.0e-9, `49f373948dd4cba4` in runs of 8 (6.9% of the picks).
A run's bits now follow which experts went where: a run of 8 and eight steps do not give the same bits with the
switch on.

```
KEYHOLE_GPU_SHARE=3 KEYHOLE_GPU_SHARE_FROM=1 KEYHOLE_GPU_SHARE_RULE=all $E verify $MU5 $C4/warm-wiki-300.bin $CQ/q5km/model-check-prose.bin --vram-gb 9 --still [--batch 8 | --batch 4]
```

**The speed.** The code reply of record at the app's load (4,069 experts in VRAM, the command of the section
before with `KEYHOLE_TIMES=1`, `[KEYHOLE_GPU_SHARE=3]`, and `--tokens 1500` or `1100`), each set of runs one rig job.
On 1,500 tokens it looked like a gain: 181.56, 179.20 and 180.76 tok/s for 168.58, 166.32 and 170.41 without (off,
on, on, off, off, on), the GPU idle until the CPU's sums 1.04 to 1.10 ms a token for 1.46 to 1.58. But the text
parts at token 1,178: the share's sums round otherwise, a near tie goes the other way, and the 322 tokens after it
are other tokens in 380 passes for 384. On the same text, the first 1,100 tokens (272 passes in every run):

| runs (one rig job each, in this order) | tok/s | ms a pass | the GPU idle until the CPU's sums, ms a token |
|---|---|---|---|
| off, G=3, G=2, G=4, G=3 with copies 200/140 us, off, G=3 | 182.24; 182.27; 184.95; 184.62; 183.12; 187.20; 185.81 | 22.16; 22.18; 21.85; 21.89; 22.07; 21.59; 21.77 | 1.16; 1.12; 1.06; 1.07; 1.10; 1.04; 1.03 |
| off, the share from runs of 6, from 8, from 6 with copies 250/180, off, from 6 | 180.68; 175.25; 176.92; 177.73; 180.49; 176.66 | 22.36; 22.95; 22.81; 22.74; 22.37; 22.78 | 1.20; 1.31; 1.28; 1.26; 1.20; 1.28 |
| off, the share's commands with no expert given (copies of 99,999 us), G=3, off, the same, G=3 | 186.65; 182.00; 183.05; 185.98; 180.60; 185.56 | 21.64; 22.20; 22.06; 21.65; 22.28; 21.75 | 1.04; 1.16; 1.09; 1.05; 1.19; 1.04 |

At `--vram-gb 7.6` (3,301 experts in VRAM, as a long context leaves them), the same 1,200 tokens (off, G=3, three
times): 174.47, 171.92 and 175.48 tok/s off, 169.82, 170.40 and 175.30 on; 23.14, 23.48 and 23.02 ms a pass off,
23.62, 23.52 and 22.88 on (297 passes off, 299 on: the head's drafts differ a little with the sums).

With the day's other work merged (`direct.rs`'s scratch below half of the experts, the cheaper call of the CPU's
experts), against the engine of that main as built and this build without the switch, one rig job each
(main, off, on, main, on, off): on 1,500 tokens 172.75, 172.81, 169.74, 172.69, 167.79 and 171.26 tok/s (the share's
text parting at token 1,431, 391 passes for 381); on the same 1,100 tokens 179.23, 182.37, 184.02, 186.21, 185.13 and
185.90 (272 passes with the share, 273 without).

**Why.** The last rows of the table take it apart. The share's commands alone, with no expert ever given, cost a pass 0.56 to
0.63 ms (22.20 and 22.28 for 21.64 and 21.65): the GPU idle 0.12 to 0.14 ms a token longer (each layer's wait for its
event, a pass, and two kernels whose workgroups find no pick) and the CPU's encoding 0.10 to 0.12 longer (0.62 for
0.50 to 0.52 ms a token). Giving experts then wins back 0.14 to 0.53 ms of it (22.06 and 21.75): the GPU took 5.83
experts a token, 2.6% of the picks, and the CPU's experts took 1.26 to 1.30 ms a token for 1.41 to 1.44, but each of
its own slower beside the copies (42.5 to 43.0 us an expert for 39.4 to 39.9) and its part 0.08 ms a token longer for
choosing and giving them (`asking the store` 0.14 for 0.06). The copies were not slow: from the CPU's call to the
copy engine's event seen, 130, 208 and 288 us for 1, 2 and 3 experts (2,112, 1,274 and 587 copies), under `kbench
dmashare`'s 147, 265 and 373 beside a kernel. More experts a layer did not help (G=4 and 6: 170.67 and 170.77 tok/s
on 1,500 tokens, for 174.10 and 174.53 off and 182.49 with G=3, the text parting at token 1,241), nor the share in
long runs alone.

**Tried: the share after the layer's join.** The GPU's wait for the copies, and its pass, were taken out: the CPU
sets its own event once the copies are done (it sees the copy engine's event itself), and the share's kernels go at
the start of the next layer's first pass, behind the join, whose wait then makes all memory seen (as the copy
engine's copies need). Encoding cost nothing more (0.52 to 0.53 ms a token for 0.51), but the share now ran on the
critical path behind the CPU's sum, and the stronger join made the layers up to their picks 1.81 to 1.86 ms a token
for 1.61: on the same 1,100 tokens 179.04 and 173.38 tok/s with G=3, 177.32 with no expert given, for 185.74 and
182.60 off (one rig job: off, G=3, none given, off, G=3, G=4 at 173.70). Taken out again. Nor did making the commands
of every run length ahead (`KEYHOLE_MADE_RUNS=8`, which takes the encoding off the CPU's way): 184.59 tok/s with the
share and 186.56 without, for 184.92 and 186.46 and 184.82 as built (one job: off, off made ahead, share made ahead,
share, off).

**What it would take.** The share's experts saved the CPU 0.14 to 0.16 ms a token of its experts' 1.41 to 1.44, and
its fixed parts cost about as much. A share without them would gain some 1.5 to 2.5% here, and more only where layers
hold more RAM experts than the code reply's at this load (5.8 experts a token went to the GPU, 2.6% of the picks);
the CPU's experts' 8% slowdown beside the copies stays whatever the form. Not built: the copy engine's event set straight on the GPU's queue (Vulkan does not allow it across queues; a
semaphore splits the submission, 49 us), and a kernel spinning on a word in RAM for the copies, which would leave the
copy engine's writes unordered against the kernels' reads.

**Not checked:** a long context's load itself (`--vram-gb 7.6` stands in for it), a real session, drawn text,
Flash-Next, the 8-bit file and the 4-bit-experts file (whose experts the share does not take: IQ4_NL and Q8_0),
another card or CPU, the share on a prompt's short pieces (runs of up to 8 positions go through it as written runs
do). The rule's times are this PC's, measured on UD-Q5_K_M.

Taken out: no gain to keep it for, and some 900 lines of hooks in the written run. Outputs in
`results/cache/gpushare/` (not shipped).

## Counting an expert once a pass in the moves' rule: more RAM reads, not fewer (2026-12-13, replayed, not built)

Writing on UD-Q5_K_M at a long context's load waits for the CPU's RAM experts: in a real session of Claude Code on the
engine (the app's load for 262,144, `KEYHOLE_TIMES=1`) the GPU was idle until the CPU's sums for 161.5 s of the 656.6
s in which it wrote 99,873 tokens (its hand-off tables), 125.5 s of it in layers with 6 or more RAM experts. The CPU
reads a RAM expert once a run, whatever the number of the run's positions that picked it (`cpu::experts_many`; that
session's log: 22 us a call and some 43.5 us an expert), but the moves count a pick a position (`tiers::Recent`: each
use counts 1 and fades to half in 32 tokens, fed once for each position that stays): an expert five positions of one
pass picked counts 5. Counting it once a pass would weigh what it costs the CPU. And the moves never see the positions
a pass takes back, which the CPU computes all the same (the replies below checked 7,177 to 7,523 positions for 6,000
tokens written).

**What was recorded.** `engine run ... --passes OUT.bin` (`engine/src/qwen4/foresight.rs`, `Passes`; off unless given)
writes, while the reply is written, every run of the model: the experts VRAM holds as its layers find them (after the
moves that arrive late land, and after the context's keys make room), every position's picks (the ones taken back
too), the positions that stay, and each call of the moves (`trade_plan`) with its pairs. It sets no `record`: the run
computes what it computes without it. `lab/placement.py` replays the moves' rule on it, as the engine has it: `Recent`
in f32, a call a run over the positions that stayed, a position at a time, its picks counted and then `trades` (a
layer's RAM pick used most lately for its VRAM expert used least lately, where it leads by more than 2; 8 a position,
the largest leads first; 64 a call), the one leaving VRAM gone at once and the one coming VRAM's at the second run
after its call (`Late`), neither a candidate meanwhile.

```
# One rig job each. UD-Q5_K_M at the app's load for 262,144: --ram-gb 20, of which KEYHOLE_KVRAM's old keys take
# 3.69 GB and the store 16.3 (7,047 experts), as in the session (--ram-gb 16 leaves the store 12.3 GB, 5,318
# experts, too few for the moves to arrive late: 2 a position, at once).
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 KEYHOLE_WARM=share \
  $E run $MU5 $C/qwen4-35b/warm-wiki-1200.bin PROMPT --tokens 6000 --ctx 262144 --ram-gb 20 --head $HEAD4Q --draft 8 --passes OUT.bin
# code: PROMPT $F/qwen-code-prompt.bin (1,354 tokens), the most likely token
# chat: PROMPT $C/qwen-keep/chat.bin (10,000 tokens), --temperature 1 --top-p 0.95 --top-k 20 --seed 1
# chat at 8 GB: the chat's command with --vram-gb 8, for about the 3,432 experts VRAM keeps at a full context's load
python -I lab/placement.py OUT.bin [OUT.bin ...] --more
```

| | code | chat | chat at 8 GB |
|---|---|---|---|
| experts in VRAM at the load | 4,126 | 3,921 | 3,475 |
| written | 175.01 tok/s | 153.24 tok/s | 176.72 tok/s |
| runs (positions checked) | 1,725 (7,523) | 2,032 (7,177) | 1,558 (7,428) |
| the written picks from RAM, the engine's line | 10.7% (SSD 0.0%) | 15.9% (0.0%) | 15.6% (0.0%) |
| the GPU idle until the CPU's sums, its hand-off table | 895 us a token | 1,430 | 1,399 |

**The replay against the engine.** From the engine's own state at each call (its VRAM, the experts on their way, its
`Recent`), the replayed rule chose the engine's pairs at 1,724 of 1,724 calls of the code reply (27,489 pairs), 2,031
of 2,031 of the chat (34,994) and 1,556 of 1,557 at 8 GB (25,999 of 26,000 pairs). VRAM's experts at each run follow
from the run before's and the engine's moves at 1,721 of 1,724 runs, 2,028 of 2,031 and 1,554 of 1,557; the other three
of each are where the context's keys took a buffer's slots (`make_room`: 20 experts left VRAM, and the moves on their way
landed a run early, `copied`), which the replay takes from the recording. Replayed alone from the first run's VRAM,
the engine's rule then holds the engine's VRAM at every run (no expert differs; at 8 GB one at most), and leaves the CPU
the engine's RAM experts to the third decimal (35.374, 48.689 and 48.794 a written token, for 48.793). Its share of the
picks from RAM is the engine's line (10.77%, 15.91%, 15.64%), and its layers with 6 or more RAM experts by run length
are the hand-off table's within its rounding (runs of 8: 42.0% and 42.0% on the code, 73.8% and 73.8% on the chat; runs
of 4: 11.4% for 11.5%, 25.7% for 25.8%). The GPU's idle, priced a layer at a time as the larger of the CPU's experts (22
us and 43.5 us an expert) and the GPU's (31 us and 2.9 us a VRAM expert, the session's fits), comes out 8%, 7% and 17%
above the measured idle (967, 1,535 and 1,640 us a token): a measure between rules, not of time.

**The rules.** Each from the same first VRAM, with the engine's budget (8 moves a position, 64 a call, arriving late),
fade (half in 32 tokens) and lead (2) but where named. "w = W": an expert's first pick of a call (a run's positions that
stayed) adds 1, each further pick W: w = 0 counts it once a pass. "Taken back": what the positions a run took back do;
"once", an expert only they picked adds 1 at the call's end; "counted", each adds its picks as a position that stayed,
but the clock counts only the tokens written, and moves nothing; "each", each also moves as a position that stayed.
Moves a written token, and RAM experts a written token against the engine's rule:

| rule | code | chat | chat at 8 GB |
|---|---|---|---|
| per pick (the engine's) | 4.58; 35.374 | 5.83; 48.689 | 4.33; 48.794 |
| w = 0.5 | 4.31; +0.35% | 5.57; -0.15% | 4.05; +0.88% |
| w = 0.25 | 4.10; +0.84% | 5.38; +0.15% | 3.89; +1.58% |
| **once a pass (w = 0)** | 3.79; **+2.01%** | 5.08; **+0.78%** | 3.75; **+2.70%** |
| once a pass, taken back once | 4.33; -1.91% | 5.44; -1.05% | 4.02; -2.89% |
| per pick, taken back once | 5.01; -3.16% | 6.08; -1.62% | 4.54; -4.09% |
| per pick, taken back counted | 5.04; -3.25% | 6.09; -1.77% | 4.54; -4.34% |
| per pick, taken back each | 5.64; -6.17% | 6.74; -4.42% | 5.09; -7.95% |
| once a pass, taken back each | 4.74; -4.39% | 5.88; -3.09% | 4.36; -6.19% |
| per pick, 16 moves a position | 4.85; -2.63% | 6.71; -4.04% | 4.74; -5.22% |
| per pick, lead 1 | 7.03; -1.08% | 7.34; -0.19% | 6.60; -0.87% |
| per pick, half in 16 tokens | 3.89; +1.56% | 5.42; +1.40% | 4.18; +1.88% |
| per pick, half in 64 tokens | 4.59; -0.04% | 5.43; -0.03% | 3.87; -0.04% |
| taken back each, lead 1 | 8.41; -7.50% | 8.53; -4.59% | 7.87; -8.42% |
| taken back each, lead 4 | 2.45; +3.16% | 3.55; +3.01% | 2.62; +1.39% |
| taken back each, half in 16 | 5.01; -5.19% | 6.42; -3.55% | 5.22; -6.22% |
| taken back each, half in 64 | 5.30; -5.71% | 6.00; -3.93% | 4.31; -7.62% |
| taken back each, 4 moves a position | 4.31; +1.72% | 4.43; +5.38% | 3.93; +2.66% |

A set fixed in hindsight for the whole reply, with no moves (each layer's most picked, as many as VRAM held at the first
run), leaves the CPU 47.664, 62.108 and 69.427 RAM experts a written token ranked by picks, 47.097, 61.474 and 68.687
ranked by the runs that picked them: by runs 1.0 to 1.2% fewer, and both 26 to 42% more than the moves.

**What it says.**

1. **Counting an expert once a pass reads more, not less:** +0.8 to +2.7% RAM experts a written token, with 13 to 17%
   fewer moves. An expert several positions of a pass picked is picked again by the passes after it: within a half-life
   of 32 tokens the further picks are the locality the moves live on, and the cost's unit (a pass) predicts the next
   passes' less well than the picks do. Between the two, w = 0.5 and 0.25 land within -0.2 to +1.6%.
2. **What the moves do not see costs more: the positions taken back.** Their picks counted as positions that stayed,
   RAM's experts a written token fall 1.8 to 4.3%; moving on them too, 4.4 to 8.0%. But that also makes 16 to 23% more
   moves a token, and the engine's own rule given 16 moves a position for 8 (6 to 15% more moves a token) falls 2.6
   to 5.2%: on the chat at the app's load most of it is the moves' number (-4.04% at 6.71 moves a token for -4.42% at
   6.74). 16 moves a step for 8 was measured before: RAM's share of the picks 10% lower at 3,955 experts
   in VRAM, and the writing no faster, its planning and packing longer
   ([negative-results.md](../docs/negative-results.md), "16 moves a step for 8, where they arrive late").
3. **In time, the best rule at the app's load ("per pick, taken back each") is worth about 1.3%.** It leaves the CPU
   100 and 98 us a token less of its experts (1,655 for 1,756 on the code, 2,257 for 2,355 on the chat), and the GPU,
   by the idle model scaled to the measured idle, about 76 and 82 us a token less of 5,714 and 6,526; at 8 GB about
   137 us of 5,659 (2.4%). That is before the cost of its 0.8 to 1.1 more moves a token (each packed from RAM, 2.30 MB,
   beside the next run, and copied over the card's link).

**Not built.** No rule cut RAM's experts a written token by 5% on both texts at the app's load: counting once a pass,
the rule asked about, read more; the best, the positions taken back counted and moved on, 6.17% on the code and 4.42%
on the chat, with 23% and 16% more moves, inside a measured record of more moves that did not pay. `--passes` and the
replay stay for the next rule.

**Not checked:** a real session's own recording (these are replies of 6,000 tokens after prompts of 1,354 and 10,000;
`--vram-gb 8` stands in for a deep context's count of VRAM experts, not for its other parts); the time of the moves
themselves (the replay counts them); the bits of the picks under another placement (a pick at a near tie may move when
an expert is computed elsewhere; the replay holds the recorded picks); the experts RAM did not hold (up to 960 at the
code's first runs, read from the drive when picked: the replay treats every expert VRAM lacks as RAM's, which the
engine's pairs agreed with at every call but one); the half-life and `LEAD` beyond the values in the table, each
alone; Flash-Next and the other files. Recordings in `results/cache/placement/` (not shipped).

### Two losing rules together, priced in time before building (2026-12-13, later)

Counting once a pass reads more but moves less; moving on the positions taken back reads less but moves more. Together
("once a pass, taken back each") the table above gives 4.39%, 3.09% and 6.19% fewer RAM experts a written token with
0.7 to 3.5% more moves, the way two parts of the CPU's call (its wake-ups shared, a task a thread) each lost alone and
won together. Before building it, it was priced in time with the replay's own model, with "once a pass, taken back
once" beside it, against a bar set first: about 1% of a written token at the app's load.

The first recordings were not kept, so the three replies were recorded again with the commands above on release
0.1.11's engine. The chat at 8 GB followed the first recording run for run (48.793 RAM experts a written token, 177.84
tok/s); the code reply and the chat parted from theirs (the code reply 1,075 runs for 1,725 at 236.02 tok/s, the chat
2,421 runs for 2,032 at 156.85 tok/s with 3,904 experts in VRAM), so their rows are new texts. Each rule's GPU idle
by the model is scaled to the idle each reply measured (its hand-off table: 661.1, 770.0 and 1,347.7 us a token,
against the model's 856.5, 891.3 and 1,639.9 for the engine's rule) and taken as a share of the reply's time a token
(4,236.9, 6,375.5 and 5,623.0 us):

| rule | code: moves a token; RAM experts a written token; the time a token saved | chat | chat at 8 GB |
|---|---|---|---|
| per pick (the engine's) | 3.34; 30.171; - | 4.01; 32.831; - | 4.33; 48.794; - |
| once a pass, taken back each | 2.78; -1.86%; **0.41%** | 4.15; -1.32%; **0.19%** | 4.36; -6.19%; **1.91%** |
| once a pass, taken back once | 2.66; -1.24%; 0.28% | 3.86; -0.18%; -0.02% | 4.02; -2.89%; 0.95% |
| per pick, taken back each | 3.80; -1.34%; 0.19% | 4.85; -2.90%; 0.46% | 5.09; -7.95%; 2.34% |
| taken back each, half in 64 tokens | 3.30; -4.13%; 0.78% | 4.33; -2.70%; 0.41% | 4.31; -7.62%; 2.14% |

```
python -I lab/placement.py results/cache/placement/code.bin results/cache/placement/chat.bin results/cache/placement/chat8.bin --more
```

**Not built.** At the app's load as a session begins (3,900 to 4,100 experts in VRAM) no rule is worth 1% of a written
token (0.2 to 0.8%); only at the deep context's count are they worth 1 to 2.3%, before the moves' own time. A rule's
replay also moves with its text: counting once a pass alone read 2.01% more on the first code text and 0.20% less on
this one, so differences of a point or two between rules on one text are not settled.

## What a session's calls cost deep in a context, and a reply that copies its context (2026-12-13)

**Taken back the same day:** a real session showed neither the half cache nor the pinned pool faster, and neither
is the default; what stays is the benchmark, read with that section beside it, and the fix of point 4
([below](#a-real-session-on-the-half-cache-and-the-pinned-pool-no-gain-both-off-again-2026-12-13-later)).

**A real session, by its passes.** A real session in the app's chat on UD-Q5_K_M (the app's settings for a
context of 262,144, `KEYHOLE_TIMES=1`; 146 requests, 99,873 tokens written, contexts up to 174,045) took the engine 772
s: 657 writing (calls 64,542 tokens in 400 s, thinking 33,674 in 244 s, answers 1,657 in 12 s), 89 reading 75,330
prompt tokens, 26 encoding pictures. Of the 648 s its 26,624 passes took, by the log's own tables:

| part of a pass | share of the passes' time |
|---|---|
| the layers up to their picks, on the GPU | 33.7% |
| the GPU idle until the CPU's sums | 24.9% |
| the shared and VRAM experts, on the GPU | 19.7% |
| from the layers' end to the wait for the logits (the head's drafts) | 8.4% |
| the output | 5.0% |
| the caller's picks | 2.1% |

Of the GPU's 161 s idle, 147 were layers where the CPU's part took longer than the GPU's experts, 4 the CPU late for its
picks, 10 the rest. The passes of 8 positions, which a call's text gets, were 37.9% of the time and 42.7% of the tokens:
40.2 ms a pass of 6.91 tokens, of it the GPU idle 13.13 and the CPU's experts 18.04; in 31.2 of such a pass's 40 layers
RAM held 6 experts or more of the picks (the CPU's part 572 us, the GPU's experts 187, the GPU idle 407). RAM served
13.0% of the picks written under 50,000 positions of context and 17.6 to 18.0% past 100,000, where 3,432 experts are
left in VRAM of the load's 4,152.

**The benchmark replies do not show it.** The code reply at the same settings (`docs/benchmarks.md`) takes 27.0 ms a
pass of 8 with 3.99 idle, the session-like chat 29.7 with 6.26, and RAM serves 10% of their picks: one reply of one kind
keeps its experts in VRAM, where a session's calls are about one file after another. So a change that eases the CPU's
part looks smaller on those replies than it is in a session.

**A reply that copies its context.** `lab/copytext.py` makes a text of pieces taken from a prompt at even distances,
far ones in turn, and `run --follow` writes it (a kept run without logits: `commands.rs`, `Saved`): the copies from the
context are kept, so the passes are long as a call's are, and the text changes every 250 tokens as a session's does.
After this repository's first 84,000 tokens of text and the code prompt (85,354 positions, past the cache's 81,920),
eight pieces of 250: RAM serves 18.4% of the picks, and a pass of 8 takes 39.5 ms with 10.8 idle and 15.6 of the CPU's
experts: the session's. The text is the same in every run, so two runs of one build differ by under 1%.

```
head -c $((84000 * 4)) $C/lead/repo-text.bin > deep.bin; cat $F/qwen-code-prompt.bin >> deep.bin    # or 148,646 tokens: 150,000 positions
python -I lab/copytext.py deep.bin copy8.save 8 250
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 \
[KEYHOLE_KVRAM_SLOTS=S] [KEYHOLE_POOL_PIN=1] \
  $E run $MU5 $C/qwen4-35b/warm-wiki-1200.bin deep.bin --tokens 0 --ctx 262144 --ram-gb 20 --batch 1024 --head $HEAD4Q --draft 8 --follow copy8.save
# UD-IQ4_XS: its file and --ram-gb 15, as the app gives it. One run a rig job.
```

| file, positions | the cache's slots, the pool | written, tok/s | the prompt, tok/s | RAM's share of the picks | a pass of 8: ms; the GPU idle; the CPU's experts; up to the picks |
|---|---|---|---|---|---|
| UD-Q5_K_M, 85,354 | 20,480 | 187.33, 188.26, 190.49 | 1,414.40, 1,372.18, 1,399.63 | 18.4% | 39.5, 39.3, 38.7; 10.82, 10.65, 10.26; 15.59, 15.35, 15.31; 10.6 |
| | 20,480, pinned | 192.72 | 1,372.01 | 18.4% | 38.5; 9.78; 14.46; 10.63 |
| | 15,360 | 194.43 | 1,383.33 | 16.9% | 38.1; 9.46; 14.27; 10.91 |
| | 10,240 | 199.11 | 1,328.77 | 15.6% | 36.9; 8.13; 13.47; 11.23 |
| | **10,240, pinned** | **201.81, 200.45, 202.28** | 1,350.25, 1,342.83, 1,319.11 | 15.6% | 36.5; 7.65; 12.39; 11.27 |
| | 5,120 | 198.93 | 1,154.48 | 14.5% | 37.0; 7.24; 12.60; 12.08 |
| UD-Q5_K_M, 150,000 | 20,480 | 182.50 | 1,330.47 | 19.5% | 41.6; 11.77; 16.28; 11.56 |
| | 10,240 | 191.86 | 1,252.90 | 16.7% | 39.7; 9.62; 14.30; 12.28 |
| | **10,240, pinned** | **196.65** | 1,253.24 | 16.7% | 38.6; 8.60; 13.39; 12.31 |
| UD-IQ4_XS, 85,354 | 20,480 | 260.61 | 1,443.86 | 9.9% | 28.4; 3.78; 6.62; 10.57 |
| | **20,480, pinned** | **268.33** | 1,463.44 | 9.9% | 27.4; 2.85; 6.11; 10.59 |
| | 10,240 | 266.27 | 1,370.62 | 7.9% | 27.6; 2.63; 5.48; 11.26 |
| | 10,240, pinned | 272.82, 277.52 | 1,381.53, 1,380.25 | 7.8% | 27.0, 26.6; 2.15, 1.78; 5.01, 4.96; 11.3 |

**What it says, and what changed.**

1. **Half the cache where the experts are large.** A cache of 10,240 slots a layer keeps 360 more of UD-Q5_K_M's
   experts in VRAM past 40,960 positions: the reply 5.5% faster at 85,354 positions and 5.1% at 150,000, the prompt 4.8
   and 5.8% slower (a run's attention in parts of 19 positions for 39, and more of its blocks from RAM). A session reads
   for an eighth of the time it writes. A quarter of the cache writes no faster (its misses cost the layers what the
   experts give) and reads 17.5% slower. UD-IQ4_XS, with 1.70 MB an expert, gains 2.2% and reads 5.1% slower: it keeps
   20,480. The engine now takes 10,240 where an expert of the model is larger than 2 MB (`kvram.rs`, `SLOTS_LARGER`;
   `KEYHOLE_KVRAM_SLOTS` says otherwise), and the app's reckoning of RAM follows (`app/fit.mjs`): the same RAM in all.
2. **The pinned pool.** A worker pinned to each core but one, all looking for a call (`KEYHOLE_POOL_PIN=1`), writes
   2.6% faster on UD-Q5_K_M and 3.0% on UD-IQ4_XS, the CPU's experts of a pass of 8 6 to 8% shorter, and reads as fast.
   The launchers set it for Qwen4-35B-A3B's exact modes; the engine takes it only where every core has two threads
   numbered side by side (`cpu.rs`, `paired`).
3. **Both: 200.45 to 202.28 tok/s for 187.33 to 190.49 on UD-Q5_K_M at 85,354 positions (+7%), 196.65 for 182.50 at
   150,000 (+7.8%).**
4. **The GPU's RAM for the scratch left no room for what came after.** With 10,240 slots the first run stopped after
   its read: `allocating a host buffer: ERROR_OUT_OF_DEVICE_MEMORY`. The GPU took pieces of the store's RAM until the
   driver refused one, and the driver's limit (the RAM of the pools, of the host buffers and of what it takes, on
   Windows half the PC's RAM) then had under 0.23 GB left where the default had 0.84 to 1.07 by the sizes' chance. A
   piece is now taken only while the driver would give a GiB more after it (`direct.rs`, `HOST_MARGIN`; `gpu.rs`,
   `Importer::host_room`): 9 pieces for 10 at these settings, the prompt read as fast (1,399.63 tok/s).
5. **A long pass in halves does not pay as built.** The code reply with VRAM held to 3,301 experts (`--vram-gb 7.6`),
   `KEYHOLE_HALVES` unset: a pass of 8 took 27.26 ms of layers for 27.82 in one piece (up to the picks 12.10 ms for
   9.45, the GPU idle 6.42 for 9.64, the CPU's experts 17.54 for 15.22) and the reply 187.56 tok/s for 199.80, a run in
   halves having neither the state in two copies nor `KEYHOLE_FEW`. With no waits the two halves' layers would take
   some 21 ms.

**Exact.** The gates on this build print their recorded hashes: UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS
`ccedd55e2892fec9`, the 4-bit-experts file with experts moving `8186ed5c33755dce`; the unit tests pass (225). The
cache's size and the pool's shape change where a sum is computed, not what it is.

**Not checked:** a real session on the new defaults; the files between (UD-Q4_K_M, the XL files, the 8-bit file, which
take the half cache by their experts' size); contexts past 150,000 and under 85,354; a reply drawn, or of thinking
(short passes, where the GPU waits less); the pinned pool on other processors than this PC's and the RX 9070 XT's
host's; Flash-Next, which has neither.

## A real session on the half cache and the pinned pool: no gain, both off again (2026-12-13, later)

The section above was "not checked: a real session on the new defaults". It is checked here: a real session in the
app's chat on UD-Q5_K_M with the half cache and the pool pinned (the app's settings for a context of 262,144,
`KEYHOLE_TIMES=1`; 93 requests, 78,052 tokens written, contexts up to 135,989), beside the session of the section
above, of the same day on the same PC, with the whole cache and the pool as it was (146 requests, 99,873 tokens, up to
174,045). The two sessions did different work, so they are set side by side a kind of pass at a time and a part of the
context at a time, by a script that keeps the passes apart (new):

```
python -I lab/logdepth.py LOG         # a session's log by its context: what was written by kind, the passes by their length, the reads
```

**As a whole** the second session wrote 154.15 tok/s for 152.10 (calls 164.5 for 161.3, thinking 140.5 for 137.9), and
read 871.4 tok/s for 847.0. That is inside what two sessions differ by.

**A pass at a time**, the whole cache and then the half cache with the pinned pool, ms a pass:

| context | passes of 1 to 3 | of 4 | of 5 to 7 | of 8 |
|---|---|---|---|---|
| under 40,960 (neither cache in use) | 13.18, 13.26 | 18.62, 19.29 | 26.24, 26.57 | 30.74, 33.24 (38 and 401 passes) |
| 40,960 to 81,920 (the half cache in use) | 14.89, **15.52** | 21.94, **22.11** | 29.54, **29.66** | 36.71, **37.41** |
| 81,920 to 136,000 (both in use) | 15.04, **14.61** | 21.98, **21.09** | 31.95, **30.14** | 42.27, **41.65** |

Slower by 0.4 to 4.2% where only the half cache is in use, faster by 1.5 to 5.7% past 81,920, the same or slower
under 40,960, where the pinned pool is the one difference. Weighed by where these two sessions wrote, nothing.

**Why.** Past 81,920 positions the passes of 8, the whole cache and then the half:

| a pass of 8, ms | whole cache | half cache, pinned |
|---|---|---|
| the pass | 42.27 | 41.65 |
| the GPU idle until the CPU's sums | 15.05 | 13.11 |
| the CPU's experts | 19.72 | 17.78 |
| the layers up to their picks | 10.60 | 12.07 |
| the shared and VRAM experts | 7.62 | 7.86 |
| RAM's share of the picks | 18.8% | 13.9% |
| blocks read from RAM a layer a run (the reads' parts among them) | 13.3 | 80.3 |

1. **The experts did what they were kept for.** RAM served 13.9% of the picks for 18.8%, and the GPU waited 13.11 ms
   of a pass of 8 for 15.05, 3.28 for 5.15 of a pass of 4, 1.52 for 2.48 of a pass of 1 to 3, 6.48 for 9.07 of one of
   5 to 7: some 6% of the passes' time there.
2. **The half cache took most of it back in the layers up to their picks:** 12.07 ms for 10.60 a pass of 8, 8.74 for
   7.92 a pass of 4, 7.01 for 6.42 a pass of 1 to 3. From 40,960 to 81,920, where the whole cache is not yet in use and
   costs nothing, 11.61 for 10.32, 8.41 for 7.64 and 6.70 for 6.11, with 16.0 blocks a layer a run read from RAM. The
   whole cache shows the same at its own depth: past 136,000 it reads 39.6 blocks a layer a run and a pass of 8 takes
   11.86 ms up to its picks.
3. **The benchmark had priced the cache's misses too low.** Its reply reads 188 blocks a layer a run from RAM with the
   half cache, more than the session's, but when a copied piece begins, and its passes of 8 gave the layers up to
   their picks 11.23 ms for 10.62. A natural reply after the same prompt (the model's own code reply, kept and
   followed) reads 60.4 blocks a layer a run for 1.9 and gives 11.08 for 10.54, its layers 23.98 ms for 24.90.
   `kbench kvcache 15` today: ten layers' `resolve` and `gather` of one position 187 us with no block to read, 211
   with 8, 234 with 16, 275 with 32, 397 with 64, 631 with 128, and 382 with none where each layer makes its queue of
   slots again (`KBENCH_M`, `KBENCH_QUEUE=0`; the step between 16 and 32 blocks of results/kv-ram.md is not there
   today). By those rates a session's misses are a few tenths of a millisecond a pass, where the session shows 1.3 to
   1.5: **not explained.**
4. **The pinned pool is worth a benchmark's 2.6% only where nothing else runs.** Over the whole session a call of the
   CPU's experts took 18 us for 22 and an expert 43.1 us for 43.4; in the benchmark 16 to 17 us a call and 39.4 to
   39.6 an expert for 20 to 21 and 41.8 to 42.4. Beside the app and Claude Code the pinned workers' experts are no
   faster, and a pass saves its 40 calls' 4 us each: under 1%, for seven cores that never rest while the engine
   writes.

**So both are off again.** The cache is 20,480 slots for every file (`kvram.rs`; the rule by an expert's size is taken
out, `KEYHOLE_KVRAM_SLOTS` sets it as before), the app's reckoning and `chat.sh` are as they were, and the launchers no
longer set `KEYHOLE_POOL_PIN` (the engine still takes it, where every core has two threads numbered side by side).
What stays from the section above: the driver's room kept free beside the scratch (`direct.rs`, `HOST_MARGIN`),
`run --follow` on a text without logits, `lab/copytext.py`, and the benchmark, read with this section beside it: it
prices experts kept in VRAM well and a cache's misses badly.

**What the session does say: experts in VRAM are worth their room, where no cache pays for it.** The buffers made at
the load for every position of `--ctx` (the head's keys and values, the indexer's pooled keys and scores, the rotary
table: some 1.2 GB at 262,144) could take the experts' room only as the context fills, as the sparse layers' keys do.
Stood in for by the same benchmark at `--ctx 131072`, where they are half the size (4,470 experts in VRAM at the load
for 4,197, and 3,750 for 3,477 once the cache's rows are full), in one sitting:

| | `--ctx 262144` | `--ctx 131072` |
|---|---|---|
| the reply, tok/s | 183.21 | **200.20** |
| the prompt, tok/s | 1,387.84 | 1,382.89 |
| RAM's share of the picks | 18.3% | 16.3% |
| a pass of 8, ms | 40.3 | 36.9 |
| its layers up to their picks | 10.61 | 10.47 |
| the GPU idle until the CPU's sums | 10.99 | 8.65 |
| the CPU's experts | 15.51 | 13.91 |
| the engine's parts of a pass of 8 (around its layers) | 32.23 | 29.81 |

7.5% by the engine's parts and 9.3% by the reply, with nothing read from RAM for it and the prompt read as fast. The
stand-in also has RAM for 870 more experts (its pools are smaller), and a pass waited 0.56 ms for reads for 1.03. On a
drawn chat this was "too small" (`docs/negative-results.md`); on the passes a session writes it is the largest thing
left.

**Not checked:** the half cache past 136,000 positions in a session; either setting alone in a session (the pinned pool
under 40,960 is the nearest); why a session's passes pay more for a miss than the benchmarks'; the stand-in's gain
with the pools at their size for 262,144.

## The drafting head's keys and values as homes of experts (`KEYHOLE_HEAD_ROOM`, 2026-12-13, off unless set)

The head's keys and its values are two buffers made at the load for the whole `--ctx`, at the same 1,024 bytes a
position (16-bit keys) as a layer's: 268 MB each at 262,144, so 537 MB of VRAM that a context of 100,000 positions
uses less than half of. The ten attention layers' keys share their buffers with experts already, the experts above the
keys' reach and leaving as it grows (`room.rs`, `make_room`). `KEYHOLE_HEAD_ROOM=1` does the same with the head's two:
each is the home of whole layers whose experts fit its slots past the head's first batch, the head's keys reach their
own slots (every position's, whatever `KEYHOLE_KVRAM` caps, and 16 more for the draft steps past a run's), the experts
below it move up or leave VRAM as a layer's do, and they come back when a context starts again at position 0. The
kernels and their bindings are unchanged: the head's buffers stay its keys and values from byte 0, and the layers
homed there read their experts from them by slot. Not taken where the experts differ in size by layer (the shared
buffers' dealing by size wants every buffer's layers), with `KEYHOLE_LEND`, or with the moves packed straight into
VRAM (`KEYHOLE_BAR`, which the 35B words set to 0); the load says so.

Measured on UD-Q5_K_M with the app's settings at 262,144 (KV16, KVRAM, the head's 4-bit copy, `KEYHOLE_BAR=0`), the
first 99,820 tokens of a Claude Code session served by the engine (`lab/qhot_sessions.py tokens`) and 1,500 tokens
drawn as the app draws, kept once and followed by every run (scratch `run.sh`, the command of "The head's floors
raised deep in a context" in `docs/negative-results.md`):

| run | experts in VRAM at the load, after the prompt | RAM's share of the reply's picks | per token: ms, the CPU's experts, the GPU idle for them | written tok/s |
|---|---|---|---|---|
| off | 4,201, 3,481 | 14.5% | 7.261, 1.982, 1.334 | 137.56 |
| off, again | 4,200, 3,480 | 14.6% | 7.007, 1.859, 1.262 | 142.70 |
| on, the layers with most experts that fit (`lenders`) | 4,429, 3,620 | 14.9% | 7.292, 2.025, 1.413 | 137.10 |
| on, the layers with fewest experts first (`fewest`) | 4,377, 3,614 | 14.3% | 7.086, 1.825, 1.259 | 140.93 |

Two runs without it differ by 3.6% in time a token (the experts a load fits follow the VRAM free then), so the times
do not resolve the change; the picks do, as the text is the same. The first choice, two layers of some 114 experts
each, the ones whose picks spread widest, kept 139 experts more in VRAM after the prompt and gave VRAM fewer of the
reply's picks: those two layers held 73 experts each where the others held some 91. Three layers with fewest experts
(176 at the load, 134 more than without it after the prompt) took 2% of the picks off RAM at 99,820 positions, which at this depth is worth some 0.5 to 1% of the writing;
earlier in a context more of the head's slots are free (up to 234 experts at the start), at a full context none. The
choice is `fewest` (`layout.rs`).

The bits. With `--vram-gb 9 --still` the same 3,909 experts are in VRAM either way, 149 of them in the head's buffers
with the switch: the code prompt and 64 tokens with the head at a context of 262,144 followed the run without it at
63 of 63 tokens, KL 0.00e0. Deep, the followed reply above was 99.3 and 99.5% the same token (KL 1.68e-3 with the first
choice), as a run whose VRAM holds other experts is (`--still`, the warm-up's experts: 99.5%, KL 1.02e-3; the second
run without the switch: 99.5%). A context grown into the head's buffers, parked, another read from position 0 and the
first taken back (`KEYHOLE_PARK_PROBE`, 20,000 positions): 139 experts came back with the restart and left again with
the take-back, every assertion held, and the 64 tokens followed the kept run at 63 of 63, KL 5.92e-5. Without the
switch the gates print their hashes (UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS `ccedd55e2892fec9`); `cargo test` 231
passed.

What the emulation promised and why this is less: `--ctx 131072` in place of 262,144 kept 273 experts more in VRAM,
spread over all 40 layers by the load, and the reply that copies its context wrote 9.3% faster at 85,354 positions
("A real session on the half cache and the pinned pool"). Here the room is in two buffers, so it goes to whole
layers, and those layers lose it as the context grows. Spread over every layer, it would need a layer's experts in
two buffers, which every expert kernel would have to read.

**In a real session** (the same evening, UD-Q5_K_M in the app at 262,144, one task given twice; `lab/logdepth.py`):
with the switch the load kept 4,368 experts in VRAM for 4,189, 176 of them in the head's buffers, and the session's 94
requests wrote 68,797 tokens at 160.6 tok/s. Against the same task's first 24 requests without it, by kind and depth:
calls under 40,960 positions 175.6 tok/s for 179.8, thinking 156.1 for 156.4, calls from 40,960 to 81,920 176.8 for
176.7; RAM's share of the picks under 40,960 10.6% for 13.1%. Past 81,920 only the run with it has requests: calls
160.6, where a session of the morning without it (another task) wrote 159.6. So nothing a session shows: the speeds
by kind are those without it, within some 2%. The run took 502 s of the model's time where the afternoon's took 574,
but it wrote 12% fewer tokens (the draw took another path), and the afternoon's had the half cache, which was slower
from 40,960 to 81,920 ("A real session on the half cache and the pinned pool"). Left off.

Two more sessions in the app's chat on 2026-12-14, on the build with the read rules of
[qwen-read.md](qwen-read.md#a-sessions-reads-after-its-replies-2026-12-14), one without the switch (134 requests) and
the next with it (105 requests; the load kept 4,424 experts in VRAM for 4,262): VRAM served 0.1 to 0.8 points more of
a reply's picks by depth (under 48,000 positions, 48,000 to 100,000, past 100,000), a written token's time by depth
was within the drafts' spread (6.18 ms for 6.19 from 48,000 to 100,000), and the reads by size took 1.8% more on the
same mix (`lab/readcycle.py session`). Again nothing a session shows.

## The drafting head's list with the tokens the context holds (`KEYHOLE_HEAD_SEEN`, 2026-12-15, off unless set)

A draft step's largest product is the head's output over its list of tokens: with `KEYHOLE_HEAD_LIST=65536`, 65,569
rows of 2,048 weights in 4 bits, 75.5 MB. Alone it takes a third of a step's some 0.43 ms, and over fewer rows what
their bytes take (`kbench outputs ROWS q4`, ms on the GPU's clock, one position, the best of 7 and their median):

| rows | 65,569 | 16,384 | 4,096 |
|---|---|---|---|
| ms | 0.144, 0.147 | 0.024, 0.024 | 0.009, 0.009 |

Drafting is a tenth of the code reply: 2,796 drafts made in 711 passes, 1.8 ms a pass by the passes' lengths, of the
reply's 12.0 s (release 0.1.14's engine, the command of "Where a written pass's time goes on release 0.1.8"). A shorter
list reads less and drafts less, since a token outside the list is never drafted. The list of 65,536 already costs
drafts: with every token in it (`KEYHOLE_HEAD_LIST=0`) the same reply, the same text, takes 691 passes for 711 and
keeps 2,309 drafts for 2,289, at 222.61 tok/s for some 249, each step reading the whole matrix's 286 MB.

**Which drafts a list cannot make** (`python -I lab/headlist.py drafts MODEL TRACE TEXT`, on the `KEYHOLE_TRACE` of a
run with `KEYHOLE_HEAD_LIST=0`): of the drafts the run kept, those whose token is not among the vocabulary's first K
tokens and the control tokens, and of those the ones whose token the context had not held before the draft's place.
The code reply, and a conversation kept as tokens and written again as kept (not shipped: 14,639 tokens, 12,693 of
them a model's; 1,766 of thinking, 4,444 of answers, 6,483 of calls):

| the list's first tokens | the code reply, of 2,309 kept: outside the list, and not held before | the conversation, of 8,982 kept |
|---|---|---|
| 4,096 | 471, 138 | 2,185, 282 |
| 8,192 | 261, 95 | 1,449, 201 |
| 16,384 | 177, 64 | 908, 134 |
| 32,768 | 80, 33 | 471, 62 |
| 65,536 | 32, 12 | 136, 22 |

Most of what a list lacks the context already holds: a name, a path, a word of the request. With the context's tokens
the first 32,768 lack what the first 65,536 lack today on the code reply (33 for 32) and less than half of it on the
conversation (62 for 136). By the tokens written, not the drafts (`lab/headlist.py cover`): of a session of Claude
Code on the engine kept the same way (`$C/qwen-hot/cc-engine.bin`, 103,003 tokens, 79,068 written), 2.82% are outside
the list of 65,536, and 1.22% outside the first 32,768 and not held before, which would add 1,103 rows.

**What was built** (`KEYHOLE_HEAD_SEEN=N` beside `KEYHOLE_HEAD_LIST=K`; `engine/src/qwen4/draft.rs`, `Seen`). The list
has room for N tokens more, and each token the context comes to hold that the list lacks takes its next place: a
prompt's piece's tokens as it is read, a pass's as it ends. Its row of the head's output matrix goes into VRAM and
the list's new length to the kernel that finds the ten, both with the queue's next submission, and its row of the
head's embedding into the chain's rows in RAM; so a token is drafted from the pass after the one that first holds
it. The rows past the list's length are zeros, and the ten are found among the list's own (`k::top10_live`: TOP10
with its end read from a word; the test `top10_live_is_the_cpus_over_the_list`). Where a prompt's piece begins a
context anew, or less than an eighth of the room is left, the tokens the context gave leave the list and the latest
of the context come back, the newest first, into half the room, so that conversations one after another do not fill
it. The head's output matrix as its file has it stays in RAM for the rows: 286 MB.

**The text is the same**, since the model checks every draft whatever list it came from. `back` on the 8-bit file
with its head (`$E back $MQ4 $C4/warm-wiki-300.bin engine/fixtures/qwen-ref-code-tokens.bin --vram-gb 9 --still
--batch 4 --tokens 8 --at 40 --head $HEAD4`) prints the same bits at 9 of 9 rows and `ef9e70d34fde17a3` with
`KEYHOLE_HEAD_LIST=65536`, with `KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096`, and on release 0.1.14's engine. With
the switch unset nothing is made or read differently: UD-IQ4_XS's gate `ccedd55e2892fec9`, `cargo test` 248 passed.

**Measured on one text, written again whatever the drafts.** Two free runs with different drafts can write two
texts: the code reply with a list of 16,384 or 32,768 and the context's tokens, and with `--draft 4`, parted from the
reply as the app writes it, since which experts VRAM holds at a near tie follows the passes. So each text is read and
written again as kept (`KEYHOLE_READS=@KINDS KEYHOLE_READS_WRITE=1`: a draft stays where it is the text's token), with
the app's settings for UD-IQ4_XS; `lab/headlist.py kept LOG OUT` makes the code reply's two files from a run's log:

```
export KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_READS_WRITE=1
KEYHOLE_HEAD_LIST=K [KEYHOLE_HEAD_SEEN=N] KEYHOLE_READS=@OUT-kinds.bin $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin OUT.bin \
  --tokens 2 --ctx 32768 --batch 1354 --ram-gb 16 --head $HEAD4Q --draft 8                       # the code reply; --batch 1024 for the two below
KEYHOLE_READS_FROM=60000 ... $C/qwen-hot/cc-engine.bin --tokens 2 --ctx 131072 --batch 1024 ...  # the session, its first 60,000 tokens read as one prompt
```

The code reply's 3,000 tokens (a run a rig job; two sittings, the second after the semicolon, its six runs in the
order 65,536, 32,768 and 4,096, 65,536 and 4,096 twice, 32,768 and 4,096, 65,536):

| the list | tok/s | passes | drafting, ms a pass of four |
|---|---|---|---|
| 65,536, as the app starts it | 244.34, 245.69, 245.45; 246.16, 242.80 | 712 | 1.32 to 1.36 |
| 65,536 and 4,096 the context holds | 248.54; 248.35, 248.25 | 700; 702 | 1.36 to 1.40 |
| 32,768 and 8,192 | 247.34, 248.61 | 714 | 1.14 |
| 32,768 and 4,096 | ; 249.80, 248.70 | 714 | 1.16 |
| 24,576 and 8,192 | 246.81 | 725 | 1.10 |
| 16,384 and 8,192 | 244.13 | 730 | 1.02 |

The passes of the list as it is are the same in every run, and those of 32,768 with the context's tokens; with 65,536
two of 2,302 kept drafts differ between the sittings: a token's row reaches VRAM with the queue's next submission,
whichever thread makes it.

The conversation's 12,693 written tokens, at up to 14,639 positions (four runs in turn in one sitting, twice):

| the list | tok/s |
|---|---|
| 65,536 | 212.94, 212.67; 212.49, 210.30 |
| 32,768 and 4,096 the context holds | 215.39, 214.33 (before and after the first two) |
| 65,536 and 4,096 | 213.64, 213.39 (between the last two) |

The session of Claude Code from its 60,000th token on: 32,709 tokens written at 60,000 to 103,003 positions (seven
runs in one sitting, in the order 1 to 7; then five in a second, a to e), its 25 reads of 12,506 tokens at 904 to
932 tok/s in every run:

| the list | tok/s (the run's place) | experts in VRAM | drafting, ms a pass of four | tokens the list took |
|---|---|---|---|---|
| 65,536 | 175.82 (1), 176.80 (4), 176.78 (7) | 5,993 | 1.85, 1.87, 1.87 | |
| 65,536 and 4,096 the context holds | 179.33 (6) | 5,991 | 1.91 | 391 |
| 32,768 and 4,096 | 179.87 (2), 180.98 (3); 180.87 (b), 181.28 (c) | 6,013 | 1.67 to 1.69 | 1,103 |
| 16,384 and 4,096 | 181.52 (5); 182.09 (a), 180.37 (d) | 6,024 | 1.54 to 1.57 | 1,890 |
| 8,192 and 4,096 | ; 180.94 (e) | | 1.47 | 2,707 |

So with the context's tokens, by the list's first tokens:

| | 65,536 | 32,768 | 16,384 |
|---|---|---|---|
| the code reply | +1.4% | +1.5% | -0.3% |
| the short conversation | +1.0% | +1.0% | |
| the long session, deep in its context | +1.6% | +2.4% | +2.8% |

Deep in a long context the lists of 8,192, 16,384 and 32,768 are one within the runs' spread (180.94; 181.33 over
three runs; 180.75 over four); on the code reply, whose context is 1,354 tokens of prompt, a list under 32,768 loses
more in drafts than its rows give (`docs/negative-results.md`, "The head's list cut to its first 16,384 tokens"). So
32,768: it reads 33 MB less a step than the list of 65,536 and leaves VRAM as much.

**In a session in the app** (2026-12-16; UD-IQ4_XS at a context of 262,144, `KEYHOLE_HEAD_SEEN=4096` beside the list
of 65,536, the effort high; `lab/logdepth.py`): 103 requests wrote 83,398 tokens at 194.5 tok/s with the context from
40,000 to 164,000 positions and read 81,260 at 1,200 tok/s, and nothing failed. Against the session of 2026-12-14 on
the same file without the switch (another task; its load kept 5,994 experts in VRAM, this one 5,790), by kind and
depth: calls 223.4 tok/s for 230.1 from 40,960 to 81,920 positions and 220.5 for 219.2 from 81,920 to 136,000;
thinking 167.6 for 156.4 and 162.5 for 157.7. Two tasks and two loads differ by more than the texts written again
say the list gives, so a session neither shows the gain nor speaks against it.

**Less than the bytes promise.** Over 36,897 rows the output product alone takes some 0.07 ms less than over 65,569,
0.28 ms for a pass of four's four steps; its drafting took 0.18 ms less. Where the rest goes was not found.

**The launchers' default since 2026-12-16**, for the exact words of the files in 4 to 6 bits: `chat.sh` and the app's
launch table set `KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096` (`KEYHOLE_HEAD_SEEN=0`, which the app's "Further
switches" take, keeps the list of 65,536 alone, as before). The engine alone has the switch off, so the gates'
commands run as they did. The 8-bit words and the never-waiting word keep the list of 65,536: the head's 8-bit file
and that mode were not run with it.

**Not checked:** a free-running drawn reply; Flash-Next's head and the head's 8-bit file with the switch; never
waiting; a context past 103,003 positions; a list that shortens as the context grows; why the drafting falls by less
than the bytes; the two lists side by side at the app's context of 262,144 (the long session's runs above are at a
context of 131,072 with keys in 32 bits; at 262,144 with 16-bit keys and the old ones in RAM, where VRAM holds more
experts at those positions, the same text was written at 195.01 and 193.91 tok/s with the launchers' default, and the
list of 65,536 was not run there). The renewal was run with a room of 64 on the conversation
(`KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=64`): the context's tokens left the list 7 times, it took 480 in all, and
the same 12,693 tokens were written (210.50 tok/s).

**Found on the way and not mended: the head's gate.** `engine mtp` on the 8-bit file ("The gate") no longer prints
its recorded line, on release 0.1.14's engine as on this build. Its reference (`mtp-check-prose.bin`, made on
2026-12-04) is of the head before unsloth's of 2026-12-07: 86 of 94 first drafts are the reference's. And the command
ends on a copy of every position's raw keys of the head, which have been a ring since 2026-12-09 (`KEYHOLE_HEAD_RING`),
past the end of their buffer. With `KEYHOLE_HEAD_RING=0` it ends: the ten as the GPU finds them are the CPU's at 282
of 282 steps, and the head's cache hashes to `00caf0a913fff221` filled by the chains and filled in runs of 8, the same
bits (`eed15236e4922751` was the head's before). The gate wants its reference made again from the head's file of
today (`lab/qwen4_mtp.py check`) and its command the ring off, or its last part the ring's own keys.

## A longer context deep in a conversation, and what more experts in VRAM give there (2026-12-17)

The reply that copies its context ("What a session's calls cost deep in a context", above: the same `deep.bin` and
`copy8.save`, 85,354 positions, 2,000 tokens written), as the app starts each file today, one run a rig job, one
sitting:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 \
  $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin deep.bin --tokens 0 --ctx 524288 --ram-gb 21 --batch 1024 --head $HEAD4Q --draft 8 --follow copy8.save
# the other rows: KEYHOLE_SPARE_GB=0.24, --ctx 262144; UD-Q5_K_M: its file, --ctx 262144 --ram-gb 20
```

| file, context, VRAM left free | experts in VRAM past 81,920 positions | RAM's share of the picks | written, tok/s | the GPU waiting for the CPU's sums, ms a token | a pass of 8, ms |
|---|---|---|---|---|---|
| UD-IQ4_XS, 524,288, 0.6 GB (three runs) | 4,231, 4,218, 4,214 | 12.8, 12.9, 13.0% | 240.26, 248.21, 248.51 | 0.62, 0.55, 0.55 | 30.6, 29.7, 29.6 |
| UD-IQ4_XS, 524,288, 0.24 GB | 4,452 | 11.6% | 253.85 | 0.48 | 29.2 |
| UD-IQ4_XS, 262,144, 0.6 GB | 4,962 | 9.1% | 277.50 | 0.24 | 26.6 |
| UD-IQ4_XS, 262,144, 0.24 GB | 5,167 | 8.3% | 277.44 | 0.28 | 26.5 |
| UD-Q5_K_M, 262,144, 0.6 GB | 3,545 | 17.4% | 195.62 | 1.24 | 37.8 |
| UD-Q5_K_M, 262,144, 0.24 GB | 3,709 | 16.2% | 199.41 | 1.13 | 36.8 |

- **A context of 524,288 writes 12% slower than one of 262,144 at the same depth**, 248 tok/s for 277.5 on UD-IQ4_XS
  85,354 positions deep. The drafting head's keys and values, the indexer's pooled keys and the rotary table are made
  for the whole context at the load, 0.97 GB more at 524,288, and VRAM then holds 731 experts fewer once the
  context has passed 81,920 positions. Who never fills 262,144 tokens writes faster with that context.
- **Past some 5,000 experts in VRAM this reply gains nothing more** on UD-IQ4_XS (277.44 with 205 more than
  4,962); from 4,231 to 4,452 it gained 2.2% over the two later base runs.
- **UD-Q5_K_M at 262,144**: 164 experts more, 1.9%.
- **At a context of 32,768 there is nothing to gain**: UD-IQ4_XS has 6,424 experts in VRAM, RAM serves 3.5% of the
  code reply's picks and the GPU waits 0.11 ms a token for the CPU (the code reply written again as kept,
  `--ram-gb 16`); with 216 more, 3.2% and 0.13.
- The sitting's first run wrote 240.26 where the next two of the same command wrote 248.21 and 248.51: one run of
  this reply decides nothing under 3%.

**What it says about idle VRAM.** While a reply is written the drafting head's keys and values past the context's end
hold nothing (899 MB at 85,354 positions of 524,288, the room of 527 experts of UD-IQ4_XS), and nor do the batch's
rows past a written run's eight positions (some 395 more). `KEYHOLE_HEAD_ROOM` gives the first to whole layers and
gains nothing ("The drafting head's keys and values as homes of experts", above); spread over every layer, as the
shorter context spreads the same room, this table says 12% at 524,288 and little at 262,144 on UD-IQ4_XS. That needs
a layer's experts in a second home, read by one more binding in the two expert kernels of a written run: built and
measured in the next section, and not kept.

## A second home for experts on the drafting head's idle keys and values (2026-12-17): built, measured, not kept

What the section above ends on, built behind `KEYHOLE_SECOND_HOME=1` in a build that was not kept. The drafting head's
keys and its values lay on one block of VRAM, and the block whole was a fifth binding of every layer's two expert
kernels of a written run. An expert of any layer could lie in a slot of it past the head's reach: its layer's table
named that slot with bit 31 set, and the kernels' decode read each word through a function that picks the buffer, so
the same bits came from either home (a test over four pairs of packings, both orders of the grid and mixed picks). At
a context of 524,288 it had 628 slots of UD-IQ4_XS at the load and 526 at 85,354 positions. It held what a step's
moves took out of the layers' own homes: each expert that left was copied into it inside VRAM by the copy engine,
before the one that came filled its slot, in place of the expert there that was picked least. RAM took the leaver back
as before, so each expert there was a copy. A prompt's piece ran without it, since its kernels by expert read one
home, and the first token written after a piece had it back, its free slots filled from RAM. A check read every
expert of it back from VRAM and compared it with what RAM packs of it: the same bytes in 522 of 522 and in 520 of 520,
twice in a reply of 2,000 tokens.

A recorded coding session's requests, read and written again from position 80,000 on as the app starts UD-IQ4_XS
(`KEYHOLE_READS`, [qwen-read.md](qwen-read.md), "A session's reads after its replies"): 19 reads of 6,591
tokens and 19 replies of 20,039, between positions 80,000 and 103,003; one run a rig job of 300 s, one sitting.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 \
KEYHOLE_READS=@$C/qwen-hot/cc-engine-kinds.bin KEYHOLE_READS_WRITE=1 KEYHOLE_READS_FROM=80000 \
  $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin $C/qwen-hot/cc-engine.bin --tokens 2 --ctx 524288 --ram-gb 21 --batch 1024 --head $HEAD4Q --draft 8
# the other rows: --ctx 262144; KEYHOLE_SECOND_HOME=1, and with it KEYHOLE_SECOND_PROMOTE=0
```

| build and context | written, tok/s | the reads, s (less their waits for the n-gram rows' reads from the drive) | both, s | a written token's layers, ms | of them the GPU waiting for the CPU's sums |
|---|---|---|---|---|---|
| main, 524,288: the sitting's first run and its last | 189.16, 187.16 | 6.85 (6.84), 7.54 (7.30) | 112.8, 114.6 | 4.09, 4.10 | 0.47, 0.53 |
| main, 262,144 | 200.28 | 6.71 (6.69) | 106.8 | 3.86 | 0.26 |
| the second home, 524,288, its experts coming into the layers' own homes as their picks say | 191.92 | 7.15 (6.88) | 111.6 | 3.99 | 0.32 |
| the second home, 524,288, its experts staying in it | 192.98 | 7.65 (7.64) | 111.5 | 3.98 | 0.35 |

- **The shorter context is worth 5.9% of this session's writing** (200.28 tok/s for 189.16; 7.0% over the last run)
  and some 2% of its reading: 5.3% of its time. The reply that copies its context said 12% (the section above): it
  writes 7.0 tokens a pass, this session 3.4, and what a pass costs wherever the experts are is then the larger part
  of a token (the layers up to their picks 2.39 ms of a token's 5.29 here, 1.50 of 4.02 there).
- **The second home wrote 1.5 to 3.1% faster** (191.92 and 192.98 against 189.16 and 187.16), and the session took 1.1
  to 2.7% less time. The two runs of main differ by 1.1% in the writing and by 6.7% in the reads, so no more than that
  is said. Of a written token's layers it took 0.10 ms where the shorter context took 0.23.
- **Why so little.** It has 526 slots where the shorter context gives the layers' own homes 731, and those serve a
  prompt's pieces too. A piece cannot read it, which leaves two ways, and both were run. Where the moves take its
  experts for RAM's, the layers' own homes hold what they hold without it (the reads' first pieces had 477 pairs a
  layer on the GPU for main's 476, and 1,000 for 998) and the reads cost what they cost; but then it holds only what
  those homes just put out, and 2.2% of the written picks were computed from it. Where its experts stay in it, 17.0%
  of the written picks were, but the layers' own homes then hold colder experts: the reads' first pieces had 424
  pairs a layer on the GPU for 476 and 880 for 998, and the reads took 7.64 s for main's 6.84 and 7.30. And it has
  costs of its own: the down kernel took 14.0 us a layer's 8 picks for 12.4 with the fifth binding (gate and up 27.4
  either way; `kbench kqstep`), and planning the copies 0.02 ms a token.
- **The reply that copies its context** (the section above, 2,000 tokens at 85,354): 248.51 tok/s on main; 244.75
  where its experts come into the layers' own homes (RAM's share of the picks 11.1% for 13.0%: a trade of an expert it
  holds is the mover's work for no pick gained); 253.71 where they stay (10.7%); 256.91 in a first form that also
  brought RAM's most picked experts into it every 16 passes (9.8%).
- **A first form of the kernels** wrote the decode's loop twice, once a home, under a branch: the driver then asked
  for one copy's loads one at a time, and a layer's gate and up took 35.1 us for 27.4, its down 16.5 for 12.4. One
  loop whose loads go through a function that picks the buffer cost the gate and up nothing.
- **Not tried**: a piece's kernels reading it; the batch's rows past a written run's eight positions as some 395
  more slots, emptied by every piece; a form of the kernels for a down of 16 units a row (UD-Q5_K_M's Q6_K) and for
  the other cards' shapes. At a context of 262,144 the head's idle keys are 210 slots at this depth.
- **Not kept.** Whoever does not need more than 262,144 tokens gets more than all of it by choosing that context
  ([docs/modes.md](../docs/modes.md), "Context: how much it holds, and what that costs").

## A written pass, on the CPU, on the GPU and in the app's window (2026-12-22)

UD-IQ4_XS as the app starts it at a context of 262,144 with 14 GB of RAM for experts. A pass of the model there spent
an eighth of its time neither drafting nor in its layers nor in its output. This section says what that was, and what
changed: a pass's commands are recorded once and played again (off since: in long chats it had the GPU reset, below), a
drawn token is chosen from the few logits the GPU sends, the server writes once a pass, the kernels up to the picks are
faster, layers that share a buffer of VRAM trade experts with each other, and the app's page draws less on the card that
computes. Every kernel's bits are as they
were; which experts VRAM holds is not, and with it a near tie's token may be.

```
export KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
  KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_KV16=1 KEYHOLE_KVRAM=1
$E run $MUX $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 2000 --ctx 262144 --ram-gb 14 --head $HEAD4Q --draft 8       # the most likely tokens
#   drawn: --temperature 1 --top-p 0.95 --top-k 20 --seed 1; deep: --vram-gb 8.6; the README's row: --tokens 3000 --ctx 32768 --ram-gb 16
# served: $E serve at the same settings (KEYHOLE_SAMPLING=model), six general questions with four seeds, thinking on, 800 tokens a reply
```

**In short.** "Before" is the engine of 2026-12-22 without these changes; it writes as 0.1.23's does. "After" is with all
of them, the recorded commands too, which are off since. The runs of a row are one rig job, in the order before, after,
after, before:

| | before, tok/s | after, tok/s | | tokens a pass, before and after | ms a pass at the same passes, before and after | |
|---|---|---|---|---|---|---|
| twenty-four drawn replies served, each side | 184.19 | 199.19 | +8.1% | 2.20, 2.21 | 11.94, 10.97 | **+8.9%** |
| 1,500 most likely tokens with `--vram-gb 8.6`, as many experts as a context of 150,000 leaves VRAM | 226.95, 233.00 | 247.86, 247.01 | +7.6% | 4.12, 4.12 | 17.91, 16.63 | **+7.7%** |
| 3,000 at a context of 32,768 with `--ram-gb 16` | 297.46, 291.97 | 310.65, 309.08 | +5.1% | 4.65, 4.67 | 15.78, 15.03 | **+5.0%** |
| 2,000 at the app's settings | 262.88, 251.08 | 338.04, 354.36 | another text | 4.25, 5.39 | 17.03, 15.26 | **+11.7%** |
| UD-Q5_K_M, 1,500 at the app's settings | 180.19, 177.43 | 227.49, 228.16 | another text | 4.10, 5.50 | 24.49, 21.98 | **+11.4%** |

Another number of experts in VRAM lets a near tie fall the other way ("The bits", below), in the fourth and fifth row
at a function's name, and the text after it is another. There tok/s says as much of how well a text drafts as of the
engine. So the last columns weigh each side's ms a pass, by the positions it checked, with the passes of both sides
together. Every run starts with a RAM that takes each expert from the drive at its first use, which adds to all of
them, most to UD-Q5_K_M's.

**Release 0.1.24's engine, which has the recorded commands off, against release 0.1.23's**, in one sitting
([vs-llamacpp.md](vs-llamacpp.md), "Keyhole 0.1.24"): twenty-four drawn replies served 197.39 tok/s for 189.84 (+4.0%; at
the same passes 11.07 ms a pass for 11.57, +4.6%), and the code reply of 3,000 tokens at a context of 32,768 290.96 and
289.01 for 283.81 and 283.12 (+2.3%).

In the app, by its *Measure this PC* (UD-IQ4_XS, a context of 32,768, the window open; one run each but for "before", 4.20
to 4.22 tokens a pass; release 0.1.22, whose engine is 0.1.23's, on 2026-12-21, the others on 2026-12-22):

| | release 0.1.22 | before | with the recorded commands | as it is now |
|---|---|---|---|---|
| the code reply of 3,000 tokens, tok/s | 267.7 | 257.3, 261.6 | 287.2 | 282.3 |
| the code prompt of 1,354 tokens, tok/s | 883 | 1,028, 1,001 | 959 | 1,001 |
| 1,200 tokens in pieces of 300, tok/s | 1,044 | 1,401, 1,426 | 1,480 | 1,491 |
| 16,384 tokens, tok/s | 1,873 | 1,950, 1,916 | 2,037 | 2,030 |
| experts in VRAM | 6,592 | 6,472, 6,429 | 6,546 | 6,429 |

### Where a pass's time went

The log of a conversation in the app, `KEYHOLE_TIMES`' last account of 49,728 tokens written in 15,123 passes: 195.4
tok/s, 3.29 tokens and 16.83 ms a pass. ms a pass, by the positions it checked:

| positions | share of the time | tokens | all | drafting | up to the picks | experts | the GPU waiting for the CPU's sums | the output |
|---|---|---|---|---|---|---|---|---|
| 1 | 6.3% | 1.00 | 10.40 | 0.31 | 5.71 | 1.90 | 0.66 | 0.83 |
| 2 | 13.9% | 1.61 | 12.20 | 0.51 | 6.17 | 2.53 | 0.93 | 0.84 |
| 3 | 11.4% | 2.29 | 14.30 | 0.79 | 7.02 | 3.07 | 1.09 | 0.93 |
| 4 | 33.0% | 3.24 | 16.50 | 0.93 | 7.60 | 3.62 | 1.53 | 0.95 |
| 8 | 24.3% | 6.96 | 27.00 | 1.52 | 9.75 | 6.10 | 4.16 | 1.05 |
| all | | 3.29 | 16.83 | 0.88 | 7.49 | 3.65 | 1.78 | 0.94 |

2.09 ms a pass (12.4%) are in none of these columns. Two parts of it could go: choosing the tokens took 0.295 ms, and
`KEYHOLE_TIMES`' own account of the drafts, which the app always has the engine keep, 0.463 ms. The same engine's
kernels were also slower there than in `run` after a prompt of 100,000 tokens: 5.71, 7.60 and 9.75 ms up to the picks
at 1, 4 and 8 positions for 5.30, 6.99 and 8.83. The window's drawing, below, is part of that; the rest was not found.

After the changes, 3,000 most likely tokens at a context of 32,768 with `--ram-gb 16` written by both engines, two
runs each: ms a pass by the positions it checked, before and after:

| positions | share of the time | all | drafting | up to the picks | experts | the GPU waiting for the CPU's sums | the output | the CPU encoding |
|---|---|---|---|---|---|---|---|---|
| 1 | 2% | 10.05, 9.85 | 0.77, 0.82 | 4.77, 4.47 | 1.81, 1.85 | 1.04, 1.01 | 0.79, 0.78 | 1.01, 0.56 |
| 2 | 4% | 11.45, 11.30 | 0.56, 0.61 | 5.05, 4.61 | 2.33, 2.41 | 1.36, 1.56 | 0.82, 0.81 | 0.37, 0.17 |
| 4 | 29% | 14.05, 13.25 | 1.00, 1.08 | 6.22, 5.34 | 3.48, 3.62 | 1.33, 1.42 | 0.92, 0.93 | 2.69, 0.10 |
| 8 | 35% | 18.65, 17.85 | 1.68, 1.69 | 7.56, 6.71 | 6.29, 6.54 | 1.10, 1.15 | 0.98, 0.98 | 2.67, 0.13 |
| all | 100% | 15.77, 15.04 | 1.34, 1.42 | 6.67, 5.85 | 4.46, 4.64 | 1.32, 1.34 | 0.94, 0.95 | 2.40, 0.15 |

### A pass's commands recorded once and played again

A run of the model is 825 kernels and copies here. wgpu's command buffers serve one submission, so the engine recorded
them anew for every pass: for runs of 1 to 3 positions ahead of time on a thread of its own, for longer ones while
they ran, in six submissions. But the commands are the same for every run of a length: what changes from run to run,
the kernels read from buffers.

Now the engine records each kind of run once, into a command buffer of its own (a secondary one, which stays valid
after a submission), and a pass submits one small command buffer of wgpu's that runs it (`engine/src/reel.rs`,
`engine/src/qwen4/reels.rs`). wgpu's submission still brings its pending writes first and knows when the work is done.
wgpu 24 gives no raw handle of a pipeline, a bind group or a buffer. The engine makes the Vulkan device itself, so
eight of the device's functions are wrapped: each calls the driver's and notes what it was given. No kernel is
compiled twice. A barrier comes only before a kernel or copy that uses what one since the last barrier wrote, or
writes what one read. The first run of each kind goes through wgpu, so that wgpu has seen every buffer used; the
second is the one recorded, in 2.5 to 3.8 ms, once.

It is off unless `KEYHOLE_RAW_RUNS=1`. With it every run of 1 to 8 positions goes so, with the cache's warm-up and the
old keys in RAM (`KEYHOLE_KVRAM`) too. Runs in halves, those longer than a part of that cache, and runs with
`KEYHOLE_JOBS`, `KEYHOLE_SCORES` or `KEYHOLE_TRACE` go through wgpu as before.

**Why it is off.** It was on for a day on AMD's cards under Windows, and in no release. In a chat in the app that had
passed 81,920 positions, where the cache of old keys comes into use, the driver then reset the GPU ("a GPU engine
stopped answering", Windows' LiveKernelEvent 141) in each of three sessions, 2,503, 1,197 and 2,824 tokens after that
point: some 990, 400 and 970 passes. The same chat with `KEYHOLE_RAW_RUNS=0` went on for 117,963 tokens in 34,387 passes,
up to 247,331 positions, without one. A long chat made from this repository's documents (121,992 tokens, then one long
reply, `serve` at the app's settings) died the same way after 4,702 passes, in an engine built to have the GPU set an
event before and after each command: it had done 1,010 of the pass's 1,121 commands, had begun the next, the product
of layer 36's router, and never reached the one after it. That product is a plain one, which short chats run as well,
and nothing else of the pass was under way. In short chats none was seen: some 3,070 passes of the first session before
it passed 81,920 positions, and 17,940 tokens in one reply after a prompt of 1,095.

The card's memory was not short: counted once a second through the third session it stayed at 15.39 GB for the engine
and 2.0 for the other programs. What stops the GPU was not found. Not tried: a barrier before every kernel
(`KEYHOLE_RAW_BARRIERS=every`), no warm-up beside the experts (`KEYHOLE_WARM_BESIDE=0`), and primary command buffers in
place of secondary ones.

The same text on both sides, with the same memory (`KEYHOLE_POOLS=110`), drawn, one rig job a row:

| | as before, tok/s | recorded once, tok/s | the means |
|---|---|---|---|
| 1,500 tokens, in the order 0 1 1 0 0 1 1 0 | 216.27, 212.20, 206.76, 205.34 | 217.55, 218.57, 215.11, 211.55 | +2.6% |
| 1,300 tokens, in the order 1 0 0 1 | 224.78, 209.52 | 225.63, 219.07 | +2.4% |

Equal runs spread by up to 7% within a job, and the PC slowed over the first job. Of a pass of four positions (500
most likely tokens, one run each) the layers up to their picks took 5.88 ms for 6.19 and the CPU's encoding 0.16 ms
for 3.10.

After a prompt of 100,000 tokens, with the cache of old keys in use, the same 600 drawn tokens were written at 168.14
tok/s for 162.38, a pass in 12.15 ms for 12.56 (one run each). Flash-Next's gate is right with its runs recorded
(`16771c64595339a2`, a token at a time and in batches of 8), and 200 of its tokens were written never waiting without
an error. `engine tune`'s verdict, which changes a load's kernels from run to run, drops the recordings at each change
(413 made in one verdict): the same tokens under both sets of shapes, and the same verdict as without the recordings.

**The memory.** The load makes 110 of wgpu's encoders ahead of time for what a session takes; with the recorded commands
30 are enough, and what the others took holds 97 more experts in VRAM (5,916 for 5,818 at this load). Those gained nothing measurable at this
short context (the same 1,300 tokens written by both, 20.14 ms a pass for 20.07). Over a served session (reads of
31,227 and 75,228 tokens, a reply of 1,500, a new conversation; `lab/vramgrow.py` at the app's settings) the engine's
VRAM grew by 44 MB after the load, for 37 before.

**The cache's warm-up in every pass.** With `KEYHOLE_WARM=share` one kernel reads the next layer's weights into the
card's cache while the GPU waits for the CPU, but only once the CPU computes a fifth of the picks. Below that two
layers in three do not wait, and the read, behind the layer's VRAM experts, became a wait of its own. A run that plays
recorded commands has the read beside those experts (`KEYHOLE_WARM_BESIDE=0`: none there, as before). The same
3,600 tokens written by all (5,047 experts in VRAM, 5.7% of the picks the CPU's), two jobs:

| | tok/s | ms a pass | up to the picks | experts | waiting for the CPU |
|---|---|---|---|---|---|
| no warm-up, as before | 171.42, 171.95 | 13.62 | 5.71 | 2.88 | 1.17 |
| the read behind the experts (`KEYHOLE_WARM_SHARE=0`) | 170.47, 170.35 | 13.72 | 5.35 | 2.87 | 1.62 |
| no warm-up, the second job | 171.74, 172.44 | 13.58 | 5.71 | 2.87 | 1.16 |
| the read beside them | 173.64, 172.97 | 13.46 | 5.42 | 2.96 | 1.26 |

+0.7%. The code prompt's drawn reply of 1,300 tokens said +2.1% on the means of three runs each, which overlap
(177.85, 181.34 and 182.32 tok/s for 178.28, 177.03 and 175.07).

### The end of a pass on the CPU

- **The draw.** The GPU sends the few logits a pick needs (`KEYHOLE_FEW`), but a drawn token, and the account of the
  drafts, still went through the vocabulary's 248,320 places. Both take the few now (`sampling::Row`,
  `Sampler::pick_row`): the same token by the same number, which a unit test holds against the whole vocabulary.
- **The server.** Each token had a write of its own and three calls on its socket, one of them to see whether the
  client is still there. A pass's tokens now go in one write before the next pass, with one look at the client
  (`http::Outbox`).

1,500 drawn tokens by `run`, in the order before, after, after, before in one rig job: 208.35 and 211.73 tok/s for
207.23 and 204.34 (+2.1%, the same text and as many experts in VRAM). Served to a plain client at short contexts,
choosing the tokens took 0.022 ms a pass and the account 0.010 (4,512 passes of 11.79 ms). The account alone had cost
0.8% of a drawn reply: 220.58 and 220.38 tok/s with `KEYHOLE_TIMES=1`, 222.42 and 222.23 without.

### The kernels up to the picks

`KEYHOLE_JOBS=1` with `KEYHOLE_TIMES=1` times every kernel of a written run. At the app's settings it had printed
zeros, since it left out every layer once the old keys were in RAM; it works there now, and prints beside each product
what its weights take at 540 GB/s. The largest parts of a pass of four positions, ms, before the changes below (1,200
tokens after the code prompt; and, with the first of them already, 600 after 100,000 tokens):

| | its weights' bytes | at 1,354 to 2,554 tokens | at 100,000 |
|---|---|---|---|
| the linear layers' input, Q5_K and Q8_0 | 0.96 | 1.41 | 1.27 |
| the mixers' down products | 0.34 | 0.75 | 0.78 |
| the mixers' up products, low-rank step and output | 0.26 | 0.67 | 0.67 |
| the token mixers' output, Q8_0 | 0.66 | 0.67 | 0.68 |
| the delta rule | | 0.53 | 0.52 |
| the attention's scores and classes | | 0.42 | 0.52 |
| the router's picks | | 0.31 | 0.33 |
| the indexer's scores and choice | | 0.21 | 0.64 |
| all of them | | 6.43 | 6.98 |

(Each kernel is in a compute pass of its own there, which adds a little to each.)

All five changes together, ms on the GPU's clock up to the picks, the two runs of each engine (800 drawn tokens after
the code prompt, the same text in all four, in the order before, after, after, before in one rig job), and one run
each after a prompt of 100,000 tokens (300 written):

| positions | before | after | at 100,000, before | after |
|---|---|---|---|---|
| 1 | 4.74, 4.74 | 4.73, 4.71 | 5.30 | 5.26 |
| 2 | 5.07, 5.06 | 4.89, 4.88 | 5.71 | 5.47 |
| 3 | 5.81, 5.81 | 5.40, 5.38 | 6.47 | 5.99 |
| 4 | 6.22, 6.23 | 5.77, 5.75 | 7.00 | 6.43 |
| 6 | 6.95, 6.94 | 6.30, 6.24 | | |
| 8 | 7.57, 7.54 | 6.87, 6.90 | 8.77 | 7.71 |

tok/s did not resolve it: 217.17 and 209.24 for 208.24 and 209.00. A prompt's piece of 1,354 tokens took 8.3 ms a
layer up to its picks for 8.9, and the 100,000 tokens were read at 2,149.78 tok/s for 2,055.25, one run each.

**The linear layers' input matrix, turned** (`KEYHOLE_TURN=0`: the file's order). In the form that reads each input
once for a subgroup (`kquant_many.rs`) 64 threads take a unit of weights each from 64 rows, which lie 1,408 bytes
apart in the file's order: every load touched 64 cache lines and used 16 bytes of each. Turned, the same units of 64
rows lie side by side, and a load reads eight whole lines. The same weights and sums in the same order, so the same
bits, and no second copy in VRAM: every kernel of that matrix finds its words by the turned formula. It is on for
`attn_qkv_gate` in Q5_K (UD-IQ4_XS) on RDNA3's cards. `kbench writes $MUX 7 only=q5k:12288x2048 all`, us a layer, read
cold:

| positions | before | turned | that form in the file's order |
|---|---|---|---|
| 1 | 34.5 | 35.8 | 78.4 |
| 2 | 37.4 | 37.8 | 57.8 |
| 4 | 44.5 | 38.5 | 44.3 |
| 6 | 50.6 | 41.3 | 74.4 |
| 8 | 50.7 | 45.2 | 77.6 |

**The indexer's scores by a thread a block** (`KEYHOLE_SHORT_SCORES=0`, `KEYHOLE_STEP_SCORES=0`: as before). Deep in a
context the indexer's scores were the largest part of the way to the picks. Their kernel read keys and queries out of
workgroup memory for every multiply-add, and the keys once for every four positions. The form of a prompt's long
pieces, where a thread holds its block's key, now serves a written pass, one position a workgroup. us a layer after
100,000 tokens, where the keys' bytes alone take 23.7:

| positions | 1 | 2 | 3 | 4 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| before | 31.5 | 37.3 | 43.0 | 49.2 | 71.4 | 80.1 | 93.9 |
| after | 29.9 | 29.7 | 32.0 | 31.0 | 31.1 | 30.6 | 31.4 |

No word differs at five depths from 4,096 to 261,120 positions (`KBENCH_LONG=p1 kbench indexerlong 1 7`, and with p2,
p4 and p8).

**The attention's sums with their loads asked for up front** (the shape `class=1a16e` of `KEYHOLE_STEP_SHAPES`, in
AMD's set). A class of the attention's scores loaded its scores, took their maximum over six barriers, loaded them
again a round at a time, and asked for its first value only then. All of these loads and the first 16 values are asked
for at the start now. With 16-bit keys (`KBENCH_KV16=1 kbench writes $MUX 7 only=class all`) 20.4, 20.9 and 22.3 us a
layer at 1, 4 and 8 positions for 22.2, 22.2 and 25.3.

**Two kernels at once.** An attention layer's input product runs beside its indexer's choice, since neither reads what
the other writes (`KEYHOLE_BESIDE=0`): priced at 0.12 to 0.15 ms a pass, it gave 0 to 0.1. And the first 2 MiB of a
token mixer's input matrix are read into the card's cache beside the mixer's up product before it
(`KEYHOLE_FETCH_IN=0`): 5.75 ms up to the picks for 5.84 at four positions, 6.87 for 6.94 at eight.

### Which experts trade places

Where RAM holds every expert VRAM lacks, a written token's moves arrive two passes later. There the two layers whose
experts share a buffer of VRAM trade with each other now: the expert that comes takes the place of the least used of
both (`engine/src/qwen4/moves.rs`, `Rule`; `KEYHOLE_TRADES=own`: each layer by itself, as before). Before, a layer
kept for good the number of experts that the load's warm-up text gave it. A slot serves either layer, so no kernel and
no binding changes, and the counts, the margin and the number of moves are as they were. The choice costs the main
thread less: planning took 0.067 ms a pass for 0.116, one run each on one text.

A second rule stays behind a switch, `KEYHOLE_TRADES=back`. It counts the positions a pass takes back too, since the
CPU computes their experts all the same; a use fades to half in 64 tokens for 32; one that comes must lead by 4 uses
for 2; and up to 16 a position and 2 a layer may move for 8 and 1. It moves a third to a half fewer experts for about
as many picks served from VRAM.

Both came from replays, on recordings that `run --passes` makes of every pass's picks and moves: on UD-IQ4_XS three
spans that a coding client's sessions wrote, each after its own context, a text of six parts on other subjects, and a
drawn reply to a document of 5,000 tokens; and the three on UD-Q5_K_M of "Counting an expert once a pass", above.
Against each layer by itself: the RAM experts the CPU computes a token, the GPU's wait for them by a model of its
prices, and the moves a token:

| rule | after 57,788 tokens | after 8,836 | after 15,068 | six subjects | document |
|---|---|---|---|---|---|
| each layer by itself, moves | 2.12 | 2.95 | 2.51 | 3.30 | 1.89 |
| **the default** | -0.5%, -1.2%, 2.09 | -4.8%, -8.9%, 2.81 | -1.8%, -3.0%, 2.45 | 0.0%, -0.3%, 3.28 | -2.2%, -4.3%, 1.83 |
| the same, the positions taken back counted | -6.1%, -9.0%, 2.78 | -6.6%, -11.4%, 3.11 | -8.1%, -11.1%, 3.07 | -9.3%, -11.9%, 4.03 | -5.5%, -8.6%, 2.37 |
| `back` | +2.7%, +1.9%, 1.34 | +4.7%, +2.9%, 1.56 | +0.6%, -1.4%, 1.69 | +0.5%, -1.5%, 2.52 | -0.5%, -2.9%, 0.94 |

| UD-Q5_K_M | chat | chat, `--vram-gb 8` | code |
|---|---|---|---|
| each layer by itself, moves | 4.00 | 4.33 | 3.34 |
| **the default**: RAM experts, moves | -2.5%, 3.92 | -14.1%, 4.00 | -9.2%, 3.00 |
| `back` | -1.8%, -3.2%, 2.41 | -16.5%, -22.7%, 2.82 | -8.3%, -14.3%, 1.33 |

**In tok/s the default shows nothing.** The runs, tok/s, a job a row, the texts written by both but for the first
(`--follow`); one run repeated gave 173.8 to 177.8:

| text, experts in VRAM | each layer by itself | the default | RAM's share of the picks |
|---|---|---|---|
| the code prompt's 3,000 most likely tokens, 5,047 | 258.39, 260.96 | 260.11, 257.83 | 6.9%, 6.6% |
| six subjects, 5,047 | 138.56 | 139.38, 139.58 | 7.4%, 7.4% |
| the same, another job | 144.98 | 146.77 | 7.4%, 7.4% |
| the span after 15,068 tokens, 5,047 | 174.08 | 175.40 | 5.7%, 5.6% |
| the same, 4,554 | 163.21 | 163.02 | 7.2%, 7.0% |

| text, experts in VRAM | each layer by itself | `back` | moves |
|---|---|---|---|
| the span after 15,068 tokens, 4,554 | 166.03 | 168.70, 170.76 | 11,094, 7,496 |
| the same, 5,047 | 177.78 | 175.89 | 9,022, 6,109 |
| the span after 57,788 tokens, 5,511 | 186.44 | 183.67 | 7,644, 4,859 |
| the same, the other order | 188.24 | 187.87 | 7,644, 4,823 |

The default's rows differ from the rule before by no more than equal runs do. It was kept for three other reasons: in
the replays it left the CPU no more RAM experts and made no more moves on any of the eight recordings (the GPU's wait
0.3 to 8.9% less on the five of UD-IQ4_XS), planning costs less, and the rewriting mended the fault below. (A ninth
recording, 700 drawn tokens of the code prompt, replayed with moves that arrive at once, was left 1.6% more experts
for 5% fewer moves.) `back` gained with as many experts in VRAM as a full context leaves (`--vram-gb 7.76`) and lost
with as many as the load gives, so it is a switch. Its numbers were picked on the replays among some forty settings,
and three were run.

**Why not simply fewer RAM experts.** With the positions taken back counted and up to 16 moves a position, 11,925
moves for 9,022, the GPU's wait fell by 0.2 ms a pass, as the replay said, and the pass took as long as before. Over
11 runs of one text the rest of a pass grew by some 0.09 ms for each move in it, read off noisy runs: planned on the
main thread, packed by the pool, and copied both ways over the card's link while the head drafts. (No moves at all is
worse: the CPU then computes 28% of the picks, and a pass takes 15.5 ms for 13.4.)

**A fault mended on the way.** Where the moves are made at once (Flash-Next, the 8-bit file, a small RAM), an expert
that came at one position of a pass and left again at a later one would have gone back into RAM with the bytes of the
expert it had replaced. It takes a layer whose every expert in VRAM is used more than the one that just came, and was
not seen in a run. None that came in a call leaves in it now.

### The processor's cache

A layer's likely RAM experts, named by the next layer's router one layer early, were read into the processor's cache
while the GPU computed up to the picks. By the middle nine tenths of the layers' times, with and without in turn
inside one process, the layers of a pass of four positions took 1.2 and 1.9% less and of eight 2.9 and 2.2% less where
the CPU computed 4.0 RAM experts a layer (`--vram-gb 7.0`, two runs), and 0.2% more and 1.1% less where it computed
2.6 (`--vram-gb 8.6`). Whole replies of 3,000 tokens were no faster, 231.96, 236.97 and 233.49 tok/s for 238.58,
233.08 and 233.01, so it is not in the engine ([docs/negative-results.md](../docs/negative-results.md), the rows of
2026-12-22).

### The app's window

The page is drawn by the card that computes the model. It was told of every token, and drew its window anew with every
pass; its lamp, its spinners and the row of the speed in hand moved smoothly, at the screen's rate. The host now
gathers a text's pieces for 50 ms (`app/host/tell.mjs`), and what moves while the model works moves in steps.

- Frames a second that a headless Edge draws for one lamp of 8 pixels: 132.0 moving smoothly, 6.3 in five steps; for a
  spinner 132.0, and 19.0 in eight steps.
- The page's main thread while a scripted engine sends 200 pieces of text a second (8 s, 1,240 x 900, two runs each;
  the browser's own `Performance.getMetrics`): 33.1 and 34.0 ms of work a second for 85.7 and 87.7, 40.6 and 41.1
  layouts a second for 133.9 and 134.7. The text shown is the same.
- The engine (1,200 most likely tokens) beside two headless windows of 3440 x 1440, one run each: 221.10 and 225.30
  tok/s with the windows drawn in steps and 20 updates a second, 221.08 and 218.63 drawn smoothly with 125; 231.72
  with no window, where VRAM also held 130 more experts, since the windows took 0.22 GB of it.

### The bits

- The gates of all nineteen files (`verify --vram-gb 9 --still`) a token at a time and in a batch of 46, UD-IQ4_XS's
  in batches of 2, 4 and 8 too, those of UD-Q5_K_M, the 8-bit file and GSQ-RCO Q3_K in batches of 4 and of the
  IQ4_NL-experts file in batches of 8: each the hash of record. Flash-Next's `16771c64595339a2` a token at a time and
  in batches of 8 and 46. The engine also compiles for Linux (`cargo check`); it was not run there. `verify` now says
  how many of its runs were played from a recording: 45 of 46 steps, 10 of 12 runs of 4, 4 of 6 runs of 8.
- With and without the recorded commands at equal memory, the same text: 500 most likely tokens; 1,000, 1,300 and
  1,500 drawn; and 700 with old keys coming from RAM (`KEYHOLE_KVRAM_SLOTS=5000`, a prompt of 21,664 tokens).
- The new kernels with the experts held in place (`--vram-gb 9 --still`) and `KEYHOLE_TRACE`: every layer of every run
  hashes as on the older engine, 5,429 lines for 100,000 tokens and 150 drawn after them. With the indexer's budget of
  8 (`verify ... --top-k 8`) `b898f3de4d09daaf` with the new scores and without, a token at a time and in batches of 4
  and 8.
- `cargo test --release`: 335 and 13 passed, none failed.
- 700 drawn tokens of the engine before these changes, kept with every token's logits and followed (`run --save`,
  `--follow`, `--vram-gb 8.6`, 5,047 experts in VRAM): that engine again gives the same most likely token at all 699
  and a KL of 0; the new one the same tokens and a KL of 1.5e-10 on average with `KEYHOLE_TRADES=own`, 3.8e-7 with
  `KEYHOLE_TRADES=back`. The older engine with 4,460 experts in VRAM (`--vram-gb 7.6`) gives 692 of the 699 and
  3.6e-4: what that rule of the moves changes is a thousandth of what another load does. The default rule was not run
  so; it wrote the code prompt's 3,000 most likely tokens as each layer by itself does, and of two drawn replies one
  parted from the old rule's at its 420th token and one at its 961st.
- **Another number of experts in VRAM is another text**, on the engine before these changes as after them. `verify` at
  `--vram-gb` 8, 9, 10 and 11 on the older engine prints four hashes (`4dc891ced5334316`, `ccedd55e2892fec9`,
  `0511e05b5ac85bd9`, `cdaa9ff162e1f81b`), each with all 1,840 picks the reference's and a KL of 1e-9: an expert's sum
  differs in its last bits between the CPU and the GPU, and a near tie falls the other way some hundreds of tokens
  later. The recorded commands free room for 97 more experts, and the moves' default rule holds others, so a seed
  writes another text than before, as it does from one load to the next. Over four seeds the texts of such a pair were
  once written at 183 to 214 tok/s for 201 to 227, because they drafted worse, not because a pass took longer (13.02
  ms for 12.90).

### What lost, and what is left

Lower floors for a drawn reply's drafts, block verification, the card's compute-only queue, a higher class for the
engine's process, the recorded kernels put in another order, and other forms of the moves' rule, of the turned product
and of the fetches, each with its numbers, are in [docs/negative-results.md](../docs/negative-results.md) (rows of
2026-12-22). The VRAM experts with their rows turned like the linear layers' matrix are there too: priced, some 0.2 to
0.4% of the writing.

**Not checked:** AMD's other cards, which take the attention's early loads, the indexer's scores, the overlap and the
fetch unmeasured, and other makers', which take the overlap and the fetch; the recorded commands on another driver or
under Linux; Flash-Next and the 8-bit file, whose layers trade by themselves as before, for speed; the moves' default
rule against the one before with as many experts in VRAM as the load gives here (5,511), and the rules in a session of
drawn replies; the never-waiting mode; `engine tune` with the new shapes; a session in the app with all of it; why the
kernels were 4 to 10% slower in the app's log than in `run`.
