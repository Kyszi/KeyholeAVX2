# Modes, effort and context

Three choices decide what a session costs and gives: the mode (how exactly the model is computed), the effort (how
long it may think) and the context (how much of the conversation it holds). The app's Start page asks for a model file,
one of the modes that file has, the effort and the context. Every pair of a file and a mode is one launcher word:
`bash chat.sh models` lists them, `app/models/catalog.mjs` pairs them with their files, and `node app/engine/modes.mjs
WORD` prints the engine's command for one; the variables each word sets are in [setup.md](setup.md), "The launch
scripts' switches". The day's speeds are in [results/now.md](../results/now.md); every other number below is from the
record named beside it, and most are one run.

## What "further from exact" means

A mode that changes the output is measured on the same tokens as exact: an exact run keeps 250 tokens it wrote and its
predictions, and the mode then reads those tokens and predicts again. Two numbers come out:

- **The same most likely token**: at how many of the 249 positions the mode's first choice is exact's.
- **KL**: how far the mode's whole prediction of the next token is from exact's, on average. 0 is equal.

For scale, on Qwen3.8-Flash-Next:

| | KL | the same most likely token |
|---|---|---|
| llama.cpp's CPU backend against its Vulkan backend, one short prompt | 5.42e-4 | |
| llama.cpp (its activations rounded to 8 bits) against the exact model, three short prompts | 4e-4 to 3e-2 | |
| the same rounding, on 400 tokens | 4.4e-2 to 4.9e-2 | another one at 6 to 8% of positions |
| one deliberate mistake in one layer | 5.7 | 10 of 46 |

(`results/qwen-lossy.md`, "How it was measured" and "What contradicts"; `results/qwen.md`, "Stage 1".) Short prompts
make every lossy variant look 40 to 140 times closer than it is, so every distance below is on 250 tokens. Two kept
replies are used: code after a 1,354-token code prompt, and prose after a 46-token one.

## The words

| Word | Model, file | Mode | In the app |
|---|---|---|---|
| `qwen4-35b-iq4xs`, `-q4km`, `-q4kxl`, `-q5km`, `-q5kxl`, `-q6kxl` | Qwen4-35B-A3B, unsloth's UD files | exact, with the head | yes |
| `qwen4-35b-q4` | Qwen4-35B-A3B, its experts in IQ4_NL, made on this PC from the 8-bit file | exact, with the head | yes |
| `qwen4-35b-exact` | Qwen4-35B-A3B, the 8-bit file | exact, with the head | yes |
| `qwen4-35b` | the same | never waiting, with the head | yes |
| `qwen4-35b-unc` | Qwen4-35B-A3B-Uncensored, its experts in IQ4_NL, made on this PC | exact, with the stock model's head | yes |
| `qwen4-35b-unc-q8` | Qwen4-35B-A3B-Uncensored, OpenUncensored's 8-bit file | exact, with the stock model's head; the 151 tensors the file holds in BF16 where the engine computes Q8_0 (four of its mixers' products, `ssm_beta_alpha`) load repacked in Q8_0, and the load says so | yes |
| `qwen4-35b-swift`, `-swift-q4km`, `-swift-q4kxl`, `-swift-q5km`, `-swift-q5kxl`, `-swift-q6kxl` | Swift-Qwen4-35B-A3B, ukisai's fine-tune, its files in unsloth's recipes (IQ4_XS, Q4_K_M, ...) | exact, with the stock model's head, as `qwen4-35b-iq4xs`, `-q4km`, ... | yes |
| `qwen4-35b-swift-exact` | Swift-Qwen4-35B-A3B, its 8-bit file | exact, with the stock model's head, as `qwen4-35b-exact` | yes |
| `qwen` (what the scripts start with no word) | Qwen3.8-Flash-Next, the 4-bit file | never waiting, with the head where its file is | yes |
| `qwen-exact` | the same | exact, with the head where its file is | yes |
| `qwen-q8` (experimental) | Qwen3.8-Flash-Next, the 8-bit file | exact, without the head | yes, among the experimental files |
| `qwen-lean` (experimental) | the 4-bit file, two attention projections in 4 bits | never waiting, 16-bit keys and values | no: `chat.sh` only |
| `qwen-fixed8` (experimental) | the 4-bit file, its always-used tensors from the 8-bit file | never waiting | no: `chat.sh` only |

### Qwen4-35B-A3B's words, by file

Each word is exact to its file, except `qwen4-35b`, which is never waiting. In 4 to 6 bits every expert is in VRAM or
RAM (but some 180 of UD-Q5_K_XL's and UD-Q6_K_XL's, which leave 0.2 to 0.3% of a reply's picks to the drive:
[results/quants.md](../results/quants.md), "The XL files"), so never waiting would stand in for almost none, and those
files have an exact word only. The speeds are the code prompt's reply of 3,000 tokens on release 0.1.8, the most likely
token, as the app starts each file ([results/now.md](../results/now.md)); the distance is each file's exact output
from the 8-bit file's on the kept code and prose replies ([results/quants.md](../results/quants.md); the files in
[quants.md](quants.md)). The words of the files with packings under 4 bits (`qwen4-35b-q3kxl`, `qwen4-35b-q2kxl`,
`qwen4-35b-iq2xxs` and the `qwen4-35b-gsq-` ones) are exact to their files as the load takes them: all but
`qwen4-35b-q3kxl` have some fixed weights computed in Q8_0, which the load says
([quants.md](quants.md), "The files with packings under 4 bits").

| Word | Written, tok/s | KL from the 8-bit file: code; prose |
|---|---|---|
| `qwen4-35b-iq4xs` (UD-IQ4_XS) | 249.40 and 249.32 | 1.77e-2; 3.64e-2 |
| `qwen4-35b-q4kxl` (UD-Q4_K_XL) | 244.56 | 9.44e-3; 2.73e-2 |
| `qwen4-35b-q6kxl` (UD-Q6_K_XL) | 188.15 | 5.38e-3; 6.23e-3 |
| `qwen4-35b-q4km` (UD-Q4_K_M) | not measured on 0.1.8 | 1.20e-2; 3.41e-2 |
| `qwen4-35b-q5km` (UD-Q5_K_M) | not measured on 0.1.8 | 5.90e-3; 2.01e-2 |
| `qwen4-35b-q5kxl` (UD-Q5_K_XL) | not measured on 0.1.8 | 4.70e-3; 1.16e-2 |
| `qwen4-35b-q3kxl` (UD-Q3_K_XL) | 192.07, 195.59 on 600 tokens like for like on 2026-12-20, where `qwen4-35b-iq4xs` wrote 196.56, 199.86 | 1.53e-2; 3.03e-2 |
| `qwen4-35b-q2kxl` (UD-Q2_K_XL) | 202.51, 204.91 on 600 tokens like for like on 2026-12-20, where `qwen4-35b-iq4xs` wrote 196.56, 199.86 | 2.93e-2; 5.58e-2 |
| `qwen4-35b-iq2xxs` (UD-IQ2_XXS) | 221.21, 223.26 on 600 tokens like for like on 2026-12-20, where `qwen4-35b-iq4xs` wrote 196.56, 199.86 | 6.78e-2; 1.12e-1 |
| `qwen4-35b-gsq-q4ks` (GSQ-RCO Q4_K_S) | 195.06, 199.42 on 600 tokens like for like on 2026-12-20, where `qwen4-35b-iq4xs` wrote 196.56, 199.86 | 1.55e-2; 3.66e-2 |
| `qwen4-35b-gsq-q3kxl` (GSQ-RCO Q3_K_XL) | 204.38, 206.53 on 600 tokens like for like on 2026-12-20, where `qwen4-35b-iq4xs` wrote 196.56, 199.86 | 2.14e-2; 2.54e-2 |
| `qwen4-35b-gsq-q3k` (GSQ-RCO Q3_K) | 203.77, 212.59 on 600 tokens like for like on 2026-12-20, where `qwen4-35b-iq4xs` wrote 196.56, 199.86 | 5.16e-2; 3.66e-2 |
| `qwen4-35b-gsq-q3kxxs` (GSQ-RCO Q3_K_XXS) | 224.57, 224.26 on 600 tokens like for like on 2026-12-20, where `qwen4-35b-iq4xs` wrote 196.56, 199.86 | 9.02e-2; 1.13e-1 |
| `qwen4-35b-gsq-iq3s` (GSQ-RCO IQ3_S) | 194.57, 193.09 on 600 tokens like for like on 2026-12-20, where `qwen4-35b-iq4xs` wrote 196.56, 199.86 | 3.21e-2; 2.80e-2 |
| `qwen4-35b-gsq-iq3xxs` (GSQ-RCO IQ3_XXS) | 198.78, 200.77 on 600 tokens like for like on 2026-12-20, where `qwen4-35b-iq4xs` wrote 196.56, 199.86 | 3.84e-2; 4.05e-2 |
| `qwen4-35b-gsq-q2kxl` (GSQ-RCO Q2_K_XL) | 200.72, 202.54 on 600 tokens like for like on 2026-12-20, where `qwen4-35b-iq4xs` wrote 196.56, 199.86 | 5.73e-2; 6.06e-2 |
| `qwen4-35b-gsq-iq2s` (GSQ-RCO IQ2_S) | 217.23, 217.85 on 600 tokens like for like on 2026-12-20, where `qwen4-35b-iq4xs` wrote 196.56, 199.86 | 1.06e-1; 9.24e-2 |
| `qwen4-35b-q4` (IQ4_NL experts) | not measured on 0.1.8; 129.86 on 600 tokens on 2026-12-04 | 1.37e-2; 3.86e-2 |
| `qwen4-35b-exact` (8 bits) | not measured on 0.1.8; 103.73 on 600 tokens on 2026-12-04 | it is the reference |
| `qwen4-35b` (8 bits, never waiting) | 73.1 to 77.0 on 250 tokens, where exact wrote 77.8 to 80.3 in the same rounds | another reply than exact's |
| `qwen4-35b-unc` | 138.5 and 139.9 on 600 tokens on 2026-12-04, where `qwen4-35b-q4` wrote 129.4 in the same sitting (another reply) | another model |
| `qwen4-35b-unc-q8` | not measured | another model |
| `qwen4-35b-swift` (IQ4_XS; the other Swift words not measured) | 321.84 and 323.71 on 3,000 tokens on 0.1.20's engine, where `qwen4-35b-iq4xs` wrote 263.62 and 265.12 in the same sitting, each its own text ([results/swift.md](../results/swift.md)); 223.3 and 223.5 on its own reply's first 290 tokens, where UD-IQ4_XS wrote 220.4 and 221.1 | another model |

(The older rows: [results/qwen4-35b.md](../results/qwen4-35b.md), "After the ninth kernel pass", "Speeds" and "An
uncensored copy in the 4-bit-experts layout".) The larger a file's experts, the fewer VRAM holds and the more
the CPU computes at RAM's rate. A CPU without AVX-512 computes them through AVX2, with the same bits and a few percent
slower ([setup.md](setup.md), step 1).

Where a reply's text is drawn (a chat, a session's thinking), a pass keeps fewer drafts: on the 4-bit-experts file
drawn replies were written at 142 to 174 tok/s ([results/now.md](../results/now.md)). The exact words keep the head's
drafts there by rejection sampling (`KEYHOLE_REJECT=1`, which `chat.sh` and the app set): every token is still a draw
from the file's own distribution, some 2.5% more is written on the same passes, but a seed no longer gives the text it
gives without the head ([results/qwen4-35b.md](../results/qwen4-35b.md), "The head's drafts kept by rejection sampling,
built"). The never-waiting word stays without it: it was not tried there.

## Exact

**What it is.** The model as its file has it: every expert a token picks is computed, and a token waits for the drive
when an expert is not in memory. Against the lab's 32-bit reference of each file's weights, the gates' 46 tokens give
every pick the lab's: Flash-Next's 4-bit file 2,208 picks and a KL of 1.3e-9, Qwen4-35B-A3B's 8-bit file 1,840 picks
and −1.2e-9 ([CONTRIBUTING.md](../CONTRIBUTING.md), "The gates"; `results/qwen.md`, "Stage 1";
[results/now.md](../results/now.md)).

**On a long text**, exact means the reference's picks until the first near tie. On 2,150 tokens of Flash-Next no pick
differed in the first 1,845; there a layer's tenth and eleventh experts were one part in a million apart, the engine
took the other one, and from there about 1% of picks differ. Two correct 32-bit implementations meet such a tie about
once in 100,000 picks (`results/qwen.md`, "The indexer"). Which experts VRAM holds at the load can move a near tie
too.

**The drafting head.** The model's own head drafts tokens for the model to check, so the text is the same as without
it (shown at temperature 0, and drawn with the same seed where rejection sampling is off). Flash-Next's head takes 2.2
GB of VRAM, 847 experts' room ([qwen4-mtp.md](qwen4-mtp.md), section 14): a scripted session at temperature 0 was 22%
faster with it (18.6 to 22.6 tok/s), and drawn as the server draws its first five requests 6% faster (17.0 to 18.1),
a code reply 10% and a prose reply 3% (`results/qwen.md`, "The head in a session").

**On Flash-Next, what it costs.** A token waits 12.4 to 15.7 ms for the drive, because 23 to 25 of its experts are not
in VRAM or RAM (`results/qwen.md`, "24 GB of RAM" and "Exact mode's SSD part"). `qwen-exact` wrote 42.92 tok/s over 250
tokens and 36.00 over 3,000 with the head on release 0.1.3's engine, where never waiting wrote 68.51 and 61.47
([results/now.md](../results/now.md)); 22.8 to 23.5 without the head (`results/qwen.md`, "A token outside the drive").
On Qwen4-35B-A3B in 4 to 6 bits almost no pick reads the drive (above), so exact costs nothing there.

**Drafts copied from the context**, beside the head's, wherever a pass writes exactly (`KEYHOLE_LOOKUP=0` turns them
off). The model checks every draft, so the output is the mode's own: with the hot set pinned, the logits of 150 tokens
were the same bytes with and without them. Their four further copies of the recurrent state take the room of 149
experts of Qwen4-35B-A3B's 4-bit file (`results/qwen.md`, "Drafts copied from the context"); where a checking run goes
in one piece (`KEYHOLE_HALVES=0`, as the 4- to 6-bit words start), the state is held in two copies however many
positions a pass checks (`results/qwen-kernels.md`, "The twenty-second pass").

**Long prompts in pieces of 2,048** (`KEYHOLE_LEND=2048`; no launcher word and no setting of the app sets it). A
prompt is read in pieces of up to 2,048 positions, and the batch's rows' part past 1,024 holds experts while no longer
piece runs. A 1,354-token prompt read in 10.2 to 11.2 s where pieces of 1,024 took 14.2 to 15.9, and the reply after it
wrote the same text; but it wrote 3.7 to 6.0% slower and read more of its picks from the drive (5.8% for 5.5), VRAM
holding some 25 experts fewer. The load lends only where the budget VRAM will have keeps its 0.5 GB free beside all it
then holds, and its line says the budget it found: with the head, up to a context of about 117,000 positions
(`results/qwen-read.md`, "The batch's rows lent to experts"). Never waiting, the reply after a lent read was slower, or
stood in for more of its picks, in four jobs of six.

## Never waiting (`qwen`, `qwen4-35b`)

**What it is.** While the model writes, the router picks only among the experts VRAM and RAM hold. A wanted expert
that neither holds is stood in for by the best one that is held, with its own weight, and it is read into RAM behind
the token. A layer's heaviest missing pick is still waited for. A prompt is routed exactly. Two runs with the same
experts in memory write the same text (`results/qwen.md`, "Never waiting for the SSD"). The drafting head drafts here
too where its file is (`KEYHOLE_HEAD=0`, or the app's switch, turns it off): faster, but its VRAM leaves fewer experts
there, so a few more picks are stood in for.

**What you gain, on Flash-Next.** Exact's 12.4 to 15.7 ms a token of waiting for the drive fall to 1.6 to 2.1 ms on
the short code reply and to 4.9 to 7.1 ms in sessions, where more is stood in for and read behind (`results/qwen.md`,
"Exact mode's SSD part"; `results/qwen-kernels.md`, "What a token that never waits still waits for"). Its speeds are in
[results/now.md](../results/now.md). On Qwen4-35B-A3B's 8-bit file, whose experts nearly all fit VRAM and RAM, it was
no faster than exact (above).

**What you give up.** On Flash-Next, 5.2% of a Claude Code session's picks are stood in for without the head, 5.9 and
6.7% with it ([results/now.md](../results/now.md)). On exact's kept replies, with the head (2026-12-04): the code reply
242 of 249 positions with exact's most likely token, KL 1.47e-2; prose 237 of 249, KL 2.22e-2 (`results/qwen.md`,
"Copied drafts never waiting"); [results/now.md](../results/now.md) gives the code reply's mean KL as 1.58e-2 without
the head and 1.63e-2 with it. That is within llama.cpp's own rounding on 400 tokens (the table above). On fifteen small
tasks (five at each of three efforts) it gave the final answer exact gave in all fifteen, in 25 to 29% less time: exact
at temperature 0, one run of each mode (`results/qwen.md`, "Tasks answered by the big model"). The release check solved
five developer tasks of five (`results/qwen-check.md`).

## Lighter weights (`qwen-lean`, experimental, `chat.sh` only)

**What it is.** `qwen` with two switches: the attention's query projection (`attn_q`, the 12 attention layers) and the
linear attention's input projection from layer 20 on (`attn_qkv_gate`) read from IQ4_NL copies instead of the file's
8-bit ones, 33 of 48 layers in all (`KEYHOLE_IQ4`); and the attention's keys and values in 16-bit floats
(`KEYHOLE_KV16=1`). The copies are made once ([setup.md](setup.md), step 6).

**What you gain.** 629 MB less to read a token and half the bytes a position: 3,800 experts in VRAM for 3,570, and the
layers up to their picks in 8.92 ms for 9.97. The short code reply at 46.8 and 47.3 tok/s. In a real session of 110
requests at a context of 131,072 it wrote 33.5 tok/s, and 1 of 110 tool calls failed (`results/qwen-lossy.md`, "What
the chosen set keeps"; `results/client.md`).

**What you give up.** Distance. Under exact routing the copies and the 16-bit keys together are as far from exact on
the code reply as never waiting alone (KL 1.37e-2 for 1.5e-2 in the same record), and nearer on prose (7.48e-3); the
16-bit keys and values alone cost 5.21e-3 and 3.70e-3. How far the copies and never waiting are from exact together was
not measured (`results/qwen-lossy.md`, "Closer to exact"). On twelve modules written to a spec it showed no difference
from the other modes and proved none absent (`results/qwen-code-by-mode.md`); in one real job in the app it was stopped
unfinished after 13 minutes where the default finished in 7 (`results/client.md`, "One job on every Qwen mode").

## The 8-bit file's always-used tensors (`qwen-fixed8`, experimental, `chat.sh` only)

**What it is.** `qwen` with the 100 tensors every token uses that the 4-bit file holds in 4 bits (the mixers'
`hc_ffn_down_inject` and `hc_ffn_up`, the output mixer's two, the n-gram layer's `ple_key` and `ple_value`) in 8 bits,
as the 8-bit file has them, from a file of 0.38 GB ([setup.md](setup.md), step 6) that the engine reads with
`KEYHOLE_FIXED8`. 0.18 GB more of VRAM: 50 to 62 experts fewer there.

**Why.** Most of the 4-bit file's distance from the 8-bit file is in those tensors, not in the experts: on the two kept
replies, exact with them is 2.27e-2 and 1.73e-2 in KL from the 8-bit file's exact output, where the 4-bit file is
7.9e-2 and 3.8e-2. Never waiting with them is 3.50e-2 and 2.48e-2 from it, so further from `qwen-exact`'s output than
`qwen` is (4.48e-2 and 3.47e-2 for 1.56e-2 and 1.62e-2): it moves towards the 8-bit file. A distance, not a quality: no
task was answered with it (`results/qwen-mixed.md`).

**What it costs.** Nothing measurable in speed: one pair of runs each, never waiting 39.0 and 36.2 tok/s where `qwen`
wrote 39.9 and 36.8, exact 22.7 and 18.8 for 21.2 and 19.8. Its gate: `KEYHOLE_FIXED8=... verify ... --vram-gb 9
--still` against the lab's reference with the same tensors, all 2,208 picks, `ea412485abac5386`
([results/README.md](../results/README.md)). Not the same bits as `qwen`.

## The 8-bit file, exact (`qwen-q8`, experimental)

**What it is.** Flash-Next from the same repository's 8-bit file: its experts, and five small tensors, in Q8_0 where
the default file has IQ4_NL; everything else the same. Computed exactly, without the drafting head. Against the lab's
32-bit reference on this file, the gate's 46 tokens give all 2,208 picks the same and a KL of 1.0e-9
(`results/qwen-q8.md`). It needs the 162.6 GB file ([setup.md](setup.md), step 4).

**What it shows: how far the 4 bits move the output.** Against the 4-bit file's exact output: the 8-bit file's own at
234 of 249 positions with the same most likely token on code and 226 on prose, KL 8.04e-2 and 3.74e-2, further than
never waiting moves it on both replies (above). That is a distance, not a quality: no task was answered with the 8-bit
file.

**What you give up.** Half the speed. An expert is 5.2 MB for 2.8, so VRAM holds about 1,750 of them for 3,300 to
3,600, and RAM 4,584 for 8,642; a written token reads 57 to 70 experts from the drive where the 4-bit file reads 20 to
22. The kept code reply was written at 11.3 tok/s (21.6 for the 4-bit file, exact, without the head, the same hour),
and in the chat window replies came at 7.5 to 8.6 tok/s after a load of about 20 s (`results/qwen-q8.md`).

## A LoRA adapter (`KEYHOLE_LORA`, with a Qwen3.8-Flash-Next or a Qwen4-35B-A3B word)

**What it is.** One LoRA adapter in llama.cpp's GGUF format for adapters, named by `KEYHOLE_LORA=FILE` (in the app,
the setting "LoRA adapter"), merged into the tensors it names as the model loads: W + (alpha / rank) · B·A, put back
into each tensor's own packing, Q8_0 rounded as ggml rounds. The merged tensors keep their sizes and kernels, so what
follows the load is as without it. The engine's merge gives the bits of the lab's merge of the same adapter, and the
gate holds against the lab's 32-bit reference with it: all 2,208 picks, KL 3.7e-9 (`results/qwen-lora.md`).

**What it costs.** Nothing measurable but the merge's time at the load: with an adapter of rank 1 for 96 tensors, 2.1
s, and a short code reply written at 42.38 tok/s where the same run without it wrote 42.63 (one pair of runs).

**What it changes.** The output, as the adapter means to: that adapter moved the two kept replies' most likely token at
9 and 11 of 249 positions, KL 2.70e-2 and 1.09e-2 from the model without it. One adapter a start, merged into the
tensors the GPU holds in Q8_0, F32, F16 or BF16, and into those a file holds in a K-quant taken in Q8_0 (unsloth's UD-IQ4_XS
and UD-Q5_K_M hold the attention's 30 `attn_qkv_gate` in Q5_K and Q6_K: 283 and 183 MB more of VRAM with an adapter
that names them); what it refuses is in [limits.md](limits.md). An adapter it cannot
merge stops the engine at the load, with one line that says why. An adapter is made for one model's tensors
(Qwen4-35B-A3B's are narrower than Flash-Next's), so the app has a setting for each model and gives only that model's
to a start; `chat.sh` leaves out an adapter whose file name says Flash-Next on a Qwen4-35B-A3B word. On Qwen4-35B-A3B's
4-bit-experts file one adapter of rank 3 merged 80 tensors in 0.2 s (`results/qwen4-35b.md`, "A LoRA adapter on the
4-bit-experts file").

## Effort: how hard a reply thinks

The model thinks before it answers or calls a tool. The effort is what the model's template tells it:
Qwen4-35B-A3B's takes low ("keep your thinking brief"), high (its default) and xhigh ("think carefully through the
task, validate key assumptions"); medium is high there, max is xhigh. Flash-Next's takes low, medium and xhigh, high and
max being xhigh (`engine/src/qwen/template.rs`). None of the app's five efforts turns thinking off. The models' makers
set no cap on thinking: Qwen4-35B-A3B's card recommends thinking for coding and agentic work and allows up to 262,144
tokens of reasoning. So the server closes the thinking only where it reaches half of the reply's room (its
`max_tokens`, or the context left), leaving the other half to act, or where it only repeats itself; `KEYHOLE_THINK`
(the app's "Thinking cap") sets another cap. At that point the server writes the end of thinking as if the model had,
and the model goes on to its answer or its call (`results/client.md`, "The effort's caps taken out", which also says
what the earlier caps by effort did). Claude Code's room is a quarter of the context (`code.sh`), so its replies think
up to an eighth of it: 4,096 tokens at 32,768, 32,768 at 262,144. The app gives a reply a quarter of the context, at
xhigh and max at least 16,384 and 32,768 tokens, up to half of the context (`app/web/figures.js`).

On five small tasks the effort made little difference: all solved at every effort (`results/qwen.md`, "Tasks
answered").

## Context: how much it holds, and what that costs

The choices are 32,768 tokens (the scripts' default), 49,152, 65,536, 98,304 and 131,072, for Qwen4-35B-A3B's
words 262,144, and for its exact words of the files in 4 to 6 bits 524,288: past 262,144 the old positions' keys and
values go to RAM (9.06 GB of the RAM for experts at 524,288 in 16 bits; [results/kv-ram.md](../results/kv-ram.md),
"Past 262,144 in the engine"), so that RAM holds fewer experts; the 8-bit files and the never-waiting mode do not offer
it. A longer context also takes VRAM from the experts whether or not it fills: UD-IQ4_XS 85,000 tokens deep wrote
248 tok/s with a context of 524,288 and 277 with 262,144 ([results/qwen4-35b.md](../results/qwen4-35b.md), "A longer
context deep in a conversation"), and a recorded coding session's replies from 80,000 tokens on 189 and 200 (the
section after it), so the shortest context that holds the work is the fastest one. In the app the context is "auto"
unless chosen: the longest whose keys and values, full and in 32 bits, fit in 45% of the card, and Qwen4-35B-A3B's
within what the driver's budget leaves beside its other parts (49,152 on an 8 GB card), never past 131,072
([app.md](app.md), "Defaults from this PC"). The longest reply Claude Code may ask for is a quarter of the context.

**A context costs VRAM only as it fills.** A position's keys take their room from the experts in VRAM only once the
context reaches it, so a load holds as many experts at any size ([architecture.md](architecture.md), "The context").

**What a full context costs.** On Flash-Next, with the whole room taken at the load (so as many experts as a full
context leaves) but few positions held, the short code reply was 2, 5, 11 and 21% slower at 49,152, 65,536, 98,304 and
131,072 than at 32,768, VRAM holding 2,426, 2,129, 1,510 and 893 experts for 2,748 (`results/client.md`, "A choice of
context"; one run each, before 2026-11-30); the attention itself adds 0.015 ms a token for every 1,000 positions held
(`results/qwen-kernels.md`, "A context of up to 131,072 positions"). On Qwen4-35B-A3B two app sessions at 262,144 wrote
168 to 175 tok/s on the 4-bit-experts file and 127 to 130 on UD-Q6_K_XL from 132,000 to 255,000 tokens, with the two
settings below ([results/now.md](../results/now.md)).

**Three more costs that grow with the context:**

- **A reply after a long read starts slow**, because the read leaves the prompt's experts in VRAM, not the reply's:
  after a 16,458-token prompt Flash-Next's first 60 tokens were written at 20.2 tok/s at a context of 32,768 and 17.1
  at 131,072 (`results/qwen-kernels.md`, "A context of up to 131,072").
- **A context read from zero**: Qwen4-35B-A3B read 100,000 tokens at 1,158 to 1,277 tok/s on release 0.1.8
  ([results/now.md](../results/now.md)); Flash-Next's prompts in the later records read at 109 to 155 tok/s
  (`results/qwen-read.md`).
- **A full context**: Claude Code shortens the conversation into a summary and goes on; at 65,536 on Flash-Next that
  took about nine minutes (`results/client.md`, "Real sessions of Claude Code on the engine", S7). The app compacts a
  conversation itself ([app.md](app.md), "The context").

### 16-bit keys and values

`KEYHOLE_KV16=1` halves a position's keys and values; the output is then a little further from exact, not the bits
32-bit keys give. Qwen4-35B-A3B's words set it past a context of 131,072 (`chat.sh`, `app/engine/modes.mjs`): its ten
attention layers keep 40 KB of keys and values a position in 32 bits, so at 262,144 they would take 10.7 GB, more than
the weights leave on a 16 GB card. Measured at a context both take (131,072, a prompt of 120,000 tokens, 250 tokens
written): the same most likely token at 237 of 249 positions (95.2%) and a mean KL of 8.3e-3 from 32-bit keys; 89.5
tok/s written where 32-bit keys wrote 80.1, because 16-bit keys left VRAM to more experts (VRAM served 95.1% of the
written picks against 87.9%) ([results/qwen4-35b.md](../results/qwen4-35b.md), "16-bit keys and values at 120,000
positions"). On Flash-Next it is part of `qwen-lean` and a further switch of the app: at a full 131,072 context, 2,068
experts in VRAM for 893 and 41.3 tok/s for 34.1 (`results/qwen-kernels.md`, "Old positions for less VRAM").

### Old positions' keys and values in RAM

`KEYHOLE_KVRAM=1`, which the exact Qwen4-35B-A3B words set past a context of 131,072: each sparse-attention layer keeps
a cache of 81,920 positions in VRAM, and the blocks it does not hold go to a pool in RAM (3.69 GB at 262,144 in 16
bits, taken from `--ram-gb`). It is exact, does nothing until the context passes the cache, and past it no expert
leaves VRAM for keys ([results/kv-ram.md](../results/kv-ram.md), "Ported"). The never-waiting word stays without it:
its restart was not tried with the cache.
