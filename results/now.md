# Where things stand

The current numbers in one place, each with where it was measured. The records around this page
say how each came to be; when a newer measurement replaces one here, this page changes with it.
Last brought up to date: on 2026-12-22, Qwen4-35B-A3B's table, with release 0.1.24's numbers (its section's other lines
name their release). The Qwen3.8-Flash-Next
sections were not measured again then, but the latest release numbers were put at their top: Flash-Next's sessions are of 2026-12-04, its code reply with the
head and the moves of 2026-12-02 and 2026-12-04, the rest of 2026-11-30. The engine runs two families: Qwen4-35B-A3B and
Qwen3.8-Flash-Next. The records of the models it no longer runs (gpt-oss, Ornith-1.5, Qwen3.8-27B) are in
[archive/](archive/README.md).

The reference PC: AMD Radeon RX 7900 GRE (16 GB), Ryzen 7 7800X3D, 32 GB of DDR5-6000, Fanxiang
S790 2 TB NVMe, Windows 11 (`rig.json`).

## Qwen4-35B-A3B

Flash-Next's architecture smaller: 40 layers of 256 experts, 8 of them a token, 35 billion weights. Its record is
[qwen4-35b.md](qwen4-35b.md), its files [quants.md](quants.md) (unsloth's) and [models.md](models.md). In 4 or 5 bits
all its experts fit VRAM and RAM, so no token reads the drive. The numbers are release 0.1.24's engine (2026-12-22) as
the app starts each file, the most likely token written, a context of 32,768 unless a line says otherwise: one run a
cell, the writing and UD-IQ4_XS's reads the faster of two ([vs-llamacpp.md](vs-llamacpp.md), "Keyhole 0.1.24"). How they came to be, round by round from 2026-12-05:
[archive/now-qwen4-35b-to-0.1.7.md](archive/now-qwen4-35b-to-0.1.7.md).

| | UD-IQ4_XS | UD-Q4_K_XL | UD-Q5_K_M | UD-Q6_K_XL |
|---|---|---|---|---|
| Writing: the code prompt's reply of 3,000 tokens, tok/s | **290.96** | 268.25 | 227.95 | 198.36 |
| Experts in VRAM, of 10,240 | 6,386 | 5,058 | 4,602 | 4,031 |
| A tool's result: 1,200 tokens read in pieces of 150, tok/s | 1,248.00 | 1,060.88 | 1,020.34 | 966.91 |
| The same in pieces of 300 | 1,485.01 | 1,271.45 | 1,265.41 | 1,211.31 |
| 16,384 tokens, tok/s | 2,088.07 | 1,960.06 | 1,884.92 | 1,913.43 |
| A long read: 100,000 tokens at a context of 131,072, tok/s | **2,126.42** | 1,952.49 | 1,847.79 | 1,807.50 |

The 4-bit-experts file read the same 100,000 tokens at 1,855.85 tok/s. A chat's replies are drawn, and fewer drafts are
kept: twenty-four of them on UD-IQ4_XS, served with the app's settings at a context of 262,144, were written at 197.39
tok/s, 2.21 tokens a pass for the code reply's 4.22. Which experts VRAM holds moves a product's last bits, and with them a
near tie: UD-Q5_K_M's two runs of the code reply are two texts, one with an expert more in VRAM.

- **In 0.1.24** (2026-12-22): a prompt's kernels and a written pass's end. Against 0.1.23's engine in the same rig jobs, on
  UD-IQ4_XS: a tool's result in pieces of 150 and of 300 32 and 35% faster, with the same bits; 16,384 and 100,000 tokens
  11% faster each (on RDNA3's cards, by products in 32-bit floats: a long piece's last bits moved once); drawn replies
  served 4.0% faster (197.39 tok/s for 189.84) and the code reply 2.3%. On UD-Q5_K_M the pieces 19 and 28% and the long
  reads 23 and 26% ([vs-llamacpp.md](vs-llamacpp.md), "Keyhole 0.1.24"; how: [qwen-read.md](qwen-read.md), the sections of
  2026-12-22, and [qwen4-35b.md](qwen4-35b.md), "A written pass, on the CPU, on the GPU and in the app's window").

- **In 0.1.21** (2026-12-19): a prompt's read up to 21% faster on this card, with the same bits: the matrix units' products
  in kernels placed for their threads, UD-IQ4_XS's experts by expert in a kernel of their own, a leaner long read. Against
  the engine before them, back to back on one day (other programs held some of the card, so 5,552 to 5,563 experts in
  VRAM for the table's 5,817): 100,000 tokens at 131,072 at 1,857 tok/s for 1,532 to 1,548, 50,000 session-shaped
  tokens at the app's 262,144 at 1,842 for 1,543, a tool's result in pieces of 150 and 300 at 920 and 1,028 for 877 and
  984, UD-Q5_K_M's long read at 1,447 for 1,343; writing as before (273.07 for 273.15)
  ([qwen-read.md](qwen-read.md#the-four-sections-of-2026-12-19-together)). Tune for this card searches these kernels'
  shapes too ([tune.md](tune.md)).

- **In 0.1.19** (2026-12-18): the VRAM experts' products, a written token's reads and a prompt's reads in kernels of
  shapes chosen for the card's maker. Against 0.1.15's engine in the same rig jobs, the code reply 9.3% faster on
  UD-IQ4_XS and 3.4% on UD-Q5_K_M (two runs each; one text in all four on UD-Q5_K_M, and on UD-IQ4_XS one of 0.1.19's
  runs parts from the others at its 2,277th token); against 0.1.15's table of 2026-12-16, the writing
  0.9 to 8.6% faster, the pieces of 150 1.8 to 30.1%, of 300 4.5 to 17.0%, the long reads 1.8 to 6.9%, on a newer
  driver and with more experts in VRAM ([vs-llamacpp.md](vs-llamacpp.md), "Keyhole 0.1.19").

- **In 0.1.15** (2026-12-16): the drafting head drafts from its list of 32,768 tokens and from up to 4,096 tokens the
  context holds (`KEYHOLE_HEAD_SEEN`): the code reply 1.3% faster on UD-IQ4_XS against 0.1.14's engine in the same rig
  jobs (the same text, 4.20 to 4.22 tokens a pass on both), UD-Q4_K_XL and UD-Q6_K_XL 0.8 and 0.9% in one pair each;
  a long session's writing from its 60,000th token on 2 to 3% faster ([qwen4-35b.md](qwen4-35b.md), "The drafting
  head's list with the tokens the context holds"). The reads as before. A program's side requests no longer make the
  engine read a conversation again: two conversations taking turns at a context of 262,144 took 29.0 s for 114.5
  ([park.md](park.md)).

- **In 0.1.11** (2026-12-13): UD-Q5_K_M writes 3.2 to 5.3% faster at a context of 32,768 and 3.3% at a load of
  262,144, from a call of the CPU's experts that shares its wake-ups and gives a task to a thread without allocating
  ([qwen4-35b.md](qwen4-35b.md), "A call of the CPU's experts: its wake-ups shared, a task a thread, nothing
  allocated"); UD-Q6_K_XL writes 2.5% more than on 0.1.8 and the other files as before. The long read of 100,000 tokens
  is 11 to 13% faster than on 0.1.8. A session-shaped read of 50,000 tokens at 262,144 on UD-Q5_K_M: 1,167.7 tok/s for
  0.1.10's 1,035.4 ([qwen-read.md](qwen-read.md), the sections of 2026-12-13).

- **In 0.1.12** (2026-12-14): a session's reads after its replies. With the replies written between
  them, a cycle of 24 reads took 8.4% less on UD-Q5_K_M at a context of 262,144 and 6.1% less on UD-IQ4_XS (reads of
  300 to 700 tokens some 20% less, a whole pair of pieces as before), the replies written as fast, and a fresh read
  of 50,000 tokens went at 1,269 tok/s for 1,173: a read no longer puts back the experts the reply before moved out
  ([qwen-read.md](qwen-read.md#a-sessions-reads-after-its-replies-2026-12-14)). In a real session on UD-IQ4_XS, reads of
  512 to 1,023 tokens went at 1,121 tok/s for 759, and the reads of the session before would take 6.4% less, some
  0.9% of a session; on UD-Q5_K_M 7.8% less, the reads of 2,048 to 4,095 tokens at 1,142 tok/s for 1,024.
- **Reads in 0.1.10** (2026-12-12, against 0.1.9 in one sitting, as the app starts each file): 50,000 tokens at a
  context of 262,144 at 1,456.63 tok/s on UD-IQ4_XS (0.1.9: 1,252.19) and 1,333.94 on UD-Q5_K_M (1,202.39); the code
  prompt in the app's pieces of 1,024 at 1,022.53 (797.85); pieces of 300 as before (587.51 for 587.42); writing as
  before (the code reply 248.92, the same text). What changed: a long piece's delta rule by chunks, its moves by the
  copy engine, a lone piece and a short last one read as a pair ([qwen-read.md](qwen-read.md), the sections of
  2026-12-12).
- **Against llama.cpp** (b13358, its newest build on 2026-12-16, the same files and PC, its best placement for each):
  written 54.98 tok/s on UD-IQ4_XS, 43.94 on UD-Q4_K_XL, 36.76 on UD-Q5_K_M, 34.34 on UD-Q6_K_XL, where 0.1.24 writes 5.3 to 6.2 times as
  fast (on the driver installed after llama.cpp's runs); 100,000 tokens read at 196.76 on UD-IQ4_XS, for 0.1.24's 10.8 times as fast; its own drafting (MTP, DFlash) wrote slower than without
  ([vs-llamacpp.md](vs-llamacpp.md), "llama.cpp b13358"). b12977 wrote 45.53 on 2026-12-05. Without its drafting head the engine writes that reply at 111.82 tok/s.
- **A scripted agent session** of eight requests with tools' results: 9.2 s on UD-IQ4_XS (4.5 reading, 4.5 writing),
  15.1 s on UD-Q6_K_XL.
- **Where the reply is drawn** (a chat, a session's thinking) a pass keeps fewer drafts: on the 4-bit-experts file
  drawn replies were written at 142 to 174 tok/s with 1.8 to 2.2 tokens a pass, where the code reply above has 4.2
  ([qwen4-35b.md](qwen4-35b.md), "The drafting head trained on the model's own replies"). `KEYHOLE_REJECT=1`, which
  the app and `chat.sh` set for the exact words with the head, keeps the head's drafts by rejection sampling: some 2.5%
  more written on the same passes, and another text for a seed ("The head's drafts kept by rejection sampling, built").
- **A long context.** Past a context of 131,072 the exact words hold the keys and values in 16 bits and the old positions' in RAM
  (`KEYHOLE_KV16`, `KEYHOLE_KVRAM`), so that they do not take the experts' room in VRAM. Two sessions in the app at a
  context of 262,144 wrote 168 to 175 tok/s on the 4-bit-experts file and 127 to 130 on UD-Q6_K_XL from 132,000 to
  255,000 tokens ([kv-ram.md](kv-ram.md), "Two sessions in the app"). The app offers 524,288 for the exact words of the
  files in 4 to 6 bits: a session there on UD-IQ4_XS wrote 157.6 tok/s from 262,144 to 388,292 tokens and read at 809
  ([kv-ram.md](kv-ram.md), "A session in the app at 524,288").
- **The other files** were not measured on 0.1.12. Each file's mean KL from the 8-bit file on the code reply
  ([quants.md](quants.md)): the IQ4_NL-experts file made on this PC 1.37e-2, UD-IQ4_XS 1.77e-2, UD-Q4_K_M 1.20e-2,
  UD-Q4_K_XL 9.44e-3, UD-Q5_K_M 5.90e-3, UD-Q5_K_XL 4.70e-3, UD-Q6_K_XL 5.38e-3. The larger a file's experts, the
  fewer VRAM holds and the more the CPU computes at RAM's rate.

**The gate.** Each file against the lab's 32-bit reference of its own weights, `verify ... --vram-gb 9
--still`, a token at a time and as a batch: the 8-bit file all 1,840 picks the lab's, the same most
likely token at 46 of 46, KL −1.2e-9, hash `e93550f604997915` (`c01cb1a95f03ab1d` on AMD's driver before 2026-12-17);
the 4-bit-experts file KL 1.3e-9, `2aeeb9fab5c7f800` (`7b1ae35bde8da98a`); unsloth's UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS
`ccedd55e2892fec9`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL
`0327825f23a1ce3d` (the commands: [CONTRIBUTING.md](../CONTRIBUTING.md), "The gates"; the results:
[qwen4-35b.md](qwen4-35b.md), "The gate", [quants.md](quants.md), "The gate"). Release 0.1.24's own engine printed
every one of them, the eleven below and Flash-Next's, a token at a time and in a batch of 46
([vs-llamacpp.md](vs-llamacpp.md), "Keyhole 0.1.24").

**The files with packings under 4 bits** (2026-12-20, in the releases since 0.1.22): the same command against each file's own
reference, a step and a batch the same hash, every pick the lab's and a KL of about 1e-9 on each, their fixed weights
in their files' packings: UD-Q3_K_XL `daf2f2585054ae49`, UD-Q2_K_XL `a924dbce46f8426d`, UD-IQ2_XXS
`acb35a8928417615`, and of GSQ-RCO Q4_K_S `032586e621ce7fbd`, Q3_K_XL `75cd273a91991297`, Q3_K `4adf4dfd6a50d748`,
Q3_K_XXS `f301e0d66b569e62`, IQ3_S `45d7fa331a63d7af`, IQ3_XXS `e73214eb4b1653b3`, Q2_K_XL `0f73c25812215d8b`, IQ2_S
`da95289ab7c01991` ([quants.md](quants.md), "The files with packings under 4 bits").

### Where a pass's time goes

UD-IQ4_XS, the code reply ([qwen4-35b.md](qwen4-35b.md), "Where a written pass's time goes on release 0.1.8"): 711
passes of 16.8 ms, 4.22 tokens a pass, VRAM serving 96.5% of the picks. A pass costs some 8.3 ms and 1.75 ms a
position it checks. A pass of four positions, 14.9 ms: the layers up to their picks 7.19, the shared and VRAM experts
4.08, drafting 1.42, the output 0.92, the wait for the CPU's sums 0.47.

### What limits it now

- **The card's memory.** Half of a pass is the layers up to their picks, whose large products take what their bytes
  take: the linear layers' input 1.519 ms a step where its bytes at 540 GB/s take 1.493, the output matrix 0.97 for
  1.00; a plain read gets 565 to 568 GB/s of the card's rated 576 ([qwen-kernels.md](qwen-kernels.md), "What holds
  today").
- **Many small kernels.** The router's product and picks, the indexer's kernels, the write-backs and the delta rule
  each run a few microseconds above what their bytes take, forty layers a pass; none stands out, and nothing was found
  that takes 0.4 ms off a step with its bits kept ([qwen-kernels.md](qwen-kernels.md), the twentieth pass).
- **The head.** It is one layer and drafts a token further than the model has computed: where the text is drawn a
  pass keeps about 2 tokens. Training it on the model's own replies kept a point more of its drafts.
- **On the larger files and at a long context, RAM.** The CPU computes the experts VRAM does not hold at RAM's 61 to
  63 GB/s. In a session on the 4-bit-experts file to 255,000 tokens, before the old positions' keys went to RAM, the GPU
  waited for them 10.6 of a pass of eight positions' 35.0 ms ([qwen4-35b.md](qwen4-35b.md), "What a pass's further
  positions cost"). On UD-Q5_K_M at a context of 262,144 a real session's GPU waited 26% of its writing; the GPU computing a share
  of a pass's RAM experts, fetched by its copy engine, was priced on 2026-12-13 at some 4.6% of that writing and is not
  built yet ([qwen4-35b.md](qwen4-35b.md), "The GPU's share of a written pass's RAM experts, priced"); more experts in
  VRAM by a smaller cache of old keys gave under 3% ([kv-ram.md](kv-ram.md), "The cache's size against the experts it
  keeps in VRAM"), and the processor's L3 would keep none of them from one pass to the next
  ([docs/negative-results.md](../docs/negative-results.md)).
- **What was priced on 2026-12-11 and not built**, each under 2% ([docs/negative-results.md](../docs/negative-results.md)):
  a run's experts each read once, runs of more than 8 positions, the head's list with more tokens, a K-quant
  sub-block's scale taken out of its sum, the delta rule's sums in parallel parts.

**The AVX2 path.** A processor without AVX-512 computes the CPU's experts with AVX2 kernels that give the same bits
(every gate prints the same hash; [avx2.md](avx2.md)). Forced on this PC it cost the 4-bit-experts file's writing some
4 to 6%. It was run on a Ryzen 9 5900X with an RX 9070 XT ([rx9070xt-host.md](rx9070xt-host.md)).

**Not re-checked for this page:** the files on tasks, never waiting's distance from exact on the K-quant files, the
8-bit and unsloth files' gates at a long context ([qwen4-35b.md](qwen4-35b.md) and [quants.md](quants.md), "Not
checked").

## Qwen3.8-Flash-Next

### Speed

**The latest measured on a file just written anew, release 0.1.3's engine on 2026-12-08** ([vs-llamacpp.md](vs-llamacpp.md),
"Keyhole 0.1.3"): with the head, the code prompt's reply of 3,000 tokens at **61.47 tok/s** never waiting and 36.00
exact, a reply of 250 tokens at 68.51 and 42.92, the prompt read at 213.25 tok/s, the file read at 6.21 GB/s. Release
0.1.15's engine on 2026-12-16, on the same file not written anew since (the drive at 5.3 to 5.5 GB/s) and as the app
starts it (0.6 GB of VRAM left free, where those runs left 0.5): 52.25 tok/s never waiting, 27.05 and 29.58 exact, with
0.1.14's engine at 29.61 between those two, the same text, picks and moves; the prompt at 196 to 198 tok/s
([vs-llamacpp.md](vs-llamacpp.md), "Keyhole 0.1.15"). llama.cpp b13358 writes 5.36 tok/s on the same file that day
(every expert on the CPU) and reads the prompt at 17.58: 9.7 times never waiting, 5.5 times exact, 11 times the
prompt; b12977 on 2026-12-08's fresh file gave 5.28 and 21.52 against 0.1.3's 61.47 never waiting. The table below is older, of 2026-11-30 to 2026-12-04.

The default mode (`qwen`): never waiting for the drive, with the drafting head where its file is.
`run` writes 250 tokens after the prompt: `$E run $MFLASH $WARMQ PROMPT --tokens 250 --ctx 32768
--ram-gb 24 --no-wait 0 [--head $HEAD]`, with `KEYHOLE_TIMES=1` for the parts.

| What | With the head | Without |
|---|---|---|
| The code reply (`$F/qwen-code-prompt.bin`, 1,354 tokens) | 66.78 tok/s on `4d5c1ad` (2026-12-04, night: the ninth and tenth kernel passes), where the engine at `9a12c15` wrote 66.24 in the same job (a first pair of the same two engines read 61.70 and 65.46: the job's first run was the slower, so the kernels gave Flash-Next's reply about 1%); 61.2 to 64.0 on 2026-12-02 | 50.6 to 50.9 tok/s |
| The prose reply (`$F/qwen-ref-prose-tokens.bin`, 46 tokens) | not measured since the head's last change | 47.7 to 48.2 tok/s |
| Claude Code sessions (`lab/logparts.py`) | 53.8 tok/s on 2026-12-04, 26 requests and 58,032 tokens (56.2 and 52.7 at contexts under 16k and 16k to 32k; 3.19 tokens a pass, 79% of drafts kept; [client.md](client.md)). Before the moves' copy engine and BAR, on 2026-11-30, 46.9 and 46.3 tok/s in two sessions: 17 requests and 48,788 tokens (47.5, 49.7 and 44.4 at contexts under 16k, 16k to 32k and 32k to 48k; 3.12 tokens a pass, 78% of drafts kept), and 96 requests and 152,696 tokens (47.4, 46.0 and 46.3) | 42.0 tok/s: 51 requests, 62,052 tokens; 44.3, 40.7 and 41.3 |
| Reading a prompt (the code prompt, 1,354 tokens) | | 190.36 tok/s on release 0.1.5's engine (2026-12-09), and 213.25 on 0.1.3's with the file just written anew (2026-12-08, above); 172.10 to 187.56 on 2026-12-04 ([qwen-read.md](qwen-read.md)); 170 to 176 before. An earlier figure here, 178.05, is in no record and was taken out |

The sessions did different work, so they compare roughly; the replies are one run each in one
sitting. Exact mode and the other modes: [docs/benchmarks.md](../docs/benchmarks.md).

### How far from exact

Never waiting stands in for the experts a token would wait for: 5.2% of a session's picks without
the head, 5.9 and 6.7% with it (its 2.2 GB of VRAM hold fewer experts; the longer session spent
more of its time at large contexts, 7.8% from 32k on). On the kept code reply, the mean
KL from exact is 1.58e-2 without the head and 1.63e-2 with it. Exact mode's gates and hashes:
[CONTRIBUTING.md](../CONTRIBUTING.md), "The gates".

### Where a token's time goes

The code reply without the head, ms a token (`KEYHOLE_TIMES=1`): on the GPU's clock, the layers up
to their picks 8.0, the shared and VRAM experts 3.1, idle until the CPU's sums 5.9, the output 1.2;
on the CPU's, the experts that RAM holds 6.3 (45.7 us an expert, the floor 44.0). In sessions the
CPU's experts take 8.4 to 9.8 ms a token: the longer the context, the fewer experts VRAM holds.

### What limits it now

- **RAM gives the CPU 61 to 63 GB/s**, whatever reads it, where two channels carry 96. A fabric
  clock raised from 2,000 to 2,133 MHz left it the same; what holds it is not known
  ([qwen-kernels.md](qwen-kernels.md), "The RAM's rate").
- **With the head, the moves' packing.** A pass moves about 26 experts out of VRAM and 26 in (144
  MB). The card's copy engine copies the ones that leave beside the draft steps, and the CPU packs
  the ones that come straight into their slots through the card's BAR, so the checking run no
  longer waits for copies, and the moves move about 145 MB a pass through RAM instead of 290. The
  draft steps still wait 0.75 to 0.86 ms a pass for the packing. The copy engine gained about 3%
  on the code reply with the head, and packing into VRAM about 3% more ([qwen.md](qwen.md), "The
  moves on the copy engine" and "The moves packed straight into VRAM").
- **The drive ages a file.** Flash-Next's file read 6.3 GB/s just after it was written again in
  order, 5.1 a day or two later. Each start prints the rate ("the drive: ... GB/s"); written again,
  the file reads as when new ([qwen-read.md](qwen-read.md), "The file written anew").

## The defaults

`chat.sh qwen` (and the app's default): never waiting (`--no-wait 0`), the drafting head where its
file is (`KEYHOLE_HEAD=0` turns it off), 24 GB of RAM for experts, a context of 32,768, 0.6 GB of
GPU memory left for other programs (`KEYHOLE_SPARE_GB`), and the drive's read rule `c2count2rank5`
(`KEYHOLE_READ_RULE=off` for the rule before it). [docs/setup.md](../docs/setup.md) lists every
variable.

`chat.sh qwen4-35b-q4` (Qwen4-35B-A3B's 4-bit-experts file, exact): the head, with its 4-bit copy where
that is there, a checking run in one piece (`KEYHOLE_HALVES=0`), the cache warm-up by the CPU's share
(`KEYHOLE_WARM=share`), the head's list (`KEYHOLE_HEAD_LIST=65536`; since release 0.1.15 the
exact words of the files in 4 to 6 bits take `KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096`: the vocabulary's first
32,768 tokens and those the context comes to hold, [qwen4-35b.md](qwen4-35b.md), "The drafting head's list with the
tokens the context holds"),
16 GB of RAM for experts, which hold every expert VRAM does not ([qwen4-35b.md](qwen4-35b.md), "The experts in
4 bits"); the 8-bit words set `KEYHOLE_WARM=64` and the list, with 24 GB. The words of the files in 4 to 6 bits
(the 4-bit-experts file, its uncensored copy and unsloth's) also draft up to 7 tokens a pass (`--draft 8`, the first
three from a confidence of 0.5, the later ones at 0.9: `KEYHOLE_SURE`, `KEYHOLE_SURE_DRAWN`, `KEYHOLE_DEEP`), send into
RAM only the logits a pick needs (`KEYHOLE_FEW=1`) and, where the reply is drawn, keep the head's drafts by rejection
sampling (`KEYHOLE_REJECT=1`). Past a context of 131,072 the keys and values are held in 16 bits (`KEYHOLE_KV16=1`)
and the exact words keep the old positions' in RAM (`KEYHOLE_KVRAM=1`). The app starts each file the same way.

In Claude Code sessions (`code.sh`, and the app's setting "Stale steps leave from") the shed of stale
steps is off unless `KEYHOLE_SHED=N` names a mark, since 2026-12-05 (commit `d9001f3`: a step held short is
one the model no longer sees whole).
