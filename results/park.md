# Conversations parked in RAM (`KEYHOLE_PARK=N`, off in the engine alone)

**Since 2026-12-16 the launchers and the app set `KEYHOLE_PARK=2`** for the exact modes where the engine can park
(their old keys not in RAM, nothing shed): `chat.sh` and `app/engine/modes.mjs` (`parkVars`). Why: a served session of
VS Code's Copilot through its gateway sent a request of another conversation between almost every two of its own, and
the engine read 775,844 of 1,053,112 prompt tokens again ([docs/other-tools.md](../docs/other-tools.md)). Measured
then on that release's build with the launchers' settings for UD-IQ4_XS at 131,072 (`KEYHOLE_PARK_PROBE`): 1,354
positions (0.195 GB) parked in 0.041 s and taken back in 0.037 s, and the 199 tokens written after were the kept run's,
KL 0. Two conversations interleaved as that session's (`lab/interleave.py`: one growing from 18,419 to 22,500 prompt
tokens, a short one of 6,501 between every two of its requests, six each, 40 tokens written at temperature 0), served
as `chat.sh` serves UD-IQ4_XS at a context of 65,536 on the reference PC, each run a rig job:

```
KEYHOLE_RIG_HELD=1 KEYHOLE_COMMAND=serve KEYHOLE_CTX=65536 [KEYHOLE_PARK=0] bash chat.sh qwen4-35b-iq4xs --port PORT &
python -I lab/interleave.py PORT OUT.json
```

| | `KEYHOLE_PARK=2` (the launchers' now) | `KEYHOLE_PARK=0` |
|---|---|---|
| the twelve requests, at the client | 30.92 s | 118.35 s |
| the long conversation's requests after its first | 1.27 to 1.35 s each, 18,459 to 21,000 tokens kept | 13.7 to 14.4 s each, 13 kept |
| the short one's after its first | 1.17 to 1.18 s each, 6,157 kept | 4.85 to 4.91 s each, 13 kept |
| a park, or a park and a take back | 0.22 to 0.55 s (1.39 GB for 18,459 tokens) | |

A Claude Code task of six requests (`code.sh qwen4-35b-iq4xs -p ...`, `--bare`) sent no request of another
conversation: nothing was parked, and the log says parking is on.

**Past a context of 131,072, with the old keys in RAM (`KEYHOLE_KVRAM`), since 2026-12-16.** Until a context passes
the positions the VRAM cache holds (81,920 at its 20,480 slots), every position's keys and values are at their own
rows of the shared buffers, as without the switch: such a context is parked and taken back as any. One past them holds
its blocks in the cache's slots, which are the shared buffers' rows up to the cache's, and in the pools in RAM: it
parks those rows, every buffer of the cache's that says where each block is and which slot goes next (its table, the
slots' owners and ages, its state, its list, its stack of free pool slots and its queue), and of each pool the slots
below the highest any of its blocks is in (`engine/src/qwen4/park.rs`, `pool_used`; `kvram.rs`, `KvRam::parts`).
Taken back, the same bytes go to the same places and the cache is in use again. The same machine and settings at a
context of 262,144 (16-bit keys, the cache):

| | `KEYHOLE_PARK=2` | `KEYHOLE_PARK=0` |
|---|---|---|
| the twelve requests, at the client | 28.97 s | 114.49 s |
| the long conversation's requests after its first | 1.20 to 1.21 s each | 12.9 to 14.2 s each |

- **The same bits.** `KEYHOLE_PARK_PROBE` at 262,144 with the launchers' settings: 1,354 positions (0.165 GB) parked
  in 0.038 s and taken back in 0.034 s, and the 199 tokens written after are the kept run's, KL 0. In the parked run
  the long conversation, parked and taken back five times, wrote what it writes alone (`lab/interleave.py PORT OUT A`:
  the six replies the same, the same tokens kept). The short one wrote what it writes alone at one reply of six: its
  first read went on from the long one's first 13 tokens and so read its prompt in other pieces, which rounds
  otherwise (without parking, two of six).
- **Past the cache.** With a cache of 4,096 slots (`KEYHOLE_KVRAM_SLOTS=4096`, 16,384 positions) the long
  conversation passed it at its first request. Before the cache's parts were parked it was not parked at any switch
  and was read again each time, 14.2 to 17.1 s a request, 101.41 s in all; with them it was parked and taken back
  five times (0.98 to 1.1 GB, 0.30 to 0.47 s a switch), 1.33 to 1.58 s a request, 31.03 s in all.
- **Past the cache, the same bits.** `KEYHOLE_PARK_PROBE` with a cache of 1,024 slots (4,096 positions) after a
  prompt of 4,354 tokens (the code reply's prompt and text, `KEYHOLE_TIMES=1` says the cache came into use at 4,096):
  parked (0.242 GB) in 0.097 s, taken back in 0.056 s, the 199 tokens after the kept run's, KL 0. Both conversations
  past a cache of 1,024 slots, so that the short one's runs move the long one's blocks out of the slots and through
  the pools between its turns: with the experts kept still (`--still`), the long one parked and taken back five times
  wrote what it writes alone, six replies of six; without `--still`, three of six, the same as the experts the short
  one's writing moves into VRAM part any two runs (the long one alone, twice: six of six).
- **A leak mended.** A park and a take back each made a staging buffer of 64 MB in memory the GPU sees and never
  freed it (`Gpu::host`'s memory is never freed): 128 MB of RAM at every switch, kept until the engine ended. The
  two are now made once, at the first switch (`Qwen4::stage`).

**Two side requests in a row, since 2026-12-17.** Copilot also sends side requests two in a row, each a conversation of
its own that starts as the others do. The second goes on from what the two share, so the first is parked without its
checkpoints there: they stay with the context. The next side request shares as many tokens with the one as with the
other, and the server took back the first, which had nothing to go on from at that place: in a served session (issue #13)
6,299 and 6,665 tokens were read whole, in 3.2 and 3.5 s, where the side requests beside them kept 4,109. The server now
takes back the conversation the prompt goes on from the furthest (`Parked::goes_on_from`: its end, or its latest
checkpoint at or before the place where the two part), not the one that shares the most tokens with it. Conversations of
that kind (`lab/interleave.py`, `twos`: the long one, and two side requests of some 6,100 tokens after each of its six)
on the reference PC, UD-IQ4_XS, one run a build:

```
KEYHOLE_SAMPLING=request node app/cli.mjs serve qwen4-35b-iq4xs --port PORT --ctx 65536 --ram-gb 16
python -I lab/interleave.py PORT OUT.json twos
```

| | Before | Since |
|---|---|---|
| the eighteen requests, at the client | 63.97 s | 46.85 s |
| the first side request of the second two and after | 5.07 to 5.53 s each, 0 kept | 2.15 to 2.30 s each, 4,109 kept |
| the second of them | 1.80 to 2.12 s each, 4,109 kept | 1.69 to 2.05 s each, 4,109 kept |
| the long conversation's requests after its first | 1.37 to 1.62 s each | 1.19 to 1.36 s each |

The eighteen replies are the same in both, word for word.

**A checkpoint where prompts part, since 2026-12-17** (contributed by Kyszi, pull request #16). A read left its
checkpoints at its pieces' ends, some 2,048 tokens apart, at the system text's end and at a shed's edge. A program that
sends one long start with many endings, as a template's rules and then a case, had that start read again from the last
checkpoint before the two part, and whole where it is shorter than a piece. Now, where a prompt leaves a conversation the
server holds 512 tokens or more past the place its read begins, a piece ends there and its checkpoint stays
(`Stay::Branch`, `engine/src/server/generate.rs`): from the third such prompt on, the read begins there. And no piece of
its own is run for a system text under 256 tokens. Twelve requests that start with the same 1,445 tokens and end with
some 860 of their own (`lab/interleave.py`, `heads`, the commands above), on the reference PC (driver 32.0.32031.5009),
UD-IQ4_XS, two runs a build, in turn:

| | Before | Since |
|---|---|---|
| the twelve requests, at the client | 30.36 and 31.54 s | 23.57 and 22.81 s |
| read after the first, 11 requests | 22,358 tokens in 15.30 and 16.24 s | 9,500 in 8.46 and 7.87 s |
| written, 200 tokens a request | 179.0 and 178.0 tok/s | 177.8 and 179.8 tok/s |

- The twelve replies are the same in both, word for word.
- **Where the start ends soon after a checkpoint there is nothing to gain**, and no piece is cut: with starts of some
  4,480 and 2,440 tokens, 382 and 379 past one, the twelve took 25.68 and 23.36 s for 25.51 and 22.62 (one run each).
- Two side requests in a row (`twos`) are as they were: 44.97 s for 44.85, 46.71 and 46.91.
- On the contributor's PC, a Ryzen 9 5950X and an RX 9070 XT under Linux on 0.1.14, medians of 15 runs: the first
  token of a prompt whose start was seen before came after 581 ms for 1,493.

**Copied on the CPU pool's threads, off Windows alone.** The contribution also copies a parked conversation's bytes on
the pool's threads, with pages of 2 MB asked for on Linux: there a conversation was parked in 0.13 s for 0.41 on average.
On the reference PC under Windows the 17 switches of `twos` took 3.14 and 3.13 s for 4.66 and 4.71 in all, and the reads
right after them lost it again: 1,327 and 1,266 tok/s for 1,413 and 1,327, each pair at the same place of its sitting,
so that the eighteen requests took 44.85 and 46.53 s for 44.85 and 46.91. With one thread copying the reads ran at 1,402
again. Why the reads lose was not found. One thread copies on Windows, as before.

The record below is of 2026-12-13.

A served context holds one conversation. A client that interleaves two of them has each switch read the other's whole
prompt again from where they part: in a Claude Code session on Qwen4-35B-A3B on the RX 9070 XT (2026-12-10), the main
agent and its side requests differed at token 11, before the checkpoint at the system text's end, and 14 reads from
zero took 433 s of the session's 585 s of prompt reading. `limits.md` says so: "a second conversation between two
requests of the first overwrites the first's positions". This parks the context in RAM when a prompt would throw it
away, and takes it back when its conversation returns.

Measured on the RX 9070 XT (Adrenalin 32.0.31044.16), Ryzen 9 5900X, 32 GB DDR4, on main `f54d529` (0.1.11) with
this change; UD-IQ4_XS as the app's word starts it.

## What it does

`engine/src/qwen4/park.rs`: `park` copies a context into RAM: every attention layer's keys and values of positions
0..pos (from byte 0 of the shared buffers, `key_bytes` a position), the indexer's pooled keys of their blocks, the
drafting head's cache likewise, and what a checkpoint carries at pos (`carried`: the recurrent layers' state, the
n-gram history, the block's raw keys, the head's residual); and the checkpoints past the place the next prompt keeps,
so that a conversation taken back can still go back a little within itself. `unpark` makes the keys' room
(`make_room`) and writes the same bytes back to the same places; what written tokens used (`written`, which ranks a
piece's trades) stays the engine's across a switch.

The bytes go to the process's own pageable memory (a `Vec`, reserved with `try_reserve`: no RAM, no park), copied
through one 64 MB staging buffer the GPU sees, a chunk at a time. Memory the GPU sees (`Gpu::host`) does not do:
Windows takes it from its budget of RAM shared with the GPU, where the store and the scratch already are, and a
first build that parked 2.27 and 1.45 GB there had its next submission fail ("Queue::submit: Not enough memory left").

`engine/src/server/park.rs`, before each read: a parked conversation that holds 1,024 tokens of the prompt more than
the context does is taken back, the context parked in its place; a prompt that throws away 1,024 tokens of the
context or more parks it. The server parks only where all parked contexts stay within `KEYHOLE_PARK_GB` (8 unless
set) and 1.5 GB of physical RAM stays available (`GlobalMemoryStatusEx`), the oldest leaving first; else the log says
it did not park and why, and the context is overwritten as before. N parked at most (`KEYHOLE_PARK=N`); 0, the
default, is the server as before. A parked conversation's own turns render its requests as the context's do.

**Where it never parks**, said once at the server's start: `--shed` (its edge is the conversation the context holds),
`KEYHOLE_KVRAM` in use (old positions live in its own pools, which this does not copy), and the never-waiting mode. A
picture seen after a park turns parking off from then on and lets the parked contexts go (the rotary table's rows
follow the pictures' places for good); a context that holds pictures is not parked. Each is logged.

## The same bits

`run` on the code prompt (1,354 tokens), 64 tokens written, greedy, `--still --batch 256 --vram-gb 9`; main's run
kept (`--save`), each other run following it (`--follow`): the share of the same most likely token, and the mean KL.
`KEYHOLE_PARK_PROBE=FILE` parks the context after the prompt, reads another conversation's 2,000 tokens from position
0, takes the first back, then writes.

| Run | Same token | KL |
|---|---|---|
| main, again | 100% | 0.00e0 |
| this change, parking off | 100% | 0.00e0 |
| this change, parked and taken back | 100% | 0.00e0 |
| this change, parked and taken back, `KEYHOLE_KV16=1` (against main with it) | 100% | 0.00e0 |
| with the head (`--draft 8`): main again | 100% | 6.67e-13 |
| with the head: this change, off; parked and taken back | 100% | 1.14e-12; 9.52e-13 |

With the head the runs of one build do not repeat to the bit between processes (main against main, 6.67e-13); this
change's are within that, and every text is the same. Parking 1,354 positions took 0.19 GB (0.16 with 16-bit keys),
0.07 to 0.09 s each way.

Main's speed is not touched: the code reply with the head, 600 tokens, three rounds alternated in one job, main
115.89, 115.40, 113.29 tok/s, this change (parking off) 131.91, 118.87, 116.67, the same text. `cargo test
--release`: main 224 passed, this change 229 (`qwen4::tests::parking_refuses_what_it_cannot_copy`,
`server::park::tests::*`), 1 ignored each, none failed.

## A Claude Code-style session

Two conversations served in turn, 12 requests: a main agent (a system text of `CONTRIBUTING.md`, four tools, the
README and `docs/limits.md` as its first turn, slices of source files as tool results, up to 256 tokens a reply; its
prompt grows from 14,153 tokens to 49,000 to 62,000) and side requests that differ from token 11 on (slices of
`docs/prior-art.md` to summarise, 48 tokens), in the order M S M M S M S M M S M S. `engine serve` with the head,
`--ctx 131072`, `KEYHOLE_KV16=1`, `--ram-gb 12`, greedy; peaks sampled every 1.5 s.

| | parking off | `KEYHOLE_PARK=1` |
|---|---|---|
| the session, at the client | 270.8 s | 116.7 s |
| prompt tokens read of those sent | 272,942 of 345,344 | 70,961 of 291,371 |
| the main conversation's last turn | 64.8 s (62,033 tokens) | 8.0 s (49,073 tokens) |
| written, mean of the 12 replies | 82.4 tok/s | 92.2 tok/s |
| switches parked and taken back | | 9 of 9, 0.27 to 1.36 s each |
| the PC's RAM available, least | 4.88 GB | 3.37 GB |
| the engine's VRAM, most | 12.15 GB | 11.93 GB |

The two sessions' replies, and so their later prompts, differ: a prompt read from zero goes in other pieces than one
read on from a context taken back, which moves the last bits. A parked context's size, fitted on the parks: 29.9 KB
a position and 0.39 GB with 16-bit keys; 50.4 KB and 0.46 GB with 32-bit keys (measured the same way on this PC before
0.1.11): a conversation of 40,000 tokens takes 1.6 or 2.5 GB.

**RAM on a 32 GB PC.** With `--ram-gb 16` the same session left 0.6 to 1.9 GB of RAM available while serving (the
desktop's other programs held some 14 GB), under the 1.5 GB a park keeps free: the server refused most parks there,
and none failed. `--ram-gb 12` left 4.9 GB (the run above). What the store's 4 GB less costs a session was not
measured on this build. On such a PC: `KEYHOLE_PARK=1 KEYHOLE_KV16=1` and `--ram-gb 12`.

## On the reference PC

The same change on the reference PC (RX 7900 GRE, Ryzen 7 7800X3D, 32 GB DDR5; `results/rig.json`), on its main of
2026-12-13, UD-Q5_K_M. Without `KEYHOLE_PARK`: no new warning in the build, `cargo test --release` 230 passed and none
failed, `servecheck` 27 of 27, and the gates print their hashes (UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS
`ccedd55e2892fec9`). The probe as above, the build before the change kept, this one following it; the other
conversation is 2,000 tokens of other text:

```
$E run $MU5 engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 64 --ctx 32768 --still --batch 256 --vram-gb 9 [--head $HEAD4] --save KEPT.bin   # the build before
[KEYHOLE_PARK_PROBE=OTHER.bin] $E run $MU5 engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --ctx 32768 --still --batch 256 --vram-gb 9 [--head $HEAD4] --follow KEPT.bin
```

| Run | Same token | KL | Written |
|---|---|---|---|
| the build before | | | 60.34 tok/s |
| this change, parking off | 63 of 63 | 0.00e0 | 60.15 tok/s |
| this change, parked and taken back | 63 of 63 | 0.00e0 | 59.94 tok/s |
| with the head: the build before | | | 87.38 tok/s |
| with the head: this change, parking off | 63 of 63 | 0.00e0 | 87.46 tok/s |
| with the head: this change, parked and taken back | 63 of 63 | 0.00e0 | 87.71 tok/s |

Here the runs with the head repeat to the bit, and every text is the same. Parking the 1,354 positions took 0.190 GB
(0.195 with the head) and 0.04 s each way. With the copy back into the GPU bound-checked (the commit after this
change), parked and taken back again: 63 of 63 and KL 0.00e0, plain and with the head. Where the app runs an exact Qwen4-35B-A3B word at a context past 131,072,
`KEYHOLE_KVRAM` is on and nothing is parked.

## Not checked

- Three side requests or more in a row, each with 1,024 tokens of its own or more: with `KEYHOLE_PARK=2` the third parks
  the second, and the long conversation, by then the one parked the longest, leaves and is read whole at its next
  request. The two sessions of Copilot's at hand have one or two in a row.
- A real Claude Code session with it (the session above is scripted), on either PC; more than two conversations, or
  `KEYHOLE_PARK=2`.
- A switch that takes a context back and parks the live one counts the RAM before the one taken back is let go, so both
  must fit at once: conservative, not measured how often that refuses.
- What paging would do to a parked context; the check keeps 1.5 GB free so that it does not happen.
