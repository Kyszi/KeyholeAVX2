# Conversations parked in RAM (`KEYHOLE_PARK=N`, off by default)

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

- A real Claude Code session with it (the session above is scripted), on either PC; more than two conversations, or
  `KEYHOLE_PARK=2`.
- A switch that takes a context back and parks the live one counts the RAM before the one taken back is let go, so both
  must fit at once: conservative, not measured how often that refuses.
- What paging would do to a parked context; the check keeps 1.5 GB free so that it does not happen.
