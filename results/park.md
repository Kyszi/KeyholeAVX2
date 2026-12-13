# Conversations parked in RAM (`KEYHOLE_PARK=N`, off by default), on the RX 9070 XT (2026-12-13)

Branch `feat/park`. A server whose client interleaves two conversations read each one's whole prompt again at every
switch: in a real Claude Code session on the 35B (the app's `results/cache/code.log`, 2026-12-10) the main agent and
its side requests differed at token 11, before the checkpoint at the system text's end, and 14 reads from zero took
433 s of the session's 585 s of prompt reading. `limits.md` named it: "a second conversation between two requests of
the first overwrites the first's positions".

## What it does

`engine/src/qwen4/park.rs`: `park` copies a context into RAM (every attention layer's keys and values of positions
0..pos from the shared buffers, the indexer's pooled keys, the drafting head's cache, and what a checkpoint carries
at pos: the recurrent layers' state, the n-gram history, the block's raw keys, the head's residual); `unpark` makes the
keys' room (`make_room`) and puts the same bytes back in the same places. What written tokens used (`written`) stays
the engine's across a switch.

`engine/src/server/park.rs`, before each read: a parked conversation that holds 1,024 tokens more of the prompt than
the context does is taken back, the context parked in its place; a prompt that throws away 1,024 tokens of the
context or more parks it as it goes back; the oldest leaves past N. What the context shares with the prompt stays
where it is, and the checkpoints past it go with the parked context. A parked conversation's own turns render its
requests as the context's do. Not parked: `KEYHOLE_KVRAM` (its old positions live in its own pools), a context that
has seen a picture, the never-waiting mode, and `--shed`.

## Exact

`run` on the code prompt (1,354 tokens), 64 tokens written, greedy, `--still --batch 256 --vram-gb 9`: a cold run
kept (`--save`), then with `KEYHOLE_PARK_PROBE=FILE` (park, read another conversation of 2,000 tokens from position 0,
take the first back, write) following it (`--follow`):

| Keys and values | Same most likely token | KL |
|---|---|---|
| 32 bits | 100% | 0.00e0 |
| `KEYHOLE_KV16=1` | 100% | 0.00e0 |
| `KEYHOLE_KV8=1` (against a cold KV8 run) | 100% | 0.00e0 |
| 32 bits, the head on (`--draft 8`) | 100% | 0.00e0 |
| 32 bits, moves on (no `--still`, batch 1,024) | 100% | 3.78e-13 (a cold run against a cold run: 5.55e-14) |

With moves on, the other conversation's read moves other experts into VRAM, and which experts the GPU computes
moves the last bits (`CONTRIBUTING.md`): the text is the same. Parking 1,354 positions took 0.190 GB and 0.038 s,
taking them back 0.022 s.

## A served session of two conversations

`engine serve` with the app's word (UD-IQ4_XS, the head, `--ctx 65536 --ram-gb 16`), two conversations taking
turns: A (its system text, then slices of 24,000 characters of `docs/negative-results.md`) and B (another system text,
12,000 characters of `docs/prior-art.md` a turn), each request the conversation so far, 24 tokens written, greedy;
A1 B1 A2 B2 A3 B3 A4 B4. Seconds a request, at the client:

| Run | A1 | B1 | A2 | B2 | A3 | B3 | A4 | B4 | In all | A2 to B4 |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 13.6 | 5.8 | 22.9 | 11.3 | 35.0 | 17.1 | 48.8 | 23.2 | 177.7 | 158.2 |
| off | 11.5 | 4.4 | 16.8 | 8.8 | 28.2 | 12.8 | 36.9 | 16.9 | 136.3 | 120.3 |
| off | 12.3 | 5.3 | 19.6 | 8.3 | 26.4 | 13.0 | 38.2 | 16.9 | 140.0 | 122.5 |
| `KEYHOLE_PARK=1` | 11.6 | 5.1 | 16.3 | 6.5 | 12.1 | 6.5 | 14.9 | 11.3 | 84.4 | 67.6 |
| `KEYHOLE_PARK=1` | 17.4 | 5.2 | 9.0 | 5.4 | 12.9 | 6.9 | 13.4 | 7.6 | 77.7 | 55.1 |

Off, every request after A1 kept 13 tokens and read the rest (A4: 33,046 tokens in 36.9 to 48.6 s). Parked, each
kept its whole conversation so far and read its new turn (A4: 24,457 kept, 8,644 read). A switch (park and take back)
took 0.10 to 1.65 s, growing with what is parked: 2.14 GB at 33,125 tokens and 0.19 GB at 1,354: about 61 KB a position (32-bit keys, the head's cache) and
some 0.1 GB of state. The replies wrote 92 to 151 tok/s after a switch, as without parking (96 to 158); a build
that put `written` back to the warm-up's at each switch wrote 50 to 81, which is why it stays. Two replies of the
parked runs wrote 16 and 19 tok/s, one of them A1, which no switch precedes: the PC's own noise (other programs held
1.3 GB of VRAM and some CPU).

## Not checked, and what it costs

- Parked contexts take pinned RAM: 2.14 GB for 33,000 tokens. With 32 GB and `--ram-gb 16` the engine's private memory
  reached 30.3 GB on its own; a long parked context then competes with the rest of the PC. One slot is the setting
  measured.
- A real Claude Code session with it; more than two conversations; a prompt that shares a long prefix with both.
- The time of a switch is mostly the RAM's allocation (2.14 GB in 1.6 s, where the copy over the link is some
  0.2 s): parked buffers are made anew each time.
