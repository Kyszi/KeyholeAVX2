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
taking them back 0.022 s (0.08 s each way since parked bytes go through a staging buffer, below).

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

## Where it parks, and where it does not (the guards)

Parking is off, and the server says why once at its start (`server::park::off`, `qwen4::park::refused`), under
`--shed` (its edge is the conversation the context holds) and with `KEYHOLE_KVRAM` in use (its old positions live
in its own pools, which parking does not copy). A picture seen after conversations were parked turns parking off
from then on and lets them go, logged: the rotary table's rows follow the pictures' places for good. A context
that holds pictures is not parked where a prompt throws it away (`plan`), and that is logged. Served on the RX 9070
XT with `KEYHOLE_PARK=1` and two conversations: `--shed 49152` and `KEYHOLE_KVRAM=1 --ctx 131072` parked nothing;
with `--vision` two contexts were parked, then a picture's request let the parked one go. `KEYHOLE_KVRAM=1` at
`--ctx 65536` is not in use (its 20,480 slots hold 81,920 positions), and parks, rightly. Unit tests:
`qwen4::tests::parking_refuses_what_it_cannot_copy`, `server::park::tests::{parking_is_off_where_it_cannot_be_exact,
a_context_that_holds_pictures_is_never_parked, a_park_never_passes_the_cap_or_the_free_ram}`.

## RAM: pageable, capped, and checked

The first build kept parked contexts in memory the GPU sees (`Gpu::host`), which Windows takes from the budget of
RAM shared with the GPU, where the expert store and the scratch already are. In a served session at `--ram-gb 16`
and 32-bit keys, parking 2.27 and 1.45 GB that way made the next submission fail ("Queue::submit: Not enough memory
left"), and the engine panicked. Now a parked context is the process's pageable memory (a `Vec`, reserved with
`try_reserve`: no RAM, no park), copied out and back through one 64 MB staging buffer; checkpoints too, their
buffers going back to the engine's spare. The server parks only where all parked contexts stay within
`KEYHOLE_PARK_GB` (8 unless set) and 1.5 GB of physical RAM stays available (`GlobalMemoryStatusEx`), the oldest
leaving first; else the log says it did not park and why, and the context is overwritten as without parking.

A parked context's size, fitted on the parks of the sessions below: **50.4 KB a position and 0.46 GB with 32-bit
keys, 29.9 KB and 0.39 GB with `KEYHOLE_KV16=1`** (the head's cache and the recurrent state included): 40% less a
position. A conversation of 40,000 tokens takes 2.5 GB, or 1.6 GB with 16-bit keys.

## A Claude Code-style session, and the RAM it leaves

Two conversations served in turn, 12 requests: the main agent (a system text of `CONTRIBUTING.md`, four tools, the
README and `docs/limits.md` as its first turn, real file slices as tool results, up to 256 tokens a reply; its
prompt grows from 14,603 to 55,000 tokens) and side requests that differ from token 11 on (slices of
`docs/prior-art.md` to summarise, 48 tokens); M S M M S M S M M S M S. The app's word (UD-IQ4_XS, the head, `--draft
8`), `--ctx 131072`, greedy. Peaks sampled every 1.5 s (the engine's working set and VRAM, the PC's available RAM):

| Run | Session | Prompt tokens read | Written tok/s (mean) | Parks | Least RAM available | Engine VRAM |
|---|---|---|---|---|---|---|
| off, 32-bit keys, `--ram-gb 16` | 334.6 s | | 73.0 | | 0.61 GB | 12.78 GB |
| on, 32-bit, `--ram-gb 16` | 258.9 s | | 82.8 | 0 of 9 (no RAM) | 1.32 GB | 12.47 GB |
| off, KV16, `--ram-gb 16` (two runs) | 297.1, 310.5 s | 249,682, 253,615 | 73.5, 73.6 | | 1.10, 0.60 GB | 12.43, 12.21 GB |
| on, KV16, `--ram-gb 16` | 186.3 s | 164,893 | 88.3 | 3 of 9 | 0.90 GB | 12.18 GB |
| off, KV16, `--ram-gb 12` | 263.1 s | 247,903 | 76.5 | | 5.09 GB | 12.31 GB |
| **on, KV16, `--ram-gb 12`** | **119.5 s** | **76,996** | **95.7** | **9 of 9** | **2.62 GB** | 12.39 GB |

On this PC (32 GB; the desktop's other programs held some 14 GB) `--ram-gb 16` leaves 0.6 to 1.9 GB available while
serving, under the 1.5 GB a park keeps free, so parking seldom happens there: safe, and of little use. With
`--ram-gb 12` every switch parked and took back (0.31 to 1.37 s), the main agent's 55,000-token turn took 19 s for
59, and the session 55% less time; the store's 4 GB less cost this session nothing measurable (263.1 s off, against
297.1 and 310.5 at 16). **To use parking on a 32 GB PC: `KEYHOLE_PARK=1 KEYHOLE_KV16=1` and `--ram-gb 12`.** Where a
switch both takes a context back and parks the live one, the free RAM is counted before the one taken back is let
go, so both must fit at once: conservative.

## Not changed by it

Off (the default), the engine is main's: the code prompt, 64 tokens, `--still --batch 256 --vram-gb 9`, main's run
kept and this branch's following it, KL 0.00e0, the same text; the code reply with the head, 600 tokens, three
rounds alternated: main 107.56, 112.49, 110.71 tok/s, this branch 109.96, 117.19, 108.45, the same text.
Parking with the head on (`KEYHOLE_PARK_PROBE`, as above): KL 3.63e-13, 6.99e-13 and 6.49e-13, where two runs
without parking following the same kept run gave 3.58e-13 and 5.04e-13: the head's path does not repeat to the bit
between processes with this build, parked or not, and the text is the same. Without the head every form is 0.00e0
(32 bits, KV16, KV8). `cargo test --release`: 239 passed, 1 ignored.

## Not checked

- A real Claude Code session with it; more than two conversations; slots past one (`KEYHOLE_PARK=2`) at this RAM.
- What paging does where a parked context is paged out (the check keeps 1.5 GB free so that it is not).
