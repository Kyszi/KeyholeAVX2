# The delta rule by chunks from 128 positions (Strata's threshold)

Branch `strata/delta-chunk-128`. One number changes: a run computes the delta rule of the 30 linear-attention
layers by chunks (`qwen4_kernels/delta_chunk.rs`) from 128 positions on, where main starts at 512.

**Merged as an opt-in.** Exact mode's default must not move, and pieces of 128 to 511 positions would, so main
keeps 512 and the branch's number is `KEYHOLE_DELTA_CHUNK_FROM=128`; what follows describes the branch as it was
written, as an engine that has 128 by default.

## Why

Strata's chunked GDN (`STRATA_GDN_CHUNKED`, its `docs/GDN_CONTRACT.md`) starts at 128 positions, chunks of 32.
Keyhole has had the same WY-form chunks since 2026-12-12 (results/qwen-read.md, "A long piece's delta rule by
chunks"): a piece of 2,048 took 0.101 ms a position for the delta rule one position after another and 0.025 by
chunks, and the read of 50,000 tokens on UD-IQ4_XS went from 1,231.47 to 1,441.09 tok/s. Main keeps the chunks to
pieces of 512 or more so that every gate prints its hash as before, not because shorter pieces were measured
slower. A chat's turns and a tool's results are often pieces of 128 to 511 (the ones of 150 to 300 in a session
read at 669 to 818 tok/s), and those still walk one position after another.

## What it changes in the output

Pieces of 128 to 511 positions compute the delta rule in another order, so their bits are not main's: the
chunks are nearer f64 than the walk in the unit test (`delta_rule_by_chunks_as_written_down`), and a long read
with them followed the walk at a KL of 1.05e-2 (results/qwen-read.md). Steps, checking runs, and pieces under 128
(every gate's, pieces of 46) are main's bits. **The reply text can change** wherever a piece of 128 to 511 is read.

The same is possible on main with `KEYHOLE_DELTA_CHUNK_FROM=128`; the branch only makes it the default, so that
it can be timed as an engine of its own.

## What was checked, and where

No GPU was available where this was written, so **nothing was timed.** `cargo check --release --target
x86_64-pc-windows-gnu --all-targets`: no errors, no warnings. The chunk kernels' unit test passes on llvmpipe over
75 and 1,024 positions (on main's code; this branch does not touch the kernels).

## To measure it on the RX 9070 XT

A prompt of a few hundred tokens (a tool's result, or the first 300 tokens of a long prompt), then a long one,
one job at a time on the card, each time with main's engine against this branch's:

```
ENV="KEYHOLE_KV16=1 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share" \
A=main/engine/target/release/keyhole-engine.exe B=delta-chunk-128/engine/target/release/keyhole-engine.exe \
MODEL=Qwen4-35B-A3B-UD-IQ4_XS.gguf WARM=engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT=short-300.bin \
ARGS="--ctx 32768 --batch 1024 --ram-gb 16" TOKENS=100 ROUNDS=4 bash results/strata/ab.sh
```

Without a second build: `A=B=` main's engine and `B_ENV="KEYHOLE_DELTA_CHUNK_FROM=128"`. With `--batch 256` a
long prompt is read in pieces of 256, every one of them in the range this changes.
