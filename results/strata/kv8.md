# Keys and values in 8 bits (`KEYHOLE_KV8`, opt-in), after Strata's `--kv int8`

Branch `strata/kv8`. Off unless `KEYHOLE_KV8` is set (and not 0): without it every kernel's source and every
size is what main has, so exact mode's bits do not move. With it the output is **not** exact mode's, nor
`KEYHOLE_KV16`'s.

## What it does

Strata files its keys and values as signed bytes with one scale for every 64 values (`--kv int8`; its
`docs/INKLING_KV.md` gives a KL of 0.0070 against fp16 on its own model, and its 1,407 tok/s run on the RX 9070
XT used it). This branch does the same in Keyhole's attention:

- `PREP` folds each 64 dims' largest magnitude in workgroup memory, files it as the group's f32 scale, and packs
  four dims a word with `pack4x8snorm(v / scale)`: a dim is a byte of -127 to 127.
- `ATT_SCORES`, `ATTEND`, `ATTEND_CLASS` and `ATTEND_GROUP` read four dims as `unpack4x8snorm(word) * scale`
  (`k::kv8`, a rewrite of their sources as `k::kv16` is one).
- A position's key of one key head is 68 words (64 of bytes, 4 scales): 272 bytes, where 16 bits take 512 and
  32 bits 1,024. `layout::kv_words` gives that size to the VRAM ledger, `KEYHOLE_KVRAM`'s pools in RAM, its
  cache's staging blocks and the long-context checks.

At Qwen4-35B-A3B's shapes (10 sparse layers, 2 key heads of 256 dims), every position's keys and values, by
arithmetic on those sizes:

| context | 32 bits | `KEYHOLE_KV16=1` | `KEYHOLE_KV8=1` |
|---|---|---|---|
| 262,144 | 10.74 GB | 5.37 GB | 2.85 GB |
| 524,288 | 21.47 GB | 10.74 GB | 5.70 GB |
| `KEYHOLE_KVRAM`'s VRAM cache (20,480 slots, 81,920 positions) | 3.36 GB | 1.68 GB | 0.89 GB |

So where it may pay: the VRAM (or, with `KEYHOLE_KVRAM`, the RAM pool) the keys give back goes to experts, and
`KEYHOLE_KVRAM`'s gathers over the link carry 53% of 16 bits' bytes. With 8 bits a context of 262,144 may fit
VRAM without `KEYHOLE_KVRAM` at all, or the cache may hold about 1.9 times the slots in the same VRAM
(`KEYHOLE_KVRAM_SLOTS`). Each byte read back costs an unpack and a multiply more, so a read that does not wait on
memory can be slower.

## What was checked, and where

No GPU was available where this was written (a Linux container with Mesa's llvmpipe as its Vulkan device), so
**no speed was measured and no model was run.** Checked:

- `keys_and_values_in_8_bits` (`engine/src/qwen4_kernels/tests.rs`) on llvmpipe: every 8-bit kernel compiles,
  and so do their cache forms (`kvram_prep`, `kvram_attend`); `PREP`'s scales are each 64's largest magnitude to
  the bit, and every dim is within half a step (scale / 254) of what 32 bits file; on keys and values that bytes
  and scales hold exactly, `ATTEND`, `ATTEND_CLASS` then `ATTEND_JOIN`, and `ATTEND_GROUP` give what the 32-bit
  kernels give within 1e-5. The test fails if a word's bytes are packed out of order, or if a key's or a value's
  scale is read from the wrong group (each tried by hand).
- The whole library's tests on llvmpipe (on a Linux port of this branch's code): 224 pass; the one that fails,
  `store::tests::linux::a_lock_past_the_limit_fails`, fails without this change too (the container runs as root).
- `cargo check --release --target x86_64-pc-windows-gnu --all-targets` on this branch: no errors, no warnings.

**Not checked:** a load or a run of the model with the switch; its speed; its distance from 16 bits (KL); the
drafting head's layer with it (its cache takes the same kernels and sizes); `KEYHOLE_KVRAM` past its cache's
rows with it (the cache kernels compile; their table and pool are sized by `kv_words`).

## To measure it on the RX 9070 XT

Build this branch's engine and main's side by side, then, with your usual switches in `ENV`, a long prompt in
`PROMPT` (tokens as little-endian u32, as the engine's `run` reads them), and one job at a time on the card:

```
ENV="KEYHOLE_KVRAM=1 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share" \
A=main/engine/target/release/keyhole-engine.exe A_ENV="KEYHOLE_KV16=1" \
B=kv8/engine/target/release/keyhole-engine.exe  B_ENV="KEYHOLE_KV8=1" \
MODEL=Qwen4-35B-A3B-UD-IQ4_XS.gguf WARM=engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT=long.bin \
ARGS="--ctx 262144 --batch 1024 --ram-gb 16" TOKENS=200 ROUNDS=2 bash results/strata/ab.sh
```

It prints each run's prompt and reply tok/s, their means, and whether B's reply is A's word for word. With 8 bits
the reply may differ; to see by how much, run it again with `SAVE=1`: B then writes A's tokens and prints the share
of the same most likely token and the mean KL against A's logits. Worth a run too: `B_ENV="KEYHOLE_KV8=1
KEYHOLE_KVRAM=0"` (262,144 positions' keys in VRAM, 2.85 GB) and `B_ENV="KEYHOLE_KV8=1 KEYHOLE_KVRAM_SLOTS=38550"`
(about the VRAM of 16 bits' default cache).
