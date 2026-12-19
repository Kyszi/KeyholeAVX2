# The GPU reset on Linux when the card fills during a pass (an RX 9070 XT, 2026-12-17 and 18)

**Status:** found and measured on one PC, an RX 9070 XT 16 GB with a Ryzen 9 5900X and 32 GB of DDR4 (the
second PC of [rx9070xt.md](rx9070xt.md)), under CachyOS: kernel 7.3.9-1-cachyos, Mesa 26.3.2 (RADV GFX1201),
amdgpu's `lockup_timeout` 10000. The file is UD-IQ4_XS with the drafting head's 4-bit copy, as the app starts it
(`qwen4-35b-iq4xs`, KEYHOLE_SPARE_GB 0.6). The reset was reproduced on 2026-12-17. On 2026-12-18 it could not be
made to happen at all, by any engine, and what was measured that day is below as it came out.

## What happens

On 2026-12-17, while the code reply was written, the kernel reset the GPU's graphics ring many times:

```
amdgpu 0000:28:00.0: ring gfx_0.0.0 timeout, signaled seq=4321477, emitted seq=4321480
amdgpu 0000:28:00.0:  Process keyhole-engine pid 190437 thread keyhole-engine pid 190437
amdgpu 0000:28:00.0: Ring gfx_0.0.0 reset succeeded
```

The engine survived the reset but never wrote again. Its main thread spun at 100% of a core in
`Gpu::wait_for_gpu`, because the event it waits for was never set. In the app, `/health` then says busy forever.

`lab/linux-reset/vrampress.c` takes VRAM in 128 MB blocks beside a running engine and draws to it every 200 ms, so
amdgpu has to keep it resident. A desktop program behaves the same way. It is started 11 s into an engine `run`,
which is about the start of the reply. `lab/linux-reset/threadwatch.py` reads every engine thread's state and `wchan`
every 0.1 s. Every run that reset showed the same sequence:

1. The engine's main thread entered the kernel in a submission and slept in `drm_exec_lock_obj` for 10 s
   (96 samples in a row, 0.1 s apart).
2. vrampress's own submission was held for the same time ("a fill took 10.34 s"). It was making room by evicting
   one of the engine's buffers. The eviction holds that buffer's lock until the buffer is idle, which means until
   the engine's running GPU work ends.
3. That GPU work was waiting (`Gpu::wait_for_cpu`, `vkCmdWaitEvents`) for an event the main thread sets once its
   CPU experts are summed. The main thread could not get there, because it was waiting for the lock.
4. Nothing moved until amdgpu's 10 s lockup timeout reset the ring, and the engine's GPU work was lost with it.

So the engine's pass, where GPU work waits inside a submission for an event the CPU sets while the CPU submits
more, deadlocks against amdgpu's eviction. On Windows the memory manager moves the memory without this lock
([qwen-vram.md](qwen-vram.md) saw stalls there, not resets).

Three things filled the card on this PC:

- **Another program.** A browser opening a video takes about 1.2 GB.
- **A budget that counts other programs' memory as free.** Right after another program has filled the card, the
  desktop's programs hold part of their memory in RAM. VK_EXT_memory_budget counts that memory as free. A load at that
  moment read a budget of 16.82 to 17.10 GB instead of about 15.2, took the room, and was overcommitted once the
  desktop drew again.
- **The engine itself.** With KEYHOLE_VRAM_WATCH=8, VRAM grew by another 0.12 GB (checking runs made ahead up to 3
  positions) to 0.28 GB (up to 8) in a reply's first passes, as each new length of checking run allocated its
  command memory. Most of that allocation happened inside the mid-pass submission of a run made as it goes, which is
  the call that blocked above.

## The change

| what | where | switch |
|---|---|---|
| On Linux the VRAM budget is at most this process's use plus what is free once every program has its VRAM back: sysfs' `mem_info_vram_used` plus every other client's `amd-evicted-vram` (fdinfo, each `drm-client-id` once, the processes this user may read). It is counted at the device's opening, then once a second on a thread of its own, since reading another program's fdinfo takes that program's VM lock in amdgpu. | `gpu.rs`, `Held` | `KEYHOLE_VRAM_HELD=0`: the driver's budget alone |
| 0.4 GB is kept beside the spare for the engine's own growth, as the NVIDIA path already keeps 0.3. | `qwen4/open.rs` | `KEYHOLE_GROWTH_GB` |
| On Linux, checking runs of up to 8 positions have their commands made ahead (3 elsewhere), so no submission comes in the middle of a written pass with `--draft 8`. | `qwen4/encode.rs`, `made_runs` | `KEYHOLE_MADE_RUNS` |
| An event the GPU has not set for 30 s ends the engine with one line, through `stop::fatal` (`TIMEOUT`), where it spun forever. | `gpu.rs`, `wait_for_gpu` | `KEYHOLE_GPU_WAIT_S` (0: forever) |

None of these touches a kernel or a sum.

## The gates (2026-12-18, this branch against upstream main `2af207d`, the same PC)

The lab's reference was run on this PC for UD-IQ4_XS and Flash-Next's IQ4_NL file (`lab/qwen4.py run` then
`model-check` and `expert-check`; CPU torch 2.16). The model checks' warm-up was the tracked
`engine/fixtures/qwen4-35b-warm-wiki-1200.bin`, because `$C4/warm-wiki-300.bin` is not on this PC. So the hashes are
this PC's. The table compares the two builds, not this PC with the reference PC.

| gate | main `2af207d` | this branch |
|---|---|---|
| `cargo test --release --offline` | 295 + 6 passed | 295 + 6 passed |
| tokenizer, chat format | 329 of 329, 27 of 27 | the same |
| UD-IQ4_XS, `verify --vram-gb 9 --still` | 1,840 of 1,840 picks, KL 1.7e-9, `94a5d340750dce26` | the same |
| the same, `--batch 46` | `234309564319701c` | the same |
| the same, without `--still` | `12f558311eb81af6` | the same |
| UD-IQ4_XS, `back ... --vram-gb 9 --still --batch 4 --tokens 8 --at 40` | 9 of 9 rows the same bits, `39ab1607268315a7` | the same |
| the same at `--vram-gb 5`, without and with `--head` | `4f9ba687c01bdbcd` both | the same |
| UD-IQ4_XS, one expert at layers 5, 20, 35 | 6.31e-7, 6.84e-7, 7.88e-7 | the same |
| Flash-Next, one expert | 8.07e-7 | the same |
| Flash-Next, `verify --vram-gb 9 --still` | 2,208 of 2,208 picks, KL 1.5e-9, `363cb9133126888f` | the same |
| the same, `--batch 46`; without `--still`; `--batch 46 --trades 0` | `2eb3233a9c05aacb`, `e0a67ce555979198`, `310c617ffd7ecc89` | the same |
| Flash-Next, `back` at `--vram-gb 9`; at 5, without and with `--head` | `7113a56b2559c6e7`; `f61a625c397bff85` both | the same |
| the code reply, 600 tokens, the app's flags | `6c27cc72e1f3` (twice) | the same (twice) |
| `node app/tests/claude-tools.mjs` | | `ok` |

Not run: the sparse-attention gate (its `QA-TOKENS.json` is not tracked), `kbench rewrites` (kbench is Windows only),
and the hashes against the reference PC's table (another warm-up and another driver).

## The resets, before and after

On 2026-12-17, on upstream `f04169e` and this change on it (the same code but for `stop::fatal`, which upstream
added later), resets were counted in the kernel's log:

| test | upstream | this change |
|---|---|---|
| the code reply, 3,000 tokens, runs back to back, the desktop as it was (1.5 to 2.0 GB of other programs' VRAM) | 2 of 3 runs reset | 0 of 8 |
| beside vrampress taking 1.28 GB at the reply's start | 2 of 2 reset | 0 of 3, and 0 of 6 with the build before the growth room |
| vrampress taking 3 GB, KEYHOLE_SPARE_GB 0.4 | 4 of 10 reset (runs made ahead up to 3) | 1 of 12 (runs made ahead up to 8) |

On 2026-12-18 the same tests gave **no reset on any engine**: 16 runs back to back (8 of each build), 14 beside
1.28 to 2 GB (2 of them with release 0.1.19's own engine), 4 beside 3 GB at spare 0.4, and 4 beside 1.28 GB with the
desktop's live wallpaper running as on the 17th. The kernel, Mesa and boot were the same, and what differed is not known. So there is no
measurement of this rebased build stopping a reset that upstream's main still makes.

What 2026-12-18 did measure, with the code reply and the app's flags:

- **Written beside a light desktop, back to back, in turn** (`ABAB`, `BABA` twice): main 279.55 tok/s median
  (n = 7; one more run moved into RAM by amdgpu at 133.44), this change 275.31 (n = 8). That is 1.5% less, p = 0.028.
  The growth room costs about 300 experts of VRAM, and runs made ahead up to 8 do not win it all back here. On the
  17th the same change on `f04169e` wrote 281.2 against 277.0, but those were small samples.
- **Beside vrampress taking 1.28 GB, where main's load came right after another engine's run** (so the desktop's
  memory was still out of VRAM): main loaded against a budget of 17.10 GB, amdgpu moved 2.0 to 2.5 GB of it into RAM
  (GTT up to 3.42 GB, 12 to 16 us a VRAM expert for 1.7), and it wrote 73.07 and 84.77 tok/s. This change's budget
  counted that memory, and it wrote 212.28 and 209.61 in the same jobs.
- **Beside 2 GB in the same order**, main's budget read 14.48 and 15.08 GB with no move into GTT. It still wrote
  82.35 and 74.13, with the layers up to their picks at 4.2 to 4.7 ms a token on the GPU's clock (1.7 when nothing
  presses). This change wrote 179.42 and 188.82, with 1.3 ms there. Why main's dense part slowed is not known.
- **Where main's load found the desktop's memory back in VRAM** (a 15 to 20 s pause first), both wrote about the
  same beside 1.28 GB: main 201.38 and 200.37, this change 208.23 and 212.35. Release 0.1.19's engine wrote 206.47
  and 203.93.
- **Beside 3 GB at spare 0.4, and beside the live wallpaper**, this change wrote 3 to 10% less (132.6 and 134.9
  against 144.2 and 141.3; 174.1 and 167.5 against 179.3 and 188.3), as it held 0.6 to 0.9 GB fewer experts in VRAM.

## What this does not do

It makes the deadlock less likely by keeping the card from filling. It does not remove it. A program that takes more
VRAM than the engine leaves free can still evict the engine's buffer during a pass: 1 of 12 runs reset under that on
the 17th. Removing it would need the engine never to wait for a lock in the thread that sets events a submission
waits for (a submission thread of its own, and the copy engine's moves likewise). That change is not made here.

## The commands

```
cc -O2 -o vrampress lab/linux-reset/vrampress.c -lvulkan
# one engine run with 1.28 GB taken 11 s in, the engine's threads watched:
$E run $MUX engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 1500 --ctx 32768 \
    --ram-gb 16 --head $HEAD4Q --draft 8 &      # with the app's variables (app/engine/modes.mjs) and KEYHOLE_TIMES=1
./vrampress 1280 128 11 40 &
python -I lab/linux-reset/threadwatch.py $(pgrep -n -x keyhole-engine) threads.txt
journalctl -k --since "-2 min" | grep -E "ring .* timeout|Process keyhole"
```

Every run went through `rig.sh`, at most five a job. The builds were run in turn within each job.
