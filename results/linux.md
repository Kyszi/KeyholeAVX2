# Linux on the RX 9070 XT: the gates, pictures and the app

**Status:** measured on 2026-12-12, one rig job at a time, on the second PC of
[rx9070xt.md](rx9070xt.md) (RX 9070 XT, RDNA4, Ryzen 9 5900X without AVX-512, 31 GiB of RAM),
booted into CachyOS (kernel 7.3, Mesa's RADV), branch `linux-app` with the picture decoder of
`engine/src/qwen4_vision.rs`. The expert RAM was not locked in any run (RLIMIT_MEMLOCK 8 MiB). No
Windows run on this card was made to compare with, and no run on the reference PC (`rig.json`).

Variables as in [README.md](README.md), with `E=engine/target/release/keyhole-engine` and the lab
run by a venv in `results/cache/.venv` (torch 2.15.0+cpu, numpy 2.5.5, Python 3.14.10).

## What holds

- The engine on Linux agrees with the lab's f32 reference as on Windows: Flash-Next's gate all
  2,208 picks the same, KL −1.3e-10; UD-IQ4_XS's all 1,840, KL −3.0e-10, the same most likely token
  at 46 of 46. The tokenizer (329 of 329) and the chat format (27 of 27) are as recorded.
- **A step and a prompt's batch do not give the same bits here.** A step and short runs of 2 to 8
  give one hash; batches of 9 to 46 another, the same on every run. On the reference PC both give the
  one recorded hash. Every pick and the KL are the same either way: what differs is rounding.
- Pictures are seen on Linux, through the engine's API and through the app (section "Pictures").

## The gates

The check files were made here by the lab (not tracked; `CONTRIBUTING.md`, "The gates"):

```
results/cache/.venv/bin/python -I lab/qwen4.py run $MFLASH $F/qwen-ref-prose-tokens.json $C/qwen-ref/prose-state 165   # 66 s, one job
results/cache/.venv/bin/python -I lab/qwen4.py model-check $C/qwen-ref/prose-state $C/model-check-qwen.bin             # 90,955,088 bytes, as recorded
results/cache/.venv/bin/python -I lab/qwen4.py run $MUX $F/qwen-ref-prose-tokens.json $CQ/iq4xs/state 160              # 59 s, one job
results/cache/.venv/bin/python -I lab/qwen4.py model-check $CQ/iq4xs/state $CQ/iq4xs/model-check-prose.bin             # 75,867,088 bytes, as recorded
```

UD-IQ4_XS's check file has the recorded size and another SHA-256 (`1c28588e...` here, `e37470bc...` in
[quants.md](quants.md)): the lab's f32 sums on this CPU and torch differ in their last bits. Its
warm-up, `$C4/warm-wiki-300.bin`, was cut from the tracked `engine/fixtures/qwen4-35b-warm-wiki-1200.bin`
(its header's token count set to 300 and its first 300 tokens' picks kept), and has the recorded
SHA-256 `11542464...`.

| Gate | Command | Here | The reference PC |
|---|---|---|---|
| Unit tests | `cargo test --release --offline --manifest-path engine/Cargo.toml` | 232 and 1 passed, 0 failed, 1 ignored (`keep.rs`, ignored on every system) | every line `0 failed` |
| Tokenizer | `$E tokcheck $MFLASH $F/qwen-texts.bin` | 329 of 329 | 329 of 329 |
| Chat format | `$E servecheck $MFLASH $F/qwen-requests.json $F/qwen-requests.bin` | 27 of 27 | 27 of 27 |
| Flash-Next, a step | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still` | 2,208 picks, KL −1.3e-10, `363cb9133126888f` | `f6619eb5c28cdb77` |
| the same, `--batch 2`, `--batch 8` | | `363cb9133126888f` | `f6619eb5c28cdb77` |
| the same, `--batch 46` | | `2eb3233a9c05aacb` | `f6619eb5c28cdb77` |
| the same without `--still` | | 2,208 picks, `e0a67ce555979198` | `17824bbef4fa73ec` |
| UD-IQ4_XS, a step | `$E verify $MUX $C4/warm-wiki-300.bin $CQ/iq4xs/model-check-prose.bin --vram-gb 9 --still` | 1,840 picks, KL −3.0e-10, `351aee71b486d447` (twice) | `ccedd55e2892fec9` |
| the same, `--batch 2`, `4`, `8` | | `351aee71b486d447` | |
| the same, `--batch 9`, `16`, `17`, `32`, `46` | | `2e59c139ed689541` (46 twice) | `ccedd55e2892fec9` (46) |

The other gates (the sparse attention, going back to a checkpoint, the 8-bit and other unsloth files,
one expert's `check`) were not run: their check files or models are not on this PC.

**Where the step and the batch part, ruled out.** UD-IQ4_XS, `--still --batch 46` against a step, each
run in a job of its own: the CPU's kernels (`KEYHOLE_SIMD=plain` and `avx2`: the same two hashes), the
loops written out (`KEYHOLE_UNROLL=1` and `0`: the same), the matrix units (`KEYHOLE_MMA=0`: the same),
the scratch (`--scratch-from 100000`) and its balance (`KEYHOLE_BALANCE=0`): `2e59c139ed689541` in all.
The Linux port changes no kernel and no sum: its engine changes are the file's opening, the store's
memory, thread pinning, signals and the adapter's choice (`git diff origin/main linux-app -- engine/src`).
The unit tests' own step-against-batch checks (`dense_products_of_a_step_and_of_a_batch`,
`experts_for_a_run_alone_and_by_expert`) pass on this driver. Not found: which kernel first parts
(a `KEYHOLE_TRACE` of each, compared row by row, would say), and whether Windows on this card parts
the same way ([rx9070xt.md](rx9070xt.md) ran no model gate there).

With the gate's warm-up replaced by the 1,200-token one, the step's hash changed from run to run
once: the first run after a build gave `f318c9568ae465a2`, the next four `94a5d340750dce26`; with the
gate's own warm-up, every repeated run gave the same hash.

## Pictures

Through the engine's API, `serve.sh qwen4-35b-iq4xs --port 8099 --ctx 8192` (`mmproj-F16.gguf`), one
picture a request, `temperature` 0: a PNG (`assets/screenshots/start.png`, 988 tokens), a JPEG of
320 x 240 (80) and a GIF of 377 x 177 (72) each described rightly; the vision part read in 0.74 s, the
first picture encoded in 1.02 s, each after in 0.12 s; VRAM at most 15.40 GB of a budget of 15.62.

Through the app: the release of `node app/release/pack-linux.mjs`, unpacked, its host driven by its own
API as its page drives it (`/api/app/start`, `/api/send` with `images` as the composer sends them,
`/api/app/stop`), mode `qwen4-35b-iq4xs`, a context of 32,768:

| Check | Result |
|---|---|
| the app says the model sees pictures (`status.sees`) | true |
| `assets/screenshots/chat.png` | "Keyhole (version 0.1.10) ... chatting with the Qwen4-35B-A3B model", 9.7 s |
| a JPEG of a remote control | "a black TV/set-top-box remote control ... on a light wooden desk", 1.4 s |
| a GIF of thread caches and a heap | "each thread has its own dedicated Thread Cache ... a single Central Heap", 1.6 s |
| "What is 2+2?" after them | "4" |
| the engine's log | 3 pictures, 1,140 of 3,245 tokens; the vision part read in 0.89 s |
| the Vision setting off: `status.sees`, a plain message, a picture | false; "4"; refused "this model does not see pictures" |
| a stop | 0.4 to 0.7 s, the engine's process gone |

The window itself (`./Keyhole`) opened on KDE Plasma (Wayland) and started its host; nothing was clicked
in it. The chat window sends every picture as a PNG it drew (`app/web/ui/composer.js`), so a JPEG
reaches the engine as PNG there and the `image` crate's JPEG decoder is not used.

The app's tests, `node app/tests/NAME.mjs`: `app`, `models`, `shell`, `skills`, `scratch` and
`claude-tools` passed; `host` failed where it runs `npm`, which this PC has not; `pane` failed on its
Windows paths (`C:\...` and drive letters, a test of Windows' paths); `page` and `app-page` need Edge or
Chrome, which this PC has not. The vision change touches no file under `app/`.

## The update in one click, and what the window hears

On 2026-12-17, on Ubuntu 26.04 under WSL2 on the reference PC: WebKitGTK 2.52.6, the window on a screen of Xvfb's. Vulkan
finds no GPU there, so no model was run.

**The update**, by clicks in a release's window: the folder of `node app/release/pack-linux.mjs` (0.1.18), its `models/` a
link to a folder of another file system, against a GitHub made for the test (a module in `NODE_OPTIONS` that answers for
`fetch`) with a pre-release 0.1.19 for Linux, which was the same release with one file more and one less. The Start page
offered 0.1.19. **Update** had it downloaded, checked and unpacked while the version that ran stayed as it was. **Restart
to update** put 152 files in place and moved the dropped one away; the old window's program had ended 1.75 s after the
click, and the new one, started from the same path, said 0.1.19. Nothing was left in `.update`, and the file behind the
link and a note in the folder were as before. `node app/tests/updates.mjs --exe PATH` passes there too, with what is
refused, what is undone, and an update cut short that `Keyhole` finishes at its next start.

**What the window hears.** A page in the window (`./Keyhole --url ADDRESS`) read a stream with `fetch`, as the app's page
does, and said back each piece it was given; the server wrote 0.4 s apart:

| Written at once | The page had it |
|---|---|
| 60 bytes | whole within 11 ms |
| 1,000 bytes | 123 bytes at once, the others with the next piece, 0.4 s later |
| 8,193 bytes | 122 at once, the others with the next piece |
| 20,000 and 47,886 bytes | 8,314 at once, the others with the next piece |
| each of these, and a blank line 15 ms after it | whole within 17 ms |

So the end of the app's last event waited for another, and the update above stayed at "Unpacking" when it was ready. The
host sends that blank line on Linux now (`app/host/tell.mjs`), and the update was then shown as it went.

**Not checked:** an update from GitHub itself, which needs a second release for Linux; the same on another distribution, on
a desktop's own window manager, or with another version of WebKitGTK.
