<div align="center">

![Keyhole, an inference engine: big models through a small door](assets/banners/keyhole/tiers-1280x320.png)

# Keyhole

[![Release](https://img.shields.io/github/v/release/iTroy0/Keyhole?style=flat-square&color=2ea44f)](https://github.com/iTroy0/Keyhole/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/iTroy0/Keyhole/total?style=flat-square&color=blue)](https://github.com/iTroy0/Keyhole/releases)
[![Stars](https://img.shields.io/github/stars/iTroy0/Keyhole?style=flat-square&color=yellow)](https://github.com/iTroy0/Keyhole/stargazers)
[![License](https://img.shields.io/github/license/iTroy0/Keyhole?style=flat-square)](LICENSE)
<br>
![Windows 11](https://img.shields.io/badge/Windows_11-0078D4?style=flat-square&logo=windows11&logoColor=white)
![Linux, a preview](https://img.shields.io/badge/Linux-preview-FCC624?style=flat-square&logo=linux&logoColor=black)
![Vulkan](https://img.shields.io/badge/Vulkan-AC162C?style=flat-square&logo=vulkan&logoColor=white)
![Rust](https://img.shields.io/badge/Rust-000000?style=flat-square&logo=rust&logoColor=white)
[![Buy me a coffee](https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?style=flat-square&logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/itroy0)

[**Download**](https://github.com/iTroy0/Keyhole/releases/latest) · [Linux preview](#linux-a-preview) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [How it works](#how-it-works) · [Docs](docs/README.md)

</div>

Keyhole is an inference engine written from scratch in Rust for mixture-of-experts models bigger than the GPU. On a
16 GB Radeon with 32 GB of RAM it writes **274 tok/s** on Qwen4-35B-A3B and reads a 100,000-token prompt at
**1,545 tok/s**; it runs the 125-billion-weight Qwen3.8-Flash-Next, a 102 GB file, at **52 tok/s**. It comes with an
app that downloads the model, starts the engine and lets the model work in your folder.

- **Fast.** 5.0x llama.cpp's writing speed on Qwen4-35B-A3B and 9.7x on Qwen3.8-Flash-Next, against llama.cpp's newest
  build on the same PC, files and prompt (below).
- **Exact.** In the gates every expert pick matches a 32-bit reference of the model, at a KL of about 1e-9, and
  drafting never changes the most likely token; a drawn reply keeps the model's own distribution
  ([CONTRIBUTING.md](CONTRIBUTING.md), "The gates").
- **Bigger than the card.** Experts live in VRAM, RAM and on the SSD, each where it pays: a 102 GB model runs on a
  16 GB GPU.
- **Ready to work.** One app downloads (each file checked by SHA-256), starts and chats, with a live preview of what
  the model builds. Claude Code, OpenCode and any OpenAI or Anthropic client can use the engine too, OpenCode set up in
  one click ([docs/other-tools.md](docs/other-tools.md)).

## Benchmarks

One PC (Radeon RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB DDR5, NVMe SSD, Windows 11), the same model files and
1,354-token code prompt, the most likely token. Keyhole 0.1.19 on 2026-12-18 for Qwen4-35B-A3B, as the app starts each
file at a context of 32,768 (the 100,000-token reads at 131,072), replies of 3,000 tokens (writing, the faster of two
runs); Qwen3.8-Flash-Next's rows are Keyhole 0.1.15's of 2026-12-16, not measured again. llama.cpp b13358, its newest
build on 2026-12-16, measured that day on the AMD driver before the one Windows installed on 2026-12-17, on Vulkan at the
best of its placements for each cell: its writing is `llama-bench`'s 250 tokens from an empty context; its server wrote
slower with its own drafting (MTP or DFlash) than without.

**Every number with its command, and other PCs' results** (an RX 9070 XT with a Ryzen 7 9800X3D wrote 328.3 tok/s):
[docs/benchmarks.md](docs/benchmarks.md).

| | Keyhole | llama.cpp | |
|---|---:|---:|---:|
| **Qwen4-35B-A3B** (UD-IQ4_XS, 32 GB): writing | **274.4 tok/s** | 55.0 tok/s | **5.0x** |
| Qwen4-35B-A3B (UD-Q4_K_XL, 36 GB): writing | **260.5 tok/s** | 43.9 tok/s | **5.9x** |
| Qwen4-35B-A3B (UD-Q5_K_M, 42 GB): writing | **225.7 tok/s** | 36.8 tok/s | **6.1x** |
| Qwen4-35B-A3B (UD-Q6_K_XL, 52 GB): writing | **195.5 tok/s** | 34.3 tok/s | **5.7x** |
| Qwen4-35B-A3B: reading a 100,000-token prompt | **1,545 tok/s** on UD-IQ4_XS, 1,438 on UD-Q4_K_XL, 1,339 on UD-Q5_K_M, 1,323 on UD-Q6_K_XL, 1,562 on the 4-bit-experts file | 196.8 tok/s on UD-IQ4_XS | **7.9x** |
| Qwen4-35B-A3B: reading a tool's result, 150 to 300 tokens at a time | **870 to 974 tok/s** on UD-IQ4_XS, 868 to 993 on UD-Q4_K_XL, 834 to 963 on UD-Q5_K_M, 825 to 971 on UD-Q6_K_XL | 258 to 420 on UD-IQ4_XS, 280 to 442 on UD-Q4_K_XL, 176 to 297 on UD-Q5_K_M, 139 to 166 on UD-Q6_K_XL | **2.2 to 5.9x** |
| **Qwen3.8-Flash-Next** (IQ4_NL, 102 GB): writing | **52.3 tok/s** | 5.4 tok/s | **9.7x** |
| Qwen3.8-Flash-Next: writing, exact mode | **29.6 tok/s** | 5.4 tok/s | **5.5x** |
| Qwen3.8-Flash-Next: reading the prompt | **196 to 198 tok/s** | 17.6 tok/s | **11x** |

Every Keyhole number is exact output except Flash-Next's default mode, which stands in for the few experts only the
SSD holds. Commands, settings and raw output: [results/vs-llamacpp.md](results/vs-llamacpp.md).

## The app

![The chat, with the engine beside it: its speed by kind of writing, the context, and where each pick's expert was](assets/screenshots/chat.png)

| The engine at work: each request's speed, tokens a pass, picks by tier | The page the model builds, live beside the chat |
|---|---|
| ![The Engine screen](assets/screenshots/engine.png) | ![The live preview](assets/screenshots/preview.png) |

| Start: a file, its mode, and where its experts will sit | Models: each file checked by SHA-256, what fits marked |
|---|---|
| ![The Start page](assets/screenshots/start.png) | ![The Models page](assets/screenshots/models.png) |

The figures in the pictures are a real session's on the reference PC (Qwen4-35B-A3B's UD-IQ4_XS, 0.1.8, a context of
262,144: 19 requests with thinking and tool calls, written at 210.8 tok/s, read at 1,096): its log's counts and
timings, shown by the app over a scripted conversation ([assets/screenshots/src](assets/screenshots/src)).

## Quick start

1. Download the zip from the [latest release](https://github.com/iTroy0/Keyhole/releases/latest) (about 47 MB) and
   unpack it anywhere.
2. Run `Keyhole.exe`. Nothing is installed: it carries its own Node.js and the engine.
3. On **Models**, download a file. UD-IQ4_XS (32 GB) is the fastest for Qwen4-35B-A3B. Downloads can be paused and
   resumed.
4. On **Start**, pick the file and its mode, choose the folder the model works in, and press **Start**. The chat
   opens in 20 to 35 seconds.

**Tried on** Windows 11 with a 16 GB AMD card (an RX 7900 GRE and an RX 9070 XT), 32 GB of RAM and an NVMe SSD. Other
setups may well work but are not verified (Limits, below). Building from
source: [docs/setup.md](docs/setup.md). The app's guide: [docs/app.md](docs/app.md).

### Linux, a preview

1. Download `Keyhole-X.Y.Z-linux-x64.tar.gz` (about 59 MB) from the newest [release](https://github.com/iTroy0/Keyhole/releases)
   that has one, marked **Pre-release**, and unpack it in your home folder.
2. Run `./Keyhole` in it, then go on from step 3 above. `./keyhole-cli serve qwen4-35b-iq4xs` serves a model to other
   programs without the window.

It needs a Vulkan driver and WebKitGTK 4.1, on Ubuntu 24.04, Fedora 40, Debian 13 or newer, and updates itself in one
click as on Windows. What else the PC needs and what was not checked: [docs/linux-app.md](docs/linux-app.md). Please say how
it runs on yours in [issue #17](https://github.com/iTroy0/Keyhole/issues/17).

## Models

| Model | Files |
|---|---|
| **Qwen4-35B-A3B** | unsloth's UD-IQ4_XS, UD-Q4_K_M, UD-Q4_K_XL, UD-Q5_K_M, UD-Q5_K_XL and UD-Q6_K_XL (32 to 52 GB); the 8-bit Q8_0 (60 GB), and a file with 4-bit experts made from it |
| **Qwen4-35B-A3B-Uncensored** | an 8-bit download, and a file with 4-bit experts made from it |
| **Qwen3.8-Flash-Next** | IQ4_NL (102 GB), with its drafting head and vision file |

**Exact** mode gives each file's own output. Flash-Next's default, **Never waiting**, stands in for experts only the
SSD holds and keeps the same most likely token at 233 to 244 of 249 positions. Every mode: [docs/modes.md](docs/modes.md).

## How it works

A mixture-of-experts model has many small networks, the experts, in each layer, and each token uses a few of them.
Qwen4-35B-A3B has 40 layers of 256 experts, and a token uses 8 in each: 320 of the 10,240. The whole game is to have
those close at hand, and never to wait.

```
  one layer of one token, Qwen4-35B-A3B on UD-IQ4_XS

   GPU, 16 GB                               CPU, 16 GB of locked RAM
   fixed weights, attention,                every other expert,
   the 6,200 most used experts              computed where it sits
        |                                         ^
        |------- the token's 8 expert picks ----->|
        |                                         |
        |<-------- the CPU's sum of its own ------'
        v
   the next layer
```

- **Each expert where it pays.** On UD-IQ4_XS, VRAM holds the 6,200 most used of the 10,240 experts and serves 96%
  of a token's picks; locked RAM holds all the others, so the drive is read only at the load. Experts trade places as
  the conversation moves on.
- **GPU and CPU at once.** The GPU computes the attention and its experts while the CPU computes the experts RAM
  holds, in place, with AVX-512 or AVX2 kernels for each weight format. No expert crosses the PCIe bus to be computed.
- **Several tokens a pass.** The model's own drafting head guesses up to 8 tokens ahead, and drafts are copied from
  the context where a reply repeats it; one pass checks them all and keeps only what the model would have written.
  On the code reply that is 4.2 tokens a pass: 274 tok/s on UD-IQ4_XS; in one sitting 0.1.8's engine wrote it at 251
  with the head and 112 without.
- **A tool's result read fast.** The model reads what a command or a file gave in pieces: a piece of 64 tokens or
  more computes each expert once for all the positions that picked it, with the same output to the bit.
- **Kernels made for these models.** Hand-written Vulkan kernels for every step of a layer, and CPU kernels for
  IQ4_NL, IQ4_XS, the K-quants and Q8_0 that give the same bits on AVX-512 and AVX2.

The 125-billion-weight Qwen3.8-Flash-Next (48 layers of 512 experts, 102 GB) runs the same way with a third place:
the experts neither VRAM nor RAM holds are read from the NVMe drive when a token picks them, and its default mode
stands in for those rather than wait.

[docs/architecture.md](docs/architecture.md) walks through a token in full, file by file.

## Use it from

- **The Keyhole app**: the model reads, writes and runs things in your folder, each step shown, commands asked first.
- **Claude Code**: `bash code.sh qwen4-35b-iq4xs` in the folder to work in, or the app's "Open in Claude Code".
- **Any OpenAI or Anthropic client**: `keyhole-cli serve qwen4-35b-iq4xs` (or `bash serve.sh qwen4-35b-iq4xs`) serves
  both APIs at `http://127.0.0.1:8080/v1`, with streaming, tool calls and pictures; `keyhole-cli list` names the models
  (since 0.1.17: [docs/other-tools.md](docs/other-tools.md)). With `--lan`, or the app's setting, to your network's other
  devices too, with a key (since 0.1.19).

## Limits

- Measured on one PC: an RX 7900 GRE, a Ryzen 7 7800X3D and DDR5. Others have run the engine: an RX 9070 XT (RDNA4)
  with an older Ryzen 9 5900X (no AVX-512) and DDR4, where RDNA4's driver needed some kernels compiled another way, now
  chosen at start; an RX 9070 XT with a Ryzen 7 9800X3D, which wrote 328.3 tok/s in the app's Measure this PC
  ([docs/benchmarks.md](docs/benchmarks.md), "Other PCs"); an RTX 3090, which wrote 245 to 249 tok/s with 0.1.19's kernels
  in a test run ([results/rtx3090.md](results/rtx3090.md)). Cards with less VRAM, other NVIDIA cards, Intel cards and less RAM
  may work but are not verified.
- **Linux is a preview** ([docs/linux-app.md](docs/linux-app.md)): the engine and the app run there, on an RX 9070 XT and a
  Radeon 890M so far.
- One request at a time.
- A long context costs speed as it fills, and past 131,072 tokens Qwen4-35B-A3B holds its keys in 16 bits, which
  moves its output a little.
- A reply's last bits depend on which experts VRAM holds at the load, so a near tie between two tokens can fall
  differently from one load to the next.
- Qwen3.8-Flash-Next reads experts from the SSD as it writes, so it is only as fast as the drive, and a file that has
  aged on the drive reads slower; writing it again in order brings the speed back.

The full list: [docs/limits.md](docs/limits.md). What was tried and did not pay, with numbers:
[docs/negative-results.md](docs/negative-results.md).

## Docs

| | |
|---|---|
| [docs/architecture.md](docs/architecture.md) | how a token is computed, file by file |
| [docs/benchmarks.md](docs/benchmarks.md) | every number of record, with its command |
| [results/now.md](results/now.md) | where things stand today |
| [docs/modes.md](docs/modes.md), [docs/quants.md](docs/quants.md) | the modes, and unsloth's files: how close and how fast |
| [docs/README.md](docs/README.md) | every page of the documentation |
| [AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md) | the map of the repository, the rules and the gates |

## Contributors

<a href="https://github.com/Sharkjpg" title="Sharkjpg: RDNA4 cards, a token's host time, contexts past 262,144, parked conversations, other people's GGUF files, the first NVIDIA card, the Linux port (#1 to #10, #16)"><img src="https://github.com/Sharkjpg.png?size=96" width="48" height="48" alt="Sharkjpg"></a>
<a href="https://github.com/edfriedman1996" title="edfriedman1996: the Linux port (#16)"><img src="https://github.com/edfriedman1996.png?size=96" width="48" height="48" alt="edfriedman1996"></a>
<a href="https://github.com/Kyszi" title="Kyszi: a checkpoint where prompts part (#16)"><img src="https://github.com/Kyszi.png?size=96" width="48" height="48" alt="Kyszi"></a>
<a href="https://github.com/julianxhokaxhiu" title="julianxhokaxhiu: the RX 9070 XT's and the Radeon 890M's measurements, the reports behind the VS Code fixes, the Linux port's tests (#11 to #15, #17)"><img src="https://github.com/julianxhokaxhiu.png?size=96" width="48" height="48" alt="julianxhokaxhiu"></a>

Thanks to everyone who has made Keyhole better: each one's changes are in [CHANGELOG.md](CHANGELOG.md), and all of
them on [GitHub](https://github.com/iTroy0/Keyhole/graphs/contributors). New hardware, fixes and measurements are
welcome; [CONTRIBUTING.md](CONTRIBUTING.md) says how, and which checks a change must pass.

## Support

Keyhole is built in the open by one person. If it runs your models faster, you can support its work at
[buymeacoffee.com/itroy0](https://buymeacoffee.com/itroy0), or give it a star.

## License and credits

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE). The models have licenses of their own (NOTICE).

Keyhole is by iTroy0. It stands on the work of many others: the models and their makers, llama.cpp and ggml, wgpu
and Rust, and the research it learned from. [CREDITS.md](CREDITS.md) names them, with what was taken from each.
Thanks to Anthropic, whose models Claude Fable 5.2 and Claude Opus 5.5 made this project possible.
