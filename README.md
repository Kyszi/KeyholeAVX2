<div align="center">

![Keyhole, an inference engine: big models through a small door](assets/banners/keyhole/tiers-1280x320.png)

# Keyhole: RDNA4 / AVX2 fork

> [!IMPORTANT]
> **This is a fork, not the main Keyhole project.** Keyhole is by iTroy0: the official repository, releases and
> issues are at **[iTroy0/Keyhole](https://github.com/iTroy0/Keyhole)**. Use that for downloads and bug reports.
> This fork is where Keyhole was brought up on an RX 9070 XT (RDNA4) and a Ryzen 9 5900X (AVX2, no AVX-512); see
> [About this fork](#about-this-fork).

[![Release](https://img.shields.io/github/v/release/iTroy0/Keyhole?style=flat-square&color=2ea44f)](https://github.com/iTroy0/Keyhole/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/iTroy0/Keyhole/total?style=flat-square&color=blue)](https://github.com/iTroy0/Keyhole/releases)
[![Stars](https://img.shields.io/github/stars/iTroy0/Keyhole?style=flat-square&color=yellow)](https://github.com/iTroy0/Keyhole/stargazers)
[![License](https://img.shields.io/github/license/iTroy0/Keyhole?style=flat-square)](LICENSE)
<br>
![Windows 11](https://img.shields.io/badge/Windows_11-0078D4?style=flat-square&logo=windows11&logoColor=white)
![Vulkan](https://img.shields.io/badge/Vulkan-AC162C?style=flat-square&logo=vulkan&logoColor=white)
![Rust](https://img.shields.io/badge/Rust-000000?style=flat-square&logo=rust&logoColor=white)
[![Buy me a coffee](https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?style=flat-square&logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/itroy0)

[**Download (official)**](https://github.com/iTroy0/Keyhole/releases/latest) · [About this fork](#about-this-fork) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [How it works](#how-it-works) · [Docs](docs/README.md)

</div>

Keyhole is an inference engine written from scratch in Rust for mixture-of-experts models bigger than the GPU. On a
16 GB Radeon with 32 GB of RAM it writes **249 tok/s** on Qwen4-35B-A3B and reads a 100,000-token prompt at
**1,277 tok/s**; it runs the 125-billion-weight Qwen3.8-Flash-Next, a 102 GB file, at **61 tok/s**. It comes with an
app that downloads the model, starts the engine and lets the model work in your folder.

- **Fast.** 5.5x llama.cpp's writing speed on Qwen4-35B-A3B and 12x on Qwen3.8-Flash-Next, on the same PC, files and
  prompt (below).
- **Exact.** In the gates every expert pick matches a 32-bit reference of the model, at a KL of about 1e-9, and
  drafting never changes the text ([CONTRIBUTING.md](CONTRIBUTING.md), "The gates").
- **Bigger than the card.** Experts live in VRAM, RAM and on the SSD, each where it pays: a 102 GB model runs on a
  16 GB GPU.
- **Ready to work.** One app downloads (each file checked by SHA-256), starts and chats, with a live preview of what
  the model builds. Claude Code and any OpenAI or Anthropic client can use the engine too.

## About this fork

This fork tracks upstream's `main` and is where changes for a different PC are worked on and measured before they are
offered upstream as pull requests. The PC: Radeon RX 9070 XT 16 GB (RDNA4) and Ryzen 9 5900X (AVX2, no AVX-512).

Merged into iTroy0/Keyhole from here:

| PR | What it did |
|---|---|
| [#1](https://github.com/iTroy0/Keyhole/pull/1) | RDNA4: kernels' loops over function arrays written out where the driver computes them wrong; kbench's plain read in AVX2 |
| [#2](https://github.com/iTroy0/Keyhole/pull/2) | A written token's host time: the commands behind a pass's last layer off the main thread's path, and an opt-in pinned CPU pool |
| [#3](https://github.com/iTroy0/Keyhole/pull/3) | Contexts past 262,144: no naga panic at 524,288, the indexer's choice in 32 KB, `KEYHOLE_KVRAM` on there |
| [#4](https://github.com/iTroy0/Keyhole/pull/4) | A learned guess of a token's expert misses (`run --foresight`, `lab/foresight.py`), measured as no gain |
| [#5](https://github.com/iTroy0/Keyhole/pull/5) | Negative result: KVRAM's slots' choice stopped where a run misses no block |

Still in progress on this fork, not in upstream:

- [`feat/postread-vram`](https://github.com/Sharkjpg/KeyholeAVX2/tree/feat/postread-vram): the reply after a long read (`--post-read N`); built, not yet measured.
- [`feat/server-stop-sequences`](https://github.com/Sharkjpg/KeyholeAVX2/tree/feat/server-stop-sequences): the OpenAI API's `stop` sequences in the server; work in progress.
- [`results/head-524288`](https://github.com/Sharkjpg/KeyholeAVX2/tree/results/head-524288): the drafting head past 262,144 positions on the RX 9070 XT.

Everything below this section is upstream's README as of 0.1.8: its numbers, downloads and support links are iTroy0's.

## Benchmarks

Upstream's numbers, measured on iTroy0's PC (not this fork's): one PC (Radeon RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB DDR5, NVMe SSD, Windows 11), the same model files and
1,354-token code prompt, the most likely token, replies of 3,000 tokens. Keyhole as the app starts each file: the
Qwen4-35B-A3B rows are 0.1.8's (2026-12-11), the 4-bit-experts file's read is 0.1.5's, and Flash-Next's rows are
0.1.3's, measured in the same sitting as llama.cpp's on a freshly written file. llama.cpp b12977 on Vulkan at
the best of its placements, last run beside Keyhole 0.1.5 (which wrote 244.4 tok/s there).

| | Keyhole | llama.cpp | |
|---|---:|---:|---:|
| **Qwen4-35B-A3B** (UD-IQ4_XS, 32 GB): writing | **249.4 tok/s** | 45.5 tok/s | **5.5x** |
| Qwen4-35B-A3B (UD-Q4_K_XL, 36 GB): writing | **244.6 tok/s** | not run | |
| Qwen4-35B-A3B (UD-Q6_K_XL, 52 GB): writing | **188.2 tok/s** | not run | |
| Qwen4-35B-A3B: reading a 100,000-token prompt | **1,277 tok/s** on UD-IQ4_XS, 1,230 on UD-Q4_K_XL, 1,158 on UD-Q6_K_XL, 1,308 on the 4-bit-experts file | not run | |
| Qwen4-35B-A3B: reading a tool's result, 150 to 300 tokens at a time | **669 to 818 tok/s** on UD-IQ4_XS, 828 to 865 on UD-Q4_K_XL, 788 to 814 on UD-Q6_K_XL | not run | |
| **Qwen3.8-Flash-Next** (IQ4_NL, 102 GB): writing | **61.5 tok/s** | 5.3 tok/s | **12x** |
| Qwen3.8-Flash-Next: writing, exact mode | **36.0 tok/s** | 5.3 tok/s | **7x** |
| Qwen3.8-Flash-Next: reading the prompt | **211 to 213 tok/s** | 21.5 tok/s | **10x** |

Every Keyhole number is exact output except Flash-Next's default mode, which stands in for the few experts only the
SSD holds. Commands, settings and raw output: [results/vs-llamacpp.md](results/vs-llamacpp.md).

> **0.1.8 against 0.1.7:** a tool's result of 150 to 300 tokens is read 20 to 57% faster on unsloth's files (0.1.7:
> 521 to 652 tok/s), with the same output; where a reply is drawn, the drafting head's drafts are kept by rejection
> sampling, some 2.5% more written. Writing the most likely token and long reads are as in 0.1.7. The runs:
> [results/vs-llamacpp.md](results/vs-llamacpp.md), "Keyhole 0.1.8". What changed: [CHANGELOG.md](CHANGELOG.md).

## The app

![The chat: the model reads, writes and runs things in its folder, with the page it builds live beside it](assets/screenshots/chat.png)

| Start: a file, its mode, and where its experts will sit | Models: each file checked by SHA-256, what fits marked |
|---|---|
| ![The Start page](assets/screenshots/start.png) | ![The Models page](assets/screenshots/models.png) |

## Quick start

1. Download the zip from the [latest release](https://github.com/iTroy0/Keyhole/releases/latest) (about 47 MB) and
   unpack it anywhere.
2. Run `Keyhole.exe`. Nothing is installed: it carries its own Node.js and the engine.
3. On **Models**, download a file. UD-IQ4_XS (32 GB) is the fastest for Qwen4-35B-A3B. Downloads can be paused and
   resumed.
4. On **Start**, pick the file and its mode, choose the folder the model works in, and press **Start**. The chat
   opens in 20 to 35 seconds.

**Needs** Windows 11, an AMD GPU with 16 GB, 32 GB of RAM and an NVMe SSD, the only setup tried so far. Building from
source: [docs/setup.md](docs/setup.md). The app's guide: [docs/app.md](docs/app.md).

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
Flash-Next has 512 experts a layer and a token uses 10: it reads 1.33 GB of the experts' 68 GB, about 2%. The whole
game is to have the right 2% close at hand, and never to wait.

```
  one layer of one token

   GPU, 16 GB                        CPU, 32 GB RAM                    NVMe SSD
   fixed weights, attention          the next most used experts,       every expert,
   the most used experts             computed where they sit           read on demand
        |                                  ^                                |
        |---- the token's expert picks --->|<---- an expert only here ------'
        |                                  |      (by default: stood in for)
        |<--------- the CPU's sum ---------'
        v
   the next layer
```

- **Each expert where it pays.** The most used experts sit in VRAM, the next in locked RAM, the rest on the SSD, and
  they trade places as the conversation moves on.
- **GPU and CPU at once.** The GPU computes the attention and its experts while the CPU computes the experts RAM
  holds, in place, with AVX-512 or AVX2 kernels for each weight format. No expert crosses the PCIe bus to be computed.
- **Several tokens a pass.** The model's own drafting head guesses the next tokens, and drafts are copied from the
  context where a reply repeats it. One pass checks them all and keeps exactly what the model would have written:
  214 tok/s on Qwen4-35B-A3B instead of 110, with identical text.
- **Kernels made for these models.** Hand-written Vulkan kernels for every step of a layer, and CPU kernels for
  IQ4_NL, IQ4_XS, the K-quants and Q8_0 that give the same bits on AVX-512 and AVX2.

[docs/architecture.md](docs/architecture.md) walks through a token in full, file by file.

## Use it from

- **The Keyhole app**: the model reads, writes and runs things in your folder, each step shown, commands asked first.
- **Claude Code**: `bash code.sh qwen4-35b-iq4xs` in the folder to work in, or the app's "Open in Claude Code".
- **Any OpenAI or Anthropic client**: `bash serve.sh qwen4-35b-iq4xs` serves both APIs at `http://127.0.0.1:8080/v1`,
  with streaming, tool calls and pictures.

## Limits

- Tested on one PC, under Windows, on one AMD card. Other GPUs and Linux are untried.
- One request at a time.
- A long context costs speed as it fills, and past 131,072 tokens Qwen4-35B-A3B holds its keys in 16 bits, which
  moves its output a little.
- A reply's last bits depend on which experts VRAM holds at the load, so a near tie between two tokens can fall
  differently from one load to the next.
- Flash-Next reads experts from the SSD as it writes, so it is only as fast as the drive: the same file, aged on the
  drive (read at 5.6 GB/s where it was 6.2 when new), wrote 52 to 56 tok/s on 0.1.5. Writing the file again in order
  brings the speed back.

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

<a href="https://github.com/Sharkjpg" title="Sharkjpg: RDNA4 cards (#1), less of the CPU's time behind a token (#2)"><img src="https://github.com/Sharkjpg.png?size=96" width="48" height="48" alt="Sharkjpg"></a>

Thanks to everyone who has made Keyhole better: each one's changes are in [CHANGELOG.md](CHANGELOG.md), and all of
them on [GitHub](https://github.com/iTroy0/Keyhole/graphs/contributors). New hardware, fixes and measurements are
welcome upstream; [CONTRIBUTING.md](CONTRIBUTING.md) says how, and which checks a change must pass.

## Support

Keyhole is built in the open by one person. If it runs your models faster, you can support its work at
[buymeacoffee.com/itroy0](https://buymeacoffee.com/itroy0), or give it a star.

## License and credits

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE). The models have licenses of their own (NOTICE).

Keyhole is by iTroy0. It stands on the work of many others: the models and their makers, llama.cpp and ggml, wgpu
and Rust, and the research it learned from. [CREDITS.md](CREDITS.md) names them, with what was taken from each.
Thanks to Anthropic, whose models Claude Fable 5.2 and Claude Opus 5.5 made this project possible.
