<div align="center">

![Keyhole, an inference engine: big models through a small door](assets/banners/keyhole/tiers-1280x320.png)

# Keyhole

[![Release](https://img.shields.io/github/v/release/iTroy0/Keyhole?style=flat-square&color=2ea44f)](https://github.com/iTroy0/Keyhole/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/iTroy0/Keyhole/total?style=flat-square&color=blue)](https://github.com/iTroy0/Keyhole/releases)
[![Stars](https://img.shields.io/github/stars/iTroy0/Keyhole?style=flat-square&color=yellow)](https://github.com/iTroy0/Keyhole/stargazers)
[![License](https://img.shields.io/github/license/iTroy0/Keyhole?style=flat-square)](LICENSE)
<br>
![Windows 11](https://img.shields.io/badge/Windows_11-0078D4?style=flat-square&logo=windows11&logoColor=white)
![Vulkan](https://img.shields.io/badge/Vulkan-AC162C?style=flat-square&logo=vulkan&logoColor=white)
![Rust](https://img.shields.io/badge/Rust-000000?style=flat-square&logo=rust&logoColor=white)
[![Buy me a coffee](https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?style=flat-square&logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/itroy0)

[**Download**](https://github.com/iTroy0/Keyhole/releases/latest) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [How it works](#how-it-works) · [Docs](docs/README.md)

</div>

Keyhole is an inference engine written from scratch in Rust for mixture-of-experts models bigger than the GPU. On a
16 GB Radeon with 32 GB of RAM it writes **249 tok/s** on Qwen4-35B-A3B and reads a 100,000-token prompt at
**1,277 tok/s**; it runs the 125-billion-weight Qwen3.8-Flash-Next, a 102 GB file, at **61 tok/s**. It comes with an
app that downloads the model, starts the engine and lets the model work in your folder.

- **Fast.** 5.5x llama.cpp's writing speed on Qwen4-35B-A3B and 12x on Qwen3.8-Flash-Next, on the same PC, files and
  prompt (below).
- **Exact.** In the gates every expert pick matches a 32-bit reference of the model, at a KL of about 1e-9, and
  drafting never changes the most likely token; a drawn reply keeps the model's own distribution
  ([CONTRIBUTING.md](CONTRIBUTING.md), "The gates").
- **Bigger than the card.** Experts live in VRAM, RAM and on the SSD, each where it pays: a 102 GB model runs on a
  16 GB GPU.
- **Ready to work.** One app downloads (each file checked by SHA-256), starts and chats, with a live preview of what
  the model builds. Claude Code and any OpenAI or Anthropic client can use the engine too.

## Benchmarks

One PC (Radeon RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB DDR5, NVMe SSD, Windows 11), the same model files and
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
>
> **0.1.9** is a release of fixes: the app's and the engine's code was reviewed for what a model's output, a web page, a
> model file or a picture could make it do, and what was found is fixed ([CHANGELOG.md](CHANGELOG.md)). No speed changed:
> the same reply is written at 250.93 tok/s, and the gates print the hashes they printed.
>
> **0.1.10** reads prompts faster: on Qwen4-35B-A3B a read of 50,000 tokens at a context of 262,144 goes at 1,457 tok/s
> on UD-IQ4_XS (0.1.9: 1,252) and 1,334 on UD-Q5_K_M (1,202), the code prompt in the app's pieces at 1,023 (798); and a
> reply's calls show as they are written ([CHANGELOG.md](CHANGELOG.md)). Writing is as in 0.1.9, the gates print the
> hashes they printed.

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
  On the code reply that is 4.2 tokens a pass: 249 tok/s on UD-IQ4_XS, where it writes 112 without the head.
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
- **Any OpenAI or Anthropic client**: `bash serve.sh qwen4-35b-iq4xs` serves both APIs at `http://127.0.0.1:8080/v1`,
  with streaming, tool calls and pictures.

## Limits

- Measured on one PC: an RX 7900 GRE, a Ryzen 7 7800X3D and DDR5. One other has run the engine: a contributor's
  RX 9070 XT (RDNA4) with an older Ryzen 9 5900X (no AVX-512) and DDR4, where RDNA4's driver needed some kernels
  compiled another way, now chosen at start. Cards with less VRAM, NVIDIA and Intel cards, and less RAM may
  work but are not verified. On Linux the engine, pictures and the app's own window run too, checked on an AMD
  integrated GPU and on the RX 9070 XT above (`docs/setup.md`, "Linux"; `docs/linux-app.md`; `results/linux.md`).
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

<a href="https://github.com/Sharkjpg" title="Sharkjpg: RDNA4 cards (#1), less of the CPU's time behind a token (#2)"><img src="https://github.com/Sharkjpg.png?size=96" width="48" height="48" alt="Sharkjpg"></a>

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
