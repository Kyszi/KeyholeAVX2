<div align="center">

![Keyhole: local MoE inference beyond VRAM](assets/banners/keyhole/hero-banner-dark.svg)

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

[**Download**](https://github.com/iTroy0/Keyhole/releases/latest) · [Quick start](#quick-start) · [Linux](#linux-a-preview) · [Benchmarks](#benchmarks) · [How it works](#how-it-works) · [Docs](docs/README.md)

</div>

Keyhole is an inference engine, written from scratch in Rust, for mixture-of-experts models bigger than the GPU. On a
16 GB Radeon with 32 GB of RAM it writes **274 tok/s** on Qwen4-35B-A3B and runs the 125-billion-weight
Qwen3.8-Flash-Next, a 102 GB file, at **52 tok/s**: 5.0 and 9.7 times llama.cpp's writing speed on the same PC. Its
app downloads the model, starts the engine and lets the model work in your folder.

- **Exact.** In the gates every expert pick matches a 32-bit reference of the model, at a KL of about 1e-9; drafting
  never changes the most likely token, and a drawn reply keeps the model's own distribution
  ([the gates](CONTRIBUTING.md#the-gates)).
- **Open.** Claude Code, OpenCode and any OpenAI or Anthropic client can use the engine too ([Use it from](#use-it-from)).

## Benchmarks

One PC (RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB DDR5, Windows 11) and the same files: Keyhole 0.1.19 answering a
1,354-token code prompt, its long read 0.1.21's (Flash-Next 0.1.15), against llama.cpp b13358 on Vulkan at its best
placement. Tokens a second:

| | Keyhole | llama.cpp | |
|---|---:|---:|---:|
| **Qwen4-35B-A3B**, writing: UD-IQ4_XS (32 GB) | **274.4** | 55.0 | **5.0x** |
| UD-Q4_K_XL (36 GB) | **260.5** | 43.9 | **5.9x** |
| UD-Q5_K_M (42 GB) | **225.7** | 36.8 | **6.1x** |
| UD-Q6_K_XL (52 GB) | **195.5** | 34.3 | **5.7x** |
| Reading a 100,000-token prompt, UD-IQ4_XS | **1,857** | 196.8 | **9.4x** |
| Reading a tool's result, 150 to 300 tokens at a time, the four files | **825 to 993** | 139 to 442 | **2.2 to 5.9x** |
| **Qwen3.8-Flash-Next** (IQ4_NL, 102 GB): writing | **52.3** | 5.4 | **9.7x** |
| Writing, exact mode | **29.6** | 5.4 | **5.5x** |
| Reading the prompt | **196 to 198** | 17.6 | **11x** |

Every Keyhole number is exact output except Flash-Next's default mode ([Models](#models)). Commands, and other PCs such
as an RX 9070 XT with a Ryzen 7 9800X3D at 336.7 tok/s: [docs/benchmarks.md](docs/benchmarks.md). llama.cpp's runs:
[results/vs-llamacpp.md](results/vs-llamacpp.md).

## The app

![The chat, with the engine's speed, context and expert tiers beside it](assets/screenshots/chat.png)

| The engine at work | The page the model builds, live |
|---|---|
| ![The Engine screen](assets/screenshots/engine.png) | ![The live preview](assets/screenshots/preview.png) |

| Start: a file, its mode, where its experts sit | Models: each file checked by SHA-256 |
|---|---|
| ![The Start page](assets/screenshots/start.png) | ![The Models page](assets/screenshots/models.png) |

The figures are a real session's on the reference PC (UD-IQ4_XS, 0.1.8, 19 requests at a context of 262,144, written
at 210.8 tok/s and read at 1,096), shown over a [scripted conversation](assets/screenshots/src). The app's guide:
[docs/app.md](docs/app.md).

## Quick start

1. Download the zip (about 48 MB) from the [latest release](https://github.com/iTroy0/Keyhole/releases/latest) and
   unpack it anywhere.
2. Run `Keyhole.exe`. Nothing is installed: it carries its own Node.js and the engine.
3. On **Models**, download a file. UD-IQ4_XS (32 GB), the first one, is the default and the right one for most PCs.
   Downloads pause and resume.
4. On **Engine**, pick the file, its mode and the folder to work in, and press **Start**. The chat opens in 10 to 25
   seconds.

Tried on Windows 11 with a 16 GB AMD card (RX 7900 GRE, RX 9070 XT), 32 GB of RAM and an NVMe SSD. From source:
[docs/setup.md](docs/setup.md).

### Linux, a preview

Unpack `Keyhole-X.Y.Z-linux-x64.tar.gz` (about 59 MB, in the same release) in your home folder, run `./Keyhole` and go
on from step 3, or serve a model without the window: `./keyhole-cli serve qwen4-35b-iq4xs`. It needs Vulkan and
WebKitGTK 4.1 (Ubuntu 24.04, Fedora 40, Debian 13 or newer) and updates itself from the app:
[docs/linux-app.md](docs/linux-app.md). Reports are welcome in [issue #17](https://github.com/iTroy0/Keyhole/issues/17).

## Models

| Model | Files |
|---|---|
| **Qwen4-35B-A3B** | unsloth's UD-IQ4_XS, UD-Q4_K_M, UD-Q4_K_XL, UD-Q5_K_M, UD-Q5_K_XL and UD-Q6_K_XL (32 to 52 GB); the 8-bit Q8_0 (60 GB), and a file with 4-bit experts made from it |
| **Qwen4-35B-A3B under 4 bits** | for a PC that holds no 4-bit file: unsloth's UD-Q3_K_XL, UD-Q2_K_XL and UD-IQ2_XXS (23 to 31 GB), and ISTA-DASLab's eight GSQ-RCO builds of 2.75 to 4.5 bits a weight (35 to 43 GB with their 8-bit n-gram table) |
| **Swift-Qwen4-35B-A3B** | ukisai's fine-tune: the same six 4- to 6-bit files and an 8-bit one (32 to 60 GB) |
| **Qwen4-35B-A3B-Uncensored** | an 8-bit download, and a file with 4-bit experts made from it |
| **Qwen3.8-Flash-Next** | IQ4_NL (102 GB), with its drafting head and vision file |

**Exact** mode gives each file's own output. Flash-Next's default, **Never waiting**, keeps the same most likely token
at 233 to 244 of 249 positions. Every mode: [docs/modes.md](docs/modes.md).

## How it works

Each layer of a mixture-of-experts model holds many small networks, the experts, and a token uses a few:
Qwen4-35B-A3B uses 8 of 256 in each of its 40 layers. Keyhole keeps the ones used most closest at hand.

![One layer, two compute paths: the Rust host loads the GGUF files and schedules the work; the GPU computes the experts in VRAM, the CPU those in locked RAM, and the CPU returns its sum to the GPU before the next layer](assets/diagrams/architecture.svg)

- **Each expert where it pays.** VRAM holds the 6,471 most used of the 10,240 experts in the benchmark above, locked
  RAM the rest, so no token waits for an expert from the drive. Experts trade places as the conversation moves on.
- **GPU and CPU at once.** The CPU computes RAM's experts in place, with AVX-512 or AVX2, while the GPU computes its
  own.
- **Several tokens a pass.** The model's drafting head guesses up to 7 tokens ahead, more drafts come from the
  context, and one pass keeps only what the model would have written: 4.2 tokens a pass on the code reply, which
  0.1.8's engine wrote at 251 tok/s with the head and 112 without.
- **Long reads in bulk.** In a long prompt, each expert is computed once for all the positions that picked it.
- **Kernels for these models**: hand-written Vulkan kernels for every step of a layer, and CPU kernels for IQ4_NL,
  IQ4_XS, the K-quants and Q8_0 with the same bits on AVX-512 and AVX2.

Qwen3.8-Flash-Next (48 layers of 512 experts) adds a third place, the NVMe drive, for the experts neither VRAM nor RAM
holds; its default mode stands in for those rather than wait. [docs/architecture.md](docs/architecture.md) follows a
token through the code.

## Use it from

- **The app**: the model reads, writes and runs things in your folder, each step shown, commands asked first.
- **Claude Code**: the app's **Open in Claude Code**, or `bash PATH/TO/KEYHOLE/code.sh qwen4-35b-iq4xs` from the folder
  to work in.
- **OpenAI and Anthropic clients**: `keyhole-cli serve qwen4-35b-iq4xs` serves both APIs at `http://127.0.0.1:8080/v1`,
  with streaming, tool calls and pictures; `--lan` opens it to other devices, with a key. Each tool's settings, and
  OpenCode in one click: [docs/other-tools.md](docs/other-tools.md).

## Limits

- **Measured on one PC.** Others have run it on an RX 9070 XT, an RTX 3090, an RTX 4070 and a Radeon 890M or 880M; other
  setups are not verified.
- **Linux is a preview**, run so far on AMD: an RX 9070 XT, the Radeon 890M and the 880M.
- **One request at a time.**
- **A long context costs speed**; with a context set past 131,072 tokens Qwen4-35B-A3B keeps its keys in 16 bits, which
  moves its output a little.
- **A near tie can fall differently** from one load to the next, with the experts VRAM holds.
- **Flash-Next is as fast as the SSD**, and slower on a file that has aged there.

All of them: [docs/limits.md](docs/limits.md). What did not pay, with numbers:
[docs/negative-results.md](docs/negative-results.md).

## Docs

[Every page](docs/README.md) · [where things stand](results/now.md) · [architecture](docs/architecture.md) ·
[modes](docs/modes.md) · [unsloth's files](docs/quants.md) · [the repository's map](AGENTS.md) ·
[contributing and the gates](CONTRIBUTING.md)

## Contributors

<a href="https://github.com/Sharkjpg" title="Sharkjpg: RDNA4 cards, a token's host time, contexts past 262,144, parked conversations, other people's GGUF files, the first NVIDIA card, the Linux port (#1 to #10, #16, #23)"><img src="https://github.com/Sharkjpg.png?size=96" width="48" height="48" alt="Sharkjpg"></a>
<a href="https://github.com/edfriedman1996" title="edfriedman1996: the Linux port (#16)"><img src="https://github.com/edfriedman1996.png?size=96" width="48" height="48" alt="edfriedman1996"></a>
<a href="https://github.com/Kyszi" title="Kyszi: a checkpoint where prompts part (#16), skills read again only when they change, files written whole (#26)"><img src="https://github.com/Kyszi.png?size=96" width="48" height="48" alt="Kyszi"></a>
<a href="https://github.com/julianxhokaxhiu" title="julianxhokaxhiu: the RX 9070 XT's and the Radeon 890M's measurements, the reports behind the VS Code fixes, the Linux port's tests (#11 to #15, #17)"><img src="https://github.com/julianxhokaxhiu.png?size=96" width="48" height="48" alt="julianxhokaxhiu"></a>

Thanks to everyone who has made Keyhole better: each one's changes are in [CHANGELOG.md](CHANGELOG.md), and all of
them on [GitHub](https://github.com/iTroy0/Keyhole/graphs/contributors). New hardware, fixes and measurements are
welcome: [CONTRIBUTING.md](CONTRIBUTING.md) says how.

## Support

Keyhole is built in the open by one person. If it runs your models faster, you can support it at
[buymeacoffee.com/itroy0](https://buymeacoffee.com/itroy0), or give it a star.

## License and credits

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE). The models have licenses of their own (NOTICE).

Keyhole is by iTroy0. It stands on the work of many others: the models and their makers, llama.cpp and ggml, wgpu
and Rust, and the research it learned from. [CREDITS.md](CREDITS.md) names them, with what was taken from each.
Thanks to Anthropic, whose models Claude Fable 5.2 and Claude Opus 5.5 made this project possible.
