# Credits

Keyhole is by iTroy0. It stands on the work of many others, and this page names them: what was
taken from each, and where it shows in this repository. The legal notices that licenses require
are in `NOTICE`; this page is the thanks and the provenance. The licenses of others' models and data
are as their pages stated them on 2026-11-27, recorded in `results/models.md`, "Licenses and cards,
as read"; where a line rests on a card downloaded with the files instead, it says so, and where
something could not be verified, it says that too.

## Anthropic

Thanks to Anthropic for its models, Claude Fable 5.2 and Claude Opus 5.5, which made this project
possible.

## The models and their makers

| Model | Made by | The files used | License, as stated | Where it shows |
|---|---|---|---|---|
| **Qwen3.8-Flash-Next** | the Qwen Team, Alibaba Group (`Qwen/Qwen3.8-Flash-Next`, a gated repository) | `ggml-org/Qwen3.8-Flash-Next-GGUF`, revision `a3e717e66206`: the weights in IQ4_NL (two files), the vision file `mmproj-...-Q8_0.gguf`, the drafting head `mtp-...-Q4_0.gguf`, "automatically converted using https://github.com/ggml-org/convert" from Qwen's model and Inco AI's draft model; from the same repository and revision, the weights in Q8_0 (two files, for `qwen-q8`), of which `qwen-fixed8` takes 100 tensors, 0.38 GB, by range requests (`results/qwen-mixed.md`) | the Qwen Community License 1.0 (tag `qwen-community-1.0`; "Copyright (c) 2026 Qwen"); the GGUF repository's tag is "other". Read the license on the model's page before you use it | the model the engine runs (`engine/src/qwen4.rs`, `qwen4_vision.rs`); its tokenizer, chat template and sampling settings come from the file (`tokenizer.rs`, `qwen.rs`, `sampling.rs`) |
| **Qwen4-35B-A3B, the GSQ-RCO files** | ISTA-DASLab (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), quantized from the Qwen Team's `Qwen/Qwen4-35B-A3B` by their GSQ and RCO methods | revision `38e9fe264223`: the eight builds (IQ2_S to Q4_K_S) and the n-gram table in Q8_0, downloaded by the app or by hand; none is in this repository | Apache-2.0, on its card (read 2026-12-20) | the catalog's files of 2.75 to 4.5 bits a weight ([docs/quants.md](docs/quants.md), "The files with packings under 4 bits"); their card's figures are quoted as theirs |
| **Qwen3.8-27B** | the Qwen Team (`Qwen/Qwen3.8-27B`); GGUF by Unsloth | `unsloth/Qwen3.8-27B-GGUF`: `Qwen3.8-27B-UD-Q3_K_XL.gguf` and its head `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | Apache-2.0, on both cards | the dense model the big one is compared with, on llama.cpp only; it also served as llama.cpp's tokenizer for the text fixtures (`lab/qwenfixture.py`) |
| **Ornith-1.5-122B, Ornith-1.5-35B-A3B** | `ornith-ai` (by their cards, Ornith-1.0 "was developed on top of Qwen3.5 and Gemma4") | `ornith-ai/Ornith-1.5-122B-GGUF`, revision `8d5893d767c4`: `Ornith-1.5-122B-Q4_K_M.gguf`; `ornith-ai/Ornith-1.5-35B-A3B-GGUF`, revision `12393612fd4f`: `Ornith-1.5-35B-Q4_K_M.gguf` | MIT (`license: mit` on the cards downloaded with the files) | a model the engine ran until 2026-12-04 (`results/archive/ornith.md`): the lab's reference of its architecture, checked against llama.cpp on the file, and the check and warm-up files it makes for the engine (`results/archive/ornith.md`) |
| **gpt-oss-120b, gpt-oss-20b** (run by the engine until 2026-12-04; `results/archive/engine.md`) | OpenAI (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`); GGUF by ggml-org, "automatically converted using https://github.com/ggml-org/convert", as the cards downloaded with the files state | `ggml-org/gpt-oss-120b-GGUF`, `ggml-org/gpt-oss-20b-GGUF`, MXFP4 | Apache-2.0 on OpenAI's cards, and on the GGUF repositories' cards as downloaded with the files | the second model family the engine runs (`engine/src/model.rs`, `batch.rs`, `harmony.rs`) |
| **OLMoE-1B-7B-0125** | the Allen Institute for AI (`allenai`) | the full repository, fp32 | Apache-2.0, as the card downloaded with the files states | the lab's first studies of tricks (`lab/archive/lab.py`, `lab/archive/frontier.py`) |
| DFlash 2 draft model | Inco AI (`incoai/Qwen3.8-Flash-Next-DFlash2`; its card cites the DFlash paper of Chen, Liang and Liu) | `dflash-Qwen3.8-Flash-Next-Q4_0.gguf`, from ggml-org's repository | Apache-2.0 | measured once and not pursued |
| A LoRA adapter for Qwen3.8-Flash-Next | the repository `nazeshinjite/Qwen3.8-Flash-Next-Abliterated-LoRA` | `HUIHUI-V2-Qwen3.8-Flash-Next-LoRA-F32.gguf`, revision `dee8e0177e4e` | tag "other", `qwen-community-1.0`, as its card states | the adapter `KEYHOLE_LORA` was checked with (`results/qwen-lora.md`); not needed to run the engine |

(The files and revisions are in `results/models.md`.) The Qwen team's and Hugging Face's
modelling code for this architecture in `transformers` (`modeling_qwen4_exp.py`; Apache-2.0, as the
header of the copy read on the project's PC states) was read, with llama.cpp's `src/models/qwen4exp.cpp`, to write the model down
(`docs/qwen4exp.md`) and the lab's reference (`lab/qwen4.py`); neither is copied into this
repository (`docs/prior-art.md`, "What Qwen3.8-Flash-Next is built from").

## llama.cpp and ggml

llama.cpp and its tensor library ggml, by the ggml authors (`github.com/ggml-org/llama.cpp`, MIT
License), are behind much of this project. No file of theirs is copied into the engine, but several
parts were written after their functions step for step (below, and `NOTICE`):

- **The file format.** The engine reads GGUF files, ggml's format, and llama.cpp's way of splitting
  one model into several files (`engine/src/gguf.rs`). It names the experts' tensors as llama.cpp does
  (`engine/src/store.rs`).
- **The quantized forms.** The engine's kernels read the block layouts ggml defines:
  IQ4_NL (Qwen's experts, with ggml's table of 16 levels, `kvalues_iq4nl` from
  `ggml-common.h`), Q8_0 (most fixed weights) and Q4_0 (the n-gram table). Files: `engine/src/mxfp4.rs`
  (the IQ4_NL table, after `dequantize_row_iq4_nl`), `engine/src/cpu.rs` and
  `engine/src/qwen4_kernels.rs` (Q4_0, after `dequantize_row_q4_0`), `engine/src/kernels.rs` (the
  IQ4_NL table on the GPU). The lab rounds as llama.cpp's CPU code does when asked to
  (`lab/qwen4.py --like-llama-cpu`, after `quantize_row_q8_0`).
- **The chat formats and the tokenizer.** The engine renders conversations as llama.cpp's server
  renders the model's own chat template, reads replies as its `qwen3-coder` parser reads them, and
  cuts text into tokens as it does, Unicode tables of the same version included. All three are
  checked token for token against fixtures made with llama.cpp b12675 (`engine/src/qwen.rs`,
  `harmony.rs`, `tokenizer.rs`, `tokenizer/letters.rs`; `lab/qwenfixture.py`, `lab/servefixture.py`;
  `engine/fixtures/`).
- **Pictures.** The engine resizes a picture as llama.cpp's `mtmd-image.cpp` does (`resize_pillow`,
  itself a port of Pillow's bicubic resize) and takes llama.cpp's limits on a picture's tokens
  (`engine/src/qwen4_vision.rs`).
- **The reference and the baseline.** llama.cpp b12675 is what exact mode was first held against
  (`engine against`: its logits on the same file and tokens) and the speed this engine is held
  against on the same PC (`results/archive/baselines.md`, `results/qwen.md`). Its drivers for the drafting
  head and its `--reasoning-budget` were read before the engine's were built; the quantity the
  engine weighs a draft by is its `--spec-draft-p-min` quantity (`engine/src/qwen4.rs`).

**Copied, or written after another project's code step for step.** `NOTICE` carries llama.cpp's MIT
text ("Copyright (c) 2023-2026 The ggml authors") for all of these, and Pillow's license for the two
resizes:

- `lab/qwen4_vision_llama.py` declares C structures copied from llama.cpp b12675's headers
  (`include/llama.h`, `tools/mtmd/mtmd.h`, `mtmd-helper.h`), to call llama.cpp's libraries from
  Python as a reference.
- The picture resize in `engine/src/qwen4_vision.rs`, and the lab's own in `lab/qwen4_vision.py`,
  follow llama.cpp's `resize_pillow`, written to give the same pixels; that is itself a port of
  **Pillow**'s bicubic resize. Pillow is under the MIT-CMU License: copyright Secret Labs AB, Fredrik
  Lundh and contributors, and Jeffrey 'Alex' Clark and contributors.
- The pre-tokenizer `qwen35` in `engine/src/tokenizer.rs` follows llama.cpp's
  `unicode_regex_split_custom_qwen35` step for step, and its `gpt-4o` rule takes its alternatives as
  llama.cpp's `llama-vocab.cpp` gives them.
- The lab's roundings in `lab/qwen4_lossy.py` follow llama.cpp's `quantize_row_q4_0_ref`,
  `quantize_row_q8_0_ref` and `quantize_row_iq4_nl_impl`; `lab/qwen4_finer.py` searches a block's
  scale the same way; and `lab/qwen4.py`'s `q8` rounds a product's input as ggml-cpu's
  `quantize_row_q8_0` does.
- The engine's `make` (`engine/src/make.rs`, `make/quants.rs`, `make/header.rs`) writes the files the app
  makes on this PC as llama.cpp's **llama-quantize** wrote them: its Q4_0 and IQ4_NL roundings follow
  `quantize_row_q4_0_ref` and `quantize_row_iq4_nl_impl` with `best_index_iq4nl` step for step, its header
  follows gguf.cpp's `gguf_write_to_buf`, and its order of keys and tensors `llama_model_quantize_impl`;
  the bytes are the same as llama-quantize's (`results/made-files.md`).

A search of the repository for copyright lines, license headers and notes that name another
project's function found nothing else. The 16 levels of IQ4_NL and the values of MXFP4's FP4 are
constants of the formats, written out in `engine/src/mxfp4.rs`.

## The software this stands on

- **Rust** and Cargo (`rustc` 1.95.0 on the project's PC, `docs/setup.md`).
- **wgpu** (the wgpu project, with naga, its shader translator) gives the engine the GPU through
  **Vulkan**, the Khronos Group's API; **ash** gives it wgpu's own Vulkan device for events and
  mapped RAM. The GPU's driver on the project's PC was AMD's Adrenalin 26.11.2.
- **Node.js** runs `app/claude/tools-server.mjs` and the chat window's host (`app/host`), which is also the
  Keyhole app; neither needs a package of its own.
- **Microsoft Edge WebView2**, part of Windows 11, draws the Keyhole app's own window (`Keyhole.exe`).
  **Tauri** 2 (The Tauri Programme within The Commons Conservancy), with its **wry** and **tao**, makes
  that window, and its dialog plugin (through **rfd**) shows Windows' folder and file dialogs
  (`app/native`, `docs/app.md`).
- **Microsoft Edge**, or Google Chrome where Edge is missing, draws the chat window and the app started
  from a clone (`Keyhole.cmd`), as an app window with a profile of its own (`docs/app.md`).
- **Inter** 4.1 (The Inter Project Authors, Rasmus Andersson) and **JetBrains Mono** 2.304 (The
  JetBrains Mono Project Authors) are the app's type, shipped in `app/web/fonts` from their official
  releases, under the SIL Open Font License 1.1 (its text is beside them). Windows' own fonts
  (Segoe UI, Cascadia Mono) stand in for any letter they lack.
- **Python 3.12**, **PyTorch**, **NumPy**, and for the downloads and the first studies Hugging
  Face's `transformers`, `safetensors`, `huggingface_hub` and Apache Arrow's `pyarrow`: the lab
  (`docs/setup.md`, step 3).
- **Git for Windows**: its bash runs the launchers, with its `curl` and `cygpath`.
- **PowerShell 7** runs the folder dialog of the app in the Edge window.
- **Windows' own picture decoder** (Windows Imaging Component, through the `windows` crate) reads
  pictures for the vision encoder: PNG, JPEG, GIF, BMP and TIFF, of which PNG and JPEG were tested.
- **poppler** (optional), the Windows build of `oschwartz10612/poppler-windows`, release 26.09.0-0:
  Claude Code's Read tool uses its `pdftoppm` to turn a PDF's pages into pictures. The download is not
  part of this repository (`docs/setup.md`, step 6). Poppler's own license was not verified here; the
  download carries no license file for it.
- **Claude Code**, Anthropic's coding tool, is the client the server was built to serve (version
  2.1.332, `results/client.md`). The server speaks two API shapes: **Anthropic's Messages API**
  (`engine/src/server/messages.rs`) and **OpenAI's Chat Completions API** (`engine/src/server.rs`).
- **DuckDuckGo**'s HTML results page answers the web search tool (`app/claude/tools-server.mjs`).

**The Rust crates**, every one in `engine/Cargo.lock`, `rigprobe/Cargo.lock` and
`ssdprobe/Cargo.lock` (`ssdprobe` has none), with the license its own `Cargo.toml` states in the
copy Cargo fetched on the project's PC. The engine names four directly: `wgpu` (the GPU), `ash`
(Vulkan), `pollster` (waits on wgpu's futures) and `windows` (the picture decoder); `rigprobe` adds
`serde_json` (it writes `results/rig.json`).

| Crate | Version | License |
|---|---|---|
| arrayvec | 0.7.8 | MIT OR Apache-2.0 |
| ash | 0.38.0+1.3.281 | MIT OR Apache-2.0 |
| autocfg | 1.5.1 | Apache-2.0 OR MIT |
| bit-set | 0.8.0 | Apache-2.0 OR MIT |
| bit-vec | 0.8.0 | Apache-2.0 OR MIT |
| bitflags | 2.13.2 | MIT OR Apache-2.0 |
| bytemuck | 1.25.2 | Zlib OR Apache-2.0 OR MIT |
| bytemuck_derive | 1.12.1 | Zlib OR Apache-2.0 OR MIT |
| cfg-if | 1.0.5 | MIT OR Apache-2.0 |
| cfg_aliases | 0.2.2 | MIT |
| codespan-reporting | 0.11.1 | Apache-2.0 |
| document-features | 0.2.12 | MIT OR Apache-2.0 |
| equivalent | 1.0.3 | Apache-2.0 OR MIT |
| foldhash | 0.1.5 | Zlib |
| gl_generator | 0.14.0 | Apache-2.0 |
| glow | 0.16.0 | MIT OR Apache-2.0 OR Zlib |
| glutin_wgl_sys | 0.6.1 | Apache-2.0 |
| gpu-alloc | 0.6.2 | MIT OR Apache-2.0 |
| gpu-alloc-types | 0.3.1 | MIT OR Apache-2.0 |
| gpu-allocator | 0.27.0 | MIT OR Apache-2.0 |
| gpu-descriptor | 0.3.2 | MIT OR Apache-2.0 |
| gpu-descriptor-types | 0.2.0 | MIT OR Apache-2.0 |
| hashbrown | 0.15.5, 0.17.2 | MIT OR Apache-2.0 |
| heck | 0.5.0 | MIT OR Apache-2.0 |
| hexf-parse | 0.2.1 | CC0-1.0 |
| indexmap | 2.14.2 | Apache-2.0 OR MIT |
| itoa | 1.0.19 | MIT OR Apache-2.0 |
| khronos-egl | 6.0.0 | MIT/Apache-2.0 |
| khronos_api | 3.1.0 | Apache-2.0 |
| libc | 0.2.191 | MIT OR Apache-2.0 |
| libloading | 0.8.9 | ISC |
| litrs | 1.0.1 | MIT OR Apache-2.0 |
| lock_api | 0.4.14 | MIT OR Apache-2.0 |
| log | 0.4.35 | MIT OR Apache-2.0 |
| memchr | 2.8.3 | Unlicense OR MIT |
| naga | 24.0.0 | MIT OR Apache-2.0 |
| num-traits | 0.2.19 | MIT OR Apache-2.0 |
| once_cell | 1.21.4 | MIT OR Apache-2.0 |
| ordered-float | 4.6.0 | MIT |
| parking_lot | 0.12.5 | MIT OR Apache-2.0 |
| parking_lot_core | 0.9.12 | MIT OR Apache-2.0 |
| pkg-config | 0.3.34 | MIT OR Apache-2.0 |
| pollster | 0.4.0 | Apache-2.0/MIT |
| presser | 0.3.1 | MIT OR Apache-2.0 |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 |
| profiling | 1.0.18 | MIT OR Apache-2.0 |
| quote | 1.0.47 | MIT OR Apache-2.0 |
| range-alloc | 0.1.5 | MIT OR Apache-2.0 |
| raw-window-handle | 0.6.2 | MIT OR Apache-2.0 OR Zlib |
| renderdoc-sys | 1.1.0 | MIT OR Apache-2.0 |
| rustc-hash | 1.1.0 | Apache-2.0/MIT |
| rustversion | 1.0.23 | MIT OR Apache-2.0 |
| scopeguard | 1.2.0 | MIT OR Apache-2.0 |
| serde_core | 1.0.229 | MIT OR Apache-2.0 |
| serde_json | 1.0.154 | MIT OR Apache-2.0 |
| smallvec | 1.16.6 | MIT OR Apache-2.0 |
| spirv | 0.3.0+sdk-1.3.268.0 | Apache-2.0 |
| static_assertions | 1.1.0 | MIT OR Apache-2.0 |
| strum, strum_macros | 0.26.3, 0.26.4 | MIT |
| syn | 2.0.119, 3.0.10 | MIT OR Apache-2.0 |
| termcolor | 1.4.1 | Unlicense OR MIT |
| thiserror, thiserror-impl | 1.0.69, 2.0.21 | MIT OR Apache-2.0 |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-width | 0.1.14 | MIT OR Apache-2.0 |
| unicode-xid | 0.2.6 | MIT OR Apache-2.0 |
| wgpu, wgpu-core | 24.0.5 | MIT OR Apache-2.0 |
| wgpu-hal | 24.0.4 | MIT OR Apache-2.0 |
| wgpu-types | 24.0.0 | MIT OR Apache-2.0 |
| winapi-util | 0.1.11 | Unlicense OR MIT |
| windows, windows-core, windows-implement, windows-interface | 0.58.0 | MIT OR Apache-2.0 |
| windows-link | 0.2.1 | MIT OR Apache-2.0 |
| windows-result | 0.2.0 | MIT OR Apache-2.0 |
| windows-strings | 0.1.0 | MIT OR Apache-2.0 |
| windows-sys | 0.61.2 | MIT OR Apache-2.0 |
| windows-targets, windows_x86_64_msvc | 0.52.6 | MIT OR Apache-2.0 |
| xml-rs | 0.8.29 | MIT |
| zmij | 1.0.23 | MIT |

Also in the lock files, but never fetched on the project's PC, so not compiled into its builds
(crates for other platforms, or for features not used); their licenses were not read:
android_system_properties, bitflags 1.3.2, block, bumpalo, core-foundation, core-foundation-sys,
core-graphics-types, foreign-types, foreign-types-macros, foreign-types-shared, futures-core,
futures-task, futures-util, jni-sys, jni-sys-macros, js-sys, malloc_buf, metal, ndk-sys, objc,
paste, pin-project-lite, redox_syscall, serde, serde_derive, slab, slotmap, tokio, version_check,
wasm-bindgen and its four helper crates, web-sys, and the `windows_*` import crates for aarch64,
i686 and the GNU targets.

**The crates of `Keyhole.exe`** (`app/native/Cargo.lock`), the app's window: it names `tauri` 2.13.0,
`tauri-build` 2.8.0, `tauri-plugin-dialog` 2.9.0, `tauri-plugin-opener` 2.7.3 and `serde_json`. Of the 436
crates in its lock file, these 249 are the ones Cargo resolves for Windows (`cargo metadata --filter-platform
x86_64-pc-windows-msvc`), each with the license its own `Cargo.toml` states, grouped by that license; the others
are for other platforms and were not read. Some are used only while it is built (`tauri-build`, `tauri-codegen`,
the macros).

- MIT OR Apache-2.0 (120): anyhow 1.0.105, base64 0.23.1, bitflags 2.13.2, block-buffer 0.12.1, camino 1.2.6, cargo-platform 0.3.3, cc 1.12.0, cfg-if 1.0.5, chrono 0.4.45, cookie 0.18.3, cpufeatures 0.3.1, crc32fast 1.5.6, crossbeam-channel 0.5.17, crossbeam-utils 0.8.23, crypto-common 0.2.2, deranged 0.5.9, digest 0.11.3, dirs 7.0.0, dirs-sys 0.5.0, displaydoc 0.2.7, dtoa 1.0.11, dyn-clone 1.0.20, erased-serde 0.4.11, fdeflate 0.3.7, find-msvc-tools 0.1.16, flate2 1.1.11, form_urlencoded 1.2.3, getrandom 0.3.4, getrandom 0.4.3, glob 0.3.4, hashbrown 0.12.3, hashbrown 0.17.2, heck 0.5.0, hex 0.4.3, html5ever 0.40.1, http 1.5.0, hybrid-array 0.4.15, idna 1.1.0, itoa 1.0.19, jsonptr 0.8.2, keyboard-types 0.8.3, libc 0.2.191, lock_api 0.4.14, log 0.4.35, markup5ever 0.40.0, mime 0.3.18, num-conv 0.2.2, num-traits 0.2.19, once_cell 1.21.4, parking_lot 0.12.5, parking_lot_core 0.9.12, percent-encoding 2.3.2, png 0.18.1, powerfmt 0.2.1, proc-macro2 1.0.107, quote 1.0.47, ref-cast 1.0.27, ref-cast-impl 1.0.27, regex 1.13.2, regex-automata 0.4.19, regex-syntax 0.8.12, rustc_version 0.4.1, scopeguard 1.2.0, semver 1.0.28, serde 1.0.229, serde_core 1.0.229, serde_derive 1.0.229, serde_derive_internals 0.29.1, serde_json 1.0.154, serde_repr 0.1.21, serde_spanned 1.1.3, serde_with 3.25.0, serde_with_macros 3.25.0, serde-untagged 0.1.9, serialize-to-javascript 0.1.2, serialize-to-javascript-impl 0.1.2, servo_arc 0.5.0, sha2 0.11.3, shlex 2.0.1, siphasher 1.0.4, smallvec 1.16.6, socket2 0.6.5, softbuffer 0.4.8, stable_deref_trait 1.2.1, string_cache 0.11.0, string_cache_codegen 0.11.2, syn 2.0.119, syn 3.0.10, tendril 0.5.1, thiserror 2.0.21, thiserror-impl 2.0.21, time 0.3.55, time-core 0.1.9, time-macros 0.2.32, toml 1.2.3+spec-1.1.0, toml_datetime 1.1.3+spec-1.1.0, toml_parser 1.1.7+spec-1.1.0, toml_writer 1.2.0+spec-1.1.0, tray-icon 0.27.0, typeid 1.0.3, typenum 1.20.1, unicode-segmentation 1.13.3, url 2.5.9, web_atoms 0.3.0, web-time 1.1.0, windows 0.62.2, windows-collections 0.3.2, windows-core 0.62.2, windows-future 0.3.2, windows-implement 0.60.2, windows-interface 0.59.3, windows-link 0.101.0, windows-link 0.2.1, windows-numerics 0.3.1, windows-result 0.4.1, windows-strings 0.5.1, windows-sys 0.101.0, windows-sys 0.61.2, windows-threading 0.2.1, windows-version 0.1.7.
- MIT (45): bytes 1.12.2, cargo_metadata 0.23.1, cfb 0.14.0, darling 0.24.1, darling_core 0.24.1, darling_macro 0.24.1, derive_more 2.1.1, derive_more-impl 2.1.1, dom_query 0.30.0, embed-resource 3.0.12, ico 0.6.0, infer 0.22.0, mio 1.2.5, new_debug_unreachable 1.0.6, open 5.4.5, phf 0.14.0, phf_codegen 0.14.0, phf_generator 0.14.0, phf_macros 0.14.0, phf_shared 0.14.0, plist 1.10.5, precomputed-hash 0.1.1, quick-xml 0.42.0, rfd 0.18.0, schemars 0.8.22, schemars 0.9.0, schemars 1.2.3, schemars_derive 0.8.22, simd-adler32 0.3.10, strsim 0.11.1, synstructure 0.14.0, tauri-winres 0.3.7, tokio 1.54.1, tracing 0.1.44, tracing-attributes 0.1.31, tracing-core 0.1.36, urlpattern 0.6.0, vswhom 0.1.0, vswhom-sys 0.1.3, webview2-com 0.39.1, webview2-com-macros 0.8.1, webview2-com-sys 0.39.1, winnow 1.0.5, winreg 0.56.0, zmij 1.0.23.
- Apache-2.0 OR MIT (30): autocfg 1.5.1, bit-set 0.11.1, bit-vec 0.10.2, cargo_toml 1.0.1, const-oid 0.10.3, ctor 1.0.14, equivalent 1.0.3, fastrand 2.5.0, idna_adapter 1.2.2, indexmap 1.9.3, indexmap 2.14.2, muda 0.22.0, pin-project-lite 0.2.18, rustc-hash 2.1.3, tauri 2.13.0, tauri-build 2.8.0, tauri-codegen 2.8.0, tauri-macros 2.8.0, tauri-plugin 2.8.0, tauri-plugin-dialog 2.9.0, tauri-plugin-fs 2.8.0, tauri-plugin-opener 2.7.3, tauri-runtime 2.13.0, tauri-runtime-wry 2.13.0, tauri-utils 2.11.0, utf_types 1.0.0, utf8_iter 1.1.0, uuid 1.29.3, window-vibrancy 0.8.1, wry 0.58.2.
- Unicode-3.0 (18): icu_collections 2.4.0, icu_locale_core 2.4.0, icu_normalizer 2.4.0, icu_normalizer_data 2.4.0, icu_properties 2.4.0, icu_properties_data 2.4.0, icu_provider 2.4.0, litemap 0.8.3, potential_utf 0.1.6, tinystr 0.8.5, writeable 0.6.4, yoke 0.8.4, yoke-derive 0.8.4, zerofrom 0.1.8, zerofrom-derive 0.1.8, zerotrie 0.2.5, zerovec 0.11.9, zerovec-derive 0.11.7.
- Unlicense OR MIT (12): aho-corasick 1.1.5, byteorder 1.5.0, jiff 0.2.46, jiff 1.0.3, jiff-core 0.1.8, jiff-core 1.0.2, jiff-tzdb 0.1.10, jiff-tzdb 1.0.0, jiff-tzdb-platform 0.1.3, jiff-tzdb-platform 1.0.0, memchr 2.8.3, winapi-util 0.1.11.
- MPL-2.0 (5): cssparser 0.38.0, cssparser-macros 0.7.1, dtoa-short 0.3.5, option-ext 0.2.0, selectors 0.41.0.
- MIT/Apache-2.0 (4): bs58 0.5.1, ident_case 1.0.1, json-patch 5.0.0, version_check 0.9.5.
- MIT OR Apache-2.0 OR Zlib (2): raw-window-handle 0.6.2, static_vcruntime 3.0.0.
- MIT OR Zlib OR Apache-2.0 (2): miniz_oxide 0.8.9, miniz_oxide 0.9.1.
- Unlicense/MIT (2): same-file 1.0.6, walkdir 2.5.1.
- Zlib (2): foldhash 0.2.0, zlib-rs 0.6.9.
- (MIT OR Apache-2.0) AND Unicode-3.0 (1): unicode-ident 1.0.27.
- 0BSD OR MIT OR Apache-2.0 (1): adler2 2.0.1.
- Apache-2.0 (1): tao 0.38.0.
- Apache-2.0 / MIT (1): fnv 1.0.7.
- Apache-2.0 AND MIT (1): dpi 0.1.2.
- CC0-1.0 OR MIT-0 OR Apache-2.0 (1): dunce 1.0.5.
- Zlib OR Apache-2.0 OR MIT (1): tinyvec 1.13.3.

## The ideas

`docs/prior-art.md` records, idea by idea, who had it first and how it was read. What the engine
uses, tried, or only measured against:

| Idea | Who | Here |
|---|---|---|
| Experts in VRAM, RAM and on the SSD, computed exactly | SSD-LLaMA (arXiv 2609.18110), SGLang's SSD Expert Pack (LMSYS), FlashMoE (arXiv 2601.17063), BigMoeOnEdge | **used**: the engine's design |
| A hot-expert cache in VRAM with misses computed on the CPU | llama.cpp's `--moe-cache-mib` and `--moe-cache-cpu-share`; tinyserve; Fiddler (arXiv 2402.07033) | **used** |
| Speed is bandwidth over the bytes a token reads | "Cacheable by Design?" (arXiv 2608.18261), stated and measured there | **used** as the starting thesis |
| Routing toward the experts in memory, or standing in for a missing one | Cache-Prior (Skliar et al., Qualcomm AI Research, arXiv 2412.00099), whose fully cache-driven setting is the engine's stand-in; SMoE (arXiv 2508.18983); BuddyMoE (arXiv 2511.10054) | **used**: never waiting |
| Which expert leaves memory: counts that fade, weighed against the time unused | LRFU (Lee et al., IEEE Transactions on Computers, 2001); the form pointed to by LRB (Song et al., NSDI 2020); measured against Belady's MIN, LRU-K, 2Q, LIRS, ARC, LeCaR, S3-FIFO | **used**: RAM kept by worth (`engine/src/store.rs`) |
| A fast tier with two kinds of access; a profile of popular experts | CLIC (FAST 2009), HeMem (SOSP 2021), GreedyDual-Size (1997); Fiddler | **used**: in a prompt's trades, what written tokens used ranks first |
| A fixed number of experts trading places between GPU and CPU as tokens pass | DALI (arXiv 2602.03495) | **used**: a written token's moves |
| Reading experts ahead from the next layer's router | Eliseev and Mazur (arXiv 2312.17238), HOBBIT (arXiv 2411.01433); Pre-gated MoE, EdgeMoE, SiDA-MoE, MoE-Infinity | **tried**, taken out ([negative results](docs/negative-results.md)) |
| Experts picked together | ExFlow, GRACE-MoE, CAP, task-aware grouping; Griffioen and Appleton (1994), C-Miner (FAST 2004); ProMoE, Fate | **measured against**: 0.3 points |
| Ending a reply's thinking at a budget | the Qwen3 Technical Report's recipe (arXiv 2505.09388); llama.cpp's `--reasoning-budget`; vLLM's `thinking_token_budget`; TensorRT-LLM | **used**: the server's cap |
| Drafting tokens and checking them in one pass | speculative decoding (Leviathan et al., arXiv 2211.17192; Chen et al., arXiv 2302.01318), blockwise parallel decoding (Stern et al., arXiv 1811.03115), Medusa, EAGLE, multi-token prediction (Gloeckle et al., arXiv 2404.19737), DeepSeek-V3's MTP (arXiv 2412.19437), whose design the model's head follows | **used**: the head in exact mode |
| Drafts copied from the prompt | Prompt Lookup Decoding (Saxena, 2023); llama.cpp's `examples/lookup` | **tried** on recorded sessions |
| Reading a model's drifted tool calls: the call as JSON in its wrapper, a parameter's tag as the opener, a call without its wrapper, two calls in one wrapper, an opener off by a token, a value on its tag's line, the arguments as one object, a damaged parameter opener, a tool's name off by its spelling | Strata (Niko1221 and the Strata contributors, MIT, `github.com/Niko1221/Strata`, read at commit c234774), its tool-call shapes from a corpus credited to `signalnine/q27` | **used**, the shapes only, no code taken: the server's reader of Qwen's replies (`engine/src/qwen.rs`, `Shape`; [prior art](docs/prior-art.md), "Strata") |
| Writing a reply again once when it ends in call markup that is no call; a drafting head over a list of tokens with its experts in 2 bits | Strata, as above | **read, not built**: ideas only, no code taken ([prior art](docs/prior-art.md), "Strata") |
| Expert slots lent to a long prompt's buffers and refilled after | Strata, as above | **built, behind a switch**, the idea only, no code taken: with `KEYHOLE_LEND` the batch's rows' part past 1,024 positions holds experts while no longer piece runs (`engine/src/qwen4.rs`, `Lend`; [results](results/qwen-read.md), "The batch's rows lent to experts") |
| The experts the GPU lacks shared between the GPU, over the link, and the CPU, the share set from their measured speeds | Strata's `--pcie-frac`, as above | **used**, the idea only, no code taken: a long read's scratch takes RAM's most picked experts while the CPU's predicted time for the rest is longer than the GPU's (`engine/src/qwen4/batch.rs`, `scratch_choice`; [results](results/qwen-read.md), "A long read deep in a context") |
| Checkpoints of a context's state | llama.cpp's server, `--ctx-checkpoints` and `--swa-checkpoints` | **used**: the engine's checkpoints |
| A checkpoint kept for good where the system prompt and the tools end | Strata's conversation cache, as above; llama.cpp's server's reuse of a shared prefix (`cache_prompt`) | **used**, the idea only, no code taken: the server's checkpoint at the start's end (`engine/src/server.rs`; [prior art](docs/prior-art.md), "Strata") |
| A local server that refuses web pages by a request's `Host` and `Origin` | NCC Group's advisory on Ollama's DNS rebinding (CVE-2024-28224); GitHub's "Localhost dangers: CORS and DNS rebinding" (Stubbings, 2025) | **used**: the server's 403 |
| Rounding weights against their inputs | GPTQ (Frantar et al., arXiv 2210.17323); llama.cpp's importance matrix (pull request 4861); AWQ | **tried**: GPTQ and the diagonal, no copy made; AWQ not tried |
| More bits for some layers of a tensor | llama.cpp's mixed presets | **used** in spirit: `qwen-lean`'s plan by layer, chosen by measurement |
| Fewer bits for experts in slower memory | HOBBIT, EdgeMoE; nested precision in D2MoE and SliceMoE | **tried**: 3-bit experts in RAM (`--small-ram`) |
| The model's own parts | DeltaNet (arXiv 2406.06484), Gated DeltaNet (arXiv 2412.06464), Gated Attention (arXiv 2505.06708), Hyper-Connections (arXiv 2409.19606) and mHC (arXiv 2512.24880), DeepSeek Sparse Attention (arXiv 2512.02556), Native Sparse Attention (arXiv 2502.11089), Engram (arXiv 2601.07372); in vision ViT, SoViT, SigLIP, NaViT, Qwen2-VL's M-RoPE, Qwen3-VL | **implemented**: these are the model's, not ours |

## Data and measurements of others

- **WikiText-2** (`Salesforce/wikitext`, the `wikitext-2-raw-v1` test set; Merity, Xiong, Bradbury,
  Socher, "Pointer Sentinel Mixture Models", 2016, arXiv 1609.07843), text of Wikipedia's
  contributors. The warm-up file is which experts the model picked on 1,200 tokens of its first
  article (`engine/fixtures/qwen-warm-wiki-1200.bin`: expert numbers only, no text), and so are the
  other warm-up fixtures; 60 of its rows are among the tokenizer's test texts as tokens
  (`engine/fixtures/qwen-texts.bin`), and the first 1,200 tokens of that article are the app's measurement of a tool's
  result (`engine/fixtures/qwen4-35b-wiki-1200.bin`, `app/bench.mjs`); those stay under CC BY-SA, as `NOTICE` says. The lab's
  long texts come from it, and so does part of gpt-oss's recorded routing in `results/archive/traces/`
  (`wiki-*.npz`); the rest there (`chat-*.npz`) is routing on the lab's own chat prompts.
- **Wikipedia**: the gates' prose prompt (`engine/fixtures/qwen-ref-prose-tokens.*`) is the opening
  of its article on the Eiffel Tower, as tokens; it stays under Wikipedia's license, as `NOTICE` says.
- **The Unicode Consortium's character data**: the tokenizer's tables of letters and numbers
  (`engine/src/tokenizer/letters.rs`) are generated from Python's copy of it, under the Unicode
  License V3, "Copyright © 1991-2026 Unicode, Inc." (its text is in `NOTICE`).
- **The tasks** of the lab's yardstick are made by `lab/tasks.py` from a seed; no outside dataset.
- **Chips and Cheese**, "Pushing AMD's Infinity Fabric to its Limits", and the ISSCC paper it cites:
  the measurement (64.29 GB/s from one core die of a 7950X3D) by which the records explain the RAM's
  62 to 63 GB/s here (`results/qwen-kernels.md`, the second pass).
- **The Qwen model card's sampling settings** for thinking mode are the server's defaults, as the
  model file also carries them; the card's other set, for thinking off, is not used
  (`docs/prior-art.md`, "Sampling for code"; `docs/limits.md`).
