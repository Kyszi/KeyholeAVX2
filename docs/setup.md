# Setting up Keyhole on a new PC

**To use Keyhole, take the release instead:** unpack `Keyhole-VERSION-windows-x64.zip`, run `Keyhole.exe`, and
download a model file on its Models page (README.md, "Quick start"; [app.md](app.md) is the app's guide). Nothing
below is needed for that. The release is made from a clone by `node app/release/pack.mjs`, after `cargo build
--release` of the engine (step 5) and of `app/native` (`Keyhole.exe`, [app.md](app.md), "Starting it").

This page takes a clone from `git clone` to the model answering in the Keyhole app (`Keyhole.cmd`), in its chat or in
Claude Code, and says what the terminal's scripts read. The engine runs two models: Qwen4-35B-A3B, in several files of
32 to 60 GB whose experts all fit VRAM and RAM, and Qwen3.8-Flash-Next, 102 GB in 4 bits, which reads experts from the
drive as it writes. Each step gives the command, its cost where a record has it, and a check.

Words used below:

- **The engine**: this repository's program (`engine/`). It runs the model on the GPU and the CPU and serves it at
  `http://127.0.0.1:8080`.
- **Experts**: each layer's small networks (Qwen4-35B-A3B 256 a layer, 8 a token; Flash-Next 512 a layer, 10 a token).
  The engine keeps the most used in VRAM, the others in RAM it locks (16 to 24 GB by file), and for Flash-Next reads
  the rest from the drive.
- **Exact** and **never waiting**: [modes.md](modes.md).
- **The scripts**: `chat.sh` (a chat in the terminal, and the one place that turns a mode's word into files and
  flags), `serve.sh` (the engine served to other programs) and `code.sh` (Claude Code on the engine). They are bash
  scripts and run in Git for Windows' bash. The app starts the engine itself, with the same files and flags as
  `chat.sh`'s word (`app/engine/modes.mjs`), and runs `code.sh` for Claude Code.
- **The rig lock**: while an engine runs, the app or the script that started it holds a lock (`rig.lock` in the
  clone's `.git`, or in `results/cache` in a folder that is not a git checkout), because two engines do not fit in
  memory. A second start waits until the first ends.

Run every command in Git Bash, in the clone's folder.

## 1. What the PC needs

**Tried on** Windows 11 with a 16 GB AMD card (an RX 7900 GRE and an RX 9070 XT), 32 GB of RAM and an NVMe SSD.
Other setups may work and are not verified.

| What | The project's PC ([results/rig.json](../results/rig.json)) | Also run on |
|---|---|---|
| GPU | AMD Radeon RX 7900 GRE, 16 GB, through Vulkan (no CUDA), driver Adrenalin 26.11.2. In the BIOS, set the PCIe x16 slot to Gen4, not Auto (step 8). | An RX 9070 XT (RDNA4, drivers 32.0.31044.16 and 32.0.32029.2010), whose driver computes some kernels' arrays wrong: the engine finds that at its start and compiles their loops written out ([results/rx9070xt.md](../results/rx9070xt.md)). |
| CPU | x86-64 with AVX2, FMA and F16C at least. AVX-512 (F and BW) is used where the processor has it; forced onto the AVX2 path, the project's PC wrote 3 to 5% slower, with the same bits ([results/avx2.md](../results/avx2.md)). Without AVX2 the CPU's kernels run in plain code, far slower. The project's PC: Ryzen 7 7800X3D. | A Ryzen 9 5900X (AVX2, no AVX-512). |
| RAM | 32 GB. The engine locks 16 to 24 GB of it for experts, by file (step 7). | 32 GB of DDR4. |
| Drive | An NVMe SSD with room for the model files (step 4). Flash-Next's speed follows the drive's: the project's drive reads its file at 6.2 to 6.6 GB/s when the file is new (step 4). | |
| Windows | Windows 11. No step needs admin rights. | |
| Git for Windows | Its bash runs the scripts, the model's commands in the app, and Claude Code's launcher; the scripts also use its `cygpath`, and the checks below its `stat`. | |
| Rust | The stable toolchain for `x86_64-pc-windows-msvc`, with Visual Studio's C++ build tools to link. | |
| Node.js | 18.17 or newer on the PATH for `Keyhole.cmd`: it runs the app's host (`app/main.mjs`) and the tools' server for Claude Code (`app/claude/tools-server.mjs`). The app was run with 26.13 (`app/checks.mjs`). | |
| Claude Code | Only if it is the client you want (the app's chat needs none): `claude` on the PATH. `code.sh` starts it with `--bare --model keyhole --strict-mcp-config --mcp-config --settings --append-system-prompt --effort`. Recorded with 2.1.332 (`results/client.md`). | |
| PowerShell 7 | Only for the app in an Edge window (`Keyhole.cmd` where `Keyhole.exe` is not built): its folder and file dialogs open through `pwsh`. | |
| Python 3.12 | Through the `py` launcher, for the by-hand download in step 4 and the files of step 6; not for the release or the app's downloads. | |

## 2. The repository

```
git clone REPOSITORY_URL Keyhole
cd Keyhole
```

Check the tools of step 1:

```
bash chat.sh models          # seventeen lines, a launcher word each; the first: qwen<TAB>Qwen3.8-Flash-Next, never waiting for the SSD, with its drafting head (...); the default
node app/tests/claude-tools.mjs     # ok
claude --version             # the version of Claude Code
```

## 3. Python, for the one-time steps

The CPU-only lab environment: the torch and numpy that the scripts of step 6 need, and `hf`, the download tool of
the by-hand way in step 4. Skip it if the app downloads the files and you run only words that need no file made by a
script (every word but `qwen-lean` and `qwen-fixed8`).

```
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install transformers safetensors pyarrow huggingface_hub
```

Check (no model needed, a second or two):

```
.venv/Scripts/python -I lab/qwen4_lossy.py selfcheck
# selfcheck: Q4_0, Q8_0, IQ4_NL (48 of 48 blocks to the code and scale as llama.cpp's loop, the rest near ties), variants, changed picks
```

## 4. The model's files

**In the app.** Its **Models** page lists every file the engine runs (the catalog, `app/models/catalog.mjs`, which
pins each file's repository, revision, size and SHA-256), downloads them one at a time, and has the engine make the
files made on this PC ([app.md](app.md), "Models"). The folder is `models/` beside the scripts unless you choose
another there. What follows is the same set by hand.

### Qwen4-35B-A3B, for the `qwen4-35b` words

Each file is a launcher word ([modes.md](modes.md), "Qwen4-35B-A3B's words, by file"). The sizes and revisions are the
catalog's; each file's SHA-256 is in the catalog, in [qwen4-35b.md](qwen4-35b.md), section 1, and in
[results/quants.md](../results/quants.md), "The files". The warm-up file is in the repository
(`engine/fixtures/qwen4-35b-warm-wiki-1200.bin`).

| Folder in `models/` | File | Repository | Words |
|---|---|---|---|
| `Qwen4-35B-A3B-UD-GGUF/` | unsloth's `UD-IQ4_XS` (32.0 GB), `UD-Q4_K_M` (35.2), `UD-Q4_K_XL` (36.2), `UD-Q5_K_M` (42.4), `UD-Q5_K_XL` (43.2), `UD-Q6_K_XL` (52.2), each in two parts | `unsloth/Qwen4-35B-A3B-GGUF`, revision `85a51187d937`, a folder of each name there | `qwen4-35b-iq4xs`, `-q4km`, `-q4kxl`, `-q5km`, `-q5kxl`, `-q6kxl` ([quants.md](quants.md)) |
| `Qwen4-35B-A3B-GGUF/` | `Qwen4-35B-A3B-Q8_0` (60.0 GB in two parts) and the vision file `mmproj-F16.gguf` (0.9 GB) | the same | `qwen4-35b-exact`, `qwen4-35b` |
| `Qwen4-35B-A3B-GGUF/` | the drafting head `mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB), used by every word | the same, revision `252c8a4e6592`, `MTP/` there | |
| `Qwen4-35B-A3B-GGUF/` | `Qwen4-35B-A3B-Q8_0-experts-IQ4_NL` (43.5 GB) and the head's 4-bit copy `mtp-Qwen4-35B-A3B-Q4_0.gguf` (1.1 GB), made on this PC | not downloaded | `qwen4-35b-q4`; the copy serves every 4- to 6-bit word |
| `Qwen4-35B-A3B-Uncensored-GGUF/` | `Qwen4-35B-A3B-Uncensored-Q8_0` (59.4 GB, OpenUncensored's) and `...-Q8_0-experts-IQ4_NL` (43.0), made on this PC | `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`, revision `81a0b3d826fc` | `qwen4-35b-unc-q8`, `qwen4-35b-unc` |
| `Swift-Qwen4-35B-A3B-GGUF/` | ukisai's `Swift-Qwen4-35B-A3B-IQ4_XS` (32.0 GB), `Q8_0` (60.0), `Q5_K_M` (42.4), `Q4_K_M` (35.2), `Q4_K_XL` (36.2), `Q5_K_XL` (43.2), `Q6_K_XL` (52.2), each in two parts; each second part is unsloth's file of the same packing's, linked where that is here | `ukisai/Swift-Qwen4-35B-A3B-GGUF`, revision `13978aa0c053`, a folder of each name there | `qwen4-35b-swift`, `-swift-exact`, `-swift-q5km`, `-swift-q4km`, `-swift-q4kxl`, `-swift-q5kxl`, `-swift-q6kxl` ([qwen4-35b.md](qwen4-35b.md), section 11) |

The files made on this PC are made by the engine from the files above them: the app's **Make**, or from a terminal,
each command in its files' folder,

```
keyhole-engine make head-q4 mtp-Qwen4-35B-A3B-Q8_0.gguf mtp-Qwen4-35B-A3B-Q4_0.gguf
keyhole-engine make experts-iq4nl Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf
keyhole-engine make uncensored-iq4nl Qwen4-35B-A3B-Uncensored-Q8_0.gguf Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf
```

(`engine/target/release/keyhole-engine.exe` in a clone, `bin/keyhole-engine.exe` in the release). Each writes its
file as NAME.part, which takes the file's name once it is whole, and the same bytes as llama.cpp's `llama-quantize`
(b12977) made from the same file, in 0.85 s, 33 s and 49 s on the project's
PC ([results/made-files.md](../results/made-files.md); the llama-quantize commands are in [qwen4-35b.md](qwen4-35b.md),
sections 9 and 10). The 4-bit-experts file's second part is the 8-bit file's second part, byte for byte: the app
links it; by hand, link it (`mklink /H`) or copy it under its name. The head's 4-bit copy is optional: where it is
there, the 4- to 6-bit words draft with it (a draft step 1.0 to 1.2 ms for 1.7, and 385 experts more in VRAM;
[qwen4-35b.md](qwen4-35b.md), section 9).

### Qwen3.8-Flash-Next, for the `qwen` words

The files come from `ggml-org/Qwen3.8-Flash-Next-GGUF` at revision `a3e717e66206`; the command is the one in
`results/models.md`:

```
.venv/Scripts/hf download ggml-org/Qwen3.8-Flash-Next-GGUF mmproj-Qwen3.8-Flash-Next-Q8_0.gguf mtp-Qwen3.8-Flash-Next-Q4_0.gguf Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf --local-dir models/Qwen3.8-Flash-Next-GGUF
```

| File in `models/Qwen3.8-Flash-Next-GGUF/` | Bytes | What it is | Needed by |
|---|---|---|---|
| `Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf` | 10,945,568 | the first part: settings, tokenizer, chat template | every word |
| `Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf` | 102,037,963,584 | the second part: every tensor | every word but `qwen-q8` |
| `mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` | 616,703,104 | the vision file | optional: without it the model does not see pictures |
| `mtp-Qwen3.8-Flash-Next-Q4_0.gguf` | 2,199,652,640 | the drafting head | optional: without it `qwen` and `qwen-exact` write slower |

The command takes the repository's current files: if the sizes differ, the files have changed since. Check:

```
stat -c '%s %n' models/Qwen3.8-Flash-Next-GGUF/*.gguf
```

### Write the large file anew, in order (worth a few minutes)

Flash-Next reads experts from the drive as it writes, so its speed follows the rate at which the drive gives single
matrices of its file, and on the project's drive a file that has aged reads slower. The file as downloaded gave 3.4 to
3.6 GB/s, a copy written in one go, in order, 6.6; with the copy in its place the code prompt read at 145 to 147 tok/s
where it read at 85 to 93, the reply never waiting wrote 48 tok/s where it wrote 43 to 46, and exact mode 31 where it
wrote 21. The bytes are the same, so the output is ([results/qwen-read.md](../results/qwen-read.md), "A fresh copy",
"The file written anew" and "The other large files"). It takes the file's size in free space while both exist.

```
bash refresh.sh qwen                  # each of the word's files over 1 GB; or a file's path for that one file
KEYHOLE_DRY=1 bash refresh.sh qwen    # what it would do: the files, their sizes, the free space, the minutes
```

It takes the rig for its whole run, and refuses while a job or an engine holds it, while the file's volume has less
free than the file's size and 8 GB to spare, and while an older copy is still kept as `NAME.as-downloaded`. It copies
the file unbuffered with its size set first (`robocopy . rewrite-tmp FILE /J`), compares the copy with the file
(`cmp`), gives the old file its second name as a hard link and moves the copy onto the model's name in one rename, so
that the name holds a whole file at every moment; a copy that differs is deleted and the file left as it was.
`bash refresh.sh WORD --delete-old` deletes `NAME.as-downloaded` once the copy has the name.

The step may need repeating after some days: the file read 6.3 GB/s just after it was written again and 5.1 a day or
two later ([results/now.md](../results/now.md)). Every load says the rate the drive gave it (`the drive: ... GB/s`),
and the app's Engine screen shows it ([app.md](app.md)); `KEYHOLE_SSD_LOG=FILE` with
`python -I ssdprobe/ssdlog.py FILE` says more of a run.

### Flash-Next's 8-bit file, for `qwen-q8` (optional)

The same model from the same repository with every tensor the 4-bit file holds in IQ4_NL (the experts and a few small
tensors) in Q8_0. Only `qwen-q8` reads it ([modes.md](modes.md)); `qwen-fixed8` needs 0.38 GB of it, which step 6
takes without the rest. The vision file above serves it; `qwen-q8` runs without the head.

```
.venv/Scripts/hf download ggml-org/Qwen3.8-Flash-Next-GGUF Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf --local-dir models/Qwen3.8-Flash-Next-GGUF
sha256sum models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-*.gguf
# f4ad75b0b71b50c63359a3f3a36b4886e74a8ed464eb7d1f6c5680c742825f2e  models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf (10,945,568 bytes)
# f83d260b401e8ae5e64bd1ed5b9ec5017521e0804364bac844dbeae244fc8c64  models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf (162,613,871,424 bytes)
```

## 5. The engine

```
cargo build --release --manifest-path engine/Cargo.toml
cargo test --release --manifest-path engine/Cargo.toml
engine/target/release/keyhole-engine.exe
```

- The first build downloads the 126 crates that `engine/Cargo.lock` names from crates.io; later builds can run with
  `--offline`.
- The tests run the GPU's kernels, so they also check the GPU and its driver.
- Check: the build ends with ``Finished `release` profile [optimized]``; every `test result:` line says `ok` and
  `0 failed`; the program run without arguments prints its usage, whose first line begins
  `usage: engine verify | run | against | back | timing | mtp MODEL.gguf ...`.

## 6. The files the launchers read besides the model

### The warm-up files: nothing to make

Each start fills VRAM and RAM from the experts that 1,200 tokens of a Wikipedia article used (routing only, no text).
The repository carries them: `engine/fixtures/qwen-warm-wiki-1200.bin` (Flash-Next, 1,152,016 bytes) and
`engine/fixtures/qwen4-35b-warm-wiki-1200.bin` (384,016 bytes). The launchers and the app take
`results/cache/qwen-engine/warm-wiki-1200.bin` or `results/cache/qwen4-35b/warm-wiki-1200.bin` instead where it is
there (the same bytes; `results/cache/` is ignored by git). How the first one was recorded is not in the records
("Not recorded", below).

### The lighter weights for `qwen-lean`: `results/cache/qwen-lossy/iq4-finer`

`qwen-lean` is a word of `chat.sh` only; the app does not offer it, nor `qwen-fixed8` below. These are IQ4_NL copies
of two attention projections, made from the model file on the CPU in two steps (`results/qwen-lossy.md`). First `iq4`,
the copies of all fixed tensors; run it until it says `done` (on the project's PC, three runs):

```
.venv/Scripts/python -I lab/qwen4_lossy.py prep models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf 100
# stopped before ... after ... s: run again to go on          (run it again)
# done: every tensor of all4 out has its copy in ...\results\cache\qwen-lossy\iq4 (... s)
```

Then `iq4-finer`, the set the launcher uses (`attn_q` of every attention layer, `attn_qkv_gate` from layer 20 on), in
a few seconds:

```
.venv/Scripts/python -I lab/qwen4_finer.py plan iq4-finer iq4 0-47 attn_q.
# ...\results\cache\qwen-lossy\iq4-finer: 12 copies from iq4; it holds 12 now, 188,743,680 bytes a token less than the file's Q8_0
.venv/Scripts/python -I lab/qwen4_finer.py plan iq4-finer iq4 20-47 attn_qkv_gate
# ...\results\cache\qwen-lossy\iq4-finer: 21 copies from iq4; it holds 33 now, 629,145,600 bytes a token less than the file's Q8_0
```

`iq4-finer` is 707,788,800 bytes (33 files). Without it `qwen-lean` stops at once with `qwen-lean needs the 4-bit
copies in results/cache/qwen-lossy/iq4-finer (...)`; with it the engine's log says `KEYHOLE_IQ4: attn_qkv_gate or
attn_q in IQ4_NL in 33 of 48 layers, from results/cache/qwen-lossy/iq4-finer`.

### The 8-bit file's always-used tensors for `qwen-fixed8`: `results/cache/qwen-fixed8/`

The 100 tensors every token uses that the 4-bit file holds in 4 bits, as the 8-bit file holds them, in a file of their
own (`results/qwen-mixed.md`). Take just those bytes from the publisher's 8-bit file at the revision of step 4
(378,232,832 bytes in 51 HTTP range requests, at most 40 MB/s unless `RATE=` in MB/s says otherwise; it sends nothing
but the file's address and the ranges), or copy them out of the 8-bit file on disk:

```
.venv/Scripts/python -I lab/qfixed8.py --fetch models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf results/cache/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf
.venv/Scripts/python -I lab/qfixed8.py models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf results/cache/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf
# results/cache/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf: 100 tensors, 378,101,760 bytes of weights, 378,108,576 bytes in all; SHA-256 63337a727792a2d1bc2a5aa950f2aeb0be87a861461a548b92b1e5cfda42541b
```

Both ways give the same file; `--fetch` stops with an error if its file does not have that SHA-256. Without it
`qwen-fixed8` stops at once with `qwen-fixed8 needs the 8-bit file's always-used tensors in ...`; with it the log says
`KEYHOLE_FIXED8: 100 tensors from results/cache/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf`.

### Poppler, for PDFs: `tools/poppler/`

Claude Code's Read tool, and the app's chat, turn a PDF's pages into pictures with poppler's `pdftoppm`; `code.sh` puts
poppler on Claude Code's PATH where it is there. The file is `Release-26.09.0-0.zip`, 43,709,956 bytes, from release
v26.09.0-0 of `github.com/oschwartz10612/poppler-windows`:

```
mkdir -p tools/poppler && cd tools/poppler
curl -L -o Release-26.09.0-0.zip https://github.com/oschwartz10612/poppler-windows/releases/download/v26.09.0-0/Release-26.09.0-0.zip
sha256sum Release-26.09.0-0.zip
# 7a6f256a0ddf7536182246a5733331bf4677cbcc34f4663774947ad34556c8d0 *Release-26.09.0-0.zip
unzip -q Release-26.09.0-0.zip && cd ../..
tools/poppler/poppler-26.09.0/Library/bin/pdftoppm.exe -v
# pdftoppm version 26.09.0
```

Without it every mode still runs; asked to read a PDF, the model is told that the file cannot be opened.

### Everything else: nothing to make

The scripts also open `code-mcp.json` and `app/claude/tools-server.mjs` (both in git, through `node`; the web tools
need an internet connection) and `~/.claude/settings.json`, only to reuse its status line. They make
`results/cache/code.log` (the engine's log: counts and seconds, never what was said) and the rig lock. The app copies
each log into `results/cache/logs/` before a start empties it, and keeps the newest 40 of each name.

## 7. The first launch

Double-click `Keyhole.cmd`. It opens `app\native\target\release\Keyhole.exe` where that is built, else the same app in
an Edge window; [app.md](app.md), "Starting it", is the guide from there. On the Start page choose the file and its
mode, the effort, the context and the folder to work in, then **Start**; **Open in Claude Code** opens a terminal
with Claude Code in that folder on the engine the app runs. The first time, the app reckons this PC's defaults (the RAM
to lock, the longest context) from its RAM and its GPU's memory ([app.md](app.md), "Defaults from this PC"). `node
app/engine/modes.mjs WORD` prints the command a start of WORD runs.

From a terminal instead: `bash chat.sh WORD` (a chat), `bash serve.sh WORD` (OpenAI's chat-completions API on
`http://127.0.0.1:8080/v1` and Anthropic's Messages API on `/v1/messages`), `bash code.sh WORD` (Claude Code in the
folder it is called from). `bash chat.sh models` lists the words; [modes.md](modes.md) says what each promises. Without
Git, and in a release too: `keyhole-cli list`, `keyhole-cli pull NAME` and `keyhole-cli serve NAME` list, download and
serve the models with the app's settings ([other-tools.md](other-tools.md), "A program that starts the engine itself";
`pull --json` gives a download's progress as JSON lines, "The progress of a pull, as JSON lines" there). A
client that sizes its conversation by the model's window (an editor's gateway to an OpenAI-compatible server) reads it
from `GET /v1/models`: `context_length`, `context_window` and `max_model_len` all give the context's tokens.
[other-tools.md](other-tools.md) has the settings of some coding tools; the app's Engine screen gives them filled in.

### The launch scripts' switches

Variables of the scripts' and the engine's environment. Unset, each leaves the scripts as they are; the app sets the
first group from its settings, and a terminal can set any.

**Your settings.**

| Variable | Read by | What it does | Unset |
|---|---|---|---|
| `KEYHOLE_CTX` | `chat.sh`, the app | the context; 262,144 only for the Qwen4-35B-A3B words, 524,288 in the app only for their exact words of the files in 4 to 6 bits | `chat.sh` 32,768; the app's "auto" (below) |
| `KEYHOLE_MODELS` | `chat.sh`, the app | the folder that holds the model folders | `models/` beside the scripts |
| `KEYHOLE_RAM_GB` | `chat.sh`, the app | the RAM locked for experts, in GB | `chat.sh`: 24; 16 for the 4- to 6-bit Qwen4-35B-A3B words, 17 for `qwen4-35b-q5kxl` and `qwen4-35b-q6kxl`, 21 for `qwen4-35b-q4km` and `qwen4-35b-q4kxl` past a context of 131,072 (results/quants.md, "The XL files" and "A context of 262,144 with 16-bit keys"). The app: what it reckons for this PC ([app.md](app.md), "Defaults from this PC") |
| `KEYHOLE_RAM_ROOMS=1` | `chat.sh`, the app | for a file with packings under 4 bits (the GSQ-RCO builds, UD-Q3_K_XL, UD-Q2_K_XL, UD-IQ2_XXS): RAM keeps each expert at its own size, and holds up to a half more of them; the first read after a load is slower ([quants.md](quants.md), "The files with packings under 4 bits") | `chat.sh`: whole slots; the app and `keyhole-cli` set it where whole slots of the start's RAM would not hold the experts VRAM lacks |
| `KEYHOLE_HEAD=0` | `chat.sh`, the app | no drafting head: its VRAM goes to experts; exact modes write the same text slower | with it, where its file is |
| `KEYHOLE_VISION=0` | `chat.sh`, the app | served without the vision file: no pictures | with it, where its file is |
| `KEYHOLE_OWN_MODEL`, `KEYHOLE_OWN_PLE`, `KEYHOLE_OWN_MTP`, `KEYHOLE_OWN_VISION`, `KEYHOLE_OWN_NAME`, `KEYHOLE_OWN_FAMILY` | `chat.sh` (the word `own`) | a model file of one's own of either family (a fine-tune): its GGUF file (its first part, where it is split); its n-gram (engram, PLE) table's file, which a fine-tune's file often leaves out (`--ple`); its drafting head, `default`, `off` or a head's file (`--mtp`, `--no-mtp`); a vision file; the model's id the server gives (`--name`); its family, `Qwen4-35B-A3B` or `Qwen3.8-Flash-Next` (its warm-up, RAM and switches). The app's "Use own model" ([app.md](app.md)) starts the same | `own` stops without the model's file; no table given apart; the head `default`; no pictures; the file's name; the family `keyhole-engine inspect` reads from the file |
| `KEYHOLE_SPARE_GB` | the engine | the GPU memory the engine leaves free for other programs, in GB (below) | 0.5 in the engine; the scripts and the app set 0.6 |
| `KEYHOLE_LORA` | the engine | one LoRA adapter in llama.cpp's GGUF format, merged at the load; an adapter is made for one model's tensors, and `chat.sh` leaves out a Flash-Next one on a Qwen4-35B-A3B word ([modes.md](modes.md), "A LoRA adapter") | none |
| `KEYHOLE_THINK` | the engine | a cap on a reply's thinking, in tokens; `0`: none | half of the reply's room ([modes.md](modes.md), "Effort") |
| `KEYHOLE_PORT` | `code.sh`, the app | the engine's port | 8080 |
| `KEYHOLE_LAN_KEY` | the engine (`engine serve`) | a key of 16 characters or more: the engine then also answers the programs of the network's other devices that send it, over plain HTTP ([other-tools.md](other-tools.md), "From another device on the network"); the app's setting and `keyhole-cli serve --lan` make one | unset: this PC's programs only |
| `KEYHOLE_LAN_AT` | the engine (`engine serve`), with `KEYHOLE_LAN_KEY` | this PC's addresses, separated by commas, that the network's other devices are let in on; a connection to another of its addresses is closed unread. The app sets it to the addresses of the home or office network, and gives the engine the new ones as they change ([other-tools.md](other-tools.md), "Which of this PC's addresses") | unset: every address of the PC |
| `KEYHOLE_SHED` | `code.sh`, the app | the mark in tokens from which stale steps of a session's history leave the prompt (`engine serve --shed`); `0`: none | `0` |
| `KEYHOLE_SHED_WHOLE` | `code.sh`, the app | how many of a session's last steps a shed leaves whole at most | 2; 4 at a context of 131,072 or more |
| `KEYHOLE_PARK` | the engine (`engine serve`) | `N`: up to N conversations' contexts kept in RAM while another is served, each put back when its conversation returns, the same bits as a context never parked; with `KEYHOLE_KVRAM` (the exact Qwen4-35B-A3B words turn it on past a context of 131,072) its VRAM cache's slots and its RAM pools' blocks too; not with `--shed`, the never-waiting mode, or after a picture; some 50 KB of RAM a position (30 with `KEYHOLE_KV16`), and a park leaves 1.5 GB of RAM free ([results/park.md](../results/park.md)). The launchers and the app set `2` for the exact words where nothing is shed; `0`: none | none in the engine alone: a second conversation overwrites the first's positions |
| `KEYHOLE_PARK_GB` | the engine | the most RAM all parked contexts take together, in GB | 8 |
| `KEYHOLE_SAMPLING` | the engine (`engine serve`) | `model`: every request drawn at the model file's temperature, top_p and top_k, whatever it asks (the log says what a request asked for where it differs); `request`: as the request asks. A client that asks for nearly the most likely token at every step, as VS Code's Copilot does, makes a thinking model repeat itself without end ([other-tools.md](other-tools.md)) | `request` (the app and `chat.sh`: `model`) |
| `KEYHOLE_HEAD_ROOM` | the engine, the app's further switches | `1`: the drafting head's keys and values, made for the whole context, share their two buffers with the experts of a few layers, those with fewest in VRAM, in what the context has not reached; they leave as it fills them (some 180 more experts in VRAM at the start of a context, none at a full one); the same bits for the same experts. Not on a file whose experts differ in size by layer, with `KEYHOLE_LEND`, or with the moves packed straight into VRAM (`KEYHOLE_BAR`); the load says why | the head's buffers hold its keys and values alone |
| `KEYHOLE_HEAD_SEEN` | the engine, the launchers, the app's further switches | `N`: beside `KEYHOLE_HEAD_LIST`, the drafting head's list also takes each token the context comes to hold, up to N of them (4,096 holds a long session's), so that a reply's rarer tokens, mostly ones its context already holds, are drafted too, and a shorter list drafts what a longer one does; the same text, since the model checks every draft. The launchers set 4,096 beside a list of 32,768 for the exact words of Qwen4-35B-A3B's files in 4 to 6 bits (the table below): 1.5% more written on the code reply and 2.4% deep in a long session, one text written again; `0` there keeps the list of 65,536 alone. 286 MB of RAM for the head's output matrix as its file has it ([results/qwen4-35b.md](../results/qwen4-35b.md), "The drafting head's list with the tokens the context holds") | the list alone |
| `KEYHOLE_BALANCE_PRICES` | the engine | `CPU_EXPERT,CPU_PAIR,GPU_PAIR[,UP,LAID,BESIDE]` in ms: the prices by which a long read balances its experts between the CPU and the GPU, for the PC it runs on; with `KEYHOLE_TIMES=1` each piece prints what it priced beside what the CPU measured, to fit them by ([results/vram-scratch-balance.md](../results/vram-scratch-balance.md)) | the reference PC's |
| `KEYHOLE_VRAM_CPU` | the engine | `1`: in a long read the CPU may take VRAM's experts that RAM holds where the GPU sets the pace, on any CPU; `0`: never | only on a CPU with AVX-512 |
| `KEYHOLE_CLIENT` | `code.sh` | `chat`: Keyhole's chat; `none`: no client, the engine alone while the caller keeps the script's standard input open | Claude Code |
| `KEYHOLE_MCP` | `code.sh`, the app | the names of MCP servers, with commas between them (one name as before), of `~/.claude.json` or the app's own list, given to Claude Code ([app.md](app.md), "MCP servers") | none |
| `KEYHOLE_MCP_OWN` | `code.sh`, the app | the app's own list of MCP servers (`mcp-servers.json` beside its settings), where `KEYHOLE_MCP` names one of them; the app sets it | the app's data folder's |
| `KEYHOLE_NODE` | `code.sh` | the Node.js that runs the tools' servers (the app gives its own) | `node` on the PATH |
| `KEYHOLE_SERVED=1` | `code.sh` | Claude Code alone, on an engine that runs already on `KEYHOLE_PORT` (the app's): no rig, no server | the engine is started |
| `KEYHOLE_SIMD` | the engine | `avx2` or `scalar`: the CPU's kernels on that path on a processor that has more, to check it; the same bits, slower | the best the processor has |
| `KEYHOLE_TUNED=0` | the engine | the tune file left out: the card's family's built-in set, its maker's, or the kernels as built ([below](#tune-for-this-card)) | this card's tune of the model where the file has one |
| `KEYHOLE_TUNE_FILE` | the engine | the tune file `engine tune` writes and every load reads, and the folder of its other files | `tune.json` in the app's data folder |
| `KEYHOLE_POOL_PIN=1` | the engine | on a processor with two threads a core, a worker for each core but one, each pinned to its core's first thread and polling between calls: 6% more written on a Ryzen 9 5900X ([results/rx9070xt-host.md](../results/rx9070xt-host.md)); on the project's PC 2.6 to 3% more on a benchmark deep in a context and under 1% in a real session beside the app ([results/qwen4-35b.md](../results/qwen4-35b.md), "A real session on the half cache and the pinned pool"); the same bits; taken only where every core has two threads numbered side by side | the processor's threads but four and the caller's |
| `KEYHOLE_TRADES` | the engine | which experts trade places between RAM and VRAM while a reply is written, where RAM holds every expert VRAM lacks. `own`: each layer by itself, as up to release 0.1.23; `back`: a third to a half fewer moves, by a longer memory, a larger lead and with the drafts taken back counted: 1.6 and 2.9% more written with 4,554 experts in VRAM, 0.2 and 1.5% less with 5,511. VRAM then holds other experts, so a near tie may fall the other way ([results/qwen4-35b.md](../results/qwen4-35b.md), "Which experts trade places") | the two layers that share a buffer of VRAM trade with each other |
| `KEYHOLE_ROWS_CACHE` | the engine | the RAM, in MB, that holds the n-gram rows read lately, beside the experts' own; `0`: none; `check`: held rows are read all the same and compared ([results/qwen-read.md](../results/qwen-read.md), "A prompt's n-gram rows") | 64 |
| `KEYHOLE_DRY` | `chat.sh`, `refresh.sh` | anything: print what would run; take no rig, read no model | the command runs |
| `KEYHOLE_RIG_HELD=1` | `chat.sh`, `refresh.sh` | the caller holds the rig already (a job of `rig.sh`): no lock is taken | the lock is taken |

**The settings the launchers make for a file.** `chat.sh` and the app's launch table (`app/engine/modes.mjs`) set
these for the words named, each only where it is not set already; the records of each are in
[results/qwen4-35b.md](../results/qwen4-35b.md), "What holds today".

| Variable | Set to | For | The engine, unset |
|---|---|---|---|
| `KEYHOLE_BAR` | `0`: the experts' VRAM not mapped for the CPU | every Qwen4-35B-A3B word | mapped, where the card allows |
| `KEYHOLE_HEAD_LIST` | `65536`: the head drafts over the vocabulary's first 65,536 tokens and the special ones (`0`: all); `32768` with `KEYHOLE_HEAD_SEEN` | every Qwen4-35B-A3B word; `32768` for the exact words of the files in 4 to 6 bits | all of the vocabulary |
| `KEYHOLE_HEAD_SEEN` | `4096`: beside the list, the head drafts from up to 4,096 tokens the context comes to hold (`0`: the list of 65,536 alone, as before) | the exact words of Qwen4-35B-A3B's files in 4 to 6 bits | the list alone |
| `KEYHOLE_TABLE` | `1`: the embedding table in RAM | every Qwen4-35B-A3B word | read from the drive in exact mode |
| `KEYHOLE_WARM` | `64` (MiB of the GPU's cache warm-up); `share`: only while the CPU computes a fifth of the picks or more | `64`: the 8-bit words; `share`: the 4- to 6-bit words | 64 without the head, none with it |
| `KEYHOLE_HALVES` | `0`: a checking run in one piece | the 4- to 6-bit words | in two halves |
| `KEYHOLE_DEEP`, `KEYHOLE_SURE`, `KEYHOLE_SURE_DRAWN`, `KEYHOLE_FEW` | `0.9`, `0.5`, `0.5`, `1`, beside `--draft 8`: drafts past the third while the head's confidence stays at 0.9, the first three from 0.5, only the logits a pick needs sent into RAM | the 4- to 6-bit words with the head | floors 0.7 and 0.8 exact (0.3 never waiting), every logit |
| `KEYHOLE_REJECT` | `1`: where a reply's text is drawn, the head's drafts drawn and kept by rejection sampling (`0`: its most likely, kept where the draw takes it) | the exact Qwen4-35B-A3B words with the head | off |
| `KEYHOLE_KV16` | `1`: the keys and values in 16 bits | every Qwen4-35B-A3B word past a context of 131,072; `qwen-lean` | 32 bits |
| `KEYHOLE_KVRAM` | `1`: past a cache of 81,920 positions a layer, the old positions' keys and values in RAM, exact; their RAM (3.69 GB at 262,144 in 16 bits) is taken from `--ram-gb` ([results/kv-ram.md](../results/kv-ram.md), "Ported"); `0`: off | the exact Qwen4-35B-A3B words past 131,072; the engine itself past a context of 262,144, where every position's keys no longer fit VRAM ([results/kv-ram.md](../results/kv-ram.md), "Past 262,144 in the engine") | every position's in VRAM, up to 262,144 |
| `KEYHOLE_MMA` | `0`: a long prompt's products off the card's matrix units; `dense`: the experts by expert off them; `all`: the K-quant files' experts by expert on AMD's units too | every Flash-Next word | on with AMD's units, and with NVIDIA's where the load's own check of them passes (else the load says why they stay off) |
| `KEYHOLE_MMA_FLOATS` | `0`: every product of a long prompt that has a kernel on AMD's units runs there; `1`: those the shader computes faster in 32-bit floats on an RX 7900 GRE run off them, on any AMD card with the units | nothing: to compare | off the units on RDNA3's cards (RX 7600 to 7900), on them elsewhere |
| `KEYHOLE_IQ4`, `KEYHOLE_FIXED8` | the folder or file of step 6 | `qwen-lean`, `qwen-fixed8` | off |

The app's setting "Further switches" also takes `KEYHOLE_KV16`, `KEYHOLE_KVRAM`, `KEYHOLE_HEAD_ROOM`, `KEYHOLE_HEAD_SEEN`,
`KEYHOLE_KQ_SHAPE` (the VRAM experts' kernels of unsloth's files, the same bits: `0` as built, `1` with fewer threads a row,
two shapes as `32x4/gather+16x2` with each input read once for several rows, or a list by packing as a tune keeps it,
`in:iq4xs=32x1g32,in:q5k=32x1g32,out=16x2`; unless it is set the load chooses by card and packing,
[results/kernels-kq.md](../results/kernels-kq.md), "By card and packing", or by this card's tune, [above](#tune-for-this-card)), `KEYHOLE_WRITTEN`, `KEYHOLE_SHED_PIN`, `KEYHOLE_PARK`, `KEYHOLE_SAMPLING` and `KEYHOLE_SSD_LOG`
(`app/settings.mjs`). The app and `code.sh` start the engine with
`KEYHOLE_TURNS=1` and `KEYHOLE_TIMES=1`: the log then says where each reply's picks and milliseconds went, which the
app's panel shows. The engine reads many more variables, each of which turns a measured feature off to compare or
prints what a measurement needs; each is named in the code where its feature is and in the feature's record.

**Why 0.6 GB of the GPU's memory is left free**, where the engine alone leaves 0.5: the engine makes at its load the
memory a session takes later, so what it leaves stays free while it runs. Beside an engine that left 0.5 GB another
program could take 1.07 GB before the engine's memory was moved out and its writing stalled, and a browser's first
seconds with a video page took 1.2 GB ([results/qwen-vram.md](../results/qwen-vram.md), sections 1 and 2). Each GB
more is fewer experts in VRAM: 0.6 GB held 5,161 experts of Qwen4-35B-A3B's 4-bit-experts file where 1.2 held 4,821
(section 7). Close a program that needs much GPU memory before a start, or give it more room in the app's setting.

**On an NVIDIA card the engine counts what other programs hold itself.** Windows' driver there tells each program a budget that
leaves out about half of what the others hold. On an RTX 3090 beside 2.1 GB of other programs' the load filled the card by 1.1 GB
too much, Windows moved as much of it into RAM, and a conversation's six prompts were read at 189 tokens a second for 451 with
room left. The engine now takes the smaller of the driver's budget and the card's memory less 0.5 GB less what Windows' counters
say all other programs hold, and keeps 0.3 GB more free, which that driver takes once the work begins (`KEYHOLE_VRAM_HELD=0`: the driver's
budget alone; `=1`: so on every card). NVIDIA's cards also take the kernels measured fastest on an RTX 3090, with their subgroup
operations on (`KEYHOLE_SUBGROUPS=0`: off; `=1`: on any card that has them; [results/rtx3090.md](../results/rtx3090.md)).

**On Linux the engine keeps more room, because a full card can make amdgpu reset the GPU.** amdgpu makes room in VRAM
by evicting buffers. If it picks one of the engine's while the engine's GPU work waits for an event the CPU sets, the
eviction holds the engine's buffer lock until that work ends. The engine's next submission waits for the lock, the event
is never set, and after 10 s the kernel resets the GPU (`ring gfx_0.0.0 timeout ... Process keyhole-engine`). On an
RX 9070 XT this happened when another program took memory, when a load counted the desktop's memory that amdgpu had just
moved out as free, or when the engine's own command memory grew in a reply's first passes
([results/linux-gpu-reset.md](../results/linux-gpu-reset.md)). On Linux, therefore:

- the budget also counts the memory amdgpu has moved out of VRAM for other programs (`amd-evicted-vram` in their fdinfo;
  `KEYHOLE_VRAM_HELD=0`: the driver's budget alone);
- 0.4 GB more than the spare is kept for the engine's own growth (`KEYHOLE_GROWTH_GB`);
- checking runs of up to 8 positions have their commands made ahead (`KEYHOLE_MADE_RUNS`, 3 elsewhere), so the engine
  does not submit in the middle of a pass.

The 0.4 GB costs some 300 experts in VRAM, which was 1.5% of the code reply's writing on that card beside a light
desktop. If the GPU is reset anyway, an engine that has waited 30 s for its GPU work (`KEYHOLE_GPU_WAIT_S`, 0: forever)
ends with a line that says so, where it spun on a CPU core until it was killed.

**How an engine is stopped.** The app and the scripts make the file `KEYHOLE_STOP` names; the engine then leaves its
GPU nothing to wait on and ends, and only what still runs 3 s later is ended hard. Ctrl+C in a terminal asks the same
way, and a second Ctrl+C ends it at once. An engine ended in the middle of its GPU work often made Windows reset the
GPU ([results/qwen-vram.md](../results/qwen-vram.md), section 3).

### Tune for this card

Which shape of a kernel is fastest differs by card and driver; every shape gives the same bits. A load takes, in order:
this card's tune of the model, if the tune file has one for its driver; else the built-in set of the card's family by
its PCI device number (the RX 7900 GRE's, 0x744C, which the RX 7900 XT, XTX and the laptops' 7900M share; the RTX 3090's,
0x2204: both as the PCI ID list `pci.ids` names them; the Radeon 890M's, 0x150E, for the files like those its tunes ran:
a file with experts below 4 bits, and one whose gate and up are IQ4_XS in every layer); else the
set of its maker (AMD's, NVIDIA's); else the kernels as built. A set has five parts: a written token's kernels, a
read's, the VRAM experts', the shapes of AMD's placed kernels for a long piece's fixed products (by packing, row length
and class of rows: `q5k@2048:tall=128x32x2x2`; without an entry, the shapes measured on an RX 7900 GRE) and those of a
piece's experts by expert in kquant_many's kernels (`gate=16x1x512/w8/alt3,down=16x1x512/w8/alt3`, taken on AMD's cards
for the K-quant files). `KEYHOLE_STEP_SHAPES`, `KEYHOLE_READ_SHAPES`, `KEYHOLE_KQ_SHAPE`, `KEYHOLE_MMA_PLACED` (`0`: the
engine's own kernels; `rt,pt,tr,tp`: one shape for every product) and `KEYHOLE_KQ_MANY` (`0`: the kernels before them;
`GATE,DOWN`, or one shape for both), where set, give their part whatever the tune says; `KEYHOLE_TUNED=0` leaves the
file out.

```
keyhole-engine tune MODEL.gguf --head HEAD.gguf [--ctx N] [--ram-gb G] [--json]   # search, then a verdict in a session: about a minute here
keyhole-engine tune MODEL.gguf --check ...    # the verdict alone on the saved tune, after a driver update (nothing left of it to judge: it is forgotten)
keyhole-engine tune MODEL.gguf --forget       # this card's tune of the model out of the file: the defaults run
```

The search's time is bounded (`--search-s S`, 240 by default): past half of it each kernel is timed in one round, past
all of it the kernels not raced keep their defaults. A card with too little free memory for the search (a layer's
experts of each packing the file has, some 0.7 GB for UD-IQ4_XS) is told so before anything is made, and shapes a card
cannot run are left out. Ctrl+C, SIGTERM, or the file `KEYHOLE_STOP` names made, stops a tune at any point and changes
nothing: the tune passes the stop to the process that runs, which stops as an engine does. Its two processes end with it
however it ends. `--rounds N` are the search's timings of a kernel (3), `--session-rounds N` the verdict's rounds of its
session (3, the fewest that gives it the runs it needs).

`tune` runs in two processes of its own after each other, with the engine not serving: a search of the kernels that
make most of the GPU's time, in the shapes of every known card family (and more, for a card of no known family), then
a load of the model with the defaults and the proposals on a fixed session, each run timed on the GPU's clock: every
third piece of its prompts is read by the defaults, the proposals and the defaults again from the same position (in
cycles of three such pieces, each of the three reading first, second and third once, so that a first read's own cost
counts for none of them), and the reply's passes go to the three in turn. Writing and reading are judged apart: a part's
gain is the median of its runs against the defaults', its noise the half width of that gain's interval from the runs'
own spread (or the defaults' second run's distance from the first, where that is more), and a part is kept where the
gain less its noise is 2% or more, and settled as no gain where the gain and its noise come to less than 2%; the tokens
and every layer's numbers must be the same under both. Where nothing is kept and both parts are settled, the verdict
"the defaults are best here" is kept too. Where a part is neither, the session goes on a round at a time, every piece
then read by all three, judged again after each round, until both parts are decided, for at most four times its rounds
or three minutes of session; a part kept after the first judgment must clear 2% by one and a half times its noise.
Where a part is still undecided at the end, nothing is written: `could not tell: writing X% ± Y%, reading ...: the
interval spans 2%; nothing changed. Other programs at work make it wider: close them and tune again`. The placed
kernels run only in pieces of 512 positions or more, longer than the session's: where the proposals name their shapes,
the session also reads its two prompts again in pieces of 677 positions, every piece by all three, a third part ("long
pieces") with rounds of its own, and those shapes are kept where the long pieces gained clearly and no part clearly
lost (some 20 s more of session on this PC). The search proposes none that save less than 2.7% of the placed kernels'
time (too little for 2% of a long piece), and no shape of the experts by expert slower than the default by more than 1%
in pieces of 1,024 positions, whatever it gains in shorter ones. Where the GPU's
clock gave too few timings, nothing is written either. On this PC a run took about a minute and found the defaults
best ([results/tune.md](../results/tune.md)). It takes Qwen4-35B-A3B's files whose experts are in K-quants or IQ4_XS
(unsloth's); the others, Flash-Next's, the 8-bit file and the IQ4_NL-experts file, take the engine's own shapes.

The tune file is `tune.json` in the app's data folder (`%LOCALAPPDATA%\Keyhole` on Windows; on Linux
`$XDG_DATA_HOME/Keyhole` where that is a full path, else `~/.local/share/Keyhole`), or `KEYHOLE_TUNE_FILE`'s; the engine
reads it at every load. An entry is one card, one driver and one model's kernels (files of one packing share it), with
the shapes kept, each with a hash of its kernels' sources, and the defaults they were judged against: an engine whose
kernel changed leaves that entry out and keeps the others. After a driver update, or where the engine's defaults
changed, the defaults run until `--check` passes again. Before the first load with a new tune a marker file is written
beside it, and once that load and a first run with the tune's kernels (a piece long enough for every read shape, a
short run and a written pass) are done, it goes; it goes too where the load ends in an error of its own before that run,
or the engine is stopped as asked with its GPU idle. A load whose batch or context holds less runs what they hold, and
the tune stays new until a load runs all of it. A load that finds the marker there (the first load ended in a crash,
hung its GPU, was killed, or its first run failed, which the marker then says) leaves the tune out and says so. A tune
and a load may write the file at once: each takes the system's lock of a file beside it, which goes however the process
ends, and reads the file again first. A file that does not read is kept as `tune.json.bad` by the next `tune` or
`--forget`, which write it anew.

Where a tune could matter and there is none, or the one there is runs no more, every load says so in one line, and
`engine inspect` as a warning (one rule makes both): `tune: this card (NAME, driver X) has no tuned kernel shapes for
this model; keyhole-cli tune (a few minutes) may make it faster`, or after a driver update `tune: the driver changed
since this card was tuned (A to B): the defaults run; keyhole-cli tune --check (under a minute) checks it again`, and
likewise where the engine's defaults changed or every kernel of the tune did. A card with a built-in set is told
nothing of a tune it has not got, nor of one whose every kernel changed (its set runs, and `--check` says why), and a
file a tune does not cover says nothing. A switch over a tune is named in the load's line of
the tune. `GET /health` and `GET /v1/models` (under `keyhole`) say `"tune"`: `tuned`, `checked` (the defaults found
best), `built-in` (the card's family's set, or a file a tune does not cover), `unverified` or `none`.

### Contexts

[modes.md](modes.md), "Context", says what each context costs. The scripts' default is 32,768 tokens; the choices are
32,768, 49,152, 65,536, 98,304 and 131,072, 262,144 for Qwen4-35B-A3B's words, and 524,288 for its exact words of the
files in 4 to 6 bits (`app/settings.mjs`). The app's
"auto" is the longest context whose full keys and values in 32 bits fit in 45% of the card, and for Qwen4-35B-A3B
within what the driver's budget leaves beside its other parts (49,152 on an 8 GB card), never past 131,072
(`app/fit.mjs`). Claude Code's longest reply is a quarter of the context (`code.sh`).

### The first minute

1. If another job holds the rig, the app waits for it and says so, and goes on once it ends.
2. The panel reads "loading", then "ready", with the model, the mode and what memory holds.
3. Claude Code's first request is about 1,300 tokens (its system prompt and tools); while the engine reads a long
   prompt, Claude Code gets no text. Later requests keep what the context holds, so only their new tokens are read.

The engine's log, while a session runs or after it:

```
grep ^msg_ results/cache/code.log                  # a line a request: prompt tokens, kept, run in s, written in s = tok/s, finish_reason
python -I lab/logparts.py results/cache/code.log   # the session's speed by context length
```

## 8. What can go wrong

**The app waits for the rig, or a terminal stays at `waiting for the rig ...`.** Another start (the app, `chat.sh`,
`serve.sh`, `code.sh` or a job of `rig.sh`) holds the lock, or one that ended abnormally left it behind. The scripts and
`rig.sh` clear a lock nobody has touched for 12 minutes; a running start keeps its own fresh. The lock of a start from the
app or `keyhole-cli` names its process, and the next of their starts clears it once that process has been gone for 10 s
(this PC was switched off under it, or it was ended with everything it had started). See who holds it:

```
cat .git/rig.lock/who        # owner, since HH:MM:SS: serve (process N)
```

If nothing is running, remove it with `rm -rf .git/rig.lock`.

**The engine ends while it loads** (the app's log: `error: the engine has ended`; `code.sh`: `the server ended before
it answered`). Usually a file it opens is missing: a part of the model (step 4), the warm-up file (step 6), or a file
a word needs. The words whose file is missing say so: `qwen4-35b-q4 needs the file with the experts in 4 bits, ...`,
`qwen4-35b-unc needs ...` (make it, step 4), `qwen-q8 needs the model's 8-bit file, both parts, ...` (step 4),
`qwen-lean needs ...` and `qwen-fixed8 needs ...` (step 6).

**The app's Start page says "No models detected".** No file the engine can start is in the folder it looked in (named
on the page). Download one on the Models page, or choose there the folder that holds them.

**The context fills.** Claude Code shortens the conversation into a summary by itself and goes on; at 65,536 this took
about 9 minutes in one session (`results/client.md`, "Real sessions of Claude Code on the engine", S7). A prompt larger
than the whole context is refused in the API's words, `prompt is too long: 40052 tokens > 32767 maximum`. For long
work, choose a larger context at the next start.

**Replies are slower than the records, and the app's Memory line shows fewer experts in VRAM or a smaller GB
budget.** Another program draws on the GPU; the VRAM the driver gives also moves from one load to the next. The engine
sizes VRAM when it loads: close the programs that use the GPU and start again.

**The log says `VRAM had no room for ... bytes ... until ... s and ... tries later`.** A program that has just ended
gives its VRAM back over some seconds. A load that finds the card full tries again every quarter second for ten seconds
at most, and says how long it waited; past that it stops with the bytes and the place in the engine that asked for
them. Wait a few seconds after another engine or GPU program ends, and start again.

**The log says `RAM: ... GB locked of the ... asked for, after ... s of asking`.** Windows refuses to lock the experts' RAM
while that much is not free: right after another engine ended, or
because other programs hold RAM. The engine asks again for up to 10 s, then takes less, a GB at a time, down to 18 GB,
and runs with fewer experts in RAM. Where not even 18 GB could be locked the load line ends `(NOT locked)` and the app's
Memory line says Windows may page the experts out; that session wrote 26.3 tok/s where the records had 30.8
(`results/qwen-check.md`). Close what holds RAM and start again.

**Asked to read a PDF, the model says it cannot open the file.** Poppler is missing: step 6.

**Everything works, but much slower than the records.** The PCIe slot may run at Gen1: with the BIOS on Auto, uploads
to the GPU were 7 times slower. This builds a second program (`rigprobe`) and writes its numbers into the ignored
`results/cache/`:

```
cargo run --release --manifest-path rigprobe/Cargo.toml -- --only gpu --out results/cache/rig-mine.json
# gpu: upload via direct memcpy, ...: ... GiB/s (...), readback ... GiB/s
```

Near 3 GB/s means Gen1, near 20 GB/s Gen4 (the project's PC at Gen4: 19.1 GB/s, printed as 17.8 GiB/s). Set the slot
to Gen4 in the BIOS.

## Linux

The engine builds and runs on Linux (`cargo build --release --offline --manifest-path
engine/Cargo.toml`), and so does the app in its own window, from a release or a clone
([linux-app.md](linux-app.md)). Of the benchmarks, `kbench` runs there the five that find a card's fastest kernel shapes
(`card`, `mma wide`, `kqwide`, `reads`, `writes`); its others and `vramtake` are Windows' only.
Pictures are decoded there by the `image` crate instead of Windows' WIC: PNG, JPEG, GIF, WebP and BMP,
not TIFF. PNG, GIF, BMP and lossless WebP give the same pixels as on Windows; a JPEG's (and a lossy
WebP's) decoder rounds its own way, so a photo may come out a few values apart from Windows' and the
model's answer about it may differ slightly between the two. The user needs the GPU's render
node, usually by the `render` group (`/dev/dri/renderD*`); a CPU adapter is never taken instead.
The expert RAM is locked only where RLIMIT_MEMLOCK allows it (8 MiB unless raised, by `ulimit -l`
or `LimitMEMLOCK` in a systemd unit); otherwise the load says "(NOT locked)" and goes on. An
integrated GPU's memory is the machine's RAM, so `--ram-gb` and the driver's VRAM budget are one
pool there, and the load says so where the two are more than the RAM free. Linux's kernel names only the part of
it the BIOS set aside (often 1 GB), so the app asks the engine, which has the GPU's real budget from the driver
(`keyhole-engine gpu`: the GPU's name, memory and budget in bytes, whether it is integrated, and the path the CPU's
kernels take, `avx512`, `avx2` or `scalar`; where no GPU can be had, `{"error": ..., "simd": ...}` and status 1), and
takes what the engine will use of it out of the RAM there is to lock. On Windows it asks the same, for every GPU: a
laptop's registry can give no memory for its NVIDIA card beside an integrated GPU, and the engine's answer is the card
it runs on; the registry's largest adapter stands in only where the engine cannot be asked. Where that budget holds every expert, a start locks only what the load needs
beside them: two layers' experts and 1 GB, and past 131,072 the old positions' keys and values. For a Radeon 890M in a
PC with 96 GB (50.47 GB of them the GPU's budget) Automatic then means 2 GB for experts in RAM at 131,072 tokens and
11 GB at 524,288, where 0.1.19 meant 8 GB, and 0.1.18 19 GB and 32,768; the 2 GB were not yet run on such a PC, and
a figure too small is refused at the load in words ("RAM for N experts is too little"), not a crash.

Checked on one machine only: an AMD Ryzen AI 7 PRO 360 with a Radeon 890M (RADV), 60 GiB of RAM
and ext4, Qwen3.8-Flash-Next at `--ram-gb 12 --vram-gb 12`. It served a night at a context of
16,384 (259 short requests, none failed; 64 of 64 facts found in prompts of 4,000 to 13,000
tokens) and found 3 of 3 facts in one near-full prompt at each context of 32,768, 65,536, 131,072
and 262,144, the last 234,905 tokens read in 3,924.8 s with no experts left in VRAM. The RAM was
not locked in any of it. No discrete card, no NVIDIA or Intel GPU, no other architecture or
filesystem was checked. A second program holding a 24.05 GB model in the same 32.65 GB GPU pool beside it did not fit: the guard stopped the engine gracefully, with no kernel OOM. rigprobe runs on Linux too.

Pictures were checked on a second machine, an RX 9070 XT (RADV) with 31 GiB of RAM, on 2026-12-12:
`serve.sh qwen4-35b-iq4xs --port 8099 --ctx 8192` (vision part `mmproj-F16.gguf`), the engine's chat
format through the Messages API with one picture a request, `temperature` 0, `max_tokens` 80. A PNG
(`assets/screenshots/start.png`, 988 tokens) was read as Keyhole's Engine tab, a JPEG of 320 x 240 (80
tokens) as a remote control on a wooden table, a GIF of 377 x 177 (72 tokens) as a diagram of thread caches
and a central heap: all right. The vision part was read in 0.74 s and the first picture encoded in 1.02 s,
each after in 0.12 s; VRAM in use reached 15.40 GB of a budget of 15.62. No WebP or BMP was sent to the
model (the unit tests decode both), and no picture was compared with Windows' pixels or answer. The same PC ran
the gates the check files could be made for, and the app with pictures ([results/linux.md](../results/linux.md)): every
pick the lab's, but a step and a prompt's batch of 9 or more give two hashes there, where the reference PC gives one.

## Not recorded

What a new reader cannot do from the repository today, or what the records do not say:

1. **How the warm-up files were made.** Each holds the routing of 1,200 tokens, recorded by the engine's `--learn` on
   the first article of the WikiText-2 test set (`lab/qkeep_texts.py`, `lab/qhot.py`). The command and its prompt
   file are not in the records, and `engine run ... --learn` itself needs a warm-up file to start, so the repository
   carries the files.
2. **How the tools of step 1 are installed**, and the versions of Git for Windows, Rust, Node.js and PowerShell 7.
   Whether a smaller install than Visual Studio's C++ build tools is enough to link is not recorded.
3. **What Claude Code asks the first time it runs on a new PC**, started as `code.sh` starts it (`--bare`,
   `ANTHROPIC_API_KEY=local`, `ANTHROPIC_BASE_URL` pointing at the engine): signing in, accepting the key, trusting
   the folder.
4. **How long the downloads and a first build take**, and what the build and the Python environment take on disk.
5. **Pinned versions of the Python packages.** The lab environment installs the latest.
6. **Other GPUs, drivers, drives and RAM sizes** than the two PCs of step 1.
7. **This page was not followed on a fresh PC.** Every step that needs a download, a build, the model or the GPU was
   taken from the scripts and the records, not run again.
