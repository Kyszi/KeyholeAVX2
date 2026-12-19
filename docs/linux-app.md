# Keyhole's app on Linux

**A preview.** Download `Keyhole-X.Y.Z-linux-x64.tar.gz` from the
[latest release](https://github.com/iTroy0/Keyhole/releases/latest), beside the Windows zip. What was run and what
was not is under [Known limits](#known-limits); please say how it runs on your PC in
[issue #17](https://github.com/iTroy0/Keyhole/issues/17). Every change is built for Linux by
[the Build workflow](https://github.com/iTroy0/Keyhole/actions/workflows/build.yml), whose newest run keeps the same file
for 14 days, for anyone signed in to GitHub.

The app's own window (`Keyhole`, built from `app/native`) runs on Linux as `Keyhole.exe` does on Windows: the same
page, the same host (`app/main.mjs`), the same engine. Its window is WebKitGTK instead of WebView2. Nothing in the
engine or the page differs.

## What the PC needs

- **glibc 2.39 or newer** for the window, which Ubuntu 24.04, Fedora 40, Debian 13 and newer ones have. The engine and
  `keyhole-cli` alone need 2.35 (Ubuntu 22.04, Debian 12).
- **WebKitGTK 4.1 and GTK 3** (the window):
  - Debian, Ubuntu: `sudo apt install libwebkit2gtk-4.1-0 libgtk-3-0`
  - Fedora: `sudo dnf install webkit2gtk4.1 gtk3`
  - Arch: `sudo pacman -S webkit2gtk-4.1 gtk3`
- **Vulkan**, which the engine computes with: its loader and the card's driver (`libvulkan1` and `mesa-vulkan-drivers` on
  Debian and Ubuntu; a desktop has them).
- **The GPU's render node** for the engine: your user in the `render` group (`ls -l /dev/dri/renderD*`;
  `sudo usermod -aG render $USER`, then log out and in). AMD on Mesa's RADV is what the engine was checked on.
- **Locked RAM for the experts**: raise RLIMIT_MEMLOCK above the RAM you give the engine, or the load says
  "(NOT locked)" and goes on slower. For a desktop session, in `/etc/security/limits.d/keyhole.conf`:
  `YOURUSER - memlock unlimited`, then log in again (`ulimit -l` says `unlimited`). Under systemd, `LimitMEMLOCK=infinity`.
- **A folder chooser** for Change folder… and the like: `zenity` (GNOME and most others) or `kdialog` (KDE).
- **A terminal** for Open in Claude Code: `$TERMINAL`, or the first of konsole, gnome-terminal, kitty, alacritty,
  foot, wezterm, xfce4-terminal, xterm that is there.
- Optional: Chrome or Chromium for Open in browser; `xdg-open` (xdg-utils) for Show in folder.

The app's look at this PC (the Models screen's **This PC**) checks the GPU through Vulkan, the render node's rights,
RLIMIT_MEMLOCK against the RAM the next start locks, and the Vulkan loader, each with what to do where it is not fine.

## The release

Unpack `Keyhole-VERSION-linux-x64.tar.gz` into a folder you can write (your home folder: the models and the app's
results go into it, as on Windows), then:

```
cd Keyhole-VERSION
./Keyhole                 # the window
./install-desktop.sh      # optional: Keyhole in the desktop's menu
```

It carries its own Node.js (`runtime/bin/node`) and the engine (`bin/keyhole-engine`). It updates itself as on Windows
([app.md](app.md#updates)): the Start page says when a later release is out, a preview too, **Update** downloads and
checks it, and **Restart to update** puts it in place in the same folder. `models/` is left as it is, and may be a link to
another drive.

A program that fetches the release (an installer, a package) has it at
`https://github.com/iTroy0/Keyhole/releases/download/vX.Y.Z/Keyhole-X.Y.Z-linux-x64.tar.gz`, with no login; it holds one
folder, `Keyhole-X.Y.Z`.

## From a clone

The build needs Rust 1.94 or newer, Node.js 18.17 or newer, and the window's development packages. A distribution's own
Rust may be older (Ubuntu 26.04 has 1.93, with which the engine builds and the window does not): take it from
[rustup](https://rustup.rs), then `rustup default stable`.

```sh
# Debian, Ubuntu (built on Ubuntu 26.04)
sudo apt install build-essential pkg-config nodejs libwebkit2gtk-4.1-dev libgtk-3-dev librsvg2-dev
# Fedora
sudo dnf install gcc gcc-c++ make pkgconf-pkg-config nodejs webkit2gtk4.1-devel gtk3-devel librsvg2-devel
# Arch
sudo pacman -S base-devel pkgconf nodejs webkit2gtk-4.1 gtk3 librsvg

cargo build --release --manifest-path engine/Cargo.toml
cargo build --release --manifest-path app/native/Cargo.toml
app/native/target/release/Keyhole
```

`node app/release/pack-linux.mjs` makes the release from those builds (see its first lines).

## CLI and HTTP API

From a clone, `./keyhole-cli` uses system Node.js. A Linux release includes the same executable wrapper and prefers its bundled Node.js. Settings and chat data go under `$XDG_DATA_HOME/Keyhole` (default: `~/.local/share/Keyhole`):

```sh
./keyhole-cli list --json | python -m json.tool
./keyhole-cli pull Qwen4-35B-A3B-UD-IQ4_XS
./keyhole-cli serve qwen4-35b-iq4xs --port 8099
```

`pull --json` writes the download's progress as one JSON object a line on standard output, for a program that shows it ([other-tools.md](other-tools.md#the-progress-of-a-pull-as-json-lines)).

`serve` stays in the foreground; Ctrl+C or SIGTERM asks it to stop the engine and release the rig. The engine API is at `http://127.0.0.1:8099` (default port 8080), not a browser UI:

```sh
curl -i http://127.0.0.1:8099/health
curl -s http://127.0.0.1:8099/v1/models
```

With `--lan` the programs of the network's other devices reach it too, with a key that the command says as it starts ([other-tools.md](other-tools.md), "From another device on the network"); where the PC has a firewall, open the port in it.

`GET /health` returns `503 {"status":"loading"}` until the model loads, then `200 {"status":"ok","busy":false}`; `busy` becomes true while a request is being handled. The health route runs on its own connection/request threads, so it should remain responsive during streaming generation. Stop the foreground server with Ctrl+C when done.

The app also has **Measure this PC** on its Engine screen: it benchmarks a downloaded Qwen4-35B-A3B file. The standalone equivalent is `node app/bench.mjs [WORD] [--models DIR]`; it writes a Markdown report to stdout. This uses real model inference and takes about a minute on the reference PC.

## What differs from Windows

- The title bar and the window's frame are the desktop's own (GNOME, KDE…), not Windows'.
- Ctrl and +, -, 0, and Ctrl with the wheel zoom the page in Edge's steps, as WebView2 does.
- This PC's GPU line reads the amdgpu driver's figures in `/sys` and `/proc` (VRAM used and the GPU's load);
  other drivers show no GPU figures.
- Some of the page's words still name Windows (the checks' "Git for Windows" line, "Windows' counts").
- The window draws without the GPU (WebKit's compositing off), so the GPU stays the engine's.

## Known limits

- **Hardware tested.** The Radeon 890M ran the engine; the RX 9070 XT ran the engine, pictures and native window. No
  NVIDIA or Intel GPU, no other desktop than KDE for the window, and no other distribution than CachyOS for the app.
- **Integrated GPUs.** The app's automatic context and RAM there count with what the engine says of the GPU
  ([setup.md](setup.md#linux)). That was tried with a Radeon 890M's numbers, not yet on such a PC: check the engine's load
  report, and set the two by hand if it says that the PC is short of RAM.
- **Bits.** Every pick of the gates is the lab's, but on the RX 9070 XT a step and a prompt's batch of 9 or more round
  differently (two hashes where the reference PC prints one). Whether Windows on that card does the same is not known.
- **Pictures** are decoded by the `image` crate: PNG, JPEG, GIF, WebP and BMP; TIFF is refused. The chat window sends
  every picture as a PNG, so it sees what Windows' would; a JPEG sent straight to the API may come out a few pixel values
  apart from Windows' WIC, and the model's words about it with them.
- `kbench` runs five of its benchmarks on Linux, those that find a card's fastest kernel shapes: `card`, `mma wide`,
  `kqwide`, `reads` and `writes`; the others, and `vramtake`, are Windows' only. Those five were built for Linux but not
  yet run there on a GPU.
- **The GPU's figures** need the amdgpu driver; other drivers show none.
- **Locked RAM** needs RLIMIT_MEMLOCK raised (above); without it the load says "(NOT locked)".
- **Untested:** Open in Claude Code's terminal, the folder chooser, Show in folder and Open in browser.
- **The app's tests:** `host` needs `npm`; `page`, `app-page`, `pane` and `look` need Chrome, Chromium or Edge. Every
  change runs them on GitHub's Ubuntu machines, with the others that need no GPU.
- Some of the page's words still name Windows (above).
