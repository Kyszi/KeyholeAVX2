# Keyhole's app on Linux

**A preview.** It is in the repository and no release has it yet. Every change is built for Linux by
[the Build workflow](https://github.com/iTroy0/Keyhole/actions/workflows/build.yml), and the newest run's
`Keyhole-linux-x64` is the folder a release will be, for anyone signed in to GitHub. What was run and what was not is
under [Known limits](#known-limits); a report of a run on another PC is welcome as an issue.

The app's own window (`Keyhole`, built from `app/native`) runs on Linux as `Keyhole.exe` does on Windows: the same
page, the same host (`app/main.mjs`), the same engine. Its window is WebKitGTK instead of WebView2. Nothing in the
engine or the page differs.

## What the PC needs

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

## The release

Unpack `Keyhole-VERSION-linux-x64.tar.gz` into a folder you can write (your home folder: the models and the app's
results go into it, as on Windows), then:

```
cd Keyhole-VERSION
./Keyhole                 # the window
./install-desktop.sh      # optional: Keyhole in the desktop's menu
```

It carries its own Node.js (`runtime/bin/node`) and the engine (`bin/keyhole-engine`). The one-click update is
Windows-only: on Linux, unpack the newer release beside the old one and move `models/` over.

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

`serve` stays in the foreground; Ctrl+C or SIGTERM asks it to stop the engine and release the rig. The engine API is at `http://127.0.0.1:8099` (default port 8080), not a browser UI:

```sh
curl -i http://127.0.0.1:8099/health
curl -s http://127.0.0.1:8099/v1/models
```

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
- **APU defaults.** The recorded Radeon 890M engine run used explicit `--ram-gb 12 --vram-gb 12`; the app's automatic
  context/RAM estimates and GPU budget on a unified-memory APU have not been validated. Set those values manually and
  check the engine's load report.
- **Bits.** Every pick of the gates is the lab's, but on the RX 9070 XT a step and a prompt's batch of 9 or more round
  differently (two hashes where the reference PC prints one). Whether Windows on that card does the same is not known.
- **Pictures** are decoded by the `image` crate: PNG, JPEG, GIF, WebP and BMP; TIFF is refused. The chat window sends
  every picture as a PNG, so it sees what Windows' would; a JPEG sent straight to the API may come out a few pixel values
  apart from Windows' WIC, and the model's words about it with them.
- **No one-click update**; `kbench` and `vramtake` do not build for Linux.
- **The GPU's figures** need the amdgpu driver; other drivers show none.
- **Locked RAM** needs RLIMIT_MEMLOCK raised (above); without it the load says "(NOT locked)".
- **Untested:** Open in Claude Code's terminal, the folder chooser, Show in folder and Open in browser.
- **The app's tests:** `host` needs `npm`; `page`, `app-page` and `pane` need Chrome, Chromium or Edge.
- Some of the page's words still name Windows (above).
