# Keyhole's app on Linux

The app's own window (`Keyhole`, built from `app/native`) runs on Linux as `Keyhole.exe` does on Windows: the same
page, the same host (`app/main.mjs`), the same engine. Its window is WebKitGTK instead of WebView2. Nothing in the
engine or the page differs.

## What the PC needs

- **WebKitGTK 4.1 and GTK 3** (the window):
  - Debian, Ubuntu: `sudo apt install libwebkit2gtk-4.1-0 libgtk-3-0`
  - Fedora: `sudo dnf install webkit2gtk4.1 gtk3`
  - Arch: `sudo pacman -S webkit2gtk-4.1 gtk3`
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

```
sudo apt install libwebkit2gtk-4.1-dev libgtk-3-dev librsvg2-dev build-essential   # the build's headers
cargo build --release --manifest-path engine/Cargo.toml
cargo build --release --manifest-path app/native/Cargo.toml
app/native/target/release/Keyhole       # needs Node.js 18.17 or newer on the PATH
```

`node app/release/pack-linux.mjs` makes the release from those builds (see its first lines).

## What differs from Windows

- The title bar and the window's frame are the desktop's own (GNOME, KDE…), not Windows'.
- Ctrl and +, -, 0, and Ctrl with the wheel zoom the page in Edge's steps, as WebView2 does.
- This PC's GPU line reads the amdgpu driver's figures in `/sys` and `/proc` (VRAM used and the GPU's load);
  other drivers show no GPU figures.
- Some of the page's words still name Windows (the checks' "Git for Windows" line, "Windows' counts").
- The window draws without the GPU (WebKit's compositing off), so the GPU stays the engine's.

## Known limits

- **Checked on two PCs only**, both AMD on Mesa's RADV: an integrated Radeon 890M (the engine) and an RX 9070 XT on
  KDE Plasma (the engine, pictures and the app: [results/linux.md](../results/linux.md)). No NVIDIA or Intel GPU, no
  other desktop than KDE for the window, no other distribution than CachyOS for the app.
- **Bits.** Every pick of the gates is the lab's, but on the RX 9070 XT a step and a prompt's batch of 9 or more round
  differently (two hashes where the reference PC prints one). Whether Windows on that card does the same is not known.
- **Pictures** are decoded by the `image` crate: PNG, JPEG, GIF, WebP and BMP; TIFF is refused. The chat window sends
  every picture as a PNG, so it sees what Windows' would; a JPEG sent straight to the API may come out a few pixel values
  apart from Windows' WIC, and the model's words about it with them.
- **No one-click update**; `kbench` and `vramtake` do not build for Linux.
- **The GPU's figures** need the amdgpu driver; other drivers show none.
- **Locked RAM** needs RLIMIT_MEMLOCK raised (above); without it the load says "(NOT locked)".
- **Untested:** Open in Claude Code's terminal, the folder chooser, Show in folder and Open in browser.
- **The app's tests:** `host` needs `npm`; `pane` checks Windows' paths and fails on Linux; `page` and `app-page` need
  Edge or Chrome.
- Some of the page's words still name Windows (above).
