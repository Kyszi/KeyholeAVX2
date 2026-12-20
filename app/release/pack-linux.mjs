// The Linux release: one folder in a .tar.gz, as the Windows zip is (pack.mjs): unpacked anywhere the user can write,
// ./Keyhole starts it, with its own Node.js. The window is WebKitGTK 4.1, which the system gives (docs/linux-app.md).
// The folder is the app's own, as on Windows: the models, the results and the settings' cache are written in it, which
// is why this is a folder to unpack and not a package installed under /usr. install-desktop.sh, in it, adds Keyhole
// to the desktop's menu.
//
//   node app/release/pack-linux.mjs   writes results/cache/release/Keyhole-VERSION-linux-x64.tar.gz, says its size and SHA-256
//
// It packs what is built; it builds nothing. Before it, the engine and the window, with the home folder written as ~:
//   RUSTFLAGS="--remap-path-prefix=$HOME=~" cargo build --release --manifest-path engine/Cargo.toml --target-dir results/cache/release/target
//   RUSTFLAGS="--remap-path-prefix=$HOME=~" cargo build --release --manifest-path app/native/Cargo.toml --target-dir results/cache/release/target
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { KEYHOLE } from "../common.mjs";
import { LIST } from "../host/update-install.mjs";
import { VERSION } from "../version.mjs";

const NODE = { version: "26.13.1", sha256: "5c063e46bab0fbc1c17cc445d7ff129cbdcd0471be6ed83b6ab864f8143bc864" }; // nodejs.org/dist/v26.13.1/SHASUMS256.txt, linux-x64.tar.xz
const at = (...parts) => path.join(KEYHOLE, ...parts);
for (const manifest of ["engine/Cargo.toml", "app/native/Cargo.toml"]) {
    const said = /^version = "([^"]+)"/m.exec(fs.readFileSync(at(...manifest.split("/")), "utf8"))?.[1];
    if (said !== VERSION) { console.error(`${manifest} says version ${said}, app/version.mjs ${VERSION}: make them the same`); process.exit(1); }
}
const cache = at("results", "cache", "release"), name = `Keyhole-${VERSION}`, out = path.join(cache, `${name}-linux`), tgz = path.join(cache, `${name}-linux-x64.tar.gz`);
const sha = file => crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");
const need = (file, how) => { if (!fs.existsSync(file)) { console.error(`${path.relative(KEYHOLE, file)} is not there: ${how}`); process.exit(1); } };
const run = (cmd, args) => { const r = spawnSync(cmd, args, { encoding: "utf8" }); if (r.status !== 0) { console.error(`${cmd} failed: ${r.stderr || r.error}`); process.exit(1); } return r.stdout; };

const built = "results/cache/release/target/release";
const build = manifest => `RUSTFLAGS="--remap-path-prefix=$HOME=~" cargo build --release --manifest-path ${manifest} --target-dir results/cache/release/target`;
need(at(...built.split("/"), "keyhole-engine"), build("engine/Cargo.toml"));
need(at(...built.split("/"), "Keyhole"), build("app/native/Cargo.toml"));

// Node.js: the official tarball, checked; bin/node and its LICENSE go into runtime/.
fs.mkdirSync(cache, { recursive: true });
const nodeTar = path.join(cache, `node-v${NODE.version}-linux-x64.tar.xz`);
if (!fs.existsSync(nodeTar)) {
    const res = await fetch(`https://nodejs.org/dist/v${NODE.version}/node-v${NODE.version}-linux-x64.tar.xz`);
    if (!res.ok) { console.error(`nodejs.org answered ${res.status}`); process.exit(1); }
    fs.writeFileSync(nodeTar, Buffer.from(await res.arrayBuffer()));
}
if (sha(nodeTar) !== NODE.sha256) { console.error(`${nodeTar} is not Node.js ${NODE.version}'s tarball (its SHA-256 differs): delete it and run this again`); process.exit(1); }

fs.rmSync(out, { recursive: true, force: true });
fs.rmSync(tgz, { force: true });
const copy = (from, to = from) => fs.cpSync(at(...from.split("/")), path.join(out, ...to.split("/")), { recursive: true });
const listed = run("git", ["-C", KEYHOLE, "ls-files", "-z", "--", "app"]);
for (const f of listed.split("\0").filter(f => f && !/^app\/(tests|native|release)\//.test(f))) copy(f);
copy(`${built}/keyhole-engine`, "bin/keyhole-engine");
copy(`${built}/Keyhole`, "Keyhole");
copy("app/native/icons/keyhole.png", "keyhole.png");
for (const f of ["qwen-warm-wiki-1200.bin", "qwen4-35b-warm-wiki-1200.bin", "qwen-code-prompt.bin", "qwen4-35b-wiki-1200.bin", "qwen-long-16k.bin"]) copy(`engine/fixtures/${f}`); // as pack.mjs: the warm-ups; the code prompt, a tool's result and the long read for "Measure this PC"
for (const f of ["keyhole-cli", "code.sh", "code-mcp.json", "README.md", "LICENSE", "NOTICE", "CREDITS.md", "SECURITY.md", "CHANGELOG.md"]) copy(f);
for (const f of ["app.md", "setup.md", "modes.md", "limits.md", "other-tools.md", "linux-app.md"]) copy(`docs/${f}`);
fs.mkdirSync(path.join(out, "runtime"), { recursive: true });
run("tar", ["-x", "-J", "-f", nodeTar, "-C", path.join(out, "runtime"), "--strip-components", "1", `node-v${NODE.version}-linux-x64/bin/node`, `node-v${NODE.version}-linux-x64/LICENSE`]);
fs.mkdirSync(path.join(out, "models"));
fs.writeFileSync(path.join(out, "models", "README.txt"), "The models' files go here. Keyhole's Models screen downloads them; or name another folder there.\n");
// The desktop's menu entry, written for the folder it is in when run.
fs.writeFileSync(path.join(out, "install-desktop.sh"), `#!/bin/sh
# Adds Keyhole to the desktop's menu (~/.local/share/applications), for this folder. Run it again if the folder moves.
set -e
here=$(cd "$(dirname "$0")" && pwd)
apps="\${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$apps"
cat > "$apps/keyhole.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Keyhole
Comment=Chat with a model the engine runs on this PC
Exec="$here/Keyhole"
Path=$here
Icon=$here/keyhole.png
Terminal=false
Categories=Development;
StartupWMClass=Keyhole.App
EOF
command -v update-desktop-database > /dev/null && update-desktop-database "$apps" 2> /dev/null || true
echo "Keyhole is in the menu: $apps/keyhole.desktop"
`, { mode: 0o755 });
for (const f of ["Keyhole", "keyhole-cli", "bin/keyhole-engine", "runtime/bin/node", "code.sh"]) fs.chmodSync(path.join(out, ...f.split("/")), 0o755);

const walk = d => fs.readdirSync(d, { withFileTypes: true }).flatMap(e => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));
const own = walk(out).map(f => path.relative(out, f).split(path.sep).join("/"));
fs.writeFileSync(path.join(out, LIST), [...new Set([...own, LIST])].sort().join("\n") + "\n");
// Nothing of the builder's own folder goes out (Node.js's own binary aside, which nodejs.org built).
const files = walk(out), home = os.homedir();
const holding = home.length > 1 ? files.filter(f => !f.endsWith(path.join("runtime", "bin", "node")) && fs.readFileSync(f).includes(Buffer.from(home + "/"))) : [];
if (holding.length) {
    console.error(`these hold the home folder's path (${home}); build the programs as said at the top:\n  ${holding.map(f => path.relative(out, f)).join("\n  ")}`);
    process.exit(1);
}
run("tar", ["-c", "-z", "-f", tgz, "-C", cache, "--transform", `s,^${path.basename(out)},${name},`, path.basename(out)]);
console.log(`${tgz}\n  ${files.length} files, ${(fs.statSync(tgz).size / 1e6).toFixed(1)} MB; SHA-256 ${sha(tgz)}`);
