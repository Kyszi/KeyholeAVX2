// The release: one zip that holds all Keyhole needs on Windows but the models, which the app downloads. Unpacked
// anywhere, Keyhole.exe starts it: no install, no Node.js, no Git (Git for Windows only for the model's commands and
// for Claude Code). Keyhole.exe's window is WebView2, which Windows 11 has.
//
//   node app/release/pack.mjs      writes results/cache/release/Keyhole-VERSION-windows-x64.zip, says its size and SHA-256
//
// It packs what is built; it builds nothing (builds go through rig.sh). Before it, the engine and Keyhole.exe (the
// app's window, app/native), in a folder of their own and with the builder's home folder written as ~ in the source
// paths a build keeps (the crates' panic messages name the files they were built from):
//   RUSTFLAGS="--remap-path-prefix=$USERPROFILE=~" cargo build --release --offline --manifest-path engine/Cargo.toml --target-dir results/cache/release/target
//   RUSTFLAGS="--remap-path-prefix=$USERPROFILE=~" cargo build --release --offline --manifest-path app/native/Cargo.toml --target-dir results/cache/release/target
// The app's files are those git tracks. Every file packed is looked through for the home folder's path, and nothing
// is zipped if one holds it. Node.js comes from nodejs.org's own zip of the version pinned below, checked by its
// SHA-256, kept in results/cache/release after the first time.
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { KEYHOLE } from "../common.mjs";
import { LIST } from "../host/update-install.mjs";
import { VERSION } from "../version.mjs";

const NODE = { version: "26.13.1", sha256: "e2edda75bfb089654705cf65a13b58933bfd5f57148e8ebda916f58a2474f1f7" }; // nodejs.org/dist/v26.13.1/SHASUMS256.txt
const TAR = path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe"); // Windows' own bsdtar, which reads and writes zips
const at = (...parts) => path.join(KEYHOLE, ...parts);
const version = VERSION;
// The app's version is the programs' too: a release whose parts say two versions is not packed.
for (const manifest of ["engine/Cargo.toml", "app/native/Cargo.toml"]) {
    const said = /^version = "([^"]+)"/m.exec(fs.readFileSync(at(...manifest.split("/")), "utf8"))?.[1];
    if (said !== VERSION) { console.error(`${manifest} says version ${said}, app/version.mjs ${VERSION}: make them the same`); process.exit(1); }
}
const cache = at("results", "cache", "release"), name = `Keyhole-${version}`, out = path.join(cache, name), zip = path.join(cache, `${name}-windows-x64.zip`);
const sha = file => crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");
const need = (file, how) => { if (!fs.existsSync(file)) { console.error(`${path.relative(KEYHOLE, file)} is not there: ${how}`); process.exit(1); } };

const built = "results/cache/release/target/release"; // the programs, built as said above
const build = manifest => `RUSTFLAGS="--remap-path-prefix=$USERPROFILE=~" cargo build --release --offline --manifest-path ${manifest} --target-dir results/cache/release/target`;
need(at(...built.split("/"), "keyhole-engine.exe"), build("engine/Cargo.toml"));
need(at(...built.split("/"), "Keyhole.exe"), build("app/native/Cargo.toml"));

// Node.js: the official zip, checked; its node.exe and its LICENSE (Node's and its parts' licences) go into runtime/.
fs.mkdirSync(cache, { recursive: true });
const nodeZip = path.join(cache, `node-v${NODE.version}-win-x64.zip`);
if (!fs.existsSync(nodeZip)) {
    const res = await fetch(`https://nodejs.org/dist/v${NODE.version}/node-v${NODE.version}-win-x64.zip`);
    if (!res.ok) { console.error(`nodejs.org answered ${res.status}`); process.exit(1); }
    fs.writeFileSync(nodeZip, Buffer.from(await res.arrayBuffer()));
}
if (sha(nodeZip) !== NODE.sha256) { console.error(`${nodeZip} is not Node.js ${NODE.version}'s zip (its SHA-256 differs): delete it and run this again`); process.exit(1); }

fs.rmSync(out, { recursive: true, force: true });
fs.rmSync(zip, { force: true });
const copy = (from, to = from) => fs.cpSync(at(...from.split("/")), path.join(out, ...to.split("/")), { recursive: true });
// The app as git tracks it (what a build left beside it stays out), without its checks, its window's sources and
// this script.
const listed = spawnSync("git", ["-C", KEYHOLE, "ls-files", "-z", "--", "app"], { encoding: "utf8" });
if (listed.status !== 0) { console.error(`git could not list the app's files: ${listed.stderr}`); process.exit(1); }
for (const f of listed.stdout.split("\0").filter(f => f && !/^app\/(tests|native|release)\//.test(f))) copy(f);
copy(`${built}/keyhole-engine.exe`, "bin/keyhole-engine.exe");
copy(`${built}/Keyhole.exe`, "Keyhole.exe");
// The warm-ups a start reads (which experts an article used; a start fills VRAM and RAM from them).
for (const f of ["qwen-warm-wiki-1200.bin", "qwen4-35b-warm-wiki-1200.bin", "qwen-code-prompt.bin", "qwen4-35b-wiki-1200.bin", "qwen-long-16k.bin"]) copy(`engine/fixtures/${f}`); // the warm-ups; the code prompt, a tool's result and the long read for "Measure this PC" (app/bench.mjs)
// Claude Code on the engine (the app's button; it needs Git for Windows), Keyhole without its window, and the papers.
for (const f of ["code.sh", "keyhole-cli.cmd", "code-mcp.json", "README.md", "LICENSE", "NOTICE", "CREDITS.md", "SECURITY.md", "CHANGELOG.md"]) copy(f);
for (const f of ["app.md", "setup.md", "modes.md", "limits.md", "other-tools.md"]) copy(`docs/${f}`);
fs.mkdirSync(path.join(out, "runtime"), { recursive: true });
for (const f of ["node.exe", "LICENSE"]) {
    const done = spawnSync(TAR, ["-x", "-f", nodeZip, "-C", path.join(out, "runtime"), "--strip-components", "1", `node-v${NODE.version}-win-x64/${f}`], { encoding: "utf8" });
    if (done.status !== 0) { console.error(`tar could not take ${f} out of Node.js's zip: ${done.stderr}`); process.exit(1); }
}
fs.mkdirSync(path.join(out, "models"));
fs.writeFileSync(path.join(out, "models", "README.txt"), "The models' files go here. Keyhole's Models screen downloads them; or name another folder there.\r\n");

// Nothing of the builder's own folder goes out: its path, in any case, as UTF-8 or UTF-16 (a program keeps the paths
// of the sources it was built from; a build's own files keep more).
const walk = d => fs.readdirSync(d, { withFileTypes: true }).flatMap(e => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));
// The release's list of its own files (app/host/update-install.mjs, LIST), itself in it: what a later update replaces in
// this folder, and what it moves away where the later release has it no more.
const own = walk(out).map(f => path.relative(out, f).split(path.sep).join("/"));
fs.writeFileSync(path.join(out, LIST), [...new Set([...own, LIST])].sort().join("\r\n") + "\r\n");
const files = walk(out), home = os.homedir(), user = path.basename(home).toLowerCase();
const marks = [`\\users\\${user}`, `/users/${user}`].flatMap(s => [Buffer.from(s, "utf8"), Buffer.from(s, "utf16le")]);
const lower = b => { const low = Buffer.from(b); for (let i = 0; i < low.length; i++) if (low[i] >= 65 && low[i] <= 90) low[i] += 32; return low; };
const holding = files.filter(f => { const low = lower(fs.readFileSync(f)); return marks.some(m => low.includes(m)); });
if (holding.length) {
    console.error(`these hold the home folder's path (${home}); build the programs as said at the top:\n  ${holding.map(f => path.relative(out, f)).join("\n  ")}`);
    process.exit(1);
}

// The zip, of the folder by its name, so that it unpacks into one folder.
const made = spawnSync(TAR, ["-a", "-c", "-f", zip, "-C", cache, name], { encoding: "utf8" });
if (made.status !== 0) { console.error(`tar could not make the zip: ${made.stderr}`); process.exit(1); }
console.log(`${zip}\n  ${files.length} files, ${(fs.statSync(zip).size / 1e6).toFixed(1)} MB; SHA-256 ${sha(zip)}`);
