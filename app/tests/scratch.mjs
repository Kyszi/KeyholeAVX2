// A scratch copy of the launch scripts for the app's checks (app/tests/app.mjs, app/tests/app-page.mjs): code.sh and
// chat.sh as they are, under the system's temporary folder, with the scripted engine (app/tests/fake.mjs) in the engine's
// place and a free port for it. Their rig lock and the engine's log are the copy's own (it is no git checkout, so
// the scripts keep them in its results/cache), so a check touches neither this checkout's rig nor its log.
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { KEYHOLE, WINDOWS } from "../common.mjs";

const here = path.dirname(fileURLToPath(import.meta.url)), checkout = KEYHOLE;
// Windows may give the temporary folder by its short name (RUNNER~1 for runneradmin), and what the app says of a file
// there has the long one, which the checks compare with: they get it by the long name too.
if (WINDOWS) process.env.TEMP = process.env.TMP = fs.realpathSync.native(os.tmpdir());

/** Removes a check's scratch folder. On a busy PC a browser's helpers can hold files of its profile for many seconds
 *  after it has ended: the folder is tried for 15 s and then left, with a line that says so, since the check is done. */
export async function removed(home) {
    for (let i = 0; ; i++) {
        try { fs.rmSync(home, { recursive: true, force: true }); return true; } catch (e) {
            if (i === 30) { console.error(`the scratch folder could not be removed (${e.code}): ${home}`); return false; }
            await new Promise(resolve => setTimeout(resolve, 500));
        }
    }
}

/** Model files that take no disk: each of `files` (its path under `dir`, its size in bytes) made a sparse file of that
 *  size, so that the app finds it at its catalog size. */
export function sparse(dir, files) {
    for (const [name, size] of Object.entries(files)) {
        const file = path.join(dir, name);
        fs.mkdirSync(path.dirname(file), { recursive: true });
        if (process.platform === "win32") {
            for (const args of [["file", "createnew", file, "0"], ["sparse", "setflag", file], ["file", "seteof", file, String(size)]]) spawnSync("fsutil", args, { stdio: "ignore" });
        } else {
            const fd = fs.openSync(file, "w");
            try { fs.ftruncateSync(fd, size); } finally { fs.closeSync(fd); }
        }
    }
}

/** Flash-Next's 4-bit file with its drafting head and vision file, and Qwen4-35B-A3B's UD-IQ4_XS, by their folders
 *  under the models' folder (app/models/catalog.mjs). */
export const MODEL_FILES = {
    "Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf": 10945568, "Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf": 102037963584,
    "Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf": 616703104, "Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf": 2199652640,
    "Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf": 20516282464, "Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf": 11520258240,
};

/** Makes the copy and sets the environment the scripts and the scripted engine read (its port, where it notes each
 *  start, how long its load takes). Gives its folders and files, `starts()` (each start's arguments, the KEYHOLE_
 *  switches and the process id) and `alive(pid)`. */
export async function scratch(prefix) {
    const home = fs.mkdtempSync(path.join(os.tmpdir(), prefix)), repo = path.join(home, "Key hole"), work = path.join(home, "work"), other = path.join(home, "other work");
    for (const dir of [path.join(repo, "engine", "target", "release"), work, other]) fs.mkdirSync(dir, { recursive: true });
    for (const name of ["code.sh", "chat.sh"]) fs.copyFileSync(path.join(checkout, name), path.join(repo, name));
    // The prompts "Measure this PC" has the engine read (app/bench.mjs), as a release carries them.
    fs.mkdirSync(path.join(repo, "engine", "fixtures"), { recursive: true });
    for (const name of ["qwen-code-prompt.bin", "qwen4-35b-wiki-1200.bin", "qwen-long-16k.bin"]) fs.copyFileSync(path.join(checkout, "engine", "fixtures", name), path.join(repo, "engine", "fixtures", name));
    // Git's bash runs a file by its first line, whatever its name.
    fs.writeFileSync(path.join(repo, "engine", "target", "release", WINDOWS ? "keyhole-engine.exe" : "keyhole-engine"), `#!/usr/bin/env node\nimport(${JSON.stringify(pathToFileURL(path.join(here, "fake.mjs")).href)});\n`, { mode: 0o755 });
    const seen = path.join(home, "seen.jsonl");
    const port = await new Promise(resolve => { const s = net.createServer().listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => resolve(p)); }); });
    Object.assign(process.env, { FAKE_SEEN: seen, FAKE_LOAD_MS: process.env.FAKE_LOAD_MS ?? "300" });
    // The settings, a scratch file of their own: the engine's port is the free one.
    const settings = path.join(home, "settings", "settings.json");
    fs.mkdirSync(path.dirname(settings));
    fs.writeFileSync(settings, JSON.stringify({ v: 1, port }));
    return {
        home, repo, work, other, port, seen, settings,
        engine: [process.execPath, path.join(here, "fake.mjs")], // the scripted engine, as the app starts the engine (app/engine/serve.mjs)
        log: path.join(repo, "results", "cache", "code.log"), lock: path.join(repo, "results", "cache", "rig.lock"),
        starts: () => (fs.existsSync(seen) ? fs.readFileSync(seen, "utf8").trim().split("\n").filter(Boolean).map(line => JSON.parse(line)) : []),
        alive: pid => { try { process.kill(pid, 0); return true; } catch { return false; } },
    };
}
