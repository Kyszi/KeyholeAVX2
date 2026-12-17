// The engine's process, as the app starts and stops it, with no shell (code.sh's second half did this before): its
// log emptied first, its lines appended to the log, the switches it reads for the app (KEYHOLE_TURNS and KEYHOLE_TIMES:
// where each reply's experts and milliseconds went), and a stop asked through a file before the process is ended.
//
// Stopping: once the file KEYHOLE_STOP names is there, the engine stops by itself, leaving the GPU nothing to wait on
// (engine/src/gpu.rs, `stop`). Ended in the middle of a GPU submission instead, an engine often left Windows to reset the
// GPU (results/qwen-vram.md). So the file comes first, and the process is ended only if it is still there 3 s later.
// When it has ended, a line in the log says how: "the engine was stopped" or "error: the engine has ended".
//
// A watcher of its own (watch.mjs, apart from the app's process) does the same if the app is gone without stopping
// it, and frees the rig: the engine is never left running with nobody to use it.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { keepLog } from "../logs.mjs";

const WATCH = path.join(path.dirname(fileURLToPath(import.meta.url)), "watch.mjs");
let made = 0;

/** Whether anything answers on this port of 127.0.0.1 as the engine would. */
export const answers = port => fetch(`http://127.0.0.1:${port}/v1/models`, { signal: AbortSignal.timeout(2000) }).then(() => true, () => false);

/** Starts the engine: `program` is its command ([the exe] or a stand-in's [node, script]), `args` what follows
 *  `serve`. `rig`: the lock held for it ({ lock, line }), which the watcher frees if the app is gone. `first`: the
 *  app's own lines that open the log, before the engine's. With no `log` the engine's lines go where this process's own
 *  go, without the app's switches (app/cli.mjs). Gives the child process, `stop()` (asks, then ends; resolves once the
 *  process is gone) and `ended` (resolves to the exit code). */
export function launch({ root, program, args, env, log = null, rig, first = "" }) {
    const folder = log ? path.dirname(log) : path.join(root, "results", "cache");
    fs.mkdirSync(folder, { recursive: true });
    if (log) {
        keepLog(log); // the last engine's lines, kept in results/cache/logs (app/logs.mjs)
        fs.writeFileSync(log, first); // emptied before the engine starts: whoever reads it from now on reads this engine's lines
    }
    const stopFile = path.join(folder, `code-${process.pid}-${++made}.stop`); // this start's own: a restart's next engine must not take it for its own
    fs.rmSync(stopFile, { force: true });
    const out = log ? fs.openSync(log, "a") : "inherit";
    const child = spawn(program[0], [...program.slice(1), "serve", ...args], { cwd: root, env: { ...env, KEYHOLE_STOP: stopFile, ...(log && { KEYHOLE_TURNS: "1", KEYHOLE_TIMES: "1" }) },
        stdio: ["ignore", out, out], windowsHide: true });
    if (log) fs.closeSync(out);
    const ended = new Promise(resolve => {
        child.on("error", () => resolve(-1));
        child.on("exit", code => {
            // A log whose folder has gone takes no line: the host stays up and the end is still said to its waiters.
            if (log) try { fs.appendFileSync(log, fs.existsSync(stopFile) ? "the engine was stopped\n" : "error: the engine has ended\n"); } catch {}
            fs.rmSync(stopFile, { force: true });
            resolve(code ?? -1);
        });
    });
    if (child.pid) {
        spawn(process.execPath, [WATCH, String(process.pid), String(child.pid), stopFile, rig?.lock ?? "", rig?.line ?? ""], { detached: true, stdio: "ignore", windowsHide: true }).unref();
    }
    let stopping = null;
    const stop = () => (stopping ??= (async () => {
        if (child.exitCode !== null || child.signalCode !== null) return ended;
        fs.writeFileSync(stopFile, "");
        const gone = await Promise.race([ended.then(() => true), new Promise(resolve => setTimeout(() => resolve(false), 3000).unref())]); // a process with nothing else to do ends with the engine
        if (!gone) child.kill();
        return ended;
    })());
    return { child, stop, ended };
}
