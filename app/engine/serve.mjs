// The engine's process, as the app starts and stops it, with no shell (code.sh's second half did this before): its
// log emptied first, its lines appended to the log, the switches it reads for the app (KEYHOLE_TURNS and KEYHOLE_TIMES:
// where each reply's experts and milliseconds went), and a stop asked through a file before the process is ended.
//
// Stopping: once the file KEYHOLE_STOP names is there, the engine stops by itself, leaving the GPU nothing to wait on
// (engine/src/gpu.rs, `stop`). Ended in the middle of a GPU submission instead, an engine often left Windows to reset the
// GPU (results/qwen-vram.md). So the file comes first, and the process is ended only if it is still there 3 s later.
// When it has ended, a line in the log says how: "the engine was stopped" or "error: the engine has ended".
//
// A watcher of its own (watch.mjs, apart from the app's process) frees the rig if the app is gone without stopping the
// engine, and on Linux does the same as a stop: the engine is never left running with nobody to use it. On Windows the
// engine ends with the app's process itself, hard (Node keeps the processes it starts in a job that Windows ends with
// it); it is not started apart from that job, since an engine that outlived both the app and its watcher (`taskkill /IM
// node.exe` ends both) would hold the RAM and VRAM the next start needs. The app's other engines, a measurement's runs
// (bench.mjs) and a file's make (models/make.mjs), are started with the same stop file and watcher (`stopFile`,
// `watched`, `ask`).
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { keepLog } from "../logs.mjs";

const WATCH = path.join(path.dirname(fileURLToPath(import.meta.url)), "watch.mjs");
let made = 0;

/** Whether anything answers on this port of 127.0.0.1 as the engine would. */
export const answers = port => fetch(`http://127.0.0.1:${port}/v1/models`, { signal: AbortSignal.timeout(2000) }).then(() => true, () => false);

/** A stop file for one engine of this process's, in `folder`, named for `what` it is: none there yet. Each engine has its
 *  own, so that a restart's next engine does not take the last one's for its own. */
export function stopFile(folder, what) {
    fs.mkdirSync(folder, { recursive: true });
    const file = path.join(folder, `${what}-${process.pid}-${++made}.stop`);
    fs.rmSync(file, { force: true });
    return file;
}

/** Starts the watcher of the engine `child` (watch.mjs), a process apart from this one: if this process is gone while the
 *  engine runs, the watcher makes `stop` (the engine's stop file; with none it ends the engine at once), ends the engine 3 s
 *  later if it is still there, and frees `rig` ({ lock, line }) if the lock is still under that line. */
export function watched(child, stop = "", rig = null) {
    if (!child.pid) return;
    spawn(process.execPath, [WATCH, String(process.pid), String(child.pid), stop, rig?.lock ?? "", rig?.line ?? ""], { detached: true, stdio: "ignore", windowsHide: true }).unref();
}

/** Asks the engine `child` to stop through its file `stop`, and ends it if it is still there 3 s later; resolves with
 *  `ended`, its end. */
export async function ask(child, stop, ended) {
    if (child.exitCode !== null || child.signalCode !== null) return ended;
    fs.writeFileSync(stop, "");
    const gone = await Promise.race([ended.then(() => true), new Promise(resolve => setTimeout(() => resolve(false), 3000).unref())]); // a process with nothing else to do ends with the engine
    if (!gone) child.kill();
    return ended;
}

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
    const file = stopFile(folder, "code");
    const out = log ? fs.openSync(log, "a") : "inherit";
    const child = spawn(program[0], [...program.slice(1), "serve", ...args], { cwd: root, env: { ...env, KEYHOLE_STOP: file, ...(log && { KEYHOLE_TURNS: "1", KEYHOLE_TIMES: "1" }) },
        stdio: ["ignore", out, out], windowsHide: true });
    if (log) fs.closeSync(out);
    const ended = new Promise(resolve => {
        child.on("error", () => resolve(-1));
        child.on("exit", code => {
            // A log whose folder has gone takes no line: the host stays up and the end is still said to its waiters.
            if (log) try { fs.appendFileSync(log, fs.existsSync(file) ? "the engine was stopped\n" : "error: the engine has ended\n"); } catch {}
            fs.rmSync(file, { force: true });
            resolve(code ?? -1);
        });
    });
    watched(child, file, rig);
    let stopping = null;
    return { child, stop: () => (stopping ??= ask(child, file, ended)), ended };
}
