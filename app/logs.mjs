// The logs a start empties, kept first: results/cache/code.log, the engine's, emptied at every start of the engine
// (app/engine/serve.mjs), and app.log, the host's, at every start of the app (app/main.mjs, both under Keyhole.cmd and
// under Keyhole.exe). Each is copied into results/cache/logs/ under the time it was last written, where it holds
// anything, before it is emptied; the newest KEEP of each name stay there. So a session's log is never lost to the next
// start.
import fs from "node:fs";
import path from "node:path";

export const KEEP = 40;

/** Copies `file` into the folder `logs` beside it, as NAME-YYYY-MM-DD-HHMMSS.log by its last write's local time, if it
 *  holds anything; then removes the oldest copies of that name past KEEP. Gives the copy's path, or null where there
 *  was nothing to keep or the copy failed (a start goes on either way). */
export function keepLog(file) {
    try {
        const at = fs.statSync(file);
        if (!at.size) return null;
        const dir = path.join(path.dirname(file), "logs"), name = path.basename(file, ".log");
        fs.mkdirSync(dir, { recursive: true });
        const local = new Date(at.mtimeMs - new Date(at.mtimeMs).getTimezoneOffset() * 60000);
        const stamp = local.toISOString().slice(0, 19).replace("T", "-").replaceAll(":", "");
        let to = path.join(dir, `${name}-${stamp}.log`);
        for (let n = 2; fs.existsSync(to); n++) to = path.join(dir, `${name}-${stamp}-${n}.log`);
        fs.copyFileSync(file, to);
        const kept = fs.readdirSync(dir).filter(f => f.startsWith(name + "-") && f.endsWith(".log")).sort();
        for (const f of kept.slice(0, Math.max(0, kept.length - KEEP))) fs.rmSync(path.join(dir, f), { force: true });
        return to;
    } catch {
        return null;
    }
}

/** Where this process's standard error is `file` itself (Keyhole.exe gives the host app.log so, opened to append,
 *  app/native/src/host.rs): its earlier lines are kept (keepLog) and it is emptied, so that this run's lines start at
 *  its top. A standard error that is anything else (a terminal, a check's pipe) leaves the file as it is. */
export function restartLog(file) {
    try {
        const [err, at] = [fs.fstatSync(2, { bigint: true }), fs.statSync(file, { bigint: true })];
        if (err.ino !== at.ino || err.dev !== at.dev || !err.isFile()) return;
        if (keepLog(file)) fs.truncateSync(file, 0); // a copy that failed keeps the lines here
    } catch {}
}

/** A failure that no part of the app waits for (a promise rejected with nothing to catch it) is written to the log, and
 *  the process goes on: Node would end it, and with the host the engine it started, with no word of why. A thrown error
 *  that nothing catches still ends the process, as Node ends it, since what it was changing may be left half changed. */
export function steady(say = line => console.error(line)) {
    process.on("unhandledRejection", e => say(`app: a failure that nothing caught; the app goes on: ${e?.stack ?? String(e)}`));
}
