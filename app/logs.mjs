// The logs a start empties, kept first: results/cache/code.log, the engine's, emptied at every start of the engine
// (app/engine/serve.mjs), and app.log, the host's, at every start of the app (app/main.mjs, both under Keyhole.cmd and
// under Keyhole.exe). Each is copied into results/cache/logs/ under the time it was last written, where it holds
// anything, before it is emptied; the newest KEEP of each name stay there. So a session's log is never lost to the next
// start.
import fs from "node:fs";
import os from "node:os";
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
        if (err.ino !== at.ino || err.dev !== at.dev || !err.isFile()) return null;
        const kept = keepLog(file);
        if (kept) fs.truncateSync(file, 0); // a copy that failed keeps the lines here
        return kept;
    } catch {
        return null;
    }
}

/** Whether the app's last run ended without closing (its host ended on a failure, the PC lost power, the process was
 *  ended from outside), and this run's mark that it runs. `mark` is a file beside app.log that a run writes as it starts
 *  and removes as it closes (`closed`); one that is there at a start is the last run's, which did not close. `kept` is
 *  where that run's app.log was kept (keepLog), or null. Gives null after a run that closed, else { since, log }: when
 *  that run began, and its kept log ("" where none was). */
export function lastRun(mark, kept) {
    let was = null;
    try { was = JSON.parse(fs.readFileSync(mark, "utf8")); } catch (e) { if (e.code !== "ENOENT") was = {}; }
    try { fs.mkdirSync(path.dirname(mark), { recursive: true }); fs.writeFileSync(mark, JSON.stringify({ pid: process.pid, since: Date.now() })); } catch {}
    return was && { since: Number.isFinite(was.since) ? was.since : null, log: kept ?? "" };
}
/** The run closed as asked: its mark is removed (`lastRun`). */
export function closed(mark) {
    try { fs.rmSync(mark, { force: true }); } catch {}
}

/** `text` with the home folder `home` written as ~, as a path names it on this system (C:\Users\NAME or the like, its forward
 *  slashes, and the doubled backslashes of JSON), in any case of letters on Windows: what the host logs holds no user's
 *  name, so that a log can be shared as it is. */
export function tilde(text, home = os.homedir()) {
    if (!home || home.length < 3 || typeof text !== "string") return text;
    const forms = [...new Set([home, home.replaceAll("\\", "/"), home.replaceAll("\\", "\\\\")])].map(f => f.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    return text.replace(new RegExp(`(?:${forms.join("|")})(?=[\\\\/"'\\s:;,)]|$)`, process.platform === "win32" ? "gi" : "g"), "~");
}
/** What this process writes on `stream` (its standard error: the host's log), with the home folder as ~ (`tilde`). */
export function homeAsTilde(stream = process.stderr) {
    const write = stream.write.bind(stream);
    stream.write = (chunk, ...rest) => write(typeof chunk === "string" ? tilde(chunk) : Buffer.isBuffer(chunk) ? Buffer.from(tilde(chunk.toString("utf8"))) : chunk, ...rest);
}

/** A failure that no part of the app waits for (a promise rejected with nothing to catch it) is written to the log, and
 *  the process goes on: Node would end it, and with the host the engine it started, with no word of why. A thrown error
 *  that nothing catches still ends the process, as Node ends it (status 1), since what it was changing may be left half
 *  changed; its stack is the log's line, through `say` (so with the home folder as ~ where `homeAsTilde` holds), and the
 *  next start offers that log (`lastRun`). */
export function steady(say = line => console.error(line)) {
    process.on("unhandledRejection", e => say(`app: a failure that nothing caught; the app goes on: ${e?.stack ?? String(e)}`));
    process.on("uncaughtException", e => {
        try { say(`app: the host ends on a failure that nothing caught: ${e?.stack ?? String(e)}`); } catch {}
        process.exit(1);
    });
}
