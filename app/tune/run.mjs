// A run of the engine's `tune` (engine/src/cli/tune.rs; docs/setup.md, "Tune for this card"), for keyhole-cli and the
// app: its arguments from a start's, its progress read from its JSON lines as they come (docs/other-tools.md, "The
// progress of a tune, as JSON lines"), and a stop asked through its stop file, which the tune passes to the part that
// runs; the tune ends once that part has stopped as an engine stops, and changes nothing.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { stopFile, watched } from "../engine/serve.mjs";

/** How long a tune asked to stop is waited for before it is ended: its part ends first, as an engine does (some 0.2 s in
 *  its session; a load under way finishes its step first). */
export const STOP_WAIT = 60000;

/** The engine's arguments for a `tune` of a start whose `serve` arguments (app/engine/modes.mjs, `plan`) are `args`: the
 *  model, its warm-up as --warm, the start's flags without its vision file (a tune reads no picture), --check where asked,
 *  and --json. A --forget takes the model alone. */
export function tuneArgs(args, { check = false, forget = false } = {}) {
    if (forget) return ["tune", args[0], "--forget", "--json"];
    const flags = [];
    for (let i = 2; i < args.length; i++) {
        if (args[i] === "--vision") { i++; continue; }
        flags.push(args[i]);
    }
    return ["tune", args[0], "--warm", args[1], ...flags, ...(check ? ["--check"] : []), "--json"];
}

/** Runs the engine's `tune`: `program` its command ([the exe], or a stand-in's [node, script]), `args` tuneArgs's, `env`
 *  its process's environment, `cwd` Keyhole's folder (its fixtures), `folder` where its stop file goes. Every line of its
 *  standard output goes to `raw(line)` as it is, blank and partial ones included (a last line without its newline, at the
 *  stream's end); each of its JSON lines to `heard(event, line)`; each line of its standard error to `errs(line)`.
 *  `signal` asks it to stop through its stop file; it is ended STOP_WAIT ms later if it is still there. `rig`, the lock
 *  held for it, is freed by its watcher if this process is gone (app/engine/watch.mjs). Resolves with { code, last,
 *  error }: its exit status (-1 where it could not start), its last event, and why it could not start. */
export function tuneRun({ program, args, env, cwd, folder, signal, heard = () => {}, raw = () => {}, errs = () => {}, rig = null }) {
    return new Promise(resolve => {
        const file = stopFile(folder, "tune");
        const child = spawn(program[0], [...program.slice(1), ...args], { cwd, env: { ...env, KEYHOLE_STOP: file }, windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });
        let last = null, spawnError = null, timer = null;
        const stop = () => {
            try { fs.writeFileSync(file, ""); } catch {}
            timer = setTimeout(() => child.kill(), STOP_WAIT);
            timer.unref();
        };
        if (signal?.aborted) stop(); else signal?.addEventListener("abort", stop, { once: true });
        watched(child, file, rig);
        // Each stream's lines as they come: a piece may end in the middle of one, which waits for its end, or for the
        // stream's end, where it is the last.
        const lines = (stream, each) => {
            let part = "";
            stream.setEncoding("utf8").on("data", chunk => { const all = (part + chunk).split(/\r?\n/); part = all.pop(); for (const line of all) each(line); });
            stream.on("end", () => { if (part) each(part); part = ""; });
        };
        lines(child.stdout, line => {
            raw(line);
            if (!line.trim()) return;
            let event = null;
            try { event = JSON.parse(line); } catch { return; } // not one of its JSON lines: passed on as it is by `raw` alone
            last = event;
            heard(event, line);
        });
        lines(child.stderr, line => line.trim() && errs(line));
        let over = false;
        const end = code => {
            if (over) return;
            over = true;
            clearTimeout(timer);
            signal?.removeEventListener("abort", stop);
            fs.rmSync(file, { force: true });
            resolve({ code: spawnError ? -1 : code ?? -1, last, error: spawnError });
        };
        // A program that could not be started ends here; another error (a kill that failed) waits for the process's end.
        child.on("error", e => { spawnError ??= child.pid ? null : e; if (!child.pid) end(-1); });
        child.on("close", end);
    });
}

/** The state words of a tune (the engine's `tune` of /health and inspect): which mean a tune could matter here, and the
 *  verdicts after which nothing more is offered. */
export const OFFERED = ["none", "unverified"];

/** A progress event as one short line: "searching: kernel 12 of 106", "deciding: tokens 6,612 of 14,070". */
export function progressWords(event) {
    const n = x => Number(x ?? 0).toLocaleString("en-US");
    const unit = event.unit === "kernels" ? "kernel" : event.unit ?? "";
    return `${event.event}: ${unit} ${n(event.done)} of ${n(event.total)}`;
}

/** What stands for a folder of this PC in a report. */
export const A_PATH = "[a path]";
// An absolute path, from where it begins to the end of its last name: a drive's letter (not after a letter or digit, so
// that "https://" and a shape such as "q8:256x8192" are not one), a UNC share's \\host\, or a home, temporary or mounted
// folder of Linux or macOS; then its folders, each up to its separator (a name may hold spaces), and its last name, up
// to a space, a quote or a sentence's stop.
const PATHS = /(?:(?<![A-Za-z0-9_])[A-Za-z]:[\\/]|\\\\[^\\/\s"'`<>|]+[\\/]|(?<![A-Za-z0-9_.~-])\/(?:home|Users|root|tmp|mnt|media|var\/folders|private\/var)(?=[\\/]|$|[\s"'`]))(?:[^\\/\n"'`<>|*?:;]*[\\/])*[^\s\\/"'`<>|*?:;,)]*/g;
const escaped = text => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** A text as a report may share it: each absolute path in it put as A_PATH, whatever folder it names (a note on a tune
 *  file that did not read names its folder; KEYHOLE_TUNE_FILE may name one anywhere), then the person's user name and
 *  their home folder's name wherever either is a whole name of a path (between separators), and nowhere else: "amd" as
 *  a user name leaves "AMD Radeon" as it is. */
export function scrub(text, { home = "", user = "" } = {}) {
    let out = String(text ?? "").replace(PATHS, A_PATH);
    for (const name of new Set([user, path.basename(home || "")].filter(n => n && n !== "." && n !== path.sep))) {
        out = out.replace(new RegExp(`(^|[\\\\/])${escaped(name)}(?=[\\\\/]|$)`, "gim"), "$1USER");
    }
    return out;
}

/** `scrub` of every string in a value (an event as the engine printed it), before it is written out as JSON: a path in a
 *  string is then found as it is, not with its backslashes doubled. */
export const scrubbed = (value, own) => (typeof value === "string" ? scrub(value, own) : Array.isArray(value) ? value.map(v => scrubbed(v, own))
    : value && typeof value === "object" ? Object.fromEntries(Object.entries(value).map(([k, v]) => [k, scrubbed(v, own)])) : value);

/** Removes the stop files of tunes in `folder` whose process has ended (a host or a command that ended hard leaves its
 *  own): each name is tune-PID-N.stop, and a file of a process that still runs is left. */
export function sweepStops(folder) {
    let names = [];
    try { names = fs.readdirSync(folder); } catch { return; }
    const alive = pid => { try { return process.kill(pid, 0); } catch (e) { return e.code === "EPERM"; } };
    for (const name of names) {
        const pid = +(/^tune-(\d+)-\d+\.stop$/.exec(name)?.[1] ?? 0);
        if (pid && pid !== process.pid && !alive(pid)) fs.rmSync(path.join(folder, name), { force: true });
    }
}
