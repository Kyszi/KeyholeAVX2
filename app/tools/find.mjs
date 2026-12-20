// The tools Glob and Grep: files by a pattern of their paths, and lines by a regular expression.
import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { WINDOWS, slash, under } from "../common.mjs";
import { locate } from "./files.mjs";

const GREP_S = 30; // seconds a search may take
const MATCHES = 100, AROUND = 10, LINES = 400; // of a search: its matches, the lines around each that may be asked for, and the lines it gives with those
const SKIP = new Set([".git", "node_modules", "target", "__pycache__", ".venv"]); // folders that hold no source of the project's own
/** The files under a folder. No link is followed, so none leads out of it.
 *  shortcut: stops after 20,000 entries; a larger tree is searched in part, by naming a folder inside it. */
function* walk(folder, budget = { left: 20000 }) {
    let entries = [];
    try { entries = fs.readdirSync(folder, { withFileTypes: true }); } catch {}
    for (const e of entries) {
        if (budget.left-- <= 0) return;
        if (e.isDirectory() && !SKIP.has(e.name)) yield* walk(path.join(folder, e.name), budget);
        else if (e.isFile()) yield path.join(folder, e.name);
    }
}

/** The longest glob taken, in characters: no path of a project needs more, and the match's time grows with it. */
const GLOB_MOST = 256;

/** A glob as a test of paths written with /: ** any folders, * and ? within a name, {a,b} either (each a plain text).
 *  One without a / is a file's name, in any folder. Every other character stands for itself; on Windows a letter's
 *  case does not count. The test runs in time proportional to the path's length times the pattern's: a regular
 *  expression in which every * was [^/]* backtracked without end on a pattern of many stars (one of 12 stars over a
 *  name of 44 characters did not end within minutes), and Glob runs on the host's only thread. So the pattern is a set
 *  of places (a Thompson automaton), all of which are followed at once, one character of the path at a time. */
export function pattern(glob) {
    if (!glob.trim()) throw new Error("no pattern");
    if (glob.length > GLOB_MOST) throw new Error(`the pattern is longer than ${GLOB_MOST} characters`);
    const low = ch => [...(WINDOWS ? ch.toLowerCase() : ch)]; // a character as compared: its code points
    // The places: one takes a character (`c`, that one; `any`, any but /; `all`, any) and goes on to `next`; from each,
    // the places of `also` are reached with no character (a * goes on, or takes one more; a {a,b} goes into either).
    const places = [], place = () => places.push({ also: [] }) - 1, start = place();
    const take = (from, how, to = place()) => { Object.assign(places[from], how, { next: to }); return to; };
    // Characters taken over and over, from `from`, or none: a * (`any`), a ** (`all`). Gives the place after them.
    const many = (from, how) => {
        const loop = place(), out = place();
        places[from].also.push(loop, out);
        take(loop, how, loop);
        places[loop].also.push(out);
        return out;
    };
    // Any folders, or none: what (?:.*/)? matches. Gives the place after them.
    const folders = from => {
        const loop = place(), out = place();
        places[from].also.push(loop, out);
        take(loop, { all: true }, loop);
        const slashed = place();
        places[loop].also.push(slashed);
        take(slashed, { c: "/" }, out);
        return out;
    };
    const chars = [...slash(glob)];
    let end = chars.includes("/") ? start : folders(start);
    for (let i = 0; i < chars.length;) {
        if (chars[i] === "*" && chars[i + 1] === "*" && chars[i + 2] === "/") { end = folders(end); i += 3; continue; }
        if (chars[i] === "*") {
            const every = chars[i + 1] === "*";
            end = many(end, every ? { all: true } : { any: true });
            i += every ? 2 : 1;
            continue;
        }
        if (chars[i] === "?") { end = take(end, { any: true }); i++; continue; }
        const close = chars[i] === "{" ? chars.indexOf("}", i) : -1;
        if (close > 0) {
            const out = place();
            for (const either of chars.slice(i + 1, close).join("").split(",")) {
                let from = place();
                places[end].also.push(from);
                for (const ch of either) for (const c of low(ch)) from = take(from, { c });
                places[from].also.push(out);
            }
            end = out;
            i = close + 1;
            continue;
        }
        for (const c of low(chars[i])) end = take(end, { c });
        i++;
    }
    // The places each place reaches with no character, itself among them, worked out once: those that take one, and the end.
    const closure = places.map((x, from) => {
        const list = [], todo = [from], met = new Set();
        while (todo.length) {
            const p = todo.pop();
            if (met.has(p)) continue;
            met.add(p);
            if (places[p].next !== undefined || p === end) list.push(p);
            todo.push(...places[p].also);
        }
        return list;
    });
    // For the loop below, the places as numbers: what each takes (0 nothing, 1 its character, 2 any but /, 3 any), its
    // character, and where it goes.
    const kind = Uint8Array.from(places, x => (x.next === undefined ? 0 : x.all ? 3 : x.any ? 2 : 1)), one = places.map(x => x.c), to = Int32Array.from(places, x => x.next ?? -1);
    const seen = new Uint32Array(places.length); // the character (its round) at which each place was last reached: once each
    let round = 0;
    return {
        test(name) {
            let now = closure[start];
            for (const ch of name) {
                for (const c of low(ch)) {
                    if (!now.length) return false;
                    round++;
                    const next = [];
                    for (const p of now) {
                        const k = kind[p];
                        if (k === 0 || (k === 1 && one[p] !== c) || (k === 2 && c === "/")) continue;
                        for (const q of closure[to[p]]) if (seen[q] !== round) { seen[q] = round; next.push(q); }
                    }
                    now = next;
                }
            }
            return now.includes(end);
        },
    };
}

export function glob(a) {
    const { root, target } = locate(String(a.path ?? ".")), wanted = pattern(String(a.pattern ?? ""));
    const found = [];
    for (const f of walk(target)) if (wanted.test(slash(path.relative(target, f)))) found.push([fs.statSync(f, { throwIfNoEntry: false })?.mtimeMs ?? 0, f]);
    found.sort((x, y) => y[0] - x[0]);
    const names = found.slice(0, 200).map(([, f]) => slash(under(f, root) ? path.relative(root, f) : f));
    return names.length ? names.join("\n") + (found.length > 200 ? `\n[${found.length - 200} more, older: narrow the pattern]` : "") : "no files";
}

/** Grep: the call is checked here, and the search runs in a thread of its own (`search`), stopped after GREP_S seconds
 *  or when the turn is stopped. A pattern that backtracks without end, such as (a+)+$ over a long line, or a search of
 *  many large files, so holds nothing else of the host: its page's calls, Stop and the window's close are answered. */
export function grep(a, env = {}) {
    try { new RegExp(String(a.pattern ?? ""), a.ignore_case ? "i" : ""); } catch (e) { throw new Error("the pattern is not a regular expression: " + e.message); }
    if (!a.pattern) throw new Error("no pattern");
    const { root, target } = locate(String(a.path ?? "."));
    const stat = fs.statSync(target, { throwIfNoEntry: false });
    if (!stat) throw new Error(`${a.path}: no such file or folder`);
    if (a.glob) pattern(String(a.glob));
    const asked = { grep: true, pattern: String(a.pattern), flags: a.ignore_case ? "i" : "", glob: a.glob ? String(a.glob) : "", root, target, file: stat.isFile(),
        context: Math.min(AROUND, Math.max(0, Math.trunc(Number(a.context) || 0))) };
    return new Promise((resolve, reject) => {
        const worker = new Worker(new URL(import.meta.url), { workerData: asked });
        const end = (e, text) => { clearTimeout(timer); env.signal?.removeEventListener("abort", halt); worker.terminate(); e ? reject(e) : resolve(text); };
        const halt = () => end(new Error("stopped by the user"));
        const timer = setTimeout(() => end(new Error(`the search took longer than ${GREP_S} s: narrow the pattern, the path or the glob`)), GREP_S * 1000);
        env.signal?.addEventListener("abort", halt, { once: true });
        if (env.signal?.aborted) halt();
        worker.once("message", text => end(null, text)).once("error", e => end(e));
    });
}

/** The lines of the files under `target` (or of the file) that match, MATCHES at most, as `file:line: text`. With
 *  `context`, that many lines before and after each as well, as grep gives them: a line around a match as
 *  `file-line- text`, lines that follow one another together, and `--` between such groups; LINES at most in all. The
 *  model then need not Read around every match it finds. */
function search({ pattern: source, flags, glob, root, target, file, context = 0 }) {
    const wanted = new RegExp(source, flags), only = glob ? pattern(glob) : null, lines = [], more = "\n[more matches: narrow the pattern, the path or the glob]";
    let found = 0;
    for (const f of file ? [target] : walk(target)) {
        if (only && !only.test(slash(path.relative(target, f)))) continue;
        let bytes;
        try { bytes = fs.statSync(f).size > 2e6 ? null : fs.readFileSync(f); } catch {}
        if (!bytes || bytes.subarray(0, 8192).includes(0)) continue; // too large, unreadable, or not text
        const all = bytes.toString("utf8").split(/\r?\n/), name = slash(under(f, root) ? path.relative(root, f) : f);
        if (!context) {
            for (const [i, line] of all.entries()) {
                if (!wanted.test(line)) continue;
                if (lines.length === MATCHES) return lines.join("\n") + more;
                lines.push(`${name}:${i + 1}: ${line.trim().slice(0, 300)}`);
            }
            continue;
        }
        if (all.at(-1) === "") all.pop(); // the file's last line end begins no line
        const hits = new Set(all.flatMap((line, i) => (wanted.test(line) ? [i] : [])));
        let shown = -2; // the last line of this file given
        for (const i of hits) {
            if (found === MATCHES || lines.length >= LINES) return lines.join("\n") + more;
            found++;
            // From the line after the last one given, so that no line comes twice: a match among the lines after another
            // match is there already, and brings only the lines after itself.
            const from = Math.max(shown + 1, i - context, 0), to = Math.min(all.length - 1, i + context);
            if (lines.length && from > shown + 1) lines.push("--"); // not the next line: a new group, in this file or the next
            for (let k = from; k <= to; k++) lines.push(hits.has(k) ? `${name}:${k + 1}: ${all[k].trimEnd().slice(0, 300)}` : `${name}-${k + 1}- ${all[k].trimEnd().slice(0, 300)}`);
            shown = Math.max(shown, to);
        }
    }
    return lines.join("\n") || "no matches";
}

if (!isMainThread && workerData?.grep) parentPort.postMessage(search(workerData));
