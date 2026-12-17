// Keyhole's update in one click, in a release only: the folder the app runs from holds Keyhole.exe and runtime\node.exe
// (on Linux Keyhole and runtime/bin/node) and no .git (a git checkout is updated by git, never here). The release's
// archive (host/updates.mjs found it: a zip, on Linux a .tar.gz) is downloaded with its progress told, checked against
// the SHA-256 GitHub gives for it, and unpacked by tar (Windows' own tar.exe: Git Bash's reads no zip) into this folder's
// .update\Keyhole-X.Y.Z, first into .update\part until it is whole. At the person's word the new version takes the old
// one's place in this same folder (`swap`): each file of the new release, and each file the old release listed (LIST)
// that the new one has not, is first moved aside into .update\old (Windows lets a running program's file be moved,
// though not deleted), then the new file is moved in. Nothing else in the folder is touched: the models' folder, the
// logs, whatever the person keeps there; the settings and conversations are in the app's data folder (common.mjs, DATA).
// A move that fails undoes every move made, and this version runs on as it was; where a move
// back fails too, the plan stays for the next start, which finishes it, and Update waits for that start. The plan is
// written to .update\journal.json and flushed to the drive before the first move, and marked done after the last, so
// that a start that finds it unfinished (the PC went off midway) finishes it, and a start that finds it done deletes
// what was moved aside (`tidy`); Keyhole.exe makes the moves that are left before it starts the host
// (app/native/src/update.rs), so that a host of mixed files never starts. A plan that cannot be read keeps everything
// in .update.
// Then the new Keyhole.exe, at the same path as the old one, is started once this app's window is gone and waits for
// this one to end (at most 40 s), and this app quits, the engine stopped first (host/start.mjs, `restart`). Shortcuts to
// Keyhole.exe keep working.
import { execFile } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { WINDOWS, fold } from "../common.mjs";
import { VERSION } from "../version.mjs";
import { later, numbers } from "./updates.mjs";

const TAR = WINDOWS ? path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe") : "tar";
/** A release's folder on this system (release/pack.mjs, pack-linux.mjs): its window's program and its Node.js; and what
 *  its archive is called in what the page and the log say. */
const PROGRAM = WINDOWS ? "Keyhole.exe" : "Keyhole", NODE = WINDOWS ? "runtime\\node.exe" : "runtime/bin/node", ARCHIVE = WINDOWS ? "zip" : ".tar.gz";
const refuse = (status, words) => Object.assign(new Error(words), { status });
const run = (exe, args) => new Promise(resolve => execFile(exe, args, { windowsHide: true, maxBuffer: 64 << 20 }, (e, out, err) => resolve({ ok: !e, out: String(out), err: String(err || e?.message || "") })));

/** A release's list of its own files, one a line with /, written by app/release/pack.mjs: what a later update replaces,
 *  and what it moves away where the later release has it no more. The releases before 0.1.7 have none: an update from
 *  one of them replaces and adds, and removes nothing. */
export const LIST = "files.txt";
const DIR = ".update";
/** How long the download may go without a byte before it is given up (the page then offers Try again). */
const STALL = 60_000;

/** Whether `home` is a release's folder, which can update itself: the window's program and Node.js in it, and no .git. */
export const releaseHome = home => fs.existsSync(path.join(home, PROGRAM)) && fs.existsSync(path.join(home, NODE)) && !fs.existsSync(path.join(home, ".git"));
/** Whether a folder holds Keyhole whole: its window's program, which this user may run (on Linux the file's mode says
 *  so), and its host. */
const whole = dir => {
    try { fs.accessSync(path.join(dir, PROGRAM), fs.constants.X_OK); } catch { return false; }
    return fs.existsSync(path.join(dir, "app", "main.mjs"));
};

/** Every file under `dir`, as paths with / from it. */
const walk = (dir, at = "") => fs.readdirSync(path.join(dir, at), { withFileTypes: true }).flatMap(e => {
    const rel = at ? `${at}/${e.name}` : e.name;
    return e.isDirectory() ? walk(dir, rel) : [rel];
});
/** Whether `f` is a path that stays inside the folder it is taken from. */
const inside = f => typeof f === "string" && f !== "" && !path.isAbsolute(f) && !f.includes(":") && !f.split(/[\\/]/).includes("..");
/** The paths of the release's list in `dir` (LIST) that stay inside it; none where it has no list. */
function listed(dir) {
    let text;
    try { text = fs.readFileSync(path.join(dir, LIST), "utf8"); } catch { return []; }
    return text.split(/\r?\n/).map(l => l.trim()).filter(inside);
}
/** The update's places in `home` for `version`: its folder, where the archive is unpacked, where that version waits, where
 *  the old files go, and the plan of the moves. */
function places(home, version) {
    const dir = path.join(home, DIR);
    return { dir, part: path.join(dir, "part"), staged: path.join(dir, `Keyhole-${version}`), old: path.join(dir, "old"), journal: path.join(dir, "journal.json") };
}
/** `value` written to `file` as JSON: flushed to the drive under another name first, then given the name, so that a power
 *  cut leaves the file as it was or as it is now, never half written or read as zeros. */
function keep(file, value) {
    const out = fs.openSync(file + ".part", "w");
    try {
        fs.writeSync(out, JSON.stringify(value));
        fs.fsyncSync(out);
    } finally {
        fs.closeSync(out);
    }
    fs.renameSync(file + ".part", file);
}
/** The plan of the last update in the folder `dir` (.update): null where there is none, false where there is one that
 *  cannot be read or is not a plan (then no start can tell what it must finish, and what it may delete). */
function journal(dir) {
    let text;
    try { text = fs.readFileSync(path.join(dir, "journal.json"), "utf8"); } catch (e) { return e.code === "ENOENT" ? null : false; }
    try {
        const saved = JSON.parse(text);
        if (["swapping", "done"].includes(saved?.state) && numbers(saved.version) && [saved.files, saved.gone].every(list => Array.isArray(list) && list.every(inside))) return saved;
    } catch {}
    return false;
}
/** What the log and the page say of a plan that cannot be read. */
const UNREADABLE = `${path.join(DIR, "journal.json")}, the plan of the last update, cannot be read, so whether an update was cut short is not known: nothing in ${DIR} is deleted. Download the release's ${ARCHIVE} from its page, put the files of its folder over this folder's, then delete ${DIR}`;

/** The moves that put the release waiting in `staged` in place in `home`: its files, then those of the old release's
 *  list that it has not (`gone`). The models' folder is left as it is, with the release's note in it: it is the person's,
 *  and may be a link to another drive, where no file can be moved to from here. Refused where `staged` does not hold
 *  Keyhole whole: a plan made on a folder that a swap has already emptied would place nothing and move every file of
 *  the new release's list aside as "gone". */
function plan(home, staged) {
    if (!whole(staged)) throw new Error(`the new version waiting in ${path.join(DIR, path.basename(staged))} is not whole`);
    const ours = f => !f.startsWith("models/"), files = walk(staged).filter(ours), have = new Set(files.map(fold));
    return { files, gone: listed(home).filter(f => ours(f) && !have.has(fold(f))) };
}

/** The release waiting in `staged` put in place in `home`, by `plan`'s moves, each old file first moved into `old`. A
 *  file whose new copy is in place already (no longer in `staged`) is passed over, so that a swap cut short goes on from
 *  where it stopped. Answers the moves made, in order; a failure carries them (`made`) for `undo`. */
export function swap(home, staged, old, { files, gone }, rename = fs.renameSync) {
    const made = [];
    const move = (from, to) => { fs.mkdirSync(path.dirname(to), { recursive: true }); rename(from, to); };
    try {
        for (const f of files) {
            const from = path.join(staged, f), to = path.join(home, f), aside = path.join(old, f);
            if (!fs.existsSync(from)) continue;
            if (fs.existsSync(to)) {
                if (fs.existsSync(aside)) throw new Error(`${f} has an old copy moved aside already`);
                move(to, aside);
                made.push(["aside", f]);
            }
            move(from, to);
            made.push(["placed", f]);
        }
        for (const f of gone) {
            const at = path.join(home, f), aside = path.join(old, f);
            if (!fs.existsSync(at) || fs.existsSync(aside)) continue;
            move(at, aside);
            made.push(["aside", f]);
        }
        return made;
    } catch (e) {
        throw Object.assign(e, { made });
    }
}

/** The moves `made` undone, the last first: each new file back into `staged`, each old one back to its place. Answers
 *  the files that could not be moved back. */
export function undo(home, staged, old, made, rename = fs.renameSync) {
    const stuck = [];
    for (const [what, f] of [...made].reverse()) {
        const [from, to] = what === "placed" ? [path.join(home, f), path.join(staged, f)] : [path.join(old, f), path.join(home, f)];
        try {
            fs.mkdirSync(path.dirname(to), { recursive: true });
            rename(from, to);
        } catch {
            stuck.push(f);
        }
    }
    return stuck;
}

/** At a start of the app in a release's folder: an update cut short (its journal not marked done) is finished; then
 *  what is in .update goes, but a later version waiting whole, which the next Update takes at once. What is still in
 *  use (the old version's programs may still be ending) is left for the next try. A journal that cannot be read keeps
 *  everything in .update, and the log says so. */
export function tidy(home, { version = VERSION, say = () => {}, rename = fs.renameSync } = {}) {
    const dir = path.join(home, DIR);
    if (!fs.existsSync(dir)) return;
    const saved = journal(dir);
    if (saved === false) return say(`update: ${UNREADABLE}`); // what was moved aside may be the only copy of the old version's files
    if (saved?.state === "swapping") {
        const at = places(home, saved.version);
        try {
            swap(home, at.staged, at.old, saved, rename);
            keep(at.journal, { ...saved, state: "done" });
            say(`update: ${saved.version} put in place at this start, where the last start of it stopped midway`);
        } catch (e) {
            say(`update: ${saved.version} could not be put in place yet (${e.message}); the next start tries again`);
            return;
        }
    }
    for (const name of fs.readdirSync(dir)) {
        const v = /^Keyhole-(.+)$/.exec(name)?.[1];
        if (v && later(v, version) && whole(path.join(dir, name))) continue;
        try {
            fs.rmSync(path.join(dir, name), { recursive: true, force: true });
        } catch {
            say(`update: ${path.join(DIR, name)} is still in use; a later start deletes it`);
        }
    }
    try { fs.rmdirSync(dir); } catch {} // where nothing is left in it
}

/** The update of the release in `home`: `fetch` downloads, `scratch` takes the archive while it is checked (on Linux this
 *  folder's .update: the temporary folder is every user's there, and often held in RAM), `tell` tells the page, `say`
 *  writes a line of the host's log, and `restart(exe)` starts the new version and quits this one. `rename` moves a file
 *  (the checks give one that fails); `stall` is how long the download may go without a byte. */
export function installer({ home, fetch, scratch = WINDOWS ? os.tmpdir() : path.join(home, DIR), tar = TAR, tell = () => {}, say = () => {}, restart, rename = fs.renameSync, stall = STALL }) {
    let now = { phase: "idle" }; // idle, downloading, checking, unpacking, ready, restarting, failed
    const set = fields => { now = fields; tell(); };
    /** Whether the release `r` can be installed here: a release's folder, and an archive with its SHA-256. */
    const can = r => !!(r?.archive?.sha && fetch && releaseHome(home));
    return {
        can,
        /** Where it stands: its phase; while it downloads, the bytes got of all; why it failed. */
        view: () => ({ ...now }),
        /** `tidy` of this folder, only while no update has begun in this run: one under way uses .update (its part, the
         *  version unpacked), and the moves of one that could not all be undone wait for the next start. */
        tidy() {
            if (now.phase === "idle") tidy(home, { say, rename });
        },
        /** Downloads, checks and unpacks the release `r` into .update, where it waits for the restart. Answers at once;
         *  the page follows the progress. */
        install(r) {
            if (!can(r)) throw refuse(409, releaseHome(home) ? `this release has no ${ARCHIVE} with a checksum to install from: download it from its page` : "only a release's folder updates itself; a git checkout is updated by git");
            if (["downloading", "checking", "unpacking", "restarting"].includes(now.phase)) throw refuse(409, "the update is under way already");
            // An update whose moves were cut short, or could not all be undone, is finished by the next start, from the
            // files in .update: nothing there is deleted or downloaded anew before that.
            const last = journal(path.join(home, DIR));
            if (last === false) throw refuse(409, UNREADABLE);
            if (last?.state === "swapping") throw refuse(409, `Keyhole ${last.version} is not wholly in place yet: start Keyhole again, which finishes it`);
            const at = places(home, r.version);
            // The old files of the last update, while the old version's programs still ran: deleted first.
            if (fs.existsSync(at.old)) {
                try {
                    fs.rmSync(at.old, { recursive: true, force: true });
                } catch {
                    throw refuse(409, "the last update's old files are still in use: start Keyhole again, then update");
                }
            }
            if (whole(at.staged)) return set({ phase: "ready", version: r.version }); // unpacked whole before
            go(r, at).catch(e => {
                say(`update: failed (${e.message})`);
                set({ phase: "failed", version: r.version, why: e.message });
            });
        },
        /** The new version put in place in this folder, then started, and this app quits; where that cannot be done
         *  whole, every move is undone and this version runs on. Once at most: from the swap on, the phase is
         *  "restarting", and a second call (a double click, a held Enter) is refused. */
        restart() {
            if (now.phase === "restarting") throw refuse(409, "the restart is under way already");
            if (now.phase !== "ready") throw refuse(409, "no update is ready to restart into");
            const version = now.version, at = places(home, version);
            let moves;
            try {
                moves = plan(home, at.staged);
            } catch (e) {
                say(`update: ${version} could not be put in place (${e.message}); nothing was changed`);
                return set({ phase: "failed", version, why: `${e.message}; nothing was changed` });
            }
            set({ phase: "restarting", version });
            try {
                keep(at.journal, { v: 1, version, state: "swapping", ...moves });
                swap(home, at.staged, at.old, moves, rename);
            } catch (e) {
                const stuck = undo(home, at.staged, at.old, e.made ?? [], rename);
                if (stuck.length) {
                    say(`update: ${version} could not be put in place (${e.message}), and ${stuck.length} files could not be moved back: the next start finishes the update`);
                    return set({ phase: "failed", version, why: `its files could not all be put in place (${e.message}); start Keyhole again to finish it`, unfinished: true });
                }
                fs.rmSync(at.journal, { force: true }); // nothing changed: nothing for a start to finish
                say(`update: ${version} could not be put in place (${e.message}); every move undone`);
                return set({ phase: "failed", version, why: `its files could not be put in place (${e.message}); nothing was changed` });
            }
            // Where the plan cannot be marked done, the next start finds every move made already and marks it.
            try { keep(at.journal, { v: 1, version, state: "done", ...moves }); } catch {}
            say(`update: ${version} put in place, ${moves.files.length} files${moves.gone.length ? `, ${moves.gone.length} of the old version's moved away` : ""}; restarting`);
            restart(path.join(home, PROGRAM));
        },
    };

    async function go(r, at) {
        const { url, size, sha: given } = r.archive, top = `Keyhole-${r.version}`, file = path.join(scratch, `keyhole-update-${r.version}${WINDOWS ? ".zip" : ".tar.gz"}`);
        fs.mkdirSync(scratch, { recursive: true });
        try {
            // Room on this folder's drive for the version unpacked, under three times the archive, and the archive with it on
            // Linux; and for the archive where it is downloaded (Windows' temporary folder may be on another drive).
            for (const [dir, need, which] of [[home, (WINDOWS ? 3 : 4) * size, "this folder"], [scratch, size, "the temporary folder"]]) {
                const free = fs.statfsSync?.(dir);
                if (free && free.bavail * free.bsize < need) throw new Error(`the drive ${which} is on has less room than the update needs (${Math.ceil(need / 1e6)} MB)`);
            }
            // The download, its SHA-256 reckoned as it comes. It is given up where no byte comes for `stall`, and where
            // more bytes come than the release's archive has, before they are written.
            set({ phase: "downloading", version: r.version, got: 0, of: size });
            const stop = new AbortController();
            let idle;
            const wake = () => { clearTimeout(idle); idle = setTimeout(() => stop.abort(new Error(`no byte of the download came for ${stall / 1000} s`)), stall); };
            wake();
            const hash = crypto.createHash("sha256");
            let got = 0, told = 0;
            try {
                const res = await fetch(url, { headers: { "user-agent": "Keyhole" }, redirect: "follow", signal: stop.signal });
                if (!res.ok || !res.body) throw new Error(`the download was answered ${res.status}`);
                const out = fs.openSync(file, "w");
                try {
                    for await (const chunk of res.body) {
                        wake();
                        if (got + chunk.length > size) throw new Error(`the download is longer than the release's ${ARCHIVE} (${size} bytes): nothing was unpacked`);
                        hash.update(chunk);
                        fs.writeSync(out, chunk);
                        got += chunk.length;
                        if (Date.now() - told > 250) { told = Date.now(); set({ phase: "downloading", version: r.version, got, of: size }); }
                    }
                } finally {
                    fs.closeSync(out);
                }
            } finally {
                clearTimeout(idle);
                stop.abort(); // a body given up is closed
            }
            set({ phase: "checking", version: r.version, got, of: size });
            const sha = hash.digest("hex");
            if (got !== size || sha !== given) throw new Error(`the download is not the release's ${ARCHIVE} (its SHA-256 ${sha.slice(0, 12)}…, ${got} bytes; the release's ${given.slice(0, 12)}…, ${size}): nothing was unpacked`);
            // Every name in the archive under its one top folder, and none that climbs out of it.
            const listing = await run(tar, ["-t", "-f", file]);
            if (!listing.ok) throw new Error(`tar could not read the ${ARCHIVE}: ${listing.err.trim().split("\n")[0]}`);
            const names = listing.out.split(/\r?\n/).filter(Boolean);
            if (!names.length || names.some(n => !(n === top + "/" || n.startsWith(top + "/")) || n.split(/[\\/]/).includes("..") || n.includes(":"))) throw new Error(`the ${ARCHIVE} does not hold one folder ${top} alone`);
            set({ phase: "unpacking", version: r.version });
            fs.rmSync(at.part, { recursive: true, force: true }); // what an earlier try left
            fs.mkdirSync(at.part, { recursive: true });
            const unpacked = await run(tar, ["-x", "-f", file, "-C", at.part]);
            if (!unpacked.ok) throw new Error(`tar could not unpack the ${ARCHIVE}: ${unpacked.err.trim().split("\n")[0]}`);
            if (!whole(path.join(at.part, top))) throw new Error(`the ${ARCHIVE} does not hold Keyhole: no ${PROGRAM} to run or no ${path.join("app", "main.mjs")} in it`);
            fs.rmSync(at.staged, { recursive: true, force: true }); // a copy of that version that was not whole
            fs.renameSync(path.join(at.part, top), at.staged);
            set({ phase: "ready", version: r.version });
        } finally {
            fs.rmSync(file, { force: true });
            fs.rmSync(at.part, { recursive: true, force: true });
            try { fs.rmdirSync(at.dir); } catch {} // where nothing is left in it
        }
    }
}
