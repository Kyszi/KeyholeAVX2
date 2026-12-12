// A model's large files written anew, in order, as refresh.sh does: on some drives a file reads at half the drive's
// rate after some days, and a copy written in one go reads at its full rate again (docs/setup.md, step 4, "Write the
// large file anew, in order"). Each file over 1 GB is copied with robocopy's unbuffered copy (/J) into a folder beside
// it, the copy is checked by its SHA-256 against the catalog's, and then takes the file's name. A file another of the
// catalog shares, linked (download.mjs), has its other names linked to the copy too, so that each reads the new bytes.
// The engine must not run meanwhile, and the rig is held: nothing else reads the drive.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { take } from "../engine/rig.mjs";
import { ITEMS, where } from "./catalog.mjs";
import { sha256 } from "./hash.mjs";

const MARGIN = 8e9; // bytes left free beyond the copy, as refresh.sh leaves them
const free = dir => { try { const s = fs.statfsSync(dir); return s.bavail * s.bsize; } catch { return Infinity; } };

/** Robocopy's copy of one file from `from` into `to`, unbuffered. Gives its status (0 to 7 is a success); a stop
 *  (`signal`) ends robocopy, and gives 16. */
const robocopy = (from, to, name, signal) => new Promise(resolve => {
    if (signal.aborted) return resolve(16);
    // Linux: cp, in order, in one go; its status given as robocopy's (1: copied).
    const child = process.platform === "win32" ? spawn("robocopy", [from, to, name, "/J", "/R:0", "/W:0", "/NP", "/NJH", "/NJS", "/NFL", "/NDL"], { stdio: "ignore", windowsHide: true })
        : spawn("cp", ["--sparse=never", "--", path.join(from, name), path.join(to, name)], { stdio: "ignore" });
    const stop = () => child.kill();
    signal.addEventListener("abort", stop, { once: true });
    const end = status => { signal.removeEventListener("abort", stop); resolve(status); };
    child.on("error", () => end(16));
    child.on("exit", code => end(process.platform === "win32" ? code ?? 16 : code === 0 ? 1 : 16));
});

/** Writing anew: `folder()` the models' folder, `root` Keyhole's (for the rig), `running()` whether the engine runs now;
 *  `catalog` the models and `big` the size from which a file is written anew (CATALOG and 1 GB, but in the checks). */
export function rewriter({ folder, root, tell, running, say = () => {}, catalog = ITEMS, big = 1e9 }) {
    let job = null; // { id, state, file, got, of, since, error }
    let ending = null; // the run under way, until it has ended (its copy deleted, the rig freed)
    // A copy that a run left when it never ended (the PC went off, the app was ended in the middle): nothing else
    // writes there, and it may hold tens of GB.
    for (const item of catalog) try { fs.rmSync(path.join(where(folder(), item), "rewrite-tmp"), { recursive: true, force: true }); } catch {}
    const view = () => job && { ...job, abort: undefined };
    /** Checks that a model's files can be written anew now, and begins; what follows is told to the page. */
    function start(id) {
        const model = catalog.find(m => m.id === id);
        if (!model) throw Object.assign(new Error("no such file"), { status: 400 });
        if (job && ["waiting", "copying", "checking"].includes(job.state)) throw Object.assign(new Error("a file is being written anew already"), { status: 409 });
        if (running()) throw Object.assign(new Error("the engine reads these files: stop it first"), { status: 409 });
        const dir = where(folder(), model), files = model.shards.filter(f => f.sha256 && f.size > big && fs.statSync(path.join(dir, f.name), { throwIfNoEntry: false })?.size === f.size);
        if (!files.length) throw Object.assign(new Error(`none of ${model.id}'s large shards with a known SHA-256 is there`), { status: 409 });
        const abort = new AbortController();
        job = { id, state: "waiting", file: "", got: 0, of: 0, since: Date.now(), error: "", abort };
        tell();
        ending = run(id, dir, files, abort).finally(() => (ending = null));
    }
    async function run(id, dir, files, abort) {
        let rig = null;
        try {
            rig = await take(root, { signal: abort.signal });
            if (!rig) throw new Error("stopped");
            for (const file of files) {
                if (abort.signal.aborted) throw new Error("stopped");
                const target = path.join(dir, file.name), tmp = path.join(dir, "rewrite-tmp"), copy = path.join(tmp, file.name);
                if (free(dir) < file.size + MARGIN) throw new Error(`${dir} has ${(free(dir) / 1e9).toFixed(1)} GB free; a copy of ${file.name} needs its ${(file.size / 1e9).toFixed(1)} GB and 8 GB to spare`);
                // The other names of the same bytes: another file's shard with this SHA-256 that is a link to this one.
                const ino = fs.statSync(target, { bigint: true }).ino;
                const others = catalog.flatMap(item => item.shards.filter(s => s !== file && s.sha256 === file.sha256).map(s => path.join(where(folder(), item), s.name)))
                    .filter(p => fs.statSync(p, { bigint: true, throwIfNoEntry: false })?.ino === ino);
                fs.mkdirSync(tmp, { recursive: true });
                fs.rmSync(copy, { force: true });
                Object.assign(job, { state: "copying", file: file.name, got: 0, of: file.size, since: Date.now() });
                tell();
                const status = await robocopy(dir, tmp, file.name, abort.signal);
                if (abort.signal.aborted) throw new Error("stopped");
                if (status >= 8 || fs.statSync(copy, { throwIfNoEntry: false })?.size !== file.size) throw new Error(`robocopy did not copy ${file.name} (its status ${status}); the file is as it was`);
                Object.assign(job, { state: "checking", got: 0, since: Date.now() });
                tell();
                let last = 0;
                const hash = await sha256(copy, { signal: abort.signal, progress: n => { job.got = n; if (Date.now() - last > 500) { last = Date.now(); tell(); } } });
                if (hash !== file.sha256) throw new Error(`the copy of ${file.name} is not the same bytes, so it was deleted; the file is as it was`);
                fs.renameSync(copy, target); // the copy takes the name; the file as it was is gone with it
                fs.rmSync(tmp, { recursive: true, force: true });
                for (const other of others) {
                    const link = other + ".relink";
                    try { fs.rmSync(link, { force: true }); fs.linkSync(target, link); fs.renameSync(link, other); } catch (e) {
                        fs.rmSync(link, { force: true });
                        say(`models: ${path.basename(other)} keeps the bytes as they were (${e.code ?? e.message}): write its own file anew`);
                    }
                }
                say(`models: ${file.name} written anew in ${((Date.now() - job.since) / 1000).toFixed(0)} s`);
            }
            job = { id, state: "done", file: "", got: 0, of: 0, since: Date.now(), error: "" };
        } catch (e) {
            for (const file of files) fs.rmSync(path.join(dir, "rewrite-tmp", file.name), { force: true });
            fs.rmSync(path.join(dir, "rewrite-tmp"), { recursive: true, force: true });
            job = { id, state: "error", file: "", got: 0, of: 0, since: Date.now(), error: abort.signal.aborted ? "stopped: the files are as they were" : e.message };
        } finally {
            rig?.release();
            tell();
        }
    }
    /** Stops a run under way: robocopy is ended, its copy deleted, the file left as it was. Resolves once the run has
     *  ended and freed the rig. */
    const stop = () => { job?.abort?.abort(); return ending ?? Promise.resolve(); };
    return { view, start, stop, busy: () => !!job && ["waiting", "copying", "checking"].includes(job.state) };
}
