// The files the catalog lists as made on this PC (catalog.mjs: `made`, `from`, `recipe`). The engine makes each one from
// its source (`keyhole-engine make RECIPE IN OUT`), byte for byte as llama.cpp's llama-quantize made it on the project's
// PC (results/made-files.md); it writes NAME.part, which takes the file's name once its SHA-256 is the catalog's. A shard
// of the made file whose bytes the source has too (the 4-bit-experts file's second part is the 8-bit file's own) is a
// hard link to the source's, not written again. The engine must not serve meanwhile, and the rig is held, as for
// writing a file anew: making one reads its source whole and keeps every CPU thread busy for minutes.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { take } from "../engine/rig.mjs";
import { watched } from "../engine/serve.mjs";
import { ITEMS, where } from "./catalog.mjs";
import { free, present } from "./download.mjs";
import { sha256 } from "./hash.mjs";

const MARGIN = 2e9; // bytes left free beyond the file made, as for a download
const refuse = (status, words) => Object.assign(new Error(words), { status });
const UNDER_WAY = ["waiting", "making", "checking"];

/** Making files: `folder()` the models' folder, `root` Keyhole's (for the rig), `engine` the engine's command ([the exe],
 *  or a stand-in's [node, script]), `running()` whether the engine serves now, `done(id)` hears of a file made, `kept(file,
 *  sha256)` of the SHA-256 of a file made (download.mjs keeps it, so that the file is not read again for its release),
 *  `older(id)` whether the file here is an earlier release (download.mjs): a file is not made from one. */
export function maker({ folder, root, engine, tell, running, done = () => {}, say = () => {}, kept = () => {}, older = () => false, catalog = ITEMS }) {
    let job = null, under = Promise.resolve(); // job: { id, state, got, of, since, error, abort }; under: its run's end
    const busy = () => !!job && UNDER_WAY.includes(job.state);
    const view = () => job && { id: job.id, state: job.state, got: job.got, of: job.of, since: job.since, error: job.error };
    const find = id => catalog.find(i => i.id === id);
    const at = (item, shard) => path.join(where(folder(), item), shard.name);

    /** Begins making a file: refused while one is being made, while the engine serves, without its whole source, or
     *  where the drive lacks the room; and where it is here already, unless `again` (it was made from an earlier
     *  release of its source: the file made takes its name over it). What follows is told to the page; resolves at the
     *  make's end, however it ends. */
    function start(id, { again = false } = {}) {
        const item = find(id), from = item && find(item.from);
        if (!item?.recipe || !from) throw refuse(400, "no such file to make");
        if (busy()) throw refuse(409, `${job.id} is being made: one file at a time`);
        if (running()) throw refuse(409, "the engine is running: stop it first");
        if (!from.shards.every(s => present(folder(), from, s))) throw refuse(409, `${item.id} is made from ${from.id}: download that first`);
        if (older(from.id)) throw refuse(409, `${item.id} is made from ${from.id}, and the one here is an earlier release: update it first`);
        if (!again && item.shards.every(s => present(folder(), item, s))) throw refuse(409, `${item.id} is here already`);
        // The engine writes the first shard; each other one is the source's shard with the same bytes, linked.
        const [first, ...rest] = item.shards, twins = rest.map(s => from.shards.find(o => o.sha256 && o.sha256 === s.sha256));
        if (twins.some(t => !t)) throw refuse(500, `${item.id}: a part of it is neither written by the engine nor found in ${from.id}`);
        const want = first.size + MARGIN, has = free(where(folder(), item));
        if (has < want) throw refuse(507, `${item.id} needs ${(first.size / 1e9).toFixed(1)} GB on the drive and 2 GB to spare; the drive has ${(has / 1e9).toFixed(1)} GB free`);
        const abort = new AbortController();
        job = { id, state: "waiting", got: 0, of: 0, since: Date.now(), error: "", abort };
        tell();
        under = run(item, from, first, rest.map((s, i) => [s, twins[i]]), abort);
        return under;
    }

    /** The engine's make, its file checked and named, then the linked shards. */
    async function run(item, from, first, links, abort) {
        let rig = null;
        const target = at(item, first), part = target + ".part";
        try {
            rig = await take(root, { signal: abort.signal });
            if (!rig) throw new Error("stopped");
            fs.mkdirSync(path.dirname(target), { recursive: true });
            fs.rmSync(part, { force: true });
            Object.assign(job, { state: "making", got: 0, of: 0, since: Date.now() });
            tell();
            await make(item.recipe, at(from, from.shards[0]), part, abort.signal, rig);
            Object.assign(job, { state: "checking", got: 0, of: first.size });
            tell();
            let last = 0;
            const hash = await sha256(part, { signal: abort.signal, progress: n => { job.got = n; if (Date.now() - last > 500) { last = Date.now(); tell(); } } });
            if (hash !== first.sha256) throw new Error(`the file made is not the bytes expected (its SHA-256 differs), so it was deleted: the engine's make of ${item.recipe} did not match this PC's source`);
            fs.renameSync(part, target);
            kept(target, hash);
            for (const [shard, twin] of links) {
                const to = at(item, shard);
                if (present(folder(), item, shard)) continue;
                try { fs.linkSync(at(from, twin), to); } catch {
                    // A folder on a drive without hard links: a copy, where the drive has the room.
                    if (free(path.dirname(to)) < shard.size + MARGIN) throw new Error(`${shard.name} could not be linked to ${twin.name}, and the drive has no room for a copy of ${(shard.size / 1e9).toFixed(1)} GB`);
                    await fs.promises.copyFile(at(from, twin), to);
                }
            }
            say(`models: ${item.id} made in ${((Date.now() - job.since) / 1000).toFixed(0)} s`);
            job = { id: item.id, state: "done", got: 0, of: 0, since: Date.now(), error: "" };
            done(item.id);
        } catch (e) {
            fs.rmSync(part, { force: true });
            job = { id: item.id, state: "error", got: 0, of: 0, since: Date.now(), error: abort.signal.aborted ? "stopped: nothing of it was kept" : e.message };
            say(`models: the make of ${item.id} ${abort.signal.aborted ? "was stopped" : `failed: ${e.message}`}`);
        } finally {
            rig?.release();
            tell();
        }
    }

    /** The engine's command, its progress read from its lines ("[i/n] name"), ended if the make is stopped. Resolves when
     *  it has ended well; otherwise rejects with its last line of errors. A make uses no GPU, so it is ended at once,
     *  with no stop file; its watcher (engine/watch.mjs) ends it if this process is gone, and frees the rig held for it
     *  (`rig`), so that it never runs on alone on every CPU thread beside the next start's engine. */
    function make(recipe, input, output, signal, rig) {
        return new Promise((resolve, reject) => {
            const child = spawn(engine[0], [...engine.slice(1), "make", recipe, input, output], { cwd: root, windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });
            watched(child, "", rig);
            let err = "", out = "", last = 0;
            const stop = () => child.kill();
            signal.addEventListener("abort", stop, { once: true });
            child.stdout.setEncoding("utf8").on("data", chunk => {
                out = (out + chunk).slice(-4096);
                const seen = [...out.matchAll(/^\[(\d+)\/(\d+)\]/gm)].at(-1);
                if (seen) [job.got, job.of] = [+seen[1], +seen[2]];
                if (Date.now() - last > 500) { last = Date.now(); tell(); }
            });
            child.stderr.setEncoding("utf8").on("data", chunk => (err = (err + chunk).slice(-4096)));
            child.on("error", e => { signal.removeEventListener("abort", stop); reject(new Error(`the engine could not be started (${e.code ?? e.message})`)); });
            child.on("close", code => {
                signal.removeEventListener("abort", stop);
                if (code === 0) resolve();
                else reject(new Error(signal.aborted ? "stopped" : err.trim().split(/\r?\n/).at(-1) || `the engine's make ended with status ${code}`));
            });
        });
    }

    /** Stops a make under way (its engine ended, its .part deleted, the rig freed); resolves once that is done. */
    const stop = () => { job?.abort?.abort(); return under; };
    /** Whether a make under way reads or writes the file `id`: such a file is not deleted meanwhile. */
    const uses = id => busy() && (job.id === id || find(job.id)?.from === id);
    return { view, start, stop, busy, uses };
}
