// The models' downloads, from their repositories at pinned revisions (catalog.mjs). A shard comes into NAME.part, which
// a pause keeps: the next start goes on from its end (an HTTP range); a cancel deletes what came. A shard whole is
// checked by its SHA-256 before it takes its name: one that differs is deleted, never used. A shard already there at its
// right size is left alone, and one whose bytes another file of the catalog already has here (the same SHA-256: two
// files' second parts that are one n-gram table) is made a hard link to it, not fetched again, whichever of the two
// came first; where the link cannot be made (the other is on another drive), it is fetched. The view says which shards
// here are one file under two names, and whose, so that the page does not count their bytes twice or promise that a
// delete frees them. One file downloads at a time: a file asked for meanwhile waits its turn, queued, in the order asked,
// so that a part two files share comes once. A download is refused at once where the drive lacks room for what is still
// to come of it and of the downloads before it, with 2 GB to spare. Besides: a file's shards checked against their SHA-256 on demand, and a file deleted.
// A file here whose shard has earlier releases at its size (catalog.mjs, `older`) is read once, in the background and
// only while no engine runs, to learn which release it is; the SHA-256 read are kept in `sums` by each file's path, size
// and time of writing, so that a file is read once, not at every start. An earlier release is updated by its download,
// which comes into NAME.part as any other and takes the file's name over it once checked (refused while an engine
// runs, as it may read the file). These requests are made only when the person asks for a file; the app's only other
// requests of its own are the check for a newer release of Keyhole and its update (host/updates.mjs,
// host/update-install.mjs).
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import https from "node:https";
import path from "node:path";
import { pipeline } from "node:stream/promises";
import { ITEMS, url, where } from "./catalog.mjs";
import { sha256 } from "./hash.mjs";

const MARGIN = 2e9; // bytes left free on the drive beyond a file's: for Windows and the rest
const STALL = 60_000; // how long a download's connection may carry no byte before it is given up
/** The bytes free on the drive of `dir`, or of its nearest folder that is there (a model's folder comes with its first
 *  download); Infinity where none can be read. */
export const free = dir => {
    for (let d = path.resolve(dir); ; d = path.dirname(d)) {
        try { const s = fs.statfsSync(d); return s.bavail * s.bsize; } catch {}
        if (path.dirname(d) === d) return Infinity;
    }
};
const size = file => fs.statSync(file, { throwIfNoEntry: false })?.size;
const refuse = (status, words) => Object.assign(new Error(words), { status });
const gb = n => `${(n / 1e9).toFixed(1)} GB`;
/** Whether an item's shard is here, in the models' folder `models`: at its size, or for a file made on this PC at any
 *  size (a tool of another version may have made it). */
export const present = (models, item, shard) => {
    const n = size(path.join(where(models, item), shard.name));
    return item.made ? n != null : n === shard.size;
};
/** A GET by node:http(s), its redirects followed, answered as fetch answers where a download reads it: `ok`, `status`,
 *  the headers (an object, by lower-case name) and the body, read as it comes. Not Node's fetch: on the project's PC its body came from Hugging Face's CDN at
 *  0.8 MB/s, whatever the request's headers, where this took 15.2 MB/s and curl 15.0 (a ranged request of 60 MB,
 *  2026-12-08). A connection that carries no byte for `stall` ms, before the answer or in its body, is ended with an
 *  error that says so: a server that stops sending does not hold a download for good. */
export function httpGet(url, { headers = {}, signal, stall = STALL } = {}, hops = 0) {
    return new Promise((resolve, reject) => {
        let answer = null;
        const req = (url.startsWith("https:") ? https : http).get(url, { headers: { "user-agent": "keyhole", ...headers }, signal, timeout: stall }, res => {
            answer = res;
            const status = res.statusCode ?? 0, to = res.headers.location;
            if (status >= 300 && status < 400 && to && hops < 8) {
                res.resume();
                return resolve(httpGet(new URL(to, url).href, { headers, signal, stall }, hops + 1));
            }
            resolve({ ok: status >= 200 && status < 300, status, headers: res.headers, body: res });
        });
        req.on("timeout", () => {
            const e = new Error(`no byte came for ${stall / 1000} s: start it again to go on from there`);
            answer?.destroy(e); // the body's reader is given this error, not "aborted"
            req.destroy(e);
        });
        req.on("error", reject);
    });
}
// A shard's .part is written by one downloader at a time: the app and `keyhole-cli pull` may run at once, each with its
// own downloads, and two that wrote one part made it larger than the shard (a start then deleted it, hours of download
// after a message that promised to go on from there). Its lock is NAME.part.lock, made only where no file has the name
// (`wx`), holding the process's id; the holder renews its time every BEAT ms. One whose process has ended, or that has
// not been renewed for STALE ms (a process ended hard, its id since given to another), is no one's, and is taken over.
const BEAT = 10_000, STALE = 60_000;
const alive = pid => { try { process.kill(pid, 0); return true; } catch (e) { return e.code === "EPERM"; } };
/** The process that holds a part's lock now, by its id; 0 where none does, -1 where its lock is being made this moment
 *  (made, its id not yet in it). */
export function holder(part) {
    let text, at;
    try { [text, at] = [fs.readFileSync(part + ".lock", "utf8"), fs.statSync(part + ".lock").mtimeMs]; } catch { return 0; }
    const pid = parseInt(text, 10);
    if (!(pid > 0)) return Date.now() - at < 5000 ? -1 : 0;
    return Date.now() - at < STALE && alive(pid) ? pid : 0;
}
/** Words for a part that another downloader holds. */
const held = (name, pid) => `${name} is being downloaded by another of Keyhole's programs, the app or keyhole-cli${pid > 0 ? ` (process ${pid})` : ""}: wait for it to end, or stop it there`;
/** Takes a part's lock, or refuses with who holds it; gives what lets it go. */
function hold(part, name) {
    const lock = part + ".lock", mark = `${process.pid} ${crypto.randomBytes(6).toString("hex")}`;
    for (let tries = 0; ; tries++) {
        try { fs.writeFileSync(lock, mark, { flag: "wx" }); break; } catch (e) {
            if (e.code !== "EEXIST") throw e;
            const pid = holder(part);
            if (pid) throw new Error(held(name, pid));
            if (tries === 3) throw new Error(`${name}'s lock (${path.basename(lock)}) could not be taken: start it again`);
            fs.rmSync(lock, { force: true }); // no one's: its process has ended
        }
    }
    const beat = setInterval(() => { try { const now = new Date(); fs.utimesSync(lock, now, now); } catch {} }, BEAT);
    beat.unref();
    return () => {
        clearInterval(beat);
        try { if (fs.readFileSync(lock, "utf8") === mark) fs.rmSync(lock, { force: true }); } catch {}
    };
}

/** The states of a job that is under way, and of a download that waits its turn. */
const UNDER_WAY = ["starting", "downloading", "checking"];

/** The downloads of the app: `folder()` is the models' folder now, `tell()` asks the page to be told (at most twice a
 *  second while bytes come), `done(id, { updated })` hears of a file whose shards are all there (`updated`: it replaced
 *  an earlier release). `get` fetches and `catalog` is what can be downloaded (httpGet and ITEMS, or the checks'
 *  stand-ins). `running()`: whether the engine runs (no delete, update or reading of a file for its release then).
 *  `sums`: the file the SHA-256 read are kept in (none: they are kept while the app runs). */
export function downloads({ folder, tell, done = () => {}, say = () => {}, get = httpGet, catalog = ITEMS, running = () => false, sums = null }) {
    const jobs = new Map(); // an item's id: { kind, state, file, got, of, rate, error, abort }
    const queue = []; // the ids of the downloads that wait their turn, in the order asked
    let told = 0;
    const soon = (force = false) => { if (force || Date.now() - told > 500) { told = Date.now(); tell(); } };
    const at = (item, shard) => path.join(where(folder(), item), shard.name);
    const here = (item, shard) => present(folder(), item, shard);
    const find = id => { const item = catalog.find(i => i.id === id); if (!item) throw refuse(400, "no such file"); return item; };
    const underWay = j => !!j && UNDER_WAY.includes(j.state);
    /** The download under way, if one is: its item's id. */
    const current = () => [...jobs].find(([, j]) => j.kind === "download" && underWay(j))?.[0];

    // The SHA-256 read of files here, by path, each with the file's size and time of writing then: a file written since
    // is read again.
    let kept = {}, reading = null;
    try { if (sums) kept = JSON.parse(fs.readFileSync(sums, "utf8")); } catch {}
    const stamp = file => { const s = fs.statSync(file, { throwIfNoEntry: false }); return s ? `${s.size} ${s.mtimeMs}` : null; };
    const known = file => (kept[file] && kept[file].stamp === stamp(file) ? kept[file].sha256 : undefined);
    /** Keeps a file's SHA-256, read or checked, with the file's size and time of writing now. */
    function keep(file, sha) {
        kept[file] = { stamp: stamp(file), sha256: sha };
        if (!sums) return;
        try { fs.mkdirSync(path.dirname(sums), { recursive: true }); fs.writeFileSync(sums + ".new", JSON.stringify(kept, null, 1)); fs.renameSync(sums + ".new", sums); } catch {}
    }
    /** Whether a shard here is an earlier release of the catalog's (its SHA-256 among the shard's `older`): undefined
     *  while that is not known, false where the shard has no earlier release or is not here. */
    const olderShard = (item, shard) => {
        if (!shard.older || !here(item, shard)) return false;
        const sha = known(at(item, shard));
        return sha === undefined ? undefined : shard.older.includes(sha);
    };
    const older = item => item.shards.some(s => olderShard(item, s) === true);
    /** Reads the SHA-256 of one shard here whose release is not known, while no engine runs and no other is read. */
    function learn() {
        if (reading || running()) return;
        for (const item of catalog) for (const s of item.shards) {
            if (olderShard(item, s) !== undefined) continue;
            const file = (reading = at(item, s));
            sha256(file).then(sha => keep(file, sha), () => {}).finally(() => { reading = null; soon(true); });
            return;
        }
    }

    /** Refuses what would write or delete an item's parts while another downloader holds one of them (`hold`). */
    function aloof(item) {
        for (const s of item.shards) {
            const pid = holder(at(item, s) + ".part");
            if (pid) throw refuse(409, held(s.name, pid));
        }
    }

    /** What the page shows: each item, whether its shards are here and whether one is an earlier release, how much of
     *  them came, and its job's state (a queued download with its place in the queue). A shard here that is one file with
     *  other items' shards (a hard link) names them (`with`); one not here whose bytes another item has here, which a
     *  download links to, names that item (`link`). */
    function view() {
        learn();
        return catalog.map(item => {
            const job = jobs.get(item.id), shards = item.shards.map(s => {
                const there = here(item, s);
                return { name: s.name, size: s.size, here: there, older: olderShard(item, s) === true, part: size(at(item, s) + ".part") ?? 0,
                    with: there ? sharedWith(item, s) : [], link: there ? "" : twinOf(s)?.item.id ?? "" };
            });
            const whole = s => s.here && !s.older; // an earlier release comes again, as a shard not here does
            return { id: item.id, folder: where(folder(), item), here: shards.every(s => s.here), older: shards.some(s => s.older), size: item.shards.reduce((n, s) => n + s.size, 0),
                got: shards.reduce((n, s) => n + (whole(s) ? s.size : s.part), 0), part: shards.reduce((n, s) => n + (whole(s) ? 0 : s.part), 0), shards,
                job: job && { state: job.state, file: job.file, got: job.got, of: job.of, rate: job.rate, error: job.error, bad: job.bad, place: job.state === "queued" ? queue.indexOf(item.id) + 1 : 0 } };
        });
    }

    /** Another item's shard here with these bytes, by the catalog's hash, at its full size: the shard to link to, with its
     *  item (`twinOf`), or its file (`twin`). */
    const twinOf = shard => {
        for (const other of catalog) for (const s of other.shards) if (s.sha256 && s.sha256 === shard.sha256 && s !== shard && size(at(other, s)) === s.size) return { item: other, shard: s };
        return null;
    };
    const twin = shard => { const t = twinOf(shard); return t && at(t.item, t.shard); };
    /** A file's identity on its drive (the volume and the file's number there): two names that are one file, a hard link,
     *  have the same. */
    const ident = file => { const s = fs.statSync(file, { bigint: true, throwIfNoEntry: false }); return s ? `${s.dev}:${s.ino}` : null; };
    /** The other items whose shard of the same bytes is this shard's file itself, by their ids: a delete of either name
     *  frees nothing of it while the other is there. A copy of the same bytes is a file of its own, and is not named. */
    const sharedWith = (item, shard) => {
        const others = shard.sha256 ? catalog.flatMap(o => (o === item ? [] : o.shards.filter(s => s.sha256 === shard.sha256).map(s => ({ o, s })))) : [];
        const mine = others.length ? ident(at(item, shard)) : null;
        return mine ? others.filter(({ o, s }) => ident(at(o, s)) === mine).map(({ o }) => o.id) : [];
    };
    /** A shard whose download is done: here, and not an earlier release. */
    const fine = (item, shard) => here(item, shard) && !olderShard(item, shard);
    /** What is still to come of an item: each shard that is not here (or is an earlier release), has no twin here and
     *  none coming in a download before it (`before`, those items), less what of it came already. */
    const owed = (item, before = []) => item.shards.reduce((n, s) => {
        if (fine(item, s) || twin(s) || before.some(b => b.shards.some(o => o.sha256 === s.sha256 && !fine(b, o)))) return n;
        return n + s.size - Math.min(size(at(item, s) + ".part") ?? 0, s.size);
    }, 0);
    /** Refuses a download the drive has no room for: what is still to come of it and of the downloads before it, and 2 GB
     *  to spare. */
    function room(item, before) {
        const want = before.reduce((n, b, i) => n + owed(b, before.slice(0, i)), 0) + owed(item, before), has = free(where(folder(), item));
        if (has < want + MARGIN) {
            throw refuse(507, `${item.id} needs ${gb(want)} more on the drive${before.length ? ", with the downloads before it," : ""} and 2 GB to spare; the drive has ${gb(has)} free`);
        }
    }

    /** One shard: linked to its twin where there is one, else into its .part from where that ends, then checked, then
     *  named (over an earlier release of it, where that is here). */
    async function fetchShard(job, item, shard) {
        const dir = where(folder(), item), target = at(item, shard), part = target + ".part";
        if (fine(item, shard)) return;
        fs.mkdirSync(dir, { recursive: true });
        const same = twin(shard);
        if (same && !here(item, shard)) {
            try { fs.linkSync(same, target); say(`models: ${shard.name} linked to the same bytes already here`); return; } catch {} // another drive: fetched
        }
        const release = hold(part, shard.name);
        try {
            await into(job, item, shard, part);
            Object.assign(job, { state: "checking", file: shard.name, got: 0, of: shard.size, rate: 0 });
            soon(true);
            const hash = await sha256(part, { signal: job.abort.signal, progress: n => { job.got = n; soon(); } });
            if (hash !== shard.sha256) {
                fs.rmSync(part, { force: true });
                throw new Error(`${shard.name} is not the file expected (its SHA-256 differs), so it was deleted: start the download again`);
            }
            try { fs.renameSync(part, target); } catch (e) {
                throw new Error(`${shard.name} came whole, but could not take its name (${e.code ?? e.message}): stop whatever reads it, then start it again`);
            }
            keep(target, hash);
        } finally {
            release();
        }
    }
    /** A shard's bytes into its .part, from where the part ends, until the part is the shard's size. The file's writes
     *  and the server's bytes go through one pipeline, so that an error of either (a drive that is full, a drive gone in
     *  the middle, a file larger than a FAT32 drive takes; a server that stops) ends the download with its words, and
     *  what came stays for the next start. */
    async function into(job, item, shard, part) {
        let have = size(part) ?? 0;
        if (have > shard.size) { fs.rmSync(part, { force: true }); have = 0; } // none of Keyhole's downloads writes past a shard's end: another program's
        const dir = path.dirname(part);
        if (free(dir) < shard.size - have + MARGIN) throw new Error(`${dir} has ${(free(dir) / 1e9).toFixed(1)} GB free; ${shard.name} needs ${((shard.size - have) / 1e9).toFixed(1)} GB more and 2 GB to spare`);
        Object.assign(job, { state: "downloading", file: shard.name, got: have, of: shard.size, rate: 0 });
        soon(true);
        if (have < shard.size) {
            const res = await get(url(item, shard), { headers: have ? { range: `bytes=${have}-` } : {}, signal: job.abort.signal });
            if (!res.ok) throw new Error(`the server answered ${res.status} for ${shard.name}`);
            if (have && res.status !== 206) have = 0; // the server sent the whole file: it is written from its start
            else if (have && !String(res.headers?.["content-range"] ?? "").startsWith(`bytes ${have}-`)) {
                // A part of the file from another byte than the one asked for: none of it is written, and the part is
                // deleted, so that the next start asks for the file whole.
                res.body?.destroy?.();
                fs.rmSync(part, { force: true });
                throw new Error(`the server sent ${shard.name} from another byte than the one asked for, so what had come was deleted: start it again`);
            }
            const out = fs.createWriteStream(part, { flags: have ? "a" : "w" });
            let mark = { at: Date.now(), got: have };
            job.got = have;
            const counted = async function* (body) {
                for await (const piece of body) {
                    // A server that sends more than the shard has: nothing past its size is written.
                    if (job.got + piece.length > shard.size) throw new Error(`the server sent more than ${shard.name}'s ${shard.size} bytes: start it again`);
                    job.got += piece.length;
                    const now = Date.now();
                    if (now - mark.at >= 1000) { job.rate = ((job.got - mark.got) * 1000) / (now - mark.at); mark = { at: now, got: job.got }; soon(); }
                    yield piece;
                }
            };
            try {
                await pipeline(res.body, counted, out);
            } catch (e) {
                // The drive's failure is the file's own call's (open, write); the server's and a pause's are said as they are.
                if (job.abort.signal.aborted || !["open", "write", "writev", "close", "fsync"].includes(e?.syscall)) throw e;
                const big = have + out.bytesWritten >= 2 ** 32 ? " A drive formatted FAT32 takes no file of 4 GB or more." : "";
                throw new Error(`${shard.name} could not be written to the drive (${e.code ?? e.message}): what came of it is kept, and a start again goes on from there once the drive has room.${big}`);
            } finally {
                if (!out.closed) await new Promise(resolve => out.once("close", resolve));
            }
        }
        const came = size(part) ?? 0;
        if (came > shard.size) { // past the shard's end: written by another program while this one wrote
            fs.rmSync(part, { force: true });
            throw new Error(`${shard.name} came to more bytes than it has, so what came was deleted: start it again`);
        }
        if (came !== shard.size) throw new Error(`${shard.name} came to ${came} bytes of ${shard.size}: start it again to go on from there`);
    }

    /** Runs `work` as the item's job of `kind` (a download or a check): its state told as it goes, its end said in the
     *  host's log. A download's end, however it ends, lets the next queued one begin. */
    async function job(id, kind, what, work) {
        const item = find(id);
        if (underWay(jobs.get(id))) return;
        const j = { kind, state: "starting", file: "", got: 0, of: 0, rate: 0, error: "", abort: new AbortController() };
        jobs.set(id, j);
        soon(true);
        const t0 = Date.now();
        try {
            await work(j, item);
            if (!j.bad) jobs.delete(id);
            else Object.assign(j, { state: "error", error: `${j.bad.join(", ")} differ${j.bad.length === 1 ? "s" : ""} from the SHA-256 expected: delete the file and ${item.made ? "make" : "download"} it again` });
            say(`models: ${what} of ${item.id} done after ${((Date.now() - t0) / 1000).toFixed(0)} s`);
            if (!j.bad) done(id, { updated: !!j.updated });
        } catch (e) {
            if (j.abort.signal.aborted) Object.assign(j, { state: j.cancelled ? "cancelled" : "paused", rate: 0 });
            else Object.assign(j, { state: "error", error: e.cause?.message ?? e.message, rate: 0 });
            if (j.cancelled) {
                jobs.delete(id);
                try { drop(item); } catch (e) { Object.assign(j, { state: "error", error: e.message }); jobs.set(id, j); }
            }
            say(`models: ${what} of ${item.id} ${j.cancelled ? "was cancelled" : j.abort.signal.aborted ? "was paused" : "failed"}`);
        }
        soon(true);
        if (kind === "download") next();
    }
    /** The next queued download, once none is under way. */
    function next() {
        if (current()) return;
        const id = queue.shift();
        if (id) begin(id);
    }
    /** A download under way: the room for it looked at again (others may have filled the drive meanwhile), then its
     *  missing shards and its earlier releases, one after another. */
    const begin = id => job(id, "download", "a download", async (j, it) => {
        room(it, []);
        j.updated = older(it);
        if (j.updated && running()) throw new Error("the engine may read this file: stop it first, then update it");
        for (const shard of it.shards) await fetchShard(j, it, shard);
    });

    /** Downloads a file's missing shards, or its newer release over an earlier one here, or queues it while another
     *  downloads. A file made on this PC is not downloaded; one the drive has no room for is refused, and so is an
     *  update while the engine runs. */
    function start(id) {
        const item = find(id), j = jobs.get(id);
        if (item.made || item.checking || item.shards.some(s => !s.sha256)) throw refuse(409, item.made ? `${item.id} is not downloaded: it is ${item.made}` : `${item.id} is being checked on the engine: not offered yet`);
        if (j?.state === "queued" || (j?.kind === "download" && underWay(j))) return; // asked for already
        if (underWay(j)) throw refuse(409, `${item.id} is being checked: stop the check first`);
        if (older(item) && running()) throw refuse(409, "the engine may read this file: stop it first, then update it");
        aloof(item);
        const now = current(), before = [now, ...queue].filter(Boolean).map(find);
        room(item, before);
        if (!now) return begin(id);
        jobs.set(id, { kind: "download", state: "queued", file: "", got: 0, of: 0, rate: 0, error: "" });
        queue.push(id);
        say(`models: ${item.id} queued after ${before.length} download${before.length === 1 ? "" : "s"}`);
        soon(true);
    }
    /** Reads each shard that is here and compares its SHA-256 with the catalog's; one that differs is named, not deleted.
     *  An earlier release is not named: it is shown as such. */
    function check(id) {
        const item = find(id);
        if (!item.shards.some(s => s.sha256 && here(item, s))) throw refuse(409, `none of ${item.id}'s shards with a known SHA-256 is here`);
        if (jobs.get(id)?.state === "queued") throw refuse(409, `${item.id} is queued for its download`);
        return job(id, "check", "a check", async j => {
            j.bad = null;
            for (const shard of item.shards.filter(s => s.sha256 && here(item, s))) {
                Object.assign(j, { state: "checking", file: shard.name, got: 0, of: shard.size });
                soon(true);
                const sha = await sha256(at(item, shard), { signal: j.abort.signal, progress: n => { j.got = n; soon(); } });
                keep(at(item, shard), sha);
                if (sha !== shard.sha256 && !shard.older?.includes(sha)) (j.bad ??= []).push(shard.name);
            }
        });
    }
    /** Deletes a file's shards and what came of them (a shard linked from another file stays that file's). */
    function remove(id) {
        const item = find(id), j = jobs.get(id);
        if (running()) throw refuse(409, "the engine may read this file: stop it first");
        if (underWay(j) || j?.state === "queued") throw refuse(409, "pause or cancel its download first");
        aloof(item);
        jobs.delete(id);
        for (const s of item.shards) for (const f of [at(item, s), at(item, s) + ".part"]) fs.rmSync(f, { force: true });
        say(`models: ${item.id} deleted`);
        soon(true);
    }
    /** What a cancel deletes of a file: its shards' parts, and while the file is not whole, the shards that came whole
     *  (a file made on this PC keeps its shards; a shard linked from another file is only this file's name for it; an
     *  earlier release whose update is cancelled stays). */
    function drop(item) {
        aloof(item);
        const whole = item.shards.every(s => here(item, s));
        for (const s of item.shards) {
            fs.rmSync(at(item, s) + ".part", { force: true });
            if (!whole && !item.made) fs.rmSync(at(item, s), { force: true });
        }
    }
    /** Takes a queued download out of the queue: nothing of it was under way. */
    const unqueue = id => { const i = queue.indexOf(id); if (i >= 0) queue.splice(i, 1); jobs.delete(id); };
    /** A pause keeps what came, and the next start goes on from there; a queued download leaves the queue. A cancel
     *  stops a download and deletes what came of the file, the shards that came whole before it included (a queued one
     *  leaves the queue the same way); a check it only stops. */
    function pause(id) {
        const j = jobs.get(id);
        if (j?.state === "queued") { unqueue(id); say(`models: ${id} left the queue`); return soon(true); }
        j?.abort?.abort();
    }
    function cancel(id) {
        const j = jobs.get(id);
        if (underWay(j)) { j.cancelled = true; j.abort.abort(); return; }
        unqueue(id);
        const item = catalog.find(i => i.id === id);
        if (item) { drop(item); say(`models: what came of ${item.id} was deleted`); }
        soon(true);
    }
    return { view, start, check, remove, pause, cancel, keep, older: id => older(find(id)), busy: () => [...jobs.values()].some(j => underWay(j) || j.state === "queued") };
}
