// The check of the models' downloads and of the files made on this PC (app/models): `node app/tests/models.mjs`. No outside
// request: a server of its own on 127.0.0.1 stands in for the repositories, and small files of random bytes for the
// models, in a folder of their own under the system's temporary one.
import assert from "node:assert";
import { spawn, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { APP } from "../common.mjs";
import { downloads, free, httpGet } from "../models/download.mjs";
import { maker } from "../models/make.mjs";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-models-")), models = path.join(home, "models"), root = path.join(home, "keyhole");
fs.mkdirSync(path.join(root, "results", "cache"), { recursive: true }); // the rig's lock goes here: no git
const bytes = n => crypto.randomBytes(n), sha = b => crypto.createHash("sha256").update(b).digest("hex");
const ino = file => fs.statSync(file, { bigint: true }).ino; // a file's number on its volume: two names linked share it
const big = bytes(6 << 20), small = bytes(300 << 10);
// A file of two shards, and another whose second shard is the same bytes as the first file's (as two quantizations'
// second parts are one n-gram table): that one is linked, not fetched.
const other = bytes(200 << 10);
// Two releases of one file, at one size (catalog.mjs, `older`).
const newer = bytes(500 << 10), earlier = bytes(500 << 10);
const catalog = [{ id: "m", folder: "A-GGUF", repo: "someone/A-GGUF", revision: "abc", shards: [{ name: "a.gguf", size: big.length, sha256: sha(big) }, { name: "mmproj-a.gguf", size: small.length, sha256: sha(small) }] },
    { id: "n", folder: "B-GGUF", repo: "someone/A-GGUF", revision: "abc", shards: [{ name: "b.gguf", size: other.length, sha256: sha(other) }, { name: "b-2.gguf", size: small.length, sha256: sha(small) }] }];

// The repository's stand-in: each file by its name, from a byte on if asked for a range; `slow` makes it send in small
// pieces with a pause between them (for a pause to come in the middle); `wrong` sends other bytes; `endless` sends more
// than the file, without end; `quiet` sends a first piece and then nothing; `skew` answers a range from the file's start.
let slow = 0, wrong = false, endless = false, quiet = false, skew = false;
const asked = [];
const server = http.createServer(async (req, res) => {
    if (req.url.includes("/hop/")) return res.writeHead(302, { location: req.url.replace("/hop/", "/") }).end();
    const name = req.url.split("/").pop(), body = { "a.gguf": big, "mmproj-a.gguf": small, "b.gguf": other, "b-2.gguf": small, "h.gguf": newer }[name];
    asked.push([name, req.headers.range ?? ""]);
    if (!body) return res.writeHead(404).end();
    const from = +(/^bytes=(\d+)-$/.exec(req.headers.range ?? "")?.[1] ?? 0), part = (wrong ? bytes(body.length) : body).subarray(from);
    if (skew && from) return res.writeHead(206, { "content-range": `bytes 0-${body.length - 1}/${body.length}`, "content-length": body.length }).end(body);
    res.writeHead(from ? 206 : 200, endless ? {} : { "content-length": part.length, ...(from && { "content-range": `bytes ${from}-${body.length - 1}/${body.length}` }) });
    if (quiet) return res.write(part.subarray(0, 1000));
    if (endless) {
        let open = true;
        res.on("close", () => (open = false));
        while (open) { res.write(bytes(64 << 10)); await sleep(1); }
        return;
    }
    for (let at = 0; at < part.length; at += 256 << 10) {
        if (!res.writable) return;
        res.write(part.subarray(at, at + (256 << 10)));
        if (slow) await sleep(slow);
    }
    res.end();
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
// The app's own GET (node:http(s), not fetch), on the stand-in: each address once through a redirect, as the hub's are.
const get = (url, options) => httpGet(url.replace(/^https:\/\/huggingface\.co\/(.*)$/, `http://127.0.0.1:${server.address().port}/hop/$1`), options);
let finished = 0;
const d = downloads({ folder: () => models, tell: () => {}, done: () => finished++, get, catalog });
const state = () => d.view()[0];
const until = async (test, what) => { for (let i = 0; i < 400; i++, await sleep(25)) if (test()) return; throw new Error("waited in vain for " + what + ": " + JSON.stringify(state())); };
const dir = path.join(models, "A-GGUF");
try {
    // 1. A download: both files come, are checked, and take their names; the address is the repository's at the revision.
    assert.deepStrictEqual([state().here, state().shards.map(f => f.here)], [false, [false, false]]);
    await d.start("m");
    assert.deepStrictEqual([state().here, finished, fs.readdirSync(dir).sort(), asked.map(([name, range]) => `${name} ${range}`)], [true, 1, ["a.gguf", "mmproj-a.gguf"], ["a.gguf ", "mmproj-a.gguf "]]);
    assert.ok(fs.readFileSync(path.join(dir, "a.gguf")).equals(big));
    // A file there at its size is left alone: a second start asks for nothing.
    asked.length = 0;
    await d.start("m");
    assert.deepStrictEqual(asked, []);
    // The second file: its own shard fetched, the shared one a hard link to the first file's (no request for it).
    await d.start("n");
    const linked = path.join(models, "B-GGUF", "b-2.gguf");
    assert.deepStrictEqual([d.view()[1].here, asked.map(([name]) => name), fs.statSync(linked).nlink, fs.readFileSync(linked).equals(small)], [true, ["b.gguf"], 2, true]);
    // The view names the part each file shares, and with whom: one file under two names, which a delete of either does
    // not free.
    assert.deepStrictEqual(d.view().map(v => v.shards.map(s => [s.with, s.link])), [[[[], ""], [["n"], ""]], [[[], ""], [["m"], ""]]]);
    // A check reads each shard against its SHA-256; one changed since is named, not deleted. A delete takes the file's
    // shards, and the first file's copy of the shared one stays.
    await d.check("n");
    assert.strictEqual(d.view()[1].job ?? null, null);
    fs.writeFileSync(path.join(models, "B-GGUF", "b.gguf"), bytes(other.length));
    await d.check("n");
    assert.deepStrictEqual([d.view()[1].job.state, d.view()[1].job.error], ["error", "b.gguf differs from the SHA-256 expected: delete the file and download it again"]);
    d.remove("n");
    assert.deepStrictEqual([fs.readdirSync(path.join(models, "B-GGUF")), fs.existsSync(path.join(dir, "mmproj-a.gguf")), d.view()[1].here], [[], true, false]);
    // Not here, the second file's shared part names the file a download would link it to.
    assert.deepStrictEqual(d.view().map(v => v.shards.map(s => [s.with, s.link])), [[[[], ""], [[], ""]], [[[], ""], [[], "m"]]]);

    // 1b. The other way round: the second file here first, whole, and then the first, whose shared part is linked to the
    // second's.
    fs.rmSync(dir, { recursive: true });
    asked.length = 0;
    await d.start("n");
    await d.start("m");
    assert.deepStrictEqual([state().here, asked.map(([name]) => name), ino(path.join(dir, "mmproj-a.gguf")) === ino(linked), fs.readFileSync(path.join(dir, "mmproj-a.gguf")).equals(small)],
        [true, ["b.gguf", "b-2.gguf", "a.gguf"], true, true]);
    // 1c. A link that cannot be made (the other file on another drive, EXDEV): the part is fetched, a file of its own, and
    // no longer named as shared.
    fs.rmSync(dir, { recursive: true });
    const linkSync = fs.linkSync;
    fs.linkSync = () => { throw Object.assign(new Error("EXDEV: cross-device link not permitted, link"), { code: "EXDEV", syscall: "link" }); };
    asked.length = 0;
    try { await d.start("m"); } finally { fs.linkSync = linkSync; }
    assert.deepStrictEqual([state().here, asked.map(([name]) => name), fs.statSync(path.join(dir, "mmproj-a.gguf")).nlink, fs.readFileSync(path.join(dir, "mmproj-a.gguf")).equals(small),
        d.view().map(v => v.shards.map(s => s.with))], [true, ["a.gguf", "mmproj-a.gguf"], 1, true, [[[], []], [[], []]]]);
    fs.rmSync(path.join(models, "B-GGUF"), { recursive: true }); // the folders as before 1b: the first file here alone
    fs.mkdirSync(path.join(models, "B-GGUF"));
    let busy = true;
    assert.throws(() => downloads({ folder: () => models, tell: () => {}, get, catalog, running: () => busy }).remove("m"), /stop it first/);
    busy = false;

    // 2. A pause in the middle keeps what came, and the next start goes on from there with a range.
    fs.rmSync(dir, { recursive: true });
    [slow, asked.length] = [40, 0];
    const first = d.start("m");
    await until(() => state().job?.got > 1 << 20, "a part of the file");
    d.pause("m");
    await first;
    const kept = fs.statSync(path.join(dir, "a.gguf.part")).size;
    assert.deepStrictEqual([state().job.state, kept > 0 && kept < big.length], ["paused", true]);
    slow = 0;
    await d.start("m");
    assert.deepStrictEqual([state().here, asked[1], fs.readFileSync(path.join(dir, "a.gguf")).equals(big)], [true, ["a.gguf", `bytes=${kept}-`], true]);

    // 2b. A resume answered from another byte than the one asked for: nothing of it is written, the part is deleted, and
    // the next start fetches the file whole.
    fs.rmSync(dir, { recursive: true });
    slow = 40;
    const cut2 = d.start("m");
    await until(() => state().job?.got > 1 << 20, "a part of the file");
    d.pause("m");
    await cut2;
    [slow, skew, asked.length] = [0, true, 0];
    await d.start("m");
    skew = false;
    assert.deepStrictEqual([state().job.state, state().job.error, fs.existsSync(path.join(dir, "a.gguf.part"))],
        ["error", "the server sent a.gguf from another byte than the one asked for, so what had come was deleted: start it again", false]);
    await d.start("m");
    assert.deepStrictEqual([state().here, asked.at(-2), fs.readFileSync(path.join(dir, "a.gguf")).equals(big)], [true, ["a.gguf", ""], true]);

    // 3. Bytes that are not the file's: it is deleted, never named, and the state says why.
    fs.rmSync(dir, { recursive: true });
    wrong = true;
    await d.start("m");
    assert.deepStrictEqual([state().job.state, /is not the file expected \(its SHA-256 differs\), so it was deleted/.test(state().job.error), fs.readdirSync(dir)], ["error", true, []]);
    wrong = false;

    // 3b. A server that sends more than the file has, without end: the download ends with an error once it would pass the
    // file's size, and nothing past it is written. One that stops sending: the download ends with an error after its
    // limit (0.3 s here, 60 s in the app), and keeps what came for the next start.
    fs.rmSync(dir, { recursive: true });
    endless = true;
    await Promise.race([d.start("m"), sleep(10000)]);
    endless = false;
    const over = state().job;
    if (over?.state === "downloading") d.cancel("m");
    assert.deepStrictEqual([over?.state, over?.error, fs.statSync(path.join(dir, "a.gguf.part")).size <= big.length], ["error", `the server sent more than a.gguf's ${big.length} bytes: start it again`, true]);
    fs.rmSync(dir, { recursive: true });
    quiet = true;
    const hushed = downloads({ folder: () => models, tell: () => {}, get: (url, options) => get(url, { ...options, stall: 300 }), catalog });
    await Promise.race([hushed.start("m"), sleep(10000)]);
    quiet = false;
    const still = hushed.view()[0].job;
    if (still?.state === "downloading") hushed.cancel("m");
    assert.deepStrictEqual([still?.state, still?.error, fs.statSync(path.join(dir, "a.gguf.part")).size], ["error", "no byte came for 0.3 s: start it again to go on from there", 1000]);
    fs.rmSync(path.join(dir, "a.gguf.part")); // the folder as 3 left it

    // 4. A cancel in the middle deletes what came. A cancel of a file whose first shard came whole and whose second has
    // not come deletes that shard too: what came of the file is gone, not left unseen.
    slow = 40;
    const third = d.start("m");
    await until(() => state().job?.got > 1 << 20, "a part of the file");
    d.cancel("m");
    await third;
    assert.deepStrictEqual([state().job ?? null, fs.readdirSync(dir)], [null, []]);
    slow = 0;
    fs.writeFileSync(path.join(dir, "a.gguf"), big);
    assert.deepStrictEqual([state().here, state().got, state().part], [false, big.length, 0]);
    d.cancel("m");
    assert.deepStrictEqual(fs.readdirSync(dir), []);
    await d.start("m");

    // 5. One download at a time: a file asked for while another downloads is queued, and comes after it, its shared
    // shard linked to the first's, not fetched; one that leaves the queue (a pause) does not come. A download the drive
    // has no room for is refused at once, counting what is still to come of the downloads before it.
    fs.rmSync(models, { recursive: true, force: true });
    [slow, asked.length] = [20, 0];
    let one = d.start("m");
    await until(() => state().job?.state === "downloading", "the first download");
    d.start("n");
    assert.deepStrictEqual([d.view()[1].job.state, d.view()[1].job.place, d.busy()], ["queued", 1, true]);
    slow = 0;
    await one;
    await until(() => d.view()[1].here, "the queued file");
    assert.deepStrictEqual([asked.map(([name]) => name), fs.statSync(linked).nlink, d.busy()], [["a.gguf", "mmproj-a.gguf", "b.gguf"], 2, false]);
    fs.rmSync(models, { recursive: true, force: true });
    slow = 20;
    one = d.start("m");
    await until(() => state().job?.state === "downloading", "the first download");
    d.start("n");
    d.pause("n");
    assert.strictEqual(d.view()[1].job ?? null, null);
    slow = 0;
    await one;
    await sleep(100);
    assert.deepStrictEqual([state().here, d.view()[1].here, d.view()[1].job ?? null, d.busy()], [true, false, null, false]);
    const has = free(models);
    if (Number.isFinite(has) && has > 20e9) {
        const huge = id => ({ id, folder: `${id}-GGUF`, repo: "someone/X-GGUF", revision: "abc", shards: [{ name: `${id}.gguf`, size: Math.floor(has * 0.6), sha256: (id === "x" ? "1" : "2").repeat(64) }] });
        const roomy = downloads({ folder: () => models, tell: () => {}, get, catalog: [huge("x"), huge("y")] });
        const x = roomy.start("x"); // under way until the stand-in answers that it has no such file
        assert.throws(() => roomy.start("y"), e => e.status === 507 && /^y needs [\d.]+ GB more on the drive, with the downloads before it, and 2 GB to spare; the drive has [\d.]+ GB free$/.test(e.message));
        await x;
        assert.match(roomy.view()[0].job.error, /the server answered 404 for x\.gguf/);
    }

    // 5b. A write that fails in the middle (a full drive, a drive gone, a file past what a FAT32 drive takes): the download
    // ends with the drive's words, what came is kept, the process goes on, and the next start goes on from there.
    fs.rmSync(models, { recursive: true, force: true });
    const [write, writev] = [fs.write, fs.writev], full = Object.assign(new Error("ENOSPC: no space left on device, write"), { code: "ENOSPC", syscall: "write" });
    let roomLeft = 1 << 20;
    fs.write = function (fd, buffer, ...rest) { if ((roomLeft -= buffer.length) < 0) return process.nextTick(rest.at(-1), full); return write.call(fs, fd, buffer, ...rest); };
    fs.writev = function (fd, buffers, ...rest) { if ((roomLeft -= buffers.reduce((n, b) => n + b.length, 0)) < 0) return process.nextTick(rest.at(-1), full); return writev.call(fs, fd, buffers, ...rest); };
    try { await d.start("m"); } finally { [fs.write, fs.writev] = [write, writev]; }
    const filled = state().job, cameBefore = fs.statSync(path.join(dir, "a.gguf.part")).size;
    assert.deepStrictEqual([filled.state, filled.error, cameBefore > 0 && cameBefore <= 1 << 20, fs.existsSync(path.join(dir, "a.gguf.part.lock"))],
        ["error", "a.gguf could not be written to the drive (ENOSPC): what came of it is kept, and a start again goes on from there once the drive has room.", true, false]);
    asked.length = 0;
    await d.start("m");
    assert.deepStrictEqual([state().here, asked[0], fs.readFileSync(path.join(dir, "a.gguf")).equals(big)], [true, ["a.gguf", `bytes=${cameBefore}-`], true]);

    // 5c. Two downloaders of one file at once, as the app and `keyhole-cli pull` are: the second is refused while the first
    // writes the part (its lock, NAME.part.lock), and its cancel or delete takes nothing of it; the first's file comes
    // whole. A lock whose process has ended is no one's, and is taken over.
    fs.rmSync(models, { recursive: true, force: true });
    slow = 30;
    const cli = downloads({ folder: () => models, tell: () => {}, get, catalog });
    const going = d.start("m");
    await until(() => state().job?.got > 1 << 20, "a part of the file");
    const theirs = e => e.status === 409 && e.message === `a.gguf is being downloaded by another of Keyhole's programs, the app or keyhole-cli (process ${process.pid}): wait for it to end, or stop it there`;
    for (const step of ["start", "cancel", "remove"]) assert.throws(() => cli[step]("m"), theirs, step);
    slow = 0;
    await going;
    assert.deepStrictEqual([state().here, fs.readFileSync(path.join(dir, "a.gguf")).equals(big), fs.readdirSync(dir).sort()], [true, true, ["a.gguf", "mmproj-a.gguf"]]);
    fs.rmSync(dir, { recursive: true });
    fs.mkdirSync(dir, { recursive: true });
    const gonePid = spawnSync(process.execPath, ["-e", "process.stdout.write(String(process.pid))"], { encoding: "utf8" }).stdout;
    fs.writeFileSync(path.join(dir, "a.gguf.part.lock"), `${gonePid} left behind`);
    await cli.start("m");
    assert.deepStrictEqual([cli.view()[0].here, fs.readdirSync(dir).sort()], [true, ["a.gguf", "mmproj-a.gguf"]]);

    // 6. A file made on this PC: the engine (here a stand-in that writes its input backwards) writes its first shard
    // into a .part, which takes its name once its SHA-256 is the catalog's; the second shard is the source's own,
    // linked. Refused while the engine runs, and without its source; a make whose bytes are not the catalog's leaves
    // nothing; a stop ends the engine's make and leaves nothing either.
    const src = path.join(models, "S-GGUF"), made = path.join(models, "T-GGUF"), tail = bytes(150 << 10), first2 = bytes(400 << 10);
    const backwards = Buffer.from(first2).reverse();
    const script = path.join(home, "engine.mjs");
    fs.writeFileSync(script, `import fs from "node:fs";
const [, , , recipe, input, output] = process.argv;
if (process.env.MAKE_PIDS) fs.appendFileSync(process.env.MAKE_PIDS, process.pid + "\\n");
if (recipe === "slow") await new Promise(resolve => setTimeout(resolve, 60000));
const data = Buffer.from(fs.readFileSync(input)).reverse();
console.log("[1/2] first"); console.log("[2/2] second");
fs.writeFileSync(output, recipe === "wrong" ? Buffer.concat([data, Buffer.from("x")]) : data);
console.log("made 2 tensors, " + data.length + " bytes");
`);
    const makes = [{ id: "s", folder: "S-GGUF", shards: [{ name: "s-1.gguf", size: first2.length, sha256: sha(first2) }, { name: "s-2.gguf", size: tail.length, sha256: sha(tail) }] },
        ...["t", "wrong", "slow"].map(recipe => ({ id: recipe, folder: "T-GGUF", made: "made here", from: "s", recipe, shards: [{ name: `${recipe}-1.gguf`, size: backwards.length, sha256: sha(backwards) }, { name: `${recipe}-2.gguf`, size: tail.length, sha256: sha(tail) }] }))];
    let serving = true, madeOne = "";
    const mk = maker({ folder: () => models, root, engine: [process.execPath, script], tell: () => {}, running: () => serving, done: id => (madeOne = id), catalog: makes });
    assert.throws(() => mk.start("t"), /the engine is running: stop it first/);
    serving = false;
    assert.throws(() => mk.start("t"), /t is made from s: download that first/);
    fs.mkdirSync(src, { recursive: true });
    fs.writeFileSync(path.join(src, "s-1.gguf"), first2);
    fs.writeFileSync(path.join(src, "s-2.gguf"), tail);
    mk.start("t");
    assert.throws(() => mk.start("wrong"), /t is being made: one file at a time/);
    await until(() => !mk.busy(), "the file made");
    assert.deepStrictEqual([mk.view().state, madeOne, fs.readdirSync(made).sort(), fs.readFileSync(path.join(made, "t-1.gguf")).equals(backwards), ino(path.join(made, "t-2.gguf")) === ino(path.join(src, "s-2.gguf")),
        fs.existsSync(path.join(root, "results", "cache", "rig.lock"))], ["done", "t", ["t-1.gguf", "t-2.gguf"], true, true, false]);
    mk.start("wrong");
    await until(() => !mk.busy(), "the make that is not the bytes expected");
    assert.deepStrictEqual([mk.view().state, /^the file made is not the bytes expected \(its SHA-256 differs\), so it was deleted/.test(mk.view().error), fs.readdirSync(made).sort()], ["error", true, ["t-1.gguf", "t-2.gguf"]]);
    mk.start("slow");
    await until(() => mk.view().state === "making", "the slow make");
    await mk.stop();
    assert.deepStrictEqual([mk.view().state, mk.view().error, fs.readdirSync(made).sort(), fs.existsSync(path.join(root, "results", "cache", "rig.lock"))],
        ["error", "stopped: nothing of it was kept", ["t-1.gguf", "t-2.gguf"], false]);
    // The app's host gone in the middle of a make (ended hard, as by the Task Manager): the make's watcher ends the engine's
    // make, which would otherwise run on alone on every CPU thread beside the next start's engine, and frees the rig. The
    // host here is a process of its own.
    {
        const pids = path.join(home, "make-pids.txt"), runner = path.join(home, "make-host.mjs"), lock = path.join(root, "results", "cache", "rig.lock");
        fs.writeFileSync(path.join(home, "makes.json"), JSON.stringify(makes));
        fs.writeFileSync(runner, `import fs from "node:fs";
import { maker } from ${JSON.stringify(pathToFileURL(path.join(APP, "models", "make.mjs")).href)};
const [models, root, script, catalog] = process.argv.slice(2);
maker({ folder: () => models, root, engine: [process.execPath, script], tell: () => {}, running: () => false, catalog: JSON.parse(fs.readFileSync(catalog, "utf8")) }).start("slow");
setInterval(() => {}, 1000);
`);
        const env = { ...process.env, MAKE_PIDS: pids };
        delete env.KEYHOLE_RIG_HELD;
        const host = spawn(process.execPath, [runner, models, root, script, path.join(home, "makes.json")], { env, stdio: "ignore", windowsHide: true });
        const alive = pid => { try { process.kill(pid, 0); return true; } catch { return false; } };
        let engine = 0;
        try {
            for (let i = 0; i < 200 && !(engine && fs.existsSync(path.join(lock, "who"))); i++) { await sleep(50); engine = +(fs.existsSync(pids) ? fs.readFileSync(pids, "utf8").trim() : 0); }
            assert.ok(engine && alive(engine) && fs.existsSync(path.join(lock, "who")), "the make under way, the rig held");
            const killed = Date.now();
            host.kill();
            for (let i = 0; i < 200 && (alive(engine) || fs.existsSync(lock)); i++) await sleep(50);
            assert.deepStrictEqual([alive(engine), fs.existsSync(lock)], [false, false], `${(Date.now() - killed) / 1000} s after the host was ended: its make runs on, or the rig is held`);
        } finally {
            host.kill();
            if (engine && alive(engine)) process.kill(engine);
        }
    }
    // 7. An earlier release here (a shard's `older`): read once while no engine runs, its SHA-256 kept in `sums` (another
    // start of the app knows it without reading it), updated by its download over it (refused while the engine runs) and
    // told as an update; a check does not name it as bad; a file made from it is made again over its own earlier release.
    const sums = path.join(home, "sums.json"), hdir = path.join(models, "H-GGUF"), back = b => Buffer.from(b).reverse();
    const hcat = [{ id: "h", folder: "H-GGUF", repo: "someone/H-GGUF", revision: "new", shards: [{ name: "h.gguf", size: newer.length, sha256: sha(newer), older: [sha(earlier)] }] },
        { id: "hc", folder: "H-GGUF", made: "made here", from: "h", recipe: "back", shards: [{ name: "hc.gguf", size: newer.length, sha256: sha(back(newer)), older: [sha(back(earlier))] }] }];
    fs.mkdirSync(hdir, { recursive: true });
    fs.writeFileSync(path.join(hdir, "h.gguf"), earlier);
    fs.writeFileSync(path.join(hdir, "hc.gguf"), back(earlier));
    let engineOn = true;
    const updates = [];
    const h = downloads({ folder: () => models, tell: () => {}, done: (id, how) => updates.push([id, how.updated]), get, catalog: hcat, sums, running: () => engineOn });
    const hv = () => Object.fromEntries(h.view().map(i => [i.id, i.older]));
    assert.deepStrictEqual(hv(), { h: false, hc: false }); // not read while the engine runs
    engineOn = false;
    await until(() => hv().h && hv().hc, "both earlier releases known");
    assert.deepStrictEqual(Object.values(JSON.parse(fs.readFileSync(sums, "utf8"))).map(k => k.sha256).sort(), [sha(earlier), sha(back(earlier))].sort());
    const later = downloads({ folder: () => models, tell: () => {}, get, catalog: hcat, sums, running: () => true });
    assert.deepStrictEqual(Object.fromEntries(later.view().map(i => [i.id, i.older])), { h: true, hc: true });
    engineOn = true;
    assert.throws(() => h.start("h"), /the engine may read this file: stop it first, then update it/);
    engineOn = false;
    const early = maker({ folder: () => models, root, engine: [process.execPath, script], tell: () => {}, running: () => false, older: id => h.older(id), catalog: hcat });
    assert.throws(() => early.start("hc", { again: true }), /hc is made from h, and the one here is an earlier release: update it first/);
    asked.length = 0;
    await h.start("h");
    assert.deepStrictEqual([updates, asked.map(([name]) => name), fs.readFileSync(path.join(hdir, "h.gguf")).equals(newer), hv(), fs.readdirSync(hdir).sort()],
        [[["h", true]], ["h.gguf"], true, { h: false, hc: true }, ["h.gguf", "hc.gguf"]]);
    await h.check("hc");
    assert.deepStrictEqual(h.view()[1].job, undefined); // the check ended without naming the earlier release
    const hm = maker({ folder: () => models, root, engine: [process.execPath, script], tell: () => {}, running: () => false, kept: (file, sha256) => h.keep(file, sha256), catalog: hcat });
    assert.throws(() => hm.start("hc"), /hc is here already/);
    hm.start("hc", { again: true });
    await until(() => !hm.busy(), "the file made again");
    assert.deepStrictEqual([hm.view().state, fs.readFileSync(path.join(hdir, "hc.gguf")).equals(back(newer)), hv()], ["done", true, { h: false, hc: false }]);
    console.log("ok");
} finally {
    server.close();
    fs.rmSync(home, { recursive: true, force: true });
}
