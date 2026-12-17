// The check of the check for a newer release (app/host/updates.mjs), with a fake GitHub: no request leaves this PC.
// Versions compared; GitHub's answer read, and what is not a release of Keyhole's refused; one question a launch, none
// while the setting is off; a later release shown, an earlier or the same one not; a failure says nothing and changes nothing; a dismissed release
// stays dismissed, also for the next host, and a later one is shown again. Then the update in one click
// (app/host/update-install.mjs), with a release zip made here: only in a release's folder, never a git checkout; a
// download whose checksum differs refused; the release unpacked into the folder's .update, then put in place in the
// same folder at the restart, what the person keeps there untouched and a file the new release dropped moved away; a
// move that fails undone; a swap cut short finished at the next start; a second restart refused, and a waiting version
// that is no longer whole never planned; the plan flushed before the first move, one that cannot be read keeping
// everything, and Update refused while moves that could not be undone wait for the next start; the restart into the
// same path's Keyhole.exe; on the page, an edit not saved asked about before the restart. Last, where Keyhole.exe is
// built: it finishes an update cut short before it starts the host.
//
//   node app/tests/updates.mjs [--exe PATH]
//
// --exe: the Keyhole.exe to check, the build's (app/native/target/release) unless another is named; without one built,
// that last part is skipped and says so.
import assert from "node:assert";
import { spawn, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { LATEST, later, numbers, release, updateChecker } from "../host/updates.mjs";
import { installer, releaseHome, swap, tidy } from "../host/update-install.mjs";
import { store } from "../settings.mjs";
import { start } from "../host/start.mjs";
import { gitBash } from "../tools/run.mjs";
import { apply, call, empty, listen } from "../web/state.js";
import { open } from "./browser.mjs";
import { removed, scratch as scratchCopy } from "./scratch.mjs";
import { VERSION } from "../version.mjs";
import { pathToFileURL } from "node:url";
import { APP, KEYHOLE, WINDOWS } from "../common.mjs";

const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-updates-")), file = path.join(home, "updates.json");
const SHA = "ab".repeat(32);
/** GitHub's answer about a release of version `v`, as its API gives it (the fields read, and some that are not). */
const answer = (v, more = {}) => ({ tag_name: `v${v}`, name: `Keyhole ${v}`, draft: false, prerelease: false, html_url: `https://github.com/iTroy0/Keyhole/releases/tag/v${v}`, body: `## ${v}\n\n- **Faster.**`,
    assets: [{ name: "notes.txt", browser_download_url: `https://github.com/iTroy0/Keyhole/releases/download/v${v}/notes.txt`, size: 10, digest: `sha256:${SHA}` },
        { name: `Keyhole-${v}-windows-x64.zip`, browser_download_url: `https://github.com/iTroy0/Keyhole/releases/download/v${v}/Keyhole-${v}-windows-x64.zip`, size: 123456, digest: `sha256:${SHA}` }], ...more });

checks: try {
    // 1. Versions: three numbers, a tag's "v" allowed; later by the first number that differs.
    assert.deepStrictEqual([numbers("0.1.7"), numbers("v1.20.3"), numbers("1.2"), numbers("1.2.3-beta"), numbers(null)], [[0, 1, 7], [1, 20, 3], null, null, null]);
    assert.deepStrictEqual([later("0.1.7", "0.1.6"), later("0.2.0", "0.1.10"), later("0.1.10", "0.1.9"), later("0.1.6", "0.1.6"), later("0.1.5", "0.1.6"), later("x", "0.1.6")], [true, true, true, false, false, false]);

    // 2. GitHub's answer read: the version, notes, page and the Windows zip with its SHA-256. Not a release of
    // Keyhole's (another repository's page, a draft, a pre-release, a tag that is no version): none. A zip elsewhere
    // than the repository's downloads is no zip; one without a digest has no SHA-256.
    assert.deepStrictEqual(release(answer("0.1.7")), { version: "0.1.7", notes: "## 0.1.7\n\n- **Faster.**", page: "https://github.com/iTroy0/Keyhole/releases/tag/v0.1.7",
        zip: { name: "Keyhole-0.1.7-windows-x64.zip", url: "https://github.com/iTroy0/Keyhole/releases/download/v0.1.7/Keyhole-0.1.7-windows-x64.zip", size: 123456, sha: SHA } });
    for (const bad of [{ html_url: "https://github.com/someone/Keyhole/releases/tag/v0.1.7" }, { html_url: "https://example.com/" }, { draft: true }, { prerelease: true }, { tag_name: "latest" }]) assert.strictEqual(release(answer("0.1.7", bad)), null, JSON.stringify(bad));
    assert.strictEqual(release(answer("0.1.7", { assets: [{ ...answer("0.1.7").assets[1], browser_download_url: "https://example.com/Keyhole-0.1.7-windows-x64.zip" }] })).zip, null);
    assert.strictEqual(release(answer("0.1.7", { assets: [{ ...answer("0.1.7").assets[1], digest: null }] })).zip.sha, "");
    assert.strictEqual(release(answer("0.1.7", { body: "x".repeat(30000) })).notes.length, 20000); // the notes, at most 20,000 characters

    // 3. The checker, with a fake fetch: what it asks (GitHub's address, and of the person nothing but "Keyhole" as the
    // client), only while the setting is on.
    const asked = [], told = [];
    let on = true, given = answer("9.9.9"), fails = false;
    const fetch = async (url, init) => {
        asked.push([url, init.headers]);
        if (fails) throw new Error("getaddrinfo ENOTFOUND api.github.com");
        return given ? new Response(JSON.stringify(given), { status: 200 }) : new Response("{\"message\": \"rate limit\"}", { status: 403 });
    };
    const checker = (more = {}) => updateChecker({ file, version: "0.1.6", fetch, on: () => on, tell: () => told.push("told"), ...more });
    /** A launch of the app: a checker of its own, started, its one question answered. */
    const launch = async (more = {}) => { const c = checker(more); await c.start(); return c; };
    const a = checker();
    assert.strictEqual(a.view(), null); // nothing asked yet
    on = false;
    await a.start();
    assert.deepStrictEqual([asked.length, a.view()], [0, null]); // the setting off at the launch: nothing asked
    on = true;
    a.changed(); // turned on: this launch asks now, once
    await a.check();
    assert.deepStrictEqual(asked, [[LATEST, { "user-agent": "Keyhole", accept: "application/vnd.github+json" }]]);
    assert.deepStrictEqual([a.view(), told.length], [{ version: "9.9.9", notes: "## 9.9.9\n\n- **Faster.**", page: "https://github.com/iTroy0/Keyhole/releases/tag/v9.9.9", zip: true, can: false, progress: { phase: "idle" } }, 2]);
    on = false;
    assert.strictEqual(a.view(), null); // turned off, the notice goes
    on = true;
    // Never a second question while the app stays open: not again by a check, nor by the setting turned off and on.
    given = answer("9.9.12");
    await a.check();
    a.changed();
    await a.check();
    assert.deepStrictEqual([asked.length, a.view().version], [1, "9.9.9"]);
    // A failure, offline or refused, shows nothing and tells nothing; the next launch asks again.
    for (const how of ["offline", "refused"]) {
        [fails, given] = how === "offline" ? [true, answer("9.9.9")] : [false, null];
        const before = told.length, failed = await launch();
        assert.deepStrictEqual([failed.view(), told.length], [null, before], how);
    }
    [fails, given] = [false, answer("0.1.6")];
    assert.strictEqual((await launch()).view(), null); // the latest is this app's own: no notice
    given = answer("0.1.5");
    assert.strictEqual((await launch()).view(), null); // nor for an earlier one
    assert.strictEqual(later(VERSION, "0.0.0"), true); // the app's own version is a version

    // 4. Dismissed: that version's notice goes, also for the next launch (the file beside the settings); a later one is
    // shown again. Only the latest release can be dismissed.
    given = answer("9.9.9");
    const shown = await launch();
    assert.throws(() => shown.dismiss("1.0.0"), /not the latest release/);
    shown.dismiss("9.9.9");
    assert.deepStrictEqual([shown.view(), JSON.parse(fs.readFileSync(file, "utf8"))], [null, { v: 1, dismissed: "9.9.9" }]);
    assert.strictEqual((await launch()).view(), null);
    given = answer("9.9.10");
    assert.strictEqual((await launch()).view()?.version, "9.9.10");

    // 5. Without a fetch (the app's checks, and every host but the app's own) nothing is ever asked; a check while the
    // launch's question is on its way gets that question's answer; and no timer asks again later.
    const quiet = updateChecker({ file, version: "0.1.6", fetch: undefined });
    await quiet.start();
    assert.strictEqual(quiet.view(), null);
    const before = asked.length, c = checker();
    await Promise.all([c.start(), c.check()]);
    await new Promise(resolve => setTimeout(resolve, 200));
    assert.deepStrictEqual([asked.length, c.view()?.version], [before + 1, "9.9.10"]);

    // The update in one click is Windows' alone (docs/linux-app.md): elsewhere no folder updates itself, and the notice
    // of a later release leads to its page.
    if (!WINDOWS) {
        assert.strictEqual(releaseHome(KEYHOLE), false);
        console.log("ok: the check for a later release; the update in one click is Windows' alone");
        break checks;
    }

    // 6. The update in one click (host/update-install.mjs), with a release made here: a small zip of one folder
    // Keyhole-9.9.9, made by Windows' own tar.exe as the release's is, served by a fake fetch in small pieces.
    const TAR = path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe");
    const desk = path.join(home, "desk"), src = path.join(home, "src"), scratch = path.join(home, "scratch");
    const put = (file, text = "x") => { fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, text); };
    const read = file => fs.readFileSync(file, "utf8");
    // A release's folder of 0.1.6 with its list of its own files, and what the person keeps in it: a model and a note.
    const OLD = { "Keyhole.exe": "0.1.6", "runtime/node.exe": "0.1.6", "app/main.mjs": "// 0.1.6", "app/old-only.mjs": "// 0.1.6", "models/README.txt": "0.1.6" };
    const release6 = name => {
        const dir = path.join(desk, name);
        for (const [f, text] of Object.entries(OLD)) put(path.join(dir, f), text);
        put(path.join(dir, "files.txt"), [...Object.keys(OLD), "files.txt"].sort().join("\r\n") + "\r\n");
        put(path.join(dir, "models", "mine.gguf"), "weights");
        put(path.join(dir, "notes.txt"), "mine");
        return dir;
    };
    const current = release6("Keyhole");
    const zipOf = (name, files) => {
        fs.rmSync(src, { recursive: true, force: true });
        for (const [f, text] of Object.entries(files)) put(path.join(src, f), text);
        const zip = path.join(home, name), top = fs.readdirSync(src);
        fs.rmSync(zip, { force: true });
        assert.strictEqual(spawnSync(TAR, ["-a", "-c", "-f", zip, "-C", src, ...top]).status, 0);
        const bytes = fs.readFileSync(zip);
        return { bytes, sha: crypto.createHash("sha256").update(bytes).digest("hex") };
    };
    // 9.9.9 has a file 0.1.6 had not, and has no more app/old-only.mjs.
    const NEW = { "Keyhole.exe": "9.9.9", "app/main.mjs": "// 9.9.9", "app/new-only.mjs": "// 9.9.9", "runtime/node.exe": "node 9.9.9", "models/README.txt": "9.9.9" };
    const newList = [...Object.keys(NEW), "files.txt"].sort();
    const good = zipOf("good.zip", Object.fromEntries([...Object.entries(NEW), ["files.txt", newList.join("\r\n") + "\r\n"]].map(([f, t]) => [`Keyhole-9.9.9/${f}`, t])));
    const served = { bytes: good.bytes, asked: [] };
    const download = async (url, init) => {
        served.asked.push([url, init.headers]);
        const bytes = served.bytes;
        let at = 0;
        return new Response(new ReadableStream({ async pull(c) { if (at >= bytes.length) return c.close(); await new Promise(r => setTimeout(r, 5)); c.enqueue(bytes.subarray(at, (at += 1000))); } }), { status: 200 });
    };
    const zipUrl = "https://github.com/iTroy0/Keyhole/releases/download/v9.9.9/Keyhole-9.9.9-windows-x64.zip";
    const ninth = (sha = good.sha, size = good.bytes.length) => ({ version: "9.9.9", zip: { name: "Keyhole-9.9.9-windows-x64.zip", url: zipUrl, size, sha } });
    const phases = [], restarted = [];
    const setup = (where = current, rename) => installer({ home: where, fetch: download, scratch, rename, restart: exe => restarted.push(exe), tell: () => phases.push(setup.it?.view()) });
    const done = async it => { for (let i = 0; i < 400 && !["ready", "failed"].includes(it.view().phase); i++) await new Promise(r => setTimeout(r, 25)); return it.view(); };
    const it = (setup.it = setup());
    // Only a release's folder updates itself: a git checkout (a .git beside app/) never does, nor a folder without
    // Keyhole.exe; nor a release whose zip has no checksum.
    const checkout = path.join(desk, "clone");
    for (const f of ["Keyhole.exe", "runtime/node.exe", ".git/HEAD"]) put(path.join(checkout, f));
    assert.deepStrictEqual([releaseHome(current), releaseHome(checkout), releaseHome(src), it.can(ninth()), it.can(ninth("")), setup(checkout).can(ninth())], [true, false, false, true, false, false]);
    assert.throws(() => setup(checkout).install(ninth()), /a git checkout is updated by git/);
    // A download that is not the release's zip (its checksum differs) is refused: nothing is unpacked, nothing is left.
    it.install(ninth("cd".repeat(32)));
    const refused = await done(it);
    assert.deepStrictEqual([refused.phase, /is not the release's zip.*nothing was unpacked/.test(refused.why), fs.existsSync(path.join(current, ".update")), fs.readdirSync(scratch)], ["failed", true, false, []]);
    // A download that never ends, or that stops sending, is given up and can be tried again, not left "downloading" for
    // good: bytes past the zip's size are not written, and a stall of `stall` (0.3 s here, 60 s in the app) ends it.
    const endless = async () => new Response(new ReadableStream({ async pull(c) { await new Promise(r => setTimeout(r, 2)); c.enqueue(new Uint8Array(1000)); } }), { status: 200 });
    const stalls = async (url, init) => new Response(new ReadableStream({ start(c) { c.enqueue(new Uint8Array(1000)); init.signal?.addEventListener("abort", () => c.error(init.signal.reason)); } }), { status: 200 });
    const spare = release6("Keyhole-s");
    for (const [fetcher, why] of [[endless, /^the download is longer than the release's zip/], [stalls, /^no byte of the download came for 0\.3 s$/]]) {
        const its = installer({ home: spare, fetch: fetcher, scratch, stall: 300 });
        its.install(ninth());
        const ended = await done(its);
        assert.deepStrictEqual([ended.phase, why.test(ended.why), fs.readdirSync(scratch)], ["failed", true, []], JSON.stringify(ended));
    }
    // The room is looked for on both drives: the temporary folder's, which takes the zip, and this folder's. Here the
    // temporary folder's drive is said to have 1 kB free.
    const statfs = fs.statfsSync;
    fs.statfsSync = (dir, ...rest) => (path.resolve(dir) === path.resolve(scratch) ? { ...statfs(dir, ...rest), bavail: 1, bsize: 1024 } : statfs(dir, ...rest));
    try {
        const its = installer({ home: spare, fetch: download, scratch });
        its.install(ninth());
        const full = await done(its);
        assert.deepStrictEqual([full.phase, full.why], ["failed", `the drive the temporary folder is on has less room than the update needs (${Math.ceil(good.bytes.length / 1e6)} MB)`]);
    } finally {
        fs.statfsSync = statfs;
    }

    // The installer's tidy (at a start, and again a minute later) does nothing once an update has begun in this run: an
    // unpacking under way in .update\part is kept. An installer of a new run tidies.
    put(path.join(spare, ".update", "part", "Keyhole-9.9.9", "app", "main.mjs"), "// 9.9.9");
    const its = installer({ home: spare, fetch: stalls, scratch, stall: 300 });
    its.install(ninth());
    assert.strictEqual(its.view().phase, "downloading");
    its.tidy();
    assert.strictEqual(read(path.join(spare, ".update", "part", "Keyhole-9.9.9", "app", "main.mjs")), "// 9.9.9");
    assert.strictEqual((await done(its)).phase, "failed");
    put(path.join(spare, ".update", "old", "app", "main.mjs"), "// 0.1.6");
    installer({ home: spare, fetch: download, scratch }).tidy();
    assert.strictEqual(fs.existsSync(path.join(spare, ".update")), false);
    fs.rmSync(spare, { recursive: true });

    // The release's own: downloaded with its progress told, checked, and unpacked into .update, where it waits; the files
    // that run untouched until the restart, no folder beside this one, and GitHub's address asked with nothing but "Keyhole".
    phases.length = 0;
    it.install(ninth());
    assert.throws(() => it.install(ninth()), /under way already/);
    const ready = await done(it), staged = path.join(current, ".update", "Keyhole-9.9.9");
    assert.deepStrictEqual(ready, { phase: "ready", version: "9.9.9" });
    const seen = [...new Set(phases.map(p => p.phase))];
    assert.deepStrictEqual(seen, ["downloading", "checking", "unpacking", "ready"]);
    assert.ok(phases.some(p => p.phase === "downloading" && p.got > 0 && p.got < p.of && p.of === good.bytes.length), "the download's progress is told");
    assert.deepStrictEqual([read(path.join(staged, "Keyhole.exe")), read(path.join(current, "Keyhole.exe")), fs.readdirSync(desk).sort(), fs.readdirSync(scratch), served.asked.at(-1)],
        ["9.9.9", "0.1.6", ["Keyhole", "clone"], [], [zipUrl, { "user-agent": "Keyhole" }]]);
    // The restart: the new files in place in the same folder, the old ones and the file 9.9.9 dropped moved aside, what
    // the person keeps untouched, the plan marked done, and the host's restart given the same path's Keyhole.exe.
    it.restart();
    // A second restart (a double click, a held Enter) is refused: no plan is made again on the emptied .update, which
    // would move every file new in 9.9.9 aside.
    assert.throws(() => it.restart(), /the restart is under way already/);
    assert.throws(() => it.install(ninth()), /under way already/);
    assert.deepStrictEqual(it.view(), { phase: "restarting", version: "9.9.9" });
    const inside = (dir, f) => (fs.existsSync(path.join(dir, f)) ? read(path.join(dir, f)) : null);
    const state = dir => ["Keyhole.exe", "app/main.mjs", "app/new-only.mjs", "app/old-only.mjs", "runtime/node.exe", "models/README.txt", "models/mine.gguf", "notes.txt"].map(f => inside(dir, f));
    const NEW_STATE = ["9.9.9", "// 9.9.9", "// 9.9.9", null, "node 9.9.9", "9.9.9", "weights", "mine"], OLD_STATE = ["0.1.6", "// 0.1.6", null, "// 0.1.6", "0.1.6", "0.1.6", "weights", "mine"];
    const aside = path.join(current, ".update", "old");
    assert.deepStrictEqual(state(current), NEW_STATE);
    assert.deepStrictEqual([inside(aside, "Keyhole.exe"), inside(aside, "app/old-only.mjs"), inside(aside, "app/new-only.mjs"), inside(aside, "models/mine.gguf"), read(path.join(current, "files.txt")).split("\r\n").filter(Boolean), JSON.parse(read(path.join(current, ".update", "journal.json"))).state],
        ["0.1.6", "// 0.1.6", null, null, newList, "done"]);
    assert.deepStrictEqual(restarted, [path.join(current, "Keyhole.exe")]);
    // The next start, of 9.9.9: what was moved aside is deleted, and .update with it.
    tidy(current, { version: "9.9.9" });
    assert.strictEqual(fs.existsSync(path.join(current, ".update")), false);

    // A move that fails (a file held open) undoes every move made: the old version as it was, the new one waiting whole
    // again, no plan left for a start to finish, no restart. Update again: waiting already, nothing downloaded; it goes.
    const second = release6("Keyhole-b");
    let moves = 0;
    const holds = (from, to) => { if (++moves === 4) throw Object.assign(new Error("EBUSY: resource busy or locked"), { code: "EBUSY" }); fs.renameSync(from, to); };
    const it2 = setup(second, holds);
    it2.install(ninth());
    assert.strictEqual((await done(it2)).phase, "ready");
    it2.restart();
    const failed = it2.view();
    assert.deepStrictEqual([failed.phase, /could not be put in place \(EBUSY.*nothing was changed/.test(failed.why), restarted.length], ["failed", true, 1]);
    assert.deepStrictEqual([state(second), fs.existsSync(path.join(second, ".update", "journal.json")), inside(path.join(second, ".update", "Keyhole-9.9.9"), "Keyhole.exe")], [OLD_STATE, false, "9.9.9"]);
    const asks = served.asked.length;
    it2.install(ninth());
    assert.deepStrictEqual([it2.view().phase, served.asked.length], ["ready", asks]);
    it2.restart();
    assert.deepStrictEqual([state(second), restarted.at(-1)], [NEW_STATE, path.join(second, "Keyhole.exe")]);

    // A swap cut short (the PC went off after three moves): the next start finishes it from where it stopped, whichever
    // version runs then, and deletes .update.
    const third = release6("Keyhole-c"), it3 = setup(third), up = path.join(third, ".update");
    it3.install(ninth());
    assert.strictEqual((await done(it3)).phase, "ready");
    const cut = { files: newList, gone: ["app/old-only.mjs"] };
    fs.writeFileSync(path.join(up, "journal.json"), JSON.stringify({ v: 1, version: "9.9.9", state: "swapping", ...cut }));
    let steps = 0;
    assert.throws(() => swap(third, path.join(up, "Keyhole-9.9.9"), path.join(up, "old"), cut, (from, to) => { if (++steps > 3) throw new Error("the power went off"); fs.renameSync(from, to); }), /the power went off/);
    const said = [];
    tidy(third, { version: "0.1.6", say: line => said.push(line) });
    assert.deepStrictEqual([state(third), fs.existsSync(up), /9\.9\.9 put in place at this start/.test(said[0])], [NEW_STATE, false, true]);

    // A version waiting in .update that is no longer whole (its files gone, its folders left) is not planned: the restart
    // fails, nothing moves, no plan is left, and Update downloads it again.
    const fifth = release6("Keyhole-e"), it5 = setup(fifth), waiting5 = path.join(fifth, ".update", "Keyhole-9.9.9");
    it5.install(ninth());
    assert.strictEqual((await done(it5)).phase, "ready");
    for (const f of [...Object.keys(NEW), "files.txt"]) fs.rmSync(path.join(waiting5, f));
    const restarts = restarted.length;
    it5.restart();
    assert.deepStrictEqual([it5.view().phase, /is not whole; nothing was changed/.test(it5.view().why), state(fifth), fs.existsSync(path.join(fifth, ".update", "journal.json")), fs.existsSync(path.join(fifth, ".update", "old")), restarted.length],
        ["failed", true, OLD_STATE, false, false, restarts]);
    it5.install(ninth());
    assert.strictEqual((await done(it5)).phase, "ready");

    // The plan is on the drive before the first move: written, flushed, and only then named journal.json.
    const events = [], fsync = fs.fsyncSync;
    const it6 = setup(fifth, (from, to) => { events.push("move"); fs.renameSync(from, to); });
    it6.install(ninth()); // waiting whole already: ready at once
    fs.fsyncSync = fd => { events.push("flush"); return fsync(fd); };
    try { it6.restart(); } finally { fs.fsyncSync = fsync; }
    assert.deepStrictEqual([events[0], events.includes("move"), state(fifth)], ["flush", true, NEW_STATE]);

    // A plan that cannot be read (here, a journal of zeros): no start can tell what it must finish, so nothing in .update
    // is deleted, the old copies moved aside above all; the log says what to do, and Update is refused.
    const seventh = release6("Keyhole-g"), it7 = setup(seventh), up7 = path.join(seventh, ".update"), said7 = [];
    it7.install(ninth());
    assert.strictEqual((await done(it7)).phase, "ready");
    put(path.join(up7, "old", "app", "main.mjs"), "// 0.1.6");
    fs.writeFileSync(path.join(up7, "journal.json"), Buffer.alloc(512));
    tidy(seventh, { version: "0.1.6", say: line => said7.push(line) });
    assert.deepStrictEqual([inside(path.join(up7, "old"), "app/main.mjs"), fs.existsSync(path.join(up7, "journal.json")), said7.length, /journal\.json.*cannot be read.*nothing in \.update is deleted/.test(said7[0])],
        ["// 0.1.6", true, 1, true]);
    assert.throws(() => setup(seventh).install(ninth()), /cannot be read/);

    // A swap whose moves could not all be undone (every move from the fourth on fails): the page is told it is unfinished
    // (it offers no Try again), Update is refused (it would delete the old copies and could finish the old plan against
    // an emptied folder), and the next start finishes it from the files in .update.
    const eighth = release6("Keyhole-h");
    let tries = 0;
    const breaks = (from, to) => { if (++tries >= 4) throw Object.assign(new Error("EBUSY: resource busy or locked"), { code: "EBUSY" }); fs.renameSync(from, to); };
    const it8 = setup(eighth, breaks);
    it8.install(ninth());
    assert.strictEqual((await done(it8)).phase, "ready");
    it8.restart();
    const stuck8 = it8.view();
    assert.deepStrictEqual([stuck8.phase, stuck8.unfinished, /start Keyhole again to finish it/.test(stuck8.why), JSON.parse(read(path.join(eighth, ".update", "journal.json"))).state], ["failed", true, true, "swapping"]);
    assert.throws(() => it8.install(ninth()), /9\.9\.9 is not wholly in place yet: start Keyhole again/);
    assert.ok(fs.readdirSync(path.join(eighth, ".update", "old")).length > 0, "the old copies moved aside are kept");
    tidy(eighth, { version: "0.1.6" });
    assert.deepStrictEqual([state(eighth), fs.existsSync(path.join(eighth, ".update"))], [NEW_STATE, false]);

    // A zip with a name outside its one folder is not unpacked; a later version left waiting whole survives a start.
    const stray = zipOf("stray.zip", { "Keyhole-9.9.9/Keyhole.exe": "9.9.9", "Keyhole-9.9.9/app/main.mjs": "x", "elsewhere.txt": "x" });
    served.bytes = stray.bytes;
    const fourth = release6("Keyhole-d"), it4 = setup(fourth);
    it4.install(ninth(stray.sha, stray.bytes.length));
    const strayed = await done(it4);
    assert.deepStrictEqual([strayed.phase, /does not hold one folder Keyhole-9\.9\.9 alone/.test(strayed.why), fs.existsSync(path.join(fourth, ".update", "Keyhole-9.9.9")), fs.existsSync(path.join(fourth, "elsewhere.txt"))], ["failed", true, false, false]);
    served.bytes = good.bytes;
    it4.install(ninth());
    assert.strictEqual((await done(it4)).phase, "ready");
    tidy(fourth, { version: "0.1.6" });
    assert.deepStrictEqual([inside(path.join(fourth, ".update", "Keyhole-9.9.9"), "Keyhole.exe"), state(fourth)], ["9.9.9", OLD_STATE]);
    // The checker gives the page whether this app can update to the release it shows, and how its update stands.
    const withInstall = updateChecker({ file, version: "0.1.6", fetch: async () => new Response(JSON.stringify(answer("9.9.11", { assets: [{ name: "Keyhole-9.9.11-windows-x64.zip", browser_download_url: zipUrl, size: 10, digest: `sha256:${SHA}` }] })), { status: 200 }), install: setup() });
    await withInstall.start();
    assert.deepStrictEqual([withInstall.view().can, withInstall.view().progress], [true, { phase: "idle" }]);

    // 7. The host's own restart, with no window of Keyhole.exe's (host/start.mjs): the page's Update and "Restart to
    // update" through the app's routes; the new version put in place in the same folder, and the host quits and starts
    // that folder's Keyhole.exe as it goes. That program is a copy of this Node.js here, put in the waiting version, which a
    // module given in NODE_OPTIONS makes write where it was started.
    const box = await scratchCopy("keyhole-updates-host-"), release9 = path.join(box.home, "Keyhole");
    for (const f of ["Keyhole.exe", "runtime/node.exe", "app/main.mjs"]) put(path.join(release9, f), "0.1.6");
    fs.mkdirSync(path.join(release9, "models"));
    served.bytes = good.bytes;
    const github = async (url, init) => (url === LATEST ? new Response(JSON.stringify(answer("9.9.9", { assets: [{ name: "Keyhole-9.9.9-windows-x64.zip", browser_download_url: zipUrl, size: good.bytes.length, digest: `sha256:${good.sha}` }] })), { status: 200 }) : download(url, init));
    const host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true, window: false,
        app: { repo: box.repo, bash: gitBash(), settings: store(box.settings), engine: box.engine, fetch: github, home: release9 } });
    try {
        const st = empty(), stop = new AbortController();
        listen(host.url, host.token, e => apply(st, e), stop.signal).catch(() => {});
        const until = async (test, what) => { for (let i = 0; i < 400; i++, await new Promise(r => setTimeout(r, 25))) if (test()) return; throw new Error("waited in vain for " + what + ": " + JSON.stringify(st.app?.update)); };
        await until(() => st.app?.update?.can, "the release, and that this folder can update to it");
        assert.deepStrictEqual(await call(host.url, host.token, "/api/app/update-restart"), { status: 409, error: "no update is ready to restart into" });
        assert.deepStrictEqual(await call(host.url, host.token, "/api/app/update"), { status: 200 });
        await until(() => st.app.update.progress.phase === "ready", "the update to be ready");
        const waiting = path.join(release9, ".update", "Keyhole-9.9.9"), mark = path.join(box.home, "started.json"), marker = path.join(box.home, "mark.cjs");
        fs.copyFileSync(process.execPath, path.join(waiting, "Keyhole.exe"));
        fs.writeFileSync(marker, `require("fs").writeFileSync(${JSON.stringify(mark)}, JSON.stringify({ cwd: process.cwd(), exe: process.execPath }));\n`);
        process.env.NODE_OPTIONS = `--require ${JSON.stringify(marker)}`;
        // Two calls at once, as a double click sends them: one restart, the other refused.
        const twice = await Promise.all([call(host.url, host.token, "/api/app/update-restart"), call(host.url, host.token, "/api/app/update-restart")]);
        assert.deepStrictEqual(twice.map(a => a.status).sort(), [200, 409], JSON.stringify(twice));
        assert.strictEqual(await Promise.race([host.ended.then(() => "ended"), new Promise(r => setTimeout(r, 12000, "still there"))]), "ended");
        delete process.env.NODE_OPTIONS;
        await until(() => fs.existsSync(mark), "the new version to start");
        assert.deepStrictEqual(JSON.parse(fs.readFileSync(mark, "utf8")), { cwd: release9, exe: path.join(release9, "Keyhole.exe") });
        assert.deepStrictEqual([read(path.join(release9, "app", "main.mjs")), read(path.join(release9, ".update", "old", "app", "main.mjs")), read(path.join(release9, "app", "new-only.mjs")), fs.existsSync(path.join(release9, ".update", "old", "app", "new-only.mjs"))],
            ["// 9.9.9", "0.1.6", "// 9.9.9", false]);
        stop.abort();
    } finally {
        delete process.env.NODE_OPTIONS;
        host.quit();
        await host.ended;
        process.chdir(os.tmpdir());
        await removed(box.home);
    }

    // 8. "Restart to update" on the page, in this PC's Edge or Chrome without a window (browser.mjs), with an edit of a
    // file not saved in the pane: the window closes with the restart and asks nothing then, so the pane asks first.
    // "Keep editing" restarts nothing; "Drop them" restarts. The host's restart is a stand-in that notes the call.
    {
        const box2 = await scratchCopy("keyhole-updates-page-"), release10 = path.join(box2.home, "Keyhole"), noted = [];
        for (const f of ["Keyhole.exe", "runtime/node.exe", "app/main.mjs"]) put(path.join(release10, f), "0.1.6");
        put(path.join(box2.work, "notes.txt"), "mine\n");
        process.chdir(box2.work);
        const host2 = await start({ engine: `http://127.0.0.1:${box2.port}`, ctx: 0, effort: "medium", log: box2.log, bash: gitBash(), chats: path.join(box2.home, "chats"), quiet: true, window: true,
            app: { repo: box2.repo, bash: gitBash(), settings: store(box2.settings), engine: box2.engine, fetch: github, home: release10, restart: exe => noted.push(exe) } });
        const page = await open(host2.url + "/", box2.home, { width: 1240, height: 860 });
        try {
            const notice = async () => { await page.until(`!document.querySelector(".update-pill").hidden`, "the sign of a newer release"); await page.run(`document.querySelector(".update-pill").click()`); };
            const button = words => `[...document.querySelectorAll(".pane-ask button")].find(b => b.textContent === ${JSON.stringify(words)})`;
            await notice();
            await page.until(`document.querySelector("[data-name=update-install]")`, "Update");
            await page.run(`document.querySelector("[data-name=update-install]").click()`);
            await page.until(`document.querySelector("[data-name=update-restart]")`, "Restart to update");
            // The file opened in the pane from the chat, as a click on its row does, and edited.
            await page.run(`import("/ui/page.js").then(m => m.redraw.go("")).then(() => import("/pane/pane.js")).then(m => m.openFile("notes.txt")).then(() => true)`);
            await page.until(`document.querySelector("[data-name=edit]")`, "the file in the pane");
            await page.run(`document.querySelector("[data-name=edit]").click()`);
            await page.until(`document.querySelector(".code-input")`, "the field");
            await page.run(`(() => { const t = document.querySelector(".code-input"); t.value += "more\\n"; t.dispatchEvent(new Event("input")); })()`);
            for (const answer of ["Keep editing", "Drop them"]) {
                await notice();
                await page.until(`document.querySelector("[data-name=update-restart]:not(:disabled)")`, "Restart to update, live");
                await page.run(`document.querySelector("[data-name=update-restart]").click()`);
                await page.until(`document.querySelector(".pane-ask p")?.textContent === "Your changes to notes.txt are not saved."`, "the question on the edit not saved");
                assert.strictEqual(noted.length, 0, "no restart while the person is asked");
                await page.run(`${button(answer)}.click()`);
                if (answer === "Keep editing") {
                    await new Promise(r => setTimeout(r, 500));
                    assert.deepStrictEqual([noted.length, await page.run(`document.querySelector(".code-input")?.value.endsWith("more\\n")`)], [0, true]);
                }
            }
            for (let i = 0; i < 200 && !noted.length; i++) await new Promise(r => setTimeout(r, 25));
            assert.deepStrictEqual([noted, read(path.join(release10, "app", "main.mjs")), read(path.join(box2.work, "notes.txt"))], [[path.join(release10, "Keyhole.exe")], "// 9.9.9", "mine\n"]);
            assert.deepStrictEqual(page.errors, []);
        } finally {
            page.close();
            await page.exited;
            host2.quit();
            await host2.ended;
            process.chdir(os.tmpdir());
            await removed(box2.home);
        }
    }

    // 9. Keyhole.exe (app/native) finishes an update cut short before it starts the host, so that a host whose files are
    // half old and half new never starts. The cut here came after app\ was placed: the Keyhole.exe that starts is the old
    // one, and moves itself aside as the plan says. Its runtime\node.exe is no program, so it stops at the host's start
    // with a message box and opens no window; it is ended there, and what it moved before is what is checked. Then the
    // host's tidy marks the plan done.
    const argv = process.argv.slice(2), exe = path.resolve(argv.includes("--exe") ? argv[argv.indexOf("--exe") + 1] : path.join(KEYHOLE, "app", "native", "target", "release", "Keyhole.exe"));
    const tasks = spawnSync(path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tasklist.exe"), ["/FI", "IMAGENAME eq Keyhole.exe", "/FO", "CSV", "/NH"], { encoding: "utf8", windowsHide: true }).stdout ?? "";
    if (!fs.existsSync(exe)) console.log(`9 skipped: no Keyhole.exe at ${exe} (cargo build --release --offline --manifest-path app/native/Cargo.toml)`);
    else if (/Keyhole\.exe/i.test(tasks)) console.log("9 skipped: Keyhole runs on this PC now, and one Keyhole runs at a time");
    else {
        const native = path.join(desk, "Keyhole-n"), up = path.join(native, ".update"), waiting = path.join(up, "Keyhole-9.9.9");
        for (const [f, text] of Object.entries(OLD)) put(path.join(native, f), text);
        put(path.join(native, "files.txt"), [...Object.keys(OLD), "files.txt"].sort().join("\r\n") + "\r\n");
        put(path.join(native, "models", "mine.gguf"), "weights");
        put(path.join(native, "notes.txt"), "mine");
        fs.copyFileSync(exe, path.join(native, "Keyhole.exe"));
        put(path.join(native, "results", "cache", "app.log"), "update: 9.9.9 put in place; restarting\n"); // the old version's last lines
        for (const [f, text] of [...Object.entries(NEW), ["files.txt", newList.join("\r\n") + "\r\n"]]) put(path.join(waiting, f), text);
        // The plan in the order a walk of the folder gives on NTFS (app\ first), cut after three moves.
        const order = ["app/main.mjs", "app/new-only.mjs", "files.txt", "Keyhole.exe", "models/README.txt", "runtime/node.exe"], cut8 = { files: order, gone: ["app/old-only.mjs"] };
        fs.writeFileSync(path.join(up, "journal.json"), JSON.stringify({ v: 1, version: "9.9.9", state: "swapping", ...cut8 }));
        let made8 = 0;
        assert.throws(() => swap(native, waiting, path.join(up, "old"), cut8, (from, to) => { if (++made8 > 3) throw new Error("the power went off"); fs.renameSync(from, to); }), /the power went off/);
        assert.deepStrictEqual(state(native).slice(1, 4), ["// 9.9.9", "// 9.9.9", "// 0.1.6"]); // half old, half new
        const size = fs.statSync(exe).size, child = spawn(path.join(native, "Keyhole.exe"), [], { stdio: "ignore", windowsHide: true });
        const exited = new Promise(resolve => child.once("exit", resolve));
        try {
            for (let i = 0; i < 300 && JSON.stringify(state(native)) !== JSON.stringify(NEW_STATE); i++) await new Promise(r => setTimeout(r, 50));
        } finally {
            child.kill();
            await exited;
        }
        assert.deepStrictEqual(state(native), NEW_STATE, "Keyhole.exe did not finish the update cut short: is it built from this checkout?");
        assert.deepStrictEqual([fs.statSync(path.join(up, "old", "Keyhole.exe")).size, inside(path.join(up, "old"), "app/old-only.mjs"), JSON.parse(read(path.join(up, "journal.json"))).state], [size, "// 0.1.6", "swapping"]);
        // Keyhole.exe opened app.log for the host without emptying it: the host keeps those lines (10, below).
        assert.strictEqual(read(path.join(native, "results", "cache", "app.log")), "update: 9.9.9 put in place; restarting\n");
        const said8 = [];
        tidy(native, { version: "9.9.9", say: line => said8.push(line) });
        assert.deepStrictEqual([/9\.9\.9 put in place at this start/.test(said8[0]), fs.existsSync(up)], [true, false], said8.join("\n"));
    }

    // 10. The host's log under Keyhole.exe, which gives the host app.log opened to append: the last run's lines (the old
    // version's "put in place" among them) are kept in results/cache/logs, and app.log starts empty for this run. A host
    // whose standard error is anything else (a terminal, a check's pipe) leaves app.log alone.
    {
        const file = path.join(home, "applog", "app.log"), last = "update: 9.9.9 put in place; restarting\n";
        put(file, last);
        const host10 = stderr => spawnSync(process.execPath, ["--input-type=module", "-e", `import { restartLog } from ${JSON.stringify(pathToFileURL(path.join(APP, "logs.mjs")).href)};
restartLog(${JSON.stringify(file)}); process.stderr.write("chat host: listening\\n");`], { stdio: ["ignore", "ignore", stderr] });
        assert.strictEqual(host10("ignore").status, 0);
        assert.deepStrictEqual([read(file), fs.existsSync(path.join(home, "applog", "logs"))], [last, false]);
        const appended = fs.openSync(file, "a");
        try { assert.strictEqual(host10(appended).status, 0); } finally { fs.closeSync(appended); }
        const kept = fs.readdirSync(path.join(home, "applog", "logs"));
        assert.deepStrictEqual([read(file), kept.length, /^app-\d{4}-\d\d-\d\d-\d{6}\.log$/.test(kept[0]), read(path.join(home, "applog", "logs", kept[0]))], ["chat host: listening\n", 1, true, last]);
    }
    console.log("ok");
} finally {
    fs.rmSync(home, { recursive: true, force: true });
}
