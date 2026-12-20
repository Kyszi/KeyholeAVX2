// "Tune for this card" in the app (app/tune.mjs and its routes in app.mjs), with the real host in app mode over a scratch
// copy of the launch scripts and the scripted engine (app/tests/fake.mjs), whose tune file is a scratch one: each file's
// account as `engine inspect` gives it; what a tune is refused for; a tune, a re-check, a stop, a failure and a Forget,
// each with the engine's arguments and how the accounts follow; and a tune while the engine runs: refused unless the
// engine may be stopped, then the engine stopped for it and started again after, as it was. No model, no GPU, no window:
//   node app/tests/tune.mjs
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import "./pc32.mjs";
import { start } from "../host/start.mjs";
import { store } from "../settings.mjs";
import { gitBash } from "../tools/run.mjs";
import { linuxBattery, PLUG_IN } from "../tune/power.mjs";
import { tuneReport } from "../tune/report.mjs";
import { A_PATH, scrub } from "../tune/run.mjs";
import { apply, call, empty, listen } from "../web/state.js";
import { MODEL_FILES, removed, scratch, sparse } from "./scratch.mjs";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

// 0. What a shared report may hold (app/tune/run.mjs, `scrub`): every absolute path put as a stand-in, whatever it names (a
// drive's, a UNC share's with its host, Linux's home); the user's name and the home folder's name only as whole names of a
// path; "AMD Radeon" and "Qwen4-35B-A3B" as they are, whatever the user's name.
const shared = (text, own) => scrub(text, own);
// A Windows user's folder, built from its parts so that the source names no folder of a real user.
const win = (...parts) => ["C:", "Users", ...parts].join("\\");
assert.equal(shared(`kept as ${win("jo", "AppData", "Local", "Keyhole", "tune.json.bad")}, every tune in it gone`, { user: "jo", home: win("jo") }), `kept as ${A_PATH}, every tune in it gone`);
assert.equal(shared(`the file ${win("jsmith.CONTOSO", "AppData", "tune.json")}: kept`, { user: "jsmith", home: win("jsmith.CONTOSO") }), `the file ${A_PATH}: kept`);
assert.equal(shared("at \\\\NAS-01\\share\\keyhole\\tune.json (unread)", { user: "bob" }), `at ${A_PATH} (unread)`);
assert.equal(shared("kept as /home/bob/.local/share/Keyhole/tune.json.bad; the defaults run", { user: "bob", home: "/home/bob" }), `kept as ${A_PATH}; the defaults run`);
assert.equal(shared("D:\\My Data\\John Smith\\tune.json: ok", {}), `${A_PATH}: ok`);
assert.equal(shared("Users\\jo\\x, joined", { user: "jo" }), "Users\\USER\\x, joined");
const words = "AMD Radeon RX 7900 GRE, Qwen4-35B-A3B-UD-IQ4_XS, q8:256x8192@2=1x1a4, q5k@2048=1x1x16g128/ahead/from41, a test, https://github.com/iTroy0/Keyhole";
for (const user of ["amd", "qwen", "test", "max"]) assert.equal(shared(words, { user, home: win(user) }), words, user);
// The report's JSON lines are scrubbed string by string: a path in them is found before its backslashes are doubled.
const begun = { event: "start", version: "0.1.20", model: "Qwen4-35B-A3B-UD-IQ4_XS", card: { name: "AMD Radeon RX 7900 GRE", vendor: 4098, device: 29772, driver: "AMD proprietary driver 26.12.1 (LLPC)", subgroups: 0 }, mode: "tune", step: 0, steps: 2, said: "starts" };
const note = `the defaults are best here (the tune file did not read: it is kept as ${os.homedir()}\\AppData\\Local\\Keyhole\\tune.json.bad, and written anew)`;
const r = tuneReport({ start: begun, verdict: { event: "verdict", state: "checked", writes: { gain: 0, noise: 0.003, runs: 9, kept: false }, reads: { gain: 0, noise: 0.004, runs: 9, kept: false }, kept: [], said: note, searched: null } });
for (const own of [os.homedir(), os.homedir().replaceAll("\\", "\\\\"), path.basename(os.homedir())]) assert.ok(!r.text.includes(own) && !decodeURIComponent(r.url).includes(own), own);
assert.ok(r.text.includes(`kept as ${A_PATH}, and written anew`) && r.text.includes('"name":"AMD Radeon RX 7900 GRE"'), r.text);

// 0b. On the battery, as Linux's files say it (app/tune/power.mjs): a device's battery (a wireless mouse's: its scope is
// Device) is not the PC's; a charger on USB-C is from the wall.
const supplies = path.join(os.tmpdir(), `keyhole-supplies-${process.pid}`), supply = (name, files) => { fs.mkdirSync(path.join(supplies, name), { recursive: true }); for (const [k, v] of Object.entries(files)) fs.writeFileSync(path.join(supplies, name, k), v + "\n"); };
supply("hidpp_battery_0", { type: "Battery", status: "Discharging", scope: "Device" });
assert.equal(linuxBattery(supplies), false, "a desktop with a wireless mouse");
supply("BAT0", { type: "Battery", status: "Discharging" });
assert.equal(linuxBattery(supplies), true, "a laptop on its battery");
supply("ucsi-source-psy-USBC000-001", { type: "USB", online: "1" });
assert.equal(linuxBattery(supplies), false, "a laptop charged over USB-C");
fs.rmSync(supplies, { recursive: true, force: true });
assert.equal(linuxBattery(supplies), null, "no folder to read");

const box = await scratch("keyhole-tune-"), IQ4 = "Qwen4-35B-A3B-UD-IQ4_XS", WORD = "qwen4-35b-iq4xs";
sparse(path.join(box.repo, "models"), MODEL_FILES);
const tunes = path.join(box.home, "tune.json"), kept = () => JSON.parse(fs.readFileSync(tunes, "utf8"));
fs.writeFileSync(tunes, JSON.stringify({ untuned: "none", driver: "D2" })); // a card of no known family, never tuned
Object.assign(process.env, { FAKE_TUNE: tunes, FAKE_TUNE_MS: "600", KEYHOLE_TEST_BATTERY: "0" });
const seenTunes = () => box.starts().filter(s => s.tune);
process.chdir(box.work);
const host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true,
    app: { repo: box.repo, bash: gitBash(), settings: store(box.settings), engine: box.engine } });
const state = empty(), stop = new AbortController();
listen(host.url, host.token, e => apply(state, e), stop.signal).catch(() => {});
const post = (route, body) => call(host.url, host.token, route, body);
const until = async (test, what, tries = 800) => {
    for (let i = 0; i < tries; i++, await sleep(25)) if (test(state)) return;
    throw new Error(`waited in vain for ${what}: ${JSON.stringify({ phase: state.app?.phase, tune: state.app?.tune })}`);
};
const job = () => state.app?.tune?.job, account = () => state.app?.tune?.files?.[IQ4];
try {
    // 1. Each file of Qwen4-35B-A3B's that is here has the engine's account; Flash-Next's is not looked at.
    await until(s => !!s.app?.tune?.files?.[IQ4], "the IQ4_XS file's account");
    assert.deepEqual(account(), { state: "none", entry: null, covers: true, note: "tune: this card (AMD Radeon RX 7900 GRE, driver D2) has no tuned kernel shapes for this model; keyhole-cli tune (a few minutes) may make it faster" });
    assert.deepEqual(Object.keys(state.app.tune.files), [IQ4]);

    // 2. Refused: a file a tune does not cover, a re-check with no tune saved, the battery, a stop with nothing under way.
    assert.deepEqual(await post("/api/app/tune", { word: "qwen" }), { status: 400, error: "qwen is not a file a tune covers: one of Qwen4-35B-A3B's" });
    assert.deepEqual(await post("/api/app/tune", { word: WORD, check: true }), { status: 409, error: "this card has no tune of this file to check: Tune makes one" });
    process.env.KEYHOLE_TEST_BATTERY = "1";
    assert.deepEqual(await post("/api/app/tune", { word: WORD }), { status: 409, error: PLUG_IN });
    process.env.KEYHOLE_TEST_BATTERY = "0";
    assert.equal((await post("/api/app/tune-stop")).status, 200);
    assert.equal(job(), null);

    // Another job holds the rig: refused at once, before anything is stopped, with its line.
    fs.mkdirSync(box.lock, { recursive: true });
    fs.writeFileSync(path.join(box.lock, "who"), "a benchmark, since 12:00:00: bash rig.sh bench 170 engine run\n");
    assert.deepEqual(await post("/api/app/tune", { word: WORD }), { status: 409, error: "the rig is held (a benchmark, since 12:00:00: bash rig.sh bench 170 engine run): a tune runs with no other job running; wait for it to end, then tune" });
    fs.rmSync(box.lock, { recursive: true, force: true });
    assert.equal(job(), null);

    // 3. A tune: the engine's tune of the start's file, its flags as "Measure this PC" has them (a context of 32,768, no
    // vision file), its progress, its verdict and report; the account follows the tune file.
    assert.equal((await post("/api/app/tune", { word: WORD })).status, 200);
    await until(s => s.app.tune.job?.step?.event === "searching", "the search's progress");
    assert.equal((await post("/api/app/start", { mode: WORD, folder: box.work })).status, 409, "no start while a tune runs");
    assert.deepEqual(await post("/api/app/tune", { word: WORD }), { status: 409, error: "this card is being tuned already" });
    await until(s => s.app.tune.job?.state === "done", "the tune's end");
    let j = job(), asked = seenTunes().at(-1), arg = name => asked.tune[asked.tune.indexOf(name) + 1];
    assert.deepEqual([j.file, j.check, j.verdict.state, j.done.state, j.card.name, j.restart], [IQ4, false, "tuned", "tuned", "AMD Radeon RX 7900 GRE", false]);
    assert.deepEqual([asked.tune[0], arg("--warm") !== undefined, arg("--ctx"), asked.tune.includes("--vision"), asked.tune.at(-1), !!asked.env.KEYHOLE_STOP, asked.env.KEYHOLE_LORA],
        [path.join("models", "Qwen4-35B-A3B-UD-GGUF", `${IQ4}-00001-of-00002.gguf`), true, "32768", false, "--json", true, undefined]); // under Keyhole's folder, where it runs
    const form = new URL(j.report.url);
    assert.deepEqual([form.searchParams.get("template"), j.report.title.startsWith("Tune result: AMD Radeon RX 7900 GRE, IQ4_XS, Keyhole ")], ["tune.md", true]);
    await until(s => s.app.tune.files[IQ4]?.state === "tuned", "the account after the tune");
    assert.deepEqual([account().entry.driver, account().entry.verdict.writes, account().entry.kept, account().entry.defaults, account().note], ["D2", 0.031, ["q5k@2048=1x1x16g128"], undefined, null]);

    // 4. A re-check: the verdict alone, on the saved tune.
    assert.equal((await post("/api/app/tune", { word: WORD, check: true })).status, 200);
    await until(s => s.app.tune.job?.check && s.app.tune.job.state === "done", "the re-check's end");
    assert.deepEqual([job().verdict.searched, seenTunes().at(-1).tune.includes("--check")], [null, true]);

    // 4b. Could not tell (the verdict by intervals, a part's interval still spanning 2% after the session went on): a
    // verdict with its report, the engine's sentence as it is, nothing written, the account as it was.
    const tunedBefore = fs.readFileSync(tunes, "utf8");
    Object.assign(process.env, { FAKE_TUNE_VERDICT: "none", FAKE_TUNE_GROW: "1" });
    assert.equal((await post("/api/app/tune", { word: WORD })).status, 200);
    await until(s => s.app.tune.job?.state === "done" && !s.app.tune.job.check, "the verdict that could not tell");
    assert.deepEqual([job().done.state, job().verdict.extensions, /^could not tell: .+: the interval spans 2%, after one round more of the session; nothing changed\. /.test(job().done.said), fs.readFileSync(tunes, "utf8"), account().state],
        ["none", 1, true, tunedBefore, "tuned"]);
    assert.ok(job().report.text.includes("; the session went on for 1 round more, a part being undecided") && job().report.text.includes("| Writing | **-0.12%** | 5.20% | 134 | no | no |"), job().report.text);
    delete process.env.FAKE_TUNE_VERDICT;
    delete process.env.FAKE_TUNE_GROW;

    // 5. Stopped in its search: nothing changes. A failure: its words, nothing changes.
    const before = fs.readFileSync(tunes, "utf8");
    process.env.FAKE_TUNE_MS = "20000";
    assert.equal((await post("/api/app/tune", { word: WORD })).status, 200);
    await until(s => s.app.tune.job?.state === "running" && s.app.tune.job.step, "a long tune's progress");
    assert.equal((await post("/api/app/tune-stop")).status, 200);
    assert.deepEqual([job().state, job().error, fs.readFileSync(tunes, "utf8")], ["stopped", "", before]);
    Object.assign(process.env, { FAKE_TUNE_MS: "300", FAKE_TUNE_FAIL: "the proposed shapes gave other bits in the session (layer 3): nothing changed" });
    assert.equal((await post("/api/app/tune", { word: WORD })).status, 200);
    await until(s => s.app.tune.job?.state === "error", "the failed tune");
    assert.deepEqual([job().error, fs.readFileSync(tunes, "utf8")], ["the proposed shapes gave other bits in the session (layer 3): nothing changed", before]);
    delete process.env.FAKE_TUNE_FAIL;

    // 6. A tune while the engine runs: refused unless the click may stop it; then stopped for the tune and started again
    // after, with the same start. The running engine says its tune (/v1/models' `tune`).
    assert.equal((await post("/api/app/start", { mode: WORD, folder: box.work })).status, 200);
    await until(s => s.app.phase === "ready" && s.status.served?.tune, "the engine, ready");
    assert.equal(state.status.served.tune, "tuned");
    const serves = () => box.starts().filter(s => s.args).length, was = serves();
    assert.deepEqual(await post("/api/app/tune", { word: WORD, check: true }), { status: 409, error: "the engine is running: stop it first" });
    assert.equal((await post("/api/app/tune", { word: WORD, check: true, stop: true })).status, 200);
    await until(s => s.app.tune.job?.state === "running" && s.app.phase === "idle", "the engine stopped for the re-check");
    await until(s => s.app.tune.job?.state === "done" && s.app.phase === "ready", "the engine started again after it");
    const again = box.starts().filter(s => s.args).at(-1);
    assert.deepEqual([serves(), job().restart, again.args[0]], [was + 1, true, path.join("models", "Qwen4-35B-A3B-UD-GGUF", `${IQ4}-00001-of-00002.gguf`)]);

    // 7. Forget: the tune taken out of the file (no rig, the engine may run: it keeps its shapes until its next start).
    const forgot = await post("/api/app/tune-forget", { word: WORD });
    assert.deepEqual([forgot.status, forgot.said, kept().entry], [200, `this card's tune of ${IQ4} is forgotten: the defaults run`, null]);
    await until(s => s.app.tune.files[IQ4]?.state === "none", "the account after Forget");
    assert.deepEqual(await post("/api/app/tune-forget", { word: "qwen" }), { status: 400, error: "qwen is not a file a tune covers: one of Qwen4-35B-A3B's" });

    // 8. After a driver update the account says unverified, with the load's line.
    fs.writeFileSync(tunes, JSON.stringify({ ...JSON.parse(before), driver: "D3" }));
    assert.equal((await post("/api/app/check")).status, 200);
    await until(s => s.app.tune.files[IQ4]?.state === "unverified", "the account after a driver update");
    assert.match(account().note, /^tune: the driver changed since this card was tuned \(D2 to D3\): the defaults run/);
    await post("/api/app/stop");
    await until(s => s.app.phase === "idle", "the engine stopped");
    console.log("ok: each file's account, refusals, a tune, a re-check, a stop, a failure, a tune while the engine runs (stopped and started again), Forget, a driver update");
} finally {
    stop.abort();
    host.quit();
    await host.ended;
    process.chdir(os.tmpdir());
    await removed(box.home);
}
process.exit(0);
