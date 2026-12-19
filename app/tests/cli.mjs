// keyhole-cli (app/cli.mjs), with the scripted engine (app/tests/fake.mjs) and model files that take no disk: the list, the
// names a start takes, what a start is planned from (a flag over the caller's variable over the app's setting over this
// PC's default), a serve (its arguments and variables, a stop, a caller ended hard, an engine that ends by itself, what
// is refused) and a pull (what is here, what does not come, what is not made; with --json its events: a download stopped
// and resumed, its check, files here, a make). No model, no GPU, no window, no outside request:  node app/tests/cli.mjs
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import "./pc32.mjs";
import { address } from "../engine/lan.mjs";
import { began, holder } from "../engine/rig.mjs";
import { PLUG_IN } from "../tune/power.mjs";
import { choices, models, startOf } from "../cli.mjs";
import { KEYHOLE, WINDOWS } from "../common.mjs";
import { FILES, ITEMS } from "../models/catalog.mjs";
import { store } from "../settings.mjs";
import { MODEL_FILES, removed, sparse } from "./scratch.mjs";

const top = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-cli-")), folder = path.join(top, "models"), seen = path.join(top, "seen.jsonl");
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const IQ4 = "Qwen4-35B-A3B-UD-IQ4_XS", HEAD = "Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf", VISION = "Qwen4-35B-A3B-GGUF/mmproj-F16.gguf";
const alive = pid => { try { process.kill(pid, 0); return true; } catch { return false; } };
const until = async (test, what) => { for (let i = 0; i < 300; i++, await sleep(50)) if (await test()) return; throw new Error(`waited in vain for ${what}`); };
/** The repository's stand-in, in the command's own process: every file answered 404; with GET_SIZE set, that many bytes of
 *  zeros from where a range asks, in 20 pieces over GET_MS ms, ended where the download is stopped. */
async function repository(url, { headers = {}, signal } = {}) {
    if (!process.env.GET_SIZE) return { ok: false, status: 404, headers: {} };
    const { Readable } = await import("node:stream"), size = +process.env.GET_SIZE, from = +(/^bytes=(\d+)-$/.exec(headers.range ?? "")?.[1] ?? 0);
    const each = Math.max(1, Math.ceil((size - from) / 20)), body = Readable.from((async function* () {
        for (let at = from; at < size; at += each) { await new Promise(resolve => setTimeout(resolve, +process.env.GET_MS / 20)); yield Buffer.alloc(Math.min(each, size - at)); }
    })());
    signal?.addEventListener("abort", () => body.destroy(new Error("aborted")), { once: true });
    return { ok: true, status: from ? 206 : 200, headers: from ? { "content-range": `bytes ${from}-${size - 1}/${size}` } : {}, body };
}
/** The JSON lines of a command's output that are whole, each read. */
const lines = text => text.split("\n").slice(0, -1).map(line => JSON.parse(line));
/** The events' names in their order, each run of one name once. */
const phases = events => events.map(e => e.event).filter((e, i, all) => e !== all[i - 1]);
try {
    sparse(folder, Object.fromEntries(Object.entries(MODEL_FILES).filter(([name]) => name.includes("IQ4_XS"))));
    // The settings the app would have written: a context and a port of its own.
    const port = await new Promise(resolve => { const s = net.createServer().listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => resolve(p)); }); });
    fs.mkdirSync(path.join(top, "Keyhole"));
    fs.writeFileSync(path.join(top, "Keyhole", "settings.json"), JSON.stringify({ v: 2, context: 65536, port, models: folder, switches: [{ name: "KEYHOLE_HEAD_SEEN", value: "0" }] }));
    const settings = store(path.join(top, "Keyhole", "settings.json")).get(), pc = { ram: 34e9, gpu: { name: "a card", bytes: 16 * 2 ** 30 } };

    // 1. A name: a start's word, or a file's name in its first mode, in any case of letters.
    assert.deepEqual(["qwen4-35b-iq4xs", IQ4.toLowerCase(), "Qwen3.8-Flash-Next-IQ4_NL", "qwen-exact"].map(n => startOf(n).word), ["qwen4-35b-iq4xs", "qwen4-35b-iq4xs", "qwen", "qwen-exact"]);
    assert.throws(() => startOf("gpt"), /^Error: there is no model gpt: keyhole-cli list names them$/);
    assert.throws(() => startOf(undefined), /^Error: which model\? keyhole-cli list names them$/);

    // 2. What a start is planned from: a flag, else the caller's variable, else the app's setting, else this PC's default.
    const start = startOf(IQ4), of = given => { const { KEYHOLE_CTX, KEYHOLE_PORT, KEYHOLE_HEAD_SEEN } = choices(start, { settings, pc, env: {}, ...given }).vars; return [KEYHOLE_CTX, KEYHOLE_PORT, KEYHOLE_HEAD_SEEN]; };
    assert.deepEqual(of({}), ["65536", String(port), "0"]);
    assert.deepEqual(of({ env: { KEYHOLE_CTX: "49152", PATH: "x" } }), ["49152", String(port), "0"]);
    assert.deepEqual(of({ env: { KEYHOLE_CTX: "49152" }, flags: { KEYHOLE_CTX: "8192", KEYHOLE_PORT: "9000" } }), ["8192", "9000", "0"]);
    const fresh = choices(start, { settings: store(path.join(top, "none.json")).get(), pc, env: {} }).vars;
    assert.deepEqual([fresh.KEYHOLE_CTX, fresh.KEYHOLE_MODELS, +fresh.KEYHOLE_RAM_GB >= 8], ["131072", path.join(KEYHOLE, "models"), true]);
    assert.equal(choices(startOf("qwen"), { settings: { ...settings, context: 524288 }, pc, env: {} }).vars.KEYHOLE_CTX, "131072", "a context the file does not take is not the setting's");
    for (const flags of [{ KEYHOLE_CTX: "1000" }, { KEYHOLE_CTX: "many" }, { KEYHOLE_CTX: "600000" }]) assert.throws(() => choices(start, { settings, pc, env: {}, flags }), /is a whole number of tokens from 4096 to 524288/);
    assert.throws(() => choices(start, { settings, pc, env: {}, flags: { KEYHOLE_PORT: "80" } }), /the port is a whole number from 1024 to 65535/);

    // 3. The list, as a program reads it: every file of the catalog once, with what is here.
    const list = models({ settings, pc, env: { KEYHOLE_CTX: "300000" } }); // a variable for one start is not the list's
    assert.deepEqual(list.models.map(m => m.name), FILES.map(f => f.id));
    assert.deepEqual(list.models.filter(m => m.installed).map(m => m.name), [IQ4]);
    const { ram_gb, quant, ...row } = list.models.find(m => m.name === IQ4);
    assert.deepEqual(row, { name: IQ4, family: "Qwen4-35B-A3B", size: 32036540704, installed: true, url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF", made_from: null,
        context: 65536, context_max: 524288, fits: true, modes: [{ word: "qwen4-35b-iq4xs", name: "Exact" }] });
    assert.deepEqual([list.folder, ram_gb >= 8], [folder, true]);
    const made = list.models.find(m => m.name === "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL");
    assert.deepEqual([made.url, made.made_from], [null, "Qwen4-35B-A3B-Q8_0"]);
    assert.equal(models({ settings, pc: null, env: {} }).models[0].fits, null);

    // The command itself, with the scripted engine in the engine's place and no repository to download from: each run a
    // process of its own, its settings the ones above. A line on its standard input is Ctrl+C in its terminal.
    const runner = path.join(top, "runner.mjs"), fake = path.join(import.meta.dirname, "fake.mjs");
    fs.writeFileSync(runner, `import { main } from ${JSON.stringify(pathToFileURL(path.join(KEYHOLE, "app", "cli.mjs")).href)};\nprocess.stdin.on("data", () => process.emit("SIGINT")).unref();\n`
        + `main(process.argv.slice(2), { engine: [process.execPath, ${JSON.stringify(fake)}], get: ${repository} }).then(code => (process.exitCode = code), e => { console.error(e.message); process.exitCode = 1; });\n`);
    const env = { ...Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith("KEYHOLE_"))), HOME: top,
        ...(process.platform === "win32" ? { LOCALAPPDATA: top } : { XDG_DATA_HOME: top }), KEYHOLE_RIG_HELD: "1", FAKE_SEEN: seen, FAKE_LOAD_MS: "200" };
    const run = (args, more = {}) => {
        const child = spawn(process.execPath, [runner, ...args], { env: { ...env, ...more }, stdio: ["pipe", "pipe", "pipe"], windowsHide: true }), r = { child, out: "", err: "" };
        child.stdout.setEncoding("utf8").on("data", chunk => (r.out += chunk));
        child.stderr.setEncoding("utf8").on("data", chunk => (r.err += chunk));
        r.ended = new Promise(resolve => child.on("close", resolve));
        return r;
    };
    const whole = async (args, more) => { const r = run(args, more); return [await r.ended, r.out, r.err]; };
    const answers = () => fetch(`http://127.0.0.1:${port}/v1/models`, { signal: AbortSignal.timeout(500) }).then(res => res.ok, () => false);

    let [code, out, err] = await whole(["list", "--json"]);
    assert.deepEqual([code, err, JSON.parse(out).models.filter(m => m.installed).map(m => m.name)], [0, "", [IQ4]]);
    [code, out] = await whole(["list"]);
    assert.ok(code === 0 && new RegExp(`^${IQ4} +32\\.0 GB  yes   experts IQ4_XS`, "m").test(out) && out.trim().endsWith(`The models' folder: ${folder}`), out);
    // The command a terminal finds in Keyhole's folder: keyhole-cli.cmd on Windows, which cmd runs, the shell script keyhole-cli elsewhere.
    const [program, before] = WINDOWS ? [process.env.ComSpec ?? "cmd.exe", ["/d", "/c", path.join(KEYHOLE, "keyhole-cli.cmd")]] : [path.join(KEYHOLE, "keyhole-cli"), []];
    const command = spawnSync(program, [...before, "list", "--json"], { encoding: "utf8", env: { ...env, KEYHOLE_MODELS: folder }, windowsHide: true });
    assert.equal(command.status, 0, command.stderr || String(command.error));
    assert.equal(command.stderr, "");
    assert.deepEqual(JSON.parse(command.stdout).models.filter(m => m.installed).map(m => m.name), [IQ4]);
    if (!WINDOWS) {
        const xdg = path.join(top, "xdg-data"), common = pathToFileURL(path.join(KEYHOLE, "app", "common.mjs")).href;
        const data = spawnSync(process.execPath, ["--input-type=module", "-e", `import { DATA } from ${JSON.stringify(common)}; console.log(JSON.stringify(DATA));`],
            { encoding: "utf8", env: { ...env, HOME: top, XDG_DATA_HOME: xdg, LOCALAPPDATA: "" } });
        assert.equal(JSON.parse(data.stdout), path.join(xdg, "Keyhole"), "Linux app data follows XDG_DATA_HOME");
    }
    for (const args of [[], ["--help"], ["list", "x"], ["serve", IQ4, "x"], ["make"], ["serve", IQ4, "--fast"], ["serve", IQ4, "--json"], ["list", "--lan"]]) assert.deepEqual((await whole(args)).slice(0, 2), [2, ""], args.join(" "));
    assert.deepEqual(await whole(["serve", IQ4, "--ctx"]), [1, "", "--ctx needs a value after it\n"]);
    assert.deepEqual(await whole(["serve", "qwen4-35b-q5km"]), [1, "", `Qwen4-35B-A3B-UD-Q5_K_M is not in ${folder}: keyhole-cli pull Qwen4-35B-A3B-UD-Q5_K_M brings it\n`]);

    // 4. A serve: the app's start of the file, flag for flag, the engine's lines on the command's own output, without the
    // app's switches; the parts that are not here said; asked to stop, the engine ends and the status is 0.
    let r = run(["serve", IQ4, "--ctx", "8192"]);
    await until(answers, "the engine's answer");
    const [first] = fs.readFileSync(seen, "utf8").trim().split("\n").map(line => JSON.parse(line));
    assert.deepEqual([first.args[0], first.args.slice(-4)], [path.join(folder, "Qwen4-35B-A3B-UD-GGUF", `${IQ4}-00001-of-00002.gguf`), ["--port", String(port), "--ctx", "8192"]]);
    assert.deepEqual([first.env.KEYHOLE_SAMPLING, first.env.KEYHOLE_PARK, first.env.KEYHOLE_HEAD_SEEN, first.env.KEYHOLE_TURNS, first.env.KEYHOLE_TIMES], ["model", "2", "0", undefined, undefined]);
    r.child.stdin.write("\n");
    assert.deepEqual([await r.ended, alive(first.pid)], [0, false]);
    assert.ok(r.out.includes("serving ") && r.err.includes("the engine stops as asked"), r.out + r.err);
    assert.ok(r.err.includes(`the drafting head is not here, so replies come slower: keyhole-cli pull ${IQ4} brings it`) && r.err.includes("the vision file is not here, so the model does not see pictures"), r.err);
    // A real SIGTERM is also handled: the serving process ends cleanly and its engine is gone. (Windows has no signals:
    // Node ends a process there at once, which is the caller that ends it hard, below.)
    if (!WINDOWS) {
        r = run(["serve", IQ4]);
        await until(answers, "the SIGTERM test engine's answer");
        const termPid = JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1)).pid;
        r.child.kill("SIGTERM");
        assert.deepEqual([await r.ended, alive(termPid)], [0, false]);
        assert.equal(await answers(), false, "the server's port is released");
    }
    // To the network's other devices too: the engine is given a key, which the command says with this PC's address there;
    // it is kept, so that the next start has the same, and the app's own setting stays off. A caller's own key goes first.
    const file = path.join(top, "Keyhole", "settings.json"), lan = async more => {
        r = run(["serve", IQ4, "--lan"], more);
        await until(answers, "the engine's answer");
        r.child.stdin.write("\n");
        assert.equal(await r.ended, 0);
        const key = JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1)).env.KEYHOLE_LAN_KEY;
        assert.ok(r.err.includes(`other devices on the network reach it at http://${await address()}:${port}/v1, with the API key ${key}\n`), r.err);
        return key;
    };
    const key = await lan(), kept = JSON.parse(fs.readFileSync(file, "utf8"));
    assert.match(key, /^[A-Za-z0-9_-]{32}$/);
    assert.deepEqual([first.env.KEYHOLE_LAN_KEY, kept.lanKey, kept.lan, await lan(), await lan({ KEYHOLE_LAN_KEY: "a-key-of-the-callers" })], [undefined, key, false, key, "a-key-of-the-callers"]);
    // Its caller ends it hard, as a program that starts engines may: the engine's watcher stops the engine.
    r = run(["serve", IQ4]);
    await until(answers, "the second engine's answer");
    const pid = JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1)).pid;
    r.child.kill("SIGKILL");
    await until(() => !alive(pid), "the engine's end after its caller's");
    // An engine that ends by itself gives its status.
    [code, out] = await whole(["serve", IQ4], { FAKE_END_MS: "100" });
    assert.ok(code === 1 && out.includes("Error: the device was lost"), `${code}: ${out}`);

    // 5. A pull: what is here is left, then the first part a start lacks is asked for; its failure is the command's.
    sparse(folder, { [HEAD]: 2006805984 });
    [code, out, err] = await whole(["pull", IQ4]);
    assert.deepEqual([code, out, err.split("\n")[0], err.trim().split("\n").at(-1)], [1, "", `${IQ4} is here`, "the server answered 404 for mmproj-F16.gguf"]);
    // With every part here, the head's 4-bit copy is made by the engine (this one makes nothing): a start does without it.
    sparse(folder, { [VISION]: 899283200 });
    [code, out, err] = await whole(["pull", "qwen4-35b-iq4xs"]);
    assert.ok(code === 0 && /^mtp-Qwen4-35B-A3B-Q4_0 was not made, and replies come a little slower without it: /m.test(err) && err.trim().endsWith(`keyhole-cli serve ${IQ4} starts it`), err);

    // 6. A pull's progress as JSON lines on standard output and nothing else there (docs/other-tools.md): its files and
    // bytes first, the phases in order, bytes that add up to the totals, a download stopped and then resumed from its
    // part, files here already, a make's steps, a failure's event and status.
    [code, out, err] = await whole(["pull", "nothing", "--json"]);
    assert.deepEqual([code, lines(out), err], [1, [{ event: "error", message: "there is no model nothing: keyhole-cli list names them", stopped: false, exit_code: 1 }], "there is no model nothing: keyhole-cli list names them\n"]);
    // Flash-Next's 4-bit file, its second part here, its first (10.9 MB) to come, and its head and vision file.
    const FLASH = "Qwen3.8-Flash-Next-IQ4_NL", flash = FILES.find(f => f.id === FLASH), [one, two] = flash.shards;
    sparse(folder, { [`${flash.folder}/${two.name}`]: two.size });
    const part = path.join(folder, flash.folder, `${one.name}.part`), extras = ["mtp-Qwen3.8-Flash-Next-Q4_0", "mmproj-Qwen3.8-Flash-Next-Q8_0"].map(id => ITEMS.find(i => i.id === id));
    const fromNothing = [two.size, one.size + extras[0].shards[0].size + extras[1].shards[0].size];
    r = run(["pull", FLASH, "--json"], { GET_SIZE: String(one.size), GET_MS: "8000" });
    await until(() => lines(r.out).some(e => e.event === "downloading" && e.done > 0), "the download's first bytes");
    r.child.stdin.write("\n"); // stopped: what came is kept
    assert.equal(await r.ended, 1);
    let events = lines(r.out), [begun] = events;
    assert.deepEqual(begun.files.map(f => [f.index, f.name, f.item, f.role, f.required, f.how, f.bytes, f.bytes_done]), [[1, one.name, FLASH, "model", true, "download", one.size, 0],
        [2, two.name, FLASH, "model", true, "present", two.size, two.size], ...extras.map((x, i) => [3 + i, x.shards[0].name, x.id, x.kind, true, "download", x.shards[0].size, 0])]);
    assert.deepEqual([begun.event, begun.model, begun.mode, begun.folder, begun.file_count, begun.bytes_total, begun.bytes_done, begun.bytes_to_download, begun.files[1].path],
        ["start", FLASH, "qwen", folder, 4, fromNothing[0] + fromNothing[1], fromNothing[0], fromNothing[1], path.join(folder, flash.folder, two.name)]);
    assert.deepEqual([phases(events), events.at(-1), r.err], [["start", "downloading", "error"],
        { event: "error", message: "stopped: the next pull goes on from what came", stopped: true, index: 1, file_count: 4, name: one.name, item: FLASH, exit_code: 1 }, "stopped: the next pull goes on from what came\n"]);
    const came = fs.statSync(part).size;
    assert.ok(came > 0 && came < one.size && came >= events.at(-2).done, `${came} bytes came`);
    // Again: the download goes on from the part, its bytes counted from there to the file's size, then its check, which
    // fails (these bytes are not the file's), and the part is deleted.
    [code, out, err] = await whole(["pull", FLASH, "--json"], { GET_SIZE: String(one.size), GET_MS: "2000" });
    events = lines(out);
    const fetched = events.filter(e => e.event === "downloading"), checked = events.filter(e => e.event === "checking");
    assert.deepEqual([code, phases(events), err], [1, ["start", "downloading", "checking", "error"], `${one.name} is not the file expected (its SHA-256 differs), so it was deleted: start the download again\n`]);
    assert.deepEqual([events[0].files[0].bytes_done, events[0].bytes_done, events[0].bytes_to_download], [came, fromNothing[0] + came, fromNothing[1] - came]);
    assert.ok(fetched.length >= 4, `${fetched.length} downloading events in 2 s`);
    assert.deepEqual([fetched[0].done, fetched.at(-1).done, fetched.at(-1).bytes_done], [came, one.size, fromNothing[0] + one.size]);
    for (const [i, e] of fetched.entries()) {
        assert.deepEqual([e.index, e.name, e.total, e.unit, e.bytes_total, e.bytes_done - e.done, typeof e.rate], [1, one.name, one.size, "bytes", begun.bytes_total, fromNothing[0], "number"]);
        assert.ok(i === 0 || e.done >= fetched[i - 1].done, "the bytes only grow");
    }
    assert.ok(checked.every(e => e.total === one.size && e.done <= e.total && e.unit === "bytes" && e.bytes_done === fromNothing[0] + one.size), JSON.stringify(checked));
    assert.ok(events.filter(e => e.event !== "error").every((e, i, a) => typeof e.files_done === "number" && e.files_done >= (a[i - 1]?.files_done ?? 0)), out); // never fewer
    assert.deepEqual([events.at(-1).stopped, events.at(-1).index, fs.existsSync(part)], [false, 1, false]);
    // UD-IQ4_XS with its head and vision file here (5. left them): each told as here, then the head's 4-bit copy made, in
    // the engine's steps, and checked; it is not the file (the scripted engine's), so the pull goes on without it, and ends
    // well.
    [code, out, err] = await whole(["pull", IQ4, "--json"], { FAKE_MAKE_MS: "1500" });
    events = lines(out);
    const small = ITEMS.find(i => i.id === "mtp-Qwen4-35B-A3B-Q4_0").shards[0], all = events[0].bytes_total;
    assert.deepEqual([code, err, phases(events)], [0, "", ["start", "file_done", "making", "checking", "file_failed", "done"]]);
    assert.deepEqual(events[0].files.map(f => [f.item, f.role, f.required, f.how]), [[IQ4, "model", true, "present"], [IQ4, "model", true, "present"],
        ["mtp-Qwen4-35B-A3B-Q8_0", "head", true, "present"], ["mmproj-F16", "vision", true, "present"], ["mtp-Qwen4-35B-A3B-Q4_0", "head", false, "make"]]);
    assert.deepEqual([all, events[0].bytes_done, events[0].bytes_to_download], [events[0].files.reduce((n, f) => n + f.bytes, 0), all - small.size, 0]);
    assert.deepEqual(events.filter(e => e.event === "file_done").map(e => [e.index, e.how, e.bytes_done]), [1, 2, 3, 4].map(i => [i, "present", all - small.size]));
    const steps = events.filter(e => e.event === "making");
    assert.ok(steps.every((e, i) => e.index === 5 && e.unit === "tensors" && [0, 3].includes(e.total) && (i === 0 || e.done >= steps[i - 1].done)) && steps.some(e => e.done > 0), JSON.stringify(steps));
    assert.ok(events.filter(e => e.event === "checking").every(e => e.index === 5 && e.total === small.size), out);
    const [lost, end] = events.slice(-2);
    assert.deepEqual([lost.index, lost.name, lost.required, lost.bytes_done], [5, small.name, false, all - small.size]);
    assert.match(lost.message, /^the file made is not the bytes expected/);
    assert.deepEqual(end, { event: "done", model: IQ4, file_count: 5, files_done: 4, bytes_done: all - small.size, bytes_total: all, failed: [small.name], exit_code: 0 });
    // The files finished, of file_count, on every line: the four here from the start, none added by the copy that failed.
    assert.deepEqual([...new Set(events.map(e => e.files_done))], [4]);

    // 7. A file whose second part another file here has, the same bytes by the catalog (Swift's IQ4_XS and unsloth's
    // UD-IQ4_XS, one n-gram table): its own word and name, that part told as "link" before anything comes and "linked"
    // once it is here, nothing downloaded, one file under the two names; and the other way round, the stock file's part
    // linked from Swift's. Then a serve of it, with the stock model's head and vision file.
    const SWIFT = "Swift-Qwen4-35B-A3B-IQ4_XS", swift = FILES.find(f => f.id === SWIFT), iq4 = FILES.find(f => f.id === IQ4);
    const ino = file => fs.statSync(file, { bigint: true }).ino, second = f => path.join(folder, f.folder, f.shards[1].name);
    assert.deepEqual([startOf("qwen4-35b-swift").file.id, startOf(SWIFT.toLowerCase()).word, swift.shards[1].sha256 === iq4.shards[1].sha256], [SWIFT, "qwen4-35b-swift", true]);
    sparse(folder, { [`${swift.folder}/${swift.shards[0].name}`]: swift.shards[0].size });
    [code, out, err] = await whole(["pull", "qwen4-35b-swift", "--json"], { FAKE_MAKE_MS: "200" });
    events = lines(out);
    assert.deepEqual([code, err, events[0].files.slice(0, 2).map(f => [f.item, f.how, f.bytes_done]), events[0].bytes_to_download,
        events.filter(e => e.event === "file_done").slice(0, 2).map(e => [e.index, e.how]), ino(second(swift)) === ino(second(iq4)), events.at(-1).event],
        [0, "", [[SWIFT, "present", swift.shards[0].size], [SWIFT, "link", 0]], 0, [[1, "present"], [2, "linked"]], true, "done"]);
    fs.rmSync(second(iq4));
    [code, out, err] = await whole(["pull", IQ4, "--json"], { FAKE_MAKE_MS: "200" });
    events = lines(out);
    assert.deepEqual([code, events[0].files[1].how, events.find(e => e.event === "file_done" && e.index === 2)?.how, ino(second(iq4)) === ino(second(swift))], [0, "link", "linked", true]);
    assert.deepEqual(models({ settings, pc, env: {} }).models.filter(m => m.installed).map(m => [m.name, m.modes.map(x => x.word)]), [[IQ4, ["qwen4-35b-iq4xs"]], [SWIFT, ["qwen4-35b-swift"]]]);
    r = run(["serve", "qwen4-35b-swift", "--ctx", "8192"]);
    await until(answers, "the engine's answer for Swift");
    const served = JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1)), arg = flag => served.args[served.args.indexOf(flag) + 1];
    r.child.stdin.write("\n");
    assert.deepEqual([await r.ended, served.args[0], arg("--head"), arg("--vision"), served.env.KEYHOLE_HEAD_LIST, served.env.KEYHOLE_HALVES],
        [0, path.join(folder, swift.folder, swift.shards[0].name), path.join(folder, HEAD), path.join(folder, VISION), "65536", "0"]); // the settings here say KEYHOLE_HEAD_SEEN=0
    // Swift's other files: each word names its file, each second part is unsloth's of the same packing, and its 8-bit file's
    // part is linked from the stock 8-bit file's (another n-gram table than UD-IQ4_XS's) by a pull of its exact word.
    const words = { "qwen4-35b-swift-exact": "Q8_0", "qwen4-35b-swift-q5km": "UD-Q5_K_M", "qwen4-35b-swift-q4km": "UD-Q4_K_M", "qwen4-35b-swift-q4kxl": "UD-Q4_K_XL",
        "qwen4-35b-swift-q5kxl": "UD-Q5_K_XL", "qwen4-35b-swift-q6kxl": "UD-Q6_K_XL" };
    for (const [word, quant] of Object.entries(words)) {
        const f = startOf(word).file, stock = FILES.find(x => x.id === `Qwen4-35B-A3B-${quant}`);
        assert.deepEqual([f.id, f.shards[1].sha256, f.shards[1].size], [`Swift-Qwen4-35B-A3B-${quant.replace(/^UD-/, "")}`, stock.shards[1].sha256, stock.shards[1].size], word);
    }
    const q8 = FILES.find(f => f.id === "Qwen4-35B-A3B-Q8_0"), swift8 = startOf("qwen4-35b-swift-exact").file;
    sparse(folder, { [`${q8.folder}/${q8.shards[1].name}`]: q8.shards[1].size, [`${swift8.folder}/${swift8.shards[0].name}`]: swift8.shards[0].size });
    [code, out, err] = await whole(["pull", "qwen4-35b-swift-exact", "--json"]);
    events = lines(out);
    assert.deepEqual([code, err, events[0].mode, events[0].files.map(f => [f.item, f.how]), events.filter(e => e.event === "file_done").map(e => e.how), ino(second(swift8)) === ino(second(q8))],
        [0, "", "qwen4-35b-swift-exact", [[swift8.id, "present"], [swift8.id, "link"], ["mtp-Qwen4-35B-A3B-Q8_0", "present"], ["mmproj-F16", "present"]], ["present", "linked", "present", "present"], true]);

    // 7. A tune (app/tune/command.mjs): the start's file and flags at a context of 32,768 unless --ctx says another, no
    // vision file; with --json the engine's lines passed through as they are, without it short lines on standard error;
    // a report to share with --share; --check and --forget; a stop that changes nothing; refused while an engine answers,
    // on the battery, and where the file is not one a tune covers; without a name, the app's own start. A serve passes the
    // engine's tune line through as it is.
    {
        const tunes = path.join(top, "tune.json"), T = { FAKE_TUNE: tunes, FAKE_TUNE_MS: "300", KEYHOLE_TEST_BATTERY: "0" }, tuneKept = () => JSON.parse(fs.readFileSync(tunes, "utf8"));
        const lastSeen = () => JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1));
        fs.writeFileSync(tunes, JSON.stringify({ untuned: "none", driver: "D2" }));
        for (const args of [["tune", IQ4, "--check", "--forget"], ["tune", IQ4, "--share", "--json"], ["tune", IQ4, "--forget", "--share"], ["serve", IQ4, "--check"], ["list", "--share"], ["tune", IQ4, "x"]])
            assert.deepEqual((await whole(args, T)).slice(0, 2), [2, ""], args.join(" "));
        [code, out, err] = await whole(["tune", IQ4, "--json"], T);
        events = lines(out);
        assert.deepEqual([code, phases(events), err], [0, ["start", "searching", "deciding", "verdict", "done"], ""]);
        assert.equal(out, events.map(e => JSON.stringify(e) + "\n").join(""), "the engine's lines, as they are");
        assert.deepEqual([events[0].card.name, events[0].card.driver, events.at(-2).state, tuneKept().entry.state], ["AMD Radeon RX 7900 GRE", "D2", "tuned", "tuned"]);
        let asked = lastSeen(), arg = name => asked.tune[asked.tune.indexOf(name) + 1];
        assert.deepEqual([asked.tune[0], asked.tune[1], arg("--ctx"), asked.tune.at(-1), asked.tune.includes("--vision"), asked.env.KEYHOLE_SAMPLING, asked.env.KEYHOLE_HEAD_SEEN, !!asked.env.KEYHOLE_STOP],
            [path.join(folder, "Qwen4-35B-A3B-UD-GGUF", `${IQ4}-00001-of-00002.gguf`), "--warm", "32768", "--json", false, "model", "0", true]);
        assert.ok(fs.existsSync(path.resolve(KEYHOLE, arg("--warm"))), arg("--warm"));
        // Without --json: the start's sentence, the progress, the verdict's sentence, on standard error; --ctx as asked.
        [code, out, err] = await whole(["tune", IQ4, "--ctx", "8192"], { ...T, FAKE_TUNE_VERDICT: "checked" });
        asked = lastSeen();
        assert.deepEqual([code, out, arg("--ctx")], [0, "", "8192"]);
        assert.ok(err.startsWith(`tune: ${IQ4} (AMD Radeon RX 7900 GRE, driver D2) searches this card's kernel shapes`) && err.includes("tune: searching: kernel 0 of 106\n")
            && err.includes("tune: deciding: tokens 0 of 14,070\n") && err.endsWith("tune: the defaults are best here: writing -0.1% (noise 0.3%), reading -1.4% (noise 0.4%) of the GPU's time saved\n"), err);
        // --share: the report and its link, after the tune; no path and no name of the person's.
        [code, out, err] = await whole(["tune", IQ4, "--share"], T);
        const link = out.trim().split("\n").at(-1), form = new URL(link);
        assert.ok(code === 0 && out.startsWith(`# Tune result: AMD Radeon RX 7900 GRE, IQ4_XS, Keyhole `) && out.includes("| Writing | **+3.10%** | 0.29% | 134 | yes | yes |"), out);
        assert.deepEqual([form.origin + form.pathname, form.searchParams.get("template"), form.searchParams.get("body").includes("`keyhole-cli tune`")], ["https://github.com/iTroy0/Keyhole/issues/new", "tune.md", true]);
        for (const own of [os.homedir(), os.userInfo().username, top]) assert.ok(!out.slice(0, out.indexOf(link)).includes(own) && !decodeURIComponent(link).includes(own), own);
        // The verdict by intervals: a part undecided keeps its defaults while the other is kept, after the session went on (a
        // total that grew); the report says each part's decision and the rounds more. Could not tell: the engine's sentence as
        // it is, nothing written.
        [code, out] = await whole(["tune", IQ4, "--share"], { ...T, FAKE_TUNE_VERDICT: "tuned-one", FAKE_TUNE_GROW: "1" });
        assert.ok(code === 0 && out.includes("| Reading | **+0.60%** | 0.43% | 18 | no | no |") && out.includes("| Writing | **+3.10%** | 0.29% | 134 | yes | yes |")
            && out.includes("; the session went on for 1 round more, a part being undecided") && out.includes("reading could not be told from 2% and keeps its defaults") && out.includes('"extensions":1'), out);
        const beforeNone = fs.readFileSync(tunes, "utf8");
        [code, out, err] = await whole(["tune", IQ4], { ...T, FAKE_TUNE_VERDICT: "none" });
        assert.ok(code === 0 && err.endsWith("tune: could not tell: writing -0.1% \u00b1 5.2%, reading -1.4% \u00b1 6.1% of the GPU's time saved: the interval spans 2%; nothing changed. Other programs at work make it wider: close them and tune again\n"), err);
        assert.equal(fs.readFileSync(tunes, "utf8"), beforeNone);
        // --check judges the saved tune again: one step, no search; --forget takes it out; a check then has nothing to judge.
        [code, out] = await whole(["tune", IQ4, "--check", "--json"], T);
        events = lines(out);
        assert.deepEqual([code, phases(events), events[0].mode, events[0].steps, events.at(-2).searched, lastSeen().tune.includes("--check")], [0, ["start", "deciding", "verdict", "done"], "check", 1, null, true]);
        [code, out, err] = await whole(["tune", IQ4, "--forget"], T);
        assert.deepEqual([code, out, err, tuneKept().entry, lastSeen().tune.slice(1)], [0, "", `tune: this card's tune of ${IQ4} is forgotten: the defaults run\n`, null, ["--forget", "--json"]]);
        [code, out, err] = await whole(["tune", IQ4, "--check", "--json"], T);
        assert.deepEqual([code, lines(out).map(e => e.event), err], [1, ["error"], "this card has no tune of this model to check: keyhole-cli tune makes one\n"]);
        // Stopped (Ctrl+C) in its search: the tune ends as the engine's does, an error that says so, the tune file as it was.
        const before = fs.readFileSync(tunes, "utf8");
        r = run(["tune", IQ4, "--json"], { ...T, FAKE_TUNE_MS: "20000" });
        await until(() => lines(r.out).some(e => e.event === "searching"), "the tune's search");
        r.child.stdin.write("\n");
        assert.equal(await r.ended, 1);
        assert.deepEqual([lines(r.out).at(-1), r.err, fs.readFileSync(tunes, "utf8")], [{ event: "error", message: "stopped during the search: nothing changed", stopped: true, exit_code: 1 }, "stopped during the search: nothing changed\n", before]);
        // Refused: on the battery, and while an engine answers on the app's port (the tune would time the GPU under it).
        assert.deepEqual(await whole(["tune", IQ4], { ...T, KEYHOLE_TEST_BATTERY: "1" }), [1, "", "this PC runs on its battery: plug it in first, then tune (on the battery the GPU's clocks are not those it runs at plugged in)\n"]);
        r = run(["serve", IQ4], T);
        await until(answers, "the engine's answer before a tune");
        assert.ok(r.out.split(/\r?\n/).includes("tune: this card (AMD Radeon RX 7900 GRE, driver D2) has no tuned kernel shapes for this model; keyhole-cli tune (a few minutes) may make it faster"), r.out);
        assert.deepEqual(await whole(["tune", IQ4], T), [1, "", `an engine answers on port ${port}: a tune runs with the engine stopped; stop it first, then tune\n`]);
        const failed = message => [{ event: "error", message, stopped: false, exit_code: 1 }];
        [code, out] = await whole(["tune", IQ4, "--json"], T);
        assert.deepEqual([code, lines(out)], [1, failed(`an engine answers on port ${port}: a tune runs with the engine stopped; stop it first, then tune`)]);
        r.child.stdin.write("\n");
        assert.equal(await r.ended, 0);
        // Without a name: the file the app would start (its settings' mode); a name the catalog has not is refused.
        const file7 = path.join(top, "Keyhole", "settings.json"), was7 = fs.readFileSync(file7, "utf8");
        fs.writeFileSync(file7, JSON.stringify({ ...JSON.parse(was7), mode: "qwen4-35b-iq4xs" }));
        [code, out] = await whole(["tune", "--json"], T);
        assert.deepEqual([code, lines(out)[0].model], [0, IQ4]);
        fs.writeFileSync(file7, was7);
        assert.deepEqual(await whole(["tune", "gpt"], T), [1, "", "there is no model gpt: keyhole-cli list names them\n"]);
        // With --json every failure is a JSON line on standard output as well, the command's own as the engine's: on the
        // battery, a name the catalog has not, a file that is not here, an engine that ends without its error line.
        for (const [args, more, message] of [[["tune", IQ4, "--json"], { KEYHOLE_TEST_BATTERY: "1" }, PLUG_IN], [["tune", "gpt", "--json"], {}, "there is no model gpt: keyhole-cli list names them"],
            [["tune", "qwen4-35b-q5km", "--json"], {}, `Qwen4-35B-A3B-UD-Q5_K_M is not in ${folder}: keyhole-cli pull Qwen4-35B-A3B-UD-Q5_K_M brings it`]]) {
            [code, out, err] = await whole(args, { ...T, ...more });
            assert.deepEqual([code, lines(out), err], [1, failed(message), `${message}\n`], args.join(" "));
        }
        [code, out, err] = await whole(["tune", IQ4, "--json"], { ...T, FAKE_TUNE_CRASH: "1" });
        assert.deepEqual([code, phases(lines(out)), lines(out).at(-1), err], [1, ["start", "searching", "error"], failed("the engine's tune ended with status 3 without saying why")[0], "the engine's tune ended with status 3 without saying why\n"]);
        // The engine's lines pass through as they are, a blank one and one that is not JSON among them, and a last line
        // without its newline; a total that grows comes as it is.
        [code, out] = await whole(["tune", IQ4, "--json"], { ...T, FAKE_TUNE_RAW: "1", FAKE_TUNE_GROW: "1" });
        const rawLines = out.split("\n");
        assert.deepEqual([code, rawLines.includes(""), rawLines.includes("not a JSON line"), JSON.parse(rawLines.at(-2)).event, rawLines.at(-1)], [0, true, true, "done", ""]);
        assert.deepEqual([...new Set(rawLines.filter(l => l.startsWith("{")).map(l => JSON.parse(l)).filter(e => e.event === "deciding").map(e => e.total))], [14070, 20000]);
        // The stop files of commands that ended hard are swept at a tune's start; a live process's stays.
        const stops = path.join(top, "Keyhole"), deadStop = path.join(stops, `tune-${spawnSync(process.execPath, ["-e", ""]).pid}-1.stop`), liveStop = path.join(stops, `tune-${process.pid}-7.stop`);
        for (const f of [deadStop, liveStop]) fs.writeFileSync(f, "");
        assert.equal((await whole(["tune", IQ4], { ...T, FAKE_TUNE_VERDICT: "checked" }))[0], 0);
        assert.deepEqual([fs.existsSync(deadStop), fs.existsSync(liveStop)], [false, true]);
        fs.rmSync(liveStop);
        // Who holds the rig, without waiting (engine/rig.mjs, `holder`), which the tune is refused by: nobody, a holder that
        // runs (said without when its process began), and none where its process has ended.
        const rigRoot = path.join(top, "rig-root"), lock = path.join(rigRoot, "results", "cache", "rig.lock");
        assert.equal(await holder(rigRoot), "");
        fs.mkdirSync(lock, { recursive: true });
        fs.writeFileSync(path.join(lock, "who"), `owner, since 10:00:00: serve (process ${process.pid}, began ${await began(process.pid)})\n`);
        assert.equal(await holder(rigRoot), `owner, since 10:00:00: serve (process ${process.pid})`);
        const ended = spawnSync(process.execPath, ["-e", ""]).pid;
        fs.writeFileSync(path.join(lock, "who"), `owner, since 10:00:00: serve (process ${ended})\n`);
        assert.equal(await holder(rigRoot), "");

    }
    // The command as a person types it, in Windows' own shell.
    if (process.platform === "win32") {
        const typed = spawnSync("cmd.exe", ["/d", "/c", path.join(KEYHOLE, "keyhole-cli.cmd"), "list", "--json", "--models", folder], { env, encoding: "utf8", windowsHide: true });
        assert.deepEqual([typed.status, JSON.parse(typed.stdout).folder], [0, folder], typed.stderr);
        const wrong = spawnSync("cmd.exe", ["/d", "/c", path.join(KEYHOLE, "keyhole-cli.cmd"), "serve", "nothing"], { env, encoding: "utf8", windowsHide: true });
        assert.deepEqual([wrong.status, wrong.stdout, wrong.stderr.trim()], [1, "", "there is no model nothing: keyhole-cli list names them"]);
    }
    console.log("ok: the list, names, a start's choices, a serve stopped, its caller ended, its engine's own end, a pull, a pull's JSON lines, a part linked both ways, a tune and its refusals");
} finally {
    await removed(top);
}
