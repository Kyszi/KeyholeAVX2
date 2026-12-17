// keyhole-cli (app/cli.mjs), with the scripted engine (app/tests/fake.mjs) and model files that take no disk: the list, the
// names a start takes, what a start is planned from (a flag over the caller's variable over the app's setting over this
// PC's default), a serve (its arguments and variables, a stop, a caller ended hard, an engine that ends by itself, what
// is refused) and a pull (what is here, what does not come, what is not made). No model, no GPU, no window, no outside
// request:  node app/tests/cli.mjs
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import "./pc32.mjs";
import { address } from "../engine/lan.mjs";
import { choices, models, startOf } from "../cli.mjs";
import { KEYHOLE, WINDOWS } from "../common.mjs";
import { FILES } from "../models/catalog.mjs";
import { store } from "../settings.mjs";
import { MODEL_FILES, removed, sparse } from "./scratch.mjs";

const top = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-cli-")), folder = path.join(top, "models"), seen = path.join(top, "seen.jsonl");
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const IQ4 = "Qwen4-35B-A3B-UD-IQ4_XS", HEAD = "Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf", VISION = "Qwen4-35B-A3B-GGUF/mmproj-F16.gguf";
const alive = pid => { try { process.kill(pid, 0); return true; } catch { return false; } };
const until = async (test, what) => { for (let i = 0; i < 300; i++, await sleep(50)) if (await test()) return; throw new Error(`waited in vain for ${what}`); };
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
        + `main(process.argv.slice(2), { engine: [process.execPath, ${JSON.stringify(fake)}], get: async () => ({ ok: false, status: 404, headers: {} }) }).then(code => (process.exitCode = code), e => { console.error(e.message); process.exitCode = 1; });\n`);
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

    // The command as a person types it, in Windows' own shell.
    if (process.platform === "win32") {
        const typed = spawnSync("cmd.exe", ["/d", "/c", path.join(KEYHOLE, "keyhole-cli.cmd"), "list", "--json", "--models", folder], { env, encoding: "utf8", windowsHide: true });
        assert.deepEqual([typed.status, JSON.parse(typed.stdout).folder], [0, folder], typed.stderr);
        const wrong = spawnSync("cmd.exe", ["/d", "/c", path.join(KEYHOLE, "keyhole-cli.cmd"), "serve", "nothing"], { env, encoding: "utf8", windowsHide: true });
        assert.deepEqual([wrong.status, wrong.stdout, wrong.stderr.trim()], [1, "", "there is no model nothing: keyhole-cli list names them"]);
    }
    console.log("ok: the list, names, a start's choices, a serve stopped, its caller ended, its engine's own end, a pull");
} finally {
    await removed(top);
}
