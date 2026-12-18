// "Measure this PC" (app/bench.mjs): what a run of the engine prints read as the app reads it, a start's arguments turned
// into a run's, the report (its numbers beside the reference PC's, no path or name of the person's, GitHub's form filled
// in), and a measurement with the scripted engine (app/tests/fake.mjs): done, refused, failed, stopped, saved. No model,
// no GPU, no window:  node app/tests/bench.mjs
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { ISSUES, PIECE, PROMPT, REFERENCE, TOOL, WRITTEN, bencher, measurable, parse, report, runArgs } from "../bench.mjs";
import { APP, KEYHOLE } from "../common.mjs";
import { plan } from "../engine/modes.mjs";
import { MODEL_FILES, sparse } from "./scratch.mjs";

process.env.KEYHOLE_RIG_HELD = "1"; // the measurement's engine is the scripted one: no rig to wait for
const top = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-bench-")), models = path.join(top, "models"), was = { USERPROFILE: process.env.USERPROFILE, HOME: process.env.HOME };
const pc = { cpu: { name: "AMD Ryzen 7 7800X3D 8-Core Processor", threads: 16 }, gpu: { name: "AMD Radeon RX 7900 GRE", bytes: 17163091968, driver: "32.0.32029.2010" }, ram: 33913995264 };
try {
    // The lines the app reads, as the engine's run prints them (results of release 0.1.15, a written list cut short).
    const said = ["  RAM: 16.0 GB locked of the 16.0 asked for", "loaded in 12.1 s: 6305 experts in VRAM, room for 9322 in RAM (locked)",
        "written: [2477, 9363, 957, 348]", "prompt, in batches of up to 1354: 1354 tokens in 1.4 s = 951.20 tok/s", "written: 3000 tokens in 11.9 s = 252.61 tok/s",
        "  with the head: 713 passes, 4.21 tokens a pass; 2789 drafts made, 2287 kept"].join("\n");
    assert.deepEqual(parse(said), { vram: 6305, prompt: { tokens: 1354, rate: 951.2 }, written: { tokens: 3000, rate: 252.61 }, pass: 4.21 });
    assert.deepEqual(parse("nothing of it"), { vram: null, prompt: null, written: null, pass: null });

    // A start's arguments for `serve`, as a run's: the prompt after the warm-up, the tokens, the flags without the vision file.
    const made = plan("qwen4-35b-iq4xs", { KEYHOLE_CTX: "32768" });
    assert.ok(made.args.includes("--vision") || !fs.existsSync(path.join(KEYHOLE, "models")), "the start sees pictures where its vision file is here");
    const run = runArgs([...made.args.filter((a, i, all) => a !== "--vision" && all[i - 1] !== "--vision"), "--vision", "mmproj.gguf"], "P.bin", WRITTEN);
    assert.deepEqual(run.slice(0, 6), ["run", made.args[0], made.args[1], "P.bin", "--tokens", "3000"]);
    assert.equal(run.includes("--vision") || run.includes("mmproj.gguf"), false);
    assert.equal(run[run.indexOf("--ctx") + 1], "32768");
    assert.deepEqual(runArgs(["M", "W", "--ctx", "32768"], "T.bin", 32, PIECE).slice(-2), ["--batch", "300"]);

    // The report: each number beside the reference PC's, this PC's parts, no path and no name of the person's; GitHub's
    // form for a new issue under the benchmark template, its title and body the report's.
    const got = { writing: 180.42, pass: 4.1, prompt: 700.5, vram: 5000, tool: 650.25 };
    const r = report({ word: "qwen4-35b-iq4xs", got, pc, ram: 16, extra: ["KEYHOLE_X=1"] });
    assert.equal(r.title.replace(/Keyhole [\d.]+$/, "Keyhole V"), "Benchmark: AMD Radeon RX 7900 GRE, IQ4_XS, Keyhole V");
    assert.ok(r.text.includes("| Writing: the code reply of 3,000 tokens, tok/s | **180.4** | 274.4 |"), r.text);
    assert.ok(r.text.includes("| Tokens a pass (the drafting head) | **4.10** | 4.22 |"));
    assert.ok(r.text.includes("| Experts in VRAM, of 10,240 | **5,000** | 6,471 |"));
    const platform = process.platform === "linux" ? `Linux ${os.release()}` : "Windows ";
    assert.ok(r.text.includes(`AMD Radeon RX 7900 GRE, 16 GB, driver 32.0.32029.2010; AMD Ryzen 7 7800X3D 8-Core Processor (16 threads); 32 GB of RAM; ${platform}`));
    assert.ok(r.text.includes("; 16 GB of RAM locked for experts") && r.text.includes("Settings beyond the app's own: KEYHOLE_X=1"));
    for (const own of [os.homedir(), os.userInfo().username, top]) assert.ok(!r.text.includes(own) && !r.title.includes(own), own);
    const url = new URL(r.url);
    assert.equal(url.origin + url.pathname, ISSUES);
    assert.deepEqual([url.searchParams.get("template"), url.searchParams.get("title"), url.searchParams.get("body")], ["benchmark.md", r.title, r.text]);
    assert.ok(r.url.length < 8000, `${r.url.length} characters`);
    const other = report({ word: "qwen4-35b-q4km", got, pc: null }); // no reference, no parts read
    assert.ok(other.text.includes("| **180.4** | – |") && other.text.includes("This PC: GPU not read; CPU not read; RAM not read"));

    // With the scripted engine: no file here, nothing to measure; the IQ4_XS file put in place (sparse files of its sizes).
    assert.deepEqual(measurable(models), []);
    sparse(models, Object.fromEntries(Object.entries(MODEL_FILES).filter(([name]) => name.includes("IQ4_XS"))));
    fs.mkdirSync(path.join(models, "Qwen4-35B-A3B-GGUF"), { recursive: true });
    fs.writeFileSync(path.join(models, "Qwen4-35B-A3B-GGUF", "mtp-Qwen4-35B-A3B-Q4_0.gguf"), "the drafting head"); // a start drafts where its head is here
    assert.deepEqual(measurable(models), [{ word: "qwen4-35b-iq4xs", file: "Qwen4-35B-A3B-UD-IQ4_XS", reference: true }]);
    let serving = false, told = 0;
    const lines = [], steps = []; // each state and step the page is told, once each in a row
    const b = bencher({ root: KEYHOLE, engine: [process.execPath, path.join(import.meta.dirname, "fake.mjs")], folder: () => models, pc: () => pc, running: () => serving,
        tell: () => { told++; const j = b.view().job, now = j && `${j.state}${j.step ? ` ${j.step}` : ""}`; if (now && steps.at(-1) !== now) steps.push(now); }, say: line => lines.push(line), vars: () => ({ env: { KEYHOLE_MODELS: models, KEYHOLE_CTX: "32768" }, flags: [], extra: [] }) });
    assert.deepEqual(b.view(), { files: measurable(models), job: null });
    assert.throws(() => b.start("qwen"), e => e.status === 400);
    assert.throws(() => b.start("qwen4-35b-q5km"), e => e.status === 409 && /not downloaded/.test(e.message));
    serving = true;
    assert.throws(() => b.start("qwen4-35b-iq4xs"), e => e.status === 409 && /stop it first/.test(e.message));
    serving = false;
    assert.throws(() => b.save(), e => e.status === 409);
    await b.start("qwen4-35b-iq4xs");
    const job = b.view().job;
    assert.equal(job.state, "done", job.error);
    // The scripted engine writes 3,000 tokens in 12 s and reads a prompt in 1.4 s: the code prompt's 1,354 tokens and the
    // tool's 1,200, its load of the second run with more experts in VRAM, as a run with pieces of 300 has.
    assert.deepEqual(job.got, { writing: 250, pass: 4.2, prompt: 967.14, vram: 6305, tool: 857.14 });
    assert.deepEqual(job.ref, REFERENCE.words["qwen4-35b-iq4xs"]);
    assert.ok(job.report.text.includes("| **250.0** | 274.4 |"));
    assert.ok(lines.at(-1).startsWith("bench: Qwen4-35B-A3B-UD-IQ4_XS wrote 250 tok/s (4.2 tokens a pass)") && told >= 3);
    // What the page was told as the runs went: each run's load until its line "loaded in", then the run itself.
    assert.deepEqual(steps, ["waiting", "writing loading", "writing running", "reading loading", "reading running", "done"]);
    for (const f of [PROMPT, TOOL]) assert.ok(fs.statSync(path.join(KEYHOLE, f)).size > 0, f);
    // Save: the report as a file in the Downloads folder of the user's (here a scratch one), its title a heading.
    Object.assign(process.env, { USERPROFILE: top, HOME: top });
    fs.mkdirSync(path.join(top, "Downloads"));
    const saved = b.save();
    assert.equal(path.dirname(saved), path.join(top, "Downloads"));
    assert.match(path.basename(saved), /^Keyhole-benchmark-\d{4}-\d\d-\d\d-\d{4}\.md$/);
    assert.equal(fs.readFileSync(saved, "utf8"), `# ${job.report.title}\n\n${job.report.text}\n`);
    assert.equal(b.view().job.saved, saved);
    // A run that fails says the engine's last line; one stopped says so and keeps nothing. Its engine was asked to stop
    // through its stop file, as the app's engine is, so that it leaves the GPU nothing to wait on: not ended hard.
    process.env.FAKE_RUN_FAIL = "1";
    await b.start("qwen4-35b-iq4xs");
    assert.deepEqual([b.view().job.state, b.view().job.error], ["error", "the model's file could not be read"]);
    delete process.env.FAKE_RUN_FAIL;
    const stopped = path.join(top, "stopped.txt");
    process.env.FAKE_STOPPED = stopped;
    process.env.FAKE_RUN_MS = "5000";
    const under = b.start("qwen4-35b-iq4xs");
    assert.throws(() => b.start("qwen4-35b-iq4xs"), e => e.status === 409 && /already/.test(e.message));
    await new Promise(resolve => setTimeout(resolve, 300));
    assert.deepEqual([b.view().job.state, b.view().job.step], ["writing", "loading"]);
    const loadedAt = Date.now();
    while (b.view().job.step === "loading" && Date.now() - loadedAt < 5000) await new Promise(resolve => setTimeout(resolve, 50));
    assert.deepEqual([b.view().job.state, b.view().job.step], ["writing", "running"]); // the load over at half of FAKE_RUN_MS
    await b.stop();
    await under;
    assert.deepEqual([b.view().job.state, b.view().job.error, b.view().job.got], ["stopped", "", null]);
    assert.match(fs.existsSync(stopped) ? fs.readFileSync(stopped, "utf8") : "", /^asked \d+\n$/, "the stopped run's engine was not asked through its stop file");
    delete process.env.FAKE_RUN_MS;
    delete process.env.FAKE_STOPPED;

    // The app's host gone in the middle of a measurement (ended hard, as by the Task Manager): the engine does not run on,
    // and the rig the measurement held is freed at once by the engine's watcher (engine/watch.mjs). On Windows the engine
    // ends with the host's process (Node's job); elsewhere the watcher asks it to stop through its file. The host here is a
    // process of its own, with a Keyhole folder and rig of its own (no git: the rig is in its results/cache).
    const own = path.join(top, "keyhole"), pids = path.join(top, "pids.txt"), asked = path.join(top, "asked.txt"), lock = path.join(own, "results", "cache", "rig.lock");
    for (const f of [PROMPT, TOOL]) { fs.mkdirSync(path.dirname(path.join(own, f)), { recursive: true }); fs.copyFileSync(path.join(KEYHOLE, f), path.join(own, f)); }
    const runner = path.join(top, "host.mjs");
    fs.writeFileSync(runner, `import { bencher } from ${JSON.stringify(pathToFileURL(path.join(APP, "bench.mjs")).href)};
const [root, models, fake] = process.argv.slice(2);
bencher({ root, engine: [process.execPath, fake], folder: () => models, vars: () => ({ env: { KEYHOLE_MODELS: models, KEYHOLE_CTX: "32768" }, flags: [], extra: [] }) }).start("qwen4-35b-iq4xs");
setInterval(() => {}, 1000);
`);
    const env = { ...process.env, FAKE_RUN_MS: "120000", FAKE_PIDS: pids, FAKE_STOPPED: asked };
    delete env.KEYHOLE_RIG_HELD;
    const host = spawn(process.execPath, [runner, own, models, path.join(import.meta.dirname, "fake.mjs")], { env, stdio: "ignore", windowsHide: true });
    const alive = pid => { try { process.kill(pid, 0); return true; } catch { return false; } };
    let engine = 0;
    try {
        for (let i = 0; i < 200 && !(engine && fs.existsSync(path.join(lock, "who"))); i++) { await new Promise(resolve => setTimeout(resolve, 50)); engine = +(fs.existsSync(pids) ? fs.readFileSync(pids, "utf8").trim() : 0); }
        assert.ok(engine && alive(engine) && /: measure this PC \(process \d+/.test(fs.readFileSync(path.join(lock, "who"), "utf8")), "the measurement's engine under way, the rig held");
        const killed = Date.now();
        host.kill();
        for (let i = 0; i < 200 && (alive(engine) || fs.existsSync(lock)); i++) await new Promise(resolve => setTimeout(resolve, 50));
        assert.deepEqual([alive(engine), fs.existsSync(lock), fs.existsSync(asked) ? fs.readFileSync(asked, "utf8") : ""], [false, false, process.platform === "win32" ? "" : `asked ${engine}\n`],
            `${(Date.now() - killed) / 1000} s after the host was ended: its engine runs on or was not asked to stop, or the rig is held`);
    } finally {
        host.kill();
        if (engine && alive(engine)) process.kill(engine);
    }
    console.log("ok: a run read, a start's arguments as a run's, the report and its link, measured, refused, failed, stopped (asked through its file), saved; the host gone, its engine stopped and the rig freed");
} finally {
    for (const [k, v] of Object.entries(was)) if (v === undefined) delete process.env[k]; else process.env[k] = v;
    fs.rmSync(top, { recursive: true, force: true });
}
