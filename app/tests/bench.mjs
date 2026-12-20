// "Measure this PC" (app/bench.mjs): what a run of the engine prints read as the app reads it, a start's arguments turned
// into a run's, the report (its numbers beside the reference PC's, no path or name of the person's, GitHub's form filled
// in), the verdict and where the time goes on real runs' lines (app/tests/bench-runs: the reference PC's, an RTX 3090's,
// one where other programs' VRAM overfilled it, an RTX 3070 Laptop GPU's), the results kept and what changed since, and a
// measurement with the scripted engine (app/tests/fake.mjs): done, refused, failed, stopped, saved, measured again. No
// model, no GPU, no window:  node app/tests/bench.mjs
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { ISSUES, LONG, LONG_TOKENS, PIECE, PROMPT, REFERENCE, TOOL, WRITTEN, bencher, measurable, othersNow, parse, report, runArgs } from "../bench.mjs";
import { MOST, history, since } from "../bench/history.mjs";
import { detail, unitsOf } from "../bench/lines.mjs";
import { EXPERTS, verdict } from "../bench/verdict.mjs";
import { where } from "../bench/where.mjs";
import { shapesOf } from "../tune/shapes.mjs";
import { APP, KEYHOLE } from "../common.mjs";
import { plan } from "../engine/modes.mjs";
import { MODEL_FILES, sparse } from "./scratch.mjs";

process.env.KEYHOLE_RIG_HELD = "1"; // the measurement's engine is the scripted one: no rig to wait for
const top = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-bench-")), models = path.join(top, "models"), was = { USERPROFILE: process.env.USERPROFILE, HOME: process.env.HOME };
const pc = { cpu: { name: "AMD Ryzen 7 7800X3D 8-Core Processor", threads: 16 }, gpu: { name: "AMD Radeon RX 7900 GRE", bytes: 17163091968, driver: "32.0.32029.2010" }, ram: 33913995264 };
const GIB = 2 ** 30, runOf = name => detail(fs.readFileSync(path.join(import.meta.dirname, "bench-runs", name), "utf8"));
const IQ4 = REFERENCE.words["qwen4-35b-iq4xs"], judge = (name, more = {}) => { const write = runOf(name); return verdict({ got: { writing: parse(fs.readFileSync(path.join(import.meta.dirname, "bench-runs", name), "utf8")).written?.rate ?? null }, ref: IQ4, write, ...more }); };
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
    // The kernel shapes the run's load took, as its lines say them (app/tune/shapes.mjs), in the report: shared numbers
    // compare only where they are known.
    const TUNED = "  tune: this card's own kernel shapes, tuned 2026-12-19 (writing +3.1%, reading +0.6% of the GPU's time saved, the noise 0.3% and 0.4%; KEYHOLE_TUNED=0: the defaults)";
    assert.deepEqual(shapesOf(`loaded in 1.0 s\n${TUNED}`), { state: "tuned", words: "this card's own, tuned 2026-12-19 (writing +3.1%, reading +0.6% of the GPU's time saved, the noise 0.3% and 0.4%)" });
    assert.deepEqual(shapesOf("  tune: the defaults are best on this card, checked 2026-12-19 (KEYHOLE_TUNED=0: the file left out)"), { state: "checked", words: "the defaults, which a tune on 2026-12-19 found best on this card" });
    assert.equal(shapesOf("tune: this card (Intel Arc A770, driver 1) has no tuned kernel shapes for this model; keyhole-cli tune (a few minutes) may make it faster").state, "none");
    assert.deepEqual(shapesOf("tune: the driver changed since this card was tuned (A to B): the defaults run; keyhole-cli tune --check (under a minute) checks it again"), { state: "unverified", words: "the defaults: the driver changed since this card was tuned (A to B)" });
    assert.deepEqual(shapesOf("tune: the first load with this card's new tune (2026-12-19) did not end: the defaults run; keyhole-cli tune --check checks it again"), { state: null, words: "the defaults: the first load with this card's new tune (2026-12-19) did not end" });
    assert.equal(shapesOf("loaded in 1.0 s: 6305 experts in VRAM").state, "built-in");
    // No line, where the switches gave every part, or the tune file was left out: said so, not "built in".
    assert.deepEqual(shapesOf("loaded in 1.0 s", { KEYHOLE_STEP_SHAPES: "0", KEYHOLE_READ_SHAPES: "0", KEYHOLE_KQ_SHAPE: "32x1g32" }),
        { state: "switches", words: "the switches' (KEYHOLE_STEP_SHAPES=0, KEYHOLE_READ_SHAPES=0, KEYHOLE_KQ_SHAPE=32x1g32)" });
    assert.equal(shapesOf("loaded in 1.0 s", { KEYHOLE_KQ_SHAPE: "32x1g32" }).state, "built-in");
    assert.deepEqual(shapesOf("loaded in 1.0 s", { KEYHOLE_TUNED: "0" }), { state: "off", words: "the defaults, the tune file left out (KEYHOLE_TUNED=0)" });
    assert.ok(report({ word: "qwen4-35b-iq4xs", got, pc, shapes: shapesOf(TUNED) }).text.includes("\n- Kernel shapes: this card's own, tuned 2026-12-19 (writing +3.1%"));
    assert.ok(!r.text.includes("Kernel shapes"), "none said where the run's lines were not read");
    assert.ok(other.text.includes("| **180.4** | – |") && other.text.includes("This PC: GPU not read; CPU not read; RAM not read"));

    // The lines of real runs read (app/bench/lines.mjs). The reference PC's first run: its load, each part's split of a
    // token's time on the CPU's clock and its experts' picks, the kernels' shapes, the matrix units (AMD's: no line).
    const gre = runOf("rx-7900-gre-write.txt");
    assert.deepEqual([gre.load.vram, gre.load.ram, gre.load.lockedGb, gre.load.used, gre.load.budget, gre.load.drive.rate], [6235, 5826, 10, 14.67, 15.24, 4.07]);
    assert.deepEqual([gre.written.tokens, gre.written.rate, gre.written.reads, gre.written.ms, gre.written.drive, gre.written.moved],
        [3000, 254.74, { vram: 96.1, ram: 3.8, ssd: 0.1 }, { gpu: 3, ssd: 0.3, cpu: 0.6 }, 0.3, 5258]);
    assert.deepEqual([gre.prompt.batch, gre.prompt.tokens, gre.prompt.rate], [1354, 1354, 888.65]);
    assert.deepEqual(gre.shapes, { read: true, step: true, experts: "gate and up in IQ4_XS 32x1g32, down in Q4_K 16x2" });
    assert.deepEqual([gre.units, runOf("rtx-3090-units-write.txt").units], [{ on: null }, { on: true, checked: true }]);
    assert.deepEqual(runOf("rx-7900-gre-read.txt").prompt.batch, 300);
    assert.deepEqual(runOf("rtx-3090-overfull-load.txt").shapes, { read: false, step: false, experts: "fewer threads a row" });
    // The units off, in each of the load's words for it (gpu.rs, mma.rs).
    assert.deepEqual(unitsOf(["the matrix units are not taken: the driver has no VK_KHR_cooperative_matrix"]), { on: false, why: "the driver has no VK_KHR_cooperative_matrix" });
    assert.deepEqual(unitsOf(["the matrix units stay off: the probe found subgroups of 64 threads"]), { on: false, why: "the probe found subgroups of 64 threads" });
    assert.deepEqual(unitsOf(["the matrix units' own check: a product differs: they stay off"]), { on: false, why: "their own check at the load: a product differs" });
    assert.equal(unitsOf(["the GPU is opened as wgpu opens it, not as the engine asks for it: no copy engine"]).on, false);

    // The verdict on each real run (app/bench/verdict.mjs). The reference PC: the CPU's experts and the drive's reads 23% of
    // a written token on the CPU's clock (its GPU waited for the CPU 10% of its time on its own clock): the GPU itself.
    assert.deepEqual(judge("rx-7900-gre-write.txt", { card: pc.gpu.bytes, others: 0.9e9 }),
        { limit: "gpu", line: "Writing 254.7 tok/s, 93% of the reference PC. The main limit: the GPU itself.", change: null });
    // An RTX 3090's: every expert in VRAM, the GPU 98% of a token: the GPU itself, other programs' 2.19 GB no matter.
    assert.deepEqual(judge("rtx-3090-write.txt", { card: 24 * GIB, others: 2.19e9 }).line, "Writing 174.5 tok/s, 64% of the reference PC. The main limit: the GPU itself, with every expert in VRAM.");
    assert.equal(judge("rtx-3090-units-write.txt", { card: 24 * GIB, others: 3.0e9 }).limit, "gpu");
    // The RTX 3090 whose load an engine that did not count other programs' VRAM filled: 23.72 GB beside their 2.25 of a card
    // of 24 GiB, past what Windows leaves programs: overfull, whatever the runs' split.
    const over = verdict({ got: {}, write: runOf("rtx-3090-overfull-load.txt"), card: 24 * GIB, others: 2.25e9 });
    assert.deepEqual(over, { limit: "memory", line: "The main limit: the GPU's memory is overfull: other programs hold 2.3 GB of its 24 GB beside the engine's 23.7 GB, so Windows keeps part of it in RAM. Closing them gives the engine its room.", change: "Closing them gives the engine its room." });
    // The same load where they held 1 GB: not overfull, and no split to say more from.
    assert.deepEqual(verdict({ got: {}, write: runOf("rtx-3090-overfull-load.txt"), card: 24 * GIB, others: 1e9 }), { limit: null, line: "", change: null });
    // An RTX 3070 Laptop GPU's (8 GB): VRAM holds 1,731 experts, the CPU computes 26.5% of the picks, 42% of a token; the
    // drive 16% more. Other programs held none of its VRAM: no change to name.
    const laptop = judge("rtx-3070-laptop-write.txt", { card: 8 * GIB, others: 0 });
    assert.deepEqual(laptop, { limit: "cpu", line: "Writing 48.5 tok/s, 18% of the reference PC. The main limit: the CPU computes 26.5% of the experts' picks, 42% of a written token's time, and reads from the drive take 16% more.", change: null });
    // Its changes, each where the numbers back it (the figures given, not measured there): other programs' 1.2 GB is about
    // 600 more experts in VRAM (4,078 experts to 7 GB of RAM); 2 GB of theirs beside its 6.70 would be past the card's 8 GiB
    // less Windows' 0.5 GB: overfull. A cap that leaves 0.9 GB unused is less than RULES.free.
    assert.equal(judge("rtx-3070-laptop-write.txt", { card: 8 * GIB, others: 1.2e9 }).change, "Other programs hold 1.2 GB of the GPU's memory: closing them lets about 600 more experts into VRAM.");
    assert.equal(judge("rtx-3070-laptop-write.txt", { card: 8 * GIB, others: 2e9 }).limit, "memory");
    assert.equal(judge("rtx-3070-laptop-write.txt", { card: 8 * GIB, others: 0, limits: { vram: 4 } }).change, null);
    // Where the drive is the limit and RAM for experts was set below this PC's default, the default.
    const drive = runOf("rtx-3070-laptop-write.txt");
    drive.written.ms = { gpu: 4, ssd: 5, cpu: 2 };
    assert.deepEqual(verdict({ got: { writing: 60 }, ref: IQ4, write: drive, card: 8 * GIB, others: 0, limits: { ram: 7, ramDefault: 9, ramSet: true } }),
        { limit: "drive", line: "Writing 60.0 tok/s, 22% of the reference PC. The main limit: experts read from the drive, 9.4 a token, 45% of a written token's time; the CPU's experts take 18%. \"RAM for experts\" is 7 GB, below this PC's default of 9 GB: at the default about 1,100 more experts stay in RAM.",
            change: "\"RAM for experts\" is 7 GB, below this PC's default of 9 GB: at the default about 1,100 more experts stay in RAM." });
    // No one part stands out between the thresholds; nothing but the headline where the lines are missing.
    drive.written.ms = { gpu: 6.5, ssd: 0.5, cpu: 3 };
    assert.equal(verdict({ got: { writing: 60 }, write: drive }).line, "Writing 60.0 tok/s. No one part stands out: the GPU's work takes 65% of a written token's time, the CPU's experts 30% and the drive's reads 5%.");
    assert.deepEqual(verdict({ got: { writing: 60 }, ref: IQ4, write: detail("nothing of it") }), { limit: null, line: "Writing 60.0 tok/s, 22% of the reference PC.", change: null });
    assert.equal(EXPERTS, 10240);

    // Where the time goes (app/bench/where.mjs), the laptop's two runs: a line each, no path.
    const lines = where({ write: runOf("rtx-3070-laptop-write.txt"), read: runOf("rtx-3070-laptop-read.txt"), others: 0, card: 8 * GIB, env: {}, verdict: laptop.line });
    assert.deepEqual(lines, [
        "Writing, ms a token on the CPU's clock: the GPU's work and hand-offs 8.6 (42%), the CPU's experts 8.5 (42%), reads from the drive 3.2 (16%); the experts' picks from VRAM 73.5%, RAM 24.0%, the drive 2.5% (9.4 a token).",
        "Reading a tool's result in pieces of 300, ms a token on the CPU's clock: the GPU's work and hand-offs 2.7 (52%), the CPU's experts 2.4 (46%), reads from the drive 0.1 (2%); the experts' picks from VRAM 84.1%, RAM 14.8%, the drive 1.1% (3.4 a token).",
        "The drive at the load: 3.05 GB/s (9.90 GB of the file's 20.52 GB in 3.25 s).",
        "The GPU's memory (8 GB): the engine used 6.70 GB of a budget of 7.60 GB at the load, 1,731 experts; other programs held 0.0 GB before the runs.",
        "The matrix units: on.",
        "The kernels' shapes: reading, the card's own; writing, the card's own; the VRAM experts, gate and up in IQ4_XS 32x4/gather, down in Q4_K 16x2.",
        `As the app reads these: ${laptop.line}`]);
    // The units off by a switch, or by the load's word; shapes set by a switch; other programs' VRAM not read.
    const off = where({ write: { ...gre, units: { on: false, why: "the driver has no VK_KHR_cooperative_matrix" } }, env: { KEYHOLE_STEP_SHAPES: "q8:256x8192@1=1x1a16" } });
    assert.ok(off.includes("The matrix units: off: the driver has no VK_KHR_cooperative_matrix.") && off.some(l => l.includes("writing, set by KEYHOLE_STEP_SHAPES") && l.includes("reading, the card's own")), off.join("\n"));
    assert.ok(off.some(l => l.endsWith("other programs' use not read.")) && where({ write: gre, env: { KEYHOLE_MMA: "0" } }).includes("The matrix units: off (KEYHOLE_MMA=0)."));
    // In the report, under its numbers; still no path and no name of the person's.
    const told = report({ word: "qwen4-35b-iq4xs", got, pc, ram: 16, why: lines });
    assert.ok(told.text.includes("\n\n**Where the time goes**, from the same runs:\n\n- Writing, ms a token on the CPU's clock:") && told.text.endsWith(`- As the app reads these: ${laptop.line}`), told.text);
    for (const own of [os.homedir(), os.userInfo().username, top]) assert.ok(!told.text.includes(own), own);

    // The results kept (app/bench/history.mjs): oldest first, the newest 200, a damaged file taken as empty; what changed.
    const keptFile = path.join(top, "data", "benchmarks.json"), kept = history(keptFile);
    assert.deepEqual([kept.all(), kept.last("qwen4-35b-iq4xs"), history(null).all()], [[], null, []]);
    for (let i = 0; i < MOST + 2; i++) kept.add({ word: i % 2 ? "qwen4-35b-q5km" : "qwen4-35b-iq4xs", got: { writing: i } });
    assert.deepEqual([kept.all().length, kept.all()[0].got.writing, kept.last("qwen4-35b-iq4xs").got.writing], [MOST, 2, MOST]);
    fs.writeFileSync(keptFile, "{ damaged");
    assert.deepEqual(kept.all(), []);
    fs.rmSync(keptFile);
    assert.deepEqual(since({ got: { writing: 250 }, driver: "B", version: "0.1.20" }, { got: { writing: 274.42 }, driver: "A", version: "0.1.20" }),
        { writing: 250 / 274.42 - 1, driver: { from: "A", to: "B" }, version: null });
    assert.equal(since({ got: {} }, null), null);

    // Other programs' VRAM, read once by the engine's `watch` before a measurement: the scripted one's says the card holds
    // 15.9 GB of which this process 15.06 (app/tests/fake.mjs, WATCH). On Linux the kernel's files are read instead.
    const otherVram = await othersNow([process.execPath, path.join(import.meta.dirname, "fake.mjs")]);
    if (process.platform === "win32") assert.equal(Math.round(otherVram / 1e6), 840);
    else assert.ok(otherVram === null || otherVram >= 0, String(otherVram));

    // With the scripted engine: no file here, nothing to measure; the IQ4_XS file put in place (sparse files of its sizes).
    assert.deepEqual(measurable(models), []);
    sparse(models, Object.fromEntries(Object.entries(MODEL_FILES).filter(([name]) => name.includes("IQ4_XS"))));
    fs.mkdirSync(path.join(models, "Qwen4-35B-A3B-GGUF"), { recursive: true });
    fs.writeFileSync(path.join(models, "Qwen4-35B-A3B-GGUF", "mtp-Qwen4-35B-A3B-Q4_0.gguf"), "the drafting head"); // a start drafts where its head is here
    assert.deepEqual(measurable(models), [{ word: "qwen4-35b-iq4xs", file: "Qwen4-35B-A3B-UD-IQ4_XS", reference: true }]);
    let serving = false, tells = 0, parts = pc;
    const logged = [], steps = []; // each state and step the page is told, once each in a row
    const b = bencher({ root: KEYHOLE, engine: [process.execPath, path.join(import.meta.dirname, "fake.mjs")], folder: () => models, pc: () => parts, running: () => serving, others: () => 0.9e9, kept: keptFile,
        tell: () => { tells++; const j = b.view().job, now = j && `${j.state}${j.step ? ` ${j.step}` : ""}`; if (now && steps.at(-1) !== now) steps.push(now); }, say: line => logged.push(line), vars: () => ({ env: { KEYHOLE_MODELS: models, KEYHOLE_CTX: "32768" }, flags: [], extra: [] }) });
    assert.deepEqual(b.view(), { files: measurable(models), last: {}, job: null });
    assert.throws(() => b.start("qwen"), e => e.status === 400);
    assert.throws(() => b.start("qwen4-35b-q5km"), e => e.status === 409 && /not downloaded/.test(e.message));
    serving = true;
    assert.throws(() => b.start("qwen4-35b-iq4xs"), e => e.status === 409 && /stop it first/.test(e.message));
    serving = false;
    assert.throws(() => b.save(), e => e.status === 409);
    await b.start("qwen4-35b-iq4xs");
    const job = b.view().job;
    assert.equal(job.state, "done", job.error);
    // The scripted engine writes 3,000 tokens in 12 s and reads a prompt in 1.4 s: the code prompt's 1,354 tokens, the
    // tool's 1,200, its load of the second run with more experts in VRAM, as a run with pieces of 300 has, and the long
    // prompt's 16,384.
    assert.deepEqual(job.got, { writing: 250, pass: 4.2, prompt: 967.14, vram: 6305, tool: 857.14, long: 11702.86 });
    assert.ok(job.report.text.includes(`| A long read, 16,384 tokens, tok/s | **11,702.9** | ${REFERENCE.words["qwen4-35b-iq4xs"].long?.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) ?? "–"} |`), job.report.text);
    assert.deepEqual(job.ref, REFERENCE.words["qwen4-35b-iq4xs"]);
    assert.ok(job.report.text.includes("| **250.0** | 274.4 |"));
    assert.ok(job.report.text.includes("\n- Kernel shapes: built in (the card family's set, or the engine's own where a tune does not cover the file)\n"), job.report.text);
    assert.ok(logged.at(-1).startsWith("bench: Qwen4-35B-A3B-UD-IQ4_XS wrote 250 tok/s (4.2 tokens a pass)") && tells >= 3);
    // Its verdict and where the time goes, from the scripted engine's lines (the reference PC's), in the report too; the
    // result kept, with nothing before it.
    assert.deepEqual(job.verdict, { limit: "gpu", line: "Writing 250.0 tok/s, 91% of the reference PC. The main limit: the GPU itself.", change: null });
    assert.ok(job.where.includes("The GPU's memory (16 GB): the engine used 14.67 GB of a budget of 15.24 GB at the load, 6,305 experts; other programs held 0.9 GB before the runs."), job.where.join("\n"));
    assert.ok(job.report.text.includes("- As the app reads these: Writing 250.0 tok/s, 91% of the reference PC. The main limit: the GPU itself."));
    assert.deepEqual([job.before, job.changed, job.lastTime], [null, null, ""]);
    const first = history(keptFile).all();
    assert.deepEqual(first.map(e => [e.word, e.file, e.version, e.gpu, e.driver, e.ctx, e.got, e.limit]),
        [["qwen4-35b-iq4xs", "Qwen4-35B-A3B-UD-IQ4_XS", job.report.title.split("Keyhole ").at(-1), pc.gpu.name, pc.gpu.driver, 32768, job.got, "gpu"]]);
    assert.ok(!fs.readFileSync(keptFile, "utf8").includes(os.homedir()));
    assert.match(b.view().last["qwen4-35b-iq4xs"].line, /^Last measured \d+ \w+: writing 250\.0 tok\/s \(Keyhole [\d.]+, driver 32\.0\.32029\.2010\)\.$/);
    // What the page was told as the runs went: each run's load until its line "loaded in", then the run itself.
    assert.deepEqual(steps, ["waiting", "writing loading", "writing running", "reading loading", "reading running", "long loading", "long running", "done"]);
    for (const f of [PROMPT, TOOL]) assert.ok(fs.statSync(path.join(KEYHOLE, f)).size > 0, f);
    assert.equal(fs.statSync(path.join(KEYHOLE, LONG)).size, 4 * LONG_TOKENS, "the long prompt's tokens, four bytes each");
    // Save: the report as a file in the Downloads folder of the user's (here a scratch one), its title a heading.
    Object.assign(process.env, { USERPROFILE: top, HOME: top });
    fs.mkdirSync(path.join(top, "Downloads"));
    const saved = b.save();
    assert.equal(path.dirname(saved), path.join(top, "Downloads"));
    assert.match(path.basename(saved), /^Keyhole-benchmark-\d{4}-\d\d-\d\d-\d{4}\.md$/);
    assert.equal(fs.readFileSync(saved, "utf8"), `# ${job.report.title}\n\n${job.report.text}\n`);
    assert.equal(b.view().job.saved, saved);
    // Measured again after the GPU's driver changed: the card says the last result, the change of speed and of the driver.
    parts = { ...pc, gpu: { ...pc.gpu, driver: "32.0.40000.1" } };
    await b.start("qwen4-35b-iq4xs");
    const again = b.view().job;
    assert.deepEqual([again.before.got, again.changed.writing, again.changed.driver], [job.got, 0, { from: "32.0.32029.2010", to: "32.0.40000.1" }]);
    assert.match(again.lastTime, /^Last time, \d+ \w+: writing 250\.0 tok\/s \(Keyhole [\d.]+, driver 32\.0\.32029\.2010\)\. About the same now\. Since: the GPU's driver 32\.0\.32029\.2010 then, 32\.0\.40000\.1 now\.$/);
    assert.equal(history(keptFile).all().length, 2);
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

    // A file of one's own (the settings' `own`): measurable where it is Qwen4-35B-A3B's by its last check and its file is
    // here; measured as a start of it runs (its own flags; `--name`, which only `serve` takes, left out of a run); its
    // report says that it does not compare, stands beside no reference, and holds no path of it.
    const mine = path.join(top, "my models", "Swift-Qwen4-35B-A3B-IQ4_XS.gguf");
    fs.mkdirSync(path.dirname(mine), { recursive: true });
    fs.writeFileSync(mine, "GGUF a fine-tune of the model");
    const owns = [{ id: "a1", name: "Swift-Qwen4-35B-A3B-IQ4_XS", model: mine, ple: "", mtp: "default", mtpFile: "", vision: "", family: "Qwen4-35B-A3B" },
        { id: "b2", name: "Flash-mine", model: mine, ple: "", mtp: "default", mtpFile: "", vision: "", family: "Qwen3.8-Flash-Next" },
        { id: "c3", name: "Gone", model: path.join(top, "no such file.gguf"), ple: "", mtp: "default", mtpFile: "", vision: "", family: "Qwen4-35B-A3B" }];
    assert.deepEqual(measurable(models, owns).filter(f => f.own), [{ word: "own:a1", file: "Swift-Qwen4-35B-A3B-IQ4_XS", reference: false, own: true }]);
    assert.deepEqual(runArgs(["M", "W", "--mtp", "default", "--name", "Swift"], "P.bin", 2), ["run", "M", "W", "P.bin", "--tokens", "2", "--mtp", "default"]);
    const ob = bencher({ root: KEYHOLE, engine: [process.execPath, path.join(import.meta.dirname, "fake.mjs")], folder: () => models, owns: () => owns, pc: () => pc, others: () => 0.9e9,
        vars: () => ({ env: { KEYHOLE_MODELS: models, KEYHOLE_CTX: "32768" }, flags: [], extra: [] }) });
    assert.ok(ob.view().files.some(f => f.word === "own:a1" && f.own));
    assert.throws(() => ob.start("own:zz"), e => e.status === 400);
    assert.throws(() => ob.start("own:b2"), e => e.status === 409 && /not Qwen4-35B-A3B's/.test(e.message));
    assert.throws(() => ob.start("own:c3"), e => e.status === 409);
    await ob.start("own:a1");
    const ownJob = ob.view().job;
    assert.equal(ownJob.state, "done", ownJob.error);
    assert.deepEqual([ownJob.file, ownJob.own, ownJob.ref], ["Swift-Qwen4-35B-A3B-IQ4_XS", true, null]);
    assert.equal(ownJob.report.title.replace(/Keyhole [\d.]+$/, "Keyhole V"), "Benchmark: AMD Radeon RX 7900 GRE, Swift-Qwen4-35B-A3B-IQ4_XS (own file), Keyhole V");
    assert.ok(ownJob.report.text.includes("\n- A file of one's own, not one of the app's catalog: its numbers do not compare with the reference PC's"), ownJob.report.text);
    assert.ok(ownJob.report.text.includes("| A long read, 16,384 tokens, tok/s | **11,702.9** | – |"), ownJob.report.text);
    for (const part of [mine, "my models"]) assert.ok(!ownJob.report.text.includes(part) && !ownJob.report.url.includes(encodeURIComponent(part)), part);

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
    console.log("ok: a run read, a start's arguments as a run's, the report and its link, real runs' lines read and judged (the reference PC, an RTX 3090, one overfull, an RTX 3070 Laptop GPU), where the time goes, results kept, others' VRAM read, measured, refused, failed, stopped (asked through its file), saved, measured again with a new driver, a file of one's own measured and marked; the host gone, its engine stopped and the rig freed");
} finally {
    for (const [k, v] of Object.entries(was)) if (v === undefined) delete process.env[k]; else process.env[k] = v;
    fs.rmSync(top, { recursive: true, force: true });
}
