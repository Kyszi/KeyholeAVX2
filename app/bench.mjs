#!/usr/bin/env node
// "Measure this PC" (the Engine page, docs/app.md): the README's own measurement of a Qwen4-35B-A3B file on this PC, in
// one click, and a report of it to share. Two runs of the engine's `run`, the file as the app starts it at a context of
// 32,768 (app/engine/modes.mjs, with this PC's settings: its RAM, its models' folder, its switches): the code prompt's
// reply of 3,000 tokens, after the prompt's 1,354 tokens are read (the README's writing), then a tool's result: 1,200
// tokens of an article read in pieces of 300 (the README's "150 to 300 tokens at a time"). The engine must not serve
// meanwhile, and the rig is held, as for a start. The report gives this PC's parts, the app's version, the file and
// each number beside the reference PC's; it holds no path and no name of the person's, and the app sends it nowhere:
// Share opens GitHub's form for a new issue with it filled in, for the person to read and send.
//
//   node app/bench.mjs [WORD] [--models DIR]    the same from a terminal (WORD: qwen4-35b-iq4xs unless another is
//                                               given; DIR: Keyhole's models folder unless another is given)
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { KEYHOLE, engineExe, fold } from "./common.mjs";
import { take } from "./engine/rig.mjs";
import { plan } from "./engine/modes.mjs";
import { ask, stopFile, watched } from "./engine/serve.mjs";
import { fit } from "./fit.mjs";
import { STARTS } from "./models/catalog.mjs";
import { present } from "./models/download.mjs";
import { VERSION } from "./version.mjs";

export const CTX = 32768, WRITTEN = 3000, PIECE = 300;
export const PROMPT = "engine/fixtures/qwen-code-prompt.bin", TOOL = "engine/fixtures/qwen4-35b-wiki-1200.bin";
export const ISSUES = "https://github.com/iTroy0/Keyhole/issues/new";
const refuse = (status, words) => Object.assign(new Error(words), { status });
const UNDER_WAY = ["waiting", "writing", "reading"];

/** The reference PC's numbers: release 0.1.19's engine on 2026-12-18, each file as the app starts it, the writing the
 *  faster of two runs (README.md, "Benchmarks"; results/vs-llamacpp.md, "Keyhole 0.1.19"). `writing`, `pass` (tokens
 *  a pass), `prompt` (its 1,354 tokens read), `vram` (experts in VRAM at that load), `tool` (the pieces of 300). */
export const REFERENCE = {
    pc: "Radeon RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB of DDR5, Windows 11",
    version: "0.1.19",
    words: {
        "qwen4-35b-iq4xs": { writing: 274.42, pass: 4.22, prompt: 926.74, vram: 6471, tool: 973.54 },
        "qwen4-35b-q4kxl": { writing: 260.51, pass: 4.69, prompt: 901.79, vram: 5126, tool: 993.27 },
        "qwen4-35b-q5km": { writing: 225.73, pass: 5.57, prompt: 793.47, vram: 4669, tool: 963.2 },
        "qwen4-35b-q6kxl": { writing: 195.54, pass: 5.2, prompt: 672.63, vram: 4089, tool: 970.76 },
    },
};

/** The starts that can be measured: Qwen4-35B-A3B's files in exact mode, those with a reference first. */
const MEASURED = [...Object.keys(REFERENCE.words), ...STARTS.filter(s => s.file.family === "Qwen4-35B-A3B" && s.mode.name === "Exact").map(s => s.word)]
    .filter((w, i, all) => all.indexOf(w) === i).map(w => STARTS.find(s => s.word === w)).filter(Boolean);
/** Those whose files are in the models' folder `models`, as { word, file, quant }. */
export const measurable = models => MEASURED.filter(s => s.file.shards.every(sh => present(models, s.file, sh)))
    .map(s => ({ word: s.word, file: s.file.id, reference: !!REFERENCE.words[s.word] }));

/** The engine's arguments for a `run` of `prompt` writing `tokens`, from a start's (plan's) arguments for `serve`: the
 *  model and its warm-up, the prompt, then the start's flags without the vision file (a run reads no picture). */
export function runArgs(args, prompt, tokens, batch = 0) {
    const flags = [];
    for (let i = 2; i < args.length; i++) {
        if (args[i] === "--vision") { i++; continue; }
        flags.push(args[i]);
    }
    return ["run", args[0], args[1], prompt, "--tokens", String(tokens), ...flags, ...(batch ? ["--batch", String(batch)] : [])];
}

/** What a run printed: the experts in VRAM at its load, the prompt's tokens and rate, the reply's tokens and rate, and
 *  the tokens a pass where the head drafted. Null where a line is missing. */
export function parse(text) {
    const loaded = text.match(/^loaded in [\d.]+ s: (\d+) experts in VRAM/m);
    const prompt = text.match(/^prompt, in batches of up to \d+: (\d+) tokens in [\d.]+ s = ([\d.]+) tok\/s/m);
    const written = text.match(/^written: (\d+) tokens in [\d.]+ s = ([\d.]+) tok\/s/m);
    const pass = text.match(/with the head: \d+ passes, ([\d.]+) tokens a pass/);
    return { vram: loaded ? +loaded[1] : null, prompt: prompt ? { tokens: +prompt[1], rate: +prompt[2] } : null,
        written: written ? { tokens: +written[1], rate: +written[2] } : null, pass: pass ? +pass[1] : null };
}

const num = (n, places = 1) => (n == null ? "–" : n.toLocaleString("en-US", { minimumFractionDigits: places, maximumFractionDigits: places }));
const gb = bytes => Math.round(bytes / 1024 ** 3);
/** The operating system in the report; Windows' build number distinguishes Windows 10 and 11. */
const platformLine = () => {
    if (process.platform === "win32") {
        const build = +os.release().split(".")[2] || 0;
        return build ? `Windows ${build >= 22000 ? 11 : 10} (build ${build})` : `Windows ${os.release()}`;
    }
    return process.platform === "linux" ? `Linux ${os.release()}` : `${os.platform()} ${os.release()}`;
};
/** This PC in one line of the report: the GPU, its memory and driver, the CPU, RAM and operating system. */
export const pcLine = pc => [pc?.gpu ? `${pc.gpu.name}, ${pc.gpu.integrated ? "integrated, up to " : ""}${gb(pc.gpu.bytes)} GB${pc.gpu.integrated ? " of the RAM" : ""}${pc.gpu.driver ? `, driver ${pc.gpu.driver}` : ""}` : "GPU not read",
    pc?.cpu ? `${pc.cpu.name} (${pc.cpu.threads} threads)` : "CPU not read", pc?.ram ? `${gb(pc.ram)} GB of RAM` : "RAM not read", platformLine()].join("; ");

/** The report of a measurement `got` ({ writing, pass, prompt, vram, tool }) of the start `word` on this PC `pc`, with
 *  the RAM it locked for experts (`ram`, GB) and `extra` (the settings it ran with beyond the app's own): its title, its
 *  text in Markdown, and the link that opens GitHub's form for a new issue with both filled in. */
export function report({ word, got, pc, ram = null, extra = [] }) {
    const start = STARTS.find(s => s.word === word), ref = REFERENCE.words[word], file = start?.file.id ?? word;
    const short = file.replace(/^Qwen4-35B-A3B-(UD-)?/, "");
    const title = `Benchmark: ${pc?.gpu?.name ?? "a PC"}, ${short}, Keyhole ${VERSION}`;
    const row = (what, mine, theirs, places = 1) => `| ${what} | **${num(mine, places)}** | ${ref ? num(theirs, places) : "–"} |`;
    const text = [
        `Measured with the app's "Measure this PC" (the README's test: the file as the app starts it, a context of ${CTX.toLocaleString("en-US")}).`,
        "",
        "| | This PC | The reference PC |",
        "|---|---:|---:|",
        row(`Writing: the code reply of ${WRITTEN.toLocaleString("en-US")} tokens, tok/s`, got.writing, ref?.writing),
        row("Tokens a pass (the drafting head)", got.pass, ref?.pass, 2),
        row("Reading the code prompt, 1,354 tokens, tok/s", got.prompt, ref?.prompt),
        row(`A tool's result, 1,200 tokens in pieces of ${PIECE}, tok/s`, got.tool, ref?.tool),
        row("Experts in VRAM, of 10,240", got.vram, ref?.vram, 0),
        "",
        `- Keyhole ${VERSION}, ${file}, exact`,
        `- This PC: ${pcLine(pc)}${ram ? `; ${ram} GB of RAM locked for experts` : ""}`,
        `- Settings beyond the app's own: ${extra.length ? extra.join(", ") : "none"}`,
        `- The reference PC: ${REFERENCE.pc}, Keyhole ${REFERENCE.version} (README.md, "Benchmarks")`,
    ].join("\n");
    return { title, text, url: `${ISSUES}?${new URLSearchParams({ template: "benchmark.md", title, body: text })}` };
}

/** Measuring: `root` Keyhole's folder (the rig, the prompts), `engine` the engine's command ([the exe], or a stand-in's
 *  [node, script]), `folder()` the models' folder, `vars(word)` the start's variables and flags as the app would start
 *  it at a context of 32,768 ({ env, flags, extra }), `env(vars)` the process's environment for them, `pc()` this PC's
 *  parts (app/pc.mjs), `running()` whether the engine serves now; `tell()` and `say(line)` as the app's. */
export function bencher({ root = KEYHOLE, engine = [engineExe(root)], folder, vars, env = v => ({ ...process.env, ...v }), pc = () => null, running = () => false, tell = () => {}, say = () => {} }) {
    // job: { word, file, state, since, step, stepSince, error, got, report, saved, abort }. While a run is under way
    // (state "writing" or "reading"), `step` says what its engine does, as far as what it prints says: "loading" the
    // model until its line "loaded in", then "running" (the prompt read, and the reply written), and `stepSince` when
    // that began. The engine's run prints nothing more until its end.
    let job = null, under = Promise.resolve();
    const busy = () => !!job && UNDER_WAY.includes(job.state);
    const view = () => ({ files: measurable(folder()), job: job && { word: job.word, file: job.file, state: job.state, since: job.since, step: job.step, stepSince: job.stepSince, error: job.error, got: job.got,
        ref: REFERENCE.words[job.word] ?? null, report: job.report, saved: job.saved } });

    /** Begins a measurement of `word`: refused while one is under way, while the engine serves, or where its files are
     *  not here. What follows is told to the page. */
    function start(word) {
        const s = MEASURED.find(m => m.word === word);
        if (!s) throw refuse(400, `${word || "that"} is not a file this measures: one of Qwen4-35B-A3B's, in exact mode`);
        if (busy()) throw refuse(409, "this PC is being measured already");
        if (running()) throw refuse(409, "the engine is running: stop it first");
        if (!measurable(folder()).some(m => m.word === word)) throw refuse(409, `${s.file.id} is not downloaded`);
        const abort = new AbortController();
        job = { word, file: s.file.id, state: "waiting", since: Date.now(), step: "", stepSince: 0, error: "", got: null, report: null, saved: "", abort };
        tell();
        under = run(word, abort);
        return under;
    }

    /** A step of the run under way, told to the page. */
    const step = name => { [job.step, job.stepSince] = [name, Date.now()]; tell(); };
    /** What a run's engine prints, a line at a time: its load's end. */
    const heard = line => { if (job.step === "loading" && /^loaded in [\d.]+ s:/.test(line)) step("running"); };

    async function run(word, abort) {
        let rig = null;
        try {
            const v = vars(word), made = plan(word, v.env, root, v.flags);
            if (made.error) throw new Error(made.error);
            rig = await take(root, { signal: abort.signal, what: "measure this PC" });
            if (!rig) throw new Error("stopped");
            say(`bench: ${job.file}, the code reply of ${WRITTEN} tokens, then a tool's result in pieces of ${PIECE}`);
            [job.state, job.since] = ["writing", Date.now()];
            step("loading");
            const a = parse(await engineRun(runArgs(made.args, path.join(root, PROMPT), WRITTEN), env({ ...v.env, ...made.env }), abort.signal, rig, heard));
            if (!a.written || !a.prompt) throw new Error("the engine's run did not say how fast it wrote");
            [job.state, job.since] = ["reading", Date.now()];
            step("loading");
            const b = parse(await engineRun(runArgs(made.args, path.join(root, TOOL), 32, PIECE), env({ ...v.env, ...made.env }), abort.signal, rig, heard));
            if (!b.prompt) throw new Error("the engine's run did not say how fast it read");
            const got = { writing: a.written.rate, pass: a.pass, prompt: a.prompt.rate, vram: a.vram, tool: b.prompt.rate };
            const ram = made.args.includes("--ram-gb") ? +made.args[made.args.indexOf("--ram-gb") + 1] : null;
            Object.assign(job, { state: "done", since: Date.now(), step: "", got, report: report({ word, got, pc: pc(), ram, extra: v.extra ?? [] }) });
            say(`bench: ${job.file} wrote ${got.writing} tok/s (${got.pass ?? "?"} tokens a pass), read the prompt at ${got.prompt}, the pieces at ${got.tool}; ${got.vram} experts in VRAM`);
        } catch (e) {
            Object.assign(job, { state: abort.signal.aborted ? "stopped" : "error", since: Date.now(), step: "", error: abort.signal.aborted ? "" : e.message });
            say(`bench: ${abort.signal.aborted ? "stopped" : `failed: ${e.message}`}`);
        } finally {
            rig?.release();
            tell();
        }
    }

    /** One run of the engine; resolves with what it printed, rejects with its last line of errors. `heard(line)` has
     *  each line of its output and its errors as it comes. As the app's engine is (engine/serve.mjs), a stop asks it first
     *  through its stop file, so that it leaves the GPU nothing to wait on, and ends it 3 s later if it is still there;
     *  its watcher does the same if this process is gone, and frees the rig held for it (`rig`). */
    function engineRun(args, envs, signal, rig, heard = () => {}) {
        return new Promise((resolve, reject) => {
            const file = stopFile(path.join(root, "results", "cache"), "bench");
            const child = spawn(engine[0], [...engine.slice(1), ...args], { cwd: root, env: { ...envs, KEYHOLE_STOP: file }, windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });
            const ended = new Promise(done => child.on("close", done).on("error", done));
            ended.then(() => fs.rmSync(file, { force: true }));
            watched(child, file, rig);
            let out = "", err = "";
            const stop = () => ask(child, file, ended);
            signal.addEventListener("abort", stop, { once: true });
            // Each stream's lines as they come: a piece may end in the middle of one, which waits for its end.
            const lines = () => { let part = ""; return chunk => { const all = (part + chunk).split(/\r?\n/); part = all.pop(); for (const line of all) heard(line); }; };
            const [outLine, errLine] = [lines(), lines()];
            child.stdout.setEncoding("utf8").on("data", chunk => { out += chunk; outLine(chunk); });
            child.stderr.setEncoding("utf8").on("data", chunk => { err = (err + chunk).slice(-8192); errLine(chunk); });
            child.on("error", e => { signal.removeEventListener("abort", stop); reject(new Error(`the engine could not be started (${e.code ?? e.message})`)); });
            child.on("close", code => {
                signal.removeEventListener("abort", stop);
                if (signal.aborted) reject(new Error("stopped")); // an engine stopped as asked ends with status 0
                else if (code === 0) resolve(out + "\n" + err);
                else reject(new Error(err.trim().split(/\r?\n/).at(-1) || `the engine's run ended with status ${code}`));
            });
        });
    }

    /** The report written to the Downloads folder (the user's folder where there is none): its path. */
    function save() {
        if (job?.state !== "done") throw refuse(409, "no measurement to save yet");
        const downloads = path.join(os.homedir(), "Downloads"), dir = fs.existsSync(downloads) ? downloads : os.homedir();
        const at = new Date(job.since), two = n => String(n).padStart(2, "0");
        const file = path.join(dir, `Keyhole-benchmark-${at.getFullYear()}-${two(at.getMonth() + 1)}-${two(at.getDate())}-${two(at.getHours())}${two(at.getMinutes())}.md`);
        fs.writeFileSync(file, `# ${job.report.title}\n\n${job.report.text}\n`);
        job.saved = file;
        tell();
        return file;
    }

    /** Stops a measurement under way (its engine ended, the rig freed); resolves once that is done. */
    const stop = () => { job?.abort?.abort(); return under; };
    return { view, start, stop, busy, save };
}

if (process.argv[1] && fold(fs.realpathSync(process.argv[1])) === fold(fileURLToPath(import.meta.url))) {
    const args = process.argv.slice(2), at = args.indexOf("--models"), models = at >= 0 ? path.resolve(args[at + 1]) : path.join(KEYHOLE, "models");
    const word = args.find((a, i) => !a.startsWith("--") && args[i - 1] !== "--models") ?? "qwen4-35b-iq4xs";
    const { parts } = await import("./pc.mjs"), found = await parts().catch(() => null);
    const file = STARTS.find(s => s.word === word)?.file, ram = fit(file, found, CTX).ram;
    const b = bencher({ folder: () => models, pc: () => found, say: line => console.error(line),
        vars: () => ({ env: { KEYHOLE_MODELS: models, KEYHOLE_CTX: String(CTX), ...(ram != null && { KEYHOLE_RAM_GB: String(ram) }) }, flags: [], extra: [] }) });
    try {
        await b.start(word);
    } catch (e) {
        console.error(e.message);
        process.exit(1);
    }
    const job = b.view().job;
    if (job.state !== "done") { console.error(job.error || job.state); process.exit(1); }
    console.log(`# ${job.report.title}\n\n${job.report.text}\n\nTo share it: ${ISSUES}?template=benchmark.md (or open the link the app's Share button opens)`);
}
