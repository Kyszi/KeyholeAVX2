#!/usr/bin/env node
// Keyhole without its window, for a terminal and for a program that starts the engine itself: the model files it runs and
// which of them are here, their downloads, and the engine served to other programs. It is the app's own catalog
// (models/catalog.mjs), downloads (models/download.mjs), settings (settings.mjs) and starts (engine/modes.mjs), so a file
// that came by one is there for the other, and a start here is the app's, flag for flag. docs/other-tools.md, "A program
// that starts the engine itself", says what a program reads of it.
//
//   node app/cli.mjs list [--json]   the model files Keyhole runs: each one's name, its size, whether it is here
//   node app/cli.mjs pull NAME [--json]
//                                    downloads a file with its drafting head and its vision file, and makes here what is
//                                    made of them; stopped, the next pull goes on from there; with --json what it does
//                                    now is one JSON object a line on standard output (docs/other-tools.md, "The
//                                    progress of a pull, as JSON lines")
//   node app/cli.mjs serve NAME [--ctx TOKENS] [--port N] [--ram-gb N] [--lan]
//                                    serves it to other programs, on http://127.0.0.1:8080/v1, until Ctrl+C; with --lan to
//                                    the network's other devices too, with the key it says (engine/lan.mjs)
//   node app/cli.mjs tune [NAME] [--check | --forget] [--json] [--share]
//                                    this card's own kernel shapes for the file, kept where a session writes or reads
//                                    faster with them (the engine's `tune`, docs/setup.md "Tune for this card"; a few
//                                    minutes, with the engine stopped); --check judges a saved tune again (under a
//                                    minute), --forget takes it out; --json passes the engine's JSON lines through
//                                    (docs/other-tools.md, "The progress of a tune, as JSON lines"); --share prints the
//                                    report and the link to share it (app/tune/command.mjs). Without NAME, the file the
//                                    app would start; the context is 32,768 unless --ctx says another.
//
// NAME is a name of the list, which is also the model's id on the server; or a start's word (chat.sh's, such as
// qwen4-35b-iq4xs), which names the mode too, where a file's name alone is the first mode the app lists for it. With
// --models DIR the models' files are in DIR. What no flag says is what chat.sh's variable says (KEYHOLE_CTX, KEYHOLE_PORT,
// KEYHOLE_RAM_GB, KEYHOLE_MODELS and the others of docs/setup.md), else the app's setting, else this PC's own default
// (fit.mjs). `keyhole-cli` in Keyhole's folder (keyhole-cli.cmd) is this program, on a release's own Node.js.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DATA, KEYHOLE, engineExe, fold } from "./common.mjs";
import { plan, served } from "./engine/modes.mjs";
import { shared, take } from "./engine/rig.mjs";
import { address } from "./engine/lan.mjs";
import { launch as launchEngine } from "./engine/serve.mjs";
import { errorLine, tuneCommand } from "./tune/command.mjs";
import { earlierFigures, fit, ramVars } from "./fit.mjs";
import { FILES, ITEMS, STARTS, bytes, where } from "./models/catalog.mjs";
import { downloads, present } from "./models/download.mjs";
import { maker } from "./models/make.mjs";
import { parts } from "./pc.mjs";
import { ADVANCED, contexts, launch, store } from "./settings.mjs";
import { VERSION } from "./version.mjs";

const USAGE = `Keyhole ${VERSION}, without its window:
  keyhole-cli list [--json]     the model files it runs: name, size, whether it is here
  keyhole-cli pull NAME [--json]
                                downloads one, with its drafting head and its vision file;
                                --json: its progress as JSON lines on standard output
  keyhole-cli serve NAME [--ctx TOKENS] [--port N] [--ram-gb N] [--lan]
                                serves it on http://127.0.0.1:8080/v1 until Ctrl+C;
                                --lan: to your network's other devices too, with a key
  keyhole-cli tune [NAME] [--check | --forget] [--json] [--share]
                                finds this card's own kernel shapes for the file (a few
                                minutes, the engine stopped); --check judges a saved tune
                                again, --forget drops it; --json: its progress as JSON lines;
                                --share: a report, and the link that shares it on GitHub
  --models DIR                  with any of them: the folder of the models' files`;
/** The flags, each the variable of the launch scripts that says the same. */
const FLAGS = { "--ctx": "KEYHOLE_CTX", "--port": "KEYHOLE_PORT", "--ram-gb": "KEYHOLE_RAM_GB", "--models": "KEYHOLE_MODELS" };
const LEAST = 4096; // the shortest context, as the app's own --ctx has it (main.mjs)
const gb = n => `${(n / 1e9).toFixed(1)} GB`;
const say = line => console.error(line);

/** The start a name asks for: a start's word, else a file's first mode. In any case of letters. */
export function startOf(name) {
    const same = s => s.toLowerCase() === String(name).toLowerCase();
    const found = STARTS.find(s => same(s.word)) ?? STARTS.find(s => same(s.file.id));
    if (!found) throw new Error(`${name ? `there is no model ${name}:` : "which model?"} keyhole-cli list names them`);
    return found;
}

/** What a start of `start` is planned from, on this PC `pc`: the variables (a flag's value over the caller's own variable
 *  over the app's setting), with the models' folder, the context and the RAM always named; and the app's further flags. */
export function choices(start, { flags = {}, env = process.env, settings: kept, pc }) {
    // The context and the RAM an earlier version of the app settled from Flash-Next's file are auto here too, as the app
    // makes them at its next open (fit.mjs, `earlierFigures`).
    const settings = { ...kept, ...(!kept.fixed?.includes("figures") && earlierFigures(kept, pc)) };
    const set = launch(settings, start.word), own = Object.fromEntries(Object.entries(env).filter(([name]) => name.startsWith("KEYHOLE_")));
    const vars = { ...set.env, ...own, ...flags }, longest = contexts(start.word).at(-1);
    const ctx = +(vars.KEYHOLE_CTX ?? (contexts(start.word).includes(settings.context) ? settings.context : fit(start.file, pc).context ?? 32768));
    if (!Number.isInteger(ctx) || ctx < LEAST || ctx > longest) throw new Error(`the context of ${start.file.id} is a whole number of tokens from ${LEAST} to ${longest}`);
    const { KEYHOLE_RAM_GB: ram, KEYHOLE_RAM_ROOMS: rooms } = ramVars(start.file, pc, ctx, vars);
    if (vars.KEYHOLE_RAM_GB != null) ADVANCED.ramGb.check(+ram); // a figure given; this PC's own may be less (an integrated GPU that holds every expert)
    ADVANCED.port.check(+(vars.KEYHOLE_PORT ?? 8080));
    Object.assign(vars, { KEYHOLE_MODELS: path.resolve(KEYHOLE, vars.KEYHOLE_MODELS || "models"), KEYHOLE_CTX: String(ctx), ...(ram != null && { KEYHOLE_RAM_GB: String(ram) }), ...(rooms && { KEYHOLE_RAM_ROOMS: rooms }) });
    return { vars, flags: set.flags };
}

const here = (folder, item) => item.shards.every(s => present(folder, item, s));

/** The list: the models' folder, and each file of the catalog as a program reads it. `size`: its bytes; `installed`: all of
 *  it is here; `url`: where it comes from, or `made_from`, the file it is made from on this PC; `context` and `ram_gb`: the
 *  tokens and the GB of RAM a `serve` of it takes here unless told, `context_max` the most tokens; `fits`: VRAM and RAM
 *  hold all its experts at that context, so that no token waits for the drive (null where this PC's parts could not be
 *  read); `modes`: its starts' words, the first the one its name alone starts. */
export function models({ flags = {}, env = process.env, settings, pc }) {
    const only = from => (from.KEYHOLE_MODELS == null ? {} : { KEYHOLE_MODELS: from.KEYHOLE_MODELS }), given = { flags: only(flags), env: only(env), settings, pc };
    const rows = FILES.filter(f => !f.checking).map(f => {
        const { vars } = choices(STARTS.find(s => s.file.id === f.id), given), ctx = +vars.KEYHOLE_CTX;
        return { name: f.id, family: f.family, quant: f.quant, size: bytes(f), installed: here(vars.KEYHOLE_MODELS, f),
            url: f.made ? null : `https://huggingface.co/${f.repo}`, made_from: f.made ? f.from : null, context: ctx, context_max: contexts(f.modes[0].word).at(-1),
            ram_gb: vars.KEYHOLE_RAM_GB == null ? null : +vars.KEYHOLE_RAM_GB, fits: fit(f, pc, ctx).fits, modes: f.modes.map(m => ({ word: m.word, name: m.name })) };
    });
    return { version: VERSION, folder: choices(STARTS[0], given).vars.KEYHOLE_MODELS, models: rows };
}

/** One line of what a pull does now, over the last one on a terminal; elsewhere a line when the file or the step changes
 *  and every 2 s. */
function progress(out = process.stderr) {
    let last = "", at = 0;
    return (step, text) => {
        if (out.isTTY) out.write(`\r${text}\x1b[K`);
        else if (step !== last || Date.now() - at > 2000) { out.write(`${text}\n`); at = Date.now(); }
        last = step;
    };
}

/** What a pull of a start brings, item by item in order, each once: the file (after the file it is made from, where it is
 *  made here and is not here yet), then the extras a start of it uses (its drafting head, its vision file), then what is
 *  made here to write faster (the head's 4-bit copy), after its own source. Reckoned before anything comes, as plan()
 *  finds them one after another: each as if what comes before it were here. `required`: false for what a pull goes on
 *  without. `older(id)`: the file here is an earlier release, which comes again. */
function wanted(start, vars, older = () => false) {
    const folder = vars.KEYHOLE_MODELS, list = [], coming = new Set(), item = id => ITEMS.find(i => i.id === id);
    const add = (id, required) => {
        const it = item(id);
        if (list.some(w => w.id === id)) return;
        if (it.made && !(here(folder, it) && !older(id))) add(it.from, required);
        list.push({ id, required });
        for (const s of it.shards) coming.add(fold(path.join(where(folder, it), s.name)));
    };
    const exists = file => coming.has(fold(file)) || fs.existsSync(file);
    add(start.file.id, true);
    const uses = plan(start.word, vars, KEYHOLE, [], exists);
    for (const x of ITEMS.filter(i => uses.used?.includes(i.id) || uses.without?.includes(i.id))) add(x.id, true);
    for (const id of plan(start.word, vars, KEYHOLE, [], exists).faster ?? []) add(id, false);
    return list;
}

/** Whether another file's shard with the same bytes (the catalog's SHA-256) is here at its full size: a download links to
 *  it rather than fetch it again (models/download.mjs). */
const twin = (folder, shard) => ITEMS.some(o => o.shards.some(s => s !== shard && s.sha256 && s.sha256 === shard.sha256
    && fs.statSync(path.join(where(folder, o), s.name), { throwIfNoEntry: false })?.size === s.size));

/** Brings a file, then what a start of it uses (its drafting head, its vision file), then what is made here to write
 *  faster (the head's 4-bit copy). A file made on this PC is made from its source, which comes first. What is here
 *  already is left as it is. What it does now is said on standard error; with `json`, as one JSON object a line on
 *  standard output instead, and nothing else there (docs/other-tools.md, "The progress of a pull, as JSON lines").
 *  `get` and `engine`: the downloads' and the makes' own, or a check's stand-ins. */
export async function pull(name, given, { engine = [engineExe()], get, json = false } = {}) {
    const line = json ? event => process.stdout.write(`${JSON.stringify(event)}\n`) : () => {}, told = json ? () => {} : say;
    const files = [], failed = [], item = id => ITEMS.find(i => i.id === id);
    let current = "", stopped = false, over = false, tick = null;
    try {
        const start = startOf(name), { vars } = choices(start, given), folder = vars.KEYHOLE_MODELS, lock = path.join(shared(KEYHOLE), "rig.lock");
        // The app's models' folder on a drive that is not plugged in: nothing goes to another drive in its place.
        const away = (given.absent ?? []).find(a => a.key === "models");
        if (away && fold(path.resolve(away.path)) === fold(folder)) throw new Error(`${away.path}, the models' folder of the app's settings, is not there: plug in its drive, or name another with --models`);
        const running = () => !process.env.KEYHOLE_RIG_HELD && fs.existsSync(lock); // an engine may read the files, or a job holds this PC
        const show = json ? () => {} : progress();
        const d = downloads({ folder: () => folder, tell: () => look(), running, sums: path.join(DATA, "sums.json"), ...(get && { get }) });
        const makes = maker({ folder: () => folder, root: KEYHOLE, engine, tell: () => look(), running, kept: d.keep, older: d.older });

        // Every file the pull covers, each shard of each item, as it is now: here already (`present`), to download (or to
        // `update`, an earlier release here), to `link` to the same bytes here under another file's name, or to `make`.
        // `done`: its bytes here, a download's part included, from which the download goes on.
        const now = new Map(d.view().map(v => [v.id, v])), list = wanted(start, vars, d.older);
        for (const { id, required } of list) {
            const it = item(id), role = id === start.file.id ? "model" : it.extra ? it.kind : "source";
            it.shards.forEach((s, k) => {
                const v = now.get(id).shards[k], file = path.join(where(folder, it), s.name);
                const how = v.here && !v.older ? "present" : it.made ? "make" : v.older ? "update" : twin(folder, s) ? "link" : "download";
                const bytes = how === "present" ? fs.statSync(file).size : s.size;
                files.push({ index: files.length + 1, name: s.name, item: id, role, required, how, bytes, path: file,
                    done: how === "present" ? bytes : ["download", "update"].includes(how) ? Math.min(v.part, s.size) : 0, ended: false, seen: false, was: false });
            });
        }
        // Overall: the files finished (those here from the start among them, as their bytes are) and the bytes.
        const total = files.reduce((n, f) => n + f.bytes, 0), overall = () => ({ files_done: files.filter(f => (f.ended && !f.failed) || f.how === "present").length,
            bytes_done: files.reduce((n, f) => n + f.done, 0), bytes_total: total });
        const which = f => ({ index: f.index, file_count: files.length, name: f.name, item: f.item });
        line({ event: "start", version: VERSION, model: start.file.id, mode: start.word, folder, file_count: files.length, ...overall(),
            bytes_to_download: files.filter(f => ["download", "update"].includes(f.how)).reduce((n, f) => n + f.bytes - f.done, 0),
            files: files.map(f => ({ index: f.index, name: f.name, item: f.item, role: f.role, required: f.required, how: f.how, bytes: f.bytes, bytes_done: f.done, path: f.path })) });

        /** A file of the pull whose bytes are all here: `how` it came (present, downloaded, linked, made). */
        const finish = (f, how) => {
            if (f.ended) return;
            Object.assign(f, { ended: true, done: f.bytes });
            line({ event: "file_done", ...which(f), how, bytes: f.bytes, ...overall() });
        };
        /** A step's progress: its first event and its last at once, others at most every 0.4 s and only where it moved. A
         *  download that ends in its check is told whole first, so that its bytes add up to its size. */
        let last = null;
        const report = (f, phase, done, of, unit, rate) => {
            const t = Date.now(), same = last?.f === f && last.phase === phase;
            if (!same && last?.f === f && last.phase === "downloading" && phase === "checking" && last.done < f.bytes) {
                line({ event: "downloading", ...which(f), done: f.bytes, total: f.bytes, unit: "bytes", rate: Math.round(last.rate ?? 0), ...overall() });
            }
            if (same && (done === last.done || t - last.at < 400)) return;
            last = { f, phase, done, rate, at: t };
            line({ event: phase, ...which(f), done, total: of, unit, ...(phase === "downloading" && { rate: Math.round(rate ?? 0) }), ...overall() });
        };
        /** Looks at the item under way: its step's progress, and its shards that came (in their order). Called by the
         *  downloads and the makes as they go, and every 0.5 s. */
        const look = () => {
            const it = item(current);
            if (!it || over) return;
            if (it.made) {
                const j = makes.view(), f = files.find(x => x.item === it.id);
                if (!j || j.id !== it.id || !f) return;
                if (["waiting", "making"].includes(j.state)) report(f, "making", j.got, j.of, "tensors");
                else if (j.state === "checking") report(f, "checking", j.got, j.of, "bytes");
                if (j.state === "making") show(j.id + j.state, `making ${j.id}${j.of ? `: ${Math.floor((100 * j.got) / j.of)}%` : ""}`);
                else if (j.state === "checking") show(j.id + j.state, `checking ${j.id}${j.of ? `: ${Math.floor((100 * j.got) / j.of)}%` : ""}`);
                return;
            }
            const v = d.view().find(i => i.id === it.id), j = v.job;
            if (j?.file && ["downloading", "checking"].includes(j.state)) {
                const f = files.find(x => x.item === it.id && x.name === j.file);
                if (f) {
                    f.seen = true;
                    f.done = j.state === "downloading" ? Math.min(j.got, f.bytes) : f.bytes;
                    report(f, j.state, j.got, j.of, "bytes", j.rate);
                }
                if (j.state === "downloading") show(j.file, `${j.file}: ${gb(j.got)} of ${gb(j.of)}${j.rate ? `, ${(j.rate / 1e6).toFixed(0)} MB/s` : ""}`);
                else show(j.file + j.state, `checking ${j.file}${j.of ? `: ${Math.floor((100 * j.got) / j.of)}%` : ""}`);
            }
            for (const s of v.shards) {
                const f = files.find(x => x.item === it.id && x.name === s.name);
                if (!(s.here && !s.older) || !f) break;
                finish(f, f.was ? "present" : f.seen ? "downloaded" : "linked");
            }
        };
        tick = setInterval(() => { try { look(); } catch {} }, 500); // a look that fails is only a line not written
        tick.unref();

        const bring = async id => {
            const it = item(id), mine = files.filter(f => f.item === id);
            current = id;
            if (stopped) throw new Error("stopped: the next pull goes on from what came"); // asked between two files
            if (here(folder, it) && !d.older(id)) {
                told(`${id} is here`);
                for (const f of mine) finish(f, "present");
                return;
            }
            const before = d.view().find(i => i.id === id).shards;
            mine.forEach((f, k) => (f.was = before[k].here && !before[k].older));
            await (it.made ? makes.start(id, { again: here(folder, it) }) : d.start(id)); // here, but an earlier release: again
            const job = it.made ? makes.view() : d.view().find(i => i.id === id).job;
            if (process.stderr.isTTY && !json) process.stderr.write("\r\x1b[K");
            if (stopped) throw new Error("stopped: the next pull goes on from what came");
            if (job?.error) throw new Error(job.error);
            look();
            for (const f of mine) finish(f, f.was ? "present" : it.made ? "made" : f.seen ? "downloaded" : "linked");
            told(`${id} ${it.made ? "was made" : "came"}`);
        };
        const stop = () => { stopped = true; d.pause(current); makes.stop(); };
        for (const sign of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(sign, stop);
        for (const { id, required } of list) {
            if (required) { await bring(id); continue; }
            try { await bring(id); } catch (e) {
                if (stopped) throw e;
                told(`${id} was not made, and replies come a little slower without it: ${e.message}`);
                for (const f of files.filter(x => x.item === id && !x.ended)) {
                    Object.assign(f, { ended: true, failed: true, done: 0 });
                    failed.push(f.name);
                    line({ event: "file_failed", ...which(f), required: false, message: e.message, ...overall() });
                }
            }
        }
        over = true;
        told(`keyhole-cli serve ${start.file.id} starts it`);
        line({ event: "done", model: start.file.id, file_count: files.length, ...overall(), failed, exit_code: 0 });
        return 0;
    } catch (e) {
        over = true;
        const f = files.find(x => x.item === current && !x.ended);
        line({ event: "error", message: e.message, stopped, ...(f && { index: f.index, file_count: files.length, name: f.name, item: f.item }), exit_code: 1 });
        throw e;
    } finally {
        clearInterval(tick);
    }
}

/** Serves a file as the app would start it, its engine's lines on this terminal, until it is asked to stop or ends by
 *  itself; gives the exit status. The rig is held meanwhile, as for every start (engine/rig.mjs); should this process
 *  be ended hard, the engine's watcher stops the engine and frees it (engine/watch.mjs). */
export async function serve(name, given, { engine = [engineExe()] } = {}) {
    const start = startOf(name), { vars, flags } = choices(start, given), { file } = start;
    if (!here(vars.KEYHOLE_MODELS, file)) throw new Error(`${file.id} is not in ${vars.KEYHOLE_MODELS}: keyhole-cli pull ${file.id} brings it`);
    const made = plan(start.word, vars, KEYHOLE, flags);
    if (made.error) throw new Error(made.error);
    for (const x of [...made.without, ...made.faster].map(id => ITEMS.find(i => i.id === id))) say(`${x.what} is not here${x.lack ? `, so ${x.lack}` : ", which writes faster"}: keyhole-cli pull ${file.id} brings it`);
    const end = new AbortController(), port = +(vars.KEYHOLE_PORT ?? 8080);
    let run = null;
    for (const sign of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(sign, () => { end.abort(); run?.stop(); });
    const rig = await take(KEYHOLE, { signal: end.signal, told: who => who && say(`waiting for the rig: ${who}`) });
    if (!rig) return 0;
    if (vars.KEYHOLE_LAN_KEY) say(`other devices on the network reach it at http://${await address()}:${port}/v1, with the API key ${vars.KEYHOLE_LAN_KEY}`);
    run = launchEngine({ root: KEYHOLE, program: engine, args: served(made.args, vars, port), env: { ...process.env, ...vars, ...made.env }, rig });
    if (end.signal.aborted) run.stop(); // asked while the engine was being started
    const code = await run.ended;
    rig.release();
    if (!run.child.pid) throw new Error(`the engine could not be started: ${engine[0]}`);
    return end.signal.aborted ? 0 : code || 1;
}

/** A tune of a start's file on this card (app/tune/command.mjs): `name` as `serve` takes it, else the start the app
 *  would make (its settings' mode); its files and flags as a start's, at a context of 32,768 unless a flag says another
 *  (a tune's session is short: a longer context only holds VRAM from the experts). */
export async function tune(name, given, { engine = [engineExe()], json = false, check = false, forget = false, share = false } = {}) {
    try {
        const word = name ?? (STARTS.some(s => s.word === given.settings?.mode) ? given.settings.mode : undefined);
        const start = startOf(word), { vars, flags } = choices(start, { ...given, flags: { KEYHOLE_CTX: "32768", ...given.flags } }), { file } = start;
        if (!here(vars.KEYHOLE_MODELS, file)) throw new Error(`${file.id} is not in ${vars.KEYHOLE_MODELS}: keyhole-cli pull ${file.id} brings it`);
        delete vars.KEYHOLE_LORA; // the model as it is released, as "Measure this PC" runs it
        const made = plan(start.word, vars, KEYHOLE, flags);
        if (made.error) throw new Error(made.error);
        return await tuneCommand({ file, args: made.args, env: { ...process.env, ...vars, ...made.env }, port: +(vars.KEYHOLE_PORT ?? 8080), engine, check, forget, json, share });
    } catch (e) {
        if (json) errorLine(e); // with --json, every failure is a line on standard output too, as pull's are
        throw e;
    }
}

/** One command; gives its exit status. `own`: the engine's program and the downloads' GET of a check (app/tests/cli.mjs). */
export async function main(argv, own = {}) {
    const flags = {}, words = [], asked = new Set();
    let json = false, lan = false;
    for (let i = 0; i < argv.length; i++) {
        const name = FLAGS[argv[i]];
        if (name && argv[i + 1] === undefined) throw new Error(`${argv[i]} needs a value after it`);
        if (name) flags[name] = argv[i] === "--models" ? path.resolve(argv[++i]) : argv[++i];
        else if (argv[i] === "--json") json = true;
        else if (argv[i] === "--lan") lan = true;
        else if (["--check", "--forget", "--share"].includes(argv[i])) asked.add(argv[i].slice(2));
        else if (argv[i].startsWith("-")) { words.length = 0; break; } // --help, and a flag there is not
        else words.push(argv[i]);
    }
    const [command, name, more] = words, run = { pull, serve, tune }[command];
    // tune's own flags: --check or --forget, not both; --share with neither --forget nor --json (its report goes where
    // the JSON lines go).
    const tuneOnly = asked.size > 0 && (command !== "tune" || (asked.has("check") && asked.has("forget")) || (asked.has("share") && (json || asked.has("forget"))));
    if (more !== undefined || (command === "list" ? name !== undefined : !run || (json && !["pull", "tune"].includes(command))) || (lan && command !== "serve") || tuneOnly) { say(USAGE); return 2; }
    const kept = store(path.join(DATA, "settings.json")), trouble = kept.trouble();
    if (trouble) say(trouble.says);
    if (lan && !kept.get().lanKey) kept.set({ lanKey: null }); // one is made, and kept for the next start
    const given = { flags, settings: { ...kept.get(), ...(lan && { lan }) }, absent: kept.absent(), pc: await parts() };
    if (run) return run(name, given, { ...own, json, check: asked.has("check"), forget: asked.has("forget"), share: asked.has("share") });
    const list = models(given), wide = Math.max(...list.models.map(m => m.name.length));
    if (json) console.log(JSON.stringify(list, null, 2));
    else console.log([`${"NAME".padEnd(wide)}      SIZE  HERE  WHAT IT IS`,
        ...list.models.map(m => `${m.name.padEnd(wide)}  ${gb(m.size).padStart(8)}  ${m.installed ? "yes " : "no  "}  ${m.made_from ? `made here from ${m.made_from}: ` : ""}${m.quant}`),
        `The models' folder: ${list.folder}`].join("\n"));
    return 0;
}

if (process.argv[1] && fold(fs.realpathSync(process.argv[1])) === fold(fileURLToPath(import.meta.url))) {
    // The status is left to the process's own end: a long list into a pipe is still being written here.
    main(process.argv.slice(2)).then(code => (process.exitCode = code), e => { say(e.message); process.exitCode = 1; });
}
