#!/usr/bin/env node
// Keyhole without its window, for a terminal and for a program that starts the engine itself: the model files it runs and
// which of them are here, their downloads, and the engine served to other programs. It is the app's own catalog
// (models/catalog.mjs), downloads (models/download.mjs), settings (settings.mjs) and starts (engine/modes.mjs), so a file
// that came by one is there for the other, and a start here is the app's, flag for flag. docs/other-tools.md, "A program
// that starts the engine itself", says what a program reads of it.
//
//   node app/cli.mjs list [--json]   the model files Keyhole runs: each one's name, its size, whether it is here
//   node app/cli.mjs pull NAME       downloads a file with its drafting head and its vision file, and makes here what is
//                                    made of them; stopped, the next pull goes on from there
//   node app/cli.mjs serve NAME [--ctx TOKENS] [--port N] [--ram-gb N] [--lan]
//                                    serves it to other programs, on http://127.0.0.1:8080/v1, until Ctrl+C; with --lan to
//                                    the network's other devices too, with the key it says (engine/lan.mjs)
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
import { earlierFigures, fit } from "./fit.mjs";
import { FILES, ITEMS, STARTS, bytes } from "./models/catalog.mjs";
import { downloads, present } from "./models/download.mjs";
import { maker } from "./models/make.mjs";
import { parts } from "./pc.mjs";
import { ADVANCED, contexts, launch, store } from "./settings.mjs";
import { VERSION } from "./version.mjs";

const USAGE = `Keyhole ${VERSION}, without its window:
  keyhole-cli list [--json]     the model files it runs: name, size, whether it is here
  keyhole-cli pull NAME         downloads one, with its drafting head and its vision file
  keyhole-cli serve NAME [--ctx TOKENS] [--port N] [--ram-gb N] [--lan]
                                serves it on http://127.0.0.1:8080/v1 until Ctrl+C;
                                --lan: to your network's other devices too, with a key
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
    const ram = vars.KEYHOLE_RAM_GB ?? fit(start.file, pc, ctx).ram;
    if (vars.KEYHOLE_RAM_GB != null) ADVANCED.ramGb.check(+ram); // a figure given; this PC's own may be less (an integrated GPU that holds every expert)
    ADVANCED.port.check(+(vars.KEYHOLE_PORT ?? 8080));
    Object.assign(vars, { KEYHOLE_MODELS: path.resolve(KEYHOLE, vars.KEYHOLE_MODELS || "models"), KEYHOLE_CTX: String(ctx), ...(ram != null && { KEYHOLE_RAM_GB: String(ram) }) });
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
 *  and every 10 s. */
function progress(out = process.stderr) {
    let last = "", at = 0;
    return (step, text) => {
        if (out.isTTY) out.write(`\r${text}\x1b[K`);
        else if (step !== last || Date.now() - at > 10000) { out.write(`${text}\n`); at = Date.now(); }
        last = step;
    };
}

/** Brings a file, then what a start of it would go without (its drafting head, its vision file), then what is made here to
 *  write faster (the head's 4-bit copy). A file made on this PC is made from its source, which comes first. What is here
 *  already is left as it is. `get` and `engine`: the downloads' and the makes' own, or a check's stand-ins. */
export async function pull(name, given, { engine = [engineExe()], get } = {}) {
    const start = startOf(name), { vars } = choices(start, given), folder = vars.KEYHOLE_MODELS, lock = path.join(shared(KEYHOLE), "rig.lock");
    // The app's models' folder on a drive that is not plugged in: nothing goes to another drive in its place.
    const away = (given.absent ?? []).find(a => a.key === "models");
    if (away && fold(path.resolve(away.path)) === fold(folder)) throw new Error(`${away.path}, the models' folder of the app's settings, is not there: plug in its drive, or name another with --models`);
    const running = () => !process.env.KEYHOLE_RIG_HELD && fs.existsSync(lock); // an engine may read the files, or a job holds this PC
    const show = progress(), item = id => ITEMS.find(i => i.id === id);
    let current = "", stopped = false;
    const tell = () => {
        const j = item(current)?.made ? makes.view() : d.view().find(i => i.id === current)?.job, part = j && (j.file ?? j.id);
        if (j?.state === "downloading") show(part, `${part}: ${gb(j.got)} of ${gb(j.of)}${j.rate ? `, ${(j.rate / 1e6).toFixed(0)} MB/s` : ""}`);
        else if (["making", "checking"].includes(j?.state)) show(part + j.state, `${j.state} ${part}${j.of ? `: ${Math.floor((100 * j.got) / j.of)}%` : ""}`);
    };
    const d = downloads({ folder: () => folder, tell, running, sums: path.join(DATA, "sums.json"), ...(get && { get }) });
    const makes = maker({ folder: () => folder, root: KEYHOLE, engine, tell, running, kept: d.keep, older: d.older });
    const bring = async id => {
        const it = item(id);
        if (here(folder, it) && !d.older(id)) return say(`${id} is here`);
        if (it.made) await bring(it.from);
        current = id;
        await (it.made ? makes.start(id, { again: here(folder, it) }) : d.start(id)); // here, but an earlier release: again
        const job = it.made ? makes.view() : d.view().find(i => i.id === id).job;
        if (process.stderr.isTTY) process.stderr.write("\r\x1b[K");
        if (stopped) throw new Error("stopped: the next pull goes on from what came");
        if (job?.error) throw new Error(job.error);
        say(`${id} ${it.made ? "was made" : "came"}`);
    };
    const stop = () => { stopped = true; d.pause(current); makes.stop(); };
    for (const sign of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(sign, stop);
    await bring(start.file.id);
    for (const id of plan(start.word, vars).without) await bring(id);
    for (const id of plan(start.word, vars).faster) try { await bring(id); } catch (e) { if (stopped) throw e; say(`${id} was not made, and replies come a little slower without it: ${e.message}`); }
    say(`keyhole-cli serve ${start.file.id} starts it`);
    return 0;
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

/** One command; gives its exit status. `own`: the engine's program and the downloads' GET of a check (app/tests/cli.mjs). */
export async function main(argv, own = {}) {
    const flags = {}, words = [];
    let json = false, lan = false;
    for (let i = 0; i < argv.length; i++) {
        const name = FLAGS[argv[i]];
        if (name && argv[i + 1] === undefined) throw new Error(`${argv[i]} needs a value after it`);
        if (name) flags[name] = argv[i] === "--models" ? path.resolve(argv[++i]) : argv[++i];
        else if (argv[i] === "--json") json = true;
        else if (argv[i] === "--lan") lan = true;
        else if (argv[i].startsWith("-")) { words.length = 0; break; } // --help, and a flag there is not
        else words.push(argv[i]);
    }
    const [command, name, more] = words, run = { pull, serve }[command];
    if (more !== undefined || (command === "list" ? name !== undefined : !run || json) || (lan && command !== "serve")) { say(USAGE); return 2; }
    const kept = store(path.join(DATA, "settings.json")), trouble = kept.trouble();
    if (trouble) say(trouble.says);
    if (lan && !kept.get().lanKey) kept.set({ lanKey: null }); // one is made, and kept for the next start
    const given = { flags, settings: { ...kept.get(), ...(lan && { lan }) }, absent: kept.absent(), pc: await parts() };
    if (run) return run(name, given, own);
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
