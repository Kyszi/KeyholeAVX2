// "Tune for this card" in the app (docs/app.md): the engine's `tune` of a start's file (engine/src/cli/tune.rs; docs/setup.md,
// "Tune for this card"), run as "Measure this PC" runs its runs (app/bench.mjs): the engine stopped first (app.mjs), the rig
// held, the progress from the tune's JSON lines (app/tune/run.mjs), Stop at any time (nothing changes), then the verdict in
// a sentence and its report to share (app/tune/report.mjs). Re-check judges a saved tune again; Forget takes it out.
//
// And what the app knows of each file's tune without starting the engine: for each of Qwen4-35B-A3B's files that is here,
// `engine inspect`'s account by the load's own rule (the state /health would say, the tune file's entry of this card and
// the file, and whether a tune covers the file at all), looked at again after a tune, a Forget, a download or a make, and
// a change of the settings. A file whose account could not be had has none: the page then says nothing of it.
import { spawn } from "node:child_process";
import path from "node:path";
import { KEYHOLE, engineExe } from "./common.mjs";
import { holder, take } from "./engine/rig.mjs";
import { plan } from "./engine/modes.mjs";
import { FILES, STARTS } from "./models/catalog.mjs";
import { present } from "./models/download.mjs";
import { onBattery, PLUG_IN } from "./tune/power.mjs";
import { tuneReport } from "./tune/report.mjs";
import { sweepStops, tuneArgs, tuneRun } from "./tune/run.mjs";

const refuse = (status, words) => Object.assign(new Error(words), { status });
const UNDER_WAY = ["waiting", "running"];
/** The files a tune may cover: Qwen4-35B-A3B's and its fine-tunes' (the engine says which it covers). */
const CANDIDATES = FILES.filter(f => !f.checking && /Qwen4-35B-A3B/.test(f.family) && STARTS.some(s => s.file.id === f.id));
/** A file's first start: the word a tune of it is planned from. */
const wordOf = file => STARTS.find(s => s.file.id === file.id).word;

/** `engine inspect MODEL --json`'s account of a tune (engine/src/cli/inspect.rs): { state, entry, covers, note }, `entry`
 *  the tune file's entry of this card and file (its state, date, driver, file, verdict and the shapes it keeps), `note`
 *  the line a load would say of it (its warning that begins "tune: "), or null where it gave none (an engine of a release
 *  before this, a file it cannot read). */
export function inspectTune({ program, model, env, cwd }) {
    return new Promise(resolve => {
        const child = spawn(program[0], [...program.slice(1), "inspect", model, "--json"], { cwd, env, windowsHide: true, stdio: ["ignore", "pipe", "ignore"] });
        let out = "";
        const timer = setTimeout(() => child.kill(), 20000);
        child.stdout.setEncoding("utf8").on("data", chunk => (out += chunk));
        child.on("error", () => { clearTimeout(timer); resolve(null); });
        child.on("close", () => {
            clearTimeout(timer);
            let said = null;
            try { said = JSON.parse(out); } catch {}
            const note = (said?.warnings ?? []).find(w => typeof w === "string" && w.startsWith("tune: ")) ?? null, e = said?.tune_entry;
            // Of the entry, what the page says: not the defaults it was judged against, nor its kernels' hashes.
            const entry = e ? { state: e.state, date: e.date, driver: e.driver, file: e.file, verdict: e.verdict, kept: ["step", "read", "kq", "placed", "many"].flatMap(part => (e[part] ?? []).map(x => x.entry)) } : null;
            resolve(typeof said?.tune === "string" && typeof said.tune_covers === "boolean" ? { state: said.tune, entry, covers: said.tune_covers, note } : null);
        });
    });
}

/** Tuning: `root` Keyhole's folder, `engine` the engine's command, `folder()` the models' folder, `vars(word)` a start's
 *  variables and flags as "Measure this PC" has them (a context of 32,768; { env, flags }), `env(vars)` the process's
 *  environment for them, `running()` whether an engine serves, `pc()` this PC's parts; `tell()` and `say(line)` as the
 *  app's. */
export function tuner({ root = KEYHOLE, engine = [engineExe(root)], folder, vars, env = v => ({ ...process.env, ...v }), running = () => false, pc = () => null, tell = () => {}, say = () => {} }) {
    // job: { word, file, check, state, since, step, card, said, verdict, done, error, report, abort }: `state` waiting (for
    // the engine to stop and the rig), running, done, stopped or error; `step` the last progress event (searching or
    // deciding, its done and total), `card` the start event's card, `verdict` and `done` the engine's events.
    let job = null, under = Promise.resolve(), files = {}, looking = null, more = false, forgetting = false, starting = false;
    // `starting`: a tune's checks are under way (the rig's holder, the battery: PowerShell takes up to 10 s), and nothing
    // else may begin meanwhile.
    const busy = () => starting || (!!job && UNDER_WAY.includes(job.state));
    const stops = path.join(root, "results", "cache");
    sweepStops(stops); // those a host that ended hard left
    const view = () => ({ files, forgetting, job: job && { word: job.word, file: job.file, check: job.check, state: job.state, since: job.since, step: job.step, card: job.card, said: job.said,
        verdict: job.verdict, done: job.done, error: job.error, report: job.report, restart: job.restart, holder: job.holder } });
    /** The files here among those a tune may cover, each with its start's word and its model's path. */
    const here = () => CANDIDATES.filter(f => f.shards.every(s => present(folder(), f, s))).map(f => ({ file: f, word: wordOf(f), model: path.join(folder(), f.folder, f.shards[0].name) }));

    /** Looks at each file's tune again (one look at a time: one asked during a look comes after it). */
    function look() {
        if (looking) { more = true; return looking; }
        looking = (async () => {
            do {
                more = false;
                const next = {};
                for (const h of here()) {
                    const said = await inspectTune({ program: engine, model: h.model, env: env(vars(h.word).env), cwd: root });
                    if (said) next[h.file.id] = said;
                }
                if (JSON.stringify(next) !== JSON.stringify(files)) { files = next; tell(); }
            } while (more);
        })().finally(() => { looking = null; });
        return looking;
    }

    /** A start of `word` as a tune plans it: its file, its engine arguments and its variables; refusals in words. */
    function planned(word) {
        const s = STARTS.find(x => x.word === word);
        if (!s || !CANDIDATES.includes(s.file)) throw refuse(400, `${word || "that"} is not a file a tune covers: one of Qwen4-35B-A3B's`);
        if (!s.file.shards.every(sh => present(folder(), s.file, sh))) throw refuse(409, `${s.file.id} is not downloaded`);
        if (files[s.file.id]?.covers === false) throw refuse(409, `a tune is of the files whose experts are in K-quants or IQ4_XS (unsloth's); ${s.file.id} takes the engine's own shapes`);
        const v = vars(word), made = plan(word, v.env, root, v.flags);
        if (made.error) throw refuse(409, made.error);
        return { file: s.file, args: made.args, env: env({ ...v.env, ...made.env }) };
    }

    /** Begins a tune of `word`'s file (`check`: the verdict alone on its saved tune): refused while one is under way, while
     *  another job holds the rig (the app's own engine aside, which `before()` stops), on the battery, and where the file
     *  is not here or not one a tune covers; all before the engine is stopped. `before()` stops the engine where it runs,
     *  `after()` starts it again where `before()` did stop it; both are app.mjs's. Resolves once the tune has begun; what
     *  follows is told to the page. */
    async function start(word, { check = false, before = null, after = null } = {}) {
        if (busy()) throw refuse(409, "this card is being tuned already");
        if (forgetting) throw refuse(409, "a tune is being forgotten: wait a second");
        const p = planned(word);
        if (check && !files[p.file.id]?.entry) throw refuse(409, "this card has no tune of this file to check: Tune makes one");
        starting = true;
        tell();
        try {
            const who = await holder(root);
            if (who && !who.endsWith(`(process ${process.pid})`)) throw refuse(409, `the rig is held (${who}): a tune runs with no other job running; wait for it to end, then tune`);
            if ((await onBattery()) === true) throw refuse(409, PLUG_IN);
        } finally {
            starting = false;
        }
        const abort = new AbortController();
        job = { word, file: p.file.id, check, state: "waiting", since: Date.now(), step: null, card: null, said: "", verdict: null, done: null, error: "", report: null, restart: !!after, holder: "", abort };
        tell();
        under = run(p, abort, before, after);
    }

    async function run(p, abort, before, after) {
        let rig = null, stopped = false; // stopped: the engine was stopped for this tune, and is started again after it
        try {
            if (before && !abort.signal.aborted) { await before(); stopped = true; }
            if (abort.signal.aborted) throw new Error("stopped");
            if (running()) throw new Error("the engine is running: stop it first");
            // Should another job take the rig meanwhile, the line says whose it is while the tune waits for it.
            rig = await take(root, { signal: abort.signal, what: "tune this card", told: who => { job.holder = who; tell(); } });
            if (!rig) throw new Error("stopped");
            job.holder = "";
            [job.state, job.since] = ["running", Date.now()];
            tell();
            say(`tune: ${job.file}${job.check ? ", a re-check of its saved tune" : ""}`);
            const ran = await tuneRun({ program: engine, args: tuneArgs(p.args, { check: job.check }), env: p.env, cwd: root, folder: stops, signal: abort.signal, rig,
                heard: e => {
                    if (e.event === "start") Object.assign(job, { card: e.card, said: e.said, startEvent: e });
                    else if (e.event === "searching" || e.event === "deciding") job.step = { event: e.event, done: e.done, total: e.total, unit: e.unit, step: e.step, steps: e.steps };
                    else if (e.event === "verdict") job.verdict = e;
                    else if (e.event === "done") job.done = e;
                    else if (e.event === "error") job.error = e.message;
                    tell();
                } });
            if (abort.signal.aborted) throw new Error("stopped");
            if (ran.code !== 0 || !job.done) throw new Error(job.error || (ran.error ? `the engine could not be started (${ran.error.code ?? ran.error.message})` : `the engine's tune ended with status ${ran.code}`));
            const seconds = (Date.now() - job.since) / 1000;
            Object.assign(job, { state: "done", since: Date.now(), report: tuneReport({ start: job.startEvent, verdict: job.verdict, done: job.done, file: FILES.find(f => f.id === job.file), seconds }) });
            say(`tune: ${job.file}: ${job.done.state}, in ${seconds.toFixed(0)} s`);
        } catch (e) {
            const stopped = abort.signal.aborted;
            Object.assign(job, { state: stopped ? "stopped" : "error", since: Date.now(), error: stopped ? "" : e.message });
            say(`tune: ${stopped ? "stopped: nothing changed" : `failed: ${e.message}`}`);
        } finally {
            rig?.release();
            tell();
            await look().catch(() => {});
            if (after && stopped) try { after(); } catch (e) { say(`tune: the engine was not started again (${e.message})`); }
        }
    }

    /** Takes this card's tune of `word`'s file out of the tune file (the engine's `tune --forget`): the defaults run from
     *  the engine's next start. Gives the engine's sentence. */
    async function forget(word) {
        if (busy()) throw refuse(409, "this card is being tuned: wait for it, or stop it");
        if (forgetting) throw refuse(409, "a tune is being forgotten already");
        const p = planned(word);
        forgetting = true;
        tell();
        try {
            let done = null, failed = "";
            const ran = await tuneRun({ program: engine, args: tuneArgs(p.args, { forget: true }), env: p.env, cwd: root, folder: stops,
                heard: e => { if (e.event === "done") done = e; if (e.event === "error") failed = e.message; } });
            if (ran.code !== 0 || !done) throw refuse(500, failed || `the engine's tune ended with status ${ran.code}`);
            say(`tune: ${p.file.id}: ${done.said}`);
            return done.said;
        } finally {
            forgetting = false;
            await look().catch(() => {});
            tell();
        }
    }

    /** Stops a tune under way (its engine asked to stop, the rig freed); resolves once that is done. */
    const stop = () => { job?.abort?.abort(); return under; };
    return { view, start, stop, busy, forget, look };
}
