// `keyhole-cli tune` (app/cli.mjs): the engine's `tune` of a start's file on this terminal, as the app runs it (app/tune.mjs):
// refused while an engine serves or another job holds the rig, and on a laptop's battery; the rig held meanwhile; with
// --json the engine's JSON lines passed through unchanged on standard output, else short lines on standard error, the
// progress on one line written over on a terminal; Ctrl+C passed to the tune, which changes nothing then. --share prints
// the report and the link that opens GitHub's form for it (app/tune/report.mjs).
import { DATA, KEYHOLE } from "../common.mjs";
import { holder, take } from "../engine/rig.mjs";
import { answers } from "../engine/serve.mjs";
import { onBattery, PLUG_IN } from "./power.mjs";
import { tuneReport } from "./report.mjs";
import { progressWords, sweepStops, tuneArgs, tuneRun } from "./run.mjs";

const say = line => console.error(line);

/** One line of the progress, over the last one on a terminal; elsewhere a line when the step changes and every 2 s. */
function progress(out = process.stderr) {
    let last = "", at = 0;
    return (step, text) => {
        if (out.isTTY) out.write(`\r${text}\x1b[K`);
        else if (step !== last || Date.now() - at > 2000) { out.write(`${text}\n`); at = Date.now(); }
        last = step;
    };
}

/** An error of the command's own, with whether a stop was asked (`stopped`), for its JSON line (`errorLine`). */
const stopped = (message, asked = true) => Object.assign(new Error(message), { stopped: asked });

/** The JSON line of a failure the command raises itself, where it runs with --json, as the engine writes its own
 *  (docs/other-tools.md): a refusal (the rig held, an engine answering, the battery), a file that is not here, an engine
 *  that could not start or ended without its error line. None where the engine's own was passed on. */
export function errorLine(e) {
    if (e.told) return;
    process.stdout.write(`${JSON.stringify({ event: "error", message: e.message, stopped: !!e.stopped, exit_code: 1 })}\n`);
}

/** Runs the engine's `tune` of `file` (the catalog's file) with the start's engine arguments `args` (modes.mjs, `plan`)
 *  and variables `env`, on the engine `engine` ([the exe] or a stand-in's [node, script]); `port` is where an engine of the
 *  app's would answer. `check`, `forget`, `json`, `share` as the command's flags. Gives the exit status: 0 where the tune
 *  ended (whatever it found), else an error with the tune's words (`told` where the engine's error line was passed on). */
export async function tuneCommand({ file, args, env, port, engine, check = false, forget = false, json = false, share = false }) {
    if (!forget) {
        // Nothing else on the GPU while a tune times it: no engine serving, no other job of the rig's.
        const who = await holder(KEYHOLE);
        if (who) throw new Error(`the rig is held (${who}): a tune runs with the engine stopped and no other job running; stop it first, then tune`);
        if (await answers(port)) throw new Error(`an engine answers on port ${port}: a tune runs with the engine stopped; stop it first, then tune`);
        if ((await onBattery()) === true) throw new Error(PLUG_IN);
    }
    const end = new AbortController(), began = Date.now();
    for (const sign of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(sign, () => end.abort());
    const rig = forget ? { release: () => {}, lock: "", line: "" } : await take(KEYHOLE, { signal: end.signal, what: "tune this card", told: who => who && say(`waiting for the rig: ${who}`) });
    if (!rig) throw stopped("stopped: nothing changed");
    sweepStops(DATA); // those a command ended hard left
    const show = progress(), seen = {};
    let said = false;
    // With --json, every line the engine prints on its standard output is passed on as it is, in its order.
    const raw = line => { if (json) process.stdout.write(`${line}\n`); };
    const heard = event => {
        seen[event.event] = event;
        if (json) return;
        if (event.event === "searching" || event.event === "deciding") return show(event.event, `tune: ${progressWords(event)}`);
        if (process.stderr.isTTY && (event.event === "verdict" || event.event === "done" || event.event === "error")) process.stderr.write("\r\x1b[K");
        if (event.event === "start" || event.event === "verdict" || (event.event === "done" && !said)) say(`tune: ${event.said}`);
        if (event.event === "verdict") said = true;
    };
    let ran;
    try {
        ran = await tuneRun({ program: engine, args: tuneArgs(args, { check, forget }), env, cwd: KEYHOLE, folder: DATA, signal: end.signal, heard, raw, errs: say, rig });
    } finally {
        rig.release();
    }
    if (ran.code !== 0 || seen.error || !seen.done) {
        if (process.stderr.isTTY && !json) process.stderr.write("\r\x1b[K");
        // The engine's own error line has been passed on; one it did not print (it could not start, or ended without
        // saying why) is the command's to write.
        if (seen.error) throw Object.assign(new Error(seen.error.message), { told: true });
        throw stopped(ran.error ? `the engine could not be started (${ran.error.code ?? ran.error.message})` : `the engine's tune ended with status ${ran.code} without saying why`, end.signal.aborted);
    }
    if (share && seen.start) {
        const r = tuneReport({ start: seen.start, verdict: seen.verdict, done: seen.done, file, how: "`keyhole-cli tune`", seconds: (Date.now() - began) / 1000 });
        console.log(`# ${r.title}\n\n${r.text}\n\nTo share it, open this link: GitHub's form for a new issue with the report filled in, for you to read and send:\n${r.url}`);
    }
    return 0;
}
