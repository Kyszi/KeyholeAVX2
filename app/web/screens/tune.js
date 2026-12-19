// "Tune for this card" on the page (app/tune.mjs): the Start page's one line, where a tune can matter for the file chosen
// (this card has no tuned kernel shapes for it, or its tune is unverified since the driver changed), and the Settings
// screen's row "Tune this card", for every card: the state in one line, and Tune, Re-check and Forget. A run under way
// shows one line of its progress and Stop, in the place it was started from and in the other; a finished one its verdict
// in a sentence and Share on GitHub (GitHub's form for a new issue, filled in, for the person to read and send).
//
// What the state is comes from the engine alone: the running engine's own word (/v1/models' `tune`) where it runs the
// file, else `engine inspect`'s account (the state, the tune file's entry, whether a tune covers the file). Where neither
// is known, nothing is said.
import { copyButton } from "../ui/copy.js";
import { el } from "../ui/dom.js";
import { page, post } from "../ui/page.js";

let asked = null, said = null, put = ""; // a question on the line ({ word, what }), a refusal or Forget's sentence ({ file, text, bad }), the verdict put away
const running = app => ["waiting", "starting", "loading", "ready"].includes(app.phase);
const fileOf = (app, word) => (app.catalog ?? []).flatMap(m => m.files).find(f => f.modes.some(x => x.word === word)) ?? null;
const day = date => { const d = new Date(`${date}T12:00:00`); return Number.isNaN(+d) ? date : d.toLocaleDateString("en-GB", { day: "numeric", month: "long" }); };
const pct = x => `${x >= 0 ? "+" : ""}${(100 * x).toFixed(1)}%`;
const upper = text => String(text ?? "").replace(/^./, c => c.toUpperCase());

/** What is known of the tune of `word`'s file: { file, state, entry, covers, note }; null where nothing is. */
export function tuneOf(app, word) {
    const file = fileOf(app, word);
    if (!file) return null;
    const known = app.tune?.files?.[file.id] ?? null, served = page.state.status?.served?.tune;
    const live = app.phase === "ready" && fileOf(app, app.ran?.mode)?.id === file.id && typeof served === "string" ? served : null;
    if (!known && !live) return null;
    // A running engine says none or unverified only of a file a tune covers.
    return { file, state: live ?? known.state, entry: known?.entry ?? null, covers: known ? known.covers : true, note: known?.note ?? null };
}

/** The driver change the load's line names ("the driver changed since this card was tuned (A to B)"), or "". */
const driverChange = note => /the driver changed since this card was tuned \(([^)]*)\)/.exec(note ?? "")?.[1] ?? "";

/** The state in one line, as the Settings row says it. */
export function stateWords(t) {
    if (!t) return "";
    if (!t.covers) return "A tune is of Qwen4-35B-A3B's files whose experts are in K-quants or IQ4_XS (unsloth's): this file takes the engine's own shapes.";
    const e = t.entry, v = e?.verdict;
    if (t.state === "built-in") return "Built-in shapes for this card's family.";
    if (t.state === "tuned") return e ? `Tuned on ${day(e.date)}, driver ${e.driver}: writing ${pct(v.writes)}, reading ${pct(v.reads)} of the GPU's time.` : "Tuned: this card's own shapes run.";
    if (t.state === "checked") return e ? `Checked on ${day(e.date)}: the defaults are best here.` : "Checked: the defaults are best here.";
    if (t.state === "unverified") {
        const moved = driverChange(t.note);
        return moved ? `Unverified since the driver changed (${moved}): the defaults run until a Re-check.` : "Unverified: the defaults run until a Re-check.";
    }
    if (t.state === "none") return "Not tuned: this card has no tuned kernel shapes for this file yet.";
    return "";
}

/** Begins a tune (`check`: its saved tune judged again) of `word`'s file: the engine is stopped first where it runs, and a
 *  reply being written is asked about first, on the line. */
async function begin(app, word, check, again, sure = false) {
    if (running(app) && page.state.busy && !sure) { asked = { word, what: check ? "recheck" : "tune" }; return again(); }
    [asked, said, put] = [null, null, ""];
    const answer = await post("/api/app/tune", { word, check, stop: running(app), reply: sure });
    if (answer.status !== 200) said = { file: fileOf(app, word)?.id, text: `${check ? "Not checked" : "Not tuned"}: ${answer.error}.`, bad: true };
    again();
}
async function forget(app, word, again) {
    asked = null;
    const answer = await post("/api/app/tune-forget", { word });
    said = { file: fileOf(app, word)?.id, text: answer.status === 200 ? `${upper(answer.said)}.${running(app) ? " The engine that runs keeps its shapes until its next start." : ""}` : `Not forgotten: ${answer.error}.`, bad: answer.status !== 200 };
    again();
}

/** The verdict's head by its state word; any other state has none, and its sentence stands alone. */
const HEADS = { tuned: "Tuned.", checked: "Checked.", none: "Nothing written.", forgotten: "Forgotten." };
/** The verdict in a sentence: a head by its state, then the engine's own sentence as it gave it. */
function verdictWords(job) {
    const v = job.verdict ?? job.done ?? {}, state = v.state ?? job.done?.state, text = upper(v.said ?? job.done?.said ?? "");
    const said = text && !/[.!?]$/.test(text) ? `${text}.` : text;
    return HEADS[state] ? [el("b", {}, HEADS[state]), said && ` ${said}`] : said;
}

/** The line of a run under way: waiting (for the engine to stop, or for the job that holds the GPU), then the engine's
 *  step, its count and its total, as the engine gives them (a total may grow while the verdict is undecided). */
function progressText(job) {
    const step = job.step, n = x => Number(x ?? 0).toLocaleString("en-US");
    if (job.state === "waiting") return job.holder ? `Waiting for the GPU: ${job.holder}…` : "Waiting for the engine to stop and the GPU to be free…";
    if (!step) return `${job.check ? "Re-checking" : "Tuning"}: loading…`;
    const unit = step.event === "searching" ? "kernel" : step.unit === "tokens" ? "token" : step.unit ?? "";
    return `${step.event === "searching" ? "Searching" : "Deciding"}: ${unit} ${n(step.done)} of ${n(step.total)}`;
}

/** What the screens are drawn again for: the tune's state without its progress, which `freshen` writes in place, so that
 *  a field being typed in is not taken away twice a second while a tune runs. */
export const tuneKey = app => JSON.stringify({ ...app.tune, job: app.tune?.job && { ...app.tune.job, step: null, holder: null } });
/** The progress line of a run under way, written in place on the screen as it is. */
export function freshen(app) {
    const job = app.tune?.job;
    if (!job || !["waiting", "running"].includes(job.state)) return;
    for (const node of document.querySelectorAll("[data-name=tune-progress] .tune-words")) if (node.textContent !== progressText(job)) node.textContent = progressText(job);
}

/** A run of `file`'s tune, where the last one is of it: its progress and Stop, or how it ended, with Share. */
function runOf(app, file, again) {
    const job = app.tune?.job;
    if (!job || job.file !== file.id || put === `${job.file} ${job.since}`) return null;
    if (job.state === "waiting" || job.state === "running") {
        return el("p", { class: "tune-run small", role: "status", "data-name": "tune-progress" }, el("span", { class: "tune-words" }, progressText(job)),
            el("button", { type: "button", class: "btn small", "data-name": "tune-stop", onclick: () => post("/api/app/tune-stop") }, "Stop"));
    }
    const away = el("button", { type: "button", class: "link small", "data-name": "tune-done", onclick: () => { put = `${job.file} ${job.since}`; again(); } }, "Done");
    if (job.state === "stopped") return el("p", { class: "tune-run small muted", "data-name": "tune-stopped" }, "Stopped: nothing changed. ", away);
    if (job.state === "error") return el("p", { class: "tune-run notice bad", "data-name": "tune-failed" }, `The tune failed: ${job.error}. `, away);
    return el("div", { class: "tune-verdict", "data-name": "tune-verdict" },
        el("p", { class: "small" }, verdictWords(job)),
        job.report && el("p", { class: "tune-share" },
            el("a", { class: "btn small primary", href: job.report.url, target: "_blank", rel: "noopener noreferrer", "data-name": "tune-share", title: "GitHub's form for a new issue, filled in: you read it and send it" }, "Share on GitHub"),
            copyButton({ label: "Copy the report", words: true, text: () => `# ${job.report.title}\n\n${job.report.text}` }), away),
        job.report && el("p", { class: "tiny faint" }, "The report holds the card, its driver and the verdict, no folder or name of yours: each one helps choose the shapes a release builds in."));
}

/** The question on the line, where one waits: a reply being written, or Forget. */
function question(app, word, again) {
    if (asked?.word !== word) return null;
    const no = el("button", { type: "button", class: "link", "data-name": "tune-cancel", onclick: () => { asked = null; again(); } }, "Cancel");
    if (asked.what === "forget") return el("p", { class: "tune-ask small", "data-name": "tune-ask" }, `Forget this card's tune of ${fileOf(app, word)?.id}? The defaults run from the engine's next start. `,
        el("button", { type: "button", class: "btn small danger", "data-name": "tune-forget-yes", onclick: () => forget(app, word, again) }, "Forget it"), " ", no);
    return el("p", { class: "tune-ask small", "data-name": "tune-ask" }, "A reply is being written: the engine stops for the tune, and the reply with it. ",
        el("button", { type: "button", class: "btn small", "data-name": "tune-anyway", onclick: () => begin(app, word, asked.what === "recheck", again, true) }, "Stop it and go on"), " ", no);
}

/** The Start page's line for the file of `word`: only where a tune can matter (no tuned shapes for it on this card, or
 *  its tune unverified), or a run of it is under way or just ended. Null otherwise, and where nothing is known. */
export function tuneLine(app, word, again) {
    const t = tuneOf(app, word), file = fileOf(app, word);
    if (!file) return null;
    const run = runOf(app, file, again), ask = question(app, word, again), told = said?.file === file.id ? el("p", { class: `tune-said small${said.bad ? " bad" : ""}` }, said.text) : null;
    if (run || ask || told) return el("div", { class: "tune-line", "data-name": "tune-line" }, run, ask, told);
    if (!t?.covers || !["none", "unverified"].includes(t.state) || app.tune?.job && ["waiting", "running"].includes(app.tune.job.state)) return null;
    const recheck = t.state === "unverified" && !!t.entry;
    const go = el("button", { type: "button", class: "link", "data-name": recheck ? "tune-recheck" : "tune-go", onclick: () => begin(app, word, recheck, again) }, recheck ? "Re-check" : "Tune for this card");
    return el("p", { class: "tune-line start-lacks muted small", "data-name": "tune-line" },
        recheck ? [driverChange(t.note) ? "The driver changed since this card was tuned: the defaults run. " : "This card's tune is unverified: the defaults run. ", go, " (under a minute)."]
            : ["This card has no tuned kernel shapes yet. ", go, " (a few minutes) may make it faster."]);
}

/** The Settings screen's row, "Tune this card", for the file of `word`: the state in one line, Tune, Re-check and Forget,
 *  and a run's progress or verdict under them. */
export function tuneRow(app, word, again) {
    const t = tuneOf(app, word), file = fileOf(app, word), job = app.tune?.job, under = !!job && ["waiting", "running"].includes(job.state);
    const here = !!file && (app.models ?? []).some(i => i.id === file.id && i.here), covered = here && t?.covers !== false && /Qwen4-35B-A3B/.test(file.id);
    // Re-check judges a tune that runs or that a driver update left unverified; a checked entry runs as it is, and one the
    // engine's defaults outgrew has nothing left to judge (the engine forgets it). Forget takes any entry out.
    const saved = !!t?.entry, checkable = saved && ["tuned", "unverified"].includes(t.state), off = under || !!app.tune?.forgetting || !covered;
    const other = under && job.file !== file?.id ? el("p", { class: "tune-said small", "data-name": "tune-elsewhere" }, `A tune of ${job.file} is under way: these wait for it.`) : null;
    const words = !file ? "Choose a file on the Engine screen first." : !here ? `${file.id} is not on this PC.` : !/Qwen4-35B-A3B/.test(file.id) ? "A tune is of Qwen4-35B-A3B's files: this one takes its maker's shapes." : stateWords(t);
    const row = el("div", { class: "setting kind-tune", "data-key": "tune", title: "This card's own kernel shapes for the file, kept where a session writes or reads faster with them than with the defaults" },
        el("span", { class: "setting-name" }, el("span", { class: "setting-label", "data-text": "Tune this card" }, "Tune this card"), file && el("span", { class: "setting-was" }, file.id)),
        el("span", { class: "setting-control" },
            el("button", { type: "button", class: "btn small primary", "data-name": "tune-go", disabled: off, title: running(app) ? "The engine stops for it and starts again after" : "A few minutes", onclick: () => begin(app, word, false, again) }, "Tune"),
            el("button", { type: "button", class: "btn small", "data-name": "tune-recheck", disabled: off || !checkable, title: "The verdict alone on the saved tune, under a minute", onclick: () => begin(app, word, true, again) }, "Re-check"),
            el("button", { type: "button", class: "btn small", "data-name": "tune-forget", disabled: off || !saved, title: "Back to the defaults", onclick: () => { asked = { word, what: "forget" }; again(); } }, "Forget")),
        words && el("p", { class: "setting-says shown", "data-name": "tune-state" }, words, covered && running(app) && !under ? " The engine stops for a tune and starts again after." : ""),
        file && el("div", { class: "tune-under" }, other, runOf(app, file, again), question(app, word, again), said?.file === file.id && el("p", { class: `tune-said small${said.bad ? " bad" : ""}` }, said.text)));
    row.dataset.find = ["tune this card", "kernel shapes", "re-check", "forget", "faster", words].join(" ").toLowerCase();
    return el("section", { class: "card setting-group", "aria-label": "This card" }, el("h2", {}, "This card"), row);
}
