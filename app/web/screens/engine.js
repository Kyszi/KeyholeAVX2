// The Engine screen. With no engine running, the Start page: what to start (a model file on this PC, from a list, and
// its mode, each mode with what it does; with none on this PC, a way to the Models screen), and in a column beside it
// what this start needs (the effort, the context, the RAM, the folder the model works in, a way to every setting);
// where its experts will sit, and Start; under them a model of one's own (own.js), started with the same choices. With one running: its state and
// what can be done (stop, restart with other choices), its speed by request, its facts, the memory it holds of VRAM and
// RAM and this PC's parts (as in the side bar, ui/memory.js), the session by context length, the addresses and settings
// for other programs (connect.js), and the log's last lines.
import { engineState, facts, factValue, hardware, memory, pcParts } from "../facts.js";
import * as F from "../figures.js";
import { el, number } from "../ui/dom.js";
import { hardwareRows, memorySource, partsList } from "../ui/memory.js";
import { page, post, redraw } from "../ui/page.js";
import { speedFigures, speedGraphs, speedTable } from "../ui/speeds.js";
import { coming, gb, itemOf, making, tagsOf } from "./files.js";
import { benchCard } from "./bench.js";
import { connectCard, nearLan } from "./connect.js";
import { ownCard } from "./own.js";
import { card, checkSummary, drawn, head } from "./parts.js";
import { changed, scope, settingRow, settingsVersion, takes } from "./setting-row.js";
import { freshen, tuneKey, tuneLine } from "./tune.js";
import { updateNotice } from "./update.js";

let draft = null, wide = { folder: "", why: "" }, said = "", begun = false, choosing = false, drawnFor = [];
/** The start chosen here, by its mode's word: the Settings screen folds away the settings its engine does not take. */
export const chosenWord = () => draft?.mode ?? page.state.app?.settings.mode;
/** The Start page again over a running engine, with Restart with these (the Settings screen's way back to it). */
export const restartWith = () => { choosing = true; drawnFor = []; };
/** The engine started again at once with the settings as they are now, and the choices the Start page would offer (the
 *  mode, effort, context and folder of the settings): what the notice of changed settings and the card for other
 *  programs offer, where nothing else is to be chosen. */
export const restartNow = app => {
    const s = app.settings ?? {};
    return post("/api/app/restart", { mode: s.mode, effort: s.effort, context: s.context, folder: s.folder || page.state.folder });
};
/** A setting's value as the notice of changed settings says it. */
const shown = (c, v) => v == null || v === "" ? "default" : typeof v === "boolean" ? (v ? "on" : "off")
    : Array.isArray(v) ? (v.length ? v.map(x => (x && typeof x === "object" && x.name ? `${x.name}=${x.value}` : String(x))).join(", ") : "none")
    : typeof v === "number" ? `${number(v)}${c.unit ? ` ${c.unit}` : ""}` : String(v);
/** Settings changed since the engine that runs was started (the app's `stale`): which, from what to what (`changed`), and
 *  Restart now, which takes them with the same model and mode. */
export const changedNotice = app => el("p", { class: "notice calm", "data-name": "changed" },
    app.changed?.length ? ["Changed since this engine started: ", app.changed.map((c, i) => [i ? "; " : "", el("b", {}, c.label), `: ${shown(c, c.from)} → ${shown(c, c.to)}`]), ". "]
        : "Settings changed since this engine started. ",
    el("button", { type: "button", class: "link", "data-name": "restart-now", onclick: () => restartNow(app) }, "Restart now"), " to take them.");
let logOpen = false; // the log's last lines, folded until opened; kept open across the screen's drawings
const running = app => ["waiting", "starting", "loading", "ready"].includes(app.phase);
/** The contexts a mode takes, as the app says (app/settings.mjs, `contexts`). */
const contextsOf = (app, mode) => app.contextsOf?.[mode] ?? app.contexts ?? [];
/** The chosen start's file in the app's catalog, this PC's defaults for it (app/fit.mjs), and the context a choice of 0
 *  ("auto") comes to. */
const fileOf = (app, word) => (app.catalog ?? []).flatMap(m => m.files).find(f => f.modes.some(x => x.word === word));
const autoOf = (app, word, ctx = 0) => (ctx && app.fitsAt?.[ctx]?.[fileOf(app, word)?.id]) || app.fits?.byFile?.[fileOf(app, word)?.id] || {};
const ctxOf = (app, word, n) => n || autoOf(app, word).context || 32768;
/** The files on this PC that a start can run, in the catalog's order, each with its model's name: the Start page's
 *  list. Null until the app has looked at the models' folder. */
const onPc = app => (app.models == null ? null : (app.catalog ?? []).flatMap(m => m.files.filter(f => !f.checking && f.modes.length && app.models.some(i => i.id === f.id && i.here)).map(f => ({ ...f, family: m.name }))));
/** A file's mode for daily use (the first not for experiments): the one chosen with the file. */
const daily = file => (file.modes.find(m => !m.more) ?? file.modes[0]).word;
/** The first start's line over the choices: the chosen file's size, this PC's card, and where its experts will be
 *  (app/fit.mjs). None before the app has read this PC. */
function lede(app) {
    const file = fileOf(app, draft.mode), item = (app.models ?? []).find(i => i.id === file?.id), f = autoOf(app, draft.mode, ctxOf(app, draft.mode, draft.context)), card = app.pc?.gpu?.bytes;
    if (!file || !item || f.fits == null) return null;
    return `${file.id} is ${gb(item.size)}${card ? ` and this PC's card holds ${Math.round(card / 2 ** 30)} GB` : ""}: the engine keeps the experts it uses most in VRAM, `
        + (f.fits ? "the others in RAM, so no token reads the drive." : "more in RAM, and reads the rest from the drive when a token picks them.");
}
/** What each mode does, in a line and no speed (the Engine screen shows the speeds this PC gets). */
const SAYS = {
    Exact: "Every expert a token picks is computed: the text is the file's own, the same at every run, and one on the drive is waited for.",
    "Never waiting": "A wanted expert that neither VRAM nor RAM holds is stood in for by the best one held, so no token waits for the drive: faster where the drive is read, and the text is a little different from exact.",
};
const when = t => new Date(t).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
/** The GPU's resets that Windows logged (app/resets.mjs), each with its time to the second. */
const resetWords = list => list.map(r => `${new Date(r.at).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", second: "2-digit" })}: ${r.words} (${r.how})`).join("; ");
const range = ns => (ns.length > 1 && Math.min(...ns) !== Math.max(...ns) ? `${number(Math.min(...ns))} to ${number(Math.max(...ns))}` : number(ns[0]));
/** This PC's last load under a mode and context, else its last load of all, else none. */
const lastLoad = (app, mode, context) => app.loads?.[`${mode} ${context}`] ?? Object.values(app.loads ?? {}).sort((a, b) => b.when - a.when)[0] ?? null;

/** How long a load takes: this PC's last one where there is one, else the records' figure (23.6 to 25.0 s). */
function expected(app) {
    const last = lastLoad(app, app.ran?.mode ?? draft.mode, app.ran?.context ?? draft.context);
    return last ? { ms: last.seconds * 1000, words: `this PC's last load took ${last.seconds.toFixed(1)} s` } : { ms: 25000, words: "about 25 s" };
}
function progress(app) {
    if (app.phase === "waiting") return "Waiting for the rig…";
    if (app.phase === "starting") return "Starting…";
    return app.load ? `Loaded in ${app.load.seconds.toFixed(1)} s. Waiting for the engine to answer…` : `Loading the model: ${Math.round((Date.now() - app.since) / 1000)} s; ${expected(app).words}…`;
}

/** The settings set away from their defaults that the mode `word`'s engine does not take: a start of it leaves them out. */
function leftOut(app, word) {
    const s = app.settings, note = only => only.says.replace(/\.$/, "");
    const items = (app.schema ?? []).filter(item => item.only && !item.only.words.includes(word) && JSON.stringify(s[item.key] ?? null) !== JSON.stringify(item.default));
    const switches = (s.switches ?? []).map(sw => [sw.name, (app.switches ?? []).find(known => known.name === sw.name)?.only]).filter(([, only]) => only && !only.words.includes(word));
    return [...items.map(item => `${item.label} (${note(item.only)})`), ...switches.map(([name, only]) => `${name} (${note(only)})`)];
}

/** Where the experts sit under the choices made: the Start card's row under the mode, and the Engine screen's card while
 *  a load fills it. One bar of the file's experts on one scale: in VRAM (hatched: those a full context's keys take back
 *  from it), in RAM and on the drive, the counts under it, and whether no token reads the drive. The figures are this
 *  load's own line while it loads or runs, else this PC's last load of the file at this context, else app/fit.mjs's
 *  reckoning for this PC: the same as the model line's and the Models screen's. While a load runs before its line, the
 *  bar fills over the time this PC's last load took. */
function spread(app) {
    const ctx = ctxOf(app, draft.mode, draft.context), file = fileOf(app, draft.mode), f = autoOf(app, draft.mode, ctx);
    const total = file?.fit?.experts ?? F.MODES[draft.mode]?.experts ?? F.EXPERTS;
    const live = app.ran && app.ran.mode === draft.mode && app.ran.context === ctx && (app.phase === "loading" || app.phase === "ready") ? app.load : null;
    const vram = live?.vram ?? f.loaded;
    if (vram == null) return el("p", { class: "spread-source", "data-name": "spread" }, app.pc?.ram ? "Where the experts sit is reckoned once this PC's GPU is read; a start says it." : "Where the experts sit shows once this PC is read.");
    // A full context's keys take back from VRAM what the reckoning says (the engine's own count where a load said one).
    const back = f.lacks != null && f.loaded != null ? Math.max(0, f.loaded - (total - f.lacks)) : 0, stay = Math.min(vram, live?.stay ?? Math.max(0, vram - back));
    // Past 131,072 a 35B start's old keys and values take `pool` GB of the RAM locked before any expert (app/fit.mjs); a
    // file whose layers' experts differ is started with each kept at its own size where whole slots do not hold them.
    const gbRam = app.settings.ramGb ?? f.ram, bytesRam = gbRam ? (gbRam - (f.pool ?? 0)) * 1e9 : 0;
    const own = !!(gbRam && file?.fit?.sizes && f.lacks != null && F.ramHolds(file.fit, bytesRam, false) < f.lacks);
    const holds = live ? live.ram : gbRam && file?.fit ? F.ramHolds(file.fit, bytesRam, own) : 0;
    const ram = Math.max(0, Math.min(holds, total - vram)), ssd = total - vram - ram, ssdFull = total - stay - Math.max(0, Math.min(holds, total - stay));
    const filling = app.phase === "loading" && !app.load && app.ran?.mode === draft.mode && app.ran?.context === ctx;
    const part = filling ? Math.min(1, (Date.now() - app.since) / expected(app).ms) : 1;
    const share = n => `${Math.max(0, Math.min(100, (100 * n * part) / total)).toFixed(2)}%`, k = `${number(ctx / 1024)}k`;
    const item = (key, name, n, more) => el("span", { "data-tier": key }, el("i", { class: `key ${key}`, "aria-hidden": "true" }), `${name} `, el("b", {}, number(n)), more ? ` · ${more}` : "");
    const drive = f.fits ? 0 : f.drive ?? Math.ceil((ssdFull * (file?.fit?.mean ?? file?.fit?.slot ?? 0)) / 1e9);
    const pc = app.pc?.gpu ? `${app.pc.gpu.name}, ${Math.round(app.pc.gpu.bytes / 2 ** 30)} GB; ${(app.pc.ram / 2 ** 30).toFixed(1)} GB of RAM` : "";
    const from = live ? `this load's own line (${live.seconds.toFixed(1)} s)` : f.seen != null ? `this PC's last start of this file${f.seen ? `, ${when(f.seen)}` : ""}` : `reckoned for this PC${pc ? `: ${pc}` : ""}`;
    const said = `Of ${number(total)} experts: ${number(vram)} in VRAM at the load${stay < vram ? `, ${number(stay)} with a full context` : ""}; ${number(ram)} in RAM; ${number(ssd)} on the drive`;
    return el("div", { class: "spread" + (filling ? " filling" : ""), "data-name": "spread", title: gbRam && file?.fit ? `RAM: ${gbRam} GB${app.settings.ramGb == null ? " (auto)" : ""}, ${own ? `each expert at its own size, ${(file.fit.sizes.at(-1)[0] / 1e6).toFixed(2)} to ${(file.fit.sizes[0][0] / 1e6).toFixed(2)} MB` : `slots of ${((file.fit.sizes?.[0]?.[0] ?? file.fit.slot) / 1e6).toFixed(2)} MB`}` : "" },
        el("div", { class: "spread-bar", role: "img", "aria-label": said },
            el("span", { class: "sp-vram", style: `width: ${share(stay)}` }), el("span", { class: "sp-leaves", style: `width: ${share(vram - stay)}` }),
            el("span", { class: "sp-ram", style: `width: ${share(ram)}` }), el("span", { class: "sp-ssd", style: `width: ${share(ssd)}` })),
        el("div", { class: "spread-legend" },
            item("vram", "VRAM", vram, stay < vram ? `${number(stay)} at ${k} full` : ""),
            item("ram", "RAM", ram, gbRam ? `${gbRam} GB ${live && !live.locked ? "not locked" : "locked"}` : ""),
            item("ssd", "Drive", ssd, [ssdFull !== ssd && `${number(ssdFull)} at ${k} full`, drive > 0 && `${drive} GB`].filter(Boolean).join(", "))),
        el("p", { class: "spread-source" }, f.fits != null && el("span", { class: f.fits && !(f.more > 0) ? "fit good" : "fit warm" }, f.more > 0 ? `Needs ${f.more} GB more RAM to load. ` : f.fits ? "Fits this PC: no token reads the drive. " : `Reads up to ${drive} GB from the drive. `),
            `Of ${number(total)}: ${from}.${f.pool > 0 ? ` ${f.pool} GB of the RAM locked: the old positions' keys and values.` : ""}${stay < vram ? " Hatched: what a full context's keys take back from VRAM." : ""}`));
}

async function check(dir) {
    wide = { folder: dir, why: "" };
    if (!dir) return;
    const answer = await post("/api/app/folder", { folder: dir });
    wide = { folder: dir, why: answer.status === 200 ? answer.wide : "" };
    said = answer.status === 200 ? "" : `That folder: ${answer.error}.`;
    again();
}
// A folder dialog that is open, or a start on its way: a second click opens no second dialog, and a second Start does
// not come back refused ("the engine runs") over the first one's word.
let asking = false;
async function choose() {
    if (asking) return;
    [asking, said] = [true, "The folder dialog is open…"];
    again();
    const answer = await post("/api/app/pick", { from: draft.folder });
    asking = false;
    said = answer.status === 200 ? "" : `No folder: ${answer.error}.`;
    if (answer.folder) { draft = { ...draft, folder: answer.folder }; wide = { folder: answer.folder, why: answer.wide }; }
    again();
}
async function start(app) {
    if (asking) return;
    [asking, said] = [true, ""];
    const answer = await post(running(app) ? "/api/app/restart" : "/api/app/start", draft);
    asking = false;
    said = answer.status === 200 ? "" : `Not started: ${answer.error}.`;
    begun = answer.status === 200;
    choosing = choosing && !begun;
    again();
}
const again = () => { drawnFor = []; redraw.screens(); };

/** No model file on this PC: where to get one; or the models' folder the settings name is not there (a drive not plugged
 *  in), which the settings keep. */
function none(app) {
    const folder = app.models?.[0]?.folder?.replace(/[\\/][^\\/]+$/, "") || app.settings.models || "", away = (app.absent ?? []).find(a => a.key === "models");
    return card(away ? "The models' folder is not there" : "No models detected", null,
        away ? el("p", {}, el("code", { class: "path", title: away.path }, away.path), " is not there: plug in its drive, or choose another folder on the Models screen.")
            : el("p", { class: "muted" }, "Keyhole found no model file it can start in ", el("code", { class: "path", title: folder }, folder || "the models' folder"),
                ". Download one on the Models screen, or name there the folder your model files are in."),
        el("p", {}, el("button", { type: "button", class: "btn primary", "data-name": "go-models", onclick: () => redraw.go("models") }, "Go to Models")));
}
/** A log opened on this PC (app.mjs, "open-log": the engine's, the last run's, or their folder); a refusal is said by Start. */
const openLog = async which => { const answer = await post("/api/app/open-log", { which }); if (answer.status !== 200) { said = `${answer.error}.`; again(); } };
/** The app's last run, where it ended without closing (its host ended on a failure, the PC lost power): when, and its log
 *  kept, with Open the log; Dismiss puts the notice away. */
const crashNotice = app => app.crashed && el("p", { class: "notice warm", "data-name": "crashed", role: "status" },
    el("b", {}, "Keyhole ended last time without closing"), app.crashed.since ? ` (it had started ${when(app.crashed.since)})` : "", ". ",
    app.crashed.log ? ["Its log is kept as ", el("code", { class: "path", title: app.crashed.log }, app.crashed.log), ". ",
        el("button", { type: "button", class: "link", "data-name": "open-last-log", onclick: () => openLog("last") }, "Open the log")] : "Its log was not kept.",
    " ", el("button", { type: "button", class: "link", "data-name": "crash-seen", onclick: () => post("/api/app/crash-seen") }, "Dismiss"));
/** The engine that ended by itself, or a start that could not begin: what to do where the app knows the cause
 *  (app/engine/advice.mjs), the log's own words, and Open the log; and Windows' resets of the GPU since its start. */
const endedNotice = app => el("p", { class: "notice bad", role: "alert", "data-name": "ended" }, el("b", {}, "The engine stopped by itself. "),
    app.advice && [app.advice, " "], "Its log's last word: ", el("span", { class: "said-words" }, app.why), ". ",
    el("button", { type: "button", class: "link", "data-name": "open-log", onclick: () => openLog("engine") }, "Open the log"),
    app.reset?.when === "end" && app.reset.list.length > 0 && [el("br"), el("b", {}, "Windows reset the GPU: "), resetWords(app.reset.list), "."]);
/** What was wrong with the settings' file as the app read it, and where it is kept as it was (app/settings.mjs, `trouble`). */
const troubleNotice = app => app.trouble && el("p", { class: "notice warm", "data-name": "settings-trouble", role: "status" }, app.trouble.says);

/** The file to start, from those on this PC, and its mode: each mode the file has, with what it does. Another file
 *  chosen keeps the mode's name where it has that mode, else takes its mode for daily use. */
function picker(app, files, set) {
    const file = files.find(f => f.modes.some(m => m.word === draft.mode)) ?? null, item = (app.models ?? []).find(i => i.id === file?.id);
    const named = file?.modes.find(m => m.word === draft.mode)?.name, chosen = file?.modes.find(m => m.word === draft.mode) ?? file?.modes[0];
    const toFile = id => { const next = files.find(f => f.id === id); set("mode", next.modes.find(m => m.name === named && !m.more)?.word ?? daily(next)); };
    return el("div", { class: "pick" },
        el("label", { class: "field-row" }, el("span", {}, "Model"),
            el("select", { "data-name": "file", onchange: e => toFile(e.target.value) },
                [...new Set(files.map(f => f.family))].map(name => el("optgroup", { label: name },
                    files.filter(f => f.family === name).map(f => el("option", { value: f.id, selected: f === file }, f.id + (f.more ? " (for experiments)" : ""))))))),
        file && el("p", { class: "file-facts small" }, el("span", { class: "muted" }, `${gb(item?.size ?? 0)} · ${file.quant}`), tagsOf(app.fits, file.id)),
        // The mode: a switch where the file has more than one, with what the chosen one does under it.
        file && el("div", { class: "field-row modes-row" }, el("span", {}, "Mode"), el("div", { class: "mode-pick", "data-name": "mode" },
            file.modes.length > 1
                ? el("div", { class: "segments", role: "group", "aria-label": "Mode" }, file.modes.map(m => el("button", { type: "button", "data-name": `mode-${m.word}`, "aria-pressed": String(m.word === chosen.word), onclick: () => set("mode", m.word) },
                    m.name, m.more && el("span", { class: "tag" }, "experimental"))))
                : el("div", { class: "mode-one" }, el("b", {}, chosen.name), chosen.more && el("span", { class: "tag" }, "experimental"), el("span", { class: "faint small" }, "this file's one mode")),
            el("p", { class: "mode-says" }, SAYS[chosen.name] ?? ""))),
        file && el("div", { class: "field-row spread-row" }, el("span", {}, "Experts"), spread(app)),
        file && lacks(app, draft.mode),
        file && tuneLine(app, draft.mode, again));
}

/** What a start of `word` lacks now, by the host's plan of it (app.starts; app/engine/modes.mjs): why it cannot start;
 *  else the extras it would go without, with a button that downloads them; else, while no engine runs, an extra it uses
 *  that is an earlier release (or was made from one), with a button that updates it (or makes it again); else an extra
 *  made on this PC that would make it faster, with a button that makes it. One line at most. */
function lacks(app, word) {
    const st = app.starts?.[word], extra = id => (app.catalog ?? []).flatMap(m => m.extras).find(x => x.id === id);
    if (!st) return null;
    if (st.error) return el("p", { class: "start-lacks notice bad" }, `${st.error}.`);
    const missing = st.without.map(extra).filter(Boolean), quicker = st.faster.map(extra).filter(Boolean);
    const told = answer => { said = answer.status === 200 ? "" : `${answer.error}.`; again(); };
    if (missing.length) {
        const fetch = missing.filter(x => !coming(itemOf(app, x.id))), size = fetch.reduce((n, x) => n + (itemOf(app, x.id)?.size ?? 0), 0);
        return el("p", { class: "start-lacks notice warm" }, `Starts without ${missing.map(x => `${x.what} (${x.lack})`).join(" or ")}. `,
            fetch.length ? el("button", { type: "button", class: "link", "data-name": "get-extras", onclick: async () => {
                for (const x of fetch) { const answer = await post("/api/app/download", { file: x.id }); if (answer.status !== 200) return told(answer); }
                told({ status: 200 });
            } }, `Download ${fetch.length === 1 ? "it" : "them"}, ${gb(size)}`) : el("span", { class: "muted" }, "Downloading: see Models."));
    }
    // An extra this start uses that is an earlier release, or was made from one: the newer one offered.
    const old = st.used.map(extra).filter(Boolean).map(x => [x, x.from ? extra(x.from) : x]).find(([x, src]) => itemOf(app, x.id)?.older || itemOf(app, src?.id)?.older);
    if (old && !running(app)) {
        const [y, src] = old, item = itemOf(app, src.id);
        if (item?.older) return el("p", { class: "start-lacks notice warm" }, `${src.news || `A newer release of ${src.what} is out`}. `,
            item.job && !["error", "paused"].includes(item.job.state) ? el("span", { class: "muted" }, "Updating: see Models.")
                : el("button", { type: "button", class: "link", "data-name": "update-extra", onclick: async () => told(await post("/api/app/download", { file: src.id })) }, `Update it, ${gb(item.size)}`));
        return el("p", { class: "start-lacks muted small" }, `${y.what.replace(/^t/, "T")} was made from an earlier release of ${src.what}. `,
            making(app) ? el("span", {}, app.make.id === y.id ? "Being made again…" : "")
                : el("button", { type: "button", class: "link", "data-name": "make-extra", onclick: async () => told(await post("/api/app/make", { file: y.id, again: true })) }, "Make it again, a few seconds"));
    }
    const x = quicker[0];
    if (!x || running(app)) return null;
    return el("p", { class: "start-lacks muted small" }, `${x.what.replace(/^t/, "T")} would draft faster. `,
        making(app) ? el("span", {}, app.make.id === x.id ? "Being made…" : "")
            : el("button", { type: "button", class: "link", "data-name": "make-extra", onclick: async () => told(await post("/api/app/make", { file: x.id })) }, "Make it, a few seconds"));
}

/** What to start, and Start; with no model file on this PC, the way to the Models screen in their place. */
function choices(app) {
    const files = onPc(app);
    if (files == null) return card("What to start", null, el("p", { class: "muted" }, "Looking at the models' folder…"));
    if (!files.length) return none(app);
    const s = app.settings, left = leftOut(app, draft.mode), auto = autoOf(app, draft.mode), ctx = ctxOf(app, draft.mode, draft.context);
    // The settings a start is chosen with, as the Settings screen has them: the RAM, reckoned for the context chosen here,
    // pictures and the mode's LoRA adapter. The rest are there.
    const at = scope(app, draft.mode, ctx), item = key => (app.schema ?? []).find(i => i.key === key), altered = changed(at);
    const rows = [["ramGb", "RAM"], ["vision", "Vision"], ["lora", "LoRA"], ["lora35", "LoRA"]].map(([key, short]) => [item(key), short]).filter(([i]) => i && takes(i, draft.mode));
    const set = (name, value) => { draft = { ...draft, [name]: value }; again(); };
    const recent = (s.recent ?? []).filter(dir => dir !== draft.folder);
    return card("What to start", null, el("div", { class: "choose" },
        picker(app, files, set),
        el("div", { class: "form" },
            el("div", { class: "field-row" }, el("span", {}, "Effort"), el("div", { class: "segments", role: "group", "aria-label": "Effort" },
                F.EFFORTS.map(e => el("button", { type: "button", "data-name": "effort-" + e, "aria-pressed": String(draft.effort === e), onclick: () => set("effort", e) }, e)))),
            el("label", { class: "field-row" }, el("span", {}, "Context"), el("select", { "data-name": "context", onchange: e => set("context", Number(e.target.value)) },
                // A context of 0 is "auto": the chosen file's longest exact one on this PC, reckoned at each start (app/fit.mjs).
                el("option", { value: "0", selected: !draft.context }, `Auto: ${(auto.context ?? 32768) / 1024}k tokens`),
                contextsOf(app, draft.mode).map(n => el("option", { value: String(n), selected: draft.context === n },
                    `${n / 1024}k tokens` + (n === auto.context ? " (longest exact)" : n > 262144 ? " (16-bit keys, old ones in RAM)" : n > 131072 ? " (16-bit keys)" : ""))))),
            el("p", { class: "hint-line muted small" }, `${F.effort(draft.effort, ctx)}. ${F.context(ctx, draft.effort, draft.mode)}.`),
            rows.map(([i, short]) => settingRow(i, at, short)),
            left.length > 0 && el("p", { class: "mode-left notice warm" }, el("b", {}, "Left out for this mode: "), left.join("; "), "."),
            el("div", { class: "field-row" }, el("span", {}, "Folder"), el("div", { class: "folder-row" },
                el("input", { type: "text", class: "path", "data-name": "folder", value: draft.folder, title: draft.folder, spellcheck: false, "aria-label": "The folder the model works in",
                    onchange: e => set("folder", e.target.value.trim()) }),
                el("button", { type: "button", class: "btn", "data-name": "pick-folder", onclick: choose }, "Choose…"))),
            recent.length > 0 && el("p", { class: "recent small" }, "Recent: ", recent.map((dir, i) => [i > 0 && " · ", el("button", { type: "button", class: "link", title: dir, onclick: () => set("folder", dir) }, dir.split(/[\\/]/).pop() || dir)])),
            wide.why && el("p", { class: "notice warm" }, el("b", {}, "A wide folder: "), wide.why, ". Every read and write there is asked, one at a time."),
            el("p", { class: "all-settings small" }, el("button", { type: "button", class: "link", "data-name": "all-settings", onclick: () => redraw.go("settings") }, "All settings"),
                el("span", { class: "muted" }, altered > 0 ? ` · ${altered} changed from their defaults` : ": memory, replies, the chat, the window")))),
        el("div", { class: "go" },
            el("button", { type: "button", class: "btn primary big", "data-name": "start", disabled: app.phase === "stopping" || making(app) || !!app.starts?.[draft.mode]?.error, onclick: () => start(app) },
                running(app) ? "Restart with these" : app.phase === "stopping" ? "Stopping…" : "Start"),
            choosing && el("button", { type: "button", class: "btn", onclick: () => { choosing = false; again(); } }, "Cancel"),
            el("span", { class: "go-words", "aria-live": "polite" }, said || (["loading", "starting", "waiting"].includes(app.phase) ? progress(app) : ""))));
}

/** A card of the running engine, named so that a wide window can place it (styles/screens.css, .run-cards). */
const part = (name, node) => { node.dataset.part = name; return node; };

/** The session by the context each request held. */
function bands(list) {
    if (!list.length) return null;
    const k = n => `${n / 1024}k`;
    return el("table", { class: "table" }, el("thead", {}, el("tr", {}, ["Context", "Requests", "Tokens", "tok/s", "From VRAM", "Stood in"].map(h => el("th", {}, h)))),
        el("tbody", {}, list.map(b => el("tr", {}, el("td", {}, b.from ? `${k(b.from)} to ${k(b.from + 16384)}` : "under 16k"), el("td", { class: "num" }, number(b.requests)),
            el("td", { class: "num" }, number(b.written)), el("td", { class: "num" }, (b.written / Math.max(b.seconds, 0.01)).toFixed(1)),
            el("td", { class: "num" }, b.told ? `${(b.vram / b.told).toFixed(1)}%` : "–"), el("td", { class: "num" }, b.told ? `${(b.stood / b.told).toFixed(1)}%` : "–")))));
}

/** Whether a start made from this screen has just become an engine that answers: once, and then the chat is shown if
 *  this screen still is (the router's to decide). A start that ended, or was stopped, says no more. */
let moved = false; // the page has seen the start's state since its Start: the answer can come before the event that says so
export function answered(app) {
    if (begun && app.phase !== "ended" && app.phase !== "idle") moved = true;
    if ((app.phase === "ended" || app.phase === "idle") && moved) begun = moved = false;
    if (!begun || app.phase !== "ready") return false;
    begun = moved = false;
    return true;
}

export function drawEngine(root) {
    const st = page.state, app = st.app, s = st.status, c = s.counts ?? {}, settings = app.settings;
    // The last start's choices until the person makes others here (a context of 0 is one: auto).
    draft ??= { mode: settings.mode, effort: settings.effort, context: settings.context, folder: settings.folder || st.folder };
    // A mode whose file is not on this PC gives way to the first file there, in its mode for daily use.
    const files = onPc(app);
    if (files?.length && !files.some(f => f.modes.some(m => m.word === draft.mode))) draft = { ...draft, mode: daily(files[0]) };
    // A context the chosen mode does not take (past 131,072 Qwen4-35B-A3B's alone, 524,288 its exact modes of the files in
    // 4 to 6 bits) becomes the longest it takes below it.
    const takes = contextsOf(app, draft.mode);
    if (takes.length && draft.context && !takes.includes(draft.context)) draft = { ...draft, context: Math.max(takes[0], ...takes.filter(n => n < draft.context)) };
    if (wide.folder !== draft.folder) check(draft.folder);
    const loading = ["loading", "starting", "waiting"].includes(app.phase);
    // What the screen is drawn from: what the person chose and the app's state, and what moves by itself (the engine's
    // figures and log, many times a second while it writes; a load's seconds). A list that is open, or a field being
    // typed in, would be taken away by a drawing: while one of the screen's fields has the focus, only a change of the
    // first kind draws it.
    const chosen = [app.phase, JSON.stringify(draft), wide.why, said, choosing, app.why, app.holder, JSON.stringify(app.load), app.modes?.length, JSON.stringify(app.loads), JSON.stringify(app.checks),
        JSON.stringify(settings), JSON.stringify(app.absent), JSON.stringify(app.trouble), JSON.stringify(app.crashed), app.advice, app.stale, settingsVersion(), JSON.stringify(app.mcp), JSON.stringify(app.reset), JSON.stringify(app.fits), JSON.stringify(app.update), JSON.stringify(app.own), JSON.stringify(app.bench), tuneKey(app), st.status?.served?.tune, st.busy].join("|");
    const moving = [JSON.stringify(s), JSON.stringify(app.models), JSON.stringify(app.starts), JSON.stringify(app.make), JSON.stringify(app.tail), JSON.stringify(app.usage), JSON.stringify(app.hw), JSON.stringify(app.pc), st.chat.items.length, loading && Math.floor(Date.now() / 1000)].join("|");
    const typing = root.contains(document.activeElement) && document.activeElement.matches("select, textarea, input:not([type=checkbox], [type=button])");
    freshen(app); // a tune's progress, in place (screens/tune.js)
    if (root.dataset.screen === "engine" && chosen === drawnFor[0] && (moving === drawnFor[1] || typing)) return; // drawn already, and the screen is still this one
    [drawnFor, root.dataset.screen] = [[chosen, moving], "engine"];
    if (!running(app) || choosing) {
        const firstRun = !Object.keys(app.loads ?? {}).length;
        return drawn(root,
            head(running(app) ? "Restart with other choices" : "Start the engine", firstRun && files?.length ? lede(app) : null),
            updateNotice(app),
            crashNotice(app),
            troubleNotice(app),
            app.phase === "ended" && endedNotice(app),
            choices(app),
            ownCard(app, draft, again, running(app)),
            benchCard(app, running(app), again),
            !running(app) && files?.length > 0 && connectCard({ url: `http://127.0.0.1:${app.settings?.port ?? 8080}`, id: fileOf(app, draft.mode)?.id ?? "", ctx: ctxOf(app, draft.mode, draft.context), lan: nearLan(app) }, again, app, () => restartNow(app)),
            card(null, null, checkSummary(app), el("button", { type: "button", class: "link small", onclick: () => redraw.go("models") }, "Every line, and the models' files")));
    }
    const ready = app.phase === "ready", rows = facts(st), { what, now } = engineState(st), held = memory(st), hw = hardware(st), parts = pcParts(st);
    const expect = F.MODES[app.ran?.mode]?.tps; // the records' speed of this mode, said until this session has its own
    const pace = parseFloat(s.speed), live = s.state === "Writing" && pace > 0 ? { w: pace } : s.state === "Reading" && pace > 0 ? { r: pace } : null, lines = speedFigures(c.speeds ?? [], live);
    drawn(root,
        head("Engine", ready ? `${what}${now ? `: ${now}` : ""}` : progress(app),
            el("button", { type: "button", class: "btn", onclick: () => { choosing = true; again(); } }, "Restart with other choices"),
            el("button", { type: "button", class: "btn danger", "data-name": "stop", onclick: () => post("/api/app/stop") }, app.phase === "waiting" ? "Stop waiting" : "Stop")),
        updateNotice(app),
        app.phase === "waiting" && el("p", { class: "notice warm" }, el("b", {}, "Waiting for the rig: "), el("span", { class: "said-words" }, app.holder), ". Two engines do not fit in this PC's memory."),
        app.reset?.when === "start" && app.reset.list.length > 0 && el("p", { class: "notice warm" }, el("b", {}, "Windows reset the GPU before this start: "), resetWords(app.reset.list), ". The engine's log has a line for each."),
        app.stale && changedNotice(app),
        loading && card("Where the experts will sit", null, spread(app)),
        ready && el("div", { class: "kpis" },
            el("div", { class: "kpi" }, el("span", {}, "Writing, this session"), el("b", { class: "num" }, c.session ? c.session.toFixed(1) : "–"),
                el("small", {}, c.peakWrite ? `tok/s; best ${c.peakWrite.toFixed(1)}` : expect ? `tok/s; this mode: ${expect}` : "tok/s")),
            el("div", { class: "kpi" }, el("span", {}, "Reading prompts, this session"), el("b", { class: "num" }, c.read ? number(Math.round(c.read)) : "–"),
                el("small", {}, s.state === "Reading" && s.speed ? `${s.speed} now` : c.lastRead ? `tok/s; last ${number(Math.round(c.lastRead))}, best ${number(Math.round(c.peakRead))}` : "tok/s")),
            el("div", { class: "kpi" }, el("span", {}, "Tokens a pass"), el("b", { class: "num" }, c.perPass ? c.perPass.toFixed(2) : "–"),
                el("small", {}, c.keptShare != null ? `${(100 * c.keptShare).toFixed(0)}% of drafts kept` : c.head?.startsWith("on") ? `${c.head.replace(/^on, up to (\d+) drafts a pass$/, "the head on, $1 drafts")}; no reply yet` : "no head")),
            el("div", { class: "kpi" }, el("span", {}, "Picks from VRAM"), el("b", { class: "num" }, s.tiers ? `${s.tiers[0]}%` : "–"),
                el("small", {}, s.tiers ? `RAM ${s.tiers[1]}%, drive ${s.tiers[2]}%${c.stood != null ? `; stood in ${c.stood.toFixed(1)}%` : c.exact ? "; exact" : ""}` : "no reply yet"))),
        // Two stacks, the graphs on the left and the words and tables on the right: each card follows the one over it, however
        // tall the one beside it is. In a wide window three: the speeds, the hardware over this PC's parts, and what runs
        // over the session's table (styles/screens.css, .run-cards, by each card's `data-part`).
        ready && el("div", { class: "grid two run-cards" }, el("div", { class: "stack" },
            // Each request's speed, newest last: writing and reading the prompt, a graph each on its own scale (ui/speeds.js).
            part("speed", card("Speed, each request of this session", c.speeds?.length ? `${c.speeds.length} ${c.speeds.length === 1 ? "request" : "requests"}` : null,
                lines.n ? speedGraphs(lines, { name: "engine", big: true }) : el("p", { class: "muted" }, "No request yet."), c.requests > 0 && speedTable(c))),
            (held || hw) && part("hardware", card(hw ? "Hardware" : "Memory", hw ? "Windows' counts" : memorySource(held), el("div", { class: "hw" }, hardwareRows(held, hw, true))))),
            el("div", { class: "stack" },
                part("running", card("Running", null, el("dl", { class: "facts" }, rows.map(f => el("div", { class: "fact" }, el("dt", {}, f.name), el("dd", {}, factValue(f))))))),
                c.bands?.length > 0 && part("session", card("This session by context length", null, bands(c.bands))),
                parts.length > 0 && part("pc", card("This PC", null, partsList(parts))))),
        ready && connectCard(s.served, again, app, () => restartNow(app)),
        benchCard(app, true, again),
        (app.tail ?? []).length > 0 && el("details", { class: "card log-card", open: logOpen, ontoggle: e => { logOpen = e.target.open; } },
            el("summary", {}, el("h2", {}, "The log, last lines"), el("span", { class: "card-note" }, "counts and seconds, as the engine writes them"),
                el("button", { type: "button", class: "link small", "data-name": "open-logs", title: "The folder of the engine's and the app's logs, the engine's selected",
                    onclick: e => { e.preventDefault(); e.stopPropagation(); openLog("logs"); } }, "Open the logs")),
            el("pre", { class: "log-tail" }, app.tail.slice(-10).join("\n"))));
}
