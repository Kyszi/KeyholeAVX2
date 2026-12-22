// The Models screen: the folder the model files are in; this PC and three files picked for it (models-picks.js); a tab
// a model; and the chosen model's files as a table (models-table.js: a file's size, its distance from the model's
// reference, the RAM it takes on this PC and what would come from the drive) beside a panel of the file shown
// (models-detail.js), where everything that can be done to it is (screens/files.js): download it (one at a time, the
// others queued), pause, resume or cancel, check it by its SHA-256, delete it; a file made on this PC from another,
// Make. A download under way has a line of its own over the tabs, whatever model is shown, and a mark on its model's
// tab. Over the table the model's extras, each a button that shows it in the panel; a model with a file here or coming
// says which of the extras its starts use are not here, with a button that downloads them (the uncensored copy's,
// Swift's and the GSQ-RCO builds' are the stock model's: they say so). Where the table and the panel cannot sit side by
// side, the panel is over the table, and a file shown is scrolled to. A file here that shares a part with
// another file here (one file under two names, a hard link: two files' second parts that are one n-gram table) says
// so in its panel, with what a delete frees, and the folder's total counts that part once. Under them, what this PC
// has besides, as the host's look found it.
import { el, number } from "../ui/dom.js";
import { page, post, redraw } from "../ui/page.js";
import { busy, coming, fileState, gb, itemOf, jobShare, madeState, making, nameOf } from "./files.js";
import { panel } from "./models-detail.js";
import { picks } from "./models-picks.js";
import { onDrive, sharedLine, sharedOf, tabName } from "./models-shared.js";
import { table } from "./models-table.js";
import { card, checkRows, checkSummary, drawn, isFile } from "./parts.js";

let drawnFor = "", said = "", sure = "";
/** What the person chose on the screen: the model (`fam`, "" until one is chosen: the first with a file here), the file
 *  or extra shown (`sel`), the files left in the table (`only`) and the column it is sorted by. */
const ui = { fam: "", sel: "", only: "all", sort: "", dir: 1 };
const ONLY = [["all", "All"], ["fits", "Fits this PC"], ["here", "On this PC"]];
const again = words => { said = words; drawnFor = ""; redraw.screens(); };
const act = async (route, body) => { const answer = await post(route, body); again(answer.status === 200 ? "" : `${answer.error}.`); };

/** A file's or an extra's state with its buttons, Check and Delete where it is here, a job's error in words, and what it
 *  shares with another file here: the panel's parts that need this screen's own state (`sure`, `said`). */
function partsOf(app, entry, extra) {
    const item = itemOf(app, entry.id), job = item?.job, running = ["waiting", "starting", "loading", "ready", "stopping"].includes(app.phase);
    const busy = job && ["queued", "starting", "downloading", "checking"].includes(job.state);
    const made = app.make?.id === entry.id ? app.make : null, inMake = !!made && making(app);
    const shares = sharedLine(item), kept = sharedOf(item).reduce((n, s) => n + s.size, 0);
    const tools = item?.here && !busy && !inMake && el("span", { class: "file-tools" },
        entry.sums && el("button", { type: "button", class: "btn small quiet", "data-name": "check-" + entry.id, title: "Read each shard and compare its SHA-256 with the catalog's", onclick: () => act("/api/app/verify", { file: entry.id }) }, "Check"),
        el("button", { type: "button", class: "btn small quiet", disabled: running, title: running ? "Stop the engine first" : `Delete the file's shards from this PC${shares ? `: frees ${gb(item.size - kept)}; the part it shares stays for the other file` : ""}`, "data-name": "delete-" + entry.id,
            onclick: () => { if (sure !== entry.id) { sure = entry.id; again(said); return setTimeout(() => { if (sure === entry.id) { sure = ""; again(said); } }, 3000); } sure = ""; act("/api/app/delete", { file: entry.id }); } }, sure === entry.id ? "Delete it?" : "Delete"));
    return { state: entry.made && !busy ? madeState(app, entry, again) : fileState(item, extra ? { ...entry, modes: [] } : entry, again), tools, shares,
        words: job?.state === "error" ? job.error : made?.state === "error" ? made.error : "", bad: job?.state === "error" || made?.state === "error" };
}

/** A model's extras that its starts use and that are not here, while one of its files is here or coming: a line that
 *  says what a start lacks without them, with a button that downloads those not coming already. The uncensored copy's
 *  extras are the stock model's (`uses`): its line names them as that model's, here or not. */
function extrasLine(app, m) {
    const owner = m.uses ? (app.catalog ?? []).find(o => o.id === m.uses) : m;
    const wanted = (owner?.extras ?? []).filter(x => !x.made && x.lack), missing = wanted.filter(x => !itemOf(app, x.id)?.here);
    const mine = m.files.some(f => itemOf(app, f.id)?.here || coming(itemOf(app, f.id)));
    if (!mine && !m.uses) return null;
    const whose = m.uses ? `${owner.name}'s ` : "", list = xs => xs.map(x => x.what.replace(/^the /, "")).join(" and ");
    const named = x => (whose ? `${whose}${x.what.replace(/^the /, "")}` : x.what);
    if (!missing.length) return m.uses ? el("p", { class: "model-extras small muted" }, `Its starts use ${whose}${list(wanted)}: here.`) : null;
    if (!mine) return el("p", { class: "model-extras small muted" }, `Its starts use ${whose}${list(wanted)}, listed under ${owner.name}.`);
    const fetch = missing.filter(x => !coming(itemOf(app, x.id))), size = fetch.reduce((n, x) => n + (itemOf(app, x.id)?.size ?? 0), 0);
    return el("p", { class: "model-extras small notice warm" },
        `Without ${missing.map(x => `${named(x)}, ${x.lack}`).join("; without ")}. `,
        fetch.length ? el("button", { type: "button", class: "btn small", "data-name": `extras-${m.id}`, onclick: async () => { for (const x of fetch) { const answer = await post("/api/app/download", { file: x.id }); if (answer.status !== 200) return again(`${answer.error}.`); } again(""); } },
            `Download ${fetch.length === 1 ? "it" : "them"}, ${gb(size)}`) : el("span", { class: "muted" }, "Coming."));
}

/** A model's extras over its table, each a button that shows it in the panel: whether it is here, what it is, its size
 *  and its state in a word. */
function extras(app, m, shown, show) {
    const word = x => { const item = itemOf(app, x.id); return item?.here && !item.older ? "here" : coming(item) ? "coming" : item?.here ? "an earlier release" : item?.got > 0 ? "paused" : "not here"; };
    return el("div", { class: "parts-strip" }, el("span", { class: "panel-kind" }, "Its extras"), m.extras.map(x => {
        const item = itemOf(app, x.id);
        return el("button", { type: "button", class: "part" + (item?.here ? " here" : ""), "data-file": x.id, "data-name": `part-${x.id}`, "aria-pressed": String(shown === x.id), title: x.about || x.what, onclick: () => show(x.id) },
            el("span", { class: "check-sign " + (item?.here ? "fine" : item?.got ? "some" : "none") }), el("b", {}, x.what), el("span", { class: "num faint" }, gb(item?.size ?? 0)), el("span", { class: item?.here && !item.older ? "fit good" : "muted" }, word(x)));
    }));
}

/** About how long `s` seconds are, in words. */
const about = s => (s < 90 ? "about a minute" : s < 5400 ? `about ${Math.round(s / 60)} min` : `about ${(s / 3600).toFixed(1)} h`);

/** The download under way, whatever model is shown: the file (a button that shows it), what came of it, its speed, the
 *  time left and the folder it comes into, Pause and Cancel, and how many wait after it; a check by its SHA-256 says so,
 *  with Stop. None where no download or check runs. */
function jobLine(app, folder, show) {
    const items = app.models ?? [], live = items.find(busy), queued = items.filter(i => i.job?.state === "queued").length;
    if (!live) return null;
    const job = live.job, came = job.state === "downloading" ? live.got - live.part + job.got : 0, share = jobShare(live);
    const words = job.state === "checking" ? `its SHA-256 checked: ${Math.floor(100 * share)}%`
        : job.state === "downloading" ? [`${gb(came)} of ${gb(live.size)}`, job.rate > 0 && `${number(Math.round(job.rate / 1e6))} MB/s`, job.rate > 0 && `${about((live.size - came) / job.rate)} left`, `into ${folder}`].filter(Boolean).join(" · ")
        : "starting…";
    const button = (label, route, title) => el("button", { type: "button", class: "btn small", "data-name": `job-${label.toLowerCase()}`, title, onclick: () => act(route, { file: live.id }) }, label);
    return el("section", { class: "models-job", "data-name": "models-job", "aria-label": "The download under way" },
        el("div", { class: "models-job-head" }, job.state !== "checking" && el("span", { class: "models-job-sign", "aria-hidden": "true" }, "↓"), el("span", { class: "muted" }, job.state === "checking" ? "Checking" : "Downloading"),
            el("button", { type: "button", class: "link models-job-name", title: `Show ${live.id}`, onclick: () => show(live.id) }, nameOf(app, live.id)),
            el("span", { class: "grow" }), queued > 0 && el("span", { class: "faint small" }, `${queued} more queued`),
            job.state === "checking" ? button("Stop", "/api/app/pause", "Stop the check")
                : [button("Pause", "/api/app/pause", "Keep what came: Resume goes on from there"), button("Cancel", "/api/app/cancel", "Stop the download and delete what came of it")]),
        el("div", { class: "models-job-line" },
            el("div", { class: "job-bar", role: "progressbar", "aria-label": nameOf(app, live.id), "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.floor(100 * share)) }, el("span", { style: `width: ${(100 * share).toFixed(1)}%` })),
            el("span", { class: "small muted" }, words)));
}

export function drawModels(root) {
    const app = page.state.app, s = app.settings, lines = app.checks?.lines ?? [], catalog = app.catalog ?? [];
    const key = [JSON.stringify(app.checks), s.models, JSON.stringify(app.absent), app.phase, JSON.stringify(app.models), JSON.stringify(app.fits), JSON.stringify(app.make), said, sure, JSON.stringify(ui),
        app.make?.state === "making" && Math.floor(Date.now() / 1000)].join("|");
    if (key === drawnFor && root.dataset.screen === "models") return; // drawn already, and the screen is still this one
    [drawnFor, root.dataset.screen] = [key, "models"];
    const rest = lines.filter(l => !isFile(l));
    const folder = app.models?.[0]?.folder?.replace(/[\\/][^\\/]+$/, "") ?? (s.models || "models beside Keyhole");
    const here = (app.models ?? []).filter(i => i.here && catalog.some(m => m.files.some(f => f.id === i.id)));
    const away = (app.absent ?? []).find(a => a.key === "models"); // the settings' folder, on a drive not plugged in: kept, and nothing is written there
    const isHere = e => !!itemOf(app, e.id)?.here, by = app.fits?.byFile ?? {};
    // The model shown: the one chosen, else the first with a file here, else the catalog's first. The file or extra shown:
    // the one chosen where it is this model's, else its first file here, else the fastest for this PC, else its first.
    const m = catalog.find(x => x.id === ui.fam) ?? catalog.find(x => x.files.some(isHere)) ?? catalog[0];
    const entry = m && ([...m.files, ...m.extras].find(e => e.id === ui.sel) ?? m.files.find(isHere) ?? m.files.find(f => f.id === app.fits?.fastest) ?? m.files[0]);
    const extra = !!entry && m.extras.includes(entry);
    const show = id => {
        const of = catalog.find(x => [...x.files, ...x.extras].some(e => e.id === id));
        if (!of) return;
        const file = of.files.find(e => e.id === id);
        if (file && ((ui.only === "fits" && !by[id]?.fits) || (ui.only === "here" && !isHere(file)))) ui.only = "all"; // a file the table had left out
        [ui.fam, ui.sel] = [of.id, id];
        again(said);
        // The panel is beside the table, or over it in a narrow window: where its top is out of view, it is scrolled to;
        // where it is in view, the page stays where it is.
        requestAnimationFrame(() => {
            const p = root.querySelector("[data-panel]"), r = p?.getBoundingClientRect(), view = root.getBoundingClientRect();
            if (r && (r.top < view.top || r.top > view.bottom - 120)) p.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
        });
    };
    const on = { show, sort: k => { [ui.dir, ui.sort] = [ui.sort === k ? -ui.dir : 1, k]; again(said); },
        get: id => { [ui.fam, ui.sel] = [m.id, id]; act("/api/app/download", { file: id }); }, make: id => { [ui.fam, ui.sel] = [m.id, id]; act("/api/app/make", { file: id }); } };
    const left = m ? m.files.filter(e => (ui.only === "fits" ? by[e.id]?.fits : ui.only === "here" ? isHere(e) : true)).length : 0;
    drawn(root,
        // The folder stands on the title's line, beside the button that changes it: the table under all this has the height.
        el("div", { class: "screen-head models-head" }, el("h1", {}, "Models"),
            el("p", { class: "models-folder" }, el("span", {}, "In"), el("code", { class: "path", title: folder }, folder), el("span", {}, `· ${here.length} ${here.length === 1 ? "file" : "files"} here, ${gb(onDrive(here))}`)),
            el("p", { class: "lede" }, "Each file is checked by its SHA-256 when it comes. The Start page lists those on this PC, with their modes."),
            el("div", { class: "actions" }, el("button", { type: "button", class: "btn", "data-name": "pick-models", onclick: async () => {
                const answer = await post("/api/app/pick", { from: s.models || "" });
                if (answer.folder) return act("/api/app/settings", { set: { models: answer.folder } });
                again(answer.status === 200 ? "" : `${answer.error}.`); // a dialog closed without a choice says nothing
            } }, "Change folder…"))),
        away && el("p", { class: "notice warm", "data-name": "models-away", role: "status" }, el("code", { class: "path", title: away.path }, away.path), " is not there: plug in its drive, or choose another folder."),
        said && el("p", { class: "notice bad", role: "alert" }, said),
        jobLine(app, folder, show),
        picks(app, catalog.flatMap(x => x.files), show, catalog.find(x => x.id === "qwen4-35b")?.files ?? []),
        m && el("div", { class: "families", role: "group", "aria-label": "The models" }, catalog.map(x => {
            const mine = x.files.filter(isHere).length, going = [...x.files, ...x.extras].map(e => itemOf(app, e.id)).find(busy);
            return el("button", { type: "button", class: "family", "data-name": `family-${x.id}`, "aria-pressed": String(x === m), title: `${x.name}: ${x.files.length} files${mine ? `, ${mine} on this PC` : ""}`,
                onclick: () => { [ui.fam, ui.sel] = [x.id, ""]; again(said); } },
                el("span", {}, tabName(catalog, x)), el("span", { class: "count" }, String(x.files.length)), mine > 0 && el("i", { class: "check-sign fine", "aria-hidden": "true" }),
                going && el("span", { class: "family-job", title: `${nameOf(app, going.id)}: ${going.job.state === "checking" ? "being checked" : "downloading"}` }, `${going.job.state === "checking" ? "" : "↓ "}${Math.floor(100 * jobShare(going))}%`));
        })),
        m && el("section", { class: "model", "aria-label": m.name },
            el("p", { class: "model-about" }, m.about),
            m.extras.length > 0 && extras(app, m, entry.id, show),
            extrasLine(app, m),
            el("div", { class: "files-bar" }, ONLY.map(([name, words]) => el("button", { type: "button", class: "only", "data-name": `only-${name}`, "aria-pressed": String(ui.only === name), onclick: () => { ui.only = name; again(said); } }, words)),
                el("span", { class: "files-count" }, left === m.files.length ? `${left} ${left === 1 ? "file" : "files"}` : `${left} of ${m.files.length} files`)),
            el("div", { class: "files-split" }, table(app, m, { ...ui, sel: entry.id }, on), panel(app, m, entry, extra, partsOf(app, entry, extra)))),
        card("This PC", null, checkSummary(app), rest.length > 0 && checkRows(rest)));
}
