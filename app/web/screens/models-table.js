// The Models screen's table of one model's files, a row a file: whether it is here, its name within the model and its
// tag, its size, its distance from the model's reference, the RAM it takes on this PC (and what of it would come from
// the drive), and its state in a word with the one thing most often done to it (Download, Make). A row's name is a
// button that shows the file in the panel beside the table, where everything else about it is (models-detail.js). The
// columns with numbers sort; the files can be narrowed to those that fit this PC or are on it.
import { el } from "../ui/dom.js";
import { gb, itemOf, making, nameOf } from "./files.js";
import { bar, distance, distanceWords, nearness, short } from "./models-shared.js";

const OWN = "The KL of the file's output from the 8-bit file's, on a code reply (results/quants.md): less is nearer";
const THEIRS = "The mean KL from the model's BF16 parent, as its publisher's card gives it (llama.cpp, WikiText-2): another yardstick than the distance from an 8-bit file";
const RAM = "The RAM a start locks for the experts that VRAM does not hold once the context is full, and what of them would be read from the drive";

/** A file's state in a word or two, for its row, with Download or Make where that is what it waits for. */
function brief(app, m, entry, item, on) {
    const job = item?.job, made = app.make?.id === entry.id && making(app) ? app.make : null;
    const words = (text, cls = "") => el("span", { class: `file-brief ${cls}`.trim() }, text);
    const percent = (got, of) => `${Math.round((100 * got) / Math.max(of, 1))}%`;
    if (entry.checking) return words("being checked", "faint");
    if (made) return words(made.state === "waiting" ? "waiting for the rig" : made.state === "checking" ? `checking ${percent(made.got, made.of)}` : "making…");
    if (job?.state === "checking") return words(`checking ${percent(job.got, job.of)}`);
    if (item?.here && !item.older) return el("span", { class: "file-brief here" }, el("i", { class: "check-sign fine", "aria-hidden": "true" }), "here");
    if (job?.state === "queued") return words(job.place > 1 ? `queued, ${job.place - 1} before it` : "queued, next");
    if (job && ["starting", "downloading"].includes(job.state)) {
        const came = item.got - item.part + (job.got ?? 0);
        return el("span", { class: "file-brief" }, bar("mini-bar", [came / Math.max(item.size, 1), "came"]), el("span", { class: "num" }, percent(came, item.size)));
    }
    if (job?.state === "error") return words("failed", "bad-words");
    if (item?.got > 0) return words("paused");
    if (item?.here && item.older) return words("an earlier release");
    if (entry.made) {
        const source = itemOf(app, entry.from), running = ["waiting", "starting", "loading", "ready", "stopping"].includes(app.phase);
        if (!source?.here || source.older) return words(`needs ${short(m, nameOf(app, entry.from))}`, "faint");
        return el("button", { type: "button", class: "btn small", "data-name": `make-row-${entry.id}`, disabled: running || making(app),
            title: running ? "Stop the engine first: making a file keeps every CPU thread busy" : making(app) ? "Another file is being made: one at a time" : `Make it from ${nameOf(app, entry.from)}, with the engine`,
            onclick: () => on.make(entry.id) }, "Make");
    }
    return el("button", { type: "button", class: "btn small", "data-name": `get-${entry.id}`, title: `Download ${entry.id} from its repository, checked by its SHA-256`, onclick: () => on.get(entry.id) }, "Download");
}

/** The RAM a file takes on this PC, as a bar on the table's one scale (`whole`, GB) and in words: "14 GB RAM", or
 *  "21 GB RAM + 10 GB drive". */
function ramCell(f, whole) {
    if (!f || f.fits == null) return el("span", { class: "faint" }, "–");
    if (f.more > 0) return el("span", { class: "fit warm", title: "This PC leaves the engine less RAM than the 8 GB it locks at least: it cannot load." }, `needs ${f.more} GB more RAM`);
    const drive = f.fits ? 0 : f.drive;
    return el("span", { class: "ram-fit", title: f.fits ? `Fits: ${f.ram} GB of the ${f.room} GB this PC leaves the engine` : `RAM would need ${f.need} GB and this PC leaves the engine ${f.room}: ${drive} GB of experts are read from the drive when a token picks them` },
        bar("ram-bar", [f.ram / whole, "in-ram"], [drive / whole, "on-drive"]),
        el("span", { class: "ram-words" }, el("span", { class: "in-ram" }, `${f.ram} GB RAM`), drive > 0 && el("span", { class: "on-drive" }, `+ ${drive} GB drive`)));
}

/** A file's distance as a bar and its number. */
function nearCell(entry) {
    const d = distance(entry);
    if (!d || (d.own && d.is === 0)) return el("span", { class: d ? "near-words" : "near-words faint" }, distanceWords(d));
    return el("span", { class: "near" }, bar("near-bar", [nearness(d), "is"]), el("span", { class: "num" }, distanceWords(d)));
}

/** `ui`: the file shown (`sel`), the files left in (`only`: all, fits, here) and the column sorted by (`sort`, `dir`).
 *  `on`: `show(id)`, `sort(key)`, `get(id)` (a download), `make(id)`. */
export function table(app, m, ui, on) {
    const by = app.fits?.byFile ?? {}, theirs = !m.files.some(e => e.fit?.kl != null) && m.files.some(e => e.fit?.kld != null);
    const value = { size: e => itemOf(app, e.id)?.size ?? 0, near: e => distance(e)?.is ?? Infinity, ram: e => by[e.id]?.need ?? Infinity };
    // One scale for every row's bar, so that the bars compare: the most a file of this model takes here of RAM and the
    // drive, or the RAM this PC leaves the engine, whichever is more.
    const whole = Math.max(1, ...m.files.map(e => by[e.id]).filter(f => f?.fits != null && !(f.more > 0)).map(f => (f.fits ? Math.max(f.room, f.ram) : f.ram + f.drive)));
    let rows = m.files.filter(e => (ui.only === "fits" ? by[e.id]?.fits : ui.only === "here" ? itemOf(app, e.id)?.here : true));
    if (value[ui.sort]) rows = [...rows].sort((a, b) => (value[ui.sort](a) - value[ui.sort](b) || 0) * ui.dir);
    const sorted = (key, label, title, cls = "") => el("th", { scope: "col", class: cls, "aria-sort": ui.sort === key ? (ui.dir > 0 ? "ascending" : "descending") : null },
        el("button", { type: "button", class: "col-sort", "data-name": `sort-${key}`, title, onclick: () => on.sort(key) }, label, ui.sort === key ? (ui.dir > 0 ? " ↑" : " ↓") : ""));
    const row = entry => {
        const item = itemOf(app, entry.id), chosen = ui.sel === entry.id;
        return el("tr", { class: "file" + (item?.here ? " here" : "") + (entry.checking ? " checking" : "") + (chosen ? " chosen" : ""), "data-file": entry.id },
            el("th", { scope: "row", class: "file-what" }, el("button", { type: "button", class: "file-pick", "data-name": `file-${entry.id}`, title: entry.id, "aria-pressed": String(chosen), onclick: () => on.show(entry.id) },
                el("span", { class: "check-sign " + (item?.here ? "fine" : item?.got ? "some" : "none"), title: item?.here ? "on this PC" : item?.got ? "partly downloaded" : "not on this PC" }),
                el("b", {}, short(m, entry.id)),
                app.fits?.fastest === entry.id && el("span", { class: "tag good" }, "fastest"), app.fits?.nearest === entry.id && el("span", { class: "tag good" }, "nearest 8-bit"))),
            el("td", { class: "file-size num" }, gb(item?.size ?? 0)),
            el("td", { class: "file-near" }, nearCell(entry)),
            el("td", { class: "file-fit" }, ramCell(by[entry.id], whole)),
            el("td", { class: "file-do" }, brief(app, m, entry, item, on)));
    };
    return el("div", { class: "files-wrap" },
        el("table", { class: "mfiles" },
            el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "File"), sorted("size", "Size", "Sort by the size on the drive", "to-right"),
                sorted("near", theirs ? "From BF16" : "From 8-bit", theirs ? THEIRS : OWN), sorted("ram", "RAM on this PC", RAM), el("th", { scope: "col", class: "to-right" }, "State"))),
            el("tbody", {}, rows.map(row))),
        !rows.length && el("p", { class: "mfiles-none" }, `No file of this model ${ui.only === "here" ? "is on this PC" : "fits this PC whole"}. All shows every file.`));
}
