// The Models screen: the folder the model files are in, and each model's files as a table by their published names (a
// file's packing, its size, whether it fits this PC, and what can be done to it: a line a file where the card is wide,
// the packing and the fit on a second line where it is not), its extras
// under them with what each gives, and what can be done to one (screens/files.js): download it (one at a time, the
// others queued), pause, resume or cancel, check it by its SHA-256, delete it; a file made on this PC from another,
// Make. A model with a file here or coming says which of the extras its starts use are not here, with a button that
// downloads them (the uncensored copy's and Swift's are the stock model's: they say so). A file here that shares a part
// with another file here (one file under two names, a hard link: two files' second parts that are one n-gram table) says
// so under its row, with what a delete frees, and the folder's total counts that part once. Under them, what this PC has
// besides, as the host's look found it.
import { el } from "../ui/dom.js";
import { page, post, redraw } from "../ui/page.js";
import { coming, fileState, fitMark, gb, itemOf, madeState, making, tagsOf } from "./files.js";
import { card, checkRows, checkSummary, drawn, head, isFile } from "./parts.js";

let drawnFor = "", said = "", sure = "";
const again = words => { said = words; drawnFor = ""; redraw.screens(); };
/** A packing in words ("experts Q5_K and Q6_K, the rest Q8_0"), its formats' names set apart as code. */
const packing = words => String(words ?? "").split(/(IQ[0-9]_[A-Z]+|Q[0-9]_[0-9A-Z_]*[0-9A-Z]|BF16|F16)/).map((part, i) => (i % 2 ? el("code", {}, part) : part));
/** The table's columns, named once over a model's files. */
const columns = () => el("li", { class: "file-cols", "aria-hidden": "true" }, el("span", { class: "col-what" }, "File"), el("span", { class: "col-quant" }, "Packing"),
    el("span", { class: "col-size" }, "Size"), el("span", { class: "col-fit" }, "This PC"));
const act = async (route, body) => { const answer = await post(route, body); again(answer.status === 200 ? "" : `${answer.error}.`); };
/** A shard by its place in its file: "first part", "second part". */
const partName = k => `${["first", "second", "third", "fourth"][k] ?? `${k + 1}th`} part`;
/** Names in a sentence: "A", "A and B", "A, B and 2 more". */
const names = ids => (ids.length <= 2 ? ids.join(" and ") : `${ids.slice(0, 2).join(", ")} and ${ids.length - 2} more`);
/** A file's shards here that are one file with other files' shards here (download.mjs, `with`), each with its place. */
const sharedOf = item => (item?.here ? (item.shards ?? []).map((s, k) => ({ ...s, k })).filter(s => s.here && s.with?.length) : []);
/** What a file here shares with other files here, in a sentence, and what a delete of it frees; "" where it shares nothing. */
function sharedLine(item) {
    const shared = sharedOf(item);
    if (!shared.length) return "";
    const which = shared.map(s => partName(s.k)).join(" and "), held = shared.reduce((n, s) => n + s.size, 0);
    const others = [...new Set(shared.flatMap(s => s.with))];
    return `Its ${which} (${gb(held)}) ${shared.length === 1 ? "is" : "are"} shared with ${names(others)}: Delete frees ${gb(item.size - held)}, and ${others.length === 1 ? "that file keeps" : "those files keep"} ${shared.length === 1 ? "it" : "them"}.`;
}
/** The bytes the files here take on the drive: a part shared by several of them counted once. */
const onDrive = here => {
    const ids = new Set(here.map(i => i.id));
    return here.reduce((n, i) => n + i.shards.reduce((m, s) => m + (s.here ? s.size / (1 + (s.with ?? []).filter(id => ids.has(id)).length) : 0), 0), 0);
};

/** A file's or an extra's row: whether it is here, what it is, its packing, its size, its state and what can be done. */
function row(app, entry, extra) {
    const item = itemOf(app, entry.id), job = item?.job, running = ["waiting", "starting", "loading", "ready", "stopping"].includes(app.phase);
    const busy = job && ["queued", "starting", "downloading", "checking"].includes(job.state);
    const made = app.make?.id === entry.id ? app.make : null, inMake = !!made && making(app);
    const shares = sharedLine(item), kept = sharedOf(item).reduce((n, s) => n + s.size, 0);
    const tools = item?.here && !busy && !inMake && [
        entry.sums && el("button", { type: "button", class: "btn small quiet", title: "Read each shard and compare its SHA-256 with the catalog's", onclick: () => act("/api/app/verify", { file: entry.id }) }, "Check"),
        el("button", { type: "button", class: "btn small quiet", disabled: running, title: running ? "Stop the engine first" : `Delete the file's shards from this PC${shares ? `: frees ${gb(item.size - kept)}; the part it shares stays for the other file` : ""}`, "data-name": "delete-" + entry.id,
            onclick: () => { if (sure !== entry.id) { sure = entry.id; again(said); return setTimeout(() => { if (sure === entry.id) { sure = ""; again(said); } }, 3000); } sure = ""; act("/api/app/delete", { file: entry.id }); } }, sure === entry.id ? "Delete it?" : "Delete")];
    const words = job?.state === "error" ? job.error : made?.state === "error" ? made.error : "";
    const bad = job?.state === "error" || made?.state === "error";
    // What an extra gives, how a file made on this PC is made while it is not here, and what a file here shares.
    const more = (extra && entry.about) || (entry.made && !item?.here && entry.how) || shares
        ? el("div", { class: "file-more small" }, extra && entry.about && el("p", { class: "muted" }, entry.about), entry.made && !item?.here && entry.how && el("p", {}, entry.how),
            shares && el("p", { class: "muted file-shared" }, shares)) : null;
    return el("li", { class: "file" + (item?.here ? " here" : "") + (entry.checking ? " checking" : ""), "data-file": entry.id },
        el("span", { class: "check-sign " + (item?.here ? "fine" : item?.got ? "some" : "none"), title: item?.here ? "on this PC" : item?.got ? "partly downloaded" : "not on this PC" }),
        el("span", { class: "file-what" }, el("b", {}, extra ? entry.what : entry.id)),
        !extra && el("span", { class: "file-quant", title: entry.quant }, tagsOf(app.fits, entry.id), packing(entry.quant)),
        el("span", { class: "file-size num" }, gb(item?.size ?? 0)),
        !extra && el("span", { class: "file-fit" }, fitMark(app.fits?.byFile?.[entry.id])),
        el("span", { class: "file-do" }, item?.here && !item.older && !busy ? null : entry.made && !busy ? madeState(app, entry, again) : fileState(item, extra ? { ...entry, modes: [] } : entry, again), tools),
        more,
        words && el("span", { class: "file-said small " + (bad ? "bad-words" : "muted") }, words));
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
    if (!missing.length) return m.uses ? el("p", { class: "model-extras small muted" }, `Its starts use ${whose}${list(wanted)}, above: here.`) : null;
    if (!mine) return el("p", { class: "model-extras small muted" }, `Its starts use ${whose}${list(wanted)}, above.`);
    const fetch = missing.filter(x => !coming(itemOf(app, x.id))), size = fetch.reduce((n, x) => n + (itemOf(app, x.id)?.size ?? 0), 0);
    return el("p", { class: "model-extras small notice warm" },
        `Without ${missing.map(x => `${named(x)}, ${x.lack}`).join("; without ")}. `,
        fetch.length ? el("button", { type: "button", class: "btn small", "data-name": `extras-${m.id}`, onclick: async () => { for (const x of fetch) { const answer = await post("/api/app/download", { file: x.id }); if (answer.status !== 200) return again(`${answer.error}.`); } again(""); } },
            `Download ${fetch.length === 1 ? "it" : "them"}, ${gb(size)}`) : el("span", { class: "muted" }, "Coming."));
}

export function drawModels(root) {
    const app = page.state.app, s = app.settings, lines = app.checks?.lines ?? [];
    const key = [JSON.stringify(app.checks), s.models, JSON.stringify(app.absent), app.phase, JSON.stringify(app.models), JSON.stringify(app.fits), JSON.stringify(app.make), said, sure,
        app.make?.state === "making" && Math.floor(Date.now() / 1000)].join("|");
    if (key === drawnFor && root.dataset.screen === "models") return; // drawn already, and the screen is still this one
    [drawnFor, root.dataset.screen] = [key, "models"];
    const rest = lines.filter(l => !isFile(l));
    const folder = app.models?.[0]?.folder?.replace(/[\\/][^\\/]+$/, "") ?? (s.models || "models beside Keyhole");
    const here = (app.models ?? []).filter(i => i.here && (app.catalog ?? []).some(m => m.files.some(f => f.id === i.id)));
    const away = (app.absent ?? []).find(a => a.key === "models"); // the settings' folder, on a drive not plugged in: kept, and nothing is written there
    drawn(root,
        head("Models", "The model files the engine reads: each checked by its SHA-256 when it comes, from its repository at the revision Keyhole was built with. The Start page lists those on this PC, with their modes.",
            el("button", { type: "button", class: "btn", "data-name": "pick-models", onclick: async () => {
                const answer = await post("/api/app/pick", { from: s.models || "" });
                if (answer.folder) return act("/api/app/settings", { set: { models: answer.folder } });
                again(answer.status === 200 ? "" : `${answer.error}.`); // a dialog closed without a choice says nothing
            } }, "Change folder…")),
        el("p", { class: "models-folder" }, el("span", {}, "In"), el("code", { class: "path", title: folder }, folder), el("span", {}, `· ${here.length} ${here.length === 1 ? "file" : "files"} here, ${gb(onDrive(here))}`)),
        away && el("p", { class: "notice warm", "data-name": "models-away", role: "status" }, el("code", { class: "path", title: away.path }, away.path), " is not there: plug in its drive, or choose another folder."),
        said && el("p", { class: "notice bad", role: "alert" }, said),
        (app.catalog ?? []).map(m => el("section", { class: "card model", "aria-label": m.name },
            el("div", { class: "card-head" }, el("h2", {}, m.name), el("span", { class: "card-note" }, `${m.files.length} ${m.files.length === 1 ? "file" : "files"}`)),
            el("p", { class: "model-about" }, m.about),
            extrasLine(app, m),
            el("ul", { class: "files" }, columns(), m.files.map(f => row(app, f, false)), m.extras.map(x => row(app, x, true))))),
        card("This PC", null, checkSummary(app), rest.length > 0 && checkRows(rest)));
}
