// A model file's state and marks, as the Models screen lists them and the Start page shows the chosen one: its state on
// this PC (there, a download to make, a download coming or queued, paused, failed, one to make here, being made, being
// checked) with what can be done (Download; Pause and Cancel; Resume or Retry, and Cancel; Make, and Stop), whether it
// fits this PC, and whether it is the fastest or the nearest the 8-bit file of those that fit (app/fit.mjs).
import { el, number } from "../ui/dom.js";
import { post } from "../ui/page.js";

export const gb = n => (n < 1e8 ? `${Math.round(n / 1e6)} MB` : `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)} GB`);
const act = async (route, body, again) => { const answer = await post(route, body); again(answer.status === 200 ? "" : `${answer.error}.`); };
/** The page's view of a catalog item's file (app/models/download.mjs, `view`), by its id. */
export const itemOf = (app, id) => (app.models ?? []).find(i => i.id === id);
/** Whether an item's download is under way or waits its turn. */
export { busy, jobShare } from "../figures.js";
export const coming = item => ["queued", "starting", "downloading"].includes(item?.job?.state) || (item?.job?.state === "checking" && !item.here);

/** A file's state and its buttons. A download shows its progress, Pause (what came is kept) and Cancel (what came is
 *  deleted); a queued one, its place, Pause (it leaves the queue) and Cancel; a paused or failed one, how much came,
 *  Resume or Retry, and Cancel. A check of a file that is here shows its progress and Stop. A file made on this PC
 *  shows its make (`madeState`). */
export function fileState(item, file, again) {
    const job = item?.job, whole = !!item?.here && !item.older; // an earlier release here comes again, as a file not here
    const button = (words, route, title) => el("button", { type: "button", class: "btn small", title, "data-name": `${words.toLowerCase()}-${file.id}`, onclick: () => act(route, { file: file.id }, again) }, words);
    const cancel = () => button("Cancel", "/api/app/cancel", "Stop the download and delete what came of it");
    if (file.checking) return el("span", { class: "file-state faint" }, "being checked");
    if (job?.state === "queued") {
        return el("span", { class: "file-state" }, el("span", { class: "small muted", title: "One file downloads at a time; the others wait in the order asked" }, job.place > 1 ? `queued, ${job.place - 1} before it` : "queued, next"),
            button("Pause", "/api/app/pause", "Take it out of the queue: what came of it is kept"), cancel());
    }
    if (job && ["starting", "downloading", "checking"].includes(job.state)) {
        const words = job.state === "checking" ? `checking: ${Math.round((100 * job.got) / Math.max(job.of, 1))}%` : job.state === "downloading" ? `${gb(item.got - item.part + job.got)} of ${gb(item.size)}${job.rate ? `, ${number(job.rate / 1e6)} MB/s` : ""}` : "starting…";
        return el("span", { class: "file-state" }, el("span", { class: "num small" }, words),
            whole ? button("Stop", "/api/app/pause", "Stop the check") : [button("Pause", "/api/app/pause", "Keep what came: Resume goes on from there"), cancel()]);
    }
    if (whole) return el("span", { class: "file-state" }, el("i", { class: "check-sign fine", "aria-hidden": "true" }), "on this PC");
    if (job?.state === "error") return el("span", { class: "file-state" }, el("span", { class: "bad-words small", title: job.error }, "failed"),
        button("Retry", "/api/app/download", "Download it again, from where it stopped"), item.got > 0 && cancel());
    if (item?.got > 0) return el("span", { class: "file-state" }, el("span", { class: "small muted" }, `paused at ${gb(item.got)} of ${gb(item.size)}`),
        button("Resume", "/api/app/download", "Go on from where it stopped"), cancel());
    if (item?.here && item.older) return el("span", { class: "file-state" }, el("span", { class: "small", title: file.news || "" }, "an earlier release"),
        button("Update", "/api/app/download", `${file.news || "A newer release is out"}. Download it over this one, checked by its SHA-256`));
    // A part whose bytes another file has here is linked to it, not downloaded (app/models/download.mjs): the title says so.
    const linked = (item?.shards ?? []).filter(s => s.link), parts = linked.map(s => `${["first", "second", "third"][item.shards.indexOf(s)] ?? "a"} part`).join(" and ");
    const tail = linked.length ? `; its ${parts} ${linked.length === 1 ? "is" : "are"} ${[...new Set(linked.map(s => s.link))].join(" and ")}'s, already here, and linked to it: ${gb(item.size - linked.reduce((n, s) => n + s.size, 0))} to download` : "";
    return el("span", { class: "file-state" }, button("Download", "/api/app/download", `Download ${file.id} from its repository, checked by its SHA-256${tail}`));
}

/** A catalog item's name as the screens say it: an extra by what it is, a file by its published name. */
export const nameOf = (app, id) => (app.catalog ?? []).flatMap(m => m.extras).find(x => x.id === id)?.what ?? id;
const UNDER_WAY = ["waiting", "making", "checking"];
/** Whether a file is being made now (app/models/make.mjs). */
export const making = app => UNDER_WAY.includes(app.make?.state);

/** A file made on this PC (app/models/make.mjs): being made (waiting for the rig, the engine's tensors as it writes
 *  them, then the check of its SHA-256), with Stop; one made from an earlier release of its source, with Make again once
 *  the source here is the newer release; else Make, where its source is here and the engine is stopped, or what it needs
 *  first. */
export function madeState(app, file, again) {
    const job = app.make?.id === file.id ? app.make : null, item = itemOf(app, file.id), source = itemOf(app, file.from);
    if (item?.here && !item.older) return el("span", { class: "file-state" }, el("i", { class: "check-sign fine", "aria-hidden": "true" }), "on this PC");
    if (job && UNDER_WAY.includes(job.state)) {
        const words = job.state === "waiting" ? "waiting for the rig" : job.state === "checking" ? `checking: ${Math.round((100 * job.got) / Math.max(job.of, 1))}%`
            : job.of ? `making: ${job.got} of ${job.of} tensors` : "making…";
        return el("span", { class: "file-state" }, el("span", { class: "num small" }, words),
            el("button", { type: "button", class: "btn small", "data-name": `stop-make-${file.id}`, title: "Stop the make: nothing of it is kept", onclick: () => act("/api/app/make-stop", {}, again) }, "Stop"));
    }
    const running = ["waiting", "starting", "loading", "ready", "stopping"].includes(app.phase), busy = making(app);
    if (item?.here) {
        if (!source?.here || source.older) return el("span", { class: "file-state" }, el("span", { class: "small" }, "an earlier release"), el("span", { class: "small faint" }, `update ${nameOf(app, file.from)} first`));
        return el("span", { class: "file-state" }, el("span", { class: "small" }, "an earlier release"), el("button", { type: "button", class: "btn small", "data-name": `make-${file.id}`, disabled: running || busy,
            title: running ? "Stop the engine first: making a file keeps every CPU thread busy" : busy ? "Another file is being made: one at a time" : `Make it again from ${nameOf(app, file.from)}'s newer release`,
            onclick: () => act("/api/app/make", { file: file.id, again: true }, again) }, "Make again"));
    }
    if (!source?.here) return el("span", { class: "file-state faint" }, `needs ${nameOf(app, file.from)} first`);
    if (source.older) return el("span", { class: "file-state faint" }, `update ${nameOf(app, file.from)} first`);
    return el("span", { class: "file-state" }, el("button", { type: "button", class: "btn small", "data-name": `make-${file.id}`, disabled: running || busy,
        title: running ? "Stop the engine first: making a file keeps every CPU thread busy" : busy ? "Another file is being made: one at a time" : `Make it from ${nameOf(app, file.from)}, with the engine`,
        onclick: () => act("/api/app/make", { file: file.id }, again) }, "Make"));
}

/** Whether the file fits this PC at its full speed, by app/fit.mjs's reckoning. */
export function fitMark(f) {
    if (!f || f.fits == null) return null;
    if (f.fits) return el("span", { class: "fit good" }, "fits this PC");
    if (f.more > 0) return el("span", { class: "fit warm", title: "This PC leaves the engine less RAM than the 8 GB it locks at least: it cannot load." }, `needs ${f.more} GB more RAM`);
    if (f.drive > 0) return el("span", { class: "fit", title: `Not every expert fits VRAM and RAM here (RAM would need ${f.need} GB; this PC leaves the engine ${f.room}): those held nowhere are read from the drive when a token picks them. Exact mode waits for them; never waiting stands in for them.` }, `reads ${f.drive} GB from the drive`);
    return null;
}

/** The records' tags of a file among those that fit this PC: the fastest, and the nearest the 8-bit file's output. */
export const tagsOf = (fits, id) => [
    fits?.fastest === id && el("span", { class: "tag good", title: "Of the files that fit this PC, the one that wrote the same reply fastest (results/quants.md, like for like)" }, "fastest"),
    fits?.nearest === id && el("span", { class: "tag good", title: "Of the files that fit this PC, the one whose output is nearest the 8-bit file's (results/quants.md, the KL on a code reply)" }, "nearest the 8-bit file")];
