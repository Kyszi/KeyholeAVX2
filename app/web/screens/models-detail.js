// The Models screen's panel: the file or the extra shown, whole. Its name and tags; its state with everything that can
// be done to it (screens/files.js: Download, Pause, Resume, Cancel, Make, and Check and Delete where it is here); for a
// file, where its experts are on this PC (VRAM at a load, the RAM a start locks, what the drive is read for); its
// facts (its size, what a download would fetch, its distance, its packing, its words, where it comes from); and what
// an extra gives, how a file made on this PC is made, and what a file here shares with another.
import { el, number } from "../ui/dom.js";
import { gb, itemOf, tagsOf } from "./files.js";
import { bar, distance, linkedOf, packing, partName, toFetch } from "./models-shared.js";

/** Where a file's experts are on this PC, by app/fit.mjs's reckoning. */
function fitBlock(entry, f) {
    if (!f || f.fits == null) return null;
    const experts = entry.fit?.experts ?? 0, drive = f.fits ? 0 : f.drive, how = f.seen != null ? "at this PC's last start of this file" : "at a load, reckoned for this PC";
    const line = (what, says) => el("span", { class: "line" }, el("span", {}, what), el("span", { class: "num" }, says));
    return el("div", { class: "panel-fit" },
        el("b", { class: f.fits ? "fit good" : "fit warm" }, f.fits ? "Fits this PC: no token reads the drive" : f.more > 0 ? `Needs ${f.more} GB more RAM to load` : `Uses ${f.ram} GB of RAM and reads ${drive} GB from the drive`),
        f.loaded != null && experts > 0 && [line("Experts in VRAM", `${number(f.loaded)} of ${number(experts)}`), bar("bar-of", [f.loaded / experts, "in-vram"]),
            el("span", { class: "note" }, f.lacks != null && experts - f.lacks < f.loaded ? `${how}; ${number(experts - f.lacks)} once a context of ${number(f.full ?? f.context)} is full` : `${how}, and with the context full`)],
        line("RAM locked for experts", `${f.ram} of ${f.room} GB`), bar("bar-of", [f.ram / Math.max(f.room, f.ram), "in-ram"]),
        drive > 0 && line("Drive", `${drive} GB, read as picked`));
}

/** `m`: the model. `entry`: its file or extra, from the catalog. `parts`: what models.js makes with its own state:
 *  `state` (the file's state and its buttons), `tools` (Check and Delete), `words` (a job's error) and `bad`, `shares`
 *  (what it shares with another file here). */
export function panel(app, m, entry, extra, parts) {
    const item = itemOf(app, entry.id), d = extra ? null : distance(entry), linked = linkedOf(item);
    const fact = (what, ...says) => [el("dt", {}, what), el("dd", {}, says)];
    const fetch = !item?.here && !entry.made && (linked.length
        ? `${gb(toFetch(item))}: its ${linked.map(s => partName(s.k)).join(" and ")} ${linked.length === 1 ? "is" : "are"} ${[...new Set(linked.map(s => s.link))].join(" and ")}'s, already here`
        : gb(item?.size ?? 0));
    const more = (extra && entry.about) || (entry.made && !item?.here && entry.how) || parts.shares;
    return el("aside", { class: "file-panel", "data-panel": entry.id, "aria-label": `${extra ? entry.what : entry.id}: its state and what can be done` },
        el("div", { class: "file-panel-head" }, el("span", { class: "panel-kind" }, extra ? `${m.name}, a part of it` : m.name), el("h2", {}, extra ? entry.what : entry.id),
            !extra && el("div", { class: "panel-tags" }, tagsOf(app.fits, entry.id), entry.made && el("span", { class: "tag made-here" }, "made on this PC"))),
        el("div", { class: "panel-do" }, parts.state, parts.tools),
        parts.words && el("p", { class: "file-said small " + (parts.bad ? "bad-words" : "muted") }, parts.words),
        !extra && fitBlock(entry, app.fits?.byFile?.[entry.id]),
        el("dl", { class: "panel-facts" },
            fact("Size on disk", el("span", { class: "num" }, gb(item?.size ?? 0))),
            fetch && fact("To download", fetch),
            !extra && (d && !d.own ? fact("From BF16", `KLD ${d.is.toFixed(4)}, its publisher's own (llama.cpp, WikiText-2)`)
                : fact("From the 8-bit file", !d ? "not measured" : d.is === 0 ? "it is the 8-bit file" : `KL ${d.is.toFixed(4)} on a code reply`)),
            !extra && entry.quant && fact("Packing", el("span", { class: "file-quant" }, packing(entry.quant))),
            !extra && entry.modes?.length > 0 && fact(entry.modes.length === 1 ? "Start word" : "Start words", el("span", { class: "num" }, entry.modes.map(mode => mode.word).join(", "))),
            (entry.made || entry.repo) && fact("From", el("span", { class: "num" }, entry.made ? "this PC" : entry.repo))),
        more && el("div", { class: "file-more small" }, extra && entry.about && el("p", { class: "muted" }, entry.about), entry.made && !item?.here && entry.how && el("p", {}, entry.how),
            parts.shares && el("p", { class: "muted file-shared" }, parts.shares)));
}
