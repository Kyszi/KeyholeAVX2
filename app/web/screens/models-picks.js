// The Models screen's first band: a line on this PC as the fit is reckoned for it, and three files picked for it of
// those that fit (app/fit.mjs): the fastest, the nearest the 8-bit file, and the smallest. A pick is a button that
// shows its file in the table and the panel.
import { el, number } from "../ui/dom.js";
import { gb, itemOf } from "./files.js";

const GIB = 1024 ** 3;
/** A file's fit on this PC in a few words. */
export const fitWords = f => (!f || f.fits == null ? "" : f.fits ? `fits, ${f.ram} GB of RAM` : f.more > 0 ? `needs ${f.more} GB more RAM` : `${f.ram} GB of RAM and ${f.drive} GB from the drive`);

/** This PC in a line: its card and RAM, what of the RAM the experts may take, and the context the fit is reckoned at. */
function thisPc(app) {
    const pc = app.pc, f = Object.values(app.fits?.byFile ?? {}).find(x => x?.room != null);
    if (!pc?.ram) return el("p", { class: "models-pc" }, el("b", {}, "This PC: "), "not read yet. The fit of each file shows once it is.");
    const card = pc.gpu ? `${pc.gpu.name}, ${pc.gpu.integrated ? "integrated" : `${Math.round(pc.gpu.bytes / GIB)} GB`}` : "no GPU found";
    return el("p", { class: "models-pc" }, el("b", {}, "This PC: "), `${card}; ${Math.round(pc.ram / GIB)} GB of RAM${f ? `, ${f.room} GB of it for experts. Fit is reckoned at a context of ${number(f.full ?? f.context)}.` : "."}`);
}

/** `files`: the catalog's files (not its extras), in its order. `pick(id)` shows a file. */
export function picks(app, files, pick) {
    const by = app.fits?.byFile ?? {}, size = e => itemOf(app, e.id)?.size ?? 0;
    const find = id => files.find(e => e.id === id), fastest = find(app.fits?.fastest), nearest = find(app.fits?.nearest);
    const smallest = files.filter(e => by[e.id]?.fits && !e.checking && !e.made).sort((a, b) => size(a) - size(b))[0];
    const tile = (kind, name, entry, good) => entry && el("button", { type: "button", class: "model-pick", "data-name": `pick-${name}`, title: `Show ${entry.id}`, onclick: () => pick(entry.id) },
        el("span", { class: "pick-kind" + (good ? " good" : "") }, kind), el("span", { class: "pick-name num" }, entry.id),
        el("span", { class: "pick-says" }, [gb(size(entry)), fitWords(by[entry.id]), itemOf(app, entry.id)?.here ? "on this PC" : ""].filter(Boolean).join(" · ")));
    return [thisPc(app), el("div", { class: "model-picks" }, tile("Fastest here", "fastest", fastest, true), tile("Nearest the 8-bit file", "nearest", nearest, true),
        smallest && smallest !== fastest && smallest !== nearest && tile("Smallest that fits", "smallest", smallest, false))];
}
