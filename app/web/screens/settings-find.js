// The Settings screen's filter: the settings it finds, and only them, their words marked; the groups and the folds with
// none hidden, and a fold that holds one opened. Done on the rows in place, so that the filter's field keeps its caret
// while it is typed in.
import { el } from "../ui/dom.js";

/** A text with the filter's words marked. */
function marked(text, find) {
    const low = text.toLowerCase(), hits = [];
    for (const w of find) for (let i = low.indexOf(w); i >= 0; i = low.indexOf(w, i + w.length)) hits.push([i, i + w.length]);
    hits.sort((a, b) => a[0] - b[0]);
    const out = [];
    let at = 0;
    for (const [from, to] of hits) {
        if (to <= at) continue;
        if (from > at) out.push(text.slice(at, from));
        out.push(el("mark", {}, text.slice(Math.max(from, at), to)));
        at = to;
    }
    return [...out, text.slice(at)];
}

/** Shows what the words `find` find under `root`. `folds` says how each fold stands while nothing is looked for, by its
 *  class: a fold opens while it holds a setting found, and is hidden while it holds none. */
export function filter(root, find, folds) {
    const rows = [...root.querySelectorAll(".setting[data-find]")];
    let found = 0;
    for (const row of rows) {
        const hit = find.every(w => row.dataset.find.includes(w));
        row.hidden = !hit;
        found += hit;
        // The parts of a row that hold words (its name, what it does in one or two parts) are marked; the rest of what it
        // does opens where a word is found in it alone.
        for (const part of row.querySelectorAll("[data-text]")) part.replaceChildren(...(hit && find.length ? marked(part.dataset.text, find) : [part.dataset.text]));
        const rest = row.querySelector(".says-rest")?.dataset.text.toLowerCase() ?? "";
        row.querySelector(".setting-about")?.classList.toggle("found", hit && find.some(w => rest.includes(w)));
    }
    for (const group of root.querySelectorAll(".setting-group")) {
        const lead = group.querySelector(".setting:not([hidden])");
        group.hidden = !lead;
        if (group.tagName === "DETAILS" && find.length && lead) group.open = true; // a card that folds (the MCP servers'), opened on what the filter found
        for (const row of group.querySelectorAll(".setting")) row.classList.toggle("lead", row === lead);
    }
    for (const [name, open] of Object.entries(folds)) {
        const fold = root.querySelector("details." + name);
        if (!fold) continue;
        const any = !!fold.querySelector(".setting:not([hidden])");
        fold.hidden = find.length > 0 && !any;
        fold.open = find.length ? any : open;
    }
    root.firstElementChild?.classList.toggle("filtering", find.length > 0);
    const none = root.querySelector(".settings-none"), count = root.querySelector(".settings-count");
    if (none) none.hidden = !find.length || found > 0;
    if (count) count.textContent = find.length ? `${found} of ${rows.length} settings` : `${rows.length} settings`;
}
