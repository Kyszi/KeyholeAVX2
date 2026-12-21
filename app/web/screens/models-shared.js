// What the Models screen's parts share (screens/models.js, models-picks.js, models-table.js, models-detail.js): a
// packing's words, a file's name within its model, its distance from its model's reference, the parts of files that
// are one file on the drive, and the bars the table and the panel draw.
import { el } from "../ui/dom.js";
import { gb } from "./files.js";

/** A packing in words ("experts Q5_K and Q6_K, the rest Q8_0"), its formats' names set apart as code. */
export const packing = words => String(words ?? "").split(/(IQ[0-9]_[A-Z]+|Q[0-9]_[0-9A-Z_]*[0-9A-Z]|BF16|F16)/).map((part, i) => (i % 2 ? el("code", {}, part) : part));
/** A file's name without its model's, which the model's tab says already: "UD-IQ4_XS" of Qwen4-35B-A3B-UD-IQ4_XS. */
export const short = (m, id) => (m && id.startsWith(`${m.name}-`) ? id.slice(m.name.length + 1) : id);
/** A model's name on its tab: a model that uses another's extras (the uncensored copy, Swift, the GSQ-RCO builds of
 *  Qwen4-35B-A3B) by what sets it apart from that one ("Swift", "GSQ-RCO"), any other by its whole name. */
export function tabName(catalog, m) {
    const owner = m.uses && catalog.find(o => o.id === m.uses);
    const rest = owner ? m.name.split(owner.name).join("").replace(/^-+|-+$/g, "") : "";
    return rest || m.name;
}
/** A shard by its place in its file: "first part", "second part". */
export const partName = k => `${["first", "second", "third", "fourth"][k] ?? `${k + 1}th`} part`;
/** Names in a sentence: "A", "A and B", "A, B and 2 more". */
export const names = ids => (ids.length <= 2 ? ids.join(" and ") : `${ids.slice(0, 2).join(", ")} and ${ids.length - 2} more`);
/** A file's shards here that are one file with other files' shards here (download.mjs, `with`), each with its place. */
export const sharedOf = item => (item?.here ? (item.shards ?? []).map((s, k) => ({ ...s, k })).filter(s => s.here && s.with?.length) : []);
/** What a file here shares with other files here, in a sentence, and what a delete of it frees; "" where it shares nothing. */
export function sharedLine(item) {
    const shared = sharedOf(item);
    if (!shared.length) return "";
    const which = shared.map(s => partName(s.k)).join(" and "), held = shared.reduce((n, s) => n + s.size, 0);
    const others = [...new Set(shared.flatMap(s => s.with))];
    return `Its ${which} (${gb(held)}) ${shared.length === 1 ? "is" : "are"} shared with ${names(others)}: Delete frees ${gb(item.size - held)}, and ${others.length === 1 ? "that file keeps" : "those files keep"} ${shared.length === 1 ? "it" : "them"}.`;
}
/** The bytes the files here take on the drive: a part shared by several of them counted once. */
export const onDrive = here => {
    const ids = new Set(here.map(i => i.id));
    return here.reduce((n, i) => n + i.shards.reduce((m, s) => m + (s.here ? s.size / (1 + (s.with ?? []).filter(id => ids.has(id)).length) : 0), 0), 0);
};
/** The parts of a file not here that a download would link to another file's, already here, instead of fetching them
 *  (app/models/download.mjs), and the bytes left to fetch. */
export const linkedOf = item => (item?.shards ?? []).map((s, k) => ({ ...s, k })).filter(s => s.link);
export const toFetch = item => (item?.size ?? 0) - linkedOf(item).reduce((n, s) => n + s.size, 0);

/** A file's distance from its model's reference, as the catalog has it: this project's own (`kl`: from the model's
 *  8-bit file, on the code reply, results/quants.md) or, where the records have none, its publisher's (`kld`: the mean
 *  KL from the BF16 parent that the model's card gives); null where neither is known. The two are different
 *  yardsticks: the page names which it shows. */
export function distance(entry) {
    const f = entry?.fit ?? {};
    return f.kl != null ? { is: f.kl, own: true } : f.kld != null ? { is: f.kld, own: false } : null;
}
/** A distance in words: "KL 0.0177", "KLD 0.0668" (the publisher's), "the 8-bit file" for the reference itself. */
export const distanceWords = d => (!d ? "not measured" : d.own && d.is === 0 ? "the 8-bit file" : `${d.own ? "KL" : "KLD"} ${d.is.toFixed(4)}`);
/** A bar of parts, each [share of the whole (0 to 1), class]: drawn for the eye only, its numbers stand beside it. */
export const bar = (cls, ...parts) => el("span", { class: cls, "aria-hidden": "true" }, parts.filter(p => p[0] > 0).map(([share, kind]) => el("i", { class: kind, style: `width: ${Math.min(100, Math.round(100 * share))}%` })));
/** How near a distance is, as a share of a bar: the reference whole, a KL of 0.12 or more a sliver. */
export const nearness = d => (d ? Math.max(0.06, 1 - d.is / 0.12) : 0);
