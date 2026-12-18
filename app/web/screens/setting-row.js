// A setting's row, as the Settings screen lists them and the Start page shows the RAM's: its name, its control (a number,
// a switch, a choice, a folder or a file, the further switches), what it does with its default and its range (the row's
// title, and the lines under it), and what a refusal said. A change is sent at once and kept by the host, each by its rule
// (app/settings.mjs); one the rule refuses is said under its row and nothing changes. On the Settings screen the name
// carries a tag where the setting waits for the engine's next start, and, where the setting is changed, its default and
// a link that puts it back; what it does shows its first sentence, the rest on "more" (screens/setting-says.js).
import { el } from "../ui/dom.js";
import { post, redraw } from "../ui/page.js";
import * as F from "../figures.js";
import { aboutLines } from "./setting-says.js";

const WIDE = ["switches"]; // a line of its own under its name; a path stays on its line, cut short, whole in its title
let wrong = {}, version = 0;
/** Changes whenever a row would draw otherwise: the screens redraw on it. */
export const settingsVersion = () => version;
export const again = () => { version++; redraw.screens(); };
/** Sends a change: `patch` names the settings and their values, null for a default. */
export async function set(patch) {
    const answer = await post("/api/app/settings", { set: patch });
    for (const name of Object.keys(patch)) wrong[name] = answer.status === 200 ? "" : answer.error;
    again();
}
/** Whether a setting is away from its default. */
export const moved = (s, item) => JSON.stringify(s[item.key] ?? null) !== JSON.stringify(item.default);
/** Whether a setting is away from its default and does not hold this PC's own figure for the chosen file (the RAM the
 *  first run settled): its row is marked and offers its reset ("default" on the Start page), and a reset of all counts it. */
export const away = (item, at) => moved(at.s, item) && !(at.auto[item.key] != null && at.s[item.key] === at.auto[item.key]);
/** How many settings, of those a reset of all puts back, are counted as changed. */
export const changed = at => (at.app.schema ?? []).filter(item => away(item, at)).length;

/** What the rows are drawn for: the settings, the start of the mode `word` (its file in the catalog), this PC's defaults
 *  for that file (app/fit.mjs) by the setting they stand for when it is not set, the file's whole reckoning (`fitted`: the
 *  RAM that holds every expert, what this PC leaves), and the context the start takes: `ctx` where the Start page has
 *  chosen one not started yet, else the settings'. */
export function scope(app, word, ctx = 0) {
    const file = (app.catalog ?? []).flatMap(m => m.files).find(f => f.modes.some(x => x.word === word));
    const f = (ctx && app.fitsAt?.[ctx]?.[file?.id]) || app.fits?.byFile?.[file?.id] || {};
    return { app, s: app.settings, word, auto: { ramGb: f.ram ?? null, vramGb: f.vram ?? null }, fitted: f, ctxNow: ctx || app.settings.context || f.context || 32768 };
}
/** Whether a start of the mode `word` takes the setting. */
export const takes = (item, word) => !item.only || item.only.words.includes(word);

/** The value a setting has when it is not set, as a number for its field: this PC's own (RAM, VRAM), what the server
 *  reckons from the context (the shed), the effort's own cap, or the setting's default. Null where only words say it. */
function defaultOf(item, at) {
    if (item.key === "ramGb" || item.key === "vramGb") return at.auto[item.key] ?? null;
    if (item.key === "shedWhole") return at.ctxNow >= 131072 ? 4 : 2;
    if (item.key === "think") return F.EFFORTS.includes(at.s.effort) ? F.reply(at.ctxNow, at.s.effort) / 2 : null;
    return typeof item.default === "number" ? item.default : null;
}
const shown = (item, v) => (v === true ? "on" : v === false ? "off" : v == null || v === "" ? "none" : Array.isArray(v) ? (v.length ? v.length + " switches" : "none")
    : typeof v === "number" && !item.plain ? v.toLocaleString("en-US") : String(v));
/** A setting's default in a few words, as its changed row says it beside its name ("" where the control says it: a
 *  switch's other side, the further switches' none). */
function defaultWords(item, at) {
    if (item.kind === "bool" || item.kind === "switches" || item.kind === "choice") return "";
    if (item.kind === "folder" || item.kind === "file") return item.by ?? "";
    const n = defaultOf(item, at);
    return n != null ? `${shown(item, n)}${item.unit ? " " + item.unit : ""}` : item.by ?? shown(item, item.default);
}
const meta = (item, at) => [at.auto[item.key] != null ? `auto on this PC: ${at.auto[item.key]} ${item.unit ?? ""}`.trim() : item.by ? `default ${item.by}` : `default ${shown(item, item.default)}`,
    item.min != null && `${shown(item, item.min)} to ${shown(item, item.max)}`].filter(Boolean).join("; ");
/** What a setting does, then the starts that take it, its default and its range: the row's title and the line under it. */
export function about(item, at) {
    const plain = WIDE.includes(item.kind) || item.kind === "choice" || item.kind === "bool";
    return [item.says, item.only?.says, !plain && meta(item, at).replace(/^./, c => c.toUpperCase()) + "."].filter(Boolean).join(" ");
}

function control(item, at) {
    const value = at.s[item.key], named = { "data-name": item.key, "aria-label": item.label, "aria-describedby": "says-" + item.key };
    if (item.kind === "bool") return el("label", { class: "switch" }, el("input", { type: "checkbox", checked: !!value, ...named, onchange: e => set({ [item.key]: e.target.checked }) }),
        el("span", {}, item.words ? item.words[+!!value] : value ? "on" : "off"));
    if (item.kind === "choice") return [el("select", { ...named, onchange: e => set({ [item.key]: e.target.value }) }, item.choices.map(([v, words]) => el("option", { value: v, selected: v === value }, words))), unitOf(item)];
    if (item.kind === "folder" || item.kind === "file") return [el("code", { class: "path", title: value || item.by }, value || item.by),
        // One that is not there now (its drive not plugged in) stays the setting until another is chosen (app/settings.mjs).
        (at.app?.absent ?? []).some(a => a.key === item.key) && el("span", { class: "tag away", title: "Plug in its drive, or choose another" }, "not there"),
        el("button", { type: "button", class: "btn small", "data-name": "pick-" + item.key, "aria-label": `Choose the ${item.kind}: ${item.label}`,
            onclick: async () => {
                const answer = await post("/api/app/pick", { from: value || "", file: item.kind === "file" });
                if (answer[item.kind]) set({ [item.key]: answer[item.kind] });
                else if (answer.status !== 200) { wrong[item.key] = answer.error; again(); } // a dialog that could not open; one closed without a choice says nothing
            } }, "Change…"), unitOf(item)];
    if (item.kind === "switches") return switches(value ?? [], at.app.switches ?? []);
    // The field always says its value: one not set shows the value it has then (this PC's, the server's reckoning, the
    // effort's cap, the default), dimmer, and words only where no number says it.
    const fallback = value == null ? defaultOf(item, at) : null;
    return [el("input", { type: "number", ...named, class: fallback != null ? "is-default" : "", value: value ?? fallback ?? "", placeholder: fallback == null && value == null && item.by ? item.by : "",
        min: item.min, max: item.max, step: item.step ?? 1,
        onchange: e => set({ [item.key]: e.target.value === "" ? null : Number(e.target.value) }) }), unitOf(item)];
}
/** A field's unit, in a column of its own at the row's end; empty where it has none, so that every field ends at one edge. */
const unitOf = item => el("span", { class: "unit", "aria-hidden": item.unit ? null : "true" }, item.unit ?? "");
/** Under the RAM's row, where the RAM set is less than this PC could give the chosen file's experts outside VRAM: what
 *  the most it could give does (every expert in memory, or as many as this PC leaves room for), and a button that sets
 *  it. */
function ramShort(at) {
    const { s, fitted } = at, best = fitted.need != null && fitted.room != null ? Math.min(fitted.need, fitted.room) : null;
    if (s.ramGb == null || best == null || s.ramGb >= best) return null;
    const what = fitted.need <= fitted.room ? `This file keeps every expert in memory at ${best} GB; at ${s.ramGb} GB the rest is read from the drive. `
        : `This PC can give this file's experts ${best} GB of RAM, more of them than ${s.ramGb} GB hold, so fewer are read from the drive. `;
    return el("p", { class: "setting-note warm", "data-name": "ram-short" }, what,
        el("button", { type: "button", class: "link", "data-name": "ram-use", onclick: () => set({ ramGb: best }) }, `Use ${best} GB`));
}
/** The further switches: a variable of the engine's process by its name, from the list the engine knows, and a value. */
function switches(list, known) {
    const rows = list.map((sw, i) => el("span", { class: "switch-line" }, el("code", {}, `${sw.name}=${sw.value}`),
        el("button", { type: "button", class: "link small", onclick: () => set({ switches: list.filter((x, k) => k !== i) }) }, "Remove")));
    const name = el("select", { "aria-label": "The switch's name", "data-name": "switch-name" }, known.filter(k => !list.some(sw => sw.name === k.name)).map(k => el("option", { value: k.name }, k.name)));
    const value = el("input", { type: "text", "aria-label": "The switch's value", "data-name": "switch-value", placeholder: "value", maxLength: 200 });
    const says = el("span", { class: "setting-says shown", "aria-live": "polite" });
    const tell = () => { const k = known.find(k => k.name === name.value); says.textContent = k ? (k.only ? `${k.only.says} ` : "") + k.says : ""; };
    name.addEventListener("change", tell);
    tell();
    return el("span", { class: "switch-list" }, rows, known.length > list.length && el("span", { class: "switch-line" }, name, value,
        el("button", { type: "button", class: "btn small", onclick: () => set({ switches: [...list, { name: name.value, value: value.value }] }) }, "Add"), says));
}

/** A setting's line. `short`: the name it goes by among the Start page's fields, where its "default" stands after its
 *  field and what it does is one paragraph, shown while the row holds the focus. */
export function settingRow(item, at, short = "") {
    const says = about(item, at), changed = away(item, at) && item.kind !== "choice", was = !short && changed && defaultWords(item, at);
    const reset = changed && el("button", { type: "button", class: "link reset", "data-name": "reset-" + item.key, title: "Back to its default" + (was ? `, ${was}` : ""),
        "aria-label": `Put ${item.label} back to its default` + (was ? `, ${was}` : ""), onclick: () => set({ [item.key]: null }) }, short ? "default" : "reset");
    // The name: hidden where it is its group's (the further switches), its tag and its default still shown.
    const label = el("span", { class: "setting-label" + (item.label === item.group ? " sr-only" : ""), "data-text": short || item.label }, short || item.label);
    return el("div", { class: `setting kind-${item.kind ?? "number"}` + (WIDE.includes(item.kind) ? " wide-row" : "") + (changed && !short ? " changed" : ""), title: says, "data-key": item.key },
        short ? el("span", { class: "setting-name" }, label)
            : el("span", { class: "setting-name" }, label,
                item.restart && el("span", { class: "next-start", title: "Taken at the engine's next start" }, "next start"),
                changed && el("span", { class: "setting-was" }, was && el("span", {}, "default ", was), reset)),
        el("span", { class: "setting-control" }, control(item, at), short && reset),
        item.note && el("span", { class: "setting-note" }, item.note),
        item.key === "ramGb" && ramShort(at),
        short ? el("p", { class: "setting-says", id: "says-" + item.key }, says) : aboutLines(item.key, says),
        wrong[item.key] && el("p", { class: "setting-wrong", role: "alert" }, `Not changed: ${wrong[item.key]}.`));
}
