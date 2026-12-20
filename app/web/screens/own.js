// The Start page's card for a model of one's own: a GGUF file of Qwen4-35B-A3B or Qwen3.8-Flash-Next that is not in the
// catalog (a fine-tune, most often), with the files it may need named apart: its n-gram (engram, PLE) table, which a
// fine-tune's file often leaves out; its drafting head (the engine's default search, a file, or none); its vision file.
// Check asks the engine about the files' headers (`keyhole-engine inspect`, app/app.mjs) and shows what it said before
// any start: whether a start would stop and why, the family, where the table comes from, the tensors repacked as they
// load, which head it chose or why it refused each. The models are kept by name in the settings (app/settings.mjs,
// `own`), and Start runs the one chosen (app/engine/modes.mjs, `ownPlan`).
import { base, el, number } from "../ui/dom.js";
import { post } from "../ui/page.js";

const EMPTY = { id: "", name: "", model: "", ple: "", mtp: "default", mtpFile: "", vision: "" };
const FILES = ["model", "ple", "mtp", "mtpFile", "vision"];
let form = null, result = null, said = "", busy = "", open = null; // `open`: the card, kept across the screen's drawings
/** The files of a form as the host compares them: a check stands for the files it was made of, and no others. */
const filesOf = p => JSON.stringify(FILES.map(k => (k === "mtpFile" && p.mtp !== "custom" ? "" : p[k] ?? "")));
/** A name for the model from its file: the file's name without its extension and a split's numbers, as the engine's. */
const nameOf = file => base(file).replace(/\.gguf(_file)?$/i, "").replace(/-\d{5}-of-\d{5}$/, "").replace(/[^A-Za-z0-9._-]+/g, "-").slice(0, 64);

/** The card. `app` is the host's view; `draft` the Start page's choices (effort, context, folder), which a start of a
 *  model of one's own takes too; `again` draws the screen anew; `running` whether an engine runs (then Start restarts). */
export function ownCard(app, draft, again, running) {
    const saved = app.settings.own ?? [], chosen = saved.find(p => p.id === app.settings.ownId);
    if (!form || (form.id && !saved.some(p => p.id === form.id))) form = { ...EMPTY, ...(chosen ?? {}) };
    const kept = saved.find(p => p.id === form.id), same = !!kept && FILES.every(k => (kept[k] ?? "") === (form[k] ?? "")) && kept.name === form.name;
    const checked = result && result.files === filesOf(form) ? result.check : null;
    const set = patch => { form = { ...form, ...patch }; said = ""; again(); };
    const told = answer => { said = answer.status === 200 ? "" : `${answer.error}.`; busy = ""; again(); return answer.status === 200; };
    async function choose(key, what) {
        if (busy) return;
        busy = "dialog";
        again();
        const answer = await post("/api/app/pick", { file: true, what, from: form[key] || form.model || "" });
        if (told(answer) && answer.file) set({ [key]: answer.file, ...(key === "model" && !form.name && { name: nameOf(answer.file) }) });
    }
    async function check() {
        if (busy || !form.model) return;
        busy = "check";
        again();
        const files = filesOf(form), answer = await post("/api/app/own-check", same ? { id: form.id } : { own: form });
        if (told(answer)) result = { files, check: answer.check };
    }
    async function save() {
        if (busy) return;
        busy = "save";
        again();
        const answer = await post("/api/app/own-save", { own: { ...form, name: form.name || nameOf(form.model) } });
        if (told(answer)) form = { ...form, id: answer.id, name: form.name || nameOf(form.model) };
        again();
    }
    async function remove() {
        if (busy || !kept) return;
        busy = "delete";
        again();
        if (told(await post("/api/app/own-delete", { id: kept.id }))) { form = { ...EMPTY }; result = null; again(); }
    }
    async function pickSaved(id) {
        const next = saved.find(p => p.id === id);
        form = { ...EMPTY, ...(next ?? {}) };
        result = null;
        said = "";
        if (next) await post("/api/app/own-choose", { id });
        again();
    }
    async function start() {
        if (busy || !same) return;
        busy = "start";
        again();
        // The Start page's context where this model's family takes it, else the longest it takes below it.
        const takes = app.own?.contexts?.[kept.family || "Qwen4-35B-A3B"] ?? [];
        const context = !draft.context || takes.includes(draft.context) ? draft.context : Math.max(takes[0], ...takes.filter(n => n < draft.context));
        told(await post(running ? "/api/app/restart" : "/api/app/start", { mode: "own", own: kept.id, effort: draft.effort, context, folder: draft.folder }));
    }

    const file = (key, label, what, optional) => el("div", { class: "field-row" }, el("span", {}, label), el("div", { class: "folder-row" },
        el("input", { type: "text", class: "path", "data-name": "own-" + key, value: form[key], title: form[key], spellcheck: false, placeholder: optional ? "none" : "the GGUF file's whole path",
            "aria-label": label, onchange: e => set({ [key]: e.target.value.trim() }) }),
        el("button", { type: "button", class: "btn", "data-name": "own-pick-" + key, disabled: !!busy, onclick: () => choose(key, what) }, "Choose…"),
        optional && form[key] && el("button", { type: "button", class: "btn", "data-name": "own-clear-" + key, onclick: () => set({ [key]: "" }) }, "Clear")));
    const heads = [["default", "Default"], ["custom", "Custom file"], ["off", "Off"]];
    const bad = checked && !checked.ok;
    open ??= saved.length > 0; // folded until opened, where no model of one's own was saved before
    return el("details", { class: "card own-card", "data-name": "own", open, ontoggle: e => { open = e.target.open; } },
        el("summary", {}, el("h2", {}, "Use own model"), el("span", { class: "card-note" }, "a GGUF file of Qwen4-35B-A3B or Qwen3.8-Flash-Next")), el("div", { class: "form own" },
        saved.length > 0 && el("label", { class: "field-row" }, el("span", {}, "Saved"),
            el("select", { "data-name": "own-saved", onchange: e => pickSaved(e.target.value) },
                el("option", { value: "", selected: !form.id }, "A new model"),
                saved.map(p => el("option", { value: p.id, selected: p.id === form.id }, p.name + (p.family ? ` (${p.family})` : ""))))),
        el("label", { class: "field-row" }, el("span", {}, "Name"), el("input", { type: "text", "data-name": "own-name", value: form.name, maxLength: 64, spellcheck: false,
            placeholder: form.model ? nameOf(form.model) : "the model's id the server gives", "aria-label": "The model's name", onchange: e => set({ name: e.target.value.trim() }) })),
        file("model", "Model", "model", false),
        file("ple", "N-gram table", "ple", true),
        el("div", { class: "field-row" }, el("span", {}, "Drafting head"), el("div", { class: "segments", role: "group", "aria-label": "Drafting head" },
            heads.map(([v, words]) => el("button", { type: "button", "data-name": "own-mtp-" + v, "aria-pressed": String(form.mtp === v), onclick: () => set({ mtp: v }) }, words)))),
        form.mtp === "custom" && file("mtpFile", "Head's file", "mtp", false),
        file("vision", "Vision", "vision", true),
        el("p", { class: "hint-line muted small" }, form.mtp === "default" ? "Default: the engine takes the first mtp-*.gguf beside the model, or in the folders beside its folder, that fits it, else the head inside the model's file; none that fits, and it writes without one."
            : form.mtp === "custom" ? "A head that does not fit the model is said in the log, and the model writes without it." : "No drafting head: a token a pass."),
        checked && report(checked, () => choose("ple", "ple")),
        el("div", { class: "own-go" },
            el("button", { type: "button", class: "btn", "data-name": "own-check", disabled: !!busy || !form.model || !!app.own?.checking, onclick: check }, busy === "check" ? "Checking…" : "Check"),
            el("button", { type: "button", class: "btn", "data-name": "own-save", disabled: !!busy || !form.model || same, onclick: save }, kept ? "Save changes" : "Save"),
            kept && el("button", { type: "button", class: "btn danger", "data-name": "own-delete", disabled: !!busy, onclick: remove }, "Delete"),
            el("button", { type: "button", class: "btn primary", "data-name": "own-start", disabled: !!busy || !same || bad || app.phase === "stopping", onclick: start }, running ? "Restart with this model" : "Start this model"),
            el("span", { class: "go-words", "aria-live": "polite" }, said || (bad ? "The last check says a start would stop." : !same && form.model ? "Save it to start it." : "")))));
}

/** What the engine's check said: whether a start would stop and why, then the family and the files it found. */
function report(c, choosePle) {
    const head = c.mtp, ple = c.ple, facts = [];
    if (c.family || c.general_name) facts.push(`${c.family ?? "not a family the engine runs"}${c.general_name ? `, \u201c${c.general_name}\u201d` : ""}${c.gb ? `, ${c.gb} GB` : ""}${c.shape ? `: ${c.shape.layers} layers of ${c.shape.experts} experts` : ""}`);
    if (ple && ple.status !== "missing") facts.push(`N-gram table: ${ple.status}${ple.file && ple.status !== "in the model's file" ? `, ${base(ple.file)}` : ""}${ple.type ? ` (${ple.type})` : ""}`);
    if (head) facts.push(`Drafting head: ${head.mode === "off" ? "off" : head.file ? `${base(head.file)} (${head.type}${head.own_layer ? ", the model's own last layer" : ""}), ${head.mode === "default" ? "found by default" : "the file given"}` : head.mode === "none" ? "none asked for" : "none fits: the model writes a token a pass"}`);
    if (c.vision) facts.push(`Vision: ${base(c.vision.file)}${c.vision.fits ? "" : ", which does not fit this model"}`);
    if (c.repacked?.tensors) facts.push(`${number(c.repacked.tensors)} tensors repacked in Q8_0 as they load: ${c.repacked.by.map(b => `${b.count} ${b.tensors} (${b.from.join(", ")})`).join("; ")}`);
    const warnings = (c.warnings ?? []).filter(w => !/^repacked in Q8_0/.test(w)), refused = head?.refused ?? [];
    return el("div", { class: "own-check", "data-name": "own-report" },
        c.ok ? el("p", { class: "notice calm" }, el("b", {}, "The engine would start it."), " Read from the files' headers; the load itself may still find what they do not say.")
            : el("div", { class: "notice bad", role: "alert" }, el("b", {}, "A start would stop: "), el("ul", { class: "own-list" }, (c.errors ?? []).map(e => el("li", {}, e)))),
        ple?.status === "missing" && el("p", { class: "notice warm" }, el("b", {}, "The n-gram (engram, PLE) table is missing. "),
            "A fine-tune's file often leaves it out, as the fine-tune never changes it. Name it under N-gram table: unsloth's engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file, a file of the table alone, or the -00002-of-00002.gguf part of unsloth's split Qwen4-35B-A3B files. ",
            el("button", { type: "button", class: "link", "data-name": "own-ple-fix", onclick: choosePle }, "Choose the table…")),
        facts.length > 0 && el("ul", { class: "own-list small" }, facts.map(f => el("li", {}, f))),
        refused.length > 0 && el("details", { class: "small" }, el("summary", {}, `${refused.length} ${refused.length === 1 ? "head" : "heads"} refused`),
            el("ul", { class: "own-list" }, refused.map(r => el("li", {}, `${base(r.file)}: ${r.why}`)))),
        warnings.length > 0 && el("ul", { class: "own-list small muted" }, warnings.map(w => el("li", {}, w))));
}
