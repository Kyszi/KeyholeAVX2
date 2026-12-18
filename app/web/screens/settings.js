// The Settings screen: every setting the app keeps (app/settings.mjs), a card a group, in two columns where the window
// is wide enough; a setting a line, with what it does under it (two lines of it, all of it while the setting holds the
// focus). A filter on top finds a setting by its name or its words (Ctrl+F or / puts the focus in it, Enter goes to the
// first setting found, Esc empties it). The settings the chosen start's engine does not take are folded at the end. All
// but the look and the questions take effect at the engine's next start. The Start page shows the few a start needs.
import { el, sign } from "../ui/dom.js";
import { page, redraw } from "../ui/page.js";
import { changedNotice } from "./engine.js";
import { drawn, head } from "./parts.js";
import { about, again, changed, scope, set, settingRow, settingsVersion, takes } from "./setting-row.js";

const GROUPS = ["Memory", "Making room", "Replies", "Exact mode", "Never waiting", "Files and port", "Further switches"];
const ASKS = { key: "asks", label: "Asks before commands", kind: "bool", default: true, words: ["no", "yes"],
    says: "Whether the model asks first when the app opens: before commands, new sites and files outside the folder. Off, it asks nothing: commands run at once, and a command can do whatever you can do on this PC." };
const UPDATES = { key: "updates", label: "Check for updates", kind: "bool", default: true,
    says: "Once at each launch of the app, ask GitHub for Keyhole's latest release, and say on the Start page when a newer one is out. Nothing about you is sent. It changes at once." };
const LOOK = { key: "look", label: "Look", kind: "choice", default: "dark", choices: [["dark", "Dark"], ["light", "Light"], ["system", "The system's"]],
    says: "The window's look: dark (the app's own), light, or the system's. It changes at once." };
/** The MCP server whose tools the model may call, by its name among the stdio servers of Claude Code's configuration. */
function mcpItem(app, s) {
    const m = app.mcp ?? { names: [], why: "" }, names = s.mcp && !m.names.includes(s.mcp) ? [...m.names, s.mcp] : m.names;
    return { key: "mcp", label: "MCP server", kind: "choice", default: "", choices: [["", "none"], ...names.map(name => [name, name])], note: m.why ? `${m.why}.` : "",
        says: "A server of Claude Code's own (~/.claude.json), by its name. Its tools go to the model in the chat, each call asked first, and to Claude Code opened from the app." };
}
let query = "", sure = false, others = false, drawnFor = "";
const words = () => query.toLowerCase().split(/\s+/).filter(Boolean);
const filterBox = () => document.querySelector(".screen [data-name=settings-filter]");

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

/** Shows the settings the filter finds, and only them, their words marked; the groups and the fold with none hidden.
 *  Done on the rows in place, so that the filter's field keeps its caret while it is typed in. */
function filter(root) {
    const find = words(), rows = [...root.querySelectorAll(".setting[data-find]")];
    let found = 0;
    for (const row of rows) {
        const hit = find.every(w => row.dataset.find.includes(w));
        row.hidden = !hit;
        found += hit;
        for (const part of row.querySelectorAll(".setting-label, .setting-says")) part.replaceChildren(...(hit && find.length ? marked(part.dataset.text, find) : [part.dataset.text]));
    }
    for (const group of root.querySelectorAll(".setting-group")) {
        const lead = group.querySelector(".setting:not([hidden])");
        group.hidden = !lead;
        for (const row of group.querySelectorAll(".setting")) row.classList.toggle("lead", row === lead);
    }
    const fold = root.querySelector("details.others");
    if (fold) {
        const any = !!fold.querySelector(".setting:not([hidden])");
        fold.hidden = find.length > 0 && !any;
        fold.open = find.length ? any : others;
    }
    root.firstElementChild?.classList.toggle("filtering", find.length > 0);
    const none = root.querySelector(".settings-none"), count = root.querySelector(".settings-count");
    if (none) none.hidden = !find.length || found > 0;
    if (count) count.textContent = find.length ? `${found} of ${rows.length} settings` : `${rows.length} settings`;
}

/** A group's card. */
function block([group, items], at) {
    return el("section", { class: "card setting-group", "aria-label": group }, el("h2", {}, group), items.map(item => {
        const row = settingRow(item, at);
        // What the filter reads: the name, the group, what it does with its default and range, the words of its choices.
        row.dataset.find = [item.label, group, item.key, about(item, at), ...(item.choices ?? []).map(c => c[1])].join(" ").toLowerCase();
        for (const part of row.querySelectorAll(".setting-label, .setting-says")) part.dataset.text = part.textContent;
        return row;
    }));
}

/** The Settings screen, for a start of the mode `word` (the one chosen on the Engine screen). */
export function drawSettings(root, word) {
    const app = page.state.app, s = app.settings, schema = app.schema ?? [], at = scope(app, word);
    const running = ["waiting", "starting", "loading", "ready"].includes(app.phase), pick = (app.modes ?? []).find(m => m.word === word);
    const key = JSON.stringify([s, schema, word, settingsVersion(), app.fits?.byFile, app.mcp, app.switches, app.stale, running, sure, pick?.file]);
    if (root.dataset.screen === "settings" && key === drawnFor) return; // drawn already, and the screen is still this one
    [drawnFor, root.dataset.screen] = [key, "settings"];
    const groups = [["Chat", [ASKS, mcpItem(app, s)]], ...GROUPS.map(group => [group, schema.filter(item => item.group === group)]), ["Window", [LOOK]], ["Updates", [UPDATES]]];
    const loose = schema.filter(item => !GROUPS.includes(item.group));
    if (loose.length) groups.splice(1, 0, ["Model files", loose]);
    const mine = groups.map(([group, items]) => [group, items.filter(item => takes(item, word))]).filter(([, items]) => items.length);
    const theirs = groups.map(([group, items]) => [group, items.filter(item => !takes(item, word))]).filter(([, items]) => items.length);
    const n = changed(at), typed = filterBox()?.value ?? query;
    const box = el("input", { type: "search", "data-name": "settings-filter", value: typed, placeholder: "Find a setting", "aria-label": "Find a setting by its name or its words", "aria-keyshortcuts": "Control+F /", spellcheck: false,
        oninput: e => { query = e.target.value; filter(root); },
        onkeydown: e => {
            if (e.key === "Escape" && e.target.value) { e.preventDefault(); e.target.value = query = ""; filter(root); }
            if (e.key === "Enter") { e.preventDefault(); root.querySelector(".setting:not([hidden]) :is(input, select, button)")?.focus(); }
        } });
    drawn(root,
        head("Settings", "Kept at once, each by its rule. All but the look, the questions and the check for updates take effect at the engine's next start.",
            n > 0 && el("button", { type: "button", class: "btn", "data-name": "reset-all", onclick: () => {
                if (!sure) { sure = true; again(); return setTimeout(() => { sure = false; again(); }, 3000); }
                sure = false;
                set(Object.fromEntries(schema.map(item => [item.key, null])));
            } }, sure ? `all ${n} to their defaults?` : `${n} changed · reset`)),
        running && app.stale && changedNotice(app),
        el("div", { class: "settings-bar" },
            el("label", { class: "search settings-find" }, sign("search", 14), box, el("kbd", { "aria-hidden": "true" }, "/")),
            el("span", { class: "settings-count small muted", "aria-live": "polite" }),
            pick && el("span", { class: "settings-for small muted" }, "For ", el("b", {}, `${pick.file}, ${pick.mode.toLowerCase()}`), " · ",
                el("button", { type: "button", class: "link", title: "Choose another start on the Engine screen", onclick: () => redraw.go("engine") }, "another start"))),
        el("div", { class: "setting-cards" }, mine.map(g => block(g, at))),
        theirs.length > 0 && el("details", { class: "others", open: others, ontoggle: e => { if (!words().length) others = e.target.open; } },
            el("summary", {}, `${theirs.reduce((k, [, items]) => k + items.length, 0)} settings for other modes`),
            el("div", { class: "setting-cards" }, theirs.map(g => block(g, at)))),
        el("p", { class: "settings-none muted", hidden: true }, "No setting has these words."));
    root.firstElementChild.classList.add("settings-screen");
    query = typed;
    const kept = filterBox();
    if (kept && document.activeElement === kept) kept.setSelectionRange(kept.value.length, kept.value.length);
    filter(root);
}

// Ctrl+F, or / where no field is being typed in, puts the focus in the filter while the Settings screen is shown.
document.addEventListener("keydown", e => {
    if (redraw.shown?.() !== "settings" || e.defaultPrevented || e.altKey || e.isComposing) return;
    const typing = document.activeElement?.matches?.("input:not([type=checkbox]), textarea, select, [contenteditable]");
    if (!((e.ctrlKey && !e.shiftKey && e.key.toLowerCase() === "f") || (e.key === "/" && !e.ctrlKey && !typing))) return;
    const box = filterBox();
    if (!box) return;
    e.preventDefault();
    box.focus();
    box.select();
});
