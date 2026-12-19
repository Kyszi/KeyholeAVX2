// The Settings screen: every setting the app keeps (app/settings.mjs), a card a group, in two columns where the screen is
// wide (the engine's panel folded), one otherwise; a setting a line, its name and its control on it, and under it the
// first sentence of what it does, the rest on "more". The groups most used come first, the MCP servers' card over them
// (mcp.js); the groups few change are folded under Advanced, open while one of their settings is changed
// (settings-groups.js). A filter on top finds a setting by its name or its words, in the folds too (Ctrl+F or / puts the
// focus in it, Enter goes to the first setting found, Esc empties it; settings-find.js). The settings the chosen start's
// engine does not take are folded at the end. Each change is kept at once; a row tagged "next start" takes effect at the
// engine's next start, and a changed row has a mark, its default and its own reset. The Start page shows the few a start
// needs. After the groups in view, "Tune this card" (tune.js): this card's own kernel shapes for the chosen file.
import { el, sign } from "../ui/dom.js";
import { page, redraw } from "../ui/page.js";
import { changedNotice } from "./engine.js";
import { mcpCard, typing } from "./mcp.js";
import { drawn, head } from "./parts.js";
import { about, again, away, changed, scope, set, settingRow, settingsVersion, takes } from "./setting-row.js";
import { filter } from "./settings-find.js";
import { grouped } from "./settings-groups.js";
import { freshen, tuneKey, tuneRow } from "./tune.js";

let query = "", sure = false, others = false, advanced = null, advancedAuto = false, drawnFor = "", servers = "";
const words = () => query.toLowerCase().split(/\s+/).filter(Boolean);
const filterBox = () => document.querySelector(".screen [data-name=settings-filter]");
/** How the folds stand while the filter is empty: Advanced as the person left it, else open while it holds a change. */
const folds = () => ({ advanced: advanced ?? advancedAuto, others });
const refilter = root => filter(root, words(), folds());

/** A group's card. */
function block([group, items], at) {
    return el("section", { class: "card setting-group", "aria-label": group }, el("h2", {}, group), items.map(item => {
        const row = settingRow(item, at);
        // What the filter reads: the name, the group, what it does with its default and range, the words of its choices,
        // and "next start" where the setting waits for it.
        row.dataset.find = [item.label, group, item.key, about(item, at), ...(item.choices ?? []).map(c => c[1]), item.restart ? "next start restart" : ""].join(" ").toLowerCase();
        return row;
    }));
}
/** The groups that hold a setting, each with only the settings a start of `word` takes (`mine`) or does not. */
const keep = (groups, word, mine) => groups.map(([group, items]) => [group, items.filter(item => takes(item, word) === mine)]).filter(([, items]) => items.length);
const count = groups => groups.reduce((k, [, items]) => k + items.length, 0);

/** The Settings screen, for a start of the mode `word` (the one chosen on the Engine screen). */
export function drawSettings(root, word) {
    const app = page.state.app, s = app.settings, schema = app.schema ?? [], at = scope(app, word);
    const running = ["waiting", "starting", "loading", "ready"].includes(app.phase), pick = (app.modes ?? []).find(m => m.word === word);
    // The MCP servers' states move by themselves: while a field of their card is typed in, they wait for its end.
    if (!typing()) servers = JSON.stringify(app.mcp);
    const key = JSON.stringify([s, app.absent, schema, word, settingsVersion(), app.fits?.byFile, servers, app.switches, app.stale, running, sure, pick?.file, app.phase, tuneKey(app), page.state.status?.served?.tune, page.state.busy,
        (app.models ?? []).filter(i => i.here).map(i => i.id)]);
    freshen(app); // a tune's progress, in place (screens/tune.js)
    if (root.dataset.screen === "settings" && key === drawnFor) return; // drawn already, and the screen is still this one
    [drawnFor, root.dataset.screen] = [key, "settings"];
    const { view, advanced: deep } = grouped(schema);
    const mine = keep(view, word, true), mineDeep = keep(deep, word, true), theirs = keep([...view, ...deep], word, false);
    advancedAuto = mineDeep.some(([, items]) => items.some(item => away(item, at)));
    const n = changed(at), typed = filterBox()?.value ?? query;
    const box = el("input", { type: "search", "data-name": "settings-filter", value: typed, placeholder: "Find a setting", "aria-label": "Find a setting by its name or its words", "aria-keyshortcuts": "Control+F /", spellcheck: false,
        oninput: e => { query = e.target.value; refilter(root); },
        onkeydown: e => {
            if (e.key === "Escape" && e.target.value) { e.preventDefault(); e.target.value = query = ""; refilter(root); }
            if (e.key === "Enter") { e.preventDefault(); root.querySelector(".setting:not([hidden]) :is(input, select, button)")?.focus(); }
        } });
    drawn(root,
        head("Settings", ["Kept at once. Rows tagged ", el("span", { class: "next-start" }, "next start"), " wait for the engine's next start."],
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
        mcpCard(app, again),
        el("div", { class: "setting-cards" }, mine.map(g => block(g, at)), tuneRow(app, word, again)),
        mineDeep.length > 0 && el("details", { class: "advanced fold", open: advanced ?? advancedAuto,
            // The person's choice is kept until it is the one the changes would make again; what the filter opens is not theirs.
            ontoggle: e => { if (!words().length) advanced = e.target.open === advancedAuto ? null : e.target.open; } },
            el("summary", {}, el("span", { class: "fold-name" }, "Advanced"), el("span", { class: "fold-note" }, `${count(mineDeep)} settings: ${mineDeep.map(([group]) => group.toLowerCase()).join(", ")}`)),
            el("div", { class: "setting-cards" }, mineDeep.map(g => block(g, at)))),
        theirs.length > 0 && el("details", { class: "others fold", open: others, ontoggle: e => { if (!words().length) others = e.target.open; } },
            el("summary", {}, el("span", { class: "fold-name" }, `${count(theirs)} settings for other modes`)),
            el("div", { class: "setting-cards" }, theirs.map(g => block(g, at)))),
        el("p", { class: "settings-none muted", hidden: true }, "No setting has these words."));
    root.firstElementChild.classList.add("settings-screen");
    query = typed;
    const kept = filterBox();
    if (kept && document.activeElement === kept) kept.setSelectionRange(kept.value.length, kept.value.length);
    refilter(root);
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
