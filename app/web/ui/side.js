// The right bar: the engine, by its own figures (the log's lines, which the host reads, and the app's state), in the
// order they are looked at: now (the state, the speed, the graphs of the last requests' writing and reading, the speeds
// in a table, writing by kind and reading, the last request's, the session's and the best; the head's passes and kept
// drafts, the session's requests); what runs, a fact a line; the context window; the hardware (the GPU's load over the
// VRAM the engine holds, the CPU's over RAM, with where the model's experts sit, and the drives' reads); where the last
// replies' picks came from; and this PC's parts. What a load tells is there from the load on, before any
// reply. It moves by itself and takes no focus. A switch on top shows, in its place, the files this conversation wrote,
// edited and read (files-list.js); while the preview pane is open the bar folds to a strip (strip.js), which brings it
// back over the pane on either tab.
import { engineState, hardware, memory, pcParts } from "../facts.js";
import * as F from "../figures.js";
import { el, fill, number } from "./dom.js";
import { drawFiles, filesBox } from "./files-list.js";
import { whenFree } from "./hold.js";
import { hardwareTiles, memorySource } from "./memory.js";
import { page, redraw } from "./page.js";
import { speedFigures, speedGraphs, speedTable } from "./speeds.js";
import { drawStrip } from "./strip.js";
import { running } from "./top.js";

// The switch: Engine (with its lamp) and Files (with how many files the conversation changed), as tabs; the arrow keys
// go from one to the other. The choice is kept for the next time.
const engineBox = el("div", { class: "side-engine", role: "tabpanel", id: "side-engine", "aria-labelledby": "side-tab-engine", tabIndex: -1 });
const tabLamp = el("span", { class: "lamp", "aria-hidden": "true" }), badge = el("span", { class: "num side-badge" });
const tab = (name, ...words) => el("button", { type: "button", role: "tab", id: `side-tab-${name}`, class: "side-tab", "aria-controls": `side-${name}`, onclick: () => choose(name, true),
    onkeydown: e => { if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) { e.preventDefault(); choose(name === "engine" ? "files" : "engine", true); } } }, words);
const tabs = { engine: tab("engine", tabLamp, "Engine"), files: tab("files", "Files", badge) };
export const side = el("aside", { class: "side", "aria-label": "The engine and the files" },
    el("div", { class: "side-switch", role: "tablist", "aria-label": "The side bar shows" }, tabs.engine, tabs.files), engineBox, filesBox);
let which = (() => { try { return localStorage.getItem("keyhole.side.tab") === "files" ? "files" : "engine"; } catch { return "engine"; } })();
function choose(name, focus) {
    which = name;
    try { localStorage.setItem("keyhole.side.tab", name); } catch {}
    drawSide();
    if (focus) tabs[name].focus();
}
/** The side bar over the preview pane, on one tab; again on the same tab, folded back to the strip. */
redraw.showSide = name => {
    const bars = document.body.classList;
    if (bars.contains("show-side") && which === name) return bars.remove("show-side");
    choose(name);
    bars.add("show-side");
    (name === "files" ? filesBox : engineBox).focus({ preventScroll: true });
};
function drawSwitch() {
    for (const [name, t] of Object.entries(tabs)) { t.setAttribute("aria-selected", String(name === which)); t.tabIndex = name === which ? 0 : -1; }
    engineBox.hidden = which !== "engine";
    filesBox.hidden = which !== "files";
    const st = page.state, n = st.files?.changed.length ?? 0, idle = st.app && ["idle", "ended", "stopping"].includes(st.app.phase);
    tabLamp.className = "lamp " + (idle ? (st.app.phase === "ended" ? "stop" : "idle") : engineState(st).shape);
    badge.textContent = n ? String(n) : "";
    tabs.files.setAttribute("aria-label", n ? `Files, ${n} changed` : "Files");
    drawStrip();
    if (which === "files") drawFiles();
}
const pct = (x, digits = 0) => `${(100 * x).toFixed(digits)}%`;
const k = n => (n >= 1024 ? `${Math.round(n / 1024)}k` : number(n));

const section = (title, aside, ...body) => el("section", { class: "panel" }, el("div", { class: "panel-head" }, el("h2", {}, title), aside && el("span", { class: "panel-aside" }, aside)), body);
/** A bar of parts on one scale: each [class, share 0..1]. */
const bar = (parts, label) => el("div", { class: "bar", role: "img", "aria-label": label }, parts.filter(([, x]) => x > 0).map(([cls, x]) => el("i", { class: cls, style: `width: ${Math.min(100, 100 * x).toFixed(2)}%` })));

/** The context window: how much of it the conversation holds now, on a bar that warms as it fills (past three
 *  quarters the engine sheds old steps or the app summarises, past nine tenths a reply has little room). */
function meter(used, room) {
    const share = Math.min(1, used / room), level = share >= 0.9 ? "full" : share >= 0.75 ? "high" : "";
    return section("Context", `${Math.round(100 * share)}%`,
        el("div", { class: "bar meter " + level, role: "meter", "aria-valuemin": "0", "aria-valuemax": String(room), "aria-valuenow": String(used), "aria-label": "The context window held" },
            el("i", { class: "used", style: `width: ${(100 * share).toFixed(2)}%` })),
        el("div", { class: "legend" }, el("span", {}, el("b", { class: "num" }, number(used)), ` of ${number(room)} tokens`), el("span", { class: "faint" }, `${number(Math.max(0, room - used))} left`)));
}

/** Nothing runs: what to do, and this PC in a line. */
function idle(app) {
    const lines = app.checks?.lines, bad = lines?.filter(l => l.ok === false) ?? [];
    return [section("Engine", null, el("div", { class: "card" }, el("p", { class: "card-title" }, app.phase === "ended" ? "The engine stopped by itself" : "No engine running"),
        app.phase === "ended" && app.why && el("p", { class: "said-words" }, app.why),
        el("p", { class: "muted" }, app.phase === "ended" ? "Its log's last word is above; start it again when you like." : "Start it to chat or to serve Claude Code. The model loads in about half a minute."),
        el("button", { type: "button", class: "btn primary", onclick: () => redraw.go("engine") }, app.phase === "ended" ? "Start again" : "Start the engine"))),
        lines && section("This PC", `${lines.length - bad.length} of ${lines.length} fine`, bad.length ? el("ul", { class: "plain" }, bad.map(l => el("li", { class: "bad-line" }, el("b", {}, l.what), ": ", l.says)))
            : el("p", { class: "muted" }, "Everything Keyhole needs is here."))];
}

let idleFor = ""; // what the card of an engine not running was drawn from: it has a button, which keeps its focus while that holds
export function drawSide() {
    const st = page.state, s = st.status, c = s.counts ?? {}, app = st.app, load = app?.load ?? s.load;
    // The bar is the chat's, with an engine or without one: there it has the conversation's files and the engine's figures.
    // The app's screens (the engine, the models, the settings) take its room: the Engine screen says all it says, larger,
    // the top bar keeps the state and the speed, and every screen's column then stands in one place, of one width (the running
    // engine's is wider in a wide window).
    const off = !!app && ["idle", "ended"].includes(app.phase), screen = !!app && !!redraw.shown?.();
    document.body.classList.toggle("no-side", screen);
    drawSwitch();
    if (off) {
        const key = JSON.stringify([app.phase, app.why, app.checks?.lines]);
        if (key !== idleFor) { // drawn again (a look at this PC has ended): the card's button keeps the focus it had
            const had = engineBox.contains(document.activeElement);
            idleFor = key;
            fill(engineBox, idle(app));
            if (had) engineBox.querySelector(".btn.primary")?.focus();
        }
        return;
    }
    idleFor = "";
    if ((screen && !document.body.classList.contains("show-side")) || which !== "engine") return; // over a screen it is drawn only while a narrow window shows it there
    const { what, shape } = engineState(st), words = running(st), loading = app && ["waiting", "starting", "loading"].includes(app.phase), mode = app?.ran?.mode;
    const since = loading ? Math.round((Date.now() - app.since) / 1000) : 0;
    // The file's type: for a start the app made, from the catalog's name of the file (the mode's word alone named every
    // unsloth file Q8_0); for an engine started from a terminal, the type its log's name of the file ends with.
    const quant = F.typeOf(F.startOf(app, mode)) || (/\((IQ4_NL|Q8_0|MXFP4|Q4_K_M)\)/.exec(s.model ?? "")?.[1] ?? "");
    const head = c.head ? c.head.replace(/^on, up to (\d+) drafts a pass$/, "on, $1 drafts") : app?.ran && /^qwen(-exact)?$|^qwen4-35b/.test(mode) ? "starting" : "";
    const state = el("span", { class: "panel-state" }, el("span", { class: "lamp " + shape }), loading ? `loading, ${since} s` : load && what === "Ready" ? `ready, loaded in ${load.seconds.toFixed(1)} s` : what.toLowerCase());
    // The speed big: the reply being written, or the prompt being read (once the engine has said how fast), else the last
    // reply's; and the request in flight as the graphs' last point.
    const writing = s.state === "Writing", reading = s.state === "Reading" && parseFloat(s.speed) > 0, rate = writing || reading ? parseFloat(s.speed) : c.rate;
    const live = writing && rate > 0 ? { w: rate } : reading ? { r: rate } : null, lines = speedFigures(c.speeds ?? [], live);
    const turn = st.turn, inReply = turn?.written ?? c.wrote;
    const tiers = s.tiers, held = memory(st), hw = hardware(st), parts = pcParts(st);
    const brief = { GPU: t => t.replace(/^(NVIDIA|AMD|Intel)\s+(GeForce\s+|Radeon\s+)?/i, "").replace(", ", " "), CPU: t => t.replace(/^(AMD|Intel)\s+/i, "").replace(/, \d+ threads$/, ""), RAM: t => `${t} RAM` };
    const pcLine = parts.filter(p => p.name !== "Drive").map(p => (brief[p.name] ?? (t => t))(p.text)).join(" · ");
    // What is written now, where the chat is the client: the turn's last item, while it is being written.
    const item = st.busy && writing ? st.chat.items.at(-1) : null;
    const kind = item?.t === "think" && item.ms == null ? "think" : item?.t === "text" ? "text" : item?.t === "tool" && item.state === "writing" ? "tool" : null;
    const doing = { think: "thinking", text: "writing text", tool: "writing a tool call" }[kind] ?? "writing";
    // The table's row of what the engine does this second: the prompt read, or the reply written and its kind.
    const now = s.state === "Reading" ? "read" : writing ? kind ?? "write" : null;
    // Before the first reply, the speed the records give this mode (figures.js), in place of a figure of this session's.
    const expect = !rate && !c.requests && !(inReply > 0) && F.MODES[mode]?.tps;
    const b = text => el("b", { class: "num" }, text);
    const stat = (value, words) => el("div", { class: "stat" }, el("b", { class: "num" }, value), el("span", {}, words));
    // What runs, a section of its own: the mode's tag beside its heading, the model and its file on a line, then pills:
    // the effort, the drafting head and pictures (a green dot on, a grey one off) and a LoRA adapter, which in the file's
    // line could break the model's name (the context window has its own section). The model is the catalog's name of the
    // family, or the log's name without the file's type.
    const start = F.startOf(st.app, mode);
    const model = start?.model ?? (words[0] ?? "Starting").replace(/\s*\((?:IQ4_NL|Q8_0|MXFP4|Q4_K_M)\)$/, "");
    const modeName = start?.mode ?? F.MODES[mode]?.name ?? mode ?? (c.exact ? "Exact" : s.ready ? "Never waits" : "");
    const file = quant, drafts = head.replace(/^on, /, ""), drafting = !!head && head !== "off"; // a head writes ahead, or will once it is loaded
    const pill = (words, on, title) => el("span", { class: "run-pill" + (on === false ? " off" : ""), title }, on != null && el("i", { "aria-hidden": "true" }), words);
    const pills = [st.effort && pill(`${st.effort} effort`), drafts && pill(drafts === "off" ? "head" : `head ${drafts}`, drafts !== "off", `The drafting head: ${drafts}`),
        s.ready && pill("vision", !!s.sees, `Pictures: ${s.sees ? "seen" : "off"}`), c.lora && pill(`LoRA ${c.lora}`)].filter(Boolean);
    // Drawn once the person no longer scrolls the bar, presses in it or has text selected in it (ui/hold.js).
    whenFree(side, () => fill(engineBox,
        // Now: the state, the speed big, the graphs of the last requests' writing and reading, each with its last value.
        el("section", { class: "panel now" }, state,
            // The speed big, with the tokens of the reply it is about at the line's end.
            el("div", { class: "speed" }, el("span", { class: "big num" }, rate ? (reading ? number(rate) : rate.toFixed(1)) : "–"),
                el("span", { class: "muted" }, writing ? `tok/s, ${doing}` : reading ? "tok/s, reading" : rate ? "tok/s, last reply" : "tok/s"),
                inReply > 0 && !reading && el("span", { class: "speed-count" }, b(number(inReply)), " tokens")),
            // From the load on, before any figure, so that the panel keeps its shape when the first comes.
            speedGraphs(lines, { name: "side" }), speedTable(c, now),
            expect && el("p", { class: "faint" }, `No reply yet; this mode: ${expect}`),
            // The head's and the session's counts in a row, each figure over its words.
            el("div", { class: "stats" },
                (c.pass?.perPass || drafting) && stat(c.pass?.perPass ? c.pass.perPass.toFixed(1) : "–", "tokens a pass"),
                (c.pass?.kept != null || drafting) && stat(c.pass?.kept != null ? pct(c.pass.kept) : "–", "drafts kept"),
                stat(number(c.requests ?? 0), c.requests === 1 ? "request" : "requests"),
                stat(k(c.written ?? 0), "written"))),
        section("Model", modeName && el("span", { class: "run-mode", title: mode || null }, modeName),
            el("div", { class: "run-head" }, el("b", { class: "run-model" }, model), file && el("span", { class: "run-file" }, file)),
            pills.length > 0 && el("div", { class: "run-pills" }, pills)),
        s.room && meter(s.used ?? 0, s.room),
        (held || hw || tiers || parts.length > 0) && section("Hardware", hw ? "Windows' counts" : held ? memorySource(held) : null, el("div", { class: "hwc" },
            (held || hw) && hardwareTiles(held, hw),
            // Where the last replies' picks came from: the bar on a line, the shares under it, each after a dot of its colour.
            tiers && el("div", { class: "picks", title: `Where the experts the last replies picked were: VRAM ${tiers[0]}%, RAM ${tiers[1]}%, the drive ${tiers[2]}%${c.stood != null ? `; stood in for ${c.stood.toFixed(1)}% of the picks` : ""}` },
                el("div", { class: "hw-line" }, el("b", {}, "Picks"), bar([["vram", tiers[0] / 100], ["ram", tiers[1] / 100], ["ssd", tiers[2] / 100]], `Picks: VRAM ${tiers[0]}%, RAM ${tiers[1]}%, the drive ${tiers[2]}%`)),
                el("div", { class: "picks-words" }, [["vram", "VRAM", tiers[0]], ["ram", "RAM", tiers[1]], ["ssd", "drive", tiers[2]]].map(([cls, name, share]) =>
                    el("span", {}, el("i", { class: "key " + cls, "aria-hidden": "true" }), `${name} ${share}%`)), c.stood != null && el("span", {}, `stood in ${c.stood.toFixed(1)}%`))),
            // This PC in one faint line, each part's whole words in its hover text.
            pcLine && el("p", { class: "pc-line", title: parts.map(p => `${p.name}: ${p.text}`).join("\n") }, pcLine))),
        s.note && el("p", { class: "notice bad" }, el("b", {}, "The log says: "), el("span", { class: "said-words" }, s.note))));
}
redraw.side = drawSide; // the screens' router folds the bar away at once when a screen is shown
