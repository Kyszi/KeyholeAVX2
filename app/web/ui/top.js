// The top bar: the app's places (the chat, the engine and its start, the models and their files, the settings), the
// engine's lamp beside the engine's; what runs (the model, its mode's word, the effort, the context), which opens the
// Engine screen; Claude Code on the same engine, where this PC has it; and the engine's state with its lamp and, while
// it reads a prompt or writes, its speed. At each end, the button that folds that side's bar as the preview pane folds
// it (styles/pane.css): the left bar to its signs, the right one to a strip; each kept for the next time. In a narrow
// window, the buttons that bring back the left bar (the conversations) and the right one (the engine), and the places
// by their signs. Where a newer release of Keyhole is out, a small sign of it beside the places. Once a reply is
// written its speed stays beside the state, quietly, until the next request: with the engine's panel folded it is the
// one place that says it. The mark, the name and this copy's version head the left bar (rail.js).
import { engineState } from "../facts.js";
import * as F from "../figures.js";
import { el, fill, sign } from "./dom.js";
import { page, post, redraw } from "./page.js";

const chip = el("button", { type: "button", class: "running-chip", title: "The engine: what runs, and the choices of its start", onclick: () => redraw.go("engine") });
const claudeWords = el("span", { class: "claude-words" });
const claude = el("button", { type: "button", class: "btn small claude", hidden: true,
    onclick: async () => { const answer = await post("/api/app/claude"); if (answer.status !== 200) { page.hint = `Claude Code was not opened: ${answer.error}.`; redraw.composer(); } } },
    sign("terminal", 14), claudeWords);
// The state is a polite live region: a screen reader says its word as it changes. The speed beside it changes twice a
// second while the engine reads or writes, so it is kept out of what is said (the side bar has it as a figure).
// A newer release of Keyhole (app/host/updates.mjs): a sign of it that leads to its notice on the Start page.
const updateWords = el("span", {});
const update = el("button", { type: "button", class: "update-pill", hidden: true, onclick: () => redraw.go("engine") }, sign("save", 13), updateWords);
const lamp = el("span", { class: "lamp" }), word = el("span", { class: "state" }), rate = el("span", { class: "rate", "aria-hidden": "true" });
const state = el("div", { class: "top-state", role: "status" }, lamp, word, rate);
/** The fold of one side's bar (`bar`: rail, the left; side, the right): body.fold-rail or body.fold-side, kept. */
function folder(bar, icon, words) {
    const cls = "fold-" + bar, key = "keyhole.fold." + bar;
    try { document.body.classList.toggle(cls, localStorage.getItem(key) === "1"); } catch {}
    const button = el("button", { type: "button", class: "icon-btn fold fold-" + (bar === "rail" ? "left" : "right"), onclick: () => {
        const now = !document.body.classList.contains(cls);
        document.body.classList.toggle(cls, now);
        document.body.classList.remove("show-" + bar); // that bar brought over the chat goes with the change
        try { localStorage.setItem(key, now ? "1" : "0"); } catch {}
        drawTop();
    } }, sign(icon));
    return { button, cls, words };
}
const folds = [folder("rail", "rail", "the conversations' bar"), folder("side", "side", "the engine's panel")];
const places = el("nav", { class: "places", "aria-label": "Places" });
export const top = el("header", { class: "top" },
    el("button", { type: "button", class: "icon-btn menu", "aria-label": "Show or hide the conversations", onclick: () => document.body.classList.toggle("show-rail") }, sign("rail")),
    folds[0].button,
    places, update, el("div", { class: "grow" }), chip, claude, state,
    el("button", { type: "button", class: "icon-btn side-toggle", "aria-label": "Show or hide the engine's panel", onclick: () => document.body.classList.toggle("show-side") }, sign("side")),
    folds[1].button);

/** A place of the app's, by its screen's name ("" the chat): its sign and word, and the engine's lamp beside the
 *  engine's. In a narrow window its word is for a screen reader alone. */
function place(name, words, { lamp, title, icon, mark } = {}) {
    const here = redraw.shown?.() === name;
    return el("button", { type: "button", class: "place", "aria-current": here ? "page" : null, title, onclick: () => { document.body.classList.remove("show-rail"); redraw.go(name); } },
        el("span", { class: "place-sign", "aria-hidden": "true" }, sign(icon, 16)), el("span", { class: "place-name" }, words), lamp && el("span", { class: "lamp " + lamp, "aria-hidden": "true" }),
        mark && el("span", { class: "place-job" }, mark));
}

// What the places were last drawn from. The top bar is drawn many times a second while the engine works; the places
// are built again only when the screen shown, the engine's phase or a download's whole percent has changed, so that a
// click on its way is not taken away under the person.
let placesFor = "";
function drawPlaces(app) {
    // A download or check under way marks the Models place with how far it is (figures.js, `jobShare`).
    const job = (app?.models ?? []).find(F.busy), mark = job ? `${job.job.state === "checking" ? "" : "↓ "}${Math.floor(100 * F.jobShare(job))}%` : "";
    const key = JSON.stringify([redraw.shown?.(), app && [app.phase, app.stale], mark]);
    if (key === placesFor) return;
    placesFor = key;
    places.hidden = !app;
    if (!app) return;
    // The engine's place carries its lamp: running, on its way (the rig, a start, a load), stopped by itself, or
    // settings changed since its start (taken at a restart).
    const stale = app.stale && app.phase === "ready";
    const [lamp, word] = stale ? ["wait", "settings changed: a restart takes them"]
        : { ready: ["ready", "running"], loading: ["load", "loading"], starting: ["load", "starting"], waiting: ["load", "waiting for the rig"], ended: ["stop", "stopped by itself"] }[app.phase] ?? [];
    fill(places,
        place("", "Chat", { title: "The conversation", icon: "chat" }),
        place("engine", "Engine", { lamp, title: `The engine, its start and what it does${word ? `: ${word}` : ""}`, icon: "engine" }),
        place("models", "Models", { title: job ? `Models and downloads: ${job.id} ${job.job.state === "checking" ? "being checked" : "downloading"}` : "Models and downloads", icon: "models", mark }),
        place("settings", "Settings", { title: "Every setting, with a filter (Ctrl+F)", icon: "settings" }));
}

const k = n => (n % 1024 ? n.toLocaleString("en-US") : `${n / 1024}k`);

/** What runs, in a few words: the model, the mode's word, the effort and the context, from the app's start or the log. */
export function running(st) {
    const ran = st.app?.ran, c = st.status.counts ?? {};
    const named = F.startOf(st.app, ran?.mode);
    if (ran?.own) return [ran.own.name, "exact", st.effort, k(ran.context)]; // a model of one's own (screens/own.js)
    if (ran) return [named?.file ?? F.MODEL(ran.mode), named?.mode ?? ran.mode, st.effort, k(ran.context)];
    if (st.status.model) return [st.status.model, c.exact ? "exact" : "never waits", st.effort, st.status.room && k(st.status.room)].filter(Boolean);
    return [];
}

export function drawTop() {
    const st = page.state, { what, shape, now } = engineState(st), idle = st.app && ["idle", "ended", "stopping"].includes(st.app.phase);
    drawPlaces(st.app);
    // The folds: each pressed while its bar is folded, over the chat and the screens alike; while the preview pane is
    // open it folds both, and they wait. A screen without the engine's panel (body.no-side) has nothing to fold there.
    const bars = document.body.classList, pane = bars.contains("pane-open") && !bars.contains("on-screen"), noSide = bars.contains("no-side");
    for (const { button, cls, words } of folds) {
        const folded = bars.contains(cls), gone = cls === "fold-side" && noSide;
        button.setAttribute("aria-pressed", String(folded || pane));
        button.disabled = pane || gone;
        button.setAttribute("aria-label", `${folded ? "Unfold" : "Fold"} ${words}`);
        button.title = pane ? "The side bars are folded while the preview pane is open" : gone ? "This screen has no engine's panel to fold" : `${folded ? "Unfold" : "Fold"} ${words}`;
    }
    const words = running(st);
    fill(chip, words.length && !idle ? words.flatMap((w, i) => [i > 0 && el("span", { class: "dot", "aria-hidden": "true" }, "·"), el("span", { class: ["chip-model", "chip-mode"][i] ?? "chip-more" }, w)]) : "No engine running");
    lamp.className = "lamp " + (idle ? (st.app.phase === "ended" ? "stop" : "idle") : shape);
    word.textContent = idle ? (st.app.phase === "ended" ? "Stopped by itself" : st.app.phase === "stopping" ? "Stopping" : "Not running") : what;
    // The speed: of the read or the reply under way, and after a reply the one it was written at, until the next request.
    const live = ["Reading", "Writing"].includes(st.status.state), speed = !idle && (live || st.status.state === "Idle") ? /^[\d.]+/.exec(st.status.speed ?? "")?.[0] : "";
    rate.textContent = speed ? `${speed} tok/s` : "";
    rate.className = "rate " + (!live ? "last" : st.status.state === "Writing" ? "write" : "read");
    state.title = `${word.textContent}${now ? `: ${now}` : speed ? `: the last reply was written at ${speed} tok/s` : ""}`;
    const u = st.app?.update;
    update.hidden = !u;
    if (u) [updateWords.textContent, update.title] = [`${u.version} is out`, `Keyhole ${u.version} is out: what is new, and its download, on the Start page`];
    // Claude Code: a terminal of its own, in the working folder, on this engine, once the engine is ready.
    const found = st.app?.claude ?? {}, ready = st.app?.phase === "ready";
    claude.hidden = !found.found;
    claude.disabled = !ready || st.busy || !!found.open;
    claudeWords.textContent = found.open ? "Claude Code is open" : "Open in Claude Code";
    claude.setAttribute("aria-label", claudeWords.textContent); // its name, also where a narrow window shows its sign alone
    claude.title = found.open ? "Claude Code is open in its terminal" : !ready ? "When the engine is ready" : "Claude Code in a terminal of its own, in the working folder, on this engine";
}
redraw.top = drawTop; // the preview pane and the screens change what the folds can do
