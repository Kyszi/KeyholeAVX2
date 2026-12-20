// Which screen is shown over the chat: none (the chat), the engine (its start, or what it does), the models, or the
// settings. They are the app's, shown when the host owns the engine (node app/main.mjs --app). With no engine running
// and nothing said yet, the engine's screen is the one that opens. Esc goes back to the chat.
import { answered, chosenWord, drawEngine } from "../screens/engine.js";
import { drawModels } from "../screens/models.js";
import { drawSettings } from "../screens/settings.js";
import { el } from "./dom.js";
import { page, redraw } from "./page.js";

export const screen = el("section", { class: "screen", hidden: true, tabIndex: -1 });
let shown = null; // null until the app's state first comes

/** Shows a screen ("" is the chat). */
export function go(name) {
    shown = name;
    drawScreens();
    redraw.rail?.();
    redraw.side?.();
    redraw.top?.(); // the right fold waits where the screen has no engine's panel, which the side bar has just said
    if (name) screen.focus({ preventScroll: true });
    else redraw.focus?.();
}

/** The look the settings name: dark, light, or the system's. */
let looked = "";
function look(which = "dark") {
    if (which === looked) return;
    looked = which;
    if (which === "system") delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = which;
}

export function drawScreens() {
    const st = page.state, app = st.app;
    if (!app) { screen.hidden = true; return; }
    look(app.settings.look);
    const running = ["waiting", "starting", "loading", "ready"].includes(app.phase);
    if (shown === null) { shown = running || st.chat.items.length ? "" : "engine"; redraw.rail?.(); } // the left bar marks where the window opened
    if (answered(app) && shown === "engine") { shown = ""; redraw.rail?.(); redraw.focus?.(); } // started from the engine's screen: the chat, once it answers
    screen.hidden = !shown;
    document.body.classList.toggle("on-screen", !!shown);
    redraw.top?.(); // the pane steps aside for a screen, and the folds it held wait no longer
    if (shown === "engine") drawEngine(screen);
    else if (shown === "models") drawModels(screen);
    else if (shown === "settings") drawSettings(screen, chosenWord());
}
redraw.go = go;
redraw.shown = () => shown ?? "";
redraw.screens = drawScreens;
document.addEventListener("keydown", e => { if (e.key === "Escape" && shown && !page.state.busy && !e.defaultPrevented) { e.preventDefault(); go(""); } });
