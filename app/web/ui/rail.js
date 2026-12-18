// The left bar: the app's places on top (the chat, the engine and its start, the models and their files, the settings), then a
// new conversation, a search through their titles, and the conversations by day. Claude Code on the same engine is
// an action, in the top bar (top.js). While the preview pane is open, or the top bar's fold holds it folded (over the
// chat and every screen alike), the bar folds to the places' signs and New chat, with a button at its foot that brings
// the whole bar back over the pane, the chat or the screen (styles/pane.css).
import { el, fill, sign } from "./dom.js";
import { page, post, redraw } from "./page.js";

/** Before another conversation is shown: an edit in the preview pane that is not saved is saved or dropped first. */
const mayLeave = async () => (await redraw.mayLeave?.()) ?? true;
let query = "";
const search = el("input", { type: "search", placeholder: "Search chats", "aria-label": "Search the conversations by their titles", oninput: e => { query = e.target.value.trim().toLowerCase(); drawRail(); } });
const newChat = el("button", { type: "button", class: "btn new", title: "New chat", onclick: async () => {
    if (!(await mayLeave())) return;
    document.body.classList.remove("show-rail");
    post("/api/new").then(() => { redraw.go(""); redraw.focus(); });
} }, sign("plus", 15), el("span", { class: "new-words" }, "New chat"));
const list = el("nav", { class: "chats", "aria-label": "Conversations" });
const places = el("nav", { class: "places", "aria-label": "Places" });
const unfold = el("button", { type: "button", class: "icon-btn unfold", "aria-label": "Show or hide the conversations", title: "Show or hide the conversations",
    onclick: () => document.body.classList.toggle("show-rail") }, sign("right", 16));
export const rail = el("aside", { class: "rail" }, places, newChat, el("label", { class: "search" }, sign("search", 14), search), list, unfold);

const DAY = 864e5;
const when = time => (new Date(time).toDateString() === new Date().toDateString()
    ? new Date(time).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : new Date(time).toLocaleDateString([], { day: "numeric", month: "short" }));
function group(time) {
    const today = new Date().setHours(0, 0, 0, 0);
    return time >= today ? "Today" : time >= today - DAY ? "Yesterday" : time >= today - 7 * DAY ? "This week" : "Earlier";
}

/** A conversation's row: open it, or delete it (a second click within 3 s). */
function row(c) {
    const st = page.state, here = c.id === st.chat.id;
    return el("div", { class: "chat" + (here ? " here" : "") },
        el("button", { type: "button", class: "open", disabled: st.busy && !here, title: c.folder,
            onclick: async () => {
                if (!here && !(await mayLeave())) return;
                document.body.classList.remove("show-rail");
                redraw.go("");
                if (here) return;
                const answer = await post("/api/open", { id: c.id });
                if (answer.status !== 200) { page.hint = `Not opened: ${answer.error}.`; redraw.composer(); }
            } }, el("span", { class: "title" }, c.title || "Untitled"), el("span", { class: "when" }, when(c.updated))),
        el("button", { type: "button", class: "drop", title: "Delete this conversation", "aria-label": `Delete the conversation “${c.title}”`, disabled: st.busy && here,
            onclick: e => (e.target.dataset.sure ? post("/api/delete", { id: c.id })
                : ((e.target.dataset.sure = "1"), (e.target.textContent = "Delete?"), setTimeout(() => { delete e.target.dataset.sure; e.target.textContent = "×"; }, 3000))) }, "×"));
}

/** A place of the app's, by its screen's name ("" the chat): its word, and the engine's lamp beside the engine's. Its sign
 *  shows where the bar is folded, and its word is then for a screen reader alone. */
function place(name, words, { lamp, title, icon } = {}) {
    const here = redraw.shown?.() === name;
    return el("button", { type: "button", class: "place", "aria-current": here ? "page" : null, title, onclick: () => { document.body.classList.remove("show-rail"); redraw.go(name); } },
        el("span", { class: "place-sign", "aria-hidden": "true" }, sign(icon, 18)), el("span", { class: "place-name" }, words), lamp && el("span", { class: "lamp " + lamp, "aria-hidden": "true" }));
}

// What the bar was last drawn from. The host's events come many times a second while the engine works; the bar is
// built again only when what it shows has changed, so that a row that has the focus, a click on its way, or a
// "Delete?" that waits for its second click is not taken away under the person.
let drawnFor = "";
export function drawRail() {
    const st = page.state, app = st.app;
    const key = JSON.stringify([st.busy, st.chat.id, st.chats, query, redraw.shown?.(), new Date().toDateString(), app && [app.phase, app.stale]]);
    if (key === drawnFor) return;
    drawnFor = key;
    newChat.disabled = st.busy;
    const shown = st.chats.filter(c => !query || (c.title || "Untitled").toLowerCase().includes(query));
    const groups = [];
    for (const c of shown) {
        const g = group(c.updated);
        if (groups.at(-1)?.[0] !== g) groups.push([g, []]);
        groups.at(-1)[1].push(c);
    }
    fill(list, groups.map(([g, chats]) => [el("h2", {}, g), chats.map(row)]),
        !shown.length && el("p", { class: "none" }, query ? "No conversation's title has these words." : "No conversations yet."));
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
        place("models", "Models", { title: "Models and downloads", icon: "models" }),
        place("settings", "Settings", { title: "Every setting, with a filter (Ctrl+F)", icon: "settings" }));
}
