// The left bar: the mark, the name and this copy's version on top, then a new conversation, a search through their
// titles, and the conversations by day. The app's places, and Claude Code on the same engine, are in the top bar
// (top.js). While the preview pane is open, or the top bar's fold holds it folded (over the chat and every screen
// alike), the bar folds to the mark and New chat's sign, with a button at its foot that brings the whole bar back over
// the pane, the chat or the screen (styles/pane.css).
import { el, fill, mark, sign } from "./dom.js";
import { page, post, redraw } from "./page.js";

/** Before another conversation is shown: an edit in the preview pane that is not saved is saved or dropped first. */
const mayLeave = async () => (await redraw.mayLeave?.()) ?? true;
let query = "";
const search = el("input", { type: "search", placeholder: "Search chats", "aria-label": "Search the conversations by their titles", oninput: e => { query = e.target.value.trim().toLowerCase(); drawRail(); } });
const newChat = el("button", { type: "button", class: "btn primary new", title: "New chat", onclick: async () => {
    if (!(await mayLeave())) return;
    document.body.classList.remove("show-rail");
    post("/api/new").then(() => { redraw.go(""); redraw.focus(); });
} }, sign("plus", 15), el("span", { class: "new-words" }, "New chat"));
const list = el("nav", { class: "chats", "aria-label": "Conversations" });
const version = el("span", { class: "brand-version" });
const brand = el("div", { class: "brand" }, mark(20), el("span", { class: "brand-name" }, "Keyhole"), version);
const unfold = el("button", { type: "button", class: "icon-btn unfold", "aria-label": "Show or hide the conversations", title: "Show or hide the conversations",
    onclick: () => document.body.classList.toggle("show-rail") }, sign("right", 16));
export const rail = el("aside", { class: "rail" }, brand, newChat, el("label", { class: "search" }, sign("search", 14), search), list, unfold);

const DAY = 864e5;
function group(time) {
    const today = new Date().setHours(0, 0, 0, 0);
    return time >= today ? "Today" : time >= today - DAY ? "Yesterday" : time >= today - 7 * DAY ? "This week" : "Earlier";
}
// What a row says of its time is what its group's name does not: the hour of today's and yesterday's, the week's day, else the date.
const HOUR = { hour: "numeric", minute: "2-digit" }, WHEN = { Today: HOUR, Yesterday: HOUR, "This week": { weekday: "short" }, Earlier: { day: "numeric", month: "short" } };
const when = time => new Date(time).toLocaleString([], WHEN[group(time)]);
/** A row's hover text: the whole title, the row showing what fits of it; the whole date and time; and the folder. */
const about = c => [c.title || "Untitled", new Date(c.updated).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }), c.folder].filter(Boolean).join("\n");

/** A conversation's row: open it, or delete it (a second click within 3 s). */
function row(c) {
    const st = page.state, here = c.id === st.chat.id;
    return el("div", { class: "chat" + (here ? " here" : "") },
        el("button", { type: "button", class: "open", disabled: st.busy && !here, title: about(c),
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

// What the bar was last drawn from. The host's events come many times a second while the engine works; the bar is
// built again only when what it shows has changed, so that a row that has the focus, a click on its way, or a
// "Delete?" that waits for its second click is not taken away under the person.
let drawnFor = "";
export function drawRail() {
    const st = page.state;
    const key = JSON.stringify([st.busy, st.chat.id, st.chats, query, new Date().toDateString(), st.version]);
    if (key === drawnFor) return;
    drawnFor = key;
    [version.textContent, version.title] = [st.version ?? "", st.version ? `Keyhole ${st.version}` : ""];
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
}
