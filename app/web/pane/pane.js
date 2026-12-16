// The preview pane: the files of the conversation's folder beside the chat. It opens from a write's or an edit's row in the
// chat ("Open") and from the side bar's Files list; a divider shares the width with the chat and remembers it; while the
// pane is open, the left bar folds to its signs and the engine's panel to a strip (styles/pane.css). On top, the files
// opened, a tab each (the arrow keys go from one to the next, Delete closes one); under them how the file is shown:
// Preview (pane/preview.js, for a page, Markdown, SVG or a picture), Code (pane/code.js) or Changes (pane/changes.js). Esc
// closes the pane, or first ends what is under way in it (a question, an edit). It follows the host's events: a file the
// conversation changes is read again, one the model is writing is shown as it comes, a page is loaded again when a file of
// the folder changes, and a file the model shows (its tool Show) opens here. Nothing here takes the focus by itself: only
// the person's own click or key moves it into the pane.
import { partial } from "../text.js";
import { el, fill, sign } from "../ui/dom.js";
import { page, post, redraw } from "../ui/page.js";
import { checkEdit, drawCode, editing, growCode, leaveCode } from "./code.js";
import { drawChanges } from "./changes.js";
import { baseOf, keyOf, kindOf, previewOf, relative } from "./paths.js";
import { drawPreview, reload } from "./preview.js";

const stored = (key, value) => { try { if (value === undefined) return localStorage.getItem(key); localStorage.setItem(key, value); } catch {} return null; };
/** How a file may be shown: Preview where it has one, its text, its changes. A reply's code block: as it is, and its text.
 *  A server's page: as it is. */
const viewsOf = tab => (tab.server ? [["preview", "Preview"]] : tab.snippet ? [["preview", "Preview"], ["code", "Code"]] : [...(previewOf(tab.path) ? [["preview", "Preview"]] : []), ["code", "Code"], ["changes", "Changes"]]);
const VIEW = view => ({ preview: "as it is", code: "its text", changes: "its changes" })[view];

const tabs = []; // the files open: { path, key, view, change, file, history, live, edit, dot, sig }; a reply's code block (`snippet`) or a server's page (`server`) too
let at = -1, open = false, opener = null, chat = null;
const active = () => tabs[at];

// The parts.
const files = el("div", { class: "pane-files", role: "tablist", "aria-label": "Files open in the pane" });
const reveal = el("button", { type: "button", class: "icon-btn", "aria-label": "Show the file in its folder", title: "Show the file in its folder, in Explorer",
    onclick: () => active() && post("/api/reveal", { path: active().path }).then(a => a.status !== 200 && say(`Not shown: ${a.error}.`)) }, sign("reveal", 16));
const shut = el("button", { type: "button", class: "icon-btn", "aria-label": "Close the pane", title: "Close (Esc)", onclick: () => close() }, sign("close", 16));
const views = el("div", { class: "pane-views", role: "tablist", "aria-label": "How to show the file" });
const status = el("span", { class: "pane-status" }), tools = el("span", { class: "pane-tools" }), flash = el("span", { class: "pane-flash", role: "status" });
const askSlot = el("div", { class: "pane-ask-slot", hidden: true });
const body = el("div", { class: "pane-body", role: "tabpanel", id: "pane-body" });
const foot = el("div", { class: "pane-foot" });
const parts = { status, tools, body, foot, ask: askSlot };
export const pane = el("section", { class: "pane", "aria-label": "Files beside the chat" },
    el("div", { class: "pane-head" }, files, el("span", { class: "grow" }), reveal, shut),
    el("div", { class: "pane-bar" }, views, status, el("span", { class: "grow" }), flash, tools), askSlot, body, foot);
export const divider = el("div", { class: "pane-divider", role: "separator", tabIndex: 0, "aria-orientation": "vertical", "aria-valuemin": "0", "aria-valuemax": "100",
    "aria-label": "The width of the chat and the pane: drag it, or use the arrow keys", title: "Drag to share the width; a double click puts it back" }, el("span"));

/** A word on the bar for a moment, which a screen reader says too: what a copy, a save or an undo did. It belongs to the
 *  file and the view it was said in, and goes as soon as another is shown. */
let quiet = 0, saidFor = "";
function say(words) {
    flash.textContent = words;
    saidFor = body.dataset.shown ?? "";
    clearTimeout(quiet);
    quiet = setTimeout(() => (flash.textContent = ""), 3000);
}
/** What the views ask of the pane. */
const ctx = {
    redraw: () => drawView(),
    say,
    reload: tab => load(tab),
    reveal: rel => post("/api/reveal", { path: rel }).then(a => a.status !== 200 && say(`Not shown: ${a.error}.`)),
    openServer: (server, how) => openServer(server, how),
    closeTab: tab => { const i = tabs.indexOf(tab); if (i >= 0) closeTab(i); },
    here: () => page.state.files?.here !== false,
    modelSince: (tab, since) => !!page.state.files?.changed.some(f => keyOf(f.path) === tab.key && f.by === "model" && f.at > since),
    focusView: () => body.querySelector("textarea, .code-view, .diff-scroll, button")?.focus({ preventScroll: true }),
};

/** The Files list's entry of a file, if the conversation changed it. */
const entry = tab => page.state.files?.changed.find(f => keyOf(f.path) === tab.key);
const signature = tab => { const f = entry(tab); return f ? `${f.at}|${f.count}|${f.undone}|${f.gone}` : ""; };
/** The view a file opens in, when none is asked for: its preview where it has one; else its changes where its last change
 *  was an edit; else its text. */
const viewFor = rel => {
    if (previewOf(rel)) return "preview";
    const f = page.state.files?.changed.find(x => keyOf(x.path) === keyOf(rel));
    return f && !f.undone && (f.what === "Edit" || f.by === "you") ? "changes" : "code";
};

/** Reads the file's text (for Code, and for a preview the pane draws itself), or its changes, for the view it is shown in
 *  (both where `all`). */
async function load(tab, all = false) {
    tab.sig = signature(tab);
    if (tab.snippet || tab.server) return; // a reply's code block: its text came with it, and it has no changes; a server's page has neither
    const jobs = [];
    if (all || tab.view === "code" || (tab.view === "preview" && previewOf(tab.path) !== "page")) jobs.push(post("/api/file", { path: tab.path }).then(f => {
        const fresh = f.status === 200 ? f : { error: f.error };
        if (tab.edit) checkEdit(tab, fresh, ctx); else tab.file = fresh;
    }));
    if (all || tab.view === "changes") jobs.push(post("/api/changes", { path: tab.path }).then(h => { tab.history = h.status === 200 ? h : { changes: [], error: h.error }; }));
    await Promise.all(jobs);
}

/** The files' tabs. The one shown is in the order of the Tab key; the arrow keys go to the others. */
function drawFiles() {
    const names = tabs.map(t => baseOf(t.path)), had = files.contains(document.activeElement);
    fill(files, tabs.map((tab, i) => {
        const label = names.filter(n => n === names[i]).length > 1 ? tab.path : names[i], here = i === at;
        return el("span", { class: "pane-file" + (here ? " here" : "") },
            el("button", { type: "button", role: "tab", class: "pane-file-tab", "aria-selected": String(here), "aria-controls": "pane-body", tabIndex: here ? 0 : -1, title: `${tab.path} (Delete closes it)`,
                "aria-keyshortcuts": "Delete", "data-file": tab.path, onclick: () => show(i, true), onkeydown: e => keys(e, i) },
                tab.live ? el("span", { class: "spinner", "aria-label": "being written" }) : el("span", { class: "kind kind-" + (tab.server ? "file" : kindOf(tab.path).kind), "aria-hidden": "true" }, sign(tab.server ? "server" : "file", 13)),
                el("span", { class: "pane-file-name" }, label), tab.dot && el("span", { class: "dot-changed", title: "Changed since you looked", "aria-label": "changed since you looked" })),
            el("button", { type: "button", class: "pane-file-close", tabIndex: -1, "aria-label": `Close ${tab.path}`, title: `Close ${tab.path}`, onclick: () => closeTab(i) }, sign("close", 12)));
    }));
    if (had) files.querySelector("[aria-selected=true]")?.focus();
}
/** The arrow keys, Home and End over the files' tabs; Delete closes one. */
function keys(e, i) {
    const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
    if (to !== undefined) { e.preventDefault(); show((to + tabs.length) % tabs.length, true); }
    else if (e.key === "Delete") { e.preventDefault(); closeTab(i); }
}
/** How the file is shown: Preview (where it has one), Code, Changes (with how many there are). */
function drawViews() {
    const tab = active(), count = entry(tab)?.count ?? 0, had = views.contains(document.activeElement), all = viewsOf(tab);
    if (!all.some(([view]) => view === tab.view)) tab.view = "code";
    fill(views, all.map(([view, words], i) => el("button", { type: "button", role: "tab", id: `pane-view-${view}`, class: "pane-view", "aria-selected": String(tab.view === view), "aria-controls": "pane-body", tabIndex: tab.view === view ? 0 : -1,
        "data-view": view, onclick: () => switchView(view, true), onkeydown: e => {
            const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: all.length - 1 }[e.key];
            if (to !== undefined) { e.preventDefault(); switchView(all[(to + all.length) % all.length][0], true); }
        } }, words, view === "changes" && count > 0 && el("span", { class: "num view-count" }, String(count)))));
    views.setAttribute("aria-label", `How to show ${tab.path}`);
    if (had) views.querySelector("[aria-selected=true]")?.focus();
}
/** The view of the file shown, its place in it kept where the same view is drawn again. A word on the bar about another
 *  file or view goes. */
function drawView() {
    const tab = active();
    if (!tab) return;
    const scroller = body.querySelector(".code-view, .diff-scroll, .preview-scroll"), kept = body.dataset.shown === `${tab.key}|${tab.view}` && scroller ? scroller.scrollTop : null;
    body.dataset.shown = `${tab.key}|${tab.view}`;
    if (saidFor !== body.dataset.shown) flash.textContent = "";
    body.setAttribute("aria-labelledby", `pane-view-${tab.view}`);
    if (tab.view === "preview") drawPreview(tab, parts, ctx); else if (tab.view === "code") drawCode(tab, parts, ctx); else drawChanges(tab, parts, ctx);
    const now = body.querySelector(".code-view, .diff-scroll, .preview-scroll");
    if (kept != null && now && !(tab.live && tab.follow !== false)) now.scrollTop = kept;
    pane.setAttribute("aria-label", `${tab.path}: ${VIEW(tab.view)}`);
}
function draw() {
    drawFiles();
    drawViews();
    drawView();
    reveal.disabled = !!(active()?.snippet || active()?.server); // a reply's code block and a server's page are in no folder
    marks();
}

/** Shows the file of tab `i`, after the person has left an edit of another (saved or dropped). */
async function show(i, focus) {
    if (i === at) { if (focus) files.querySelector("[aria-selected=true]")?.focus(); return; }
    if (!(await leave())) return;
    at = i;
    const tab = active();
    tab.dot = false;
    draw();
    if (focus) files.querySelector("[aria-selected=true]")?.focus();
    if (!tab.file || !tab.history || tab.sig !== signature(tab)) { await load(tab); if (active() === tab) drawView(); }
}
async function switchView(view, focus) {
    const tab = active();
    if (!tab || tab.view === view) return;
    if (!(await leave())) return;
    tab.view = view;
    drawViews();
    if (focus) views.querySelector("[aria-selected=true]")?.focus();
    if ((view !== "changes" && !tab.file) || (view === "changes" && !tab.history) || tab.sig !== signature(tab)) { drawView(); await load(tab); }
    if (active() === tab) drawView();
}
/** Before the file shown is left: an edit with changes not saved is saved or dropped first, as the person says. */
const leave = () => leaveCode(active(), parts, ctx);

/** Opens a file of the folder by its path there, in `view` ("preview", "code", "changes"; else the one that suits it), with
 *  the change `change` chosen in Changes. `focus`: the person opened it, so the focus goes to its tab. */
export async function openFile(rel, { view, change, focus = true } = {}) {
    if (!rel) return;
    if (view === "preview" && !previewOf(rel)) view = "code";
    const key = keyOf(rel);
    let i = tabs.findIndex(t => t.key === key);
    if (i !== at && !(await leave())) return;
    if (i < 0) { tabs.push({ path: rel, key, view: view ?? viewFor(rel) }); i = tabs.length - 1; }
    return bring(i, { view, change, focus });
}

/** A reply's code block of HTML, SVG or Markdown (`kind` "html", "svg", "md") in a tab of its own, as it is: a page or a
 *  picture from the preview's server, in the same sandbox as the folder's pages; Markdown drawn here. The same block again
 *  is the same tab. */
let replies = 0;
export async function openSnippet(text, kind) {
    const id = `${kind}\n${text}`;
    let i = tabs.findIndex(t => t.snippet?.id === id);
    if (i !== at && !(await leave())) return;
    if (i < 0) {
        let url = "";
        if (kind !== "md") {
            const answer = await post("/api/snippet", { text, kind });
            if (answer.status !== 200) { page.hint = `Not shown: ${answer.error}.`; return redraw.composer?.(); }
            url = answer.address;
        }
        const n = ++replies;
        tabs.push({ path: `Reply ${n}.${kind}`, key: `snippet:${n}`, view: "preview", sig: "", snippet: { id, url, kind }, file: { text, size: new TextEncoder().encode(text).length }, history: { changes: [] } });
        i = tabs.length - 1;
    }
    return bring(i, { view: "preview", focus: true });
}

/** What a server's tab holds of it (`server`: its port and what is known of its program; `path`: the page asked for
 *  there, from the site's root, where the model showed one), or null for no port; and a tab for it. */
function serverFacts(server) {
    const port = Math.trunc(Number(server?.port)), where = String(server?.path ?? "");
    if (!(port >= 1 && port <= 65535)) return null;
    return { port, pid: server.pid ?? 0, name: String(server.name ?? ""), cmd: String(server.cmd ?? ""), url: `http://localhost:${port}${where.startsWith("/") ? where : "/"}`, started: !!server.started };
}
const serverTab = facts => ({ path: `localhost:${facts.port}`, key: `server:${facts.port}`, view: "preview", sig: "", server: facts, file: {}, history: { changes: [] } });
/** A server's tab that is there, told of its server again: what is known of its program now (a port named by hand says
 *  nothing of it), and the page to show there, where one was asked for (`paged`: its frame is made again for another
 *  page); else the page it shows stays. */
function again(tab, facts, paged) {
    const url = paged ? facts.url : tab.server.url;
    if (url !== tab.server.url) tab.pv = null;
    tab.server = facts.pid ? { ...facts, url, started: facts.started || tab.server.started } : { ...tab.server, url };
}

/** A page of a server on this PC (`server`: { port, pid, name, cmd, url, started } from the host's /api/servers or its
 *  start of a dev server, or a port the person named) in a tab of its own, as the server serves it: a build tool's dev
 *  server runs the page's sources, which the folder's own server gives as they are. The same port again is the same tab.
 *  `focus`: the person asked for it, so the focus goes to its tab; shown by itself (preview.js), it takes none. */
export async function openServer(server, { focus = true } = {}) {
    const facts = serverFacts(server);
    if (!facts) return;
    let i = tabs.findIndex(t => t.key === `server:${facts.port}`);
    if (i !== at && !(await leave())) return;
    if (i < 0) { tabs.push(serverTab(facts)); i = tabs.length - 1; }
    else again(tabs[i], facts, server.path !== undefined);
    return bring(i, { view: "preview", focus });
}

/** Shows tab `i` in `view`, with the change `change` chosen; `focus`: on its tab. */
async function bring(i, { view, change, focus }) {
    const tab = tabs[i];
    if (view && view !== tab.view) { if (i === at && !(await leave())) return; tab.view = view; }
    if (change) tab.change = change;
    if (!open) opener = document.activeElement;
    [at, open, tab.dot] = [i, true, false];
    layout();
    live();
    draw();
    if (focus) files.querySelector("[aria-selected=true]")?.focus({ preventScroll: true });
    await load(tab, true);
    if (active() === tab) { drawViews(); drawView(); }
}

/** Closes one file's tab; the last one closes the pane. */
async function closeTab(i) {
    if (i === at && !(await leave())) return;
    if (tabs.length === 1) return close(true);
    tabs.splice(i, 1);
    at = i < at ? at - 1 : Math.min(at, tabs.length - 1);
    draw();
    files.querySelector("[aria-selected=true]")?.focus();
    const tab = active();
    if (!tab.file || tab.sig !== signature(tab)) { await load(tab, true); if (active() === tab) drawView(); }
}
/** Closes the pane, after an edit not saved is saved or dropped (`sure`: without asking). The focus goes back where the
 *  pane was opened from, or to the message box. */
export async function close(sure = false) {
    if (!open) return true;
    if (!sure && !(await leave())) return false;
    const inside = pane.contains(document.activeElement);
    tabs.length = 0;
    [at, open] = [-1, false];
    askSlot.answer?.(askSlot.safe);
    // What was shown goes with the pane: a page left in a hidden frame would run on (its scripts, its WebGL, its loads).
    fill(body);
    delete body.dataset.shown;
    layout();
    marks();
    if (inside || document.activeElement === document.body) {
        if (opener?.isConnected && !pane.contains(opener) && opener !== document.body) opener.focus({ preventScroll: true });
        else redraw.focus?.();
    }
    return true;
}
export const isOpen = () => open;
/** The key of the file shown, "" with the pane closed: the Files list and the chat's rows mark it. */
export const shownKey = () => (open ? active()?.key ?? "" : "");

/** The chat's write and edit rows say "Shown" where theirs is the file shown, else "Open". */
function marks() {
    const key = shownKey();
    for (const b of document.querySelectorAll(".open-file")) {
        const on = !!key && keyOf(b.dataset.file) === key;
        b.textContent = on ? "Shown" : "Open";
        if (on) b.setAttribute("aria-current", "true"); else b.removeAttribute("aria-current");
    }
    redraw.side?.();
}
redraw.marks = marks;

// The width: the pane's own, between its least and what leaves the chat its least, kept for the next time.
const LEAST = 420, CHAT = 360, ICONS = 56, BAR = 9, STRIP = 48;
const narrow = matchMedia("(max-width: 1100px)");
let width = Number(stored("keyhole.pane.width")) || 0;
function fit() {
    const frame = pane.parentElement;
    if (!frame || !open) return;
    const room = frame.clientWidth - ICONS - BAR - (narrow.matches ? 0 : STRIP), most = Math.max(LEAST, room - CHAT);
    const w = Math.round(Math.min(most, Math.max(LEAST, width || room * 0.57)));
    frame.style.setProperty("--pane-w", w + "px");
    divider.setAttribute("aria-valuenow", String(Math.round((100 * (room - w)) / Math.max(1, room))));
    divider.setAttribute("aria-valuetext", `the chat ${Math.round((100 * (room - w)) / Math.max(1, room))}% of the width`);
}
function layout() {
    document.body.classList.toggle("pane-open", open);
    if (!open) document.body.classList.remove("show-side", "show-rail"); // the bars brought over the pane go with it
    fit();
    redraw.top?.(); // the top bar's fold waits while the pane folds the bars
}
new ResizeObserver(() => fit()).observe(document.documentElement);
divider.addEventListener("pointerdown", e => {
    if (e.button !== 0) return;
    e.preventDefault();
    divider.setPointerCapture(e.pointerId);
    divider.classList.add("dragging");
    const right = pane.getBoundingClientRect().right;
    const move = ev => { width = right - ev.clientX - BAR / 2; fit(); };
    // The drag ends when the divider loses the pointer: at its release or a cancel, or when the capture goes otherwise
    // (a release the page never hears would leave the whole page with the divider's cursor).
    const up = () => {
        divider.classList.remove("dragging");
        divider.removeEventListener("pointermove", move);
        width = pane.getBoundingClientRect().width;
        stored("keyhole.pane.width", String(Math.round(width)));
    };
    divider.addEventListener("pointermove", move);
    divider.addEventListener("lostpointercapture", up, { once: true });
});
divider.addEventListener("dblclick", () => { width = 0; stored("keyhole.pane.width", "0"); fit(); });
divider.addEventListener("keydown", e => {
    const now = pane.getBoundingClientRect().width, to = { ArrowLeft: now + 32, ArrowRight: now - 32, Home: 1e5, End: 0 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    width = to;
    fit();
    width = Math.round(pane.getBoundingClientRect().width);
    stored("keyhole.pane.width", String(width));
});

/** The Write the model is writing now, if it is to a file open here: its text so far, shown as it comes, and kept while
 *  the call waits for the person's answer or runs, until the file is written. */
export function live() {
    if (!open) return;
    const st = page.state, item = st.chat.items.findLast(i => i.t === "tool" && i.name === "Write" && ["writing", "waiting", "asking", "running"].includes(i.state));
    const a = item ? item.input ?? partial(item.json ?? "") : {}, key = item ? keyOf(relative(a.file_path ?? a.path ?? "", st.folder)) : "";
    let shift = false;
    for (const tab of tabs) {
        const was = !!tab.live;
        tab.live = key && tab.key === key ? { content: String(a.content ?? ""), append: a.mode === "append", state: item.state } : null;
        if (was !== !!tab.live) shift = true;
        if (tab.live && !was) tab.follow = true;
        if (!tab.live && was && tab === active()) load(tab, true).then(() => active() === tab && !tab.live && (drawViews(), drawView())); // written: the file as it is now
    }
    if (shift) { drawFiles(); if (active()?.view === "code") drawView(); }
    else if (active()?.live && active().view === "code" && !editing(active())) growCode(active(), parts);
}

/** The host's events: a file of the conversation changed (read again where it is shown; marked on its tab where it is
 *  not), files of the folder changed (a page shown is loaded again), the model showed a file (its tool Show), a call
 *  ended (a command may have changed the file shown), another conversation (the pane closes). */
export function heard(e) {
    const st = page.state;
    if (e.type === "state") {
        if (chat !== null && st.chat.id !== chat) close(true);
        chat = st.chat.id;
        if (open) refresh();
        return marks();
    }
    if (e.type === "show") return shownByModel(e.show ?? {});
    if (!open) return;
    if (e.type === "files") refresh();
    else if (e.type === "changed") changedFiles(e.changed ?? {});
    else if (e.type === "network") { const tab = active(); if (tab?.view === "preview" && tab.pv && !tab.server) reload(tab, []); } // the page again, with its network as it is now
    else if (e.type === "patch" && ["done", "error"].includes(e.patch?.state)) { const tab = active(); if (tab && tab.view === "code" && !tab.live) load(tab).then(() => active() === tab && !tab.edit && drawView()); }
    else if (e.type === "busy") { const undo = foot.querySelector("[data-name=undo-change]"); if (undo) undo.disabled = st.busy; }
}
/** Every open file whose changes moved: read again where it is shown, marked where it is not. */
function refresh() {
    let moved = false;
    for (const tab of tabs) {
        if (tab.sig === signature(tab)) continue;
        moved = true;
        if (tab === active()) load(tab, true).then(() => { if (active() === tab) { drawViews(); drawView(); } });
        else { tab.dot = true; tab.sig = signature(tab); tab.file = tab.history = null; }
    }
    if (moved) drawFiles();
}
/** Files of the folder changed, by whatever changed them (host/watch.mjs): a page shown is loaded again (any file may be
 *  its style or its script); a file shown otherwise is read again where it is among them; one not shown is marked. */
function changedFiles({ files: names = [], many = false }) {
    const keys = new Set(names.map(keyOf)), among = tab => many || keys.has(tab.key);
    let marked = false;
    for (const tab of tabs) {
        if (tab.server) continue; // its server loads its page again itself, if it does that
        if (tab !== active()) {
            if (among(tab)) [tab.dot, tab.file, marked] = [true, null, true];
            continue;
        }
        if (tab.view === "preview" && previewOf(tab.path) === "page") reload(tab, names);
        else if (among(tab) && !tab.live) {
            tab.version = (tab.version ?? 0) + 1; // a picture is fetched anew
            load(tab).then(() => active() === tab && !tab.edit && drawView());
        }
    }
    if (marked) drawFiles();
}
/** A file the model showed (its tool Show): the pane opens on it where it was closed, without the focus; where it shows
 *  another file, the model's gets a tab of its own, marked, and what the person looks at stays. */
function shownByModel({ path: rel, view, server }) {
    if (server) return servedByModel(server);
    if (!rel) return;
    const v = view === "preview" && !previewOf(rel) ? "code" : view, i = tabs.findIndex(t => t.key === keyOf(rel));
    if (!open) return openFile(rel, { view: v, focus: false });
    if (i < 0) { tabs.push({ path: rel, key: keyOf(rel), view: v ?? viewFor(rel), dot: true }); return drawFiles(); }
    if (i !== at) { Object.assign(tabs[i], { view: v ?? tabs[i].view, dot: true }); return drawFiles(); }
    if (v && v !== active().view && !editing(active())) switchView(v, false);
}
/** A page of a server on this PC that the model showed (its tool Show with an address), in the server's tab, as a file is
 *  shown: a closed pane opens on it without taking the focus, and beside another tab it waits, marked. Its frame is made
 *  again each time, at the page asked for: the model shows a built site again once it has built it again, and a server
 *  of built files loads nothing again by itself. */
function servedByModel(server) {
    const facts = serverFacts(server);
    if (!facts) return;
    const i = tabs.findIndex(t => t.key === `server:${facts.port}`);
    if (i >= 0) { again(tabs[i], facts, true); tabs[i].pv = null; }
    if (!open) return openServer(server, { focus: false });
    if (i < 0) { tabs.push({ ...serverTab(facts), dot: true }); return drawFiles(); }
    if (i !== at) { tabs[i].dot = true; return drawFiles(); }
    drawView();
}

// Esc in the pane closes it, once a question or an edit in it has had its own Esc. Outside it, Esc closes the bars
// brought over the pane, or over the chat where the top bar's folds hold them folded, first; then, while no reply is
// written and no screen is shown, the pane.
pane.addEventListener("keydown", e => {
    if (e.key !== "Escape" || e.isComposing || e.defaultPrevented) return;
    e.preventDefault();
    e.stopPropagation(); // a reply goes on: Esc here is the pane's
    close();
});
document.addEventListener("keydown", e => {
    const bars = document.body.classList;
    if (e.key !== "Escape" || e.isComposing || e.defaultPrevented || !(open || bars.contains("fold-rail") || bars.contains("fold-side")) || document.querySelector("dialog[open]")) return;
    if (bars.contains("show-side") || bars.contains("show-rail")) { e.preventDefault(); bars.remove("show-side", "show-rail"); return; }
    if (!open || page.state.busy || redraw.shown?.()) return;
    e.preventDefault();
    close();
});
// A click outside a bar brought over the pane, or over the chat where its fold holds it folded, folds it again.
document.addEventListener("click", e => {
    const bars = document.body.classList;
    if ((open || bars.contains("fold-side")) && bars.contains("show-side") && !e.target.closest?.(".side, .side-strip, .side-toggle")) bars.remove("show-side");
    if ((open || bars.contains("fold-rail")) && bars.contains("show-rail") && !e.target.closest?.(".rail, .menu")) bars.remove("show-rail");
});

/** Whether an edit in the pane has changes not saved: the window asks before it closes (main.js). */
export const unsaved = () => open && editing(active()) && active().edit.input?.value !== active().edit.original;

redraw.open = openFile;
redraw.snippet = openSnippet;
redraw.server = openServer;
redraw.shownFile = shownKey;
redraw.mayLeave = async () => {
    if (!open || !editing(active())) return true;
    if (redraw.shown?.()) redraw.go(""); // a screen covers the pane: the chat comes back, with the question in view
    return leave();
};
