// The conversation's column: its head (the title and the folder), the strips over it (a wide folder, another folder,
// a host that is gone), what was said and done, and the empty page before anything is. It follows the end while the
// person is at the end, and stays where they scrolled to otherwise.
import { base, el, fill, mark, sign } from "./dom.js";
import { forget, render, withEnd, writing } from "./items.js";
import { prose } from "./blocks.js";
import { page, redraw } from "./page.js";

// The folder the tools work in, by its name; its whole path in the title, and in the chip itself at a click.
const title = el("h1", {}), strips = el("div", {});
const folder = el("button", { type: "button", class: "folder-chip", onclick: () => { folder.classList.toggle("whole"); drawHead(); } });
export const chatHead = el("div", { class: "chat-head" }, title, folder);
const items = el("div", { class: "column" }), blank = el("div", { class: "column blank" });
export const log = el("div", { class: "log", tabIndex: 0, role: "log", "aria-label": "The conversation" }, items, blank);
export const jump = el("button", { type: "button", class: "jump", hidden: true, onclick: () => { pinned = true; toEnd(); drawJump(); } }, sign("down", 14), "Jump to latest");
export { strips };

// Following the end. The page follows what is written only while the person is at the end: a scroll up that leaves
// the end stops it, coming back to the end (or "Jump to latest") starts it again. A scroll down that stops within two
// lines of the end has come back to it (the end moves while the model writes), and is taken there. The end also moves
// with no scroll at all (a picture once it is drawn, the type once it has loaded, a fold opened), so whether the page
// follows is not whether the view is at the end now, but whether the person has scrolled up since the page last put
// the view (`last`): text can arrive between a scroll and its event, and the end can move between two texts.
let pinned = true, unseen = false, drawn = null, last = 0, seen = 0;
const within = px => log.scrollHeight - log.scrollTop - log.clientHeight < px;
const atEnd = () => within(3);
/** Whether to keep the end in view: at the end now, or following and not scrolled up since the page last put the view. */
const following = () => atEnd() || (pinned && log.scrollTop >= last - 1);
/** The view to the end. `last`: where the page put the view; `seen`: how tall what it holds was then. */
const toEnd = () => { log.scrollTop = log.scrollHeight; [last, seen] = [log.scrollTop, log.scrollHeight]; };
const drawJump = () => { jump.hidden = pinned || !unseen; };
log.addEventListener("scroll", () => {
    const moved = log.scrollTop - last;
    last = log.scrollTop;
    if (moved < 0) pinned = atEnd(); // up: the person left the end, unless they are still at it
    else if (atEnd() || (moved > 0 && within(48))) { pinned = true; if (!atEnd()) toEnd(); }
    if (pinned) unseen = false;
    drawJump();
}, { passive: true });
// The box changed (the window, the message box): the end is still the end. What it holds grew by itself, not by the
// page's own drawing, which follows the end as it draws: a picture drawn, the type loaded. The end is followed there too.
new ResizeObserver(() => { if (following()) toEnd(); }).observe(log);
const grew = new ResizeObserver(() => { if (log.scrollHeight !== seen && following()) toEnd(); });
grew.observe(items);
grew.observe(blank);
// A fold the person opens or closes keeps its row where it is: what opened comes into view below it, as far as the
// row stays in view. The page follows the end again with what is written next, if it followed it before.
log.addEventListener("click", e => {
    const fold = e.target.closest?.("summary")?.parentElement;
    if (fold) requestAnimationFrame(() => {
        if (!fold.isConnected) return;
        const shown = fold.getBoundingClientRect(), view = log.getBoundingClientRect();
        log.scrollTop += Math.max(0, Math.min(shown.bottom - view.bottom, shown.top - view.top));
        [last, seen] = [log.scrollTop, log.scrollHeight];
    });
});

/** Changes the conversation's nodes and then keeps the person's place: at the end if they were there, else where they are. */
export function change(doing) {
    const follow = following();
    doing();
    if (follow) toEnd(); else unseen = true;
    drawJump();
}
/** After a message is sent: the end, followed. */
export function follow() { [pinned, unseen] = [true, false]; toEnd(); drawJump(); }

/** The empty page: the mark (its light alive while the model loads), what this is, and things to ask of this folder. */
function drawBlank() {
    const state = page.state, s = state.status, none = !state.chat.items.length, idle = state.app && ["idle", "ended"].includes(state.app.phase);
    const kind = none ? [s.ready, s.ended, s.note, state.folder, state.wide, idle].join("|") : ""; // idle: a start that loads now is no longer "not running"
    items.hidden = none;
    blank.hidden = !none;
    if (blank.dataset.kind === kind) return; // as it is: a control in it that has the focus keeps it
    blank.dataset.kind = kind;
    if (!none) return fill(blank);
    const light = mark(52);
    if (!s.ready && !s.ended) light.classList.add("alive");
    const ask = words => el("button", { type: "button", class: "starter", onclick: () => redraw.write(words) }, words);
    fill(blank, el("div", { class: "empty" }, light,
        el("h1", {}, s.ready ? "What shall we work on?" : idle ? "The engine is not running" : s.ended ? "The engine has stopped" : "The model is being loaded"),
        s.ready ? [el("ul", { class: "facts" }, el("li", {}, `The model runs on this PC and works in ${base(state.folder)}.`),
            el("li", {}, state.wide ? "This folder is wide, so it asks before each file it reads or changes." : "It reads there freely, and asks once before it changes files."),
            el("li", {}, "It shows you every command before it runs.")),
            el("div", { class: "starters" }, ask("What is in this folder?"), ask("Read the README and tell me what this project is."), ask("Make a small page here that shows the time, in one HTML file."))]
            : idle ? [el("p", {}, "Start it on the Engine screen: the model loads in about half a minute."), el("button", { type: "button", class: "btn primary", onclick: () => redraw.go("engine") }, "Go to the engine")]
            : el("p", {}, s.ended ? `${s.note ? `Its log says: ${s.note}. ` : ""}Start it again on the Engine screen.` : "It is a large file, read from the drive into memory: about half a minute. You can write your message meanwhile.")));
}

/** The head over the conversation, and the strips that say something of the folder or of the host. */
export function drawHead() {
    const state = page.state, named = state.chats.find(c => c.id === state.chat.id)?.title; // a conversation has its title from its first message on
    title.textContent = named || "New conversation";
    document.title = named ? `${named} - Keyhole` : "Keyhole";
    const whole = folder.classList.contains("whole");
    fill(folder, sign("folder", 13), el("span", { class: "folder-name" }, state.folder ? (whole ? state.folder : base(state.folder)) : "no folder"));
    folder.title = state.folder ? `${state.folder}: ${whole ? "click for its name alone" : "click to show it whole"}` : "";
    const elsewhere = state.chat.folder && state.chat.folder !== state.folder && state.chat.items.length;
    fill(strips,
        state.wide && el("p", { class: "strip" }, `This folder is wide: ${state.wide}. Every read and write in it is asked. To work without that, choose a project's own folder on the Engine screen.`),
        elsewhere && el("p", { class: "strip calm" }, `This conversation was held in ${state.chat.folder}. The tools now work in ${state.folder}.`),
        page.gone && el("p", { class: "strip", role: "alert" }, page.gone));
}

/** The whole conversation drawn again. The place is kept, unless another conversation is the one shown now. */
export function drawLog() {
    const state = page.state, other = drawn !== state.chat.id, top = log.scrollTop, follows = other || following();
    if (other) forget();
    drawn = state.chat.id;
    fill(items, state.chat.items.map(render));
    drawBlank();
    if (follows) { [pinned, unseen] = [true, false]; toEnd(); } else log.scrollTop = top;
    drawJump();
}

/** One item's node, new or changed. `how`: what changed of it, a set of "grew" (only its text grew, which a block being
 *  written takes in place), "end" (only the line of its turn's end came, which goes under it as it is: a code block
 *  scrolled sideways stays so) and "whole" (the node is made again). */
export function place(n, how = new Set(["whole"])) {
    const item = page.state.chat.items[n], node = items.children[n];
    if (!item) return;
    if (node && !how.has("whole") && (!how.has("grew") || grown(node.classList.contains("turn-last") ? node.firstChild : node, item))) {
        if (how.has("end") && item.end && !node.classList.contains("turn-last")) { const next = node.nextSibling; items.insertBefore(withEnd(node, item, n), next); }
        return;
    }
    if (node) items.replaceChild(render(item, n), node); else items.append(render(item, n));
    if (items.hidden) drawBlank();
}
/** An item's node takes its grown text in place, if it can: whether it did. */
function grown(node, item) {
    if (item.t === "text") prose(node, item.text);
    else if (item.t === "think" || item.t === "note") node.querySelector(".think-text").textContent = item.text;
    else if (item.t === "tool" && item.state === "writing") writing(node, item);
    else return false;
    return true;
}
redraw.place = place;
redraw.blank = drawBlank;

/** The calls that run: their seconds, once a second. */
export const runningRows = () => items.querySelectorAll(".tool.running");
