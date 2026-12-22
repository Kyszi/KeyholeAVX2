// What the page is told. Every open stream of the page gets every event, as one line of JSON: the conversation's
// items as they come and change, the engine's status, the turn's line, the list of conversations, and a snapshot
// of it all when a page connects or the conversation changes as a whole.
import { WINDOWS } from "../common.mjs";
import { VERSION } from "../version.mjs";

/** How long after an event the blank line follows it that a page in Linux's window needs (`soon`), in ms. */
const AFTER = 15;
/** How often at most the page is told that a text has grown, in ms (`more`). The model writes some 200 tokens a second; a
 *  page told of each drew its window anew with every pass of the model, on the GPU that computes the next one. */
const GATHER = 50;

/** Sets the fields of `patch` on `item`; a field that is null or undefined is deleted. */
export const change = (item, patch) => {
    for (const [key, value] of Object.entries(patch)) if (value == null) delete item[key]; else item[key] = value;
};

/** The page's events for the host's state `h` (start.mjs). */
export function tell(h) {
    const write = line => { for (const res of h.pages) res.write(line); };
    const out = event => { write(JSON.stringify(event) + "\n"); soon(); };
    // The pieces of a text on their way to the page (`more`), which go out before any other event: it may speak of the item
    // as they leave it.
    let held = null, sent = 0;
    const release = () => {
        if (!held) return; // a snapshot, which has the whole text, is taken behind it
        const { timer, ...event } = held;
        clearTimeout(timer);
        [held, sent] = [null, Date.now()];
        out(event);
    };
    const emit = event => { release(); out(event); };
    // Linux's window (WebKitGTK 2.52) gives the page the first piece of what has come, and the rest only once more has
    // come: an event's end waited for the next event, and for good where none followed (an update stayed at "Unpacking").
    // So a blank line, which the page passes over (web/state.js), goes out a moment after the events there, and with each
    // look at the log (start.mjs, `tick`) for a page that was busy at that moment. WebView2 and Chromium hold nothing back.
    let after = null;
    const nudge = () => { if (!WINDOWS) write("\n"); };
    const soon = () => { if (!WINDOWS) after ??= setTimeout(() => { after = null; nudge(); }, AFTER); };
    const add = item => { h.chat.items.push(item); emit({ type: "item", n: h.chat.items.length - 1, item }); return h.chat.items.length - 1; };
    const patch = (n, fields) => { change(h.chat.items[n], fields); emit({ type: "patch", n, patch: fields }); };
    const more = (n, key, piece) => {
        h.chat.items[n][key] += piece;
        if (held && (held.n !== n || held.key !== key)) release();
        if (held) held.text += piece;
        else held = { type: "delta", n, key, text: piece, timer: setTimeout(release, Math.max(0, sent + GATHER - Date.now())) };
    };
    const note = (kind, words) => add({ t: "note", kind, text: words });

    // What the page shows of the engine: the log's words, and until the engine answers, how far its start is.
    const view = () => {
        const v = h.status.view(), app = h.app;
        const state = app?.word() || (v.ended ? "The engine has stopped" : h.ready ? (/^(|Starting)$/.test(v.state) ? "Ready" : v.state)
            : v.state === "Starting" ? "Starting" : v.started ? "Loading the model" : "Waiting for the engine");
        // `served`: where other programs reach the engine, its model's id and its whole context, and where another device's
        // do, with the key they need (web/screens/connect.js).
        const ready = h.ready && !v.ended && (!app || app.looking());
        return { ...v, state, ready, sees: h.env.sees, used: h.used || v.used, room: h.ctx, served: ready && h.served?.ctx ? { url: h.engine.origin, ...h.served, lan: app?.lan() ?? null } : null };
    };
    /** The status, if it has changed since the page was last told. */
    const status = () => {
        const now = JSON.stringify(view());
        if (now !== h.shown) emit({ type: "status", status: JSON.parse((h.shown = now)) });
    };
    const working = on => { h.busy = on; emit({ type: "busy", busy: h.busy }); };

    // The turn, as the status line over the message box tells it: when it began; the tokens its replies wrote (each
    // finished reply's by its usage, the one being written by the engine's log, which says so about twice a second);
    // how long its replies were being written, by this program's clock from a reply's first block to its end (the
    // engine picks the first token with the prompt's last step, so that is the engine's own measure, to a token);
    // while the engine reads the prompt of the request in flight, how many of its tokens it reads; and once it has
    // ended, how long it took and how it ended. `h.flying`: the request in flight, by the id its stream carries.
    const turnView = () => {
        const { tally, flying } = h;
        if (!tally) return null;
        const live = h.status.live(), mine = !!flying && live.id === flying.id;
        return { since: tally.since, written: tally.written + (mine ? live.written : 0), wrote: tally.wrote,
            ...(mine && !flying.begun && live.reading && { reading: live.reading }), ...(tally.took !== undefined && { took: tally.took, how: tally.how }) };
    };
    const told = () => { const now = JSON.stringify(turnView()); if (now !== h.toldTurn) emit({ type: "turn", turn: JSON.parse((h.toldTurn = now)) }); };

    const listed = () => emit({ type: "chats", chats: h.chats });
    const snapshot = () => release() ?? ({ type: "state", chat: { id: h.chat.id, title: h.chat.title, folder: h.chat.folder, items: h.chat.items }, busy: h.busy,
        allow: h.allowed.all, folder: h.root, wide: h.allowed.wide, effort: h.opts.effort, status: view(), turn: turnView(), chats: h.chats, files: h.files?.() ?? null, preview: h.preview?.base ?? "", network: h.previewNetwork === true, version: VERSION, ...(h.app && { app: h.app.view() }) });

    return { emit, nudge, soon, add, patch, more, note, view, status, working, turnView, told, listed, snapshot };
}
