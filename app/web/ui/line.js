// The status line over the message box: the turn's story, where the engine's panel on the right is the engine's
// state. While a turn runs it says what the turn does now, how long it has run, the tokens it has written, and that
// Esc stops it; afterwards, quietly, the last turn in a few words, and nothing before a conversation's first. It says
// nothing the panel says: the engine's speed, the tiers and the context are the panel's, so here a question is named
// by what it is about and room by what is read again.
import { partial } from "../text.js";
import { base, clock, el, number } from "./dom.js";
import { page } from "./page.js";

const word = el("span", { class: "word" }), time = el("span", { class: "time" }), tokens = el("span", { class: "tokens" });
const esc = el("span", { class: "esc" }, el("kbd", {}, "Esc"), " stops");
export const statusLine = el("div", { class: "status-line" }, word, time, tokens, esc);

// What the work is, said in plain words where they say more, and else in a word of this set.
export const WORDS = ["Cooking", "Simmering", "Stirring", "Steeping", "Mulling", "Sifting", "Tinkering", "Picking experts", "Cutting keys"];
let lively = { key: "", at: Math.floor(Math.random() * WORDS.length) };
/** A word of the set: another one when the work moves on (a block or a call begins), and every 6 s by itself unless
 *  motion is to be reduced. Never the same word twice in a row. */
function liveliest(t) {
    const key = `${t.since} ${page.state.chat.items.length} ${page.still.matches ? "" : Math.floor((Date.now() - t.since) / 6000)}`;
    if (lively.key && lively.key !== key) lively.at = (lively.at + 1 + Math.floor(Math.random() * (WORDS.length - 1))) % WORDS.length;
    lively.key = key;
    return WORDS[lively.at];
}
/** What the turn does now, and whether it waits for the person (its word then stands still and has no "…"). */
function doing(t) {
    const state = page.state, all = state.chat.items, mine = [];
    for (let i = all.length - 1; i >= 0 && all[i].t !== "user"; i--) mine.push(all[i]); // the turn's items, the latest first
    const asking = mine.find(item => item.state === "asking");
    if (asking) {
        const { kind, key, session } = asking.ask;
        return [kind === "command" ? "Asks to run a command" : kind === "tool" ? `Asks to call ${asking.ask.tool}` : kind === "site" ? `Asks to ${asking.name === "Look" ? "look at" : "read"} ${key}`
            : kind === "read" ? (session || asking.ask.path ? "Asks to read outside the folder" : `Asks to read ${base(key)}`) : session ? "Asks to change files in this folder" : `Asks to write ${base(key)}`, true];
    }
    const room = mine.find(item => (item.kind === "compact" || item.kind === "shed") && item.state && item.state !== "done");
    if (room) return [room.state === "summarising" ? "Summarising the conversation" : t.reading ? `Reading ${number(t.reading)} tokens again` : "Reading the conversation again"];
    const running = mine.find(item => item.t === "tool" && item.state === "running"), a = running?.input ?? {};
    if (running?.name === "Bash") return ["Running a command"];
    if (running?.name.startsWith("mcp__")) { // an MCP server's tool, by its own name: through call_tool, the one it names
        const named = String((/__call_tool$/.test(running.name) ? a.name : running.name) ?? "");
        return [`Calling ${(named.startsWith("mcp__") ? named.split("__").slice(2).join("__") : named) || "a tool"}`.slice(0, 80)];
    }
    if (running?.name === "WebSearch") return ["Searching the web"];
    if (running?.name === "Look") return ["Looking at a page"];
    if (running?.name === "WebFetch") return [`Reading ${URL.canParse(a.url) ? new URL(a.url).hostname : "a web page"}`];
    const last = mine[0];
    if (last?.t === "tool" && last.state === "writing") { // a call the model is writing: the file, as far as its path has come
        const b = partial(last.json ?? ""), named = base(b.file_path ?? b.path ?? "");
        if (last.name === "Write" && named) return [`Writing ${named}`];
        if (last.name === "Edit" && named) return [`Editing ${named}`];
        if (last.name === "Bash") return ["Writing a command"];
    }
    if (last?.t === "think" && last.ms == null) return [`Thinking with ${state.effort || "its own"} effort`];
    if (t.reading >= 1000) return [`Reading ${number(t.reading)} tokens`]; // the engine's count of a long prompt it reads, at about 100 a second
    return [liveliest(t)];
}
/** The last turn, quietly: how it ended, how long it took, what it wrote and how fast. */
function ended(t) {
    const written = t.written ? `, ${number(t.written)} tokens` : "", rate = t.how === "done" && t.wrote >= 1000 ? `, ${(t.written / t.wrote * 1000).toFixed(1)} tok/s` : "";
    return (t.how === "done" ? `Done in ${clock(Math.max(1000, t.took))}` : t.how === "stopped" ? `Stopped after ${clock(t.took)}` : `Ended by an error after ${clock(t.took)}`) + written + rate;
}
const put = (node, text) => { if (node.textContent !== text) node.textContent = text; node.hidden = !text; };

export function drawLine() {
    const state = page.state, t = state.turn, live = !!(state.busy && t && t.took === undefined);
    const [words, waits] = live ? doing(t) : [t?.took !== undefined ? ended(t) : ""];
    const look = "status-line" + (live ? " live" : "") + (live && !waits ? " working" : "");
    if (statusLine.className !== look) statusLine.className = look;
    put(word, live && !waits ? words + "…" : words);
    word.hidden = false; // even empty: the line keeps its height
    put(time, live ? clock(Date.now() - t.since) : "");
    put(tokens, live && t.written ? `${number(t.written)} tokens` : "");
    esc.hidden = !live;
}
let soonish = false;
/** The line drawn at the next frame, once a frame at the most. */
export const soon = () => { if (!soonish) { soonish = true; requestAnimationFrame(() => { soonish = false; drawLine(); }); } };
