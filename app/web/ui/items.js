// One item of the conversation as a node: what the person said, what the model wrote, its thinking, a note, or a
// call of a tool with what it did. A call is a row (what, about what, how it went) that folds out.
import { keyOf, previewOf, relative } from "../pane/paths.js";
import { difference, partial } from "../text.js";
import { coloured, prose } from "./blocks.js";
import { copyButton } from "./copy.js";
import { el, exact, fill, number } from "./dom.js";
import { page, post, redraw } from "./page.js";
import { question } from "./question.js";
import { ended, stamp } from "./stamp.js";
import { viewable } from "./viewer.js";

const opened = new Map(); // which folded parts the person opened or closed, by item
export const running = new Map(); // when each call began to run
/** Forgets what was opened: another conversation is shown. */
export const forget = () => opened.clear();

/** A part that folds: closed or open as the person left it, else as `open` says. */
function fold(n, part, open, summary, ...body) {
    const key = n + part;
    return el("details", { class: part, open: opened.get(key) ?? open, ontoggle: e => opened.set(key, e.target.open) },
        el("summary", {}, summary), body);
}

// What a call is about, in one line, and how it went.
const about = (name, a) => ({ Bash: a.command, Glob: a.pattern, Grep: a.pattern, WebSearch: a.query, WebFetch: a.url, Look: a.url ?? a.path ?? a.file_path, Show: a.url ?? a.file_path ?? a.path, Ask: a.question, Skill: a.name, Stop: a.job != null ? `background job ${a.job}` : "" }[name]
    ?? (name.startsWith("mcp__") ? served(name, a) : a.file_path ?? a.path) ?? "");
// An MCP server's tool: the server, then the tool it runs with its arguments, the tool it reads about, or the words it
// looks for. The search across servers (mcp__keyhole__...) names a tool as mcp__SERVER__TOOL: its server and tool.
function served(name, a) {
    const [, server, ...rest] = name.split("__"), tool = rest.join("__");
    const which = String(a.name ?? ""), [, of, ...its] = which.split("__"), target = which.startsWith("mcp__") && its.length ? `${of}: ${its.join("__")}` : which;
    if (server === "keyhole") return tool === "call_tool" ? `${target} ${JSON.stringify(a.arguments ?? {})}` : tool === "describe_tool" ? `describe ${target}` : `find ${a.query ?? ""}`;
    return `${server}: ` + (tool === "call_tool" ? `${which} ${JSON.stringify(a.arguments ?? {})}` : tool === "describe_tool" ? `describe ${which}`
        : tool === "find_tools" ? `find ${a.query ?? ""}` : `${tool} ${JSON.stringify(a)}`);
}
export const seconds = item => `running ${Math.max(0, Math.round((Date.now() - (running.get(item.id) ?? Date.now())) / 1000))} s`;
/** How a background job stands (host/jobs.mjs), in its command's row: running, then how it ended. */
export const jobWords = job => {
    const s = `${Math.round((job.state === "running" ? Date.now() - job.since : job.ms ?? 0) / 1000)} s`;
    return { running: `running ${s}`, ended: `exit ${job.code ?? "?"} · ${s}`, stopped: `stopped · ${s}`, gone: "ended with the app" }[job.state] ?? job.state;
};
const jobKind = job => (job.state === "running" ? "running" : job.state === "ended" ? (job.code === 0 ? "done" : "error") : "stopped");
function outcome(item) {
    const result = item.result ?? "";
    if (item.state === "running") return seconds(item);
    if (item.job && item.state === "done") return jobWords(item.job);
    if (item.state !== "done") return { writing: "writing", waiting: "next", asking: "asks you", error: "failed", denied: "not run" }[item.state];
    if (item.undone) return "undone";
    if (item.diff) { const lines = difference(item.diff); return `+${lines.filter(l => l[0] === "+").length} −${lines.filter(l => l[0] === "-").length}`; }
    const many = (n, thing) => `${number(n)} ${thing}${n === 1 ? "" : "s"}`;
    if (item.pictures) return many(item.pictures.length, "picture");
    if (item.name === "Read") return many(result.split("\n").filter(line => /^\d+\t/.test(line)).length, "line");
    if (item.name === "Write") return /^appended/.test(result) ? "appended" : "written";
    if (item.name === "Glob") return result === "no files" ? "none" : many(result.split("\n").length, "file");
    if (item.name === "Grep") return result === "no matches" ? "none" : many(result.split("\n").length, "line");
    if (item.name === "Show") return "shown";
    if (item.name === "Ask") return "answered";
    if (item.name === "Skill") return "loaded";
    if (item.name === "Stop") return "stopped";
    return "done";
}
// The word before what a call is about: what it does, as the mockup's rows say it.
const VERBS = { Read: "Read", Write: "Write", Edit: "Edit", Bash: "Run", Glob: "Find", Grep: "Search", WebSearch: "Web search", WebFetch: "Fetch", Show: "Show", Look: "Look", Ask: "Asks", Skill: "Skill", Stop: "Stop" };

/** What a call that is still being written will do, as far as its arguments have come: the file's content, an
 *  edit's new text, a command. The block has a scroll of its own and follows its end only while it is at its end. */
export function writing(node, item) {
    const a = partial(item.json ?? ""), pre = node.querySelector(".live");
    const words = item.name === "Write" ? a.content : item.name === "Edit" ? a.new_string : item.name === "Bash" ? a.command : undefined;
    fill(node.querySelector(".about"), exact(String(about(item.name, a)).split("\n")[0]));
    if (!node.querySelector(".open-file")) { const open = opener(item); if (open) node.querySelector("summary").append(open); }
    if (!pre || words === undefined) return;
    const end = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 3;
    pre.firstChild.replaceChildren(...coloured(words, item.name === "Bash" ? "sh" : a.file_path ?? a.path));
    if (end) pre.scrollTop = pre.scrollHeight;
}

/** A note on making room: the engine's shed, or the host's summary. Making room takes a minute or more, and nothing
 *  else happens meanwhile: the note says that the task goes on afterwards and about how long each of its two parts
 *  takes. The engine writes at about the speed of its last reply (35 tokens a second if none is known) and reads again
 *  at about 120. */
function room(item, n) {
    const took = ms => `${Math.round(ms / 1000)} s`, lasting = s => (s < 90 ? `${Math.max(5, Math.round(s / 5) * 5)} s` : `${Math.round(s / 60)} minutes`);
    const writes = parseFloat(page.state.status.speed) || 35, again = tokens => lasting(Math.max(0, tokens) / 120), busy = item.state !== "done";
    if (item.kind === "shed") {
        const became = `${number(item.from)} tokens became ${number(item.to)}`, steps = `${number(item.steps)} older step${item.steps === 1 ? "" : "s"}`;
        return fold(n, "note compact shed" + (busy ? " busy" : ""), busy,
            busy ? `Making room. The engine put ${steps} of this conversation into a short form (${became}) and is reading the rest again: ${again(item.to)} at the most. Then your task goes on by itself.`
                : `The engine made room: ${became}${item.read_ms != null ? ` (${took(item.read_ms)} to read again)` : ""}`,
            el("div", { class: "think-text" }, `The engine holds ${steps} of this conversation in a short form from here on. This page still shows them whole.`));
    }
    const said = item.state === "summarising" ? `Making room. The context is nearly full, so the model is writing a summary of the earlier conversation: up to ${lasting((item.room ?? 4096) / writes)}. `
            + `Then the engine reads the summary and the last turns again, about ${again((item.keep ?? 0) + (item.room ?? 4096) / 2)}, and your task goes on by itself.`
        : item.state === "reading" ? `Summarised in ${took(item.ms)}. The engine is reading the shortened conversation again${item.to ? ` (${number(item.to)} tokens, about ${again(item.to - 1000)})` : ""}; then your task goes on by itself.`
        : `The earlier conversation was replaced by a summary${item.to ? `: ${number(item.from)} tokens became ${number(item.to)}` : ""}${item.ms ? ` (${took(item.ms)} to summarise${item.read_ms ? `, ${took(item.read_ms)} to read again` : ""})` : ""}`;
    return fold(n, "note compact" + (busy ? " busy" : ""), busy, said, el("div", { class: "think-text" }, item.text));
}

/** The server of this PC that a Show's address names, as the pane's tab takes it ({ port, path }), or null: http at
 *  localhost alone, as the tool has it (tools/show.mjs). The model writes the address under either name. */
const HERE = ["localhost", "127.0.0.1", "0.0.0.0", "[::1]"];
function serverOf(a) {
    const given = [a.url, a.path, a.file_path].map(v => String(v ?? "").trim()).find(Boolean) ?? "", to = URL.canParse(given) ? new URL(given) : null;
    return to && to.protocol === "http:" && HERE.includes(to.hostname.toLowerCase()) ? { port: +(to.port || 80), path: to.pathname + to.search + to.hash } : null;
}

/** A write's, an edit's or a Show's "Open": the file beside the chat, in the preview pane (pane/pane.js): a written page
 *  as it is (its text for another file), an edit's change, what a Show named, a server's page too; "Shown" while the pane
 *  shows it. Its click opens the file and leaves the row folded as it was. */
function opener(item) {
    if (!["Write", "Edit", "Show"].includes(item.name) || !["writing", "waiting", "running", "done"].includes(item.state)) return null;
    const st = page.state, a = item.input ?? partial(item.json ?? "");
    if (!item.input && a.content === undefined && a.old_string === undefined) return null; // its path is whole once what follows it has begun
    const server = item.name === "Show" ? serverOf(a) : null;
    if (server) {
        const key = `server:${server.port}`, on = redraw.shownFile?.() === key;
        return el("button", { type: "button", class: "open-file", "data-file": key, "aria-current": on ? "true" : null, title: `localhost:${server.port}: open its page beside the chat`,
            onclick: e => { e.preventDefault(); e.stopPropagation(); redraw.server?.(server); } }, on ? "Shown" : "Open");
    }
    const file = item.file ?? relative(a.file_path ?? a.path ?? "", st.folder);
    if (!file) return null;
    const shown = redraw.shownFile?.() === keyOf(file);
    const view = item.name === "Edit" && item.state === "done" ? { view: "changes", change: item.id } : item.name === "Show" ? { view: a.view } : { view: item.state === "done" && previewOf(file) ? "preview" : "code" };
    return el("button", { type: "button", class: "open-file", "data-file": file, "aria-current": shown ? "true" : null, title: `${file}: open it beside the chat`,
        onclick: e => { e.preventDefault(); e.stopPropagation(); redraw.open?.(file, view); } }, shown ? "Shown" : "Open");
}

/** A call of a tool: its row, and what folds out under it. */
function call(item, n) {
    const a = item.input ?? {}, asking = item.state === "asking", body = [];
    if (item.state === "running" && !running.has(item.id)) running.set(item.id, Date.now());
    const lines = (diff, numbered) => el("div", { class: "diff" }, difference(diff).map(([mark, line, text]) =>
        el("div", { class: mark === "+" ? "add" : mark === "-" ? "del" : "" }, el("span", { class: "gutter" }, mark + (numbered ? line : "")), el("span", {}, text))));
    const written = () => item.name === "Write" && a.content && el("pre", { class: "out" }, coloured(a.content, a.file_path ?? a.path));
    if (item.state === "writing") body.push(["Write", "Edit", "Bash"].includes(item.name) && el("pre", { class: "live" }, el("code")));
    else if (asking) body.push(question(item), item.ask.kind === "write" && (item.name === "Edit" ? lines({ line: 1, old: String(a.old_string ?? ""), new: String(a.new_string ?? "") }, false) : written())); // with what this call would write
    else {
        if (item.name === "Bash") body.push(el("pre", { class: "exact" }, exact(a.command)));
        // A background job: its last lines, where its output goes, and its Stop while it runs; its start's words stand in
        // the model's conversation only.
        if (item.job) body.push(el("pre", { class: "out live-tail" }, item.job.tail || (item.job.state === "running" ? "No output yet." : "No output.")),
            el("p", { class: "ask-why job-file" }, "Output: ", el("code", { title: item.job.path }, item.job.path)),
            item.job.state === "running" && el("button", { type: "button", class: "btn small", "data-name": "job-stop", onclick: async e => {
                e.currentTarget.disabled = true;
                const answer = await post("/api/jobs/stop", { n: item.job.n });
                if (answer.status !== 200) { page.hint = `Not stopped: ${answer.error}.`; redraw.composer(); }
            } }, `Stop job ${item.job.n}`));
        body.push(written());
        if (item.diff) body.push(lines(item.diff, true));
        if (item.pictures) body.push(item.pictures.map(p => viewable(`data:${p.media_type};base64,${p.data}`, item.name === "Look" ? "The page as the model saw it" : "A picture the model read", String(about(item.name, a)) || "A picture the model read")));
        if (item.result && !item.job) body.push(el("pre", { class: "out" + (item.state === "error" || item.state === "denied" ? " bad" : "") }, item.result));
        if (item.state === "running") body.push(el("p", { class: "ask-why" }, "Stop ends it."));
        // A write or an edit can be put back while the file is still as this call left it.
        if (item.undo && item.state === "done") body.push(el("button", { type: "button", class: "btn small", onclick: async () => {
            const answer = await post("/api/undo", { id: item.id });
            page.hint = answer.status === 200 ? "" : `Not undone: ${answer.error}.`;
            redraw.composer();
        } }, "Undo: put the file back as it was"));
        if (item.undone) body.push(el("p", { class: "ask-why" }, "Undone: the file is as it was before this call. The model is told with your next message."));
    }
    const verb = item.name.startsWith("mcp__") ? "MCP" : VERBS[item.name] ?? item.name;
    const line = [el("span", { class: "verb", "data-verb": verb }, verb), el("span", { class: "about" }, exact(String(about(item.name, a)).split("\n")[0])),
        el("span", { class: "went " + (item.job && item.state === "done" ? jobKind(item.job) : item.state) + (item.undone ? " undone" : "") }, outcome(item)), opener(item)];
    // Open by itself: a question, a failure, a command while it runs (in the background too), a file while the model writes it.
    const live = item.job?.state === "running";
    const open = asking || item.state === "error" || live || (item.state === "running" && item.name === "Bash") || (item.state === "writing" && (item.name === "Write" || item.name === "Edit"));
    const node = fold(n, "tool " + item.state + (live ? " job-live" : ""), open, line, body);
    node.dataset.id = item.id;
    if (item.state === "writing") writing(node, item);
    return node;
}

/** One item of the conversation as a node; the last one of a turn that has ended with the line of its end under it. */
export const render = (item, n) => withEnd(drawn(item, n), item, n);
/** A node with the line of its turn's end under it, where its item (the `n`th) has one; with a copy of the turn's replies. */
export const withEnd = (node, item, n) => (item.end ? el("div", { class: "turn-last" }, node, ended(item.end, said(n) && copyButton({ cls: "msg-copy", label: "Copy the reply", text: () => said(n) }))) : node);
/** What the model wrote in the turn that ends with the `n`th item, as it wrote it (Markdown): its replies' texts, a blank
 *  line between them, without its thinking and its calls. */
function said(n) {
    const items = page.state.chat.items, texts = [];
    for (let i = n; i >= 0 && items[i]?.t !== "user"; i--) if (items[i].t === "text" && items[i].text.trim()) texts.unshift(items[i].text.trim());
    return texts.join("\n\n");
}
function drawn(item, n) {
    const state = page.state;
    if (item.t === "user") return el("div", { class: "user" }, item.pictures?.map(p => viewable(`data:${p.media_type};base64,${p.data}`, "A picture you sent")), el("div", { class: "user-text" }, item.text),
        el("div", { class: "user-foot" }, copyButton({ cls: "msg-copy", label: "Copy your message", text: () => item.text }), item.at && stamp(item.at)));
    if (item.t === "text") return prose(el("div", { class: "reply" }), item.text);
    if (item.t === "think") return fold(n, "think", false, item.ms != null ? `Thought for ${Math.max(1, Math.round(item.ms / 1000))} s` : state.busy && n === state.chat.items.length - 1 ? "Thinking…" : "Thought",
        el("div", { class: "think-text" }, item.text));
    if (item.t === "note") return item.kind === "compact" || item.kind === "shed" ? room(item, n) : el("p", { class: "note " + item.kind, role: item.kind === "error" ? "alert" : null }, item.text);
    return call(item, n);
}
