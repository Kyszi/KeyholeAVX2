// A turn: the model's replies and the calls they make, until a reply makes none, the person stops it, or something
// fails. A reply is streamed from the engine; a call runs after the person's word where `decide` wants it; the
// conversation is summarised when the context would leave a reply too little room.
import { TOOLS } from "../tools/index.mjs";
import { reply } from "../web/figures.js";
import { decide } from "./allow.mjs";
import { events, shed } from "./engine-link.mjs";
import { MOST } from "./jobs.mjs";

/** The ask for a summary of `words` words at most; `kept`: the last messages that stay word for word after it, which it
 *  need not tell again. */
const SUMMARISE = (words, kept = 0) => `The context is nearly full, and this conversation up to here will be replaced by your summary of it. Write that summary now, in at most ${words} words: `
    + "what the user asked for and decided; what was done, file by file, with paths and names exactly as they are; the commands that mattered and what they showed; what failed and why; "
    + "what is unfinished, and the next step. Facts, not a story. Call no tool."
    + (kept ? ` The last ${kept} ${kept === 1 ? "message stays" : "messages stay"} word for word after your summary: give your words to what comes before ${kept === 1 ? "it" : "them"}.` : "");

/** Where the model wrote no summary (it called a tool, or wrote nothing): the person's own messages of the part that is
 *  replaced, word for word, the first and then the latest within about `chars` characters, so that what was asked for
 *  is not lost with the rest. */
const theirs = (messages, chars) => {
    const said = messages.filter(m => m.role === "user").map(m => m.content.filter(b => b.type === "text").map(b => b.text).join("\n").trim()).filter(Boolean);
    const first = (said[0] ?? "").slice(0, chars >> 1), later = [];
    for (let i = said.length - 1, left = chars - first.length; i > 0 && left > 0; i--) { const s = said[i].slice(0, left); later.unshift(s); left -= s.length; }
    return ["(No summary was written: the model's answer held none. The person's messages of the part replaced follow, word for word, the first and the latest.)",
        ...[first, ...later].filter(Boolean).map(s => "The person wrote:\n" + s)].join("\n\n");
};

/** An Ask's options as the model wrote them: a list, or the list's JSON or its lines where a value came as text; six at
 *  most, each one line of 200 characters at most. */
const choices = given => {
    let list = given;
    if (typeof list === "string") { try { list = JSON.parse(list); } catch { list = list.split("\n"); } }
    return (Array.isArray(list) ? list : []).map(o => String(o ?? "").replace(/\s+/g, " ").trim().slice(0, 200)).filter(Boolean).slice(0, 6);
};

/** The tools whose calls only read: calls of them that stand side by side in a reply, and that nobody is asked about,
 *  run together (`turn`). */
const TOGETHER = new Set(["Read", "Glob", "Grep", "WebSearch", "WebFetch"]);

/** The share of the size at which a conversation is compacted at which the person is told so (`full`), and the share
 *  below which a conversation may be told again. */
const FULL = 0.9, CLEAR = 0.8;

/** The turns of the host's state `h` (start.mjs), with the page's events (`tell`), the conversations' files
 *  (`chats`), the engine's calls (`link`), the MCP servers (`mcp`), the conversations' logs (`keep`, where the
 *  engine has a log) and the record of what the calls did to files (`changes`). */
export function turns(h, { tell, chats, link, mcp, keep, changes }) {
    // A reply may be a quarter of the context, as the Start page says; at xhigh and max effort twice the effort's
    // cap on thinking, which the engine holds to half of a reply's room, and never more than half of the context
    // (`reply`). The summary's room is never given to a reply, so that a compaction always has it; the last turns, up
    // to KEEP tokens, stay word for word, and with the summary are what the engine reads again afterwards, at about
    // 100 tokens a second. A compaction comes when a reply would have less than LEAST: the thinking's cap at medium
    // effort, and a call after it; nearer the end, a reply at a higher effort thinks at most half of the room it has.
    const plan = () => ({ REPLY: reply(h.ctx, h.opts.effort), SUMMARY: Math.min(h.ctx >> 3, 4096), KEEP: Math.min(h.ctx >> 3, 8192), LEAST: Math.min(h.ctx >> 3, 4096) });
    const allow = all => { h.allowed.all = all; tell.emit({ type: "allow", allow: all }); };
    const settled = fields => { tell.patch(h.settle.n, { state: "done", ...fields }); h.settle = null; }; // the note of a compaction or of a shed, once the engine has read again
    // The engine makes room by itself for the next request (`shed`): a note of its own from the count that says so until
    // the reply begins, which is how long the engine reads again. The reply's own numbers replace the count's.
    const making = made => {
        if (h.settle?.shed) return tell.patch(h.settle.n, made);
        if (h.settle) settled({});
        h.settle = { n: tell.add({ t: "note", kind: "shed", state: "reading", text: "", ...made }), since: Date.now(), shed: true };
        h.tally.sheds++;
    };
    const push = (role, content) => (h.chat.messages.at(-1)?.role === role ? h.chat.messages.at(-1).content.push(...content) : h.chat.messages.push({ role, content }));
    // A call's id, unused in this conversation. The engine numbers its requests from 1 at each start (`toolu_N_K`), so a
    // conversation that goes on after the engine was started again, or that is opened again in a later session, would
    // otherwise hold two calls of one id, and an undo or an answer would find the other one. A repeat gets a suffix.
    const unused = id => { let name = String(id || "toolu"); for (let k = 2; h.chat.items.some(item => item.id === name); k++) name = `${id}_${k}`; return name; };

    /** One reply, streamed. Its blocks go into `content` as they come, so that a reply stopped half-way keeps what
     *  it had. The page gets an item for each block, or, with `into`, the reply's text goes into that item (a
     *  summary). Gives why the reply stopped. */
    async function stream(body, signal, content, into) {
        h.tally.requests++;
        let res = await link.post("/v1/messages", { ...body, stream: true }, signal);
        if (!res.ok) {
            // The engine's context is smaller than the one this host was told: ask for what it has room for.
            const said = await link.refusal(res), over = /exceed context limit: (\d+) \+ \d+ > (\d+)/.exec(said);
            if (!over || over[2] - over[1] < 256) throw new Error(said);
            res = await link.post("/v1/messages", { ...body, stream: true, max_tokens: over[2] - over[1] }, signal);
            if (!res.ok) throw new Error(await link.refusal(res));
        }
        const items = [], began = [];
        let stop = "", prompt = 0;
        for await (const e of events(res.body)) {
            if (e.type === "message_start") {
                prompt = e.message.usage.input_tokens + e.message.usage.cache_read_input_tokens;
                h.flying = { id: String(e.message.id ?? ""), begun: 0 };
                const made = into === undefined && shed(e.message.usage); // not inside a summary's request: its own note says that room is being made
                if (made) making(made);
            } else if (e.type === "content_block_start") {
                const b = (content[e.index] = { ...e.content_block });
                began[e.index] = Date.now();
                if (h.flying && !h.flying.begun) { h.flying.begun = Date.now(); tell.told(); } // the prompt is read: the reply is being written
                if (h.settle) settled({ read_ms: Date.now() - h.settle.since }); // the shortened conversation is read (after a summary, or a shed of the engine's): the reply begins
                if (b.type === "tool_use") [b.json, b.id] = ["", unused(b.id)];
                if (into === undefined) items[e.index] = tell.add(b.type === "thinking" ? { t: "think", text: "" } : b.type === "text" ? { t: "text", text: "", at: Date.now() } : { t: "tool", id: b.id, name: b.name, json: "", state: "writing" });
                else if (b.type === "text") items[e.index] = into;
            } else if (e.type === "content_block_delta") {
                const d = e.delta, [key, piece] = d.type === "thinking_delta" ? ["thinking", d.thinking] : d.type === "text_delta" ? ["text", d.text] : d.type === "input_json_delta" ? ["json", d.partial_json] : ["signature", d.signature];
                content[e.index][key] = key === "signature" ? piece : (content[e.index][key] ?? "") + piece;
                if (key !== "signature" && items[e.index] !== undefined) tell.more(items[e.index], key === "json" ? "json" : "text", piece);
            } else if (e.type === "content_block_stop") {
                const b = content[e.index], n = items[e.index];
                if (b.type === "tool_use") {
                    let input;
                    try { input = JSON.parse(b.json || "{}"); } catch {}
                    b.bad = typeof input !== "object" || input === null || Array.isArray(input); // cut off by the reply's limit, or not what a call's arguments are
                    b.input = b.bad ? {} : input;
                    if (into === undefined) tell.patch(n, { input: b.input, json: null, state: "waiting" });
                } else if (b.type === "thinking" && into === undefined) tell.patch(n, { ms: Date.now() - began[e.index] });
            } else if (e.type === "message_delta") {
                stop = e.delta.stop_reason;
                h.used = prompt + e.usage.output_tokens;
                h.tally.written += e.usage.output_tokens;
                if (h.flying?.begun) h.tally.wrote += Date.now() - h.flying.begun;
                h.flying = null;
                tell.told();
            } else if (e.type === "error") throw new Error(e.error?.message ?? "the engine reported an error");
        }
        if (!stop) throw new Error("the engine's reply ended before its end");
        return stop;
    }

    /** The room for the next reply, in tokens, after a compaction if there is too little. The count is the engine's,
     *  of the prompt as it will hold it: where the engine sheds by itself (`shed`), that is the shed prompt, so a
     *  context the engine has brought down starts no compaction. The summary stays the last resort. */
    async function fit(signal) {
        const { REPLY, SUMMARY, LEAST } = plan();
        for (let again = false; ; again = true) {
            const { held, made } = await link.count(signal), room = Math.min(REPLY, h.ctx - held - SUMMARY - 256);
            h.used = held;
            full(held);
            if (again && h.settle) tell.patch(h.settle.n, { to: held });
            if (room >= LEAST || (again && room >= 256)) {
                if (made) making(made); // this request is the one sent next
                return room;
            }
            if (again) throw new Error("The last turns alone fill the context. Start a new conversation.");
            await compact(signal, held);
        }
    }

    /** Tells the person once that the conversation is near the size at which it is compacted (`fit`): FULL of it. A new
     *  conversation started then keeps what a summary would not. Told again only after the conversation has come down
     *  below CLEAR of it (a compaction). The note is the page's alone: the model is not sent it. */
    function full(held) {
        const { SUMMARY, LEAST } = plan(), at = h.ctx - SUMMARY - 256 - LEAST, c = h.chat;
        if (held < CLEAR * at) c.full = false;
        else if (held >= FULL * at && !c.full) {
            c.full = true;
            const num = x => x.toLocaleString("en-US");
            tell.note("full", `This conversation holds ${num(held)} tokens. At about ${num(at)} of the context's ${num(h.ctx)}, its older part is replaced by `
                + "the model's summary of it, which keeps less than the conversation does. To keep it all, start a new conversation now and begin it "
                + "with a short account of where the work stands.");
        }
    }

    /** Replaces the conversation's older part by the model's summary of it. The request is the whole conversation as
     *  the next request would send it, with the same system text and tools and the ask for the summary at its end: it
     *  extends what the engine holds, so the engine reads only its new tail. (A request that ends before what the engine
     *  holds is read again from its start: the model's linear attention keeps a state that cannot go back to an earlier
     *  position. A session's summary at 248,165 tokens was read so for 405 s before its first word.) Only where the
     *  whole conversation leaves the summary too little room is the request the conversation up to the cut, read again.
     *  The summary's reply has the room that no reply before was given, and, where the whole conversation is sent and
     *  the context has it, as much again for the thinking, whose cap is half of a reply's room. It keeps the
     *  conversation's own effort, thinking and all: turning the thinking off changes the prompt's start where the
     *  template names the effort in its first line, as Qwen4-35B-A3B's does ("Reasoning effort is set to high", or
     *  "off"). A session's summary at 255,155 tokens was read again from its start so, for 239 s, and the model, not
     *  thinking, called a tool and wrote no summary. Where none is written, the person's own messages stand in for it
     *  (`theirs`). The cut is before an assistant's message, or before a user's that answers no call, so no call is
     *  parted from its result. */
    async function compact(signal, held) {
        const { SUMMARY, KEEP } = plan(), m = h.chat.messages;
        const weigh = message => { let pictures = 0; return JSON.stringify(message, (key, value) => (value?.type === "image" ? (pictures++, undefined) : value)).length / 3 + 1024 * pictures; };
        const cuts = m.map((message, i) => i).filter(i => i > 0 && (m[i].role === "assistant" || !m[i].content.some(b => b.type === "tool_result")));
        if (!cuts.length) throw new Error("One message fills the context, so nothing can be summarised. Start a new conversation.");
        let cut = cuts.at(-1);
        for (let i = m.length - 1, tokens = 0; i > 0 && (tokens += weigh(m[i])) <= KEEP; i--) if (cuts.includes(i)) cut = i;
        // The note on the page says how long this will take: the summary has `room` tokens at the most, and the turns
        // that stay word for word (`keep` tokens, about) are read again after it, with the summary.
        const keep = Math.round(m.slice(cut).reduce((tokens, message) => tokens + weigh(message), 0));
        const whole = held + 256 + SUMMARY <= h.ctx; // the whole conversation, the ask and the summary fit
        const room = whole ? Math.min(2 * SUMMARY, h.ctx - held - 256) : SUMMARY;
        const n = tell.add({ t: "note", kind: "compact", state: "summarising", text: "", from: held, room, keep }), t0 = Date.now();
        const asked = whole ? m.slice() : m.slice(0, cut), ask = { type: "text", text: SUMMARISE(Math.round(SUMMARY / 2.5 / 50) * 50, whole ? m.length - cut : 0) };
        if (asked.at(-1).role === "user") asked[asked.length - 1] = { role: "user", content: [...asked.at(-1).content, ask] };
        else asked.push({ role: "user", content: [ask] });
        const content = [];
        await stream({ ...link.base(), messages: asked, max_tokens: room }, signal, content, n);
        const written = content.filter(b => b?.type === "text").map(b => b.text).join("\n").trim(), summary = written || theirs(m.slice(0, cut), SUMMARY * 3);
        const head = { type: "text", text: "[The conversation up to here was replaced by this summary of it, to make room.]\n\n" + summary }, tail = m.slice(cut);
        h.chat.messages = tail[0].role === "user" ? [{ role: "user", content: [head, ...tail[0].content] }, ...tail.slice(1)] : [{ role: "user", content: [head] }, ...tail];
        tell.patch(n, { state: "reading", ms: Date.now() - t0, ...(!written && { text: summary }) });
        h.chat.skills = []; // a skill's instructions may be gone with what was summarised: named again, it is sent again
        h.settle = { n, since: Date.now() };
        h.tally.compactions++;
        chats.save();
    }

    /** Runs one call of the model's, after the person's word where `decide` wants it, and gives its result as the
     *  model reads it. `cut`: the reply's limit fell inside this call. `reply`: what the reply's calls have done so far
     *  (`shown`: a Show of it was given to the page; one a reply). */
    async function act(call, signal, cut, reply = {}) {
        const n = h.chat.items.findIndex(item => item.id === call.id), tally = h.tally;
        // A tool of an MCP server's, by the name the model was offered it (mcp-link.mjs, app/mcp/offer.mjs), or by one that
        // find_tools gave. The turn's line counts calls by kind, these as "MCP find", "MCP describe", "MCP call": never a
        // name the model wrote.
        const offer = h.mcp?.offer, own = !TOOLS[call.name] && !!offer?.has(call.name), kind = TOOLS[call.name] ? call.name : own ? `MCP ${offer.kind(call.name)}` : "no such tool";
        const result = (content, bad) => ({ type: "tool_result", tool_use_id: call.id, content, ...(bad && { is_error: true }) });
        const failed = (words, state = "error") => { tally.failed[kind] = (tally.failed[kind] ?? 0) + 1; tell.patch(n, { state, result: words, ask: null }); return result(words, true); };
        tally.calls[kind] = (tally.calls[kind] ?? 0) + 1;
        if (signal.aborted) return failed("stopped by the user before it ran", "denied");
        if ((!TOOLS[call.name] && !own) || (call.name === "Show" && !h.showing()) || (call.name === "Look" && !h.looking?.()) || (call.name === "Skill" && !h.picking?.())) return failed(`no such tool: ${call.name}`);
        if (call.name === "Show" && reply.shown) return failed("Show puts one file or page before the user a reply: the first one of this reply is shown, this one is not");
        // Not JSON and not cut by the limit: the model wrote it so, or the engine ended it so because a value held the
        // call format's own closing tag with a tag after it, where a value cannot be told from its end (results/client.md,
        // "Calls the model writes in other shapes"). A value that begins with that line is read whole.
        if (call.bad) return failed(cut ? "the reply's length limit cut this call off before its end, so it was not run. Make the call shorter: a long file goes through Write in parts"
            : "the call's arguments were not valid JSON, so it was not run. Write the call again. If a value in it holds the call format's own closing tag (a line </parameter> with a tag such as <parameter= or </function> after it), the call ended there: write that file in parts, beginning a new part at the </parameter> line");
        // A question of the model's: its options as buttons on the page, and the person's answer, a choice or their own
        // words, is the call's result. Never a permission: "Asks nothing" does not skip it.
        if (call.name === "Ask") {
            const question = String(call.input.question ?? "").trim(), options = choices(call.input.options);
            if (!question || options.length < 2) return failed("Ask needs a question and 2 to 6 options");
            tally.asked++;
            tell.patch(n, { state: "asking", ask: { kind: "choose", question, options, multiple: call.input.multiple === true } });
            const answer = await new Promise(resolve => { h.asks.set(call.id, resolve); signal.addEventListener("abort", () => resolve("deny"), { once: true }); });
            h.asks.delete(call.id);
            if (answer === "deny") return failed("The user did not answer. Go on as you think best, or ask in your reply.", "denied");
            tell.patch(n, { state: "done", ask: null, result: answer });
            return result(`The user's answer: ${answer}`);
        }
        // A background command when as many run as may (host/jobs.mjs): refused before the person is asked.
        if (call.name === "Bash" && call.input.background === true && h.jobs?.full()) return failed(`${MOST} background jobs run already: Stop one first, or run this without background`);
        try {
            // What a server would run: a call_tool that names no tool fails here, before anyone is asked. A tool allowed in
            // this conversation or always is not asked (allow.mjs). Read in the conversation's own folder of background
            // output is not asked (`output`), nor a Look at a page of the working folder's own server or a Show of one
            // (`mine`, their ports: start.mjs).
            const goal = own ? offer.target(call.name, call.input) : null;
            const need = own ? goal && decide("MCP", { server: goal.server, tool: goal.tool, arguments: goal.args }, { ...h.allowed, tools: mcp.allowedHere(), always: mcp.always() })
                : decide(call.name, call.input, { ...h.allowed, output: h.jobs?.place(h.chat.id), ...((call.name === "Look" || call.name === "Show") && { mine: await h.mine(call.input) }) });
            if (need) {
                tally.asked++;
                tell.patch(n, { state: "asking", ask: need });
                const answer = await new Promise(resolve => { h.asks.set(call.id, resolve); signal.addEventListener("abort", () => resolve("deny"), { once: true }); });
                h.asks.delete(call.id);
                if (answer === "deny") {
                    tally.denied++;
                    return failed("The user did not allow this. Do not try to do it another way: go on without it, or ask them.", "denied");
                }
                if (answer === "all") allow(true);
                const a = h.allowed;
                if (answer === "session" && need.session) need.kind === "command" ? a.commands.add(need.key) : need.kind === "tool" ? a.calls.add(need.key)
                    : need.kind === "site" ? a.sites.add(need.key) : need.kind === "read" ? a.folders.push(need.key) : (a.write = true);
                if (need.kind === "tool" && answer === "chat") mcp.allowHere(need.each); // a server's tool, with any arguments, in this conversation
                if (need.kind === "tool" && answer === "always") mcp.allowAlways(need.each); // and in every one, until the person takes it back
            }
            // Before a write or an edit: the file as it is, for its undo and the pane's Changes; the file's path in the
            // folder goes to the row, which opens it in the pane (changes.mjs).
            const kept = own ? null : changes.before(call);
            tell.patch(n, { state: "running", ask: null, ...(kept?.file && { file: kept.file }) });
            let out;
            if (own && goal) {
                // The server's tool, started again first where it has ended (mcp-link.mjs): its text, and its pictures where
                // the model sees them.
                const done = await mcp.call(goal, { signal, through: call.name === offer.runner ? offer.describer : "" });
                if (done.error) return failed(done.text);
                out = { text: done.text, pictures: done.pictures };
            } else if (own) out = offer.local(call.name, call.input); // a search or a description: nothing is called
            else out = await TOOLS[call.name].run(call.input, { ...h.env, signal, chat: h.chat.id, call: call.id });
            const { text, pictures = [], diff, show, after } = typeof out === "string" ? { text: out } : out;
            const undo = !!kept && changes.after(call, kept);
            if (show) { reply.shown = true; tell.emit({ type: "show", show }); } // the page opens it beside the chat, without taking the focus
            const words = after ? text + await after : text; // what a tool learns once its work is done: of a page shown, what went wrong as it loaded (tools/show.mjs)
            tell.patch(n, { state: "done", result: words, ...(diff && { diff }), ...(pictures.length && { pictures: pictures.map(p => p.source) }), ...(undo && { undo: true }) });
            return result(pictures.length ? [{ type: "text", text: words }, ...pictures] : words);
        } catch (e) {
            return failed(e.cause?.message ?? e.message);
        }
    }

    /** A turn: replies and the calls they make, until a reply makes none, the person stops it, or something fails. */
    async function turn() {
        const signal = (h.abort = new AbortController()).signal, t0 = Date.now(), first = h.chat.items.length; // the turn's items begin there
        const tally = (h.tally = { since: t0, requests: 0, written: 0, wrote: 0, calls: {}, failed: {}, asked: 0, denied: 0, compactions: 0, sheds: 0 });
        tell.told();
        tell.working(true);
        try {
            await mcp.prepare(signal); // the MCP servers switched on: started where they are not running, and what is offered of them
            h.resystem?.(); // a skill installed since the last turn, where the model is told of them (start.mjs)
            if (signal.aborted) throw new Error("stopped");
            for (let cuts = 0; ;) {
                const room = await fit(signal), content = [];
                let stop;
                try {
                    stop = await stream({ ...link.base(), max_tokens: room }, signal, content);
                } catch (e) {
                    // A reply that ended half-way keeps what it said; a call it had begun is not run.
                    const said = content.filter(b => b && b.type !== "tool_use" && (b.text || b.thinking));
                    if (said.length) push("assistant", said.map(b => (b.type === "text" ? { type: "text", text: b.text } : { type: "thinking", thinking: b.thinking, signature: b.signature ?? "" })));
                    h.chat.items.forEach((item, n) => item.t === "tool" && ["writing", "waiting"].includes(item.state) && tell.patch(n, { state: "denied", result: "not run: the reply ended before the call was whole", json: null }));
                    throw e;
                }
                const said = content.filter(Boolean).map(b => (b.type === "tool_use" ? { type: "tool_use", id: b.id, name: b.name, input: b.input }
                    : b.type === "text" ? { type: "text", text: b.text } : { type: "thinking", thinking: b.thinking ?? "", signature: b.signature ?? "" }));
                if (said.length) push("assistant", said);
                const calls = content.filter(b => b?.type === "tool_use");
                if (!calls.length) {
                    if (stop === "max_tokens") tell.note("cut", "The reply reached its length limit. Say “go on” to have it continue.");
                    else if (!said.some(b => b.type === "text")) tell.note("cut", "The model ended its reply without an answer.");
                    break;
                }
                // The reply's calls, in their order. Calls that only read and need no question, side by side, run together:
                // a reply's four WebFetches then take as long as the slowest of them, not as their sum (in one session 27
                // of 73 replies made 2 to 4 calls, 4 of them 2 to 4 WebFetches and nothing else). What writes, runs a command or is asked
                // about keeps its place: it starts when the calls before it have ended.
                const results = [], reply = {};
                const free = call => { try { return TOGETHER.has(call.name) && !call.bad && decide(call.name, call.input, { ...h.allowed, output: h.jobs?.place(h.chat.id) }) === null; } catch { return false; } };
                for (let i = 0, j; i < calls.length; i = j) {
                    for (j = i + 1; free(calls[i]) && j < calls.length && free(calls[j]);) j++;
                    results.push(...await Promise.all(calls.slice(i, j).map(call => act(call, signal, stop === "max_tokens" && call === calls.at(-1), reply))));
                }
                // A background job that has ended since the model was last told: a line with this step's last result.
                const ended = h.jobs?.told(h.chat.id);
                if (ended) { const r = results.at(-1); r.content = typeof r.content === "string" ? `${r.content}${r.content.endsWith("\n") ? "\n" : "\n\n"}${ended}` : [...r.content, { type: "text", text: ended }]; }
                push("user", results);
                chats.save();
                if (signal.aborted) throw new Error("stopped");
                if ((cuts = stop === "max_tokens" ? cuts + 1 : 0) === 3) throw new Error("Three replies in a row reached the length limit inside a call. Ask for smaller steps.");
            }
        } catch (e) {
            tally.how = signal.aborted ? "stopped" : "failed";
            if (signal.aborted) tell.note("stopped", "Stopped.");
            else tell.note("error", /fetch failed|ECONNREFUSED|terminated/.test(e.message) ? `The engine does not answer. If it has stopped, ${h.app ? "start it again on the Engine screen" : "close this window and launch again"}.` : e.message);
        } finally {
            // The turn's end, whatever comes of its last save or its lines: the host is no longer busy, and the next
            // message, Stop and New conversation work (a save that fails is the page's note: chats.mjs).
            try {
                if (h.settle) settled({});
                // A reply stopped half-way has no usage: what the engine's log said of it last is what it wrote.
                const live = h.status.live();
                if (h.flying && live.id === h.flying.id) tally.written += live.written;
                if (h.flying?.begun) tally.wrote += Date.now() - h.flying.begun;
                h.flying = null;
                [tally.how, tally.took] = [tally.how ?? "done", Date.now() - t0];
                const calls = Object.entries(tally.calls).map(([name, times]) => `${name} ${times}${tally.failed[name] ? ` (${tally.failed[name]} failed)` : ""}`).join(", ") || "none";
                const line = `turn: ${tally.requests} requests, ${tally.written} tokens written in ${(tally.wrote / 1000).toFixed(1)} s, calls: ${calls}; ${tally.asked} asked, `
                    + `${tally.denied} denied, ${tally.compactions} compactions, ${tally.sheds} sheds, ${h.used} tokens held, ${(tally.took / 1000).toFixed(1)} s`;
                h.log(line);
                keep?.take(line + "\n"); // and in the conversation's log, among the engine's lines (chat-log.mjs)
                // The turn's end on its last item, which the page shows under it: when it ended, how long it took, and the tokens
                // its replies wrote in how long, for their speed. Kept with the conversation.
                if (h.chat.items.length > first) tell.patch(h.chat.items.length - 1, { end: { at: Date.now(), took: tally.took, written: tally.written, wrote: tally.wrote } });
                chats.save();
            } finally {
                h.abort = null;
                try { tell.told(); } catch {} // before the end of `busy`, so that the page's line goes from the turn's story straight to its last words
                tell.working(false);
            }
        }
    }

    return { turn, allow, push };
}
