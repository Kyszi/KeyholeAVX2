// The ways an MCP server is reached (client.mjs speaks the protocol over them): a program on this PC, by its standard
// input and output, one JSON-RPC message a line; a server on the web by the protocol's streamable HTTP, each message
// a POST answered with JSON or with a stream of events (SSE); and a server on the web by the older transport of the
// protocol's first revision, a stream of events from a GET that names where messages are POSTed. Each gives every
// message it receives to `take`, and says once through `ended` why it is gone. Node's own modules only.
import { spawn } from "node:child_process";
import path from "node:path";
import { WINDOWS } from "../common.mjs";

const BIG = 64e6; // the most characters of one line or one event this client holds

/** The events of a stream of server-sent events (SSE), as { event, data, id }, and { retry } where the server says
 *  how long to wait before the next connection. Comment lines (keep-alives) are passed over. */
export async function* events(body) {
    const decoder = new TextDecoder();
    let held = "", data = [], event = "", id;
    for await (const chunk of body) {
        held += decoder.decode(chunk, { stream: true });
        for (let at; (at = held.search(/\r\n|\r|\n/)) >= 0;) {
            if (held[at] === "\r" && at === held.length - 1) break; // a \r\n parted between two pieces: the next tells
            const line = held.slice(0, at);
            held = held.slice(at + (held[at] === "\r" && held[at + 1] === "\n" ? 2 : 1));
            if (line === "") {
                if (data.length) yield { event: event || "message", data: data.join("\n"), id };
                [data, event] = [[], ""];
                continue;
            }
            if (line.startsWith(":")) continue;
            const colon = line.indexOf(":"), field = colon < 0 ? line : line.slice(0, colon);
            let value = colon < 0 ? "" : line.slice(colon + 1);
            if (value.startsWith(" ")) value = value.slice(1);
            if (field === "data") data.push(value);
            else if (field === "event") event = value;
            else if (field === "id" && !value.includes("\0")) id = value;
            else if (field === "retry" && /^\d{1,9}$/.test(value)) yield { retry: +value };
        }
        if (held.length + data.reduce((n, d) => n + d.length, 0) > BIG) throw new Error("it wrote an event of more than 64 MB");
    }
}

/** An answer's body as text, BIG characters at most: a server that sends more is refused, not held. */
async function text(res) {
    const decoder = new TextDecoder();
    let out = "";
    for await (const chunk of res.body ?? []) {
        out += decoder.decode(chunk, { stream: true });
        if (out.length > BIG) { res.body.cancel().catch(() => {}); throw new Error("it sent an answer of more than 64 MB"); }
    }
    return out + decoder.decode();
}

/** The messages of a text: one JSON-RPC message, or a list of them (a batch of the protocol's 2025-03-26), or none. */
export function messages(text) {
    let m;
    try { m = JSON.parse(text); } catch { return []; }
    return (Array.isArray(m) ? m : [m]).filter(x => x && typeof x === "object" && !Array.isArray(x));
}

/** A program on this PC, started as its entry says: the command and its arguments as a list, with no shell around
 *  them, in the working folder `cwd`, with this process's environment without what is Keyhole's own or a client's
 *  (KEYHOLE_*, ANTHROPIC_*, CLAUDE*, as a command of the chat window has it) and the entry's env. What it writes to its
 *  standard error goes nowhere: a server may write its keys there. */
export function stdio(server, { cwd, take, ended }) {
    const env = { ...Object.fromEntries(Object.entries(process.env).filter(([name]) => !/^(KEYHOLE_|ANTHROPIC_|CLAUDE)/i.test(name))), ...server.env };
    let child, gone = "", held = "";
    const end = why => { if (!gone) { gone = why; ended(why); } };
    // On Windows a script of npm's or Python's (npx, uvx, a .cmd) is no program: Claude Code's own advice is the entry
    // `cmd` with `/c` first (the app's own list does that by itself, config.mjs).
    const script = path.basename(server.command), cmd = WINDOWS && /^(npx|npm|pnpm|yarn|bunx|uvx|[^\\/]*\.(cmd|bat))$/i.test(script)
        ? `; on Windows such a command is started as "command": "cmd", "args": ["/c", "${script}", ...]` : "";
    try {
        child = spawn(server.command, server.args, { cwd, env, stdio: ["pipe", "pipe", "ignore"], windowsHide: true });
    } catch (e) { // Windows refuses a .cmd without a shell at once (EINVAL)
        queueMicrotask(() => end(`it could not be started (${e.code ?? e.message})${cmd}`));
        return { kind: "stdio", pid: undefined, send: async () => {}, close: async () => end("it was ended") };
    }
    const exited = new Promise(resolve => child.once("exit", resolve).once("error", resolve));
    const kill = () => {
        if (child.exitCode !== null || child.signalCode !== null || !child.pid) return;
        if (WINDOWS) spawn("taskkill", ["/F", "/T", "/PID", String(child.pid)], { stdio: "ignore", windowsHide: true }).on("error", () => {});
        else child.kill("SIGKILL");
    };
    child.on("error", e => end(e.code === "ENOENT" ? `its command was not found (${server.command})${cmd}` : `it could not be started (${e.code ?? e.message})${cmd}`));
    child.on("exit", code => setTimeout(() => end(`it ended (exit status ${code ?? "none"})`), 200)); // what it wrote last is read first
    child.stdin.on("error", () => {});
    child.stdout.setEncoding("utf8").on("data", chunk => {
        held += chunk;
        for (let at; (at = held.indexOf("\n")) >= 0;) {
            const line = held.slice(0, at);
            held = held.slice(at + 1);
            for (const m of messages(line)) take(m);
        }
        if (held.length > BIG) { end("it wrote a line of more than 64 MB"); kill(); }
    });
    return {
        kind: "stdio", pid: child.pid,
        send: async message => { if (!gone) child.stdin.write(JSON.stringify(message) + "\n"); },
        /** The protocol's way to end a server on stdio is the end of its input; one still there 2 s later is killed with
         *  all it started. */
        close() {
            end("it was ended");
            child.stdin.end();
            const timer = setTimeout(kill, 2000);
            return exited.then(() => clearTimeout(timer));
        },
    };
}

/** A failure of HTTP in words: the status, and for a refusal of a sign-in what this app does not do. */
export function refused(status, text = "") {
    const said = String(text).replace(/\s+/g, " ").trim().slice(0, 200);
    if (status === 401) return Object.assign(new Error("it asks for a sign-in (HTTP 401), and this app does not sign in to servers (OAuth): give it a key in a header, where the server takes one"), { http: status, auth: true });
    if (status === 403) return Object.assign(new Error(`it refused the request (HTTP 403${said ? `: ${said}` : ""}): its key may be wrong or lack a right`), { http: status, auth: true });
    return Object.assign(new Error(`it answered HTTP ${status}${said ? `: ${said}` : ""}`), { http: status });
}
/** A failure to reach a server at all, in words: what Node's fetch says beneath "fetch failed". */
export const unreached = e => Object.assign(new Error(`it could not be reached (${e?.cause?.code ?? e?.cause?.message ?? e?.message ?? "no answer"})`), { unreached: true });

/** A request that follows a redirect only to the same origin: a server's key goes to its own address and to no other. */
async function fetchHere(url, init, hops = 3) {
    for (let at = new URL(url), i = 0; ; i++) {
        let res;
        try { res = await fetch(at, { ...init, redirect: "manual" }); } catch (e) { if (e.name === "AbortError" || init.signal?.aborted) throw e; throw unreached(e); }
        if (res.status < 300 || res.status >= 400 || res.status === 304) return { res, at };
        res.body?.cancel().catch(() => {});
        const to = res.headers.get("location"), next = to ? new URL(to, at) : null;
        if (!next || next.origin !== at.origin || i >= hops) throw Object.assign(new Error(`it sent the request elsewhere (HTTP ${res.status}${next && next.origin !== at.origin ? `, to ${next.origin}` : ""}), and its key goes to its own address alone`), { http: res.status });
        at = next;
    }
}

/** Reads an answer's body: JSON (one message or a list), or a stream of events whose data are messages, each given to
 *  `take` as it comes. Gives the last event's id and the wait the server asked for before a new connection, if any. */
async function read(res, take) {
    const type = res.headers.get("content-type") ?? "";
    if (/text\/event-stream/i.test(type)) {
        let last, retry;
        for await (const e of events(res.body)) {
            if (e.retry !== undefined) { retry = e.retry; continue; }
            if (e.id !== undefined) last = e.id;
            if (e.event === "message") for (const m of messages(e.data)) take(m);
        }
        return { last, retry, stream: true };
    }
    for (const m of messages(await text(res))) take(m);
    return { stream: false };
}

/** A server on the web by streamable HTTP. `post` sends one message and gives the answer's status, its headers, its
 *  text where it held no message, and what `read` gives; `listen` opens the GET stream an older server sends its own
 *  messages on (405 where it has none); `remove` ends an older server's session. Every request carries the entry's
 *  headers, and is ended by `close`. */
export function streamable(server, { take }) {
    const open = new Set(); // every request's controller, ended by close
    const base = { ...server.headers };
    async function exchange(method, headers, body, signal) {
        const own = new AbortController(), stop = () => own.abort();
        open.add(own);
        signal?.addEventListener("abort", stop, { once: true });
        try {
            const { res } = await fetchHere(server.url, { method, headers: { ...base, ...headers }, body, signal: own.signal });
            const json = /json/i.test(res.headers.get("content-type") ?? "");
            if (res.status >= 400) {
                const said = await text(res).catch(() => ""), answered = messages(json ? said : "");
                for (const m of answered) take(m); // a refusal in the protocol's words (its error, and the request's id where it names it)
                return { status: res.status, headers: res.headers, text: answered.find(m => m.error)?.error?.message ?? said };
            }
            const got = res.status === 202 || res.status === 204 ? { stream: false } : await read(res, take);
            return { status: res.status, headers: res.headers, ...got };
        } finally {
            signal?.removeEventListener("abort", stop);
            open.delete(own);
        }
    }
    return {
        kind: "http",
        post: (message, { headers = {}, signal } = {}) => exchange("POST", { "content-type": "application/json", accept: "application/json, text/event-stream", ...headers }, JSON.stringify(message), signal),
        listen: (headers = {}, signal) => exchange("GET", { accept: "text/event-stream", ...headers }, undefined, signal),
        remove: headers => exchange("DELETE", headers, undefined, AbortSignal.timeout(3000)).catch(() => {}), // a session's end, which a server gone silent does not hold up
        async close() { for (const c of open) c.abort(); },
    };
}

/** A server on the web by the older transport (HTTP with SSE, of the protocol's revision 2024-11-05): a GET of its
 *  address opens a stream whose first event, "endpoint", names where messages are POSTed (an address of the same
 *  origin, so that its key goes nowhere else); its own messages come on that stream. `ready` resolves once that
 *  address is known. */
export function olderSse(server, { take, ended }) {
    const stop = new AbortController(), home = new URL(server.url);
    let gone = "", found, lost;
    const where = new Promise((resolve, reject) => { [found, lost] = [resolve, reject]; });
    where.catch(() => {});
    const end = why => { if (!gone) { gone = why; lost(new Error(why)); ended(why); stop.abort(); } };
    (async () => {
        const { res } = await fetchHere(home, { headers: { ...server.headers, accept: "text/event-stream" }, signal: stop.signal });
        if (res.status >= 400) throw refused(res.status, await text(res).catch(() => ""));
        if (!/text\/event-stream/i.test(res.headers.get("content-type") ?? "")) throw new Error("its address gives no stream of events (SSE)");
        for await (const e of events(res.body)) {
            if (e.event === "endpoint") {
                let to = null;
                try { to = new URL(e.data.trim(), home); } catch {}
                if (!to || to.origin !== home.origin) throw new Error("it names another server to send its messages to, and its key goes to its own address alone");
                found(to);
            } else if (e.event === "message") for (const m of messages(e.data)) take(m);
        }
        throw new Error("its stream of events ended");
    })().catch(e => end(stop.signal.aborted && !gone ? "it was ended" : e.message));
    return {
        kind: "sse", ready: where,
        async send(message) {
            const to = await where;
            const { res } = await fetchHere(to, { method: "POST", headers: { ...server.headers, "content-type": "application/json" }, body: JSON.stringify(message) });
            const said = await text(res).catch(() => "");
            if (res.status >= 400) throw refused(res.status, said);
        },
        async close() { end("it was ended"); },
    };
}
