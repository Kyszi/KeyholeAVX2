// A client of one MCP server, of its tools alone: it finds which revision of the protocol the server speaks, takes its
// list of tools and keeps it as the server changes it, calls a tool, and stops a call. Over a program's standard input
// and output, streamable HTTP, or the older HTTP with SSE (wire.mjs).
//
// The revision 2026-07-28 has no hello: each request names the revision and what the client offers in its `_meta`, and
// a server says what it speaks when it is asked (server/discover). The revisions before it begin with a hello
// (initialize). A server is asked server/discover first; one that answers it with the newest revision is spoken to so,
// and one that answers otherwise (an older server has no such method), or not in time, gets the hello. Over HTTP an
// older server that refuses the POSTs of streamable HTTP is reached by its older transport. The client offers the
// server nothing of its own (no sampling, no roots, no questions to the person): a ping of an older server is
// answered, any other request of its is "not offered", and a call that asks a question back fails in words.
import { VERSION } from "../version.mjs";
import { olderSse, refused, stdio, streamable } from "./wire.mjs";

export const NEWEST = "2026-07-28"; // the revision without the hello
export const OLDER = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]; // those with it, newest first
export const SPOKEN = [NEWEST, ...OLDER];
export const START = 60, CALL = 600; // seconds for a start (the server's answer and its list of tools), and for a call
const NUDGE = 10; // seconds after which a program that has not answered server/discover gets the hello as well
const ROUNDS = 8; // the calls again that a tool may ask for (a call answered "input_required" with a state of its own)
const PAGES = 100, MOST = 5000; // the pages of a list of tools, and its tools, at most
const KEY = { version: "io.modelcontextprotocol/protocolVersion", offers: "io.modelcontextprotocol/clientCapabilities", client: "io.modelcontextprotocol/clientInfo" };
const NEWER_ERRORS = [-32022, -32021, -32020]; // the newest revision's own refusals: a server that gives one speaks it

/** A header's value as the newest revision sends one: as it is where it is plain ASCII, else in base64 between its
 *  marks. */
const headed = v => (/^[\x21-\x7e](?:[\x20-\x7e]*[\x21-\x7e])?$/.test(v) ? v : `=?base64?${Buffer.from(v, "utf8").toString("base64")}?=`);
/** The arguments a tool's schema marks for headers (x-mcp-header), which a server of the newest revision over HTTP reads
 *  there; and whether the marks are as that revision allows (a tool whose marks are not is left out of its list). */
const marked = t => Object.entries(t?.inputSchema?.properties ?? {}).filter(([, p]) => p && typeof p === "object" && p["x-mcp-header"] !== undefined);
const markedWell = t => marked(t).every(([, p]) => typeof p["x-mcp-header"] === "string" && /^[A-Za-z0-9-]{1,64}$/.test(p["x-mcp-header"]) && ["string", "integer", "boolean"].includes(p.type));

/** Starts a server (`server`: an entry as config.mjs's `expand` gives it), finds its revision and takes its list of
 *  tools. Gives the link: its revision, how it is reached (`kind`), its instructions and tools, `call`, `alive`,
 *  `close`, and the process's id for a program. `changed` is told when the server has changed its list (and `tools`
 *  holds the new one), `ended` once, with why, when the server is gone. `nudge`: the seconds after which a program that
 *  has not answered the discovery gets the hello as well (NUDGE; the checks set less). */
export async function connect(server, { cwd = process.cwd(), seconds = START, nudge = NUDGE, changed = () => {}, ended = () => {} } = {}) {
    const waiting = new Map(), client = { name: "keyhole", version: VERSION };
    let last = 0, gone = "", closed = false, era = "", version = "", session = "", offers = {}, tools = [], instructions = "", wire, listening = null, refreshing = null, again = false;
    const end = why => {
        if (gone) return;
        gone = why;
        for (const w of waiting.values()) w.fail(Object.assign(new Error(why), { gone: true }));
        waiting.clear();
        listening?.abort();
        if (era) ended(why);
    };
    const take = m => {
        if (m.method !== undefined) {
            if (m.id !== undefined && m.id !== null) { // a request of the server's: a ping is answered, the rest are not offered
                const answer = m.method === "ping" ? { result: {} } : { error: { code: -32601, message: "this client offers no " + String(m.method).slice(0, 80) } };
                deliver({ jsonrpc: "2.0", id: m.id, ...answer }).catch(() => {});
            } else if (m.method === "notifications/tools/list_changed") refresh();
            return;
        }
        const w = waiting.get(m.id);
        if (!w) return;
        waiting.delete(m.id);
        if (m.error) w.fail(Object.assign(new Error(String(m.error.message ?? "an error").slice(0, 500)), { code: m.error.code, data: m.error.data }));
        else w.done(m.result ?? {});
    };
    const reach = kind => (wire = kind === "stdio" ? stdio(server, { cwd, take, ended: end }) : kind === "sse" ? olderSse(server, { take, ended: end }) : streamable(server, { take, ended: end }));
    reach(server.kind);

    /** The headers of a message over streamable HTTP: the newest revision's (its revision, the method, the tool and the
     *  arguments its schema marks), or an older one's (its revision once agreed, and its session). */
    function headers(message, newer) {
        if (newer) {
            const out = { "mcp-protocol-version": NEWEST, ...(message.method && { "mcp-method": message.method }) };
            if (message.method === "tools/call") {
                out["mcp-name"] = headed(String(message.params?.name ?? ""));
                const t = tools.find(x => x.name === message.params?.name), a = message.params?.arguments ?? {};
                for (const [key, p] of marked(t)) if (["string", "number", "boolean"].includes(typeof a[key])) out[`mcp-param-${p["x-mcp-header"].toLowerCase()}`] = headed(String(a[key]));
            }
            return out;
        }
        return { ...(version && { "mcp-protocol-version": version }), ...(session && { "mcp-session-id": session }) };
    }
    /** Sends one message as the server is reached. Over streamable HTTP the answer comes in the POST's own answer; where
     *  that ends before it, a server of 2025-11-25 is asked again for the rest of its stream (GET, with the last event's
     *  id, after the wait it asked for), as long as the request waits. */
    async function deliver(message, { signal, newer = era === "newest" } = {}) {
        if (wire.kind !== "http") return wire.send(message);
        const said = await wire.post(message, { headers: headers(message, newer), signal });
        if (message.method === "initialize" && said.status < 300) session = said.headers.get("mcp-session-id") ?? "";
        if (said.status === 404 && session && message.method !== "initialize") { session = ""; end("its session has ended (HTTP 404): it is started again at the next need"); throw refused(404); }
        const asks = message.method !== undefined && message.id !== undefined;
        if (said.status >= 400) { if (asks && !waiting.has(message.id)) return; throw refused(said.status, said.text); } // answered in the protocol's words, or not
        for (let next = said; asks && waiting.has(message.id) && next.stream && next.last !== undefined && era === "older" && version === OLDER[0];) {
            await new Promise(resolve => setTimeout(resolve, Math.min(next.retry ?? 1000, 30000)));
            if (!waiting.has(message.id) || signal?.aborted) return;
            next = await wire.listen({ ...headers(message, false), "last-event-id": next.last }, signal);
            if (next.status >= 400) break;
        }
        if (asks && waiting.has(message.id)) throw new Error("its answer's stream ended before the answer");
    }

    /** One request, answered within `limit` seconds (none for a subscription's). Stopped (`signal`) or out of time, the
     *  server is told as its revision has it: notifications/cancelled, and over streamable HTTP of the newest revision
     *  the end of the request's own stream. A hello is never cancelled. `newer`: with the newest revision's `_meta`. */
    function request(method, params, { limit = seconds, signal, newer = era === "newest" } = {}) {
        return new Promise((resolve, reject) => {
            if (gone) return reject(Object.assign(new Error(gone), { gone: true }));
            const id = ++last, own = new AbortController();
            const meta = newer && { _meta: { ...(params?._meta ?? {}), [KEY.version]: NEWEST, [KEY.offers]: {}, [KEY.client]: client } };
            const settle = () => { clearTimeout(timer); signal?.removeEventListener("abort", stop); waiting.delete(id); };
            const cancel = reason => {
                if (method === "initialize" || method === "server/discover") return own.abort();
                if (wire.kind !== "http" || !newer) deliver({ jsonrpc: "2.0", method: "notifications/cancelled", params: { requestId: id, reason } }, { newer }).catch(() => {});
                own.abort();
            };
            const stop = () => { settle(); cancel("stopped by the user"); reject(new Error("stopped by the user")); };
            const timer = Number.isFinite(limit) ? setTimeout(() => { settle(); cancel(`no answer in ${limit} s`); reject(Object.assign(new Error(`no answer in ${limit} s`), { timeout: limit })); }, limit * 1000) : null;
            waiting.set(id, { done: v => { settle(); resolve(v); }, fail: e => { settle(); reject(e); } });
            signal?.addEventListener("abort", stop, { once: true });
            deliver({ jsonrpc: "2.0", id, method, ...((params || meta) && { params: { ...(params ?? {}), ...meta } }) }, { signal: own.signal, newer }).catch(e => {
                if (!waiting.has(id)) return;
                waiting.get(id).fail(e.name === "AbortError" ? new Error("stopped") : e);
            });
            if (signal?.aborted) stop();
        });
    }

    /** The hello of the revisions before the newest; over HTTP, where the server refuses streamable HTTP's POST, by the
     *  older transport. Gives what the server said; `older` takes it. */
    async function hello() {
        const ask = () => request("initialize", { protocolVersion: OLDER[0], capabilities: {}, clientInfo: client }, { newer: false });
        try { return await ask(); } catch (e) {
            if (wire.kind !== "http" || ![400, 404, 405].includes(e.http) || server.kind === "sse") throw e;
            await wire.close();
            reach("sse");
            return ask();
        }
    }
    async function older(said) {
        if (!OLDER.includes(said?.protocolVersion)) throw new Error(`it speaks the protocol's version ${String(said?.protocolVersion).slice(0, 40)}, and this client ${SPOKEN.join(", ")}`);
        [era, version, offers, instructions] = ["older", said.protocolVersion, said.capabilities ?? {}, said.instructions];
        await deliver({ jsonrpc: "2.0", method: "notifications/initialized" });
    }
    const newest = said => { [era, version, offers, instructions] = ["newest", NEWEST, said?.capabilities ?? { tools: {} }, said?.instructions]; };
    /** Which revision the server speaks: server/discover first, the hello where the answer is not the newest
     *  revision's. A program that has not answered in NUDGE s (a server of an older revision may say nothing to a
     *  method it lacks) gets the hello as well, and the first answer that settles it is taken. */
    async function find() {
        if (wire.kind === "sse") { await wire.ready; return older(await hello()); }
        const discovered = request("server/discover", {}, { newer: true }).then(said => ({ said }), e => ({ e }));
        let timer, first = await Promise.race([discovered, wire.kind === "stdio" ? new Promise(resolve => (timer = setTimeout(resolve, nudge * 1000, null))) : discovered]), nudged = null;
        clearTimeout(timer);
        if (!first) { // no answer yet: the hello as well, and whichever is answered first
            nudged = hello().then(said => ({ said }), e => ({ e }));
            first = await Promise.race([discovered, nudged.then(r => ({ ...r, hello: true }))]);
            if (first.hello && first.said) return older(first.said);
            if (first.hello) first = await discovered; // the hello was refused: the discovery decides
        }
        const { said, e } = first;
        if (said) {
            const versions = Array.isArray(said.supportedVersions) ? said.supportedVersions : [];
            if (versions.includes(NEWEST)) return newest(said);
            if (!OLDER.some(v => versions.includes(v))) throw new Error(`it speaks the protocol's versions ${versions.join(", ").slice(0, 80) || "(none named)"}, and this client ${SPOKEN.join(", ")}`);
        } else {
            if (e.gone || e.auth || e.unreached || (e.timeout && !nudged)) throw e;
            const supported = Array.isArray(e.data?.supported) ? e.data.supported : null;
            if (e.code === -32022 && supported && !supported.some(v => SPOKEN.includes(v))) throw new Error(`it speaks the protocol's versions ${supported.join(", ").slice(0, 80)}, and this client ${SPOKEN.join(", ")}`);
            if (NEWER_ERRORS.includes(e.code) && !(supported && !supported.includes(NEWEST))) return newest(null); // it speaks the newest, and refused the discovery for a reason of its own
        }
        const said2 = nudged ? await nudged : await hello().then(s => ({ said: s }), x => ({ e: x }));
        if (said2.e) throw said2.e;
        return older(said2.said);
    }

    /** The server's list of tools, page by page: each tool once, by its name. A server of the newest revision over HTTP
     *  that marks an argument for a header in a way the revision does not allow has that tool left out. */
    async function list() {
        const found = [], names = new Set();
        for (let cursor, pages = 0; offers.tools && pages < PAGES && found.length < MOST; pages++) {
            const page = await request("tools/list", cursor ? { cursor } : undefined);
            for (const t of Array.isArray(page?.tools) ? page.tools : []) {
                if (typeof t?.name !== "string" || !t.name || names.has(t.name) || (era === "newest" && wire.kind === "http" && !markedWell(t))) continue;
                found.push(t);
                names.add(t.name);
            }
            if (typeof page?.nextCursor !== "string" || !page.nextCursor) break;
            cursor = page.nextCursor;
        }
        return found;
    }
    /** The list again, once the server says it has changed: one asking at a time, and one more after it where the server
     *  said so again meanwhile. */
    function refresh() {
        if (refreshing) { again = true; return; }
        refreshing = (async () => {
            do {
                again = false;
                try { tools = await list(); changed(); } catch {}
            } while (again && !gone);
        })().finally(() => (refreshing = null));
    }
    /** The server's word when its list changes: from a server of the newest revision, a subscription (its notices come on
     *  the subscription's own stream, or among a program's messages), opened again where it ends while the server is
     *  kept; from an older one over streamable HTTP, its GET stream, where it has one. A program of an older revision
     *  says so among its messages, and the older SSE on its stream. */
    function follow() {
        if (!offers.tools?.listChanged || (era === "older" && wire.kind !== "http")) return;
        listening = new AbortController();
        const { signal } = listening;
        (async () => {
            for (let tries = 0; !gone && !signal.aborted; tries++) {
                const t0 = Date.now();
                try {
                    if (era === "newest") await request("subscriptions/listen", { notifications: { toolsListChanged: true } }, { limit: Infinity, signal });
                    else if ((await wire.listen(headers({}, false), signal)).status >= 400) return; // no stream of its own
                } catch (e) { if (e.code === -32601 || e.code === -32602) return; } // no subscription of its own, though it said its list may change
                if (gone || signal.aborted) return;
                if (Date.now() - t0 > 60000) tries = 0; // it held a while: no wait to speak of
                await new Promise(resolve => setTimeout(resolve, Math.min(1000 * 2 ** tries, 30000)));
                if (!gone && !signal.aborted) refresh(); // a change may have come while it was not listened to
            }
        })();
    }

    /** A call of a tool. A server of the newest revision may answer "input_required": with questions for the person or a
     *  model (which this client does not answer: the call fails in words), or with a state of its own, which is sent back
     *  in a new request, ROUNDS times at most. */
    async function call(tool, args, { signal, limit = CALL } = {}) {
        let params = { name: tool, arguments: args };
        for (let round = 0; ; round++) {
            const said = await request("tools/call", params, { signal, limit });
            if (said?.resultType === undefined || said.resultType === "complete") return said;
            if (said.resultType !== "input_required") throw new Error(`its answer is of a kind this client does not know (${String(said.resultType).slice(0, 40)})`);
            const asks = said.inputRequests && (Array.isArray(said.inputRequests) ? said.inputRequests.length : Object.keys(said.inputRequests).length);
            if (asks) throw new Error("the tool asked a question back (a choice of the person's, a reply of a model, or this PC's folders), which this client does not answer");
            if (said.requestState === undefined) throw new Error("the tool asked for more and said nothing of what");
            if (round >= ROUNDS) throw new Error(`the tool asked to be called again more than ${ROUNDS} times`);
            params = { name: tool, arguments: args, requestState: said.requestState };
        }
    }

    async function close() {
        if (closed) return;
        closed = true;
        listening?.abort();
        if (era === "older" && wire.kind === "http" && session) await wire.remove(headers({}, false));
        end("it was ended");
        await wire.close();
    }
    try {
        await find();
        tools = await list();
        if (gone) throw new Error(gone);
        follow();
        return {
            version, era, get kind() { return wire.kind; }, instructions: typeof instructions === "string" ? instructions : "", get tools() { return tools; }, pid: wire.pid,
            call, alive: () => !gone, close, why: () => gone,
        };
    } catch (e) {
        const why = gone || e.message;
        await close(); // a start that failed leaves no process behind
        throw Object.assign(new Error(e.timeout ? `it gave no answer in ${e.timeout} s` : /^it ended \(exit status/.test(why) ? `${why} before it answered: its command, run in a terminal, says why` : why), { auth: e.auth });
    }
}
