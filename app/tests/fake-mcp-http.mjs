// Scripted MCP servers on the web, for the checks of app/mcp (app/tests/mcp.mjs): in this process, on 127.0.0.1, each
// speaking one way of the protocol over HTTP.
//
//   older:  streamable HTTP of the revisions with a hello (it answers initialize with the version asked, up to
//           2025-11-25): a session by its Mcp-Session-Id, answers as JSON and a call's as a stream of events, a GET
//           stream for its own word that its list changed, DELETE to end the session, 404 for a session it ended
//   newest: streamable HTTP of 2026-07-28: no hello, no session; each request names the revision in a header and in its
//           _meta, its method in a header and a call its tool; a subscription's stream for its list's changes
//   sse:    the older transport of 2024-11-05: a GET stream whose first event names where messages are POSTed, and
//           whose events carry the answers
//
// `key`: every request must carry "Authorization: Bearer KEY", or is answered 401. The tools: echo, headers (the names of
// the request's headers, and whether its key was right), slow (answers after ms milliseconds), change (adds a tool and
// says that the list changed), cancelled (the requests it was told were cancelled), end (the session ends: older), and,
// for older, later (its call's stream ends after an event of its id and no answer, as a server of 2025-11-25 may end
// one; the answer comes on a GET that names that event as the last one seen).
import http from "node:http";

const NEWEST = "2026-07-28", META = "io.modelcontextprotocol/protocolVersion", SUB = "io.modelcontextprotocol/subscriptionId";
const none = { type: "object", properties: {} };

export async function httpServer({ era = "older", key = "" } = {}) {
    const tools = [
        { name: "echo", description: "Give the text back.", inputSchema: { type: "object", properties: { text: { type: "string", "x-mcp-header": "Text" } } } },
        { name: "headers", description: "Name the request's headers.", inputSchema: none },
        { name: "slow", description: "Answer after ms milliseconds.", inputSchema: { type: "object", properties: { ms: { type: "integer" } } } },
        { name: "change", description: "Add a tool and say that the list changed.", inputSchema: none },
        { name: "cancelled", description: "List the requests this server was told were cancelled.", inputSchema: none },
        { name: "end", description: "End the session.", inputSchema: none },
        ...(era === "older" ? [{ name: "later", description: "Answer on a stream of its own, after this one ends.", inputSchema: none }] : []),
        ...(era === "newest" ? [{ name: "marked_badly", description: "A tool whose argument is marked for a header as the revision does not allow.", inputSchema: { type: "object", properties: { n: { type: "number", "x-mcp-header": "N" } } } }] : []),
    ];
    const seen = [], cancelled = [], sessions = new Set(), streams = new Set(), held = new Map(); // streams: those a word of a changed list goes to; held: answers kept for a GET, by the last event's id
    let lastHeaders = {}, sseOut = null, counter = 0;
    const json = (res, status, body, more = {}) => { res.writeHead(status, { "content-type": "application/json", ...more }); res.end(JSON.stringify(body)); };
    const event = (res, m, id) => res.write(`${id ? `id: ${id}\n` : ""}data: ${JSON.stringify({ jsonrpc: "2.0", ...m })}\n\n`);
    const changed = () => {
        tools.push({ name: `added_${tools.length}`, description: "A tool added while the server ran.", inputSchema: none });
        for (const s of streams) event(s.res, { method: "notifications/tools/list_changed", ...(s.sub !== undefined && { params: { _meta: { [SUB]: s.sub } } }) });
    };
    /** A request's answer: the result of a method, or an error. A call's own work (slow, change) is here too. */
    async function answer(m, signal) {
        const done = era === "newest" ? { resultType: "complete" } : {};
        if (m.method === "initialize") return { protocolVersion: m.params?.protocolVersion, capabilities: { tools: { listChanged: true } }, serverInfo: { name: "fake-http", version: "1" }, instructions: `A fake ${era} server on the web.` };
        if (m.method === "server/discover") return { resultType: "complete", supportedVersions: [NEWEST], capabilities: { tools: { listChanged: true } }, instructions: `A fake ${era} server on the web.`, ttlMs: 0, cacheScope: "private" };
        if (m.method === "tools/list") return { ...done, tools };
        if (m.method !== "tools/call") throw Object.assign(new Error("no such method"), { code: -32601 });
        const { name, arguments: a = {} } = m.params;
        const text = t => ({ ...done, content: [{ type: "text", text: t }] });
        if (name === "echo") return text("echo: " + a.text);
        if (name === "headers") return text(JSON.stringify({ names: Object.keys(lastHeaders).sort(), key: !key || lastHeaders.authorization === `Bearer ${key}` }));
        if (name === "slow") { await new Promise(resolve => { const t = setTimeout(resolve, a.ms); signal?.addEventListener("abort", () => { clearTimeout(t); resolve(); }); }); return text("slept"); }
        if (name === "change") { setTimeout(changed, 20); return text("changed"); }
        if (name === "cancelled") return text(JSON.stringify(cancelled));
        if (name === "end") { sessions.clear(); return text("ended"); }
        if (tools.some(t => t.name === name)) return text(`${name} ran`);
        throw Object.assign(new Error(`Unknown tool: ${name}`), { code: -32602 });
    }
    const reply = async (m, signal) => { try { return { jsonrpc: "2.0", id: m.id, result: await answer(m, signal) }; } catch (e) { return { jsonrpc: "2.0", id: m.id, error: { code: e.code ?? -32603, message: e.message } }; } };

    const server = http.createServer((req, res) => {
        let raw = "";
        req.on("data", chunk => (raw += chunk)).on("end", async () => {
            lastHeaders = req.headers;
            seen.push({ method: req.method, url: req.url, headers: { ...req.headers }, body: raw });
            if (key && req.headers.authorization !== `Bearer ${key}`) return json(res, 401, { error: "no key" }, { "www-authenticate": 'Bearer realm="fake"' });
            const m = raw ? JSON.parse(raw) : null;
            if (era === "sse") {
                if (req.method === "GET" && req.url === "/sse") {
                    res.writeHead(200, { "content-type": "text/event-stream" });
                    res.write("event: endpoint\ndata: /messages?s=1\n\n");
                    sseOut = res;
                    streams.add({ res });
                    return;
                }
                if (req.method === "POST" && req.url.startsWith("/messages")) {
                    res.writeHead(202).end();
                    if (m.method === "notifications/cancelled") cancelled.push(m.params.requestId);
                    if (m.id !== undefined && m.method) event(sseOut, await reply(m));
                    return;
                }
                return json(res, 405, { error: "not here" });
            }
            if (era === "older") {
                const session = req.headers["mcp-session-id"];
                if (req.method === "DELETE") { sessions.delete(session); return res.writeHead(200).end(); }
                if (req.method === "GET") {
                    if (!sessions.has(session)) return res.writeHead(404).end();
                    const after = req.headers["last-event-id"];
                    if (after && held.has(after)) { // the rest of a call's stream
                        res.writeHead(200, { "content-type": "text/event-stream" });
                        event(res, held.get(after), "l2");
                        held.delete(after);
                        return res.end();
                    }
                    res.writeHead(200, { "content-type": "text/event-stream" });
                    const s = { res };
                    streams.add(s);
                    res.on("close", () => streams.delete(s));
                    return;
                }
                if (m?.method === "initialize") {
                    const id = `session-${++counter}`;
                    sessions.add(id);
                    return json(res, 200, await reply(m), { "mcp-session-id": id });
                }
                if (m?.method === "server/discover" || !session) return json(res, 400, { jsonrpc: "2.0", id: null, error: { code: -32000, message: "Bad Request: No valid session ID provided" } });
                if (!sessions.has(session)) return res.writeHead(404).end();
                if (m.method === "notifications/cancelled") cancelled.push(m.params.requestId);
                if (m.id === undefined || !m.method) return res.writeHead(202).end();
                if (m.method === "tools/call" && m.params.name === "later") { // an event of its id, the wait to ask again after, and the end
                    res.writeHead(200, { "content-type": "text/event-stream" });
                    res.write("id: l1\nretry: 50\ndata: \n\n");
                    held.set("l1", await reply({ ...m, params: { ...m.params, name: "echo", arguments: { text: "later" } } }));
                    return res.end();
                }
                if (m.method === "tools/call") { // as a stream: a word of progress first, then the answer
                    res.writeHead(200, { "content-type": "text/event-stream" });
                    event(res, { method: "notifications/message", params: { level: "info", data: "working" } }, "e1");
                    const stop = new AbortController();
                    res.on("close", () => { if (!res.writableEnded) stop.abort(); }); // the client closed the stream (a request's own close comes once its body is read)
                    event(res, await reply(m, stop.signal), "e2");
                    return res.end();
                }
                return json(res, 200, await reply(m));
            }
            // The newest revision: the revision in a header and in the _meta, the method in a header.
            if (req.method !== "POST") return json(res, 405, { error: "POST only" });
            const named = m?.params?._meta?.[META];
            if (m?.method === "initialize") return json(res, 400, { jsonrpc: "2.0", id: m.id, error: { code: -32022, message: "unsupported protocol version", data: { supported: [NEWEST], requested: m.params?.protocolVersion } } });
            if (m?.id !== undefined && m.method && named === undefined) return json(res, 400, { jsonrpc: "2.0", id: m.id, error: { code: -32602, message: "no protocol version in _meta" } });
            if (m?.method && req.headers["mcp-protocol-version"] !== NEWEST) return json(res, 400, { jsonrpc: "2.0", id: m.id ?? null, error: { code: -32020, message: "HeaderMismatch: MCP-Protocol-Version" } });
            if (m?.method && req.headers["mcp-method"] !== m.method) return json(res, 400, { jsonrpc: "2.0", id: m.id ?? null, error: { code: -32020, message: "HeaderMismatch: Mcp-Method" } });
            const header = v => (/^=\?base64\?(.*)\?=$/.test(v ?? "") ? Buffer.from(/^=\?base64\?(.*)\?=$/.exec(v)[1], "base64").toString("utf8") : v); // a value in base64 between its marks
            if (m?.method === "tools/call" && header(req.headers["mcp-name"]) !== m.params.name) return json(res, 400, { jsonrpc: "2.0", id: m.id, error: { code: -32020, message: "HeaderMismatch: Mcp-Name" } });
            if (m?.method === "tools/call" && m.params.name === "echo" && header(req.headers["mcp-param-text"]) !== String(m.params.arguments?.text)) return json(res, 400, { jsonrpc: "2.0", id: m.id, error: { code: -32020, message: "HeaderMismatch: Mcp-Param-Text" } });
            if (m?.id === undefined) return res.writeHead(202).end();
            if (m.method === "subscriptions/listen") {
                res.writeHead(200, { "content-type": "text/event-stream" });
                event(res, { method: "notifications/subscriptions/acknowledged", params: { _meta: { [SUB]: m.id }, notifications: { toolsListChanged: true } } });
                const s = { res, sub: m.id };
                streams.add(s);
                res.on("close", () => streams.delete(s)); // the client closed it: the subscription ends
                return;
            }
            if (m.method === "tools/call" && m.params.name === "slow") { // a call stopped by the end of its stream
                res.writeHead(200, { "content-type": "text/event-stream" });
                const stop = new AbortController();
                res.on("close", () => { if (!res.writableEnded) { stop.abort(); cancelled.push(m.id); } });
                const said = await reply(m, stop.signal);
                if (!stop.signal.aborted) { event(res, said); res.end(); }
                return;
            }
            return json(res, 200, await reply(m));
        });
    });
    await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
    const base = `http://127.0.0.1:${server.address().port}`;
    return { url: era === "sse" ? `${base}/sse` : `${base}/mcp`, seen, cancelled, sessions, streams: () => streams.size,
        close: () => new Promise(resolve => { for (const s of streams) s.res.end(); server.closeAllConnections(); server.close(resolve); }) };
}
