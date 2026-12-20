// A scripted MCP server, for the checks that need no real one (app/tests/mcp.mjs, app/tests/app.mjs, the page's). It
// speaks the protocol on its standard input and output, as a program of Claude Code's configuration does.
//
//   node app/tests/fake-mcp.mjs small|many [--version V] [--pages N] [--era older|newest|both] [--slow MS] [--exit]
//
// small: ten tools of its own, whose definitions are under the least that app/mcp/offer.mjs offers as they are; many:
// the same, two more with words to be found by (decompile_function, list_strings), and 300 that only fill the list
// (probe_0 to probe_299), far over it. Its tools: echo (gives its text back), fail (a failure in the tool's own words),
// mixed (text, a picture and a link), picture (one pixel, a PNG), long (n characters), slow (answers after ms
// milliseconds), cancelled (the requests it was told were cancelled), env (whether FAKE_MCP_SECRET and any KEYHOLE_
// variable reached it), pid (its process id), answers (what the client said to its own two requests, a ping and one for
// roots), exit (it ends without an answer), change (adds a tool, added_N, and says its list changed), asks (answers
// that it needs the person's input, in the newest revision's way), again (asks to be called again with a state of its
// own, then answers with it).
//
// --era: the revisions it speaks: older (the hello, initialize; the default), newest (2026-07-28: server/discover and
// each request's _meta, no hello, a subscription for its list's changes), or both. --version: the version it answers
// the hello with, whatever was asked. --pages N: its list in pages of N tools. --slow MS: every answer that much late.
// --exit: it ends at once, with nothing said. --mute: it says nothing to server/discover, as a server of an older
// revision may do with a method it lacks. FAKE_MCP_PIDS: a file each start adds its process id to.
import fs from "node:fs";
import { createInterface } from "node:readline";

const args = process.argv.slice(2), flag = name => (args.includes(name) ? args[args.indexOf(name) + 1] : undefined), many = args[0] === "many", era = flag("--era") ?? "older";
if (process.env.FAKE_MCP_PIDS) fs.appendFileSync(process.env.FAKE_MCP_PIDS, process.pid + "\n");
if (args.includes("--exit")) process.exit(4);
const PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
const none = { type: "object", properties: {} }, NEWEST = "2026-07-28", META = "io.modelcontextprotocol/protocolVersion", SUB = "io.modelcontextprotocol/subscriptionId";
const tools = [
    { name: "echo", title: "Echo", description: "Give the text back. It answers at once.", inputSchema: { type: "object", properties: { text: { type: "string" } }, required: ["text"] }, annotations: { readOnlyHint: true } },
    { name: "fail", description: "Fail, in the tool's own words.", inputSchema: none },
    { name: "mixed", description: "Give text, a picture and a link to a resource.", inputSchema: none },
    { name: "long", description: "Give a text of n characters.", inputSchema: { type: "object", properties: { n: { type: "integer" } } } },
    { name: "slow", description: "Answer after ms milliseconds.", inputSchema: { type: "object", properties: { ms: { type: "integer" } } } },
    { name: "cancelled", description: "List the requests this server was told were cancelled.", inputSchema: none },
    { name: "env", description: "Say whether FAKE_MCP_SECRET and any KEYHOLE_ variable reached this process.", inputSchema: none },
    { name: "pid", description: "Give this process's id.", inputSchema: none, outputSchema: { type: "object", properties: { pid: { type: "integer" } } } },
    { name: "answers", description: "Say what the client answered to this server's own requests.", inputSchema: none },
    { name: "exit", description: "End this process without an answer.", inputSchema: none },
    ...(many ? [
        { name: "decompile_function", description: "Decompile one function of a binary into pseudo code. Give its address.", inputSchema: { type: "object", properties: { address: { type: "string" } }, required: ["address"] } },
        { name: "list_strings", description: "List the strings of a binary, with their addresses. Long lists come in pages.", inputSchema: { type: "object", properties: { page: { type: "integer" } } } },
        ...Array.from({ length: 300 }, (x, i) => ({ name: `probe_${i}`, description: `Probe ${i} of the fake server. ` + "It looks at nothing in particular and gives a line back. ".repeat(18), inputSchema: none })),
    ] : []),
];
// The tools that the list's checks do not count: they come after the ten, and only where the era or a check asks.
const more = [
    { name: "picture", description: "Give a picture of one pixel.", inputSchema: none },
    { name: "change", description: "Add a tool to this server's list, and say that the list changed.", inputSchema: none },
    { name: "asks", description: "Ask the person a question back.", inputSchema: none },
    { name: "again", description: "Ask to be called again with a state of its own.", inputSchema: none },
];
if (args.includes("--more")) tools.push(...more);
const instructions = many ? "A fake server of many tools. " + "It has rules of its own that go on and on. ".repeat(150) : "A fake server for the checks: its tools are named plainly.";
const cancelled = [], answers = [], subscriptions = new Set();
let hello = false;
const send = m => setTimeout(() => process.stdout.write(JSON.stringify({ jsonrpc: "2.0", ...m }) + "\n"), Number(flag("--slow") ?? 0));
const newer = m => m.params?._meta?.[META] !== undefined;
const reply = (id, text, extra = {}) => send({ id, result: { content: [{ type: "text", text }], ...extra } });
createInterface({ input: process.stdin }).on("line", line => {
    const m = JSON.parse(line);
    if (m.method === "notifications/cancelled") { subscriptions.delete(m.params.requestId); return void cancelled.push(m.params.requestId); }
    if (m.method === "notifications/initialized") { send({ id: "s1", method: "ping" }); send({ id: "s2", method: "roots/list" }); return; }
    if (m.method === undefined) return void answers.push(m); // the client's answer to a request of this server's
    if (m.id === undefined) return;
    if (m.method === "initialize") {
        if (era === "newest") return send({ id: m.id, error: { code: -32022, message: "unsupported protocol version", data: { supported: [NEWEST], requested: m.params?.protocolVersion } } });
        hello = true;
        return send({ id: m.id, result: { protocolVersion: flag("--version") ?? m.params.protocolVersion, capabilities: { tools: { listChanged: true } }, serverInfo: { name: "fake", version: "1" }, instructions } });
    }
    if (m.method === "server/discover") {
        if (args.includes("--mute")) return;
        if (era === "older") return send({ id: m.id, error: { code: -32601, message: "Method not found" } });
        return send({ id: m.id, result: { resultType: "complete", supportedVersions: era === "both" ? [NEWEST, "2025-11-25"] : [NEWEST], capabilities: { tools: { listChanged: true } }, instructions, ttlMs: 0, cacheScope: "private" } });
    }
    // A server of the newest revision takes no request without the revision in its _meta, nor one of another revision.
    if (era === "newest" && !newer(m)) return send({ id: m.id, error: { code: -32602, message: "the request names no protocol version in its _meta" } });
    if (newer(m) && m.params._meta[META] !== NEWEST) return send({ id: m.id, error: { code: -32022, message: "unsupported protocol version", data: { supported: [NEWEST], requested: m.params._meta[META] } } });
    const done = newer(m) ? { resultType: "complete" } : {};
    if (m.method === "subscriptions/listen") {
        subscriptions.add(m.id);
        return send({ method: "notifications/subscriptions/acknowledged", params: { _meta: { [SUB]: m.id }, notifications: { toolsListChanged: true } } });
    }
    if (m.method === "tools/list") {
        const from = Number(m.params?.cursor ?? 0), per = Number(flag("--pages") ?? tools.length);
        return send({ id: m.id, result: { ...done, tools: tools.slice(from, from + per), ...(from + per < tools.length && { nextCursor: String(from + per) }) } });
    }
    if (m.method !== "tools/call") return send({ id: m.id, error: { code: -32601, message: "no such method" } });
    const { name, arguments: a = {} } = m.params;
    if (!tools.some(t => t.name === name)) return send({ id: m.id, error: { code: -32602, message: `Unknown tool: ${name}` } });
    if (name === "echo") return reply(m.id, "echo: " + a.text, done);
    if (name === "fail") return reply(m.id, "it failed, as it was told to; echo works", { isError: true, ...done });
    if (name === "mixed") return send({ id: m.id, result: { ...done, content: [{ type: "text", text: "before" }, { type: "image", data: "AAAA", mimeType: "image/png" }, { type: "resource_link", uri: "file:///x.txt", name: "x" }, { type: "text", text: "after" }] } });
    if (name === "picture") return send({ id: m.id, result: { ...done, content: [{ type: "text", text: "a pixel" }, { type: "image", data: PNG, mimeType: "image/png" }] } });
    if (name === "long") return reply(m.id, "x".repeat(a.n), done);
    if (name === "slow") return void setTimeout(() => reply(m.id, "slept", done), a.ms);
    if (name === "cancelled") return reply(m.id, JSON.stringify(cancelled), done);
    if (name === "env") return reply(m.id, JSON.stringify({ secret: process.env.FAKE_MCP_SECRET ?? null, keyhole: Object.keys(process.env).filter(key => /^KEYHOLE_/i.test(key)) }), done);
    if (name === "pid") return reply(m.id, String(process.pid), { structuredContent: { pid: process.pid }, ...done });
    if (name === "answers") return reply(m.id, JSON.stringify(answers), done);
    if (name === "exit") process.exit(3);
    if (name === "change") {
        const added = { name: `added_${tools.length}`, description: "A tool added while the server ran.", inputSchema: none };
        tools.push(added);
        reply(m.id, `added ${added.name}`, done);
        if (hello) send({ method: "notifications/tools/list_changed" });
        for (const id of subscriptions) send({ method: "notifications/tools/list_changed", params: { _meta: { [SUB]: id } } });
        return;
    }
    if (name === "asks") return send({ id: m.id, result: { resultType: "input_required", inputRequests: { pick: { method: "elicitation/create", params: { message: "which one?" } } } } });
    if (name === "again") return send({ id: m.id, result: m.params.requestState === "half" ? { ...done, content: [{ type: "text", text: "whole, with its state" }] } : { resultType: "input_required", requestState: "half" } });
    reply(m.id, `${name} ran`, done);
}).on("close", () => process.exit(0));
