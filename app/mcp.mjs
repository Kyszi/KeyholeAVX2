#!/usr/bin/env node
// MCP servers for Claude Code on the engine, and a measure of one. The chat window's host uses app/mcp/ itself
// (host/mcp-link.mjs); Claude Code, started by code.sh with KEYHOLE_MCP=NAME,NAME..., reaches the same servers through
// `serve`: for each one an MCP server of its own in between (code.sh's --mcp-config names `serve` once for each, with the
// context and the count of servers), which offers Claude Code what app/mcp/offer.mjs offers of that server. Node's own
// modules only.
//
//   node app/mcp.mjs serve NAME [--ctx N] [--of K] [--config FILE] [--own FILE]
//                     an MCP server on stdio for Claude Code, a client of NAME: its tools as they are where their
//                     definitions fit a K-th of what a context of N tokens offers as they are (app/mcp/offer.mjs, `room`),
//                     else three tools that find, describe and call them
//   node app/mcp.mjs count NAME [--ctx N] [--config FILE] [--own FILE]
//                     NAME's tools: how many, the characters of their definitions, and what a model is offered of them
//
// NAME is a server of the app's own list (--own, mcp-servers.json in the app's data folder) or of Claude Code's
// configuration (--config, ~/.claude.json: its user's servers and those it keeps for this folder), as app/mcp/config.mjs
// finds them, started as its entry says. What the server writes to its standard error goes nowhere, and nothing of its
// entry is written anywhere.
import fs from "node:fs";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { fold } from "./common.mjs";
import { OLDER, SPOKEN } from "./mcp/client.mjs";
import { CLAUDE, NAME, OWN, expand, servers } from "./mcp/config.mjs";
import { failure, offer, room, said, size } from "./mcp/offer.mjs";
import { pool } from "./mcp/pool.mjs";
import { VERSION } from "./version.mjs";

const META = "io.modelcontextprotocol/protocolVersion", SUBSCRIPTION = "io.modelcontextprotocol/subscriptionId", INFO = { name: "keyhole-mcp", version: VERSION };

/** The server `name` as it starts, or why it cannot. */
function find(name, files) {
    const s = servers({ claude: files.config, own: files.own, folder: process.cwd() }).list.find(x => x.name === name);
    if (!s) return { why: `${name} is not among the MCP servers of ~/.claude.json or of the app's own list` };
    return s.why ? { why: `${name}: ${s.why}` } : { server: expand(s.entry).entry };
}

/** An MCP server on stdio for Claude Code: a client of the server `name` that offers what `offer` offers of it, with the
 *  same instructions. It speaks the protocol's revision without a hello (2026-07-28: server/discover, each request's
 *  `_meta`, a subscription for a changed list) and those with one (initialize), as Claude Code asks. The server behind
 *  is started at once, and again at a need after it has ended; it is ended when Claude Code closes this one's input.
 *  Claude Code asks before the calls by its own rules. Nothing is written to the standard error. */
function serve(name, files, { ctx, of }) {
    const found = find(name, files), subscriptions = new Set(), running = new Map(); // a call that runs, by its id: what stops it
    let hello = false; // a client that said hello is told of a changed list in the older way
    const write = m => process.stdout.write(JSON.stringify({ jsonrpc: "2.0", ...m }) + "\n");
    const told = () => {
        if (hello) write({ method: "notifications/tools/list_changed" });
        for (const id of subscriptions) write({ method: "notifications/tools/list_changed", params: { _meta: { [SUBSCRIPTION]: id } } });
    };
    let shown = "";
    const kept = pool({ changed: () => { const link = kept.held(name), now = link ? JSON.stringify(offered(link).tools) : shown; if (now !== shown) { shown = now; told(); } } });
    if (found.server) kept.want([{ name, key: "the one", server: found.server }]);
    const offered = link => offer([{ name, tools: link.tools, instructions: link.instructions }], { chars: Math.floor(room(ctx) / of), serving: true });
    async function ready() {
        if (found.why) throw new Error(found.why);
        await kept.wait([name], 60);
        const v = kept.view()[name];
        if (v?.state === "failed") throw new Error(`${name}: ${v.why}`);
        const link = await kept.ready(name), now = offered(link);
        shown = JSON.stringify(now.tools);
        return now;
    }
    const answer = async (method, params, id) => {
        const newer = method !== "initialize" && params?._meta?.[META] !== undefined, done = newer ? { resultType: "complete" } : {};
        if (newer && !SPOKEN.includes(params._meta[META])) throw Object.assign(new Error("unsupported protocol version"), { code: -32022, data: { supported: SPOKEN, requested: String(params._meta[META]).slice(0, 40) } });
        if (method === "initialize") {
            const now = await ready();
            hello = true;
            return { protocolVersion: OLDER.includes(params?.protocolVersion) ? params.protocolVersion : OLDER[0], capabilities: { tools: { listChanged: true } }, serverInfo: INFO, instructions: now.instructions };
        }
        if (method === "server/discover") {
            const now = await ready();
            return { ...done, supportedVersions: SPOKEN, capabilities: { tools: { listChanged: true } }, instructions: now.instructions, ttlMs: 0, cacheScope: "private", _meta: { "io.modelcontextprotocol/serverInfo": INFO } };
        }
        if (method === "ping") return {};
        if (method === "tools/list") return { ...done, tools: (await ready()).tools };
        if (method !== "tools/call") throw Object.assign(new Error("no such method: " + String(method).slice(0, 80)), { code: -32601 });
        const stop = new AbortController();
        running.set(id, stop);
        try {
            const now = await ready(), tool = String(params?.name ?? ""), a = params?.arguments ?? {};
            let text, error = false;
            try {
                const goal = now.target(tool, a);
                if (goal === undefined) throw new Error(`no such tool: ${tool}`);
                if (goal === null) text = now.local(tool, a);
                else {
                    const link = await kept.ready(name);
                    try { ({ text, error } = said(name, goal.tool, await link.call(goal.tool, goal.args, { signal: stop.signal }))); }
                    catch (e) { [text, error] = [failure(name, goal.tool, e, tool === now.runner ? now.describer : ""), true]; }
                }
            } catch (e) { [text, error] = [e.message, true]; }
            return { ...done, content: [{ type: "text", text }], ...(error && { isError: true }) };
        } finally { running.delete(id); }
    };
    createInterface({ input: process.stdin }).on("line", async line => {
        let m;
        try { m = JSON.parse(line); } catch { return; }
        if (m?.method === "notifications/cancelled") { subscriptions.delete(m.params?.requestId); return running.get(m.params?.requestId)?.abort(); }
        if (m?.id === undefined || m.id === null || !m.method) return; // another notification, or an answer to nothing asked
        if (m.method === "subscriptions/listen") { // answered when it ends; its notices carry its id
            const asked = m.params?._meta?.[META];
            if (asked !== undefined && !SPOKEN.includes(asked)) return write({ id: m.id, error: { code: -32022, message: "unsupported protocol version", data: { supported: SPOKEN, requested: String(asked).slice(0, 40) } } });
            subscriptions.add(m.id);
            return write({ method: "notifications/subscriptions/acknowledged", params: { _meta: { [SUBSCRIPTION]: m.id }, notifications: { toolsListChanged: m.params?.notifications?.toolsListChanged === true } } });
        }
        const reply = await answer(m.method, m.params, m.id).then(result => ({ result }), e => ({ error: { code: e.code ?? -32603, message: e.message, ...(e.data && { data: e.data }) } }));
        write({ id: m.id, ...reply });
    }).on("close", () => kept.close().then(() => process.exit(0)));
}

if (process.argv[1] && fold(fs.realpathSync(process.argv[1])) === fold(fileURLToPath(import.meta.url))) {
    const [what, named] = process.argv.slice(2), flag = (name, otherwise) => { const at = process.argv.indexOf(name); return at > 0 ? process.argv[at + 1] : otherwise; };
    const files = { config: flag("--config", CLAUDE), own: flag("--own", OWN) }, ctx = Math.trunc(+flag("--ctx", 32768)) || 32768, names = [String(named ?? "")];
    if (!["serve", "count"].includes(what) || !NAME.test(names[0])) {
        console.error("usage: node app/mcp.mjs serve|count NAME [--ctx N] [--of K] [--config FILE] [--own FILE]   (NAME: a server of the app's own list or of ~/.claude.json)");
        process.exit(2);
    }
    if (what === "serve") {
        process.stdout.on("error", () => process.exit(0)); // Claude Code has gone
        serve(names[0], files, { ctx, of: Math.max(1, Math.trunc(+flag("--of", 1)) || 1) });
    } else {
        const found = find(names[0], files);
        if (found.why) { console.error(found.why); process.exit(1); }
        const kept = pool();
        kept.want([{ name: names[0], key: "the one", server: found.server }]);
        await kept.wait([names[0]], 60);
        const link = kept.held(names[0]);
        if (!link) { console.error(`${names[0]}: ${kept.view()[names[0]]?.why ?? "it did not start"}`); await kept.close(); process.exit(1); }
        const n = v => v.toLocaleString("en-US"), alone = offer([{ name: names[0], tools: link.tools, instructions: link.instructions }], { chars: room(ctx) });
        console.log(`${link.tools.length} tools, ${n(size(link.tools))} characters of definitions (${link.kind}, the protocol's ${link.version})`);
        console.log(`offered at a context of ${n(ctx)} ${alone.direct.length ? "as they are" : `through three tools: ${n(size(alone.tools))} characters of definitions`}, and ${n(alone.instructions.length)} characters of system text`);
        await kept.close();
    }
}
