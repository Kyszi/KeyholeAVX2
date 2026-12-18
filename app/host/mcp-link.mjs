// The MCP servers whose tools the model may call: those the app's setting "MCP servers" switches on (`opts.mcp`, a list
// of names, without the app), from the app's own list and Claude Code's configuration (app/mcp/config.mjs). Each runs
// apart (app/mcp/pool.mjs): it is started when it is switched on and at a message that finds it not running, in the
// working folder, and ended when it is switched off, when the folder changes and with the host. At each message the
// servers that are ready are offered to the model as one (app/mcp/offer.mjs): their tools after the host's own, their
// words after the system text, the same bytes from one message to the next while nothing changes. A message waits for
// the servers still starting WAIT s at most, and goes on without those that fail. The host's log has counts and
// seconds, never a server's name, a tool's name, an argument or what was said.
import path from "node:path";
import { fail } from "../common.mjs";
import { CLAUDE, MOST, expand, fromForm, kept, ownList, pasted, problem, saveOwn, servers, shown } from "../mcp/config.mjs";
import { failure, offer, room, said, size } from "../mcp/offer.mjs";
import { pool } from "../mcp/pool.mjs";

const WAIT = 30; // seconds a message waits at most for the servers switched on that are still starting (the checks set less)

/** The MCP servers of the host's state `h` (start.mjs): `h.mcp` holds what the model is offered at this message
 *  ({ offer }, or null). */
export function mcpLink(h, tell) {
    const settings = () => h.opts.app?.settings ?? null;
    const files = { claude: h.opts.claudeConfig ?? CLAUDE, own: h.opts.mcpOwn ?? (h.opts.app ? path.join(path.dirname(h.opts.app.settings.file), "mcp-servers.json") : "") };
    const chosen = () => (settings() ? settings().get().mcp : [].concat(h.opts.mcp ?? []).filter(Boolean));
    const always = () => settings()?.get().mcpAlways ?? [];
    const all = () => servers({ claude: files.claude, own: files.own || null, folder: h.root });
    let soon = null, version = 0, would = { key: "", offer: null };
    const told = () => { version++; if (h.app) soon ??= setTimeout(() => { soon = null; tell.emit({ type: "app", app: h.app.view() }); }, 50); }; // a burst of changes, told once
    const p = pool({ cwd: () => h.root, changed: told, say: line => h.log(line) });
    const toldFailed = new Map(); // by conversation and name: the failure it was told of, told once in each
    const chatTools = new Map(); // by conversation: the tools allowed in it ("SERVER/TOOL")

    /** The servers switched on that can start, as the pool should hold them: their entries expanded, each keyed by its
     *  place, its entry and the folder, so that a change of any starts it anew. */
    function sync() {
        const on = new Set(chosen());
        p.want(all().list.filter(s => on.has(s.name) && !s.why).map(s => {
            const { entry } = expand(s.entry);
            return { name: s.name, server: entry, key: JSON.stringify([s.source, entry, h.root]) };
        }));
    }
    const links = () => { const on = new Set(chosen()); return p.links().filter(l => on.has(l.name)).map(l => ({ name: l.name, tools: l.link.tools, instructions: l.link.instructions })); };

    /** Before a message's turn: the servers switched on started where they are not running, the turn waiting WAIT s at
     *  most for those still starting (`signal`: the turn's Stop), and what the model is offered of those that are ready.
     *  Each conversation is told once of a server that failed, and at each message of one it goes without because it is
     *  still starting. */
    async function prepare(signal) {
        sync();
        const on = chosen();
        await p.wait(on, h.opts.mcpWait ?? WAIT, signal);
        if (signal?.aborted) return;
        const view = p.view(), listed = new Map(all().list.map(s => [s.name, s]));
        for (const name of on) {
            const v = view[name], why = v?.state === "failed" ? v.why : !v ? listed.get(name)?.why || (listed.has(name) ? "" : "it is no longer in Claude Code's configuration or the app's list") : "";
            const key = `${h.chat.id} ${name}`;
            if (why && toldFailed.get(key) !== why) { toldFailed.set(key, why); tell.note("error", `The MCP server ${name} could not be used: ${why}. The model goes on without it.`); }
            else if (!why) toldFailed.delete(key);
            if (v?.state === "starting") tell.note("mcp", `The MCP server ${name} is still starting: its tools come with a later message.`);
        }
        const ready = links(), was = h.mcp?.offer;
        h.mcp = ready.length ? { offer: offer(ready, { chars: room(h.ctx) }) } : null;
        const now = h.mcp?.offer;
        if (now && (!was || JSON.stringify(was.declared) !== JSON.stringify(now.declared) || was.instructions !== now.instructions))
            h.log(`mcp: offered ${now.servers.length} servers, ${now.count} tools of ${now.size} characters of definitions: ${now.direct.length} as they are, ${now.searched.length} through three tools; `
                + `${now.declared.length} tools declared, ${now.instructions.length} characters of system text`);
    }

    /** A call of a server's tool that the person has allowed (`goal`: { server, tool, args }): its result as the model
     *  reads it, with its pictures where the model sees them. */
    async function call(goal, { signal, through }) {
        try {
            // A server that ended is started again first, which the turn's Stop does not wait for.
            const stopped = new Promise((resolve, reject) => { if (signal?.aborted) reject(new Error("stopped by the user")); signal?.addEventListener("abort", () => reject(new Error("stopped by the user")), { once: true }); });
            stopped.catch(() => {});
            const link = await Promise.race([p.ready(goal.server), stopped]);
            return said(goal.server, goal.tool, await link.call(goal.tool, goal.args, { signal }), { sees: h.env.sees === true });
        } catch (e) {
            return { text: /^the MCP server /.test(e.message) ? e.message : failure(goal.server, goal.tool, e, through), error: true };
        }
    }

    /** What the page is shown: every server the app could offer here, each with its place, its kind, whether it is
     *  switched on, how it stands, how it would be offered at the next message, and the tools always allowed of it;
     *  never a value of a variable or a header. */
    function view() {
        const found = all(), on = new Set(chosen()), states = p.view(), key = `${version}|${h.ctx}|${[...on]}`;
        if (would.key !== key) { const ready = links(); would = { key, sizes: Object.fromEntries(ready.map(l => [l.name, size(l.tools)])), offer: ready.length ? offer(ready, { chars: room(h.ctx) }) : null }; }
        const { sizes, offer: next } = would;
        return { file: files.own || "", notes: found.notes, claude: found.claude, most: MOST, room: room(h.ctx),
            servers: found.list.map(s => {
                const v = on.has(s.name) ? states[s.name] ?? (s.why ? { state: "failed", why: s.why } : { state: "starting", why: "" }) : { state: "off", why: s.why };
                return { ...shown(s), on: on.has(s.name), ...v, ...(sizes[s.name] !== undefined && { size: sizes[s.name] }),
                    offered: next?.direct.includes(s.name) ? "as is" : next?.searched.includes(s.name) ? "search" : "", always: always().filter(k => k.startsWith(s.name + "/")).map(k => k.slice(s.name.length + 1)) };
            }) };
    }

    // The page's calls, with the app: a server's tools, a start again, and the app's own list.
    const own = () => { if (!settings()) throw fail(404, "the app's own list of MCP servers is the app's"); return ownList(files.own); };
    const keepOwn = list => { saveOwn(files.own, list); sync(); told(); };
    /** A server of the app's own renamed (`to`) or removed (no `to`): the switch and the tools always allowed follow. */
    const rename = (from, to) => {
        const s = settings(), now = s.get();
        s.set({ mcp: to ? now.mcp.map(n => (n === from ? to : n)) : now.mcp.filter(n => n !== from),
            mcpAlways: now.mcpAlways.flatMap(k => (!k.startsWith(from + "/") ? [k] : to ? [to + k.slice(from.length)] : [])) });
        sync();
        told();
    };
    const routes = {
        // A server's tools: those of the running server, or of a start for this alone where it is not running.
        "POST /api/mcp/tools": async b => {
            const name = String(b.name ?? ""), s = all().list.find(x => x.name === name);
            if (!s) throw fail(404, "there is no such MCP server");
            if (p.view()[name]?.state === "starting") await p.wait([name], 60); // switched on and starting: its own start, not a second one
            const running = p.held(name);
            let got;
            if (running?.alive()) got = { tools: running.tools, kind: running.kind, version: running.version, took: null };
            else {
                if (s.why) throw fail(409, s.why);
                try { got = await p.probe(expand(s.entry).entry); } catch (e) { throw fail(409, e.message); }
            }
            return { name, kind: got.kind, version: got.version, took: got.took, tools: got.tools.map(t => ({ name: t.name, about: String(t.description ?? "").trim().split(/(?<=[.!?])\s+|\n/)[0].slice(0, 200),
                size: JSON.stringify({ name: t.name, description: t.description, inputSchema: t.inputSchema }).length + 1 })) };
        },
        "POST /api/mcp/restart": async b => { await p.restart(String(b.name ?? "")); sync(); told(); return {}; },
        // A server of the app's own, added or changed by the page's form (`was`: the name it had). A variable's or a
        // header's value that the form leaves empty keeps the one kept: the page never had it.
        "POST /api/mcp/save": b => {
            const list = own(), was = typeof b.was === "string" && b.was ? b.was : "";
            if (was && !Object.hasOwn(list, was)) throw fail(404, "there is no such server in the app's own list");
            let made;
            try { made = fromForm(b.server, was ? list[was] : {}); } catch (e) { throw fail(400, e.message); }
            if (made.name !== was && Object.hasOwn(list, made.name)) throw fail(409, `the app's own list has a server named ${made.name} already`);
            if (!was && Object.keys(list).length >= MOST) throw fail(409, `the app's own list holds ${MOST} servers at most`);
            const next = Object.fromEntries(Object.entries(list).map(([n, e]) => (n === was ? [made.name, made.entry] : [n, e])));
            if (!was) next[made.name] = made.entry;
            keepOwn(next);
            if (was && was !== made.name) rename(was, made.name);
            return { name: made.name };
        },
        "POST /api/mcp/remove": b => {
            const list = own(), name = String(b.name ?? "");
            if (!Object.hasOwn(list, name)) throw fail(404, "there is no such server in the app's own list");
            delete list[name];
            keepOwn(list);
            rename(name, "");
            return {};
        },
        // A snippet from a server's README ({"mcpServers": {...}} and its kin): each server in it added to the app's own
        // list, or put in place of the one of its name; each that cannot be taken said with why.
        "POST /api/mcp/paste": b => {
            const list = own();
            let found;
            try { found = pasted(String(b.text ?? "").slice(0, 200000)); } catch (e) { throw fail(400, e.message); }
            const added = [], refused = [];
            for (const { name, entry } of found) {
                const why = problem(name, entry) || (!Object.hasOwn(list, name) && Object.keys(list).length >= MOST ? `the app's own list holds ${MOST} servers at most` : "");
                if (why) { refused.push({ name: String(name).slice(0, 64), why }); continue; }
                added.push({ name, replaced: Object.hasOwn(list, name) });
                list[name] = kept(entry);
            }
            if (added.length) keepOwn(list);
            return { added, refused };
        },
    };

    return {
        prepare, call, view, routes, chosen,
        /** The tools allowed in the conversation at hand, and in every conversation ("SERVER/TOOL"). */
        allowedHere: () => chatTools.get(h.chat.id) ?? new Set(),
        always,
        allowHere(key) { chatTools.set(h.chat.id, new Set([...(chatTools.get(h.chat.id) ?? []), key])); },
        allowAlways(key) {
            const s = settings();
            try { s.set({ mcpAlways: [...new Set([...s.get().mcpAlways, key])] }); told(); } catch { this.allowHere(key); } // without the app, or a list at its most: this chat at least
        },
        /** The settings, the folder or the app's own list changed: the servers that should run, run. */
        sync() { sync(); told(); },
        close: () => p.close(),
    };
}
