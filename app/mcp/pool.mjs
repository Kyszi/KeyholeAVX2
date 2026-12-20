// The MCP servers that run for one client (the chat window's host, or the server for Claude Code in app/mcp.mjs), each
// by its name, and how each stands: starting, ready (with its tools), failed (with why), or ended after it was ready.
// A server is started when it is wanted and ended when it no longer is; one whose entry has changed is started anew.
// One that ended while it was ready is started again at the next need; one whose start failed stays failed until it is
// started again by name (`restart`), its entry changes, or it is wanted anew after it was not: a server that cannot
// start does not hold up every message after it. Each runs apart: one that fails or is slow keeps no other from its
// work.
import { connect, START } from "./client.mjs";

/** The pool. `cwd()`: the folder a program starts in; `changed()`: told whenever a server's state or tools change;
 *  `say(line)`: a line for the host's log, counts and seconds only. */
export function pool({ cwd = () => process.cwd(), changed = () => {}, say = () => {}, seconds = START, start: starter = connect } = {}) {
    const held = new Map(); // name → { name, key, server, state, why, link, starting, since, took }
    const tell = () => { try { changed(); } catch {} };
    function start(r) {
        const t0 = Date.now();
        Object.assign(r, { state: "starting", why: "", since: t0, link: null });
        const mine = () => held.get(r.name) === r && !r.closed;
        r.starting = starter(r.server, { cwd: cwd(), seconds,
            changed: () => { if (mine()) { say(`mcp: a server changed its list of tools: ${r.link?.tools.length ?? 0} tools now`); tell(); } },
            ended: why => { if (mine() && r.state === "ready") { Object.assign(r, { state: "ended", why, since: Date.now() }); say("mcp: a server ended while it was ready"); tell(); } } })
            .then(link => {
                if (!mine()) { link.close(); throw new Error("it was ended"); }
                Object.assign(r, { link, state: "ready", took: (Date.now() - t0) / 1000, since: Date.now() });
                say(`mcp: a server started in ${r.took.toFixed(1)} s (${link.kind}, the protocol's ${link.version}): ${link.tools.length} tools`);
                tell();
                return link;
            }, e => {
                if (mine()) {
                    Object.assign(r, { state: "failed", why: e.message, since: Date.now(), link: null });
                    say(`mcp: a server could not be started, after ${((Date.now() - t0) / 1000).toFixed(1)} s`);
                    tell();
                }
                throw e;
            })
            .finally(() => { if (r.starting === promise) r.starting = null; });
        const promise = r.starting;
        promise.catch(() => {});
        tell();
        return promise;
    }
    function end(r) {
        r.closed = true;
        held.delete(r.name);
        const link = r.link;
        r.link = null;
        return link ? link.close() : r.starting ? r.starting.then(l => l.close(), () => {}) : Promise.resolve();
    }
    const view1 = r => ({ state: r.state, why: r.why, since: r.since, took: r.took ?? null,
        ...(r.link && { tools: r.link.tools.length, kind: r.link.kind, version: r.link.version }) });

    return {
        /** Brings the pool in line with `wanted`, the servers that should run ({ name, key, server }): each that is not
         *  held, or whose key (its entry and folder) has changed, is started, and one that ended while it was ready is
         *  started again; each held that is not wanted is ended. */
        want(wanted) {
            const names = new Set(wanted.map(w => w.name));
            for (const r of [...held.values()]) if (!names.has(r.name)) end(r);
            let moved = false;
            for (const w of wanted) {
                const r = held.get(w.name);
                if (r && r.key === w.key) { if (r.state === "ended" || (r.state === "ready" && !r.link?.alive())) start(r); continue; }
                if (r) end(r);
                const fresh = { name: w.name, key: w.key, server: w.server };
                held.set(w.name, fresh);
                start(fresh);
                moved = true;
            }
            if (moved) tell();
        },
        /** The server's link, started again first where it ended; a refusal where it failed or is not wanted. */
        async ready(name) {
            const r = held.get(name);
            if (!r) throw new Error(`the MCP server ${name} is no longer switched on, so the call was not made`);
            if (r.state === "ready" && r.link?.alive()) return r.link;
            if (r.state === "failed") throw new Error(`the MCP server ${name} could not be started (${r.why}), so the call was not made`);
            return r.starting ?? start(r);
        },
        /** Waits until none of `names` is starting, `seconds` at most, or until `signal` stops the wait. */
        async wait(names, seconds, signal) {
            const starting = names.map(n => held.get(n)?.starting).filter(Boolean);
            if (!starting.length) return;
            let timer, stop;
            await Promise.race([Promise.allSettled(starting), new Promise(resolve => { timer = setTimeout(resolve, seconds * 1000); stop = resolve; signal?.addEventListener("abort", stop, { once: true }); })]);
            clearTimeout(timer);
            signal?.removeEventListener("abort", stop);
        },
        /** Ends the server and starts it again, where it is wanted. */
        restart(name) {
            const r = held.get(name);
            if (!r) return Promise.resolve(null);
            end(r);
            const fresh = { name, key: r.key, server: r.server };
            held.set(name, fresh);
            return start(fresh).catch(() => null);
        },
        /** The servers that are ready, each with its link. */
        links: () => [...held.values()].filter(r => r.state === "ready" && r.link?.alive()).map(r => ({ name: r.name, link: r.link })),
        /** How each held server stands, by name: its state, why it failed or ended, when that began, the seconds its start
         *  took, and where it is ready, its count of tools, how it is reached and its revision of the protocol. */
        view: () => Object.fromEntries([...held.values()].map(r => [r.name, view1(r)])),
        /** Starts a server that is not held, takes its list of tools and ends it: what a server offers, before it is
         *  switched on. */
        async probe(server) {
            const t0 = Date.now(), link = await starter(server, { cwd: cwd(), seconds });
            try { return { tools: link.tools, instructions: link.instructions, kind: link.kind, version: link.version, took: (Date.now() - t0) / 1000 }; } finally { await link.close(); }
        },
        held: name => held.get(name)?.link ?? null,
        close: () => Promise.all([...held.values()].map(end)),
    };
}
