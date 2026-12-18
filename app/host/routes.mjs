// The host's calls, as the page makes them: each by its method and path. Every one but the claim needs the token
// (server.mjs); the app's own calls (app.mjs: start, stop, restart, a folder, the settings) are added to them.
import { fail } from "../common.mjs";
import { opencodeState, setUp, undo } from "../opencode.mjs";
import { PICTURES } from "../tools/read.mjs";
import { fresh } from "./chats.mjs";
import { devScript } from "./dev-server.mjs";
import { HEADERS } from "./server.mjs";
import { serversOf } from "./servers.mjs";
import { sent, skills, wanted } from "./skills.mjs";
import { shellClose } from "./shell.mjs";

/** The calls of the host's state `h` (start.mjs), with its parts: the page's events, the conversations' files, the turns,
 *  the record of what the calls did to files, and the MCP servers. */
export function routes(h, { tell, chats, turns, changes, mcp }) {
    const idle = () => { if (h.busy) throw fail(409, "a reply is being written: stop it first"); };
    // A turn is a conversation's: with another conversation the status line starts quiet.
    const begin = chat => { Object.assign(h, { chat, used: 0, notes: [], tally: null }); tell.emit(tell.snapshot()); };
    const api = {
        // The token is handed to the window's page once after each start, and to nobody after that: it is in no
        // address and no command line, where a command the person allows could read it from the list of processes.
        "POST /api/claim": () => {
            if (!h.unclaimed) throw fail(403, "this window's key was already taken");
            h.unclaimed = false;
            return { token: h.token };
        },
        "GET /api/events": (b, req, res) => {
            res.writeHead(200, { ...HEADERS, "content-type": "application/x-ndjson" });
            res.write(JSON.stringify(tell.snapshot()) + "\n");
            h.pages.add(res);
            tell.soon();
            clearTimeout(h.leaving);
            // The window is gone when its page's stream has been gone for some seconds (a reload comes back sooner).
            req.on("close", () => { h.pages.delete(res); if (!h.pages.size && h.opts.window) h.leaving = setTimeout(h.quit, 5000); });
        },
        "POST /api/send": b => {
            idle();
            const app = h.app;
            if (!tell.view().ready) throw fail(409, app && !app.looking() ? "the engine is not running: start it first" : h.status.view().ended ? "the engine has stopped" : "the engine is still loading the model");
            if (app?.claudeOpen()) throw fail(409, "Claude Code is using the engine: close its terminal first"); // one client at a time on one context
            const words = String(b.text ?? "").slice(0, 1e6), images = Array.isArray(b.images) ? b.images.slice(0, 8) : [];
            if (!words.trim() && !images.length) throw fail(400, "nothing to send");
            if (images.some(i => !Object.values(PICTURES).includes(i?.media_type) || typeof i.data !== "string" || !/^[A-Za-z0-9+/]*=*$/.test(i.data))) throw fail(400, "a picture is png, jpeg, gif or bmp, in base64");
            if (images.length && !h.env.sees) throw fail(400, "this model does not see pictures");
            const pictures = images.map(i => ({ media_type: i.media_type, data: i.data }));
            // The skills this message asks for (skills.mjs): "/NAME" at its start, sent each time; a skill named in it,
            // once a conversation. Their instructions go before the person's words.
            const taken = wanted(words, skills(h.root)).filter(w => w.how === "slash" || !(h.chat.skills ?? []).includes(w.skill.name)).flatMap(w => {
                try { return [{ name: w.skill.name, text: sent(w.skill) }]; } catch { return []; }
            });
            const ended = h.jobs?.told(h.chat.id); // background jobs that ended since the model was last told (jobs.mjs)
            // The message goes to what the model is sent first, and to the page only once it is there: the page never
            // shows a message the model was not sent.
            turns.push("user", [...[...h.notes, ...(ended ? [ended] : [])].map(note => ({ type: "text", text: note })), ...pictures.map(source => ({ type: "image", source: { type: "base64", ...source } })),
                ...taken.map(s => ({ type: "text", text: s.text })), ...(words.trim() ? [{ type: "text", text: words }] : [])]);
            h.notes = [];
            h.chat.title ||= (words.trim().replace(/\s+/g, " ") || "A picture").slice(0, 60);
            h.chat.skills = [...new Set([...(h.chat.skills ?? []), ...taken.map(s => s.name)])];
            tell.add({ t: "user", text: words, at: Date.now(), ...(pictures.length && { pictures }) }); // `at`: when it was sent, in ms
            for (const s of taken) tell.add({ t: "note", kind: "skill", text: `The skill ${s.name} goes to the model with this message.` });
            chats.save();
            turns.turn().catch(() => h.log("a turn ended with a failure of the host's own"));
            return {};
        },
        "POST /api/stop": () => { h.abort?.abort(); return {}; },
        // A file's text, its changes, a save of the person's, an undo (of a call's row, or of a change in the pane), and
        // the folder in Explorer: changes.mjs.
        ...changes.routes,
        "POST /api/quit": () => { setTimeout(h.quit, 50); return {}; }, // for a scripted client, which has no window to close
        // A reply's code block, to be previewed in the same sandbox as the folder's pages (preview.mjs): its address there.
        "POST /api/snippet": b => {
            const text = String(b.text ?? ""), kind = b.kind === "svg" ? "svg" : "html";
            if (!h.preview || Buffer.byteLength(text) > 1e6) throw fail(400, "a code block of at most 1 MB is previewed");
            return { address: h.preview.base + h.preview.snippet(text, kind) };
        },
        // The servers on this PC that began to listen since the app started (tools/listening.mjs), which the preview pane
        // may show a page from: a build tool's dev server, for one. `mine`: one of the working folder's (its command line
        // names the folder) or started from the pane; `started`: started from the pane (dev-server.mjs). With `path`, a
        // page of the folder: the dev script of its package, which the pane offers to start.
        "POST /api/servers": async b => {
            const script = typeof b.path === "string" && b.path ? devScript(h.root, b.path) : null;
            return { servers: await serversOf(h), script: script && { command: script.command, dir: script.dir, text: script.text, installed: script.installed, subject: script.subject } };
        },
        // The dev script of a page's package, started (dev-server.mjs) once the person has been shown it in a command's
        // question (`shown`, its subject) and said Start: its server's address once it has written it.
        "POST /api/servers/start": async b => ({ server: await h.dev.start(String(b.path ?? ""), b.shown) }),
        "POST /api/servers/stop": b => { h.dev.stop(b.port); return {}; },
        // The preview's network: off, a page loads and sends nothing beyond the preview's server (preview.mjs, CLOSED).
        "POST /api/preview-network": b => { h.previewNetwork = b.on === true; tell.emit({ type: "network", network: h.previewNetwork }); return {}; },
        // Keyhole.exe's window may close: the page has asked about an edit not saved (app/web/main.js, `keyholeClosing`).
        "POST /api/close": b => ({ closed: shellClose(b.asking === true) }),
        "POST /api/answer": b => {
            // "chat" and "always" allow an MCP server's tool, in this conversation or in every one (allow.mjs).
            const tool = h.chat.items.find(i => i.id === b.id)?.ask?.kind === "tool";
            if (!(["once", "session", "all", "deny"].includes(b.choice) || (tool && ["chat", "always"].includes(b.choice))) || !h.asks.has(b.id)) throw fail(400, "no such question");
            h.asks.get(b.id)(b.choice);
            return {};
        },
        // The answer to a question of the model's (the tool Ask): one of its options, or the person's own words.
        "POST /api/choose": b => {
            const item = h.chat.items.find(i => i.id === b.id), text = String(b.text ?? "").trim().slice(0, 2000);
            if (!h.asks.has(b.id) || item?.ask?.kind !== "choose" || !text) throw fail(400, "no such question");
            h.asks.get(b.id)(text);
            return {};
        },
        // The skills the message box offers after "/" (skills.mjs): each one's name and what it is for.
        "POST /api/skills": () => ({ skills: skills(h.root).map(({ name, description }) => ({ name, description })) }),
        "POST /api/allow": b => { turns.allow(b.all === true); return {}; },
        // OpenCode set up for the running engine at the person's word, or that taken out again (opencode.mjs): each call
        // answered with whether it is set up, for the card "Use it from other programs" (web/screens/connect.js). `there`: the
        // lines alone, for OpenCode on another device.
        "POST /api/opencode": b => {
            if (!h.ready || !h.served?.ctx) throw fail(409, "the engine is not running");
            const served = { url: h.engine.origin, ...h.served, sees: h.env.sees === true }, lan = h.app?.lan();
            if (b.there === true && lan) return { text: opencodeState({ ...served, ...lan }).text };
            try {
                if (b.do === "set") setUp(served);
                else if (b.do === "undo") undo();
            } catch (e) { throw fail(409, e.message); }
            return opencodeState(served);
        },
        "POST /api/new": () => { idle(); begin(fresh(h.root)); return {}; },
        "POST /api/open": b => { idle(); const chat = chats.load(String(b.id)); h.jobs?.settle(chat); begin(chat); return {}; },
        // A background job's Stop, from its row (jobs.mjs): the model is told with the next step or message.
        "POST /api/jobs/stop": async b => {
            try { await h.jobs.stop(Math.trunc(Number(b.n)), { chat: h.chat.id, by: "user" }); } catch (e) { throw fail(400, e.message); }
            return {};
        },
        "POST /api/delete": b => {
            if (b.id === h.chat.id) {
                idle();
                Object.assign(h, { chat: fresh(h.root), used: 0, notes: [], tally: null }); // an undo's note was about the conversation that is gone
            }
            chats.remove(b.id);
            tell.emit(tell.snapshot());
            return {};
        },
    };
    return h.app ? { ...api, ...mcp?.routes, ...h.app.routes } : api;
}
