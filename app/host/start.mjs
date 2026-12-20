// The agent host of Keyhole's app. The engine runs no tools and reads no files: the host holds the conversation,
// sends it to the engine's Messages API, runs the tools the model calls in the working folder (the directory it is
// started in), asks the person before anything that could do harm, and streams it all to the page (app/web).
//
// What the model may do, and what the person is asked first, is in allow.mjs. The app's setting "MCP servers" adds the
// tools of the servers it switches on (mcp-link.mjs), each call asked as a command is. What is written to
// the terminal is counts and seconds, never what was said, a command or a path. Conversations are files under
// the app data directory's chats, written by the host alone (chats.mjs).
//
// The host's state is one object, `h`, which its parts share: tell.mjs (what the page is told), chats.mjs (the
// conversations' files), engine-link.mjs (the engine's calls), mcp-link.mjs, turn.mjs (a turn) and routes.mjs (the
// page's calls), served by server.mjs. With the app (`opts.app`), app.mjs owns the engine.
import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { KEYHOLE, fold, port } from "../common.mjs";
import { owner } from "../app.mjs";
import { browser } from "./browser.mjs";
import { chatLog } from "./chat-log.mjs";
import { devServers } from "./dev-server.mjs";
import { chats as chatFiles, fresh, kept } from "./chats.mjs";
import { link as engineLink } from "./engine-link.mjs";
import { changes } from "./changes.mjs";
import { ceiling, instructions, wide } from "./folder.mjs";
import { mcpLink } from "./mcp-link.mjs";
import { previewServer } from "./preview.mjs";
import { routes } from "./routes.mjs";
import { serve } from "./server.mjs";
import { serversOf } from "./servers.mjs";
import { shellClose, shellWaits } from "./shell.mjs";
import { listed, sent, skills } from "./skills.mjs";
import { reader } from "./status.mjs";
import { tell as pageEvents } from "./tell.mjs";
import { turns as turnsOf } from "./turn.mjs";
import { jobs } from "./jobs.mjs";
import { installer, releaseHome } from "./update-install.mjs";
import { updateChecker } from "./updates.mjs";
import { watcher } from "./watch.mjs";
import { toolJob } from "../tools/job.mjs";
import { listening } from "../tools/listening.mjs";
import { local } from "../tools/look.mjs";
import { scale } from "../tools/sizes.mjs";

/** Starts the host in the working folder (the process's). Gives its address, its token, `quit`, and `ended`,
 *  which resolves when it has quit: asked to, or because the window is gone. */
export async function start(opts) {
    const root = fs.realpathSync(process.cwd()); // the app moves it (`move`) when a start names another folder
    const engine = new URL(opts.engine); // and names another port, if its setting does
    if (engine.hostname !== "127.0.0.1" || engine.protocol !== "http:") throw new Error("the engine is on this PC: --engine http://127.0.0.1:PORT");
    // The context is the engine's own (it says so once it answers), or less if --ctx names less.
    const ctx = opts.ctx || 32768;
    const allowed = { all: opts.app ? !opts.app.settings.get().asks : false, write: false, commands: new Set(), sites: new Set(), folders: [], calls: new Set(),
        wide: wide(root), ports: [port(engine)] }; // the app's setting says whether it asks at first
    let ended;
    const h = {
        opts, root, engine, ctx, allowed, token: crypto.randomBytes(32).toString("hex"),
        system: instructions(root),
        status: null, // the engine's log as the page shows it, read anew from its start for each engine the app starts (below)
        pages: new Set(), asks: new Map(), env: { bash: opts.bash, ports: allowed.ports, sees: false, signal: null, ceiling: ceiling(root), job: opts.job === undefined ? toolJob() : opts.job,
            listening: opts.listening === undefined ? listening(allowed.ports) : opts.listening },
        notes: [], // what the model is told with the person's next message: a change of its own that was undone
        chat: fresh(root), chats: kept(opts.chats), busy: false, abort: null, ready: false, used: 0, shown: "", settle: null, tally: null, flying: null, toldTurn: "",
        leaving: null, mcp: null, app: null, next: null, // next: the new version's Keyhole.exe, started as this app quits (an update's restart)
        unclaimed: !!opts.window, // without a window the token goes to whoever started the host, on its standard output
        log: line => opts.quiet || console.error(line),
        quit: () => quit(),
        // Whether the model is offered the tool Show: the app's setting "Let the model open the preview"; on without the app.
        showing: () => opts.app?.settings?.get().showPreview !== false,
        preview: null, appOrigin: "", // the live preview's own server (preview.mjs), and the app's page's origin, to which it posts
        // Whether a preview's page may load and send beyond that server: the pane's switch, off at each start. A page the
        // model wrote can read the folder's files and hold anything the model put in it; on, it could send all of that to
        // any site with no question asked, so it is on only once the person turns it on.
        previewNetwork: false,
    };
    // A file the conversation at hand may write anew with no question (tools/files.mjs, `known`): one made since its
    // first message was sent (what a command of it made: a scaffold's files, a build's), or one the model has read in it.
    h.env.own = target => {
        const began = h.chat.items.find(item => item.t === "user")?.at ?? Infinity, born = fs.statSync(target, { throwIfNoEntry: false })?.birthtimeMs ?? 0;
        return born >= began || (h.chat.reads ?? []).some(p => fold(p) === fold(target));
    };
    // How many times their base sizes a Read and a WebFetch give in a call (tools/sizes.mjs): by the context, and by how
    // fast this engine has read in this session, which its log says once its first request has ended (read here, since
    // the call may come before the next look at the log).
    h.env.scale = () => { try { h.status.poll(); } catch {} return scale(h.ctx, h.status.view().counts.read); };
    // The host's own browser without a window (browser.mjs), started with the first call that needs it: the tool Look gets
    // a page from it as pictures, and Show what went wrong as the page it showed loaded. A page of the folder is loaded as
    // the pane loads it, from the preview's server, and under the pane's switch of the network (`closed`). `opts.look`: a
    // check's own, or none (null). Look is offered where the model sees pictures and there is a browser (`looking`); a
    // page of a server on this PC is looked at unasked where the server is the folder's own (`mine`: their ports, for a
    // call that names such a page; allow.mjs).
    const looks = opts.look === undefined ? browser({ home: path.join(path.dirname(opts.chats), "browser") }) : opts.look;
    h.env.look = looks && { there: looks.there, page: looks.look, base: () => h.preview.base, closed: () => h.previewNetwork !== true, servers: () => serversOf(h) };
    h.looking = () => h.env.look?.there === true && h.env.sees === true;
    h.mine = async a => (local(a) ? (await serversOf(h)).filter(s => s.mine).map(s => s.port) : []);
    // Whether the model is offered the tool Skill and told the skills' names: the app's setting "Let the model pick
    // skills"; off without the app. The system text is made again, its day kept, where what it says may have changed:
    // a setting, the folder, a skill installed since (each turn looks). Only a change makes the engine read it again.
    h.picking = () => opts.app?.settings?.get().pickSkills === true;
    h.resystem = (show = h.showing(), pick = h.picking()) => {
        const day = /Today is (\S+)\./.exec(h.system)?.[1], list = pick ? listed(skills(h.root)) : "";
        const now = instructions(h.root, day, show, h.looking()) + (list && "\n" + list);
        if (now !== h.system) h.system = now;
    };
    h.resystem();
    // The tool Skill: a skill of the working folder by its name, sent once a conversation by the person's naming it
    // (routes.mjs) and as often as the model loads it.
    h.env.skill = name => {
        const skill = skills(h.root).find(s => s.name.toLowerCase() === name.trim().replace(/^\//, "").toLowerCase());
        if (!skill) throw new Error(`there is no skill named ${name}: the system text lists them`);
        h.chat.skills = [...new Set([...(h.chat.skills ?? []), skill.name])];
        return sent(skill, "model");
    };
    h.dev = devServers(h); // the dev servers the person starts from the preview pane (dev-server.mjs)
    const whenEnded = new Promise(resolve => (ended = resolve));
    const tell = pageEvents(h), chats = chatFiles(h, tell), mcp = mcpLink(h, tell), link = engineLink(h);
    // What the engine's log says goes into the conversation whose turn it is too (chat-log.mjs), where there is a log.
    const keep = opts.log ? chatLog(h, chats) : null, readLog = () => reader(opts.log, opts.effort, keep?.take);
    h.status = readLog();
    // Background commands (jobs.mjs): each one's row on the page and in its conversation follows how it stands.
    h.jobs = jobs({ folder: path.join(path.dirname(opts.chats), "jobs"), update(job, view) {
        const n = job.chat === h.chat.id ? h.chat.items.findIndex(item => item.id === job.call) : -1;
        if (n >= 0) { tell.patch(n, { job: view }); if (view.state !== "running") chats.save(); }
        else if (view.state !== "running") chats.change(job.chat, items => { const item = items.find(i => i.id === job.call); if (item) item.job = view; });
    } });
    h.env.jobs = h.jobs;
    const files = changes(h, { tell, chats });
    h.files = files.summary; // the side bar's list of files, in every snapshot (tell.mjs)
    const turns = turnsOf(h, { tell, chats, link, mcp, keep, changes: files });
    // The live preview: the folder served at an origin of its own, and watched, so that a page in the preview is loaded
    // again when one of its files changes.
    h.preview = await previewServer(h);
    allowed.ports.push(h.preview.port); // the web tools never fetch it
    const watch = watcher(h, tell);
    watch.follow();

    // A newer release of Keyhole (updates.mjs), with the app alone: asked for once a launch, only where the app was given a
    // way to ask (main.mjs gives it the network's fetch; the checks give a fake one, or none), while the setting is on. In a release's
    // folder it is installed in this same folder (update-install.mjs): unpacked into .update, then put in place at the
    // restart, which starts the new Keyhole.exe once this app's window is gone (one Keyhole.exe runs at a time: started
    // while this window is open, it would bring this window to the front and end) and quits as the window's close makes
    // the app quit, the engine stopped first. Each start in a release's folder finishes an update cut short and deletes
    // what the last one moved aside, again a minute later for what the old version still held at the start, unless an
    // update has begun by then.
    const told = () => h.app && tell.emit({ type: "app", app: h.app.view() });
    const home = opts.app?.home ?? KEYHOLE;
    const install = opts.app && installer({ home, fetch: opts.app.fetch, tell: told, say: line => h.log(line),
        restart: opts.app.restart ?? (exe => { h.next = exe; if (!shellClose(false)) setTimeout(h.quit, 50); }) }); // the page's call answered first
    if (install && releaseHome(home)) {
        install.tidy();
        setTimeout(() => install.tidy(), 60_000).unref(); // not once an update has begun: it uses .update
    }
    const updates = opts.app ? updateChecker({ file: path.join(path.dirname(opts.app.settings.file), "updates.json"), fetch: opts.app.fetch, install,
        on: () => opts.app.settings.get().updates !== false, tell: told, say: line => h.log(line) }) : null;

    // The Keyhole app (--app): the host owns the engine (app.mjs). A start may name another working folder: the
    // tools then work there, what the session allowed is forgotten, and a conversation of the old folder is kept
    // and a new one begun. A new engine's log is read from its start; when the engine is gone, the host waits for
    // the next one to answer.
    h.app = opts.app && owner({ ...opts.app, updates, log: opts.log, hooks: {
        emit(e) { tell.emit(e); tell.status(); }, // and the status with it, which follows the app's state: the page never shows the one without the other
        move(dir) {
            if (fold(dir) === fold(h.root)) return;
            process.chdir(dir);
            h.root = fs.realpathSync(dir);
            h.system = "";
            h.resystem(); // this folder's skills, and today
            watch.follow();
            Object.assign(h.allowed, { write: false, commands: new Set(), sites: new Set(), folders: [], calls: new Set(), wide: wide(h.root) });
            h.env.ceiling = ceiling(h.root);
            mcp.sync(); // the MCP servers run in the working folder, and the folder's own may be others: they start anew here
            if (h.chat.items.length) Object.assign(h, { chat: fresh(h.root), used: 0, notes: [], tally: null });
            else h.chat.folder = h.root; // one with nothing said yet moves with the tools: it is held where its first message is sent
            tell.emit(tell.snapshot());
        },
        effort(word) { if (opts.effort !== word) { opts.effort = word; tell.emit(tell.snapshot()); } },
        settings(now) {
            mcp.sync(); // the MCP servers switched on start now, those switched off end now
            h.resystem(now.showPreview !== false, now.pickSkills === true); // the tool Show, and the skills' list
            updates?.changed(); // "Check for updates" turned on asks now if this launch has not, off takes the notice away
        },
        port(number) { h.engine = new URL(`http://127.0.0.1:${number}`); h.allowed.ports[0] = number; }, // the web tools never fetch it
        started() { keep?.started(); Object.assign(h, { status: readLog(), ready: false, used: 0 }); },
        gone() { Object.assign(h, { ready: false, ctx: opts.ctx || 32768 }); h.env.sees = false; },
        busy: () => h.busy,
        abort: () => h.abort?.abort(),
        wide: dir => wide(dir),
        note() { try { h.status.poll(); } catch {} return h.status.view().note; },
        say: line => h.log(line),
        mcp: () => mcp.view(), // the MCP servers as the page shows them
    } });
    if (h.app) mcp.sync(); // the MCP servers switched on start with the app, so that the first message finds them ready

    h.system = instructions(root, undefined, h.showing());
    const server = await serve(h.token, routes(h, { tell, chats, turns, changes: files, mcp }), h.preview.origin);
    h.allowed.ports.push(server.address().port);
    h.appOrigin = `http://127.0.0.1:${server.address().port}`;

    // The status: the log, twice a second, and whether the engine answers yet. The page is told when it changes.
    const tick = async () => {
        try { h.status.poll(); } catch {} // a log that cannot be read just now is read at the next look
        const app = h.app;
        if (!h.ready && (!app || app.looking())) {
            // The engine answers: it says how long its context is and whether the model sees pictures, and its model's id,
            // which the Engine screen gives other programs with the engine's address (web/screens/connect.js); and the
            // kernel shapes its load took (`tune`: tuned, checked, built-in, unverified or none; null from an engine of a
            // release before it), which the Start page and the Settings screen say (web/screens/tune.js).
            const models = await fetch(new URL("/v1/models", h.engine), { signal: AbortSignal.timeout(1000) }).then(res => (res.ok ? res.json() : null), () => null);
            const says = models?.data?.[0]?.keyhole ?? {};
            if (models && (!app || app.looking())) {
                Object.assign(h, { ready: true, ctx: Math.min(opts.ctx || says.context || 32768, says.context || Infinity),
                    served: { id: String(models.data?.[0]?.id ?? ""), ctx: Number(says.context) || 0, tune: typeof says.tune === "string" ? says.tune : null } });
                h.env.sees = says.pictures === true;
            }
            if (h.ready) app?.answered();
        }
        tell.status();
        tell.told(); // the log's count of the reply being written, or of the prompt being read
        tell.nudge();
    };
    await tick();
    const ticking = setInterval(tick, 500);
    updates?.start();
    function quit() {
        clearInterval(ticking);
        clearTimeout(h.leaving);
        // The update's new version, once this app's window is gone: it waits for this Keyhole.exe to end, then starts. The
        // settings file and the conversations' folder this app was given go to it too.
        if (h.next) {
            const given = ["--settings", "--chats"].flatMap(name => (process.argv.includes(name) ? [name, process.argv[process.argv.indexOf(name) + 1]] : []));
            spawn(h.next, given, { cwd: path.dirname(h.next), detached: true, stdio: "ignore" }).on("error", e => h.log(`update: the new version did not start (${e.message})`)).unref();
            h.next = null;
        }
        h.abort?.abort();
        for (const res of h.pages) res.end();
        h.pages.clear(); // a turn that is still ending has no page left to tell
        server.close();
        server.closeAllConnections();
        h.preview.close();
        watch.stop();
        looks?.end(); // the host's own browser, if it runs
        const trees = [h.dev.end(), h.jobs.end()]; // the dev servers started from the pane, and the background commands, as every command ends with the app
        h.env.job?.end(); // what the commands left running ends now (tools/job.mjs)
        // While Claude Code's terminal is open, the engine stays for it (app.mjs, `end`): Keyhole.exe, whose window has
        // closed, is told so, and waits for this host for as long as that terminal is open (docs/app.md, "Claude Code").
        let claude = null;
        if (h.app?.claudeOpen()) {
            shellWaits(true);
            claude = setInterval(() => { if (!h.app.claudeOpen()) { clearInterval(claude); shellWaits(false); } }, 250);
            claude.unref();
        }
        // The app's engine is stopped and the rig free before the host ends (after Claude Code's terminal, if one is open),
        // the MCP servers have ended, and so have the dev servers and the background commands with all they started.
        Promise.all([h.app?.end(), mcp.close(), ...trees]).then(() => { clearInterval(claude); ended(); });
    }
    h.log(`chat host: listening on 127.0.0.1:${server.address().port}; effort ${opts.effort}; ${h.chats.length} conversations kept`);
    return { url: `http://127.0.0.1:${server.address().port}`, token: h.token, quit, ended: whenEnded };
}
