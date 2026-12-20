// What a call of the model's needs before it may run: nothing, or the person's word.
import fs from "node:fs";
import path from "node:path";
import { file, fold, port, under } from "../common.mjs";
import { actual, locate, writable } from "../tools/files.mjs";
import { aim, local } from "../tools/look.mjs";
import { wide } from "./folder.mjs";

/** Whether a command ends processes by their program's name where that name is the app's own: the host is a node.exe
 *  (as the engine's watcher is, and a project's dev server), so `taskkill /F /IM node.exe` ends Keyhole with the server
 *  it was meant for. In one session the model had started a site's preview server with `&`; as its next call began,
 *  the host, the engine's watcher and another program's node.exe all ended in the same second, with no error of their
 *  own and nothing in Windows' logs, and the window said its host was gone, the rig still held: what a command that
 *  ends every node.exe does (the call itself was lost with the host). Read from the command's words (taskkill by image name or by a filter of
 *  it, PowerShell's Stop-Process by name, pkill and killall, wmic), so a net for the usual forms and no more: a
 *  command can spell the same otherwise. */
export const endsTheApp = command => {
    const own = String.raw`(?:node|keyhole[\w-]*|msedgewebview2)(?:\.exe)?\b|\*`, c = String(command ?? "");
    return new RegExp(String.raw`\btaskkill(?:\.exe)?\b[^\n;|&]*?(?:[/-]{1,2}im\s+["']?(?:${own})|imagename\s+eq\s+["']?(?:${own}))`, "i").test(c)
        || new RegExp(String.raw`\bstop-process\b[^\n;|&]*?-name\s+["']?(?:${own})|\bget-process\s+(?:-name\s+)?["']?(?:${own})[^\n;&]*\|\s*(?:stop-process|kill)\b`, "i").test(c)
        || new RegExp(String.raw`\b(?:pkill|killall)\b[^\n;|&]*?\s["']?(?:${own})`, "i").test(c)
        || /\bwmic\b[^\n;|&]*\b(?:node|keyhole[\w-]*)\.exe\b[^\n;|&]*\b(?:delete|terminate)\b/i.test(c);
};

/** A path as it really is, links followed: its nearest part that is there by its real name, then the rest (`actual`). */
const real = p => { try { return actual(p); } catch { return p; } };
/** Where the links on a path lead, and nothing else: its nearest part that is there with its links followed, then the
 *  rest. Unlike `real`, the names stay as written (a short name such as RUNNER~1 is not spelt out), so that it differs
 *  from the path only where a link is on the way. */
const followed = p => {
    for (let up = p, rest = []; ; rest.unshift(path.basename(up)), up = path.dirname(up)) {
        try { return path.join(fs.realpathSync(up), ...rest); } catch { if (path.dirname(up) === up) return p; }
    }
};

/** What a call needs before it may run: nothing (null), or the person's word. A question has a kind (command,
 *  site, read, write), the key that an answer "for the session" allows from then on, and whether that answer
 *  is offered. What is never allowed is thrown, in the words the model reads. `s` is what the session allows:
 *
 *  - Read, Glob, Grep inside the working folder: free. Outside it, or through a link that leads out: asked;
 *    for the session, that folder, and what it holds but through a link that leads out of it; no answer for the
 *    session where that folder is too wide (`wide`: the home folder, one that holds it, a drive, the system's, where
 *    programs keep their settings). Read in the conversation's own folder of background jobs' output (`s.output`,
 *    host/jobs.mjs): free.
 *  - Write, Edit inside the folder: asked once a session. Outside it, through a link out, in .git or .claude:
 *    never, whatever is allowed (`writable`).
 *  - Bash: every command is asked; for the session, that exact text. Never, whatever is allowed: a command that ends
 *    processes by a name that is the app's own (`endsTheApp`: every node.exe, and the host is one).
 *  - WebFetch: asked by site. Its address is where anything the model has read could be sent to. No site
 *    on the port of the engine, the host or the preview (`s.ports`) is fetched: a name can lead to this PC
 *    between web.mjs's check of its address and the request. That check refuses every local and private
 *    address. WebSearch: free. (The other way out, a page the model writes and
 *    shows in the preview, is closed by the preview's network, off until the person turns it on: preview.mjs.)
 *  - Look at a page of the folder: free, as a read of it is. At a page of a server on this PC: free where the server
 *    is the working folder's own (`s.mine`, their ports: host/servers.mjs); another one is asked about as a site is,
 *    by its port (localhost:8000), since its page is not the project's and its picture goes to the model. Never a
 *    port of the app's own. An address elsewhere is the tool's to refuse.
 *  - Show of a file: never asked (it changes nothing, and the model gets nothing of the file back). Of a page of a
 *    server on this PC, by its address: as a Look at it, since the person's pane loads that page and the model is told
 *    what went wrong as it loaded.
 *  - In a wide folder (`wide`) every read and write is asked, once at a time.
 *  - "MCP", a tool of an MCP server (`a`: its server, its tool and the arguments), by its own name or through
 *    call_tool: every call is asked, as a command is; for the session, that exact call (the same tool with the same
 *    text of arguments); "in this chat", that tool with any arguments in this conversation (`s.tools`); "always",
 *    that tool in every conversation, until the person takes it back (`s.always`, the app's setting). Each by the
 *    server's tool itself: an answer about one tool reached through call_tool allows no other tool of its server.
 *    The search of their tools and their descriptions call nothing and are not asked.
 *  - `s.all`, the page's switch: nothing is asked. */
export function decide(name, a, s) {
    const ask = (kind, key, session = true, more) => (s.all ? null : { kind, key, session, ...more });
    if (name === "MCP") {
        const key = `${a.server} ${a.tool} ${JSON.stringify(a.arguments ?? {})}`, each = `${a.server}/${a.tool}`;
        return s.calls?.has(key) || s.tools?.has(each) || s.always?.includes(each) ? null : ask("tool", key, true, { server: a.server, tool: a.tool, text: JSON.stringify(a.arguments ?? {}, null, 2), each });
    }
    if (name === "Bash") {
        if (endsTheApp(a.command)) throw new Error("this command ends programs by their name, and Keyhole's own host is one of them (a node.exe): it was not run. End the server you started by its process id, "
            + "which the result that started it names (taskkill //PID N //F), or start a server with background: true and end it with Stop");
        return s.commands.has(String(a.command ?? "")) ? null : ask("command", String(a.command ?? ""));
    }
    if (name === "WebFetch") {
        if (!URL.canParse(a.url)) return null; // the tool says what is wrong with it
        const to = new URL(a.url);
        if (s.ports.includes(port(to))) throw new Error("local addresses are not fetched");
        return s.sites.has(to.hostname) ? null : ask("site", to.hostname);
    }
    // A page of a server on this PC, by its port `at`: the folder's own or one allowed for the session is free.
    const server = (at, done) => {
        if (s.ports.includes(at)) throw new Error(`port ${at} is the app's own: nothing of it is ${done}`);
        return s.mine?.includes(at) || s.sites.has(`localhost:${at}`) ? null : ask("site", `localhost:${at}`);
    };
    if (name === "Show") return local(a) ? server(local(a), "shown") : null; // a file, or an address the tool refuses
    if (name === "Look") {
        const at = local(a), given = aim(a).path;
        if (at) return server(at, "looked at");
        if (given === undefined) return null; // an address that is not this PC's: the tool says what it takes
        const { target, inside, linked } = locate(given);
        return inside && !linked && s.wide ? ask("read", target, false) : null; // outside the folder the tool refuses
    }
    if (name === "Write" || name === "Edit") {
        const { root } = writable(file(a));
        return s.wide ? ask("write", file(a), false) : s.write ? null : ask("write", root);
    }
    if (name === "Read" || name === "Glob" || name === "Grep") {
        const { target, inside, linked } = locate(name === "Read" ? file(a) : String(a.path ?? "."));
        if (name === "Read" && s.output && under(target, s.output) && under(real(target), real(s.output))) return null; // not through a link out of it
        if (inside && !linked) return s.wide ? ask("read", target, false) : null;
        if (s.folders.some(f => under(target, f) && under(real(target), real(f)))) return null;
        // The folder an answer for the session would allow, named whole on its button, and the path read, whole, as it
        // really is too where a link leads elsewhere. None for a folder too wide to be one project's (`wide`: the home
        // folder, a drive, the system's, where programs keep their settings), by its name or where a link leads: a
        // click meant for one file there would let the model read every other, ~/.ssh's keys among them. A path of
        // another computer (\\server\share) or a device's (\\.\pipe) is not looked at before the person answers: a
        // look would reach that computer, and Windows would offer it the person's sign-in.
        const folder = name === "Read" ? path.dirname(target) : target, far = /^[\\/]{2}/.test(target);
        const why = wide(folder) || (far ? "" : wide(real(folder))), leads = far ? target : followed(target);
        return ask("read", folder, !why, { path: target, ...(fold(leads) !== fold(target) && { real: leads }), ...(why && { why }) });
    }
    return null;
}
