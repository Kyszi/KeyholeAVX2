// Where the MCP servers the app offers come from, and what of them may be shown. Three places, by name:
//
//   - the app's own list: mcp-servers.json in the app's data folder, which the app's page adds to, edits and empties,
//     in the form of Claude Code's configuration ({"mcpServers": {NAME: ENTRY}}), so that an entry can be copied
//     between the two;
//   - Claude Code's configuration (~/.claude.json): the servers it keeps for the working folder (its member
//     projects[FOLDER].mcpServers, where `claude mcp add` puts a server of the "local" scope), and its user's own
//     (its member mcpServers).
//
// A name in two places is the first place's: the app's own, then the folder's, then the user's, as Claude Code takes
// a folder's server before its user's of the same name. A folder's .mcp.json is not read: a repository someone else
// wrote would name the programs it starts. An entry is a program on this PC (stdio: command, args, env) or a server on
// the web (http, by the protocol's streamable HTTP; sse, by its older transport: url, headers). ${VAR} and
// ${VAR:-default} in its strings are this process's variables, as Claude Code expands them.
//
// Of an entry the page is shown its name, its place, its kind and why it cannot be used; of one of the app's own also
// its command, its arguments and its address, which the person wrote and edits there, and the names of its variables
// and headers. Their values, which hold keys, go to the server's process or to its requests and nowhere else: not to
// the page, the host's log or the model.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DATA, WINDOWS, fold, slash } from "../common.mjs";

export const CLAUDE = path.join(os.homedir(), ".claude.json"); // Claude Code's configuration
export const OWN = path.join(DATA, "mcp-servers.json"); // the app's own list, where the app keeps its settings
export const NAME = /^[A-Za-z0-9_-]{1,64}$/; // a server's name, as Claude Code takes one; it is part of its tools' names
export const KEYHOLE = "keyhole"; // the name that the tools across servers go by (offer.mjs): no server may take it
export const MOST = 64; // servers in the app's own list, and servers switched on, at most
const VARIABLE = /^[A-Za-z_][A-Za-z0-9_]{0,127}$/, HEADER = /^[!#$%&'*+.^_`|~0-9A-Za-z-]{1,128}$/;

/** A JSON file, read again only when it has changed: Claude Code's is some hundred KB, and the page asks for the servers
 *  whenever it is told anything. `why`: "missing", "unreadable", or "". */
const held = new Map();
function json(file) {
    const stat = fs.statSync(file, { throwIfNoEntry: false }), key = `${stat?.mtimeMs}|${stat?.size}`, was = held.get(file);
    if (was?.key === key) return was;
    let value = null, why = "";
    if (!stat) why = "missing";
    else try { value = JSON.parse(fs.readFileSync(file, "utf8")); } catch { why = "unreadable"; }
    const now = { key, value, why };
    held.set(file, now);
    return now;
}
const map = v => (v && typeof v === "object" && !Array.isArray(v) ? v : null);
const words = list => Array.isArray(list) && list.every(w => typeof w === "string");
const strings = m => !!map(m) && Object.values(m).every(v => typeof v === "string");

/** An entry's kind: "stdio" (a program), "http" (a server on the web, by streamable HTTP, or by the older SSE where it
 *  answers only that), "sse" (by the older transport, as its type says), or "" for an entry of no kind this app takes.
 *  An entry without a type is a program where it names a command, and a server on the web where it names an address. */
export function kindOf(e) {
    if (!map(e)) return "";
    const type = typeof e.type === "string" ? e.type.toLowerCase() : e.type;
    if (type === "stdio" || (type === undefined && typeof e.command === "string")) return "stdio";
    if (["http", "streamable-http", "streamablehttp", "streamable_http"].includes(type) || (type === undefined && typeof e.url === "string")) return "http";
    if (type === "sse") return "sse";
    return "";
}

/** What keeps the entry `e` of the server `name` from being started, as it is written, or "". */
export function problem(name, e) {
    if (!NAME.test(name)) return "its name has characters other than letters, digits, _ and -, or more than 64";
    if (name.toLowerCase() === KEYHOLE) return `the name ${KEYHOLE} is the app's own: name the server otherwise`;
    if (!map(e)) return "its entry is not a list of names and values";
    const kind = kindOf(e);
    if (!kind) return `it is of the type ${String(e.type).slice(0, 24)}, which this app does not take`;
    if (kind === "stdio") {
        if (typeof e.command !== "string" || !e.command.trim()) return "it names no command";
        if (e.args !== undefined && !words(e.args)) return "its args are not a list of words";
        if (e.env !== undefined && !strings(e.env)) return "its env is not a list of names and values";
        if (e.env && Object.keys(e.env).some(k => !VARIABLE.test(k))) return "its env names a variable with characters a variable's name does not have";
    } else {
        if (typeof e.url !== "string" || !e.url.trim()) return "it names no address (url)";
        if (e.headers !== undefined && !strings(e.headers)) return "its headers are not a list of names and values";
        if (e.headers && Object.keys(e.headers).some(k => !HEADER.test(k))) return "its headers name one with characters a header's name does not have";
    }
    return "";
}

const VAR = /\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}/g;
/** The entry with ${VAR} and ${VAR:-default} in its strings (the command and its arguments, the variables' values, the
 *  address, the headers' values) taken from `vars`, as Claude Code expands them: ${VAR:-default} is the default where
 *  VAR is not set or empty; ${VAR} where VAR is not set is named in `missing`. `vars` is this process's environment,
 *  whose names Windows compares without case. Gives the entry as a start takes it: { kind, command, args, env } or
 *  { kind, url, headers }. */
export function expand(e, vars = process.env) {
    const missing = new Set();
    const fill = s => s.replace(VAR, (all, name, otherwise) => {
        const v = vars[name];
        if (v !== undefined && !(otherwise !== undefined && v === "")) return v;
        if (otherwise !== undefined) return otherwise;
        missing.add(name);
        return "";
    });
    const each = m => Object.fromEntries(Object.entries(m ?? {}).map(([k, v]) => [k, fill(v)]));
    const kind = kindOf(e);
    const entry = kind === "stdio" ? { kind, command: fill(e.command), args: (e.args ?? []).map(fill), env: each(e.env) } : { kind, url: fill(e.url), headers: each(e.headers) };
    if (kind !== "stdio" && !missing.size) {
        let url = null;
        try { url = new URL(entry.url); } catch {}
        if (!url || !["http:", "https:"].includes(url.protocol)) return { entry, missing: [], why: "its address is not one of http or https" };
    }
    return { entry, missing: [...missing], why: missing.size ? `the variable${missing.size > 1 ? "s" : ""} ${[...missing].join(", ")} ${missing.size > 1 ? "are" : "is"} not set` : "" };
}

/** Whether Claude Code's key of a project is the folder `folder` (it writes C:/Users/... with forward slashes). */
const same = (key, folder) => fold(slash(key)).replace(/\/+$/, "") === fold(slash(folder)).replace(/\/+$/, "");

/** Every server the app could offer in the working folder `folder`, by name, first the app's own, then Claude Code's
 *  for the folder, then Claude Code's user's: each with its place (`source`: "app", "folder" or "claude"), its kind,
 *  its entry as written, why it cannot be started ("" where it can: also a variable it names that is not set), and the
 *  places of the other entries of its name, which it hides. `notes`: why a place could not be read; `claude`: whether
 *  Claude Code's configuration is on this PC. */
export function servers({ claude = CLAUDE, own = OWN, folder = process.cwd(), vars = process.env } = {}) {
    const notes = [], places = [];
    if (own) {
        const mine = json(own);
        if (mine.why === "unreadable") notes.push(`the app's own list of MCP servers (${own}) could not be read`);
        places.push(["app", map(map(mine.value)?.mcpServers) ?? {}]);
    }
    const theirs = json(claude);
    if (theirs.why === "unreadable") notes.push("Claude Code's configuration (~/.claude.json) could not be read");
    const projects = map(map(theirs.value)?.projects) ?? {}, key = Object.keys(projects).find(k => same(k, folder));
    places.push(["folder", map(map(projects[key])?.mcpServers) ?? {}], ["claude", map(map(theirs.value)?.mcpServers) ?? {}]);
    const byName = new Map();
    for (const [source, list] of places) for (const [name, entry] of Object.entries(list)) {
        const at = byName.get(name);
        if (at) { at.hides.push(source); continue; }
        const why = problem(name, entry) || expand(entry, vars).why;
        byName.set(name, { name, source, entry, kind: kindOf(entry), why, hides: [] });
    }
    return { list: [...byName.values()], notes, claude: !!theirs.value };
}

/** What the page is shown of a server (`servers`): never the value of a variable or of a header. */
export function shown(s) {
    const out = { name: s.name, source: s.source, kind: s.kind, why: s.why, hides: s.hides };
    if (s.source !== "app" || !map(s.entry)) return out;
    const e = s.entry;
    return { ...out, command: typeof e.command === "string" ? e.command : "", args: words(e.args) ? e.args : [], url: typeof e.url === "string" ? e.url : "",
        env: Object.keys(map(e.env) ?? {}), headers: Object.keys(map(e.headers) ?? {}) };
}

/** The app's own list as it is kept, by name (with the values of its variables and headers), and its writing: whole,
 *  under another name first and then renamed, as the settings are. */
export const ownList = file => ({ ...(map(map(json(file).value)?.mcpServers) ?? {}) });
export function saveOwn(file, list) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file + ".part", JSON.stringify({ mcpServers: list }, null, 1));
    fs.renameSync(file + ".part", file);
    held.delete(file);
}

/** An entry as the app keeps it: the fields this app uses and no others (a README's "disabled", "autoApprove" or
 *  "alwaysAllow" is left out: every call is asked here as the app's settings say). On Windows a script of npm's or
 *  Python's (npx, uvx, a .cmd) is no program: started as Claude Code advises, `cmd /c` first, where none of its words
 *  holds a character cmd would read. */
export function kept(e) {
    const kind = kindOf(e), out = { type: kind };
    if (kind === "stdio") {
        Object.assign(out, { command: e.command, args: e.args ?? [] }, e.env && Object.keys(e.env).length ? { env: e.env } : {});
        const script = /^(npx|npm|pnpm|yarn|bunx|uvx|[^\\/]*\.(cmd|bat))$/i.test(path.basename(String(out.command)));
        if (WINDOWS && script && [out.command, ...out.args].every(w => !/["&|<>^%!\r\n]/.test(w))) [out.command, out.args] = ["cmd", ["/c", out.command, ...out.args]];
    } else Object.assign(out, { url: e.url }, e.headers && Object.keys(e.headers).length ? { headers: e.headers } : {});
    return out;
}

/** JSON as a server's README gives it: as it is, or, where it is not JSON as it is, with its comments and the commas
 *  before a closing bracket taken out, and in braces where it begins with a name ("github": {...}). */
function lenient(text) {
    const s = String(text ?? "").trim();
    try { return JSON.parse(s); } catch {}
    let out = "";
    for (let i = 0; i < s.length;) {
        const c = s[i];
        if (c === '"') { // a string, as it is
            let j = i + 1;
            while (j < s.length && s[j] !== '"') j += s[j] === "\\" ? 2 : 1;
            out += s.slice(i, j + 1);
            i = j + 1;
        } else if (c === "/" && s[i + 1] === "/") { while (i < s.length && s[i] !== "\n") i++; }
        else if (c === "/" && s[i + 1] === "*") { const end = s.indexOf("*/", i + 2); i = end < 0 ? s.length : end + 2; }
        else if (c === ",") { // a comma before a closing bracket, past white space, is left out
            let j = i + 1;
            while (/\s/.test(s[j] ?? "")) j++;
            if (s[j] !== "}" && s[j] !== "]") out += c;
            i++;
        } else { out += c; i++; }
    }
    try { return JSON.parse(out); } catch {}
    try { return JSON.parse(`{${out}}`); } catch (e) { throw new Error(`it is not JSON (${e.message.replace(/^JSON\.parse: /, "").slice(0, 120)})`); }
}

/** The servers of a pasted snippet: {"mcpServers": {NAME: ENTRY}} (Claude Code's and Claude Desktop's form), {"servers":
 *  {...}} or {"mcp": {"servers": {...}}} (VS Code's), a bare {NAME: ENTRY}, or one entry with its "name". Gives each
 *  with its name, or throws why none could be read. */
export function pasted(text) {
    const value = lenient(text), entry = v => !!map(v) && (typeof v.command === "string" || typeof v.url === "string");
    let found = map(value?.mcpServers) ?? map(value?.servers) ?? map(map(value?.mcp)?.servers) ?? map(map(value?.mcp)?.mcpServers);
    if (!found && entry(value)) {
        if (typeof value.name !== "string" || !value.name) throw new Error('one server\'s entry needs its "name"');
        const { name, ...rest } = value;
        found = { [name]: rest };
    }
    if (!found && map(value) && Object.keys(value).length && Object.values(value).every(entry)) found = value;
    if (!found || !Object.keys(found).length) throw new Error('no server was found in it: paste {"mcpServers": {"NAME": {"command": ...}}}, as a server\'s README gives it');
    return Object.entries(found).map(([name, e]) => ({ name, entry: e }));
}

/** A server of the app's own from the page's form: { name, kind, command, args, url, env: [{ name, value }],
 *  headers: [{ name, value }] }, where a variable or header given without a value keeps the one `old` has. Throws why it
 *  cannot be kept. */
export function fromForm(f, old = {}) {
    const kind = ["stdio", "http", "sse"].includes(f?.kind) ? f.kind : "";
    if (!kind) throw new Error("a server is a program (stdio) or a server on the web (http or sse)");
    const pairs = (list, was, what) => {
        if (!Array.isArray(list) || list.length > 64) throw new Error(`the ${what} are a list of names and values`);
        const out = {};
        for (const p of list) {
            const name = String(p?.name ?? "").trim();
            if (!name) continue;
            if (typeof p.value === "string") out[name] = p.value;
            else if (typeof map(was)?.[name] === "string") out[name] = was[name];
            else throw new Error(`${what === "variables" ? "the variable" : "the header"} ${name.slice(0, 64)} has no value`);
        }
        return out;
    };
    const e = kind === "stdio"
        ? { type: kind, command: String(f.command ?? "").trim(), args: Array.isArray(f.args) ? f.args.map(String) : [], env: pairs(f.env ?? [], old.env, "variables") }
        : { type: kind, url: String(f.url ?? "").trim(), headers: pairs(f.headers ?? [], old.headers, "headers") };
    const name = String(f.name ?? "").trim(), why = problem(name, e);
    if (why) throw new Error(why);
    return { name, entry: kept(e) };
}
