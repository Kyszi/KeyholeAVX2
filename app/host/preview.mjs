// The live preview's own HTTP server (app/web/pane/preview.js): the files of the folder the tools work in, read only, on
// 127.0.0.1 at a port of its own. The page shows a file of it in a frame sandboxed with scripts alone (no same origin), so a
// page the model wrote runs at an opaque origin of its own: it cannot reach the app, whose server answers no other origin
// and wants its token (server.mjs), nor anything but the folder, which is all this server serves.
// - Every address begins with a random path, new at each start, which a page elsewhere in a browser cannot guess.
// - Its Host must be this server's own address: a name made to resolve here is refused.
// - GET and HEAD only. A path is the folder's: none that leads out of it (.., a link out), none with a part that begins
//   with a dot (.git, .env, .claude), no listing of a folder (a folder gives its index.html).
// - Any origin may read an answer (Access-Control-Allow-Origin: *): a sandboxed page's own origin is opaque, and its
//   module scripts, its fonts and its fetches of its own files need that. Nothing outside the folder is ever served.
// - An HTML page gets a short script before its own (PROBE): it sends the page's errors and console.error lines to the
//   app's page alone (postMessage to the app's origin), which counts them under the preview, and the addresses the
//   network's policy kept it from, which the pane names beside its switch; and where the sandbox refuses the page its
//   storage (localStorage, sessionStorage), it gives it one that lasts until the page is loaded again. A file the page
//   names from its site's root (/assets/site.css, as a build tool's output does) is at an address this server has not,
//   since every address of it begins with the random path: the probe says so ("rooted"), and the pane answers with
//   its bar of servers, where the page's own server shows it (web/pane/preview.js).
// - A reply's code block (HTML, SVG) is served too, as the page sends it (`snippet`), at an address of its own.
// - With the pane's switch "Network" off, as it is at each start, a page or an SVG gets a Content-Security-Policy that
//   lets it load and send nothing beyond this server (CLOSED).
// - A page or an SVG is sandboxed by its own answer too (SANDBOX), wherever it is opened: in the browser ("Open in the
//   browser") or in a frame that has no sandbox of its own (the PDF's), it still runs at an opaque origin, not at
//   127.0.0.1's, whose cookies other servers of this PC may have set.
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { under } from "../common.mjs";

const TYPES = { ".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8", ".xhtml": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8", ".cjs": "text/javascript; charset=utf-8", ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8", ".txt": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8", ".csv": "text/csv; charset=utf-8", ".xml": "application/xml",
    ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp", ".ico": "image/x-icon",
    ".avif": "image/avif", ".woff": "font/woff", ".woff2": "font/woff2", ".ttf": "font/ttf", ".otf": "font/otf", ".wasm": "application/wasm", ".pdf": "application/pdf",
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg", ".mp4": "video/mp4", ".webm": "video/webm" };
const HEADERS = { "cache-control": "no-store", "x-content-type-options": "nosniff", "referrer-policy": "no-referrer", "access-control-allow-origin": "*", "cross-origin-resource-policy": "cross-origin" };

/** The script put before an HTML page's own, for the app's page at `app` (its origin). It is put in as one line (`probed`),
 *  so that the page's own lines keep their numbers in what its errors say; it holds no comment that ends with a line.
 *  A file named from the site's root is told after the error's own line ("rooted"): a build tool's source named so is told
 *  as a source. */
const PROBE = app => `<script>(() => {
  const to = ${JSON.stringify(app)};
  const text = x => { if (x instanceof Error) return x.message; if (typeof x !== "object" || x === null) return String(x); try { return JSON.stringify(x); } catch { return String(x); } };
  const say = (kind, words) => { try { parent.postMessage({ keyhole: "console", kind, text: String(words).slice(0, 1000) }, to); } catch {} };
  const top = "/" + location.pathname.split("/")[1] + "/";
  addEventListener("error", e => {
    const t = e.target, src = t && t !== window && (t.src || t.href);
    let at = null;
    try { at = src ? new URL(String(src), location.href) : null; } catch {}
    say("error", src ? "could not load " + String(src).split("/").pop() : (e.message || "an error") + (e.filename ? " (" + e.filename.split("/").pop() + ":" + e.lineno + ")" : ""));
    if (at && at.host === location.host && !at.pathname.startsWith(top)) say("rooted", at.pathname);
  }, true);
  addEventListener("unhandledrejection", e => say("error", "a promise failed: " + text(e.reason)));
  addEventListener("securitypolicyviolation", e => { if (/^(https?|wss?):/i.test(e.blockedURI)) say("kept", e.blockedURI); }, true);
  for (const kind of ["error", "warn"]) { const was = console[kind].bind(console); console[kind] = (...all) => { say(kind, all.map(text).join(" ")); was(...all); }; }
  for (const name of ["localStorage", "sessionStorage"]) {
    try { void window[name].length; } catch {
      const held = new Map(), store = { getItem: k => (held.has(String(k)) ? held.get(String(k)) : null), setItem: (k, v) => void held.set(String(k), String(v)), removeItem: k => void held.delete(String(k)),
        clear: () => held.clear(), key: i => [...held.keys()][i] ?? null, get length() { return held.size; } };
      try { Object.defineProperty(window, name, { value: store, configurable: true }); } catch {}
    }
  }
  addEventListener("load", () => say("loaded", location.pathname.split("/").slice(2).join("/")));
})();</script>`;
/** An HTML page with the probe before its own scripts: after <head>, else after <html>, else after its doctype. Its own
 *  scripts from the folder (a relative address) are fetched as CORS requests (`crossorigin`), which this server answers:
 *  an error in a script of another origin than the page's, as every script is to a sandboxed page, would be told only as
 *  "Script error.". A script from elsewhere is left as it is, since its server may not answer so.
 *  Done in time proportional to the page's length: a tag's text is taken up to its ">" once (`tag`), and a "<script"
 *  inside another tag's text is that tag's, not one of its own. Lookaheads over [^>]* from every "<script" took time
 *  that grew with the square of the page's length where tags were not closed (a page of 256 KB, 10 s), and a page is
 *  probed at every load of the preview, on the host's only thread. */
export function probed(page, app) {
    const own = page.replace(/<script\b([^>]*)/gi, (whole, rest) => (/\bcrossorigin\b/i.test(rest) || !/\bsrc\s*=\s*["']?(?!["']|[a-z][\w+.-]*:|\/\/)/i.test(rest) ? whole : "<script crossorigin" + rest));
    const at = tag(own, /<head\b/i) ?? tag(own, /<html\b/i) ?? /^\s*<!doctype[^>]*>/i.exec(own);
    const cut = at ? at.index + at[0].length : 0;
    return own.slice(0, cut) + PROBE(app).replace(/\n\s*/g, " ") + own.slice(cut);
}

/** The first tag of `text` that `start` begins, up to its ">", as a match ({ index, 0 }); null where it has none. A tag
 *  that begins later has no ">" either where the first has none. */
function tag(text, start) {
    const at = start.exec(text), close = at ? text.indexOf(">", at.index) : -1;
    return close < 0 ? null : { index: at.index, 0: text.slice(at.index, close + 1) };
}

/** With the network off (the pane's switch, `h.previewNetwork`), what a page may load and send: this server's origin, and
 *  its own inline code, styles and data: and blob: addresses; nothing elsewhere. Such a policy does not govern where the
 *  page's frame goes (a link, or its script setting its location): there the app's page allows this server and
 *  localhost alone (server.mjs). Nor does it govern a hint to connect early (`<link rel=preconnect>`), which still has
 *  the browser look up a name and open a connection to it, or WebRTC: docs/app.md says what each of them still lets out. */
const CLOSED = origin => `default-src ${origin} 'unsafe-inline' 'unsafe-eval' data: blob:; form-action 'none'; base-uri ${origin}`;
/** The sandbox of every page and SVG, the preview frame's own: scripts, and nothing more. */
const SANDBOX = "sandbox allow-scripts";

/** A code block of a reply, kept for its preview (`snippet`): at most SNIPPETS of them, the oldest let go, each of at most
 *  1 MB. They are served at the folder's top (`.snippet-ID.html`, `.snippet-ID.svg`), so that what a page there names
 *  by a relative address is the folder's file. A name that begins with a dot is no file's (no such file is served). */
const SNIPPETS = 32, SNIPPET = /^\.snippet-([0-9a-f]{16})\.(html|svg)$/;

/** Starts the server for the host's state `h` (start.mjs): the folder is `h.root` at each request, the app's origin
 *  `h.appOrigin`, the network `h.previewNetwork`. Gives its origin, the address its pages begin with (`base`), `snippet`
 *  and `close`. */
export async function previewServer(h) {
    const key = crypto.randomBytes(16).toString("hex"), snippets = new Map();
    const server = http.createServer((req, res) => {
        const here = `127.0.0.1:${server.address().port}`, origin = "http://" + here;
        const send = (code, words) => { res.writeHead(code, { ...HEADERS, "content-type": "text/plain; charset=utf-8" }); res.end(req.method === "HEAD" ? undefined : words); };
        const page = (text, type) => {
            const html = type.startsWith("text/html"), bytes = Buffer.from(html ? probed(text, h.appOrigin ?? "null") : text);
            res.writeHead(200, { ...HEADERS, "content-type": type, "content-length": bytes.length, "content-security-policy": h.previewNetwork === true ? SANDBOX : `${CLOSED(origin)}; ${SANDBOX}` });
            res.end(req.method === "HEAD" ? undefined : bytes);
        };
        try {
            if (req.headers.host !== here) return send(403, "not this server's address");
            if (req.method !== "GET" && req.method !== "HEAD") return send(405, "this server only reads");
            const prefix = `/${key}/`, pathname = new URL(req.url, "http://" + here).pathname;
            if (!pathname.startsWith(prefix)) return send(404, "no such page");
            let name;
            try { name = decodeURIComponent(pathname.slice(prefix.length)); } catch { return send(400, "not an address"); }
            const kept = SNIPPET.exec(name);
            if (kept) return snippets.has(kept[1]) ? page(snippets.get(kept[1]), TYPES["." + kept[2]]) : send(404, "that code block is no longer kept: show it again from its reply");
            const parts = name.split("/").filter(Boolean);
            if (/[\0\\:]/.test(name) || parts.some(p => p === ".." || p.startsWith("."))) return send(404, "not served");
            const root = fs.realpathSync(h.root);
            let target = path.join(root, ...parts), stat = fs.statSync(target, { throwIfNoEntry: false });
            if (stat?.isDirectory()) [target, stat] = [path.join(target, "index.html"), fs.statSync(path.join(target, "index.html"), { throwIfNoEntry: false })];
            // The file as the file system names it, links followed (ENV~1 is .env, GIT~1/config is .git\config): still the
            // folder's, and still with no part that begins with a dot.
            const base = fs.realpathSync.native(root), real = stat?.isFile() ? fs.realpathSync.native(target) : "";
            if (!real || !under(target, root) || !under(real, base) || path.relative(base, real).split(path.sep).some(p => p.startsWith("."))) return send(404, "no such file in the folder");
            const type = TYPES[path.extname(target).toLowerCase()] ?? "application/octet-stream";
            if (type.startsWith("text/html") || type.startsWith("image/svg")) return page(fs.readFileSync(target, "utf8"), type);
            res.writeHead(200, { ...HEADERS, "content-type": type, "content-length": stat.size });
            if (req.method === "HEAD") return res.end();
            fs.createReadStream(target).on("error", () => res.destroy()).pipe(res);
        } catch {
            if (!res.headersSent) send(500, "the file could not be read");
        }
    });
    await new Promise((resolve, reject) => server.once("error", reject).listen(0, "127.0.0.1", resolve));
    const origin = `http://127.0.0.1:${server.address().port}`;
    /** Keeps a reply's code block (`kind` "html" or "svg"), and gives its name on this server. */
    const snippet = (text, kind) => {
        const id = crypto.randomBytes(8).toString("hex");
        snippets.set(id, text);
        if (snippets.size > SNIPPETS) snippets.delete(snippets.keys().next().value);
        return `.snippet-${id}.${kind}`;
    };
    return { origin, port: server.address().port, base: `${origin}/${key}/`, snippet, close: () => { server.close(); server.closeAllConnections(); } };
}
