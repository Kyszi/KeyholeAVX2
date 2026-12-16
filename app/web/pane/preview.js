// The preview pane's Preview view: a file, or a reply's code block, as what it is. A page (HTML, with its CSS and scripts
// from the folder) runs in a frame from the live preview's own server (host/preview.mjs), sandboxed with scripts alone (no
// same origin), so that it cannot reach the app, its key or files outside the folder; "Sandboxed" says so, and the switch
// "Network" says whether it may load and send beyond that server (off, as at each start: the server gives it a policy
// that lets it do neither, and the sites it was kept from are named beside the switch). Markdown is drawn here as replies are (text nodes, never HTML: nothing in it runs); SVG and pictures as
// pictures (an SVG's scripts do not run in one); JSON pretty-printed; CSV and TSV as a table; a PDF in the browser's own
// viewer. A page is loaded again when a file of the folder changes (host/watch.mjs, pane.js); its errors and console.error
// lines are counted under it, as its frame alone sends them. Widths: desktop (the pane's own), tablet (768 pixels) and
// phone (390), scaled down to fit where the pane is narrower.
// A page made for a build tool (Vite's index.html loads /src/main.ts) runs only through that tool's server, which turns
// its sources into JavaScript: the folder's server gives them as they are, and the page reports that one could not load.
// A page a build tool made (Astro's or Vite's dist/index.html) names its files from its site's root (/_astro/site.css),
// an address the folder's server has not: the page reports that too, and shows without its styles and pictures.
// Then, or at the person's word, a bar lists the servers on this PC that began to listen since the app started (the
// host's /api/servers), and one is shown in a tab of its own (pane.js, `openServer`): its page at localhost, in a frame
// sandboxed with its own origin, which is never the app's (127.0.0.1), so that the dev server's own modules and live
// reload work and the app stays out of its reach.
import { coloured, prose } from "../ui/blocks.js";
import { base, el, exact, fill, sign } from "../ui/dom.js";
import { page, post } from "../ui/page.js";
import { question } from "../ui/question.js";
import { endingOf, many, previewOf, sizeOf } from "./paths.js";

const WIDTHS = [["desktop", "Desktop", 0], ["tablet", "Tablet", 768], ["phone", "Phone", 390]];
const ROWS = 1000, PLAIN = 400e3; // the rows of a table drawn; the most text of JSON coloured
let last = (() => { try { return localStorage.getItem("keyhole.pane.device") || "desktop"; } catch { return "desktop"; } })();
let shown = null; // the tab whose page is in the frame now: the one whose messages are heard
/** A source file of a build tool that a page could not load, by the probe's words (host/preview.mjs, PROBE). */
const SOURCE = /^could not load (.+\.(?:tsx?|mts|cts|jsx|vue|svelte))$/i;

/** How the tab is previewed: a reply's code block by its kind, a file by its ending (paths.js). */
const howOf = tab => (tab.snippet ? { html: "page", svg: "picture", md: "markdown" }[tab.snippet.kind] : previewOf(tab.path));
/** The tab's address on the preview's own server. `fresh`: a number that makes it be fetched again. */
const urlOf = (tab, fresh) => (tab.snippet?.url ?? page.state.preview + tab.path.split("/").map(encodeURIComponent).join("/")) + (fresh ? `?v=${fresh}` : "");
const clock = t => new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const badge = (words, says) => el("span", { class: "preview-badge", title: says }, words);
/** Where the shown thing comes from, with what may run in it. */
const strip = (tab, ...badges) => el("div", { class: "preview-address" }, sign("lock", 13),
    el("span", { class: "preview-path", title: tab.path }, tab.snippet ? `${tab.path}: a code block of a reply in this chat` : `${base(page.state.folder)}/${tab.path}`), badges);

/** The switch of the page's network: on, it loads and sends as in a browser; off (at each start), nothing beyond the
 *  preview's server. Off, the sites the page tried to reach and was kept from (`tab.log.kept`) are named beside it, so
 *  that a page that looks broken for want of a font or a library says why. */
function network(tab) {
    const on = page.state.network === true, kept = on ? [] : [...(tab.log?.kept ?? [])];
    return [kept.length > 0 && el("span", { class: "preview-kept", "data-name": "kept", title: `The page tried to reach ${kept.join(", ")}: the network is off, so it reached none of them. Turn it on if you trust the page` },
        `Kept from ${kept.slice(0, 2).join(", ")}${kept.length > 2 ? ` and ${many(kept.length - 2, "other")}` : ""}`),
    // A switch as the Settings screen draws one: its knob right and in the accent while on. Its word says "Network"; the
    // state is the knob's, and for a reader the word after it.
    el("button", { type: "button", role: "switch", class: "preview-network" + (on ? " on" : ""), "aria-checked": String(on), "data-name": "network",
        title: on ? "The page may load from the internet (fonts, libraries) and send to it, as in a browser: what it read of the folder too. Off: it loads and sends nothing beyond the folder's own server"
            : "The page loads and sends nothing beyond the folder's own server: what it asks of the internet fails. On, for this session: it may load and send as in a browser",
        onclick: () => post("/api/preview-network", { on: !on }) },
        el("span", {}, "Network"), el("span", { class: "sr-only" }, on ? " on" : " off"), el("span", { class: "network-track", "aria-hidden": "true" }))];
}
/** "Open the page in the browser", where the network is on: there no frame holds the page, so nothing keeps it from going
 *  to another address with what it knows, and the switch's "off" would not hold. */
const opener = tab => page.state.network === true
    ? el("a", { class: "icon-btn", href: urlOf(tab), target: "_blank", rel: "noopener noreferrer", "aria-label": "Open the page in the browser", title: "Open the page in the browser" }, sign("external", 15))
    : el("button", { type: "button", class: "icon-btn", disabled: true, "aria-label": "Open the page in the browser",
        title: "Turn the network on to open the page in the browser: there nothing would keep it from going to another site with what it read" }, sign("external", 15));

/** The whole view of `tab` in the pane's `parts`; `ctx` is the pane's (pane.js). A page already in the frame stays as it
 *  is (a frame moved or built again would load the page again): only the bar and the foot are drawn anew. */
export function drawPreview(tab, parts, ctx) {
    if (tab.server) return serverView(tab, parts, ctx);
    const how = howOf(tab);
    if (!page.state.preview) return fill(parts.body, el("p", { class: "pane-note" }, "The preview's server is not there: this host started without it.")), fill(parts.tools), fill(parts.status), fill(parts.foot);
    if (how === "page") return pageView(tab, parts, ctx);
    shown = null;
    fill(parts.status);
    const again = el("button", { type: "button", class: "icon-btn", "aria-label": "Show it again", title: "Show it again", onclick: () => { tab.version = (tab.version ?? 0) + 1; ctx.reload(tab).then(() => ctx.redraw()); } }, sign("reload", 15));
    fill(parts.tools, again);
    const f = tab.file, drawn = badge("Drawn here", "Drawn by the app, as text: nothing in it runs");
    if (!f) return fill(parts.body, strip(tab), el("p", { class: "pane-note" }, "Reading the file…")), fill(parts.foot);
    if (f.missing || f.error || (["markdown", "json", "table"].includes(how) && (f.large || f.binary))) {
        fill(parts.body, strip(tab), el("p", { class: "pane-note" }, f.error ? `${tab.path} does not open here: ${f.error}.` : f.missing ? `${tab.path} is not there: it was removed, or it is not written yet.`
            : `${tab.path} is ${f.large ? `${sizeOf(f.size)}: larger than the 1 MB the pane shows` : "not text"}.`));
        return fill(parts.foot);
    }
    const scroll = (...inside) => el("div", { class: "preview-scroll", tabIndex: 0, role: "region", "aria-label": `${tab.path}, as it is` }, inside);
    if (how === "markdown") {
        const kept = parts.body.querySelector(".md-preview")?.dataset.key === tab.key ? parts.body.querySelector(".md-preview") : null;
        const article = kept ?? el("article", { class: "reply md-preview", "data-key": tab.key });
        prose(article, f.text);
        if (!kept) fill(parts.body, strip(tab, drawn), scroll(article));
        return fill(parts.foot, el("span", {}, "Markdown, drawn as replies are"), el("span", {}, many(f.text.split("\n").length, "line")), el("span", {}, sizeOf(f.size)));
    }
    if (how === "json") return jsonView(tab, parts, f, drawn, scroll);
    if (how === "table") return tableView(tab, parts, f, drawn, scroll);
    if (how === "pdf") {
        const frame = el("iframe", { class: "preview-pdf", title: `The PDF ${tab.path}`, src: urlOf(tab, tab.version), referrerPolicy: "no-referrer" });
        fill(parts.body, strip(tab, badge("The browser's viewer", "Shown by the browser's own PDF viewer, from the folder's own server: it cannot reach the app")), el("div", { class: "preview-stage" }, el("div", { class: "preview-device" }, frame)));
        return fill(parts.foot, el("span", {}, "PDF, in the browser's own viewer"), f.size != null && el("span", {}, sizeOf(f.size)));
    }
    // A picture: fitted, on a ground that shows what is see-through.
    const facts = el("span", { class: "picture-facts" }, endingOf(tab.path).toUpperCase(), f.size != null && ` · ${sizeOf(f.size)}`);
    const img = el("img", { class: "preview-picture", alt: `The picture ${tab.path}`, src: urlOf(tab, tab.version || Date.now()), draggable: false,
        onload: () => { facts.textContent = `${img.naturalWidth} × ${img.naturalHeight} · ${endingOf(tab.path).toUpperCase()}${f.size != null ? ` · ${sizeOf(f.size)}` : ""}`; },
        onerror: () => { facts.textContent = "It could not be shown as a picture."; } });
    fill(parts.body, strip(tab, badge("A picture", "Shown as a picture: nothing in it runs")), el("div", { class: "preview-stage pictures" }, img));
    fill(parts.foot, facts);
}

/** JSON, pretty-printed and coloured; where it is not JSON, why, and the text as it is. */
function jsonView(tab, parts, f, drawn, scroll) {
    let value, pretty, wrong = "";
    try { value = JSON.parse(f.text); pretty = JSON.stringify(value, null, 2); } catch (e) { wrong = e.message; }
    const text = wrong ? f.text : pretty, code = el("code", {}, text.length > PLAIN ? text : coloured(text, "json"));
    fill(parts.body, strip(tab, drawn), wrong && el("p", { class: "pane-conflict json-wrong", role: "status" }, `Not JSON as it is: ${wrong}. Its text follows as it is.`), scroll(el("pre", { class: "json-view" }, code)));
    const what = wrong ? "not JSON" : Array.isArray(value) ? `a list of ${many(value.length, "item")}` : value && typeof value === "object" ? `an object of ${many(Object.keys(value).length, "key")}` : `one ${value === null ? "null" : typeof value}`;
    fill(parts.foot, el("span", {}, wrong ? "JSON" : "JSON, pretty-printed"), el("span", {}, what), el("span", {}, sizeOf(f.size)));
}

/** A table's rows from CSV or TSV: fields split at `sep`, a quoted field ("...", with "" for a quote) taken whole, also
 *  over lines. */
function rowsOf(text, sep) {
    const rows = [[]];
    let field = "", quoted = false;
    for (let i = 0; i < text.length; i++) {
        const c = text[i];
        if (quoted) {
            if (c === '"' && text[i + 1] === '"') { field += '"'; i++; } else if (c === '"') quoted = false; else field += c;
        } else if (c === '"' && field === "") quoted = true;
        else if (c === sep) { rows.at(-1).push(field); field = ""; }
        else if (c === "\n" || c === "\r") { if (c === "\r" && text[i + 1] === "\n") i++; rows.at(-1).push(field); field = ""; rows.push([]); }
        else field += c;
    }
    if (field || rows.at(-1).length) rows.at(-1).push(field);
    while (rows.length && rows.at(-1).length === 0) rows.pop();
    return rows;
}
/** CSV or TSV as a table: its first row the head, at most ROWS rows drawn. A field that is a number stands to the right. */
function tableView(tab, parts, f, drawn, scroll) {
    const first = f.text.split("\n", 1)[0], sep = endingOf(tab.path) === "tsv" ? "\t" : (first.match(/;/g)?.length ?? 0) > (first.match(/,/g)?.length ?? 0) ? ";" : ",";
    const rows = rowsOf(f.text, sep), [head = [], ...body] = rows, width = Math.max(0, ...rows.map(r => r.length));
    const cell = (tag, text, more = {}) => el(tag, { class: /^-?[\d.,]+%?$/.test(text.trim()) && text.trim() ? "num-cell" : null, ...more }, text);
    const table = el("table", { class: "csv-table" },
        el("thead", {}, el("tr", {}, Array.from({ length: width }, (x, i) => cell("th", head[i] ?? "", { scope: "col" })))),
        el("tbody", {}, body.slice(0, ROWS).map(row => el("tr", {}, Array.from({ length: width }, (x, i) => cell("td", row[i] ?? ""))))));
    fill(parts.body, strip(tab, drawn), scroll(table));
    fill(parts.foot, el("span", {}, sep === "\t" ? "TSV, as a table" : `CSV, as a table${sep === ";" ? " (fields split at ;)" : ""}`),
        el("span", {}, `${many(body.length, "row")} under its head, ${many(width, "column")}${body.length > ROWS ? `; the first ${ROWS.toLocaleString("en-US")} shown` : ""}`), el("span", {}, sizeOf(f.size)));
}

/** The frame of a page: the folder's, or a reply's code block, from the preview's server, sandboxed with scripts alone;
 *  a server's (`tab.server`) at its own address, sandboxed with its own origin too (its modules and its live reload need
 *  it), and with its forms. That origin is localhost's, never the app's 127.0.0.1, so the page cannot reach the app's
 *  page; the app's server refuses it (its Host and its origin are not the app's) and wants the token, which it has not.
 *  A server's frame is credentialless: its storage, cookies and service workers last only as long as the app's page, so
 *  that what one project's page left at localhost:5173 (a service worker, above all) is not there for the next project
 *  served at that port. */
function frameOf(tab, title) {
    if (!tab.server) return el("iframe", { class: "preview-frame", title, sandbox: "allow-scripts", referrerPolicy: "no-referrer", src: urlOf(tab) });
    const frame = el("iframe", { class: "preview-frame", title, credentialless: true, sandbox: "allow-scripts allow-same-origin allow-forms", referrerPolicy: "no-referrer", src: tab.server.url });
    frame.addEventListener("load", () => { if (tab.pv?.frame === frame) { tab.log.loaded = Date.now(); serverTold(tab); } });
    return frame;
}

/** The width buttons, for the pane's tools. */
function devices(tab, parts) {
    const choose = ([name, words, px]) => el("button", { type: "button", class: "icon-btn device", "aria-pressed": String(tab.device === name), "aria-label": `${words} width`,
        title: px ? `${words}: ${px} pixels wide` : `${words}: the pane's width`, "data-device": name,
        onclick: () => { tab.device = last = name; try { localStorage.setItem("keyhole.pane.device", name); } catch {} for (const b of parts.tools.querySelectorAll(".device")) b.setAttribute("aria-pressed", String(b.dataset.device === name)); fit(tab); } },
        sign(name, 16));
    return el("div", { class: "devices", role: "group", "aria-label": "Width" }, WIDTHS.map(choose));
}

/** A page in the sandboxed frame, at the width chosen. */
function pageView(tab, parts, ctx) {
    tab.device ??= last;
    let v = tab.pv;
    if (!v || !parts.body.contains(v.root)) {
        const frame = frameOf(tab, `The page ${tab.path}, as it runs`);
        const device = el("div", { class: "preview-device" }, frame), stage = el("div", { class: "preview-stage" }, device);
        const list = el("ol", { class: "preview-console", id: "preview-console", hidden: true, "aria-label": "What the page wrote to its console" });
        const net = el("span", { class: "network-slot" }), servers = el("div", { class: "preview-servers", role: "region", "aria-label": "Servers on this PC", hidden: true });
        v = tab.pv = { root: el("div", { class: "preview-view", "data-key": tab.key },
            strip(tab, badge("Sandboxed", "The page runs apart from the app: it cannot reach the app, its key or files outside the folder"), net), servers, stage, list), frame, device, stage, list, net, servers };
        tab.log = { errors: 0, warnings: 0, lines: [], kept: new Set(), loaded: 0, at: Date.now() };
        new ResizeObserver(() => fit(tab)).observe(stage);
        fill(parts.body, v.root);
        if (tab.serversOpen) serversBar(tab, true);
    }
    v.ctx = ctx;
    shown = { tab, parts };
    fill(v.net, network(tab));
    v.serversButton = el("button", { type: "button", class: "icon-btn", "aria-pressed": String(!!tab.serversOpen), "aria-label": "Show a page from a server on this PC",
        title: "Show a page from a server on this PC: a build tool's dev server (Vite's, for one) runs a page's sources, which the folder's own server gives as they are",
        "data-name": "servers", onclick: () => serversBar(tab, !tab.serversOpen) }, sign("server", 15));
    fill(parts.tools, devices(tab, parts), v.serversButton,
        el("button", { type: "button", class: "icon-btn", "aria-label": "Load the page again", title: "Load the page again", onclick: () => reload(tab, []) }, sign("reload", 15)),
        v.opener = opener(tab));
    // The foot's parts are changed in place as the page's messages come, so that the console's button keeps its focus.
    v.says = el("span", { class: "foot-says" });
    v.count = el("button", { type: "button", class: "btn small console-count", "aria-controls": "preview-console", onclick: () => { v.list.hidden = !v.list.hidden; told(tab, parts); } });
    fill(parts.foot, v.says, el("span", { class: "grow" }), v.count);
    told(tab, parts);
    fit(tab);
}

/** The page loaded again: after files of the folder changed (`after`, their paths), after the network was switched, or by
 *  the person. Its console starts empty. A new frame takes the old one's place, so that what the page before it was still
 *  sending (its messages come from the frame's window, which a load in the same frame keeps) is not counted as the new one's. */
export function reload(tab, after) {
    const old = tab.pv?.frame;
    if (!old?.isConnected) return;
    tab.log = { errors: 0, warnings: 0, lines: [], kept: new Set(), loaded: 0, at: Date.now() };
    tab.after = after;
    const frame = frameOf(tab, old.title);
    tab.pv.frame = frame; // before the frame is in the page, whose load may be heard at once
    old.replaceWith(frame);
    fit(tab);
    if (tab.server) serverTold(tab);
    else if (shown?.tab === tab) { fill(tab.pv.net, network(tab)); tab.pv.opener?.replaceWith(tab.pv.opener = opener(tab)); told(tab, shown.parts); }
}

/** The bar's lamp and the foot: when the page was loaded and why, and its console's count, which opens its lines. */
function told(tab, parts) {
    const log = tab.log, v = tab.pv;
    fill(parts.status, el("span", { class: "lamp " + (log.loaded ? "ready" : "load"), "aria-hidden": "true" }), log.loaded ? "Live" : "Loading…");
    const after = tab.after?.length ? `, after ${tab.after[0]}${tab.after.length > 1 ? ` and ${many(tab.after.length - 1, "other file")}` : ""} changed` : "";
    const counted = `${many(log.errors, "error")}${log.warnings ? `, ${many(log.warnings, "warning")}` : ""}`;
    v.says.textContent = `${tab.after ? "Reloaded" : "Loaded"} at ${clock(log.at)}${after}`;
    v.count.setAttribute("aria-expanded", String(!v.list.hidden));
    fill(v.count, "Console ", el("span", { class: "num " + (log.errors ? "bad" : log.warnings ? "warm" : "good") }, counted));
    fill(v.list, log.lines.length ? log.lines.map(([kind, text]) => el("li", { class: "console-line " + kind }, el("span", { class: "console-kind" }, kind === "error" ? "error" : "warning"), el("span", { class: "console-text" }, text)))
        : el("li", { class: "console-none" }, "Nothing was written to the console."));
    // A build tool's source that could not load, or a file named from the site's root: the bar of servers opens by itself,
    // once for the tab (closed, it stays so).
    const source = log.lines.map(([kind, text]) => (kind === "error" ? SOURCE.exec(text)?.[1] : null)).find(Boolean);
    if ((source || log.rooted) && !tab.hinted) { [tab.hinted, tab.rooted] = [source ?? log.rooted, !source]; serversBar(tab, true, { auto: true }); }
}

/** The bar of servers over a page (`open`), or none: why a page may need its own server (where a build tool's source of
 *  it could not load, or it names a file from its site's root: `tab.hinted`, `tab.rooted`); the servers on this PC that began to listen since the app started, the working
 *  folder's own first, each shown in a tab of its own with a click; where none of the folder's runs, the dev script of the
 *  page's package (the host's /api/servers), which a click puts in the question a command gets (the command and every
 *  script of the package it runs), whose Start starts what was shown (/api/servers/start) and shows it; and a port to
 *  name where the one wanted is not listed. Opened by itself (`auto`), it shows the folder's server at once where exactly one runs. */
let asked = 0; // the last list asked for: an answer to an older ask is dropped
function serversBar(tab, open, { auto = false } = {}) {
    const v = tab.pv;
    if (!v?.servers) return;
    tab.serversOpen = open;
    v.serversButton?.setAttribute("aria-pressed", String(open));
    v.servers.hidden = !open;
    if (!open) return fill(v.servers);
    const page = tab.snippet ? "" : tab.path; // a reply's code block is of no package
    const show = (server, how) => {
        const n = Number(server.port);
        if (!(Number.isInteger(n) && n >= 1 && n <= 65535)) return port.focus(); // a port named wrong: the field again
        v.ctx?.openServer({ ...server, port: n }, how);
    };
    const why = !tab.hinted ? "A page made for a server of its own, such as a build tool's dev server, is shown from that server:"
        : tab.rooted ? `The page names ${tab.hinted} from its site's root, as a build tool's output does (Astro's, Vite's): an address that holds only on a server whose root is the page's own folder, so it shows here without its styles or pictures. Show the page from its server (or have its files named by relative addresses):`
        : `The page could not load ${tab.hinted}: a build tool's source (Vite's, for one), which a browser runs only through that tool's own server. Here the folder's files are given as they are. Show the page from its server:`;
    const list = el("ul", { class: "server-list", "aria-label": "Servers that began to listen since the app started" }, el("li", { class: "server-none" }, "Looking…"));
    const start = el("div", { class: "server-start" }), said = el("p", { class: "server-said", role: "status", hidden: true });
    const port = el("input", { type: "number", min: "1", max: "65535", placeholder: "Port", "aria-label": "A port of this PC", title: "A port of this PC, if the server is not listed: one that ran before the app started",
        onkeydown: e => { if (e.key === "Enter") { e.preventDefault(); show({ port: port.value }); } } });
    // The start of the page's dev script: first its question, as a command's (ui/question.js), which shows the command
    // and every script of the package it runs; its Start starts exactly what was shown, which the host checks.
    const offer = script => fill(start, el("button", { type: "button", class: "btn small primary", "data-name": "server-start", title: `Shows what ${script.command} runs${script.dir ? ` in ${script.dir}` : ""}, before it runs`,
        onclick: () => ask(script, { id: `server ${Date.now()}`, name: "Bash", input: { command: script.subject }, ask: { kind: "server", key: script.subject, session: false } }) }, `Start ${script.command}`),
        el("span", { class: "server-what" }, exact(script.dir ? `in ${script.dir}: ${script.text}` : script.text)));
    const ask = (script, item) => {
        fill(start, question(item, { again: () => start.isConnected && start.contains(start.querySelector(".ask")) && ask(script, item),
            answer: choice => (choice === "deny" ? offer(script) : begin(script)) }));
        start.scrollIntoView({ block: "nearest" }); // in the bar's own scroll, under a long list of servers
    };
    const begin = script => {
        fill(start, el("span", { class: "server-none" }, `Starting ${script.command}…`));
        said.hidden = true;
        post("/api/servers/start", { path: page, shown: script.subject }).then(answer => {
            if (answer.status === 200) return show({ ...answer.server, cmd: answer.server.command, started: true });
            if (!said.isConnected) return;
            [said.hidden, said.textContent] = [false, `It did not start: ${answer.error}.`];
            look(); // the package as it is now, which may be other than what was shown
        });
    };
    const look = () => {
        const n = ++asked;
        fill(list, el("li", { class: "server-none" }, "Looking…"));
        fill(start);
        post("/api/servers", { path: page }).then(answer => {
            if (n !== asked || !list.isConnected) return;
            const servers = answer.status === 200 ? answer.servers ?? [] : [], mine = servers.filter(s => s.mine), script = answer.status === 200 ? answer.script : null;
            fill(list, answer.status !== 200 ? el("li", { class: "server-none" }, `The servers could not be listed: ${answer.error}.`)
                : !servers.length ? el("li", { class: "server-none" }, script ? "No server has begun to listen since the app started." : "No server has begun to listen since the app started. Ask the model to start the project's dev server (with Vite: npm run dev), then look again.")
                : servers.map(s => el("li", { class: "server" },
                    el("button", { type: "button", class: "btn small", "data-port": String(s.port), title: `Show ${s.url} here`, onclick: () => show(s) }, `localhost:${s.port}`),
                    s.mine && el("span", { class: "server-tag" }, s.started ? "started here" : "this folder's"),
                    el("span", { class: "server-what", title: s.cmd || s.name }, `${s.name || "a program"} (pid ${s.pid})${s.cmd ? ": " + s.cmd : ""}`))));
            // The page's own dev script, where none of the folder's servers runs: a click asks, as a command is asked.
            if (script && !mine.length) script.installed ? offer(script)
                : fill(start, el("span", { class: "server-none" }, `The project has a ${script.command} script, but its packages are not installed: ask the model to install them, then look again.`));
            // Opened by itself: the folder's one server is shown at once, without the focus.
            if (auto && !tab.autoShown && mine.length === 1) { tab.autoShown = true; show(mine[0], { focus: false }); }
        });
    };
    fill(v.servers, el("p", {}, why), list, start, said,
        el("div", { class: "server-acts" }, port, el("button", { type: "button", class: "btn small", "data-name": "server-port", onclick: () => show({ port: port.value }) }, "Show the port"),
            el("button", { type: "button", class: "btn small", "data-name": "servers-again", onclick: look }, "Look again"),
            el("button", { type: "button", class: "icon-btn", "aria-label": "Close the list of servers", title: "Close", onclick: () => serversBar(tab, false) }, sign("close", 14))));
    look();
}

/** A server's page (`tab.server`, pane.js `openServer`) in its frame at the width chosen, with the server's program; one
 *  started from the pane may be stopped here, and its tab closes. Its console is not counted here: its page has none of
 *  the probe's words, which the folder's server alone puts in. */
function serverView(tab, parts, ctx) {
    shown = null;
    tab.device ??= last;
    const s = tab.server;
    let v = tab.pv;
    if (!v || !parts.body.contains(v.root)) {
        tab.log = { errors: 0, warnings: 0, lines: [], loaded: 0, at: Date.now() };
        const frame = frameOf(tab, `The page of ${s.url}, as its server serves it`);
        const device = el("div", { class: "preview-device" }, frame), stage = el("div", { class: "preview-stage" }, device);
        const what = s.name ? ` · ${s.name}${s.pid ? ` (pid ${s.pid})` : ""}` : s.cmd ? ` · ${s.cmd}` : "";
        v = tab.pv = { root: el("div", { class: "preview-view", "data-key": tab.key },
            el("div", { class: "preview-address" }, sign("server", 13), el("span", { class: "preview-path", title: s.cmd || s.url }, s.url + what),
                s.started && badge("Started here", `Started from the pane (${s.cmd}): it ends with the app, or with Stop`),
                badge("Its own server", "Served by a program on this PC, at its own address: the page runs apart from the app, which it cannot reach")), stage), frame, device, stage };
        new ResizeObserver(() => fit(tab)).observe(stage);
        fill(parts.body, v.root);
    }
    v.parts = parts;
    const stop = s.started && el("button", { type: "button", class: "btn small", "data-name": "server-stop", title: `Stop ${s.cmd}, started from the pane`,
        onclick: () => post("/api/servers/stop", { port: s.port }).then(answer => (answer.status === 200 || answer.status === 404 ? ctx?.closeTab(tab) : ctx?.say(`Not stopped: ${answer.error}.`))) }, "Stop");
    fill(parts.tools, devices(tab, parts), stop,
        el("button", { type: "button", class: "icon-btn", "aria-label": "Load the page again", title: "Load the page again", onclick: () => reload(tab, []) }, sign("reload", 15)),
        el("a", { class: "icon-btn", href: s.url, target: "_blank", rel: "noopener noreferrer", "aria-label": "Open the page in the browser", title: "Open the page in the browser" }, sign("external", 15)));
    v.says = el("span", { class: "foot-says" });
    fill(parts.foot, v.says, el("span", { class: "grow" }), el("span", { class: "server-console" }, "Its console is in the browser's developer tools: open the page there"));
    serverTold(tab);
    fit(tab);
}

/** A server's page: the bar's lamp and the foot's time, where it is shown. */
function serverTold(tab) {
    const v = tab.pv, parts = v?.parts;
    if (!parts || !parts.body.contains(v.root) || !v.says) return;
    fill(parts.status, el("span", { class: "lamp " + (tab.log.loaded ? "ready" : "load"), "aria-hidden": "true" }), tab.log.loaded ? "Live" : "Loading…");
    v.says.textContent = `${tab.after ? "Reloaded" : "Loaded"} at ${clock(tab.log.at)}`;
}

/** The frame at its width: the pane's whole stage for desktop, else the device's pixels, scaled down to fit. */
function fit(tab) {
    const v = tab.pv;
    if (!v?.stage.isConnected) return;
    const px = WIDTHS.find(w => w[0] === tab.device)?.[2] ?? 0, room = v.stage.clientWidth - 28, tall = v.stage.clientHeight - 28;
    v.device.classList.toggle("sized", !!px);
    if (!px) { Object.assign(v.device.style, { width: "", height: "" }); Object.assign(v.frame.style, { width: "", height: "", transform: "" }); v.device.removeAttribute("data-scale"); v.device.removeAttribute("title"); return; }
    const scale = Math.min(1, room / px);
    Object.assign(v.device.style, { width: `${Math.floor(px * scale)}px`, height: `${tall}px` });
    Object.assign(v.frame.style, { width: `${px}px`, height: `${Math.ceil(tall / scale)}px`, transform: scale < 1 ? `scale(${scale})` : "" });
    v.device.dataset.scale = v.device.title = scale < 1 ? `${px} pixels wide, shown at ${Math.round(scale * 100)}%` : `${px} pixels wide`;
}

/** A site the shown page was kept from (its address, from the page's probe or the app's own policy), named beside the
 *  network's switch: at most 50 a load. */
function kept(address) {
    const tab = shown?.tab;
    let site;
    try { site = new URL(address).host; } catch { return; }
    if (!tab?.pv || !site || tab.log.kept.has(site) || tab.log.kept.size >= 50) return;
    tab.log.kept.add(site);
    fill(tab.pv.net, network(tab));
}
// The app's page keeps a frame from going to any address but the preview's server and localhost (host/server.mjs): the
// shown page's attempt to go elsewhere is named too.
document.addEventListener("securitypolicyviolation", e => { if (e.effectiveDirective === "frame-src" && page.state.network !== true) kept(e.blockedURI); });

// The page's own words, from its frame alone (a sandboxed frame's origin is "null"): its errors and warnings, that it
// has loaded, and the addresses its network's policy kept it from.
addEventListener("message", e => {
    const tab = shown?.tab;
    if (!tab?.pv || e.source !== tab.pv.frame.contentWindow || e.origin !== "null" || e.data?.keyhole !== "console") return;
    const { kind, text } = e.data;
    if (kind === "kept") return kept(String(text ?? ""));
    if (kind === "loaded") tab.log.loaded = Date.now();
    else if (kind === "rooted") { if (tab.log.rooted) return; tab.log.rooted = String(text ?? "").slice(0, 200); } // the first file named from the site's root
    else if (kind === "error" || kind === "warn") {
        if (tab.log.lines.length < 200) tab.log.lines.push([kind, String(text ?? "").slice(0, 1000)]);
        tab.log[kind === "error" ? "errors" : "warnings"]++;
    } else return;
    if (shown.parts.body.contains(tab.pv.root)) told(tab, shown.parts);
});
