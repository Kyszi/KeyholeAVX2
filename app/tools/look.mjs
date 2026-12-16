// The tool Look: a page as the model sees pictures. The page is one of the working folder, loaded from the preview's own
// server as the pane loads it (host/preview.mjs: sandboxed, and while the preview's network is off it reaches nothing
// beyond that server), or one of a server on this PC (a build tool's dev server, at localhost), in the host's own browser
// without a window (host/browser.mjs). With the pictures comes what went wrong as the page loaded. A page of the folder
// and of the folder's own server is looked at without a question; another server of this PC is asked about as a site is
// (host/allow.mjs); nothing of the web is looked at here (WebFetch reads it, asked by site), and nothing of the app's own
// ports. Offered where the model sees pictures and this PC has Edge or Chrome.
// One recorded session, before this tool, shows what it is for (results/client.md, "The app's tools in a session that
// built a site"): 32 of its 73 replies went into looking at the page being built through a browser for the command line
// that the task's message named, 14 that only ran its commands (with 34 s of waits written into them) and 18 that only
// read a picture one of them had taken.
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { port, slash } from "../common.mjs";
import { locate } from "./files.mjs";
import { elsewhere, rooted, told } from "./loaded.mjs";
import { PICTURES, read } from "./read.mjs";

/** The widths a page is looked at, as the preview pane names them, each with its screen's height: a desktop's screen is
 *  1,000 of the engine's picture tokens (32 x 32 pixels each, 1,024 a picture at the most), so it is read as it is drawn. */
export const WIDTHS = { desktop: [1280, 800], tablet: [768, 1024], phone: [390, 844] };
export const SCREENS = 4; // pictures a call at the most
const PAGES = /\.(x?html?|svg)$/i, HERE = /^(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])$/i;
const YOUNG_MS = 30000, WAIT_MS = 10000; // a background job this young may not have its server up yet; how long its port is waited for
const num = n => n.toLocaleString("en-US"), list = all => (all.length > 1 ? `${all.slice(0, -1).join(", ")} and ${all.at(-1)}` : all[0] ?? "");

/** What a call names: a page of a server (`url`, an address with its scheme), or a file of the folder (`path`). The
 *  model writes either under either name. */
export function aim(a) {
    const given = [a.url, a.path, a.file_path].map(v => String(v ?? "").trim()).find(Boolean) ?? "";
    return /^[a-z][a-z0-9+.-]*:\/\//i.test(given) ? { url: URL.canParse(given) ? new URL(given) : null, given } : { path: given, given };
}
/** The port of this PC that a call's address names, or 0: none, or an address that is not this PC's. */
export const local = a => { const { url } = aim(a); return url && /^https?:$/.test(url.protocol) && HERE.test(url.hostname) ? port(url) : 0; };

/** Whether something takes a connection at this PC's port `at` within `ms`, asked three times a second. */
async function answers(at, ms, signal) {
    for (const until = Date.now() + ms; Date.now() < until && !signal?.aborted;) {
        const took = await new Promise(resolve => {
            const s = net.connect({ host: "localhost", port: at });
            s.setTimeout(1000, () => { s.destroy(); resolve(false); }).once("connect", () => { s.destroy(); resolve(true); }).once("error", () => resolve(false));
        });
        if (took) return true;
        await new Promise(resolve => setTimeout(resolve, 300));
    }
    return false;
}

/** Whether a background job of this conversation started a moment ago: its server may not answer yet, so its port is
 *  waited for, WAIT_MS at the most. */
const young = env => env.jobs?.young?.(env.chat ?? "", YOUNG_MS) === true;

/** Whether a server takes a connection at this PC's port `at`, and whether its port was waited for: asked for a second,
 *  or for WAIT_MS after a young job. For the tool Show, which puts a server's page before the person only where one
 *  answers; Look asks the browser first, and waits where that was refused. */
export async function up(at, env) {
    const fresh = young(env);
    return [await answers(at, fresh ? WAIT_MS : 1000, env.signal), fresh];
}

/** What a call is told where nothing answers at this PC's port `at`: that its port was waited for (`waited`), and which
 *  servers are the folder's own (`l`: the host's browser and servers, start.mjs). `again`: the call's own word. */
export async function silent(at, waited, l, again) {
    const mine = ((await l?.servers?.()) ?? []).filter(s => s.mine).map(s => `localhost:${s.port}`);
    return new Error(`nothing answers at localhost:${at}` + (waited ? `, ${WAIT_MS / 1000} s after it was first asked: the background job's output says whether its server runs, and at which port` : "")
        + `. ${mine.length ? `This folder's own: ${list(mine)}` : waited ? "No server of this folder answers yet" : `No server of this folder runs: start its dev server with Bash (background: true), then ${again} again`}`);
}

export async function look(a, env) {
    const l = env.look, to = aim(a);
    if (!l?.there) throw new Error("this PC has no Edge or Chrome to look at a page with");
    if (!env.sees) throw new Error("this model does not see pictures");
    const [width, height] = WIDTHS[String(a.width ?? "desktop").toLowerCase()] ?? WIDTHS.desktop;
    const screens = Math.min(SCREENS, Math.max(1, Math.trunc(Number(a.screens) || 1))), selector = String(a.selector ?? "").trim();
    let url, within, shown, note = "", closed = false, at = 0;
    if (to.path === undefined) {
        at = local(a);
        if (!at) throw new Error("Look takes a page of the working folder (path) or of a server on this PC (url: http://localhost:PORT/...). WebFetch reads a page of the web");
        if (env.ports.includes(at)) throw new Error(`port ${at} is the app's own: nothing of it is looked at`);
        within = `${to.url.protocol}//localhost:${at}/`;
        url = within + (to.url.pathname + to.url.search + to.url.hash).slice(1);
        shown = `localhost:${at}${to.url.pathname}`;
    } else {
        const given = to.path, { root, target: named, inside, linked } = locate(given);
        if (!given || !inside || linked) throw new Error(`${given || "no path"}: give a page inside the working folder ${root}, or the address of its server (url)`);
        const target = fs.statSync(named, { throwIfNoEntry: false })?.isDirectory() ? path.join(named, "index.html") : named; // a folder is its index.html, as its server gives it
        if (!fs.statSync(target, { throwIfNoEntry: false })?.isFile()) throw new Error(`${given}: no such file` + elsewhere(target));
        // A picture of the folder is given as Read gives it: to a model, looking at one is this tool's work too (the
        // first call of Look in a real session named a .png, was refused, and six calls of Read followed).
        if (PICTURES[path.extname(target).toLowerCase()]) return read({ file_path: given }, env);
        if (!PAGES.test(target)) throw new Error(`${given} is not a page: Look takes .html and .svg files, and pictures. Read gives a file's text`);
        shown = slash(path.relative(root, target));
        if (shown.split("/").some(part => part.startsWith("."))) throw new Error(`${given}: the preview's server gives no file under a name that begins with a dot`);
        [within, closed, note] = [l.base(), l.closed(), rooted(target)];
        url = within + shown.split("/").map(encodeURIComponent).join("/");
    }
    let seen;
    const see = () => l.page({ url, within, width, height, selector, screens, closed, signal: env.signal });
    try {
        seen = await see();
    } catch (e) {
        if (to.path !== undefined || !/ERR_CONNECTION_REFUSED|ERR_EMPTY_RESPONSE|ERR_CONNECTION_RESET/.test(e.message)) throw e;
        // A server that a background job of this conversation started a moment ago may not answer yet: its port is
        // waited for, and the page looked at then. In a recorded session Look came in the same reply as the job that
        // started the site's server, was told that nothing answers, and a reply went into a wait and a second look.
        const fresh = young(env);
        if (fresh && await answers(at, WAIT_MS, env.signal)) seen = await see();
        else throw await silent(at, fresh, l, "look");
    }
    const wrong = told(seen, closed), after = [wrong, note && note[0].toUpperCase() + note.slice(1) + "."].filter(Boolean).join("\n");
    if (seen.moved) throw new Error(`${shown} went to another address by itself (${seen.moved.slice(0, 200)}): nothing of that is looked at` + (after && "\n" + after));
    if (seen.missing) throw new Error(`no element of ${shown} matches the selector ${selector}` + (after && "\n" + after));
    const spans = seen.pictures.map(p => `${num(p.top)} to ${num(Math.min(p.bottom, Math.max(seen.height, p.top)))}`), end = seen.pictures.at(-1)?.bottom ?? 0;
    const where = seen.pictures.length === 1 && seen.pictures[0].top === 0 && seen.height <= height ? "the whole page"
        : `pixels ${list(spans)} of the ${num(seen.height)} down the page${end < seen.height ? ` (screens: up to ${SCREENS} a call; selector: an element to start at)` : ""}`;
    return { text: `${shown}, ${width} x ${height} pixels: ${where}` + (after && "\n" + after),
        pictures: seen.pictures.map(p => ({ type: "image", source: { type: "base64", media_type: p.media_type, data: p.data } })) };
}
