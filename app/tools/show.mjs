// The tool Show: a file of the working folder put before the user, beside the chat, in the app's preview pane. It changes
// nothing, so it is never asked about; the host gives it to the page (turn.mjs), at most once a reply, and the page shows
// it without taking the focus (app/web/pane/pane.js). Offered while the app's setting "Let the model open the preview" is
// on. Of the file the model gets nothing back, but of a page shown as it runs it is told what the person will see wrong
// (loaded.mjs): which files it names from its site's root, and, where this PC has a browser for the host (host/browser.mjs),
// what went wrong as the page loaded there: a file it could not load, an error of its scripts, a site the preview's network
// kept it from. Told only "shown", the model took a page for seen as it meant it.
// A page of a server on this PC is shown too, by its address (`url`), in a tab of the server's own: a site of a build
// tool runs only through its server, and a model that had looked at http://localhost:4321/ twenty times with Look had no
// way to put that page before the person (asked to show it, it showed the built file's text and wrote that the server's
// address was where to see it; results/client.md). The working folder's own server is shown unasked, another one of this
// PC is asked about as a site is, as for Look (host/allow.mjs).
import fs from "node:fs";
import path from "node:path";
import { file, fold, slash } from "../common.mjs";
import { locate } from "./files.mjs";
import { elsewhere, rooted, told } from "./loaded.mjs";
import { aim, local, silent, up } from "./look.mjs";

/** How a file may be shown: as the page it is (a page with its CSS and scripts, Markdown, SVG, a picture), as its text,
 *  or as the changes this conversation made to it. */
export const VIEWS = ["preview", "code", "changes"];
const WAIT_MS = 5000; // how long the page's load is waited for before the model is answered

/** What went wrong as a page loaded in the host's browser, or "": also where this PC has no browser, or it could not
 *  look. A page of the folder (`shown`: its path there) is loaded as the pane loads it, from the preview's own server and
 *  under its network's switch; a server's page (`from`: its site's address, `shown` from its root) as that server gives it. */
async function loaded(shown, env, from) {
    const l = env.look;
    if (!l?.there) return "";
    try {
        const within = from ?? l.base(), closed = !from && l.closed();
        const url = within + (from ? shown : shown.split("/").map(encodeURIComponent).join("/"));
        return told(await l.page({ url, within, width: 1280, height: 800, screens: 0, closed, patience: WAIT_MS, signal: env.signal }), closed);
    } catch { return ""; }
}

/** A page of a server on this PC (`to`: the address a call names, look.mjs `aim`), put before the person in the server's
 *  own tab, where something answers at its port: a port is waited for as Look waits, after a background job that just
 *  started. The pane frames http://localhost alone (host/server.mjs), so no other scheme is shown. */
async function served(a, to, env) {
    const at = local(a);
    if (!at) throw new Error("Show takes a file of the working folder (path) or a page of a server on this PC (url: http://localhost:PORT/...)");
    if (to.url.protocol !== "http:") throw new Error(`the preview shows a server of this PC at http://localhost alone, not ${to.url.protocol}//`);
    if (env.ports?.includes(at)) throw new Error(`port ${at} is the app's own: nothing of it is shown`);
    const [there, waited] = await up(at, env);
    if (!there) throw await silent(at, waited, env.look, "show");
    const page = to.url.pathname + to.url.search + to.url.hash; // from the site's root: it begins with a slash
    return { text: "shown", show: { server: { port: at, path: page } }, after: loaded(page.slice(1), env, `http://localhost:${at}/`).then(wrong => wrong && "\n" + wrong) };
}

/** The file `a` names, inside the working folder and not through a link out of it, as the page names it, with the view
 *  asked for ("preview" where none is); or the page of a server on this PC that it names by its address (`served`). What
 *  went wrong as a page loaded comes `after`, as words to add to the result: the host puts the file before the person
 *  first, and then waits for them (turn.mjs). */
export function show(a, env = {}) {
    const to = aim(a);
    if (to.path === undefined) return served(a, to, env);
    const given = file(a) || to.path, { root, target, inside, linked } = locate(given);
    if (!given || !inside || linked || fold(target) === fold(root)) throw new Error(`${given || "no path"}: give a file inside the working folder ${root}`);
    if (!fs.statSync(target, { throwIfNoEntry: false })?.isFile()) throw new Error(`${given}: no such file` + elsewhere(given));
    const view = VIEWS.includes(a.view) ? a.view : "preview", shown = slash(path.relative(root, target));
    const page = view === "preview" && /\.x?html?$/i.test(target), names = page ? rooted(target) : "";
    return { text: "shown" + (names && ", but " + names), show: { path: shown, view }, ...(page && { after: loaded(shown, env).then(wrong => wrong && (names ? ".\n" : "\n") + wrong) }) };
}
