// The tool Show: a file of the working folder put before the user, beside the chat, in the app's preview pane. It changes
// nothing, so it is never asked about; the host gives it to the page (turn.mjs), at most once a reply, and the page shows
// it without taking the focus (app/web/pane/pane.js). Offered while the app's setting "Let the model open the preview" is
// on. Of the file the model gets nothing back, but of a page shown as it runs it is told what the person will see wrong
// (loaded.mjs): which files it names from its site's root, and, where this PC has a browser for the host (host/browser.mjs),
// what went wrong as the page loaded there: a file it could not load, an error of its scripts, a site the preview's network
// kept it from. Told only "shown", the model took a page for seen as it meant it.
import fs from "node:fs";
import path from "node:path";
import { file, fold, slash } from "../common.mjs";
import { locate } from "./files.mjs";
import { elsewhere, rooted, told } from "./loaded.mjs";

/** How a file may be shown: as the page it is (a page with its CSS and scripts, Markdown, SVG, a picture), as its text,
 *  or as the changes this conversation made to it. */
export const VIEWS = ["preview", "code", "changes"];
const WAIT_MS = 5000; // how long the page's load is waited for before the model is answered

/** What went wrong as the page at `shown` (its path in the folder) loaded in the host's browser, or "": also where this
 *  PC has no browser, or it could not look. The page is loaded as the pane loads it, from the preview's own server. */
async function loaded(shown, env) {
    const l = env.look;
    if (!l?.there) return "";
    try {
        const within = l.base(), closed = l.closed();
        return told(await l.page({ url: within + shown.split("/").map(encodeURIComponent).join("/"), within, width: 1280, height: 800, screens: 0, closed, patience: WAIT_MS, signal: env.signal }), closed);
    } catch { return ""; }
}

/** The file `a` names, inside the working folder and not through a link out of it, as the page names it, with the view
 *  asked for ("preview" where none is). What went wrong as a page loaded comes `after`, as words to add to the result: the
 *  host puts the file before the person first, and then waits for them (turn.mjs). */
export function show(a, env = {}) {
    const given = file(a), { root, target, inside, linked } = locate(given);
    if (!given || !inside || linked || fold(target) === fold(root)) throw new Error(`${given || "no path"}: give a file inside the working folder ${root}`);
    if (!fs.statSync(target, { throwIfNoEntry: false })?.isFile()) throw new Error(`${given}: no such file` + elsewhere(given));
    const view = VIEWS.includes(a.view) ? a.view : "preview", shown = slash(path.relative(root, target));
    const page = view === "preview" && /\.x?html?$/i.test(target), names = page ? rooted(target) : "";
    return { text: "shown" + (names && ", but " + names), show: { path: shown, view }, ...(page && { after: loaded(shown, env).then(wrong => wrong && (names ? ".\n" : "\n") + wrong) }) };
}
