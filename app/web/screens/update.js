// The notice of a newer release of Keyhole (app/host/updates.mjs), at the top of the Start page and of the Engine screen:
// its version; What's new, the release's notes drawn as a reply is (as text, never as HTML); and a button that dismisses
// it for that version. In a release's folder, Update too (app/host/update-install.mjs): its archive downloaded with its
// progress, checked and unpacked to wait in this folder's .update; then "Restart to update" puts it in place in this
// same folder. Under them a small line leads to the release's page, in the default browser, as every link that leads
// away from the app opens: the one way to it in a folder that is not a release's, and another beside Update, gone while
// the update is under way or waits for its restart.
// The top bar has a sign of it that leads here (ui/top.js).
import { prose } from "../ui/blocks.js";
import { el, sign } from "../ui/dom.js";
import { page, post, redraw } from "../ui/page.js";

let open = false, said = ""; // What's new, open or folded, kept while the screen is drawn again; why a click did nothing

const mb = bytes => `${Math.round(bytes / 1e6).toLocaleString("en-US")} MB`;
const act = async (route, body) => { const answer = await post(route, body); said = answer.status === 200 ? "" : `Not done: ${answer.error}.`; redraw.screens(); };

/** "Restart to update": the window closes with the restart and asks nothing then, so an edit of a file not saved is
 *  asked about first (save, drop, or keep editing, which restarts nothing). Once at most: the button is off from the
 *  click on. */
async function restart(button) {
    button.disabled = true;
    if (!((await redraw.mayLeave?.()) ?? true)) { button.disabled = false; return; }
    act("/api/app/update-restart");
}

/** How the update stands, under the notice's row: its progress, or that the new version waits for the restart. */
function progress(u) {
    const p = u.progress ?? { phase: "idle" };
    if (p.phase === "downloading" || p.phase === "checking") {
        const share = p.of ? Math.min(1, p.got / p.of) : 0;
        return el("div", { class: "update-progress" },
            el("span", { class: "update-words" }, p.phase === "checking" ? "Checking the download's SHA-256…" : `Downloading ${Math.floor(100 * share)}%`, el("span", { class: "muted" }, ` · ${mb(p.got)} of ${mb(p.of)}`)),
            el("div", { class: "update-bar", role: "progressbar", "aria-label": "The update's download", "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.floor(100 * share)) },
                el("span", { style: `width: ${(100 * share).toFixed(1)}%` })));
    }
    if (p.phase === "unpacking") return el("div", { class: "update-progress" }, el("span", { class: "update-words" }, `Unpacking Keyhole ${p.version}…`),
        el("div", { class: "update-bar busy", role: "progressbar", "aria-label": "The update's unpacking" }, el("span", {})));
    if (p.phase === "ready") return el("div", { class: "update-progress ready" },
        el("p", { class: "update-words" }, `Keyhole ${p.version} is downloaded and checked. The restart puts it in place in this folder; your settings, conversations and models stay as they are.`),
        el("button", { type: "button", class: "btn small primary", "data-name": "update-restart", onclick: e => restart(e.currentTarget) }, "Restart to update"));
    if (p.phase === "restarting") return el("p", { class: "update-words" }, `Putting Keyhole ${p.version} in place and restarting…`);
    if (p.phase === "failed") return el("p", { class: "update-words bad", role: "alert" }, `The update did not finish: ${p.why}. `);
    return null;
}

/** The notice, or nothing where no newer release is out (or it was dismissed, or the setting is off). */
export function updateNotice(app) {
    const u = app?.update;
    if (!u) return null;
    const p = u.progress ?? { phase: "idle" }, busy = ["downloading", "checking", "unpacking", "restarting"].includes(p.phase), running = ["loading", "ready", "starting", "waiting"].includes(app.phase);
    const notes = prose(el("div", { class: "reply update-notes", id: "update-notes", hidden: !open }), u.notes.trim() || "The release says nothing of itself.");
    const toggle = el("button", { type: "button", class: "link", "data-name": "update-notes", "aria-expanded": String(open), "aria-controls": "update-notes",
        onclick: e => { open = !open; notes.hidden = !open; e.currentTarget.setAttribute("aria-expanded", String(open)); } }, "What's new");
    // No Try again where the moves were cut short: the next start finishes them from the files in .update.
    const update = u.can && !busy && p.phase !== "ready" && !p.unfinished && el("button", { type: "button", class: "btn small primary", "data-name": "update-install",
        title: `Download Keyhole ${u.version} and check it; the restart then puts it in place in this folder${running || page.state.busy ? ". The engine keeps running until the restart" : ""}`,
        onclick: () => act("/api/app/update") }, p.phase === "failed" ? "Try again" : "Update");
    return el("section", { class: "notice calm update", "aria-label": `Keyhole ${u.version} is out` },
        el("div", { class: "update-row" }, sign("save", 15), el("b", {}, `Keyhole ${u.version} is out`), toggle, el("span", { class: "grow" }), update,
            !busy && p.phase !== "ready" && el("button", { type: "button", class: "icon-btn", "data-name": "update-dismiss", "aria-label": `Dismiss: no notice of ${u.version} again`, title: `No notice of ${u.version} again; a later release is shown`,
                onclick: () => act("/api/app/update-dismiss", { version: u.version }) }, sign("close", 14))),
        progress(u), said && el("p", { class: "update-words bad", role: "alert" }, said),
        !busy && p.phase !== "ready" && el("p", { class: "update-get" }, u.can ? "Or download it from " : "Download it from ",
            el("a", { href: u.page, target: "_blank", rel: "noopener noreferrer", "data-name": "update-download", title: `${u.page}: the release's page, in your browser` }, "its release page on GitHub"), "."),
        notes);
}
