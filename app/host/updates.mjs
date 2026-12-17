// A newer release of Keyhole. Once at each launch of the app, while the setting "Check for updates" is on (or once it is
// turned on, if it was off at the launch), the host asks GitHub's API for the latest release of Keyhole's repository and
// compares its tag with this app's version (version.mjs); never again while the app stays open. Linux is a preview, whose
// releases are marked as pre-releases, which GitHub's latest release never is: there the host asks for the newest
// releases and takes the latest that has a file for Linux. On Windows a pre-release is never shown. The request carries
// nothing about the person: the address, and the headers User-Agent: Keyhole and Accept: application/vnd.github+json.
// A failure (no network, GitHub's limit on requests) says nothing on the page, and the next launch asks again. A release
// the person dismissed is not shown again; a later one is. What the answer says is data: the release's notes go to the
// page as text, which draws them as it draws a reply (never as HTML), and only addresses of the repository's own
// releases are kept. The answer is also all that the update in one click trusts (update-install.mjs): the address, size
// and SHA-256 of the release's file for this system come from it, and nothing is signed.
import fs from "node:fs";
import path from "node:path";
import { WINDOWS } from "../common.mjs";
import { VERSION } from "../version.mjs";

/** What the host asks: the latest release, or on Linux the ten newest. */
export const LATEST = "https://api.github.com/repos/iTroy0/Keyhole/releases" + (WINDOWS ? "/latest" : "?per_page=10");
const PAGES = "https://github.com/iTroy0/Keyhole/releases/", FILES = PAGES + "download/";
const NOTES = 20000;
const refuse = (status, words) => Object.assign(new Error(words), { status });

/** A version's three numbers, or null: "0.1.7", or a tag "v0.1.7". */
export const numbers = v => { const m = /^v?(\d{1,6})\.(\d{1,6})\.(\d{1,6})$/.exec(String(v ?? "").trim()); return m ? m.slice(1).map(Number) : null; };
/** Whether the version `a` is later than `b`. */
export function later(a, b) {
    const [x, y] = [numbers(a), numbers(b)];
    if (!x || !y) return false;
    for (let i = 0; i < 3; i++) if (x[i] !== y[i]) return x[i] > y[i];
    return false;
}

/** What GitHub says of a release, read: its version, its notes (Markdown, as text), its page, and its archive for this
 *  system (`Keyhole-X.Y.Z-windows-x64.zip` or `Keyhole-X.Y.Z-linux-x64.tar.gz`: its name, address, size and SHA-256, which
 *  GitHub gives as the asset's digest), or no archive where the release has none of that name. Null where it is not a
 *  release of this repository, or on Windows a pre-release. */
export function release(r) {
    const n = numbers(r?.tag_name), page = String(r?.html_url ?? "");
    if (!n || !page.startsWith(PAGES) || r.draft || (WINDOWS && r.prerelease)) return null;
    const version = n.join("."), name = `Keyhole-${version}-${WINDOWS ? "windows-x64.zip" : "linux-x64.tar.gz"}`;
    const asset = (Array.isArray(r.assets) ? r.assets : []).find(a => a?.name === name);
    const url = String(asset?.browser_download_url ?? ""), sha = /^sha256:([0-9a-f]{64})$/.exec(String(asset?.digest ?? ""))?.[1] ?? "";
    const archive = asset && url.startsWith(FILES) && Number.isSafeInteger(asset.size) && asset.size > 0 ? { name, url, size: asset.size, sha } : null;
    return { version, notes: String(r.body ?? "").slice(0, NOTES), page, archive };
}

/** The release that GitHub's answer has for this app: the one it is about, or of a list the latest with an archive for
 *  this system; null for none. */
export const offered = answer => (!Array.isArray(answer) ? release(answer)
    : answer.map(release).filter(r => r?.archive).reduce((best, r) => (best && later(best.version, r.version) ? best : r), null));

/** The checks of the host: `file` keeps the version the person dismissed; `fetch` asks (none: never asked, as in the app's
 *  checks, which give a fake one when they want an answer); `on`: whether the setting is on; `tell`: the page is told
 *  again; `say`: a line of the host's log; `install`: the update in one click (host/update-install.mjs), where there is one. */
export function updateChecker({ file, version = VERSION, fetch, on = () => true, tell = () => {}, say = () => {}, install }) {
    let latest = null, asked = null, dismissed = ""; // asked: this launch's one question, once it is asked
    try { const kept = JSON.parse(fs.readFileSync(file, "utf8")); if (numbers(kept?.dismissed)) dismissed = kept.dismissed; } catch {}
    const keep = () => {
        fs.mkdirSync(path.dirname(file), { recursive: true });
        fs.writeFileSync(file + ".part", JSON.stringify({ v: 1, dismissed }));
        fs.renameSync(file + ".part", file);
    };
    /** Asks for the latest release, once a launch: not while the setting is off, and not again once asked (that question's
     *  answer is given). */
    function check() {
        if (!fetch || (!asked && !on())) return Promise.resolve();
        asked ??= (async () => {
            try {
                const res = await fetch(LATEST, { headers: { "user-agent": "Keyhole", accept: "application/vnd.github+json" }, signal: AbortSignal.timeout(20000) });
                if (!res.ok) throw new Error(`GitHub answered ${res.status}`);
                const found = offered(await res.json());
                if (!found) throw new Error("the answer has no release of Keyhole's for this system");
                const was = JSON.stringify(latest);
                latest = found;
                if (JSON.stringify(latest) !== was) tell();
                say(`updates: the latest release is ${found.version}; this app is ${version}`);
            } catch (e) {
                say(`updates: no answer this time (${e.message}); the next launch asks again`);
            }
        })();
        return asked;
    }
    /** The release the page shows, while the setting is on and one later than this app's is out and not dismissed. */
    const shown = () => (on() && latest && later(latest.version, version) && dismissed !== latest.version ? latest : null);
    return {
        /** The launch's question. */
        start: check,
        check,
        /** The settings changed: turned on when this launch has not asked yet, it asks now; the page is told either way. */
        changed() { check(); tell(); },
        latest: shown,
        /** What the page is told: the release's version, notes and page, whether this app can update itself to it, and how
         *  its update stands; null for none. */
        view() {
            const r = shown();
            return r && { version: r.version, notes: r.notes, page: r.page, can: !!install?.can(r), progress: install?.view() ?? { phase: "idle" } };
        },
        /** The update to the release shown: downloaded, checked and unpacked beside this folder (host/update-install.mjs). */
        install() {
            const r = shown();
            if (!r || !install) throw refuse(409, "no newer release is out to update to");
            install.install(r);
        },
        /** The new version started, and this app quits. */
        restart() {
            if (!install) throw refuse(409, "no update is ready to restart into");
            install.restart();
        },
        /** The notice of this version goes, until a later one is out. */
        dismiss(which) {
            if (!latest || which !== latest.version) throw refuse(400, "that is not the latest release");
            dismissed = which;
            keep();
            tell();
        },
    };
}
