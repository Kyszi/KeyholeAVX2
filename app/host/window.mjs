// The page in a window of its own: this PC's Edge or Chrome as an app window.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { WINDOWS } from "../common.mjs";

/** This PC's Edge or Chrome, if it has one where they are installed. */
export function appBrowser() {
    if (!WINDOWS) {
        // Linux: Chrome, Chromium or Edge on the PATH, which take the same switches.
        const names = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "microsoft-edge-stable"];
        const dirs = (process.env.PATH ?? "").split(path.delimiter).filter(Boolean);
        return names.flatMap(name => dirs.map(dir => path.join(dir, name))).find(exe => fs.existsSync(exe));
    }
    const homes = [process.env.ProgramFiles, process.env["ProgramFiles(x86)"], process.env.LOCALAPPDATA].filter(Boolean);
    return ["Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"].flatMap(exe => homes.map(home => path.join(home, exe))).find(exe => fs.existsSync(exe));
}

/** The page in a window of its own: Edge or Chrome as an app window, with a profile that is this window's alone
 *  (no extension reads the page, and the browser's process ends when the window closes); the default browser
 *  if neither is found. Gives the browser's process if it is the window's own. */
// The window's switches. The last two keep it light (app/tests/measure-app.mjs; results/client.md, "What the app's window
// and host take"): Edge's own built-in extensions with background pages ran eight renderers of their own beside the
// page's one (16 processes and 414 to 482 MB private at the start, against 9 and about 310 without them), and
// drawing without the GPU leaves the GPU's memory to the engine (60 to 97 MB with it, none without) and took no more
// processor time over a reply.
// PAGE_FLAGS keep a page in the preview from sending what no content security policy governs (preview.mjs, CLOSED):
// a `<link rel=prerender>` page fetched ahead (with NoStatePrefetchHoldback on, it is not), and WebRTC's packets to a
// STUN or TURN server over UDP (with the policy disable_non_proxied_udp, there are none). Measured in headless Edge 158
// against a server of this PC standing in for a site: without them both reached it, with them neither did
// (app/tests/pane.mjs). Keyhole.exe gives WebView2 the same (app/native/src/window.rs, SWITCHES).
export const PAGE_FLAGS = ["--enable-features=NoStatePrefetchHoldback", "--webrtc-ip-handling-policy=disable_non_proxied_udp"];
export const WINDOW_FLAGS = ["--no-first-run", "--no-default-browser-check", "--disable-sync", "--disable-background-mode", "--disable-extensions", "--window-size=1240,860",
    "--disable-component-extensions-with-background-pages", "--disable-gpu", ...PAGE_FLAGS];
export function show(address, profile) {
    const browser = appBrowser();
    if (browser) return spawn(browser, [`--app=${address}`, `--user-data-dir=${profile}`, ...WINDOW_FLAGS], { stdio: "ignore" });
    spawn(WINDOWS ? "cmd" : "xdg-open", WINDOWS ? ["/c", "start", "", address] : [address], { stdio: "ignore", detached: true }).unref();
    return null;
}
