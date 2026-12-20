// The link to Keyhole.exe (app/native), the app's own window, which starts the host with --shell and holds its standard
// input and output. The host says its page's address there, as a line of JSON; it asks there for Windows' folder and
// file dialogs, which the window opens in front of itself and answers on the host's standard input; and when that
// input ends (the window was closed, or Keyhole.exe is gone) the host quits, as it does when the Edge window closes.
import readline from "node:readline";

const waiting = new Map();
let asked = 0, linked = false;
const say = message => process.stdout.write(JSON.stringify(message) + "\n");

/** The window's close button asks the page first (`keyholeClosing`, app/web/main.js): while the page asks the person
 *  about an edit not saved, the window is told to wait (`{"closing": "asking"}`, `asking`), and once the page lets it, to
 *  close (`{"close": true}`). False without a window. */
export function shellClose(asking = false) {
    if (!linked) return false;
    say(asking ? { closing: "asking" } : { close: true });
    return true;
}

/** Tells Keyhole.exe that the host, which quits, waits for Claude Code's terminal before it stops the engine and ends
 *  (`waiting`), or no more: it then waits for the host for as long as that terminal is open, where it would otherwise end
 *  it 30 s after its window closed (app/native/src/host.rs, `wait`). Nothing without a window. */
export function shellWaits(waiting) {
    if (linked) say({ waiting: waiting ? "claude" : "" });
}

/** The window's dialog for a folder, or with `file` for a GGUF file, opened at `from`: the path chosen, or "" if it was
 *  cancelled (or the window has gone). */
export function shellDialog(from, file = false) {
    if (!process.stdin.readable) return Promise.resolve("");
    return new Promise(resolve => {
        waiting.set(++asked, resolve);
        say({ dialog: file ? "file" : "folder", id: asked, from: from || "" });
    });
}

/** Tells the window the host's address, and quits the host when the window lets go of it. */
export function linkShell(host) {
    linked = true;
    const lines = readline.createInterface({ input: process.stdin });
    lines.on("line", line => {
        let said;
        try { said = JSON.parse(line); } catch { return; }
        waiting.get(said.id)?.(typeof said.path === "string" ? said.path : "");
        waiting.delete(said.id);
    });
    lines.on("close", () => {
        for (const done of waiting.values()) done("");
        waiting.clear();
        host.quit();
    });
    say({ address: host.url + "/" });
}
