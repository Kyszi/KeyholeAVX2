#!/usr/bin/env node
// Keyhole's app: the host (app/host) and its page (app/web), in a window of its own.
//
//   node app/main.mjs --app [--detach] [--settings FILE] [--chats DIR] [--no-window | --shell]
//                     the Keyhole app: the host starts and stops the engine itself (app/app.mjs); its window is this
//                     PC's Edge or Chrome as an app window, or with --shell Keyhole.exe's own (app/native), which
//                     starts the host so and holds its standard input and output (app/host/shell.mjs)
//   node app/main.mjs [--engine http://127.0.0.1:8080] [--ctx N] [--effort low|medium|high|xhigh|max] [--log FILE]
//                     [--bash FILE] [--chats DIR] [--no-window]
//                     the chat window alone, on an engine that runs already (code.sh starts it so)
//
// --ctx is the context the host plans with, if less than the engine's own (which the engine tells, as it tells
// whether the model sees pictures); --log the engine's log, which the status shown on the page is read from;
// --bash Git's bash (found beside git.exe otherwise); --no-window opens no window and prints the page's
// address and token as one line of JSON, for a scripted client. The checks are in app/tests.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DATA, KEYHOLE } from "./common.mjs";
import { documents } from "./host/folder.mjs";
import { linkShell, shellDialog } from "./host/shell.mjs";
import { start } from "./host/start.mjs";
import { show } from "./host/window.mjs";
import { store } from "./settings.mjs";
import { gitBash } from "./tools/run.mjs";
import { EFFORTS } from "./web/figures.js";
import { closed, homeAsTilde, keepLog, lastRun, restartLog, steady } from "./logs.mjs";

const args = process.argv.slice(2), value = (name, otherwise) => (args.includes(name) ? args[args.indexOf(name) + 1] : otherwise);
homeAsTilde(); // what the host writes to its log names the home folder as ~ (app/logs.mjs)
steady(); // a failure nothing caught is the log's line, not the app's end (app/logs.mjs)
// The app's log, and the mark of a run that has not closed yet (app/logs.mjs, `lastRun`).
const appLog = path.join(KEYHOLE, "results", "cache", "app.log"), running = path.join(KEYHOLE, "results", "cache", "app.running");
if (args.includes("--app") && args.includes("--detach")) {
    // Keyhole.cmd's start: the host again, apart from the console it was started in (none is shown), with its
    // own lines (counts and seconds) in results/cache/app.log. This process ends at once.
    fs.mkdirSync(path.join(KEYHOLE, "results", "cache"), { recursive: true });
    const kept = keepLog(appLog); // the last run's lines, kept in results/cache/logs (app/logs.mjs); the host is told where
    const out = fs.openSync(appLog, "w");
    spawn(process.execPath, [fileURLToPath(import.meta.url), ...args.filter(a => a !== "--detach")], { detached: true, stdio: ["ignore", out, out], windowsHide: true,
        env: { ...process.env, KEYHOLE_KEPT_LOG: kept ?? "" } }).unref();
    process.exit(0);
}
const effort = value("--effort", "medium"), ctx = Math.trunc(+value("--ctx", 0)); // no --ctx: the engine's own
if (!EFFORTS.includes(effort) || !(ctx === 0 || ctx >= 4096)) {
    console.error("usage: node app/main.mjs [--engine http://127.0.0.1:8080] [--ctx N (4096 at least)] [--effort low|medium|high|xhigh|max] [--log FILE] [--bash FILE] [--chats DIR] [--no-window]\n"
        + "       node app/main.mjs --app [--detach] [--settings FILE] [--chats DIR] [--no-window | --shell]");
    process.exit(2);
}
const shell = args.includes("--shell"), windowed = !shell && !args.includes("--no-window"), bash = gitBash(value("--bash", ""));
// Keyhole.exe's start: the last run's lines kept, as above; Keyhole.cmd's were kept by its first process.
const keptLog = shell ? restartLog(appLog) : process.env.KEYHOLE_KEPT_LOG || null;
delete process.env.KEYHOLE_KEPT_LOG;
let more = {};
if (args.includes("--app")) {
    // The app: the engine is started from the page. The tools begin in the folder last started in, or in a
    // folder of their own under Documents (made at the first start).
    const settings = store(value("--settings", path.join(DATA, "settings.json")));
    // A folder the settings name that is not there now (its drive not plugged in) stays the setting; the tools begin in
    // Documents' then, and the Start page says that folder is not there.
    const was = settings.get(), there = was.folder && !settings.absent().some(a => a.key === "folder");
    process.chdir(there ? was.folder : (fs.mkdirSync(documents("Keyhole"), { recursive: true }), documents("Keyhole")));
    // `fetch`: the app may ask GitHub for its latest release (app/host/updates.mjs), while its setting says so.
    // The last run that did not close (its host ended on a failure, the PC lost power): the Start page says so, with its log.
    const crashed = lastRun(running, keptLog);
    more = { app: { repo: KEYHOLE, bash, settings, fetch, crashed, ...(shell && { dialog: shellDialog }) }, engine: `http://127.0.0.1:${was.port}`, log: path.join(KEYHOLE, "results", "cache", "code.log"), effort: was.effort };
}
const host = await start({ engine: value("--engine", "http://127.0.0.1:8080"), ctx, effort, log: value("--log", ""), bash,
    chats: value("--chats", path.join(DATA, "chats")), window: windowed || shell, ...more });
// The window's address holds no token: the page claims it, once (`/api/claim`).
if (shell) linkShell(host);
else if (windowed) show(host.url + "/", path.join(DATA, "chat-window"))?.on("exit", host.quit);
else console.log(JSON.stringify({ url: host.url, token: host.token }));
for (const sign of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(sign, host.quit);
await host.ended;
if (args.includes("--app")) closed(running); // this run closed as asked: the next start says nothing of it
setTimeout(() => process.exit(0), 1500); // a command that was running has been killed by then
