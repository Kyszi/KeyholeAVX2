// Keyhole.exe (app/native) with a stand-in of its host, no model and no engine: what it does when its window is closed
// while Claude Code's terminal keeps the engine (docs/app.md, "Claude Code"). The stand-in says its page's address and
// lets the window close, as the page does when its close button is pressed; once Keyhole.exe has let go of it, it says
// that it waits for Claude Code's terminal (`{"waiting": "claude"}`, as app/host/start.mjs says it) for longer than
// Keyhole.exe gives a host to end (30 s), then that the wait is over, and ends. Keyhole.exe must wait for it however long
// that takes, and end after it. A second start meanwhile starts no host and says why in a message box, which is then
// closed. Windows only, with Keyhole.exe built and none running on this PC (one runs at a time); it takes about 45 s and
// shows the window for a moment.
//
//   node app/tests/native.mjs [--exe PATH]
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { KEYHOLE, WINDOWS } from "../common.mjs";
import { removed } from "./scratch.mjs";

const WAIT = 33000; // longer than Keyhole.exe's HOST_ENDS (app/native/src/main.rs)
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const args = process.argv.slice(2), exe = path.resolve(args.includes("--exe") ? args[args.indexOf("--exe") + 1] : path.join(KEYHOLE, "app", "native", "target", "release", "Keyhole.exe"));
const running = () => spawnSync(path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tasklist.exe"), ["/FI", "IMAGENAME eq Keyhole.exe", "/FO", "CSV", "/NH"], { encoding: "utf8", windowsHide: true }).stdout ?? "";
if (!WINDOWS) { console.log("skipped: Keyhole.exe's check runs on Windows"); process.exit(0); }
if (!fs.existsSync(exe)) { console.log(`skipped: no Keyhole.exe at ${exe} (cargo build --release --offline --manifest-path app/native/Cargo.toml)`); process.exit(0); }
if (/Keyhole\.exe/i.test(running())) { console.log("skipped: Keyhole runs on this PC now, and one Keyhole runs at a time"); process.exit(0); }

/** The visible top-level windows of the process `pid`: { kind: its class, title }. With `close`, those of that class are
 *  sent WM_CLOSE, as their close button sends it. */
function windows(pid, close = "") {
    const script = `Add-Type -Namespace Keyhole -Name User -MemberDefinition @'
public delegate bool Each(System.IntPtr h, System.IntPtr l);
[DllImport("user32.dll")] public static extern bool EnumWindows(Each f, System.IntPtr l);
[DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(System.IntPtr h, out uint pid);
[DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetClassNameW(System.IntPtr h, System.Text.StringBuilder s, int n);
[DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowTextW(System.IntPtr h, System.Text.StringBuilder s, int n);
[DllImport("user32.dll")] public static extern bool IsWindowVisible(System.IntPtr h);
[DllImport("user32.dll")] public static extern bool PostMessageW(System.IntPtr h, uint m, System.IntPtr w, System.IntPtr l);
'@
$found = New-Object System.Collections.ArrayList
[void][Keyhole.User]::EnumWindows({ param($h, $l) $p = 0; [void][Keyhole.User]::GetWindowThreadProcessId($h, [ref]$p)
    if ($p -eq ${pid} -and [Keyhole.User]::IsWindowVisible($h)) { [void]$found.Add($h) }; $true }, [System.IntPtr]::Zero)
foreach ($h in $found) { $c = New-Object System.Text.StringBuilder 256; $t = New-Object System.Text.StringBuilder 256
    [void][Keyhole.User]::GetClassNameW($h, $c, 256); [void][Keyhole.User]::GetWindowTextW($h, $t, 256); '{0}|{1}' -f $c, $t
    if ($c.ToString() -eq '${close}') { [void][Keyhole.User]::PostMessageW($h, 0x10, [System.IntPtr]::Zero, [System.IntPtr]::Zero) } }`;
    const out = spawnSync("powershell", ["-NoProfile", "-NonInteractive", "-EncodedCommand", Buffer.from(script, "utf16le").toString("base64")], { encoding: "utf8", windowsHide: true }).stdout ?? "";
    return out.split(/\r?\n/).filter(Boolean).map(row => { const [kind, ...title] = row.trim().split("|"); return { kind, title: title.join("|") }; });
}

const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-native-")), dir = path.join(home, "Keyhole"), data = path.join(home, "data"), said = path.join(home, "said.txt");
const mark = path.join(data, "Keyhole", "claude-waits");
fs.mkdirSync(path.join(dir, "app"), { recursive: true });
fs.mkdirSync(data);
fs.copyFileSync(exe, path.join(dir, "Keyhole.exe"));
// The stand-in host, where Keyhole.exe looks for app/main.mjs: each step it takes is a line of said.txt, with its time.
fs.writeFileSync(path.join(dir, "app", "main.mjs"), `import fs from "node:fs";
import http from "node:http";
const note = line => fs.appendFileSync(process.env.STANDIN_SAID, Date.now() + " " + line + "\\n"), say = m => process.stdout.write(JSON.stringify(m) + "\\n");
const server = http.createServer((q, r) => r.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><title>Keyhole</title><p>A stand-in of the host."));
server.listen(0, "127.0.0.1", () => {
    note("started " + process.pid);
    say({ address: "http://127.0.0.1:" + server.address().port + "/" });
    setTimeout(() => say({ close: true }), 2000);
});
process.stdin.on("end", () => {
    note("let go");
    say({ waiting: "claude" });
    setTimeout(() => { say({ waiting: "" }); note("ended by itself"); process.exit(0); }, +process.env.STANDIN_WAIT_MS);
}).resume();
`);
const env = { ...process.env, LOCALAPPDATA: data, STANDIN_SAID: said, STANDIN_WAIT_MS: String(WAIT) };
const lines = () => (fs.existsSync(said) ? fs.readFileSync(said, "utf8").trim().split("\n").map(line => { const [at, ...words] = line.split(" "); return { at: +at, words: words.join(" ") }; }) : []);
const when = words => lines().find(line => line.words.startsWith(words))?.at ?? 0;
let failed = 0;
const check = (ok, words) => { failed += !ok; console.log(`${ok ? "ok  " : "FAIL"} ${words}`); };
const exited = child => new Promise(resolve => child.once("exit", () => resolve(Date.now())));
const first = spawn(path.join(dir, "Keyhole.exe"), [], { env, stdio: "ignore" }), firstEnded = exited(first);
let second = null;
try {
    for (let i = 0; i < 600 && !when("let go"); i++) await sleep(50);
    check(!!when("let go"), "the window closed by the page's word, and Keyhole.exe let go of its host");
    for (let i = 0; i < 60 && !fs.existsSync(mark); i++) await sleep(50);
    check(fs.existsSync(mark), "Keyhole.exe marks that its host waits for Claude Code's terminal");

    // A second start while the first waits: no second host, and a message box that says why, closed here as its OK is.
    second = spawn(path.join(dir, "Keyhole.exe"), [], { env, stdio: "ignore" });
    const secondEnded = exited(second);
    let box = [];
    for (let i = 0; i < 40 && !box.length; i++) { await sleep(250); box = windows(second.pid).filter(w => w.kind === "#32770"); }
    check(box.length === 1 && box[0].title === "Keyhole" && lines().filter(line => line.words.startsWith("started")).length === 1,
        `a second start says why it does not start, and starts no host: ${JSON.stringify(windows(second.pid))}`);
    windows(second.pid, "#32770");
    check(await Promise.race([secondEnded.then(() => true), sleep(5000).then(() => false)]), "the second start ended once its message was closed");

    // The first waits for its host past its limit, for as long as the host waits for Claude Code, and ends after it.
    const ended = await Promise.race([firstEnded, sleep(WAIT + 20000).then(() => 0)]);
    const let_ = when("let go"), self = when("ended by itself");
    check(self && self - let_ >= WAIT, self ? `the host ended by itself ${((self - let_) / 1000).toFixed(1)} s after it was let go of, past the limit of 30 s` : "the host did NOT end by itself: Keyhole.exe ended it");
    check(ended && self && ended >= self && ended - self < 5000, ended ? `Keyhole.exe ended ${((ended - let_) / 1000).toFixed(1)} s after it let go of its host, ${self ? ((ended - self) / 1000).toFixed(1) + " s after it" : "the host ended by it"}` : "Keyhole.exe did NOT end");
    check(!fs.existsSync(mark), "the mark is gone with Keyhole.exe");
} finally {
    for (const child of [first, second]) if (child && child.exitCode === null) child.kill();
    for (const line of lines()) if (line.words.startsWith("started ")) try { process.kill(+line.words.split(" ")[1]); } catch {} // every stand-in that started, a failed run's second one too
    await sleep(500);
    await removed(home);
}
console.log(failed ? `${failed} FAILED` : "all ok");
process.exit(failed ? 1 : 0);
