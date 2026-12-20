// The host's link to Keyhole.exe (app/host/shell.mjs), as Keyhole.exe holds it, with no window and no engine:
// `node app/main.mjs --app --shell` with settings and conversations of a scratch folder says its page's address on its
// standard output; the page's claim works once; a folder and a file asked for by the page's calls come to the standard
// output as dialogs, whose answers on the standard input are what the calls give (a cancel gives none); and when the
// standard input ends, the host ends by itself. The host is the app's own, given the network's fetch as Keyhole.exe gives
// it: its settings turn off the check for a newer release, and it makes no request outside this PC. Its requests go
// through a stand-in proxy of the check's own (Node.js's NODE_USE_ENV_PROXY), which refuses each and says what was asked.
//
//   node app/tests/shell.mjs
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { APP } from "../common.mjs";
import { removed } from "./scratch.mjs";

const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-shell-")), work = path.join(home, "work"), adapter = path.join(home, "adapter.gguf");
fs.mkdirSync(work);
fs.writeFileSync(adapter, "");
fs.writeFileSync(path.join(home, "settings.json"), JSON.stringify({ v: 1, folder: work, updates: false }));
let failed = 0;
const check = (ok, words) => { failed += !ok; console.log(`${ok ? "ok  " : "FAIL"} ${words}`); };
// The stand-in proxy: every request through it is refused, and kept here.
const outside = [], proxy = http.createServer((req, res) => { outside.push(`${req.method} ${req.url}`); res.writeHead(403).end(); });
proxy.on("connect", (req, socket) => { outside.push(`CONNECT ${req.url}`); socket.end("HTTP/1.1 403 Forbidden\r\n\r\n"); });
await new Promise(resolve => proxy.listen(0, "127.0.0.1", resolve));
const through = `http://127.0.0.1:${proxy.address().port}`;
const proxied = { ...process.env, NODE_USE_ENV_PROXY: "1", HTTPS_PROXY: through, HTTP_PROXY: through, NO_PROXY: "127.0.0.1,localhost,::1" };
// The proxy sees what this Node.js asks for outside, or the check of none would prove nothing.
await new Promise(resolve => spawn(process.execPath, ["-e", "fetch('https://example.invalid/').catch(() => {})"], { env: proxied, stdio: "ignore" }).on("exit", resolve).on("error", resolve));
const sees = outside.splice(0).some(asked => asked.includes("example.invalid"));
const t0 = Date.now();
const host = spawn(process.execPath, [path.join(APP, "main.mjs"), "--app", "--shell", "--settings", path.join(home, "settings.json"), "--chats", path.join(home, "chats")], { stdio: ["pipe", "pipe", "ignore"], env: proxied });
const said = [], answers = [];
let rest = "";
host.stdout.setEncoding("utf8").on("data", chunk => {
    const lines = (rest + chunk).split("\n");
    rest = lines.pop();
    for (const line of lines) {
        const m = JSON.parse(line);
        said.push(m);
        if (m.dialog) host.stdin.write(JSON.stringify({ id: m.id, path: answers.shift() ?? "" }) + "\n");
    }
});
const ended = new Promise(resolve => host.on("exit", code => resolve({ code, at: Date.now() })));
try {
    for (let i = 0; i < 200 && !said.some(m => m.address); i++) await new Promise(resolve => setTimeout(resolve, 50));
    const address = said.find(m => m.address)?.address ?? "";
    check(/^http:\/\/127\.0\.0\.1:\d+\/$/.test(address), `the address, ${Date.now() - t0} ms after the start: ${address}`);
    const origin = new URL(address).origin, post = (route, body, token) => fetch(origin + route, { method: "POST", headers: { "content-type": "application/json", ...(token && { authorization: "Bearer " + token }) }, body: JSON.stringify(body) });
    const { token } = await (await post("/api/claim", {})).json();
    check(!!token && (await post("/api/claim", {})).status === 403, "the page's claim works once");
    answers.push(home);
    const folder = await (await post("/api/app/pick", { from: work }, token)).json();
    check(folder.folder === fs.realpathSync.native(home) && said.some(m => m.dialog === "folder" && m.from === work), `a folder: asked for at ${work}, given ${folder.folder}`);
    answers.push(adapter);
    const file = await (await post("/api/app/pick", { from: adapter, file: true }, token)).json();
    check(file.file === fs.realpathSync.native(adapter) && said.some(m => m.dialog === "file" && m.from === home), `a file: asked for in its folder, given ${file.file}`);
    answers.push("");
    const cancelled = await (await post("/api/app/pick", { from: work }, token)).json();
    check(cancelled.folder === "", "a cancelled dialog gives no folder");
    const released = Date.now();
    host.stdin.end();
    const end = await Promise.race([ended, new Promise(resolve => setTimeout(() => resolve(null), 15000))]);
    check(end?.code === 0, end ? `the host ended ${end.at - released} ms after its standard input did, code ${end.code}` : "the host did NOT end within 15 s of its standard input");
    if (!sees) console.log(`skip the outside requests: this Node.js (${process.version}) sends none through a proxy named in its environment (NODE_USE_ENV_PROXY needs 22.21 or 24.5 and later)`);
    else check(!outside.length, outside.length ? `the host asked outside this PC: ${outside.join("; ")}` : "no request outside this PC");
} finally {
    host.kill();
    proxy.close();
    await removed(home);
}
console.log(failed ? `${failed} FAILED` : "all ok");
process.exit(failed ? 1 : 0);
