// The self-check of the Keyhole app's hold on the engine: `node app/tests/app.mjs`. No model and no outside
// request: a scratch copy of the launch scripts (code.sh, chat.sh) under the system's temporary folder, with the
// scripted engine (app/tests/fake.mjs) in the engine's place, so that the starts, stops and waits for the rig here are
// the scripts' own and touch neither this checkout's rig nor its log. The settings file is a scratch one too.
import assert from "node:assert";
import { execFile, spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import "./pc32.mjs";
import { shellEnv } from "../app.mjs";
import { WINDOWS } from "../common.mjs";
import { loadOf } from "../engine/load.mjs";
import { plan, wordOf } from "../engine/modes.mjs";
import { began, take } from "../engine/rig.mjs";
import { earlierFigures, fastest, fit, fitHere, fits, nearest, ramMost, ramVars } from "../fit.mjs";
import { advice } from "../engine/advice.mjs";
import { memlock } from "../checks.mjs";
import { closed as runClosed, lastRun, tilde } from "../logs.mjs";
import { FILES, STARTS } from "../models/catalog.mjs";
import { start } from "../host/start.mjs";
import { reader } from "../host/status.mjs";
import { lineOf, local, parse, resets } from "../resets.mjs";
import { gitBash } from "../tools/run.mjs";
import { WATCH } from "./fake.mjs";
import { scratch } from "./scratch.mjs";
import { address, addresses } from "../engine/lan.mjs";
import { launch, store } from "../settings.mjs";
import { apply, call, empty, listen } from "../web/state.js";
import { ramHolds, ramTakes, typeOf } from "../web/figures.js";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const { home, repo, work, other, port: free, log, lock, starts, alive, engine } = await scratch("keyhole-app-");

process.chdir(work);
// The settings, and a switch that has their file refused (as an antivirus or a backup program that holds it refuses a
// rename): what the app does with a start that fails inside it.
const keptSettings = store(path.join(home, "settings", "settings.json"));
let refusing = false;
const settings = { ...keptSettings, set: patch => { if (refusing) throw Object.assign(new Error("EPERM: operation not permitted, rename 'settings.json.part' -> 'settings.json'"), { code: "EPERM" }); return keptSettings.set(patch); } };
// Claude Code's terminal, without a window: Git's bash runs code.sh, with a scripted `claude` first on the PATH, which
// notes its arguments, its folder and the variables it was given, and ends when the check says so.
const bin = path.join(home, "bin"), claudeSaw = path.join(home, "claude-saw.json");
fs.mkdirSync(bin);
fs.writeFileSync(path.join(bin, "claude"), `#!/usr/bin/env node\nconst fs = require("fs");\nfs.writeFileSync(${JSON.stringify(claudeSaw)}, JSON.stringify({ args: process.argv.slice(2), cwd: process.cwd(), env: { ANTHROPIC_BASE_URL: process.env.ANTHROPIC_BASE_URL, CLAUDE_CODE_MAX_OUTPUT_TOKENS: process.env.CLAUDE_CODE_MAX_OUTPUT_TOKENS, KEYHOLE_MCP: process.env.KEYHOLE_MCP, KEYHOLE_MCP_OWN: process.env.KEYHOLE_MCP_OWN } }));\nconst t = setInterval(() => { if (fs.existsSync(${JSON.stringify(claudeSaw + ".done")}) || Date.now() - ${Date.now()} > 120000) { clearInterval(t); } }, 100);\n`, { mode: 0o755 });
process.env.PATH = bin + path.delimiter + (process.env.PATH ?? ""); // the app finds this one, on a PC without Claude Code too
const opens = ({ script, effort, folder, env }) => {
    const name = Object.keys(env).find(key => key.toUpperCase() === "PATH");
    return spawn(gitBash(), [script, "--effort", effort], { cwd: folder, env: { ...env, [name]: bin + path.delimiter + env[name] }, stdio: "ignore", windowsHide: true });
};
// Claude Code's configuration, a scratch one: a scripted MCP server on stdio (app/tests/fake-mcp.mjs), which notes each start's
// process id, and a server of another kind.
const claudeConfig = path.join(home, "claude.json"), pids = path.join(home, "mcp-pids.txt"), pidsOf = () => (fs.existsSync(pids) ? fs.readFileSync(pids, "utf8").trim().split("\n").map(Number) : []);
fs.writeFileSync(claudeConfig, JSON.stringify({ mcpServers: { fake: { type: "stdio", command: process.execPath, args: [path.join(path.dirname(fileURLToPath(import.meta.url)), "fake-mcp.mjs"), "small"], env: { FAKE_MCP_PIDS: pids } }, web: { type: "http", url: "https://example.com/mcp" } } }));
// Windows' event logs as the app reads them (app/resets.mjs), a scratch one: what a log gives is what the check put in it.
// A report of WER's as it was written on the project's PC when Windows reset its GPU (wevtutil's XML, the computer's
// name taken out), and others made from it by changing its time, record, code, report and dump.
const REPORT = "<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System><Provider Name='Windows Error Reporting' Guid='{0ead09bd-2157-539a-8d6d-c87f95b64d70}'/><EventID>1001</EventID><Version>0</Version><Level>4</Level><Task>0</Task><Opcode>0</Opcode><Keywords>0x8000000000000000</Keywords><TimeCreated SystemTime='2026-12-04T19:03:15.1303424Z'/><EventRecordID>169591</EventRecordID><Correlation/><Execution ProcessID='11260' ThreadID='9568'/><Channel>Application</Channel><Computer>PC</Computer><Security UserID='S-1-5-18'/></System>"
    + "<EventData><Data Name='Bucket'></Data><Data Name='BucketType'>0</Data><Data Name='EventName'>LiveKernelEvent</Data><Data Name='Response'>Not available</Data><Data Name='CabId'>0</Data><Data Name='P1'>141</Data><Data Name='P2'>aaaaaaaaaaaaaaaa</Data><Data Name='P3'>aaaaaaaaaaaaaaaa</Data><Data Name='P4'>aaaaaaaaaaaaaaaa</Data><Data Name='P5'>aaaaaaaaaaaaaaaa</Data><Data Name='P6'>10_0_26300</Data><Data Name='P7'>0_0</Data><Data Name='P8'>256_1</Data><Data Name='P9'></Data><Data Name='P10'></Data><Data Name='AttachedFiles'>\n"
    + "\\\\?\\C:\\WINDOWS\\LiveKernelReports\\WATCHDOG\\WATCHDOG-20261204-1903.dmp\n\\\\?\\C:\\WINDOWS\\SystemTemp\\WER-311531500-0.sysdata.xml\n\\\\?\\C:\\ProgramData\\Microsoft\\Windows\\WER\\Temp\\WER.5a65697e-10dd-4d05-b661-689feda90377.tmp.xml</Data>"
    + "<Data Name='StorePath'>\\\\?\\C:\\ProgramData\\Microsoft\\Windows\\WER\\ReportQueue\\Kernel_141_d5a5bdff6a6e2cc24dc29aeb44b22d16dc7ab_00000000_ea4fca80-8d62-48d8-8c36-900a841caca9</Data><Data Name='AnalysisSymbol'></Data><Data Name='Rechecking'>0</Data><Data Name='ReportId'>ea4fca80-8d62-48d8-8c36-900a841caca9</Data><Data Name='ReportStatus'>4</Data><Data Name='HashedBucket'></Data><Data Name='CabGuid'>0</Data></EventData></Event>";
const report = ({ at, record = 1, code = 141, id = "ea4fca80-8d62-48d8-8c36-900a841caca9", dump = local(at).replace(/^(\d+)-(\d+)-(\d+) (\d+):(\d+).*/, "$1$2$3-$4$5") }) => REPORT
    .replace(/SystemTime='[^']+'/, `SystemTime='${new Date(at).toISOString()}'`).replace(/<EventRecordID>\d+/, `<EventRecordID>${record}`).replace("'P1'>141", `'P1'>${code}`)
    .replaceAll("ea4fca80-8d62-48d8-8c36-900a841caca9", id).replace("WATCHDOG-20261204-1903", `WATCHDOG-${dump}`).replace("_141_", `_${code}_`);
const windowsLog = { System: "", Application: "" }, asked = [];
const events = (name, query) => { asked.push([name, query]); return Promise.resolve(windowsLog[name] ?? ""); };
// This PC's network adapters as the app reads them (engine/lan.mjs), scratch ones that the check changes as a PC's change:
// a home network's cable, Hyper-V's switch for WSL, and VirtualBox's host-only adapter, which no network gave an address.
// The scripted engine notes each POST /keyhole/lan in the file FAKE_LAN names.
const nic = (address, mac) => ({ address, netmask: "255.255.255.0", family: "IPv4", mac, internal: false, cidr: `${address}/24` });
const LOOPBACK = { "Loopback Pseudo-Interface 1": [{ address: "127.0.0.1", netmask: "255.0.0.0", family: "IPv4", mac: "00:00:00:00:00:00", internal: true, cidr: "127.0.0.1/8" }] };
const HOME = { ...LOOPBACK, Ethernet: [nic("192.168.1.23", "9c:6b:00:01:02:03")], "vEthernet (WSL (Hyper-V firewall))": [nic("172.24.32.1", "00:15:5d:01:02:03")], "Ethernet 4": [nic("169.254.209.10", "0a:00:27:00:00:04")] };
let adapters = HOME;
const lanFile = path.join(home, "lan.jsonl"), lanSaid = () => (fs.existsSync(lanFile) ? fs.readFileSync(lanFile, "utf8").trim().split("\n").filter(Boolean).map(line => JSON.parse(line)) : []);
process.env.FAKE_LAN = lanFile;
// The app's last run, as one that did not close leaves it (app/logs.mjs, `lastRun`): its log kept under results/cache/logs.
// What the page has opened on this PC is noted here, in place of Explorer or the desktop's file manager.
const crashLog = path.join(repo, "results", "cache", "logs", "app-2026-12-18-120000.log"), crashSince = Date.parse("2026-12-18T09:00:00Z"), shown = [];
fs.mkdirSync(path.dirname(crashLog), { recursive: true });
fs.writeFileSync(crashLog, "app: the host ends on a failure that nothing caught: Error: a check's\n");
const host = await start({ engine: `http://127.0.0.1:${free}`, ctx: 0, effort: "medium", log, bash: gitBash(), chats: path.join(home, "chats"), quiet: true, claudeConfig,
    app: { repo, bash: gitBash(), settings, opens, engine, events, nics: () => adapters, crashed: { since: crashSince, log: crashLog }, shows: (target, file) => shown.push([target, file]) } });
const state = empty(), stop = new AbortController();
listen(host.url, host.token, e => apply(state, e), stop.signal).catch(() => {});
const post = (route, body) => call(host.url, host.token, route, body);
const until = async (test, what, tries = 600) => {
    for (let i = 0; i < tries; i++, await sleep(25)) if (test(state)) return;
    throw new Error(`waited in vain for ${what}: ${JSON.stringify({ app: { ...state.app, modes: undefined, settings: undefined }, status: state.status.state })}`);
};
try {
    // The stream itself: on Linux a blank line follows what the page is told, a moment later (host/tell.mjs: its window
    // holds an event's end back until more comes), and web/state.js passes over it; on Windows there are events alone.
    const told = await new Promise((done, failed) => http.get(host.url + "/api/events", { headers: { authorization: `Bearer ${host.token}` } }, res => {
        let said = "";
        res.setEncoding("utf8").on("data", piece => (said += piece));
        setTimeout(() => { res.destroy(); done(said.split("\n").slice(0, -1)); }, 300);
    }).on("error", failed));
    assert.deepStrictEqual([JSON.parse(told[0]).type, told.includes("")], ["state", !WINDOWS]);

    // 0. A load's lines as engine/load.mjs reads them, the app's and the page's alike: Qwen4-35B-A3B's at a context of
    // 262,144 as the engine wrote them (16-bit keys, 3,020 of VRAM's experts leaving as the context fills, RAM locked
    // late), and none before "loaded in".
    const lines35 = ["  RAM: 16.0 GB locked of the 16.0 asked for, after 3.2 s of asking: the PC had no more free at first",
        "  the drive: 12.43 GB read from the model's file of 42.97 GB in 2.08 s of reading: 5.96 GB/s",
        "loaded in 12.3 s: 4833 experts in VRAM, room for 8979 in RAM (locked)",
        "  VRAM: 14.11 GB used of a budget of 15.31 GB, keys and values for 262144 positions in 16 bits, batches of up to 1024",
        "  3020 of the experts in VRAM are where a full context's keys and values go: they leave as it fills, a buffer's one every 1728 positions, and 1813 stay"];
    assert.deepStrictEqual(loadOf(lines35), { seconds: 12.3, vram: 4833, ram: 8979, locked: true, used: 14.11, budget: 15.31, positions: 262144, kv16: true, stay: 1813, lockedGb: 16,
        drive: { gb: 12.43, file: 42.97, seconds: 2.08, rate: 5.96 } });
    assert.strictEqual(loadOf(lines35.slice(0, 2)), null);
    // 0a. What a load says the engine runs without, as the engine says it (engine/src/gpu.rs, store.rs, qwen4/busy.rs):
    // a note of the engine's panel each, in the order said. A lock of all that was asked for, however late, is none; nor
    // is a card without memory it does not cache (VK_AMD_device_coherent_memory: NVIDIA's cards, for one), since nothing
    // can be done about it.
    const notes = lines => {
        const file = path.join(home, "load.log");
        fs.writeFileSync(file, lines.join("\n") + "\n");
        const r = reader(file, "medium");
        r.poll();
        return r.view().note;
    };
    assert.strictEqual(notes(["the GPU is opened as wgpu opens it, not as the engine asks for it: no copy engine, no RAM the GPU reads in place, no memory it does not cache, no matrix units",
        "  RAM: 15.0 GB locked of the 20.0 asked for, after 10.5 s of asking: the PC had no more free at first",
        "  a prompt's pieces do not keep the GPU busy while they wait for the CPU: it has no memory it does not cache (VK_AMD_device_coherent_memory)",
        "loaded in 12.3 s: 4833 experts in VRAM, room for 6735 in RAM (locked)"]),
        "The GPU is opened without the copy engine, RAM it reads in place, uncached memory and its matrix units; RAM is locked short of what was asked, 15.0 of 20.0 GB: fewer experts fit in RAM, and more are read from the SSD");
    assert.strictEqual(notes(lines35), "");

    // 0b. The GPU's resets in Windows' logs (app/resets.mjs). The report above, at the reset (19:03:15 on the clock of a PC kept in UTC here,
    // which names its dump by that minute), and sent again a second later; another reset's report sent again then
    // (its dump: 07:15 that morning); a LiveKernelEvent of another code; and a Display 4101 two seconds after the first,
    // made by hand in the shape of the System log's events (that PC's Windows wrote none). One line a reset, at its first
    // event; a report sent again alone is its dump's minute; the 4101 and the report are one reset.
    const zone = process.env.TZ ?? Intl.DateTimeFormat().resolvedOptions().timeZone;
    process.env.TZ = "UTC";
    const display = "<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System><Provider Name='Display'/><EventID Qualifiers='0'>4101</EventID><Version>0</Version><Level>3</Level><Task>0</Task><Opcode>0</Opcode><Keywords>0x80000000000000</Keywords><TimeCreated SystemTime='2026-12-04T19:03:17.0000000Z'/><EventRecordID>4242</EventRecordID><Correlation/><Execution ProcessID='4' ThreadID='8'/><Channel>System</Channel><Computer>PC</Computer><Security/></System><EventData><Data>amdkmdag</Data><Data></Data></EventData></Event>";
    const at0 = Date.parse("2026-12-04T19:03:15.1303424Z"), resent = report({ at: at0 + 1728, record: 169592, id: "3b638582-3639-4545-8c21-9ead83410114", dump: "20261204-0715" });
    const sample = [REPORT, report({ at: at0 + 1751, record: 169593, dump: "20261204-1903" }).replace("'ReportStatus'>4", "'ReportStatus'>2049"), resent, report({ at: at0 - 86400e3, record: 169309, code: 193, id: "22c0e3ac", dump: "20261006-1222" }), display].join("");
    const both = parse(sample), alone = parse(resent);
    assert.deepStrictEqual(both.map(r => [r.at, r.how, r.ids]), [[Date.parse("2026-12-04T07:15:00Z"), "LiveKernelEvent 141", ["3b638582-3639-4545-8c21-9ead83410114"]], [at0, "LiveKernelEvent 141; Display 4101", ["ea4fca80-8d62-48d8-8c36-900a841caca9", "System 4242"]]]);
    assert.deepStrictEqual([lineOf(both[1]), local(alone[0].at)], ["app: Windows reset the GPU at 2026-12-04 19:03:15: a GPU engine stopped answering (LiveKernelEvent 141; Display 4101)", "2026-12-04 07:15:00"]);
    assert.deepStrictEqual([parse(""), parse("not XML"), parse(report({ at: at0, code: 193 }))], [[], [], []]);
    process.env.TZ = zone;
    // The looks: the first of all says nothing and marks its time; the next finds what came since, from both logs, and
    // tells each reset once; a log that cannot be read says nothing.
    const marks = path.join(home, "marks", "resets.json"), seen = resets({ file: marks, read: events });
    assert.deepStrictEqual([await seen.look(), fs.existsSync(path.dirname(marks))], [[], false]); // a folder that is not there is not made (a check's scratch folder removed at its end, under a look: app-page.mjs left one a run)
    fs.mkdirSync(path.dirname(marks));
    assert.deepStrictEqual([await seen.look(), asked.length], [[], 0]);
    const marked = JSON.parse(fs.readFileSync(marks, "utf8")).at;
    windowsLog.Application = report({ at: Date.now() + 1000, id: "a-reset-now" });
    const now1 = await seen.look();
    assert.deepStrictEqual([now1.length, now1[0].ids, now1[0].since, asked.map(([name, query]) => [name, query.includes(`TimeCreated[@SystemTime>='${new Date(marked).toISOString()}']`)])], [1, ["a-reset-now"], marked, [["System", true], ["Application", true]]]);
    assert.deepStrictEqual(await seen.look(), []);
    assert.deepStrictEqual(await resets({ file: marks, read: () => Promise.reject(new Error("no rights")) }).look(), []);
    windowsLog.Application = "";

    // 1. Nothing runs before a start; the scripts' words are the modes; every call of the app's needs the token.
    await until(s => s.app?.modes, "the launch script's modes");
    assert.deepStrictEqual([state.app.phase, state.status.state, state.status.ready, state.app.modes.map(m => m.word)], ["idle", "Not started", false, ["qwen4-35b-iq4xs", "qwen4-35b-exact", "qwen4-35b", "qwen4-35b-q5km", "qwen4-35b-q4km", "qwen4-35b-q4", "qwen4-35b-q4kxl", "qwen4-35b-q5kxl", "qwen4-35b-q6kxl", "qwen4-35b-q3kxl", "qwen4-35b-q2kxl", "qwen4-35b-iq2xxs",
        "qwen4-35b-gsq-q3k", "qwen4-35b-gsq-q3kxl", "qwen4-35b-gsq-q4ks", "qwen4-35b-gsq-q3kxxs", "qwen4-35b-gsq-iq3xxs", "qwen4-35b-gsq-iq3s", "qwen4-35b-gsq-q2kxl", "qwen4-35b-gsq-iq2s", "qwen4-35b-unc-q8", "qwen4-35b-unc", "qwen4-35b-swift", "qwen4-35b-swift-exact", "qwen4-35b-swift-q5km", "qwen4-35b-swift-q4km", "qwen4-35b-swift-q4kxl", "qwen4-35b-swift-q5kxl", "qwen4-35b-swift-q6kxl", "qwen", "qwen-exact", "qwen-q8"]]);
    // A start is a file and a mode, each pair a word: a kept word (the settings' mode) is the same file and mode. The UD
    // files run as the 4-bit-experts file does (results/quants.md); the files being checked have no start yet.
    assert.deepStrictEqual([wordOf({ file: "Qwen4-35B-A3B-UD-Q5_K_M", mode: "Exact" }), wordOf({ file: "Qwen4-35B-A3B-Q8_0", mode: "Never waiting" }), wordOf("qwen4-35b-q4"), STARTS.find(s => s.word === "qwen4-35b-q4").file.id,
        STARTS.some(s => s.file.checking), plan("qwen4-35b-q6kxl", {}, repo).args.slice(2, 6).join(" ")], ["qwen4-35b-q5km", "qwen4-35b", "qwen4-35b-q4", "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL", false, "--ctx 32768 --ram-gb 17"]);
    // The side bar's File of each start: the catalog's name of the file after its model's, unsloth's files included.
    assert.deepStrictEqual(state.app.modes.map(m => typeOf(m)), ["UD-IQ4_XS", "Q8_0", "Q8_0", "UD-Q5_K_M", "UD-Q4_K_M", "Q8_0-experts-IQ4_NL", "UD-Q4_K_XL", "UD-Q5_K_XL", "UD-Q6_K_XL",
        "UD-Q3_K_XL", "UD-Q2_K_XL", "UD-IQ2_XXS", "Q3_K", "Q3_K_XL", "Q4_K_S", "Q3_K_XXS", "IQ3_XXS", "IQ3_S", "Q2_K_XL", "IQ2_S",
        "Q8_0", "Q8_0-experts-IQ4_NL", "IQ4_XS", "Q8_0", "Q5_K_M", "Q4_K_M", "Q4_K_XL", "Q5_K_XL", "Q6_K_XL", "IQ4_NL", "IQ4_NL", "Q8_0"]);
    const ud = plan({ file: "Qwen4-35B-A3B-UD-IQ4_XS", mode: "Exact" }, { KEYHOLE_CTX: "262144" }, repo);
    // Each of Swift's files starts as unsloth's file of its packing does, flag for flag and variable for variable, its own
    // file in its place.
    const swifts = { "qwen4-35b-swift": ["qwen4-35b-iq4xs", "IQ4_XS"], "qwen4-35b-swift-exact": ["qwen4-35b-exact", "Q8_0"], "qwen4-35b-swift-q5km": ["qwen4-35b-q5km", "Q5_K_M"],
        "qwen4-35b-swift-q4km": ["qwen4-35b-q4km", "Q4_K_M"], "qwen4-35b-swift-q4kxl": ["qwen4-35b-q4kxl", "Q4_K_XL"], "qwen4-35b-swift-q5kxl": ["qwen4-35b-q5kxl", "Q5_K_XL"], "qwen4-35b-swift-q6kxl": ["qwen4-35b-q6kxl", "Q6_K_XL"] };
    assert.deepStrictEqual(STARTS.filter(s => s.file.model === "qwen4-35b-swift").map(s => s.word), Object.keys(swifts));
    for (const [word, [stock, quant]] of Object.entries(swifts)) for (const ctx of ["32768", "262144"]) {
        const [a, b] = [stock, word].map(w => plan(w, { KEYHOLE_CTX: ctx }, repo));
        assert.deepStrictEqual([b.args[0].replaceAll("\\", "/"), b.args.slice(1), b.env], [`models/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-${quant}-00001-of-00002.gguf`, a.args.slice(1), a.env], `${word} ${ctx}`);
    }
    // The files with packings under 4 bits (unsloth's three, and ISTA-DASLab's GSQ-RCO builds, a model of their own on
    // the page) start as UD-IQ4_XS does, flag for flag and variable for variable, each its own file in its place.
    const lows = { "qwen4-35b-q3kxl": "UD-GGUF/Qwen4-35B-A3B-UD-Q3_K_XL", "qwen4-35b-q2kxl": "UD-GGUF/Qwen4-35B-A3B-UD-Q2_K_XL", "qwen4-35b-iq2xxs": "UD-GGUF/Qwen4-35B-A3B-UD-IQ2_XXS",
        ...Object.fromEntries(Object.entries({ q3k: "Q3_K", q3kxl: "Q3_K_XL", q4ks: "Q4_K_S", q3kxxs: "Q3_K_XXS", iq3xxs: "IQ3_XXS", iq3s: "IQ3_S", q2kxl: "Q2_K_XL", iq2s: "IQ2_S" })
            .map(([word, name]) => [`qwen4-35b-gsq-${word}`, `GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-${name}`])) };
    assert.deepStrictEqual(STARTS.filter(s => s.file.model === "qwen4-35b-gsq" || s.file.low).map(s => s.word), Object.keys(lows));
    for (const [word, file] of Object.entries(lows)) for (const ctx of ["32768", "262144"]) {
        const [a, b] = ["qwen4-35b-iq4xs", word].map(w => plan(w, { KEYHOLE_CTX: ctx }, repo));
        assert.deepStrictEqual([b.args[0].replaceAll("\\", "/"), b.args.slice(1), b.env], [`models/Qwen4-35B-A3B-${file}-00001-of-00002.gguf`, a.args.slice(1), a.env], `${word} ${ctx}`);
    }
    // A GSQ-RCO build's second part is the 8-bit file's, by its makers' own path in their repository.
    const q3k = FILES.find(f => f.id === "Qwen4-35B-A3B-GSQ-RCO-Q3_K"), q8 = FILES.find(f => f.id === "Qwen4-35B-A3B-Q8_0");
    assert.deepStrictEqual([q3k.shards[1].sha256, q3k.shards[1].size, q3k.shards[1].at, q3k.family], [q8.shards[1].sha256, q8.shards[1].size, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", "Qwen4-35B-A3B-GSQ-RCO"]);
    // What fits a PC that holds no file of 4 bits (24 GB of RAM, an 8 GB card): RAM keeps each expert of such a file
    // at its own size, so the GSQ-RCO Q3_K build's 12.8 GB of experts fit where slots of its largest expert's size
    // would take 19.5 GB; and the page's tag goes to the nearest of the stock model's files under 4 bits there, to
    // none of them where a file of 4 bits fits (this test's PC of 32 GB with a 16 GB card, below).
    const smallPc = { ram: 24e9, gpu: { bytes: 8 * 2 ** 30 } }, fitsOn = id => fit(FILES.find(f => f.id === id), smallPc).fits;
    assert.deepStrictEqual([fitsOn("Qwen4-35B-A3B-UD-IQ4_XS"), fitsOn("Qwen4-35B-A3B-GSQ-RCO-Q3_K"), fitsOn("Qwen4-35B-A3B-UD-Q2_K_XL"), fastest(smallPc), nearest(smallPc)], [false, true, true, null, "Qwen4-35B-A3B-UD-Q2_K_XL"]);
    assert.deepStrictEqual([ramHolds(q3k.fit, 5e9, true), ramHolds(q3k.fit, ramTakes(q3k.fit, 10240, true), true), ramTakes(q3k.fit, 256, true), ramHolds(q3k.fit, 5e9, false), ramHolds(q8.fit, 5e9, true)],
        [3584, 10240, 256 * 1798144, 2625, Math.floor(5e9 / q8.fit.slot)]); // the engine's own counts of GSQ-RCO Q3_K at 5 GB, each way (results/quants.md)
    // The engine is asked for that (KEYHOLE_RAM_ROOMS=1) only where whole slots of the start's RAM do not hold the experts
    // VRAM lacks: on the small PC, and with RAM set under what whole slots need; not on a PC of 32 GB with a 16 GB card,
    // nor for a file of 4 bits anywhere. A choice of one's own stays.
    const bigPc = { ram: 32e9, gpu: { bytes: 16 * 2 ** 30 } }, xs = FILES.find(f => f.id === "Qwen4-35B-A3B-UD-IQ4_XS");
    assert.deepStrictEqual([ramVars(q3k, smallPc, 0), ramVars(q3k, bigPc, 0), ramVars(q3k, bigPc, 0, { KEYHOLE_RAM_GB: "3" }), ramVars(xs, smallPc, 0), ramVars(q3k, smallPc, 0, { KEYHOLE_RAM_ROOMS: "0" })],
        [{ KEYHOLE_RAM_GB: "14", KEYHOLE_RAM_ROOMS: "1" }, { KEYHOLE_RAM_GB: "14" }, { KEYHOLE_RAM_GB: "3", KEYHOLE_RAM_ROOMS: "1" }, { KEYHOLE_RAM_GB: String(fit(xs, smallPc).ram) }, { KEYHOLE_RAM_GB: "14" }]);
    assert.deepStrictEqual([fit(q3k, smallPc).rooms, fit(q3k, bigPc).rooms], [true, false]);
    assert.deepStrictEqual([ud.args[0].replaceAll("\\", "/"), ud.args.slice(2).join(" "), ud.env.KEYHOLE_HALVES, ud.env.KEYHOLE_KV16, ud.env.KEYHOLE_WARM],
        ["models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "--ctx 262144 --ram-gb 16", "0", "1", "share"]);
    // This PC's defaults (app/fit.mjs): what a start that names no RAM locks, and the recommended file.
    await until(s => s.app.pc, "this PC's parts");
    const autoRam = (word, ctx = 0) => fit(STARTS.find(s => s.word === word).file, state.app.pc, ctx).ram;
    assert.ok(autoRam("qwen") >= 8 && autoRam("qwen") <= 28 && state.app.fits.byFile["Qwen4-35B-A3B-UD-Q5_K_M"].context <= 131072, JSON.stringify(state.app.fits.byFile["Qwen4-35B-A3B-UD-Q5_K_M"]));
    if (state.app.pc.ram > 30e9 && state.app.pc.gpu?.bytes > 16e9) assert.deepStrictEqual([state.app.fits.fastest, state.app.fits.nearest], ["Qwen4-35B-A3B-UD-IQ4_XS", "Qwen4-35B-A3B-UD-Q5_K_M"]); // a PC as the records' (32 GB, a 16 GB card)
    // The auto context by card: Qwen4-35B-A3B's full keys within what the budget leaves beside its other parts, 49,152 on
    // an 8 GB card; 131,072 on 12 and 16 GB ones; the shortest, 32,768, where the card is not read (its room is not known:
    // a 16 GB card's reckoning in its place gave an 8 GB laptop 131,072, which does not load there); Flash-Next's by its
    // share alone.
    const pcOf = gib => ({ ram: 32e9, gpu: gib ? { bytes: gib * 2 ** 30 } : null }), auto = (id, gib) => fit(FILES.find(f => f.id === id), pcOf(gib)).context;
    assert.deepStrictEqual([8, 12, 16, 0].map(gib => auto("Qwen4-35B-A3B-UD-IQ4_XS", gib)), [49152, 131072, 131072, 32768]);
    assert.deepStrictEqual([8, 16].map(gib => auto("Qwen4-35B-A3B-UD-Q5_K_M", gib)).concat(auto("Qwen3.8-Flash-Next-IQ4_NL", 16)), [49152, 131072, 131072]);
    // The settings hold one context, the last start's, and every file's figures are at it, up to the longest the file takes:
    // after a start at 524,288 the 8-bit file's are those of 262,144 (they said 17 GB from the drive for 11) and
    // Flash-Next's those of 131,072.
    const after = fits(pcOf(16), 524288).byFile, own512 = { "Qwen4-35B-A3B-UD-IQ4_XS": 524288, "Qwen4-35B-A3B-Q8_0": 262144, "Qwen3.8-Flash-Next-IQ4_NL": 131072 };
    for (const [id, ctx] of Object.entries(own512)) assert.deepStrictEqual([after[id].full, after[id]], [ctx, fit(FILES.find(f => f.id === id), pcOf(16), ctx)], id);
    // An integrated GPU's memory is the PC's RAM: with every expert in it only what the load needs beside them is locked
    // (two layers' experts and 1 GB: 2 GB of UD-IQ4_XS, 3 of the 8-bit file; and at 524,288 the old positions' keys and
    // values, 11), not all that is free or 8 GB (a Radeon 890M in a PC of 96 GB, whose budget the engine reads as 50 GB
    // where the kernel gives 1 GB of VRAM); and what it takes is no longer there to lock.
    const iq4 = FILES.find(f => f.id === "Qwen4-35B-A3B-UD-IQ4_XS"), own = (ram, bytes, integrated = true, file = iq4, ctx = 0) => { const f = fit(file, { ram, gpu: { bytes, integrated } }, ctx); return [f.ram, f.context, f.fits]; };
    assert.deepStrictEqual([own(99.9e9, 54e9), own(99.9e9, 50.2e9, true, iq4, 524288), own(99.9e9, 54e9, true, FILES.find(f => f.id === "Qwen4-35B-A3B-Q8_0")), own(99.9e9, 2 ** 30, false), own(33e9, 11.5e9)],
        [[2, 131072, true], [11, 131072, true], [3, 131072, true], [19, 32768, true], [10, 98304, false]]);
    // A laptop of 16 GB with an 8 GB card (an RTX 3070 Laptop GPU's). Where its card is not read, no file is said to fit
    // or not, the context is the shortest and the RAM default all it leaves the engine. A read card's count follows the
    // VRAM other programs hold on it (gpu.others, in place of the 1.0 GB the records' card had: 1,118 where they are not
    // measured, 1,705 where they hold none, for the 1,746 its load held), and this PC's own last load of the file at that
    // context where there is one (`fitHere`). Its 10 GB hold UD-IQ2_XXS's 10,240 experts (9.5 GB): that file fits, by its
    // experts alone, with nothing from the drive; and with one file that fits, no tag (a tag compares).
    const laptop = others => ({ ram: 15.7 * 2 ** 30, gpu: { bytes: 8 * 2 ** 30, ...(others != null && { others }) } }), iq2 = FILES.find(f => f.id === "Qwen4-35B-A3B-UD-IQ2_XXS");
    const unread = fit(iq4, { ram: 15.7 * 2 ** 30, gpu: null });
    assert.deepStrictEqual([unread.fits, unread.drive, unread.loaded, unread.context, unread.ram], [null, null, null, 32768, 10]);
    assert.deepStrictEqual([fit(iq4, laptop()).loaded, fit(iq4, laptop(0)).loaded, fitHere(iq4, laptop(0), 0, { "qwen4-35b-iq4xs 49152": { vram: 1746, when: 1 } }).loaded, fitHere(iq4, laptop(0), 0, { "qwen4-35b-iq4xs 49152": { vram: 1746, when: 1 } }).seen],
        [1118, 1705, 1746, 1]);
    assert.deepStrictEqual([fit(iq2, laptop(0)).fits, fit(iq2, laptop(0)).drive, fit(iq4, laptop(0)).fits, fastest(laptop(0)), nearest(laptop(0))], [true, 0, false, null, null]);
    // The context and the RAM that an earlier version settled from Flash-Next's file at its first open, before any file
    // was chosen, are put back to auto (once, at the next open: app.mjs); a pair that is not that one stays as it was set.
    const flash = FILES.find(f => f.id === "Qwen3.8-Flash-Next-IQ4_NL"), pc16 = { ram: 32 * 2 ** 30, gpu: { bytes: 16 * 2 ** 30 } };
    const settled = { context: fit(flash, pc16).context, ramGb: fit(flash, pc16, fit(flash, pc16).context).ram };
    assert.deepStrictEqual([settled, earlierFigures(settled, pc16), earlierFigures({ ...settled, ramGb: 20 }, pc16), earlierFigures({ ...settled, context: 65536 }, pc16), earlierFigures({ context: 0, ramGb: null }, pc16), earlierFigures(settled, null)],
        [{ context: 131072, ramGb: 21 }, { context: 0, ramGb: null }, null, null, null, null]);
    // What to do after an engine that ended by itself, by its log's last words (engine/advice.mjs): out of VRAM, with the
    // figure 1 GB under what the experts took (this load's count, else the records' on a 16 GB card scaled to this one,
    // else the cap set); the GPU lost; a wrong file; and words of no known cause, which give none.
    const oom = "wgpu error: Validation Error; In Device::create_buffer; Not enough memory left.", card16 = { ram: 32 * 2 ** 30, gpu: { bytes: 16 * 2 ** 30 } };
    assert.deepStrictEqual([advice(oom, { pc: card16, file: iq4 }), advice(oom, { pc: card16, file: iq4, load: { vram: 5000 } }), advice(oom, { settings: { vramGb: 9 }, pc: card16, file: iq4 })].map(a => [a.cause, /to ([\d.]+) GB/.exec(a.says)?.[1]]),
        [["vram", "9"], ["vram", "7.5"], ["vram", "8"]]);
    assert.deepStrictEqual(["error: the GPU stopped answering (ERROR_DEVICE_LOST): its driver reset it", "reading an event: ERROR_DEVICE_LOST", "panicked at src\\qwen4\\open.rs:236:9: the warm-up trace is from another model",
        "error: no Vulkan GPU was found", "index out of bounds: the len is 11 but the index is 11", ""].map(w => advice(w)?.cause ?? null), ["lost", "lost", "file", "vulkan", null, null]);
    // The home folder in what the host logs is ~ (app/logs.mjs, `tilde`): its forms on Windows and Linux, another user's
    // folder of a longer name left as it is.
    assert.deepStrictEqual([tilde("at D:\\Home\\Ann\\Keyhole\\app\\x.mjs:3:4", "D:\\Home\\Ann"), tilde("file:///d:/home/ann/Keyhole", "D:\\Home\\Ann"), tilde("D:\\Home\\Anna\\x", "D:\\Home\\Ann"), tilde("/home/ann/x /home/anna", "/home/ann")],
        ["at ~\\Keyhole\\app\\x.mjs:3:4", WINDOWS ? "file:///~/Keyhole" : "file:///d:/home/ann/Keyhole", "D:\\Home\\Anna\\x", "~/x /home/anna"]);
    // A run's mark (app/logs.mjs, `lastRun`): none at the first start; one left by a run that did not close is said at the
    // next with its kept log; a run that closed removes it.
    const runMark = path.join(home, "marks", "app.running");
    const firstRun = lastRun(runMark, null), secondRun = lastRun(runMark, crashLog);
    runClosed(runMark);
    assert.deepStrictEqual([firstRun, secondRun.log, typeof secondRun.since, lastRun(runMark, null)], [null, crashLog, "number", null]);
    // Linux's RLIMIT_MEMLOCK as /proc/self/limits gives it (app/checks.mjs, `memlock`).
    assert.deepStrictEqual([memlock("Max locked memory         8388608              8388608              bytes"), memlock("Max locked memory         unlimited            unlimited            bytes"), memlock("")], [8388608, Infinity, null]);
    // The last run that did not close: the page is told when it began and where its log is kept, under Keyhole's folder;
    // Open the log opens that file on this PC, and Dismiss puts the notice away. No other path is opened.
    assert.deepStrictEqual(state.app.crashed, { since: crashSince, log: path.join("results", "cache", "logs", "app-2026-12-18-120000.log") });
    assert.deepStrictEqual([await post("/api/app/open-log", { which: "last" }), (await post("/api/app/open-log", { which: crashLog })).status, shown], [{ status: 200 }, 400, [[crashLog, true]]]);
    await post("/api/app/crash-seen");
    await until(s => s.app.crashed === null, "the notice put away");
    assert.strictEqual((await post("/api/app/open-log", { which: "last" })).status, 404);
    const at = new URL(host.url).port;
    const raw = (route, headers, body = "{}") => new Promise(resolve => { const req = http.request({ host: "127.0.0.1", port: at, method: "POST", path: route, headers: { host: `127.0.0.1:${at}`, "content-type": "application/json", ...headers } }, res => { res.resume(); res.on("end", () => resolve(res.statusCode)); }); req.end(body); });
    for (const route of ["/api/app/start", "/api/app/stop", "/api/app/restart", "/api/app/pick", "/api/app/folder", "/api/app/settings"]) {
        assert.strictEqual(await raw(route, {}), 401, route + " without the token");
        assert.strictEqual(await raw(route, { authorization: "Bearer " + host.token, origin: "https://evil.example" }), 403, route + " from another site");
    }
    assert.deepStrictEqual(await post("/api/send", { text: "hello" }), { status: 409, error: "the engine is not running: start it first" });

    // 2. A value is data. Each choice is checked by its rule and refused otherwise; nothing reaches a script, and no
    // command in a value runs (bash would run `a[$(...)]` in code.sh's arithmetic on the context, were it let through).
    const mark = path.join(home, "PWNED");
    // The first open settles nothing before a file is chosen: the context and the RAM stay "auto", for each start to
    // reckon from its own file (app.mjs, `forgetEarlierFigures`); the default mode is UD-IQ4_XS's. Before, Flash-Next's
    // figures were written here (a context of 131,072 and 21 GB of RAM on a PC of 32 GB with a 16 GB card) and kept for
    // whatever file was started after.
    await until(() => fs.existsSync(path.join(home, "settings", "settings.json")) && JSON.parse(fs.readFileSync(path.join(home, "settings", "settings.json"), "utf8")).fixed?.length, "the first open's settings");
    const before = fs.readFileSync(path.join(home, "settings", "settings.json"), "utf8");
    assert.deepStrictEqual(["mode", "context", "ramGb", "fixed"].map(key => JSON.parse(before)[key]), ["qwen4-35b-iq4xs", 0, null, ["figures"]], before);
    const bad = [{ mode: "qwen; touch " + mark }, { mode: "$(touch " + mark + ")" }, { mode: "qwen", context: "32768; touch " + mark }, { mode: "qwen", context: `a[$(touch ${mark})]` }, { mode: "qwen", context: 12345 }, { mode: "qwen", context: 262144 },
        { mode: "qwen4-35b-exact", context: 524288 }, { mode: "qwen4-35b", context: 524288 },
        { mode: "qwen", effort: "$(touch " + mark + ")" }, { mode: "qwen", folder: "relative/folder" }, { mode: "qwen", folder: path.join(home, "no such folder") }, { mode: "qwen", folder: work + "\n" }, { mode: "nothing" }];
    for (const b of bad) assert.strictEqual((await post("/api/app/start", { folder: work, ...b })).status, 400, JSON.stringify(b));
    for (const set of [{ context: "65536 && touch x" }, { effort: ["low"] }, { look: "<b>" }, { asks: "yes" }, { nothing: 1 }, { folder: "C:" }]) assert.strictEqual((await post("/api/app/settings", { set })).status, 400, JSON.stringify(set));
    await sleep(300);
    assert.deepStrictEqual([fs.existsSync(mark), starts().length, state.app.phase, fs.readFileSync(path.join(home, "settings", "settings.json"), "utf8")], [false, 0, "idle", before]); // the settings untouched
    // A context of 262,144 is Qwen4-35B-A3B's alone (above: refused for qwen), with its keys and values in 16 bits there;
    // 524,288 its exact modes' of the files in 4 to 6 bits alone (above: refused for the 8-bit file, in both its modes).
    assert.deepStrictEqual(["qwen", "qwen4-35b-q4", "qwen4-35b-iq4xs", "qwen4-35b-unc", "qwen4-35b-swift", "qwen4-35b-swift-q6kxl", "qwen4-35b-exact", "qwen4-35b-unc-q8", "qwen4-35b-swift-exact", "qwen4-35b"].map(word => state.app.contextsOf[word].at(-1)),
        [131072, 524288, 524288, 524288, 524288, 524288, 262144, 262144, 262144, 262144]);
    assert.deepStrictEqual([131072, 262144].map(n => plan("qwen4-35b-exact", { KEYHOLE_CTX: String(n) }, repo).env.KEYHOLE_KV16), [undefined, "1"]);
    assert.deepStrictEqual(["KEYHOLE_KV16", "KEYHOLE_KVRAM"].map(name => plan("qwen4-35b-iq4xs", { KEYHOLE_CTX: "524288" }, repo).env[name]), ["1", "1"]);
    // Past 131,072 Qwen4-35B-A3B's exact modes keep the old positions' keys and values in RAM (KEYHOLE_KVRAM), unless the
    // settings' switch says 0; the never-waiting mode does not (here an empty file stands in for the one made on this PC).
    const made = STARTS.find(s => s.word === "qwen4-35b-q4").file, stand = path.join(home, "kvram-models");
    fs.mkdirSync(path.join(stand, made.folder), { recursive: true });
    fs.writeFileSync(path.join(stand, made.folder, made.shards[0].name), "");
    assert.deepStrictEqual([["131072"], ["262144"], ["262144", "0"]].map(([n, set]) => plan("qwen4-35b-q4", { KEYHOLE_CTX: n, KEYHOLE_MODELS: stand, ...(set && { KEYHOLE_KVRAM: set }) }, repo).env?.KEYHOLE_KVRAM)
        .concat(["qwen4-35b-iq4xs", "qwen4-35b-exact", "qwen4-35b"].map(word => plan(word, { KEYHOLE_CTX: "262144" }, repo).env.KEYHOLE_KVRAM)), [undefined, "1", "0", "1", "1", undefined]);
    // With the drafting head, Qwen4-35B-A3B's words keep its drafts by rejection sampling where a reply's text is drawn
    // (KEYHOLE_REJECT), unless the environment says 0; without the head the switch is not set, nor never waiting, nor
    // for Flash-Next.
    fs.writeFileSync(path.join(stand, made.folder, "mtp-Qwen4-35B-A3B-Q8_0.gguf"), "");
    assert.deepStrictEqual([{}, { KEYHOLE_REJECT: "0" }, { KEYHOLE_HEAD: "0" }].map(set => plan("qwen4-35b-q4", { KEYHOLE_MODELS: stand, ...set }, repo).env.KEYHOLE_REJECT)
        .concat(["qwen4-35b", "qwen"].map(word => plan(word, { KEYHOLE_MODELS: stand }, repo).env?.KEYHOLE_REJECT)), ["1", "0", undefined, undefined, undefined]);
    // Each model's LoRA adapter reaches its own modes' starts alone: an adapter for the other's tensors would stop the load.
    assert.deepStrictEqual(["qwen", "qwen4-35b-q4"].map(word => launch({ lora: "F.gguf", lora35: "Q.gguf" }, word).env.KEYHOLE_LORA), ["F.gguf", "Q.gguf"]);

    // 2b. code.sh's dry line (KEYHOLE_DRY: what would run, and nothing runs) for every word, and for none: KEYHOLE_MCP,
    // which gives Claude Code an MCP server in code.sh's second half, changes nothing in it.
    // Run without blocking: the host answers in this process, and a wait of many seconds in spawnSync let its idle
    // keep-alive sockets expire under the next call, which then failed with ECONNRESET.
    const dry = (word, more = {}) => new Promise(resolve => execFile(gitBash(), [path.join(repo, "code.sh"), ...(word ? [word] : [])], { cwd: work, encoding: "utf8", env: shellEnv(gitBash(), { KEYHOLE_DRY: "1", ...more }) },
        (error, stdout, stderr) => resolve([stdout, stderr, error ? (typeof error.code === "number" ? error.code : 1) : 0])));
    for (const word of [...state.app.modes.map(m => m.word), ""]) assert.deepStrictEqual(await dry(word, { KEYHOLE_MCP: "fake" }), await dry(word), word || "no word");
    assert.deepStrictEqual(await dry("qwen"), ["bash code.sh models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf engine/fixtures/qwen-warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0 --\n", "", 0]);

    // 2c. A start that fails inside the app ends as a start that could not begin: its error is the page's words, the rig is
    // free, and the host goes on. The settings' file refused at the start's first step; then the engine's log that cannot
    // be opened, once the rig is taken.
    refusing = true;
    assert.deepStrictEqual(await post("/api/app/start", { mode: "qwen", folder: work }), { status: 200 });
    await until(s => s.app.phase === "ended", "the failed start");
    refusing = false;
    assert.match(state.app.why, /^the app could not start the engine: EPERM: operation not permitted, rename/);
    const logKept = fs.existsSync(log) && (fs.renameSync(log, log + ".kept"), true);
    fs.mkdirSync(log, { recursive: true }); // a folder where the engine's log goes: it cannot be opened
    assert.deepStrictEqual(await post("/api/app/start", { mode: "qwen", folder: work }), { status: 200 });
    await until(s => s.app.phase === "ended" && /^the app could not start the engine: EISDIR/.test(s.app.why), "the start whose log cannot be opened");
    assert.deepStrictEqual([fs.existsSync(lock), starts().length, (await post("/api/app/check")).status], [false, 0, 200]);
    fs.rmdirSync(log);
    if (logKept) fs.renameSync(log + ".kept", log);
    // And a failure that nothing caught (a promise rejected with no one waiting for it) is the log's line, not the app's
    // end: app/main.mjs turns that on (app/logs.mjs).
    const steadied = spawnSync(process.execPath, ["--input-type=module", "-e", `import { steady } from ${JSON.stringify(new URL("../logs.mjs", import.meta.url).href)}; steady(); `
        + `Promise.reject(new Error("nobody waited for this")); setTimeout(() => console.log("still here"), 100);`], { encoding: "utf8" });
    assert.deepStrictEqual([steadied.status, steadied.stdout.trim(), /a failure that nothing caught; the app goes on: Error: nobody waited for this/.test(steadied.stderr)], [0, "still here", true], steadied.stderr);

    // 2d. A folder or a file the settings name, on a drive that is not plugged in: the setting keeps it, the page is told it
    // is not there, nothing is downloaded or started in its place, and it is used again once it is back.
    const away = path.join(home, "external models");
    fs.mkdirSync(away);
    await post("/api/app/settings", { set: { models: away } });
    fs.renameSync(away, away + " (unplugged)");
    await post("/api/app/settings", { set: { look: "dark" } }); // any change: the settings are written, and the page told
    await until(s => s.app.absent?.length === 1, "the folder said to be absent");
    const awayWords = `${away} is not there: plug in its drive, or choose another folder for the models`;
    assert.deepStrictEqual([state.app.absent, state.app.starts.qwen.error, await post("/api/app/download", { file: "Qwen3.8-Flash-Next-IQ4_NL" })],
        [[{ key: "models", path: away }], `${away} is not there: plug in its drive, or choose another in the settings`, { status: 409, error: awayWords }]);
    assert.deepStrictEqual([JSON.parse(fs.readFileSync(settings.file, "utf8")).models, store(settings.file).get().models, store(settings.file).absent()], [away, away, [{ key: "models", path: away }]]);
    await post("/api/app/start", { mode: "qwen", folder: work });
    await until(s => s.app.phase === "ended" && s.app.why.startsWith(away), "the start refused");
    assert.strictEqual(starts().length, 0);
    fs.renameSync(away + " (unplugged)", away);
    await post("/api/app/settings", { set: { look: "dark" } });
    await until(s => !s.app.absent.length && !s.app.starts.qwen.error, "the folder back");
    await post("/api/app/settings", { set: { models: null } });
    // The settings' file alone: the working folder and a LoRA adapter not there are kept too (a file of one's own was
    // already). A file that is damaged, of a later version, or that held a value refused, is kept as it was beside it
    // (the same copy at each read of the same file) before anything is written over it, and the page is told.
    const box = path.join(home, "settings-box"), boxed = path.join(box, "settings.json"), gone = path.join(home, "gone");
    fs.mkdirSync(box);
    fs.writeFileSync(boxed, JSON.stringify({ v: 2, folder: gone, lora: path.join(gone, "a.gguf"), effort: "high" }));
    assert.deepStrictEqual([store(boxed).get().folder, store(boxed).get().lora, store(boxed).absent().map(a => a.key), store(boxed).trouble()], [gone, path.join(gone, "a.gguf"), ["folder", "lora"], null]);
    const good = { v: 2, mode: "qwen4-35b-q5km", effort: "high", port: 8099, lan: true, lanKey: "A".repeat(32) };
    for (const [what, text, aside, said, read] of [
        ["cut short", JSON.stringify(good).slice(0, 40), "settings.json.bad", /^The settings file could not be taken whole: it was damaged, so Keyhole started with its default settings\. The file as it was is kept as .*settings\.json\.bad\.$/, ["qwen4-35b-iq4xs", 8080]],
        ["zeros", "\0".repeat(200), "settings.json.bad-2", /it was damaged/, ["qwen4-35b-iq4xs", 8080]],
        ["a later version's", JSON.stringify({ ...good, v: 3, newer: { x: 1 } }), "settings.json.v3", /it was written by a later version of Keyhole \(its form 3\), and only the settings this version knows were read\./, ["qwen4-35b-q5km", 8099]],
        ["a port as text", JSON.stringify({ ...good, port: "8099" }), "settings.json.bad-3", /it held values this version of Keyhole does not take \(the engine's port\), which have their defaults now/, ["qwen4-35b-q5km", 8080]],
    ]) {
        fs.writeFileSync(boxed, text);
        const s1 = store(boxed);
        assert.deepStrictEqual([s1.trouble().kept, said.test(s1.trouble().says), [s1.get().mode, s1.get().port], fs.readFileSync(path.join(box, aside), "utf8")], [path.join(box, aside), true, read, text], what);
        assert.strictEqual(store(boxed).trouble().kept, path.join(box, aside), what); // read again: the same copy
        s1.set({ look: "light" });
        assert.deepStrictEqual([JSON.parse(fs.readFileSync(boxed, "utf8")).v, fs.readFileSync(path.join(box, aside), "utf8"), store(boxed).trouble(), fs.readdirSync(box).some(f => f.endsWith(".part"))], [2, text, null, false], what);
    }

    // 3. A start: the scripts take the rig (the scratch copy's own lock), start the engine with the mode's flags and
    // the context as chat.sh has them, and the chat window works on it. The choices are kept for the next start.
    let t0 = Date.now();
    assert.deepStrictEqual(await post("/api/app/start", { mode: "qwen", effort: "xhigh", context: 65536, folder: other }), { status: 200 });
    assert.strictEqual((await post("/api/app/start", { mode: "qwen", folder: other })).status, 409); // one engine at a time
    await until(s => s.app.phase === "ready" && s.status.ready, "the engine to answer");
    const ready1 = Date.now() - t0, [first] = starts();
    assert.deepStrictEqual([first.args.slice(1).join(" ").replace(/^\S+/, "WARM"), first.env.KEYHOLE_CTX, fs.existsSync(path.join(lock, "who"))],
        [`WARM --ctx 65536 --ram-gb ${autoRam("qwen", 65536)} --no-wait 0 --port ${free} --ctx 65536`, "65536", true]);
    assert.match(first.args[0], /models[\\/]Qwen3\.8-Flash-Next-GGUF[\\/]Qwen3\.8-Flash-Next-IQ4_NL-00001-of-00002\.gguf$/);
    // The engine's process id, as code.sh read it (here that of `env`, which starts the scripted engine, or of node).
    assert.deepStrictEqual([state.status.room, state.folder, state.effort, state.app.engine > 0, state.app.ran.mode], [65536, fs.realpathSync(other), "xhigh", true, "qwen"]);
    assert.strictEqual(state.chat.folder, fs.realpathSync(other)); // the conversation with nothing said yet moved with the tools: its first message is not "held" in the folder the host opened in
    assert.deepStrictEqual(Object.fromEntries(Object.entries(JSON.parse(fs.readFileSync(path.join(home, "settings", "settings.json"), "utf8"))).filter(([key]) => ["v", "mode", "effort", "context", "folder"].includes(key))),
        { v: 2, mode: "qwen", effort: "xhigh", context: 65536, folder: fs.realpathSync(other) });
    assert.deepStrictEqual(await post("/api/send", { text: "hello" }), { status: 200 });
    await until(s => !s.busy && s.chat.items.at(-1)?.t === "text", "the reply");
    assert.strictEqual(state.chat.items.at(-1).text, "(the script is over)");
    // The panels' memory and loads: this PC's parts (read once), and twice a second what the engine's process holds and
    // puts on the PC: on Windows what the engine's `watch` says (the scripted engine's made-up figures, fake.mjs), on
    // Linux the kernel's files (the scripted engine's node, whose resident set is some MB). The loads' graphs begin with
    // the load, a sample each 0.5 s.
    await until(s => s.app.pc && s.app.usage && s.app.hw?.gpu.length >= 2, "this PC's parts, the engine's memory and its loads");
    assert.deepStrictEqual([state.app.pc.cpu.threads > 0, state.app.pc.ram > 0, state.app.usage.total === state.app.pc.ram, state.app.usage.used > 0, state.app.hw.points],
        [true, true, true, true, 120]);
    if (WINDOWS) assert.deepStrictEqual([state.app.usage.ram, state.app.usage.vram, state.app.usage.card, state.app.hw.gpu.every(v => v >= 0 && v <= 100)], [WATCH.ram, WATCH.vram, WATCH.card, true]);
    else assert.ok(state.app.usage.ram > 1e6 && state.app.usage.ram < 2e9, `the engine's resident set: ${state.app.usage.ram}`);
    {
        const [sampled, from] = [state.app.usage.at, Date.now()];
        await until(s => s.app.usage.at !== sampled, "the next sample");
        assert.ok(Date.now() - from < 1500, `a sample every 0.5 s: the next came ${Date.now() - from} ms later`);
    }

    // 4. Stop: the engine's process is gone, the rig is free, and the log says it was stopped.
    t0 = Date.now();
    await post("/api/app/stop");
    await until(s => s.app.phase === "idle", "the stop");
    const stopped1 = Date.now() - t0; // said only once the engine's process is gone
    assert.deepStrictEqual([alive(first.pid), fs.existsSync(lock), state.status.ready, state.status.state, fs.readFileSync(log, "utf8").trim().split("\n").at(-1)], [false, false, false, "Not started", "the engine was stopped"]);
    assert.strictEqual((await post("/api/send", { text: "anyone?" })).status, 409);

    // 5. A restart with another mode: the first engine is stopped before the second starts, with the exact mode's head.
    await post("/api/app/start", { mode: "qwen", context: 32768, folder: other });
    await until(s => s.app.phase === "ready" && s.status.ready, "the engine to answer");
    // Exact mode without its drafting head's file starts without it (the same text, slower) and names it as lacking;
    // with the file there, it drafts with it.
    const headFile = path.join(repo, "models", "Qwen3.8-Flash-Next-GGUF", "mtp-Qwen3.8-Flash-Next-Q4_0.gguf");
    assert.deepStrictEqual(["args", "used", "without"].map(key => { const p = plan("qwen-exact", {}, repo); return key === "args" ? p.args.includes("--head") : p[key]; }),
        [false, [], ["mtp-Qwen3.8-Flash-Next-Q4_0", "mmproj-Qwen3.8-Flash-Next-Q8_0"]]);
    fs.mkdirSync(path.dirname(headFile), { recursive: true });
    fs.writeFileSync(headFile, "");
    assert.deepStrictEqual(state.app.starts["qwen-exact"].without, ["mtp-Qwen3.8-Flash-Next-Q4_0", "mmproj-Qwen3.8-Flash-Next-Q8_0"]); // as the page was last told
    t0 = Date.now();
    await post("/api/app/restart", { mode: "qwen-exact", context: 32768, folder: other });
    await until(s => s.app.phase === "ready" && s.app.ran.mode === "qwen-exact" && s.status.ready, "the restarted engine to answer");
    const restarted = Date.now() - t0, [, second, third] = starts();
    assert.deepStrictEqual([alive(second.pid), alive(third.pid), third.args.includes("--no-wait"), third.args[third.args.indexOf("--head") + 1].endsWith("mtp-Qwen3.8-Flash-Next-Q4_0.gguf"), state.app.starts["qwen-exact"].without],
        [false, true, false, true, ["mmproj-Qwen3.8-Flash-Next-Q8_0"]]);
    fs.rmSync(headFile);
    // 5b. Another model's mode, qwen4-35b-exact: its own 8-bit file and warm-up's twin, exact (no never-waiting flag; no
    // head here, where its file is not), the experts' VRAM not mapped for the CPU, with the context, the RAM and the shed
    // mark the Qwen words have.
    await post("/api/app/restart", { mode: "qwen4-35b-exact", context: 32768, folder: other });
    await until(s => s.app.phase === "ready" && s.app.ran.mode === "qwen4-35b-exact" && s.status.ready, "the restarted engine to answer");
    const q35 = starts().at(-1);
    assert.match(q35.args[0], /models[\\/]Qwen4-35B-A3B-GGUF[\\/]Qwen4-35B-A3B-Q8_0-00001-of-00002\.gguf$/);
    assert.deepStrictEqual([q35.args.slice(1).join(" "), q35.env.KEYHOLE_BAR], [`engine/fixtures/qwen4-35b-warm-wiki-1200.bin --ctx 32768 --ram-gb ${autoRam("qwen4-35b-exact", 32768)} --port ${free} --ctx 32768`, "0"]);
    await post("/api/app/stop");
    await until(s => s.app.phase === "idle", "the stop");

    // 6. An engine that ends by itself: the page is told why, in the log's words, and the rig is free. A reset of the GPU
    // that Windows logged while it ran is said once: a line under the engine's last, in the conversation's log too, and
    // on the page.
    process.env.FAKE_END_MS = "2500";
    await post("/api/app/start", { mode: "qwen", folder: other });
    await until(s => s.app.phase === "ready" && s.status.ready, "the engine to answer");
    assert.deepStrictEqual(state.app.reset, { when: "start", since: null, list: [] });
    await post("/api/send", { text: "before the end" });
    await until(s => !s.busy && s.chat.items.at(-2)?.text === "before the end", "the reply");
    const resetAt = Date.now();
    windowsLog.Application = report({ at: resetAt, id: "a-reset-in-the-check" });
    await until(s => s.app.phase === "ended", "the engine's own end");
    delete process.env.FAKE_END_MS;
    await until(s => s.app.reset?.when === "end" && s.app.reset.list.length === 1, "the reset on the page");
    windowsLog.Application = "";
    for (let i = 0; i < 40 && fs.existsSync(lock); i++) await sleep(50); // chat.sh's own end frees it, within 2 s
    const resetLine = `app: Windows reset the GPU at ${local(resetAt)}: a GPU engine stopped answering (LiveKernelEvent 141)`;
    assert.deepStrictEqual([state.app.why, state.status.state, state.status.ready, fs.existsSync(lock), fs.readFileSync(log, "utf8").trim().split("\n").slice(-2), state.app.reset.list[0].at],
        ["Error: the device was lost", "The engine has stopped", false, false, ["error: the engine has ended", resetLine], resetAt]);
    // What to do, by the log's words (engine/advice.mjs); and the engine's log, opened on this PC from the page.
    assert.match(state.app.advice, /^The GPU's driver reset the GPU while the engine ran/);
    assert.deepStrictEqual([await post("/api/app/open-log", { which: "engine" }), await post("/api/app/open-log", { which: "logs" }), shown.slice(-2)], [{ status: 200 }, { status: 200 }, [[log, true], [log, false]]]);
    const chatLog = path.join(home, "chats", state.chat.id + ".log");
    await until(() => fs.existsSync(chatLog) && fs.readFileSync(chatLog, "utf8").trim().split("\n").at(-1) === resetLine, "the line in the conversation's log");
    // A start that fails before the engine: a file made on this PC that is not here yet, with the way to make it.
    await post("/api/app/start", { mode: "qwen4-35b-q4", folder: other });
    await until(s => s.app.phase === "ended" && /qwen4-35b-q4/.test(s.app.why), "the failed start");
    assert.match(state.app.why, /^qwen4-35b-q4 needs \S+Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002\.gguf, made on this PC from the 8-bit file: the Models page makes it/);
    assert.strictEqual(starts().length, 5);

    // 7. The rig held by another job: the start waits and says who holds it; a stop ends the wait, and its place in the
    // queue goes with it. No engine was started.
    fs.mkdirSync(lock, { recursive: true });
    fs.writeFileSync(path.join(lock, "who"), "a benchmark, since 12:00:00: bash rig.sh bench 170 engine run\n");
    await post("/api/app/start", { mode: "qwen", folder: other });
    await until(s => s.app.phase === "waiting", "the wait for the rig");
    assert.strictEqual(state.app.holder, "a benchmark, since 12:00:00: bash rig.sh bench 170 engine run");
    await sleep(800);
    assert.ok(fs.readdirSync(path.join(repo, "results", "cache", "rig.queue")).length === 1, "a place in the queue while it waits");
    await post("/api/app/stop");
    await until(s => s.app.phase === "idle", "the end of the wait");
    await sleep(300);
    assert.deepStrictEqual([fs.readdirSync(path.join(repo, "results", "cache", "rig.queue")), fs.existsSync(path.join(lock, "who")), starts().length], [[], true, 5]);
    fs.rmSync(lock, { recursive: true });
    // A holder ended with all it had started, or with the PC, frees nothing. Its line names its process and when that
    // process began: one that has been gone for a while (10 s, 0.3 s here) loses its lock to the next waiter, and so does
    // one whose id another process has now (one that began at another time, as after a reboot); one that runs keeps it,
    // as does one whose line, written before the time was added, names its process alone.
    const held = (pid, when) => { fs.mkdirSync(lock, { recursive: true }); fs.writeFileSync(path.join(lock, "who"), `owner, since 12:00:00: serve (process ${pid}${when ? `, began ${when}` : ""})\n`); };
    held(spawnSync(process.execPath, ["-e", ""]).pid);
    const asked7 = Date.now(), rig = await take(repo, { gone: 300 }), mine7 = await began(process.pid);
    assert.ok(Date.now() - asked7 >= 300 && mine7 > 0 && rig.line.endsWith(`: serve (process ${process.pid}, began ${mine7})`), rig.line);
    rig.release();
    assert.strictEqual(fs.existsSync(lock), false);
    held(process.pid, mine7 - 60000); // this process's id, under another start: not this process's lock
    const reused7 = Date.now(), again7 = await take(repo, { gone: 300, signal: AbortSignal.timeout(5000) });
    assert.ok(again7 && Date.now() - reused7 >= 300, "a lock under a process id that another process has now was not cleared");
    again7.release();
    for (const when of [mine7, 0]) {
        held(process.pid, when);
        assert.deepStrictEqual([await take(repo, { gone: 300, signal: AbortSignal.timeout(1500) }), fs.existsSync(path.join(lock, "who"))], [null, true], `began ${when}`);
        fs.rmSync(lock, { recursive: true });
    }

    // 7b. Settings. A further switch is a KEYHOLE_ variable the scripts or the engine know, with a value of plain
    // characters: nothing of the system's (PATH, NODE_OPTIONS, a loader's), nothing a control sets, nothing that a
    // shell would read as more than a word. Each refusal changes nothing.
    const refused = [[{ name: "PATH", value: "C:/evil" }], [{ name: "NODE_OPTIONS", value: "--require=x" }], [{ name: "LD_PRELOAD", value: "x.so" }], [{ name: "KEYHOLE_CTX", value: "8" }], [{ name: "KEYHOLE_SPARE_GB", value: "0.5" }], [{ name: "KEYHOLE_TEXT", value: "1" }],
        [{ name: "KEYHOLE_WRITTEN", value: "0; touch x" }], [{ name: "KEYHOLE_WRITTEN", value: "$(touch x)" }], [{ name: "KEYHOLE_WRITTEN", value: "a b" }], "KEYHOLE_WRITTEN=0", [{ name: "keyhole_written", value: "0" }]];
    for (const value of refused) assert.strictEqual((await post("/api/app/settings", { set: { switches: value } })).status, 400, JSON.stringify(value));
    for (const set of [{ ramGb: ramMost(os.totalmem()) + 1 }, { ramGb: 20.5 }, { vramGb: 9.3 }, { spareGb: 0.3 }, { spareGb: 1.25 }, { think: -1 }, { waitShare: 2 }, { port: 80 }, { head: "no" }, { models: "relative" }, { shed: "8192 $(touch x)" }, { lora: "relative.gguf" }, { lora: other }, { lan: "yes" }, { lanKey: "short" }, { lanKey: "a key with spaces in it" }]) assert.strictEqual((await post("/api/app/settings", { set })).status, 400, JSON.stringify(set));
    assert.deepStrictEqual([state.app.settings.switches, state.app.settings.ramGb, fs.existsSync(mark)], [[], JSON.parse(before).ramGb, false]); // the RAM as the first run settled it
    // Each reaches the engine through the scripts: as a variable of its process, or as a flag after the mode's own; and
    // only at a start of a mode whose engine takes it (app/settings.mjs, `only`). Every such setting set at once here.
    const models = path.join(home, "models");
    fs.mkdirSync(path.join(models, "Qwen3.8-Flash-Next-GGUF"), { recursive: true });
    fs.writeFileSync(path.join(models, "Qwen3.8-Flash-Next-GGUF", "mmproj-Qwen3.8-Flash-Next-Q8_0.gguf"), "");
    const adapter = path.join(models, "an-adapter.gguf");
    fs.writeFileSync(adapter, "");
    const every = [{ name: "KEYHOLE_KV16", value: "1" }, { name: "KEYHOLE_KVRAM", value: "0" }, { name: "KEYHOLE_WRITTEN", value: "0" }, { name: "KEYHOLE_SHED_PIN", value: "0" }, { name: "KEYHOLE_SSD_LOG", value: "ssd.log" }];
    assert.strictEqual((await post("/api/app/settings", { set: { models, ramGb: 20, vramGb: 9, spareGb: 2, think: 1536, head: false, vision: false, draft: 4, waitHeaviest: 2, waitShare: 0.16, shed: 8192, shedWhole: 3, lora: adapter, switches: every, lan: true } })).status, 200);
    // A start's flags after the model and its warm-up, and which of the settings' variables its engine's process had.
    const NAMES = ["KEYHOLE_RAM_GB", "KEYHOLE_THINK", "KEYHOLE_HEAD", "KEYHOLE_VISION", "KEYHOLE_SHED", "KEYHOLE_SHED_WHOLE", "KEYHOLE_LORA", ...every.map(sw => sw.name)];
    const given = start => [start.args.slice(2).join(" ").replace(/--vision .*?mmproj-Qwen3\.8-Flash-Next-Q8_0\.gguf/, "--vision MMPROJ"), NAMES.filter(name => name in start.env)];
    const but = (...names) => NAMES.filter(name => !names.includes(name));
    const between = Date.now(); // and a reset of the GPU while no engine ran, said at this start: its line opens the engine's log
    windowsLog.Application = report({ at: between, id: "a-reset-between-starts" });
    await post("/api/app/start", { mode: "qwen-exact", folder: other });
    await until(s => s.app.phase === "ready" && s.status.ready, "the engine to answer");
    windowsLog.Application = "";
    assert.deepStrictEqual([fs.readFileSync(log, "utf8").split("\n")[0], state.app.reset.when, state.app.reset.list.map(r => r.ids)],
        [`app: Windows reset the GPU at ${local(between)}: a GPU engine stopped answering (LiveKernelEvent 141)`, "start", [["a-reset-between-starts"]]]);
    let set = starts().at(-1);
    assert.deepStrictEqual([...given(set), set.env.KEYHOLE_THINK, set.env.KEYHOLE_WRITTEN, set.env.KEYHOLE_SPARE_GB, set.env.KEYHOLE_LORA, set.args[0].startsWith(models)],
        [`--ctx 32768 --ram-gb 20 --vram-gb 9 --draft 4 --port ${free} --ctx 32768 --shed 8192 --shed-whole 3`, but("KEYHOLE_KVRAM"), "1536", "0", "2", fs.realpathSync.native(adapter), true]); // no head, no pictures, no never-waiting flag
    assert.strictEqual(state.app.stale, false);
    // Other devices on the network: the engine has the key made with the setting, and the addresses they are let in on,
    // the home network's alone (not WSL's or VirtualBox's); the page has where they reach it and why the others are closed.
    const key = state.app.settings.lanKey;
    assert.match(key, /^[A-Za-z0-9_-]{32}$/);
    // Which addresses are a network of other devices' (engine/lan.mjs): a VPN's tunnel, OpenVPN's TAP adapter, VMware's,
    // Docker's and VirtualBox's (whatever their names), Tailscale's shared range, an address no network gave and a public
    // one are not; Wi-Fi and a cable in a private range are, on Linux too. The address shown is one of those, else the PC's name.
    const sorted = addresses({ ...LOOPBACK, wg0: [nic("10.66.0.2", "00:00:00:00:00:00")], "Ethernet 3": [nic("10.8.0.6", "00:ff:6b:2c:11:22")], "Ethernet 6": [nic("192.168.56.1", "0a:00:27:00:00:06")],
        "VMware Network Adapter VMnet8": [nic("192.168.200.1", "00:50:56:c0:00:08")], docker0: [nic("172.17.0.1", "02:42:ac:11:00:01")], wlp3s0: [nic("192.168.0.12", "a4:c3:f0:00:00:01"), { ...nic("fe80::1", "a4:c3:f0:00:00:01"), family: "IPv6" }],
        "Ethernet 7": [nic("100.72.1.2", "9c:6b:00:00:00:07")], "Ethernet 8": [nic("169.254.1.2", "9c:6b:00:00:00:08")], "Ethernet 9": [nic("81.2.69.160", "9c:6b:00:00:00:09")], enp4s0: [nic("172.31.255.2", "9c:6b:00:00:00:0a")] });
    assert.deepStrictEqual([sorted.open.map(a => a.name), sorted.closed.map(a => `${a.name}: ${a.why}`)], [["wlp3s0", "enp4s0"],
        ["wg0: vpn", "Ethernet 3: vpn", "Ethernet 6: virtual", "VMware Network Adapter VMnet8: virtual", "docker0: virtual", "Ethernet 7: vpn", "Ethernet 8: unset", "Ethernet 9: public"]]);
    assert.deepStrictEqual([await address(sorted), await address({ open: [] })], ["192.168.0.12", os.hostname()]);
    const closedHome = [{ address: "172.24.32.1", name: "vEthernet (WSL (Hyper-V firewall))", why: "virtual" }, { address: "169.254.209.10", name: "Ethernet 4", why: "virtual" }];
    assert.deepStrictEqual([set.env.KEYHOLE_LAN_KEY, set.env.KEYHOLE_LAN_AT, state.status.served.lan],
        [key, "192.168.1.23", { url: `http://192.168.1.23:${free}`, key, open: [{ address: "192.168.1.23", name: "Ethernet" }], closed: closedHome, refused: [] }]);
    // This PC's addresses change while the engine runs: another network (the Wi-Fi's in place of the cable's) and a VPN
    // (Tailscale's tunnel). Within a few seconds the engine is given the new address alone, with no start and no word of
    // one, and the page has it; with no network at all, none; then the cable's again. Before, the engine kept the
    // addresses of its start, and other devices were shut out until the setting was turned off and on.
    const ran = starts().length, earlier = lanSaid().length, since = () => lanSaid().slice(earlier);
    adapters = { ...LOOPBACK, "Wi-Fi": [nic("10.0.0.7", "a4:c3:f0:01:02:03")], Tailscale: [nic("100.101.102.103", "00:00:00:00:00:00")], "vEthernet (WSL (Hyper-V firewall))": HOME["vEthernet (WSL (Hyper-V firewall))"] };
    await until(s => s.status.served?.lan?.open?.[0]?.address === "10.0.0.7", "the Wi-Fi's address given to the engine that runs");
    assert.deepStrictEqual([since(), state.status.served.lan.url, state.status.served.lan.closed.map(a => `${a.name}: ${a.why}`), state.app.stale, starts().length],
        [[{ key: true, at: ["10.0.0.7"] }], `http://10.0.0.7:${free}`, ["Tailscale: vpn", "vEthernet (WSL (Hyper-V firewall)): virtual"], false, ran]);
    adapters = LOOPBACK;
    await until(s => s.status.served?.lan?.open?.length === 0, "no address of a network");
    assert.deepStrictEqual(since().at(-1), { key: true, at: [] });
    adapters = HOME;
    await until(s => s.status.served?.lan?.open?.[0]?.address === "192.168.1.23", "the cable's address again");
    assert.deepStrictEqual([since().length, since().at(-1), state.status.served.lan.closed, state.app.stale], [3, { key: true, at: ["192.168.1.23"] }, closedHome, false]);
    await sleep(3500); // the next look finds nothing changed, and tells the engine nothing
    assert.strictEqual(since().length, 3);
    // A new key counts at once too: the engine that runs is given it with the addresses, and no start is asked for. (This
    // check said before that the engine kept the key it was started with, and passed on a moment's state.)
    await post("/api/app/settings", { set: { lanKey: null } });
    await until(s => s.app.settings.lanKey !== key && s.status.served?.lan?.key === s.app.settings.lanKey, "a new key given to the engine that runs");
    assert.deepStrictEqual([/^[A-Za-z0-9_-]{32}$/.test(state.app.settings.lanKey), since().slice(3), state.app.stale], [true, [{ key: true, at: ["192.168.1.23"] }], false]);
    await post("/api/app/settings", { set: { lanKey: key } });
    await until(s => s.status.served?.lan?.key === key && s.app.stale === false, "the key it was started with");
    await post("/api/app/settings", { set: { ramGb: null, vision: null } }); // changed while it runs: said to take effect at the next start
    await until(s => s.app.stale === true, "the settings to be said changed since the start");
    await post("/api/app/restart", { mode: "qwen", folder: other });
    await until(s => s.app.phase === "ready" && s.status.ready && s.app.ran.mode === "qwen", "the restart");
    // The start before it left its lines in results/cache/logs (app/logs.mjs): the log the restart emptied, kept whole.
    const kept = fs.readdirSync(path.join(path.dirname(log), "logs")).filter(f => /^code-\d{4}-\d\d-\d\d-\d{6}(-\d+)?\.log$/.test(f));
    assert.ok(kept.length >= 1 && kept.some(f => fs.readFileSync(path.join(path.dirname(log), "logs", f), "utf8").includes("serving")), JSON.stringify(kept));
    assert.deepStrictEqual(given(starts().at(-1)), [`--ctx 32768 --ram-gb ${autoRam("qwen", 32768)} --no-wait 0 --vision MMPROJ --vram-gb 9 --wait-heaviest 2 --wait-share 0.16 --port ${free} --ctx 32768 --shed 8192 --shed-whole 3`,
        but("KEYHOLE_VISION", "KEYHOLE_HEAD", "KEYHOLE_KVRAM")]); // RAM back to this PC's own (auto, app/fit.mjs) and the pictures to their default; no head, no drafts
    // A setting this mode's engine does not take, changed while it runs, changes nothing of it.
    await post("/api/app/settings", { set: { draft: 5 } });
    await until(s => s.app.settings.draft === 5, "the setting");
    assert.strictEqual(state.app.stale, false);
    await post("/api/app/settings", { set: { draft: 4, ramGb: 20, vision: false } });
    // A start of the other family, every such setting set: what its engine refuses or would not read is left out.
    for (const [mode, line, names] of [
        ["qwen4-35b", `--ctx 32768 --ram-gb 20 --no-wait 0 --vram-gb 9 --wait-heaviest 2 --wait-share 0.16 --port ${free} --ctx 32768 --shed 8192 --shed-whole 3`, but("KEYHOLE_HEAD", "KEYHOLE_LORA", "KEYHOLE_KV16")]]) {
        await post("/api/app/restart", { mode, folder: other });
        await until(s => s.app.phase === "ready" && s.status.ready && s.app.ran.mode === mode, `${mode} to answer`);
        set = starts().at(-1);
        assert.deepStrictEqual(given(set), [line, names], mode);
    }
    assert.strictEqual(set.env.KEYHOLE_SPARE_GB, "2"); // what every engine takes
    await post("/api/app/stop");
    await until(s => s.app.phase === "idle", "the stop");
    // All advanced settings back to their defaults, at once.
    await post("/api/app/settings", { set: Object.fromEntries(state.app.schema.map(item => [item.key, null])) });
    await until(s => s.app.settings.ramGb === null && !s.app.settings.switches.length, "the defaults");
    assert.deepStrictEqual(state.app.schema.map(item => JSON.stringify(state.app.settings[item.key])), state.app.schema.map(item => JSON.stringify(item.default)));
    await post("/api/app/settings", { set: { port: free } });
    assert.strictEqual(state.app.settings.lanKey, key); // kept for the day the setting is on again
    assert.ok(!("KEYHOLE_LAN_KEY" in launch(settings.get()).env));

    // 7c. What this PC has: looked at by itself before the first start (no load kept yet), each line fine or not with
    // what to do. Here the scratch copy has the engine's place filled and no model files.
    await until(s => s.app.checks?.lines && !s.app.checks.busy, "the look at this PC");
    const named = Object.fromEntries(state.app.checks.lines.map(l => [l.what, l]));
    assert.deepStrictEqual([named["Node.js"].ok, named["Git for Windows"].ok, named["The engine"].ok, named["The model files"].ok, named["The model files"].files, typeof named["RAM"].ok !== "undefined"], [true, true, true, false, true, true]);
    assert.match(named["The model files"].says, /^none to start in .+[\\/]models$/); // the scratch copy's folder, whose name has a space
    // The GPU and the CPU as the engine finds them (`keyhole-engine gpu`); the RAM the next start locks, the setting's or
    // this PC's own figure for its file, not a fixed 24 GB; on Windows, what other programs hold of the GPU by the engine's
    // English counters (`keyhole-engine watch --users`), each by its process's name: here the check's own, 2 GB.
    assert.deepStrictEqual([named["The GPU"].ok, named["The GPU"].says, named["The CPU"].ok, named["The CPU"].says],
        [true, "AMD Radeon RX 7900 GRE; 16.9 GB of it for the engine, through Vulkan", true, "AVX-512: the experts in RAM are computed on its fastest path"]);
    assert.match(named["RAM"].says, /^[\d.]+ GB free of [\d.]+; a start of Qwen\S+ locks \d+ GB for experts, (this PC's own figure for it|as set)$/);
    if (WINDOWS) assert.deepStrictEqual([named["Other programs on the GPU"].ok, named["Other programs on the GPU"].says], ["optional", "node 1907 MB"]);
    // No Vulkan GPU: said, with what to install; the CPU's path still said.
    process.env.FAKE_GPU = JSON.stringify({ error: "no Vulkan loader was found", simd: "avx2" });
    await post("/api/app/check");
    await until(s => s.app.checks?.lines && !s.app.checks.busy && s.app.checks.lines.some(l => l.what === "The GPU" && l.ok === false), "the look without a GPU");
    delete process.env.FAKE_GPU;
    const noGpu = Object.fromEntries(state.app.checks.lines.map(l => [l.what, l]));
    assert.deepStrictEqual([noGpu["The GPU"].says, /^Install or update the GPU's driver|^Install the GPU's Vulkan driver/.test(noGpu["The GPU"].todo), noGpu["The CPU"].says],
        ["no Vulkan GPU found: no Vulkan loader was found", true, "AVX2, no AVX-512: the experts in RAM are computed on the AVX2 path"]);
    if (process.platform === "win32") assert.match(named["GPU timeouts"].says, /^(none logged by Windows|\d+ logged by Windows|Windows' log could not)/);
    assert.strictEqual(named["The model files"].todo, "Download one on the Models page, or choose there the folder your model files are in.");
    // The model's file: no load has said what the drive gave it yet (the scripted engine says it only with FAKE_DRIVE);
    // then a load at a fast rate and one at a slow rate, each line made from the engine's log as the load is seen, and
    // kept for the next look. A slow rate is a figure like any other: the line does not call it a fault.
    assert.deepStrictEqual([named["The model's file"].ok, named["The model's file"].says], ["optional", "no load seen yet: each load says the rate the drive gave it, and this line then says it"]);
    const fileLine = () => state.app.checks.lines.find(l => l.what === "The model's file");
    for (const [rate, want] of [["5.6", { what: "The model's file", ok: true, says: "reads at 5.60 GB/s at the last load, qwen", todo: "", files: true }],
        ["3.08", { what: "The model's file", ok: true, says: "reads at 3.08 GB/s at the last load, qwen", todo: "", files: true }]]) {
        process.env.FAKE_DRIVE = rate;
        await post("/api/app/start", { mode: "qwen", folder: other });
        await until(s => s.app.phase === "ready" && s.status.ready && s.app.load?.drive && fileLine().says === want.says, `the line of a load at ${rate} GB/s`);
        assert.deepStrictEqual([fileLine(), state.app.load.drive], [want, { gb: 28.91, file: 102.04, seconds: +(28.91 / rate).toFixed(2), rate: +rate }]);
        await post("/api/app/stop");
        await until(s => s.app.phase === "idle", "the stop");
    }
    delete process.env.FAKE_DRIVE;
    await post("/api/app/check");
    await until(s => s.app.checks?.lines && !s.app.checks.busy && s.app.checks.when > Date.now() - 5000, "a look after the loads");
    assert.deepStrictEqual([fileLine().says, Object.values(JSON.parse(fs.readFileSync(path.join(home, "settings", "loads.json"), "utf8"))).filter(l => l.drive).map(l => l.drive.rate)], ["reads at 3.08 GB/s at the last load, qwen", [3.08]]);

    // 7d. Claude Code on the engine the app runs: code.sh's client half alone (KEYHOLE_SERVED), in the working folder,
    // with the engine's own context; while it is open the chat sends nothing, and when it is closed the chat may again.
    // The terminal here is no window: Git's bash runs code.sh, and a scripted `claude` notes what it was given.
    await post("/api/app/start", { mode: "qwen", effort: "max", context: 65536, folder: other });
    await until(s => s.app.phase === "ready" && s.status.ready, "the engine to answer");
    assert.deepStrictEqual(state.app.claude.open, false);
    process.env.KEYHOLE_MCP = "inherited"; // the app's own environment names a server, and its setting names none: Claude Code gets none
    const claude = async () => {
        for (const file of [claudeSaw, claudeSaw + ".done"]) fs.rmSync(file, { force: true });
        await post("/api/app/claude");
        await until(s => s.app.claude.open, "Claude Code to be open");
        for (let i = 0; i < 200 && !fs.existsSync(claudeSaw); i++) await sleep(50);
        return JSON.parse(fs.readFileSync(claudeSaw, "utf8"));
    };
    const closed = async () => { fs.writeFileSync(claudeSaw + ".done", ""); await until(s => !s.app.claude.open, "Claude Code's terminal to close"); };
    let saw = await claude();
    delete process.env.KEYHOLE_MCP;
    assert.deepStrictEqual([saw.cwd, saw.env.ANTHROPIC_BASE_URL, saw.env.CLAUDE_CODE_MAX_OUTPUT_TOKENS, saw.env.KEYHOLE_MCP, saw.args.slice(0, 3), saw.args.at(-2), saw.args.at(-1)],
        [fs.realpathSync(other), `http://127.0.0.1:${free}`, "16384", undefined, ["--bare", "--model", "keyhole"], "--effort", "max"]);
    const configs = args => args.slice(args.indexOf("--mcp-config") + 1, args.findIndex((a, i) => i > args.indexOf("--mcp-config") && a.startsWith("--")));
    assert.ok(configs(saw.args).length === 1 && configs(saw.args)[0].endsWith("/Key hole/code-mcp.json"), saw.args.join(" ")); // code-mcp.json alone, as before
    assert.deepStrictEqual(await post("/api/send", { text: "hello" }), { status: 409, error: "Claude Code is using the engine: close its terminal first" });
    assert.strictEqual((await post("/api/app/claude")).status, 409); // one at a time
    await closed();
    assert.deepStrictEqual(await post("/api/send", { text: "hello again" }), { status: 200 });
    await until(s => !s.busy && s.chat.items.at(-1)?.t === "text", "the reply");

    // 7e. The setting "MCP servers": a list of names, of the app's own list or of Claude Code's configuration (here a
    // scratch one), each started as soon as it is switched on and ended as soon as it is switched off. The page is told
    // each server's place, kind and state, and of one of the app's own its command and the names of its variables and
    // headers, never their values. The app's own list: a server added by the page's form, by a snippet pasted from a
    // README, edited (a value left empty keeps the one kept), and removed (its switch with it). Claude Code's terminal
    // gets the servers switched on as KEYHOLE_MCP and the app's own list as KEYHOLE_MCP_OWN, and code.sh gives Claude
    // Code one --mcp-config more: app/mcp.mjs `serve` for each server.
    const ownFile = path.join(home, "settings", "mcp-servers.json"), fakeMcp = path.join(path.dirname(fileURLToPath(import.meta.url)), "fake-mcp.mjs");
    const server = name => state.app.mcp.servers.find(s => s.name === name), alive1 = pid => { try { process.kill(pid, 0); return true; } catch { return false; } }; // a look, not a kill
    for (const mcp of ["fake", ["a b"], ["$(touch x)"], [5], ["x".repeat(65)], ["fake", "fake"]]) assert.strictEqual((await post("/api/app/settings", { set: { mcp } })).status, 400, JSON.stringify(mcp));
    assert.deepStrictEqual([state.app.settings.mcp, state.app.mcp.servers.map(s => [s.name, s.source, s.kind, s.on, s.state])], [[], [["fake", "claude", "stdio", false, "off"], ["web", "claude", "http", false, "off"]]]);
    assert.deepStrictEqual(pidsOf(), []); // none started while none is switched on
    await post("/api/app/settings", { set: { mcp: ["fake"] } });
    await until(s => s.app.mcp?.servers.find(x => x.name === "fake")?.state === "ready", "the server switched on, ready");
    const [served] = pidsOf();
    assert.ok(alive1(served), "started at once");
    assert.deepStrictEqual([server("fake").tools, server("fake").offered, server("fake").size > 0], [10, "as is", true]);
    const listed = await post("/api/mcp/tools", { name: "fake" });
    assert.deepStrictEqual([listed.status, listed.tools.length, listed.tools[0].name, listed.tools[0].about], [200, 10, "echo", "Give the text back."]);
    // The app's own list, by the page's form: a program with its variables, kept in the app's data folder beside the
    // settings; the page sees their names alone.
    const added = await post("/api/mcp/save", { server: { name: "own1", kind: "stdio", command: process.execPath, args: [fakeMcp, "small"], env: [{ name: "FAKE_MCP_SECRET", value: "s3cret-value" }, { name: "FAKE_MCP_PIDS", value: pids }] } });
    assert.deepStrictEqual(added, { status: 200, name: "own1" });
    await until(s => s.app.mcp.servers.some(x => x.name === "own1"), "the server added");
    assert.deepStrictEqual([server("own1").source, server("own1").env, server("own1").command, server("own1").on], ["app", ["FAKE_MCP_SECRET", "FAKE_MCP_PIDS"], process.execPath, false]);
    assert.ok(!JSON.stringify(state).includes("s3cret-value"), "no value of a variable reaches the page");
    assert.strictEqual(JSON.parse(fs.readFileSync(ownFile, "utf8")).mcpServers.own1.env.FAKE_MCP_SECRET, "s3cret-value");
    assert.strictEqual((await post("/api/mcp/save", { server: { name: "fake", kind: "stdio", command: "x" } })).status, 200); // the app's own may take a name of Claude Code's: it comes first
    await until(s => s.app.mcp.servers.find(x => x.name === "fake")?.source === "app", "the app's own fake, over Claude Code's");
    assert.deepStrictEqual(server("fake").hides, ["claude"]);
    assert.strictEqual((await post("/api/mcp/remove", { name: "fake" })).status, 200);
    await until(s => s.app.mcp.servers.find(x => x.name === "fake")?.source === "claude" && !s.app.settings.mcp.includes("fake"), "Claude Code's fake again, switched off with the one removed");
    await post("/api/app/settings", { set: { mcp: ["fake", "own1"] } });
    // Edited: renamed, its variable's value left empty, which keeps it; its switch follows the new name.
    assert.deepStrictEqual(await post("/api/mcp/save", { was: "own1", server: { name: "own2", kind: "stdio", command: process.execPath, args: [fakeMcp, "small"], env: [{ name: "FAKE_MCP_SECRET" }, { name: "FAKE_MCP_PIDS" }] } }), { status: 200, name: "own2" });
    await until(s => s.app.settings.mcp.includes("own2") && s.app.mcp.servers.find(x => x.name === "own2")?.state === "ready", "the server renamed, switched on and ready");
    assert.deepStrictEqual(JSON.parse(fs.readFileSync(ownFile, "utf8")).mcpServers.own2.env, { FAKE_MCP_SECRET: "s3cret-value", FAKE_MCP_PIDS: pids });
    assert.strictEqual((await post("/api/mcp/save", { was: "own2", server: { name: "own2", kind: "stdio", command: "x", env: [{ name: "NEW" }] } })).error, "the variable NEW has no value");
    // A snippet pasted from a README: each server taken or refused with why.
    const pasted = await post("/api/mcp/paste", { text: '// from the README\n{"mcpServers": {"pasted": {"command": "node", "args": ["server.js"], "autoApprove": ["all"]}, "keyhole": {"command": "x"},}}' });
    assert.deepStrictEqual(pasted, { status: 200, added: [{ name: "pasted", replaced: false }], refused: [{ name: "keyhole", why: "the name keyhole is the app's own: name the server otherwise" }] });
    assert.deepStrictEqual(JSON.parse(fs.readFileSync(ownFile, "utf8")).mcpServers.pasted, { type: "stdio", command: "node", args: ["server.js"] }); // autoApprove is not kept: every call is asked
    assert.strictEqual((await post("/api/mcp/paste", { text: "{}" })).status, 400);
    // A message with servers switched on: their tools offered; switched off, the server ends at once.
    await post("/api/send", { text: "with servers" });
    await until(s => !s.busy && s.chat.items.at(-2)?.text === "with servers", "the reply");
    await post("/api/app/settings", { set: { mcp: ["own2"] } });
    for (let i = 0; i < 100 && alive1(served); i++) await sleep(50);
    assert.strictEqual(alive1(served), false, "ended when it was switched off");
    await until(s => server("fake")?.state === "off", "the page told");
    await post("/api/app/settings", { set: { mcp: ["fake", "own2"] } });
    saw = await claude();
    const passed = configs(saw.args)[1] && JSON.parse(configs(saw.args)[1]).mcpServers;
    assert.deepStrictEqual([saw.env.KEYHOLE_MCP, saw.env.KEYHOLE_MCP_OWN, configs(saw.args).length, Object.keys(passed), passed.fake.command, passed.fake.args.slice(1, 3), passed.own2.args.slice(-4)],
        ["fake,own2", ownFile, 2, ["fake", "own2"], process.execPath, ["serve", "fake"], ["--of", "2", "--own", ownFile]]); // the app's own Node.js, by its whole path
    assert.match(passed.fake.args[0], /^([A-Z]:)?[\\/].*[\\/]Key hole[\\/]app[\\/]mcp\.mjs$/i); // this checkout's
    await closed();
    await until(s => s.app.mcp.servers.find(x => x.name === "fake")?.state === "ready", "the server switched on again, ready");
    await post("/api/send", { text: "the server again" });
    await until(s => !s.busy && s.chat.items.at(-2)?.text === "the server again", "the reply");
    const again = pidsOf().at(-1);
    assert.ok(again !== served && alive1(again), "started again when switched on again");
    await post("/api/app/stop");
    await until(s => s.app.phase === "idle", "the stop");

    // 8. The host ends (its window closed): the engine is stopped and the rig free before it has ended.
    await post("/api/app/start", { mode: "qwen", folder: work });
    await until(s => s.app.phase === "ready" && s.status.ready, "the engine to answer");
    assert.strictEqual(state.folder, fs.realpathSync(work));
    for (let i = 0; i < 100 && alive1(again); i++) await sleep(50);
    assert.strictEqual(alive1(again), false, "the MCP server ended when the folder changed");
    const last = starts().at(-1);
    t0 = Date.now();
    host.quit();
    await host.ended;
    const quit = Date.now() - t0;
    assert.deepStrictEqual([alive(last.pid), fs.existsSync(lock)], [false, false]);
    if (process.platform === "win32") { // Linux: the look by signal above is the whole of it
        const left = spawnSync("tasklist", ["/FI", `PID eq ${last.pid}`, "/NH"], { encoding: "utf8" }).stdout;
        assert.ok(!left.includes(String(last.pid)), "the engine's process is gone");
    }
    console.log(`ok: ready ${ready1} ms after a start, stopped in ${stopped1} ms, restarted in ${restarted} ms, the host ended in ${quit} ms with its engine stopped`);
} finally {
    stop.abort();
    host.quit();
    await sleep(500);
    process.chdir(os.tmpdir());
    // A process that still holds the scratch folder (a scripted client ending) must not hide what failed above.
    try { fs.rmSync(home, { recursive: true, force: true, maxRetries: 20, retryDelay: 250 }); } catch (e) { console.error(`the scratch folder was left: ${e.code}`); }
}
process.exit(0);
