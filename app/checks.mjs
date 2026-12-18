// What this PC has of what Keyhole needs (docs/setup.md), as one list for the app's page: each line says whether it
// is fine, and if not, what to do. Asked for before the first start, after a start that failed, and whenever the
// person asks. It reads and starts nothing of the model: the model files are the catalog's (app/models/catalog.mjs),
// each here at its size, and the extras each start would use are those app/engine/modes.mjs names.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { engineExe } from "./common.mjs";
import { plan } from "./engine/modes.mjs";
import { FILES, ITEMS, MODELS, STARTS } from "./models/catalog.mjs";
import { present } from "./models/download.mjs";

const FILE = "The model's file";

/** The line of the model's file, from `last`: the latest load that said what the drive gave it ({ word, rate, file }:
 *  its launcher word, its rate, the file's GB), or null before any. The rate is a figure only: it is not judged. */
export function fileLine(last) {
    if (!last) return { what: FILE, ok: "optional", says: "no load seen yet: each load says the rate the drive gave it, and this line then says it", todo: "", files: true };
    return { what: FILE, ok: true, says: `reads at ${last.rate.toFixed(2)} GB/s at the last load, ${last.word}`, todo: "", files: true };
}

function run(program, args, options = {}) {
    return new Promise(resolve => {
        const child = spawn(program, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], ...options });
        let out = "", err = "";
        child.stdout.setEncoding("utf8").on("data", chunk => (out += chunk));
        child.stderr.setEncoding("utf8").on("data", chunk => (err += chunk));
        child.on("error", () => resolve({ out, err, code: -1 }));
        child.on("close", code => resolve({ out, err, code }));
        setTimeout(() => child.kill(), 15000);
    });
}

/** The list. `repo`: where the launch scripts are; `bash`: Git's bash ("" if none); `env`: the scripts' environment
 *  with the settings' switches (the models' folder among them); `starts`: what each start's word would use and lack
 *  (app/engine/modes.mjs's `plan` under the settings that word takes; by default under `env`); `port`: the engine's;
 *  `ours`: the app's engine runs now (then RAM and the GPU are its own, and the port answers for it); `last`: the
 *  latest load's figure of the drive (`fileLine`); `dialogs`: the window opens Windows' dialogs itself (Keyhole.exe's),
 *  so PowerShell 7 is not needed for them. Each line: { what, ok, says, todo }, ok being true, false, or "optional"
 *  for what only some uses need; the lines about the model files have `files` too. */
export async function checks({ repo, bash, env, port, ours, last = null, dialogs = false, starts = Object.fromEntries(STARTS.map(s => [s.word, plan(s.word, env, repo)])) }) {
    const lines = [], line = (what, ok, says, todo = "", files = false) => lines.push({ what, ok, says, todo, ...(files && { files }) });
    const [major, minor] = process.versions.node.split(".").map(Number);
    line("Node.js", major > 18 || (major === 18 && minor >= 17), `version ${process.versions.node}`, "Node.js 18.17 or newer (26.13 was the one tried): docs/setup.md, step 1.");
    line("Git for Windows", bash ? true : "optional", bash ? "its bash runs the model's commands" : "not found beside git.exe on the PATH: the model cannot run commands, and Claude Code needs it",
        "Install Git for Windows, so that git.exe is on the PATH: docs/setup.md, step 1.");
    const exe = engineExe(repo);
    line("The engine", fs.existsSync(exe), fs.existsSync(exe) ? "there" : "not built", "Build it: cargo build --release --manifest-path engine/Cargo.toml (docs/setup.md, step 5).");

    // The model files in the models' folder of the settings: those a start can run, each whole at its size; and for each
    // model with one, the extras its starts use, or go without (app/engine/modes.mjs: `used`, `without`, `faster`).
    {
        const models = env.KEYHOLE_MODELS ? path.resolve(repo, env.KEYHOLE_MODELS) : path.join(repo, "models");
        const runs = FILES.filter(f => !f.checking && f.modes.length && f.shards.every(s => present(models, f, s)));
        line("The model files", runs.length > 0, runs.length ? `${runs.length} to start: ${runs.map(f => f.id).join(", ")}` : `none to start in ${models}`,
            "Download one on the Models page, or choose there the folder your model files are in.", true);
        const extra = id => ITEMS.find(i => i.id === id), named = ids => [...new Set(ids)].map(extra).filter(Boolean);
        const KINDS = { head: "drafting head", vision: "vision file" };
        for (const m of MODELS) {
            const mine = runs.filter(f => f.model === m.id);
            if (!mine.length) continue;
            const of = key => named(mine.flatMap(f => f.modes.flatMap(x => starts[x.word]?.[key] ?? [])));
            const [used, lacks, faster] = ["used", "without", "faster"].map(of);
            // Another model's extras by that model's name (the uncensored copy's are the stock model's), its own as "its".
            const files = mine.map(f => f.id.slice(m.name.length + 1)).join(", "), whose = m.uses ? `${MODELS.find(u => u.id === m.uses)?.name}'s` : "";
            const kinds = [...new Set(used.map(x => KINDS[x.kind]).filter(Boolean))];
            const says = lacks.length ? `${files}; without ${lacks.map(x => `${whose ? `${whose} ${x.what.replace(/^the /, "")}` : x.what} (${x.lack})`).join(" or ")}`
                : `${files}${kinds.length ? `; ${whose || "its"} ${kinds.join(" and ")} here` : ""}${faster.length ? `; ${faster.map(x => x.what).join(" and ")}, made on the Models page, would draft faster` : ""}`;
            line(m.name, lacks.length ? "optional" : true, says, `Download ${lacks.length === 1 ? "it" : "them"} on the Models page.`, true);
        }
    }
    // The rate the drive gave the last load.
    lines.push(fileLine(last));

    // RAM: the engine locks 24 GB for experts and asks Windows for 25 of working set; Windows refuses while it is not free.
    const gb = n => (n / 1e9).toFixed(1);
    if (ours) line("RAM", true, `${gb(os.totalmem())} GB in all; the engine running now holds its part`);
    else line("RAM", os.freemem() >= 25e9 ? true : os.totalmem() >= 30e9 ? "optional" : false, `${gb(os.freemem())} GB free of ${gb(os.totalmem())}; the engine locks 24 GB for experts and asks for 25`,
        os.totalmem() >= 30e9 ? "Close what holds RAM before a start: with less free, the engine locks less (down to 18 GB) and holds fewer experts." : "The engine was built for 32 GB of RAM; with less, set RAM for experts lower under Settings.");

    // The GPU: what other programs hold of its memory now (Windows' counters). The engine sizes VRAM when it loads.
    if (process.platform === "win32") {
        const script = "$ErrorActionPreference = 'SilentlyContinue'; $byPid = @{}; foreach ($s in (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage').CounterSamples) { if ($s.InstanceName -match 'pid_(\\d+)_') { $byPid[[int]$matches[1]] += $s.CookedValue } };"
            + "foreach ($k in $byPid.Keys) { if ($byPid[$k] -gt 100MB) { $p = Get-Process -Id $k; '{0}|{1}|{2}' -f $k, $p.ProcessName, [math]::Round($byPid[$k] / 1MB) } }";
        const done = await run("powershell", ["-NoProfile", "-NonInteractive", "-Command", script]);
        const users = done.out.split(/\r?\n/).filter(Boolean).map(row => row.trim().split("|")).filter(([pid, name, mb]) => /^\d+$/.test(pid) && name && /^\d+$/.test(mb ?? "") && !/^keyhole-engine$/i.test(name));
        const others = users.filter(([, name]) => !/^dwm$/i.test(name ?? ""));
        line("The GPU", done.code === -1 ? "optional" : others.length ? "optional" : true,
            done.code === -1 ? "Windows' counters could not be read" : others.length ? `other programs hold ${others.map(([, name, mb]) => `${name} ${mb} MB`).join(", ")} of its memory` : `no other program holds more than 100 MB of its memory${users.length ? " (Windows' own desktop aside)" : ""}`,
            "The engine takes what VRAM is free when it loads: close the programs that use the GPU before a start, and the experts in VRAM are more.");
        // GPU timeouts: Windows resets a GPU engine that stops answering and keeps a report of it, which the Application
        // log names with its date (WATCHDOG-YYYYMMDD-HHMM). An engine ended in the middle of its GPU work did that
        // (results/qwen-vram.md); the scripts now ask it to stop first.
        const watchdog = await run("powershell", ["-NoProfile", "-NonInteractive", "-Command", "$ErrorActionPreference = 'SilentlyContinue'; $since = (Get-Date).AddDays(-7); $seen = @{}; foreach ($e in Get-WinEvent -FilterHashtable @{LogName='Application'; Id=1001; StartTime=$since}) { if (($e.Message -replace '\\s+', ' ') -match 'LiveKernelReports\\\\WATCHDOG\\w*\\\\\\w+-(\\d{8}-\\d{4})\\.dmp') { $seen[$matches[1]] = 1 } }; $recent = @($seen.Keys | Where-Object { [datetime]::ParseExact($_, 'yyyyMMdd-HHmm', $null) -ge $since } | Sort-Object); '{0}|{1}' -f $recent.Count, ($recent | Select-Object -Last 1)"]);
        const [count, last = ""] = watchdog.out.trim().split("|"), at = last.replace(/^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)$/, "$1-$2-$3 $4:$5");
        line("GPU timeouts", watchdog.code === 0 && /^\d+$/.test(count ?? "") ? (count === "0" || "optional") : "optional",
            !/^\d+$/.test(count ?? "") ? "Windows' log could not be read" : count === "0" ? "none logged by Windows in the last 7 days" : `${count} logged by Windows in the last 7 days, the last at ${at}`,
            "A timeout resets the GPU's engine for a moment. Note what ran then; an engine ended in the middle of its work was one cause, which the scripts now avoid.");
    }

    // The rig: two engines do not fit in memory, so a start waits while another job holds it.
    const shared = bash ? (await run("git", ["-C", repo, "rev-parse", "--path-format=absolute", "--git-common-dir"])).out.trim() : "";
    const who = path.join(shared || path.join(repo, "results", "cache"), "rig.lock", "who");
    const holder = fs.existsSync(who) ? fs.readFileSync(who, "utf8").trim().slice(0, 300) : "";
    line("The rig", ours || !holder ? true : "optional", ours ? "held by the app's engine" : holder ? `held by: ${holder}` : "free", "A start waits until that job ends (up to 3 minutes for a job, as long as another launch lasts).");
    if (!ours) {
        const answers = await fetch(`http://127.0.0.1:${port}/v1/models`, { signal: AbortSignal.timeout(1500) }).then(() => true, () => false);
        line("The engine's port", !answers, answers ? `${port} answers already: another server runs there` : `${port} is free`, "Close the other server, or choose another port under Settings.");
    }
    const claude = await run(process.platform === "win32" ? "where" : "which", ["claude"]);
    line("Claude Code", claude.code === 0 ? true : "optional", claude.code === 0 ? "found: it can be opened on the engine from the app" : "not found: only the chat window", "Only if you want it as a client: install it so that claude is on the PATH.");
    const poppler = fs.existsSync(path.join(repo, "tools", "poppler")) && fs.readdirSync(path.join(repo, "tools", "poppler")).some(dir => fs.existsSync(path.join(repo, "tools", "poppler", dir, "Library", "bin", "pdftoppm.exe")));
    line("Poppler", poppler ? true : "optional", poppler ? "PDFs are read as pictures of their pages" : "not there: the model cannot open a PDF", "docs/setup.md, step 6, \"Poppler, for PDFs\".");
    if (dialogs) return lines;
    const pwsh = await run(process.platform === "win32" ? "where" : "which", ["pwsh"]);
    line("PowerShell 7", pwsh.code === 0 ? true : "optional", pwsh.code === 0 ? "for the folder dialog" : "not found: a folder is typed, not chosen in a dialog", "Install PowerShell 7, or type the folder's path.");
    return lines;
}
