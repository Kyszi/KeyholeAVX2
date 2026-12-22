// The Keyhole app's hold on the engine: the host (app/host) started with --app starts, stops and starts again the
// engine itself, with the choices made on its page, and no shell: a mode's files and flags are app/engine/modes.mjs's
// (as chat.sh names them for the terminal), the rig's lock app/engine/rig.mjs's (the same lock and queue as chat.sh's
// and rig.sh's), and the engine's process app/engine/serve.mjs's.
//
// Who starts whom, and what ends when:
//
//   the host ─┬─ the window: when it is gone, the host stops the engine and ends
//             ├─ (waits for the rig, takes its lock)
//             ├─ keyhole-engine serve ── watched by app/engine/watch.mjs, apart from the host: if the host is gone
//             │                           while the engine runs, the watcher stops it and frees the rig
//             └─ keyhole-engine job keep ── the tools' commands and all they start, in one Windows job that ends
//                                            with the host (app/tools/job.mjs)
//
// Stop asks the engine to stop (its stop file), ends it if it is still there 3 s later, and frees the rig; a stop
// while the start waits for the rig ends the wait. What it logs is counts and seconds; why a start could not begin
// (a file that is missing, the port taken) is shown on the page, as it is.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { CTX as BENCH_CTX, OWN_PREFIX, bencher, othersNow } from "./bench.mjs";
import { engineExe } from "./common.mjs";
import { checks, fileLine } from "./checks.mjs";
import { earlierFigures, fitHere, fits, fitsAt, ramVars } from "./fit.mjs";
import { ITEMS, MODELS, STARTS } from "./models/catalog.mjs";
import { advice } from "./engine/advice.mjs";
import { address, addresses } from "./engine/lan.mjs";
import { loadOf } from "./engine/load.mjs";
import { FAMILIES, WORDS, plan, served } from "./engine/modes.mjs";
import { take } from "./engine/rig.mjs";
import { answers, launch as launchEngine } from "./engine/serve.mjs";
import { downloads, httpGet, present } from "./models/download.mjs";
import { maker } from "./models/make.mjs";
import { parts, watch as pcWatch } from "./pc.mjs";
import { resets, wevtutil } from "./resets.mjs";
import { tuner } from "./tune.mjs";
import { ADVANCED, AUTO, CONTEXTS, OWN, SWITCHES, contexts, described, file as realFile, folder as real, launch, ownFiles, takes } from "./settings.mjs";

/** The catalog as the page shows it: each model and its files, their packing, modes and flags, without the shards' hashes
 *  (`sums`: whether every shard has one, so that it can be checked). */
const SHOWN = MODELS.map(m => ({ id: m.id, name: m.name, about: m.about, uses: m.uses ?? "",
    extras: m.extras.map(x => ({ id: x.id, what: x.what, about: x.about ?? "", lack: x.lack ?? "", made: x.made ?? "", from: x.from ?? "", how: x.how ?? "", news: x.news ?? "", sums: x.shards.every(s => !!s.sha256) })),
    files: m.files.map(f => ({ id: f.id, repo: f.repo ?? "", quant: f.quant, kind: f.kind, made: f.made ?? "", from: f.from ?? "", how: f.how ?? "", sums: f.shards.every(s => !!s.sha256), checking: !!f.checking, more: !!f.more, low: !!f.low, fit: f.fit ?? null,
        modes: f.modes.map(x => ({ word: x.word, name: x.name, more: !!x.more })) })) }));

const refuse = (status, words) => Object.assign(new Error(words), { status });
const WINDOWS = process.platform === "win32";
/** The panels' pace, Task Manager's fastest: a sample of the engine's figures every EVERY ms, and its graphs' last minute
 *  of them (`POINTS`). */
const EVERY = 500, POINTS = 120;

/** The environment of a script of the launchers: this process's, with Git's programs on the PATH (as Git's own
 *  starter of bash adds them), without what would send the scripts elsewhere or give Claude Code an MCP server that
 *  the settings do not name, and with `more`. */
export function shellEnv(bash, more = {}) {
    const env = Object.fromEntries(Object.entries(process.env).filter(([name]) => !/^KEYHOLE_(CLAUDE_IN|ENGINE|COMMAND|DRY|CLIENT|SERVED|MCP|MCP_OWN)$/i.test(name)));
    if (WINDOWS && bash) {
        const git = path.resolve(bash, "..", "..", ".."), name = Object.keys(env).find(key => key.toUpperCase() === "PATH") ?? "PATH";
        env[name] = [path.join(git, "mingw64", "bin"), path.join(git, "usr", "bin"), env[name]].join(path.delimiter);
        env.MSYSTEM ??= "MINGW64";
    }
    return { ...env, ...more };
}

/** Runs a short script to its end and gives its standard output and error, and its exit status; with `ms`, ends it
 *  if it is still there after that many milliseconds (its status is then -2). */
function brief(program, args, options, ms = 0) {
    return new Promise(resolve => {
        const child = spawn(program, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], ...options });
        let out = "", err = "", late = false;
        const timer = ms ? setTimeout(() => { late = true; child.kill(); }, ms) : null;
        child.stdout.setEncoding("utf8").on("data", chunk => (out += chunk));
        child.stderr.setEncoding("utf8").on("data", chunk => (err += chunk));
        child.on("error", () => { clearTimeout(timer); resolve({ out, err, code: -1 }); });
        child.on("close", code => { clearTimeout(timer); resolve({ out, err, code: late ? -2 : code }); });
    });
}

/** The file dialog's title, by what the file is for: the page names one of these, never its own words. */
export const PICKS = { lora: "A LoRA adapter", model: "The model's GGUF file (its first part, where it is split)", ple: "The n-gram (engram, PLE) table's GGUF file",
    mtp: "A drafting head's GGUF file (mtp-*.gguf)", vision: "A vision file (mmproj-*.gguf)" };

/** The folder dialog of Windows, through PowerShell 7, in front of the Edge window; or, with `file`, its dialog for a
 *  GGUF file (unsloth's .gguf_file too) titled `title` (one of PICKS). Its text is fixed; the folder it opens at and
 *  the title are given as variables of its environment. "" if it was cancelled. (Keyhole.exe's window opens Windows'
 *  dialogs itself: app/host/shell.mjs.) */
export async function pick(from, file = false, title = PICKS.lora) {
    if (!WINDOWS) return pickLinux(from, file, title);
    const script = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; [void][System.Windows.Forms.Application]::SetHighDpiMode('SystemAware');"
        + "$owner = [System.Windows.Forms.Form]@{ TopMost = $true; ShowInTaskbar = $false; Opacity = 0; FormBorderStyle = 'None'; StartPosition = 'CenterScreen'; Size = [System.Drawing.Size]::new(1, 1) }; $owner.Show(); $owner.Activate();"
        + (file ? "$dialog = [System.Windows.Forms.OpenFileDialog]@{ Title = $env:KEYHOLE_PICK_TITLE; Filter = 'GGUF files (*.gguf, *.gguf_file)|*.gguf;*.gguf_file|All files|*.*'; InitialDirectory = $env:KEYHOLE_PICK };"
            + "if ($dialog.ShowDialog($owner) -eq 'OK') { [Console]::Out.Write($dialog.FileName) }"
            : "$dialog = [System.Windows.Forms.FolderBrowserDialog]@{ Description = 'The folder the model works in'; UseDescriptionForTitle = $true; SelectedPath = $env:KEYHOLE_PICK };"
            + "if ($dialog.ShowDialog($owner) -eq 'OK') { [Console]::Out.Write($dialog.SelectedPath) }");
    const done = await brief("pwsh", ["-NoProfile", "-NonInteractive", "-Command", script], { env: { ...process.env, KEYHOLE_PICK: from || os.homedir(), KEYHOLE_PICK_TITLE: title } });
    if (done.code === -1) throw refuse(500, "the folder dialog needs PowerShell 7 (pwsh), which was not found");
    return done.out.trim();
}

/** Linux: the same dialogs through zenity (GTK) or kdialog (KDE), whichever is found first, opened at `from`. "" if it
 *  was cancelled. (The app's own window opens GTK's dialogs itself: app/host/shell.mjs.) */
async function pickLinux(from, file, title = PICKS.lora) {
    const at = from || os.homedir();
    if (!file) title = "The folder the model works in";
    const zenity = ["zenity", ["--file-selection", `--title=${title}`, `--filename=${path.join(at, path.sep)}`, ...(file ? ["--file-filter=GGUF files | *.gguf *.gguf_file", "--file-filter=All files | *"] : ["--directory"])]];
    const kdialog = ["kdialog", ["--title", title, ...(file ? ["--getopenfilename", at, "GGUF files (*.gguf *.gguf_file)"] : ["--getexistingdirectory", at])]];
    for (const [program, args] of [zenity, kdialog]) {
        const done = await brief(program, args, {});
        if (done.code !== -1) return done.code === 0 ? done.out.trim() : "";
    }
    throw refuse(500, "the folder dialog needs zenity or kdialog, and neither was found");
}

/** What `keyhole-engine inspect` says of a model of one's own (`files`, as settings.mjs's `ownFiles` gives them): the
 *  engine's one JSON object (engine/src/cli/inspect.rs: ok, the family, the n-gram table, the drafting head chosen or
 *  refused, the vision file, errors and warnings), read from the files' headers alone, so in a second or two and with no
 *  GPU. `program` is the engine's command ([the exe], or a stand-in's [node, script]); it is run with no shell, each
 *  file one argument. An exit status of 1 (a start would stop) still gives the object; an engine that says nothing a
 *  reading takes, or takes more than `ms`, gives an object of the same form with the reason in `errors`. `repacked`
 *  sums the engine's `repacked_q8_0` by tensor: its tensors in all and each name's count and packings. */
export async function inspect(program, files, ms = 30000) {
    const head = files.mtp === "off" ? ["--no-mtp"] : ["--mtp", files.mtp === "custom" ? files.mtpFile : "default"];
    const args = ["inspect", files.model, ...(files.ple ? ["--ple", files.ple] : []), ...head, ...(files.vision ? ["--vision", files.vision] : []), "--json"];
    const done = await brief(program[0], [...program.slice(1), ...args], {}, ms);
    let said = null;
    try { said = JSON.parse(done.out.trim().split(/\r?\n/).filter(line => line.startsWith("{")).at(-1)); } catch {}
    if (!said || typeof said !== "object") {
        const why = done.code === -2 ? `the engine's check took more than ${ms / 1000} s` : done.code === -1 ? "the engine's program was not found"
            : `the engine's check said no result: ${(done.err.trim().split(/\r?\n/).at(-1) || `status ${done.code}`).slice(0, 300)}`;
        return { ok: false, file: files.model, errors: [why], warnings: [], repacked: { tensors: 0, by: [] } };
    }
    const by = [];
    for (const r of Array.isArray(said.repacked_q8_0) ? said.repacked_q8_0 : []) {
        const same = by.find(b => b.tensors === r.tensors);
        if (same) { same.count += +r.count || 0; same.from = [...new Set([...same.from, ...(r.from ?? [])])]; } else by.push({ tensors: String(r.tensors), count: +r.count || 0, from: [...(r.from ?? [])] });
    }
    return { ...said, ok: said.ok === true, errors: said.errors ?? [], warnings: said.warnings ?? [], repacked: { tensors: by.reduce((n, b) => n + b.count, 0), by } };
}

/** Why an engine ended, in its log's words: after a panic, the lines under it (the panic's own line names a source
 *  file, the lines under it the cause: "wgpu error: Validation Error; In Device::create_buffer; Not enough memory
 *  left."); else the log's last error line, as the host's reader has it (`note`). */
export function lastWords(log, note) {
    let text = "";
    try { const size = fs.statSync(log).size, fd = fs.openSync(log, "r"), bytes = Buffer.alloc(Math.min(size, 8192)); fs.readSync(fd, bytes, 0, bytes.length, size - bytes.length); fs.closeSync(fd); text = bytes.toString("utf8"); } catch {}
    const lines = text.split(/\r?\n/).map(line => line.trim()).filter(Boolean), at = lines.findLastIndex(line => / panicked at /.test(line));
    const under = at < 0 ? [] : lines.slice(at + 1).filter(line => !/^note: run with|^error: the engine has ended|^the engine was stopped|^Caused by:$/.test(line));
    return under.length ? under.join("; ").slice(0, 400) : note;
}

/** Resolves when Windows no longer lists the process `pid`, or after 30 s; gives the milliseconds it took. Its exit
 *  code is no sign: a killed engine had one at once, and was still listed (and held its memory) while it tore down. */
async function vanished(pid) {
    const t0 = Date.now();
    for (;;) {
        const listed = WINDOWS ? (await brief("tasklist", ["/FI", `PID eq ${pid}`, "/NH", "/FO", "CSV"], {})).out.includes(`"${pid}"`) : (() => { try { return process.kill(pid, 0); } catch { return false; } })();
        if (!listed || Date.now() - t0 > 30000) return Date.now() - t0;
        await new Promise(resolve => setTimeout(resolve, 150));
    }
}

/** A log on this PC: the file opened in the program the system has for it (`file`), or its folder in the system's file
 *  manager with the file selected. The path is one argument, with no shell. */
function showLog(target, file = true) {
    const quiet = { detached: true, stdio: "ignore" };
    if (!WINDOWS) return spawn("xdg-open", [file ? target : path.dirname(target)], quiet).on("error", () => {}).unref();
    spawn("explorer.exe", [file ? `"${target}"` : `/select,"${target}"`], { ...quiet, windowsVerbatimArguments: true }).on("error", () => {}).unref();
}

/** A terminal of its own for Claude Code: cmd's `start /wait` opens a new console (or a tab of Windows Terminal, where
 *  that is the default) and waits for it, so this process ends when it is closed. cmd itself is not shown. */
function terminalOf({ starter, script, effort, folder, env }) {
    if (!WINDOWS) return linuxTerminal({ starter, script, effort, folder, env });
    const line = `/d /s /c "start "Keyhole - Claude Code" /wait "${starter}" "${script}" --effort ${effort}"`;
    return spawn(process.env.ComSpec || "cmd.exe", [line], { cwd: folder, env, stdio: "ignore", windowsHide: true, windowsVerbatimArguments: true });
}

/** Linux: a terminal of its own for Claude Code, one that runs until its window is closed, so that this process ends
 *  then too: $TERMINAL if it is set, else the first found of the common ones, each started so that it waits. Bash and
 *  code.sh by their whole paths, and the effort's word, as separate arguments: no shell reads them. */
export function linuxTerminal({ starter, script, effort, folder, env }) {
    const command = [starter, script, "--effort", effort], title = "Keyhole - Claude Code";
    const found = name => (env.PATH ?? process.env.PATH ?? "").split(path.delimiter).some(dir => dir && fs.existsSync(path.join(dir, name)));
    const terminals = [
        ["konsole", ["--nofork", "-p", `tabtitle=${title}`, "-e", ...command]],
        ["gnome-terminal", ["--wait", `--title=${title}`, "--", ...command]],
        ["kitty", ["--title", title, ...command]],
        ["alacritty", ["--title", title, "-e", ...command]],
        ["foot", ["--title", title, ...command]],
        ["wezterm", ["start", "--always-new-process", "--", ...command]],
        ["xfce4-terminal", ["--disable-server", `--title=${title}`, "-x", ...command]],
        ["xterm", ["-T", title, "-e", ...command]],
    ];
    const own = (env.TERMINAL ?? process.env.TERMINAL ?? "").trim(), chosen = own && found(own) ? [own, ["-e", ...command]] : terminals.find(([name]) => found(name));
    if (!chosen) throw refuse(409, "no terminal was found to open Claude Code in (konsole, gnome-terminal, kitty, alacritty, foot, wezterm, xfce4-terminal or xterm; or set TERMINAL): start it from a terminal with code.sh (docs/setup.md)");
    return spawn(chosen[0], chosen[1], { cwd: folder, env, stdio: "ignore" });
}

/** The engine, owned. `repo`: Keyhole's folder; `bash`: Git's bash (for Claude Code's terminal only); `settings`:
 *  the store (app/settings.mjs); `log`: the engine's log; `engine`: the engine's command (its exe, or a stand-in's
 *  [node, script] in the checks); `hooks`: what the host does for it (`emit`, `move` to another folder, `effort`,
 *  `started` when a new engine's log begins, `gone` when it has ended, `busy`, `abort` a turn, `wide`, `note`: the
 *  log's last error, `say`: a line of the host's log, `settings` when they have changed, `mcp`: the MCP servers as the
 *  page shows them, host/mcp-link.mjs); `dialog`: the folder and file dialog (`pick`, or the
 *  native window's, app/host/shell.mjs); `events`: Windows' event logs as resets.mjs reads them (the checks give their own);
 *  `updates`: the check for a newer release of Keyhole (host/updates.mjs), whose finding the page is told; `crashed`: the
 *  app's last run, where it ended without closing ({ since, log }: app/logs.mjs, `lastRun`), else null; `shows`: what opens
 *  a log on this PC (`showLog`; the checks give their own); `nics`: this PC's network adapters, as os.networkInterfaces()
 *  gives them, none where it fails (`switchLan`). */
export function owner({ repo, bash, settings, log, hooks, opens, updates, crashed = null, shows = showLog, engine = [engineExe(repo)], get = httpGet, dialog = pick, events = wevtutil, nics = () => { try { return os.networkInterfaces(); } catch { return {}; } } }) {
    let phase = "idle"; // idle, waiting (for the rig), starting, loading, ready, stopping, ended
    let child = null, winpid = 0, holder = "", why = "", since = 0, ran = null, said = [], next = null, attempt = null;
    let advised = null; // what to do after a start that ended or could not begin, by its words (engine/advice.mjs), or null
    const modes = WORDS; // the words a start takes, and what each is
    const contextsOf = Object.fromEntries(modes.map(m => [m.word, contexts(m.word)])); // and the contexts each takes
    // A file of one's own: its contexts by its family (a profile not yet checked as Qwen4-35B-A3B's), and the check that
    // runs now, by the profile's id or "" for files not saved (the page waits for its answer).
    const ownContexts = Object.fromEntries(Object.keys(FAMILIES).map(family => [family, contexts(OWN, family)]));
    contextsOf[OWN] = ownContexts["Qwen4-35B-A3B"];
    let checking = null;
    let claudeAt = "", terminal = null; // Claude Code's command, if this PC has one, and its terminal while it is open
    // The engine's log, once a second while it runs: this engine's load (its own line of what went where), and its
    // last lines (counts and seconds, as the engine writes them). The last load under each mode and context is kept
    // beside the settings, so that the start screen shows this PC's own figures after its first start.
    const kept = path.join(path.dirname(settings.file), "loads.json");
    let loads = {}, load = null, tail = [], size = -1;
    try { loads = JSON.parse(fs.readFileSync(kept, "utf8")); } catch {}
    const watching = setInterval(() => {
        if (!winpid && phase !== "ended") return;
        const now = fs.statSync(log, { throwIfNoEntry: false })?.size ?? 0;
        if (now === size) return;
        size = now;
        let text = "";
        try { const fd = fs.openSync(log, "r"), bytes = Buffer.alloc(Math.min(now, 16384)); fs.readSync(fd, bytes, 0, bytes.length, now - bytes.length); fs.closeSync(fd); text = bytes.toString("utf8"); } catch { return; }
        const lines = text.split(/\r?\n/).filter(line => line.trim());
        tail = lines.slice(-14).map(line => line.slice(0, 300));
        if (!load && ran) {
            const seen = loadOf(lines); // engine/load.mjs: the lines of the load, the drive's among them
            if (seen) {
                load = { ...seen, when: Date.now() };
                loads = { ...loads, [`${ran.mode} ${ran.context}`]: load };
                try { fs.mkdirSync(path.dirname(kept), { recursive: true }); fs.writeFileSync(kept + ".part", JSON.stringify(loads)); fs.renameSync(kept + ".part", kept); } catch {}
                // The look's line of the model's file follows this load at once; the rest of the look stays as it was.
                if (seen.drive && checked?.lines) checked = { ...checked, lines: withDrive(checked.lines) };
                watchLoads(); // and, twice a second from now on, the loads it puts on the GPU, the CPU and the drive
            }
        }
        tell();
    }, 1000);
    watching.unref();
    // This PC's parts (pc.mjs), read once, for the panels.
    let pc = null;
    const reading = parts(engine).then(found => { pc = found; forgetEarlierFigures(); tell(); }, () => {}); // a start waits for it: its defaults are reckoned from it
    // The VRAM other programs hold on the card, read once the parts are and at each look, while no engine runs (bench.mjs
    // `othersNow`, as Measure reads it): the defaults are reckoned with it (fit.mjs, `gpu.others`).
    let others = null;
    const readOthers = () => (child || winpid ? Promise.resolve() : othersNow(engine).then(bytes => { if (bytes != null && !child && !winpid) { others = bytes; tell(); } }, () => {}));
    reading.then(readOthers);
    /** This PC as its defaults are reckoned: its parts, with what its other programs held of the card when last read. */
    const pcNow = () => (pc?.gpu && others != null && !pc.gpu.integrated ? { ...pc, gpu: { ...pc.gpu, others } } : pc);
    reading.then(() => tunes.look()).catch(() => {}); // each file's tune, as a load would take it (tune.mjs), once this PC's defaults are known
    /** The context and the RAM stay "auto" (a context of 0, no RAM set) until the person sets them: each start reckons
     *  them from its own file and this PC (fit.mjs), and the Start page shows that file's figures before it is started.
     *  Earlier versions settled them at the first open from the settings' mode, Flash-Next's before any file was chosen,
     *  and kept those for every file started after: where the settings still hold that pair, it is put back to auto, once
     *  (the setting `fixed`). */
    function forgetEarlierFigures() {
        const s = settings.get();
        if (!pc || s.fixed.includes("figures")) return;
        const patch = earlierFigures(s, pc);
        try { settings.set({ ...patch, fixed: [...s.fixed, "figures"] }); } catch { return; }
        if (patch) hooks.say(`app: the context of ${s.context} and the ${s.ramGb} GB of RAM that an earlier version set from Flash-Next's file before any was chosen are auto again: each start reckons them from its own file`);
    }
    // For the panels, what the engine's process holds of RAM and VRAM (`usage`: Windows' own counts, its working set, its
    // dedicated VRAM and the card's in all) from its start, and the loads it puts on the GPU, the CPU and the drives
    // (`hw`) from its load, when it holds the GPU: the last minute of each (`POINTS` samples), for the graphs. Both come
    // from one watch of its process, a sample every EVERY ms (pc.mjs, `watch`), begun once it has a process and ended
    // when that is gone. Each sample goes to the page as an event of its own, which is small; the app's whole view
    // carries them too, for a page that opens or reloads.
    let usage = null, hw = null, watched = 0, unwatch = () => {};
    function follow() {
        if (watched === winpid) return;
        unwatch();
        [watched, unwatch] = [winpid, () => {}];
        if (!winpid) return;
        const pid = winpid;
        unwatch = pcWatch(pid, engine, now => {
            if (pid !== winpid) return; // that engine has ended since
            const { gpu, cpu, drive, ...held } = now;
            usage = { ...held, at: Date.now() };
            if (hw) hw = { gpu: [...hw.gpu, gpu].slice(-POINTS), cpu: [...hw.cpu, cpu].slice(-POINTS), drive: [...hw.drive, drive].slice(-POINTS), points: POINTS };
            hooks.emit({ type: "hw", hw, usage });
        }, EVERY);
    }
    setInterval(follow, EVERY).unref();
    /** The graphs begin: the engine holds the GPU. */
    function watchLoads() {
        follow();
        hw = { gpu: [], cpu: [], drive: [], points: POINTS };
    }
    // The GPU's resets that Windows logged (resets.mjs): looked for at each start, since the last look, and after an
    // engine that ended by itself. Each goes into the engine's log as a line of its own, and so into the conversation's
    // (host/chat-log.mjs), and onto the page: `reset`, those of this start or of this end. `pending`: those an end found
    // while a new start had begun, which open that start's log.
    const gpu = resets({ file: path.join(path.dirname(settings.file), "resets.json"), read: events });
    let reset = null, pending = [];
    /** After an engine that ended by itself: Windows' resets since its start, at once and again 15 s later, since a
     *  reset's report can come after the engine it ended. Each line goes under the log's last. */
    async function lookAfter(mine) {
        for (const wait of [0, 15000]) {
            await new Promise(resolve => setTimeout(resolve, wait).unref());
            if (mine !== attempt || phase !== "ended") return;
            const found = await gpu.look();
            if (!found.length) continue;
            if (mine !== attempt || phase !== "ended") { pending.push(...found); return; }
            try { fs.appendFileSync(log, found.map(r => r.line + "\n").join("")); } catch {}
            reset = { when: "end", list: [...(reset?.when === "end" ? reset.list : []), ...found] };
            hooks.say(`app: Windows logged ${found.length} reset${found.length === 1 ? "" : "s"} of the GPU since the engine's start`);
            tell();
        }
    }
    // `stale`: the settings have changed since the engine running now was started with them. `mcp`: the MCP servers, how
    // each stands and whether it is switched on (host/mcp-link.mjs; no value of a variable or a header). `absent`: the
    // settings' folders and files that are not there now; `trouble`: what was wrong with the settings' file as it was
    // read, and where it is kept as it was (settings.mjs).
    if (crashed) hooks.say(`app: the app's last run ended without closing${crashed.log ? `; its log is kept as ${path.relative(repo, crashed.log)}` : ""}`);
    const trouble = settings.trouble?.() ?? null;
    if (trouble) hooks.say(`app: the settings file could not be taken whole: ${trouble.why}; it is kept as ${path.basename(trouble.kept)}`);
    const view = () => ({ phase, holder, why, lanNear, advice: advised?.says ?? "", crashed: crashed && { since: crashed.since, log: crashed.log ? path.relative(repo, crashed.log) : "" }, said: said.slice(-6), since, ran, engine: winpid || null, modes, settings: settings.get(), absent: settings.absent?.() ?? [], trouble: settings.trouble?.() ?? null, contexts: CONTEXTS, contextsOf, repo, load, loads, tail, pc: pcNow(), usage, hw,
        schema: described(), switches: SWITCHES, stale: !!ran && !!child && !!used && same(launch(settings.get(), ran.mode)) !== same(JSON.parse(used)), changed: changedSince(), teardown, checks: checked, claude: { found: !!claudeAt, open: !!terminal, folder: terminal?.folder },
        mcp: hooks.mcp?.() ?? null, models: fetched.view(), catalog: SHOWN, fits: fits(pcNow(), settings.get().context, loads), fitsAt: fitsAt(pcNow(), CONTEXTS, loads), make: makes.view(), bench: bench.view(), tune: tunes.view(), starts: startsNow(), reset, update: updates?.view() ?? null,
        own: { contexts: ownContexts, families: Object.keys(FAMILIES), checking } });
    // Where the network's other devices reach the engine started last, the key they need, and this PC's addresses they
    // are let in on and those left closed to them (engine/lan.mjs); `lanTold`, the addresses that engine was last given.
    let lan = null, lanTold = "", lanBusy = Promise.resolve();
    // This PC's addresses for the network's other devices while the setting `lan` is on, the engine running or not
    // (engine/lan.mjs: those open to them, those left closed, and the one they reach it by), so that the card can say
    // before a start where they will reach it; null while the setting is off.
    let lanNear = null;
    async function lookNear() {
        const found = settings.get().lan ? addresses(nics()) : null, next = found && { ...found, address: await address(found) };
        if (JSON.stringify(next) !== JSON.stringify(lanNear)) { lanNear = next; tell(); }
    }
    let startedWith = null; // the settings the engine running now was started with, for what has changed since (`changedSince`)
    /** A start's variables and flags in one order, so that two of the same compare the same however they were made. */
    const same = given => JSON.stringify({ env: Object.fromEntries(Object.entries(given.env ?? {}).sort()), flags: given.flags ?? [] });
    /** The settings that take a start (`restart`, settings.mjs) and have changed since the engine running now was started
     *  with them: each its key, label, unit, and the values then and now, for the notice that offers the restart. */
    const changedSince = () => {
        if (!ran || !child || !startedWith) return [];
        const now = settings.get(), key = k => JSON.stringify(now[k] ?? null) === JSON.stringify(startedWith[k] ?? null);
        return described().filter(d => d.restart && !key(d.key)).map(d => ({ key: d.key, label: d.label, unit: d.unit ?? "", kind: d.kind ?? "", from: startedWith[d.key] ?? null, to: now[d.key] ?? null }));
    };
    /** The network's other devices let in or shut out by the engine that runs, as the setting `lan` (and its key `lanKey`)
     *  changes, and while they are let in, on this PC's addresses as they change (`moved`, every 3 s: another network, a
     *  new lease, a cable, a VPN; engine/lan.mjs says which are let in): its door takes both at once
     *  (engine/src/server/door.rs, POST /keyhole/lan), so neither needs a start of the engine, which would drop the
     *  context it holds. Where the engine cannot take the setting (not yet listening, or of a release before this one),
     *  the setting waits for its next start, as `stale` and `changed` then say; new addresses are given at the next look.
     *  One word to the engine at a time. */
    function switchLan(moved = false) {
        return (lanBusy = lanBusy.then(async () => {
            if (!child || !used) return;
            const given = JSON.parse(used), now = settings.get(), key = now.lan && now.lanKey ? now.lanKey : "", has = given.env.KEYHOLE_LAN_KEY ?? "";
            const found = key ? addresses(nics()) : null, at = found?.open.map(a => a.address) ?? [];
            if (moved ? !key || has !== key || JSON.stringify(at) === lanTold : has === key) return;
            const port = +(given.env.KEYHOLE_PORT ?? 8080);
            try {
                const r = await fetch(`http://127.0.0.1:${port}/keyhole/lan`, { method: "POST", headers: { "content-type": "application/json" },
                    body: JSON.stringify({ key, at }), signal: AbortSignal.timeout(5000) });
                const answer = await r.json().catch(() => ({}));
                if (!r.ok) throw new Error(answer?.error?.message ?? `it answered ${r.status}`);
                if (key) given.env.KEYHOLE_LAN_KEY = key; else delete given.env.KEYHOLE_LAN_KEY;
                used = JSON.stringify(given);
                if (startedWith) startedWith = { ...startedWith, lan: now.lan, lanKey: now.lanKey };
                lanTold = key ? JSON.stringify(at) : "";
                lan = key ? await lanOf(port, key, found, answer.refused) : null;
                hooks.say(`app: other devices on the network ${!key ? "shut out" : `let in on ${answer.at?.length ?? 0} of this PC's addresses${moved ? ", which changed" : ""}`}; the engine runs on`);
            } catch (e) {
                if (!moved) hooks.say(`app: the running engine did not ${key ? "let other devices in" : "shut other devices out"} (${e.message}): it takes the setting at its next start`);
            }
            tell();
        }).catch(() => {}));
    }
    setInterval(() => { switchLan(true); lookNear().catch(() => {}); }, 3000).unref();
    lookNear().catch(() => {});
    /** `lan` for an engine at `port` that lets other devices in with `key` on the open addresses of `found` (lan.mjs,
     *  `addresses`), where it did not refuse them (`refused`, its answer's "ADDRESS:PORT: why"). */
    const lanOf = async (port, key, found, refused = []) => {
        const no = (refused ?? []).map(r => ({ address: r.slice(0, r.indexOf(":")), why: r.slice(r.indexOf(": ") + 2) }));
        const open = found.open.filter(a => !no.some(n => n.address === a.address));
        return { url: `http://${await address({ open })}:${port}`, key, open, closed: found.closed, refused: no };
    };
    /** At a start that lets other devices in with `key`: `lan`, and the variable that gives the engine the addresses. */
    const lanStart = async (port, key) => {
        const found = addresses(nics()), at = found.open.map(a => a.address);
        [lan, lanTold] = key ? [await lanOf(port, key, found), JSON.stringify(at)] : [null, ""];
        return key ? { KEYHOLE_LAN_AT: at.join(",") } : {};
    };
    let used = "", teardown = 0; // teardown: how long the last engine's process was still listed after its script had ended, in ms
    const tell = () => hooks.emit({ type: "app", app: view() });
    // The models' files: downloads (app/models/download.mjs) into the models' folder of the settings. A finished
    // download looks at this PC again. A file updated to a newer release has the files made here from it made again:
    // they were made from the earlier one. The SHA-256 the app reads of files whose release it must know are kept
    // beside the settings (sums.json).
    const modelsFolder = () => { const named = settings.get().models; return named ? (path.isAbsolute(named) ? named : path.join(repo, named)) : path.join(repo, "models"); };
    const fetched = downloads({ folder: modelsFolder, tell: () => tell(), done: (id, how) => { if (how?.updated) remake(id); look(); tunes.look(); }, say: line => hooks.say(line), get,
        running: () => !!child || starting() || phase === "stopping", sums: path.join(path.dirname(settings.file), "sums.json") });
    const remake = id => {
        for (const m of ITEMS.filter(i => i.from === id && i.shards.every(s => present(modelsFolder(), i, s)))) {
            try { makes.start(m.id, { again: true }); } catch (e) { hooks.say(`models: ${m.id} was not made again from ${id}'s newer release: ${e.message}`); }
        }
    };
    const makes = maker({ folder: modelsFolder, root: repo, engine, tell: () => tell(), running: () => !!child || starting() || phase === "stopping" || tunes.busy(), done: () => { look(); tunes.look(); }, say: line => hooks.say(line), kept: (file, sha) => fetched.keep(file, sha), older: id => fetched.older(id) });
    /** Each start's word with what a start of it would lack now (app/engine/modes.mjs): why it cannot start, the extras
     *  it would go without, and the ones made on this PC that would make it faster. */
    const startsNow = () => Object.fromEntries(STARTS.map(s => {
        const p = plan(s.word, launch(settings.get(), s.word).env, repo);
        return [s.word, { error: absentFor(s.word) || p.error || "", used: p.used ?? [], without: p.without ?? [], faster: p.faster ?? [] }];
    }));
    /** The settings a start of `word` reads that name a folder or a file which is not there now (settings.mjs, `absent`):
     *  why it cannot start, or "". A file of one's own names its own files, not the models' folder. */
    function absentFor(word) {
        const gone = (settings.absent?.() ?? []).filter(a => a.key !== "folder" && takes(ADVANCED[a.key]?.only, word) && !(a.key === "models" && word === OWN));
        return gone.length ? `${gone.map(a => a.path).join(" and ")} ${gone.length === 1 ? "is not there: plug in its drive" : "are not there: plug in their drives"}, or choose another in the settings` : "";
    }
    /** Refuses what would write into the models' folder while the folder the settings name is not there: a drive not
     *  plugged in, whose letter another drive may have now. */
    function modelsThere() {
        const gone = (settings.absent?.() ?? []).find(a => a.key === "models");
        if (gone) throw refuse(409, `${gone.path} is not there: plug in its drive, or choose another folder for the models`);
    }
    const env = more => shellEnv(bash, more);
    // "Measure this PC" (bench.mjs): each run as a start of the file would be at the README's context, this PC's settings
    // and all (its RAM, its models' folder, its switches), but no LoRA adapter (the model as it is released); the switches
    // and flags of the settings go into its report. Its results are kept beside the settings (benchmarks.json). A file of
    // one's own ("own:ID") takes the settings a start of one takes (OWN), and its family's RAM where none is set, as a start.
    const measured = word => {
        const own = String(word).startsWith(OWN_PREFIX), given = launch(settings.get(), own ? OWN : word), file = own ? null : STARTS.find(s => s.word === word)?.file, auto = fitHere(file, pcNow(), BENCH_CTX, loads);
        delete given.env.KEYHOLE_LORA;
        const extra = [...(settings.get().switches ?? []).filter(sw => given.env[sw.name] === sw.value).map(sw => `${sw.name}=${sw.value}`), ...given.flags];
        return { env: { ...given.env, KEYHOLE_CTX: String(BENCH_CTX), ...ramVars(file, pcNow(), BENCH_CTX, given.env, loads) }, flags: given.flags, extra,
            ramDefault: auto.ram, ramSet: given.env.KEYHOLE_RAM_GB != null };
    };
    const bench = bencher({ root: repo, engine, folder: modelsFolder, owns: () => settings.get().own ?? [], env, pc: () => pc, tell: () => tell(), say: line => hooks.say(line), kept: path.join(path.dirname(settings.file), "benchmarks.json"),
        running: () => !!child || starting() || phase === "stopping" || makes.busy() || tunes.busy(), vars: measured });
    // "Tune for this card" (tune.mjs): the engine's tune of a start's file with its files, flags and switches as "Measure
    // this PC" runs it (a context of 32,768, no LoRA adapter), with the engine stopped; and each file's tune as a load
    // would take it, from `engine inspect`, for the Start page and the Settings screen.
    const tunes = tuner({ root: repo, engine, folder: modelsFolder, env, pc: () => pc, tell: () => tell(), say: line => hooks.say(line), vars: measured,
        running: () => !!child || starting() || phase === "stopping" || makes.busy() || bench.busy() });
    let closing = false; // the host's end: a tune stopped then does not start the engine again
    // What this PC has (app/checks.mjs): before the first start (no load kept yet), after a start that failed, and
    // when the person asks. One look at a time.
    let checked = null;
    // The latest load kept that said what the drive gave it, with its mode's word: the look's line of the model's file.
    // (A load seen while a look runs is in it too: the line is made again once the look is done.)
    const lastDrive = () => Object.entries(loads).filter(([, l]) => l.drive).map(([key, l]) => ({ word: key.split(" ")[0], when: l.when, ...l.drive })).sort((a, b) => b.when - a.when)[0] ?? null;
    const withDrive = lines => lines.map(l => (l.what === fileLine(null).what ? fileLine(lastDrive()) : l));
    async function look() {
        if (checked?.busy) return;
        checked = { ...checked, busy: true };
        tell();
        await Promise.race([reading, new Promise(resolve => setTimeout(resolve, 3000).unref())]); // this PC's parts, for the RAM's figure
        readOthers();
        const s = settings.get(), given = launch(s), file = STARTS.find(x => x.word === s.mode)?.file;
        // What the next start of the settings' mode locks for experts: the setting, else this PC's own figure for its file.
        const auto = file && fitHere(file, pcNow(), s.context, loads).ram, ram = s.ramGb != null ? { gb: s.ramGb, file: file?.id ?? s.mode, auto: false } : auto != null ? { gb: auto, file: file.id, auto: true } : null;
        const lines = withDrive(await checks({ repo, bash, env: env(given.env), starts: startsNow(), port: +(given.env.KEYHOLE_PORT ?? 8080), ours: !!child, dialogs: dialog !== pick, engine, ram }).catch(e => [{ what: "The look", ok: false, says: e.message, todo: "" }]));
        checked = { lines, when: Date.now() };
        hooks.say(`app: looked at this PC: ${lines.filter(l => l.ok === true).length} fine, ${lines.filter(l => l.ok === false).length} not fine, ${lines.filter(l => l.ok !== true && l.ok !== false).length} for some uses`);
        tell();
    }
    setTimeout(look, 0); // at every opening (about 2 s), once the host holds this owner: the start screen sums it up in one line

    // Claude Code on this engine: its command, if this PC has one, and the terminal it runs in while it is open.
    brief(WINDOWS ? "where" : "which", ["claude"], {}).then(done => { claudeAt = done.code === 0 ? done.out.split(/\r?\n/)[0].trim() : ""; tell(); });

    /** Opens Claude Code in a terminal of its own, in the working folder, on the engine that runs: code.sh with
     *  KEYHOLE_SERVED=1 starts only its client half (no rig, no server; the context is the engine's own). The
     *  terminal is a new console that cmd's `start /wait` opens and waits for, so the host knows when it is closed.
     *  On that command line stand only Git's bash and code.sh, by their whole paths (Keyhole's own, checked to hold
     *  no character cmd would read), and the effort's word; the folder is the process's working folder, and the
     *  rest are variables of its environment: KEYHOLE_MCP, the MCP servers the setting "MCP servers" switches on (their
     *  names, with commas between them), gives Claude Code those servers, and KEYHOLE_MCP_OWN is where the app keeps its
     *  own list of them. */
    function claudeCode() {
        if (!claudeAt) throw refuse(409, "Claude Code's command was not found on this PC");
        if (terminal) throw refuse(409, "Claude Code is open already");
        if (phase !== "ready") throw refuse(409, "the engine is not ready");
        if (hooks.busy()) throw refuse(409, "a reply is being written: stop it first");
        const starter = WINDOWS ? path.resolve(bash, "..", "..", "..", "bin", "bash.exe") : bash || "/bin/bash", script = path.join(repo, "code.sh"), folder = process.cwd();
        if ([starter, script].some(p => /["%^&|<>!\r\n]/.test(p))) throw refuse(409, "Keyhole's folder or Git's has a character in its path that a terminal's command line would read: start Claude Code from a terminal with code.sh (docs/setup.md)");
        const { effort, mcp } = settings.get(), port = launch(settings.get()).env.KEYHOLE_PORT ?? "8080";
        const servers = mcp.length ? { KEYHOLE_MCP: mcp.join(","), KEYHOLE_MCP_OWN: path.join(path.dirname(settings.file), "mcp-servers.json") } : {};
        const child = (opens ?? terminalOf)({ starter, script, effort, folder, env: env({ KEYHOLE_SERVED: "1", KEYHOLE_PORT: port, KEYHOLE_CLAUDE_IN: folder, KEYHOLE_NODE: process.execPath, ...servers }) });
        terminal = { child, folder, since: Date.now() };
        child.on("error", () => {});
        child.on("exit", () => { hooks.say(`app: Claude Code's terminal was closed after ${((Date.now() - terminal.since) / 1000).toFixed(0)} s`); terminal = null; for (const resolve of closed.splice(0)) resolve(); tell(); });
        hooks.say("app: Claude Code's terminal was opened");
        tell();
    }
    const closed = [];

    /** What the engine's word is (the panel's state) while the app holds the engine's state, or "" where the log's state stands. */
    const word = () => ({ idle: "Not started", waiting: "Waiting for the rig", starting: "Starting", stopping: "Stopping", ended: "The engine has stopped" })[phase] ?? (phase === "loading" && !load ? "Loading the model" : "");

    /** A saved model of one's own by its id, or a refusal. */
    const ownOf = id => settings.get().own.find(p => p.id === id) ?? (() => { throw refuse(400, "there is no model of one's own by that id"); })();
    /** Checks a start's choices, each by its rule; a mode must be one of the modes' words, or `own` with the id of a
     *  model of one's own (`own`, else the one the settings have chosen). */
    function choose(b) {
        const mode = String(b.mode ?? "");
        if (mode !== OWN && !modes.some(m => m.word === mode)) throw refuse(400, "a mode is one of the launch script's words");
        const own = mode === OWN ? ownOf(typeof b.own === "string" ? b.own : settings.get().ownId) : null, takes = contexts(mode, own?.family);
        const effort = b.effort ?? settings.get().effort, context = b.context ?? settings.get().context;
        if (!["low", "medium", "high", "xhigh", "max"].includes(effort)) throw refuse(400, "the effort is low, medium, high, xhigh or max");
        if (context !== AUTO && !takes.includes(context)) throw refuse(400, `the context of ${own ? own.name : mode} is one of ${takes.join(", ")}, or 0 for this PC's longest`);
        return { mode, effort, context, folder: real(b.folder ?? settings.get().folder), ...(own && { own: { id: own.id, name: own.name } }) };
    }

    /** Checks a model of one's own with the engine (`inspect`), one check at a time. With `id`, a saved one: the family
     *  found is kept with it, for its starts' flags (app/engine/modes.mjs). */
    async function check(files, id = "") {
        if (checking) throw refuse(409, "a check of a model's files is running: wait for it");
        checking = { id, since: Date.now() };
        tell();
        try {
            const said = await inspect(engine, files);
            const family = Object.hasOwn(FAMILIES, said.family) ? said.family : "", now = settings.get().own, at = now.findIndex(p => p.id === id && JSON.stringify(ownFiles(p, false)) === JSON.stringify(files));
            if (at >= 0 && now[at].family !== family) try { settings.set({ own: now.map((p, i) => (i === at ? { ...p, family } : p)) }); } catch {}
            hooks.say(`app: the engine checked a model's files: ${said.ok ? "it would start" : "it would not start"}${family ? `, ${family}` : ""}, ${said.errors.length} errors, ${said.warnings.length} warnings`);
            return said;
        } finally { checking = null; tell(); }
    }

    /** A start: the rig waited for and taken, the port found free, the engine started. The choices and the settings
     *  reach the engine as arguments and variables of its process, never as text of a command line, and each value has
     *  passed its setting's check (app/settings.mjs, `launch`). A setting the mode's engine does not take is left out
     *  (`only`), and kept for the modes that do. A stop while the start waits ends the wait; a start that cannot begin
     *  says why, in words the page shows, and leaves the rig free. So does one that fails inside the app (the settings'
     *  file refused by an antivirus, a full drive, the engine's log that cannot be opened): its error is the page's
     *  words, and the host goes on. */
    async function begin(choice) {
        const mine = (attempt = { abort: new AbortController() }), held = { rig: null, run: null };
        try {
            await beginning(choice, mine, held);
        } catch (e) {
            hooks.say(`app: a start failed inside the app (${e.code ?? e.name ?? "error"})`);
            if (held.run) return; // the engine runs, and its end is watched: what failed after it began is the log's line alone
            held.rig?.release();
            failed(mine, `the app could not start the engine: ${e.message}`);
        }
    }
    async function beginning(choice, mine, held) {
        settings.set({ mode: choice.mode, effort: choice.effort, context: choice.context, folder: choice.folder, ...(choice.own && { ownId: choice.own.id }) });
        hooks.move(choice.folder);
        hooks.effort(choice.effort);
        [phase, ran, why, holder, said, winpid, since, load, tail, size, usage, advised] = ["starting", choice, "", "", [], 0, Date.now(), null, [], -1, null, null];
        const gone = () => mine !== attempt || mine.abort.signal.aborted;
        tell(); // the page hears of the start before its answer comes back
        // This PC's defaults for the file (fit.mjs): the context where the choice is "auto", the RAM to lock where no setting
        // names one. Before this PC's parts are read (a second or so after the app opens) they wait for them, 3 s at most;
        // without them, 32,768 and the mode's own RAM.
        await Promise.race([reading, new Promise(resolve => setTimeout(resolve, 3000))]);
        if (gone()) return ended(mine);
        // The context and the RAM where the settings say "auto": the chosen file's on this PC, reckoned at each start, and
        // kept "auto" (so that a start of another file reckons its own).
        const auto = fitHere(STARTS.find(s => s.word === choice.mode)?.file, pcNow(), choice.context === AUTO ? 0 : choice.context, loads);
        ran = choice = { ...choice, context: choice.context === AUTO ? auto.context ?? 32768 : choice.context };
        const given = launch(settings.get(), choice.mode);
        used = JSON.stringify(given);
        startedWith = settings.get();
        const port = +(given.env.KEYHOLE_PORT ?? 8080), key = given.env.KEYHOLE_LAN_KEY;
        hooks.port(port);
        const lanAt = await lanStart(port, key);
        const vars = { ...given.env, ...lanAt, KEYHOLE_CTX: String(choice.context), ...ramVars(STARTS.find(s => s.word === choice.mode)?.file, pcNow(), choice.context, given.env, loads) };
        hooks.say(`app: a start for a context of ${choice.context}`);
        tell();
        // A model of one's own is checked again first (its files may have changed since it was saved): a start that would
        // stop at its load is said here, in the engine's own words, and the family found gives the flags.
        let own = null;
        if (choice.own) {
            own = settings.get().own.find(p => p.id === choice.own.id);
            if (!own) return failed(mine, "that model of one's own is no longer saved");
            const said = await check(ownFiles(own, false), own.id).catch(e => ({ ok: false, errors: [e.message] }));
            if (gone()) return ended(mine);
            if (!said.ok) return failed(mine, `${own.name} would not start: ${said.errors.join("; ") || "the engine's check says so"}`);
            own = settings.get().own.find(p => p.id === own.id) ?? own;
        }
        const made = plan(own ? { own } : choice.mode, vars, repo, given.flags), away = absentFor(own ? OWN : choice.mode);
        if (away || made.error) return failed(mine, away || made.error);
        const rig = (held.rig = await take(repo, { signal: mine.abort.signal, told: who => { if (!gone()) { [phase, holder] = who ? ["waiting", who] : ["starting", ""]; tell(); } } }));
        if (!rig) return ended(mine);
        if (gone()) { rig.release(); return ended(mine); }
        [phase, holder] = ["starting", ""];
        tell();
        if (await answers(port)) { rig.release(); return failed(mine, `port ${port} already answers: another server runs there (this engine in another window, or another program). Close it and start again`); }
        const found = [...pending.splice(0), ...(await gpu.look())]; // Windows' resets of the GPU since the last look: the log's first lines
        reset = { when: "start", since: found[0]?.since ?? null, list: found };
        if (found.length) hooks.say(`app: Windows logged ${found.length} reset${found.length === 1 ? "" : "s"} of the GPU since the app's last look`);
        if (gone()) { pending.unshift(...found); rig.release(); return ended(mine); }
        const run = (held.run = launchEngine({ root: repo, program: engine, args: served(made.args, vars, port, made.family), env: env({ ...vars, ...made.env }), log, rig, first: found.map(r => r.line + "\n").join("") }));
        [child, winpid, phase, since] = [run, run.child.pid ?? 0, "loading", Date.now()];
        run.ended.then(async code => {
            rig.release();
            if (mine !== attempt) return;
            const asked = phase === "stopping", pid = winpid;
            hooks.gone();
            const words = lastWords(log, hooks.note()); // why it ended, in the log's words
            [child, winpid, holder, usage, hw] = [null, 0, "", null, null];
            unwatch();
            // The engine's process may still be letting go of its memory once it has ended: on the real engine it was still
            // listed half a second later. Nothing is said to have stopped, and no next start begins, before it is gone.
            const after = pid ? await vanished(pid) : 0;
            teardown = after;
            if (asked) phase = "idle";
            else [phase, why, advised] = ["ended", words || `the engine ended with status ${code} before it said anything`, advice(words, adviceAt())];
            if (!asked) look(); // what this PC has, after an engine that ended by itself
            hooks.say(`app: the engine ended (status ${code}) ${((Date.now() - since) / 1000).toFixed(1)} s after its start${asked ? ", as asked" : ", by itself"}; its process was gone ${(after / 1000).toFixed(1)} s later`);
            settle(asked);
            if (!asked) lookAfter(mine); // did Windows reset the GPU?
        }).catch(e => hooks.say(`app: the engine's end was not followed to its last step (${e.code ?? e.name ?? "error"})`));
        hooks.started();
        tell();
    }
    /** A start that could not begin: why, in the page's words. */
    function failed(mine, words) {
        if (mine !== attempt) return;
        if (phase === "stopping") return ended(mine);
        [phase, why, holder, said, advised] = ["ended", words, "", [words], advice(words, adviceAt())];
        look();
        hooks.say("app: a start could not begin");
        tell();
    }
    /** A start that was stopped before its engine ran. */
    function ended(mine) {
        if (mine !== attempt) return;
        [phase, holder] = ["idle", ""];
        settle(true);
    }
    /** After a stop: whoever waited for it hears, and a restart's next start begins. */
    function settle(asked) {
        if (asked) for (const resolve of stopped.splice(0)) resolve();
        tell();
        if (asked && next) { const choice = next; next = null; begin(choice); }
    }
    const starting = () => ["starting", "waiting"].includes(phase);
    /** What the advice after a start is reckoned from: the settings, this PC, the start's file and its load. */
    const adviceAt = () => ({ settings: settings.get(), pc, file: STARTS.find(s => s.word === ran?.mode)?.file, load });

    // Stop: a start that waits for the rig stops waiting; an engine that runs is asked to stop, and ended 3 s later if it
    // is still there (app/engine/serve.mjs); the rig is freed once it is gone.
    const stopped = [];
    function stop() {
        if (!child && !starting() && phase !== "stopping") return Promise.resolve();
        const done = new Promise(resolve => stopped.push(resolve));
        if (phase === "stopping") return done;
        phase = "stopping";
        hooks.abort();
        tell();
        if (child) child.stop(); else attempt?.abort.abort();
        return done;
    }

    return {
        view, word,
        /** The engine answers: it is ready. */
        answered() { if (phase === "loading") { phase = "ready"; tell(); } },
        /** Whether the host should look for the engine's answer. */
        looking: () => phase === "loading" || phase === "ready",
        /** Where the network's other devices reach the engine, and their key; null where the start let none in. */
        lan: () => lan,
        stop,
        /** Whether Claude Code holds the engine now: then the chat sends nothing. */
        claudeOpen: () => !!terminal,
        /** The host's end: a Claude Code that is open keeps the engine until its terminal is closed; then it stops. */
        async end() {
            closing = true; // first: a tune that ends meanwhile does not start the engine again
            await makes.stop(); // a file being made is not left half written, nor the engine making it running
            await bench.stop(); // nor a measurement's engine left running, or the rig held
            await tunes.stop(); // nor a tune's
            if (terminal) { hooks.say("app: the window is closed; the engine stays until Claude Code's terminal is closed"); await new Promise(resolve => closed.push(resolve)); }
            return stop();
        },
        routes: {
            "POST /api/app/check": () => { look(); tunes.look(); return {}; }, // this PC looked at again, each file's tune with it
            // The logs, opened on this PC: the engine's (results/cache/code.log), the last run's that did not close, or the
            // folder of the logs with the engine's selected. Only these: no path comes from the page.
            "POST /api/app/open-log": b => {
                const which = String(b.which ?? "");
                if (which === "last" && !crashed?.log) throw refuse(404, "the last run's log was not kept");
                if (!["engine", "last", "logs"].includes(which)) throw refuse(400, "a log is the engine's, the last run's, or the logs' folder");
                const target = which === "last" ? crashed.log : log;
                if (!fs.existsSync(target)) throw refuse(404, `${path.relative(repo, target)} is not there`);
                shows(target, which !== "logs");
                return {};
            },
            // The notice of the last run that did not close, put away.
            "POST /api/app/crash-seen": () => { crashed = null; tell(); return {}; },
            "POST /api/app/claude": () => { claudeCode(); return {}; },
            "POST /api/app/download": b => { modelsThere(); fetched.start(String(b.file ?? b.model ?? "")); return {}; },
            "POST /api/app/verify": b => { fetched.check(String(b.file ?? "")); return {}; },
            "POST /api/app/delete": b => {
                if (makes.uses(String(b.file ?? ""))) throw refuse(409, "a file is being made from it or into it: wait for it, or stop it");
                fetched.remove(String(b.file ?? ""));
                return {};
            },
            "POST /api/app/pause": b => { fetched.pause(String(b.file ?? b.model ?? "")); return {}; },
            "POST /api/app/cancel": b => { fetched.cancel(String(b.file ?? b.model ?? "")); return {}; },
            "POST /api/app/make": b => { modelsThere(); makes.start(String(b.file ?? ""), { again: b.again === true }); return {}; },
            "POST /api/app/make-stop": () => { makes.stop(); return {}; },
            "POST /api/app/start": b => {
                if (makes.busy()) throw refuse(409, "a model file is being made: wait for it, or stop it");
                if (bench.busy()) throw refuse(409, "this PC is being measured: wait for it, or stop it");
                if (tunes.busy()) throw refuse(409, "this card is being tuned: wait for it, or stop it");
                if (child || starting() || phase === "stopping") throw refuse(409, "the engine runs: stop it first, or restart it");
                if (hooks.busy()) throw refuse(409, "a reply is being written: stop it first");
                begin(choose(b));
                return {};
            },
            "POST /api/app/stop": () => { stop(); return {}; },
            // Measure this PC (bench.mjs); with `stop`, the engine that serves is stopped first, the person's click asking for it.
            "POST /api/app/bench": async b => {
                if (makes.busy()) throw refuse(409, "a model file is being made: wait for it, or stop it");
                if (tunes.busy()) throw refuse(409, "this card is being tuned: wait for it, or stop it");
                if (b.stop === true) await stop();
                bench.start(String(b.word ?? ""));
                return {};
            },
            "POST /api/app/bench-stop": async () => { await bench.stop(); return {}; },
            "POST /api/app/bench-save": () => ({ file: bench.save() }),
            // Tune for this card (tune.mjs), or with `check` its saved tune judged again. An engine that runs is stopped
            // first where the person's click asks for it (`stop`), and started again after with the file, mode, folder and
            // model of one's own it ran, and the effort and context the settings say then (a start, which the settings
            // keep as their start again); a reply being written is stopped with it only where the click says so too
            // (`reply`).
            "POST /api/app/tune": async b => {
                if (makes.busy()) throw refuse(409, "a model file is being made: wait for it, or stop it");
                if (bench.busy()) throw refuse(409, "this PC is being measured: wait for it, or stop it");
                const was = !!child || starting();
                if (was && b.stop !== true) throw refuse(409, "the engine is running: stop it first");
                if (was && hooks.busy() && b.reply !== true) throw refuse(409, "a reply is being written: stop it first");
                const s = settings.get(), again = ran && { mode: ran.mode, effort: s.effort, context: s.context, folder: ran.folder, ...(ran.own && { own: ran.own.id }) };
                await tunes.start(String(b.word ?? ""), { check: b.check === true,
                    before: was ? () => stop() : null,
                    after: was && again ? () => { if (!closing && !child && !starting() && phase !== "stopping") begin(choose(again)); } : null });
                return {};
            },
            "POST /api/app/tune-stop": async () => { await tunes.stop(); return {}; },
            "POST /api/app/tune-forget": async b => ({ said: await tunes.forget(String(b.word ?? "")) }),
            "POST /api/app/restart": b => {
                if (makes.busy()) throw refuse(409, "a model file is being made: wait for it, or stop it");
                if (bench.busy()) throw refuse(409, "this PC is being measured: wait for it, or stop it");
                if (tunes.busy()) throw refuse(409, "this card is being tuned: wait for it, or stop it");
                const choice = choose(b);
                if (child || starting() || phase === "stopping") { next = choice; stop(); } else begin(choice);
                return {};
            },
            "POST /api/app/pick": async b => {
                if (b.file === true) {
                    const chosen = await dialog(typeof b.from === "string" && path.isAbsolute(b.from) ? path.dirname(b.from) : "", true, PICKS[b.what] ?? PICKS.lora);
                    return { file: chosen ? realFile(chosen) : "" };
                }
                const chosen = await dialog(typeof b.from === "string" && path.isAbsolute(b.from) ? b.from : "");
                if (!chosen) return { folder: "" };
                const dir = real(chosen);
                return { folder: dir, wide: hooks.wide(dir) };
            },
            "POST /api/app/folder": b => { const dir = real(b.folder); return { folder: dir, wide: hooks.wide(dir) }; },
            "POST /api/app/settings": async b => {
                const now = settings.set(b.set ?? {});
                hooks.settings?.(now);
                if (["switches", "models"].some(k => k in (b.set ?? {}))) tunes.look(); // a switch over the shapes, or another folder of files
                if ("lan" in (b.set ?? {}) || "lanKey" in (b.set ?? {})) { await switchLan(); await lookNear().catch(() => {}); } // at once, where the engine runs
                tell();
                return { settings: settings.get() };
            },
            // Models of one's own: a check of their files by the engine (a saved one by `id`, or the files of `own`, each
            // checked by settings.mjs's rules first), a save (a new one is given an id from its name), a delete, a choice.
            "POST /api/app/own-check": async b => {
                const saved = typeof b.id === "string" && b.id ? ownOf(b.id) : null;
                let files;
                try { files = ownFiles(saved ?? b.own, !saved); } catch (e) { throw refuse(400, e.message); }
                return { check: await check(files, saved?.id ?? "") };
            },
            "POST /api/app/own-save": b => {
                const p = b.own, now = settings.get().own;
                if (typeof p !== "object" || p === null) throw refuse(400, "a model of one's own is given as its names and files");
                let id = typeof p.id === "string" && p.id ? p.id : "";
                if (!id) {
                    const stem = String(p.name ?? "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 28) || "model";
                    for (let n = 1; !id || now.some(q => q.id === id); n++) id = n === 1 ? stem : `${stem}-${n}`;
                }
                const old = now.find(q => q.id === id), same = old && JSON.stringify(ownFiles(old, false)) === JSON.stringify(ownFiles(p, false));
                const next = { ...p, id, family: same ? old.family : "" }; // other files: the family is the next check's to say
                const set = settings.set({ own: old ? now.map(q => (q.id === id ? next : q)) : [...now, next], ownId: id });
                hooks.settings?.(set);
                tell();
                return { id, settings: set };
            },
            "POST /api/app/own-delete": b => {
                const id = ownOf(String(b.id ?? "")).id, s = settings.get();
                const set = settings.set({ own: s.own.filter(p => p.id !== id), ...(s.ownId === id && { ownId: "" }) });
                hooks.settings?.(set);
                tell();
                return { settings: set };
            },
            "POST /api/app/own-choose": b => {
                const id = b.id === "" ? "" : ownOf(String(b.id ?? "")).id, set = settings.set({ ownId: id });
                hooks.settings?.(set);
                tell();
                return { settings: set };
            },
            // The notice of a newer release, dismissed for that version (host/updates.mjs).
            "POST /api/app/update-dismiss": b => { if (!updates) throw refuse(404, "there is no check for updates here"); updates.dismiss(String(b.version ?? "")); return {}; },
            // The update in one click (host/update-install.mjs): downloaded, checked and unpacked beside this folder; then,
            // at the person's word, the new version started and this app quit.
            "POST /api/app/update": () => { if (!updates) throw refuse(404, "there is no check for updates here"); updates.install(); return {}; },
            "POST /api/app/update-restart": () => { if (!updates) throw refuse(404, "there is no check for updates here"); updates.restart(); return {}; },
        },
    };
}
