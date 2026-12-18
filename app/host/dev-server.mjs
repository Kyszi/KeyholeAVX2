// A project's dev server, started by the person from the preview pane (web/pane/preview.js) for a page that runs only
// through it: a build tool's (Vite's index.html loads /src/main.ts, which a browser runs only once the tool has made it
// JavaScript). The command is the project's own script, from the package.json nearest the page ("dev", else "start", else
// "serve"), run as the model's commands run (tools/bash.mjs: Git's bash, the same environment, in the host's job, so that
// it ends with the app), in that package's folder, with BROWSER=none so that it opens no browser of its own. Its address
// is the first one at localhost that it writes (Vite: "Local: http://localhost:5173/"); it is shown in the pane once
// written. Nothing is installed: a package whose node_modules is missing is said to need `npm install` first.
// The model may have written the package's scripts, so a start is a command like any other: the pane shows it in the
// question a command gets (`subject`: the command, its folder, and each script the manager runs for it, its pre and
// post scripts included), and `start` runs it only while the package still says exactly what was shown.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { WINDOWS, fail, under } from "../common.mjs";
import { shellEnv } from "../tools/bash.mjs";
import { endTree, exactly } from "../tools/run.mjs";

const SCRIPTS = ["dev", "start", "serve"], WAIT_MS = 60000, KEEP = 16000; // the scripts tried, in order; how long its address is waited for; the output's characters kept
const ANSI = /\x1b\[[0-9;?]*[ -\/]*[@-~]|\x1b\][^\x07]*\x07/g; // colours and links in a terminal's output
const ADDRESS = /\bhttps?:\/\/(?:localhost|127\.0\.0\.1|\[::1\]|0\.0\.0\.0):(\d{2,5})\b/;

/** The dev script of the page at `rel` in the folder `root`: the package.json nearest the page's folder, up to the root,
 *  that has one of SCRIPTS; its folder (relative, "" for the root), the script's name and text, the command that runs it
 *  by the package's manager (by its lock file: pnpm, yarn, bun, else npm), whether its packages are installed (a
 *  node_modules beside it or above it, up to the root), and `subject`, what the person is shown before it runs: the
 *  command, the folder, and the texts of the scripts `pre<name>`, `<name>` and `post<name>` that the package has (npm,
 *  Yarn 1 and Bun run all three in that order; a manager that skips the pre and post scripts runs less than is shown).
 *  Null where there is none. */
export function devScript(root, rel) {
    const page = path.resolve(root, String(rel ?? ""));
    if (!under(page, root)) return null;
    for (let dir = path.dirname(page); ; dir = path.dirname(dir)) {
        let pkg = null;
        try { pkg = JSON.parse(fs.readFileSync(path.join(dir, "package.json"), "utf8")); } catch {}
        const name = SCRIPTS.find(s => typeof pkg?.scripts?.[s] === "string" && pkg.scripts[s].trim());
        if (name) {
            const up = [];
            for (let d = dir; ; d = path.dirname(d)) { up.push(d); if (d === root || d === path.dirname(d)) break; }
            const has = file => up.some(d => fs.existsSync(path.join(d, file)));
            const manager = has("pnpm-lock.yaml") ? "pnpm" : has("yarn.lock") ? "yarn" : has("bun.lockb") || has("bun.lock") ? "bun" : "npm";
            const rel = path.relative(root, dir).replaceAll("\\", "/"), command = `${manager} run ${name}`;
            const runs = [`pre${name}`, name, `post${name}`].filter(s => typeof pkg.scripts[s] === "string").map(s => `${s}: ${pkg.scripts[s]}`);
            return { dir: rel, script: name, text: pkg.scripts[name], command, manager, installed: has("node_modules"), subject: [command, ...(rel ? [`in: ${rel}`] : []), ...runs].join("\n") };
        }
        if (dir === root || dir === path.dirname(dir)) return null;
    }
}

/** The dev servers of the host's state `h` (start.mjs) that the person started: `start` for a page's package (once: a
 *  second start of the same folder gives the first), `stop` by its port, and `list` of those that run. */
export function devServers(h) {
    const running = new Map(); // the package's folder (whole, as Windows compares names) -> { dir, command, port, pid, child, output, ready }
    const key = dir => (WINDOWS ? dir.toLowerCase() : dir);

    /** Starts the dev script of the page at `rel`, which the person was shown as `shown` (its `subject`): where the
     *  package says anything else now, nothing runs. */
    function start(rel, shown) {
        if (!h.env.bash) throw fail(400, "Git for Windows' bash was not found on this PC: no command can run");
        const s = devScript(h.root, rel);
        if (!s) throw fail(404, "no package.json beside the page or above it has a dev, start or serve script");
        if (shown !== s.subject) throw fail(409, "the package's scripts are not what was shown (they changed since, or nothing was shown): look again, and start it from what is shown then");
        if (!s.installed) throw fail(409, `the project's packages are not installed (it has no node_modules): ask the model to run \`${s.manager} install\`, then start it again`);
        const dir = path.join(h.root, s.dir), held = running.get(key(dir));
        if (held) return held.ready;
        // As a command of the tools is run (tools/bash.mjs), `exactly`, so that the shell stays the process this one
        // started: given one simple command with -c, Git's bash handed it to a new Windows process of its own and ended,
        // and neither taskkill /T on it nor Git's `ps` found npm and the server any more, which then outlived their Stop
        // and the app's quit.
        const { args, env } = exactly(s.command, { ...shellEnv(h.env), BROWSER: "none" }), job = WINDOWS && h.env.job;
        const child = job ? spawn(job.exe, ["job", "run", job.name, h.env.bash, ...args], { cwd: dir, env, windowsHide: true, stdio: ["ignore", "pipe", "pipe"] })
            : spawn(h.env.bash, args, { cwd: dir, env, windowsHide: true, stdio: ["ignore", "pipe", "pipe"], detached: !WINDOWS });
        const it = { dir: s.dir, command: s.command, port: 0, pid: child.pid, child, output: "",
            kill: () => endTree(child, { program: h.env.bash, env, shell: true, jobbed: !!job }) }; // with all it started (tools/run.mjs)
        running.set(key(dir), it);
        it.ready = new Promise((resolve, reject) => {
            const failed = why => { clearTimeout(timer); reject(fail(502, `${why}${it.output.trim() ? `; it wrote: ${it.output.trim().slice(-1500)}` : ""}`)); };
            const timer = setTimeout(() => failed(`\`${s.command}\` wrote no address at localhost in ${WAIT_MS / 1000} s`), WAIT_MS);
            const take = chunk => {
                it.output = (it.output + String(chunk).replace(ANSI, "")).slice(-KEEP);
                const m = !it.port && ADDRESS.exec(it.output);
                if (m) { it.port = +m[1]; clearTimeout(timer); resolve({ port: it.port, url: `http://localhost:${it.port}/`, pid: it.pid, command: s.command, dir: s.dir }); }
            };
            for (const pipe of [child.stdout, child.stderr]) pipe.setEncoding("utf8").on("data", take);
            child.on("error", e => { running.delete(key(dir)); failed(`\`${s.command}\` could not start: ${e.message}`); });
            child.on("exit", code => {
                running.delete(key(dir));
                if (!it.port) failed(`\`${s.command}\` ended (status ${code}) before it wrote its address`);
            });
        });
        it.ready.catch(() => stopIt(it)); // one that failed to say its address is not left running
        return it.ready;
    }

    /** Ends a server with all it started; resolves once that is done. */
    function stopIt(it) {
        running.delete(key(path.join(h.root, it.dir)));
        if (it.child.exitCode !== null || it.child.signalCode !== null) return Promise.resolve();
        return it.kill();
    }

    return {
        start,
        /** Stops the server at `port`; resolves once it is ended. */
        stop(port) {
            const it = [...running.values()].find(r => r.port && r.port === +port);
            if (!it) throw fail(404, "no dev server started here runs at that port");
            return stopIt(it);
        },
        list: () => [...running.values()].filter(r => r.port).map(r => ({ port: r.port, pid: r.pid, dir: r.dir, command: r.command })),
        /** The app's quit: every server ends; resolves once they are ended. */
        end: () => Promise.all([...running.values()].map(stopIt)),
    };
}
