// Background commands: a command of the tool Bash given `background`, asked for as every command is, then run in the
// host's job (tools/job.mjs) while the turn goes on and after it has ended; the call answers at once with the job's
// number and the file its output goes to. That file is the host's own, in a folder of each conversation's beside the
// conversations' folder's jobs directory (jobs/ID), so that the project is not littered; the tool Read reads
// there unasked (host/allow.mjs). At most MOST run at once; a file stops growing at CAP, with a line that says so. The
// tool Stop ends one with all it started, as the page's Stop does; the app's end ends them all, as it ends every
// command; a turn's end does not. When one ends, the model is told in a line, with the last lines of its output: with
// its turn's next tool result, or with the person's next message (no turn starts by itself). The page shows a job in
// its command's row: its last lines while it runs, then how it ended (`job` on the call's item).
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { WINDOWS } from "../common.mjs";
import { shellEnv } from "../tools/bash.mjs";
import { endTree, exactly } from "../tools/run.mjs";

export const MOST = 4, CAP = 10 * 1024 * 1024;
const SHOWN = 6, KEPT = 3, WIDE = 400, AFTER_MS = 250, EVERY_MS = 500;
/** A command in a line: its first, cut at 80 characters. */
const short = command => { const lines = command.trim().split("\n"), line = lines[0]; return line.length > 80 ? line.slice(0, 77) + "..." : lines.length > 1 ? line + " ..." : line; };
const seconds = ms => Math.round(ms / 1000);

/** The background jobs of a host: `folder` holds each conversation's output files; `update(job, view)` tells the page and
 *  the conversation how a job stands (`view`, as the call's item keeps it under `job`). */
export function jobs({ folder, update, cap = CAP }) {
    const all = new Map(), notes = new Map(); // the jobs by number; what each conversation's model is yet to be told
    let last = 0;
    const view = j => ({ n: j.n, path: j.path, state: j.state, since: j.since, tail: j.lines.slice(-SHOWN).join("\n").trimEnd(), ...(j.state !== "running" && { ms: j.ms, code: j.code }) });
    const running = () => [...all.values()].filter(j => j.state === "running");
    const told = (chat, line) => notes.set(chat, [...(notes.get(chat) ?? []), line]);
    /** The folder of a conversation's output files. */
    const place = chat => path.join(folder, chat);

    /** Takes a piece of a job's output: into its file up to the cap, and into its last lines (a line is what follows its
     *  last carriage return, as a terminal shows a line drawn again). */
    function take(j, text) {
        if (j.written < cap) {
            const bytes = Buffer.from(text), room = cap - j.written;
            fs.writeSync(j.out, room >= bytes.length ? bytes : bytes.subarray(0, room));
            j.written += Math.min(room, bytes.length);
            if (j.written >= cap) fs.writeSync(j.out, `\n[Keyhole: the output stops here, at ${cap / 1024 / 1024} MB; the job runs on]\n`);
        }
        const parts = text.replace(/\r\n/g, "\n").split("\n");
        j.lines[j.lines.length - 1] += parts[0];
        j.lines.push(...parts.slice(1));
        j.lines = j.lines.slice(-50).map(line => line.slice(line.lastIndexOf("\r") + 1).slice(-WIDE));
        if (!j.timer) j.timer = setTimeout(() => { j.timer = null; if (j.state === "running") update(j, view(j)); }, EVERY_MS);
    }

    function ended(j, code) {
        if (j.state !== "running") return;
        clearTimeout(j.timer);
        Object.assign(j, { state: j.stopping ? "stopped" : "ended", code: code ?? null, ms: Date.now() - j.since });
        try { fs.closeSync(j.out); } catch {}
        const lasts = j.lines.filter(line => line.trim()).slice(-KEPT).map(line => "  " + line).join("\n");
        // The model's own Stop says how it went in its result; any other end is told.
        if (j.stopping !== "model") told(j.chat, `Background job ${j.n} (${short(j.command)}) ${j.stopping ? `was stopped by the user after ${seconds(j.ms)} s` : `ended: exit ${j.code} after ${seconds(j.ms)} s`}; output: ${j.path}`
            + (lasts ? `\n${lasts}` : ""));
        update(j, view(j));
        for (const done of j.waiting.splice(0)) done();
    }

    return {
        place,
        /** Whether no more may start now. */
        full: () => running().length >= MOST,
        /** Whether a job of the conversation `chat` that still runs started in the last `ms`: a server it starts may not
         *  answer yet (tools/look.mjs waits for it). */
        young: (chat, ms) => running().some(j => j.chat === chat && Date.now() - j.since < ms),
        /** Starts `command` for the call `call` of the conversation `chat`, with the tools' environment `env`: the words the
         *  call answers with. */
        start(command, { chat, call, env }) {
            if (running().length >= MOST) throw new Error(`${MOST} background jobs run already (${running().map(j => j.n).join(", ")}): Stop one first, or run this without background`);
            if (!env.bash) throw new Error("Git for Windows' bash was not found on this PC: commands cannot run");
            const at = place(chat);
            fs.mkdirSync(at, { recursive: true });
            // Its number: the host's next, and above every file this conversation's folder holds from an earlier run.
            last = Math.max(last, ...fs.readdirSync(at).map(name => parseInt(name)).filter(Number.isInteger)) + 1;
            const n = last, file = path.join(at, `${n}.log`), { args, env: shell } = exactly(command, shellEnv(env)), job = WINDOWS && env.job;
            const child = job ? spawn(job.exe, ["job", "run", job.name, env.bash, ...args], { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], env: shell })
                : spawn(env.bash, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], env: shell, detached: !WINDOWS });
            const j = { n, chat, call, command, path: file, state: "running", since: Date.now(), lines: [""], written: 0, out: fs.openSync(file, "w"), child, waiting: [], timer: null, stopping: "",
                kill: () => endTree(child, { program: env.bash, env: shell, shell: true, jobbed: !!job }) };
            all.set(n, j);
            for (const pipe of [child.stdout, child.stderr]) pipe.setEncoding("utf8").on("data", text => take(j, text));
            child.on("error", e => { take(j, `[the command could not start: ${e.message}]\n`); ended(j, 1); });
            // What the command left running holds its output's pipes open: once it has ended, its output is taken a moment
            // more, then the pipes are let go (tools/run.mjs says why).
            child.on("exit", code => setTimeout(() => { for (const pipe of [child.stdout, child.stderr]) pipe.destroy(); ended(j, code); }, AFTER_MS));
            update(j, view(j));
            return `Background job ${n} started. Its output goes to ${file}: Read it there. Stop ends the job.`;
        },
        /** Ends the job `n` of the conversation `chat` with all it started (`by`: the model's tool Stop, or the person from
         *  the page), and waits for its end: the words the tool Stop answers with. */
        async stop(n, { chat, by = "model" }) {
            const j = all.get(n);
            if (!j || j.chat !== chat) throw new Error(`there is no background job ${n} in this conversation`);
            if (j.state !== "running") return `Background job ${n} had ended already: exit ${j.code} after ${seconds(j.ms)} s; output: ${j.path}`;
            j.stopping = by;
            const gone = new Promise(resolve => j.waiting.push(resolve));
            j.kill();
            await Promise.race([gone, new Promise(resolve => setTimeout(resolve, 5000))]);
            return `Background job ${n} stopped after ${seconds(Date.now() - j.since)} s; output: ${j.path}`;
        },
        /** What the model of the conversation `chat` is yet to be told of its jobs' ends, once: lines, or "". */
        told(chat) { const lines = notes.get(chat) ?? []; notes.delete(chat); return lines.join("\n"); },
        /** A conversation opened again: a job its items say runs that is not this host's any more ended with the app. */
        settle(chat) {
            for (const item of chat.items) {
                if (item.job?.state !== "running") continue;
                const j = all.get(item.job.n);
                item.job = j && j.chat === chat.id && j.call === item.id ? view(j) : { ...item.job, state: "gone" };
            }
        },
        /** The app's end: every job ends, as every command does; resolves once they are ended with all they started. */
        end: () => Promise.all(running().map(j => { j.stopping = "app"; return j.kill(); })),
    };
}
