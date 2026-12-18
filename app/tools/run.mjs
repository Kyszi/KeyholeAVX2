// Programs the tools run: Git's bash, found by its whole path, and a run of a program to its end, killed with all
// it started when it takes too long or the person stops it.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { WINDOWS } from "../common.mjs";

const HEAD = 2000, TAIL = 6000; // of a command's output: its start, and its end, where the error is
const AFTER_MS = 250; // the output still taken once the program itself has ended (`run`)

/** Git's own bash on Windows, by its whole path: the one beside `given` (Git\bin\bash.exe),
 *  or beside the git.exe that the PATH has (in Git\cmd or Git\mingw64\bin). Never a plain "bash", which can be
 *  the one in System32, WSL's. It is the shell itself, Git\usr\bin\bash.exe, not its starter in Git\bin: a
 *  command is killed with all it started, and for that the process this program starts must be the shell (`run`). */
export function gitBash(given) {
    if (!WINDOWS) return given || "/bin/bash";
    const from = given ? [path.dirname(given)] : (process.env.PATH ?? "").split(path.delimiter).filter(dir => dir && fs.existsSync(path.join(dir, "git.exe")));
    for (const dir of from) {
        for (let home = dir; home !== path.dirname(home); home = path.dirname(home)) {
            if (fs.existsSync(path.join(home, "usr", "bin", "bash.exe"))) return path.join(home, "usr", "bin", "bash.exe");
        }
    }
    return "";
}

/** Git's bash's arguments and environment (`env`, the command's own: bash.mjs's `shellEnv`) that make it run `command`
 *  exactly as it is written. bash is an MSYS program, whose runtime parses its own command line again: a command given
 *  as an argument was not always the command that ran (one without a space lost its quotes and backslashes, had its *
 *  and ~ expanded and was cut at a newline, and in any one a doubled backslash was halved). A variable of the
 *  environment reaches bash as it is: bash takes the command from there and runs it (`eval`), and does not pass the
 *  variable on to the programs the command starts. */
export const exactly = (command, env) => ({ args: ["-c", 'declare +x KEYHOLE_SHELL_COMMAND; eval "$KEYHOLE_SHELL_COMMAND"'], env: { ...env, KEYHOLE_SHELL_COMMAND: command } });

/** A program `run` started (or a background job, host/jobs.mjs, or a dev server, host/dev-server.mjs), ended with
 *  everything it started: through its runner's own job where it is `jobbed`; else, for Git's bash (`shell`), with what
 *  Git's own `ps` knows it started (`run` says why); else by its process id and the tree Windows knows. Resolves once
 *  the end is made (taskkill has ended), so that a host that quits does not end before it. */
export function endTree(child, { program, env, shell, jobbed }) {
    const end = pids => new Promise(resolve => spawn("taskkill", ["/F", "/T", ...pids.flatMap(pid => ["/PID", String(pid)])], { stdio: "ignore", windowsHide: true }).on("error", resolve).on("close", resolve));
    if (!WINDOWS) { try { process.kill(-child.pid, "SIGKILL"); } catch {} return Promise.resolve(); }
    if (jobbed || !shell) return end([child.pid]); // the runner's own job ends all the program started
    return new Promise(resolve => {
        let listed = "", once = false;
        const then = pids => { if (!once) { once = true; end(pids).then(resolve); } };
        const ps = spawn(program, ["-c", "ps -e"], { windowsHide: true, stdio: ["ignore", "pipe", "ignore"], env });
        ps.stdout.on("data", chunk => (listed += chunk));
        ps.on("error", () => then([child.pid])).on("close", () => {
            const rows = listed.split("\n").map(line => line.trim().split(/\s+/).slice(0, 4).map(Number)).filter(row => row.length === 4 && !row.some(isNaN)); // PID PPID PGID WINPID
            const top = rows.find(row => row[3] === child.pid), mine = new Set(top ? [top[0]] : []);
            for (let grew = !!top; grew;) {
                grew = false;
                for (const [pid, parent, group] of rows) if (!mine.has(pid) && (group === top[0] || mine.has(parent))) grew = !!mine.add(pid);
            }
            then([child.pid, ...rows.filter(row => mine.has(row[0])).map(row => row[3])]);
        });
    });
}

/** Runs a program to its end and gives its output (standard output and error as they came, the first HEAD and
 *  the last TAIL characters, up to AFTER_MS after the program itself ended: what it left running in the
 *  background runs on, unwaited for), its exit status, and why it was killed if it was: after `seconds`, or when
 *  `signal` says stop. It is killed by its process id, with everything it started. `job` (job.mjs): on Windows the
 *  program runs through the engine's `job run`, in the host's job and in one of its own, so that killing that
 *  runner ends the program with all it started, and what it leaves running ends with the host. Without a job,
 *  `shell`: the program is Git's bash. What that starts, Windows does not know as its children (a program of Git's
 *  replaces the shell's copy that started it, and the trace of whose child it was goes with that copy), so
 *  `taskkill /T` alone left a `sleep` running; Git's own `ps` knows them: all in the shell's process group, and
 *  their children. */
export function run(program, args, { seconds, signal, env, shell, job }) {
    return new Promise(resolve => {
        const jobbed = WINDOWS && !!job;
        const child = jobbed
            ? spawn(job.exe, ["job", "run", job.name, program, ...args], { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], env })
            : spawn(program, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], env, detached: !WINDOWS });
        let head = "", tail = "", left = 0, why = "";
        const take = text => {
            const room = HEAD - head.length;
            head += text.slice(0, room);
            tail += text.slice(room);
            if (tail.length > TAIL) [left, tail] = [left + tail.length - TAIL, tail.slice(-TAIL)];
        };
        const kill = reason => {
            if (why || !child.pid) return;
            why = reason;
            endTree(child, { program, env, shell, jobbed });
        };
        const stop = () => kill("stopped by the user");
        const timer = setTimeout(() => kill(`killed after ${seconds} s: it took too long`), seconds * 1000);
        signal?.addEventListener("abort", stop, { once: true });
        if (signal?.aborted) stop();
        let over = false, after;
        const done = more => {
            if (over) return;
            over = true;
            clearTimeout(timer);
            clearTimeout(after);
            signal?.removeEventListener("abort", stop);
            resolve({ text: head + (left ? `\n[... ${left} characters left out ...]\n` : "") + tail, why, ...more });
        };
        for (const pipe of [child.stdout, child.stderr]) pipe.setEncoding("utf8").on("data", take);
        child.on("error", e => done({ code: 1, missing: e.code === "ENOENT" }));
        child.on("close", code => done({ code }));
        // The program has ended, but what it left running in the background holds the output's pipes open, and
        // "close" would wait for that to end: a web server a command started with `&` in Git's bash kept a
        // command from ever coming back (its shell had ended; the server and the shell's copies that started it
        // had not, and a kill at the time limit found no shell left to start from). So the output is taken for a
        // moment more, then the pipes are let go and the run is over; what runs in the background runs on.
        child.on("exit", code => {
            after = setTimeout(() => {
                for (const pipe of [child.stdout, child.stderr]) pipe.destroy();
                done({ code });
            }, AFTER_MS);
        });
    });
}
