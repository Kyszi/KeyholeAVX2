// The rig's lock, taken as chat.sh takes it, so that the app and rig.sh's jobs (builds, benchmarks) share one queue:
// two engines do not fit in this PC's memory. The lock is a folder, rig.lock, made by whoever holds the rig, with a
// file `who` that names the holder; the queue is a folder of tickets, rig.queue, one a waiter, by the nanosecond it
// came (`date +%s%N`), the oldest first. Both are in the checkout's git folder, where every worktree finds the same
// ones, or in results/cache where there is no git (an unpacked release).
import { execFile, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const two = n => String(n).padStart(2, "0");
const alive = pid => { try { return process.kill(pid, 0); } catch (e) { return e.code === "EPERM"; } };
/** How long a holder's process must have been gone before its lock is cleared: an engine it left running is stopped, and
 *  the lock freed, by its watcher (watch.mjs) within 9 s. */
const GONE = 10000;
/** A holder's line from here ends with its process's id and when that process began: " (process PID, began MS)". Lines
 *  written before the time was added end with " (process PID)". */
const HOLDER = / \(process (\d+)(?:, began (\d+))?\)$/;
const POWERSHELL = path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe");

/** When the process `pid` began, in ms since 1970 as the system tells it, the same number each time it is asked for the
 *  same process; null where it cannot be told (no such process, no right to ask, another system). Linux: its start in the
 *  clock's ticks since the boot (/proc/PID/stat), counted at 100 a second from the boot's time (/proc/stat). Windows: the
 *  start .NET's Process gives, through PowerShell (some tenths of a second). */
export function began(pid) {
    if (process.platform === "linux") {
        try {
            const ticks = +fs.readFileSync(`/proc/${pid}/stat`, "utf8").split(") ").at(-1).split(" ")[19];
            const boot = +/^btime (\d+)$/m.exec(fs.readFileSync("/proc/stat", "utf8"))?.[1];
            return Promise.resolve(Number.isFinite(ticks) && boot ? boot * 1000 + ticks * 10 : null);
        } catch { return Promise.resolve(null); }
    }
    if (process.platform !== "win32") return Promise.resolve(null);
    return new Promise(resolve => execFile(POWERSHELL, ["-NoProfile", "-NonInteractive", "-Command", `[System.Diagnostics.Process]::GetProcessById(${+pid}).StartTime.ToFileTimeUtc()`],
        { windowsHide: true, timeout: 15000 }, (e, out) => {
            const ticks = /^\d+$/.test(String(out).trim()) ? BigInt(String(out).trim()) : 0n; // in 100 ns since 1601
            resolve(e || !ticks ? null : Number(ticks / 10000n - 11644473600000n));
        }));
}
let mine = null; // this process's own start, asked once
/** Whether the holder of the line `holder` (one of HOLDER's) still runs: its process is there, and where the line says
 *  when it began, the process that has its id now began then (after a reboot, or once the holder had ended, another
 *  process can have the same id). `known` keeps the start asked for, by the line, so that it is asked once a holder. */
async function runs(holder, known) {
    const m = HOLDER.exec(holder), pid = +(m?.[1] ?? 0);
    if (!alive(pid)) { known.delete(holder); return false; }
    if (!m[2]) return true;
    if (!known.has(holder)) known.set(holder, await began(pid));
    const now = known.get(holder);
    return now == null || now === +m[2];
}

/** Where the lock and the queue are for Keyhole's folder `root`. */
export function shared(root) {
    const git = spawnSync("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd: root, encoding: "utf8", windowsHide: true });
    const dir = git.status === 0 ? git.stdout.trim() : "";
    return dir && fs.existsSync(dir) ? dir : path.join(root, "results", "cache");
}

/** Waits for the rig and takes it. `told(holder)` hears who holds it while this waits (their line in `who`); `signal`
 *  ends the wait. Gives { lock, line, release } once held, or null if the wait was ended. As chat.sh does: a ticket nobody
 *  has touched for 3 minutes belongs to a waiter that is gone, and a lock nobody has touched for 12 to a holder that died
 *  without freeing it; a holder keeps its lock fresh every 30 s. A holder from here names its process in its line, and
 *  when that process began: one that is gone for `gone` ms, its lock still there, was ended with all it had started, its
 *  watcher too, or with the PC, and its lock is cleared without the 12 minutes. So is one whose process id another process
 *  has now, one that began at another time (a reboot gives out the same ids again). `told` hears the line without that
 *  time. With KEYHOLE_RIG_HELD set in the environment the caller holds the rig already (a check that runs inside a job of
 *  rig.sh, as chat.sh takes the same variable): nothing is waited for, taken or freed. */
export async function take(root, { told = () => {}, signal, what = "serve", gone = GONE } = {}) {
    if (process.env.KEYHOLE_RIG_HELD) return { lock: "", line: "", release: () => {} };
    const start = await (mine ??= began(process.pid)); // before the lock is taken: its line is written at once
    const base = shared(root), lock = path.join(base, "rig.lock"), queue = path.join(base, "rig.queue");
    fs.mkdirSync(queue, { recursive: true });
    const ticket = path.join(queue, `${BigInt(Date.now()) * 1000000n + BigInt(process.hrtime()[1] % 1000000)}.owner`);
    fs.writeFileSync(ticket, "");
    const old = (file, minutes) => { try { return Date.now() - fs.statSync(file).mtimeMs > minutes * 60000; } catch { return false; } };
    let heard = null, since = 0; // since: when the holder's process was first seen gone
    const known = new Map(); // a holder's start, by its line, as the system tells it now
    try {
        for (;;) {
            if (signal?.aborted) return null;
            const now = new Date();
            try { fs.utimesSync(ticket, now, now); } catch { fs.writeFileSync(ticket, ""); }
            for (const name of fs.readdirSync(queue)) if (old(path.join(queue, name), 3)) fs.rmSync(path.join(queue, name), { force: true });
            if (old(lock, 12)) { fs.rmSync(path.join(lock, "who"), { force: true }); try { fs.rmdirSync(lock); } catch {} }
            const first = fs.readdirSync(queue).sort()[0];
            if (first === path.basename(ticket)) {
                try { fs.mkdirSync(lock); break; } catch {}
            }
            let holder = "";
            try { holder = fs.readFileSync(path.join(lock, "who"), "utf8").trim(); } catch {}
            if (holder !== heard) { told(holder.replace(HOLDER, m => m.replace(/, began \d+/, ""))); [heard, since] = [holder, 0]; }
            if (HOLDER.test(holder) && !(await runs(holder, known)) && Date.now() - (since ||= Date.now()) >= gone) free(lock, holder);
            await sleep(300);
        }
    } finally {
        fs.rmSync(ticket, { force: true });
    }
    const at = new Date(), line = `owner, since ${two(at.getHours())}:${two(at.getMinutes())}:${two(at.getSeconds())}: ${what} (process ${process.pid}${start == null ? "" : `, began ${start}`})`;
    fs.writeFileSync(path.join(lock, "who"), line + "\n");
    // A lock nobody touches for 12 minutes is cleared by the next waiter: kept fresh while it is this holder's.
    const fresh = setInterval(() => { if (holds(lock, line)) { const now = new Date(); try { fs.utimesSync(lock, now, now); } catch {} } }, 30000);
    fresh.unref();
    return { lock, line, release: () => { clearInterval(fresh); free(lock, line); } };
}

/** Who holds the rig now, without waiting: their line, without when their process began; "" where nobody does (no lock,
 *  a lock nobody has touched for 12 minutes, or one whose holder from here has ended: the next `take` clears either).
 *  With KEYHOLE_RIG_HELD set the caller holds it already: "". */
export async function holder(root) {
    if (process.env.KEYHOLE_RIG_HELD) return "";
    const lock = path.join(shared(root), "rig.lock");
    let line = "";
    try {
        if (Date.now() - fs.statSync(lock).mtimeMs > 12 * 60000) return "";
    } catch { return ""; }
    try { line = fs.readFileSync(path.join(lock, "who"), "utf8").trim(); } catch { return "a job that has just begun"; }
    if (HOLDER.test(line) && !(await runs(line, new Map()))) return "";
    return line.replace(HOLDER, m => m.replace(/, began \d+/, "")) || "a job that has just begun";
}

/** Whether the lock is still held under this line. */
export const holds = (lock, line) => { try { return fs.readFileSync(path.join(lock, "who"), "utf8").trim() === line; } catch { return false; } };
/** Frees the lock if it is still held under this line (never another holder's). */
export function free(lock, line) {
    if (!holds(lock, line)) return;
    fs.rmSync(lock, { recursive: true, force: true });
}
