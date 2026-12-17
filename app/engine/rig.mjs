// The rig's lock, taken as chat.sh takes it, so that the app and rig.sh's jobs (builds, benchmarks) share one queue:
// two engines do not fit in this PC's memory. The lock is a folder, rig.lock, made by whoever holds the rig, with a
// file `who` that names the holder; the queue is a folder of tickets, rig.queue, one a waiter, by the nanosecond it
// came (`date +%s%N`), the oldest first. Both are in the checkout's git folder, where every worktree finds the same
// ones, or in results/cache where there is no git (an unpacked release).
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const two = n => String(n).padStart(2, "0");
const alive = pid => { try { return process.kill(pid, 0); } catch (e) { return e.code === "EPERM"; } };
/** How long a holder's process must have been gone before its lock is cleared: an engine it left running is stopped, and
 *  the lock freed, by its watcher (watch.mjs) within 9 s. */
const GONE = 10000;

/** Where the lock and the queue are for Keyhole's folder `root`. */
export function shared(root) {
    const git = spawnSync("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd: root, encoding: "utf8", windowsHide: true });
    const dir = git.status === 0 ? git.stdout.trim() : "";
    return dir && fs.existsSync(dir) ? dir : path.join(root, "results", "cache");
}

/** Waits for the rig and takes it. `told(holder)` hears who holds it while this waits (their line in `who`); `signal`
 *  ends the wait. Gives { lock, line, release } once held, or null if the wait was ended. As chat.sh does: a ticket nobody
 *  has touched for 3 minutes belongs to a waiter that is gone, and a lock nobody has touched for 12 to a holder that died
 *  without freeing it; a holder keeps its lock fresh every 30 s. A holder from here names its process in its line: one
 *  that is gone for `gone` ms, its lock still there, was ended with all it had started, its watcher too, or with the PC,
 *  and its lock is cleared without the 12 minutes. With KEYHOLE_RIG_HELD set in the environment the caller holds the rig
 *  already (a check that runs inside a job of rig.sh, as chat.sh takes the same variable): nothing is waited for, taken or
 *  freed. */
export async function take(root, { told = () => {}, signal, what = "serve", gone = GONE } = {}) {
    if (process.env.KEYHOLE_RIG_HELD) return { lock: "", line: "", release: () => {} };
    const base = shared(root), lock = path.join(base, "rig.lock"), queue = path.join(base, "rig.queue");
    fs.mkdirSync(queue, { recursive: true });
    const ticket = path.join(queue, `${BigInt(Date.now()) * 1000000n + BigInt(process.hrtime()[1] % 1000000)}.owner`);
    fs.writeFileSync(ticket, "");
    const old = (file, minutes) => { try { return Date.now() - fs.statSync(file).mtimeMs > minutes * 60000; } catch { return false; } };
    let heard = null, since = 0; // since: when the holder's process was first seen gone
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
            if (holder !== heard) { told(holder); [heard, since] = [holder, 0]; }
            const pid = +(/ \(process (\d+)\)$/.exec(holder)?.[1] ?? 0);
            if (pid && !alive(pid) && Date.now() - (since ||= Date.now()) >= gone) free(lock, holder);
            await sleep(300);
        }
    } finally {
        fs.rmSync(ticket, { force: true });
    }
    const at = new Date(), line = `owner, since ${two(at.getHours())}:${two(at.getMinutes())}:${two(at.getSeconds())}: ${what} (process ${process.pid})`;
    fs.writeFileSync(path.join(lock, "who"), line + "\n");
    // A lock nobody touches for 12 minutes is cleared by the next waiter: kept fresh while it is this holder's.
    const fresh = setInterval(() => { if (holds(lock, line)) { const now = new Date(); try { fs.utimesSync(lock, now, now); } catch {} } }, 30000);
    fresh.unref();
    return { lock, line, release: () => { clearInterval(fresh); free(lock, line); } };
}

/** Whether the lock is still held under this line. */
export const holds = (lock, line) => { try { return fs.readFileSync(path.join(lock, "who"), "utf8").trim() === line; } catch { return false; } };
/** Frees the lock if it is still held under this line (never another holder's). */
export function free(lock, line) {
    if (!holds(lock, line)) return;
    fs.rmSync(lock, { recursive: true, force: true });
}
