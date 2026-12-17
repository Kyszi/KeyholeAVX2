// This PC as Windows tells it, for the app's panels (the side bar and the Engine screen): its parts (the GPU the engine
// runs on with its memory, the CPU, RAM), read once when the app opens, and what the engine's process holds of RAM and
// VRAM now, read every few seconds while it runs (app.mjs). Counts only. A figure that cannot be had is null (another
// system, counters under other names on a Windows in another language, a process that has just ended): the panels then
// say what the engine's own log says.
import { spawn } from "node:child_process";
import os from "node:os";
import * as linux from "./pc-linux.mjs";

const WINDOWS = process.platform === "win32";
/** The display adapters' class in the registry: each adapter's name and its memory, as the driver gives them. */
const ADAPTERS = "HKLM\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";

/** A short program's standard output, "" if it could not run; ended after 10 s. */
function output(program, args) {
    return new Promise(resolve => {
        const child = spawn(program, args, { windowsHide: true, stdio: ["ignore", "pipe", "ignore"] });
        let out = "";
        child.stdout.setEncoding("utf8").on("data", chunk => (out += chunk));
        child.on("error", () => resolve(""));
        child.on("close", () => resolve(out));
        setTimeout(() => child.kill(), 10000).unref();
    });
}

/** The fields of a line of CSV in quotes, as tasklist and typeperf write them. */
const fields = line => line.match(/"([^"]*)"/g)?.map(f => f.slice(1, -1)) ?? [];

/** This PC's parts: the CPU (its name and threads), RAM's bytes, and the GPU with the most memory, the one the engine
 *  takes (its name, bytes and driver's version; null where the registry does not say; on Linux `integrated` where its
 *  memory is the PC's RAM). */
export async function parts() {
    const cpus = os.cpus(), cpu = { name: (cpus[0]?.model ?? "").replace(/\s+/g, " ").trim(), threads: cpus.length };
    let gpu = null;
    if (WINDOWS) {
        // Each adapter's key, then its values: the name and the memory are read in two queries and matched by key.
        const [names, sizes, versions] = await Promise.all(["DriverDesc", "HardwareInformation.qwMemorySize", "DriverVersion"].map(value => output("reg", ["query", ADAPTERS, "/s", "/v", value])));
        const byKey = (text, rule) => {
            const out = {};
            let key = "";
            for (const line of text.split(/\r?\n/)) {
                if (/^HKEY_/.test(line)) key = line.trim();
                else if (key && rule.test(line)) out[key] = rule.exec(line)[1];
            }
            return out;
        };
        const name = byKey(names, /^\s+DriverDesc\s+REG_SZ\s+(.+?)\s*$/), size = byKey(sizes, /^\s+HardwareInformation\.qwMemorySize\s+REG_QWORD\s+(0x[0-9a-fA-F]+)/);
        const version = byKey(versions, /^\s+DriverVersion\s+REG_SZ\s+(.+?)\s*$/);
        gpu = Object.entries(size).map(([key, hex]) => ({ name: name[key] ?? "", bytes: Number(BigInt(hex)), driver: version[key] ?? "" })).sort((a, b) => b.bytes - a.bytes)[0] ?? null;
    } else if (process.platform === "linux") gpu = await linux.gpu(); // as the engine says it, else the kernel's files (pc-linux.mjs)
    return { cpu, gpu, ram: os.totalmem() };
}

/** What the engine's process `pid` holds now, in bytes: `ram`, its working set (tasklist: the experts it locked and all
 *  else it holds in RAM); `vram`, its dedicated VRAM, and `card`, the GPU's in all programs (the counters Task Manager
 *  shows, through typeperf, which takes about a second); `used` and `total`, this PC's RAM in use and in all. */
export async function usage(pid) {
    if (process.platform === "linux") return { ...linux.usage(pid), used: os.totalmem() - os.freemem(), total: os.totalmem() };
    const [listed, counted] = !WINDOWS || !pid ? ["", ""] : await Promise.all([
        output("tasklist", ["/FI", `PID eq ${pid}`, "/FO", "CSV", "/NH"]),
        output("typeperf", [`\\GPU Process Memory(pid_${pid}_*)\\Dedicated Usage`, "\\GPU Adapter Memory(*)\\Dedicated Usage", "-sc", "1"])]);
    const row = fields(listed.trim().split(/\r?\n/)[0] ?? ""), ram = row[1] === String(pid) && /\d/.test(row[4] ?? "") ? +row[4].replace(/\D/g, "") * 1024 : null;
    // typeperf: the counters' names on one line, their values on the next (the first of each: the format, the time).
    const [names, values] = counted.split(/\r?\n/).filter(line => line.startsWith('"')).slice(0, 2).map(fields);
    let vram = null, card = null;
    (names ?? []).forEach((name, i) => {
        const v = parseFloat(values?.[i]);
        if (!Number.isFinite(v)) return;
        if (name.includes("\\GPU Process Memory(pid_")) vram = (vram ?? 0) + v; // its part on each adapter it uses
        else if (name.includes("\\GPU Adapter Memory(")) card = Math.max(card ?? 0, v); // the busiest adapter: the engine's
    });
    return { ram, vram, card, used: os.totalmem() - os.freemem(), total: os.totalmem() };
}

/** The loads the engine's work puts on this PC, each second while it runs: the GPU's (by the engine's process, as Task
 *  Manager counts it: its busiest engine), the CPU's (all of it, its utility as Task Manager says it) and the drives'
 *  reads (all of them, in bytes a second). One typeperf stays and samples each second, about 36 ms of the CPU a second,
 *  where a typeperf started each second costs half a second of it; it runs below normal priority, so that it never
 *  takes a core from the engine's threads. Its counters are taken when it starts: it is started once the engine holds
 *  the GPU (a counter that matches nothing then is dropped for its whole run). Each typeperf ends by itself after an
 *  hour, so that one left behind by a host that ended without its stop does not sample for ever; one that ran that long
 *  is followed by the next. `on` gets { gpu, cpu, drive } each second, a figure null where Windows did not give it.
 *  Returns the stop, which is also made when this process exits. */
export function loads(pid, on) {
    if (process.platform === "linux" && pid) return linux.loads(pid, on);
    if (!WINDOWS || !pid) return () => {};
    const counters = [`\\GPU Engine(pid_${pid}_*)\\Utilization Percentage`, "\\Processor Information(_Total)\\% Processor Utility", "\\PhysicalDisk(_Total)\\Disk Read Bytes/sec"];
    let child = null, stopped = false;
    const stop = () => { stopped = true; process.off("exit", stop); try { child?.kill(); } catch {} };
    process.on("exit", stop);
    const run = () => {
        const began = Date.now();
        child = spawn("typeperf", [...counters, "-si", "1", "-sc", "3600"], { windowsHide: true, stdio: ["ignore", "pipe", "ignore"] });
        try { os.setPriority(child.pid, os.constants.priority.PRIORITY_BELOW_NORMAL); } catch {}
        let names = null, held = "";
        child.on("error", () => {});
        child.stdout.setEncoding("utf8").on("data", chunk => {
            const lines = (held + chunk).split(/\r?\n/);
            held = lines.pop();
            for (const line of lines.filter(l => l.startsWith('"'))) {
                const row = fields(line);
                if (!names) { names = row; continue; }
                let gpu = null, cpu = null, drive = null;
                names.forEach((name, i) => {
                    const v = parseFloat(row[i]);
                    if (i === 0 || !Number.isFinite(v)) return;
                    if (name.includes("\\GPU Engine(")) gpu = Math.max(gpu ?? 0, v);
                    else if (name.includes("% Processor Utility")) cpu = v;
                    else if (name.includes("Disk Read Bytes/sec")) drive = v;
                });
                on({ gpu: gpu == null ? null : Math.min(100, gpu), cpu: cpu == null ? null : Math.min(100, cpu), drive });
            }
        });
        // Its hour over, the next; one that ended at once (no such counters, no typeperf) is not started again.
        child.on("close", () => { if (stopped) return; if (Date.now() - began > 60000) run(); else process.off("exit", stop); });
    };
    run();
    return stop;
}
