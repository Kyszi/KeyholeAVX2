// This PC as Windows tells it, for the app's panels (the side bar and the Engine screen): its parts (the GPU the engine
// runs on with its memory, the CPU, RAM), read once when the app opens, and what the engine's process puts on it and
// holds of RAM and VRAM, twice a second while it runs (app.mjs). Counts only. A figure that cannot be had is null
// (another system, a counter this Windows has not, a process that has just ended): the panels then say what the
// engine's own log says.
import { spawn } from "node:child_process";
import os from "node:os";
import { engineExe } from "./common.mjs";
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

/** This PC's parts: the CPU (its name and threads), RAM's bytes, and the GPU the engine takes (its name, bytes and
 *  driver's version; `integrated` where its memory is the PC's RAM, and then its bytes are the engine's budget of it, not
 *  the part the BIOS set aside; null where neither the engine nor the registry says). The GPU is the engine's own answer
 *  (`keyhole-engine gpu`, pc-linux.mjs `said`), on Windows too: on a PC of two GPUs the registry can give no memory for
 *  the card the engine runs on (a laptop's RTX 3070 Laptop GPU beside its Radeon gave none, so the app saw no GPU and
 *  reckoned every file for a 16 GB card), and an integrated GPU's entry there is the BIOS's part of the RAM. The
 *  registry gives the driver's version, by the adapter's name, and the GPU with the most memory where the engine cannot
 *  be asked. `program`: the engine's command, [the exe] or a stand-in's [node, script]. */
export async function parts(program = [engineExe()]) {
    const cpus = os.cpus(), cpu = { name: (cpus[0]?.model ?? "").replace(/\s+/g, " ").trim(), threads: cpus.length };
    let gpu = null;
    if (WINDOWS) {
        // Each adapter's key, then its values: the name and the memory are read in two queries and matched by key; the
        // engine is asked at the same time.
        const [told, names, sizes, versions] = await Promise.all([linux.said(program), ...["DriverDesc", "HardwareInformation.qwMemorySize", "DriverVersion"].map(value => output("reg", ["query", ADAPTERS, "/s", "/v", value]))]);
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
        const listed = Object.entries(size).map(([key, hex]) => ({ name: name[key] ?? "", bytes: Number(BigInt(hex)), driver: version[key] ?? "" })).sort((a, b) => b.bytes - a.bytes)[0] ?? null;
        // An integrated GPU's bytes are the engine's budget of the RAM it may use (1 GB of the 50 a Radeon 890M may use in a
        // PC of 96 is the BIOS's part): what a start can use, and what the defaults are reckoned from.
        const integrated = told?.integrated === true, bytes = integrated ? told.budget || told.bytes : told?.bytes;
        const driver = told?.name ? version[Object.keys(name).find(key => name[key] === told.name)] ?? "" : "";
        gpu = told?.name && bytes > 0 ? { name: told.name, bytes, driver, ...(integrated && { integrated: true }) } : listed;
    } else if (process.platform === "linux") gpu = await linux.gpu(program); // as the engine says it, else the kernel's files (pc-linux.mjs)
    return { cpu, gpu, ram: os.totalmem() };
}

/** What the engine's process `pid` puts on this PC and holds of it, every `every` ms (500, Task Manager's fastest pace)
 *  until the stop: `on` gets { gpu, cpu, drive, ram, vram, card, used, total }. `gpu`: the GPU's load by the engine, as
 *  Task Manager counts a process's (its busiest engine); `cpu`: the CPU's, all of it (its utility, as Task Manager says
 *  it); `drive`: the drives' reads, all of them, in bytes a second; `ram`: its working set (the experts it locked among
 *  it); `vram`: its dedicated VRAM; `card`: the GPU's in all programs; `used` and `total`: this PC's RAM in use and in
 *  all. A figure that cannot be had is null. On Windows the engine's own `watch` (`program`: its command, [the exe] or
 *  a stand-in's [node, script]) reads Windows' counters in place, below normal priority, so that it never takes a core
 *  from the engine's threads: a quarter of a second of the CPU to start and about 1 ms a second after, where a typeperf
 *  and a tasklist started every 5 s for the memory took 45 ms a second (engine/src/cli/watch.rs). It counts a process
 *  that opens the GPU after it began, and ends by itself with the engine, or with this process (its standard input
 *  closes). On Linux the kernel's files (pc-linux.mjs). Returns the stop, which is also made when this process exits. */
export function watch(pid, program, on, every = 500) {
    const more = sample => on({ ...sample, used: os.totalmem() - os.freemem(), total: os.totalmem() });
    if (process.platform === "linux" && pid) return linux.watch(pid, more, every);
    if (!WINDOWS || !pid) return () => {};
    const child = spawn(program[0], [...program.slice(1), "watch", String(pid), String(every)], { windowsHide: true, stdio: ["pipe", "pipe", "ignore"] });
    const stop = () => { process.off("exit", stop); try { child.kill(); } catch {} };
    process.on("exit", stop);
    child.on("error", () => {});
    child.stdin.on("error", () => {});
    child.on("close", () => process.off("exit", stop));
    // A line of JSON a sample; a figure Windows did not give is null in it. A load is said up to 100%, as Task Manager does.
    const figure = v => (typeof v === "number" && Number.isFinite(v) ? v : null), share = v => (figure(v) == null ? null : Math.min(100, Math.max(0, v)));
    let held = "";
    child.stdout.setEncoding("utf8").on("data", chunk => {
        const lines = (held + chunk).split(/\r?\n/);
        held = lines.pop();
        for (const line of lines) {
            let s;
            try { s = JSON.parse(line); } catch { continue; }
            more({ gpu: share(s.gpu), cpu: share(s.cpu), drive: figure(s.drive), ram: figure(s.ram), vram: figure(s.vram), card: figure(s.card) });
        }
    });
    return stop;
}
