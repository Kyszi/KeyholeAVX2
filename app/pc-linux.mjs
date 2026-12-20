// This PC as Linux tells it, for the same panels as pc.mjs reads Windows for: the GPU (its name and memory, from the
// engine, `engine gpu`, else from the kernel's DRM files), what the engine's process holds of RAM and VRAM (/proc), and the loads of the GPU, the CPU and
// the drives, twice a second. Counts only; but for the GPU's name they are read from files, no program is started. A figure
// that cannot be had is null, as on Windows. The VRAM a process holds and its GPU time are what the kernel's driver writes in the process's fdinfo
// (amdgpu, i915/xe, nouveau and others: drm-memory-vram, drm-engine-*), which the engine's own process may read.
import { execFile, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { engineExe } from "./common.mjs";

const DRM = "/sys/class/drm";
const read = file => { try { return fs.readFileSync(file, "utf8"); } catch { return ""; } };
const VENDORS = { "0x1002": "AMD", "0x10de": "NVIDIA", "0x8086": "Intel" };

/** The GPUs the kernel shows: each card's folder of its device, and its VRAM in bytes where the driver says it. */
function cards() {
    let names = [];
    try { names = fs.readdirSync(DRM).filter(n => /^card\d+$/.test(n)); } catch {}
    return names.map(n => {
        const device = path.join(DRM, n, "device"), bytes = +read(path.join(device, "mem_info_vram_total")).trim() || 0;
        return { device, bytes, used: path.join(device, "mem_info_vram_used"), shared: path.join(device, "mem_info_gtt_used"), busy: path.join(device, "gpu_busy_percent") };
    });
}

/** A card's name: the driver's own (product_name), else lspci's for its slot, else its maker's. */
function nameOf(device) {
    const own = read(path.join(device, "product_name")).trim();
    if (own) return own;
    const slot = path.basename(fs.realpathSync(device));
    const said = spawnSync("lspci", ["-mm", "-s", slot], { encoding: "utf8", timeout: 5000 }).stdout ?? "";
    const fields = said.match(/"([^"]*)"/g)?.map(f => f.slice(1, -1)) ?? [];
    if (fields[2]) return `${fields[1] ?? ""} ${fields[2]}`.replace(/Advanced Micro Devices, Inc\. \[AMD\/ATI\]/, "AMD").trim();
    return `${VENDORS[read(path.join(device, "vendor")).trim()] ?? ""} GPU`.trim();
}

let shares = false; // the GPU is an integrated one: its memory is the PC's RAM, in the kernel's words GTT beside a little VRAM

/** The engine's answer to `gpu` (engine/src/cli/tools.rs: { name, bytes, budget, integrated, simd }, or { error, simd }
 *  where it found no GPU), or null where it could not be asked. `program`: its command, [the exe] or a stand-in's
 *  [node, script]. */
export const said = (program = [engineExe()]) => new Promise(resolve => execFile(program[0], [...program.slice(1), "gpu"], { timeout: 10000 }, (e, out) => {
    try { resolve(JSON.parse(String(out).trim().split(/\r?\n/).filter(l => l.startsWith("{")).at(-1))); } catch { resolve(null); }
}));

/** The GPU the engine takes, as the engine says it: { name, bytes, integrated }. The kernel knows no NVIDIA card's memory,
 *  and of an integrated GPU's only the part the BIOS set aside (1 GB of the 50 that a Radeon 890M may use in a PC of
 *  96): an integrated GPU's bytes are the engine's budget of the RAM it may use, what a start can hold there. Where the
 *  engine cannot be asked, the card with the most memory by the kernel's files, or null. */
export async function gpu(program = [engineExe()]) {
    const told = await said(program);
    if (told?.bytes > 0) {
        shares = told.integrated === true;
        return { name: String(told.name).replace(/ \(RADV [^)]*\)$/, ""), bytes: shares ? told.budget || told.bytes : told.bytes, ...(shares && { integrated: true }) };
    }
    const best = cards().filter(c => c.bytes > 0).sort((a, b) => b.bytes - a.bytes)[0];
    return best ? { name: nameOf(best.device), bytes: best.bytes } : null;
}

/** The DRM clients of process `pid`, each once (a client may be open under several descriptors): its fdinfo's fields. */
function clients(pid) {
    const dir = `/proc/${pid}/fdinfo`, seen = new Map();
    let fds = [];
    try { fds = fs.readdirSync(dir); } catch { return []; }
    for (const fd of fds) {
        const text = read(path.join(dir, fd));
        const id = /^drm-client-id:\s*(\d+)/m.exec(text)?.[1];
        if (!id || seen.has(id)) continue;
        seen.set(id, text);
    }
    return [...seen.values()];
}

/** Bytes from a field such as "drm-memory-vram: 1024 KiB". */
const bytesOf = (value, unit) => +value * ({ KiB: 1024, MiB: 1024 ** 2, GiB: 1024 ** 3 }[unit] ?? 1);

/** What process `pid` holds now: `ram`, its resident bytes (the experts it locked among them); `vram`, its VRAM on the
 *  GPU; `card`, the busiest card's VRAM in use by all programs. An integrated GPU's is what it has of the RAM too.
 *  `those`: its DRM clients, if they have been read already. */
export function usage(pid, those = clients(pid)) {
    let ram = null, vram = null, card = null;
    if (pid) {
        const rss = /^VmRSS:\s+(\d+)\s+kB/m.exec(read(`/proc/${pid}/status`));
        if (rss) ram = +rss[1] * 1024;
        for (const text of those) {
            for (const [, where, value, unit] of text.matchAll(/^drm-(?:memory|resident)-(vram|gtt):\s+(\d+)(?:\s+(\w+))?/gm)) if (where === "vram" || shares) vram = (vram ?? 0) + bytesOf(value, unit);
        }
    }
    for (const c of cards()) {
        const used = +read(c.used).trim() + (shares ? +read(c.shared).trim() : 0);
        if (Number.isFinite(used) && read(c.used).trim()) card = Math.max(card ?? 0, used);
    }
    return { ram, vram, card };
}

/** The GPU time in nanoseconds on each engine (gfx, compute, ...) of a process's DRM clients `those`, summed. */
function gpuTime(those) {
    const by = {};
    for (const text of those) for (const [, engine, ns] of text.matchAll(/^drm-engine-([\w-]+):\s+(\d+)\s+ns/gm)) by[engine] = (by[engine] ?? 0) + +ns;
    return by;
}

/** The CPU's busy and all time, in ticks, from /proc/stat's first line. */
function cpuTime() {
    const f = read("/proc/stat").split("\n")[0].trim().split(/\s+/).slice(1).map(Number);
    if (f.length < 4) return null;
    const idle = f[3] + (f[4] || 0), all = f.reduce((a, b) => a + b, 0);
    return { busy: all - idle, all };
}

/** Bytes read from the drives in all (whole disks, not their partitions), from /proc/diskstats. */
function driveRead() {
    let disks = [];
    try { disks = fs.readdirSync("/sys/block").filter(d => !/^(loop|ram|zram|dm-|md)/.test(d)); } catch {}
    let sectors = 0;
    for (const line of read("/proc/diskstats").split("\n")) {
        const f = line.trim().split(/\s+/);
        if (f.length > 5 && disks.includes(f[2])) sectors += +f[5];
    }
    return sectors * 512;
}

/** The engine's figures every `every` ms while it runs, as pc.mjs's `watch` gives them: the loads { gpu, cpu, drive },
 *  the GPU's by the engine's process (its busiest engine; else the busiest card's own figure), the CPU's all of it, the
 *  drives' reads in bytes a second, each over the time since the last; and what it holds ({ ram, vram, card }, `usage`).
 *  Its DRM clients are read once a sample for both. Returns the stop. */
export function watch(pid, on, every = 500) {
    let last = { t: process.hrtime.bigint(), gpu: gpuTime(clients(pid)), cpu: cpuTime(), drive: driveRead() };
    const timer = setInterval(() => {
        const those = clients(pid), now = { t: process.hrtime.bigint(), gpu: gpuTime(those), cpu: cpuTime(), drive: driveRead() };
        const ns = Number(now.t - last.t);
        let gpu = null;
        for (const [engine, time] of Object.entries(now.gpu)) if (engine in last.gpu) gpu = Math.max(gpu ?? 0, ((time - last.gpu[engine]) / ns) * 100);
        if (gpu == null) for (const c of cards()) { const busy = read(c.busy).trim(); if (busy) gpu = Math.max(gpu ?? 0, +busy); }
        const cpu = now.cpu && last.cpu && now.cpu.all > last.cpu.all ? ((now.cpu.busy - last.cpu.busy) / (now.cpu.all - last.cpu.all)) * 100 : null;
        const drive = Math.max(0, ((now.drive - last.drive) * 1e9) / ns);
        last = now;
        on({ gpu: gpu == null ? null : Math.min(100, Math.max(0, gpu)), cpu: cpu == null ? null : Math.min(100, cpu), drive, ...usage(pid, those) });
    }, every);
    timer.unref();
    const stop = () => { clearInterval(timer); process.off("exit", stop); };
    process.on("exit", stop);
    return stop;
}
