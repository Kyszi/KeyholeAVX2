// What the engine is doing, as facts: its state in one word, which the side bar (ui/side.js), the top bar (ui/top.js)
// and the Engine screen (screens/engine.js) share so that they cannot disagree, and the Engine screen's rows. Each row
// is a fact: its name, its value as plain text (what a title and a screen reader get whole), and, where a value is
// drawn with more than text, what it is drawn from (the mode's word in the code face; the tiers' shares with their
// signs). It reads the page's state only: the host's status (the engine's log), the app's state where the host owns
// the engine (app/app.mjs), and the conversation's notes.
import * as F from "./figures.js";
import { el, number } from "./ui/dom.js";

/** A fact's value as nodes: the mode's word in the code face, the tiers' shares each with its sign, the log's words in
 *  the code face, else the text. The text is put on the page as text, never as HTML. */
export function factValue(f) {
    if (f.word && f.text.includes(`(${f.word})`)) { const [before, after] = f.text.split(`(${f.word})`); return [before + "(", el("code", {}, f.word), ")" + after]; }
    if (f.tiers) return el("span", { class: "tier-shares" }, [["VRAM", "vram"], ["RAM", "ram"], ["SSD", "ssd"]].map(([name, cls], i) => el("span", { class: "tier " + cls }, `${name} ${f.tiers[i]}%`)));
    if (f.said) return el("span", { class: "said-words" }, f.text);
    return f.text;
}

/** The engine's state in one word, and the lamp's shape for it: the panel's first row, and the top bar's lamp while the side bar is closed. */
export function engineState(state) {
    const s = state.status ?? {}, asking = state.chat.items.some(item => item.state === "asking");
    const room = state.chat.items.some(item => (item.kind === "compact" || item.kind === "shed") && item.state && item.state !== "done"); // a summary is being written, or the engine reads again after it or after its own shed
    const what = !s.ready ? s.state ?? "Waiting for the engine" : asking ? "Waiting for your answer" : room ? "Making room" : s.state === "Reading" || s.state === "Writing" ? s.state : state.busy ? "Working" : "Ready";
    const shape = s.ended ? "stop" : !s.ready ? "load" : asking ? "wait" : what === "Reading" ? "read" : what === "Ready" ? "ready" : "write";
    return { what, shape, now: s.now ?? "" };
}

const GIB = 2 ** 30;
/** The model's experts in all: by the mode that runs (figures.js), else by the model the log names. */
const expertsOf = state => (state.app?.catalog ?? []).flatMap(m => m.files).find(f => f.modes.some(x => x.word === state.app?.ran?.mode))?.fit?.experts ?? F.MODES[state.app?.ran?.mode]?.experts ?? (/^Qwen4-35B/.test(state.status?.model ?? "") ? 40 * 256 : F.EXPERTS);

/** The engine's memory as the panels draw it (ui/memory.js), in GB of 2^30 bytes as Windows' Task Manager counts them,
 *  so that the two agree. For VRAM and RAM each: the engine's part, the other programs' and the whole (the card's, this
 *  PC's), and `live` where Windows' counters gave the engine's part (app.mjs, every 5 s) and not the load's line; VRAM
 *  also the engine's budget and its context's keys. And where the model's experts sit, by the load's line: in VRAM, in
 *  RAM (as many as its room holds of those VRAM does not), on the drive. Null while the engine has neither a process
 *  that Windows counts nor a load. */
export function memory(state) {
    const s = state.status ?? {}, app = state.app, load = s.load ?? app?.load, now = app?.usage, pc = app?.pc;
    if (!load && now?.ram == null && now?.vram == null) return null;
    const part = (engine, used, total) => (engine == null ? null : { engine: engine / GIB, others: used == null ? null : Math.max(0, used - engine) / GIB, total: total ? total / GIB : null });
    // The other programs' VRAM is the card's in all less the engine's, both Windows' counts: never the load's line beside a count.
    const vram = now?.vram != null ? part(now.vram, now.card, pc?.gpu?.bytes) : part(load?.used ? load.used * 1e9 : null, null, pc?.gpu?.bytes);
    const ram = part(now?.ram, now?.used, now?.total ?? pc?.ram);
    let experts = null;
    if (load) {
        const all = expertsOf(state), inRam = Math.max(0, Math.min(load.ram, all - load.vram));
        experts = { all, vram: load.vram, ram: inRam, drive: Math.max(0, all - load.vram - inRam), room: load.ram, locked: load.locked, stay: load.stay ?? null };
    }
    return { experts,
        vram: vram && { ...vram, live: now?.vram != null, budget: load?.budget ? (load.budget * 1e9) / GIB : null, positions: load?.positions ?? null, kv16: !!load?.kv16 },
        ram: ram && { ...ram, live: true } };
}

/** The last minute's loads (app.mjs, `hw`), a figure each second: the GPU's and the CPU's in percent, the drives' reads
 *  in bytes a second; null until the app has counted one, and without the app (code.sh's chat window). */
export const hardware = state => (state.app?.hw?.gpu?.length ? state.app.hw : null);

/** This PC's parts as the panels list them: the GPU, the CPU, RAM (the app reads them when it opens), and the rate the
 *  drive gave this load (below 4 GB/s the model's file has aged: docs/setup.md, step 4). */
export function pcParts(state) {
    const pc = state.app?.pc, load = state.status?.load ?? state.app?.load, rows = [];
    if (pc?.gpu) rows.push({ name: "GPU", text: `${pc.gpu.name}, ${pc.gpu.integrated ? "up to " : ""}${Math.round(pc.gpu.bytes / GIB)} GB${pc.gpu.integrated ? " of the RAM" : ""}` });
    // The CPU's name without the maker's marks and core count: "AMD Ryzen 7 7800X3D 8-Core Processor" is "AMD Ryzen 7 7800X3D".
    if (pc?.cpu?.name) rows.push({ name: "CPU", text: `${pc.cpu.name.replace(/\((R|TM)\)/gi, "").replace(/\s+\d+-Core Processor$|\s+CPU\b.*$|\s+Processor$/i, "").replace(/\s+/g, " ").trim()}, ${pc.cpu.threads} threads` });
    if (pc?.ram) rows.push({ name: "RAM", text: `${(pc.ram / GIB).toFixed(1)} GB` });
    if (load?.drive) rows.push({ name: "Drive", text: `${load.drive.rate.toFixed(2)} GB/s at this load${load.drive.rate < 4 ? ": slow, write the file anew" : ""}`, bad: load.drive.rate < 4 });
    return rows;
}

/** The engine's facts, in the Engine screen's order: the mode it runs, where the load put its experts, how long it
 *  has run, the context it holds, where the last replies' experts came from, how often room was made, the last reply,
 *  the session, and the log's last word of trouble. Where the app owns the engine and none has been started, there are
 *  none; without the app (code.sh's chat window), the facts are the log's. */
export function facts(state, now = Date.now()) {
    const app = state.app, s = state.status ?? {}, ran = app?.ran, load = s.load ?? app?.load, held = memory(state)?.experts;
    const rows = Object.fromEntries((s.rows ?? []).map(([name, value]) => [name, value]));
    if (app ? !ran : !s.ready && !rows.Memory) return []; // nothing started yet, or (code.sh's chat window) nothing loaded yet
    const running = ["waiting", "starting", "loading", "ready"].includes(app?.phase);
    const notes = kind => state.chat.items.filter(item => item.t === "note" && item.kind === kind).length;
    const up = running && app.phase !== "waiting" ? Math.round((now - app.since) / 1000) : 0;
    const many = (n, one, more) => `${number(n)} ${n === 1 ? one : more}`;
    const out = [];
    if (ran?.own) out.push({ name: "Mode", text: `${ran.own.name}, a model of one's own, exact (${ran.mode}), effort ${state.effort}, a context of ${number(ran.context)}`, word: ran.mode });
    else if (ran) out.push({ name: "Mode", text: `${F.startOf(state.app, ran.mode) ? `${F.startOf(state.app, ran.mode).file}, ${F.startOf(state.app, ran.mode).mode.toLowerCase()}` : F.MODES[ran.mode]?.name ?? ran.mode} (${ran.mode}), effort ${state.effort}, a context of ${number(ran.context)}`, word: ran.mode });
    else if (rows.Mode || rows.Model) out.push({ name: "Mode", text: [rows.Model, rows.Mode].filter(Boolean).join(", ") });
    if (rows.Files) out.push({ name: "Files", text: rows.Files });
    if (held) out.push({ name: "Experts", text: `${number(held.vram)} in VRAM, ${number(held.ram)} in RAM${load.locked ? " (locked)" : " (not locked: Windows may page them out)"}, ${number(held.drive)} on the drive, of ${number(held.all)}; loaded in ${load.seconds.toFixed(1)} s` });
    if (up > 0) out.push({ name: "Running for", text: `${Math.floor(up / 60)} min ${up % 60} s` });
    const pct = Math.round((100 * (s.used ?? 0)) / s.room);
    out.push({ name: "Context held", text: s.room ? `${number(s.used ?? 0)} of ${number(s.room)} tokens (${pct}%)` : "not known yet" });
    out.push(s.tiers ? { name: "Picks by tier", text: `VRAM ${s.tiers[0]}%, RAM ${s.tiers[1]}%, SSD ${s.tiers[2]}%`, tiers: s.tiers } : { name: "Picks by tier", text: "no reply written yet" });
    out.push({ name: "Made room", text: `${many(notes("shed"), "shed", "sheds")}, ${many(notes("compact"), "summary", "summaries")}` });
    if (rows["Last reply"]) out.push({ name: "Last reply", text: rows["Last reply"] });
    if (rows.Session) out.push({ name: "Session", text: rows.Session + (rows.Kept ? `; ${rows.Kept}` : "") });
    if (s.note) out.push({ name: "The log says", text: s.note, said: true });
    return out;
}
