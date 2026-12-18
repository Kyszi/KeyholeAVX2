// The Keyhole app's settings: one file in the per-user data folder, written whole under another name, flushed and
// then renamed, as conversations are, so that none is left half. A value is data: each setting has a check that
// takes it or refuses it (it is never mended into something else), and what reaches the engine reaches it as one
// argument or one variable of a process the app starts, never as text in a command line.
import fs from "node:fs";
import path from "node:path";
import { newKey } from "./engine/lan.mjs";
import { FAMILIES } from "./engine/modes.mjs";
import { STARTS } from "./models/catalog.mjs";
import { ramMost } from "./fit.mjs";
import os from "node:os";

/** The contexts a start may ask for (`--ctx`); past 131,072 Qwen4-35B-A3B's alone (`contexts`). */
export const CONTEXTS = [32768, 49152, 65536, 98304, 131072, 262144, 524288];
/** The longest context of a mode. Qwen4-35B-A3B's modes take 262,144: at that many positions its ten attention layers'
 *  keys and values would take 10.7 GB of VRAM in 32 bits, more than its weights leave of a 16 GB card, so they are filed
 *  in 16 bits there (app/engine/modes.mjs). Its exact modes of the files in 4 to 6 bits take 524,288: past 262,144 the
 *  keys no longer fit VRAM even in 16 bits, and the old ones go to RAM (KEYHOLE_KVRAM, exact; 9.06 GB of the RAM for
 *  experts at 524,288; results/kv-ram.md, "Past 262,144 in the engine"). Not the 8-bit files, whose experts the drive
 *  serves in part already, and not the never-waiting mode, not tried with the old keys in RAM. */
const longest = (mode, family) => {
    if (mode === OWN) return family === "Qwen3.8-Flash-Next" ? 131072 : 262144; // a file of one's own: as its family's 8-bit and never-waiting words
    const start = STARTS.find(s => s.word === mode);
    if (start?.file.kind === "q35-4bit" && start.mode.name === "Exact") return 524288;
    return /^qwen4-35b/.test(mode) ? 262144 : 131072;
};
/** The contexts of a mode, up to its longest; for a file of one's own, by its family. */
export const contexts = (mode, family = "") => CONTEXTS.filter(n => n <= longest(mode, family));
/** A context of 0 is "auto": the longest this PC and the chosen file allow (app/fit.mjs), reckoned at the start. */
export const AUTO = 0;
const refuse = words => Object.assign(new Error(words), { status: 400 });
const one = (values, what) => v => { if (!values.includes(v)) throw refuse(`${what} is one of ${values.join(", ")}`); return v; };
const yes = what => v => { if (typeof v !== "boolean") throw refuse(`${what} is true or false`); return v; };
/** A folder that is there, by its whole path as the system writes it. */
export function folder(v) {
    if (typeof v !== "string" || !v || v.length > 1000 || !path.isAbsolute(v) || /[\0\r\n]/.test(v)) throw refuse("a folder is given by its whole path");
    let real;
    try { real = fs.realpathSync.native(v); } catch { throw refuse("there is no such folder"); }
    if (!fs.statSync(real).isDirectory()) throw refuse("that is a file, not a folder");
    return real;
}
/** A file that is there, by its whole path as the system writes it. */
export function file(v) {
    if (typeof v !== "string" || !v || v.length > 1000 || !path.isAbsolute(v) || /[\0\r\n]/.test(v)) throw refuse("a file is given by its whole path");
    let real;
    try { real = fs.realpathSync.native(v); } catch { throw refuse("there is no such file"); }
    if (!fs.statSync(real).isFile()) throw refuse("that is a folder, not a file");
    return real;
}

/** The mode's word of a start of a file of one's own: `ownId` says which (`own`). */
export const OWN = "own";
/** At most this many files of one's own are kept. */
export const OWN_MOST = 16;
/** A file a profile of one's own names, by `what` it is: there, by its whole path (`there`), or by its form alone
 *  (`there` false: as the settings' file is read, so that a profile whose drive is not plugged in stays kept). */
function named(v, what, there) {
    if (!there) {
        if (typeof v !== "string" || !v || v.length > 1000 || !path.isAbsolute(v) || /[\0\r\n]/.test(v)) throw refuse(`${what}: a file is given by its whole path`);
        return v;
    }
    try { return file(v); } catch (e) { throw refuse(`${what}: ${e.message}`); }
}
/** The files of a model of one's own (the model's GGUF file, its first part where it is split; the n-gram table's
 *  file, or ""; the drafting head: "default", "off" or "custom" with its file; the vision file, or ""), each checked
 *  as `named` checks it. What `keyhole-engine inspect` is asked about, and what a start gives the engine. */
export function ownFiles(v, there = true) {
    if (typeof v !== "object" || v === null || Array.isArray(v)) throw refuse("a model of one's own is given as its names and files");
    const maybe = (x, what) => (x == null || x === "" ? "" : named(x, what, there));
    const mtp = one(["default", "off", "custom"], "the drafting head")(v.mtp ?? "default");
    return { model: named(v.model, "the model's file", there), ple: maybe(v.ple, "the n-gram table's file"), mtp, mtpFile: mtp === "custom" ? named(v.mtpFile, "the drafting head's file", there) : "", vision: maybe(v.vision, "the vision file") };
}
/** A model of one's own as the settings keep it: an id (small letters, digits and -), a name (the model's id the server
 *  gives, `--name`: letters, digits and . _ -), its files (`ownFiles`) and the family its last check found, or "". */
function profile(v, there = true) {
    const files = ownFiles(v, there), id = v.id, name = v.name;
    if (typeof id !== "string" || !/^[a-z0-9][a-z0-9-]{0,31}$/.test(id)) throw refuse("a model of one's own has an id of small letters, digits and - only, up to 32");
    if (typeof name !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(name)) throw refuse("a model of one's own is named with letters, digits and . _ - only, up to 64");
    const family = v.family == null || v.family === "" ? "" : one(Object.keys(FAMILIES), "a model's family")(v.family);
    return { id, name, ...files, family };
}
/** The models of one's own: a list of OWN_MOST at most, each id and each name once. A profile the same as one `kept`
 *  (the settings held now) is checked by its form alone, so that a change to another is not refused for a drive that is
 *  not plugged in. */
function profiles(v, kept = []) {
    if (!Array.isArray(v) || v.length > OWN_MOST) throw refuse(`models of one's own are a list of ${OWN_MOST} at most`);
    const list = v.map(p => { const form = profile(p, false); return kept.some(k => JSON.stringify(k) === JSON.stringify(form)) ? form : profile(p); });
    for (const key of ["id", "name"]) if (new Set(list.map(p => p[key].toLowerCase())).size !== list.length) throw refuse(`two models of one's own have the same ${key}`);
    return list;
}

/** The names of the changes made once to an earlier version's settings (the setting `fixed`). */
export const FIXES = ["figures"];
/** The plain settings: what the start screen asks for, and the look. `mode` is also checked against the words
 *  chat.sh knows, where it is used. */
export const PLAIN = {
    // Qwen4-35B-A3B in unsloth's UD-IQ4_XS, exact: the fastest file, whose experts fit 32 GB of RAM and a 16 GB card.
    // A mode kept in the settings stays theirs; a mode whose file is not on this PC gives way on the Start page.
    mode: { default: "qwen4-35b-iq4xs", check: v => { if (typeof v !== "string" || !/^[a-z0-9-]{1,32}$/.test(v)) throw refuse("a mode is one of the launch script's words"); return v; } },
    effort: { default: "medium", check: one(["low", "medium", "high", "xhigh", "max"], "the effort") },
    context: { default: AUTO, check: one([AUTO, ...CONTEXTS], "the context") },
    folder: { default: "", check: v => (v === "" ? v : folder(v)) },
    look: { default: "dark", check: one(["dark", "light", "system"], "the look") }, // Graphite, the app's own look, is dark
    asks: { default: true, check: yes("whether the model asks first") },
    // Whether the app asks GitHub for Keyhole's latest release, once at each launch (host/updates.mjs).
    updates: { default: true, check: yes("whether the app looks for a newer release") },
    // The key that other devices' programs send (the setting `lan`): made the first time it is needed, and anew at a patch of
    // null (`store`). Kept while `lan` is off, so that the devices set up with it work again once it is on.
    lanKey: { default: "", check: v => { if (typeof v !== "string" || !(v === "" || /^[A-Za-z0-9_-]{16,200}$/.test(v))) throw refuse("the key for other devices is 16 to 200 letters, digits, - and _"); return v; } },
    // The MCP servers switched on, whose tools the model may call (app/mcp/config.mjs), by their names in the app's own
    // list or Claude Code's configuration. Only the names' form is checked here: whether each is there and can start is
    // said where it is switched on.
    mcp: { default: [], check: v => {
        if (!Array.isArray(v) || v.length > 64 || v.some(n => typeof n !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(n)) || new Set(v).size !== v.length)
            throw refuse("the MCP servers switched on are a list of 64 names at most, each once, of letters, digits, _ and - only");
        return v;
    } },
    // The MCP servers' tools that are never asked about, by "SERVER/TOOL": the person's answer "always" to a call of one.
    mcpAlways: { default: [], check: v => {
        if (!Array.isArray(v) || v.length > 1024 || v.some(k => typeof k !== "string" || !/^[A-Za-z0-9_-]{1,64}\/[^\n]{1,256}$/.test(k)) || new Set(v).size !== v.length)
            throw refuse("the MCP tools always allowed are a list of SERVER/TOOL, each once");
        return v;
    } },
    // The models of one's own (`profile`), and the one a start of the mode `own` runs, by its id ("": none chosen).
    own: { default: [], check: profiles },
    ownId: { default: "", check: v => { if (typeof v !== "string" || !(v === "" || /^[a-z0-9][a-z0-9-]{0,31}$/.test(v))) throw refuse("a model of one's own is chosen by its id"); return v; } },
    // The changes made once to the settings an earlier version left, by name (`FIXES`), so that each is made once only:
    // "figures", the context and the RAM that the first open settled from Flash-Next's file (app/fit.mjs, `earlierFigures`).
    fixed: { default: [], check: v => {
        if (!Array.isArray(v) || v.some(n => !FIXES.includes(n)) || new Set(v).size !== v.length) throw refuse(`the changes made once are a list of ${FIXES.join(", ")}, each once`);
        return v;
    } },
};
/** The launch scripts' words that a setting reaches, where not every word's engine takes it (chat.sh's words, `bash chat.sh
 *  models`): the note the screens show beside the setting, and the rule `launch` follows. A setting or a further switch
 *  with `only` is given to a start of one of these words and to no other, and stays as it was set for them. Given to
 *  another, the engine would stop at its load (a LoRA adapter is made for one model's tensors: `lora` for Flash-Next's,
 *  `lora35` for Qwen4-35B-A3B's), or nothing would read it (the words with a head have it on unless it is switched off,
 *  the exact ones by one switch and the never-waiting ones by another). */
// The words by the catalog (app/models/catalog.mjs): Flash-Next's, Qwen4-35B-A3B's (its uncensored copy's too), the exact
// modes with a head (the 8-bit Flash-Next file has none), the never-waiting ones and those of them with the head's switch.
const wordsOf = test => STARTS.filter(test).map(s => s.word);
// A file of one's own (`own`) is served and exact, with a drafting head unless it is off: it takes those settings, not a
// LoRA adapter or a switch of one family alone.
const FLASH = wordsOf(s => s.file.model === "flash-next"), Q35 = wordsOf(s => s.file.model !== "flash-next");
export const ONLY = {
    flash: { says: "Qwen3.8-Flash-Next only.", words: FLASH },
    q35: { says: "Qwen4-35B-A3B only.", words: Q35 },
    served: { says: "Qwen3.8-Flash-Next and Qwen4-35B-A3B only.", words: [...FLASH, ...Q35, OWN] },
    head: { says: "Exact modes only.", words: [...wordsOf(s => s.mode.name === "Exact" && s.file.kind !== "flash-q8"), OWN] },
    qwen: { says: "qwen and qwen4-35b only.", words: wordsOf(s => s.mode.name === "Never waiting") },
    never: { says: "The never-waiting modes of Qwen3.8-Flash-Next and Qwen4-35B-A3B only.", words: wordsOf(s => s.mode.name === "Never waiting") },
};
/** Whether a start of `word` takes what `only` limits (no `only`, or no word: every start does). */
export const takes = (only, word) => !only || !word || only.words.includes(word);

const whole = (low, high, what) => v => { if (!Number.isInteger(v) || v < low || v > high) throw refuse(`${what} is a whole number from ${low} to ${high}`); return v; };
const between = (low, high, step, what) => v => { if (typeof v !== "number" || !Number.isFinite(v) || v < low || v > high || Math.abs(v / step - Math.round(v / step)) > 1e-9) throw refuse(`${what} is a number from ${low} to ${high}, in steps of ${step}`); return v; };

/** The further switches: variables of the engine's process that the scripts and the engine read and that have no
 *  control of their own here. Only these names are taken, and a value of plain characters only: nothing of the
 *  system's (PATH, NODE_OPTIONS, a loader's variables) and nothing the controls above set. */
export const SWITCHES = [
    { name: "KEYHOLE_KV16", only: ONLY.flash, says: "1: the attention's keys and values in 16 bits: half the bytes a position, a little further from exact" },
    { name: "KEYHOLE_KVRAM", only: ONLY.q35, says: "0: every position's keys and values in VRAM; 1: past a cache of 81,920 positions the old ones in RAM, exact (Qwen4-35B-A3B's exact modes have it past a context of 131,072)" },
    { name: "KEYHOLE_HEAD_ROOM", only: ONLY.q35, says: "1: the drafting head's keys and values share their buffers with a few layers' experts, which leave as the context fills them: some 180 more experts in VRAM early in a context, none at a full one; exact" },
    { name: "KEYHOLE_HEAD_SEEN", only: ONLY.q35, says: "0: the drafting head's list as before, the vocabulary's first 65,536 tokens alone; N: its first 32,768 and up to N tokens the context holds (the exact starts of the files in 4 to 6 bits have 4096 unless set); the same text" },
    { name: "KEYHOLE_KQ_SHAPE", only: ONLY.q35, says: "the VRAM experts' kernels of unsloth's files, to compare them: 0: as built; 1: with fewer threads a row; two shapes, as 32x4/gather+16x2: with each input read once for several rows; unless this is set the engine chooses by card and file; the same text" },
    { name: "KEYHOLE_WRITTEN", only: ONLY.served, says: "0: a prompt's batch trades experts between RAM and VRAM by its own counts alone, as the engine did before" },
    { name: "KEYHOLE_SHED_PIN", only: ONLY.served, says: "0: a shed keeps no checkpoint at its edge (for measuring what the checkpoint saves)" },
    { name: "KEYHOLE_PARK", only: ONLY.served, says: "0: no conversation parked; N: up to N other conversations kept in RAM while one is served (the exact modes have 2 where they can park), each put back when it comes again, so that a program that sends requests of its own between a conversation's turns (VS Code's, Claude Code's) does not make the engine read the conversation again; the same bits. Not with pictures, never waiting, or with a shed (results/park.md)" },
    { name: "KEYHOLE_SAMPLING", only: ONLY.served, says: "model (set by the app): every request is drawn at the model's own temperature, top_p and top_k, whatever the program that sends it asks; request: as it asks. VS Code's Copilot asks for nearly the most likely token at every step, which makes the model repeat itself without end (docs/other-tools.md)" },
    { name: "KEYHOLE_SSD_LOG", says: "a file: every expert read from the SSD is written to it, for ssdprobe/ssdlog.py" },
];
const PLAINLY = /^[A-Za-z0-9._:+\\/-]{1,200}$/;
function switches(v) {
    if (!Array.isArray(v) || v.length > SWITCHES.length) throw refuse("further switches are a list of names and values");
    return v.map(sw => {
        const name = String(sw?.name ?? ""), value = String(sw?.value ?? "");
        if (!SWITCHES.some(known => known.name === name)) throw refuse(`${name.slice(0, 40) || "a switch"} is not one the scripts or the engine know: ${SWITCHES.map(known => known.name).join(", ")}`);
        if (!PLAINLY.test(value)) throw refuse(`the value of ${name} is letters, digits and . _ : + / \\ - only, up to 200`);
        return { name, value };
    }).filter((sw, i, all) => all.findIndex(other => other.name === sw.name) === i);
}

/** The advanced settings, each with what it does, its default, its range and whether the engine must start again for
 *  it. Each one reaches the engine today, through the launch scripts (`launch`), at a start of the words its `only`
 *  names (ONLY). A default of null is the scripts' own choice, which `by` says. */
/** The most RAM a start may lock on this PC, in GB (fit.mjs, `ramMost`): 28 on a 32 GB PC. */
const RAM_MOST = ramMost(os.totalmem());

export const ADVANCED = {
    shed: { group: "Making room", label: "Stale steps leave from", unit: "tokens", min: 0, max: 262144, step: 1024, default: 0, only: ONLY.served, restart: true, check: whole(0, 262144, "the mark"),
        says: "From this many tokens in the prompt on, the engine holds a session's older steps in a short form and reads again what follows them (engine serve --shed). 0, the default: never; a step held short is a step the model no longer sees whole." },
    shedWhole: { group: "Making room", label: "Steps left whole", min: 1, max: 16, by: "2 (4 from 131,072 on)", only: ONLY.served, restart: true, check: whole(1, 16, "the steps left whole"),
        says: "How many of a session's last steps a shed leaves as they are, at most (--shed-whole): of those, only as many as leave 4,096 tokens or fewer out of their short form, the newest one always." },
    ramGb: { group: "Memory", label: "RAM for experts", unit: "GB", min: 8, max: RAM_MOST, by: "24", only: ONLY.served, restart: true, check: whole(8, RAM_MOST, "the RAM"),
        says: "The RAM the engine locks for experts: 24 GB hold 8,642 of them and leave a 32 GB PC about 7 GB for Windows and everything else; up to all of this PC's RAM but 4 GB. Windows may grant less at a start, down to 18 GB, and then RAM holds fewer. Qwen4-35B-A3B's 8-bit experts are larger: 24 GB hold 7,154 of them." },
    vramGb: { group: "Memory", label: "VRAM for experts, at most", unit: "GB", min: 1, max: 16, step: 0.5, by: "none (all the driver gives)", restart: true, check: between(1, 16, 0.5, "the VRAM"),
        says: "A cap on the VRAM the experts may take (--vram-gb): 9 GB hold 3,255. Fewer experts in VRAM is slower; it leaves VRAM to another program." },
    spareGb: { group: "Memory", label: "Room left on the GPU for other programs", unit: "GB", min: 0.5, max: 4, step: 0.1, default: 0.6, restart: true, check: between(0.5, 4, 0.1, "the room left on the GPU"),
        says: "The GPU memory the engine leaves free when it starts (KEYHOLE_SPARE_GB); it stays free while the engine runs. 0.6 GB is what 1.2 left once a session's first reply was written, before the engine made at its load the memory a session takes later. A browser's first seconds with a video page take 1.2 GB; beside an engine that left 0.5 GB, another program could take 1.07 GB before the engine's memory was moved out and its writing stalled. Each GB more is a GB fewer of experts in VRAM: 1.2 against 0.6 holds 340 experts fewer of the 4-bit-experts file." },
    think: { group: "Replies", label: "Thinking cap", unit: "tokens", min: 0, max: 32768, step: 256, by: "half of a reply's room", only: ONLY.served, restart: true, check: whole(0, 32768, "the cap"),
        says: "A cap on a reply's thinking at every effort (KEYHOLE_THINK); the engine closes the thinking there. 0: none. Unset, a reply thinks up to half of its room, the rest left to act: the model's makers set no cap of their own, and the effort only tells the model how hard to think." },
    head: { group: "Exact mode", label: "Drafting head", only: ONLY.head, kind: "bool", default: true, restart: true, check: yes("the drafting head"),
        says: "The model's own head drafts tokens for the model to check, so an exact mode writes the same text faster: Flash-Next 22% in a scripted session at temperature 0, Qwen4-35B-A3B 78 to 80 tok/s for 72 on a code reply. Off: its VRAM goes to experts (Flash-Next's head takes 2.3 GB, 847 experts' room). The never-waiting modes have a switch of their own." },
    headNever: { group: "Replies", label: "Drafting head", only: ONLY.qwen, kind: "bool", default: true, restart: true, check: yes("the drafting head"),
        says: "The model's own head drafts tokens for the model to check: faster (Flash-Next 61 to 64 tok/s for 51 on a code reply and 53.8 in a Claude Code session; Qwen4-35B-A3B 73 to 77 on a code reply). Its VRAM is taken from experts, so a few more picks are stood in for and the text is a little further from exact. Used where its file is; off: KEYHOLE_HEAD=0." },
    draft: { group: "Exact mode", label: "Drafts a pass", only: ONLY.head, min: 1, max: 8, default: 3, restart: true, check: whole(1, 8, "the drafts a pass"),
        says: "How many tokens the drafting head proposes a pass (--draft)." },
    showPreview: { group: "Replies", label: "Let the model open the preview", kind: "bool", default: true, check: yes("letting the model open the preview"), says: "The model may put a file of the folder before you beside the chat (its tool Show): never asked, once a reply at most, never taking the focus. Off: it is not offered the tool. Taken at the next message." },
    pickSkills: { group: "Replies", label: "Let the model pick skills", kind: "bool", default: false, check: yes("letting the model pick skills"), says: "The model is told every installed skill's name and what it is for (some 30 tokens a skill, in every request) and loads one itself when a request fits it (its tool Skill). Off: a skill is used when you ask for it, with /NAME at the start of a message or by its name. Skills are read from ~/.claude/skills and the working folder's .claude/skills. Taken at the next message." },
    vision: { group: "Replies", label: "Vision", kind: "bool", default: true, only: ONLY.served, restart: true, check: yes("vision"),
        says: "The model sees pictures through its vision file, which is read when the first picture comes (834 MB of RAM for a second or two). Off: the model does not see pictures." },
    waitHeaviest: { group: "Never waiting", label: "Missing experts waited for", only: ONLY.never, min: 0, max: 10, default: 1, restart: true, check: whole(0, 10, "the experts waited for"),
        says: "While a never-waiting mode writes, it still waits for this many of a layer's heaviest wanted experts that memory lacks (--wait-heaviest). Waiting for fewer was a quarter faster in one test, and the model acted worse." },
    waitShare: { group: "Never waiting", label: "Least weight waited for", only: ONLY.never, min: 0, max: 1, step: 0.01, default: 0, restart: true, check: between(0, 1, 0.01, "the least weight"),
        says: "Such an expert is waited for only if its weight among the ten picked is at least this (--wait-share)." },
    port: { group: "Files and port", label: "The engine's port", min: 1024, max: 65535, default: 8080, plain: true, restart: true, check: whole(1024, 65535, "the port"),
        says: "Where the engine answers, on 127.0.0.1. Another program on the port stops a start." },
    lan: { group: "Files and port", label: "Other devices on the network", kind: "bool", default: false, check: yes("other devices on the network"),
        says: "Programs on your network's other devices may use the model too, with a key: the Engine screen shows this PC's address there, the key and each program's settings, under \"Use it from other programs\", which has this switch too (KEYHOLE_LAN_KEY). The engine that runs takes it at once, its model and context kept. Windows may ask once whether keyhole-engine may be reached: allow it on private networks. Nothing is encrypted on the way, so use it in a network you trust. Off: this PC's programs only." },
    models: { group: "Files and port", label: "Model files", kind: "folder", by: "models beside the scripts", restart: true, check: v => (v === "" ? v : folder(v)),
        says: "The folder that holds the model folders (Qwen3.8-Flash-Next-GGUF and the others)." },
    lora: { group: "Files and port", label: "LoRA adapter", kind: "file", by: "none", only: ONLY.flash, restart: true, check: v => (v === "" ? v : file(v)),
        says: "One LoRA adapter in llama.cpp's GGUF format, merged into the model's weights as the engine loads (KEYHOLE_LORA): each tensor it names stays in its own packing, so the engine runs as fast as without it, and the output is the adapted model's. The engine refuses to start on an adapter it cannot merge, and says why." },
    lora35: { group: "Files and port", label: "LoRA adapter, Qwen4-35B-A3B", kind: "file", by: "none", only: ONLY.q35, restart: true, check: v => (v === "" ? v : file(v)),
        says: "The same for Qwen4-35B-A3B's modes, with an adapter made for its tensors (KEYHOLE_LORA). Each model has its own: an adapter for the one stops the other's load." },
    switches: { group: "Further switches", label: "Further switches", kind: "switches", default: [], restart: true, check: switches,
        says: "A variable of the engine's process by its name, for what has no control here, from the list the scripts and the engine know." },
};
for (const item of Object.values(ADVANCED)) item.default ??= item.kind === "folder" || item.kind === "file" ? "" : null;
const ALL = { ...PLAIN, ...ADVANCED };

/** What the launch scripts are given for the settings `set` at a start of the word `word`: variables of their process
 *  (the scripts' switches, docs/setup.md) and flags for the engine after the mode's own, without what that word's engine
 *  does not take (ONLY); with no word, all of them. Each value has passed its setting's check. */
export function launch(set, word) {
    const s = Object.fromEntries(Object.entries(set).filter(([key]) => takes(ADVANCED[key]?.only, word)));
    s.switches = (set.switches ?? []).filter(sw => takes(SWITCHES.find(known => known.name === sw.name)?.only, word));
    const env = {}, flags = [];
    if (s.shed != null) env.KEYHOLE_SHED = String(s.shed);
    if (s.shedWhole != null) env.KEYHOLE_SHED_WHOLE = String(s.shedWhole);
    if (s.ramGb != null) env.KEYHOLE_RAM_GB = String(s.ramGb);
    if (s.spareGb != null) env.KEYHOLE_SPARE_GB = String(s.spareGb);
    if (s.think != null) env.KEYHOLE_THINK = String(s.think);
    if (s.head === false || s.headNever === false) env.KEYHOLE_HEAD = "0";
    if (s.vision === false) env.KEYHOLE_VISION = "0";
    if (s.port != null) env.KEYHOLE_PORT = String(s.port);
    if (s.lan && s.lanKey) env.KEYHOLE_LAN_KEY = s.lanKey;
    if (s.models) env.KEYHOLE_MODELS = s.models;
    if (s.lora) env.KEYHOLE_LORA = s.lora;
    if (s.lora35) env.KEYHOLE_LORA = s.lora35; // the two never reach one start (ONLY)
    for (const sw of s.switches ?? []) env[sw.name] = sw.value;
    if (s.vramGb != null) flags.push("--vram-gb", String(s.vramGb));
    if (s.draft != null && s.draft !== 3) flags.push("--draft", String(s.draft));
    if (s.waitHeaviest != null && s.waitHeaviest !== 1) flags.push("--wait-heaviest", String(s.waitHeaviest));
    if (s.waitShare) flags.push("--wait-share", String(s.waitShare));
    return { env, flags };
}
/** The advanced settings as the page shows them: everything but the checks. */
export const described = () => Object.entries(ADVANCED).map(([key, { check, ...item }]) => ({ key, ...item }));

/** The settings that name a folder or a file of this PC, by `folder`'s and `file`'s checks. */
const PATHS = ["folder", "models", "lora", "lora35"];
/** A whole path by its form alone, as those checks take one. */
const formed = v => typeof v === "string" && !!v && v.length <= 1000 && path.isAbsolute(v) && !/[\0\r\n]/.test(v);
/** The form of the settings' file this version writes (`v`); a file of a later form is a later version's. */
const FORM = 2;
const PAUSE = new Int32Array(new SharedArrayBuffer(4));
/** `text` written to `to`: flushed to the drive under another name first, then given the name, so that a power cut
 *  leaves the file as it was or as it is now, never half written or read as zeros. A rename refused for a moment (on
 *  Windows, an antivirus or a backup program that has the file open) is tried again for half a second. */
function written(to, text) {
    const part = to + ".part", out = fs.openSync(part, "w");
    try {
        fs.writeSync(out, text);
        fs.fsyncSync(out);
    } finally {
        fs.closeSync(out);
    }
    for (let tries = 0; ; tries++) {
        try { return fs.renameSync(part, to); } catch (e) {
            if (tries === 10 || !["EPERM", "EACCES", "EBUSY"].includes(e.code)) throw e;
            Atomics.wait(PAUSE, 0, 0, 50);
        }
    }
}

/** The settings kept in `file`. A value its check refuses gives that setting's default; a folder or a file that is not
 *  there as the file is read (a drive not plugged in, a share not reached) is kept as it was written, by its form alone,
 *  and is said to be absent (`absent`): put back to its default, the next downloads of tens of GB would go to Keyhole's
 *  own drive. A file that cannot be read or is damaged gives every default; one of a later version gives the settings
 *  this version knows. Such a file, and one that held a value refused, is kept as it was under another name beside it
 *  (settings.json.bad, or settings.json.v3 for a later version's) before anything is written over it, and `trouble` says
 *  so. Every write is flushed before it takes the file's name. */
export function store(file) {
    const defaults = () => Object.fromEntries(Object.entries(ALL).map(([key, s]) => [key, s.default]));
    let held = { ...defaults(), recent: [] }, trouble = null, text = null;
    try { text = fs.readFileSync(file, "utf8"); } catch (e) { if (e.code !== "ENOENT") trouble = { why: `it could not be read (${e.code ?? e.message})`, as: "bad", all: true }; }
    if (text !== null) {
        let was = null;
        try { was = JSON.parse(text); } catch {}
        const form = was !== null && typeof was === "object" && !Array.isArray(was) && Number.isInteger(was.v) && was.v >= 1 ? was.v : 0;
        if (!form) trouble = { why: "it was damaged", as: "bad", all: true };
        else {
            // A file of the first form kept every default as a value, RAM's 24 GB too: that is the scripts' own choice
            // now, the same 24 for every word of then.
            if (was.v === 1 && was.ramGb === 24) delete was.ramGb;
            // The MCP server was one name ("" for none) until several could be switched on.
            if (typeof was.mcp === "string") was.mcp = was.mcp ? [was.mcp] : [];
            const refused = [];
            for (const [key, s] of Object.entries(ALL)) {
                if (!(key in was) || key === "own") continue;
                if (was[key] === s.default) { held[key] = s.default; continue; } // a setting not set is written as its default (null: the scripts' own choice)
                try { held[key] = s.check(was[key]); } catch {
                    if (PATHS.includes(key) && formed(was[key]) && !fs.existsSync(was[key])) held[key] = was[key]; // not there now: kept
                    else refused.push((ADVANCED[key]?.label ?? key).replace(/^The /, "the "));
                }
            }
            // Each model of one's own by itself, its files by their form: one whose drive is not there now stays kept.
            if ("own" in was) {
                const own = (Array.isArray(was.own) ? was.own : [null]).flatMap(p => { try { return [profile(p, false)]; } catch { return []; } });
                held.own = own.slice(0, OWN_MOST);
                if (held.own.length < (Array.isArray(was.own) ? was.own.length : 1)) refused.push("models of one's own");
            }
            held.recent = (Array.isArray(was.recent) ? was.recent : []).flatMap(dir => { try { return [folder(dir)]; } catch { return []; } }).slice(0, 6);
            if (form > FORM) trouble = { why: `it was written by a later version of Keyhole (its form ${form}), and only the settings this version knows were read`, as: `v${form}` };
            else if (refused.length) trouble = { why: `it held values this version of Keyhole does not take (${refused.join(", ")}), which have their defaults now`, as: "bad" };
        }
    }
    // The file as it was, under a name of its own beside it: the first free one, or one that holds these bytes already
    // (each start that reads the same file finds its copy). A file that could not be read is copied once it can be.
    let aside = null;
    if (trouble) {
        for (let n = 1; !aside; n++) {
            const name = `${file}.${trouble.as}${n > 1 ? `-${n}` : ""}`;
            let had = null;
            try { had = fs.readFileSync(name, "utf8"); } catch {}
            if (had === null || (text !== null && had === text) || n === 20) aside = name;
        }
        trouble.kept = aside;
    }
    let owed = !!trouble; // the copy is still to be made
    const keepAside = () => {
        if (!owed) return;
        let bytes = text;
        if (bytes === null) {
            try { bytes = fs.readFileSync(file, "utf8"); } catch (e) {
                if (e.code === "ENOENT") return void (owed = false);
                throw Object.assign(new Error(`the settings could not be written: ${path.basename(file)} could not be read (${e.code ?? e.message}), and it is not written over before it is kept`), { status: 500 });
            }
        }
        let had = null;
        try { had = fs.readFileSync(aside, "utf8"); } catch {}
        if (had !== bytes) written(aside, bytes);
        owed = false;
    };
    try { keepAside(); } catch {} // else before the first write
    const save = () => {
        fs.mkdirSync(path.dirname(file), { recursive: true });
        keepAside();
        written(file, JSON.stringify({ v: FORM, ...held }, null, 1));
    };
    /** Whether a setting's folder or file is there now. */
    const there = key => { try { ALL[key].check(held[key]); return true; } catch { return false; } };
    return {
        file,
        get: () => structuredClone(held),
        /** The settings that name a folder or a file which is not there now, each by its key and its path as kept. */
        absent: () => PATHS.filter(key => held[key] && !there(key)).map(key => ({ key, path: held[key] })),
        /** What was wrong with the file as it was read, and where it is kept as it was; null where nothing was. */
        trouble: () => trouble && { why: trouble.why, kept: trouble.kept,
            says: `The settings file could not be taken whole: ${trouble.why}${trouble.all ? ", so Keyhole started with its default settings" : ""}. `
                + (owed ? `It is kept as ${trouble.kept} before anything is written over it.` : `The file as it was is kept as ${trouble.kept}.`) },
        /** Changes the settings `patch` names, each by its check; refuses the whole patch if one fails. `null` is the default. */
        set(patch) {
            if (typeof patch !== "object" || patch === null || Array.isArray(patch)) throw refuse("settings are given as names and values");
            const next = { ...held };
            for (const [key, value] of Object.entries(patch)) {
                if (!ALL[key]) throw refuse(`there is no setting ${String(key).slice(0, 40)}`);
                next[key] = value === null ? ALL[key].default : ALL[key].check(value, held[key]);
            }
            if (!next.lanKey && (next.lan || "lanKey" in patch)) next.lanKey = newKey();
            if (next.folder) next.recent = [next.folder, ...held.recent.filter(dir => dir.toLowerCase() !== next.folder.toLowerCase())].slice(0, 6);
            held = next;
            save();
            return structuredClone(held);
        },
    };
}
