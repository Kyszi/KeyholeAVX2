// The defaults this PC gives a file of the catalog (app/models/catalog.mjs), from its RAM and its GPU's memory as
// app/pc.mjs reads them: the RAM to lock for experts, the VRAM the engine takes, the longest context, whether the file
// fits this PC at its full speed, and the files the page tags "fastest" and "nearest the 8-bit file". Each is a reckoning from the records' figures that the
// catalog carries (a file's experts, the bytes of a slot, the experts a 16 GB card held at the load); a setting set by
// hand is used as it is. docs/app.md, "Defaults from this PC", says the same in words.
import { FILES } from "./models/catalog.mjs";
import { ramHolds, ramTakes } from "./web/figures.js";

const GB = 1e9, GIB = 2 ** 30;
/** What Windows and the other programs keep of RAM: about 12 GB of a 32 GB PC was used by everything but the engine in a
 *  real session; three eighths of a smaller PC's. */
export const reserve = total => Math.min(12 * GIB, (3 * total) / 8);
/** The most RAM, in whole GB, a start may lock on a PC of `total` bytes: all but 4 GB, which Windows keeps; 8 at least.
 *  28 on a 32 GB PC, 44 on a 48 GB one, 60 on a 64 GB one. The figure reckoned for a file leaves more (`reserve`). */
export const ramMost = total => Math.max(8, Math.round(total / GIB) - 4);
/** The records' card: the experts in VRAM that the catalog gives were held by a 16 GB GPU. */
const CARD = 16 * GIB;
/** Bytes a context's position takes of VRAM for the attention's keys and values in 32 bits: Flash-Next's 52 KB,
 *  Qwen4-35B-A3B's 10.7 GB at 262,144. "auto" is the longest context whose full keys take at most this share of the card
 *  in 32 bits, and never past 131,072, where a start would hold them in 16 bits (KEYHOLE_KV16), which moves exact mode's
 *  output: that is on only where a person chooses 262,144. 131,072 on a 16 GB card, as the records ran it. */
const KV = { flash: 52e3, q35: 10.7e9 / 262144 }, KV_SHARE = 0.45;
export const CONTEXTS = [32768, 49152, 65536, 98304, 131072, 262144];
/** Qwen4-35B-A3B's full keys also fit what the driver's budget leaves beside the model's other parts: those took 4.61 GB
 *  with the drafting head (UD-IQ4_XS at 65,536 on the RX 7900 GRE, KEYHOLE_VRAM_WATCH=1: 4,613 MB since the load began),
 *  and the engine keeps 0.5 GB spare (engine/src/qwen4/layout.rs, MARGIN); the budget is the lowest share of a card seen,
 *  an RTX 3070 Laptop GPU's 7.60 GB of 8.59 (`kbench mem`; the RX 7900 GRE's 0.949). So 49,152 on an 8 GB card, where
 *  that laptop's load at 131,072 ended for want of room and 49,152 loaded with 1,915 experts in VRAM; 131,072 still on
 *  a 12 or 16 GB one. The 8-bit files and the IQ4_NL-experts file take more beside their experts: on an 8 GB card the
 *  load says how long a context fits. Flash-Next's other parts alone take more than an 8 GB card. */
const Q35_BESIDE = 4.61e9 + 0.5e9, BUDGET = 0.885;
/** Past 131,072 positions Qwen4-35B-A3B's starts hold only a cache of 81,920 positions' keys and values in VRAM (1.68 GB in
 *  16 bits) and the rest, at least as many, in a pool in RAM that comes out of the RAM locked (KEYHOLE_KVRAM, which
 *  app/engine/modes.mjs sets for the exact modes; engine/src/qwen4/kvram.rs): 3.69 GB at 262,144, 9.06 at 524,288. The
 *  cache and the pool come to every position's keys, so the RAM is the one a reckoning of every key in VRAM gives, but
 *  for where those keys would take more than the experts' whole room in VRAM, as at 524,288, which this one keeps. */
const CACHE = 81920, KV16 = 20480; // positions; bytes a position takes of the ten layers' keys and values in 16 bits
/** Bytes of VRAM a position takes past 262,144 beside the keys, reserved at the load (engine/src/qwen4/layout.rs,
 *  `ledger`): the indexer's scores at batches of 1,024 (1,024), its pooled keys (1,280), the rotary table (256) and the
 *  head's cache with its raw and pooled keys (2,688). Up to 262,144 the 1 GB beside the experts holds it: the app's
 *  sessions there kept every expert at the RAM reckoned without it. */
const BESIDE = 5248;

/** This PC's defaults for `file` (a catalog file) at a context of `ctx` positions (0 or none: `context`, the auto one),
 *  given `pc` ({ ram, gpu: { bytes, integrated } }, null where not read): `ram` the GB to lock (whole, 8 to `ramMost`; less on
 *  an integrated GPU that holds every expert, where only what the load needs beside them is locked), `need` the GB that
 *  hold every expert VRAM does not once the context is full, `room` what this PC leaves the engine, `fits` (every expert
 *  in VRAM or RAM), `drive` the GB of experts held nowhere, read from the drive when a token picks them (exact mode waits
 *  for them, never waiting stands in for them), `more` the GB of RAM it lacks to load at all (where this PC leaves the
 *  engine less than the 8 GB it locks at least), `context` the longest context, `vram` the GB the engine takes (all but
 *  the 0.6 GB left to other programs), `pool` the GB of the RAM locked that the old positions' keys and values take past
 *  131,072 (0 below), `lacks` the experts VRAM does not hold once the context is full (`loaded`: those a load holds there before the context
 *  fills; `full`: that context), `rooms` whether RAM keeps each of
 *  them at its own size (below). The experts in VRAM are the load's; as the context fills, its keys and values take
 *  the room of experts, which then need RAM: a full 262,144 of Qwen4-35B-A3B's 16-bit keys took 3,020 of a load's 4,934
 *  (results/qwen4-35b.md, "What a long context costs a token"). Null figures where the file or the PC gives none. */
export function fit(file, pc, ctx = 0) {
    const f = file?.fit, total = pc?.ram, card = pc?.gpu?.bytes;
    if (!f || !total) return { ram: null, need: null, room: null, fits: null, more: null, drive: null, context: null, vram: null, pool: null, loaded: null, full: null };
    const flash = file.kind.startsWith("flash"), kv = flash ? KV.flash : KV.q35, can = (card ?? CARD) * KV_SHARE;
    const keyRoom = (card ?? CARD) * BUDGET - Q35_BESIDE; // Qwen4-35B-A3B's (Q35_BESIDE)
    const context = CONTEXTS.filter(n => n <= 131072 && n * kv <= can && (flash || n * kv <= keyRoom)).at(-1) ?? 32768;
    // Past 131,072 a start holds the 35B's keys in 16 bits, the cache's in VRAM and the rest in RAM (CACHE, BESIDE).
    const full = ctx || context, pooled = !flash && full > 131072;
    const keys = pooled ? Math.min(full, CACHE) * KV16 + Math.max(0, full - 262144) * BESIDE : full * kv, pool = pooled ? Math.max(full - CACHE, CACHE) * KV16 : 0;
    // An integrated GPU's memory is the PC's RAM: what the engine takes of it (every expert, the keys, and what the records'
    // card held beside its experts) is no longer there to lock.
    // Where a file's layers differ in size, an expert takes `mean` bytes of VRAM on average (app/models/catalog.mjs).
    const inCard = f.mean ?? f.slot;
    const taken = pc.gpu?.integrated ? Math.min(card * BUDGET, f.experts * inCard + keys + CARD - f.vram * inCard) : 0;
    const free = Math.floor((total - reserve(total) - taken) / GB), room = Math.max(8, Math.min(ramMost(total), free));
    const loaded = Math.max(0, Math.round(f.vram + (card ? (card - CARD) / inCard : 0)));
    const inVram = Math.max(0, loaded - Math.ceil(keys / inCard)), lacks = Math.max(0, f.experts - inVram);
    // RAM holds the experts VRAM lacks in slots of the largest one's size. A file whose layers' experts differ (`sizes`)
    // can have each kept at its own size instead (KEYHOLE_RAM_ROOMS=1: `ramVars`), which takes up to a third less RAM
    // and a little time at each expert that enters: so only where whole slots do not fit this PC.
    const gbOf = bytes => Math.ceil(bytes / GB + 1); // and 1 GB more: the slots' pages, and a few experts more than a load's count
    const rooms = !!f.sizes && gbOf(ramTakes(f, lacks, false) + pool) > room, left = ramTakes(f, lacks, rooms) + pool, need = gbOf(left);
    // An integrated GPU whose memory holds every expert, a full context's keys beside them: RAM's copies of experts would
    // serve nothing, so a start asks only for what the load needs of RAM whatever VRAM holds, the old positions' keys and
    // values past 131,072 (`pool`) and two layers' experts (a batch's layer and the next one's, read ahead:
    // engine/src/qwen4/open.rs refuses less), and 1 GB more. Not run on such a PC: a figure too small is refused at the
    // load in words (the engine's "RAM for N experts is too little"), not a crash.
    const layer = f.experts / (flash ? 48 : 40), all = pc.gpu?.integrated && inVram >= f.experts;
    const ram = all ? Math.min(room, Math.max(need, Math.ceil((pool + ramTakes(f, 2 * layer, rooms)) / GB) + 1)) : Math.max(8, Math.min(room, need));
    return { ram, need, room, fits: !f.drive && need <= room, more: Math.max(0, 8 - free), drive: !f.drive && need <= room ? 0 : Math.max(1, Math.round((left - ram * GB) / GB)),
        context, vram: card ? Math.round((card / GIB - 0.6) * 10) / 10 : null, pool: Math.round(pool / GB * 100) / 100, lacks, rooms, loaded: Math.min(loaded, f.experts), full };
}

/** A start's RAM as the engine's variables, for `file` at a context of `ctx` on this PC: KEYHOLE_RAM_GB, the one `env`
 *  holds (the settings', a flag's) else this PC's own default where there is one; and KEYHOLE_RAM_ROOMS=1 for a file
 *  whose layers' experts differ in size, where whole slots of that RAM do not hold the experts VRAM lacks: RAM then
 *  keeps each expert at its own size (engine/src/store.rs, `own_rooms`). One that `env` holds stays as it is. */
export function ramVars(file, pc, ctx, env = {}) {
    const auto = fit(file, pc, ctx), gb = env.KEYHOLE_RAM_GB ?? auto.ram;
    const own = env.KEYHOLE_RAM_ROOMS == null && gb != null && !!file?.fit?.sizes && auto.lacks != null && ramHolds(file.fit, (+gb - auto.pool) * GB, false) < auto.lacks;
    return { ...(gb != null && { KEYHOLE_RAM_GB: String(gb) }), ...(own && { KEYHOLE_RAM_ROOMS: "1" }) };
}

/** The context and the RAM that the app's first open settled into the settings before this version, from the file of the
 *  mode the settings had then, before any file was chosen: Flash-Next's, the default mode then. They stayed for whatever
 *  file was started later: 21 GB of RAM locked on a PC of 32 GB with a 16 GB card, where UD-IQ4_XS takes 14, and a
 *  context of 65,536 on an 8 GB card, where 49,152 fits. Settings `s` that still hold that pair as this PC `pc` gives it
 *  get both back to auto ({ context: 0, ramGb: null }), so that each start reckons them from its own file, as a first
 *  start does now; other settings, or a PC not read, give null. A start of Flash-Next reckons the same pair again. */
export function earlierFigures(s, pc) {
    const flash = FILES.find(f => f.id === "Qwen3.8-Flash-Next-IQ4_NL"), context = fit(flash, pc).context;
    if (!context || s.context !== context || s.ramGb == null || s.ramGb !== fit(flash, pc, context).ram) return null;
    return { context: 0, ramGb: null };
}

/** Of Qwen4-35B-A3B's files that fit this PC at a context of `ctx` (0: auto), the one that `better` puts first: of its
 *  files of 4 bits and more where one fits, else of its files under 4 bits (the catalog's `low`), which are for a PC
 *  that holds no other. */
const best = (pc, ctx, has, better) => {
    const fitting = FILES.filter(f => f.model === "qwen4-35b" && !f.checking && has(f.fit) && fit(f, pc, ctx).fits), full = fitting.filter(f => !f.low);
    return (full.length ? full : fitting).sort((a, b) => better(a.fit, b.fit))[0]?.id ?? null;
};
/** The page's two tags, each a fact of the records: "fastest", the file that wrote the same reply fastest (results/quants.md,
 *  like for like: each file following the IQ4_NL-experts file's reply), and "nearest the 8-bit file", the lowest KL from the
 *  8-bit file's output on the code reply; each among the files that fit this PC. */
export const fastest = (pc, ctx = 0) => best(pc, ctx, f => f?.tps != null, (a, b) => b.tps - a.tps);
export const nearest = (pc, ctx = 0) => best(pc, ctx, f => f?.kl != null, (a, b) => a.kl - b.kl);

/** Every file's defaults at the context the settings name (0: auto), by its id, and the two tags' files: what the page is
 *  told. */
export const fits = (pc, ctx = 0) => ({ byFile: Object.fromEntries(FILES.map(f => [f.id, fit(f, pc, ctx)])), fastest: pc ? fastest(pc, ctx) : null, nearest: pc ? nearest(pc, ctx) : null });
/** Every file's defaults at each of `contexts`, by context and id: the Start page's RAM row follows the context chosen
 *  there before it is started (the settings' context changes only at a start). */
export const fitsAt = (pc, contexts) => Object.fromEntries(contexts.map(n => [n, Object.fromEntries(FILES.map(f => [f.id, fit(f, pc, n)]))]));
