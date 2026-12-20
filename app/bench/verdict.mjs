// The verdict of "Measure this PC" (app/bench.mjs): the main limit on this PC's writing and, where the numbers back one,
// one change, in a line of the card and of the report. Each rule is a threshold on what the measurement's first run
// printed (app/bench/lines.mjs) and on what the app read of the GPU's memory before it; where no rule holds, or a figure is
// missing, it says less rather than guess. docs/app.md, "Measure this PC", gives the rules in words.
import { split } from "./lines.mjs";

/** Qwen4-35B-A3B's experts: 40 layers of 256. */
export const EXPERTS = 10240;
const GB = 1e9, GIB = 2 ** 30;
/** The thresholds, as shares of a written token's time on the CPU's clock (`ms per token`) or in GB:
 *  - `part` and `gpu`: the CPU's experts and the drive's reads together take `part` or more: they are the main limit; `gpu`
 *    or less: the GPU is. Between the two, no part stands out. The CPU's clock counts the CPU's experts whole, where the
 *    GPU's own clock (KEYHOLE_TIMES) shows part of them done while the GPU computes VRAM's: on the reference PC they were
 *    23% of a token on the CPU's clock and the GPU waited 10% of its time; on an RTX 3070 Laptop GPU both said 58%.
 *  - `others`: other programs' VRAM that is worth closing them for, where VRAM does not hold every expert.
 *  - `keep`: what Windows keeps of a card for itself (engine/src/gpu.rs, WINDOWS_KEEPS): what the engine and the other
 *    programs hold past the card less this has been moved into RAM, slowly and silently.
 *  - `free`: VRAM the engine's budget left unused that a cap ("VRAM for experts, at most") is worth raising for. */
export const RULES = { part: 0.4, gpu: 0.3, others: 1, keep: 0.5, free: 1 };

const pct = share => Math.round(100 * share);
const one = n => n.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const hundreds = n => Math.floor(n / 100) * 100;
const count = n => n.toLocaleString("en-US");

/** The verdict on a measurement: `got` its headline numbers ({ writing }), `ref` the reference PC's (null where the file has
 *  none), `write` the first run's lines read (app/bench/lines.mjs `detail`), `card` the GPU's bytes (app/pc.mjs), `others`
 *  the bytes of VRAM other programs held before the runs (null where not read), `limits` the start's memory settings
 *  ({ ram: GB locked, ramDefault: this PC's default, ramSet: set by hand, vram: "VRAM for experts, at most" in GB or null }).
 *  Returns { limit, line, change }: `limit` "memory", "cpu", "drive", "gpu" or null; `line` the whole of it in words;
 *  `change` the suggestion alone, or null. */
export function verdict({ got = {}, ref = null, write = null, card = null, others = null, limits = {} }) {
    const head = got.writing != null ? `Writing ${one(got.writing)} tok/s${ref?.writing ? `, ${pct(got.writing / ref.writing)}% of the reference PC` : ""}.` : "";
    const say = (limit, words, change = null) => ({ limit, line: [head, words, change].filter(Boolean).join(" "), change });
    const load = write?.load ?? null;
    // The experts a GB holds: RAM's room for experts against the RAM locked for them, both as the load says them.
    const perGb = load?.ram && load?.lockedGb ? load.ram / load.lockedGb : null;
    const otherGb = others != null ? others / GB : null;

    // The GPU's memory past what it holds: the engine's VRAM at the load and the other programs' before it.
    if (otherGb != null && card && load?.used != null) {
        const over = load.used + otherGb - (card / GB - RULES.keep);
        if (over > 0) {
            const words = `The main limit: the GPU's memory is overfull: other programs hold ${one(otherGb)} GB of its ${Math.round(card / GIB)} GB beside the engine's ${one(load.used)} GB, so Windows keeps part of it in RAM.`;
            const cap = perGb && load.vram ? Math.floor(2 * (load.vram / perGb - over - 0.2)) / 2 : null;
            return say("memory", words, cap > 1 ? `Closing them, or "VRAM for experts, at most" at ${cap} GB, gives the engine its room.` : "Closing them gives the engine its room.");
        }
    }
    const w = write?.written, s = split(w?.ms);
    if (!s) return say(null, "");
    const behind = s.cpu + s.ssd;
    if (behind <= RULES.gpu) return say("gpu", `The main limit: the GPU itself${load?.vram >= EXPERTS ? ", with every expert in VRAM" : ""}.`);
    if (behind < RULES.part) return say(null, `No one part stands out: the GPU's work takes ${pct(s.gpu)}% of a written token's time, the CPU's experts ${pct(s.cpu)}% and the drive's reads ${pct(s.ssd)}%.`);

    const limit = s.ssd > s.cpu ? "drive" : "cpu";
    const computed = w.reads ? w.reads.ram + w.reads.ssd : null;
    const words = limit === "cpu"
        ? `The main limit: the CPU computes ${computed != null ? `${one(computed)}% of the experts' picks, ` : "experts for "}${pct(s.cpu)}% of a written token's time${s.ssd >= 0.1 ? `, and reads from the drive take ${pct(s.ssd)}% more` : ""}.`
        : `The main limit: experts read from the drive${w.drive != null ? `, ${one(w.drive)} a token` : ""}, ${pct(s.ssd)}% of a written token's time${s.cpu >= 0.1 ? `; the CPU's experts take ${pct(s.cpu)}%` : ""}.`;
    // One change, the first the numbers back: VRAM that other programs hold, a cap below what the budget leaves, RAM for
    // experts set below this PC's default where the drive is the limit.
    const missing = load?.vram != null ? EXPERTS - load.vram : 0;
    if (otherGb != null && otherGb >= RULES.others && perGb && missing > 0) {
        const more = hundreds(Math.min(missing, otherGb * perGb));
        if (more >= 100) return say(limit, words, `Other programs hold ${one(otherGb)} GB of the GPU's memory: closing them lets about ${count(more)} more experts into VRAM.`);
    }
    if (limits.vram != null && load?.budget != null && load.budget - load.used >= RULES.free && perGb && missing > 0) {
        const more = hundreds(Math.min(missing, (load.budget - load.used - RULES.keep) * perGb));
        if (more >= 100) return say(limit, words, `"VRAM for experts, at most" is ${limits.vram} GB and leaves ${one(load.budget - load.used)} GB of the GPU's budget unused: without it about ${count(more)} more experts fit in VRAM.`);
    }
    if (limit === "drive" && limits.ramSet && limits.ramDefault > limits.ram && perGb) {
        const more = hundreds((limits.ramDefault - limits.ram) * perGb);
        if (more >= 100) return say(limit, words, `"RAM for experts" is ${limits.ram} GB, below this PC's default of ${limits.ramDefault} GB: at the default about ${count(more)} more experts stay in RAM.`);
    }
    return say(limit, words);
}
