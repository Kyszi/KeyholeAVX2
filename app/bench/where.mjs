// "Where the time goes": the lines of "Measure this PC"'s report (app/bench.mjs) and of its card that say why this PC is
// as fast as it is, from what the same two runs printed (app/bench/lines.mjs) and the VRAM other programs held before
// them. Plain sentences, a fact each; none where its figures are missing. No path and no name of the person's.
import { split } from "./lines.mjs";

const GB = 1e9, GIB = 2 ** 30;
const one = n => n.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const two = n => n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const pct = share => `${Math.round(100 * share)}%`;

/** A part's token on the CPU's clock and its experts' picks, in a sentence: `what` says which. */
function token(what, p) {
    const s = split(p?.ms);
    if (!s) return null;
    const picks = p.reads ? `; the experts' picks from VRAM ${one(p.reads.vram)}%, RAM ${one(p.reads.ram)}%, the drive ${one(p.reads.ssd)}%` : "";
    const drive = p.drive != null && p.reads?.ssd > 0 ? ` (${one(p.drive)} a token)` : "";
    return `${what}, ms a token on the CPU's clock: the GPU's work and hand-offs ${one(p.ms.gpu)} (${pct(s.gpu)}), the CPU's experts ${one(p.ms.cpu)} (${pct(s.cpu)}), reads from the drive ${one(p.ms.ssd)} (${pct(s.ssd)})${picks}${drive}.`;
}

/** The matrix units in words, from the load's lines (`units`) and the start's variables (`env`). */
function units(u, env = {}) {
    if (env.KEYHOLE_MMA === "0") return "off (KEYHOLE_MMA=0)";
    if (u?.on === false) return `off: ${u.why}`;
    return u?.checked ? "on (their own check at the load passed)" : "on";
}

/** The shapes of the card's kernels, from the load's lines (`shapes`): a set the start's variables (`env`) give is said so. */
function shapes(sh, env = {}) {
    const set = (name, own) => (env[name] && env[name] !== "0" ? `set by ${name}` : own ? "the card's own" : "as built");
    return `reading, ${set("KEYHOLE_READ_SHAPES", sh.read)}; writing, ${set("KEYHOLE_STEP_SHAPES", sh.step)}; the VRAM experts, ${env.KEYHOLE_KQ_SHAPE && env.KEYHOLE_KQ_SHAPE !== "0" ? `set by KEYHOLE_KQ_SHAPE${sh.experts ? ` (${sh.experts})` : ""}` : sh.experts ?? "as built"}`;
}

/** The lines: `write` and `read` the two runs' lines read (`detail`), `others` other programs' VRAM before them in bytes
 *  (null where not read), `card` the GPU's bytes, `env` the start's variables, `verdict` the verdict's line. */
export function where({ write = null, read = null, others = null, card = null, env = {}, verdict = "" }) {
    const load = write?.load, out = [];
    out.push(token("Writing", write?.written));
    out.push(token(`Reading a tool's result in pieces of ${read?.prompt?.batch ?? 300}`, read?.prompt));
    if (load?.drive) out.push(`The drive at the load: ${two(load.drive.rate)} GB/s (${two(load.drive.gb)} GB of the file's ${two(load.drive.file)} GB in ${two(load.drive.seconds)} s).`);
    const vram = load?.used != null ? `the engine used ${two(load.used)} GB of a budget of ${two(load.budget)} GB at the load, ${load.vram.toLocaleString("en-US")} experts` : null;
    const theirs = others != null ? `other programs held ${one(others / GB)} GB before the runs` : "other programs' use not read";
    if (vram || others != null) out.push(`The GPU's memory${card ? ` (${Math.round(card / GIB)} GB)` : ""}: ${[vram, theirs].filter(Boolean).join("; ")}.`);
    if (write) out.push(`The matrix units: ${units(write.units, env)}.`);
    if (write?.shapes) out.push(`The kernels' shapes: ${shapes(write.shapes, env)}.`);
    if (verdict) out.push(`As the app reads these: ${verdict}`);
    return out.filter(Boolean);
}
