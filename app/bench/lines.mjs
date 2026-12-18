// What a run of "Measure this PC" says beyond its headline numbers (app/bench.mjs, `parse`), read from the lines the
// engine's `run` prints in every run, with no switch of its own (engine/src/qwen4/commands.rs `report`, open.rs,
// store.rs, gpu.rs): the load (VRAM, RAM, the drive), each part's split of a token's time on the CPU's clock and where its
// experts' picks were served from, the kernels' shapes the card took, and its matrix units. KEYHOLE_TIMES would say more
// (the GPU's own clock), but it costs a read 1.6 to 2.4% on the reference PC, so the measured runs go without it.
import { loadOf } from "../engine/load.mjs";

const PART = { prompt: /^prompt, in batches of up to (\d+): (\d+) tokens in ([\d.]+) s = ([\d.]+) tok\/s/, written: /^written: (\d+) tokens in ([\d.]+) s = ([\d.]+) tok\/s/ };

/** The lines under a part's own (`prompt, in batches ...` or `written: N tokens ...`), as `report` prints them: the share
 *  of the experts' picks VRAM, RAM and the drive served (%), a token's ms on the CPU's clock (`gpu`: the GPU's work and the
 *  hand-offs, the CPU waiting for it; `cpu`: the CPU's own experts; `ssd`: reads of experts from the drive), the picks a
 *  token read from the drive (`drive`), and the experts moved into VRAM. Null where the part's line is not there. */
function part(lines, head) {
    const at = lines.findIndex(line => head.test(line));
    if (at < 0) return null;
    const m = head.exec(lines[at]), written = head === PART.written;
    const out = { tokens: +m[written ? 1 : 2], rate: +m[written ? 3 : 4], ...(!written && { batch: +m[1] }), reads: null, ms: null, drive: null, moved: 0 };
    for (const line of lines.slice(at + 1, at + 8)) {
        if (!line.startsWith("  ")) break;
        let r;
        if ((r = /^\s+expert reads: VRAM ([\d.]+)%, RAM ([\d.]+)%, SSD ([\d.]+)%/.exec(line))) out.reads = { vram: +r[1], ram: +r[2], ssd: +r[3] };
        else if ((r = /^\s+ms per token: GPU and hand-offs ([\d.]+), SSD ([\d.]+), CPU experts ([\d.]+)/.exec(line))) out.ms = { gpu: +r[1], ssd: +r[2], cpu: +r[3] };
        else if ((r = /^\s+per token: ([\d.]+) picks of experts read from the SSD/.exec(line))) out.drive = +r[1];
        else if ((r = /^\s+(\d+) experts moved into VRAM/.exec(line))) out.moved = +r[1];
    }
    return out;
}

/** The matrix units, as the load says them on its errors' stream (gpu.rs, mma.rs): `on` true where their own check at the
 *  load passed (units other than AMD's are taken only then), false where a line says they are off, with its words (`why`);
 *  null where no line speaks of them: taken without a check (AMD's), or a load before the engine said why they are not. */
export function unitsOf(lines) {
    for (const line of lines) {
        let m;
        if ((m = /^the matrix units' own check: (.+): they stay off$/.exec(line))) return { on: false, why: `their own check at the load: ${m[1]}` };
        if ((m = /^the matrix units (?:stay off|are not taken): (.+)$/.exec(line))) return { on: false, why: m[1] };
        if ((m = /^the matrix units' probe was refused by the driver: (.+)$/.exec(line))) return { on: false, why: `the driver refused their probe: ${m[1]}` };
        if (/^the GPU is opened as wgpu opens it/.test(line)) return { on: false, why: "the GPU was opened as wgpu opens it, without them" };
    }
    return lines.some(line => /^the matrix units' own check: \d+ kinds of product, every output the CPU's/.test(line)) ? { on: true, checked: true } : { on: null };
}

/** The kernels' shapes the load took (open.rs): a read's and a written token's, each the card's own set where its line is
 *  there (`own`) and as built where it is not; the VRAM experts' as the line says them ("gate and up in IQ4_XS 32x1g32,
 *  down in Q4_K 16x2"), or "fewer threads a row", or null (as built). */
export function shapesOf(lines) {
    const find = rule => lines.map(line => rule.exec(line)).find(Boolean);
    const experts = find(/^\s+the VRAM experts' kernels of this card's own shape \([^)]*\): (.+)$/);
    return { read: !!find(/^\s+a read's kernels that compute several rows from each fetch of the input/), step: !!find(/^\s+a written token's kernels in shapes of their own/),
        experts: experts ? experts[1] : find(/^\s+the VRAM experts' kernels with fewer threads a row/) ? "fewer threads a row" : null };
}

/** Everything above of one run's output `text` (its standard output, then its errors'): { load, prompt, written, shapes,
 *  units }; each null where its lines are not there. */
export function detail(text) {
    const lines = String(text).split(/\r?\n/);
    return { load: loadOf(lines), prompt: part(lines, PART.prompt), written: part(lines, PART.written), shapes: shapesOf(lines), units: unitsOf(lines) };
}

/** A part's split of a token's time (`ms`) as shares of their sum: { gpu, cpu, ssd, total }, or null. */
export function split(ms) {
    const total = ms ? ms.gpu + ms.cpu + ms.ssd : 0;
    return total > 0 ? { gpu: ms.gpu / total, cpu: ms.cpu / total, ssd: ms.ssd / total, total } : null;
}
