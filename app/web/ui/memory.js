// The engine's memory and this PC's parts, as the side bar (ui/side.js) and the Engine screen (screens/engine.js) draw
// them, from facts.js's `memory` and `pcParts`: VRAM and RAM, each its figure over a bar of the engine's part and the
// other programs' on the scale of the whole (what is left of the bar is free), what each part is, and a line on the
// experts it holds; and the parts, a line each. GB here are Windows' (2^30 bytes), as Task Manager shows them.
import { el, number } from "./dom.js";

const gb = x => x.toFixed(1);
const key = (cls, words) => el("span", {}, el("i", { class: "key " + cls, "aria-hidden": "true" }), words);

/** A memory's whole (the card's, this PC's; without the card's size, the engine's budget), its free part where
 *  Windows counted the other programs', and the engine's, the other programs' and the free part in words. */
function split(part) {
    const whole = part.total ?? part.budget, free = part.others != null && part.total ? Math.max(0, part.total - part.engine - part.others) : null;
    const said = [`the engine ${gb(part.engine)} GB`, part.others != null && `other programs ${gb(part.others)} GB`, free != null && `${gb(free)} GB free`].filter(Boolean).join(", ");
    return { whole, free, said };
}

/** A memory's bar: the engine's part and the other programs' on the scale of the whole; what is left of it is free. */
function memBar(name, part) {
    const { whole, said } = split(part), share = x => `${Math.max(0, Math.min(100, (100 * x) / whole)).toFixed(2)}%`;
    return el("div", { class: "bar mem-bar", role: "img", "aria-label": `${name}: ${said} of ${gb(whole)} GB` },
        el("i", { class: "engine", style: `width: ${share(part.engine)}` }), part.others != null && el("i", { class: "others", style: `width: ${share(part.others)}` }));
}

/** One memory's row: its name and the engine's part of the whole; the bar; the engine's, the other programs' and the
 *  free part in words, where Windows counted them; and the line `under` it. */
function row(name, part, under) {
    const { whole, free } = split(part);
    return el("div", { class: "mem" },
        el("div", { class: "mem-head" }, el("b", {}, name), el("span", {}, el("b", { class: "num" }, gb(part.engine)), whole ? ` of ${gb(whole)} GB` : " GB")),
        whole && memBar(name, part),
        part.others != null && el("div", { class: "legend" }, key("engine", `engine ${gb(part.engine)}`), key("others", `others ${gb(part.others)}`), free != null && el("span", { class: "faint" }, `${gb(free)} free`)),
        under && el("div", { class: "mem-under" }, under));
}

/** VRAM's and RAM's rows from `m` (facts.js, `memory`); `wide` on the Engine screen, which has the room to say more. */
export function memoryRows(m, wide = false) {
    const e = m.experts, v = m.vram, r = m.ram;
    const vramWords = e ? [`${number(e.vram)} experts`, e.stay != null && `${number(e.stay)} once the context is full`, wide && v?.positions && `the keys of ${number(v.positions)} positions${v.kv16 ? " in 16 bits" : ""}`].filter(Boolean).join(", ")
        : "loading…";
    const ramWords = e ? [el("span", { class: e.locked ? "" : "bad" }, `${number(e.ram)} experts${e.locked ? ", locked" : ", not locked: Windows may page them out"}`),
        e.drive > 0 ? `; ${number(e.drive)} on the drive` : wide ? `; none on the drive (room for ${number(e.room)})` : "; none on the drive"] : "loading…";
    const alone = (name, words) => el("div", { class: "mem" }, el("div", { class: "mem-head" }, el("b", {}, name)), el("div", { class: "mem-under" }, words));
    return [v ? row("VRAM", v, vramWords) : e && alone("VRAM", vramWords), r ? row("RAM", r, ramWords) : e && alone("RAM", ramWords)];
}

/** Where the figures come from, in a few words: Windows' counts (twice a second), or what the engine said when it loaded. */
export const memorySource = m => (m.vram?.live ? "Windows' counts" : m.ram?.live ? "RAM: Windows' counts" : "as the engine loaded");

/** This PC's parts (facts.js, `pcParts`), a line each. */
export const partsList = rows => el("dl", { class: "parts" }, rows.map(p => el("div", { class: p.bad ? "bad" : "" }, el("dt", {}, p.name), el("dd", {}, p.text))));

const SVG = "http://www.w3.org/2000/svg";
/** A load's last minute as a graph the width of its box: `span` samples (app.mjs: two a second), the newest at the
 *  right, on a scale from 0 to `top`, over a faint line at 0 that the minute fills from the right. It takes no clicks,
 *  and the pointer marks nothing on it. */
function plot(key, series, top, span) {
    const svg = document.createElementNS(SVG, "svg"), [w, h, pad] = [240, 20, 2], points = series.map((v, i) => [i, v]).filter(([, v]) => v != null);
    for (const [a, v] of Object.entries({ viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: "none", class: "speed-svg", "aria-hidden": "true" })) svg.setAttribute(a, v);
    const most = Math.max(span ?? 0, series.length, 2), x = i => (w * (most - series.length + i)) / (most - 1), y = v => h - pad - ((h - 2 * pad) * Math.min(v, top)) / top;
    const line = (points, cls) => {
        const node = svg.appendChild(document.createElementNS(SVG, "polyline"));
        node.setAttribute("points", points);
        node.setAttribute("class", cls);
    };
    line(`0,${h - pad} ${w},${h - pad}`, "base");
    if (points.length > 1) line(points.map(([i, v]) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" "), "line " + key);
    return el("div", { class: "load-plot" }, svg);
}

/** A load's row, as a memory's: its name and its figure now on one line, then the last minute's graph under them. */
function loadRow(key, name, series, top, said, title, span) {
    const now = series.at(-1), figure = now == null ? "–" : said(now);
    return el("div", { class: "mem load " + key, title, role: "img", "aria-label": `${name}: ${now == null ? "not counted" : figure}` },
        el("div", { class: "mem-head" }, el("b", {}, name), el("span", {}, el("b", { class: "num" }, figure))), plot(key, series, top, span));
}
const rate = bytes => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB/s` : `${Math.round(bytes / 1e6)} MB/s`);

/** The hardware as the panels show it, by part: the GPU's load over its memory (VRAM), the CPU's over RAM, then the
 *  drives' reads (app.mjs's twice a second, `hw`); without the loads, VRAM and RAM alone (`memoryRows`). */
export function hardwareRows(m, hw, wide = false) {
    const [vram, ram] = m ? memoryRows(m, wide) : [null, null];
    if (!hw) return [vram, ram];
    const top = Math.max(0.1e9, ...hw.drive.filter(v => v != null)), part = (...rows) => el("div", { class: "hw-part" }, rows);
    return [part(loadRow("gpu", "GPU", hw.gpu, 100, v => `${Math.round(v)}%`, "The GPU's load by the engine, as Task Manager counts it: its busiest part", hw.points), vram),
        part(loadRow("cpu", "CPU", hw.cpu, 100, v => `${Math.round(v)}%`, "The CPU's load, all programs: the engine computes the experts RAM holds on it", hw.points), ram),
        part(loadRow("drive", "Drive", hw.drive, top, rate, "The drives' reads, all programs: the engine reads there the experts neither VRAM nor RAM holds", hw.points))];
}

/** The side bar's hardware, compact: the GPU with VRAM and the CPU with RAM side by side, each its load now and the last
 *  minute's (where Windows counts them, `hw`), its memory on a bar (the engine's part solid, the other programs' faint)
 *  and the experts it holds, the words of every figure in its hover text; then the drives' reads on a line. Without
 *  the loads, a tile is its memory alone. The Engine screen keeps the rows (`hardwareRows`). */
export function hardwareTiles(m, hw) {
    const e = m?.experts, v = m?.vram, r = m?.ram;
    const said = (name, part) => part && `${name}: ${split(part).said}${split(part).whole ? ` of ${gb(split(part).whole)} GB` : ""}`;
    const tile = (cls, name, series, memName, part, under, words) => {
        const whole = part && split(part).whole;
        const figure = part && el("span", {}, el("b", { class: "num" }, gb(part.engine)), whole ? ` / ${gb(whole)} GB` : " GB");
        return el("div", { class: "tile " + cls, title: words.filter(Boolean).join("\n") },
            series ? el("div", { class: "tile-head" }, el("b", {}, name), el("b", { class: "num" }, series.at(-1) == null ? "–" : `${Math.round(series.at(-1))}%`))
                : el("div", { class: "tile-head" }, el("b", {}, memName), figure),
            series && plot(cls, series, 100, hw.points),
            series && part && el("div", { class: "tile-mem" }, el("span", {}, memName), figure),
            whole && memBar(memName, part),
            under && el("div", { class: "tile-under" }, under));
    };
    const vramUnder = e ? `${number(e.vram)} experts` : m && "loading…";
    const ramUnder = e ? [el("span", { class: e.locked ? "" : "bad" }, `${number(e.ram)} experts${e.locked ? "" : ", not locked"}`), e.drive > 0 && `; ${number(e.drive)} on the drive`] : m && "loading…";
    const gpu = [hw && "The GPU's load by the engine, as Task Manager counts it: its busiest part", said("VRAM", v),
        e && `${number(e.vram)} experts in VRAM${e.stay != null ? `, ${number(e.stay)} once the context is full` : ""}`, v?.positions && `The keys and values of ${number(v.positions)} positions${v.kv16 ? ", in 16 bits" : ""}`];
    const cpu = [hw && "The CPU's load, all programs: the engine computes the experts RAM holds on it", said("RAM", r),
        e && `${number(e.ram)} experts in RAM, ${e.locked ? "locked: Windows keeps them there" : "not locked: Windows may page them out"}`, e && (e.drive > 0 ? `${number(e.drive)} on the drive` : `None on the drive (room for ${number(e.room)})`)];
    const tiles = el("div", { class: "tiles" }, tile("gpu", "GPU", hw?.gpu, "VRAM", v, vramUnder, gpu), tile("cpu", "CPU", hw?.cpu, "RAM", r, ramUnder, cpu));
    if (!hw) return [tiles];
    const top = Math.max(0.1e9, ...hw.drive.filter(x => x != null)), now = hw.drive.at(-1);
    return [tiles, el("div", { class: "hw-line drive", title: "The drives' reads, all programs: the engine reads there the experts neither VRAM nor RAM holds" },
        el("b", {}, "Drive"), el("span", { class: "num" }, now == null ? "–" : rate(now)), plot("drive", hw.drive, top, hw.points))];
}
