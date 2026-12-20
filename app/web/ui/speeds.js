// The speeds of the last requests as two graphs over the same requests, oldest on the left: writing the reply, and reading
// the prompt. Two graphs and not two lines on one: a prompt is read some five to ten times faster than a reply is written,
// so one graph of both would need two scales, and where its lines crossed would mean nothing. Each graph's scale runs from
// 0 to a round number over its highest point. The request in flight, once the engine says its speed (the log's "now"
// lines, about twice a second), ends its graph as a dot. The pointer over either graph marks one request in both: a line
// across them, its values in their heads, and a note under them with its context and its tokens. Small in the side bar
// (side.js), large with each graph's scale beside it on the Engine screen (screens/engine.js). The graphs are drawn anew
// many times a second while the engine writes, so where the pointer is is kept here, by the graphs' name, and marked
// again on each new drawing.
import { el, number } from "./dom.js";

const SVG = "http://www.w3.org/2000/svg";
const GRAPHS = [["w", "writing", 1], ["r", "reading", 0]]; // each graph's key in a request's figures, its name, its value's digits

/** The least round number at or over `v`: 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 times a power of ten. */
export function nice(v) {
    if (!(v > 0)) return 1;
    const p = 10 ** Math.floor(Math.log10(v));
    return [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map(f => f * p).find(t => t >= v * (1 - 1e-9));
}

/** The graphs' figures: the finished requests' (`speeds`, each { r, w } in tokens a second, null where a request read or
 *  wrote too few tokens to count, with its `read` and `wrote` tokens and its context `ctx`), with the request in flight
 *  (`live`: { r } or { w }) last; each graph's points by the request's place, its scale's top, its last value and range. */
export function speedFigures(speeds, live) {
    const all = live ? [...speeds, { r: null, w: null, ...live, live: true }] : speeds;
    const graph = key => {
        const points = all.map((e, i) => (e[key] != null && Number.isFinite(e[key]) ? { i, v: e[key], live: !!e.live } : null)).filter(Boolean);
        const values = points.map(p => p.v);
        return { points, top: nice(Math.max(0, ...values)), last: values.at(-1) ?? null, lo: values.length ? Math.min(...values) : null, hi: values.length ? Math.max(...values) : null };
    };
    return { n: all.length, all, w: graph("w"), r: graph("r") };
}

/** In words, for a screen reader: each graph's count and range. */
export function speedWords(f) {
    const one = (g, what) => (g.points.length ? `${what} from ${number(g.lo)} to ${number(g.hi)} tokens a second` : `no ${what} yet`);
    return `The speeds of the last ${f.n} ${f.n === 1 ? "request" : "requests"}: ${one(f.w, "writing")}; ${one(f.r, "reading")}`;
}

const shown = (v, digits) => (v == null || !Number.isFinite(v) ? "–" : digits ? v.toFixed(digits) : number(v));
const put = (parent, tag, attributes) => {
    const node = parent.appendChild(document.createElementNS(SVG, tag));
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    return node;
};

/** What the request marked was, for the note under the graphs. */
function about(f, i) {
    const e = f.all[i];
    if (e.live) return e.r != null ? `Now: reading the prompt at ${number(e.r)} tokens a second` : `Now: writing at ${shown(e.w, 1)} tokens a second`;
    const did = [e.read != null && `read ${number(e.read)} tokens${e.r != null ? ` at ${number(e.r)} tok/s` : ""}`, e.wrote != null && `wrote ${number(e.wrote)}${e.w != null ? ` at ${shown(e.w, 1)} tok/s` : ""}`].filter(Boolean).join(", ");
    return `Request ${i + 1} of ${f.n}${e.ctx ? `, ${number(e.ctx)} tokens of context` : ""}${did ? `: ${did}` : ""}`;
}

/** One graph's drawing, `width` by `height` in its own units (stretched to its box): its line, a dot where it has one
 *  point alone and at the request in flight, and a layer for what the pointer marks. */
function drawing(f, key, width, height) {
    const g = f[key], svg = document.createElementNS(SVG, "svg"), pad = 3;
    for (const [name, value] of Object.entries({ viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: "none", class: "speed-svg", "aria-hidden": "true" })) svg.setAttribute(name, value);
    const x = i => (f.n > 1 ? (width * i) / (f.n - 1) : width / 2), y = v => height - pad - ((height - 2 * pad) * v) / g.top;
    const at = p => `${x(p.i).toFixed(1)},${y(p.v).toFixed(1)}`;
    if (g.points.length > 1) put(svg, "polyline", { points: g.points.map(at).join(" "), class: "line " + key });
    for (const p of g.points.filter(p => p.live || g.points.length === 1)) put(svg, "polyline", { points: `${at(p)} ${at(p)}`, class: "dot " + key }); // a line of no length, with round ends
    return { svg, layer: put(svg, "g", { class: "marked" }), x, y, height };
}

const marks = new Map(); // the graphs' name -> where the pointer is over them, from 0 (the oldest request) to 1 (the newest)

/** Both graphs: `name` tells one pair of graphs from another (the side bar's, the Engine screen's); `big`, the Engine
 *  screen's, with each graph's name, value and scale beside it. The side bar's are lines alone, writing over reading,
 *  named by the colours of the table's keys and its values; a request the pointer marks is told, its speeds with it, in
 *  the note under them. */
export function speedGraphs(f, { name, big = false }) {
    const [width, height] = big ? [600, 84] : [240, 22];
    const parts = GRAPHS.map(([key, word, digits]) => {
        const g = f[key], drawn = drawing(f, key, width, height), value = big ? el("b", { class: "num speed-value" }, shown(g.last, digits)) : null;
        const plot = el("div", { class: "speed-plot" }, drawn.svg), sign = el("i", { class: "key " + key, "aria-hidden": "true" });
        const graph = big
            ? el("div", { class: "speed-graph " + key }, el("div", { class: "speed-head" }, el("span", { class: "speed-name" }, sign, `${word[0].toUpperCase() + word.slice(1)}, tokens a second`), value),
                el("div", { class: "speed-body" }, el("div", { class: "axis num", "aria-hidden": "true" }, g.points.length ? [g.top, g.top / 2, 0].map(v => el("span", {}, number(v))) : []), plot))
            : el("div", { class: "speed-graph " + key }, plot); // named by the keys of the table's rows (`speedTable`)
        return { key, digits, g, drawn, value, graph };
    });
    const note = el("div", { class: "speed-note", hidden: true, "aria-hidden": "true" });
    const box = el("div", { class: "speed-graphs" + (big ? " big" : ""), "data-name": name, role: "group", "aria-label": speedWords(f) }, parts.map(p => p.graph), note);
    box.speeds = { f, parts, note };
    if (marks.has(name)) mark(box, marks.get(name));
    return box;
}

/** Marks in `box` the request nearest `at` (0 to 1 across the graphs), or none: a line across each graph, a dot on its
 *  line, its values in the graphs' heads (the Engine screen's) and the note under them. */
function mark(box, at) {
    const { f, parts, note } = box.speeds ?? {};
    if (!f) return;
    const i = at == null || !f.n ? null : f.n > 1 ? Math.round(at * (f.n - 1)) : 0;
    box.classList.toggle("marking", i != null);
    for (const p of parts) {
        const v = i == null ? p.g.last : f.all[i][p.key];
        if (p.value) p.value.textContent = shown(v, p.digits);
        p.drawn.layer.replaceChildren();
        if (i == null) continue;
        const x = p.drawn.x(i).toFixed(1);
        put(p.drawn.layer, "line", { x1: x, y1: 0, x2: x, y2: p.drawn.height, class: "guide" });
        if (v != null && Number.isFinite(v)) put(p.drawn.layer, "polyline", { points: `${x},${p.drawn.y(v).toFixed(1)} ${x},${p.drawn.y(v).toFixed(1)}`, class: "hit " + p.key });
    }
    note.hidden = i == null;
    note.textContent = i == null ? "" : about(f, i);
}

/** Where the pointer is: over a graph, its request is marked in both graphs of the pair; anywhere else, or out of the
 *  window, nothing is. Heard on the window, since the graphs are drawn anew under a pointer that has not moved. */
function unmark(except = "") {
    for (const name of [...marks.keys()].filter(n => n !== except)) {
        marks.delete(name);
        for (const box of document.querySelectorAll(".speed-graphs")) if (box.dataset.name === name) mark(box, null);
    }
}
if (typeof addEventListener === "function") {
    addEventListener("pointermove", e => {
        const plot = e.target instanceof Element ? e.target.closest(".speed-plot") : null, box = plot?.closest(".speed-graphs");
        unmark(box?.dataset.name);
        if (!box) return;
        const r = plot.getBoundingClientRect();
        if (!r.width) return;
        const at = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
        marks.set(box.dataset.name, at);
        mark(box, at);
    }, { passive: true });
    addEventListener("pointerout", e => { if (!e.relatedTarget) unmark(); }, { passive: true }); // the pointer left the window
}

/** The speeds in a table: writing (decode) and reading the prompt (prefill) on top, each with its graph's key, then
 *  writing's three kinds, thinking, text and tool calls; each the last request's, the session's and the best request's,
 *  in tokens a second. A request counts in a row from 16 tokens written of that kind, or 64 read, as in the graphs. From
 *  `c`, the log's counts (host/status.mjs); the kinds come from the engine's line "written by kind", which an engine
 *  before it does not write. `now` is what the engine does this second: "read", "write", or the kind being written
 *  ("think", "text", "tool"; known where the app's chat is the client). One row is lit, the kind where it is known;
 *  the key of the sum it is part of breathes. */
export function speedTable(c, now = null) {
    const k = c.kinds ?? {}, of = i => [k.last?.[i], k.session?.[i], k.best?.[i]];
    const rows = [
        ["write", "sum", "w", "Writing", "Writing (decode): every token the model writes", [c.lastWrite, c.session, c.peakWrite], 1],
        ["read", "sum read", "r", "Reading", "Reading (prefill): the prompt's new tokens, read before the first one is written", [c.lastRead, c.read, c.peakRead], 0],
        ["think", "part first", "", "Thinking", "Thinking: the tokens inside the think block", of(0), 1],
        ["text", "part", "", "Text", "Text: the message you read, its words and any code written in it", of(1), 1],
        ["tool", "part", "", "Tool calls", "Tool calls: the code written to files (Write, Edit) and the commands", of(2), 1],
    ];
    const live = key => key === now || (key === "write" && ["think", "text", "tool"].includes(now));
    return el("table", { class: "speed-table", "aria-label": "Writing and reading, in tokens a second" },
        el("thead", {}, el("tr", {}, el("td"), ["last", "session", "best"].map(w => el("th", { scope: "col" }, w)))),
        el("tbody", {}, rows.map(([key, kind, sign, name, title, values, digits]) => el("tr", { class: [...kind.split(" ").map(w => "speed-" + w), key === now && "lit", live(key) && "live"].filter(Boolean).join(" "), title, "aria-current": key === now ? "true" : null },
            el("th", { scope: "row" }, sign && el("i", { class: "key " + sign, "aria-hidden": "true" }), name),
            values.map(v => el("td", { class: "num" + (v == null ? " none" : "") }, shown(v ?? null, digits)))))));
}
