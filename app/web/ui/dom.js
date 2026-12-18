// The page's means of making itself: elements from properties and children, the few drawings (the mark and the
// signs on the controls), and the small ways numbers, paths and invisible characters are written. What the model
// wrote, every command and every path goes on the page as text nodes, never as HTML.
import { visible } from "../text.js";

/** An element: its properties (class, on-events, the node's own properties, attributes), then its children. */
export function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
        if (value == null || value === false) continue;
        if (key === "class") node.className = value;
        else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
        else if (key in node && key !== "list") node[key] = value;
        else node.setAttribute(key, value === true ? "" : value);
    }
    node.append(...kids(children));
    return node;
}
/** Children as they are given: nested lists, with nothing where a condition did not hold. */
export const kids = children => children.flat(4).filter(child => child != null && child !== false && child !== "" && child !== 0);
export const fill = (node, ...children) => node.replaceChildren(...kids(children));

export const number = n => Math.round(n).toLocaleString("en-US");
export const base = p => String(p).replace(/[\\/]+$/, "").split(/[\\/]/).pop();
export const clock = ms => {
    const s = Math.max(0, Math.floor(ms / 1000)), two = n => String(n).padStart(2, "0");
    return s < 60 ? `${s}s` : s < 3600 ? `${Math.floor(s / 60)}m ${two(s % 60)}s` : `${Math.floor(s / 3600)}h ${two(Math.floor(s / 60) % 60)}m`;
};
/** A text exactly as it is, with what cannot be seen shown: a command, a path, an address. */
export const exact = text => visible(String(text ?? "")).map(part => (typeof part === "string" ? part : el("span", { class: "odd", title: "a character that cannot be seen" }, part.odd)));
/** Code with what cannot be seen shown, as `exact` shows it, while each such character stays in the page, drawn as
 *  nothing and isolated from the text around it (styles/chat.css, .odd-char): what is copied from the page, or previewed,
 *  is the code as it is, and a mark that turns the direction of writing turns nothing around it. */
export const marked = text => visible(String(text ?? "")).map(part => (typeof part === "string" ? part
    : el("span", { class: "odd odd-char", "data-odd": part.odd, title: `${part.odd}, a character that cannot be seen` }, String.fromCodePoint(parseInt(part.odd.slice(2), 16)))));

/** An SVG drawing of these shapes, each [tag, attributes]. */
export function drawing(box, size, shapes, cls = "") {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    for (const [name, value] of Object.entries({ viewBox: `0 0 ${box} ${box}`, width: size, height: size, "aria-hidden": "true", class: cls })) if (value) svg.setAttribute(name, value);
    for (const [tag, attributes] of shapes) {
        const shape = svg.appendChild(document.createElementNS("http://www.w3.org/2000/svg", tag));
        for (const [name, value] of Object.entries(attributes)) shape.setAttribute(name, value);
    }
    return svg;
}
/** The mark: light through a keyhole. */
export const mark = size => drawing(64, size, [["rect", { class: "plate", x: 3, y: 3, width: 58, height: 58, rx: 15 }], ["path", { class: "light", d: "M32 14a10 10 0 0 0-5.4 18.4L23 49h18l-3.6-16.6A10 10 0 0 0 32 14z" }]], "mark");

// The signs on the controls, drawn on a box of 24 with strokes.
export const SIGNS = {
    keyhole: "M12 4a5 5 0 1 0 0 10 5 5 0 0 0 0-10zM10 13.5 8.5 21h7L14 13.5",
    plus: "M12 5v14M5 12h14",
    search: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20 20l-3.5-3.5",
    folder: "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z",
    models: "M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3zM4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3",
    terminal: "m5 8 4 4-4 4M12 16h7",
    // A gear of six teeth round its hole: with thin rays in place of teeth it read as a sun at the folded bar's 18 pixels.
    settings: "M10.2 5.2L10.4 2.1A10 10 0 0 1 13.6 2.1L13.8 5.2A7 7 0 0 1 16.9 7.1L19.8 5.7A10 10 0 0 1 21.3 8.4L18.8 10.2A7 7 0 0 1 18.8 13.8L21.3 15.6A10 10 0 0 1 19.8 18.3L16.9 16.9A7 7 0 0 1 13.8 18.8L13.6 21.9A10 10 0 0 1 10.4 21.9L10.2 18.8A7 7 0 0 1 7.1 16.9L4.2 18.3A10 10 0 0 1 2.7 15.6L5.2 13.8A7 7 0 0 1 5.2 10.2L2.7 8.4A10 10 0 0 1 4.2 5.7L7.1 7.1A7 7 0 0 1 10.2 5.2ZM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
    engine: "M7 7h10v10H7zM10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4",
    chat: "M5 5h14a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1h-7l-5 4v-4H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1z",
    attach: "m21 11-8.6 8.6a5 5 0 0 1-7-7L14 4a3.3 3.3 0 0 1 4.7 4.7l-8.6 8.6a1.7 1.7 0 0 1-2.4-2.4L15.6 7",
    send: "M12 19V5M5 12l7-7 7 7",
    stop: "M7 7h10v10H7z",
    down: "M6 9l6 6 6-6",
    close: "M6 6l12 12M18 6 6 18",
    minus: "M5 12h14",
    left: "M15 5l-7 7 7 7",
    right: "M9 5l7 7-7 7",
    fit: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5",
    copy: "M9 9h10v10H9zM5 15V5h10",
    save: "M12 4v11M7 10l5 5 5-5M5 20h14",
    rail: "M4 5h16v14H4zM9 5v14",
    side: "M4 5h16v14H4zM15 5v14",
    check: "m5 12 5 5 9-10",
    drive: "M3 12h18M5 12l2-6h10l2 6v6H5zM16 15h.01",
    // The preview pane's and the Files list's.
    file: "M7 3h7l5 5v13H7zM14 3v5h5",
    code: "m8 8-4 4 4 4M16 8l4 4-4 4",
    changes: "M12 4v8M8 8h8M8 18h8",
    undo: "M9 14 4 9l5-5M4 9h10a6 6 0 0 1 0 12h-3",
    reveal: "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2zM12 10v6M9 13l3 3 3-3",
    eye: "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
    desktop: "M3 4h18v12H3zM9 20h6M12 16v4",
    tablet: "M5 3h14v18H5zM11 18h2",
    phone: "M7 3h10v18H7zM11 18h2",
    reload: "M20 12a8 8 0 1 1-2.3-5.6M20 4v5h-5",
    external: "M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5",
    lock: "M5 11h14v9H5zM8 11V8a4 4 0 0 1 8 0v3",
    server: "M4 4h16v7H4zM4 13h16v7H4zM8 7.5h.01M8 16.5h.01",
};
export const sign = (name, size = 16) => drawing(24, size, [["path", { d: SIGNS[name] }]], "sign");
