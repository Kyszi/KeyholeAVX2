// A part of the page that is drawn again whole many times a second while the engine works (the app's screens, the side
// bar's Engine tab) loses what the person is doing in it at each drawing: the text they select (its nodes are replaced)
// and a scroll still moving (the drawing puts the scroll back where it was, which pulls against the wheel). So such a
// drawing waits while the person uses the part: scrolls it or anything in it (until QUIET ms after the last scroll), holds the mouse down
// in it, or has text selected in it. Then what is newest is drawn, once.
const QUIET = 300; // ms after a part's last scroll
const LONGEST = 10000; // ms a press holds the drawing at most: a release outside the window is not always told
const scrolled = new WeakMap(), waiting = new WeakMap(), drawnAt = new WeakMap();
const OWN = 120; // ms after a drawing in which a scroll is the drawing's own, putting a part's scroll back (screens/parts.js)
let pressed = null, pressedAt = 0;
document.addEventListener("pointerdown", e => { [pressed, pressedAt] = [e.target, performance.now()]; }, true);
for (const name of ["pointerup", "pointercancel", "dragend"]) document.addEventListener(name, () => { pressed = null; }, true);
window.addEventListener("blur", () => { pressed = null; });

const selected = part => {
    const s = document.getSelection();
    return !!s && !s.isCollapsed && s.rangeCount > 0 && part.contains(s.getRangeAt(0).commonAncestorContainer);
};

/** Whether the person is using `part`: scrolling it, pressing in it, or with text selected in it. */
function busy(part) {
    if (!scrolled.has(part)) {
        scrolled.set(part, -Infinity);
        // In the capture phase: a scroll of anything inside the part (a block of code with a scroll of its own) counts too.
        part.addEventListener("scroll", () => { if (performance.now() - (drawnAt.get(part) ?? -Infinity) > OWN) scrolled.set(part, performance.now()); }, { passive: true, capture: true });
    }
    const now = performance.now();
    return now - scrolled.get(part) < QUIET || (!!pressed && now - pressedAt < LONGEST && part.contains(pressed)) || selected(part);
}

/** `part` was drawn just now: the scrolls its drawing puts back are not the person's (`OWN`). */
export const drew = part => drawnAt.set(part, performance.now());

/** Draws with `draw` now, or once the person no longer uses `part`, with the newest drawing asked for meanwhile. */
export function whenFree(part, draw) {
    if (!busy(part)) {
        waiting.delete(part);
        return draw();
    }
    const asked = waiting.has(part);
    waiting.set(part, draw);
    if (asked) return;
    const again = () => {
        const newest = waiting.get(part);
        if (!newest) return;
        if (busy(part)) return setTimeout(again, 150);
        waiting.delete(part);
        newest();
    };
    setTimeout(again, 150);
}
