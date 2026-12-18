// What a setting does, as the Settings screen shows it under the setting's name: its first sentence whole, and the rest
// (the flags, the numbers, the details) behind "more", which a click or the keyboard opens and closes. A row opened stays
// open across the screen's drawings. The filter's words are marked in both parts, and the rest opens by itself where a
// word was found only there (screens/settings-find.js).
import { el } from "../ui/dom.js";

const opened = new Set(); // the settings, by their keys, whose "more" is open

/** A text's first sentence, and the rest. A sentence ends at a full stop, a question or an exclamation mark that a space
 *  and a capital, a digit or an opening bracket follow: "0.6 GB" or "Qwen3.8-Flash-Next" end none. */
export function firstSentence(text) {
    const end = /[.!?]\)?\s+(?=[A-Z0-9("])/.exec(text);
    return end ? [text.slice(0, end.index + end[0].trimEnd().length), text.slice(end.index + end[0].length)] : [text, ""];
}

/** What the setting `key` does: the paragraph (its id the field's description), then "more" where there is a rest. */
export function aboutLines(key, text) {
    const [first, rest] = firstSentence(text), id = "says-" + key;
    const says = el("p", { class: "setting-says", id }, el("span", { class: "says-first", "data-text": first }, first),
        rest && [" ", el("span", { class: "says-rest", "data-text": rest }, rest)]);
    if (!rest) return el("div", { class: "setting-about" }, says);
    const open = opened.has(key);
    const box = el("div", { class: "setting-about" + (open ? " open" : "") }, says);
    // Opened and closed in place: nothing else on the screen changes, and the button keeps the focus.
    const more = el("button", { type: "button", class: "link more", "data-name": "more-" + key, "aria-controls": id, "aria-expanded": String(open),
        onclick: () => {
            const now = !opened.has(key);
            now ? opened.add(key) : opened.delete(key);
            box.classList.toggle("open", now);
            more.setAttribute("aria-expanded", String(now));
            more.textContent = now ? "less" : "more";
        } }, open ? "less" : "more");
    box.append(" ", more);
    return box;
}
