// When something was said, faint and small: the time of a message the person sent, and under the end of a turn its time,
// how long it took, how many tokens its replies wrote and how fast. Local time as the system writes it (24-hour unless the system
// uses 12-hour); the whole date and time on hover. A conversation saved before the app kept times shows none.
import { el, number } from "./dom.js";

const SHORT = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });
const WHOLE = new Intl.DateTimeFormat(undefined, { dateStyle: "full", timeStyle: "medium" });

/** A time as a <time> element: hours and minutes, the whole date and time on hover (`more` added to it). */
export function stamp(ms, more = "") {
    const when = new Date(ms);
    return el("time", { class: "stamp", dateTime: when.toISOString(), title: WHOLE.format(when) + more }, SHORT.format(when));
}

const seconds = ms => (ms < 60000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.floor(ms / 60000)} min ${Math.round((ms % 60000) / 1000)} s`);
/** A turn's speed of writing, in tokens a second, as the status line writes it; "" where it wrote nothing. */
const speed = (written, wrote) => {
    if (!written || !wrote) return "";
    const rate = written / (wrote / 1000);
    return `${rate >= 100 ? Math.round(rate) : rate.toFixed(1)} tok/s`;
};

/** The line under a turn's last item: `03:12 · 12.4 s · 1,930 tokens · 180 tok/s`, from the turn's end as the host kept it,
 *  and `copy`, the button that copies the turn's replies, where they wrote anything. */
export function ended({ at, took, written, wrote }, copy) {
    const how = [took != null && seconds(took), written > 0 && `${number(written)} tokens`, speed(written, wrote)].filter(Boolean);
    const said = written ? `; ${number(written)} tokens written${wrote ? ` in ${seconds(wrote)}` : ""}` : "";
    return el("div", { class: "turn-end" }, stamp(at, said), how.map(part => [el("span", { class: "dot", "aria-hidden": "true" }, "·"), el("span", {}, part)]), copy);
}
