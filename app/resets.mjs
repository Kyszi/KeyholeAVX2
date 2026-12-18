// The GPU's resets, as Windows itself records them, so that a reset can be matched to what the engine was doing. When
// a GPU stops answering for longer than the display driver's limit (2 s unless the PC sets another), Windows resets
// it, and every program on it loses its device: the engine ends. Windows says so in one of two places, both readable
// without admin rights through wevtutil:
//
//   the System log: the provider Display, event 4101, "Display driver ... stopped responding and has successfully
//   recovered"; on the PC these lines were written on, Windows 11 wrote none for its resets,
//   the Application log: Windows Error Reporting's event 1001 for a LiveKernelEvent with code 141 (a GPU engine timed
//   out) or 117 (the display driver timed out), with a dump named by the local minute it was taken
//   (WATCHDOG-YYYYMMDD-HHMM.dmp). Its first event comes as the reset happens; the same report is sent again later
//   (at the next start of Windows, and on), each time with a new event of its own.
//
// The app looks at each start of the engine, for the time since its last look, and when an engine ends without being
// asked to. Each reset is told once: the last look's time and the reports already told are kept in a file beside the
// settings. The first look of all only sets that time. Nothing that cannot be read is said.
import { execFile } from "node:child_process";
import fs from "node:fs";

/** What a LiveKernelEvent's code says, for the codes of a GPU's reset. */
const CODES = { 141: "a GPU engine stopped answering", 117: "the display driver stopped answering" };
/** The queries: a log, and an XPath over its events from a time on (an ISO time made here, never a person's text). */
const QUERIES = [
    ["System", since => `*[System[Provider[@Name='Display'] and EventID=4101 and TimeCreated[@SystemTime>='${since}']]]`],
    ["Application", since => `*[System[Provider[@Name='Windows Error Reporting'] and EventID=1001 and TimeCreated[@SystemTime>='${since}']] and EventData[Data[@Name='EventName']='LiveKernelEvent']]`],
];

/** A log's events that match `query`, as wevtutil writes them in XML; "" where it cannot be read (no Windows, no
 *  rights, a log that is not there) or takes more than 5 s. Fixed arguments, no shell. */
export function wevtutil(log, query) {
    if (process.platform !== "win32") return Promise.resolve("");
    return new Promise(resolve => execFile("wevtutil", ["qe", log, "/q:" + query, "/f:xml"], { windowsHide: true, timeout: 5000, maxBuffer: 1 << 24 },
        (error, out) => resolve(error ? "" : out)));
}

/** A time as this PC's clock shows it: 2026-12-04 19:03:15. */
export const local = ms => {
    const d = new Date(ms), two = n => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;
};
/** The engine's log's line for a reset. */
export const lineOf = r => `app: Windows reset the GPU at ${local(r.at)}: ${r.words} (${r.how})`;

/** The resets in wevtutil's XML, oldest first: each with `at` (ms), `words`, `how` (the event's kind) and `ids` (its
 *  reports, or its record in the System log). A report sent again is one reset, at its first event; one whose dump is
 *  more than 2 minutes older than every event of it read here happened at its dump's minute. A 4101 and a report
 *  within a minute of each other are one reset. */
export function parse(xml) {
    const byId = new Map();
    for (const event of String(xml).split("</Event>")) {
        const at = Date.parse(/<TimeCreated SystemTime=['"]([^'"]+)['"]/.exec(event)?.[1] ?? "");
        if (!Number.isFinite(at)) continue;
        const provider = /<Provider Name=['"]([^'"]*)['"]/.exec(event)?.[1], id = /<EventID[^>]*>(\d+)</.exec(event)?.[1], record = /<EventRecordID>(\d+)</.exec(event)?.[1];
        const data = Object.fromEntries([...event.matchAll(/<Data Name=['"]([^'"]*)['"]>([^<]*)<\/Data>/g)].map(m => [m[1], m[2]]));
        let reset = null;
        if (provider === "Display" && id === "4101") reset = { id: `System ${record}`, at, made: at, words: "the display driver stopped answering and was recovered", how: "Display 4101" };
        else if (provider === "Windows Error Reporting" && id === "1001" && data.EventName === "LiveKernelEvent" && CODES[data.P1]) {
            const dump = /\\\w+-(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)\.dmp/.exec(data.AttachedFiles ?? "");
            reset = { id: data.ReportId || `Application ${record}`, at, made: dump ? new Date(+dump[1], dump[2] - 1, +dump[3], +dump[4], +dump[5]).getTime() : at, words: CODES[data.P1], how: `LiveKernelEvent ${data.P1}` };
        }
        if (reset && !(byId.get(reset.id)?.at <= reset.at)) byId.set(reset.id, reset);
    }
    const out = [];
    for (const r of [...byId.values()].map(r => ({ ...r, at: r.at - r.made > 120000 ? r.made : r.at })).sort((a, b) => a.at - b.at)) {
        const last = out.at(-1);
        if (last && r.at - last.at < 60000 && last.how.startsWith("Display") !== r.how.startsWith("Display")) Object.assign(last, { how: `${last.how}; ${r.how}`, ids: [...last.ids, r.id] });
        else out.push({ at: r.at, words: r.words, how: r.how, ids: [r.id] });
    }
    return out;
}

/** The looks of one app at Windows' logs. `file` keeps the last look's time and the reports told; `read` is wevtutil
 *  (the checks give their own). `look()` gives the resets since the last look that were not told yet, each with its
 *  line, and `since` (the last look's time, null at the first look of all). One look at a time. */
export function resets({ file, read = wevtutil }) {
    let queue = Promise.resolve();
    async function once() {
        let kept = null;
        try { kept = JSON.parse(fs.readFileSync(file, "utf8")); } catch {}
        const now = Date.now(), since = Number.isFinite(kept?.at) ? kept.at : null, told = Array.isArray(kept?.ids) ? kept.ids : [];
        let found = [];
        if (since != null) {
            const texts = await Promise.all(QUERIES.map(([log, query]) => Promise.resolve(read(log, query(new Date(since).toISOString()))).catch(() => "")));
            found = parse(texts.join("\n")).filter(r => r.at >= since - 120000 && !r.ids.some(id => told.includes(id))); // a dump's minute may begin before the look
        }
        // Written only into its folder as it is: one removed meanwhile (a check's scratch folder at the check's end, while a
        // look at the logs was still under way) is not made again. The settings' folder is there from a start on.
        try {
            fs.writeFileSync(file + ".part", JSON.stringify({ at: now, ids: [...told, ...found.flatMap(r => r.ids)].slice(-256) }));
            fs.renameSync(file + ".part", file);
        } catch {}
        return found.map(r => ({ ...r, line: lineOf(r), since }));
    }
    return { look: () => (queue = queue.then(once, once)) };
}
