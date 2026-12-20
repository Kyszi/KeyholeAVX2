// The report of a finished tune, to share: what the app's Share on GitHub opens (GitHub's form for a new issue under the
// "Tune result" template, filled in, for the person to read and send) and what `keyhole-cli tune --share` prints. It holds
// the card (its name, maker and device by their PCI numbers, its driver), the system, Keyhole's version, the model file and
// its packings, the verdict (each part's gain, noise and runs, kept or not), the shapes kept, the search's time and
// kernels, and the bits' check; and the engine's own lines of the start and the verdict, as JSON, for the release that
// folds the reports in. No path and no name of the person's: every text that comes from the engine is scrubbed
// (app/tune/run.mjs, `scrub`), the JSON lines string by string before they are written out.
import os from "node:os";
import { ISSUES, platformLine } from "../bench.mjs";
import { VERSION } from "../version.mjs";
import { scrub, scrubbed } from "./run.mjs";

const MAKERS = { 0x1002: "AMD", 0x10de: "NVIDIA", 0x8086: "Intel" };
const hex = n => `0x${Number(n ?? 0).toString(16).toUpperCase().padStart(4, "0")}`;
const pct = (x, signed = true) => (x == null ? "–" : `${signed && x >= 0 ? "+" : ""}${(100 * x).toFixed(2)}%`); // the engine's 4 decimals, as a percentage
/** The card in one line: its name, its maker and device by their PCI numbers, its driver and its subgroups' width. */
export const cardLine = c => `${c.name} (${MAKERS[c.vendor] ? `${MAKERS[c.vendor]}, ` : ""}vendor ${hex(c.vendor)}, device ${hex(c.device)}), driver ${c.driver}`
    + `; subgroup operations ${c.subgroups ? `on, ${c.subgroups} threads` : "off"}`;

/** The report of a tune: `start`, `verdict` and `done`, the engine's events (docs/other-tools.md); `file` the model's
 *  catalog file ({ id, quant }), else the engine's name of it; `how` the app's or the command's words; `seconds` the run's
 *  time in all. Its title, its text in Markdown, and the link that opens GitHub's form with both filled in. */
export function tuneReport({ start, verdict, done = null, file = null, how = "the app's \"Tune this card\"", seconds = null }) {
    const card = start?.card ?? { name: "a card", vendor: 0, device: 0, driver: "not read", subgroups: 0 };
    const own = { home: os.homedir(), user: os.userInfo().username };
    const name = file?.id ?? start?.model ?? "a model", short = name.replace(/^Qwen4-35B-A3B-(UD-)?/, "");
    const check = start?.mode === "check", v = verdict ?? {}, w = v.writes ?? {}, r = v.reads ?? {}, ran = (w.runs ?? 0) + (r.runs ?? 0) > 0;
    // `decided` (kept, or settled as no gain of 2%) is the engine's since its verdict by intervals; "–" where a line has none.
    const yes = b => (b == null ? "–" : b ? "yes" : "no");
    const row = (what, part) => `| ${what} | ${part.runs ? `**${pct(part.gain)}**` : "–"} | ${part.runs ? pct(part.noise, false) : "–"} | ${part.runs ?? 0} | ${part.runs ? yes(part.decided) : "–"} | ${yes(!!part.kept)} |`;
    const more = Number(v.extensions ?? 0);
    const s = v.searched;
    const title = scrub(`Tune result: ${card.name}, ${short}, Keyhole ${VERSION}`, own);
    const text = [
        `Made with ${how} (the engine's \`tune\`: ${check ? "the verdict alone, on the saved tune" : "a search of the kernels' shapes, then a verdict in a session on the GPU's clock"}).`,
        "",
        `**The verdict** (\`${v.state ?? done?.state ?? "?"}\`): ${scrub(v.said ?? done?.said ?? "none was given", own)}.`,
        "",
        "| | Gain | Noise | Runs | Decided | Kept |",
        "|---|---:|---:|---:|:---:|:---:|",
        row("Writing", w),
        row("Reading", r),
        ...(v.long ? [row("Long pieces (the matrix units' shapes)", v.long)] : []),
        "",
        "The gains are of the GPU's own time against the defaults', the noise the half width of the gain's interval; a part is decided where it is kept (its gain less its noise is 2% or more) or settled as no gain of 2%, and one left undecided keeps its defaults.",
        "",
        `- The card: ${scrub(cardLine(card), own)}`,
        `- The system: ${platformLine()}`,
        `- Keyhole ${start?.version ?? VERSION}, ${scrub(name, own)}${file?.quant ? ` (${file.quant})` : ""}`,
        `- The run: ${check ? "a re-check of the saved tune" : "a tune"}${seconds != null ? `, ${Math.round(seconds)} s in all` : ""}${ran ? `; the session ${more ? `went on for ${more} round${more === 1 ? "" : "s"} more, a part being undecided` : "ran its rounds as set"}` : ""}`,
        `- The search: ${s ? `${Number(s.kernels ?? 0).toLocaleString("en-US")} kernels in ${Number(s.seconds ?? 0).toFixed(1)} s; proposed: ${s.proposed?.length ? s.proposed.map(p => `\`${p}\``).join(", ") : "none"}` : "none (a re-check)"}`,
        `- Kept: ${v.kept?.length ? v.kept.map(k => `\`${k}\``).join(", ") : "none"}`,
        `- Bits: ${ran ? "the session's tokens and every layer's numbers were the same under both sets (a tune stops where they differ)" : "no session ran, so none were compared"}`,
        "",
        "<details><summary>The engine's lines of the start and the verdict</summary>",
        "",
        "```json",
        ...[start, verdict].filter(Boolean).map(e => JSON.stringify(scrubbed(e, own))), // each string scrubbed before its backslashes are doubled
        "```",
        "",
        "</details>",
    ].join("\n");
    return { title, text, url: `${ISSUES}?${new URLSearchParams({ template: "tune.md", title, body: text })}` };
}
