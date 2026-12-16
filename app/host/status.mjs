// The engine's log, read as the page shows it.
import fs from "node:fs";
import { loadOf } from "../engine/load.mjs";

/** What the engine's log says: the engine writes a line of
 *  record for every finished request and, while it works, lines that begin with "now". Counts and seconds
 *  only. `poll` reads what the log has gained; `view` is what the page shows; `live` is the request the
 *  latest "now" line is about, by the id its reply's stream carries (`ID` below): the prompt's tokens it reads,
 *  or the tokens it has written so far (the engine says so about once a second). The load's lines (engine/load.mjs)
 *  are in `view().load` from the moment the engine has said them, before its server answers. `take`, if given, gets every
 *  whole line `poll` reads, in order, as one text a poll (chat-log.mjs keeps them with the conversations). */
// A request's id in the engine's lines, the one its reply's stream carries: msg_N for a request through Anthropic's API
// (this app's chat, Claude Code), chatcmpl-N through OpenAI's (VS Code, OpenCode and most other programs); one count
// numbers both (engine/src/server/). `rx` makes a rule of a pattern written as a literal's, ${ID} where the id stands.
const ID = String.raw`(?:msg_|chatcmpl-)\d+`;
const rx = (raw, ...parts) => new RegExp(String.raw(raw, ...parts));

export function reader(log, effort, take = null) {
    const s = { model: "", mode: "", head: "", state: "", now: "", speed: "", used: 0, last: "", note: "" };
    const n = { requests: 0, run: 0, kept: 0, read: 0, written: 0, wrote: 0, caps: 0, told: 0, tiers: [0, 0, 0, 0], stands: false, lean: false, lora: "", prompt: 0, mtp: null, ple: null, repacked: 0,
        passes: 0, drafted: 0, made: 0, held: 0, bands: {}, speeds: [], last: null, peakWrite: 0, peakRead: 0, lastWrite: null,
        kinds: [[0, 0], [0, 0], [0, 0]], kindLast: [null, null, null], kindBest: [0, 0, 0] };
    let live = { id: "", reading: 0, written: 0 }, pace = { id: "", points: [] };
    const num = x => Math.round(+x).toLocaleString("en-US"), rate = (count, seconds, digits = 0) => (count / Math.max(+seconds, 0.01)).toFixed(digits);
    // What the load says the engine runs without, each said once, in the order the engine said them.
    const note = text => { if (!s.note.includes(text)) s.note = s.note ? `${s.note}; ${text}` : text; };
    const rules = [
        [rx`^now (${ID}): (?:reading (\d+) of \d+ prompt tokens|read \d+ of (\d+) in|written (\d+) in)`, m => { live = { id: m[1], reading: +(m[2] ?? m[3] ?? 0), written: +(m[4] ?? 0) }; }],
        [rx`^(${ID}): \d+ prompt tokens`, m => { if (live.id === m[1]) live = { id: "", reading: 0, written: 0 }; }],
        [/^loaded in [\d.]+ s: \d+ experts in VRAM/, (m, line) => {
            Object.assign(s, { state: "Starting", mode: line.includes("never waits") ? "Never waits for the SSD" : "Exact", head: "off" });
            if (line.includes("NOT locked")) note("RAM is not locked: Windows may page experts out, and replies slow down");
        }],
        // Less locked than asked: the engine asks a GB less at a time, down to three quarters (engine/src/store.rs).
        [/^\s*RAM: ([\d.]+) GB locked of the ([\d.]+) asked for/, m => {
            if (m[2] - m[1] >= 0.5) note(`RAM is locked short of what was asked, ${m[1]} of ${m[2]} GB: fewer experts fit in RAM, and more are read from the SSD`);
        }],
        [/^\s*a prompt's pieces do not keep the GPU busy/, () => { note("The GPU has no memory it does not cache: it is not kept busy while a prompt waits for the CPU"); }],
        [/^the GPU is opened as wgpu opens it/, () => { note("The GPU is opened without the copy engine, RAM it reads in place, uncached memory and its matrix units"); }],
        [/writing with the head: at most (\d+) drafts a pass/, m => { s.head = `on, up to ${m[1]} drafts a pass`; }],
        [/^\s*KEYHOLE_IQ4:/, () => { n.lean = true; }],
        [/^KEYHOLE_LORA: \d+ tensors merged from (.+?): ranks? /, m => { n.lora = m[1].split(/[\\/]/).pop().replace(/\.gguf$/i, ""); }],
        // The drafting head a start chose with --mtp or --no-mtp (engine/src/qwen4/mtp.rs): its mode, its file and packing;
        // off; or why it writes without one, which is a note too.
        [/^MTP: (default|custom), (.+) \((\w+)\)/, m => { n.mtp = { mode: m[1], file: m[2], type: m[3] }; }],
        [/^MTP: off\b/, () => { n.mtp = { mode: "off" }; }],
        [/^MTP: warning: (.+)/, m => { n.mtp = { mode: "warning", why: m[1] }; note(`No drafting head: ${m[1]}`); }],
        // The n-gram table given apart (--ple), and the tensors repacked in Q8_0 as a file of other packings loads
        // (engine/src/qwen4/open.rs, fit.rs).
        [/^\s*the n-gram \(engram, PLE\) table from (.+) \((\w+), ([\d.]+) GB\), given with --ple/, m => { n.ple = { file: m[1], type: m[2], gb: +m[3] }; }],
        [/^\s*repacked in Q8_0 as they load, (\d+) tensors/, m => { n.repacked = +m[1]; }],
        [/^serving (\S+) on .*a context of \d+ tokens/, m => { Object.assign(s, { state: "Ready", model: m[1].replace(/-\d+-of-\d+$/, "").replace(/-(IQ4_NL|Q8_0|MXFP4)$/, " ($1)") }); }],
        [rx`^${ID}: the thinking reached its cap`, () => { n.caps++; }],
        [rx`^now ${ID}: reading (\d+) of (\d+) prompt tokens`, m => { Object.assign(s, { state: "Reading", used: (n.prompt = +m[2]), now: `${num(m[1])} new tokens of a prompt of ${num(m[2])}`, speed: "" }); }],
        [rx`^now ${ID}: read (\d+) of (\d+) in ([\d.]+) s`, m => { Object.assign(s, { state: "Reading", now: `${num(m[1])} of ${num(m[2])} tokens`, speed: `${rate(m[1], m[3])} tok/s` }); }],
        // While a reply is written: its pace over the last 3 seconds of the engine's counts (about one a second), so
        // that a slower start does not weigh on the figure until the reply ends. The line of record gives its average.
        [rx`^now (${ID}): written (\d+) in ([\d.]+) s`, m => {
            const at = [+m[2], +m[3]], same = pace.id === m[1] && at[1] > pace.points.at(-1)[1];
            pace = { id: m[1], points: same ? [...pace.points, at].slice(-4) : [at] };
            const [[t0, s0], [t1, s1]] = [pace.points[0], at], speed = pace.points.length > 1 ? (t1 - t0) / (s1 - s0) : t1 / Math.max(s1, 0.01);
            Object.assign(s, { state: "Writing", used: n.prompt + t1, now: `${num(t1)} tokens`, speed: `${speed.toFixed(1)} tok/s` });
        }],
        // A request whose client went away (a stop) ends its line so in place of a finish_reason: it counts as any other.
        [rx`^${ID}: (\d+) prompt tokens, (\d+) kept, (\d+) run in ([\d.]+) s = [\d.]+ tok/s; (\d+) written in ([\d.]+) s = ([\d.]+) tok/s; (?:finish_reason (\w+)|the client went away)`, (m, line) => {
            n.requests++; n.kept += +m[2]; n.run += +m[3]; n.read += +m[4]; n.written += +m[5]; n.wrote += +m[6];
            // By the context the request held: a band of 16,384 tokens. Its tiers come with the next request's lines.
            const band = Math.floor(+m[1] / 16384), b = (n.bands[band] ??= { requests: 0, written: 0, seconds: 0, told: 0, vram: 0, stood: 0 });
            Object.assign(b, { requests: b.requests + 1, written: b.written + +m[5], seconds: b.seconds + +m[6] });
            n.last = { band, written: +m[5] };
            // A prompt of a few new tokens, or a reply of a few tokens, says nothing of the speed: neither counts here. The
            // last 60 requests' speeds (`speeds`, the panels' graphs), each with its reading and its writing where they
            // count, the tokens it read and wrote, the context it held, and its id (its writing by kind comes next).
            const read = +m[3] >= 64 ? m[3] / Math.max(+m[4], 0.01) : null, wrote = +m[5] >= 16 ? +m[7] : null;
            if (read != null) n.peakRead = Math.max(n.peakRead, (s.readRate = read));
            if (wrote != null) n.peakWrite = Math.max(n.peakWrite, (n.lastWrite = wrote));
            if (read != null || wrote != null) n.speeds = [...n.speeds, { r: read, w: wrote, read: +m[3], wrote: +m[5], ctx: +m[1], id: line.slice(0, line.indexOf(":")) }].slice(-60);
            // Gone while the prompt was read, the context keeps what was read of it (engine/src/server/generate.rs), and with
            // no token written there is no reply's speed to say: the last reply's figures stay.
            const end = { length: ", cut at its limit", gone: ", interrupted" }[m[8] ?? "gone"] ?? "", keeps = /the context keeps its first (\d+) tokens/.exec(line);
            Object.assign(s, { state: "Idle", now: "", speed: +m[5] ? `${m[7]} tok/s` : "", used: keeps ? +keeps[1] : +m[1] + +m[5],
                last: `${+m[5] ? `wrote ${num(m[5])} at ${m[7]} tok/s, ` : ""}read ${num(m[3])} at ${rate(m[3], m[4])} tok/s${end}` });
            if (+m[5]) Object.assign(s, { wrote: +m[5], rate: +m[7] });
        }],
        // The writing by kind (thinking, answers, calls), the engine's line after a request's line of record: each kind's
        // tokens and the seconds of the passes that wrote them. A kind counts in a request's figures from 16 tokens on, as
        // the writing does; the session's figure is all of a kind's tokens over all their seconds.
        [rx`^\s+(${ID}): written by kind: thinking (\d+) in ([\d.]+) s, answers (\d+) in ([\d.]+) s, calls (\d+) in ([\d.]+) s`, m => {
            const rates = [0, 1, 2].map(k => {
                const tokens = +m[2 + 2 * k], seconds = +m[3 + 2 * k];
                n.kinds[k] = [n.kinds[k][0] + tokens, n.kinds[k][1] + seconds];
                return tokens >= 16 && seconds > 0 ? tokens / seconds : null;
            });
            rates.forEach((v, k) => { if (v != null) [n.kindLast[k], n.kindBest[k]] = [v, Math.max(n.kindBest[k], v)]; });
            const request = n.speeds.at(-1);
            if (request?.id === m[1]) Object.assign(request, { t: rates[0], x: rates[1], c: rates[2] });
        }],
        [/^\s*the (\d+) tokens written before this prompt: VRAM ([\d.]+)%, RAM ([\d.]+)%, SSD ([\d.]+)% of their picks(?:; ([\d.]+)% stood in for)?/, (m, line) => {
            n.told += +m[1];
            for (const i of [0, 1, 2]) n.tiers[i] += m[1] * m[2 + i];
            const b = n.last?.written === +m[1] ? n.bands[n.last.band] : null;
            if (b) Object.assign(b, { told: b.told + +m[1], vram: b.vram + m[1] * m[2], stood: b.stood + m[1] * (+m[5] || 0) });
            // With the head: its passes, the drafts it made and how many were kept.
            const pass = /; (\d+) passes, (\d+) drafts made, (\d+) kept/.exec(line);
            if (pass) {
                Object.assign(n, { passes: n.passes + +pass[1], drafted: n.drafted + +m[1], made: n.made + +pass[2], held: n.held + +pass[3] });
                s.pass = { perPass: m[1] / Math.max(1, +pass[1]), kept: +pass[2] ? pass[3] / pass[2] : null };
            }
            if (m[5]) [n.stands, n.tiers[3]] = [true, n.tiers[3] + m[1] * m[5]];
        }],
        [/^error: the engine has ended/, () => { s.ended = true; s.note ||= before; }], // code.sh's line, written when the engine's process is gone: what the log said last is why
        [/panicked|^error(?!: the engine has ended)|^Error/, (m, line) => { s.note = line.trim(); }],
    ];
    let at = 0, held = "", before = ""; // how far the log is read, its last line if unfinished, and the line before the one at hand
    const early = []; // the lines before the server's first, where the load's are
    let served = false;
    return {
        poll() {
            const size = log ? fs.statSync(log, { throwIfNoEntry: false })?.size ?? 0 : 0;
            if (size <= at) return;
            const fd = fs.openSync(log, "r"), bytes = Buffer.alloc(size - at);
            try { fs.readSync(fd, bytes, 0, bytes.length, at); } finally { fs.closeSync(fd); }
            at = size;
            const lines = (held + bytes.toString("utf8")).split(/\r?\n/);
            held = lines.pop();
            let grew = false;
            for (const line of lines) {
                for (const [rule, act] of rules) { const m = rule.exec(line); if (m) act(m, line); }
                if (line.trim()) before = line.trim();
                if (!served) { early.push(line); served = /^serving /.test(line) || early.length >= 400; grew = true; }
            }
            if (grew) s.load = loadOf(early) ?? undefined;
            if (take && lines.length) take(lines.join("\n") + "\n");
        },
        view() {
            const share = i => Math.round(n.tiers[i] / n.told);
            const how = [s.mode && s.mode + (n.lean ? ", lighter weights (experimental)" : "") + (n.lora ? `, LoRA adapter ${n.lora}` : ""), s.head && `MTP ${s.head}`, `effort ${effort}`, n.caps && `thinking cut at its cap in ${n.caps} ${n.caps === 1 ? "reply" : "replies"}`];
            // counts: the rows' figures as numbers, for the side bar's panel to say them short
            const counts = { vram: s.load?.vram, ram: s.load?.ram, wrote: s.wrote, rate: s.rate, requests: n.requests, written: n.written, exact: s.mode === "Exact", lean: n.lean,
                head: s.head, lora: n.lora, mtp: n.mtp, ple: n.ple, repacked: n.repacked, stood: n.stands && n.told ? n.tiers[3] / n.told : null, pass: s.pass ?? null, speeds: n.speeds,
                session: n.wrote ? n.written / n.wrote : null, read: n.read ? n.run / n.read : null, lastRead: s.readRate ?? null, peakRead: n.peakRead || null, peakWrite: n.peakWrite || null, perPass: n.passes ? n.drafted / n.passes : null, keptShare: n.made ? n.held / n.made : null,
                lastWrite: n.lastWrite, kinds: { session: n.kinds.map(([tokens, seconds]) => (seconds > 0 ? tokens / seconds : null)), last: [...n.kindLast], best: n.kindBest.map(v => v || null) },
                bands: Object.entries(n.bands).map(([band, b]) => ({ from: band * 16384, ...b })) };
            // The files a start named beside the model's (a file of one's own, app/engine/modes.mjs): its drafting head, its
            // n-gram table, and the tensors repacked as it loaded; nothing for a start that names none.
            const file = p => p.split(/[\\/]/).pop(), mtp = n.mtp, files = [
                mtp && (mtp.mode === "off" ? "no drafting head (off)" : mtp.mode === "warning" ? "no drafting head (none fits)" : `drafting head ${file(mtp.file)} (${mtp.type}, ${mtp.mode})`),
                n.ple && `n-gram table ${file(n.ple.file)} (${n.ple.type}, ${n.ple.gb.toFixed(2)} GB, given apart)`, n.repacked && `${num(n.repacked)} tensors repacked in Q8_0`].filter(Boolean).join("; ");
            const load = s.load, memory = load && `${num(load.vram)} experts in VRAM, room for ${num(load.ram)} in RAM${load.used ? `, VRAM ${load.used.toFixed(1)} of ${load.budget.toFixed(1)} GB` : ""}`;
            return { model: s.model, state: s.state, now: s.now, speed: s.speed, used: s.used, note: s.note, ended: !!s.ended, started: at > 0, load: load ?? null, tiers: n.told ? [share(0), share(1), share(2)] : null, counts, rows: [
                ["Model", s.model], ["Mode", how.filter(Boolean).join(", ")], ["Files", files], ["Memory", memory], ["Last reply", s.last],
                ["Session", n.requests && `${n.requests} ${n.requests === 1 ? "request" : "requests"}: wrote ${num(n.written)} at ${rate(n.written, n.wrote, 1)} tok/s, read ${num(n.run)} at ${rate(n.run, n.read)} tok/s`],
                ["Kept", n.requests && `${Math.round(100 * n.kept / Math.max(n.kept + n.run, 1))}% of prompts from the context`],
                ["Experts", n.told && `${share(0)}% VRAM, ${share(1)}% RAM, ${share(2)}% SSD${n.stands ? `, ${share(3)}% stand-ins` : ""}`],
            ].filter(([, value]) => value) };
        },
        live: () => ({ ...live }),
    };
}
