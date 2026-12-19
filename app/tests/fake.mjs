// An engine that says what a script says, for the checks of the chat window that need no model: the host's
// self-check (app/tests/host.mjs) and the page's (app/tests/page.mjs). It speaks the part of the engine's Messages
// API that the host uses, on 127.0.0.1.
import http from "node:http";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

/** Starts it. A reply in `script` is its blocks ({thinking}, {text}, or a call: {name, input}, or {name, json} for
 *  arguments as written), with `stop` if that is not the usual one, `slow` (ms before each block and between the
 *  pieces of a text), `tokens` (what its usage says it wrote, 10 unless it is set) or `refuse` (the words of a
 *  refusal). A request for a summary is answered with `summary`, a reply of the same kind ("THE SUMMARY" unless
 *  it is set). A reply's stream carries the id `msg_N`, N the number of requests served so far, as the engine's
 *  does and as its log names the request. A check that must see a state for as long as it looks holds it with a
 *  promise: a reply's `wait` before its first block (the prompt still being read), a block's `hold` before the
 *  block ends (a thinking, a call, a text still being written).
 *  `says` is what it tells of itself (its context, whether it sees pictures), as the engine does. It counts a
 *  prompt as a quarter of its characters, keeps every request it was sent (`seen`), and refuses what the real
 *  engine refuses: a request that names an Origin, or comes under another Host.
 *  `shed`, set to { mark, to }, is the engine started with `--shed MARK`: a prompt that holds `mark` tokens or
 *  more, and a quarter of `mark` more than the last shed left, is taken as the share `to` of its tokens from
 *  then on, and the count and the reply's usage say so (`keyhole_shed`: steps, from, to). A count changes
 *  nothing; a request that is served does. */
export async function engine(at = 0) {
    const script = [], seen = [], says = { context: 32768, pictures: false };
    let edge = { head: "", cut: 0, left: 0 }; // of the conversation last served: how many tokens its sheds took, and what the last one left
    const server = http.createServer((req, res) => {
        let raw = "";
        req.on("data", chunk => (raw += chunk)).on("end", async () => {
            if (req.headers.origin || req.headers.host !== `127.0.0.1:${server.address().port}`) return res.writeHead(403).end();
            if (req.url === "/v1/models") return res.end(JSON.stringify({ object: "list", data: [{ id: "scripted", object: "model", created: 0, owned_by: "keyhole", keyhole: says }] }));
            // The network's other devices let in or shut out while it runs (engine/src/server/door.rs, POST /keyhole/lan): the
            // key is kept, and said in the log as the engine says it, without the key. Each such request is a JSON line of
            // the file FAKE_LAN names, for the check to read: whether a key came, and the addresses.
            if (req.method === "POST" && req.url === "/keyhole/lan") {
                const { key = null, at: where = [] } = JSON.parse(raw || "{}");
                if (typeof key !== "string" || (key && key.length < 16)) return res.writeHead(400).end(JSON.stringify({ error: { message: "the key has 16 characters or more" } }));
                if (process.env.FAKE_LAN) (await import("node:fs")).appendFileSync(process.env.FAKE_LAN, JSON.stringify({ key: !!key, at: where }) + "\n");
                console.error(key ? `other devices of the network: let in on ${where.length} of this PC's addresses at port ${server.address().port}, with the key` : "other devices of the network: shut out");
                return res.end(JSON.stringify({ lan: !!key, at: where.map(a => `${a}:${server.address().port}`), refused: [] }));
            }
            const body = JSON.parse(raw), whole = Math.ceil(JSON.stringify([body.system, body.tools, body.messages]).length / 4);
            const head = JSON.stringify(body.messages[0]), held = head === edge.head ? edge : { head, cut: 0, left: 0 }; // another start: nothing of it is in a short form
            let tokens = whole - held.cut, made;
            if (api.shed && tokens >= api.shed.mark && tokens >= held.left + api.shed.mark / 4) {
                made = { steps: body.messages.length >> 1, from: tokens, to: Math.round(tokens * api.shed.to) };
                tokens = made.to;
            }
            const usage = { input_tokens: tokens, cache_read_input_tokens: 0, ...(made && { keyhole_shed: made }) };
            if (req.url === "/v1/messages/count_tokens") return res.end(JSON.stringify({ input_tokens: tokens, ...(made && { keyhole_shed: made }) }));
            edge = { head, cut: whole - tokens, left: made ? made.to : held.left };
            seen.push(body);
            const asked = body.messages.at(-1).content.at(-1).text ?? "";
            const reply = asked.includes("replaced by your summary") ? api.summary : script.shift() ?? { blocks: [{ text: "(the script is over)" }] };
            if (reply.refuse) return res.writeHead(400).end(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: reply.refuse } }));
            res.writeHead(200, { "content-type": "text/event-stream" });
            const say = e => res.write(`event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`);
            const pieces = text => (reply.slow ? text.match(/[^]{1,12}/g) ?? [""] : [text.slice(0, text.length >> 1), text.slice(text.length >> 1)]); // as a stream brings them
            const block = async (index, content_block, deltas, last, hold) => {
                say({ type: "content_block_start", index, content_block });
                for (const delta of deltas) {
                    say({ type: "content_block_delta", index, delta });
                    if (reply.slow && deltas.length > 2) await sleep(reply.slow / 8);
                }
                await hold;
                if (last) say({ type: "content_block_delta", index, delta: last });
                say({ type: "content_block_stop", index });
            };
            say({ type: "message_start", message: { id: `msg_${seen.length}`, usage: { ...usage, output_tokens: 0 } } });
            await reply.wait;
            for (const [index, b] of reply.blocks.entries()) {
                if (reply.slow) await sleep(reply.slow);
                if (b.thinking !== undefined) await block(index, { type: "thinking", thinking: "", signature: "" }, pieces(b.thinking).map(thinking => ({ type: "thinking_delta", thinking })), { type: "signature_delta", signature: "keyhole" }, b.hold);
                else if (b.text !== undefined) await block(index, { type: "text", text: "" }, pieces(b.text).map(text => ({ type: "text_delta", text })), undefined, b.hold);
                else await block(index, { type: "tool_use", id: `toolu_${seen.length}_${index}`, name: b.name, input: {} }, pieces(b.json ?? JSON.stringify(b.input)).map(partial_json => ({ type: "input_json_delta", partial_json })), undefined, b.hold);
            }
            say({ type: "message_delta", delta: { stop_reason: reply.stop ?? (reply.blocks.some(b => b.name) ? "tool_use" : "end_turn") }, usage: { ...usage, output_tokens: reply.tokens ?? 10 } });
            say({ type: "message_stop" });
            res.end();
        });
    });
    await new Promise((resolve, reject) => server.once("error", reject).listen(at, "127.0.0.1", resolve));
    const api = { script, seen, says, shed: null, summary: { blocks: [{ text: "THE SUMMARY" }] }, url: `http://127.0.0.1:${server.address().port}`, close: () => server.close() };
    return api;
}

/** FAKE_DEMO, for the page's pictures (app/tests/preview.mjs): a session's history in the log, as the engine writes it
 *  (24 requests, with their writing by kind, the head's passes and the tiers of their picks), and one task's replies, which read a file, edit
 *  another and run a command in the working folder. The figures are made up, near the records' (results/now.md);
 *  with FAKE_LOG the history is that log's and none is made up. */
function demo(api) {
    const lines = [];
    for (let i = 1; i <= 24; i++) {
        const prompt = 3000 + i * 1900, written = 180 + ((i * 137) % 900), rate = 43 + ((i * 7) % 11) + (i % 5) * 0.7, seconds = written / rate, passes = Math.round(written / 3.1);
        // A file read in whole every fourth request, a command's few lines between: the prompt's new tokens, and how fast.
        const run = i % 4 === 1 ? 1100 + ((i * 331) % 2600) : 70 + ((i * 97) % 640), read = 140 + ((i * 53) % 90) + (run > 1000 ? 120 : 0);
        // The writing by kind: a third thinking a little slower, a call's share faster, the rest the answer's.
        const think = Math.round(written / 3), call = i % 3 ? Math.round(written / 2) : 0, text = written - think - call, slow = seconds / (think * 1.25 + text + call * 0.7);
        lines.push(`msg_${i}: ${prompt} prompt tokens, ${prompt - run} kept, ${run} run in ${(run / read).toFixed(2)} s = ${read.toFixed(1)} tok/s; ${written} written in ${seconds.toFixed(2)} s = ${rate.toFixed(1)} tok/s; finish_reason end_turn`,
            `  msg_${i}: written by kind: thinking ${think} in ${(think * 1.25 * slow).toFixed(2)} s, answers ${text} in ${(text * slow).toFixed(2)} s, calls ${call} in ${(call * 0.7 * slow).toFixed(2)} s`,
            `  the ${written} tokens written before this prompt: VRAM ${(58 - i * 0.5).toFixed(1)}%, RAM ${(41.6 + i * 0.5).toFixed(1)}%, SSD 0.4% of their picks; ${(4.1 + i * 0.12).toFixed(1)}% stood in for; `
                + `${passes} passes, ${Math.round(passes * 2.7)} drafts made, ${Math.round(passes * 2.7 * 0.79)} kept`);
    }
    if (!process.env.FAKE_LOG) console.log(lines.join("\n"));
    api.script.push(
        { tokens: 86, blocks: [{ thinking: "The settings page needs a three-way switch. I should read settings.html first to see where Appearance is." }, { text: "I'll add a three-way switch (System, Light, Dark) under Appearance, and save the pick." },
            { name: "Read", input: { file_path: "settings.html" } }] },
        { tokens: 64, blocks: [{ name: "Write", input: { file_path: "theme.js", content: THEME } },
            { name: "Edit", input: { file_path: "app.css", old_string: ":root {\n  --bg: #fff;\n}", new_string: ":root {\n  --bg: #fff;\n}\n:root[data-theme=\"dark\"] {\n  --bg: #0b0c0e;\n  --text: #e8e9ec;\n}" } }] },
        { tokens: 22, blocks: [{ name: "Bash", input: { command: "echo '24 passed'" } }] },
        { tokens: 240, blocks: [{ text: "Done. The switch sits under Appearance; the page follows the system's theme until a choice is saved:\n\n```js\nconst pick = localStorage.getItem(\"theme\") ?? \"system\";\n"
            + "applyTheme(pick);\ntoggle.addEventListener(\"change\", e => {\n  localStorage.setItem(\"theme\", e.target.value);\n  applyTheme(e.target.value);\n});\n```\n\nI did not check it in a browser." }] },
        // The next task: an edit of the file the pictures show being edited in the preview pane (app/tests/preview.mjs).
        { tokens: 30, blocks: [{ name: "Edit", input: { file_path: "theme.js", old_string: "?? \"system\"", new_string: "|| \"system\"" } }] },
        { tokens: 18, blocks: [{ text: "An empty choice now counts as none, so the page follows the system's theme." }] },
        // The third task: a badge for the shop as code blocks of a reply, which the pictures preview from it; and the shop's
        // data shown as what it is, one Show a reply.
        { tokens: 160, blocks: [{ text: "Here is the badge, and a page that shows it with the app's styles:\n\n```svg\n" + BADGE + "\n```\n\n```html\n" + BADGE_PAGE + "\n```\n\nNeither is saved yet: say so and I write them to files." }] },
        { tokens: 12, blocks: [{ name: "Show", input: { path: "orders.csv" } }] },
        { tokens: 12, blocks: [{ name: "Show", input: { path: "stock.json" } }] },
        { tokens: 12, blocks: [{ name: "Show", input: { path: "invoice.pdf" } }] },
        { tokens: 20, blocks: [{ text: "The orders, the stock and the invoice are beside the chat." }] });
}
const BADGE = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"220\" height=\"64\" viewBox=\"0 0 220 64\">\n  <rect width=\"220\" height=\"64\" rx=\"14\" fill=\"#0f766e\"/>\n"
    + "  <circle cx=\"34\" cy=\"32\" r=\"14\" fill=\"#ccfbf1\"/>\n  <text x=\"60\" y=\"40\" font-family=\"system-ui\" font-size=\"22\" fill=\"#ffffff\">Teal Shop</text>\n</svg>";
const BADGE_PAGE = "<!doctype html>\n<link rel=\"stylesheet\" href=\"app.css\">\n<style>body { margin: 0; display: grid; place-items: center; height: 100vh; font: 15px system-ui; }</style>\n"
    + "<main>\n  <p>Our badge:</p>\n  " + BADGE.replaceAll("\n", "") + "\n</main>";

/** A PDF of one page with `words` on it, made by hand: the shortest file a PDF viewer shows, for the checks' previews. */
export function pdfOf(words) {
    const stream = `BT /F1 20 Tf 28 110 Td (${words}) Tj ET`;
    const objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 420 200] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        `<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"];
    let text = "%PDF-1.4\n";
    const at = objects.map((object, i) => { const here = text.length; text += `${i + 1} 0 obj\n${object}\nendobj\n`; return here; });
    const xref = text.length;
    text += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n${at.map(n => `${String(n).padStart(10, "0")} 00000 n \n`).join("")}trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
    return Buffer.from(text, "latin1");
}
const THEME = "// The page's look: the system's until someone picks one, then theirs, kept in localStorage.\nconst KEY = \"theme\";\nconst root = document.documentElement;\n\n"
    + "export function applyTheme(pick) {\n  if (pick === \"system\") delete root.dataset.theme;\n  else root.dataset.theme = pick;\n}\n\n"
    + "export function savedTheme() {\n  return localStorage.getItem(KEY) ?? \"system\";\n}\n\n"
    + "export function watchToggle(toggle) {\n  toggle.value = savedTheme();\n  toggle.addEventListener(\"change\", e => {\n    localStorage.setItem(KEY, e.target.value);\n    applyTheme(e.target.value);\n  });\n}\n\napplyTheme(savedTheme());\n";

// Run as a program, it stands in for `engine serve` in the app's check (app/tests/app.mjs), where a scratch copy of
// the launch scripts finds it in the engine's place: `serve MODEL WARM [flags]`. It writes the engine's lines of a
// load to its standard output, answers on --port with a context of --ctx, and keeps the arguments and the
// environment's KEYHOLE_ switches it was started with in the file FAKE_SEEN names, one JSON line a start, for the
// check to read. FAKE_LOAD_MS: how long its load takes (300); FAKE_END_MS: it ends by itself that long after it
// answers, with an error line, as an engine that fails does.
if (process.argv[2] === "serve") {
    const args = process.argv.slice(3), flag = (name, otherwise) => (args.includes(name) ? args[args.indexOf(name) + 1] : otherwise);
    const env = Object.fromEntries(Object.entries(process.env).filter(([name]) => name.startsWith("KEYHOLE_")));
    if (process.env.FAKE_SEEN) (await import("node:fs")).appendFileSync(process.env.FAKE_SEEN, JSON.stringify({ args, env, pid: process.pid }) + "\n");
    const load = +(process.env.FAKE_LOAD_MS ?? 300);
    await sleep(load);
    const api = await engine(+flag("--port", 8080));
    api.says.context = +flag("--ctx", 4096);
    // FAKE_STORY: a file whose text is the reply to every message, streamed in pieces of 12 characters, 5 ms apart.
    if (process.env.FAKE_STORY) for (let i = 0; i < 50; i++) api.script.push({ slow: 40, blocks: [{ text: (await import("node:fs")).readFileSync(process.env.FAKE_STORY, "utf8") }] });
    api.says.pictures = args.includes("--vision");
    // FAKE_DRIVE: the rate the drive gave the load, said as the engine says it before its "loaded in" (store.rs, `loaded`).
    if (process.env.FAKE_DRIVE) console.log(`  the drive: 28.91 GB read from the model's file of 102.04 GB in ${(28.91 / +process.env.FAKE_DRIVE).toFixed(2)} s of reading: ${(+process.env.FAKE_DRIVE).toFixed(2)} GB/s`);
    // FAKE_LOG: a file of lines of a real session's log (the load's and each request's, as app/host/status.mjs reads
    // them: counts and timings, no text). They are said in place of the made-up ones, the server's own address in the
    // line that says where it serves, so that a picture shows a session's own figures (assets/screenshots/src).
    const real = process.env.FAKE_LOG ? (await import("node:fs")).readFileSync(process.env.FAKE_LOG, "utf8").split(/\r?\n/).filter(Boolean) : [];
    const serving = real.findIndex(line => line.startsWith("serving "));
    if (serving >= 0) {
        console.log([...real.slice(0, serving), real[serving].replace(/ on \S+, a context of \d+ tokens/, ` on ${api.url}/v1, a context of ${api.says.context} tokens`), ...real.slice(serving + 1)].join("\n"));
    } else {
        console.log(`loaded in ${(load / 1000).toFixed(1)} s: 3589 experts in VRAM, room for 8642 in RAM (locked)${args.includes("--no-wait") ? "; a reply never waits for the SSD but for a layer's 1 heaviest missing experts" : ""}`);
        console.log(`  VRAM: 15.06 GB used of a budget of 15.55 GB, keys and values for ${api.says.context} positions, batches of up to 1024`);
        if (args.includes("--head")) console.log("  writing with the head: at most 3 drafts a pass, while its confidence in them stays at 0.3 or above");
        console.log(`serving ${args[0].split(/[\\/]/).pop().replace(/\.gguf$/, "")} on ${api.url}/v1, a context of ${api.says.context} tokens; unless a request says otherwise`);
    }
    if (process.env.FAKE_DEMO) demo(api);
    if (process.env.FAKE_END_MS) setTimeout(() => { console.log("Error: the device was lost"); process.exit(1); }, +process.env.FAKE_END_MS);
    // A stop asked as the engine takes it (engine/src/gpu.rs, `stop`): the file KEYHOLE_STOP names appears.
    const { existsSync } = await import("node:fs"), stop = process.env.KEYHOLE_STOP;
    if (stop) setInterval(() => { if (existsSync(stop)) { console.error("the engine stops as asked, in 0 ms: nothing of the GPU's was left waiting"); process.exit(0); } }, 50);
}

// Run as `inspect MODEL [--ple FILE] [--mtp default|FILE | --no-mtp] [--vision FILE] --json`, it stands in for the
// engine's check of a model of one's own (engine/src/cli/inspect.rs) in app/tests/own.mjs: one JSON object of the
// engine's form, and status 1 where a start would stop. A model file whose text begins with "flash" is Flash-Next's,
// any other Qwen4-35B-A3B's; one that begins with "no-table" has no n-gram table unless --ple gives one, and "not gguf"
// is none. FAKE_INSPECT_MS: how long it takes.
// The engine's `run` of a prompt file, for "Measure this PC" (app/bench.mjs, app/tests/bench.mjs, app-page.mjs): the lines
// the real engine's run prints that the app reads, for a prompt of the file's tokens (4 bytes each), --tokens written and
// --batch: a line of its load's on stderr as it begins, its line "loaded in" once loaded, and the rest at its end, as the
// real one prints nothing while it reads the prompt and writes. Its load's and its parts' lines are those of a run of
// UD-IQ4_XS on the reference PC (the drive, VRAM, the kernels' shapes; where a token's time went, where its experts' picks
// came from), so that "Measure this PC" says where the time goes and its verdict; FAKE_RUN_MS: how long it takes, half of it the load;
// FAKE_RUN_FAIL: it ends with status 1, as a load that fails does. A stop is taken as the engine takes it (the file
// KEYHOLE_STOP names appears: it ends with status 0), and said in the file FAKE_STOPPED names, where one is named, with
// this process's id.
if (process.argv[2] === "run") {
    const args = process.argv.slice(3), flag = name => (args.includes(name) ? args[args.indexOf(name) + 1] : null), fs = await import("node:fs");
    const stop = process.env.KEYHOLE_STOP;
    if (stop) setInterval(() => {
        if (!fs.existsSync(stop)) return;
        if (process.env.FAKE_STOPPED) fs.appendFileSync(process.env.FAKE_STOPPED, `asked ${process.pid}\n`);
        console.error("the engine stops as asked, in 0 ms: nothing of the GPU's was left waiting");
        process.exit(0);
    }, 50).unref();
    if (process.env.FAKE_PIDS) fs.appendFileSync(process.env.FAKE_PIDS, `${process.pid}\n`);
    console.error("  RAM: 16.0 GB locked of the 16.0 asked for, after 3.1 s of asking: the PC had no more free at first");
    await sleep(+(process.env.FAKE_RUN_MS ?? 0) / 2);
    if (process.env.FAKE_RUN_FAIL) { console.error("the model's file could not be read"); process.exit(1); }
    const tokens = Math.floor(fs.statSync(args[2]).size / 4), written = +(flag("--tokens") ?? 20), batch = +(flag("--batch") ?? tokens);
    console.log("  the VRAM experts' kernels of this card's own shape (KEYHOLE_KQ_SHAPE=0: as built): gate and up in IQ4_XS 32x1g32, down in Q4_K 16x2");
    console.log("  the drive: 11.97 GB read from the model's file of 20.52 GB in 2.94 s of reading: 4.07 GB/s");
    console.log(`loaded in 1.0 s: ${batch < tokens ? 6622 : 6305} experts in VRAM, room for 9322 in RAM (locked)`);
    console.log(`  VRAM: 14.67 GB used of a budget of 15.24 GB, keys and values for 32768 positions, batches of up to ${Math.min(batch, tokens)}`);
    await sleep(+(process.env.FAKE_RUN_MS ?? 0) / 2);
    console.log(`written: [${Array.from({ length: 3 }, (_, i) => 100 + i).join(", ")}]`);
    console.log(`prompt, in batches of up to ${Math.min(batch, tokens)}: ${tokens} tokens in 1.4 s = ${(tokens / 1.4).toFixed(2)} tok/s`);
    console.log("  expert reads: VRAM 96.3%, RAM 3.5%, SSD 0.2%\n  ms per token: GPU and hand-offs 0.7, SSD 0.2, CPU experts 0.2\n  per token: 0.7 picks of experts read from the SSD, 0.18 waited for while on their way");
    console.log(`written: ${written} tokens in 12.0 s = ${(written / 12).toFixed(2)} tok/s`);
    console.log("  expert reads: VRAM 96.1%, RAM 3.8%, SSD 0.1%\n  ms per token: GPU and hand-offs 3.0, SSD 0.3, CPU experts 0.6\n  per token: 0.3 picks of experts read from the SSD, 0.00 waited for while on their way");
    if (flag("--head")) console.log(`  with the head: ${Math.round(written / 4.2)} passes, 4.20 tokens a pass; 10 drafts made, 8 kept`);
    process.exit(0);
}
// The engine's `watch PID [EVERY_MS]` (engine/src/cli/watch.rs), for the panels (app/pc.mjs): a line of JSON every
// EVERY_MS (500) until PID ends or its standard input closes, with made-up figures of an engine at work, the same on
// every PC: the GPU's load and the CPU's on slow waves, the drive's reads in bursts, the working set, the VRAM of the
// fake's load line (15.06 GB) and the card's (WATCH below, which app/tests/app.mjs checks). With FAKE_LOG, whose
// session's figures the panels show (assets/screenshots/src), every figure is null: none is that session's.
export const WATCH = { ram: 21474836480, vram: 15060000000, card: 15900000000 };
// `watch --users`: every process's dedicated GPU memory, once (engine/src/cli/watch.rs), for the look at this PC
// (app/checks.mjs): the process that asked, with 2 GB, so that the look names a program by its process.
if (process.argv[2] === "watch" && process.argv[3] === "--users") {
    process.stdout.write(JSON.stringify({ users: [{ pid: process.ppid, bytes: 2e9 }, { pid: 4, bytes: 5e7 }] }) + "\n");
    process.exit(0);
}
// The engine's `gpu` (engine/src/cli/tools.rs): the GPU it would open, its memory and the CPU's path, for the look at this
// PC (app/checks.mjs). FAKE_GPU: the JSON it prints in place of a 16 GB card's, with status 1 where it has an error.
export const GPU = { name: "AMD Radeon RX 7900 GRE", bytes: 17163091968, budget: 16911433728, integrated: false, simd: "avx512" };
if (process.argv[2] === "gpu") {
    const said = process.env.FAKE_GPU ? JSON.parse(process.env.FAKE_GPU) : GPU;
    process.stdout.write(JSON.stringify(said) + "\n");
    process.exit(said.error ? 1 : 0);
}
if (process.argv[2] === "watch") {
    const pid = +process.argv[3], every = +(process.argv[4] ?? 500), alive = () => { try { process.kill(pid, 0); return true; } catch { return false; } };
    process.stdin.on("end", () => process.exit(0)).on("error", () => process.exit(0)).resume();
    for (let n = 0; alive(); n++) {
        await sleep(every);
        const t = (n * every) / 1000, wave = (period, at) => Math.sin((2 * Math.PI * t) / period + at);
        const gpu = 62 + 30 * wave(11, 0) + 6 * wave(1.7, 1), cpu = 24 + 12 * wave(17, 2) + 4 * wave(2.3, 0), drive = n % 23 < 3 ? (1.6e9 * (1 + wave(5, 0))) / 2 : 0;
        const made = { gpu: +Math.max(0, Math.min(100, gpu)).toFixed(1), cpu: +Math.max(0, cpu).toFixed(1), drive: Math.round(drive), ...WATCH };
        process.stdout.write(JSON.stringify(process.env.FAKE_LOG ? Object.fromEntries(Object.keys(made).map(k => [k, null])) : made) + "\n");
    }
    process.exit(0);
}
// The engine's `make RECIPE IN OUT` (engine/src/make.rs): with FAKE_MAKE_MS set, three tensors' lines ("[i/3] NAME") over
// that many ms, as the engine says them while it makes a file, then OUT written with a few bytes that are not the file's,
// so that the check after the make fails as one from another source would. Without it, nothing is made.
if (process.argv[2] === "make" && process.env.FAKE_MAKE_MS) {
    const fs = await import("node:fs");
    for (let i = 1; i <= 3; i++) { await sleep(+process.env.FAKE_MAKE_MS / 3); console.log(`[${i}/3] blk.${i}.ffn_down_exps.weight`); }
    fs.writeFileSync(process.argv[5], "made by the scripted engine");
    console.log("made 3 tensors, 27 bytes");
    process.exit(0);
}
if (process.argv[2] === "inspect") {
    const args = process.argv.slice(3), flag = name => (args.includes(name) ? args[args.indexOf(name) + 1] : null), fs = await import("node:fs");
    await sleep(+(process.env.FAKE_INSPECT_MS ?? 0));
    const model = args[0], text = fs.readFileSync(model, "utf8"), name = model.split(/[\\/]/).pop().replace(/\.gguf$/, "");
    if (text.startsWith("not gguf")) { console.log(JSON.stringify({ ok: false, file: model, name, errors: [`${model}: it is not a GGUF file`], warnings: [] })); process.exit(1); }
    const ple = flag("--ple") ? { status: "from --ple", file: flag("--ple"), type: "IQ4_NL" } : text.startsWith("no-table") ? { status: "missing" } : { status: "in the model's file", file: model, type: "Q8_0" };
    const asked = args.includes("--no-mtp") ? "off" : flag("--mtp") === "default" ? "default" : flag("--mtp") ? "custom" : "none";
    const mtp = { mode: asked, file: asked === "custom" ? flag("--mtp") : null, type: asked === "custom" ? "Q4_0" : null, own_layer: false, refused: asked === "default" ? [{ file: model, why: "its head is Q4_K, where the head's kernels read Q4_0 or Q8_0" }] : [] };
    const errors = ple.status === "missing" ? [`${model} has no per_layer_token_embd.weight, the model's n-gram (engram, PLE) table: give it with --ple FILE`] : [];
    const repacked = [{ tensors: "attn_q.weight", count: 1, from: ["Q4_K"] }, { tensors: "attn_q.weight", count: 1, from: ["Q6_K"] }];
    console.log(JSON.stringify({ ok: !errors.length, file: model, name, architecture: "qwen4exp", general_name: name, types: { Q4_K: 2 }, gb: 0.01, shape: { width: 2048, layers: 40, experts: 256, used: 8 },
        family: text.startsWith("flash") ? "Qwen3.8-Flash-Next" : "Qwen4-35B-A3B", ple, repacked_q8_0: repacked, mtp, ...(flag("--vision") && { vision: { file: flag("--vision"), fits: true } }), errors,
        warnings: ["repacked in Q8_0 as they load, 2 tensors the engine has no product for in their file's packing there: 2 attn_q.weight (Q4_K, Q6_K)"] }));
    process.exit(errors.length ? 1 : 0);
}
