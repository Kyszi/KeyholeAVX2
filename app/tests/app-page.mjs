// The check of the Keyhole app's screens (app/web/screens and the bars around them) in a real browser without a
// window: this PC's Edge or Chrome, headless (browser.mjs), with the real host in app mode over a scratch copy of the
// launch scripts and the scripted engine in the engine's place (app/tests/scratch.mjs). No model, no outside request.
//
//   node app/tests/app-page.mjs [--shots DIR]     with --shots, pictures of each screen in both looks go to DIR
import assert from "node:assert";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { WINDOWS } from "../common.mjs";
import { ramMost } from "../fit.mjs";
import { start } from "../host/start.mjs";
import { LATEST } from "../host/updates.mjs";
import { store } from "../settings.mjs";
import { gitBash } from "../tools/run.mjs";
import { open } from "./browser.mjs";
import { MODEL_FILES, removed, scratch, sparse } from "./scratch.mjs";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const shots = process.argv.includes("--shots") ? path.resolve(process.argv[process.argv.indexOf("--shots") + 1]) : "";
const box = await scratch("keyhole-app-page-");
process.env.FAKE_LOAD_MS = "2500"; // long enough to see the shelf fill

/** In the page: each text's contrast with the ground it stands on (the nearest one that is not see-through), as WCAG counts it. */
const contrast = selectors => `(() => {
    const light = c => { const [r, g, b] = c.map(v => (v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
    const parts = s => { const n = s.match(/[\\d.]+/g).map(Number); return n.length > 3 ? n : [...n, 1]; };
    const ground = node => { for (; node; node = node.parentElement) { const c = parts(getComputedStyle(node).backgroundColor); if (c[3] > 0.99) return c; } return [255, 255, 255, 1]; };
    return ${JSON.stringify(selectors)}.flatMap(selector => [...document.querySelectorAll(selector)].filter(n => n.getClientRects().length).slice(0, 3).map(node => {
        const [a, b] = [light(parts(getComputedStyle(node).color)), light(ground(node))].sort((x, y) => y - x), ratio = (a + 0.05) / (b + 0.05);
        return ratio >= 4.5 ? "" : selector + ": " + ratio.toFixed(2);
    })).filter(Boolean);
})()`;
const START = [".screen h1", ".lede", ".screen h2", ".field-row > span", "[data-name=file]", ".file-facts .muted", ".fit", ".tag", ".mode-one > b", ".mode-one .faint", ".mode-says", ".segments button", ".hint-line",
    ".path", ".spread-legend", ".spread-legend b", ".spread-source", ".spread-source .fit", ".go-words", ".btn.primary", ".pc-sum", ".pc-sum .link", ".setting-name", ".unit", ".all-settings", ".all-settings .link", ".place", ".top-state .state"];
const NONE = [".screen h1", ".screen h2", ".card .muted", ".path", ".btn.primary", ".pc-sum", ".pc-sum .link", ".place", ".top-state .state"];
const SETTINGS = [".screen h1", ".lede", ".screen h2", ".setting-name", ".setting-label", ".setting-says", ".setting-about", ".setting-about .more", ".next-start", ".setting-was", ".setting-was .reset", ".setting select", ".setting .switch span", ".unit", ".setting .path",
    ".settings-count", ".settings-for", ".settings-for b", ".settings-find input", ".fold-name", ".fold-note", "mark", ".btn"];
const SIDE = [".side h2", ".side .panel-state", ".side .run-model", ".side .run-mode", ".side .run-file", ".side .stat b", ".side .stat span", ".side .run-pill", ".side .speed .big", ".side .legend", ".side .tile-head", ".side .tile-under", ".side .picks-words", ".side .pc-line"];
/** The Start card's experts' row: its legend's three counts, VRAM, RAM and the drive, each with its words. */
const SPREAD = `[...document.querySelectorAll("[data-name=spread] [data-tier]")].map(s => s.textContent)`;
const SPREAD_OK = t => [/^VRAM [\d,]+( · [\d,]+ at \d+k full)?$/, /^RAM [\d,]+( · \d+ GB (locked|not locked))?$/, /^Drive [\d,]+( · .+)?$/].map((rule, i) => rule.test(t[i]));
const PLACES = `[...document.querySelectorAll(".place")].map(b => b.querySelector(".place-name").textContent)`;
/** The Start page's list of the files on this PC: each model's name and its files there, in the list's order. */
const LISTED = `[...document.querySelectorAll("[data-name=file] optgroup")].map(g => [g.label, [...g.querySelectorAll("option")].map(o => o.value)])`;
/** The chosen file's modes as the Start page offers them: each one's name, whether it is chosen, and what it does. */
/** The chosen file's modes as the Start card offers them: each one's name, whether it is chosen, and whether the line
 *  under them says what the chosen one does; a file of one mode has its name alone, chosen. */
const MODES = `(() => { const pick = document.querySelector("[data-name=mode]"), says = pick.querySelector(".mode-says").textContent.length > 20, one = pick.querySelector(".mode-one > b");
    return one ? [[one.textContent, true, says]] : [...pick.querySelectorAll(".segments button")].map(b => [b.firstChild.textContent, b.getAttribute("aria-pressed") === "true", says]); })()`;
const field = name => `document.querySelector('[data-name=${name}]')`;
const clickText = (selector, words) => `[...document.querySelectorAll(${JSON.stringify(selector)})].find(b => b.textContent.startsWith(${JSON.stringify(words)})).click()`;
/** "look again" under the Start page's or the Models screen's summary of this PC, once a look under way (the link says
 *  "looking…" until it ends: a change of the models' folder or a click before starts one) has ended. */
const lookAgain = async () => {
    await page.until(`[...document.querySelectorAll(".pc-sum .link")].some(b => b.textContent.startsWith("look again"))`, "the link to look again");
    await page.run(clickText(".pc-sum .link", "look again"));
};

process.chdir(box.work);
// The SHA-256 the host keeps of files whose release it must know (app/models/download.mjs, beside the settings), seeded
// with the drafting head's earlier release for the head's file at its size and this time of writing: section 7 puts
// such a file in place.
const HEAD_TIME = 1764547200; // 2025-12-01, in seconds
fs.writeFileSync(path.join(path.dirname(box.settings), "sums.json"), JSON.stringify({ [path.join(box.home, "models", "Qwen4-35B-A3B-GGUF", "mtp-Qwen4-35B-A3B-Q8_0.gguf")]:
    { stamp: `2006805984 ${HEAD_TIME * 1000}`, sha256: "397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89" } }));
// GitHub, faked (host/updates.mjs): the launch's one question is answered late, when section 8b lets it; every question is kept.
const github = { asked: [] };
const answered = new Promise(resolve => (github.answer = resolve));
const fetch = async (url, init) => {
    github.asked.push([url, init?.headers]);
    await answered;
    const r = { tag_name: "v9.9.9", draft: false, prerelease: false, html_url: "https://github.com/iTroy0/Keyhole/releases/tag/v9.9.9",
        body: "## Faster replies\n\n- **Writing** is quicker.\n- See [the notes](https://github.com/iTroy0/Keyhole). <img src=x onerror=\"document.title='owned'\">\n\n```bash\nnpm test\n```",
        assets: [{ name: "Keyhole-9.9.9-linux-x64.tar.gz", browser_download_url: "https://github.com/iTroy0/Keyhole/releases/download/v9.9.9/Keyhole-9.9.9-linux-x64.tar.gz", size: 10 }] };
    return new Response(JSON.stringify(WINDOWS ? r : [r]), { status: 200 });
};
// This PC's network adapters as the app reads them (app/engine/lan.mjs), scratch ones: a home network's cable, Hyper-V's
// switch for WSL and a VPN's tunnel, so that the pictures show the addresses other devices are let in at, and not.
const nic = (address, mac) => ({ address, netmask: "255.255.255.0", family: "IPv4", mac, internal: false, cidr: `${address}/24` });
const nics = () => ({ Ethernet: [nic("192.168.1.23", "9c:6b:00:01:02:03")], "vEthernet (WSL (Hyper-V firewall))": [nic("172.24.32.1", "00:15:5d:01:02:03")],
    Tailscale: [nic("100.101.102.103", "00:00:00:00:00:00")] });
// The app's last run, as one that did not close leaves it (app/logs.mjs, `lastRun`): its log kept under results/cache/logs.
// What the page opens on this PC is noted here, in place of Explorer.
const crashLog = path.join(box.repo, "results", "cache", "logs", "app-2026-12-18-120000.log"), shownLogs = [];
fs.mkdirSync(path.dirname(crashLog), { recursive: true });
fs.writeFileSync(crashLog, "app: the host ends on a failure that nothing caught\n");
const host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true, window: true,
    claudeConfig: path.join(box.home, "claude.json"), app: { repo: box.repo, bash: gitBash(), settings: store(box.settings), engine: box.engine, fetch, nics,
        crashed: { since: Date.now() - 3600e3, log: crashLog }, shows: (target, file) => shownLogs.push([target, file]) } }); // no Claude Code configuration: no MCP server to choose
const page = await open(host.url + "/", box.home, { width: 1240, height: 900 });
const shot = async name => { if (shots) await page.shot(path.join(shots, name + ".png")); };
const look = async which => { await page.run(`document.documentElement.dataset.theme = "${which}"`); await sleep(350); };
const pick = (name, value) => page.run(`(() => { const b = document.querySelector('[data-name=${name}] [data-name="${name}-${value}"]'); if (b) return b.click(); const n = ${field(name)}; n.value = "${value}"; n.dispatchEvent(new Event("change")); })()`); // a card's choice (clicked, as by a person), a list's, or a number typed
const CHOSEN = `document.querySelector("[data-name=mode] [aria-pressed=true]")`, CHOSEN_WORD = `${CHOSEN}?.dataset.name.slice(5)`; // the mode chosen, of two or more
const asHost = (route, body) => page.run(`fetch(${JSON.stringify(route)}, { method: "POST", headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole"), "content-type": "application/json" }, body: ${JSON.stringify(JSON.stringify(body))} }).then(r => r.status)`);
try {
    if (shots) fs.mkdirSync(shots, { recursive: true });

    // 1. No engine runs and no model file is on this PC: the Start page is what the window shows, its place in the left
    // bar marked, the right bar folded away and the top bar saying so; in place of the choices, "No models detected" and
    // a way to the Models screen, with the card of a model of one's own under it; this PC in one line; no opening
    // sentence and no Start of the catalog's. Of what is not fine, only the model files are checked: the rest (RAM, the GPU)
    // is this PC's own, and a CI runner's 16 GB of RAM is not fine where a PC of 32 GB is.
    await page.until(`document.querySelector(".screen:not([hidden]) h1")?.textContent === "Start the engine" && ${field("go-models")}`, "the Start page");
    await page.until(`/^This PC: \\d+ of \\d+ fine/.test(document.querySelector(".pc-sum")?.textContent ?? "")`, "the look at this PC");
    // 0. The app's last run ended without closing: the Start page says so at its top, with where its log is kept, Open the
    // log (which opens that file on this PC) and Dismiss, which puts the notice away.
    assert.match(await page.run(`${field("crashed")}.textContent`), /^Keyhole ended last time without closing \(it had started .+\)\. Its log is kept as results[\\/]cache[\\/]logs[\\/]app-2026-12-18-120000\.log\. Open the log Dismiss$/);
    assert.deepStrictEqual(await page.run(contrast(['[data-name="crashed"]', '[data-name="crashed"] .link', '[data-name="crashed"] code'])), []);
    await shot("0-start-crashed-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(['[data-name="crashed"]', '[data-name="crashed"] .link', '[data-name="crashed"] code'])), []);
    await shot("0b-start-crashed-light");
    await look("dark");
    await page.run(`${field("open-last-log")}.click()`);
    await page.until(`true`, "a moment");
    for (let i = 0; i < 40 && !shownLogs.length; i++) await sleep(50);
    assert.deepStrictEqual(shownLogs, [[crashLog, true]]);
    await page.run(`${field("crash-seen")}.click()`);
    await page.until(`!${field("crashed")}`, "the notice put away");
    assert.deepStrictEqual(await page.run(`[${PLACES}, document.querySelector(".place[aria-current=page]").textContent, document.querySelector(".top-state .state").textContent, document.querySelector(".top-state .lamp").className,
        document.body.classList.contains("no-side"), getComputedStyle(document.querySelector(".side")).display, [...document.querySelectorAll(".screen h2")].map(h => h.textContent), ${field("go-models")}.textContent,
        !!${field("start")}, !!${field("file")}, document.querySelectorAll(".screen-head .lede").length, document.querySelector(".pc-sum").textContent.replace(/\\d+ of \\d+/, "N of M").replace(/not fine: [^·]*·/, m => m.includes("the model files") ? "not fine: the model files ·" : m)]`),
        [["Chat", "Engine", "Models", "Settings"], "Engine", "Not running", "lamp idle", true, "none", ["No models detected", "Use own model"], "Go to Models", false, false, 0, "This PC: N of M fine; not fine: the model files · look again"]);
    assert.deepStrictEqual(await page.run(contrast(NONE)), []);
    await shot("1-start-none-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(NONE)), []);
    await look("dark");
    await page.run(`${field("go-models")}.click()`);
    await page.until(`document.querySelector(".place[aria-current=page]")?.textContent === "Models" && document.querySelector(".screen h1")?.textContent === "Models"`, "the Models screen from the Start page");
    await page.run(clickText(".place", "Engine"));
    await page.until(`document.querySelector(".place[aria-current=page]")?.textContent === "Engine" && !!document.querySelector(".pc-sum .link")`, "the Start page again");

    // The model files put in place (sparse files of their real sizes: no disk is taken) and their folder named in the
    // settings: a second look finds nothing that is not fine, and the summary is one line. The Start page then lists the
    // files on this PC under their models' names, in the catalog's order; the chosen one (the default mode's file) with
    // its size and packing under it, and its modes, each with what it does; no speed estimate; the shelf in the records'
    // figures for the default mode at the default context; one sentence of what the engine does with the file on this
    // PC; and beside them what this start needs: the effort, the context, the RAM, the folder, a way to all the settings.
    const models = path.join(box.home, "models"), ud = path.join(models, "Qwen4-35B-A3B-UD-GGUF");
    sparse(models, MODEL_FILES);
    assert.strictEqual(await asHost("/api/app/settings", { set: { models } }), 200);
    await lookAgain();
    await page.until(`((t) => /^This PC: \\d+ of \\d+ fine(; not fine: [^·]*)? · look again$/.test(t) && !/the model('s file| files)/.test(t))(document.querySelector(".pc-sum")?.textContent ?? "")`, "a look with every file there");
    await page.until(`${field("file")} && ${field("start")}`, "the files on this PC");
    // The default mode is UD-IQ4_XS's (app/settings.mjs), its one mode said with no choice to make; the context "auto",
    // this file's longest exact one on this PC, until a context is chosen (app.mjs: nothing is settled before a start).
    assert.deepStrictEqual(await page.run(`[${LISTED}, ${field("file")}.value, ${MODES}, document.querySelectorAll("[data-name=mode] input").length, document.querySelector(".file-facts .muted").textContent, document.querySelector(".segments [aria-pressed=true]").textContent,
        /tok\\/s/.test(document.querySelector(".choose").textContent), /^Auto: \\d+k tokens$/.test(document.querySelector("[data-name=context]").selectedOptions[0]?.textContent ?? "")]`),
        [[["Qwen4-35B-A3B", ["Qwen4-35B-A3B-UD-IQ4_XS"]], ["Qwen3.8-Flash-Next", ["Qwen3.8-Flash-Next-IQ4_NL"]]], "Qwen4-35B-A3B-UD-IQ4_XS",
            [["Exact", true, true]], 0, "32 GB · experts IQ4_XS and Q4_K, the rest Q8_0, Q6_K and Q5_K", "medium", false, true]);
    // The experts' row's word on the drive by this PC's defaults (app/fit.mjs), and the two tags of the records where it has them.
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll(".spread-source .fit")].every(m => /^(Fits this PC: no token reads the drive\\. |Reads up to \\d+ GB from the drive\\. |Needs \\d+ GB more RAM to load\\. )$/.test(m.textContent)), [...document.querySelectorAll(".file-facts .tag.good")].every(t => /^(fastest|nearest the 8-bit file)$/.test(t.textContent))]`), [true, true]);
    assert.deepStrictEqual(SPREAD_OK(await page.run(SPREAD)), [true, true, true]);
    // The experts' row and the Models screen's panel of the same file say the same count: one reckoning (app/fit.mjs).
    const atStart = /^VRAM ([\d,]+)/.exec((await page.run(SPREAD))[0])?.[1];
    await page.run(clickText(".place", "Models"));
    await page.until(`document.querySelector("[data-panel='Qwen4-35B-A3B-UD-IQ4_XS'] .panel-fit")`, "the file's panel");
    assert.strictEqual(await page.run(`[...document.querySelectorAll(".panel-fit .line")].find(l => l.firstChild.textContent === "Experts in VRAM").lastChild.textContent.split(" of ")[0]`), atStart);
    await page.run(clickText(".place", "Engine"));
    await page.until(`${field("start")}`, "the Start page again");
    // The RAM's row beside the list, its field showing this PC's figure for the file while it is "auto", then pictures and
    // the mode's LoRA adapter (Qwen4-35B-A3B's here); no other setting on the Start page, and a link to them all.
    // The figure comes once this PC is read (pc.mjs), which on Linux asks the engine for its GPU and can take 10 s.
    await page.until(`/^\\d+$/.test(${field("ramGb")}.value)`, "this PC's RAM in its field");
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll(".form .setting")].map(r => r.dataset.key), /^\\d+$/.test(${field("ramGb")}.value), ${field("ramGb")}.closest(".setting").querySelector(".setting-name").textContent,
        document.querySelectorAll(".screen .setting-group, .screen .settings-card").length, ${field("all-settings")}.textContent]`), [["ramGb", "vision", "lora35"], true, "RAM", 0, "All settings"]);
    // Before the first start (no load kept): one sentence of what the engine does with the chosen file on this PC.
    assert.match(await page.run(`[...document.querySelectorAll(".screen-head .lede")].map(l => l.textContent).join("|")`),
        /^Qwen4-35B-A3B-UD-IQ4_XS is 32 GB( and this PC's card holds \d+ GB)?: the engine keeps the experts it uses most in VRAM, (more in RAM, and reads the rest from the drive when a token picks them|the others in RAM, so no token reads the drive)\.$/);
    // Its start would go without the drafting head and the vision file, which this PC does not have: a line says what
    // that costs, with a button that downloads them; Start stays in view.
    assert.deepStrictEqual(await page.run(`[document.querySelector(".start-lacks").textContent, ${field("get-extras")}.textContent, ${field("start")}.getBoundingClientRect().bottom <= innerHeight]`),
        ["Starts without the drafting head (replies come slower) or the vision file (the model does not see pictures). Download them, 2.9 GB", "Download them, 2.9 GB", true]);
    // Start in view without scrolling, and every text readable, in both looks.
    assert.ok(await page.run(`${field("start")}.getBoundingClientRect().bottom <= innerHeight`), "Start is in view");
    assert.deepStrictEqual(await page.run(contrast(START)), []);
    assert.deepStrictEqual(await page.run(contrast([".start-lacks", ".start-lacks .link"])), []);
    await shot("1-start-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(START)), []);
    await shot("2-start-light");
    await look("dark");
    // Another file, Flash-Next's: its two modes, each with what it does; the mode of the same name as the one chosen is kept.
    await pick("file", "Qwen3.8-Flash-Next-IQ4_NL");
    await page.until(`${field("file")}.value === "Qwen3.8-Flash-Next-IQ4_NL" && ${CHOSEN}`, "Flash-Next chosen");
    assert.deepStrictEqual(await page.run(`[${MODES}, ${CHOSEN_WORD}, document.querySelector(".file-facts .muted").textContent]`),
        [[["Never waiting", false, true], ["Exact", true, true]], "qwen-exact", "102 GB · experts IQ4_NL, the rest Q8_0 and IQ4_NL"]);
    await shot("2b-start-flash-dark");

    // 2. Another mode and context: the experts' row is the file's at that context, whichever mode, and the
    // Settings screen shows that mode's settings, the groups most used in view and those few change folded under Advanced
    // (none of them changed), and folds the other modes' settings.
    await pick("mode", "qwen-exact");
    await pick("context", 131072);
    const exactAt = await page.run(SPREAD);
    assert.deepStrictEqual(SPREAD_OK(exactAt), [true, true, true]);
    await page.run(`${field("all-settings")}.click()`);
    await page.until(`document.querySelector(".settings-screen")`, "the Settings screen");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".place[aria-current=page]").textContent, [...document.querySelectorAll(".settings-screen > .setting-cards > .setting-group h2")].map(h => h.textContent),
        [...document.querySelectorAll(".settings-screen > details.advanced .setting-group h2")].map(h => h.textContent), document.querySelector("details.advanced").open,
        document.querySelector(".settings-for b").textContent, document.querySelector(".others").open, /^\\d+ settings for other modes$/.test(document.querySelector(".others summary").textContent), /^\\d+ settings$/.test(document.querySelector(".settings-count").textContent),
        document.querySelector("[data-name=tune-state]").textContent, document.querySelector("[data-name=tune-go]").disabled]`),
        ["Settings", ["Chat", "Memory", "Files and port", "Replies", "Window", "Updates", "This card"], ["Exact mode", "Making room", "Further switches"], false, "Qwen3.8-Flash-Next-IQ4_NL, exact", false, true, true,
            "A tune is of Qwen4-35B-A3B's files: this one takes its maker's shapes.", true]); // "Tune this card" is for every start; Flash-Next's files take their maker's shapes
    await page.run(clickText(".place", "Engine"));
    await page.until(`${field("start")}`, "the Start page again");
    await pick("context", 65536);
    assert.deepStrictEqual(SPREAD_OK(await page.run(SPREAD)), [true, true, true]);
    await pick("mode", "qwen");
    await pick("context", 131072);
    assert.deepStrictEqual(await page.run(SPREAD), exactAt); // the file's experts at this context, as for its exact mode
    await shot("3-start-131072-dark");
    // A context of 524,288 for the 35B file's exact mode: its option says where the old keys and values go, and the RAM's
    // figure and the shelf follow the context chosen here, before a start (app/fit.mjs, `fitsAt`).
    await pick("file", "Qwen4-35B-A3B-UD-IQ4_XS");
    await page.until(`${field("file")}.value === "Qwen4-35B-A3B-UD-IQ4_XS" && document.querySelector("[data-name=mode] .mode-one")`, "the 35B file, its one mode");
    const AUTO_RAM = `+(/Auto on this PC: (\\d+) GB/.exec(document.querySelector("#says-ramGb")?.textContent ?? "")?.[1] ?? NaN)`;
    await pick("context", 262144);
    const at262 = await page.run(AUTO_RAM);
    await pick("context", 524288);
    assert.deepStrictEqual(await page.run(`[document.querySelector("[data-name=context]").selectedOptions[0]?.textContent, / GB of the RAM locked: the old positions' keys and values/.test(document.querySelector(".spread-source")?.textContent ?? ""), ${AUTO_RAM} >= ${at262}]`),
        ["512k tokens (16-bit keys, old ones in RAM)", true, true]);
    await pick("file", "Qwen3.8-Flash-Next-IQ4_NL");
    await page.until(`${field("file")}.value === "Qwen3.8-Flash-Next-IQ4_NL" && ${CHOSEN}`, "Flash-Next chosen again");

    // Measure this PC (app/bench.mjs), folded under the choices: the IQ4_XS file here, measured by the scripted engine's
    // runs; the verdict above the numbers, the numbers beside the reference PC's (no drafting head here: no tokens a
    // pass), where the time goes folded under them; Share opens GitHub's form, filled in; Save writes the report into the
    // Downloads folder (here the scratch home's). While it runs, its line says what each run does as the engine says it:
    // the model loading, then the run itself, with the seconds each has taken. Measured again, the card says what the
    // last measurement gave (kept beside the settings) and what changed since.
    const BENCH = `document.querySelector('[data-name="bench"]')`;
    assert.deepStrictEqual(await page.run(`[${BENCH}.open, ${BENCH}.querySelector(".mono")?.textContent, ${BENCH}.querySelector('[data-name="bench-go"]').textContent]`),
        [false, "Qwen4-35B-A3B-UD-IQ4_XS", "Measure"]);
    await page.run(`${BENCH}.querySelector("summary").click()`);
    process.env.FAKE_RUN_MS = "3000"; // each run's load 1.5 s, and as long again for the run itself
    await page.run(`${BENCH}.querySelector('[data-name="bench-go"]').click()`);
    const benchSays = `${BENCH}.querySelector('[role="status"]')?.textContent ?? ""`;
    await page.until(`/^Run 1 of 3: loading the model… \\d+ s$/.test(${benchSays})`, "the first run's load");
    await page.until(`/^Run 1 of 3: reading the code prompt and writing its reply of 3,000 tokens… \\d+ s$/.test(${benchSays})`, "the first run");
    await page.until(`/^Run 2 of 3: loading the model again… \\d+ s$/.test(${benchSays})`, "the second run's load");
    await page.until(`/^Run 2 of 3: reading a tool's result, 300 tokens at a time… \\d+ s$/.test(${benchSays})`, "the second run");
    await page.until(`/^Run 3 of 3: loading the model again… \\d+ s$/.test(${benchSays})`, "the third run's load");
    await page.until(`/^Run 3 of 3: reading a long prompt of 16,384 tokens… \\d+ s$/.test(${benchSays})`, "the third run");
    delete process.env.FAKE_RUN_MS;
    await page.until(`!!${BENCH}.querySelector(".bench-table")`, "the measurement's numbers");
    assert.deepStrictEqual(await page.run(`[...${BENCH}.querySelectorAll(".bench-table tbody tr")].map(r => [...r.cells].map(c => c.textContent))`),
        [["Writing, tok/s", "250.0", "291.0"], ["Tokens a pass", "–", "4.22"], ["Reading the prompt, tok/s", "967.1", "841.3"], ["A tool's result, tok/s", "857.1", "1,485.0"],
            ["A long read, tok/s", "11,702.9", "2,088.1"], ["Experts in VRAM", "6,305", "6,386"]]);
    // The verdict's main limit depends on this PC's GPU and on what other programs hold of it: its headline does not.
    assert.match(await page.run(`${BENCH}.querySelector('[data-name="bench-verdict"]')?.textContent ?? ""`), /^Writing 250\.0 tok\/s, 86% of the reference PC\. /);
    assert.deepStrictEqual(await page.run(`[${BENCH}.querySelector('[data-name="bench-where"]').open, ${BENCH}.querySelectorAll('[data-name="bench-where"] li').length >= 5, !!${BENCH}.querySelector('[data-name="bench-last"]')]`), [false, true, false]);
    const share = new URL(await page.run(`${BENCH}.querySelector('[data-name="bench-share"]').href`));
    assert.deepStrictEqual([share.origin + share.pathname, share.searchParams.get("template"), /^Benchmark: .+, IQ4_XS, Keyhole \d+\.\d+\.\d+$/.test(share.searchParams.get("title")), share.searchParams.get("body").includes("| **250.0** | 291.0 |")],
        ["https://github.com/iTroy0/Keyhole/issues/new", "benchmark.md", true, true]);
    const homes = { USERPROFILE: process.env.USERPROFILE, HOME: process.env.HOME };
    Object.assign(process.env, { USERPROFILE: box.home, HOME: box.home });
    fs.mkdirSync(path.join(box.home, "Downloads"), { recursive: true });
    await page.run(`${BENCH}.querySelector('[data-name="bench-save"]').click()`);
    await page.until(`/^Saved: /.test(${BENCH}.querySelector(".connect-act .small.muted")?.textContent ?? "")`, "the report saved");
    for (const [k, v] of Object.entries(homes)) if (v === undefined) delete process.env[k]; else process.env[k] = v;
    const benchFile = fs.readdirSync(path.join(box.home, "Downloads")).find(f => /^Keyhole-benchmark-.+\.md$/.test(f));
    assert.ok(benchFile && fs.readFileSync(path.join(box.home, "Downloads", benchFile), "utf8").startsWith("# Benchmark: "), benchFile);
    // Measured again: the last result kept, the same speed.
    await page.run(`${BENCH}.querySelector('[data-name="bench-go"]').click()`);
    await page.until(`/^Last time, .+: writing 250\\.0 tok\\/s \\(Keyhole [\\d.]+.*\\)\\. About the same now\\.$/.test(${BENCH}.querySelector('[data-name="bench-last"]')?.textContent ?? "")`, "the last measurement's line");
    assert.ok(fs.existsSync(path.join(path.dirname(box.settings), "benchmarks.json")), "the results kept beside the settings");
    // Its pictures with the card in view, in both looks, then with where the time goes unfolded; the screen's scroll as it was.
    if (shots) {
        const was = await page.run(`(() => { let el = ${BENCH}; while (el && el.scrollHeight <= el.clientHeight) el = el.parentElement; const top = el?.scrollTop ?? 0; ${BENCH}.scrollIntoView({ block: "start" }); return top; })()`);
        for (const [open, name] of [[false, "2c-bench"], [true, "2c-bench-where"]]) {
            if (open) await page.run(`${BENCH}.querySelector('[data-name="bench-where"] summary').click()`);
            await shot(name);
            await look("light");
            await shot(name + "-light");
            await look("dark");
        }
        await page.run(`${BENCH}.querySelector('[data-name="bench-where"] summary').click()`);
        await page.run(`(() => { let el = ${BENCH}; while (el && el.scrollHeight <= el.clientHeight) el = el.parentElement; if (el) el.scrollTop = ${was}; })()`);
    }
    await page.run(`${BENCH}.querySelector("summary").click()`);

    // Tune for this card (screens/tune.js), the card a scripted one of no known family, never tuned (fake.mjs, `tuneFile`):
    // the Start page's line under the IQ4_XS file, which leads to the Settings screen's card, a tune from there with its
    // progress and its verdict, Share; the line then says tuned; the row: the state from the tune file's entry, Forget
    // asked on the line, a refusal on the battery.
    const tuneFile = path.join(box.home, "tune.json"), TUNE_LINE = `document.querySelector("[data-name=tune-line]")?.textContent ?? ""`;
    fs.writeFileSync(tuneFile, JSON.stringify({ untuned: "none", driver: "D2" }));
    Object.assign(process.env, { FAKE_TUNE: tuneFile, FAKE_TUNE_MS: "2500", KEYHOLE_TEST_BATTERY: "0" });
    await pick("file", "Qwen4-35B-A3B-UD-IQ4_XS");
    await lookAgain();
    await page.until(`${TUNE_LINE} === "Tune for this card \u00b7 not tuned yet: a few minutes may make it faster."`, "the Start page's tune line");
    await shot("2d-tune-offer");
    await page.run(`document.querySelector("[data-name=tune-line] [data-name=tune-card]").click()`);
    await page.until(`document.activeElement?.closest(".kind-tune") && document.activeElement.dataset.name === "tune-go"`, "the Settings screen's card, its Tune focused");
    await page.run(`document.querySelector(".kind-tune [data-name=tune-go]").click()`);
    const TUNE_SAYS = `document.querySelector("[data-name=tune-progress]")?.textContent ?? ""`;
    await page.until(`/^Searching: kernel \\d+ of 106Stop$/.test(${TUNE_SAYS})`, "the search's progress");
    await page.until(`/^Deciding: token [\\d,]+ of 14,070Stop$/.test(${TUNE_SAYS})`, "the verdict's progress");
    await shot("2d-tune-run");
    await page.until(`document.querySelector("[data-name=tune-verdict]")`, "the tune's verdict");
    const tuneShare = new URL(await page.run(`document.querySelector("[data-name=tune-share]").href`));
    assert.deepStrictEqual([await page.run(`document.querySelector("[data-name=tune-verdict] p").textContent`), tuneShare.searchParams.get("template"), /^Tune result: AMD Radeon RX 7900 GRE, IQ4_XS, Keyhole /.test(tuneShare.searchParams.get("title"))],
        ["Tuned. Kept: writing +3.1% (noise 0.3%), reading +0.6% (noise 0.4%) of the GPU's time saved.", "tune.md", true]); // the engine's sentence, as it gave it
    await shot("2d-tune-verdict");
    await page.run(`document.querySelector("[data-name=tune-done]").click()`);
    const TUNE_STATE = `document.querySelector("[data-name=tune-state]").textContent`, today = `new Date(new Date().toISOString().slice(0, 10) + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "long" })`;
    await page.run(clickText(".place", "Engine"));
    await page.until(`${TUNE_LINE} === "Tune for this card \u00b7 tuned on " + ${today} + "."`, "the line: this card is tuned");
    await page.run(`${field("all-settings")}.click()`);
    // The row as the tune's last look left it: a look runs again once the tune ends (app/tune.mjs), so wait for its word.
    await page.until(`document.querySelector("[data-name=tune-state]")?.textContent.startsWith("Tuned on ") && !document.querySelector(".kind-tune [data-name=tune-forget]").disabled`, "the Settings screen's tune row");
    assert.deepStrictEqual(await page.run(`[${TUNE_STATE}, "Tuned on " + ${today} + ", driver D2: writing +3.1%, reading +0.6% of the GPU's time.", ...["tune-go", "tune-recheck", "tune-forget"].map(n => document.querySelector(".kind-tune [data-name=" + n + "]").disabled)]`).then(([a, b, ...rest]) => [a === b, ...rest]),
        [true, false, false, false]);
    await shot("8-settings-tune");
    await page.run(`document.querySelector(".kind-tune [data-name=tune-forget]").click()`);
    await page.until(`/^Forget this card's tune of Qwen4-35B-A3B-UD-IQ4_XS\\? The defaults run from the engine's next start\\. /.test(document.querySelector("[data-name=tune-ask]")?.textContent ?? "")`, "Forget, asked");
    await page.run(`document.querySelector("[data-name=tune-forget-yes]").click()`);
    await page.until(`${TUNE_STATE} === "Not tuned: this card has no tuned kernel shapes for this file yet." && document.querySelector(".tune-said")?.textContent === "This card's tune of Qwen4-35B-A3B-UD-IQ4_XS is forgotten: the defaults run."`, "the tune forgotten");
    assert.deepStrictEqual(await page.run(`["tune-recheck", "tune-forget"].map(n => document.querySelector(".kind-tune [data-name=" + n + "]").disabled)`), [true, true]); // nothing saved to judge or take out
    process.env.KEYHOLE_TEST_BATTERY = "1";
    await page.run(`document.querySelector(".kind-tune [data-name=tune-go]").click()`);
    await page.until(`document.querySelector(".tune-said.bad")?.textContent === "Not tuned: this PC runs on its battery: plug it in first, then tune (on the battery the GPU's clocks are not those it runs at plugged in)."`, "the refusal on the battery");
    process.env.KEYHOLE_TEST_BATTERY = "0";
    await page.run(clickText(".place", "Engine"));
    await page.until(`${field("start")}`, "the Start page after the tune");
    await pick("file", "Qwen3.8-Flash-Next-IQ4_NL");
    await page.until(`${field("file")}.value === "Qwen3.8-Flash-Next-IQ4_NL" && ${CHOSEN}`, "Flash-Next chosen again after the tune");

    // 3. Start: the scripts run, the shelf fills while the model loads, and the load's own line ends it. In the chat
    // meanwhile the top bar and the right bar say so; when the engine answers, the chat is ready.
    await pick("mode", "qwen");
    await pick("context", 32768);
    await page.run(`${field("effort-low")}.click()`);
    process.env.FAKE_DRIVE = "3.08"; // the load says the drive gave it 3.08 GB/s: the side's line of this PC and the look's line then say so
    await page.run(`${field("start")}.click()`);
    await page.until(`document.querySelector(".spread.filling") && /^Loading the model: \\d+ s; about 25 s/.test(document.querySelector(".screen-head .lede")?.textContent ?? "")`, "the shelf to fill"); // no load kept yet: the records' time
    await shot("4-start-loading-dark");
    await page.run(clickText(".place", "Chat"));
    await page.until(`document.querySelector(".top-state .state").textContent === "Loading the model" && /^loading, \\d+ s$/.test(document.querySelector(".side .panel-state").textContent)`, "the bars of a load");
    assert.deepStrictEqual(await page.run(`[document.body.classList.contains("no-side"), document.querySelector(".running-chip").textContent]`), [false, "Qwen3.8-Flash-Next-IQ4_NL·Never waiting·low·32k"]);
    assert.strictEqual(await page.run(`document.querySelector(".empty h1").textContent`), "The model is being loaded"); // and the empty conversation no longer that nothing runs
    await shot("5a-chat-loading-dark");
    await page.until(`document.querySelector(".screen").hidden && document.querySelector(".top-state .state").textContent === "Ready"`, "the chat, ready");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".place[aria-current=page]").textContent, document.querySelector(".folder-chip").textContent]`), ["Chat", path.basename(fs.realpathSync(box.work))]);
    // The speeds' graphs, table and counts are there from the load on, dashes until a request has ended, so that the bar does not move then.
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll(".side .speed-table td.num")].map(td => td.textContent).join(""), document.querySelectorAll(".side .speed-plot").length,
        [...document.querySelectorAll(".side .now .stat")].map(s => [...s.children].map(c => c.textContent).join(" "))]`), ["\u2013".repeat(15), 2, ["\u2013 tokens a pass", "\u2013 drafts kept", "0 requests", "0 written"]]); // this start has a drafting head
    await page.run(`(() => { const box = document.querySelector(".box"); box.value = "Hello"; box.dispatchEvent(new Event("input")); document.querySelector(".send").click(); })()`);
    await page.until(`document.querySelector(".reply")?.textContent.includes("(the script is over)") && document.querySelector(".send")`, "the reply");
    // The right bar: what runs; the context window held; the memory, with where the load put the experts (the scripted
    // engine's figures: 3,589 in VRAM and room for 8,642 in RAM, of Flash-Next's 24,576); this PC's parts, the drive's
    // figure in its hover text, as a plain figure; none of its values cut, none of it a control. The scripted engine's
    // `watch` gives the loads twice a second, so the tiles are headed by the GPU's and the CPU's loads by then.
    await page.until(`!!document.querySelector(".side .pc-line")?.title.includes("Drive:") && document.querySelectorAll(".side .tile-head > b.num").length === 2`, "the load's figures");
    assert.deepStrictEqual(await page.run(`[[document.querySelector(".side .run-mode").textContent, ...[...document.querySelectorAll(".side .run-pill")].map(d => d.textContent).filter(t => t.endsWith("effort"))], [...document.querySelectorAll(".side .tile-head > b:first-child")].map(b => b.textContent),
        [...document.querySelectorAll(".side .tile-under")].map(d => d.textContent), document.querySelector(".side .pc-line").title.split("\\n").find(l => l.startsWith("Drive:")),
        /^[\\d,]+ of 32,768 tokens[\\d,]+ left$/.test(document.querySelector(".side .meter + .legend").textContent), document.querySelectorAll(".side-engine :is(a, button, input, select, [tabindex])").length]`),
        [["Never waiting", "low effort"], ["GPU", "CPU"], ["3,589 experts", "8,642 experts; 12,345 on the drive"], "Drive: 3.08 GB/s at this load", true, 0]);
    assert.deepStrictEqual(await page.run(`[...document.querySelectorAll(".side .pc-line, .side .tile-head span, .side .tile-mem span, .side .run-model, .side .run-file, .side .stat span, .side .legend span")].filter(d => d.scrollWidth > d.clientWidth + 1).map(d => d.textContent)`), []);
    assert.deepStrictEqual(await page.run(contrast(SIDE)), []);
    await shot("5-chat-ready-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(SIDE)), []);
    await shot("5b-chat-ready-light");
    await look("dark");

    // 4. The Engine screen while it runs: its facts, what can be done, the log's last lines. Esc goes back. Restart with
    // other choices offers the Start page with this load's own figures; Stop stops it.
    await page.run(clickText(".place", "Engine"));
    await page.until(`document.querySelector(".log-tail")?.textContent.includes("serving Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002") && [...document.querySelectorAll(".facts dt")].some(d => d.textContent === "Running for")`, "the engine's screen");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".screen h1").textContent, [...document.querySelectorAll(".facts dt")].map(d => d.textContent).slice(0, 6), [...document.querySelectorAll(".screen-head .btn")].map(b => b.textContent)]`),
        ["Engine", ["Mode", "Experts", "Running for", "Context held", "Picks by tier", "Made room"], ["Restart with other choices", "Stop"]]);
    // Each fact a row of the list as wide as the list: no rule of another screen lays them out as its own.
    assert.strictEqual(await page.run(`[...document.querySelectorAll(".facts .fact")].every(f => Math.abs(f.getBoundingClientRect().width - f.parentElement.getBoundingClientRect().width) < 1)`), true);
    assert.match(await page.run(`[...document.querySelectorAll(".facts dd")][1].textContent`), /^3,589 in VRAM, 8,642 in RAM \(locked\), 12,345 on the drive, of 24,576; loaded in [\d.]+ s$/);
    // Its hardware (the loads twice a second, by the scripted engine's `watch`, with the memory) and this PC's parts, as
    // in the side bar.
    assert.deepStrictEqual(await page.run(`[...document.querySelectorAll(".screen .card h2")].map(h => h.textContent).filter(t => /^(Memory|Hardware|This PC)$/.test(t))`), ["Hardware", "This PC"]);
    // A card's name and the note at its other end stand on one line: an empty box put in each lies on its text's line.
    assert.deepStrictEqual(await page.run(`[...document.querySelectorAll(".screen .card-head")].filter(h => h.children[1]).map(h => { const [a, b] = [...h.children].map(part => { const i = document.createElement("i"); i.style.display = "inline-block"; part.append(i); const y = i.getBoundingClientRect().bottom; i.remove(); return y; }); return Math.abs(a - b) < 0.6 ? "" : h.textContent + " " + (a - b); }).join("")`), "");
    // The engine's figures are in one face and of four sizes, whichever card they are in.
    assert.deepStrictEqual(await page.run(`(figures => [new Set(figures.map(s => s.fontFamily)).size, [...new Set(figures.map(s => s.fontSize))].filter(size => !["26px", "15px", "12px", "11px"].includes(size))])([...document.querySelectorAll(".screen .num")].filter(e => e.getClientRects().length && e.textContent).map(e => getComputedStyle(e)))`), [1, []]);
    const ENGINE = [".screen h1", ".lede", ".kpi span", ".kpi b", ".kpi small", ".screen h2", ".fact dt", ".fact dd", ".screen .mem-head", ".screen .mem-under", ".screen .parts dd", ".log-tail", ".card-note", ".btn"];
    assert.deepStrictEqual(await page.run(contrast(ENGINE)), []);
    await shot("6-engine-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(ENGINE)), []);
    await shot("6b-engine-light");
    await look("dark");
    // Nothing on it is wider than its card, down to the narrowest window with two stacks. (The scripted engine's session
    // has no table yet: one of its form, a long session's, stands in for it.)
    await page.resize(985, 860);
    assert.deepStrictEqual(await page.run(`(() => {
        const stack = [...document.querySelectorAll(".screen .stack")].at(-1), card = document.createElement("section");
        card.className = "card";
        card.innerHTML = '<table class="table"><thead><tr>' + ["Context", "Requests", "Tokens", "tok/s", "From VRAM", "Stood in"].map(t => "<th>" + t + "</th>").join("") + '</tr></thead><tbody><tr>' + ["240k to 256k", "105", "104,967", "118.4", "55.9%", "4.6%"].map(t => "<td>" + t + "</td>").join("") + "</tr></tbody></table>";
        stack.append(card);
        const wide = [...document.querySelectorAll(".screen .card")].filter(c => c.scrollWidth > c.clientWidth).map(c => c.textContent.slice(0, 40));
        card.remove();
        return wide;
    })()`), []);
    // Its cards in two stacks, and in a wide window in three, each row of the last two beginning on one line.
    const TOPS = `["speed", "hardware", "pc", "running", "session"].map(part => document.querySelector("[data-part=" + part + "]")?.getBoundingClientRect()).map(r => r && [Math.round(r.left), Math.round(r.top)])`;
    const two = await page.run(TOPS);
    await page.resize(1920, 1040);
    const three = await page.run(TOPS);
    await page.resize(1240, 900);
    const lefts = tops => new Set(tops.filter(Boolean).map(t => t[0])).size;
    assert.deepStrictEqual([lefts(two), lefts(three), new Set([three[0], three[1], three[3]].map(t => t[1])).size], [2, 3, 1], JSON.stringify([two, three]));
    // In a narrow window the right bar can be brought over this screen, and its figures go on: the loads come twice a second.
    await page.resize(900, 860);
    await page.run(`document.querySelector(".side-toggle").click()`);
    const LOADS = `[...document.querySelectorAll(".side .tile-head > b.num")].map(b => b.textContent).join(" ")`, loads = await page.run(LOADS);
    await page.until(`${LOADS} !== ${JSON.stringify(loads)}`, "the figures of the bar over the screen to go on");
    await page.run(`document.querySelector(".side-toggle").click()`);
    await page.resize(1240, 900);
    // Use it from other programs: open until folded; the engine's address, its model and context, and a program's settings,
    // which the engine's figures, drawn again meanwhile, leave open and as chosen. Aider's file is JSON.
    const CONNECT = `document.querySelector('[data-name="connect"]')`, told = () => page.run(`(() => { const c = ${CONNECT};
        return [c.open, [...c.querySelectorAll(".fact dd")].map(d => d.textContent), [...c.querySelectorAll("figure.code code")].map(n => n.textContent)]; })()`);
    assert.strictEqual(await page.run(`${CONNECT}.open`), true);
    await page.run(`document.querySelector('[data-name="connect-continue"]').click()`);
    await sleep(1200);
    const [opened, dds, [yaml]] = await told(), ctx = Number(dds[3].match(/^([\d,]+) tokens/)[1].replace(/,/g, "")), out = Math.floor(ctx / 4), url = dds[1];
    assert.deepStrictEqual([opened, dds[0], dds[2], dds[3]], [true, `${url}/v1`, "scripted", `${ctx.toLocaleString("en-US")} tokens; replies up to ${out.toLocaleString("en-US")}`]);
    assert.match(url, /^http:\/\/127\.0\.0\.1:\d+$/);
    assert.ok(yaml.includes(`    model: scripted\n    apiBase: ${url}/v1\n`) && yaml.endsWith(`contextLength: ${ctx}\n      maxTokens: ${out}`), yaml);
    await page.run(`document.querySelector('[data-name="connect-aider"]').click()`);
    const [, , [shell, metadata]] = await told();
    assert.deepStrictEqual([shell.split("\n")[2], JSON.parse(metadata)], [`aider --model openai/scripted`,
        { "openai/scripted": { max_input_tokens: ctx - out, max_output_tokens: out, max_tokens: out, litellm_provider: "openai", mode: "chat" } }]);
    // OpenCode, with its settings in the scratch folder ($XDG_CONFIG_HOME, which the host reads at each call): set up from
    // the card, its file as OpenCode reads it and the lines shown alike, then taken out by Undo.
    const xdg = process.env.XDG_CONFIG_HOME, settings = path.join(box.home, "xdg", "opencode", "opencode.json");
    process.env.XDG_CONFIG_HOME = path.join(box.home, "xdg");
    await page.run(`document.querySelector('[data-name="connect-opencode"]').click()`);
    await page.until(`!!document.querySelector('[data-name="opencode-set"]')`, "OpenCode's button");
    await page.run(`document.querySelector('[data-name="opencode-set"]').click()`);
    await page.until(`!!document.querySelector('[data-name="opencode-undo"]')`, "OpenCode set up");
    const written = JSON.parse(fs.readFileSync(settings, "utf8")), [, , [lines]] = await told();
    assert.deepStrictEqual([written.model, written.provider.keyhole.options.baseURL, written.provider.keyhole.models.scripted.limit],
        ["keyhole/scripted", `${url}/v1`, { context: ctx, output: out }]);
    assert.deepStrictEqual(JSON.parse(lines), { provider: written.provider, model: written.model });
    await page.run(`document.querySelector('[data-name="opencode-undo"]').click()`);
    await page.until(`!!document.querySelector('[data-name="opencode-set"]')`, "OpenCode's set-up taken out");
    assert.strictEqual(fs.existsSync(settings), false);
    if (xdg === undefined) delete process.env.XDG_CONFIG_HOME;
    else process.env.XDG_CONFIG_HOME = xdg;
    // The network's other devices, let in from the card: its switch is the setting `lan`, off at this start, so the card
    // offers no other device; turned on, the setting is kept and the engine that runs lets them in at once (app.mjs,
    // `switchLan`; the scripted engine answers POST /keyhole/lan as the engine does): no restart, no word of one, and the
    // card has its two places.
    const LAN = `document.querySelector('[data-name="connect-lan"]')`, RESTART = `document.querySelector('[data-name="connect-lan-restart"]')`;
    assert.deepStrictEqual(await page.run(`[${LAN}.checked, !!document.querySelector('[data-name="connect-there"]'), !!${RESTART}, document.querySelector("#connect-lan-says").textContent]`),
        [false, false, false, "Programs on your network's other devices may use the model, with the key shown here."]);
    await page.run(`document.querySelector('[data-name="connect"]').scrollIntoView()`);
    await shot("6c-engine-connect-off-dark");
    await look("light");
    await shot("6c-engine-connect-off-light");
    await look("dark");
    await page.run(`${LAN}.click()`);
    await page.until(`!!document.querySelector('[data-name="connect-there"]')`, "the card for the network's other devices, at once");
    assert.deepStrictEqual([JSON.parse(fs.readFileSync(box.settings, "utf8")).lan, await page.run(`[${LAN}.checked, !!${RESTART}, !!document.querySelector('[data-name="changed"]')]`)],
        [true, [true, false, false]]);
    // Under the switch, this PC's addresses other devices are let in at, and those left closed to them, with why.
    assert.strictEqual(await page.run(`document.querySelector('[data-name="connect-lan-at"]').textContent`),
        "Let in at 192.168.1.23 (Ethernet); not at 172.24.32.1 (a virtual machine's network), or 100.101.102.103 (a VPN's).");
    assert.deepStrictEqual(await page.run(contrast([".connect-lan .switch span", ".connect-lan .small", ".connect-lan-at"])), []);
    await page.run(`document.querySelector('[data-name="connect"]').scrollIntoView()`);
    await shot("6d-engine-connect-on-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast([".connect-lan .switch span", ".connect-lan .small", ".connect-lan-at"])), []);
    await shot("6d-engine-connect-on-light");
    await look("dark");
    assert.deepStrictEqual(await page.run(`[${CONNECT}.open, ${LAN}.checked, !!${RESTART}]`), [true, true, false]);
    // The same for a program on another device: this PC's address in the network, and the key in every program's settings;
    // then this PC's again.
    await page.run(`document.querySelector('[data-name="connect-there"]').click()`);
    await page.until(`/apiKey/.test(document.querySelector('[data-name="connect"] figure.code code')?.textContent ?? "")`, "OpenCode's lines for another device");
    const [, away, [theirs]] = await told(), key = away[4];
    assert.deepStrictEqual([away[0], away[2], away[3], JSON.parse(theirs).provider.keyhole.options], [`${away[1]}/v1`, "scripted", dds[3], { baseURL: `${away[1]}/v1`, apiKey: key }]);
    assert.deepStrictEqual([away[1], /^[A-Za-z0-9_-]{32}$/.test(key), await page.run(`!!document.querySelector('[data-name="opencode-set"]')`)], [`http://192.168.1.23:${box.port}`, true, false]);
    for (const [name, has] of [["cline", `Base URL: ${away[1]}/v1\nAPI Key: ${key}\n`], ["continue", `    apiBase: ${away[1]}/v1\n    apiKey: ${key}\n`], ["aider", `$env:OPENAI_API_KEY = "${key}"`], ["claude", `$env:ANTHROPIC_API_KEY = "${key}"`]]) {
        await page.run(`document.querySelector('[data-name="connect-${name}"]').click()`);
        assert.ok((await told())[2][0].includes(has), name);
    }
    assert.deepStrictEqual(await page.run(contrast([".connect-card .segments button", ".connect-card .small", ".connect-card .fact dd"])), []);
    await page.run(`document.querySelector('[data-name="connect"]').scrollIntoView()`);
    await shot("6e-engine-other-device-dark");
    await look("light");
    await shot("6f-engine-other-device-light");
    await look("dark");
    await page.run(`document.querySelector('[data-name="connect-here"]').click()`);
    await page.until(`document.querySelector('[data-name="connect-here"]').getAttribute("aria-pressed") === "true"`, "the card for this PC again");
    assert.deepStrictEqual((await told())[1], dds);
    // Text selected on the Engine screen holds its drawing (ui/hold.js): the selection stays while the engine's figures
    // move, and the screen is drawn again once it is let go.
    await page.run(`(() => { const n = window.held = document.querySelector('[data-name="connect"] .fact dd span'), r = document.createRange();
        r.selectNodeContents(n); getSelection().removeAllRanges(); getSelection().addRange(r); })()`);
    await sleep(2500);
    assert.deepStrictEqual(await page.run(`[window.held.isConnected, getSelection().toString() === window.held.textContent]`), [true, true]);
    await page.run(`getSelection().removeAllRanges()`);
    await page.until(`!window.held.isConnected`, "the Engine screen drawn again once the selection is let go");
    await page.key("Escape");
    assert.strictEqual(await page.run(`document.querySelector(".screen").hidden`), true);
    await page.run(clickText(".place", "Engine"));
    await page.click("Restart with other choices");
    await page.until(`${field("start")}?.textContent === "Restart with these"`, "the restart's choices");
    // Auto is a choice, not the lack of one: picked after a start at 32,768, it stays through the drawings that follow.
    await pick("context", 0);
    await page.run(`${field("effort-medium")}.click()`);
    assert.match(await page.run(`document.querySelector("[data-name=context]").selectedOptions[0].textContent`), /^Auto: \d+k tokens$/);
    await pick("context", 32768);
    await page.run(`${field("effort-low")}.click()`);
    // The top bar while the engine runs, at widths where the places' words and the running chip both want the room
    // (1,001 to 1,286 pixels drew the chip over Settings): no part over another, and the chip's file name cut with an
    // ellipsis where it must be.
    const OVER = `(() => { const kids = [...document.querySelector(".top").children].filter(e => e.getClientRects().length && e.getBoundingClientRect().width).map(e => e.getBoundingClientRect());
        return kids.some((r, i) => i && r.left < kids[i - 1].right - 0.5); })()`;
    for (const width of [1100, 1050, 1000]) { await page.resize(width, 900); assert.strictEqual(await page.run(OVER), false, `the top bar at ${width} pixels`); }
    await page.resize(1240, 900);
    assert.deepStrictEqual((await page.run(SPREAD)).map((t, i) => [/^VRAM 3,589( · [\d,]+ at 32k full)?$/, /^RAM 8,642 · \d+ GB locked$/, /^Drive 12,345( · .+)?$/][i].test(t)), [true, true, true]); // this load's own line
    // On the Engine screen the right bar folds away while the engine runs, so the middle of the window is about 1,000
    // pixels wide: the files and the choices beside them are two columns, the choices pinned in view while the page
    // scrolls, and the effort's last choice is in view and takes a click.
    assert.deepStrictEqual(await page.run(`(() => {
        const max = ${field("effort-max")};
        max.scrollIntoView({ block: "center" });
        const r = max.getBoundingClientRect(), there = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2), form = document.querySelector(".choose > .form");
        return [getComputedStyle(document.querySelector(".choose")).gridTemplateColumns.split(" ").length, getComputedStyle(form).position, max.contains(there), r.right <= max.closest(".card").getBoundingClientRect().right];
    })()`), [2, "sticky", true, true]);
    // A field being typed in, or a list the person has open, is not drawn away while the engine's figures change.
    await page.run(`(() => { const f = ${field("folder")}; f.focus(); f.value = "D:\\\\half typed"; })()`);
    await sleep(1500);
    assert.deepStrictEqual(await page.run(`[document.activeElement === ${field("folder")}, ${field("folder")}.value]`), [true, "D:\\half typed"]);
    await page.run(`(() => { const f = ${field("folder")}; f.value = f.title; f.blur(); })()`);
    await page.click("Cancel");
    await page.click("Stop");
    await page.until(`document.querySelector(".top-state .state").textContent === "Not running" && ${field("start")}?.textContent === "Start"`, "the stop");
    // The load is kept for this PC: the next Start page shows it for the same choices. The drive's slow figure is not
    // called a fault: the model's file and the model files stay fine (RAM and the GPU are this PC's own).
    assert.match(await page.run(`document.querySelector(".spread-source").textContent`), /Of [\d,]+: this PC's last start of this file, /);
    assert.deepStrictEqual(Object.keys(JSON.parse(fs.readFileSync(path.join(path.dirname(box.settings), "loads.json"), "utf8"))), ["qwen 32768"]);
    await page.until(`((t) => /^This PC: \\d+ of \\d+ fine(; not fine: [^·]*)? · look again$/.test(t) && !/the model('s file| files)/.test(t))(document.querySelector(".pc-sum")?.textContent ?? "")`, "this PC's lines after the load");
    assert.deepStrictEqual(await page.run(`[document.querySelectorAll(".screen-head .lede").length, ${field("start")}.getBoundingClientRect().bottom <= innerHeight]`), [0, true]); // no opening sentence for a returning person; Start in view
    // Before a start, with the switch on, the card says where the network's other devices will reach the engine (app.mjs,
    // `lanNear`): this PC's address in its network and the key, with a word that they may use them once the engine runs.
    await page.until(`!!document.querySelector('[data-name="connect-there"]')`, "the other devices' place before a start");
    assert.strictEqual(await page.run(`document.querySelector('[data-name="connect-lan-at"]').textContent`),
        "Let in at 192.168.1.23 (Ethernet) once the engine runs; not at 172.24.32.1 (a virtual machine's network), or 100.101.102.103 (a VPN's).");
    await page.run(`document.querySelector('[data-name="connect-there"]').click()`);
    await page.until(`!!document.querySelector('[data-name="connect-away-note"]')`, "the other devices' place, chosen");
    const planned = `http://192.168.1.23:${JSON.parse(fs.readFileSync(box.settings, "utf8")).port ?? 8080}`, [, before] = await told();
    assert.deepStrictEqual([before[0], before[1], before[4] === JSON.parse(fs.readFileSync(box.settings, "utf8")).lanKey,
        await page.run(`document.querySelector('[data-name="connect-away-note"]').textContent.startsWith("Other devices can use these once the engine runs. Whoever has the key")`)],
        [`${planned}/v1`, planned, true, true]);
    assert.deepStrictEqual(await page.run(contrast([".connect-card .segments button", ".connect-card .small", ".connect-card .fact dd"])), []);
    await shot("6g-start-other-device-dark");
    await page.run(`document.querySelector('[data-name="connect-here"]').click()`);
    // Swift's IQ4_XS here too, its second part one file with UD-IQ4_XS's (a hard link, as a download of either makes it
    // where the other is here).
    const swift = path.join(models, "Swift-Qwen4-35B-A3B-GGUF"), SWIFT = `document.querySelector("[data-file='Swift-Qwen4-35B-A3B-IQ4_XS']")`;
    sparse(swift, { "Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf": 20516282336 });
    fs.linkSync(path.join(ud, "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"), path.join(swift, "Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf"));
    await page.run(clickText(".place", "Models"));
    await lookAgain();
    // The models' screen: no word of the drive over the models; a tab a model in the catalog's order (a model that uses
    // another's extras by what sets it apart from that one), with a mark on the tab of each model that has a file here.
    const looked = `[...document.querySelectorAll(".pc-sum .link")].some(b => b.textContent.startsWith("look again"))`;
    // One model is shown at a time, and one file or extra of it in the panel: a tab, then a row or an extra's button.
    const family = async id => { await page.run(`document.querySelector("[data-name='family-${id}']").click()`); await page.until(`document.querySelector("[data-name='family-${id}']").getAttribute("aria-pressed") === "true"`, `the model ${id}`); };
    const shown = async id => { await page.run(`(document.querySelector("[data-name='file-${id}']") ?? document.querySelector("[data-name='part-${id}']")).click()`); await page.until(`document.querySelector("[data-panel='${id}']")`, `the panel of ${id}`); };
    const SHOWN = `[document.querySelectorAll(".model tr.file").length, [...document.querySelectorAll(".model tr.file.here b")].map(b => b.textContent), [...document.querySelectorAll(".part.here b")].map(b => b.textContent)]`;
    await page.until(`document.querySelectorAll(".family").length === 5 && document.querySelector("[data-name='family-qwen4-35b-swift'] .check-sign") && ${looked}`, "the models' screen");
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll(".screen .notice")].filter(n => !n.closest(".model")).length, [...document.querySelectorAll(".family")].map(b => [b.title.split(":")[0], b.firstChild.textContent, !!b.querySelector(".check-sign")])]`),
        [0, [["Qwen4-35B-A3B", "Qwen4-35B-A3B", true], ["Qwen4-35B-A3B-GSQ-RCO", "GSQ-RCO", false], ["Qwen4-35B-A3B-Uncensored", "Uncensored", false], ["Swift-Qwen4-35B-A3B", "Swift", true], ["Qwen3.8-Flash-Next", "Qwen3.8-Flash-Next", true]]]);
    // The model shown is the first with a file here: a row a file, under its name within the model, and its file here in
    // the panel under its whole name, with what can be done to it. The picks are files that fit this PC.
    assert.deepStrictEqual(await page.run(`[document.querySelector("[data-name='family-qwen4-35b']").getAttribute("aria-pressed"), ${SHOWN}, document.querySelector(".file-panel h2").textContent, [...document.querySelectorAll(".file-panel .file-tools .btn")].map(b => b.textContent),
        [...document.querySelectorAll(".model-pick .pick-kind")].map(k => k.textContent), document.querySelector(".models-pc").textContent.startsWith("This PC: ")]`),
        ["true", [11, ["UD-IQ4_XS"], []], "Qwen4-35B-A3B-UD-IQ4_XS", ["Check", "Delete"], ["Fastest here", "Nearest the 8-bit file", "Smallest that fits"], true]);
    assert.ok(await page.run(`document.querySelector(".mfiles").getBoundingClientRect().top < innerHeight / 2`), "the table begins in the window's upper half, everything over it in view");
    // In the panel: what an extra gives; for a file made on this PC from another, how it is made, and in its row what it
    // is made from while that is not here; for a file here that shares a part with another file here, which part, with
    // which, and what a delete frees (Delete's title too), and the folder's total counts that part once (155 GB, not
    // 166). A model with a file here says which extras its starts would go without, with a button that downloads them;
    // the uncensored copy's, the GSQ-RCO builds' and Swift's name the stock model's.
    const more = async id => { await shown(id); return page.run(`(() => { const m = document.querySelector(".file-panel .file-more"); return m && [m.querySelector("p").textContent.split(" ").slice(0, 4).join(" "), m.querySelectorAll("p").length]; })()`); };
    const mores = [];
    for (const id of ["mtp-Qwen4-35B-A3B-Q4_0", "mmproj-F16", "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL", "Qwen4-35B-A3B-UD-IQ4_XS"]) mores.push(await more(id));
    await family("flash-next");
    assert.deepStrictEqual(await page.run(SHOWN), [2, ["IQ4_NL"], ["the drafting head", "the vision file"]]);
    mores.push(await more("Qwen3.8-Flash-Next-IQ4_NL"));
    assert.deepStrictEqual(mores, [["A smaller copy of", 2], ["Lets the model see", 1], ["Not downloaded: Keyhole makes", 1], ["Its second part (12", 1], null]);
    const shared = async id => { await shown(id); return page.run(`[document.querySelector(".file-panel .file-shared").textContent, document.querySelector("[data-name='delete-${id}']").title]`); };
    await family("qwen4-35b");
    const ours = await shared("Qwen4-35B-A3B-UD-IQ4_XS");
    await family("qwen4-35b-swift");
    assert.deepStrictEqual(await page.run(SHOWN), [7, ["IQ4_XS"], []]);
    assert.deepStrictEqual([ours, await shared("Swift-Qwen4-35B-A3B-IQ4_XS"), await page.run(`document.querySelector(".models-folder span:last-child").textContent`)],
        [["Its second part (12 GB) is shared with Swift-Qwen4-35B-A3B-IQ4_XS: Delete frees 21 GB, and that file keeps it.", "Delete the file's shards from this PC: frees 21 GB; the part it shares stays for the other file"],
            ["Its second part (12 GB) is shared with Qwen4-35B-A3B-UD-IQ4_XS: Delete frees 21 GB, and that file keeps it.", "Delete the file's shards from this PC: frees 21 GB; the part it shares stays for the other file"],
            "· 3 files here, 155 GB"]);
    // Swift's table names its publisher's own distances, from the BF16 parent; the stock model's, the 8-bit file's.
    assert.deepStrictEqual(await page.run(`[document.querySelector("[data-name='sort-near']").textContent, document.querySelector("[data-file='Swift-Qwen4-35B-A3B-IQ4_XS'] .file-near").textContent]`), ["From BF16", "KLD 0.0668"]);
    const without = "Without Qwen4-35B-A3B's drafting head, replies come slower; without Qwen4-35B-A3B's vision file, the model does not see pictures. Download them, 2.9 GB";
    const uses = "Its starts use Qwen4-35B-A3B's drafting head and vision file, listed under Qwen4-35B-A3B.", extrasLines = [];
    for (const id of ["qwen4-35b", "qwen4-35b-gsq", "qwen4-35b-unc", "qwen4-35b-swift", "flash-next"]) { await family(id); extrasLines.push(await page.run(`document.querySelector(".model-extras")?.textContent ?? null`)); }
    assert.deepStrictEqual(extrasLines, ["Without the drafting head, replies come slower; without the vision file, the model does not see pictures. Download them, 2.9 GB", uses, uses, without, null]);
    await family("qwen4-35b");
    const stateOf = async id => { await shown(id); return page.run(`document.querySelector(".file-panel .file-state").textContent`); };
    assert.deepStrictEqual([await stateOf("mtp-Qwen4-35B-A3B-Q4_0"), await stateOf("Qwen4-35B-A3B-Q8_0-experts-IQ4_NL"), await page.run(`[document.querySelector("[data-name='sort-near']").textContent, ...["Qwen4-35B-A3B-Q8_0-experts-IQ4_NL", "Qwen4-35B-A3B-Q8_0", "Qwen4-35B-A3B-UD-IQ4_XS"].map(id => document.querySelector("[data-file='" + id + "'] .file-do").textContent)]`)],
        ["needs the drafting head first", "needs Qwen4-35B-A3B-Q8_0 first", ["From 8-bit", "needs Q8_0", "Download", "here"]]);
    // The table narrowed to the files here, and sorted by size: the smallest first, then the largest.
    await page.run(`${field("only-here")}.click()`);
    await page.until(`document.querySelectorAll(".model tr.file").length === 1`, "the files here alone");
    assert.strictEqual(await page.run(`document.querySelector(".files-count").textContent`), "1 of 11 files");
    await page.run(`${field("only-all")}.click()`);
    await page.until(`document.querySelectorAll(".model tr.file").length === 11`, "every file again");
    const firstRow = `document.querySelector(".model tr.file").dataset.file`;
    await page.run(`${field("sort-size")}.click()`);
    await page.until(`${firstRow} === "Qwen4-35B-A3B-UD-IQ2_XXS"`, "the smallest file first");
    await page.run(`${field("sort-size")}.click()`);
    await page.until(`${firstRow} === "Qwen4-35B-A3B-Q8_0"`, "the largest file first");
    await page.run(`${field("sort-size")}.click()`);
    // A download that came in part (a part of its first shard here): how much came, Resume and Cancel; Cancel deletes it.
    const part = path.join(ud, "Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf.part");
    sparse(ud, { [path.basename(part)]: 5e9 });
    await lookAgain();
    const Q5 = `document.querySelector("[data-file='Qwen4-35B-A3B-UD-Q5_K_M']")`;
    await shown("Qwen4-35B-A3B-UD-Q5_K_M");
    await page.until(`document.querySelector(".file-panel .file-state")?.textContent.startsWith("paused at")`, "the part of a download");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".file-panel .file-state .muted").textContent, [...document.querySelectorAll(".file-panel .file-state .btn")].map(b => b.textContent), ${Q5}.querySelector(".check-sign").className, ${Q5}.querySelector(".file-do").textContent]`),
        ["paused at 5.0 GB of 42 GB", ["Resume", "Cancel"], "check-sign some", "paused"]);
    await page.run(`${field("cancel-Qwen4-35B-A3B-UD-Q5_K_M")}.click()`);
    await page.until(`${field("download-Qwen4-35B-A3B-UD-Q5_K_M")}`, "the download cancelled");
    assert.strictEqual(fs.existsSync(part), false);
    // Every part of the screen drawn, a file that reads the drive in the panel: each text against its ground, in both looks.
    const MODELS = [".screen h1", ".lede", ".models-folder", ".models-folder .path", ".models-pc", ".pick-kind", ".pick-name", ".pick-says", ".family", ".family .count", ".model-about", ".only", ".files-count", ".mfiles thead th", ".col-sort",
        ".file-pick b", ".file-size", ".near .num", ".near-words", ".ram-words span", ".file-brief", ".model .btn", ".fit", ".tag", ".panel-kind", ".file-panel h2", ".file-state", ".panel-fit .line", ".panel-fit .line .num", ".panel-fit .note",
        ".panel-facts dt", ".panel-facts dd", ".file-quant code", ".model-extras", ".model-extras .btn", ".part", ".part .num", ".screen h2", ".check b", ".check .says"];
    await shown("Qwen4-35B-A3B-Q8_0");
    assert.deepStrictEqual(await page.run(`[/^Uses \\d+ GB of RAM and reads \\d+ GB from the drive$/.test(document.querySelector(".panel-fit .fit").textContent), [...document.querySelectorAll(".panel-fit .line")].map(l => l.firstChild.textContent),
        /^\\d+ GB RAM\\+ \\d+ GB drive$/.test(document.querySelector("[data-file='Qwen4-35B-A3B-Q8_0'] .ram-words").textContent)]`),
        [true, ["Experts in VRAM", "RAM locked for experts", "Drive"], true]);
    assert.deepStrictEqual(await page.run(contrast(MODELS)), []);
    await shot("7-models-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(MODELS)), []);
    await shot("7b-models-light");
    // Where the table and the panel cannot sit side by side, the panel is over the table, and a file shown is in view.
    await page.resize(900, 900);
    await page.run(`document.querySelector(".screen").scrollTop = 0`);
    await page.run(`document.querySelector("[data-name='file-Qwen4-35B-A3B-UD-Q4_K_M']").click()`);
    await page.until(`(() => { const p = document.querySelector("[data-panel='Qwen4-35B-A3B-UD-Q4_K_M']"), r = p?.getBoundingClientRect(); return !!r && r.top >= 0 && r.top < innerHeight; })()`, "the panel in view at 900 pixels");
    assert.strictEqual(await page.run(`document.querySelector(".file-panel").getBoundingClientRect().bottom <= document.querySelector(".files-wrap").getBoundingClientRect().top`), true);
    await page.resize(1240, 900);
    await look("dark");
    await family("qwen4-35b-swift");
    await shown("Swift-Qwen4-35B-A3B-IQ4_XS");
    await shot("7c-models-shared-dark");
    // Swift's file gone again: UD-IQ4_XS keeps its second part, and no longer says it shares it.
    fs.rmSync(swift, { recursive: true });
    await lookAgain();
    await page.until(`!${SWIFT}.classList.contains("here") && ${looked}`, "Swift's file gone");
    await family("qwen4-35b");
    await shown("Qwen4-35B-A3B-UD-IQ4_XS");
    assert.strictEqual(await page.run(`!!document.querySelector(".file-shared")`), false);
    assert.ok(fs.existsSync(path.join(ud, "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")));
    await page.run(clickText(".place", "Engine"));

    // 5. The engine ends by itself: the top bar says so with the stop's lamp, and the Start page in the log's words. (A
    // start made from the Engine screen shows the chat once the engine answers; this one ends 0.3 s after it answers, so
    // the window may or may not have gone to the chat by then.)
    process.env.FAKE_END_MS = "300";
    await page.run(`${field("start")}.click()`);
    await page.until(`document.querySelector(".top-state .state").textContent === "Stopped by itself"`, "the engine's own end");
    delete process.env.FAKE_END_MS;
    if (await page.run(`document.querySelector(".screen").hidden`)) await page.run(clickText(".place", "Engine"));
    await page.until(`document.querySelector(".notice.bad")`, "the Start page's word of the end");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".top-state .lamp").className, document.querySelector(".notice.bad").textContent]`), ["lamp stop", "The engine stopped by itself. The GPU's driver reset the GPU while the engine ran, and the engine lost it: nothing is wrong with the model's files. "
        + "Start again. If it happens again at the same point, update the GPU's driver, and close what else uses the GPU. Its log's last word: Error: the device was lost. Open the log"]);
    assert.deepStrictEqual(await page.run(contrast([".notice.bad", ".notice.bad .said-words", ".top-state .state"])), []);
    await shot("8-start-ended-dark");

    // 6. The settings: a change is kept at once, one its rule refuses is said under its row (the RAM's, on the Start
    // page); the Settings screen finds a setting by its words (/ and Ctrl+F put the focus in its filter, Enter goes to
    // the first one found, Esc empties it and a second Esc goes back to the chat); the look follows its setting; what a
    // setting does is its title, and two lines under it, all of it while it holds the focus; all back to defaults takes
    // a second click.
    const most = ramMost(os.totalmem()); // all of this PC's RAM but 4 GB: 28 on a 32 GB PC, 12 on a 16 GB one
    const kept = most >= 20 ? 20 : 9; // a figure this PC takes: 20 where it may, and 9 on a PC of less RAM, as GitHub's runners are
    await pick("ramGb", kept);
    await page.until(`${field("ramGb")}?.value === "${kept}" && ${field("reset-ramGb")}`, `RAM kept at ${kept}`);
    assert.strictEqual(JSON.parse(fs.readFileSync(box.settings, "utf8")).ramGb, kept);
    await pick("ramGb", most + 2);
    await page.until(`document.querySelector(".setting-wrong")`, "the refusal");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".setting-wrong").textContent, ${field("ramGb")}.value, !!${field("ramGb")}.closest(".form")]`), [`Not changed: the RAM is a whole number from 8 to ${most}.`, String(kept), true]);
    await page.run(clickText(".place", "Settings"));
    await page.until(`document.querySelector(".settings-screen") && document.activeElement === document.querySelector(".screen")`, "the Settings screen");
    await page.key("/", "/");
    assert.strictEqual(await page.run(`document.activeElement.dataset.name`), "settings-filter");
    await page.run(`(() => { const f = ${field("settings-filter")}; f.value = "vram"; f.dispatchEvent(new Event("input")); })()`);
    assert.deepStrictEqual(await page.run(`[/^\\d+ of \\d+ settings$/.test(document.querySelector(".settings-count").textContent), [...document.querySelectorAll(".settings-screen .setting:not([hidden])")].map(r => r.dataset.key).includes("vramGb"),
        [...document.querySelectorAll(".settings-screen .setting:not([hidden])")].every(r => r.dataset.find.includes("vram")), document.querySelector("[data-key=vramGb] .setting-label mark")?.textContent, document.querySelectorAll(".setting-group:not([hidden])").length < 5]`),
        [true, true, true, "VRAM", true]);
    await shot("8b-settings-found-dark");
    await page.key("Enter", "\r");
    assert.strictEqual(await page.run(`document.activeElement.closest(".setting:not([hidden])")?.dataset.find.includes("vram")`), true);
    // A setting under Advanced is found too, its fold opened while the filter holds it, and closed again once it is emptied.
    await page.run(`${field("settings-filter")}.focus()`);
    await page.run(`(() => { const f = ${field("settings-filter")}; f.value = "shed"; f.dispatchEvent(new Event("input")); })()`);
    assert.deepStrictEqual(await page.run(`[document.querySelector("details.advanced").open, [...document.querySelectorAll(".settings-screen .setting:not([hidden])")].map(r => r.dataset.key)]`), [true, ["shed", "shedWhole"]]);
    await page.key("Escape");
    assert.strictEqual(await page.run(`document.querySelector("details.advanced").open`), false);
    await page.run(`(() => { const f = ${field("settings-filter")}; f.value = "vram"; f.dispatchEvent(new Event("input")); })()`);
    await page.key("Escape");
    assert.deepStrictEqual(await page.run(`[${field("settings-filter")}.value, document.querySelector(".screen").hidden, document.querySelectorAll(".settings-screen .setting[hidden]").length, document.querySelectorAll(".settings-screen mark").length]`), ["", false, 0, 0]);
    await page.run(`(() => { ${field("settings-filter")}.blur(); document.dispatchEvent(new KeyboardEvent("keydown", { key: "f", ctrlKey: true, bubbles: true, cancelable: true })); })()`);
    assert.strictEqual(await page.run(`document.activeElement.dataset.name`), "settings-filter");
    await page.run(`(() => { const f = ${field("settings-filter")}; f.value = "no setting has these"; f.dispatchEvent(new Event("input")); })()`);
    assert.deepStrictEqual(await page.run(`[document.querySelector(".settings-none").hidden, document.querySelector(".settings-count").textContent.startsWith("0 of ")]`), [false, true]);
    await page.key("Escape");
    await page.key("Escape");
    assert.strictEqual(await page.run(`document.querySelector(".screen").hidden`), true);
    await page.run(clickText(".place", "Settings"));
    await page.until(`document.querySelector(".settings-screen")`, "the Settings screen again");
    // The RAM changed above: its row has the mark, its default and its own reset; a setting that waits for the engine's
    // next start has the tag, one taken at the next message has none.
    assert.deepStrictEqual(await page.run(`[(r => [r.classList.contains("changed"), /^default \\d+ GB$/.test(r.querySelector(".setting-was > span").textContent), r.querySelector(".setting-was .reset").textContent, r.querySelector(".next-start")?.textContent])(document.querySelector(".settings-screen [data-key=ramGb]")),
        (r => [r.classList.contains("changed"), !!r.querySelector(".next-start, .reset")])(document.querySelector(".settings-screen [data-key=showPreview]"))]`), [[true, true, "reset", "next start"], [false, false]]);
    assert.deepStrictEqual(await page.run(contrast(SETTINGS)), []);
    await shot("8c-settings-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(SETTINGS)), []);
    await shot("8d-settings-light");
    await look("dark");
    await pick("look", "light");
    await page.until(`document.documentElement.dataset.theme === "light"`, "the light look");
    await pick("look", "system");
    await page.until(`!document.documentElement.dataset.theme`, "the system's look");
    await pick("look", "dark");
    await page.until(`document.documentElement.dataset.theme === "dark"`, "the dark look");
    const SAYS = `document.querySelector("#says-vramGb")`, MORE = field("more-vramGb"), REST = `getComputedStyle(document.querySelector("[data-key=vramGb] .says-rest")).display`;
    // This PC's own values (app/fit.mjs): a number in the RAM's field, the VRAM's shown in its field and said in what the
    // setting says, where this PC has a GPU the app reads (pc.mjs); where it has none, as GitHub's runners, the VRAM's
    // default is none and its field empty. What a setting does shows its first sentence; the rest opens on "more", by
    // the keyboard too, and closes again.
    // This PC's GPU as the app read it (app.mjs, `pc`, in the first line of its stream of events), not read again here: a
    // second look can answer otherwise (on Linux the engine's look at the GPU can outlast its 10 s on a busy runner).
    const card = await page.run(`(async () => {
        const r = await fetch("/api/events", { headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole") } }), reader = r.body.getReader(), words = new TextDecoder();
        let text = "";
        while (!text.includes("\\n")) { const { value, done } = await reader.read(); if (done) break; text += words.decode(value, { stream: true }); }
        reader.cancel();
        return JSON.parse(text.slice(0, text.indexOf("\\n"))).app?.pc?.gpu?.bytes > 0;
    })()`);
    assert.deepStrictEqual(await page.run(`[${SAYS}.textContent.replace(/Auto on this PC: [\\d.]+ GB/, "Auto on this PC: N GB"), ${field("vramGb")}.getAttribute("aria-describedby"), ${field("vramGb")}.closest(".setting").title === ${SAYS}.textContent,
        /^\\d+$/.test(${field("ramGb")}.value) && (${card} ? /^[\\d.]+$/.test(${field("vramGb")}.value) && ${field("vramGb")}.classList.contains("is-default")
            : ${field("vramGb")}.value === "" && ${field("vramGb")}.placeholder === "none (all the driver gives)"),
        document.querySelector("[data-key=vramGb] .says-first").textContent, ${REST}, ${MORE}.getAttribute("aria-expanded")]`),
        [`A cap on the VRAM the experts may take (--vram-gb): 9 GB hold 3,255. Fewer experts in VRAM is slower; it leaves VRAM to another program. ${card ? "Auto on this PC: N GB" : "Default none (all the driver gives)"}; 1 to 16.`, "says-vramGb", true, true,
            "A cap on the VRAM the experts may take (--vram-gb): 9 GB hold 3,255.", "none", "false"]);
    await page.run(`${MORE}.focus()`);
    await page.key(" ", " ");
    assert.deepStrictEqual(await page.run(`[${REST}, ${MORE}.getAttribute("aria-expanded"), ${MORE}.textContent, document.activeElement === ${MORE}]`), ["inline", "true", "less", true]);
    await page.key(" ", " ");
    assert.deepStrictEqual(await page.run(`[${REST}, ${MORE}.textContent]`), ["none", "more"]);
    await page.run(`${MORE}.blur()`);
    assert.deepStrictEqual(await page.run(`[...document.querySelector(".switch-line select").options].map(o => o.value)`), ["KEYHOLE_KV16", "KEYHOLE_KVRAM", "KEYHOLE_HEAD_ROOM", "KEYHOLE_HEAD_SEEN", "KEYHOLE_KQ_SHAPE", "KEYHOLE_WRITTEN", "KEYHOLE_SHED_PIN", "KEYHOLE_PARK", "KEYHOLE_SAMPLING", "KEYHOLE_SSD_LOG"]);
    await page.run(`${field("reset-all")}.click()`);
    await page.until(`/^all \\d+ to their defaults\\?$/.test(${field("reset-all")}.textContent)`, "the second click's question");
    await page.run(`${field("reset-all")}.click()`);
    await page.until(`!${field("reset-all")}`, "the defaults");
    assert.deepStrictEqual((({ ramGb, port, models }) => [ramGb ?? null, port, models])(JSON.parse(fs.readFileSync(box.settings, "utf8"))), [null, 8080, ""]);

    // 6b. The MCP servers (screens/mcp.js): a card over the settings' groups, folded where none is switched on, its line
    // saying how many there are. Claude Code's configuration (a scratch one) names a scripted server and one on the web;
    // switched on, the first starts at once and its row says its tools, which Tools lists. A server added by the form, and
    // one by a snippet pasted from a README, join the list as the app's own; the form shows no value of a variable, and a
    // value left empty keeps the one kept. The card's words keep their contrast in both looks.
    const fakeMcp = path.join(path.dirname(fileURLToPath(import.meta.url)), "fake-mcp.mjs"), ownFile = path.join(path.dirname(box.settings), "mcp-servers.json");
    fs.writeFileSync(path.join(box.home, "claude.json"), JSON.stringify({ mcpServers: { fake: { command: process.execPath, args: [fakeMcp, "small"] }, web: { type: "http", url: "https://example.com/mcp" } } }));
    assert.strictEqual(await asHost("/api/app/settings", { set: { mcp: [] } }), 200); // the page is told the servers anew
    await page.until(`document.querySelectorAll(".mcp-server").length === 2`, "the MCP card's servers");
    const ROWS = `[...document.querySelectorAll(".mcp-server")].map(r => [r.dataset.server, r.querySelector(".mcp-where").textContent, r.querySelector(".mcp-state").textContent])`;
    assert.deepStrictEqual(await page.run(`[document.querySelector(".mcp-card").open, document.querySelector(".mcp-card .card-note").textContent, ${ROWS}]`),
        [false, "0 of 2 on", [["fake", "Claude Code · program", "off"], ["web", "Claude Code · web", "off"]]]);
    await page.run(`document.querySelector(".mcp-card > summary").click()`);
    await page.run(`${field("mcp-on-fake")}.click()`);
    await page.until(`document.querySelector('.mcp-server[data-server="fake"]')?.classList.contains("ready")`, "the server switched on, ready");
    assert.strictEqual(await page.run(`document.querySelector(".mcp-card .card-note").textContent`), "1 of 2 on, 1 ready");
    assert.match(await page.run(`document.querySelector('.mcp-server[data-server="fake"] .mcp-state').textContent`), /^10 tools, [\d,]+ characters · offered as they are$/);
    await page.run(`${field("mcp-tools-fake")}.click()`);
    await page.until(`document.querySelectorAll(".mcp-tool-list li").length === 10`, "its tools listed");
    assert.match(await page.run(`document.querySelector(".mcp-tool-list li").textContent`), /^echo Give the text back\.$/);
    // Added by the form: a program with a variable whose value the page keeps only while it is typed.
    const type = (name, value) => page.run(`(() => { const f = ${field(name)}; f.value = ${JSON.stringify(value)}; f.dispatchEvent(new Event("input")); })()`);
    await page.run(`${field("mcp-add")}.click()`);
    await page.until(`${field("mcp-form")}`, "the form");
    await type("mcp-name", "mine");
    await type("mcp-command", process.execPath);
    await type("mcp-args", `${fakeMcp}\nsmall`);
    await page.run(`${field("mcp-env-add")}.click()`);
    await type("mcp-env-name-0", "FAKE_MCP_SECRET");
    await type("mcp-env-value-0", "typed-secret");
    await page.run(`${field("mcp-save")}.click()`);
    await page.until(`document.querySelector('.mcp-server[data-server="mine"]')`, "the server added");
    assert.deepStrictEqual([JSON.parse(fs.readFileSync(ownFile, "utf8")).mcpServers.mine, await page.run(`document.querySelector(".mcp-said").textContent`)],
        [{ type: "stdio", command: process.execPath, args: [fakeMcp, "small"], env: { FAKE_MCP_SECRET: "typed-secret" } }, "mine added: switch it on to use it."]);
    await page.run(`${field("mcp-edit-mine")}.click()`);
    await page.until(`${field("mcp-env-value-0")}`, "the form of a server of the app's own");
    assert.deepStrictEqual(await page.run(`[${field("mcp-env-name-0")}.value, ${field("mcp-env-value-0")}.value, ${field("mcp-env-value-0")}.placeholder, ${field("mcp-env-value-0")}.type, document.body.innerHTML.includes("typed-secret")]`),
        ["FAKE_MCP_SECRET", "", "kept; type to change", "password", false]);
    await type("mcp-name", "mine2");
    await page.run(`${field("mcp-save")}.click()`);
    await page.until(`document.querySelector('.mcp-server[data-server="mine2"]')`, "the server renamed");
    assert.deepStrictEqual(JSON.parse(fs.readFileSync(ownFile, "utf8")).mcpServers.mine2.env, { FAKE_MCP_SECRET: "typed-secret" });
    // Pasted from a README: the servers taken, and the one refused with why.
    await page.run(`${field("mcp-paste-open")}.click()`);
    await page.until(`${field("mcp-paste")}`, "the box to paste in");
    await type("mcp-paste", '{"mcpServers": {"fetch": {"command": "uvx", "args": ["mcp-server-fetch"]}, "keyhole": {"command": "x"}}}');
    await page.run(`${field("mcp-paste-add")}.click()`);
    await page.until(`document.querySelector('.mcp-server[data-server="fetch"]')`, "the pasted server");
    assert.strictEqual(await page.run(`document.querySelector(".mcp-said").textContent`), "Added fetch: switch it on to use it. Not added: keyhole (the name keyhole is the app's own: name the server otherwise).");
    const MCP = [".mcp-card h2", ".mcp-card .card-note", ".mcp-card .setting-says", ".mcp-name", ".mcp-where", ".mcp-state", ".mcp-state .muted", ".mcp-acts .link", ".mcp-acts .danger-link", ".mcp-tool-list li", ".mcp-said", ".mcp-add .btn"];
    for (const which of ["dark", "light"]) {
        await look(which);
        assert.deepStrictEqual(await page.run(contrast(MCP)), [], which);
        await shot(`8e-settings-mcp-${which}`);
    }
    await look("dark");
    await page.run(`${field("mcp-on-fake")}.click()`);
    await page.until(`document.querySelector('.mcp-server[data-server="fake"]')?.classList.contains("off")`, "the server switched off");
    for (const name of ["mine2", "fetch"]) {
        await page.run(`${field("mcp-remove-" + name)}.click()`);
        await page.until(`${field("mcp-remove-" + name)}.textContent === "Remove?"`, "the second click's question");
        await page.run(`${field("mcp-remove-" + name)}.click()`);
        await page.until(`!document.querySelector('.mcp-server[data-server="${name}"]')`, "the server removed");
    }
    assert.deepStrictEqual(JSON.parse(fs.readFileSync(ownFile, "utf8")).mcpServers, {});
    await page.run(clickText(".place", "Engine"));

    // 7. A setting the chosen mode's engine does not take is said under the mode; Qwen4-35B-A3B's figures are the records'.
    // Its 8-bit file put in place, the list has it; chosen, the mode of the same name comes with it.
    sparse(models, { "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf": 38232743776, "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf": 21760487616 });
    assert.strictEqual(await asHost("/api/app/settings", { set: { draft: 5, models } }), 200); // the folder again: all settings went back to their defaults above
    await page.until(`${field("file")}?.querySelector("option[value='Qwen4-35B-A3B-Q8_0']")`, "the 8-bit file in the list");
    await pick("file", "Qwen4-35B-A3B-Q8_0");
    await page.until(`document.querySelector(".mode-left")`, "the line of what is left out");
    assert.deepStrictEqual(await page.run(`[${LISTED}, document.querySelector(".mode-left").textContent, ${CHOSEN_WORD}, ${CHOSEN}.firstChild.textContent, !!document.querySelector(".expect")]`),
        [[["Qwen4-35B-A3B", ["Qwen4-35B-A3B-UD-IQ4_XS", "Qwen4-35B-A3B-Q8_0"]], ["Qwen3.8-Flash-Next", ["Qwen3.8-Flash-Next-IQ4_NL"]]], "Left out for this mode: Drafts a pass (Exact modes only).", "qwen4-35b", "Never waiting", false]);
    assert.deepStrictEqual(SPREAD_OK(await page.run(SPREAD)), [true, true, true]); // reckoned for this PC
    assert.ok(await page.run(`${field("start")}.getBoundingClientRect().bottom <= innerHeight`), "Start in view with qwen4-35b chosen");
    await shot("9-start-35b-dark");
    // An extra that is an earlier release (catalog.mjs, `older`): the drafting head and the vision file put in place, the
    // head's release known from the SHA-256 kept beside the settings. The line under the mode offers the newer head, with
    // Start in view; the Models screen says it in the head's row, with Update, and its 4-bit copy waits for it. Nothing
    // is downloaded; both files are taken away after.
    const q35 = path.join(models, "Qwen4-35B-A3B-GGUF"), headFile = path.join(q35, "mtp-Qwen4-35B-A3B-Q8_0.gguf"), visionFile = path.join(q35, "mmproj-F16.gguf");
    sparse(models, { "Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf": 2006805984, "Qwen4-35B-A3B-GGUF/mmproj-F16.gguf": 899283200 });
    fs.utimesSync(headFile, HEAD_TIME, HEAD_TIME);
    await page.until(`[...document.querySelectorAll(".pc-sum .link")].some(b => b.textContent.startsWith("look again"))`, "the look before done");
    await lookAgain();
    await page.until(`document.querySelector("[data-name=update-extra]")`, "the newer head offered");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".start-lacks").textContent, ${field("start")}.getBoundingClientRect().bottom <= innerHeight]`),
        ["A newer drafting head is out (unsloth's, of 7 December): replies come 7 to 14% faster. Update it, 2.0 GB", true]);
    assert.deepStrictEqual(await page.run(contrast([".start-lacks", ".start-lacks .link"])), []);
    await shot("9a-start-35b-update-dark");
    await page.run(clickText(".place", "Models"));
    // The Models screen says it of the head, and of its 4-bit copy, made from it: each in the panel, by its button under the table.
    const partState = async id => {
        await page.run(`document.querySelector("[data-name='family-qwen4-35b']").click()`);
        await page.until(`document.querySelector("[data-name='part-${id}']")`, "the stock model's extras");
        await page.run(`document.querySelector("[data-name='part-${id}']").click()`);
        await page.until(`document.querySelector("[data-panel='${id}'] .file-state")`, `the panel of ${id}`);
        return page.run(`document.querySelector(".file-panel .file-state").textContent`);
    };
    await page.until(`document.querySelector(".family")`, "the Models screen");
    assert.deepStrictEqual([await partState("mtp-Qwen4-35B-A3B-Q8_0"), await partState("mtp-Qwen4-35B-A3B-Q4_0"), await page.run(`document.querySelector("[data-file='mtp-Qwen4-35B-A3B-Q8_0']").textContent.includes("an earlier release")`)],
        ["an earlier releaseUpdate", "update the drafting head first", true]);
    await shot("9b-models-update-dark");
    await page.run(clickText(".place", "Engine"));
    for (const f of [headFile, visionFile]) fs.rmSync(f);
    await pick("mode", "qwen4-35b-exact");
    await page.until(`!document.querySelector(".mode-left")`, "no line for a mode that takes it");
    assert.strictEqual(await asHost("/api/app/settings", { set: { draft: null } }), 200);
    await page.until(`!document.querySelector("[data-name=update-extra]")`, "the head taken away");
    await pick("file", "Qwen3.8-Flash-Next-IQ4_NL");
    await page.until(`${CHOSEN_WORD} === "qwen-exact"`, "Flash-Next again");
    await pick("mode", "qwen");

    // 8. A narrow window: the left bar folds away and the middle takes the window's whole width (it had taken the left
    // bar's column of 236 pixels while no engine ran), the page is one column, the shelf still reads, and the top bar
    // keeps the engine's state, no link.
    await page.resize(640, 808);
    await sleep(300);
    assert.deepStrictEqual(await page.run(`[getComputedStyle(document.querySelector(".rail")).display, document.querySelector(".main").getBoundingClientRect().width, document.querySelector("[data-name=spread]").getBoundingClientRect().right <= 640, document.querySelector(".top-state").textContent,
        document.querySelector(".top-state .lamp").className, document.querySelector(".top-state").closest("a, button")]`), ["none", 640, true, "Stopped by itself", "lamp stop", null]);
    await shot("10-start-narrow-dark");
    // The right bar brought back by its button: its card's button keeps the focus while the page is drawn again each second.
    await page.run(`document.querySelector(".side-toggle").click()`);
    await page.run(`document.querySelector(".side .btn.primary").focus()`);
    await sleep(1500);
    assert.deepStrictEqual(await page.run(`[getComputedStyle(document.querySelector(".side")).display, document.activeElement.textContent]`), ["flex", "Start again"]);
    await page.run(`document.querySelector(".side-toggle").click()`);
    await page.resize(1240, 900);

    // 8b. A newer release (host/updates.mjs): asked for once, at the launch; GitHub, faked, answers now. A notice on the Start
    // page and a sign in the top bar that leads to it; What's new draws the release's notes as a reply is, as text;
    // a small line under it leads to the release's page, opened as every link away from the app is (in a git checkout the
    // only way, with no Update); dismissed, the notice goes, also for later.
    assert.deepStrictEqual([github.asked.length >= 1, github.asked[0][0], github.asked[0][1], await page.run(`[!!document.querySelector(".notice.update"), document.querySelector(".update-pill").hidden]`)],
        [true, LATEST, { "user-agent": "Keyhole", accept: "application/vnd.github+json" }, [false, true]]);
    github.answer();
    await page.until(`document.querySelector(".notice.update")`, "the notice of a newer release");
    await page.run(`document.querySelector(".place").click()`); // to the chat: the top bar's sign leads back to the notice
    await page.run(`document.querySelector(".update-pill").click()`);
    await page.until(`document.querySelector(".screen:not([hidden]) .notice.update")`, "the Start page again");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".notice.update b").textContent, document.querySelector(".update-pill").textContent, document.querySelector(".update-notes").hidden,
        document.querySelector(".update-get").textContent, [...document.querySelectorAll(".notice.update a:not(.update-notes a)")].map(a => [a.dataset.name, a.href, a.target, a.rel])]`),
        ["Keyhole 9.9.9 is out", "9.9.9 is out", true, "Download it from its release page on GitHub.", [["update-download", "https://github.com/iTroy0/Keyhole/releases/tag/v9.9.9", "_blank", "noopener noreferrer"]]]);
    assert.strictEqual(await page.run(`document.querySelector("[data-name=update-install]")`), null); // a git checkout: the link alone, never Update
    await page.run(`document.querySelector("[data-name=update-notes]").click()`);
    assert.deepStrictEqual(await page.run(`[document.querySelector(".update-notes").hidden, document.querySelector(".update-notes h4").textContent, document.querySelectorAll(".update-notes li").length,
        document.querySelectorAll(".update-notes img, .update-notes script").length, document.title.includes("owned"), document.querySelector(".update-notes .code-lang").textContent, document.querySelector("[data-name=update-notes]").getAttribute("aria-expanded")]`),
        [false, "Faster replies", 2, 0, false, "bash", "true"]);
    const UPDATE = [".notice.update b", ".notice.update .link", ".notice.update .btn", ".update-get", ".update-get a", ".update-notes p", ".update-notes li", ".update-notes h4", ".update-pill"];
    assert.deepStrictEqual(await page.run(contrast(UPDATE)), []);
    await shot("11-update-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(UPDATE)), []);
    await shot("11-update-light");
    await look("dark");
    await page.run(`document.querySelector("[data-name=update-dismiss]").click()`);
    await page.until(`!document.querySelector(".notice.update") && document.querySelector(".update-pill").hidden`, "the notice to go");
    assert.strictEqual(github.asked.length, 1); // one question a launch, never another while the app stays open
    assert.deepStrictEqual(JSON.parse(fs.readFileSync(path.join(path.dirname(box.settings), "updates.json"), "utf8")), { v: 1, dismissed: "9.9.9" });

    // 9. Nothing was refused by the page's own rules, and when the window is gone the host ends, its engine stopped.
    assert.deepStrictEqual(page.errors.filter(e => !/403|claim/.test(e) && !/status of 400.*\/api\/app\/settings/.test(e) && !/status of 409.*\/api\/app\/tune$/.test(e)), []); // the RAM of 30 GB above, and the tune on the battery, refused on purpose
    page.close();
    assert.strictEqual(await Promise.race([host.ended.then(() => "ended"), sleep(12000).then(() => "still there")]), "ended");
    // No engine of the scratch copy's is left (asked by its command line: a process id alone may by now be another
    // program's), and the rig is free.
    const port = `--port ${box.port} `; // the scratch copy's engines are started on its own port
    const left = WINDOWS
        ? spawnSync("powershell", ["-NoProfile", "-NonInteractive", "-Command", "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine.Contains('keyhole-engine.exe') -and $_.CommandLine.Contains($env:CHECK_PORT) } | ForEach-Object { $_.ProcessId }"],
            { encoding: "utf8", env: { ...process.env, CHECK_PORT: port } }).stdout.trim()
        : fs.readdirSync("/proc").filter(pid => /^\d+$/.test(pid) && (() => { // Linux: each process's command line, its words split by NULs
            try { const line = fs.readFileSync(`/proc/${pid}/cmdline`, "utf8").split("\0").join(" ") + " "; return line.includes("keyhole-engine") && line.includes(port); } catch { return false; }
        })()).join(" ");
    assert.deepStrictEqual([left, fs.existsSync(box.lock)], ["", false], "no engine is left, and the rig is free");
    console.log("ok" + (shots ? `: pictures in ${shots}` : ""));
} finally {
    page.close();
    host.quit();
    await Promise.race([page.exited, sleep(5000)]);
    process.chdir(os.tmpdir());
    await removed(box.home); // a failed removal is said, and does not undo a check that passed
}
