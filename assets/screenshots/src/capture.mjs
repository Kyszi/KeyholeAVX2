// The README's pictures of the app: the real host in app mode over a scratch copy of the launch scripts, the scripted
// engine (app/tests/fake.mjs: no model runs) and this PC's Edge, headless, as app/tests/preview.mjs draws them; at twice
// the pixels of the window's first size (1240 by 860). Every path under this PC's user folder is put as a stand-in
// (D:\Projects\teal-shop, D:\Models), and a picture is refused while the user's name is anywhere in the page's text.
// The figures the panels show are a real session's: `session.log` beside this script holds the lines of that session's
// log that the panels read (session.mjs makes it; counts and timings, no text), and the scripted engine says them in
// place of made-up ones. What the scripted engine's own process would show is left out: a turn's clock line, the
// scripted reply's count of tokens, how long the engine has run, Windows' count of its RAM. Without
// `session.log` the figures are made up, and the pictures that would show them are not taken.
//
//   node assets/screenshots/src/capture.mjs      writes start.png, models.png, chat.png, engine.png and preview.png
//                                                into the folder above
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { start } from "../../../app/host/start.mjs";
import { store } from "../../../app/settings.mjs";
import { gitBash } from "../../../app/tools/run.mjs";
import { open } from "../../../app/tests/browser.mjs";
import { MODEL_FILES, removed, scratch, sparse } from "../../../app/tests/scratch.mjs";

const here = path.dirname(fileURLToPath(import.meta.url)), out = path.dirname(here);
// The session whose figures the pictures show, and the context it was served with.
const session = path.join(here, "session.log"), real = fs.existsSync(session);
const served = real ? +(/^serving \S+ on .*a context of (\d+) tokens/m.exec(fs.readFileSync(session, "utf8"))?.[1] ?? 0) : 0;
Object.assign(process.env, { FAKE_DEMO: "1", FAKE_LOAD_MS: "1500", ...(real && { FAKE_LOG: session }) });
const box = await scratch("keyhole-screens-");
process.env.FAKE_LOAD_MS = "1500";
// The working folder: a shop's settings page, which the live preview shows.
fs.writeFileSync(path.join(box.work, "settings.html"), `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Settings</title>
<link rel="stylesheet" href="app.css">
<style>
  body { margin: 0; font: 15px/1.5 system-ui, sans-serif; background: var(--bg); color: #16181d; }
  header { display: flex; align-items: center; gap: 10px; padding: 16px 28px; border-bottom: 1px solid #e3e5ea; font-weight: 650; }
  header i { width: 22px; height: 22px; border-radius: 6px; background: #0f766e; }
  main { max-width: 620px; padding: 24px 28px; }
  section { margin-bottom: 26px; }
  h2 { margin: 0 0 10px; font-size: 12px; letter-spacing: 0.06em; text-transform: uppercase; color: #5f656e; }
  .choices { display: flex; flex-wrap: wrap; gap: 8px; }
  .choices label { flex: 1 1 120px; padding: 10px 12px; border: 1px solid #d4d6dc; border-radius: 8px; }
  .choices label:has(input:checked) { border-color: #0f766e; background: #f0fdfa; }
  .row { display: flex; justify-content: space-between; padding: 10px 0; border-bottom: 1px solid #eceef1; }
</style>
</head>
<body>
<header><i></i>Teal Shop · Settings</header>
<main>
<section id="appearance">
  <h2>Appearance</h2>
  <div class="choices">
    <label><input type="radio" name="theme" value="system" checked> System</label>
    <label><input type="radio" name="theme" value="light"> Light</label>
    <label><input type="radio" name="theme" value="dark"> Dark</label>
  </div>
</section>
<section>
  <h2>Orders</h2>
  <div class="row"><span>Email me new orders</span><input type="checkbox" checked></div>
  <div class="row"><span>Low-stock warning at</span><span>3 left</span></div>
</section>
</main>
</body>
</html>
`);
fs.writeFileSync(path.join(box.work, "app.css"), ":root {\n  --bg: #fff;\n}\n");
const settings = store(box.settings), models = path.join(box.home, "models");
// Qwen4-35B-A3B's UD-IQ4_XS, the file the pictures start, with its drafting head (and the head's 4-bit copy) and its
// vision file, each at its catalog size (app/models/catalog.mjs).
sparse(models, { ...MODEL_FILES, "Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf": 2006805984, "Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf": 1069870560, "Qwen4-35B-A3B-GGUF/mmproj-F16.gguf": 899283200 });
settings.set({ models, mode: "qwen4-35b-iq4xs", ...([32768, 49152, 65536, 98304, 131072, 262144].includes(served) && { context: served }) });
process.chdir(box.work);

// Every spelling of the scratch folders and of the user's folder, longest first, each with its stand-in; kept up as
// the page redraws. The made-up figures' places are hidden: the chat's clock line and the folded side bar's speed.
const spell = p => [p, p.replaceAll("\\", "/"), "/" + p[0].toLowerCase() + p.slice(2).replaceAll("\\", "/")];
const PAIRS = [[box.work, "D:\\Projects\\teal-shop"], [models, "D:\\Models"], [box.repo, "D:\\Keyhole"], [box.home, "D:\\Keyhole"], [os.homedir(), "D:\\Home"]]
    .flatMap(([from, to]) => spell(from).map((f, i) => [f, i === 0 ? to : to.replaceAll("\\", "/")]));
const SCRUB = `(() => {
    const pairs = ${JSON.stringify(PAIRS)};
    const fix = s => { for (const [a, b] of pairs) if (s.includes(a)) s = s.split(a).join(b); return s; };
    window.__scrub = () => {
        const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        for (let n; (n = walk.nextNode());) { const v = fix(n.nodeValue); if (v !== n.nodeValue) n.nodeValue = v; }
        for (const i of document.querySelectorAll("input, textarea")) { const v = fix(i.value); if (v !== i.value) i.value = v; }
        for (const e of document.querySelectorAll("[title]")) { const v = fix(e.title); if (v !== e.title) e.title = v; }
        // What the scripted engine's own process would show, and not the session: a turn's clock line, the tokens of
        // the scripted reply beside the speed, how long the engine has run, and Windows' count of its RAM.
        const made = [...document.querySelectorAll(${JSON.stringify(real ? ".status-line, .turn-end, .speed-count" : ".status-line, .turn-end, .speed-count, .strip-rate")}),
            ...[...document.querySelectorAll(".screen *")].filter(e => !e.children.length && e.textContent.trim() === "Running for").map(e => e.parentElement),
            ...[...document.querySelectorAll(".screen .mem")].filter(e => e.querySelector(".mem-head b")?.textContent === "RAM")];
        for (const e of made) if (e.style.visibility !== "hidden") e.style.visibility = "hidden";
        // A row of the Engine screen that is left out takes no room, and neither does the note on where the RAM's count is from.
        for (const e of document.querySelectorAll(".screen *")) {
            if (!e.children.length && e.textContent.trim() === "Running for" && e.parentElement.style.display !== "none") e.parentElement.style.display = "none";
            if (!e.children.length && e.textContent.trim() === "RAM: Windows' counts" && e.style.visibility !== "hidden") e.style.visibility = "hidden";
        }
    };
    if (!window.__watching) {
        window.__watching = true;
        new MutationObserver(() => window.__scrub()).observe(document.body, { subtree: true, childList: true, characterData: true });
        setInterval(() => window.__scrub(), 30);
    }
    window.__scrub();
    return true;
})()`;
const NAME = os.userInfo().username.toLowerCase();
const named = `(() => { window.__scrub(); return (document.body.innerText + " " + [...document.querySelectorAll("input, textarea")].map(i => i.value).join(" ")).toLowerCase().includes(${JSON.stringify(NAME)}); })()`;

const host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true, window: true,
    claudeConfig: path.join(box.home, "claude.json"), app: { repo: box.repo, bash: gitBash(), settings, engine: box.engine } });
const page = await open(host.url + "/", box.home, { width: 1240, height: 860, motion: "reduce" });
const shot = async name => {
    await page.run(SCRUB);
    await new Promise(resolve => setTimeout(resolve, 300));
    if (await page.run(named)) throw new Error(`the user's name is in the page before ${name}`);
    // At twice the pixels by the capture's own scale: a screen of twice the pixels put on by the browser's emulation drew
    // the preview's sandboxed page (a frame of another process) at half its frame's size.
    const data = (await page.send("Page.captureScreenshot", { format: "png", clip: { x: 0, y: 0, width: 1240, height: 860, scale: 2 } })).data;
    if (await page.run(named)) throw new Error(`the user's name came into the page during ${name}`);
    fs.writeFileSync(path.join(out, name), Buffer.from(data, "base64"));
    console.log(path.join(out, name));
};
const go = name => page.run(`[...document.querySelectorAll(".place")].find(b => b.textContent.startsWith(${JSON.stringify(name)})).click()`);
const ready = `document.querySelector(".screen:not([hidden]) [data-name=start]") && !document.querySelector("[data-name=start]").disabled`;
try {
    await page.until(ready, "the Start page");
    await page.run(SCRUB);
    await go("Models");
    await page.until(`document.querySelectorAll(".check").length > 5`, "the look at this PC");
    await shot("models.png");
    console.log("this PC's checks that are not fine here:", JSON.stringify(await page.run(`[...document.querySelectorAll(".check")].filter(c => !/\\bfine\\b|\\bok\\b/i.test(c.className)).map(c => c.innerText.replace(/\\s+/g, " ").slice(0, 90))`)));
    await go("Engine");
    await page.until(ready, "the Start page again");
    await shot("start.png");
    await page.run(`fetch("/api/allow", { method: "POST", headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole"), "content-type": "application/json" }, body: '{"all":true}' })`);
    await page.run(`document.querySelector("[data-name=start]").click()`);
    await page.until(`document.querySelector(".screen").hidden && document.querySelector(".top-state .state").textContent === "Ready"`, "the chat, the engine ready");
    await page.run(`(() => { const box = document.querySelector(".box"); box.value = "Add a dark-mode toggle to the settings page. Keep the choice in localStorage and follow the system theme until someone picks one."; box.dispatchEvent(new Event("input")); document.querySelector(".send").click(); })()`);
    await page.until(`!document.querySelector(".stop") && document.querySelectorAll(".reply").length >= 2`, "the task's end");
    if (real) {
        // The chat with the engine's panel beside it, then the Engine screen: both show the session's figures.
        await page.until(`document.querySelector("#side-engine")?.innerText.includes("tok/s")`, "the engine's panel");
        await shot("chat.png");
        await go("Engine");
        await page.until(`document.querySelector(".screen:not([hidden])")?.innerText.includes("Tokens a pass")`, "the Engine screen");
        await shot("engine.png");
        await go("Chat");
        await page.until(`document.querySelector(".screen").hidden`, "the chat again");
    }
    await page.run(`document.querySelector(".strip-files")?.click() ?? document.querySelector("#side-tab-files").click()`);
    await page.run(`(() => { document.querySelector(".files-read").open = true; document.querySelector('[data-key="read:settings.html"]').click(); })()`);
    await page.until(`document.querySelector(".pane-status")?.textContent === "Live"`, "the page live in the preview");
    await shot(real ? "preview.png" : "chat.png");
} finally {
    if (page.errors.length) console.log("the page's errors:\n" + [...new Set(page.errors)].join("\n"));
    page.close();
    host.quit();
    await host.ended;
    process.chdir(path.dirname(box.home));
    await removed(box.home);
}
process.exit(0);
