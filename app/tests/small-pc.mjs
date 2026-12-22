// The app on a PC smaller than the records' one: a laptop of 16 GB of RAM (pc16.mjs) with an 8 GB NVIDIA card, an RTX
// 3070 Laptop GPU, which the scripted engine answers for (FAKE_GPU, app/tests/fake.mjs). The GPU is the engine's own
// answer on every system (app/pc.mjs): on such a laptop the registry gave no memory for the card, and the page reckoned
// every file for a 16 GB card. A real browser without a window, the real host over a scratch copy of the launch scripts.
//
//   node app/tests/small-pc.mjs
import "./pc16.mjs";
import assert from "node:assert";
import path from "node:path";
import { start } from "../host/start.mjs";
import { store } from "../settings.mjs";
import { gitBash } from "../tools/run.mjs";
import { open } from "./browser.mjs";
import { MODEL_FILES, removed, scratch, sparse } from "./scratch.mjs";

process.env.FAKE_GPU = JSON.stringify({ name: "NVIDIA GeForce RTX 3070 Laptop GPU", bytes: 8589934592, budget: 7600000000, integrated: false, simd: "avx2" });
process.env.FAKE_LOAD_MS = "1500";
const box = await scratch("keyhole-small-pc-");
const settings = store(box.settings), models = path.join(box.home, "models");
sparse(models, MODEL_FILES);
settings.set({ models });
process.chdir(box.work);
const host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true, window: true,
    claudeConfig: path.join(box.home, "claude.json"), app: { repo: box.repo, bash: gitBash(), settings, engine: box.engine } });
const page = await open(host.url + "/", box.home, { width: 1240, height: 900 });
const go = name => page.run(`[...document.querySelectorAll(".place")].find(b => b.textContent.startsWith(${JSON.stringify(name)})).click()`);
try {
    // The Start card: UD-IQ4_XS on this laptop reads part of its experts from the drive, its row says so, and its
    // context is the longest exact one for an 8 GB card.
    await page.until(`document.querySelector("[data-name=spread] .spread-source .fit")`, "the experts' row with this PC's figures");
    assert.deepStrictEqual(await page.run(`[document.querySelector("[data-name=file]").value, /^Reads up to \\d+ GB from the drive\\. $/.test(document.querySelector(".spread-source .fit").textContent),
        / NVIDIA GeForce RTX 3070 Laptop GPU, 8 GB; 15\\.7 GB of RAM\\./.test(document.querySelector(".spread-source").textContent), document.querySelector("[data-name=context]").selectedOptions[0].textContent]`),
        ["Qwen4-35B-A3B-UD-IQ4_XS", true, true, "Auto: 48k tokens"]);
    // The Models screen: this PC by its card, the engine's answer; no file of 4 bits or more fits, so the picks are the
    // stock model's files that read the least from the drive, each nearer the 8-bit file than the one before; no tag,
    // where fewer than two files fit. The VRAM other programs hold is the engine's watch on Windows (the scripted engine's:
    // 0.84 GB); on Linux the app reads it from the driver's mem_info_vram files (amdgpu's), which a PC without such a card
    // lacks, GitHub's runner among them: there the records' 1.0 GB stands in, and the picks are the same.
    await go("Models");
    await page.until(`document.querySelector(".models-pc") && document.querySelector(".mfiles")`, "the Models screen");
    const held = "(, [\\d.]+ GB of it held by other programs)" + (process.platform === "linux" ? "?" : "");
    assert.match(await page.run(`document.querySelector(".models-pc").textContent`),
        new RegExp(`^This PC: NVIDIA GeForce RTX 3070 Laptop GPU, 8 GB${held}; 16 GB of RAM, 10 GB of it for experts\\. Fit is reckoned at a context of 49,152\\.$`));
    assert.deepStrictEqual(await page.run(`[!!document.querySelector(".picks-note"), [...document.querySelectorAll(".model-pick")].map(p => [p.querySelector(".pick-kind").textContent, p.querySelector(".pick-name").textContent]), document.querySelectorAll(".mfiles .tag.good").length]`),
        [true, [["Fits this PC", "Qwen4-35B-A3B-UD-IQ2_XXS"], ["Nearer the 8-bit file", "Qwen4-35B-A3B-UD-Q2_K_XL"], ["Nearest of the three", "Qwen4-35B-A3B-UD-Q3_K_XL"]], 0]);
    // A check of a file here by its SHA-256 has its line over the tabs, with Stop, and the Models place its mark.
    await page.run(`document.querySelector("[data-name='file-Qwen4-35B-A3B-UD-IQ4_XS']").click()`);
    await page.until(`document.querySelector("[data-name='check-Qwen4-35B-A3B-UD-IQ4_XS']")`, "its Check");
    await page.run(`document.querySelector("[data-name='check-Qwen4-35B-A3B-UD-IQ4_XS']").click()`);
    await page.until(`document.querySelector("[data-name=models-job]")`, "the check's line");
    assert.deepStrictEqual(await page.run(`[document.querySelector("[data-name=models-job] .models-job-name").textContent, !!document.querySelector("[data-name=job-stop]"), /^\\d+%$/.test(document.querySelector(".place .place-job")?.textContent ?? "")]`),
        ["Qwen4-35B-A3B-UD-IQ4_XS", true, true]);
    await page.run(`document.querySelector("[data-name=job-stop]").click()`);
    await page.until(`!document.querySelector("[data-name=models-job]")`, "the check stopped");
    // The fit is at the last start's context, a file's at its longest where it takes less, and the line says so: the
    // 8-bit file's row is the same after a start at 524,288 as after one at its own longest, 262,144.
    const rows = [];
    for (const context of [262144, 524288]) {
        assert.strictEqual(await page.run(`fetch("/api/app/settings", { method: "POST", headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole"), "content-type": "application/json" }, body: ${JSON.stringify(JSON.stringify({ set: { context } }))} }).then(r => r.status)`), 200);
        await page.until(`document.querySelector(".models-pc").textContent.endsWith(" Fit is reckoned at a context of ${context.toLocaleString("en-US")}, or a file's longest where that is less.")`, `the fit at ${context}`);
        rows.push(await page.run(`document.querySelector("[data-name='file-Qwen4-35B-A3B-Q8_0']").closest("tr").textContent`));
    }
    assert.ok(/ GB drive/.test(rows[0]) && rows[0] === rows[1], JSON.stringify(rows));
    if (page.errors.length) throw new Error("the page's errors:\n" + [...new Set(page.errors)].join("\n"));
    console.log("ok: a laptop's card read from the engine, its experts' row, the picks where no 4-bit file fits, no tags, a check's line and mark, each file's fit within its longest context");
} finally {
    page.close();
    host.quit();
    await host.ended;
    process.chdir(path.dirname(box.home));
    await removed(box.home);
}
process.exit(0);
