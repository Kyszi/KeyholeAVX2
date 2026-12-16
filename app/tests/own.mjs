// The check of a model of one's own: `node app/tests/own.mjs`. No model and no GPU: its settings' rules (and a file of
// before them read as it was), the engine's flags a start of one gets (app/engine/modes.mjs) beside the catalog's words'
// unchanged, the shed of the server's flags, the engine's check of its files (`keyhole-engine inspect`, which reads the
// files' headers alone: the scripted engine's, and this checkout's engine on the real files where they are on this PC),
// the host's calls that keep, check, choose and delete one, a start of one and a start its check refuses (with the
// scripted engine, app/tests/fake.mjs, in a scratch copy as app/tests/app.mjs has it), the log's lines of its files, and
// chat.sh's word `own` beside the app's.
import assert from "node:assert";
import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { PICKS, inspect, shellEnv } from "../app.mjs";
import { KEYHOLE } from "../common.mjs";
import { plan, served } from "../engine/modes.mjs";
import { start } from "../host/start.mjs";
import { reader } from "../host/status.mjs";
import { gitBash } from "../tools/run.mjs";
import { removed, scratch } from "./scratch.mjs";
import { OWN_MOST, contexts, launch, store } from "../settings.mjs";
import { apply, call, empty, listen } from "../web/state.js";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const { home, repo, work, port: free, log, starts, alive, engine } = await scratch("keyhole-own-");
process.chdir(work);
const slash = p => p.replaceAll("\\", "/");
// The files of the models of one's own here: small stand-ins the scripted engine reads (fake.mjs, `inspect`).
const files = path.join(home, "own files");
fs.mkdirSync(files);
const put = (name, text) => { const f = path.join(files, name); fs.writeFileSync(f, text); return fs.realpathSync.native(f); };
const fable = put("Fable-Q4_K_M.gguf", "no-table"), table = put("Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", "table"), whole = put("Whole-00001-of-00002.gguf", "whole");
const head = put("mtp-Mine-Q4_0.gguf", "head"), eyes = put("mmproj-F16.gguf", "eyes"), flashy = put("Flash-Tune.gguf", "flash"), junk = put("notes.gguf", "not gguf");

try {
    // 1. The settings. A file of before (v 1 and v 2, no models of one's own) reads as it did, with none; a model of one's
    // own is kept by its id, name and files, each file by its whole path and there; one whose file is gone when the
    // settings are read again stays kept (a drive not plugged in), and a change to another is not refused for it.
    const dir = path.join(home, "settings-check");
    fs.mkdirSync(dir);
    const old = path.join(dir, "old.json");
    fs.writeFileSync(old, JSON.stringify({ v: 2, mode: "qwen4-35b-q4", effort: "high", context: 65536, recent: [] }));
    const was = store(old).get();
    assert.deepStrictEqual([was.mode, was.effort, was.context, was.own, was.ownId], ["qwen4-35b-q4", "high", 65536, [], ""]);
    fs.writeFileSync(old, JSON.stringify({ v: 1, mode: "qwen", ramGb: 24 }));
    assert.deepStrictEqual([store(old).get().mode, store(old).get().ramGb, store(old).get().own], ["qwen", null, []]);
    const s = store(path.join(dir, "settings.json")), mine = { id: "fable", name: "Fable-5", model: fable, ple: table, mtp: "custom", mtpFile: head, vision: eyes };
    s.set({ own: [mine], ownId: "fable" });
    assert.deepStrictEqual(s.get().own, [{ ...mine, family: "" }]);
    const refused = [{ own: [{ ...mine, id: "Fable" }] }, { own: [{ ...mine, id: "a b" }] }, { own: [{ ...mine, name: "two words" }] }, { own: [{ ...mine, name: "a;rm -rf" }] },
        { own: [{ ...mine, model: "relative.gguf" }] }, { own: [{ ...mine, model: path.join(files, "gone.gguf") }] }, { own: [{ ...mine, ple: files }] }, { own: [{ ...mine, mtpFile: "" }] },
        { own: [{ ...mine, mtp: "sometimes" }] }, { own: [{ ...mine, family: "Llama" }] }, { own: [mine, { ...mine, id: "other" }] }, { own: [mine, { ...mine, name: "other" }] },
        { own: Array.from({ length: OWN_MOST + 1 }, (_, i) => ({ ...mine, id: `m${i}`, name: `m${i}` })) }, { own: {} }, { ownId: "Not an id" }, { ownId: "x\n" }];
    for (const set of refused) assert.throws(() => s.set(set), e => e.status === 400, JSON.stringify(set));
    assert.deepStrictEqual(s.get().own, [{ ...mine, family: "" }]); // nothing changed by a refusal
    assert.deepStrictEqual(s.set({ own: [{ ...mine, mtp: "off", mtpFile: head }] }).own[0].mtpFile, ""); // a head's file only with a head of one's own
    const gone = put("Gone.gguf", "x");
    s.set({ own: [mine, { ...mine, id: "gone", name: "Gone", model: gone, ple: "", mtp: "default", mtpFile: "", vision: "" }] });
    fs.rmSync(gone);
    const again = store(s.file);
    assert.deepStrictEqual(again.get().own.map(p => p.id), ["fable", "gone"]);
    again.set({ own: [...again.get().own, { ...mine, id: "third", name: "Third" }] });
    assert.deepStrictEqual(again.get().own.map(p => p.id), ["fable", "gone", "third"]);
    assert.throws(() => again.set({ own: [{ ...again.get().own[1], name: "Gone2" }] }), e => e.status === 400); // a changed one is checked whole
    // The settings a start of one gets: the served and exact ones (RAM, pictures, the head's switch, drafts), not a LoRA
    // adapter of either family; its contexts by its family.
    const given = launch({ ramGb: 20, vision: false, head: false, draft: 5, lora: "F.gguf", lora35: "Q.gguf", shed: 49152 }, "own");
    assert.deepStrictEqual([given.env, given.flags], [{ KEYHOLE_SHED: "49152", KEYHOLE_RAM_GB: "20", KEYHOLE_HEAD: "0", KEYHOLE_VISION: "0" }, ["--draft", "5"]]);
    assert.deepStrictEqual([contexts("own").at(-1), contexts("own", "Qwen4-35B-A3B").at(-1), contexts("own", "Qwen3.8-Flash-Next").at(-1)], [262144, 262144, 131072]);

    // 2. The engine's flags for a model of one's own: the model, its family's warm-up, the context and RAM, the n-gram
    // table, the head as chosen, pictures, its name, then the settings' flags; Qwen4-35B-A3B's switches as its 4-bit
    // words have them.
    const own = { ...mine, family: "Qwen4-35B-A3B" }, fixture4 = "engine/fixtures/qwen4-35b-warm-wiki-1200.bin", root = path.join(home, "root");
    fs.mkdirSync(root);
    const p = plan({ own }, { KEYHOLE_CTX: "65536" }, root, ["--draft", "5"]);
    assert.deepStrictEqual(p.args, [fable, fixture4, "--ctx", "65536", "--ram-gb", "16", "--ple", table, "--mtp", head, "--vision", eyes, "--name", "Fable-5", "--draft", "5"]);
    assert.deepStrictEqual([p.env, p.used, p.without, p.family], [{ KEYHOLE_SPARE_GB: "0.6", KEYHOLE_SAMPLING: "model", KEYHOLE_REJECT: "1", KEYHOLE_BAR: "0", KEYHOLE_HEAD_LIST: "65536", KEYHOLE_TABLE: "1", KEYHOLE_HALVES: "0", KEYHOLE_WARM: "share", KEYHOLE_PARK: "2" },
        ["mtp", "vision"], [], "Qwen4-35B-A3B"]);
    const args = (o, env = {}) => plan({ own: { ...own, ...o } }, env, root).args.slice(6);
    assert.deepStrictEqual([args({ mtp: "default" }), args({ mtp: "off" }), args({ ple: "", vision: "" }), args({}, { KEYHOLE_VISION: "0" }), args({}, { KEYHOLE_HEAD: "0" })], [
        ["--ple", table, "--mtp", "default", "--vision", eyes, "--name", "Fable-5"], ["--ple", table, "--no-mtp", "--vision", eyes, "--name", "Fable-5"], ["--mtp", head, "--name", "Fable-5"],
        ["--ple", table, "--mtp", head, "--name", "Fable-5"], ["--ple", table, "--no-mtp", "--vision", eyes, "--name", "Fable-5"]]);
    // Without a head neither rejection sampling nor the head's list; past 131,072 the keys in 16 bits and the old ones in RAM.
    const off = plan({ own: { ...own, mtp: "off" } }, { KEYHOLE_CTX: "262144", KEYHOLE_RAM_GB: "21" }, root);
    assert.deepStrictEqual([off.args.slice(2, 6), off.env.KEYHOLE_REJECT, off.env.KEYHOLE_HEAD_LIST, off.env.KEYHOLE_KV16, off.env.KEYHOLE_KVRAM], [["--ctx", "262144", "--ram-gb", "21"], undefined, undefined, "1", "1"]);
    // A head's file or a vision file that is gone: started without it, and named so; the model's file or its table gone, or
    // no family known: no start.
    const lost = path.join(files, "lost.gguf");
    const without = plan({ own: { ...own, mtpFile: lost, vision: lost } }, {}, root);
    assert.deepStrictEqual([without.args.slice(6), without.without], [["--ple", table, "--no-mtp", "--name", "Fable-5"], ["mtp", "vision"]]);
    assert.deepStrictEqual([{ model: lost }, { ple: lost }, { family: "" }].map(o => /^Fable-5 (needs|is not)/.test(plan({ own: { ...own, ...o } }, {}, root).error)), [true, true, true]);
    // Flash-Next's: its warm-up, 24 GB, the long prompt's products off the matrix units, none of Qwen4-35B-A3B's switches.
    const flash = plan({ own: { ...own, family: "Qwen3.8-Flash-Next", model: flashy, ple: "", mtp: "default" } }, {}, root);
    assert.deepStrictEqual([flash.args.slice(1, 6), flash.env], [["engine/fixtures/qwen-warm-wiki-1200.bin", "--ctx", "32768", "--ram-gb", "24"], { KEYHOLE_SPARE_GB: "0.6", KEYHOLE_SAMPLING: "model", KEYHOLE_MMA: "0", KEYHOLE_PARK: "2" }]);
    // The cache's warm-up where it is there, as for the catalog's words.
    fs.mkdirSync(path.join(root, "results", "cache", "qwen4-35b"), { recursive: true });
    fs.writeFileSync(path.join(root, "results", "cache", "qwen4-35b", "warm-wiki-1200.bin"), "");
    assert.strictEqual(plan({ own }, {}, root).args[1], "results/cache/qwen4-35b/warm-wiki-1200.bin");
    // The server's flags: the shed for a model of one's own of either family by its family, whatever its file's name; the
    // catalog's by their files' names, as before.
    const shed = { KEYHOLE_SHED: "49152" }, tail = a => a.slice(a.indexOf("--port"));
    assert.deepStrictEqual([tail(served(p.args, shed, 9000, "Qwen4-35B-A3B")), tail(served(flash.args, shed, 9000, "Qwen3.8-Flash-Next")), tail(served(p.args, shed, 9000))],
        [["--port", "9000", "--ctx", "65536", "--shed", "49152", "--shed-whole", "2"], ["--port", "9000", "--ctx", "32768", "--shed", "49152", "--shed-whole", "2"], ["--port", "9000", "--ctx", "65536"]]);
    // The catalog's words are as they were: their whole flags and switches (the command `node app/engine/modes.mjs WORD`
    // prints, as before this change); an exact word of a file in 4 to 6 bits with the head's list of 32,768 tokens and
    // those the context holds, the list of 65,536 alone where KEYHOLE_HEAD_SEEN is 0, and a never-waiting word without.
    const iq4 = plan("qwen4-35b-iq4xs", { KEYHOLE_CTX: "262144" }, root), q = plan("qwen", {}, root);
    assert.deepStrictEqual([iq4.args.map(slash), iq4.env, q.args.map(slash), q.env, tail(served(iq4.args, shed, 9000))], [
        ["models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "results/cache/qwen4-35b/warm-wiki-1200.bin", "--ctx", "262144", "--ram-gb", "16"],
        { KEYHOLE_SPARE_GB: "0.6", KEYHOLE_SAMPLING: "model", KEYHOLE_BAR: "0", KEYHOLE_HEAD_LIST: "32768", KEYHOLE_HEAD_SEEN: "4096", KEYHOLE_TABLE: "1", KEYHOLE_KV16: "1", KEYHOLE_KVRAM: "1", KEYHOLE_HALVES: "0", KEYHOLE_WARM: "share", KEYHOLE_PARK: "2" },
        ["models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf", "engine/fixtures/qwen-warm-wiki-1200.bin", "--ctx", "32768", "--ram-gb", "24", "--no-wait", "0"],
        { KEYHOLE_SPARE_GB: "0.6", KEYHOLE_SAMPLING: "model", KEYHOLE_MMA: "0" }, ["--port", "9000", "--ctx", "262144", "--shed", "49152", "--shed-whole", "4"]]);
    const lists = env => { const e = plan("qwen4-35b-iq4xs", env, root).env; return [e.KEYHOLE_HEAD_LIST, e.KEYHOLE_HEAD_SEEN]; };
    assert.deepStrictEqual([lists({ KEYHOLE_HEAD_SEEN: "0" }), lists({ KEYHOLE_HEAD_LIST: "0" }), lists({ KEYHOLE_HEAD_LIST: "65536" }), plan("qwen4-35b", {}, root).env.KEYHOLE_HEAD_SEEN],
        [["65536", undefined], [undefined, undefined], ["65536", "4096"], undefined]);

    // 3. The engine's check, with the scripted engine: what it said, the repacked tensors summed by name; a start that would
    // stop still gives the engine's answer (status 1); a file that is no GGUF; an engine that says nothing, or too late.
    const check = (o, ms) => inspect(engine, { model: fable, ple: "", mtp: "default", mtpFile: "", vision: "", ...o }, ms);
    const missing = await check({}), given2 = await check({ ple: table, mtp: "custom", mtpFile: head, vision: eyes });
    assert.deepStrictEqual([missing.ok, missing.ple.status, missing.errors.length, missing.family, missing.repacked], [false, "missing", 1, "Qwen4-35B-A3B", { tensors: 2, by: [{ tensors: "attn_q.weight", count: 2, from: ["Q4_K", "Q6_K"] }] }]);
    assert.deepStrictEqual([given2.ok, given2.ple.status, given2.mtp.mode, given2.mtp.file, given2.vision.fits], [true, "from --ple", "custom", head, true]);
    assert.deepStrictEqual([(await check({ model: junk })).errors, (await check({ model: flashy, mtp: "off" })).mtp.mode], [[`${junk}: it is not a GGUF file`], "off"]);
    process.env.FAKE_INSPECT_MS = "3000";
    const late = await check({}, 500);
    delete process.env.FAKE_INSPECT_MS;
    assert.deepStrictEqual([late.ok, late.errors], [false, ["the engine's check took more than 0.5 s"]]);
    assert.deepStrictEqual((await inspect([path.join(home, "no-engine.exe")], { model: fable, mtp: "off" })).errors, ["the engine's program was not found"]);
    // This checkout's engine on the real files' headers, where they are on this PC (no GPU, no model loaded).
    const real = [path.join(KEYHOLE, "engine", "target", "release", "keyhole-engine.exe"), path.join(KEYHOLE, "models", "Qwen4-35B-A3B-UD-GGUF", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
        path.join(KEYHOLE, "models", "Qwen4-35B-A3B-GGUF", "mtp-Qwen4-35B-A3B-Q4_0.gguf")];
    let ran = "the real engine's check skipped: its program or the model's files are not on this PC";
    if (real.every(f => fs.existsSync(f))) {
        const stock = await inspect([real[0]], { model: real[1], ple: "", mtp: "custom", mtpFile: real[2], vision: "" });
        assert.deepStrictEqual([stock.ok, stock.family, stock.ple.status, stock.mtp.mode, stock.mtp.type, stock.errors], [true, "Qwen4-35B-A3B", "in the model's file", "custom", "Q4_0", []]);
        const notGguf = await inspect([real[0]], { model: junk, ple: "", mtp: "off", mtpFile: "", vision: "" });
        assert.deepStrictEqual([notGguf.ok, notGguf.errors.length], [false, 1]);
        ran = "the real engine's check ran on UD-IQ4_XS's header";
    }

    // 4. The host's calls, with a scripted dialog that notes what it was asked.
    const asked = [], settings = store(path.join(home, "settings", "settings.json"));
    const dialog = (from, file, title) => { asked.push([file, title]); return Promise.resolve(file ? table : ""); };
    const host = await start({ engine: `http://127.0.0.1:${free}`, ctx: 0, effort: "medium", log, bash: gitBash(), chats: path.join(home, "chats"), quiet: true,
        claudeConfig: path.join(home, "claude.json"), app: { repo, bash: gitBash(), settings, engine, dialog, events: () => Promise.resolve("") } });
    const state = empty(), stop = new AbortController();
    listen(host.url, host.token, e => apply(state, e), stop.signal).catch(() => {});
    const post = (route, body) => call(host.url, host.token, route, body);
    const until = async (test, what, tries = 600) => {
        for (let i = 0; i < tries; i++, await sleep(25)) if (test(state)) return;
        throw new Error(`waited in vain for ${what}: ${JSON.stringify({ phase: state.app?.phase, why: state.app?.why })}`);
    };
    try {
        await until(s => s.app?.own, "the app's view");
        assert.deepStrictEqual([state.app.own.families, state.app.contextsOf.own.at(-1)], [["Qwen4-35B-A3B", "Qwen3.8-Flash-Next"], 262144]);
        // The file dialog's title is the host's own by what the page names, any other its first.
        assert.deepStrictEqual([(await post("/api/app/pick", { file: true, what: "ple" })).file, (await post("/api/app/pick", { file: true, what: "<b>" })).file], [table, table]);
        assert.deepStrictEqual(asked, [[true, PICKS.ple], [true, PICKS.lora]]);
        // A check of files not saved: what the engine said; a refusal of a file that is not there.
        const unsaved = await post("/api/app/own-check", { own: { model: fable, mtp: "default" } });
        assert.deepStrictEqual([unsaved.status, unsaved.check.ok, unsaved.check.ple.status], [200, false, "missing"]);
        assert.deepStrictEqual(await post("/api/app/own-check", { own: { model: path.join(files, "gone.gguf") } }), { status: 400, error: "the model's file: there is no such file" });
        // A save: an id from its name, chosen; a second of the same name another id; a name that is no plain name refused.
        const saved = await post("/api/app/own-save", { own: { name: "Fable-5", model: fable, ple: "", mtp: "default", vision: "" } });
        assert.deepStrictEqual([saved.status, saved.id, saved.settings.ownId], [200, "fable-5", "fable-5"]);
        assert.deepStrictEqual((await post("/api/app/own-save", { own: { name: "Whole", model: whole, mtp: "off" } })).id, "whole");
        assert.strictEqual((await post("/api/app/own-save", { own: { name: "rm -rf /", model: whole } })).status, 400);
        // A saved one's check keeps the family found with it; a change of its files forgets it until the next check.
        assert.strictEqual((await post("/api/app/own-check", { id: "whole" })).check.ok, true);
        assert.deepStrictEqual(settings.get().own.map(o => [o.id, o.family]), [["fable-5", ""], ["whole", "Qwen4-35B-A3B"]]);
        // A start the check refuses (no n-gram table): says why, in the engine's words, and starts nothing.
        await post("/api/app/own-choose", { id: "fable-5" });
        assert.deepStrictEqual(await post("/api/app/start", { mode: "own", context: 32768, folder: work }), { status: 200 });
        await until(s => s.app.phase === "ended", "the refused start");
        assert.match(state.app.why, /^Fable-5 would not start: .* has no per_layer_token_embd\.weight/);
        assert.strictEqual(starts().length, 0);
        // With the table named: a start of the model chosen, its flags and the server's, the shed by its family; the facts.
        const fixed = await post("/api/app/own-save", { own: { ...settings.get().own[0], ple: table, mtp: "custom", mtpFile: head, vision: eyes } });
        assert.deepStrictEqual([fixed.id, fixed.settings.own[0].family], ["fable-5", ""]);
        await post("/api/app/settings", { set: { shed: 49152 } });
        assert.deepStrictEqual(await post("/api/app/start", { mode: "own", own: "fable-5", context: 65536, folder: work }), { status: 200 });
        await until(s => s.app.phase === "ready" && s.status.ready, "the engine to answer");
        const [first] = starts();
        assert.deepStrictEqual(first.args.slice(2).map(a => (a.startsWith(home) ? a.slice(home.length) : a)), ["--ctx", "65536", "--ram-gb", first.args[5], "--ple", `${path.sep}own files${path.sep}Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`,
            "--mtp", `${path.sep}own files${path.sep}mtp-Mine-Q4_0.gguf`, "--vision", `${path.sep}own files${path.sep}mmproj-F16.gguf`, "--name", "Fable-5", "--port", String(free), "--ctx", "65536", "--shed", "49152", "--shed-whole", "2"]);
        assert.deepStrictEqual([first.args[0], first.env.KEYHOLE_REJECT, first.env.KEYHOLE_WARM, state.app.ran.own, settings.get().own[0].family, settings.get().mode, settings.get().ownId],
            [fable, "1", "share", { id: "fable-5", name: "Fable-5" }, "Qwen4-35B-A3B", "own", "fable-5"]);
        // A context its family does not take, and a model not saved, are refused; the deletion of the chosen one unchooses it.
        await post("/api/app/stop");
        await until(s => s.app.phase === "idle", "the stop");
        assert.deepStrictEqual([(await post("/api/app/start", { mode: "own", own: "fable-5", context: 524288, folder: work })).status, (await post("/api/app/start", { mode: "own", own: "nobody", folder: work })).status], [400, 400]);
        const deleted = await post("/api/app/own-delete", { id: "fable-5" });
        assert.deepStrictEqual([deleted.settings.own.map(o => o.id), deleted.settings.ownId, (await post("/api/app/own-delete", { id: "fable-5" })).status], [["whole"], "", 400]);
        assert.ok(!alive(first.pid), "the engine's process is gone");
    } finally {
        stop.abort();
        host.quit();
        await host.ended;
    }

    // 5. The log's lines of a model's files, as the page shows them: the head chosen or why none, the table given apart,
    // the tensors repacked.
    const lines = path.join(home, "own.log");
    fs.writeFileSync(lines, "MTP: default, G:/m/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf (Q4_0)\n  the n-gram (engram, PLE) table from G:/m/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file (IQ4_NL, 1.23 GB), given with --ple\n"
        + "  repacked in Q8_0 as they load, 344 tensors the engine has no product for in their file's packing there: 10 attn_q.weight (Q4_K)\n");
    const r = reader(lines, "low");
    r.poll();
    assert.deepStrictEqual([r.view().rows.find(([name]) => name === "Files")[1], r.view().counts.mtp, r.view().note], ["drafting head mtp-Qwen4-35B-A3B-Q4_0.gguf (Q4_0, default); n-gram table Qwen4-35B-A3B-engram-IQ4_NL.gguf_file (IQ4_NL, 1.23 GB, given apart); 344 tensors repacked in Q8_0",
        { mode: "default", file: "G:/m/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf", type: "Q4_0" }, ""]);
    fs.appendFileSync(lines, "MTP: warning: the head of mtp-x.gguf does not fit: its token_embd.weight is [2560, 248320]; writing without a drafting head\nMTP: off: the model writes without a drafting head\n");
    r.poll();
    assert.deepStrictEqual([r.view().counts.mtp, r.view().note], [{ mode: "off" }, "No drafting head: the head of mtp-x.gguf does not fit: its token_embd.weight is [2560, 248320]; writing without a drafting head"]);

    // 6. chat.sh's word `own` gives the engine what the app's plan gives it (KEYHOLE_DRY: what would run, nothing runs),
    // with each head's choice; without KEYHOLE_OWN_MODEL it says what it needs.
    const bash = (more, args = ["own"]) => new Promise(resolve => execFile(gitBash(), [path.join(KEYHOLE, "chat.sh"), ...args], { encoding: "utf8", env: shellEnv(gitBash(), { KEYHOLE_DRY: "1", KEYHOLE_COMMAND: "serve", ...more }) },
        (error, stdout, stderr) => resolve([stdout.trim(), stderr.trim(), error ? 1 : 0])));
    for (const mtp of ["default", "off", head]) {
        const more = { KEYHOLE_OWN_MODEL: whole, KEYHOLE_OWN_PLE: table, KEYHOLE_OWN_MTP: mtp, KEYHOLE_OWN_VISION: eyes, KEYHOLE_OWN_FAMILY: "Qwen4-35B-A3B", KEYHOLE_CTX: "65536" };
        const app = plan({ own: { name: "Whole", model: whole, ple: table, mtp: ["default", "off"].includes(mtp) ? mtp : "custom", mtpFile: mtp, vision: eyes, family: "Qwen4-35B-A3B" } }, { KEYHOLE_CTX: "65536" }, KEYHOLE);
        assert.deepStrictEqual(await bash(more), [`./engine/target/release/keyhole-engine.exe serve ${app.args.join(" ")}`, "", 0], mtp);
    }
    assert.deepStrictEqual(await bash({ KEYHOLE_OWN_MODEL: "" }), ["", "own needs KEYHOLE_OWN_MODEL, the model's GGUF file (its first part, where it is split)", 1]);
    assert.ok((await bash({}, ["models"]))[0].split("\n").some(line => line.startsWith("own\t")), "own is among chat.sh's words");
    console.log(`ok: settings, plans, the shed, the engine's check, the host's calls, a start refused and a start, the log's lines, chat.sh's own; ${ran}`);
} finally {
    process.chdir(os.tmpdir());
    await removed(home); // a scripted engine's watcher may hold it for some seconds after its end
}
process.exit(0);
