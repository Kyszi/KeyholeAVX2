#!/usr/bin/env node
// OpenCode (opencode.ai) set up for the engine, at the person's word: OpenCode's own settings file is given a provider
// named keyhole, an OpenAI-compatible server at the engine's address with the engine's model, its context and whether
// it sees pictures, and that model is made OpenCode's. The file is the one OpenCode reads for its user: opencode.json in
// the folder opencode of ~/.config (or of $XDG_CONFIG_HOME where that is set), or opencode.jsonc where that is there,
// which OpenCode reads last and changes itself. The provider is written in the form OpenCode 1 reads (`provider`, `npm`,
// `options.baseURL`, `modalities`), which OpenCode 2 also takes, without the fields OpenCode 2 warns about; OpenCode 2's
// own form (`providers`) would stop OpenCode 1 from starting.
//
// Before the first change the file as it was is kept beside it (NAME.before-keyhole), and Undo takes out what was put
// in: the provider, and OpenCode's model where it is still Keyhole's, put back as that copy has it. A file that is not
// plain JSON (OpenCode also reads comments) is left as it is: written again, it would lose its comments, so the lines are
// shown to be added by hand. The Engine screen's card "Use it from other programs" calls this (web/screens/connect.js);
// from a terminal, for an engine that serve.sh or code.sh started:
//
//   node app/opencode.mjs [URL]     set OpenCode up for the engine at URL (http://127.0.0.1:8080 if none is given)
//   node app/opencode.mjs --undo    take it out again
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { fold } from "./common.mjs";

export const NAME = "keyhole"; // the provider's name in OpenCode's file, which OpenCode's model names it by: keyhole/ID
const KEPT = ".before-keyhole"; // the file as it was before the first change, beside it
const record = v => !!v && typeof v === "object" && !Array.isArray(v);

/** OpenCode's settings file for this PC's user, as OpenCode finds it: of its two names, the one it reads last of those
 *  that are there, else opencode.json. */
export function opencodeFile(env = process.env) {
    const dir = path.join(env.XDG_CONFIG_HOME || path.join(os.homedir(), ".config"), "opencode");
    const names = ["opencode.json", "opencode.jsonc"].map(name => path.join(dir, name));
    return names.filter(f => fs.existsSync(f)).at(-1) ?? names[0];
}

/** What Keyhole adds for the engine at `url` serving the model `id` with a context of `ctx` tokens, seeing pictures or
 *  not (`sees`): the provider, with the `key` that another device's OpenCode needs, and the model OpenCode is to use. A
 *  reply is asked for up to a quarter of the context, as code.sh asks it of Claude Code, so that a conversation keeps room
 *  for its prompt. */
export function added({ url, id, ctx, sees, key }) {
    const model = { name: `${id} (Keyhole)`, tool_call: true, limit: { context: ctx, output: Math.floor(ctx / 4) },
        modalities: { input: sees ? ["text", "image"] : ["text"], output: ["text"] } };
    return { provider: { [NAME]: { npm: "@ai-sdk/openai-compatible", name: "Keyhole", options: { baseURL: `${url}/v1`, ...(key && { apiKey: key }) }, models: { [id]: model } } },
        model: `${NAME}/${id}` };
}

/** The file's settings, or why they are not changed here. A file that is not there, or is empty, holds none. */
function read(file) {
    const text = fs.existsSync(file) ? fs.readFileSync(file, "utf8").replace(/^﻿/, "") : "";
    if (!text.trim()) return { config: {} };
    try {
        const config = JSON.parse(text);
        if (record(config)) return { config };
    } catch {}
    return { error: `${file} is not plain JSON (it may have comments, which a rewrite would lose), so it was left as it is: add these lines to it by hand` };
}

function write(file, config) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file + ".writing", JSON.stringify(config, null, 2) + "\n");
    fs.renameSync(file + ".writing", file);
}

/** Whether OpenCode is set up for the engine `served` (url, id, ctx, sees): the file, `set` (its provider keyhole is
 *  this engine's, model and context alike), `other` (it is there, for another start of the engine), `error` where the
 *  file is not read here, and `text`, the lines to add by hand. */
export function opencodeState(served) {
    const file = opencodeFile(), { config, error } = read(file), mine = added(served);
    const there = config?.provider?.[NAME], want = mine.provider[NAME];
    const set = record(there) && there.options?.baseURL === want.options.baseURL && JSON.stringify(there.models) === JSON.stringify(want.models);
    return { file, set, other: !set && record(there), ...(error && { error }), text: JSON.stringify(mine, null, 2) };
}

/** OpenCode set up for the engine `served`: the provider added (or put in place of Keyhole's from before), its model made
 *  OpenCode's, the file as it was kept first. Throws where the file is not plain JSON. */
export function setUp(served) {
    const file = opencodeFile(), { config, error } = read(file);
    if (error) throw new Error(error);
    if (fs.existsSync(file) && !fs.existsSync(file + KEPT)) fs.copyFileSync(file, file + KEPT);
    const mine = added(served), fresh = !Object.keys(config).length;
    write(file, { ...(fresh && { $schema: "https://opencode.ai/config.json" }), ...config,
        provider: { ...(record(config.provider) ? config.provider : {}), ...mine.provider }, model: mine.model });
    return opencodeState(served);
}

/** What setUp added, taken out: the provider, and OpenCode's model where it is still Keyhole's, put back as it was
 *  before (or none). A file that was made here and holds nothing else now is removed; the copy of the file as it was is
 *  removed once it is no longer needed, so that a later set-up keeps the file as it is then. Gives the file's path. */
export function undo() {
    const file = opencodeFile(), kept = file + KEPT, { config, error } = read(file);
    if (error) throw new Error(error);
    if (fs.existsSync(file)) {
        const before = fs.existsSync(kept) ? read(kept).config ?? {} : {};
        if (record(config.provider)) {
            delete config.provider[NAME];
            if (!Object.keys(config.provider).length) delete config.provider;
        }
        if (typeof config.model === "string" && config.model.startsWith(NAME + "/")) {
            if (typeof before.model === "string" && !before.model.startsWith(NAME + "/")) config.model = before.model;
            else delete config.model;
        }
        if (!fs.existsSync(kept) && Object.keys(config).every(k => k === "$schema")) fs.rmSync(file);
        else write(file, config);
        fs.rmSync(kept, { force: true });
    }
    return file;
}

if (process.argv[1] && fold(fs.realpathSync(process.argv[1])) === fold(fileURLToPath(import.meta.url))) {
    const args = process.argv.slice(2), undoing = args.includes("--undo");
    const url = (args.find(a => !a.startsWith("--")) ?? "http://127.0.0.1:8080").replace(/\/+$/, "").replace(/\/v1$/, "");
    try {
        if (undoing) {
            console.log(`OpenCode no longer uses Keyhole: ${undo()}`);
            process.exit(0);
        }
        // The engine says what it serves: its model's id, its context and whether it sees pictures (GET /v1/models).
        const models = await fetch(`${url}/v1/models`, { signal: AbortSignal.timeout(5000) }).then(res => (res.ok ? res.json() : null), () => null);
        const m = models?.data?.[0], says = m?.keyhole;
        if (!says?.context) throw new Error(`no Keyhole engine answers at ${url}: start one (serve.sh or code.sh), or name its address`);
        const served = { url, id: String(m.id), ctx: Number(says.context), sees: says.pictures === true };
        console.log(`OpenCode uses ${served.id} at ${url} now (${setUp(served).file}); \`node app/opencode.mjs --undo\` takes it out`);
    } catch (e) {
        console.error(e.message);
        process.exit(1);
    }
}
