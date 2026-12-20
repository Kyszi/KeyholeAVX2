// OpenCode set up for the engine (app/opencode.mjs): its settings file found as OpenCode finds it, the provider added
// to a file that is not there, to one with settings of its own and to one under OpenCode's other name, the file as it was
// kept, a second set-up for another start, a file with comments left as it is, Undo, and the terminal's command against a
// server that answers as the engine does. No engine, no window, nothing outside a scratch folder:
//   node app/tests/opencode.mjs
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import { NAME, added, opencodeFile, opencodeState, setUp, undo } from "../opencode.mjs";

const top = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-opencode-")), was = process.env.XDG_CONFIG_HOME;
process.env.XDG_CONFIG_HOME = top; // OpenCode's folder is $XDG_CONFIG_HOME/opencode where that is set, as OpenCode has it
const dir = path.join(top, "opencode"), json = path.join(dir, "opencode.json"), jsonc = path.join(dir, "opencode.jsonc");
const served = { url: "http://127.0.0.1:8080", id: "Qwen4-35B-A3B-UD-IQ4_XS", ctx: 262144, sees: true };
const read = f => JSON.parse(fs.readFileSync(f, "utf8"));
const entry = (s = served) => ({ npm: "@ai-sdk/openai-compatible", name: "Keyhole", options: { baseURL: `${s.url}/v1` },
    models: { [s.id]: { name: `${s.id} (Keyhole)`, tool_call: true, limit: { context: s.ctx, output: s.ctx / 4 },
        modalities: { input: s.sees ? ["text", "image"] : ["text"], output: ["text"] } } } });
try {
    // No file: opencode.json, made with OpenCode's schema, the provider and its model; Undo removes the file it made.
    assert.equal(opencodeFile(), json);
    assert.deepEqual(opencodeState(served), { file: json, set: false, other: false, text: JSON.stringify({ provider: { [NAME]: entry() }, model: `${NAME}/${served.id}` }, null, 2) });
    assert.equal(setUp(served).set, true);
    assert.deepEqual(read(json), { $schema: "https://opencode.ai/config.json", provider: { keyhole: entry() }, model: "keyhole/Qwen4-35B-A3B-UD-IQ4_XS" });
    assert.equal(fs.existsSync(json + ".before-keyhole"), false); // nothing was there to keep
    undo();
    assert.equal(fs.existsSync(json), false);
    assert.equal(fs.existsSync(dir), true);
    undo(); // with nothing there, nothing is made
    // The lines for another device's OpenCode have the key it must send.
    assert.deepEqual(added({ ...served, key: "a-key-for-devices" }).provider.keyhole.options, { baseURL: `${served.url}/v1`, apiKey: "a-key-for-devices" });
    assert.equal(fs.existsSync(json), false);

    // A file of the person's: kept as it was, the provider added beside theirs and the model made Keyhole's; a second
    // set-up for another start keeps the first copy; Undo puts back their model and leaves the rest as they had it.
    const theirs = { $schema: "https://opencode.ai/config.json", theme: "opencode", model: "anthropic/claude-sonnet-5-5",
        provider: { lmstudio: { npm: "@ai-sdk/openai-compatible", options: { baseURL: "http://127.0.0.1:1234/v1" }, models: { gemma: {} } } }, autoupdate: true };
    const text = JSON.stringify(theirs, null, 4).replace(/\n/g, "\r\n");
    fs.writeFileSync(json, "﻿" + text);
    assert.deepEqual([opencodeState(served).set, opencodeState(served).other], [false, false]);
    setUp(served);
    assert.equal(fs.readFileSync(json + ".before-keyhole", "utf8"), "﻿" + text);
    assert.deepEqual(read(json), { ...theirs, provider: { ...theirs.provider, keyhole: entry() }, model: "keyhole/Qwen4-35B-A3B-UD-IQ4_XS" });
    const other = { ...served, id: "Qwen4-35B-A3B-UD-Q5_K_M", ctx: 131072, sees: false };
    assert.deepEqual([opencodeState(other).set, opencodeState(other).other], [false, true]);
    setUp(other);
    assert.deepEqual([opencodeState(other).set, opencodeState(served).other], [true, true]);
    assert.deepEqual(read(json).provider.keyhole, entry(other));
    assert.equal(fs.readFileSync(json + ".before-keyhole", "utf8"), "﻿" + text); // the first copy, not the second state
    undo();
    assert.deepEqual(read(json), theirs);
    assert.equal(fs.existsSync(json + ".before-keyhole"), false);
    // Their model changed meanwhile is theirs: Undo leaves it.
    setUp(served);
    fs.writeFileSync(json, JSON.stringify({ ...read(json), model: "openai/gpt-6" }));
    undo();
    assert.deepEqual(read(json), { ...theirs, model: "openai/gpt-6" });

    // opencode.jsonc beside opencode.json: OpenCode reads it last and changes it itself, so it is the one changed here.
    fs.writeFileSync(jsonc, JSON.stringify({ share: "disabled" }));
    assert.equal(opencodeFile(), jsonc);
    setUp(served);
    assert.deepEqual(read(jsonc), { share: "disabled", provider: { keyhole: entry() }, model: "keyhole/Qwen4-35B-A3B-UD-IQ4_XS" });
    assert.deepEqual(read(json), { ...theirs, model: "openai/gpt-6" });
    undo();
    assert.deepEqual(read(jsonc), { share: "disabled" });

    // Comments: left as they are, with the lines to add by hand.
    const commented = '{\n  // my theme\n  "theme": "opencode",\n}\n';
    fs.writeFileSync(jsonc, commented);
    const state = opencodeState(served);
    assert.match(state.error, /is not plain JSON .* add these lines to it by hand/);
    assert.equal(state.text, JSON.stringify({ provider: { keyhole: entry() }, model: "keyhole/Qwen4-35B-A3B-UD-IQ4_XS" }, null, 2));
    assert.throws(() => setUp(served), /is not plain JSON/);
    assert.throws(() => undo(), /is not plain JSON/);
    assert.equal(fs.readFileSync(jsonc, "utf8"), commented);
    assert.equal(fs.existsSync(jsonc + ".before-keyhole"), false);
    fs.rmSync(jsonc);

    // The terminal's command: the engine's /v1/models says the model, its context and whether it sees pictures.
    const server = http.createServer((req, res) => {
        res.writeHead(req.url === "/v1/models" ? 200 : 404, { "content-type": "application/json" });
        res.end(JSON.stringify({ object: "list", data: [{ id: "scripted", object: "model", keyhole: { context: 65536, pictures: false } }] }));
    });
    await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
    const url = `http://127.0.0.1:${server.address().port}`, script = path.join(import.meta.dirname, "..", "opencode.mjs"), run = promisify(execFile);
    const said = await run(process.execPath, [script, url + "/v1/"], { env: process.env });
    assert.match(said.stdout, /^OpenCode uses scripted at http:\/\/127\.0\.0\.1:\d+ now/);
    assert.deepEqual(read(json).provider.keyhole, entry({ url, id: "scripted", ctx: 65536, sees: false }));
    assert.equal(read(json).model, "keyhole/scripted");
    assert.match((await run(process.execPath, [script, "--undo"], { env: process.env })).stdout, /^OpenCode no longer uses Keyhole: /);
    assert.deepEqual(read(json), { ...theirs, model: "openai/gpt-6" });
    server.close();
    const none = await run(process.execPath, [script, url], { env: process.env }).then(() => null, e => e);
    assert.equal(none?.code, 1);
    assert.match(none.stderr, /no Keyhole engine answers at /);
    console.log("ok: OpenCode set up, kept as it was, set up again, left alone with comments, undone, and from the terminal");
} finally {
    if (was === undefined) delete process.env.XDG_CONFIG_HOME;
    else process.env.XDG_CONFIG_HOME = was;
    fs.rmSync(top, { recursive: true, force: true });
}
