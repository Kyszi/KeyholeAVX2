// "Use it from other programs", on the Engine screen, open until folded: the addresses the engine answers on (on the Start
// page, those the start will), its model's id and context, and for a few coding tools what to set, ready to copy
// (docs/other-tools.md says the same, with the reasons); where the network's other devices are let in, the same for a
// program on one of them, with the key. The setting that lets them in (`lan`, app/settings.mjs) has its switch here as
// well as on the Settings screen; the engine that runs takes it at once (app.mjs, `switchLan`), and one that cannot
// takes it at its next start, which the card then offers. Under the switch, this PC's addresses they are let in on as
// they change, and those left closed to them, a VPN's or a virtual machine's (app/engine/lan.mjs).
// Another program's settings are written only for OpenCode, at the person's word, and taken out again by
// Undo (app/opencode.mjs); everything else is pasted by the person.
import { coloured } from "../ui/blocks.js";
import { copyButton } from "../ui/copy.js";
import { el, number } from "../ui/dom.js";
import { post } from "../ui/page.js";
import { set } from "./setting-row.js";

let open = true, chosen = "vscode", there = false; // kept across the screen's drawings; `there`: for a program on another device
let oc = null, asking = ""; // OpenCode's settings as the host last told them, for the start they were asked for; a call under way

/** Each tool's settings for an engine at `url` (http://127.0.0.1:PORT) that serves the model `id` with a context of
 *  `ctx` tokens: its key and name, where the settings go, and the texts to paste, each with its label and language.
 *  A reply is asked for up to a quarter of the context, as code.sh asks it of Claude Code, so that a conversation keeps
 *  room for its prompt. `key`: what a program on another device must send; on this PC the API key is any text, since the
 *  engine asks for none and some tools want one. */
export function setups({ url, id, ctx, key }) {
    const api = `${url}/v1`, out = Math.floor(ctx / 4);
    return [
        { key: "vscode", name: "VS Code", where: "Copilot Chat through the extension GitHub Copilot LLM Gateway: its command \"Configure Server\" takes the address "
            + `${url} (without /v1), and ${key ? "the API key above" : "no API key"}. It reads the context from the engine; where it does not, this line in settings.json gives it.`,
          texts: [{ label: "settings.json", lang: "json", text: `"github.copilot.llm-gateway.modelContextWindows": { ${JSON.stringify(id)}: ${ctx} }` }] },
        { key: "cline", name: "Cline", where: "Cline's settings, with the API provider \"OpenAI Compatible\"; the context and the reply's length are under Model Configuration.",
          texts: [{ label: "Cline's fields", lang: "text", text: [`API Provider: OpenAI Compatible`, `Base URL: ${api}`, `API Key: ${key ?? "keyhole"}`, `Model ID: ${id}`,
              `Context Window Size: ${ctx}`, `Max Output Tokens: ${out}`].join("\n") }] },
        { key: "continue", name: "Continue", where: "Continue's config.yaml, in the .continue folder of your user folder; where it has models already, the entry joins them.",
          texts: [{ label: "config.yaml", lang: "yaml", text: [`name: Keyhole`, `version: 1.0.0`, `schema: v1`, `models:`, `  - name: Keyhole`, `    provider: openai`,
              `    model: ${id}`, `    apiBase: ${api}`, `    apiKey: ${key ?? "keyhole"}`, `    roles:`, `      - chat`, `      - edit`, `      - apply`,
              `    defaultCompletionOptions:`, `      contextLength: ${ctx}`, `      maxTokens: ${out}`].join("\n") }] },
        { key: "aider", name: "Aider", where: "Aider in PowerShell, in the project's folder; the second file, .aider.model.metadata.json in your user folder, gives it the context.",
          texts: [{ label: "PowerShell", lang: "powershell", text: [`$env:OPENAI_API_BASE = "${api}"`, `$env:OPENAI_API_KEY = "${key ?? "keyhole"}"`, `aider --model openai/${id}`].join("\n") },
              { label: ".aider.model.metadata.json", lang: "json", text: JSON.stringify({ [`openai/${id}`]: { max_input_tokens: ctx - out, max_output_tokens: out, max_tokens: out, litellm_provider: "openai", mode: "chat" } }, null, 2) }] },
        { key: "opencode", name: "OpenCode", where: key ? "These lines go in OpenCode's settings on the other device, .config/opencode/opencode.json in the user folder, or in a project's opencode.json."
            : "Keyhole can add itself to OpenCode's own settings as a provider and make its model OpenCode's; the file as it was is "
            + "kept beside it, and Undo takes out what was added. The same lines also go in a project's opencode.json.", texts: [] }, // its lines: the host's (opencodeRow)
        { key: "claude", name: "Claude Code", where: (key ? "Claude Code on the other device" : "Keyhole starts Claude Code set up for the engine itself (the button at the top, or code.sh). One you start yourself") + ", from PowerShell in the project's folder:",
          texts: [{ label: "PowerShell", lang: "powershell", text: [`$env:ANTHROPIC_BASE_URL = "${url}"`, `$env:ANTHROPIC_API_KEY = "${key ?? "local"}"`, `$env:CLAUDE_CODE_MAX_OUTPUT_TOKENS = "${out}"`,
              `$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"`, `$env:CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT = "1"`, `claude --model keyhole`].join("\n") }] }
    ];
}

/** A text to paste, as the chat shows a code block: its label, Copy, and the text in its colours. */
const block = t => el("figure", { class: "code", "data-lang": t.lang },
    el("figcaption", {}, el("span", { class: "code-lang" }, t.label), el("span", { class: "code-acts" }, copyButton({ label: `Copy ${t.label}`, words: true, text: () => t.text }))),
    el("pre", {}, el("code", {}, coloured(t.text, t.lang))));

/** OpenCode's row: whether its settings use this engine, the button that sets them up or takes that out again, and the
 *  lines it adds, as the host says them (POST /api/opencode); asked once for each start of the engine. For OpenCode on
 *  another device (`served.key`), the lines alone. */
function opencodeRow(served, again) {
    const key = `${served.url} ${served.id} ${served.ctx} ${served.key ?? ""}`;
    const ask = async what => {
        asking = key;
        const answer = await post("/api/opencode", { do: what, there: !!served.key });
        asking = "";
        oc = answer.status === 200 ? { ...answer, key } : { ...oc, key, said: answer.error };
        again();
    };
    if (oc?.key !== key && asking !== key) ask("state");
    const wrong = said => el("p", { class: "notice bad" }, `${said}.`), lines = text => block({ label: "opencode.json", lang: "json", text });
    if (served.key) return oc?.key === key ? [oc.said ? wrong(oc.said) : lines(oc.text)] : null;
    const busy = asking === key, button = (name, text, what, kind = "btn") =>
        el("button", { type: "button", class: kind, "data-name": name, disabled: busy, onclick: () => ask(what) }, text);
    const line = !oc?.file ? "Looking at OpenCode's settings…" : oc.set ? `OpenCode uses Keyhole: ${oc.file}` : oc.other ? `Set up for another start of the engine: ${oc.file}` : `Not set up: ${oc.file}`;
    return [
        el("div", { class: "connect-act" }, el("span", { class: "small" }, line),
            oc?.file && !oc.error && !oc.set && button("opencode-set", oc.other ? "Update" : "Set up OpenCode", "set"),
            (oc?.set || oc?.other) && button("opencode-undo", "Undo", "undo", "link")),
        (oc?.said || oc?.error) && wrong(oc.said || oc.error),
        oc?.text && lines(oc.text),
    ];
}

/** A fact, and where it is a value to paste, in the code's letters with a copy of it beside it. */
const fact = (name, value, copied = value) => el("div", { class: "fact" }, el("dt", {}, name),
    el("dd", { class: "connect-value" }, el("span", { class: copied ? "mono" : "" }, value), copied && copyButton({ label: `Copy ${name}`, text: () => copied })));

// Why an address of this PC is left closed to other devices (app/engine/lan.mjs, `addresses`), for one and for several.
const CLOSED = { virtual: ["a virtual machine's network", "virtual machines' networks"], vpn: ["a VPN's", "VPNs'"],
    unset: ["no network's address", "no network's addresses"], public: ["a public address", "public addresses"] };

/** "a", "a and b", "a, b and c". */
const and = list => list.length < 2 ? list.join("") : `${list.slice(0, -1).join(", ")} and ${list.at(-1)}`;

/** Where the engine that runs lets other devices in (`lan`, the app's): this PC's addresses open to them, each with its
 *  adapter's name, then those left closed, by why; and any the engine could not open, with its words. */
function lanAddresses(lan) {
    const open = lan.open ?? [], why = Object.keys(CLOSED).map(w => [w, (lan.closed ?? []).filter(a => a.why === w)]).filter(([, list]) => list.length);
    return el("p", { class: "small muted connect-lan-at", "data-name": "connect-lan-at" },
        open.length ? `Let in at ${and(open.map(a => `${a.address} (${a.name})`))}${lan.later ? " once the engine runs" : ""}` : "No address of this PC is in a home or office network now: other devices are let in once one is",
        why.length ? `; not at ${why.map(([w, list]) => `${and(list.map(a => a.address))} (${CLOSED[w][list.length > 1 ? 1 : 0]})`).join(", or ")}.` : ".",
        (lan.refused ?? []).map(r => ` ${r.address} could not be opened: ${r.why}.`).join(""));
}

/** Where the network's other devices will reach the engine that the Start page starts, while the setting `lan` is on
 *  (the app's `lanNear`, app/engine/lan.mjs): this PC's address in its network at the setting's port, the key, and the
 *  addresses open and closed to them; `later`, as nothing answers them before the start. */
export const nearLan = app => app.settings?.lan && app.settings?.lanKey && app.lanNear
    ? { url: `http://${app.lanNear.address}:${app.settings?.port ?? 8080}`, key: app.settings.lanKey, open: app.lanNear.open, closed: app.lanNear.closed, refused: [], later: true }
    : undefined;

/** The switch of the setting `lan`, a line of what it does, the addresses other devices are let in at while the engine
 *  that runs lets them in (`lan`), or will at its start (`lan.later`, the Start page's), and where it could not take the
 *  setting at once (the app's `stale`: settings changed since the start), that it is taken at the next start, with
 *  Restart now (`restart`). */
function lanRow(app, lan, restart) {
    const wanted = !!app.settings?.lan, runs = !!lan;
    return [
        el("div", { class: "connect-act connect-lan" },
            el("label", { class: "switch" }, el("input", { type: "checkbox", checked: wanted, "data-name": "connect-lan", "aria-describedby": "connect-lan-says",
                onchange: e => set({ lan: e.target.checked }) }), el("span", {}, "Other devices on the network")),
            el("span", { class: "small muted", id: "connect-lan-says" }, "Programs on your network's other devices may use the model, with the key shown here.")),
        runs && wanted && lanAddresses(lan),
        app.stale && wanted !== runs && el("p", { class: "notice calm", "data-name": "connect-lan-restart" },
            wanted ? "Other devices are let in from the engine's next start. " : "Other devices are shut out from the engine's next start. ",
            el("button", { type: "button", class: "link", "data-name": "connect-lan-restart-now", onclick: restart }, "Restart now")),
    ];
}

/** The card, open until folded, for the engine that runs as the `status` tells it, or on the Start page for the one it
 *  will start (url, id, ctx; `lan`, the address and the key for the network's other devices, where they are let in), or
 *  nothing before it answers; `again` draws the screen again (a tool chosen); `app`, the app's state (its settings,
 *  `stale`); `restart`, the engine started again at once with the settings as they are. */
export function connectCard(status, again, app, restart) {
    if (!status?.url || !status.ctx) return null;
    const { lan, ...here } = status, away = there && !!lan, served = away ? { ...here, ...lan } : here;
    const choice = (name, words, pressed, choose) => el("button", { type: "button", "data-name": "connect-" + name, "aria-pressed": String(pressed), onclick: () => { choose(); again(); } }, words);
    const all = setups(served), tool = all.find(t => t.key === chosen) ?? all[0], out = Math.floor(served.ctx / 4);
    return el("details", { class: "card connect-card", "data-name": "connect", open, ontoggle: e => { open = e.target.open; } },
        el("summary", {}, el("h2", {}, "Use it from other programs"), el("span", { class: "card-note" }, "addresses and settings to copy")),
        lanRow(app, lan, restart),
        lan && el("div", { class: "segments connect-tools", role: "group", "aria-label": "Where the program runs" },
            choice("here", "On this PC", !away, () => { there = false; }), choice("there", "On another device", away, () => { there = true; })),
        el("dl", { class: "facts" },
            fact("OpenAI's API", `${served.url}/v1`),
            fact("Anthropic's API", served.url),
            fact("Model", served.id || "–", served.id),
            fact("Context", `${number(served.ctx)} tokens; replies up to ${number(out)}`, ""),
            away ? fact("API key", served.key) : fact("API key", "none; where a program asks for one, any text", "")),
        away && el("p", { class: "small muted", "data-name": "connect-away-note" }, lan.later ? "Other devices can use these once the engine runs. " : "", "Whoever has the key can use the model. ",
            el("button", { type: "button", class: "link", "data-name": "connect-newkey", onclick: () => post("/api/app/settings", { set: { lanKey: null } }) }, "Make a new key"),
            " to shut the others out at once."),
        el("div", { class: "segments connect-tools", role: "group", "aria-label": "Program" },
            all.map(t => choice(t.key, t.name, t.key === tool.key, () => { chosen = t.key; }))),
        el("p", { class: "small connect-where" }, tool.where),
        tool.key === "opencode" && open ? opencodeRow(served, again) : tool.texts.map(block),
        el("p", { class: "small muted" }, "The engine holds one conversation: it keeps the last request's context and reads only what is new. A program's side "
            + "requests (titles, summaries, helpers of its own) or two programs at once make it read a conversation again, except where the other "
            + "one is parked in RAM, which the exact modes do (KEYHOLE_PARK). Only OpenCode's button changes another program's settings; "
            + "docs/other-tools.md in Keyhole's folder says more."));
}
