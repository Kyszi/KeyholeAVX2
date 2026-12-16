// "Use it from other programs", on the Engine screen while an engine runs: the addresses it answers on, its model's id
// and context, and for a few coding tools what to set, ready to copy (docs/other-tools.md says the same, with the
// reasons). Nothing is written into another program's settings: what is pasted where is the person's.
import { coloured } from "../ui/blocks.js";
import { copyButton } from "../ui/copy.js";
import { el, number } from "../ui/dom.js";

let open = false, chosen = "vscode"; // kept across the screen's drawings

/** Each tool's settings for an engine at `url` (http://127.0.0.1:PORT) that serves the model `id` with a context of
 *  `ctx` tokens: its key and name, where the settings go, and the texts to paste, each with its label and language.
 *  A reply is asked for up to a quarter of the context, as code.sh asks it of Claude Code, so that a conversation keeps
 *  room for its prompt; the API key is any text, since the engine asks for none and some tools want one. */
export function setups({ url, id, ctx }) {
    const api = `${url}/v1`, out = Math.floor(ctx / 4);
    return [
        { key: "vscode", name: "VS Code", where: "Copilot Chat through the extension GitHub Copilot LLM Gateway: its command \"Configure Server\" takes the address "
            + `${url} (without /v1), and no API key. It reads the context from the engine; where it does not, this line in settings.json gives it.`,
          texts: [{ label: "settings.json", lang: "json", text: `"github.copilot.llm-gateway.modelContextWindows": { ${JSON.stringify(id)}: ${ctx} }` }] },
        { key: "cline", name: "Cline", where: "Cline's settings, with the API provider \"OpenAI Compatible\"; the context and the reply's length are under Model Configuration.",
          texts: [{ label: "Cline's fields", lang: "text", text: [`API Provider: OpenAI Compatible`, `Base URL: ${api}`, `API Key: keyhole`, `Model ID: ${id}`,
              `Context Window Size: ${ctx}`, `Max Output Tokens: ${out}`].join("\n") }] },
        { key: "continue", name: "Continue", where: "Continue's config.yaml, in the .continue folder of your user folder; where it has models already, the entry joins them.",
          texts: [{ label: "config.yaml", lang: "yaml", text: [`name: Keyhole`, `version: 1.0.0`, `schema: v1`, `models:`, `  - name: Keyhole`, `    provider: openai`,
              `    model: ${id}`, `    apiBase: ${api}`, `    apiKey: keyhole`, `    roles:`, `      - chat`, `      - edit`, `      - apply`,
              `    defaultCompletionOptions:`, `      contextLength: ${ctx}`, `      maxTokens: ${out}`].join("\n") }] },
        { key: "aider", name: "Aider", where: "Aider in PowerShell, in the project's folder; the second file, .aider.model.metadata.json in your user folder, gives it the context.",
          texts: [{ label: "PowerShell", lang: "powershell", text: [`$env:OPENAI_API_BASE = "${api}"`, `$env:OPENAI_API_KEY = "keyhole"`, `aider --model openai/${id}`].join("\n") },
              { label: ".aider.model.metadata.json", lang: "json", text: JSON.stringify({ [`openai/${id}`]: { max_input_tokens: ctx - out, max_output_tokens: out, max_tokens: out, litellm_provider: "openai", mode: "chat" } }, null, 2) }] },
        { key: "opencode", name: "OpenCode", where: "OpenCode's config: a custom OpenAI-compatible provider (its docs: Providers, \"Custom provider\"), with these values. Its file's form differs between its versions, so it is not written out here.",
          texts: [{ label: "the provider's values", lang: "text", text: [`Base URL: ${api}`, `Model: ${id}`, `Context limit: ${ctx}`, `Output limit: ${out}`, `API key: none (where one is asked, any text)`].join("\n") }] },
        { key: "claude", name: "Claude Code", where: "Keyhole starts Claude Code set up for the engine itself (the button at the top, or code.sh). One you start yourself, from PowerShell in the project's folder:",
          texts: [{ label: "PowerShell", lang: "powershell", text: [`$env:ANTHROPIC_BASE_URL = "${url}"`, `$env:ANTHROPIC_API_KEY = "local"`, `$env:CLAUDE_CODE_MAX_OUTPUT_TOKENS = "${out}"`,
              `$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"`, `$env:CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT = "1"`, `claude --model keyhole`].join("\n") }] }
    ];
}

/** A text to paste, as the chat shows a code block: its label, Copy, and the text in its colours. */
const block = t => el("figure", { class: "code", "data-lang": t.lang },
    el("figcaption", {}, el("span", { class: "code-lang" }, t.label), el("span", { class: "code-acts" }, copyButton({ label: `Copy ${t.label}`, words: true, text: () => t.text }))),
    el("pre", {}, el("code", {}, coloured(t.text, t.lang))));

/** A fact, and where it is a value to paste, in the code's letters with a copy of it beside it. */
const fact = (name, value, copied = value) => el("div", { class: "fact" }, el("dt", {}, name),
    el("dd", { class: "connect-value" }, el("span", { class: copied ? "mono" : "" }, value), copied && copyButton({ label: `Copy ${name}`, text: () => copied })));

/** The card, folded until opened, for the engine `served` (the status's: url, id, ctx), or nothing before it answers;
 *  `again` draws the screen again (a tool chosen). */
export function connectCard(served, again) {
    if (!served?.url || !served.ctx) return null;
    const all = setups(served), tool = all.find(t => t.key === chosen) ?? all[0], out = Math.floor(served.ctx / 4);
    return el("details", { class: "card connect-card", "data-name": "connect", open, ontoggle: e => { open = e.target.open; } },
        el("summary", {}, el("h2", {}, "Use it from other programs"), el("span", { class: "card-note" }, "addresses and settings to copy")),
        el("dl", { class: "facts" },
            fact("OpenAI's API", `${served.url}/v1`),
            fact("Anthropic's API", served.url),
            fact("Model", served.id || "–", served.id),
            fact("Context", `${number(served.ctx)} tokens; replies up to ${number(out)}`, ""),
            fact("API key", "none; where a program asks for one, any text", "")),
        el("div", { class: "segments connect-tools", role: "group", "aria-label": "Program" },
            all.map(t => el("button", { type: "button", "data-name": "connect-" + t.key, "aria-pressed": String(t.key === tool.key), onclick: () => { chosen = t.key; again(); } }, t.name))),
        el("p", { class: "small connect-where" }, tool.where),
        tool.texts.map(block),
        el("p", { class: "small muted" }, "The engine holds one conversation: it keeps the last request's context and reads only what is new. A program's side "
            + "requests (titles, summaries, helpers of its own) or two programs at once make it read a conversation again; KEYHOLE_PARK=2 in Settings, "
            + "Further switches, keeps the other one in RAM, at a context of 128k or less. Nothing here changes another program's settings; "
            + "docs/other-tools.md in Keyhole's folder says more."));
}
