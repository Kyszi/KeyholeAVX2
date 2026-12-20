// The Settings screen's card of MCP servers: every server the app could offer the model here (the app's own list, and
// Claude Code's for this folder and its user's; app/mcp/config.mjs), each with its switch, where it comes from, how it
// stands (off, starting, ready with its tools, failed with why, ended), how its tools would go to the model (as they are,
// or through the search across servers), and the ways to see its tools, start it again, and for one of the app's own,
// edit or remove it. Under them a server is added by a form, or by a snippet pasted from its README. The card folds
// unless a server is switched on. A switch takes effect at once: a server starts or ends now, and its tools go with the
// next message. The page is never given a value of a variable or a header, only their names: a value left empty in the
// form keeps the one kept.
import { el, number } from "../ui/dom.js";
import { post } from "../ui/page.js";

const WHERE = { app: "Keyhole", folder: "Claude Code, this folder", claude: "Claude Code" };
const KIND = { stdio: "program", http: "web", sse: "web (SSE)", "": "" };
const EMPTY = { was: "", name: "", kind: "stdio", command: "", args: "", url: "", env: [], headers: [] };
const SAYS = "Programs and web services whose tools the model in the chat may use, several at once: each call is asked first. A server switched on starts now, and its tools go with the next message; Claude Code opened from here gets them too.";
let open = null, form = null, pasting = null, said = "", busy = "", sure = "";
const shown = new Map(); // by name: its tools as asked for ({ busy, list, why })

/** A server's state in words, with its lamp. */
function state(s) {
    const lamp = cls => el("span", { class: "lamp " + cls, "aria-hidden": "true" }), words = (...parts) => el("span", {}, parts);
    if (s.state === "ready") return [lamp("ready"), words(`${number(s.tools ?? 0)} tools${s.size ? `, ${number(s.size)} characters` : ""}`, s.offered && el("span", { class: "muted" }, s.offered === "as is" ? " · offered as they are" : " · through search"))];
    if (s.state === "starting") return [lamp("wait load"), words("starting…")];
    if (s.state === "failed") return [lamp("stop"), words(el("span", { class: "mcp-why" }, `failed: ${s.why}`))];
    if (s.state === "ended") return [lamp("wait"), words(el("span", { class: "mcp-why" }, `ended (${s.why}); it starts again at the next call`))];
    return [lamp(""), words(s.why ? el("span", { class: "mcp-why" }, `off; cannot start: ${s.why}`) : el("span", { class: "muted" }, "off"))];
}

/** The form of a server of the app's own: a program (its command, its arguments a line each, its variables) or a server
 *  on the web (its address and headers). The values of what is kept are not shown: a value left empty keeps it. */
function editor(again, saved) {
    const f = form, set = (key, value) => { f[key] = value; };
    const pairs = (key, label, placeholder) => el("div", { class: "field-row mcp-pairs" }, el("span", {}, label), el("div", { class: "mcp-pair-list" },
        f[key].map((p, i) => el("div", { class: "mcp-pair" },
            el("input", { type: "text", value: p.name, placeholder, spellcheck: false, "data-name": `mcp-${key}-name-${i}`, "aria-label": `${label}: name`, oninput: e => { p.name = e.target.value; } }),
            el("input", { type: "password", value: p.value ?? "", placeholder: p.kept ? "kept; type to change" : "value", autocomplete: "off", "data-name": `mcp-${key}-value-${i}`, "aria-label": `${label}: value`,
                oninput: e => { p.value = e.target.value; } }),
            el("button", { type: "button", class: "link small", onclick: () => { f[key].splice(i, 1); again(); } }, "Remove"))),
        el("button", { type: "button", class: "link small", "data-name": `mcp-${key}-add`, onclick: () => { f[key].push({ name: "", value: "" }); again(); } }, key === "env" ? "Add a variable" : "Add a header")));
    const save = async () => {
        if (busy) return;
        busy = "save";
        again();
        const pack = list => list.filter(p => p.name.trim()).map(p => (p.kept && !p.value ? { name: p.name.trim() } : { name: p.name.trim(), value: p.value ?? "" }));
        const answer = await post("/api/mcp/save", { was: f.was, server: { name: f.name.trim(), kind: f.kind, command: f.command, args: f.args.split("\n").map(a => a.trim()).filter(Boolean), url: f.url, env: pack(f.env), headers: pack(f.headers) } });
        busy = "";
        if (answer.status === 200) { form = null; said = `${answer.name} ${f.was ? "saved" : "added"}: switch it on to use it.`; } else said = `Not saved: ${answer.error}.`;
        again();
    };
    return el("div", { class: "form mcp-form", "data-name": "mcp-form" },
        el("label", { class: "field-row" }, el("span", {}, "Name"), el("input", { type: "text", value: f.name, maxLength: 64, spellcheck: false, placeholder: "letters, digits, _ and -", "data-name": "mcp-name", oninput: e => set("name", e.target.value) })),
        el("div", { class: "field-row" }, el("span", {}, "Kind"), el("div", { class: "segments", role: "group", "aria-label": "The server's kind" },
            [["stdio", "Program"], ["http", "Web"], ["sse", "Web, SSE"]].map(([v, words]) => el("button", { type: "button", "data-name": "mcp-kind-" + v, "aria-pressed": String(f.kind === v), onclick: () => { f.kind = v; again(); } }, words)))),
        f.kind === "stdio" ? [
            el("label", { class: "field-row" }, el("span", {}, "Command"), el("input", { type: "text", value: f.command, spellcheck: false, placeholder: "npx, uvx, or a program's whole path", "data-name": "mcp-command", oninput: e => set("command", e.target.value) })),
            el("label", { class: "field-row" }, el("span", {}, "Arguments"), el("textarea", { rows: 3, spellcheck: false, placeholder: "one a line", "data-name": "mcp-args", oninput: e => set("args", e.target.value) }, f.args)),
            pairs("env", "Variables", "NAME"),
        ] : [
            el("label", { class: "field-row" }, el("span", {}, "Address"), el("input", { type: "text", value: f.url, spellcheck: false, placeholder: "https://…/mcp", "data-name": "mcp-url", oninput: e => set("url", e.target.value) })),
            pairs("headers", "Headers", "Authorization"),
        ],
        el("p", { class: "hint-line muted small" }, "${VAR} and ${VAR:-default} are this PC's variables, as Claude Code reads them. A key goes in a variable or a header: its value is kept in ", el("code", {}, saved || "the app's data folder"), " and never shown here. Signing in to a server (OAuth) is not offered."),
        el("div", { class: "own-go" },
            el("button", { type: "button", class: "btn primary small", "data-name": "mcp-save", disabled: !!busy, onclick: save }, f.was ? "Save changes" : "Add"),
            el("button", { type: "button", class: "btn small", onclick: () => { form = null; said = ""; again(); } }, "Cancel")));
}

/** A server's row: its switch, its name and where it comes from, how it stands, and what can be done with it. */
function row(s, app, again, setOn) {
    const tools = shown.get(s.name), mine = s.source === "app";
    const list = async () => {
        if (tools && !tools.busy) { shown.delete(s.name); return again(); }
        shown.set(s.name, { busy: true });
        again();
        const answer = await post("/api/mcp/tools", { name: s.name });
        shown.set(s.name, answer.status === 200 ? { list: answer.tools, kind: answer.kind, version: answer.version, took: answer.took } : { why: answer.error });
        again();
    };
    const edit = () => {
        const kv = names => names.map(name => ({ name, value: "", kept: true }));
        form = { ...EMPTY, was: s.name, name: s.name, kind: s.kind || "stdio", command: s.command ?? "", args: (s.args ?? []).join("\n"), url: s.url ?? "", env: kv(s.env ?? []), headers: kv(s.headers ?? []) };
        said = "";
        again();
    };
    const remove = async () => {
        if (sure !== s.name) { sure = s.name; again(); return setTimeout(() => { if (sure === s.name) { sure = ""; again(); } }, 3000); }
        sure = "";
        const answer = await post("/api/mcp/remove", { name: s.name });
        said = answer.status === 200 ? `${s.name} removed.` : `Not removed: ${answer.error}.`;
        again();
    };
    return el("li", { class: `mcp-server ${s.on ? "on" : "off"} ${s.state}`, "data-server": s.name },
        el("label", { class: "switch" }, el("input", { type: "checkbox", checked: s.on, "data-name": "mcp-on-" + s.name, "aria-label": `${s.name}: switched on`, onchange: e => setOn(s.name, e.target.checked) })),
        el("span", { class: "mcp-head" }, el("b", { class: "mcp-name" }, s.name), el("span", { class: "mcp-where" }, [WHERE[s.source], KIND[s.kind]].filter(Boolean).join(" · ")),
            s.hides?.length > 0 && el("span", { class: "mcp-where", title: "Another entry of this name is left out" }, ` · over ${s.hides.map(h => WHERE[h]).join(" and ")}'s`)),
        el("span", { class: "mcp-state" }, state(s)),
        el("span", { class: "mcp-acts" },
            el("button", { type: "button", class: "link small", "data-name": "mcp-tools-" + s.name, disabled: !!tools?.busy || (!!s.why && s.state === "off"), "aria-expanded": String(!!tools && !tools.busy), onclick: list },
                tools?.busy ? (s.state === "ready" ? "Listing…" : "Starting it…") : tools ? "Hide tools" : "Tools"),
            s.on && el("button", { type: "button", class: "link small", "data-name": "mcp-restart-" + s.name, disabled: s.state === "starting", onclick: async () => { await post("/api/mcp/restart", { name: s.name }); } }, "Restart"),
            mine && el("button", { type: "button", class: "link small", "data-name": "mcp-edit-" + s.name, onclick: edit }, "Edit"),
            mine && el("button", { type: "button", class: "link small danger-link", "data-name": "mcp-remove-" + s.name, onclick: remove }, sure === s.name ? "Remove?" : "Remove")),
        s.always?.length > 0 && el("p", { class: "mcp-always small muted" }, `Always allowed: ${s.always.join(", ")} · `,
            el("button", { type: "button", class: "link small", "data-name": "mcp-forget-" + s.name, onclick: () => post("/api/app/settings", { set: { mcpAlways: app.settings.mcpAlways.filter(k => !k.startsWith(s.name + "/")) } }) }, "ask again")),
        tools && !tools.busy && el("div", { class: "mcp-tools" }, tools.why ? el("p", { class: "mcp-why small" }, `Its tools could not be listed: ${tools.why}.`)
            : [el("p", { class: "small muted" }, `${number(tools.list.length)} tools, ${number(tools.list.reduce((n, t) => n + t.size, 0))} characters of definitions${tools.version ? `; the protocol's ${tools.version}` : ""}${tools.took != null ? `; started in ${tools.took.toFixed(1)} s for this` : ""}.`),
                el("ul", { class: "mcp-tool-list small" }, tools.list.map(t => el("li", {}, el("code", {}, t.name), t.about && el("span", { class: "muted" }, ` ${t.about}`))))]),
        form?.was === s.name && editor(again, app.mcp?.file));
}

/** The card. `again` draws the screen anew. */
export function mcpCard(app, again) {
    const m = app.mcp ?? { servers: [], notes: [] }, list = m.servers ?? [], on = app.settings.mcp ?? [];
    open ??= on.length > 0; // folded until opened, where no server is switched on
    const setOn = async (name, yes) => {
        const answer = await post("/api/app/settings", { set: { mcp: yes ? [...on.filter(n => n !== name), name] : on.filter(n => n !== name) } });
        said = answer.status === 200 ? "" : `Not changed: ${answer.error}.`;
        again();
    };
    const add = async () => {
        if (busy || !pasting?.text.trim()) return;
        busy = "paste";
        again();
        const answer = await post("/api/mcp/paste", { text: pasting.text });
        busy = "";
        if (answer.status !== 200) said = `Nothing added: ${answer.error}.`;
        else {
            const added = answer.added.map(a => a.name + (a.replaced ? " (in place of the one of its name)" : "")), refused = answer.refused.map(r => `${r.name} (${r.why})`);
            said = [added.length && `Added ${added.join(", ")}: switch ${added.length > 1 ? "them" : "it"} on to use ${added.length > 1 ? "them" : "it"}.`, refused.length && `Not added: ${refused.join("; ")}.`].filter(Boolean).join(" ");
            if (added.length) pasting = null;
        }
        again();
    };
    const ready = list.filter(s => s.on && s.state === "ready").length, failed = list.filter(s => s.on && s.state === "failed").length;
    const note = list.length ? `${on.length} of ${list.length} on${ready ? `, ${ready} ready` : ""}${failed ? `, ${failed} failed` : ""}` : "none yet";
    const find = ["mcp servers model context protocol tools", ...list.map(s => s.name)].join(" ").toLowerCase();
    return el("details", { class: "card setting-group mcp-card", "data-name": "mcp", open, ontoggle: e => { open = e.target.open; } },
        el("summary", {}, el("h2", {}, "MCP servers"), el("span", { class: "card-note" }, note)),
        el("div", { class: "setting wide-row", "data-find": find, "data-key": "mcp" },
            el("span", { class: "setting-name sr-only" }, el("span", { class: "setting-label", "data-text": "MCP servers" }, "MCP servers")),
            el("p", { class: "setting-says shown", "data-text": SAYS }, SAYS),
            list.length ? el("ul", { class: "mcp-servers" }, list.map(s => row(s, app, again, setOn)))
                : el("p", { class: "muted small" }, m.claude ? "Claude Code's configuration names no MCP server, and the app's own list is empty." : "No MCP server yet: add one below, or paste its entry from its README."),
            (m.notes ?? []).map(n => el("p", { class: "mcp-why small" }, n + ".")),
            form && !form.was && editor(again, m.file),
            pasting && el("div", { class: "form mcp-form" },
                el("textarea", { rows: 6, spellcheck: false, "data-name": "mcp-paste", placeholder: '{"mcpServers": {"name": {"command": "npx", "args": ["-y", "…"]}}}', "aria-label": "A server's entry, as its README gives it", oninput: e => { pasting.text = e.target.value; } }, pasting.text),
                el("div", { class: "own-go" },
                    el("button", { type: "button", class: "btn primary small", "data-name": "mcp-paste-add", disabled: !!busy, onclick: add }, "Add"),
                    el("button", { type: "button", class: "btn small", onclick: () => { pasting = null; said = ""; again(); } }, "Cancel"))),
            !form && !pasting && el("p", { class: "mcp-add" },
                el("button", { type: "button", class: "btn small", "data-name": "mcp-add", onclick: () => { form = { ...EMPTY, env: [], headers: [] }; said = ""; again(); } }, "Add a server"),
                el("button", { type: "button", class: "btn small", "data-name": "mcp-paste-open", onclick: () => { pasting = { text: "" }; said = ""; again(); } }, "Paste from a README")),
            said && el("p", { class: "mcp-said small", role: "status" }, said)));
}
/** Whether a field of the card has the focus: a drawing then waits for what moves by itself (a server's state). */
export const typing = () => !!document.activeElement?.closest?.(".mcp-card") && document.activeElement.matches("input[type=text], input[type=password], textarea");
