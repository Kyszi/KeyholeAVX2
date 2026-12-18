// The question a call waits on. The subject is shown whole before any button that allows it can be pressed; no
// button has the focus, and no key typed elsewhere presses one.
import { el, exact, number } from "./dom.js";
import { page, post, redraw } from "./page.js";

// A question is known by its conversation and its call's id: the engine numbers its calls anew at each start, so the
// same id in another conversation is another question, whose subject has not been shown and whose buttons wait.
const shown = new Set(); // the questions whose subject has been shown whole
const cut = name => (String(name).length > 40 ? String(name).slice(0, 39) + "…" : String(name)); // a tool's name on a button
const asked = new Map(); // when each question came to the page

// What the person has picked and typed of a question of the model's, kept while its row is drawn again.
const drafts = new Map();

/** A question of the model's (the tool Ask): its options as buttons, or as boxes and Send where several may be
 *  picked, a line for the person's own words, and Skip. The buttons come alive as a permission's do. */
function choose(item) {
    const state = page.state, { question: asking, options, multiple } = item.ask, id = `${state.chat.id} ${item.id}`;
    const draft = drafts.get(id) ?? { text: "", picked: new Set() };
    drafts.set(id, draft);
    const fresh = !asked.has(id);
    if (fresh) asked.set(id, Date.now());
    const live = Date.now() - asked.get(id) >= 500;
    if (!live) setTimeout(() => state.chat.items.includes(item) && redraw.place(state.chat.items.indexOf(item)), 510 - (Date.now() - asked.get(id)));
    const send = text => text.trim() && post("/api/choose", { id: item.id, text: text.trim() });
    const own = el("input", { type: "text", class: "ask-own", value: draft.text, placeholder: "Or answer in your own words", "aria-label": "Your own answer",
        oninput: e => { draft.text = e.target.value; }, onkeydown: e => { if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); send(own.value); } } });
    const option = o => multiple
        ? el("label", { class: "ask-option" }, el("input", { type: "checkbox", checked: draft.picked.has(o), disabled: !live, onchange: e => (e.target.checked ? draft.picked.add(o) : draft.picked.delete(o)) }), o)
        : el("button", { type: "button", class: "btn small", disabled: !live, onclick: () => send(o) }, o);
    return el("div", { class: "ask choose" + (fresh ? " arrived" : ""), role: "group", "aria-label": asking },
        el("p", { class: "ask-title" }, asking),
        el("div", { class: "ask-buttons" + (multiple ? " several" : "") }, options.map(option)),
        el("div", { class: "ask-buttons" },
            multiple && el("button", { type: "button", class: "btn small primary", disabled: !live, onclick: () => send([...draft.picked].join("; ")) }, "Send what is picked"),
            own, el("button", { type: "button", class: "btn small", disabled: !live, onclick: () => send(own.value) }, "Send"),
            el("button", { type: "button", class: "btn small deny apart", disabled: !live, onclick: () => post("/api/answer", { id: item.id, choice: "deny" }) }, "Skip")));
}

/** The question of a call of the model's (`item`), drawn in its row. `how`, for a question of the page's own (the preview
 *  pane's start of a dev server, kind "server"): `answer(choice)` in place of the host's /api/answer, and `again()`, which
 *  draws it anew where it stands. */
export function question(item, how = {}) {
    if (item.ask.kind === "choose") return choose(item);
    const state = page.state, { kind, key, session, why } = item.ask, a = item.input ?? {}, id = `${state.chat.id} ${item.id}`;
    const wide = !session && !why && state.wide && kind !== "server"; // in a wide folder each read and write is asked, with no answer for the session
    const [title, subject, once, forSession] = {
        command: ["Run this command?", a.command, "Run once", "Allow this exact command for the session"],
        // The site by the name the host decides by (allow.mjs: the address's host, as the URL parser reads it, in its ASCII
        // form), not as the model wrote it: "https://github.com@x.example/" is x.example, and a look-alike name stays xn--.
        // A Look at a page of a server on this PC that is not known as the working folder's own: asked by its port.
        // A Show of such a page: asked the same way, since the pane loads it and the model is told how its load went.
        site: item.name === "Look" ? [`Show the model a page of ${key}?`, a.url ?? a.path ?? a.file_path, "Look once", `Allow ${key} for the session`]
            : item.name === "Show" ? [`Show a page of ${key} here?`, a.url ?? a.path ?? a.file_path, "Show once", `Allow ${key} for the session`]
            : [`Read from ${key}?`, a.url, "Read once", `Allow ${key} for the session`],
        // A read outside the folder: the path read, whole, and where a link leads, if one does (allow.mjs); the session's
        // answer names the folder it allows, whole. None is offered for a folder too wide (`why`).
        read: [session || item.ask.path ? "Read this, outside the working folder?" : "Read this?",
            item.ask.path ? item.ask.path + (item.ask.real ? `\n(through a link: ${item.ask.real})` : "") : (item.name === "Read" ? a.file_path ?? a.path : a.path) ?? key,
            "Read once", `Allow reading in ${key} for the session`],
        write: session ? ["Let the model create and change files in this folder?", key, "Only this file", "Allow for the session"] : ["Write this file?", a.file_path ?? a.path, "Write once", ""],
        tool: [`Call ${item.ask.tool}, a tool of the MCP server ${item.ask.server}, with these arguments?`, item.ask.text, "Call once", "Allow this exact call for the session"],
        server: ["Start this dev server?", a.command, "Start it", ""],
    }[kind];
    // Whether the person can have seen the whole subject is decided by the box as it is drawn, not by a count of characters
    // or lines: characters that take room but look blank, or a narrow column, make a short text tall. Until it is shown
    // whole (`shown`), the box is cut at a height of its own; where the text is taller than that, the buttons that allow
    // wait for "Show all", after which the box has no height or scroll of its own and the whole text stands in the page.
    const text = String(subject ?? ""), lines = text.split("\n").length, opened = shown.has(id);
    let whole = opened;
    const answer = choice => () => (how.answer ? how.answer(choice) : post("/api/answer", { id: item.id, choice }));
    const again = how.again ?? (() => state.chat.items.includes(item) && redraw.place(state.chat.items.indexOf(item)));
    // The buttons come alive half a second after the question appears: a click that was on its way to something
    // else cannot answer it. And "Allow everything" takes a second click, as deleting a conversation does.
    const fresh = !asked.has(id);
    if (fresh) asked.set(id, Date.now());
    const live = Date.now() - asked.get(id) >= 500;
    if (!live) setTimeout(again, 510 - (Date.now() - asked.get(id)));
    const twice = choice => e => {
        if (e.target.dataset.sure) return answer(choice)();
        [e.target.dataset.sure, e.target.textContent] = ["1", "Stop all questions?"];
        setTimeout(() => { delete e.target.dataset.sure; e.target.textContent = "Allow everything"; }, 3000);
    };
    const allowing = [];
    const button = (label, choice, more = "") => {
        const b = el("button", { type: "button", class: "btn small " + more, disabled: !live || (!whole && choice !== "deny"), onclick: choice === "all" ? twice(choice) : answer(choice) }, label);
        if (choice !== "deny") allowing.push(b);
        return b;
    };
    const box = el("pre", { class: "exact" + (opened ? " whole" : " clipped") }, exact(text));
    const showAll = !opened && el("button", { type: "button", class: "btn small", hidden: true, onclick: () => { shown.add(id); again(); } },
        lines > 1 ? `Show all ${number(lines)} lines before you answer` : "Show all of it before you answer");
    // Measured once the box is laid out, and again whenever its size changes (the pane opened beside the chat narrows it).
    if (!opened) {
        const seen = new ResizeObserver(() => {
            if (!box.isConnected) return seen.disconnect();
            whole = box.scrollHeight <= box.clientHeight + 1 && box.scrollWidth <= box.clientWidth + 1;
            box.classList.toggle("over", !whole);
            showAll.hidden = whole;
            for (const b of allowing) b.disabled = !live || !whole;
        });
        seen.observe(box);
    }
    return el("div", { class: "ask" + (fresh ? " arrived" : ""), role: "group", "aria-label": title },
        el("p", { class: "ask-title" }, title),
        box,
        showAll,
        wide && el("p", { class: "ask-why" }, `The working folder is wide (${state.wide}), so each read and write is asked.`),
        // In the order of their safety: the one call, Deny beside it, the session's; everything apart, at the end.
        el("div", { class: "ask-buttons" },
            button(once, "once", "primary"),
            button("Deny", "deny", "deny"),
            session && button(forSession, "session"),
            // An MCP server's tool, with any arguments: in this conversation, or in every one until it is taken back.
            kind === "tool" && button(`Allow ${cut(item.ask.tool)} in this chat`, "chat"),
            kind === "tool" && button(`Always allow ${cut(item.ask.tool)}`, "always"),
            kind !== "write" && kind !== "server" && button("Allow everything", "all", "risky apart")),
        kind === "command" && el("p", { class: "ask-why" }, "“For the session” allows this exact text again, whatever the files it runs hold by then. “Allow everything” stops all questions: a command can do anything you can do on this PC."),
        kind === "tool" && el("p", { class: "ask-why" }, "“For the session” allows this tool again with these exact arguments; “in this chat”, with any arguments in this conversation; “always”, in every conversation, until Settings, MCP servers, asks again. No other tool of the server is allowed by it. The server's tool does whatever the server does with them, on this PC and beyond it. “Allow everything” stops all questions, also those before commands."),
        kind === "server" && el("p", { class: "ask-why" }, "It runs as the model's commands run, in the package's folder, and ends with the app or with Stop. The package manager runs the scripts listed under its command, in that order, with the package's own programs and settings (node_modules, .npmrc), whatever those files hold by then."),
        kind === "site" && item.name === "Look" && el("p", { class: "ask-why" }, "Nothing says that this server on this PC is this folder's own (its command line does not name the folder): the model gets its page as a picture."),
        kind === "site" && item.name === "Show" && el("p", { class: "ask-why" }, "Nothing says that this server on this PC is this folder's own (its command line does not name the folder): its page is loaded beside the chat, and the model is told what went wrong as it loaded."),
        kind !== "command" && kind !== "write" && kind !== "tool" && kind !== "server" && el("p", { class: "ask-why" },
            (why ? `Reading in ${key} cannot be allowed for the session: ${why}. ` : "") + "“Allow everything” stops all questions, also those before commands."));
}
