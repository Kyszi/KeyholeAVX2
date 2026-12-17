// What a conversation did to the files of its folder, and the preview pane's calls (app/web/pane). Each write and edit of
// the model's and each save of the person's is kept in the conversation (`chat.changes`): the file's text before and after
// it (texts of up to 1 MB; a larger file's change is listed without them), when, and how many lines it put in and took
// away. A text before that is the change before's text after is kept once. The files the model read are kept by their
// paths (`chat.reads`). The pane reads a file's text here, saves the person's edit (never over a change the person has
// not seen), and undoes a change, asking first, through the page, where that would take later changes with it or remove
// the file. Nothing outside the folder the tools work in, or through a link out of it, is read or written here, and a save
// goes nowhere into .git or .claude, as a write of the model's does not.
import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { WINDOWS, fail, file, fold, slash, sum, under } from "../common.mjs";
import { locate, writable } from "../tools/files.mjs";
import { counts, linesOf } from "../web/diff.js";

/** Bytes of a file's text kept before and after a change, and shown in the pane. */
export const KEEP = 1e6;
/** A file's bytes as text: UTF-8 that reads back to the same bytes, of at most KEEP bytes; else undefined. */
const asText = bytes => { if (bytes.length > KEEP) return undefined; const text = bytes.toString("utf8"); return Buffer.from(text).equals(bytes) ? text : undefined; };
/** A file's bytes, or null where there is no file. */
const bytesOf = target => { try { return fs.statSync(target).isFile() ? fs.readFileSync(target) : null; } catch { return null; } };
/** A folder in Windows' Explorer, or a file selected in its folder. The path is one argument, quoted, with no shell. */
const explorer = (target, isFile) => {
    if (!WINDOWS) {
        // Linux: the folder (a file's own) in the desktop's file manager.
        spawn("xdg-open", [isFile ? path.dirname(target) : target], { detached: true, stdio: "ignore" }).on("error", () => {}).unref();
        return;
    }
    spawn("explorer.exe", [isFile ? `/select,"${target}"` : `"${target}"`], { detached: true, stdio: "ignore", windowsVerbatimArguments: true }).on("error", () => {}).unref();
};

/** The changes of the host's state `h` (start.mjs), with the page's events (`tell`) and the conversations' files (`chats`). */
export function changes(h, { tell, chats }) {
    const list = () => (h.chat.changes ??= []);
    const folder = () => h.chat.folder || h.root; // the conversation's: where its changes were made
    const named = target => slash(path.relative(folder(), target));
    const idle = () => { if (h.busy) throw fail(409, "a reply is being written: stop it first"); };
    const told = () => tell.emit({ type: "files", files: summary() });

    /** The changes of one file, oldest first, each with its text before as it was. */
    function of(target) {
        let after;
        return list().filter(r => fold(r.path) === fold(target)).map(r => { const was = r.same ? after : r.before; after = r.after; return { ...r, before: was }; });
    }
    /** Keeps a change, with its counts, and tells the page. */
    function record(r) {
        const last = of(r.path).at(-1), same = r.before != null && last?.after === r.before;
        const known = r.before !== undefined && r.after !== undefined;
        list().push({ ...r, at: Date.now(), ...(r.after !== undefined && { lines: linesOf(r.after).length }), ...(known && counts(r.before, r.after)), ...(same && { before: undefined, same: true }) });
        told();
    }
    /** The file as `text` (null: no file). */
    const put = (target, text) => (text === null ? fs.rmSync(target, { force: true }) : fs.writeFileSync(target, text));
    /** The note the model gets with the person's next message, in place of an earlier one about the same file and kind. */
    const tellModel = (key, words) => { h.notes = h.notes.filter(note => !note.startsWith(key)); h.notes.push(key + words); };

    /** A file of the folder the tools work in, by its path there as the pane names it: its whole path and its name. Not a
     *  file of a conversation held in another folder, outside the folder, or through a link out of it. */
    function here(given) {
        const name = String(given ?? "");
        if (fold(folder()) !== fold(h.root)) throw fail(409, `this conversation was held in ${folder()}: its files open where the tools work there`);
        if (!name || name.length > 1000 || name.includes("\0") || path.isAbsolute(name)) throw fail(400, "a file is named by its path in the folder");
        const { target, inside, linked } = locate(name);
        if (!inside || linked || fold(target) === fold(h.root)) throw fail(403, `${name}: not a file of this conversation's folder`);
        return { target, rel: slash(path.relative(h.root, target)) };
    }

    /** Before a call of the model's runs: the file it names by its path in the folder (`file`, by which the page opens it)
     *  and, for a write or an edit, its text as it is (null: no file; undefined: too large, or not text). A write or an
     *  edit outside the folder is refused here, as the tool would refuse it. */
    function before(call) {
        if (call.name === "Write" || call.name === "Edit") {
            const { target } = writable(file(call.input)), bytes = bytesOf(target);
            return { path: target, file: slash(path.relative(h.root, target)), before: bytes === null ? null : asText(bytes) };
        }
        if (call.name !== "Read") return null;
        const { target, inside, linked } = locate(file(call.input)), mine = inside && !linked && fold(target) !== fold(h.root);
        return { path: target, read: true, ...(mine && { file: slash(path.relative(h.root, target)) }) };
    }
    /** After it ran: a read is kept by its path, a write or an edit as a change. Gives whether the change can be undone
     *  (its text before was kept). */
    function after(call, kept) {
        if (kept.read) {
            const reads = (h.chat.reads ??= []);
            if (!reads.some(p => fold(p) === fold(kept.path))) { reads.push(kept.path); told(); }
            return false;
        }
        const bytes = bytesOf(kept.path) ?? Buffer.alloc(0);
        record({ id: call.id, by: "model", what: call.name, path: kept.path, before: kept.before, after: asText(bytes), sum: sum(bytes), size: bytes.length });
        return kept.before !== undefined;
    }

    /** The undo of a call's row: the file as it was before the call, if it is still as that call left it. A file changed
     *  since (by a later call, by a command, by the person) is left alone. Conversations from before `changes` was kept
     *  have their texts in `chat.undo`. */
    function undo(id) {
        idle();
        const chat = h.chat, n = chat.items.findIndex(item => item.id === id), r = list().find(c => c.id === id && c.by === "model"), old = !r && chat.undo?.[id];
        const kept = r ? !r.undone && of(r.path).find(c => c.id === id) : old;
        if (!kept || kept.before === undefined || n < 0) throw fail(400, "nothing to undo there");
        let target;
        try { ({ target } = writable(kept.path)); } catch { throw fail(409, "that file is not in the folder the tools work in now"); }
        const bytes = bytesOf(target);
        if ((bytes ? sum(bytes) : "") !== (r ? r.sum : old.after)) throw fail(409, "the file has changed since, so it was not put back");
        put(target, kept.before);
        if (r) r.undone = Date.now(); else delete chat.undo[id];
        tell.patch(n, { undo: null, undone: true });
        h.notes.push(`[The user undid your ${chat.items[n].name} of ${slash(path.relative(h.root, target))}: the file is as it was before that call${kept.before === null ? ", which is not there" : ""}.]`);
        chats.save();
        told();
    }

    /** "Undo this edit", in the pane: the file as it was before the change `id`, with the changes after it undone too.
     *  Where that would take later changes with it (the conversation's, or changes made outside it since the last), or
     *  remove the file, nothing is done unless `sure`: the answer says what it would take, for the page to ask. */
    function revert(id, sure) {
        idle();
        const r = list().find(c => c.id === id);
        if (!r || r.undone) throw fail(400, "nothing to undo there");
        const all = of(r.path), at = all.findIndex(c => c.id === id), was = all[at].before;
        if (was === undefined) throw fail(400, "the file was larger than 1 MB, or not text, before this change, so it was not kept");
        let target;
        try { ({ target } = writable(r.path)); } catch { throw fail(409, "that file is not in the folder the tools work in now"); }
        const later = all.slice(at + 1).filter(c => !c.undone), bytes = bytesOf(target);
        const outside = (bytes ? sum(bytes) : "") !== (later.at(-1) ?? r).sum;
        if (!sure && (later.length || outside || was === null)) return { done: false, later: later.length, outside, removes: was === null };
        put(target, was);
        const when = Date.now(), name = slash(path.relative(h.root, target)), more = later.length ? ` and the ${later.length} later change${later.length === 1 ? "" : "s"} of it` : "";
        for (const c of [r, ...later]) {
            list().find(x => x.id === c.id).undone = when;
            const n = c.by === "model" ? h.chat.items.findIndex(item => item.id === c.id) : -1;
            if (n >= 0) tell.patch(n, { undo: null, undone: true });
        }
        tellModel(`[The user put ${name} back `, r.by === "model" ? `as it was before your ${r.what} of it${more}${was === null ? ", which is not there" : ""}: read it again before you change it.]`
            : `as it was before their own edit of it${more}: read it again before you change it.]`);
        chats.save();
        told();
        return { done: true };
    }

    /** The person's own edit of a file, from the pane. It is written only over the text it was made from (`base`, that
     *  text's SHA-256), so that a change the person has not seen is never overwritten: otherwise nothing is written and the
     *  answer gives the file's sum now ("" if it is gone). A file whose lines end in \r\n keeps them so. Kept as a change of
     *  theirs; the model is told with the person's next message. */
    function save(given, text, base) {
        const { target, rel } = here(given);
        try { writable(target); } catch (e) { throw fail(403, e.message); }
        if (typeof text !== "string" || Buffer.byteLength(text) > KEEP) throw fail(400, "a file saved here is text of at most 1 MB");
        const bytes = bytesOf(target), now = bytes ? sum(bytes) : "";
        if (now !== String(base ?? "")) return { done: false, sum: now };
        const was = bytes === null ? null : asText(bytes);
        if (was === undefined) throw fail(400, `${rel} is not text of at most 1 MB`);
        const out = was?.match(/\r?\n/)?.[0] === "\r\n" ? text.replace(/\r?\n/g, "\r\n") : text;
        if (out === was) return { done: true, sum: now };
        fs.writeFileSync(target, out);
        const written = Buffer.from(out);
        record({ id: `you_${Date.now().toString(36)}_${crypto.randomBytes(3).toString("hex")}`, by: "you", what: "Save", path: target, before: was, after: out, sum: sum(written), size: written.length });
        tellModel(`[The user changed ${rel} `, "themselves, in the app: read it again before you change it.]");
        chats.save();
        return { done: true, sum: sum(written) };
    }

    /** A file's text for the pane, or why it is not shown: missing, larger than 1 MB, or not text. */
    function read(given) {
        const { target, rel } = here(given);
        let stat;
        try { stat = fs.statSync(target); } catch { return { path: rel, missing: true }; }
        if (!stat.isFile()) throw fail(400, `${rel} is a folder`);
        if (stat.size > KEEP) return { path: rel, size: stat.size, large: true };
        const bytes = fs.readFileSync(target), text = bytes.includes(0) ? undefined : asText(bytes);
        return text === undefined ? { path: rel, size: bytes.length, binary: true } : { path: rel, size: bytes.length, text, sum: sum(bytes) };
    }

    /** One file's changes, newest first, with their texts before and after (null: no file; none where they were not kept). */
    function history(given) {
        const name = fold(slash(String(given ?? ""))), first = list().find(r => fold(named(r.path)) === name);
        const mine = fold(folder()) === fold(h.root);
        return { path: first ? named(first.path) : slash(String(given ?? "")), changes: first ? of(first.path).reverse().map(c => ({ id: c.id, by: c.by, what: c.what, at: c.at, before: c.before, after: c.after,
            add: c.add, del: c.del, lines: c.lines, size: c.size, undone: c.undone ?? null, kept: c.before !== undefined && c.after !== undefined, can: mine && !c.undone && c.before !== undefined })) : [] };
    }

    /** The side bar's list: the files the conversation changed, newest first, each with its last change; the files it only
     *  read in its folder, and how many it read outside it. `here`: the folder is the one the tools work in now. */
    function summary() {
        const root = folder(), files = new Map();
        for (const r of list()) {
            const key = fold(r.path), f = files.get(key) ?? { path: named(r.path), count: 0, made: r.before === null, target: r.path };
            f.count++;
            f.last = r;
            files.set(key, f);
        }
        const changed = [...files.values()].sort((a, b) => b.last.at - a.last.at).map(({ path: name, count, made, target, last }) => ({ path: name, count, made, at: last.at, by: last.by, what: last.what,
            undone: !!last.undone, add: last.add, del: last.del, lines: last.lines, size: last.size, gone: !fs.existsSync(target) }));
        const reads = (h.chat.reads ?? []).filter(p => !files.has(fold(p))), inside = reads.filter(p => under(p, root));
        return { folder: root, here: fold(root) === fold(h.root), changed, read: inside.map(named), outside: reads.length - inside.length };
    }

    /** The folder in Explorer, or a file of it selected there. */
    function reveal(given) {
        const target = given ? here(given).target : folder();
        if (!fs.existsSync(target)) throw fail(404, "it is no longer there");
        (h.opts.reveal ?? explorer)(target, !!given);
    }

    const routes = {
        "POST /api/file": b => read(b.path),
        "POST /api/changes": b => history(b.path),
        "POST /api/save": b => save(b.path, b.text, b.base),
        "POST /api/revert": b => revert(String(b.id ?? ""), b.sure === true),
        // Puts a file back as it was before a write or an edit, if it is still as that call left it. The model is told with the next message.
        "POST /api/undo": b => { undo(String(b.id ?? "")); return {}; },
        "POST /api/reveal": b => { reveal(b.path ? String(b.path) : ""); return {}; },
    };
    return { before, after, summary, routes };
}
