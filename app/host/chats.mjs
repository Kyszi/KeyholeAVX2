// Conversations: one file each in the app data directory's chats folder, written whole under another name
// and then renamed, so that none is left half; and beside it, ID.log, the engine's lines of its turns (chat-log.mjs),
// which goes with it when it is deleted, as its background jobs' output does (jobs\ID beside the chats folder, jobs.mjs).
// A conversation's pictures (the ones the person sent, the ones a tool gave the model) are files of their own in
// ID.pictures beside it, each named by its content and written once; the conversation's file holds their names. The
// file is written anew at every step of a turn, and held whole it carried every picture twice, as base64: in the
// messages the engine is sent and in the items the page shows. A session's 31 pictures of a page made a file of 22.6 MB
// (results/client.md, "The app's tools in a session that built a site"). In memory a picture is as it was: its base64,
// which the engine's request and the page take.
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fail } from "../common.mjs";
import { change } from "./tell.mjs";

const ID = /^[0-9a-z]{6,12}-[0-9a-f]{8}$/;
const brief = c => ({ id: c.id, title: c.title, updated: c.updated, folder: c.folder });
const ENDINGS = { "image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/bmp": ".bmp" };
/** Whether a value of a conversation is a picture: its media type and its base64 (`data`), or its file's name (`file`). */
const pictured = v => !!v && typeof v === "object" && typeof v.media_type === "string" && v.media_type.startsWith("image/");
const filed = new WeakMap(); // a picture held in memory -> its file's name once it is written, or "" where it stays in the conversation's file

/** A conversation as its file's text: every picture by its file's name in `dir`, written there if it is not yet. What
 *  only looks like a picture (its `data` is not the base64 its own bytes make again) stays as it is: read back, a
 *  picture must be the same text to the letter, since the engine keeps its context only as far as a prompt starts as
 *  the one before did. */
function written(chat, dir) {
    return JSON.stringify(chat, (key, value) => {
        if (!pictured(value) || typeof value.data !== "string") return value;
        let name = filed.get(value);
        if (name === undefined) {
            const bytes = Buffer.from(value.data, "base64");
            name = bytes.length && bytes.toString("base64") === value.data ? crypto.createHash("sha256").update(bytes).digest("hex").slice(0, 40) + (ENDINGS[value.media_type] ?? ".bin") : "";
            if (name && !fs.existsSync(path.join(dir, name))) { fs.mkdirSync(dir, { recursive: true }); fs.writeFileSync(path.join(dir, name), bytes); }
            filed.set(value, name);
        }
        if (!name) return value;
        const { data, ...rest } = value;
        return { ...rest, file: name };
    });
}
/** A conversation read from its file, its pictures taken in from `dir`: one whose file is gone is an empty picture. A
 *  file's name is a name in `dir` and nothing more. A conversation kept before pictures were files holds them itself. */
function pictures(node, dir) {
    if (Array.isArray(node)) for (const one of node) pictures(one, dir);
    else if (node && typeof node === "object") {
        if (pictured(node) && typeof node.file === "string" && node.data === undefined) {
            const name = node.file;
            delete node.file;
            try { node.data = /^[0-9a-f]{40}\.[a-z]{3}$/.test(name) ? fs.readFileSync(path.join(dir, name)).toString("base64") : ""; filed.set(node, name); } catch { node.data = ""; }
        } else for (const one of Object.values(node)) pictures(one, dir);
    }
    return node;
}

/** Why a conversation read from its file is not one in the form the host writes, or "": a message is a role and a list
 *  of blocks, each with its type; an item is an object with its kind (`t`). A file that is not so (damaged, or written
 *  by hand) is not opened, and stays as it is. */
function misshapen(chat) {
    const object = v => v !== null && typeof v === "object" && !Array.isArray(v);
    if (!object(chat)) return "it holds no conversation";
    if (!Array.isArray(chat.messages) || !Array.isArray(chat.items)) return "it has no list of messages or of items";
    const m = chat.messages.findIndex(x => !object(x) || !["user", "assistant"].includes(x.role) || !Array.isArray(x.content) || !x.content.every(b => object(b) && typeof b.type === "string"));
    if (m >= 0) return `its message ${m + 1} is not a role and a list of blocks`;
    const i = chat.items.findIndex(x => !object(x) || typeof x.t !== "string");
    if (i >= 0) return `its item ${i + 1} is not one the page shows`;
    if (chat.undo !== undefined && !object(chat.undo)) return "its undo is not a list by call";
    if (["title", "folder"].some(key => chat[key] !== undefined && typeof chat[key] !== "string")) return "its title or folder is not text";
    return "";
}

/** A new conversation in `folder`: what the model is sent (`messages`), what the page shows (`items`, which a
 *  compaction leaves whole), and for each write or edit the file as it was before (`undo`), so that the person can
 *  put it back. */
export const fresh = folder => ({ v: 1, id: Date.now().toString(36) + "-" + crypto.randomBytes(4).toString("hex"), title: "", created: Date.now(),
    updated: Date.now(), folder, messages: [], items: [], undo: {} });

/** A conversation's title from its first message: the message on one line, and where it is longer than 60 characters, cut
 *  after a whole word with "…", which says that it goes on. A message that begins with one long word (an address, a path)
 *  is cut within it. */
export function titled(words) {
    const line = words.trim().replace(/\s+/g, " ");
    if (line.length <= 60) return line;
    const cut = line.slice(0, 60), space = cut.lastIndexOf(" ");
    return (space >= 30 ? cut.slice(0, space) : cut.slice(0, 59)).replace(/[\s.,;:\uD800-\uDBFF]+$/, "") + "…";
}

/** The conversations kept in `dir`, newest first, each by its id, title, last change and folder.
 *  shortcut: every conversation is read whole at the start for its title; an index beside them if hundreds make the start slow. */
export function kept(dir) {
    return (fs.existsSync(dir) ? fs.readdirSync(dir) : []).flatMap(name => {
        try { return name.endsWith(".json") ? [brief(JSON.parse(fs.readFileSync(path.join(dir, name), "utf8")))] : []; } catch { return []; }
    }).filter(c => ID.test(c.id ?? "")).sort((a, b) => b.updated - a.updated);
}

/** Saving, opening and deleting the conversations of the host's state `h` (start.mjs). */
export function chats(h, tell) {
    const place = id => { if (!ID.test(id)) throw fail(400, "no such conversation"); return path.join(h.opts.chats, id + ".json"); };
    const picturesOf = id => place(id).replace(/\.json$/, ".pictures");
    /** Writes the conversation at hand, unless nothing is in it yet. A write that fails (a full drive, the file held by an
     *  antivirus or a backup program) is the page's note, once until a write succeeds again, and the log's line: the
     *  conversation stays whole in memory and is written again at its next change, and the turn that saves it goes on and
     *  ends as it would. Gives whether it was written. */
    let unsaved = "";
    function save() {
        const chat = h.chat;
        if (!chat.items.length) return true;
        try {
            chat.updated = Date.now();
            fs.mkdirSync(h.opts.chats, { recursive: true });
            fs.writeFileSync(place(chat.id) + ".part", written(chat, picturesOf(chat.id)));
            fs.renameSync(place(chat.id) + ".part", place(chat.id));
        } catch (e) {
            h.log(`chats: a conversation could not be saved (${e.code ?? e.name ?? "error"})`);
            if (unsaved !== chat.id) {
                unsaved = chat.id;
                tell.note("error", `This conversation could not be saved: ${e.message}. It is kept while Keyhole is open and saved again with its next change.`);
            }
            return false;
        }
        if (unsaved === chat.id) unsaved = "";
        h.chats = [brief(chat), ...h.chats.filter(c => c.id !== chat.id)];
        tell.listed();
        return true;
    }
    /** A kept conversation, read. One whose file is not in the host's form is refused and left as it is. A call that was
     *  waiting or running when the host ended was not finished. */
    function load(id) {
        let loaded;
        try { loaded = JSON.parse(fs.readFileSync(place(String(id)), "utf8")); } catch (e) {
            if (e.status) throw e;
            if (e instanceof SyntaxError) throw fail(409, `that conversation's file is damaged and was not opened; it is kept as it is: ${place(String(id))}`);
            throw fail(404, "that conversation is gone");
        }
        if (loaded?.id !== id) throw fail(400, "that file is not a conversation");
        const wrong = misshapen(loaded);
        if (wrong) throw fail(409, `that conversation's file is damaged (${wrong}) and was not opened; it is kept as it is: ${place(id)}`);
        pictures(loaded, picturesOf(id));
        for (const item of loaded.items) {
            if (item.t === "tool" && !["done", "error", "denied"].includes(item.state)) change(item, { state: "denied", result: "not finished: the window was closed", ask: null, json: null });
        }
        return loaded;
    }
    const logOf = id => place(id).replace(/\.json$/, ".log");
    /** Adds the engine's lines to a conversation's log. One that is not kept, never saved or deleted since, gets none. */
    function append(id, text) {
        if (fs.existsSync(place(id))) fs.appendFileSync(logOf(id), text);
    }
    /** Changes the items of a kept conversation that is not the one shown (a background job of it has ended, jobs.mjs).
     *  Its pictures stay the names its file holds. */
    function change(id, fn) {
        if (id === h.chat.id) return;
        try {
            const kept = JSON.parse(fs.readFileSync(place(id), "utf8"));
            fn(kept.items);
            fs.writeFileSync(place(id) + ".part", JSON.stringify(kept));
            fs.renameSync(place(id) + ".part", place(id));
        } catch {} // one deleted since, or not kept yet: nothing to change
    }
    function remove(id) {
        fs.rmSync(place(String(id)), { force: true });
        fs.rmSync(logOf(String(id)), { force: true });
        fs.rmSync(picturesOf(String(id)), { recursive: true, force: true });
        try { fs.rmSync(path.join(path.dirname(h.opts.chats), "jobs", String(id)), { recursive: true, force: true }); } catch {} // its background jobs' output, but a file a job still writes
        h.chats = h.chats.filter(c => c.id !== id);
    }
    return { save, load, remove, append, change };
}
