// Where a path leads from the working folder, whether a tool may write there, and the tool Write.
import fs from "node:fs";
import path from "node:path";
import { WINDOWS, fold } from "../common.mjs";

// The content of the last call that was refused (a create over a file, a replace that would drop most of one, a path
// out of the folder) or that the reply's limit cut off before its path: { chat, fits, text, frag, replace }. The model
// wrote it at 30 tokens a second, so it is not asked for again: a call of the same conversation (`chat`) for a file it
// was meant for (`fits(target)`: that file; for a path out of the folder, a file of the same name; any file where the
// call had no path) with no content, or with the same, writes it. A call for another file, such as an empty file that
// is meant to be empty, does not.
let kept = null;
// The refusal names the call to answer with: left to its habit, the model sends the content again (results/client.md).
// `over`: the content starts as the file does, so it is the whole file again and not a next part: the call named replaces.
const confirm = (given, over) => {
    const [append, replace] = [`add it to the file's end`, `replace the file with it`];
    return `Do not send the content again, it is remembered. Reply with exactly this call to ${over ? replace : append}: path "${given}", mode "${over ? "replace" : "append"}", `
        + `and no content parameter (mode "${over ? "append" : "replace"}" would ${over ? append : replace} instead)`;
};
const first = text => text.trimStart().split("\n", 1)[0].trim(); // a text's first line that is not blank
// After a call cut inside its content: { chat, target, text }, the unfinished last line that was held back, for the next
// part of that file in that conversation.
let tail = null;
// The file the last call wrote: the one the model is in the middle of, if any.
let last = null;
// The files that a write of this process made, or wrote whole: the model's own, which it may write anew.
const made = new Set();
// The replaces that were asked about (one that would drop most of a file), by file: the content each came with. The same
// call a second time is its confirmation, as `kept` has it, also where calls for other files came between, which forget
// what was kept: a reply's calls run one after another, and in one session a scaffold's favicon.svg of 749 characters
// was to be replaced by one of 354, refused, a call for another file ran, and the same replace in the next reply was
// refused again; the file was never written.
const refused = new Map();
/** What the model is told of `write`'s modes, where the tool is declared (here, and by the chat window's host). */
export const MODES = "create: a new file (one you wrote or read earlier is written anew); append: add to a file's end; replace: overwrite a file. With no mode: create, or the next part of the file your last call wrote";

/** Where `given` leads from the working folder (the process's; Git Bash's /c/... is C:/...): the folder as it
 *  really is, the file's whole path, whether that path is inside the folder by its name, and, if it is, whether
 *  a link on the way leads out of it all the same. */
export function locate(given) {
    const root = fs.realpathSync(process.cwd());
    const within = p => fold(p) === fold(root) || fold(p).startsWith(fold(root) + path.sep);
    const target = path.resolve(root, WINDOWS ? given.replace(/^\/([a-z])\//i, "$1:/") : given);
    const inside = within(target);
    let folder = fold(target) === fold(root) ? root : path.dirname(target); // the nearest folder that exists, as it really is
    while (inside && !fs.existsSync(folder)) folder = path.dirname(folder);
    const linked = inside && (!within(fs.realpathSync(folder)) || !!fs.lstatSync(target, { throwIfNoEntry: false })?.isSymbolicLink());
    return { root, target, inside, linked };
}

/** The codes of a temporary file or a rename refused where the file itself may still be written in place: on Windows a
 *  file that another program holds open without leave to delete it (C's and Python's open() hold files so there) refuses
 *  the rename with EPERM, where a plain write goes through; a folder that takes no new file refuses the temporary one. */
const HELD = new Set(["EPERM", "EACCES", "EBUSY"]);
const mayWrite = file => { try { fs.accessSync(file, fs.constants.W_OK); return true; } catch { return false; } };

/** Writes `text` over the file `target` so that no reader, and no crash, sees half of it: to a temporary file beside it
 *  (same folder, so the same file system), synced, then renamed over it, which is one step (portertech/filesystem-mcp-server's
 *  atomic write). The file keeps its permissions. It is written in place, as before, where it is not there (nothing to
 *  keep), where it is read-only (a rename would replace it on Linux; in place it is refused, as it was), where it has
 *  other hard links (a rename would part it from them), and where the temporary file or the rename is refused (`HELD`).
 *  Used where a file that is there is changed whole (Edit, Write's "replace"); `writable` has already refused a link, so
 *  the rename never replaces one. */
export function atomic(target, text) {
    const st = fs.statSync(target, { throwIfNoEntry: false });
    if (!st || st.nlink > 1 || !mayWrite(target)) return fs.writeFileSync(target, text);
    const mode = st.mode & 0o7777, temp = path.join(path.dirname(target), `.${path.basename(target)}.${process.pid}.${Date.now().toString(36)}.tmp`);
    try {
        const fd = fs.openSync(temp, "wx", mode);
        try { fs.writeFileSync(fd, text); fs.fsyncSync(fd); } finally { fs.closeSync(fd); }
        fs.chmodSync(temp, mode);
        fs.renameSync(temp, target);
    } catch (e) {
        fs.rmSync(temp, { force: true });
        if (!HELD.has(e.code)) throw e;
        fs.writeFileSync(target, text);
    }
}

/** `target` as the file system names it: the nearest part of it that is there, by its own name (`realpathSync.native`
 *  gives .git for GIT~1, its 8.3 short name, for .GIT and for .git::$INDEX_ALLOCATION, and the place a link or a
 *  junction leads to), then the parts that are not there yet, as they are written. */
export function actual(target) {
    const rest = [];
    for (let up = path.dirname(target); !fs.existsSync(target) && up !== target; [target, up] = [up, path.dirname(up)]) rest.unshift(path.basename(target));
    return path.join(fs.realpathSync.native(target), ...rest);
}

/** The text of the file `target`, where its bytes are UTF-8 that reads back to the same bytes; else a refusal, as an
 *  error the model reads (`what`: the tool or the mode that would change the file). Read as UTF-8, every byte of another
 *  encoding (an é of Windows-1252, every character of UTF-16) becomes U+FFFD, and writing the text back puts that in
 *  place of each of them, in the whole file; appending UTF-8 to such a file mixes two encodings in it. */
export function utf8(given, target, what) {
    const bytes = fs.readFileSync(target), text = bytes.toString("utf8");
    if (!Buffer.from(text, "utf8").equals(bytes)) throw notText(given, what);
    return text;
}
const notText = (given, what) => new Error(`${given} is not UTF-8 text (it may be Windows-1252 or UTF-16): ${what} would change every character of it that is not ASCII, `
    + "so nothing was changed. Tell the user; whether to convert the file is theirs to decide");

/** The whole path of the file `given` if a tool may write it, with the working folder: a file inside the folder,
 *  not through a link out of it, not in .git or .claude (what is written there can run as code or change what
 *  the model is allowed), by whatever name the path reaches them. Otherwise the refusal, as an error the model reads.
 *  On Windows a name holds no ":" (a stream of a file, or .git::$INDEX_ALLOCATION, the folder .git itself) and does
 *  not end in a dot or a space (which Windows' programs drop, so that ".git." is .git to them). */
export function writable(given) {
    const { root, target, inside, linked } = locate(given);
    if (!given || !inside || fold(target) === fold(root)) throw new Error(`${given || "no path"}: give a file inside the working folder ${root}`);
    const parts = path.relative(root, target).split(path.sep);
    if (WINDOWS && parts.some(part => part.includes(":") || /[. ]$/.test(part))) throw new Error(`${given}: a name on Windows holds no ":" and does not end in a dot or a space`);
    const real = path.relative(fs.realpathSync.native(root), actual(target)).split(path.sep);
    if ([...parts, ...real].some(part => /^\.(git|claude)$/i.test(part))) throw new Error("nothing is written into .git or .claude");
    if (linked) throw new Error(`${given}: a link leads out of the working folder`);
    return { root, target };
}

/** Writes `content` to the file `given` inside the working folder: mode "create" (the file must not exist yet,
 *  unless a write of this process made it, or `known` says it is the conversation's own: then it is written anew),
 *  "append" or "replace". `known(target)`, the host's word (start.mjs): the file was made since the conversation began
 *  (a scaffold's file, a build's) or the model has read it there, so a write over it is meant and not blind. In one
 *  session three creates over the files a scaffold's command had just made were refused, and the model sent each
 *  file's content again. Nothing outside the
 *  folder, through a link out of it, or in .git or .claude (`writable`). A replace by less than half of what
 *  the file holds is done only when confirmed: a next part sent with the wrong mode would lose the file's first
 *  part. A refused call's content is kept for its confirmation (`kept`); any other call forgets it. `cut`: the
 *  member inside which the reply's limit cut the call off (the server ended the call there and names the member,
 *  server.rs). Inside the path or the mode, nothing is written. Inside the content, what came is written up to
 *  its last whole line, and the answer says which line is unfinished and where it stops. That line is held back
 *  (`tail`) because the model goes on in one of two ways (both seen, results/client.md): from where its text
 *  stopped, and then what was held back is put before the next part; or with that line written again, whole.
 *  `chat`: the conversation the call is of, whose alone the kept content and the held back line are. A file that is
 *  not UTF-8 is not appended to (`utf8`). Says what the file then holds. */
export function write(given, content, mode = "create", cut = "", known = null, chat = "") {
    if (cut && cut !== "content") throw new Error(`the reply's length limit cut this call off inside its ${cut}: nothing is written. Send the call again`);
    const unsaid = mode === ""; // a tool's call that named no mode
    if (unsaid) mode = "create";
    const flags = { create: "wx", append: "a", replace: "w" };
    if (!flags[mode]) throw new Error("mode is create, append or replace");
    let frag = null; // of a call that was cut: its unfinished last line, held back
    if (cut) {
        frag = content.slice(content.lastIndexOf("\n") + 1);
        if (frag.length === content.length || frag.length > 400) frag = ""; // no whole line before it, or too long to say again: written as it came
        content = content.slice(0, content.length - frag.length);
    }
    if (cut && !given) {
        kept = { chat, fits: () => true, text: content, frag };
        throw new Error(`the reply's length limit cut this call off before its path, so nothing was written. Do not send the content again, it is remembered (${content.length} characters). Reply with a call that has the path, the mode, and no content parameter`);
    }
    let place;
    try {
        place = writable(given);
    } catch (e) {
        // A path that leads out of the folder. One was seen with a single folder's name wrong in a whole path, and the
        // file's 14,938 characters were written again (two minutes): the text is kept as it is for a refused mode, and
        // the answer names the path that the wrong one's last parts make under the folder, where its folder is there.
        if (!/give a file inside the working folder/.test(e.message) || !given || !content) throw e;
        const parts = given.split(/[\\/]+/).filter(part => part && part !== "." && part !== ".." && !/^[a-z]:$/i.test(part)), here = fs.realpathSync(process.cwd());
        const right = parts.map((part, i) => parts.slice(i).join("/")).find(rest => fs.existsSync(path.dirname(path.join(here, rest))));
        // For the file the wrong path meant: one of its name, in whichever folder the model then names.
        const name = fold(parts.at(-1) ?? "");
        kept = { chat, fits: t => fold(path.basename(t)) === name, text: content, frag };
        throw new Error(`${e.message}, by its path from there${right ? ` (as "${right}")` : ""}. Do not send the content again, it is remembered (${content.length} characters). `
            + `Reply with a call that has ${right ? `the path "${right}"` : "a path inside the working folder"}, the mode, and no content parameter`);
    }
    const { root, target } = place;
    // The kept content confirmed: a call of its conversation for its file (`fits`) without content, or with it again.
    const again = kept && !cut && kept.chat === chat && kept.fits(target) && (content === "" || content === kept.text) ? kept : null;
    kept = null;
    if (again) [content, frag] = [again.text, again.frag];
    const keep = replace => (kept = { chat, fits: t => fold(t) === fold(target), text: content, frag, replace });
    const there = !!fs.statSync(target, { throwIfNoEntry: false })?.isFile(), raw = there ? fs.readFileSync(target) : null, held = raw ? raw.toString("utf8") : "";
    const same = first(content) !== "" && first(content) === first(held); // it starts as the file does: the whole file again, not a next part
    // A call that named no mode, for the file the last call wrote: that file's next part, unless the content starts as
    // the file does. The model left the mode out in 6 of 22 calls of one session, each the next part of the file it
    // was writing (results/client.md). A file from before that exists is asked about, as a create over it is: content
    // added by mistake to a file from before would have to be written again.
    const next = unsaid && last === fold(target) && there && !same;
    if (next) mode = "append";
    // A file that a write of this process made is the model's to write anew, by "create" as by "replace": refused, it
    // wrote the same text under another name (twice in one session, and the kept text was asked for in neither case:
    // results/client.md). In the records a next part with the wrong mode came with no mode at all (8 of 8), and a
    // "create" over a file that exists held the whole file (3 of 3). So a mode has to be named, or the content has to
    // start as the file does: a call with no mode and another start, for a file that the last call did not write, is
    // asked about as before, since it may be a next part.
    const wrote = there && made.has(fold(target)), own = wrote || (there && !!known?.(target)), named = mode;
    if (own && mode === "create" && (!unsaid || same)) mode = "replace";
    // A replace that would drop more than half of what the file holds is done only when confirmed: a next part sent with
    // the wrong mode would lose the file's first part. For the model's own file that is asked only where the content
    // looks like a next part: under half as long, beginning otherwise than the file does, and not sent as a "replace"
    // by name, which no next part was (those of the records came with no mode at all, 8 of 8). Nor is it asked for a
    // file that is the conversation's own by the host's word alone (`known`): no write of this process made it, so the
    // model is not in the middle of writing it in parts. A call that names "replace" is answered with the replace to
    // confirm, also over a file from before: told to append, the model sent a scaffold's shorter file again and again.
    const twice = content !== "" && refused.get(fold(target)) === content; // this replace, with this content, was asked about before
    if (mode === "replace" && !again?.replace && !twice && content.length < held.length / 2 && !(own && (same || named === "replace" || !wrote))) {
        keep(true);
        refused.set(fold(target), content);
        throw new Error(`${given} holds ${held.length} characters and this content ${content.length}: mode "${named}" would ${named === "create" ? "write the file anew and " : ""}drop the rest, so nothing was written. ${confirm(given, own || named === "replace")}`);
    }
    // The next part after a cut call. It starts the unfinished line again (with that line; after blank space only, with
    // blank space of its own), or it goes on from where the model's text stopped: then what was held back comes first.
    if (mode === "append" && raw && !Buffer.from(held, "utf8").equals(raw)) throw notText(given, 'mode "append"');
    const lead = mode === "append" && tail?.chat === chat && tail.target === fold(target) ? tail.text : "";
    if (lead && !(lead.trim() ? content.replace(/^\n+/, "").startsWith(lead) : /^\s/.test(content))) content = lead + content;
    fs.mkdirSync(path.dirname(target), { recursive: true });
    try {
        if (mode === "replace" && there) atomic(target, content); else fs.writeFileSync(target, content, { flag: flags[mode] });
    } catch (e) {
        if (e.code !== "EEXIST") throw e;
        keep(false);
        throw new Error(`${given} exists (${fs.statSync(target).size} bytes) and ${own ? "this call named no mode" : 'mode "create" never overwrites'}, so nothing was written. ${confirm(given, same)}`);
    }
    if (tail?.chat === chat && tail.target === fold(target)) tail = null;
    last = fold(target);
    refused.delete(last);
    if (!there || mode === "replace") made.add(last); // made by this call, or written whole by it: the model's own from now on
    const now = fs.readFileSync(target, "utf8");
    const holds = `${path.relative(root, target)} now holds ${now.length} characters in ${now.split("\n").length - now.endsWith("\n")} lines`;
    if (frag === null) return `${mode === "append" ? "appended" : "wrote"} ${content.length} characters: ${holds}`
        + (next ? ` (the call named no mode and the file exists, so the content went to its end; mode "replace" writes a file anew)` : "")
        + (own && named === "create" ? ` (the file was ${wrote ? "written earlier in this session" : "made or read in this conversation"}: it is written anew)` : "");
    if (frag) tail = { chat, target: fold(target), text: frag };
    // The answer asks for what the model does by itself more often than not: to go on from where its text stopped.
    return `the reply's length limit cut this call off: ${holds}`
        + (frag.trim() ? `. The content stopped inside this line:\n${frag}\nGo on from exactly where it stops`
            : ` and ends with the line:\n${now.trimEnd().split("\n").pop().slice(-200)}\nGo on from ${now.endsWith("\n") ? "the line after it" : "exactly there"}`)
        + `, in a call with mode "append"; do not write again what the file holds`;
}
