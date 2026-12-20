// The tool Edit: a text replaced in a file the model may write.
import fs from "node:fs";
import { file } from "../common.mjs";
import { utf8, writable } from "./files.mjs";

/** Replaces `old_string` by `new_string` in a file the model may write, where the old text is there once (or
 *  everywhere, with `replace_all`). The model writes lines with \n. A file ends its lines with \r\n, with \n, or
 *  with both: a command that rewrites a file's start in Python's text mode on Windows leaves \r\n there, and
 *  what Write appends after it ends with \n. So the old text is found whichever way each of its lines ends in
 *  the file, and the new text ends its lines as the text it replaces did (as the file's first line does, where
 *  that text held no line end). Taking one ending for the whole file made every quote of several lines fail in
 *  such a file, word for word as it was (results/client.md). A file that is not UTF-8 is not changed (`utf8`). */
export function edit(a) {
    const given = file(a), { target } = writable(given);
    if (!fs.statSync(target, { throwIfNoEntry: false })?.isFile()) throw new Error(`${given}: no such file (Write creates one)`);
    const before = utf8(given, target, "Edit");
    const lf = s => String(s ?? "").replace(/\r\n/g, "\n");
    const [old, text] = [lf(a.old_string), lf(a.new_string)];
    if (!old) throw new Error(`old_string is empty: to write ${given} anew, call Write with its whole text and mode "replace" (mode "append" adds to its end)`);
    if (old === text) throw new Error("old_string and new_string are the same");
    const pattern = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\n/g, "\\r?\\n");
    let found = new RegExp(pattern(old), "g"), places = [...before.matchAll(found)], put = text, said = "";
    if (!places.length) {
        // Where a quote copied from Read's lines goes wrong is its first token: how deep the first line is indented
        // (results/qwen-code-by-mode.md: the model computed exactly, made to predict its own quotes again, is
        // certain at 993 of 995 quoted tokens; one quote start of 12 would be drawn at another depth with
        // probability 0.36). A quote that is in the file once, but for the blank space before its first line, is
        // taken: that line keeps the file's indentation, and the new text's first line gets it too.
        // Every other line of the quote has to stand as it is, and a quote that starts inside a line is not looked for.
        const bare = s => s.replace(/^[ \t]+/, ""), loose = new RegExp("(?<=^[ \\t]*)" + pattern(bare(old)), "gm");
        const once = bare(old) ? [...before.matchAll(loose)] : [];
        if (once.length !== 1) throw new Error(`old_string is not in ${given}: ${near(lf(before), old)}`);
        [found, places, put, said] = [loose, once, bare(text), " (the first line's indentation is the file's)"];
    }
    if (places.length > 1 && !a.replace_all) throw new Error(`old_string is in ${given} ${places.length} times: add lines around it until it is there once, or set replace_all`);
    const first = before.match(/\r?\n/)?.[0] === "\r\n";
    fs.writeFileSync(target, before.replace(found, was => ((was.includes("\n") ? was.includes("\r\n") : first) ? put.replace(/\n/g, "\r\n") : put)));
    const line = before.slice(0, places[0].index).split("\n").length;
    return { text: `edited ${given}: ${places.length === 1 ? `line ${line}` : `${places.length} places, the first at line ${line}`}${said}`, diff: { line, old: String(a.old_string), new: String(a.new_string ?? "") } };
}

/** What to tell the model when its old text is not in the file `held`: where the text's lines stand with other
 *  spacing, or where its first lines stand and how the file goes on after them, with the file's own lines to
 *  copy; so that the next call needs no Read between. Whole lines only: a piece of a line is not looked for. */
function near(held, old) {
    const want = old.split("\n"), have = held.split("\n"), same = (a, b) => a.trim() === b.trim();
    const from = want.findIndex(l => l.trim());
    let at = -1, n = 0;
    for (let i = 0; from >= 0 && i < have.length; i++) {
        if (!same(have[i], want[from])) continue;
        let k = 1;
        while (from + k < want.length && i + k < have.length && same(have[i + k], want[from + k])) k++;
        if (k > n) [at, n] = [i, k];
    }
    const lines = (a, b) => have.slice(a, b).map((l, k) => `${a + k + 1}\t${l}`).join("\n").slice(0, 1200);
    if (at < 0) return "Read the file and copy the text exactly, with its indentation";
    if (from + n === want.length) return `lines ${at + 1} to ${at + n} hold it with other spacing. Copy them as they are:\n${lines(at, at + Math.min(n, 12))}`;
    return `its first ${n === 1 ? "line is" : `${n} lines are`} at line ${at + 1}, and then the file goes on differently:\n${lines(at + n, at + n + 3)}`;
}
