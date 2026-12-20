// The tool Read: a file's lines, a picture, or a PDF's pages as pictures.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { file } from "../common.mjs";
import { locate } from "./files.mjs";
import { run } from "./run.mjs";

// Of a file a call, at the base: about 4,500 tokens, for an engine that reads a result at about 100 tokens a second
// into a context of 32,768. A faster engine with a longer context gets more a call (`env.scale`, sizes.mjs).
export const LINES = 400, TEXT = 16000;
export const PICTURES = { ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".bmp": "image/bmp" }; // what the engine decodes
const picture = (media_type, bytes) => ({ type: "image", source: { type: "base64", media_type, data: bytes.toString("base64") } });

/** A file's lines from `offset` on, numbered as `cat -n` numbers them, LINES of them or TEXT characters a call at the
 *  base and `env.scale()` times that where the host says so; a picture as a picture; pages of a PDF as pictures. Only a
 *  file that is one (a link to one too): a read of a FIFO, or of a device, waits until something writes to it, perhaps
 *  for good, and it would wait on the host's only thread. On Windows a named pipe (\\.\pipe\NAME) is told from a file
 *  only by its name: one that begins \\.\ or \\?\ is a device's, but for a drive's path (\\?\C:\...). */
export async function read(a, env) {
    const given = file(a), { target } = locate(given);
    const stat = fs.statSync(target, { throwIfNoEntry: false });
    if (!given || !stat) throw new Error(`${given || "no file_path"}: no such file`);
    if (stat.isDirectory()) throw new Error(`${given} is a folder: Glob lists what it holds`);
    if (!stat.isFile() || /^[\\/]{2}[.?][\\/](?![a-z]:[\\/])/i.test(target)) throw new Error(`${given} is not a file but a pipe or a device: it is not read`);
    const kind = path.extname(target).toLowerCase();
    if (PICTURES[kind] || kind === ".pdf") {
        if (!env.sees) throw new Error(`${given} is a ${kind === ".pdf" ? "PDF, which is read as pictures of its pages" : "picture"}, and this model does not see pictures`);
        if (kind === ".pdf") return pdf(given, target, a.pages, env);
        if (stat.size > 8e6) throw new Error(`${given}: a picture of ${stat.size} bytes is too large (8 MB at most)`);
        return { text: `${given}: a picture of ${stat.size} bytes`, pictures: [picture(PICTURES[kind], fs.readFileSync(target))] };
    }
    if (stat.size > 32e6) throw new Error(`${given} holds ${stat.size} bytes, too many to read: Grep finds lines in it`);
    const bytes = fs.readFileSync(target);
    if (bytes.subarray(0, 8192).includes(0)) throw new Error(`${given} is not a text file`);
    const lines = bytes.toString("utf8").split(/\r?\n/);
    if (lines.at(-1) === "") lines.pop();
    const times = env.scale?.() ?? 1, room = Math.round(LINES * times), text = Math.round(TEXT * times);
    const from = Math.max(1, Math.trunc(Number(a.offset) || 1)), most = Math.min(room, Math.max(1, Math.trunc(Number(a.limit) || room)));
    if (from > lines.length) return lines.length ? `[${given} has ${lines.length} lines]` : `[${given} is empty]`;
    let out = "", n = from;
    for (; n <= lines.length && n < from + most && out.length < text; n++) out += `${n}\t${lines[n - 1].length > 2000 ? lines[n - 1].slice(0, 2000) + " [line cut]" : lines[n - 1]}\n`;
    return out + (n <= lines.length ? `[lines ${from} to ${n - 1} of ${lines.length}: offset ${n} gives the next]` : "");
}

/** Up to four pages of a PDF as pictures, through poppler's pdftoppm if the PATH has it. */
async function pdf(given, target, pages, env) {
    const [, a, b] = /^(\d+)(?:\s*-\s*(\d+))?$/.exec(String(pages ?? "1").trim()) ?? [];
    if (!a) throw new Error('pages is a number or a range: "3", "2-5"');
    const first = Math.max(1, +a), last = Math.min(Math.max(first, +(b ?? a)), first + 3);
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-pdf-"));
    try {
        const done = await run("pdftoppm", ["-png", "-r", "100", "-f", String(first), "-l", String(last), target, path.join(folder, "p")], { seconds: 60, signal: env.signal });
        if (done.missing) throw new Error("a PDF is read through poppler's pdftoppm, which this PC does not have: the file cannot be opened");
        const made = fs.readdirSync(folder).sort();
        if (!made.length) throw new Error(`${given}: pages ${first} to ${last} could not be read`);
        return { text: `${given}: ${made.length === 1 ? `page ${first} as a picture` : `pages ${first} to ${first + made.length - 1} as pictures`} (4 a call; "pages" names others)`, pictures: made.map(f => picture("image/png", fs.readFileSync(path.join(folder, f)))) };
    } finally {
        fs.rmSync(folder, { recursive: true, force: true });
    }
}
