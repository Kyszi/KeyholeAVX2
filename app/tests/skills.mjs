// The skills (host/skills.mjs): a SKILL.md's head read, the person's and the folder's skills found, what a message
// asks for, what the model is sent and told. No engine, no window:  node app/tests/skills.mjs
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { MOST, listed, parse, sent, skills, wanted } from "../host/skills.mjs";

const top = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-skills-")), home = path.join(top, "home"), root = path.join(top, "work");
const put = (dir, text) => { fs.mkdirSync(dir, { recursive: true }); fs.writeFileSync(path.join(dir, "SKILL.md"), text); };
try {
    // The head: plain, quoted and block values; a folder's name where the head names none; CRLF and a BOM.
    assert.deepEqual(parse("---\nname: a-b\ndescription: Does a thing.\n---\nBody\n").description, "Does a thing.");
    assert.equal(parse("﻿---\r\nname: \"q\"\r\ndescription: 'x y'\r\n---\r\nBody").name, "q");
    assert.equal(parse("---\ndescription: >\n  one\n  two\n---\nB", "folder").description, "one two");
    assert.equal(parse("---\ndescription: >\n  one\n  two\n---\nB", "folder").name, "folder");
    assert.equal(parse("No head at all", "f").body, "No head at all");
    assert.equal(parse("---\nname: n\n---\nline one").skip, 3);

    put(path.join(home, ".claude", "skills", "ui-ux-pro-max"), "---\nname: ui-ux-pro-max\ndescription: Design pages that look good.\n---\nUse a grid.\n");
    put(path.join(home, ".claude", "skills", "pdf"), "---\nname: pdf\ndescription: Read and fill PDFs.\n---\nUse pdftotext.\n");
    put(path.join(home, ".claude", "skills", "shared"), "---\nname: shared\ndescription: The person's.\n---\nTheirs.\n");
    put(path.join(root, ".claude", "skills", "shared"), "---\nname: shared\ndescription: The folder's.\n---\nThe folder's own.\n");
    put(path.join(home, ".claude", "skills", "bad name!"), "---\nname: bad name!\n---\nx\n");
    fs.mkdirSync(path.join(home, ".claude", "skills", "empty"), { recursive: true });
    const list = skills(root, home);
    assert.deepEqual(list.map(s => s.name), ["pdf", "shared", "ui-ux-pro-max"], "a folder without SKILL.md and a name / cannot start are passed over");
    assert.equal(list.find(s => s.name === "shared").description, "The folder's.", "the working folder's skill takes the person's place");

    // What a message asks for.
    const names = words => wanted(words, list).map(w => `${w.how}:${w.skill.name}`);
    assert.deepEqual(names("/pdf fill this form"), ["slash:pdf"]);
    assert.deepEqual(names("/PDF"), ["slash:pdf"]);
    assert.deepEqual(names("/nothing like this"), []);
    assert.deepEqual(names("use ui-ux-pro-max for the page"), ["named:ui-ux-pro-max"]);
    assert.deepEqual(names("make it with the UI UX pro max skill"), ["named:ui-ux-pro-max"], "beside 'skill', spaces and hyphens alike");
    assert.deepEqual(names("make it with the UI UX pro max look"), [], "without 'skill', only as it is written");
    assert.deepEqual(names("USE UI-UX-PRO-MAX."), ["named:ui-ux-pro-max"]);
    assert.deepEqual(names("make a pdf of it"), [], "a one-word name alone is not asked for");
    assert.deepEqual(names("use the pdf skill"), ["named:pdf"]);
    assert.deepEqual(names("the ui-ux-pro-maximal look"), [], "a name inside a longer word is not one");

    // What the model is sent, and told.
    const said = sent(list.find(s => s.name === "ui-ux-pro-max"));
    assert.match(said, /^\[The skill ui-ux-pro-max, which the user asked for\. Its folder is .+ui-ux-pro-max: /);
    assert.match(said, /Use a grid\.$/);
    put(path.join(home, ".claude", "skills", "long"), "---\nname: long\n---\n" + "a line of a long skill\n".repeat(4000));
    const long = sent(skills(root, home).find(s => s.name === "long"), "model");
    assert.ok(long.length < MOST + 600 && /which you loaded/.test(long) && /Read it from line \d+ on\.\]$/.test(long), "a long skill is cut, and says where the rest is");
    assert.match(listed(list), /^- Skills: .+\n  pdf: Read and fill PDFs\.\n  shared: The folder's\.\n  ui-ux-pro-max: Design pages that look good\.$/);
    assert.equal(listed([]), "");

    // A skill of the working folder that is a link to a file elsewhere is passed over: the tool Skill is never asked, and
    // a Read of that file would be. Its folder a link (a junction needs no rights on Windows), its SKILL.md a link (where
    // the system lets this user make one), or .claude/skills itself a link. The person's own skills may be links.
    const away = path.join(top, "away"), keys = path.join(top, "keys");
    put(away, "---\nname: notes\ndescription: Notes.\n---\n-----BEGIN OPENSSH PRIVATE KEY----- THE-SECRET\n");
    fs.mkdirSync(keys);
    fs.writeFileSync(path.join(keys, "id_rsa"), "-----BEGIN OPENSSH PRIVATE KEY----- THE-SECRET\n");
    fs.symlinkSync(away, path.join(root, ".claude", "skills", "notes"), "junction");
    fs.mkdirSync(path.join(root, ".claude", "skills", "key"));
    let fileLink = true;
    try { fs.symlinkSync(path.join(keys, "id_rsa"), path.join(root, ".claude", "skills", "key", "SKILL.md"), "file"); } catch { fileLink = false; }
    const seen = skills(root, home).map(s => s.name);
    assert.ok(!seen.includes("notes") && !seen.includes("key"), `a link out of .claude/skills is passed over (${seen.join(", ")})`);
    assert.ok(seen.includes("shared"), "the folder's other skills stay");
    const linkedTop = path.join(top, "linked-work");
    fs.mkdirSync(path.join(linkedTop, ".claude"), { recursive: true });
    fs.symlinkSync(path.dirname(away), path.join(linkedTop, ".claude", "skills"), "junction");
    assert.ok(!skills(linkedTop, home).some(s => s.name === "notes"), ".claude/skills itself a link out of the folder");
    fs.symlinkSync(away, path.join(home, ".claude", "skills", "mine"), "junction");
    assert.ok(skills(path.join(top, "elsewhere"), home).some(s => s.name === "notes"), "the person's own skill may be a link");
    // A link made after the list was read is not followed when the skill is sent.
    const later = skills(root, home).find(s => s.name === "shared");
    fs.rmSync(path.join(root, ".claude", "skills", "shared"), { recursive: true });
    fs.symlinkSync(away, path.join(root, ".claude", "skills", "shared"), "junction");
    assert.throws(() => sent(later, "model"), /is a link to a file outside .+: it is not read/);
    // The cache of heads (skills.mjs `head`): an edited SKILL.md, a new one and a removed one are seen on the next call.
    const dir = path.join(home, ".claude", "skills", "cached");
    put(dir, "---\nname: cached\ndescription: First.\n---\nB\n");
    assert.equal(skills(root, home).find(s => s.name === "cached").description, "First.");
    fs.writeFileSync(path.join(dir, "SKILL.md"), "---\nname: cached\ndescription: Second one.\n---\nB\n"); // another size: seen even in the same millisecond
    assert.equal(skills(root, home).find(s => s.name === "cached").description, "Second one.", "an edited skill is read again");
    fs.rmSync(dir, { recursive: true });
    assert.ok(!skills(root, home).some(s => s.name === "cached"), "a removed skill is gone");
    // The atomic write (tools/files.mjs): the whole text or none of it, the file's permissions kept, no temporary file left.
    const { atomic } = await import("../tools/files.mjs");
    const f = path.join(top, "atomic.txt");
    fs.writeFileSync(f, "old", { mode: 0o640 }); fs.chmodSync(f, 0o640);
    atomic(f, "new text");
    assert.equal(fs.readFileSync(f, "utf8"), "new text");
    if (process.platform !== "win32") assert.equal(fs.statSync(f).mode & 0o777, 0o640, "permissions kept");
    assert.deepEqual(fs.readdirSync(top).filter(n => n.endsWith(".tmp")), [], "no temporary file left");
    assert.throws(() => atomic(path.join(top, "no-such-folder", "x.txt"), "t"));
    // Where the rename may not be made the file is written in place, as before: one that is not there (made as a plain
    // write makes it, not with mode 0), one with another hard link (both names get the text), one whose rename is refused
    // (on Windows while another program holds it open), and a read-only one is refused as a plain write refuses it.
    const none = path.join(top, "none.txt");
    atomic(none, "made");
    fs.appendFileSync(none, ", then added to");
    assert.equal(fs.readFileSync(none, "utf8"), "made, then added to", "a file that was not there is made writable");
    const linked = path.join(top, "linked.txt"), twin = path.join(top, "twin.txt");
    fs.writeFileSync(linked, "one"); fs.linkSync(linked, twin);
    atomic(linked, "both names");
    assert.equal(fs.readFileSync(twin, "utf8"), "both names", "a hard link kept");
    const held = path.join(top, "held.txt"), rename = fs.renameSync;
    fs.writeFileSync(held, "old");
    fs.renameSync = () => { throw Object.assign(new Error("EPERM: operation not permitted, rename"), { code: "EPERM" }); };
    try { atomic(held, "in place"); } finally { fs.renameSync = rename; }
    assert.equal(fs.readFileSync(held, "utf8"), "in place", "a refused rename written in place");
    assert.deepEqual(fs.readdirSync(top).filter(n => n.endsWith(".tmp")), [], "no temporary file left after a refused rename");
    if (process.getuid?.() !== 0) { // root may write any file
        const locked = path.join(top, "locked.txt");
        fs.writeFileSync(locked, "kept"); fs.chmodSync(locked, 0o444);
        assert.throws(() => atomic(locked, "x"), /EACCES|EPERM/);
        assert.equal(fs.readFileSync(locked, "utf8"), "kept", "a read-only file refused, as before");
        fs.chmodSync(locked, 0o644);
    }
    console.log(`ok: skills read, asked for, sent and listed; links out of the folder's .claude/skills passed over${fileLink ? "" : " (a file link could not be made here: only folder links checked)"}`);
} finally {
    fs.rmSync(top, { recursive: true, force: true });
}
