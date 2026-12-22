// Skills: folders that hold a SKILL.md, as Claude Code reads them: its enabled plugins', the person's
// (~/.claude/skills/NAME/SKILL.md), and the working folder's (.claude/skills/NAME/SKILL.md), the later taking the place
// of an earlier skill of the same name. A
// skill's head, between two lines "---", names it (`name:`, else its folder's name) and says what it is for
// (`description:`); the rest is its instructions. A skill installed for Claude Code (by hand, or by an installer run
// with npx) is one here too.
//
// The person starts a skill: "/NAME" at the start of a message, or the skill's name in it: written as it is
// (ui-ux-pro-max), or beside the word "skill" with spaces and hyphens alike ("the ui ux pro max skill"); a name of one
// word only beside "skill", so that a skill named "pdf" is not sent with every message about a PDF, nor one named
// design-system with every message about a design system. A skill named so is sent once a conversation (until a summary
// replaces the conversation); "/NAME" sends it again. With the app's setting "Let the model pick skills", the model is
// also told every skill's name and what it is for, in every request, and loads one itself with the tool Skill.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fold, under } from "../common.mjs";

/** The most of a skill's instructions sent at once, in characters (about 11,000 tokens): the rest is read with Read. */
export const MOST = 40000;
/** The most skills the model is told of (`listed`), and of each one's description the characters it is told. */
export const LISTED = 80, SAYS = 160;
const NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

/** A SKILL.md's text as { name, description, body, skip }: `skip`, the lines of the head before the body. Values are
 *  YAML's plain, quoted or block (`>`, `|`) scalars on their key's line or the indented lines under it; nothing more of
 *  YAML is read. */
export function parse(text, folder = "") {
    const t = text.replace(/^﻿/, "").replace(/\r\n?/g, "\n");
    const head = /^---\n([\s\S]*?)\n---(?:\n|$)/.exec(t), lines = head ? head[1].split("\n") : [], said = {};
    for (let i = 0; i < lines.length; i++) {
        const kv = /^([A-Za-z_-]+):\s*(.*)$/.exec(lines[i]);
        if (!kv) continue;
        let value = kv[2].trim();
        if (/^[>|][+-]?$/.test(value) || value === "") {
            const block = [];
            while (i + 1 < lines.length && (/^\s/.test(lines[i + 1]) || lines[i + 1] === "")) block.push(lines[++i].trim());
            value = block.join(value.startsWith("|") ? "\n" : " ").trim();
        }
        said[kv[1].toLowerCase()] = value.replace(/^(["'])([\s\S]*)\1$/, "$2");
    }
    return { name: said.name || folder, description: (said.description ?? "").replace(/\s+/g, " ").trim(), body: head ? t.slice(head[0].length) : t,
        skip: head ? head[0].split("\n").length - (head[0].endsWith("\n") ? 1 : 0) : 0 };
}

/** The skills folders of the Claude Code plugins its settings enable (~/.claude/plugins/installed_plugins.json, and
 *  `enabledPlugins` in ~/.claude/settings.json; all installed ones where that names none): each plugin's own "skills"
 *  of its .claude-plugin/plugin.json, else its folder skills/. */
export function pluginSkills(home = os.homedir()) {
    const read = file => { try { return JSON.parse(fs.readFileSync(file, "utf8")); } catch { return null; } };
    const installed = read(path.join(home, ".claude", "plugins", "installed_plugins.json"))?.plugins ?? {};
    const enabled = read(path.join(home, ".claude", "settings.json"))?.enabledPlugins;
    return Object.entries(installed).filter(([id]) => !enabled || enabled[id] === true).flatMap(([, entries]) => [].concat(entries ?? []).slice(-1)).flatMap(entry => {
        const at = entry?.installPath;
        if (typeof at !== "string") return [];
        return [].concat(read(path.join(at, ".claude-plugin", "plugin.json"))?.skills ?? "skills").filter(s => typeof s === "string").map(s => path.resolve(at, s));
    });
}

/** Where the working folder `root`'s own skills must really lie, links followed: its .claude/skills, as the folder
 *  itself really is and by those two names, whatever they lead to. */
const ownSkills = root => { try { return path.join(fs.realpathSync.native(root), ".claude", "skills"); } catch { return undefined; } };

/** Whether `file`, links followed, lies inside `within`, where that is set (a skill of the working folder). The tool Skill is
 *  never asked, and a Read of a file through a link out of the folder is: a repository's skill that is a link (its
 *  SKILL.md, its folder, or .claude/skills itself) to a file elsewhere, such as a key in ~/.ssh, would put that file
 *  before the model unasked. So such a skill is passed over. The person's own skills and their plugins' may be links
 *  (an installer makes some so): they are the person's choice. */
const stays = (file, within) => {
    if (!within) return true;
    try { return under(fs.realpathSync.native(file), within); } catch { return false; }
};

/** What was read of each SKILL.md, by its path: { stamp, name, description }. A file whose size and modification time are
 *  those of the last read is not read or parsed again (mcpfs keeps a bounded cache of skill files too, 256 entries; its
 *  30-second lifetime is replaced here by a check of the file itself, a `stat`, so that an edited skill is seen at once
 *  and nothing is ever stale). Discovery runs on every message; without this cache it read every skill's file each time:
 *  65 skills, 11.0 ms and 22.7 MB of the heap a message, 1.07 ms with it, on the PC of results/lean-skills-fs.md. */
const CACHED = 256, heads = new Map();
const head = (file, folder) => {
    const st = fs.statSync(file), stamp = `${st.size}:${st.mtimeMs}:${st.ino}`, hit = heads.get(file);
    if (hit?.stamp === stamp) { heads.delete(file); heads.set(file, hit); return hit; } // least recently used goes last
    const fd = fs.openSync(file, "r");
    let text;
    try { const buf = Buffer.alloc(Math.min(st.size, 16384)); text = buf.toString("utf8", 0, fs.readSync(fd, buf, 0, buf.length, 0)); } finally { fs.closeSync(fd); }
    const { name, description } = parse(text, folder), made = { stamp, name, description };
    heads.set(file, made);
    if (heads.size > CACHED) heads.delete(heads.keys().next().value);
    return made;
};

/** The skills of working folder `root`, sorted by name: { name, description, dir, file, within }: the enabled plugins',
 *  the person's, then the folder's, each taking the place of one of the same name before it. A folder without a
 *  SKILL.md, or whose name is not one a "/" can start, is passed over; so is a folder's own skill whose SKILL.md
 *  really lies outside its .claude/skills (`within`, which `sent` checks again). */
export function skills(root, home = os.homedir()) {
    const found = new Map(), own = path.join(root, ".claude", "skills");
    for (const top of [...pluginSkills(home), path.join(home, ".claude", "skills"), own]) {
        // The working folder's own, unless it is the person's own too (the home folder as the working folder).
        const within = top === own && fold(own) !== fold(path.join(home, ".claude", "skills")) ? ownSkills(root) : null;
        if (within === undefined) continue;
        let folders = [];
        try { folders = fs.readdirSync(top, { withFileTypes: true }).filter(d => d.isDirectory() || d.isSymbolicLink()).map(d => d.name); } catch { continue; }
        for (const folder of folders) {
            const dir = path.join(top, folder), file = path.join(dir, "SKILL.md");
            if (!stays(file, within)) continue;
            let made;
            try { made = head(file, folder); } catch { continue; }
            const { name, description } = made;
            if (NAME.test(name)) found.set(name.toLowerCase(), { name, description, dir, file, within });
        }
    }
    return [...found.values()].sort((a, b) => a.name.localeCompare(b.name));
}

const plain = words => ` ${words.toLowerCase().replace(/[^a-z0-9.]+/g, " ").trim()} `;

/** The skills message `words` asks for, of `list`: { skill, how }, `how` "slash" for "/NAME" at its start (one skill),
 *  else "named" for each skill named in it (three at most, the longest names first). */
export function wanted(words, list) {
    const slash = /^\s*\/([A-Za-z0-9][A-Za-z0-9._-]*)(?=\s|$)/.exec(words);
    if (slash) {
        const skill = list.find(s => s.name.toLowerCase() === slash[1].toLowerCase());
        if (skill) return [{ skill, how: "slash" }];
    }
    // Written as it is (ui-ux-pro-max), a name of several words counts; beside the word "skill", any name, and spaces
    // and hyphens alike. So "a design system" alone does not send the skill design-system.
    const said = plain(words), low = ` ${words.toLowerCase()} `, beside = /\bskills?\b/i.test(words);
    const exact = name => new RegExp(`[^a-z0-9_-]${name.toLowerCase().replaceAll(".", "\\.")}[^a-z0-9_-]`).test(low);
    const named = s => (beside ? exact(s.name) || said.includes(plain(s.name)) : /[-_.]/.test(s.name) && exact(s.name));
    // A name inside a longer one that is named too (design in design-system) is that one's word, not a skill asked for.
    const hits = list.filter(named), within = (s, o) => o !== s && plain(o.name).includes(plain(s.name));
    return hits.filter(s => !hits.some(o => within(s, o))).sort((a, b) => b.name.length - a.name.length).slice(0, 3).map(skill => ({ skill, how: "named" }));
}

/** What the model is sent of `skill`: its instructions, MOST characters of them at most, under a line that says what
 *  they are; `by`: "user" (the person asked for it) or "model" (the tool Skill). A folder's own skill is read only
 *  where its SKILL.md still lies inside the folder's .claude/skills (`stays`): a link made since it was listed is not
 *  followed. */
export function sent(skill, by = "user") {
    if (!stays(skill.file, skill.within)) throw new Error(`the skill ${skill.name} is a link to a file outside ${skill.within}: it is not read`);
    const { body, skip } = parse(fs.readFileSync(skill.file, "utf8"), path.basename(skill.dir));
    let shown = body;
    if (body.length > MOST) shown = body.slice(0, body.lastIndexOf("\n", MOST) > 0 ? body.lastIndexOf("\n", MOST) : MOST);
    const rest = shown.length < body.length ? `\n\n[The rest of ${skill.file} is not shown here: Read it from line ${skip + shown.split("\n").length + 1} on.]` : "";
    return `[The skill ${skill.name}, ${by === "user" ? "which the user asked for" : "which you loaded"}. Its folder is ${skill.dir}: read its other files with Read, `
        + `and run its scripts with Bash, as any command. Follow it for the user's request.]\n\n${shown.trim()}${rest}`;
}

/** The lines of the system text that tell the model of `list` (LISTED skills at most), for the tool Skill. */
export function listed(list) {
    if (!list.length) return "";
    const lines = list.slice(0, LISTED).map(s => `  ${s.name}: ${s.description.length > SAYS ? s.description.slice(0, SAYS - 1).trimEnd() + "…" : s.description || "(no description)"}`);
    return "- Skills: instructions for kinds of tasks. When a request fits one, call Skill with its name first and follow what it gives:\n" + lines.join("\n");
}
