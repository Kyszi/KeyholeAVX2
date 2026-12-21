# Lean skills and file tools

Measured 2026-12-20 on a PC other than the other records' (`results/rig.json`): Kubuntu 26.04.1, a Ryzen 9 5950X, an
RX 9070 XT of 16 GB and 32 GB of DDR4, with no engine running (Node only). Commands: a script that imports
`app/tools/index.mjs`, `app/host/skills.mjs` (the copy before the change for "before"), `app/tools/edit.mjs` and
`app/tools/read.mjs`, on a working folder with 65 skills (its own, the person's and the plugins'). That script is not in
the tree; the same comparison on the other records' PC, with its script, is in the last section.

References read: portertech/filesystem-mcp-server (atomic temp+rename writes, symlink checks, line ranges),
openai/mcpfs (bounded skill cache: 256 entries, 16 MiB), earendil-works/pi (core tools read/write/edit/bash).

## Adopted

| | before | after |
|---|---|---|
| skill discovery, warm, per message | 11.0 ms, +22.7 MB heap | 1.07 ms, +12.2 MB heap (10x faster) |
| skill discovery, first call | 16.5 ms | 10.0 ms |
| Edit of a unique line, 2000-line file | 2.2 ms | 21.9 ms (temp file + fsync + rename) |

* `skills.mjs` `head`: a SKILL.md is re-read only where its size, mtime or inode changed (a `stat` per skill); 256 entries,
  least recently used out. mcpfs's 30-second lifetime is not taken: it would show an edited skill late.
* `files.mjs` `atomic`: Edit and Write's "replace" write a temp file beside the target and rename it over, keeping
  permissions, so a crash or a reader never sees half a file. The 20 ms is the fsync, small against a reply at 30 tokens a second.

## Not adopted

* **A smaller default tool set (pi).** All 13 tools declared are 5,071 characters, about 1,400 tokens (4% of the 32,768
  context); Show, Look and Skill are already offered only when on. Read, Write, Edit, Bash, Glob and Grep alone would
  save about 680 tokens, but the tools' names and parameters are the ones this model called without mistakes
  (`results/client.md`), and success with fewer could not be measured without the engine (not run: it was in use). No change.
* **Line-range Read.** Read already takes `offset`/`limit` and gives at most 400 lines: lines 4000-4019 of a
  5,000-line file are about 93 tokens, the whole file about 12,200.

## On the other records' PC, and where the file is written in place (2026-12-21)

Windows 11 on the PC of `results/rig.json`, no engine running. This repository's folder, with the person's skills and
those of the plugins Claude Code's settings enable: 23 skills. From the repository's root, `node lean.mjs OLD` twice,
where OLD is 0.1.22's skills.mjs (`git show v0.1.22:app/host/skills.mjs`) saved outside the tree with its import of
`../common.mjs` pointed at this tree's:

| | 0.1.22 | now |
|---|---|---|
| a message's look at the skills, the median of 50 calls after a first | 12.48 and 11.97 ms | 5.93 and 5.66 ms |
| an edit of one line of a 2,000-line file in the system's temporary folder, medians of 50 | 0.18 and 0.18 ms (in place) | 2.99 and 2.99 ms (written whole) |

The 6 ms left of a look are the rest of it: the folders listed and the plugins' settings read.

```js
// lean.mjs
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
const time = (n, f) => { const t = []; for (let i = 0; i < n; i++) { const s = process.hrtime.bigint(); f(i); t.push(Number(process.hrtime.bigint() - s) / 1e6); } return t.sort((a, b) => a - b)[n >> 1]; };
const here = process.cwd(), from = file => import(pathToFileURL(path.resolve(file)).href);
for (const [name, file] of [["0.1.22", process.argv[2]], ["now", "app/host/skills.mjs"]]) {
    const { skills } = await from(file);
    skills(here);
    console.log(`${name}: ${skills(here).length} skills, ${time(50, () => skills(here)).toFixed(2)} ms a look`);
}
const { atomic } = await from("app/tools/files.mjs");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-edit-")), f = path.join(dir, "a.txt");
const texts = [0, 1].map(k => Array.from({ length: 2000 }, (_, l) => `line ${l}${l === 1000 ? ` changed ${k}` : ""}`).join("\n"));
fs.writeFileSync(f, texts[0]);
console.log(`an edit: in place ${time(50, i => fs.writeFileSync(f, texts[i & 1])).toFixed(2)} ms, whole ${time(50, i => atomic(f, texts[i & 1])).toFixed(2)} ms`);
fs.rmSync(dir, { recursive: true });
```

Where the rename may not be made, `atomic` writes the file in place, as a plain write did (`node app/tests/skills.mjs`
checks each case):

* **A file another program holds open.** On Windows, with the file opened by PowerShell's
  `[System.IO.File]::Open(PATH, 'Open', 'Read', 'ReadWrite')`, which shares reading and writing but not deleting (as C's
  and Python's `open()` hold files there), the rename was refused with EPERM where `fs.writeFileSync` wrote the file.
  The file is now written in place, and no temporary file is left. The other codes taken so are EACCES (a folder that
  takes no new file) and EBUSY.
* **A file that is not there.** The first version made it with mode 0 (`undefined & 0o7777` is 0): read-only on
  Windows, where the next write was refused with EPERM. Only a file deleted between the tool's check and the write met
  it. It is now made as a plain write makes it.
* **A read-only file.** Refused, as a plain write refuses it; on Linux the rename would have replaced it.
* **A file with another hard link.** Written in place, so that both names keep the text.
