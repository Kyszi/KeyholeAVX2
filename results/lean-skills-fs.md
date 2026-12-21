# Lean skills and file tools (feat/lean-skills-fs)

Measured 2026-12-20 on this PC, no engine running (node only). Commands: a script that imports `app/tools/index.mjs`,
`app/host/skills.mjs` (HEAD's copy for "before"), `app/tools/edit.mjs`, `app/tools/read.mjs`; skills of
`~/code/Agentic-Kyszi` (65 skills, with the person's and plugins').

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
