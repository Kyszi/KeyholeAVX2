# Security

Keyhole runs a model on your own PC and gives it to Claude Code, which can run commands and change
files. This page says what listens where, what the engine never does, and what the tools around it
can do and how they ask.

## What listens where

- **`engine serve` listens on 127.0.0.1 only**, port 8080 unless `--port` says another, unless you let
  the network's other devices in (next but one; `engine/src/cli/serve.rs`, where the listener is bound;
  `engine/src/server.rs`). Nothing outside the PC can reach it then unless you forward the port yourself.
- **On the PC itself it has no authentication.** Any API key is accepted, and any program running on the same
  PC can send it requests. A request's body may be at most 512 MB (`engine/src/server/http.rs`, `MAX_BODY`).
- **Other devices need a key**, and reach it only where you turned that on: the app's setting "Other
  devices on the network", `keyhole-cli serve --lan`, or `KEYHOLE_LAN_KEY`. The app's setting lets them
  in on the addresses of a home or office network alone, as they change, not on a VPN's or a virtual
  machine's (`app/engine/lan.mjs`; a connection to another address of the PC is closed unread,
  `engine/src/server/door.rs`); `keyhole-cli serve --lan` and `KEYHOLE_LAN_KEY` alone let them in on every
  address of the PC, unless `KEYHOLE_LAN_AT` names some. A request that does not come from the PC itself gets 401 unless it
  carries the key (`engine/src/server/http.rs`, `refused`); its body is read and dropped, not held. The
  app and `keyhole-cli` make the key from 24 random bytes and keep it in the app's settings file, in
  plain text; the engine takes none shorter than 16 characters, and its log never holds it. The
  connection is plain HTTP: whoever can read the network's traffic can read the key and the
  conversations. A key lets a device use the model, as any program on the PC can; the server runs no
  tools and reads no files for it.
- **It refuses web pages.** A page open in a browser on the same PC can send to 127.0.0.1 too.
  Before this was closed, such a page could make the model write (it could not read the reply, but
  it took the model and the kept context from the program using them), and under a name made to
  point at this PC (DNS rebinding) it could read replies as well. Now a request with an `Origin`
  header, or with a `Host` that is not 127.0.0.1, localhost or [::1], gets 403; a request with no
  `Host` header at all is answered. The refusal of a page's request rests on the
  rule that a browser adds `Origin` to a request it sends to another site, which `docs/prior-art.md`
  ("A server on 127.0.0.1 that a web page must not reach") gives as remembered, not read; the
  refusal under rebinding does not rest on it. The server sends no CORS headers, so a client that
  runs inside a browser page cannot use it (`engine/src/server/http.rs`, `foreign`; `results/client.md`,
  "A web page cannot reach the server"). It was not tested with a real browser.
- **`code.sh` checks the port first**: if something already answers there, it stops instead of
  giving Claude Code to that other server.
- **Claude Code is pointed at the engine** (`ANTHROPIC_BASE_URL=http://127.0.0.1:8080`,
  `ANTHROPIC_API_KEY=local`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, in `code.sh`). What
  Claude Code asks or does on its first start on a PC (signing in, accepting the key, trusting the
  folder) was not recorded (`docs/setup.md`, "Not recorded").

## What the engine never does

- **It runs no tools.** The model's tool calls are sent back to the client as calls; the client
  decides whether to run them (`engine/src/server.rs`). A call written without its wrapper counts only
  where the turn ends after it, so an example of the format or a line that begins like a call in the
  middle of an answer is not sent as one; and a call whose value may have been cut short at a closer it quoted goes out with arguments that are not JSON, so that no
  client runs it (`engine/src/qwen/reader.rs` and `engine/src/qwen/markup.rs`; `results/client.md`,
  "Calls the model writes in other shapes").
- **Serving, it reads no files but the model's own**: the model's files, the warm-up file, the vision
  file, in `qwen-lean` the 4-bit copies, and in `qwen-fixed8` the file of the 8-bit file's
  always-used tensors. It also looks for the file that `KEYHOLE_STOP` names, which asks it to stop. A
  picture in a request is decoded in memory from the request's bytes by Windows' imaging component (WIC),
  and only where its first bytes are those of a PNG, JPEG, GIF, WebP, BMP or TIFF file: a request's bytes
  reach no decoder of another format that a program installed. (Its other commands, such as
  `run`, `verify` and `back`, also read the prompt and check files they are given.)
- **It opens no network connection.** It only listens.
- **It writes no files unless told to.** Its log goes to standard error: `code.sh` puts it in
  `results/cache/code.log`, while `serve.sh`, `chat.sh` and `keyhole-cli` print it in the terminal. Files are written
  only where a flag, an argument or an environment variable names one: `--save`, `--record`,
  `--learn`, `--learn-written`, `KEYHOLE_TRACE`, `KEYHOLE_SSD_LOG`, `KEYHOLE_SCORES`, and the output
  files that the commands `answer`, `mtp` and `vision` are given.
- **The log holds counts and seconds, never what was said**, unless `KEYHOLE_TEXT` is set, which
  writes the words where a prompt leaves the context. The launchers do not set it. A refused
  request's line is its kind and its counts, never the message, which may quote the request.

## What the tools for Claude Code can do

Claude Code runs every tool itself. Whether and how it asks before a tool runs is Claude Code's own
behaviour, and its permission prompts were not tested with the engine (`results/client.md`, "Web
search and fetch" and "A tool that writes a file", their "Not tested").

- **Skipping permission prompts**: `--dangerously-skip-permissions` given to `code.sh` goes on to
  Claude Code, and the model then runs commands and changes files without asking. Nothing gives it
  unless you do.
- **Bash, Edit and Read** are Claude Code's own tools: a shell command, an edit, a read, with your
  user's rights on the PC.
- **`mcp__files__write`** (`app/claude/tools-server.mjs files`) writes a text file only inside the folder Claude
  Code works in: no path out of it, none through a link that leads out of it, nothing in `.git` or
  `.claude` by any of their names (Windows' short names `GIT~1` and `CLAUDE~1`, a stream such as
  `.git::$INDEX_ALLOCATION`, a junction that leads there). Creating never overwrites a file from before the session (a file that the tool itself
  wrote in this session is written anew), and a replace that would drop more than half of a file is
  refused and asked about. The content of a refused call is kept for a file of its name alone.
- **`mcp__web__search`** sends the query to DuckDuckGo's HTML page and returns 8 results.
- **`mcp__web__fetch`** fetches a page by `http` or `https` and returns it as text, 6,000 characters
  a call, marked as untrusted. It fetches nothing on this PC or its network: not an address written
  as such, not a name that resolves to one (loopback, private, link-local, shared, "this network"),
  and not by a redirect, whose every target is checked the same way (`app/claude/tools-server.mjs`, `check`). A
  name could answer with another address between the check and the request; the file says so.
- **Risk: a web page is untrusted text.** It may hold sentences written to steer the model. With
  permission prompts skipped, the model could read a file and send its content out in a URL without
  being asked (`results/client.md`, "Web search and fetch"). Keep the prompts on when the model
  reads the web, or remove the `web` server from `code-mcp.json`.
- **The status line**: `code.sh` gives Claude Code the `statusLine` of your
  `~/.claude/settings.json`, if it has one; that is your own script, run by Claude Code.
- **MCP servers of your own** (`KEYHOLE_MCP=NAME,NAME`, which the app sets from its setting): `code.sh`
  adds `node app/mcp.mjs serve NAME` for each, a client of the server NAME of `~/.claude.json` or of
  the app's own list, started with that entry's command, arguments and variables, or reached at its
  address with its headers. Their tools do whatever those servers do. Claude Code asks by its own
  rules; allowing `call_tool` of a large server for the session allows every tool behind it.

## The chat window

Keyhole's own chat window is a page (`app/web`) in a window of its own and a host, `app/host`;
`docs/app.md` is its guide. The page holds no code but this repository's. The host holds the
conversation, sends it to the engine's Messages API, and runs the model's tool calls itself in the
folder it is started in. What follows is that file's own rules (its header, and the function
`decide`):

- **It answers nobody but its own page.** It listens on 127.0.0.1 only, on a port the system picks.
  Every request must name that address as its `Host`, and, if it says where it comes from (`Origin`,
  `Sec-Fetch-Site`), come from the page itself; no answer carries a header that would let another
  site's page read it. Every call that does or tells anything needs a token of 32 random bytes made
  at each start, sent as a header. The window's page asks for it and is given it once; whoever asks
  after that is refused, so the token stands in no address and on no command line, where a command
  could read it from the list of processes. By its content security policy, the page runs scripts and
  styles from the host alone and connects to nothing else; in a frame it shows the preview's own server
  (whose pictures it also shows) and, for a project's own server, `http://localhost`.
- **What the model may do, and what you are asked first:**
  - reading (Read, Glob, Grep) inside the working folder is free; outside it, or through a link that
    leads out, it is asked with the whole path and where a link on the way leads, and an answer for the
    session allows that folder, which its button names whole; no such answer is offered where the folder,
    by its name or where a link leads, is a wide one (below: your home folder or one that holds it, a
    drive, Windows' and programs' folders, where programs keep their settings), so that one click cannot
    free the home folder, `~/.ssh` with it;
  - a skill (`.claude/skills/NAME/SKILL.md`) is sent to the model without a question: by `/NAME`, by its
    name in a message, or by the tool Skill. One of the working folder is read only where its `SKILL.md`,
    links followed, lies inside that folder's `.claude/skills`; one that leads elsewhere is passed over,
    so a repository cannot have a file outside it read unasked through a skill. Your own skills
    (`~/.claude/skills`) and your Claude Code plugins' may be links;
  - writing (Write, Edit) inside the folder is asked once a session; outside it, through a link out,
    or in `.git` or `.claude` by any of their names, never, whatever was allowed;
  - every shell command is shown and asked; an answer for the session allows that exact text; a
    project's dev server started from the preview pane is shown and asked too, with every script of
    its package that the start runs, and runs only while the package says what was shown;
  - every call of a tool of an MCP server switched on in the settings is shown (the server, the
    tool, the arguments) and asked; an answer for the session allows that exact call, one "in this
    chat" that tool with any arguments in that conversation, one "always" that tool until its
    server's row in the settings asks again; none allows another tool of the server, a tool reached
    through the search across servers being asked by its own name; the search of their tools and
    their descriptions call nothing and are free. A key of a server (the value of a variable or a
    header) goes to that server alone: the page, the host's log and the model never see it, and a
    web server's redirect to another origin is not followed;
  - a fetch from the web is asked once a site; no address of this PC or its network is fetched,
    written as such or by a name that leads there, and no site on the port of the engine, the host
    or the preview; a web search is free;
  - a page in the preview pane (one the model wrote and shows, or a reply's code block) runs in a
    sandboxed frame from a server of its own and, while the pane's switch **Network** is off, as it
    is at each start, is kept to that server by a content security policy and two of the window's
    switches; turned on, for the session, such a page may send what it read of the folder to any
    site; `docs/app.md` ("Files beside the chat") says what still leaves with it off: names looked
    up and connections opened without a request, WebRTC over TCP, and addresses at `localhost`;
  - a look at a page (the tool Look, a picture of the page for the model) is free for a page of the
    working folder and of the folder's own server; another server of this PC is asked about by its
    port; the web and the app's own ports are never looked at. The page is loaded in a browser of the
    host's own without a window, driven over a pipe (it opens no debugging port), each page in a
    context of its own; a page of the folder comes from the preview's server, sandboxed as in the
    pane, and while **Network** is off the browser's requests beyond this PC go to a proxy that is
    not there; a page that has gone to another address is not shown to the model;
  - in a folder that is your home folder, holds it, is a whole drive, belongs to Windows or to
    installed programs, holds Keyhole itself, or is where programs keep their settings or holds such a
    folder (`%APPDATA%`, `%LOCALAPPDATA%` but its folder of temporary files, Keyhole's own folder of
    them; `~/.config` and `~/.local/share` on Linux), every read and every write is asked, one at a time:
    a file there can run later, or be a setting a program obeys at its next start (Keyhole's
    `settings.json` says whether you are asked);
  - the page has a switch that stops all asking.
- **`git` in a work folder inside Keyhole's own folder** finds no repository unless that folder has
  one of its own: the host sets `GIT_CEILING_DIRECTORIES` to Keyhole's folder for the commands it
  runs, and `code.sh` sets it for Claude Code, so a model's `git` there cannot add to, commit to or
  reset Keyhole's repository (`node app/tests/host.mjs` proves it on a scratch repository).
- **Its log** to the terminal is counts and seconds, never what was said, a command or a path of
  your work. The line of a failed update, or of a model file made on this PC that failed, carries
  the error's own words, which may name a file of Keyhole's folder or of the temporary folder.
  Conversations are kept as files under `%LOCALAPPDATA%\Keyhole\chats`, written by the host alone.
- **The Keyhole app** (`node app/main.mjs --app`, `Keyhole.cmd`): starting, stopping and
  restarting the engine, choosing a folder, changing a setting and opening Claude Code are calls
  like any other, and need the token. A value is checked by its setting's rule
  (`app/settings.mjs`) and refused otherwise; it reaches the launch scripts as one argument or
  one variable of a process started with a list of arguments and no shell around it. Further
  switches are only `KEYHOLE_` variables from a list the scripts and the engine know, with values
  of letters, digits and `. _ : / \ -`: nothing of the system's (`PATH`, `NODE_OPTIONS`, a loader's
  variables). Claude Code's terminal is opened through `cmd`'s `start`; its command line holds
  only Git's bash and `code.sh` by their paths (refused if they hold a character `cmd` would read)
  and the effort's word, and the working folder is the process's, not text on the line
  (`node app/tests/app.mjs` checks each refusal).

## Downloads

The engine downloads nothing. The model files are downloaded by the app or `keyhole-cli` (below), or by hand as
`docs/setup.md` says for Qwen3.8-Flash-Next and `results/models.md` for the others; poppler (only
for PDFs) as `docs/setup.md` says, with a SHA-256 to check there; llama.cpp (only to compare
against) as `docs/benchmarks.md` says, with its zips' SHA-256 in `results/archive/baselines.md`.
`qwen-fixed8`'s file of 0.38 GB is fetched, when you run it, by `lab/qfixed8.py --fetch` from the
model's repository at the revision of `docs/setup.md`: range requests that send the file's address
and the ranges and nothing else, a reply that is not the range asked for stops it, and so does a
result without the SHA-256 that `docs/setup.md`, step 6, gives.

The app's own requests:

- **Model files** (`app/models/download.mjs`), only when you click **Download**, or **Update** on a
  file that has a newer release, or ask `keyhole-cli pull` for one: each shard from its model's repository on Hugging Face at the
  revision the app pins (`app/models/catalog.mjs`), checked against the SHA-256 that the catalog
  gives for it before it takes its name; a shard that differs is deleted. The SHA-256 are in
  Keyhole's own code, so a file changed on Hugging Face is refused (`docs/app.md`, "Models").
- **The check for a newer release** (`app/host/updates.mjs`): while the setting **Check for updates**
  is on, which it is unless you turn it off, the host asks GitHub's API once a launch for the latest
  release of `iTroy0/Keyhole`, on Linux for its ten newest. The request is the address and the headers `User-Agent: Keyhole` and
  `Accept: application/vnd.github+json`. A release's notes are shown as text, and only addresses
  under the repository's own releases are kept.
- **The update in one click** (`app/host/update-install.mjs`), in a release's folder only, when you
  click **Update**. What it trusts is GitHub's answer over HTTPS: the zip's (on Linux the `.tar.gz`'s) address, its size and its
  SHA-256 all come from that one answer (the SHA-256 is the digest GitHub reckons for the file that
  was uploaded). The check of the size and the SHA-256 catches a download cut short or damaged, and
  bytes other than the ones GitHub recorded. It does not catch a zip replaced on GitHub by someone
  who can publish this repository's releases (a stolen token, a taken account), nor the answer of a
  proxy whose certificate this PC trusts: GitHub, or the proxy, would give the SHA-256 of that zip.
  Nothing is signed. This is the same trust as downloading the zip from the releases page by hand,
  and after **Restart to update** the new `Keyhole.exe` and the host's scripts from that zip run
  with your rights. A zip without a SHA-256 on GitHub is not installed, and one with a name outside
  its one top folder is not unpacked. With **Check for updates** off, nothing is asked or
  downloaded.

## Reporting a problem

Only the latest release is supported (`app/version.mjs` names the version of a copy): a fix comes in a new
release. Please report a security problem through GitHub's private vulnerability reporting on this
repository (its Security tab), not in a public issue, with what you saw and how to repeat it.
