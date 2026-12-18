#!/usr/bin/env bash
# For the user: a client on the engine. Starts `engine serve` (holding the rig, as serve.sh does), then
# Claude Code in the directory this was called from, or, with KEYHOLE_CLIENT=chat, Keyhole's own chat
# window there (app/main.mjs), and stops the server when that client ends.
#
#   bash code.sh [WORD] [arguments of claude: -p "question", --continue, --tools "Read" ...]
#   KEYHOLE_CLIENT=chat bash code.sh [WORD] [--effort low|medium|high|xhigh|max]
#   KEYHOLE_CLIENT=none bash code.sh [WORD] [flags of engine serve]     the Keyhole app's engine: no client
#
# With KEYHOLE_CLIENT=none (the app, app/app.mjs, which is the client itself) what follows the word are flags
# for the engine, after the mode's own; the script's first line on standard output is "shell PID" (this shell,
# for a stop while it waits for the rig), and "engine WINPID" once the engine runs. The engine runs while
# standard input stays open: its end (the app's Stop, or the app gone) stops the engine, and the rig is free.
#
# The words are chat.sh's, every one of them (`bash chat.sh models` lists them); no word is qwen. The Keyhole
# app runs this for its "Open in Claude Code" (KEYHOLE_SERVED=1, below).
#
# Claude Code starts with --bare: no hooks, plugins, memory or long system prompt, so a session starts
# at about 1,300 tokens, which the engine's context holds. It is not told the context: told a window, it
# keeps 33,000 tokens of it back (20,000 for the summary's reply, 13,000 as a margin) and below that
# refuses to send anything. It compacts when the engine says a conversation no longer fits, and
# CLAUDE_CODE_MAX_OUTPUT_TOKENS is the room it asks the engine to leave for a reply (results/client.md,
# "How small a window"). The server's log goes to results/cache/code.log. The engine leaves 0.6 GB of the GPU's
# memory free for other programs unless KEYHOLE_SPARE_GB says otherwise (chat.sh says why and what it costs).
#
# What --bare leaves and what is added back (measured, results/client.md "Tuned for a local model"):
# three tools, Bash, Edit and Read (867 tokens; other tool names are ignored under --bare); no MCP server
# but those named in code-mcp.json beside this script and those KEYHOLE_MCP names (below), if it is set
# (code-mcp.json as shipped: app/claude/tools-server.mjs twice, for web search
# and fetch and for writing a file, 3 tools; each server costs its tools' descriptions in every session:
# a third-party MCP server of 5 tools was about 880 tokens); and the user's status line, if their
# ~/.claude/settings.json has one, which costs the model nothing.
#
# The chat window needs none of that: its host holds the conversation, has its own tools, and compacts
# by itself (docs/app.md). It opens at once and shows the model loading.
#
# Inside a rig job (it holds the rig without a limit otherwise), its second half:
#
#   KEYHOLE_CLAUDE_IN=DIR bash code.sh MODEL.gguf WARM.bin [flags of engine serve] -- [arguments of claude]
set -u
port=${KEYHOLE_PORT:-8080} # the engine's port: 8080, or what the app's setting names
ctx=16384 # the engine's context unless its flags name one (every word of chat.sh names one)
effort=
# The second half's model. At Claude Code's own effort Qwen3.8-Flash-Next thinks five times as long for the
# same answer (results/client.md), so it is told one: medium unless told otherwise (the effort is the template's
# instruction alone, with no cap of its own; it was low until a real session where low's cap of then, 1,024
# tokens, closed the thinking of 16 of 57 replies and the calls after such a close failed twice as often). Its
# context is the one chat.sh names (--ctx: 32768, or KEYHOLE_CTX, which the app sets; a position costs it 49 KB
# of VRAM). Qwen4-35B-A3B (the words qwen4-35b and qwen4-35b-exact) is told the same: its template's own efforts
# are xhigh, high and low, and medium is its high (docs/qwen4-35b.md, "The chat format"); how long it thinks under
# Claude Code was not measured.
case "${1:-}" in *Qwen3.8-Flash-Next* | *Qwen4-35B-A3B*) effort="--effort medium" ;; esac
# KEYHOLE_SERVED=1: Claude Code on an engine that runs already (the Keyhole app's, on KEYHOLE_PORT), in the folder
# this is called from: no rig is taken and no server started, and what follows are Claude Code's arguments. The
# context is the engine's own, as /v1/models says it. The app opens it in a terminal of its own, which stays open
# on an error until a key is pressed.
served=${KEYHOLE_SERVED:-}
[ -n "$served" ] && KEYHOLE_CLAUDE_IN=${KEYHOLE_CLAUDE_IN:-$PWD}
if [ -z "${KEYHOLE_CLAUDE_IN:-}" ]; then
    # First half: chat.sh takes the rig and picks the model, then runs this again as its "engine".
    rig=
    if bash "$(dirname "$0")/chat.sh" models | cut -f 1 | grep -qx -- "${1:-}"; then rig=$1; shift; fi # a word chat.sh knows
    if [ "${KEYHOLE_CLIENT:-}" = none ]; then
        echo "shell $$"
        KEYHOLE_CLAUDE_IN=$PWD KEYHOLE_ENGINE=bash KEYHOLE_COMMAND=code.sh exec bash "$(dirname "$0")/chat.sh" $rig "$@" --
    fi
    KEYHOLE_CLAUDE_IN=$PWD KEYHOLE_ENGINE=bash KEYHOLE_COMMAND=code.sh exec bash "$(dirname "$0")/chat.sh" $rig -- "$@"
fi

# Second half: the server, then the client.
cd "$(dirname "$0")" || exit 1
mcp=$PWD/code-mcp.json
# Node.js for the tools' servers and the lines below: the one the app runs on (KEYHOLE_NODE, which the release carries in
# runtime/), else the PATH's. code-mcp.json names it as ${KEYHOLE_NODE}, which Claude Code fills in from this.
export KEYHOLE_NODE=${KEYHOLE_NODE:-node}
home=$(cygpath -m "$PWD" 2>/dev/null || echo "$PWD") # this directory as Windows writes it: code-mcp.json's ${KEYHOLE_HOME}
# The user's status line as a --settings value, if their settings have one (--bare runs it when given so).
hud=$("$KEYHOLE_NODE" -e 'try { const s = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")).statusLine; if (s) console.log(JSON.stringify({ statusLine: s })) } catch {}' "${USERPROFILE:-$HOME}/.claude/settings.json" 2>/dev/null)
serve=()
if [ -z "$served" ]; then
    while [ $# -gt 0 ] && [ "$1" != -- ]; do serve+=("$1"); shift; done
    [ $# -gt 0 ] && shift # the --
    for ((i = 0; i + 1 < ${#serve[@]}; i++)); do [ "${serve[i]}" = --ctx ] && ctx=${serve[i + 1]}; done # the context the flags name
else
    said=$(curl -sf -m 3 http://127.0.0.1:$port/v1/models)
    ctx=$(printf '%s' "$said" | grep -o '"context": *[0-9]*' | head -n 1 | grep -o '[0-9]*$') # digits only: it goes into $((ctx / 4))
    if [ -z "$ctx" ]; then
        echo "No engine answers on port $port: start it in the Keyhole app first." >&2
        read -n 1 -s -r -p 'Press a key to close this window.'
        exit 1
    fi
fi
# KEYHOLE_MCP=NAME or NAME,NAME...: Claude Code is given these MCP servers more, of the app's own list (the file
# KEYHOLE_MCP_OWN names, which the app sets) or of Claude Code's own configuration (~/.claude.json: its user's servers
# and those it keeps for this folder), each through `node app/mcp.mjs serve NAME`: a client of that server, which offers
# Claude Code its tools as they are where their definitions fit its share of what the context offers as they are, and
# three tools that find, describe and call them where they do not (one of 274 tools has 375,452 characters of them,
# about 104,000 tokens at 3.6 a token; docs/app.md, "MCP servers"). The app sets both from its setting "MCP servers" when
# it opens Claude Code. Claude Code asks before the calls by its own rules. Unset, Claude Code is started as it was.
more=
if [ -n "${KEYHOLE_MCP:-}" ]; then
    case "$KEYHOLE_MCP" in *[!A-Za-z0-9_,-]* | ,* | *, | *,,*) echo "KEYHOLE_MCP names servers as ~/.claude.json does, with commas between them: letters, digits, _ and - only" >&2; exit 1 ;; esac
    more=$("$KEYHOLE_NODE" -e 'const [names, script, ctx, own] = process.argv.slice(1), list = names.split(",");
console.log(JSON.stringify({ mcpServers: Object.fromEntries(list.map(name => [name, { command: process.execPath, args: [script, "serve", name, "--ctx", ctx, "--of", String(list.length), ...(own ? ["--own", own] : [])] }])) }))' \
        "$KEYHOLE_MCP" "$home/app/mcp.mjs" "$ctx" "${KEYHOLE_MCP_OWN:-}")
fi
# The reply Claude Code asks for at most: a quarter of the context (32768: 8192; 16384: 4096).
# The engine keeps that much of the context free, so a conversation compacts that much sooner.
out=$((ctx / 4))
# Stale parts of a session's history leave (`engine serve --shed`; results/client.md, "Stale parts of a history
# leave"): Qwen3.8-Flash-Next's sessions fill a context with what the model wrote and what its calls gave back,
# and from the mark on the server shows the steps older than the last few in a short form. At a context of
# 131,072 the mark is three eighths of it (49,152) with four steps left whole: by two real sessions' counts three
# sheds a session, 266 to 284 s of reading again in 43 to 49 minutes, and a context that peaks at 49,430 and
# 51,150 where it reached 122,133 and 128,034. A smaller context is shed more often, and every shed reads the
# steps left whole again: there the mark is half of the context with two steps left whole (32,768: 15 to 19
# sheds, 656 to 660 s, and room for a reply until request 70 to 90 where there was none from request 6 to 10).
# Both by arithmetic on those logs (`lab/session_log.py LOG --shed`), not by a session. In a session of 149
# requests at 131,072 nine sheds then read 146,503 tokens again, 76% of them the four steps each left whole; the
# engine now leaves whole only as many of those as leave 4,096 tokens or fewer out of their short form (its own
# default, `--shed-whole-tokens`; by that log's arithmetic 78,023 tokens read again, `lab/session_log.py LOG
# --rules`; results/client.md, "Nine sheds in one session"). It is off unless KEYHOLE_SHED=N names a mark (a step
# held short is one the model no longer sees whole; the marks above were three eighths of a context of 131,072 or more
# and half of a smaller one); KEYHOLE_SHED_WHOLE=K other steps left whole at most.
log=$PWD/results/cache/code.log
if [ -z "$served" ]; then # the server, unless one runs already
shed=()
case "${serve[0]:-}" in *Qwen3.8-Flash-Next* | *Qwen4-35B-A3B*)
    if [ "$ctx" -ge 131072 ]; then whole=4; else whole=2; fi
    mark=${KEYHOLE_SHED:-0} whole=${KEYHOLE_SHED_WHOLE:-$whole}
    [ "$mark" -gt 0 ] && shed=(--shed "$mark" --shed-whole "$whole") ;;
esac
mkdir -p results/cache
# Nothing else may answer on the port: the wait below would take another server there for the engine (which
# could not bind and would be gone), and the client would talk to that one.
if curl -sf -m 2 -o /dev/null http://127.0.0.1:$port/v1/models; then
    echo "port $port already answers: another server runs there (this engine in another window, or another program). Close it and launch again." >&2
    exit 1
fi
# KEYHOLE_TURNS: the engine says in the log where each reply's tokens found their experts (the app's side panel, "Experts").
# KEYHOLE_TIMES: and where each reply's milliseconds went, on the GPU's clock and the CPU's (numbers only; its
# timestamps are in every benchmark of results/qwen-kernels.md). A session's replies were 3 to 4 ms a token
# slower than the benchmark's at the same share of picks from VRAM, and half of that is not found yet
# (results/qwen-served.md): these lines of a real session say whose milliseconds they are.
: > "$log" # emptied before the engine starts, so that whoever reads it from now on reads this engine's lines
# KEYHOLE_STOP: the engine stops by itself, leaving the GPU nothing to wait on, once that file is there
# (engine/src/gpu.rs, `stop`). Ended in the middle of a GPU submission instead, an engine often leaves Windows
# to reset the GPU (results/qwen-vram.md). So it is asked first, and ended hard only if it is there 3 s later.
# The file is this script's own: a restart's next engine must not take the last one's stop for its own.
stop=$PWD/results/cache/code-$$.stop
rm -f "$stop"
export KEYHOLE_SPARE_GB=${KEYHOLE_SPARE_GB:-0.6} # chat.sh's, for a second half started without it
KEYHOLE_STOP="$stop" KEYHOLE_TURNS=1 KEYHOLE_TIMES=1 ./engine/target/release/keyhole-engine.exe serve "${serve[@]}" --port $port --ctx $ctx "${shed[@]}" >> "$log" 2>&1 & # not into the client's screen
server=$!
end_engine() {
    if kill -0 $server 2>/dev/null; then
        touch "$stop"
        for _ in $(seq 30); do kill -0 $server 2>/dev/null || break; sleep 0.1; done
        kill $server 2>/dev/null
    fi
}
trap 'end_engine; rm -f "$stop"' EXIT
if [ "${KEYHOLE_CLIENT:-}" = none ]; then
    # The app's engine: the app is the client. It holds this script's standard input open while it wants the
    # engine; when that ends (its Stop, a restart, its window closed, or the app gone), the engine is stopped and
    # this script ends, and chat.sh frees the rig. If the engine ends by itself, a line in the log says so. Both
    # lines are written once the engine is gone: the engine writes the log at its own place in it, and a line
    # written beside it while it runs is written over by its next one.
    echo "engine $(cat /proc/$server/winpid 2>/dev/null)"
    exec 3<&0
    ( while read -r -u 3 _; do :; done; end_engine ) > /dev/null 2>&1 &
    watch=$!
    wait $server
    if [ -e "$stop" ]; then
        echo "the engine was stopped" >> "$log"
    else
        kill $watch 2>/dev/null
        echo "error: the engine has ended" >> "$log"
    fi
    exit 0
fi
fi
case " $* " in *" --effort "*) effort= ;; esac # the caller's word wins
# PDFs: a PDF's pages are read as pictures made by poppler's `pdftoppm` (Claude Code's Read does so, and the chat
# window's), and this model sees pictures. A build of poppler unpacked into tools/ (docs/setup.md) goes on the
# client's PATH if it is there; without it the Read tool tells the model that it cannot open the file.
for bin in "$PWD"/tools/poppler/poppler-*/Library/bin; do [ -x "$bin/pdftoppm.exe" ] && PATH="$bin:$PATH"; done
# git's ceiling. A working folder inside this one that is no repository of its own: a `git` command there would act
# on this repository (add, commit, reset). With the ceiling, git there does not look above the working folder into
# this one, and finds a repository only if the folder has its own. Not set for this folder itself. Written with
# forward slashes (cygpath -m), which Git for Windows takes on every way a client starts a command. The two paths
# are compared without regard to case: the shell keeps a folder's name as it was typed.
shopt -s nocasematch
case "$(cd "$KEYHOLE_CLAUDE_IN" 2>/dev/null && pwd -P)/" in
    "$(pwd -P)"/?*) export GIT_CEILING_DIRECTORIES="$(cygpath -m "$(pwd -P)" 2>/dev/null || pwd -P)" ;;
esac
shopt -u nocasematch
if [ "${KEYHOLE_CLIENT:-}" = chat ]; then
    # The chat window: it opens at once and shows the model loading, from the log. If the engine ends, a line in
    # the log says so, for the window to show. Commands run in Git's own bash, by its whole path.
    (while kill -0 $server 2>/dev/null; do sleep 1; done; echo "error: the engine has ended" >> "$log") &
    watch=$!
    cd "$KEYHOLE_CLAUDE_IN" || exit 1
    node "$home/app/main.mjs" --engine http://127.0.0.1:$port --log "$log" --bash "$(cygpath -m /)bin/bash.exe" $effort "$@"
    ended=$?
    kill $watch 2>/dev/null
    exit $ended
fi
[ -z "$served" ] && echo "loading the model (log: $log) ..." >&2
until [ -n "$served" ] || curl -sf -o /dev/null http://127.0.0.1:$port/v1/models; do
    if ! kill -0 $server 2>/dev/null; then
        tail -n 5 "$log" >&2
        echo "the server ended before it answered" >&2
        exit 1
    fi
    sleep 1
done
# One sentence for the model about this system, at the end of its system prompt, while code-mcp.json has the
# file writer: in real sessions 4 of the files written through a shell heredoc failed (Claude Code's
# shell wrapper on Windows breaks long quoted text), and the model still appended that way with the tool there
# (results/client.md).
hint=
grep -q '"files"' "$mcp" 2>/dev/null && hint='Write and append files with the mcp__files__write tool (mode "append" adds to a file). Never write file content through the shell (heredoc, echo, cat): long shell text fails on this system.'
cd "$KEYHOLE_CLAUDE_IN" || exit 1
ANTHROPIC_BASE_URL=http://127.0.0.1:$port ANTHROPIC_API_KEY=local CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
    CLAUDE_CODE_MAX_OUTPUT_TOKENS=$out CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1 KEYHOLE_HOME=$home \
    claude --bare --model keyhole --strict-mcp-config --mcp-config "$mcp" ${more:+"$more"} ${hud:+--settings "$hud"} ${hint:+--append-system-prompt "$hint"} $effort "$@"
ended=$?
# Opened by the app in a terminal of its own: an error stays on the screen until a key is pressed.
[ -n "$served" ] && [ $ended -ne 0 ] && read -n 1 -s -r -p 'It ended with an error. Press a key to close this window.'
exit $ended
