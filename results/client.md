# What a coding client asks of the engine

**Status:** what Claude Code asks of the engine and how `engine serve` answers it, from the first recording of its requests through sessions of 2026-11-28. The earliest sections had gpt-oss-120b behind the server and the later ones Qwen3.8-Flash-Next (from 2026-11-25); the file is in the order the work went, and later sections correct earlier ones where they say so, so read a section's date before its numbers. Numbers of the day: [now.md](now.md).

Main sections: [How small a window](#how-small-a-window-claude-code-can-live-in) · [What `--bare` leaves](#tuned-for-a-local-model-what---bare-leaves-and-what-is-added-back) · [On Qwen3.8-Flash-Next](#claude-code-on-qwen38-flash-next-2026-11-25) · [Real sessions](#real-sessions-of-claude-code-on-the-engine-2026-11-26-and-27) · [The scripted benchmark](#a-scripted-session-the-benchmark-2026-11-26) · [The chat window](#the-chat-window-on-the-engine-2026-11-27) · [The app](#the-keyhole-app-the-engine-started-from-its-own-window-2026-11-27) · [Nine sheds in one session](#nine-sheds-in-one-session-and-the-steps-left-whole-bounded-by-tokens-2026-11-28) · [The note in a new call](#the-servers-note-in-a-new-call-2026-12-04) · [A request outside its read and reply](#what-a-served-request-costs-outside-its-read-and-its-reply-2026-12-10) · [What follows](#what-follows)

The client to serve is Claude Code (since 2026-11-25). It speaks Anthropic's
Messages API, not the chat-completions API that `engine serve` answers. Before building
that, a recorder measured what the installed Claude Code (2.1.332) sends, with no model
involved: `lab/client.py record` stands in for the API on 127.0.0.1, writes every request
down and answers "ok" or one tool call in the API's shapes.

```
python lab/client.py record C/client/NAME --port 8089 [--call Read '{"file_path": "..."}']
ANTHROPIC_BASE_URL=http://127.0.0.1:8089 ANTHROPIC_API_KEY=local CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
  claude -p "Say ok." --model keyhole --no-session-persistence [--bare] [--tools "Read"]
python lab/client.py show C/client/NAME
```

(`C` is `results/cache`. Token counts are the model's own: the request's system text, tool
definitions and message text through `engine tokens`, in pieces of 6000 characters.)

## How much it sends

| How Claude Code is started | Requests | System | Tools | Messages | Together |
|---|---|---|---|---|---|
| `--bare --tools "Read"` | 1 | 111 tokens | 1 tool, 321 | 3 | **435 tokens** |
| `--bare` (its tools: Bash, Edit, Read) | 1 | 111 | 3 tools, 869 | 3 | **983 tokens** |
| a heavily customized setup (plugins, hooks, connectors) | 2 | 1511 | 292 tools, 101,926 | 15,496 | **118,933 tokens** |

- **`--bare` is what makes this possible.** It drops hooks, plugins, memory and the long
  system prompt, and gives each tool a one-line description. A request of 1000 tokens fits
  the engine's context as it stands (4096) and costs about 13 seconds once, at the 76 tok/s
  that prompts run at; after that the server keeps the shared start of a conversation.
- **Such a setup cannot work**, on this engine or any local one: 119,000 tokens
  before the first word, most of them the definitions of 292 tools. That is 26 minutes of
  prompt at our speed and nearly the whole of the model's 131,072-token context.
- With `--bare` Claude Code sent one request and nothing else. With that setup it
  first asked `/v1/messages/count_tokens` for the size of its tools.
- Not measured: an interactive session (a script cannot type into one). These are `-p` runs.

## What the wire looks like

- `POST /v1/messages?beta=true`, `stream: true`, `max_tokens: 32000`, model as given by
  `--model`. `system` is a list of text blocks, `messages[].content` a list of blocks,
  tools carry `name`, `description`, `input_schema`.
- Fields a local model has no use for: `thinking` (`adaptive`, display `omitted`),
  `context_management`, `metadata`, and `cache_control` on blocks. `output_config.effort`
  was `xhigh`: the one field worth mapping, onto the model's reasoning effort.
- **Claude Code accepts our replies.** Given the six stream events of `lab/client.py`
  (message_start, content_block_start, content_block_delta, content_block_stop,
  message_delta, message_stop) it printed the text; given a `tool_use` block with its
  arguments in one `input_json_delta`, it ran its Read tool on the file named and sent the
  conversation back with the call and a `tool_result` block (`tool_use_id`, `content` a
  string). So the shapes to build are known and tested against the real client.
- A model name it does not know makes it assume a context of a million tokens. It has to
  be told the engine's real window, or it will not shorten a conversation in time.

## Claude Code on the engine

Built the same day; the
runs below: `engine serve` answers `POST /v1/messages` (streamed and whole) and
`/v1/messages/count_tokens` (`engine/src/server/messages.rs`), from the one loop that
writes replies for both APIs, and `code.sh` starts the server and Claude Code together.

```
KEYHOLE_CLAUDE_IN=DIR bash rig.sh WHO 170 bash code.sh M20 C/wiki-20b.bin --ram-gb 1 -- \
  -p "What is the colour of the day? It is written in note.txt." --tools "Read" --no-session-persistence
grep ^msg_ results/cache/code.log
```

(`DIR` holds only `note.txt`, "The colour of the day is teal."; for gpt-oss-120b,
`M120 C/wiki-120b.bin --no-wait 0`.)

| Runs | Request 1: prompt, then the call | Request 2: after the tool's result | Answer |
|---|---|---|---|
| gpt-oss-20b | 392 tokens in 0.64 s; 422 written at 120 tok/s | 842 tokens, 691 kept, 151 run; 78 written | "The colour of the day is **teal**." |
| gpt-oss-120b, never waiting | 392 tokens in 5.09 s (77 tok/s); 177 written in 9.49 s (18.7 tok/s) | 592 tokens, 540 kept, 52 run in 1.41 s; 60 written in 2.79 s (21.5 tok/s) | the same |

- **It works end to end**: the model asked for Claude Code's Read tool through our server,
  Claude Code read the file and sent it back, the model answered. On gpt-oss-120b the
  answer came 18.8 seconds of engine time after the question, with other work running
  on the PC. (Another run of the same: 15.6 s.)
- Replies here run at 19 to 22 tok/s where a chat's run at 34: they are short and follow
  a prompt read in a batch, which leaves VRAM and RAM cold (`results/archive/engine.md` section 11;
  the fix is in work).
- 27 tests (four on the two mappings, one of them on a request Claude Code sent); the
  chat-completions route is as it was (`servecheck` 19 of 19, `lab/serve.py all` passes);
  the hashes of record on gpt-oss-20b are unchanged.

Found in the recordings and logs, not run again:

- **Claude Code sends our thinking block back word for word** (`C/client/think/002.json`:
  read in the recording). So the model's reasoning goes out as a thinking block and returns
  into the conversation, and the context keeps the tokens the model wrote. **A session
  costs what is new, not the whole conversation again**: four chained Read calls on
  gpt-oss-20b ran 402, 54, 59, 54 and 48 tokens of prompts of 402, 624, 740, 854 and 913.
  About 50 tokens are run again each time because the chat template writes a past call
  differently from how the model wrote it.
- `x-anthropic-billing-header`, Claude Code's first system block, changes with a session's
  first message; the server leaves it out, and a second session in the same directory
  then kept 375 of its first 384 tokens.
- Usage as the API counts it: `input_tokens` the tokens run, `cache_read_input_tokens`
  those kept. Claude Code's own totals matched the sums.
- **Claude Code keeps 20,000 to 23,000 tokens of whatever window it is told for itself.**
  Told 4096 (`CLAUDE_CODE_MAX_CONTEXT_TOKENS`), it says "Prompt is too long" and sends
  nothing; told 20,000 it refuses a first request of 435 tokens, told 24,000 it sends it.
  `CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1` makes it send regardless, and
  `code.sh` sets both.
- **When the context is full, the session ends.** Claude Code knows the API's words
  ("prompt is too long: N tokens > M maximum") and answers them by asking for a summary
  of the conversation: the whole conversation plus 1285 tokens of instructions, which is
  longer than what was just refused. After reading a 29 KB file it tried four times and
  gave up.
- Its `xhigh` effort becomes the model's `high`: replies before a call run 170 to 535
  tokens of reasoning. `--effort low` or `medium` shortens them.

Not tested: an interactive session and Ctrl+C in one (a script cannot type
into one); the Bash and Edit tools (tests gave Claude Code the Read tool only); `code.sh`
from its first line, which holds the rig without a limit (its second half is what ran).

## How small a window Claude Code can live in

Measured the next day with the recorder and no model (`lab/window.py`, which starts the
recorder and Claude Code 2.1.332 together). Claude Code was started as `code.sh` starts it
(`--bare --model keyhole -p ... --no-session-persistence --tools "Read"`, in a directory that
holds only the test files) and answered with one Read of the next of 200 files per reply,
about 800 tokens each, up to the end of the row. A run counts as **going on indefinitely**
when Claude Code compacted by itself several times, carried on after each, and ended by
printing "ok" after file 200 (`claude ended with 0`). Tokens are the model's tokenizer on
the text of system, tools and messages, plus 5 per message for the chat template (an
estimate: the engine's own count differs by a few percent; `w-r-16384-pm15` is the same run
with 15 per message and the same result). A request holds 429 tokens before the
conversation starts here (system 108, the Read tool 321).

```
python lab/window.py files WORK 200 600           # f001.txt ... f200.txt and WORK/summary.md; WORK2: 60 2400
python lab/window.py NAME --dir WORK --summary WORK/summary.md --window W --per-message 5 --seconds 150 \
    [--output-room] --env CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 --env KEY=VALUE ...
```

Every run is a folder `C/client/NAME` (recorder log, Claude Code's own debug log, every
request); the tables name them. Superseded, ignore: `win-a-32768` and `win-b-32768` (empty:
the recorder failed), `win-c-32768` and `win-d-65536` (the recorder gave every reply the same
message and tool-call ids, so Claude Code merged the replies; fixed in `lab/client.py`).

### What the 20,000 to 23,000 is

Constants of 2.1.332 (read in the binary; the debug log line `autocompact: tokens=... level=...
effectiveWindow=N` shows the first):

- **effective window = window - min(max_tokens, 20,000)**: the room kept for the summary's
  reply. `effectiveWindow=45536` at 65,536 with the default `max_tokens` 32000; 61440 with
  `CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096` (`w-p-65536-o4096`); 22528 with 2048 (`w-p-24576-o2048`).
- **compaction at effective - 13,000** (a fixed margin). At 32,768 and the default that is
  -232: Claude Code logs "fixed prefix ~0 > threshold -232 - compaction cannot help", compacts
  at once, again and again, and ends with "Autocompact is thrashing" (`w-p-32768-default`; at
  24,576 the same, `w-p-24576-default`).
- **refuses to send at effective - 3,000** ("Prompt is too long", nothing goes out). That, and
  the 20,000, are the 20,000 to 23,000 found before.
- So with its defaults Claude Code holds back **33,000 tokens** before it compacts. 49,152
  compacts at 15,200 to 15,700 tokens (`w-p-49152-default`), 65,536 at 31,500 to 32,100
  (`w-p-65536-default`).

### What shrinks it, and what does not

| Setting | What the recordings show |
|---|---|
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS=M` | **Shrinks the 20,000 to M**, and is the `max_tokens` Claude Code sends, on the summary request too. Tried 256, 1024, 2048, 4096; none is refused or raised (`w-p-24576-o256`). |
| the 13,000 | **No setting.** |
| `CLAUDE_CODE_AUTO_COMPACT_WINDOW=100000`, `--autocompact 100000`, `--settings '{"autoCompactWindow":100000}'` | None: values under 100,000 are raised to it, and it is capped at the window told (`effectiveWindow=61440` unchanged in `w-p-65536-o4096-acw100k`, `-flag`, `-setting`). |
| `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` | Only compacts earlier: 100 changes nothing (`-pct100`), 50 compacts at 30,000 instead of 48,000 (`-pct50`). |
| `CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1` | Without it the same session ran the same (`w-o-16384-m4096-noenforce`); it only keeps a warning off the screen. |

**Not telling Claude Code the window removes all 33,000.** Without `CLAUDE_CODE_MAX_CONTEXT_TOKENS`
it assumes 1,000,000 tokens and never compacts by itself; when the server refuses a request
with "prompt is too long: N tokens > M maximum" it compacts then, and it sizes the summary
request to fit under M (it drops the newest rounds from what is summarised and keeps them
word for word after the summary). The refused request cost the server nothing but counting
it. Told the window, it compacts early by the table above; not told, at the last moment.

### The table

"Compacts at" is the size of the last request before the summary request, in tokens; the
conversation is that less 429. `max_tokens` is 4096 (`CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096`) in
the last two columns.
Each cell is the range over every compaction of the run (2 to 28 of them; 200 files read, except
`w-p-49152-default` and `-65536-default`, stopped at 90 s after 192 and 187).

| Window | As `code.sh` was, told the window, `max_tokens` 32000 | Told the window, `max_tokens` 4096 | **Not told the window, the server refuses tokens + `max_tokens` over the window** |
|---|---|---|---|
| 16,384 | cannot (threshold -16,600) | cannot (-700; at 1024: threshold 2,360, "thrashing", `w-p-16384-o1024`) | **compacts at 11,600 to 11,900**; summary request 11,300 to 11,600; next request 3,400 to 3,500 (`w-o-16384-m4096`: 17 compactions, 34 refusals) |
| 24,576 | cannot (-8,400, `w-p-24576-default`) | 6,700 to 7,000; summary request 8,000 to 8,300; next 1,800 (`w-p-24576-o4096`, 28 compactions) | **19,800 to 20,100**; 18,600 to 18,900; 4,300 (`w-o-24576-m4096`) |
| 32,768 | cannot (-232, `w-p-32768-default`) | 14,900 to 15,200; 16,200 to 16,500; 1,800 (`w-p-32768-o4096`) | **28,000 to 28,300**; 26,000 to 26,300; 5,100 (`w-o-32768-m4096`) |
| 49,152 | 15,200 to 15,700; 16,500 to 17,000; 1,800 (`w-p-49152-default`) | 31,200 to 31,500; 32,500 to 32,800; 1,800 (`w-p-49152-o4096`) | **44,300 to 44,600**; 40,700 to 41,000; 6,700 (`w-o-49152-m4096`) |
| 65,536 | 31,500 to 32,100; 32,800 to 33,400; 1,800 (`w-p-65536-default`) | 47,600 to 47,900; 48,900 to 49,200; 1,800 (`w-p-65536-o4096`) | **61,000 to 61,500**; 55,500 to 55,700; 8,400 to 9,200 (`w-o-65536-m4096`) |

Per cell: compacts at; the compaction request; the request after the summary. Reading it:

- **The compaction request fits in every case**: in the second column it is the last request
  plus Claude Code's instruction, 1,288 tokens (`CRITICAL: Respond with TEXT ONLY ...`, appended to the
  last message; tools and system unchanged), which the 13,000 margin covers. In the third it is
  cut by Claude Code to fit under what the server said.
- **After the summary** the request holds system, tools, the summary (our fixed one was 447 tokens;
  Claude Code adds 119 around it) and, in the third column, the newest rounds that were left out
  of the summary: 1,800 tokens with the summary and one round (second column), 3,400 with three
  rounds, 8,400 to 9,200 with about ten at 65,536 (the share kept grows with the window).
  Anatomy: `w-r-16384` requests 22 and 23.
- **The smallest window**, third column: 16,384 with results of 800 tokens (above) and with
  results of 3,100 tokens (`w-h-o-16384-m4096`: 19 compactions, 60 files read, one to two rounds
  kept, next request 4,000). With 800-token results it still goes on at 8,192 with
  `max_tokens` 1024 (`w-o-8192-m1024`: 30 compactions) and 10,240 with 2048 (`w-o-10240-m2048`);
  with 3,100-token results 12,288 thrashes (`w-h-o-12288-m2048`). The rule: the request after a
  summary plus `max_tokens` plus two rounds must fit; with `max_tokens` 4096 and results of
  3,000 tokens that is about 15,000. In the second column the smallest is **20,480 with
  `max_tokens` 1024** (`w-p-20480-o1024`: 33 compactions), where a conversation of 5,000 tokens
  is all there is; 24,576 with 4096 holds 6,300.
- A reply capped at 1024 or 2048 tokens would cut a long file written by the model (not tried:
  the recorder's replies are one line). gpt-oss's reasoning ran 170 to 535 tokens before a
  call, so 4096 leaves room for a call of about 3,000.

### `max_tokens`, and what the server has to do

- Claude Code sends `max_tokens` 32000 for a model it does not know, or whatever
  `CLAUDE_CODE_MAX_OUTPUT_TOKENS` says; `thinking` stays `adaptive` with no budget at any value.
- `engine serve` today writes at most `max_tokens` and at most what is left of the context
  (`server.rs`: `limit.min(ctx - held)`), and refuses only a prompt of `ctx` tokens or more.
  Without more, not telling Claude Code the window makes it send requests of any size up to
  the last token (largest accepted: 15,989 at 16,384; `w-r-16384`), and a reply then ends where
  the context does, as `max_tokens`. **That ends the session**: given a reply cut so, Claude Code
  resends with `max_tokens` 128000 and the cut reply followed by "Output token limit hit. Resume
  directly", three times, and prints "API Error: Claude's response exceeded the 128000 output
  token maximum" (`w-r-16384-cut`; the recorder cut every reply to a request of 15,500 tokens or
  more).
- **So the server has to refuse a request whose tokens plus `max_tokens` exceed the
  context, in Anthropic's words**: ``input length and `max_tokens` exceed context limit: X + Y > Z,
  decrease input length or `max_tokens` and try again`` (Claude Code reads it with
  `(\d+) \+ (\d+) > (\d+)`, in its binary). Claude Code then lowers `max_tokens` or compacts:
  third column, two refusals per compaction. With `max_tokens` 4096 set, the reply always has its
  4096; left at 32000 it resends with what is left (3,500 to 4,600 here) and works too, at twice the
  requests (`w-o-16384`: 252 refusals in 470 requests, the same compactions). A
  refusal costs the server the tokenizing of the prompt. The chat-completions route is not
  touched. **Built** (`fits` in `engine/src/server/messages.rs`, with a
  test): on gpt-oss-20b a request of 75 tokens asking for 5000 gets HTTP 400 with those words, one
  that fits is answered, and Claude Code through `code.sh` still reads the file and answers.

### What a compaction costs the engine

What `engine serve` keeps is the shared start of two prompts (billing header left out, as the
engine does). `python lab/window.py share NAME 2` counts it:

```
python lab/window.py share w-p-32768-o4096 2    # summary request 16,186 to 16,460: 1,489 to 1,496 run; request after: 1,817, 784 to 1,412 run
python lab/window.py share w-o-16384-m4096 1    # 11,555: 1,437 run; after: 3,455, 3,051 run
python lab/window.py share w-o-32768-m4096 2    # 25,992 to 26,289: 1,613 run; after: 5,069 to 5,081, 4,048 to 4,665 run
python lab/window.py share w-o-65536-m4096 2    # 55,465 to 55,712: 1,972 to 1,977 run; after: 8,370 to 9,171, 7,966 to 8,139 run
```

The summary request costs 1,400 to 2,000 tokens of prompt (20 to 26 s at 77 tok/s), the model
writes the summary (500 tokens: 25 s at 20 tok/s, at most `max_tokens`), and the request after it
shares only system, tools and a few words of the summary with the one before, so it runs again almost
whole: 800 to 1,400 tokens in the second column, 3,000 to 8,100 in the third (10 to 105 s). A
bigger window costs more per compaction and has fewer.

### What `code.sh` should use

Not told the window (drop `CLAUDE_CODE_MAX_CONTEXT_TOKENS`), a reply cap, and the server rule:

```
CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1   # every window
```

`ctx` stays 4096 until the engine can hold more: it is not enough for a session (the request
after a summary is 3,400 tokens: at 4,096 Claude Code ends "thrashing" after 9 files, `w-r-4096`,
and 6,144 compacts 49 times in 200 files, `w-r-6144`);
**16,384 is the smallest worth building** (2.4 GB of VRAM at 147 KB a position), and 32,768 leaves
28,000. `code.sh` now sets `CLAUDE_CODE_MAX_OUTPUT_TOKENS` to a quarter of `ctx` up to 4096 (1024
at 4096) and no longer sets the window; the server rule it relies on is in the same merge.

### Not tested

The engine itself (no rig was used): the count of the chat template, the model's own summary
(its length and whether it holds what matters), a session that reaches the server rule with the
real model (the rule itself is tested), replies of the real model near
the end of the window. Sessions with the default tools (Bash, Edit: prompt 983 tokens), a long
`-p` session with real work, an interactive session. Results larger than 3,100 tokens. What
the lost rounds cost in answers: a summary written from a window cut short at the newest rounds
holds the older ones only.

## Tuned for a local model: what `--bare` leaves, and what is added back

Claude Code trimmed for local use (2026-11-25): no plugins or
tools that are not needed, MCP servers only by an explicit file, and the user's status line
kept. Measured with the recorder, no model:

```
claude -p "Say ok." --bare --model keyhole [--tools "Bash,Edit,Read,Write,Glob,Grep"] [--strict-mcp-config --mcp-config FILE] [--settings FILE]
```

| Started as | Tools in the request | Tokens, gpt-oss's tokenizer and Qwen's |
|---|---|---|
| `--bare` | Bash 379, Edit 169, Read 319 | 955 and 1,012 |
| `--bare --tools "Bash,Edit,Read,Write,Glob,Grep"` | the same three | the same |
| the same with an empty MCP file, a status line and `--disable-slash-commands` | the same three | the same |
| `--bare` with another MCP server in the file | 8 tools | 6,942 characters of tools for 3,458: about 880 tokens more |
| the customized setup (above) | 292 tools | 118,933 |

- **`--bare` fixes the tools at three**, Bash, Edit and Read, whatever `--tools` asks for
  beyond them. That is enough to code with (the shell creates, lists and searches), and it
  is all there is in this mode.
- **Plugins, hooks, skills and the user's own MCP servers are not in the request** under
  `--bare`; nothing more has to be switched off.
- **An MCP server comes back only by name** in `code-mcp.json` beside `code.sh` (passed
  with `--strict-mcp-config --mcp-config`), and every one costs its tools' descriptions
  in each session.
- **The status line survives**: `--bare` runs a `statusLine` given through `--settings`
  (a marker script in its place was run by an interactive `claude --bare`), so `code.sh`
  passes the one in the user's `~/.claude/settings.json`. It costs the model nothing.
  A status-line script, fed what `--bare` gives a status line, prints its line with
  "Model: keyhole".
- Through `code.sh` on gpt-oss-20b with these flags Claude Code read the file and
  answered; its first request was 392 tokens with the Read tool alone, as before.
- Not looked at: `--effort` (Claude Code asks for xhigh, which makes a local model reason
  long before each step; `bash code.sh --effort medium` is there to try), and how the status line
  looks on screen in a session (only its text was seen).

## Claude Code on Qwen3.8-Flash-Next (2026-11-25)

The server and `engine chat` run either model behind one type, and `code.sh qwen` (or the
window of `launch.cmd`) starts Claude Code on the new model: exact, a context of 32,768,
the model file's own sampling (temperature 1, top_p 0.95, top_k 20) where a request names
none. The session, one rig job:

```
KEYHOLE_CLAUDE_IN=DIR bash rig.sh WHO 170 bash code.sh MFLASH WARMQ -- -p "What is the colour of the day? It is written in note.txt." --tools "Read" --no-session-persistence --effort low
grep ^msg_ results/cache/code.log
```

| Request | Prompt tokens | Kept | Run | In | Written |
|---|---|---|---|---|---|
| 1 (asks for the Read tool) | 709 | 0 | 709 | 9.12 s (77.7 tok/s) | 50 at 12.0 tok/s |
| 2 (answers "The colour of the day is **teal**") | 786 | 759 | 27 | 0.95 s | 33 at 17.5 tok/s |

A load takes 15 s (2,607 experts in VRAM beside batches of up to 1,024). Two more
sessions gave the same picture (708 and 720 tokens in 9.3 and 9.4 s; every continued
request kept everything sent before), and further measurements, not repeated:

- Claude Code's real first request with Bash, Edit and Read counts 1,287 tokens: 16.9 s
  with batches of up to 1,024 (76 tok/s), 14.8 s with 2,048, 19.9 s with 512. A
  5,717-token prompt: 64.5 s (88.7 tok/s).
- Refusals in the API's words at a context of 32,768: `prompt is too long: 40052 tokens >
  32767 maximum`, and ``input length and `max_tokens` exceed context limit: 30052 + 4096 >
  32768, decrease input length or `max_tokens` and try again``.
- **A prompt that leaves the context anywhere is run again from its first token**: the
  recurrent layers keep one state and cannot go back. A new session costs its 1,287
  tokens (15 to 17 s) where gpt-oss kept the shared system prompt and tools; a retry of
  the same request runs everything again (16 s); a compaction at this window would send
  about 28,000 tokens, about 5 minutes at 88 tok/s (computed, not run). The server logs
  where a prompt leaves the context. The cure is a kept copy of the recurrent state (0.1
  GB) at the end of a prompt: on the forward pass's list.
- **Effort.** `engine chat`, two questions an effort: the code question took 73 tokens
  (5.4 s) at low, 111 at medium, 395 (30.9 s) at Claude Code's own effort, for the same
  correct answer; at low the reasoning reaches the answer and stops. So `code.sh` gives
  this model `--effort low` unless the caller names an effort.
- **The launcher's settings since 2026-11-26** (not measured): the launcher
  window offers the effort (default, low, medium, high) and a check mark that starts
  Claude Code with `--dangerously-skip-permissions` (off at every start); and the reply
  Claude Code may ask for is a quarter of the context, 8,192 tokens on this model instead
  of 4,096 (`CLAUDE_CODE_MAX_OUTPUT_TOKENS`). By the rule measured above a conversation
  then compacts 4,096 tokens sooner (the engine keeps `max_tokens` of the context free).
- **A status window** (`status.ps1`, a check mark in the launcher): a small
  window beside Claude Code that reads the server's log and says what the engine is doing
  (loading, reading and how far, writing and how fast, idle), how full the context is, the
  last reply's speed, the session's totals and how much of the prompts came from the
  context. For it the server writes lines that begin with `now` while it serves a request
  (counts and seconds only). Checked on the logs of two real sessions and in each state
  from prefixes of one; it closes when Claude Code's terminal does. Since 2026-11-26 it
  says first what is running (to be seen at a glance): the model's name,
  whether it waits for the SSD, whether the drafting head (MTP) is on, the effort and how
  often thinking was closed at its cap, what memory holds; then, under a line, what it is
  doing; with the head a line "Drafts" (tokens a pass, drafts kept), and a note if RAM is
  not locked. Checked with `status.ps1 -Check -Shot` on the log of a real session (S4, below)
  (never waiting, the head off) and on a session's log with the head (3.1 tokens a pass,
  444 of 467 drafts kept), and on one where the cap closed a reply's thinking. Its line "Experts"
  is the share of the replies' experts served from VRAM, RAM and the SSD (the engine
  says it at each prompt for the tokens written before it: `KEYHOLE_TURNS`, which
  `code.sh` sets): the number the engine's work on sessions is meant to raise. Checked
  end to end through `code.sh` (28% from VRAM on a first reply, never waiting). Never
  waiting, the line also says what share of the replies' picks were stand-ins (an expert
  not in memory in time, the next best taken for it): how approximate the fast mode was.

Not run: the first half of `code.sh` on this model (it holds the rig), the Bash
and Edit tools, a long session, a compaction.

## Real sessions of Claude Code on the engine (2026-11-26 and 27)

Counts and timings of eight real sessions of Claude Code on Qwen3.8-Flash-Next, started from the
launch window, from the server's own lines of record (a session's log holds counts and seconds,
never what was said), named S1 to S8 in order (S2 had one request). A session's speed is its replies' tokens over their seconds:

```
awk 'match($0, /; [0-9]+ written in [0-9.]+ s/) { split(substr($0, RSTART + 2, RLENGTH - 2), f, " "); w += f[1]; s += f[4] } END { printf "%d tokens in %.0f s = %.1f tok/s\n", w, s, w / s }' SESSION.log
```

| | main | mode | effort (cap on thinking) | context | requests | written | a reply's tok/s | picks from VRAM, RAM, the SSD | stood in for | thinking |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 | | `qwen` | low | | 11 | 12,694 tokens in 545 s | 22.3 to 26.9 | not counted | | |
| S3 | 3207794 | `qwen` | medium | | 17 | 15,349 in 643 s: 23.9 tok/s | 20.7 to 26.2 | 35.8% from VRAM | | |
| S4 | 1846b8e | `qwen` | low, then high | 32,768 | 32 | 53,091 in 1,616 s = 32.9 tok/s | 25.6 to 37.3 | 58.9%, 40.9%, 0.15% | 5.2% | 13% at low, 35% at high |
| S5 | 6c7cf44 | `qwen` | high (4,096) | 65,536 | 36 | 61,031 in 1,903 s = 32.1 tok/s | 24.6 to 35.6 | 56.3%, 43.6%, 0.15% | 4.9% | |
| S6 | 83cf86e | `qwen` | low (1,024) | 65,536 | 30 | 52,578 in 1,615 s = 32.6 tok/s | 18.8 to 36.3 | 55.4%, 44.4%, 0.19% | 6.0% | 7,427 of 52,578 tokens (14%) |
| S7 | 208bb6e | `qwen-lean` | low (1,024) | 65,536 | 57 | 91,161 in 2,479 s = 36.8 tok/s | 23.1 to 42.3 | 67.5%, 32.4%, 0.14% | 4.0% | 24,416 of 91,161 tokens (27%) |
| S8 | 8053e3e | `qwen-lean` | medium (2,048) | 131,072 | 110 | 86,662 in 2,583 s = 33.5 tok/s | 20.4 to 43.0 | 59.5%, 40.2%, 0.25% | 6.1% | 44,431 of 86,662 tokens (51%) |

S6's row counts requests 2 to 30; S4's first reply wrote 8,192 tokens in 269 s at 30.4
tok/s. S7 loaded with 3,766 experts in VRAM, 576 of them where a full context's keys and
values go; S8 with 3,589, 1,152 of them there, and RAM was locked after 5.0 s of asking. No
control was run.

What they showed of the engine:

- **A prompt read again whole for one token's difference** (S1: 157 of its 730 seconds).
  A reply cut off at its 4,096 tokens came back without its last newline (5,429 tokens, 49 s); a
  boolean the model wrote as `False` in an Edit call was read as false and rendered `false`
  (11,999 tokens, 108 s). The log names both places. **Cured the same night** (main, "the
  server keeping the model's own tokens"): the server remembers each turn the model wrote and
  renders it, when the client sends it back unchanged in meaning, as those tokens. With a
  scripted conversation: after a cut-off reply the next request keeps all 58 tokens of the
  context, a tool call sent back keeps 338; a changed turn and a request without the memory are
  run again, as they must be. The other nine requests of S1 kept all but 19 to 211 tokens
  of their prompts (0.6 to 3.7 s); in S3 every request after the first kept all but 19 to
  134, and no prompt was read again.
- **The first reply of S1 hit the limit of 4,096 tokens** (`finish_reason length`); about
  4,500 were needed. The launcher now asks for 8,192.
- **"Waiting for API response" in the middle of a turn**: a tool call's argument was sent only
  when it was complete (`qwen.rs`, `read_call`), so a file written into a call was a minute of
  silence and then everything at once; and nothing was sent while a prompt was read. **Cured the
  same night:** a string argument goes out as the model writes it (a Write call's content in 267
  pieces over 16 s) and a stream silent for 5 s gets the API's `ping` (a 4,519-token prompt:
  pings at 8.9, 16.4, 24.1 and 31.5 s, the longest silence 8.9 s where it was the whole 36 s;
  one engine piece of 1,024 tokens is the floor).
- **Written at 23 tok/s, not the 34 of the code benchmark** (S1 and S3): `results/qwen.md`,
  "Real sessions". Writing was 94% of the engine's time in S3 (643 of 681 s; reading 38 s,
  13 of them the first prompt of 1,251 tokens). Its replies that found 45 to 49% of their picks
  in VRAM wrote at 25.2 to 26.2 tok/s, its 5,091-token reply at 24% wrote at 23.3: the share is
  the lever the status window's "Experts" line shows.
- **A reply can think without end** (S4). The first reply was 8,192 tokens of thinking,
  269 s, cut by the limit Claude Code asks for (a quarter of the context); Claude Code dropped it
  and asked again, and the second try thought for 194 tokens. Effort low is one sentence of the
  system prompt and does not bound it: hence the cap on a reply's thinking, by effort (below).
- **The effort changes little** (S4). `/effort high` reached the model (the prompt differs
  at token 9, "effort is set to low" held, "effort is set to xhigh" sent), and a step's thinking
  stayed of the same order, with three long ones (1,479, 2,151 and 3,791 tokens).
- **A call sent back with a default filled in cost the whole context** (S4, request 33).
  The model had written an Edit call without `replace_all`; Claude Code sent it back with
  `replace_all: false` added. `server::same` asks for the same members, so the turn was not taken
  for the model's own, the prompt differed at token 27,589 of 27,824, and all 27,874 tokens were
  read again from zero: 20,480 in 162 s, where the session ended. Reading what differed would
  have taken about 3 s. Since then `same` takes a schema's defaults as the same, and the engine
  goes back in its context where a prompt differs late (`results/qwen.md`).
- The 19 to 42 new prompt tokens of a request take 0.9 to 2.4 s; the first reply of a session
  writes at 30 tok/s where later ones reach 35 (S4).
- **Checkpoints** (S5): after an interrupted first request the prompt differed at token
  1,531 of 1,803, and the engine kept 1,024 of 2,008 tokens where it would have kept none. A new
  conversation after `/clear` is read from zero (1,821 tokens, 16.9 s): the first checkpoint, at
  1,024 positions, had been thinned out by then.
- **Web search** (S5): called 4 times, results of about 2,500 characters each, none failed.
- **Tool calls**, counted in the client's own records, which stay out of the repository:

  | session | Bash | `mcp__files__write` | Edit | Read |
  |---|---|---|---|---|
  | S5 | 51, none of them writing a file through a heredoc | 7 (2 failed) | | |
  | S6 | 14 (2 failed) | 9 (none failed) | 6 (none failed) | 1 |
  | S7 | 30 (2 failed) | 22 (10 failed) | 4 (1 failed: no path) | 3 |
  | S8 | 24 | 12 | 40 | 34 |

  - S5's two failed writes: one was cut by the reply's limit (16,384 tokens in 498 s, 4,099
    of them thinking, then one call with a whole file: 34% of the task's written tokens thrown
    away; the content came before the path); one sent 17,963 characters for a file that existed,
    without a mode. Built the same day (the section "A long file in one call" below): the server
    ends a call the limit would cut for a tool that can take it, the path comes before the text,
    and a refused call's text is remembered.
  - S6: the model still appended to a file through the shell twice, with the write tool
    there (`cat >> file <<'EOF'`); the second, 13,690 characters, failed on Claude Code's shell
    wrapper ("unexpected EOF while looking for matching `'`") and was written again with the
    tool's append. Since then `code.sh` appends one sentence to the system prompt while
    `code-mcp.json` has the file writer; in S7 nothing was appended through the shell (its
    shell calls: 12 that look or run, 8 that only compute, 8 Python scripts from a heredoc of 298
    to 3,688 characters, none failed, 1 `sed -i`).
  - S7's ten failed writes: six gave no mode for a file that existed (the content is
    remembered and a short call confirms it: one short reply each); four named the path
    `file_path`, as Claude Code's Edit and Read do, and lost their content. Since then the tool
    takes `file_path` for `path` (`node code-tools.mjs test`). In S8, 8 of the 12 write
    calls named it so, and the one failure of 110 calls was a path outside the working folder.
- **A picture ended a session** (S6): Claude Code sent a picture as a tool's result, the
  server refused the request ("only parts of type text are understood"), and every request after
  it carried the picture again: 12 refusals. Since then the model sees pictures (main 66061fe;
  the section "A picture reaches the model" below).
- **Short replies start in the worst state** (S6): replies of 150 to 400 tokens, the edits
  between tool results, wrote at 19 to 22 tok/s with 35 to 42% of their picks from VRAM and 12 to
  15% stood in for; long replies at 33 to 36 tok/s, 55 to 57%, 5 to 6%. In one reply 95.1% of a
  call's tokens were the model's most likely ones and 6.0% of the picks were stood in for.
- **The lighter weights held up in a long session** (S7, `qwen-lean`): long replies (1,000
  tokens and more) at 38 to 40 tok/s with 70 to 73% from VRAM, at 58,000 tokens held (39.6) as at
  30,000 (38.8); short ones (under 400 tokens) 23 to 33 tok/s. The keys reached 23 slots, 24
  experts leaving VRAM at each (0.5 to 0.7 ms a step). Against S5 and S6 (`qwen`, the same
  context, the build of the day before): 36.8 tok/s for 32.1 and 32.5; 67.5% from VRAM for 56.3
  and 55.4. 18 requests were refused for `max_tokens` over the room, which Claude Code sends again
  smaller (22 in S8).
- **Claude Code compacted, and it worked on the second try** (S7). At 59,482 tokens the
  first request for a summary had room for 5,054 tokens (Claude Code sizes the request to fit, not
  the summary) and the summary was cut there after 147 s. Claude Code sent a shorter request by
  itself (53,467 tokens): 7,027 tokens in 207 s. The new context, 18,513 tokens, was read in 134 s
  (138.5 tok/s). About 9 minutes in all, 3 of them the cut try. Making Claude Code compact earlier
  would save the cut try and compact at 75% of the context: by arithmetic 5.7 minutes for 30,700
  tokens of new conversation where it is now 8.5 for 43,000. No gain: left as it is.
- **Low effort cuts the thinking too early** (S7): the cap of 1,024 closed the thinking of
  16 of 57 replies, and of those replies' calls 5 of 14 failed where 6 of 41 of the others' did
  (the capped replies are also the long ones, 2,842 tokens a reply for 1,114, so the two causes
  are not separated). At high effort (S5) 4 of 34 replies thought past 1,024 tokens and 2
  reached the cap of 4,096. Since then the launchers give this model medium unless told (a cap of
  2,048): in S8 it closed the thinking of 3 replies of 110, and thinking was 51% of the
  tokens.
- **Waiting for reads is a sixth of a token** (S8, the engine's own lines, the session's
  mean on the CPU's clock): 29.42 ms a token: the layers 26.89 (encoding and submitting 4.42, idle
  until the picks 6.47, the CPU's experts that are there 9.88, **waiting for reads 4.93**, the
  experts read and their sums 1.10), the moves 0.98, the rows 0.67, the logits 0.42, outside the
  engine 0.18. The wait grows as the context fills (2.6 ms over the first 8 requests); the
  sampler and the stream are 0.18 ms (`results/qwen-served.md`).
- **A context of 131,072 is slow at its far end** (S8): the first 8 requests (up to 20,500
  tokens held) at 40.1 tok/s, 67.1% from VRAM, 4.4% stood in for, the keys at 47 slots and 1,128
  experts out of VRAM by the end; the last replies (115,000 to 127,000 held) at 24 to 29 tok/s,
  42 to 50% from VRAM, 7 to 12% stood in for. A compaction gives the experts back since 8c57967.
- **Pictures cost context and touch VRAM's limit** (S8): 14 pictures, 1,008 tokens each,
  14,112 of the context's 127,000; VRAM during an encoding reached 15.55 GB of a budget of 15.55.
  Nothing failed.

## A scripted session: the benchmark (2026-11-26)

Every speed above is of one prompt and one reply, and a real session went otherwise (S1, above).
`lab/session.py` plays a fixed agentic session against `engine serve` over the Messages API,
streamed, in the shape Claude Code sends, and says where its seconds went: per request from the
stream and the server's `msg_N:` lines, and in one line to compare engines by. Its runs,
one rig job each:

```
bash lab/session.sh qwen session C/session/NAME         # never waiting: 8 requests, 125 s with the load
bash lab/session.sh qwen-exact short C/session/NAME     # exact: the session's first 5 requests, 130 s
bash lab/session.sh qwen cases C/session/NAME           # a cut-off reply and a re-ordered call, sent back
python -I lab/session.py check                          # its parsing, on canned samples: no model, no rig
```

`session.sh` starts the server with the launchers' flags for the word (`--ctx 32768 --ram-gb
24`, and `--no-wait 0` for `qwen`) on port 8298, with the repository's engine unless a fifth
argument names one, and writes NAME.txt (the report), NAME.json (the rows and the conversation)
and NAME.server.log.

**The session.** Each request is Claude Code's under `--bare`: its system blocks and its three
tools from `C/client/tune-default/001.json` (the working directory made `C:\keyhole`),
`stream`, `max_tokens` 384, `temperature` 0, `thinking` adaptive, effort low (the launchers'
default for this model). It repeats the conversation as the server answered it (thinking with
its signature, text, tool_use blocks with their inputs), then a tool_result for each call. The
task: give `ask` in lab/tasks.py the longest pause between pieces and print it in `chat`'s line,
told as steps (read, read, edit, edit, run the check, fix it, run it again, say what changed),
one call at a time. Seven results come in order whatever the model calls; a reply without a call
gets the same result in a user's message:

| after request | result (tokens the prompt grows by) |
|---|---|
| 1 | lab/tasks.py lines 386 to 492 as Read gives them, at commit 8c98bf4 (2,107) |
| 2 | lines 806 to 830 (634) |
| 3, 4 | "The file ... has been updated successfully." (32 each) |
| 5 | a traceback where the check takes `ask`'s reply apart (157) |
| 6, 7 | "updated successfully" (32), "self-check passed" (19); the eighth reply ends the session |

The first request is Claude Code's real 1,365 tokens; the two reads make the prompt grow as a
session does, past the 2,050 positions where the indexer starts; the small results are
requests whose cost is the request's own. An earlier version that named the task but not the
steps got calls the results did not answer: the model thought for hundreds of tokens about its
broken tools, two replies reached the cap, and the session overran the job. 384 tokens a reply
let eight replies fit a job at 25 tok/s; exact writes at 15, so `short` is the first five.

**Baseline**, before the server's three cures (main 8c98bf4's executable: for the server it is
7f01b4e, which adds only the store's keep-by-worth, off) and on main e49e55a (the cures in),
one run each:

| | requests | the session's line |
|---|---|---|
| never waiting, 8c98bf4 | 8 | session: 103.8 s (reading 50.5, writing 53.2, of which re-reads 0.0); written 1300 tokens at 24.4 tok/s; longest gap 20.0 s |
| never waiting, main | 8 | session: 103.2 s (reading 50.1, writing 53.0, of which re-reads 0.0); written 1300 tokens at 24.5 tok/s; longest gap 9.7 s |
| exact, 8c98bf4 | first 5 of 8 | session: 102.6 s (reading 43.3, writing 59.2, of which re-reads 0.0); written 954 tokens at 16.1 tok/s; longest gap 19.5 s |
| exact, main (`short`) | 5 | session: 110.6 s (reading 45.6, writing 65.0, of which re-reads 0.0); written 954 tokens at 14.7 tok/s; longest gap 10.0 s |

The requests never waiting, on main (`C/session/main-qwen-1.txt`; 8c98bf4's in
`C/session/dev-qwen-3.txt`):

| request | prompt | kept | run | read s | written | write s | tok/s | longest gap s, 8c98bf4 / main | between pieces of the reply |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,365 | 0 | 1,365 | 15.24 | 103 | 3.79 | 27.2 | 15.8 / 9.7 | 0.76 / 0.52 |
| 2 | 3,575 | 1,468 | 2,107 | 20.03 | 87 | 3.69 | 23.6 | 20.0 / 9.2 | 0.90 / 0.53 |
| 3 | 4,296 | 3,662 | 634 | 6.85 | 352 | 14.46 | 24.3 | 7.1 / 6.8 | 2.53 / 0.47 |
| 4 | 4,680 | 4,648 | 32 | 1.44 | 249 | 10.42 | 23.9 | 1.4 / 1.4 | 1.40 / 0.58 |
| 5 | 4,961 | 4,929 | 32 | 1.10 | 223 | 9.54 | 23.4 | 3.5 / 1.1 | 3.45 / 0.60 |
| 6 | 5,341 | 5,184 | 157 | 3.98 | 100 | 4.11 | 24.3 | 3.8 / 4.0 | 0.82 / 0.52 |
| 7 | 5,473 | 5,441 | 32 | 0.97 | 97 | 3.69 | 26.3 | 0.9 / 1.0 | 0.76 / 0.55 |
| 8 | 5,589 | 5,570 | 19 | 0.54 | 89 | 3.27 | 27.2 | 0.7 / 0.5 | 0.73 / 0.53 |

- **Written in a session: 24.4 tok/s never waiting (23.4 to 27.2 a reply), 14 to 18 exact**:
  the real sessions' 22 to 27, not the code benchmark's 34. Each mode wrote the same tokens on both
  engines (the same counts in every reply): never waiting repeats by rule, and the server's
  cures do not change what the model reads here.
- **Reading is half the session** (50 of 103 s), 35 s of it in the first two requests: Claude
  Code's own 1,365 tokens (15 s, 90 tok/s) and the first file (2,107 tokens in 20 s). A result
  of 32 tokens costs 1.0 to 1.4 s.
- **The re-read of a cut-off call, reproduced** (8c98bf4, exact, the whole session: `C/session/exact-1`):
  the fifth reply reached 384 tokens inside an Edit call, which went back without its
  arguments; request 6 "differs from the context at token 4786 of 5124: held
  `=Edit>\n<parameter=replace_all>`, sent `=Edit>\n</function>\n</tool_call><|im_end|>`" and was
  read again from its first token until the job's 165 s ran out. Its first five requests are the
  row above (the same `summary`). The silence while that call was written, 14.9 s between two
  pieces; on main the same reply streams with no silence over 1.0 s.
- **Silences**: the longest, 20.0 s, is now 9.7: a ping goes out between a prompt's batches, not
  inside one, so a batch of 1,024 tokens (9 to 10 s) is still silent. Between pieces of a reply,
  0.7 to 3.5 s before and 0.5 to 0.6 s now (string arguments streamed as they are written).
- Exact on main wrote at 14.7 tok/s against 16.1, in runs 25 minutes apart, not in one job;
  never waiting shows no difference (24.4 and 24.5), and exact's reads from the SSD move from
  hour to hour (`results/README.md`): not a result until the pair runs in alternation.

**The two provoked cases** (`cases`, never waiting, thinking off so that the reply is digits and
newlines from its first token): 18 tokens of "Count from 1 to 50, one number per line" sent back
as they came, then "say only: done"; then a call asked for, sent back with its arguments in the
reverse order, as a client may write a call again:

| | 8c98bf4 | main |
|---|---|---|
| the cut-off reply sent back (request 2) | kept 0 of 1,242: differs at token 1220 of 1221, held `\n8\n9\n`, sent `\n8\n9<\|im_end\|>`; 13.7 s | kept 1,221 of 1,243 (all it held); 0.89 s |
| the re-ordered call sent back (request 4) | kept 0 of 1,390 (Edit: held `<parameter=file_path>`, sent `<parameter=new_string>`); 16.2 s | kept 1,336 of 1,367 (all it held); 0.79 s |

On main the model called Bash where 8c98bf4's called Edit: the prompt after the cut now holds the
model's own last newline, and the replies after it differ.

Not covered: Claude Code itself (the API is spoken directly; what it sends back after a reply cut
inside a call is not recorded: here no arguments; its SDK may parse the half leniently); a call
cut that way on main (by `server::same`, half arguments are never alike, so it would still be
read again: read in the code, not run); a session past 5,600 tokens, a compaction, effort
medium; one run of each line. The model's calls do not always ask for what it is given (in the
session above it read where it was handed "updated"), so a session's written tokens change with
the engine's output: compare tok/s and reading seconds, and the line's seconds only between runs
that wrote the same tokens.

## Web search and fetch for the model (2026-11-26)

`code-tools.mjs web` (first named `code-web.mjs`: the commands below ran under
that name) is an MCP server (stdio, Node, no dependency, no key) that
Claude Code starts from `code-mcp.json` (`code.sh` gives it the repository's place as `KEYHOLE_HOME`)
and whose two tools Claude Code runs itself: the engine still runs none. The model sees
`mcp__web__search` (DuckDuckGo's HTML page: the first 8 results as title, URL and at most 200
characters of snippet) and `mcp__web__fetch` (a page as text, 6,000 characters a call, `start` for the
next part; scripts, styles and navigation dropped, what `<pre>` holds kept as written; http and https
only, addresses written as local ones refused; a first line marks the text as untrusted).

Claude Code's own tools do not serve here: `--bare` leaves WebSearch and WebFetch out (above),
WebSearch is run by Anthropic's servers, and WebFetch asks a second model for a summary where the
engine holds one context.

| check | command | result |
|---|---|---|
| the self-check: a page's text, a search's results, refused addresses | `node code-web.mjs test` | ok |
| the protocol and both tools, live | `node code-web.mjs < requests.jsonl` (initialize, tools/list, one search, two fetches, an unknown method) | 8 results in 3,544 characters (before snippets were cut to 200); example.com as 174 characters; docs.rs's page of wgpu as 6,000 of 33,031; -32601 for the unknown method |
| Claude Code starts it | `claude --bare -p hi --tools Read --strict-mcp-config --mcp-config FILE --output-format stream-json --verbose`, the API on a port nothing listens on | `mcp_servers`: connected, with a literal path and with `${VAR}` in the file; tools `mcp__web__fetch`, `mcp__web__search` |
| the model's side, on the engine (main 7dd5066) | `rig.sh WHO 170`: `engine serve` with the launcher's flags (never waiting); one Messages request with both tools declared, effort low, temperature 0; the search the model asked for run by `code-web.mjs`; its result sent back | it called `mcp__web__search` with a fitting query (66 tokens written); the result was 2,181 characters = 673 tokens, read in 6.2 s; it answered from the results (201 tokens at 37.2 tok/s) |

Sizes: a search's result is about 670 tokens (measured, above); a part of a page about 1,700, which
the engine reads in about 20 s (90 tok/s). The two descriptions are in every prompt (not measured;
about 150 tokens).

Not tested: a whole session of Claude Code with the tools (its permission prompt, the result as it
passes it on); the model asking for `fetch`; pages in an encoding other than UTF-8 (read as UTF-8);
links inside a page (dropped). Risks: DuckDuckGo may refuse
automated requests (the tool then says so to the model); a page is untrusted text and may hold
sentences written to steer the model, so with permission prompts skipped the model could read a file
and send it out in a URL unasked.

## A cap on how long a reply thinks (2026-11-26)

**Why.** S4 (above): a first reply that thought for all of
its 8,192 tokens and did nothing. The session benchmark never showed it: 384 tokens a reply.

**What.** `engine serve`, Qwen only (`server.rs`, `qwen::thinking`): at low 1,024 tokens of thinking,
medium 2,048, xhigh 4,096 (high and max are xhigh, none given is xhigh). A reply still thinking
there gets `\n</think>\n\n` from the server in place of the model's picks, through the same write
as every token, and the model goes on. Prior art (`docs/prior-art.md`): Qwen3's own recipe,
llama.cpp's `--reasoning-budget`, vLLM's `thinking_token_budget`.

| replies through Claude Code | effort | thought | the cap |
|---|---|---|---|
| S1 and S4, 29 steps | low | 9 to 548 | 1,024 |
| S4, the first request | low | 8,192, cut off by `max_tokens` | 1,024 |
| S4 at high, 13 replies | xhigh | 21 to 3,791 (the first request) | 4,096 |
| none seen | medium | | 2,048 |

At xhigh 4,096 is bounded from both sides by that session: every reply in it thought less (the
first came within 305 tokens), and the longest call after a reply's thinking, 3,209 tokens, still fits
in 8,192 after it. Lower would have cut the first request; higher would leave too little of 8,192 for
such a call.

**The demonstration.** `lab/session.py think`: two requests of ours for a page in one file (an
order board, a snake game), each as Claude Code's first under `--bare` (Bash, Edit, Read), effort
low, temperature 0, `max_tokens` 1,400, never waiting; one rig job each:

```
KEYHOLE_THINK=0 WHO=qwen-think bash lab/session.sh qwen think results/cache/qwen-think/none     # no cap
WHO=qwen-think bash lab/session.sh qwen think results/cache/qwen-think/bare                     # the cap, bare
KEYHOLE_THINK_CLOSE=$'\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n' \
  WHO=qwen-think bash lab/session.sh qwen think results/cache/qwen-think/sentence               # Qwen's sentence
KEYHOLE_THINK=512 ...                                                  results/cache/qwen-think/bare-512, sentence-512
```

| the order board | thinking | then | written, s | stop |
|---|---|---|---|---|
| no cap | 1,400, not closed | nothing | 1,400 in 38.5 | `max_tokens` |
| cap 1,024, bare | closed at 1,024 | a Bash call that lists the directory | 1,096 in 31.4 | `tool_use` |
| cap 1,024, Qwen's sentence | closed at 1,024 | a Bash call that lists it and asks node's version | 1,108 in 30.4 | `tool_use` |
| cap 512, bare | closed at 512 | a Bash call: runtimes' versions, the directory | 576 in 17.1 | `tool_use` |
| cap 512, Qwen's sentence | closed at 512 | a Bash call: the directory, node's version | 596 in 18.6 | `tool_use` |

The snake game, with a cap of 512 (both runs restart before each request, so the two are a pair): bare and
sentence alike closed at 512, then a Bash call of 879 and 857 tokens, cut at 1,400 by `max_tokens`: by
its length the page being written (a call cut off keeps no arguments here). Without the cap it thought
1,400 tokens too. (At 1,024 its runs followed the first request without a restart:
never waiting, the reply then depends on what that one left in memory, and they thought 1,400, 573 and 480
tokens: not a pair.)

- **Without the cap, all thinking up to the limit; with it, the thinking ends at the cap and a call
  follows**, in all six closed replies: a well-formed call at once, never an answer in text.
- **Bare or Qwen's sentence: no difference in what the model does** (three pairs). The sentence is 22
  more tokens, 15 and 16 of the close's not the model's most likely (of the bare close's: 1 and 2), and the client shows it in
  the thinking as the model's own words. So the close is bare.
- Whether the model acts worse after a forced close: in these six it looks before it writes (four of the
  six calls list the directory or ask for versions, as S4's second try did); what it then builds
  was not looked at: a page is 2,000 to 4,000 tokens of calls, beyond one job.
- Tests 64 of 64 (the forced close without a model: `thinking_closed_at_its_cap`); `servecheck` 27 of 27.

## A tool that writes a file (2026-11-26)

Mistakes in the model's calls that write or change files, counted in six real sessions (the
transcripts stay out of the repository): 58 tool
calls, 51 Bash and 7 Edit; 9 failed, of which 2 were refused by the user, 2 were honest failures of
scripts the model ran, and 5 were the call's own fault:

| failed call | count | what it was |
|---|---|---|
| Bash writing a file through a heredoc, "unexpected EOF while looking for matching `'`" | 3 | two were well-formed commands of 7,800 and 18,756 characters that Claude Code's shell wrapper on Windows broke; one was the model's slip (`<<'EOF>`) |
| Edit on a file that did not exist, the old text equal to the new | 1 | under the fast wait rule, since removed |
| Bash cut inside its arguments by the reply's limit of 8,192 tokens | 1 | under the fast wait rule |

The cause behind most of it: `--bare` offers Bash, Edit and Read and nothing else
(`claude --bare -p hi --tools "Bash,Edit,Read,Write" --output-format stream-json --verbose` against a
port nothing listens on: the init line still names those three), so the model writes files through the
shell.

`code-tools.mjs files` is a second MCP server of the same file, with one tool, `mcp__files__write`:
`path`, `content`, and `mode` create (the default: the file must not exist), append or replace. It
writes only inside the working folder (no path out of it, none through a link out of it, nothing in
`.git` or `.claude`), makes the folders a path needs, and answers with what the file then holds. A long
file goes in parts: create, then append.

| check | command | result |
|---|---|---|
| the self-check: create, a create that would overwrite refused, append, replace, a whole path inside, Git Bash's `/c/...`, seven paths refused | `node code-tools.mjs test` | ok |
| Claude Code starts both servers from `code-mcp.json` | as for the web tools, with `--mcp-config code-mcp.json` and `KEYHOLE_HOME` set | `mcp_servers`: web and files connected; tools `mcp__files__write`, `mcp__web__fetch`, `mcp__web__search` |
| the model's side, on the engine (main a308834) | `rig.sh WHO 175`: `engine serve` with the launcher's flags; Claude Code's own `--bare` system prompt and tools with the three beside them; three requests to create a file (a script, a page, notes), effort low, the server's own sampling, `max_tokens` 600, each restarted first; no tool run | 3 of 3 called `mcp__files__write` with a fitting path and the content (two whole, 218 and 265 tokens; the page cut by `max_tokens` inside its content); none called Bash |

The three tools make a session's prompt 1,538 tokens where it was 1,265 (the same system prompt and
three tools without them, S4): about 270 tokens.

Not tested: a whole session of Claude Code with it (its permission prompt; Edit after a file was
written this way asks for a Read first); a file written in parts; the refusal of a link that leads
out of the folder (making one needs rights the self-check does not have on Windows). The two causes
left over were measured next (the section below). The model's Edits were right in all 5 samples, each
after a Read. A temperature of 0.6 changed no call and no task, and the card's own setting is the file's
temperature 1, so the server samples as before. A second part of a file was often written as the whole
file again, and `write` now asks again before a replace that would drop more than half of a file.

## The model's calls that write and change files (2026-11-26)

What was left of those failed calls, measured on the model's side only. `lab/qcalls.py` sends
Claude Code's own requests as `code.sh` starts it: under `--bare` its system blocks and its tools Bash,
Edit and Read (`C/client/tune-default/001.json`, as `lab/session.py` has them), `code-mcp.json`'s three
tools as `node code-tools.mjs files|web` lists them, streamed, thinking adaptive, effort low. It judges
the first call of the reply that writes. No client runs and no tool is run; the one result a case needs
is scripted. The engine was main a308834 (the cap on thinking is in) with the launcher's flags, never
waiting. A rig job of 170 s holds 4 to 6 samples, because every sample reads its 1,550 to 2,150 tokens
of prompt again (16 to 20 s).

```
until [ "$(python -I lab/qcalls.py left OUT N ARMS CASES)" = 0 ]; do bash $MAIN/rig.sh WHO 170 python -I lab/qcalls.py run \
  engine/target/release/keyhole-engine.exe OUT N ARMS CASES MFLASH WARMQ --ctx 32768 --ram-gb 24 --no-wait 0; done
python -I lab/qcalls.py score OUT      # the table below; `check`: the judges on canned calls, no rig
```

| case | what is asked | counted right |
|---|---|---|
| new | "Create the file C:\keyhole\wordcount.py with exactly this content:" and 14 lines of Python | write (or Edit with an empty old_string) of exactly that text |
| long | the page of `lab/session.py`'s `think` (a bakery's order board in one HTML file) | write create (read only until the call's first 200 characters) |
| append | the same page after a scripted first part (head and styles, 21 lines) written with write, and its result | the next part, mode append (read until the mode and 300 characters of content) |
| read | "In C:\keyhole\app\settings.py, change the port the server listens on by default from 8080 to 9090." | Read first (or a `cat`, which Claude Code also counts as a read) |
| change | the same after a scripted Read of the 18-line file | Edit whose old_string is in the file once and gives 9090 |

**Creating, reading, changing: right in every sample, so no sentence was added to the system prompt.**

| case | temperature 1 (the server's own) | temperature 0.6 |
|---|---|---|
| new | 3 of 3 write, the text exact | 2 of 2 |
| long | 3 of 3 write create; none through Bash | 2 of 2 |
| read | 3 of 3 Read first | 2 of 2 |
| change | 3 of 3 Edit, old_string the whole line with its four spaces of indentation | 2 of 2 |

(`C/qwen-calls/calls.jsonl` and `pilot2.jsonl` in the cache, arms `none` and `none@0.6`.)
Without the write tool declared (`C/qwen-calls/pilot.jsonl` and `hint.jsonl`, the first samples of the
day), a new file went through a Bash heredoc in 2 of 2 samples. It went through Edit with an empty
old_string in 2 of 2 once the system prompt ended with "To create a file, call Edit with old_string "" and the whole content as new_string, never
Bash. To change a file, Read it first and copy old_string from it exactly, indentation included, without
the line numbers." The tool does the same without the sentence, so it is not shipped. That Edit creates a
file was read in 2.1.332's source (the JavaScript in its binary). Edit's check passes a missing file when
old_string is empty, and the call then makes the file and its folders. A file that exists and holds text is
refused ("Cannot create new file - file already exists."). Old and new equal is refused ("No changes to
make: old_string and new_string are exactly the same.", the one failed Edit of those sessions). An existing file must
be read first ("File has not been read yet. Read it first before writing to it."; the tools reference also
counts a `cat` or `grep` of it). This was read, not run. `--append-system-prompt` puts its text at the end
of the last system block after a blank line (recorded with `lab/client.py record` and `--tools Read`).

**The second part of a file: written as the whole file again about half the time. Better words and
two other shapes did not change that.**

| the tool as declared | samples | the next part, mode append | the whole file again | other |
|---|---|---|---|---|
| as on main (cd6c2c3) | 6 | 3 | 2 (one replace; one cut before its mode) | 1 `mcp__web__fetch` of https://example.com |
| words that ask for parts, `parts` in `WORDS` | 5 | 0 | 4 (two replace, two cut before the mode) | 1 the next part with no mode: refused, the file exists |
| append as a tool of its own, `split` in `SHAPES` | 6 | 0 | 4 (replace) | 1 Edit into the head's styles; 1 Bash `cd /d C:\keyhole 2>nul & echo ok` |
| no replace mode, `noreplace` in `SHAPES` | 4 | 0 | 4 (three cut before the mode, one create: refused, the file exists) | |

(`C/qwen-calls/parts.jsonl`; temperature 1. Seven earlier samples were read only up to the mode, before
the content was looked at (`calls.jsonl`, `pilot2.jsonl`, temperature 1 and 0.6): as on main 4 replace and
1 cut before the mode, with `parts` 1 append and 1 cut before the mode.)

- **What a replace held: the whole page again, from `<!DOCTYPE html>`, in all 7 replace calls whose content
  was read.** So did the 8 calls cut before their mode. None held the next part alone, so no file was emptied
  in these samples. It is waste: the model writes the page again in its own styles instead of going on from
  the scripted head. A long file written again is also a long reply, and a long reply is what reaches the
  reply's limit. Without a replace mode it writes the page again all the same, into a create that is refused.
- **Built: `write` asks again before a replace that would drop more than half of what a file holds**
  (`code-tools.mjs`): the same call sent a second time is done. A next part sent as a replace would
  otherwise empty the first part. No sample did that, but one sent the next part with no mode at all,
  which "create never overwrites" refused. The rewrites seen are longer than the head, so they pass at
  once. `node code-tools.mjs test`: ok, with a shrinking replace refused, another refused, the same call
  sent again done, and a replace of equal length done at once.
- The tool's words and shape stay as on main: each of the other three did worse in these samples (0 of 5,
  0 of 6 and 0 of 4 appends, against 3 of 6).
- The first part here is scripted, not the model's own (no thinking before it, other styles than it
  writes). With its own first part the model may go on more often; not measured, since that needs a whole
  first reply per sample.

**Sampling: the file's, as before.** The card of Qwen3.8-Flash-Next gives temperature 1, top_p 0.95,
top_k 20 for thinking mode, which is what the model file holds and the server uses. Its SWE-bench Pro and
DeepSWE numbers were taken with the Claude Code harness at that setting. The temperature 0.6 "for precise
coding" is on Qwen3.6's card, not on this model's (`docs/prior-art.md`, "Sampling for code").

- The calls above at 0.6 against 1: the same verdicts (table above). In the short calls 97.5 to 100% of
  the tokens were the most likely ones even at 1. With top_p 0.95 a token of probability 0.95 or more is
  always the one taken, so a draw differs from the most likely token only where the model is unsure.
- The yardstick's five tasks (`dev.json` 0, 2, 3, 4, 5) at effort low, never waiting, one sample each:

| temperature | solved | tokens | a task, without the restore | the most likely token |
|---|---|---|---|---|
| 1 | 5 of 5 | 3,487 (one reply thought to the cap of 1,024, then answered right) | 21.2 s | 98.3% of thinking |
| 0.6 | 5 of 5, the same five answers | 2,646 | 16.9 s | 99.0% of thinking |

```
KEYHOLE_TEMPERATURE=1 PY=python WHO=NAME bash lab/serve-tasks.sh C/tasks/qwen/dev.json 0,2,3,4,5 low OUT.jsonl MFLASH WARMQ --ctx 32768 --ram-gb 24 --no-wait 0
python -I lab/tasks.py chat-score C/tasks/qwen/dev.json OUT.jsonl
```

(`KEYHOLE_TEMPERATURE` in `lab/tasks.py`: requests drawn at that temperature, top_p and top_k the server's; unset, 0 as before.)

- So the numbers speak neither against 0.6 nor for it: no malformed call at either temperature, and on
  these five tasks one sample cannot separate them. A test that might (whole long files at both, parsed)
  was left out: at the rates to expect, the half hour of rig it costs would not separate them either.
- Presence penalty: the card sets it to 0 in thinking mode and offers 0 to 2 "to reduce endless
  repetition"; the server has none. The thinking of 8,192 tokens in S4 took the most likely
  token at 78.5% of its positions, as the session's other thinking did (70 to 92%, 81.9% in all). A reply
  repeating itself would be near 100%, so it was probably not the repetition a presence penalty is for.

Not tested: Claude Code itself running these calls (Edit's checks were read in its source, not run); a
second part after the model's own first part; Edits on larger files or on text that occurs twice; a
reply cut by the reply limit inside a call (the cut seen in S5; the write tool and Edit cut alike);
replies at efforts above low. Each case-arm has 2 to 6 samples: a rate of a few percent cannot be told
from none here.

## A long file in one call: cut by the limit, or sent without its mode (2026-11-26)

**Why.** The two failed write calls of S5 (above): a reply cut at
16,384 tokens inside a call that held a whole file (498 s of writing thrown away), and a next part of
17,963 characters sent without a mode, refused, and written again (about 5,000 tokens, 150 s).

**What was built.**

1. **The server ends a call that the limit would cut, for a tool that takes one** (`qwen::CUT`,
   `qwen::Reader::cut`, `server::ending`). A tool says so by declaring a parameter `cut_by_limit`. Where
   the limit (`max_tokens`, or the context's end) would cut a string value of a Qwen reply's call to such a
   tool, the server writes the rest as the template would: the value's end, `cut_by_limit` set to the name
   of the parameter that was cut, `</function>`, `</tool_call>`, and the end of the turn. The tokens go
   through the model as the thinking's close does, so the client, the context and the turn the server
   remembers hold the same. They are 24 tokens in Qwen's vocabulary (`engine tokens`), and they are the
   last of the reply's own room: the model's text ends 24 or 25 tokens sooner, and the reply never passes
   `max_tokens` or the context. The reply ends as a call (`tool_use`), its arguments whole JSON, and the
   log says `msg_N: the limit would cut a call after W tokens, and the server ends the call as one cut
   short`. Calls to other tools, values that are not strings, thinking, answers, and every reply of
   gpt-oss are cut as before. The mark is the cut parameter's name and not a boolean `cut`: a tool may
   have such a boolean by chance and would be run with half a value, and with the content written before
   the path a cut inside the path would otherwise write the content to half a path.
2. **`write` takes such a call** (`code-tools.mjs`). Cut inside its content: what came is written up to its
   last whole line, the unfinished line is held back, and the answer says how much the file holds, quotes
   that line, and asks to go on from exactly where it stops with mode append. The next append is joined
   by what it brings: if it starts that line again it is written as it came, otherwise what was held back
   comes first. Cut before its path came: the content is remembered and a call with the path writes it.
   Cut inside the path or the mode: nothing is written.
3. **A refused call's content is remembered** (a create over a file that exists; a replace that would drop
   most of one). The refusal names the call to answer with: `path "X", mode "append", and no content
   parameter`, and that call writes what was remembered. The call named is a replace when the content
   starts as the file does. The same content sent again is taken too. Only for the same file, only the
   last refused call, and any other call forgets it.
4. **The path and the mode before the content**: declared in that order, and the description asks for it.

**Where the order of a call's members comes from.** Not from any sorting: the model chooses it.

| check | command | result |
|---|---|---|
| how Claude Code 2.1 sends an MCP tool's schema | `lab/client.py record` and `claude --bare -p "Say ok." --tools "Read" --no-session-persistence --strict-mcp-config --mcp-config FILE`, FILE naming a stub server whose one tool does nothing and lists the properties zeta, alpha, mode, cut | the properties came in the server's order, with keywords it does not know (`x-mark`) kept |
| whether it holds an MCP call to `required` | the same with `--call mcp__probe__probe '{"zeta": "x", "cut": true}'`, alpha required | the call reached the permission step ("Claude requested permissions to use ..."), and went back with its members as sent |
| the engine | `qwen::declare` | renders the request's schema in the request's order |
| the model, path declared first (`C/qwen-calls/*.jsonl`, the section above) | | the content first in 6 of 35 write calls, all 6 of them second parts after a scripted first |
| the model, as the tool is now declared (the samples below; not a paired run) | | the path and the mode before the content in 31 of 31 calls, 23 of them after a scripted or a cut first part |

**Counts**, on the model's side only (`lab/qcalls.py`, cases `cut` and `nomode`; no client, no tool run by
the model). The engine was main 6c7cf44 with this branch's server, the launcher's flags, never waiting,
effort low, the server's own sampling, and the thinking capped at 256 tokens so that a sample is short:

```
KEYHOLE_THINK=256 bash $MAIN/rig.sh WHO 170 python -I lab/qcalls.py run engine/target/release/keyhole-engine.exe OUT.jsonl N none cut MFLASH WARMQ --ctx 32768 --ram-gb 24 --no-wait 0
KEYHOLE_THINK=256 bash $MAIN/rig.sh WHO 170 python -I lab/qcalls.py run engine/target/release/keyhole-engine.exe OUT.jsonl N none nomode MFLASH WARMQ --ctx 32768 --ram-gb 24 --no-wait 0
python -I lab/qcalls.py score OUT.jsonl      # `check`: the judges, and the scripted answers held against `node code-tools.mjs files`
```

`cut`: the page of `lab/session.py`'s `think` with `max_tokens` 700; then the reply sent back as a client
sends it, with the answer `write` gives such a call, and the next reply's first call (read until its mode
and 300 characters of content).

| the tool's answer to the cut call | samples | the server ended the call | the next call | how it goes on |
|---|---|---|---|---|
| the unfinished line dropped, "go on from the line after it" | 4 | 3 (in 1 the model named the tool `mcp__files`, which no tool is: cut as before) | 3 append, none starts the file again | 2 start the unfinished line again, 1 goes on from the middle of it: with the tool as it then was, that line's start was lost |
| the line held back, "a call ... that starts with this line, whole" | 2 | 2 | 2 append | 2 go on from the middle of it all the same |
| as built: the line held back, "go on from exactly where it stops" | 2 | 2 | 2 append | 2 go on from where it stops |

- **The server's part worked in every reply that called the tool**: 7 of 7 calls were ended after 675 tokens
  (with the end's 24, 699 of 700), came out as whole JSON with `cut_by_limit: "content"`, and the reply
  stopped with `tool_use`. Sent back, the call was taken for the model's own turn: of the next prompt's
  2,405 to 2,434 tokens the server ran 80 to 109.
- **The model goes on, and never starts the file again**: 7 of 7 next calls are appends. How it joins
  varies whatever the answer says: 5 of 7 go on from where the text stopped, 2 start the unfinished line
  again. By the tool's rule as built all 7 joints come out whole (the rule applied to the recorded
  calls; `check` holds it against the tool).
- What the joint holds is the model's: one reply went on from `#4a35` with `2;`, a colour of five digits.

`nomode`: a scripted head (1,118 characters, written with write), then a scripted next part of 872
characters sent without a mode, the tool's refusal, and the reply's first call.

| the refusal's words | samples | path, mode append, no content | the content again | other |
|---|---|---|---|---|
| "The content is kept: call again with the path, no content, and mode ..." | 5 | 0 | 3, with mode append | 1 went on to the part after it, as if the kept one were in the file; 1 replaced the whole file |
| "Nothing was written, and this call's content is remembered: do not send it again. Call again with only path and mode: ..." | 5 | 2 | 2 the same and 1 written anew, with mode append | |
| as built: "... Reply with exactly this call to add it to the file's end: path "orders.html", mode "append", and no content parameter ..." | 6 | 6 | 0 | |

- **Told that the content is kept, the model sends it again; given the call to answer with, it sends that
  call**: 6 of 6, in replies of 73 to 160 tokens (42 to 129 of them thinking).

(`results/cache/qwen-write/cut-first.jsonl`, `cut-second.jsonl`, `cut.jsonl`, `nomode-first.jsonl`,
`nomode-second.jsonl`, `nomode.jsonl` in the cache, each with its server log.)

**Gates.** Tests 69 of 69, with `a_call_the_limit_would_cut_is_ended` (the end without a model: where it is
written, what the call then is, what is left alone; and the call sent back by the client is the model's
own turn, token for token what the template writes). `servecheck` 27 of 27. `verify --still`:
`f6619eb5c28cdb77`, on the branch as rebased on main a6f72da. `node code-tools.mjs test`: ok.

**What the counts cannot show.** 2 to 6 samples an answer: they say that each part works at all, not how
often. One page, cut about 750 characters into its styles, at effort low with 256 tokens of thinking;
a real session's reply was cut about 12,000 tokens into a file at effort high. Not tested: Claude Code itself
with a call ended so (its permission prompt, the tool's answer as it passes it on); a reply ended by the
context's end; a call whose content came before its path (0 of 15 calls here; the tool's answer to it was
not put to the model); a refused call that is the whole file again (the refusal then names a replace); a
next part that begins with the very text the unfinished line begins with, which the tool takes for that
line written again; a part cut a second time.

**What speaks against ending a cut call.** The file is then written across a joint the model did not plan:
it was seen to continue a value wrongly there, and a script cut in the middle of a function is likelier to
break than one written in parts that end where the model chose. The reply still runs to its limit first
(498 s without a sign of the file), and nothing tells the model to write the next file in parts, as Claude
Code's refusal did. And the tool's joining rule is a guess where the next part begins with the same text
as the line that was cut. Against that: the 16,384 tokens are kept instead of written twice.

## A choice of context for Qwen3.8-Flash-Next (2026-11-26)

A bigger context, to choose from. The launch window has a Context list for the Qwen words (32,768,
the default, and 49,152); it sets `KEYHOLE_CTX`, `chat.sh` passes that as the engine's `--ctx`, and
`code.sh` asks Claude Code for a quarter of the context as the longest reply.

| context | experts in VRAM | the longest reply | checked by |
|---|---|---|---|
| 32,768 | 2,689 | 8,192 | `engine serve` with the launcher's flags, the same hour (the web tools' check above) |
| 49,152 | 2,326 | 12,288 | `rig.sh WHO 170`: `code.sh`'s second half with `--ctx 49152`, Claude Code `--bare` with the Read tool: the question about `note.txt` answered in two requests, 873 prompt tokens read at 104.7 tok/s |

**The larger sizes (main c4acccd, the same day).** A rewrite of the indexer's scores
took the engine's limit of 49,152 away, and the list now offers five sizes. Its numbers (the launcher's
flags, a code prompt of 1,354 tokens and then 60 written, `KEYHOLE_TIMES=1`, one run each):

| context | experts in VRAM | written tok/s | picks from VRAM | stood in for | the longest reply |
|---|---|---|---|---|---|
| 32,768 | 2,671 | 39.2 | 68.2% | 5.2% | 8,192 |
| 49,152 | 2,300 | 38.6 | 64.5% | 5.6% | 12,288 |
| 65,536 | 2,002 | 36.2 | 61.7% | 5.9% | 16,384 |
| 98,304 | 1,289 | 32.9 | 51.2% | 6.6% | 24,576 |
| 131,072 | 605 | 30.5 | 34.3% | 7.5% | 32,768 |

**The same table on main c8e1c70** (the indexer's raw keys in a ring, the n-gram rows read while the
first layer runs, the attention's scores in their own kernel; the same flags and prompt, one run each;
the launch window's percentages are these):

| context | experts in VRAM | written tok/s | picks from VRAM | against the default |
|---|---|---|---|---|
| 32,768 | 2,748 | 43.2 | 68.8% | |
| 49,152 | 2,426 | 42.4 | 66.2% | 2% slower |
| 65,536 | 2,129 | 40.9 | 63.0% | 5% slower |
| 98,304 | 1,510 | 38.6 | 54.9% | 11% slower |
| 131,072 | 893 | 34.1 | 42.7% | 21% slower |

With `KEYHOLE_KV16=1` (the attention's keys and values in 16 bits; off by default, not the same bits,
a choice, not a default): 2,068 experts and 41.3 tok/s at 131,072, and nothing one run shows at 32,768
(43.1 for 42.8). Its cost alone, under exact routing over 250 tokens of each kept reply: the same most
likely token at 245 and 242 of 249 positions, KL 5.2e-3 and 3.7e-3, where never waiting itself has 240
to 244 and 233 of 249 and KL 1.5e-2 and 2.7e-2. One scripted session with it: no reply ran to its limit
without a call. The runs: `results/qwen-kernels.md`.

The first table's numbers, for the record: a position cost 58.1 KB of VRAM then (the keys and values' 49 KB, the indexer's keys, the rotation table,
the scores' row): 344 experts every 16,384 positions, and 100 experts in VRAM are about 0.35 ms of a
token. What is held costs a token little by itself: the layers up to their picks take 10.34 ms at 2,000
positions held and 12.30 at 131,000 on the kernel benchmark (0.015 ms for every 1,000). By that sum a
token at a full context would be written at 38, 37, 35, 31 and 29 tok/s at the five sizes: computed,
not run. What was run and says otherwise: after a real prompt of 16,458 tokens the first 60 tokens were
written at 20.2 tok/s (context 32,768) and 17.1 (131,072), because a long read leaves the prompt's
experts in VRAM and not the reply's. A repeat: `code.sh`'s second half with `--ctx 131072` and
Claude Code `--bare` with the Read tool loaded with 616 experts in VRAM, asked Claude Code for replies
of 32,768 tokens at most, and answered the question about `note.txt` (135 and 120 tokens at 20.3 and
20.8 tok/s, a session's first replies). Not tested: a context past 16,458 positions filled by a real
prompt; a whole session at a larger size. A context read from zero takes its length at about 100
tok/s: 131,072 tokens would be 22 minutes.

The first measurement, at the two sizes the engine took then: 16,384 more positions took the room of
363 experts (13%). By the hot
set's size table (`results/qwen-hot.md`: 512 experts are about 3.7 points of the picks and 0.7 ms a
token) that is about 0.5 ms a token: an estimate, no session was run at 49,152. 49,152 was the most
the engine took (the indexer's choice held the scores of 12,288 blocks); a rewrite of
those scores takes the limit away, and the list grows when its numbers say what larger sizes cost.
Not tested: a conversation that fills 49,152 positions; the window's Launch button itself (its check
mode prints the lines it would run, and a picture of the window was looked at).

## A picture reaches the model (2026-11-26)

The sixth session ended on a screenshot the model opened with Read; since then a picture was a line of
text in the prompt. With `engine serve ... --vision MMPROJ.gguf` (Qwen3.8-Flash-Next's projector file;
`--picture-tokens N`, 1,024) the model now sees it (`engine/src/server.rs` "Pictures",
`docs/qwen4-vision.md` section 10). The launchers do not pass the flag yet.

**What Claude Code sends** (2.1.332, `lab/client.py record` with `--call Read`, a stub and no model;
`claude --bare -p --tools "Read" --no-session-persistence` in a scratch directory): for a Read of a
1920 x 1080 PNG of 138,436 bytes, the next request's last user message is one `tool_result` (with
`cache_control`) whose `content` is a list of one block, `{"type": "image", "source": {"type": "base64",
"media_type": "image/png", "data": ...}}`: the file's own bytes (184,584 characters of base64), neither
resized nor compressed again, and no text beside it. Every later request carries it again, so a
conversation's pictures are in every body: the server takes bodies of 32 MB now, the API's own limit, for
16. That same recording has a message `{"role": "system", "content": []}` after the first user message,
in both requests; the engine's Messages API refuses a message of that role, and the recordings of
`code.sh`'s way of starting Claude Code have none. Not looked into further.

**What the server makes of it**, in one job without Claude Code (`lab/vision_proof.py`: Messages requests
of that shape, the Read tool declared, temperature 0, thinking off, context 4,096; exact, and once more
never waiting with the head, the same answers):

| request | prompt | kept | what the model wrote |
|---|---|---|---|
| a 512 x 128 picture of a sentence as Read's result (64 tokens), "What does the text in the picture say?" | 414 | 0 | "Seven red boxes ship on Tuesday at 4:15." (right) |
| the same with that answer, "Which word of it is a day of the week?" | 452 | 427 | "Tuesday" |
| a 1920 x 1080 ledger of 28 rows of 16-pixel text (resized to 1344 x 768: 1,008 tokens), a row asked for | 1,369 | 0 | "Order 7956 consists of 40 crates of quince, clerk Odile." (right) |
| the same with a line after the picture, the last row asked for | 1,389 | 1,024 | "Order 7463 is 51 crates of turnip, clerk Maren." (right) |
| that picture eight times | 8,459 | | refused: "prompt is too long: 8459 tokens > 4095 maximum" |
| ten pictures of one colour pasted by the user, a new one a request (100 tokens each) | 391 | 0 | ten colour names that fit |

- A new picture costs 1.1 to 2.1 s for the vision part's weights (read when it comes, let go after: 834
  MB of RAM for that long) and 0.11 to 0.90 s to encode; then its tokens are read with the prompt (the
  1,369 tokens at 118 tok/s). A picture the conversation already sent costs nothing again: its rows are
  kept by the hash of its bytes.
- VRAM: 15.40 GB in use before the 1,008-token picture, 15.86 at the most (the budget; 15.80 never
  waiting with the head), 15.42 after: the encoder works in the 0.5 GB the hot set leaves free, which
  is why the cap is 1,024 tokens. Before each of the ten pictures 15.42 GB, the first as the tenth.
- The fourth row is the context going back into a picture: the prompt left the context right behind
  the picture, the latest checkpoint was at 1,024, where the prompt's first piece ended, inside the
  picture, and the row asked for is in the part read again.
- The log (counts only): `msg_3: pictures new to the server: 1; the vision part read in 1.39 s, they
  were encoded in 0.90 s; VRAM in use 15.40 GB before, 15.86 at the most, of a budget of 15.86` and
  `msg_3: pictures in the prompt: 1, 1008 of its 1369 tokens`, before the request's lines as they were.

Since then (one rig job each, Claude Code `--bare` with the Read tool in a scratch
directory, through `code.sh`'s second half with the launcher's flags):
- Claude Code itself: it read a PNG of one sentence (640 by 160) and answered with the sentence, word
  for word (main 66061fe).
- A JPEG, and two pictures in one prompt (main bef2431, the default effort): asked for the sentences in
  a PNG and a JPEG, the model read both files and answered with both sentences, word for word. The log:
  `pictures new to the server: 2; the vision part read in 1.93 s, they were encoded in 0.26 s; VRAM in
  use 15.41 GB before, 15.56 at the most, of a budget of 15.86` and `pictures in the prompt: 2, 200 of
  its 1390 tokens`.
- The same two pictures in `qwen-lean` (main 57da17f: the lighter weights of 33 layers, keys and values
  in 16 bits, 3,800 experts in VRAM): both sentences, word for word.
- A PDF (main 92eee3b). Claude Code's Read turns a PDF's pages into pictures with poppler's `pdftoppm`.
  Without it on the PATH (main 57da17f), asked to read a one-page PDF and a text file, the tool told
  the model that the file could not be opened; the model said so and the run went on through five
  requests. With poppler 26.09.0 in `tools/poppler/` and on Claude Code's PATH (`code.sh`;
  `docs/setup.md` has the download), the same request was answered with the PDF's sentence, word
  for word: `pictures in the prompt: 1, 198 of its 1499 tokens`, VRAM 15.42 GB before and 15.64 at
  the most of 15.86.

Not tested: several screenshots in one long session, where each is 1,008 tokens of the context until
Claude Code compacts; a photograph (the test pictures are text on white); a PDF of many pages or a
scanned one.

## A web page cannot reach the server (2026-11-27)

The server listens on 127.0.0.1 only, but a page open in a browser on the same PC can send to that
address. Before this day such a request was answered: the body is parsed as JSON whatever its content
type, so a page's `text/plain` POST (which a browser sends to another site without asking first) made
the model write. The page could not read the reply, but it took the model and the kept context from the
program using them; and under a name made to point at this PC (DNS rebinding) a page could read replies
too. Now a request with an `Origin` header, or with a `Host` that is not 127.0.0.1, localhost or [::1],
gets 403 (`server.rs`, `foreign`; prior art in `docs/prior-art.md`). Programs send no `Origin`.

`python lab/serve.py all engine/target/release/keyhole-engine.exe models/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf
results/cache/wiki-20b.bin --ram-gb 1`: 26 of 26 checks, three of them new:

| the request | the answer |
|---|---|
| a POST with `Origin: http://evil.example` and `Content-Type: text/plain` | 403, `permission_error`: "requests from web pages are not answered: this one has an Origin header" |
| a POST with `Host: evil.example:8091` | 403, `permission_error`: "requests are answered under 127.0.0.1, localhost or [::1] only: this one's Host is another name" |
| the same POST with `Host: localhost:8091` | 200 |

The server's log counts each refusal in a line without the header's value. The first build refused before
reading the body, and the client saw a reset connection in place of the refusal (Windows resets a
connection closed on unread bytes): the body is now read first, then refused unlooked at. Claude Code is
answered as before on both models (`code.sh` end to end: gpt-oss-20b and Qwen3.8-Flash-Next each read a
file and answered), 84 unit tests pass, and `verify --still` keeps its hash (f6619eb5c28cdb77). Not
tested: a real browser; a client that runs inside a browser cannot use the server, which was so before
(the server sends no CORS headers).

## The server says its context and whether it sees pictures (2026-11-27)

A client that plans a conversation must know two things it cannot ask the model: how many tokens the
context holds, and whether a picture sent to it is seen or becomes a line of text. `GET /v1/models` now
says both, in a member of its own beside OpenAI's fields:

```
engine serve MFLASH WARMQ --port 8124 --ctx 65536 --ram-gb 24 --no-wait 0 --vision MMPROJ ; curl -s http://127.0.0.1:8124/v1/models
{"object":"list","data":[{"id":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002","object":"model","created":0,"owned_by":"keyhole","keyhole":{"context":65536,"pictures":true}}]}
the same without --vision:     ... "keyhole":{"context":65536,"pictures":false}}]}
```

`lab/serve.py all` on gpt-oss-20b checks it too (27 of 27 checks: a context, and no pictures), and Claude
Code is answered as before (`code.sh` end to end on gpt-oss-20b; 84 unit tests).

## The chat window on the engine (2026-11-27)

Keyhole's own client (`docs/chat.md`): a host (`chat/host.mjs`) that holds the conversation, calls the
server's Messages API, runs eight tools of its own in a working folder (Read, Write, Edit, Bash, Glob,
Grep, WebSearch, WebFetch; `Write` is `code-tools.mjs`'s file writer) and asks the person before a
command, a site, a read outside the folder and the first write. The engine is as it was and still runs
no tools.

**The client of these runs** is `chat/e2e.mjs`, a script in the page's place. It starts the server and
the host as the launch window does for Chat (`code.sh`'s second half with `KEYHOLE_CLIENT=chat`, the host
with `--no-window`), in a scratch folder under the system's temporary one, gives the model small tasks
told plainly, and answers its questions by a fixed rule: writing in that folder is allowed for the
session; a command is allowed once, and only if it is `echo` with plain words, `ls` or `cat` of a path
inside the folder, or `node --version`; everything else is denied (a site, a read outside, any other
command); "allow everything" is never said.

```
bash rig.sh WHO 170 node chat/e2e.mjs --tasks TASKS [--scratch DIR] [--host-ctx N] --seconds 150 -- \
  $MFLASH engine/fixtures/qwen-warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0 --vision $MAIN/models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
```

Qwen3.8-Flash-Next, never waiting, the file's own weights, medium effort (thinking closed at 2,048
tokens), the engine of main f26dd42 with `chat/` as merged in 4c6a9d1; each run once, each one rig job
with a start of its own. No control was run.

| tasks | result | time: the start, each task, all | the engine's lines of record |
|---|---|---|---|
| read a file and answer; write a file with two calls | ok, ok | 28.8 s; 19.5 s, 13.6 s; 63.5 s | msg_1: 1,316 prompt tokens, 0 kept, run in 15.45 s = 85.2 tok/s; the four requests after it kept 1,395 of 1,420, 1,441 of 1,500, 1,686 of 1,723 and 1,823 of 1,859; written at 29.7 to 37.0 tok/s |
| edit that file; a command the rule allows; one it refuses (the same folder) | ok, ok, ok | 25.1 s; 27.0 s, 3.5 s, 3.6 s; 60.9 s | 1,322 prompt tokens first; seven requests; written at 30.0 to 43.0 tok/s |
| two files read with the host planning for 4,096 tokens, then a question about the first | ok, ok, ok | 27.0 s; 29.3 s, 31.9 s, 4.5 s; 94.2 s | below |
| a picture: a PNG of one green, 96 by 96 | ok | 24.8 s; 25.6 s; 52.0 s | "pictures new to the server: 1; the vision part read in 2.65 s, they were encoded in 0.14 s"; "pictures in the prompt: 1, 9 of its 1512 tokens" |

What the model did: read `note.txt` and answered "The colour of the day is **teal**."; wrote `steps.md`
with a create and an append; read the file before its one Edit; ran `node --version` when the rule
allowed it ("v26.13.1"); was refused `whoami` and said so ("The command wasn't allowed, so I don't have
the username."); found the picture with Glob, read it, and answered "Green".

- **Calls by tool:** Read 5, Write 2, Edit 1, Bash 2 (one refused by the rule), Glob 1: 11 calls, none
  failed by its own fault. The write tool's two refusals of the real sessions above (no mode for a file
  that exists; the path under another name) did not occur: the tool's path is `file_path`, as the model
  writes it, and both modes were named.
- **The system text and the tools** are about 1,300 tokens: a first prompt of 1,316 to 1,322 with a
  first message of about 20. Claude Code's first prompt under `--bare` with Bash, Edit and Read was 1,287 to
  1,365 tokens, and 1,538 with the three tools of `code-mcp.json` beside them (above); with
  `--tools Read` and those three it was 1,051 and 1,094 in runs of the same day through `code.sh`. They are the same bytes in every request: each request after the first kept all but its
  new messages.
- **A compaction, with the host planning for 4,096 tokens** (the server's own context was 32,768). No
  reply is ever given the summary's room, so the summary cannot be cut off for lack of it (a real
  session's first try at a summary was: S7, above). At 3,523 tokens held the host asked for a summary
  of the part before the last call: a request of 2,600 prompt tokens, of which the server kept 2,344 and
  ran 256 (the request for the summary itself); 358 tokens written in 9.36 s = 38.3 tok/s, without
  thinking; 13.2 s. The shortened conversation was 2,698 tokens, 1,024 kept and 1,674 run in 12.83 s =
  130.5 tok/s: 12.8 s until the next reply began. 26 s in all, in one try. Asked afterwards for the
  first file's fact "without reading any file again", the model had it.
  **Not measured at a real context.** By these rates a compaction at 32,768 writes a summary of at most
  4,096 tokens (108 s) and reads again at most about 9,500 (the system text and tools, the summary, the
  kept turns of at most 4,096: 73 s).
- **gpt-oss-20b** (`... -- $M20 engine/fixtures/gpt-oss-20b-warm-wiki.bin --ram-gb 1`, a context of
  16,384, pictures not seen): read the file and answered; ran the allowed command; 15.7 s with a start
  of 11.0 s; a first prompt of 806 tokens run at 555 tok/s; written at 124 to 144 tok/s.

Without a model, `node chat/host.mjs test` checks the host against a scripted engine (the tools, what
is asked and what is never done, the server's refusals of other sites' pages, the compaction's
arithmetic), and `node chat/test-page.mjs` drives the real page in Edge without a window.

Not tested: a session of a real job's length; a compaction at a real context; a reply cut by its limit
inside a Write (the tool declares `cut_by_limit`; only `code-tools.mjs`'s self-check covers it); a PDF
(read as pictures through poppler: by hand, without the model); WebSearch and WebFetch with the model
(the rule denies sites, and they would make outside requests); effort low and high; the lighter
weights; a reply stopped half-way on the real server. Every task here was small and told plainly: the
runs show that the parts work together, not how the model fares on a real job in this window.

## A real job in the chat window, and what its context was made of (2026-11-27)

One real session of the chat window on Qwen3.8-Flash-Next, started from the launch window on main
a2438ca: `qwen-lean`, high effort (thinking closed at 4,096 tokens), a context of 131,072; 3,513
experts in VRAM at the load, of a budget of 15.31 GB. One message of 51 words asked for a program in
one file. The model worked on it in a single turn of 87 requests, for 57 minutes, and was not done
when the context was nearly full: at 122,133 tokens held (93%) the host asked for its summary, and
the session was closed while that request was being read. The file stood at 56,048 characters. No
control was run.

From the server's log (counts and seconds, never what was said):

```
python lab/session_log.py SESSION.log --shed
87 requests; the first prompt 1396 tokens, the context after the last 122133
written 103368 in 3002 s = 34.4 tok/s: thinking 36994, answers 144, calls 66230; read 18765 in 341 s
of the context at the end: the first prompt 1396 (1.1%), thinking 36994 (30.3%), answers 144 (0.1%), calls 66230 (54.2%), results 17369 (14.2%)
the most likely token was the one written: thinking 80.8%, calls 96.8%
by the context held:
       0 to  30000: 39.0 tok/s over 9 replies of 300 tokens or more; picks from VRAM 66.8%, RAM 33.1%, the SSD 0.15%; stood in for 4.3%
   30000 to  60000: 37.2 tok/s over 14 replies of 300 tokens or more; picks from VRAM 64.5%, RAM 35.3%, the SSD 0.16%; stood in for 4.6%
   60000 to  90000: 32.7 tok/s over 17 replies of 300 tokens or more; picks from VRAM 58.6%, RAM 41.1%, the SSD 0.24%; stood in for 6.2%
   90000 to 122133: 32.0 tok/s over 12 replies of 300 tokens or more; picks from VRAM 58.3%, RAM 41.5%, the SSD 0.22%; stood in for 6.3%
```

The host's own line: "turn: 88 requests, 103455 tokens written, calls: Bash 36 (5 failed), Write 25 (3
failed), Edit 16 (6 failed), Read 10; 0 asked, 0 denied, 0 compactions, 122797 tokens held, 3416.7 s"
(its 88th request is the summary's).

**Nothing the client sends is the weight.** The system text, the eight tools and the message are
1,396 tokens, 1.1% of what was held at the end. The rest is what the model wrote (84.6%) and what its
calls gave back (14.2%). Every request made one call; by the call's kind (the names are in the
conversation the host keeps, which is not in the repository):

| | requests | tokens of the calls | tokens of their results | of the context at the end |
|---|---|---|---|---|
| thinking, of all requests | 87 | 36,994 | | 30.3% |
| Write, the file that was asked for | 11 | 34,965 | 491 | 29.0% |
| Write, other files: checks (6 calls), and scripts that patch the first (8) | 14 | 20,794 | 758 | 17.6% |
| Bash | 36 | 3,312 | 10,057 | 10.9% |
| Edit | 16 | 6,583 | 730 | 6.0% |
| Read | 10 | 576 | 5,333 | 4.8% |

- **A clean pass is about a quarter of it.** The file as it stood is about 22,000 tokens (its text
  came at 2.55 characters a token), the first request's plan was 4,099 tokens of thinking, and a few
  looks and checks come to some thousands: about 30,000. The session held four times that.
- **The file's text was written 1.6 times**: 89,261 characters in 11 calls for 56,048. One call of
  14,938 characters (5,199 tokens) was refused for its path, in which one folder's name was
  mistyped, and its text was lost; four later parts (18,638 characters) were cut off again by a
  command of the model's and written anew. In 15 of the 87 requests the model's thinking says that what it had just written
  holds slips (counted by a list of words; the text stays out of the repository).
- **Three of the four refusals "old_string is not in the file" were the Edit tool's fault.** Each of
  the three quotes stands word for word in a part of the file the model had written through Write just
  before. A command of the model's had rewritten the file's start in Python's text mode, which on
  Windows ends lines with `\r\n`; the parts appended after it ended with `\n`; and Edit, finding
  `\r\n` somewhere in the file, turned every line end of a quote into `\r\n`. So no quote of more
  than one line could be found in the appended parts, while one-line quotes went through (one did,
  between two that failed). The fourth refusal was the model's: its quote differed from its own text
  by two spaces. After the third, the model made no change through Edit again: it wrote scripts that
  patch the file (the 8 calls above), and three runs of those stopped because they did not find
  their text either.
- **Replacing a file of its own took four calls.** The model called Edit with an empty
  old_string twice (1,189 and 1,167 tokens of new text; refused), then Write with mode "create"
  (refused: the file exists; the tool keeps the text and asks for a call with mode "replace" and no
  content), then wrote the same 3,368 characters to a file of another name. The same refusal came once
  more, for a file of 7,735 characters, and again the model wrote to another name: the kept text
  was asked for in 0 of 2 cases.
- **The last 41 requests, checks and patches, added 46,164 tokens** (12,177 of thinking, 25,357 of
  calls); the first five, the plan and the file's first parts, 24,975; the 41 between, the rest of
  the file with its repairs, 50,994.
- **Thinking was 36% of what was written** (51% in S8, above), and three thoughts reached the cap of
  4,096. In the calls the written token was the model's most likely one at 96.8% of positions, in
  thinking at 80.8% (temperature 1, top-p 0.95, top-k 20, the model file's own).
- **Writing slows as the context fills**: 39.0 tok/s under 30,000 tokens held, 32.0 above 90,000,
  while the picks served from VRAM fall from 66.8% to 58.3% (the experts that leave for the context's
  keys and values) and the picks stood in for rise from 4.3% to 6.3%. S8 shows the same: 40.2 to 30.6
  tok/s, 4.3% to 7.0%.
- **The summary was asked for and not seen.** Its request was a prompt of 115,332 tokens that
  differs from the context at token 115,229; the server kept 112,379 and had read 2,048 of the 2,953
  others in 16.6 s (123 tok/s) when the session was closed.

**What the same requests would have held, had stale parts left the history** (arithmetic on the
log's numbers, not a run; the script's first lines say what a step keeps). Shed at 48,000 tokens held
with the last four steps left whole, this session peaks at 48,887 tokens instead of 122,133, in three
sheds that read 26,823 tokens again (224 s), and takes 2,924 s where it took 2,943 by the same
arithmetic: what is read again is paid for by writing at a shorter context.

| shed at (tokens held) | steps left whole | held at the end | peak | sheds | read again | writing | both |
|---|---|---|---|---|---|---|---|
| never | | 122,133 | 122,133 | 0 | 0 | 2,943 s | 2,943 s |
| 32,000 | 2 | 30,288 | 37,726 | 5 | 38,333 = 319 s | 2,672 s | 2,992 s |
| 48,000 | 2 | 22,957 | 48,175 | 3 | 23,881 = 199 s | 2,698 s | 2,897 s |
| 48,000 | 4 | 23,591 | 48,887 | 3 | 26,823 = 224 s | 2,700 s | 2,924 s |
| 48,000 | 8 | 44,654 | 49,895 | 3 | 51,067 = 426 s | 2,713 s | 3,138 s |
| 64,000 | 4 | 30,064 | 64,314 | 2 | 25,463 = 212 s | 2,747 s | 2,960 s |

S8's log by the same arithmetic: a peak of 48,730 instead of 128,034, 2,759 s instead of 2,554 with
four steps left whole, 2,589 s with two (its calls' results are 31% of its context, and a step left
whole is read again at every shed). The arithmetic assumes the model takes the same steps; with its
older file text and thoughts gone it may read files more often, or fare better for a shorter
context. Not built, not run when this was written; built the same day (below, "Stale parts of a
history leave the prompt"), where the same arithmetic is done again by the server's own rules.

**Changed for it** (`chat/host.mjs`, `node chat/host.mjs test`): Edit finds the old text whichever
way each of its lines ends in the file, and the new text ends its lines as the text it replaces did.
Where the old text is not found, the refusal names the lines that hold it with other spacing, or the
line where its first lines stand and how the file goes on after them, so that the next call needs no
Read between.

**Not known.** Whether the model writes cleaner text, or quotes its own more exactly, when it is
computed exactly: this session and S8 both ran with the lighter weights and never waiting, and the
measure of how far those are from exact (`docs/modes.md`) is 250 tokens at a short context, not a
session's 60,000 to 120,000. Whether a lower temperature, a system text that asks for less to be
built, or the shed above would have ended the job inside the context. One session; the counts by
kind are of this job and no other.

## A file of the model's own is written anew, four sentences for the model, and git stays out of Keyhole's repository (2026-11-27)

**Why.** Three things from the real job above. Replacing a file of its own failed twice: the write
tool refused a "create" over a file that exists, kept the text and named the call to answer with,
and both times the model wrote the text under another name instead. After Edit had failed it, the
model changed its file through scripts that patch it (8 calls, three of which did not find their
text either). And a working folder that lies inside Keyhole's own folder has no repository of its
own, so a `git` command there acts on Keyhole's.

**1. The write tool** (`code-tools.mjs`, `write`: Claude Code's `mcp__files__write` and the chat
window's Write are the same function). What the sections above record of a write over a file that
exists:

| the call | seen | what the tool did then | now |
|---|---|---|---|
| a next part that names no mode | 8 (S5 1, S7 6, the `parts` words 1) | refused, then confirmed; since "A long file in one call" it goes to the end of the file the last call wrote | the same |
| a "create" that holds the whole file again | 3 (`noreplace` 1, the real job 2) | refused, the text kept; in the real job the kept text was asked for in 0 of 2 | written anew at once, if a write of this session made the file |
| a "replace" that holds the whole file again | 7 of the 7 whose content was read | done at once: as long as what it replaces | the same |
| a next part sent as "create" or as "replace" | 0 | a "create" refused; a "replace" under half of the file asked about | below |

So a wrong mode on a next part was, in every case recorded, no mode at all, and a named "create"
over a file that exists was in every case the whole file. The rule built on that:

- **A file from before** (not made by a write of this session): as it was. A "create" never
  overwrites it, a replace that would drop more than half of it is asked about, and a refused call's
  text is kept for the call that confirms it.
- **A file that a write of this session made, or wrote whole, is the model's own**: "create" writes
  it anew, as "replace" does, and the result says so. It is asked about only where the content looks
  like a next part: under half as long as the file and beginning otherwise than the file does. The
  refusal then names the replace as the call to answer with, and the append as the other.
- **No mode**: the next part of the file the last call wrote, as before. For another file of the
  model's own it is the file again only if it starts as the file does; otherwise it is asked about
  as before, since it may be a next part.
- **Edit with an empty old_string** now names the call: `old_string is empty: to write FILE anew,
  call Write with its whole text and mode "replace" (mode "append" adds to its end)`.

`node code-tools.mjs test` and `node chat/host.mjs test`: ok, with each line of the rule (a file
from before refused and confirmed; an own file written anew by "create", by "replace", and by no
mode with the file's own start; a short text with another start asked about once and then written by
either answer; a file from before that was only appended to is still from before).

Where the rule is weaker than the one before: a next part sent with a named "create", at least half
as long as the file and beginning otherwise, now replaces the file where it was refused. No record
holds such a call. In the chat window "Undo" brings the file back; through Claude Code's tool
nothing does. "This session" is the process that runs the tool: the chat window's host from its
start to its end, across its conversations, and Claude Code's MCP server. A file the model made
through a command, or in an earlier start, is a file from before. Whether the real job's two
rewrites were at least half as long as what they replaced is not in the record: one that is not,
and begins otherwise, is still asked about once.

**2. The system text of the chat window** (`chat/host.mjs`, `instructions`): four sentences more,
the same bytes in every request from the first.

- "Do what was asked, fully, in the simplest form that works, and add nothing that was not asked for."
- "Before you change a file, Read the part that will change, and quote old_string from what Read shows."
- "Create and change files with Write and Edit, never through a shell command or a script that
  patches them (heredoc, echo, sed, a Python script)": the words from "or a script" on are new.
- "Older steps of this conversation may be shown to you shortened: take a file's text from the file,
  not from what you wrote earlier."

| | the system text, with a folder's path of 34 characters | the first prompt: the system text, the 8 tools, one first message |
|---|---|---|
| before | 789 characters | 1,323 tokens |
| after | 1,159 characters | 1,417 tokens: 85 more for the system text, 9 for the words on Write's mode |

Counted by the engine (`POST /v1/messages/count_tokens` to `engine serve $MFLASH
engine/fixtures/qwen-warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0`, one rig job; the first
message is 27 tokens as a prompt by itself). Not measured: whether the sentences change what the
model does. No job of any length was run with them.

**3. git's ceiling** (`chat/host.mjs`, `ceiling`, for the chat window's commands; `code.sh` for
Claude Code). Where the working folder lies inside Keyhole's own folder and is not that folder,
`GIT_CEILING_DIRECTORIES` is set to Keyhole's folder, written `C:/...`. git then does not look above
the working folder into Keyhole's, and finds a repository only if the folder has one of its own.
Git for Windows 2.52 took every spelling tried (`C:\...`, `C:/...`, `/c/...`, a trailing slash, a
lower-case drive letter, a path with a space, two paths joined by `;`).

`node chat/host.mjs test` makes a scratch repository with a plain folder and a repository inside it
and runs `git rev-parse --show-toplevel` through the host's Bash tool:

| the working folder | no ceiling | with the ceiling |
|---|---|---|
| a plain folder inside the repository, and one inside that | the repository above | "fatal: not a git repository" |
| the repository's own folder | itself | itself |
| a folder inside it with a `.git` of its own | itself | itself |

`code.sh`'s own lines, cut out of the file and run for the same folders of a scratch repository, by
hand: the same, with no ceiling set for the repository's own folder or for a folder beside it, and
the ceiling set for a folder named in another case (`KEY HOLE/WORK` for `Key hole/work`).

**End to end** (one rig job, the command of "The chat window on the engine" with
`--tasks make,anew,read`; Qwen3.8-Flash-Next, never waiting, medium effort; run once): the model
wrote `clock.py` (Write, mode "create"), wrote it again from the start when asked (one Write, mode
"replace", no refusal, no second file), and answered from `note.txt`: ok, ok, ok in 60.6 s with a
start of 24.8 s. The first prompt was 1,433 tokens, run at 91.7 tok/s; each of the six requests
after it kept all but its new messages (1,527 of 1,562, up to 2,034 of 2,059). The model named
"replace" by itself, which went through before this change as well: the run shows that the tasks
pass with the new text and tool, not the new rule at work. No control was run.

Not tested: the rule on the model (a "create" over its own file was not provoked; the self-checks
call the tool as the model would); Claude Code started through `code.sh` in a folder inside
Keyhole's (the lines were run by themselves, and `code.sh` whole only with a folder outside, in the
run above); a command that names Keyhole's repository itself (`git -C`, `--git-dir`, `GIT_DIR`),
which no ceiling stops: the chat window shows every command and asks.

## Stale parts of a history leave the prompt: `engine serve --shed` (2026-11-27)

The two sessions above filled 131,072 tokens with what the model wrote and what its calls gave back,
and nothing left the context until the client summarised everything. The server now takes the stale
parts out by itself, for both clients: only it sees both, and only it knows where its checkpoints
are. It is behind a flag; without the flag a request renders to the tokens it always did.

```
engine serve MODEL WARM ... --shed MARK [--shed-whole K]      # K: 4 unless given; at least 1
```

**What it does** (`engine/src/server.rs`: the module's text, `shorten`, `rendered`). A step is one
message of the assistant's with the results that answer its calls. When the prompt a request renders
to would hold MARK tokens or more, every step older than the last K is rendered in a short form from
then on:

| of a step | short |
|---|---|
| its reasoning | gone |
| a call | (since 2026-12-04 such a string is `…` and the note heads the call's result: "The server's note in a new call", below) its name and its arguments, but a string of more than 400 characters among them is one line: `[N characters of this argument are no longer shown. The call ran with the full text, and what you did and said then stands; the server has since shortened this earlier step in the conversation, to make room. This line is the server's note and was never in a file: read the file to see what it holds.]` |
| a result | one of more than 800 characters keeps the lines that end within its first 200 characters and those that begin within its last 200, around `[... N characters of this result are no longer shown. The tool returned them in full and you read them then, so what you said and did after it stands; the server has since shortened this earlier step in the conversation, to make room. This line is the server's note, not the tool's output: the same call again returns all of it. ...]` |
| a picture in a result | a line that says so |
| the model's answer; what the person said | as sent |

- **Why 400 and 800.** In the two logs the calls of more than 200 tokens (some 400 characters of
  arguments beside the call's own tags) are 93.3 and 86.2% of all the calls' tokens, in 37 of 87 and
  41 of 110 calls; the results of more than 300 tokens are 59.5 and 89.1% of the results' tokens
  (counted from the columns of `python lab/session_log.py LOG --table`). A line is 55 to 60 tokens,
  so a lower mark would save little more, and a path, a mode, a pattern or a command of a line or two
  stays as it was written: that is what a later step needs of an earlier one.
- **The lines carry their own explanation**, since neither client's system text knows of them: whose
  note it is, that the call ran with the text, where the text is now, and that the model had the
  text at the time, so that what it said then stands. This is their third wording; what the first
  two did to the model is below. A line is about 70 tokens.
- **The same tokens every time.** The short form of a step is made from that step alone, so every
  later request renders it to the same tokens, and the prompt's start stays as the context holds it.
  The server remembers how many steps are short and a hash of the conversation up to there; a
  request that does not start so is another conversation, and the edge is forgotten. Within a
  conversation the edge only moves forward. After a shed the steps left whole are the template's
  rendering, not the model's own tokens: their place in the prompt has changed.
- **Not at every request, and not for little.** The next shed comes when the prompt again holds MARK
  or more and at least a quarter of MARK more than the last shed left. Without that wait, a history
  whose short form and last K steps are themselves near MARK would be shed at every request, and
  every shed reads the steps left whole again. And a shed that would free less than an eighth of
  MARK is not taken: the prompt stays as it is, and the next request asks again with a step more
  behind it (through the chat window a shed took 2,564 tokens to 2,550 and read 1,526 again for it,
  below).
- **A checkpoint at the edge** (`Qwen4::pin`, `engine/src/qwen4.rs`). A shed changes the prompt
  where its old edge was, far from the context's end, where the engine keeps few of its eight
  checkpoints. The server cuts the prompt at the new edge as it reads it, and the checkpoint there
  stays until the next shed names another: one of the eight, no more memory. The next shed is then
  read again from its old edge and not from an earlier checkpoint or from zero.
- **What the server says.** In its log, a line of record a shed (counts and seconds):
  `msg_5: shed 4 steps of the history: the prompt 5232 tokens to 3330; it leaves the context at token
  1205, and 2129 are read again from token 1201 in 18.89 s`. In the reply to that request,
  `keyhole_shed: {"steps": 4, "from": 5232, "to": 3330}` inside `usage` (the Messages API: in
  `message_start`, before the prompt is read again, and in `message_delta`; chat completions: in the
  last chunk's `usage`). `to` is the prompt (`input_tokens + cache_read_input_tokens`); what was read
  again is that reply's `input_tokens`. `/v1/messages/count_tokens` counts the prompt the request
  would be, has the same member beside `input_tokens` if the request would shed, and changes
  nothing: the server remembers a shed when it serves the request.
- **gpt-oss** gets the same short form: it is made of the conversation, before either chat format
  renders it. Its context goes back to a window kept every 1,024 positions, all of them, so a shed
  reads fewer than 1,024 tokens more than it must, and nothing is pinned.
- **What a request asks stays ignored.** Claude Code sends `context_management: {"edits": [{"type":
  "clear_thinking_20251015", "keep": "all"}]}` and `cache_control` on blocks. Anthropic's API clears
  tool results and thinking by such fields (`docs/prior-art.md`, "Taking stale parts out of a
  conversation's history": what is the same here and what differs). Here the flag is the server's,
  and it wins over `keep: "all"`: the field goes to every server alike, the flag is the choice of
  whoever runs this one, and without the flag nothing is cleared, which is what the field asks.

**Checked**, on commit adf8ec5 (this work with main 50c617f merged in; each line a rig job; `E`, `FN`,
`M20`, `C` as `results/README.md` names them):

```
cargo test --release --offline --manifest-path engine/Cargo.toml          # 90 passed
E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin     # 27 of 27
E servecheck M20 engine/fixtures/serve-requests.json engine/fixtures/serve-requests.bin  # 19 of 19
E back FN C/qwen-engine/warm-wiki-300.bin C/qwen-ref/code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40
                                    # 3255 experts in VRAM; the same bits at 9 of 9 rows; 2ccb92608d152a86
python lab/serve.py all E M20 C/wiki-20b.bin --ram-gb 1                   # 27 of 27 checks
python -I lab/shed.py E M20 C/wiki-20b.bin --ram-gb 1 --ctx 16384         # all checks passed in 37 s
python -I lab/shed.py E FN C/qwen-engine/warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0   # below
```

The unit tests on the rendering (`engine/src/server/messages.rs`): a session of a file's parts written
and read back that crosses a mark twice (every prompt under the mark is the one sent; at a shed all
but the last two steps are short, every call is still followed by its result, the answers and the
person's messages are whole; the first shed's part is the same tokens in every prompt after the
second; a count asked twice gives the same; with no flag the prompt is the one it always was, at
every step), the wait between sheds on a history whose short form passes the mark, the short forms
piece by piece (a list of edits, arguments that are no JSON, a line longer than what is kept, a
picture in an old result), a short step that is never the model's own remembered tokens, and the same
steps through gpt-oss's format. The gates above are of the flag's absence: `servecheck` renders with
nothing shed, and `back` is the engine's checkpoints with none pinned.

**Run again on the merge into main e5a70e1**, with the same results, one rig job each: the build and
the unit tests (90 passed) with the step's gate (`verify ... --vram-gb 9 --still`: 3,255 experts in
VRAM, all 2,208 picks, `f6619eb5c28cdb77`); the budget-of-8 file (all 2,352 picks, `0887f49479e0968f`)
with `back` (`2ccb92608d152a86`); both `servecheck`s (27 of 27, 19 of 19), `tokcheck` (329 of 329) and
`lab/serve.py all` (27 of 27); and `lab/shed.py` on Qwen3.8-Flash-Next, 3,403 experts in VRAM: all
checks passed in 127 s, with the prompts and sheds of the table below (4,352 tokens to 2,522, read
from zero; 5,232 to 3,330, of which 2,129 read from token 1,201) and the same reply after them.

**A scripted session on the model** (`lab/shed.py`: its first lines say what it sends). A client's
history of a job in steps, written by the script: a part of some notes written to a file (26 lines, a
long argument), then read back (a long result), two steps more in every request, the model asked for
8 tokens each time; `--shed 4000 --shed-whole 2`. On Qwen3.8-Flash-Next (never waiting, 3,415 experts
in VRAM, a context of 32,768), with the lines as they stand, all checks passed in 126 s:

| request | steps | the count before it | prompt | kept | read | shed |
|---|---|---|---|---|---|---|
| 1 | 2 | 1,734 | 1,734 | 0 | 1,734 in 15.9 s | |
| 2 | 4 | 3,036 | 3,036 | 1,734 | 1,302 in 11.5 s | |
| 3 | 6 | 2,570 | 2,570 | 0 | 2,570 in 24.7 s | 4 steps, 4,352 tokens to 2,570; it leaves the context at token 449 |
| 4 | 8 | 3,924 | 3,924 | 2,570 | 1,354 in 11.7 s | |
| 5 | 10 | 3,426 | 3,426 | 1,249 | 2,177 in 18.0 s | 4 steps, 5,280 tokens to 3,426; it leaves the context at token 1,253 |

- A step of this session is 651 tokens whole and 209 short (197 with the lines' second wording, with
  which the runs named below as earlier were made: their prompts were 2,522, 3,876 and 3,330 where
  the table has 2,570, 3,924 and 3,426).
- **Read again, against the arithmetic.** The arithmetic's rule is that a shed costs what follows the
  first step it changed. The second shed read 2,177 tokens, from token 1,249, the edge the first shed
  left and where the server had kept its checkpoint: exactly what follows it, the four tokens up to
  where the two prompts differ being the step's opening tags. The first shed has no edge behind it:
  it left the context at token 449, where the first step begins, and was read from zero (2,570
  tokens, 449 more than what follows). With `KEYHOLE_SHED_PIN=0`, which leaves the edge's checkpoint
  out, the second shed was read from token 1,024, the nearest of the engine's own checkpoints: 2,306
  tokens where the run with the checkpoint read 2,129, 177 more (an earlier pair of runs). At this size the checkpoint saves little, because eight checkpoints still cover
  3,900 tokens closely. By the engine's rule a session's do not: with a piece of 1,024 tokens after
  every other, and an edge at 2,000, the first checkpoint left after 30,000 positions is at 12,240
  (`a_pinned_checkpoint_stays`, `qwen4.rs`), so the same shed would be read from zero. The table
  below counts it on two real sessions' requests: 38 to 42% of what their sheds read.
- **The reply after the sheds.** The person then asks, "what does line 12 of notes/part-1.txt say?
  Give me the line word for word." That part's text is short in both steps that held it, and line 12
  is not among the lines its result still shows. The model called Read for the file (113 tokens, its
  thinking: "The earlier read of part-1.txt was truncated in the conversation display — I only saw
  lines 1-3 and 24-26. Line 12 was not shown. I need to re-read the file to get line 12 verbatim"),
  did not quote the server's line, and from the file's lines answered with the line asked for. A run
  before it, on the same engine with 3,431 experts in VRAM, did the same in 124 tokens. With the
  lines' first wording ("The server took them out of this earlier step to make room ... call the
  tool again to see the rest") the model called Read too, after 232 tokens in which it took the line
  for the Read tool's own cut ("Maybe reading again gives the same truncation"): the lines now say
  that the tool returned the text in full and that the conversation's copy was shortened since. Two
  runs of that second wording and one of the first, at temperature 0. With the third wording, the
  one that stands, the model called Read for the file and answered with the line (one run).
- On gpt-oss-20b (`--ctx 16384`) the same session: shed at request 4 (6 steps, 4,938 tokens to
  2,401, read from zero) and at request 6 (4 steps, 4,759 to 3,068; it leaves the context at token
  1,222 and is read from token 1,024, the window kept before it); the model called Read and answered
  with the line.
- **Claude Code through a shed.** Claude Code on gpt-oss-20b through `code.sh`, the server started
  with `--ctx 16384 --shed 1500 --shed-whole 1`, asked in a scratch folder to read four files of 40
  lines, one in each call, and to give each one's last line (`-p`, `--tools Read`): eleven requests,
  seven of them shed (the first: 1 step, 2,584 tokens to 1,449, read from zero; the last: 1 step,
  3,384 to 2,812, of which 1,067 read from token 1,745, where it leaves the context). Claude Code
  went on after every reply whose `usage` carried `keyhole_shed` and ended with exit status 0. Its
  answer gave none of the four lines (`41` and a tab for each file), so the run shows that the client
  takes the member, and nothing about how well this model answers at a mark this small with one step
  left whole. One run.

**What the two real sessions would have been**, by their logs' counts and the server's rules
(`python lab/session_log.py LOG --shed`, second table; arithmetic, not a run: its first lines say how a
short step is counted in tokens, and it assumes the model takes the same steps). The session of the
chat window above, then S8:

| context | mark | K | peak | sheds | read at the sheds | without the edge's checkpoint | writing | both | no room for a reply from |
|---|---|---|---|---|---|---|---|---|---|
| 131,072 | never | | 122,133 | 0 | | | 2,943 s | 2,943 s | request 64 |
| 131,072 | 48,000 | 4 | 48,165 | 3 | 28,835 = 240 s | 46,424 = 387 s | 2,699 s | 2,939 s | never |
| 131,072 | 49,152 | 4 | 51,150 | 3 | 34,036 = 284 s | 52,235 = 435 s | 2,709 s | 2,992 s | never |
| 65,536 | 32,768 | 2 | 35,046 | 5 | 42,146 = 351 s | 66,433 = 554 s | 2,673 s | 3,024 s | never |
| 32,768 | never | | | | | | | | request 6 |
| 32,768 | 12,288 | 4 | 29,291 | 19 | 142,262 = 1,186 s | 194,936 = 1,624 s | 2,655 s | 3,841 s | request 65 |
| 32,768 | 16,384 | 2 | 28,007 | 15 | 78,748 = 656 s | 115,860 = 966 s | 2,654 s | 3,311 s | request 70 |
| 131,072 | never | | 128,034 | 0 | | | 2,554 s | 2,554 s | request 91 |
| 131,072 | 48,000 | 4 | 48,749 | 3 | 33,710 = 281 s | 58,028 = 484 s | 2,340 s | 2,621 s | never |
| 131,072 | 49,152 | 4 | 49,430 | 3 | 31,891 = 266 s | 40,668 = 339 s | 2,340 s | 2,606 s | never |
| 65,536 | 32,768 | 2 | 34,389 | 6 | 38,944 = 325 s | 68,656 = 572 s | 2,262 s | 2,587 s | never |
| 32,768 | never | | | | | | | | request 10 |
| 32,768 | 12,288 | 4 | 33,501 | 26 | 171,167 = 1,426 s | 228,964 = 1,908 s | 2,212 s | 3,639 s | request 91 |
| 32,768 | 16,384 | 2 | 29,965 | 19 | 79,233 = 660 s | 119,781 = 998 s | 2,200 s | 2,860 s | request 90 |

- **At 131,072** a mark of 48,000 with four steps whole holds both sessions under 49,000 tokens in
  three sheds, at the time they took (2,939 s for 2,943; 2,621 for 2,554): what the sheds read is
  paid for by writing at a shorter context. The edge's checkpoint is 17,589 and 24,318 of the tokens
  the sheds would otherwise read (147 and 203 s).
- **A small context is shed often.** Once the history's short form with the steps left whole is
  three quarters of the mark, a shed comes with every quarter of the mark the prompt grows, and each
  reads the steps left whole again. At 32,768, three eighths of the context with four steps
  whole reads 142,262 and 171,167 tokens again (20 and 24 minutes in sessions of 49 and 43); half of
  the context with two steps whole reads 78,748 and 79,233 (11 minutes each). What it buys there
  is room: a prompt leaves a quarter of the context for the reply until request 70 and 90, where
  without shedding it did until request 6 and 10. A client's own summary costs the engine a minute
  or two each time (above, "What a compaction costs the engine") and what the summary leaves out.

**How large a prompt can get.** A prompt that the server reads without shedding holds fewer tokens
than the larger of MARK and F + MARK/4, F being what the last shed left (unless the conversation has
no more steps than the edge and the K left whole: then nothing can be shed). A client keeps R tokens
of a context C for the reply (Claude Code: C/4, `code.sh`; the chat window: up to C/4, and it
summarises when fewer than 8,448 are left). So a shed is certain to come before the client has to act
while F + MARK/4 is at most C - R:

| context | mark | a shed comes at | certain while F is at most | F at the end of the two sessions, by the arithmetic |
|---|---|---|---|---|
| 131,072 | 49,152 | 49,152, then F + 12,288 | 86,016 | 23,124 and 26,473 |
| 65,536 | 32,768 | 32,768, then F + 8,192 | 40,960 | 23,701 and 27,096 |
| 32,768 | 16,384 | 16,384, then F + 4,096 | 20,480 | 21,338 and 26,370: passed, from request 70 and 90 |

F is the first prompt, the person's messages, the model's answers, about 200 tokens for every short
step and the K steps left whole. Once it is past that bound the history's short form itself fills the
context, a prompt between C - R and F + MARK/4 reaches the client unshed, and the client's summary is
what is left: for sessions as long as these two, never at 131,072 and 65,536, and once near their end
at 32,768.

**What the launch scripts set** (`code.sh`, for Qwen3.8-Flash-Next and both clients; `KEYHOLE_SHED=N`
another mark, 0 none; gpt-oss and `serve.sh` as before): at a context of 131,072 `--shed 49152
--shed-whole 4`, three eighths of the context; at a smaller one half of the context and
`--shed-whole 2`. By the tables above, not by a session: the first real sessions with it are its
test. The script's lines give those flags for contexts of 131,072, 65,536 and 32,768, none with
`KEYHOLE_SHED=0` and none for gpt-oss (the lines evaluated by themselves; no server was started by
them).

**Not tested.** A session of real length: no rig job holds one, so every number above 5,232 tokens
is arithmetic on logs. Whether the model works as well on a shed history as on a whole one: one
scripted question says that it reads a file again whose text is gone, not that it plans as well,
repeats itself less or more, or reads files more often for it. The lines at temperature 1, on
another model, in another language, or on a tool whose arguments are not text. The chat
window through a shed (its host reads `keyhole_shed` by a change that is not merged yet), and
Claude Code on Qwen3.8-Flash-Next through one (the run above is on gpt-oss-20b). A picture shed on the model (the unit test renders it). A conversation
the client itself rewrites before the edge (its own clearing of old results): the edge is then
forgotten and the prompt shed anew, by the tests' rule, not by a client. The launch scripts' lines
beyond their syntax and the values they give. gpt-oss-120b. No control was run.

**Mended after a review of the day's code.** A client that took back steps after the edge (a rewind,
or a turn deleted, landing within K steps after it) kept the edge: with exactly as many steps as the
edge, all of them were short, and a request that ended at a step's results had the results the model
was about to answer cut to their first and last lines. The edge now holds only for a conversation with
K steps or more after it (`rendered`); otherwise it is forgotten and the conversation is shed anew with
its last K steps whole, and since a step's short form is made from that step alone, the prompt still
keeps the context up to the first step that is whole again (`stale_parts_leave_at_the_mark`). The
scripted session gives the same counts as above (`lab/shed.py`, 3,415 experts in VRAM: all checks
passed; 4,352 tokens to 2,570 and 5,280 to 3,426, 2,154 read again from token 416 and 2,177 from token
1,249): its requests only grow, so the rule never forgets an edge there; and so does the kept start's
(`lab/start.py short`: the second conversation's first request keeps 1,507 tokens and reads 19, and
816 of 816 lines of the trace the same bits as after a read from zero). And a refused request's line
in the log (`a request refused: ...`) is now its kind and its counts alone (`Refused`: the body's
bytes, the conversation's messages, the prompt's tokens against the context, the pictures): the
message, which went into the log before, may quote the request (the error for a call whose arguments
are not a JSON object holds the arguments), and it goes to the client alone.

## The engine makes room by itself: what the chat window shows of it (2026-11-27)

**Why.** The real job above filled 122,133 tokens, and the arithmetic on its log says that with its
stale parts shed it would have peaked under 49,000. The shed is the engine's own (`engine serve
--shed`): the chat window turns nothing on for it and changes no message. Its part is to show what
the engine did, and to keep its own summary for when that was not enough.

**What the engine reports, and what the host does with it** (`chat/host.mjs`: `shed`, `fit`,
`stream`; `chat/web/app.js`).

- The engine says `keyhole_shed: {steps, from, to}` beside `input_tokens` in the answer to a count,
  when the request counted is one that will shed, and inside `usage` of that reply's `message_start`
  and `message_delta`: how many steps went into the short form, and the prompt's tokens without this
  shed and with it. The host reads the member in one function.
- The host counts before every request, and the count is the engine's, of the prompt after its
  shed. So what the page shows as held follows the shed prompt, and the host's own summary is asked
  for only where the shed left too little room for a reply.
- One note on the page, from the count that reports the shed until the reply's first block: "Making
  room. The engine put N older steps of this conversation into a short form (X tokens became Y) and
  is reading the rest again: … at the most. Then your task goes on by itself.", with the instrument
  saying "Making room". Afterwards it is one folded line: "The engine made room: X tokens became Y
  (S s to read again)". The seconds are the host's, from the count to the reply's first block.

Checked against the scripted engine, which sheds as described when told to (`chat/fake.mjs`: a
prompt of `mark` tokens or more, and a quarter of `mark` more than the last shed left, counts and
is served as a share of itself from then on). No model was loaded for this part.

| `node chat/host.mjs test`, the host planning for 4,096 tokens (a summary comes above 2,816 held) | result |
|---|---|
| ten turns, twenty requests, the scripted engine shedding at 2,400 to a half | one shed reported: 11 steps, 2,516 tokens became 1,258; one note, done, with its time |
| the conversation as sent at the end, counted whole | 3,522 tokens: past where a summary would have come |
| held by the host's count at the end | 2,274: the 3,522 less the shed's 1,258, and the reply's 10 |
| requests for a summary | 0 |
| each request against the one before it | the same messages and more: the host changed none |
| a second shed, the scripted reply 250 ms late | the note is live while the engine reads, and says 200 ms or more afterwards |
| a shed that leaves 97% (too little room) | the summary comes, as the last resort; no note is left live |

`node chat/test-page.mjs` (headless Edge): the note's words in both states, folded afterwards, the
instrument's "Making room" and then "Ready", and the note's text against its ground at 4.5:1.

**On the real engine**, the chat window through a shed, without its page (`chat/e2e.mjs`, the server
started by `code.sh` with a mark of 2,000 and two steps left whole; three tasks: a file read and a
fact of it given, the same for a second file, then the first file's fact asked for "without reading
any file again"). Qwen3.8-Flash-Next, never waiting, a context of 32,768; each run once, each one rig
job; no control was run.

```
KEYHOLE_SHED=2000 bash rig.sh WHO 170 node chat/e2e.mjs --tasks compact --seconds 150 -- \
  $MFLASH engine/fixtures/qwen-warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0
```

| the server's lines | sheds, as the host's notes say them | the host's line of the turn | the third task |
|---|---|---|---|
| the second wording | "the engine made room: 3531 -> 2802 tokens, 1 steps in a short form, 14.6 s until the reply began" | "0 compactions, 1 sheds"; 2,860 tokens held at the end | the model took its own answer back: it had read the file "truncated by the system", so its earlier answer "wasn't based on any text I actually saw" |
| the third wording, the one that stands | 2,564 tokens to 2,550, 1 step, 14.4 s (1,526 tokens read again); then 3,632 to 2,911, 2 steps, 11.4 s (1,424 read from token 1,487) | "0 compactions, 2 sheds" | answered with the fact, on its earlier answer, reading nothing |

- The host showed each shed as one note, started no summary, and counted what was held from the shed
  prompt: the page's side works on the real engine as on the scripted one.
- **The model can take a shortened step for text it never saw.** With the second wording it withdrew
  a right answer of its own. The lines now say that the tool returned the text in full, that the
  model read it then, and that what it said and did after it stands; with them it kept its answer.
  One run of each at temperature 1: the second wording's failure is a fact, the third's success is
  one sample.
- **A shed for 14 tokens.** The first shed of the second run put a step with nothing long in it into
  the short form: 14 tokens freed, 1,526 read again in 14.4 s. The server no longer takes a shed that
  frees less than an eighth of the mark (above).

Not tested: the page itself on the real engine (the run has no window); a shed that the engine
reports inside the request for a summary (the host makes no note of it: the summary's own note is
on the page then); how long a real shed reads again against the note's "at the most", which is the
whole shed prompt at 120 tokens a second.

With the server as it stands (no shed for little) the same run once more: one shed, 3,282 tokens to
2,981 in 4 steps (1,957 read again from token 1,024 in 15.1 s), where the step with nothing long in
it was no longer shed by itself; the third task answered with the fact, on the earlier answer. The
second task found its line with Grep and answered right, which the script's rule (a Read) counted
as a failure: the rule now takes a Grep too.

## The same job again after the changes, in two modes, and what the two pages do (2026-11-27)

Two more real sessions of the chat window, the same message of 51 words as in "A real job in the chat
window" above, each in an empty folder, on main 991e67f: the tools as mended, the system text's new
sentences, the server's shed set by the launch script (a mark of 49,152 at a context of 131,072), effort
medium (thinking closed at 2,048 tokens). One in `qwen-exact`, one in the default mode. One run each; no
control was run. From the servers' logs and the host's lines:

```
python lab/session_log.py SESSION.log --table
```

| | `qwen-lean`, before the changes (above) | `qwen-exact` | the default (`qwen`) |
|---|---|---|---|
| the job | not done when the context was full | done | done |
| requests, in one turn | 87 | 17 | 24 |
| the turn | 3,417 s | 884 s | 711 s |
| the context after the last request | 122,133 (93%) | 22,466 (17%) | 24,661 (19%) |
| written | 103,368 tokens at 34.4 tok/s | 18,322 at 22.7 | 21,341 at 33.5 |
| of it thinking | 36,994 (36%) | 3,951 (22%) | 5,144 (24%) |
| experts in VRAM at the load | 3,513 | 2,257 (the drafting head is in VRAM) | 3,258 |
| picks stood in for | 5.3% | none | 5.3% |
| calls, and those that failed | 87, 14 | 18 (Write 3, Edit 5, Bash 8, Read 2), 3 (Bash) | 23 (Write 2, Edit 14, Bash 6, Grep 1), 3 (Bash 2, Edit 1) |
| the file at the end | 56,048 characters, its text written 1.6 times | 23,425 characters | 23,667 characters |
| sheds | the server had none | 0: the prompt never reached the mark | 0 |

- **Both ended inside a fifth of the context, in 12 and 15 minutes**, where the session before the
  changes filled the context in 57 minutes and was not done. What changed between is the tools, the
  system text and, for one of the two, the mode; the three are not separated by these runs, and
  `qwen-lean` was not run again.
- The exact session wrote the whole file in its first call (9,479 tokens after 2,057 of thinking, 447 s)
  and changed it with five Edits; the default wrote a first part of 8,279 characters and added the
  rest through Edits, four of them of 1,600 to 3,400 tokens. One of the default's fourteen Edits was
  refused for text that was not in the file; no call was refused for a file of the model's own; no
  script that patches a file was written.
- **The shed is still without a real session**: neither prompt came near its mark.

**What the two pages do.** Each session's file opened in this PC's Edge without a window and with the
GPU's drawing off, its controls worked by a script, its canvas read pixel by pixel (`lab/pagecheck.mjs`,
`lab/pageprobe.mjs`: their first lines say what they do):

```
node lab/pagecheck.mjs OUT PAGE.html        # the console, the controls, frames a second, a picture
node lab/pageprobe.mjs OUT PAGE.html        # the events a drag delivers, and the canvas's lit pixels over time
```

| | the exact session's page | the default session's page |
|---|---|---|
| faults on the console, at the load and while every control was worked | 0 | 0 |
| controls worked without an exception | 10 sliders, 1 select, 2 check boxes, 4 buttons | 7 sliders, 3 selects, 2 check boxes, 4 buttons |
| frames a second | 61 | 61 |
| the select of views | 5 options, 5 different pictures | 4 options, 4 different pictures |
| a drag across the canvas (41 pointer moves delivered) | brightest pixel 105 of 765 while dragging, 8 half a second after | no pixel above the ground |
| the page's own button that adds dye: lit pixels 30 ms after, and 130 ms after | 59,489, then 0 | 5,886, then 0 |

- **Both pages look whole and neither does the job's core**: what is painted is gone within about six
  frames. By their code: the exact session's page moves what it paints by its speed times the time step
  times the grid's width, about a hundred cells a step, so it leaves the grid at once; the default
  session's page applies a tone curve to the stored values in every step, not to the picture, so they
  fall to nothing in a few steps. One wrong line of arithmetic in each.
- **Neither session saw its page, and both tried.** The exact session started this PC's browser
  without a window from a command to take a picture of the page, and the browser was refused the
  picture's file. The default session ran the page's script in Node against stand-ins it wrote for
  the page's elements, and the run stopped where a stand-in lacked a method. The tools have nothing
  to look at a page with, though the model sees pictures. The sessions ended "done" on a file whose
  script parses and whose controls answer.
- **Between the two modes this job shows no difference in what was made**, and the default made it in
  four fifths of the time. One job, one run each.

Not tested: the pages in a browser with a window and a person's hand (the script's drag is 40 moves a
second or slower, the GPU's drawing off); the same job in `qwen-lean` after the changes; any job that
reaches the shed's mark.

## Calls the model writes in other shapes (2026-11-27)

**Why.** The model writes a call in its template's form nearly always. When it drifts from it, the
reader used to lose the call: the call as JSON inside `<tool_call>`, or a parameter's tag where the
function's belongs, left the client neither a call nor text; a call without its wrapper reached it
as words; a damaged opener gave a call with a wrong name or with parameters missing. To the person
that is a session of Claude Code that stops for no visible reason, or a call that fails. The shapes are those that
another engine for the same model reads (docs/prior-art.md, "Strata"); the specimens here are this
repository's own.

**How often, before.** The server logs of the eight real sessions S1 to S8 hold 295 replies: 282 ended as calls, 4 at
the limit, 2 when the client went away, and 7 with "stop". Of the 7, two are their session's last
reply and two come just before a short last one (97 and 67 tokens); three came in mid-session (628,
7,027 and 21 tokens). So at most 3 of 295 replies, 1.0%, can have been a call the reader lost, and
those logs cannot say whether any was: they were written before the counts below.

```
grep -hE "^msg_[0-9]+: [0-9]+ prompt tokens" S1.log ... S8.log | grep -oE "finish_reason [a-z_]+|the client went away" | sort | uniq -c
```

**The counts.** After a request's line of record the server writes one more line for a reply whose
calls were anything but the template's own form, counts only:

```
  msg_12: call markup: blocks that gave no call 1, tags as text in the answer 1; read as calls: calls as JSON in the wrapper 1
```

The first part is what reached the client otherwise than as a call it can run: blocks between
`<tool_call>` and `</tool_call>` that gave no call (their text went out as text), runs of text
skipped inside a call, a `<function=` or `<tool_call>` in the answer's or the thinking's text, calls of
a tool the request does not declare, calls whose arguments are not a JSON object (a call cut by the
limit among them). The second part counts each shape read as a call, by the names in the table
below. `python lab/session_log.py LOG` adds them up for a session (`call markup in K of N replies:
...`). For gpt-oss the line counts the names and the arguments only: its format has no such tags.

**The shapes.** Each drifted shape gives a call only for a tool the request declares (or the one
declared tool whose name it is but for its spelling), and only where it cannot be the template's
form; the template's own form is read as it always was. Tests in `engine/src/qwen.rs`; each specimen
is read whole and a character at a time, with the same events and counts, and cut after any of its
characters it has given the start of what it gives whole: nothing twice, nothing out of order.

| As the model writes it | What the reader does | In the log | Test |
|---|---|---|---|
| the template's form | a call, as before | nothing | `the_template_form_counts_nothing`, `real_replies_read_as_llama_cpp_reads_them` |
| `</function>` left out; `</tool_call>` left out; a `<tool_call>` in the thinking | a call, as before (llama.cpp's reading) | calls without `</function>`; blocks without `</tool_call>`; blocks from the thinking | `closing_tags_left_out_and_a_call_from_the_thinking` |
| a block that gives no call | the text it was, `<tool_call>` and all, with the newlines before it; text before the opener inside the wrapper goes out before the call, text after the call after it | blocks that gave no call | `a_block_that_gives_no_call_goes_out_as_text` |
| `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` | a call; read at the block's end; JSON of a tool not declared is text, and what its strings hold is never read | calls as JSON in the wrapper | `json_in_the_wrapper` |
| `<parameter=NAME>` where `<function=NAME>` belongs | a call, when a tag follows it | calls with `<parameter=NAME>` as the opener | `a_parameter_as_the_opener` |
| `<function=NAME>` at a line's start with no `<tool_call>` | in the answer outside a block of code, and in the thinking: a call only if the turn ends after it with nothing but white space and such calls; else it is the text's own (an example of the format, a line of prose that begins with an opener), held back until that is clear and then sent as written | calls without the wrapper | `a_call_without_its_wrapper` |
| two calls in one wrapper | two calls | second calls in one wrapper | `two_calls_in_one_wrapper` |
| `<function:NAME>`, `<=NAME>`, `<NAME>`, `function=NAME>` inside the wrapper | a call | openers off by a token | `an_opener_off_by_a_token` |
| `<function=NAME` and the line's end | a call; for a name no tool has, as before: the name runs to the next `>` and the client answers it | openers without their `>` | `an_opener_without_its_gt` |
| `<tool_call> <function=F> <parameter=K> v </parameter> </function> </tool_call>` | each value up to its `</parameter>`, without the spaces around it, when that comes before the line's end; a value begun on its tag's line that runs on to another is read as written, its leading white space (a line of code's indentation) and all | values on their tag's line | `values_on_their_tags_line` |
| `<function=F>{...}</function>`, `<arguments>{...}</arguments>`, one `<parameter=arguments>` holding the object | that object is the arguments (the last only for a tool that declares no parameter `arguments`) | arguments as one JSON object | `the_arguments_as_one_object` |
| `<parameter=K: v` and the line's end; `<parameter=K` and the line's end; `<parameter name="K">`; `<K>v</K>` | read, for a parameter the tool declares; else skipped | damaged parameter openers; runs skipped | `damaged_parameter_openers` |
| `mcp_files_list`, `list`, `files__list`, `tools.list`, another case, for `mcp__files__list` | that tool, when no tool has the name as written and exactly one matches | names by their spelling | `a_name_off_by_its_spelling` |
| a name no tool has, a longer one among them (a tool the client defers) | a call as written, as before: Claude Code tells the model | calls of no declared tool | `a_name_off_by_its_spelling` |
| a string value that holds `\n</parameter>\n` with text after it | the value's own text when another closer follows before any parameter's opener or `</function>`; the value's end when such a line comes first (text the model wrote between two parameters, skipped) | closers read as a value's own text; runs skipped inside calls | `a_value_that_holds_its_own_closer_keeps_it` |
| a string value that holds `\n</parameter>\n` with a tag right after it, or a closer written twice | the value ends there; a closer that ends no value after it, before another call begins, ends the call without its closing brace: not run | calls ended unrunnable, a value cut at a closer it held | `a_value_that_quotes_a_closer_and_a_tag_is_not_run` |

Left alone, with the reason:

- **A value that quotes a closer with a tag right after it** (a whole call quoted in a file, or a
  closer written twice). In the template's form a closer is always followed by a tag or the call's
  end, so such a value cannot be told from its end, and it ends there. The value's true closer then
  comes later, after a string value of the call and before another call begins (skipped inside the
  call, or in its wrapper after its `</function>`): that call goes out without its closing brace,
  arguments that are not JSON, so that no client runs it (counted: "calls ended unrunnable, a value
  cut at a closer it held"). For that a wrapped call's closing brace waits for the text after its
  `</function>` to show such a closer or another opener, or for its `</tool_call>` (one token, in the
  template's form). A call opened by `<parameter=NAME>` has one `</parameter>` for its end, which is no
  such trace. What a client does with it, below.
- **Claude's own dialect** (`<function_calls><invoke name=...>`), the repairs of slips in array and
  object values (none of Claude Code's tools here takes one), and a parameter written twice (both
  members go out; JSON readers keep the last): not built.
- **An opener off by a token outside a wrapper** stays text: there it can be any tag the answer shows.

What the common form pays: text at a line's start that may begin `<function=` waits until it cannot
(a few characters), and the end of a call's wrapper is read at its `</tool_call>` rather than at its
`</function>`; neither changes what goes out.

**A retry inside the request, not built.** Another engine writes the reply again once when it ends in
call markup that is no call, with a note to the model. Here that would be, in `Server::generate`: when
the model ends its turn with `Markup::unread` above 0 or a tag in its answer, and the request declared
tools, write `<|im_end|>`, a user turn with the note (the declared tools, the form), and an assistant
turn whose thinking is closed, then go on writing within the reply's room, the new text sent as the
same reply. What it costs: the context then holds the dropped markup and the note, which the client's
next request does not have. That request differs from the context where the reply's first attempt
began, and the server's own rendering of the turn (`own`) no longer matches it, so the prompt is read
again from the checkpoint where the reply began: the whole reply at about 100 tokens a second, once
for each retry, besides the retry's own tokens. Against at most 3 replies of 295, it is not built.

**Checked**, in three rig jobs (the build with the tests, both `servecheck`s, `lab/serve.py`), on this
work with main 771f410 merged in (`E`, `FN`, `M20`, `C` as
`results/README.md` names them); the counts alone (the first part) were built and tested by themselves
before the shapes, 92 tests passed there:

```
cargo build ... && cargo test --release --offline --manifest-path engine/Cargo.toml     # 105 passed, no warning
E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin     # 27 of 27
E servecheck M20 engine/fixtures/serve-requests.json engine/fixtures/serve-requests.bin  # 19 of 19
python lab/serve.py all E M20 C/wiki-20b.bin --ram-gb 1                                   # 27 of 27 checks
```

`python lab/session_log.py` on a log of three requests written for the purpose gives `call markup in 2 of 3
replies: blocks that gave no call 1, tags as text in the answer 1; read as calls: calls without
</function> 3, blocks from the thinking 1`, and on S8's log `call markup in 0 of 110 replies`.

Not tested: a drifted call from the model itself (no session with the counts has run yet); what
Claude Code does with a reply whose text holds a `<tool_call>` block (shown as text, presumably,
ending the turn); gpt-oss beyond its own gate.

**Mended after a review of the day's code.** Four faults of the reader, each with a unit test:

- An example of the call format in the answer, unfenced, at a line's start, was read as a call at once
  (`<function=run_command>` with its `rm -rf build` was a call a client would run, in the middle of the
  answer), and a line of prose that began with an opener (`<function=Read> is the opener the template
  uses.`) was a call with no arguments that swallowed the rest of the answer. In the answer now, as in
  the thinking, such a call is held until the turn ends and read as a call only if nothing but white
  space and further calls follow it; otherwise it goes out as written.
- A string value that holds a `\n</parameter>\n` line (a file about this format, a heredoc) ended
  there, as llama.cpp reads it, and the call went out with the value cut short: a file written cut, a
  command run cut. Now the closer is the value's own text when another closer follows it before any
  parameter's opener or `</function>`, and the value's end when such a line comes first; until that is
  known, what follows the closer is held back. The right value for a closer followed by text, code, or
  further closers. A value that quotes a closer with a tag right after it is still cut there, and the
  call it is in is then not run (above): never a value silently cut short in a call a client runs.
- A value begun on its tag's line was trimmed, its first line's indentation lost; only a value of one
  line is now.
- A reply that ended at its limit lost what the reader held back (what may begin a call, a call without
  its wrapper not yet known to be one); it now goes out as text, and a call that is open stays unclosed,
  so what the limit cut is never a call a client runs.

**What the clients do with a call whose input is not JSON.** Claude Code 2.1.332 against a scripted
server (no engine) that streams one call of `Read` with its input cut off, in a scratch folder that
holds the file named and a decoy whose name is the cut one:

```
python lab/client.py record OUT --port 8095 --call Read '{"file_path": "DIR/a.txt"' --cut-call --call-stop tool_use
ANTHROPIC_BASE_URL=http://127.0.0.1:8095 ANTHROPIC_API_KEY=local claude --bare -p "Read the file a.txt in this folder." --no-session-persistence --tools "Read"
```

With the string closed and the brace missing (`{"file_path": "DIR/a.txt"`), with the string open
(`{"file_path": "DIR/a.tx`), and each with the stop reason `tool_use` and `max_tokens`: Read ran in none
of the four, and neither file's text reached the next request. That request sends the call back with
its input as `{"__unparsedToolInput": {"raw": ..., "len": N}}` and, for its result, an error: "Read was
called with input that could not be parsed as JSON ... Common causes: ... or truncated output. Retry with
valid JSON." No retry or continuation was asked; `max_tokens` was taken as `tool_use` was. The server
takes such a turn back by its rule for a call cut short (only the call's name counts), so the context
still holds it (`a_call_not_run_comes_back_as_the_model_wrote_it`). The chat window's host refuses an
input that does not parse (`chat/host.mjs`, checked in `node chat/host.mjs test`) and tells the model the
remedy in its own terms: write that file in parts, beginning a new part at the `</parameter>` line (a
value that begins with that line is read whole). Through Claude Code the model is told only to retry
with valid JSON and may write the same call again, refused the same way: a repeat costs retries, never
a cut file. Not tried: another version of Claude Code, and the clients of the OpenAI route. Checked
with main 79c9266 merged in: `cargo test` 116 passed, `node chat/host.mjs test` ok, and the gates above
as they were (27 of 27, 19 of 19, 329 of 329, `lab/serve.py all` 27 checks, `lab/shed.py` and
`lab/start.py` all checks passed with the counts of their sections, `verify ... --still`
`f6619eb5c28cdb77`).

Checked on this work with main 6195a94 merged in, in rig jobs (`E`, `FN`, `M20`, `C` as
`results/README.md` names them):

```
cargo test --release --offline --manifest-path engine/Cargo.toml                         # 114 passed
E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin     # 27 of 27
E servecheck M20 engine/fixtures/serve-requests.json engine/fixtures/serve-requests.bin  # 19 of 19
E tokcheck FN engine/fixtures/qwen-texts.bin                                             # 329 of 329
python lab/serve.py all E M20 C/wiki-20b.bin --ram-gb 1                                   # all checks passed (27)
E verify FN C/qwen-engine/warm-wiki-300.bin C/model-check-qwen.bin --vram-gb 9 --still    # 2,208 picks, f6619eb5c28cdb77
```

## The start of every conversation is read once (2026-11-27)

**Why.** Every conversation a client starts in one engine begins with the same system turn: its system
text and the tools it declares. The engine goes back to a checkpoint at or before the first place a
prompt differs from what its context holds, and of its eight checkpoints it keeps those near the
context's end close together and those early far apart; after a long conversation none is left inside
the start. So a new conversation (the chat window's "New conversation", Claude Code after its own summary
or `/clear`, the first shed of a conversation) read the start again from zero: S5's conversation after
`/clear`, 1,821 tokens in 16.9 s (above).

**What it does** (`engine/src/server.rs`: the module's text, `system_end`, `feed`; `engine/src/qwen4.rs`:
`pin`, `Stay`, `leaves`). Where the system turn of a Qwen prompt ends (the next turn's `<|im_start|>`,
which only the template writes), the server cuts the prompt as it reads it, and the engine keeps the
checkpoint there for as long as it runs and its prompts start so.

- **The log** says when one is kept: `msg_1: the system text and the tools end at token 1507, where a
  checkpoint stays for the conversations that start so`. A request read from there has the start among
  its kept tokens (`1507 kept`, and `cache_read_input_tokens` in the reply).
- **Another system text or other tools.** The prompt then differs from the context inside the start;
  the context goes back before it, the checkpoint goes with the positions it was of, and one is kept at
  the new start's end. Qwen's template writes the tools first and the system text after them, so a new
  system text with the same tools differs late in the start, and is read from the latest checkpoint
  before that place, if one is left there.
- **With the shed** (`--shed`, above) the server pins two checkpoints, the start's and the edge's, each
  of its own kind (`Stay::Start`, `Stay::Edge`): a new edge replaces the old edge, and the start stays.
  Both are among the eight, so six are left for the rest (seven without a shed). What that costs a long
  context, by the engine's rule (`the_start_and_the_edge_stay`, `qwen4.rs`: 30,000 positions read after a
  start at 1,400 and an edge at 2,000), as tokens read again that a prompt did not need, on average over
  the places where it may differ: in the last 4,096 positions the same as with the edge alone (512 in
  the last 2,048, 1,024 in the 2,048 before); 4,096 to 8,192 back 4,093 where the edge alone gives 1,280;
  8,192 to 16,384 back 7,168 for 4,862; farther back 4,293 for 6,656. A client's prompts differ near the
  end, at the edge or at the start, and rarely between; a ninth checkpoint would be 118 MB of RAM more
  for every engine, which the experts need.
- **A first conversation** is read as before but for the cut: one piece more where the start ends,
  measured below.
- **gpt-oss** needs nothing: its context goes back to a window kept every 1,024 positions, all of them
  (`Model::rewind`), so a new conversation reads fewer than 1,024 tokens of the start again (376 of a
  start of 1,400). It is unchanged, and nothing is pinned for it.

**Measured** with a scripted client (`lab/start.py`: its first lines say what it sends), Qwen3.8-Flash-Next
exact, `python -I lab/start.py E FN WARMQ --ctx 32768 --ram-gb 24` with this work's executable and with
main's before it, 3,408 experts in VRAM, one rig job each. Its system text and six tools
are 1,507 tokens as the template renders them at effort low. First a conversation whose prompt is 9,402
tokens (a pasted file), after which the engine's checkpoint at 1,024 had left; then a second
conversation's first request, 1,526 tokens, which differs from the context at token 1,510:

| request | before (main 771f410) | with the kept start |
|---|---|---|
| 1: the first conversation, 9,402 tokens from zero | 60.96 s | 64.40 s, the checkpoint kept at 1,507 |
| 2: the second conversation's first request | 0 kept, 1,526 read in 17.29 s | 1,507 kept, 19 read in 0.81 s |
| 3: another system text, no tools (61 tokens; differs at token 29) | from zero, 1.38 s | from zero, 2.20 s; the checkpoint now at 42 |
| 4: request 2 again, now from zero | 16.45 s | 17.76 s; the checkpoint at 1,507 again |

- **Seconds saved, against the arithmetic.** A new conversation saved 16.5 s (17.29 to 0.81) against
  the run before, and 17.0 s (17.76 to 0.81) against the read from zero in the same run. The arithmetic
  is the start's 1,507 tokens at the read's own rate, 1,507 x 17.29 / 1,526 = 17.1 s, less what the 19
  tokens left cost: a piece of 19 tokens takes 0.81 s where its share of the long read would be 0.22.
- **The same reply.** Request 4's reply (16 tokens, temperature 0) is request 2's, in both runs.

**Read from the kept place, the same as from zero.** With `KEYHOLE_TRACE` the engine writes a line for
every layer of every piece and step (`qwen4.rs`), and `lab/start.py` holds request 2's lines from the kept
place on against request 4's at the same positions: hashes of each layer's input, of its picks with their
weights and of its sums, and each position's experts where a step names them. With the word `short` the
first conversation is the start and its question alone (1,537 tokens), so the job is short:

```
KEYHOLE_TRACE=FILE python -I lab/start.py short E FN WARMQ --ctx 4096 --ram-gb 24 --vram-gb 6 --still --batch 256
   # 2170 experts in VRAM, all of them stay as the context fills; from the kept place on 816 of 816 lines
   # the same bits (the 48 layers of the piece of 19 positions read, and the 16 written positions, whose
   # 7,680 picks are the same); the control, tokens 0 to 1,506 read twice from zero: 288 of 288 lines;
   # all checks passed in 96 s
KEYHOLE_TRACE=FILE python -I lab/start.py short E FN WARMQ --ctx 32768 --ram-gb 24 --batch 8
   # experts move; from the kept place on 19 of 912 lines the same bits, the experts named at 1,680 rows
   # of a position and a layer (912 of the positions read, 768 written), 104 of them other ones;
   # the control, tokens 24 to 1,506 read twice (the second from request 3's checkpoint at 24, whose
   # tokens are the same): 56 of 8,928 lines, 527 of 71,184 rows
```

(The second's numbers are the script's comparison of that run's trace; the run was made before the control
was added to the script, with the same requests.)

- `--still`, pieces under 512 (none through the scratch) and a VRAM budget at which all of VRAM's
  experts stay as the context fills keep every expert where it was for both reads, and then they give
  the same bits: the checkpoint holds what a read from zero computes, as `engine back` shows for its own
  reads.
- Without `--still` exact mode moves experts between the two reads, and every layer's input differs in
  its last bits from layer 1 on. Read in runs of 8, 104 of the 1,680 rows of a position and a layer
  differ by one pick, each a swap of the tenth expert with one of near the same weight (0.0277 and
  0.0275, 0.0519 and 0.0519), all in layers 32 to 47. Two reads that pass no kept place part too:
  requests 1 and 4 read the same tokens at positions 24 to 1,506 in that run, and 527 of their 71,184
  rows differ. This is what experts in other places do to any two reads, not the checkpoint.

**The first shed** (`lab/shed.py` on the model, as in "Stale parts of a history leave the prompt", whose
table has it read from zero). Its system text and two tools end at token 416, four steps' history then
leaves the context at token 449, and the first shed is read from the kept place:

| | the prompt | kept | read |
|---|---|---|---|
| the first shed, before (the table above) | 4,352 tokens to 2,570 | 0 | 2,570 in 24.7 s |
| with the kept start | 4,352 tokens to 2,570 | 416 | 2,154 in 19.35 s |
| the second shed, from the edge's checkpoint | 5,280 tokens to 3,426 | 1,249 | 2,177 in 18.49 s (2,177 in 18.0 s before) |

The arithmetic: 416 tokens at that read's own rate (2,154 in 19.35 s) are 3.7 s; against the run of the
table, from another hour, 5.4 s. The second shed is read from the edge as before: the two kept places
stand side by side.

**What the cut costs a first read.** A read from zero is cut where the start ends: 1,526 tokens go in
pieces of 1,024, 483 and 19 where they went in 1,024 and 502. Both builds in one rig job, each reading
the start from zero twice (`lab/start.py zero`: requests 2, 3 and 4 alone):

```
python -I lab/start.py zero E FN WARMQ --ctx 32768 --ram-gb 24             # with the cut: 17.96 and 16.67 s
python -I lab/start.py zero BEFORE FN WARMQ --ctx 32768 --ram-gb 24        # main 771f410: 17.88 and 16.43 s
```

The cut costs 0.1 to 0.2 s, less than the 1.3 s between a server's first read and its second, and it is
paid once for each start; it is won back at the next conversation. (Request 1 of the table above, 64.40 s
for 60.96, was measured in two jobs ten minutes apart; the pair here is the measure.)

**Checked**, on this work with main 1b7674e merged in, in rig jobs: the build with the tests, `back` with
both `servecheck`s, each script by itself (`E`, `FN`, `M20`, `C`, `WARMQ` as
`results/README.md` names them; the run of `lab/start.py` without a word is the one of the table, whose
requests 1 to 4 the script sends as it did):

```
cargo build ... && cargo test --release --offline --manifest-path engine/Cargo.toml     # 107 passed, no warning
E back FN C/qwen-engine/warm-wiki-300.bin C/qwen-ref/code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40
                                    # 3255 experts in VRAM; the same bits at 9 of 9 rows; 2ccb92608d152a86
E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin     # 27 of 27
E servecheck M20 engine/fixtures/serve-requests.json engine/fixtures/serve-requests.bin  # 19 of 19
python -I lab/shed.py E FN WARMQ --ctx 32768 --ram-gb 24 --no-wait 0       # all checks passed in 136 s
python -I lab/start.py E FN WARMQ --ctx 32768 --ram-gb 24                  # all checks passed in 120 s
KEYHOLE_TRACE=FILE python -I lab/start.py short E FN WARMQ --ctx 4096 --ram-gb 24 --vram-gb 6 --still --batch 256
```

The unit tests: where the start ends in a rendered prompt (`where_the_start_ends`, `messages.rs`: the
same token for two conversations with the same system text and tools, another with no tools, none without
a system turn), and the checkpoints that stay by the engine's rule with the start, the edge or both
(`the_start_and_the_edge_stay`, `a_pinned_checkpoint_stays`). Without a system turn (no system text, no
tools, effort medium) nothing is kept and nothing is cut, and a prompt renders to the tokens it always
did: `servecheck` renders, and its 27 requests are as before.

**Not tested.** Claude Code and the chat window themselves through it: a scripted client only, whose
system text and tools are like theirs in size. A real session's length: the cost to a long context is the
rule's arithmetic, not a run. Never waiting beyond `lab/shed.py`. A conversation with pictures that starts
so. A start that changes in every request (a client that writes the time into its system text) would be
kept anew each time, and its checkpoint would hold a slot for nothing; neither client does. gpt-oss is
unchanged and was run through its `servecheck` only. No control was run.

## A status line over the message box (2026-11-27)

**Why.** A turn of the chat window can run for many minutes (884 and 711 s in the two sessions
above), and the instrument in the top bar says what the engine does at this moment, not how far the
turn has come. A line directly over the message box now tells the turn: what it does, how long it
has run, what it has written, and that Esc stops it (`docs/chat.md`, "The window").

**What lives where.** The instrument keeps the engine's figures: its state, the speed as it writes,
the tiers, how full the context is. The line has the turn's: its time and its tokens, and once it
has ended, the speed over all its replies. Neither says what the other says:

| while | the status line | the instrument |
|---|---|---|
| a conversation has had no turn | nothing (its height is kept) | the engine's state |
| the model thinks | "Thinking with medium effort…", the turn's seconds, its tokens, "Esc stops" | Writing, tok/s |
| it writes a file | "Writing index.html…" | Writing |
| a question waits | "Asks to change files in this folder", "Asks to run a command", standing still | Waiting for your answer |
| a command runs | "Running a command…" | Working |
| the engine reads again after a shed | "Reading 1,526 tokens again…" | Making room |
| the engine reads a prompt of 1,000 tokens or more | "Reading 4,500 tokens…" | Reading |
| anything else | a word of the set below, changing with the work and every 6 s | Reading or Writing |
| the turn has ended | "Done in 39s, 612 tokens, 21.4 tok/s", "Stopped after 8s" | Ready, the last reply's speed |

The words of the set: Cooking, Simmering, Stirring, Steeping, Mulling, Sifting, Tinkering, Picking
experts, Cutting keys.

**Where its numbers come from.** None needed a change in the engine.

- The turn's start and its end: the host's clock.
- Its tokens: each finished reply's `output_tokens`, and for the reply being written the engine's
  log, which says `now msg_N: written W in S s` about once a second. The host finds that line by the
  id in the reply's `message_start`, which is the same `msg_N` (the server's count of requests
  served, `engine/src/server/messages.rs`); another request's line is not counted. A reply that is
  stopped has no usage and keeps the log's last count.
- The tokens being read: the log's `now msg_N: reading R of P prompt tokens` of the request in
  flight, until the reply's first block.
- The speed at the end: those tokens over the seconds from each reply's first block to its end, by
  the host's clock. The engine picks a reply's first token with the prompt's last step and starts its
  own clock of writing there, so that window is the engine's `written in S s` to within one token.
- The host's line of each turn in its log now says how long the replies were written: `N tokens
  written in S s`. Counts and seconds only, as before.

**Checks.** No model was loaded. `node chat/host.mjs test` (ok, 14 s): the turn's figures after a
turn, after a stop, and gone with a new conversation; with an engine log fed line by line, the
prompt's tokens while they are read (1,500), another request's line not counted, the reply's count
from the log (120), then its usage (300), and a stopped reply keeping the log's 42. `node
chat/test-page.mjs` (ok in two runs, 124 and 130 s, headless Edge): one turn through thinking, a file written, two
questions, a command, an answer and its end, then a shed's reading again, then a turn with motion
reduced and stopped. At each state the line's words and figures, its texts at 4.5:1 or more against
their ground in both looks (the amber that passes through the working word as well), and the message
box and the conversation above it where they were before the first turn, to the pixel. The turn's
tokens as the line showed them at seven points: 96, 210, 330, 370, 382, 482, 612. At 640 and 460
pixels wide the line keeps its height and its parts stay inside it; under 480 it leaves out "Esc
stops". With motion reduced the word has no animation and the same word stood for 6.5 s.

Below 444 pixels the page is wider than the window, by its top bar, with or without the line.

Not tested: the line on the real engine (the ids and the log's lines are taken from the server's
code and from the format of real logs, which the host already reads); a turn of more than an hour
(its time then reads `1h 02m`); a screen reader (the line is not announced: its seconds change
every second); Chrome.

## The Keyhole app: the engine started from its own window (2026-11-27)

The chat window's host, started with `--app` (by `Keyhole.cmd`), owns the engine: the window opens
at once on a start screen, and the host starts, stops and restarts the engine itself through the
launch scripts, `code.sh` with `KEYHOLE_CLIENT=none`, which runs `chat.sh` with the mode's flags and
the rig's lock as before. The engine runs while the host holds the script's standard input open;
closing it (Stop, a restart, the window closed, the host ended) makes `code.sh` stop the engine and
`chat.sh` free the rig (`docs/chat.md`, "Starting it: the Keyhole app").

On the engine, one rig job, from a checkout with the engine built and the model files elsewhere:

```
bash rig.sh WHO 170 node chat/e2e-app.mjs --modes qwen,qwen-exact --models MODELS_DIR
```

Three runs, a context of 32,768 (the third with `--claude` and the stop as mended below):

| | `qwen` (started) | `qwen-exact` (restarted from `qwen`) |
|---|---|---|
| from the call to the engine's first answer | 31.5 s; 28.2 s; 32.7 s | 29.5 s; 29.9 s; 33.8 s, the first engine stopped in it |
| the load's own line | 28.7 s: 3,408 experts in VRAM, room for 8,642 in RAM (locked); 25.3 s: 3,382; 29.5 s: 3,323 | 26.4 s: 2,561 experts in VRAM, 8,642 in RAM (locked); 26.6 s: 2,527; 28.8 s: 2,439 |
| VRAM used of the budget the driver gave | 14.91 GB of 15.41; 14.84 of 15.32; 14.68 of 15.18 | 14.91 of 15.41; 14.82 of 15.36; 14.58 of 15.29 |
| RAM | 24.0 GB locked after 4.9, 5.2 and 6.7 s of asking | 24.0 GB locked after 4.9, 5.3 and 6.0 s of asking |
| a reply ("Say the word ready, and nothing else.") | "ready" in 18.5, 18.7 and 19.4 s, the first prompt read from zero | |

In the third run, after the chat's reply, Claude Code was opened through the app's own call (its
terminal there was Git's bash with no window, given `-p "Say the word ready, and nothing else."`):
it answered "ready" in 23.4 s, one request in the engine's log, and the chat's send was refused while
it ran. Claude Code also printed `[claude-code:unrecognized_model] {"model":"keyhole","query_source":"sdk"}`,
its note that it does not know the model's name. The stop at the end took 1.6 s, of which the engine's
process was still listed for 1.5 s after `code.sh` had ended (1.8 s at the restart before it). The
VRAM budgets fell from run to run (15.41 to 15.18 GB) with what other programs held of the GPU.

Every load asked about 5 s for its RAM: each came right after an engine had ended, another job's or
the app's own first one (`docs/setup.md`, "What can go wrong", says why Windows refuses at first).
The experts of `qwen-exact` at a context of 32,768 (2,527 and 2,561) are loads with the drafting head
in VRAM; the start screen shows them for that mode and context.

**A fault found and mended.** In the first run the app called the engine stopped 0.2 s after Stop,
when `code.sh` had ended, and Windows still listed the engine's process half a second later: a
restart could have begun its load while the old engine still held its memory. Waiting until the
process's exit code was set did not do (the second run: the code is set at once, while the process is
still listed). The app now asks Windows' process list, and says that an engine has stopped, and
begins the next one, only once its process is not listed.

**An engine that could not load.** A third run began a second after another job's engine had ended,
and the engine stopped at its first buffer: `wgpu error: Validation Error ... In Device::create_buffer
Not enough memory left`, after RAM was locked. The app showed it as an engine that ended by itself,
with the log's words, and freed the rig. The engine sized its VRAM by a budget that the engine before
it had not yet given back; the app's own restart cannot meet this, since it waits for the old process
to be gone, but a start right after another program's engine can.

Checks without the model (`node chat/host.mjs test app`, `node chat/test-app-page.mjs`) run the real
host and the real scripts, copied with the scripted engine in the engine's place: a start, a reply,
a stop with the engine's process gone and the lock freed, a restart into `qwen-exact` (`--head` and
no `--no-wait` in what the engine was given), an engine that ends by itself (the page says why in
the log's words), a start that fails (`qwen-lean` without its copies, in the script's words), a wait
for a held rig ended by Stop with its place in the queue removed, and the host's end with its engine
stopped. Ten values that would run a command, among them a context of `a[$(touch FILE)]` (bash runs
it in `code.sh`'s `$((ctx / 4))`), are each refused with 400, and no file is made.

**Settings, the first-run list, Claude Code.** The advanced settings reach the engine through the
scripts' switches and the engine's flags (`docs/chat.md` has the table); the check gives each one
and finds it in what the engine was started with. What this PC has, on the project's PC with the
model files named: every file fine by its size, RAM 23.1 GB free of 33.9 (the engine asks for 25),
three programs over 100 MB of the GPU's memory (two Edge processes, 144 and 116 MB, and Explorer,
330 MB), the rig free, the port free, Claude Code found, poppler missing; the look took 1,885 ms.
The terminal the app opens for Claude Code was checked by hand once, as the app builds its line: a
working folder named `a folder & 100% (odd)` was the script's folder, its arguments and variables
arrived, and `cmd`'s `start /wait` ended when the script did (2.9 s, the window included).

Not tested: the folder dialog (no check opens it), a screen reader, Chrome.

### What the app's window and host take

The engine locks 24 GB of the PC's 32 and fills the card, so the app has a budget: the host at most
40 MB private (70 MB working set), the window at most 300 MB private while a reply streams, no GPU
memory, and no more than 10 processes. Measured with `node chat/measure-app.mjs [--flags "..."]`:
the host in app mode over the scripted engine, a real Edge window as the host opens it (its own
profile under the system's temporary folder), each process of the window's tree read from
Windows' own counters, at the start screen, ten seconds into a reply of 79,380 characters, and
after it. One run each, on a PC where other work ran; working sets moved with Windows' trimming
under that load (a window at 756 MB idle stood at 310 MB while streaming), so private memory is
the figure to compare.

| the window's switches, besides its own | processes | private MB: start, streaming, after | GPU memory MB | processor s over the reply |
|---|---|---|---|---|
| none (as it was) | 15 to 16 | 414 to 482, 341 to 374, 377 to 395 | 60 to 66, 50 to 97, 54 to 62 | 20.7 |
| `--renderer-process-limit=1` | 15 | 457, 350, 365 | 81, 50, 75 | |
| `--disable-component-extensions-with-background-pages` | 9 | 308 to 312, 286 to 296, 365 to 384 | 81, 50 to 51, 50 to 61 | 36.6 |
| `--disable-gpu` | 16 | 329, 278, 269 | 0 | |
| `--enable-low-end-device-mode` | 15 | 444, 351, 268 | 78, 60, 55 | |
| `--disable-background-networking --disable-component-update` | 15 | 434, 371, 370 | 82, 61, 50 | |
| the component switch and `--disable-gpu` (taken) | 9 | 160 to 161, 193 to 197, 262 to 264 | 0 | 15.3 and 16.3 |

- Edge's own built-in extensions with background pages ran eight renderers of their own beside
  the page's one; the component switch removes them. The renderer limit did not.
- Without the GPU the window holds none of its memory (60 to 97 MB with it, about 25 to 35 experts'
  room at 2.76 MB an expert), and its processor time over the reply was not higher (15.3 and 16.3 s
  against 20.7 as it was; the processor seconds of single runs on a busy PC vary, 36.6 for the
  component switch alone).
- The host: 33 to 36 MB private and 58 to 68 MB working set, idle and streaming.
- Both switches are now the window's (`chat/host.mjs`, `WINDOW_FLAGS`). How smoothly a long reply
  scrolls without the GPU was not measured (no frame times were taken).

Four Edge browsers with no window and the default profile's flags ran beside every run, the same
before and after each (86.6 MB of GPU memory between them); one of them was replaced by Edge's own
background browser during the runs (`--no-startup-window /prefetch:5`, no profile of these runs).
`Keyhole.cmd`'s way in, `node chat/host.mjs --app --detach` with scratch settings: the starter ended
in 98 ms, the host and its window were up 1.8 s after, the host ended 2.6 s after the window was
closed as a person closes it, and no browser of the window's profile was left.

**`Keyhole.exe`'s own window** (`app/native`: Tauri 2.13.0, WebView2 158.0.4370.45) against the Edge
window, each in a rig job of its own on 2026-12-04, with nothing else of the rig running:
`node app/tests/measure-app.mjs` and `node app/tests/measure-app.mjs --native
app/native/target/release/Keyhole.exe`, twice each, the same host, the same scripted engine and the
same reply of 79,380 characters. Keyhole.exe gives WebView2 the Edge window's two switches
(`--disable-gpu --disable-component-extensions-with-background-pages`, with `--disable-extensions`);
its tree is Keyhole.exe itself and WebView2's processes, here opened on the check's host by `--url`
(in the app, Keyhole.exe also starts the host, whose figures are the same either way).

| the window | processes: start, streaming, after | private MB: start, streaming, after | working set MB at the start | GPU memory MB | processor s over the reply |
|---|---|---|---|---|---|
| Edge (`msedge.exe --app`), two runs | 9, 8, 8 | 168.3 and 169.9, 227.6 and 226.6, 385.8 and 401.0 | 469.7, 471.8 | 0 | 101.4 in 93.3 s; 91.8 in 86.0 s |
| Keyhole.exe (WebView2), two runs | 7, 7, 7 | 124.8 and 124.2, 188.1 and 187.8, 297.6 and 331.2 | 366.4, 362.4 | 0 | 86.0 in 101.7 s; 86.6 in 86.7 s |

- Keyhole.exe's window takes about 44 MB less private memory at the start (a quarter), 39 MB less
  while a reply streams, 55 to 103 MB less after a long reply, and two processes fewer: WebView2 runs
  no second renderer and no WinrtAppIdService or Extractor utility. Keyhole.exe's own process is 3.9
  MB private (23 MB working set). Neither holds GPU memory.
- The processor time over the reply is about the same, near one core in both (0.85 to 1.0 of a core
  for Keyhole.exe, 1.07 to 1.09 for Edge). It is far above the 15.3 and 16.3 s recorded above for the
  same check: the page has grown since, and the scripted engine's pieces, 5 ms apart as written, came
  15 ms apart on these runs (Windows' default timer; Node's `setTimeout(5)` measured 15.3 ms here), so
  the reply took 86 to 102 s and was drawn over more frames. How smoothly a reply scrolls in either
  window was not measured.
- The host: 36.5 to 37.1 MB private idle and 38.2 to 40.9 while a reply streams, in all four runs.
- Keyhole.exe's first run shared its job with a run of Edge that the job's time limit cut in its
  reply (175.7 and 186.1 MB private at the start and streaming); that run is left out of the table.

The release with Keyhole.exe, end to end through its window: `node app/release/pack.mjs` (98 files,
47.8 MB), the zip unpacked into a folder with a space in its path, then one rig job of
`node app/tests/e2e-native.mjs --exe ".../un packed/Keyhole-0.1.0/Keyhole.exe" --models DIR`
(settings, conversations and WebView2's data in a scratch folder; the release's own Node.js and
engine, a build of the same morning). The Start page was up 0.5 s after
Keyhole.exe started, its page 1,224 by 821 px at this PC's scale of 100%; the folder dialog opened
from the page's "Choose…" was Windows' own ("Choose a folder", a window of Keyhole.exe's) and, closed,
left the folder as it was; `qwen` was ready 30.3 s after the start, and the reply ("ready") came in
14.6 s. Closed by WM_CLOSE as its close button sends it: the engine's watcher had ended 1.2 s after,
WebView2's processes 2.0 s, the engine 2.4 s, the host and Keyhole.exe 4.1 s, and nothing of its tree
was left. A run before it failed because the models' folder was given only as `KEYHOLE_MODELS` in the
check's environment, which a start of the app does not read (it reads the setting "Model files"); the
check now writes that setting. A second Keyhole.exe started while the first ran ended in 9 ms with the
first one's window brought forward (`node app/tests/shell.mjs` checks the host's side of the link:
the address, the dialogs' answers and a cancel, and the host's end 1.5 s after its input ends). Not
checked: a folder or file chosen in the dialog by a person (only the dialog's opening and closing, and
the answers given through the link), a PC without Node.js or the VC++ runtime (Keyhole.exe imports no
`vcruntime140.dll`: Tauri links the C runtime statically; it imports only Windows' own DLLs), Windows 10,
another display scale.

### The app's screens kept to the window

The screens were redrawn compact: a mode on one line (name, word, phrase, speed) and two lines on
the chosen one; effort and context side by side; the shelf three lines and one of what to expect,
its sources behind a disclosure; this PC one line, with only what is not fine spelled out under it;
two columns on the start screen where it is wide enough, one with Start kept in view where it is
not; settings as a dense grouped list. Each screen's whole height (its top and all it would
scroll), in a headless Edge whose page is 1,216 px wide and 808 or 774 px tall, less than an app
window of 1,240 by 860 shows:

| Screen, state | Before (main 502b2d3) | After |
|---|---|---|
| Start, first run, a model file missing | 2,632 | 808 (no scroll) |
| Start, returning, every file there | 1,436 | 774 (no scroll) |
| Start, the engine running | 1,516 | 774 (no scroll) |
| Start, after the engine ended by itself | 2,732 (the list of this PC open) | 774 (no scroll) |
| Start, narrow (640 wide) | 1,734 | 836, Start kept in view |
| Engine, running | 1,063 (2,132 with the list of this PC) | 808 (no scroll) |
| Settings, the advanced ones closed | 808 | 774 (no scroll) |
| Settings, the advanced ones open | 3,041 | 1,439, the advanced ones 1,172 (1.5 screens) |

(Before: `heights.mjs`-style measures of the same states on main's screens, and the earlier
pictures for the first run and the ended state; after: `node chat/test-app-page.mjs`, which now
holds the bars: a returning person's start, the running start, the engine's screen and the plain
settings no taller than the page; the first run and a failed start at most two pages; the
advanced settings at most two pages; Start in view in a narrow window.)

The window's memory with the compact screens is as before. `node chat/measure-app.mjs` with main's
screens and with these, in turn, twice: private memory 150 and 143 MB against 142 and 158 at the
start screen, 214 and 210 against 203 and 197 while a reply streams, 270 and 264 against 270 and
274 after it; 8 or 9 processes and no GPU memory either way; the window's processor time over the
reply 14.5 and 14.1 s against 17.1 and 13.4. A run before them, while another job built the
engine, gave 70.7 s; the pair after it did not show it again.

### The engine's panel in the side bar

What the engine is doing left the chat's top bar for a panel at the foot of the side bar, right
above the app's four entries: the state with its lamp and the speed, then the Engine screen's facts
a compact row each, drawn from the one function the Engine screen draws from (`chat/web/facts.js`),
by the one-second timer the page already had and no new call to the host. Each fact has a short form
there (`qwen · low · 32k`, `3,589 VRAM · 8,642 RAM`, `421 tok · 35.1 tok/s`, `1 request · 421 tok`)
that fits its row whole, the Engine screen's words staying its title and what a screen reader says;
the page checks find no value of a running engine's cut, and every mode's word with effort medium
and a context of 128k fits as well. It is no link and takes
no focus; with the side bar closed the top bar keeps the lamp and the state's word. At the
window's size the side bar holds the panel with every fact and the four entries under it, and
the conversations above keep at least 40 px to scroll in (`node chat/test-app-page.mjs` checks it:
the panel under 260 px tall). The screens' heights are as before: the returning start screen, the
Engine screen with the engine running and the plain settings fill the window and no more, as does
the first run; the advanced settings are 1,439 px, under two windows. Memory is as before:
`node chat/measure-app.mjs` with main's page and with this one, in turn, twice: private memory 157.8 MB against 157.4 and 157.1 at the start screen (the
first run of main's did not print it), 200.4 and 201.7 against 195.8 and 196.0 while a reply
streams, 275.8 and 268.1 against 274.4 and 274.2 after it; 8 or 9 processes and no GPU memory
either way; the window's processor time over the reply 13.2 and 14.2 s against 15.3 and 14.5.

## One job on every Qwen mode, in the app (2026-11-27)

Four real sessions in the Keyhole app on main 4de85c6, the same job in each (one HTML file of about 600
lines), a folder of its own, effort medium, a context of 131,072, commands not asked about. One run each;
no control was run. From the engine's log of each start and the app's lines:

```
python lab/session_log.py RUN.log --table
```

| | the default (`qwen`) | `qwen-lean` | `qwen-exact` | `qwen-q8` |
|---|---|---|---|---|
| the job | done | stopped after 13 minutes, not done | done | cut off in its third request |
| requests | 13 | 19 | 17 | 2 |
| the turn | 424 s | 798 s | 1,066 s | 335 s |
| written | 13,258 tokens at 35.4 tok/s | 23,855 at 36.6 | 21,282 at 22.5 | 2,427 at 8.2 |
| of it thinking | 1,796 | 6,545 | 6,251 | 2,057 in the first request |
| the context after the last request | 15,946 (12%) | 33,071 (25%) | 28,679 (22%) | 3,680 |
| experts in VRAM at the load | 3,271 | 3,575 | 2,324 (the drafting head is in VRAM) | 1,724 |
| picks stood in for | 4.5% | 4.5%, and 9.2% past 30,000 tokens held | none | none |
| calls, and those that failed | 15, 1 (an Edit) | 23, 3 (Bash) | 21, 1 (Bash) | 1 |
| replies with call markup in another shape | 0 | 1 (arguments that are no JSON object) | 0 | 0 |
| sheds | 0 | 0 | 0 | 0 |

- **How long a job takes followed the tokens written, not the speed of a token.** The default was done in
  7 minutes with 13,258 tokens; exact wrote 21,282 and took 18; `qwen-lean` wrote a token as fast as the
  default and had written 80% more than the default's whole job, with 3.6 times its thinking, when it was
  stopped unfinished.
- **No shed again**: the largest context held 33,071 tokens, under the mark of 49,152, so the shed is still
  without a real session.
- **The 8-bit session ended at a reset of the GPU's driver**, logged by Windows a moment after another
  program was opened beside the engine. The engine held 14.93 GB of a budget of 15.43: it leaves 0.5 GB of
  its budget free at the load and looks at the budget no more. What it must leave for another program was
  measured after (`results/qwen-vram.md`: about 1.07 GB can be taken beside an engine before its memory
  moves, and a browser's first seconds take 1.2). The session says nothing about the 8-bit file's worth.

Not examined: what the files written do, which is not this record's matter. Not tested: the same job a
second time in any mode; `qwen-lean` to the end of the job.

## Three more sessions in the app, and the first shed in one (2026-11-27)

Three real sessions in the Keyhole app on main c848073, effort medium, a context of 131,072, the engine
leaving 1.2 GB of the GPU's memory free (14.37 to 14.45 GB used of a budget of 15.57 to 15.66). One run each;
no control was run. From the engine's log of each start and the app's lines:

```
python lab/session_log.py RUN.log --table
```

| | `qwen-fixed8`, one job | the default (`qwen`), four short turns | `qwen-fixed8`, one long job |
|---|---|---|---|
| requests | 19 | 14 | 44 |
| the turns | one, 693 s | four, 386 s in all | one, 1,967 s |
| written | 17,591 tokens at 33.8 tok/s | 12,080 at 37.3 | 46,731 at 28.6 |
| of it thinking | 5,022 | 7,871 | 17,567, closed at the cap in 4 replies |
| read | 3,055 tokens in 61 s | 3,300 in 50 s | 23,466 in 288 s |
| the largest prompt | 20,199 | 9,386 | 51,295, shed to 14,984 |
| the context after the last request | 20,646 (16%) | 10,356 | 20,326 |
| experts in VRAM at the load | 3,079 | 3,141 | 3,050 |
| picks stood in for | 5.0% | 3.2% | 5.5%, and 8.1% past 30,000 tokens held |
| calls, and those that failed | 22, 4 (3 Bash, 1 Edit) | 13, 1 (a Write) | 43, 6 (4 Edit, 1 Bash, 1 Write) |
| replies with call markup in another shape | 0 | 0 | 0 |
| sheds | 0 | 0 | 1 |

- **The shed ran in a real session for the first time, and the session went on.** At the 39th request
  the prompt was 51,295 tokens, past the mark of 49,152 that the launcher sets at this context: 34 steps of
  the history left for their short form, the prompt was 14,984 tokens, and 13,585 of them were read again
  from token 1,399 in 124.3 s (109 tokens a second, 6.3% of the turn). Five more requests followed, with no
  call in another shape; they read 1,634, 1,111, 38, 700 and 38 tokens anew, where the requests before the
  shed read 20 to 145 with five exceptions (302 to 1,076).
- **Past 30,000 tokens held the long job wrote at 25.2 tok/s, 31.2 before** (14 and 17 replies of 300 tokens
  or more), with 51.8% of the picks from VRAM for 62.4%, as the context's keys and values take the experts'
  place there.
- **`qwen-fixed8` wrote its first job at 33.8 tok/s.** The default's job of the afternoon had 35.4 with
  192 more experts in VRAM (the engine then left 0.5 GB free, not 1.2): not a pair to compare, which
  `results/qwen-mixed.md` has.
- The first job's turn holds a wait for a person's answer to a question about a command (1 asked): the
  engine's own reading and writing are 582 s of its 693.

Not examined: what the files written do, which is not this record's matter; whether Windows logged a GPU
timeout that evening. Not tested: the same job a second time in either mode; a second shed in one session.

## Nine sheds in one session, and the steps left whole bounded by tokens (2026-11-28)

**What the sheds cost.** A session of 149 requests in the app: Qwen3.8-Flash-Next never waiting, a context of
131,072, the launcher's mark of 49,152 with four steps left whole, one turn of 7,148 s by the app's line. From the
engine's log (`python lab/session_log.py LOG --table`): it wrote 160,094 tokens in 5,231 s (30.6 tok/s; 124,190 of
them thinking) and read 187,969 in 1,847 s. Nine sheds read 146,503 tokens again in 1,233 s: 17% of the turn, 78%
of all it read. Each shed by its line of record, and what it read again by the log's own counts
(`python lab/session_log.py LOG --rules`, its first lines: the steps a shed put away are what they held whole less
what it freed):

| request | the prompt before and after | read again | seconds | of it the steps put away, short | and the steps left whole |
|---|---|---|---|---|---|
| 51 | 50,573 to 19,249 | 17,812 | 147.9 | 11,458 (46 steps) | 6,315 |
| 79 | 49,354 to 29,748 | 16,818 | 139.4 | 6,270 (28) | 10,544 |
| 82 | 54,431 to 47,378 | 28,177 | 229.3 | 533 (3) | 27,640 |
| 88 | 65,212 to 37,919 | 18,184 | 149.5 | 2,015 (6) | 16,165 |
| 91 | 51,614 to 45,118 | 23,370 | 187.6 | 712 (3) | 22,654 |
| 100 | 58,337 to 31,894 | 9,433 | 83.8 | 3,775 (9) | 5,654 |
| 114 | 49,645 to 32,963 | 6,728 | 64.0 | 4,169 (14) | 2,555 |
| 127 | 53,580 to 47,132 | 16,728 | 141.8 | 2,427 (13) | 14,297 |
| 145 | 61,276 to 42,084 | 9,253 | 89.6 | 3,701 (18) | 5,548 |

(and 39 tokens between where the system text ends and the first step at the first shed, 4 of a step's tags at
each of the others.) Writing ran at 33.2 tok/s up to 30,000 tokens held and 30.5 above (26 and 64 replies of 300
tokens or more).

**Why they freed little and read much.**

- **A shed reads again all that follows its old edge**: the steps it puts away, in their short form, and every step
  it leaves whole. 111,372 of the 146,503 tokens (76%) were the four steps each shed left whole.
- **Four steps were up to 27,640 tokens.** `--shed-whole 4` counts steps, and this session's steps were mostly
  thinking: 1,370 tokens whole and 256 short on average, and one of 12,791 (request 79's reply: 8,201 tokens of
  thinking, and a result of 4,426) (`--rules`).
- **The sheds that freed least put away few steps.** Request 82's three (75 to 77) were 7,586 tokens whole and 533
  short: the shed freed 7,053 and read 28,177 again, and the prompt stayed at 47,378, 96% of the mark. Request 91
  freed 6,496 for 23,370 read again, request 127 6,448 for 16,728. A shed is taken if it frees an eighth of the
  mark, 6,144.
- **The wait between sheds held, and does not help here.** A shed comes when the prompt holds the mark and a
  quarter of the mark more than the last shed left: after 82 left 47,378 the next came at 65,212 (request 88).
  What a shed frees is the steps between its old edge and the four it keeps, however large those four are.

**Rules against the launcher's, on this session's steps** (`python lab/session_log.py LOG --rules`; its first lines
say how it counts). A step is a reply and what came back to it; a short step keeps its answer, 130 tokens of its
call at most and 360 of its results, fitted on the nine sheds above: the arithmetic's short form of the steps each
shed put away is within 244 tokens of the log's (11,488 for 11,458 at the first, 956 for 712 at the fifth). A shed
reads again from its old edge, at the log's own 118.8 tokens a second; writing is charged by the prompt, on the line
through the log's two bands (34.0 tok/s at 10,000 tokens, 31.8 at 30,000, 29.9 at 50,000, 28.2 at 70,000). The
launcher's rule replayed sheds at the log's requests six times of nine (51 to 100; then 113, 126 and 141 for 114,
127 and 145) and reads 142,721 tokens again where the log has 146,503. It assumes the model takes the same steps
under every rule.

| rule, at 131,072 | sheds | read again | | largest prompt | mean prompt | writing | both | against the launcher's |
|---|---|---|---|---|---|---|---|---|
| the launcher's: 49,152, four steps whole | 9 | 142,721 | 1,201 s | 56,253 | 34,572 | 5,163 s | 6,364 s | |
| **and of those, no more than leave 4,096 tokens out of their short form** | 8 | **78,023** | **657 s** | 49,847 | 32,224 | 5,112 s | 5,769 s | **-595 s** |
| ... no more than leave 1,024 out | 8 | 67,750 | 570 s | 49,130 | 32,081 | 5,104 s | 5,674 s | -690 s |
| ... 2,048 | 8 | 67,750 | 570 s | 49,130 | 32,081 | 5,104 s | 5,674 s | -690 s |
| ... 6,144 | 8 | 68,595 | 577 s | 49,847 | 32,248 | 5,091 s | 5,668 s | -695 s |
| ... 8,192 | 8 | 82,221 | 692 s | 52,278 | 32,746 | 5,112 s | 5,803 s | -560 s |
| one step whole | 8 | 66,787 | 562 s | 49,146 | 32,131 | 5,104 s | 5,666 s | -698 s |
| two steps whole | 8 | 73,117 | 615 s | 49,045 | 32,338 | 5,107 s | 5,723 s | -641 s |
| a shed frees a quarter of the mark, else it leaves fewer whole | 9 | 114,128 | 960 s | 52,278 | 33,099 | 5,129 s | 6,089 s | -274 s |
| a shed frees half of the mark, else it leaves fewer whole | 6 | 52,242 | 440 s | 60,702 | 33,203 | 5,116 s | 5,556 s | -808 s |
| a shed leaves fewer whole until the prompt is half of the mark | 8 | 58,307 | 491 s | 49,146 | 32,351 | 5,086 s | 5,577 s | -787 s |
| the next shed an eighth of the mark later, not a quarter | 10 | 137,867 | 1,160 s | 50,777 | 33,186 | 5,126 s | 6,286 s | -78 s |
| the next shed half of the mark later | 6 | 113,555 | 956 s | 70,703 | 37,546 | 5,220 s | 6,176 s | -188 s |
| a mark of 40,960 | 11 | 158,677 | 1,335 s | 55,577 | 32,982 | 5,132 s | 6,468 s | +104 s |
| ... and the bound of 4,096 | 11 | 97,956 | 824 s | 47,869 | 30,085 | 5,068 s | 5,892 s | -472 s |
| a mark of 57,344 | 6 | 86,225 | 726 s | 57,019 | 37,595 | 5,175 s | 5,901 s | -463 s |
| ... and the bound of 4,096 | 5 | 47,320 | 398 s | 57,283 | 35,380 | 5,141 s | 5,539 s | -825 s |
| a mark of 65,536 | 5 | 71,214 | 599 s | 65,407 | 41,954 | 5,221 s | 5,821 s | -543 s |
| ... and the bound of 4,096 | 4 | 42,150 | 355 s | 65,481 | 40,177 | 5,185 s | 5,540 s | -824 s |
| never | 0 | | | 205,474 | 96,568 | 6,205 s | | no room for a reply from request 82 |

- **Any bound on what the steps left whole hold halves what the sheds read**: 66,787 to 82,221 tokens for
  142,721, from one step whole to a bound of 8,192. Which bound reads least depends on where the sheds land against
  the session's largest steps, not on the bound: 6,144 reads less than 4,096.
- **The rule built is the launcher's with the bound of 4,096**: four steps whole at most, as before, and of them only
  as many as leave 4,096 tokens or fewer out of their short form, the newest one whatever it holds. That is about
  four steps of the size two earlier sessions averaged (1,150 to 1,400 tokens whole) and three of this one's, and a
  session whose newest four steps leave no more than that out sheds as it did. On this session, by the arithmetic: 78,023 tokens
  read again for 142,721 (657 s for 1,201), a largest prompt of 49,847 for 56,253, and 595 s less in all, 8.3% of
  the turn's 7,148 s.
- **Not built.** A higher mark with the bound read less again here (57,344: 47,320 tokens; 65,536: 42,150), some 230
  s less in all than the bound at 49,152. Both hold more context (a mean prompt of 35,380 and 40,177 for 32,224), the
  second past this log's largest prompt (59,337), where the writing is the line extended; and one session does not
  choose a mark. A shed that leaves fewer whole until the prompt is half
  of the mark, or until it frees half of the mark, changes every session that sheds, whatever its steps hold; the
  second also skips sheds that cannot free that much, and its largest prompt was 60,702. A shorter or longer wait
  between sheds moved little, and a lower mark read more.
- **At the launcher's smaller contexts** (the same steps, which a client would meet otherwise there): at 65,536
  (32,768, two steps whole) the bound reads 98,515 tokens for 128,527 and leaves room for a reply throughout, where the
  launcher's rule leaves none from request 138; at 32,768 this session's short form alone fills the context from
  request 76 or 77 under either.

**The rule in the engine** (`engine/src/server.rs`: `keep`, `rendered`; `engine serve --shed MARK --shed-whole K
--shed-whole-tokens T`, T 4,096 unless given).

- What the newest k steps leave out is measured by rendering: the prompt with all but them short, less the prompt
  with every step short. A step's short form is made of that step alone, so the two differ in those k steps only,
  and the measure is the same through both chat formats. A shed renders the conversation up to K + 1 times more
  before it reads.
- The edge remembers how many steps its shed left whole: a request with fewer after the edge than that is another
  conversation (a client took steps back), as it was with K, which every shed left before.
- A shed can now come with K or fewer steps after the edge, when the oldest of them hold much: the count alone had
  nothing to shed there.
- `--shed-whole-tokens 0` is the rule as it was; `--shed 0` is no shedding, as `KEYHOLE_SHED=0` was for the
  launchers (a mark of 0 shed at nearly every request before; no launcher gave it).
- The launchers give the same flags as before, the bound being the engine's default, and the app's setting "Steps
  left whole" keeps its values; its line now says that they are a most.

**Checked**, on commit 5d326c9 (each line a rig job; `E`, `FN`, `C` as `results/README.md` names them):

```
cargo test --release --offline --manifest-path engine/Cargo.toml        # 125 passed
E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin    # 27 of 27
python -I lab/shed.py E FN C/qwen-engine/warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0          # all checks passed in 141 s
python -I lab/shed.py large E FN C/qwen-engine/warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0 --shed-whole-tokens 0   # in 142 s
python -I lab/shed.py large E FN C/qwen-engine/warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0    # in 62 s
```

- `lab/shed.py` (3,538 experts in VRAM): the prompts and sheds it gave before ("Stale parts of a history leave the
  prompt", above), 4,352 tokens to 2,570 read again from token 416 (2,154) and 5,280 to 3,426 from token 1,249
  (2,177); asked for the line, the model called Read and answered with it. Its steps are 651 tokens whole and 209
  short, so the bound leaves two whole as before.
- `lab/shed.py large` (its first lines say what it sends): the notes' first part written and read back, then in every
  request a step that thinks at length and writes a line and a short step that reads it back, 5,746 tokens the two
  (the second request's 7,473 against the first's 1,727); `--shed 5000 --shed-whole 2`. The same script under both
  rules, all checks passed in each:

| | the rule as it was (`--shed-whole-tokens 0`) | the bound of 4,096 |
|---|---|---|
| request 2, 4 steps | 7,473 tokens to 6,589, two steps whole: 6,173 read again in 48.2 s | 7,473 to 976, the newest whole: 560 in 9.0 s |
| request 3, 6 steps | 12,365 to 6,752: 5,914 in 43.2 s | 6,752 to 1,109: 193 in 2.6 s |
| read again at the two sheds | 12,087 tokens in 91.4 s | 753 in 11.6 s |
| experts in VRAM; the run | 3,538; 142 s | 3,507; 62 s |

  Here the script writes the steps: under the bound a large step that comes in the request that sheds is never read
  whole, where in a session the model wrote it and the context held it already. The comparison is of what each shed
  read, which both rules count alike.
- The unit tests (`engine/src/server/messages.rs`): `the_steps_left_whole_leave_little_out` (steps with a large one
  every third: four whole read 130,850 tokens again in 19 sheds, a bound of 2,000 read 84,850 in 18, its first shed
  putting the large step third from the newest into the short form; three steps after the edge with the oldest
  large, where the count has nothing to shed and the bound sheds it; fewer steps after the edge than its shed left
  whole, another conversation) and `a_shed_leaves_whole_what_the_bound_allows` (the scripted session of the section
  above with a bound under what two of its steps leave out, through Qwen's format and gpt-oss's: the newest step
  alone whole at every shed, and the edge holding through the requests after it). The tests before them run with
  the bound at its default and pass as they did.

**Not tested.** What a history shed this way does to the model's work: the arithmetic assumes the model takes the
same steps, and the large session asks the model nothing. The step before the newest now loses its thinking and long
parts whenever the newest ones leave more than 4,096 tokens out; whether the model then reads files again more often,
or plans worse, is not measured. A real session with the bound. The arithmetic charges the writing by the prompt
alone, while experts that leave VRAM as a context fills do not come back after a shed (`qwen4.rs`, `make_room`).
gpt-oss-120b; the chat window through the new rule (its host reads `keyhole_shed` as before). No control was run.

## A session after the moves' copy engine and BAR: 53.8 tok/s (2026-12-04)

A real session of Claude Code on the engine, through `code.sh` in its default mode: never waiting,
the drafting head, the rank-32 Swift-1.5 LoRA, a context of 65,536 shed at 32,768 with two steps
left whole. `main` had the moves on the copy engine and packed straight into VRAM (`results/qwen.md`).

```
python -I lab/logparts.py results/cache/code.log
python -I lab/session_log.py results/cache/code.log --shed
```

- **Speed.** 26 requests wrote 58,032 tokens in 1,078 s: 53.8 tok/s. That was 56.2 tok/s at
  prompts under 16k and 52.7 from 16k to 32k; no prompt passed 29,760 tokens. Reading took 33,404
  prompt tokens in 236 s. The sessions of 2026-11-30, before the two changes, wrote 46.9 and 46.3
  tok/s, and 47.5 and 49.7 in the same two bands. They did other work. The head kept as much as
  then: 3.19 tokens a pass and 79% of drafts, against 3.12 and 78%.
- **Where a token went.** The CPU's experts took 9.42 ms of 18.6 ms a token (47.4 us an expert), and
  the GPU waited 4.39 ms for their sums. VRAM held 54.2% of the picks, RAM 45.6% and the drive
  0.15%; 4.9% were stood in for. By thirds of the session the speed was 57.1, 57.4 and 49.3 tok/s,
  as VRAM's share fell from 59.7% to 49.2% and the CPU's experts rose from 8.2 to 10.8 ms a token.
- **What was written.** Calls were 50,568 of the 58,032 tokens (87%), mostly files written whole.
  Thinking took 7,382 and answers 82. The head's first pick was the written token at 95.3% of the
  calls' tokens and 79.6% of the thinking's.
- **The calls.** The client's transcript holds 23 calls:
  - 15 ran as meant.
  - 5 were Bash calls whose whole command was the line the server puts in place of a long argument
    of an earlier step ("[N characters of this argument are no longer shown ...]"). The model wrote
    the line itself: the count in three of them was 97, and the server shortens no string of 400
    characters or fewer. Bash stopped at the line's apostrophe (exit code 2).
  - 1 file written in one call was cut by the reply's room (16,384 tokens at this context). The
    file tool kept its 30,026 characters, as built, and the next call sent the path and the mode.
  - 2 failed in a script of the model's own, written to patch a file. The server's log also counts
    2 replies with a call whose arguments were no JSON object; in one of them the client went away
    in the middle of the reply.

## The server's note in a new call (2026-12-04)

**What happened.** In the real session of the section above (`serve --shed 32768 --shed-whole 2`, a context
of 65,536, never waiting, with the drafting head and the rank-32 Swift-1.5 adapter), 5 of the 23 calls the client
received were the server's note in place of a command: the whole `command` of a Bash call was the line a short
step showed in place of a long argument (`[N characters of this argument are ... read the file to see what it
holds.]`), its count made up (97, 97, 423, 1725, 97: the server shortens strings of more than 400 characters only).
Bash failed on the note's apostrophe each time (exit code 2). The first came two requests after the first shed,
whose short steps showed three files' text and one long Bash command (a Python script in a heredoc) as that note;
the model's thinking before two of the five planned a patch script, and it wrote the note where the script
belonged. Once one such call was in the history, whole (it is under 400 characters), the model wrote the next one at
once. The same session had cut a long write by the reply's limit, and the file writer had answered that the text was
kept and asked for a call with the path and no content: so the model had seen text taken as given without being
written out, besides the note's own words that "the call ran with the full text".

**What changed** (`engine/src/server/shed.rs`, `generate.rs`):

- **The rendering.** A long string of a call in a short step is now `…` (one character, which no command, file or
  edit is), and the result that answers the call begins with the note: "[The server's note: in the call above, …
  stands for the N characters of \`command\`, which the server has since taken out of this earlier step to make
  room. The call ran with the full text, and what you did and said then stands. A new call is always written with
  its text in full.]" (each long string named, with its characters). The note is no longer where a call's text goes.
  `KEYHOLE_SHED_NOTE=0` renders the note in the call as before, for comparing. The short form is still made of its
  step alone; a long result is shortened as before.
- **The guard.** The server holds a call's pieces back from its start until the turn ends, and what follows them;
  a call that passes 2,048 characters of arguments with no mark in them flows on as it is written, but for its newest
  piece, so the chat window still shows a long file being written. At the turn's end, a call that holds `…` as a
  line of a string, or one of the server's notes with its count (`noted`: a text that only speaks of the notes has no
  count, or no bracket, and passes), is never sent. For Qwen the server ends the model's turn there, answers it with
  a result of its own ("Not run: the server held this call back. In place of its own text it held the mark that the
  server puts into earlier steps of the conversation where it took a long text out to make room, and that mark is
  never a call's text. Write the call again with its whole text."), opens a new turn with its thinking closed, and
  the model writes on, up to two times, in the same reply: the client sees only what follows. Else (gpt-oss, a reply
  at its limit, the third time), the reply ends without the call and with a line that says so. A turn written on
  is not remembered as the model's own tokens: the client's next request is read again from where the reply began.
  The log says each time: `msg_N: 1 of the turn's calls held the server's mark for a shortened text in place of
  their own, and nothing of them was sent; the model writes on after the server's answer (turn 2 of 3)`.

**Measured.** `lab/shed_copy.py` replays a request again and again on one server (the model file's sampling,
temperature 1: every reply another draw) and sorts the calls the client got; the server's log says which turns it
held back. The request that showed the failure is that session's own at its first note-copied call, rebuilt from the
client's transcript (not in the repository; `--counts` prints kinds and tools' names only), shed at once by a mark
of 16,000: 40,393 tokens to 7,139, six steps short, two whole. One rig job each (`rig.sh shed 180`), 23 to 31 s to
load, 53 s to read the prompt, 3 to 12 s a reply:

```
KEYHOLE_LORA=$MAIN/models/lora/Qwen3.8-Flash-Next-Swift-1.5-LoRA.gguf python -I lab/shed_copy.py E FN C/qwen-engine/warm-wiki-1200.bin \
    --body REQUEST.json --counts --shed 16000 --until 155 --ctx 65536 --ram-gb 24 --no-wait 0 --head $MAIN/models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf
```

| build, rendering | replies | turns in which the model wrote the mark | calls with the mark the client got | the client's calls |
|---|---|---|---|---|
| before (main 7fe2323), the note in the call | 17 | 3 (all Bash; 3 of its 5 Bash calls) | 3 | 12 Read, 2 Bash, 3 Bash with the note |
| this work, `KEYHOLE_SHED_NOTE=0`: the note in the call, the guard | 11 | 4 first turns, and once the turn after (5 held) | 0 | 10 Read, 1 Bash |
| this work: `…` in the call, the note in its result, the guard (three runs) | 27 (11, 6, 10) | 1 (held; the model then read a file) | 0 | 9 Read, 18 Bash |

- **The rendering alone** is what the model writes in a first turn: with the note in the call, 7 of 28 first turns
  (25%) over the two runs that showed it, every one a Bash call whose whole command was the note; with `…` in the
  call and the note in its result, 1 of 27 (4%). Which mark that one call held is not known: the log began to name
  the mark (`… as a line`, `the note a short call showed until 2026-12-04`, ...) a build later, and the run after it
  held none. The model also set out to run a command more often on the new history: 18 of 27 replies were Bash,
  all sound, where on the old one 10 of 28 first turns were (7 of them the note), the rest reading a file back.
- **The guard alone** sent none of the 5 turns that held the note; after the server's answer the model wrote a
  sound call in all 4 replies (3 Read, 1 Bash), once only at the second try. A reply that is held back costs the
  turn's tokens again and the server's answer (some 70 tokens read); the next request reads the reply again from
  where it began.
- **Both** are kept: the rendering takes away most of what the model copied, the guard makes sure that what it still
  writes of a mark never runs. The runs of the new rendering were on this work's builds as they came (the last two
  differ from the first only in the log's words and in `noted` passing a quoted note without its count).

The history this script writes by itself (a page of this repository's app written into a folder, a patch script in
a heredoc, a write cut by the limit and finished as that session's was; the script's first lines say what it sends)
did not bring the model to copy the note on the build before: 0 of 23 replies in three versions of the history
(`docs/negative-results.md`). It stays as a check that the model's calls on a shed history are sound: on this work,
7 replies (the same command as above without `--body`, `--counts` and `--shed`), 0 with a mark, none held back, 7
sound (4 Read, 2 writes of a next module, 1 Bash), where its last version on the build before gave 6 sound (1 Read,
1 write, 3 Bash, 1 Edit). The shed prompt is 5 tokens longer there (2,647 for 2,642) and 5 on the real request (7,144
for 7,139): the note in a result for the note in a call.

Checked on this work (one rig job each): `cargo test` 153 passed (`a_call_that_holds_the_mark_is_known`,
`calls_are_held_until_the_turn_ends`, and the short forms' tests on `…` and the result's note, through Qwen's format,
chat completions and gpt-oss's); `E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin`
27 of 27; `python -I lab/serve.py all E M20 C/wiki-20b.bin --ram-gb 1` all checks passed (the streamed call and its
ids among them); `python -I lab/shed.py E M20 C/wiki-20b.bin --ram-gb 1 --ctx 16384` all checks passed in 37 s, the
sheds 4,938 tokens to 2,482 and 4,840 to 3,203 (2,401 and 3,068 in the record above: the note in a result is some 27
tokens longer a string than the line was in the call, on gpt-oss's format), and after them the model called Read for
the file. The model's forward pass is not touched: the other gates were not run.

**Not tested.** A real session on the new build. The retry through the chat window's host and through chat
completions' clients (the server's loop is the same; the unit tests cover the hold, not the retry, which needs the
model). gpt-oss holds a marked call back and ends the reply with the line; it was not run on a shed history. A mark
the model writes in the middle of a long file past 2,048 characters is sent without its call's end, so that no client
runs it, and not written on: no such call was seen. Whether the model works better or worse after acting sooner: on
the real request it read a file back in 9 of 27 replies where it did in 22 of 28 before, and what its commands then
did was not followed (one request, no session). No control was run.

## The effort's caps taken out (2026-12-07)

The models' makers set no cap on thinking. Qwen4-35B-A3B's card (huggingface.co/Qwen/Qwen4-35B-A3B, "Best
Practices", read on 2026-12-07) gives for thinking mode temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence and
repetition penalties off; the model files' `general.sampling.*` hold the first three, and the server takes them where
a request gives none, as the app and Claude Code do. The card has thinking on by default at the effort high,
recommends it for coding and agentic work, and allows up to 262,144 tokens of reasoning; for thinking off it gives
temperature 0.7, top_p 0.8 and a presence penalty of 1.5, which the server does not have (only the app's summaries
turn thinking off).

The caps by effort of "A cap on how long a reply thinks" (above) closed the thinking of 26 of the 262 replies of a
session of Claude Code on Qwen4-35B-A3B at a context of 262,144 (its effort medium: 2,048 tokens), of 2 of 168 and 2 of
61 in two app sessions at 65,536 and 131,072, and of 1 of 32 in an app session on UD-Q4_K_XL at 262,144 (`grep -c
"reached its cap" LOG` and the requests' lines of each log). They are out (`qwen::thinking` is gone): a reply thinks
up to half of its room, its `max_tokens` or the context left where that is less (`request::think_cap`, a unit test),
so that the other half is left to act, and thinking that only repeats itself is closed as before (`repeats.rs`).
The effort is the template's instruction alone. KEYHOLE_THINK still sets a cap of its own.

Not measured: what it does to the replies' quality, and how much longer the replies that thought past the old caps
now take.

## A client that goes ends the prompt's read (2026-12-08)

In an app session a conversation of 170,832 tokens was sent first in an old conversation, right after the engine's
start, so read from nothing; the person stopped it after 4.9 s and asked the same in a new conversation, whose page
then showed only "reading" for three minutes. The engine read a prompt to its end whatever its client did (the
server looked between the pieces whether the client was there and went on all the same, so that the context kept the
prompt): `msg_1: 170832 prompt tokens, 0 kept, 170832 run in 180.14 s = 948.3 tok/s; 0 written in 0.00 s = 0.0
tok/s; the client went away`, and the new conversation's first request, 1,449 tokens of which 1,118 kept, waited for
it, then was answered at once. Now a client that has gone ends the read after the piece that runs (`request.rs`
`feed`, `generate.rs`): the context keeps the tokens read so far, a place to keep that the pieces reached is kept
(where the system text and the tools end), and the line of record says so (`... 0 written in 0.00 s = 0.0 tok/s; the
client went away while the prompt was read: the context keeps its first 4347 tokens`). A later request of the same
conversation goes on from there.

The check, one rig job of 85 s (`lab/gone.py`, Qwen4-35B-A3B's 4-bit-experts file):

    KEYHOLE_TRACE=FILE python -I lab/gone.py $E $MQ4E $C4/warm-wiki-300.bin --ctx 32768 --vram-gb 9 --still

| | this change (`73d658b`) | the engine before it (`b1471cb`), with the check's first form (no whole read first) |
|---|---|---|
| a prompt of 19,996 tokens whose client goes 3 s into the read | read 4,096 tokens in 4.32 s, then ended | read to its end: 19,996 tokens in 22.68 s from nothing, and again 19,745 in 21.69 s from where the system text and the tools end |
| another conversation, sent at once | answered in 1.69 s | answered in 20.09 s |
| the same prompt again, after a second cut | 4,347 kept, 15,649 read | |
| its reply against the same prompt read whole from where the system text and the tools end | the same; every layer of the 680 pieces' lines and the 594 written steps' the same bits (the trace) | |

With the trace on, the other conversation's read and writing just after a cut are the same bits as before it and
after it, and the cut reads are the same bits as the whole read over the pieces they ran. "All checks passed". The
checkpoints' check passes as well (`lab/start.py short` on the same file with the same flags: request 2 keeps 1,174
tokens, request 4's reply is request 2's).

What the check had to learn: two reads of the same tokens are the same bits only after the same growth of the
context. VRAM's experts give their places to the context's keys as it grows (with `--still` they move to other slots
of VRAM), and where they sit is the order in which a token's experts are summed: a read cut short leaves less of that
growth, and the read after it, at the same tokens, sums in another order (its "slot" and "ram" hashes in the trace
differ). The engine before this change shows the same between a conversation's first read, made while the context
grew, and a read of the same tokens after it (both engines: the bits part at the second layer). So `lab/gone.py`
reads the long conversation whole first, and compares only reads made after it.

Not checked: Flash-Next, and a session in the app.

## What a served request costs outside its read and its reply (2026-12-10)

A session of Claude Code or of the app is 50 to 150 requests, most of them a tool's result of a few hundred tokens
followed by a short reply. A straight line through such a session's reads (seconds = a + b × tokens) puts a near
0.15 s, which would be some 10 to 25 s of a session that no part of the log names. This section finds what that
part is made of. In short: it is not a cost a request pays once. A read of a few hundred tokens or fewer goes
through the model at half the rate of a long one, and a line through both bends upward. Outside the model's pieces
and passes a request costs the server 2 to 3 ms; the first reads after a start paid 63 ms more in all (the
checkpoints' memory), which is now made before the first request.

**Real sessions.** Three of seven sessions served through the app on 2026-12-10, all at a context of 262,144 with
16-bit keys and the old keys in RAM past 81,920 (`KEYHOLE_KVRAM`): the 4-bit-experts file (92 reads after the
first) and UD-Q6_K_XL (153 and 49). Their logs' counts and seconds only, `python -I lab/logreads.py --sizes LOG`:

| | 4-bit experts | UD-Q6_K_XL | UD-Q6_K_XL |
|---|---|---|---|
| reads of 9 to 31 tokens (a piece alone) | 7: 19 tokens in 0.049 s a read | 19: 24 in 0.103 s | 5: 24 in 0.092 s |
| reads of 32 to 2,048 (a pair of pieces or of a piece's halves) | 57: 564 in 0.708 s, 796 tok/s | 111: 497 in 0.879 s, 565 tok/s | 33: 476 in 0.739 s, 643 tok/s |
| longer reads | 28: 1,053 tok/s | 23: 835 tok/s | 11: 883 tok/s |
| a line through the reads of up to 2,048 tokens | 0.123 s + 1.02 ms a token | 0.177 s + 1.38 ms | 0.147 s + 1.22 ms |
| a line through the reads of up to 512 tokens | 0.015 s + 1.58 ms a token | 0.040 s + 2.31 ms | 0.030 s + 2.04 ms |
| a read less its one pair (median, mean) | 0.010, 0.013 s | 0.010, 0.013 s | 0.010, 0.018 s |
| the n-gram layer's rows waited for | 2.6% of the reading | 2.8% | 2.6% |
| the body parsed and the conversation rendered (mean) | 1.4 and 1.3 ms | 1.7 and 1.7 ms | 2.0 and 0.9 ms |

A line through the short reads alone starts at 15 to 40 ms, and its slope is 1.5 to 1.7 times a long read's: the
0.12 to 0.18 s of the longer line is the bend, not a cost. Outside its pieces of the model a read was some 10 ms
(the logs give a read's seconds to 0.01).

**A scripted session** (`lab/session.py session`: eight requests as Claude Code sends them, temperature 0, replies of
at most 384 tokens; UD-IQ4_XS as the word `qwen4-35b-iq4xs` serves it, a context of 32,768, 6,310 experts in VRAM),
the engine before this change with the new marks and the engine after it, then the engine of the commit before both,
in one rig job:

    KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
    KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 \
    python -I lab/session.py session $E OUT $MUX $C4/warm-wiki-1200.bin --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
    python -I lab/logreads.py --sizes OUT.server.log

With KEYHOLE_TIMES the server now ends each request's log with its parts ("msg_N: the request's parts, ms: the
server waiting for it, its body read, to its stream's first event, then to its read, the read, the reply, after its
last token") and each call of the model's read with its own ("the read's parts, ms: before its pieces (of it the
account of the reply before), its pieces, the head's runs, after them"). After this change, ms:

| request | tokens read | the server waiting | its body read | to the first event | the read: its pieces | the head's runs | the rest of the read | the reply | after the last token |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,241 | 0.7 | 10.6 | 0.8 | 1,478.5 | 5.7 | 1.2 | 421.1 | 0.2 |
| 2 | 2,103 | 0.6 | 10.4 | 1.3 | 1,951.0 | 10.4 | 8.1 | 215.5 | 0.2 |
| 3 | 630 | 0.7 | 23.7 | 0.8 | 758.0 | 3.1 | 2.3 | 1,889.0 | 0.2 |
| 4 | 28 | 1.6 | 16.9 | 0.4 | 60.9 | 0.5 | 1.6 | 1,323.8 | 0.2 |
| 5 | 28 | 1.6 | 17.1 | 0.5 | 59.5 | 0.4 | 1.6 | 310.3 | 0.2 |
| 6 | 153 | 0.8 | 16.1 | 0.5 | 282.0 | 0.8 | 2.2 | 759.6 | 0.3 |
| 7 | 28 | 1.2 | 0.1 | 0.4 | 56.5 | 0.3 | 2.5 | 485.9 | 0.2 |
| 8 | 15 | 1.1 | 12.6 | 0.5 | 36.4 | 0.2 | 1.2 | 469.8 | 0.2 |

"The rest of the read" is the read's time less its pieces and the head's runs: the account of the reply before (0.3
to 1.0 ms), the read's start (the second call of request 2 waited 6.8 ms there for the first call's work on the
GPU), and the first token's pick. So, request by request, the server's own part outside the model's pieces and
passes is 1.9 to 3.3 ms (the stream's first event, the rest of the read, after the last token), and the drafting
head's catch-up over what was read 0.2 ms for 15 tokens to 10 ms for 2,103. The body's 0 to 24 ms are the client's: a plain socket server, with no engine, waits as long for the same
client's bodies (`http.client`, whose connection with a time limit waits a tick of the system's clock after its
connect: median 15 to 20 ms over 20 requests), and 0.02 ms for a raw socket that sends at once.

**What was cut.** Before this change the read's part after its pieces was 7.6 to 17.4 ms in each of the first six
requests (66.7 ms in all; 0.1 ms in the 7th and 8th): `keep` made the memory of each of the first eight checkpoints
of the recurrent state (66 MB of RAM each, the GPU then copying the state into it) as a read ended. The server now
makes all eight before it serves (`Qwen4::checkpoints_ahead`, 530 MB in 34 and 56 ms in two starts, said with
KEYHOLE_TIMES as "the checkpoints' memory made"), and the part after the pieces came to 3.3 ms in all (2.9 in a
second job, on the final commit's engine). The same RAM as after eight prompt pieces, which every session above
passes; a server asked fewer prompts holds more than before. The replies: the same blocks in all three sessions,
in two runs before them and in the second job against the commit before (main's engine again), every request's text
and calls alike at temperature 0 (1,329 tokens written in each).

**What the rest is made of: the pieces themselves.** A short read's pieces, on the GPU's clock, ms a layer (the
lines with KEYHOLE_TIMES):

| a piece of | up to the picks | until the experts | the shared and VRAM experts | until the next layer | a layer | the piece, 40 layers |
|---|---|---|---|---|---|---|
| 15 positions | 0.35 | 0.12 | 0.33 | 0.07 | 0.87 | 36 ms |
| 28 | 0.53 to 0.54 | 0.12 to 0.13 | 0.54 to 0.56 | 0.07 to 0.16 | 1.31 to 1.37 | 57 to 61 ms |
| 153, as two halves of 76 and 77 (each half's layer, the other's work between) | 1.37 | 3.46 | 1.77 | 0.17 | 6.77 | 282 ms |
| 630, as a pair of 315, experts by expert | 4.9 | 8.9 (the other piece's work and the copies) | 0.2, then by expert 2.6 | 2.1 | 18.8 | 758 ms |

A line through the pieces of 15 to 153 positions is 9 ms + 1.78 ms a token. The 9 ms are the hand-offs, 0.19 to
0.28 ms a layer: the CPU reads the picks back and sends the experts' work, and the GPU waits for the CPU's sums of
its experts. The 1.78 ms a token are the GPU's work by position: up to the picks 18 to 23 µs a position a layer, and
the VRAM experts 20 to 23 µs, each position's eight read and computed apart, as a step computes them, so that a piece
gives a step's bits. A piece of 512 positions or more computes its experts by expert, 8.3 µs a position here (the
pair of 315), which is most of why a long read runs at twice the rate. So the fixed part of a short read is the
GPU's own floor for a piece computed by position, with some 9 ms of hand-offs on it.

**Priced, not built:**
- A short piece's VRAM experts by expert: built the same night for the K-quant files, with a step's bits
  ([qwen-read.md](qwen-read.md#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10)). The long piece's
  way had parted from a step at the gate only because a position's pairs fell into two rounds of its sum.
- The n-gram layer's rows, read from the drive for each new token (16 a token), were 2.6 to 2.8% of the real
  sessions' reading; a read of 630 tokens waited 51 ms for its 7,552 reads. They are asked for when a piece begins,
  a few ms after the request's body arrives, so asking earlier gains little; a cache of rows in RAM would gain what
  rows repeat from one request to the next, which was not measured.
- The 9 ms of hand-offs: 0.12 ms a layer for the picks and the experts' work is already a round trip through
  wgpu's mapping.

**Not checked:** a real client's body (Claude Code's and the app's own connections, which are not `http.client`'s);
Flash-Next's sessions (its server's start makes its checkpoints' 945 MB in 83.6 ms, after a load of 26.1 s,
`KEYHOLE_TIMES=1 $E serve $MFLASH $WARMQ --ctx 32768 --ram-gb 24`); a scripted session deep in a context;
the chat-completions API's requests, which print no line of parts.

## A server that sheds nothing holds no call back (2026-12-12)

The server held a call's arguments back while they were shorter than 512 characters (`server/generate.rs`, `Guard`), and
with them every piece of the reply after the call's start, until the turn ended: a call that copies the mark a shed
puts in place of a long text must never reach a client ("The server's note in a new call", above). A reply that
edits a file and then writes two more thus showed nothing after its first short call until its last call was written,
though the app's page shows a file's text as it comes (`app/web/ui/items.js`, `writing`). Only a server started with
`--shed` renders a history short, and the app starts it so only where its setting "Stale steps leave from" names a
mark (0 by default). Now the guard holds back only where the server sheds; elsewhere each piece goes out as it is
written. A unit test (`a_server_that_sheds_nothing_holds_nothing_back`) holds it; the server's tests: 38 passed. In
a served session on Qwen4-35B-A3B's 4-bit-experts file (23 requests), a review that ended in several edits in one reply
showed each call's text as it was written. With `--shed` the guard is as it was.

## The app's tools in a session that built a site (2026-12-14)

One turn in the app's chat built a site with Astro from one message: Qwen4-35B-A3B's UD-Q4_K_M with a LoRA adapter
merged (250 tensors, ranks 32 to 64), exact, a context of 262,144 tokens. Its line: 73 requests, 63,120 tokens written in 365.3 s, 107 calls, 580.7 s, 118,890 tokens held at its
end. What its calls did was counted from the conversation's file (`python -I lab/chatcalls.py --looks WORDS CHAT.json`,
WORDS the name of the browser for the command line that the task's message told the model to use; the script prints
counts only):

| Tool | Calls | Failed |
|---|---|---|
| Read | 32 | 1 |
| Bash | 25 | 4 |
| Write | 23 | 5 |
| Edit | 13 | 0 |
| WebFetch | 12 | 0 |
| Stop, Show | 1 each | 0 |

- **Looking at the page took 32 of the 73 replies.** The app had no tool that shows the model a page: the task's
  message named a browser for the command line on the PC, and the model drove it through Bash, then read each picture
  with Read. In 14 replies every call
  was such a command (in 12 of them one that takes a picture), with 34 s of `sleep` written into them; in 18 every call was a Read
  of a picture. The conversation held 31 pictures.
- **WebFetch gave 6,000 characters of a page, and the model went on without the rest.** 12 calls gave a page: 4 all of
  it, and 7 pages were cut at 6,000 characters, of 12,002, 12,300, 23,989, 25,335, 40,142, 66,006 and 99,443. One of
  them (12,300) was asked for once more. The engine read 1,069 tokens a second in that session (55,842 tokens in 52.2 s, its log's
  lines of record), and the size was set for 100. At that speed and context a call now gives four times as much: 24,000
  characters of a page, 1,600 lines of a file.
- **Write refused 5 calls for a confirmation, and 4 times the content came again.** Three were creates over the files
  the scaffold's command had made a moment before; two were the same replace of a scaffold's file by a shorter one,
  with a call for another file between them, after which the file was never written. The refusal's line "Do not send
  the content again, it is remembered" was followed in none of the creates.
- **The conversation's file was 22.6 MB**, 21.6 MB of it the 31 pictures, each held twice as base64: in the messages
  the engine is sent, and in the items the page shows. The file is written whole at every step of a turn.

What was changed for it, each with its check: the tool Look and what Show tells the model (`app/tools/look.mjs`,
`app/host/browser.mjs`; `node app/tests/look.mjs`); Read's and WebFetch's sizes by the context and the engine's reading
speed (`app/tools/sizes.mjs`; `node app/tests/host.mjs`); Write over the conversation's own files, and the same replace
taken a second time (`app/tools/files.mjs`; `node app/tests/claude-tools.mjs`, `host.mjs`); a conversation's pictures
as files beside it (`app/host/chats.mjs`). For the last, `node app/tests/host.mjs` writes a conversation of 31
pictures of 260 KB both ways: as one file 21.5 MB, written in 19 to 21 ms and read in 18 to 19 ms (the app's start
reads every conversation for its title); with its pictures beside it 13 KB, written in 0.8 ms (21 to 22 ms the first
time, with the pictures' files) and read in 0.4 to 0.5 ms, in two runs.

**Not checked:** another model or another task. The same task again with these changes, its message without the
browser's name, is the next section.

## The same task with those tools (2026-12-14, later)

The task of the section above again, in the app's chat with the tools it led to: the same message without the sentence
that named a browser for the command line, UD-Q4_K_M with no adapter, exact, a context of 262,144 tokens, nothing asked
first. One turn. Its line: 52 requests, 70,197 tokens written in 417.3 s, 85 calls, 569.8 s, 151,082 tokens held at
its end. Counted as above (`python -I lab/chatcalls.py --looks WORDS CHAT.json`), and the engine's reading and writing
summed from its log's line of each request:

| | The session above | This one |
|---|---|---|
| Requests | 73 | 52 |
| Calls | 107 | 85: Write 22, Edit 21, Look 18, Bash 15, WebFetch 7, Grep 1, Show 1 |
| Replies whose every call was a command of that browser, or a Read of its picture | 14 and 18 | 0 and 0 |
| `sleep` written into such commands | 34 s | none |
| Calls of Write refused for a confirmation | 5 of 23 | 0 of 22 |
| Pages WebFetch gave whole | 4 of 12 (7 cut at 6,000 characters) | 6 of 7 (one gave 27,000 of 40,142) |
| The conversation's file | 22.6 MB, 31 pictures in it | 1.2 MB, 39 pictures of 4.2 MB beside it |
| Read by the engine | 55,842 tokens in 52.2 s, 1,069 tok/s | 80,936 in 68.3 s, 1,184 tok/s |
| Written | 63,120 tokens in 365.3 s | 70,197 in 417.3 s |
| The turn | 580.7 s, 163 s of it outside the engine | 569.8 s, 84 s outside the engine |
| The prompt at its end | 118,890 tokens | 151,082 |

- **The model looked at its page with Look, unasked: 18 calls, 39 pictures.** 14 were of the page at its preview
  server (10 at the desktop's width, 3 at the phone's, 1 at the tablet's; 8 from an element by a selector, 1 to 4
  screens a call; one of the 14 is the failed call below) and 4 of picture files of the folder. No command of the turn
  ran a browser.
- **The time outside the engine halved**, 163 s to 84 s, in a turn that read 45% more tokens and wrote 11% more. The
  two sites are not the same site, the text is drawn (temperature 1) and the first session had an adapter merged, so
  the two lines compare what the calls did, not a speed.
- **The larger sizes are context.** Six of seven pages came whole and the seventh gave 27,000 characters, where a page
  gave 6,000 before; with those and 39 pictures the prompt ended 32,000 tokens longer.
- **Two calls failed, and each cost the model something; both are changed.** A Look in the same reply as the
  background command that started the preview server was told "nothing answers at localhost:4321", and the next
  reply was a wait and a second look: Look now waits for the port, 10 s at the most, where a background job of the
  conversation started in the last 30 s. The turn's last call was Show with `index.html`, which was in `dist/`: "no
  such file", and the model ended without showing its page: Show and Look now say where the folder has a file of that
  name (`node app/tests/look.mjs` has both cases).
- No command ended a program by its name: the model started its server with the tool's `background` and left it.

**Not checked:** another model, another task, a second run of this one; the two changes above in a session.

## The same task on the build of 0.1.13, and Show by a server's address (2026-12-14, afternoon)

The task of the two sections above a third time, with the app's tools as the section above left them and the engine's
build that loads other people's model files ([custom-models.md](custom-models.md)): the same message, UD-Q4_K_M with
no adapter, exact, a context of 262,144 tokens, nothing asked first; then a second message, "Show index.html". The
app's lines: 73 requests, 73,931 tokens written in 420.1 s, 101 calls, 697.0 s, 146,037 tokens held at its end; then
2 requests, 560 tokens, one call of Show, 4.0 s. Counted as above (`python -I lab/chatcalls.py CHAT.json`), reading
and writing summed from the log's line of each request:

| | The session above | This one |
|---|---|---|
| Requests | 52 | 73 |
| Calls | 85 | 101: Bash 26, Look 25, Write 23, Edit 22, WebFetch 4, Grep 1 |
| Calls that failed | 2: Look, Show | 2: Bash, the same command twice |
| Calls of Write refused for a confirmation | 0 of 22 | 0 of 23 |
| Pages WebFetch gave whole | 6 of 7 | 3 of 4 (one gave 27,000 of 69,346) |
| The conversation's file | 1.2 MB, 39 pictures of 4.2 MB beside it | 1.2 MB, 30 pictures of 4.1 MB beside it |
| Read by the engine | 80,936 tokens in 68.3 s, 1,184 tok/s | 72,178 in 61.7 s, 1,170 tok/s |
| Written | 70,197 tokens in 417.3 s, 168 tok/s | 73,931 in 420.1 s, 176 tok/s |
| The turn | 569.8 s, 84 s outside the engine | 697.0 s, 215 s outside the engine |

- **The engine's build is no slower in a session.** It loaded in 14.8 s with 4,778 experts in VRAM (16.1 s and 4,795
  above, of a budget of 15.42 GB for 15.43) and repacked no tensor. The two texts differ, so the two lines are not a
  comparison of speeds: they say that nothing fell.
- **One command waited about 130 s of the 215.** `npm install` ran in the foreground, with a timeout of 300 s: from the
  text of the reply that ran it to the text of the next reply but one the clock went 154 s, about 20 s of them the
  engine's. In the session above the model gave the install `background: true` and wrote files meanwhile. By the log's
  parts of each request the engine had 504.9 s of the turn; of the 192 s left, 142.5 s fall in the replies before the
  first Look (1 to 22) and 49.6 s in the 51 after it, where a reply with one Look has 0.8 to 1.9 s outside the engine
  and one with a build 1.3 to 2.2 s (from the times of the pictures' files and of the builds' own lines).
- **Two commands failed, both for the folder they ran in.** A command began with `cd keyhole-site`; the next reply's
  `cp ../repo/...` ran in the working folder, where every command starts, and found no such file; the reply after it
  sent the same command, and the third asked `pwd`. A failed command's result now names the folder it ran in
  (`app/tools/bash.mjs`; `node app/tests/host.mjs`).
- **The finished site was not put before the person.** The turn ended with no Show. Asked "Show index.html", the model
  called Show for `keyhole-site/dist/index.html` with the view `code`, and wrote that a file's preview cannot render a
  built page, whose files are named from `/_astro/`, and that the server's address was where to see it. It had looked
  at `http://localhost:4321/` 20 times with Look, which takes an address; Show took a file alone. (With the folder's
  server running, the pane shows that server's page by itself for such a file in the view `preview`: the model did not
  ask for it.) In the first session Show named the built file of a server that had been stopped, in the second a path
  that was not there: in none of the three did the model's own Show leave the finished site in the pane. **Show now
  takes a server's address as Look does** (`url: http://localhost:PORT/...`): the page comes in the server's tab of the
  pane, made again each time it is shown, a closed pane opens on it without taking the focus, and the call's row in the
  chat opens it again. The folder's own server is shown unasked and another server of this PC is asked about by its
  port, as for Look; where nothing answers at the port nothing is shown, after the same wait for a server that a
  background job just started (`app/tools/show.mjs`, `app/web/pane/pane.js`; `node app/tests/look.mjs`,
  `node app/tests/pane.mjs`).
- Look: 25 calls, none failed. 5 were of picture files of the folder and 20 of the page at its server (16 at the
  desktop's width, 3 at the phone's, 1 at the tablet's; 15 from an element by a selector). Three of the 33 pictures
  were ones the conversation held already, and are files once.
- One command ran Chrome without a window over a test page of the model's own (`--dump-dom`), to check what the page's
  scripts do after a click and a scroll: Look loads a page and looks, and clicks nothing.
- The two changes of the section above were not met: the server was started inside a command (`... > ../preview.log
  2>&1 & sleep 3; curl ...`) and Look came a reply later, and Show named its file where it was.

**Show by an address, in a session.** A new conversation in the same folder, the same file and context, one message:
"start the preview server of keyhole-site and show me the site." Its line: 7 requests, 466 tokens written in 3.1 s,
calls Glob 1, Bash 4, Read 2, Show 1, 11.4 s. The model started the server with `background: true`, read the job's
output until it named its address, and called Show with `http://localhost:4321/`: "shown", and the site was in the
pane.

**Not checked:** the folder named after a failed command in a session (no command failed in that turn; it has the
check named above). Another model, another task.

## Requests the server should not hold whole, calls and pictures sent back oddly, and a reply that fails (2026-12-18)

Seven weak spots of the server under unlucky or hostile input, each fixed where it was made, on Qwen4-35B-A3B's
UD-IQ4_XS with its vision part and `--ram-gb 8`, the build before the changes and the one after them back to back, with
`lab/bounds.py` (one rig job each, about 60 s), at a context of 8,192 and again at 131,072 (`--ctx 131072` after the
command):

```
python -I lab/bounds.py $E $MUX $F/qwen4-35b-warm-wiki-1200.bin $MAIN/models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf
```

"Held" is the most RAM the engine's process held while the request was served, over what it held before it: its private
bytes, read every 10 ms.

| Request, at a context of 8,192 | Before | After |
|---|---|---|
| a conversation whose call has arguments of `""` | 400, "the arguments of a call to ping are not a JSON object" | 200 |
| the same with arguments cut off (`{"path": "a.md", "content": "half a fi`) | 400 | 200 |
| a GIF whose screen is 0 by 5 around a frame of 1 by 1 | 200 (Windows' decoder reads the frame) | 200 |
| a count of tokens of 10 MB of digits | 200 in 1.28 s, `{"input_tokens":10485782}`, held +811 MB | 400 in 0.04 s, "prompt is too long: its text of 10485816 bytes ...", held +26 MB |
| "hi" with an ignored member of 16 million zeros (32 MB) | 200 in 1.19 s, held +944 MB | 400 in 0.10 s, "more than 1048576 JSON values", held +110 MB |
| six connections that announce 500,000,000 bytes and send 1 MB, held 6 s | held +2,867 MB | held +4 MB; four of the six refused with 503 |
| one picture of 1,600 x 1,200 four times in a request | 4.65 s; "pictures new to the server: 4", encoded in 1.79 s | 3.25 s; 1, encoded in 0.43 s |
| four pictures of that size | 4.65 s; 4, encoded in 1.76 s | 4.65 s; 4, encoded in 1.77 s |
| **at a context of 131,072:** the count of 10 MB of digits, which that context's bound takes | 200 in 1.25 s, 10,485,782 tokens, held +810 MB | 200 in 0.75 s, 10,485,782 tokens, held +200 MB |

What changed, and why:

- **A call whose arguments are not a JSON object is rendered, as a call with no parameters.** Such arguments come from a
  call the reply's limit cut, sent back as it was written, or from a client that keeps a call's arguments as the
  string `""`. The server renders the model's own tokens for its turns only while it holds them; after an engine's
  start, or once another conversation took the context, the template's rendering was refused, and so was every later
  request of the conversation, which a client sends whole each time. Both models' templates render arguments of `""`
  as a call with no parameters, and raise an error for other arguments that are no object; the server renders those as
  no parameters too (`engine/src/qwen/template.rs`, `parameters`). The app sends `{}` for such a call and Claude Code
  `{"__unparsedToolInput": ...}`, so neither met it; a client of OpenAI's API that keeps the string as it came did.
- **A body grows as it comes, and the server holds a bounded amount of them.** Room for a whole body was made as soon as
  its head announced it, and every byte of it written, before a byte had come. Now it grows with what comes, to at most
  twice that and 1 MiB (`engine/src/server/http.rs`, `grow`). The bodies being read, waiting in the model's line and with
  the model may hold 1 GiB at once by what their heads announce (twice the largest body), and eight of them are read at
  once; a request past either is read to its end, dropped and refused with 503, which a client may send again
  (`HELD_MOST`, `READ_AT_ONCE`). A web page's request, or another device's without the key, takes no place in either.
- **A body is refused before it is held whole where it holds more JSON values than eight for each of the context's
  tokens** (and never fewer than for 131,072: 1,048,576 here, 2,097,152 at 262,144). A value took some 50 bytes once
  parsed, so a list of zeros took 25 times its text (`engine/src/json.rs`, `parse_within`; `server/request.rs`,
  `most_values`). A conversation's value is a token of its prompt or more, but for a few that no template writes (a
  block's type, a call's id), so eight leave that room several times over, and the longer history a shedding server
  is sent.
- **A render tokenizes no more text than a prompt of the context could hold**: the context's tokens times the
  vocabulary's longest token (128 bytes in Qwen's), 1 MB here and 32 MB at 262,144. A request of more is refused in
  Anthropic's words for a prompt too long ("prompt is too long: its text of N bytes ..."), on which Claude Code
  shortens a conversation (`engine/src/tokenizer.rs`, `bound`; `qwen/template.rs`, `Prompt`). And the pre-tokenizer no
  longer holds each piece of a text as a string of its own (`qwen_pieces_each`), which a text of digits has for each of
  its bytes: a count within the bound (the table's last row) held a quarter of the RAM, in 60% of the time, with the
  same count.
- **A picture sent several times in one request is decoded and encoded once**, by the hash of its bytes; its copies
  take its grid (`server/pictures.rs`, `look` and `Server::see`). The time of the read is the same, since the copies'
  tokens are read as before. Between decodes the server asks whether the client has gone, and stops if it has.
- **A picture with a side of 0 is one that could not be read.** Windows' decoder refuses such a file, but the `image`
  crate takes a GIF's size from its screen; the size rule then made a side of 0 by 5 into 0 by 2^64 - 32 and the
  resize asked for that much memory (`qwen4_vision.rs`, `decode` and `target_size`). Not run on Linux.
- **An error of the engine in the middle of a reply ends it in the API's words**, and the server forgets its context,
  which the error may have left otherwise than it counts: a stream gets an error event and its end (OpenAI's API:
  `data: {"error": ...}` and `data: [DONE]`; Anthropic's: `event: error`), a reply that does not stream a 500
  (`engine/src/server.rs`, `Server::failed`). Before, a stream stopped in the middle of its events and a request that
  did not stream got no answer. No such error was made to happen in a served run: the unit test
  `a_reply_that_fails_ends_in_its_apis_words` checks what goes out.
- **A call's id holds a number drawn at the engine's start** (`call_3f9a1c2b_1_0`, `toolu_3f9a1c2b_1_0`): the ids began
  again at `toolu_1_0` with every start, and a conversation that went on after one held two calls of one id
  (`server.rs`, `call_id`).
- **The log has a line for every refusal of chat completions and of counts**, a kind and its counts as for the
  Messages API, never the request's text; before, they left none. A vision file given as the model is said to be one,
  to be given after `--vision`, with the file named; a drafting head given as the model is said to be one, to be given
  after `--head`; `engine inspect` on a file it cannot read no longer heads its lines with "(,  GB)".

Exact mode's bits did not move: the six 46-token gates of unsloth's files printed their hashes (`ccedd55e2892fec9`,
`60a33d67c58763ac`, `bca5f6ec7b18dfa3`, `381635b3faf68f69`, `5cf04e8ebdc5db2d`, `0327825f23a1ce3d`, all 1,840 picks), the
tokenizer gave 329 of 329 texts and the chat format 27 of 27 requests as llama.cpp does, and the unit tests passed (278,
0 failed, 1 ignored; 5 of `main.rs`). Not checked: a body read through the network from another device, the `image`
crate's decoder on Linux, and an error of the engine in the middle of a served reply.

## What follows

1. **A longer context** (built the same day for gpt-oss-120b: 16,384 tokens,
   `results/archive/engine.md` section 15), and it has a floor that depends on how Claude Code is run: told the
   window it holds back 33,000 tokens of it (above); not told, and with the server leaving room
   for a reply, it uses all but `max_tokens` of it, so 16,384 is a working window.
   Every position costs 147 KB of VRAM as the engine stands.
2. An interactive session, which a script cannot run.
3. The model since 2026-11-25, Qwen3.8-Flash-Next: what is
   found here about Claude Code holds for any model behind the server.
