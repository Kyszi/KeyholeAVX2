"""What a session of Claude Code costs on `engine serve`: a scripted session over the Messages API, and where its seconds go.

    python -I lab/session.py session ENGINE.exe OUT MODEL WARM [SERVER FLAGS]   # one rig job: lab/session.sh
    python -I lab/session.py short ENGINE.exe OUT MODEL WARM [SERVER FLAGS]     # its first five requests: exact mode's job
    python -I lab/session.py cases ENGINE.exe OUT MODEL WARM [SERVER FLAGS]     # the two ways a prompt was seen to leave the context
    python -I lab/session.py back ENGINE.exe OUT MODEL WARM [SERVER FLAGS]      # a prompt that differs in its last turn, and a retry: what is read again
    python -I lab/session.py think ENGINE.exe OUT MODEL WARM [SERVER FLAGS]     # how long two first requests think, and what follows
    python -I lab/session.py long ENGINE.exe OUT MODEL WARM [SERVER FLAGS]      # one long reply at temperature 0, then drawn: what a served token costs
    python -I lab/session.py drawn ENGINE.exe OUT MODEL WARM [SERVER FLAGS]     # one long reply as Claude Code asks, drawn with seed 1: builds compared
    python -I lab/session.py check                                              # the parsing, on canned samples: no model, no rig

`session` starts the server, sends eight requests as Claude Code sends them, and stops it. Each request is Claude
Code's (`--bare`: its system prompt and its three tools, Bash, Edit and Read, as recorded in
results/cache/client/tune-default/001.json; streamed; effort low, or KEYHOLE_EFFORT's (the launchers now give medium); and
temperature 0), and repeats the conversation so far as the server answered it (thinking, text, tool_use blocks),
followed by the next of seven fixed results, whatever the model asked for: lines of this repository's
lab/tasks.py as Read gives them (2,107 tokens with the template's, then 634), two edits' confirmations, a failed test (157), an
edit's confirmation, a passed test. A reply without a call is followed by the same result in a user's message, so
every run sends the same results in the same eight requests; the eighth reply ends the session. Every reply
may be 384 tokens at most. Exact mode writes too slowly for eight in a job: `short` is the first five.

`cases` provokes, in one conversation, what made a real session (S1) read its whole prompt again twice
(results/client.md): a reply cut off by max_tokens and sent back as it came, and a call sent back with its
arguments in another order, as a client may re-serialize a call. It prints what the server kept of each.

`back` makes a prompt differ late, which no rendering can prevent: a file's lines pasted and asked about (3,400
tokens with Claude Code's system prompt and tools), a second question, then the second reply sent back with a word
put into its middle, and that third request once more as it was (a retry). It prints what the server kept and read of each: the
engine goes back to a checkpoint of its recurrent state (qwen4.rs `rewind`) where it once read everything again.

`think` sends, each as the first request of a session, two requests of the kind whose reply thought for all of its
8,192 tokens in a real session (results/client.md): a whole file in one call. 1,400 tokens a reply: room
past the server's cap on thinking at effort low (1,024) for what follows it. Each request restarts the server's
context and memory (`keyhole_restart`), so that a request repeats whatever the one before it wrote, and two runs
are compared request by request. Per request: the server's count of
its tokens of thinking, whether the server closed the thinking, and the blocks that followed. The server's
KEYHOLE_THINK and KEYHOLE_THINK_CLOSE (engine/src/server.rs) reach it through the environment.

The report, per request, from the stream and from the server's lines (`msg_N:`): prompt tokens, kept, run, the
seconds reading them; tokens written, the seconds writing them; the seconds to the first event and to the first
piece of the reply; the longest silence between two events of any kind (`gap`: a ping breaks it) and between two
pieces of the reply (`w.gap`: what is seen being written); the stop reason; and where the prompt left the context.
Then one line to compare engines by:

    session: S s (reading R, writing W, of which re-reads X); written T tokens at V tok/s; longest gap G s

S runs from the first request sent to the last reply's end (the load is not in it). A re-read is a request whose
prompt left the context: all of its reading counts. Written: the server's count, without the token that ends a turn.
"""
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()).parent
PORT = 8298
REV = "8c98bf4"  # the session's files as they were in this commit, so that the session stays the same as the repository moves
LIMIT = 384  # max_tokens of every request in the session: eight at most fit the job never waiting, at 25 tok/s
SECONDS = 165  # the job's own end, inside the rig's 170, so that the server is stopped by us
SHORT = 5  # requests of the short session, for exact mode, whose replies are slower

# The task names the steps, so that the model's calls come in the order of the results it is given: a model handed
# results that do not answer its calls was seen to think for hundreds of tokens about what is wrong with its tools.
TASK = ("In lab/tasks.py, `ask` (lines 390 to 413) streams a reply from the server and returns its pieces. Make it also "
        "return the longest pause between two pieces, in seconds, and print that pause in the line `chat` (lines 436 to "
        "490) prints for each task. Do it in these steps, one tool call at a time: read lines 386 to 492 of lab/tasks.py; "
        "read lines 806 to 830, where the self-check tests `ask`; edit `ask`; edit `chat`; run `python -I lab/tasks.py "
        "check`; fix what it reports; run it again; then say in two sentences what you changed.")
EDITED = "The file C:\\keyhole\\lab\\tasks.py has been updated successfully."
FAILED = """Traceback (most recent call last):
  File "C:\\keyhole\\lab\\tasks.py", line 851, in <module>
    commands[sys.argv[1]](*sys.argv[2:])
    ~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^
  File "C:\\keyhole\\lab\\tasks.py", line 826, in check
    id, pieces, finish, usage = ask(chat_body({"question": "?"}, "low"), time.time() + 10, stub.server_address[1])
    ^^^^^^^^^^^^^^^^^^^^^^^^^
ValueError: too many values to unpack (expected 4, got 5)"""
NEXT = "Go on. Here is what the next step gives:\n\n"  # a reply that called nothing gets the next result so
PAGES = ["Build a web page in one file, orders.html in the working directory: an order board for a small bakery, with a header, a "
         "sortable table of twenty sample orders, a form to add an order, a bar chart of orders per day drawn on a canvas, and a "
         "switch for a dark theme. All the HTML, CSS and JavaScript in that one file, no libraries.",
         "Write a browser game in one file, snake.html in the working directory: snake on a canvas, with a score, levels that get "
         "faster, pause, a high score kept in localStorage, keys and touch to steer, and a start screen. All of it in that one "
         "file, no libraries."]
THINK_LIMIT = 1400  # max_tokens of `think`'s requests: the cap at effort low (1,024) and room for what follows
LONG = 1500  # max_tokens of `long`'s two replies: under the cap of thinking at effort medium (2,048), so no token is the server's


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def lines(path, first, last):
    """Lines first to last of a file at REV, as Claude Code's Read gives them."""
    rows = git("show", f"{REV}:{path}").splitlines()
    return "\n".join(f"{i}\t{rows[i - 1]}" for i in range(first, last + 1))


def results():
    """The session's seven tool results, in the order they are given: two reads (2,107 and 634 tokens), an edit of
    `ask`, one of `chat`, the check failing where it takes `ask`'s reply apart, an edit of the check, the check passing."""
    return [lines("lab/tasks.py", 386, 492), lines("lab/tasks.py", 806, 830), EDITED, EDITED, FAILED, EDITED, "self-check passed"]


def claude_code():
    """Claude Code's system blocks (its working directory made a fixed one) and its three tools under --bare."""
    body = json.loads((MAIN / "results/cache/client/tune-default/001.json").read_text(encoding="utf-8"))["body"]
    return body["system"][:2] + [{"type": "text", "text": "CWD: C:\\keyhole\nDate: 2026-11-26", "cache_control": {"type": "ephemeral"}}], body["tools"]


def request(system, tools, messages, limit, thinking=None):
    # KEYHOLE_SAMPLE set: no temperature in the request, so the server samples as it does for Claude Code (a run then does not repeat).
    sampling = {} if os.environ.get("KEYHOLE_SAMPLE") else {"temperature": 0}
    # KEYHOLE_EFFORT: another effort than low (the launchers now give this model medium).
    return {"model": "keyhole", "max_tokens": limit, "stream": True, **sampling, "system": system, "tools": tools, "messages": messages,
            "thinking": thinking or {"type": "adaptive", "display": "omitted"}, "output_config": {"effort": os.environ.get("KEYHOLE_EFFORT", "low")}}


def send(body, deadline):
    """One streamed request: the lines of its body, each with the seconds since it was sent."""
    t0 = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=max(deadline - t0, 1))
    try:
        conn.request("POST", "/v1/messages", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"refused, {r.status}: {r.read()[:400]!r}")
        timed = []
        for line in r:
            if time.time() > deadline:  # the job ends before the rig's limit, so that the server is stopped by us
                raise TimeoutError(f"past the job's {SECONDS} s")
            timed.append((time.time() - t0, line))
        return timed
    finally:
        conn.close()


def reply(timed):
    """What a stream says: the reply's blocks as a client sends them back, its id and stop reason, and its silences."""
    events = [(t, json.loads(line[6:])) for t, line in timed if line.startswith(b"data: ")]
    blocks, args, id, stop = [], {}, None, None
    for _, e in events:
        if e["type"] == "message_start":
            id = e["message"]["id"]
        elif e["type"] == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif e["type"] == "content_block_delta":
            d, i = e["delta"], e["index"]
            key = {"text_delta": "text", "thinking_delta": "thinking", "signature_delta": "signature"}.get(d["type"])
            if key:
                blocks[i][key] += d[key]
            else:
                args[i] = args.get(i, "") + d["partial_json"]
        elif e["type"] == "message_delta":
            stop = e["delta"]["stop_reason"]
    for i, b in enumerate(blocks):
        if b["type"] == "tool_use":
            # shortcut: a call cut off by max_tokens has half its arguments and goes back with none (Claude Code's SDK would
            # parse the half leniently; not recorded); either way they are not what the model wrote, and the prompt leaves the context.
            try:
                b["input"] = json.loads(args.get(i) or "{}")
            except ValueError:
                b["input"] = {}
    longest = lambda t: max((b - a for a, b in zip(t, t[1:])), default=0.0)
    pieces = [s for s, e in events if e["type"].startswith("content_block")]  # what the reply says, without the pings that keep a stream alive
    return {"id": id, "blocks": blocks, "stop": stop, "first": events[0][0], "token": pieces[0] if pieces else None,
            "gap": longest([0.0] + [s for s, _ in events]), "wgap": longest(pieces)}


DONE = re.compile(r"^(msg_\d+): (\d+) prompt tokens, (\d+) kept, (\d+) run in ([\d.]+) s = \S+ tok/s; (\d+) written in ([\d.]+) s = \S+ tok/s; (?:finish_reason )?(.*)")
LEFT = re.compile(r"^(msg_\d+): the prompt differs from the context at token (\d+) of (\d+)(?:: (.*))?")  # the words only with KEYHOLE_TEXT
CLOSED = re.compile(r"^(msg_\d+): the thinking reached its cap at (\d+) tokens")
THOUGHT = re.compile(r"^  (msg_\d+): the most likely token was the one written at \d+ of (\d+) tokens of thinking")


def thought(r, log):
    """What reply `r` did with its thinking: its tokens (the server's count, which follows its line of record), where the
    server closed it if it did, and the blocks that followed."""
    for _ in range(40):
        if (n := next((m[2] for line in list(log) if (m := THOUGHT.match(line)) and m[1] == r["id"]), None)) is not None:
            break
        time.sleep(0.05)
    closed = next((m[2] for line in list(log) if (m := CLOSED.match(line)) and m[1] == r["id"]), None)
    after = [f"{b['name']} call" if b["type"] == "tool_use" else f"text of {len(b['text'])} characters" for b in r["blocks"] if b["type"] != "thinking"]
    return f"    {r['id']}: thought {n} tokens, {f'closed by the server at {closed}' if closed else 'not closed'}; then {', '.join(after) or 'nothing'}"


def served(log, id):
    """The server's lines about request `id`: what it kept, ran and wrote, and where the prompt left the context ("" if it did not)."""
    done = next((m for line in log if (m := DONE.match(line)) and m[1] == id), None)
    left = next((m for line in log if (m := LEFT.match(line)) and m[1] == id), None)
    if not done:
        return None
    prompt, kept, run, read_s, written, write_s, finish = done.groups()[1:]
    return {"prompt": int(prompt), "kept": int(kept), "run": int(run), "read_s": float(read_s), "written": int(written), "write_s": float(write_s),
            "finish": finish, "left": f"at token {left[2]} of {left[3]}" + (f": {left[4]}" if left[4] else "") if left else ""}


def ask(body, deadline, log):
    """One request, and the row of the report on it."""
    t0 = time.time()
    r = reply(send(body, deadline))
    r["seconds"] = time.time() - t0
    for _ in range(40):  # the server writes its line just before the reply's last events: it is there, or nearly
        if (s := served(list(log), r["id"])) is not None:
            return r | s
        time.sleep(0.05)
    raise RuntimeError(f"no line of the server about {r['id']}")


def start(engine, model, warm, flags):
    """`engine serve` on PORT, once it answers; its output gathers in the list returned."""
    # KEYHOLE_TEXT: the server then says the words where a prompt leaves the context; these prompts are the lab's own.
    proc = subprocess.Popen([str(Path(engine).resolve()), "serve", model, warm, "--port", str(PORT), *flags], env={**os.environ, "KEYHOLE_TEXT": "1"},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    log, t0 = [], time.time()
    threading.Thread(target=lambda: log.extend(proc.stdout), daemon=True).start()
    while True:  # the port is bound before the model loads: /v1/models answers once it has
        if proc.poll() is not None or time.time() - t0 > 60:
            proc.kill()
            sys.exit("the server did not come up:\n" + "".join(log))
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
            conn.request("GET", "/v1/models")
            name = json.loads(conn.getresponse().read())["data"][0]["id"]
            break
        except OSError:
            time.sleep(0.3)
    if name != re.sub(r"-\d{5}-of-\d{5}$", "", Path(model).stem):  # the engine's name of a split file is without its part's number
        proc.kill()
        sys.exit(f"another server answers on port {PORT}: {name}")
    return proc, log, time.time() - t0


HEAD = "req  prompt   kept    run  read s  written  write s  tok/s  first s  token s  gap s  w.gap s  stop        left the context"


def row(i, r):
    tok_s = r["written"] / r["write_s"] if r["write_s"] else 0.0
    return (f"{i:3} {r['prompt']:7} {r['kept']:6} {r['run']:6} {r['read_s']:7.2f} {r['written']:8} {r['write_s']:8.2f} {tok_s:6.1f} "
            f"{r['first']:8.2f} {r['token'] or 0:8.2f} {r['gap']:6.2f} {r['wgap']:8.2f}  {r['stop'] or '-':10}  {r['left']}")


def summary(rows):
    s, read, write = sum(r["seconds"] for r in rows), sum(r["read_s"] for r in rows), sum(r["write_s"] for r in rows)
    again, written = sum(r["read_s"] for r in rows if r["left"]), sum(r["written"] for r in rows)
    return (f"session: {s:.1f} s (reading {read:.1f}, writing {write:.1f}, of which re-reads {again:.1f}); "
            f"written {written} tokens at {written / write if write else 0:.1f} tok/s; longest gap {max(r['gap'] for r in rows):.1f} s")


def run(what, engine, out, model, warm, *flags):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    deadline = time.time() + SECONDS
    system, tools = claude_code()
    fixed = results()  # before the server starts: nothing of this is in the session's seconds
    proc, log, load = start(engine, model, warm, flags)
    report, rows, messages = [f"engine serve {' '.join(flags)}: up in {load:.1f} s", HEAD], [], []
    say = lambda text: (print(text), report.append(text))
    print("\n".join(report))
    try:
        if what in ("session", "short"):
            messages.append({"role": "user", "content": TASK})
            last = len(fixed) if what == "session" else SHORT - 1
            for i in range(last + 1):
                rows.append(ask(request(system, tools, messages, LIMIT), deadline, log))
                say(row(i + 1, rows[-1]))
                if i == last:
                    break
                messages.append({"role": "assistant", "content": rows[-1]["blocks"]})
                calls = [b for b in rows[-1]["blocks"] if b["type"] == "tool_use"]
                # Every call gets a result, as a client gives them; the step's goes to the first.
                messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": c["id"], "content": fixed[i] if k == 0 else "(no output)"}
                                                              for k, c in enumerate(calls)] or NEXT + fixed[i]})
            say(summary(rows))
        elif what == "think":
            for page in PAGES:
                # keyhole_restart: never waiting, a reply depends on what the requests before it left in RAM and VRAM; each starts from the warm-up's.
                body = request(system, tools, [{"role": "user", "content": page}], THINK_LIMIT) | {"keyhole_restart": True}
                rows.append(ask(body, deadline, log))
                say(row(len(rows), rows[-1]))
                say(thought(rows[-1], log))
        elif what == "long":
            # The first page as the only message, no system and no tools, at the launchers' effort: the prompt is
            # "<|im_start|>user\n" PAGE "<|im_end|>\n<|im_start|>assistant\n<think>\n", which `engine run` can be given.
            # At temperature 0, then drawn as for Claude Code from the same start; a third request of one token makes
            # the server print KEYHOLE_TIMES for what was written (before each prompt: the running sums over the
            # replies so far, and the hand-off's and the draft steps' accounts of the reply just written).
            # KEYHOLE_ASK=TEXT: that message in place of the page (a question that is thought about at length).
            ask_text = os.environ.get("KEYHOLE_ASK") or PAGES[0]
            body = {"model": "keyhole", "max_tokens": LONG, "stream": True, "messages": [{"role": "user", "content": ask_text}], "output_config": {"effort": "medium"}}
            # KEYHOLE_SEED=N: the drawn reply with that seed, so that it repeats (two builds or floors that draw alike
            # write it again token for token).
            seeded = {"seed": int(os.environ["KEYHOLE_SEED"])} if os.environ.get("KEYHOLE_SEED") else {}
            for extra in ({"temperature": 0}, {"keyhole_restart": True} | seeded, {"max_tokens": 1}):
                rows.append(ask(body | extra, deadline, log))
                say(row(len(rows), rows[-1]))
        elif what == "drawn":
            # The first page as Claude Code asks for it (its system and tools, effort medium), drawn with a fixed
            # seed, so that two builds that draw alike write the same reply; then one token for KEYHOLE_TIMES.
            body = request(system, tools, [{"role": "user", "content": PAGES[0]}], LONG) | {"output_config": {"effort": "medium"}, "seed": 1}
            body.pop("temperature", None)
            for extra in ({}, {"max_tokens": 1}):
                rows.append(ask(body | extra, deadline, log))
                say(row(len(rows), rows[-1]))
        else:
            (cases if what == "cases" else back)(system, tools, messages, rows, deadline, log, say)
    except (TimeoutError, OSError, RuntimeError, ValueError) as e:
        say(f"stopped after {len(rows)} requests: {type(e).__name__} {e}")
        if what not in ("cases", "back") and rows:
            say(summary(rows) + f" (incomplete: {len(rows)} requests)")
    finally:
        proc.terminate()
        proc.wait()
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out + ".txt").write_text("\n".join(report) + "\n", encoding="utf-8")
        Path(out + ".server.log").write_text("".join(log), encoding="utf-8")
        Path(out + ".json").write_text(json.dumps({"rows": rows, "messages": messages}, indent=1, ensure_ascii=False), encoding="utf-8")


def cases(system, tools, m, rows, deadline, log, say):
    """A cut-off reply sent back, then a call sent back with its arguments reversed; what the server kept of each."""
    off = {"type": "disabled"}  # no reasoning, so that the reply is digits and newlines from its first token and the cut falls after a newline

    def turn(text, limit, blocks=None):
        if blocks is not None:
            m.append({"role": "assistant", "content": blocks})
        m.append({"role": "user", "content": text})
        rows.append(ask(request(system, tools, m, limit, off), deadline, log))
        say(row(len(rows), rows[-1]))
        return rows[-1]

    a = turn("Count from 1 to 50, one number per line, and write nothing else.", 18)
    b = turn("Stop there and say only: done.", 16, a["blocks"])
    c = turn("Now call the Edit tool on C:\\keyhole\\a.py to replace `x = 1` with `x = 2`, without reading the file first.", 200, b["blocks"])
    sent = [dict(x, input=dict(reversed(list(x["input"].items())))) if x["type"] == "tool_use" else x for x in c["blocks"]]
    calls = [x for x in sent if x["type"] == "tool_use"]
    d = turn([{"type": "tool_result", "tool_use_id": x["id"], "content": "The file C:\\keyhole\\a.py has been updated successfully."} for x in calls] or "Go on.", 16, sent)
    cut = "".join(x.get("text", "") for x in a["blocks"])
    say(f"cut off: reply 1 stopped ({a['stop']}) after {a['written']} tokens, ending {cut[-12:]!r}; sent back as it came, request 2 kept {b['kept']} of {b['prompt']}"
        + (f", the prompt left the context {b['left']}" if b["left"] else ""))
    names = ", ".join(f"{x['name']}({', '.join(x['input'])})" for x in calls) or "no call"
    say(f"call re-serialized: reply 3 called {names}, sent back with its arguments in reverse order; request 4 kept {d['kept']} of {d['prompt']}"
        + (f", the prompt left the context {d['left']}" if d["left"] else ""))


def back(system, tools, m, rows, deadline, log, say):
    """A reply sent back with a word put into its middle, then that request once more; what the server kept and read of each.
    (A word added at the end of a reply that max_tokens cut off only continues the context: nothing differs.)"""
    def turn(text, blocks=None):
        if blocks is not None:
            m.append({"role": "assistant", "content": blocks})
        m.append({"role": "user", "content": text})
        rows.append(ask(request(system, tools, m, 24, {"type": "disabled"}), deadline, log))
        say(row(len(rows), rows[-1]))
        return rows[-1]

    a = turn("These are lines 386 to 492 of lab/tasks.py:\n\n" + results()[0] + "\n\nIn one sentence and without a tool: what does `ask` return?")
    b = turn("And in one sentence: what does `chat` print for a task?", a["blocks"])
    assert any(x["type"] == "text" for x in b["blocks"]), "the second reply has no text to change"
    edited = lambda t: t[:len(t) // 2] + " (edited) " + t[len(t) // 2:]
    c = turn("Say only: done.", [dict(x, text=edited(x["text"])) if x["type"] == "text" else x for x in b["blocks"]])
    rows.append(ask(request(system, tools, m, 24, {"type": "disabled"}), deadline, log))
    say(row(len(rows), rows[-1]))
    for what, r in (("a reply sent back with a word put into it: request 3", c), ("the same request again: request 4", rows[-1])):
        say(f"{what} kept {r['kept']} of {r['prompt']} and read {r['run']} in {r['read_s']:.2f} s" + (f", the prompt left the context {r['left'].split(':')[0]}" if r["left"] else ""))


def check():
    sse = (b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_3","type":"message","role":"assistant","content":[],"usage":{}}}\n\n'
           b'event: ping\ndata: {"type": "ping"}\n\n'
           b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}\n\n'
           b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me"}}\n\n'
           b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":" read."}}\n\n'
           b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"keyhole"}}\n\n'
           b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
           b'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n\n'
           b'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Reading."}}\n\n'
           b'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}\n\n'
           b'event: content_block_start\ndata: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_3_0","name":"Read","input":{}}}\n\n'
           b'event: content_block_delta\ndata: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"file_path\\""}}\n\n'
           b'event: content_block_delta\ndata: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":":\\"a\\"}"}}\n\n'
           b'event: content_block_stop\ndata: {"type":"content_block_stop","index":2}\n\n'
           b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{}}\n\n'
           b'event: message_stop\ndata: {"type":"message_stop"}\n\n')
    # The prompt read in 5 s with a ping half-way, the call's arguments 4 s late.
    times = iter([0.01, 2.5, 5.0, 5.1, 5.2, 5.2, 5.2, 5.3, 5.3, 5.3, 5.4, 9.4, 9.4, 9.4, 9.5, 9.5])
    timed = [(next(times) if line.startswith(b"data: ") else 0.0, line) for line in sse.splitlines(True)]
    r = reply(timed)
    assert r["blocks"] == [{"type": "thinking", "thinking": "Let me read.", "signature": "keyhole"}, {"type": "text", "text": "Reading."},
                           {"type": "tool_use", "id": "toolu_3_0", "name": "Read", "input": {"file_path": "a"}}], r["blocks"]
    assert (r["id"], r["stop"], r["first"], r["token"]) == ("msg_3", "tool_use", 0.01, 5.0)
    assert abs(r["gap"] - 4.0) < 1e-9 and abs(r["wgap"] - 4.0) < 1e-9
    assert abs(reply(timed[:3] + timed[6:])["gap"] - 4.99) < 1e-9  # without the ping, the read is one silence
    log = ["now msg_2: reading 5429 of 5429 prompt tokens\n", "now msg_2: read 1024 of 5429 in 9.10 s\n", "now msg_2: written 12 in 1.00 s\n",  # progress, not the line of record
           'msg_2: the prompt differs from the context at token 5366 of 5367: held "89.\\":\\n", sent "89.\\":<|im_end|>\\n<|im_start|>user\\n<"\n',
           "msg_2: 5429 prompt tokens, 0 kept, 5429 run in 49.12 s = 110.5 tok/s; 1617 written in 70.40 s = 23.0 tok/s; finish_reason tool_calls\n",
           "msg_3: 7066 prompt tokens, 7046 kept, 20 run in 0.86 s = 23.2 tok/s; 1053 written in 43.45 s = 24.2 tok/s; finish_reason tool_calls\n"]
    two, three = served(log, "msg_2"), served(log, "msg_3")
    assert (two["prompt"], two["kept"], two["run"], two["read_s"], two["written"], two["write_s"], two["finish"]) == (5429, 0, 5429, 49.12, 1617, 70.40, "tool_calls")
    assert two["left"].startswith("at token 5366 of 5367: held") and three["left"] == "" and three["kept"] == 7046 and served(log, "msg_4") is None
    closing = ["msg_3: the thinking reached its cap at 1024 tokens, and the server closes it\n",
               "  msg_3: the most likely token was the one written at 900 of 1025 tokens of thinking, 0 of 0 of answers, 40 of 41 of calls\n"]
    assert thought({"id": "msg_3", "blocks": r["blocks"]}, log + closing) == "    msg_3: thought 1025 tokens, closed by the server at 1024; then text of 8 characters, Read call"
    rows = [two | {"seconds": 120.0, "gap": 49.2}, three | {"seconds": 44.5, "gap": 0.9}]
    assert summary(rows) == "session: 164.5 s (reading 50.0, writing 113.9, of which re-reads 49.1); written 2670 tokens at 23.5 tok/s; longest gap 49.2 s", summary(rows)
    assert reply([(1.0, b'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"Edit","input":{}}}\n'),
                  (2.0, b'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"file_path\\": \\"a\\""}}\n')])["blocks"][0]["input"] == {}
    fixed = results()
    assert len(fixed) == 7 and fixed[0].startswith("386\t") and fixed[0].endswith("492\t") and "def ask(" in fixed[0] and "stub" in fixed[1]
    print("self-check passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif len(sys.argv) >= 6 and sys.argv[1] in ("session", "short", "cases", "back", "think", "long", "drawn"):
        run(*sys.argv[1:])
    else:
        sys.exit(__doc__)
