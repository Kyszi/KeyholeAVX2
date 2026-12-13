"""The sessions whose routing `lab/qhot.py` replays: conversations of a coding client with Qwen3.8-Flash-Next, cut
into tokens by the engine, each token marked as read or written.

    python lab/qhot_sessions.py                                          the self-check alone (no model)
    python lab/qhot_sessions.py serve MODEL WARM OUT.json TASK SECONDS [SERVER FLAGS]   a rig job: the model writes a session
    python lab/qhot_sessions.py qa RECORDS.jsonl TASKS.json EFFORT OUT.json             answers the model wrote earlier, as one chat
    python lab/qhot_sessions.py tokens MODEL OUT_DIR NAME=FILE ...                      a rig job (it reads the vocabulary)
    python lab/qhot_sessions.py lines MODEL OUT_DIR NAME=FILE ...                       the same, Read's line numbers taken out

`serve` starts `engine serve`, sends what Claude Code sends in a `--bare` session (the system prompt and the three
tools of results/cache/client/tune-default/001.json, over /v1/messages) with TASK's first question, and answers the
model's calls from this repository: Read gives a file's lines (at most 160 a call), Edit says whether the old string
is there (nothing is changed), Bash runs nothing (ls, cat, head, grep and wc are answered from the files, a write to
a file with no output, anything else with the task's canned output). When the model ends its turn the task's next
question follows. It stops 12 seconds before SECONDS, or when the questions are used up, and writes the conversation.

`tokens` writes OUT_DIR/NAME.bin (u32 each, as `engine run` reads a prompt) and OUT_DIR/NAME-kinds.bin (u8 each: 0 a
token the model read, 1 one of its thinking, 2 of its answer, 3 of a tool call) for each FILE: a conversation `serve`
or `qa` wrote, Claude Code's own record of a session (.jsonl: a line per event), or a token file of the model's chat
format (.bin: lab/qkeep_texts.py's chat). The conversation is rendered as engine/src/qwen.rs renders it. Then

    engine run MODEL WARM OUT_DIR/NAME.bin --tokens 1 --ctx 16384 --learn OUT_DIR/NAME-picks.bin

records its routing (a rig job; exact, so it does not depend on the tiers).

`lines` writes OUT_DIR/NAME-lines.bin and NAME-lines-kinds.bin likewise, from the same conversation with the number
Claude Code's Read puts before each line of a file ("12\t") taken out of every tool result most of whose lines have
one: the text the model writes when it copies those lines into a call (lab/qlookup.py, `lines`). The model's own
turns are the same tokens in both.
"""
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # python -I leaves the script's directory out
import qkeep_texts
from qkeep_texts import FORMAT, MAIN, ROOT

qkeep_texts.ENGINE = Path(os.environ.get("KEYHOLE_ENGINE") or qkeep_texts.ENGINE)  # a worktree may have none built: the main checkout's

BARE = MAIN / "results/cache/client/tune-default/001.json"
XHIGH = ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, "
         "and prioritize correctness, consistency, and clarity in the final answer.")
MARKS = "<|im_start|><|im_end|><think></think><tool_call>"  # the special tokens the kinds are told by, in this order
LINES = 160  # most lines a Read or a cat returns: 1,500 to 2,500 tokens
PORT = 8299

TASKS = {  # tuning sessions first, then the one held out; "runs": what a command that would run something prints, in order
    "write-py": {"ask": ["Write a small Python command-line program wordfreq.py in /repo/scratch that prints the ten most frequent words of a text file, "
                         "ignoring case and punctuation, with a --top N option. Add a test file test_wordfreq.py with three tests and run them."],
                 "runs": ["...                                                                      [100%]\n3 passed in 0.04s"]},
    "write-web": {"ask": ["Create /repo/scratch/timer.html: a single-file countdown timer page with start, pause and reset buttons, minutes and seconds inputs, "
                          "and a short beep when it reaches zero. Plain HTML, CSS and JavaScript, no libraries."]},
    "rust-read": {"ask": ["In /repo/engine/src/tiers.rs, how does `bulk` decide which experts trade places? Read the file first. Then make the lead a parameter "
                          "of `bulk` instead of the constant, and tell me which callers I have to change."]},
    "py-fix": {"ask": ["Read /repo/lab/same.py and tell me exactly what it prints. Then make it fail with a clear message when the two files hold a different number of chats.",
                       "Now look at /repo/lab/qparts.py: what does it compute, and is there anything in it you would not trust?"]},
    "shell-doc": {"ask": ["How does /repo/rig.sh decide whose turn it is, and when does it give up? Then make the four minutes of waiting configurable through an environment variable.",
                          "Where does /repo/rig.sh mention status 75? Search for it and quote the lines."]},
    "held-read": {"ask": ["In /repo/engine/src/sampling.rs, is top-p applied before or after the temperature? Read it, answer, and add a unit test for top_k = 1.",
                          "And /repo/lab/tricks.py: what is it for?"]},
}


def plain(s):
    """Text of a conversation is text: what would read as one of the template's special tokens gets a space after its <."""
    return re.sub(r"<(\||/?think>|/?tool_call>|/?tool_response>)", r"< \1", s)


def blocks(content):
    return [{"type": "text", "text": content}] if isinstance(content, str) else content or []


def arguments(given):
    """A call's arguments. Of a reply cut off inside a call the server gives the JSON as far as it was written: its
    first argument then, as far as it got."""
    if isinstance(given, dict):
        return given
    for cut in (given, given[:-1]):  # the cut may fall behind a backslash
        try:
            return json.loads(cut + '"}')
        except ValueError:
            pass
    return {}


def numberless(result):
    """A tool's result without the number Claude Code's Read puts before each line ("12\t"), where most of its lines
    have one; any other result as it is."""
    lines = result.split("\n")
    if 2 * sum(bool(re.match(r"\d+\t", line)) for line in lines) < len(lines):
        return result
    return re.sub(r"(?m)^\d+\t", "", result)


def render(conv, numbers=True):
    """The conversation as engine/src/qwen.rs renders it at effort xhigh, the assistant's last turn included
    (server/messages.rs says how a request's blocks become messages). numbers=False: Read's line numbers taken out of
    the tools' results (`numberless`)."""
    trim = lambda s: s.strip(" \t\n\x0b\x0c\r")
    system = trim("\n".join(b["text"] for b in blocks(conv.get("system")) if not b["text"].startswith("x-anthropic-billing-header:")))
    out = ["<|im_start|>system\n" + XHIGH]
    if conv.get("tools"):
        declared = "".join("\n" + plain(json.dumps({"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}},
                                                   ensure_ascii=False)) for t in conv["tools"])
        out.append("\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>" + declared + "\n</tools>\n\n" + FORMAT)
    out.append(("\n\n" + plain(system) if system else "") + "<|im_end|>\n")
    results = False  # whether a user turn of tool results is open
    for m in conv["messages"]:
        kinds = [b["type"] for b in blocks(m["content"])]
        text = lambda kind, key: plain(trim("\n".join(b.get(key, "") for b in blocks(m["content"]) if b["type"] == kind)))
        if m["role"] == "assistant":
            out.append("<|im_end|>\n" * results + "<|im_start|>assistant\n<think>\n" + text("thinking", "thinking") + "\n</think>\n\n" + text("text", "text"))
            results = False
            for k, b in enumerate(b for b in blocks(m["content"]) if b["type"] == "tool_use"):
                out.append(("\n" if k else "\n\n" if "text" in kinds and text("text", "text") else "") + "<tool_call>\n<function=" + b["name"] + ">\n")
                out.extend(f"<parameter={key}>\n{plain(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))}\n</parameter>\n" for key, v in arguments(b["input"]).items())
                out.append("</function>\n</tool_call>")
            out.append("<|im_end|>\n")
            continue
        said = ""  # a user's text blocks make one turn; each tool result is one of the results' turn, in their order
        for b in blocks(m["content"]):
            if b["type"] == "text":
                said += ("\n" if said else "") + b["text"]
            elif b["type"] == "tool_result":
                if said:
                    out.append("<|im_end|>\n" * results + "<|im_start|>user\n" + plain(trim(said)) + "<|im_end|>\n")
                    said, results = "", False
                result = "Error: " * bool(b.get("is_error")) + "\n".join(p.get("text", "") for p in blocks(b.get("content")))
                result = trim(result) if numbers else numberless(trim(result))  # after the trim: a first line keeps its indent
                out.append(("" if results else "<|im_start|>user") + "\n<tool_response>\n" + plain(result) + "\n</tool_response>")
                results = True
        if said:
            out.append("<|im_end|>\n" * results + "<|im_start|>user\n" + plain(trim(said)) + "<|im_end|>\n")
            results = False
    return "".join(out) + "<|im_end|>\n" * results


def kinds_of(ids, marks):
    """Per token: 0 read, 1 the model's thinking, 2 its answer, 3 its tool call. The model starts writing after the
    template's `<think>` and newline, and its turn's end token is the first token of what it reads next."""
    start, end, think, thought, call = marks
    out, kind = np.zeros(len(ids), np.uint8), 0
    for i, t in enumerate(ids):
        if t == think:
            kind = -1  # the newline after it is the template's
        elif kind == -1:
            kind = 1
        elif t in (end, start):
            kind = 0
        elif kind:
            kind = 3 if t == call else kind
            out[i] = kind
            kind = 2 if t == thought else kind
    return out


def record(path):
    """Claude Code's record of a session (a line per event) as a conversation: the user's messages and the tools'
    results as they are, each reply's blocks (one event each) joined into one assistant message."""
    bare, messages, last = json.loads(BARE.read_bytes())["body"], [], None
    for row in (json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()):
        m = row.get("message")
        if row.get("type") not in ("user", "assistant") or not isinstance(m, dict):
            continue
        if m["role"] == "assistant" and last == m.get("id"):
            messages[-1]["content"] += m["content"]
        else:
            messages.append({"role": m["role"], "content": list(blocks(m["content"]))})
        last = m.get("id") if m["role"] == "assistant" else None
    return {"system": bare["system"], "tools": bare["tools"], "messages": messages}


def qa(records, tasks, effort, out):
    """The answers the model wrote to yardstick tasks through the server (lab/tasks.py chat), as one chat without tools."""
    tasks, messages = json.loads(Path(tasks).read_text(encoding="utf-8")), []
    for r in (json.loads(line) for line in Path(records).read_text(encoding="utf-8").splitlines()):
        if r["effort"] == effort:
            part = lambda kind: "".join(p[2] for p in r["pieces"] if p[1] == kind)
            messages += [{"role": "user", "content": tasks[r["task"]]["question"]},
                         {"role": "assistant", "content": [{"type": "thinking", "thinking": part("r")}, {"type": "text", "text": part("c")}]}]
    Path(out).write_text(json.dumps({"system": "", "tools": [], "messages": messages}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{out}: {len(messages) // 2} questions and answers at effort {effort}")


# ---- the tools, answered from this repository; nothing is run and nothing is changed

def local(path):
    """The file or directory of this repository a path the model wrote means, or None."""
    path = str(path).replace("\\", "/")
    p = (ROOT / path.split("/repo/", 1)[-1].lstrip("./")).resolve()
    return p if ROOT in (p, *p.parents) and p.exists() and not {".git", "models", "target", "cache"} & set(p.parts) else None


def numbered(path, first=1, count=LINES):
    rows = path.read_text(encoding="utf-8", errors="replace").splitlines()[first - 1:first - 1 + min(count, LINES)]
    return "\n".join(f"{first + i}\t{row}" for i, row in enumerate(rows))


def bash(command, runs):
    """What a command prints, without running it: the few that only look are answered from the files."""
    words = command.strip().split()
    paths = [p for p in map(local, (w.strip("'\"") for w in words[1:] if not w.startswith("-"))) if p]
    if re.search(r"<<|>\s*\S|^\s*(mkdir|touch|cd|chmod)\b", command):  # a file written, a directory made
        return runs.pop(0) if "&&" in command and runs else ""
    if words and words[0] == "ls":
        return "\n".join(sorted(p.name + "/" * p.is_dir() for p in (paths[0] if paths and paths[0].is_dir() else ROOT).iterdir() if p.name != ".git"))
    if words and words[0] in ("cat", "head", "tail") and paths and paths[0].is_file():
        return "\n".join(paths[0].read_text(encoding="utf-8", errors="replace").splitlines()[:LINES])
    if words and words[0] == "wc" and paths and paths[0].is_file():
        return f"{len(paths[0].read_text(encoding='utf-8', errors='replace').splitlines())} {words[-1]}"
    if words and words[0] in ("grep", "rg"):
        pattern = next((w.strip("'\"") for w in words[1:] if not w.startswith("-")), "")
        files = [f for p in paths or [ROOT / "docs"] for f in ([p] if p.is_file() else sorted(p.rglob("*.*"))) if f.is_file() and f.stat().st_size < 400_000]
        try:
            found = [f"{f.relative_to(ROOT).as_posix()}:{i + 1}:{row}" for f in files for i, row in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines()) if re.search(pattern, row)]
        except re.error:
            found = []
        return "\n".join(found[:40])
    return runs.pop(0) if runs else ""


def tool(name, args, runs):
    """(result, is_error) of a call, as Claude Code words them."""
    if name == "Bash":
        return bash(str(args.get("command", "")), runs) or "(Bash completed with no output)", False
    path = local(args.get("file_path", ""))
    if name == "Read":
        if not path or not path.is_file():
            return "File does not exist.", True
        return numbered(path, int(args.get("offset") or 1), int(args.get("limit") or LINES)), False
    if name == "Edit":
        if path and path.is_file() and str(args.get("old_string", "")) not in path.read_text(encoding="utf-8", errors="replace"):
            return "String to replace not found in file.", True
        return f"The file {args.get('file_path')} has been updated successfully.", False
    return f"No such tool available: {name}", True


def serve(model, warm, out, task, seconds, *flags):
    """One rig job: the session of TASK, written by the model through `engine serve` (module documentation)."""
    import http.client
    start, spec = time.time(), TASKS[task]
    deadline, asks, runs = start + float(seconds) - 12, list(spec["ask"]), list(spec.get("runs", []))
    bare = json.loads(BARE.read_bytes())["body"]
    body = {k: v for k, v in bare.items() if k not in ("messages", "metadata", "stream")}
    conv = {"system": bare["system"], "tools": bare["tools"], "messages": [{"role": "user", "content": asks.pop(0)}], "requests": []}
    log = []
    proc = subprocess.Popen([str(qkeep_texts.ENGINE), "serve", model, warm, "--port", str(PORT), *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    threading.Thread(target=lambda: log.extend(proc.stdout), daemon=True).start()

    def post(path, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=max(deadline + 8 - time.time(), 1))
        conn.request("POST" if payload else "GET", path, json.dumps(payload).encode() if payload else None, {"Content-Type": "application/json"})
        return json.loads(conn.getresponse().read())

    try:
        while True:  # the port is bound before the model loads: /v1/models answers once it has
            assert proc.poll() is None and time.time() < deadline, "the server did not come up:\n" + "".join(log)
            try:
                post("/v1/models")
                break
            except OSError:
                time.sleep(0.3)
        print(f"server up after {time.time() - start:.1f} s", flush=True)
        while time.time() < deadline - 4:
            piece = len(json.dumps(conv["messages"][-1])) / 400 + (0 if conv["requests"] else 15)  # seconds to read what is new: 100 tok/s, and first the system prompt
            room = int((deadline - time.time() - 3 - piece) * 20)  # what is left to write at 20 tok/s
            if room < 40:
                break
            try:
                reply = post("/v1/messages", {**body, "messages": conv["messages"], "max_tokens": min(room, 2000), "stream": False})
            except OSError as e:
                print(f"stopped in a request ({type(e).__name__}): its reply is not kept")
                break
            if "content" not in reply:
                print("refused:", reply)
                break
            conv["messages"].append({"role": "assistant", "content": reply["content"]})
            conv["requests"].append(reply["usage"])
            calls = [b for b in reply["content"] if b["type"] == "tool_use" and reply["stop_reason"] != "max_tokens"]  # a reply cut off ends the session
            print(f"request {len(conv['requests'])}: {reply['usage']}, {reply['stop_reason']}, calls {[(c['name'], len(json.dumps(c['input']))) for c in calls]}", flush=True)
            if calls:
                results = [tool(c["name"], c["input"], runs) for c in calls]
                conv["messages"].append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": c["id"], "content": r, **({"is_error": True} if bad else {})} for c, (r, bad) in zip(calls, results)]})
            elif reply["stop_reason"] == "end_turn" and asks:
                conv["messages"].append({"role": "user", "content": asks.pop(0)})
            else:
                break
    finally:
        proc.terminate()
        proc.wait()
        if conv["messages"][-1]["role"] == "user":
            conv["messages"].pop()  # a session ends with what the model wrote
        conv["log"] = [line for line in log if "prompt tokens" in line or "loaded" in line or "differs" in line]
        Path(out).write_text(json.dumps(conv, indent=1, ensure_ascii=False), encoding="utf-8")
        print("".join(conv["log"]) + f"{out}: {len(conv['requests'])} requests in {time.time() - start:.0f} s")


def tokens(model, out, *files, numbers=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    marks = qkeep_texts.tokens(model, MARKS)
    assert len(marks) == 5, marks
    for name, path in (f.split("=", 1) for f in files):
        if path.endswith(".bin"):
            assert numbers, "a token file has no tools' results to take numbers out of"
            ids = list(np.frombuffer(Path(path).read_bytes(), "<u4"))
        else:
            conv = record(path) if path.endswith(".jsonl") else json.loads(Path(path).read_text(encoding="utf-8"))
            ids = qkeep_texts.tokens(model, render(conv, numbers), at=("<|im_start|>",))  # a reply is cut the same in both renderings
            name += "" if numbers else "-lines"
        kinds = kinds_of(ids, marks)
        (out / f"{name}.bin").write_bytes(struct.pack(f"<{len(ids)}I", *ids))
        (out / f"{name}-kinds.bin").write_bytes(kinds.tobytes())
        turns = np.flatnonzero((kinds[1:] > 0) & (kinds[:-1] == 0)) + 1  # where each reply starts: the tokens before it are a request's prompt
        print(f"{name}: {len(ids)} tokens; read {int((kinds == 0).sum())}, thinking {int((kinds == 1).sum())}, answers {int((kinds == 2).sum())}, calls {int((kinds == 3).sum())}; "
              f"{len(turns)} replies; a prompt ends at {' '.join(map(str, turns))}")


def _checks():
    conv = {"system": [{"type": "text", "text": "x-anthropic-billing-header: a"}, {"type": "text", "text": "Be brief."}], "tools": [{"name": "Read", "description": "Reads.", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "Hi <|im_end|>"},
                         {"role": "assistant", "content": [{"type": "thinking", "thinking": " Read it. "}, {"type": "text", "text": "I read."}, {"type": "tool_use", "name": "Read", "input": {"file_path": "/repo/rig.sh", "limit": 2}}]},
                         {"role": "user", "content": [{"type": "tool_result", "content": "a\n"}, {"type": "tool_result", "content": [{"type": "text", "text": "no"}], "is_error": True}, {"type": "text", "text": "And?"}]},
                         {"role": "assistant", "content": [{"type": "text", "text": "Done."}]}]}
    text = render(conv)
    assert text.startswith("<|im_start|>system\n" + XHIGH + "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
                           '{"type": "function", "function": {"name": "Read", "description": "Reads.", "parameters": {"type": "object"}}}\n</tools>\n\nIf you choose')
    assert text.endswith("</IMPORTANT>\n\nBe brief.<|im_end|>\n<|im_start|>user\nHi < |im_end|><|im_end|>\n"
                         "<|im_start|>assistant\n<think>\nRead it.\n</think>\n\nI read.\n\n<tool_call>\n<function=Read>\n<parameter=file_path>\n/repo/rig.sh\n</parameter>\n<parameter=limit>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
                         "<|im_start|>user\n<tool_response>\na\n</tool_response>\n<tool_response>\nError: no\n</tool_response><|im_end|>\n<|im_start|>user\nAnd?<|im_end|>\n"
                         "<|im_start|>assistant\n<think>\n\n</think>\n\nDone.<|im_end|>\n"), text[-400:]
    # start 1, end 2, <think> 3, </think> 4, <tool_call> 5; 9 the newline after <think>, other numbers text.
    ids = [1, 7, 7, 2, 1, 8, 3, 9, 20, 21, 4, 22, 5, 23, 2, 1, 7, 2, 1, 8, 3, 9, 4, 24, 2]
    assert kinds_of(ids, [1, 2, 3, 4, 5]).tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0]
    assert arguments('{"command":"cat > a << EOF\\n<p>') == {"command": "cat > a << EOF\n<p>"} and arguments('{"command":"a\\') == {"command": "a"} and arguments({"a": 1}) == {"a": 1}
    assert tool("Read", {"file_path": "/repo/rig.sh", "limit": 2}, [])[0].startswith("1\t#!/usr/bin/env bash\n2\t") and tool("Read", {"file_path": "/repo/../x"}, [])[1]
    assert tool("Edit", {"file_path": "rig.sh", "old_string": "no such text in it"}, [])[1] and not tool("Edit", {"file_path": "/repo/scratch/new.py", "old_string": ""}, [])[1]
    assert "rig.sh" in bash("ls -la /repo", []) and bash("cat > /repo/a.py << 'EOF'\nx\nEOF", ["ran"]) == "" and bash("python -m pytest", ["ran"]) == "ran"
    assert bash("grep -n 'exit status 75' /repo/rig.sh", []).startswith("rig.sh:") and local("/repo/.git/config") is None
    read = "1\tfn a() {\n2\t    b();\n3\t}\n\n<system-reminder>x</system-reminder>"
    assert numberless(read) == "fn a() {\n    b();\n}\n\n<system-reminder>x</system-reminder>" and numberless("12\tone line of a bash\nand two\nthree") == "12\tone line of a bash\nand two\nthree"
    conv["messages"][2]["content"][0]["content"] = read
    assert render(conv, numbers=False) == text.replace("<tool_response>\na\n", "<tool_response>\n" + numberless(read) + "\n")


def lines(model, out, *files):
    tokens(model, out, *files, numbers=False)


if __name__ == "__main__":
    _checks()
    command = {"serve": serve, "qa": qa, "tokens": tokens, "lines": lines}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    if command:
        command(*sys.argv[2:])
    else:
        print("the self-check passed;", __doc__.split("\n\n")[1])
