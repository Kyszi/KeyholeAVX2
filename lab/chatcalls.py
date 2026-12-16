"""What the model's tools did in a conversation of the app's chat, from the conversation's file.

    python -I lab/chatcalls.py [--looks WORDS] CHAT.json [CHAT.json...]

The app keeps a conversation as %LOCALAPPDATA%\\Keyhole\\chats\\ID.json (app/host/chats.mjs): the items the page shows
(each call of a tool with its arguments, how it went and its result) and the messages the engine is sent. This reads
counts only and prints nothing of what was said, no path and no command: the calls by tool and how each ended; the
replies whose calls only took or only read a picture; what Write refused and whether the content came again; how
much of each web page WebFetch gave; the pictures the file holds and their share of its size.

A reply here is one assistant message with its calls, as the engine was sent it back. A reply "looked through a
command" where every call of it is a command of Bash that drives a browser: one whose words match WORDS (a regular
expression; by default the words that take a picture: screenshot, capture). It "read a picture" where every call of it
is a Read whose result is a picture.
"""
import json
import os
import re
import sys

SHOT = re.compile(r"\bscreenshot\b|--screenshot\b|\bcapture\b", re.I)
SLEEP = re.compile(r"\bsleep\s+([0-9.]+)")
PAGE = re.compile(r"^\[web page \S+, characters (\d+) to (\d+) of (\d+)\.")
REFUSED = re.compile(r'never overwrites|would (?:write the file anew and )?drop the rest|named no mode')


def texts(message):
    return [b for b in message["content"] if isinstance(b, dict)]


def report(path, looks):
    chat = json.load(open(path, encoding="utf-8"))
    calls = [i for i in chat["items"] if i.get("t") == "tool"]
    by = {}
    for c in calls:
        tool = "an MCP server's" if c["name"].startswith("mcp__") else c["name"]
        row = by.setdefault(tool, {"done": 0, "error": 0, "denied": 0})
        row[c.get("state") if c.get("state") in row else "error"] += 1
    print(f"{os.path.basename(path)}: {len(calls)} calls in {sum(1 for i in chat['items'] if i.get('t') == 'user')} turns")
    for tool, row in sorted(by.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"  {tool:<16} {sum(row.values()):>4}   failed {row['error']:>3}   not allowed {row['denied']:>3}")

    # The replies, by what their calls did.
    item = {c["id"]: c for c in calls}
    replies = [m for m in chat["messages"] if m["role"] == "assistant"]
    took = read = waits = 0
    for m in replies:
        used = [item.get(b["id"]) for b in texts(m) if b.get("type") == "tool_use"]
        used = [c for c in used if c]
        if not used:
            continue
        shots = [c for c in used if c["name"] == "Bash" and looks.search(str(c.get("input", {}).get("command", "")))]
        seen = [c for c in used if c["name"] == "Read" and c.get("pictures")]
        waits += sum(float(s) for c in shots for s in SLEEP.findall(str(c["input"].get("command", ""))))
        took += len(shots) == len(used)
        read += len(seen) == len(used)
    print(f"  replies: {len(replies)}; looked through a command in {took}, read a picture in {read}; {waits:.0f} s of sleep written into those commands")

    # Write: what was refused for want of a confirmation, and whether the same file's next call brought content again.
    writes = [c for c in calls if c["name"] == "Write"]
    refused = [n for n, c in enumerate(writes) if c.get("state") == "error" and REFUSED.search(str(c.get("result", "")))]
    again = 0
    for n in refused:
        target = str(writes[n].get("input", {}).get("file_path") or writes[n].get("input", {}).get("path") or "")
        later = next((c for c in writes[n + 1:] if str(c.get("input", {}).get("file_path") or c.get("input", {}).get("path") or "") == target), None)
        again += bool(later and str(later.get("input", {}).get("content") or ""))
    print(f"  Write: {len(writes)} calls, {len(refused)} refused for a confirmation; the file's next call brought its content again in {again}")

    # WebFetch: the part of each page a call gave.
    parts = [PAGE.match(str(c.get("result", ""))) for c in calls if c["name"] == "WebFetch"]
    parts = [(int(m[1]), int(m[2]), int(m[3])) for m in parts if m]
    whole = sum(1 for a, b, n in parts if a == 0 and b >= n)
    cut = sorted(((a, b, n) for a, b, n in parts if a > 0 or b < n), key=lambda p: (p[2], p[0]))
    print(f"  WebFetch: {len(parts)} calls gave a page; {whole} gave all of it; the others, characters: " + (", ".join(f"{a:,} to {b:,} of {n:,}" for a, b, n in cut) or "none"))

    # Pictures: in the items and in the messages. A conversation kept before pictures were files of their own holds
    # them as base64; since then its file holds their names, and they are in ID.pictures beside it.
    beside = path[:-5] + ".pictures" if path.endswith(".json") else path + ".pictures"

    def pictures(node, found):
        if isinstance(node, dict):
            if str(node.get("media_type", "")).startswith("image/") and (isinstance(node.get("data"), str) or isinstance(node.get("file"), str)):
                found.append(("in", len(node["data"])) if isinstance(node.get("data"), str) else ("out", node["file"]))
            for value in node.values():
                pictures(value, found)
        elif isinstance(node, list):
            for value in node:
                pictures(value, found)
        return found
    shown, sent = pictures(chat["items"], []), pictures(chat["messages"], [])
    inside = sum(n for kind, n in shown + sent if kind == "in")
    files = {name for kind, name in shown + sent if kind == "out"}
    outside = sum(os.path.getsize(os.path.join(beside, name)) for name in files if os.path.exists(os.path.join(beside, name)))
    print(f"  pictures: {len(sent)} in the messages, {len(shown)} in the page's items; {inside / 1e6:.1f} MB of them as base64 in the file, which is {os.path.getsize(path) / 1e6:.1f} MB; "
          f"{len(files)} as files beside it, {outside / 1e6:.1f} MB")


if __name__ == "__main__":
    args = sys.argv[1:]
    looks = SHOT
    if args[:1] == ["--looks"]:
        looks, args = re.compile(args[1], re.I), args[2:]
    if not args:
        sys.exit(__doc__)
    for chat in args:
        report(chat, looks)
