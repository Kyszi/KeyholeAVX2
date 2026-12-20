"""What a server holds of requests it should not hold whole, and what it makes of calls and pictures sent back oddly.

    python -I lab/bounds.py ENGINE MODEL.gguf WARM.bin VISION.gguf [ENGINE FLAGS...]

Starts `ENGINE serve MODEL.gguf WARM.bin --port 8096 --ctx 8192 --ram-gb 8 --vision VISION.gguf FLAGS` (FLAGS may name
another `--ctx`), waits until it answers, sends the requests below, says what each got and the most RAM the engine's
process held while it was served, over what it held before it, and stops the server through its stop file. Python's
standard library only. One rig job, about 60 s on Qwen4-35B-A3B's UD-IQ4_XS. It checks nothing itself: it prints, for
a build before a change and one after it.

  1. A conversation whose assistant's call has arguments of "", and 2. one whose arguments are a call cut off
     (`{"path": "a.md", "content": "half a fi`), each sent fresh to the server.
  3. A GIF whose screen is 0 by 5 around a frame of 1 by 1.
  4. A count of tokens of one message of 10 MB of digits.
  5. A chat request of "hi" with an ignored member that holds a list of 16 million zeros (32 MB).
  6. Six connections that each announce a body of 500,000,000 bytes and send 1 MB of it, held 6 s.
  7. One picture of 1,600 x 1,200 four times in a request, then 8. four such pictures; and the log's lines of the
     pictures new to the server.

The RAM is the process's private bytes and its working set (Windows), or its resident set for both (Linux), read every
10 ms. The engine's log is written to `keyhole-bounds.log` in the system's temporary folder.
"""
import base64
import http.client
import json
import os
import platform
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib

PORT = 8096
engine, model, warm, vision, flags = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
log_path, stop = os.path.join(tempfile.gettempdir(), "keyhole-bounds.log"), os.path.join(tempfile.gettempdir(), "keyhole-bounds.stop")
if os.path.exists(stop):
    os.remove(stop)


def png(w, h, seed):
    """A picture of w x h of its own pixels, as a PNG file."""
    rows = b"".join(b"\0" + bytes(v for x in range(w) for v in ((x * 7 + y * 3 + seed) % 256, (x + seed * 40) % 256, (y * 5) % 256)) for y in range(h))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")


def call(arguments):
    tool = {"type": "function", "function": {"name": "ping", "description": "ping", "parameters": {"type": "object", "properties": {}}}}
    said = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": arguments}}]}
    return {"messages": [{"role": "user", "content": "Ping it."}, said, {"role": "tool", "tool_call_id": "c1", "content": "pong"}], "tools": [tool], "max_tokens": 8}


def post(path, body):
    """The status, the first 200 characters of the answer, and the seconds."""
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    t = time.time()
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    c.request("POST", path, data, {"Content-Type": "application/json"})
    r = c.getresponse()
    said = r.read().decode("utf-8", "replace")
    return r.status, said[:200], time.time() - t


def sizes(pid):
    """The process's private bytes and working set now, in MB."""
    if platform.system() == "Windows":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS_EX
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(k, ctypes.c_size_t) for k in ("peak_ws", "ws", "a", "b", "c", "d", "pagefile", "peak_pagefile", "private")]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        c = Counters(cb=ctypes.sizeof(Counters))
        k32.K32GetProcessMemoryInfo(wintypes.HANDLE(h), ctypes.byref(c), c.cb)
        k32.CloseHandle(wintypes.HANDLE(h))
        return c.private >> 20, c.ws >> 20
    rss = int(re.search(r"VmRSS:\s+(\d+)", open(f"/proc/{pid}/status").read()).group(1)) >> 10
    return rss, rss


def during(pid, work):
    """What `work` gives, and the most private bytes and working set the process held while it ran, over before it."""
    before, most, done = sizes(pid), [0, 0], threading.Event()

    def watch():
        while not done.is_set():
            now = sizes(pid)
            most[0], most[1] = max(most[0], now[0]), max(most[1], now[1])
            time.sleep(0.01)

    t = threading.Thread(target=watch)
    t.start()
    try:
        got = work()
    finally:
        done.set()
        t.join()
    return got, (max(most[0] - before[0], 0), max(most[1] - before[1], 0))


def say(what, pid, path, body):
    (status, text, seconds), (private, working) = during(pid, lambda: post(path, body))
    print(f"{what}: HTTP {status} in {seconds:.2f} s; the most it held meanwhile: +{private:,} MB private, +{working:,} MB working set")
    print(f"  {text[:160]}", flush=True)


log = open(log_path, "w")
ctx = [] if "--ctx" in flags else ["--ctx", "8192"]
server = subprocess.Popen([engine, "serve", model, warm, "--port", str(PORT), *ctx, "--ram-gb", "8", "--vision", vision, *flags], stdout=log, stderr=log, env={**os.environ, "KEYHOLE_STOP": stop})
try:
    for _ in range(120):
        try:
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
            c.request("GET", "/health")
            if c.getresponse().status == 200:
                break
        except OSError:
            pass
        time.sleep(1)
    pid = server.pid
    print(f"at rest: {sizes(pid)[0]:,} MB private, {sizes(pid)[1]:,} MB working set", flush=True)
    say("1. arguments of \"\"", pid, "/v1/chat/completions", call(""))
    say("2. arguments cut off", pid, "/v1/chat/completions", call('{"path": "a.md", "content": "half a fi'))
    gif = base64.b64encode(b"GIF89a\0\0\x05\0\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02D\x01\0;").decode()
    say("3. a GIF of 0 x 5", pid, "/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": f"data:image/gif;base64,{gif}"}}]}], "max_tokens": 8})
    say("4. a count of 10 MB of digits", pid, "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "7" * (10 << 20)}]})
    zeros = b'{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "pad": [' + (b"0," * (16 << 20))[:-1] + b"]}"
    say("5. 32 MB of zeros in an ignored member", pid, "/v1/chat/completions", zeros)

    def hold():
        held = []
        for _ in range(6):
            s = socket.create_connection(("127.0.0.1", PORT))
            s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nContent-Type: application/json\r\nContent-Length: 500000000\r\n\r\n".encode() + b" " * (1 << 20))
            held.append(s)
        time.sleep(6)
        for s in held:
            s.close()

    _, (private, working) = during(pid, hold)
    print(f"6. six connections that announce 500 MB and send 1 MB, held 6 s: the most held meanwhile: +{private:,} MB private, +{working:,} MB working set", flush=True)
    picture = lambda seed: {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png(1600, 1200, seed)).decode()}}
    ask = lambda parts: {"model": "x", "max_tokens": 1, "messages": [{"role": "user", "content": parts + [{"type": "text", "text": "Which of these differ?"}]}]}
    say("7. one picture four times", pid, "/v1/messages", ask([picture(1)] * 4))
    say("8. four pictures", pid, "/v1/messages", ask([picture(k) for k in range(2, 6)]))
finally:
    open(stop, "w").close()
    try:
        server.wait(timeout=30)
    except subprocess.TimeoutExpired:
        server.kill()
    log.close()
lines = [line.rstrip() for line in open(log_path, encoding="utf-8", errors="replace")]
print("the log's refusals and pictures:")
for line in lines:
    if re.search(r"refused|dropped|failed|pictures new", line):
        print("  " + line[:200])
