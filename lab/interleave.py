"""Two conversations interleaved against a served engine, as VS Code's Copilot sent them in a served session: a growing
one (A, a system text of 60,000 characters of this repository's documents and a question of 3,000 more each turn) and a
short one (B, another system text) between every two of A's, A B A B ... six times each; each request's seconds at the
client, the prompt's tokens and those the engine kept, what it wrote (to compare two runs), and the total
(results/park.md).

    python -I lab/interleave.py PORT OUT.json [A|B|twos|heads]    # from the repository's root, an engine serving on PORT

With A or B, that conversation's requests alone, as without the other: what a parked run writes is to be the same.
With twos, two side requests (S) in a row between every two of A's, each a conversation of its own that starts as the
others do for some 4,000 tokens and goes on with some 1,500 of its own, as Copilot sent them too.
With heads, a program's template instead (H): twelve requests in a row that start with the same 1,445 tokens and end
with some 860 of their own, 200 tokens written to each.
Read again from its start, a conversation is read in other pieces, and writes the same only to the rounding. The
requests ask for temperature 0: the engine must take it (KEYHOLE_SAMPLING unset or "request", as `engine serve` has it
alone; the launchers and the app set "model", which draws every request at the model's own sampling)."""
import http.client, json, sys, time
port, out = int(sys.argv[1]), sys.argv[2]
only = sys.argv[3] if len(sys.argv) > 3 else "AB"
text = open("docs/architecture.md", encoding="utf-8").read() + open("docs/app.md", encoding="utf-8").read()
def ask(messages, limit=40):
    body = json.dumps({"model": "x", "messages": messages, "max_tokens": limit, "temperature": 0, "stream": False})
    t = time.time()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = json.loads(c.getresponse().read())
    return time.time() - t, r["choices"][0]["message"].get("content") or "", r["usage"]
while True:
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=2); c.request("GET", "/v1/models"); c.getresponse().read(); break
    except OSError:
        time.sleep(1)
a = [{"role": "system", "content": "You answer questions about the documents below.\n\n" + text[:60000]}]
b_system = "You write a short title for a chat.\n\n" + text[60000:84000]
log, t0 = [], time.time()
more = open("docs/setup.md", encoding="utf-8").read() + open("docs/limits.md", encoding="utf-8").read()
def side(n):
    return [{"role": "system", "content": "You summarize."}, {"role": "user", "content": text[60000:76000] + "\n\nIn one sentence, what does this part add?\n\n" + more[5200 * n: 5200 * n + 5200]}]
for n in range(12 if only == "heads" else 0):
    s, said, u = ask([{"role": "system", "content": "You judge cases by the rules given."}, {"role": "user", "content": text[60000:65200] + "\n\nThe case:\n\n" + more[1600 * n: 1600 * n + 1600] + "\n\nIs the case in line with the text above? Answer in a paragraph."}], 200)
    log.append({"who": "H", "s": round(s, 2), "prompt": u["prompt_tokens"], "kept": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "said": said})
for i in range(0 if only == "heads" else 6):
    a.append({"role": "user", "content": f"Question {i}: in one sentence, what does this part say?\n\n" + text[84000 + 3000 * i: 87000 + 3000 * i]})
    if "A" in only or only == "twos":
        s, said, u = ask(a)
        a.append({"role": "assistant", "content": said})
        log.append({"who": "A", "s": round(s, 2), "prompt": u["prompt_tokens"], "kept": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "said": said})
    if "B" in only:
        s, said, u = ask([{"role": "system", "content": b_system}, {"role": "user", "content": f"Title for chat number {i}?"}])
        log.append({"who": "B", "s": round(s, 2), "prompt": u["prompt_tokens"], "kept": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "said": said})
    for n in [2 * i, 2 * i + 1] if only == "twos" else []:
        s, said, u = ask(side(n))
        log.append({"who": "S", "s": round(s, 2), "prompt": u["prompt_tokens"], "kept": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "said": said})
json.dump({"total_s": round(time.time() - t0, 2), "requests": log}, open(out, "w"), indent=1)
print(json.dumps({"total_s": round(time.time() - t0, 2), "A_s": round(sum(r["s"] for r in log if r["who"] == "A"), 2), "B_s": round(sum(r["s"] for r in log if r["who"] != "A"), 2)}))
