"""A session's log (KEYHOLE_TIMES=1, the drafting head) by the context its requests had: what was
written by kind, the written passes by the positions they checked, and the reads by their length.

    python -I lab/logdepth.py LOG [EDGE ...]

EDGE: the positions that part the contexts (unless given, 40960, 81920 and 136000: where a cache
of 10,240 and of 20,480 blocks comes into use, KEYHOLE_KVRAM, and a third further). A request
counts where its prompt ended. `lab/logparts.py` gives the same log by a token's parts and
`lab/logpasses.py` the whole session's passes; this one keeps both the passes and the contexts
apart, since a pass of eight positions and a pass of one are different work, a context of 40,000
and one of 120,000 hold different experts in VRAM, and two sessions differ in how much of each
they write.

The log's tables of passes are sums since the load, printed after each request: a request's own are
the difference of two, exact to the tables' digits (a hundredth of a millisecond a pass, a tenth
for the pass's whole time), so a single request's are rough and a part of the session's are not.
"""
import re
import sys

path = sys.argv[1]
edges = [int(a) for a in sys.argv[2:]] or [40960, 81920, 136000]
lines = open(path, encoding="utf-8", errors="replace").read().splitlines()

REQ = re.compile(r"^msg_(\d+): (\d+) prompt tokens, (\d+) kept, (\d+) run in ([0-9.]+) s = [0-9.]+ tok/s; (\d+) written in ([0-9.]+) s")
KIND = re.compile(r"msg_(\d+): written by kind: thinking (\d+) in ([0-9.]+) s, answers (\d+) in ([0-9.]+) s, calls (\d+) in ([0-9.]+) s")
PICKS = re.compile(r"the (\d+) tokens written before this prompt: VRAM ([0-9.]+)%, RAM ([0-9.]+)%, SSD ([0-9.]+)% of their picks")
PASS = re.compile(
    r"(\d+) passes that checked (\d+) positions wrote ([0-9.]+) tokens a pass in ([0-9.]+) ms: drafting ([0-9.]+).*?"
    r"on the GPU's clock the layers up to their picks ([0-9.]+), their shared and VRAM experts ([0-9.]+), idle until the CPU's sums ([0-9.]+), "
    r"the output ([0-9.]+); on the CPU's, encoding and submitting ([0-9.]+), idle until the picks ([0-9.]+), asking the store ([0-9.]+), "
    r"the experts that are there ([0-9.]+)")
KV = re.compile(r"msg_(\d+): KEYHOLE_KVRAM since the load: .*?\((\d+) runs of \d+ layers\): blocks found in the cache ([0-9.]+), read from RAM ([0-9.]+)")
# A pass's columns after its count: tokens, ms, drafting, up to the picks, the GPU's experts, idle, the output,
# encoding, the CPU idle until the picks, asking the store, the CPU's experts.
TOKENS, MS, PICKED, EXPERTS, IDLE, OUTPUT, CPU = 1, 2, 4, 5, 6, 7, 11

requests, order = {}, []
after = None  # the request whose written tokens the next tables are about
sums = {}     # a pass's length -> the table's last row, as sums
runs = (0, 0.0)
for line in lines:
    m = REQ.match(line)
    if m:
        after = int(m.group(1))
        requests[after] = dict(prompt=int(m.group(2)), run=int(m.group(4)), read_s=float(m.group(5)), written=int(m.group(6)), write_s=float(m.group(7)), passes={})
        order.append(after)
        continue
    m = KIND.search(line)
    if m:
        requests[int(m.group(1))]["kind"] = [float(v) for v in m.groups()[1:]]
        continue
    m = KV.search(line)
    if m:
        n, read = int(m.group(2)), float(m.group(4))
        requests[int(m.group(1))]["missed"] = (n - runs[0], read * n - runs[1] * runs[0])  # runs, blocks read from RAM a layer
        runs = (n, read)
        continue
    m = PICKS.search(line)
    if m and after is not None and requests[after]["written"] == int(m.group(1)):
        requests[after]["ram"] = float(m.group(3))
        continue
    m = PASS.search(line)
    if m and after is not None:
        n, k = int(m.group(1)), int(m.group(2))
        row = [n] + [n * float(v) for v in m.groups()[2:]]
        last = sums.get(k, [0.0] * len(row))
        if n < last[0]:  # the engine was started again
            last = [0.0] * len(row)
        requests[after]["passes"][k] = [a - b for a, b in zip(row, last)]
        sums[k] = row

reqs = [requests[i] for i in order]
names = [f"under {edges[0]}"] + [f"{a} to {b}" for a, b in zip(edges, edges[1:])] + [f"from {edges[-1]}", "all"]
parts = len(names)


def part(r):
    return next((b for b, e in enumerate(edges) if r["prompt"] < e), len(edges))


def per(f):
    return [f([r for r in reqs if b == parts - 1 or part(r) == b]) for b in range(parts)]


def table(title, rows):
    print(title)
    print("  " + " " * 42 + "".join(f"{n:>17}" for n in names))
    for name, values in rows:
        print("  " + f"{name:<42}" + "".join(f"{v:>17}" for v in values))


def ratio(a, b, digits=1):
    return f"{a / b:.{digits}f}" if b > 0 else "-"


def kind(i):
    return lambda s: sum(r["kind"][i] for r in s if "kind" in r)


def passes(s, lengths):
    total = [0.0] * 12
    for r in s:
        for k, row in r["passes"].items():
            if k in lengths:
                total = [a + b for a, b in zip(total, row)]
    return total


print(f"== {path}: {len(reqs)} requests, contexts up to {max(r['prompt'] for r in reqs)}")
weighed = lambda s: sum(r["written"] for r in s if "ram" in r)
table("written", [
    ("requests", per(len)),
    ("tokens written", per(lambda s: sum(r["written"] for r in s))),
    ("tok/s", per(lambda s: ratio(sum(r["written"] for r in s), sum(r["write_s"] for r in s)))),
    ("calls: tokens", per(lambda s: f"{kind(4)(s):.0f}")),
    ("calls: tok/s", per(lambda s: ratio(kind(4)(s), kind(5)(s)))),
    ("thinking: tokens", per(lambda s: f"{kind(0)(s):.0f}")),
    ("thinking: tok/s", per(lambda s: ratio(kind(0)(s), kind(1)(s)))),
    ("answers: tokens", per(lambda s: f"{kind(2)(s):.0f}")),
    ("answers: tok/s", per(lambda s: ratio(kind(2)(s), kind(3)(s)))),
    ("RAM's share of the picks, %", per(lambda s: ratio(sum(r["ram"] * r["written"] for r in s if "ram" in r), weighed(s)))),
    ("blocks read from RAM a layer a run", per(lambda s: ratio(sum(r["missed"][1] for r in s if "missed" in r), sum(r["missed"][0] for r in s if "missed" in r)))),
])
EVERY = set(range(1, 33))
for title, lengths in [("passes of 1 to 3 positions", {1, 2, 3}), ("passes of 4", {4}), ("passes of 5 to 7", {5, 6, 7}), ("passes of 8", {8})]:
    mean = lambda i: per(lambda s: (lambda t: ratio(t[i], t[0], 2))(passes(s, lengths)))
    table(title, [
        ("passes", per(lambda s: f"{passes(s, lengths)[0]:.0f}")),
        ("share of all passes' time, %", per(lambda s: ratio(100 * passes(s, lengths)[MS], passes(s, EVERY)[MS]))),
        ("tokens a pass", mean(TOKENS)),
        ("ms a pass", mean(MS)),
        ("  the layers up to their picks (GPU)", mean(PICKED)),
        ("  the shared and VRAM experts (GPU)", mean(EXPERTS)),
        ("  idle until the CPU's sums (GPU)", mean(IDLE)),
        ("  the output (GPU)", mean(OUTPUT)),
        ("  the experts that are there (CPU)", mean(CPU)),
    ])
sizes = [(1, 64), (64, 512), (512, 2048), (2048, 8192), (8192, 10**9)]
print("reads by the positions run: requests, positions, tok/s")
print("  " + " " * 42 + "".join(f"{n:>17}" for n in names))
for low, high in sizes:
    row = []
    for b in range(parts):
        chosen = [r for r in reqs if low <= r["run"] < high and (b == parts - 1 or part(r) == b)]
        n, s = sum(r["run"] for r in chosen), sum(r["read_s"] for r in chosen)
        row.append(f"{len(chosen)}, {n}, {n / s:.0f}" if s > 0 else "-")
    print("  " + f"{f'{low} to {high - 1}' if high < 10**9 else f'{low} and more':<42}" + "".join(f"{v:>17}" for v in row))
read, read_s = sum(r["run"] for r in reqs), sum(r["read_s"] for r in reqs)
written, write_s = sum(r["written"] for r in reqs), sum(r["write_s"] for r in reqs)
print(f"in all: {read} positions read in {read_s:.1f} s ({read / read_s:.1f} tok/s), {written} tokens written in {write_s:.1f} s ({written / write_s:.2f} tok/s)")
