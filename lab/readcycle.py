"""A session's reads after its replies, for `engine run` with KEYHOLE_READS=@KINDS (results/qwen-read.md, "A session's
reads after its replies").

    python -I lab/readcycle.py make TOKENS.bin OUT_DIR [PREFIX WRITTEN SIZE,SIZE,... ROUNDS]
    python -I lab/readcycle.py sum LOG [LOG ...]

`make` writes OUT_DIR/cycle.bin and OUT_DIR/cycle-kinds.bin from a session's tokens (lab/qhot_sessions.py `tokens`:
u32 each): the first PREFIX tokens (40,000) read as one prompt, then ROUNDS times (4), for each SIZE in turn (2048,
3000, 700, 330, 96, 43): WRITTEN tokens (300) marked as an answer the model wrote, and SIZE tokens marked as read. The
tokens are the session's own in their order, whatever they were there, so every read is new text after a reply.

    KEYHOLE_READS=@OUT_DIR/cycle-kinds.bin KEYHOLE_READS_WRITE=1 engine run MODEL WARM OUT_DIR/cycle.bin --tokens 2 ...

then reads the prefix, and writes each reply token by token as the file has it (the head's drafts kept where they are
its tokens) and reads each read as a prompt of its own, a line for each with its time. The same switch with a
session's own kinds file (NAME-kinds.bin beside NAME.bin) replays that session; KEYHOLE_READS_FROM=N reads the calls
that end at position N or before as one prompt first.

`sum` prints, for each log of such a run, the mean time of its reads of each size (the first call left out), their
least and most, and the seconds of all reads and of all replies; with two logs or more, the last against the first.
"""
import re
import sys
from pathlib import Path

import numpy as np

LINE = re.compile(r"^(read|text|written) of (\d+) tokens after (\d+): ([\d.]+) ms")


def make(tokens, out, prefix=40000, written=300, sizes=(2048, 3000, 700, 330, 96, 43), rounds=4):
    """The cycle's tokens and kinds (0 read, 2 an answer written) from a session's tokens."""
    kinds = [np.zeros(prefix, np.uint8)]
    for _ in range(rounds):
        for size in sizes:
            kinds += [np.full(written, 2, np.uint8), np.zeros(size, np.uint8)]
    kinds = np.concatenate(kinds)
    assert len(kinds) <= len(tokens), f"the cycle takes {len(kinds)} tokens, the session has {len(tokens)}"
    out.mkdir(parents=True, exist_ok=True)
    tokens[: len(kinds)].tofile(out / "cycle.bin")
    kinds.tofile(out / "cycle-kinds.bin")
    return len(kinds), rounds * len(sizes)


def calls(log):
    """A log's calls after its first: {(kind, tokens): [ms, ...]}."""
    found = [m for m in map(LINE.match, Path(log).read_text(encoding="utf-8", errors="replace").splitlines()) if m]
    by = {}
    for m in found[1:]:
        by.setdefault((m.group(1), int(m.group(2))), []).append(float(m.group(4)))
    return by


def table(logs):
    """The lines `sum` prints for these logs."""
    cols = [calls(log) for log in logs]
    lines = []
    for key in sorted(cols[0], key=lambda k: (k[0] != "read", -k[1])):
        cells = []
        for by in cols:
            v = by.get(key, [])
            cells.append(f"{sum(v) / len(v):8.1f} ({min(v):6.1f}..{max(v):6.1f})" if v else " " * 26)
        change = ""
        if len(cols) > 1 and key in cols[-1]:
            a, b = (sum(c[key]) / len(c[key]) for c in (cols[0], cols[-1]))
            change = f" {100 * (b / a - 1):+6.1f}%"
        lines.append(f"  {key[0]:7s} {key[1]:5d} x{len(cols[0][key]):<2d} {' | '.join(cells)}{change}")
    for kind, name in (("read", "reads"), ("written", "written")):
        totals = [sum(sum(v) for k, v in by.items() if k[0] == kind) / 1e3 for by in cols]
        if totals[0] > 0:
            change = f"   {100 * (totals[-1] / totals[0] - 1):+.1f}%" if len(cols) > 1 else ""
            lines.append(f"  {name}, s: " + " | ".join(f"{t:8.2f}" for t in totals) + change)
    return lines


def check():
    """The self-check: a cycle's kinds, and a table from two logs written here."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        count, reads = make(np.arange(100, dtype=np.uint32), d, prefix=10, written=3, sizes=(7, 2), rounds=2)
        kinds = np.fromfile(d / "cycle-kinds.bin", dtype=np.uint8)
        assert (count, reads) == (40, 4) and list(kinds[10:22]) == [2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 2, 2]
        assert list(np.fromfile(d / "cycle.bin", dtype=np.uint32)) == list(range(40))
        for name, ms in (("a", (100.0, 50.0, 30.0, 10.0)), ("b", (100.0, 40.0, 30.0, 5.0))):
            text = f"text of 10 tokens after 0: {ms[0]} ms = 1 tok/s\nwritten of 3 tokens after 10: {ms[2]} ms = 1 tok/s\n"
            text += f"read of 7 tokens after 13: {ms[1]} ms = 1 tok/s\nread of 7 tokens after 20: {ms[3]} ms = 1 tok/s\n"
            (d / name).write_text(text, encoding="utf-8")
        lines = table([d / "a", d / "b"])
        assert lines[0].split()[:3] == ["read", "7", "x2"] and lines[0].endswith("-25.0%"), lines
        assert lines[-2].endswith("-25.0%") and lines[-1].endswith("+0.0%"), lines


if __name__ == "__main__":
    check()
    if len(sys.argv) > 3 and sys.argv[1] == "make":
        more = sys.argv[4:]
        numbers = [int(more[0]), int(more[1]), tuple(int(n) for n in more[2].split(",")), int(more[3])] if len(more) == 4 else []
        count, reads = make(np.fromfile(sys.argv[2], dtype=np.uint32), Path(sys.argv[3]), *numbers)
        print(f"{count} tokens, {reads} reads")
    elif len(sys.argv) > 2 and sys.argv[1] == "sum":
        print("\n".join(table(sys.argv[2:])))
    else:
        print("the self-check passed; see the file's first lines for the commands")
