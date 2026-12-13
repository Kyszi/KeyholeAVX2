"""Drafts copied from the context (prompt lookup decoding: docs/prior-art.md): what a pass that checks them would
have accepted, replayed on the sessions recorded for lab/qhot.py.

    python -I lab/qlookup.py           the self-check alone
    python -I lab/qlookup.py C         C = results/cache of the main checkout: the tables (a second of one thread)
    python -I lab/qlookup.py C lines   the sessions that have NAME-lines.bin: copies from the context alone, and from it
                                       or the same context with Read's line numbers taken out (`replay_lines`)

A session is C/qwen-hot/NAME.bin (u32 token ids) with NAME-kinds.bin (u8 a token: 0 read, 1 thinking, 2 answers,
3 calls; lab/qhot_sessions.py). Token ids and kinds only; nothing of a session's text is printed.

The driver replayed: the context holds every token up to t, the last of them the main model's own. The longest run of
the last 16 down to `least` tokens that also ends earlier in the context is looked up (the latest such place), and the K tokens that
followed it there are the drafts for t+1 .. t+K. The main model checks them in one pass of 1 + K positions and keeps the
drafts up to the first that is not what it wrote, so a pass gives 1 + (leading drafts that match) tokens. With no run of
at least `least` tokens found, the pass is a plain step. What the model wrote is the recording (the session's own
sampling), so a match is a match against what was really written.
"""
import sys
from pathlib import Path

import numpy as np

KINDS = ("thinking", "answers", "calls")


def replay(ids, kinds, k, least=2, longest=16):
    """Per kind (of the pass's first token): [tokens written, passes, passes that drafted, drafts made, drafts accepted]."""
    seen = [dict() for _ in range(longest + 1)]  # seen[n][run of n tokens] = the latest position where it ends
    out = np.zeros((4, 5), np.int64)
    ids = [int(t) for t in ids]
    t, done = 0, 0  # done: positions whose runs are in `seen` are those below it
    n_tokens = len(ids)
    while t < n_tokens:
        while done < t:  # every run that ends before t
            for n in range(least, longest + 1):
                if done + 1 >= n:
                    seen[n][tuple(ids[done + 1 - n:done + 1])] = done
            done += 1
        kind = kinds[t]
        if kind == 0:
            t += 1
            continue
        # The token at t is written (the main model's own). Its reply runs while the kinds stay above 0.
        at = None
        for n in range(longest, least - 1, -1):
            if t + 1 >= n:
                at = seen[n].get(tuple(ids[t + 1 - n:t + 1]))
                if at is not None:
                    break
        accepted = made = 0
        if at is not None:
            for i in range(1, k + 1):
                if t + i >= n_tokens or kinds[t + i] == 0 or at + i >= t:  # the reply is over, or the copy runs into itself
                    break
                made += 1
                if ids[at + i] != ids[t + i]:
                    break
                accepted += 1
        out[kind] += (1 + accepted, 1, made > 0, made, accepted)
        t += 1 + accepted
    return out


def runs(kinds):
    """Each reply's [start, end): the runs of written tokens (kinds above 0)."""
    w = np.asarray(kinds) > 0
    return list(zip(np.flatnonzero(w & ~np.r_[False, w[:-1]]).tolist(), (np.flatnonzero(w & ~np.r_[w[1:], False]) + 1).tolist()))


def replay_lines(ids, kinds, lids, lkinds, k, least=2, longest=16):
    """`replay`, with a second context to copy from: lids, the same conversation with the line numbers of Claude Code's
    Read taken out of the tools' results (lab/qhot_sessions.py `lines`), whose replies are the same tokens. A file's
    lines copied into a call then run on past each line's end, where in the context the next line's number stands.
    Each pass looks up the longest run in both, each only as far as the reply has got; it copies from the one whose run
    is longer, from lids where they tie. Returns `replay`'s table and the passes that copied from lids."""
    ids, lids = [int(t) for t in ids], [int(t) for t in lids]
    raw, num = runs(kinds), runs(lkinds)
    assert len(raw) == len(num), (len(raw), len(num))
    there = np.full(len(ids), -1, np.int64)  # a written token's place in lids
    for (a, b), (c, d) in zip(raw, num):
        assert ids[a:b] == lids[c:d], "the replies differ"
        there[a:b] = np.arange(c, d)
    streams = [(ids, [dict() for _ in range(longest + 1)]), (lids, [dict() for _ in range(longest + 1)])]
    done = [0, 0]
    out, from_lines = np.zeros((4, 5), np.int64), 0
    t, n_tokens = 0, len(ids)
    while t < n_tokens:
        kind = kinds[t]
        if kind == 0:
            t += 1
            continue
        now = (t, int(there[t]))  # the context's last token in each stream
        found = []
        for s, ((stream, seen), at_now) in enumerate(zip(streams, now)):
            while done[s] < at_now:  # every run that ends before the last token
                for n in range(least, longest + 1):
                    if done[s] + 1 >= n:
                        seen[n][tuple(stream[done[s] + 1 - n:done[s] + 1])] = done[s]
                done[s] += 1
            for n in range(longest, least - 1, -1):
                if at_now + 1 >= n and (at := seen[n].get(tuple(stream[at_now + 1 - n:at_now + 1]))) is not None:
                    found.append((n, s, at))
                    break
        accepted = made = 0
        if found:
            n, s, at = max(found)  # the longer run; of equals, lids (s = 1)
            stream, at_now = streams[s][0], now[s]
            for i in range(1, k + 1):
                if t + i >= n_tokens or kinds[t + i] == 0 or at + i >= at_now:
                    break
                made += 1
                if stream[at + i] != ids[t + i]:
                    break
                accepted += 1
            from_lines += s == 1 and made > 0
        out[kind] += (1 + accepted, 1, made > 0, made, accepted)
        t += 1 + accepted
    return out, from_lines


def check():
    # "1 2 3 4 9" read, then "1 2 3 4 7" written. Runs of one token count: after the model's own "1" the drafts 2 3 4
    # are copied and kept (4 tokens in one pass), then "7" is a plain step (never seen before).
    ids = [1, 2, 3, 4, 9, 1, 2, 3, 4, 7]
    kinds = np.array([0, 0, 0, 0, 0, 2, 2, 2, 2, 2], np.uint8)
    assert replay(ids, kinds, 3, least=1)[2].tolist() == [5, 2, 1, 3, 3]
    # Runs of two at least: "1" is a plain step ("9 1" is new); after "1 2" the drafts are 3 4 9, of which 3 4 are kept.
    assert replay(ids, kinds, 3, least=2)[2].tolist() == [5, 3, 1, 3, 2]
    # A file read with numbers (8 9: "1\t", "2\t"; 5 and 6 its lines' ends), then its two lines copied without them.
    # The context alone: after "1 5" the copy meets the number 9 and stops. Without the numbers it runs on to the end.
    ids = [8, 1, 5, 9, 2, 6, 0, 1, 5, 2, 6]
    lids = [1, 5, 2, 6, 0, 1, 5, 2, 6]
    kinds, lkinds = np.array([0] * 7 + [3] * 4, np.uint8), np.array([0] * 5 + [3] * 4, np.uint8)
    assert replay(ids, kinds, 3)[3].tolist() == [4, 4, 1, 1, 0]
    table, from_lines = replay_lines(ids, kinds, lids, lkinds, 3)
    assert table[3].tolist() == [4, 2, 1, 2, 2] and from_lines == 1, (table[3], from_lines)
    print("the self-check passed")


def lines_tables(c):
    """The sessions that have NAME-lines.bin: what a pass takes copying from the context alone, and from it or the same
    context without Read's line numbers (`replay_lines`); calls, and every kind together."""
    cell = lambda v: f"{v[0] / max(v[1], 1):6.2f} {100 * v[2] / max(v[1], 1):4.0f}% {100 * v[4] / max(v[3], 1):4.0f}% {(v[3] - v[4]) / max(v[0], 1):5.2f}"
    load = lambda name: (np.fromfile(c / f"{name}.bin", np.uint32), np.fromfile(c / f"{name}-kinds.bin", np.uint8))
    names = [p.name[:-len("-lines.bin")] for p in sorted(c.glob("*-lines.bin"))]
    print("each cell: tokens a pass, passes that drafted, drafts kept, drafts wasted a token written")
    for k in (3, 7):
        print(f"\n{k} drafts a pass, a run of 2 tokens or more looked up: the context alone, then with it the context without Read's line numbers")
        print(f"{'session':12}{'written':>8}  " + "".join(f"{col:>24}  " for col in ("calls", "calls, lines", "all", "all, lines")) + "passes copied from the second")
        for name in names:
            (ids, kinds), (lids, lkinds) = load(name), load(f"{name}-lines")
            a = replay(ids[:len(kinds)], kinds, k)
            b, from_lines = replay_lines(ids[:len(kinds)], kinds, lids[:len(lkinds)], lkinds, k)
            print(f"{name:12}{int(a[:, 0].sum()):8}  {cell(a[3])}  {cell(b[3])}  {cell(a.sum(0))}  {cell(b.sum(0))}  {from_lines}")


if __name__ == "__main__":
    check()
    if len(sys.argv) > 2 and sys.argv[2] == "lines":
        lines_tables(Path(sys.argv[1]) / "qwen-hot")
    elif len(sys.argv) > 1:
        c = Path(sys.argv[1]) / "qwen-hot"
        names = [p.name[:-len("-kinds.bin")] for p in sorted(c.glob("*-kinds.bin")) if not p.name.startswith("warm") and not p.name.endswith("-lines-kinds.bin")
                 and (c / (p.name[:-len("-kinds.bin")] + ".bin")).exists()]
        data = {name: (np.fromfile(c / f"{name}.bin", np.uint32), np.fromfile(c / f"{name}-kinds.bin", np.uint8)) for name in names}
        cell = lambda v: f"{v[0] / max(v[1], 1):6.2f} {100 * v[2] / max(v[1], 1):4.0f}% {100 * v[4] / max(v[3], 1):4.0f}% {(v[3] - v[4]) / max(v[0], 1):5.2f}" if v[0] else " " * 24
        print("each cell: tokens a pass, passes that drafted, drafts kept, drafts wasted a token written")
        for k in (3, 7):
            print()
            print(f"{k} drafts a pass, a run of 2 tokens or more looked up")
            print(f"{'session':10}{'written':>8}  " + "".join(f"{kind:>24}  " for kind in KINDS + ("all",)))
            total = np.zeros((4, 5), np.int64)
            for name, (ids, kinds) in data.items():
                r = replay(ids[:len(kinds)], kinds, k)
                total += r
                print(f"{name:10}{int(r[:, 0].sum()):8}  " + "".join(cell(r[i]) + "  " for i in (1, 2, 3)) + cell(r.sum(0)))
            print(f"{'all':10}{int(total[:, 0].sum()):8}  " + "".join(cell(total[i]) + "  " for i in (1, 2, 3)) + cell(total.sum(0)))
        print()
        print("by the shortest run looked up (L) and the drafts a pass (K): every session together")
        print(f"{'':10}" + "".join(f"{kind:>24}  " for kind in KINDS + ("all",)))
        for least in (2, 3, 4, 6, 8, 12):
            for k in (3, 7):
                total = sum(replay(ids[:len(kinds)], kinds, k, least) for ids, kinds in data.values())
                print(f"L {least:2} K {k}  " + "".join(cell(total[i]) + "  " for i in (1, 2, 3)) + cell(total.sum(0)))
