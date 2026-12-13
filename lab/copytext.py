"""A text for `engine run ... --follow` that copies pieces of its own prompt, as a session's calls copy what they read.

    python -I lab/copytext.py PROMPT.bin OUT.save PIECES LENGTH [SKIP]

A reply that writes one text of one kind (the code reply of docs/benchmarks.md) keeps its experts in VRAM better
than a session does: a session of Claude Code writes calls about many files in turn, each a different text, and its
picks come from RAM more often. This makes a text that changes as a session's does: PIECES pieces of LENGTH tokens,
taken from the prompt at even distances over all of it but its last SKIP tokens (2,000 unless given: a question at
its end), in an order that never puts two neighbours one after the other. Written after that prompt with the head,
the copies from the context (lookup.rs) are kept, so the passes are long, as a call's are.

OUT.save is a run kept without its logits (commands.rs, `Saved`): three u32 (the prompt's length, the tokens to
write, 0), the prompt, the tokens. `run --follow OUT.save` writes them and compares with nothing.
"""
import sys

import numpy as np


def pieces(prompt, count, length, skip):
    """The tokens to write: `count` pieces of `length` from `prompt`, at even distances, far ones in turn."""
    room = len(prompt) - skip - length
    assert room > 0 and count > 0, "the prompt is too short for such pieces"
    starts = [round((i + 0.5) * room / count) for i in range(count)]
    half = (count + 1) // 2
    order = [starts[j] for i in range(half) for j in (i, i + half) if j < count]  # 0, half, 1, half + 1, ...
    return np.concatenate([prompt[s : s + length] for s in order])


def main():
    prompt = np.fromfile(sys.argv[1], dtype="<u4")
    count, length = int(sys.argv[3]), int(sys.argv[4])
    skip = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
    text = pieces(prompt, count, length, skip)
    head = np.array([len(prompt), len(text), 0], dtype="<u4")
    np.concatenate([head, prompt, text]).astype("<u4").tofile(sys.argv[2])
    print(f"{sys.argv[2]}: {len(text)} tokens to write after a prompt of {len(prompt)}, {count} pieces of {length}")


if __name__ == "__main__":
    main()
