"""What a list of tokens costs the drafting head in drafts: the vocabulary's first K tokens and the control tokens
(`KEYHOLE_HEAD_LIST=K`), alone and with every token the context held before (`KEYHOLE_HEAD_SEEN`). Counts only.

    python -I lab/headlist.py cover MODEL.gguf TOKENS.bin[:KINDS.bin] ... [code:LOG]
        Of the tokens a conversation wrote, how many each list lacks. TOKENS.bin and its KINDS.bin are a conversation
        as `lab/qhot_sessions.py tokens` writes it (a u32 a token; a byte a token, 0 one the model read); `code:LOG` is
        the log of `engine run ... engine/fixtures/qwen-code-prompt.bin`, whose prompt and written tokens it takes.
    python -I lab/headlist.py drafts MODEL.gguf TRACE TOKENS.bin | code:LOG
        Of the drafts a run kept, how many each list could not have made. TRACE is the run's `KEYHOLE_TRACE` file, made
        with `KEYHOLE_HEAD_LIST=0`, so that the head drafted from every token: its "D" lines hold each pass's position
        and drafts, and a draft was kept where it is the token the text has there.
    python -I lab/headlist.py kept LOG OUT
        OUT.bin and OUT-kinds.bin: the code prompt and the tokens LOG's run wrote after it, as a conversation that
        `engine run` with `KEYHOLE_READS=@OUT-kinds.bin KEYHOLE_READS_WRITE=1` reads and writes again, the same tokens
        whatever the drafts: two settings of the head are compared on one text that way.

MODEL.gguf is any file of the model: its tokenizer's token types say which tokens are control tokens.
"""

import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from gguf_bytes import header

LISTS = [4096, 8192, 16384, 32768, 65536]
PROMPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "fixtures", "qwen-code-prompt.bin")


def control(model):
    """Whether each token of the vocabulary is a control or user-defined token: in every list."""
    meta, _ = header(model, keep=("tokenizer.ggml.token_type",))
    types = np.asarray(meta["tokenizer.ggml.token_type"])
    return (types == 3) | (types == 4)


def code(log):
    """The code prompt's tokens and the tokens a run's log says it wrote after them."""
    text = open(log, encoding="utf-8", errors="replace").read()
    written = np.array([int(t) for t in re.search(r"^written: \[([0-9, ]+)\]", text, re.M).group(1).split(",")], dtype=np.int64)
    return np.fromfile(PROMPT, dtype=np.uint32).astype(np.int64), written


def conversation(source):
    """A conversation's name, tokens and kinds (0: read; else written)."""
    if source.startswith("code:"):
        prompt, written = code(source[5:])
        return "the code reply", np.concatenate([prompt, written]), np.concatenate([np.zeros(len(prompt), np.uint8), np.full(len(written), 3, np.uint8)])
    path, _, kinds = source.partition(":")
    return os.path.basename(path)[:-4], np.fromfile(path, dtype=np.uint32).astype(np.int64), np.fromfile(kinds or path[:-4] + "-kinds.bin", dtype=np.uint8)


def first_places(ids, vocabulary):
    """Where each token first stands in the conversation (its length where it never does)."""
    first = np.full(vocabulary, len(ids), dtype=np.int64)
    np.minimum.at(first, ids[::-1], np.arange(len(ids))[::-1])
    return first


def cover(model, sources):
    special = control(model)
    for source in sources:
        name, ids, kinds = conversation(source)
        assert len(ids) == len(kinds), f"{name}: {len(ids)} tokens and {len(kinds)} kinds"
        held = first_places(ids, len(special))[ids] < np.arange(len(ids))  # the conversation held the token before this place
        wrote = kinds > 0
        n = int(wrote.sum())
        print(f"{name}: {len(ids)} tokens, {n} written (thinking {int((kinds == 1).sum())}, answers {int((kinds == 2).sum())}, calls {int((kinds == 3).sum())}), {len(np.unique(ids))} distinct")
        for k in LISTS:
            listed = (ids < k) | special[ids]
            lacked, new = wrote & ~listed, wrote & ~listed & ~held
            print(f"  first {k:6d}: {int(lacked.sum()):6d} written tokens outside the list ({100 * lacked.sum() / max(n, 1):5.2f}%); "
                  f"{int(new.sum()):6d} of them not held before ({100 * new.sum() / max(n, 1):5.2f}%); the tokens held would add {len(np.unique(ids[~listed]))} rows")


def drafts(model, trace, source):
    special = control(model)
    ids = np.concatenate(code(source[5:])) if source.startswith("code:") else np.fromfile(source, dtype=np.uint32).astype(np.int64)
    first = first_places(ids, len(special))
    passes = made = 0
    kept = []
    for line in open(trace):
        if not line.startswith("D "):
            continue
        position, *drafted = (int(word) for word in line.split()[1:])
        passes, made = passes + 1, made + len(drafted)
        for j, token in enumerate(drafted):
            place = position + 1 + j
            if place >= len(ids) or ids[place] != token:
                break
            kept.append((place, token))
    places, tokens = np.array([k[0] for k in kept]), np.array([k[1] for k in kept])
    held = first[tokens] < places
    print(f"{passes} passes, {made} drafts made, {len(kept)} kept; {int((~held).sum())} of the kept were of tokens the context had not held")
    for k in LISTS:
        listed = (tokens < k) | special[tokens]
        print(f"  first {k:6d}: {int((~listed).sum()):5d} kept drafts outside the list ({100 * (~listed).mean():5.2f}%); {int((~listed & ~held).sum()):5d} of them not held before ({100 * (~listed & ~held).mean():5.2f}%)")


def kept(log, out):
    prompt, written = code(log)
    np.concatenate([prompt, written]).astype(np.uint32).tofile(out + ".bin")
    np.concatenate([np.zeros(len(prompt), np.uint8), np.full(len(written), 3, np.uint8)]).tofile(out + "-kinds.bin")
    print(f"{out}.bin: {len(prompt)} tokens read, {len(written)} written as a call")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["cover"] and len(args) >= 3:
        cover(args[1], args[2:])
    elif args[:1] == ["drafts"] and len(args) == 4:
        drafts(args[1], args[2], args[3])
    elif args[:1] == ["kept"] and len(args) == 3:
        kept(args[1], args[2])
    else:
        sys.exit(__doc__)
