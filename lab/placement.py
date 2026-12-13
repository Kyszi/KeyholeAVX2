"""Which experts VRAM holds while a reply is written, by the engine's rule and by rules that count an
expert once a pass (results/qwen4-35b.md, "Counting an expert once a pass in the moves' rule").

Reads a recording of `engine run ... --passes OUT.bin` (engine/src/qwen4/foresight.rs `Passes`): every run of
the model while the reply was written, with VRAM's experts as it began and every position's picks, the ones
taken back too; the positions that stayed; and each call of the moves (moves.rs `trade_plan`) with the pairs
it moved. It replays the moves' rule on the recorded picks: tiers.rs `Recent` (a use counts 1 and fades to
half every HALF tokens; f32 as the engine has it), one call a run over the positions that stayed, a position
at a time: its picks counted, then `trades` (in each layer the RAM pick used most lately against the VRAM
expert used least lately, if it leads by more than LEAD; at most MOVES a position, the largest leads first,
MOVED_ROOM a call). Where the moves arrive late (moves.rs `Late`), the one that leaves VRAM leaves at once and
the one that comes is VRAM's from the second run after the call; meanwhile it is not a candidate again, nor
is one that left before the next run begins (its bytes go back into RAM then).

First it checks itself against the recording: the pairs the rule chooses from the engine's own state, call by
call, against the engine's; and VRAM's experts at every run, from the first run's and the engine's moves.
Where the context's keys take a buffer's slots (room.rs `make_room`), 20 experts leave VRAM and the moves on
their way land a run early (`copied`); the replay takes those runs and experts from the recording. Then it
replays each rule from the first run's VRAM on its own, and counts at every run and layer the distinct
experts that VRAM does not hold (the CPU reads each once a run, whatever the positions that picked it: cpu.rs
`experts_many`). The CPU's time is priced at CALL_US a layer with any and EXPERT_US an expert, the GPU's
experts at GPU_LAYER_US a layer and GPU_EXPERT_US a distinct VRAM expert (a real session of Claude Code on
the engine, UD-Q5_K_M: its log's fits); the GPU waits for the larger, a layer at a time.

The rules (`RULES`, and with --more `MORE`): "per pick" is the engine's (each position that picks an expert
adds 1); "w=W" adds 1 for an expert's first pick of a call (a run's positions that stayed) and W for each
further one, so w=0 counts it once a run; "taken back" says what the positions a run took back do: "once",
an expert only they picked counts 1 at the call's end; "counted", each counts as a position that stayed but
for the clock (the tokens written), and moves nothing; "each", each also moves as one that stayed. With
--more, also other halves, leads and moves a position, and placements fixed in hindsight.

    python -I lab/placement.py OUT.bin [OUT.bin ...] [--more]

Counts and arithmetic only, one thread, numpy.
"""

import struct
import sys

import numpy as np

HALF = np.float32(32.0)
LEAD = np.float32(2.0)
CALL_US, EXPERT_US = 22.0, 43.5
GPU_LAYER_US, GPU_EXPERT_US = 31.0, 2.9
NONE = 0xFFFF


def read(path):
    b = open(path, "rb").read()
    assert b[:4] == b"KHPS", f"{path} is not a recording of run --passes"
    version, layers, used, experts, prompt, moves, room, late = struct.unpack_from("<8I", b, 4)
    assert version == 1
    n, at = layers * experts, 36
    scores = np.frombuffer(b, np.float32, n, at).copy()
    at += 4 * n
    events = []
    while at < len(b):
        (tag,) = struct.unpack_from("<I", b, at)
        at += 4
        if tag == 1:
            (missing,) = struct.unpack_from("<I", b, at)
            bits = np.unpackbits(np.frombuffer(b, np.uint8, n // 8, at + 4), bitorder="little").astype(bool)
            events.append(("map", missing, bits))
            at += 4 + n // 8
        elif tag == 2:
            (count,) = struct.unpack_from("<I", b, at)
            picks = np.frombuffer(b, np.uint16, count * layers * used, at + 4).reshape(count, layers, used)
            events.append(("picks", picks))
            at += 4 + 2 * count * layers * used
        elif tag == 3:
            (kept,) = struct.unpack_from("<I", b, at)
            events.append(("kept", kept))
            at += 4
        elif tag == 4:
            positions, pairs = struct.unpack_from("<2I", b, at)
            moved = np.frombuffer(b, np.uint32, 3 * pairs, at + 8).reshape(pairs, 3)
            events.append(("moves", positions, moved))
            at += 8 + 12 * pairs
        else:
            raise ValueError(f"{path}: an event of tag {tag} at byte {at - 4}")
    shape = dict(layers=layers, used=used, experts=experts, prompt=prompt, moves=moves, room=room, late=late)
    return shape, scores, events


class Recent:
    """tiers.rs `Recent`, f32: score as of token `seen`; `of` fades it to now."""

    def __init__(self, scores, half=HALF):
        self.score = scores.copy()
        self.seen = np.zeros(len(scores), np.int64)
        self.now, self.half = 0, np.float32(half)

    def of(self, ids=None):
        if ids is None:
            return self.score * np.exp2(-(self.now - self.seen).astype(np.float32) / self.half)
        return self.score[ids] * np.exp2(-(self.now - self.seen[ids]).astype(np.float32) / self.half)

    def add(self, ids, amounts):
        self.score[ids] = self.of(ids) + amounts
        self.seen[ids] = self.now


def ids_of(position, experts):
    """A position's picks [layers][used] as expert numbers among all layers', none left out."""
    layers = position.shape[0]
    gid = position.astype(np.int64) + (np.arange(layers, dtype=np.int64) * experts)[:, None]
    return gid[position != NONE]


def trades(recent, up, vram, experts, most, lead_by=LEAD):
    """tiers.rs `trades`: up are the RAM candidates; the downs are VRAM's experts of their layers."""
    if most == 0 or len(up) == 0:
        return []
    layers = len(vram) // experts
    scores = recent.of()
    by_layer = scores.reshape(layers, experts)
    up_mask = np.zeros(len(vram), bool)
    up_mask[up] = True
    has = up_mask.reshape(layers, experts).any(1)
    best = np.where(up_mask.reshape(layers, experts), by_layer, -np.inf).argmax(1)  # ties: the lower number
    worst_vals = np.where(vram.reshape(layers, experts), by_layer, np.inf)
    worst = worst_vals.argmin(1)
    out = []
    for layer in np.nonzero(has)[0]:
        if not vram.reshape(layers, experts)[layer].any():
            continue
        a, b = by_layer[layer, best[layer]], by_layer[layer, worst[layer]]
        lead = np.float32(a - b)
        if lead > lead_by:
            out.append((lead, layer * experts + best[layer], layer * experts + worst[layer]))
    out.sort(key=lambda t: (-t[0], t[1]))
    return [(int(u), int(d)) for _, u, d in out[:most]]


class Replay:
    """The moves of one rule over a recording. With `follow`, VRAM, the experts on their way and the ones
    that left are the engine's (the recorded maps and moves), and the rule's choices are only compared."""

    def __init__(self, shape, scores, w=1.0, taken_back=None, follow=False, room=None, half=HALF, lead=LEAD, moves=None):
        self.s, self.w, self.taken_back, self.follow = dict(shape), np.float32(w), taken_back, follow
        if moves is not None:
            self.s["moves"], self.s["room"] = moves, max(shape["room"], moves * 8)
        self.room = room or {}  # run index -> experts that left VRAM for the context's keys as it began
        self.recent, self.lead = Recent(scores, half), np.float32(lead)
        n = shape["layers"] * shape["experts"]
        self.vram = None
        self.coming = np.zeros(n, bool)
        self.left = np.zeros(n, bool)
        self.due = {}  # run index -> experts that arrive as it begins
        self.runs = 0
        self.picks = None
        self.layers_of = []  # per run: (positions, distinct RAM experts [layers], distinct VRAM experts [layers], RAM picks, picks)
        self.kept = []
        self.calls = [0, 0, 0, 0]  # calls, calls whose pairs are the engine's, pairs, pairs the engine's
        self.maps = []  # per run after the first: experts where this replay's VRAM and the engine's differ
        self.moved = 0

    def run_begins(self, recorded):
        # Where the context's keys take a buffer's slots (room.rs `make_room`), every move on its way lands
        # first (`copied`), then the experts in those slots leave: the engine's, where this replay's VRAM
        # holds them, else as many of the layer's least used lately.
        landing = sorted(self.due) if self.runs in self.room and not self.follow else [self.runs]
        for run in landing:
            for up in self.due.pop(run, []):
                self.vram[up], self.coming[up] = True, False
        if self.runs in self.room and not self.follow:
            e, scores = self.s["experts"], self.recent.of()
            for gone in self.room[self.runs]:
                if not self.vram[gone]:
                    layer = np.nonzero(self.vram[gone // e * e:(gone // e + 1) * e])[0] + gone // e * e
                    gone = layer[np.argmin(scores[layer])]
                self.vram[gone] = False
        self.left[:] = False
        if self.vram is None or self.follow:
            if self.vram is not None:
                self.maps.append(int((self.vram != recorded).sum()))
            self.vram = recorded.copy()
        else:
            self.maps.append(int((self.vram != recorded).sum()))
        self.runs += 1

    def run_picked(self, picks):
        self.picks = picks
        e, layers = self.s["experts"], self.s["layers"]
        gid = picks.astype(np.int64) + (np.arange(layers, dtype=np.int64) * e)[None, :, None]
        valid = picks != NONE
        mask = np.zeros(len(self.vram), bool)
        mask[gid[valid]] = True
        ram = (mask & ~self.vram).reshape(layers, e).sum(1)
        vram = (mask & self.vram).reshape(layers, e).sum(1)
        ram_picks = int((~self.vram[gid[valid]]).sum())
        self.layers_of.append((picks.shape[0], ram, vram, ram_picks, int(valid.sum())))

    def call(self, positions, recorded):
        s, e = self.s, self.s["experts"]
        moved, counted, made = 0, np.zeros(len(self.vram), bool), []
        # With taken_back "each", the positions taken back after the ones that stayed, as they are but
        # for the clock, which counts the tokens written.
        more = self.picks.shape[0] if self.taken_back in ("each", "counted") else positions
        for k in range(more):
            ids = ids_of(self.picks[k], e)
            self.recent.now += k < positions
            amounts = np.where(counted[ids], self.w, np.float32(1.0)).astype(np.float32)
            self.recent.add(ids, amounts)
            counted[ids] = True
            if s["moves"] == 0 or (k >= positions and self.taken_back == "counted"):
                continue
            up = ids[~self.vram[ids] & ~self.coming[ids] & ~self.left[ids]]
            pairs = trades(self.recent, up, self.vram, e, min(s["moves"], s["room"] - moved), self.lead)
            if self.follow:
                engine = [(int(u), int(d)) for at, u, d in recorded if at == k]
                self.calls[2] += len(engine)
                self.calls[3] += len(set(pairs) & set(engine))
                made.append(pairs == engine)
                pairs = engine
            for up_id, down in pairs:
                self.vram[down], self.left[down] = False, True
                if s["late"]:
                    self.coming[up_id] = True
                    self.due.setdefault(self.runs + 1, []).append(up_id)
                else:
                    self.vram[up_id] = True
            moved += len(pairs)
        self.moved += moved
        if self.taken_back == "once" and self.picks.shape[0] > positions:
            rest = np.unique(np.concatenate([ids_of(p, e) for p in self.picks[positions:]]))
            rest = rest[~counted[rest]]
            self.recent.add(rest, np.float32(1.0))
        if self.follow:
            self.calls[0] += 1
            self.calls[1] += all(made)

    def apply(self, events):
        for ev in events:
            if ev[0] == "map":
                self.run_begins(ev[2])
            elif ev[0] == "picks":
                self.run_picked(ev[1])
            elif ev[0] == "kept":
                self.kept.append(ev[1])
            else:
                self.call(ev[1], ev[2])
        return self

    def costs(self):
        """Per written token: RAM expert reads, the CPU's experts' us, the GPU's estimated idle us; per run
        and layer: the mean of RAM experts, the share with 6 or more; the share of picks from RAM."""
        tokens = sum(self.kept)
        ram = np.array([r for _, r, _, _, _ in self.layers_of])  # [runs][layers]
        vram = np.array([v for _, _, v, _, _ in self.layers_of])
        cpu = np.where(ram > 0, CALL_US + EXPERT_US * ram, 0.0)
        gpu = GPU_LAYER_US + GPU_EXPERT_US * vram
        idle = np.maximum(cpu - gpu, 0.0)
        picks = sum(p for *_, p in self.layers_of)
        ram_picks = sum(r for *_, r, _ in self.layers_of)
        return dict(tokens=tokens, moves=self.moved / tokens, reads=ram.sum() / tokens, cpu=cpu.sum() / tokens, idle=idle.sum() / tokens,
                    mean=ram.mean(), six=(ram >= 6).mean(), share=ram_picks / picks)

    def by_length(self):
        """Per run length: runs, mean RAM experts a layer, share of layers with 6 or more."""
        out = {}
        for count, ram, *_ in self.layers_of:
            o = out.setdefault(count, [0, 0.0, 0.0])
            o[0] += 1
            o[1] += ram.mean()
            o[2] += (ram >= 6).mean()
        return {c: (r, m / r, x / r) for c, (r, m, x) in sorted(out.items())}


def engine_check(shape, events):
    """The engine's maps against its own moves: from each run's recorded VRAM, the moves since and the
    arrivals due, the next run's. Returns (runs, runs that differ, experts that differ in all, and by run
    the experts that left VRAM unexplained by the moves: the context's keys taking their slots)."""
    vram, due, runs, bad, diff, room = None, {}, 0, 0, 0, {}
    for ev in events:
        if ev[0] == "map":
            if vram is not None:
                for up in due.pop(runs, []):
                    vram[up] = True
                d = int((vram != ev[2]).sum())
                bad, diff = bad + (d > 0), diff + d
                if d:
                    room[runs] = [int(i) for i in np.nonzero(vram & ~ev[2])[0]]
                    due = {}  # those on their way landed at this run (`copied`)
            vram, runs = ev[2].copy(), runs + 1
        elif ev[0] == "moves":
            for _, up, down in ev[2]:
                vram[down] = False
                if shape["late"]:
                    due.setdefault(runs + 1, []).append(int(up))
                else:
                    vram[up] = True
    return runs, bad, diff, room


# name, w, taken_back, half, lead, moves a position: the engine's HALF, LEAD and moves but where named. taken_back:
# None, the positions taken back are not counted (the engine); "once", an expert only they picked counts 1 at the
# call's end; "counted", each of them counts as a position that stayed, but for the clock, and moves nothing;
# "each", each also moves as a position that stayed (its RAM picks are candidates).
RULES = [("per pick (the engine's)", 1.0, None, HALF, LEAD, None), ("w=0.5", 0.5, None, HALF, LEAD, None),
         ("w=0.25", 0.25, None, HALF, LEAD, None), ("once a run (w=0)", 0.0, None, HALF, LEAD, None),
         ("once a run, taken back once", 0.0, "once", HALF, LEAD, None), ("per pick, taken back once", 1.0, "once", HALF, LEAD, None),
         ("per pick, taken back counted", 1.0, "counted", HALF, LEAD, None), ("per pick, taken back each", 1.0, "each", HALF, LEAD, None),
         ("once a run, taken back each", 0.0, "each", HALF, LEAD, None)]
MORE = [("per pick, 16 moves a position", 1.0, None, HALF, LEAD, 16), ("per pick, LEAD 1", 1.0, None, HALF, 1, None),
        ("per pick, HALF 16", 1.0, None, 16, LEAD, None), ("per pick, HALF 64", 1.0, None, 64, LEAD, None),
        ("taken back each, LEAD 1", 1.0, "each", HALF, 1, None), ("taken back each, LEAD 4", 1.0, "each", HALF, 4, None),
        ("taken back each, HALF 16", 1.0, "each", 16, LEAD, None), ("taken back each, HALF 64", 1.0, "each", 64, LEAD, None),
        ("taken back each, 4 moves a position", 1.0, "each", HALF, LEAD, 4)]


def static(shape, events, first, by_runs, kept_only):
    """A placement fixed in hindsight, no moves: in each layer as many experts as VRAM held at the first
    run, the ones picked most over the reply (by_runs: by the runs that picked them). Returns RAM experts a
    written token."""
    layers, e = shape["layers"], shape["experts"]
    count = np.zeros(layers * e)
    runs, kept, picks = [], [], None
    for ev in events:
        if ev[0] == "picks":
            picks = ev[1]
            runs.append(picks)
        elif ev[0] == "kept":
            kept.append(ev[1])
    for picks, k in zip(runs, kept):
        use = picks[:k] if kept_only else picks
        gid = [ids_of(p, e) for p in use]
        if by_runs:
            count[np.unique(np.concatenate(gid))] += 1
        else:
            for g in gid:
                count[g] += 1
    vram = np.zeros(layers * e, bool)
    for l in range(layers):
        k = int(first[l * e:(l + 1) * e].sum())
        top = np.argsort(-count[l * e:(l + 1) * e], kind="stable")[:k]
        vram[l * e + top] = True
    reads = sum(int((~vram[np.unique(np.concatenate([ids_of(p, e) for p in picks]))]).sum()) for picks in runs)
    return reads / sum(kept)


def main():
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    for path in [a for a in sys.argv[1:] if not a.startswith("--")]:
        shape, scores, events = read(path)
        runs = sum(ev[0] == "map" for ev in events)
        checked = sum(ev[1].shape[0] for ev in events if ev[0] == "picks")
        print(f"{path}: {shape}; {runs} runs, {checked} positions checked")
        missing = max(ev[1] for ev in events if ev[0] == "map")
        print(f"  experts neither VRAM nor RAM held as a run began: {missing} at most")
        r, bad, diff, room = engine_check(shape, events)
        print(f"  the engine's maps from its own moves: {r - 1 - bad} of {r - 1} runs as recorded ({diff} experts differ in all); "
              f"the context's keys took {sum(map(len, room.values()))} experts' slots at {len(room)} runs")
        follow = Replay(shape, scores, follow=True).apply(events)
        c = follow.calls
        print(f"  the rule from the engine's own state: {c[1]} of {c[0]} calls choose the engine's pairs; {c[3]} of {c[2]} pairs")
        engine = follow.costs()
        print(f"  the engine's VRAM (recorded): {engine['tokens']} tokens written; RAM experts {engine['reads']:.3f} a token, "
              f"{engine['mean']:.3f} a run's layer, 6+ at {100 * engine['six']:.2f}% of layers; RAM's share of picks "
              f"{100 * engine['share']:.2f}%; the CPU's experts {engine['cpu']:.1f} us a token, the GPU idle {engine['idle']:.1f} us a token")
        base = None
        for name, w, back, half, lead, moves in RULES + (MORE if "--more" in flags else []):
            rep = Replay(shape, scores, w=w, taken_back=back, room=room, half=half, lead=lead, moves=moves).apply(events)
            k = rep.costs()
            base = base or k
            maps = np.array(rep.maps)
            extra = f"; its VRAM against the engine's: {maps.mean():.1f} experts differ a run on average, {maps.max()} at most" if base is k else ""
            print(f"  {name:34s}: {k['moves']:.2f} moves a token; RAM experts {k['reads']:.3f} a token ({100 * (k['reads'] / base['reads'] - 1):+.2f}%), "
                  f"{k['mean']:.3f} a run's layer, 6+ at {100 * k['six']:.2f}%; share of picks {100 * k['share']:.2f}%; "
                  f"CPU {k['cpu']:.1f} us a token ({100 * (k['cpu'] / base['cpu'] - 1):+.2f}%), GPU idle {k['idle']:.1f} "
                  f"({100 * (k['idle'] / base['idle'] - 1):+.2f}%){extra}")
        first = next(ev[2] for ev in events if ev[0] == "map")
        if "--more" in flags:
            got = [static(shape, events, first, r, k) for r in (False, True) for k in (True, False)]
            print(f"  fixed in hindsight, no moves, RAM experts a token: by picks of the positions that stayed {got[0]:.3f}, of all "
                  f"{got[1]:.3f}; by runs that picked them, of the positions that stayed {got[2]:.3f}, of all {got[3]:.3f}")
        lengths = Replay(shape, scores, room=room).apply(events).by_length()
        print("  the engine's rule replayed, by run length: " + "; ".join(f"{c}: {r} runs, {m:.2f} RAM experts a layer, 6+ {100 * x:.1f}%" for c, (r, m, x) in lengths.items()))


if __name__ == "__main__":
    main()
