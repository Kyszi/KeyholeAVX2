"""The GPU computing a share of a written run's RAM experts, priced on a session's log (results/qwen4-35b.md,
"The GPU's share of a written pass's RAM experts, priced").

A log written with KEYHOLE_TIMES=1 holds, after each request's reply, the hand-off by the positions a run had
and the experts the CPU computed in a layer: for each run length and count of the CPU's experts, the layers a
run, the GPU's experts (us), the CPU's part (us) and its experts (us). This sums those tables over the log,
prints them by run length, and prices the share: per layer after its picks, before, the layer waits for the
larger of the GPU's experts and the CPU's part; with g of the CPU's n experts given to the GPU, the CPU sees the
picks and gives the copy engine g experts (SEE us), the copies take COPIES[g] us (`kbench dmashare`, beside a
kernel reading VRAM), the CPU tells the GPU they are there (RELAY us), and the GPU computes them (EACH us an
expert) after its own VRAM experts, while the CPU computes the other n - g, SLOW times slower for as long as
the copies run. Every layer of a run length where the share is on pays OVER us (the share's dispatch and its
wait); a run length where it saves nothing keeps it off. A count of 6 or more experts is taken as the CPU's
experts' us over 41.9 (the session's fit of an expert). Counts and arithmetic only, one thread; no numpy.

    python -I lab/shareprice.py LOG WRITTEN_SECONDS [COPIES] [SLOW] [OVER]

COPIES: us for 1, 2, ... experts, comma-separated (147,265,373,454,534,614,695,776: `kbench dmashare 40` beside,
5 and 7 between their neighbours); SLOW 1.07; OVER 8. WRITTEN_SECONDS: the session's written time
(`lab/logparts.py`: tokens written over written tok/s).
"""
import re
import sys

LINE = re.compile(r"^\s+(\d+)\+? experts: ([\d.]+) layers a run, ([\d.]+) pairs; up to the picks ([\d.-]+), the GPU's experts ([\d.-]+), the CPU's part ([\d.-]+) \(its experts ([\d.-]+)\), the GPU idle ([\d.-]+)")
RUNS = re.compile(r"^\s+runs of (\d+) \((\d+)\)")
SEE, RELAY, EACH, EXPERT_US = 5.0, 10.0, 5.0, 41.9


def tables(log):
    """(run length, experts) -> [layers, us of the GPU's experts, of the CPU's part, of its experts, of idle], summed over layers."""
    buckets, k, runs = {}, None, 0
    for line in open(log, encoding="utf-8", errors="replace"):
        m = RUNS.match(line)
        if m:
            k, runs = int(m.group(1)), int(m.group(2))
            continue
        m = LINE.match(line)
        if m and k is not None:
            n, per = int(m.group(1)), float(m.group(2))
            gpu, cpu, cx, idle = (float(m.group(i)) for i in (5, 6, 7, 8))
            layers = runs * per
            b = buckets.setdefault((k, n), [0.0] * 5)
            for i, v in enumerate((layers, gpu * layers, cpu * layers, cx * layers, idle * layers)):
                b[i] += v
        elif not line.startswith("      "):
            k = None
    return buckets


def main():
    log, written = sys.argv[1], float(sys.argv[2])
    copies = [0.0] + [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "147,265,373,454,534,614,695,776").split(",")]
    slow = float(sys.argv[4]) if len(sys.argv) > 4 else 1.07
    over = float(sys.argv[5]) if len(sys.argv) > 5 else 8.0
    buckets = tables(log)
    rows, saved_by = {}, {}
    for (k, n), (layers, gpu, cpu, cx, idle) in buckets.items():
        gpu, cpu, cx = gpu / layers, cpu / layers, cx / layers
        nn = n if n < 6 else max(6, round(cx / EXPERT_US))
        r = rows.setdefault(k, [0.0] * 6)
        for i, v in enumerate((layers, layers * nn, layers * cpu, layers * cx, layers * gpu, buckets[(k, n)][4])):
            r[i] += v
        call, each = cpu - cx, (cx / nn if nn else 0.0)
        before = max(gpu, cpu)
        best = before + over
        for g in range(1, min(nn, len(copies) - 1) + 1):
            copy = SEE + copies[g] + RELAY
            cpu_time = call + (nn - g) * each
            cpu_time += min(cpu_time, copy) * (slow - 1.0)  # slower while the copies run
            best = min(best, max(max(gpu, copy) + EACH * g, cpu_time) + over)
        saved_by[k] = saved_by.get(k, 0.0) + layers * (before - best)
    print("run  layers     experts a layer  CPU's part  its experts  GPU's experts  GPU idle (us a layer)")
    total = [0.0] * 6
    for k in sorted(rows):
        r = rows[k]
        print(f"{k:>3} {r[0]:>9.0f} {r[1] / r[0]:>12.2f} {r[2] / r[0]:>14.1f} {r[3] / r[0]:>11.1f} {r[4] / r[0]:>12.1f} {r[5] / r[0]:>12.1f}")
        total = [a + b for a, b in zip(total, r)]
    print(f"all {total[0]:>9.0f} {total[1] / total[0]:>12.2f} {total[2] / total[0]:>14.1f} {total[3] / total[0]:>11.1f} {total[4] / total[0]:>12.1f} {total[5] / total[0]:>12.1f}")
    print(f"the GPU idle in these layers: {total[5] / 1e6:.1f} s of {written:.0f} s written")
    kept = 0.0
    for k in sorted(saved_by):
        s = saved_by[k]
        print(f"  runs of {k}: {s / rows[k][0]:+7.1f} us a layer, {s / 1e6:+6.2f} s{'' if s > 0 else ' (the share off)'}")
        kept += max(s, 0.0)
    print(f"the share: {kept / 1e6:.2f} s of {written:.0f} s written, {100 * kept / 1e6 / written:.1f}% (copies {','.join(f'{c:.0f}' for c in copies[1:])} us; the CPU {slow} times slower while they run; {over} us a layer for the share's dispatch)")


main()
