#!/usr/bin/env python3
"""threadwatch.py PID OUT: every 0.1 s, every thread of PID: name, state, wchan, and kernel stack if readable;
plus the process's amd-evicted-vram. One line per sample, only threads not in a plain futex/poll/sleep wait."""
import os, sys, time
pid, out = sys.argv[1], sys.argv[2]
plain = {"futex_wait", "futex_wait_queue", "futex_do_wait", "do_epoll_wait", "hrtimer_nanosleep", "do_sys_poll", "0"}
t0 = time.time()
with open(out, "w") as f:
    while os.path.exists(f"/proc/{pid}"):
        row = []
        try:
            for tid in os.listdir(f"/proc/{pid}/task"):
                d = f"/proc/{pid}/task/{tid}"
                try:
                    st = open(d + "/stat").read().rsplit(") ", 1)[1].split()[0]
                    wc = open(d + "/wchan").read().strip() or "0"
                    nm = open(d + "/comm").read().strip()
                except OSError:
                    continue
                if st in ("R", "D") or wc not in plain:
                    row.append(f"{tid}/{nm}:{st}:{wc}")
        except OSError:
            break
        ev = ""
        try:
            for fd in os.listdir(f"/proc/{pid}/fdinfo"):
                txt = open(f"/proc/{pid}/fdinfo/{fd}").read()
                if "amd-evicted-vram" in txt:
                    ev = [l for l in txt.splitlines() if l.startswith("amd-evicted-vram")][0].split()[1]
                    break
        except OSError:
            pass
        f.write(f"{time.time() - t0:.2f} ev={ev} | {' '.join(sorted(row))}\n")
        f.flush()
        time.sleep(0.1)
