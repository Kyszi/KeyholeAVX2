# Three agents on one Keyhole: prompt batch and VRAM margin (Linux, RX 9070 XT)

**Status:** measured on 2026-12-17 on the second PC of [linux.md](linux.md) (RX 9070 XT driving 4
monitors, 31 GiB of RAM, Kubuntu, RADV), commit `e22cc09`, word `qwen4-35b-iq4xs` (UD-IQ4_XS, head, vision,
context 32768, `KEYHOLE_PARK=4`). Served as `keyhole.service`; other clients were kept out of every timing
by the gate of `keyhole_agent_matrix.py` (a block with a foreign request in it is run again).

## What holds

`--batch 512` with `KEYHOLE_SPARE_GB=0.8` against the defaults (`--batch 1024`, 1.5 GB spare where a monitor
is on the card), medians of 4 rounds (2 for multi-turn), the baseline the mean of 3 runs:

| 3 agents | baseline | 512 + 0.8 | |
|---|---|---|---|
| combined tok/s, same task | 116.8 | 168.5 | 1.44x |
| combined tok/s, different tasks | 66.7 | 105.2 | 1.58x |
| combined tok/s, 3 turns each | 101.6 | 141.2 | 1.39x |
| wall s, different tasks | 23.04 | 14.59 | -37% |
| first token median / worst s, different tasks | 12.82 / 20.77 | 7.41 / 12.55 | -42% / -40% |
| prompt read tok/s | ~627 | ~1250 | 2.0x |
| prompt reused, same task | 54.6% | 63.7% | |
| VRAM peak of 17.1 GB | 15.75 | 16.42 | |

Every round of 512 + 0.8 beat every baseline round; no reply garbled, 3 of 3 known answers, no restart.
`--batch 512` was not measured with 1.5 GB spare, so the share of each is not known.

Not better: `--batch 2048` (same task 91.5, prompt reuse 33%), `KEYHOLE_CTX=16384` (52.2 on different
tasks: 1.5 GB more in GTT), `KEYHOLE_POOL_PIN=1` (within noise), `KEYHOLE_RAM_GB=12` (same speed, 3.7 GB
less RAM). `KEYHOLE_SPARE_GB=0.5` was a little faster than 0.8 (79.9 on different tasks) with 0.37 GB of
VRAM left for the desktop.

## Records

`linux-3agent-runs.jsonl`: one line per config (settings, engine hash, load lines, metrics, pass). Driver:
`opt.py` beside `keyhole_agent_matrix.py` (outside this repository), config `NAME:K=V,...` through a
runtime drop-in for `keyhole.service`, the extra flags through `KEYHOLE_EXTRA`:

    python3 -I opt.py base 'best:KEYHOLE_SPARE_GB=0.8,KEYHOLE_EXTRA=--batch 512'
