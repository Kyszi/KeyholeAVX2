# The documentation

What each page is for, and whether it says how things are now or how they came to be. The numbers of the day are in
[results/now.md](../results/now.md): start there for any measurement, and a page here that disagrees with it is out of
date there. For a number's story, go from now.md to the record it names, and read a long record from its "What holds
today", which says what still stands and which of its sections a later one overtook.

| Page | For | Kind |
|---|---|---|
| [setup.md](setup.md) | Installing, downloading the models, building, the first run, every launcher variable | how things are |
| [app.md](app.md) | The app and the chat window: what each screen and setting does | how things are |
| [linux-app.md](linux-app.md) | The app on Linux: what the PC needs, the release, building from a clone, what differs from Windows | how things are |
| [other-tools.md](other-tools.md) | Other programs on the engine (VS Code, Cline, Continue, Aider, OpenCode, Claude Code): what each needs set, why one conversation at a time, and what a program that starts the engine itself reads | how things are |
| [modes.md](modes.md) | The modes (`qwen`, `qwen-exact`, `qwen4-35b-iq4xs`, ...): what each does to speed and to the output | how things are |
| [architecture.md](architecture.md) | How a token is computed, GPU, CPU and drive, with the file that does each part | how things are |
| [benchmarks.md](benchmarks.md) | The numbers a reader repeats, Qwen4-35B-A3B's first, each with its command and record | how things are |
| [limits.md](limits.md) | What it cannot do, what was never tried, and what is known to be weak | how things are |
| [negative-results.md](negative-results.md) | What was tried and did not pay, with numbers: read it before proposing an idea | record |
| [qwen4exp.md](qwen4exp.md) | Qwen3.8-Flash-Next's architecture as the engine reads it | reference |
| [qwen4-mtp.md](qwen4-mtp.md) | The drafting head: its layer, the checking run, what was measured | reference, long |
| [qwen4-vision.md](qwen4-vision.md) | Pictures: the vision part and how its rows join the text | reference, long |
| [qwen4-35b.md](qwen4-35b.md) | Qwen4-35B-A3B, Flash-Next's architecture smaller: its files, what differs, its chat format, its gate, its 4-bit-experts and uncensored files | reference |
| [custom-models.md](custom-models.md) | Other people's files of the same models (fine-tunes): the n-gram table apart (`--ple`), packings repacked as they load, the drafting head chosen (`--mtp`), `engine inspect` | how things are |
| [quants.md](quants.md) | unsloth's GGUF files of Qwen4-35B-A3B (UD-IQ4_XS, UD-Q4_K_M and _XL, UD-Q5_K_M and _XL, UD-Q6_K_XL), and the files with packings under 4 bits (three more of unsloth's, ISTA-DASLab's GSQ-RCO builds): what they hold, how close and how fast each is, how to run them | how things are |
| [prior-art.md](prior-art.md) | Who had each idea first, with sources | reference, very long: search it |
| [check-links.mjs](check-links.mjs) | `node docs/check-links.mjs`: checks every relative link and anchor of the tracked Markdown files as GitHub reads them; run it after changing a page | tool |

Outside this folder: [README.md](../README.md) (the front page), [AGENTS.md](../AGENTS.md) (where to start working on
it), [CONTRIBUTING.md](../CONTRIBUTING.md) (the rules and the gates), [results/README.md](../results/README.md) (how the
records are written and repeated, and what each holds), [results/archive/](../results/archive/README.md) (the records
of models the engine no longer runs: gpt-oss, Ornith-1.5 and the first OLMoE studies, kept as written;
their scripts are in [lab/archive/](../lab/archive/README.md)).
