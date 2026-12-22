# Keyhole's app

One window to start the engine, talk to the model and let it work on code in a folder, watch the engine work, and get
the model's files. The model reads, writes and edits files, runs commands and looks things up on the web; the window
shows each step and asks before anything that could do harm. Claude Code can be opened on the same engine from it.

The model, the conversation and your files stay on this PC. What leaves it: a model's files when you ask for a
download (from its repository on Hugging Face), a search's words to the search engine, a page read from a site you
allowed, and, while **Check for updates** is on, one question to GitHub for Keyhole's latest release, and its zip when
you click **Update** ("Updates" below).

## Starting it

- **The release.** Unpack `Keyhole-VERSION-windows-x64.zip` anywhere and double-click `Keyhole.exe` in the folder it
  made. It carries its own Node.js (`runtime\`) and the engine (`bin\`); its window is WebView2, which Windows 11 has.
  Nothing is installed. Git for Windows is needed only for the model's commands and for Claude Code.
- **A clone.** Build the engine ([setup.md](setup.md)) and `Keyhole.exe` once (`cargo build --release --offline
  --manifest-path app/native/Cargo.toml`), then double-click `Keyhole.cmd`, which needs Node.js on the PATH. It starts
  `app\native\target\release\Keyhole.exe`, which finds the clone above it; where that is not built, it opens the same
  app in this PC's Edge or Chrome as an app window.

The window opens at once on the Start page, with no engine running yet. Closing it stops the engine and ends the app.

```
 Keyhole.exe: the window (WebView2)
   └─ the host (app/main.mjs --app --shell, no console)
        ├─ keyhole-engine serve ── its watcher (app/engine/watch.mjs)
        ├─ keyhole-engine watch ── the panels' figures of the engine's process, twice a second (Windows)
        ├─ keyhole-engine job keep ── the model's commands and all they start, in one Windows job
        └─ (on request) a terminal: code.sh with KEYHOLE_SERVED=1 ─ claude

 Keyhole.cmd, in a clone: Keyhole.exe as above where it is built; else the host (app/main.mjs --app --detach,
   no console) ─ the window: this PC's Edge or Chrome, as an app window
```

`Keyhole.exe` (`app/native`, a Tauri 2 program) starts the host with the Node.js beside it, or the one on the PATH in a
clone, and shows the host's page. The host tells it the page's address on its standard output and asks there for
Windows' folder and file dialogs, which the window opens in front of itself (in the Edge window the host opens them
through PowerShell 7). When the window closes, `Keyhole.exe` ends the host's standard input; the host stops the engine
and ends, and `Keyhole.exe` after it, which ends the host if it has not ended 30 s later. While Claude Code's terminal
keeps the engine ("Claude Code", below), the host says so, and `Keyhole.exe` waits for it with no limit until that
terminal is closed. A link in a reply opens in the default browser. `Keyhole.exe` runs once at a time: started again, it
brings its window to the front; started while the first one still stops its engine, it waits for that one to end (up to
40 s); started while the first one waits for Claude Code's terminal, it says so and ends. If the host ends before the
window can show it, the end of `results\cache\app.log` says why.

What the window costs (`results/client.md`, "What the app's window and host take"): 7 processes and 124 MB of private
memory on the Start page, 188 MB while a long reply streams, and no GPU memory; the Edge window was 9 processes, 168 to
170 MB and 227 MB. The host is about 37 MB under either.

## The window

- **The top bar**: the app's places, **Chat**, **Engine** (with the engine's lamp), **Models** and **Settings**, each a
  tab with its sign (in a narrow window the signs alone); what runs (the model, its mode's word, the effort, the
  context), which opens the Engine screen;
  **Open in Claude Code** where Claude Code is installed; a sign when a newer release is out; and the engine's state,
  a lamp and a word (lit for ready, reading, writing and waiting for your answer; a ring while it loads or nothing
  runs; red when it stopped), with the speed while it reads a prompt or writes, and after a reply the speed it was
  written at, so that it shows with the engine's panel folded too. At each end a **fold** for that side's
  bar; each choice is kept, and a fold holds over the chat and every screen alike. A folded bar's signs bring it back over
  the chat or the screen; a click outside it, or Esc, folds it again.
- **The left bar**: Keyhole's mark and name with this copy's version beside it; then **New chat**, a search through
  the conversations' titles, and the conversations by day, each with its hour, its weekday or its date, and its whole
  title in the hover text. Its cross, under the pointer or reached with Tab, deletes it at a second click.
- **The right bar**: the engine's panel and the conversation's files, beside the chat ("The side panel" below); the
  app's screens take its room.
- **The middle**: the conversation, or one of the app's screens over it (Esc goes back to the chat). Over the message
  box a status line says what the turn does now, how long it has run and the tokens it wrote; afterwards it is empty,
  unless the turn was stopped or ended by an error, which it says.

**The message box.** Enter sends, Shift+Enter starts a new line, Esc stops a reply. A picture can be pasted, dropped on
the window or picked with the button, up to 8 a message, while the model sees pictures; each is scaled to at most 1,568
pixels on its longer side and sent as a PNG. `/` at the start opens the list of skills ("Skills" below). The switch
beside it, **Ask first** or **Ask first: off**, is the same as **Allow everything** ("What it may do" below); it starts as
the setting **Asks before commands** says.

**Replies** are drawn from their Markdown as text, never as HTML (`app/web/text.js`): headings, lists, tables, quotes,
and code blocks under a bar with the language's name and **Copy**. Code is coloured by its language. In code, here and
in the preview pane, a character that cannot be seen or that turns the direction of writing is shown as its number, as
in a question (`U+2067`), and turns nothing around it; **Copy** takes the code as it is, those characters included. Under each message
you send, its time; under the last item of a turn, its time, how long the turn took, how many tokens its replies wrote
and how fast (`05:31 · 48.2 s · 7,340 tokens · 180 tok/s`); the whole date is in the hover text. The sign at the end of a
turn's line copies what the model wrote in that turn (its replies' Markdown, not its thinking or its calls); the sign
beside a message's time copies the message.

## The Start page

With no engine running, the Engine screen is the Start page. A notice of a newer release, where there is one, is at its
top ("Updates"); under it, where the app's last run ended without closing (its host ended on a failure, the PC lost
power), a line that says so, with where that run's log is kept (`results/cache/logs/app-DATE.log`), **Open the log**
and **Dismiss**; and a line where the settings' file could not be taken whole, with where it is kept as it was
("Settings").

- **What to start.** **Model** lists the model files on this PC by their published names, under their models' names
  (Qwen4-35B-A3B, Qwen4-35B-A3B-Uncensored, Swift-Qwen4-35B-A3B, Qwen3.8-Flash-Next). Under it: the file's size, what its weights are packed
  in, and the tags **fastest** and **nearest the 8-bit file** ("Defaults from this PC"). Then **Mode**: a switch of the
  modes the file has (a file of one mode shows its name alone), with a line of what the chosen one does
  ([modes.md](modes.md)); a file or mode for experiments is marked so. Then **Experts**: where the file's experts sit on
  this PC, one bar on one scale, in VRAM (hatched: those a full context's keys and values take back from it), in RAM and
  on the drive, their counts under it, and in a word whether a token reads the drive ("Fits this PC: no token reads the
  drive"; "Reads up to N GB from the drive", which exact mode waits for; "Needs N GB more RAM to load"). The figures are
  this load's own line while it loads or runs, else this PC's last start of the file at that context, else the
  reckoning for this PC ("Defaults from this PC"): the Models screen's. While the model loads, the bar fills. Each pair of a file and a
  mode is a word of `chat.sh`'s (`qwen4-35b-q5km` is UD-Q5_K_M, exact). The default is Qwen4-35B-A3B's UD-IQ4_XS,
  exact (`qwen4-35b-iq4xs`), which the list and the Models screen put first; a mode chosen before stays chosen. A mode
  whose file is not on this PC gives way to the first file in the list.
- **What the start lacks**, in a line under the modes: the extras it would go without (the drafting head: replies come
  slower; the vision file: the model does not see pictures) with **Download them**; for Qwen4-35B-A3B's files with 4-
  and 5-bit experts, that the head's 4-bit copy would draft faster, with **Make it** (a few seconds); an earlier
  release of a file it uses, with **Update it**. A start that cannot run (a file made on this PC that is gone, a LoRA
  adapter on a drive that is not plugged in) says why, and **Start** waits.
- **No models detected**, in place of the choices, when no model file the engine can start is here: the folder it
  looked in, and **Go to Models**. Where the folder **Model files** names is not there (its drive not plugged in), the
  card says so instead.
- **Use own model**, under the choices: a GGUF file of Qwen4-35B-A3B or Qwen3.8-Flash-Next that is not in the
  catalog, a fine-tune most often. **Model** (its first part, where it is split), **N-gram table** (the n-gram, engram
  or PLE table, which a fine-tune's file often leaves out: a file of the table alone, unsloth's
  `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`, or the `-00002-of-00002.gguf` part of unsloth's split files),
  **Drafting head** (Default: the first `mtp-*.gguf` beside the model or in the folders beside its folder that fits it,
  else the head inside the model's file; Custom file; Off) and **Vision**, each typed or chosen in Windows' file dialog.
  **Check** asks the engine about the files' headers (`keyhole-engine inspect`, no GPU, a second or two) and shows what
  it said: whether a start would stop and why, the family, where the n-gram table comes from (a missing one with what
  to choose), the tensors repacked in Q8_0 as they load, the head chosen or why each was refused, whether the vision
  file fits. **Save** keeps it by its name (16 at most; the name is the model's id the server gives), **Saved** switches
  between them, **Delete** forgets one. **Start this model** starts the one saved with the effort, context and folder
  chosen above, exact, as `bash chat.sh own` does (`setup.md`, "The launch scripts' switches"); its files are checked
  again first, and a start that would stop says why and does not begin. A check that said a start would stop holds
  the button.
- **Beside the list**: the effort (low, medium, high, xhigh, max), the context, a line of what they give (how long a
  reply may think and be), the **RAM for experts**, **Vision** and the mode's **LoRA adapter** (the Settings screen's
  rows, here as well), a line naming any setting the chosen mode's engine does not take,
  the folder the model works in (typed, or chosen in Windows' folder dialog, with the folders used before), and **All
  settings** with how many are changed. What the effort and the context do is in [modes.md](modes.md), "Effort" and
  "Context". A folder that is too wide for one project is marked so ("Wide folders" below).
- **This PC**: one line of what the app's look found, and a link to every line on the Models screen.

**Start** waits for the rig if another job holds it (the page says who, with **Stop waiting**), checks that the engine's
port is free, and starts the engine as `chat.sh` would (`node app/engine/modes.mjs WORD` prints the command). The chat
opens when the engine answers: about 25 s, or as long as this PC's last load took. If the engine ends by itself, the
Start page says why in its log's own words, with **Open the log**; where the words name a cause the app knows, what to
do comes first (`app/engine/advice.mjs`): out of the GPU's memory, "VRAM for experts" at a figure 1 GB under what the
experts took, a shorter context, or the programs that use the GPU closed; the GPU lost (its driver reset it), a start
again and, if it happens again, the driver updated; a model file, warm-up trace or vision file that is not the
model's or is damaged, **Check** on the Models page; RAM refused, "RAM for experts" lower; no Vulkan GPU found, the
driver (and on Linux the Vulkan loader and the render group). The engine checks every flag of a start, the model
file's settings and tensors, its tokenizer and chat format, the warm-up trace and the vision file before it loads, so a
wrong one is said in a second, not after the load. A start that fails inside the app (the settings' file refused by an
antivirus, a full drive, the engine's log that cannot be opened) says the error's own words there too, frees the rig,
and the app goes on; before, the app's host ended and the page said only that it was gone. A failure that no part of
the app waits for is a line of `app.log`, and the app goes on.

### Defaults from this PC

The app reads this PC's RAM when it opens, its GPU from the engine (`keyhole-engine gpu`: the card the engine opens and
its memory, on Windows as on Linux, for the registry can give no memory for a laptop's card beside its integrated GPU;
the registry's where the engine cannot answer), and the VRAM other programs hold on the card while no engine runs, as
Measure reads it (`app/pc.mjs`; `app/bench.mjs`, `othersNow`). It reckons each file's defaults (`app/fit.mjs`) from
the figures the catalog carries from the records (`app/models/catalog.mjs`: the file's experts, the bytes a slot of
VRAM or RAM takes for one, the experts a 16 GB card held at the load, beside 1.0 GB other programs held there); a file
this PC has started at that context takes its own load's count in place of the records'. Without the GPU's memory, no
file is said to fit or not, the context is 32,768 and the RAM all this PC leaves the engine: a 16 GB card's reckoning in
its place said every file fit an 8 GB laptop, and gave it a context of 131,072, which does not load there. The context and the RAM stay
"auto" until you set them: each start reckons them from its own file, so a start of another file takes that file's
figures, and the Start page shows them for the file chosen there before it is started. A field not set shows the value
it has then, as "auto on this PC: N GB"; the context's list says **Auto: N tokens** and marks the longest exact one.
Versions before 0.1.20 wrote Flash-Next's figures into the settings at the first open, before any file was chosen, and
kept them for every file: where the settings still hold that pair, the app puts both back to auto once. Where the RAM set holds fewer experts than this PC could, the RAM's row says so and offers the figure: on the
Start page for the context chosen there, before it is started. Past 131,072 Qwen4-35B-A3B's old positions' keys and
values take their part of the RAM first (3.69 GB at 262,144, 9.06 at 524,288), and past 262,144 the load reserves some
5 KB of VRAM a position more; the figure counts both. On a PC of 32 GB with a 16 GB card, at 524,288: 21 GB for
UD-IQ4_XS, which then holds every expert; 22 for the IQ4_NL-experts file and 27 for UD-Q5_K_M, more than the 21 this PC
leaves, so a few GB of their experts are read from the drive.

- **RAM to lock**: what holds every expert VRAM will not once the context is full (the experts not in VRAM at the load,
  this PC's own load's count or the records' moved by this card's memory beside a 16 GB one and by what its other
  programs hold beside 1.0 GB, plus those the chosen context's keys and values take the room of, times a slot, and 1 GB
  more), within what Windows and the other programs leave: all but 12 GB of RAM, or all but three
  eighths of a smaller PC's; 8 GB at least, and at most all of the PC's RAM but 4 GB (28 on a 32 GB PC, 60 on a
  64 GB one). On an integrated GPU, whose memory is the PC's RAM and whose size is the engine's own budget of it (not the
  part the BIOS sets aside), where it holds every expert the start locks only what the load needs beside them: two
  layers' experts and 1 GB, and past 131,072 the old positions' keys and values (2 GB for UD-IQ4_XS at 131,072, 11 at
  524,288). That figure was not yet run on such a PC. On a PC of 32 GB with a 16 GB card, at 131,072 or 262,144: 20
  GB for UD-Q5_K_M, 15 for the IQ4_NL-experts file, 14 for UD-IQ4_XS, and 21 for the 8-bit files and Flash-Next (whose
  launch scripts lock 24); at 32,768: 16, 11 and 10. A file **fits** where the RAM locked holds every expert VRAM lacks
  with the context full: the 1 GB more is for the default, where this PC has the room, and no part of the fit. A laptop
  of 16 GB with an 8 GB card leaves 10 GB, and UD-IQ2_XXS's 10,240 experts take 9.5 GB of it: it fits.
- **VRAM**: all the driver gives but 0.6 GB, as the engine takes it by itself.
- **Context**: the longest whose keys and values, full and in 32 bits, fit in 45% of the card (Flash-Next's 52 KB a
  position, Qwen4-35B-A3B's 41 KB), never past 131,072: 131,072 on a 12 or 16 GB card. Qwen4-35B-A3B's also fit what
  the driver's budget leaves beside the model's other parts: those took 4.61 GB with the drafting head (UD-IQ4_XS at
  65,536 on this PC, `KEYHOLE_VRAM_WATCH=1`), the engine keeps 0.5 GB spare, and the budget is reckoned at 88.5% of the
  card (an RTX 3070 Laptop GPU's driver gave 7.60 GB of 8.59, `kbench mem`). So 49,152 on an 8 GB card: there that
  laptop's load at 131,072 ended for want of room, and 49,152 loaded with 1,915 experts in VRAM. The 8-bit files and the
  IQ4_NL-experts file take more beside their experts: on an 8 GB card the load says how long a context fits. 262,144,
  and 524,288 for the exact modes of Qwen4-35B-A3B's files in 4 to 6 bits, are only chosen by hand
  ([modes.md](modes.md), "Context").
- **fastest**: of Qwen4-35B-A3B's files that fit this PC, where two or more do, the one that wrote the same reply fastest
  ([results/quants.md](../results/quants.md), "The CPU's experts of several inputs, and an AVX2 path"). **nearest the
  8-bit file**: of those, the lowest KL from the 8-bit file's output on the code reply. On the PC above at 131,072:
  UD-IQ4_XS, and UD-Q5_K_M (UD-Q5_K_XL and UD-Q6_K_XL, nearer still, read 1 GB from the drive there).

### The Engine screen

With an engine running: its state, **Restart with other choices** (the Start page again, with **Restart with these**)
and **Stop**; four figures (the session's writing and reading speeds, tokens a pass and drafts kept, the share of picks
from VRAM with the share stood in for); the speed of each request, a graph for writing over one for reading the
prompt, and the speeds' table ("The side panel" says what they hold); the engine's facts; its hardware and this PC's
parts; the session by context length (requests, tokens, tok/s, from VRAM, stood in, in bands of 16,384 tokens), these cards
in two columns, or in three where the window has some 1,740 pixels; **Use it
from other programs**, open until folded (on the Start page too, for the engine it will start): the addresses other programs reach the engine on (OpenAI's API and Anthropic's), the
model's id and context, and for VS Code, Cline, Continue, Aider, OpenCode and Claude Code what to set, each ready to copy
([other-tools.md](other-tools.md)); for OpenCode, **Set up OpenCode** writes the provider into OpenCode's own settings,
the file as it was kept beside it, and **Undo** takes it out (`app/opencode.mjs`; no other program's settings are
written); its switch **Other devices on the network**, the same setting as on the Settings screen, which the engine
that runs takes at once, the model and its context kept (an engine of a release before it takes it at its next start,
and the card says so with **Restart now**), and with it on, under it, this PC's addresses other devices are let in at,
each with its adapter's name, and those left closed (a VPN's, a virtual machine's), with why, followed as they change
(`app/engine/lan.mjs`; [other-tools.md](other-tools.md), "Which of this PC's addresses"), and **On another device**, the
address and key for the network's other devices, on the Start page too, before a start, with the word that they work
once the engine runs; and the log's last lines, folded, with **Open the logs** (the folder of
the engine's and the app's logs, the engine's selected). Where settings changed since the start, a line says which, from what to
what, with **Restart now**, which starts the engine again with them, the same model and mode. The Start page's
**Use own model** is folded until opened, unless a model of one's own was saved.
The screens and the side bar are not drawn again while you scroll them or anything in them, hold the mouse down in them
or have text selected there; what is newest is drawn once you let go (`app/web/ui/hold.js`), and a block of code with a
scroll of its own keeps it across the drawings (`app/web/screens/parts.js`).

**Measure this PC** (on the Engine page, folded, where a file of Qwen4-35B-A3B's is here; `app/bench.mjs`): the
README's own measurement of that file on this PC in one click, UD-IQ4_XS first where it is here. Three runs of the
engine's `run`, the file as the app starts it at a context of 32,768 with this PC's settings (its RAM, its folder, its
switches; no LoRA adapter): the code prompt's reply of 3,000 tokens after its 1,354 tokens are read, then 1,200 tokens of
an article read 300 at a time, then a long read: the first 16,384 tokens of the README's long prompt
(`engine/fixtures/qwen-long-16k.bin`), in the engine's own pieces as the app reads a long prompt, which the card's matrix
units take where they are on. A file of one's own (**Use own model**) that is Qwen4-35B-A3B's by its last check is offered
too, by its name and marked so: it runs as a start of it does, and its report says that its numbers do not compare with
the reference PC's or with the table of other PCs ([benchmarks.md](benchmarks.md)), which holds the catalog's files only.
An engine that serves is stopped first (the button says so), and the rig is held, as for a
start. A measurement stopped (its Stop, the window closed, a restart) asks its engine to stop through its stop file, as the
app's own engine is asked, and ends it 3 s later only if it is still there; if the host itself is gone, the engine does
not run on and the rig is freed at once (`app/engine/watch.mjs`). About a minute on the reference PC. While it runs, a line says which run it is and what its engine does, with the
seconds that has taken: loading the model, until its line `loaded in`, then reading the prompt and writing (the engine
says nothing more until the run ends). Its numbers stand beside the reference PC's (release 0.1.24's, the README's:
[benchmarks.md](benchmarks.md), "Other PCs"), with three ways to share the report: **Share on GitHub** opens GitHub's form for a new issue under the benchmark template
with the report filled in, for the person to read and send (the app sends nothing); **Copy the report**, its Markdown;
**Save**, a file `Keyhole-benchmark-DATE.md` in the Downloads folder. The report says the app's version, the file, this
PC's GPU (its memory and driver), CPU, RAM, Windows, the RAM locked for experts, the settings beyond the app's own, and
the kernel shapes the run's load took, as its own line says (this card's own tune and its date, the defaults a tune found
best, the card family's built-in set, the defaults with the reason the load gave, the switches' where they gave every
part, or the defaults where `KEYHOLE_TUNED=0` left the tune file out), so that shared numbers compare; no path and no name
of the person's. From a terminal: `node app/bench.mjs [WORD] [--models DIR]`.

The same two runs also say why this PC is as fast as it is, with nothing added to them: above the numbers, a line with
the **verdict** (the main limit on this PC's writing and, where the numbers back one, one change); folded under them,
**Where the time goes**, which the report carries too:

- each run's token on the CPU's clock, as the engine prints it in every run (`ms per token`): the GPU's work and the
  hand-offs, the CPU's own experts, reads of experts from the drive; and where the experts' picks were served from
  (VRAM, RAM, the drive), with the picks a token read from the drive;
- the drive's rate at the load;
- the GPU's memory: what the engine used of the driver's budget at the load, its experts in VRAM, and the VRAM other
  programs held, read once before the first run by the engine's `watch` (Windows' counters; the kernel's files on Linux);
- the matrix units: on, or off and the load's reason (the load says why wherever they are wanted and not offered);
- the kernels' shapes the card took: reading and writing, the card's own set or as built; the VRAM experts' as the load
  says them.

`KEYHOLE_TIMES`, which says the same on the GPU's own clock, is not set in the measured runs: on the reference PC it cost
the prompt's read 1.6% (eight runs each way) and the pieces' read 2.4% (four each way), the writing nothing measurable
(+0.9%, four each way): the measurement's own `engine run` commands with and without `KEYHOLE_TIMES=1`, in turn, A B B A.

The verdict's rules (`app/bench/verdict.mjs`), on the written reply's split of a token's time on the CPU's clock, in
order:

1. Where the engine's VRAM at the load and the other programs' together pass the card less the 0.5 GB Windows keeps,
   the GPU's memory is overfull (Windows keeps part of it in RAM): close them, or a lower **VRAM for experts, at most**.
2. Where the CPU's experts and the drive's reads take 30% of a token or less, the GPU itself is the limit; no change.
3. Where they take 40% or more, the larger of the two is the limit (the CPU, with the share of picks it computes; or the
   drive, with its picks a token). The one change named is the first that holds: other programs hold 1 GB or more and
   VRAM does not hold every expert (closing them lets about N more experts in, N from the experts a GB of RAM holds at
   that load); **VRAM for experts, at most** leaves 1 GB or more of the budget unused (without it, about N more); the
   drive is the limit and **RAM for experts** was set below this PC's default (at the default, about N more stay in RAM).
   None holds: no change is named.
4. Between 30% and 40%, no part stands out, and the line says the split alone.

The CPU's clock counts the CPU's experts whole, where part of them run while the GPU computes VRAM's; the thresholds
leave room for that: on the reference PC they were 23% of a token on the CPU's clock and the GPU waited for the CPU 10%
of its time on its own clock, and on an RTX 3070 Laptop GPU both said 58%. The test (`app/tests/bench.mjs`) holds the
rules to real runs' lines (`app/tests/bench-runs/`): the reference PC's own (the GPU itself, 88% of the README's figure, by an
older release), an RTX 3090's (the GPU itself, every expert in VRAM, 60%), an RTX 3090's whose load an engine that did
not count other programs' VRAM filled (overfull: 2.25 GB of theirs beside its 23.72), and an RTX 3070 Laptop GPU's (the
CPU computes 26.5% of the picks, 42% of a token, the drive 16% more; no change, as other programs held none of its VRAM).

Each result is kept beside the settings (`benchmarks.json`: the date, the app's version, the file, the GPU and its driver,
the numbers, the verdict's limit; the newest 200), and the card says what the last measurement of the file gave: before
one, `Last measured 18 Dec: writing 274.4 tok/s (Keyhole 0.1.19, driver ...)`; after one, the same with the change of
speed, and the driver's or the app's new version where either changed since, so that an update that moved the speed shows
at once.

**The GPU's resets.** When a GPU stops answering for longer than the display driver's limit (2 s unless the PC sets
another), Windows resets it and the engine, which loses its device, ends. The app reads Windows' own record of that
(`app/resets.mjs`, `wevtutil`, no admin rights): the System log's display-driver event 4101, and Windows Error
Reporting's reports of a `LiveKernelEvent` with code 141 or 117 in the Application log. It looks at each start of the
engine and when an engine ends without being asked to (at once, and again 15 s later), and tells each reset once, with
its time: as a line of the engine's log (`app: Windows reset the GPU at 2026-12-04 22:03:15: a GPU engine stopped
answering (LiveKernelEvent 141)`), on the Start page under the engine's end, and on the Engine screen as "before this
start". On the PC of the records Windows 11 wrote no 4101 for its resets, only the reports.

## Models

Every file the app knows, a tab a model. Over the tabs, a download under way, whatever model is shown: its file, what
came of it, its speed, the time left and the folder it comes into, **Pause** and **Cancel**, and how many wait after it
(a check by its SHA-256 has **Stop**); its model's tab and the top bar's **Models** carry how far it is. Then a line on
this PC as the fit is reckoned for it (its card, what other programs hold of its VRAM, its RAM and what of it the
experts may take, and the context: the last start's, or a file's longest where it takes less), and up to three files picked for it of those that fit: the fastest, the nearest the
8-bit file, and the smallest. Where none of Qwen4-35B-A3B's 4- and 5-bit files fits, the picks are the files that read
the least from the drive: the least, then each nearer the 8-bit file than the one before. A pick shows its file.

The chosen model's files are a table, a row a file: a dot for whether this PC has it (a ring where part of it came),
its name within the model and its tag, its size, its distance from the model's reference (**From 8-bit**: the KL of
its output from the 8-bit file's on a code reply, [results/quants.md](../results/quants.md); for Swift-Qwen4-35B-A3B
**From BF16**, its publisher's own figure, which is another yardstick), the RAM it takes on this PC as a bar and in
words (`14 GB RAM`, or `21 GB RAM + 10 GB drive` where the drive would be read), the bars on one scale for the
model's files, and its state in a word, with
**Download** or **Make** where that is what it waits for. The columns with numbers sort; **Fits this PC** and **On this
PC** narrow the table.

A row's name shows the file in the panel beside the table (over it where the window is too narrow for both, and the
page scrolls to it): its whole name and
tags, its state with everything that can be done to it, where its experts are on this PC (those VRAM holds at a load
and once the context is full, the RAM a start locks, what the drive is read for), and its facts: its size, what a
download would fetch, its distance, its packing, its words and its repository. Over the table are the model's extras
(the drafting head, its 4-bit copy, the vision file), each a button that shows it in the panel, and where a start of
the model would go without one, a line that says what that costs, with **Download them**. What can be done:

- **Download**; queued, its place, **Pause** and **Cancel**; while it comes, its progress, **Pause** and **Cancel**;
  paused or failed, **Resume** or **Retry**, and **Cancel**.
- On this PC: **Check** (each shard read and compared with its SHA-256; one that differs is named, not deleted),
  and **Delete** (a second click confirms; not while the engine runs).

The folder the files go to is beside the title, with **Change folder…** (the setting **Model files**). A download takes
each missing shard from the file's repository at the revision Keyhole pins (`app/models/catalog.mjs`) into `NAME.part`;
**Pause** keeps what came and **Resume** goes on from there; **Cancel** deletes what came of the file. A shard is checked
by its SHA-256 before it takes its name: one that differs is deleted and never used. A shard whose bytes another file
already has here (two files' second parts that are one n-gram table, such as UD-Q4_K_M's and UD-IQ4_XS's, or each of
Swift-Qwen4-35B-A3B's files and unsloth's of the same packing) is a hard link to it, not fetched again, whichever of the two came first;
where the link cannot be made (the other file on another drive), it is fetched. A file not here says in its panel what a
download would fetch ("19 GB: its second part is Qwen4-35B-A3B-UD-IQ4_XS's, already here"). Such a file says so in its panel, "Its
second part (12 GB) is shared with Qwen4-35B-A3B-UD-IQ4_XS: Delete frees 21 GB, and that file keeps it", and so does
**Delete**'s title: the part stays while the other file is here. The folder's total under the title counts it once. One
file downloads at a time; a file asked for meanwhile waits its turn. A download is
refused at once where the drive lacks room for what is still to come of it and of the downloads before it, with 2 GB
to spare. A connection that carries no byte for 60 s, or a server that sends more than a shard has, ends the download
with an error that says so; **Retry** goes on from what came. So does a drive that takes no more of it (full, gone in the
middle, or a FAT32 drive, which takes no file of 4 GB or more): the error names the drive's own code, such as `ENOSPC`,
and what came is kept.

One downloader writes a shard's `NAME.part` at a time, the app or `keyhole-cli pull`: it holds `NAME.part.lock`, which
names its process. The other is refused with that process's id, and its **Cancel** and **Delete** of that file are refused
too, so that the part is neither written twice nor deleted under the one that writes it. A lock whose process has ended,
or that has not been renewed for a minute, is no one's and is taken over.

A models' folder on a drive that is not plugged in stays the setting: the screen says it is not there, and nothing is
downloaded, made or started in its place until it is back or another folder is chosen. Before, the setting went back to
`models` in Keyhole's folder, and the next downloads, tens of GB, went to that drive.

**An earlier release.** A file may have a newer release at the same name and size (Qwen4-35B-A3B's drafting head:
unsloth's of 2026-12-07). The app reads such a file once, while no engine runs, to learn which release it is, and keeps
what it read in `sums.json` by the file's path, size and time of writing. An earlier release is marked so, with
**Update**: the newer one comes as any download does and takes the file's name once checked (it begins only while no
engine runs; **Cancel** keeps the earlier one). A file made on this PC from it (the head's 4-bit copy) is made again
after.

**Made on this PC.** Qwen4-35B-A3B's IQ4_NL-experts files (the stock model's and the uncensored copy's) and the head's
4-bit copy are not downloaded: **Make** has the engine make one (`keyhole-engine make`) from its source, once that is
here and while no engine runs, holding the rig as a start does. The engine writes the same file, byte for byte, as
llama.cpp's `llama-quantize` (b12977) made ([qwen4-35b.md](qwen4-35b.md), sections 9 and 10;
[results/made-files.md](../results/made-files.md)), and the app checks it by its SHA-256 before it takes its name. The
4-bit-experts file's second part is the 8-bit file's own, linked to it. While it is made, its panel shows the engine's
progress and **Stop** (nothing of it is kept). The files with 4- and 5-bit experts use the head's 4-bit copy in place of
the 8-bit head where it is here (a draft step of 1.0 to 1.2 ms for 1.7, and 385 experts more in VRAM; the text is the
same).

A model whose starts would go without its drafting head or its vision file says so over its files, with **Download
them**. The uncensored copy's starts, the GSQ-RCO builds' and Swift-Qwen4-35B-A3B's use the stock model's head and vision
file; theirs say whether those are here, by that model's name.

**Swift-Qwen4-35B-A3B** is ukisai's fine-tune of Qwen4-35B-A3B. Its tab offers the stock model's files but the
IQ4_NL-experts file made on this PC: IQ4_XS, Q8_0, Q5_K_M, Q4_K_M, Q4_K_XL, Q5_K_XL and Q6_K_XL, each unsloth's recipe of
that packing, and each started exact as unsloth's file of the packing is (`qwen4-35b-swift` as `qwen4-35b-iq4xs`,
`qwen4-35b-swift-exact` as `qwen4-35b-exact`, `qwen4-35b-swift-q5km` as `qwen4-35b-q5km`, and so on). Its tab gives its
publisher's own figures against the stock model, marked as theirs, and its table each file's distance as the
publisher's card has it (the mean KL from the BF16 parent, by llama.cpp on WikiText-2: [results/swift.md](../results/swift.md)),
which is not the distance from an 8-bit file that the stock model's table gives; what was measured here is in
[qwen4-35b.md](qwen4-35b.md), section 11. The default stays UD-IQ4_XS.

Under the models, **This PC**: every line of the app's look (`app/checks.mjs`: Node.js, Git for Windows, the engine,
RAM beside what the next start locks for experts (the setting, or this PC's figure for the chosen file), the GPU the
engine finds through Vulkan and its memory for the engine (`keyhole-engine gpu`), whether the CPU has AVX-512 or AVX2,
what other programs hold of the GPU's memory (`keyhole-engine watch --users`, Windows' counters by their English names,
so on a Windows in any language), the GPU's timeouts, the rig, the engine's port, Claude Code, Poppler, PowerShell 7,
the model files and the rate the drive last read one at; on Linux also the GPU's render node and whether this user may
open it, the RAM it may lock (`RLIMIT_MEMLOCK`) and the Vulkan loader), each fine, not fine with what to do, or needed
only for some uses.

### Tune for this card

Which shape of a kernel is fastest differs by card and driver ([setup.md](setup.md#tune-for-this-card)): the engine
builds in its sets for the card families it knows, and a tune finds a card's own. The Start page has one small line under
the file chosen, for every card a tune covers: the link **Tune for this card**, which opens Settings at the card **This
card**, and the card's state for the file: tuned on a date; checked, the defaults best here; built-in shapes for this
card's family (a tune may still find faster ones for a card of the family); and, marked where a tune can matter, not
tuned yet, or unverified since the driver changed. No window pops up, and a tune starts from the card only. Settings has
the row **Tune this card**, under **This card**, for every card and the start chosen: its state in one line (built-in shapes for this card's family; tuned on a date with a driver, and the
writing's and the reading's gain; checked on a date, the defaults best here; unverified since the driver changed; not
tuned), and **Tune**, **Re-check** (the verdict alone on the saved tune, offered for a tune that runs or one left
unverified) and **Forget** (asked on the line first: the defaults run from the engine's next start). While another file's
tune is under way, the row says so and its buttons wait.

What the state is comes from the engine alone: the running engine's own word (`tune` in `/v1/models`) where it runs the
file, else `engine inspect` of each of Qwen4-35B-A3B's files here, which reads the tune file as a load does and opens no
GPU; it is looked at again after a tune, a Forget, a download or a make, a change of the switches, and **look again**.
Where neither says, nothing is shown.

A tune (`app/tune.mjs`) is the engine's `tune` of the file with its drafting head, warm-up and switches as "Measure this
PC" runs it (a context of 32,768, no LoRA adapter). It is refused at once, before anything is stopped, while another job
holds the rig (its line is said) and on a laptop's battery. An engine that serves is stopped first (the click asks it;
where a reply is being written, the line asks first whether to stop it), the rig is held, and one line says how far it is,
as the engine counts it ("Searching: kernel 40 of 106", then "Deciding: token 6,612 of 14,070", a total that may grow),
written in place, so that a field being typed in elsewhere on the screen keeps its text; **Stop** changes nothing. Then
the verdict: a head by its state (Tuned, Checked, Nothing written, Forgotten) and the engine's own sentence, and **Share on GitHub**: GitHub's form for a new issue
under the "Tune result" template, filled in, for the person to read and send, or **Copy** its Markdown. The report holds
the card's name, maker and device by their PCI numbers, its driver, the system, Keyhole's version, the file and its
packings, the verdict of each part (its gain, noise and runs, decided or not, kept or not) and the rounds the session went
on for, the shapes kept, the search's time and
kernels, the bits' check, and the engine's lines of the start and the verdict; no path and no name. Each one helps
choose the shapes a release builds in for that card and driver; every text of the engine's in it has each absolute path
put as "[a path]", and the user's name only where it is a folder's name. A laptop on its battery is told to plug in first
(where the app can read the power state; on Linux the batteries of devices, a wireless mouse's, do not count, and a charger
on USB-C does). An engine that ran before the tune is started again after it with the file, mode, folder and model of
one's own it ran, and the effort and context the settings say then; that start is the one the settings keep. From a terminal: `keyhole-cli tune` ([other-tools.md](other-tools.md#a-program-that-starts-the-engine-itself)).

## Settings

Every setting the app keeps, a card a group, the groups most used first: the MCP servers' card, then Chat, Memory, Files
and port, Replies, Window, Updates and This card (Tune this card, above). The groups few change (Exact mode, Making room, Never waiting, Further switches)
are folded under **Advanced**, which is open while one of their settings is changed. The cards stand in two columns
where the screen is wide (the window's first size with the engine's panel folded), in one otherwise. Each line has the
setting's name, its control (the fields end at one edge, their units after them, numbers to the right), and the first
sentence of what it does; **more** (a click, or Enter or Space on it) shows the rest: the flags, the numbers, the
default and the range. A setting that waits for the engine's next start has the tag **next start** beside its name. A
changed setting has a thin mark in the accent at its left, and beside its name its default and **reset**. The settings
the chosen start's engine does not take fold under "N settings for other modes" at the end. **Find a setting**, the
filter on top (`/` or Ctrl+F), shows the settings whose name or words hold every word typed, the words marked, under
Advanced too (which opens while it holds one); Enter goes to the first, Esc empties it.

The start's file, mode, effort, context and folder are chosen on the Start page and kept here too, and so are the models
of one's own ("Use own model" above) and the one chosen. The rest, with the
default and the range that `app/settings.mjs` checks:

| Setting | Default | Range | What it does |
|---|---|---|---|
| Asks before commands | yes | yes or no | whether the model asks first when the app opens |
| MCP servers | none switched on | the app's own list, Claude Code's servers for the folder and its own | a card of its own over the groups: "MCP servers" below |
| RAM for experts | this PC's figure | 8 GB to all of the PC's RAM but 4 (28 on a 32 GB PC) | the RAM the engine locks for experts (`KEYHOLE_RAM_GB`; the scripts' own is 24) |
| VRAM for experts, at most | all the driver gives | 1 to 16 GB, steps of 0.5 | a cap on the VRAM the experts take (`--vram-gb`) |
| Room left on the GPU for other programs | 0.6 GB | 0.5 to 4 GB, steps of 0.1 | the GPU memory left free at a start (`KEYHOLE_SPARE_GB`; [modes.md](modes.md)) |
| Stale steps leave from | 0 (off) | 0 to 262,144 tokens, steps of 1,024 | where the engine holds a session's older steps in a short form (`KEYHOLE_SHED`) |
| Steps left whole | 2 (4 from a context of 131,072) | 1 to 16 | how many of the last steps a shed leaves whole at most (`KEYHOLE_SHED_WHOLE`) |
| Thinking cap | half of a reply's room | 0 (none) to 32,768 tokens, steps of 256 | a cap on a reply's thinking at every effort (`KEYHOLE_THINK`) |
| Drafting head (exact modes; the never-waiting modes have a switch of their own) | on | on or off | the model's own head drafts tokens for the model to check (`KEYHOLE_HEAD`) |
| Drafts a pass (exact modes) | 3 | 1 to 8 | what the head proposes a pass (`--draft`) |
| Vision | on | on or off | the vision file, read when the first picture comes (`KEYHOLE_VISION`) |
| Let the model open the preview | on | on or off | whether the model is offered its tool Show |
| Let the model pick skills | off | on or off | whether the model is told every skill and offered its tool Skill |
| Missing experts waited for (never waiting) | 1 | 0 to 10 | `--wait-heaviest` |
| Least weight waited for (never waiting) | 0 | 0 to 1, steps of 0.01 | `--wait-share` |
| The engine's port | 8080 | 1024 to 65535 | where the engine answers, on 127.0.0.1 (`KEYHOLE_PORT`) |
| Other devices on the network | off | on or off | whether the programs of the network's other devices may use the model too, with a key the Engine screen shows, on this PC's addresses in a home or office network as they change, not a VPN's or a virtual machine's; its switch is also on the Engine screen, under **Use it from other programs** (`KEYHOLE_LAN_KEY`, `KEYHOLE_LAN_AT`; [other-tools.md](other-tools.md), "From another device on the network") |
| Model files | `models` beside the scripts | a folder | the folder that holds the model folders (`KEYHOLE_MODELS`) |
| LoRA adapter (Flash-Next), and one for Qwen4-35B-A3B | none | a GGUF file | merged into the weights at the load (`KEYHOLE_LORA`); each model has its own |
| Further switches | none | `KEYHOLE_KV16`, `KEYHOLE_KVRAM`, `KEYHOLE_HEAD_ROOM`, `KEYHOLE_HEAD_SEEN`, `KEYHOLE_KQ_SHAPE`, `KEYHOLE_WRITTEN`, `KEYHOLE_SHED_PIN`, `KEYHOLE_PARK`, `KEYHOLE_SAMPLING`, `KEYHOLE_SSD_LOG` | variables of the engine's process with no control of their own ([setup.md](setup.md)) |
| Look | dark | dark, light, or the system's | |
| Check for updates | on | on or off | "Updates" below |

A change is kept at once and checked by its rule; one the rule refuses is said under its row. The file is written under
another name, flushed to the drive, and then renamed, so that a power cut leaves the settings as they were or as they
are, never half written. A folder or a file a setting names that is not there when the app opens (a drive not plugged in:
the working folder, **Model files**, a LoRA adapter) is kept as it was, marked **not there**; a start that needs it says
so, and it is used again once it is back. A settings file that cannot be read or is damaged gives every default; one
written by a later version of Keyhole gives the settings this version knows; a value this version does not take (a port
written as text) gives that setting's default. In each case the file as it was is kept beside it, as `settings.json.bad`
(`settings.json.v3` for a later version's form 3), before anything is written over it, and the Start page says so. A row's **reset** puts
that setting back to its default; **N changed · reset**, in the screen's head, puts every setting back at a second click. The look, the questions and the check for updates change at
once; Show, skills and the MCP servers at the next message (a server switched on starts at once, and one switched off
ends at once); the rest at the engine's next start.

## A conversation

The model works in the folder chosen on the Start page (at the first start, `Documents\Keyhole`, made then). Choosing
another folder at a start forgets what the session allowed and begins a new conversation; the old one is kept. The
system text the model gets names the folder, the day and how to work there (`app/host/folder.mjs`).

A conversation is written at each step of a turn. A write that fails (a full drive, the file held by an antivirus or a
backup program) is a note in the conversation, once until a write succeeds again: the conversation stays whole while
the app is open and is written at its next change, and the turn goes on and ends as it would. A conversation's file
that is not in the form the app writes (damaged, or edited by hand) is not opened; the app says so and leaves the file
as it is.

### What the model can do

| Tool | What it does | Limits |
|---|---|---|
| Read | a file's text with line numbers; a picture (png, jpg, gif, bmp); a PDF's pages as pictures | 400 lines or 16,000 characters a call at the least, up to five times that ("How much a call gives" below), a line cut at 2,000; no text file over 32 MB; a picture up to 8 MB; 4 PDF pages a call, only where Poppler's `pdftoppm` is on the PATH ([setup.md](setup.md)); pictures and PDFs only where the model sees pictures; only a file that is one: not a FIFO, a named pipe or a device, whose read would wait until something wrote to it |
| Write | creates a file, appends to one, or replaces one | inside the working folder only; a create never overwrites a file from before that the model has not read: it is asked to confirm (a file this session wrote, one made since the conversation's first message, such as a scaffold's, and one the model has read in the conversation are written anew); a replace of such a file from before by less than half of it asks the model again; the content of a refused call is kept for a file of its name in the same conversation, and goes to no other; nothing is appended to a file that is not UTF-8; a replace is written as Edit writes |
| Edit | replaces a text in a file by another | the old text must be in the file exactly once, unless it says "all"; a file that is not UTF-8 (Windows-1252, UTF-16) is left as it is, and the model is told to ask you, since an edit would turn every character of it that is not ASCII into `�`; the file is written whole beside it and renamed over it, so a program reading it never gets half of it (in place, as before, while another program holds it open on Windows, or where it has other hard links) |
| Bash | runs a command in Git's bash, in the working folder | 120 s unless it asks for more (600 at most); its output's first 2,000 and last 6,000 characters; what it leaves running ends with the app; a program named without its path, also in a line cmd runs (npm's scripts), is looked for on the PATH alone, never in the working folder first; on Windows its result also says what began or stopped listening on a port, with the program, and its command line where that names a file of the working folder; a command that fails is told the folder it ran in, since each one starts in the working folder; with `background`, it runs on ("Background commands" below) |
| Stop | ends a background command by its job's number, with all it started | this conversation's jobs |
| Glob, Grep | lists files by a pattern; finds lines by a regular expression, with up to 10 lines around each where the model asks for them | 200 files; 100 matches, 400 lines with those around them; a pattern of Glob of 256 characters at most; a search stops after 30 s; `.git`, `node_modules`, `target`, `__pycache__` and `.venv` are passed over |
| WebSearch | a search's first 8 results (DuckDuckGo's HTML page) | may be refused by the search engine |
| WebFetch | a web page as text | 6,000 characters a call at the least, up to five times that; http and https only |
| Show | puts a file of the folder in the preview pane: as it is, its text, or its changes; or a page of a server on this PC, by its address (`http://localhost:PORT/...`), in the server's own tab | a file inside the working folder, never asked; a page of the folder's own server unasked, of another server on this PC asked about by its port, as for Look; nothing at a port where nothing answers, and no port of the app's own; once a reply; offered while **Let the model open the preview** is on; of a page the model is told what you will see wrong: files named from its site's root, which the preview shows it without, and what went wrong as the page loaded ("What the model sees of a page" below) |
| Look | a page as pictures the model reads, with what went wrong as it loaded: a page of the folder (`.html`, `.svg`; a picture file is given as Read gives it), or of a server on this PC | 1,280 by 800 pixels (desktop), 768 by 1,024 (tablet) or 390 by 844 (phone); from the page's top or from an element (a CSS selector), 1 to 4 screens a call; it loads the page and looks, and clicks and types nothing; offered where the model sees pictures and this PC has Edge or Chrome |
| Ask | asks you a question with 2 to 6 options (or several to pick, where it says so), shown under its row; your choice, or your own words, is its result | **Skip** answers nothing, and the model goes on without (Esc stops the turn); never a permission: "Asks nothing" does not skip it |
| Skill | loads a skill by its name | offered while **Let the model pick skills** is on |
| an MCP server's | the tools of the servers switched on, or for those that do not fit the context's room three that find, describe and call them across servers | its text, 16,000 characters a call, and its pictures where the model sees them ("MCP servers" below) |

Three replies in a row cut by their length limit inside a call end the turn, with a word to ask for smaller steps.

A reply's calls run in their order. Calls that only read (Read, Glob, Grep, WebSearch, WebFetch), stand side by side
and are not asked about run together, so three pages fetched in one reply take as long as the slowest one; a call
that writes, runs a command or is asked about starts when the calls before it have ended.

**How much a call gives.** Read's and WebFetch's sizes above are for an engine that reads a tool's result at about 100
tokens a second into a context of 32,768 tokens. A call gives more as the context is longer than that and as the
engine reads faster than 250 tokens a second, whichever says less: at most five times, in halves
(`app/tools/sizes.mjs`). The speed is this session's own, from the engine's log: all the tokens its requests read over
the seconds they took, so a session's first call gives the base. With a context of 262,144 tokens and an engine that
reads 1,200 tokens a second, a Read gives 1,800 lines or 72,000 characters and a WebFetch 27,000 characters; with
Flash-Next reading 110 a second, the base. In one recorded session at the base sizes the model read the first 6,000
characters of each of five pages of 24,000 to 99,000 and went on without the rest
([results/client.md](../results/client.md), "The app's tools in a session that built a site"). The tools' descriptions name no
size, so they are the same text in every request; a result that is cut says where the next part begins.

### Background commands

A command the model gives `background` (a server, a long build) is asked for as every command is, then runs on while
the model goes on (`app/host/jobs.mjs`). The call answers at once with the job's number and the file its output goes
to, `%LOCALAPPDATA%\Keyhole\jobs\ID\N.log` (`ID` the conversation's), which the model reads with Read without being
asked. The file stops growing at 10 MB. At most 4 jobs run at once; a fifth is refused before you are asked.

The command's row shows the job: its last lines, where its output goes and **Stop job N** while it runs; then `exit X ·
S s`, or that it was stopped. A turn's end does not end a job; the app's end does. When a job ends, the model is told in
one line, `Background job N (COMMAND) ended: exit X after S s; output: PATH`, with its last 3 lines of output: with the
next tool result while it works, else with your next message. No turn starts by itself.

### What it may do, what it asks, what it never does

| The model wants to | By default |
|---|---|
| read, list or search inside the working folder | it does, without asking |
| read outside the working folder, or through a link that leads out of it | you are asked, with the file's whole path and where a link on the way leads (except the output of this conversation's background commands) |
| create or change a file inside the working folder | you are asked once in a session, with the folder named |
| write outside the working folder, through a link out of it, or into `.git` or `.claude` (by any of their names, such as Windows' short name `GIT~1`) | never, whatever you allowed |
| run a command | you are asked, every time, with the command shown |
| end programs by a name that is the app's own (`taskkill /IM node.exe`, `Stop-Process -Name node`, `pkill node`: Keyhole's host is a node.exe) | never, whatever you allowed: the model is told to end its server by its process id, or to start it with `background` and end it with Stop. Read from the command's usual forms: a net, not a wall |
| call a tool of an MCP server | you are asked, every time, with the server, the tool and its arguments shown, unless you allowed that tool in this chat or always |
| find tools of the MCP servers, or read one's description | it does: nothing is called |
| load a skill, ask you a question, show a file in the preview pane | it does (a skill's scripts run as commands, which are asked) |
| look at a page of the working folder, or of the folder's own server (its command line names the folder, or you started it from the pane) | it does |
| look at a page of another server on this PC | you are asked, by its port (`localhost:8000`) |
| look at a page of the web, or at a port of the app's own | never (WebFetch reads the web, site by site) |
| search the web | it does |
| read a web page | you are asked, site by site |
| send to a site from a page in the preview pane (one it wrote and shows, or a reply's code block) | never while the pane's **Network** is off, as it is at each start (what still leaves is under **Preview**, below); once you turn it on, for the session, a page loads from and sends to any site without asking, the folder's files it read included |
| reach this PC or its network through the web tools (`localhost`, `127.0.0.1`, `192.168...`, a name that leads there, the host's, the preview's and the engine's own ports) | never |

**A question** shows its subject whole and exactly as it will be done: the command in a monospaced box, with any
character that cannot be seen (a control character, a mark that turns the direction of writing, a space of no width, a
tag character) or that looks blank but does not collapse as a space does (a no-break space and its kin) shown as its
number, such as `U+202E`, since such a character can make a command read as another or push its end out of sight. A
subject taller than its box as drawn must be shown to its end (**Show all**) before a button that allows it works;
shown, all of it stands in the conversation, with no scroll of its own. A site's question names the site as the address
is read, which is what an answer allows: `https://github.com@x.example/` asks "Read from x.example?", and a name in
another script stands in its ASCII form (`xn--...`). No button has the focus, no key in the
message box allows anything (Esc stops the reply and with it denies the question), and the buttons are dead for the
first half second, so that a click on its way elsewhere answers nothing. The answers:

- **Once** (Run once, Read once, Only this file): this call; the next is asked again.
- **For the session**, until the window closes or another folder is chosen: for a command, this exact text (it is the
  text that is allowed, not what it runs: allow `npm test`, and the model can change the test script and run it again
  unasked); for a tool of an MCP server, the same tool with the same text of arguments; for a site, every page of it
  (`example.com` is not `www.example.com`; a redirect to another site is not followed, and is asked as a new site); for
  a server on this PC that Look is asked about, every page at that port; for
  reading outside, that folder, which the button names whole; for writing, every file in the working folder. Reading
  outside has no answer for the session where that folder, or the one a link on the way leads to, is too wide (as for
  "Wide folders" below: your home folder, a drive, Windows', where programs keep their settings): one click meant for
  `~/.gitconfig` would let the model read all of the home folder, `~/.ssh` with it. The question says why.
- **In this chat**, for a tool of an MCP server: that tool, with any arguments, for the rest of this conversation. No
  other tool of its server: one reached through `call_tool` is allowed by its own name. Kept nowhere.
- **Always**, for a tool of an MCP server: that tool in every conversation, kept in the settings, until **ask again** on
  its server's row in Settings, **MCP servers**.
- **Allow everything** (a second click confirms): no more questions this session. A command can then do whatever you
  can do on this PC, also outside the working folder; the file tools still never write outside it.
- **Deny**: the call is not made, and the model is told that you did not allow it.

**Why a web page is asked about.** A page is text someone else wrote, and it can hold sentences written to steer the
model. What the web tools return is marked for the model as data, never instructions, but a mark is not a wall: the
address of a fetch can carry anything the model has read to any site, so each new site is yours to allow. A search is
not asked about: its words go to DuckDuckGo alone, but they too are the model's to choose. The web tools refuse this PC
and its network by the address a name leads to when they look; a name that changes where it leads between that look
and the request would get through, a known limit (`app/tools/web.mjs`).

**Wide folders.** If the working folder is your home folder, holds it, is a whole drive, belongs to Windows or to
installed programs, holds Keyhole itself, or is where programs keep their settings (`%APPDATA%`, `%LOCALAPPDATA%` and
Keyhole's own folder there, or a folder that holds them; `~/.config` and `~/.local/share` on Linux), a file there can be
something that runs later (by Windows, a shell, or Keyhole's launchers) or a setting a program obeys at its next start
(Keyhole's `settings.json` says whether you are asked). There every read and every write is asked, one at a time, with
no answer for the session, and the Start page says why. The folder of temporary files inside `%LOCALAPPDATA%` is not
wide.

**Undo.** Before every write and edit the host keeps the file as it was, and after it the file as it became (texts up
to 1 MB). The call's row has **Undo**: it puts the file back if the file is still as that call left it; a file changed
since is left alone (undo the later change first, or use **Undo this edit** in the preview pane's Changes, which asks
and undoes the later changes with it). The model is told of an undo with your next message. A command's effects cannot
be undone.

### The context

The context is chosen on the Start page; what each size costs, and what changes past 131,072, is in
[modes.md](modes.md), "Context". A reply may be a quarter of the context; at the effort xhigh at least 16,384 tokens and
at max 32,768; never more than half of the context. The engine closes its thinking at half of that room unless the
setting **Thinking cap** says otherwise ([modes.md](modes.md), "Effort"). Every request also carries the system text,
about 1,440 characters, and the tools' definitions, about 3,980 characters as JSON with the default settings
(`app/host/folder.mjs`, `app/tools/index.mjs`); the MCP servers add their own. The meter in the side panel shows how full
the context is.

**Making room.** When a reply would have too little room left, the host asks the model for a summary of the older
part, keeps the last turns word for word (up to an eighth of the context, 8,192 tokens at most), and goes on with the
summary in place of the older part (`app/host/turn.mjs`, `compact`). The summary may be an eighth of the context, 4,096
tokens at most (twice that with its thinking where the context has room), and that room is kept free from the start.
The request is the whole conversation with the ask after it, at the conversation's own effort, so the engine reads only
the ask. Where the model writes no summary all the same, your own messages of the part replaced stand in for it, word
for word, the first and the latest. The page keeps showing the whole conversation; the model knows the older part by
its summary only, so details of it can be lost. At nine tenths of the size at which that comes (about 228,000 tokens
at 262,144), a note says so once, for you alone: a new conversation begun then with a short account of where the work
stands keeps what a summary would not.

It takes time: the summary is written at the model's speed and the shortened conversation is read again. Meanwhile a
note in the conversation says "Making room", with about how long each part takes, and the summary shows as it is
written; afterwards the note is one line, how many tokens became how many in how long. Stopping it leaves the context
as full as it was. In one run planned for 4,096 tokens, 3,523 tokens became 2,698 in 26 s, 13 to summarise and 13 to
read again (`results/client.md`, "The chat window on the engine"); at 262,144, 254,368 tokens held, the summary of 2,647
tokens with its thinking was written in 18.7 s. What compaction costs in Claude Code is in [limits.md](limits.md).

An engine started with a mark in **Stale steps leave from** (off by default) makes room sooner by itself: past the mark
it holds the conversation's older steps in a short form and reads again what follows them, leaving the newest steps
whole (as many as **Steps left whole** says, and only as many as leave 4,096 tokens or fewer out). The host shows a
"Making room" note while the engine reads again, then one folded line; the summary above stays the last resort.

## Skills

A skill is a folder of instructions for a kind of task, with a `SKILL.md`, as Claude Code reads them: the skills of the
Claude Code plugins its settings enable, yours in `~/.claude/skills`, and the working folder's in `.claude/skills`, each
taking the place of one of the same name before it (`app/host/skills.mjs`). A skill installed for Claude Code is one
here too. A skill of the working folder that is a link to a file outside its `.claude/skills` (its folder, its
`SKILL.md`, or `.claude/skills` itself) is passed over: the model loads a skill without asking, and a Read of that file
would be asked. Your own skills and your plugins' may be links.

- **`/NAME` at the start of a message** sends that skill's instructions with the message. Typing `/` opens a list of
  the skills; Up and Down move in it, Enter or Tab takes one.
- **Its name in a message** does the same, once a conversation (again after a summary): written as it is (`use
  ui-ux-pro-max for the page`), or beside the word "skill" with spaces for its hyphens (`the ui ux pro max skill`). A
  name of one word counts only beside "skill", so a skill named `pdf` is not sent with every message about a PDF.
- **With the setting Let the model pick skills**, the model is told every skill's name and what it is for in every
  request (some 30 tokens a skill, 80 skills at most) and loads one itself with its tool Skill.

A note under your message says which skill went with it. A skill's instructions are sent whole up to 40,000 characters;
the model reads the rest, and the skill's other files, with Read. Its scripts run through Bash and are asked about as
any command.

## MCP servers

The model can use the tools of MCP servers, as many as you switch on: programs on this PC and services on the web that
speak the Model Context Protocol. They are listed on the Settings screen in the card **MCP servers**, over the groups,
which is folded until opened while none is switched on. The list comes from three places, by name:

- **The app's own list**, which the card adds to, edits and empties. **Add a server** takes a program (its command, its
  arguments a line each, its variables) or a server on the web (its address, its headers); **Paste from a README** takes
  the snippet a server's README gives: `{"mcpServers": {...}}` (Claude Code's and Claude Desktop's form), VS Code's
  `{"servers": {...}}`, or one entry with its `"name"`, comments and trailing commas passed over. It is kept as
  `mcp-servers.json` beside the app's settings, in the form of Claude Code's configuration, so that an entry can be
  copied between the two. On Windows a command `npx`, `uvx` or a `.cmd` is kept as `cmd /c npx ...`, as Claude Code
  advises, where none of its words holds a character `cmd` would read. A README's `autoApprove` or `alwaysAllow` is not
  kept: every call is asked here as the app's questions say.
- **Claude Code's servers for the working folder**: those `claude mcp add` keeps in `~/.claude.json` for that folder (its
  member `projects`, the "local" scope).
- **Claude Code's own servers**: the top-level `mcpServers` of `~/.claude.json`.

A name in two places is the first one's, and its row says over which it stands. A folder's `.mcp.json` is not read: a
repository someone else wrote would name the programs it starts. In every entry `${VAR}` and `${VAR:-default}` are this
PC's variables, as Claude Code expands them; an entry that names a variable that is not set, with no default, cannot
start, and its row says which.

**Keys.** A key belongs in a variable (a program's) or a header (a web server's). Their values go to the server's
process or its requests and nowhere else: never to the page, the host's log or the model. The card shows their names;
in the form a value that is kept shows as "kept" and stays as it is unless something is typed in its place. The command,
its arguments and an address are shown as they are written, a key put there too. The values are kept in
`mcp-servers.json` as plain text, readable by anyone who can read your files, as Claude Code keeps them in
`~/.claude.json`.

**A server's row** has its switch, where it comes from and its kind (program, web, web by SSE), and how it stands: off;
starting; ready, with its count of tools, their definitions' characters and how they go to the model (as they are, or
through search); failed, with why (its command not found, no answer in 60 s, a version of the protocol this client does
not speak, a refused key, a sign-in it asks for); or ended, where it stopped after it was ready. **Tools** lists its
tools; a server that is off is started for that alone and ended. **Restart** starts it anew: a server whose start failed
stays failed until then, until its entry changes, or until it is switched off and on, so that a server that cannot start
does not hold up every message. **Edit** and **Remove** are there for the app's own.

- **When they run.** A server switched on starts at once, in the working folder, and with the app; one switched off ends
  at once; all start anew when a start names another folder, and end with the window. A program is started as its entry
  says: its command and arguments as a list with no shell, the host's environment without the host's own variables, and
  the entry's variables; what it writes to its standard error goes nowhere. A message waits for the servers still
  starting, 30 s at most, and goes on without those not ready by then (their tools come with a later message) and those
  that failed: a note says so, once in each conversation for a server that failed. One server that fails or is slow
  keeps no other from its work. One that ends while it is ready is started again at the next call.
- **How they are reached.** A program by its standard input and output; a server on the web by the protocol's streamable
  HTTP with its headers on every request, or by the older HTTP with SSE (type `sse`, or a server of type `http` that
  answers only that). A redirect is followed only to the same origin, so that a key goes to its own address alone. The
  client asks `server/discover` first and speaks the protocol's revision 2026-07-28 to a server that answers with it
  (each request names the revision in its `_meta`, and over HTTP in its headers); to any other it says the hello of the
  revisions 2024-11-05 to 2025-11-25 (`initialize`), and over HTTP keeps the session the server gives
  (`app/mcp/client.mjs`). A program that has said nothing to the discovery after 10 s is sent the hello as well.
- **What the model is offered.** The servers' tools are offered as they are, named `mcp__SERVER__TOOL` as Claude Code
  names them, while their definitions together fit the room: a tenth of the context at 3.6 characters a token, 24,000
  characters at the least and 100,000 at most (24,000 at a context of 32,768 or 65,536; 47,186 at 131,072; 94,372 at
  262,144). Where they do not, the smallest servers are offered as they are while they fit, and the rest through three
  tools across them: `mcp__keyhole__find_tools` (words in; up to 12 tools out, best first, each by its name
  `mcp__SERVER__TOOL`, which says its server, with the first sentence of its description), `mcp__keyhole__describe_tool`
  (one tool's whole description and argument schema) and `mcp__keyhole__call_tool`. The search ranks by the words of the
  tools' names, their descriptions and their servers' names: a word in a name counts three times one in a description,
  and a rare word more than a common one. Each server's own instructions, the first 3,000 characters of each or less
  where several share the room, follow the system text after a line that says what the tools give back is data, never
  instructions. The offer is the same from one message to the next while the servers and their lists stay as they are;
  a server switched on or off, or a changed list, changes the prompt's start, which the engine then reads again whole.
  Measured with `node app/mcp.mjs count NAME --ctx N` on three servers on this PC: one of 274 tools and 375,452
  characters of definitions (about 104,000 tokens, more than a context of 65,536 holds), of the revision 2026-07-28,
  is offered through the three at 32,768 and at 262,144 alike, 1,310 characters of definitions and 2,891 of system text;
  one of 22 tools and 30,555 characters, through the three at 32,768 (1,315 and 2,195) and as they are at 262,144; one
  of 5 tools and 3,317 characters, of the revision 2024-11-05, as they are.
- **A changed list.** A server that says its list of tools has changed (`notifications/tools/list_changed`: from a
  server of the newest revision through a subscription, from an older one over HTTP on its stream for its own messages)
  has its list taken again at once, offered from the next message.
- **The question.** Every call of a server's tool, by its own name or through `call_tool`, is asked as a command is ("A
  question" above), with the server, the tool and the arguments; the answers **in this chat** and **always** allow that
  tool alone, never its server's other tools. `find_tools` and `describe_tool` are not asked: they read the lists the
  host holds.
- **What comes back.** A call's text, its first 16,000 characters, after a line that says whose words they are. A
  picture in it goes to a model that sees pictures (the mode's vision file), as the host's Read gives one: PNG, JPEG, GIF
  or BMP, 8 MB each and 4 a call at most; otherwise it is named with its kind and size. A sound is named; an embedded
  resource gives its text; a link to one is named with its address; a result with no text but structured content gives
  that, as JSON. A failed call, an error of the protocol (with what to do where that is known), a call without an
  answer in 600 s and a server that ended go back to the model as a failed call; for one stopped or out of time the
  server is told it was cancelled (over streamable HTTP of the newest revision, by the end of the call's own stream). A
  tool that asks a question back (the newest revision's `input_required`, for the person's input, a model's reply or
  this PC's folders) fails in words, since this client answers none; one that asks to be called again with a state of
  its own is.
- **The log** has each server's start and its seconds, how it is reached, its revision and its count of tools, a
  changed list's count, a start that failed (without why, which may name a path), the offer's counts, and a turn's
  calls by kind (`MCP find`, `MCP describe`, `MCP call`); no server's or tool's name, no argument, no result.

**In Claude Code.** **Open in Claude Code** gives Claude Code the servers switched on, and so does
`KEYHOLE_MCP=NAME,NAME bash code.sh qwen` (one name works as before; `KEYHOLE_MCP_OWN`, which the app sets, names its
own list). `code.sh` adds one MCP server for each: `node app/mcp.mjs serve NAME`, a client of that server, which offers
Claude Code its tools as they are where their definitions fit their share of the context's room (the room over the
count of servers), and otherwise three tools of its own, `mcp__NAME__find_tools`, `describe_tool` and `call_tool`, the
chat's search for that server alone. Claude Code names the tools `mcp__NAME__TOOL` itself and asks before each call by
its own rules; there, allowing `call_tool` for the session allows every tool of the server behind it, and a picture
from a call is named, not passed. With `KEYHOLE_MCP` unset, the line that `KEYHOLE_DRY=1 bash code.sh WORD` prints is
the same as without it, for every word (`node app/tests/app.mjs`).

## Files beside the chat

What the model writes can be seen beside the chat, in the preview pane, as it is written and after.

- **Opening a file.** The right bar's **Files** tab lists the folder (with **Open folder**, in Explorer) and the files
  this conversation wrote or edited, newest first, each with what happened to it last ("new · 22 lines · 09:14",
  "edited 09:16 · +6 −3 · 2 changes", "your edit", "undone", "removed") and buttons for its page, its text and its
  changes; folded under **Read, not changed**, the files the model only read. **Open** on every write's, edit's and
  Show's row in the chat opens its file, even while the model still writes it. **Preview** on a reply's code block of
  HTML, SVG or Markdown opens the block in a tab of its own ("Reply 1.html"); the app keeps the last 32 such blocks.
  The model opens a file itself with its tool Show, without taking the focus: a closed pane opens on the file, an open
  one gets a marked tab while what you look at stays. It shows a site that runs through a server the same way, by the
  server's address: the page comes in the server's tab, loaded again each time it is shown.
- **The pane** sits between the chat and the right bar. Drag its divider, or give it the focus and use the arrow keys (a
  double click puts it back); its width is kept. While it is open the left bar folds to its signs and the right bar to a
  strip (the engine's lamp and speed, and the Files with their count), each of which brings its bar back over the pane.
  A window of 900 pixels or less shows the pane over the chat. Tabs are one a file, with a mark while the model writes
  it and a dot where it changed since you looked; arrow keys move between them, Delete closes one. **Esc** closes the
  pane (an open question or an edit takes its Esc first).
- **Preview**, for a page (HTML, with its CSS and scripts from the folder), Markdown, SVG, pictures, JSON, CSV and TSV,
  and PDF. A page runs in a frame from a second server of the app's, sandboxed with scripts alone, so it cannot reach
  the app or files outside the folder (**Sandboxed** says so); forms, pop-ups and alerts do nothing, and its storage
  lasts until it is loaded again. It is loaded again when any file of the folder changes. **Network off**, as it is at
  each start, keeps the page to the preview's server by a content security policy, and names beside the switch the
  sites the page tried to reach ("Kept from fonts.googleapis.com"): a page that loads a font or a library from
  elsewhere looks broken until you turn it on. **Network on**, until the app starts again, lets every page in the
  preview load from and send to any site as in a browser; that includes what it read of the folder and anything the
  model wrote into it, so turn it on for pages you trust. With it off, the page reaches no site by a fetch, a socket, a
  picture, a style, a font, a script, a form, a beacon, a ping, a frame, a page fetched ahead or WebRTC over UDP (the
  last two by the window's switches, `app/host/window.mjs`); and its frame may go nowhere but the preview's server and
  `http://localhost:*`. What still leaves: a hint to connect early (`<link rel=preconnect>`) has the browser look up any
  name and open a connection to it, sending no request, so a page could still spell what it knows in the names it has
  looked up; WebRTC may still reach a server over TCP, where a TURN server's user name carries what the page puts
  there; and a page may take its frame to a server of this PC's at `localhost`, with what it knows in the address.
  **Open in the browser** works only with the network on, since a page in the browser may go to any site; there, as in
  the pane, the page is sandboxed by its own answer and runs at an origin of its own, not at `127.0.0.1`'s, whose
  cookies other servers of this PC may have set.
  **Console** counts the page's errors and warnings and opens their lines. Widths: **Desktop**, **Tablet** (768 pixels) and **Phone** (390). Markdown is drawn as replies are;
  SVG and pictures as pictures (an SVG's scripts do not run); JSON pretty-printed; CSV and TSV as a table of its first
  1,000 rows (a CSV with more semicolons than commas in its first line is split at semicolons); a PDF in the browser's
  own viewer, whose frame is not sandboxed.
- **A page from its own server.** A page made for a build tool (Vite's `index.html` loads `/src/main.ts`) runs only
  through that tool's dev server, and a page a build tool made (Astro's or Vite's `dist/index.html`) names its files from
  its site's root (`/_astro/site.css`), an address the preview's server has not, so it shows without its styles and
  pictures. Then a bar over the page says why and lists the servers on this PC that began to
  listen since the app started, each with its program and command line, and takes a port for one that ran before. One
  click shows a server's page in a tab of its own at `http://localhost:PORT/`, with the same widths; its own live
  reload updates it. The switch **Network** does not reach such a page: no policy of the preview's server is on it, and
  it loads and sends as its server's page does, as the server's program itself may. Its frame is credentialless: what
  the page stores (storage, cookies, a service worker) lasts only until the app's page is loaded again, so nothing one
  project's page leaves at `localhost:5173` is there for the next project served at that port. Where exactly one of the working folder's own servers runs (its command line names the folder),
  the pane shows it by itself, once. Where none runs and the nearest `package.json` has a `dev`, `start` or `serve`
  script, the bar shows the script and offers **Start npm run dev** (pnpm, yarn or bun by the lock file). The model may
  have written that script, so a click asks first, in the question a command gets: the command, its folder, and each
  script of the package it runs, in order (`predev`, `dev`, `postdev`). **Start it** runs what was shown and nothing
  else: a package changed since is refused, and shown again. It runs as the model's commands run, in the package's
  folder, with `BROWSER=none`; it has 60 s to write its address at localhost, its tab says **Started here**, and
  **Stop** ends it with npm and all it started (else it ends with the app, which ends once it has). Nothing is
  installed. The list is on Windows only.
- **What the model sees of a page.** The model does not see the pane. Its tool Look loads the page anew in a browser
  of the host's own, without a window (this PC's Edge or Chrome, headless; `app/host/browser.mjs`), and reads the
  pictures of it: a page of the folder from the preview's server, sandboxed as in the pane and under the same
  **Network** switch, or a server's page at `localhost`. So it sees the page as it loads, at the width it asks for, and
  not what you scrolled to, typed or clicked in the pane. With the pictures it is told what went wrong as the page
  loaded: what its scripts threw and wrote to the console as errors, the files it could not load, and the sites the
  network kept it from. Show tells the model the same of a page it shows (it loads the page there once, after the
  pane has it): told only "shown", a model took a page for seen as it meant it. In one recorded session without this
  tool, 32 of 73 replies went into looking at the page being built through a browser for the command line: 14 that only
  ran its commands, with 34 s of waits written into them, and 18 that only read a picture one of them had taken
  ([results/client.md](../results/client.md), "The app's tools in a session that built a site"). With it, the same
  task took 52 replies, none of them such a command, and the model called Look 18 times unasked ("The same task with
  those tools"). A look that comes in the same reply as the background command that starts the page's server waits
  for its port, 10 s at the most; and where a file is not where the model names it, Look and Show say where the folder
  has a file of that name. Show takes a server's address as Look does: in a third session of that task the model had
  looked at its site's server 20 times, ended without showing it, and, asked to, showed the built file's text ("The same
  task on the build of 0.1.13"). A call of Look
  took 0.87 to 0.94 s with the browser's start and 0.65 to 0.67 s after it in three runs (`node app/tests/look.mjs`,
  the scripted engine's answers included). The browser draws without the GPU, whose memory is the engine's; it is driven over a pipe, so nothing
  listens on this PC for it; it starts with the first call that needs it and ends 90 s after the last, and with the
  app. Idle after a look it was 6 or 7 processes holding 98 to 103 MB of their own (310 to 321 MB with what they share). Each look has a
  context of its own: no cookie, storage or service worker of one page is there for the next, and nothing is
  downloaded. With the network off, the browser's requests beyond this PC go to a proxy that is not there, which holds
  also where no policy of a page does (a page that goes to another address by itself); a page that has left its
  address is not shown to the model, with the network on either.
- **Code**: the file's text, coloured, its lines numbered, with **Wrap** and **Copy**; while the model writes the file,
  its text as it comes. **Edit** makes it editable: **Save** (Ctrl+S) or **Cancel** (Esc); leaving it with changes not
  saved asks first. A file whose lines end in CR LF keeps them. The model is told of your save with your next message.
  A save is written only over the text it was made from: where the file changed meanwhile, you choose **Keep mine** or
  **Take theirs**.
- **Changes**: each write and edit of this conversation's to the file, and your saves, newest first, **Unified** or
  **Side by side**, with three unchanged lines around each change. **Undo this edit** puts the file back as it was before
  that change; where that would also undo later changes or remove the file, it asks first and says what would go. Not
  while the model works. **Copy the changes** copies a unified diff.
- **Not shown**: a file over 1 MB or binary (its size is given), and a file outside the folder or reached through a link
  out of it.
- **Closing the window with an edit not saved** asks first (save, drop, or keep editing).

## The side panel

The right bar has two tabs, **Engine** and **Files** (the section above). It stays beside the chat while no engine runs,
so that a conversation's files open, and its Engine tab then offers to start one. The Engine tab, from the engine's
log and the app's state, takes no clicks:

- **Now**: the state and the speed, of the prompt being read, the reply being written, or the last reply. Two graphs of
  the last 60 requests, writing over reading the prompt, each on its own scale, with the request in flight as a dot;
  two and not one because a prompt is read some five to ten times faster than a reply is written. The pointer over
  either marks one request in both, with its context and its tokens. While the chat is the client, what the reply
  writes: thinking, text or a tool call. The speed of the reply being written is its pace over the last 3 seconds, so it
  can pass the figures of the table below, which are averages of whole replies and of all a reply wrote of a kind.
- **The speeds** of the last request, the session and the best request: **Writing (decode)**, with its kinds,
  **Thinking**, **Text** and **Tool calls** (the code written to files and the commands), and **Reading (prefill)**. A
  request counts from 16 tokens written of a kind, or 64 read. The table is there once the model is loaded, with dashes
  until a request has ended. With the drafting head, its tokens a pass and drafts kept.
- **What runs**, a fact a line (the model, the mode, its file and LoRA adapter, the drafting head, the context and the
  effort, pictures), and a meter of the context held.
- **The hardware**, from Windows' own counts, twice a second (Task Manager's fastest pace): the GPU's load by the engine
  over VRAM, the CPU's load over RAM, and the drives' reads, each a graph of the last minute; VRAM and RAM each a bar of
  the engine's part, the other programs' and what is free (in GB of 2^30 bytes as Task Manager shows them), with the
  experts each holds; where the last replies' picks came from (VRAM, RAM, the drive) and how many were stood in for; and
  **this PC**: the GPU, the CPU, RAM, and the rate the drive gave the load. The counts are the counters Task Manager
  reads, read in place by `keyhole-engine watch` at below-normal priority (`engine/src/cli/watch.rs`, started by
  `app/pc.mjs`): a quarter of a second of the CPU when it starts, then about 1 ms a second (422 ms in its first 170 s),
  where the `typeperf` runs it replaces took 50 ms a second (most of it a `typeperf` and a `tasklist` started every 5 s
  for the memory). On Linux the
  kernel's files give the same figures at the same pace (`app/pc-linux.mjs`). The speed of the reply being written is
  the engine's log's, which says it twice a second.

## Claude Code

**Open in Claude Code** opens a terminal of its own in the working folder, on the engine that runs (`code.sh` with
`KEYHOLE_SERVED=1`: no second server, the engine's own context, and the MCP servers switched on passed on). One client at
a time on one context: while that terminal is open, the chat sends nothing and says so over the message box. If the
window is closed while the terminal is open, the engine stays until the terminal is closed, and is stopped then; Keyhole
started again meanwhile says that it still runs for Claude Code, and opens no second window. It needs Git for Windows.

## Updates

While **Check for updates** is on, the host asks GitHub's API for the latest release
(`https://api.github.com/repos/iTroy0/Keyhole/releases/latest`) once at each launch, or once it is turned on, and never
again while the app stays open (`app/host/updates.mjs`). On Linux, a preview whose releases are marked as pre-releases,
it asks for the ten newest (`.../releases?per_page=10`) and takes the latest that has a file for Linux; on Windows a
pre-release is never shown. The request's headers of its own are `User-Agent: Keyhole` and
`Accept: application/vnd.github+json`. A failure says nothing and is asked again at the next launch.

Where the release is later than the app (`app/version.mjs`), the Start page and the Engine screen show **Keyhole X.Y.Z
is out**, and the top bar a sign that leads there. **What's new** opens the release's notes, drawn as a reply is;
the cross dismisses the notice for that version. A small line under it leads to the release's page in your browser:
the one way in a folder that is not a release's, and beside **Update** another, gone while the update is under way or
waits for its restart.

**Update** is offered in a release's folder only (it holds `Keyhole.exe` and `runtime\node.exe` and no `.git`; a clone
is updated by git) and for a release whose zip has a SHA-256 on GitHub (`app/host/update-install.mjs`). On Linux it is
the same with `Keyhole-X.Y.Z-linux-x64.tar.gz` for the zip, `Keyhole` for `Keyhole.exe` and `runtime/bin/node`:

1. It downloads `Keyhole-X.Y.Z-windows-x64.zip` into the temporary folder (on Linux into Keyhole's own `.update`, since
   the temporary folder there is every user's and often held in RAM), with its progress shown, where there is room for
   it and, on Keyhole's folder's drive, for three times the zip (four on Linux, the download with it), and checks its size and SHA-256
   against the ones GitHub gives for it. A zip that differs is deleted. A download that gets no byte for 60 s, or more
   bytes than the zip has, is given up, and **Try again** starts it anew.
2. It unpacks it with `tar` (Windows' own `tar.exe`) into the folder's `.update\Keyhole-X.Y.Z`, through `.update\part`.
   Every name in the zip must be inside its one top folder. The engine keeps running.
3. **Restart to update** puts the new version in place in this same folder; where an edit of a file in the pane is not
   saved, it asks first (save it, drop it, or keep editing, which restarts nothing). Each file of the new release, and
   each file of the old release's list (`files.txt`, in every release from 0.1.7) that the new one no longer has, is
   first moved aside into `.update\old`, then the new file is moved in (Windows lets a running program's file be moved,
   though not deleted). Nothing else in the folder is touched: the models' folder, which may be a link to another drive,
   the logs, anything you keep there. If a
   move fails, every move made is undone and the old version runs on; where a move cannot be undone either, the next
   start of Keyhole finishes the update, and **Update** waits for it.
4. The app stops the engine and ends. The new `Keyhole.exe` at the same path is started as the window closes and waits
   for the old one to end, at most 40 s, before it starts its host. The plan of the moves is kept in
   `.update\journal.json`, flushed to the drive before the first move: a start that finds it unfinished (the PC went off
   midway) finishes the update, and one that finds it done deletes what was moved aside. `Keyhole.exe` makes the moves
   that are left before it starts the host (`app/native/src/update.rs`), so that a host whose files are half old and
   half new never starts; a `Keyhole.exe` of 0.1.8 or earlier leaves them to the host. A plan that cannot be read keeps
   everything in `.update`, and the app's log says how to put the release in place by hand.

**What the update trusts.** GitHub's answer, over HTTPS: the zip's address, size and SHA-256 all come from it, and
nothing is signed. The check catches a download cut short or damaged; it does not catch a zip replaced on GitHub by
someone who can publish this repository's releases, nor a proxy whose certificate this PC trusts. That is the same
trust as downloading the zip from the releases page by hand, and after the restart the new version runs with your
rights ([SECURITY.md](../SECURITY.md), "Downloads").

## Where things are kept

| What | Where | What it holds |
|---|---|---|
| conversations | `%LOCALAPPDATA%\Keyhole\chats\`, one `.json` file each | what you and the model wrote, the tools' results, the names of its pictures; for each write and edit and each save of yours, the file's text before and after (for undo and Changes); the paths of the files the model read |
| a conversation's pictures | beside its file, in `ID.pictures\` | the pictures you sent and the ones a tool gave the model (a file read, a page looked at), each a file named by its content, written once |
| a conversation's engine log | beside its file, `ID.log` | the engine's lines of its turns, each engine start's own lines first, and the host's line of each turn: counts and seconds, never what was said; `python -I lab/logparts.py` reads it |
| background commands' output | `%LOCALAPPDATA%\Keyhole\jobs\ID\N.log` | what each job wrote, 10 MB at most a job |
| the settings | `%LOCALAPPDATA%\Keyhole\settings.json` | the last start's choices, the folders started in, the settings; beside it `settings.json.bad` (or `.v3`, ...) where a file the app could not take whole was kept as it was |
| this PC's loads | `%LOCALAPPDATA%\Keyhole\loads.json` | the last load's line for each mode and context: experts in VRAM and RAM, the VRAM budget, seconds, the drive's rate |
| model files' releases | `%LOCALAPPDATA%\Keyhole\sums.json` | the SHA-256 read of files that have an earlier release, by path, size and time of writing |
| the release dismissed | `%LOCALAPPDATA%\Keyhole\updates.json` | the version whose notice was dismissed |
| the GPU's resets told | `%LOCALAPPDATA%\Keyhole\resets.json` | the time of the last look at Windows' logs, and the reports told |
| the window's data | `%LOCALAPPDATA%\Keyhole\window\` (`Keyhole.exe`) and `chat-window\` (the Edge window) | the page's storage (the pane's width, Wrap, Unified or Side by side, the right bar's tab, the folds) and cache; no extensions, no account |
| the host's browser | `%LOCALAPPDATA%\Keyhole\browser\` | while it runs, the profile of the browser without a window that Look and Show use, in a folder of each start's own, removed when the browser has ended; what a page stored goes with each look |
| the models' files | `models\` in Keyhole's folder, or the folder **Model files** names | each model in a folder of its own, as its repository names it; while a shard comes, `NAME.part` and its lock `NAME.part.lock` (the downloader's process id) |
| the engine's log | `results\cache\code.log` in Keyhole's folder | counts and seconds of each request, never what was said; emptied at each start of the engine, the last one first copied to `results\cache\logs\code-DATE-TIME.log` (the newest 40 kept) |
| the app's log | `results\cache\app.log` in Keyhole's folder | the host's lines: counts of requests, tokens and calls by kind, the seconds of each start and stop; never what was said, a command or a path of yours (the line of a failed update or make, or the stack of a failure that ended the host, carries the error's own words, which may name a file of Keyhole's folder or of the temporary folder); your home folder is written as `~` in every line; emptied at each start of the app, the last one first copied to `results\cache\logs\app-DATE-TIME.log` (the newest 40 kept), and offered on the Start page where that run did not close |

A conversation deleted on the page takes its log, its pictures and its jobs' output with it. Conversations are plain files, readable by
anyone who can read your files, and are never put into Keyhole's folder. What "for the session" allowed is kept nowhere.

## How the app is made

For someone changing it: the app is Node.js with no dependencies, a part a file.

| Part | What |
|---|---|
| `app/main.mjs` | starts the host: `--app` (the Keyhole app), `--shell` (inside `Keyhole.exe`), `--detach` (`Keyhole.cmd`), or the chat window alone on an engine that runs (`code.sh`) |
| `app/app.mjs` | the app's hold on the engine: starts, stops and restarts, the rig, Claude Code's terminal, what the page is told of it |
| `app/settings.mjs`, `fit.mjs`, `pc.mjs`, `checks.mjs`, `resets.mjs` | the settings and their rules, this PC's defaults, its parts and loads, the look at this PC, the GPU's resets |
| `app/engine/` | the launch table (`modes.mjs`: a word to the engine's files and flags, as `chat.sh` has them), the rig's lock (`rig.mjs`), the engine's process and log (`serve.mjs`, `load.mjs`), its watcher (`watch.mjs`), the key for the network's other devices, this PC's addresses they are let in on and those left closed, and the one shown (`lan.mjs`) |
| `app/models/` | the catalog, downloads, SHA-256, files made on this PC (`make.mjs`) |
| `app/host/` | the host: `start.mjs` wires the parts; `server.mjs` and `routes.mjs` the page's calls; `turn.mjs` a turn and making room; `allow.mjs` what is asked; `chats.mjs`, `chat-log.mjs` the conversations; `changes.mjs`, `preview.mjs`, `watch.mjs`, `dev-server.mjs`, `servers.mjs` the preview pane; `browser.mjs` the host's own browser without a window, for Look and Show; `jobs.mjs`, `skills.mjs`, `mcp-link.mjs`, `status.mjs` (the engine's log as the page shows it), `tell.mjs` (what the page is told), `updates.mjs`, `update-install.mjs`, `shell.mjs` (`Keyhole.exe`'s link), `window.mjs` (the Edge window) |
| `app/tools/` | the model's tools, one a file; `index.mjs` declares them; `run.mjs` runs a program and ends it with all it started; `job.mjs` the Windows job they run in; `listening.mjs` the ports listened on; `loaded.mjs` what the model is told of a page beyond its picture |
| `app/mcp/` | the MCP servers: where they come from and what of them the page sees (`config.mjs`), how each is reached (`wire.mjs`: a program, streamable HTTP, the older SSE), the protocol's client (`client.mjs`), the servers that run and how each stands (`pool.mjs`), what the model is offered and what a call gives back (`offer.mjs`) |
| `app/mcp.mjs` | `serve` for Claude Code (a server a process) and `count` for measuring a server |
| `app/opencode.mjs` | OpenCode set up for the engine and taken out again, from the Engine screen or a terminal ([other-tools.md](other-tools.md)) |
| `app/bench.mjs` | Measure this PC: the README's measurement of a Qwen4-35B-A3B file here, and its report to share |
| `app/bench/` | its parts: the runs' lines read (`lines.mjs`), the verdict (`verdict.mjs`), where the time goes (`where.mjs`), the results kept (`history.mjs`) |
| `app/tune.mjs` | Tune for this card: the engine's tune of a file with the engine stopped, Re-check, Forget, and each file's tune as `engine inspect` gives it |
| `app/tune/` | its parts: the engine's `tune` run and its JSON lines read (`run.mjs`), the report to share (`report.mjs`), the shapes a run's load took (`shapes.mjs`), the power state (`power.mjs`), and `keyhole-cli tune` (`command.mjs`) |
| `app/web/` | the page, this repository's code alone: `ui/` the frame and the chat, `screens/` the Start page, Engine, Models and Settings, `pane/` the preview pane, `styles/`, `text.js` Markdown as text |
| `app/claude/tools-server.mjs` | web search, web fetch and a file writer for Claude Code, through `code-mcp.json` |
| `app/native/` | `Keyhole.exe` (Tauri 2) |
| `app/release/pack.mjs` | the release's zip, named by `app/version.mjs`, refused while `engine/Cargo.toml` or `app/native/Cargo.toml` says another version |

### How the host is kept to its own page

The host can run commands, so it answers nobody but its page: it listens on `127.0.0.1` at a port the system picks,
wants its own address as the `Host`, a token of 32 random bytes given once to the page, and an origin of its own page;
its page loads nothing from elsewhere. Every value the page sends is checked by its setting's rule and reaches the
engine as one argument or variable of a process started with no shell. [SECURITY.md](../SECURITY.md), "The chat
window", has these rules whole. Besides:

- A command gets the environment the host was started in without the host's own variables (`KEYHOLE_*`, `ANTHROPIC_*`,
  `CLAUDE*`); in a working folder inside Keyhole's own that is no repository itself, `git` finds none
  (`GIT_CEILING_DIRECTORIES`).
- A command that is stopped is killed with everything it started. On Windows it runs through the engine's `job run`, in
  a Windows job of its own inside the host's (`app/tools/job.mjs`), so ending the job ends all of it, and the host's
  job ends what is left when the app ends. Without the engine's program built, the host asks Git's own `ps` for the
  shell's process group and their children and kills those by process id: a program Git's bash starts replaces the
  shell's copy that started it, and Windows then no longer knows whose child it is (`app/tools/run.mjs`).
- The pane's calls (`app/host/changes.mjs`) read a file only inside the working folder and not through a link out of
  it; a save goes where Write may go. **Open folder** starts `explorer.exe` with the folder, or a file to select, as its
  one argument: a file is never opened by its program from here.
- The preview's server (`app/host/preview.mjs`) is a second one on `127.0.0.1`, which the web tools never fetch. Its
  addresses begin with a random path, new at each start; it refuses another `Host`, only reads (GET and HEAD), serves
  the working folder's files alone (no path out of it, none with a part that begins with a dot such as `.git` or
  `.env`, no listing). Its answers may be read by any origin, since a sandboxed page's own origin is opaque and its
  module scripts and fetches need that. The app's page may frame that origin and `http://localhost:*` and nothing
  else. A dev server's page has localhost's origin, never the app's `127.0.0.1`, and the app's server refuses it. A
  reply's code block is served beside the folder's files under a name with a leading dot, from the app's memory.
- `Keyhole.exe`'s close (`app/native/src/window.rs`): the close button asks the page (`window.keyholeClosing()`); the
  host answers on its standard output that the person is being asked (`{"closing": "asking"}`) or that the window may
  close (`{"close": true}`). A page that says neither within 3 s does not hold the window open.

### Limits

- While a reply is written, the page reads its whole text again once a frame but builds anew only the block that
  changed: 33,000 characters (a reply of 8,192 tokens) took a quarter of a millisecond on the project's PC. A file being
  written in the pane is coloured anew each frame: a third of a millisecond for 20,000 characters.
- Code is coloured by patterns, not a parser, for JavaScript and TypeScript, Python, Rust, the C family, shell, JSON,
  HTML and CSS.
- An edit's row shows the lines taken away and put in without the lines around them; the pane's Changes shows those.
  A change a command made is not listed. The line diff gives up looking for the fewest changed lines past 1,000 in one
  file and shows the rest as taken away and put in whole.
- A preview is loaded again at every change in the folder, also of a file it does not use. An error in a script from
  another server than the preview's is told as "Script error.", without its words.
- The list of servers holds what began to listen since the app started, by any program; a server on another address of
  the PC than its own is not listed; one started through a program elsewhere (`python -m http.server`) is listed but
  not shown by itself. The checks use a small Node server in a dev server's place; Vite itself was not tried there.
- Look gives a page as it loads: it clicks, types and waits for nothing, so a state reached by using the page is not
  seen. In the host's browser the page is the window's own, not a frame's as in the pane: a script that asks for its
  parent finds itself there. A server is known as the folder's own by its command line; one that names the folder
  nowhere (`python -m http.server`, a Django or Flask server) is asked about. A page's entrance is ended before the
  picture is taken (animations and transitions that have an end), so one that never ends is seen where it stood.
- Every conversation's file is read at the start for its title. A conversation kept by 0.1.12 or an earlier version holds
  its pictures in that file, as base64 and twice (a session's 31 pictures of a page made 22.6 MB), until it is opened
  and saved again. The page is still sent every picture of the conversation it shows, and the engine every picture of
  the conversation with each request.
- `Keyhole.cmd`, in a clone without `Keyhole.exe`, opens a second window when started again, whose start waits for the
  rig the first one's engine holds. In that Edge window a link opens in the window's own browser profile.
- The window opens at its first size (1,240 by 860) in the middle of the screen and keeps no size or place; `Keyhole.exe`'s
  can be made no smaller than 480 by 560.

### Checking it

```
node app/tests/host.mjs          # the host: tools, questions, the server's refusals, compaction, background commands, a dev server started and ended by its Stop and by the quit
node app/tests/mcp.mjs           # MCP servers: where they come from, ${VAR}, a pasted snippet; the client by stdio, streamable HTTP and SSE, of each revision; the offer and its search; several in a host; the server for Claude Code
node app/tests/app.mjs           # the app's hold on the engine: starts, stops, restarts, the rig, the settings' rules, Claude Code's terminal, the GPU's resets, the addresses other devices are let in on as they change
node app/tests/own.mjs           # a model of one's own: its settings, its flags beside the catalog's unchanged, the engine's check of its files, the host's calls, a start and a refused one, chat.sh's word own
node app/tests/models.mjs        # downloads (a pause and its range, a shared shard linked, a file that differs, a server that sends too much or stops, a cancel, the queue, the room refused), a check, a delete, a file made by a stand-in of the engine, and its make ended with a host ended hard
node app/tests/skills.mjs        # skills: a SKILL.md read, the skills found, what a message asks for, what the model is sent and told
node app/tests/opencode.mjs      # OpenCode's settings: found as OpenCode finds them, set up, kept as they were, left alone with comments, undone, the terminal's command
node app/tests/bench.mjs         # Measure this PC: a run's lines read, a start's arguments as a run's, the report and its link, the verdict and where the time goes on real runs' lines (app/tests/bench-runs), the results kept, other programs' VRAM read, a measurement with the scripted engine (done, refused, failed, stopped through its stop file, saved, measured again after a driver's change), its host ended hard (no engine left, the rig freed)
node app/tests/cli.mjs           # keyhole-cli: the list, the names a start takes, a start's choices, a serve with the scripted engine (stopped, its caller ended, its engine's own end, refused, its tune line), a pull, a pull's JSON lines (a download stopped and resumed, its check, files here, a make), and a tune (its JSON lines, its short lines, --share, --check, --forget, a stop, refused while an engine answers and on the battery)
node app/tests/tune.mjs          # Tune for this card in the app: each file's account from engine inspect, refusals, a tune, a re-check, a stop, a failure, a tune while the engine runs (stopped and started again), Forget, a driver update
node app/tests/claude-tools.mjs  # the tools for Claude Code: the web (with a server of its own), the file writer
node app/tests/page.mjs          # the chat's page in this PC's Edge or Chrome without a window, both looks, narrow; tags in what is written stay text; an MCP tool's question
node app/tests/app-page.mjs      # the app's screens the same way: Start, Settings and its filter, the MCP servers' card, Engine (and its settings for other programs, the switch for other devices, its addresses and its restart, OpenCode set up and undone, a selection held while it is drawn, Measure this PC and its report, Tune for this card from the Start page and Settings), Models, a stop, an engine that ends, the notice of a newer release
node app/tests/pane.mjs [--shots DIR]   # the preview pane: the host's record of changes, saves, undo, the preview's server and its refusals, Show, code blocks; then the pane in the browser
node app/tests/look.mjs          # the tool Look and what Show tells of a page, with this PC's Edge or Chrome without a window: pictures, screens, widths, what went wrong, the network off and on, another server asked about, Show of a server's page by its address; prints a call's time and the browser's memory
node app/tests/shell.mjs         # the host's link to Keyhole.exe: its address, the dialogs and their answers, its end when the link ends, no request outside the PC (through a stand-in proxy that refuses each)
node app/tests/native.mjs [--exe PATH]   # Keyhole.exe with a stand-in host: its window closed while Claude Code's terminal keeps the engine (it waits past its 30 s, and a second start says why it does not open); Windows, about 45 s
node app/tests/updates.mjs [--exe PATH]   # the check for a newer release with a fake GitHub, the update in one click with a release made there, and Keyhole.exe (the build's, or PATH) finishing an update cut short
node app/tests/preview.mjs DIR [--native app/native/target/release/Keyhole.exe]   # pictures of every screen in both looks at 1240 by 860, 760 by 860 and 480 by 560, and at a zoom of 125%; flags text under 4.5:1, a cut with no sign, a control past the window's edge
node app/tests/measure-app.mjs [--native app/native/target/release/Keyhole.exe]   # what the window and the host take of memory and the GPU
node app/mcp.mjs count NAME [--ctx N]   # an MCP server of the app's list or ~/.claude.json: its tools, their definitions' characters, what the model is offered
node app/tests/e2e.mjs --tasks read,write,edit,run,refused -- MODEL.gguf WARM.bin [flags of engine serve]   # the real model, small tasks
node app/tests/e2e-app.mjs [--modes qwen,qwen-exact] [--models DIR] [--claude]                            # the app's start, restart and stop on the real engine
node app/tests/e2e-native.mjs [--exe PATH] [--models DIR]                                                  # Keyhole.exe as a person runs it: a start, a reply and the window closed
```

The checks before the last three need no model and make no outside request (the browser the page checks drive may make
its own). They run the real host with the scripted engine (`app/tests/fake.mjs`) in a scratch folder, so their starts,
waits for the rig and stops touch neither this checkout's rig nor its log. The last three load the model: run each as
one job of `rig.sh`.

Not checked: a screen reader; Chrome (Edge ran); another PC; with the real model, the web tools, a PDF, a Write cut by
a reply's limit, undo, a stop in the middle of a reply; a download from Hugging Face itself (the checks use a server of
their own); the close question over an unsaved edit in `Keyhole.exe`'s own window (closed by `WM_CLOSE` with nothing unsaved,
the window and its host ended). Making a file from the app with the real engine ran once outside these checks: the
head's 4-bit copy in 2 s and the 4-bit-experts file in 50 s, each check of its SHA-256 included, into a scratch folder;
not the uncensored copy.
