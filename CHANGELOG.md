# Changelog

## 0.1.24 (2026-12-22)

### The engine (`engine/`)

- **A prompt reads faster on AMD's cards, short pieces and long ones** ([results/qwen-read.md](results/qwen-read.md), "Short
  pieces in the experts' form, and long pieces in f32"). Against 0.1.23 in one sitting on an RX 7900 GRE
  ([results/vs-llamacpp.md](results/vs-llamacpp.md), "Keyhole 0.1.24"): 1,200 tokens in pieces of 150 at 1,248 tok/s for
  946 on UD-IQ4_XS and at 1,020 for 857 on UD-Q5_K_M, in pieces of 300 at 1,484 for 1,100 and 1,265 for 991, 16,384 tokens
  at 2,042 for 1,843 and 1,867 for 1,521, 100,000 at 2,124 for 1,905 and 1,848 for 1,461. Pieces of up to 511 tokens, most
  of what a chat reads, keep their bits: the linear attention's delta rule, the K-quants' fixed products and their experts
  have faster kernels. Longer pieces on RDNA3's cards (RX 7600 to 7900): most of a layer's products leave the card's
  matrix units for kernels in 32-bit floats, and the K-quants' experts too. A long piece's last bits are others than
  before; its picks and its most likely tokens are the reference's as they were. `KEYHOLE_MMA_FLOATS=0` keeps every
  product on the units.
- **The Radeon 890M has kernel shapes of its own built in** (PCI device 0x150E), from the tunes posted on two 890Ms
  (#17, #27): for a file whose experts are below 4 bits, such as UD-IQ2_XXS, its tune's shapes of a written token and of
  a read (on that card writing +3.5% and reading +28.9% of the GPU's time; the second card's tune of the same file kept
  reading +25.5%); for a file whose gate and up are IQ4_XS in every layer, such as UD-IQ4_XS, a read's shapes from a tune
  of Swift's IQ4_XS file (reading +27.9%; an 880M's three tunes of UD-IQ4_XS read 24.9 to 27.8% faster). An 890M
  without a tune takes them; other files keep AMD's set and are told that a tune may make them faster. An 890M tuned
  before is told that its defaults changed: `keyhole-cli tune --check` checks its tune again
  ([results/tune.md](results/tune.md), "The Radeon 890M's built-in set").
- **A reply is written faster** ([results/qwen4-35b.md](results/qwen4-35b.md), "A written pass, on the CPU, on the GPU
  and in the app's window"). On UD-IQ4_XS and an RX 7900 GRE, twenty-four drawn replies served with the app's settings
  at 197.4 tok/s for 189.8 on 0.1.23, as many tokens a pass, and the code reply of 3,000 tokens at 290.0 for 283.5. The
  next two entries say from what; and a fault in the moves of experts between RAM and VRAM, never seen in a run, is
  mended.
- **Faster kernels for a written pass on AMD's cards**, with the same bits: on an RX 7900 GRE the layers of a pass of
  four positions reach their picks in 5.76 ms for 6.23, of eight in 6.89 for 7.56, and 100,000 tokens deep 8 to 12%
  sooner. Most of it is the linear attention's largest matrix, laid out in VRAM as its kernel reads it (RDNA3's cards,
  the files that hold it in Q5_K, such as UD-IQ4_XS), and the search for what a pass attends to in a long context.
- **The end of a pass costs the CPU less.** A drawn token is chosen among the few tokens the GPU sends, not by going
  through all 248,320, and the server writes a pass's tokens to its client at once, not one by one: some 2% more
  written, the same text for the same seed.
- **A prompt waits less for the drive** ([results/qwen-read.md](results/qwen-read.md), "A prompt's n-gram rows"). The
  n-gram rows read lately are held in 64 MB of RAM, and the others are asked for first. On top of the faster kernels
  above, a chat's read of 330 tokens takes 252 ms for 271 and one of 700 takes 451 for 478: they wait 12 and 33 ms for
  those rows, where it was 29 and 61. A long read waits for them some 2% of its time and gains 1% at most.
  `KEYHOLE_ROWS_CACHE=0`: no rows held.

### The app (`app/`)

- **More room on every screen**: the Models table is in view at the window's first size, the Settings are in two columns
  there, the Engine screen has three in a wide window, and the left bar shows more of each title.
- **Auto stays chosen as the context.** On the Start page, picking "Auto: 128k tokens" after a start at another context went
  back to that one at once, so the engine started with, say, 512k tokens. Auto now stays until something else is picked.
- **The Models screen reckons each file at a context it takes.** The fit is reckoned at the last start's context; after one
  at 524,288 tokens the 8-bit files, which take 262,144 at most, and Flash-Next's, 131,072, were reckoned there too: on a
  PC of 32 GB with a 16 GB card Q8_0 was said to read 17 GB from the drive, where its longest start reads 11. They are
  reckoned at their longest now, and the line on this PC says so.
- **The side panel's speeds are there from the start**, with dashes until the first reply has ended, so the panel no
  longer moves then.
- **The window draws less while the model writes**, on the GPU that computes the next token. The text grows 20 times a
  second at most, where each token had the page drawn anew, and what blinks or turns moves in steps. While 200 pieces
  of text a second arrive the page works 34 ms of each second for 87. An engine beside two windows of 3440 x 1440
  wrote 221.10 and 225.30 tok/s for 221.08 and 218.63 beside windows drawn as before.
- **Measure this PC compares with this release** on the reference PC, all of one day: UD-IQ4_XS writes at 291.0 tok/s
  there, reads a tool's result at 1,485 and 16,384 tokens at 2,088 ([docs/benchmarks.md](docs/benchmarks.md), "Other
  PCs"). It was 0.1.19 until now, and a later engine for the long read.

## 0.1.23 (2026-12-21)

### The app (`app/`)

- **The app reads the GPU from the engine on Windows too.** On a laptop with an integrated GPU beside its NVIDIA card,
  the registry can give no memory for the card: the app found no GPU and reckoned every file for a 16 GB card, so an
  RTX 3070 Laptop GPU of 8 GB was told that UD-IQ4_XS fits, with 6,159 experts in VRAM and a context of 131,072, where its
  load held 1,746 and read 2,668 of them from the drive. Without the GPU's memory no file is said to fit, and the
  context is the shortest.
- **The fit follows this PC.** The VRAM other programs hold on its card, read while no engine runs, stands in for the
  1.0 GB the records' card had beside its loads: that laptop's UD-IQ4_XS is reckoned at 1,705 experts in VRAM, where it
  was 1,118. A file this PC has started takes its own load's count. A file fits where RAM holds every expert VRAM lacks:
  the 1 GB more is for the RAM default alone, so UD-IQ2_XXS fits that laptop's 10 GB, where the page said "reads 1 GB
  from the drive". The tags **fastest** and **nearest the 8-bit file** compare two files that fit, or more.
- **The Start card**: the mode is a small switch, and the experts' row is under it: one bar of VRAM, RAM and the drive
  with their counts, whether a token reads the drive, and where the figures come from (this load, this PC's last start
  of the file, or the reckoning for this PC). The card at the foot of the page, which gave the records' load on any PC,
  is gone.
- **The Models page**: a download has a line over the tabs on every tab, with how far it is on its model's tab and on
  the top bar's **Models**; the model's extras are over the table, with the line of what a start goes without; where
  none of the 4- and 5-bit files fits, the picks are the files that read the least from the drive; the table's bars are
  on one scale, in the side bar's colours of VRAM, RAM and the drive; where the window is too narrow for the table and
  the panel side by side, the panel is over the table, and a row's click scrolls to it; a narrow table drops the
  distance's bar before any column; the stock model's line says the PC its "nothing from the drive" holds for.
- **The top bar**: the places keep their width and the running chip's file name shortens with an ellipsis. Between
  1,001 and 1,286 pixels the chip covered **Settings** and cut its own words; the places' words give way to their signs
  at 1,080.
- **Skills are read again only when they change.** Each message looks at the skills; a `SKILL.md` is read again only
  where its size, time or file changed. A look took 11.0 ms with 65 skills on a Ryzen 9 5950X, 1.07 ms now; 12.48 ms
  with 23 skills on the records' PC, 5.93 ms now ([results/lean-skills-fs.md](results/lean-skills-fs.md)).
  Contributed by Kyszi (pull request #26).
- **Edit, and Write's replace, write a file whole or not at all.** The text goes to a new file beside it, which is
  synced and renamed over it: a crash or a program reading the file never sees half of it, and a full drive leaves it
  as it was. It is written in place, as before, where the rename is refused (on Windows, while another program holds
  the file open), where the file has other hard links, and where it is read-only. An edit of a 2,000-line file takes
  2.99 ms for 0.18 ms here. Contributed by Kyszi (pull request #26).
- Tests: `app/tests/small-pc.mjs`, the app on a stand-in laptop of 16 GB with an 8 GB card; the preview's pictures at
  1,100, 1,000 and 900 pixels too.

## 0.1.22 (2026-12-21)

### The app (`app/`)

- **The Models page shows one model at a time, with files picked for this PC.** Over the tabs (a model each), a line
  on this PC and up to three files of those that fit it: the fastest, the nearest the 8-bit file, the smallest. A
  model's files are a table that sorts by size, by distance from the 8-bit file and by the RAM a file takes here (a
  bar, with what would come from the drive: `21 GB RAM + 10 GB drive`), and narrows to the files that fit or are
  here. The file shown stands in a panel beside the table: its state and buttons, the experts VRAM holds at a load and
  with the context full, the RAM a start locks, what a download would fetch where a part is another file's already
  here, its packing, its words and its repository. Swift-Qwen4-35B-A3B's table gives its publisher's own distances
  (from the BF16 parent, marked as theirs); the uncensored copy's and Qwen3.8-Flash-Next's 4-bit files have theirs from
  their own 8-bit files, measured for this page (a KL of 0.0094 and 0.0323 on the code reply:
  [results/quants.md](results/quants.md#two-more-distances-from-the-8-bit-file-and-the-loads-against-the-catalog-2026-12-21)). The page does what it did: one download at a time, Pause, Resume, Cancel,
  Check, Make, and Delete, which removes that file alone (a part shared with another file here stays for that file,
  and the panel says what a delete frees).
- **Eleven files of Qwen4-35B-A3B with packings under 4 bits, for a PC that holds no 4-bit file.** The Models page, the
  Start page and `keyhole-cli` list three more of unsloth's files (UD-Q3_K_XL, UD-Q2_K_XL, UD-IQ2_XXS: 19.4, 16.2 and
  11.9 GB with the n-gram table UD-IQ4_XS has) and, as a model of their own, the eight builds of ISTA-DASLab's GSQ-RCO
  (2.75 to 4.5 bits a weight, 13.4 to 20.9 GB with the 8-bit file's n-gram table, which a download links where it is
  here). Each has a launcher word (`qwen4-35b-q3kxl`, `qwen4-35b-gsq-q3k`, ...), in `chat.sh` too, and runs as
  UD-IQ4_XS runs, with the stock model's drafting head and vision file. UD-IQ4_XS stays the file the app starts with:
  the page's "nearest the 8-bit file" goes to one of these only where no file of 4 bits fits the PC. Measure this PC
  takes them, without a reference yet.
- **A start reckons such a file's RAM at each expert's own size where the PC needs it.** Their layers' experts differ
  by half their bytes; where whole slots of the start's RAM would not hold the experts VRAM lacks, the app and
  `keyhole-cli` ask the engine to keep each at its own size (`KEYHOLE_RAM_ROOMS=1`): GSQ-RCO Q3_K then fits a PC of
  24 GB with an 8 GB card in 14 GB of RAM, where 4 GB of its experts were left to the drive.
- **Measure this PC reads a long prompt too.** A third run reads the first 16,384 tokens of the README's long prompt as
  the app reads a long prompt, where the card's matrix units take the pieces, so the report shows a long read beside
  the reference PC's (1,880.87 tok/s on UD-IQ4_XS, the engine of 2026-12-20). The card's numbers have a comma at each
  thousand, as the report's.
- **Measure this PC takes a file of one's own too.** A Qwen4-35B-A3B file added with Use own model (a fine-tune, as
  [#17](https://github.com/iTroy0/Keyhole/issues/17)'s) is offered by its name and marked "own file": it runs as a start of
  it does, its numbers stand beside no reference, and its report says that they do not compare with the reference PC's
  or with the table of other PCs.

### The engine (`engine/`)

- **Ten more packings of experts: Q2_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S.** Each
  weight is ggml's own f32 value, held to ggml's C decoders to the bit on real rows of eleven files, on the CPU
  (AVX-512, AVX2 and one weight at a time give the same bits) and on the GPU, where the IQ packings' tables are
  constants of the kernel's text. A step and a batch of 46 print the same hash on each of the eleven files, and
  each is the lab's reference of its own weights (every pick, a KL of about 1e-9; below). Written like for like on an
  RX 7900 GRE they were from 2% under UD-IQ4_XS to 13% over it, with their fixed weights in Q8_0; a read of 16,384 tokens ran at 1,836 to 1,903 tok/s on the three measured for its
  1,902, their experts by expert in the shape a tune finds for AMD's cards (1,896 tok/s on GSQ-RCO Q3_K for 1,211 as
  built). The files the engine ran before keep their hashes ([results/quants.md](results/quants.md#the-files-with-packings-under-4-bits-2026-12-20)).
- **RAM can keep each expert at its own size (`KEYHOLE_RAM_ROOMS=1`), for a file with a packing under 4 bits whose
  layers differ.** A slot of RAM sets aside room for the largest expert of any layer: 19.5 GB for GSQ-RCO Q3_K's
  12.8 GB of experts. Asked, the store reserves its slots' addresses and a slot takes only its own expert's pages,
  which the thread that reads the expert locks; RAM of some GB holds as many experts as fit it whichever they are.
  With 5 GB of RAM and 2 GB of VRAM GSQ-RCO Q3_K kept 3,584 experts in RAM for 2,625 and wrote a fifth faster, the
  same bits as whole slots of the same count. It is asked for, not the default: the first read after a load is 15
  to 23% slower with it (each expert's pages are made as it comes from the drive), a load takes 3 s longer, and the
  GPU cannot take such RAM as its own.
- **The fixed weights of the files under 4 bits in their own packings, so each file is exact to itself.** GSQ-RCO's
  BF16 attn_k, attn_v, ssm_beta_alpha and output_hc_up, its IQ builds' attention and ssm_out in K-quants by layer,
  UD-Q2_K_XL's shared expert in Q5_K and UD-IQ2_XXS's attention in Q6_K each have a product in their packing: every
  pick the lab's reference of the file and a KL of about 1e-9, a step and a batch the same bits. OpenUncensored's
  8-bit file computes its BF16 ssm_beta_alpha in BF16 too.
- **A projection in two packings as one kernel for a written token.** UD-IQ4_XS and UD-Q5_K_M hold attn_qkv_gate in
  a K-quant beside a Q8_0 ssm_beta_alpha: two products in each of their 30 linear layers, with a barrier between two
  dispatches that write one row. One kernel now runs both parts' code for a step and a short run, the same bits
  (`KEYHOLE_JOINED=0`: a kernel each, as before). The code reply of 3,000 tokens: UD-IQ4_XS 267.5 tok/s for 264.3.
  The files under 4 bits take the same kernels where their layers hold such pairs.
- **`engine tune` on a file whose attention holds BF16 tensors.** The search read the file's header as stored and
  stopped ("not a whole number of blocks"); it reads it as the load fits it, and searches a projection in two
  packings by part.
- **VRAM's slots by layer where the layers' sizes do not fill whole buffers.** A size's layers past its last whole
  buffer take the next size up: 8,186 of GSQ-RCO Q3_K's experts in VRAM at a context of 32,768 for 5,696.
- **A prompt's read waits less beside its kernels.** After each pair of pieces the engine counted the experts every
  position used, a position at a time on one thread, the card idle: 18 to 20 ms of a pair's 2.16 s. Each layer's
  experts are now counted by a task of the pool's (2.6 to 2.8 ms, every number the same). A read's first pieces move
  some 30 experts a layer into VRAM, and one thread packed them: four do now. A run's n-gram rows are read in the
  file's order, whatever order its tokens ask for them in (the code prompt's 15,942 reads in 97 to 104 ms for 124 to
  200). The long read as it was within a percent (1,857 and 1,849 tok/s for 1,846 and 1,840 with the first change);
  the code prompt 1,052 tok/s for 992 and 1,033 with the second
  ([results/qwen-read.md](results/qwen-read.md#what-a-read-waits-for-beside-its-kernels-a-pairs-uses-a-first-pieces-moves-and-rows-and-what-ram-holds-after-a-load-2026-12-20)).
- **A prompt's pieces make a mixer's output in the kernel of its up product.** Each of a layer's two mixers ended, for
  a piece of a prompt, in a product of 8,192 rows and a kernel that read those rows again to make the mixer's output:
  67 MB written and read again for a piece of 2,048 positions. Where the up product is a K-quant's (UD-IQ4_XS), the
  product's kernel now makes the output itself, on the card's matrix units for the long pieces and in a kernel of the
  shader language for shorter ones of 128 positions or more, every word the same (the load checks that on the card, and
  keeps the two kernels where one differs). On an RX 7900 GRE: a read of 16,384 tokens at 1,914 and 1,908 tok/s for
  1,876 and 1,874, the read of 100,000 at 1,899 and 1,892 for 1,876 and 1,870, 50,000 tokens at a context of 262,144 at
  1,882, 1,876 and 1,859 for 1,844, 1,810 and 1,811. `KEYHOLE_UP_FUSED=0`: as before
  ([results/qwen-read.md](results/qwen-read.md#a-mixers-up-product-and-its-output-in-one-kernel-on-the-matrix-units-and-off-them-2026-12-20)).
- **`KEYHOLE_RAM_FILL=1`, off by default: every expert VRAM lacks is read into RAM behind the load.** A process's
  first read otherwise waits for the drive at each expert the warm-up did not use. It is off because a long read's
  numbers then follow other copies in RAM than before (the record says how, and what `KEYHOLE_VRAM_CPU=0` changes).
- **Tune's check of the bits compares the model alone.** The check's reply is written a token at a step with no drafts,
  and its runs compare the model's numbers and the tokens written, which are all of the output. The drafting head's
  guesses only choose what a pass checks: on an RX 9070 XT with a fine-tune's file, the guesses at one place differed
  between two runs of the same settings while the model gave the same numbers, and the tune stopped with nothing changed
  ([#17](https://github.com/iTroy0/Keyhole/issues/17)). The reply now also checks a step's shapes at one position, which
  only the head's draft steps ran before; where runs differ, the message names both differences.

## 0.1.21 (2026-12-19)

### The app (`app/`)

- **A new look.** The app's colours follow the banner: a teal-black ground, rules of one grey and orange for what acts
  (in the light look a darker orange on a warm white, for its contrast). The mark is a memory tile with two corners
  clipped and a keyhole cut out of it in straight edges (a chamfered head over a flared slot, which stays sharp at 16
  pixels), at the head of the left bar, on an empty conversation, and as the window's and the page's icon. The places, **Chat**, **Engine**,
  **Models** and **Settings**, are tabs in the top bar, each with its sign (the signs alone in a narrow window), and the
  left bar opens with Keyhole's mark, name and version, then **New chat** in the accent. Every text keeps a contrast of
  5:1 or more on the dark grounds; the 118 pictures of `node app/tests/preview.mjs` report no contrast under 4.5.

- **Swift-Qwen4-35B-A3B, a model of its own.** ukisai's fine-tune of Qwen4-35B-A3B is on the Models screen after the
  uncensored copy, with the stock card's files but the one made on this PC: IQ4_XS, Q8_0, Q5_K_M, Q4_K_M, Q4_K_XL,
  Q5_K_XL and Q6_K_XL, each unsloth's recipe of that packing by its header, pinned to the repository's revision and
  SHA-256, with its publisher's own figures marked as theirs. Its words (`qwen4-35b-swift` for IQ4_XS,
  `qwen4-35b-swift-exact` for the 8-bit file, `qwen4-35b-swift-q5km` and so on; the app, `chat.sh` and `keyhole-cli`)
  start each file as the stock word of its packing starts unsloth's, with the stock model's drafting head and vision
  file. Each second part is unsloth's of the same packing byte for byte: a download of either links it to the other's
  where that is here, whichever came first (fetched where the link cannot be made). On each model's own reply the stock head drafts as many tokens a pass
  for it as for the stock model ([docs/qwen4-35b.md](docs/qwen4-35b.md#11-swift-qwen4-35b-a3b),
  [results/swift.md](results/swift.md)). The default stays UD-IQ4_XS.
- **A part two files share says so on the Models screen.** A file here whose part is one file with another file's
  (a hard link) says which part, with which file, and what **Delete** frees, since the part stays for the other file;
  the folder's total counts it once (it counted it for each file). **Download**'s title says what is linked rather than
  fetched.
- **`keyhole-cli pull --json`: a download's progress for a program** (issue #22). One JSON object a line on standard
  output and nothing else there: first every file the pull covers, the extras and each part of a file included, with
  its exact bytes, what is here already and what is still to come; then each file's `downloading`, `checking` and
  `making`, about every 0.5 s while bytes move; a `file_done` for each file (here already, downloaded, linked or made);
  and `done` or `error` last, with the exit status. Every line from the first to `done` carries the files finished and
  the bytes here, of all of them. A download that goes on from its part counts from there. Without
  the flag the lines on standard error stay as they were, those into a pipe every 2 s instead of every 10, and a pull
  also says which of the extras it uses are here already
  ([docs/other-tools.md](docs/other-tools.md#the-progress-of-a-pull-as-json-lines)).
- **Tune for this card, in the app.** The Start page has one small line under the file chosen, for every card a tune
  covers: **Tune for this card**, which opens Settings at the card **This card** with its **Tune** button ready, and the
  card's state for the file (tuned on a date; checked, the defaults best; built-in shapes for its family; not tuned yet;
  unverified since the driver changed, the last two marked); a card of a family whose shapes are built in may tune too,
  and nothing pops up. Settings has **Tune this card** for every card: the state in one line (built-in,
  tuned on a date with its gains, checked, unverified, not tuned), **Tune**, **Re-check** and **Forget**. The state is
  the engine's: the running engine's `tune`, else `engine inspect` of each of Qwen4-35B-A3B's files here. A tune runs as
  Measure this PC does: the engine stopped first and started again after, the rig held, one line of progress with
  **Stop** (nothing changes), then the verdict in a sentence and **Share on GitHub**, a filled-in issue under the new
  "Tune result" template (the card and its PCI numbers, its driver, the system, the file, the verdict, the shapes kept;
  every absolute path in the engine's words put as a stand-in, no name). Refused at once while another job holds the rig,
  and on a laptop's battery (on Linux a wireless mouse's battery does not count, a USB-C charger does); the progress is
  written in place, so a field being typed in keeps its text ([docs/app.md](docs/app.md#tune-for-this-card)).
- **Tune for this card, in `keyhole-cli`.** `keyhole-cli tune [NAME]` runs the engine's tune of a file with its drafting
  head, warm-up and switches as a start takes them, at a context of 32,768 (without NAME, the file the app would
  start): with the engine stopped (refused while one answers or another job holds the rig, and on a laptop's battery),
  its progress on standard error or, with `--json`, the engine's lines passed through as they are, and each failure of
  its own (a refusal, a file not here, an engine that ended without saying why) as an `error` line too; `--check` and
  `--forget` as the engine's; `--share` prints the run's report and the link that opens GitHub's form for a new issue
  with it, under a new "Tune result" template. `keyhole-cli serve` passes the engine's `tune:` line through as it is
  ([docs/other-tools.md](docs/other-tools.md#a-program-that-starts-the-engine-itself)).
- **Measure this PC says which kernel shapes ran**: its report has a line "Kernel shapes" (this card's own tune, the
  defaults a tune found best, the card family's built-in set, or the defaults with the reason the load gave), so that
  shared numbers compare.

### The engine (`engine/`)

- **A prompt read up to 21% faster on AMD's cards, with the same bits.** A long piece's fixed products on the matrix units
  in kernels placed for their threads (`engine/src/mma/placed.rs`, each product in its own shape; `KEYHOLE_MMA_PLACED=0`:
  the kernels before); UD-IQ4_XS's experts by expert a thread a row, a row's sums in eight parts, every pair's input read
  once a subgroup (`engine/src/kquant_many.rs`, AMD's cards; `KEYHOLE_KQ_MANY=0`: the kernels before), and the balance of
  a long piece's RAM experts priced for it; each piece's CPU sums written straight into VRAM, its next layer's guesses
  left out where RAM holds every expert they would ask for, the drafting head's n-gram rows decoded over the pool; the
  linear attention's convolution of a long piece a thread a channel and position; the delta rule's walk and prep without
  the register and workgroup-memory cliffs that held a quarter of their workgroups back. On the RX 7900 GRE against the
  engine before them, back to back: 100,000 tokens at a context of 131,072 at 1,857 tok/s for 1,532 to 1,548 (+20 to
  +21%), 50,000 session-shaped tokens at the app's 262,144 +19.4%, the 1,354-token code prompt +11.8%, a tool's result
  in pieces of 150 and 300 +4.9 and +4.5%, UD-Q5_K_M's long read +7.7%; writing as before; every gate's hash as before
  ([results/qwen-read.md](results/qwen-read.md#the-four-sections-of-2026-12-19-together)).
- **`engine inspect --json` says the tune file's entry** (`tune_entry`: the entry of this card and model that the load's
  rule finds, its date, driver, verdict and shapes as the file holds them) and whether a tune covers the file at all
  (`tune_covers`), beside the state it said (`tune`): the app's account of a tune comes from them.
- **Tune for this card: `keyhole-engine tune MODEL`.** A card's fastest kernel shapes differ by card and driver (an
  RTX 3090 wrote 41 to 60% faster with its own than with the RX 7900 GRE's). A load now takes, in order: this card's
  tune of the model from the tune file, a built-in set by the card's PCI device (the RX 7900 GRE's family, the RTX
  3090's), its maker's set, or the kernels as built; the shapes are a value of the loaded model, no longer of the
  process. `tune` searches the kernels that make most of the GPU's time (the search moved from `kbench writes`, `reads`
  and `kqwide` into the engine, which kbench now calls), then loads the model with the defaults and the proposals and
  runs a fixed session on the GPU's clock: every third piece of its prompts read by the defaults, the proposals and the
  defaults again from the same position, the reply's passes by the three in turn. Writing and reading are each kept
  where the gain less its noise (the half width of its interval, from the runs' own spread) is 2% or more, and settled
  as no gain where the gain and its noise come to less than 2%; where a part is neither, the session goes on a round
  at a time until both are decided (at most four times its rounds, or three minutes), and only a part still undecided
  then leaves the file as it was ("could not tell"). The session's tokens and every layer's numbers must be the same
  under both. `--check` judges a saved tune again after a
  driver update, `--forget` drops it, `--json` says the progress as JSON lines. On the RX 7900 GRE a run took 57 s and
  found the defaults best (writing -0.1%, reading -1.4%, the noise 0.3% and 0.4%); judged against the kernels as built,
  AMD's sets saved 7.0% of writing's GPU time and 10.4% of reading's ([results/tune.md](results/tune.md)). Where a card
  has no built-in set and no tune of the model, or its tune was made with another driver or other defaults, the load
  says so in one line and `engine inspect` as a warning (only for the files a tune covers: Qwen4-35B-A3B's in K-quants
  or IQ4_XS); `GET /health` and `/v1/models` say `"tune"`. `KEYHOLE_TUNED=0` leaves the file out
  ([docs/setup.md](docs/setup.md#tune-for-this-card)). A new tune's first load runs a piece, a short run and a pass with
  it before its crash marker goes, so that a tune whose kernels end the process stays off by itself. The search's time
  is bounded (`--search-s`, 240 s), a card with too little free memory is told so first, a stop (Ctrl+C, SIGTERM or the
  stop file) reaches the process that runs and changes nothing, and the tune's processes end with it. Stood in for on
  this PC as a card of no known family, and as one whose defaults are the kernels as built (where the tune kept 37
  shapes: writing +6.9%, reading +9.6%), and run on UD-Q4_K_M's several packings. The gates print what they printed.
- **Tune for this card covers the placed kernels and the experts by expert.** The shapes of AMD's placed kernels for a
  long piece's fixed products, and those of kquant_many's experts by expert, are two more parts of a card's set: the
  RX 7900 GRE's family and AMD's set hold the shapes chosen on that card, so a load without a tune takes what it took
  (the gates print what they printed; a read of 100,000 tokens 1,867 tok/s for main's 1,870, the mean of two orders),
  and `tune` searches them on any AMD card, by kind of product for the placed kernels. `KEYHOLE_MMA_PLACED` and
  `KEYHOLE_KQ_MANY` give their parts where set. The placed kernels run only in pieces of 512 positions or more, so where
  their shapes are proposed the verdict's session also reads its prompts in pieces of 677, judged apart as long pieces
  (`long` and `long_extensions` in the `verdict` line); the experts by expert are judged with reading. On the RX 7900
  GRE a tune took 56 s and found the defaults best (writing -0.0%, reading +0.6%, the noise 0.3% and 0.4%): no placed
  shape beat this card's, and kquant_many's `/alt8` for gate and up was proposed and not kept
  ([results/tune.md](results/tune.md), [docs/setup.md](docs/setup.md#tune-for-this-card)).
- **Fewer GPU resets on Linux when the card fills during a pass.** amdgpu could evict one of the engine's buffers while
  its GPU work waited for the CPU, and reset the GPU after 10 s (`ring gfx_0.0.0 timeout`); the engine then spun on a
  core. On Linux the VRAM budget now counts the memory amdgpu moved out of VRAM for other programs (a load right after
  another program had read a budget of 17.10 GB on a 16 GB card, and wrote 73 to 85 tokens a second for 210), checking
  runs of up to 8 positions have their commands made ahead (3 elsewhere), and 0.4 GB is kept beside the spare for the
  engine's own growth (`KEYHOLE_GROWTH_GB`; 1.5% of the writing beside a light desktop). An event the GPU has not set
  for 30 s now ends the engine with one line (`KEYHOLE_GPU_WAIT_S`, 0: forever), on every system. On an RX 9070 XT
  under a test that took 3 GB beside the engine, 1 run in 12 reset where 4 in 10 had; the gates give the same bits
  ([results/linux-gpu-reset.md](results/linux-gpu-reset.md), [docs/setup.md](docs/setup.md)). Contributed by Sharkjpg
  (pull request #23).
- **An earlier release of Qwen4-35B-A3B's drafting head is said at the load.** A head file with the size of unsloth's
  release of 2026-12-07, or of its 4-bit copy, and other bytes is the release before, which drafted 2.62 tokens a pass
  for 4.21 on the code reply on an RX 9070 XT (issue #24): `run`, `serve`, `chat` and `engine inspect` now say so, as
  the app's Models screen did. The check reads the first 64 KiB of each tensor, 0.16 s for both heads here.

## 0.1.20 (2026-12-19)

For Windows and Linux.

### The app (`app/`)

- **Qwen4-35B-A3B's UD-IQ4_XS is the default, and nothing is settled before a file is chosen.** The first open settled
  the context and the RAM from Flash-Next's file, the default then, before any file was downloaded, and kept them for
  every file started after: 21 GB of RAM locked on a PC of 32 GB with a 16 GB card, where UD-IQ4_XS takes 14, and a
  context of 65,536 on an 8 GB card, where 49,152 fits. The default mode is now UD-IQ4_XS, exact, first on the Models
  screen and in the Start page's list; a mode chosen before stays chosen. The context and the RAM stay "auto" until you
  set them, each start reckoning them from its own file, and the settings an earlier version settled so are put back
  to auto once ([docs/app.md](docs/app.md), "Defaults from this PC").
- **What to do when the engine stops.** Where the engine's last words name a cause the app knows, the Start page says
  what to do before them: out of the GPU's memory ("VRAM for experts" at a figure 1 GB under what the experts took), the
  GPU lost to a driver's reset, a file that is not the model's or is damaged, RAM refused, no Vulkan GPU found; with
  **Open the log**. The Engine screen's log card has **Open the logs**. Where the app's last run ended without closing,
  the next start says so with **Open the log**, and the host's log writes your home folder as `~`
  ([docs/app.md](docs/app.md), "The Start page").
- **The look at this PC says what stops a start.** The RAM line is the RAM the next start locks (the setting, or this
  PC's figure for the file), not a fixed 24 GB; new lines say the GPU the engine finds through Vulkan and the CPU's
  AVX-512 or AVX2; on Linux the render node's rights, RLIMIT_MEMLOCK and the Vulkan loader; what other programs hold of
  the GPU is read through the engine, by Windows' counters' English names, so a Windows in another language says it too
  ([docs/app.md](docs/app.md), "Models").
- **An integrated GPU that holds every expert locks little RAM.** Its memory is the PC's RAM and the engine's budget of
  it is its size (not the part the BIOS sets aside, on Windows too); where it holds every expert a start locks only what
  the load needs beside them (2 GB of UD-IQ4_XS at 131,072 on a Radeon 890M with 96 GB, where 0.1.19 locked 8 and
  0.1.18 19), and "Measure this PC"'s report names that budget. Not yet run on such a PC ([docs/setup.md](docs/setup.md)).
- **Measure this PC says why.** A verdict above the numbers names the main limit on this PC's writing (the GPU itself,
  the CPU's experts, the drive's reads, or the GPU's memory overfull beside other programs') and one change where the
  numbers back one (other programs' VRAM, **VRAM for experts, at most**, **RAM for experts**); **Where the time goes**,
  folded under them and in the shared report, gives each run's token on the CPU's clock, where the experts' picks came
  from, the drive's rate, the VRAM other programs held, the matrix units and the kernels' shapes, all from what the same
  two runs print (no run added; `KEYHOLE_TIMES` stays off, as it cost a read 1.6 to 2.4%). Each result is kept beside the
  settings, and the card says what the last one gave and what changed since: a new driver or app version shows at once.
  The engine's load says why the matrix units are not taken on any card that does not offer them.
- **The Settings screen, easier to read.** The groups most used come first (MCP servers, Chat, Memory, Files and port,
  Replies, Window, Updates); Exact mode, Making room, Never waiting and the further switches are folded under
  **Advanced**, open while one of their settings is changed, and the filter finds settings there too. Group names are a
  step larger and brighter, a setting's name is in the text's colour and medium weight, and what it does shows its first
  sentence whole, the rest on **more** (by mouse or keyboard), where two lines were cut short before. A row that waits
  for the engine's next start has a **next start** tag, so the screen's head says it in one line; a changed row has a
  mark in the accent, its default and its own **reset**. Fields end at one edge with their units after them, numbers to
  the right, every field and switch has a visible focus ring, and the cards stand in two columns only where the screen
  is wide. No setting changed its meaning, default or rule. At the window's first size with the engine's panel open, the
  screen is 1,701 pixels tall where it was 2,198, with nothing under Advanced changed ([docs/app.md](docs/app.md),
  "Settings").
- **The app survives the drive.** A start that fails inside the app (the settings' file refused by an antivirus or a
  backup program, a full drive, the engine's log that cannot be opened) says the error's words on the Start page and
  frees the rig; before, the app's host ended, and the page said only that it was gone. A failure that nothing waits for
  is a line of `app.log`, and the app goes on. A download whose drive takes no more of it (full, gone in the middle, a
  FAT32 drive past 4 GB) ends with the drive's own code, its part kept for the next start; before, it ended the app and
  `keyhole-cli pull`. A conversation that cannot be saved is a note in it, once, and the turn ends as it would; before,
  the app stayed busy until it was closed, refusing every message, Stop and New conversation
  ([docs/app.md](docs/app.md), "The Start page", "Models", "A conversation").
- **Nothing lost to an unplugged drive or a damaged settings file.** A folder or a file the settings name that is not
  there when the app opens (the models' folder, the working folder, a LoRA adapter on a drive not plugged in) stays the
  setting, marked **not there** on the page, and nothing is downloaded, made or started in its place; before, it went
  back to its default, and the next downloads went to Keyhole's own drive. A settings file that is damaged, of a later
  version, or holds a value this version does not take is kept as it was beside it (`settings.json.bad`, or
  `settings.json.v3`) before anything is written over it, a later version's settings this version knows are read, and
  the Start page says so; before, every setting went back to its default and the file was written over at the next
  change. Every write of the settings is flushed to the drive before it takes the file's name ([docs/app.md](docs/app.md),
  "Settings").
- **One downloader a file.** The app and `keyhole-cli pull` downloading the same file wrote one part twice, and the next
  start deleted it after a message that promised to go on from it. A shard's part is now held by its downloader
  (`NAME.part.lock`, with its process id): the other is refused with that id, and so are its Cancel and Delete of the
  file ([docs/app.md](docs/app.md), "Models").
- **A damaged conversation is refused, not half opened.** A conversation's file that is not in the form the app writes
  is not opened, the app says so, and the file stays as it is; before, opening one answered with an internal error, or
  opened it and a message sent there was shown but never sent.
- **MCP servers, several at once.** The setting **MCP servers** is a card of its own on the Settings screen: each server
  switched on or off, starting at once and ending at once, its tools offered from the next message. They come from the
  app's own list (a server added by a form, or by the `{"mcpServers": {...}}` snippet pasted from its README; kept beside
  the settings, keys in variables and headers whose values the page never sees), Claude Code's servers for the working
  folder, and its own; `${VAR}` and `${VAR:-default}` are expanded as Claude Code expands them. A server may be a
  program or a server on the web, by streamable HTTP with its headers or by the older SSE; signing in (OAuth) is not
  offered. Each row says how the server stands (starting, ready with its tools, failed with why, ended), lists its
  tools, and starts it again. The servers' tools are offered as they are while together they fit a tenth of the context
  (24,000 to 100,000 characters), the smallest first; the rest through one search across servers
  (`mcp__keyhole__find_tools`, `describe_tool`, `call_tool`), which names each tool's server. A server that fails or is
  slow leaves the others and the message alone. The client speaks the protocol's revision 2026-07-28 to a server that
  answers `server/discover`, and the hello of 2024-11-05 to 2025-11-25 otherwise; a server's changed list is taken at
  once; a picture from a call reaches a model that sees pictures. A call is asked as before, and may now be allowed for
  that tool in this chat, or always (Settings, **MCP servers**, takes it back). **Open in Claude Code** and
  `KEYHOLE_MCP=a,b,c` give Claude Code the same servers, one `app/mcp.mjs serve` each ([docs/app.md](docs/app.md), "MCP
  servers"; [docs/limits.md](docs/limits.md), "MCP servers").
- **Other devices on the network, switched on where their address is, and at once.** The Engine screen's card **Use it
  from other programs** has the setting's switch, with a line of what it does, and the engine that runs takes it at
  once, the model loaded and the conversation's context kept (`POST /keyhole/lan` below): the card shows the address and
  the key as soon as it is on, and a new key counts at once too. The switch stays on the Settings screen
  ([docs/other-tools.md](docs/other-tools.md), "From another device on the network").
- **Other devices follow this PC's addresses, and not a VPN's.** While the switch is on, the app looks at this PC's
  network addresses every 3 seconds and gives the engine that runs the new ones as they change (another Wi-Fi, a new
  address from the router, a cable plugged in or out), with no start; before, other devices were shut out after such a
  change until the switch was turned off and on. They are let in on the addresses of a home or office network alone (a
  private address, of an adapter that is neither a VPN's nor a virtual machine's: not Hyper-V's or WSL's, VirtualBox's,
  VMware's, Docker's, WireGuard's, Tailscale's or OpenVPN's), where before every address of the PC was opened, a VPN's
  included, and with a VPN up the address shown could be the VPN's. Under the switch, the card says the addresses they
  are let in at, each with its adapter's name, and those left closed, with why ([docs/other-tools.md](docs/other-tools.md),
  "From another device on the network"). The Start page's card has **On another device** too, before a start: the
  address and the key the engine will have, with the word that other devices can use them once it runs.
- **Changed settings say what changed, and restart at once.** Where settings changed since the engine started, the line
  that says so names each, from what to what ("Drafts a pass: 3 → 5"), with **Restart now**, which starts the engine
  again with them and the same model and mode; before, it led to the Start page, which did not say what had changed.
- **Use it from other programs open, and on the Start page too.** The card is open until folded, and the Start page has
  it as well, for the engine it will start. The Start page's **Use own model** is folded until opened, unless a model of
  one's own was saved. A block of code with a scroll of its own (OpenCode's file) keeps its scroll while the screen is
  drawn again twice a second, and scrolling it holds the drawing, as scrolling the screen does; before, it jumped back
  to its top.
- **The live figures twice a second.** The side panel's and the Engine screen's graphs of the GPU's, the CPU's and the
  drives' loads, the engine's VRAM and RAM, and the speed of the reply being written now change every 0.5 s, Task
  Manager's fastest pace, where the graphs took a second and the memory 5 s; a graph still shows the last minute. The
  same counters as before, so the same numbers as Task Manager, read in place by the engine's own `watch` at below-normal
  priority: a quarter of a second of the CPU when it starts and about 1 ms a second after, where the `typeperf` and
  `tasklist` runs it replaces took 50 ms a second ([docs/app.md](docs/app.md), "The side panel"). On Linux the kernel's
  files, at the same pace.
- **The folded left bar works on every screen.** The top bar's fold, the places' signs, New chat and the button at the
  bar's foot work on the Engine, Models and Settings screens as in the chat; before, they did nothing there. Where a
  screen shows no engine's panel, the right bar's fold waits.
- **The Settings place's sign is a gear.** Its rays read as a sun in the folded bar.
- **Measure this PC says what it is doing.** Each run's line says whether the engine is loading the model or reading and
  writing, with the seconds that has taken; before, the second run said it read the tool's result while the model was
  still loading, and its words stood still until it ended. The measurement is the same.
- **No word of the drive's speed as a fault, and no Write anew.** The Engine screen shows the drive's rate at a load as a
  plain figure, no longer in red below 4 GB/s, and the Models screen's **Write anew** is gone (`bash refresh.sh WORD`
  still writes a word's files anew from a terminal: [docs/setup.md](docs/setup.md), step 4).
- **No note that the GPU has no memory it does not cache.** Every card without `VK_AMD_device_coherent_memory`, NVIDIA's
  among them, showed it on the Engine screen, and nothing could be done about it; the engine's log keeps its line.
- **The notice of a new release has no Download button.** A small line under it leads to the release's page, the one way
  in a folder that is not a release's; it goes while an update is under way or waits for its restart.
- **The tools do what was asked, and no more.** Each fix has a check that failed before it (`app/tests/host.mjs`,
  `skills.mjs`, `page.mjs`):
  - a skill of the working folder that is a link to a file outside its `.claude/skills` is passed over. The model loads
    a skill without asking, while a Read of that file is asked: a repository's skill linked to `~/.ssh/id_rsa` put the
    key before the model unasked. The person's own skills may still be links;
  - Edit, and Write's mode "append", leave a file that is not UTF-8 (Windows-1252, UTF-16) as it is and tell the model
    to ask. One Edit of one line of such a file turned every character of it that is not ASCII into `�`, with no undo;
  - the content of a refused Write is kept for a file of its name, in its own conversation, and for no other: it went
    into the next empty file made (an empty `__init__.py`);
  - a read outside the folder shows the file's whole path, and where a link on the way leads, and **Allow reading in
    ... for the session** names the folder whole; there is none for a folder too wide (the home folder, a drive,
    Windows', where programs keep their settings), and the question says why. A read of `~/.gitconfig` offered "Allow
    reading in NAME for the session", which freed the whole home folder;
  - a working folder where programs keep their settings (`%APPDATA%`, `%LOCALAPPDATA%` and Keyhole's own folder there,
    or one that holds them; `~/.config` and `~/.local/share` on Linux) is wide: each read and write there is asked;
  - Glob, the preview's probe of a page and Show's look for files named from a site's root take time in proportion to
    what they read. A pattern of 14 stars over a name of 44 characters, and the probe of a page of 1 MB of tags not
    closed, each take under a millisecond on the reference PC, where neither had ended after 20 s and either held the
    app, Stop included (`app/tests/host.mjs` checks each against a second). A pattern of Glob has 256 characters at most;
  - Read reads only a file that is one: a FIFO, a named pipe or a device held the app until something wrote to it.
- **A dev server's Stop ends it.** A server started from the preview pane outlived its **Stop** and the app's quit on
  Windows, with npm, and held its port, so the next start found the port taken: Git's bash handed `npm run dev` to a
  process of its own that the stop no longer found. It now runs as the model's commands run, and its Stop and the quit end
  it with all it started; the app ends only once they have.
- **Closing the window while Claude Code's terminal is open keeps the engine.** `Keyhole.exe` ended its host 30 s after
  its window closed, and the engine with it, though Claude Code still used it. It now waits for as long as that terminal
  is open, then the engine is stopped as at any close; Keyhole started again meanwhile says why it does not open
  ([docs/app.md](docs/app.md), "Claude Code").
- **Measure this PC's engine is asked to stop.** Its Stop, the window closed or a restart ended its engine in the middle
  of its GPU work, where an engine so ended had Windows reset the GPU 2 times in 4 ([docs/limits.md](docs/limits.md), "End
  an engine through its script"); it is now asked first, through its stop file, as the app's engine is. A host that is
  gone no longer leaves a measurement or a model file's make running on Linux, or the rig held until the next start
  notices: a watcher ends their engine and frees the rig.
- **The rig's lock knows a holder by when its process began.** A lock left by a process that ended without freeing it
  was kept for 12 minutes after a reboot when another process had its id; the lock's line now holds when its holder
  began, and a holder whose id another process has is taken for gone.
- **More checks on every change.** The host's, the tools' for Claude Code, Look's, the preview pane's and the page's
  checks run on GitHub's machines too, on Windows and Linux, each to its end whatever an earlier one did; the check of
  the window's link to its host makes no request outside the PC, and shows it.

### The engine (`engine/`)

- **Wrong inputs are said before the load, in words.** `serve` and `chat` read and check every flag before anything
  loads (`--vision` without a file, `--picture-tokens x`, `--shed many`, `--batch big`, `--head` with nothing after it...),
  the model file's settings and every tensor the load reads in a packing it reads (`engine/src/qwen4/shape.rs`), its
  tokenizer's pre-tokenizer and the chat format's special tokens, the warm-up trace against the model, and the vision
  file's header: each ends the start in under 0.2 s with the file or flag named, where some ended after 11 to 12 s of
  loading and others in a panic ("index out of bounds", "the warm-up trace is from another model"). `engine inspect`
  makes the same checks, with `--warm FILE` and serve's flags. The VRAM that cannot hold a context's keys is an error,
  not a panic.
- **A lost GPU is one line.** Where the driver resets the GPU while the engine runs, the engine ends with `error: the GPU
  stopped answering (ERROR_DEVICE_LOST) while ...: the driver reset it. Start the engine again`, where it ended on a
  panic's "reading an event: ERROR_DEVICE_LOST".
- **`keyhole-engine gpu`** also says the CPU kernels' path (`simd`: `avx512`, `avx2` or `scalar`), and where no GPU can
  be had prints `{"error": ..., "simd": ...}` with status 1. **`keyhole-engine watch --users`**: every process's
  dedicated VRAM, one JSON line, by Windows' counters' English names.
- **`POST /keyhole/lan`**, from this PC's own programs alone: `{"key": KEY, "at": [ADDRESS, ...]}` lets the network's
  other devices in with KEY on each ADDRESS of this PC at the engine's port, and on no other, while it runs; sent again
  with other addresses, it closes those no longer named and opens the new ones; without `"at"`, the addresses stay; a
  KEY of "" shuts them out again and closes what was opened for them (`engine/src/server/door.rs`). Its answer names the
  addresses they are let in on and those that could not be opened, with why. The log says neither the key nor an address.
- **`KEYHOLE_LAN_AT`**: with `KEYHOLE_LAN_KEY`, the addresses of this PC (separated by commas) that other devices are let
  in on; a connection to another address of the PC is closed unread. The app sets it to the addresses of the home or
  office network; unset, every address of the PC, as before ([docs/setup.md](docs/setup.md)).
- **`keyhole-engine watch PID [EVERY_MS]`**: what a process puts on the PC and holds of it (the GPU's load by it, the
  CPU's, the drives' reads, its working set, its VRAM and the card's), a line of JSON every 500 ms, from Windows'
  performance counters, until the process ends or the command's input closes (`engine/src/cli/watch.rs`). A reply being
  written is said in the log twice a second (`now ID: written N in T s`, its seconds to the hundredth). Nothing a model
  computes changes.
- **`kbench` on Linux.** The five benchmarks that find a card's fastest kernel shapes, `kbench card`, `mma wide`,
  `kqwide`, `reads` and `writes`, build and run on Linux as on Windows; the others stay Windows' only. Built for Linux,
  not yet run there on a GPU.
- **A long prompt's products on NVIDIA's matrix units, by default**, with the arithmetic of AMD's, so that every output
  has their bits: int8 by int8 products of 16 × 16 × 32 in subgroups of 32, which every NVIDIA driver lists
  (`engine/src/mma.rs`, `mma::Units`). They are taken at the load only once one product of every kind has given every
  output the CPU's bits (`engine/src/mma/check.rs`, 17 ms on an RTX 3070 Laptop GPU); on any other bits they stay off and
  the load says why. On that laptop a text of 8,192 tokens read at 549.53 and 550.67 tok/s with them for 391.90 without, and on
  an RTX 3090 at 1,302.31 and 1,314.45 for 687.60, every read the same numbers where the same experts are in VRAM, and the two
  cards' bits the same as each other's. A run's products take them from 512 positions on, the
  experts by expert (UD-IQ4_XS's too) in pieces from 1,024 on (`KEYHOLE_MMA_MANY_FROM`); `KEYHOLE_MMA=0` keeps them off,
  `KEYHOLE_MMA_SHAPE` and `KEYHOLE_MMA_MANY` give their workgroups' shapes. The first load after the update compiles their
  kernels once, some 12 s more on the laptop. AMD's kernels are the same to the word, and every gate prints its hash.
  `kbench mma exact` holds every kind of the units' kernel against the CPU's arithmetic bit for bit; `kbench mma read`,
  `shapes` and `parts` time them against a read's kernels and by their parts ([results/qwen-read.md](results/qwen-read.md),
  "A long piece's products on NVIDIA's matrix units").
- **A call whose arguments are not a JSON object is rendered, not refused.** A call the reply's limit cut, sent back as it
  was written, or arguments a client keeps as `""`, render as a call with no parameters, as both models' templates
  render `""`. After an engine's start, or once another conversation had taken the context, such a call had every later
  request of its conversation refused with 400 (`engine/src/qwen/template.rs`; [results/client.md](results/client.md),
  "Requests the server should not hold whole").
- **What a request makes the engine hold is bounded.** A body grows as it comes, where room for all a head announced was
  made at once: six connections that announced 500 MB each and sent 1 MB took 2,867 MB of RAM, and take 4 MB. The
  bodies held at once (being read, waiting, with the model) may come to 1 GiB, and eight are read at once; a request
  past either gets 503 and may be sent again. A body of more JSON values than eight for each of the context's tokens is
  refused as the parser reaches the bound (16 million zeros in an ignored member took 944 MB), and a conversation of
  more text than a prompt of the context could hold is refused before it is tokenized, in the words on which Claude
  Code shortens a conversation. Tokenizing holds no piece of a text as a string of its own: a count of 10 MB of digits
  takes 200 MB where it took 810 (`engine/src/server/http.rs`, `json.rs`, `tokenizer.rs`).
- **An error of the engine in the middle of a reply ends it in the API's words**: a stream with an error event and its end
  (`data: {"error": ...}` and `data: [DONE]` in OpenAI's API, `event: error` in Anthropic's), a reply that does not
  stream with a 500, and the context is read whole at the next request. Before, a stream stopped in the middle and a
  request that did not stream got no answer.
- **Calls' ids differ from one start of the engine to the next** (`call_3f9a1c2b_1_0`, `toolu_3f9a1c2b_1_0`): they
  began again at `toolu_1_0`, and a conversation that went on after a start held two calls of one id.
- **A picture sent several times in one request is decoded and encoded once**: four copies of a picture of 1,600 x 1,200
  took 3.25 s where they took 4.65. A picture with a side of 0, which the decoder off Windows could give, is one that
  could not be read, where it made the engine ask for 2^64 bytes.
- **The log has a line for every refused request of chat completions and of counts** (kinds and counts, no text), and
  plainer words for a vision file or a drafting head given as the model; `engine inspect` on a file it cannot read no
  longer heads its lines with "(,  GB)".

## 0.1.19 (2026-12-18)

For Windows and Linux.

### The engine (`engine/`)

- **Other devices on the network, with a key.** With `KEYHOLE_LAN_KEY` set, `engine serve` also answers programs on the
  network's other devices that send that key as their API key; the others get 401. Off unless set, and this PC's programs
  need no key, as before ([docs/other-tools.md](docs/other-tools.md), "From another device on the network";
  [SECURITY.md](SECURITY.md)).
- **A streamed reply of OpenAI's API says that it is alive** every few seconds while a long prompt is read (a comment,
  which clients skip), as Anthropic's did already: a proxy or forwarder between ended connections that said nothing for a
  minute.
- **Writing is faster with unsloth's files, the text the same.** The kernels of the experts in VRAM now come in the shape a card
  computes fastest for each packing: on the RX 7900 GRE UD-IQ4_XS writes 228.6 tokens a second for 224.0, UD-Q5_K_M 202.0 for
  197.2 and UD-Q4_K_M 253.9 for 250.2 ([results/kernels-kq.md](results/kernels-kq.md), "By card and packing"). On an RTX 3090
  gate and up of a layer's eight experts take 18.4 µs for 27.0, and down 12.0 for 16.4.
- **An NVIDIA card is no longer filled past what it holds.** Windows' driver there gives each program a budget that leaves out
  about half of what the others hold: on an RTX 3090 the engine asked for 1.1 GB too much, and reads fell to 189 tokens a second
  for 451. The engine counts the other programs' memory itself now ([docs/setup.md](docs/setup.md)).
- **Writing is faster again on AMD's cards, the text the same.** A written token's own kernels (the fixed products, the mixers'
  up step, the shared expert, the attention) take the shapes measured fastest on the RX 7900 GRE over unsloth's six files: 1,500
  tokens of UD-IQ4_XS at 236.1 tokens a second for 221.9, UD-Q4_K_M at 275.1 for 254.2 ([results/kernels-kq.md](results/kernels-kq.md),
  "A written token's kernels in shapes of their own"). `KEYHOLE_STEP_SHAPES=0`: as built.
- **Short reads are faster on AMD's cards.** A read's products and its experts by expert compute several rows from each fetch of
  their input: after a reply, a tool's result of 180 tokens was read in 218 ms for 284, one of 330 in 350 for 431; longer ones as
  before ([results/kernels-kq.md](results/kernels-kq.md), "A read's kernels with several rows from each fetch"). `KEYHOLE_READ_SHAPES=0`:
  as built.
- **NVIDIA's cards take their own kernels.** The shapes measured fastest on an RTX 3090 for a written token's kernels and a read's,
  with the card's subgroup operations on (`KEYHOLE_SUBGROUPS=0`: off). There 1,500 tokens were written at 245.5 and 249.2 tokens
  a second for 174.5 and 155.6, a text in pieces of 300 read at 887 for 494 and 8,192 tokens at 1,140 for 433, the text the same
  as on the RX 7900 GRE ([results/rtx3090.md](results/rtx3090.md)).
- **A card's own shapes, measured on it.** `kbench writes MODEL HEAD` and `kbench reads MODEL` time every shape of those kernels
  on the model's own matrices, each checked for the bits as built, and print the set that is fastest on that card, for
  `KEYHOLE_STEP_SHAPES` and `KEYHOLE_READ_SHAPES`. `kbench watch` says, twice a second beside a run, how much of the card's memory
  the engine and all other programs hold, and how busy they keep it.

### The app (`app/`)

- The setting **Other devices on the network** (off) makes the key; the Engine screen's "Use it from other programs" then has
  each program's settings for another device, with this PC's address and the key. `keyhole-cli serve NAME --lan` does the
  same without the window.
- **Linux: an integrated GPU's memory is read right.** The kernel names only the part of RAM the BIOS set aside for it, so a
  Radeon 890M in a PC with 96 GB counted as a card with 1 GB: too much RAM was locked and the context stayed at 32,768. The app asks
  the engine now, and Automatic means 8 GB and 131,072 tokens there.

## 0.1.18 (2026-12-17, a preview for Linux)

A pre-release with a file for Linux alone. On Windows 0.1.17 stays the latest; the changes below that are Windows' too
come with its next release.

### The engine (`engine/`)

- **A checkpoint stays where prompts part.** A program that sends one long start with many endings (a template's rules,
  then a case) had the start read again with every request. From the third such request on the read goes on from where
  they part: twelve requests with 1,445 tokens in common took 22.8 and 23.6 s for 30.4 and 31.5 on the reference PC, the
  replies the same ([results/park.md](results/park.md)). Contributed by Kyszi (pull request #16). Off Windows a
  conversation is also parked on the CPU pool's threads, and `KEYHOLE_POOL_PIN=1` takes Linux's numbering of a core's
  two threads.

### The app (`app/`)

- **An update leaves the models' folder as it is**, the release's note in it too. The folder may be a link to another
  drive, where no file can be moved to: the update failed there and was undone.

### Linux, a preview ([docs/linux-app.md](docs/linux-app.md))

The port was contributed by Sharkjpg and edfriedman1996 (pull request #16).

- **The engine on Linux**, with its server and `keyhole-cli`. The store's memory is mmap and mlock there, its reads are
  O_DIRECT where the file system takes it, a stop is SIGINT or SIGTERM asked the same way Ctrl+C asks, and a CPU adapter
  is never taken for a GPU (`docs/setup.md`, "Linux"). Run on an RX 9070 XT and a Radeon 890M
  ([results/linux.md](results/linux.md)).
- **Pictures on Linux.** Off Windows a picture is decoded by the `image` crate (PNG, JPEG, GIF, WebP, BMP; TIFF, which
  Windows' decoder reads, is refused by name). PNG, GIF, BMP and lossless WebP give the file's pixels as Windows' decoder
  does; a JPEG's may differ from it by a few values, and the model's words about it with them.
- **The app on Linux**: its own window on WebKitGTK 4.1 (`app/native`, built as `Keyhole`), the host's Windows-only parts
  given Linux counterparts (this PC's figures from `/sys` and `/proc`, `app/pc-linux.mjs`; the folder chooser by zenity or
  kdialog; the terminal for Claude Code), settings and conversations under `$XDG_DATA_HOME`, and a release as a `.tar.gz`
  folder with its own Node.js (`node app/release/pack-linux.mjs`, `install-desktop.sh` for the desktop's menu). Its
  limits: `docs/linux-app.md`, "Known limits".
- **The update in one click on Linux too**: a later release is offered on the Start page, downloaded, checked by its
  SHA-256 and put in place in the same folder at the restart, as on Windows. The app there asks for the newest
  releases, pre-releases too, and takes the latest that has a file for Linux ([docs/app.md](docs/app.md#updates)).
- **The window shows what the app says at once.** WebKitGTK 2.52 gave the page the end of an event only once the next one
  came, and not at all where none followed: an update stayed at "Unpacking" after it was ready. Of an event of 1,000
  bytes the first 123 came at once and the others 0.4 s later, with the next. The host sends a blank line 15 ms after
  its events there, and the page has each event whole within 20 ms.

## 0.1.17 (2026-12-17)

### The engine (`engine/`)

- **`GET /health`, and the model list, answered while a reply is written.** The server took one connection at a time, so a
  program that only asked which model is served waited for the reply's end. Each connection is now read on a thread of its
  own (`server/door.rs`): asked every 100 ms during a read of 12,307 tokens and a reply of 600, both addresses gave 188
  answers, the slowest after 2.2 ms. `/health` says 503 and `{"status":"loading"}` while the model loads, then 200 and
  `{"status":"ok","busy":false}` (`true` while a request is with the model). A request whose client went away while it
  waited is dropped: before, one that did not stream took the context from the conversation that held it.
- **Side requests in twos go on from what they share.** Where a program sends two requests of side conversations in a row
  between its main one's (VS Code's Copilot does), the next side request was read whole: the conversation put back for it
  was the one that had nothing to go on from at that place. The one the prompt goes on from the furthest is put back now:
  2.2 s for 5.3 a request of 6,100 tokens on the reference PC, the same replies
  ([results/park.md](results/park.md)).
- **A picture is encoded in six tenths of the time.** A screenshot (1,008 tokens) takes 0.48 s for 0.81 on the reference
  PC, one at no cap (2,040 tokens) 1.32 s for 2.18, a small one (64 tokens) 0.06 s for 0.07, and the rows are the same
  bytes. The vision encoder's products waited for memory twelve times a block where twice does; its attention made every
  thread load the same key from workgroup memory, and reads it once a wave now; the resize before it runs on several
  threads ([docs/qwen4-vision.md](docs/qwen4-vision.md#16-the-encoders-kernels-a-second-pass-2026-12-17)).
  `KEYHOLE_VISION_TILES=1` gives the attention as it was, to compare on another card.

### The app (`app/`)

- **`keyhole-cli`, Keyhole without its window**: `keyhole-cli list` names the model files and says which are here (`--json`
  for a program), `keyhole-cli pull NAME` downloads one with its drafting head and vision file, and `keyhole-cli serve NAME`
  serves it to other programs with the app's settings, for a terminal or a program that starts the engine itself. It needs
  no Git ([docs/other-tools.md](docs/other-tools.md)).
- **A start no longer waits up to 12 minutes for a holder that is gone.** After a crash of the PC, or an app ended together
  with everything it had started, the lock that keeps one engine running at a time stayed. It names its process now, and
  the next start clears it once that process has been gone for 10 s.
- **The Engine page counts every request, whatever program sent it.** The engine's log names a request through
  OpenAI's API (VS Code, OpenCode and most other programs) `chatcmpl-N`, and the app looked for Anthropic's `msg_N`
  alone: with such a program the session's writing and reading speeds, each request's graph and the context held stayed
  empty. A request whose client went away (a stop) counts now too.

### The records

- **Other PCs** ([docs/benchmarks.md](docs/benchmarks.md)): the first, an RX 9070 XT with a Ryzen 7 9800X3D, measured
  with Measure this PC on 0.1.16 (issue #14): UD-IQ4_XS's code reply written at 309.3 tok/s where the reference PC
  writes 252.61, the code prompt read at 1,312.0 tok/s (951.2), a tool's result at 1,026.9 (832.06).
- **What a longer context costs, filled or not** ([docs/modes.md](docs/modes.md), "Context: how much it holds, and what
  that costs"): a recorded coding session on UD-IQ4_XS, from 80,000 tokens on, wrote 189 tok/s with a context of 524,288
  and 200 with 262,144. The shortest context that holds the work is the fastest one.

## 0.1.16 (2026-12-16)

### The engine (`engine/`)

- **Every request drawn at the model's own sampling, whatever a program asks** (`KEYHOLE_SAMPLING=model`; the engine
  alone keeps a request's own, `request`). VS Code's Copilot asks for nearly the most likely token at every step, and a
  thinking model decoded so repeats itself without end, as its makers warn: in a session of VS Code's agent on
  Qwen4-35B-A3B the model wrote the same call 42 times, until it was stopped. The log says what a request asked for
  where it differs ([docs/other-tools.md](docs/other-tools.md)).

### The app (`app/`)

- **The app and `chat.sh` set `KEYHOLE_SAMPLING=model`** for every start, and "Further switches" take it (`request`: a
  program's own sampling).

- **Measure this PC**, on the Engine page: the README's own measurement of a Qwen4-35B-A3B file on your PC in one click
  (the code prompt's reply of 3,000 tokens, the prompt read, a tool's result read 300 tokens at a time; about a minute),
  each number beside the reference PC's, and a report to share: **Share on GitHub** opens a new issue under the
  benchmark template with it filled in, for you to read and send; **Copy the report**; **Save** as a file. It holds your
  PC's parts and the numbers, no folder or name of yours. From a terminal: `node app/bench.mjs`. The release carries
  its two prompts (`engine/fixtures/qwen-code-prompt.bin`, `qwen4-35b-wiki-1200.bin`).

### The records

- **llama.cpp's newest build, b13358, against Keyhole 0.1.15** on the same PC, files and prompt, the same day
  ([results/vs-llamacpp.md](results/vs-llamacpp.md), "llama.cpp b13358"): it writes 20.8% faster than b12977 on
  UD-IQ4_XS (54.98 tok/s), Keyhole 4.6 to 6.0 times as fast on the four files, 7.3 times on a 100,000-token read, 9.7
  and 5.5 times on Flash-Next; its own drafting (MTP, DFlash) wrote slower than without. The README's table and
  [docs/benchmarks.md](docs/benchmarks.md) carry it, Flash-Next's rows with Keyhole's numbers of that day.
- **SoloSpec** (the model as its own block drafter) priced for this engine and not built
  ([docs/negative-results.md](docs/negative-results.md)).

## 0.1.15 (2026-12-16)

### The engine (`engine/`)

- **The drafting head's list with the tokens the context holds** (`KEYHOLE_HEAD_SEEN=N`, off unless set). Beside its
  list of the vocabulary's first tokens (`KEYHOLE_HEAD_LIST`), the head drafts from each token the context comes to
  hold, up to N of them. A reply's rarer tokens are mostly ones its context already holds: of the code reply's 2,309
  kept drafts the list of 65,536 cannot make 32, and 12 with the context's tokens. With `KEYHOLE_HEAD_LIST=32768
  KEYHOLE_HEAD_SEEN=4096`, one text written again: the code reply at 248.7 and 249.8 tok/s for 242.8 to 246.2, a
  conversation of 12,693 written tokens at 215.4 and 214.3 for 210.3 to 212.9, a long session from its 60,000th token
  on at 179.9 to 181.3 for 175.8 to 176.8. The same text: the model checks every draft
  ([results/qwen4-35b.md](results/qwen4-35b.md), "The drafting head's list with the tokens the context holds").
  `chat.sh` and the app set those two for the exact words of the files in 4 to 6 bits; `KEYHOLE_HEAD_SEEN=0` keeps
  the list of 65,536 alone, as before. The engine alone has the switch off.
- **Where a picture's encode goes** (`KEYHOLE_VISION_PROFILE=1`, a measurement): `engine vision` prints each kind of
  kernel's time on the GPU's clock. A screenshot of 1,008 tokens on Qwen4-35B-A3B's vision file takes 0.77 s, of it
  the attention 0.32 and the four products 0.39 ([docs/qwen4-vision.md](docs/qwen4-vision.md), section 15). The rows
  are the same bytes.
- **The server's account of a reply** says how many of the context's tokens the head's list holds, where it takes them.
- **`GET /v1/models` gives the context's length under the names other servers give it**: `context_length`,
  `context_window` and `max_model_len`, beside `keyhole.context`. A client that finds none of them assumes a window of
  its own: VS Code's LLM Gateway did, and could not tell how long the context was.
- **Parking past a context of 131,072**: with the old keys in RAM (`KEYHOLE_KVRAM`) a conversation is parked with
  the VRAM cache's slots and the RAM pools' blocks it holds, and taken back to the same places. Two conversations
  interleaved at 262,144: 29.0 s for 114.5; with the long one past a small cache, 31.0 s for 101.4. The same bits
  (`KEYHOLE_PARK_PROBE`, KL 0, before and past the cache).
- **Parking no longer keeps 128 MB of RAM at every switch**: a park and a take back each made a staging buffer of 64 MB
  that was never freed; the two are made once.
- **The engine says where other programs reach it** when it begins to serve (`other programs: ...`), and points to
  [docs/other-tools.md](docs/other-tools.md): the settings of VS Code's gateway, Cline, Continue, Aider, OpenCode and
  Claude Code, and why the engine wants one conversation at a time.

### The app (`app/`)

- **Use it from other programs**, on the Engine screen while an engine runs (folded): the addresses of its two APIs,
  the model's id and context, and each of those programs' settings filled in, ready to copy.
- **OpenCode set up in one click**: **Set up OpenCode** on that card, or `node app/opencode.mjs [URL]` for an engine
  started from a terminal, adds a provider named `keyhole` to OpenCode's own settings file (the engine's address, model,
  context and whether it sees pictures) and makes its model OpenCode's; the file as it was is kept beside it, and
  **Undo** (`--undo`) takes out what was added. It writes the form OpenCode 1 reads and OpenCode 2 reads too, and leaves
  a file with comments as it is, showing the lines to add by hand ([docs/other-tools.md](docs/other-tools.md)). No
  other program's settings are written.
- **The Engine screen and the side bar hold still while you use them**: while the engine works they were drawn again
  several times a second, which took away the text you selected and pulled against the mouse wheel. Now a drawing waits
  while you scroll them, hold the mouse down in them or have text selected there, and what is newest is drawn once you
  let go (`app/web/ui/hold.js`).
- **Conversations parked by default** (`KEYHOLE_PARK=2`, set by the app's table and `chat.sh` for the exact modes
  where nothing is shed): programs that send requests of their own between a conversation's turns no longer make the
  engine read it again. VS Code's Copilot through its gateway sent one between every two, and the engine read 22,000
  to 44,000 tokens again each time; two conversations interleaved so took 30.9 s for 118.4 at a context of 65,536 and
  29.0 s for 114.5 at 262,144 ([results/park.md](results/park.md)). Same bits. "Further switches" take `KEYHOLE_PARK`
  (`0`: none).
- **The launch table sets the head's list with the context's tokens** for the exact words of Qwen4-35B-A3B's files
  in 4 to 6 bits (above), and "Further switches" take `KEYHOLE_HEAD_SEEN` (`0`: the list as before).

### The records

- Release 0.1.15's engine measured as the app starts each file, against 0.1.14's in the same sitting, with every
  gate's hash ([results/vs-llamacpp.md](results/vs-llamacpp.md), "Keyhole 0.1.15"); the README's table and
  [results/now.md](results/now.md) carry its numbers.
- Runs of every length made ahead, a chain of fewer draft steps after a short run, and the head's list cut to its
  first 16,384 tokens, each measured on release 0.1.14's engine and not kept
  ([docs/negative-results.md](docs/negative-results.md)). `lab/headlist.py` counts the drafts a list of the head's
  cannot make; `lab/adltuning.py` reads what the driver's tuning page allows on the reference PC's card and what is
  set (nothing is set: every number in the records is at the card's defaults).

## 0.1.14 (2026-12-15)

### The engine (`engine/`)

- **NVIDIA's cards: the VRAM experts' kernels with fewer threads a row.** For unsloth's files (their K-quant and
  IQ4_XS experts), gate and up take 4 threads a row and down 16, in place of 32, every row's sums halved in
  workgroup memory as before: the same bits. On an RTX 3070 Laptop GPU, UD-IQ4_XS, a layer's 8 picks: gate and up
  87.6 to 47.6 us, down 40.5 to 30.1, both 128.4 to 77.9 (`kbench kqstep`, the load's choice;
  [results/kernels-kq.md](results/kernels-kq.md), "On an NVIDIA card: fewer threads a row"). AMD's cards keep the
  kernels as built, where the fewer threads are slower (the RX 7900 GRE: 46.2 us for 27.3, 13.4 for 12.4).
  `KEYHOLE_KQ_SHAPE=0` keeps them as built on every card, `=1` takes the fewer threads on every card; with `=1` the
  K-quant files' gates print their hashes on the RX 7900 GRE. What it gives the writing on a desktop NVIDIA card is
  not measured: at most some 14% by the RTX 4070's record, whose VRAM experts' kernels took 2.88 of its 9.55 ms a
  token ([results/rtx4070.md](results/rtx4070.md)), nothing where the processor holds the writing back.
- **A context too long for VRAM says so.** Where the context's keys and values alone outgrow what VRAM has beside
  the model's other parts, the load ends saying what they take, what VRAM has for them (its budget less the other
  parts and the 0.5 GB kept spare) and the longest context whose keys fit, where it said "no room for the experts
  and the keys".
- **Resizable BAR off.** Where the processor writes only a window of VRAM (256 MB on most cards without Resizable
  BAR), the shared buffers are made in VRAM alone and the experts' moves copied there, as with `KEYHOLE_BAR=0`, and
  the load says so: made in that window, which they outgrow, they found no room. A driver that refuses the VRAM the
  processor writes at the first buffer gets the same.
- **VRAM's budget from VRAM's own heap**, where a driver lists the VRAM the processor writes as a heap of its own;
  the mapped buffers come from the largest heap that fits. `kbench mem` lists each heap with its size, budget, use
  and memory types, and how much of VRAM the processor writes.

### The app (`app/`)

- **The auto context of Qwen4-35B-A3B on an 8 GB card: 49,152** (it was 65,536). Its full keys and values now also
  fit what the driver's budget leaves beside the model's other parts: 4.61 GB with the drafting head, the engine's
  0.5 GB spare, and a budget of 88.5% of the card (an RTX 3070 Laptop GPU's 7.60 GB of 8.59). On that laptop the
  load at 131,072 ended for want of room and 49,152 loaded with 1,915 experts in VRAM. 10 to 16 GB cards, and a card
  not read, get what they got; Flash-Next's is as it was. A context saved before is kept
  ([docs/app.md](docs/app.md), "Defaults from this PC").
- **RAM for experts up to all of the PC's RAM but 4 GB**, where the setting and the figure the app reckons stopped
  at 28 GB, a 32 GB PC's most: 44 on a 48 GB PC, 60 on a 64 GB one. Qwen4-35B-A3B's 8-bit file on a 16 GB card needs
  32 GB to hold every expert at 131,072; a 48 GB PC now gives it that, where the rest was read from the drive. The
  figure the app reckons still leaves Windows and the other programs 12 GB, and is no more than the file needs.
- **`KEYHOLE_KQ_SHAPE` among the Further switches**, to compare the VRAM experts' kernels as built with the fewer
  threads on one card. [CONTRIBUTING.md](CONTRIBUTING.md), "Runs on other hardware", says what a run on another card
  is worth sending and how.

## 0.1.13 (2026-12-14)

### The engine (`engine/`)

- **A LoRA adapter on unsloth's UD-IQ4_XS and UD-Q5_K_M.** These files hold the attention's 30 `attn_qkv_gate` tensors
  in Q5_K and Q6_K, which the merge had no packing to round back into, so an adapter that names them stopped the
  engine at the load. Such a tensor is now taken in Q8_0: each row as ggml decodes it, the adapter added, then packed
  as Q8_0, and computed as the files that hold it in Q8_0 compute it; 283 and 183 MB more of VRAM. An adapter of ranks
  32 to 64 for 250 tensors loads and writes on both files.

- **Other people's files of the same models** ([docs/custom-models.md](docs/custom-models.md)): `--ple FILE` gives the
  n-gram table (`per_layer_token_embd`) from a file of its own, for the fine-tunes whose files leave it out (a table
  alone, unsloth's `engram/*.gguf_file`, or the second file of unsloth's split files); a file without the table stops
  before the load and says which files hold one. Fixed weights of packings with no product where they are (a merged
  LoRA's F16 tensors, a Q4_K_M file's K-quant mixers) are repacked in Q8_0 as they load, and the load says which.
  `--mtp default|off|FILE` and `--no-mtp` choose the drafting head, one that does not fit said and left out.
  `engine inspect` says all of it from the headers before a start. `serve --name`; `/v1/models` names a split model
  without its `-00001-of-0000N` and says its files. Without the flags a load is the same to the bit: UD-IQ4_XS's run
  followed the base's at KL 0.00e0, and with `--ple` naming its second file as closely as the base's own second run
  (KL 4.41e-13 both). The Fable-5 distill's Q4_K_M, with that file as its table, writes the same 512 tokens with the
  stock head and without it, 73.17 and 56.04 tok/s on an RX 9070 XT ([results/custom-models.md](results/custom-models.md)).

- **OpenUncensored's 8-bit file starts** (`qwen4-35b-unc-q8`, and the app's start of that file). It holds its mixers,
  `ssm_beta_alpha` and the n-gram layer's convolution in BF16, and the load stopped at the first of them: the start
  never ran. The 151 mixer and `ssm_beta_alpha` tensors now load repacked in Q8_0, as a fine-tune's do (above), and the
  convolution is widened to f32, each weight exactly its BF16 value. 200 tokens after the code prompt: 134.41 tok/s,
  the stock head keeping 136 of 153 drafts ([results/custom-models.md](results/custom-models.md), "On the reference
  PC"). The layers a load repacks for can no longer wrap or outrun the file's tensors on a header that states a wrong
  count of blocks.

### The app (`app/`)

- **The model can look at the page it builds: the tool Look.** It gives the model a page as pictures, with what went
  wrong as the page loaded (what its scripts threw, the files it could not load, the sites the network kept it from):
  a page of the working folder, or of a server on this PC, at a desktop's, a tablet's or a phone's width, from its top
  or from an element, up to 4 screens a call. The page is loaded in a browser of the app's own without a window (this
  PC's Edge or Chrome), under the preview's sandbox and its **Network** switch; a page of the folder and of the
  folder's own server is looked at without a question, another server of this PC is asked about, and the web is not
  looked at. In one recorded session without it, 32 of 73 replies went into looking at the page through a
  browser for the command line: running its commands, then reading the pictures they took. A call took 0.9 s with the browser's start and 0.65 s after it
  (`node app/tests/look.mjs`). Offered where the model sees pictures.
- **Read and WebFetch give more a call on a fast engine with a long context.** Their sizes (400 lines or 16,000
  characters of a file, 6,000 characters of a page) were set for an engine that reads 100 tokens a second into 32,768
  tokens of context; in one recorded session the model read the first 6,000 characters of each of five pages of 24,000
  to 99,000 and went on without the rest. Now a call gives up to five times as much, as the context is longer and as
  the engine has read faster in the session: 1,800 lines and 27,000 characters at 262,144 tokens of context and 1,200
  tokens a second; the same as before with Flash-Next. The other tools' sizes are as they were.
- **Write takes a file over a scaffold's.** A create over a file that exists is refused and asked about, so that a
  file from before is not overwritten blindly; in one recorded session that refused the three files a scaffold's
  command had just made, and the model sent each one's content again. Now a file made since the conversation's first
  message, and one the model has read in the conversation, are written anew at once, as its own files are. A replace
  by name of the model's own file is done at once however short, and where a replace by name is asked about (a file
  from before, by less than half of it), the answer names the replace to confirm, not an append.
- **A conversation's pictures are files beside it.** A conversation's file held every picture twice as base64 (in
  what the engine is sent and in what the page shows) and was written whole at every step of a turn: a session's 31
  pictures of a page made it 22.6 MB. Now each picture is a file in `ID.pictures` beside the conversation, written
  once, and the conversation's file holds its name: 13 KB for such a conversation, written in 0.8 ms for 20
  (`node app/tests/host.mjs` prints it). A conversation kept before opens as it is and is kept so from its next save.
- Calls of one reply that only read and are not asked about run together: several pages fetched in one reply take as
  long as the slowest one, not as their sum. Grep gives up to 10 lines around each match where the model asks for them
  (`context`), as grep does, so that it need not Read around every match.
- **A command of the model's can no longer end Keyhole itself.** The app's host is a node.exe, so `taskkill /F /IM node.exe`,
  meant for a site's server the model left running, ends Keyhole with it. In a session, the host, the engine's watcher
  and another program's node.exe ended in the same second as a call of the model's began: the window said its host
  was gone, and the rig stayed held. A command that ends programs by such a name (taskkill by image name, PowerShell's
  `Stop-Process -Name`, `pkill`, `killall`) is now never run, also where nothing is asked, and the model is told to end
  its server by its process id or to start it with `background` and end it with Stop.
- Look gives a picture file of the folder as Read gives it: a model asked it to see a `.png`.
- **The same task with these tools: 52 replies for 73, and none spent looking through a command.** The model called Look
  18 times unasked, no Write was refused, six of seven pages came whole, and the turn's time outside the engine fell
  from 163 s to 84 s ([results/client.md](results/client.md), "The same task with those tools"). Two calls of it failed,
  and both are changed: Look waits up to 10 s for the port of a server that a background job of the conversation
  started a moment ago, where a look in the same reply as the job was told that nothing answers; and Show and Look say
  where the folder has a file of the name asked for, where a model named `index.html`, which was in `dist/`, got "no
  such file" and ended without showing its page.
- **Show takes a server's address, as Look does.** A site of a build tool runs only through its server, and Show took a
  file alone: in three sessions that built such a site the model's own Show never left the finished site in the pane.
  In the third it had looked at `http://localhost:4321/` 20 times with Look, ended without showing it, and, asked to,
  showed the built file's text and wrote that the server's address was where to see it
  ([results/client.md](results/client.md), "The same task on the build of 0.1.13"). Now `url` puts the server's page
  in the pane, in the server's own tab, loaded again each time it is shown; the call's row in the chat opens it again.
  The folder's own server is shown unasked, another server of this PC is asked about by its port, and nothing is shown
  where nothing answers. In a session after it, told to start the site's server and show the site, the model called
  Show with the server's address, and the site was in the pane.
- A command that fails is told the folder it ran in: each one starts in the working folder, and in that session a
  model that had changed folder in one command failed twice in the next ones and then asked `pwd`.
- **Show tells the model what you will see wrong.** Of a page it shows, the model is now told what went wrong as the
  page loaded: a file it could not load, an error of its scripts, a site the preview's network kept it from. Told only
  "shown", it took a page for seen as it meant it.
- A page's errors in the preview's console name the lines of the page's own file: the script the preview puts before
  the page's own took 19 lines, by which every line of the page's inline scripts was told too high.
- On the Start page, a LoRA adapter's file no longer runs over the boxes beside the settings: its path takes what the
  column leaves, cut short at its start.
- **A built site in the preview.** A page a build tool made (Astro's or Vite's `dist/index.html`) names its files from
  its site's root (`/_astro/site.css`), which the preview's server has not: it showed without its styles and pictures
  and nothing said why. Now the pane's bar of servers opens by itself with the reason and the offer to start the
  project's dev server, as for a build tool's source; the tool Show tells the model that the page is shown without those
  files, and its description says to leave a build tool's dev server running.
- **Fixed: a file the model meant to replace was never written.** A replace by less than half of a file's size is asked
  about once, and the same call again confirms it; where a call for another file ran between the two (a reply's calls run
  one after another), the same replace was refused again each time. It is taken now.

## 0.1.12 (2026-12-14)

### The engine (`engine/`)

- **A session's reads after its replies are shorter**, on the files whose experts VRAM and RAM hold (Qwen4-35B-A3B
  in 4 to 6 bits). Once a session had written, the first piece of a read put back the experts written most often
  over the ones the reply before had moved in, some 800 to 1,900 experts a read. Now the experts written tokens used
  keep their places, a piece of fewer than 1,024 positions trades nothing, a long piece that trades goes alone and
  not as its halves, a trade by picks takes a lead of a 64th of the piece's positions, and a long piece's scratch
  experts in RAM the GPU does not reach go through the copy engine. With a session's replies written between the
  reads, a cycle of 24 reads took 8.4% less on UD-Q5_K_M (reads of 330 and 700 tokens 21 and 19% less, a whole pair
  of pieces as before) and 6.1% less on UD-IQ4_XS, the replies written as fast; a fresh read of 50,000 tokens went
  at 1,269 tok/s for 1,173. The gates print their hashes. Each has a switch (`--trades 256`, `KEYHOLE_WRITTEN=rank`,
  `KEYHOLE_TRADING_HALVES=1`, `KEYHOLE_PICKS_LEAD=2`, `KEYHOLE_SCRATCH_RAW=0`). In a real session on UD-IQ4_XS, reads
  of 256 to 1,023 tokens went 23 to 48% faster by their size, and the reads of the session before would take 6.4% less;
  on UD-Q5_K_M 7.8% less, the reads of 1,024 to 4,095 tokens 9 to 12% faster.
- `engine run` replays a session's reads with `KEYHOLE_READS` (its replies written with `KEYHOLE_READS_WRITE=1`), and
  `lab/readcycle.py` makes a cycle of reads after replies from a session's tokens and sums a run's log.

- **On a CPU without AVX-512, a long read no longer lends the CPU VRAM's experts.** The balance's prices are an
  AVX-512 CPU's; on a Ryzen 9 5900X beside an RX 9070 XT the loan doubled the CPU's part, and a read of 17,814 tokens
  went at 1,396 tok/s without it for 1,072. On the reference PC nothing changes (AVX-512); on its AVX2 kernels the
  read was 1.5% faster. `KEYHOLE_VRAM_CPU=1` lends on AVX2 too, `=0` never. And `KEYHOLE_BALANCE_PRICES` sets the
  balance's prices for the PC it runs on, its line under `KEYHOLE_TIMES` priced beside the CPU's measured time to
  fit them by (`results/vram-scratch-balance.md`). Contributed by Sharkjpg (pull request #8), the default after it
  from its numbers.
- **Fixed: a long read could wait for good** on UD-Q5_K_M in the first prompts after the load, in the change above
  before any release: where a long piece's scratch had more experts the GPU does not reach yet than the copy engine's
  room and one round, its second packed round waited for memory that only the end of the same call frees. The copy
  engine's round now comes after the packed ones; the reply is the same to the bit.
- **Fixed: a run could stop with `allocating a host buffer: ERROR_OUT_OF_DEVICE_MEMORY`** after a long read on a file
  with K-quant experts, where the pools of old keys and values were larger than the default's. The GPU took pieces of
  the experts' RAM until the driver refused one, which left what came after as little room as the sizes' chance gave;
  a piece is now taken only while a GiB more would be given after it.
- `KEYHOLE_POOL_PIN=1` is taken only on a processor whose every core has two threads numbered side by side.
- `run --follow` takes a text without logits, and `lab/copytext.py` makes one that copies pieces of its prompt: a reply
  written in the long passes a session's calls get, the same in every run.
- **The drafting head's keys and values as homes of experts** (`KEYHOLE_HEAD_ROOM=1`, off unless set; also among the
  app's further switches). The head's two buffers, made for the whole context, hold the experts of a few layers,
  those with fewest in VRAM, in what the context has not reached, as the attention layers' do; they leave as its keys
  reach them. On UD-Q5_K_M at 262,144: 176 experts more at the load, 134 after 99,820 positions, where they took 2% of
  a reply's picks off RAM; the same bits for the same experts in VRAM (`results/qwen4-35b.md`).
- **Conversations parked in RAM** (`KEYHOLE_PARK=N`, off unless set). Where a client sends two conversations in turn,
  as Claude Code's main agent and its side requests can, `engine serve` copies the context a prompt would throw away
  into RAM and puts the same bytes back in the same places when its conversation returns, instead of reading its
  prompt again: the bits of a context never parked. A scripted session of two conversations on an RX 9070 XT took
  116.7 s for 270.8. Not with `--shed`, `KEYHOLE_KVRAM` in use (the exact Qwen4-35B-A3B words past a context of
  131,072), the never-waiting mode, or after a picture; it parks only where 1.5 GB of RAM stays free
  (`results/park.md`). Contributed by Sharkjpg (pull request #7). A copy back into the GPU now checks the parked
  bytes' length before it copies.

### Records

- `results/qwen4-35b.md`, "What a session's calls cost deep in a context, and a reply that copies its context" and "A
  real session on the half cache and the pinned pool": a cache of half the size and the pinned pool won 7% on that
  reply and nothing in a real session, and are not the default; `lab/logdepth.py` reads a session's log a kind of pass
  at a time. `docs/negative-results.md`: both entries, a pass of eight in halves (no gain as built), and the buffers
  sized for the whole context, which the copied reply prices at 7 to 9%.
- `docs/negative-results.md`: copies from the context that run on past the line numbers Claude Code's Read puts before
  a file's lines, replayed on four sessions (`lab/qlookup.py C lines`, `lab/qhot_sessions.py lines`): nothing on two
  sessions served by the engine, at most 1.3% more tokens a pass on calls. `lab/qkeep_texts.py` cuts a rendering at
  each message's start when asked, so that two renderings cut a reply alike, and never starts a piece with `@`, which
  the engine's command line reads as a file's name.
- `docs/negative-results.md`: the head's floors raised deep in a context, measured on a drawn reply after 99,820
  tokens of a Claude Code session: 0.75 for the first three drafts 1.3% slower, 0.95 past the third the same passes;
  the floors of 0.5 and 0.9 stay. Also there: the moves kept out of the CPU's expert window (the CPU's experts some
  2.5% slower beside them, under 1% of a pass), draft trees (a second candidate brings some 0.07 tokens a position
  where 0.3 to 0.65 pay), and a checkpoint at any position by replaying the delta rule (bounded by a session's reads,
  12% of its time); the summary tables list the five.

## 0.1.11 (2026-12-13)

### The engine (`engine/`)

- **Contexts past 262,144.** The engine loads a context past 262,144 positions: naga no longer panics at 524,288;
  the indexer's choice takes 32,688 bytes of workgroup memory at every context up to some 780,000 (it took 36.9 to
  45.1 KB up to 262,144, more than the 32 KB the RX 9070 XT's and the RX 7900 GRE's drivers give); `KEYHOLE_KVRAM` is
  on by itself past 262,144; and the load names the largest context that fits where one does not. The same blocks
  are chosen, and every gate prints the hash it printed. On the reference PC a prompt of 280,000 tokens at 524,288
  was read at 1,337.90 tok/s and written after at 120.98, 0 faults (`results/kv-ram.md`, "Past 262,144 in the
  engine"). Contributed by Sharkjpg (pull request #3).
- **`run --foresight`**: every written position's h′, picks and the experts VRAM held, for `lab/foresight.py`, which
  asks whether a small network could name a token's misses ahead: not with h′ alone (`results/foresight.md`). Off
  unless given. Contributed by Sharkjpg (pull request #4).
- **A call of the CPU's experts costs less beside its bytes**: the workers asleep are woken by every thread of the
  call that finds it, not by the caller alone; a matrix goes in as many tasks as the call has threads; and a call
  allocates nothing. A reply on UD-Q5_K_M is written 3.2 to 5.3% faster, the GPU waiting less for the CPU's sums
  (the code reply 199.76 and 201.85 tok/s for 188.45 and 193.00); UD-IQ4_XS as before. No bit moves
  (`results/qwen4-35b.md`, "A call of the CPU's experts: its wake-ups shared, a task a thread, nothing allocated").
- **UD-Q5_K_M's long reads, and UD-Q4_K_M's**: the GPU lays Q6_K experts out from RAM (`KEYHOLE_SCRATCH_Q6K=0`: not),
  so these files get the balance of a long piece's experts between the GPU and the CPU, priced by their experts'
  bytes (`KEYHOLE_BALANCE_BYTES=0`); the scratch is laid out from RAM while VRAM holds under half of the experts on
  the K-quant files with experts larger than UD-IQ4_XS's (`KEYHOLE_SCRATCH_SHARE`); and RAM's slots the GPU has read
  are freed as each piece of its work ends (`KEYHOLE_SCRATCH_EARLY=0`). A session-shaped read of 50,000 tokens at
  262,144: UD-Q5_K_M 1,124.1 tok/s for 1,068.3, UD-Q4_K_M 1,329.7 for 1,268.8; this repository's text as before
  (`results/qwen-read.md`, "UD-Q5_K_M's long read: the scratch from RAM and the balance").
- **A long piece's moves packed on the copy engine's thread** (`KEYHOLE_MOVES_PACKER=0`: on the main thread), for the
  K-quant files: 3.8 to 5.3% more read on every file and both texts tried (UD-Q5_K_M's session-shaped 50,000 tokens
  1,154.48 and 1,162.71 tok/s for 1,101.10 and 1,108.48); a shorter piece packs its moves on the main thread, as before
  (`results/qwen-read.md`, "A long piece's moves packed on the copy engine's thread"). With the changes above, that read
  on UD-Q5_K_M goes at 1,167.7 tok/s for 0.1.10's 1,035.4, and the 100,000-token prompt at 1,307 to 1,469 tok/s on the
  files of the README's table (`results/vs-llamacpp.md`, "Keyhole 0.1.11").
- **`KEYHOLE_WARM_SHARE`**: the CPU's share of the picks from which `KEYHOLE_WARM=share` gives a written run the cache
  warm-up (a fifth, as before). Measured: in every run it wrote no faster (`docs/negative-results.md`).
- **`kbench calls`** and **`kbench dmashare`**: the CPU experts' call in a written pass's shapes, and the copy engine
  fetching experts from RAM beside a kernel.

### The app (`app/`)

- **A context of 524,288** ("512k tokens") for Qwen4-35B-A3B's exact modes of the files in 4 to 6 bits, chosen by
  hand: the old positions' keys and values in RAM, 9.06 GB of the RAM for experts there, so that a file holds every
  expert only with more RAM locked (the RAM row offers the figure). Not for the 8-bit files or the never-waiting mode.
- **This PC's RAM figure past 131,072** counts the old keys and values the RAM holds and, past 262,144, the VRAM the
  load reserves a position (`app/fit.mjs`): at 524,288 on a PC of 32 GB with a 16 GB card, 21 GB for UD-IQ4_XS where it
  said 19. The figures up to 262,144 are as they were there.
- **The Start page** shows the RAM's figure for the context chosen on it, before a start, and also has the **Vision**
  switch and the mode's **LoRA adapter**, as the Settings screen has them.

### Records

- `docs/negative-results.md`: a learned guess of a token's misses (pull request #4), and a run that finds every block
  in the cache stopping its slots' choice there, measured as too small (pull request #5); both by Sharkjpg.
- What a written token reads from RAM on UD-Q5_K_M, priced: the KVRAM cache's size, the processor's level-3 cache,
  buffers grown with the context, under 3% each (`results/kv-ram.md`, `results/qwen4-35b.md`); the GPU computing a
  share of a written pass's RAM experts, priced at 4.6%, built, and no faster on the same text (`docs/negative-results.md`).
- The drafting head past 262,144 on an RX 9070 XT (`results/kv-ram.md`; pull request #6 by Sharkjpg).

## 0.1.10 (2026-12-12)

Faster prompt reads, and a reply's calls shown as they are written. Writing is as in 0.1.9 (the code reply at 246.3 tok/s
for 246.2, the same text), and every gate prints the hash it printed. A long piece's last bits are its own, as before:
they may part from 0.1.9's at a near tie.

### The engine (`engine/`)

- **A long piece's delta rule by chunks.** A piece of 512 positions or more computes the linear-attention layers' delta
  rule in chunks of 32, many workgroups at once (`qwen4_kernels/delta_chunk.rs`; `KEYHOLE_DELTA_CHUNK=0` off): 6.9 to
  1.7 ms a layer of a piece of 2,048. The pair's balance between the GPU and the CPU is priced at that layer's measured
  time. A read of 50,000 tokens at a context of 262,144: UD-IQ4_XS 1,456.63 tok/s for 1,252.19, UD-Q5_K_M 1,333.94 for
  1,202.39 (with the next two changes).
- **A long piece's moves by the copy engine.** The experts a piece moves into VRAM are copied by the card's copy engine
  beside its other work, the layer's experts waiting for them on the GPU (`qwen4/moves.rs`, `Pieces`;
  `KEYHOLE_READ_MOVES_DMA=0` off): every output the same to the bit.
- **A lone piece and a short last one go as a pair.** A read of 1,025 to 1,535 tokens went as 1,024 alone and a rest read
  the short way; such reads now go as two even pieces in a pair (`qwen4.rs`, `pieces`; `KEYHOLE_EVEN=0` off). The code
  prompt in the app's pieces of 1,024: 1,022.53 tok/s for 797.85; reads of 1,300 and 1,500 tokens 18 and 25% faster.
- **A reply's calls stream where the server sheds nothing.** The server held a reply's short calls back, and all after
  them, until the turn ended, against copies of a shed's note; it now does so only where it sheds (`server/generate.rs`).

### Records

- `results/qwen-read.md`: the three reads' sections; the matrix units' products measured (limbs made once save some 2%
  of a read at most: not built).
- `results/client.md`: the calls' guard. `docs/benchmarks.md`: the GPU's clocks while the engine writes.
- `docs/negative-results.md`: the night's measured losses; `docs/prior-art.md`: MFlashKV, and four searches for exact
  speed, priced.

## 0.1.9 (2026-12-11)

A release of fixes. The whole code, the app's and the engine's, was reviewed for what a model's output, a web page, a
model file or a picture could make it do, and what was found is fixed, each fix with a check. No speed changed: the
gates print the hashes they printed, and the code reply is written at 250.93 tok/s (0.1.8: 251.20).

### The app (`app/`)

- **Write and Edit hold to the folder's real names.** `.git` and `.claude` could be reached through Windows' other
  names for them (a short name such as `GIT~1`, a stream, a trailing dot or space, a link): once writes were allowed
  for the session, a hook or a setting could be written with no question. The rule now holds for the folder a write
  really lands in, and so do the preview's server and a folder allowed for reading.
- **Windows' own programs are never taken from the working folder.** The host starts `git`, `where`, `powershell`
  and others by name, and a same-named program in the folder it works in ran in their place.
- **A command runs exactly as its question showed it.** Git's bash parsed some commands a second time.
- **The preview's network is off at each start.** A page the model writes and shows could read the folder's files
  and send them to any site, unasked. With the network off the pane names the sites a page was kept from, beside
  the switch that turns it on for the session; **Open in the browser** waits for it. `docs/app.md` says what still
  leaves with it off.
- **A command's question waits until its whole subject could be seen**, measured as it is drawn; characters that
  look blank or cannot be seen are shown as their numbers, in code blocks too.
- **A dev server started from the preview pane is asked as a command is**, with its pre and post scripts, and runs
  only while the package says what was shown.
- **Updates.** A restart into an update happens once (a double click moved the new release's files aside). The plan
  is on the drive before its first move, `Keyhole.exe` finishes an update that was cut short before the host starts,
  and a plan that cannot be read keeps everything. A download gives up after 60 s without a byte and writes nothing
  past the release's size. The last run's `app.log` is kept under `Keyhole.exe` too, and **Write anew** stops when told.
- **Grep runs in a thread of its own**, for 30 s at most: a pattern that backtracks no longer holds the page.
- **The look.** A model's files are a table. The top bar keeps the speed the last reply was written at and shows the
  version. The switch beside the message box is **Ask first**, on or off. A call's verb is coloured by what it does.
  The engine's panel says when RAM was locked short of what was asked, or the card lacks something the engine uses.

### The engine and the lab

- **No request ends or stalls the server.** A `top_k` of any size is taken as the vocabulary at most (one request
  could end the engine), and each number of a request has a range: a `temperature` above 2 is refused, where it was
  taken. A request's head has 10 s and its body 60 s, a reply's write 60 s; a web page's request is refused without
  its body being held; an object's keys are parsed in time as their count.
- **Pictures.** Each is resized as it is decoded (twenty large ones in a request asked for gigabytes at once), a
  request holds 256 at most, and only PNG, JPEG, GIF, WebP, BMP and TIFF files reach Windows' decoders.
- **The tokenizer's merges go by a heap** and give the same tokens: a run of 100,000 of one character, which a
  tool's result can hold, took 104 s and takes 28 ms.
- **A model file is checked as it is opened.** The header's lengths are held against the file before anything is
  allocated, and a file that is cut short, of version 1, of a type the engine does not read (Q3_K, IQ3_S, ...) or
  missing a part is refused by name with what is wrong; an error ends the engine with `error: ...` and status 1.
- **After a run that fails half way** (a drive's error) nothing of it is in flight when the next begins: forced in
  nine places of a written token, the tokens after it are a fresh run's to the bit.
- **Smaller things.** `KEYHOLE_HEAD_LIST=0` is the whole vocabulary, as the documents said (it was the control tokens
  alone). A flag's number and the drafting floors' variables are checked at the load. `engine make` writes
  `OUT.part` and names it OUT once whole. A LoRA half given alone must be of its own rows.
- **A record:** unsloth's DFlash 2 draft model for Qwen4-35B-A3B (2026-12-09), measured in llama.cpp against the
  drafting head, writes fewer tokens a pass at every depth (3.21 of code for 4.15) and is not built
  (`docs/negative-results.md`).

## 0.1.8 (2026-12-11)

### The engine and the lab

- **A tool's result read faster.** A prompt's piece of 64 to 511 positions computes its VRAM experts by expert, as a
  piece of 512 or more does, with every position's experts added in the order a step adds them, so that the output
  is a step's to the bit. On unsloth's UD files (K-quants) all of an expert goes that way: 1,200 tokens read in
  pieces of 150 to 300 went 20 to 57% faster on UD-IQ4_XS, 27 to 35% on UD-Q4_K_XL and 28 to 33% on UD-Q6_K_XL. On
  the 4-bit-experts and 8-bit files gate and up go that way, with the step's own arithmetic, and down stays by
  position: 4 to 11%. Under 64 positions a piece goes by position, which is faster there. `KEYHOLE_BY_EXPERT_FROM=N`
  sets the threshold (0: by position as before) (`results/qwen-read.md`, `results/vs-llamacpp.md`).
- **The drafting head's drafts kept by rejection sampling** where a reply's text is drawn (`KEYHOLE_REJECT=1`): each
  draft is drawn from the head's ten most likely tokens and kept with probability min(1, p/q), else the token written
  is drawn from what the model's distribution has above the head's. Every token is still a draw from the model's
  own distribution; a seed now gives another text than without the head. Some 2.5% more written on the same passes;
  in a scripted session with tool calls, 80 replies well formed (`results/qwen4-35b.md`). Off in the engine unless
  set.
- **A server's first requests no longer pay for its checkpoints' memory**: the eight checkpoints are made before the
  first request (530 MB of RAM on Qwen4-35B-A3B, 945 MB on Flash-Next, 34 to 84 ms at the start), where each of the
  first eight reads paid 8 to 17 ms. With `KEYHOLE_TIMES` a served request prints its parts outside its read and its
  reply, and `lab/logreads.py --sizes` turns a session's log into reads by size (`results/client.md`).

### The app (`app/`)

- **Drafts kept by rejection sampling** in Qwen4-35B-A3B's exact modes with the drafting head (as above; the
  never-waiting mode stays without it). The engine's line about the head says when it is on; `KEYHOLE_REJECT=0` in
  the environment turns it off.

## 0.1.7 (2026-12-10)

### The engine and the lab

- **`engine dump`** writes the model's residual at every position of given token sequences, what the drafting head
  reads and what the output layer makes the logits of, and **`lab/headtrain.py`** trains Qwen4-35B-A3B's head on the
  model's own replies with it: requests, the model's answers from a served engine, the model's distribution at every
  position, distillation through the head's 4-bit grid, and the head's file written again. A first head trained so
  kept a point more drafts on held-out replies but wrote no faster; the app keeps the stock head
  (`results/qwen4-35b.md`, "The drafting head trained on the model's own replies").
- **RDNA4 cards.** On an RX 9070 XT's driver, a kernel's arrays indexed by a loop's counter came out wrong,
  and five unit tests failed there. At start the engine now runs one kernel against the CPU and, only where it
  comes out wrong, compiles kernels with those loops written out; a card that passes, as the RX 7900 GRE does,
  compiles the same kernels as before (`engine/src/unroll.rs`, `KEYHOLE_UNROLL`; `results/rx9070xt.md`).
  Contributed by Sharkjpg (pull request #1).
- **A CPU without AVX-512.** `kbench`'s plain read has an AVX2 form, so `kbench ram`, `pcie` and `kq` run on
  such a CPU (pull request #1), and the K-quant unit tests check the AVX2 path alone there instead of failing.
- **Less of the CPU's time behind a written token.** The commands behind a pass's last layer go to the GPU in
  one submission, made by the thread that makes the next runs' commands while the CPU computes the layers, and a
  run made ahead goes in two submissions, so that the main thread does less between the layers' end and the
  logits: 3 to 4% more written on a Ryzen 9 5900X, 0.3 to 0.8% on the reference PC's Ryzen 7 7800X3D, the same
  bits. Each part has a switch (`KEYHOLE_REAP`, `KEYHOLE_CHAIN_AHEAD`, `KEYHOLE_ONE_SUBMIT`,
  `KEYHOLE_BEHIND_AHEAD`); `KEYHOLE_POOL_PIN=1` pins the CPU's pool a worker a core, off by default
  (`results/rx9070xt-host.md`). Contributed by Sharkjpg (pull request #2).

### The app (`app/`)

- **A log for every start.** The engine's log (`results/cache/code.log`, emptied at each start of the engine) and
  the app's (`app.log`, at each start of the app) are kept first in `results/cache/logs`, named by the time of their
  last line, the newest 40 of each; a session's log is no longer lost to the next start.

- **A long context's keys and values in RAM in every exact mode of Qwen4-35B-A3B** past a context of 131,072, where
  0.1.6 had it on the 4-bit-experts file alone: on UD-Q6_K_XL a session wrote 127 to 130 tok/s from 132,000 to
  255,000 tokens (`results/kv-ram.md`). The never-waiting mode has it only where `KEYHOLE_KVRAM=1` is set.

- **Replies read better.** Headings larger with room above them, more air between blocks, tables the column's
  width with a shaded head and round corners, a quote as a callout, and code blocks under a bar with the language
  and a Copy button with its sign. A shell's code (bash, PowerShell, cmd) is coloured: commands, flags, strings,
  variables, comments. The model is asked to answer in that shape: the answer first, steps numbered, code in fenced
  blocks named by language, tables to compare.
- **Times.** Each message you send shows its time, and under a turn's end its time, how long it took and how fast
  it wrote (`05:31 · 48.2 s · 180 tok/s`); the whole date on hover. Kept in the conversation's file; conversations
  saved before have none.
- **Copy a whole message.** A copy sign on a turn's line copies what the model wrote as its Markdown; on your own
  messages, the same sign on hover or keyboard focus.
- **Update notice.** With the setting **Check for updates** (on), the app asks GitHub for its latest release once at
  each launch, and says on the Start page when a newer one is out, with its notes and a Download link;
  the notice can be dismissed for that version. The app's version is in one place, `app/version.mjs`.
- **Update in one click**, in a release's folder: the zip downloaded with its progress, checked against the
  release's SHA-256 and unpacked into the folder's `.update`; then **Restart to update** puts it in place in the
  same folder (the old files moved aside, the new ones moved in, every move undone if one fails) and starts it from
  the same path. The models, the settings and anything else of yours stay where they are.
- **Background commands.** The tool Bash takes `background`: the command, asked for as every command is, runs on
  in the host's job while the model works, its output in a file of the app's own (10 MB at most) that the model reads
  with Read; the new tool Stop ends one. At most 4 at once. When one ends, the model is told with its next tool result
  or your next message. The command's row shows the job running with its last lines and a Stop, then how it ended.

## 0.1.6 (2026-12-10)

A long conversation on Qwen4-35B-A3B's 4-bit-experts file keeps its writing speed past 131,072 tokens, making room
in a full context keeps its summary again, and the app reads skills, lets the model ask with options and shows the
engine in a new panel.

### The app (`app/`)

- **Making room keeps the summary.** In 0.1.5 the request for the summary turned thinking off at the effort medium,
  which on Qwen4-35B-A3B changes the prompt's first line: the whole conversation was read again (255,155 tokens in
  238.6 s), and the model, not thinking, called a tool and wrote no summary. The request now keeps the
  conversation's effort with room for its thinking, and where no summary is written all the same, the person's own
  messages of the part replaced stand in for it.
- **Skills**, as Claude Code reads them: its enabled plugins', `~/.claude/skills` and the working folder's
  `.claude/skills`. `/NAME` at the start of a message sends a skill's instructions with it, and `/` opens a list of
  all of them in the message box; a skill's name in a message sends it once a conversation. The setting **Let the
  model pick skills** (off) tells the model every skill's name and what it is for, and offers it the tool Skill
  (`docs/app.md`, "Skills").
- **The model can ask you to choose** (its tool Ask): a question with 2 to 6 options, shown as buttons under its row,
  with a line for your own words and Skip; your answer is the call's result.
- **The engine panel, redone.** The speed now over two graphs of the last requests' writing and reading; a table of
  writing and reading with writing's three kinds (thinking, text, tool calls), the last request's, the session's and
  the best, the row of what the engine does now lit; the head's and the session's counts in a row; the model and
  its file with pills for the effort, the drafting head and pictures; the context window; and the hardware in one
  section: the GPU's load over VRAM beside the CPU's over RAM, each with its last minute and the experts it holds,
  the drives' reads, where the picks came from, and this PC in one line (Windows' counts, from one `typeperf`). The
  words of each figure are in its hover text. A fold button for each side bar, at the top bar's ends.

### The engine (`engine/`)

- **A long context's old keys and values in RAM** (`KEYHOLE_KVRAM=1`), which the word `qwen4-35b-q4` (the app's
  "Exact, 4-bit experts") turns on past a context of 131,072 (`0`: off, in the app among the further switches). Past
  a cache of 20,480 blocks of four positions a sparse layer, no more experts leave VRAM for keys: the blocks the
  cache does not hold sit in RAM, and the GPU fetches a run's misses inside the layer. Exact: every gate prints its
  hash with caches small enough to miss. Until the context passes the cache it costs nothing. On the 4-bit-experts
  file at a context of 262,144, a reply at 230,000 positions was written about 10% faster for the same prompt speed,
  even at 128,000 and about 2% slower at 96,000 (`results/kv-ram.md`, "Ported"); a whole session in the app wrote
  168 to 175 tok/s from 132,000 to 255,000 tokens. A served request's record ends with the cache's counts, and
  `kbench kvcache` times its kernels.
- A line after each request's record, `written by kind: thinking N in S s, answers N in S s, calls N in S s`: each
  kind's tokens and the seconds of the passes that wrote them. It moves no output; the panel's speeds by kind come
  from it.

## 0.1.5 (2026-12-09)

Qwen4-35B-A3B writes and reads faster. On the README's code prompt UD-IQ4_XS writes 244 tok/s, where 0.1.4 wrote 214,
and reads a 100,000-token prompt at 1,219 tok/s, where 0.1.4 read 830 (the 4-bit-experts file 1,308 for 987;
`results/vs-llamacpp.md`, "Keyhole 0.1.5"). Short runs and K-quant rows take kernels of their own, a pass's draft
steps run in a chain on the GPU, the head drafts deeper where it is sure and from a confidence of 0.5 where a reply
thinks, the recurrent state is kept in two copies where it took nine (VRAM for some 215 experts more), and a long
prompt's products run on the card's matrix units with exact integer sums. A rare fault that could part a reply from
its exact text under load on the CPU is fixed, and the matrix units stay off on a GPU whose subgroups their kernels
are not written for. The gates print the hashes they printed; a long prompt read on the matrix units keeps every
pick of the reference at the same KL, its last bits its own.

### The engine (`engine/`)

- **A rare fault fixed.** The CPU writes a layer's sum into VRAM over the BAR and then sets an event for the GPU; under
  CPU load the GPU could see the event before the last of the sum arrived, and a reply could part from its exact
  text: the going-back check parted in 6 of 113 trials with 12 busy loops on the CPU. The CPU now reads the last word
  back before it sets the event (`KEYHOLE_JOIN_READ=0`: as before): none of 68 such trials parted, at the same written
  speed. `back --trials` and `kbench barrace` diagnose such a fault (`results/qwen.md`, "The going-back gate's rare
  failure").
- **A long prompt read faster deep in a context.** UD-IQ4_XS at a full context's load reads 100,000 tokens of this
  repository's text at 1,059.98 tok/s where 0.1.4's engine read 838.37 (`results/qwen-read.md`, "A long read deep in a
  context"): a piece's indexer scores in a kernel of their own, the same words in a fifth of the time at 261,000
  positions (`KEYHOLE_LONG_SCORES`); UD-IQ4_XS's experts of a piece a thread a row (`KEYHOLE_KQ_ROWS`); the scratch
  balanced against the CPU by counts (`KEYHOLE_BALANCE`), the K-quant files' scratch laid out by the GPU, and the CPU
  taking some of VRAM's experts where the GPU sets the pace (`KEYHOLE_VRAM_CPU`), only where RAM holds every expert
  VRAM does not: on Flash-Next, whose CPU also reads experts from the drive, it read the code prompt at 173.39 tok/s
  for 196.48 without. Every pick holds against the reference; the balance moves a long read's last bits, as the
  scratch did.
- **A long prompt on the card's matrix units.** The engine writes its own SPIR-V for `VK_KHR_cooperative_matrix` and
  enables the units where the driver offers them and a probe finds the 64-thread subgroups their kernels are written
  for (`KEYHOLE_MMA=0`: off; `=dense`: the experts off). A piece of 512 positions or more computes every dense product
  in Q8_0 and the K-quants (but the output) and Qwen4-35B-A3B's experts by expert there (UD-IQ4_XS's keep their row
  kernel), with each block's activations as int8 limbs and exact int32 sums, so a position's bits do not depend on how
  many positions it is computed with. 50,000 tokens at a full context's load, off and on: the 4-bit-experts file
  1,116.23 to 1,317.58 tok/s, UD-IQ4_XS 1,089.09 to 1,232.75, UD-Q4_K_M 912.57 to 1,133.84, UD-Q5_K_M 898.54 to
  1,100.67. Every pick holds against the reference, and two runs give the same bytes (`results/qwen-read.md`). The app
  and the launchers keep them off for Flash-Next (`KEYHOLE_MMA=0`), whose code prompt they read no faster.
- Qwen4-35B-A3B's UD-IQ4_XS writes 3.9 to 4.1% faster (210.69, 209.50, 211.42 and 210.35 tok/s to 218.09, 219.34,
  220.06 and 218.34 on the code prompt, the same tokens): a short run's positions that picked one expert ask for its
  rows together (`KEYHOLE_TOGETHER=0`: as before), and K-quant products of rows of fewer than 32 units take 8 threads
  a row, where 32 left 24 idle (`KEYHOLE_NARROW=0`). The same bits (`results/qwen-kernels.md`, "The twenty-second
  pass").
- A pass's further draft steps run on the GPU behind its first, with no word from the CPU between two of them
  (`KEYHOLE_CHAIN=0`: as before): drafting 1.27 ms a pass of four for 1.44 to 1.46, 0.5% more written.
- The Qwen4-35B-A3B files in 4 or 5 bits draft up to 8 tokens a pass, past the third only while the head's confidence
  stays at 0.9 or above and never while a reply's text is drawn (`--draft 8`, `KEYHOLE_DEEP=0.9`, set by the app and
  the launchers): UD-IQ4_XS wrote the code reply at 220.48 and 216.86 tok/s for 211.45 and 212.39 with three drafts;
  the 4-bit-experts file's and a drawn text's speed stayed as they were.
- Their first three drafts are made while the head's confidence stays at 0.5 or above (`KEYHOLE_SURE`,
  `KEYHOLE_SURE_DRAWN`, set by the app and the launchers), where the engine's floors (0.7; 0.8 where a reply's text is
  drawn) were set for Flash-Next, whose drafts taken back cost reads from the drive. A reply that thinks wrote 165.2
  tok/s for 158.8 with the same text (its thinking in 386 passes for 470), the code reply 244.75 for 243.26.
- Passes of five to eight positions cost a position about what shorter ones cost: their delta rule takes the relay
  (`KEYHOLE_RELAY_SHORT=0`: as before), and K-quant runs of 5 and 6 take shapes of their own (`KEYHOLE_FIVE_SIX=0`):
  the layers up to their picks 0.4 to 0.5 ms shorter a pass of five to eight. The same bits.
- Qwen4-35B-A3B's recurrent state is held in two copies where it was held in one a position a pass may check: a pass
  writes its last position's state, and a refused draft's kept positions are walked again (`KEYHOLE_REPLAY=0`: as
  before). UD-IQ4_XS holds 6,512 experts in VRAM for 6,297 and wrote the code reply at 206.64 tok/s for 203.46, at a
  full context's load 133.48 for 127.29. The same bits (`results/qwen-kernels.md`, "The twenty-second pass").
- Only the logits a pick needs go into RAM after a pass (`KEYHOLE_FEW`, set by the app and the launchers for the 4- and
  5-bit Qwen4-35B-A3B files): drawn text 2.5% faster and the most likely token 1%, the same tokens (`KEYHOLE_FEW=check`
  compares: 0 of 4,542 positions differed).
- A run's token-free work is done while the draft chain runs (`KEYHOLE_READY`), the head's ten largest are found by
  merges, and a pass's n-gram rows are read ahead draft by draft (`KEYHOLE_ROWS_EXTEND`): a pass of four 16.2 to 16.0
  ms, and 0.8% more written.
- The drafting head's indexer keeps its raw keys in a ring, as the model's layers do (`KEYHOLE_HEAD_RING`): 134 MB back
  at a context of 262,144, 76 more experts in VRAM at a full context. `KEYHOLE_VRAM_WATCH` prints the load's VRAM
  beside the experts by part (`results/qwen-vram.md`, section 8).
- As the app starts UD-IQ4_XS, the README's code reply is written at 242.73 tok/s (one run), where 0.1.4 wrote 214.4.

## 0.1.4 (2026-12-08)

Qwen4-35B-A3B drafts with unsloth's new drafting head, whose drafts are kept more often: on the README's code prompt
UD-IQ4_XS writes 214 tok/s, where 0.1.3 wrote 177.5 with the head before it and 209 with the new one
(`results/vs-llamacpp.md`, "Keyhole 0.1.4"). The engine makes at its load the VRAM a session takes later, so the
0.6 GB it now leaves to other programs stays free and its load holds some 190 experts more; its written passes are 2
to 4% faster; unsloth's K-quant files read up to 11.5% faster at a full context; a picture no longer ends the engine
when VRAM is full; and the app's downloads come at the network's pace, where Node's fetch had held them to 0.8 MB/s.
Every gate prints the hash it printed; the going-back gate failed once in 23 runs on the merged build, and not in any
run since (`results/now.md`).

### The engine (`engine/`)

- Qwen4-35B-A3B's written passes spend 5% less in their layers up to their picks: 0.30 ms less a pass of one position at
  the word's load, where the reply is written 1.9 to 4.2% faster; at a full context's load, where the CPU's experts set
  the pass, as fast as before (the 4-bit-experts file, one kept reply followed by both builds; `results/qwen4-35b.md`,
  "Weights read into the card's cache beside the kernels that wait"). A small kernel that writes nothing a kernel reads
  reads five products' weights into the card's cache beside kernels that wait more than they read (`KEYHOLE_FETCH=0`
  turns it off), and a layer's mixer and the rest up to its picks go in one compute pass (`KEYHOLE_ONE_PASS=0`). No
  kernel's arithmetic changes, and every gate prints the hash it printed.
- A picture no longer ends the engine when VRAM is full. The vision part makes all of its VRAM when it is read, 224 MB
  for pictures of 1,024 tokens, and no picture after makes any: before, each encode made 245 MB and freed them, and an
  encode deep in a long session found no room and stopped the engine with the context it held. Where VRAM has no room
  for the part, the request is refused with what was lacking, and the engine goes on. The pictures' rows are the same
  bytes (`docs/qwen4-vision.md`).
- The VRAM the load leaves free for other programs stays free once a session has begun. The engine's VRAM grew by
  622 MB over a session's first requests (Qwen4-35B-A3B's 4-bit-experts file as the app loads it), into the 1.2 GB
  left free: the driver's command memory, which it keeps for each of wgpu's command encoders, and its room for the
  registers one kernel put aside. A run's commands now go as command buffers of three layers, runs of more than 8
  positions take a delta-rule kernel that puts aside 192 bytes a thread for 688 (the same bits), and the load makes
  what is left (263 MB) before it sizes the experts: the session grows by 43 MB. The load holds 4,821 experts in VRAM
  where it said 4,970; with a spare of 0.62 GB the session ends in the VRAM it ended in before, with 5,149
  (`results/qwen-vram.md`, section 6). `KEYHOLE_VRAM_WATCH=MB` prints each change of the engine's VRAM use and
  where it came.
- The launchers and the app leave 0.6 GB of VRAM to other programs, for 1.2: what the 1.2 GB left once a session's
  first reply had grown the engine, from the start. The load holds 5,161 experts of the 4-bit-experts file in VRAM
  where it held 4,970, and 2,478 of Flash-Next's 4-bit file for 2,356, whose code reply is then written 1.5% faster
  (`results/qwen-vram.md`, section 7). The app's "Room left on the GPU for other programs" keeps 1.2 GB for a
  program that wants it, a browser with a video page among them.
- unsloth's K-quant and IQ4_XS files: the CPU computes an expert's gate and up for five positions or more over tiles
  of its columns that stay in a core's first-level cache, six positions a decode, as the 4-bit-experts file's kernel
  does; and IQ4_XS's block factors (and every packing's on the AVX2 path) are made in one vector. Where a full
  context leaves VRAM few experts, a prompt is read 9.5 to 11.5% faster on UD-Q4_K_XL and 1.4 to 2.2% faster on
  UD-IQ4_XS, whose reply is written 1.2 to 2.2% faster; the same bits (`results/quants.md`, "The CPU's K-quant
  experts over their columns in tiles"). `KEYHOLE_TILES=0` takes the kernel as before.

### The app (`app/`)

- While a reply is written, the speed shown is its pace over the last three seconds, not its average since it began:
  a slower start no longer holds the figure down until the reply ends. Each reply's average is still in the speed
  graphs and the Engine screen's last reply.
- Closing the preview pane ends the page it showed: it ran on in a hidden frame, its scripts and WebGL included.
- A drag of the pane's divider ends whenever the divider loses the pointer, not only at a release it hears: a drag left
  open kept the divider's cursor over the whole page.
- Downloads come at the network's pace: the app read them with Node's fetch, whose body came from Hugging Face's CDN
  at 0.8 MB/s on the project's PC whatever the request's headers, and now reads them with Node's own https, 15.2 MB/s
  there, as curl's 15.0.
- Qwen4-35B-A3B's drafting head is unsloth's release of 7 December, whose drafts are kept more often: replies drawn as
  the app draws them are written 7 to 14% faster; a session of tool calls at temperature 0 was no faster
  (`results/qwen4-35b.md`). The app reads the head on this PC once to know its release by its SHA-256; where it is the
  earlier one, the Start page and the Models screen offer the new one (2.0 GB, downloaded over it while no engine
  runs), and the head's 4-bit copy is made again from it after. The model files are unchanged for the engine: none
  needs downloading again.

## 0.1.3 (2026-12-08)

Qwen4-35B-A3B writes 10.6% faster deep in a long context and 3.6% faster otherwise, and reads a tool's result 28 to 35%
faster at a long context's load; the 4-bit-experts file, one kept reply followed by both builds in one sitting
(`results/qwen4-35b.md`, "A fourth round on reading and writing"). Every gate prints the hash it printed. A stopped
request no longer holds the next one, and a reply thinks as long as the model's makers let it. The app's preview runs
a page made for a build tool through the project's own dev server, and the engine's panel graphs reading's speed
beside writing's.

### The engine (`engine/`)

- **Qwen4-35B-A3B writes 10.6% faster deep in a long context, 3.6% faster otherwise.** Where a long context leaves
  VRAM few experts, the GPU reads the next layer's weights into its cache while it waits for the CPU's
  (`KEYHOLE_WARM=share`, set by the 4-bit and 5-bit words: UD-IQ4_XS +5%, UD-Q4_K_XL +9% there too); a pass's CPU side
  between two runs is shorter (the clock's places no longer read from the driver, the logits under an event); the
  delta rule's and a step's attention kernels ask for their memory at once. Every bit as before (36 gates).
- **Reading:** a tool result of 256 to 1,024 tokens reads 28 to 35% faster at a long context's load (as two halves
  with the whole's choices, the card kept busy while it waits for the CPU); a request with pictures spends 2.4 ms
  before its read where it spent 26.9. A long read's RAM experts are copied to the GPU without the CPU's packing where VRAM
  holds less than a third of the experts: some 7% faster at a full context, once the first such read has had the GPU
  take the store's RAM (some 5 s beside it, its pieces 5% slower meanwhile); nothing more at the load.
  `KEYHOLE_SCRATCH_RAM=0` turns it off.
- **A stopped request no longer holds the next one.** The engine read a prompt to its end even after its client had
  gone: a conversation of 170,832 tokens, stopped five seconds into its read after the engine's start, held a new
  conversation's first reply for 180 s. Now the read ends after the piece that runs, and the context keeps what was
  read.
- **Thinking as the models' makers have it.** The effort no longer caps how long a reply thinks: the caps (1,024
  tokens at low to 16,384 at max, 2,048 at the default medium) closed the thinking of a tenth of the replies of a long
  session, where the makers set none. The effort is the template's instruction to the model (on Qwen4-35B-A3B low,
  high or xhigh; medium is high), and a reply thinks up to half of its room, the rest left to act. The sampling was
  already the makers' (temperature 1.0, top_p 0.95, top_k 20, from the model files) (`results/client.md`, "The
  effort's caps taken out").
- **A conversation with many pictures no longer stops the engine's answers.** Every request sends all of its
  pictures: one with 36 screenshots was 34.4 MB, past the server's limit of 32 MB, and the refusal reached the app as
  "The engine does not answer". The limit is 512 MB, and a request past it is told why.
- **The vision part stays loaded after the first picture.** It was read again for each request with a new picture
  (0.33 to 0.61 s) and let go after; it now holds 834 MB of RAM and some 95 MB of VRAM from the first picture on.

### The app (`app/`)

- **The preview shows a page from its own server.** A page made for a build tool (Vite's `index.html` loads
  `/src/main.ts`) could not run in the preview, whose server gives the folder's files as they are: it said "could
  not load main.ts". Now a bar over such a page says why and lists the servers on this PC that began to listen
  since the app started, with their programs; one click shows that server's page in a tab of its own, at
  localhost, in a frame sandboxed with its own origin (never the app's), where the dev server's modules and live
  reload work. Where the working folder's own dev server runs, its page is shown by itself; where none runs, the bar
  offers to start the page's package's dev script (**Start npm run dev**), and a server started so has a **Stop**.
  A button opens the bar for any page, and a port can be named for a server that ran before the app.
- **Reading's speed beside writing's.** The right bar and the Engine screen show the last requests' speeds as two
  graphs, writing over reading the prompt, each on its own scale from 0 (a prompt is read five to ten times faster
  than a reply is written: one graph would need two scales). The pointer over either marks one request in both, with
  its values and a note of the context it held and the tokens it read and wrote. While the engine reads a prompt, its
  speed is the big figure, in the top bar and in the folded strip too, where only writing's was before.
- **The model is told what its commands left listening.** A command's result says what began or stopped listening
  on a port since the conversation was last told, with the program and its command line (`app/tools/listening.mjs`).
  In one session the model started a second dev server on a port the first still held; the second failed, a check
  of the port found the first one answering, and when that one ended the model took the refused connections for a
  fault of its page.
- **What the model's commands leave running ends with the app.** A server or a browser a command started in the
  background ran on after the app had closed (a session's browser automation left 11 processes, 900 MB). The
  commands now run in one Windows job that ends with the app (`engine job`, `app/tools/job.mjs`), and a command
  killed at its time limit or by a stop takes all it started with it. The engine is not in it.
- **A note when a conversation nears its compaction.** At nine tenths of the size at which the older part is
  replaced by a summary, the page says so once, with the count, so that a new conversation can be begun before
  anything is lost. The model is not sent the note.

## 0.1.2 (2026-12-07)

Qwen4-35B-A3B reads and writes faster on the same PC. Its 4-bit-experts file, one kept reply followed by both
builds in one sitting: a prompt of 10,000 tokens read at 1,029 tok/s for 768 with 0.1.1's engine, the reply
written at 110 tok/s for 102 (`results/qwen4-35b.md`, "A round on reading and writing" and "A second round on
reading and writing"). Every change keeps the model's sums and their order: with experts held still each gate
prints the hash it printed; with experts moving, a move now arrives a run later, so where an expert is computed,
and with it the last bits, can differ, every pick and the KL as before (those gates' new hashes are in
`results/README.md` and `results/quants.md`).

### The engine (`engine/`)

- A prompt's read: the attention takes a workgroup a position and key head, so each key and value is read once
  for the query heads that use it (the read +14%); the CPU's product of an expert goes over tiles of its columns
  that stay in a core's first-level cache (+12% where VRAM holds few experts); the delta rule's norms eight
  positions at a time and a short row's sums halved by pairs of threads (+2.4%); the next piece's n-gram rows and
  RAM's room no longer hold the read up; a prompt's moves arrive late, off its path; a short read goes as a pair
  of its halves. A prompt of 100,000 tokens reads in 101 s.
- A written pass: the checking runs' commands made ahead on a thread of their own, a drawn token picked in one
  pass over the logits, the next pass's guess taken from the caller's own draw, a step's planning only over the
  layers with a move to come, and moves that arrive late rather than hold the pass.
- unsloth's files: each layer's slots of their own size, so VRAM holds more of a K-quant file's experts (UD-Q4_K_M
  writes 5 to 6% faster, UD-Q4_K_XL 9%); IQ4_XS's levels from workgroup memory; a K-quant expert's read in a
  prompt serves 6 positions where it served 4.
- The server: a request's conversation takes the tokens of the texts the request before it encoded, so a long
  conversation is not encoded again with each request (79 ms a request at 250,000 tokens, now 5). Its account of
  where a reply's time went (KEYHOLE_TIMES, which the app and `code.sh` set) keeps the reply's own runs and no
  more: 0.1.1's kept every pass's samples from the load on, some 1.3 KB a pass, and went over all of them before
  each prompt's read.
- `run --top-k K` is the sampler's alone: it was the attention's budget too, so a drawn `run` kept 20 positions
  of 2,048. The server and the app never had it.

### The launchers

- `chat.sh` locks 21 GB of RAM for UD-Q4_K_M and UD-Q4_K_XL past a context of 131,072: at 16 GB a full context
  left some 1,700 of their experts to the drive.

The app is as in 0.1.1, with this engine.

## 0.1.1 (2026-12-06)

### The engine (`engine/`)

- `keyhole-engine make RECIPE IN OUT`: the files the Models page lists as made on this PC, made by the engine
  from their sources: the drafting head's 4-bit copy (`head-q4`), Qwen4-35B-A3B's file with its experts in IQ4_NL
  (`experts-iq4nl`) and the uncensored copy's (`uncensored-iq4nl`, OpenUncensored's BF16 tensors written as the
  stock file has them in the same pass). Each is the same file, byte for byte, as llama.cpp's `llama-quantize`
  (b12977) made on the project's PC (`results/made-files.md`): Q4_0 and IQ4_NL rounded as ggml's own code rounds,
  the file laid out as llama-quantize lays it out. No existing command changed.

### The app (`app/`)

- **Make** on the Models page: the app runs the engine's `make` for a file made on this PC once its source is here
  and while no engine runs, holding the rig, with its progress and **Stop**; the file takes its name once its SHA-256
  is the one in the catalog, so a made file is checked and written anew like a download. The 4-bit-experts file's
  second part is the 8-bit file's own, linked to it. Before, the page gave llama-quantize's command, a tool the
  release does not include.
- Downloads go one at a time: a file asked for meanwhile is queued, with **Pause** (it leaves the queue) and
  **Cancel**, so that a part two files share comes once. The drive's room is checked when a download is asked for,
  for what is still to come of it and of the downloads before it; before, it was checked shard by shard, so a
  two-part file could stop after its first part.
- A model with a file here says which of its drafting head and vision file are missing and what each gives, with
  **Download them**. The uncensored copy's card says that its starts use the stock model's head and vision file.
- The Start page says what the chosen start would go without (the drafting head: replies come slower; the vision
  file: the model does not see pictures), with a button that downloads them, and offers to make the head's 4-bit copy
  where it would draft faster.
- Flash-Next's exact mode starts without its drafting head where the head's file is not there, as never waiting
  does: the same text, written slower. It stopped at its load before; `chat.sh`'s `qwen-exact` does the same now.
- This PC's look takes the model files from the catalog: the line "The model files" says which files a start can
  run, and a line for each model with one says whether its head and vision file are here. A PC with Qwen4-35B-A3B's
  files alone was told before that "the model's weights" were missing.
- **Write anew** of a part that two files share, linked, links the copy for both; before, the other file kept the
  old copy, read slowly.
- The modes "Lighter weights" (`qwen-lean`) and "8-bit always-used" (`qwen-fixed8`), and the setting for the
  lighter weights' folder, are no longer in the app: each needed a file made with the lab's tools. The launchers
  keep both words.

## 0.1.0 (2026-12-05)

The first release: an engine and one reference setup, measured on one PC
(`docs/benchmarks.md`).

### Removed (2026-12-04)

- The engine runs the Qwen models alone: Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`).
  gpt-oss (gpt-oss-20b, gpt-oss-120b: its forward pass, the harmony format, its commands and
  fixtures, MXFP4) and Ornith-1.5 (`qwen35moe`: its load and forward pass, its templates, its
  launcher words `ornith` and `ornith-122b`, its fixtures and lab scripts) are gone, and so are the
  launcher words `120b`, `exact` and `20b`. The K-quants' kernels (Q4_K, Q6_K) stay. The entries
  below that name either model are the history of what was built then; their records and lab scripts
  moved to `results/archive/` and `lab/archive/` (2026-12-05), each with a README, and the entries'
  links point there.

### The engine (`engine/`)

- Qwen3.8-Flash-Next (`qwen4exp`, the IQ4_NL GGUF of `ggml-org`) on the GPU through Vulkan (wgpu)
  and on the CPU, with its experts in three tiers: a hot set in VRAM, 24 GB of locked RAM kept by
  worth, and reads straight from the SSD.
- Exact mode, checked against a 32-bit reference of the lab (`lab/qwen4.py`): the same expert picks
  and a KL of about 1e-9 on the gate's 46 tokens; a batch gives a step's bits, except a long piece
  whose RAM experts go through the GPU's scratch, which gives the same picks.
- The model's 8-bit file (Q8_0 experts, from the same repository), computed exactly: all 2,208 picks
  of the gate the same as the reference on that file, KL 1.0e-9. Memory holds about half as many of
  its experts, and exact mode on it writes at about half the 4-bit file's speed (`results/qwen-q8.md`).
- `KEYHOLE_FIXED8`: the 4-bit file with the 100 small tensors every token uses read in 8 bits, from a
  file of 0.38 GB taken once from the 8-bit file, with a gate of its own against the reference of the
  same mix; off unless set (`results/qwen-mixed.md`).
- `KEYHOLE_LORA`: one LoRA adapter in llama.cpp's GGUF format, merged at the load into the tensors it
  names, each put back into its own packing (Q8_0 rounded as ggml rounds), so that the engine runs at
  its own speed; the gate against the lab's reference with the same merge, all 2,208 picks; a line for
  each adapter it refuses; the app's setting "LoRA adapter". Off unless set (`results/qwen-lora.md`).
  An adapter that names the two halves of a tensor the model's file holds as one (`attn_qkv` and
  `attn_gate` for `attn_qkv_gate`, and the converter's three other such pairs) is merged into each
  half's rows; the merge runs on every core, the same f32 steps for each weight (an adapter of rank
  32 over 264 tensors: 1.9 s where it took 131.5).
- Never waiting for the SSD while writing (`--no-wait 0`; only a layer's heaviest missing expert is
  waited for), the mode the scripts and the app start with no word.
- Experts that move into VRAM as a text uses them: by a prompt's counts during a batch, and up to 8
  a written token (2 in exact mode). An expert a written token's moves take out of VRAM comes back
  into RAM from the GPU's copy of it, not from the drive, with the same bytes in the same place:
  the same text, and a quarter fewer reads behind a token that never waits; the code reply 37.5
  to 39.8 tok/s for 41.4 to 42.9 at a context of 32,768 and 36.9 to 37.1 for 39.9 at 131,072, the
  scripted session 30.9 for 33.6 at 32,768 (`KEYHOLE_BACK=0` reads them from the drive again;
  `results/qwen-kernels.md`, the fifth pass).
- Kernels for ggml's K-quants Q4_K and Q6_K, the packings of the Ornith-1.5 files (`qwen35moe`), on
  the CPU (AVX-512) and the GPU, built on one skeleton with the format's decode step substituted:
  a dense matrix and an expert's three, for one position and for a batch, each weight ggml's f32
  value and every sum in a stated order (the CPU's fast kernel gives its scalar reference's bits, a
  batch a step's on both). A matrix takes in VRAM the bytes it takes in the file. On the CPU an
  expert takes what a plain read of its bytes from RAM takes (86 µs for Ornith-1.5-122B's 5.3 MB);
  on the GPU a layer's 8 experts in VRAM read 467 to 485 GB/s for a step on the 122B and 353 to 357
  on the 35B-A3B (`results/kernels-kq.md`; the lab's numpy reference is `lab/kquants.py`).
- Ornith-1.5-35B-A3B (`qwen35moe`) runs exactly, on Qwen3.8-Flash-Next's step, batch, tiers and
  checkpoints (`engine/src/qwen35.rs` loads it): all 2,160 picks of the lab's check file and a KL of
  −3.6e-10, a step and a batch to the bit, going back to a checkpoint as a read from zero. All its
  experts are in VRAM (6,239) and RAM (4,001, 8.2 GB) and its embedding table in RAM, so nothing is
  read from the drive after the 9-second load; it writes 106 tok/s on the code prompt of record and
  reads the prompt at 400. `verify`, `run`, `back`, `against`, `timing` and `check`
  (`results/archive/ornith.md`, "The engine on the 35B").
- A written token's 40 layers and its output go to the GPU as one submission, made during the token
  before, where they went a layer at a time: between two submissions this GPU spends some 49 µs
  whatever the CPU does (`kbench gaps`), 2.2 ms of the 35B's 9.1 ms token. Ornith-1.5-35B-A3B writes
  124 to 128 tok/s on the code prompt where the engine before wrote 104 to 107 (the two in turn in
  each job), every gate's hash the same; the first token after a prompt still goes a layer at a time
  and comes 18 to 22 ms after it, where it came after 12 to 14 (`results/archive/ornith.md`, "One submission
  a step"). With `KEYHOLE_TIMES` a prompt's piece also gives its GPU's clock.
- Every write into host memory that the GPU copies from is fenced on the thread that wrote it
  (`gpu::wrote_host`), in the hand-off every model's step uses among others: without it a layer's
  CPU sum was now and then taken with some values of the layer before, on the 35B in 4 of 12 runs of
  4,106 single steps, a step a layer at a time or one submission a step alike; with it in 0 of 12
  (`results/archive/ornith.md`, "Single steps that did not repeat").
- Its context up to its own 262,144 positions: the attention, which has no indexer, in sub-runs of 8
  positions and segments of 2,048 (`attend_scores_run`, `attend_segment`, `attend_combine`), the old
  kernel's bits below 2,048 and a step's bits in a batch at any length; on 4,352 positions forced to
  the engine's picks the lab's KL is 1.6e-10, and a GPU test holds the kernels to f64 at 40,000. A
  position's keys and values, 40,960 bytes, take VRAM from the experts as the context fills, which go
  to RAM: at a full 131,072, 3,669 stay in VRAM. Filled to 32,768 it writes 76 tok/s where it writes
  128 at the start, at 65,536 and 131,072 about 54 and 34 by the parts measured (`results/archive/ornith.md`,
  "A long context"). `verify --from F` and `--picks`, the lab's `model-check --from F` and `run
  --picks`: a long text's check; across 4,096 one token at a time, a gate of 4,106 single steps.
- Served and chatted with (`serve`, `chat`), with its own template, the caps on thinking, the
  checkpoints and the shed of Flash-Next's server, and its own vision part: the OCR test picture read
  right at a prompt's start and past 2,048 positions; the launcher word `ornith` and the app's mode
  (`results/archive/ornith.md`, "Served").
- Ornith-1.5-35B-A3B reads a prompt's pieces of 128 positions or more with their VRAM experts by
  expert, each read once for up to 8 positions, a position's experts still summed in the order of its
  picks, so that a piece keeps a step's bits; a piece's trades pack their experts straight into the
  memory wgpu copies them from; and where VRAM and RAM hold every expert a piece guesses at no next
  layer's picks. The code prompt of 1,354 tokens reads at 778 to 784 tok/s where main read it at 524,
  a read of 300 new tokens after a kept context takes 0.44 s for 0.62 (`results/archive/ornith.md`, "Reading
  a prompt").
- Ornith-1.5-35B-A3B writes with its own drafting block (block 40 of its file, llama.cpp's `nextn`)
  where `--draft 3` asks for it (`--draft K`, `--sure P`; in `run`, `serve` and `chat`): up to three drafts a pass while
  the block's confidence stays at 0.5, checked in one run of the model, the model's own pick at each
  position deciding what stays, so the text is the text without it (greedy token for token; drawn,
  the same draws for the same seed where the logits are a step's bits). The block is the lab's
  reference of it at every draft of a check file of 110 positions (`engine mtp`); its ten best and a
  greedy caller's most likely token are found on the GPU, and a run of several positions goes in a
  few submissions. The code reply of record: 140.4 tok/s where main writes 126.5, prose 126.1 where
  main writes 116.9 (with `KEYHOLE_TIMES`, the two in turn); the block takes 373 experts' room of
  VRAM, and the code prompt reads at 667 to 679 tok/s where main reads it at 791 to 794, most of it
  the recurrent layers' four copies of their state: so it is off by default
  (`results/archive/ornith-draft.md`, section 7).
- The K-quant kernels tuned on Ornith-1.5-35B-A3B's own shapes, every one the bits it gave: a batch's
  products and the experts by expert take their workgroups in blocks that the card's L2 holds, where
  in the grid's order every tile of rows read every position's input again from beyond it (a piece's
  products of 1,354 positions 1,032 to 407 ms; the code prompt read at 526 tok/s where it was 398); a
  short run of 2 to 8 positions has products of its own shapes, where it computed 8 positions
  whatever its length (a pass of 2 positions 13.4 to 10.2 ms, of 4 15.9 to 13.2); and down, the VRAM
  experts' second kernel, reads its slots before its loop and takes 8 threads to a Q6_K row of 512.
  A step's kernels run at their memory's rate plus some 2 µs a dispatch (`results/kernels-kq.md`,
  "The second pass").
- Ornith-1.5-122B (`qwen35moe`) runs exactly on the same path, its experts in three tiers: VRAM and
  RAM hold some 5,650 of its 12,288 and the rest are read from the drive when a token picks them.
  All 2,592 picks of the lab's check file and a KL of 6.2e-11, a step and a batch to the bit; 10.07
  tok/s written after the code prompt and 12.28 after the prose prompt, exact, where llama.cpp's
  Vulkan build writes 2.2; never waiting stands in for 10 to 18% of the picks and is not offered for
  it. `KEYHOLE_SSD_LOG` records each read's own bytes (a file of K-quants has matrices of two sizes)
  (`results/archive/ornith.md`, "The engine on the 122B"). Served from the launcher word `ornith-122b` and the
  app's mode, with its own vision part.
- Prompts in pieces of up to 1,024 positions; pieces of 512 or more compute their experts on the
  GPU expert by expert. With `KEYHOLE_LEND=N` (off unless set, and set by no launcher word) pieces of
  up to N positions, whose rows lend their room to experts while no long piece runs: a 1,354-token
  prompt read in 10.2 to 11.2 s for 14.2 to 15.9, but the reply after it slower than replies differ
  among themselves, 3.7 to 6.0% in exact mode (`results/qwen-read.md`).
- Two long pieces of a prompt go through the layers together, the GPU running one piece's layer
  while the CPU computes the other's experts, and the drive reading a layer's experts once for
  both: a 12,500-token prompt in 69.5 to 71.8 s for 91.6 to 94.4 (`KEYHOLE_PAIRS=0` reads them one
  after the other; `results/qwen-read.md`, "Two pieces a layer at a time").
- Qwen4-35B-A3B (`qwen4exp`, unsloth's Q8_0 GGUF) on the same engine, exact and never waiting, with
  its drafting head, from the launcher words `qwen4-35b` and `qwen4-35b-exact`: the lab's picks on
  the gate's prompt, and 78 to 80 tok/s on the code reply in exact mode with the head
  (`docs/qwen4-35b.md`, `results/qwen4-35b.md`); 67.4 and 75.5 tok/s in two sessions in the app, in
  exact mode. It sees
  pictures through its F16 vision part, its rows the lab's to 2.1e-5 (`docs/qwen4-vision.md`, section
  14), in the app and the launchers' served words.
- Qwen4-35B-A3B with its experts in 4 bits, the launcher word `qwen4-35b-q4` and the app's "Exact,
  4-bit experts": a file made once from the 8-bit one by llama.cpp's `llama-quantize` (the experts in
  IQ4_NL, everything else as it was). VRAM holds about half of the experts and serves 86 to 93% of a
  token's picks; 98 to 120 tok/s on a 600-token reply for the 8-bit file's 66 to 77, the most likely
  token the 8-bit file's at 97% of the positions (`docs/qwen4-35b.md`, section 9).
- unsloth's own GGUF files of Qwen4-35B-A3B, UD-Q4_K_M, UD-Q5_K_M and UD-IQ4_XS, exact to each
  file: experts by layer in Q4_K, Q5_K, Q6_K and IQ4_XS (Q5_K and IQ4_XS new beside the K-quants'
  kernels, on the CPU and the GPU), some fixed weights and the output in K-quants, the embedding in
  Q5_K, the n-gram table in IQ4_NL or Q5_1. The lab's picks and a KL of about 1e-9 on each file; on
  the code reply 138, 135 and 140 tok/s with the 4-bit word's settings; UD-Q5_K_M half as far from
  the 8-bit file as the 4-bit-experts file by the KL (`docs/quants.md`, `results/quants.md`). No
  launcher word starts them yet. Then the XL files, UD-Q4_K_XL, UD-Q5_K_XL and UD-Q6_K_XL, exact
  too (the embedding in IQ4_NL, experts with Q6_K gate and up), each nearer to the 8-bit file than
  the file of its name without XL; like for like 19 to 21% slower than the 4-bit-experts file, the
  CPU's K-quant experts slower a byte than IQ4_NL's in a pass of several positions.
- The CPU's K-quant experts: a few rows side by side and Q4_K's and IQ4_XS's weights by lookup, the
  same bits; from RAM within 10% of its rate for one and two inputs, up to 18% sooner for three and
  four. In the engine 2% on UD-Q4_K_XL and nothing measurable on the other files, whose CPU experts
  are mostly of one input: what they lose is how many picks fall to the CPU (like for like 11 to 22%
  slower than the 4-bit-experts file, UD-IQ4_XS 1% faster). The same kernels on AVX2 with FMA and
  F16C for a CPU without AVX-512, the same bits; `KEYHOLE_SIMD=avx2` or `scalar` takes a lower path
  than the CPU has, to check one (`results/quants.md`).
- The 8-bit words of Qwen4-35B-A3B set `KEYHOLE_WARM=64` and `KEYHOLE_HEAD_LIST=65536`: 77.3 tok/s
  for 66.5 after a session-like prompt, the same model and mode.
- Drafts copied from the context beside the head's, wherever a pass writes exactly
  (`KEYHOLE_LOOKUP=0` turns them off): up to 7 a pass, as far as a guard that counts how often such
  copies were kept lets them go. On Qwen4-35B-A3B's 4-bit file a file written again with a change
  ran at 239.8 tok/s for 125.4 and an edit's old text at 245.4 for 131.0 (7.4 and 7.5 tokens a
  pass); the prompts of record as fast as before (`results/qwen.md`, "Drafts copied from the
  context"). `engine tokens MODEL @FILE OUT.bin` makes a prompt file from a text.
- The ninth kernel pass, at Qwen4-35B-A3B's shapes (`results/qwen-kernels.md`): the VRAM experts'
  gate and up ask for a thread's whole walk at once, runs of 2 ask ahead in their products, runs of
  5 and 6 take the 2-position products' kernel; the same bits. With copied drafts, the 4-bit word
  wrote the code reply at 129.9 tok/s (7.70 ms a token) and a scripted Claude Code session at 152.2
  tok/s, where the engine of the evening before wrote 123.8 (`results/qwen4-35b.md`).
- The tenth kernel pass: a step's or short run's mixer in one kernel, the router's picks sorting as
  many places as there are experts, runs of 7 and 8 on the 4-position products' kernel (about 1.5%
  on Qwen4-35B-A3B's 4-bit word). A draft step's commands are encoded while the step before runs
  (`KEYHOLE_HEAD_AHEAD=0`: as before); `KEYHOLE_HEAD_PROFILE` times a draft step kernel by kernel.
  The same bits.
- A prompt's read on Qwen4-35B-A3B's 4-bit word 483 → 669 tok/s, Flash-Next's code prompt 172 → 188:
  the VRAM experts of a piece by expert in blocks with the halving spread, a batch's products in
  rows of 4, the moves after a piece's layer no longer waiting for the GPU first, and the n-gram rows
  taken just before their layer, a repeated row read once (`results/qwen-read.md`). The same bits.
- Between two passes: the next step's commands a checking run did not use are let go after the run's
  first submission, not before it (0.15 ms a pass); with `KEYHOLE_TABLE=1`, which the Qwen4-35B-A3B
  words set, exact mode keeps the embedding table in RAM as never waiting does, and a pass's rows
  are not read from the drive first. The server's count of drawn tokens that were the most likely
  one takes the sampler's own, not a second pass over the logits.
- The vision encoder reads F16 matrices as stored, as it reads BF16 ones: the same bytes on
  Flash-Next's pictures, with 576 MB of its weights in RAM where they took 845.
- A piece's dense products (Qwen3.8-Flash-Next's Q8_0, IQ4_NL and bf16, its head's Q4_0, the
  Ornith-1.5 routers) take their workgroups in blocks that the card's L2 holds, and give each output's
  halving to one thread where a matrix is narrow, with the same bits: a piece of 1,024 positions on
  the GPU's clock 56.0 → 44.1 ms a layer up to the picks, its products alone 1,685 → 1,089 ms. A
  prompt reads no faster for it on this PC: the drive is busy 94% of the code prompt's read (56 GB
  at 3.39 GB/s) and takes the time back (86.0 → 87.0 tok/s; 10,000 tokens at 116.8 → 117.9).
  `KEYHOLE_TIMES` splits a piece's CPU lap into the drive's waits, computing and `settle`
  (`results/qwen-kernels.md`, the seventh pass).
- The model's sparse attention past 2,050 positions (its indexer), and contexts of up to 131,072
  positions whose room in VRAM is taken from the experts only as the context fills.
- Checkpoints of the recurrent state (up to eight, in RAM), so that a prompt that differs from the
  context is read on from the latest checkpoint before the difference; one is kept where the system
  text and the tools end, so a new conversation's first request read 19 tokens in 0.81 s where it
  read 1,526 from zero in 17.29 s.
- The model's drafting head (`--head`): the same text as without it, shown at temperature 0 with
  the experts held still. Drawn as the server draws, exact mode gains 3 to 10% on two replies and 6%
  in a scripted session; the never-waiting mode loses 3% and 20% on a code reply and 23% in the
  session, so only `qwen-exact` uses the head (`docs/qwen4-mtp.md`, section 14). `engine run` draws
  as the server does with `--temperature`, `--top-p`, `--top-k` and `--seed`.
- Pictures (`--vision`): the model's vision encoder, up to 1,024 tokens a picture; Windows' decoder
  takes PNG, JPEG, GIF, BMP and TIFF, and PNG and JPEG were tested.
- Ornith-1.5's vision parts (`mmproj-Ornith-1.5-35B-BF16.gguf`, `mmproj-Ornith-1.5-122B-BF16.gguf`):
  Flash-Next's encoder in BF16 with rows of 2,048 and 3,072, which the encoder now reads, the width
  from the file and each matrix as stored. Its rows are 4.8e-6 to 2.4e-5 from the lab's 32-bit
  reference on four test pictures, and the reference is as near to llama.cpp's as llama.cpp's two
  backends are to each other; Flash-Next's rows are the bytes they were. The 35B-A3B's text model
  takes them at a picture's places with its M-RoPE positions, exactly as the lab's reference does
  (KL −1.8e-10 on an OCR prompt the model reads right); prompts with pictures render as llama.cpp's
  server and mtmd render them on both files (8 of 8). Served for the 35B-A3B (above;
  `docs/qwen4-vision.md`, section 13).
- Lighter weights behind switches that are off by default (`KEYHOLE_IQ4`, `KEYHOLE_KV16`):
  experimental, and not the same bits.
- A load leaves `KEYHOLE_SPARE_GB` of VRAM to other programs (0.5 unless set), and waits up to ten
  seconds for a card that an engine which has just ended is still giving back. An engine asked to
  stop (by the file `KEYHOLE_STOP` names) ends between its GPU submissions: ended in the middle of
  them, a writing engine made Windows reset the GPU's engine 2 times in 4, asked first 0 times in 10
  (`results/qwen-vram.md`).
- Switches that only record, for studies: `KEYHOLE_SCORES` (the router's best experts, a file) and
  `KEYHOLE_BUDGET` (VRAM's budget and use, a line a second).
- gpt-oss-120b and gpt-oss-20b, exact and never waiting, kept working under their gates.
- Ornith-1.5-122B and Ornith-1.5-35B-A3B (`qwen35moe`), their text side only: the file's architecture
  picks Qwen's format and the file's template, told by its text, rendered natively beside
  Flash-Next's in one renderer (every fixture request as llama.cpp's server renders it from the
  file); their vocabulary is Flash-Next's (329 of 329 texts); their replies are read by Flash-Next's
  reader, the form of a call being the same; and the file's sampling is taken (`results/archive/ornith.md`,
  "The engine's text side"). The 35B-A3B is served since (above).
- The experts' products in IQ4_NL and Q8_0, and the choice of the most likely token, run with AVX2,
  FMA and F16C where the processor has no AVX-512, with the AVX-512 kernels' bits (the same 16 lanes
  as two vectors of 8, added in the same order); `KEYHOLE_SIMD=avx2` or `scalar` forces a lower path.
  On the reference PC, forced, the gates kept their hashes and the 4-bit Qwen4-35B-A3B wrote 134 to
  136 tok/s for 142, Flash-Next's default mode 61.8 for 63.7 (`results/avx2.md`).
- The eleventh to fifteenth kernel passes (`results/qwen-kernels.md`), each with the same bits: the
  head's first draft step runs behind a pass's output, on the token a greedy pass would write next
  (`KEYHOLE_GUESS=0` and `KEYHOLE_BEHIND=0` turn them off); a run's delta rule is held in registers
  and its write-backs are asked for at once; the router's picks find their best by ranks in blocks
  and merges, not by a sort of every place. On Qwen4-35B-A3B's 4-bit word, the fourteenth pass wrote
  the code reply at 137.7 tok/s for 134.4 and the session-like reply at 119.0 for 115.6, and the
  fifteenth 137.1 for 135.1 and 117.3 for 116.5, each against the engine before it, in one sitting.
- Qwen4-35B-A3B's uncensored copy (OpenUncensored's 8-bit file) runs in the 4-bit-experts layout,
  exact, with the stock model's drafting head and vision part: 138.5 and 139.9 tok/s on the code
  reply (`qwen4-35b-unc`; `results/qwen4-35b.md`, "An uncensored copy").
- The launchers and the app's starts take unsloth's files and the uncensored copy by words of
  `chat.sh` (`qwen4-35b-iq4xs`, `-q4km`, `-q4kxl`, `-q5km`, `-q5kxl`, `-q6kxl`, `qwen4-35b-unc`,
  `qwen4-35b-unc-q8`), each exact to its file with the drafting head.
- Past 131,072 positions of context the 35B's keys and values are held in 16 bits
  (`KEYHOLE_KV16=1`, set by `chat.sh` there), which moves exact mode's output: at 120,000 positions
  the same most likely token at 95.2% of positions, KL 8.3e-3; the experts a full context's keys push
  out of VRAM are counted in the RAM a start locks (`results/qwen4-35b.md`).
- The shed of stale steps (`KEYHOLE_SHED`) is off by default, in `code.sh` and in the app (2026-12-05):
  making room this way lowered the quality.
- A negative result: keeping a long context's old keys and values in RAM, exact, shortens a pass by
  5% at 230,000 positions (15.5 to 14.7 ms) and lengthens it at 96,000 (20.7 to 21.4 ms); on balance
  no gain, left on its branch (`docs/negative-results.md`, "A long context's old keys and values in
  RAM").

### The server (`engine serve`)

- OpenAI's chat completions and Anthropic's Messages API on 127.0.0.1, with streaming, tool calls
  and pictures, one request at a time. Requests from web pages (an `Origin` header, or a `Host` that
  is not this PC's) are refused.
- Only what is new in a request is read; the model's own turns are kept as it wrote them.
- A cap on thinking by effort (low 1,024 tokens, medium 2,048, high 4,096, xhigh 8,192, max 16,384,
  and at most half of a reply's room); the app offers all five, and gives a reply at xhigh and max
  twice its cap, up to half of the context.
- A guard against a reply that only repeats itself, for every model served: 600 tokens in a row each
  the token up to 200 before them close Qwen's thinking as its cap does, and 2,000 with a period of
  up to 400 anywhere else end the reply as its limit does (`length`, `max_tokens`). Exact repeats
  only; on unless `KEYHOLE_LOOP_GUARD=0`.
- Stale parts of a session's history leave the prompt from a mark on (`--shed MARK`): the reasoning,
  long arguments and long results of all but the newest steps, for any client; off unless the flag
  is given (a mark of 0 is none), and given by `code.sh` for Qwen3.8-Flash-Next. The newest steps
  stay whole, four at most and only as many as leave 4,096 tokens or fewer out of their short form
  (`--shed-whole-tokens`), the newest one whatever it holds: in a session of 149 requests in the app
  nine sheds read 146,503 tokens again, 76% of them the four steps each left whole, and by that
  log's arithmetic the bound reads 78,023 again (`lab/session_log.py LOG --rules`). A shed that would
  free less than an eighth of the mark is not taken, and the short form says that the model read the
  text in full then. A long argument of a short step shows as `…`, and the note that says what it
  stands for heads the call's result; a call the model writes with `…` as a line or with one of the
  server's notes is never sent, and the model writes on after a short answer of the server's (the
  model had copied the note into 5 of 23 calls of a real session: `results/client.md`, "The
  server's note in a new call").
- Tool calls that the model writes in other shapes than its template's (JSON in the wrapper, a
  parameter's tag as the opener, a call without its wrapper, and more) are read,
  each only for a tool the request declares, and counted in the log; a call without its wrapper
  counts only where the turn ends after it, so an example quoted in an answer is not sent as a call.
- A tool call that the reply's limit would cut is ended whole, for a tool that declares it can take
  such a call. A call whose value may have been cut at a closer it quoted goes out with arguments
  that are not JSON, so that no client runs it.
- A log of counts and seconds; words only where `KEYHOLE_TEXT` asks for them, and a refused
  request's line is its kind and counts, never its message.
- `GET /v1/models` says the model's context and whether it sees pictures.

### Around it

- The Keyhole app (`Keyhole.cmd`): one window that starts, stops and restarts the engine, with a
  start screen and the engine's screen, each kept to the window; Claude Code can be opened from it
  in a terminal on the same engine. The start screen holds the model's mode, the effort and the
  context as a list each on one line, the folder, where the experts will sit, and the settings: the
  four most reached for in view (whether the model asks, the MCP server, the RAM, a LoRA adapter),
  the others folded away as a ledger, a group a line. A setting that a mode's engine does not take is
  left out of that mode's start, kept for the modes that take it, and named under the mode on the
  start screen: one rule gives what each setting's row says and what a start passes (a LoRA adapter
  set for Qwen3.8-Flash-Next no longer stops a start of Ornith-1.5, and `qwen-lean`'s lighter
  weights no longer reach the other Flash-Next modes). A conversation with nothing said yet moves
  with the tools when a start names another folder, so its first message is no longer shown as
  "held" in the folder the window opened in. A command the model runs that leaves something in the
  background (a web server started with `&`) comes back when the command itself ends; the tool's
  call had waited for the background job, and a server kept a session from going on.
- Each conversation keeps the engine's log lines of its turns beside its file (`ID.log` in the
  chats folder: each engine start's own lines first, and the host's line of each turn), so that a
  restart of the engine, which empties `results/cache/code.log`, loses none of them; deleting the
  conversation deletes its log. Qwen4-35B-A3B's modes take a context of 262,144, with the
  attention's keys and values in 16 bits there: in 32 they would take 10.7 GB of VRAM. Not yet
  measured on a load.
- The right bar and the Engine screen show the engine's memory from its load on, before any reply:
  VRAM and RAM, each a bar of the engine's part, the other programs' and what is free, by Windows'
  own counts taken every 5 s (the process's working set, its dedicated VRAM and the card's in all;
  `app/pc.mjs`), with the experts each holds and those on the drive; and this PC's parts (the GPU and
  its memory, the CPU, RAM, the drive's rate at the load). One reading of a load's lines serves the
  app and the page (`app/engine/load.mjs`); RAM's experts are counted as RAM holds them (no more than
  VRAM leaves), where the bar said RAM's room. Before the first reply the bar gives the mode's speed
  from the records. The dark look's grounds are a step lighter.
- The app's look made strict: one type scale (11, 12, 13, 15, 18, 26) and one set of corners; one lamp,
  a dot with its word (the lamp of a question had taken the question card's own class name and was
  drawn as a large diamond). The places are one switch on top of the left bar (Chat, Engine, Models);
  Open in Claude Code is in the top bar, and what runs there opens the Engine screen. The right bar in
  the order it is looked at, a fact a line where chips wrapped. Replies at 15 px, a run of tool calls
  as one card, the folder by its name, a question's buttons in their order of safety. The Engine screen
  has four figures across, the speed of each reply on a scale with its axis, the log folded, and the
  right bar folds away while it is shown. The Start page's modes are cards under their models, the
  experimental ones folded, and Start stays in view. The Models screen in the same manner: a card a
  model under its name, its state a dot and a word, a file a row (what it is, its name, its size), the
  folder under the title and **Change folder…** beside it, and the two cards side by side where there is
  room, so that every model's button is in view at the window's first size; its buttons no longer take
  the Start page's foot, which stays in view, and so stuck to the window's foot in each card.
- The app in narrow windows and the light look, after pictures of every screen in both looks at 1240,
  760 and 480 pixels (`app/tests/preview.mjs`, which now also lists any text under 4.5:1, any text cut
  with no sign and any control past the window's edge): with no engine running, or on the Engine screen,
  a window of 760 pixels or less drew the screen in a column of 236 pixels (the left bar's, which had
  folded away); the placeholders ("default", the message box's) were 3.5:1 in the dark look and 4.2:1 in
  the light, now 5:1 or more; the folder's chip over the chat no longer loses its name to a long title; a
  mode's name wraps in a narrow window where it was cut; the shelf's three tracks are of one length, as
  one scale must be. `Keyhole.exe`'s window can be made no smaller than 480 by 560.
- The Start page as one list of model, file and mode, with downloads and defaults from this PC: under each
  model its files by their published names (one catalog, `app/models/catalog.mjs`: a file's shards with their
  paths, sizes and SHA-256, its packing in a line, its modes), each with its size, packing, state (on this PC,
  download, progress, pause, made here, being checked) and modes as the choices; no speed estimates. Files
  added: unsloth's UD-Q5_K_M, UD-Q4_K_M and UD-IQ4_XS of Qwen4-35B-A3B (exact, as the 4-bit-experts file runs),
  OpenUncensored's 8-bit file; the XL files listed greyed while the engine is checked on them. The engine
  starts from a file and a mode (`app/engine/modes.mjs`, the flags by the file's kind), each pair a word of
  `chat.sh`'s, which gains `qwen4-35b-q5km`, `qwen4-35b-q4km`, `qwen4-35b-iq4xs` and `qwen4-35b-unc-q8`; a kept
  word is the same file and mode. From this PC's RAM and GPU (`app/fit.mjs`): the RAM to lock, the VRAM, the
  longest context in 32-bit keys, reckoned once (at the first run they become the settings: every field shows a
  number, a default one dimmer; the RAM's row offers the figure where the RAM set leaves a chosen file's experts on
  the drive; the RAM counts the experts a full context's keys push out of VRAM), a mark on each file ("fits this PC", or "reads N GB from the drive") and two
  tags among the files that fit: "fastest" (the like-for-like times of results/quants.md) and "nearest the 8-bit file" (the
  lowest KL). unsloth's UD-Q4_K_XL, UD-Q5_K_XL and UD-Q6_K_XL, exact (`qwen4-35b-q4kxl`, `-q5kxl`, `-q6kxl`; 16, 17 and 17 GB). A shard two files share is fetched once and hard-linked;
  the Models screen checks a file by its SHA-256 and deletes one.
- The GPU's resets in the app: at each start of the engine, for the time since its last look, and when
  an engine ends by itself, the app reads Windows' record of the display driver's resets without admin
  rights (`app/resets.mjs`: the System log's event 4101, and Windows Error Reporting's `LiveKernelEvent`
  reports with code 141 or 117, a report sent again counted once) and tells each reset once, with its
  time to the second: a line in the engine's log and so in the conversation's, under the engine's end on
  the Start page, and on the Engine screen. On the project's PC the reports had the resets and the
  System log had no 4101.
- `Keyhole.exe` (`app/native`, Tauri 2 on WebView2): the app in a window of its own, in place of the
  Edge window, around the same host and page. It starts the host with no console, opens Windows' own
  folder and file dialogs for the page (no PowerShell 7 needed for them), opens a reply's links in the
  default browser, runs once at a time, and when it is closed lets the host stop the engine and end.
  WebView2 draws without the GPU and runs no extension, as the Edge window did; it takes fewer
  processes and less memory than the Edge window (`results/client.md`, "What the app's window and host
  take"). `node app/main.mjs` still opens the Edge window, and `Keyhole.cmd` with it.
- `code.sh` (Claude Code on the engine, started with `--bare`), `chat.sh`, `serve.sh`. Their words
  for Qwen3.8-Flash-Next: `qwen` (the default), `qwen-exact`, and, experimental, `qwen-lean`,
  `qwen-fixed8` and `qwen-q8` (`docs/modes.md`); for Ornith-1.5, `ornith` and `ornith-122b`, both
  exact, the 122B with 26 GB of RAM for experts and its warm-up's tracked twin. The scripts and the app
  leave 1.2 GB of VRAM to other programs, and ask an engine to stop before they end it.
- Three tools for Claude Code (`code-tools.mjs`): a file writer for the working folder, web search
  and web fetch.
- Keyhole's own chat window (`chat/`, `docs/chat.md`): a page in a window of its own and a host that
  runs the model's tool calls (read, write, edit, commands, search, the web) and asks first where
  `SECURITY.md` says; a change the file tools made can be undone; the app offers it beside
  Claude Code. A status line over the message box says what the turn does, its time and its tokens;
  the engine's figures stand in a panel of the side bar; the page follows the end only while the
  reader is there.
- The app's page, after a review: an undo in a conversation that went on after the engine was
  started again puts back the file of the row it was asked on (the engine numbers its calls anew at
  each start; the host now gives each call an id of its own); an Esc that closes a picture no longer
  stops the reply too; a thinking cut off by a stop says "Thought"; the left bar, the right bar's
  card and the Engine screen are no longer drawn again under a focused row, a "Delete?" or a
  half-typed folder; the Start page takes one column wherever its middle is narrower than 860
  pixels (at the window's first size with the engine running, the effort's "max" was under the
  settings); a host that does not answer, a picture that cannot be read, a copy the clipboard
  refused and a folder dialog that failed are said, no longer silent.
- One MCP server for the chat window and for Claude Code (`chat/mcp.mjs`): the app's setting "MCP
  server" picks a stdio server of Claude Code's configuration by name, and `KEYHOLE_MCP` gives the
  same one to Claude Code through `code.sh`. A server whose tool definitions are 24,000 characters
  or fewer is offered as it is; a larger one through three tools that find, describe and call its
  tools (one of 263 tools: 316,471 characters of definitions offered in 1,248). In the chat window
  every call is asked first, as a command is; Claude Code asks by its own rules.
- The lab (`lab/`): the 32-bit reference, the studies of every record, and a simulator of the tier
  rules (`lab/sim.py`); `lab/qfixed8.py` takes `KEYHOLE_FIXED8`'s 0.38 GB from the publisher's 8-bit
  file by range requests, checked by its SHA-256.
- Probes of the PC (`rigprobe/`, `ssdprobe/`, and `engine/src/bin/vramtake.rs`, which takes the
  GPU's memory in steps beside an engine) and a kernel benchmark (`engine/src/bin/kbench`).
  `ssdprobe` times reads by size (neighbouring matrices read together, as one read or each into a
  place of its own, and pieces of one), within a span of the file or a fresh copy of it (`--span`,
  `--copy`, `write`), and builds against the store as it is; `ssdprobe/ssdlog.py` says how long the
  drive stood idle within each part of a run.
- Documents: setup, architecture, modes, benchmarks, limits, negative results, prior art, and the
  records of every measurement (`results/`), among them studies whose answer was no: reading experts
  ahead by the router's runners-up (`results/qwen-ahead.md`), the drafting head in the
  never-waiting mode (`docs/qwen4-mtp.md`, section 14), and reading an expert's neighbours in the
  file together, which halves the drive's rate on Flash-Next's file as it lies on the drive, where
  a fresh copy of it reads twice as fast (`results/qwen-read.md`, "The drive by read size").
- Setup: the model's large file written anew in order after its download (`docs/setup.md`, step 4).
  On the project's drive a prompt then reads at 145 to 147 tok/s where it read at 85 to 93, a
  never-waiting reply writes at 48 tok/s for 43 to 46 and an exact one at 31 for 21 (40 with its
  drafting head, for 25), with the same bytes (`results/qwen-read.md`, "The file written anew": 137
  and 47.6 two hours later; gpt-oss-120b's file gained as much, the 8-bit file did not need it).
  A prompt's piece of 1,024 positions is still the drive's after it: busy 95% of the piece at 5.7
  GB/s, so a faster GPU or CPU could give it 5% at most (`results/qwen-kernels.md`, the eighth pass).
  `refresh.sh WORD` does it in one command for each of a launcher word's files over 1 GB, safely: it
  holds the rig, refuses when space is short, compares the copy byte for byte before it takes the
  name, and keeps the old file as `.as-downloaded` unless told `--delete-old`. Every load says the
  rate the drive gave its reads (`the drive: ... GB/s`), and the app's look at this PC says when the
  last load's was under 4 GB/s, with that command.
- `rig.sh`: a job's timers no longer hold the caller's pipe open, so a call whose output is piped
  returns when its job ends, not at its time limit.
- The app's preview pane, its first part: the files the model writes and edits, beside the chat
  (`docs/app.md`, "Files beside the chat"). The right bar has a switch, Engine and Files: the files the
  conversation changed, newest first, with what happened last and when, and those it only read, folded.
  **Open** on each write's and edit's row opens the file in the pane, between the chat and the right bar,
  with a divider whose width is kept; the left bar folds to its signs and the right bar to a strip while
  it is open, and Esc closes it. **Code**: the text coloured and numbered, Wrap and Copy, following the
  end while the model writes it; read only until **Edit**, then Save (Ctrl+S) and Cancel (Esc), which
  asks first where changes would be lost; a save never goes over a change it has not seen: where the model
  changed the file meanwhile, the pane says so and offers Keep mine or Take theirs. **Changes**: each write
  and edit of the conversation's and each save of yours as a line diff of its own (`app/web/diff.js`),
  unified or side by side, and **Undo this edit**, which asks first where later changes would go with it or
  the file would be removed. The host keeps each change's text before and after (up to 1 MB), and the
  model is told of a save or an undo with the next message. Files over 1 MB, binary files, files outside
  the folder and files through a link out of it are not shown.
- The preview pane's live preview: a page of the folder with its CSS and scripts, run in a frame from a
  second server of the host's (`app/host/preview.mjs`: 127.0.0.1, a port and a random path of its own, read
  only, the folder alone, no part with a leading dot), sandboxed with scripts alone, so it cannot reach the
  app; Sandboxed and Network on say so. It is loaded again when a file of the folder changes (the host
  watches the folder, `app/host/watch.mjs`), its errors and warnings counted under it (a short script the
  server puts before the page's own sends them to the app's page alone, and gives the page storage the
  sandbox refuses it), at desktop, tablet and phone widths. Markdown is drawn as replies are, SVG and
  pictures as pictures. The model's tool Show opens a file there (never asked, once a reply, without the
  focus), offered while the setting "Let the model open the preview" is on, and the system text names what
  the person can preview. The right bar stays beside the chat with no engine running, so a conversation's
  files open without one; the Edge window asks before it closes with an edit not saved.
- The preview pane's third part: **Preview** on a reply's code blocks of HTML, SVG and Markdown, each in a tab of
  its own (a page served from the app's memory by the preview's server, in the same sandbox, its relative
  addresses the folder's files); JSON pretty-printed, CSV and TSV as a table, a PDF in the browser's own viewer.
  **Network on** is a switch: off, a page and an SVG are served with a content security policy of the
  preview's server alone, so that a page cannot send the folder's files elsewhere (one that goes to another
  address itself still can). `Keyhole.exe`'s close button asks the page first and waits while the person is
  asked about an edit not saved, or 3 s for a page that does not answer (`app/native/src/window.rs`; checked by
  `cargo check`, not yet run). A conflict under an edit names the model once the conversation's record of its
  change has come, which the folder's watch can tell of first.
- The app's settings are a place of their own, **Settings**, the fourth in the left bar's switch (`docs/app.md`,
  "Settings"): a card a group in two columns, each setting with two lines of what it does, the settings the
  chosen start does not take folded at the end, and **Find a setting**, a filter by name or words (`/` or Ctrl+F,
  Enter to the first found, Esc to empty it). The Start page keeps what a start needs beside the files, pinned
  while they scroll: the effort, the context, the RAM (the same field and note as in Settings), the folder and
  **All settings**. Its list is shorter: only the chosen model's files open, the other models a line each with how
  many of their files are on this PC; in a model, the files on this PC first, a download on its way and the chosen
  file, the rest folded under "N more to download". The settings card was at the foot of the Start page, below
  the window's first size.
- The Start page lists only the model files on this PC (a Model list, then its modes with a line of what each
  does), and says "No models detected" with **Go to Models** where there are none. The Models screen is in the
  catalog's order (Qwen4-35B-A3B, its uncensored copy, Qwen3.8-Flash-Next), downloads each file with Pause,
  Resume, Cancel and Retry, checks each shard by its SHA-256, and says how a file made on this PC is made
  (the IQ4_NL-experts file, the head's 4-bit copy). This PC's defaults (RAM, VRAM, context) are reckoned at the
  first run (`app/fit.mjs`); an earlier build's function of that name never ran, and now does.
- The records and lab scripts of the models the engine no longer runs moved to `results/archive/` and
  `lab/archive/`, each folder with a README, and every reference to them was fixed. `docs/check-links.mjs`
  checks every relative link and anchor of the repository's Markdown files as GitHub reads them
  (`node docs/check-links.mjs`). The README opens with a banner (`assets/banners/keyhole/`), and its
  numbers table and its model files section cover both families.

### Known limits

One PC, Windows only, one request at a time, a full context slower than an empty one, no task
answered with any of the models' files or `qwen-fixed8` (so which file answers better is not
known), and a mode writing code better or worse than exact not tested: `docs/limits.md`.
