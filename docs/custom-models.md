# Your own model files

The engine runs files of the architecture qwen4exp: Qwen4-35B-A3B and Qwen3.8-Flash-Next as the catalog has them, and
other people's files of the same models, fine-tunes among them, in the packings the engine computes (F32, F16, BF16,
Q4_0, Q5_1, Q8_0, IQ4_NL, Q4_K, Q5_K, Q6_K and IQ4_XS: from 4 to 8 bits). Such a file is given by its path; three things
then differ from a file of the catalog, each with a flag, and `engine inspect` says what a start would find before
anything loads. The app's "Use own model" takes the same files and asks `inspect` first ([app.md](app.md)). A fine-tune
the catalog lists, Swift-Qwen4-35B-A3B's files in unsloth's recipes, needs none of this: the app downloads and starts
them as a model of its own, with the stock model's head and vision file ([qwen4-35b.md](qwen4-35b.md), section 11).

The record of what was measured is [results/custom-models.md](../results/custom-models.md).

## The n-gram table: --ple

Qwen4-35B-A3B has a table of 20.5 billion values that its n-gram layer reads a few rows of a token
(`per_layer_token_embd.weight`, which others call the engram or PLE table; [qwen4exp.md](qwen4exp.md)). A fine-tune never
trains it, so a fine-tune's files often leave it out (banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF leaves it
out of every file), and it is given apart:

```
engine serve FINE-TUNE.gguf WARM.bin --ple TABLE.gguf ...
```

`TABLE` is any file that holds the table, in any packing whose rows the engine reads (Q4_0, Q5_1, Q8_0 or IQ4_NL),
whatever the model's own packing:

- a file of the table alone (`Qwen4-35B-A3B-PLE-Q8_0.gguf`, 21.8 GB);
- unsloth's `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (11.5 GB), or its Q5_1 and Q8_0 copies;
- the second file of unsloth's split Qwen4-35B-A3B files (`Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` holds the
  table alone), read without the first: a PC that runs unsloth's files has the table already;
- any file of a split model that holds it, read with that model's other files.

Every command that reads a model takes the flag. A table given takes the place of one the model's file holds, and its
shape must be the model's: a table of another width or too few rows is refused, naming both. With `--ple`, a file of the
model's split that is not there is passed over where the files that are and the table hold every tensor the split counts
(`split.tensors.count`): unsloth's first file alone runs with any table.

A model whose file has no table, started without `--ple`, stops before anything loads with a line that says which files
hold one. Without `--ple` nothing else changes: the same file loads as before, to the bit (results/custom-models.md).

## Packings with no product where they are

The engine computes each fixed weight by a product of the packings its files hold there: the attention's projections and
the shared expert in Q8_0, the mixers in Q8_0, IQ4_NL or one K-quant for every layer, and so on ([quants.md](quants.md)).
Other people's files hold some of them otherwise:

- a LoRA merged into a file keeps the tensors it touched in F16: the Fable-5 distill's Q8_0 file has 220 of them (the
  attention's projections, the linear attention's `attn_qkv_gate` and `ssm_out`, the shared expert);
- a file llama-quantize made in Q4_K_M from BF16 holds the mixers, the output mixer and the n-gram projections in Q4_K
  and Q6_K by layer: 344 tensors of the Fable-5 distill's Q4_K_M file.

Such a tensor, or the group of tensors one product serves, is repacked in Q8_0 as it loads, as ggml-quants.c packs Q8_0
(`engine/src/qwen4/fit.rs`), and the load says which:

```
  repacked in Q8_0 as they load, 220 tensors the engine has no product for in their file's packing there: 10 attn_q.weight (F16); ...
```

Q8_0 holds a tensor of 4 to 6 bits finer than its file does; an F16 one loses what Q8_0 does not hold, at most half a
step of its block of 32 (the block's largest weight over 127), so the model computes close to its F16 file and not as llama.cpp computes it
in F16. The files of the catalog never need it and nothing of theirs is repacked. The embedding table, the n-gram table
and the routed experts are read as their files have them; a file whose embedding is F16, or whose experts are of a packing
the store does not compute, is refused by name.

## The drafting head: --mtp

A start writes with a drafting head ([qwen4-mtp.md](qwen4-mtp.md)) by one of:

| Flag | Head |
|---|---|
| `--mtp default` | the first that fits of: the `mtp-*.gguf` files beside the model (the 4-bit copies first), those in the folders beside its folder (the app keeps Qwen4-35B-A3B's in `models/Qwen4-35B-A3B-GGUF`), and the model's own file where it holds its head as a last layer in Q4_0 or Q8_0 |
| `--mtp FILE` | that file's |
| `--mtp off`, `--no-mtp` | none |
| `--head FILE` | that file's, as before: a head that does not fit stops the load |

A head fits where its architecture is the model's, its last block is a head layer in Q4_0 or Q8_0 throughout (its norms
F32, its indexer BF16), and its embedding, its attention and its experts are of the model's shapes and vocabulary. With
`--mtp`, one that does not fit, or a default that finds none, is said and left out, and the model writes without a head:

```
MTP: default, models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf (Q4_0)
MTP: warning: no drafting head fits this model beside it or in its file (FILE: its head is Q4_K, where the head's kernels read Q4_0 or Q8_0); writing without one
```

A head that fits may still draft worse for a fine-tune, whose weights moved from the base model's that the head was
trained beside. Whether it helps is measured, not checked: `engine run ... --tokens N` says `with the head: P passes,
T tokens a pass; M drafts made, K kept`, and a served reply's line says its passes, drafts made and kept
(KEYHOLE_TURNS). In exact mode the head never changes the text, only how fast it is written: compare the two runs'
`written:` lines and their speed. Compare a fine-tune and its base model on each one's own reply, cut before either
ends or repeats itself: the stock 4-bit head drafted 3.33 tokens a pass on the first 290 tokens of Swift-Qwen4-35B-A3B's
code reply and of the stock model's, where the 3,000 tokens of "Measure this PC" gave 5.28 and 4.22 on two texts that
were mostly not a reply ([results/swift.md](../results/swift.md)).

## Before a start: inspect

```
engine inspect MODEL.gguf [--ple TABLE.gguf] [--mtp default|off|FILE | --head FILE] [--vision MMPROJ.gguf] [--warm WARM.bin] [serve's flags] [--json]
```

reads the files' headers alone (no GPU, no RAM held, a second or so) and says: the architecture and the packings, the
model's shape and which model of the catalog it is of (`family`), where its n-gram table comes from or that it is
missing, the tensors the load would repack, whether the file holds every setting and tensor the load reads in a packing
it reads, its tokenizer (a pre-tokenizer the engine knows) and the chat format's special tokens, the head the flags
choose or why each one tried does not fit, whether a vision file is the model's, whether a warm-up trace given with
`--warm` is of this model, the values of `serve`'s flags given after the model, and the kernel shapes a load would take
on this PC's card ([setup.md](setup.md#tune-for-this-card)): in its JSON `tune` (the state `/health` says), `tune_entry`
(the tune file's entry of this card and model that the load's rule finds, as the file holds it: its date, driver, verdict
and shapes; null where there is none) and `tune_covers` (false for a file a tune does not cover). It ends with status 1
where a start would stop. With `--json` it is one object, for the app. `serve` and `chat` make the same checks before they load, so a
wrong input ends a start in a second, its file or flag named, not after the load.

## The server's name for the model

`/v1/models` and every answer name the model by its file, without the extension and a split's `-00001-of-00002`
(`Qwen4-35B-A3B-UD-IQ4_XS`), or by `--name NAME`. Its `keyhole` part also says the model's file, the table's file where
`--ple` gave one, the head's mode (`mtp`) and whether a head writes (`drafting`).
