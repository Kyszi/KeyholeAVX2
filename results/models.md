# Downloaded models

**Status:** the model files the engine runs, each with its Hub repository, revision, sizes and SHA-256, as the app's catalog (`app/models/catalog.mjs`) records them, and the files made on this PC from them with how they are made; then the licenses read. The catalog is the list the app downloads from and checks each file against; this page is the same list as a reader needs it, with the downloads of the first weeks (some for models the engine no longer runs) at the end. A "not used yet" in a table is as of the day it was written. Numbers of the day: [now.md](now.md).

The engine runs two families: Qwen4-35B-A3B (with an uncensored copy) and Qwen3.8-Flash-Next. Files are anonymous `hf download`s (no account token sent) or the app's own downloads from `https://huggingface.co/REPO/resolve/REVISION/PATH`; the app checks every shard's size and SHA-256 against the catalog. Everything lives in `./models` on the PC's Fanxiang S790 2 TB NVMe.

## Qwen4-35B-A3B

Flash-Next's architecture smaller: 40 layers of 256 experts, 35 billion weights ([docs/qwen4-35b.md](../docs/qwen4-35b.md)). Repository `unsloth/Qwen4-35B-A3B-GGUF`, revision `85a51187d937d87d799be9a10fa30732ee31432c`; every file is one name of two parts (`-00001-of-00002.gguf`, `-00002-of-00002.gguf`), in the folder of its name in the repository (`Q8_0/`, `UD-Q4_K_M/`, ...). A second part that is the n-gram table alone is the same bytes in several files (a hard link here: the SHA-256 repeats in the table).

| File | Part 1: bytes, SHA-256 | Part 2: bytes, SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-Q8_0` (every matrix Q8_0) | 38,232,743,776, `f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8` | 21,760,487,616, `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `Qwen4-35B-A3B-UD-Q5_K_M` | 27,017,822,816, `413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e` | 15,360,344,256, `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| `Qwen4-35B-A3B-UD-Q4_K_M` | 23,664,328,800, `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-IQ4_XS` | 20,516,282,464, `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-Q4_K_XL` | 24,719,106,144, `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-Q5_K_XL` | 27,838,636,640, `763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a` | 15,360,344,256, `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| `Qwen4-35B-A3B-UD-Q6_K_XL` | 30,450,999,392, `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d` | 21,760,487,616, `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

Three more of its files, under 4 bits, from the same repository at revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`, each second part UD-IQ4_XS's ([results/quants.md](quants.md), "The files with packings under 4 bits"):

| File | Part 1: bytes, SHA-256 | Part 2: bytes, SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q3_K_XL` | 19,360,743,520, `8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-Q2_K_XL` | 16,161,538,144, `f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-IQ2_XXS` | 11,876,524,128, `a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

What each file packs its experts in, and how each reads and speeds: [results/quants.md](quants.md) ([docs/quants.md](../docs/quants.md)). The two extras, from the repository at the first revision:

| Extra | Path | Bytes | SHA-256 |
|---|---|---|---|
| the drafting head, `mtp-Qwen4-35B-A3B-Q8_0.gguf` (its release of 2026-12-07, at the revision `252c8a4`; the release before it was `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89`: [qwen4-35b.md](qwen4-35b.md), "The drafting head of 2026-12-07") | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2,006,805,984 | `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6` |
| the vision file, `mmproj-F16.gguf` | `mmproj-F16.gguf` | 899,283,200 | `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` |

**Made on this PC** (not downloaded; `llama-quantize` is a tool of llama.cpp, build b12977 here, which Keyhole does not include):

| File | Bytes | How |
|---|---|---|
| `Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf`, the 8-bit file with its routed experts in IQ4_NL | 21,723,963,232; SHA-256 `216a378946c5bd49c14f0da25df02e9c0d517d7b6b2e49779d7366453b8ad145`; its second part is the 8-bit file's, 21,760,487,616 | `llama-quantize --allow-requantize --keep-split --tensor-type ffn_gate_exps=iq4_nl --tensor-type ffn_up_exps=iq4_nl --tensor-type ffn_down_exps=iq4_nl Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf Qwen4-35B-A3B-Q8_0-experts-IQ4_NL Q8_0 16`, 445 s the first time (about 7 minutes) ([results/qwen4-35b.md](qwen4-35b.md), "The experts in 4 bits"; [docs/qwen4-35b.md](../docs/qwen4-35b.md), section 9) |
| `mtp-Qwen4-35B-A3B-Q4_0.gguf`, the head in 4 bits | 1,069,870,560 | `llama-quantize --allow-requantize --output-tensor-type q4_0 --token-embedding-type q4_0 mtp-Qwen4-35B-A3B-Q8_0.gguf mtp-Qwen4-35B-A3B-Q4_0.gguf Q4_0 16`, about 3 seconds |

## Qwen4-35B-A3B-GSQ-RCO

ISTA-DASLab's files of the same model in 2.75 to 4.5 bits a weight ([results/quants.md](quants.md), "The files with packings under 4 bits"). Repository `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, revision `38e9fe264223145a2c0b52e77d569da0a1161e9f`, license tag `apache-2.0`. A build is one file at the repository's root, `Qwen4-35B-A3B-GSQ-RCO-NAME-00001-of-00002.gguf`; its second part is the n-gram table the repository keeps once for every build, `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21,760,487,616 bytes, `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`), which is the stock 8-bit file's second part byte for byte and is put, or linked, in `models/Qwen4-35B-A3B-GSQ-RCO-GGUF/` under the build's name with `-00002-of-00002`. The repository's table in BF16 (`ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, 40.96 GB by its card) is not downloaded: the engine does not read it. The drafting head and the vision file are the stock model's.

| File | Part 1: bytes, SHA-256 |
|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` | 20,924,383,520, `1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374` |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL` | 18,772,705,568, `4e2eb154f46317735a9d6ab93e6dc20526b648d2e3840ce6e8e543e8dbd735ad` |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K` | 16,614,736,160, `9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5` |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS` | 14,460,526,880, `34b840dd43e0fe8a261718571c7e0d114a201cdf2369e2bdbe492ee292d1a6fe` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` | 16,613,949,728, `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` | 15,537,914,144, `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| `Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL` | 14,462,927,136, `a8b4b6a39d44fb17547b1fecf2882d59cd9b49de3c2c67ac666c2cbccfc28de8` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S` | 13,386,391,840, `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11` |

## Qwen4-35B-A3B-Uncensored

OpenUncensored's edit of the model: a refusal direction taken out of the weights that write to the residual stream in layers 8 to 33 ([docs/qwen4-35b.md](../docs/qwen4-35b.md), section 10). Repository `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`, revision `81a0b3d826fcfb27cdc3a04ee91df94218a451d7` (downloaded 2026-12-04). It uses the stock model's drafting head and vision file.

| File | Bytes | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-Uncensored-Q8_0.gguf` (experts and projections Q8_0, the mixers and `ssm_beta_alpha` BF16, the n-gram table in the same file) | 59,402,710,592 | `5bfd1e957ebb901c1737ba6253f1fa1aa4bf1047355a06c4903d48028eb3580f` |

**Made on this PC:** `Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf`, 42,971,934,272 bytes, SHA-256 `2272e6c6eff61aaab005379e8b380002aa876e73b1a5b20cb8548f32aebbb602`: `lab/gguf_retype.py` writes the small tensors the download has in BF16 as the stock file has them (193 of 882 tensors), then `llama-quantize` puts the experts in IQ4_NL; about 9 minutes in all (the 90 s and 434 s of [results/qwen4-35b.md](qwen4-35b.md), "An uncensored copy"). The two commands are in [docs/qwen4-35b.md](../docs/qwen4-35b.md), section 10.

## Qwen3.8-Flash-Next

Repository `ggml-org/Qwen3.8-Flash-Next-GGUF`, revision `a3e717e66206086bffa2be26abbbf22e84e93f36` (written `a3e717e66206` in the records). Downloaded 2026-11-25 and 2026-11-27; every local file's size equals the size the Hub lists.

| File | Bytes | SHA-256 | What for |
|---|---|---|---|
| `Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf` | 10,945,568 | `fff211678a8e954f8872998f549728653e3e4a285af2cee9c1d2e4017cc488f7` | metadata, tokenizer, chat template |
| `Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf` | 102,037,963,584 | `cda8655e452be8307cc4035a6aabe9c6e000ad0be5d6a9281f79d7573cd41a96` | the 1056 tensors: experts in IQ4_NL, the rest Q8_0, the n-gram table Q4_0 |
| `Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf` | 10,945,568 | `f4ad75b0b71b50c63359a3f3a36b4886e74a8ed464eb7d1f6c5680c742825f2e` | the 8-bit file's metadata: the 4-bit file's first part but for `general.file_type` |
| `Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf` | 162,613,871,424 | `f83d260b401e8ae5e64bd1ed5b9ec5017521e0804364bac844dbeae244fc8c64` | its 1056 tensors: the 4-bit file's, with every IQ4_NL tensor in Q8_0 ([results/qwen-q8.md](qwen-q8.md)) |
| `mtp-Qwen3.8-Flash-Next-Q4_0.gguf` | 2,199,652,640 | `a27ac69780379db307a1aabbd9ab1aaf8e9df935c0609d505629dc60455a22de` | the drafting head |
| `mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` | 616,703,104 | `b2e9b5e4a44c107f8867e67dbf09b607fd99ae33c1a97a60a6720aeb252a9dad` | the vision encoder |

Also fetched, not in the catalog:

| Repo | Revision | File | Bytes | What for |
|------|----------|------|-------|----------|
| ggml-org/Qwen3.8-Flash-Next-GGUF | main on 2026-11-25, not pinned | `dflash-Qwen3.8-Flash-Next-Q4_0.gguf` | 350,635,552 | the DFlash 2 draft model, measured once and not pursued |
| unsloth/Qwen4-35B-A3B-GGUF | `3260a77d6f04` | `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (SHA-256 `6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca`) | 240,357,440 | Qwen4-35B-A3B's DFlash 2 draft model (a conversion of `RadixArk/Qwen4-35B-A3B-Dflash2`, Apache 2.0), measured once against the drafting head in llama.cpp and not pursued ([qwen4-35b.md](qwen4-35b.md#the-dflash-2-draft-model-of-2026-12-09-against-the-drafting-head-fewer-tokens-a-pass-at-every-depth-2026-12-11-not-built)) |
| ggml-org/Qwen3.8-Flash-Next-GGUF | `a3e717e66206` | 51 byte ranges of the 8-bit file (its table's first 128 KiB and the 50 runs of the 100 always-used tensors) | 378,232,832 | fetched once by `lab/qfixed8.py --fetch`, which writes the side file of `KEYHOLE_FIXED8`, `Qwen3.8-Flash-Next-fixed-Q8_0.gguf`: 378,108,576 bytes, SHA-256 `63337a727792a2d1bc2a5aa950f2aeb0be87a861461a548b92b1e5cfda42541b`, byte for byte what the script copies out of the whole file ([results/qwen-mixed.md](qwen-mixed.md)) |
| nazeshinjite/Qwen3.8-Flash-Next-Abliterated-LoRA | dee8e0177e4e61efdaa3fb7128c40d6ab7a085d4 | `HUIHUI-V2-Qwen3.8-Flash-Next-LoRA-F32.gguf` | 2,299,936 | a LoRA adapter (rank 1, 96 pairs in F32), the one `KEYHOLE_LORA` was checked with ([results/qwen-lora.md](qwen-lora.md)); SHA-256 `349022ca699f47205837b45f99e8a372077c0a1428920603d00b3b80bb31ee0f`; license tag "other" (`qwen-community-1.0`) |

```
hf download ggml-org/Qwen3.8-Flash-Next-GGUF mmproj-Qwen3.8-Flash-Next-Q8_0.gguf mtp-Qwen3.8-Flash-Next-Q4_0.gguf Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf --local-dir models/Qwen3.8-Flash-Next-GGUF
```

Also fetched for reading, not for running: llama.cpp's source at the tag of the build on disk
(`tools/llama.cpp/src-b12675`, 235 MB, `git clone --depth 1 --branch b12675`), and the transformers
modelling file for this architecture with its configuration (`tools/qwen4exp-ref/`, 144 KB). No new
llama.cpp build was needed for Flash-Next: b12675 runs the architecture; Qwen4-35B-A3B's
pre-tokenizer needed a later one (b12977, [results/qwen4-35b.md](qwen4-35b.md), "On llama.cpp").

## Removed

The files of models the engine no longer runs (gpt-oss-20b and gpt-oss-120b, Ornith-1.5-122B and
Ornith-1.5-35B-A3B, Qwen3.8-27B and its drafting head, and OLMoE-1B-7B with the WikiText-2 evaluation
set the first studies used) were downloaded between 2026-11-24 and 2026-11-28 and are not in the
catalog. Their records, with the commands that name those downloads, are in
[archive/](archive/README.md), and the earlier version of this page is in the repository's history.

## Licenses and cards, as read (2026-11-27)

What each page said on that day, for `NOTICE` and `CREDITS.md`. The model pages were read as web pages
(their license tag and the sentences quoted); the license files were downloaded. The licenses of the
removed models' files, read on the same days, are in this file's history; Qwen4-35B-A3B's and its
uncensored copy's were not read for this page.

| What | Page | What it says |
|---|---|---|
| Qwen3.8-Flash-Next | `huggingface.co/Qwen/Qwen3.8-Flash-Next` (a gated repository) | license tag `qwen-community-1.0`; its `LICENSE` file is titled "Qwen Community License 1.0", "Copyright (c) 2026 Qwen"; the card's citation names the authors "Qwen Team", institution "Alibaba Group" |
| its GGUF files | `huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF` | license tag "other"; "This model is automatically converted using https://github.com/ggml-org/convert"; "Includes a Q8_0 mmproj for the vision encoder, MTP sidecars (Q8_0 / Q4_0) and a DFlash2 draft sidecar (BF16 / Q8_0 / Q4_0) for speculative decoding"; source models: Qwen's and `incoai/Qwen3.8-Flash-Next-DFlash2` |
| the DFlash 2 draft model | `huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2` | license tag `apache-2.0`; by Inco AI; "It is not a standalone language model: it runs inside a speculative decoding server and drafts tokens for the target model to verify"; cites the DFlash paper of Chen, Liang and Liu |
| the LoRA adapter (read 2026-11-28, from the card downloaded with it) | `huggingface.co/nazeshinjite/Qwen3.8-Flash-Next-Abliterated-LoRA` | license `other`, `license_name: qwen-community-1.0` |
| Pillow | `raw.githubusercontent.com/python-pillow/Pillow/main/LICENSE` (1,457 bytes, SHA-256 `15181e7363dca9aed78b79bebebc7fde7f1814b8bd311ea3b87ae8ccadfc185b`) | "Like PIL, Pillow is licensed under the open source MIT-CMU License"; copyright Secret Labs AB, Fredrik Lundh and contributors, Jeffrey 'Alex' Clark and contributors |
| Unicode's data | `www.unicode.org/license.txt` (1,995 bytes, SHA-256 `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96`) | "UNICODE LICENSE V3"; "Copyright © 1991-2026 Unicode, Inc." |
| Qwen4-35B-A3B's GSQ-RCO files (read 2026-12-20, from the card downloaded with them) | `huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | license `apache-2.0`; `base_model: Qwen/Qwen4-35B-A3B`, `base_model_relation: quantized`; "We mainly recommend **Q3_K** for a good balance between speed and quality"; "We recommend the BF16 table, the precision of the checkpoint: all results in this card were measured with it. If the 41 GB download or the disk space is a problem, download the Q8_0 table (21.76 GB) instead" |
| the Apache License 2.0 | `www.apache.org/licenses/LICENSE-2.0.txt` (SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`) | this repository's `LICENSE`, unchanged |

Not read: poppler's own license (its repository's page refused the request, its mirror's file is gone, and
the README of the Windows build states none: "This repository does not build Poppler"); the license text of
the Qwen Community License beyond its title and first lines.

The check file of the gate (`verify ... model-check-qwen.bin`), which the lab writes from the model, is
90,955,088 bytes on that PC.
