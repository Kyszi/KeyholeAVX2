# Qwen3.8-Flash-Next (`qwen4exp`): images

This page is the reference for how a picture becomes what Qwen3.8-Flash-Next's text model reads: the
encoder, the join to the text model, video as far as it differs, and how the engine's encoder was checked
(2026-11-25 and 26). Section 13 (2026-11-28) is the record of Ornith-1.5's vision parts (a model the engine no longer runs), and section 14 (2026-12-04) of Qwen4-35B-A3B's. The model itself is in
[qwen4exp.md](qwen4exp.md); the costs it gives are measured on this PC and dated where they stand.

## What holds today

As of 2026-12-11, checked against the engine's code (`engine/src/qwen4_vision.rs`, `engine/src/server/pictures.rs`,
`engine/src/qwen4/picture.rs`) and the launchers (`chat.sh`, `app/engine/modes.mjs`, `app/settings.mjs`); the table
after this section gives each section's standing.

- **Which models and modes.** Both models the engine runs see still pictures, each through its own vision part:
  Flash-Next's `mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` (Q8_0, its `ffn_down` F16) and Qwen4-35B-A3B's `mmproj-F16.gguf`
  (every matrix F16, rows of 2,048; [section 14](#14-f16-matrices-as-stored-and-qwen4-35b-a3bs-vision-part-2026-12-04)),
  which serves its uncensored copy too. Every launcher word of either model gives the engine `--vision FILE` where the
  file is there and the model is served (the app, Claude Code, `serve.sh`; not `chat.sh`'s own chat in the terminal),
  unless `KEYHOLE_VISION=0` or the app's setting "Vision" is off. Exact and never waiting alike: a picture's rows
  enter the text model at its embedding and every layer after is the same ([section 6](#6-into-the-text-model)).
- **What a request may hold** (`look`, `picture_text`): a picture in a user's message or in a tool's result, as the
  Messages API's `image` block with a base64 source (how Claude Code sends a Read of a picture file) or as chat
  completions' `image_url` with a `data:` URL. No other URL is fetched. Windows' decoder (WIC) reads it from the
  request's bytes (on Linux the `image` crate, the same less TIFF, its JPEG pixels a few values from WIC's: `docs/setup.md`, "Linux"): PNG, JPEG, GIF, WebP, BMP, TIFF, known by their first bytes before WIC sees them, so that no other
  installed decoder is handed a request's bytes (`decoded_format`; PNG, BMP and one JPEG were run,
  [section 12](#12-not-covered)). One that
  cannot be read, and every picture where the server has no vision part, is a line of text: a request is not refused
  for a picture. Video is not taken ([section 7](#7-video-what-differs) is read, not built).
- **Its size** ([section 2](#2-from-a-file-to-pixels); `target_size`): tokens of 32 x 32 pixels, at least 8 and at
  most 1,024 unless `serve --picture-tokens N` (`PICTURE_TOKENS`; llama.cpp's cap is 4,096): a 1920 x 1080 screenshot
  becomes 1344 x 768, 1,008 tokens. It stands in the prompt as `<|vision_start|>`, an `<|image_pad|>` a token,
  `<|vision_end|>`, and its tokens count as the prompt's in `usage`, in the limits and in the refusals.
- **The encoder** (`qwen4_vision.rs`, [sections 3 to 5](#3-patches-their-embedding-and-their-place)): the 27 blocks,
  the merge and the projection on the GPU, in f32 on weights read as the file stores them (Q8_0, BF16, F16). Its
  weights are read when the first picture comes that the server has no rows of, and kept from then on (834 MB of RAM;
  since 2026-12-07); all of its VRAM, 224 MB for pictures at the cap, is made then, and no picture after makes any
  (since 2026-12-08). Where VRAM has no room for it, that request is refused with what was lacking and the engine goes
  on ([section 10](#10-for-the-engine-and-the-server)).
- **The join** (`qwen4/picture.rs`: `Qwen4::see`, `pictured`, `rotary`; [section 6](#6-into-the-text-model)): the rows
  stand at the picture's places, the n-gram layer hashes 248056 there, and the rotary positions are (p0, p0 + row,
  p0 + column), the text after the picture going on from p0 + max(nx, ny).
- **Kept between requests**: a picture's rows, by the FNV-1a hash of its bytes, for as long as the conversation sends
  it; what the context keeps of a prompt compares a picture by that hash (`until`); a picture's base64 text seen lately
  is known without decoding it again (`KEYHOLE_PICTURE_TEXTS=0`: decoded and hashed every time).
- **Measured**: the engine's rows against the lab's, 7.8e-6 to 2.8e-5 on Flash-Next's file
  ([section 13](#13-ornith-15s-vision-parts-the-same-encoder-in-bf16-2026-11-28)) and 9.0e-6 to 2.1e-5 on
  Qwen4-35B-A3B's (section 14), the gate 1e-4; the join on Flash-Next, all 5,088 picks the lab's, `b3f40095388f8a21`
  (section 10); in the server, 1.1 to 2.1 s to read the vision part the first time, then 0.11 s to encode 64 tokens and
  0.90 s for 1,008 (section 10); on Qwen4-35B-A3B's file 0.47 s for 1,008 since 2026-12-17, the attention 0.15 and
  the four products 0.25 of it, where 0.1.16 took 0.77 ([sections 15](#15-where-an-encodes-time-goes-2026-12-16) and
  [16](#16-the-encoders-kernels-a-second-pass-2026-12-17)). What was not run is in [section 12](#12-not-covered).

## The sections, by standing

"Holds": what the engine does today, as the section says.

| section | standing |
|---|---|
| [1. Names and conventions](#1-names-and-conventions) | holds |
| [2. From a file to pixels](#2-from-a-file-to-pixels) | holds: the engine sizes by llama.cpp's rule (at least 8 tokens) with the server's cap of 1,024, and decodes with WIC |
| [3. Patches, their embedding and their place](#3-patches-their-embedding-and-their-place) | holds (`qwen4_vision.rs`) |
| [4. The 27 blocks](#4-the-27-blocks) | holds (`qwen4_vision.rs`) |
| [5. The merge and the projection to 2560](#5-the-merge-and-the-projection-to-2560) | holds; Qwen4-35B-A3B's rows are 2,048 wide (section 14) |
| [6. Into the text model](#6-into-the-text-model) | holds: the join (`qwen4/picture.rs`) |
| [7. Video: what differs](#7-video-what-differs) | read in the references, not built |
| [8. Where llama.cpp and transformers differ, for still images](#8-where-llamacpp-and-transformers-differ-for-still-images) | holds as a record of the two references; the engine follows the lab's choices |
| [9. What an image costs here](#9-what-an-image-costs-here) | a study of 2026-11-25; its advice to keep the weights in RAM was built; today's costs are in section 10 |
| [10. For the engine and the server](#10-for-the-engine-and-the-server) | holds: what was built, dated; then the plan of its day, as written |
| [11. How this was checked (2026-11-25)](#11-how-this-was-checked-2026-11-25) | holds: the lab against llama.cpp, the base of the engine's gate |
| [12. Not covered](#12-not-covered) | of 2026-11-25 and 26, with notes where something was run since |
| [13. Ornith-1.5's vision parts: the same encoder in BF16 (2026-11-28)](#13-ornith-15s-vision-parts-the-same-encoder-in-bf16-2026-11-28) | history: a model the engine no longer runs; its BF16 products hold |
| [14. F16 matrices as stored, and Qwen4-35B-A3B's vision part (2026-12-04)](#14-f16-matrices-as-stored-and-qwen4-35b-a3bs-vision-part-2026-12-04) | holds |
| [15. Where an encode's time goes (2026-12-16)](#15-where-an-encodes-time-goes-2026-12-16) | a measurement of 0.1.16's encoder and how to make one; section 16 is what was built on it |
| [16. The encoder's kernels, a second pass (2026-12-17)](#16-the-encoders-kernels-a-second-pass-2026-12-17) | holds (`qwen4_vision.rs`) |

Sections:

- [What holds today](#what-holds-today)
- [The sections, by standing](#the-sections-by-standing)
- [1. Names and conventions](#1-names-and-conventions)
- [2. From a file to pixels](#2-from-a-file-to-pixels)
- [3. Patches, their embedding and their place](#3-patches-their-embedding-and-their-place)
- [4. The 27 blocks](#4-the-27-blocks)
- [5. The merge and the projection to 2560](#5-the-merge-and-the-projection-to-2560)
- [6. Into the text model](#6-into-the-text-model)
- [7. Video: what differs](#7-video-what-differs)
- [8. Where llama.cpp and transformers differ, for still images](#8-where-llamacpp-and-transformers-differ-for-still-images)
- [9. What an image costs here](#9-what-an-image-costs-here)
- [10. For the engine and the server](#10-for-the-engine-and-the-server)
- [11. How this was checked (2026-11-25)](#11-how-this-was-checked-2026-11-25)
- [12. Not covered](#12-not-covered)
- [13. Ornith-1.5's vision parts: the same encoder in BF16 (2026-11-28)](#13-ornith-15s-vision-parts-the-same-encoder-in-bf16-2026-11-28)
- [14. F16 matrices as stored, and Qwen4-35B-A3B's vision part (2026-12-04)](#14-f16-matrices-as-stored-and-qwen4-35b-a3bs-vision-part-2026-12-04)
- [15. Where an encode's time goes (2026-12-16)](#15-where-an-encodes-time-goes-2026-12-16)
- [16. The encoder's kernels, a second pass (2026-12-17)](#16-the-encoders-kernels-a-second-pass-2026-12-17)

How a picture becomes what the text model reads, written so that the engine and the server can
be built from it without reading llama.cpp. The text model itself is `docs/qwen4exp.md`; this
document adds what an image changes there (section 6). Still images in full; video only as far
as what differs (section 7).

**Status (2026-11-28; the model was dropped on 2026-12-04, so this is history).** Ornith-1.5's two vision parts were this encoder in BF16 with rows of 2,048
and 3,072 (section 13): the engine's encoder read them, and Ornith-1.5-35B-A3B's text model took
their rows as Flash-Next's does. The engine's other model with a picture today is Qwen4-35B-A3B (section 14).

**Status (2026-11-26).** The engine has all of it for still images: the encoder, the join to the
text model and pictures in the server (section 10 says what is built and how it was checked).

**Status (2026-11-25).** Written from code, then checked by running it: `lab/qwen4_vision.py`
implements sections 2 to 5 and `lab/qwen4.py` section 6; section 11 gives the numbers against
llama.cpp b12675, and every number in this document says how it was produced. Sources, read
where they concern still images:

- llama.cpp b12675 (`tools/llama.cpp/src-b12675`, the build the project runs): `tools/mtmd/models/qwen3vl.cpp`
  (the graph), `mtmd-graph.cpp` (`build_inp_temporal_merge`, `resize_position_embeddings`,
  `build_norm`, `build_ffn`, `build_attn`), `mtmd-model.cpp` (hyperparameters, limits, token
  counts), `mtmd-subcontext.cpp` (the encoder's positions), `mtmd-image.cpp` (sizes, resize),
  `mtmd.cpp` and `mtmd-helper.cpp` (prompt layout, the text model's positions),
  `ggml/src/ggml-cpu/ops.cpp` (`ggml_mrope_cache_init`, rotary, interpolation),
  `src/models/qwen4exp.cpp` and `src/llama-kv-cache.cpp` (the n-gram stand-in token).
- transformers (`main`, in `tools/qwen4exp-ref/`): `modeling_qwen4_exp.py` (the vision classes,
  `get_rope_index`, the text rotary), `vision_utils.py` (19,192 bytes, fetched 2026-11-25:
  position ids, interpolation), `image_processing_qwen2_vl.py` (12,023 bytes), `processing_qwen3_vl.py`
  (9,628 bytes) and `video_processing_qwen3_vl.py` (16,865 bytes), all fetched 2026-11-25; the model's
  `preprocessor_config.json` (390 bytes) and `video_preprocessor_config.json` (385 bytes), fetched
  from its Hugging Face page the same day (it has no `processor_config.json`).
- The projector file `models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf`
  (616,703,104 bytes, 588.1 MiB): its 28 metadata keys and 334 tensors, read with
  `lab/gguf_bytes.py` `header()` (dump in `results/cache/qwen-vision/headers.txt`).

## 1. Names and conventions

As `docs/qwen4exp.md` section 1. In addition: a **patch** is 16 x 16 pixels; a **token** (of the
image) is 2 x 2 patches, 32 x 32 pixels, and is what the text model reads as one position. c =
1152 is the encoder's width. LN(v) = (v - mean(v)) / sqrt(var(v) + 1e-6) · γ + β, the variance
without Bessel's correction (`clip.vision.attention.layer_norm_epsilon` = 1e-6).
GELU_tanh(v) = v/2 · (1 + tanh(sqrt(2/π) (v + 0.044715 v³))); GELU(v) = v/2 · (1 + erf(v / sqrt 2)).

## 2. From a file to pixels

1. **Decode** the file to 8-bit RGB. A fourth (alpha) channel is dropped, not blended
   (llama.cpp's `stb_image` asked for 3 channels does this).
2. **Size.** With W x H the picture's size and F = 32:
   ```
   W' = max(F, round(W / F) · F),  H' = max(F, round(H / F) · F)          round: half to even
   if W' H' > max · F²:  β = sqrt(W H / (max · F²));  W' = max(F, floor(W / β / F) · F), H' likewise
   elif W' H' < min · F²: β = sqrt(min · F² / (W H));  W' = ceil(W β / F) · F, H' likewise
   ```
   min and max are tokens. **The model's own processor** (`preprocessor_config.json`:
   `shortest_edge` 65,536 and `longest_edge` 16,777,216 pixels) has min = 64, max = 16,384, in
   Python floats. **llama.cpp** has min = 8, max = 4,096 (`set_limit_image_tokens(8, 4096)`; the
   projector file holds no limits; `--image-min-tokens`/`--image-max-tokens` change them), in f32.
   The rule is the same; only the limits differ, and they matter for large pictures (section 9).
3. **Resize** to W' x H' when that is not the size already: bicubic with a = -0.5, the kernel
   widened by the ratio when shrinking (antialiased), separable, the horizontal pass first, each
   pass rounded to 8 bits. llama.cpp reproduces Pillow's integer arithmetic exactly (weights
   rounded to 22 fractional bits, `resize_pillow` in `mtmd-image.cpp`; `lab/qwen4_vision.py`
   `resize` is a copy). The model's processor resizes with torchvision's bicubic on 8-bit
   tensors (same filter, int16 weights): a pixel can differ by one level between the two.
4. **Scale** each channel: x = (v / 255 - 0.5) / 0.5, so x ∈ [-1, 1]
   (`clip.vision.image_mean` = `image_std` = [0.5, 0.5, 0.5]).

A W' x H' picture is gh x gw = H'/16 x W'/16 patches and ny x nx = H'/32 x W'/32 tokens.

**Tokens a picture costs** (`python lab/qwen4_vision.py sizes`; tokens of the image alone, the
two markers around it add 2):

| picture | llama.cpp (8 to 4,096 tokens) | the model's processor (64 to 16,384) |
|---|---|---|
| screenshot 1920 x 1080 | 1920 x 1088: 60 x 34 = **2,040** | the same |
| screenshot 2560 x 1440 | 80 x 45 = 3,600 | the same |
| laptop screen 1366 x 768 | 1376 x 768: 1,032 | the same |
| phone photo 4032 x 3024 (12 MP) | 2336 x 1760: 73 x 55 = **4,015** | 4032 x 3008: 126 x 94 = **11,844** |
| phone photo 1600 x 1200 | 1600 x 1216: 1,900 | the same |
| page, A4 at 300 dpi, 2480 x 3508 | 1696 x 2432: 53 x 76 = 4,028 | 2496 x 3520: 78 x 110 = 8,580 |
| page, A4 at 150 dpi, 1240 x 1754 | 1248 x 1760: 2,145 | the same |
| icon 64 x 64 | scaled up to 96 x 96: 9 | scaled up to 256 x 256: 64 |

## 3. Patches, their embedding and their place

**Order.** The encoder holds the patches in *merge order*: tokens row by row (token (r, c) for r
< ny, c < nx), and within a token its four patches top-left, top-right, bottom-left,
bottom-right. Patch i is at patch row 2·(i div (4 nx)) + ((i div 2) mod 2) and patch column
2·((i div 4) mod nx) + (i mod 2). Every per-patch operation below is the same in any order; the
order matters for the merge (section 5), which takes four consecutive patches. (transformers:
the processor's `patchify`; llama.cpp: the permutes in `qwen3vl.cpp`.)

**Patch embedding.** A patch is 768 numbers in the order (channel, y, x), y and x 0..15 within
the patch. The checkpoint's kernel is 3D (time 2 x 16 x 16) and a still picture fills both
time slices with the same frame, so the two slices add up:

```
e = (W₀ + W₁) · patch + b          W₀ = v.patch_embd.weight, W₁ = v.patch_embd.weight.1, each F32 [16, 16, 3, 1152]
                                     (1152 rows of 768 in the patch's order), b = v.patch_embd.bias F32 [1152]
```

**Position table.** `v.position_embd.weight` F32 [1152, 2304]: a learned 48 x 48 grid, row
r·48 + c for grid row r, column c. It is resampled to the gh x gw patch grid by bilinear
interpolation with corners aligned and added to e:

```
sy = row · 47 / max(gh - 1, 1),  sx = col · 47 / max(gw - 1, 1)
y0 = floor(sy), y1 = min(y0 + 1, 47), fy = sy - y0  (x likewise)
pos = (1-fy)(1-fx) T[y0, x0] + (1-fy) fx T[y0, x1] + fy (1-fx) T[y1, x0] + fy fx T[y1, x1]
h⁰ = e + pos
```

(transformers: `get_vision_interpolation_indices_and_weights(..., "bilinear", align_corners=True)`;
llama.cpp: `ggml_interpolate` with `GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS`,
which uses the same formula with the ratio in f32.) There is no class token and no layer norm
before the first block.

## 4. The 27 blocks

Every patch attends to every patch of its picture: no mask, no window, no causality. 16 heads
of 72. The tensors of block l (`v.blk.l.`), all of them read by every patch:

| tensor | dims | type | bytes |
|---|---|---|---|
| `ln1.weight`, `ln1.bias`, `ln2.weight`, `ln2.bias` | [1152] each | F32 | 4 x 4,608 |
| `attn_qkv.weight` | [1152, 3456] | Q8_0 | 4,230,144 |
| `attn_qkv.bias` | [3456] | F32 | 13,824 |
| `attn_out.weight` | [1152, 1152] | Q8_0 | 1,410,048 |
| `attn_out.bias` | [1152] | F32 | 4,608 |
| `ffn_up.weight` | [1152, 4304] | Q8_0 | 5,268,096 |
| `ffn_up.bias` | [4304] | F32 | 17,216 |
| `ffn_down.weight` | [4304, 1152] | **F16** | 9,916,416 |
| `ffn_down.bias` | [1152] | F32 | 4,608 |
| **a block** | | | **20,883,392** |

(`ffn_down` is F16 because its rows are 4,304 long, not a multiple of 32, so they cannot be cut
into Q8_0 blocks: it is 43% of the projector's bytes.)

```
x       = LN(h; ln1)
q, k, v = split(W_qkv · x + b_qkv)        q = [0:1152], k = [1152:2304], v = [2304:3456]; head m is [72 m : 72 m + 72] of each
q, k    = Rot2D(q), Rot2D(k)              per head, below
a_m     = softmax_s( q_m · k_m(s) / sqrt(72) )  over all patches s of the picture
h       = h + W_out · (Σ_s a_m(s) v_m(s))_m + b_out
x       = LN(h; ln2)
h       = h + W_down · GELU_tanh(W_up · x + b_up) + b_down
```

**Rot2D** turns a head of 72 by the patch's own row and column (patch units, 0-based):
for k = 0..17, θ_k = 10000^(-k/18); dims k turn by row · θ_k and dims 18 + k by col · θ_k, each
dim i < 36 paired with i + 36:

```
(v_i, v_{i+36}) ← (v_i cos φ_i − v_{i+36} sin φ_i,  v_i sin φ_i + v_{i+36} cos φ_i),
φ_i = row · θ_i for i < 18,   φ_i = col · θ_{i-18} for 18 ≤ i < 36
```

All 72 dims turn (none is left alone). (transformers: `Qwen4ExpVisionRotaryEmbedding`, rows
then columns, `rotate_half` over 72; llama.cpp: `ggml_rope_multi` in vision mode with sections
[18, 18, 18, 18] and the positions [row, col, row, col], `GGML_ROPE_TYPE_VISION`, base 10000.)

## 5. The merge and the projection to 2560

```
m      = LN(h²⁷; v.post_ln)                    per patch, F32 [1152] weight and bias
u_t    = (m_{4t}, m_{4t+1}, m_{4t+2}, m_{4t+3}) ∈ R^4608     the four patches of token t, in merge order
out_t  = W₂ · GELU(W₁ · u_t + b₁) + b₂          W₁ = mm.0.weight Q8_0 [4608, 4608] (22,560,768 bytes), b₁ = mm.0.bias F32 [4608]
                                                W₂ = mm.2.weight Q8_0 [4608, 2560] (12,533,760 bytes), b₂ = mm.2.bias F32 [2560]
```

out is ny·nx rows of 2,560 (the text model's width), token t = r·nx + c covering pixels
32r..32r+31, 32c..32c+31. This is all: no further norm, no scale; the model has no "deepstack"
features (`deepstack_visual_indexes` is empty, `clip.vision.is_deepstack_layers` all false),
so an image enters the text model only through these rows, at its embedding.

**The GELU here is the exact one** in transformers (`nn.GELU()` in
`Qwen4ExpVisionPatchMerger`); llama.cpp computes it with the tanh form (`FFN_GELU` →
`ggml_gelu`). The blocks' GELU is the tanh form in both (`gelu_pytorch_tanh`). Section 11 gives
what that does to the numbers.

The projector in all (`lab/gguf_bytes.py` on the file, summed in the report):

| part | bytes |
|---|---|
| 27 blocks | 563,851,584 |
| patch embedding (two time slices, bias) | 7,082,496 |
| position table | 10,616,832 |
| `post_ln`, merger | 35,132,416 |
| **all 334 tensors** | **616,683,328** (448,931,056 weights) |

## 6. Into the text model

**The prompt.** The chat template writes an image as `<|vision_start|><|image_pad|><|vision_end|>`
(248053, 248056, 248054); the processor repeats `<|image_pad|>` once per image token. So an
image of ny x nx tokens is ny·nx + 2 positions of the sequence. llama.cpp's mtmd does the
same: its marker `<__media__>` becomes `<|vision_start|>`, the image, `<|vision_end|>`.

**Embedding.** At the image's positions the token embedding is replaced by the rows of section
5, in order (transformers: `masked_scatter` at `image_token_id` 248056; llama.cpp: the image
is a batch of embeddings). The four residual streams start equal to that row, as for a token.
Nothing else in the text model knows the position holds an image: the same layers, the same
causal attention (an image token reads the image tokens before it, not after:
`mtmd_decode_use_non_causal` is false for this projector), the same experts.

**The n-gram layer** (`docs/qwen4exp.md` section 8) hashes token id **248056 at every image
position**, as transformers does (its `ple_input_ids` are the prompt's ids, the placeholder
there) and llama.cpp does (`qwen4exp.ple.image_token_id` 248056 stands in for an embedding
position, in `llm_graph_input_qwen4exp_ple::set_input` and in the cache's `ext.tok` for later
batches). So the image's first token has the context (248056, `<|vision_start|>`, the token
before it), the second (248056, 248056, `<|vision_start|>`), and `<|vision_end|>` (248054,
248056, 248056). llama.cpp finds a cached predecessor by position; across the gap the image
leaves in the positions (below) it falls on an image cell, which also holds 248056, so it
agrees with transformers' sequence order. The image's table rows are the same for every
picture: only the gate (from the residual) and the convolution differ.

**Rotary positions (M-RoPE).** Every token has three positions (t, h, w). Frequency i of the
64 rotary dims (i = 0..31, pairs (i, i + 32) as in `docs/qwen4exp.md` section 7) turns by the
position of axis **i mod 3**: t for i = 0, 3, …, 30 (11 frequencies), h for i = 1, 4, …, 31
(11), w for i = 2, 5, …, 29 (10). These are `rope.dimension_sections` [11, 11, 10, 0]
interleaved (llama.cpp `GGML_ROPE_TYPE_IMROPE`; transformers `mrope_interleaved`,
`recomposition_frequencies`). The positions:

```
text token at p:            (p, p, p)                         llama.cpp: [p, p, p, 0]
image starting at p0,       token (r, c) of its ny x nx grid:  (p0, p0 + r, p0 + c)
the token after the image:  p = p0 + max(nx, ny)
```

With all three equal, a text token turns exactly as the text-only document says. An image
takes ny·nx places in the sequence but only max(nx, ny) positions: a 1920 x 1080 screenshot is
2,040 tokens and 60 positions. (transformers `get_rope_index`, `get_vision_position_ids`;
llama.cpp `mtmd_image_tokens_get_decoder_pos`, `mtmd_image_tokens_get_n_pos`.)

So **the token's place in the sequence and its rotary position are no longer the same
number.** Everything that counts tokens keeps counting tokens: the cache, the linear
attention's recurrence and convolution, the n-gram convolution, and the indexer's blocks of 4
(cut in sequence order: llama.cpp's cells, transformers' visible indices). Only the rotations
use (t, h, w): the attention's q and k, the indexer's query, and a pooled indexer key, which
is turned by the positions of its block's **first token** (llama.cpp `new_pool_pos`, "M-RoPE
position of each new block's first member"; transformers `group_starts` into the full
positions).

**The sparse attention starts sooner.** The indexer reads every block while a query has at
most 512 complete blocks before it, that is below 2,051 tokens (`docs/qwen4exp.md` section 7),
and tokens, not positions, count: one screenshot (2,042 tokens) and a question pass it.

## 7. Video: what differs

Not checked by a run; read in transformers' `video_processing_qwen3_vl.py`,
`processing_qwen3_vl.py`, `vision_utils.py`, `get_rope_index`, and llama.cpp's mtmd.

- **Frames**: sampled uniformly at 2 per second (`fps` 2, at least 4 and at most 768 frames),
  all resized to one size by the same rule with a budget over all frames
  (`video_preprocessor_config.json`: 4,096 to 25,165,824 pixels in all).
- **Two frames make one temporal patch**: e = W₀ · frame₀ + W₁ · frame₁ + b (the two slices of
  the kernel now see different frames). An odd count repeats the last frame.
- **Each pair is encoded like a picture of its own**: the same position table and 2D rotary,
  and attention only within the pair (`cu_seqlens` per temporal patch).
- **Prompt**: before each pair the text `<{t:.1f} seconds>` (t the mean time of its two
  frames), then `<|vision_start|>`, the pair's tokens on `<|video_pad|>` (248057),
  `<|vision_end|>`. In M-RoPE each pair is placed as an image at the position where it starts
  (t = p0, so the temporal axis does not count frames: the timestamps in text do).
- **n-gram**: transformers hashes 248057 at video positions; llama.cpp hashes 248056 at every
  embedding position, image or video. They differ here; for still images they agree.
- Cost: a minute at 2 fps and 640 x 360 is 60 pairs of 20 x 11 = 220 tokens: 13,200 tokens.

## 8. Where llama.cpp and transformers differ, for still images

| | transformers (the model) | llama.cpp b12675 |
|---|---|---|
| token limits | 64 to 16,384 | 8 to 4,096 by default |
| resize | torchvision bicubic on uint8 | Pillow bicubic, exact integer copy |
| merger's GELU | exact (erf) | tanh form |
| arithmetic | bf16 checkpoint | Q8_0 weights; on the CPU, activations rounded to 8 bits for Q8_0 products and to f16 for the F16 one and for GELU's table; on Vulkan, flash attention |
| n-gram context inside a long image | sequence order: 248056, 248056 | an image of more tokens than a micro-batch (`n_ubatch`, 512 by default) is decoded in pieces, and the first token of each later piece finds its predecessors at positions p0 − 1 and p0 − 2 (`get_prev_tokens`, "before the chunk"): `<|vision_start|>` and the token before it. Read, not run; our test images are 64 tokens. |

The lab's reference computes the model in f32 from the file's weights, with llama.cpp's
limits and resize (so that pictures go in alike), and the exact GELU; `--tanh-merger` gives
llama.cpp's.

## 9. What an image costs here

**Weights: 0.617 GB**, read once per picture (not per token). Beside the text model's 4.61 GB
of fixed weights they would take the room of 223 experts of 2.76 MB in VRAM, for something
used once per picture. They need not live there: uploaded at the 19.1 GB/s the rig measured
from RAM to VRAM (`results/rig.json`), all 27 blocks take 32 ms, a block 1.1 ms. **Keep them in
RAM or on the SSD and stream each block's 20.9 MB to the GPU as the encoder reaches it**; the
scratch VRAM is the activations (for a 1920 x 1080 screenshot: 8,160 patches x 1152 x 4 bytes
= 38 MB a buffer, 140 MB for the MLP's hidden layer, no n² matrix with a flash-style
attention): about 0.4 GB while an image is encoded.

**Compute** per picture, counted from the shapes (matrices: 2 x 15.2 M weights x 27 blocks per
patch, the merger 2 x 33 M per token; attention: 4 n² x 1152 per block):

| picture | tokens | patches | matrices | attention | all |
|---|---|---|---|---|---|
| test OCR or shapes picture | 64 | 256 | 0.22 TFLOP | 0.01 | 0.22 |
| test page 640 x 384 | 240 | 960 | 0.81 | 0.11 | 0.92 |
| screenshot 1920 x 1080 | 2,040 | 8,160 | 6.86 | 8.28 | **15.1** |
| llama.cpp's cap | 4,096 | 16,384 | 13.8 | 33.4 | 47.2 |
| phone photo at the model's limits | 11,844 | 47,376 | 39.8 | 279 | 319 |

The attention grows with the square of the patches and dominates from about 7,000 patches.

**Time, measured** with llama.cpp's own encoder on this PC (`lab/qwen4_vision_llama.py embd`,
the second of two encodes in one process, so that compiling the GPU's pipelines is not
counted; one run each, other work on the PC):

| picture | Vulkan (RX 7900 GRE) | CPU (8 threads) |
|---|---|---|
| test page, 240 tokens, 0.92 TFLOP | 0.07 s (the first encode; the second not taken) | 2.1 s |
| screenshot 1920 x 1080, 2,040 tokens, 15.1 TFLOP | **1.03 s**: 14.7 TFLOP/s | 28.9 s: 0.52 TFLOP/s |

So on the GPU an encoder as good as llama.cpp's costs about 1 s per screenshot; on the CPU
half a minute. Our engine's kernels would have to reach llama.cpp's: these are matrix
products over thousands of rows, where the engine so far has mostly matrix-vector kernels. (Built since: the engine's encoder takes
0.90 s for 1,008 tokens, section 10.)

**Context, and the text model's own work, cost far more than the encoder.** A screenshot is
2,042 positions of context: every one of them runs through all 48 layers of the text model as
a prompt token (it reads experts like any token). At the 15 tok/s the engine read prompts
then, that is 136 s (Flash-Next's code prompt reads at 190.36 tok/s since, [results/now.md](../results/now.md)); at the 77 tok/s that gpt-oss-120b's prompt batches reached (a model the engine no longer runs), 27 s
(computed, not measured). Against a context of 16,384 to 32,768 tokens, one screenshot is 6% to
12% of it, and a phone photo at the model's own limit (11,846) most of it: **the server should
cap an image's tokens** (llama.cpp's 4,096, or lower) and say so.

## 10. For the engine and the server

**Built (2026-11-25): the encoder alone**, `engine/src/qwen4_vision.rs`: a picture file in
(Windows' WIC: PNG, JPEG, ...), [tokens][2560] f32 rows and the grid (nx, ny) out, on the GPU,
its own kernels for all of the list below. `engine vision MMPROJ PICTURE OUT.bin [--max-tokens
N] [--against LAB.npy ...]` checks it against `lab/qwen4_vision.py embed`'s rows (the first
file a gate at 1e-4).

**Built (2026-11-26): the join to the text model, and pictures in the server.** What the rest
of this section proposed, and where it was built otherwise:

- **The join** (`engine/src/qwen4/picture.rs` today, `engine/src/qwen4.rs` then: `Qwen4::see`, `Picture`, `pictured`, `rotary`). The caller
  names the sequence's pictures by place; a run reads a picture's rows where its tokens stand
  (the caller's token there is 248056, which the n-gram layer hashes), and the rotary table's
  rows of those places are (first, first + row, first + column), the text after it going on
  from first + max(nx, ny). There are no two counters and no three positions in a kernel: the
  rotary table was read by place already in the three kernels that use it (the attention's q
  and k, the indexer's query, the pooled key by its block's first place), so its rows are
  written as their places are run, once a picture has been seen, and a place's position
  follows from the list of pictures. Checkpoints and going back are by place and unchanged. A
  sequence without pictures writes nothing: `verify --still` keeps `f6619eb5c28cdb77`.
- **Its gate** is the lab's pass of the OCR prompt of section 11 (106 positions, 64 of them
  the picture; `lab/qwen4.py model-check` of `ocr-exact`), through the prompt's batch path:
  ```
  $E verify $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/qwen-vision/join/ocr-check.bin --vram-gb 9 --still --batch 128 --picture ROWS.bin
  ```
  ROWS.bin is `engine vision`'s OUT.bin (u32 nx, u32 ny, the rows). With the lab's own rows
  (`join/ocr-lab-rows.bin`): all 5,088 picks, KL -3.6e-9 on average (the reference's own
  rounding), the same most likely token at 106 of 106, h′ within 1.4e-5, hash
  `b3f40095388f8a21`. With the engine's encoder's rows (`engine/ocr.bin`, 7.8e-6 from the
  lab's by the order of f32 additions): all 5,088 picks, KL -3.1e-9, 106 of 106, h′ within
  1.5e-4: **that is the tolerance the encoder's f32 path leaves**, ten times the join's own
  and no pick moved. And where the indexer chooses (the lab's pass with `--top-k 8`,
  `join/ocr-k8-check.bin`, the engine with `--top-k 8`): all 5,088 picks, KL 2.2e-9, 106 of
  106, hash `45611d264a198bd2`: the pooled keys turn by their block's first place as section
  6 says. One run each.
- **The server** (`engine serve ... --vision MMPROJ.gguf [--picture-tokens N]`,
  `engine/src/server.rs` "Pictures", and `engine/src/server/pictures.rs`): a picture in a user's message or a tool's result (the
  Messages API's `image` block with a base64 source; chat completions' `image_url` with a
  `data:` URL) is decoded from the request's bytes by WIC, resized at once to the size the encoder
  takes (a request's pictures are held at that size until they are encoded, never all at their
  own; at most 256 pictures a request, `MOST_PICTURES`, more are refused), and stands in the prompt as
  `<|vision_start|>`, nx · ny times `<|image_pad|>`, `<|vision_end|>`. Rows are kept by a hash
  of the picture's bytes (FNV-1a, 64 bits) while the conversation sends the picture, and what
  the context keeps of a prompt compares a picture by that hash. Without `--vision` a picture
  is a line of text, as is one that cannot be read. `count_tokens` decodes the picture for
  its size (not only its header).
- **The cap is 1,024 tokens** (`server::PICTURE_TOKENS`; llama.cpp's is 4,096): a 1920 x 1080
  screenshot becomes 1344 x 768, 42 x 24 = 1,008 tokens. Measured in the server at that size,
  beside the loaded model (context 4,096, 24 GB of RAM, one run each): the encoder takes 0.40
  to 0.46 GB of VRAM for a second (15.40 GB in use before and 15.86 at the most, which is the
  budget itself, so the report may have stopped there; never waiting with the head 15.40 and
  15.80), which is the 0.5 GB the hot set leaves
  free, so a higher cap would need experts' room; 16-pixel text is read right at it (two rows
  of a 28-row ledger asked for); its 1,008 tokens are read with the prompt at 110 to 118
  tok/s and are 3% of a context of 32,768.
- **The weights are read when the first picture comes that the server has no rows of, and kept**
  from then on (since 2026-12-07; before, they were let go once that request's pictures were
  encoded, and read again for each request with a new picture, 0.33 to 0.61 s when the file was
  in the system's cache): 1.1 to 2.1 s to read and prepare them (834 MB of
  RAM), then 0.11 s to encode 64 tokens, 0.14 s for 100, 0.90 s for 1,008. The
  hot set and the experts' RAM are never smaller for it, and a session without pictures holds
  nothing of the encoder. Ten new pictures in ten requests, when the part was let go after each:
  15.42 GB of VRAM in use before each, the first as the tenth.
- **All of the part's VRAM is made when it is read, and no picture after makes any** (since
  2026-12-08): the block being run, the patch embedding, the merger's two matrices and the
  encoder's working buffers (`Work` in `qwen4_vision.rs`), these sized for the server's cap, 224 MB
  in all for pictures of 1,024 tokens. Before, each encode made its activations, 245 MB for a
  picture at the cap, and freed them; a session's engine had by then taken the VRAM the load left
  free (its own use grows by 0.5 to 1.2 GB over its first requests, with no picture in them), and
  an encode at a context of 139,106 positions found no room for one buffer of 39.8 MB in 10 s and
  ended the engine. Activations that are never needed at once share a buffer: the patches'
  pixels, each block's q, k and v, its MLP's middle and the merger's middle are one; the position
  rows, each product's output and the rows given back another. The rows are the same bytes as
  before (`engine vision` on two pictures, three runs each, the old and the new engine). Where VRAM
  has no room for the part when it is read (3 s of tries), the request is refused with what was
  lacking, and the engine and the context it holds go on; not seen in a run: at the app's load,
  and with no VRAM left free at the load, the card gave the part its room.
- **Proof from end to end** (`lab/vision_proof.py`, one rig job, Messages requests shaped as
  Claude Code's after a Read of a picture file): `ocr.png` in a tool's result, "What does the
  text in the picture say?": "Seven red boxes ship on Tuesday at 4:15." (414 prompt tokens);
  the follow-up keeps 427 of 452; a 1920 x 1080 ledger at 1,008 tokens, "Order 7956 consists
  of 40 crates of quince, clerk Odile." (right; 1,369 tokens in 11.6 s); with a line after the
  picture the model goes back to its checkpoint at 1,024, inside the picture, and reads the
  last row right; eight of the picture are refused with "prompt is too long: 8459 tokens >
  4095 maximum"; ten pasted pictures of one colour are named. The same answers exact and
  never waiting with the head.
- **What Claude Code sends** (2.1.332, recorded with `lab/client.py`'s stub): for a Read of a
  1920 x 1080 PNG of 138,436 bytes, the next request's user message holds one `tool_result`
  whose `content` is a list of one block, `{"type": "image", "source": {"type": "base64",
  "media_type": "image/png", "data": ...}}`, the file's own bytes, neither resized nor
  compressed again.

What the rest of this section says, as it was written before the join was built:

**Kernels the encoder needs that the engine does not have:**

1. **The patch embedding is a matrix product**, not a convolution: stride equals kernel, so
   gather each patch's 768 values (on the CPU, while decoding) and multiply by (W₀ + W₁),
   768 x 1152 in f32, added once at load. The position table's resampling is 4 taps per patch,
   also on the CPU (8,160 x 1152 x 4 multiply-adds for a screenshot).
2. **Matrix products over many rows with a bias** (n patches at once): Q8_0 weights of
   1152 x 3456, 1152 x 1152, 1152 x 4304, 4608 x 4608, 4608 x 2560, and **F16** weights of
   4304 x 1152. The prompt-batch work (`engine/src/qwen4.rs`) needs Q8_0 matrix products over a
   batch too; the bias and the F16 type are new.
3. **LayerNorm** with mean, weight and bias (the engine has RMS only).
4. **GELU**, the tanh form and the exact one. WGSL has no erf; the five-term polynomial
   1 − t(a₁ + t(a₂ + t(a₃ + t(a₄ + t a₅)))) e^(−x²), t = 1/(1 + 0.3275911 x), with
   a = (0.254829592, −0.284496736, 1.421413741, −1.453152027, 1.061405429), is off by at most
   1.4e-7 on [0, 10] (measured against Python's `math.erf` at 2 million points). The two forms
   of GELU differ by up to 4.7e-4 (at x = 2.70), yet in the merger the choice moves the
   image's rows by about 1e-6 (section 11): either will do there; the blocks' is the tanh form.
5. **2D rotary** on heads of 72: sections of 18, pairs (i, i + 36), positions (row, col) per
   patch.
6. **Attention without a mask over n patches**, 16 heads of 72, all queries at once, n up to
   16,384 at llama.cpp's cap (65,536 at the model's): a flash-style kernel that never holds the
   n x n matrix (a screenshot's would be 16 x 8160² x 4 bytes = 4.3 GB). Head size 72 is not
   a power of two.
7. LayerNorm, merge (free: four consecutive rows are one row of 4608) and the two merger
   products.

**Where images enter `Qwen4`:**

- A prompt batch whose rows come either from the token table or from given 2,560-wide rows
  (the image), with the token id 248056 recorded at the image's positions for the n-gram
  layer. Every layer after that is unchanged.
- **Two counters**: the number of tokens (the cache index, the recurrences, the n-gram
  history, the indexer's blocks) and the next rotary position. Per token three positions
  (t, h, w) instead of one; the RoPE kernel takes axis i mod 3 for frequency i. For text the
  three are equal and the kernel gives today's numbers to the bit. The indexer's pooled key
  needs the positions of its block's first token, so keep (t, h, w) per position (12 bytes).
- After the reply, the next prompt continues from the rotary counter, not from the token
  count. A rewind (`Model::rewind`) must restore both.

**The server and the Messages API:**

- Claude Code sends a picture as `{"type": "image", "source": {"type": "base64", "media_type":
  "image/png", "data": ...}}` in a user message, and a Read of an image file as an image block
  inside a `tool_result`'s content. `messages.rs` refuses both today ("a block of type image
  cannot be served"). A message's content has to become a sequence of text and images; the
  template writes `<|vision_start|><|image_pad|><|vision_end|>` for an image in either place
  (its `render_content` serves user and tool messages alike); the tokenizer then expands
  `<|image_pad|>` to ny·nx tokens. `count_tokens` needs only the picture's size: the PNG
  header (IHDR) or the JPEG frame header (SOF) gives it without decoding.
- **The prompt cache must know which picture it holds.** Every image token is 248056, so two
  different screenshots of the same size give the same token sequence. Key an image by a hash
  of its bytes (llama.cpp uses SHA-256 of the decoded bitmap as the chunk's id) and compare
  that hash where a kept prefix is matched. Keep encoded images by hash too (a screenshot's rows
  are 2,040 x 2,560 x 4 = 21 MB in f32): Claude Code sends the whole conversation every turn,
  and a picture that falls out of the kept prefix (a compaction, an edit before it) is
  otherwise encoded again.
- **Decoding without a new crate.** No PNG, DEFLATE or JPEG crate is in the engine's lock file
  or in the offline cargo cache; the `windows` 0.58 crate is (wgpu brings it). Three honest ways:
  - **Windows Imaging Component** through that crate (add the features `Win32_Graphics_Imaging`
    and `Win32_System_Com` to the same version, no new crate): PNG, JPEG, GIF, BMP, TIFF from a
    byte buffer to 8-bit RGB in, I estimate, under 100 lines (a COM factory, a decoder from a
    stream, a format converter to 24-bit RGB, one copy). Windows only, as the target is. PNG decodes
    are exact; a JPEG's pixels can differ by a level or two from llama.cpp's `stb_image`
    (another inverse DCT and chroma upsampling), which changes the embeddings as little as
    the resize does. **The smallest; this is what I would build first.**
  - **Our own PNG decoder**: DEFLATE (Huffman tables and LZ77) plus the PNG chunks, the five
    filters, palette and gray: my estimate is 300 to 400 lines of Rust (`lab/qwen4_vision.py`
    `png_read` does everything but DEFLATE in 50 lines of Python, with zlib). Screenshots are
    PNG; a pasted photo is often JPEG, and a baseline JPEG decoder is several hundred lines more
    (progressive more again); none of that is written or measured here.
  - Refuse JPEG and accept PNG only: honest, small, and wrong for photos.
  Decoding costs milliseconds (a screenshot's PNG is a few MB of DEFLATE); the resize to the
  token grid is two passes of a 4- to 9-tap filter, under 0.2 s for a 12 MP photo on one core.
- **Limits.** Cap an image's tokens (llama.cpp's 4,096 or lower: the context is 16K to 32K)
  and refuse what does not fit, in the API's words, as for text (`results/client.md`).

## 11. How this was checked (2026-11-25)

`lab/qwen4_vision.py` implements sections 2 to 5 in f32 on the CPU from the projector file's
decoded weights; `lab/qwen4.py` takes section 6 (M-RoPE positions, the image's rows at 248056).
`lab/qwen4_vision_llama.py` gets llama.cpp b12675's answers from the build the project runs: the
image's rows from its own projector code (`mtmd.dll` through ctypes, the picture read by its own
PNG loader, on Vulkan and on the CPU), the prompt's tokens and positions as mtmd lays them out,
and the big model's probabilities through `llama-server` (`/completion` with the image, greedy,
the ten most likely tokens before sampling at each step). `lab/qwen4-vision-check.sh OUT` runs
all of it as rig jobs; the outputs are in `results/cache/qwen-vision/` (`check-embd.log`,
`check-embd2.log`, `check-all.log`, `embd/`, `ocr-*`, `shapes-*`).

**Test pictures** (`results/cache/qwen-vision/images/`, made by `lab/qwen4_vision.py images`;
MD5 of the files of record in the report): `shapes.png` 256 x 256 (a red disc, a green
triangle, a blue square; 64 tokens), `odd-300x200.png` (a noisy gradient, **resized** to
288 x 192: 54 tokens), `ocr.png` 512 x 128 (two lines of Arial drawn by Windows' GDI+: "Seven
red boxes ship on / Tuesday at 4:15."; 64 tokens), `page.png` 640 x 384 (an editor-like page
of Consolas code; 240 tokens), `screen.png` 1920 x 1080 (40 lines of code; **resized** to
1920 x 1088: 2,040 tokens). The text ones are GDI+'s PNGs (its own filters) read by the lab's
decoder and written again as plain RGB, so llama.cpp's loader and ours read the same pixels.
(Making them again changed some pixels of `ocr.png` once, not since; every OCR number below is
from the file of record.)

**The image's rows** (`compare`: ‖a − b‖ / ‖b‖ over all values, and the smallest cosine of a
token's row against the same token's):

| picture (tokens) | ours vs llama.cpp Vulkan | ours vs llama.cpp CPU | llama.cpp CPU vs Vulkan |
|---|---|---|---|
| shapes (64) | 4.0e-2, 0.9936 | 2.4e-2, 0.9969 | 5.2e-2, 0.9883 |
| odd 300 x 200, resized (54) | 4.1e-2, 0.9937 | 3.8e-2, 0.9915 | 4.0e-2, 0.9973 |
| OCR (64) | 1.5e-2, 0.9994 | 1.2e-2, 0.9991 | 1.5e-2, 0.9988 |
| page (240) | 4.4e-2, 0.9648 | 3.1e-2, 0.9700 | 4.6e-2, 0.9306 |
| screenshot, resized (2,040) | 5.7e-2, 0.826 | 2.9e-2, 0.908 | 5.4e-2, 0.848 |

- **Ours is as far from llama.cpp as llama.cpp's two backends are from each other**, and
  nearer its CPU run than its Vulkan run, on every picture, the two resized ones included: the
  size rule agrees (another size would change the token count), and whatever our resize gets
  wrong, if anything, hides within that gap (the resized pixels were not compared directly).
  On the screenshot llama.cpp's Vulkan run is the one farthest from the other two. The gap
  grows with the picture: 1.5e-2 at 64 tokens of text, 5.4e-2 at 2,040.
- On the screenshot the few far tokens are in the blank right part of the picture (columns 44
  to 57 of 60; the code ends near column 25), with rows of ordinary size (0.5 to 1.1 of the
  median norm). Tokens below cosine 0.99: 50 of 2,040 between llama.cpp's backends, 57 ours
  against its Vulkan run, 14 ours against its CPU run (numpy on the saved rows, in the report).
- **The merger's GELU** (exact in the model, tanh in llama.cpp) moves our rows by 1.9e-7 to
  1.1e-6 (`--tanh-merger` against ours): nothing.
- **Rounding as llama.cpp's CPU code does** (`--like-llama-cpu`: 8-bit blocks before every
  Q8_0 product, f16 before the F16 one, q, k and v of its flash attention, GELU through an f16
  table) moves our rows by 1.2e-2 to 4.6e-2, as far as the gap, and brings them only a little
  closer to llama.cpp's CPU run, on two pictures of four (OCR 1.2e-2 to 1.0e-2; page 3.1e-2 to
  2.1e-2, worst cosine 0.970 to 0.996; shapes 2.4e-2 to 2.6e-2, resized 3.8e-2 to 4.4e-2). So
  the gap is what rounding at the 8-bit and f16 level does to 27 blocks, not one operation
  done differently; this encoder spreads such differences as the text model does
  (`docs/qwen4exp.md` section 14). The two f32 implementations we would expect to agree
  closely (ours and the engine's) were not both available: that tolerance is for the engine's
  author to set against this reference.
- **A mistake looks nothing like this.** On the OCR picture, against ours (`--bug`): the
  rotary's row and column swapped, 1.53 (worst cosine 0.15); the four patches of a token taken
  side by side instead of 2 x 2, 0.99 (0.13); no position table, 0.54 (0.54). 15 to 100 times
  the gap between correct implementations.

**Image prompts on the big model** (the prompt is the chat template's, thinking off, written
by hand: `<|im_start|>user\n<__media__>QUESTION<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`).
llama-server writes up to 20 tokens greedily; our pass is the prompt and that reply with **our**
encoder's rows (not llama.cpp's), through `lab/qwen4.py` with the M-RoPE positions of section 6;
"KL" is KL(llama.cpp ‖ ours) over llama.cpp's ten most likely tokens, with its own probabilities
over the whole vocabulary. Both prompts are 93 tokens, 64 of them the image; mtmd's cut through
the bridge and the server's own count agree (`pass` asserts it).

| prompt | llama.cpp wrote | ours vs llama.cpp Vulkan | llama.cpp CPU vs Vulkan |
|---|---|---|---|
| OCR: "What does the text in the image say? Reply with the text only." | "Seven red boxes ship on Tuesday at 4:15." on both backends, **read correctly** | **14 of 14** same most likely token; KL mean 1.3e-3, max 9.3e-3 | 14 of 14; KL mean 3.0e-2, max 0.41 |
| shapes: "Name each shape in the image and its colour, in one short sentence." | "The red shape is a circle, the green shape is a triangle, and the blue shape is a" (cut at 20) | **19 of 20**; KL mean 1.1e-2, max 0.16 | not run |

- **The OCR check**: llama.cpp reads the sentence, and our chain, from the picture's file to
  the logits, gives the same most likely token at every step of it with at least 0.99 on each
  (`probs`, `results/cache/qwen-vision/check-prompts2.log`). On the first token ("Seven")
  llama.cpp's CPU run is the outlier: 0.61 against 0.98 on Vulkan and 0.99 ours.
- **The one flip** (shapes, step 2) is a near tie on both sides: llama.cpp " shape" 0.508 and
  " circle" 0.453, ours " circle" 0.531 and " shape" 0.426, both natural ("The red shape is a
  circle" or "The red circle is ..."). Leads of 0.11 and 0.22 nats, like the text proof's flips
  (`docs/qwen4exp.md` section 14).
- **The positions are checked only weakly.** The OCR pass with plain positions (p, p, p) for
  every token, image included, still gives 14 of 14, at twice the KL (mean 2.5e-3, max 1.7e-2;
  `ocr-plainpos`). So the M-RoPE positions agree with llama.cpp better than plain ones, but a
  one-line picture does not make them decide anything; that the image's positions are (p0,
  p0 + r, p0 + c) and the text after resumes at p0 + max(nx, ny) rests on reading both
  implementations, which agree (section 6), and on the positions the bridge read from mtmd:
  image tokens (4, 4, 4) to (4, 7, 19) on the 4 x 16 grid, the next text token at 20.
- Our pass took 77 s for 106 positions (one rig job).
- llama.cpp on the big model (Vulkan with the experts on the CPU, `-nr`, as the text proof):
  loaded in 9 to 13 s, read the 93-token prompt in 40 s and wrote at 4.9 tok/s; on the CPU alone
  26 s and 3.4 tok/s.

## 12. Not covered

- Video (section 7 is read, not run).
- The model's own processor (torchvision resize, 64 to 16,384 tokens): the lab follows
  llama.cpp's preprocessing so that both read the same pixels. No transformers run at all
  (its weights are not on disk).
- JPEG, GIF and other formats: only PNG files were made and read; WIC was not tried in the lab (the engine decodes
  with it, section 10).
- More than one image in a prompt (the engine has a unit test of two pictures' positions and
  no run; run since: section 10's proof names ten pictures, and section 13's fixture holds two in one message); an image prompt past 2,050 tokens at the file's own budget (the engine's indexer
  was held against the lab on the 106-position prompt with a budget of 8, section 10; the
  screenshot's rows were checked, not a prompt with them); an image split across llama.cpp's
  micro-batches.
- In the engine's server (section 10): JPEG and the other formats it takes (the encoder
  read one JPEG, the server none; WebP, GIF and TIFF were never decoded); Claude Code itself on a server started with `--vision`; a
  long session with several screenshots; the head's drafts after a picture, beyond the one
  proof run with it.
- How close two f32 implementations of the encoder come (ours and a future engine's): not
  measured; the text model's were 1e-9 in KL.
- The positions beyond what section 11 says: a test where the image's positions decide the
  answer was not found.

## 13. Ornith-1.5's vision parts: the same encoder in BF16 (2026-11-28)

This section is a record of a model the engine no longer runs; its launcher words and fixtures are gone with it. What the encoder does today is in "What holds today" at the top of this page and in section 14.

Ornith-1.5's two files (architecture `qwen35moe`; the engine no longer runs them since 2026-12-04, `results/archive/ornith.md`) come each with a vision part
(`results/models.md`): `mmproj-Ornith-1.5-35B-BF16.gguf` (902,822,240 bytes) beside
Ornith-1.5-35B-A3B and `mmproj-Ornith-1.5-122B-BF16.gguf` (912,263,200 bytes) beside Ornith-1.5-122B.
This section is here and not in a document of its own because they are this document's encoder:
sections 2 to 6 hold for them as written, with their width for 2,560. Measured on the PC of
`results/rig.json`, one rig job each, with other jobs between them; `VORN35` and `VORN` name the two
files, `MORN35` and `MORN` the models (`results/README.md`); `$C/ornith-vision/` holds the outputs.
No control was run.

**The headers** (`lab/gguf_bytes.py` `header()` over the three files, every key and every tensor's
type and dims, no tensor data read; dump in `$C/ornith-vision/headers.txt`):

| | Flash-Next's | Ornith-1.5-35B-A3B's | Ornith-1.5-122B's |
|---|---|---|---|
| `clip.projector_type`; blocks, width, heads, MLP, patch, merge | `qwen3vl_merger`; 27, 1152, 16, 4304, 16, 2 | the same | the same |
| layer norms' epsilon, image mean and std, `image_size` | 1e-6, 0.5, 0.5, 768 | the same | the same |
| deepstack layers (`is_deepstack_layers`) | none of 27 | none | none |
| **`projection_dim`, the rows' width** | 2560 | **2048**, the 35B's width | **3072**, the 122B's |
| tensors | 334 | the same 334 names | the same 334 names |
| `attn_qkv`, `attn_out`, `ffn_up` of the 27 blocks | Q8_0 | **BF16** | **BF16** |
| `ffn_down` of the 27 blocks | F16 | **BF16** | **BF16** |
| `mm.0.weight` [4608, 4608] | Q8_0 | **BF16** | **BF16** |
| `mm.2.weight`, `mm.2.bias` | Q8_0 [4608, 2560], F32 [2560] | BF16 [4608, 2048], F32 [2048] | BF16 [4608, 3072], F32 [3072] |
| the patch embedding's two slices, the position table, norms, biases | F32 | the same shapes, F32 | the same |
| bytes of the tensors (weights) | 616,683,328 (448,931,056) | 902,802,368 (446,571,248) | 912,243,648 (451,290,864) |

The keys that differ beside the width are the files' own (`general.name`, license, `size_label`,
tags, and the 122B's `general.sampling.temp` 0.6). llama.cpp b12675 reads both as `qwen3vl_merger`
with `projection_dim` 2048 and 3072, and a picture of 8 to 4,096 tokens (its log). So a picture's
size, its patches, its tokens and their order are those of sections 2 to 5, and the rows are
2,048 or 3,072 wide: each the width of its text model, which takes them where Flash-Next's does
(section 6). These models have no n-gram layer, so nothing hashes the picture's token; their
M-RoPE is Flash-Next's: `rope.dimension_sections` [11, 11, 10, 0], interleaved in llama.cpp
(`LLAMA_ROPE_TYPE_IMROPE`), so frequency i turns by axis i mod 3.

**The encoder in the engine** (`engine/src/qwen4_vision.rs`): the same kernels, the width from the
header (`width`), and each matrix read by the products as the file holds it: Q8_0 and BF16 as stored
(a word holds two BF16 weights, the first in its low half; a weight's f32 is its 16 bits followed
by 16 zero bits), F16 widened to f32 at the load (Flash-Next's `ffn_down`), every weight its exact
f32 either way. Widened to f32 instead, the blocks would take 1.65 GB of RAM where they take 0.82 GB
as stored. A unit test holds the BF16 products to the f32 products of the same weights, to the bit,
and to f64 sums within 1e-5. Measured with `engine vision` (`--runs 2`; times of the second run):

| | Flash-Next's | the 35B's | the 122B's |
|---|---|---|---|
| weights in RAM while it is open | 845 MB | 836 MB | 836 MB |
| VRAM after the load (21 MB before) | 175 MB | 184 MB | 184 MB |
| VRAM at the end, 64 tokens; 240 tokens | 177; 244 MB | 186; 253 MB | 186; 253 MB |
| the GPU's time, 54 to 64 tokens; 240 tokens | 0.076 to 0.082; 0.171 s (section 10's record) | 0.075 to 0.080; 0.169 s | 0.076 to 0.080; 0.171 s |
| loading it | 0.75 to 1.36 s | 0.28 to 0.92 s | 0.28 to 0.60 s |

**Its rows against llama.cpp's** (the four test pictures of section 11; `compare` as there: the
relative difference over all values, and the smallest cosine of a token's row):

```
$PYCPU -I lab/qwen4_vision_llama.py embd PICTURE OUT.npy [--cpu] --mmproj $VORN35 --model $MORN35   # llama.cpp's projector code, Vulkan or the CPU
$PYCPU -I lab/qwen4_vision.py embed $VORN35 PICTURE OUT.npy [--like-llama-cpu]                       # the lab's reference in f32
$PYCPU -I lab/qwen4_vision.py compare A.npy B.npy ...
$E vision $VORN35 PICTURE OUT.bin --runs 2 --against OURS.npy LLAMA-GPU.npy LLAMA-CPU.npy           # the engine; the first file the gate, 1e-4
```

| the 35B's file, picture (tokens) | the engine against the lab | the lab against llama.cpp Vulkan | the lab against llama.cpp CPU | llama.cpp CPU against Vulkan |
|---|---|---|---|---|
| shapes (64) | 5.1e-6, 1.000000 | 8.8e-3, 0.9990 | 5.9e-3, 0.9998 | 1.14e-2, 0.9984 |
| odd 300 x 200, resized (54) | 1.8e-5, 1.000000 | 3.0e-2, 0.9967 | 1.15e-2, 0.9996 | 3.7e-2, 0.9983 |
| OCR (64) | 9.1e-6, 1.000000 | 1.5e-2, 0.9968 | 3.0e-2, 0.9898 | 4.2e-2, 0.9766 |
| page (240) | 9.2e-6, 1.000000 | 1.1e-2, 0.9918 | 1.0e-2, 0.9945 | 1.5e-2, 0.9899 |

| the 122B's file, picture (tokens) | the engine against the lab | the lab against llama.cpp Vulkan | the lab against llama.cpp CPU | llama.cpp CPU against Vulkan |
|---|---|---|---|---|
| shapes (64) | 4.8e-6, 1.000000 | 6.4e-3, 0.9996 | 5.5e-3, 0.9997 | 6.6e-3, 0.9999 |
| odd 300 x 200, resized (54) | 1.2e-5, 1.000000 | 2.2e-2, 0.9977 | 1.2e-2, 0.9996 | 3.0e-2, 0.9973 |
| OCR (64) | 1.2e-5, 1.000000 | 2.2e-2, 0.9994 | 6.6e-3, 0.99994 | 1.7e-2, 0.9996 |
| page (240) | 2.4e-5, 1.000000 | 4.6e-2, 0.9423 | 1.4e-2, 0.9937 | 4.0e-2, 0.9686 |

- **The engine's rows are the lab's to 4.8e-6 to 2.4e-5**, the order of f32 sums, as on Flash-Next's
  file (7.8e-6 to 2.8e-5), and under the gate's 1e-4 on all eight. The engine's against llama.cpp's
  are the lab's against llama.cpp's to three digits (`$C/ornith-vision/engine/check.log`).
- **The lab is as near to llama.cpp as llama.cpp's two backends are to each other**, or nearer: on
  the 35B's file at all four pictures against both runs; on the 122B's nearer to the CPU run than the
  two runs are to each other at all four, and against the Vulkan run farther than the CPU run is at
  two (OCR 2.2e-2 for 1.7e-2, the page 4.6e-2 for 4.0e-2), where the Vulkan run is the one apart, as
  on Flash-Next's screenshot (section 11).
- Beside Flash-Next's file (section 11) the lab's distance from llama.cpp is smaller on shapes and the
  page (on the 35B's 5.9e-3 to 1.1e-2 for 2.4e-2 to 4.4e-2) and not on the OCR picture (1.5e-2 and
  3.0e-2 for 1.5e-2 and 1.2e-2). llama.cpp rounds the input of a BF16 product to BF16. With that
  rounding (`--like-llama-cpu`, BF16 before every BF16 product) the lab moves 5.1e-3 to 3.6e-2 from
  itself and comes nearer llama.cpp's CPU run on three pictures of four on the 35B's file (shapes
  5.9e-3 to 5.4e-3, OCR 3.0e-2 to 1.0e-2, the page 1.0e-2 to 9.1e-3; the resized one 1.15e-2 to
  2.6e-2) and on two of four on the 122B's (OCR 6.6e-3 to 6.5e-3, the page 1.4e-2 to 1.3e-2):
  rounding of that order, not one operation done otherwise, is what separates them, as for
  Flash-Next.
- Flash-Next's file through the changed encoder: the same bytes as its record's rows on the four
  pictures (`cmp` against `$C/qwen-vision/engine/*.bin`), so its gate stands as section 10 has it.

**The template's picture** (`engine/src/qwen.rs`): both files' templates write a picture with the
macro Flash-Next's has, `<|vision_start|><|image_pad|><|vision_end|>` where a user's message or a
tool's result holds it, the message trimmed as a whole; the engine writes nx · ny `<|image_pad|>`
there, as llama.cpp's mtmd does at its marker. Checked against llama.cpp: eight chat-completions
requests with pictures (alone; before, after and between texts; two in one message; white space
around one; in an earlier turn; in tool results as Claude Code's Read gives one, alone, and with
text around it), with three pictures the script draws (256 x 256: 64 tokens; 100 x 60, scaled up to
128 x 96: 12; 330 x 40, resized to 320 x 32: 10), rendered by llama.cpp's server with each file's
template and vision part and cut into tokens by mtmd, as the server cuts such a prompt:

```
$PYCPU -I lab/qwenfixture.py pictures $LLAMA/llama-server.exe $MORN35 $VORN35 OUT_DIR 8137    # and $MORN $VORN: each one rig job of about 20 s
$E servecheck $MORN35 engine/fixtures/ornith-pictures.json engine/fixtures/ornith-pictures.bin   # and $MORN
```

- Jinja2 (transformers' rendering) gives llama.cpp's text for all eight, on both files, and the two
  files give the same tokens for them, byte for byte (their templates differ only in system
  messages these requests do not reach): one fixture, `engine/fixtures/ornith-pictures.*`, 8
  prompts of 50 to 604 tokens holding 10 pictures.
- **The engine renders all eight as llama.cpp does: `servecheck` 8 of 8 on each file**, with the
  renderer as it was; `servecheck` now looks at a Qwen format's pictures as `serve --vision` does.
- Where the two part, printed by the script and not kept: llama.cpp joins the text parts of a
  message that holds a picture with a newline (`common/chat.cpp`, `to_json_oaicompat`: "First
  part.\nSecond part." before a picture), where the template writes them one after the other, as
  llama.cpp does for a message without one; the engine follows the template. And llama.cpp writes a
  picture in a system message, which the template refuses ("System message cannot contain
  images."); the engine writes there the line it writes for a picture it does not see.

**Into the text model** (the join, `Qwen4::see` and `pictured`, section 10): a `qwen35moe` file's
picture places hold `<|image_pad|>` (248056) and read the rows, and their rotary rows are the M-RoPE
positions of section 6, written as the places are run; the load takes that token only where the
file's sections are [11, 11, 10, 0]. Two prompts of section 11 on Ornith-1.5-35B-A3B, thinking off,
each one picture of 64 tokens, 93 tokens in all:

```
$PYCPU -I lab/qwen4_vision_llama.py serve PICTURE PROMPT.txt 20 OUT.json [--cpu] --mmproj $VORN35 --model $MORN35   # llama-server, greedy, ten probabilities a step
$PYCPU -I lab/qwen4_vision_llama.py pass PICTURE PROMPT.txt OUT.json OURS.npy PASS.json --mmproj $VORN35 --model $MORN35   # tokens and mtmd's positions
$PYCPU -I lab/qwen35.py run $MORN35 PASS.json STATE 75                     # the lab's text model, the lab's rows at the picture's places
$PYCPU -I lab/qwen4_vision.py probs STATE PASS.json OUT.json
$PYCPU -I lab/qwen35.py model-check STATE CHECK.bin                       # and lab/qwen4_vision.py rows OURS.npy 16 ROWS.bin
$E verify $MORN35 $C/ornith-35b/warm-wiki-300.bin CHECK.bin --vram-gb 9 --still --batch 128 --picture ROWS.bin   # also --batch 8
```

| prompt | llama.cpp wrote (Vulkan, the experts on the CPU) | the lab against it | llama.cpp's CPU run against its Vulkan run |
|---|---|---|---|
| OCR: "What does the text in the image say? Reply with the text only." | "Seven red boxes ship on Tuesday at 4:15.", **read right**, and the same on the CPU | **14 of 14** the same most likely token; KL mean 1.3e-2, max 0.19 | 14 of 14; KL mean 3.9e-5, max 1.7e-4 |
| shapes: "Name each shape in the image and its colour, in one short sentence." | "The image contains a red circle, a green triangle, and a blue square.", right | **17 of 17**; KL mean 4.6e-4, max 2.4e-3 | not run |

- The OCR's one large KL is at step 5, " Tuesday" (the second line's first word): 0.89 on both of
  llama.cpp's runs, 0.62 in the lab. It is a near tie of two right readings, a space or the
  picture's line break (token 198, "\n"), and it moves with the rows as much as between the text
  models: the lab's text model with llama.cpp's Vulkan rows gives " Tuesday" 0.68, with its CPU rows
  the line break at 0.52 (13 of 14 then). So llama.cpp's text model leans to " Tuesday" there by its
  own rounding on both of its backends, whatever rows it reads; nothing points at a position or a row
  (one run each, `ocr-exact-llamagpu`, `ocr-exact-llamacpu`).
- **The engine against the lab's pass** (`$C/ornith-vision/join/`; the gate's hot set, 4,412
  experts in VRAM): with the lab's rows all 4,240 picks the same, KL −1.8e-10, the same most likely
  token at 106 of 106 positions, h′ within 2.3e-5 of its size, the hash `5acf0e9fb653037c` as one
  batch and in runs of 8; with the engine's encoder's rows all 4,240 picks, KL 4.0e-10, 106 of 106,
  h′ within 9.0e-5 (`a2f52f86372f5464`). The text's gate keeps `94559c10398e2a9d`.

**Served.** `engine serve` opens the 35B as `open_qwen` opens Flash-Next, and `Server::sees` takes
these files as they are (the encoder reads them, and the rows' width is held to the model's, so
another model's vision part is refused at the start); the vision part is read when the first picture
comes and kept from then on, and a picture is at most `--picture-tokens` tokens, 1,024 unless told, which
the contexts of 32,768 and more that the launchers give leave room for. The launcher word `ornith`
gives `$VORN35` with `--vision`. From end to end on the served 35B, the OCR picture read right at a
prompt's start and after some 4,950 tokens of text, its places past 2,048, and the chat window's
Read of a picture file (`results/archive/ornith.md`, "Served"). Not checked: the 1920 x 1080 screenshot on
these files; JPEG on them; the 122B's text model with a picture (it runs and is served, with this
vision part, by the launcher word `ornith-122b`; no picture was sent to it).

## 14. F16 matrices as stored, and Qwen4-35B-A3B's vision part (2026-12-04)

The encoder now reads an F16 matrix as it reads a BF16 one: as stored, two weights a word, each
widened to its exact f32 in the product's load (`Kind::F16`, `LOAD_F16`, through `unpack2x16float`),
where it was widened to f32 at the load before. A unit test
(`f16_weights_give_the_bits_of_their_values`) holds the F16 products to the products of the same
weights in f32, to the bit, subnormal weights included. It also reads a vector or table stored in
F16 (Qwen4-35B-A3B's patch embedding is F16, Flash-Next's F32).

- **Flash-Next's file**, whose `ffn_down` is F16: the same bytes as its record's rows on the four
  pictures of section 11 (`cmp` against `$C/qwen-vision/engine/*.bin`), with 576 MB of weights in RAM
  where they took 845, and 141 MB of VRAM after the load where it took 175.
- **Qwen4-35B-A3B's file** (`mmproj-F16.gguf`): every matrix F16, rows of 2048. The engine's rows
  against the lab's at 9.0e-6 to 2.1e-5, every token's cosine 1.000000, on the four pictures; 836 MB
  of weights in RAM; [qwen4-35b.md](qwen4-35b.md) section 8 has the table and a served picture.

## 15. Where an encode's time goes (2026-12-16)

`KEYHOLE_VISION_PROFILE=1` makes an encode put each kernel in a compute pass of its own with the GPU's clock behind
it, and before each block's first kernel; `engine vision` then prints each kind's milliseconds
(`Vision::encode_sized`, `Report::profile`). The rows are the same bytes with it and without (`cmp`). A 1920 x 1080
screenshot at the server's cap (1344 x 768, 4,032 patches, 1,008 tokens) on Qwen4-35B-A3B's file, whose matrices
are F16, four encodes in one process (the RX 7900 GRE):

```
KEYHOLE_VISION_PROFILE=1 $E vision $MAIN/models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf $C/qwen-vision/images/gdi-screen.png OUT.bin --max-tokens 1024 --runs 4
```

| what | ms of an encode (four runs) | share |
|---|---|---|
| the attention (`ATTEND`), 27 blocks | 314.8 to 316.2 | 41% |
| the MLP's two products (`up` 123.3 to 124.1, `down` 130.0 to 130.9) | 253.3 to 254.9 | 33% |
| q, k and v's product | 98.2 to 98.8 | 13% |
| the attention's output product | 34.7 to 35.0 | 5% |
| from a block's last kernel to the next block's first (the next block's 31 MB of weights going in) | 35.0 to 35.7 | 5% |
| the biases, GELU, sums, norms and rotations | 16.4 to 16.6 | 2% |
| the patch embedding and the merger | 8.6 to 8.7 | 1% |
| all, on the GPU's clock | 761.9 to 765.1 | |

The encode took 0.768 to 0.772 s without the profile and 0.774 to 0.775 with it (the CPU's part, the patches and the
tables, some 0.034 s more). The four products are 3.32 TFLOP an encode (section 9's count at 4,032 patches) in 0.389 s,
8.5 TFLOP/s, each of them within 8.3 to 8.8; the attention's 16 heads over 4,032 x 4,032 pairs take 0.316 s. llama.cpp's
Vulkan encoder was measured at 14.7 TFLOP/s on this card on a larger picture (section 9).

**What it costs a session.** In a session of the app's own chat on UD-IQ4_XS at a context of 262,144 (103 requests),
25 pictures new to the server were encoded, 17 of them of 990 tokens in 0.76 to 0.79 s each and 8 smaller ones in
0.21 to 0.54 s: 15.2 s of the 513 s the engine spent on the session's requests, 3%, beside 67.7 s reading and 428.7 s
writing. A picture's tokens are then read as any prompt's (990 tokens in some 0.8 s); at the session's end its prompt
held 28 pictures, 21,954 of its 163,985 tokens.

**Since:** [section 16](#16-the-encoders-kernels-a-second-pass-2026-12-17) is what was built on this, the same
picture in 0.46 to 0.47 s with the same bytes; this section's table is 0.1.16's encoder.

## 16. The encoder's kernels, a second pass (2026-12-17)

Section 15's profile said where the time went; the machine code the driver makes of each kernel said why
(`kbench isa FILE.wgsl CONSTANT=VALUE ...` prints it for a file of WGSL, given by a path with no colon, with the
registers and the workgroup memory the kernel takes). Three changes to `engine/src/qwen4_vision.rs` came of it. The
rows are the same bytes as 0.1.16's (`cmp`) in fourteen encodes: eight on Qwen4-35B-A3B's file, of 54 to 2,040
tokens, a JPEG among them, and six on Flash-Next's, of 54 to 2,040, whose differences from the lab's rows print as
they did.

The screenshot of section 15, the same command, four runs of each engine in one sitting, milliseconds on the GPU's
clock:

| what | 0.1.16 | now |
|---|---|---|
| the attention, 27 blocks | 314.4 to 317.1 | 151.5 to 153.7 |
| the MLP's two products | 254.1 to 256.9 | 160.3 to 163.8 |
| q, k and v's product | 98.6 to 99.6 | 63.2 to 64.8 |
| the attention's output product | 35.0 to 35.1 | 22.1 to 23.1 |
| from a block's last kernel to the next block's first | 35.3 to 35.9 | 34.9 to 36.1 |
| the biases, GELU, sums, norms and rotations | 17.1 to 18.4 | 16.9 to 17.8 |
| the patch embedding and the merger | 8.6 to 9.1 | 5.5 to 5.9 |
| all, on the GPU's clock | 765.2 to 770.1 | 456.0 to 464.0 |

Without the profile the encode took 0.462 to 0.468 s for 0.767 to 0.774, and the CPU's part before it 0.009 to
0.011 s for 0.034 to 0.036: a screenshot in 0.48 s for 0.81. Other sizes, one run each: 64 tokens (512 x 128) 0.061 s
for 0.074, 240 tokens 0.122 for 0.158, the screenshot at a cap of 300 tokens (276) 0.137 for 0.192, at no cap
(1920 x 1088, 2,040 tokens) 1.322 for 2.176; on Flash-Next's file 1,008 tokens 0.461 to 0.472 for 0.751 to 0.752 and
2,040 tokens 1.332 for 2.138. Through the server (`lab/vision_proof.py` on UD-IQ4_XS) the 1,008-token picture was
encoded in 0.47 s, where a session's were 0.76 to 0.79.

**The products asked for a block's inputs one at a time** (`TILED`). Their arithmetic was already tight, 512
multiply-adds and 64 loads of 16 bytes from workgroup memory a block. But a thread brought a block's inputs and
weights into workgroup memory with twelve loads from the buffers, in loops whose number of turns depended on the
thread's number, so the driver kept them as loops and waited for each load before it asked for the next. A thread
now takes 8 of one position's 32 inputs as two loads of 16 bytes and 8 of one row's 32 weights as one, asked for
one after another: the driver waits twice a block. The sums are untouched. The four products went from 8.5 to 13.2
to 13.5 TFLOP/s; with the loads taken out (a variant that multiplies whatever workgroup memory holds) their
multiply-adds alone take 189 ms, 17.6 TFLOP/s, so loads and barriers are still a quarter of them.

**The attention's cost was not its arithmetic** (`ATTEND`, and `ATTEND_TILES` as it was). Its 64 threads each
loaded the same 16 bytes of a key or a value from workgroup memory, 36 such loads a key, and held 249 of the 256
registers a thread may have (its query's 72 values, its 72 sums, loads on their way). Taken apart by leaving parts
out of it (in a form of 305 ms, four keys' sums side by side): bringing the tiles in 24 ms, the value sums 131, the
scores 150. The kernel now reads a key's and a value's
numbers straight from the buffer, at addresses that depend on the key and the head alone: for such a load this
card's driver makes one scalar load a wave and multiplies from the scalar registers, so there is no workgroup
memory, no barrier, and 159 registers. `KEYHOLE_VISION_TILES=1` gives the attention as it was, for a comparison:
326 ms, the same bytes.

**Keeping the bytes** meant writing out what the driver had made of the old kernel, since it adds, multiplies
and fuses as it sees fit and another shape of code gives another order. In the old machine code a score was one
chain of 72 multiply-adds in the order of dims 0 1 2 3, then 5 4 6 7, 9 8 10 11 and so on; the scale was a
product for the running maximum and, fused with the subtraction, the exponent's `fma(SCALE, sum, -top)`; a
value sum was a product by the rescale and a multiply-add; the last division a reciprocal and products. The new
kernel names each of them (`fma`), keeps four keys' chains side by side (a chain alone waits for each of its
additions), and where none of four scores is a new maximum leaves the rescale out, which is exp(0) = 1 there: a
first rewrite that had `exp(s - m)` for that case moved the rows, the driver's exponent being the fused one.

**The CPU's part**: the resize's rows on up to eight threads (integer sums, 25 ms on one), a pixel's value from a
table of the 256 instead of a division a pixel, and the patches, the position rows and the rotations made beside
one another.

**Tried and not kept** (`docs/negative-results.md`, "A picture's encoder"): the old attention without the rescale
where the maximum stays (317 to 320 ms for 316); four keys' sums side by side in it (305); 128 and 256 queries on
one tile of keys (295 and 316); eight numbers a scalar load (150 to 153 for 152; one way of writing it ends the
driver's compiler); the products' next block asked for before a block's multiply-adds (2 to 4% of the products).
Section 15's first idea, more outputs a thread in the products, was not tried: the machine code showed their
multiply-adds at more than eight in ten of a block's instructions already.

**Not done.** The next block's 31 MB of weights still go in between two blocks, 35 ms of a screenshot and most of a
small picture's time (27 blocks of them whatever the picture's size: 0.06 s for 64 tokens): the copy engine could
bring them in while a block's attention runs, its qkv matrix being free by then. The biases and the GELU are kernels
of their own (17 ms) where the products could add them. Nothing here was measured on another vendor's card, where
a key's loads may be made once a thread.
