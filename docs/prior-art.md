# Prior art

This page is the record of what others have built and published that this project touches, checked in
passes from 2026-11-24 to 2026-12-05, so that nothing here is called new by us. Each entry says how it
was read (read, source or abstract); the sections are dated and are not revised as later work lands. The
sections from "What Qwen3.8-Flash-Next is built from" on were added for the model, the head, the server and
the candidates for a third model family; the last section lists what is taken and what looks open.

Sections:

- [The named starting points](#the-named-starting-points)
- [Routing that prefers experts in fast memory (second pass, 2026-11-24)](#routing-that-prefers-experts-in-fast-memory-second-pass-2026-11-24)
- [Reading experts ahead of need (second pass, 2026-11-24)](#reading-experts-ahead-of-need-second-pass-2026-11-24)
- [Skipping or dropping experts in a trained model (second pass, 2026-11-24)](#skipping-or-dropping-experts-in-a-trained-model-second-pass-2026-11-24)
- [Adjacent work (abstract only)](#adjacent-work-abstract-only)
- [gpt-oss-120b on small machines](#gpt-oss-120b-on-small-machines)
- [Making experts smaller (third pass, 2026-11-25)](#making-experts-smaller-third-pass-2026-11-25)
- [What Qwen3.8-Flash-Next is built from (2026-11-25)](#what-qwen38-flash-next-is-built-from-2026-11-25)
- [A long context: sliding-window caches and their checkpoints (2026-11-25)](#a-long-context-sliding-window-caches-and-their-checkpoints-2026-11-25)
- [What Qwen3.8-Flash-Next's vision encoder is built from (2026-11-25)](#what-qwen38-flash-nexts-vision-encoder-is-built-from-2026-11-25)
- [Several tokens a pass: multi-token prediction and speculative decoding (2026-11-25)](#several-tokens-a-pass-multi-token-prediction-and-speculative-decoding-2026-11-25)
- [Which expert leaves memory: cache replacement (2026-11-25)](#which-expert-leaves-memory-cache-replacement-2026-11-25)
- [Which experts the fast tier holds when accesses are of two kinds (2026-11-26)](#which-experts-the-fast-tier-holds-when-accesses-are-of-two-kinds-2026-11-26)
- [Experts picked together: co-activation and affinity, for placement and for reading ahead (2026-11-26)](#experts-picked-together-co-activation-and-affinity-for-placement-and-for-reading-ahead-2026-11-26)
- [Ending a reply's thinking at a budget (2026-11-26)](#ending-a-replys-thinking-at-a-budget-2026-11-26)
- [Sampling for code: what the model cards say (2026-11-26)](#sampling-for-code-what-the-model-cards-say-2026-11-26)
- [Rounding a tensor against what its input is (2026-11-26)](#rounding-a-tensor-against-what-its-input-is-2026-11-26)
- [A server on 127.0.0.1 that a web page must not reach (2026-11-27)](#a-server-on-127001-that-a-web-page-must-not-reach-2026-11-27)
- [Taking stale parts out of a conversation's history, on the server (2026-11-27)](#taking-stale-parts-out-of-a-conversations-history-on-the-server-2026-11-27)
- [What fewer bits and a lower temperature cost code and exact copying (2026-11-27)](#what-fewer-bits-and-a-lower-temperature-cost-code-and-exact-copying-2026-11-27)
- [Strata: another engine for the same model (2026-11-27)](#strata-another-engine-for-the-same-model-2026-11-27)
- [Basalt: another engine for the same model (2026-12-05)](#basalt-another-engine-for-the-same-model-2026-12-05)
- [Which model next: candidates for a third family (2026-11-28)](#which-model-next-candidates-for-a-third-family-2026-11-28)
- [A CPU pool's workers pinned to cores and polling for work (2026-12-10)](#a-cpu-pools-workers-pinned-to-cores-and-polling-for-work-2026-12-10)
- [Exact products of floating-point numbers on integer matrix units (2026-12-09)](#exact-products-of-floating-point-numbers-on-integer-matrix-units-2026-12-09)
- [Shader compilers that get indexed arrays wrong, and rewriting around them (2026-12-10)](#shader-compilers-that-get-indexed-arrays-wrong-and-rewriting-around-them-2026-12-10)
- [Sparse attention's old keys and values off the GPU: MFlashKV (2026-12-11)](#sparse-attentions-old-keys-and-values-off-the-gpu-mflashkv-2026-12-11)
- [Faster decoding for one user, a search of 2026-12-11](#faster-decoding-for-one-user-a-search-of-2026-12-11)
- [Fine-tunes without their n-gram table, and a head for them (2026-12-13)](#fine-tunes-without-their-n-gram-table-and-a-head-for-them-2026-12-13)
- [FlashAttention: attention whose scores stay in fast memory (2026-12-15)](#flashattention-attention-whose-scores-stay-in-fast-memory-2026-12-15)
- [What is taken, what looks open](#what-is-taken-what-looks-open)

Checked 2026-11-24. Rule 3: nothing here may be called new by us.

How each entry was checked: **read** = the page was fetched and read this session (partial
reads are flagged); **source** = the repository file, pull request or issue was fetched;
**abstract** = only the arXiv record and abstract were read. Nothing is cited from memory
alone. The reading was done by a model with a fetch tool and has not been re-read by a person.
Sections marked "second pass" were written the same day from arXiv pages, PDFs converted to
text, and GitHub files fetched in that session; where a page was read only through a
summarizing fetch tool, the entry says so. Quotes were checked against the raw text unless
that note is present.

## The named starting points

### SSD-LLaMA: three-tier expert caching (read)
arXiv 2609.18110v1, 16 Sep 2026. "SSD-Native Inference for Trillion-Parameter MoE at 1+
Token/s on a Consumer PC". HKUST, WiCi AI, SIAT, SUSTech. Built on llama.cpp, CUDA.
https://arxiv.org/html/2609.18110v1 (some tables elided in the copy read)

- Layout: each (layer, expert) is one aligned block with gate, up and down back to back,
  read with a single O_DIRECT request through a persistent io_uring worker into pinned buffers.
- Tiers: VRAM holds non-expert weights and the hottest experts, RAM the less-used experts
  and read buffers, SSD the full pool. Whole-expert granularity; eviction by frequency and recency.
- No prefetching, no speculative reads, no pruning or substitution: it "executes every
  selected expert". The only transform is lossless rANS compression of 4-bit weights,
  decoded on the GPU (SSD traffic 8.89 to 5.93 GB per token).
- Hardware: RTX 5090 32 GB, 16 GB RAM, 4 TB NVMe at up to 9 GiB/s on PCIe 5.
- Numbers: decode 1.35x to 3.44x over llama.cpp. Kimi-K2.7-Code (about 1T parameters)
  1.03 tok/s. DeepSeek-V4-Flash with a 22 GiB VRAM cache: 148.87 ms per token at an 80.1%
  hit rate. Kimi-K3 (2.8T): 0.465 tok/s decode.
- For us: exact tiering is taken, and done well. It does not reduce bytes read per token
  beyond lossless compression, it is CUDA-only, and gpt-oss is not among its models.

### SGLang SSD Expert Pack (read)
LMSYS blog, 29 Aug 2026. https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/

- Adopts the SSD-LLaMA layout (contiguous expert blocks, O_DIRECT, byte-budgeted LFU/LRU
  VRAM cache). No RAM tier: pinned host memory is only a staging area.
- RTX 5090 32 GB, 32 GB RAM, DeepSeek-V4-Flash (155 GB): decode 0.288 to 1.992 tok/s
  (6.9x over Ollama). VRAM hit rate 46% to 54%, SSD traffic 1.66 to 2.04 GB per generated token.
- States its own limit: no benefit when compute dominates or the experts fit in VRAM.

### llama.cpp `--moe-cache-mib` (source)
Real and merged. Defined in `common/arg.cpp` on master (fetched 2026-11-24): "GPU cache
size in MiB for the MoE experts kept in the CPU", default 0. Documented in
llama.cpp's `docs/moe-cache.md`. Added by https://github.com/ggml-org/llama.cpp/pull/29887, merged
2026-10-07. The offload flags it builds on are `--cpu-moe` and `--n-cpu-moe N`.

- Mechanism: experts stay in host memory, the expert matmul runs on the GPU from cached
  expert slots, and only misses are uploaded. Decode-size batches only. Eviction went from
  LRU to segmented LRU to an LRFU-like policy in later PRs; `--moe-cache-cpu-share`
  (PR 30966) lets the CPU compute a share of the misses.
- Numbers from the PR, Qwen3.8-Flash-Next Q4_0 (93.7 GiB, 65.4 GiB of experts), PCIe 4.0
  x16: RTX 4090 25.0 to 40.7 tok/s with an 11 GB cache (77% hit rate); RTX 5090 30.8 to
  67.8 tok/s with a 19 GB cache (89% hit rate). Suggested cache: 10% of expert bytes.
- Two tiers only. There is no managed SSD tier on master: a model larger than RAM falls
  back to the mmap'd file under OS paging, with no published numbers. A disk tier exists
  only in open PR 23440 (`--moe-cache-disk`, Metal only), where it was slower than no cache
  on an M3 Pro. Vulkan support is unconfirmed; the benchmarks are CUDA.
- Bytes per token are unchanged. The cache cuts bytes uploaded over PCIe by the hit rate.
- Second pass, 2026-11-24 (source). Both option names exist, in `common/arg.cpp` at master
  and at the tag b12675 (the build we use as baseline), at lines 2735 to 2762:
  `-cmoe, --cpu-moe` = "keep all Mixture of Experts (MoE) weights in the CPU";
  `-ncmoe, --n-cpu-moe N` = "keep the Mixture of Experts (MoE) weights of the first N layers in the CPU";
  `--moe-cache-mib N` = "GPU cache size in MiB for the MoE experts kept in the CPU ... (default: 0, disabled)".
  `--cpu-moe` and `--n-cpu-moe` come from https://github.com/ggml-org/llama.cpp/pull/15077
  ("llama : add --n-cpu-moe option", merged 2025-08-04; the page names both flags; which
  pull request first added `--cpu-moe` alone was not checked). The cache is not CUDA-only code:
  `src/llama-moe-cache.cpp` accepts any backend whose device type is GPU or IGPU, caches a layer only if
  "all of their experts in host memory", and gives up if `ggml_backend_supports_op(... ggml_mul_mat_id ...)`
  is false for that backend. So Vulkan is possible in code; no Vulkan measurement was found. The
  documentation (https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/moe-cache.md) says
  mmap'd experts are not pinned and that `--moe-cache-cpu-share` helps when the CPU reads host experts
  faster than the GPU can upload them.
- Origin of the idea in llama.cpp: https://github.com/ggml-org/llama.cpp/issues/20757
  (read in part) and https://github.com/e1n00r/tinyserve (read; NVIDIA only, no SSD tier).
- For us: a hot-expert VRAM cache is taken, and it is the right shape for a PC whose
  upload link is slow, which ours is (`results/rig.json`).

### StrataFlux: nested precision across memory tiers (abstract only)
arXiv 2611.08363, 5 Nov 2026. "StrataFlux: Memory-Hierarchy-Native Low-Bit LLM Inference".
Hyun, Zhao, Seo, Abdelfattah. https://arxiv.org/abs/2611.08363 (HTML missing, PDF unreadable)

- A low-bit model stays in VRAM; host RAM and SSD are "sources of additional precision".
  Selective precision streaming, delivery overlapped with compute, fetched precision reused
  across decoding steps.
- Llama-3.1-8B at 2-bit weights: WikiText-2 perplexity 9.46 to 8.40 at 95.4% of the
  quantized model's throughput, RTX 5090.
- MoE support, bytes moved per token and the selection rule are not in the abstract.
- For us: the precision-tiers idea is taken for dense models. Read the full text before
  any precision-tier experiment.

### BitNest: bit-nested speculative decoding (read)
arXiv 2610.02800v2, 6 Oct 2026. University of Georgia, Northeastern. https://arxiv.org/html/2610.02800v2

- The 4-bit draft model is an exact subset of the 8-bit target: weights are stored as a
  4-bit base plane plus a 4-bit refinement plane. Drafting reads the base plane only;
  verification reads both. KV cache is nested the same way.
- 1.48x to 1.61x over FP16 autoregressive decoding on an RTX A6000, 95.2% acceptance.
  WikiText-2 perplexity for LLaMA-2-7B: FP16 5.47, BitNest 5.51.
- No MoE, no offloading, everything in VRAM.
- For us: nested planes are a natural tier boundary (base in VRAM, refinement elsewhere),
  which the paper does not explore.

### D2MoE and SliceMoE: bit-nested MoE experts with storage tiers (second pass, 2026-11-24)
Found while checking cache-aware routing; this corrects the table row on nested precision.

- D2MoE, arXiv 2504.15299 (abstract only): "matryoshka weight quantization (MWQ) to progressively
  compress expert weights in a bit-nested manner", a bit-width chosen per expert by a second
  routing step, and an I/O-compute pipeline with a "hottest-expert-bit-first" schedule under a
  memory budget; "up to 1.39x" throughput and "up to 53%" smaller peak memory on edge devices,
  accuracy "comparable ... as its INT8 counterparts". https://arxiv.org/abs/2504.15299
- SliceMoE, arXiv 2512.12990 (read, full text): caches experts "at slice-level granularity and
  assigns precision on demand", with a truncation-based nested low-bit and high-bit scheme (AMAT) so
  that no copies are duplicated; three-tier hierarchy "XPU < DRAM (LPDDR4) < UFS 3.1 (Flash)";
  DeepSeek-V2-Lite and Qwen1.5-MoE-A2.7B, "decode latency by up to 1.81x and 1.64x", "preserving
  near-high-bit accuracy". It describes D2MoE as using matryoshka quantization "in which lower-bit
  representations are embedded within the most significant bits of higher-bit weights".
  https://arxiv.org/abs/2512.12990
- For us: nested precision of MoE experts across a memory tier and a flash tier is not open. What
  these papers do not cover: GPU VRAM, RAM and SSD at once, MXFP4 checkpoints, gpt-oss, or a
  comparison at equal bytes against a smaller model (Rule 2). Neither text was read for numbers
  at equal bytes.

### DualSparse-MoE: neuron sparsity inside experts (read)
arXiv 2508.18376v1. https://arxiv.org/html/2508.18376v1

- Each expert's neurons are ranked on calibration data and split into a major and a minor
  half. Two thresholds on the normalized gate score: above, run the full expert; between,
  run the major half only; below, drop the expert.
- Evaluated on OLMoE-Instruct (our lab model), Mixtral-8x7B and DeepSeek-V2-Lite. About 25%
  of expert computation dropped for 0.08% to 0.28% average accuracy loss; 1.17x to 1.23x on
  the MoE module.
- Measures compute on 8 H20 GPUs. Memory and weight loading are explicitly out of scope.
- For us: both our first trick and the neuron-skipping follow-up are taken as ideas. What
  the paper does not have is bytes read per token or a control at equal bytes.

### AdapMoE: adaptive expert count (read)
arXiv 2408.10284, ICCAD 2024. https://arxiv.org/html/2408.10284v1, code https://github.com/PKU-SEC-Lab/AdapMoE

- Sensitivity-based gating: a Fisher-information estimate decides, per token and layer,
  whether one expert is enough. Plus gate-based prefetching for the next layers and a
  dynamic-programming cache allocation across layers.
- Mixtral-8x7B, RTX 4090, 4-bit: 25% fewer activated experts, 1.35x lower latency than
  their modified Mixtral-offloading baseline.
- For us: adaptive expert count is taken. Their per-layer sensitivity is a stronger rule
  than a plain gate-weight threshold.

### CITER: token-level routing (read)
arXiv 2502.01976v6. https://arxiv.org/html/2502.01976v6

- A small MLP on the small model's last hidden state decides per token whether the small
  or the large model generates it. Trained with preference-based policy optimization.
- Qwen2-1.5B with Qwen2-72B: up to 30% lower cost at equal accuracy than query-level routing.
- For us: it lowers average bytes per token by skipping the big model. It needs a trained
  router and both models resident.

### Lookup memory layers (read)
- L3, Large Lookup Layers, arXiv 2601.21461v3: learned per-token-id key/value tables that
  the hidden state attends over, held off the GPU. Trained from scratch.
  https://arxiv.org/html/2601.21461v3
- MoLE, Mixture of Lookup Experts, arXiv 2503.15798v2: experts take the token embedding as
  input, so their outputs are precomputed into a table on storage. Per-token loading is
  about 1/1500 to 1/2000 of an MoE's. Trained from scratch.
  https://arxiv.org/html/2503.15798v2, code https://github.com/JieShibo/MoLE
- Other candidates for the same phrase, abstract only: "Memory Layers at Scale"
  (arXiv 2412.09764), MemoryFormer (arXiv 2411.12992, hashed table lookups in place of
  fully connected layers), MeKi (arXiv 2602.03359), LUT-LLM (arXiv 2511.06174, FPGA).
- For us: every one describes training or a training-based conversion. None applies to an
  existing checkpoint such as gpt-oss as it is.

### hipfire: Rust inference engine for AMD RDNA (read)
https://github.com/Kaden-Schutt/hipfire (repo now under `warpfront`), v0.4.7, 15 Nov 2026.

- Rust, HIP via ROCm, not Vulkan. Linux; native Windows is "untested on GPU hardware".
  Covers gfx1100 (our card's family).
- MoE supported. Larger-than-VRAM models run "with host-mapped experts" and need enough
  host RAM; no SSD tier is described.
- RX 7900 XTX, qwen3.8-27b at 4-bit: 136 to 141 tok/s decode with MTP heads.
- For us: the closest engine in spirit, but a different API (HIP), a different OS and no
  SSD tier. A useful baseline if it can be made to run here.

## Routing that prefers experts in fast memory (second pass, 2026-11-24)

Short answer: published, several times, on pretrained models without retraining. Entries
marked "read" were fetched as full text and the quoted sentences were found in that text.

### Cache-Prior: Mixture of Cache-Conditional Experts (read)
arXiv 2412.00099, Skliar, van Rozendaal, Lepert, Boinovski, van Baalen, Nagel, Whatmough,
Bejnordi (Qualcomm AI Research). v1 27 Nov 2024, v2 24 Jun 2025, TMLR 06/2025.
https://arxiv.org/abs/2412.00099, full text https://arxiv.org/html/2412.00099v2

- Method: add a bonus to the router logits of experts already in DRAM, then take the top-K of
  the changed scores. Formula in the paper: `z' = z + lambda * Delta_avg * m_t`, where `m_t` is
  the cache mask and `Delta_avg` the average logit range. "lambda = 1" is "a fully cache-driven
  selection (lambda = 1, potentially zero cache misses, but higher perplexity)", which is the same
  idea as our "swap". The top-J experts (J = 1 or 2) are always loaded even if not cached. Their
  baselines are Max Rank (promote cached experts only from the top-M ranks), Cumsum threshold, and
  pruning (drop the miss); Cache-Prior beats all three at equal perplexity.
- Applied to a trained model, no retraining: "This approach is training-free and can be applied
  directly to off-the-shelf MoE models". Models: DeepSeek-V2-Lite, Qwen1.5-MoE-A2.7B, Phi-3.5-MoE,
  Mixtral-8x7B. LRU cache.
- Quality: with the cache at half the experts, miss rate falls Qwen 35% to about half, "with only
  a 0.5% perplexity increase"; Mixtral "incurs a much higher perplexity penalty (2.9%)";
  DeepSeek about 0.1%. MMLU and GSM8K are shown in plots only.
- Speed: "Our approach provides over a 2x speedup on-device", measured as throughput relative to
  the best LRU run, on two Snapdragon phones (12 GB and 16 GB), llama.cpp, CPU, Qwen1.5-MoE at 4 and
  8 bit with 30 and 45 of 60 experts cached. No tokens-per-second figure in the text.
- Their sensitivity test: replacing the top-ranked expert by a random one "severely compromises
  model performance"; the second-ranked one "noticeable degradation", but beyond rank 2 the
  fine-grained models (Qwen, DeepSeek) are "highly resilient".
- Prefetching is not part of it; the paper calls itself orthogonal to speculative routing.
- Not tested on gpt-oss. gpt-oss-120b routes 4 of 128 experts per layer, which is in the
  fine-grained class that the paper finds tolerant, but that is our inference, not a result.

### SMoE: expert substitution (read)
arXiv 2508.18983, Zhu, Li, Dai, Liu, Wang, Li, Xiao, Chen, Wang (Nanjing University). v1 title
"SMoE: An Algorithm-System Co-Design for Pushing MoE to the Edge via Expert Substitution"; v2
title "Enabling MoE on the Edge via Importance-Driven Expert Scheduling". ISCA 2026 per
https://cs.nju.edu.cn/lm/en/post/2026-04-17-isca-2026-smoe-edge-inference/index.html (search
snippet only). https://arxiv.org/abs/2508.18983, full text https://arxiv.org/html/2508.18983v2

- "substituting low-importance activated experts with functionally similar ones already cached
  in GPU memory"; low-score active experts are swapped for GPU-resident inactive experts of
  similar gate score, under a threshold alpha. Also prefetches the top-score experts one layer
  ahead, and evicts by average activation score.
- Pretrained models (deepseek-moe-16b, Qwen2-57B-A14B, XVERSE-MoE-A4.2B); the text has no training
  step that I could find (only the word in "reduced training costs").
- Numbers: "48% lower decoding latency with over 60% expert cache hit rate, while maintaining
  nearly lossless accuracy" (abstract); substitution raised the hit rate to 71% on Qwen2-57B-A14B on
  an A6000; accuracy shows "only negligible accuracy variation when the substitution threshold
  is below 0.35" (OpenCompass).

### BuddyMoE: offline-calibrated replacement pairs (read)
arXiv 2511.10054, Wang et al. (Shanghai Jiao Tong), 13 Nov 2025. https://arxiv.org/abs/2511.10054,
full text https://arxiv.org/html/2511.10054v1

- When a prefetch mispredicts, "the system dynamically substitutes a cached buddy expert". Buddy
  pairs come from co-activation and output similarity on calibration data, stored as a lookup table.
- Pretrained models, no retraining. "improves up to 10% throughput (tokens per second) with
  negligible accuracy loss". Small gain: the misses it covers are only the prefetch failures.

### Later work on the same idea (read unless marked)
- Prefetch-Steered Routing, arXiv 2610.34721, Huang (read, full text): cache-aware routing combined
  with prefetching of experts predicted by the next layer's router, on a deterministic "logical"
  cache so that results do not depend on copy timing. OLMoE-1B-7B, RTX 4090, 50% and 25% resident:
  "2.2-2.3x faster than exact routing with LRU and 25-30% faster than the Cache-Prior operating
  point". On Qwen3.6-35B-A3B, "where copies are cheap relative to computation", it keeps its quality
  edge but "not its speed". "Distillation-trained gates did not help". Its related-work paragraph
  names the families: cache-aware bonus (Cache-Prior), "expert substitution replaces missing experts
  with resident ones" (SMoE), and speculative execution. https://arxiv.org/abs/2610.34721
- MoE-CORE, arXiv 2610.01950 (abstract): executes router-selected experts exactly in the main
  configuration; "an optional score-based substitution path handles eligible low-score misses".
  https://arxiv.org/abs/2610.01950
- SliceMoE, arXiv 2512.12990 (read, full text): cache-aware routing "(Cache-Prior) ... accuracy
  collapses when enforcing the low miss-rate regime (<5%) required for feasible DRAM-Flash
  deployment"; proposes slice-level caching and nested precision instead. See the table below.
  https://arxiv.org/abs/2512.12990
- SpecMD, arXiv 2602.03921 (abstract): benchmark framework for caching policies; finds expert
  access "not consistent with temporal locality assumptions (e.g LRU, LFU)"; Least-Stale eviction,
  88% hit rate at 5% of VRAM on OLMoE. Whether it contains a routing bonus was only seen in a
  third paper's description (PSR), not in SpecMD itself.
- CECAR, NeurIPS 2026 poster, no arXiv record found (poster abstract only, read through a
  summarizing fetch tool): an ML-based cache policy predicts each expert's reuse distance and
  routing favors experts with short predicted distance; "Qwen3-30B-A3B ... 16 GB of VRAM, with
  non-resident experts fetched from SSD", 12.5 tokens/s, 4.5x over conventional MoE inference.
  Whether the predictor is trained, and any quality figure, are not in the abstract.
  https://neurips.cc/virtual/2026/poster/152287. **Same hardware class as ours, SSD tier included.**
- Trained in, not applied after the fact: CAR-MoE, NeurIPS 2026 (poster abstract): reinforcement
  learning "to fine-tune the MoE router and experts to increase cache hits", 1B and 7B models, no
  numbers in the abstract. https://neurips.cc/virtual/2026/164462. PSR's related work lists more
  (ReMoE, Sticky Routing, MELINOE, segment-level routing); only its list was read.
- For us: routing toward resident experts, as a bias or as substitution, on an already-trained
  model without retraining, is taken, with speed and quality reported on phones, consumer GPUs and
  A6000. Nothing found measures it on gpt-oss.

## Reading experts ahead of need (second pass, 2026-11-24)

Short answer: published for years. Predictors seen: the next layer's own router applied early
(Eliseev and Mazur, HOBBIT, PSR), a separately trained gate (Pre-gated MoE), a statistical table of
earlier layers' choices (EdgeMoE), an offline-trained LSTM (SiDA), request-level activation traces
(MoE-Infinity). Reach: one to three layers ahead for the router-based ones.

- **Eliseev and Mazur, "Fast Inference of Mixture-of-Experts Language Models with Offloading",
  arXiv 2312.17238 (read, PDF text).** LRU cache per layer plus speculative loading: "applying
  next layer's gating function to previous layer's hidden states". Loads 1 to 2 most likely
  experts, not replacing cached ones. Tested one, two and ten layers ahead on Mixtral-8x7B-Instruct;
  recall is only in a figure (no number in the text); "2-3 tokens per second" on T4 and RTX 3060
  class cards. Does not change outputs (exact). https://arxiv.org/abs/2312.17238
- **Pre-gated MoE, arXiv 2308.12066 (read, PDF text).** "the N-th pre-gate function ... identify the
  set of experts to activate for the (N+1)-th MoE block", one block ahead, a small MLP gate. **Needs
  training**: "our pre-gate functions are incrementally trained during the fine-tuning stage", so not
  usable on an existing checkpoint. Switch-style encoder-decoder models. Speed and quality numbers
  were not extracted from the text read. https://arxiv.org/abs/2308.12066
- **EdgeMoE, arXiv 2308.14352 (read, PDF text).** Predictor is a table, no network: offline, run the
  model on several datasets and build "a dictionary, wherein the key denotes the activation status of
  experts from two previous consecutive MoE layers, and the value denotes the probabilities of
  individual experts being activated in the subsequent MoE layer"; example 87.1% for one case in
  ST-base-8. Preloads 1 to 3 experts per layer in a separate thread until the router finishes.
  Reported: "1.19x to 2.77x inference speedup" over dynamic loading and STI, memory 1.05x to 1.18x
  smaller than holding the model; Switch Transformer models on Jetson TX2 and Raspberry Pi 4B (the
  abstract names Mixtral, but the evaluation read uses Switch). No overall hit rate in the text read.
  https://arxiv.org/abs/2308.14352
- **SiDA-MoE, arXiv 2310.18859 (read, PDF text).** "the hash function is an offline trained
  predictor", an LSTM, run on a separate thread one whole batch ahead; "up to 99% prediction
  accuracy on expert activation"; Switch Transformers; "up to 80% GPU memory saving with only less
  than 1% performance drop". Trained per model. https://arxiv.org/abs/2310.18859
- **MoE-Infinity, arXiv 2401.14361 (read, PDF text).** Request-level traces in an "Expert Activation
  Matrix", clustered by K-means, matched against the current request to guide prefetch and
  replacement; "3.1-16.7x per-token latency improvements" against vLLM, Ollama, DeepSpeed,
  BrainStorm. States that layer-order prediction can hurt: "inaccurate predictions can degrade
  performance even further than on-demand fetching". https://arxiv.org/abs/2401.14361
- **HOBBIT, arXiv 2411.01433 (read, through a summarizing fetch tool, not raw text).** Predictor
  applies the current layer's gate input to later layers, p = 1 to 3 gates stacked, "top-1 expert
  prediction accuracy for the next layer ... averaging 96%" and "around 90%" two or three layers
  ahead (Mixtral-8x7B). On a miss, by unimportance score: high-precision load, int4 or int2
  copy, or skip (T1 = 0.6, T2 = 0.9: about 67% / 30% / 3%). "no more than 1%" accuracy drop;
  built on llama.cpp. 3.21x to 3.29x over MoE-Offloading on an RTX 4090, up to 9.93x over
  MoE-Infinity on a Jetson. https://arxiv.org/html/2411.01433
- **Speculating Experts, arXiv 2603.19289 (abstract).** Speculates the future experts from current
  internal representations and runs the speculated ones; "up to 14% reduction in time per output
  token" over on-demand loading; some models need "lightweight estimators" because of representation
  drift. https://arxiv.org/abs/2603.19289
- Later experiments with prefetching and caching: AdapMoE, WiSP, BigMoeOnEdge, SSD-LLaMA above
  report little or no gain for single-stream decode; SMoE prefetches top-score experts one layer
  ahead; PSR inserts at most n predicted experts per layer into its cache.
- Not found: a published predictor for gpt-oss, and hit rates of any predictor on a model whose
  expert use is flat, as ours is. Predicting several tokens ahead was seen only as speculative
  decoding combined with prefetch (MoE-SpeQ arXiv 2511.14102, SP-MoE arXiv 2510.10302, search
  listing only, not read).
- For us: expert prefetch from earlier layers, tables, small networks and traces is taken. Nothing
  here is ours.
- **Prefetching into the processor's cache experts that RAM already holds** (searched 2026-11-26,
  two web searches, the result listings only; `results/qwen-kernels.md`, "The processor's cache as a
  tier"): not found. Every prefetch seen moves experts toward the GPU (over PCIe or from the SSD).
  The nearest is DAOP, arXiv 2501.10375 (listing only, not read): it predicts the next layer's
  experts and, for those on the CPU, computes them ahead on the current layer's hidden state,
  which changes the output. The predictor such a tier would use, the next layer's router on this
  layer's input, is Eliseev and Mazur's (above).

## Skipping or dropping experts in a trained model (second pass, 2026-11-24)

What is lost, as reported (all on pretrained models without retraining unless noted):

- **Not All Experts are Equal (NAEE), arXiv 2402.14800 (read, PDF text).** Post-training pruning
  and "dynamic skipping": for top-2 models, skip the second expert when its weight over the first
  one's is below a threshold (the median of the calibration set). Mixtral 8x7B, 5-shot GSM8K read
  from a flattened table: 58.61 with all 8 experts and 1.00x; 54.28 with dynamic skipping alone at
  1.08x; pruning to 6 experts 51.25 at 1.20x; to 4 experts about 1.27x. "nearly 90% performance of
  the Mixtral 8x7B Instruct model with half parameters and a 1.33x token generation speedup".
  Domain shift hurts: GSM8K "plummeting from 58.61 to 41.02" for the model pruned to 6 experts
  with C4 calibration data.
  https://arxiv.org/abs/2402.14800
- **LExI, arXiv 2509.02753 (abstract).** Data-free, fixes a different number of active experts per
  layer from the weights alone; "Qwen1.5-MoE achieves the same throughput on Nvidia H100 GPU with
  10% better accuracy than traditional expert pruning". https://arxiv.org/abs/2509.02753
- **Ban&Pick, arXiv 2509.06346 (abstract).** Post-training, plug-and-play; "Ban further dynamically
  prunes redundant experts"; Qwen3-30B-A3B "accelerating inference by 1.25x under the vLLM" with
  accuracy gains from the Pick half. https://arxiv.org/abs/2509.06346
- **Elbow-based routing, arXiv 2608.04401 (abstract).** Training-free, per-token k from the elbow
  of the sorted router probabilities; "average latency reduction of 5.3% while maintaining accuracy
  across six benchmarks". https://arxiv.org/abs/2608.04401
- **Lynx, arXiv 2411.08982 (abstract).** Batch-level: remaps low-affinity assignments to reduce the
  experts a batch invokes; "up to 1.30x improvement in throughput" with under 1 point accuracy
  loss. Aimed at batches, not at batch 1. https://arxiv.org/abs/2411.08982
- Already recorded above and relevant: Cache-Prior's pruning baseline (dropping the missed expert is
  the worst of its four ways); HOBBIT (3% of experts skipped, under 1% accuracy loss); AdapMoE
  (25% fewer experts); DualSparse-MoE (25% of expert compute for 0.08% to 0.28%); BigMoeOnEdge
  (gpt-oss-120b with top-2 instead of top-4: 2.19 tok/s against 1.30, "outputs change", no quality
  number found).
- Summary of the numbers: models with few large experts (Mixtral, 2 of 8) lose more per skipped
  expert than fine-grained ones; fine-grained models tolerate dropping the lowest-ranked experts;
  the cost grows with the share dropped and with distance of the calibration data from the task.
  No published quality figure for dropping experts of gpt-oss was found.

## Adjacent work (abstract only)

Second pass: HOBBIT, EdgeMoE, SiDA-MoE, MoE-Infinity and Pre-gated MoE were read in more than
the abstract; see "Reading experts ahead of need" above. The bullets below are the first
pass and are unchanged.

- HOBBIT, arXiv 2411.01433: mixed-precision expert offloading, built on llama.cpp. On a
  cache miss, less critical experts are replaced by low-precision versions. Up to 9.93x
  decode speedup over other offloading systems. **The closest prior art to precision tiers
  by gate weight.** The abstract does not say whether the low-precision copies are nested.
- EdgeMoE, arXiv 2308.14352: non-expert weights in memory, experts on storage, per-expert
  bit-width adaptation and predictive preloading. The earliest work found that pairs a
  storage tier with per-expert precision reduction.
- Fiddler, arXiv 2402.07033: runs cache-missed experts on the CPU so that expert weights
  are not shuttled to the GPU. Needs all experts in RAM.
- MoE-Infinity, arXiv 2401.14361: traces expert activation at batch size 1 to drive cache
  replacement and prefetching. 3.1x to 16.7x lower per-token latency than vLLM and Ollama.
- SiDA-MoE, arXiv 2310.18859: exploits activation sparsity to keep only part of the model
  in GPU memory. Pre-gated MoE, arXiv 2308.12066: changes the gating function so expert
  migration does not stall; not drop-in. ExpertFlow, arXiv 2410.17954: predicts expert use
  across all layers in one pass.
- FlashMoE, arXiv 2601.17063: SSD offload under limited RAM on a desktop, with a learned
  recency-and-frequency cache policy. Up to 2.6x.
- WiSP, arXiv 2606.21868: routing-aware expert pager on an RTX 3090. Reports that
  predictive prefetch does not help single-stream decode because PCIe is the bottleneck.
- "Cacheable by Design?", arXiv 2608.18261: Qwen3-235B (134 GB) on one 8 GB GPU decodes at
  0.44 tok/s warm, **matching a bytes-per-token over bandwidth model**: our thesis, already
  stated and measured. On Qwen3-30B an LRU cache holding 13.4% of experts serves 66% of requests.
- ProMoE, arXiv 2410.22134; OD-MoE, arXiv 2512.03927; CoMoE, arXiv 2508.09208: seen in a
  search listing only.

Expert prefetching is covered and mostly negative for single-stream decode: WiSP,
BigMoeOnEdge (below) and SSD-LLaMA all report little or no gain.

## gpt-oss-120b on small machines

No measurement was found for 16 GB VRAM with 32 GB RAM, which is our case: the 63 GB model
is larger than RAM and VRAM together (48 GB). The nearest ones:

- **Same model, smaller machine** (source):
  https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks-gpt-oss.md
  gpt-oss-120b Q4_K_M on a 12 GB Android phone, CPU, experts streamed with O_DIRECT:
  1.30 tok/s with a 2000 MiB expert cache (**27.1% hit rate**, 1292 MiB read from flash per
  token), 0.71 tok/s with no cache (1817 MiB per token), 2.19 tok/s when only the top 2
  experts run instead of 4 (590 MiB per token, outputs change). Plain mmap: 11 to 13 s per
  token. Prefetching made it worse.
- **Same hardware class, other models** (source, comments on llama.cpp issue 20757): 32 GB
  RAM with an RTX 4080 16 GB. A model that does not fit RAM plus VRAM (GLM-4.5-Air Q4_K_M):
  0.60 to 0.66 tok/s with expert streaming. A model that fits (Qwen3-Coder-30B): 8.0 to 8.7 tok/s.
- **Same model, 8 GB VRAM** (source, issue 20757 body): 12 to 14 tok/s at a claimed 98% to
  100% cache hit rate. RAM not stated; the design pins all experts in host RAM, so it very
  likely had more than 32 GB.
- **Same model, 32 GB VRAM with 64 GB RAM** (source, same issue): 36.2 to 47.6 tok/s with a
  static hot/cold expert split, and the remark that **gpt-oss routing is flat**: raising
  hot-list coverage from 28% to 45% gave only 2.3% more speed.

The 98% hit rate conflicts with the two other gpt-oss measurements (27% hits at a 2000 MiB
cache; "routing is flat"). Treat it as unreproduced.

**Measured here, 2026-11-24** (`results/archive/tiers.md`, `results/archive/baselines.md`). Our own routing
traces of gpt-oss-120b settle it: expert use is flat overall and local in time. A hot list
chosen in advance covers 62% of reads with half the pool ("routing is flat" holds). An LRU
cache of 2.1 GB hits 28.0%, against the 27.1% BigMoeOnEdge measured at 2000 MiB. LRU at
13% of the pool hits about 60%, so the 98% claim is still not reproduced. With half the
pool in fast memory LRU hits 93.6%. And llama.cpp b12675 on its defaults, on our 16 GB +
32 GB machine, runs gpt-oss-120b at 6.6 tok/s cold and 12.1 tok/s after six prompts:
the first measurement of this case that we know of, and above our 10 tok/s target.
None of the ideas involved are ours: LRU expert caches, the bandwidth model and the
best-possible (Belady) bound are all standard.

**Checked 2026-11-24: the GPU kernel design (source).** The engine's products give one
workgroup to each output row, split the row over its threads and add the shares up
(`engine/src/kernels.rs`). llama.cpp's Vulkan backend does the same, with one difference: a
workgroup computes several rows, not one. Files read in the llama.cpp repository (master,
and the tag b12675 for the same lines), directory `ggml/src/ggml-vulkan/vulkan-shaders/`:

- `mul_mat_vec.comp`, the shared float-activation kernel for all quant types:
  `layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;` (the workgroup size is a
  specialization constant) and in `main`:
  `const uint first_row = NUM_ROWS * (gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z);`
  then `compute_outputs(first_row, NUM_ROWS)`. In `compute_outputs`, thread `tid =
  gl_LocalInvocationID.x` walks the row: `const uint col = i*BLOCK_SIZE + K_PER_ITER*tid;` with
  `K_PER_ITER 8` for quantized types, accumulating into `temp[NUM_COLS][NUM_ROWS]`, and the
  function ends with `reduce_result(temp, d_offset, first_row, num_rows, tid);`.
- `mul_mat_vec_base.glsl`, the reduction. With subgroup arithmetic: `temp[j][n] =
  subgroupAdd(temp[j][n]);`, then partial sums of the subgroups go through shared memory
  (`tmpsh[j][n][gl_SubgroupID]`), `barrier()`, and `if (tid == 0)` sums them and writes
  `data_d[...]`. Without it, a tree reduction in shared memory:
  `for (uint s = BLOCK_SIZE/2; s > 0; s >>= 1) { if (tid < s) { ... tmpsh[j][n][tid] +=
  tmpsh[j][n][tid + s]; } barrier(); }`. Three variants are compiled (shared memory, subgroup,
  subgroup without shared memory).
- Rows per workgroup is `NUM_ROWS`, set by the host in `ggml-vulkan.cpp`: the MXFP4 pipeline is
  created with `{rm_iq, 1, 1}, {wg_size_subgroup16, rm_iq, i+1}` (work-group divisor, then the
  constants BLOCK_SIZE, NUM_ROWS, NUM_COLS) and `uint32_t rm_iq = 2 * rm_kq;` with `rm_kq = 2`, and 4
  on AMD GCN; so 4 rows per workgroup on an RDNA card. The workgroup size is the subgroup size
  (at least 16), or four times that. The dispatch helper that turns rows into workgroup counts was
  not located in the file copy read, so the division by `rm_iq` is inferred from `wg_denoms`
  and from `first_row = NUM_ROWS * WorkGroupID`, not read directly.
- MoE expert products use the same shader compiled with `MUL_MAT_ID`: the expert is picked in
  `get_offsets` by `data_ids[expert_i0 + p.expert_i1 * p.nbi1]`, the expert's weights start at
  `expert_id * (p.batch_stride_a / QUANT_K)`, and the workgroup's y index selects which of the
  token's experts it works on; an id of -1 zeroes the row ("expert_skip").
- MXFP4 has a kernel. `vulkan-shaders-gen.cpp` builds `mul_mat_vec_mxfp4_*` and
  `mul_mat_vec_id_mxfp4_*` from `mul_mat_vec.comp` (with a variant `_ocp` that uses the hardware
  fp4 unpack when the device has it), and `mul_mat_vec_mxfp4_q8_1_*` from `mul_mat_vecq.comp`
  (integer dot product against activations quantized to 8 bits). Dequantization is
  `kvalues_mxfp4[vui & 0xF], kvalues_mxfp4[vui >> 4]) * 0.5` in `dequant_funcs.glsl`, scale
  `e8m0_to_fp32(data_a[a_offset + ib].e)`. Which one runs: `ggml_vk_should_use_mmvq` returns true
  for batch above 1; for batch 1 on AMD it returns false when `k < 2048`, and otherwise true
  for every type except Q8_0 (true only on GCN). So on an AMD card an MXFP4 product at batch 1
  whose row length is 2048 or more takes the integer-dot path `mul_mat_vecq.comp`, which has the
  same shape (`first_row = NUM_ROWS * (...)`, `reduce_result` at the end); shorter rows take the
  float path. Row lengths of gpt-oss were not read for this entry. The user can also force
  either path through `device->mmvq_mode` (the setting's name was not traced).
- Nothing about our kernels is claimed as new. The measured gain (4 times over one thread per
  row on this card) is recorded in `results/archive/engine.md` as a fact about our own code. Not
  compared: how fast llama.cpp's kernel is against ours on this card, only that its shape is the same.

**Checked 2026-11-24: routing around a cache miss.** `lab/missing.py` (no longer in the lab; the model it served is gone, see [results/archive/prebuild.md](../results/archive/prebuild.md)) tested three ways to not
wait for a missed expert: drop it, drop it and rescale, or let the router pick its best 4 among
the experts in memory ("swap"). All three are published; see "Routing that prefers experts in fast
memory" above. Drop: Cache-Prior's pruning baseline, HOBBIT's skip, NAEE, top-2 in
BigMoeOnEdge. Swap in its restricted form: Cache-Prior with lambda = 1 ("fully cache-driven
selection"), Max Rank (cached experts promoted only from the top-M ranks), SMoE and BuddyMoE
(substitute a similar cached expert). One thing in `lab/missing.py` that those papers do not
state is the output weights: Cache-Prior uses the changed scores only to rank ("We still use the
unmodified router logits to compute the expert weights"); whether our swap does the same is still
to compare. Nothing here may call swap new. The same paper also describes a learned
variant (a two-layer MLP that outputs the bias from the cache state and the router logits), which
is trained.

The official llama.cpp gpt-oss guide (https://github.com/ggml-org/llama.cpp/discussions/15396,
read in part) only lists machines that hold the whole model in memory.

**Checked 2026-11-25: simulating the tiers from recorded routing.** `lab/sim.py` replays a
recorded run through a copy of the engine's cache rules and a fitted clock, to try a policy
without the model. Replaying a recorded trace of accesses through a model of a storage
hierarchy is the standard way to evaluate one: Mattson, Gecsei, Slutz and Traiger, "Evaluation
Techniques for Storage Hierarchies", IBM Systems Journal 9(2), 1970, pages 78 to 117 (the
bibliographic record on DBLP, https://dblp.uni-trier.de/db/journals/ibmsj/ibmsj9.html; the paper
itself was not read). The expert-cache papers above evaluate policies on routing traces as well
(MoE-Infinity, and `lab/tiersim.py` here since phase 1). Nothing about the simulator is claimed
as new; what is recorded in `results/archive/sim.md` is how close it comes to this engine on this PC.

## Making experts smaller (third pass, 2026-11-25)

For the question of how small an MXFP4 expert can be made (`lab/shrink.py`, `lab/lossy.py`, no longer in the lab; their record is [results/archive/shrink.md](../results/archive/shrink.md)).
Every page below was read through a summarizing fetch tool, not as raw text: the quotes are
as that tool returned them and were not checked against the raw text. "Abstract" means only
the arXiv record was read; "full text" means the HTML paper was read that way. Searches were
generic (no project, person or machine named).

### gpt-oss itself
- **Model card**, arXiv 2508.10925, 5 Aug 2025 (full text): "We post-trained the models with
  quantization of the MoE weights to MXFP4 format", "where weights are quantized to 4.25 bits per
  parameter"; checkpoint 60.8 GiB (120b) and 12.8 GiB (20b). Whether that is quantization-aware
  training in the usual sense is not said in the parts read. https://arxiv.org/abs/2508.10925
- **No public variant of gpt-oss-120b has experts below MXFP4.** Unsloth's GGUF page
  (https://huggingface.co/unsloth/gpt-oss-120b-GGUF, read) lists Q2_K at 62.6 GB, Q3_K_M 62.6,
  Q4_K_M 62.8, Q8_0 63.4, F16 65.4: all the size of the MXFP4 file, and it says "The models are
  trained with native MXFP4 precision for the MoE layer". A third party's table of bartowski's
  GGUFs (https://modelfit.io/quant-compare/gpt-oss-120b/, read) gives 58.3 to 59.0 GB for every
  type from IQ2_M to Q8_0, no quality figure measured. So in what is published, "Q2_K" of gpt-oss
  changes the other tensors and leaves the experts at MXFP4. llama.cpp's quantizer (source,
  `src/llama-quant.cpp` on master, read in two parts) maps the experts to MXFP4 under its
  `MXFP4_MOE` file type and refuses to requantize an already quantized tensor unless
  `allow_requantize` is set ("requantizing from type %s is disabled"); why the publishers kept
  the experts was not found.
- AMD's blog on MXFP4 and MXFP6 (https://rocm.blogs.amd.com/software-tools-optimization/mxfp4-mxfp6-quantization/README.html,
  29 Oct 2025, read): for gpt-oss-120b, "accuracy performance MXFP6 > MXFP4-MXFP6 > MXFP4"; the
  numbers are only in a figure, and which weights were the source was not said.
- Not found: any measurement of gpt-oss's experts below 4 bits (search for 2-bit and 3-bit
  gpt-oss results returned community MLX builds whose pages could not be opened, HTTP 401).

### Lossless coding of quantized weights
- **SSD-LLaMA** (above): lossless rANS coding of 4-bit weights, decoded on the GPU; SSD
  traffic 8.89 to 5.93 GB per token.
- **DFloat11**, arXiv 2504.11651, Zhang et al., NeurIPS 2025 (abstract): entropy-codes BF16
  weights, "reduces LLM and DM size by 30% while preserving outputs that are bit-for-bit
  identical", decoded by "a custom GPU kernel" with "compact, hierarchical lookup tables (LUTs)
  that fit within GPU SRAM". BF16, not 4-bit. https://arxiv.org/abs/2504.11651
- **EntroLLM**, arXiv 2505.02380, Sanyal et al. (abstract): Huffman coding of uint8 and uint4
  weights after a quantizer made to help it, "up to 30% storage savings over uint8 and 65% over
  uint4 models", "a parallel decoding strategy", Jetson. https://arxiv.org/abs/2505.02380
- **LazyWeights**, arXiv 2611.17108, Sanyal, Datta, Chinchali, Nov 2026 (abstract): codes
  Huffman-coded "losslessly in interleaved lanes", decoded "on demand in a small unit between
  DRAM and L2" (an ASIC of 0.21 mm2); on a CPU, "58-64% less time ... than the GGUF runtime".
  https://arxiv.org/abs/2611.17108
- **MINE**, arXiv 2611.09424, Schaetzle and Pueschel, Nov 2026 (abstract): "dtANS-LLM, a GPU
  entropy coding scheme", parameters auto-tuned "for each tensor and GPU"; it exploits "the
  non-uniform distribution of weights, which persists even after quantization"; Llama 3.1 8B,
  "speedups of 2.52x and 1.48x over the fastest baseline on an RTX 4060 Ti and an RTX 5090"
  (single stream). https://arxiv.org/abs/2611.09424
- **QMoE**, arXiv 2310.16795, Frantar and Alistarh, Oct 2023 (full text): GPTQ to ternary and
  2-bit on the experts of SwitchTransformer-c2048, then "a dictionary-based code with fixed length
  codewords mapping to a variable number of symbols" (2^16 entries), decoded by one warp per row
  in a fused kernel; "0.807 bits per parameter", C4 loss 1.18 (bf16) to 1.20 (2-bit) and 1.26
  (ternary); round-to-nearest ternary 2.15. The model is about 90% zeros after ternary; smaller
  models lose more. 16 hours on one A6000 for 1.6T parameters. https://arxiv.org/abs/2310.16795
- For us: entropy coding of 4-bit weights is taken, on GPUs, CPUs and in hardware. None of these
  sources is about MXFP4's shared exponents, or gpt-oss.

### Fewer bits after training (any model)
- **GPTQ**, arXiv 2210.17323, Frantar, Ashkboos, Hoefler, Alistarh (abstract): one-shot,
  "approximate second-order information", "3 or 4 bits per weight", 175B "in approximately four
  GPU hours". https://arxiv.org/abs/2210.17323
- **AWQ**, arXiv 2306.00978, Lin et al. (abstract): per-channel scaling from activation statistics,
  "Protecting only 1% salient weights can greatly reduce quantization error", "does not rely on any
  backpropagation or reconstruction". https://arxiv.org/abs/2306.00978
- **AQLM**, arXiv 2401.06118, Egiazarian et al., ICML 2024 (abstract): additive multi-codebook
  quantization, "2 to 3 bits per parameter", "Pareto optimal in terms of accuracy-vs-model-size",
  GPU and CPU kernels. https://arxiv.org/abs/2401.06118
- **QuIP#**, arXiv 2402.04396, Tseng et al. (abstract): randomized Hadamard incoherence and
  codebooks from the E8 lattice, "<= 4 bits per weight", and it "uses fine-tuning".
  https://arxiv.org/abs/2402.04396
- For us: scalar requantization with fitted scales, activation-aware weighting, small codebooks
  over groups of weights and second-order rounding are all taken. All of these start from 16-bit
  weights; none in the parts read starts from a 4-bit format the model was trained in.

### Fewer bits for MoE experts, and precision by how often an expert is used
- **QuantMoE-Bench**, arXiv 2406.08155v2, Li et al., Feb 2025 (full text): GPTQ, group 128, on
  Mixtral-8x7B and DeepSeek-MoE-16B. Uniform 3-bit 70.69% average accuracy on Mixtral, 2-bit
  40.53%; frequency-based allocation ("+Freq": 4 bits to the most used experts, from calibration
  routing) with attention at 4 bits: 71.38% at 3.27 bits. Against random choice of the experts
  that get more bits: Mixtral 63.82% against 63.70%, "the advantage ... is less significant";
  DeepSeek 64.66% against 63.83%. https://arxiv.org/abs/2406.08155
- **Mixture Compressor (MC)**, arXiv 2410.06270, Huang et al. (abstract): bit-widths per expert by
  linear programming over "activation reconstruction error, routing scores, and activated
  frequencies"; "at 2.54 bits, MC compresses 76.6% of the model, with only a 3.8% average accuracy
  loss". https://arxiv.org/abs/2410.06270
- **MxMoE**, arXiv 2505.05799 (abstract): mixed precision from "parameter sensitivity, expert
  activation dynamics, and hardware resources"; a 2.25-bit result against GPTQ (the abstract's
  sentence is garbled). https://arxiv.org/abs/2505.05799
- **MoQE**, arXiv 2310.02410, Kim, Fahim, Awadalla (abstract): "ultra low-bit down to 2-bit
  quantizations only to expert weights"; expert layers "much more robust to the quantization than
  conventional feedforward networks (FFN) layers", "even without any additional training in most
  cases". https://arxiv.org/abs/2310.02410
- **MiLo**, arXiv 2504.02658 (abstract): 3-bit MoE plus low-rank compensators, "does not rely on
  calibration data", "Tensor Core-friendly 3-bit kernels". https://arxiv.org/abs/2504.02658
- **ProQuant**, arXiv 2610.30779, Oct 2026 (abstract): expert pruning and bit-width assignment
  together; "higher-precision experts to substitute for severely degraded ones". Bit widths and
  models are not in the abstract. https://arxiv.org/abs/2610.30779
- Already recorded above: HOBBIT (int4 or int2 copies for missed experts), EdgeMoE (bit-width per
  expert), D2MoE and SliceMoE (bit-nested experts across memory tiers).
- For us: low-bit experts, mixed precision by use and by sensitivity are taken. The finding that
  allocation by use beats random allocation only a little on a model with even routing (Mixtral)
  is theirs, and it bears on gpt-oss, whose routing is flat (`results/archive/tiers.md`).

### Structure across the experts of a layer
- **D2-MoE**, arXiv 2502.17298, Gu et al., ICML 2025 (full text): a shared base (the Fisher-weighted
  mean of the experts) and each expert's difference by truncated SVD. Mixtral-8x7B: average
  accuracy 0.63 to 0.57 and WikiText-2 perplexity 3.98 to 5.28 at 40% compression; 0.52 and 6.46
  at 60%. CKA similarity between experts "consistently falls within the 0.3 to 0.5 range".
  512 WikiText-2 samples; about an hour per model. https://arxiv.org/abs/2502.17298
- **MoBE**, arXiv 2508.05257, Chen et al., Aug 2025 (full text): each up/gate matrix as an
  expert-specific factor times a combination of basis matrices shared by the layer, fitted to the
  weights (data-free, Adam); "24%-30%" fewer parameters for "1%-2%" accuracy on DeepSeek-V3,
  Qwen3-235B, Kimi-K2 and others; down projections left as they are. It reports that the experts'
  effective rank exceeds what SVD truncation can keep (about 1593 for Kimi-K2), so SVD methods lose
  much. gpt-oss is not among its models. https://arxiv.org/abs/2508.05257
- For us: a shared part plus small per-expert differences is taken, with its cost reported on
  16-bit models. What none reports: how much a mean or shared basis explains in a model whose
  experts are already at 4 bits.

### Fewer rows: hidden units of an expert
- **CAMERA**, arXiv 2508.02322, Xu et al., AAAI 2026 (abstract): "micro-expert" as a unit "that
  spans across matrices", structured pruning of them at "20% to 60%", and a mixed-precision
  variant at 2 bits; "Qwen2-57B-A14B in less than 5 minutes on a single NVIDIA A100-40GB GPU".
  https://arxiv.org/abs/2508.02322
- Found in a search listing only, not read: TENP (arXiv 2606.09885, neurons inside each expert)
  and SlimMoE (arXiv 2506.18349, neurons removed, then distillation).
- Already recorded above: DualSparse-MoE (major and minor halves of an expert's neurons).
- For us: dropping an expert's hidden units by importance on calibration data is taken.

## What Qwen3.8-Flash-Next is built from (2026-11-25)

For `docs/qwen4exp.md`. The model's own code was read in full (llama.cpp b12675
`src/models/qwen4exp.cpp`; transformers `modeling_qwen4_exp.py` from `main`, fetched
2026-11-25 into `tools/qwen4exp-ref/`). The papers below are abstract only: the arXiv
records were fetched through the arXiv API that day; none was read further. Which paper a
part of the model follows is our reading of the code, not a statement in it.

- Linear attention with the delta rule, **DeltaNet**: Yang et al., "Parallelizing Linear
  Transformers with the Delta Rule over Sequence Length", arXiv 2406.06484 (the chunked
  parallel form). https://arxiv.org/abs/2406.06484
- The gate on the delta rule, **Gated DeltaNet** (the model card's name for its 36
  recurrent layers): Yang, Kautz, Hatamizadeh, "Gated Delta Networks: Improving Mamba2
  with Delta Rule", arXiv 2412.06464. https://arxiv.org/abs/2412.06464
- A sigmoid gate after attention, per head: Qiu et al., "Gated Attention for Large Language
  Models: Non-linearity, Sparsity, and Attention-Sink-Free", arXiv 2505.06708.
  https://arxiv.org/abs/2505.06708
- Several residual streams in place of one: Zhu et al., "Hyper-Connections", arXiv
  2409.19606, and Xie et al., "mHC: Manifold-Constrained Hyper-Connections", arXiv
  2512.24880. The model's mixer is simpler than both as we read them: no matrix mixes the
  streams, they are gated and averaged into the block input and each gets the block output
  back with its own weight. llama.cpp implements it with its DeepSeek-V4 hyper-connection
  ops. https://arxiv.org/abs/2409.19606, https://arxiv.org/abs/2512.24880
- A cheap indexer picking what the attention reads: DeepSeek Sparse Attention in
  "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models", arXiv 2512.02556
  (llama.cpp's op for it is named `lightning_indexer`); keys pooled over blocks and blocks
  selected per query: Yuan et al., "Native Sparse Attention", arXiv 2502.11089.
  https://arxiv.org/abs/2512.02556, https://arxiv.org/abs/2502.11089
- Hashed n-gram embeddings looked up, gated by the hidden state and passed through a short
  convolution: Cheng et al., "Conditional Memory via Scalable Lookup: A New Axis of Sparsity
  for Large Language Models" (Engram), arXiv 2601.07372; n-gram input vocabularies in
  general: Huang et al., "Over-Tokenized Transformer", arXiv 2501.16975.
  https://arxiv.org/abs/2601.07372, https://arxiv.org/abs/2501.16975
- For us: nothing here is ours. These are the parts the engine must implement exactly.

## A long context: sliding-window caches and their checkpoints (2026-11-25)

Read in the help of llama.cpp b12675's server on this PC (`llama-server --help`); the pull
requests it links were not read.

- llama.cpp keeps a sliding-window layer's cache at the window's size unless `--swa-full`
  ("use full-size SWA cache (default: false)", PR 13194).
- To reuse a prompt's start after the window has moved on, the server keeps "context
  checkpoints": `--ctx-checkpoints N` (also `--swa-checkpoints`, default 32 per slot, PR
  15293), at least `--checkpoint-min-step` tokens apart (default 8192).
- For us: the engine's ring for gpt-oss's sliding layers, and the windows it keeps every 1024
  positions for `Model::rewind`, are the same two ideas. Nothing here is ours.

## What Qwen3.8-Flash-Next's vision encoder is built from (2026-11-25)

For `docs/qwen4-vision.md`. The model's code was read (llama.cpp b12675 `tools/mtmd`;
transformers `modeling_qwen4_exp.py` and `vision_utils.py`, in `tools/qwen4exp-ref/`). The
papers are abstract only: the arXiv records were fetched through the arXiv API that day. Which
paper a part follows is our reading of the code, not a statement in it.

- A transformer over patches of 16 x 16 pixels, **ViT**: Dosovitskiy et al., "An Image is
  Worth 16x16 Words: Transformers for Image Recognition at Scale", arXiv 2010.11929.
  https://arxiv.org/abs/2010.11929
- Its shape, 27 blocks of width 1152, 16 heads, MLP 4304, is the **SoViT-400m** shape of
  Alabdulmohsin et al., "Getting ViT in Shape: Scaling Laws for Compute-Optimal Model Design",
  arXiv 2305.13035, used by SigLIP's so400m encoder (checked against the `vision_config` of
  `google/siglip-so400m-patch14-384` on Hugging Face, fetched that day; patch 14 there, 16
  here). SigLIP: Zhai et al., "Sigmoid Loss for Language Image Pre-Training", arXiv
  2303.15343; SigLIP 2: Tschannen et al., arXiv 2502.14786. https://arxiv.org/abs/2305.13035,
  https://arxiv.org/abs/2303.15343, https://arxiv.org/abs/2502.14786
- Pictures at their own size and aspect, a varying number of tokens: **NaViT**, Dehghani et
  al., "Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution", arXiv
  2307.06304; Qwen2-VL's "Naive Dynamic Resolution" and **M-RoPE** (three position axes for
  text, images and video), Wang et al., "Qwen2-VL: Enhancing Vision-Language Model's
  Perception of the World at Any Resolution", arXiv 2409.12191. https://arxiv.org/abs/2307.06304,
  https://arxiv.org/abs/2409.12191
- Rotary positions in two dimensions inside the encoder: Heo et al., "Rotary Position
  Embedding for Vision Transformer", arXiv 2403.13298. https://arxiv.org/abs/2403.13298
- **Interleaved M-RoPE** and timestamps written as text for video: the Qwen3-VL Technical
  Report, Bai et al., arXiv 2511.21631 ("an enhanced interleaved-MRoPE", "text-based time
  alignment for video"). Its third upgrade, **DeepStack** (Meng et al., arXiv 2406.04334), is
  switched off in this model (`deepstack_visual_indexes` empty). Window attention in the
  encoder, Qwen2.5-VL (Bai et al., arXiv 2502.13923), is not used here either: every patch
  attends to every patch. https://arxiv.org/abs/2511.21631, https://arxiv.org/abs/2406.04334,
  https://arxiv.org/abs/2502.13923
- For us: nothing here is ours. The encoder is a ViT of a published shape with Qwen's merger;
  the engine must implement it exactly.

## Several tokens a pass: multi-token prediction and speculative decoding (2026-11-25)

For `docs/qwen4-mtp.md`. The arXiv records were fetched that day and their abstracts read
through a summarizing fetch tool; for DeepSeek-V3 the HTML full text was searched for its MTP
section, and the DFlash2 page was read the same way. Nothing else of these papers was read.

- **Heads that propose several tokens, checked in one pass:** Stern, Shazeer, Uszkoreit,
  "Blockwise Parallel Decoding for Deep Autoregressive Models", arXiv 1811.03115 (NeurIPS
  2018): the model proposes several outputs at once and keeps the longest prefix a scoring
  model confirms; "real-time speedups of up to 4x over standard greedy decoding".
  https://arxiv.org/abs/1811.03115
- **Speculative decoding, the output unchanged:** Leviathan, Kalman, Matias, "Fast Inference
  from Transformers via Speculative Decoding", arXiv 2211.17192: a small model drafts, the
  large one verifies in parallel, "without any changes to the outputs"; "2X-3X" on T5-XXL.
  https://arxiv.org/abs/2211.17192 . The same idea with "a novel modified rejection sampling
  scheme which preserves the distribution of the target model within hardware numerics":
  Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling", arXiv
  2302.01318, "2-2.5x" on Chinchilla 70B. https://arxiv.org/abs/2302.01318
- **Extra heads of the model itself:** Cai et al., "Medusa: Simple LLM Inference Acceleration
  Framework with Multiple Decoding Heads", arXiv 2401.10774: several heads on the last hidden
  state, a tree of candidates verified with tree attention; "over 2.2x" with the backbone
  frozen, 2.3x to 3.6x trained together. https://arxiv.org/abs/2401.10774
- **A one-layer draft that reads the target's features:** Li et al., "EAGLE: Speculative
  Sampling Requires Rethinking Feature Uncertainty", arXiv 2401.15077: the draft predicts the
  second-to-top-layer features from the features and the token sequence advanced by one step,
  the pairing (h_{q-1}, t_q) that llama.cpp's MTP driver also uses; 2.7x to 3.5x on
  LLaMA2-Chat 70B. https://arxiv.org/abs/2401.15077 . EAGLE-3 (arXiv 2503.01840) fuses
  features of several target layers and predicts tokens directly, "up to 6.5x".
  https://arxiv.org/abs/2503.01840
- **Multi-token prediction as a training objective:** Gloeckle et al., "Better & Faster Large
  Language Models via Multi-token Prediction", arXiv 2404.19737: independent output heads on
  a shared trunk, trained to predict the next n tokens; 4-token models "up to 3 times faster
  at inference" with self-speculative decoding. https://arxiv.org/abs/2404.19737
- **The head this model has, sequential and sharing the embedding and the output head:**
  DeepSeek-AI, "DeepSeek-V3 Technical Report", arXiv 2412.19437: each MTP module combines the
  previous depth's representation and the next token's embedding (each through RMSNorm,
  concatenated, projected) and runs one Transformer block; "its embedding layer is shared
  with the main model" and so is "its output head". Used for speculative decoding: "the
  acceptance rate of the second token prediction ranges between 85% and 90% across various
  generation topics", "delivering 1.8 times TPS". Qwen3.8-Flash-Next's head is this design
  with hyper-connections (four streams projected one by one) and an MoE layer.
  https://arxiv.org/abs/2412.19437
- **A block of drafts in one pass:** Chen, Liang, Liu, "DFlash: Block Diffusion for Flash
  Speculative Decoding", arXiv 2602.06036 (ICML 2026): a light block-diffusion draft,
  conditioned on context features of the target, writes a whole block in one forward pass;
  "over 6x lossless acceleration", "up to 2.5x" over EAGLE-3. https://arxiv.org/abs/2602.06036 .
  DFlash 2 (https://inco.ai/blog/dflash2/, read through the fetch tool): a two-tap dynamic
  convolution around each sublayer and a candidate selector over the top 16 tokens of each
  block position; on Qwen3.8-27B with blocks of 8, mean acceptance length 4.80 against 4.28
  for the 27B's MTP head (GSM8K, MATH-500, HumanEval, MBPP, MT-Bench), "2.7–3.4×" in SGLang at
  batch size 1. The Flash-Next model's `dflash-*` sidecar is a DFlash 2 draft
  (ggml-org's model page).
- **The model as its own block drafter:** NVIDIA, "SoloSpec", arXiv 2612.23239 (2026-12-14),
  https://github.com/NVlabs/SoloSpec: a LoRA on the target's attention and recurrent
  projections drafts a block in one pass of the whole model (all-visible inside the block, one
  shared set of experts on MoE), the same weights without it verify a chain or a small tree;
  two passes or one. On Qwen3.6-35B-A3B at batch size 1, 5.0 to 6.5 tokens a pass at
  temperature 1 and 1.46 to 1.82 times plain decoding. Priced for this engine and not built
  ([negative-results.md](negative-results.md), "The model as its own block drafter: SoloSpec").
- **Speculative decoding on MoE, where verifying reads more experts:**
  - Saxena et al., "Utility-Driven Speculative Decoding for Mixture-of-Experts", arXiv
    2506.20675: "draft tokens collectively activate more weights, increasing data movement and
    verification time by 2-3x"; "speculation causes slowdowns up to 1.5x"; Cascade turns
    speculation on and off and picks K by its measured utility. https://arxiv.org/abs/2506.20675
  - McDanel et al., "MoE-Spec: Expert Budgeting for Efficient Speculative Decoding", arXiv
    2602.16052: "large draft trees activate many unique experts"; a fixed expert capacity per
    layer during verification, "10--30% higher throughput" than EAGLE-3 baselines (an
    approximation of the target). https://arxiv.org/abs/2602.16052
  - Huang et al., "MoESD: Unveil Speculative Decoding's Potential for Accelerating Sparse MoE",
    arXiv 2505.19645: "under medium batch sizes, MoE surprisingly benefits more from SD than
    dense models", once a step already loads every expert; up to 2.29x on Qwen2-57B-A14B.
    https://arxiv.org/abs/2505.19645
- **Speculative decoding with offloaded experts:**
  - Wang et al., "Accelerating Mixture-of-Experts Inference by Hiding Offloading Latency with
    Speculative Decoding" (SpecMoEOff), arXiv 2508.21706: speculative decoding "to enlarge the
    workload of each expert", GPU and CPU orchestrated by a roofline analysis; "up to 2.5x
    decode throughput" over MoE offloading systems. https://arxiv.org/abs/2508.21706
  - Wang et al., "Specter: Fast MoE Inference via Quantization-Enabled Multi-Step Speculative
    Offloading", arXiv 2511.14102: a quantized draft on the GPU predicts the experts the
    verification will need, fetched from host memory ahead of it; 1.50x on average, 1.88x at
    best, single request. https://arxiv.org/abs/2511.14102
  - Li et al., "MoE-SpAc", arXiv 2603.09983: the draft's predictions steer which experts are
    prefetched or evicted under edge memory limits; "average 4.04x" over standard baselines.
    https://arxiv.org/abs/2603.09983
- **What a checking pass reads on an MoE, as bytes** (found on 2026-11-25, night;
  the arXiv abstract pages and the first 40,000 characters of each HTML full text were read
  through a fetch tool, the rest came as that tool's summary or was not read):
  - Lan, "Speculative Decoding for Mixture-of-Experts Models: Expert Bytes, Kernel Bandwidth
    and the Best Draft Length", arXiv 2610.34440 (25 Oct 2026): "consecutive tokens often
    select the same experts"; an engine that reads each selected expert once per pass asks
    for the union's bytes, one that multiplies each token's experts separately for m n W.
    Layer-mean reuse at 9 tokens: 0.762 (OLMoE), 0.780 (Qwen3-30B-A3B), 0.856 (gpt-oss-20b).
    llama.cpp (Metal, CUDA) and MLX-LM multiply each token's experts separately on passes of
    up to 8 tokens; reading once is faster only where its share of the bytes is below its
    share of the bandwidth, "only from 5 to 8 tokens per pass, or never". A step-time model
    (fixed work, dense bytes over their bandwidth, expert bytes over theirs) and "the best
    draft length is a monotone staircase in the acceptance rate". Measured on an M4 Max and
    an RTX 4070 Ti SUPER, experts in the GPU's memory as far as read.
    https://arxiv.org/abs/2610.34440
  - Amankulov, Mamatin, "The Limits of Speculation: Bounding Speculative Decoding in
    Mixture-of-Experts", arXiv 2609.22156 (26 Aug 2026): verification time fitted as a
    constant plus a slope times the layer-averaged number of unique experts of the pass,
    with coefficients per draft length; the best length "locally governed by a necessary
    condition balancing marginal cost against expected progress". Qwen3-Coder-30B-A3B with
    EAGLE-3 on one A100 (the tool's summary). No offloading. https://arxiv.org/abs/2609.22156
  - Ours against these (`docs/qwen4-mtp.md` section 13): 512 experts a layer and 10 picked,
    so less is shared (the seventh and eighth token of a run each bring 3.9 new experts a
    layer of their 10, reuse 0.61, where they report 0.76 to 0.86 at the ninth); our
    short run already reads each expert of RAM once for all its positions; and the part
    neither paper has, the drive: the experts a run's positions miss are not shared at all,
    each position brings its own.
- **Drafts copied from the prompt, no draft model:** Saxena, "Prompt Lookup Decoding"
  (https://github.com/apoorvumang/prompt-lookup-decoding, 2023): the last few tokens are
  searched for in the prompt and the tokens that followed them there are the draft, for
  "summarization, document QA, multi-turn chat, code editing", where output repeats input;
  its experiments used n-grams of up to 3 and drafts of 10. llama.cpp has it as
  `examples/lookup` (`ngram_min`, `ngram_max`, `n_draft`; its PR 4484) and llama-cpp-python
  as `llama_speculative.py` (longest n-gram first, defaults 2 and 10). Read: the search
  tool's summary of those pages, not the sources. Not found: lookup drafts checked on an
  MoE whose experts are in tiers. For us it is a second source of drafts for the head's
  checking run.
- **llama.cpp b12675** (source, `common/speculative.cpp`): the MTP driver used in
  `docs/qwen4-mtp.md`, with the recurrent layers rolled back from per-position copies of
  their state (`n_rs_seq`), and DFlash, DFlash 2, DSpark, LiliCorr and EAGLE-3 drivers.
- For us: drafting with the model's own head, verifying in one batch, and doing it for an MoE
  with experts off the GPU are all taken. What we did not find: the head's gain measured
  where most of a token is expert reads from RAM and an SSD with the experts of a batch's
  positions mostly not shared (our case, `docs/qwen4-mtp.md` §8), and the head's own experts
  placed in such tiers.

## Which expert leaves memory: cache replacement (2026-11-25)

For `results/qwen-keep.md`: the rule by which RAM lets an expert go. How each was checked:
**search** = only a web search's summary of the paper's record and abstract was read this
session, not the paper itself; **page** = a page was fetched and read through a summarizing
fetch tool. The PDFs of LRB and LHD were fetched but could not be turned into text here.
The rules marked "run" are in `lab/qkeep.py` as we understood them from these summaries and
from their standard descriptions; none was checked against its authors' code.

- **Belady's MIN** (search): "A study of replacement algorithms for a virtual-storage
  computer", IBM Systems Journal 5(2), 1966. The page whose next use is furthest in the
  future leaves; fewest misses possible, and it needs the future. Our bound. Run.
- **LRU-K** (search): O'Neil, O'Neil, Weikum, SIGMOD 1993, pages 297-306. Keeps the times of
  a page's last K uses; the one whose K-th last use is oldest leaves. Run with K = 2.
- **2Q** (search): Johnson and Shasha, VLDB 1994, pages 439-450. A FIFO of newcomers (A1in),
  the ghosts of those it dropped (A1out), an LRU of those used again (Am); constant time. Run.
- **LRFU** (search): Lee, Choi, Kim, Noh, Min, Cho, Kim, IEEE Transactions on Computers
  50(12), 2001 (SIGMETRICS 1999). Each use counts 1 and fades; one weight spans LRU to LFU.
  It is what `tiers.rs`'s `Recent` computes and what llama.cpp's expert cache came to
  (above). Run ("uses fading").
- **LFU with dynamic aging** (search; a patent's and a mailing list's description, not the
  paper): Arlitt, Cherkasova, Dilley, Friedrich, Jin, "Evaluating content management
  techniques for Web proxy caches", 1999/2000. A use's key is its count plus the key of the
  last one evicted, so old counts age without a parameter. Run.
- **LIRS** (search): Jiang and Zhang, SIGMETRICS 2002. Ranks by the gap between a block's
  last two uses; blocks with short gaps (LIR) hold most of the cache, the others a small
  part; two stacks, LRU's cost. Run.
- **ARC** (search, abstract): Megiddo and Modha, FAST 2003. Two LRU lists (used once, used
  again) and their ghosts, whose hits move the split; no parameter. Run.
- **TinyLFU, W-TinyLFU** (search): Einziger, Friedman, Manes, ACM Transactions on Storage
  13(4), 2017, arXiv 1512.00727. An admission test: a newcomer enters only if a compact
  frequency sketch says it is used more than the victim. Not run as such: with 24,576
  experts every count can be kept exactly, and a rule that scores a newly read expert like
  any other makes the same test.
- **Hawkeye** (search): Jain and Lin, ISCA 2016. Replays Belady on past accesses and trains
  a predictor, by the instruction that loaded a line, on what Belady would have kept. Its
  authors: "past behavior does not always model future behavior". Not run: there is no
  such key here beyond the expert itself.
- **LHD** (page, abstract only): Beckmann, Chen, Cidon, NSDI 2018. Ranks by expected hits
  per space and time held, estimated from the objects' ages; "8X less" space than LRU for
  the same hit rate on its traces. Not run; the learned rule below is of that family.
- **LeCaR** (search): Vietri et al., HotStorage 2018. LRU and LFU each name a victim; one is
  drawn by weights, and a miss on what a policy evicted lowers its weight (regret). Run,
  with a seeded generator so that it repeats.
- **LRB, learning relaxed Belady** (page: the talk's slides through the fetch tool): Song,
  Berger, Li, Lloyd, NSDI 2020. Anything needed again only beyond the "Belady boundary" is
  a good victim, so a model need only predict that: gradient-boosted trees on the gaps
  between an object's last uses and on exponentially decayed counters, 64 candidates sampled
  an eviction. Its slides put the state of the art 20 to 40% above Belady on CDN traces and
  LRB about 20% under the production baseline. Run in small: logistic regression on the
  same kinds of numbers, every expert scored (`lab/qkeep.py learned`).
- **S3-FIFO** (page: the project's own page): Yang, Zhang, Qiu, Yue, Rashmi, SOSP 2023. A
  small FIFO (10%) that newcomers must survive, a main FIFO with second chances, ghosts of
  what the small one dropped; "quick demotion" of objects used once. Run.
- **Caching with predictions** (search): Lykouris and Vassilvitskii, ICML 2018 / JACM 2021.
  A marking algorithm that follows a predictor of next arrivals and stays within a bound of
  the optimum however wrong the predictor is. Theory; not run.
- **In expert caches** (recorded above, and one search): SSD-LLaMA evicts "by frequency and
  recency"; llama.cpp went from LRU to segmented LRU to an LRFU-like rule; SMoE evicts by
  average activation score; CECAR predicts each expert's reuse distance with a model;
  HOBBIT combines LRU, LFU and a precision-aware order (search snippet). SpecMD's
  Least-Stale (page) evicts the experts of earlier forward passes before those of the
  current one, each in the order of their layers: made for caches of 1 to 5% of the experts
  that follow prefetching; with 46% of the experts in memory it is LRU. SpecMD reports no
  bound of the Belady kind.
- For us: nothing in `results/qwen-keep.md` is new. The rule it recommends is LRFU's count
  weighed against the time unused, a form that a learned relaxation of Belady in LRB's
  manner pointed to, its two numbers chosen by replay on tuning texts. Here it reads 14%
  less than LRU on held-out routing where the bound reads 55% less; that the best of these
  rules stay far above the bound matches what LRB's and Hawkeye's authors say of their own
  traces.

## Which experts the fast tier holds when accesses are of two kinds (2026-11-26)

For `results/qwen-hot.md`: VRAM's experts when the model reads a prompt piece in a batch and
then writes text of another kind a token at a time. The question in the literature's words:
a cache whose accesses come in classes that differ in what a miss costs and in how well
they predict the accesses that matter. Checked as in the section above (**search** = a web
search's summary of the paper's record and abstract, not the paper).

- **CLIC, client-informed caching** (search): Liu, Aboulnaga, Salem, Li, FAST 2009, pages
  297-310. A storage client attaches a set of hints to each request; the server does not
  hard-code what a hint means but learns from the requests it sees which hint sets mark
  pages worth caching, and gives those priority. Ours is the two-class case with the
  class known in advance (a pick made while reading, a pick made while writing), and the
  weight of a class chosen by replay instead of learned online.
- **HeMem** (search; its counters as two later papers describe them, arXiv 2504.18714 and
  2508.04417, not the SOSP paper): Raybuck, Stamler, Zhang, Erez, Peter, SOSP 2021. Tiered
  memory that keeps a read count and a write count per page with a hot threshold for each,
  and "cools" by halving all counts when one reaches a limit. Two counts per object by kind
  of access, and fading by halving: the form of the rule "by kind" replayed here (counts
  kept apart for the model's thinking, its answers and its calls). The later papers say
  what we found too: no one set of thresholds serves every workload.
- **GreedyDual-Size** (search): Cao and Irani, "Cost-aware WWW proxy caching algorithms",
  USITS 1997. An object's value is what a miss on it costs divided by its size, restored at
  each use; with the cost set to 1 it optimizes hits, with the latency it optimizes time.
  The reason a written pick outweighs a read one here is this one: a miss while writing
  costs a token 39 us of the CPU, a miss while reading is shared by a batch's positions.
- **Placing by popularity measured beforehand** is taken (above): Fiddler puts the experts
  a calibration set uses most on the GPU; MoE-Infinity keeps per-request activation traces
  and matches a new request to them. A warm-up file recorded from what the model writes in
  sessions is Fiddler's profile taken on the right text.
- For us: nothing in `results/qwen-hot.md` is new as an idea. What it adds is the
  measurement that, for this model in agentic sessions, the text a model writes and the
  text it reads use different experts (and its thinking others than its code), and that
  what serves the written text is less the class weights than how many experts may change
  tier per written token: 8 for 2 gains more than any rule tried at equal moves.

## Experts picked together: co-activation and affinity, for placement and for reading ahead (2026-11-26)

For the section "Co-activation" of `results/qwen-hot.md`: whether a table of which experts
are picked together lets VRAM hold more of what a reply picks. **Abstract** = the arXiv
record, read through a summarizing fetch tool, its quotes as that tool gave them; **page** =
the paper's HTML read the same way; **search** = a web search's summary only. No paper was
read in full, and no quote was checked against raw text.

Where it is published, the statistic serves another purpose than ours: which experts share
a GPU, so that fewer tokens cross between GPUs.

- **ExFlow** (abstract): arXiv 2401.08383, Yao, Anthony, Shafi, Subramoni, Panda, January
  2024. "Inter-layer expert affinity": the conditional probability of a token's routing from
  one layer to the next, which pretrained models show without being trained for it. An
  integer program places experts on GPUs by it: "we can reduce up to 67% cross-GPU routing
  latency", "up to 2.2x improvement in inference throughput", 8 to 64 experts, no change of
  the output. https://arxiv.org/abs/2401.08383
- **GRACE-MoE** (abstract): arXiv 2509.25041, Han and others. "expert grouping to reduce
  communication", replication of the most used experts and a routing that prefers the near
  replica; "up to 4.66x speedup over existing systems" on several nodes.
  https://arxiv.org/abs/2509.25041
- **CAP** (abstract): arXiv 2607.05116, Shi, Sun, Du, Chen, Lu, July 2026. "Co-activation
  driven expert placement, which groups frequently co-activated experts to reduce
  inter-device and inter-node communication"; "1.23x - 1.86 x throughput improvement over
  DeepSeek EPLB and sequential placement in vLLM". https://arxiv.org/abs/2607.05116
- **Task-aware grouping** (abstract): arXiv 2606.01007, Xu, Liu, Ding, Zhao, Jiang, Li, May
  2026. "expert co-activation is strongly task-conditioned": pairs tied in one family of
  tasks are not in another, so one graph over all traces blurs them; the graph is reweighted
  by task family; "reduces the average communication cost by 31.39% over the baseline".
  That is what the replay here shows of a table counted on coding sessions: the session of
  yardstick questions loses with it. https://arxiv.org/abs/2606.01007
- Activation-pattern scheduling and activation-aware batching (arXiv 2503.04398, 2604.23150):
  **search** listing only.

For a memory-limited machine, what is published predicts from the hidden state, within a
token, and across tokens from each expert's own history:

- **ProMoE** (page, v1): arXiv 2410.22134, Song, Zhong, Chen, Chen. "modern decoder-only MoE
  models exhibit a more uniform access pattern", which will "significantly limit the
  improvement that can be brought by finding better cache policies"; "expert selection
  occurs independently for each token". Its predictor is trained: a two-layer network a
  layer, from the gate's input k layers before. Its untrained baselines on the model it
  calls DS-2: prediction by skipping k layers is right 90.5% of the time at k = 1 and 54.5%
  at k = 8, prediction from the token's id 54%. "average speedup of 2.20x (up to 3.21x)"
  reading and 2.07x writing over caches that load on a miss.
  https://arxiv.org/abs/2410.22134
- **Fate** (search): arXiv 2502.12224, Fang, Hong and others. The gate inputs of adjacent
  layers predict the next layer's experts: "a prefetch accuracy of 97.15%", a cache that
  favours shallow layers, "up to 4.1x" writing speed over loading on demand.
- **LayerScope / PreScope** (abstract): arXiv 2509.23638. A "Learnable Layer-Aware Predictor"
  and a schedule of prefetches across layers; "141% higher throughput".
- **MoE-Beyond** (page): arXiv 2508.17137. A small transformer trained on 66 million
  activation traces predicts a layer's experts from token embeddings and the layer's number,
  "only one layer ahead"; "a hit rate of over 70%, compared to just 17% for MoE-Infinity"
  with 10% of the experts in the cache. The page describes no limit on how many experts a
  token may load.
- **DALI** (page): arXiv 2602.03495, Zhu and others, February 2026, an RTX 3090 with 256 GB
  of RAM. Across tokens it uses each expert's own load: a heatmap of adjacent tokens with a
  "pronounced diagonal pattern"; every window of tokens the highest scoring experts on the
  CPU trade places with the lowest scoring on the GPU, a fixed number a window. That is the
  engine's step, with a count per window where ours fades. No statistic between two
  experts. Its prefetch (the next layer's gate on a shifted hidden state) adds about 9%,
  its cache rule about 38%. https://arxiv.org/abs/2602.03495
- **BuddyMoE** and **MoE-Infinity** (above): co-activation chooses the pairs that may stand
  in for one another; request-level activation matrices are matched to earlier requests.
- "In-depth Analysis on Caching and Pre-fetching in Mixture of Experts Offloading"
  (abstract): arXiv 2511.05814. LFU gives "strong improvements from LRU"; speculative
  prefetching shows "huge potential"; no numbers in the abstract.

The table itself is thirty years old in storage systems:

- **Griffioen and Appleton**, "Reducing File System Latency using a Predictive Approach",
  USENIX Summer 1994 (abstract; the graph as a later survey describes it, **search**): a
  probability graph of which file is opened within a window after which, used to prefetch;
  by trace-driven simulation "prefetching can reduce cache size by up to 50%". The table
  replayed here is that graph with experts for files: how much more often b is picked in
  the window after a.
- **C-Miner** (page): "C-Miner: Mining Block Correlations in Storage Systems", FAST 2004.
  Block correlations mined as frequent sequences within a gap; a rule a -> b with enough
  confidence prefetches b into a cache of its own; I/O response time 12 to 25% below no
  prefetching, by simulation; "disk layout does not provide significant benefits".
  https://www.usenix.org/legacy/events/fast04/tech/full_papers/li/li_html/paper.html

- For us: nothing in the co-activation section is new as an idea. Affinity between experts
  is used where being apart costs every token (GPUs of a cluster); for a small fast tier
  the literature predicts within a token from the hidden state and calls the access pattern
  across tokens flat. **Not found:** a measurement of what a pair table adds to an expert's
  own counts when the number of experts that may change tier a token is bounded. That is
  what the section measures: under 8 moves a token, 0.3 points of VRAM's share on a
  real session, where knowing the next 128 tokens would give 10.

## Ending a reply's thinking at a budget (2026-11-26)

For the server's cap on how long a Qwen3.8-Flash-Next reply thinks (`engine/src/server.rs`). **Read** = the
page itself was fetched; **search** = a web search's summary only.

- **Qwen3's thinking budget** (read: the Qwen3 Technical Report, arXiv 2505.09388, sections 4.3 and 4.7; the
  Qwen documentation's quickstart, qwen.readthedocs.io, "Thinking Budget"). "When the length of the model's
  thinking reaches a user-defined threshold, we manually halt the thinking process" and insert "Considering the
  limited time by the user, I have to give the solution based on the thinking directly now." and `</think>`; the
  model then writes its answer from the thinking so far. "This ability is not explicitly trained but emerges
  naturally as a result of applying Thinking Mode Fusion." Figure 2: Qwen3-235B-A22B's scores rise smoothly with
  the budget on four benchmarks. The quickstart's recipe: generate up to the budget; if `<|im_end|>` came, done;
  if `</think>` did not, append the tokens of `"\n\nConsidering the limited time by the user, I have to give the
  solution based on the thinking directly now.\n</think>\n\n"` and generate the rest of `max_new_tokens`. It
  says the feature is only in Alibaba Cloud Model Studio's API, not in open-source frameworks, sets a budget of
  16 for show, advises above 1,024 in practice, and the hard switch for no thinking. So what was remembered holds:
  a closing sentence and `</think>`, then the model's answer.
- **Model Studio's `thinking_budget`** (read: Alibaba Cloud, "Deep thinking", "Limit Thinking Length"): "the
  maximum number of tokens for the reasoning process"; "Once the limit is reached, the model immediately starts
  generating the response." The page does not say what is inserted, nor the defaults (left to the API
  reference); two named models do not take it.
- **Anthropic's `thinking.budget_tokens`** (read: platform.claude.com, "Extended thinking"): at least 1,024 and
  less than `max_tokens` (thinking counts toward it); "a target rather than a strict cap ... Claude might stop
  reasoning well before the budget is exhausted; `max_tokens` remains the hard ceiling". Deprecated on the 4.6
  models and refused from 4.7 on, for adaptive thinking with `output_config.effort`. That is what Claude Code
  sends us: thinking adaptive and an effort, never a budget (`results/client.md`).
- **Gemini's `thinkingBudget`** (read: Vertex AI, "Thinking"): "a soft limit"; 1 to 24,576 tokens on 2.5 Flash,
  128 to 32,768 on 2.5 Pro, 512 to 24,576 on Flash-Lite; unset, dynamic "up to 8,192"; -1 dynamic; 0 off
  (not on Pro); "the actual number of thinking tokens generated might vary slightly". Deprecated from Gemini 3
  for discrete `thinking_level`s.
- **llama.cpp** (read: `tools/server/README.md` on master; `common/reasoning-budget.cpp` in a mirror of the
  source): `--reasoning-budget N` (-1 unrestricted, the default; 0 an immediate end) and
  `--reasoning-budget-message MESSAGE`, "message injected before the end-of-thinking tag when reasoning budget
  is exhausted (default: none)"; for the whole server, no per-request field in the README. A sampler stage
  counts the tokens sampled after the start tag; at the budget it waits for whole UTF-8, then forces a list of
  tokens one a step by setting every other logit to minus infinity (states IDLE, COUNTING, WAITING_UTF8,
  FORCING, DONE). Not checked: whether our b12675 has the message flag.
- **vLLM** (read: docs, "Reasoning Outputs", "Thinking Budget Control"): per request `thinking_token_budget`
  (chat completions and the Responses API); counted from `reasoning_start_str`, and at the budget "vLLM forces
  the model to produce `reasoning_end_str`", which "can include a transition phrase before the reasoning end
  token"; the two strings in `--reasoning-config`, else from the reasoning parser. (search: a forum thread says
  0.18.0 took the field through `extra_args` and ignored it.)
- **TensorRT-LLM** (search): a `ThinkingBudgetLogitsProcessor` that forces the end-of-reasoning sequence, and
  tracks how far into it it is so as not to write `</think>` twice when its scheduler runs a step behind.

For us: nothing new. Writing the end tag at a budget as if sampled, with or without a sentence before it, is
llama.cpp's and vLLM's way and Qwen's own recipe. What is ours to choose: bare or with Qwen's sentence
(measured, `results/client.md`), the budget by effort from the logs of real sessions, and that the forced tokens go
through the server's one path for written tokens (the context, the head's drafts, the turn it remembers, the
log's counts), as llama.cpp's sampler stage does inside sampling and unlike Qwen's recipe of a second call.

## Sampling for code: what the model cards say (2026-11-26)

For the sampling of `engine serve` where a request names none, which is every request of Claude Code. All
**read**: the model cards on Hugging Face, fetched as pages that day.

- **Qwen3.8-Flash-Next** (https://huggingface.co/Qwen/Qwen3.8-Flash-Next, "API Usage" and "Best Practices"):
  "Thinking Mode: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`,
  `repetition_penalty=1.0`"; "Instruct (or non-thinking) mode: `temperature=0.7`, `top_p=0.80`, `top_k=20`,
  `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`"; "For supported frameworks, you can adjust
  the `presence_penalty` parameter between 0 and 2 to reduce endless repetition." No setting for coding of its
  own. Its agentic coding numbers were taken at the thinking setting: SWE-bench Pro "with the Claude Code
  harness, temp=1.0, top_p=0.95, 256K context window"; DeepSWE 1.1 with the Claude Code and mini-SWE-agent
  harnesses and SWE-bench Multilingual with mini-SWE-agent, both "temp=1.0, top_p=0.95".
- **Qwen3.8-27B** (https://huggingface.co/Qwen/Qwen3.8-27B): the same two settings, no third.
- **Qwen3.6-27B** (https://huggingface.co/Qwen/Qwen3.6-27B, "Best Practices"): three, among them "Thinking
  mode for precise coding tasks (e.g., WebDev): temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
  presence_penalty=0.0, repetition_penalty=1.0". The coding setting is the previous generation's.
- The model file holds the card's thinking setting (`general.sampling.temp` 1, `top_p` 0.95, `top_k` 20), and
  `engine serve` takes it where a request names none (`server.rs`, `sampling`).

For us: nothing to adopt; the server already samples as the card says for thinking mode, and the 0.6 of
Qwen3.6 was measured here against it (`results/client.md`, "The model's calls that write and change files")
without a difference. The server has no presence penalty, which the card sets to 0 in thinking mode.

## Rounding a tensor against what its input is (2026-11-26)

For the 4-bit copies behind `KEYHOLE_IQ4` (`results/qwen-lossy.md`, "Closer to exact"). All **read** that
day: the paper's full text, llama.cpp's README, the pull request it names and its quantizer's source.

- **GPTQ**, arXiv 2210.17323, Frantar, Ashkboos, Hoefler, Alistarh (full text,
  https://ar5iv.labs.arxiv.org/html/2210.17323). A layer's weights are rounded to minimize the squared
  error of the layer's output on calibration inputs, whose Hessian is "2X_F X_F^T". Columns are rounded
  in a fixed order, "one weight at a time while always updating all not-yet-quantized weights, in order
  to compensate for the error"; the updates come from a Cholesky factor of the inverse Hessian, computed
  once; dampening: "we always choose 1% of the average diagonal value"; "we apply the algorithm to B=128
  columns at a time"; calibration: "128 random 2048 token segments from the C4 dataset". "GPTQ is
  compatible with essentially any choice of quantization grid" and "is easily combined with standard
  grouping".
- **llama.cpp's importance matrix** (`tools/imatrix/README.md`: "Compute an importance matrix for a model
  and given text dataset. Can be used during quantization to enhance the quality of the quantized
  models"; pull request 4861, "Importance Matrix calculation", Kawrakow,
  https://github.com/ggml-org/llama.cpp/pull/4861). The same objective for a row, "we want to minimize,
  e.g., `F = [Sum_j (q_j - w_j) a_j]^2`", kept to its diagonal: "we can greatly simplify things by
  computing just the diagonal elements `<a_i^2>`", used "as importances (weights) in a weighted RMSE
  minimization when quantizing the tensor". The off-diagonal is dropped on the argument that
  activations take both signs, so that it is small "unless there is some really strong correlation
  between activation i and activation j".
- **AWQ** (above, abstract only): per-channel scaling from activation statistics, no reconstruction. It
  rescales a tensor's columns against the layer before it, which a copy of one tensor in a fixed block
  format cannot do; not tried.
- **More bits for some layers: llama.cpp's mixed presets** (`src/llama-quant.cpp`, read on master that
  day): `use_more_bits` is "return i_layer < n_layers / 8 || i_layer >= 7 * n_layers / 8 || (i_layer -
  n_layers / 8) % 3 == 2;", and for Q4_K_M the `attn_v` and `ffn_down` tensors of those layers are made
  Q6_K. A rule by a layer's place, the same for every model: the first eighth, the last eighth, every
  third between.
- For us: nothing here is new. `lab/qwen4_finer.py pilot` is GPTQ on the file's IQ4_NL grid, with the
  block of 32 as its group and llama.cpp's search for a block's scale under GPTQ's costs. What differs
  is forced by the data, 900 positions where GPTQ has 262,144: the second moments' off-diagonal is
  scaled down by a factor judged on held-out text, where GPTQ adds 1% to the diagonal. On this model
  the argument for the diagonal alone does not hold (the input's mean is a fifth to a third of its
  energy), and still GPTQ gained only a fifth on text it was not fitted on, the diagonal a tenth: no
  copy was made with either. What brought `KEYHOLE_IQ4`'s copies under never waiting's own distance
  was a plan by layer, chosen by measuring: `attn_qkv_gate` stays in Q8_0 in layers 0 to 18. The
  first layers are dear as llama.cpp's rule has it; the last eighth is not, for this tensor.

## A server on 127.0.0.1 that a web page must not reach (2026-11-27)

For `engine serve`'s check of a request's `Host` and `Origin` (`server.rs`, `foreign`). Both **read** that
day as pages; the second to four fifths, its end as a summary only.

- **DNS rebinding against a local model server**: NCC Group, "Technical Advisory – Ollama DNS Rebinding
  Attack (CVE-2024-28224)", 8 April 2024
  (https://www.nccgroup.com/research/technical-advisory-ollama-dns-rebinding-attack-cve-2024-28224/). The
  attack "grants attackers full access to the Ollama API remotely, even if the vulnerable system is not
  configured to expose its API publicly"; versions before v0.1.29. Its recommendation: "validating the
  `Host` HTTP header on the server-side to only allow a set of authorized values", which for a service on
  the loopback interface are `localhost` and the loopback's numeric addresses; "if the host header contains
  anything else, then the request should be denied". The advisory does not say what Ollama's fix checks.
- **Requests a page sends to localhost without asking first**: Kevin Stubbings, "Localhost dangers: CORS and
  DNS rebinding", the GitHub Blog, 3 April 2025
  (https://github.blog/security/application-security/localhost-dangers-cors-and-dns-rebinding/). "Some
  requests are considered simple requests and do not need a CORS header in order to be sent cross-site":
  GET, POST and HEAD with the content types `application/x-www-form-urlencoded`, `multipart/form-data` and
  `text/plain`. Against rebinding: authentication, or to "check that the host header matches an approved
  host name or a local name".

For us: nothing new. The check of `Host` is the advisory's. The server parses a body as JSON whatever its
content type, so a page's `text/plain` POST would have been answered: it could not read the reply, but it
took the model and the kept context from the program using them. Refusing every request that has an
`Origin` is stricter than the allow-list of origins those pages discuss for servers that web pages are
meant to call: this server answers programs, and has no page of its own to allow. That a browser adds
`Origin` to every request to another site that is not a GET or a HEAD is the Fetch standard's rule as
remembered, not read that day; the refusal of a page's POST rests on it, the refusal under rebinding does
not.

## Taking stale parts out of a conversation's history, on the server (2026-11-27)

For `engine serve --shed` (`server.rs`, "Stale parts of a conversation's history leave"; `results/client.md`).
All **read** that day as pages, through a tool that gives a page's text to a small model and returns its
answers: the quoted words are the pages' as it gave them, and each of the two long pages was read to its
first 100,000 characters (context editing's last 2,146 and prompt caching's last 55,417 were not).

- **Anthropic's context editing** (platform.claude.com, "Context editing"; beta header
  `context-management-2025-06-27`). A request's `context_management.edits` names strategies the API applies
  "server-side before the prompt reaches Claude. Your client application maintains the full, unmodified
  conversation history." Two clear by rule:
  - `clear_tool_uses_20250919` clears "the oldest tool results in chronological order" once a `trigger` is
    passed (default 100,000 input tokens; or a number of tool uses), keeping the last `keep` tool uses
    (default 3): "The API replaces each cleared result with placeholder text indicating to Claude that it was
    removed" (the text is not given). The calls' parameters stay unless `clear_tool_inputs` is true;
    `exclude_tools` names tools never cleared; `clear_at_least` is the fewest tokens a clearing must free,
    else it is not applied.
  - `clear_thinking_20251015` takes `keep`: `{type: "thinking_turns", value: N}` or `"all"`. With the
    strategy and no `keep`, one turn is kept; without the strategy the newer models keep all prior thinking
    and the earlier ones the turn in progress only. Keeping all thinking "maximizes cache hits".
  - What it says of the cache: clearing tool results "invalidates cached prompt prefixes when content is
    cleared. To account for this, clear enough tokens to make the cache invalidation worthwhile. Use the
    `clear_at_least` parameter"; thinking cleared, "the cache is invalidated at the point where clearing
    occurs".
  - What the reply says: `context_management.applied_edits`, one entry a strategy with `cleared_tool_uses` or
    `cleared_thinking_turns` and `cleared_input_tokens` (streamed: in the final `message_delta`). A count
    (`count_tokens`) takes the same field and returns `input_tokens` after clearing and
    `context_management.original_input_tokens` before.
- **Anthropic's compaction** (platform.claude.com, "Compaction overview"): "replaces the older turns of a
  conversation with a summary that Claude writes on the server", on demand or at a token threshold, with pages
  on keeping the recent turns word for word. The other way to make room: what both of this project's clients
  do by themselves (`results/client.md`), and what shedding puts off.
- **Anthropic's prompt caching** (platform.claude.com, "Prompt caching"). `cache_control: {"type":
  "ephemeral"}` on a block (or once at the top of a request) is a breakpoint: "writes exactly one cache
  entry: a hash of the prefix ending at that block", the prefix being "`tools`, `system`, and `messages` (in
  that order)"; up to 4; "Cache hits require 100 percent identical prompt segments"; a lifetime of 5 minutes,
  refreshed by use, or an hour; a lookback of "at most 20 positions for each breakpoint". Usage reports
  `cache_read_input_tokens`, `cache_creation_input_tokens` and `input_tokens` ("tokens after the last cache
  breakpoint"), whose sum is the prompt.
- **llama.cpp's server** (`tools/server/README.md` on master). `cache_prompt`: "Re-use KV cache from a
  previous request if possible. This way the common prefix does not have to be re-processed, only the suffix
  that differs between the requests." When a context is full it can drop from the front (`--context-shift`,
  "whether to use context shift on infinite text generation (default: disabled)"; `n_keep`, "the number of
  tokens from the prompt to retain when the context size is exceeded and tokens need to be discarded"), and
  reuse what follows a removed part (`--cache-reuse N`, "min chunk size to attempt reusing from the cache via
  KV shifting"). `--ctx-checkpoints N`: "max number of context checkpoints to create per slot (default: 32)",
  with `--checkpoint-min-step N`, "minimum spacing between context checkpoints in tokens (default: 8192)".
- **The models' own chat templates** (in the model files; `engine/src/qwen.rs`; gpt-oss's was read by `harmony.rs`, removed with that model): gpt-oss's
  template shows a step's reasoning only until an answer follows it; Qwen3.8-Flash-Next's shows every turn's
  reasoning unless `preserve_thinking` is turned off. Dropping old reasoning from the prompt is the templates'
  own idea; what is new to a template is doing it late and in strides.

For us: nothing new in kind. Shedding is Anthropic's two clearing strategies done by one rule on a local
server: old steps lose their thinking, their long results and (as `clear_tool_inputs` does) their long
arguments, from a token trigger on, with the last steps kept, a placeholder where something went, the client's
history untouched, the reply and the count saying what was cleared. What differs here:

- **Who asks.** There the client names the strategies in every request. Here it is a flag of the server
  (`--shed MARK --shed-whole K`): neither client asks for clearing (Claude Code sends only
  `clear_thinking_20251015` with `keep: "all"`; the chat window sends no such field), and only the server sees
  both and knows where its checkpoints are.
- **What is left of a step.** A cleared result there is a placeholder whole; here a long result keeps its
  first and last lines around the placeholder, a call keeps its name and every short argument, and the
  placeholder counts the characters gone and says where the text now is (no system text explains the lines
  here; there the API's own placeholder is known to its model).
- **The cache.** Their concern and ours are the same: clearing changes the prompt where it clears, and
  everything after is paid for again. Their answer is `clear_at_least`; ours is that the short form of a step
  is made of that step alone (the cleared part's start stays the same tokens), that a shed waits until the
  prompt holds the mark and a quarter of the mark more than the last shed left, that the steps it keeps whole
  are bounded by what their short form would leave out and not only counted (`--shed-whole-tokens`; their
  `keep` counts tool uses or thinking turns), since those steps are paid for again too, and a checkpoint of the
  recurrent layers' state kept at the edge, which is what a cache breakpoint is there: a place the server
  promises it can resume from. llama.cpp keeps up to 32 checkpoints a slot at a minimum spacing; this engine
  keeps eight, close near the context's end, and now lets the server name one.
- **The fields of a request stay ignored**, with reasons (`engine/src/server/messages.rs`). `cache_control`
  marks where a client wants a breakpoint; this server keeps the longest start a prompt shares with its
  context without being told, a checkpoint stands where every prompt ended (where Claude Code puts its last
  mark), and `cache_read_input_tokens` already says what was kept. `context_management` with `keep: "all"`
  asks that no thinking be cleared, for the cache's sake by the documentation's own reason; without the
  flag the server clears nothing, which is what it asks. With the flag, the two conflict, and the flag wins:
  the field is what Claude Code sends to every server and says nothing of this one's context, the flag is the
  choice of whoever runs this server, thinking is 30 to 35% of what filled two real contexts, and the cache
  the field protects is kept as far as the edge and its cost said in the reply (`usage.keyhole_shed`). A
  request's own `trigger` and `keep` could be mapped onto the mark and the steps left whole; no client of
  ours sends them, so it is not built.
- **The reply's member is our own**, `usage.keyhole_shed` {steps, from, to}, not
  `context_management.applied_edits`: a client that knows Anthropic's member expects its edit types, and ours
  is neither of them.

## What fewer bits and a lower temperature cost code and exact copying (2026-11-27)

For `results/qwen-code-by-mode.md`: whether a mode that changes the
output a little, or the sampling, makes a model write worse code or quote a file less exactly. All **read**
that day through a fetch tool that summarizes: the arXiv records, two papers' full text in HTML, one web
article. No quote below was checked against the raw text; where a page contradicts itself the entry says so.

- **A small distance from the exact model does not rank near-exact variants by quality.** Nikolić, Hadi
  Zadeh, Torres Sanchez, Moshovos, "Displacement Is Not Direction: Evaluating Fidelity Metrics for Quantized
  LLM Deployment", arXiv 2606.19558 (full text, https://arxiv.org/html/2606.19558). 28 GGUF quantizations of
  Qwen3.6-35B-A3B (a mixture of experts; 2.17 to 6.14 bits a weight) and 41 of Devstral-Small-2-24B against
  their BF16 files, on HumanEval, LiveCodeBench, IFEval, BFCL (tool calls), GSM8K and MMLU. Over all
  quantizations the mean KL from the reference follows the score (Spearman -0.72 and -0.86); among the
  near-exact ones (KL up to 0.064 on Qwen, 17 files; up to 0.027 on Devstral, 16) the correlation is +0.00 and
  -0.24, not significant. KL "measures displacement, not direction"; on code "many token-level-different
  programs can implement the same specification", and a prompt's KL separates a model's failed programs from
  its passed ones only weakly (ratios of 1.08 to 1.22). Their advice: "fidelity metrics should filter damaged
  candidates, not rank near-baseline ones."
- **Equal accuracy can hide changed answers.** Dutta, Krishnan, Kwatra, Ramjee, "Accuracy is Not All You
  Need", arXiv 2407.09141 (abstract, https://arxiv.org/abs/2407.09141; NeurIPS 2024 by the search's
  listing). Compressed models whose accuracy is the baseline's still give other answers ("flips": right to
  wrong and wrong to right), and do worse on a free-form benchmark; they propose KL and flips as distances.
- **Code at 4 bits.** Giagnorio, Mastropaolo, Afrin, Di Penta, Bavota, "Evaluating the Impact of
  Post-Training Quantization on Large Language Models for Code Generation", arXiv 2503.07103 (abstract):
  code models of up to 34B parameters quantized down to 2 bits; 4 bits is the practical limit, with no
  significant loss, and below it the calibration text matters. Mehboob, Shafique, Qadeer, Farooq, "Beyond
  Accuracy: How Quantization Affects Coding Agents", arXiv 2611.02368 (abstract): BF16 against 4-bit AWQ and
  GPTQ for Qwen2.5-Coder (7B, 14B, 32B) and Devstral-Small as coding agents on OJBench, three seeds: "no
  statistically significant accuracy loss", while how the tasks are solved changes (for the 7B model under
  AWQ, solves at the first try fall from 17 to 0 and solves after a loop rise from 10 to 25; compilation
  errors of the 32B rise slightly).
- **Long inputs are where 4 bits cost.** Mekala, Atmakuru, Song, Karpinska, Iyyer, "Does quantization affect
  models' performance on long-context tasks?", arXiv 2505.20276 (full text to 100,000 of 175,613 characters,
  https://ar5iv.labs.arxiv.org/html/2505.20276; EMNLP 2025 by the search's listing). Llama-3.1 (8B, 70B) and
  Qwen-2.5 (7B, 32B, 72B) in BF16, two 8-bit and three 4-bit formats, on retrieval at 8K, 64K and 128K
  tokens (Ruler, OneRuler), reasoning over a book and long outputs. 8 bits lose under 1% on average; 4 bits
  1.8% (AWQ), 2.7% (GPTQ) and 6.9% (BNB-nf4), and the loss grows with the input: "an average decrease of up
  to 23% across models at 128K tokens". Retrieval is hit most; which model and which format decide (Llama-3.1
  70B loses 59% on OneRuler under BNB-nf4, 66% by the paper's appendix, where Qwen-2.5 72B loses nothing).
  Neither copying a text exactly nor code is tested. Kurtić, Kurtz, Marques, Alistarh, "How well do quantized
  models handle long-context tasks?" (Red Hat Developer, 3 February 2024,
  https://developers.redhat.com/articles/2024/02/03/how-well-do-quantized-models-handle-long-context-tasks):
  Llama-3.1 8B and 70B on RULER at 4K to 128K; 8-bit and 4-bit weights keep over 99% of the accuracy up to
  64K, and 4-bit weights 85% and 88% of it at 128K, where the unquantized models score under 65 and the
  authors call the figure noisy.
- **An edit that must quote the file exactly fails for small differences, whatever the model.** Bui,
  "Building Effective AI Coding Agents for the Terminal: Scaffolding, Harness, Context Engineering, and
  Lessons Learned", arXiv 2603.05344 (full text, the part from 100,000 to 200,000 characters,
  https://arxiv.org/html/2603.05344, section 2.4.2): the model "frequently produces old_content that differs
  slightly from the actual file" (white space, indentation, escapes, code rewritten from memory), a strict
  exact-match tool then fails, and their tool goes through nine matchers from exact to fuzzy, each returning
  the text actually found in the file. No measurement by quantization.
- **Temperature and code** (a search's snippets only, no page read): the Codex paper (arXiv 2107.03374)
  found one sample best at temperature 0.2 and a hundred at 0.8; a study of ChatGPT's settings (arXiv
  2502.17450) that a higher temperature lowers the share of correct programs and that top-p matters more.
  The model cards' own settings are in "Sampling for code" above.
- **Not found**: a measurement of exact copying (an edit's quoted text) against quantization, against routing
  that stands in for missing experts, or against the precision of the attention's keys and values. The
  papers on routing toward resident experts ("Routing that prefers experts in fast memory", above) report
  task accuracy and perplexity.

For us: the record's method follows from the first two entries. The modes' distance from exact (KL 1.4e-2 to
2.7e-2 on 250 tokens, `docs/modes.md`) is inside the range where the first paper finds that KL says nothing
about quality, so the record counts outcomes (a quote that is in the file, checks that pass) and, where it
uses the predictions, asks only what a draw would do at a token. And the fourth entry is the reason its
result at a few thousand tokens is not offered for a full context: what fewer bits cost grew with the input
in the one study that looked.

## Strata: another engine for the same model (2026-11-27)

How it was checked:
- **source**: the repository's files at commit c234774038d1c9249cb33637d27b895d47b39786 (2026-11-25), read from a
  local copy. Nothing of it was built or run.
- **read**, through a fetch tool that summarizes: one outside page, the README of `github.com/signalnine/q27`, for
  where a corpus came from.

Strata (`github.com/Niko1221/Strata`) is under the MIT License, "Copyright (c) 2026 Niko1221 and the Strata
contributors". It runs Qwen3.8-Flash-Next and other mixtures of experts on one PC. It has:
- an engine in C++ with CUDA, HIP, SYCL and Metal back ends, linking parts of ggml for some CPU kernels by its credits;
- a Python server with OpenAI's chat completions and Responses APIs and Anthropic's Messages API;
- a terminal program;
- a desktop app with a coding agent of its own.

Its documents give each measured number with the machine it came from, and many of the machines are its users'.

**The same as here:**
- **The tiers' work.** The fixed weights, the KV cache and the most used experts are in VRAM. The experts the GPU
  lacks are computed by the CPU in place while the GPU works. The n-gram table is read from the SSD a few unbuffered
  rows a token (`docs/HOW_IT_WORKS.md`; here `docs/architecture.md`).
- **A VRAM expert cache that follows the conversation.** Every four verify rounds, up to 96 swaps by decayed counts
  (`--adapt-every`, `--adapt-swaps`, `--adapt-decay`; `engine/src/program/generate.cpp`). Here: moves by written
  tokens and a prompt's trades.
- **Checkpoints** of the recurrent layers' state, about 118 MB each, in RAM, at the start of each reply and at
  intervals (`docs/DETAILS.md`, "Conversation cache"). An opt-in rule, `--prompt-cache-spread`, drops the checkpoint
  whose removal leaves the smallest gap, which is this engine's rule.
- **A KV cache that takes VRAM only as the context fills**, with experts holding the rest: `--kv-grow`, opt-in there,
  the default here.
- **The model's own drafting head**, its drafts checked by the model in one pass.
- **A thinking budget** closed by the server.
- **Claude Code's billing header** kept out of the prompt's start.
- **A server on 127.0.0.1** that checks `Host` and refuses pages of other sites.

**What differs:**
- **Every expert in RAM.**
  - Strata copies all of a model's experts into RAM and treats VRAM as a cache of them. It recommends 2- and 3-bit
    packs (ISTA-DASLab's GSQ-RCO files, 34 to 50 GB of experts) and RAM of the experts plus about 10 GB.
  - With less RAM it maps the files, or keeps the hottest experts in a RAM budget and reads the rest from the SSD
    (`docs/DETAILS.md`, "Low-RAM modes").
  - This engine keeps different experts in each tier, so that a 4-bit file of 102 GB runs with 24 GB of RAM.
- **Distance from the model.**
  - Strata measures its packs against the Q8_0 file on its own engine: teacher-forced, 5 x 1,000 tokens, KL over
    Q8_0's 64 most likely tokens (`docs/QUANTS.md`).
  - By that measure: Q2_0 is the same top token at 80.6% of positions, KL 0.315; IQ3_S 87.7%, 0.144; Unsloth's
    UD-Q4_K_XL 93.1%, 0.056.
  - Here the reference is a 32-bit implementation of the model on the file's own weights. A lossy mode is measured
    against exact on 249 positions of one code text and one prose text (`docs/modes.md`).
  - **The two kinds of number are not comparable.**
- **Reproducibility.**
  - Strata's default output depends on drafting and on what is cached: "the same prompt at temperature 0 can end in a
    different, equally good answer when drafting, cache state or a resumed conversation differ" (`docs/DETAILS.md`,
    "Reproducible output"). Switches make it repeat.
  - Here a batch gives a step's numbers to the bit, and the head does not change the text.
- **The GPU also computes misses.**
  - Strata copies a share of the experts the GPU lacks over PCIe and computes them there (`--pcie-frac`), the share
    set from the link and the CPU's measured speed.
  - Here it was priced first (`results/qwen-kernels.md`, "RAM that the GPU can read by itself"); since 2026-12-08 a long
    read's scratch takes RAM's most picked experts while the CPU's predicted time for the rest is longer than the
    GPU's (`results/qwen-read.md`, "A long read deep in a context").
  - Strata's own measurements show the share paying most where the CPU is weak, and on Windows least: there, moving
    missed experts to the CPU paid more (`docs/AMD_HIP.md`, the table of the share refined from the CPU's speed).
- **Long prompts read in chunks of 8,192 and more.**
  - The experts are streamed to the GPU through a ring that borrows expert slots for the read and refills them after
    (`docs/PREFILL_HEAD_ALIAS.md`; `docs/DETAILS.md`).
  - Strata keeps bare 8,192 on NVIDIA cards of 16 GB, where larger chunks lend 3.5 GB and more of hot expert slots,
    keep those slots' experts in host RAM too, and cost decode 12 to 18% (`engine/include/strata/core/nv_chunk.hpp`).
  - Here pieces are 1,024 positions by default, because a batch's rows take VRAM's room for good
    (`results/qwen-read.md`, "The batch's size"). With `KEYHOLE_LEND` the rows of a larger batch hold experts in their
    part past 1,024 positions while no longer piece runs, and give it back for one (`results/qwen-read.md`, "The
    batch's rows lent to experts"): Strata's idea, built in this engine's own way.
- **A lighter drafting head.**
  - Strata packs the head's 512 experts in 2 bits and computes its output over a list of tokens only, 40,525 or more
    of 248,320 (`terminal/tools/mtp_pack.py`, `terminal/tools/draft_vocab.py`, `engine/src/core/mtp.cpp`). The head
    takes about 0.7 to 1 GiB of VRAM.
  - A token outside the list is never drafted. That costs speed in other scripts (Chinese 238 to 199 tok/s with a
    Latin list, `docs/DETAILS.md`, "Draft layer"), and not the output.
  - In its records the head drafts under sampling as well: 63 to 75% of drafts kept at temperature 1 with thinking,
    request by request (`docs/bench-results/2026-11-22-community-rx-9070-xt/standard/qwen38-flash-next-iq3_s/`).
  - Here the head is the 2.2 GB file as converted, 2.3 GB of VRAM with its cache and the copies of the recurrent state
    it takes back to (847 experts' room). Drawn as the server draws, the default mode loses with it (24.6 tok/s for 31.9
    in a scripted session), and its room is the smaller part of that: a pass's positions each pay the CPU's experts and
    the waits for reads, and a lighter head would give back some 5 ms of a 96 ms pass (`docs/qwen4-mtp.md`, section 14).
- **Tool calls.**
  - Strata's server reads a declared tool's call in shapes near the template's: JSON inside `<tool_call>`,
    `<parameter=NAME>` as the opener, `<function=NAME>` with no wrapper, two calls in one wrapper, an opener off by a
    token, the arguments as one JSON object.
  - It accepts a few spellings of a declared name (`mcp_x_y` for `mcp__x__y`, the last segment alone when only one
    tool has it).
  - It repairs some slips in array and object arguments.
  - It writes a reply again once, inside the request, when the reply ends in call markup that is no call (with a note
    to the model naming the declared tools).
  - Sources: `docs/DETAILS.md`, `tool_call_recovery` and `tool_markup_retry`; `terminal/serve/frontend.py`;
    `terminal/serve/server_parts/core.py`; the shapes in `terminal/serve/test_tool_corpus.py`.
  - Its rate, 98.3% of 1,462 turns of a coding agent read as intended against 92.9% without, is on another model's turns. The
    corpus is credited to `signalnine/q27`, whose README describes an engine for Qwen3.6-27B and Qwen3.8-27B.
  - A call of a tool the request did not declare comes back there as text by default. Here it is a call, so that
    Claude Code tells the model. Strata does the same when a request defers tools.
  - Here the reader (`engine/src/qwen.rs`, `Reader`) reads the template's form, a call without its `</function>` or
    `</tool_call>`, and a call in the thinking, as llama.cpp does. Since 2026-11-27 it also reads, from these shapes
    and with specimens of its own, the call as JSON in its wrapper, `<parameter=NAME>` as the opener, a call without
    its wrapper (in the thinking only when the turn ends after it), two calls in one wrapper, an opener off by a
    token or without its `>`, a value on its tag's line, the arguments as one object, damaged parameter openers, and
    a name off by its spelling: each for a declared tool only, and the template's form as before. A block that gives
    no call goes out as the text it was. The server's log counts each (`results/client.md`, "Calls the model writes
    in other shapes"). Not built: Claude's own dialect, the repairs of array and object arguments, a value that holds
    its own closer, and the retry.
- **Routing toward experts in VRAM** (`STRATA_ROUTE_PRIOR`, opt-in).
  - Faster on 12 GB cards. Off by default since its own check found the tasks of a coding agent weaker with it: 4.5 of 10 passed
    over 4 runs, against 5.6 over 7 runs without (`docs/DETAILS.md`).
  - Here the default mode stands in held experts for missing ones. It has not been measured on the long tasks of a coding agent
    (`docs/limits.md`).
- **A long session.**
  - Strata's server refuses a request longer than the context ("never cut silently") and does not shorten a history.
  - Its app counts a message before sending it and summarises on the client's side
    (`app/host/server/agent/README.md`).
  - Here the server can shed stale parts of a history (`results/client.md`, "Stale parts of a history leave the
    prompt").
- **Breadth.**
  - Strata runs on NVIDIA, AMD (Windows and Linux), Intel Arc and Apple, with API keys, network access, several
    requests at once, `stop`, `logprobs`, JSON output, and the Responses API.
  - This engine runs on one AMD card through Vulkan, one request at a time (`docs/limits.md`).

**Numbers on the same card.** One of Strata's community records is an RX 7900 GRE 16 GB, the card here, with a Ryzen 7
5700X3D and 64 GB of RAM on Linux (`docs/bench-results/2026-10-04-community-rx-7900-gre/README.md`):
- IQ2_XS wrote 64.5 to 65.3 tok/s after fresh prompts of 4,210 and 8,830 tokens (greedy, thinking off, 128 tokens,
  drafting on), and read those prompts at 1,146 to 1,155 tok/s.
- Here, on 32 GB with the 4-bit file, a short code reply is written at 42 to 44 tok/s (greedy, no drafting), and a
  prompt read at 109 to 155 tok/s (`docs/benchmarks.md`).

Both are the engines' own clocks. The packs, the RAM, the drafting and the operating system differ, so the pair shows
what each design does with its own memory, not which engine is faster at the same task.

For us: nothing here was taken from Strata's code. Its tool-call shapes are read by this engine's own reader (above);
its slots lent to a long read are built, behind a switch, in this engine's own way (above); its retry and its drafting
head over a list of tokens are ideas that fit this engine, named in `CREDITS.md`, and not built (the head priced
against this engine's measured pass: `docs/qwen4-mtp.md`, section 14). The oldest of its
conversation cache's checkpoints, at the end of the system prompt, which it keeps for good (`docs/DETAILS.md`,
"Conversation cache"), is built here too: the server's checkpoint where the system text and the tools end, one of the
engine's eight (`engine/src/server.rs`; `results/client.md`, "The start of every conversation is read once").

## Basalt: another engine for the same model (2026-12-05)

How it was checked:
- **read**, through a fetch tool: the model card of `huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt`, on 2026-12-05.
  Everything below is the card's claim. Nothing of the engine was built or run here, its code was not read, and no
  number of it was repeated.

Basalt is, as the card says, an inference engine for Qwen3.8-Flash-Next on Linux with any NVIDIA Blackwell GPU
(sm_120). It has an API compatible with OpenAI's and one compatible with Anthropic's. The card gives the engine the MIT
License and the model files their own terms.

**The machine.** The card says it was tested on an RTX 5090 at 400 W, with an RTX 5060 Ti at 180 W as a second GPU, "a
peer expert tier"; experts that fit no VRAM stay in system RAM.

**The files.** The card lists unsloth's UD quants from UD-IQ1_S to UD-Q6_K_XL, Q8_0, and NVIDIA's NVFP4. The NVFP4
packs (NVFP4-DQ6_K and NVFP4-DQ8) hold NVFP4 experts "bit for bit", the dense projections in Q6_K or Q8_0, and the
head and the embedding in Q8_0. The sizes the card gives, the whole file and its experts, in GiB:

| file | whole | experts |
|---|---|---|
| UD-IQ1_S | 65.6 | 31.1 |
| UD-IQ2_XS | 74.4 | 39.4 |
| UD-IQ3_XXS | 81.6 | 46.8 |
| UD-IQ4_XS | 90.9 | 56.2 |
| UD-Q4_K_XL | 106.7 | 71.7 |
| NVFP4-DQ6_K | 122.0 | 63.3 |
| UD-Q6_K_XL | 160.6 | 101.7 |
| Q8_0 | 178.3 | 119.5 |

**Its quality measure** (`basalt-bench --quality`, as the card names it): 100 wikitext-2 chunks of 512 tokens, scored
through its own decode path against llama.cpp's BF16 run of the original model, with an int8 KV cache, so the cache's
error is in the numbers. The mean KL against BF16, and how often the file's top token is BF16's:

| file | mean KL | same top token |
|---|---|---|
| Q8_0 | 0.0200 | 95.34% |
| UD-Q6_K_XL | 0.0209 | 95.22% |
| UD-Q4_K_XL | 0.0496 | 92.63% |
| NVFP4-DQ8 | 0.0561 | 92.25% |
| NVFP4-DQ6_K | 0.0624 | 91.65% |
| UD-IQ1_S | 0.2676 | 82.76% |

**Its settings.** The card's example configuration sets an int8 KV cache, and the engine ships an MTP drafter (the
model's own drafting head, `docs/qwen4-mtp.md`). The card does not say whether its output repeats at temperature 0.

**Its speeds.** "Best measured", one stream, in tok/s, for prose, structured text and chat:

| file | prose | structured | chat |
|---|---|---|---|
| UD-IQ1_S | 389 | 763 | 457 |
| UD-IQ3_XXS | 342 | 658 | 399 |
| UD-IQ4_XS | 300 | 608 | 363 |
| NVFP4-DQ6_K | 307 | 601 | 335 |
| Q8_0 | 112 | 166 | 101 |

**Not comparable.** Its quality numbers (against BF16, through its own decode path, int8 KV cache included) and this
engine's (against the 8-bit file, or the lab's 32-bit reference of the same file) answer different questions, so one
engine's KL is not the other's. The hardware differs: a Blackwell card with a second GPU, against one 16 GB AMD card
through Vulkan with 32 GB of RAM. The speeds show what each design does on its own machine, not which engine is faster
at the same task.

For us: nothing here was taken from Basalt; nothing of it was read but the card.

## Which model next: candidates for a third family (2026-11-28)

For the choice of the engine's next model family: is there an open-weight model that writes code clearly better than
Qwen3.8-Flash-Next at 15 tok/s or more in a session on the reference PC? `results/qwen-code-by-mode.md` found that the
modules this model fails, it fails by its own logic slips in every mode, the exact engine's included, so a better coder
has to be another model. How it was checked: all **read** on 2026-11-28 through a fetch tool that summarizes: model
cards, `config.json` files, a chat template and file listings on Hugging Face, two comparison pages and the list of open
models of Artificial Analysis (which runs every model itself), the WebDev page of LMArena (now arena.ai), the SWE-rebench
leaderboard. No quote was checked against the raw text, and nothing was downloaded or run. A makers' number set beside
another maker's is not like for like unless one page ran both; the speeds are estimates from the engine's measured rates,
not measurements.

**The bar.** Qwen3.8-Flash-Next (https://huggingface.co/Qwen/Qwen3.8-Flash-Next): 125B parameters, 6B activated, "plus
51B n-gram embedding and 4B MTP"; 48 layers of width 2,560; 512 experts of 640 hidden units, 10 routed and 1 shared a
token; 262,144 positions; license `qwen-community-1.0`; thinking on by default at `reasoning_effort` xhigh. Its card's
coding rows, at temperature 1.0, top-p 0.95 and a 256K context: SWE-bench Pro 62.5 (Claude Code harness), DeepSWE 1.1
58.7 (the better of Claude Code and mini-SWE-agent), SWE-bench Multilingual 81.0 (mini-SWE-agent), NL2Repo-Bench 48.1,
LiveCodeBench v6 91.9, Vision2Web 64.0 ("visual web development"), Toolathlon Verified 73.5. Artificial Analysis
(https://artificialanalysis.ai/models/comparisons/qwen3-8-flash-next-vs-deepseek-v4-1-flash-1017): Intelligence Index
v5.0.2 28, Terminal-Bench 4.1 24.2%, FrontierCode-AA 2.0 27.1%.

**What this PC gives a model** (computed from the records). The fast tiers hold about 34 GB of experts: some 10 GB of
VRAM beside the fixed weights, and 24 GB of locked RAM (`docs/architecture.md`). The GPU reads fixed weights at about
540 GB/s, the CPU computes RAM's experts at 61 GB/s (2.76 MB in 45 us), the drive gives 5.9 GB/s (2.76 MB in 0.47 ms).
Qwen3.8-Flash-Next's token reads 1.33 GB of experts, its tiers hold 49% of its 68 GB of experts, and a token of a real
session takes 29.42 ms, of which 16.89 ms grow with the experts' bytes (the CPU's experts 9.88, waiting for reads 4.93,
the experts read 1.10, the moves 0.98; `results/client.md`, as `docs/architecture.md` sums it). For a model whose tiers
would hold about the same share, the estimate scales those 16.89 ms by its experts' bytes a token and the 6.47 ms of
waiting for the GPU's picks by its fixed bytes, and takes exact mode at 0.55 of the default, as 17.0 to 18.6 tok/s is
of 31.9 to 33 here (`docs/modes.md`). For a model whose tiers would hold far less, the drive bounds it: a token waits at
least its routed bytes times the share missed, over 5.9 GB/s. Experts are counted at 4.25 bits a weight (MXFP4), fixed
weights at 8.5 (Q8_0).

**The candidates.**

- **Laguna S 2.1** (poolside, https://huggingface.co/poolside/Laguna-S-2.1; benchmarks "as of 21 July 2026"; license
  OpenMDW-1.1: "Use it, modify it, and build commercial products on it. No permission required."). 118B, about 8B active.
  Its `config.json` (https://huggingface.co/poolside/Laguna-S-2.1/blob/main/config.json): 48 layers of width 3,072; layer
  0 dense (12,288 hidden units), layers 1 to 47 with 256 experts of 1,024 hidden units, 10 a token, and one shared expert
  of 1,024; grouped-query attention with 8 key-value heads of 128, 48 query heads on the 12 full-attention layers (every
  fourth from 0) and 72 on the 36 sliding-window ones (window 512); a gate on each head's output (softplus, by the card);
  YaRN with a partial rotary factor of 0.5 on the full layers; `moe_routed_scaling_factor` 2.5; a vocabulary of 100,352;
  1,048,576 positions; text only. No MTP head; a separate DFlash draft model.
  - Coding, by its card: SWE-Bench Pro (public) 59.4, SWE-bench Multilingual 78.5, Terminal-Bench 2.1 70.2 and DeepSWE
    40.4 (both "from Artificial Analysis"), SWE Atlas 46.2, Toolathlon Verified 49.7. Against the bar, 3.1 points below on
    SWE-bench Pro and 2.5 below on Multilingual, harnesses not the same: not like for like. No web-development number, and
    no page of Artificial Analysis for it was found.
  - Files. poolside's GGUF (https://huggingface.co/poolside/Laguna-S-2.1-GGUF/tree/main): Q4_K_M 96 GB, Q8_0 129 GB,
    F16 235 GB, the DFlash head in BF16 2.23 GB. ggml-org's (https://huggingface.co/ggml-org/Laguna-S-2.1-GGUF/tree/main):
    Q4_K_M 67.7 GB, Q8_0 125 GB. unsloth's (https://huggingface.co/unsloth/Laguna-S-2.1-GGUF/tree/main), 23 kinds, among
    them MXFP4_MOE in three parts, 71.1 GB (https://huggingface.co/unsloth/Laguna-S-2.1-GGUF/tree/main/MXFP4_MOE),
    UD-IQ4_NL and Q8_0; the types of its tensors other than the experts were not read.
  - Template (https://huggingface.co/poolside/Laguna-S-2.1-GGUF/blob/main/chat_template.jinja): `<system>`, `<user>`,
    `<assistant>` tags; tools declared as JSON lines inside `<available_tools>`; a call is
    `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`; thinking in `<think>...</think>`, on by
    default, with earlier reasoning kept. The card gives no sampling values.
  - Fit (computed): an expert is 9.44M weights, 5.01 MB; a token reads 470 of them, 2.36 GB, 1.77 times the bar's; the
    experts are 60 GB and the fixed weights 3.9 GB. VRAM would hold about 1,950 experts and RAM about 4,800: 56% of them,
    against the bar's 49%. Estimate: 16.89 x 1.77 = 29.9 ms, plus 4.42 for encoding, 6.47 x 0.85 = 5.5 until the picks
    and about 0.5 for the rest: 40 ms, **about 25 tok/s** in a session in the default mode, about 14 exact.
- **DeepSeek-V4.1-Flash-1017** (DeepSeek, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017; MIT, "code and
  weights"; October 2026 by its name). 552B, 16B active (https://artificialanalysis.ai/models/open-source); the Hub counts
  763B, and its config also holds n-gram tables, three MTP layers and a vision encoder.
  - Its `config.json` (https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json): 40 layers of
    width 5,120; 384 experts of 2,304 hidden units, 6 a token, 1 shared; attention with one key-value head of 512 and 64
    query heads, `q_lora_rank` 1,280, an output of rank 1,024 in 8 groups, a window of 128, a compression a layer
    (`compress_ratios`) and an indexer (32 heads, the best 512); hyper-connections (`hc_mult` 4, 20 Sinkhorn iterations);
    `engram` layers; `sqrtsoftplus` routing; weights in FP8 in blocks of 32 x 32 with `ue8m0` scales, `expert_dtype` fp4.
    No Jinja template: a Python `encoding.py` renders chats, calls and thinking; temperature 1.0, top-p 1.0.
  - Coding, by its card: DeepSWE v1.1 77.0 (Mini-SWE-V2), NL2Repo-Bench 68.2, Terminal-Bench 4.0 42.3 (Claude Code),
    ProgramBench 29.1. Like for like, by Artificial Analysis at effort max (the page above): Intelligence Index 32 against
    28, Terminal-Bench 4.1 32.3% against 24.2%, FrontierCode-AA 2.0 28.2% against 27.1%. LMArena WebDev
    (https://arena.ai/leaderboard/webdev): 1,659.
  - Files: GGUF from unsloth (https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) and some thirty others
    (https://huggingface.co/models?search=DeepSeek-V4.1-Flash%20GGUF&sort=downloads). DwarfStar's
    (https://huggingface.co/antirez/deepseek-v4.1-flash-gguf): Q4_K experts, 294.15 GiB of main weights beside 188.83 GiB
    of FP8 n-gram tables that its engine reads from the disk by rows, streamed from the SSD "on a single 128 GB Mac".
  - Fit (computed): an expert is 35.4M weights, 18.8 MB; a token reads 240, 4.5 GB, 3.4 times the bar's; the experts are
    289 GB and the fixed weights about 7.9 GB. VRAM would hold about 310 experts and RAM 1,280: 10% of them. Even if those
    served half of a token's picks (the bar's 14% in VRAM serves 40 to 60% in sessions), a token reads 2.26 GB from the
    drive: 383 ms, **at most about 2.5 tok/s** exact. Never waiting would stand in for about half of the picks, where the
    bar's sessions stand in for 6 to 10% (`docs/modes.md`).
- **Qwen3.8-27B** (Qwen, https://huggingface.co/Qwen/Qwen3.8-27B; Apache-2.0; August 2026), the dense model whose file
  is already on the reference PC (`results/models.md`). 64 layers of width 5,120, 16 x (3 Gated DeltaNet + 1 gated
  attention), a feed-forward of 17,408, MTP, 262,144 positions, the same two sampling settings as the bar.
  - In the bar's own table, same harness and settings: SWE-bench Pro 61.7 against 62.5, DeepSWE 1.1 42.2 against 58.7,
    SWE-bench Multilingual 73.8 against 81.0, NL2Repo 42.3 against 48.1, LiveCodeBench v6 90.3 against 91.9, Vision2Web
    62.9 against 64.0, Toolathlon 67.1 against 73.5. Artificial Analysis at its best effort, xhigh
    (https://artificialanalysis.ai/models/comparisons/qwen3-8-flash-next-vs-qwen3-8-27b): Intelligence Index 20 against
    28, Terminal-Bench 4.1 5.6% against 24.2%, FrontierCode-AA 2.0 14.9% against 27.1%.
  - So by its makers' numbers it codes worse than Qwen3.8-Flash-Next on every shared row, by 0.8 to 16.5 points, and by
    Artificial Analysis's far worse on the agentic rows. Measured here: 31.8 tok/s on llama.cpp, 61.7 on code with its own
    MTP head (`results/qwen.md`).
- **Mistral Small 4** (Mistral AI, https://huggingface.co/mistralai/Mistral-Small-4-119B-2603; Apache-2.0; March 2026 by
  its name). 119B, 6.5B active. Its `config.json`: 36 layers of width 4,096, 128 experts of 2,048 hidden units, 4 a token,
  1 shared; MLA (`q_lora_rank` 1,024, `kv_lora_rank` 256, 32 heads); a vocabulary of 131,072; text and images; an EAGLE
  head (`mistralai/Mistral-Small-4-119B-2603-eagle`). No coding number on its card but a chart said to beat gpt-oss-120b
  on LiveCodeBench. Thinking between `[THINK]` and `[/THINK]`; temperature 0.7 at `reasoning_effort` high. Fit
  (computed): 13.4 MB an expert, 144 a token, 1.93 GB, 1.45 times the bar's; experts 62 GB, 57% held: about 31 tok/s in
  the default mode, 17 exact.
- **GLM-5.3-Flash** (Z.ai, https://huggingface.co/zai-org/GLM-5.3-Flash; MIT). 320B, 18B active; "a hybrid of sparse and
  linear attention" and manifold-constrained hyper-connections; text and images; `reasoning_effort` low, high or max (the
  default). Terminal-Bench 2.1 84.3 (Claude Code, 6 h), DeepSWE 63.4 (temperature 0.95, 400K): 4.7 points above the bar's
  DeepSWE, harness not the same. Its config was not read; from its two counts alone (computed): about 170 GB at 4.25 bits,
  20% held, some 7.6 GB a token if four fifths of the active weights are experts': about 1.5 tok/s.
- **MiniMax-M3.1-Flash** (MiniMax, https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash; license `minimax-community`,
  whose terms were not read). About 428B, 23B active; MiniMax Sparse Attention in every layer; text, images and video; a
  DSpark draft head; experts and attention "quantization-aware trained". Its table, which has DeepSeek's columns and no
  Qwen column: DeepSWE v1.1 73.7 (mini-SWE-agent 2.4.5, 512K), NL2Repo 61.2 (Claude Code 2.1.233, 512K), Terminal-Bench
  4.0 38.1. From its counts as above: about 1.2 tok/s.

Read and not shortlisted: DeepSeek-V4-Flash-0731, in the bar's own table below it on three of the four rows it has
(SWE-bench Pro 56.0, DeepSWE 54.4, LiveCodeBench 90.6) and above on NL2Repo (54.2); MiniMax-M3 (about 428B, 23B
active; SWE-bench Pro 59, https://huggingface.co/MiniMaxAI/MiniMax-M3); Nemotron 3.5 Super VL (120B, 12B active),
Intelligence Index 14 (https://artificialanalysis.ai/models/open-source). OpenAI's page of models lists no successor to
gpt-oss, only gpt-oss-safeguard-120b and -20b (https://huggingface.co/models?author=openai&sort=created); the Qwen3.8
family's third open member is Qwen3.8-2.4T-A95B (https://huggingface.co/models?author=Qwen&sort=created). SWE-rebench
(https://swe-rebench.com/), whose window ends on 1 July 2026, has no Qwen3.8 model. LMArena's WebDev page as read gave
no score for Qwen3.8-Flash-Next; beside DeepSeek's 1,659 it gave MiMo-V2.6-Flash 1,637 and Gemma 4 31B 1,371.

**Engine work** (read in `engine/src`). Each model has a forward pass of its own (`docs/limits.md`): `qwen4.rs` (5,436
lines) with `qwen4_kernels.rs` (2,267) for Qwen3.8-Flash-Next, `model.rs`, `batch.rs` and `kernels.rs` for gpt-oss. What
any candidate reuses: the RAM tier and the reads (`store.rs`), placement and moves (`tiers.rs`), the CPU's products of
MXFP4, IQ4_NL and Q8_0 (`cpu.rs`, `mxfp4.rs`), sampling, the two APIs and the GPU device. What each needs anew: a
pre-tokenizer (`tokenizer.rs` knows `gpt-4o` and `qwen35`), a renderer and a reader of calls (`qwen.rs`, `harmony.rs`),
a 32-bit reference in `lab/` for the exactness gate, and a warm-up file. `gguf.rs` reads seven tensor types (F32, F16,
Q4_0, Q8_0, IQ4_NL, BF16, MXFP4), so every Q4_K_M file above would need K-quant products on both processors.
- Laguna S 2.1, **medium, about 6 to 10 days**: its attention is nearest gpt-oss's, whose kernels take the heads' count
  and width as constants (`kernels.rs`, `ATTENTION`) and whose sliding layers keep a ring (`model.rs`), with YaRN; new are
  the gate per head, the partial rotary, two head counts in one model, the dense first layer, the routed scale, the
  `<arg_key>` calls; its MXFP4 experts need the GPU kernels, written for gpt-oss's square 2,880 x 2,880 matrices
  (`kernels.rs`, `MXFP4`), made for 3,072 x 1,024. No recurrent state: going back can work as gpt-oss's does
  (`model.rs`, `rewind`).
- DeepSeek-V4.1-Flash-1017, **large, four weeks or more**: hyper-connections, an n-gram table and an indexer exist for
  Qwen3.8-Flash-Next and MXFP4 experts for gpt-oss, but in other forms; new are the compressed single-head attention,
  the grouped low-rank output, the Sinkhorn mixing, FP8 fixed weights or their conversion, three MTP layers, the
  encoding and its calls.
- Qwen3.8-27B, **large for what it gives**: Gated DeltaNet and gated attention are in `qwen4_kernels.rs`, but the file on
  disk is in thirteen formats of which the engine reads three, and the record's bound for any engine on this card is 38.7
  tok/s without a head (`results/qwen.md`).
- Mistral Small 4, **medium to large**: MLA, its tokenizer, `[THINK]` and its calls are all new.
- GLM-5.3-Flash and MiniMax-M3.1-Flash, **large**: attention of new kinds in every layer.

For us:
- **No open model on 2026-11-28 codes clearly better than Qwen3.8-Flash-Next at a speed this PC gives.** The one found
  better by like-for-like numbers, DeepSeek-V4.1-Flash-1017 (552B, 16B active: Terminal-Bench 4.1 8.1 points higher,
  FrontierCode-AA 2.0 1.1 higher), would run here at about 2 tok/s: its 289 GB of experts are 8.5 times what VRAM and
  RAM hold, and at 15 tok/s a token could wait for the drive for only a few of its 240 experts, so RAM and VRAM would
  have to hold nearly all of them. The others that may code better, by their makers' numbers on other harnesses
  (GLM-5.3-Flash, MiniMax-M3.1-Flash), are 320B to 428B with 18B to 23B active: 1 to 2 tok/s here. The ones this PC runs
  at 15 tok/s or more (Laguna S 2.1, about 25; Mistral Small 4, about 31) score below it by their makers' numbers, or
  publish none.
- **So the next family is none of these, for code quality.** If a third family is built for other reasons (a license
  with no conditions, a context of a million positions, a second opinion on the same tasks), Laguna S 2.1 is the one: the
  only candidate with makers' numbers near the bar that runs here at a usable speed, with MXFP4 experts the engine already
  computes, at medium work. It is not expected to write better code. What could make even that choice a mistake: no
  publisher offers its experts in MXFP4 with Q8_0 beside them. unsloth's MXFP4_MOE file is 10.8 GB larger than its
  experts at 4.25 bits, which points to 16-bit tensors beside them (not read); poolside's and ggml-org's files are Q4_K_M,
  whose K-quants the engine does not read, or Q8_0, whose experts take twice the bytes, as in `qwen-q8`, which writes at
  about half of exact's speed (`README.md`).
- What would prove this wrong, before any engine work: a speed-class model writing better one-file programs than its
  scores suggest. The cheap test is to give Laguna S 2.1 the specs of `results/qwen-code-by-mode.md` through a llama.cpp
  build that reads its files (ggml-org publishes them), against Qwen3.8-Flash-Next on the same specs.
- What stays unknown: every candidate's routing, which decides how much of a token its tiers would serve (the estimates
  assume Qwen3.8-Flash-Next's); a web-development number for Laguna S 2.1, and Qwen3.8-Flash-Next's WebDev score (the
  page as read gave none); the full terms of `qwen-community-1.0` and `minimax-community`; and whether the cap on thinking
  matters: the makers' numbers are taken with thinking on at their default efforts (xhigh, max) and contexts of 256K to
  512K, where the server then capped thinking at 1,024 to 4,096 tokens by effort (since removed: a reply now thinks up to
  half of its room, `engine/src/server.rs`), and with thinking on
  the default passed 7 of 10 modules where it passed 2 of 10 without (`results/qwen-code-by-mode.md`). Any model would be
  judged here under the same cap.
- The supply of LoRA adapters (below), weighed only to break a tie, does not change this: Laguna S 2.1 has one, gated.

### LoRA adapters: what is published

All **read** on 2026-11-28 through the same fetch tool: each base's "Model tree" box on its page, the first page (30 rows)
of its list of adapters (`https://huggingface.co/models?other=base_model:adapter:<repo>&sort=downloads`), the adapters'
cards and file listings, and their `adapter_config.json` read as a page. No adapter file was downloaded. Counts are
adapters, fine-tunes, merges and quantizations in that box; downloads are the Hub's for the last month.

- **Qwen3.8-Flash-Next**: 8, 152, 30, 726 (https://huggingface.co/Qwen/Qwen3.8-Flash-Next). None for code: five LoRAs
  (three remove refusals, one shortens reasoning, one is for role play), a control vector, a decision head, a corrector;
  its community publishes merged models and GGUF files. Its GGUF LoRAs name the architecture `qwen4exp`.
  - https://huggingface.co/nchapman/Qwen3.8-Flash-Next-Swift-1.5-LoRA: the difference of a fine-tune for shorter
    reasoning; PEFT and GGUF, 122 MB each; r 32, alpha 32; 300 tensors, `mlp.shared_expert.{gate,up,down}_proj` (48
    layers), `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` (36), `self_attn.{q,k,v,o}_proj` (12); no routed expert.
  - https://huggingface.co/nchapman/Qwen3.8-Flash-Next-Heretic-LoRA: refusal removal; PEFT and GGUF, 158 MB each; r 1,
    alpha 1; `mlp.shared_expert.down_proj`, `linear_attn.out_proj`, `self_attn.o_proj`, and through `target_parameters`
    every layer's `mlp.experts.down_proj`; apache-2.0; 931 downloads.
- **gpt-oss-120b**: 324, 127, 1, 140 (https://huggingface.co/openai/gpt-oss-120b). Adapters are its community's main
  form, with few downloads (the second most downloaded, 232); a search for GGUF LoRAs found none beyond the first's
  `adapter.gguf`.
  - https://huggingface.co/krush420/gpt-oss-120b-sre-lora: operations and code audit with harmony's tool calls (SFT and
    DPO); PEFT and `adapter.gguf`, 47.8 MB each; r 16, alpha 32; `q_proj`, `k_proj`, `v_proj`, `o_proj`; apache-2.0.
  - https://huggingface.co/shomit505/gpt-oss-120b-refusal-r1: refusal removal; PEFT 326 MB; r 1, alpha 32; attention,
    `gate_proj`, `up_proj`, `down_proj` and `lm_head`; no card, no license.
- **gpt-oss-20b**: 503, 579, 7, 271 (https://huggingface.co/openai/gpt-oss-20b), the most by count, most of them small
  research adapters (the most downloaded, 342, is merged weights under the adapter tag).
  - https://huggingface.co/superqwen/gpt-oss-20b-swe-lora: a SWE agent (1,200 SWE-smith trajectories, tools `bash`,
    `str_replace_editor`, `submit`); PEFT 120 MB; r 16, alpha 32; q, k, v, o and, through `target_parameters`, the
    experts' `gate_up_proj` and `down_proj` in layers 8, 16 and 23; apache-2.0.
  - https://huggingface.co/Alelcv27/GPT-OSS-20B-Code-LoRA: "Code", no data or evaluation on its card; PEFT 31.9 MB; r 16,
    alpha 32, rsLoRA; attention, gate, up, down and the experts' two matrices; apache-2.0.
  - A GGUF LoRA: https://huggingface.co/techdj/gpt-oss-20b-lora-F16-GGUF, 15.9 MB, no license.
- **Laguna S 2.1**: 1, 22, none shown, 94. https://huggingface.co/UnstableLlama/Laguna-S-2.1-Heretic-LoRA, refusal
  removal made on 2.5-bit exl3 weights, PEFT 4.81 GB, rank 48 by its card; gated (its config answered 401), so its alpha
  and tensors are not known.
- **DeepSeek-V4.1-Flash-1017**: 16, 112, 6, 248, mostly refusal removal.
  https://huggingface.co/PhalaCloud/DeepSeek-V4.1-Flash-1017-Uncensored-LoRA: PEFT 232 MB, r 45, alpha 45, `wq_a`,
  `attn.wq_b`, `wkv`, `wo_b`, `down_proj` (the shared expert's, by its card), MIT, a patched SGLang to run;
  https://huggingface.co/BoldingBuilds/DeepSeek-V4.1-Flash-1017-Abliteration-LoRA-GGUF: two GGUF LoRAs of 459 MB, rank
  1, MIT, 2,957 downloads.
- **GLM-5.3-Flash**: 15, 49, 4, 271; refusal removal, role play, an RL trial, nothing for code.
  https://huggingface.co/zjj1993/GLM-5.3-Flash-uncensored-china-LoRA: PEFT 428 MB, r 32, alpha 64, attention and shared
  experts, MIT; https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA: PEFT 284 to 295 MB and GGUF 277 to 288
  MB, r 1, alpha 1, `down_proj`, `gate_proj`, `o_proj`, `up_proj`.
- **MiniMax-M3.1-Flash**: no adapter; MiniMax-M3's one is a set of GGUF control vectors, not a LoRA.
- **Mistral Small 4**: 1, 16, none shown, 38. https://huggingface.co/AIHeikki/fable-mistral-small-4-119b-telco-lora,
  telecom fault analysis, PEFT 220 MB, r 32, alpha 64, the MLA projections and shared experts, apache-2.0.
- **Qwen3.8-27B**: 411, 1,074, 36, 1,981 (https://huggingface.co/Qwen/Qwen3.8-27B), the richest supply for code, with
  ten GGUF LoRA repositories or more.
  - https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted: reinforcement learning (AsyncGRPO) as the model of the pi
    coding agent; PEFT 638 MB, GGUF LoRA 319 MB (`harness-hub/Qwen3.8-27B-pi-adapted-GGUF`); r 32, alpha 64; `q_proj`,
    `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; apache-2.0; 4,362 downloads. Its card (pi harness,
    one try, thinking off, temperature 0.8): SWE-bench Pro, 51 hard tasks, 39.2% to 64.7%; Terminal-Bench 2.1 39.5% to
    55.8%; with thinking at xhigh, base and adapter both 74.5% on those SWE-bench Pro tasks; on the tasks both solved,
    a median of 23 turns for the base's 59.
  - https://huggingface.co/harness-hub/Qwen3.8-27B-opencode-adapted: the same for OpenCode; PEFT 638 MB, GGUF 319 MB;
    r 32, alpha 64; 35.3% to 51.0% and 46.4% to 52.4% on the same two by its card; apache-2.0.
  - https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter: three such adapters in one; PEFT 1.91 GB; r 96, alpha
    192; apache-2.0.

For us: the richest supply is gpt-oss-20b's by count and Qwen3.8-27B's for code, the only base found with adapters that
publish before-and-after numbers on agentic coding; those numbers show an adapter reaching with thinking off what the
base reaches with thinking at xhigh, not passing it. For the model the engine serves, an adapter feature would find a
reasoning-length adapter and refusal edits. The MoE bases' adapters are of two kinds: those on attention and shared
experts only, which are fixed weights in VRAM here, and those on every routed expert (`target_parameters` on
`mlp.experts`), which a merge at load would have to fold into each expert's 4-bit blocks.

## A CPU pool's workers pinned to cores and polling for work (2026-12-10)

How it was checked:
- **source**: llama.cpp's pull request https://github.com/ggml-org/llama.cpp/pull/8672 ("Threadpool:
  take 2", merged 2024-08-29) and its `tools/cli/README.md` on master, fetched on 2026-12-10.

- **llama.cpp's threadpool** has, for each pool, "a CPU mask for threads to be placed on", "strict/relaxed
  placement: pinning specific threads to specific cores, or letting the OS decide" and "polling/interrupt-driven
  wait" (the pull request); the flags are `--cpu-mask`, `--cpu-range`, `--cpu-strict` and `--poll` (a polling
  level from 0 to 100, 50 by default; the README). Its author saw "a minor improvement vs OMP" with all of it on.
- **What this engine took** (`engine/src/cpu.rs`, `KEYHOLE_POOL_PIN`;
  [results/rx9070xt-host.md](../results/rx9070xt-host.md)): a worker a core but one, pinned to the core's
  first thread, every worker polling for 1 ms between calls; 6% more written on a Ryzen 9 5900X. Not new.
- The four changes that move the commands behind a pass's last layer off the main thread (the same file)
  were not searched for, and are not called new.

## Exact products of floating-point numbers on integer matrix units (2026-12-09)

How it was checked:
- **abstract**, at most: the result summaries of one web search on 2026-12-09 for the Ozaki scheme on INT8
  matrix units; no paper was read whole, and the first paper's own arXiv record was not reached (it is
  named below as later papers cite it).

- **The Ozaki scheme** splits floating-point numbers into slices of few bits whose products a lower
  precision's units sum exactly, then adds the slices' products in floating point. Ootomo, Ozaki and
  Yokota emulated DGEMM so on INT8 Tensor Cores: "DGEMM on integer matrix multiplication unit",
  IJHPCA 38(4), 2024, as cited in https://arxiv.org/abs/2508.03984. A later paper, "Performance
  enhancement of the Ozaki scheme on integer matrix multiplication unit" (IJHPCA 39(3), 2025;
  https://arxiv.org/abs/2409.13313), gives another way of splitting. Ozaki scheme II (Ozaki, Uchino and
  Imamura) works by the Chinese Remainder Theorem instead; Mukunoki takes the scheme to FP8 units
  (https://arxiv.org/abs/2508.00441).
- **What this engine took** (`results/qwen-read.md`, "A long piece's products on the card's matrix units"):
  the same idea on one side of a product only. The weights are integers already (int8 or a table of
  int8 levels, times a block's scale); a position's 32 numbers of a block share one power of two and are
  four int8 slices of an int32 (24 bits from the block's largest), whose products with the weights the
  card's units sum exactly in int32. Not new.

## Shader compilers that get indexed arrays wrong, and rewriting around them (2026-12-10)

How it was checked:
- **source**: Tint's commit `d733fdb85cbfc76b2b56912fbf4ef417f579f174` (its message, fetched from
  https://dawn.googlesource.com/tint/+/d733fdb85cbfc76b2b56912fbf4ef417f579f174) and the issue
  https://github.com/GPUOpen-Drivers/AMD-Gfx-Drivers/issues/59, both fetched on 2026-12-10.
- **abstract**, at most: the result summaries of web searches on 2026-12-10 for driver bugs with arrays
  indexed in loops; the Arm forum thread below was not read past its summary.

- **Tint (Dawn's WGSL compiler)** rewrites shaders around one compiler's array bugs: FXC "fails to
  compile code that assigns to dynamically-indexed fixed-size arrays in structs", so the translator
  copies such an array out to a local variable, assigns to that and copies it back (the commit above,
  2021; tint:998, tint:1206). Its tests keep a folder of FXC bugs (`test/tint/bug/fxc`, one named
  `dyn_array_idx`).
- **An AMD shader compiler bug on an RX 5700** (the issue above, 2025): invalid writes, or a stall,
  that its reporter tied to register pressure, worked around by moving locals to shared memory.
- **Unrolling a loop as the workaround** for array elements that read wrong inside a loop was the
  answer in a thread of Arm's community forum on a Mali GPU under Vulkan (summary only).
- **What this engine took** (`engine/src/unroll.rs`, [results/rx9070xt.md](../results/rx9070xt.md)): a
  kernel's constant loops that index a function array written out, only where a probe of a real kernel
  (TOP10's first round against the CPU) finds the driver wrong. Rewriting the shader for a driver's
  bug is Tint's practice and unrolling the forum's answer: not new.

## Sparse attention's old keys and values off the GPU: MFlashKV (2026-12-11)

How it was checked:
- **source**: the repository https://github.com/MiniMax-AI/MFlashKV (its README, `DESIGN.md`, `API_IOLINK.md`,
  `target/README.md`; MIT), read through a summarizing fetch tool on 2026-12-11.
- **read, in part**: its paper, `docs/MFlashKV-MiniMax.pdf` ("MFlashKV: LLM Model and Storage Infrastructure Co-Design
  for High-Performance Sparse Attention Serving", MiniMax, 2026), converted to text with `pdftotext`: the abstract,
  parts of sections 1 to 3, the contents, and the evaluation's setup (8.1). The rest was not read.

- **What it is.** Keys and values of a sparse-attention model's long agent histories kept on SSDs, served at the speed
  of keeping them in GPU memory. The paper applies it to MiniMax-M4 (a model of "the 3T-parameter class"), evaluated
  on a cluster: "History resides on 32 SSDs across four nodes, accessed at queue depth 1,024", one decode instance of
  16 data-parallel attention ranks, 429 replayed DeepSWE sessions with prompts of 114.4K tokens on average. It
  reports "1.5-1.8x the output throughput" of Janus and 48 to 52% less latency per output token.
- **Its parts.** (1) A trained 2-layer lookahead: a layer's indexer selects its blocks from the state of the layer two
  before, so that the reads run while two layers compute; the model is trained further for it. (2) A learned
  compression of the index keys; the paper names Qwen3.8-Flash-Next's pooling of four keys into one as the
  representative untrained form, and says that 4x average pooling put on an unadapted MiniMax-M4 checkpoint lowered
  RULER-32K multi-key retrieval "from 81.8% to 28.2%". (3) A block of keys and values laid out as one 4 KiB read. (4) One
  exact-LRU cache per GPU shared by all layers and requests, warmed from the prompt's selections. (5) GPU-initiated
  NVMe reads: the library needs Linux, a Hopper or newer GPU with CUDA 12.2 or an Ascend NPU, and a kernel module that
  takes the NVMe controller from the operating system. The indexer's share of a layer's decode time it gives as "16%
  at batch size 2 to 56% at batch size 64" at a history of 1M tokens.
- **What this engine has** (`KEYHOLE_KVRAM`, [results/kv-ram.md](../results/kv-ram.md)): a cache of blocks by choice in
  VRAM for each sparse-attention layer, the old blocks in RAM, and the misses gathered by a GPU kernel from host memory
  bound to it, with no CPU work a miss. That is the arrangement the paper gives for its DRAM baseline, HiSparse, which
  "fetches each layer's misses only after that layer's own selection and gives each layer a fixed cache" (HiSparse
  itself was not read). A token's misses at 100,000 positions cost some 85 us in 16 bits (results/kv-ram.md, "What a
  miss costs"): about 1% of a written token there.
- **Not taken, and why.** The lookahead and the learned index change the model's weights, and this engine runs the
  files as published. Keys and values on an SSD are not needed at the contexts it serves: Qwen4-35B-A3B's at 262,144
  positions take 3.69 GB of RAM in 16 bits, where 1,048,576 would take 21.5 GB, past this PC's RAM. GPU-initiated
  NVMe has no form on Windows, AMD and Vulkan without a driver of one's own. One cache shared by the layers in place of
  a cache each is open here, and bounded by the misses' 85 us a token.

## Faster decoding for one user, a search of 2026-12-11

What exact speed is left for a written token at batch 1, searched in four parts: how drafts are kept when the reply is
drawn, drafting without training, what other engines for MoE models on one PC do, and fewer bytes a pass. The pages were
read by a model with a fetch tool, PDFs converted to text; each source says how far it was read. What each would give
here is priced in [negative-results.md](negative-results.md) (rows of 2026-12-11).

**Keeping drafts when the reply is drawn**
- **Block verification**, Sun, Mendlovic, Leviathan et al., https://arxiv.org/abs/2403.10444 (read, the PDF's text): the
  drafted block is kept by one test over its prefixes, with weights `w_i = min(1, w_(i-1) p_i(x_i) / q_i(x_i))`, and the
  next token drawn from `max(w p - q, 0)` normalized; the output keeps the model's distribution. Tokens a pass at
  temperature 1 with its PaLM-2 drafter: +3.5% at 4 drafts, +8.3% at 8; +6.5% of wall clock at 8; nothing when greedy.
- https://arxiv.org/abs/2602.16961 (read, introduction and background): block verification is optimal among verifiers of
  a single path.
- **Hierarchical Speculative Decoding**, https://arxiv.org/abs/2601.05724 (read: abstract, method, tables): claims some
  1.5% more than block verification, against the optimality result above; an unrefereed preprint.

**Drafting without training**
- **SuffixDecoding**, https://arxiv.org/html/2411.04975v3 (read): suffix trees over the prompt and over earlier requests'
  outputs, the continuation scored by how often it was seen; beside EAGLE-3, taken where its score passes a threshold.
  AgenticSQL 5.3x, SWE-Bench 2.5x (Llama-3.1-8B on an H100, batch 1).
- llama.cpp's `docs/speculative.md` (read): `ngram-cache` (counts, loadable from files), `ngram-map-k4v` (a draft only where
  one continuation is much the most frequent), `ngram-mod`; the model's MTP head may be stacked with them.
- TensorRT-LLM's speculative decoding page (read): a suffix automaton beside MTP or EAGLE-3, its draft taken over theirs
  from a match of 4 tokens.
- Hybrid Verified Decoding, https://arxiv.org/pdf/2606.01019 (read: abstract, method): a small trained network predicts a
  cached draft's kept length. ToolSpec, https://arxiv.org/pdf/2604.13519 (read: introduction, tables): drafts shaped by a
  tool's schema and past calls, 3.5 to 4.2x. SPECMEM, https://arxiv.org/pdf/2610.31840 (abstract): a live store of verified
  tool calls keeps 11 to 34% more drafts than a frozen one. A study of drafting on software tasks,
  https://arxiv.org/pdf/2604.26469 (read): suffix drafting best on repair and editing, EAGLE-3 on new code, small gains on
  an MoE model. SAM-Decoding (https://arxiv.org/html/2411.10666v3), REST and Token Recycling: search summaries only.

**MoE models on one PC**
- **KTransformers** (SOSP '25), https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
  (read: sections 4.1, 4.2, 6.3): expert deferral, the experts that come late added in a later layer, up to 1.45x with
  under 0.5% loss of accuracy; it changes the model's computation.
- IsoMoE, https://arxiv.org/pdf/2611.27604, and DALI, https://arxiv.org/html/2602.03495v1 (abstract and introduction each):
  experts placed on the CPU and the GPU by layer and step; IsoMoE asks for bitwise-equal arithmetic on both.
- IndexCache, https://arxiv.org/abs/2603.12201 (search summary only): layers reuse a neighbour's indexer top-k, 70 to 100%
  overlap claimed. GVR, https://arxiv.org/pdf/2604.22312 (search summary only): an exact top-k started from the last
  step's, 1.88x on the selection.

**Fewer bytes**
- MINE, https://arxiv.org/abs/2611.09424 (read in full): "to date, none of these works provides a speedup using generic
  entropy coding for single-stream decoding on GPU"; it wins on a checkpoint of 2.1 bits (2.52x on an RTX 4060 Ti,
  1.48x on an RTX 5090); DFloat11, NeuZip and EntQuant are at least 3.52x slower than it; ZipServ (BF16) gains 2.6% over
  its vLLM baseline.
- Chips and Cheese, https://chipsandcheese.com/2024/01/28/examining-amds-rdna-4-changes-in-llvm/ (read): RDNA's GLC, SLC
  and DLC bits as cache controls.

## Faster decoding for one user, a search of 2026-12-13

The same question two days on: papers and posts of recent weeks, for anything exact on the files users already have.
Read by a model with a fetch tool, each page's first part (some 40,000 characters: abstract, introduction, method)
unless said; some from search summaries only. Each idea that fit is priced in [negative-results.md](negative-results.md)
(rows of 2026-12-13); none was built.

- **A pass's length by its cost:** EVICT, https://arxiv.org/abs/2605.00342; SpecFit, https://arxiv.org/abs/2610.15417
  (offloaded MoE, Qwen3-30B-A3B: +21.6% over EAGLE-3 on CNN/DM, +7% on GSM8K); EcoSpec, https://arxiv.org/abs/2607.12696;
  HybridSpec, https://arxiv.org/abs/2611.04055 (a pass's time follows its distinct layer-expert pairs, a correlation of
  0.999). There each further position brings experts over PCIe. Here at 99,820 positions a further position costs
  2.2 to 4.7 ms against 7.3 a token, and the head's floor of 0.5 already sits where a draft pays: "The head's floors
  raised deep in a context".
- **Draft trees on hybrids of linear attention:** https://arxiv.org/abs/2608.01651, https://arxiv.org/abs/2608.20961,
  https://arxiv.org/abs/2607.08642, https://arxiv.org/abs/2609.23900 (search summaries); a lossless check of several
  drafts, UniVer, https://arxiv.org/abs/2605.04543 (+7.5% kept length). A second candidate brings some 0.07 tokens for
  its position here: "Draft trees".
- **The CPU and the GPU sharing RAM's experts:** Apto, https://arxiv.org/abs/2611.01859 (a queue worked from both ends).
  Built here the same day and taken out, no gain: "The GPU's share of a written pass's RAM experts".
- **A checkpoint at any position:** FrontierReplay, https://arxiv.org/abs/2611.26020 (the delta rule replayed from the
  checkpoint before). Bounded by a session's reads: "A checkpoint at any position". Checkpoints kept in 8 bits
  (StateTier) change the output.
- **Exact top-k on the GPU:** https://arxiv.org/abs/2609.08450 (search summary): the indexer's choice is under 1% of a
  pass here.
- **A copy of the context in another view:** tenyak's pull request 61 (shadow views of the context, JSON-escaped and as
  a diff: +4.5% geomean there). Here the view without Claude Code's line numbers: "Copies from the context that run on
  past a file's line numbers", at most 1.3%.
- **llama.cpp on RDNA4,** https://github.com/ggml-org/llama.cpp/discussions/21043 (read to 39,936 of 112,754
  characters): an AMD Radeon AI PRO R9700, 81% of its bandwidth on a dense Q4_K_M model by the author's reckoning (bytes
  a token times tokens a second), 56 to 61% on Qwen3.5-35B-A3B; from rows a workgroup (`rm_kq`), AMDVLK's graphics queue
  and PCIe link power management (+10.8% for RADV on a dense model). Here the fixed weights read at some 85%, and
  `powercfg` shows the reference PC's Link State Power Management off already.
- **Left out:** Semantic Gravity Fields, https://arxiv.org/abs/2612.17084 (a lossy field in place of the cache);
  KTransformers' expert deferral and Basalt's expert skipping (they change the computation); draft models and
  predictors trained anew (DFlash 2, DSpark, EcoSpec's predictor) and files packed anew (MoE-Direct): files users do
  not have.

## Fine-tunes without their n-gram table, and a head for them (2026-12-13)

For [custom-models.md](custom-models.md). Read: the model card of
https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF (whole) and its file list from the
Hub's API; the headers of its Q8_0, Q4_K_M, IQ4_XS and Q6_K files, of https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-PLE-Q8_0-GGUF
and of unsloth's `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (their first 16 MiB, fetched by range).

- **The table given apart:** the model card says llama.cpp takes the table with `--ple FILE` and will not start without
  it, and names the files that hold it; not read in llama.cpp's source. The flag's name and its files are theirs. That a
  split's missing file may be passed over where the table accounts for it (`split.tensors.count`) is this project's.
- **A LoRA merged with its tensors in F16:** the same card (220 tensors, routers frozen). llama.cpp computes them in
  F16; the engine has no F16 product there and repacks them in Q8_0 (`fit.rs`), which is not llama.cpp's computation.
- **A head checked against a model and left out when it does not fit:** how other engines check a draft model against
  the model was not searched for here. A fine-tune's drift from the base model's head is measured by its drafts kept,
  as for the stock head ([qwen4-mtp.md](qwen4-mtp.md)).

## FlashAttention: attention whose scores stay in fast memory (2026-12-15)

How it was checked:
- **source**: the repository https://github.com/Dao-AILab/flash-attention on 2026-12-15: its README,
  `flash_attn/flash_attn_interface.py`, `hopper/flash_attn_interface.py`, `csrc/flash_attn/flash_api.cpp` and
  `hopper/heuristics.h`, fetched as files; the two longest were also read through a summarizing fetch tool.
- **read**: the first paper as text (Dao, Fu, Ermon, Rudra and Ré, "FlashAttention: Fast and Memory-Efficient Exact
  Attention with IO-Awareness", https://arxiv.org/abs/2205.14135).
- **abstract**: FlashAttention-2 (https://arxiv.org/abs/2307.08691) and FlashAttention-3
  (https://arxiv.org/abs/2407.08608).

- **What it is.** Attention for training and for batches on NVIDIA's cards, in 16-bit floats: the queries, keys and
  values go through the kernel in tiles that fit the chip's fast memory, with a running maximum and sum, so that the
  matrix of scores is never written to the card's memory ("an IO-aware exact attention algorithm that uses tiling to
  reduce the number of memory reads/writes"; exact there means the same mathematics, not the same bits). The second
  paper divides the work among threads otherwise and cuts what is not a matrix product; the third is written for
  NVIDIA's Hopper cards and adds 8-bit floats. For one query against a cache of keys the code splits the keys among
  thread blocks and joins the parts in a second kernel, the number of parts chosen from the batch, the heads and the
  card's units (`num_splits_heuristic` in `flash_api.cpp`); where one key head serves several query heads and there
  is one query, those heads become the rows of one tile ("Faster to transpose q from (b, 1, (nheads_kv ngroups), d)
  to (b, ngroups, nheads_kv, d)"); the cache may be in pages found through a table (`block_table`, `page_table`), and
  the kernel turns the new keys by their rotary angles and writes them into the cache itself. Its README says "The
  forward pass is always deterministic".
- **What this engine has of it, each from a kernel pass of its own** (`engine/src/qwen4_kernels/attention.rs`,
  `results/qwen-kernels.md`). A query reads at most 2,051 positions, the blocks its indexer chose, so its scores
  fit workgroup memory, computed once and kept there (`ATTEND`; a piece's in registers, `attend_group`). A step's
  and a short run's sums are split among four workgroups a head and joined by a second kernel
  (`attend_class`, `attend_join`), in the first kernel's order, so the same bits whatever the run; a piece's
  workgroup serves the query heads of one key head from one load of each key and value (`attend_group`), and so
  does a step's scores kernel. The old keys and values are found through a table of blocks of four positions
  (`KEYHOLE_KVRAM`), and one kernel norms, turns and files a position's keys and values (`PREP`). Not new, and not
  taken from there: each came from this card's own timings.
- **What does not carry over.** The running maximum and sum: a query's scores fit fast memory here, and rescaled
  sums would be other bits. The number of parts chosen by the run's shape: a step and a batch must give a position
  the same bits. 16-bit and 8-bit floats: the engine's products are 32-bit, and the card's matrix units serve its
  long pieces only through integers (above, "Exact products of floating-point numbers on integer matrix units").
  The rest is of training (the backward pass) or of NVIDIA's hardware.
- **What looks open, priced by its ceiling and not built:** several query positions sharing the keys and values they
  load, since neighbouring positions choose many of the same blocks (a written run and the one before it 51 to 61%,
  `results/kv-ram.md`, "How the choices repeat"). `kbench kvpass 10300` (Flash-Next's shapes, 12 attention layers,
  us for all of them, the median of 7): one position's scores and sums 310.7 and 414.5; a run of four whose positions
  choose blocks of their own (75 to 116 of 512 the first's) 1,347.8 and 496.6; the same blocks for all four 820.5 and
  422.0. So blocks shared by a whole run are worth 0.60 ms of twelve layers there by the card's cache alone, with
  the kernels as they are, and a kernel that walked the blocks a run's positions share once could gain part of that
  on real choices: some 1% of a written pass at most by this reckoning, and at most some 5% of a long read's piece
  (its attention some 58 ms of 777 by the seventeenth pass's estimate). Against it: a workgroup of several positions
  holds each one's scores (8 KB a head), where one position's already takes 190 registers, and fewer, larger
  workgroups have lost on this card before. Not measured on Qwen4-35B-A3B's shapes; whether such a walk can keep
  each position's sums in their order was reasoned, not checked.

## What is taken, what looks open

| Idea | Status |
|------|--------|
| Clearing old tool results, tool inputs and thinking from a conversation on the server, from a token trigger on, with the newest kept and a placeholder left | Taken: Anthropic's context editing (`clear_tool_uses_20250919`, `clear_thinking_20251015`, `clear_at_least` for the cache's sake); summaries instead in its compaction; dropping old reasoning in the models' own chat templates. Here by a server flag, a step at a time, with a checkpoint kept at the edge. |
| Judging a mode that changes the output a little by outcomes (a quoted text found, a module's checks) and by what a draw does at a token, not by its KL | Taken as a caution: "Displacement Is Not Direction" (KL does not rank near-exact quantizations), "Accuracy is Not All You Need" (flips). Exact copying against quantization or stand-in routing was not found measured. |
| A server on the loopback address that refuses web pages by a request's `Host` and `Origin` | Taken: the `Host` check is NCC Group's recommendation in its advisory on Ollama (CVE-2024-28224); both attacks in GitHub's "Localhost dangers: CORS and DNS rebinding". |
| Rounding weights to fewer bits against their layer's inputs (second moments, their diagonal, or their inverse's Cholesky factor) | Taken: GPTQ, llama.cpp's importance matrix, AWQ. `lab/qwen4_finer.py pilot` is GPTQ on IQ4_NL blocks; on 900 positions it gained a fifth. |
| More bits for some layers of a kind of tensor | Taken: llama.cpp's mixed presets (by a layer's place), and for experts MC and MxMoE (by sensitivity). Here by measured distance: `attn_qkv_gate` in Q8_0 in layers 0 to 18. |
| Ending a reply's thinking at a token budget by writing the end tag, with or without a sentence before it | Taken: Qwen3 (the recipe; Model Studio's `thinking_budget`), llama.cpp `--reasoning-budget` and `--reasoning-budget-message`, vLLM `thinking_token_budget`, TensorRT-LLM; budgets as targets in Anthropic's `budget_tokens` (now effort) and Gemini's `thinkingBudget` (now levels). |
| Exact three-tier expert caching (VRAM / RAM / SSD) | Taken: SSD-LLaMA, SGLang, FlashMoE, BigMoeOnEdge. |
| Hot-expert VRAM cache, misses computed on CPU | Taken: llama.cpp `--moe-cache-mib` and `--moe-cache-cpu-share`, tinyserve, Fiddler. |
| "Speed is bandwidth over bytes per token" | Taken as a stated, measured model: "Cacheable by Design?". |
| Which expert leaves memory | Taken: every rule of `results/qwen-keep.md` is from the cache-replacement literature (LRU-K, 2Q, LRFU, LIRS, ARC, LeCaR, S3-FIFO, learned relaxations of Belady); in expert caches LRU, LFU, LRFU-like and learned reuse distance (llama.cpp, SSD-LLaMA, CECAR). |
| Expert prefetching | Taken, and mostly negative for single-stream decode. Predictors from next-layer router (Eliseev and Mazur, HOBBIT), trained gate (Pre-gated), table (EdgeMoE), LSTM (SiDA), traces (MoE-Infinity). |
| Co-activation or affinity between experts, for placement or prefetching | Taken: placement across GPUs by affinity (ExFlow, GRACE-MoE, CAP, task-aware grouping), substitution pairs (BuddyMoE), a probability graph for prefetching (Griffioen and Appleton, C-Miner in storage). What a pair table adds to an expert's own counts under a bound on moves a token was not found measured; here it is 0.3 points. |
| Routing toward resident experts (bias, restricted top-k, substitution) on a trained model | Taken: Cache-Prior (training-free, over 2x on phones), SMoE, BuddyMoE, PSR, MoE-CORE; trained versions CAR-MoE, CECAR. Our "swap" is Cache-Prior at lambda = 1. |
| Adaptive expert count | Taken: AdapMoE, DualSparse-MoE, NAEE, LExI, Ban&Pick, elbow routing; top-k as a knob in BigMoeOnEdge. |
| Dropping or skipping experts without retraining | Taken: NAEE, Cache-Prior's pruning baseline, HOBBIT skip. Not measured on gpt-oss. |
| Vulkan mat-vec with a workgroup splitting rows and reducing; MXFP4 kernel | Taken: llama.cpp `mul_mat_vec.comp` / `mul_mat_vecq.comp`. |
| Neuron sparsity inside experts | Taken for compute (DualSparse-MoE). Not measured as bytes read. |
| Lower precision for cold or missed experts | Taken: HOBBIT, EdgeMoE. |
| Nested precision across tiers | Taken for dense models (StrataFlux, BitNest) and for MoE experts across DRAM and flash (D2MoE, SliceMoE). **Not found for MoE experts across VRAM, RAM and SSD, nor for MXFP4 or gpt-oss.** |
| Lossless entropy coding of 4-bit weights, decoded on GPU or CPU | Taken: SSD-LLaMA (rANS), QMoE (dictionary code), EntroLLM, LazyWeights, MINE; DFloat11 for BF16. Coding MXFP4's exponents as a per-row base and a small delta was not seen. |
| Requantizing weights below 4 bits after training (scalar, codebooks, second order) | Taken: GPTQ, AWQ, AQLM, QuIP#, QMoE; for MoE experts MoQE, QuantMoE-Bench, MC, MxMoE, MiLo. All start from 16 bits. **No measurement of gpt-oss's experts below MXFP4 was found**; published "Q2_K" GGUFs of gpt-oss keep the experts at MXFP4. |
| Precision by how often an expert is used | Taken: QuantMoE-Bench ("+Freq", only slightly better than random on Mixtral), MC, MxMoE, HOBBIT, EdgeMoE. |
| A shared base plus per-expert differences; shared bases | Taken: D2-MoE, MoBE. |
| Dropping an expert's hidden units after training | Taken: DualSparse-MoE, CAMERA; TENP and SlimMoE (listing only). |
| Token-level routing, lookup layers | Taken; both need training. |
| Several tokens a pass from the model's own head, verified in one batch | Taken: blockwise parallel decoding, speculative decoding and sampling, Medusa, EAGLE, multi-token prediction, DeepSeek-V3's MTP, DFlash; llama.cpp runs this model's head. |
| Speculative decoding for MoE with experts offloaded | Taken: SpecMoEOff, Specter, MoE-SpAc; the cost of the extra experts a batch reads: Cascade, MoE-Spec, MoESD. |
| Old keys and values of sparse attention in RAM, the misses gathered by the GPU from a fixed cache a layer; on SSDs, with a trained lookahead and one cache for all layers | Taken: HiSparse as MFlashKV describes it (the RAM part, as `KEYHOLE_KVRAM` does it); MFlashKV (the SSD part, Linux and CUDA or Ascend, a retrained model). |
| A drafted block kept by one test over the block, the model's distribution kept | Taken: block verification (Sun et al.), optimal among single-path verifiers (2602.16961). Priced here at +1.3 to 1.7% of drawn text: [negative-results.md](negative-results.md). |
| Drafts from counted continuations of the prompt and of earlier requests, beside the model's own head | Taken: SuffixDecoding, llama.cpp's `ngram-cache` and `ngram-map-k4v`, TensorRT-LLM's suffix automaton over MTP. |
| A layer's late experts added in a later layer, for the CPU's and GPU's overlap | Taken: KTransformers' expert deferral (it changes the computation). |
| Sparse-attention layers sharing one indexer's top-k | Taken: IndexCache (it changes the attention's output). |
| A managed SSD tier on Vulkan / AMD / Windows | Not found through Vulkan. hipfire is AMD but HIP and Linux; llama.cpp has no SSD tier on master. Strata reads the experts that RAM does not hold from the model's files through HIP, on Windows and Linux (mapped, or a RAM budget by rank). |
| Reading a model's tool calls in shapes next to its template's, and writing a reply again once when it ends in markup that is no call | Taken: Strata's `tool_call_recovery` and `tool_markup_retry`, from a corpus of another model's turns as a coding agent. |
| Expert slots lent to a prompt's buffers while it is read, and refilled after | Taken: Strata's prompt path (`docs/PREFILL_HEAD_ALIAS.md`). |
| A place kept where the system prompt and the tools end, so that every conversation that starts so is read from there | Taken: Strata's conversation cache keeps its oldest checkpoint, at the end of the system prompt, for good; llama.cpp's server reuses the prefix a request shares with the last (`cache_prompt`) and keeps context checkpoints (`--ctx-checkpoints`); Anthropic's prompt caching caches the prefix that ends at a breakpoint, `tools` and `system` first. Here one checkpoint of the recurrent state, among the engine's eight, that the server pins. |
| A conversation's keys, values and recurrent state parked in RAM when another conversation comes, and put back when it returns | Taken: llama.cpp's server keeps a prompt cache in RAM (`--cache-ram N`, "set the maximum cache size in MiB (default: 8192 ...)"; `--cache-idle-slots`, "save idle slots to the prompt cache on new task"), and saves or restores a slot's cache to a file (`--slot-save-path`, `POST /slots/{id}?action=save|restore`); its `tools/server/README.md` on master read on 2026-12-13. vLLM's automatic prefix caching and SGLang's RadixAttention keep prefixes across requests (from memory, not read for this). Here one or N whole contexts in the process's pageable RAM, put back into the same places, so the bits are a never-parked context's ([results/park.md](../results/park.md)). |
| A CPU pool's threads pinned a core each and polling for work | Taken: llama.cpp's threadpool (`--cpu-mask`, `--cpu-strict`, `--poll`). |
| A drafting head over a list of tokens, its experts in 2 bits | Taken: Strata (`--draft-vocab`, `mtp_pack.py`). |
| Drafts copied from a view of the context without the line numbers Claude Code's Read puts in | Taken in kind: tenyak's shadow views of the context (its pull request 61). Here replayed: at most 1.3% ([negative-results.md](negative-results.md)). |
| Scoring a trick against harder quantization at equal bytes | Not seen in the parts read. This is our Rule 2. |
| A fixed per-token time budget that picks what to read | Not found. |
| 10 tok/s for a model larger than RAM plus VRAM on 16 GB + 32 GB | Not found in print (figures there: 0.6 to 2.2 tok/s). **Measured here: llama.cpp b12675 does it for gpt-oss-120b, 12.1 tok/s warm.** Not open for this model. |
| A driver that computes arrays indexed in loops wrong, worked around in the shader's source | Taken: Tint's rewrites for FXC's array bugs; unrolling suggested for a Mali GPU. Here the loops are written out only where a probe of a real kernel finds the driver wrong. |
