// The models the app knows: each model, then its files by their published names, and the modes each file runs in.
// A file is one entry however many shards it has; each shard has its path in the repository (`at`), its size and its
// SHA-256 (the hub's LFS record, checked at each download: decisions of 2026-11-25 to 2026-12-05, docs/setup.md,
// results/quants.md). A shard two files share (a second part that is the n-gram table alone) is fetched once and the
// other file's name is a hard link to it (download.mjs). A file made on this PC from another (`made`, the words that
// follow "it is") is not downloaded: the engine makes it from the file `from` by its `recipe` (`keyhole-engine make`,
// app/models/make.mjs), byte for byte as llama.cpp's llama-quantize (b12977) made it here, and its shards' SHA-256 are
// those files' (results/made-files.md); a shard of it that another file has (`from`'s second part) is linked, not
// written. The Models screen says how it is made (`how`). An extra's `about` is what it gives, its `lack` what a start
// without it lacks. A model whose starts use another's extras names that model (`uses`). A file the engine is not yet
// checked on (`checking`) is shown greyed, and neither downloaded nor started. A file or mode for experiments (`more`) is
// marked as such. A shard's `older` are the SHA-256 of its earlier releases, at the same name and size, which the engine
// runs too: the app reads such a file once to learn which release it is (download.mjs), and offers the newer one over
// it, with the file's `news` (what the newer release gives). The models are in the order the screens list them.
//
// Each file's `quant` is one line of what its weights are packed in, by the files' headers (results/quants.md,
// docs/qwen4-35b.md); `kind` is the engine's flags for it (app/engine/modes.mjs); `fit` the figures this PC's defaults
// are reckoned from (app/fit.mjs): its experts, the bytes a slot of VRAM or RAM takes for one (the largest expert's),
// the experts the records' loads held in VRAM on a 16 GB card at a context of 32,768, and its distance from the
// 8-bit file of its own model (the KL on the code reply, results/quants.md; 0 for an 8-bit file itself), and `tps` the tok/s it wrote the IQ4_NL-experts file's own
// reply at, each file following that reply with the 4-bit word's settings (results/quants.md, "The CPU's experts of
// several inputs, and an AVX2 path", the latest such table). A file's `ram` is its word's RAM in chat.sh where it is not its kind's. Each mode is a word of
// chat.sh's. A file with a packing under 4 bits has layers whose experts differ in size: it names the bytes one takes
// in VRAM on average (`mean`; VRAM's slots are each layer's own) and what an expert of each layer takes in RAM (`sizes`:
// [bytes, layers], from the largest), since RAM keeps each at its own size and holds as many as fit it whichever they
// are (engine/src/store.rs, `held`; app/web/figures.js, `ramHolds`); its `slot` is RAM's largest. `low`: a file of the
// stock model under 4 bits, which takes the page's tags only where no other fits (app/fit.mjs).
import path from "node:path";

const UNSLOTH = { repo: "unsloth/Qwen4-35B-A3B-GGUF", revision: "85a51187d937d87d799be9a10fa30732ee31432c" };
/** The drafting head's release of 2026-12-07 (unsloth's "Official Qwen4 MTP update"): the file's name and size are the
 *  same, its bytes not. That revision's model files differ from the ones above only in the drafting head built into
 *  them (their header and every other tensor are the same bytes), which the engine does not read: it drafts with this
 *  file. So the model files stay at the revision above (results/qwen4-35b.md, "The drafting head of 2026-12-07"). */
const UNSLOTH_HEAD = { ...UNSLOTH, revision: "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c" };
const HEAD_NEWS = "A newer drafting head is out (unsloth's, of 7 December): replies come 7 to 14% faster";
/** unsloth's files under 4 bits, at the revision of its repository their bytes were checked at: each in its folder there, in two parts as
 *  the others, the second UD-IQ4_XS's n-gram table byte for byte. */
const UNSLOTH_LOW = { ...UNSLOTH, revision: "3260a77d6f04ad2a5b227b1915b6a1d148140fad" };
/** ISTA-DASLab's GSQ-RCO files of Qwen4-35B-A3B at the revision they were read at (results/quants.md, "The files with
 *  packings under 4 bits"), and a build of them: its first part at the repository's root, and as its second the n-gram table in Q8_0
 *  that the repository keeps once for every build (`ngram/`), which is the stock 8-bit file's second part byte for byte. */
const GSQ = { repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", revision: "38e9fe264223145a2c0b52e77d569da0a1161e9f" };
const gsq = (name, size, sum) => [{ name: `Qwen4-35B-A3B-GSQ-RCO-${name}-00001-of-00002.gguf`, size, sha256: sum },
    { name: `Qwen4-35B-A3B-GSQ-RCO-${name}-00002-of-00002.gguf`, at: "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", size: 21760487616, sha256: "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e" }];
const N35 = 40 * 256, NFLASH = 48 * 512;
/** A file of unsloth's Qwen4-35B-A3B repository in two parts, in its folder there. */
const ud = (name, sizes, sums) => sizes.map((size, i) => ({ name: `Qwen4-35B-A3B-${name}-0000${i + 1}-of-00002.gguf`, at: `${name}/Qwen4-35B-A3B-${name}-0000${i + 1}-of-00002.gguf`, size, sha256: sums[i] }));
/** ukisai's Swift-Qwen4-35B-A3B at its revision of 2026-12-18 (results/swift.md), and a file of it in two parts, in its
 *  folder there, named as unsloth's are without their "UD-". */
const SWIFT = { repo: "ukisai/Swift-Qwen4-35B-A3B-GGUF", revision: "13978aa0c053a7fc10fd10b8e68daf6bb4627f10" };
const sw = (name, sizes, sums) => sizes.map((size, i) => ({ name: `Swift-Qwen4-35B-A3B-${name}-0000${i + 1}-of-00002.gguf`, at: `${name}/Swift-Qwen4-35B-A3B-${name}-0000${i + 1}-of-00002.gguf`, size, sha256: sums[i] }));
const EXACT = word => ({ word, name: "Exact" }), NEVER = word => ({ word, name: "Never waiting" });
/** What the extras every model has give, in the Models screen's words, and what a start lacks without them. */
const HEAD = "Writes a few tokens ahead, which the model checks in one pass: replies come faster, and exact mode's text stays the model's own. Optional.";
const VISION = "Lets the model see the pictures attached to a message. Optional.";
const SLOWER = "replies come slower", BLIND = "the model does not see pictures";

export const MODELS = [
    {
        id: "qwen4-35b", name: "Qwen4-35B-A3B",
        about: "Flash-Next's architecture, smaller: 256 experts a layer, 35 billion weights. On a 16 GB card with 32 GB of RAM its 4- and 5-bit files read nothing from the drive.",
        extras: [
            { id: "mtp-Qwen4-35B-A3B-Q8_0", what: "the drafting head", kind: "head", about: HEAD, lack: SLOWER, folder: "Qwen4-35B-A3B-GGUF", ...UNSLOTH_HEAD, news: HEAD_NEWS,
                shards: [{ name: "mtp-Qwen4-35B-A3B-Q8_0.gguf", at: "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", size: 2006805984, sha256: "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6",
                    older: ["397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89"] }] },
            // docs/qwen4-35b.md, section 9: a draft step 1.0 to 1.2 ms for 1.7, 385 experts more in VRAM.
            { id: "mtp-Qwen4-35B-A3B-Q4_0", what: "the drafting head's 4-bit copy", kind: "head", folder: "Qwen4-35B-A3B-GGUF",
                about: "A smaller copy of the drafting head. The files with 4- and 5-bit experts use it in place of the 8-bit head when it is here: a draft step takes 1.0 to 1.2 ms instead of 1.7, and VRAM holds 385 more experts. The text is the same with either head. Optional.",
                made: "made on this PC from the drafting head", from: "mtp-Qwen4-35B-A3B-Q8_0", recipe: "head-q4",
                how: "Not downloaded: Keyhole makes it from the drafting head above, in a few seconds.",
                shards: [{ name: "mtp-Qwen4-35B-A3B-Q4_0.gguf", size: 1069870560, sha256: "f4d475ad5dfb93a65c66a454fcb35ffa0fb6004278104513bdcdd9c05eb39988",
                    older: ["7930a8cbf4f2f007cd7bbff9837f894d88b7b4aed0775b003d6774cfbf4ff96f"] }] },
            { id: "mmproj-F16", what: "the vision file", kind: "vision", about: VISION, lack: BLIND, folder: "Qwen4-35B-A3B-GGUF", ...UNSLOTH, shards: [{ name: "mmproj-F16.gguf", size: 899283200, sha256: "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6" }] },
        ],
        files: [
            // The first file the Models screen lists and the Start page offers: the fastest, and the app's default mode.
            { id: "Qwen4-35B-A3B-UD-IQ4_XS", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", quant: "experts IQ4_XS and Q4_K, the rest Q8_0, Q6_K and Q5_K",
                shards: ud("UD-IQ4_XS", [20516282464, 11520258240], ["513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-iq4xs")], fit: { experts: N35, slot: 1703936, vram: 6159, kl: 1.77e-2, tps: 134.91 } },
            { id: "Qwen4-35B-A3B-Q8_0", folder: "Qwen4-35B-A3B-GGUF", ...UNSLOTH, kind: "q35-8bit", quant: "every matrix Q8_0",
                shards: ud("Q8_0", [38232743776, 21760487616], ["f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]),
                modes: [EXACT("qwen4-35b-exact"), NEVER("qwen4-35b")], fit: { experts: N35, slot: 3342336, vram: 2680, kl: 0 } },
            { id: "Qwen4-35B-A3B-UD-Q5_K_M", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", quant: "experts Q5_K and Q6_K, the rest Q8_0 and Q6_K",
                shards: ud("UD-Q5_K_M", [27017822816, 15360344256], ["413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e", "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"]),
                modes: [EXACT("qwen4-35b-q5km")], fit: { experts: N35, slot: 2301952, vram: 4452, kl: 5.9e-3, tps: 114.99 } },
            { id: "Qwen4-35B-A3B-UD-Q4_K_M", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", quant: "experts IQ4_XS, Q4_K, Q5_K and Q6_K by layer, the rest Q8_0",
                shards: ud("UD-Q4_K_M", [23664328800, 11520258240], ["e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-q4km")], fit: { experts: N35, slot: 2301952, vram: 4372, kl: 1.2e-2, tps: 118.21 } },
            // Its second part is the 8-bit file's, byte for byte: linked to it, not written.
            { id: "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL", folder: "Qwen4-35B-A3B-GGUF", kind: "q35-4bit", quant: "experts IQ4_NL, the rest Q8_0",
                made: "made on this PC from the 8-bit file", from: "Qwen4-35B-A3B-Q8_0", recipe: "experts-iq4nl",
                how: "Not downloaded: Keyhole makes it from Qwen4-35B-A3B-Q8_0 above, in about a minute; its second part is the 8-bit file's own. UD-IQ4_XS, a download, writes at about the same speed.",
                shards: [{ name: "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf", size: 21723963232, sha256: "216a378946c5bd49c14f0da25df02e9c0d517d7b6b2e49779d7366453b8ad145" },
                    { name: "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00002-of-00002.gguf", size: 21760487616, sha256: "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e" }],
                modes: [EXACT("qwen4-35b-q4")], fit: { experts: N35, slot: 1769472, vram: 5400, kl: 1.37e-2, tps: 133.87 } },
                        // unsloth's XL files (results/quants.md, "The XL files"): each second part is the same bytes as another file's.
            { id: "Qwen4-35B-A3B-UD-Q4_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", ram: 16, quant: "experts Q4_K, Q5_K and Q6_K by layer, the rest Q8_0",
                shards: ud("UD-Q4_K_XL", [24719106144, 11520258240], ["c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-q4kxl")], fit: { experts: N35, slot: 2314240, vram: 4411, kl: 9.44e-3, tps: 119.24 } },
            { id: "Qwen4-35B-A3B-UD-Q5_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", ram: 17, quant: "experts Q5_K and Q6_K by layer, the rest Q8_0",
                shards: ud("UD-Q5_K_XL", [27838636640, 15360344256], ["763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a", "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"]),
                modes: [EXACT("qwen4-35b-q5kxl")], fit: { experts: N35, slot: 2592768, vram: 3885, kl: 4.7e-3, tps: 106.47 } },
            { id: "Qwen4-35B-A3B-UD-Q6_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", ram: 17, quant: "experts Q6_K, the rest Q8_0",
                shards: ud("UD-Q6_K_XL", [30450999392, 21760487616], ["078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]),
                modes: [EXACT("qwen4-35b-q6kxl")], fit: { experts: N35, slot: 2592768, vram: 3885, kl: 5.38e-3, tps: 103.76 } },
            // unsloth's files under 4 bits (results/quants.md, "The files with packings under 4 bits"): smaller, and further from the 8-bit file. For a
            // PC whose VRAM and RAM do not hold a 4-bit file's experts (`low`: app/fit.mjs's tags go to such a file only where no
            // other fits). Each second part is UD-IQ4_XS's.
            { id: "Qwen4-35B-A3B-UD-Q3_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH_LOW, kind: "q35-4bit", low: true, quant: "experts IQ3_S, IQ4_XS and Q4_K, the rest Q8_0",
                shards: ud("UD-Q3_K_XL", [19360743520, 11520258240], ["8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-q3kxl")], fit: { experts: N35, slot: 1716224, mean: 1585971, vram: 6422, kl: 1.53e-2,
                    sizes: [[1716224, 16], [1503232, 24]] } },
            { id: "Qwen4-35B-A3B-UD-Q2_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH_LOW, kind: "q35-4bit", low: true, quant: "experts IQ3_XXS, IQ3_S and IQ4_XS, the rest Q8_0, the shared expert Q5_K",
                shards: ud("UD-Q2_K_XL", [16161538144, 11520258240], ["f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-q2kxl")], fit: { experts: N35, slot: 1372160, mean: 1300889, vram: 8046, kl: 2.93e-2,
                    sizes: [[1372160, 16], [1265664, 24]] } },
            { id: "Qwen4-35B-A3B-UD-IQ2_XXS", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH_LOW, kind: "q35-4bit", low: true, quant: "experts IQ2_XXS to IQ3_XXS by layer, the rest Q8_0 and Q4_K, the attention Q6_K",
                shards: ud("UD-IQ2_XXS", [11876524128, 11520258240], ["a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-iq2xxs")], fit: { experts: N35, slot: 1085440, mean: 909312, vram: 10240, kl: 6.78e-2,
                    sizes: [[1085440, 8], [954368, 8], [856064, 24]] } },
        ],
    },
    {
        id: "qwen4-35b-gsq", name: "Qwen4-35B-A3B-GSQ-RCO",
        about: "ISTA-DASLab's files of Qwen4-35B-A3B in 2.75 to 4.5 bits a weight: a search (RCO) gives each tensor a packing of its own, and the codes are fitted to the model (GSQ). Its makers' own tests, against the model at full precision: Q3_K 99.8% and Q3_K_XXS 96.9% of its average over AIME25, GPQA-Diamond, LiveCodeBench v6 and DeepSWE 1.1; IQ3_XXS 100.2% and IQ2_S 95.3% with Terminal-Bench 2.1 too. Smaller than a 4-bit file: for a PC whose VRAM and RAM do not hold one's experts. Its drafting head and vision file are the stock model's.",
        extras: [], uses: "qwen4-35b",
        files: [
            // Its makers' recommended build first, then their other builds of scalar packings ("K builds"), then those with the IQ
            // packings in their experts. In every build attn_k, attn_v, ssm_beta_alpha, the output mixer and the embedding are
            // BF16, and in the IQ builds attn_q, attn_output and ssm_out are K-quants by layer: the load computes those the
            // engine has no product for in Q8_0 (51 tensors of a K build, 95 to 101 of an IQ build), and says so.
            { id: "Qwen4-35B-A3B-GSQ-RCO-Q3_K", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts Q2_0, Q2_K, Q3_K and Q5_K by layer, the rest Q8_0 and BF16",
                shards: gsq("Q3_K", 16614736160, "9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5"),
                modes: [EXACT("qwen4-35b-gsq-q3k")], fit: { experts: N35, slot: 1904640, mean: 1248460, vram: 8187, kl: 5.16e-2,
                    sizes: [[1798144, 1], [1363968, 17], [1257472, 2], [1208320, 1], [1150976, 13], [1052672, 1], [1044480, 4], [946176, 1]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts Q2_K, Q3_K, IQ4_XS and Q4_K by layer, the rest Q8_0 and BF16",
                shards: gsq("Q3_K_XL", 18772705568, "4e2eb154f46317735a9d6ab93e6dc20526b648d2e3840ce6e8e543e8dbd735ad"),
                modes: [EXACT("qwen4-35b-gsq-q3kxl")], fit: { experts: N35, slot: 1716224, mean: 1458995, vram: 6976, kl: 2.14e-2,
                    sizes: [[1683456, 6], [1576960, 1], [1503232, 3], [1470464, 18], [1363968, 8], [1257472, 1], [1150976, 3]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts IQ4_XS and Q4_K, a few layers Q2_K and Q3_K, the rest Q8_0 and BF16",
                shards: gsq("Q4_K_S", 20924383520, "1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374"),
                modes: [EXACT("qwen4-35b-gsq-q4ks")], fit: { experts: N35, slot: 1781760, mean: 1656422, vram: 6095, kl: 1.55e-2,
                    sizes: [[1781760, 2], [1748992, 1], [1716224, 10], [1683456, 22], [1503232, 1], [1470464, 3], [1257472, 1]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts Q2_0, Q2_K, Q3_K and Q4_K by layer, the rest Q8_0 and BF16",
                shards: gsq("Q3_K_XXS", 14460526880, "34b840dd43e0fe8a261718571c7e0d114a201cdf2369e2bdbe492ee292d1a6fe"),
                modes: [EXACT("qwen4-35b-gsq-q3kxxs")], fit: { experts: N35, slot: 1503232, mean: 1031782, vram: 9845, kl: 9.02e-2,
                    sizes: [[1363968, 1], [1191936, 1], [1150976, 5], [1044480, 23], [946176, 8], [897024, 2]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts IQ1_M and IQ2_XXS to IQ3_S by layer, the rest IQ4_XS to Q6_K and BF16",
                shards: gsq("IQ3_XXS", 15537914144, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
                modes: [EXACT("qwen4-35b-gsq-iq3xxs")], fit: { experts: N35, slot: 1363968, mean: 1196032, vram: 8815, kl: 3.84e-2,
                    sizes: [[1363968, 17], [1265664, 2], [1249280, 1], [1216512, 1], [1134592, 5], [1085440, 2], [1069056, 2], [1019904, 3], [1003520, 4], [954368, 1], [856064, 1], [741376, 1]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-IQ3_S", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts IQ1_M and IQ2_XXS to IQ3_S by layer, the rest IQ4_XS to Q6_K and BF16",
                shards: gsq("IQ3_S", 16613949728, "4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6"),
                modes: [EXACT("qwen4-35b-gsq-iq3s")], fit: { experts: N35, slot: 1363968, mean: 1299865, vram: 8097, kl: 3.21e-2,
                    sizes: [[1363968, 25], [1314816, 2], [1265664, 7], [1134592, 2], [1069056, 1], [1003520, 1], [921600, 1], [888832, 1]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts IQ1_S and IQ2_XXS to IQ3_S by layer, the rest IQ4_XS to Q6_K and BF16",
                shards: gsq("Q2_K_XL", 14462927136, "a8b4b6a39d44fb17547b1fecf2882d59cd9b49de3c2c67ac666c2cbccfc28de8"),
                modes: [EXACT("qwen4-35b-gsq-q2kxl")], fit: { experts: N35, slot: 1363968, mean: 1091174, vram: 9584, kl: 5.73e-2,
                    sizes: [[1363968, 7], [1249280, 1], [1216512, 1], [1183744, 1], [1134592, 8], [1118208, 1], [1085440, 2], [1069056, 4], [1019904, 1], [1003520, 5], [954368, 4], [921600, 1], [888832, 1], [823296, 1], [757760, 1], [692224, 1]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-IQ2_S", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts IQ1_S to IQ3_S by layer, the rest IQ4_XS to Q6_K and BF16",
                shards: gsq("IQ2_S", 13386391840, "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11"),
                modes: [EXACT("qwen4-35b-gsq-iq2s")], fit: { experts: N35, slot: 1363968, mean: 990412, vram: 10240, kl: 1.06e-1,
                    sizes: [[1363968, 3], [1314816, 1], [1249280, 1], [1216512, 2], [1134592, 2], [1069056, 6], [1019904, 2], [1003520, 5], [921600, 2], [888832, 5], [856064, 5], [806912, 1], [774144, 1], [757760, 1], [741376, 1], [692224, 2]] } },
        ],
    },
    {
        id: "qwen4-35b-unc", name: "Qwen4-35B-A3B-Uncensored",
        about: "OpenUncensored's edit of Qwen4-35B-A3B: a refusal direction taken out of the weights that write to the residual stream in layers 8 to 33. Its drafting head and vision file are the stock model's.",
        extras: [], uses: "qwen4-35b",
        files: [
            // The revision of its download (2026-12-04), 81a0b3d8 as recorded then, whole as the hub's API resolves it.
            { id: "Qwen4-35B-A3B-Uncensored-Q8_0", folder: "Qwen4-35B-A3B-Uncensored-GGUF", repo: "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF", revision: "81a0b3d826fcfb27cdc3a04ee91df94218a451d7", kind: "q35-8bit", quant: "experts Q8_0, the mixers BF16 (loaded as Q8_0), the n-gram table in the same file",
                shards: [{ name: "Qwen4-35B-A3B-Uncensored-Q8_0.gguf", size: 59402710592, sha256: "5bfd1e957ebb901c1737ba6253f1fa1aa4bf1047355a06c4903d48028eb3580f" }],
                modes: [EXACT("qwen4-35b-unc-q8")], fit: { experts: N35, slot: 3342336, vram: 2680, kl: 0 } },
            { id: "Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL", folder: "Qwen4-35B-A3B-Uncensored-GGUF", kind: "q35-4bit", quant: "experts IQ4_NL, the rest Q8_0",
                made: "made on this PC from the 8-bit download", from: "Qwen4-35B-A3B-Uncensored-Q8_0", recipe: "uncensored-iq4nl",
                how: "Not downloaded: Keyhole makes it from Qwen4-35B-A3B-Uncensored-Q8_0 above, in about a minute and a half.",
                shards: [{ name: "Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf", size: 42971934272, sha256: "2272e6c6eff61aaab005379e8b380002aa876e73b1a5b20cb8548f32aebbb602" }],
                modes: [EXACT("qwen4-35b-unc")], fit: { experts: N35, slot: 1769472, vram: 5207, kl: 0.00937 } },
        ],
    },
    {
        id: "qwen4-35b-swift", name: "Swift-Qwen4-35B-A3B",
        about: "ukisai's fine-tune of Qwen4-35B-A3B. Its publisher's own tests, at full precision against the stock model: Terminal-Bench 2.1 77.1 for 70.1, LiveCodeBench 72.2 for 65.0, GPQA-D and MMLU-Pro about level, and 54% fewer thinking tokens on Terminal-Bench. Its drafting head and vision file are the stock model's.",
        extras: [], uses: "qwen4-35b",
        files: [
            // ukisai's files are unsloth's recipes (the same tensors, of the same packings and shapes, by their headers; so
            // the same figures and the same flags as the stock word of each: results/swift.md), and each second part, the
            // n-gram table, is the stock file's of the same quant byte for byte: one of the two is a hard link to the other
            // (download.mjs). In the stock card's order, without the IQ4_NL-experts file made on this PC; the 8-bit file in
            // exact mode alone, as the uncensored copy's is.
            // A file's `kld` is its publisher's own distance, where the records here have none for the fine-tune: the mean KL
            // from the BF16 parent on the model's card at this revision (llama-perplexity --kl-divergence, WikiText-2 test,
            // 100 chunks of 512). It is another yardstick than `kl`, which counts from the 8-bit file on a code reply: the
            // Models screen shows it under its own name, and the page's tags do not read it (app/fit.mjs).
            { id: "Swift-Qwen4-35B-A3B-IQ4_XS", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", quant: "experts IQ4_XS and Q4_K, the rest Q8_0, Q6_K and Q5_K",
                shards: sw("IQ4_XS", [20516282336, 11520258240], ["5789d454f5edafd01ad383212d223d30ed7c6859c1525f98f8c251adb45bb2b3", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-swift")], fit: { experts: N35, slot: 1703936, vram: 6159, kld: 0.066827 } },
            { id: "Swift-Qwen4-35B-A3B-Q8_0", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-8bit", quant: "every matrix Q8_0",
                shards: sw("Q8_0", [38232743904, 21760487616], ["657e8f1d7e59073bb6edef638c4e0e0faf53c667aba64ffe1b3c1303037a6e30", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]),
                modes: [EXACT("qwen4-35b-swift-exact")], fit: { experts: N35, slot: 3342336, vram: 2680, kld: 0.026738 } },
            { id: "Swift-Qwen4-35B-A3B-Q5_K_M", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", quant: "experts Q5_K and Q6_K, the rest Q8_0 and Q6_K",
                shards: sw("Q5_K_M", [27017822688, 15360344256], ["63ea07fc18077a07c8fc7d778da0fbf7116a24659e9d4ef4b292134d707ce88d", "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"]),
                modes: [EXACT("qwen4-35b-swift-q5km")], fit: { experts: N35, slot: 2301952, vram: 4452, kld: 0.034657 } },
            { id: "Swift-Qwen4-35B-A3B-Q4_K_M", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", quant: "experts IQ4_XS, Q4_K, Q5_K and Q6_K by layer, the rest Q8_0",
                shards: sw("Q4_K_M", [23664328672, 11520258240], ["0ff258f1acaa79f95d713c1e2b9fdb20bbe8d149ec5928cb4d30a5882916961a", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-swift-q4km")], fit: { experts: N35, slot: 2301952, vram: 4372, kld: 0.048831 } },
            { id: "Swift-Qwen4-35B-A3B-Q4_K_XL", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", ram: 16, quant: "experts Q4_K, Q5_K and Q6_K by layer, the rest Q8_0",
                shards: sw("Q4_K_XL", [24719106016, 11520258240], ["c0b1a1570b8bb9bc44d91f6b7782e509ca9dedd73da0858c1530a78b507df712", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-swift-q4kxl")], fit: { experts: N35, slot: 2314240, vram: 4411, kld: 0.045778 } },
            { id: "Swift-Qwen4-35B-A3B-Q5_K_XL", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", ram: 17, quant: "experts Q5_K and Q6_K by layer, the rest Q8_0",
                shards: sw("Q5_K_XL", [27838636512, 15360344256], ["11ca43e5dde00db9f9249f20ccf2215b2781161c6487a26d7352c0f9c01bd1f4", "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"]),
                modes: [EXACT("qwen4-35b-swift-q5kxl")], fit: { experts: N35, slot: 2592768, vram: 3885, kld: 0.033635 } },
            { id: "Swift-Qwen4-35B-A3B-Q6_K_XL", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", ram: 17, quant: "experts Q6_K, the rest Q8_0",
                shards: sw("Q6_K_XL", [30450999264, 21760487616], ["f9b59c41bfce41578a0b5b2fcce34d2f6cd4969afc10caabd5c78e6d92c21a30", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]),
                modes: [EXACT("qwen4-35b-swift-q6kxl")], fit: { experts: N35, slot: 2592768, vram: 3885, kld: 0.029099 } },
        ],
    },
    {
        id: "flash-next", name: "Qwen3.8-Flash-Next",
        about: "The model Keyhole is built for: 125 billion weights, 512 experts a layer, 102 GB in 4 bits. Its experts do not fit 32 GB: the engine keeps the ones it uses most in VRAM and RAM and reads the rest from the drive.",
        extras: [
            { id: "mtp-Qwen3.8-Flash-Next-Q4_0", what: "the drafting head", kind: "head", about: HEAD, lack: SLOWER, folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36",
                shards: [{ name: "mtp-Qwen3.8-Flash-Next-Q4_0.gguf", size: 2199652640, sha256: "a27ac69780379db307a1aabbd9ab1aaf8e9df935c0609d505629dc60455a22de" }] },
            { id: "mmproj-Qwen3.8-Flash-Next-Q8_0", what: "the vision file", kind: "vision", about: VISION, lack: BLIND, folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36",
                shards: [{ name: "mmproj-Qwen3.8-Flash-Next-Q8_0.gguf", size: 616703104, sha256: "b2e9b5e4a44c107f8867e67dbf09b607fd99ae33c1a97a60a6720aeb252a9dad" }] },
        ],
        files: [
            { id: "Qwen3.8-Flash-Next-IQ4_NL", folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36", kind: "flash",
                quant: "experts IQ4_NL, the rest Q8_0 and IQ4_NL",
                shards: [{ name: "Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf", size: 10945568, sha256: "fff211678a8e954f8872998f549728653e3e4a285af2cee9c1d2e4017cc488f7" },
                    { name: "Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf", size: 102037963584, sha256: "cda8655e452be8307cc4035a6aabe9c6e000ad0be5d6a9281f79d7573cd41a96" }],
                modes: [NEVER("qwen"), EXACT("qwen-exact")],
                fit: { experts: NFLASH, slot: 2777088, vram: 3400, drive: true, kl: 0.0323 } },
            { id: "Qwen3.8-Flash-Next-Q8_0", folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36", kind: "flash-q8", more: true,
                quant: "every matrix Q8_0",
                shards: [{ name: "Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf", size: 10945568, sha256: "f4ad75b0b71b50c63359a3f3a36b4886e74a8ed464eb7d1f6c5680c742825f2e" },
                    { name: "Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf", size: 162613871424, sha256: "f83d260b401e8ae5e64bd1ed5b9ec5017521e0804364bac844dbeae244fc8c64" }],
                modes: [EXACT("qwen-q8")],
                fit: { experts: NFLASH, slot: 5235602, vram: 1800, drive: true, kl: 0 } },
        ],
    },
];

/** Every file and extra a download can bring, flat, each with its model's id; and every file with a mode, by its id. */
export const FILES = MODELS.flatMap(m => m.files.map(f => ({ ...f, model: m.id, family: m.name })));
export const ITEMS = [...FILES, ...MODELS.flatMap(m => m.extras.map(x => ({ ...x, model: m.id, extra: true })))];
/** Each start's word: its file and its mode (a file being checked has none yet). */
export const STARTS = FILES.flatMap(f => (f.checking ? [] : f.modes.map(mode => ({ word: mode.word, file: f, mode }))));
/** The longest context a file takes in one of its modes. Qwen4-35B-A3B's modes take 262,144: at that many positions its
 *  ten attention layers' keys and values would take 10.7 GB of VRAM in 32 bits, more than its weights leave of a 16 GB
 *  card, so they are filed in 16 bits there (app/engine/modes.mjs). Its exact modes of the files in 4 to 6 bits take
 *  524,288: past 262,144 the keys no longer fit VRAM even in 16 bits, and the old ones go to RAM (KEYHOLE_KVRAM, exact;
 *  9.06 GB of the RAM for experts at 524,288; results/kv-ram.md, "Past 262,144 in the engine"). Not the 8-bit files,
 *  whose experts the drive serves in part already, and not the never-waiting mode, not tried with the old keys in RAM.
 *  Flash-Next's modes take 131,072. */
export const longest = (file, mode) => (file.kind === "q35-4bit" && mode.name === "Exact" ? 524288 : file.kind.startsWith("q35") ? 262144 : 131072);
/** A file's address: its repository at the pinned revision, at its path there. */
export const url = (item, shard) => `https://huggingface.co/${item.repo}/resolve/${item.revision}/${shard.at ?? shard.name}`;
/** Where an item's shards go: its folder under the models' folder. */
export const where = (models, item) => path.join(models, item.folder);
export const bytes = item => item.shards.reduce((sum, s) => sum + s.size, 0);
