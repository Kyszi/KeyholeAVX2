// What the Keyhole app's start screen says of each choice, from the records: every figure here is one that a
// record holds (named beside it), or a rule of the engine's own code. Where no record has a figure for a mode and a
// context, the screen says "not measured". Once a load has happened on this PC under a choice, the screen shows that
// load's own line instead (the host keeps the last one per mode and context).

/** The model a mode's word runs. */
export const MODEL = word => (/^qwen4-35b/.test(word) ? "Qwen4-35B-A3B" : /^qwen/.test(word) ? "Qwen3.8-Flash-Next"
    : word);

/** A start's word as the catalog names it: its file, its mode, its model (the app's `modes`). */
export const startOf = (app, word) => app?.modes?.find(m => m.word === word) ?? null;
/** A start's file type, as the side bar names it: the catalog's name of the file after its model's
 *  (Qwen4-35B-A3B-UD-IQ4_XS: UD-IQ4_XS; Qwen3.8-Flash-Next-IQ4_NL: IQ4_NL). Empty without a start. */
export const typeOf = start => (start?.file.startsWith(`${start.model}-`) ? start.file.slice(start.model.length + 1) : "");

/** How many of a file's experts RAM of `bytes` holds whichever they are, by the catalog's `fit` of it: slots of one
 *  size (`slot`); or, where RAM keeps each expert at its own size (`own`, of a file with `sizes`: [bytes, layers] from
 *  the largest; a file with a packing under 4 bits started with KEYHOLE_RAM_ROOMS=1, engine/src/store.rs), the largest
 *  counted first and, past every expert, slots of the largest's size. */
export function ramHolds(fit, bytes, own) {
    if (!own || !fit.sizes) return Math.max(0, Math.floor(bytes / fit.slot));
    const per = fit.experts / fit.sizes.reduce((sum, [, layers]) => sum + layers, 0);
    let left = Math.max(0, bytes), count = 0;
    for (const [size, layers] of fit.sizes) {
        const n = Math.min(Math.floor(left / size), layers * per);
        [left, count] = [left - n * size, count + n];
        if (n < layers * per) return count;
    }
    return count + Math.floor(left / fit.slot);
}
/** The bytes of RAM that hold `n` of a file's experts whichever they are: what `ramHolds` counts, the other way. */
export function ramTakes(fit, n, own) {
    if (!own || !fit.sizes) return n * fit.slot;
    const per = fit.experts / fit.sizes.reduce((sum, [, layers]) => sum + layers, 0);
    let left = n, bytes = 0;
    for (const [size, layers] of fit.sizes) {
        const k = Math.min(left, layers * per);
        [left, bytes] = [left - k, bytes + k * size];
    }
    return bytes + left * fit.slot;
}

/** All the experts there are: 48 layers of 512 (docs/architecture.md). The SSD holds every one. */
export const EXPERTS = 48 * 512;

/** RAM's room, by the engine's rule (engine/src/store.rs): an expert's three matrices, each of 921,600 bytes rounded
 *  up to whole pages of 4,096, so 2,777,088 bytes an expert. 24 GB hold 8,642 and 20 GB 7,201, as measured
 *  (results/qwen.md, "24 GB of RAM"). */
export const ramExperts = gb => Math.floor((gb * 1e9) / (3 * 925696));
/** A VRAM budget given in GB (--vram-gb) holds at most this many experts (engine/src/qwen4.rs, `open_with`: 2,764,800
 *  bytes an expert; 9 GB hold 3,255, as the gates load). */
export const vramExperts = gb => Math.floor((gb * 1e9) / 2764800);

/** The modes of Qwen3.8-Flash-Next (docs/modes.md): a name and the speed in a session for the mode's line in the start
 *  screen's list, and for the chosen mode two lines more: what it is and what it gives up. */
export const MODES = {
    qwen: {
        name: "Never waiting",
        tps: "about 54 tok/s",
        more: "A wanted expert that neither VRAM nor RAM holds is stood in for by the best one held, and the drafting head writes ahead: 61 to 64 tok/s on a code reply, and text a little different from exact.",
        session: [53.8], // a Claude Code session with the head, 2026-12-04 (results/now.md)
    },
    "qwen-exact": {
        name: "Exact",
        tps: "about 23 tok/s",
        more: "Every expert a token picks is computed, waiting for the SSD when one is not in memory. Its drafting head takes 2.3 GB of VRAM, 847 experts' room.",
        session: [22.6, 22.7],
    },
    "qwen-q8": {
        name: "8-bit file",
        tag: "experimental",
        tps: "about 8 tok/s",
        more: "The model's 8-bit file, every picked expert computed. Its experts are twice the size, so half as many fit in memory and a token reads 57 to 70 from the SSD: to judge what the 4-bit experts cost (results/qwen-q8.md).",
        session: [6.5, 8.9],
        ram: 4584, // 24 GB hold this many of its experts (results/qwen-q8.md); `ramExperts` is the 4-bit file's rule
    },
    // Another model on Flash-Next's architecture (results/qwen4-35b.md, "Speeds"): 8-bit experts, nearly all of them
    // in VRAM or RAM. No session was measured; its speeds are of the code reply, 250 tokens.
    "qwen4-35b-q4": {
        name: "Exact, 4-bit experts",
        family: "Qwen4-35B-A3B",
        tps: "about 116 tok/s",
        more: "The same model from a file whose experts are in 4 bits, made once from the 8-bit file: VRAM then holds about half of the experts and serves 85 to 90% of a token's picks, and RAM holds all the others. 131 tok/s on a code reply, 110 after a long chat, up to 268 where a reply copies what the context holds, and 154 in a scripted Claude Code session. On the 8-bit file's own text its most likely token is the same at 97% of the positions.",
        session: [115.8], // a session in the app, 2026-12-04: 20 requests, 31,096 tokens (results/qwen4-35b.md)
        experts: 40 * 256,
        ram: 5258, // every expert the 4,982 in VRAM leave at a context of 131,072 (16 GB of RAM hold 8,979)
        rams: "RAM: every expert VRAM does not hold, in the 16 GB this mode locks",
    },
    "qwen4-35b-unc": {
        name: "Exact, 4-bit experts, uncensored",
        family: "Qwen4-35B-A3B",
        tps: "138 to 140 tok/s on a code reply",
        more: "OpenUncensored's copy of the model, with a two-dimensional refusal direction taken out of the weights that write to the residual stream in layers 8 to 33, its experts in 4 bits as in the mode above, made on this PC from that copy's 8-bit file. The stock model's drafting head and vision part, which keeps 9 of 10 of its drafts as on the stock file. Its maker's card: refusals of harmful requests from 97 in 100 to 2, MMLU unchanged. No session measured yet.",
        experts: 40 * 256,
        ram: 5258, // as qwen4-35b-q4: the same layout of the same model's shapes
        rams: "RAM: every expert VRAM does not hold, in the 16 GB this mode locks",
    },
    "qwen4-35b-exact": {
        name: "Exact",
        family: "Qwen4-35B-A3B",
        tps: "67 to 76 tok/s",
        more: "Every expert a token picks is computed, and its drafting head writes ahead: 104 tok/s on a code reply and 81 after a long chat since the night of 2026-12-04. VRAM and RAM hold nearly all its experts, so a token almost never waits for the drive.",
        session: [67.4, 75.5], // two sessions in the app with the head, 2026-12-04 (results/qwen4-35b.md)
        experts: 40 * 256, // all its experts: 40 layers of 256
        ram: 7154, // RAM holds this many at 24 GB (results/qwen4-35b.md, "Speeds")
        rams: "RAM: 7,154 experts at 24 GB, as the record's loads held them (results/qwen4-35b.md)",
    },
    "qwen4-35b": {
        name: "Never waiting",
        family: "Qwen4-35B-A3B",
        tps: "73 to 77 tok/s on a code reply",
        more: "A wanted expert that neither VRAM nor RAM holds is stood in for, and the drafting head writes ahead. With so few experts outside memory it is no faster than exact mode, and its text is a little different. No session measured yet.",
        experts: 40 * 256,
        ram: 7154,
        rams: "RAM: 7,154 experts at 24 GB, as the record's loads held them (results/qwen4-35b.md)",
    },
};

/** Experts in VRAM at the load, by mode and context, as records have them; a load holds about as many at any
 *  context (a position takes VRAM only once the context reaches it), but the records differ by the GPU's other
 *  users too, so each figure stays with its context. */
export const LOADS = {
    qwen: { 32768: { n: [3323, 3382, 3403, 3408, 3570], from: "five loads: results/client.md, \"Stale parts of a history leave\" and \"The Keyhole app\"; results/qwen-check.md" }, 131072: { n: [3258], from: "results/client.md, \"The same job again after the changes\"" } },
    "qwen-exact": { 32768: { n: [2439, 2527, 2561], from: "three loads: results/client.md, \"The Keyhole app\" (the drafting head is in VRAM)" }, 131072: { n: [2257], from: "results/client.md, \"The same job again after the changes\" (the drafting head is in VRAM)" } },
    "qwen-q8": { 32768: { n: [1715, 1876], from: "results/qwen-q8.md" } },
    "qwen4-35b-q4": { 32768: { n: [5400], from: "results/qwen4-35b.md, The experts in 4 bits (the drafting head is in VRAM)" }, 131072: { n: [4982], from: "results/qwen4-35b.md, The experts in 4 bits (the drafting head is in VRAM)" },
        262144: { n: [4626, 4674], from: "two loads with 16-bit keys: docs/modes.md, Context (the drafting head is in VRAM)" } },
    "qwen4-35b-unc": { 65536: { n: [5207, 5207], from: "results/qwen4-35b.md, An uncensored copy (the drafting head is in VRAM)" },
        262144: { n: [4833, 4934, 4997], from: "three loads with 16-bit keys: docs/modes.md, Context (the drafting head is in VRAM)" } },
    "qwen4-35b-exact": { 32768: { n: [2680], from: "results/qwen4-35b.md, \"Speeds\" (the drafting head is in VRAM)" } },
    "qwen4-35b": { 32768: { n: [2680], from: "results/qwen4-35b.md, \"Speeds\" (the drafting head is in VRAM)" } },
};

/** Experts left in VRAM once the context is full, and how much slower a short code reply is written then than at the
 *  default (docs/modes.md, "Context": the whole room taken at the load; one run each). */
export const FULL = {
    qwen: { 32768: [2748, 0], 49152: [2426, 2], 65536: [2129, 5], 98304: [1510, 11], 131072: [893, 21] },
};

/** The efforts, in the order the start screen offers them: the model's template tells it how hard to think (docs/modes.md,
 *  "Effort"); none caps the thinking, which the engine lets run up to half of the reply's room. */
export const EFFORTS = ["low", "medium", "high", "xhigh", "max"];

/** The room the app gives a reply, in tokens (app/host): a quarter of the context; at xhigh and max at least 16,384 and
 *  32,768 tokens, so that they may think longer; and never more than half of the context, so that a reply that long
 *  still fits beside a summary after a compaction. */
export const reply = (context, effort) => Math.min(Math.max(context >> 2, { xhigh: 16384, max: 32768 }[effort] ?? 0), context >> 1);

/** An effort as one short line: how long a reply may think, half of its room, where the engine closes the thinking. */
export const effort = (e, context) => `Thinking up to ${(reply(context, e) / 2).toLocaleString("en-US")} tokens`
    + ({ low: ": fastest", high: ": slower", xhigh: ": slower still", max: ": slowest" }[e] ?? "");

/** A context's longest reply at an effort (`reply`); a larger context costs speed only as it fills (docs/modes.md): by
 *  Qwen3.8-Flash-Next's default mode's measure, or a mode of another model's own. */
export const context = (n, e, mode) => {
    return `Replies up to ${reply(n, e).toLocaleString("en-US")} tokens` // no speed here: the Start page gives none (the Engine screen shows this PC's)
        + (n > 131072 ? "; the attention's keys and values in 16 bits, to fit VRAM: a little further from exact" : "")
        + (n > 262144 ? "; the old ones in RAM, 9 GB of the RAM for experts" : "");
};

/** Whether a model file or extra (the host's list, app/models/download.mjs) has a download or a check under way, and
 *  how far it is: the share done, 0 to 1. The Models screen's line and its tab's mark, and the top bar's mark. */
export const busy = item => ["starting", "downloading", "checking"].includes(item?.job?.state);
export const jobShare = item => (item?.job?.state === "checking" ? item.job.got / Math.max(item.job.of, 1) : item?.job?.state === "downloading" ? (item.got - item.part + item.job.got) / Math.max(item.size, 1) : 0);
