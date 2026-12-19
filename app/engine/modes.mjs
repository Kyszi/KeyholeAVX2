// The starts the app makes of the engine: a file of the catalog (app/models/catalog.mjs) and one of its modes, each
// pair a word of chat.sh's (that script stays the terminal's way; this is the app's, with no shell). The flags follow
// the file's kind, as chat.sh has them for its words; then the server's own flags as code.sh adds them when it serves
// the app: the context, the shed of stale steps, the port. `node app/engine/modes.mjs WORD` prints the command a start
// of WORD would run, for a comparison with `KEYHOLE_DRY=1 KEYHOLE_COMMAND=serve bash chat.sh WORD`.
//
// A file of one's own (settings.mjs, `own`: a fine-tune of one of the two families, with its n-gram table, drafting head
// and vision file named apart) is no word of the catalog's: its flags follow its family, as `keyhole-engine inspect`
// names it, and its files' paths, as chat.sh's word `own` has them from KEYHOLE_OWN_MODEL and the variables beside it.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { KEYHOLE, fold } from "../common.mjs";
import { STARTS } from "../models/catalog.mjs";

/** The words, in the catalog's order (model, file, mode), each with what it is: the file's name, its mode and its
 *  packing, and its file and model for the page. */
export const WORDS = STARTS.map(({ word, file, mode }) => ({ word, file: file.id, model: file.family, mode: mode.name, more: !!(mode.more || file.more),
    text: `${file.id}, ${mode.name.toLowerCase()}: ${file.quant}` }));

const FLASH = "Qwen3.8-Flash-Next-GGUF", Q35 = "Qwen4-35B-A3B-GGUF";
/** The families a model file can be of, by the names `keyhole-engine inspect` gives them (engine/src/cli/inspect.rs):
 *  each one's warm-up (which experts 1,200 tokens of an article used: the cache's file where it is there, else its twin
 *  the repository carries) and the RAM a file of one's own of it locks for experts unless a setting names another (the
 *  catalog's 4- and 5-bit files' 16 GB, Flash-Next's 24). */
export const FAMILIES = {
    "Qwen4-35B-A3B": { warm: ["results/cache/qwen4-35b/warm-wiki-1200.bin", "engine/fixtures/qwen4-35b-warm-wiki-1200.bin"], ram: 16 },
    "Qwen3.8-Flash-Next": { warm: ["results/cache/qwen-engine/warm-wiki-1200.bin", "engine/fixtures/qwen-warm-wiki-1200.bin"], ram: 24 },
};

/** A start's word from a word, or from a file and a mode (its word, or its name: "Exact", "Never waiting"). */
export function wordOf(choice) {
    if (typeof choice === "string") return choice;
    return STARTS.find(s => s.file.id === choice?.file && (s.mode.word === choice.mode || s.mode.name === choice.mode))?.word ?? "";
}

/** What a start runs: the engine's arguments after `serve` (the file, its warm-up, the mode's flags, then `extra`, then
 *  the server's), and the variables its process gets besides the caller's. `choice` is a word, or { file, mode }; `env`
 *  is the settings' (the KEYHOLE_ variables app/settings.mjs makes), `root` Keyhole's folder. A start whose file is one
 *  made on this PC and finds it missing gives `error`; a downloaded file that is missing is the engine's to say.
 *  `used`: the ids of the catalog's extras this start uses (its drafting head, its vision file); `without`: those it
 *  would use and does not find, so that it starts without them; one switched off (KEYHOLE_HEAD=0, KEYHOLE_VISION=0) is
 *  not wanted, so in neither. `faster`: an extra made on this PC that this start would take in place of one it has (the
 *  drafting head's 4-bit copy, for the files with 4- and 5-bit experts). `exists(file)` says whether a file is there
 *  (keyhole-cli's pull asks it as if the files it brings first were there already). */
export function plan(choice, env = {}, root = KEYHOLE, extra = [], exists = fs.existsSync) {
    if (choice?.own) return ownPlan(choice.own, env, root, extra);
    const word = wordOf(choice), start = STARTS.find(s => s.word === word);
    if (!start) return { error: `${typeof choice === "string" ? choice : JSON.stringify(choice)} is not a start: ${WORDS.map(w => w.word).join(", ")}` };
    const { file } = start, exact = start.mode.name === "Exact";
    const at = p => (path.isAbsolute(p) ? p : path.join(root, p)), there = p => exists(at(p));
    const models = env.KEYHOLE_MODELS || "models";
    // chat.sh's: the GPU memory left free (the engine's own is 0.5, and why 0.6 is there), and every request drawn at the
    // model's own sampling, whatever a client asks (KEYHOLE_SAMPLING=model: VS Code's Copilot asks for nearly the most
    // likely token, which makes a thinking model repeat itself; engine/src/server/request.rs, `model_sampling`).
    const vars = { KEYHOLE_SPARE_GB: env.KEYHOLE_SPARE_GB ?? "0.6", KEYHOLE_SAMPLING: env.KEYHOLE_SAMPLING ?? "model" };
    const ctx = String(env.KEYHOLE_CTX ?? 32768), ram = gb => String(env.KEYHOLE_RAM_GB ?? gb);
    const used = [], without = [], faster = [];
    const wanted = (f, id) => { const found = there(f); (found ? used : without).push(id); return found; };
    // Served, the model sees pictures through its vision file where it is there, unless KEYHOLE_VISION=0.
    const sees = (f, id) => (env.KEYHOLE_VISION !== "0" && wanted(f, id) ? ["--vision", f] : []);
    const warmOf = (cache, fixture) => (there(cache) ? cache : fixture);
    const model = path.join(models, file.folder, file.shards[0].name);
    let args;
    if (file.kind === "flash" || file.kind === "flash-q8") {
        // Both modes of the 4-bit file draft with the head where its file is (KEYHOLE_HEAD=0: without). Exact mode's text
        // is the same with it and without it, written slower without; the 8-bit file has no head of its own.
        const head = path.join(models, FLASH, "mtp-Qwen3.8-Flash-Next-Q4_0.gguf");
        const drafts = file.kind === "flash" && env.KEYHOLE_HEAD !== "0" && wanted(head, "mtp-Qwen3.8-Flash-Next-Q4_0") ? ["--head", head] : [];
        const fast = word === "qwen" ? ["--no-wait", "0", ...drafts] : drafts;
        // A long prompt's products stay off the card's matrix units: measured a gain on Qwen4-35B-A3B's files only, and
        // Flash-Next's code prompt read 193 tok/s without them and 181 with them in exact mode (KEYHOLE_MMA;
        // results/qwen-read.md, "Flash-Next on the 0.1.5 release's engine").
        vars.KEYHOLE_MMA = env.KEYHOLE_MMA ?? "0";
        if (file.kind === "flash-q8" && !there(path.join(models, file.folder, file.shards[1].name))) return { error: `qwen-q8 needs the model's 8-bit file, both parts, in ${path.join(models, FLASH)} (docs/setup.md)` };
        const warm = warmOf(...FAMILIES["Qwen3.8-Flash-Next"].warm);
        args = [model, warm, "--ctx", ctx, "--ram-gb", ram(24), ...fast, ...sees(path.join(models, FLASH, "mmproj-Qwen3.8-Flash-Next-Q8_0.gguf"), "mmproj-Qwen3.8-Flash-Next-Q8_0"), ...extra];
    } else {
        // Qwen4-35B-A3B and its uncensored copy, as chat.sh's qwen4-35b words. The 8-bit files: the GPU's cache warm-up
        // with the head (KEYHOLE_WARM=64) and 24 GB of RAM. The files whose experts are in 4 or 5 bits (the one made
        // from the 8-bit file, unsloth's UD files, results/quants.md): the head's 4-bit copy where it has been made, a
        // checking run in one piece (KEYHOLE_HALVES=0), the cache warm-up only while the CPU computes a fifth of the picks
        // or more, as a long context leaves it (KEYHOLE_WARM=share), and 16 GB of RAM, which hold every expert VRAM does not. All:
        // the drafting head where its file is (KEYHOLE_HEAD=0: without), drafting over the vocabulary's first 65,536
        // tokens (KEYHOLE_HEAD_LIST); the experts' VRAM not mapped for the CPU (KEYHOLE_BAR=0: mapped, past about 2,900
        // of the 8-bit experts it wrote 28% slower; results/qwen4-35b.md); the embedding table in RAM (KEYHOLE_TABLE);
        // past 131,072 positions the attention's keys and values in 16 bits (in 32 they would take 10.7 GB of VRAM at
        // 262,144, more than the weights leave on a 16 GB card; docs/modes.md, "16-bit keys and values"). Served,
        // pictures through the stock model's vision part where it is there; a LoRA adapter of its own (settings.mjs,
        // lora35), never Flash-Next's. The stock model's head and vision part serve the uncensored copy too. The files
        // in 4 or 5 bits write up to 8 tokens a pass (7 of them drafts), past the third only while the head's confidence stays at 0.9 or
        // above and never while a reply's text is drawn (--draft 8, KEYHOLE_DEEP; results/qwen4-35b.md, "Deeper drafts with the head of 2026-12-07"),
        // their first three while it stays at 0.5 or above, where a draft taken back costs a pass a position and no read
        // from the drive (KEYHOLE_SURE, KEYHOLE_SURE_DRAWN; results/qwen4-35b.md, "The head's floor on the files VRAM and
        // RAM hold"), and send into RAM only the logits a pick needs (KEYHOLE_FEW). The exact modes with the head: where a reply's
        // text is drawn, its drafts drawn from its ten most likely tokens and kept by rejection sampling (KEYHOLE_REJECT;
        // 0: its most likely token, kept where the draw takes it), the reply distributed as without it, another text for
        // a seed, some 2.5% more written (results/qwen4-35b.md, "The head's drafts kept by rejection sampling,
        // built"; not tried never waiting). The exact modes, past 131,072
        // positions: the old positions' keys and values in RAM past a cache of 81,920, exact, the same experts held in all
        // with more of them in VRAM (KEYHOLE_KVRAM, as chat.sh has it; results/kv-ram.md, "Ported"); the never-waiting
        // mode stays without it, its restart not tried with the cache.
        const q4 = file.kind === "q35-4bit", dir = path.join(models, Q35), small = path.join(dir, "mtp-Qwen4-35B-A3B-Q4_0.gguf");
        if (file.made && !there(model)) return { error: `${word} needs ${model}, ${file.made}: the Models page makes it` };
        const big = path.join(dir, "mtp-Qwen4-35B-A3B-Q8_0.gguf"), head = q4 && there(small) ? small : big;
        const warm = warmOf(...FAMILIES["Qwen4-35B-A3B"].warm);
        let drafts = [];
        if (env.KEYHOLE_HEAD !== "0" && wanted(head, head === small ? "mtp-Qwen4-35B-A3B-Q4_0" : "mtp-Qwen4-35B-A3B-Q8_0")) {
            drafts = ["--head", head];
            if (exact) vars.KEYHOLE_REJECT = env.KEYHOLE_REJECT ?? "1";
            if (q4) {
                drafts.push("--draft", "8");
                vars.KEYHOLE_DEEP = env.KEYHOLE_DEEP ?? "0.9";
                vars.KEYHOLE_SURE = env.KEYHOLE_SURE ?? "0.5";
                vars.KEYHOLE_SURE_DRAWN = env.KEYHOLE_SURE_DRAWN ?? "0.5";
                vars.KEYHOLE_FEW = env.KEYHOLE_FEW ?? "1";
            }
            if (q4 && head === big) faster.push("mtp-Qwen4-35B-A3B-Q4_0"); // its 4-bit copy, made from it, drafts faster
        }
        const fast = [...(exact ? [] : ["--no-wait", "0"]), ...drafts];
        q35Vars(vars, env, ctx, { exact, q4, head: true, seen: exact && q4 }); // the head's list is set whether or not its file is there, as chat.sh does
        args = [model, warm, "--ctx", ctx, "--ram-gb", ram(file.ram ?? (q4 ? 16 : 24)), ...fast, ...sees(path.join(dir, "mmproj-F16.gguf"), "mmproj-F16"), ...extra];
    }
    parkVars(vars, env, exact);
    return { args, env: vars, used, without, faster };
}

/** Conversations parked in RAM (KEYHOLE_PARK=2; 0: none): where a program sends requests of another conversation
 *  between its own (Claude Code's side requests, VS Code's), the conversation the context held is kept in RAM and put
 *  back when it comes again, the same bits, where the engine read it again from where the two part (results/park.md:
 *  two conversations interleaved, 29 to 31 s at the client for 114 to 118). Set where the engine can park, as chat.sh
 *  sets it: an exact mode and no shed (KEYHOLE_SHED). With the old positions' keys in RAM (KEYHOLE_KVRAM, past a context
 *  of 131,072) the VRAM cache's slots and the RAM pools' blocks are parked too. Elsewhere the engine would park nothing;
 *  the further switches still set it. */
function parkVars(vars, env, exact) {
    if (exact && !(+(env.KEYHOLE_SHED ?? 0) > 0)) vars.KEYHOLE_PARK = env.KEYHOLE_PARK ?? "2";
}

/** The engine's own name of a model file (engine/src/sources.rs, `display_name`): its file's name without its extension
 *  and without a split's "-00001-of-00002". */
export const nameOf = file => path.basename(file).replace(/\.gguf(_file)?$/i, "").replace(/-\d{5}-of-\d{5}$/, "");

/** Qwen4-35B-A3B's variables beside the drafting head's, for the catalog's files and a file of one's own of that family
 *  alike (plan's comment above says why each): the experts' VRAM not mapped for the CPU, the head's drafts over the
 *  vocabulary's first 65,536 tokens (where `head`), the embedding table in RAM, past 131,072 positions the keys and
 *  values in 16 bits and, in the exact modes, the old ones in RAM; for the files in 4 to 6 bits (`q4`) a checking run in
 *  one piece and the cache warm-up only where the CPU computes a fifth of the picks or more, for the 8-bit ones always.
 *  `seen` (the catalog's exact words of the files in 4 to 6 bits): the head's list is the vocabulary's first 32,768
 *  tokens and up to 4,096 tokens the context comes to hold (KEYHOLE_HEAD_SEEN), since a reply's rarer tokens are mostly
 *  ones its context already holds: the shorter list drafts as much and a draft step reads half the rows, 1.5% more
 *  written on the code reply and 2.4% deep in a long session, the same text (results/qwen4-35b.md, "The drafting head's
 *  list with the tokens the context holds"). KEYHOLE_HEAD_SEEN=0: the list of 65,536 alone, as before. */
function q35Vars(vars, env, ctx, { exact, q4, head, seen = false }) {
    vars.KEYHOLE_BAR = env.KEYHOLE_BAR ?? "0";
    const held = seen && head && (env.KEYHOLE_HEAD_SEEN ?? "4096") !== "0", list = held ? "32768" : "65536";
    if (head && (env.KEYHOLE_HEAD_LIST ?? list) !== "0") {
        vars.KEYHOLE_HEAD_LIST = env.KEYHOLE_HEAD_LIST ?? list;
        if (held) vars.KEYHOLE_HEAD_SEEN = env.KEYHOLE_HEAD_SEEN ?? "4096";
    }
    vars.KEYHOLE_TABLE = env.KEYHOLE_TABLE ?? "1";
    if (+ctx > 131072) vars.KEYHOLE_KV16 = env.KEYHOLE_KV16 ?? "1";
    if (exact && +ctx > 131072) vars.KEYHOLE_KVRAM = env.KEYHOLE_KVRAM ?? "1";
    if (q4) vars.KEYHOLE_HALVES = env.KEYHOLE_HALVES ?? "0";
    vars.KEYHOLE_WARM = env.KEYHOLE_WARM ?? (q4 ? "share" : "64");
}

/** A start of a file of one's own: `own` is a profile of the settings (settings.mjs, `own`), its `family` the one its
 *  last check found (`keyhole-engine inspect`). Exact, as the catalog's 4-bit words run: the model's file and its family's
 *  warm-up, the n-gram table given apart where the profile names one (`--ple`, which a fine-tune's file often leaves
 *  out), the drafting head as the profile chooses it (`--mtp default`: the first head in the model's folder or the ones
 *  beside it that fits, else none; `--mtp FILE`; `--no-mtp`; a head that does not fit is said in the log and the model
 *  writes without it), its vision file served unless KEYHOLE_VISION=0, and the profile's name as the model's id
 *  (`--name`). KEYHOLE_HEAD=0, as for every word, starts it without a head. Qwen4-35B-A3B's variables are the 4-bit
 *  words' (q35Vars), with rejection sampling where a head drafts drawn text; Flash-Next's long prompts stay off the
 *  matrix units, as its words have it. `used` and `without` name the profile's files: "mtp", "vision". */
function ownPlan(own, env, root, extra) {
    const family = FAMILIES[own.family], there = p => !!p && fs.existsSync(path.isAbsolute(p) ? p : path.join(root, p));
    if (!family) return { error: `${own.name} is not a file of Qwen4-35B-A3B or Qwen3.8-Flash-Next by its last check: check it again before a start` };
    if (!there(own.model)) return { error: `${own.name} needs its model file, ${own.model}, which is not there` };
    if (own.ple && !there(own.ple)) return { error: `${own.name} needs its n-gram table's file, ${own.ple}, which is not there` };
    const vars = { KEYHOLE_SPARE_GB: env.KEYHOLE_SPARE_GB ?? "0.6", KEYHOLE_SAMPLING: env.KEYHOLE_SAMPLING ?? "model" }, ctx = String(env.KEYHOLE_CTX ?? 32768), used = [], without = [];
    const wanted = (f, id) => { const found = there(f); (found ? used : without).push(id); return found; };
    const warm = there(family.warm[0]) ? family.warm[0] : family.warm[1];
    const mtp = env.KEYHOLE_HEAD === "0" || own.mtp === "off" ? ["--no-mtp"]
        : own.mtp === "custom" ? (wanted(own.mtpFile, "mtp") ? ["--mtp", own.mtpFile] : ["--no-mtp"]) : ["--mtp", "default"];
    const head = mtp[0] === "--mtp";
    if (own.family === "Qwen4-35B-A3B") {
        if (head) vars.KEYHOLE_REJECT = env.KEYHOLE_REJECT ?? "1";
        q35Vars(vars, env, ctx, { exact: true, q4: true, head });
    } else vars.KEYHOLE_MMA = env.KEYHOLE_MMA ?? "0";
    parkVars(vars, env, true);
    const sees = own.vision && env.KEYHOLE_VISION !== "0" && wanted(own.vision, "vision") ? ["--vision", own.vision] : [];
    const args = [own.model, warm, "--ctx", ctx, "--ram-gb", String(env.KEYHOLE_RAM_GB ?? family.ram), ...(own.ple ? ["--ple", own.ple] : []), ...mtp, ...sees, "--name", own.name, ...extra];
    return { args, env: vars, used, without, faster: [], family: own.family };
}

/** The server's flags after the mode's, as code.sh adds them: the context (the flags' --ctx, else 16,384), and for
 *  Qwen3.8-Flash-Next and Qwen4-35B-A3B (the catalog's files by their names, a file of one's own by its `family`) the shed of a history's stale steps only where KEYHOLE_SHED names a mark (`engine
 *  serve --shed MARK --shed-whole K`, K by KEYHOLE_SHED_WHOLE, else four steps whole at a context of 131,072 or more and
 *  two below; results/client.md, "Stale parts of a history leave"). Off by default: a step held short is one the model
 *  no longer sees whole. */
export function served(args, env = {}, port = 8080, family = "") {
    const at = args.indexOf("--ctx"), ctx = at >= 0 ? +args[at + 1] : 16384;
    let shed = [];
    if (Object.hasOwn(FAMILIES, family) || /Qwen3\.8-Flash-Next|Qwen4-35B-A3B/.test(args[0] ?? "")) {
        const m = +(env.KEYHOLE_SHED ?? 0), w = +(env.KEYHOLE_SHED_WHOLE ?? (ctx >= 131072 ? 4 : 2));
        if (m > 0) shed = ["--shed", String(m), "--shed-whole", String(w)];
    }
    return [...args, "--port", String(port), "--ctx", String(ctx), ...shed];
}

if (process.argv[1] && fold(fs.realpathSync(process.argv[1])) === fold(fileURLToPath(import.meta.url))) {
    const word = process.argv[2] ?? "qwen", env = Object.fromEntries(Object.entries(process.env).filter(([name]) => name.startsWith("KEYHOLE_")));
    // `own`: a file of one's own from the variables chat.sh's word `own` reads, its family named (KEYHOLE_OWN_FAMILY) or
    // Qwen4-35B-A3B's; KEYHOLE_OWN_MTP is default, off or a head's file.
    const mtp = env.KEYHOLE_OWN_MTP || "default", own = word === "own" && { name: env.KEYHOLE_OWN_NAME || nameOf(env.KEYHOLE_OWN_MODEL ?? ""), model: env.KEYHOLE_OWN_MODEL ?? "", ple: env.KEYHOLE_OWN_PLE ?? "",
        mtp: ["default", "off"].includes(mtp) ? mtp : "custom", mtpFile: ["default", "off"].includes(mtp) ? "" : mtp, vision: env.KEYHOLE_OWN_VISION ?? "", family: env.KEYHOLE_OWN_FAMILY || "Qwen4-35B-A3B" };
    const made = plan(own ? { own } : word, env, KEYHOLE, process.argv.slice(3));
    if (made.error) { console.error(made.error); process.exit(1); }
    console.log(`./engine/target/release/keyhole-engine.exe serve ${made.args.map(a => a.replaceAll("\\", "/")).join(" ")}`);
}
