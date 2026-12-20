// What to do after an engine ended by itself, from its log's last words (app.mjs, `lastWords`): the causes seen on the
// PCs the engine has run on, each with what a person can change, in the app's words. The log's own words stay shown under
// the advice, as they are. Words that match no cause give no advice: the log is then the place to look (the Start page
// offers it).
import os from "node:os";

const GB = 1e9, GIB = 2 ** 30;
/** A figure of GB in steps of half a GB, down. */
const half = gb => Math.floor(gb * 2) / 2;

/** Each known cause: its test on the words, and what to do, given what the start was (`at`: `settings`, the app's;
 *  `pc`, this PC's parts, pc.mjs; `file`, the catalog's file of the start, or none; `load`, the load's figures where the
 *  engine said them, engine/load.mjs). */
export const CAUSES = [
    {
        cause: "vram",
        // wgpu's own words, Vulkan's, and the engine's where the context's keys and values do not fit (qwen4/open.rs).
        test: /Not enough memory left|OUT_OF_DEVICE_MEMORY|OutOfDeviceMemory|out of device memory|VRAM has no room|no room in VRAM/i,
        says: ({ settings, pc, file, load }) => {
            // 1 GB under what the experts took of VRAM: this load's count where it got that far, else the records' load on a
            // 16 GB card scaled to this card, else the cap set.
            const card = pc?.gpu?.integrated ? null : pc?.gpu?.bytes, slot = file?.fit?.mean ?? file?.fit?.slot; // an expert's bytes in VRAM
            const took = settings?.vramGb ?? (load?.vram && slot ? (load.vram * slot) / GB : card && slot && file.fit.vram ? (file.fit.vram * slot + card - 16 * GIB) / GB : null);
            const to = took ? Math.max(1, half(took - 1)) : null;
            return "The GPU ran out of memory. "
                + (to ? `Lower "VRAM for experts" to ${to} GB under Settings, or choose a shorter context, ` : `Set "VRAM for experts" under Settings 1 GB under what the experts took, or choose a shorter context, `)
                + "close the programs that use the GPU (a browser, a game, another model), and start again.";
        },
    },
    {
        cause: "lost",
        test: /ERROR_DEVICE_LOST|DeviceLost|device (?:is |was )?lost|stopped answering/i,
        says: () => "The GPU's driver reset the GPU while the engine ran, and the engine lost it: nothing is wrong with the model's files. "
            + "Start again. If it happens again at the same point, update the GPU's driver, and close what else uses the GPU.",
    },
    {
        cause: "ram",
        // The engine's own words where RAM holds too few experts, Rust's where an allocation failed, and the systems'.
        test: /RAM for \d+ experts is too little|memory allocation of \d+ bytes failed|ENOMEM|Cannot allocate memory|out of memory|could not lock/i,
        says: ({ settings }) => {
            const free = Math.floor(os.freemem() / GB), set = settings?.ramGb;
            const to = Math.max(8, Math.min(set ? set - 2 : free - 2, free - 2));
            return `This PC did not give the engine the RAM it needed. Set "RAM for experts" to ${to} GB under Settings${set ? ` (it is ${set} GB now)` : ""}, or close programs that hold RAM, and start again.`;
        },
    },
    {
        cause: "file",
        // A model file, a warm-up trace, a drafting head or a vision file that is not what the start takes (qwen4/open.rs,
        // tokenizer.rs, the GGUF reader): the engine names the file.
        test: /trace is from another model|the model file has no|of another shape|not a GGUF|is not a qwen4exp|another model's vision file|its rows are \d+ wide|pre-tokenizer|tokenizer\.ggml|special token|<\|im_start\|>|n-gram table|cut short|truncated|unexpected end of file|bad magic/i,
        says: () => "A file the start reads is not the model's, or is damaged. On the Models page, Check reads a file's SHA-256 and says whether it is whole; "
            + "download it again where it is not. A model of one's own: Check under \"Use own model\" names the file.",
    },
    {
        cause: "vulkan",
        test: /no (?:suitable )?(?:Vulkan|adapter|GPU)|Vulkan loader|libvulkan|ERROR_INCOMPATIBLE_DRIVER|ERROR_INITIALIZATION_FAILED|no GPU (?:was )?found/i,
        says: () => process.platform === "linux"
            ? "No Vulkan GPU was found. Install the GPU's Vulkan driver and the Vulkan loader (libvulkan1 and mesa-vulkan-drivers on Debian and Ubuntu), put your user in the render group, log in again, and start again."
            : "No Vulkan GPU was found. Install or update the GPU's driver (AMD's, NVIDIA's or Intel's own), and start again.",
    },
    {
        cause: "missing",
        test: /cannot find the (?:path|file) specified|No such file or directory|os error [23]\)/i,
        says: () => "A file the start names is not there: a model file moved or deleted, or a drive not plugged in. The Models page lists the files that are here.",
    },
    {
        cause: "switch",
        test: /\bKEYHOLE_[A-Z0-9_]+\b/,
        says: () => "A switch of the engine's has a value it does not take. Put the setting it names back to its default under Settings (Further switches among them), and start again.",
    },
];

/** What to do after an engine ended with `words`, by the first cause they match, or null. */
export function advice(words, at = {}) {
    const found = CAUSES.find(c => c.test.test(String(words ?? "")));
    return found ? { cause: found.cause, says: found.says(at) } : null;
}
