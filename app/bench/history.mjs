// "Measure this PC"'s results kept on this PC (app/bench.mjs): each measurement's date, the app's version, the file, the
// GPU and its driver, the numbers and the verdict's limit, in a file of the app's data folder (benchmarks.json, beside the
// settings), so that the card says what the last one gave and what changed since: a driver or an update of the app that
// moved the speed shows at once. Numbers only: no path and no name of the person's. The newest 200 are kept.
import fs from "node:fs";
import path from "node:path";

export const MOST = 200;

/** The results kept in `file` (null: none kept, nothing written): `all()` oldest first, `last(word)` the newest of that
 *  start's, `add(entry)` one more. A file that cannot be read or is damaged is taken as empty, and written anew. */
export function history(file) {
    const all = () => {
        if (!file) return [];
        try {
            const kept = JSON.parse(fs.readFileSync(file, "utf8"));
            return Array.isArray(kept) ? kept.filter(e => e && typeof e === "object" && typeof e.word === "string" && e.got) : [];
        } catch { return []; }
    };
    return {
        all,
        last: word => all().filter(e => e.word === word).at(-1) ?? null,
        add(entry) {
            if (!file) return;
            const next = [...all(), entry].slice(-MOST);
            fs.mkdirSync(path.dirname(file), { recursive: true });
            fs.writeFileSync(file + ".part", JSON.stringify(next, null, 1));
            fs.renameSync(file + ".part", file);
        },
    };
}

/** What changed from `before` (a kept result) to `now` (this one): the writing's change as a share (null where either has
 *  none), and the driver's and the app's versions where they differ ({ from, to }). */
export function since(now, before) {
    if (!before) return null;
    const a = before.got?.writing, b = now.got?.writing;
    const differ = key => (before[key] && now[key] && before[key] !== now[key] ? { from: before[key], to: now[key] } : null);
    return { writing: a > 0 && b > 0 ? b / a - 1 : null, driver: differ("driver"), version: differ("version") };
}
