// Which kernel shapes an engine's load took, as its own lines say it (engine/src/qwen4/open.rs and crate::tune: the load
// prints its tune's line, or the line that says a tune could matter, and nothing for a card family's built-in set or a
// file a tune does not cover), for the report of "Measure this PC" (app/bench.mjs): shared numbers compare only where the
// shapes behind them are known.

/** The switches that give a part of the shapes each (crate::tune, SWITCHES): with all three set, or with the tune file
 *  left out (KEYHOLE_TUNED=0), the load says nothing of a tune. */
const SWITCHES = ["KEYHOLE_STEP_SHAPES", "KEYHOLE_READ_SHAPES", "KEYHOLE_KQ_SHAPE"];

/** The shapes of a load from what it printed (`text`) and the variables it ran with (`env`): `state` (tuned, checked,
 *  unverified, none or built-in, the words of /health; "switches" where the switches gave every part, "off" where the
 *  tune file was left out; null for another line of the engine's on a tune, which `words` gives as it is) and `words`,
 *  the report's. */
export function shapesOf(text, env = {}) {
    const said = String(text ?? "");
    const tuned = said.match(/^\s*tune: this card's own kernel shapes, tuned (\S+) \(([^;)]*)/m);
    if (tuned) return { state: "tuned", words: `this card's own, tuned ${tuned[1]} (${tuned[2]})` };
    const checked = said.match(/^\s*tune: the defaults are best on this card, checked (\S+)/m);
    if (checked) return { state: "checked", words: `the defaults, which a tune on ${checked[1]} found best on this card` };
    const none = said.match(/^tune: this card \((.*)\) has no tuned kernel shapes for this model/m);
    if (none) return { state: "none", words: "the defaults (its maker's set, or the kernels as built): no tune of this card, and no built-in set of its family" };
    const driver = said.match(/^tune: (the driver changed since this card was tuned \([^)]*\))/m);
    if (driver) return { state: "unverified", words: `the defaults: ${driver[1]}` };
    const other = said.match(/^tune: (.*?)(?:: the defaults run|;|$)/m);
    if (other) return { state: null, words: `the defaults: ${other[1]}` };
    if (SWITCHES.every(name => env[name] != null)) return { state: "switches", words: `the switches' (${SWITCHES.map(name => `${name}=${env[name]}`).join(", ")})` };
    if (env.KEYHOLE_TUNED === "0") return { state: "off", words: "the defaults, the tune file left out (KEYHOLE_TUNED=0)" };
    return { state: "built-in", words: "built in (the card family's set, or the engine's own where a tune does not cover the file)" };
}
