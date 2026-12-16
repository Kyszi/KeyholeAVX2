// How much of a file or of a web page one call gives. The base sizes (read.mjs: 400 lines or 16,000 characters, about
// 4,500 tokens; web.mjs: 6,000 characters) were set for an engine that reads a tool's result at about 100 tokens a
// second into a context of 32,768 tokens. An engine that reads ten times as fast into a context eight times as long
// was given the same: in one recorded session the model read the first 6,000 characters of each of five pages of 24,000
// to 99,000 and went on without the rest, which would have been 4 to 17 calls a page.
// `scale` says how many times the base a call gives now: as the context is longer than 32,768 tokens, and as this
// engine reads faster than 250 tokens a second (at the base that is 18 s of reading for a full Read, and it stays about
// that), whichever says less; at least 1, at most MOST, in halves. The tools' descriptions name no size, so that they
// are the same bytes whatever it is: a result that is cut says where the next part begins.

export const MOST = 5;

/** How many times the base sizes a call gives, for a context of `ctx` tokens and an engine that has read `rate` tokens a
 *  second in this session (the engine's log: all the tokens its requests read over the seconds they took); 1 where no
 *  rate is known yet. */
export function scale(ctx, rate) {
    const by = Math.min((Number(ctx) || 0) / 32768, (Number(rate) || 0) / 250);
    return Math.min(MOST, Math.max(1, Math.floor(by * 2) / 2));
}
