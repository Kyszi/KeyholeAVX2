// The page's side of a host for the checks that need no browser (host.mjs, look.mjs): the state the page would hold, the
// page's calls, and a wait.
import assert from "node:assert";
import { apply, call, empty, listen } from "../web/state.js";

export const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

/** The page's side of a host, without a browser: the state the page would hold, the page's calls, and a wait; `shows`:
 *  what the model's tool Show gave the page to put beside the chat, in order. */
export async function page(host) {
    const state = empty(), stop = new AbortController(), shows = [];
    listen(host.url, host.token, e => { if (e.type === "show") shows.push(e.show); apply(state, e); }, stop.signal).catch(() => {});
    const until = async (test, what) => {
        for (let i = 0; i < 600; i++, await sleep(20)) if (test(state)) return;
        throw new Error("waited in vain for " + what + ": " + JSON.stringify(state.chat.items.slice(-2)).slice(0, 600));
    };
    const post = (route, body) => call(host.url, host.token, route, body);
    const items = () => state.chat.items, last = () => state.chat.items.at(-1);
    /** Sends a message and waits for the turn's end; `answers` are given, in their order, to the questions it asks. */
    const turn = async (text, answers = [], more = {}) => {
        const from = items().length;
        assert.deepStrictEqual(await post("/api/send", { text, ...more }), { status: 200 });
        for (const choice of answers) {
            await until(s => s.chat.items.slice(from).some(i => i.state === "asking"), "a question");
            const asking = items().slice(from).find(i => i.state === "asking");
            assert.strictEqual((await post("/api/answer", { id: asking.id, choice })).status, 200);
            await until(s => !s.chat.items.includes(asking) || asking.state !== "asking", "the answer to be taken");
        }
        await until(s => s.chat.items.length > from && !s.busy, "the turn's end");
        return items().slice(from);
    };
    await until(s => s.status.ready, "the engine to answer");
    return { state, post, until, items, last, turn, shows, close: () => stop.abort() };
}
