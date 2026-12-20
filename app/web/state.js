// What the page knows of the host, and how the host's stream of events changes it. The page, the host's
// self-check and the scripted client (app/tests/e2e.mjs) all read the stream through this file, so that what is
// checked is what the page does. It runs in a browser and in Node alike.

/** The state before the host has said anything. */
export const empty = () => ({ chat: { id: "", title: "", folder: "", items: [] }, busy: false, allow: false, folder: "", wide: "", effort: "", status: {}, turn: null, chats: [], files: null, preview: "", network: false, version: "" });

/** One event of the host's applied to the state. Gives the number of the item it touched, if it touched one.
 *  `turn` is the turn the status line tells (host.mjs, `turnView`): null before the conversation's first. */
export function apply(state, e) {
    const item = state.chat.items[e.n];
    if (e.type === "state") Object.assign(state, e);
    else if (e.type === "item") state.chat.items[e.n] = e.item;
    else if (e.type === "delta") item[e.key] += e.text;
    else if (e.type === "patch") for (const [key, value] of Object.entries(e.patch)) if (value == null) delete item[key]; else item[key] = value;
    else if (e.type === "hw") { if (state.app) Object.assign(state.app, { hw: e.hw, usage: e.usage }); } // the engine's figures, twice a second (app.mjs)
    else state[e.type] = e[e.type]; // busy, allow, status, chats, files, changed, show, network
    return e.n;
}

/** A call to the host: the token goes as a header, which a page of another site cannot send without asking first. A
 *  host that does not answer gives the status 0 and says so, as a refusal does, so that every caller can say why. */
export async function call(base, token, route, body) {
    let res;
    try { res = await fetch(base + route, { method: "POST", headers: { authorization: "Bearer " + token, "content-type": "application/json" }, body: JSON.stringify(body ?? {}) }); }
    catch { return { status: 0, error: "Keyhole's host does not answer" }; }
    return { status: res.status, ...(await res.json().catch(() => ({}))) };
}

/** The host's events, each given to `on` as it comes, until the stream ends (the host has quit) or `signal` stops it. A
 *  blank line is no event: the host sends them on Linux (host/tell.mjs). */
export async function listen(base, token, on, signal) {
    const res = await fetch(base + "/api/events", { headers: { authorization: "Bearer " + token }, signal });
    if (!res.ok) throw new Error("the host answered " + res.status);
    const decoder = new TextDecoder();
    let held = "";
    for (const reader = res.body.getReader(); ;) {
        const { done, value } = await reader.read();
        if (done) return;
        held += decoder.decode(value, { stream: true });
        for (let end; (end = held.indexOf("\n")) >= 0; held = held.slice(end + 1)) if (end) on(JSON.parse(held.slice(0, end)));
    }
}
