// The engine's Messages API as the host uses it: a request, the engine's refusal in its own words, a count of a
// prompt, the events of a streamed reply, and what the engine says of a shed.
import { DECLARED } from "../tools/index.mjs";

/** What the engine says of a shed, in a count's answer or in a reply's usage (their member `keyhole_shed`), or
 *  null. Started with `--shed`, the engine makes room by itself: where a prompt has grown past its mark it holds
 *  the conversation's older steps in a short form from then on, and reads again what follows them. The host
 *  turns nothing on for that and changes no message: it shows what the engine reports. `steps`: how many steps
 *  this request put into the short form; `from` and `to`: the prompt's tokens without this shed, and with it. */
export function shed(said) {
    const { steps, from, to } = said?.keyhole_shed ?? {};
    return Number(to) < Number(from) ? { steps: Number(steps) || 0, from: Number(from), to: Number(to) } : null;
}

/** The events of a streamed reply. */
export async function* events(body) {
    const decoder = new TextDecoder();
    let held = "";
    for await (const chunk of body) {
        held += decoder.decode(chunk, { stream: true });
        for (let end; (end = held.indexOf("\n\n")) >= 0; held = held.slice(end + 2)) {
            const data = held.slice(0, end).split("\n").find(line => line.startsWith("data: "));
            if (data) yield JSON.parse(data.slice(6));
        }
    }
}

/** The engine's calls for the host's state `h` (start.mjs), at the engine's address of the moment. */
export function link(h) {
    // Node's fetch names no Origin, and the engine refuses a request that names one.
    const post = (route, body, signal) => fetch(new URL(route, h.engine), { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal });
    const refusal = async res => { const said = await res.text(); try { return JSON.parse(said).error.message; } catch { return `the engine answered ${res.status}`; } };
    // The same bytes in every request of a session: the engine keeps its context only as far as a prompt starts as the last one did.
    // The MCP servers add their words to the system text and their tools after the host's own (mcp-link.mjs), the same
    // from one message to the next while the servers and their lists stay as they are. The tool
    // Show is offered while the app's setting lets the model open the preview (start.mjs, `showing`), Skill while
    // the app's setting lets the model pick skills (`picking`), and Look where the model sees pictures and the host has a
    // browser to look with (`looking`): the same for as long as one engine runs.
    const tools = () => DECLARED.filter(t => (t.name !== "Show" || h.showing?.() !== false) && (t.name !== "Skill" || h.picking?.() === true) && (t.name !== "Look" || h.looking?.() === true));
    const base = () => ({ model: "keyhole", system: h.mcp?.offer ? `${h.system}\n\n${h.mcp.offer.instructions}` : h.system,
        tools: h.mcp?.offer ? [...tools(), ...h.mcp.offer.declared] : tools(), messages: h.chat.messages, output_config: { effort: h.opts.effort } });
    async function count(signal) {
        const res = await post("/v1/messages/count_tokens", base(), signal);
        if (!res.ok) throw new Error(await refusal(res));
        const said = await res.json();
        return { held: said.input_tokens, made: shed(said) }; // the prompt as the engine will hold it: after its shed, if this request is one that sheds
    }
    return { post, refusal, base, count };
}
