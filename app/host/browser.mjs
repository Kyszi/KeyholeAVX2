// A browser without a window, the host's own: this PC's Edge or Chrome, headless. The tool Look gets a page from it
// as the pictures the model reads (tools/look.mjs), and Show what the page it showed did as it loaded (tools/show.mjs).
// - It starts with the first call that needs it and ends IDLE_MS after the last one, and with the app: while it runs it
//   holds some hundred megabytes, beside an engine that has locked most of the PC's memory.
// - It is driven over a pipe of its own (--remote-debugging-pipe), not over a debugging port: nothing listens on this PC
//   for it, so no other program and no page can drive it, and what began to listen (tools/listening.mjs) does not name it.
//   It ends by itself when the pipe closes, as it does when the host ends.
// - It draws without the GPU (--disable-gpu), whose memory is the engine's, and with the switches that keep a page from
//   sending what no content security policy governs (window.mjs, PAGE_FLAGS).
// - Each page gets a context of its own that goes with the look: no cookie, storage or service worker of one page is
//   there for the next. Nothing is downloaded. Each start of the browser has a profile folder of its own, removed when
//   it has ended, so that two hosts never share one (a browser started on a profile in use hands its start to the one
//   that runs and ends); what a host that was killed left there is removed at the next start.
// - `closed`: a page of the folder while the preview's network is off. Its server's policy lets it load and send nothing
//   beyond that server (preview.mjs, CLOSED), and here the context's requests beyond this PC go to a proxy that is not
//   there (addresses of this PC are never proxied), which holds also where no policy does: a page that goes to another
//   address by itself (location = ...), a hint to connect early.
// - A page that has gone to another address than the one asked for (`within`: the address its own pages begin with) is
//   not looked at: `moved` says where it went.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { PAGE_FLAGS, appBrowser } from "./window.mjs";

const IDLE_MS = 90_000; // without a look, the browser ends
const START_MS = 20_000, LOAD_MS = 15_000, QUIET_MS = 4_000, STILL_MS = 300, LOOK_MS = 45_000; // its start; a page's load; its requests' end; how long none must run; a whole look
const LINES = 8, LONG = 300, HEAVY = 1e6; // the console's lines told, a line's characters, and the bytes above which a picture is taken as JPEG
const NOWHERE = "127.0.0.1:1"; // a proxy that is not there
const FLAGS = ["--headless=new", "--remote-debugging-pipe", "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-component-extensions-with-background-pages",
    "--disable-gpu", "--disable-sync", "--disable-background-networking", "--disable-component-update", "--no-pings", "--mute-audio", "--hide-scrollbars", ...PAGE_FLAGS];

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

/** The browser's debugging pipe as a way to send it commands and hear its events: messages of JSON, each ended by a
 *  zero byte. `send(method, params, session)`; `on(session, fn)` hears a session's events until `off(session)`. */
function wire(child) {
    const [, , , to, from] = child.stdio, waiting = new Map(), heard = new Map();
    let last = 0, held = "", over = null;
    const end = why => { over ??= new Error(why); for (const [, [, failed]] of waiting) failed(over); waiting.clear(); };
    from.setEncoding("utf8").on("data", chunk => {
        held += chunk;
        for (let cut; (cut = held.indexOf("\0")) >= 0; held = held.slice(cut + 1)) {
            let m;
            try { m = JSON.parse(held.slice(0, cut)); } catch { continue; }
            if (m.id) {
                const [done, failed] = waiting.get(m.id) ?? [];
                waiting.delete(m.id);
                if (done) m.error ? failed(new Error(m.error.message)) : done(m.result);
            } else heard.get(m.sessionId ?? "")?.(m.method, m.params ?? {});
        }
    });
    for (const pipe of [to, from]) pipe.on("error", () => end("the browser's pipe broke"));
    child.once("exit", () => end("the browser ended")).once("error", e => end(`the browser could not start: ${e.message}`));
    const send = (method, params = {}, sessionId) => new Promise((done, failed) => {
        if (over) return failed(over);
        waiting.set(++last, [done, failed]);
        to.write(JSON.stringify({ id: last, method, params, ...(sessionId && { sessionId }) }) + "\0");
    });
    return { send, on: (session, fn) => heard.set(session, fn), off: session => heard.delete(session) };
}

/** A line of the page's own words for the model: one line, of LONG characters at most. */
const line = words => { const text = String(words).replace(/\s+/g, " ").trim(); return text.length > LONG ? text.slice(0, LONG) + "…" : text; };

/** Whether a process of this id runs. */
const alive = pid => { try { process.kill(pid, 0); return true; } catch (e) { return e.code === "EPERM"; } };

/** The host's browser: `home` holds its profile folders, one a start, named by this process and the start
 *  (`PID-N`); `program` is this PC's Edge or Chrome. `there`: whether this PC has one. `look` is below; `end` ends it now. */
export function browser({ home, program = appBrowser(), idle = IDLE_MS, flags = [] }) {
    let live = null, uses = 0, timer = null, starts = 0; // the running browser (a promise of { child, send, on, off }); the looks in flight; the idle end

    function start() {
        // What hosts that have ended left: a host that was killed could not remove its browser's folder.
        let left = [];
        try { left = fs.readdirSync(home); } catch {}
        for (const name of left) { const pid = /^(\d+)-\d+$/.exec(name)?.[1]; if (pid && +pid !== process.pid && !alive(+pid)) fs.rm(path.join(home, name), { recursive: true, force: true }, () => {}); }
        const profile = path.join(home, `${process.pid}-${++starts}`);
        fs.mkdirSync(profile, { recursive: true });
        const child = spawn(program, [...FLAGS, ...flags, `--user-data-dir=${profile}`, "about:blank"], { stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"], windowsHide: true });
        const b = { child, ...wire(child) };
        // Its helpers hold files of the profile for a moment after it has ended: the folder is tried for some seconds.
        child.once("exit", () => { if (live === mine) live = null; fs.rm(profile, { recursive: true, force: true, maxRetries: 20, retryDelay: 300 }, () => {}); });
        const late = new Promise((resolve, reject) => setTimeout(() => reject(new Error("the browser did not start")), START_MS).unref());
        const mine = Promise.race([b.send("Browser.getVersion").then(() => b), late]).catch(e => { try { child.kill(); } catch {} if (live === mine) live = null; throw e; });
        return mine;
    }
    function end() {
        clearTimeout(timer);
        const was = live;
        live = null;
        was?.then(b => { b.send("Browser.close").catch(() => {}); setTimeout(() => { try { b.child.kill(); } catch {} }, 1500).unref(); }, () => {});
    }

    /** Loads `url` in a page `width` by `height` pixels and gives what came of it:
     *  - `pictures`: `screens` of them at the most (none where it is 0), each a screen of the page further down, the first
     *    at the page's top or where the element `selector` begins: { media_type, data (base64), top, bottom } in pixels
     *    down the page;
     *  - `height`: the page's, in pixels; `title`: its title;
     *  - `lines`: what went wrong as it loaded, in its own words, LINES at the most (what it threw, what it wrote to its
     *    console as an error, the files it could not load), and `more`, how many are left out;
     *  - `kept`: the sites its policy kept it from; `slow`: the seconds after which it had not loaded (`patience`, in ms;
     *    LOAD_MS unless given), or 0;
     *  - `moved`: where the page went, if it left `within` (then no picture); `missing`: no element matches `selector`. */
    async function look({ url, within, width, height, selector = "", screens = 1, closed = false, patience = LOAD_MS, signal }) {
        if (!program) throw new Error("this PC has no Edge or Chrome to look with");
        clearTimeout(timer);
        uses++;
        let b, context = "", session = "", stopped = null;
        const halt = new Promise((resolve, reject) => { stopped = reject; });
        halt.catch(() => {});
        const abort = () => stopped(new Error("stopped by the user"));
        const deadline = setTimeout(() => stopped(new Error(`the page took longer than ${LOOK_MS / 1000} s`)), LOOK_MS);
        signal?.addEventListener("abort", abort, { once: true });
        if (signal?.aborted) abort();
        try {
            b = await Promise.race([(live ??= start()), halt]);
            const ask = (method, params, sessionId) => Promise.race([b.send(method, params, sessionId), halt]);
            ({ browserContextId: context } = await ask("Target.createBrowserContext", { disposeOnDetach: true, ...(closed && { proxyServer: NOWHERE }) }));
            await ask("Browser.setDownloadBehavior", { behavior: "deny", browserContextId: context });
            const { targetId } = await ask("Target.createTarget", { url: "about:blank", browserContextId: context });
            ({ sessionId: session } = await ask("Target.attachToTarget", { targetId, flatten: true }));
            const page = (method, params) => ask(method, params, session);

            // What the page says of itself as it loads: its lines in their order, a load that failed among them by its
            // request (its answer's status may come after the word of its failure); the addresses that did not load; the
            // sites the page was kept from; its requests in flight, and their answers' statuses, by request.
            const said = [], bad = new Set(), kept = new Set(), asked = new Map(), answered = new Map();
            let loaded = false, stirred = Date.now(), went = "";
            const name = address => {
                if (address.startsWith(within)) return decodeURI(address.slice(within.length).split(/[?#]/)[0]) || "the page";
                try { const u = new URL(address); return u.host === new URL(url).host ? u.pathname : u.host + u.pathname; } catch { return address; }
            };
            const paged = address => !/^[a-z]+:\/\/[^/]+\/favicon\.ico$/i.test(address); // not the browser's own ask for the site's icon
            const site = address => { try { const u = new URL(address); if (/^(https?|wss?):$/.test(u.protocol)) kept.add(u.host); } catch {} };
            b.on(session, (method, p) => {
                if (method === "Page.loadEventFired") loaded = true;
                else if (method === "Page.javascriptDialogOpening") { said.push(`the page opened a dialog (${p.type}): ${p.message}`); b.send("Page.handleJavaScriptDialog", { accept: true }, session).catch(() => {}); }
                else if (method === "Network.requestWillBeSent") { asked.set(p.requestId, p.request.url); stirred = Date.now(); if (p.type === "Document" && p.frameId === targetId) went = p.request.url; }
                else if (method === "Network.responseReceived") { if (p.response.status >= 400 && paged(p.response.url)) { bad.add(p.response.url); said.push({ id: p.requestId, address: p.response.url, why: p.response.status }); } }
                else if (method === "Network.responseReceivedExtraInfo") answered.set(p.requestId, p.statusCode);
                else if (method === "Network.loadingFinished") { asked.delete(p.requestId); stirred = Date.now(); }
                else if (method === "Network.loadingFailed") {
                    const address = asked.get(p.requestId) ?? "";
                    asked.delete(p.requestId);
                    stirred = Date.now();
                    // A file that is not there is answered in plain text, which the browser keeps from a page of another
                    // origin (as every sandboxed page is) and tells as a block of its own: the answer's status says why.
                    if (p.blockedReason === "csp") site(address);
                    else if (!p.canceled && address && paged(address) && !bad.has(address)) { bad.add(address); said.push({ id: p.requestId, address, why: p.errorText }); }
                } else if (method === "Runtime.exceptionThrown") {
                    const d = p.exceptionDetails, at = d.url ? ` (${d.url.split("/").pop().split(/[?#]/)[0]}:${(d.lineNumber ?? 0) + 1})` : "";
                    said.push((d.exception?.description ?? d.text ?? "an error").split("\n")[0] + at);
                } else if (method === "Runtime.consoleAPICalled" && p.type === "error") said.push(p.args.map(a => a.value ?? a.description ?? a.type).join(" "));
                else if (method === "Log.entryAdded" && p.entry.level === "error" && p.entry.source !== "network") {
                    // A refusal of the page's policy names the address in quotes: the site is told, not the browser's sentence.
                    if (/Content Security Policy/i.test(p.entry.text)) site(/'((?:https?|wss?):\/\/[^']+)'/.exec(p.entry.text)?.[1] ?? "");
                    else said.push(p.entry.text);
                }
            });
            for (const part of ["Page", "Runtime", "Log", "Network"]) await page(part + ".enable");
            await page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
            const run = async expression => {
                const answer = await page("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
                if (answer.exceptionDetails) throw new Error(answer.exceptionDetails.exception?.description?.split("\n")[0] ?? answer.exceptionDetails.text);
                return answer.result.value;
            };

            const gone = await page("Page.navigate", { url });
            if (gone.errorText) throw new Error(`the page could not be loaded (${gone.errorText})`);
            for (const since = Date.now(); !loaded && Date.now() - since < patience;) await Promise.race([sleep(50), halt]);
            const slow = loaded ? 0 : Math.round(patience / 1000);
            // Its fonts, then its requests' end: none in flight for STILL_MS; both waited for QUIET_MS at the most (a page
            // may hold a request open for as long as it lives).
            const quiet = Date.now() + QUIET_MS;
            await Promise.race([run("document.fonts.ready.then(() => 0)").catch(() => 0), sleep(QUIET_MS), halt]);
            while (Date.now() < quiet && (asked.size || Date.now() - stirred < STILL_MS)) await Promise.race([sleep(50), halt]);

            // The lines as the model is told them: a load that failed once, with its answer's status where it has one, and
            // not the browser's own sentence about the same address; no address of the page's own server in any of them (the
            // preview's begins with its key).
            const report = () => {
                const lines = said.map(e => (typeof e !== "string" ? `could not load ${name(e.address)} (${answered.get(e.id) >= 400 ? answered.get(e.id) : e.why})`
                    : [...bad].some(address => e.includes(address)) ? "" : e.split(within).join("")));
                const all = [...new Set(lines.filter(Boolean).map(line))];
                return { lines: all.slice(0, LINES), more: Math.max(0, all.length - LINES), kept: [...kept], slow };
            };
            const at = await run("location.href").catch(() => "");
            if (!at.startsWith(within)) return { ...report(), pictures: [], height: 0, title: "", moved: /^(https?|file):/.test(at) ? at : went || at };

            // A page's entrance is over before it is looked at: its animations and transitions are ended where they have an
            // end, and it gets two frames to draw.
            const settle = "new Promise(done => { for (const a of document.getAnimations()) { try { a.finish(); } catch {} } "
                + "const wait = setTimeout(done, 250); requestAnimationFrame(() => requestAnimationFrame(() => { clearTimeout(wait); done(); })); })";
            const tall = () => run("Math.max(document.documentElement.scrollHeight, document.body ? document.body.scrollHeight : 0)");
            let top = await run("Math.round(scrollY)"); // the page's top, or where its address's #part brought it
            if (selector) {
                const found = await run(`(() => { const el = document.querySelector(${JSON.stringify(selector)}); if (!el) return null; el.scrollIntoView({ block: "start", behavior: "instant" }); return Math.round(scrollY); })()`)
                    .catch(e => { throw new Error(`the selector ${selector} is not one a page takes (${e.message})`); });
                if (found === null) return { ...report(), pictures: [], height: await tall(), title: await run("document.title"), missing: true };
                top = found;
            }
            const pictures = [];
            for (let n = 0, last = -1; n < screens; n++) {
                const y = await run(`(scrollTo({ top: ${top + n * height}, behavior: "instant" }), ${settle}.then(() => new Promise(done => setTimeout(done, 120))).then(() => ${settle}).then(() => Math.round(scrollY)))`);
                if (y <= last) break; // the page's end was reached with the screen before
                last = y;
                let shot = await page("Page.captureScreenshot", { format: "png" }), media_type = "image/png";
                // A photograph as PNG is megabytes, sent with every later request: taken as JPEG where that is smaller.
                if (shot.data.length * 0.75 > HEAVY) {
                    const light = await page("Page.captureScreenshot", { format: "jpeg", quality: 85 });
                    if (light.data.length < shot.data.length) [shot, media_type] = [light, "image/jpeg"];
                }
                pictures.push({ media_type, data: shot.data, top: y, bottom: y + height });
            }
            return { ...report(), pictures, height: await tall(), title: line(await run("document.title")) };
        } finally {
            clearTimeout(deadline);
            signal?.removeEventListener("abort", abort);
            if (b && session) b.off(session);
            if (b && context) b.send("Target.disposeBrowserContext", { browserContextId: context }).catch(() => {});
            if (!--uses) { timer = setTimeout(end, idle); timer.unref?.(); }
        }
    }

    return { there: !!program, look, end };
}
