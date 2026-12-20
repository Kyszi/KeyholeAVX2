// "Measure this PC", on the Engine page: the README's measurement of a Qwen4-35B-A3B file on this PC (app/bench.mjs),
// the verdict on it (its main limit, and one change where the numbers back one), what the last measurement of the file
// gave and what changed since, its numbers beside the reference PC's, where the time goes (folded), and its report to
// share: Share opens GitHub's form for a new issue with it filled in (the person reads it and sends it there; the app
// sends nothing), Copy gives its Markdown, Save writes it as a file.
import { copyButton } from "../ui/copy.js";
import { el, number } from "../ui/dom.js";
import { post } from "../ui/page.js";

let open = false, chosen = "", said = ""; // kept across the screen's drawings: the card opened, the file chosen, a refusal
const STEPS = { waiting: "Waiting for the GPU: another job holds it…", writing: "Writing the code prompt's reply, 3,000 tokens…", reading: "Reading a tool's result, 300 tokens at a time…",
    long: "Reading a long prompt, 16,384 tokens…" };
/** What the run under way does, as its engine has said it (app/bench.mjs, `step`): each run loads the model, then reads
 *  its prompt and writes. The engine says nothing more until a run ends, so the seconds the step has taken go beside it. */
const DOING = {
    writing: { loading: "Run 1 of 3: loading the model", running: "Run 1 of 3: reading the code prompt and writing its reply of 3,000 tokens" },
    reading: { loading: "Run 2 of 3: loading the model again", running: "Run 2 of 3: reading a tool's result, 300 tokens at a time" },
    long: { loading: "Run 3 of 3: loading the model again", running: "Run 3 of 3: reading a long prompt of 16,384 tokens" },
};
/** A file as the card names it: a file of one's own marked so. */
const named = f => (f.own ? `${f.file} (own file)` : f.file);
const went = since => `${Math.max(0, Math.round((Date.now() - since) / 1000))} s`;
// The seconds go on between the host's words: once a second, without drawing the card again.
setInterval(() => { for (const node of document.querySelectorAll(".bench-went")) node.textContent = went(+node.dataset.since); }, 1000);
/** The line of the measurement under way: its step and the seconds it has taken, or the state's words alone. */
const doing = job => {
    const words = DOING[job.state]?.[job.step];
    return words ? [`${words}… `, el("span", { class: "bench-went muted num", "aria-hidden": "true", "data-since": String(job.stepSince) }, went(job.stepSince))] : STEPS[job.state];
};

/** A figure as the report has it: its places, and a comma at each thousand (a long read's 1,857.8). */
const figure = (n, places) => (n == null ? "–" : places ? n.toLocaleString("en-US", { minimumFractionDigits: places, maximumFractionDigits: places }) : number(n));
const two = (mine, theirs, places = 1) => [el("td", { class: "num" }, el("b", {}, figure(mine, places))), el("td", { class: "num muted" }, figure(theirs, places))];

/** A measurement's verdict and what changed since the last one, its numbers beside the reference PC's, where the time
 *  goes (folded; the verdict's own line is above it), and its report's Share, Copy and Save. */
function results(job, again) {
    const g = job.got, r = job.ref ?? {};
    const save = async () => { const a = await post("/api/app/bench-save"); said = a.status === 200 ? "" : `Not saved: ${a.error}.`; again(); };
    const where = (job.where ?? []).filter(line => !line.startsWith("As the app reads these"));
    const news = !!(job.changed?.driver || job.changed?.version);
    return [
        job.verdict?.line && el("p", { class: "bench-verdict", "data-name": "bench-verdict" }, job.verdict.line),
        job.lastTime && el("p", { class: `small bench-last${news ? " bench-news" : ""}`, "data-name": "bench-last" }, job.lastTime),
        job.own && el("p", { class: "small muted", "data-name": "bench-own" }, "A file of your own: its numbers do not compare with the reference PC's, nor with the table of other PCs."),
        el("table", { class: "bench-table" },
            el("thead", {}, el("tr", {}, el("th", {}, ""), el("th", { class: "num" }, "This PC"), el("th", { class: "num" }, "The reference PC"))),
            el("tbody", {},
                el("tr", {}, el("td", {}, "Writing, tok/s"), ...two(g.writing, r.writing)),
                el("tr", {}, el("td", {}, "Tokens a pass"), ...two(g.pass, r.pass, 2)),
                el("tr", {}, el("td", {}, "Reading the prompt, tok/s"), ...two(g.prompt, r.prompt)),
                el("tr", {}, el("td", {}, "A tool's result, tok/s"), ...two(g.tool, r.tool)),
                el("tr", {}, el("td", {}, "A long read, tok/s"), ...two(g.long, r.long)),
                el("tr", {}, el("td", {}, "Experts in VRAM"), ...two(g.vram, r.vram, 0)))),
        where.length > 0 && el("details", { class: "bench-where", "data-name": "bench-where" }, el("summary", {}, "Where the time goes"),
            el("ul", {}, where.map(line => el("li", {}, line)))),
        el("div", { class: "connect-act" },
            el("a", { class: "btn primary", href: job.report.url, target: "_blank", rel: "noopener noreferrer", "data-name": "bench-share", title: "GitHub's form for a new issue, filled in: you read it and send it" }, "Share on GitHub"),
            copyButton({ label: "Copy the report", words: true, text: () => `# ${job.report.title}\n\n${job.report.text}` }),
            el("button", { type: "button", class: "btn", "data-name": "bench-save", onclick: save }, "Save"),
            job.saved && el("span", { class: "small muted" }, `Saved: ${job.saved}`)),
        el("p", { class: "small muted" }, "The report holds this PC's parts and these numbers, no folder or name of yours. Share opens GitHub with it filled in; nothing is sent until you submit it there."),
    ];
}

/** The card, folded until opened: the app's state `app` (its `bench`: the files that can be measured and the last
 *  measurement), whether an engine serves (`serving`: the button stops it first), and `again` to draw the screen anew.
 *  Nothing where no file of Qwen4-35B-A3B's is here, of the catalog or of one's own. */
export function benchCard(app, serving, again) {
    const b = app?.bench;
    if (!b?.files?.length) return null;
    const job = b.job, files = b.files, under = job && STEPS[job.state];
    const pick = files.find(f => f.word === chosen) ?? files.find(f => f.reference) ?? files[0];
    const last = job?.state === "done" && job.word === pick.word ? null : b.last?.[pick.word]; // the card says it after a measurement
    const measure = async () => {
        [open, said] = [true, ""];
        const a = await post("/api/app/bench", { word: pick.word, stop: serving });
        if (a.status !== 200) said = `Not measured: ${a.error}.`;
        again();
    };
    return el("details", { class: "card bench-card", "data-name": "bench", open: open || !!under, ontoggle: e => { open = e.target.open; } },
        el("summary", {}, el("h2", {}, "Measure this PC"), el("span", { class: "card-note" }, "the README's test, about a minute, and a report to share")),
        el("div", { class: "connect-act" },
            files.length > 1 ? el("select", { "data-name": "bench-file", "aria-label": "The file to measure", disabled: !!under, onchange: e => { chosen = e.target.value; again(); } },
                files.map(f => el("option", { value: f.word, selected: f.word === pick.word }, named(f))))
                : el("span", { class: "mono" }, named(pick)),
            under ? el("button", { type: "button", class: "btn", "data-name": "bench-stop", onclick: () => post("/api/app/bench-stop") }, "Stop")
                : el("button", { type: "button", class: "btn primary", "data-name": "bench-go", onclick: measure }, serving ? "Stop the engine and measure" : "Measure")),
        el("p", { class: "small connect-where" }, "Three runs of the engine on the file, as the app starts it at a context of 32,768: the code prompt's reply of "
            + "3,000 tokens, a tool's result read 300 tokens at a time, and a long prompt of 16,384 tokens read. The engine does not serve meanwhile."),
        last?.line && el("p", { class: "small bench-last", "data-name": "bench-kept" }, last.line),
        under && el("p", { class: "small", role: "status" }, doing(job)),
        said && el("p", { class: "notice bad" }, said),
        job?.state === "error" && el("p", { class: "notice bad" }, `The measurement failed: ${job.error}.`),
        job?.state === "done" && results(job, again));
}
