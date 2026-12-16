// The servers on this PC that a page may be shown from: those that began to listen since the app started
// (tools/listening.mjs), and those the person started from the preview pane (dev-server.mjs), which are listed too where
// the first list cannot be made. The pane's bar lists them (routes.mjs, /api/servers), and the tool Look takes a page of
// the working folder's own without a question (allow.mjs).
import { WINDOWS } from "../common.mjs";

/** The servers of the host's state `h` (start.mjs), the working folder's own first, then by port: each as
 *  { port, pid, name, cmd, url, mine, started }. `started`: from the pane; `mine`: the folder's own, which is one started
 *  from the pane or one whose command line names the folder (a build tool's does: node_modules/vite/bin/vite.js there). A
 *  server of another kind started in the folder (`python -m http.server`) names it nowhere and is not known as its own. */
export async function serversOf(h) {
    const listed = h.env.listening ? await h.env.listening.servers() : [], started = h.dev.list();
    const norm = text => (WINDOWS ? text.toLowerCase() : text).replaceAll("\\", "/"), folder = norm(h.root).replace(/\/+$/, "") + "/";
    const servers = listed.map(s => ({ ...s, started: started.some(d => d.port === s.port), mine: norm(s.cmd).includes(folder) || started.some(d => d.port === s.port) }));
    for (const d of started) if (!servers.some(s => s.port === d.port)) servers.push({ port: d.port, pid: d.pid, name: "", cmd: d.command, url: `http://localhost:${d.port}/`, mine: true, started: true });
    return servers.sort((a, z) => z.mine - a.mine || a.port - z.port);
}
