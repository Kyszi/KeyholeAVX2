// The tool Bash: a command in Git's bash, in the working folder.
import path from "node:path";
import { WINDOWS, slash } from "../common.mjs";
import { exactly, run } from "./run.mjs";

/** The environment a command gets: the one this program was started in, without what is the host's or a client's own,
 *  and on Windows with what Git's starter of bash would add (Git's programs on the PATH); git stops below the folder's
 *  ceiling (`env.ceiling`, folder.mjs). The host's dev servers (host/dev-server.mjs) run in the same. */
export function shellEnv(env) {
    const own = Object.fromEntries(Object.entries(process.env).filter(([name]) => !/^(KEYHOLE_|ANTHROPIC_|CLAUDE)/i.test(name)));
    if (WINDOWS && env.bash) {
        const git = path.resolve(env.bash, "..", "..", ".."), name = Object.keys(own).find(key => key.toUpperCase() === "PATH") ?? "PATH";
        own[name] = [path.join(git, "mingw64", "bin"), path.join(git, "usr", "bin"), own[name]].join(path.delimiter);
        own.MSYSTEM ??= "MINGW64";
    }
    if (env.ceiling) own.GIT_CEILING_DIRECTORIES = [own.GIT_CEILING_DIRECTORIES, env.ceiling].filter(Boolean).join(path.delimiter); // `ceiling`
    return own;
}

export async function bash(a, env) {
    if (!String(a.command ?? "").trim()) throw new Error("no command");
    if (!env.bash) throw new Error("Git for Windows' bash was not found on this PC: commands cannot run");
    // In the background (host/jobs.mjs): the job's number and its output's file, at once.
    if (a.background === true) {
        if (!env.jobs) throw new Error("background commands run in the app's chat only");
        return env.jobs.start(String(a.command), { chat: env.chat ?? "", call: env.call ?? "", env });
    }
    const seconds = Math.min(600, Math.max(1, Math.trunc(Number(a.timeout) || 120)));
    const { args, env: shell } = exactly(String(a.command), shellEnv(env));
    const done = await run(env.bash, args, { seconds, signal: env.signal, env: shell, shell: true, job: env.job });
    const ports = env.listening ? await env.listening.told(env.chat ?? "") : ""; // what began or stopped listening (listening.mjs)
    // A failed command's result names the folder it ran in: every command starts in the working folder, and a model that
    // had changed folder in one command took the next for being there, failed twice and asked `pwd` (results/client.md).
    const text = (done.text || "(no output)") + (done.why ? `\n[${done.why}]` : done.code ? `\n[exit status ${done.code}, run in ${slash(process.cwd())}: each command starts there]` : "") + (ports ? "\n" + ports : "");
    if (done.why || done.code) throw new Error(text);
    return text;
}
