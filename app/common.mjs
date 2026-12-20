// Small things the app's parts share: where the app, Keyhole and the app's own files are, paths as Windows compares them,
// the file a tool's call names, an error the HTTP server answers with its status, and a file's digest.
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

/** The app's folder (app/), and Keyhole's own: the one app/ is in (the repository, or the unpacked release). */
export const APP = path.dirname(fileURLToPath(import.meta.url));
export const KEYHOLE = path.dirname(APP);
/** The folder of what the app keeps for this PC's user: Windows uses LOCALAPPDATA; Linux follows XDG_DATA_HOME. */
const dataHome = process.platform === "win32" ? (process.env.LOCALAPPDATA ?? path.join(os.homedir(), ".local", "share"))
    : path.isAbsolute(process.env.XDG_DATA_HOME ?? "") ? process.env.XDG_DATA_HOME : path.join(os.homedir(), ".local", "share");
export const DATA = path.join(dataHome, "Keyhole");

export const WINDOWS = process.platform === "win32";
/** The shell that runs the model's commands (tools/run.mjs), as the model is told of it. */
export const SHELL = WINDOWS ? "Git Bash" : "bash";
// Windows looks for a program named without a path (git, where, netstat, powershell, tasklist, ...) in the current
// folder before the PATH, and the host's current folder is the working folder, whose files are not the person's own
// choice of programs. With this variable set, Node's spawn and the programs started from here (cmd among them) skip
// the current folder. Every part of the app imports this module before it starts anything.
if (WINDOWS) process.env.NoDefaultCurrentDirectoryInExePath = "1";
export const fold = p => (WINDOWS ? p.toLowerCase() : p);
export const under = (p, dir) => fold(p) === fold(dir) || fold(p).startsWith(fold(dir).replace(/[\\/]$/, "") + path.sep);
export const slash = p => p.replaceAll("\\", "/");
export const file = a => String(a.file_path ?? a.path ?? ""); // the model names a file's path both ways (results/client.md)
export const port = url => +(url.port || (url.protocol === "https:" ? 443 : 80));

/** The engine's program: bin\keyhole-engine.exe in a release, else a clone's build of it (on Linux, without .exe). */
const ENGINE = WINDOWS ? "keyhole-engine.exe" : "keyhole-engine";
export const engineExe = (root = KEYHOLE) => [path.join(root, "bin", ENGINE), path.join(root, "engine", "target", "release", ENGINE)].find(f => fs.existsSync(f))
    ?? path.join(root, "engine", "target", "release", ENGINE);

/** An error that the HTTP server answers with `status`, in these words. */
export const fail = (status, message) => Object.assign(new Error(message), { status });

/** The SHA-256 of these bytes, in hex. */
export const sum = bytes => crypto.createHash("sha256").update(bytes).digest("hex");
