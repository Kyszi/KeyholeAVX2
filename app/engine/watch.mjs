// The engine's watcher, a process apart from the app's (serve.mjs starts it, `watched`): if the app's process is gone
// while its engine still runs, it asks the engine to stop (its stop file), ends it 3 s later if it is still there, and
// frees the rig if the lock is still the app's. An engine given no stop file (a file's make, which uses no GPU) is ended
// at once. It ends when the engine has ended, whoever ended it.
//
// On Windows the engine does not outlive the app's process: Node keeps the processes it starts in a job of its own,
// which Windows ends with it, so an app that is gone takes its engine with it, ended hard, and the watcher frees the rig.
// An engine left running with nobody to stop it would hold the RAM and VRAM the next start needs (a `taskkill /IM
// node.exe` ends the watcher with the app). Elsewhere the engine outlives the app, and the watcher asks it to stop.
//
//   node app/engine/watch.mjs APP_PID ENGINE_PID STOP_FILE [LOCK LINE]
import fs from "node:fs";
import { free } from "./rig.mjs";

const [app, engine, stopFile, lock, line] = process.argv.slice(2);
const alive = pid => { try { process.kill(+pid, 0); return true; } catch { return false; } };
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
while (alive(engine) && alive(app)) await sleep(1000);
if (!alive(app)) {
    if (alive(engine) && stopFile) {
        try { fs.writeFileSync(stopFile, ""); } catch {} // a folder that has gone: the end below is all there is
        for (let i = 0; i < 30 && alive(engine); i++) await sleep(100);
    }
    if (alive(engine)) try { process.kill(+engine); } catch {}
    for (let i = 0; i < 50 && alive(engine); i++) await sleep(100);
    if (lock) free(lock, line); // only while the lock is still the app's
}
