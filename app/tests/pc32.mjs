// A PC of 32 GB of RAM, whatever this one has: what the settings take and what a start asks for follow the PC's RAM
// (settings.mjs, `RAM_MOST`; fit.mjs), and the checks that name amounts are written for one of 32 GB. Imported before
// the app's own modules, which read it as they load.
import os from "node:os";
os.totalmem = () => 32 * 1024 ** 3;
