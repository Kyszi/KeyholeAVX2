// A laptop of 16 GB of RAM as Windows counts it (15.7 GiB), whatever this one has: app/tests/small-pc.mjs. Imported before
// the app's own modules, which read it as they load (pc32.mjs is the same for 32 GB).
import os from "node:os";
os.totalmem = () => Math.round(15.7 * 1024 ** 3);
