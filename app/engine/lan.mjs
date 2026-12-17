// The engine for the network's other devices (the setting `lan`, KEYHOLE_LAN_KEY; engine/src/server/http.rs, `refused`): the
// key their programs must send, and the address they reach this PC by. The engine itself says neither: its log is a thing
// people paste.
import crypto from "node:crypto";
import dgram from "node:dgram";
import os from "node:os";

/** A new key: 32 letters, digits, - and _, of 24 random bytes. */
export const newKey = () => crypto.randomBytes(24).toString("base64url");

/** This PC's address in its network: the one it would reach the rest of the world from, which a socket for datagrams knows
 *  once it is told where to (an address of the documentation's; nothing is sent); with no way out, its first address that
 *  is not this PC's own alone; with none, its name. A PC in several networks has an address in each. */
export const address = () => new Promise(resolve => {
    const s = dgram.createSocket("udp4"), found = a => {
        s.close();
        resolve(a || Object.values(os.networkInterfaces()).flat().find(i => i.family === "IPv4" && !i.internal)?.address || os.hostname());
    };
    s.once("error", () => found(""));
    s.connect(9, "192.0.2.1", () => found(s.address().address));
});
