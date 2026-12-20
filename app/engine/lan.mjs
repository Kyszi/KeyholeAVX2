// The engine for the network's other devices (the setting `lan`, KEYHOLE_LAN_KEY; engine/src/server/http.rs, `refused`): the
// key their programs must send, the addresses of this PC they are let in on (KEYHOLE_LAN_AT, and POST /keyhole/lan as they
// change; engine/src/server/door.rs), and the one they reach this PC by. The engine itself says neither key nor address:
// its log is a thing people paste.
import crypto from "node:crypto";
import dgram from "node:dgram";
import os from "node:os";

/** A new key: 32 letters, digits, - and _, of 24 random bytes. */
export const newKey = () => crypto.randomBytes(24).toString("base64url");

// Adapters that are not a network of other devices, by the first half of their MAC or by their name. Virtual machines'
// and containers': Hyper-V's and WSL's (00:15:5d, "vEthernet (...)"), VirtualBox's (08:00:27, and 0a:00:27 for its
// host-only adapter, which Windows names "Ethernet N"), VMware's, Parallels', QEMU's and KVM's, Xen's, Docker's. VPNs': a
// tunnel has no MAC, which Node gives as zeros (WireGuard, Tailscale, OpenVPN's newer adapter, tun devices on Linux);
// OpenVPN's TAP adapter has 00:ff; and the names of VPNs' own adapters.
const VIRTUAL_MAC = /^(00:15:5d|08:00:27|0a:00:27|00:50:56|00:0c:29|00:05:69|00:1c:14|00:1c:42|52:54:00|00:16:3e|02:42:)/i;
const VIRTUAL_NAME = /vethernet|hyper-v|virtualbox|vbox|vmware|vmnet|docker|podman|wsl|parallels|^veth|^br-|^virbr|^lxc|^lxd|^incus|^cni|^flannel/i;
const VPN_MAC = /^(00:00:00:00:00:00|00:ff:)/i;
const VPN_NAME = /vpn|wireguard|wintun|^wg|^tun|^tap|^utun|^ppp|^ipsec|tailscale|zerotier|^zt|nordlynx|mullvad|proton|openvpn|anyconnect|cisco|forti|globalprotect|pangp|hamachi|radmin|warp|netbird|twingate/i;

/** Why an IPv4 address is no home or office network's, or "" where it is one (RFC 1918's private ranges): "unset" for
 *  169.254.0.0/16, the address Windows gives an adapter that no network answered; "vpn" for 100.64.0.0/10, the shared
 *  range of carriers, which Tailscale takes for its devices; "public" for the rest, which the internet may reach. */
const range = address => {
    const [a, b] = address.split(".").map(Number);
    if (a === 169 && b === 254) return "unset";
    if (a === 100 && b >= 64 && b < 128) return "vpn";
    return a === 10 || (a === 172 && b >= 16 && b < 32) || (a === 192 && b === 168) ? "" : "public";
};

/** This PC's IPv4 addresses in networks, each with its adapter's name, from `found` (os.networkInterfaces()'s answer):
 *  `open`, those the network's other devices are let in on, the private addresses of an adapter that is neither a
 *  virtual machine's nor a VPN's; and `closed`, the others, each with `why` ("virtual", "vpn", "unset", "public"). A VPN
 *  whose adapter passes for a network card (another name, another MAC) and has a private address is not told apart:
 *  the Engine screen shows every address with its adapter's name. IPv6 is left out: a home network's IPv6 addresses
 *  are mostly the internet's too. */
export function addresses(found = os.networkInterfaces()) {
    const open = [], closed = [];
    for (const [name, list] of Object.entries(found ?? {})) {
        for (const i of list ?? []) {
            if ((i.family !== "IPv4" && i.family !== 4) || i.internal) continue;
            const why = VIRTUAL_MAC.test(i.mac ?? "") || VIRTUAL_NAME.test(name) ? "virtual" : VPN_MAC.test(i.mac ?? "") || VPN_NAME.test(name) ? "vpn" : range(i.address);
            if (why) closed.push({ address: i.address, name, why });
            else open.push({ address: i.address, name });
        }
    }
    return { open, closed };
}

/** The address of this PC that the network's other devices reach it by: of `found` (`addresses`), the one it would
 *  reach the rest of the world from, which a socket for datagrams knows once it is told where to (an address of the
 *  documentation's; nothing is sent), where that one is open to them; else the first open; with none, its name. A PC
 *  in several networks has an address in each, and a VPN's is never this one. */
export const address = (found = addresses()) => new Promise(resolve => {
    const s = dgram.createSocket("udp4"), done = a => {
        s.close();
        resolve(found.open.find(o => o.address === a)?.address ?? found.open[0]?.address ?? os.hostname());
    };
    s.once("error", () => done(""));
    s.connect(9, "192.0.2.1", () => done(s.address().address));
});
