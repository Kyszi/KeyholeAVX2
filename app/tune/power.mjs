// Whether this PC runs on its battery now, for a tune of its card (app/tune.mjs, keyhole-cli tune): a laptop on its battery
// holds its GPU's clocks lower and moves them more, and a tune's verdict on such clocks would not be the plugged-in one's.
// Windows: the batteries Windows lists (Win32_Battery) and whether one is discharging, through PowerShell; Linux: the
// kernel's files of the power supplies. True on the battery, false plugged in or with no battery, null where it cannot be
// told: then nothing is said of it.
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const POWERSHELL = path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
const SUPPLIES = "/sys/class/power_supply";

/** Supplies that feed the PC from the wall: a mains supply, or a charger on USB (a laptop charged over USB-C lists no
 *  mains supply). */
const WALL = ["Mains", "USB", "USB_C", "USB_PD", "USB_PD_DRP"];

/** Linux: from the folder of the power supplies (`dir`), leaving out those of devices (a wireless mouse's or a game pad's
 *  battery: their `scope` is Device): plugged in where a supply from the wall is online, else on the battery where one of
 *  the PC's own batteries discharges; false with no battery of its own; null where the folder cannot be read. */
export function linuxBattery(dir = SUPPLIES) {
    let names;
    try { names = fs.readdirSync(dir); } catch { return null; }
    const read = (name, what) => { try { return fs.readFileSync(path.join(dir, name, what), "utf8").trim(); } catch { return ""; } };
    const supplies = names.map(name => ({ type: read(name, "type"), online: read(name, "online"), status: read(name, "status"), scope: read(name, "scope") })).filter(s => s.scope !== "Device");
    if (supplies.some(s => WALL.includes(s.type) && s.online === "1")) return false;
    return supplies.some(s => s.type === "Battery" && s.status === "Discharging");
}

/** Windows: Win32_Battery's BatteryStatus of each battery (1: discharging, 2 and more: on AC power or charging); a PC
 *  with none is plugged in. Null where PowerShell does not answer within 10 s. */
function windowsBattery() {
    const script = "$ErrorActionPreference = 'Stop'; $b = @(Get-CimInstance -ClassName Win32_Battery); 'batteries=' + $b.Count + ';discharging=' + @($b | Where-Object { $_.BatteryStatus -eq 1 }).Count";
    return new Promise(resolve => execFile(POWERSHELL, ["-NoProfile", "-NonInteractive", "-Command", script], { windowsHide: true, timeout: 10000 }, (e, out) => {
        const m = /batteries=(\d+);discharging=(\d+)/.exec(String(out));
        resolve(e || !m ? null : +m[2] > 0);
    }));
}

/** Whether this PC runs on its battery now: true, false, or null where it cannot be told. KEYHOLE_TEST_BATTERY (1 or 0)
 *  stands in for the answer in the checks. */
export function onBattery() {
    const test = process.env.KEYHOLE_TEST_BATTERY;
    if (test === "1" || test === "0") return Promise.resolve(test === "1");
    if (process.platform === "win32") return windowsBattery();
    return Promise.resolve(process.platform === "linux" ? linuxBattery() : null);
}

/** The words of a refusal on the battery. */
export const PLUG_IN = "this PC runs on its battery: plug it in first, then tune (on the battery the GPU's clocks are not those it runs at plugged in)";
