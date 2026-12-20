// The Settings screen's groups, in the order they are used: the chat, the memory, the files and the port, the replies,
// the window and the updates in view; the groups few change (the drafting head's passes, making room, never waiting, the
// further switches) folded under Advanced, open while one of their settings is changed. Each setting keeps the group
// app/settings.mjs gives it; the app's own settings that the page keeps (the questions, the look, the check for updates)
// are said here.
export const ASKS = { key: "asks", label: "Asks before commands", kind: "bool", default: true, words: ["no", "yes"],
    says: "Whether the model asks first when the app opens: before commands, new sites and files outside the folder. Off, it asks nothing: commands run at once, and a command can do whatever you can do on this PC." };
export const UPDATES = { key: "updates", label: "Check for updates", kind: "bool", default: true,
    says: "Once at each launch of the app, ask GitHub for Keyhole's latest release, and say on the Start page when a newer one is out. Nothing about you is sent. It changes at once." };
export const LOOK = { key: "look", label: "Look", kind: "choice", default: "dark", choices: [["dark", "Dark"], ["light", "Light"], ["system", "The system's"]],
    says: "The window's look: dark (the app's own), light, or the system's. It changes at once." };

/** The groups in view, in their order; a group of app/settings.mjs named in neither list goes after the memory's. */
export const IN_VIEW = ["Chat", "Memory", "Files and port", "Replies", "Window", "Updates"];
/** The groups under Advanced, in their order. */
export const ADVANCED = ["Exact mode", "Making room", "Never waiting", "Further switches"];

/** Every group with its settings, in order: [name, settings] pairs, in view and then under Advanced. */
export function grouped(schema) {
    const of = group => schema.filter(item => item.group === group);
    const known = [...IN_VIEW, ...ADVANCED], loose = schema.filter(item => !known.includes(item.group));
    const view = IN_VIEW.map(group => [group, group === "Chat" ? [ASKS] : group === "Window" ? [LOOK] : group === "Updates" ? [UPDATES] : of(group)]);
    if (loose.length) view.splice(2, 0, ["Model files", loose]);
    return { view, advanced: ADVANCED.map(group => [group, of(group)]) };
}
