// Keyhole's version, the one place the app keeps it: the MCP server and client name themselves by it (mcp.mjs), the
// check for a newer release compares it with the latest one's (host/updates.mjs), and the release's zip is named by it
// (release/pack.mjs, which refuses to pack while engine/Cargo.toml or app/native/Cargo.toml says another).
export const VERSION = "0.1.19";
