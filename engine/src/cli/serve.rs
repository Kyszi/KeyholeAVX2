//! `serve`: the HTTP server (server.rs) on Qwen3.8-Flash-Next or Qwen4-35B-A3B.

use super::chat::open_qwen;
use keyhole_engine::server::{self, Door, Server};
use std::io;
use std::net::{Ipv4Addr, TcpListener};
use std::path::Path;

/// OpenAI's chat-completions API over HTTP (server.rs): on 127.0.0.1, for this PC's programs; with KEYHOLE_LAN_KEY set, on
/// this PC's other addresses too, for the programs of the network's other devices that send that key (server/http.rs,
/// `refused`).
pub fn serve(model: &Path, warm: &Path, port: u16, vram_gb: f64, ram_gb: f64, ctx: usize) -> io::Result<()> {
    let key = std::env::var("KEYHOLE_LAN_KEY").unwrap_or_default();
    if !key.is_empty() && (key.len() < 16 || !key.bytes().all(|b| b.is_ascii_graphic())) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "KEYHOLE_LAN_KEY, the key that other devices need, has 16 characters or more, letters, digits and signs, no space"));
    }
    // Before the model loads: a port in use fails at once, and /health says that it loads. 127.0.0.1 comes first in any
    // case: Windows gives a program every address of a port that another one holds on 127.0.0.1.
    let mut listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
    if !key.is_empty() {
        drop(listener);
        listener = TcpListener::bind((Ipv4Addr::UNSPECIFIED, port))?;
    }
    let door = Door::open(listener, key)?;
    let g = keyhole_engine::sources::read_model(model)?;
    keyhole_engine::sources::require_table(&g, model)?; // before the port's wait for a load that would stop
    let format = server::Format::of(&g).map_err(|e| io::Error::other(format!("{}: {e}", model.display())))?; // before the model loads too
    let m = open_qwen(model, warm, vram_gb, ram_gb, ctx)?;
    let args: Vec<String> = std::env::args().collect();
    // --name NAME: the model's id in /v1/models and in every answer; else its file's name, a split's numbers left out.
    let name = match args.iter().position(|a| a == "--name") {
        Some(i) => args.get(i + 1).filter(|n| !n.is_empty() && n.len() <= 200).cloned().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "--name needs a name after it"))?,
        None => keyhole_engine::sources::display_name(model),
    };
    let mut server = Server::new(m, &g, format, name);
    let file_name = |p: &Path| p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let ple = keyhole_engine::sources::ple().map_or(keyhole_engine::json::Json::Null, |p| file_name(p).as_str().into());
    let mtp = keyhole_engine::qwen4::mtp::mode(&args)?.map_or("none", |m| m.word());
    server.files(vec![("file", file_name(model).as_str().into()), ("ple", ple), ("mtp", mtp.into())]);
    // --vision MMPROJ.gguf [--picture-tokens N]: the model sees the pictures of a request (server.rs `sees`).
    if let Some(i) = args.iter().position(|a| a == "--vision") {
        let cap = args.iter().position(|a| a == "--picture-tokens").map_or(server::PICTURE_TOKENS, |i| args[i + 1].parse().expect("--picture-tokens needs a number"));
        server.sees(Path::new(&args[i + 1]), cap)?;
        println!("  pictures are seen: the vision part is read when the first one comes, and a picture is {cap} tokens at most");
    }
    // --shed MARK [--shed-whole K] [--shed-whole-tokens T]: stale parts of a conversation's history leave (server.rs
    // `sheds`); a mark of 0 is none, as KEYHOLE_SHED=0 is for the launch scripts.
    if let Some(i) = args.iter().position(|a| a == "--shed") {
        let mark: usize = args.get(i + 1).and_then(|n| n.parse().ok()).expect("--shed needs a number of tokens");
        let number = |flag: &str, default: usize, what: &str| args.iter().position(|a| a == flag).map_or(default, |i| args.get(i + 1).and_then(|n| n.parse().ok()).unwrap_or_else(|| panic!("{flag} needs a number of {what}")));
        let whole = number("--shed-whole", server::WHOLE, "steps").max(1);
        let tokens = number("--shed-whole-tokens", server::WHOLE_TOKENS, "tokens");
        if mark > 0 {
            server.sheds(mark, whole, tokens);
            let bound = if tokens > 0 && whole > 1 { format!(", as many of them as leave {tokens} tokens or fewer out of their short form (the newest one whatever it holds)") } else { String::new() };
            println!("  stale parts of a history leave: a prompt of {mark} tokens or more is shed to its last {whole} steps at most{bound}, and a short form of the others");
        }
    }
    server.run(door)
}
