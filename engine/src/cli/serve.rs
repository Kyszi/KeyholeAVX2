//! `serve`: the HTTP server (server.rs) on Qwen3.8-Flash-Next or Qwen4-35B-A3B.

use super::chat::open_qwen;
use keyhole_engine::server::{self, Server};
use keyhole_engine::gguf;
use std::io;
use std::path::Path;

/// OpenAI's chat-completions API over HTTP on 127.0.0.1 (server.rs).
pub fn serve(model: &Path, warm: &Path, port: u16, vram_gb: f64, ram_gb: f64, ctx: usize) -> io::Result<()> {
    // Pictures are decoded by Windows WIC (qwen4_vision.rs): off Windows --vision is refused at
    // once, rather than loading the encoder and dropping every picture without a word.
    #[cfg(not(windows))]
    if std::env::args().any(|a| a == "--vision") {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "--vision is not supported on this platform yet: picture decoding uses Windows WIC. Text inference is unaffected."));
    }
    let listener = std::net::TcpListener::bind(("127.0.0.1", port))?; // before the model loads: a port in use fails at once
    let g = gguf::read(model)?;
    let format = server::Format::of(&g).map_err(io::Error::other)?; // before the model loads too
    let m = open_qwen(model, warm, vram_gb, ram_gb, ctx)?;
    let name = model.file_stem().map_or("qwen".into(), |s| s.to_string_lossy().into_owned());
    let mut server = Server::new(m, &g, format, name);
    // --vision MMPROJ.gguf [--picture-tokens N]: the model sees the pictures of a request (server.rs `sees`).
    let args: Vec<String> = std::env::args().collect();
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
    server.run(listener)
}
