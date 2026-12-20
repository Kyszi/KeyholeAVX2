//! `serve`: the HTTP server (server.rs) on Qwen3.8-Flash-Next or Qwen4-35B-A3B.

use super::chat::{before_load, open_qwen, Loading};
use super::flags::{count, word};
use keyhole_engine::server::{self, Door, Server};
use std::io;
use std::net::{Ipv4Addr, TcpListener};
use std::path::{Path, PathBuf};

/// What `serve` takes from the command line beside the model, the warm-up trace and the sizes main.rs reads, read and
/// checked before anything loads: --name NAME, --vision MMPROJ.gguf [--picture-tokens N], --shed MARK [--shed-whole K]
/// [--shed-whole-tokens T] (main.rs's documentation), with `Loading`'s for the load.
pub struct Serving {
    name: Option<String>,
    vision: Option<(PathBuf, usize)>,
    shed: Option<(usize, usize, usize)>, // the mark, the steps whole at most, the tokens they may hold
}

impl Serving {
    pub fn read(args: &[String]) -> io::Result<Serving> {
        // --name NAME: the model's id in /v1/models and in every answer; else its file's name, a split's numbers left out.
        let name = match args.iter().position(|a| a == "--name") {
            Some(i) => Some(args.get(i + 1).filter(|n| !n.is_empty() && n.len() <= 200).cloned().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "--name needs a name after it, of 200 characters at most"))?),
            None => None,
        };
        let cap = count(args, "--picture-tokens", server::PICTURE_TOKENS, 1, u32::MAX as usize)?;
        let vision = word(args, "--vision", "a file (the model's vision part, mmproj-*.gguf)")?.map(|file| (PathBuf::from(file), cap));
        // A mark of 0 is none, as KEYHOLE_SHED=0 is for the launch scripts.
        let whole = count(args, "--shed-whole", server::WHOLE, 0, usize::MAX)?.max(1);
        let tokens = count(args, "--shed-whole-tokens", server::WHOLE_TOKENS, 0, usize::MAX)?;
        let shed = match args.iter().any(|a| a == "--shed") {
            true => Some((count(args, "--shed", 0, 0, usize::MAX)?, whole, tokens)).filter(|s| s.0 > 0),
            false => None,
        };
        Ok(Serving { name, vision, shed })
    }
}

/// The vision part's header against the model's, before the load (`Server::sees` checks it again after): a projector
/// this encoder reads, rows as wide as the model's, and the model's picture token the vocabulary's `<|image_pad|>`.
pub fn vision_fits(file: &Path, model: &Path, g: &keyhole_engine::gguf::Gguf) -> io::Result<()> {
    let width = keyhole_engine::qwen4_vision::width(&keyhole_engine::qwen4_vision::header(file)?);
    let d = g.tensors.get("token_embd.weight").map_or(0, |t| t.dims[0] as usize);
    if width != d {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{}: its rows are {width} wide and the model's are {d}: the vision part of another model", file.display())));
    }
    let pad = g.tokens.iter().zip(&g.token_types).position(|(t, &k)| t == "<|image_pad|>" && (k == 3 || k == 4));
    let image = g.ints.get("qwen4exp.ple.image_token_id").map(|&n| n as usize);
    if pad.is_none() || pad != image {
        let said = |n: Option<usize>| n.map_or("none".to_string(), |n| n.to_string());
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: its picture token (qwen4exp.ple.image_token_id) is {} and its vocabulary's <|image_pad|> is {}: the model file does not take pictures as the engine gives them, so --vision cannot be used with it", model.display(), said(image), said(pad))));
    }
    Ok(())
}

/// OpenAI's chat-completions API over HTTP (server.rs): on 127.0.0.1, for this PC's programs; with KEYHOLE_LAN_KEY set, on
/// this PC's other addresses too, for the programs of the network's other devices that send that key (server/http.rs,
/// `refused`).
pub fn serve(model: &Path, warm: &Path, port: u16, vram_gb: f64, ram_gb: f64, ctx: usize) -> io::Result<()> {
    let key = std::env::var("KEYHOLE_LAN_KEY").unwrap_or_default();
    if !key.is_empty() && (key.len() < 16 || !key.bytes().all(|b| b.is_ascii_graphic())) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "KEYHOLE_LAN_KEY, the key that other devices need, has 16 characters or more, letters, digits and signs, no space"));
    }
    // Every flag, before the port is taken and anything is read: a wrong one ends the start at once.
    let args: Vec<String> = std::env::args().collect();
    let serving = Serving::read(&args)?;
    let mtp = keyhole_engine::qwen4::mtp::mode(&args)?.map_or("none", |m| m.word());
    let loading = Loading::read(&args, model)?;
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
    // And the tokenizer, the chat format's tokens, the warm-up trace and the vision part, from their headers.
    let trace = before_load(model, &g, format, warm, serving.vision.is_some())?;
    if let Some((file, _)) = &serving.vision {
        vision_fits(file, model, &g)?;
    }
    let m = open_qwen(model, &trace, vram_gb, ram_gb, ctx, loading)?;
    let name = serving.name.unwrap_or_else(|| keyhole_engine::sources::display_name(model));
    let mut server = Server::new(m, &g, format, name);
    let file_name = |p: &Path| p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let ple = keyhole_engine::sources::ple().map_or(keyhole_engine::json::Json::Null, |p| file_name(p).as_str().into());
    server.files(vec![("file", file_name(model).as_str().into()), ("ple", ple), ("mtp", mtp.into())]);
    // --vision MMPROJ.gguf [--picture-tokens N]: the model sees the pictures of a request (server.rs `sees`).
    if let Some((file, cap)) = &serving.vision {
        server.sees(file, *cap)?;
        println!("  pictures are seen: the vision part is read when the first one comes, and a picture is {cap} tokens at most");
    }
    // --shed MARK [--shed-whole K] [--shed-whole-tokens T]: stale parts of a conversation's history leave (server.rs
    // `sheds`).
    if let Some((mark, whole, tokens)) = serving.shed {
        server.sheds(mark, whole, tokens);
        let bound = if tokens > 0 && whole > 1 { format!(", as many of them as leave {tokens} tokens or fewer out of their short form (the newest one whatever it holds)") } else { String::new() };
        println!("  stale parts of a history leave: a prompt of {mark} tokens or more is shed to its last {whole} steps at most{bound}, and a short form of the others");
    }
    server.run(door)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Vec<String> {
        line.split(' ').map(String::from).collect()
    }

    /// Each of serve's own flags, read before the load: a wrong value is an error that names the flag. They were read
    /// after the load, 11 to 12 s of it, and some ended in a panic ("index out of bounds" for --vision as the last word).
    #[test]
    fn serve_s_flags_are_checked_before_the_load() {
        let s = Serving::read(&args("serve m w --name own --vision v.gguf --picture-tokens 512 --shed 49152 --shed-whole 3")).unwrap();
        assert_eq!((s.name.as_deref(), s.vision, s.shed), (Some("own"), Some((PathBuf::from("v.gguf"), 512)), Some((49152, 3, server::WHOLE_TOKENS))));
        let s = Serving::read(&args("serve m w --shed 0")).unwrap();
        assert_eq!((s.name, s.vision, s.shed), (None, None, None));
        for (line, said) in [
            ("serve m w --vision", "--vision needs a file (the model's vision part, mmproj-*.gguf) after it"),
            ("serve m w --vision --ctx 4096", "--vision needs a file"),
            ("serve m w --vision v.gguf --picture-tokens x", "--picture-tokens is x: it takes a whole number from 1 to 4294967295"),
            ("serve m w --picture-tokens 0", "--picture-tokens is 0: it takes a whole number from 1"),
            ("serve m w --shed", "--shed needs a number after it"),
            ("serve m w --shed many", "--shed is many: it takes a whole number of 0 or more"),
            ("serve m w --shed 100 --shed-whole -1", "--shed-whole is -1: it takes a whole number of 0 or more"),
            ("serve m w --shed 100 --shed-whole-tokens", "--shed-whole-tokens needs a number after it"),
            ("serve m w --name", "--name needs a name after it"),
        ] {
            let e = Serving::read(&args(line)).err().map(|e| e.to_string()).unwrap_or_default();
            assert!(e.starts_with(said), "{line}: {e}");
        }
    }

    /// The load's flags, the same: --batch, --moves, --trades and never waiting's.
    #[test]
    fn the_load_s_flags_are_checked_before_it() {
        let model = Path::new("no-such-model.gguf"); // read only for --mtp default, which these do not give
        let l = Loading::read(&args("serve m w --batch 512 --still --moves 2 --no-wait 0 --wanted 3 --wait-share 0.16"), model).unwrap();
        assert_eq!((l.batch, l.still, l.moves, l.trades, l.never), (512, true, Some(2), None, Some((3, None, None, 0.16))));
        for (line, said) in [
            ("serve m w --batch", "--batch needs a number after it"),
            ("serve m w --batch big", "--batch is big: it takes a whole number of 0 or more"),
            ("serve m w --moves 1.5", "--moves is 1.5"),
            ("serve m w --trades --still", "--trades needs a number after it"),
            ("serve m w --no-wait", "--no-wait needs a number after it"),
            ("serve m w --no-wait 2", "--no-wait takes 0: reading ahead within a token is not built"),
            ("serve m w --no-wait 0 --wanted x", "--wanted is x"),
            ("serve m w --no-wait 0 --stand", "--stand needs a number after it"),
            ("serve m w --no-wait 0 --wait-heaviest -2", "--wait-heaviest is -2"),
            ("serve m w --no-wait 0 --wait-share some", "--wait-share is some: it takes a number"),
            ("serve m w --head", "--head needs a value after it"),
            ("serve m w --head h.gguf --draft x", "--draft is x: it takes a whole number of drafts"),
            ("serve m w --head h.gguf --sure", "--sure needs a number after it"),
            ("serve m w --head h.gguf --sure high", "--sure is high: it takes a number"),
        ] {
            let e = Loading::read(&args(line), model).err().map(|e| e.to_string()).unwrap_or_default();
            assert!(e.starts_with(said), "{line}: {e}");
        }
    }
}
