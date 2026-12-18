//! Pictures in a request: looked at, sized, and seen with the model's vision part (`serve --vision`; the
//! documentation of `server.rs`).

use super::http::gone;
use super::request::{parse, Refused};
use super::Server;
use crate::json::Json;
use crate::qwen4::Picture;
use crate::qwen4_vision::{self as vision, Vision};
use std::io;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

/// The most tokens a picture is in the prompt unless `serve --picture-tokens` says otherwise: a larger one is
/// resized to as many (docs/qwen4-vision.md section 2; a 1920 x 1080 screenshot to 1344 x 768, 42 x 24 = 1,008
/// tokens, where llama.cpp's own cap of 4,096 leaves it 2,040). By what a picture costs here (section 10): the
/// encoder works in 0.24 MB of VRAM a token beside 0.15 GB of its own, and the experts' hot set leaves 0.5 GB
/// of VRAM free, which 1,024 tokens fit (0.40 GB) and 2,040 do not (0.64 GB); a token is then a position of the
/// prompt like any other, read at some 100 a second, and 1,024 are 3% of a context of 32,768.
pub const PICTURE_TOKENS: usize = 1024;

/// What the server sees pictures with (`Server::sees`): the model's vision part, read when the first
/// picture comes that the server has no rows of and kept from then on (834 MB of RAM, and 224 MB of VRAM for
/// pictures of 1,024 tokens, where the launchers and the app leave 0.6 GB free; when it was let go after each
/// request, reading it again took 0.33 to 0.61 s a new picture); and the rows of
/// the last request's pictures, by the hash of their bytes. A client sends the whole conversation every time,
/// so a picture is encoded once for as long as the conversation holds it. A token's row is 10 KB: 10 MB for a
/// picture at the cap.
pub(super) struct Eyes {
    pub(super) file: PathBuf,
    pub(super) cap: usize, // tokens a picture is at most
    pub(super) seen: Vec<(u64, Picture)>,
    pub(super) vision: Option<Vision>, // once a picture has needed it
}

impl Eyes {
    pub(super) fn new(file: PathBuf, cap: usize) -> Eyes {
        Eyes { file, cap, seen: vec![], vision: None }
    }
}

/// A picture of a request, looked at (`look`): the hash of its bytes, its grid of tokens (nx, ny), and its
/// pixels (width, height, RGB) at the size the encoder takes, if the server has no rows of it.
pub(super) struct Look {
    pub(super) hash: u64,
    pub(super) grid: [usize; 2],
    pub(super) pixels: Option<(usize, usize, Vec<u8>)>,
}

/// The member `look` writes into a picture's part of a request: its grid of tokens, [nx, ny], or [0, 0] for
/// one that could not be read. A client's own member of that name is taken out.
pub(super) const GRID: &str = "keyhole_grid";

/// The most pictures a request may hold where the server sees them. Each one new to the server is decoded (a
/// second or two for one of 100 megapixels) and held at its size for the encoder (3 MB at 1,024 tokens) until the
/// prompt's pictures are encoded, and a body of 512 MB holds hundreds of thousands of small ones. 256 is a
/// context of 262,144 tokens full of pictures at their 1,024 tokens (`PICTURE_TOKENS`), with no room for text.
pub(super) const MOST_PICTURES: usize = 256;

/// The refusal of a request with `count` pictures, more than `MOST_PICTURES`.
pub(super) fn too_many(count: usize) -> String {
    format!("a request may hold at most {MOST_PICTURES} pictures, and this one holds {count}")
}

/// Why `look` did not look at every picture of a request.
#[derive(Debug, PartialEq)]
pub(super) enum Unlooked {
    Many(usize), // more pictures than `MOST_PICTURES`, counted before any was decoded
    Gone,        // the client went away while they were decoded
}

/// The bytes of base64 text (RFC 4648, either alphabet), its padding and line breaks left out; None if
/// anything else is in it.
pub(super) fn base64(text: &str) -> Option<Vec<u8>> {
    let (mut out, mut bits, mut have) = (Vec::with_capacity(text.len() / 4 * 3), 0u32, 0);
    for c in text.bytes() {
        let six = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' => continue,
            _ => return None,
        };
        (bits, have) = (bits << 6 | six as u32, have + 6);
        if have >= 8 {
            have -= 8;
            out.push((bits >> have) as u8);
        }
    }
    Some(out)
}

/// The member `key` of an object, to change it.
pub(super) fn member<'a>(v: &'a mut Json, key: &str) -> Option<&'a mut Json> {
    match v {
        Json::Object(members) => members.iter_mut().rev().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

/// The base64 text of a picture's part of a request, whose bytes are the picture: the Messages API's
/// `source` of type base64, or chat completions' `image_url` when it is a `data:` URL. Any other URL is
/// not fetched: the server reads what a request holds and nothing else.
fn picture_text(part: &Json) -> Option<&str> {
    let source = part.get("source").filter(|s| s.get("type").and_then(Json::str) == Some("base64")).and_then(|s| s.get("data"));
    let url = part.get("image_url").map(|u| u.get("url").unwrap_or(u)).and_then(Json::str);
    match (source.and_then(Json::str), url) {
        (Some(data), _) => Some(data),
        (None, Some(url)) => Some(url.strip_prefix("data:")?.split_once(";base64,")?.1),
        _ => None,
    }
}

/// The hash of a picture's bytes (`Look::hash`, FNV-1a), of the base64 texts whose bytes the server
/// decoded lately: a conversation sends every picture it holds again with each request (sessions of 102
/// and 122 requests that held up to nine spent 26 and 44 ms on the mean before each read). `kbench
/// pictures 9` (three of the README's screenshots, a body of 4.33 MB): its pictures looked at by their
/// bytes 22.3 ms, by their texts 0.71. A text is known by its length and a hash of its words
/// (`quick`): the same text gives the same hash it gave before; another text could be taken for it only
/// where both 64-bit hashes and the lengths agree, as two pictures could where their bytes' hashes do.
/// The KNOWN last ones are kept. KEYHOLE_PICTURE_TEXTS=0: every picture decoded and hashed again.
static TEXTS: std::sync::Mutex<Vec<(usize, u64, u64)>> = std::sync::Mutex::new(Vec::new());
const KNOWN: usize = 256;

/// A hash of `text`'s bytes eight at a time (`TEXTS`).
fn quick(text: &str) -> u64 {
    let mut words = text.as_bytes().chunks_exact(8);
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for w in &mut words {
        h = (h ^ u64::from_le_bytes(w.try_into().expect("eight bytes"))).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29);
    }
    for &b in words.remainder() {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29);
    }
    h
}

/// The hash of the picture whose base64 text is `text`, if the server has decoded that text lately.
fn known(text: &str) -> Option<u64> {
    if std::env::var("KEYHOLE_PICTURE_TEXTS").is_ok_and(|v| v == "0") {
        return None;
    }
    let key = (text.len(), quick(text));
    let texts = TEXTS.lock().ok()?;
    texts.iter().rev().find(|&&(n, q, _)| (n, q) == key).map(|&(_, _, hash)| hash)
}

/// `text`'s bytes hashed to `hash`, for the requests to come (`known`).
fn remember(text: &str, hash: u64) {
    if let Ok(mut texts) = TEXTS.lock() {
        let key = (text.len(), quick(text));
        texts.retain(|&(n, q, _)| (n, q) != key);
        if texts.len() >= KNOWN {
            texts.remove(0);
        }
        texts.push((key.0, key.1, hash));
    }
}

/// Every part of `content` (a message's, or that of a tool result among its parts) that is a picture, in the
/// order the prompt has them, to `each`.
fn pictures_in(content: &mut Json, each: &mut dyn FnMut(&mut Json)) {
    let Json::Array(parts) = content else { return };
    for part in parts {
        match part.get("type").and_then(Json::str) {
            Some("tool_result") => {
                if let Some(inner) = member(part, "content") {
                    pictures_in(inner, each);
                }
            }
            Some("image" | "image_url") => each(part),
            _ => {}
        }
    }
}

/// Looks at the pictures of a request before its prompt is rendered: writes into each picture's part of a
/// user's message or a tool's result its grid of tokens (`GRID`), from which the prompt has the picture's
/// tokens there (`content`, `qwen::render`), and returns them in the prompt's order. A picture the server
/// has rows of (`Eyes::seen`, by the hash of its bytes) is not decoded again; another is decoded from the
/// request's bytes, by Windows' decoder, and resized at once to the size the encoder takes
/// (`vision::target_size`, at most `Eyes::cap` tokens; `vision::resize`, which the encoder would have done),
/// so that a request's pictures are held at that size, never all at their own. One that cannot be read (not
/// base64, no format Windows decodes, a strip so long that the size rule's smallest side takes it past the
/// cap) gets the grid [0, 0] and is a line of text, as every picture is without `eyes`: a request is not
/// refused for what a tool returned. A request with more than `MOST_PICTURES` pictures for `eyes` is: the
/// count, before any picture is decoded.
///
/// A picture is decoded once a request, by the hash of its bytes: its other copies in the request (a client that
/// sends one screenshot several times, or a conversation that holds it twice) take the first's grid and carry no
/// pixels, and `Server::see` encodes it once. Each copy was decoded, resized and encoded before. One that could not be
/// read is tried once too. Before each decode `gone` is asked whether the client has gone; if it has, no other picture
/// is decoded (`Unlooked::Gone`): a new picture of 100 megapixels took 0.21 s to decode with Windows' decoder, and its
/// resize is reckoned at 0.3 s more, so 256 of them would hold the model's thread for about two minutes.
pub(super) fn look(eyes: Option<&Eyes>, body: &mut Json, gone: &dyn Fn() -> bool) -> Result<Vec<Look>, Unlooked> {
    let mut looks = vec![];
    let Some(Json::Array(messages)) = member(body, "messages") else { return Ok(looks) };
    let sees = |m: &Json| eyes.filter(|_| matches!(m.get("role").and_then(Json::str), Some("user" | "tool")));
    let mut count = 0;
    for m in messages.iter_mut().filter(|m| sees(&**m).is_some()) {
        if let Some(content) = member(m, "content") {
            pictures_in(content, &mut |_| count += 1);
        }
    }
    if count > MOST_PICTURES {
        return Err(Unlooked::Many(count));
    }
    // The pictures this request decoded, by hash: each one's grid, or None where it could not be read.
    let (mut decoded, mut left): (Vec<(u64, Option<[usize; 2]>)>, bool) = (vec![], false);
    for m in messages {
        let sees = sees(&*m);
        let Some(content) = member(m, "content") else { continue };
        pictures_in(content, &mut |part| {
            let read = sees.and_then(|eyes| {
                let text = picture_text(part)?;
                // Its grid, where the server holds its rows or this request decoded it already; Some(None) if it could not be read.
                let had = |hash: u64| match eyes.seen.iter().find(|(h, _)| *h == hash) {
                    Some((_, p)) => Some(Some([p.nx, p.ny])),
                    None => decoded.iter().find(|(h, _)| *h == hash).map(|&(_, grid)| grid),
                };
                // By its text where the server has decoded that text before (`TEXTS`).
                if let Some((hash, grid)) = known(text).and_then(|hash| Some((hash, had(hash)?))) {
                    return Some(Look { hash, grid: grid?, pixels: None });
                }
                let bytes = base64(text)?;
                let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3)); // FNV-1a
                remember(text, hash);
                if let Some(grid) = had(hash) {
                    return Some(Look { hash, grid: grid?, pixels: None });
                }
                left = left || gone();
                if left {
                    return None;
                }
                let sized = vision::decode(&bytes).ok().and_then(|(w, h, rgb)| {
                    let (w2, h2) = vision::target_size(w, h, vision::MIN_TOKENS, eyes.cap);
                    (w2 / 32 * (h2 / 32) <= eyes.cap).then(|| (w2, h2, if (w2, h2) == (w, h) { rgb } else { vision::resize(&rgb, w, h, w2, h2) }))
                });
                decoded.push((hash, sized.as_ref().map(|&(w2, h2, _)| [w2 / 32, h2 / 32])));
                let (w2, h2, rgb) = sized?;
                Some(Look { hash, grid: [w2 / 32, h2 / 32], pixels: Some((w2, h2, rgb)) })
            });
            let Json::Object(members) = part else { return };
            members.retain(|(k, _)| k != GRID);
            if sees.is_some() {
                let [nx, ny] = read.as_ref().map_or([0, 0], |l| l.grid);
                members.push((GRID.into(), Json::Array(vec![nx.into(), ny.into()])));
            }
            looks.extend(read);
        });
    }
    if left {
        return Err(Unlooked::Gone);
    }
    Ok(looks)
}

/// Where each picture of a request stands in its prompt: the places of the runs of the picture's token
/// (`pad`), which nothing but a picture puts there, one run a picture in order, each as long as its grid.
/// Anything else is refused: a prompt whose pictures are not the request's is not run.
pub(super) fn places(prompt: &[u32], pad: u32, looks: &[Look]) -> Result<Vec<usize>, String> {
    let starts: Vec<usize> = (0..prompt.len()).filter(|&i| prompt[i] == pad && (i == 0 || prompt[i - 1] != pad)).collect();
    let fit = |(&at, l): (&usize, &Look)| prompt[at..].iter().take_while(|&&t| t == pad).count() == l.grid[0] * l.grid[1];
    match starts.len() == looks.len() && starts.iter().zip(looks).all(fit) {
        true => Ok(starts),
        false => Err(format!("the prompt holds {} pictures and the request {}, or not of the same sizes", starts.len(), looks.len())),
    }
}

/// How many of a prompt's first tokens the context holds, of the `same` its tokens say: every picture of a
/// grid is the same tokens, so a picture of the prompt (place, hash) that the context holds another of, or
/// none, at its place (`held`) is where the prompt leaves the context.
pub(super) fn until(same: usize, pictures: &[(usize, u64)], held: &[(usize, u64)]) -> usize {
    pictures.iter().filter(|p| !held.contains(p)).map(|p| p.0).fold(same, usize::min)
}

impl Server {
    /// From now on the model sees the pictures of a request (`serve --vision FILE`): `file` is its vision
    /// part (the projector file), and a picture is `cap` tokens at most. Nothing of the file is read until
    /// a picture comes but its header, here, so that another file fails at the start.
    pub fn sees(&mut self, file: &Path, cap: usize) -> io::Result<()> {
        let m = &self.m;
        // Rows as wide as the model's: a vision part of another model (Flash-Next's are 2560 wide, Qwen4-35B-A3B's 2048) is refused here.
        let width = vision::width(&vision::header(file)?);
        if width != m.d {
            return Err(io::Error::other(format!("{}: its rows are {width} wide and the model's are {}: the vision part of another model", file.display(), m.d)));
        }
        if self.tok.id("<|image_pad|>") != Some(m.image_token) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "the model's picture token is not its vocabulary's <|image_pad|>: the model file does not take pictures as the engine gives them"));
        }
        self.eyes = Some(Eyes::new(file.to_path_buf(), cap));
        Ok(())
    }

    /// The pictures of a request as the model takes them (`Qwen4::see`), each at its place in `prompt`, and
    /// their places and hashes. A picture the server has no rows of is encoded now, by the vision part (read
    /// the first time, 834 MB of RAM and its VRAM, 224 MB for pictures of 1,024 tokens, and kept), on the
    /// model's GPU between two of its runs; no picture after the first makes any VRAM. Where VRAM has no
    /// room for the part when it is read, the request is refused with what was lacking, and the engine and
    /// its context go on: the next request with a picture tries again. The rows kept from then on are this
    /// request's. The log says how many pictures the prompt holds and how many of its tokens they are, and
    /// what the new ones cost: counts and seconds.
    pub(super) fn see(&mut self, id: &str, looks: Vec<Look>, prompt: &[u32]) -> Result<(Vec<Picture>, Vec<(usize, u64)>), String> {
        let (Some(eyes), m) = (&mut self.eyes, &self.m) else { return Ok(Default::default()) };
        let at = places(prompt, m.image_token, &looks)?;
        let (gpu, t0, new) = (m.gpu(), Instant::now(), looks.iter().filter(|l| l.pixels.is_some()).count());
        let (mut read_s, mut peak, before) = (None, None, gpu.vram());
        let mut pictures: Vec<Picture> = vec![];
        for (l, &at) in looks.iter().zip(&at) {
            // Rows the server holds, or those of a copy before this one in the request (`look`: the first carries the pixels).
            let held = eyes.seen.iter().find(|(h, _)| *h == l.hash).map(|(_, p)| p.rows.clone());
            let held = held.or_else(|| looks.iter().zip(&pictures).find(|(k, _)| k.hash == l.hash).map(|(_, p)| p.rows.clone()));
            let rows = match (&l.pixels, held) {
                (None, Some(rows)) => rows,
                (Some((w, h, rgb)), _) => {
                    if eyes.vision.is_none() {
                        let vision = Vision::open(&eyes.file, gpu, eyes.cap).map_err(|e| format!("the vision part could not be read: {e}"));
                        if let Err(e) = &vision {
                            eprintln!("{id}: {e}; the request is refused, and the engine goes on");
                        }
                        eyes.vision = Some(vision?);
                        read_s = Some(t0.elapsed().as_secs_f64());
                    }
                    let (rows, report) = eyes.vision.as_ref().expect("read above").encode_sized(gpu, rgb, *w, *h);
                    assert!([rows.nx, rows.ny] == l.grid, "the encoder sized a picture otherwise than the prompt has it");
                    peak = peak.max(report.peak_vram);
                    Rc::new(rows.rows)
                }
                (None, None) => unreachable!("a picture looked at without pixels is one the server has rows of"),
            };
            pictures.push(Picture { at, nx: l.grid[0], ny: l.grid[1], rows });
        }
        eyes.seen = looks.iter().zip(&pictures).map(|(l, p)| (l.hash, p.clone())).collect();
        let marks: Vec<(usize, u64)> = looks.iter().zip(&at).map(|(l, &at)| (at, l.hash)).collect();
        if new > 0 {
            gpu.wait(); // the encoder's working VRAM is the experts' again before the prompt runs
            let vram = match (peak, before) {
                (Some(peak), Some((budget, before))) => format!("; VRAM in use {:.2} GB before, {:.2} at the most, of a budget of {:.2}", before as f64 / 1e9, peak as f64 / 1e9, budget as f64 / 1e9),
                _ => String::new(),
            };
            let read = read_s.map_or("kept from before".to_string(), |s| format!("read in {s:.2} s"));
            eprintln!("{id}: pictures new to the server: {new}; the vision part {read}, they were encoded in {:.2} s{vram}", t0.elapsed().as_secs_f64() - read_s.unwrap_or(0.0));
        }
        if !pictures.is_empty() {
            eprintln!("{id}: pictures in the prompt: {}, {} of its {} tokens", pictures.len(), pictures.iter().map(|p| p.nx * p.ny).sum::<usize>(), prompt.len());
        }
        Ok((pictures, marks))
    }

    /// A request's body, its pictures looked at (`look`); or why not: the refusal's kind for the log and its message for
    /// the client, or None where the client went away while its pictures were decoded (the log says so).
    pub(super) fn looked(&self, s: &TcpStream, body: &[u8]) -> Result<(Json, Vec<Look>), Option<(Refused, String)>> {
        let mut body = parse(body, self.m.ctx).map_err(Some)?;
        match look(self.eyes.as_ref(), &mut body, &|| gone(s)) {
            Ok(looks) => Ok((body, looks)),
            Err(Unlooked::Many(pictures)) => Err(Some((Refused::Pictures { pictures }, too_many(pictures)))),
            Err(Unlooked::Gone) => {
                eprintln!("a request dropped: its client went away while its pictures were decoded");
                Err(None)
            }
        }
    }
}

/// What a request's pictures cost before its read where the server holds rows of them all (`kbench pictures`),
/// ms, the best of three: the body parsed, its pictures looked at by their bytes (each decoded from base64 and
/// hashed, as before `TEXTS`), and looked at by their texts (`TEXTS`). The same looks both ways.
pub fn picture_costs(body: &[u8]) -> [f64; 3] {
    let json = parse(body, usize::MAX).expect("the body");
    // Each of three runs on a copy of the body made before its clock starts; the least.
    let best = |f: &mut dyn FnMut(Json)| (0..3).map(|_| {
        let copy = json.clone();
        let t = Instant::now();
        f(copy);
        1e3 * t.elapsed().as_secs_f64()
    }).fold(f64::INFINITY, f64::min);
    let parsed = best(&mut |_| drop(std::hint::black_box(parse(body, usize::MAX).expect("the body"))));
    let mut eyes = Eyes::new(PathBuf::new(), PICTURE_TOKENS);
    let first = look(Some(&eyes), &mut json.clone(), &|| false).expect("pictures the server takes");
    eyes.seen = first.iter().map(|l| (l.hash, Picture { at: 0, nx: l.grid[0], ny: l.grid[1], rows: Default::default() })).collect();
    let bytes = best(&mut |mut copy| {
        TEXTS.lock().expect("the texts").clear();
        _ = std::hint::black_box(look(Some(&eyes), &mut copy, &|| false));
    });
    let texts = best(&mut |mut copy| drop(std::hint::black_box(look(Some(&eyes), &mut copy, &|| false))));
    let again: Vec<u64> = look(Some(&eyes), &mut json.clone(), &|| false).expect("pictures the server takes").iter().map(|l| l.hash).collect();
    assert_eq!(again, first.iter().map(|l| l.hash).collect::<Vec<u64>>(), "the same pictures by their texts");
    [parsed, bytes, texts]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_vision::tests::png;

    /// Base64 text of `bytes`, without padding (`base64` reads it either way).
    fn base64_of(bytes: &[u8]) -> String {
        const SIXES: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        bytes.chunks(3).flat_map(|c| {
            let n = c.iter().fold(0u32, |n, &b| n << 8 | b as u32) << (8 * (3 - c.len()));
            (0..=c.len()).map(move |k| SIXES[(n >> (18 - 6 * k) & 63) as usize] as char)
        }).collect()
    }

    /// A request of one message of `role` with `n` copies of the picture whose base64 text is `data`.
    fn request(role: &str, data: &str, n: usize) -> Json {
        let part = format!(r#"{{"type": "image", "source": {{"type": "base64", "media_type": "image/png", "data": "{data}"}}}}"#);
        Json::parse(&format!(r#"{{"messages": [{{"role": "{role}", "content": [{}]}}]}}"#, vec![part; n].join(", "))).unwrap()
    }

    /// A picture is held at the size the encoder takes from the moment it is decoded, and those pixels are what
    /// the encoder made of the whole picture before (`Vision::encode`: `resize` to `target_size`), so a picture the
    /// server took before is the same rows. Twenty of 10,000 x 10,000 in one request were held whole, 6 GB at once.
    #[test]
    fn a_picture_is_held_at_the_size_the_encoder_takes() {
        let eyes = Eyes::new(PathBuf::new(), 64);
        for (w, h, sized) in [(400, 300, (288, 192)), (288, 192, (288, 192)), (50, 20, (160, 64))] {
            let rgb: Vec<u8> = (0..w * h * 3).map(|i| ((i * 7 + i / (w * 3) * 13) % 251) as u8).collect();
            let file = png(w, h, 3, &rgb);
            assert_eq!(vision::decode(&file).as_ref(), Ok(&(w, h, rgb.clone())));
            let (w2, h2) = vision::target_size(w, h, vision::MIN_TOKENS, 64);
            assert_eq!((w2, h2), sized);
            let encoders = if (w2, h2) == (w, h) { rgb.clone() } else { vision::resize(&rgb, w, h, w2, h2) };
            let looks = look(Some(&eyes), &mut request("user", &base64_of(&file), 2), &|| false).unwrap();
            assert_eq!(looks.len(), 2);
            for l in &looks {
                assert_eq!(l.grid, [w2 / 32, h2 / 32]);
            }
            assert!(looks[0].pixels == Some((w2, h2, encoders.clone())), "{w} x {h}: the pixels the encoder took before");
            assert!(looks[1].pixels.is_none(), "{w} x {h}: the second copy is not decoded again");
        }
    }

    /// A request's pictures for the vision part are counted before any is decoded, and more than `MOST_PICTURES` are
    /// refused; without the vision part, or in an assistant's message, a picture is a line of text and costs nothing.
    #[test]
    fn a_requests_pictures_have_a_cap() {
        const DOT: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
        let eyes = Eyes::new(PathBuf::new(), 1024);
        let count = |eyes: Option<&Eyes>, role: &str, n: usize| look(eyes, &mut request(role, DOT, n), &|| false).map(|l| l.len());
        assert_eq!(count(Some(&eyes), "user", MOST_PICTURES), Ok(MOST_PICTURES));
        assert_eq!(count(Some(&eyes), "user", MOST_PICTURES + 1), Err(Unlooked::Many(MOST_PICTURES + 1)));
        assert_eq!(count(None, "user", MOST_PICTURES + 1), Ok(0));
        assert_eq!(count(Some(&eyes), "assistant", MOST_PICTURES + 1), Ok(0));
        assert_eq!(too_many(300), "a request may hold at most 256 pictures, and this one holds 300");
    }
}
