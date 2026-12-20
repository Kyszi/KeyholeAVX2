//! Which drafting head (MTP, docs/qwen4-mtp.md) a start writes with, for models of other people's making too:
//! - `--head FILE`: that file's head, and a file that does not fit the model stops the load, as it always has.
//! - `--mtp default` (or `auto`): the first head that fits the model of, in this order, the `mtp-*.gguf` files in the
//!   model's folder, those in the folders beside it (the app's catalog keeps Qwen4-35B-A3B's head in
//!   Qwen4-35B-A3B-GGUF), and the model's own file where it holds its head as a last layer
//!   (`nextn_predict_layers`) in a packing the head's kernels read.
//! - `--mtp FILE`: that file's head.
//! - `--mtp off` (or `none`), `--no-mtp`: no head.
//!
//! A head chosen with --mtp that does not fit the model (`fits`), or a default that finds none, is said on a line of
//! the load's and the model writes without a head: the text is the same, written a token a pass. A fine-tune's head
//! may fit and still draft worse (its weights drifted from the base model's); the drafts kept are said for every
//! reply (KEYHOLE_TURNS) and by `run`, which is how to judge whether a head helps.
//!
//! A file with the size of Qwen4-35B-A3B's head as unsloth released it on 2026-12-07 (or of its 4-bit copy) and other
//! bytes is said on a line of the load and by `inspect`: such a file is, by its name and size, the release before,
//! which drafts fewer tokens a pass (`HEADS_OF_DEC_7`).

use super::*;
use crate::sources;
use std::path::PathBuf;

/// How the head is chosen (module documentation).
#[derive(Debug, Clone, PartialEq)]
pub enum Mode {
    Strict(PathBuf),
    Default,
    Custom(PathBuf),
    Off,
}

/// The head's mode from the flags; None where none of --head, --mtp and --no-mtp is given (no head).
pub fn mode(args: &[String]) -> io::Result<Option<Mode>> {
    // A value is a word that is not another flag: `--head --ctx 4096` gives no file named --ctx.
    let value = |name: &str| args.iter().position(|a| a == name).map(|i| args.get(i + 1).filter(|v| !v.is_empty() && !v.starts_with("--")).cloned().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("{name} needs a value after it"))));
    let head = value("--head").transpose()?;
    let mtp = value("--mtp").transpose()?;
    let off = args.iter().any(|a| a == "--no-mtp");
    let given = [head.is_some(), mtp.is_some(), off].iter().filter(|&&b| b).count();
    if given > 1 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "give one of --head FILE, --mtp default|off|FILE and --no-mtp"));
    }
    Ok(match (head, mtp, off) {
        (Some(file), _, _) => Some(Mode::Strict(PathBuf::from(file))),
        (_, _, true) => Some(Mode::Off),
        (_, Some(m), _) => Some(match m.as_str() {
            "default" | "auto" => Mode::Default,
            "off" | "none" | "0" => Mode::Off,
            file => Mode::Custom(PathBuf::from(file)),
        }),
        _ => None,
    })
}

/// Whether the head in `head`'s file fits `model`: its architecture, a head layer as its last block, every tensor the
/// head's load reads (open.rs) there in the packing its kernels read (Q4_0 or Q8_0, the norms F32, the indexer BF16),
/// and the model's shapes (the embedding, the attention's projections, the experts). Gives the head's packing, or why not.
pub fn fits(model: &Gguf, head: &Gguf) -> Result<u32, String> {
    let arch = |g: &Gguf| g.strings.get("general.architecture").cloned().unwrap_or_default();
    if arch(head) != arch(model) {
        return Err(format!("its architecture is {:?}, the model's {:?}", arch(head), arch(model)));
    }
    let blocks = head.ints.iter().find(|(k, _)| k.ends_with(".block_count")).map(|(_, &n)| n as usize).ok_or("it has no block_count")?;
    let l = blocks.checked_sub(1).ok_or("it has no blocks")?;
    let at = |s: &str| format!("blk.{l}.{s}");
    let typ = head.tensors.get(&at("nextn.eh_proj.weight")).map(|t| t.typ).ok_or_else(|| format!("its last block ({l}) is not a head: no nextn.eh_proj"))?;
    if !matches!(typ, gguf::Q4_0 | gguf::Q8_0) {
        return Err(format!("its head is {}, where the head's kernels read Q4_0 or Q8_0", gguf::type_name(typ)));
    }
    let products = ["hc_attn_down_inject.weight", "hc_attn_up.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
    let wants = products.iter().map(|s| (at(s), typ)).chain(["token_embd.weight", "output.weight"].map(|s| (s.to_string(), typ)));
    let floats = ["nextn.enorm.weight", "nextn.hnorm.weight", "hc_attn_norm.weight", "hc_ffn_norm.weight", "nextn.hc_head_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"].map(|s| (at(s), gguf::F32));
    let halves = ["indexer.q_proj.weight", "indexer.k_proj.weight"].map(|s| (at(s), gguf::BF16));
    for (name, want) in wants.chain(floats).chain(halves) {
        match head.tensors.get(&name) {
            None => return Err(format!("it has no {name}")),
            Some(t) if t.typ != want => return Err(format!("its {name} is {}, where the head's load reads {}", gguf::type_name(t.typ), gguf::type_name(want))),
            Some(_) => {}
        }
    }
    let dims = |g: &Gguf, name: &str| g.tensors.get(name).map(|t| t.dims.clone());
    let embd = dims(model, "token_embd.weight").ok_or("the model has no token_embd")?;
    let (d, vocab) = (embd[0], embd[1]);
    let experts = dims(model, "blk.0.ffn_gate_exps.weight").ok_or("the model has no experts in layer 0")?;
    let attention = (0..).map(|l| format!("blk.{l}.attn_q.weight")).take(256).find(|n| model.tensors.contains_key(n)).ok_or("the model has no attention layer")?;
    let shapes = [("token_embd.weight".to_string(), vec![d, vocab]), (at("nextn.eh_proj.weight"), vec![2 * d, d]), (at("ffn_gate_exps.weight"), experts.clone()), (at("ffn_down_exps.weight"), vec![experts[1], experts[0], experts[2]]), (at("attn_q.weight"), dims(model, &attention).unwrap())];
    for (name, want) in shapes {
        let have = dims(head, &name).unwrap_or_default();
        if have != want {
            return Err(format!("its {name} is {have:?}, where the model's shapes make it {want:?}"));
        }
    }
    if !head.tokens.is_empty() && !model.tokens.is_empty() && head.tokens.len() != model.tokens.len() {
        return Err(format!("its vocabulary has {} tokens, the model's {}", head.tokens.len(), model.tokens.len()));
    }
    Ok(typ)
}

/// The files `--mtp default` tries, in order (module documentation).
pub fn candidates(model: &Path) -> Vec<PathBuf> {
    let heads_in = |dir: &Path| {
        let mut found: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_file() && p.file_name().is_some_and(|n| {
            let n = n.to_string_lossy().to_lowercase();
            n.starts_with("mtp-") && n.ends_with(".gguf")
        })).collect();
        // The 4-bit copy first, as the app takes it for the files whose experts are 4 or 5 bits.
        found.sort_by_key(|p| (!p.to_string_lossy().contains("Q4_0"), p.clone()));
        found
    };
    let dir = model.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut all = heads_in(dir);
    if let Some(up) = dir.parent() {
        let mut beside: Vec<PathBuf> = std::fs::read_dir(up).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir() && p.as_path() != dir).collect();
        beside.sort();
        all.extend(beside.iter().flat_map(|d| heads_in(d)));
    }
    all.push(model.to_path_buf());
    all
}

/// Qwen4-35B-A3B's drafting head as unsloth released it on 2026-12-07 (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, revision
/// 252c8a4), and its 4-bit copy (`make head-q4`): each file's size in bytes and its `fingerprint`. The release before
/// has the same name and size and other bytes, and drafts fewer tokens a pass: on an RX 9070 XT 2.62 for 4.21 on the
/// code reply, 205 tok/s written for 255 (results/qwen4-35b.md, "The drafting head of 2026-12-07").
const HEADS_OF_DEC_7: [(u64, u64); 2] = [(2_006_805_984, 0xd0cd_e763_0d05_58e5), (1_069_870_560, 0x0e80_4a13_2012_d1c4)];

/// FNV-1a of the first 64 KiB of every tensor of the GGUF file at `path`, in the order of their offsets: a release's
/// new weights change every tensor's first bytes, so this tells two releases of the same tensors apart without
/// reading the whole file (some 2 MB of a 2 GB head).
fn fingerprint(path: &Path) -> io::Result<u64> {
    let g = gguf::read(path)?;
    let mut tensors: Vec<&gguf::Tensor> = g.tensors.values().collect();
    tensors.sort_by_key(|t| t.offset);
    let (mut file, mut buf, mut hash) = (File::open(path)?, vec![0u8; 1 << 16], 0xcbf2_9ce4_8422_2325u64);
    for t in tensors {
        let n = t.bytes().min(buf.len());
        file.seek(SeekFrom::Start(t.offset))?;
        file.read_exact(&mut buf[..n])?;
        for &b in &buf[..n] {
            hash = (hash ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    Ok(hash)
}

/// Whether the file at `file` has the size of one of `releases` (size, `fingerprint`) and not its bytes: by its name
/// and size, another release of the same head.
fn other_release(file: &Path, releases: &[(u64, u64)]) -> bool {
    let Ok(size) = std::fs::metadata(file).map(|m| m.len()) else { return false };
    releases.iter().find(|(s, _)| *s == size).is_some_and(|&(_, print)| fingerprint(file).is_ok_and(|p| p != print))
}

/// What the load and `inspect` say of a head file that is not the release of 2026-12-07 (`HEADS_OF_DEC_7`).
pub fn earlier_note(file: &Path) -> String {
    format!("{} has the size of Qwen4-35B-A3B's drafting head but not the bytes of its release of 2026-12-07 (unsloth's revision 252c8a4); the release before it drafts fewer tokens a pass (2.62 for 4.21 on the code reply). The app's Models screen offers the current file", file.display())
}

/// What the flags choose for the model at `model` (header `g`): the head's file and packing, or none, and the files
/// tried that did not fit, each with why; `earlier`, whether the file chosen is an earlier release of Qwen4-35B-A3B's
/// head (`earlier_note`).
#[derive(Debug, Default)]
pub struct Resolved {
    pub mode: Option<Mode>,
    pub file: Option<(PathBuf, String)>,
    pub refused: Vec<(PathBuf, String)>,
    pub earlier: bool,
}

impl Mode {
    /// The mode's word, as `inspect` and /v1/models say it.
    pub fn word(&self) -> &'static str {
        match self {
            Mode::Strict(_) => "head",
            Mode::Default => "default",
            Mode::Custom(_) => "custom",
            Mode::Off => "off",
        }
    }
}

/// The head the flags choose (module documentation), checked against the model by `fits`; nothing loaded, nothing said.
/// --head's file is checked too, for `inspect`: the load still stops at it where it does not fit.
pub fn resolve(args: &[String], model: &Path, g: &Gguf) -> io::Result<Resolved> {
    let read = |p: &Path| if p == model { sources::read_model(p) } else { gguf::read(p) };
    let trial = |p: &Path| read(p).map_err(|e| e.to_string()).and_then(|h| fits(g, &h).map(|typ| (gguf::type_name(typ), other_release(p, &HEADS_OF_DEC_7))));
    let mode = mode(args)?;
    let mut out = Resolved { mode: mode.clone(), ..Resolved::default() };
    let files = match &mode {
        None | Some(Mode::Off) => vec![],
        Some(Mode::Strict(file) | Mode::Custom(file)) => vec![file.clone()],
        Some(Mode::Default) => candidates(model),
    };
    for file in files {
        match trial(&file) {
            Ok((typ, earlier)) => {
                (out.file, out.earlier) = (Some((file, typ)), earlier);
                break;
            }
            // The model's own file is tried last by default, and most models' files hold no head: not a refusal to say,
            // unless it holds one the engine cannot draft with.
            Err(why) if mode == Some(Mode::Default) && file.as_path() == model && why.contains("not a head") => {}
            Err(why) => out.refused.push((file, why)),
        }
    }
    Ok(out)
}

/// What a start writes with: the head's file for `open_with`, or None, from the flags' mode, with a line that says
/// which and why. `model` is the model's file, `g` its header as the load reads it (with --ple's table).
pub fn choose(args: &[String], model: &Path, g: &Gguf) -> io::Result<Option<PathBuf>> {
    if let Some(Mode::Strict(file)) = mode(args)? {
        if other_release(&file, &HEADS_OF_DEC_7) {
            println!("MTP: warning: {}", earlier_note(&file));
        }
        return Ok(Some(file)); // open_with checks it and stops at a misfit, as before --mtp
    }
    let r = resolve(args, model, g)?;
    let own = |p: &Path| if p == model { " (the model file's own head layer)" } else { "" };
    let refused = || r.refused.iter().map(|(p, why)| format!("{}: {why}", p.display())).collect::<Vec<_>>().join("; ");
    match (&r.mode, &r.file) {
        (None, _) => {}
        (Some(Mode::Off), _) => println!("MTP: off: the model writes without a drafting head"),
        (Some(m), Some((file, typ))) => {
            println!("MTP: {}, {} ({typ}){}", m.word(), file.display(), own(file));
            if r.earlier {
                println!("MTP: warning: {}", earlier_note(file));
            }
        }
        (Some(Mode::Custom(_)), None) => println!("MTP: warning: {}; writing without a drafting head", refused()),
        (Some(_), None) => {
            let tried = if r.refused.is_empty() { String::new() } else { format!(" ({})", refused()) };
            println!("MTP: warning: no drafting head fits this model beside it or in its file{tried}; writing without one");
        }
    }
    Ok(r.file.map(|(file, _)| file))
}

impl Qwen4 {
    /// Whether the model writes with a drafting head (`--head`, `--mtp`).
    pub fn has_head(&self) -> bool {
        self.head.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sources::testfile::{dir, write, V};

    fn args(line: &str) -> Vec<String> {
        line.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn the_flags_give_the_mode() {
        let m = |line: &str| mode(&args(line)).unwrap();
        assert_eq!(m("run m w"), None);
        assert_eq!(m("run m w --head h.gguf --draft 3"), Some(Mode::Strict("h.gguf".into())));
        assert_eq!(m("run m w --mtp default"), Some(Mode::Default));
        assert_eq!(m("run m w --mtp auto"), Some(Mode::Default));
        assert_eq!(m("run m w --mtp off"), Some(Mode::Off));
        assert_eq!(m("run m w --no-mtp"), Some(Mode::Off));
        assert_eq!(m("run m w --mtp C:/heads/mtp.gguf"), Some(Mode::Custom("C:/heads/mtp.gguf".into())));
        assert!(mode(&args("run m w --mtp default --head h.gguf")).is_err());
        assert!(mode(&args("run m w --no-mtp --mtp default")).is_err());
        assert!(mode(&args("run m w --mtp")).err().unwrap().to_string().contains("--mtp needs a value"));
    }

    /// A model of width 64, 8 tokens, experts of 32 rows (2 of them), an attention layer 0 whose q is 128 rows; and a
    /// head of `typ` that fits it, its last block 1, or with `wrong` one tensor's packing or shape changed.
    fn model(path: &Path) {
        write(path, &[("general.architecture", V::Str("qwen4exp")), ("qwen4exp.block_count", V::U32(1))], &[("token_embd.weight", &[64, 8], gguf::Q8_0, None), ("blk.0.ffn_gate_exps.weight", &[64, 32, 2], gguf::Q8_0, None), ("blk.0.attn_q.weight", &[64, 128], gguf::Q8_0, None)]);
    }

    fn head(path: &Path, typ: u32, wrong: Option<(&str, &[u64], u32)>) {
        let at = |s: &str| format!("blk.1.{s}");
        let mut t: Vec<(String, Vec<u64>, u32)> = vec![("token_embd.weight".into(), vec![64, 8], typ), ("output.weight".into(), vec![64, 8], typ), (at("nextn.eh_proj.weight"), vec![128, 64], typ), (at("ffn_gate_exps.weight"), vec![64, 32, 2], typ), (at("ffn_up_exps.weight"), vec![64, 32, 2], typ), (at("ffn_down_exps.weight"), vec![32, 64, 2], typ), (at("attn_q.weight"), vec![64, 128], typ)];
        for s in ["hc_attn_down_inject", "hc_attn_up", "hc_ffn_down_inject", "hc_ffn_up", "nextn.hc_head_down", "nextn.hc_head_up", "attn_k", "attn_v", "attn_output", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"] {
            t.push((at(&format!("{s}.weight")), vec![64, 1], typ));
        }
        for s in ["nextn.enorm", "nextn.hnorm", "hc_attn_norm", "hc_ffn_norm", "nextn.hc_head_norm", "attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm", "ffn_gate_inp", "ffn_gate_inp_shexp"] {
            t.push((at(&format!("{s}.weight")), vec![64], gguf::F32));
        }
        t.extend(["indexer.q_proj", "indexer.k_proj"].map(|s| (at(&format!("{s}.weight")), vec![64, 1], gguf::BF16)));
        if let Some((name, dims, typ)) = wrong {
            let entry = t.iter_mut().find(|(n, _, _)| n == name).expect("a head's tensor");
            (entry.1, entry.2) = (dims.to_vec(), typ);
        }
        let tensors: Vec<(&str, &[u64], u32, Option<Vec<u8>>)> = t.iter().map(|(n, d, ty)| (n.as_str(), d.as_slice(), *ty, None)).collect();
        write(path, &[("general.architecture", V::Str("qwen4exp")), ("qwen4exp.block_count", V::U32(2))], &tensors);
    }

    #[test]
    fn a_head_fits_or_says_why_not() {
        let d = dir("heads");
        let m = d.join("model.gguf");
        model(&m);
        let g = gguf::read(&m).unwrap();
        for typ in [gguf::Q4_0, gguf::Q8_0] {
            head(&d.join("h.gguf"), typ, None);
            assert_eq!(fits(&g, &gguf::read(&d.join("h.gguf")).unwrap()), Ok(typ));
        }
        let cases: [((&str, &[u64], u32), &str); 4] = [
            (("blk.1.nextn.eh_proj.weight", &[256, 64], gguf::Q4_K), "its head is Q4_K"),
            (("blk.1.attn_k.weight", &[64, 1], gguf::F16), "its blk.1.attn_k.weight is F16"),
            (("token_embd.weight", &[64, 9], gguf::Q8_0), "its token_embd.weight is [64, 9]"),
            (("blk.1.ffn_gate_exps.weight", &[64, 32, 4], gguf::Q8_0), "blk.1.ffn_gate_exps.weight is [64, 32, 4]"),
        ];
        for (wrong, want) in cases {
            head(&d.join("bad.gguf"), gguf::Q8_0, Some(wrong));
            let why = fits(&g, &gguf::read(&d.join("bad.gguf")).unwrap()).unwrap_err();
            assert!(why.contains(want), "{want}: {why}");
        }
        // The model itself, which holds no head.
        assert!(fits(&g, &g).unwrap_err().contains("not a head"));
    }

    #[test]
    fn a_head_of_another_release_is_told_apart_by_its_bytes() {
        let d = dir("releases");
        let (a, b) = (d.join("a.gguf"), d.join("b.gguf"));
        head(&a, gguf::Q8_0, None);
        // The same file with one byte of its experts changed: the same size, another release.
        let at = gguf::read(&a).unwrap().tensors["blk.1.ffn_gate_exps.weight"].offset as usize;
        let mut bytes = std::fs::read(&a).unwrap();
        bytes[at] ^= 1;
        std::fs::write(&b, bytes).unwrap();
        let (size, print) = (std::fs::metadata(&a).unwrap().len(), fingerprint(&a).unwrap());
        assert!(!other_release(&a, &[(size, print)]));
        assert!(other_release(&b, &[(size, print)]));
        assert!(!other_release(&b, &[(size + 1, print)]), "another size is another file, not a release of this one");
    }

    #[test]
    fn default_takes_the_first_head_that_fits_and_falls_back_to_none() {
        let root = dir("default");
        let (own, beside) = (root.join("Fine-Tune-GGUF"), root.join("Qwen4-35B-A3B-GGUF"));
        std::fs::create_dir_all(&own).unwrap();
        std::fs::create_dir_all(&beside).unwrap();
        let m = own.join("Fine-Tune-Q8_0.gguf");
        model(&m);
        let g = gguf::read(&m).unwrap();
        // Beside the model, a head of another packing; in the folder beside, the catalog's head.
        head(&own.join("mtp-Other-Q4_K.gguf"), gguf::Q8_0, Some(("blk.1.nextn.eh_proj.weight", &[256, 64], gguf::Q4_K)));
        head(&beside.join("mtp-Qwen4-35B-A3B-Q4_0.gguf"), gguf::Q4_0, None);
        let r = resolve(&args("serve m w --mtp default"), &m, &g).unwrap();
        assert_eq!(r.file, Some((beside.join("mtp-Qwen4-35B-A3B-Q4_0.gguf"), "Q4_0".to_string())));
        assert_eq!(r.refused.len(), 1);
        assert_eq!(choose(&args("serve m w --mtp default"), &m, &g).unwrap(), Some(beside.join("mtp-Qwen4-35B-A3B-Q4_0.gguf")));
        // Custom: a file that does not fit is refused and the model writes without a head; one that fits is taken.
        let bad = own.join("mtp-Other-Q4_K.gguf");
        assert_eq!(choose(&args(&format!("serve m w --mtp {}", bad.display())), &m, &g).unwrap(), None);
        assert_eq!(choose(&args(&format!("serve m w --mtp {}", own.join("no-such.gguf").display())), &m, &g).unwrap(), None);
        // Off: none; --head: its file, whatever it is (the load checks it, as before --mtp).
        assert_eq!(choose(&args("serve m w --no-mtp"), &m, &g).unwrap(), None);
        assert_eq!(choose(&args(&format!("serve m w --head {}", bad.display())), &m, &g).unwrap(), Some(bad.clone()));
        // No head anywhere: default falls back to none.
        std::fs::remove_file(beside.join("mtp-Qwen4-35B-A3B-Q4_0.gguf")).unwrap();
        assert_eq!(choose(&args("serve m w --mtp default"), &m, &g).unwrap(), None);
        // A model whose file holds its head as its last layer: default takes the file itself.
        let with_head = own.join("With-Head.gguf");
        head(&with_head, gguf::Q8_0, None);
        std::fs::remove_file(&bad).unwrap();
        let g2 = gguf::read(&m).unwrap();
        let r = resolve(&args("serve m w --mtp default"), &with_head, &g2).unwrap();
        assert_eq!(r.file.map(|(f, _)| f), Some(with_head));
    }
}
