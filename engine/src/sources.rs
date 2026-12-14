//! Where a model's tensors come from: its file, or its files if it is split, and with --ple the n-gram table
//! (`per_layer_token_embd.weight`, Qwen4-35B-A3B's "engram" or PLE table of 20.5B values) from a file of its own.
//!
//! A fine-tune of Qwen4-35B-A3B never trains that table, so its files often leave it out
//! (banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF): the table is then given apart, as llama.cpp takes it,
//! from a file that holds it whatever else it holds and whatever its packing:
//! - a file of the table alone (Qwen4-35B-A3B-PLE-Q8_0.gguf),
//! - unsloth's `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`,
//! - the second file of unsloth's split Qwen4-35B-A3B files (`-00002-of-00002.gguf`, the table alone), read without
//!   the first,
//! - or any file of a split model that holds it, read with its other files.
//!
//! Without --ple, `read_model` is `gguf::read`: nothing changes. With it, the model's files are read as before, but a
//! file of the split that is not there is passed over where the files that are, and the table, hold every tensor the
//! split counts (`split.tensors.count`): so unsloth's first file alone runs with any table. The table given takes the
//! place of one the model's file holds, and its shape must be the model's; settings of the n-gram layer the model's
//! file lacks (`*.ple.*`) are taken from the table's file where it has them.

use crate::gguf::{self, Gguf};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The n-gram table's name in a GGUF file.
pub const PLE: &str = "per_layer_token_embd.weight";

static PLE_FILE: OnceLock<PathBuf> = OnceLock::new();

/// --ple FILE: the n-gram table's file, for every model read after this (`read_model`). Set once, by the command line;
/// a file that is not there is refused here, before anything loads.
pub fn use_ple(path: &Path) -> io::Result<()> {
    if !path.is_file() {
        return Err(io::Error::new(io::ErrorKind::NotFound, format!("--ple {}: there is no such file", path.display())));
    }
    PLE_FILE.set(path.to_path_buf()).map_err(|_| io::Error::other("--ple is given once"))
}

/// The file --ple gave, if it was given.
pub fn ple() -> Option<&'static Path> {
    PLE_FILE.get().map(PathBuf::as_path)
}

/// The header of the model at `path` (any of its files), with --ple's table if it was given.
pub fn read_model(path: &Path) -> io::Result<Gguf> {
    read_with(path, ple())
}

/// `read_model` with the table's file given here (`None`: as `gguf::read`).
pub fn read_with(path: &Path, ple: Option<&Path>) -> io::Result<Gguf> {
    let Some(ple) = ple else { return gguf::read(path) };
    let (mut g, missing) = gguf::read_split(path, true)?;
    let side = table_file(ple)?;
    // The n-gram layer's settings the model's file lacks, from the table's file (of the same architecture).
    let arch = g.strings.get("general.architecture").cloned().unwrap_or_default();
    if side.strings.get("general.architecture").is_some_and(|a| *a == arch) && !arch.is_empty() {
        let ours = |key: &str| key.starts_with(&format!("{arch}.ple.")) || *key == format!("{arch}.embedding_length_per_layer_input");
        side.ints.iter().filter(|(k, _)| ours(k)).for_each(|(k, v)| _ = g.ints.entry(k.clone()).or_insert(*v));
        side.arrays.iter().filter(|(k, _)| ours(k)).for_each(|(k, v)| _ = g.arrays.entry(k.clone()).or_insert_with(|| v.clone()));
    }
    let mut side = side;
    let table = side.tensors.remove(PLE).expect("table_file gives a file with the table");
    check_table(&g, &table, ple)?;
    if let Some(own) = g.tensors.get(PLE) {
        if own.dims != table.dims {
            return Err(invalid(format!("--ple {}: its {PLE} is {:?}, and the model's own is {:?}: it is another model's table", ple.display(), table.dims, own.dims)));
        }
    }
    g.tensors.insert(PLE.to_string(), table); // its rows read from its own file (qwen4/rows.rs), as a split's are
    if !missing.is_empty() {
        let total = g.ints.get("split.tensors.count").copied();
        if total != Some(g.tensors.len() as u64) {
            let names: Vec<String> = missing.iter().map(|p| p.display().to_string()).collect();
            return Err(io::Error::new(io::ErrorKind::NotFound, format!("{}: the model is in several files and {} not there; with the n-gram table from --ple its files hold {} tensors, not {}: the missing file holds more than the table", path.display(), names.join(", ") + if names.len() == 1 { " is" } else { " are" }, g.tensors.len(), total.map_or("a count it states".into(), |t| t.to_string()))));
        }
    }
    Ok(g)
}

/// The header of the file --ple names, holding the table: that file alone where it holds it (a split's file is then
/// read without the others), else with the other files of its split.
fn table_file(ple: &Path) -> io::Result<Gguf> {
    let named = |e: io::Error| io::Error::new(e.kind(), format!("--ple: {e}"));
    let alone = gguf::read_alone(ple).map_err(named)?;
    if alone.tensors.contains_key(PLE) {
        return Ok(alone);
    }
    if alone.ints.get("split.count").is_some_and(|&n| n > 1) {
        let all = gguf::read(ple).map_err(named)?;
        if all.tensors.contains_key(PLE) {
            return Ok(all);
        }
    }
    Err(invalid(format!("--ple {}: the file holds no {PLE}. --ple takes a file with the model's n-gram (engram, PLE) table: one of the table alone (Qwen4-35B-A3B-PLE-Q8_0.gguf), unsloth's engram/*.gguf_file, or the file of a split model that holds it (unsloth's -00002-of-00002.gguf)", ple.display())))
}

/// The packings the engine reads the table's rows in (qwen4/rows.rs `Ngram`).
const TABLE_TYPES: [u32; 4] = [gguf::Q4_0, gguf::Q8_0, gguf::IQ4_NL, gguf::Q5_1];

/// The table from `ple` against the model's settings: its rows a head's width, as many rows as the heads' offsets
/// and sizes reach, a packing the engine reads.
fn check_table(g: &Gguf, table: &gguf::Tensor, ple: &Path) -> io::Result<()> {
    let refuse = |why: String| Err(invalid(format!("--ple {}: its {PLE} is {} {:?}: {why}", ple.display(), gguf::type_name(table.typ), table.dims)));
    if !TABLE_TYPES.contains(&table.typ) {
        return refuse(format!("the engine reads the table's rows in {}", TABLE_TYPES.map(gguf::type_name).join(", ")));
    }
    let setting = |suffix: &str| g.ints.iter().find(|(k, _)| k.ends_with(suffix)).map(|(_, &v)| v);
    if let Some(width) = setting(".embedding_length_per_layer_input") {
        if table.dims.first() != Some(&width) {
            return refuse(format!("the model's n-gram rows are {width} wide"));
        }
    }
    let array = |suffix: &str| g.arrays.iter().find(|(k, _)| k.ends_with(suffix)).map(|(_, v)| v.clone());
    if let (Some(offsets), Some(sizes)) = (array(".ple.head_offsets"), array(".ple.head_vocab_sizes")) {
        let rows = offsets.iter().zip(&sizes).map(|(o, s)| o + s).max().unwrap_or(0);
        if table.dims.get(1).is_none_or(|&n| n < rows) {
            return refuse(format!("the model's n-gram heads reach row {rows}"));
        }
    }
    Ok(())
}

/// Whether the model needs an n-gram table: its file has the n-gram layer's settings or tensors.
pub fn needs_table(g: &Gguf) -> bool {
    g.ints.keys().chain(g.arrays.keys()).any(|k| k.contains(".ple.")) || g.tensors.keys().any(|name| name.ends_with(".ple_key.weight"))
}

/// A model that needs the n-gram table and has none (its file leaves it out, and --ple gave none): an error that
/// says what to give, before anything loads.
pub fn require_table(g: &Gguf, path: &Path) -> io::Result<()> {
    if !needs_table(g) || g.tensors.contains_key(PLE) {
        return Ok(());
    }
    Err(io::Error::new(io::ErrorKind::NotFound, format!("{} has no {PLE}, the model's n-gram (engram, PLE) table: a fine-tune's file often leaves it out, as the fine-tune never changes it. Give it with --ple FILE: a file of the table alone (Qwen4-35B-A3B-PLE-Q8_0.gguf), unsloth's engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file, or the -00002-of-00002.gguf file of unsloth's split Qwen4-35B-A3B files", path.display())))
}

/// The model's name for a server to give (`/v1/models`): its file's name without the folder, the extension and a split's
/// `-00001-of-00002`.
pub fn display_name(path: &Path) -> String {
    let file = path.file_name().map_or_else(|| "qwen".into(), |f| f.to_string_lossy().into_owned());
    let stem = file.strip_suffix(".gguf_file").or_else(|| file.strip_suffix(".gguf")).unwrap_or(&file);
    let split = stem.len() > 15 && {
        let tail = stem.as_bytes()[stem.len() - 15..].to_vec(); // -00001-of-00002
        tail[0] == b'-' && tail[6..10] == *b"-of-" && tail[1..6].iter().chain(&tail[10..]).all(u8::is_ascii_digit)
    };
    match split {
        true => stem[..stem.len() - 15].to_string(),
        false => stem.to_string(),
    }
}

fn invalid(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

/// Small GGUF files for the tests: settings and tensors as given, each tensor's data its bytes or zeros.
#[cfg(test)]
pub(crate) mod testfile {
    use std::path::{Path, PathBuf};

    pub enum V<'a> {
        U32(u32),
        Str(&'a str),
        U64s(&'a [u64]),
    }

    fn text(t: &str) -> Vec<u8> {
        [(t.len() as u64).to_le_bytes().as_slice(), t.as_bytes()].concat()
    }

    /// A folder of the tests' own, emptied.
    pub fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("keyhole-sources-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Writes the file: version 3, data aligned to 32.
    pub fn write(path: &Path, settings: &[(&str, V)], tensors: &[(&str, &[u64], u32, Option<Vec<u8>>)]) {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((settings.len() as u64).to_le_bytes());
        for (key, v) in settings {
            b.extend(text(key));
            match v {
                V::U32(n) => [4u32.to_le_bytes().as_slice(), &n.to_le_bytes()].iter().for_each(|p| b.extend(*p)),
                V::Str(s) => {
                    b.extend(8u32.to_le_bytes());
                    b.extend(text(s));
                }
                V::U64s(a) => {
                    b.extend(9u32.to_le_bytes());
                    b.extend(10u32.to_le_bytes());
                    b.extend((a.len() as u64).to_le_bytes());
                    a.iter().for_each(|n| b.extend(n.to_le_bytes()));
                }
            }
        }
        let sizes: Vec<usize> = tensors.iter().map(|(_, dims, typ, _)| crate::gguf::Tensor { dims: dims.to_vec(), typ: *typ, offset: 0, file: PathBuf::new() }.bytes()).collect();
        let mut offset = 0u64;
        for ((name, dims, typ, _), size) in tensors.iter().zip(&sizes) {
            b.extend(text(name));
            b.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| b.extend(d.to_le_bytes()));
            b.extend(typ.to_le_bytes());
            b.extend(offset.to_le_bytes());
            offset += (*size as u64).div_ceil(32) * 32;
        }
        b.resize(b.len().div_ceil(32) * 32, 0);
        for ((_, _, _, data), size) in tensors.iter().zip(&sizes) {
            let start = b.len();
            match data {
                Some(d) => b.extend(d),
                None => b.resize(start + size, 0),
            }
            b.resize(start + size.div_ceil(32) * 32, 0);
        }
        std::fs::write(path, b).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::testfile::{dir, write, V};
    use super::*;

    const ARCH: &str = "qwen4exp";

    /// The n-gram layer's settings of a model whose table is 32 wide and 8 rows long (two heads of 4 rows).
    fn ple_settings() -> Vec<(&'static str, V<'static>)> {
        vec![("general.architecture", V::Str(ARCH)), ("qwen4exp.embedding_length_per_layer_input", V::U32(32)), ("qwen4exp.ple.head_offsets", V::U64s(&[0, 4])), ("qwen4exp.ple.head_vocab_sizes", V::U64s(&[4, 4])), ("qwen4exp.ple.layers", V::U64s(&[1]))]
    }

    /// A model of two files as unsloth splits Qwen4-35B-A3B: its tensors in the first, the n-gram table alone in the
    /// second (`with_second`: written or not); and a table of its own in `table` (Q8_0, rows of `rows`).
    fn split_model(d: &Path, with_second: bool) -> PathBuf {
        let first = d.join("m-00001-of-00002.gguf");
        let mut settings = ple_settings();
        settings.extend([("split.count", V::U32(2)), ("split.tensors.count", V::U32(3)), ("split.no", V::U32(0))]);
        write(&first, &settings, &[("token_embd.weight", &[32, 4], gguf::Q8_0, None), ("blk.1.ple_key.weight", &[32, 2], gguf::Q8_0, None)]);
        if with_second {
            write(&d.join("m-00002-of-00002.gguf"), &[("split.count", V::U32(2)), ("split.tensors.count", V::U32(3)), ("split.no", V::U32(1))], &[(PLE, &[32, 8], gguf::IQ4_NL, None)]);
        }
        first
    }

    #[test]
    fn a_split_model_takes_the_table_from_ple() {
        let d = dir("split");
        let model = split_model(&d, true);
        let table = d.join("Qwen4-35B-A3B-PLE-Q8_0.gguf");
        write(&table, &ple_settings(), &[(PLE, &[32, 8], gguf::Q8_0, None)]);
        // Without --ple: the model's own, from its second file.
        let own = read_with(&model, None).unwrap();
        assert_eq!((own.tensors[PLE].typ, own.tensors[PLE].file.clone()), (gguf::IQ4_NL, d.join("m-00002-of-00002.gguf")));
        // With it: the table's file's, in its own packing, the model's second file there or not.
        for second in [true, false] {
            let model = split_model(&d, second);
            if !second {
                std::fs::remove_file(d.join("m-00002-of-00002.gguf")).unwrap();
            }
            let g = read_with(&model, Some(&table)).unwrap();
            assert_eq!((g.tensors[PLE].typ, g.tensors[PLE].file.clone(), g.tensors.len()), (gguf::Q8_0, table.clone(), 3), "second file there: {second}");
        }
        // The second file missing, and no table given: refused, naming the missing file, as before --ple.
        let said = read_with(&model, None).err().unwrap().to_string();
        assert!(said.contains("m-00002-of-00002.gguf"), "{said}");
    }

    #[test]
    fn a_split_s_file_or_an_engram_file_is_a_table() {
        let d = dir("shards");
        let model = d.join("fine-tune.gguf");
        write(&model, &ple_settings(), &[("token_embd.weight", &[32, 4], gguf::Q8_0, None), ("blk.1.ple_key.weight", &[32, 2], gguf::Q8_0, None)]);
        // unsloth's second file, read alone though its split counts two files (the first is not there).
        let shard = d.join("other-00002-of-00002.gguf");
        write(&shard, &[("split.count", V::U32(2)), ("split.tensors.count", V::U32(912)), ("split.no", V::U32(1))], &[(PLE, &[32, 8], gguf::IQ4_NL, None)]);
        // unsloth's engram file: split.count 1 and a count of tensors it does not hold.
        let engram = d.join("Qwen4-35B-A3B-engram-IQ4_NL.gguf_file");
        write(&engram, &[("split.count", V::U32(1)), ("split.tensors.count", V::U32(882)), ("split.no", V::U32(0))], &[(PLE, &[32, 8], gguf::IQ4_NL, None)]);
        // A split model's first file, whose second holds the table: read with its split.
        let whole = split_model(&d, true);
        for (ple, from) in [(&shard, shard.clone()), (&engram, engram.clone()), (&whole, d.join("m-00002-of-00002.gguf"))] {
            let g = read_with(&model, Some(ple)).unwrap_or_else(|e| panic!("{}: {e}", ple.display()));
            assert_eq!(g.tensors[PLE].file, from);
            assert!(require_table(&g, &model).is_ok());
        }
    }

    #[test]
    fn no_table_says_to_give_ple() {
        let d = dir("missing");
        let model = d.join("fine-tune.gguf");
        write(&model, &ple_settings(), &[("token_embd.weight", &[32, 4], gguf::Q8_0, None), ("blk.1.ple_key.weight", &[32, 2], gguf::Q8_0, None)]);
        let g = read_with(&model, None).unwrap();
        let said = require_table(&g, &model).err().unwrap().to_string();
        assert!(said.contains("has no per_layer_token_embd.weight") && said.contains("--ple FILE") && said.contains("engram"), "{said}");
        // A model with no n-gram layer needs none.
        let plain = d.join("plain.gguf");
        write(&plain, &[("general.architecture", V::Str(ARCH))], &[("token_embd.weight", &[32, 4], gguf::Q8_0, None)]);
        assert!(require_table(&read_with(&plain, None).unwrap(), &plain).is_ok());
    }

    #[test]
    fn a_table_of_another_shape_or_packing_or_none_is_refused() {
        let d = dir("refused");
        let model = d.join("fine-tune.gguf");
        write(&model, &ple_settings(), &[("token_embd.weight", &[32, 4], gguf::Q8_0, None), ("blk.1.ple_key.weight", &[32, 2], gguf::Q8_0, None)]);
        let cases: [(&str, &[u64], u32, &str); 3] = [("wide", &[64, 8], gguf::Q8_0, "32 wide"), ("short", &[32, 6], gguf::Q8_0, "reach row 8"), ("bf16", &[32, 8], gguf::BF16, "reads the table's rows in Q4_0, Q8_0, IQ4_NL, Q5_1")];
        for (name, dims, typ, want) in cases {
            let table = d.join(format!("{name}.gguf"));
            write(&table, &[], &[(PLE, dims, typ, None)]);
            let said = read_with(&model, Some(&table)).err().unwrap().to_string();
            assert!(said.contains(want), "{name}: {said}");
        }
        let none = d.join("none.gguf");
        write(&none, &[], &[("x.weight", &[32], gguf::F32, None)]);
        assert!(read_with(&model, Some(&none)).err().unwrap().to_string().contains("holds no per_layer_token_embd.weight"));
        // A split's missing file that held more than the table: refused, though the table is given.
        let first = d.join("big-00001-of-00002.gguf");
        let mut settings = ple_settings();
        settings.extend([("split.count", V::U32(2)), ("split.tensors.count", V::U32(5))]);
        write(&first, &settings, &[("token_embd.weight", &[32, 4], gguf::Q8_0, None), ("blk.1.ple_key.weight", &[32, 2], gguf::Q8_0, None)]);
        let table = d.join("table.gguf");
        write(&table, &ple_settings(), &[(PLE, &[32, 8], gguf::Q8_0, None)]);
        let said = read_with(&first, Some(&table)).err().unwrap().to_string();
        assert!(said.contains("big-00002-of-00002.gguf is not there") && said.contains("holds more than the table"), "{said}");
    }

    #[test]
    fn the_table_s_file_gives_the_settings_the_model_lacks() {
        let d = dir("settings");
        let model = d.join("bare.gguf");
        write(&model, &[("general.architecture", V::Str(ARCH))], &[("token_embd.weight", &[32, 4], gguf::Q8_0, None), ("blk.1.ple_key.weight", &[32, 2], gguf::Q8_0, None)]);
        let table = d.join("table.gguf");
        write(&table, &ple_settings(), &[(PLE, &[32, 8], gguf::Q8_0, None)]);
        let g = read_with(&model, Some(&table)).unwrap();
        assert_eq!((g.ints["qwen4exp.embedding_length_per_layer_input"], g.arrays["qwen4exp.ple.head_offsets"].clone()), (32, vec![0, 4]));
    }

    #[test]
    fn a_server_names_a_model_by_its_file() {
        for (path, name) in [("G:/m/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ4_XS"), ("Fable-Q4_K_M.gguf", "Fable-Q4_K_M"), ("x/engram-IQ4_NL.gguf_file", "engram-IQ4_NL"), ("a-1-of-2.gguf", "a-1-of-2")] {
            assert_eq!(display_name(Path::new(path)), name);
        }
    }

    /// A tensor given Q8_0 reads as ggml-quants.c would pack its weights: F16 weights decoded exactly, then each
    /// block by quantize_row_q8_0_ref (lora.rs `encode`); its size that of Q8_0.
    #[test]
    fn an_f16_tensor_reads_repacked_in_q8_0() {
        let d = dir("q8");
        let weights: Vec<f32> = (0..128).map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0).collect();
        let f16: Vec<u8> = weights.iter().flat_map(|&w| crate::lora::f16_bits(w).to_le_bytes()).collect();
        let path = d.join("f16.gguf");
        write(&path, &[], &[("blk.0.attn_q.weight", &[64, 2], gguf::F16, Some(f16.clone()))]);
        let mut g = gguf::read(&path).unwrap();
        g.as_q8_0("blk.0.attn_q.weight").unwrap();
        assert_eq!(g.tensor("blk.0.attn_q.weight", gguf::Q8_0).bytes(), 2 * 2 * 34);
        let got = g.bytes(&mut std::fs::File::open(&path).unwrap(), "blk.0.attn_q.weight", gguf::Q8_0).unwrap();
        let mut exact = vec![0f32; 128];
        crate::lora::decode(gguf::F16, &f16, &mut exact);
        let mut want = vec![0u8; 4 * 34];
        crate::lora::encode(gguf::Q8_0, &exact, &mut want);
        assert_eq!(got, want);
        // Each weight within half a step of its block's scale.
        let mut back = vec![0f32; 128];
        crate::lora::decode(gguf::Q8_0, &got, &mut back);
        for (block, (w, b)) in exact.chunks(32).zip(back.chunks(32)).enumerate() {
            let step = w.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            assert!(w.iter().zip(b).all(|(x, y)| (x - y).abs() <= step * 0.5 + 1e-6), "block {block}");
        }
        // A Q8_0 tensor stays as it is; a packing with no reading here is refused.
        write(&d.join("other.gguf"), &[], &[("a.weight", &[32], gguf::Q8_0, None), ("b.weight", &[32], gguf::IQ4_NL, None)]);
        let mut o = gguf::read(&d.join("other.gguf")).unwrap();
        o.as_q8_0("a.weight").unwrap();
        assert!(o.converted.is_empty());
        assert!(o.as_q8_0("b.weight").err().unwrap().to_string().contains("cannot repack"));
    }
}
