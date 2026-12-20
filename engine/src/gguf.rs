//! The GGUF header: where each tensor's bytes are in the file, the settings, the vocabulary.
//!
//! A model split into several files (`NAME-00001-of-00002.gguf`, ...; llama.cpp's gguf-split)
//! reads as one: given any of them, `read` reads them all, and each tensor knows its file.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// ggml tensor types the engine reads.
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q5_1: u32 = 7;
pub const Q8_0: u32 = 8;
pub const IQ4_NL: u32 = 20;
pub const BF16: u32 = 30;
pub const Q4_K: u32 = crate::kquants::Q4_K;
pub const Q5_K: u32 = crate::kquants::Q5_K;
pub const Q6_K: u32 = crate::kquants::Q6_K;
pub const IQ4_XS: u32 = crate::kquants::IQ4_XS;
pub const Q2_K: u32 = crate::kquants::Q2_K;
pub const Q3_K: u32 = crate::kquants::Q3_K;
pub const Q2_0: u32 = crate::kquants::Q2_0;
pub const IQ3_S: u32 = crate::kquants::IQ3_S;
pub const IQ3_XXS: u32 = crate::kquants::IQ3_XXS;
pub const IQ2_XXS: u32 = crate::kquants::IQ2_XXS;
pub const IQ2_XS: u32 = crate::kquants::IQ2_XS;
pub const IQ2_S: u32 = crate::kquants::IQ2_S;
pub const IQ1_S: u32 = crate::kquants::IQ1_S;
pub const IQ1_M: u32 = crate::kquants::IQ1_M;

pub struct Tensor {
    pub dims: Vec<u64>, // innermost first, as stored
    pub typ: u32,
    pub offset: u64,   // of its first byte in its file
    pub file: PathBuf, // the file it is in
}

/// ggml's tensor types, each with its number, its name and its block: weights, and the bytes they take.
/// Numbers ggml no longer gives a type are not here.
const TYPES: [(u32, &str, u64, u64); 34] = [
    (0, "F32", 1, 4),
    (1, "F16", 1, 2),
    (2, "Q4_0", 32, 18),
    (3, "Q4_1", 32, 20),
    (6, "Q5_0", 32, 22),
    (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34),
    (9, "Q8_1", 32, 36),
    (10, "Q2_K", 256, 84),
    (11, "Q3_K", 256, 110),
    (12, "Q4_K", 256, 144),
    (13, "Q5_K", 256, 176),
    (14, "Q6_K", 256, 210),
    (15, "Q8_K", 256, 292),
    (16, "IQ2_XXS", 256, 66),
    (17, "IQ2_XS", 256, 74),
    (18, "IQ3_XXS", 256, 98),
    (19, "IQ1_S", 256, 50),
    (20, "IQ4_NL", 32, 18),
    (21, "IQ3_S", 256, 110),
    (22, "IQ2_S", 256, 82),
    (23, "IQ4_XS", 256, 136),
    (24, "I8", 1, 1),
    (25, "I16", 1, 2),
    (26, "I32", 1, 4),
    (27, "I64", 1, 8),
    (28, "F64", 1, 8),
    (29, "IQ1_M", 256, 56),
    (30, "BF16", 1, 2),
    (34, "TQ1_0", 256, 54),
    (35, "TQ2_0", 256, 66),
    (39, "MXFP4", 32, 17),
    (41, "Q1_0", 128, 18),
    (42, "Q2_0", 64, 18),
];

/// The types the engine reads, of the files it runs: their fixed weights, experts, drafting heads, vision parts
/// and LoRA adapters.
pub const READ: [u32; 21] = [F32, F16, BF16, Q4_0, Q5_1, Q8_0, IQ4_NL, Q4_K, Q5_K, Q6_K, IQ4_XS, Q2_K, Q3_K, Q2_0, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S];

/// The weights of a block of ggml type `typ` and the bytes it takes, if ggml has the type.
fn block(typ: u32) -> Option<(u64, u64)> {
    TYPES.iter().find(|t| t.0 == typ).map(|t| (t.2, t.3))
}

/// The name of ggml type `typ` (Q8_0, IQ4_XS, ...), or its number where ggml has no such type.
pub fn type_name(typ: u32) -> String {
    TYPES.iter().find(|t| t.0 == typ).map_or_else(|| format!("ggml type {typ}"), |t| t.1.to_string())
}

impl Tensor {
    /// Its bytes in the file: its blocks, each of its type's size. `read` refuses a tensor whose rows are not
    /// whole blocks or whose size does not fit 64 bits.
    pub fn bytes(&self) -> usize {
        let (weights, bytes) = block(self.typ).unwrap_or_else(|| panic!("{} is not a tensor type", type_name(self.typ)));
        (self.dims.iter().product::<u64>() / weights * bytes) as usize
    }
}

pub struct Gguf {
    pub ints: HashMap<String, u64>,       // every integer-valued setting
    pub floats: HashMap<String, f64>,     // every float-valued setting
    pub strings: HashMap<String, String>, // every string-valued setting (general.architecture, tokenizer.ggml.pre, ...)
    pub arrays: HashMap<String, Vec<u64>>, // every array of integers but the token types
    pub tokens: Vec<String>,          // the vocabulary, as stored
    pub merges: Vec<String>,          // byte-pair merges, best first, each "left right"
    pub token_types: Vec<u32>,        // per token: 1 normal, 2 unknown, 3 control, 4 user-defined, 6 byte, ...
    pub tensors: HashMap<String, Tensor>,
    /// The tensors `take` gave another file's entry: `bytes` reads them from their own file.
    pub taken: HashSet<String>,
    /// With KEYHOLE_LORA, the adapter that `bytes` merges into the tensors it names (lora.rs).
    pub lora: Option<crate::lora::Adapter>,
    /// With KEYHOLE_LORA, the tensors its adapter names that the file holds in a K-quant, by the file's packing:
    /// their entries say Q8_0, and `bytes` reads them as the file packs them and gives them in Q8_0, the adapter
    /// added (lora.rs, `Adapter::promote`).
    pub promoted: HashMap<String, u32>,
    /// The tensors `as_q8_0` gave Q8_0 in place of their file's packing, each with its entry as stored: `bytes` reads
    /// that and repacks it. Empty but for a file whose packings the engine has no product for where they are
    /// (qwen4/fit.rs: a fine-tune's F16 tensors, K-quants in a mixer).
    pub converted: HashMap<String, Tensor>,
}

impl Gguf {
    /// Gives the tensors that `which` chooses, of those this file and `other` (a file of the same
    /// model) both hold, the other's entry: its packing, offset and file. Their shapes must agree.
    /// Returns how many were given. For measuring two files of one model (KEYHOLE_MIX, qwen4.rs).
    pub fn take(&mut self, other: Gguf, which: impl Fn(&str, &Tensor, &Tensor) -> bool) -> usize {
        for (name, theirs) in other.tensors {
            if self.tensors.get(&name).is_some_and(|own| which(&name, own, &theirs)) {
                assert!(self.tensors[&name].dims == theirs.dims, "{name} is of another shape in the other file");
                self.tensors.insert(name.clone(), theirs);
                self.taken.insert(name);
            }
        }
        self.taken.len()
    }

    /// The integer setting whose key ends with `suffix`, e.g. ".block_count".
    pub fn int(&self, suffix: &str) -> u64 {
        let found = self.ints.iter().find(|(key, _)| key.ends_with(suffix));
        *found.unwrap_or_else(|| panic!("the model file has no {suffix} setting")).1
    }

    pub fn float(&self, suffix: &str) -> f64 {
        let found = self.floats.iter().find(|(key, _)| key.ends_with(suffix));
        *found.unwrap_or_else(|| panic!("the model file has no {suffix} setting")).1
    }

    pub fn tensor(&self, name: &str, typ: u32) -> &Tensor {
        self.stored(name, typ).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Tensor `name`, which the engine reads in packing `typ`; an error that names the file where it has no such tensor
    /// or holds it in another packing.
    pub fn stored(&self, name: &str, typ: u32) -> io::Result<&Tensor> {
        let Some(t) = self.tensors.get(name) else {
            let file = self.tensors.get("token_embd.weight").or_else(|| self.tensors.values().next()).map_or(String::new(), |t| format!("{}: ", t.file.display()));
            return Err(invalid(format!("{file}the file has no tensor {name}")));
        };
        if t.typ != typ {
            return Err(invalid(format!("{}: tensor {name} is {}, where the engine reads it in {}", t.file.display(), type_name(t.typ), type_name(typ))));
        }
        Ok(t)
    }

    /// Refuses a file that holds a tensor of a type the engine does not read (READ), naming the first such
    /// tensor by name, its type, and how many others there are: a file of another quantization (TQ1_0, TQ2_0, ...)
    /// is refused at the load and not part way through it.
    pub fn readable(&self) -> io::Result<()> {
        let mut others: Vec<(&String, &Tensor)> = self.tensors.iter().filter(|(_, t)| !READ.contains(&t.typ)).collect();
        others.sort_by_key(|(name, _)| *name);
        let Some((name, t)) = others.first() else { return Ok(()) };
        let more = match others.len() {
            1 => String::new(),
            n => format!(" (and {} more tensors are of types the engine does not read)", n - 1),
        };
        let read: Vec<String> = READ.iter().map(|&typ| type_name(typ)).collect();
        Err(invalid(format!("{}: tensor {name} is {}{more}; the engine reads {}", t.file.display(), type_name(t.typ), read.join(", "))))
    }

    /// A whole tensor, packed as stored (with an adapter's pair merged into it, if `lora` has one); one that
    /// `as_q8_0` converted, read as stored and repacked in Q8_0 first.
    pub fn bytes(&self, file: &mut File, name: &str, typ: u32) -> io::Result<Vec<u8>> {
        let t = self.stored(name, typ)?;
        if let Some(stored) = self.converted.get(name) {
            let named = |e: io::Error| io::Error::new(e.kind(), format!("{}: tensor {name}: {e}", stored.file.display()));
            let mut raw = vec![0; stored.bytes()];
            let mut own = File::open(&stored.file).map_err(named)?;
            own.seek(SeekFrom::Start(stored.offset)).and_then(|_| own.read_exact(&mut raw)).map_err(named)?;
            let mut bytes = to_q8_0(stored, &raw);
            if let Some(lora) = &self.lora {
                lora.merge(name, t, &mut bytes);
            }
            return Ok(bytes);
        }
        let stored = self.promoted.get(name).and_then(|&typ| crate::kquants::Kq::of(typ));
        let cols = t.dims[0] as usize;
        let mut bytes = vec![0; stored.map_or(t.bytes(), |kq| kq.row_bytes(cols) * (t.dims.iter().skip(1).product::<u64>() as usize))];
        let named = |e: io::Error| io::Error::new(e.kind(), format!("{}: tensor {name}: {e}", t.file.display()));
        let mut own = match self.taken.contains(name) {
            true => Some(File::open(&t.file).map_err(named)?),
            false => None,
        };
        let file = own.as_mut().unwrap_or(file);
        file.seek(SeekFrom::Start(t.offset)).and_then(|_| file.read_exact(&mut bytes)).map_err(named)?;
        if let Some(lora) = &self.lora {
            if let Some(kq) = stored {
                return Ok(lora.promote(name, kq, cols, &bytes));
            }
            lora.merge(name, t, &mut bytes);
        }
        Ok(bytes)
    }

    pub fn f32s(&self, file: &mut File, name: &str) -> io::Result<Vec<f32>> {
        Ok(f32s(&self.bytes(file, name, F32)?))
    }

    /// Gives tensor `name` the packing Q8_0, for the products the engine runs in Q8_0: `bytes` then reads it as its
    /// file has it, as f32 (F32, F16, BF16, Q8_0, the K-quants and IQ4_XS, each as ggml dequantizes it) and repacks
    /// each row as ggml-quants.c's quantize_row_q8_0_ref does. Not the file's bits: a Q8_0 tensor of the file is
    /// never converted (nothing to do), and an F16 one loses what Q8_0 does not hold (some 0.4% of a block's largest
    /// weight at most). Refused: a packing with no such reading here, rows that are not whole blocks of 32.
    pub fn as_q8_0(&mut self, name: &str) -> io::Result<()> {
        let t = self.tensors.get(name).ok_or_else(|| invalid(format!("the model file has no tensor {name}")))?;
        if t.typ == Q8_0 {
            return Ok(());
        }
        let readable = matches!(t.typ, F32 | F16 | BF16) || crate::kquants::Kq::of(t.typ).is_some();
        if !readable || t.dims.first().is_none_or(|&cols| cols % 32 != 0) {
            return Err(invalid(format!("{}: tensor {name} is {} {:?}, which the engine cannot repack in Q8_0 for its products", t.file.display(), type_name(t.typ), t.dims)));
        }
        let q8 = Tensor { dims: t.dims.clone(), typ: Q8_0, offset: t.offset, file: t.file.clone() };
        let stored = self.tensors.insert(name.to_string(), q8).expect("the tensor is there");
        self.converted.insert(name.to_string(), stored);
        Ok(())
    }
}

/// A tensor's bytes as `stored` packs them, repacked in Q8_0 row by row (`Gguf::as_q8_0`).
fn to_q8_0(stored: &Tensor, raw: &[u8]) -> Vec<u8> {
    let cols = stored.dims[0] as usize;
    let rows = (stored.dims.iter().product::<u64>() / stored.dims[0]) as usize;
    let row_in = raw.len() / rows.max(1);
    let mut out = vec![0u8; rows * cols / 32 * 34];
    let mut row = vec![0f32; cols];
    for (from, to) in raw.chunks_exact(row_in).zip(out.chunks_exact_mut(cols / 32 * 34)) {
        match crate::kquants::Kq::of(stored.typ) {
            Some(kq) => kq.dequantize(from, &mut row),
            None => crate::lora::decode(stored.typ, from, &mut row),
        }
        crate::lora::encode(Q8_0, &row, to);
    }
    out
}

/// Tokens -> text. The vocabulary is stored GPT-2 style: one character per byte, with the
/// bytes that do not print (space, newline, ...) moved up to U+0100 and beyond.
pub fn text(vocab: &[String], ids: &[u32]) -> String {
    String::from_utf8_lossy(&bytes(vocab, ids)).into_owned()
}

/// The bytes of the tokens' text. A character can span two tokens, so one token's bytes may be half a character.
pub fn bytes(vocab: &[String], ids: &[u32]) -> Vec<u8> {
    let mut bytes = vec![];
    for &id in ids {
        for c in vocab[id as usize].chars().map(|c| c as u32) {
            bytes.push(match c {
                0..=255 => c,
                256..=288 => c - 256,       // bytes 0..=32
                289..=322 => c - 289 + 127, // bytes 127..=160
                323 => 173,
                _ => b'?' as u32,
            } as u8);
        }
    }
    bytes
}

pub fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn invalid(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

/// The most a header may take: the vocabulary, its merges and the tensors' list of today's files take some
/// 10 MB. The lengths a header states are held against this and against what is left of its file before
/// anything is allocated for them.
const HEADER: u64 = 128 << 20;

/// A header being read: the file, and what is left of it and of HEADER.
struct Header {
    r: BufReader<File>,
    file_left: u64,
    room_left: u64,
}

impl Header {
    /// Takes `n` bytes of what is left, for `what`; refused if the file or HEADER has fewer.
    fn room(&mut self, n: u64, what: &str) -> io::Result<()> {
        self.fits(n, what)?;
        (self.file_left, self.room_left) = (self.file_left - n, self.room_left - n);
        Ok(())
    }

    /// Whether `n` bytes are left for `what`, in the file and in HEADER.
    fn fits(&self, n: u64, what: &str) -> io::Result<()> {
        if n > self.file_left {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("the header asks for {n} bytes for {what}, and the file has {} more: it is cut short (is it still downloading?) or damaged", self.file_left)));
        }
        if n > self.room_left {
            return Err(invalid(format!("the header asks for {n} bytes for {what}, past the {} MiB a header may take: the file is damaged or not a model's", HEADER >> 20)));
        }
        Ok(())
    }

    fn bytes<const N: usize>(&mut self, what: &str) -> io::Result<[u8; N]> {
        self.room(N as u64, what)?;
        let mut b = [0; N];
        self.r.read_exact(&mut b)?;
        Ok(b)
    }

    fn u32(&mut self, what: &str) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(what)?))
    }

    fn u64(&mut self, what: &str) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(what)?))
    }

    fn string(&mut self, what: &str) -> io::Result<String> {
        let n = self.u64(what)?;
        self.room(n, what)?;
        let mut b = vec![0; n as usize];
        self.r.read_exact(&mut b)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }

    /// Consumes one value of GGUF type `t`, the value of setting `key`.
    fn value(&mut self, t: u32, key: &str) -> io::Result<Value> {
        let size = match t {
            8 => return Ok(Value::Str(self.string(key)?)),
            9 => return self.array(key),
            t => scalar(t).ok_or_else(|| invalid(format!("setting {key} is of GGUF value type {t}, which GGUF does not have")))?,
        };
        let mut b = [0u8; 8];
        self.room(size as u64, key)?;
        self.r.read_exact(&mut b[..size])?;
        Ok(match t {
            6 => Value::Float(f32::from_le_bytes(b[..4].try_into().unwrap()) as f64),
            12 => Value::Float(f64::from_le_bytes(b)),
            7 => Value::Other,
            _ => Value::Int(u64::from_le_bytes(b)),
        })
    }

    /// An array: its values' type and count, then the values, each a string or a number. An array of arrays
    /// is refused, as llama.cpp refuses it, and so is a count the bytes left cannot hold.
    fn array(&mut self, key: &str) -> io::Result<Value> {
        let (of, n) = (self.u32(key)?, self.u64(key)?);
        let least = match of {
            8 => 8, // a string's length
            9 => return Err(invalid(format!("setting {key} is an array of arrays, which GGUF readers do not read"))),
            of => scalar(of).ok_or_else(|| invalid(format!("setting {key} is an array of GGUF value type {of}, which GGUF does not have")))?,
        };
        self.fits(n.checked_mul(least as u64).unwrap_or(u64::MAX), &format!("the {n} values of {key}"))?;
        if of == 8 {
            let mut strings = vec![];
            for _ in 0..n {
                strings.push(self.string(key)?);
            }
            return Ok(Value::Strings(strings));
        }
        let mut ints = vec![];
        for _ in 0..n {
            if let Value::Int(v) = self.value(of, key)? {
                ints.push(v);
            }
        }
        Ok(if matches!(of, 0..=5 | 10 | 11) { Value::Ints(ints) } else { Value::Other })
    }
}

/// The size of a GGUF scalar value type.
fn scalar(t: u32) -> Option<usize> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

enum Value {
    Int(u64),
    Float(f64),
    Str(String),
    Strings(Vec<String>),
    Ints(Vec<u64>), // an array of integers of any width
    Other,
}

/// The header of a model: of this file, or if it is one of several (`split.count`), of all of them.
pub fn read(path: &Path) -> io::Result<Gguf> {
    read_split(path, false).map(|(g, _)| g)
}

/// `read`, and with `missing_ok` a file of the split that is not there is passed over and named in the list returned
/// (no other refusal is passed over); the count of tensors (`split.tensors.count`) is then the caller's to hold the
/// files read against (sources.rs: the n-gram table's file, given apart with --ple).
pub fn read_split(path: &Path, missing_ok: bool) -> io::Result<(Gguf, Vec<PathBuf>)> {
    let mut g = read_one(path)?;
    let mut missing = vec![];
    let count = g.ints.get("split.count").copied().unwrap_or(1);
    if count > 1 {
        // llama.cpp's names: NAME-00001-of-00002.gguf, ... (or .gguf_file, as unsloth names some of its files)
        let name = path.to_string_lossy();
        let ext = if name.ends_with(".gguf_file") { ".gguf_file" } else { ".gguf" };
        let end = format!("-of-{count:05}{ext}");
        let stem = name.strip_suffix(&end).and_then(|s| s.get(..s.len().saturating_sub(6))).ok_or_else(|| invalid(format!("{name} is one of {count} files but not named as such")))?;
        for i in 1..=count {
            let other = PathBuf::from(format!("{stem}-{i:05}{end}"));
            if other.as_path() == path {
                continue;
            }
            if missing_ok && !other.exists() {
                missing.push(other);
                continue;
            }
            let o = read_one(&other).map_err(|e| io::Error::new(e.kind(), format!("{e} (the model is in {count} files; this is its file {i})")))?;
            g.tensors.extend(o.tensors);
            // A setting in several files (split.no) keeps the value it has in `path`.
            o.ints.into_iter().for_each(|(k, v)| _ = g.ints.entry(k).or_insert(v));
            o.floats.into_iter().for_each(|(k, v)| _ = g.floats.entry(k).or_insert(v));
            o.strings.into_iter().for_each(|(k, v)| _ = g.strings.entry(k).or_insert(v));
            o.arrays.into_iter().for_each(|(k, v)| _ = g.arrays.entry(k).or_insert(v));
            for (mine, theirs) in [(&mut g.tokens, o.tokens), (&mut g.merges, o.merges)] {
                if mine.is_empty() {
                    *mine = theirs;
                }
            }
            if g.token_types.is_empty() {
                g.token_types = o.token_types;
            }
        }
        let total = g.ints.get("split.tensors.count").copied();
        if missing.is_empty() && total.is_some_and(|t| t != g.tensors.len() as u64) {
            return Err(invalid(format!("{name}: its {count} files hold {} tensors, not {total:?}", g.tensors.len())));
        }
    }
    Ok((g, missing))
}

/// The header of one file alone, whatever its `split.count` says (sources.rs: a split's file that holds the n-gram
/// table, given with --ple, read without the model's other files).
pub fn read_alone(path: &Path) -> io::Result<Gguf> {
    read_one(path)
}

/// The header of one file. Every refusal names the file and says what is wrong with it.
fn read_one(path: &Path) -> io::Result<Gguf> {
    read_file(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
}

fn read_file(path: &Path) -> io::Result<Gguf> {
    let file = File::open(path)?;
    let length = file.metadata()?.len();
    let mut r = Header { r: BufReader::with_capacity(1 << 20, file), file_left: length, room_left: HEADER };
    if &r.bytes::<4>("its first four bytes").map_err(|_| invalid("it is not a GGUF file".into()))? != b"GGUF" {
        return Err(invalid("it is not a GGUF file".into()));
    }
    match r.u32("its version")? {
        2 | 3 => {}
        1 => return Err(invalid("it is a GGUF file of version 1, an old form that neither the engine nor llama.cpp reads: a file of the model made by a newer llama.cpp is needed".into())),
        v => return Err(invalid(format!("it is a GGUF file of version {v}; the engine reads versions 2 and 3"))),
    }
    let (n_tensors, n_settings) = (r.u64("its count of tensors")?, r.u64("its count of settings")?);
    // A setting takes 13 bytes at least, a tensor's entry 24.
    let least = n_settings.checked_mul(13).and_then(|s| n_tensors.checked_mul(24).and_then(|t| s.checked_add(t)));
    if least.is_none_or(|least| r.fits(least, "").is_err()) {
        return Err(invalid(format!("its header counts {n_settings} settings and {n_tensors} tensors, more than its {length} bytes can hold: the file is damaged or not a model's")));
    }
    let (mut ints, mut floats, mut strings, mut tokens) = (HashMap::new(), HashMap::new(), HashMap::new(), vec![]);
    let (mut merges, mut token_types, mut arrays) = (vec![], vec![], HashMap::new());
    for _ in 0..n_settings {
        let key = r.string("a setting's name")?;
        let t = r.u32(&key)?;
        match r.value(t, &key)? {
            Value::Int(v) => drop(ints.insert(key, v)),
            Value::Float(v) => drop(floats.insert(key, v)),
            Value::Str(v) => drop(strings.insert(key, v)),
            Value::Strings(v) if key == "tokenizer.ggml.tokens" => tokens = v,
            Value::Strings(v) if key == "tokenizer.ggml.merges" => merges = v,
            Value::Ints(v) if key == "tokenizer.ggml.token_type" => token_types = v.iter().map(|&t| t as u32).collect(),
            Value::Ints(v) => drop(arrays.insert(key, v)),
            _ => {}
        }
    }
    let mut tensors = Vec::new();
    for _ in 0..n_tensors {
        let name = r.string("a tensor's name")?;
        let n_dims = r.u32(&name)?;
        if n_dims > 4 {
            return Err(invalid(format!("tensor {name} has {n_dims} dimensions; ggml's have 4 at most")));
        }
        let dims = (0..n_dims).map(|_| r.u64(&name)).collect::<io::Result<Vec<_>>>()?;
        let (typ, offset) = (r.u32(&name)?, r.u64(&name)?);
        let (weights, bytes) = block(typ).ok_or_else(|| invalid(format!("tensor {name} is of ggml type {typ}, which ggml does not have")))?;
        if dims.first().is_some_and(|&d| d % weights != 0) {
            return Err(invalid(format!("tensor {name}'s rows of {} weights are not whole blocks of {} ({weights} weights)", dims[0], type_name(typ))));
        }
        // Its weights and bytes, as `Tensor::bytes` counts them, in 64 bits (ggml counts weights in an i64).
        let weights_in = dims.iter().try_fold(1u64, |n, &d| n.checked_mul(d)).filter(|&n| n <= i64::MAX as u64);
        if weights_in.and_then(|n| (n / weights).checked_mul(bytes)).is_none() {
            return Err(invalid(format!("tensor {name} is {dims:?}, more weights than ggml counts")));
        }
        tensors.push((name, Tensor { dims, typ, offset, file: path.to_path_buf() }));
    }
    // Offsets in the header count from the start of the data, which is aligned.
    let align = ints.get("general.alignment").copied().unwrap_or(32);
    if !align.is_power_of_two() {
        return Err(invalid(format!("its general.alignment is {align}, not a power of two as llama.cpp writes it: the file is damaged")));
    }
    let data = (length - r.file_left).div_ceil(align).saturating_mul(align);
    for (name, t) in &mut tensors {
        t.offset = t.offset.saturating_add(data);
        // A file cut short (a download not finished) ends before its last tensors do.
        if t.offset.checked_add(t.bytes() as u64).is_none_or(|end| end > length) {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("tensor {name} takes {} bytes from byte {}, and the file ends at byte {length}: it is cut short (is it still downloading?)", t.bytes(), t.offset)));
        }
    }
    Ok(Gguf { ints, floats, strings, arrays, tokens, merges, token_types, tensors: tensors.into_iter().collect(), taken: HashSet::new(), lora: None, promoted: HashMap::new(), converted: HashMap::new() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiers::Trace;

    #[test]
    fn a_k_quant_tensor_takes_its_blocks_bytes() {
        // An expert's matrices of 2,048 by 512 (a model as wide as Qwen4-35B-A3B, with experts as wide),
        // in Q4_K and Q6_K; and Q8_0's and F32's sizes as they were.
        let tensor = |typ: u32, dims: &[u64]| Tensor { dims: dims.to_vec(), typ, offset: 0, file: PathBuf::new() };
        assert_eq!(tensor(Q4_K, &[2048, 512]).bytes(), 589_824);
        assert_eq!(tensor(Q6_K, &[512, 2048]).bytes(), 860_160);
        assert_eq!(tensor(Q4_K, &[2048, 512, 256]).bytes(), 256 * 589_824);
        assert_eq!((tensor(Q8_0, &[2560, 2]).bytes(), tensor(F32, &[7]).bytes()), (2 * 2720, 28));
    }

    /// A string as GGUF stores one: its length, then its bytes.
    fn text(t: &str) -> Vec<u8> {
        [(t.len() as u64).to_le_bytes().as_slice(), t.as_bytes()].concat()
    }

    /// A setting: its name, its GGUF value type, its value's bytes.
    fn setting(key: &str, typ: u32, value: &[u8]) -> Vec<u8> {
        [text(key), typ.to_le_bytes().to_vec(), value.to_vec()].concat()
    }

    /// A tensor's entry: name, dimensions, ggml type, offset in the data.
    fn entry(name: &str, dims: &[u64], typ: u32, offset: u64) -> Vec<u8> {
        let mut b = text(name);
        b.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| b.extend(d.to_le_bytes()));
        b.extend(typ.to_le_bytes());
        b.extend(offset.to_le_bytes());
        b
    }

    /// A file: the magic, `version`, the counts, the settings, the tensors' entries, zeros to 32 bytes, and
    /// `data` bytes of data.
    fn file(version: u32, settings: &[Vec<u8>], tensors: &[Vec<u8>], data: usize) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(version.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((settings.len() as u64).to_le_bytes());
        settings.iter().chain(tensors).for_each(|part| b.extend(part));
        b.resize(b.len().div_ceil(32) * 32 + data, 0);
        b
    }

    /// `bytes` written to a file of the tests' own folder, named `name`, and read.
    fn read_bytes(name: &str, bytes: &[u8]) -> io::Result<Gguf> {
        let dir = std::env::temp_dir().join(format!("keyhole-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{name}.gguf"));
        std::fs::write(&path, bytes).unwrap();
        read(&path)
    }

    /// The refusal of a file, as text.
    fn refusal(name: &str, bytes: &[u8]) -> String {
        match read_bytes(name, bytes) {
            Ok(_) => panic!("{name} was read"),
            Err(e) => e.to_string(),
        }
    }

    const U32: u32 = 4;
    const ARRAY: u32 = 9;
    const STRING: u32 = 8;

    #[test]
    fn a_small_file_reads() {
        let mut tokens = [STRING.to_le_bytes().as_slice(), &2u64.to_le_bytes()].concat();
        tokens.extend(text("a"));
        tokens.extend(text("bc"));
        let settings = [setting("tokenizer.ggml.tokens", ARRAY, &tokens), setting("general.alignment", U32, &32u32.to_le_bytes())];
        let bytes = file(3, &settings, &[entry("x.weight", &[8, 2], F32, 0)], 64);
        let g = read_bytes("small", &bytes).unwrap();
        assert_eq!((g.tokens, g.ints["general.alignment"]), (vec!["a".to_string(), "bc".to_string()], 32));
        let x = &g.tensors["x.weight"];
        assert_eq!((x.dims.as_slice(), x.offset, x.bytes()), ([8, 2].as_slice(), bytes.len() as u64 - 64, 64));
    }

    /// Lengths and counts the file cannot hold are refused before anything is allocated for them, and so
    /// are what GGUF readers refuse: version 1, arrays of arrays, an alignment that is not a power of two,
    /// more than 4 dimensions, a type ggml does not have, rows that are not whole blocks, a size past 64 bits.
    #[test]
    fn a_header_that_cannot_be_is_refused() {
        let x = || vec![entry("x.weight", &[8], F32, 0)];
        // Version 1 counted in 32 bits: its first key's length and letters read as one huge count.
        let mut v1 = b"GGUF".to_vec();
        v1.extend(1u32.to_le_bytes());
        v1.extend([1u32, 1].map(u32::to_le_bytes).concat());
        v1.extend(setting("general.architecture", STRING, &text("qwen4exp")));
        assert!(refusal("v1", &v1).contains("version 1"));
        assert!(refusal("v4", &file(4, &[], &x(), 32)).contains("version 4"));
        // A string of 2^62 bytes, and one of 1 GiB, in a file of some hundred bytes.
        for (name, n) in [("huge-string", 1u64 << 62), ("long-string", 1 << 30)] {
            let bad = [(n).to_le_bytes().as_slice(), b"abc"].concat();
            assert!(refusal(name, &file(3, &[[bad, STRING.to_le_bytes().to_vec()].concat()], &[], 0)).contains("cut short"));
        }
        // 2^40 numbers of 4 bytes; an array of arrays.
        let many = [U32.to_le_bytes().as_slice(), &(1u64 << 40).to_le_bytes()].concat();
        assert!(refusal("many", &file(3, &[setting("a", ARRAY, &many)], &[], 0)).contains("values of a"));
        let nested = [ARRAY.to_le_bytes().as_slice(), &1u64.to_le_bytes(), &U32.to_le_bytes(), &1u64.to_le_bytes(), &7u32.to_le_bytes()].concat();
        assert!(refusal("nested", &file(3, &[setting("a", ARRAY, &nested)], &[], 0)).contains("array of arrays"));
        // Counts of settings and tensors no file of its size holds.
        let mut counts = file(3, &[], &[], 0);
        counts[8..16].copy_from_slice(&(1u64 << 60).to_le_bytes());
        assert!(refusal("counts", &counts).contains("tensors"));
        for (name, align) in [("align-0", 0u32), ("align-48", 48)] {
            assert!(refusal(name, &file(3, &[setting("general.alignment", U32, &align.to_le_bytes())], &x(), 32)).contains("alignment"));
        }
        assert!(refusal("dims", &file(3, &[], &[entry("x.weight", &[8, 1, 1, 1, 1], F32, 0)], 32)).contains("5 dimensions"));
        assert!(refusal("type", &file(3, &[], &[entry("x.weight", &[32], 4, 0)], 32)).contains("ggml type 4"));
        assert!(refusal("blocks", &file(3, &[], &[entry("x.weight", &[33], Q8_0, 0)], 64)).contains("whole blocks of Q8_0"));
        assert!(refusal("weights", &file(3, &[], &[entry("x.weight", &[1 << 32, 1 << 32], F32, 0)], 32)).contains("more weights"));
    }

    /// Every refusal names its file; a file of a split model that is missing is named as such; a file cut
    /// short, its header whole but not its tensors' data, is refused at the read, before any tensor is.
    #[test]
    fn a_missing_or_cut_file_is_named() {
        let x = |dims: &[u64]| vec![entry("x.weight", dims, F32, 0)];
        let dir = std::env::temp_dir().join(format!("keyhole-gguf-{}", std::process::id()));
        let named = |name: &str, said: &str| said.contains(&dir.join(format!("{name}.gguf")).display().to_string());
        let said = refusal("v4-named", &file(4, &[], &x(&[8]), 32));
        assert!(named("v4-named", &said), "{said}");
        // 32 bytes of data where the tensor takes 64; a tensor of 4 TB in a file of some hundred bytes.
        let said = refusal("cut", &file(3, &[], &x(&[16]), 32));
        assert!(named("cut", &said) && said.contains("tensor x.weight takes 64 bytes") && said.contains("cut short"), "{said}");
        assert!(refusal("tb", &file(3, &[], &x(&[1 << 20, 1 << 20]), 32)).contains("cut short"));
        // The first of two files, without the second.
        let split = [setting("split.count", 2, &2u16.to_le_bytes())];
        let said = refusal("pair-00001-of-00002", &file(3, &split, &x(&[8]), 32));
        assert!(named("pair-00002-of-00002", &said) && said.contains("file 2"), "{said}");
        let said = Trace::read(&dir.join("no-such-warm.bin")).err().unwrap().to_string();
        assert!(said.contains("no-such-warm.bin"), "{said}");
    }

    /// A file with a tensor of a type ggml has and the engine does not read is read, and refused as a model by
    /// `readable` with the tensor and the type named; the experts' store names an expert matrix of such a type.
    #[test]
    fn a_type_the_engine_does_not_read_is_named() {
        let tensors = [entry("a.weight", &[256], 35, 0), entry("b.weight", &[32], Q8_0, 128), entry("c.weight", &[256], 34, 192)];
        let g = read_bytes("tq2", &file(3, &[], &tensors, 320)).unwrap();
        let said = g.readable().err().unwrap().to_string();
        assert!(said.contains("tensor a.weight is TQ2_0 (and 1 more tensors") && said.contains("reads F32, F16, BF16, Q4_0, Q5_1, Q8_0, IQ4_NL, Q4_K, Q5_K, Q6_K, IQ4_XS, Q2_K, Q3_K, Q2_0, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S"), "{said}");
        let all = read_bytes("read-types", &file(3, &[], &[entry("b.weight", &[32, 4], Q8_0, 0), entry("k.weight", &[256], Q5_K, 160)], 352)).unwrap();
        assert!(all.readable().is_ok());
        // The store's own refusal, for a file whose experts are TQ2_0.
        let settings = [setting("general.architecture", STRING, &text("qwen4exp")), setting("qwen4exp.block_count", U32, &1u32.to_le_bytes()), setting("qwen4exp.expert_used_count", U32, &1u32.to_le_bytes()), setting("qwen4exp.embedding_length", U32, &256u32.to_le_bytes())];
        let experts = ["gate", "up", "down"].map(|part| entry(&format!("blk.0.ffn_{part}_exps.weight"), &[256, 256, 2], 35, 0));
        let path = std::env::temp_dir().join(format!("keyhole-gguf-{}", std::process::id())).join("tq2-experts.gguf");
        std::fs::write(&path, file(3, &settings, &experts, 2 * 256 * 66)).unwrap();
        let said = crate::store::Store::open(&path, 1 << 30, None).err().unwrap().to_string();
        assert!(said.contains("blk.0.ffn_gate_exps.weight is TQ2_0"), "{said}");
    }

    /// RAM that holds no more experts than a token uses a layer (`--ram-gb 0`) is an error that says so, where it was an
    /// assertion.
    #[test]
    fn too_little_ram_for_the_experts_is_said() {
        let settings = [setting("general.architecture", STRING, &text("qwen4exp")), setting("qwen4exp.block_count", U32, &1u32.to_le_bytes()), setting("qwen4exp.expert_used_count", U32, &1u32.to_le_bytes()), setting("qwen4exp.embedding_length", U32, &256u32.to_le_bytes())];
        let experts = ["gate", "up", "down"].map(|part| entry(&format!("blk.0.ffn_{part}_exps.weight"), &[256, 256, 2], IQ4_NL, 0));
        let path = std::env::temp_dir().join(format!("keyhole-gguf-{}", std::process::id())).join("iq4-experts.gguf");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, file(3, &settings, &experts, 2 * 256 * 256 / 32 * 18)).unwrap();
        let said = crate::store::Store::open(&path, 0, None).err().unwrap().to_string();
        assert!(said.contains("hold 0, and a token uses 1 a layer: --ram-gb takes more"), "{said}");
    }

    /// The experts' tensors that a file lacks, or holds in another shape, are errors that name the file and the tensor,
    /// before any RAM is taken, where they were assertions; and a tensor the load reads in a packing the file has not.
    #[test]
    fn experts_a_file_lacks_are_named() {
        let settings = |blocks: u32| [setting("general.architecture", STRING, &text("qwen4exp")), setting("qwen4exp.block_count", U32, &blocks.to_le_bytes()), setting("qwen4exp.expert_used_count", U32, &1u32.to_le_bytes()), setting("qwen4exp.embedding_length", U32, &256u32.to_le_bytes())];
        let layer = |l: usize, down: [u64; 3]| ["gate", "up", "down"].map(|part| entry(&format!("blk.{l}.ffn_{part}_exps.weight"), if part == "down" { &down } else { &[256, 256, 2] }, IQ4_NL, 0));
        let dir = std::env::temp_dir().join(format!("keyhole-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let open = |name: &str, blocks: u32, tensors: &[Vec<u8>]| {
            let path = dir.join(format!("{name}.gguf"));
            std::fs::write(&path, file(3, &settings(blocks), tensors, 2 * 256 * 256 / 32 * 18)).unwrap();
            crate::store::Store::open(&path, 1 << 30, None).err().map_or_else(|| "opened".to_string(), |e| e.to_string())
        };
        // Two blocks, the experts of the first alone.
        let said = open("one-layer", 2, &layer(0, [256, 256, 2]));
        assert!(said.contains("one-layer.gguf: the model file has no tensor blk.1.ffn_gate_exps.weight: it is not a complete"), "{said}");
        // A down matrix of another shape than layer 0's gate says.
        let said = open("bad-down", 1, &layer(0, [256, 128, 2]));
        assert!(said.contains("blk.0.ffn_down_exps.weight is IQ4_NL [256, 128, 2]"), "{said}");
        // A tensor the load reads as F32 that the file holds in F16 (`Gguf::bytes`), named with its file.
        let g = read_bytes("f16-norm", &file(3, &[], &[entry("blk.0.ssm_a", &[32], F16, 0)], 64)).unwrap();
        let said = g.bytes(&mut File::open(&g.tensors["blk.0.ssm_a"].file).unwrap(), "blk.0.ssm_a", F32).err().unwrap().to_string();
        assert!(said.contains("f16-norm.gguf: tensor blk.0.ssm_a is F16, where the engine reads it in F32"), "{said}");
        let said = g.bytes(&mut File::open(&g.tensors["blk.0.ssm_a"].file).unwrap(), "blk.0.ssm_out.weight", Q8_0).err().unwrap().to_string();
        assert!(said.contains("f16-norm.gguf: the file has no tensor blk.0.ssm_out.weight"), "{said}");
    }

    /// A header longer than HEADER is refused, even where the file holds it: its strings would be allocated.
    #[test]
    fn a_header_past_its_bound_is_refused() {
        let dir = std::env::temp_dir().join(format!("keyhole-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("long-header.gguf");
        // No tensor, one setting, whose name is HEADER + 1 bytes long.
        let start = [b"GGUF".as_slice(), &3u32.to_le_bytes(), &0u64.to_le_bytes(), &1u64.to_le_bytes(), &(HEADER + 1).to_le_bytes()].concat();
        std::fs::write(&path, &start).unwrap();
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(HEADER + 1024).unwrap();
        let said = read(&path).err().unwrap().to_string();
        std::fs::remove_file(&path).unwrap();
        assert!(said.contains("MiB a header may take"), "{said}");
    }
}
