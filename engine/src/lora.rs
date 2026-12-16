//! KEYHOLE_LORA: one LoRA adapter, in llama.cpp's GGUF format for adapters, merged into the model's tensors as
//! they load (`gguf::Gguf::bytes`), so that everything after the load runs as it does without one.
//!
//! For each tensor W the adapter names (NAME.lora_a and NAME.lora_b), W' = W + scale · B·A with scale = alpha /
//! rank (1 if the file gives no alpha), as llama.cpp applies an adapter (llama-adapter.cpp: the pairs, the checks
//! of shape and the scale; llama-graph.cpp: B·(A·x), scaled, added to W·x). In ggml's order of dimensions,
//! innermost first, W is [cols, rows], A [cols, rank] and B [rank, rows]: weight k of W's row i gains
//! scale · Σ_j B[j, i] · A[k, j], the sum taken in the order of j, then scaled, then added, each step in f32.
//! W' goes back into W's own packing, rounded as ggml rounds (Q8_0: ggml-quants.c, quantize_row_q8_0_ref; F16
//! and BF16: ggml-impl.h, its conversions from f32), so that a merged tensor keeps its bytes, its kernels and
//! its room in VRAM: only its weights change.
//!
//! Two matmuls on one input are one tensor in the model's file, [a | b]: a's rows, then b's (llama.cpp's converter,
//! conversion/qwen4exp.py, `_SHARED_INPUT_MERGES`). An adapter is trained on the two and names them apart (attn_qkv and
//! attn_gate for the file's attn_qkv_gate): each pair is merged into its half's rows of the one tensor (`HALVES`).
//!
//! Merged: what the loader reads whole (the GPU's tensors) in Q8_0, F32, F16 or BF16; and in a K-quant (Q4_K, Q5_K, Q6_K,
//! IQ4_XS, as unsloth's files hold some of these tensors), which has no packing of ggml's to round W' back into: such a
//! tensor is loaded in Q8_0 instead (`promote`), each row as ggml's dequantize_row gives it, the pairs added, then packed
//! as Q8_0 is, and computed by the product of that packing as the files that hold it in Q8_0 have it, in more VRAM (its
//! weights 8.5 bits for 4.25 to 6.56). Refused, each with a line
//! that says why: a file that is not a LoRA adapter, or is one for another architecture; a tensor of the file
//! that is not half of a pair; a pair for a tensor the model does not have, for a routed expert's, for one of the
//! two tables the CPU reads row by row from the model file, for a tensor of another packing (the 4-bit file's
//! IQ4_NL mixers; KEYHOLE_FIXED8 gives them in Q8_0) or of a shape it does not fit; A or B in a packing other
//! than F32, F16 or BF16.

use crate::gguf::{self, Gguf, Tensor};
use crate::mxfp4::half;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

pub struct Adapter {
    path: PathBuf,
    alpha: f32,
    pairs: HashMap<String, Vec<Pair>>,     // by the name of the model's tensor they change: one pair, or one a half
    promote: BTreeMap<String, u32>,        // of those, the ones the file holds in a K-quant, by its packing (`promote`)
    merged: Mutex<(HashSet<String>, f64)>, // the tensors merged so far, and the seconds that took
}

struct Pair {
    a: Vec<f32>, // [cols, rank]: rank rows of cols
    b: Vec<f32>, // [rank, rows]: rows rows of rank
    rank: usize,
    row: usize, // the first of the model's tensor's rows it changes: 0, or where a second half begins
}

/// The tensors the model's file holds as one, [a | b], and the names an adapter has for a and for b.
const HALVES: [(&str, &str, &str); 4] = [
    ("attn_qkv_gate", "attn_qkv", "attn_gate"),
    ("ssm_beta_alpha", "ssm_beta", "ssm_alpha"),
    ("hc_attn_down_inject", "hc_attn_down", "hc_attn_inject"),
    ("hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject"),
];

/// The rows of the two halves of `whole`, a tensor the model's file holds as one (`HALVES`), from the model's settings:
/// attn_qkv_gate's q, k and v, then its gate; ssm_beta_alpha's beta, then alpha; a mixer's down, then its inject. None
/// where the settings do not give them or do not add up to the tensor's rows.
fn halves_rows(model: &Gguf, whole: &str, rows: u64) -> Option<[u64; 2]> {
    let arch = model.strings.get("general.architecture")?;
    let int = |key: &str| model.ints.get(&format!("{arch}.{key}")).copied();
    let (keys, values, dk) = (int("ssm.group_count"), int("ssm.time_step_rank"), int("ssm.state_size"));
    let halves = match whole.rsplit('.').nth(1)? {
        "attn_qkv_gate" => [(2 * keys? + values?) * dk?, values? * dk?],
        "ssm_beta_alpha" => [values?, values?],
        "hc_attn_down_inject" | "hc_ffn_down_inject" => [int("hyper_connection.low_rank")?, int("hyper_connection.count")?],
        _ => return None,
    };
    (halves[0] + halves[1] == rows).then_some(halves)
}

/// The model's tensor that an adapter's name `base` changes, and whether it is that tensor's second half: the tensor of
/// that name, or the one that holds it as a half.
fn held(model: &Gguf, base: &str) -> Option<(String, bool)> {
    if model.tensors.contains_key(base) {
        return Some((base.to_string(), false));
    }
    HALVES.iter().flat_map(|(whole, a, b)| [(whole, a, false), (whole, b, true)]).find_map(|(whole, half, second)| {
        let name = format!("{}.{whole}.weight", base.strip_suffix(&format!(".{half}.weight"))?);
        model.tensors.contains_key(&name).then_some((name, second))
    })
}

impl Adapter {
    /// The adapter in `path`, held against the model's header `model`. Each refusal is one line.
    pub fn open(path: &Path, model: &Gguf) -> io::Result<Adapter> {
        let no = |why: String| io::Error::other(format!("KEYHOLE_LORA: {}: {why}", path.display()));
        let g = gguf::read(path).map_err(|e| io::Error::new(e.kind(), format!("KEYHOLE_LORA: {e}")))?;
        let text = |key: &str| g.strings.get(key).map_or("", String::as_str);
        if text("general.type") != "adapter" || text("adapter.type") != "lora" {
            return Err(no(format!("not a LoRA adapter (general.type \"{}\", adapter.type \"{}\")", text("general.type"), text("adapter.type"))));
        }
        let ours = model.strings.get("general.architecture").map_or("", String::as_str);
        if text("general.architecture") != ours {
            return Err(no(format!("an adapter for {}, and this model is {ours}", text("general.architecture"))));
        }
        let (mut file, mut names) = (File::open(path)?, g.tensors.keys().collect::<Vec<_>>());
        names.sort();
        let mut halves: BTreeMap<&str, [Option<(&Tensor, Vec<f32>)>; 2]> = BTreeMap::new(); // by base: A, B
        for name in names {
            let (base, which) = match (name.strip_suffix(".lora_a"), name.strip_suffix(".lora_b")) {
                (Some(base), _) => (base, 0),
                (_, Some(base)) => (base, 1),
                _ => return Err(no(format!("{name} is neither a LoRA's A (.lora_a) nor its B (.lora_b)"))),
            };
            let t = &g.tensors[name];
            let raw = match t.typ {
                gguf::F32 | gguf::F16 | gguf::BF16 => g.bytes(&mut file, name, t.typ)?,
                typ => return Err(no(format!("{name} is {}: an adapter's tensors are read in F32, F16 or BF16", gguf::type_name(typ)))),
            };
            let mut values = vec![0f32; raw.len() / if t.typ == gguf::F32 { 4 } else { 2 }];
            decode(t.typ, &raw, &mut values);
            halves.entry(base).or_default()[which] = Some((t, values));
        }
        let (mut pairs, mut promote): (HashMap<String, Vec<Pair>>, BTreeMap<String, u32>) = (HashMap::new(), BTreeMap::new());
        for (base, [a, b]) in halves {
            let (Some(a), Some(b)) = (a, b) else {
                return Err(no(format!("{base} has only one of its pair, .lora_a and .lora_b")));
            };
            let (name, second) = held(model, base).ok_or_else(|| no(format!("names {base}, which this model does not have")))?;
            let (w, half) = (&model.tensors[&name], name != base);
            if base.contains("_exps.") {
                return Err(no(format!("names {base}, a tensor of the routed experts: they are not merged")));
            }
            if base == "token_embd.weight" || base == "per_layer_token_embd.weight" {
                return Err(no(format!("names {base}, a table the CPU reads row by row from the model file: it is not merged")));
            }
            let kquant = crate::kquants::Kq::of(w.typ).is_some();
            if !matches!(w.typ, gguf::Q8_0 | gguf::F32 | gguf::F16 | gguf::BF16) && !kquant {
                return Err(no(format!("names {base}, which this model holds in {}: the adapter is merged into Q8_0, F32, F16 and BF16, and into the K-quants as Q8_0", gguf::type_name(w.typ))));
            }
            if kquant {
                promote.insert(name.clone(), w.typ);
            }
            let (da, db) = (&a.0.dims, &b.0.dims);
            // A half has its own rows of the tensor that holds it, where the model's settings say how many
            // (`halves_rows`), and fewer than the tensor's where they do not; the two halves together have all of
            // them (below).
            let own = w.dims.get(1).and_then(|&rows| halves_rows(model, &name, rows)).map(|rows| rows[second as usize]);
            let rows_fit = match (half, own) {
                (true, Some(own)) => db.get(1) == Some(&own),
                (true, None) => db.get(1) < w.dims.get(1),
                (false, _) => db.get(1) == w.dims.get(1),
            };
            if w.dims.len() != 2 || da.len() != 2 || db.len() != 2 || da[0] != w.dims[0] || da[1] != db[0] || da[1] == 0 || !rows_fit {
                let what = match (half, own) {
                    (true, Some(own)) => format!("{base} is a half of {name}, which is {:?}, and the half is {own} rows of it", w.dims),
                    (true, None) => format!("{base} is a half of {name}, which is {:?}", w.dims),
                    (false, _) => format!("{base} is {:?}", w.dims),
                };
                return Err(no(format!("{what}, and its A {da:?} and B {db:?} do not fit it (A [cols, rank], B [rank, rows])")));
            }
            let row = if second { (w.dims[1] - db[1]) as usize } else { 0 };
            pairs.entry(name).or_default().push(Pair { rank: da[1] as usize, a: a.1, b: b.1, row });
        }
        if pairs.is_empty() {
            return Err(no("holds no tensor to merge".into()));
        }
        for (name, both) in pairs.iter().filter(|(_, both)| both.len() == 2) {
            let (rows, all) = (both.iter().map(|p| p.b.len() / p.rank).sum::<usize>(), model.tensors[name].dims[1] as usize);
            if rows != all {
                return Err(no(format!("the two halves of {name} have {rows} rows, and it has {all}")));
            }
        }
        let alpha = g.floats.get("adapter.lora.alpha").copied().unwrap_or(0.0) as f32;
        Ok(Adapter { path: path.to_path_buf(), alpha, pairs, promote, merged: Mutex::new((HashSet::new(), 0.0)) })
    }

    /// The names of the tensors it changes.
    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.pairs.keys()
    }

    /// The tensors it changes that the file holds in a K-quant, with that packing: the loader takes them in Q8_0
    /// (`promote`).
    pub fn promoted(&self) -> impl Iterator<Item = (&String, &u32)> {
        self.promote.iter()
    }

    /// A tensor the file holds in K-quant `kq`, `raw` as read, `cols` weights a row, in Q8_0 with the pairs for
    /// `name` added: each row as ggml's dequantize_row gives it (kquants.rs), the pairs that cover it added as `merge`
    /// adds them, then packed as `encode` packs Q8_0. The rows shared among the cores.
    pub fn promote(&self, name: &str, kq: crate::kquants::Kq, cols: usize, raw: &[u8]) -> Vec<u8> {
        let t0 = Instant::now();
        let (from, to) = (kq.row_bytes(cols), row_bytes(gguf::Q8_0, cols));
        let rows = raw.len() / from;
        let mut out = vec![0u8; rows * to];
        let pairs = self.pairs.get(name).map_or(&[][..], Vec::as_slice);
        let share = rows.div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get())).max(1); // rows a thread
        std::thread::scope(|scope| {
            for (n, (part, into)) in raw.chunks(share * from).zip(out.chunks_mut(share * to)).enumerate() {
                scope.spawn(move || {
                    let (mut row, mut sum) = (vec![0f32; cols], vec![0f32; cols]);
                    for (i, (src, dst)) in part.chunks_exact(from).zip(into.chunks_exact_mut(to)).enumerate() {
                        let r = n * share + i;
                        kq.dequantize(src, &mut row);
                        for p in pairs.iter().filter(|p| (p.row..p.row + p.b.len() / p.rank).contains(&r)) {
                            sum.fill(0.0);
                            for (j, b) in p.b[(r - p.row) * p.rank..][..p.rank].iter().enumerate() {
                                sum.iter_mut().zip(&p.a[j * cols..][..cols]).for_each(|(sum, a)| *sum += b * a);
                            }
                            let scale = self.scale(p.rank);
                            row.iter_mut().zip(&sum).for_each(|(w, sum)| *w += scale * sum);
                        }
                        encode(gguf::Q8_0, &row, dst);
                    }
                });
            }
        });
        let mut merged = self.merged.lock().unwrap();
        merged.0.insert(name.to_string());
        merged.1 += t0.elapsed().as_secs_f64();
        out
    }

    /// llama.cpp's scale for a pair of rank `rank`: alpha / rank, or 1 where the file gives no alpha.
    fn scale(&self, rank: usize) -> f32 {
        if self.alpha != 0.0 { self.alpha / rank as f32 } else { 1.0 }
    }

    /// Merges the pair for `name`, if there is one, into `raw`: the tensor `t` as read from its file.
    pub fn merge(&self, name: &str, t: &Tensor, raw: &mut [u8]) {
        let Some(pairs) = self.pairs.get(name) else { return };
        let t0 = Instant::now();
        let cols = t.dims[0] as usize;
        for p in pairs {
            let rows = p.row * row_bytes(t.typ, cols)..(p.row + p.b.len() / p.rank) * row_bytes(t.typ, cols);
            merge(t.typ, cols, &mut raw[rows], &p.a, &p.b, p.rank, self.scale(p.rank));
        }
        let mut merged = self.merged.lock().unwrap();
        merged.0.insert(name.to_string());
        merged.1 += t0.elapsed().as_secs_f64();
    }

    /// The load's line, once the model is loaded; an error if a tensor the adapter names was never read whole.
    pub fn said(&self) -> io::Result<String> {
        let merged = self.merged.lock().unwrap();
        let mut left: Vec<&String> = self.pairs.keys().filter(|name| !merged.0.contains(*name)).collect();
        left.sort();
        if let Some(first) = left.first() {
            return Err(io::Error::other(format!("KEYHOLE_LORA: {}: {first} and {} more were not merged: the engine does not load them whole", self.path.display(), left.len() - 1)));
        }
        let (low, high) = (self.pairs.values().flatten().map(|p| p.rank).min().unwrap(), self.pairs.values().flatten().map(|p| p.rank).max().unwrap());
        let ranks = match low == high {
            true => format!("rank {low}, scale {}", self.scale(low)),
            false => format!("ranks {low} to {high}, scales {} to {}", self.scale(low), self.scale(high)),
        };
        Ok(format!("KEYHOLE_LORA: {} tensors merged from {}: {ranks} (alpha {}), in {:.1} s", self.pairs.len(), self.path.display(), self.alpha, merged.1))
    }
}

/// The bytes of a row of `cols` weights in packing `typ`.
fn row_bytes(typ: u32, cols: usize) -> usize {
    match typ {
        gguf::Q8_0 => cols / 32 * 34,
        gguf::F32 => 4 * cols,
        _ => 2 * cols,
    }
}

/// W' = W + scale · B·A into `raw`: W's rows of `cols` weights in packing `typ`, the rows shared among the cores.
/// A weight's sum is taken in the order of j, then scaled, then added, each step in f32, as the module says: for a
/// row that is `rank` passes over its weights, each a row of A times one value of B, which the compiler makes wide
/// (a rank of 32 over 264 tensors took 131 s a weight at a time on one core).
fn merge(typ: u32, cols: usize, raw: &mut [u8], a: &[f32], b: &[f32], rank: usize, scale: f32) {
    let per_row = row_bytes(typ, cols);
    let share = (raw.len() / per_row).div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get())).max(1); // rows a thread
    std::thread::scope(|scope| {
        for (n, part) in raw.chunks_mut(share * per_row).enumerate() {
            scope.spawn(move || {
                let (mut row, mut sum) = (vec![0f32; cols], vec![0f32; cols]);
                for (i, bytes) in part.chunks_exact_mut(per_row).enumerate() {
                    let b = &b[(n * share + i) * rank..][..rank];
                    sum.fill(0.0);
                    for (j, b) in b.iter().enumerate() {
                        sum.iter_mut().zip(&a[j * cols..][..cols]).for_each(|(sum, a)| *sum += b * a);
                    }
                    decode(typ, bytes, &mut row);
                    row.iter_mut().zip(&sum).for_each(|(w, sum)| *w += scale * sum);
                    encode(typ, &row, bytes);
                }
            });
        }
    });
}

/// Weights as f32, from Q8_0 (ggml-quants.c, dequantize_row_q8_0), F32, F16 or BF16.
pub(crate) fn decode(typ: u32, bytes: &[u8], out: &mut [f32]) {
    match typ {
        gguf::Q8_0 => {
            for (block, w) in bytes.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = half(u16::from_le_bytes([block[0], block[1]]));
                w.iter_mut().zip(&block[2..]).for_each(|(w, &q)| *w = q as i8 as f32 * d);
            }
        }
        gguf::F32 => out.iter_mut().zip(bytes.chunks_exact(4)).for_each(|(w, b)| *w = f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        gguf::F16 => out.iter_mut().zip(bytes.chunks_exact(2)).for_each(|(w, b)| *w = half(u16::from_le_bytes([b[0], b[1]]))),
        _ => out.iter_mut().zip(bytes.chunks_exact(2)).for_each(|(w, b)| *w = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)),
    }
}

/// f32 weights into Q8_0 as ggml-quants.c's quantize_row_q8_0_ref does (a block's scale d = amax / 127, stored
/// in f16; its codes roundf(x * (1 / d)), by the f32 d), or into F32, F16 or BF16.
pub(crate) fn encode(typ: u32, row: &[f32], bytes: &mut [u8]) {
    match typ {
        gguf::Q8_0 => {
            for (block, x) in bytes.chunks_exact_mut(34).zip(row.chunks_exact(32)) {
                let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                block[..2].copy_from_slice(&f16_bits(d).to_le_bytes());
                block[2..].iter_mut().zip(x).for_each(|(q, v)| *q = (v * id).round() as i8 as u8); // f32::round: halves away from zero, as roundf
            }
        }
        gguf::F32 => bytes.chunks_exact_mut(4).zip(row).for_each(|(b, w)| b.copy_from_slice(&w.to_le_bytes())),
        gguf::F16 => bytes.chunks_exact_mut(2).zip(row).for_each(|(b, w)| b.copy_from_slice(&f16_bits(*w).to_le_bytes())),
        _ => bytes.chunks_exact_mut(2).zip(row).for_each(|(b, w)| b.copy_from_slice(&bf16_bits(*w).to_le_bytes())),
    }
}

/// f32 to IEEE half, to the nearest and ties to even, by ggml-impl.h's ggml_compute_fp32_to_fp16, step by step.
pub fn f16_bits(f: f32) -> u16 {
    let base = (f.abs() * f32::from_bits(0x7780_0000)) * f32::from_bits(0x0880_0000); // * 2^112 * 2^-110
    let w = f.to_bits();
    let shl1 = w.wrapping_add(w);
    let sign = w & 0x8000_0000;
    let bias = (shl1 & 0xff00_0000).max(0x7100_0000);
    let bits = (f32::from_bits((bias >> 1) + 0x0780_0000) + base).to_bits();
    let nonsign = ((bits >> 13) & 0x7c00) + (bits & 0x0fff);
    ((sign >> 16) | (if shl1 > 0xff00_0000 { 0x7e00 } else { nonsign })) as u16
}

/// f32 to bfloat16, to the nearest and ties to even, as ggml-impl.h's ggml_compute_fp32_to_bf16.
fn bf16_bits(f: f32) -> u16 {
    let w = f.to_bits();
    match (w & 0x7fff_ffff) > 0x7f80_0000 {
        true => ((w >> 16) | 64) as u16, // a NaN, kept quiet
        false => (w.wrapping_add(0x7fff + ((w >> 16) & 1)) >> 16) as u16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A GGUF file (version 3) of these settings and tensors, as llama.cpp writes one: data aligned to 32.
    fn write(path: &Path, strings: &[(&str, &str)], alpha: Option<f32>, tensors: &[(&str, Vec<u64>, u32, Vec<u8>)]) {
        let s = |text: &str| [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat();
        let mut head = b"GGUF".to_vec();
        head.extend(3u32.to_le_bytes());
        head.extend((tensors.len() as u64).to_le_bytes());
        head.extend(((strings.len() + alpha.is_some() as usize) as u64).to_le_bytes());
        for (key, value) in strings {
            head.extend(s(key).into_iter().chain(8u32.to_le_bytes()).chain(s(value)));
        }
        if let Some(alpha) = alpha {
            head.extend(s("adapter.lora.alpha").into_iter().chain(6u32.to_le_bytes()).chain(alpha.to_le_bytes()));
        }
        let mut at = 0u64;
        for (name, dims, typ, data) in tensors {
            head.extend(s(name));
            head.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| head.extend(d.to_le_bytes()));
            head.extend(typ.to_le_bytes());
            head.extend(at.to_le_bytes());
            at += (data.len() as u64).div_ceil(32) * 32;
        }
        head.resize(head.len().div_ceil(32) * 32, 0);
        for (.., data) in tensors {
            head.extend(data);
            head.resize(head.len().div_ceil(32) * 32, 0);
        }
        File::create(path).unwrap().write_all(&head).unwrap();
    }

    fn dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("keyhole-lora-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn floats(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Pseudo-random f32 in [-1, 1), the same every run.
    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0 }).collect()
    }

    /// Q8_0 as ggml-quants.c writes it, written out plainly for the whole tensor: the tests' own reference.
    fn q8_0(x: &[f32]) -> Vec<u8> {
        let mut out = vec![];
        for block in x.chunks(32) {
            let amax = block.iter().map(|v| v.abs()).fold(0f32, f32::max);
            let d = amax / 127.0;
            let id = if d == 0.0 { 0.0 } else { 1.0 / d };
            out.extend(f16_bits(d).to_le_bytes());
            out.extend(block.iter().map(|v| (v * id).round() as i8 as u8));
        }
        out
    }

    const MODEL: &str = "qwen4exp";

    /// A model of a few tensors: the shared expert's down projection (Q8_0, 64 columns, 3 rows), a routed expert's
    /// tensor, a mixer in IQ4_NL, a norm, the embedding table and the router (F32).
    fn model(dir: &Path, w: &[f32]) -> PathBuf {
        let path = dir.join("model.gguf");
        write(&path, &[("general.architecture", MODEL)], None, &[
            ("blk.0.ffn_down_shexp.weight", vec![64, 3], gguf::Q8_0, q8_0(w)),
            ("blk.0.ffn_down_exps.weight", vec![64, 3, 2], gguf::Q8_0, vec![0; 6 * 2 * 34]),
            ("blk.0.hc_ffn_up.weight", vec![64, 3], gguf::IQ4_NL, vec![0; 6 * 18]),
            ("blk.0.attn_k_norm.weight", vec![64], gguf::F32, vec![0; 256]),
            ("token_embd.weight", vec![64, 3], gguf::Q8_0, vec![0; 6 * 34]),
            ("blk.0.ffn_gate_inp.weight", vec![64, 3], gguf::F32, floats(w)),
            ("blk.0.attn_qkv_gate.weight", vec![64, 3], gguf::Q8_0, q8_0(w)), // [attn_qkv | attn_gate]: 2 rows, then 1
        ]);
        path
    }

    const ADAPTER: [(&str, &str); 3] = [("general.architecture", MODEL), ("general.type", "adapter"), ("adapter.type", "lora")];

    /// The merge of a pair of rank 2 into a Q8_0 tensor and an F32 one, through `Gguf::bytes` as the loader reads
    /// them, against W + (alpha / rank) B·A by the tests' own reference; and the place of each weight's change,
    /// against bytes made by hand: a pair that changes one column of an all-zero tensor.
    #[test]
    fn lora_merges_as_llama_cpp_applies_an_adapter() {
        let d = dir("merge");
        let w = noise(3 * 64, 1);
        let path = model(&d, &w);
        let (a, b) = (noise(2 * 64, 2).iter().map(|v| v * 0.05).collect::<Vec<_>>(), noise(3 * 2, 3));
        write(&d.join("lora.gguf"), &ADAPTER, Some(4.0), &[
            ("blk.0.ffn_down_shexp.weight.lora_a", vec![64, 2], gguf::F32, floats(&a)),
            ("blk.0.ffn_down_shexp.weight.lora_b", vec![2, 3], gguf::F32, floats(&b)),
            ("blk.0.ffn_gate_inp.weight.lora_a", vec![64, 2], gguf::F32, floats(&a)),
            ("blk.0.ffn_gate_inp.weight.lora_b", vec![2, 3], gguf::F32, floats(&b)),
        ]);
        let mut g = gguf::read(&path).unwrap();
        g.lora = Some(Adapter::open(&d.join("lora.gguf"), &g).unwrap());
        assert!(g.lora.as_ref().unwrap().said().unwrap_err().to_string().contains("blk.0.ffn_down_shexp.weight and 1 more were not merged"));
        let mut file = File::open(&path).unwrap();
        let (merged_q8, merged_f32) = (g.bytes(&mut file, "blk.0.ffn_down_shexp.weight", gguf::Q8_0).unwrap(), g.bytes(&mut file, "blk.0.ffn_gate_inp.weight", gguf::F32).unwrap());
        // Row i, column k: W + 2 · (B[0, i] A[k, 0] + B[1, i] A[k, 1]); W as the Q8_0 file holds it, or as F32.
        let mut held = vec![0f32; 3 * 64];
        decode(gguf::Q8_0, &q8_0(&w), &mut held);
        let wanted = |w: &[f32]| (0..3 * 64).map(|n| { let (i, k) = (n / 64, n % 64); w[n] + 2.0 * (b[2 * i] * a[k] + b[2 * i + 1] * a[64 + k]) }).collect::<Vec<f32>>();
        assert_eq!(merged_q8, q8_0(&wanted(&held)));
        assert_eq!(merged_f32, floats(&wanted(&w)));
        assert!(merged_q8 != q8_0(&w) && wanted(&held) != held, "the pair changed nothing");
        assert_eq!(g.lora.as_ref().unwrap().said().unwrap().split(" in ").next().unwrap(), format!("KEYHOLE_LORA: 2 tensors merged from {}: rank 2, scale 2 (alpha 4),", d.join("lora.gguf").display()));

        // Rank 1, no alpha (a scale of 1), into zeros: only column 5 changes, by B's value for each row; a block of
        // the row is then that value alone, its scale value / 127 in f16 and its code 127.
        let spike = d.join("spike");
        std::fs::create_dir_all(&spike).unwrap();
        let path = model(&spike, &[0.0; 3 * 64]);
        let a: Vec<f32> = (0..64).map(|k| if k == 5 { 1.0 } else { 0.0 }).collect();
        write(&spike.join("lora.gguf"), &ADAPTER, None, &[
            ("blk.0.ffn_down_shexp.weight.lora_a", vec![64, 1], gguf::F32, floats(&a)),
            ("blk.0.ffn_down_shexp.weight.lora_b", vec![1, 3], gguf::F32, floats(&[0.5, -2.0, 3.0])),
        ]);
        let mut g = gguf::read(&path).unwrap();
        g.lora = Some(Adapter::open(&spike.join("lora.gguf"), &g).unwrap());
        let got = g.bytes(&mut File::open(&path).unwrap(), "blk.0.ffn_down_shexp.weight", gguf::Q8_0).unwrap();
        let mut by_hand = vec![0u8; 3 * 2 * 34];
        for (i, (scale, code)) in [(0x1c08u16, 127u8), (0x2408, 129), (0x260c, 127)].into_iter().enumerate() {
            by_hand[i * 68..i * 68 + 2].copy_from_slice(&scale.to_le_bytes()); // 0.5 / 127, 2 / 127, 3 / 127 in f16
            by_hand[i * 68 + 2 + 5] = code; // 127, or -127 as a byte
        }
        assert_eq!(got, by_hand);
        assert!(g.lora.as_ref().unwrap().said().unwrap().contains(": rank 1, scale 1 (alpha 0), in "));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A tensor the file holds in a K-quant (Q5_K and Q6_K here, as unsloth's UD-IQ4_XS and UD-Q5_K_M hold the
    /// attention's attn_qkv_gate) is taken in Q8_0 as the loader takes it (qwen4/open.rs): each row as ggml's
    /// dequantize_row gives it, W + (alpha / rank) B·A by the tests' own reference, then Q8_0 as ggml packs it.
    #[test]
    fn lora_takes_a_k_quant_tensor_in_q8_0() {
        use crate::kquants::{tests::random_blocks, Kq};
        let d = dir("kquant");
        for (kq, seed) in [(Kq::Q5k, 21), (Kq::Q6k, 22)] {
            let (path, name) = (d.join(format!("model-{}.gguf", kq.name())), "blk.0.attn_qkv_gate.weight");
            let raw = random_blocks(kq, 3, seed);
            write(&path, &[("general.architecture", MODEL)], None, &[(name, vec![256, 3], kq.typ(), raw.clone())]);
            let (a, b) = (noise(2 * 256, seed + 1).iter().map(|v| v * 0.05).collect::<Vec<_>>(), noise(3 * 2, seed + 2));
            write(&d.join("lora.gguf"), &ADAPTER, Some(4.0), &[
                (&format!("{name}.lora_a"), vec![256, 2], gguf::F32, floats(&a)),
                (&format!("{name}.lora_b"), vec![2, 3], gguf::F32, floats(&b)),
            ]);
            let mut g = gguf::read(&path).unwrap();
            let lora = Adapter::open(&d.join("lora.gguf"), &g).unwrap();
            assert_eq!(lora.promoted().collect::<Vec<_>>(), vec![(&name.to_string(), &kq.typ())]);
            for (name, &stored) in lora.promoted() {
                g.tensors.get_mut(name).unwrap().typ = gguf::Q8_0;
                g.promoted.insert(name.clone(), stored);
            }
            g.lora = Some(lora);
            let got = g.bytes(&mut File::open(&path).unwrap(), name, gguf::Q8_0).unwrap();
            let mut held = vec![0f32; 3 * 256];
            for (row, out) in raw.chunks_exact(kq.row_bytes(256)).zip(held.chunks_exact_mut(256)) {
                kq.dequantize(row, out);
            }
            let wanted: Vec<f32> = (0..3 * 256).map(|n| { let (i, k) = (n / 256, n % 256); held[n] + 2.0 * (b[2 * i] * a[k] + b[2 * i + 1] * a[256 + k]) }).collect();
            assert_eq!(got, q8_0(&wanted), "{}", kq.name());
            assert!(got != q8_0(&held), "the pair changed nothing");
            assert!(g.lora.as_ref().unwrap().said().unwrap().starts_with("KEYHOLE_LORA: 1 tensors merged from "));
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// An adapter names the two halves of a tensor the model's file holds as one: each pair changes its half's rows, the
    /// first half from row 0 and the second up to the last row, and a half alone leaves the other's rows as they were.
    #[test]
    fn lora_merges_the_halves_of_a_tensor_held_as_one() {
        let d = dir("halves");
        let w = noise(3 * 64, 9);
        let path = model(&d, &w);
        let (a1, b1, a2, b2) = (noise(64, 10), noise(2, 11), noise(64, 12), noise(1, 13));
        let (qkv, gate) = ("blk.0.attn_qkv.weight", "blk.0.attn_gate.weight");
        let pair = |base: &str, a: &[f32], b: &[f32]| vec![(format!("{base}.lora_a"), vec![64, 1], gguf::F32, floats(a)), (format!("{base}.lora_b"), vec![1, b.len() as u64], gguf::F32, floats(b))];
        fn named(tensors: &[(String, Vec<u64>, u32, Vec<u8>)]) -> Vec<(&str, Vec<u64>, u32, Vec<u8>)> {
            tensors.iter().map(|(n, dims, typ, data)| (n.as_str(), dims.clone(), *typ, data.clone())).collect()
        }
        let mut held = vec![0f32; 3 * 64];
        decode(gguf::Q8_0, &q8_0(&w), &mut held);
        // Row i, column k of the one tensor: rows 0 and 1 by the first pair, row 2 by the second.
        let wanted = |first: bool, second: bool| q8_0(&(0..3 * 64).map(|n| { let (i, k) = (n / 64, n % 64); held[n] + if i < 2 { if first { b1[i] * a1[k] } else { 0.0 } } else if second { b2[0] * a2[k] } else { 0.0 } }).collect::<Vec<f32>>());
        for (tensors, first, second) in [([pair(qkv, &a1, &b1), pair(gate, &a2, &b2)].concat(), true, true), (pair(qkv, &a1, &b1), true, false), (pair(gate, &a2, &b2), false, true)] {
            write(&d.join("lora.gguf"), &ADAPTER, None, &named(&tensors));
            let mut g = gguf::read(&path).unwrap();
            g.lora = Some(Adapter::open(&d.join("lora.gguf"), &g).unwrap());
            let got = g.bytes(&mut File::open(&path).unwrap(), "blk.0.attn_qkv_gate.weight", gguf::Q8_0).unwrap();
            assert!(got == wanted(first, second) && got != q8_0(&w), "halves {first} {second}");
            assert!(g.lora.as_ref().unwrap().said().unwrap().starts_with("KEYHOLE_LORA: 1 tensors merged from "));
        }
        // Halves that do not fill the tensor, and a "half" as long as the tensor, are refused.
        for (tensors, why) in [([pair(qkv, &a1, &b1[..1]), pair(gate, &a2, &b2)].concat(), "the two halves of blk.0.attn_qkv_gate.weight have 2 rows, and it has 3"),
            (pair(gate, &a2, &[0.5; 3]), "blk.0.attn_gate.weight is a half of blk.0.attn_qkv_gate.weight, which is [64, 3], and its A [64, 1] and B [1, 3] do not fit it")] {
            write(&d.join("lora.gguf"), &ADAPTER, None, &named(&tensors));
            let said = Adapter::open(&d.join("lora.gguf"), &gguf::read(&path).unwrap()).err().unwrap().to_string();
            assert!(said.contains(why), "{said}");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Where the model's settings say how many rows each half of a tensor held as one has, a half given alone must
    /// have its own: attn_qkv's B of more rows than q, k and v together would merge on into the gate's rows.
    #[test]
    fn lora_holds_a_half_alone_to_its_own_rows() {
        let d = dir("half-alone");
        let path = d.join("model.gguf");
        write(&path, &[("general.architecture", MODEL)], None, &[("blk.0.attn_qkv_gate.weight", vec![64, 4], gguf::Q8_0, q8_0(&noise(4 * 64, 20)))]);
        // One key group and one value head of width 1: q, k and v are rows 0 to 2, the gate row 3.
        let mut g = gguf::read(&path).unwrap();
        g.ints.extend([("ssm.group_count", 1), ("ssm.time_step_rank", 1), ("ssm.state_size", 1)].map(|(k, v)| (format!("{MODEL}.{k}"), v)));
        let pair = |base: &str, rows: usize| vec![(format!("{base}.lora_a"), vec![64, 1], gguf::F32, floats(&noise(64, 21))), (format!("{base}.lora_b"), vec![1, rows as u64], gguf::F32, floats(&noise(rows, 22)))];
        let (qkv, gate) = ("blk.0.attn_qkv.weight", "blk.0.attn_gate.weight");
        for (base, rows, taken) in [(qkv, 3, true), (gate, 1, true), (qkv, 2, false), (gate, 2, false), (qkv, 1, false)] {
            let tensors = pair(base, rows);
            write(&d.join("lora.gguf"), &ADAPTER, None, &tensors.iter().map(|(n, dims, typ, data)| (n.as_str(), dims.clone(), *typ, data.clone())).collect::<Vec<_>>());
            let opened = Adapter::open(&d.join("lora.gguf"), &g);
            assert_eq!(opened.is_ok(), taken, "{base} of {rows} rows");
            if let Err(e) = opened {
                assert!(e.to_string().contains(&format!("and the half is {} rows of it", if base == qkv { 3 } else { 1 })), "{e}");
            }
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A tensor KEYHOLE_FIXED8 takes from its side file is that file's, with the adapter merged into it.
    #[test]
    fn lora_merges_into_the_side_files_tensor() {
        let d = dir("side");
        let path = model(&d, &noise(3 * 64, 4));
        let other = noise(3 * 64, 5);
        write(&d.join("side.gguf"), &[], None, &[("blk.0.ffn_down_shexp.weight", vec![64, 3], gguf::Q8_0, q8_0(&other))]);
        let (a, b) = (noise(64, 6), noise(3, 7));
        write(&d.join("lora.gguf"), &ADAPTER, Some(1.0), &[
            ("blk.0.ffn_down_shexp.weight.lora_a", vec![64, 1], gguf::F32, floats(&a)),
            ("blk.0.ffn_down_shexp.weight.lora_b", vec![1, 3], gguf::F32, floats(&b)),
        ]);
        let mut g = gguf::read(&path).unwrap();
        assert_eq!(g.take(gguf::read(&d.join("side.gguf")).unwrap(), |_, _, _| true), 1);
        g.lora = Some(Adapter::open(&d.join("lora.gguf"), &g).unwrap());
        let got = g.bytes(&mut File::open(&path).unwrap(), "blk.0.ffn_down_shexp.weight", gguf::Q8_0).unwrap();
        let mut held = vec![0f32; 3 * 64];
        decode(gguf::Q8_0, &q8_0(&other), &mut held);
        assert_eq!(got, q8_0(&(0..3 * 64).map(|n| held[n] + b[n / 64] * a[n % 64]).collect::<Vec<_>>()));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Rounding as ggml rounds: Q8_0's codes halves away from zero, by the f32 scale (also where its f16 is 0);
    /// f16 and bf16 to the nearest, ties to even; every finite f16 back to itself. And F16 and BF16 merged.
    #[test]
    fn lora_rounds_as_ggml_does() {
        let mut x = vec![0f32; 32];
        x[..8].copy_from_slice(&[127.0, 2.5, -2.5, 0.5, -0.5, 1.5, 0.499_999_97, -126.5]);
        let mut block = vec![0u8; 34];
        encode(gguf::Q8_0, &x, &mut block);
        assert_eq!(block[..10], [0x00, 0x3c, 127, 3, (-3i8) as u8, 1, (-1i8) as u8, 2, 0, (-127i8) as u8]);
        x[..8].copy_from_slice(&[1e-6, -2.5e-7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]); // d = 7.9e-9: 0 in f16, its codes still 127 and -32
        encode(gguf::Q8_0, &x, &mut block);
        assert_eq!(block[..4], [0, 0, 127, (-32i8) as u8]);
        for h in (0..=u16::MAX).filter(|h| h & 0x7c00 != 0x7c00) {
            assert_eq!(f16_bits(half(h)), h, "{h:#06x}");
        }
        let two = |e: i32| 2f32.powi(e);
        for (f, h) in [(1.0 + two(-11), 0x3c00), (1.0 + 3.0 * two(-11), 0x3c02), (two(-25), 0x0000), (3.0 * two(-25), 0x0002), (65520.0, 0x7c00), (-1.0 - two(-11), 0xbc00)] {
            assert_eq!(f16_bits(f), h, "{f:e}");
        }
        for (f, h) in [(1.0 + two(-8), 0x3f80), (1.0 + 3.0 * two(-8), 0x3f82), (-2.0, 0xc000)] {
            assert_eq!(bf16_bits(f), h, "{f:e}");
        }
        // 1, -2, 0.5 with 0.25 added to the first: exact in all three.
        for (typ, size) in [(gguf::F16, 2), (gguf::BF16, 2), (gguf::F32, 4)] {
            let mut raw = vec![0u8; 3 * size];
            encode(typ, &[1.0, -2.0, 0.5], &mut raw);
            merge(typ, 3, &mut raw, &[1.0, 0.0, 0.0], &[0.25], 1, 1.0);
            let mut back = [0f32; 3];
            decode(typ, &raw, &mut back);
            assert_eq!(back, [1.25, -2.0, 0.5], "ggml type {typ}");
        }
    }

    /// Each refusal is one line that names its cause.
    #[test]
    fn lora_refuses_what_it_cannot_merge() {
        let d = dir("refuse");
        let path = model(&d, &noise(3 * 64, 8));
        let g = gguf::read(&path).unwrap();
        let pair = |base: &str, a: Vec<u64>, b: Vec<u64>| {
            let (na, nb) = (a.iter().product::<u64>() as usize, b.iter().product::<u64>() as usize);
            vec![(format!("{base}.lora_a"), a, gguf::F32, floats(&vec![0.5; na])), (format!("{base}.lora_b"), b, gguf::F32, floats(&vec![0.5; nb]))]
        };
        let fits = |base: &str| pair(base, vec![64, 1], vec![1, 3]);
        let lora_q8 = vec![("blk.0.ffn_down_shexp.weight.lora_a".to_string(), vec![64, 1], gguf::Q8_0, vec![0; 2 * 34]), fits("blk.0.ffn_down_shexp.weight")[1].clone()];
        let cases: Vec<(&[(&str, &str)], Vec<(String, Vec<u64>, u32, Vec<u8>)>, &str)> = vec![
            (&[("general.architecture", MODEL)][..], fits("blk.0.ffn_down_shexp.weight"), "not a LoRA adapter (general.type \"\""),
            (&[("general.architecture", "llama"), ("general.type", "adapter"), ("adapter.type", "lora")][..], fits("blk.0.ffn_down_shexp.weight"), "an adapter for llama, and this model is qwen4exp"),
            (&ADAPTER[..],fits("blk.0.ffn_up_shexp.weight"), "names blk.0.ffn_up_shexp.weight, which this model does not have"),
            (&ADAPTER[..],pair("blk.0.ffn_down_exps.weight", vec![64, 1], vec![1, 3]), "a tensor of the routed experts"),
            (&ADAPTER[..],fits("token_embd.weight"), "a table the CPU reads row by row"),
            (&ADAPTER[..],fits("blk.0.hc_ffn_up.weight"), "which this model holds in IQ4_NL"),
            (&ADAPTER[..],pair("blk.0.ffn_down_shexp.weight", vec![3, 1], vec![1, 64]), "is [64, 3], and its A [3, 1] and B [1, 64] do not fit it"),
            (&ADAPTER[..],pair("blk.0.ffn_down_shexp.weight", vec![64, 2], vec![1, 3]), "do not fit it"),
            (&ADAPTER[..],pair("blk.0.attn_k_norm.weight", vec![64, 1], vec![1, 1]), "do not fit it"),
            (&ADAPTER[..],fits("blk.0.ffn_down_shexp.weight")[..1].to_vec(), "has only one of its pair"),
            (&ADAPTER[..],vec![("blk.0.ffn_down_shexp.weight".into(), vec![64, 3], gguf::F32, vec![0; 768])], "is neither a LoRA's A (.lora_a) nor its B"),
            (&ADAPTER[..],lora_q8, "blk.0.ffn_down_shexp.weight.lora_a is Q8_0: an adapter's tensors are read in F32, F16 or BF16"),
            (&ADAPTER[..],vec![], "holds no tensor to merge"),
        ];
        for (i, (strings, tensors, why)) in cases.into_iter().enumerate() {
            let file = d.join(format!("case-{i}.gguf"));
            write(&file, strings, Some(1.0), &tensors.iter().map(|(n, dims, t, data)| (n.as_str(), dims.clone(), *t, data.clone())).collect::<Vec<_>>());
            let said = Adapter::open(&file, &g).err().unwrap_or_else(|| panic!("case {i} was taken")).to_string();
            assert!(said.starts_with(&format!("KEYHOLE_LORA: {}: ", file.display())) && said.contains(why) && !said.contains('\n'), "case {i}: {said}");
        }
        std::fs::write(d.join("text.gguf"), "not a model").unwrap();
        assert!(Adapter::open(&d.join("text.gguf"), &g).err().unwrap().to_string().contains("is not a GGUF file"));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
