//! What a model file must hold for the load (open.rs), checked from its header alone, before any RAM is locked or the
//! GPU is opened: the settings the load reads, every tensor of every layer it reads with the packing it reads it in,
//! and the shapes the kernels are written for (docs/qwen4exp.md section 3). A file that falls short is refused in well
//! under a second, its name and what it lacks said, where the load stopped part way on a panic, the RAM locked.
//!
//! `check` runs after `fit` (fit.rs), at the load and in `engine inspect`: the packings it repacks in Q8_0 where the load
//! has no product for a file's are then the ones the load reads, and one it cannot repack is its own refusal.

use super::*;
use crate::kquants::Kq;

/// The numbers of the model that a start checks its other inputs against: its width, its layers (its blocks less its
/// drafting layers), the experts of a layer, and those a token uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub d: usize,
    pub layers: usize,
    pub experts: usize,
    pub used: usize,
}

/// What every refusal ends with: which files the engine runs.
const RUNS: &str = "it is not a complete Qwen4-35B-A3B or Qwen3.8-Flash-Next file (or a fine-tune of one)";

/// The model of `g` (read from `path`) as the load reads it, or an error that names the file and says what is not as the
/// load needs it (module documentation).
pub fn check(g: &Gguf, path: &Path) -> io::Result<Shape> {
    let bad = |what: String| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {what}", path.display()));
    let arch = g.strings.get("general.architecture").map(String::as_str);
    if arch != Some("qwen4exp") {
        return Err(bad(crate::server::not_served(arch)));
    }
    let key = |name: &str| format!("qwen4exp.{name}");
    let no_setting = |name: &str| bad(format!("the model file has no setting {}: {RUNS}", key(name)));
    let int = |name: &str| g.ints.get(&key(name)).map(|&n| n as usize).ok_or_else(|| no_setting(name));
    for name in ["attention.layer_norm_rms_epsilon", "rope.freq_base"] {
        g.floats.get(&key(name)).ok_or_else(|| no_setting(name))?;
    }
    for name in ["ple.layers", "ple.layer_multipliers", "ple.head_vocab_sizes", "ple.head_offsets"] {
        g.arrays.get(&key(name)).filter(|a| !a.is_empty()).ok_or_else(|| no_setting(name))?;
    }
    for name in ["embedding_length", "expert_used_count", "attention.head_count", "attention.head_count_kv", "attention.key_length", "ssm.group_count", "ssm.time_step_rank", "ssm.state_size", "hyper_connection.count", "hyper_connection.low_rank", "rope.dimension_count", "ssm.conv_kernel", "ple.heads_per_ngram", "embedding_length_per_layer_input", "ple.eos_token_id", "ple.ngram_size", "ple.conv_kernel", "attention.indexer.top_k", "ple.image_token_id"] {
        int(name)?;
    }
    let tensor = |name: &str| g.tensors.get(name).ok_or_else(|| bad(format!("the model file has no tensor {name}: {RUNS}")));
    // A packing the load reads a tensor in: one of `wanted`, said by name where it is another.
    let packed = |name: &str, wanted: &[u32]| -> io::Result<u32> {
        let t = tensor(name)?;
        match wanted.contains(&t.typ) {
            true => Ok(t.typ),
            false => {
                let names: Vec<String> = wanted.iter().map(|&t| gguf::type_name(t)).collect();
                Err(bad(format!("tensor {name} is {}, where the engine reads it in {}: {RUNS}", gguf::type_name(t.typ), names.join(" or "))))
            }
        }
    };
    let shape = |what: String| bad(format!("a qwen4exp of another shape ({what}): the engine's kernels are written for Qwen4-35B-A3B's and Qwen3.8-Flash-Next's"));

    // The blocks, less the drafting layer that Qwen4-35B-A3B's files hold as their last (`nextn_predict_layers`).
    let blocks = int("block_count")?;
    let drafting = g.ints.get(&key("nextn_predict_layers")).map_or(0, |&n| n as usize);
    let layers = blocks.checked_sub(drafting).filter(|&l| l > 0).ok_or_else(|| shape(format!("{blocks} blocks, of which {drafting} drafting layers")))?;
    let embd = tensor("token_embd.weight")?;
    packed("token_embd.weight", &[gguf::Q8_0, gguf::IQ4_NL, gguf::Q4_K, gguf::Q5_K, gguf::Q6_K, gguf::IQ4_XS, gguf::BF16])?;
    let [d, _] = embd.dims[..] else { return Err(shape(format!("token_embd.weight is {:?}", embd.dims))) };
    let d = d as usize;
    if int("embedding_length")? != d {
        return Err(shape(format!("token_embd.weight is {:?}, the width {}", embd.dims, int("embedding_length")?)));
    }
    let exps = &tensor("blk.0.ffn_gate_exps.weight")?.dims;
    let [_, _, experts] = exps[..] else { return Err(shape(format!("blk.0.ffn_gate_exps.weight is {exps:?}"))) };
    let (experts, used) = (experts as usize, int("expert_used_count")?);
    tensor(&format!("blk.{}.ffn_gate_exps.weight", layers - 1))?;
    let (heads, kv, dim) = (int("attention.head_count")?, int("attention.head_count_kv")?, int("attention.key_length")?);
    let (dk, streams) = (int("ssm.state_size")?, int("hyper_connection.count")?);
    let (rope, conv) = (int("rope.dimension_count")?, int("ssm.conv_kernel")?);
    if !(streams == 4 && d % 256 == 0 && dk == 128 && dim == 256 && rope == 64 && conv == 4) {
        return Err(shape(format!("{streams} streams, a width of {d}, a state of {dk}, keys of {dim}, rope over {rope}, a convolution of {conv}; the kernels take 4, a multiple of 256, 128, 256, 64 and 4")));
    }
    if !(experts > 0 && experts <= 512 && used > 0 && used <= SLOTS && used <= experts && kv > 0 && heads % kv == 0) {
        return Err(shape(format!("{experts} experts a layer, {used} a token, {heads} heads over {kv}; the engine ranks 512 experts at most and runs {SLOTS} a token at most")));
    }

    // The n-gram (engram, PLE) layer and its table.
    let ple_layer = g.arrays[&key("ple.layers")][0] as usize;
    let (per, width) = (int("ple.heads_per_ngram")?, int("embedding_length_per_layer_input")?);
    if !(ple_layer < layers && int("ple.ngram_size")? == 3 && per * 2 * width == d && int("ple.conv_kernel")? == 4) {
        return Err(shape(format!("an n-gram layer at layer {ple_layer} of {layers}, of {}-grams, {per} heads of {width}, a convolution of {}", int("ple.ngram_size")?, int("ple.conv_kernel")?)));
    }
    let [multipliers, sizes, offsets] = ["ple.layer_multipliers", "ple.head_vocab_sizes", "ple.head_offsets"].map(|name| g.arrays[&key(name)].len());
    if !(multipliers >= 3 && sizes >= 2 * per && offsets >= 2 * per) {
        return Err(shape(format!("the n-gram constants are short: {multipliers} multipliers, {sizes} sizes and {offsets} offsets for {per} heads")));
    }
    packed(crate::sources::PLE, &[gguf::Q4_0, gguf::Q8_0, gguf::IQ4_NL, gguf::Q5_1])?;
    if tensor(crate::sources::PLE)?.dims.first() != Some(&(width as u64)) {
        return Err(shape(format!("the n-gram table's rows are {:?}, a head's width {width}", tensor(crate::sources::PLE)?.dims)));
    }

    // The indexer, which the load sizes by layer 3's.
    let (q_proj, k_proj) = (tensor("blk.3.indexer.q_proj.weight")?, tensor("blk.3.indexer.k_proj.weight")?);
    if q_proj.dims[..] != [d as u64, 512] || k_proj.dims.get(1) != Some(&128) {
        return Err(shape(format!("an indexer of {:?} and {:?}", q_proj.dims, k_proj.dims)));
    }

    // Every tensor of every layer that the load reads, in the packing it reads it in (open.rs, the layers' loop), as `fit`
    // leaves them: a mixer's products by layer 0's packing, which `fit` gives every layer.
    let (f32, q8) = (&[gguf::F32][..], &[gguf::Q8_0][..]);
    let q8_or_k = &[gguf::Q8_0, gguf::Q4_K, gguf::Q5_K, gguf::Q6_K, gguf::IQ4_XS][..];
    let typ = |name: &str| tensor(name).map(|t| t.typ);
    let kq = |t: u32| Kq::dense(t).is_some();
    let attn_up = typ("blk.0.hc_attn_up.weight")?;
    let attn_up = if kq(attn_up) { attn_up } else { gguf::Q8_0 };
    let ple_key = format!("blk.{ple_layer}.ple_key.weight");
    let (ffn_down, ffn_up, out_up) = (typ("blk.0.hc_ffn_down_inject.weight")?, typ("blk.0.hc_ffn_up.weight")?, typ("output_hc_up.weight")?);
    // One product of IQ4_NL, Q8_0 or BF16 each: hc_ffn_down_inject's, output_hc_down's, the n-gram layer's two, and the
    // mixers' up product (hc_ffn_up's, or where that is a K-quant, which has its own, output_hc_up's).
    let products = &[gguf::IQ4_NL, gguf::Q8_0, gguf::BF16][..];
    for name in ["blk.0.hc_ffn_down_inject.weight", "output_hc_down.weight", ple_key.as_str(), if kq(ffn_up) { "output_hc_up.weight" } else { "blk.0.hc_ffn_up.weight" }] {
        packed(name, products)?;
    }
    if kq(out_up) || !(out_up == ffn_up || kq(ffn_up) || out_up == gguf::BF16) {
        return Err(bad(format!("tensor output_hc_up.weight is {} and blk.0.hc_ffn_up.weight {}, where the engine reads output_hc_up in IQ4_NL, Q8_0 or BF16, and in IQ4_NL or Q8_0 in hc_ffn_up's packing unless that is a K-quant: {RUNS}", gguf::type_name(out_up), gguf::type_name(ffn_up))));
    }
    let layer = |l: usize, part: &str, wanted: &[u32]| packed(&format!("blk.{l}.{part}"), wanted);
    for l in 0..layers {
        for part in ["hc_attn_norm.weight", "hc_ffn_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"] {
            layer(l, part, f32)?;
        }
        layer(l, "hc_attn_down_inject.weight", q8)?;
        // The shared expert: gate and up in Q8_0 or the two in one K-quant, down in Q8_0 or a K-quant (`fit`).
        let gate = [typ(&format!("blk.{l}.ffn_gate_shexp.weight"))?];
        for part in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight"] {
            layer(l, part, if kq(gate[0]) { &gate[..] } else { q8 })?;
        }
        layer(l, "ffn_down_shexp.weight", q8_or_k)?;
        layer(l, "hc_attn_up.weight", &[attn_up])?;
        layer(l, "hc_ffn_down_inject.weight", &[ffn_down])?;
        layer(l, "hc_ffn_up.weight", &[ffn_up])?;
        if l == ple_layer {
            let ple = typ(&ple_key)?;
            for part in ["ple_key.weight", "ple_value.weight"] {
                layer(l, part, &[ple])?;
            }
            for part in ["ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"] {
                layer(l, part, f32)?;
            }
            layer(l, "ple_conv1d.weight", &[gguf::F16, gguf::BF16])?;
        }
        match g.tensors.contains_key(&format!("blk.{l}.attn_q.weight")) {
            // A sparse-attention layer, with its indexer.
            true => {
                for part in ["attn_q.weight", "attn_output.weight"] {
                    layer(l, part, q8_or_k)?;
                }
                // attn_k and attn_v in Q8_0, or the two in BF16 or in one K-quant (`fit`).
                let kv = [typ(&format!("blk.{l}.attn_k.weight"))?];
                for part in ["attn_k.weight", "attn_v.weight"] {
                    layer(l, part, if kv[0] == gguf::BF16 || kq(kv[0]) { &kv[..] } else { q8 })?;
                }
                for part in ["attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"] {
                    layer(l, part, f32)?;
                }
                for part in ["indexer.q_proj.weight", "indexer.k_proj.weight"] {
                    layer(l, part, &[gguf::BF16])?;
                }
            }
            // A linear-attention layer.
            false => {
                layer(l, "attn_qkv_gate.weight", q8_or_k)?;
                layer(l, "ssm_beta_alpha.weight", &[gguf::Q8_0, gguf::BF16])?;
                layer(l, "ssm_out.weight", q8_or_k)?;
                for part in ["ssm_conv1d.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight"] {
                    layer(l, part, f32)?;
                }
            }
        }
    }
    packed("output_hc_norm.weight", f32)?;
    packed("output.weight", q8_or_k)?;
    Ok(Shape { d, layers, experts, used })
}

/// A product of a run's positions that a load gives the card's matrix units (open.rs, `q8_product` and `kproduct` with
/// the units): its codes, rows and row length in weights, and how many times a position takes it (a layer's once a
/// layer that has it; the output mixer's and the n-gram layer's once).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Run {
    pub codes: crate::mma::Codes,
    pub rows: usize,
    pub cols: usize,
    pub times: usize,
}

/// The products of a run's positions a load of the model at `path` makes kernels of on the card's matrix units, as open.rs
/// makes them from its header (the packings `fit` gives, fit.rs): every layer's mixers' down and up products and shared
/// expert's two, each attention layer's q, k and v in one and its output, each linear attention layer's attn_qkv_gate
/// (with ssm_beta_alpha in one where it is Q8_0) and ssm_out, the output mixer's two and the n-gram layer's ple_key and
/// ple_value, those in Q8_0 or a K-quant (IQ4_NL's and BF16's take no such kernel); the output matrix, which a read
/// computes for its last position alone, left out, and those a long piece takes in f32 (mma::floats) on a card that has
/// them so. The tune's search times the placed kernels' shapes on them
/// (search/placed.rs). A product of the load's that is not here keeps its rule's shape; one here that the load does not
/// make only costs the search its time.
pub fn runs(path: &Path) -> io::Result<Vec<Run>> {
    let mut g = crate::sources::read_model(path)?;
    let int = |g: &Gguf, name: &str| g.ints.get(&format!("qwen4exp.{name}")).map_or(0, |&n| n as usize);
    let layers = int(&g, "block_count").saturating_sub(int(&g, "nextn_predict_layers"));
    super::fit::fit(&mut g, layers)?;
    let int = |name: &str| int(&g, name);
    let dims = |name: &str| g.tensors.get(name).map(|t| t.dims.clone()).unwrap_or_default();
    let (d, ff) = (dims("token_embd.weight").first().copied().unwrap_or(0) as usize, dims("blk.0.ffn_gate_exps.weight").get(1).copied().unwrap_or(0) as usize);
    let (heads, kv, dim) = (int("attention.head_count"), int("attention.head_count_kv"), int("attention.key_length"));
    let (keys, values, dk) = (int("ssm.group_count"), int("ssm.time_step_rank"), int("ssm.state_size"));
    let (streams, low) = (int("hyper_connection.count"), int("hyper_connection.low_rank"));
    let (dd, inject) = (streams * d, streams);
    let qkvz = (2 * keys + 2 * values) * dk;
    let typ = |name: &str| g.tensors.get(name).map(|t| t.typ);
    let kind = |name: &str| typ(name).and_then(Kq::dense);
    let mut all: Vec<Run> = vec![];
    let mut add = |codes: crate::mma::Codes, rows: usize, cols: usize, times: usize| match all.iter_mut().find(|r| (r.codes, r.rows, r.cols) == (codes, rows, cols)) {
        Some(r) => r.times += times,
        None => all.push(Run { codes, rows, cols, times }),
    };
    use crate::mma::Codes::{self, Q8};
    // Where the load takes a product's packing from the file's (`by_type`): Q8_0's alone have the units' kernel.
    let q8 = |name: &str, rows: usize, cols: usize, times: usize, add: &mut dyn FnMut(Codes, usize, usize, usize)| {
        if typ(name) == Some(gguf::Q8_0) {
            add(Q8, rows, cols, times);
        }
    };
    add(Q8, low + inject, dd, layers);
    match kind("blk.0.hc_attn_up.weight") {
        Some(k) => add(Codes::of(k), dd, low, layers),
        None => add(Q8, dd, low, layers),
    }
    q8("blk.0.hc_ffn_down_inject.weight", low + inject, dd, layers, &mut add);
    match kind("blk.0.hc_ffn_up.weight") {
        Some(k) => add(Codes::of(k), dd, low, layers),
        None => q8("blk.0.hc_ffn_up.weight", dd, low, layers, &mut add),
    }
    q8("output_hc_up.weight", dd, low, 1, &mut add);
    q8("output_hc_down.weight", low, dd, 1, &mut add);
    for l in 0..layers {
        match g.tensors.contains_key(&format!("blk.{l}.attn_q.weight")) {
            true => {
                add(Q8, 2 * heads * dim + 2 * kv * dim, d, 1);
                add(Q8, d, heads * dim, 1);
            }
            false => {
                match kind(&format!("blk.{l}.attn_qkv_gate.weight")) {
                    Some(k) => add(Codes::of(k), qkvz, d, 1),
                    None => add(Q8, qkvz + 2 * values, d, 1),
                }
                add(Q8, d, values * dk, 1);
            }
        }
    }
    add(Q8, 2 * ff, d, layers);
    add(Q8, d, ff, layers);
    if let Some(l) = (0..layers).find(|l| g.tensors.contains_key(&format!("blk.{l}.ple_key.weight"))) {
        q8(&format!("blk.{l}.ple_key.weight"), dd + d, d, 1, &mut add);
    }
    if crate::mma::way().floats {
        all.retain(|r| crate::mma::floats::rule(r.codes, r.cols).is_none());
    }
    Ok(all)
}

impl Shape {
    /// The model's shape as far as its header says it, without the checks of `check`: what a start checks a warm-up trace
    /// against before the load; None where the header does not say (the load then refuses the file).
    pub fn of(g: &Gguf) -> Option<Shape> {
        let int = |name: &str| g.ints.get(&format!("qwen4exp.{name}")).map(|&n| n as usize);
        let layers = int("block_count")?.checked_sub(int("nextn_predict_layers").unwrap_or(0))?;
        let exps = &g.tensors.get("blk.0.ffn_gate_exps.weight")?.dims;
        Some(Shape { d: *g.tensors.get("token_embd.weight")?.dims.first()? as usize, layers, experts: *exps.get(2)? as usize, used: int("expert_used_count")? })
    }

    /// Whether `warm`, a warm-up trace (recorded routing), is of this model: its layers, the experts of a layer and those a
    /// token uses. The trace that a model's files come with is the one of its own (engine/fixtures).
    pub fn takes(&self, warm: &Trace) -> Result<(), String> {
        if (warm.layers, warm.experts, warm.used) == (self.layers, self.experts, self.used) {
            return Ok(());
        }
        let (them, us) = match (warm.layers, warm.experts) == (self.layers, self.experts) {
            true => (format!("{} layers of {} experts, {} a token", warm.layers, warm.experts, warm.used), format!("{} of {}, {} a token", self.layers, self.experts, self.used)),
            false => (format!("{} layers of {} experts", warm.layers, warm.experts), format!("{} of {}", self.layers, self.experts)),
        };
        Err(format!("the warm-up trace is from another model ({them}, this model {us}): give the trace of this model's family (qwen4-35b-warm-*.bin for Qwen4-35B-A3B, qwen-warm-*.bin for Qwen3.8-Flash-Next)"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Tensor;
    use std::path::PathBuf;

    /// The header of a small qwen4exp as the load reads it: 4 layers (the third an attention layer's, as layer 3 of the
    /// real files is), 8 experts of which 2 a token, a width of 256, the n-gram layer at layer 1, the catalog's packings.
    pub(crate) fn header() -> Gguf {
        let mut g = Gguf { ints: Default::default(), floats: Default::default(), strings: Default::default(), arrays: Default::default(), tokens: (0..16).map(|t| t.to_string()).collect(), merges: vec![], token_types: vec![], tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() };
        g.strings.insert("general.architecture".into(), "qwen4exp".into());
        for (name, n) in [("block_count", 4), ("embedding_length", 256), ("expert_used_count", 2), ("attention.head_count", 4), ("attention.head_count_kv", 2), ("attention.key_length", 256), ("ssm.group_count", 2), ("ssm.time_step_rank", 4), ("ssm.state_size", 128), ("hyper_connection.count", 4), ("hyper_connection.low_rank", 8), ("rope.dimension_count", 64), ("ssm.conv_kernel", 4), ("ple.heads_per_ngram", 4), ("embedding_length_per_layer_input", 32), ("ple.eos_token_id", 1), ("ple.ngram_size", 3), ("ple.conv_kernel", 4), ("attention.indexer.top_k", 2048), ("ple.image_token_id", 2)] {
            g.ints.insert(format!("qwen4exp.{name}"), n);
        }
        for name in ["attention.layer_norm_rms_epsilon", "rope.freq_base"] {
            g.floats.insert(format!("qwen4exp.{name}"), 1e-6);
        }
        for (name, values) in [("ple.layers", vec![1]), ("ple.layer_multipliers", vec![1, 2, 3]), ("ple.head_vocab_sizes", vec![7; 8]), ("ple.head_offsets", vec![0; 8])] {
            g.arrays.insert(format!("qwen4exp.{name}"), values);
        }
        let mut add = |name: String, dims: &[u64], typ: u32| drop(g.tensors.insert(name, Tensor { dims: dims.to_vec(), typ, offset: 0, file: PathBuf::from("small.gguf") }));
        add("token_embd.weight".into(), &[256, 16], gguf::Q8_0);
        add("output.weight".into(), &[256, 16], gguf::Q8_0);
        add("per_layer_token_embd.weight".into(), &[32, 64], gguf::Q8_0);
        for name in ["output_hc_down.weight", "output_hc_up.weight"] {
            add(name.into(), &[256, 32], gguf::Q8_0);
        }
        add("output_hc_norm.weight".into(), &[256], gguf::F32);
        for l in 0..4 {
            let mut part = |p: &str, dims: &[u64], typ: u32| add(format!("blk.{l}.{p}"), dims, typ);
            for p in ["hc_attn_norm.weight", "hc_ffn_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"] {
                part(p, &[256], gguf::F32);
            }
            for p in ["hc_attn_down_inject.weight", "hc_attn_up.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"] {
                part(p, &[256, 32], gguf::Q8_0);
            }
            for p in ["ffn_gate_exps.weight", "ffn_up_exps.weight"] {
                part(p, &[256, 64, 8], gguf::IQ4_NL);
            }
            part("ffn_down_exps.weight", &[64, 256, 8], gguf::IQ4_NL);
            if l == 1 {
                part("ple_key.weight", &[256, 32], gguf::Q8_0);
                part("ple_value.weight", &[256, 32], gguf::Q8_0);
                for p in ["ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"] {
                    part(p, &[32], gguf::F32);
                }
                part("ple_conv1d.weight", &[4, 32], gguf::F16);
            }
            if l == 3 {
                for p in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"] {
                    part(p, &[256, 256], gguf::Q8_0);
                }
                for p in ["attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"] {
                    part(p, &[128], gguf::F32);
                }
                part("indexer.q_proj.weight", &[256, 512], gguf::BF16);
                part("indexer.k_proj.weight", &[256, 128], gguf::BF16);
            } else {
                for p in ["attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_out.weight"] {
                    part(p, &[256, 256], gguf::Q8_0);
                }
                for p in ["ssm_conv1d.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight"] {
                    part(p, &[128], gguf::F32);
                }
            }
        }
        g
    }

    fn said(g: &Gguf) -> String {
        check(g, Path::new("model.gguf")).err().map_or_else(|| "accepted".into(), |e| e.to_string())
    }

    #[test]
    fn a_whole_file_is_taken_and_its_shape_said() {
        let g = header();
        assert_eq!(check(&g, Path::new("model.gguf")).unwrap(), Shape { d: 256, layers: 4, experts: 8, used: 2 });
        assert_eq!(Shape::of(&g), Some(Shape { d: 256, layers: 4, experts: 8, used: 2 }));
        // A drafting layer counted among the blocks is not a layer of the model.
        let mut with_head = header();
        with_head.ints.insert("qwen4exp.block_count".into(), 5);
        with_head.ints.insert("qwen4exp.nextn_predict_layers".into(), 1);
        assert_eq!(check(&with_head, Path::new("model.gguf")).unwrap().layers, 4);
    }

    /// What the load stopped at on a panic (open.rs, the asserts and `tensor`'s and `int`'s panics; gguf.rs `tensor`) is an
    /// error that names the file and what is wrong.
    #[test]
    fn a_file_that_falls_short_is_named_with_what_it_lacks() {
        type Change = Box<dyn Fn(&mut Gguf)>;
        let cases: Vec<(&str, Change, &str)> = vec![
            ("a tensor of a layer", Box::new(|g: &mut Gguf| { g.tensors.remove("blk.2.ssm_out.weight"); }), "model.gguf: the model file has no tensor blk.2.ssm_out.weight: it is not a complete Qwen4-35B-A3B or Qwen3.8-Flash-Next file"),
            ("the last layer's experts", Box::new(|g: &mut Gguf| { g.tensors.remove("blk.3.ffn_gate_exps.weight"); }), "no tensor blk.3.ffn_gate_exps.weight"),
            ("a setting", Box::new(|g: &mut Gguf| { g.ints.remove("qwen4exp.ple.image_token_id"); }), "model.gguf: the model file has no setting qwen4exp.ple.image_token_id"),
            ("a float", Box::new(|g: &mut Gguf| { g.floats.remove("qwen4exp.rope.freq_base"); }), "no setting qwen4exp.rope.freq_base"),
            ("an empty list", Box::new(|g: &mut Gguf| { g.arrays.insert("qwen4exp.ple.layers".into(), vec![]); }), "no setting qwen4exp.ple.layers"),
            ("a norm in F16", Box::new(|g: &mut Gguf| g.tensors.get_mut("blk.3.attn_q_norm.weight").unwrap().typ = gguf::F16), "tensor blk.3.attn_q_norm.weight is F16, where the engine reads it in F32"),
            ("the indexer in F32", Box::new(|g: &mut Gguf| g.tensors.get_mut("blk.3.indexer.k_proj.weight").unwrap().typ = gguf::F32), "blk.3.indexer.k_proj.weight is F32, where the engine reads it in BF16"),
            ("the embedding in F16", Box::new(|g: &mut Gguf| g.tensors.get_mut("token_embd.weight").unwrap().typ = gguf::F16), "token_embd.weight is F16"),
            ("the table in F16", Box::new(|g: &mut Gguf| g.tensors.get_mut("per_layer_token_embd.weight").unwrap().typ = gguf::F16), "per_layer_token_embd.weight is F16, where the engine reads it in Q4_0 or Q8_0 or IQ4_NL or Q5_1"),
            ("another width", Box::new(|g: &mut Gguf| { g.ints.insert("qwen4exp.ssm.state_size".into(), 64); }), "a qwen4exp of another shape (4 streams, a width of 256, a state of 64"),
            ("too many experts a token", Box::new(|g: &mut Gguf| { g.ints.insert("qwen4exp.expert_used_count".into(), 9); }), "9 a token"),
            ("an n-gram layer past the layers", Box::new(|g: &mut Gguf| { g.arrays.insert("qwen4exp.ple.layers".into(), vec![7]); }), "an n-gram layer at layer 7 of 4"),
            ("another architecture", Box::new(|g: &mut Gguf| { g.strings.insert("general.architecture".into(), "llama".into()); }), "no chat format is known for the architecture \"llama\""),
            ("drafting layers past the blocks", Box::new(|g: &mut Gguf| { g.ints.insert("qwen4exp.nextn_predict_layers".into(), 5); }), "4 blocks, of which 5 drafting layers"),
        ];
        for (what, change, words) in cases {
            let mut g = header();
            change(&mut g);
            let said = said(&g);
            assert!(said.contains(words), "{what}: {said}");
        }
    }

    #[test]
    fn a_warm_trace_of_another_model_is_said_with_both_shapes() {
        let shape = Shape { d: 2048, layers: 40, experts: 256, used: 8 };
        let trace = |layers: usize, experts: usize, used: usize| {
            let dir = std::env::temp_dir().join(format!("keyhole-shape-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join(format!("warm-{layers}-{experts}-{used}.bin"));
            Trace::write_wide(&path, layers, used, experts, &vec![0u16; layers * used]).unwrap();
            Trace::read(&path).unwrap()
        };
        assert!(shape.takes(&trace(40, 256, 8)).is_ok());
        let said = shape.takes(&trace(48, 512, 10)).unwrap_err();
        assert!(said.starts_with("the warm-up trace is from another model (48 layers of 512 experts, this model 40 of 256)"), "{said}");
        let said = shape.takes(&trace(40, 256, 10)).unwrap_err();
        assert!(said.contains("(40 layers of 256 experts, 10 a token, this model 40 of 256, 8 a token)"), "{said}");
    }
}
