//! The packings a model's fixed weights may have where the load computes them (open.rs), and those given another:
//! a file whose packings the engine has products for loads as it always has; a tensor, or a group of tensors one
//! product serves, of a packing it has none for there is repacked in Q8_0 as it loads (`Gguf::as_q8_0`), which every
//! one of these places computes.
//!
//! The files of the catalog never need it (stock Qwen4-35B-A3B and Flash-Next, Q8_0 or IQ4_NL mixers, unsloth's
//! K-quants where open.rs has their products, ISTA-DASLab's BF16 attn_k, attn_v, ssm_beta_alpha and output_hc_up and
//! their K-quants of the attention and ssm_out by layer): `fit` leaves them as they are, so their bits do not move.
//! KEYHOLE_FIT_Q8=1 repacks those BF16 and K-quant tensors in Q8_0 as the load did before it had their products, to
//! compare. The files it is for are other people's:
//! - a LoRA merged into a Q8_0 or K-quant file, with the ~220 tensors it touches in F16 (the attention's projections,
//!   the linear attention's attn_qkv_gate and ssm_out, the shared expert; banyohavlusu23's Fable-5 distill);
//! - a file llama-quantize made in Q4_K_M from BF16 (the same), whose mixers, output mixer and n-gram projections are
//!   Q4_K and Q6_K, by layer.
//!
//! Q8_0 holds such a tensor finer than the 4- to 6-bit packings it came in, and an F16 one within what Q8_0 rounds
//! (`as_q8_0`). Each group fitted is said at the load.

use super::*;
use crate::kquants::Kq;

/// What `fit` did: each group repacked, its tensors and the packings they had.
#[derive(Debug, Default, PartialEq)]
pub struct Fitted {
    pub groups: Vec<(String, usize, Vec<String>)>, // the group's name, its tensors repacked, their packings in the file
}

impl Fitted {
    pub fn tensors(&self) -> usize {
        self.groups.iter().map(|(_, n, _)| n).sum()
    }
}

/// The model's tensors of `layers` layers, each in a packing the load computes where it is, by repacking in Q8_0 those
/// that are not (module documentation). Returns what it repacked; nothing for the files the engine was made for.
pub fn fit(g: &mut Gguf, layers: usize) -> io::Result<Fitted> {
    // A drafting head's own file (`mtp-*.gguf`) holds the head's block, the embedding and the output, and none of the
    // model's layers. Given as the model, it was refused for a tensor of its own: "output.weight is Q4_0 [2048, 248320]".
    if !g.tensors.keys().any(|k| k.starts_with("blk.0.")) && g.tensors.keys().any(|k| k.ends_with(".nextn.eh_proj.weight")) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "the file is a drafting head, with none of the model's layers: give it after --head, and the model's own file as the model"));
    }
    let mut fitted = Fitted::default();
    let layers = layers.min(g.tensors.len()); // a header may state any count of blocks: no more layers than it has tensors
    let typ = |g: &Gguf, name: &str| g.tensors.get(name).map(|t| t.typ);
    let kq = |t: u32| Kq::dense(t).is_some(); // the packings a fixed weight has a product in (the experts have more)
    let names = |part: &str| (0..layers).map(|l| format!("blk.{l}.{part}")).collect::<Vec<_>>();
    // `group` is repacked whole unless `fits` takes the packings its tensors have (in its order; absent tensors left out).
    let mut repack = |g: &mut Gguf, what: &str, group: Vec<String>, fits: &dyn Fn(&[u32]) -> bool| -> io::Result<()> {
        let group: Vec<String> = group.into_iter().filter(|name| g.tensors.contains_key(name)).collect();
        let types: Vec<u32> = group.iter().map(|name| typ(g, name).unwrap()).collect();
        if group.is_empty() || fits(&types) {
            return Ok(());
        }
        let mut had: Vec<String> = types.iter().filter(|&&t| t != gguf::Q8_0).map(|&t| gguf::type_name(t)).collect();
        had.sort();
        had.dedup();
        let n = types.iter().filter(|&&t| t != gguf::Q8_0).count();
        for name in &group {
            g.as_q8_0(name)?;
        }
        // One entry a kind of tensor, its layers' counts summed.
        match fitted.groups.iter_mut().find(|(w, _, _)| w == what) {
            Some((_, count, kinds)) => {
                *count += n;
                kinds.extend(had);
                kinds.sort();
                kinds.dedup();
            }
            None => fitted.groups.push((what.to_string(), n, had)),
        }
        Ok(())
    };
    let q8 = |ts: &[u32]| ts.iter().all(|&t| t == gguf::Q8_0);
    let one = |ts: &[u32]| ts.windows(2).all(|w| w[0] == w[1]);
    let own = std::env::var_os("KEYHOLE_FIT_Q8").is_none_or(|v| v != "1"); // BF16's and the K-quants' products (module documentation)
    let bf16 = |t: u32| own && t == gguf::BF16;
    let dense = |t: u32| own && kq(t);
    // Q8_0 alone, each tensor apart: the attention mixer's down product.
    for name in names("hc_attn_down_inject.weight") {
        repack(g, "hc_attn_down_inject.weight", vec![name], &q8)?;
    }
    // attn_q, attn_output, ssm_out and the shared expert's down: Q8_0 or a K-quant, by layer (a product of each packing;
    // open.rs).
    for part in ["attn_q.weight", "attn_output.weight", "ssm_out.weight", "ffn_down_shexp.weight"] {
        for name in names(part) {
            repack(g, part, vec![name], &|ts| q8(ts) || dense(ts[0]))?;
        }
    }
    // Two tensors of a layer one product serves: Q8_0, or the two in one packing `alike` takes. attn_k with attn_v (in
    // BF16 or a K-quant, beside attn_q's product), the shared expert's gate with its up (in a K-quant).
    let kv_alike = |t: u32| bf16(t) || dense(t);
    let pairs: [([&str; 2], &dyn Fn(u32) -> bool); 2] = [(["attn_k.weight", "attn_v.weight"], &kv_alike), (["ffn_gate_shexp.weight", "ffn_up_shexp.weight"], &dense)];
    for (parts, alike) in pairs {
        for l in 0..layers {
            let pair = parts.map(|part| format!("blk.{l}.{part}"));
            let both = match pair.each_ref().map(|name| typ(g, name)) {
                [Some(a), Some(b)] => a == b && alike(a),
                _ => false,
            };
            for (part, name) in parts.into_iter().zip(pair) {
                repack(g, part, vec![name], &|ts| q8(ts) || both)?;
            }
        }
    }
    // ssm_beta_alpha: Q8_0 or BF16 (its own product beside attn_qkv_gate's where it is BF16).
    for name in names("ssm_beta_alpha.weight") {
        repack(g, "ssm_beta_alpha.weight", vec![name], &|ts| q8(ts) || bf16(ts[0]))?;
    }
    // attn_qkv_gate: Q8_0 or a K-quant (unsloth's), by layer (quants.rs).
    for name in names("attn_qkv_gate.weight") {
        repack(g, "attn_qkv_gate.weight", vec![name], &|ts| ts[0] == gguf::Q8_0 || kq(ts[0]))?;
    }
    // hc_attn_up: one packing for every layer, Q8_0 or a K-quant (layer 0's says which).
    repack(g, "hc_attn_up.weight", names("hc_attn_up.weight"), &|ts| one(ts) && (ts[0] == gguf::Q8_0 || kq(ts[0])))?;
    // hc_ffn_up and output_hc_up (last): one product serves both where hc_ffn_up is not a K-quant; output_hc_up in
    // BF16 has its own (the output mixer's kernel, k::mixer_up_bf16).
    let mut up = names("hc_ffn_up.weight");
    up.push("output_hc_up.weight".into());
    repack(g, "hc_ffn_up.weight and output_hc_up.weight", up, &|ts| {
        let (layers, out) = (&ts[..ts.len() - 1], ts[ts.len() - 1]);
        let plain = |t: u32| matches!(t, gguf::Q8_0 | gguf::IQ4_NL);
        one(layers) && (plain(out) && (kq(layers[0]) || layers[0] == out) || bf16(out) && (kq(layers[0]) || plain(layers[0])))
    })?;
    // One product a group, of IQ4_NL, Q8_0 or BF16: hc_ffn_down_inject's layers; output_hc_down; ple_key with ple_value.
    let by_type = |ts: &[u32]| one(ts) && matches!(ts[0], gguf::Q8_0 | gguf::IQ4_NL | gguf::BF16);
    repack(g, "hc_ffn_down_inject.weight", names("hc_ffn_down_inject.weight"), &by_type)?;
    repack(g, "output_hc_down.weight", vec!["output_hc_down.weight".into()], &by_type)?;
    let ple = (0..layers).find(|l| g.tensors.contains_key(&format!("blk.{l}.ple_key.weight")));
    if let Some(l) = ple {
        repack(g, "ple_key.weight and ple_value.weight", vec![format!("blk.{l}.ple_key.weight"), format!("blk.{l}.ple_value.weight")], &by_type)?;
    }
    // The output matrix: Q8_0 or a K-quant.
    repack(g, "output.weight", vec!["output.weight".into()], &|ts| ts[0] == gguf::Q8_0 || kq(ts[0]))?;
    Ok(fitted)
}

/// The load's line for what `fit` did, or None where it did nothing.
pub fn said(fitted: &Fitted) -> Option<String> {
    if fitted.groups.is_empty() {
        return None;
    }
    let parts: Vec<String> = fitted.groups.iter().map(|(what, n, had)| format!("{n} {what} ({})", had.join(", "))).collect();
    Some(format!("  repacked in Q8_0 as they load, {} tensors the engine has no product for in their file's packing there: {}", fitted.tensors(), parts.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Tensor;
    use std::path::PathBuf;

    /// A header of `layers` layers' tensors as the catalog's files have them (Q8_0 throughout, `ple_key` in layer 1),
    /// then `changes` of name to packing.
    fn header(layers: usize, changes: &[(&str, u32)]) -> Gguf {
        let mut names: Vec<String> = ["output.weight", "output_hc_up.weight", "output_hc_down.weight"].map(String::from).to_vec();
        for l in 0..layers {
            for part in ["attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv_gate", "ssm_beta_alpha", "ssm_out", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "hc_attn_down_inject", "hc_attn_up", "hc_ffn_up", "hc_ffn_down_inject"] {
                names.push(format!("blk.{l}.{part}.weight"));
            }
        }
        names.extend(["blk.1.ple_key.weight", "blk.1.ple_value.weight"].map(String::from));
        let mut g = Gguf { ints: Default::default(), floats: Default::default(), strings: Default::default(), arrays: Default::default(), tokens: vec![], merges: vec![], token_types: vec![], tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() };
        for name in names {
            let typ = changes.iter().find(|(n, _)| *n == name).map_or(gguf::Q8_0, |(_, t)| *t);
            g.tensors.insert(name, Tensor { dims: vec![256, 4], typ, offset: 0, file: PathBuf::new() });
        }
        g
    }

    #[test]
    fn the_catalog_s_packings_are_left_as_they_are() {
        // Q8_0 throughout; unsloth's K-quants where open.rs computes them; the 4-bit file's IQ4_NL mixers and n-gram
        // projections; unsloth's BF16 ple_key and ple_value.
        let q4k = gguf::Q4_K;
        let unsloth: Vec<(String, u32)> = (0..3).flat_map(|l| [(format!("blk.{l}.attn_qkv_gate.weight"), gguf::Q5_K), (format!("blk.{l}.hc_attn_up.weight"), gguf::Q6_K), (format!("blk.{l}.hc_ffn_up.weight"), gguf::Q6_K)]).chain([("output.weight".into(), gguf::Q6_K), ("blk.1.ple_key.weight".into(), gguf::BF16), ("blk.1.ple_value.weight".into(), gguf::BF16)]).collect();
        let four: Vec<(String, u32)> = (0..3).flat_map(|l| [(format!("blk.{l}.hc_ffn_up.weight"), gguf::IQ4_NL), (format!("blk.{l}.hc_ffn_down_inject.weight"), gguf::IQ4_NL)]).chain(["output_hc_up.weight", "output_hc_down.weight", "blk.1.ple_key.weight", "blk.1.ple_value.weight"].map(|n| (n.to_string(), gguf::IQ4_NL))).collect();
        let mixed_layers: Vec<(String, u32)> = [(0, q4k), (1, gguf::Q6_K), (2, q4k)].map(|(l, t)| (format!("blk.{l}.attn_qkv_gate.weight"), t)).to_vec();
        for changes in [vec![], unsloth, four, mixed_layers] {
            let refs: Vec<(&str, u32)> = changes.iter().map(|(n, t)| (n.as_str(), *t)).collect();
            let mut g = header(3, &refs);
            assert_eq!(fit(&mut g, 3).unwrap(), Fitted::default(), "{changes:?}");
            assert!(g.converted.is_empty());
        }
    }

    #[test]
    fn a_fine_tune_s_f16_tensors_are_repacked() {
        // The LoRA's tensors in F16 (attention layer 1, linear layers 0 and 2, the shared expert everywhere).
        let mut changes = vec![("blk.1.attn_q.weight", gguf::F16), ("blk.1.attn_output.weight", gguf::F16), ("blk.0.attn_qkv_gate.weight", gguf::F16), ("blk.2.ssm_out.weight", gguf::F16)];
        let shexp: Vec<String> = (0..3).map(|l| format!("blk.{l}.ffn_down_shexp.weight")).collect();
        changes.extend(shexp.iter().map(|n| (n.as_str(), gguf::F16)));
        let mut g = header(3, &changes);
        let fitted = fit(&mut g, 3).unwrap();
        assert_eq!(fitted.tensors(), 7);
        assert_eq!(g.converted.len(), 7);
        assert!(changes.iter().all(|(name, _)| g.tensors[*name].typ == gguf::Q8_0 && g.converted[*name].typ == gguf::F16));
        let line = said(&fitted).unwrap();
        assert!(line.contains("7 tensors") && line.contains("3 ffn_down_shexp.weight (F16)"), "{line}");
    }

    #[test]
    fn a_group_one_product_serves_is_repacked_whole() {
        // hc_ffn_down_inject in Q4_K and Q6_K by layer (llama-quantize's Q4_K_M): the three layers and nothing else.
        let mut g = header(3, &[("blk.0.hc_ffn_down_inject.weight", gguf::Q4_K), ("blk.1.hc_ffn_down_inject.weight", gguf::Q6_K), ("blk.2.hc_ffn_down_inject.weight", gguf::Q4_K)]);
        let fitted = fit(&mut g, 3).unwrap();
        assert_eq!(fitted.groups, vec![("hc_ffn_down_inject.weight".to_string(), 3, vec!["Q4_K".to_string(), "Q6_K".to_string()])]);
        // hc_attn_up in one K-quant for every layer is computed as it is; in two, it is repacked.
        let mut one = header(3, &[("blk.0.hc_attn_up.weight", gguf::Q4_K), ("blk.1.hc_attn_up.weight", gguf::Q4_K), ("blk.2.hc_attn_up.weight", gguf::Q4_K)]);
        assert_eq!(fit(&mut one, 3).unwrap().tensors(), 0);
        let mut two = header(3, &[("blk.0.hc_attn_up.weight", gguf::Q4_K), ("blk.1.hc_attn_up.weight", gguf::Q6_K), ("blk.2.hc_attn_up.weight", gguf::Q4_K)]);
        assert_eq!(fit(&mut two, 3).unwrap().tensors(), 3);
        // output_hc_up in a K-quant beside hc_ffn_up's Q8_0: the group (three layers' Q8_0 too, counted apart).
        let mut out = header(3, &[("output_hc_up.weight", gguf::Q4_K)]);
        let fitted = fit(&mut out, 3).unwrap();
        assert_eq!((fitted.tensors(), out.tensors["output_hc_up.weight"].typ), (1, gguf::Q8_0));
        // A packing with no reading in Q8_0 (IQ4_NL where Q8_0 alone is computed) is refused, naming the tensor.
        let mut bad = header(3, &[("blk.0.attn_q.weight", gguf::IQ4_NL)]);
        assert!(fit(&mut bad, 3).err().unwrap().to_string().contains("blk.0.attn_q.weight is IQ4_NL"));
    }

    #[test]
    fn the_bf16_tensors_of_istas_files_are_left_as_they_are() {
        // As ISTA-DASLab's GSQ-RCO files hold them: attn_k and attn_v of the attention layer, ssm_beta_alpha of the
        // linear ones and output_hc_up in BF16, the rest Q8_0.
        let bf: Vec<(String, u32)> = ["blk.1.attn_k.weight", "blk.1.attn_v.weight", "blk.0.ssm_beta_alpha.weight", "blk.2.ssm_beta_alpha.weight", "output_hc_up.weight"].map(|n| (n.to_string(), gguf::BF16)).to_vec();
        let refs: Vec<(&str, u32)> = bf.iter().map(|(n, t)| (n.as_str(), *t)).collect();
        let mut g = header(3, &refs);
        assert_eq!(fit(&mut g, 3).unwrap(), Fitted::default());
        // attn_k in BF16 beside a Q8_0 attn_v has no product of the two: the BF16 one is repacked.
        let mut half = header(3, &[("blk.1.attn_k.weight", gguf::BF16)]);
        let fitted = fit(&mut half, 3).unwrap();
        assert_eq!(fitted.groups, vec![("attn_k.weight".to_string(), 1, vec!["BF16".to_string()])]);
    }

    #[test]
    fn the_k_quants_of_the_attention_and_ssm_out_are_left_as_they_are() {
        // As ISTA-DASLab's IQ builds and unsloth's UD-IQ2_XXS hold them: attn_q, attn_output and ssm_out in K-quants by
        // layer, attn_k with attn_v in one.
        let changes = [("blk.1.attn_q.weight", gguf::Q5_K), ("blk.1.attn_k.weight", gguf::Q6_K), ("blk.1.attn_v.weight", gguf::Q6_K), ("blk.1.attn_output.weight", gguf::IQ4_XS), ("blk.0.ssm_out.weight", gguf::Q4_K), ("blk.2.ssm_out.weight", gguf::Q6_K)];
        let mut g = header(3, &changes);
        assert_eq!(fit(&mut g, 3).unwrap(), Fitted::default());
        // attn_k and attn_v in two packings have no product of the two: both are repacked.
        let mut two = header(3, &[("blk.1.attn_k.weight", gguf::Q6_K), ("blk.1.attn_v.weight", gguf::Q5_K)]);
        assert_eq!(fit(&mut two, 3).unwrap().tensors(), 2);
        // The shared expert in Q5_K (UD-Q2_K_XL), every layer's three.
        let shexp: Vec<String> = (0..3).flat_map(|l| ["gate", "up", "down"].map(|m| format!("blk.{l}.ffn_{m}_shexp.weight"))).collect();
        let mut g = header(3, &shexp.iter().map(|n| (n.as_str(), gguf::Q5_K)).collect::<Vec<_>>());
        assert_eq!(fit(&mut g, 3).unwrap(), Fitted::default());
    }

    #[test]
    fn a_drafting_head_given_as_the_model_is_said_to_be_one() {
        // As mtp-Qwen4-35B-A3B-Q4_0.gguf holds it: the embedding, the output in Q4_0, and the head's block (40) alone.
        let mut head = header(0, &[]);
        for (name, typ) in [("token_embd.weight", gguf::Q4_0), ("output.weight", gguf::Q4_0), ("blk.40.nextn.eh_proj.weight", gguf::Q4_0), ("blk.40.attn_q.weight", gguf::Q4_0)] {
            head.tensors.insert(name.into(), Tensor { dims: vec![256, 4], typ, offset: 0, file: PathBuf::new() });
        }
        let said = fit(&mut head, 40).err().unwrap().to_string();
        assert!(said.contains("a drafting head") && said.contains("--head"), "{said}");
    }
}
