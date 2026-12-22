//! The sources of the kernels a tune's entry names, as this engine writes them: the kernel in the entry's shape and the
//! kernel as built in its place. A tune keeps an entry's hash of them (`hash`), so that an engine whose kernel changed
//! leaves that entry out at the load and keeps the others (file.rs).

use super::file::Part;
use crate::kquant_kernels as kk;
use crate::kquant_reads::{self as kr, Reads};
use crate::kquant_wide::{self as kw, Dense, Wide};
use crate::kquants::Kq;
use crate::qwen4_kernels::{self as k, Tile};

/// What of the model the kernels' sources depend on beyond an entry's own words: the width of a stream, the experts'
/// rows, the attention's query and key heads and the indexer's blocks.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub d: usize,
    pub ff: usize,
    pub heads: usize,
    pub kv: usize,
    pub blocks: usize,
}

impl Dims {
    /// A model's, from its header. The indexer's blocks are the file's own budget's, also where a load is given another
    /// (--top-k): the hash says whether this engine's kernel changed, and a budget changes no shape a tune names.
    pub fn of(g: &crate::gguf::Gguf) -> Dims {
        let int = |name: &str| g.ints.get(&format!("qwen4exp.{name}")).copied().unwrap_or(0) as usize;
        let d = g.tensors.get("token_embd.weight").map_or(0, |t| t.dims[0] as usize);
        let ff = g.tensors.get("blk.0.ffn_gate_exps.weight").map_or(0, |t| t.dims[1] as usize);
        Dims { d, ff, heads: int("attention.head_count"), kv: int("attention.head_count_kv"), blocks: int("attention.indexer.top_k") / 4 }
    }
}

/// The packings an entry that names none stands for: those the tunes written so far were hashed over. A packing added
/// since is hashed where an entry names it, so that the entries of those tunes keep their hashes.
const KINDS: [Kq; 4] = [Kq::Q4k, Kq::Q5k, Kq::Q6k, Kq::Iq4xs];

fn kind_named(word: &str) -> Option<Kq> {
    kr::kind_named(word)
}

/// Rows and columns from "ROWSxCOLS".
fn pair(of: &str) -> Option<(usize, usize)> {
    let (a, b) = of.split_once('x')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

/// A product's kernel as built for runs of `length` (qwen4.rs `product_in`, open.rs `prod_on`): in Q8_0, Q4_0 or bf16.
fn built_product(format: &str, rows: usize, length: usize) -> String {
    let t = match length {
        1 | 2 | 4 => length,
        _ if rows >= 100_000 => k::TB,
        6 => 2,
        _ => 4,
    };
    let source = match format {
        "q8" | "glu8" => k::q8(1, t),
        "q4" | "glu4" => k::q4(1, t),
        _ => k::bf16s(1, t),
    };
    if t == 4 && rows <= 300 { k::ahead(&source, 4).unwrap_or(source) } else { source }
}

/// A K-quant product's kernel as built for runs of `length` (quants.rs `kproduct`).
fn built_kq(kq: Kq, rows: usize, cols: usize, length: usize) -> String {
    if kk::narrow_rows(cols) {
        return kk::step_as(kq, cols, kk::Shape { threads: 8, rows: 1 });
    }
    let (r, t) = if length == 1 { (1, 1) } else { kk::run_shape(rows, cols, length) };
    kk::product(kq, r, t)
}

/// The texts of a step's entry: each length's kernel as built, then the shaped one.
fn step(d: &Dims, entry: &str) -> Option<String> {
    let (what, shape) = entry.split_once('=')?;
    let (kernel, lengths) = match what.split_once('@') {
        Some((kernel, lengths)) => (kernel, lengths.split('+').map(|l| l.parse().ok()).collect::<Option<Vec<usize>>>()?),
        None => (what, crate::step_shapes::LENGTHS.to_vec()),
    };
    let built = shape == "built";
    let (kind, of) = kernel.split_once(':').unwrap_or((kernel, ""));
    let mut text = String::new();
    match kind {
        "q8" | "q4" | "bf" | "glu8" | "glu4" => {
            let (rows, _) = pair(of)?;
            lengths.iter().for_each(|&l| text += &built_product(kind, rows, l));
            if kind.starts_with("glu") {
                text += &k::swiglu();
            }
            if !built {
                let tile: Tile = shape.parse().ok()?;
                text += &match kind {
                    "q8" => k::q8_as(tile),
                    "q4" => k::q4_as(tile),
                    "bf" => k::bf16_as(tile),
                    _ => k::glu_as(kind == "glu8", tile),
                };
            }
        }
        "kq" | "q4k" | "q5k" | "q6k" | "iq4xs" | "up" | "up-q4k" | "up-q5k" | "up-q6k" | "up-iq4xs" => {
            let (rows, cols) = pair(of)?;
            let up = kind.starts_with("up");
            let named = kind.trim_start_matches("up").trim_start_matches('-');
            let kinds: Vec<Kq> = match kind_named(named) {
                Some(kq) => vec![kq],
                None => KINDS.to_vec(),
            };
            for kq in kinds {
                lengths.iter().for_each(|&l| text += &built_kq(kq, rows, cols, l));
                if up {
                    text += &(k::lowrank() + &k::combine());
                }
                if !built {
                    let dense: Dense = shape.parse().ok()?;
                    text += &if up { kw::mixer_up_for(kq, cols, dense) } else { kw::product_for(kq, cols, dense) };
                }
            }
        }
        "back" => {
            text += &(k::after_moe_at(d.d).unwrap_or_default() + &k::after_mixer_at(d.d).unwrap_or_default());
            if !built {
                text += &(k::after_moe_four(d.d).unwrap_or_default() + &k::after_mixer_four(d.d).unwrap_or_default());
            }
        }
        "scores" => {
            let (heads, kv) = pair(of).unwrap_or((d.heads, d.kv));
            text += &k::attend_scores();
            if !built {
                text += &k::attend_scores_by(heads / kv.max(1), shape.parse().ok()?);
            }
        }
        "class" => {
            text += &k::attend_class(d.blocks, 32);
            if !built {
                // (An e behind the shape: one head, its loads asked for before the reductions.)
                let (shape, early) = shape.strip_suffix('e').map_or((shape, false), |s| (s, true));
                let (own, ahead) = shape.split_once('a')?;
                text += &match early {
                    true => k::attend_class_early(d.blocks, ahead.parse().ok()?),
                    false => k::attend_class_by(d.blocks, ahead.parse().ok()?, own.parse().ok()?),
                };
            }
        }
        "delta" => {
            text += &(k::delta_relay(4) + &k::delta_relay_once(4));
            if !built {
                let groups: usize = shape.parse().ok()?;
                text += &(k::delta_relay(groups) + &k::delta_relay_once(groups));
            }
        }
        "chain" => text += entry, // how a chain's draft steps are recorded (calls.rs), not a kernel's source
        _ => return None,
    }
    Some(text)
}

/// The texts of a read's entry: the kernel as built, then the shaped one, for every packing it may serve.
fn read(d: &Dims, entry: &str) -> Option<String> {
    let (what, shape) = entry.split_once('=')?;
    if what == "built" {
        return Some(entry.to_string()); // from how many positions on the experts by expert are as built: no kernel
    }
    let (kind, cols) = match what.split_once('@') {
        Some((kind, cols)) => (kind, Some(cols.parse::<usize>().ok()?)),
        None => (what, None),
    };
    let shaped: Option<Reads> = if shape == "built" { None } else { Some(shape.parse().ok()?) };
    let mut text = String::new();
    match kind {
        "q8" => {
            let cols = cols.unwrap_or(d.d);
            text += &k::batch(k::q8(k::RB, k::TB), cols, cols);
            if let Some(s) = shaped.filter(|s| s.fits_q8(cols)) {
                text += &kr::product_q8(cols, s);
            }
        }
        "gate" | "down" => {
            let cols = if kind == "gate" { d.d } else { d.ff };
            for kq in KINDS {
                text += &kk::experts_many(kq);
                text += &crate::kquant_rows::experts_rows_for(kq, cols, crate::kquant_rows::ROW_PAIRS);
                if let Some(s) = shaped.filter(|s| s.fits(cols)) {
                    text += &kr::by_expert(kq, cols, s);
                }
            }
        }
        named => {
            let kq = kind_named(named)?;
            let cols = cols.unwrap_or(d.d);
            let (r, t, br, bp) = kk::batch_shape(cols);
            text += &kk::product_blocked(kq, r, t, br, bp);
            if let Some(s) = shaped.filter(|s| s.fits(cols)) {
                text += &kr::product(kq, cols, s, cols, 0);
            }
        }
    }
    Some(text)
}

/// The texts of a VRAM experts' entry: as built, then the shaped one, for the packing it names or every one.
fn experts(d: &Dims, entry: &str) -> Option<String> {
    let (part, kinds, shape) = match entry {
        "fewer" => ("both", KINDS.to_vec(), None),
        _ => {
            let (what, shape) = entry.split_once('=')?;
            let (part, kind) = what.split_once(':').map_or((what, None), |(p, k)| (p, Some(k)));
            let kinds = match kind {
                Some(k) => vec![kind_named(k)?],
                None => KINDS.to_vec(),
            };
            (part, kinds, if shape == "built" { None } else { Some(shape.parse::<Wide>().ok()?) })
        }
    };
    let mut text = String::new();
    for kq in kinds {
        let few = entry == "fewer";
        if part != "out" {
            text += &kk::experts_in_sized(kq, d.d, d.ff, few).0;
            if let Some(w) = shape {
                text += &kw::experts_in(kq, d.d, w, true);
            }
        }
        if part != "in" {
            text += &kk::experts_out_sized(kq, d.ff, few).0;
            if let Some(w) = shape {
                text += &kw::experts_out(kq, d.ff, w);
            }
        }
    }
    Some(text)
}

/// The words of a placed kernels' entry (mma/placed.rs): the kernel in the entry's shape for a product of its class, and
/// in the rule's in its place (`placed::rule`), SPIR-V as this engine writes it.
fn placed(entry: &str) -> Option<String> {
    let asked: crate::mma::placed::Asked = entry.parse().ok()?;
    let (what, _) = entry.split_once('=')?;
    let (kind, rest) = what.split_once('@')?;
    let cols: u32 = rest.split_once(':')?.0.parse().ok()?;
    let class = rest.split_once(':')?.1;
    let codes = [crate::mma::Codes::Q8, crate::mma::Codes::Iq4, crate::mma::Codes::Iq4xs, crate::mma::Codes::Q4k, crate::mma::Codes::Q5k, crate::mma::Codes::Q6k].into_iter().find(|&c| crate::mma::placed::name_of(c) == kind)?;
    let rows = [crate::mma::placed::Class::Few, crate::mma::placed::Class::Mid, crate::mma::placed::Class::Tall].into_iter().find(|c| c.word() == class)?.rows();
    let blocks = cols / 32;
    let words = |sh: crate::mma::Shape| crate::mma::placed::product(rows, blocks, sh, codes, rows, 0, false);
    let all = [words(crate::mma::placed::rule(codes, rows)), words(asked.of(codes, rows, cols)?)].concat();
    Some(all.iter().map(|w| format!("{w:08x}")).collect())
}

/// The texts of an experts by expert's entry (kquant_many.rs): the kernels in the entry's shape and in AMD's in its place, a
/// short piece's and a long one's, for every packing it may serve.
fn many(d: &Dims, entry: &str) -> Option<String> {
    use crate::kquant_many::{kernel, AMD};
    let asked: crate::kquant_many::Asked = entry.parse().ok()?;
    let (cols, shape) = match (asked.gate, asked.down) {
        (Some(s), None) => (d.d, s),
        (None, Some(s)) => (d.ff, s),
        _ => return None,
    };
    Some(KINDS.into_iter().flat_map(|kq| [AMD, AMD.whole(), shape, shape.whole()].map(|s| kernel(kq, cols, s))).collect())
}

/// The hash of the sources of the kernels a tune's entry in `part`'s syntax names, as this engine writes them; None where
/// it names none this engine has (then the entry is left out).
pub fn hash(d: &Dims, part: Part, entry: &str) -> Option<String> {
    let texts = std::panic::catch_unwind(|| match part {
        Part::Step => step(d, entry),
        Part::Read => read(d, entry),
        Part::Kq => experts(d, entry),
        Part::Placed => placed(entry),
        Part::Many => many(d, entry),
    })
    .ok()
    .flatten()?;
    Some(format!("{:016x}", super::fnv(texts.as_bytes())))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every entry of the cards' own sets has a hash, the same each time; the shape and the length count in it.
    #[test]
    fn every_entry_of_the_cards_sets_has_a_hash() {
        let d = Dims { d: 2048, ff: 512, heads: 16, kv: 2, blocks: 512 };
        let kinds = [[Kq::Iq4xs, Kq::Iq4xs, Kq::Q4k]];
        for vendor in [0x1002, 0x10DE] {
            let step: crate::step_shapes::Shapes = crate::step_shapes::of_card(vendor).parse().unwrap();
            let read: kr::Asked = kr::of_card(vendor, &kinds).unwrap().parse().unwrap();
            let kq: kw::Asked = kw::of_card(vendor).parse().unwrap();
            for (part, entries) in [(Part::Step, step.entries()), (Part::Read, read.entries()), (Part::Kq, kq.entries())] {
                for e in entries {
                    let h = hash(&d, part, &e);
                    assert!(h.is_some() && h == hash(&d, part, &e), "{e}");
                }
            }
        }
        for (part, entry) in [(Part::Placed, "q8@8192:few=64x32x2x2"), (Part::Placed, "q5k@2048:tall=64x32x2x2"), (Part::Many, "gate=16x1x256/w4"), (Part::Many, "down=8x1x512/w8")] {
            let h = hash(&d, part, entry);
            assert!(h.is_some() && h == hash(&d, part, entry), "{entry}");
        }
        assert_ne!(hash(&d, Part::Placed, "q8@8192:few=64x32x2x2"), hash(&d, Part::Placed, "q8@8192:few=64x64x2x2"));
        assert_ne!(hash(&d, Part::Placed, "q8@8192:few=64x32x2x2"), hash(&d, Part::Placed, "q8@8192:mid=64x32x2x2"));
        assert_ne!(hash(&d, Part::Many, "gate=16x1x256/w4"), hash(&d, Part::Many, "down=16x1x256/w4"));
        assert!(hash(&d, Part::Placed, "q8@8192:few=64x30x2x2").is_none() && hash(&d, Part::Many, "gate=16x1x512/w8,down=16x1x512/w8").is_none());
        assert_ne!(hash(&d, Part::Step, "q8:260x8192@2=1x1a4"), hash(&d, Part::Step, "q8:260x8192@2=1x1a8"));
        assert_ne!(hash(&d, Part::Step, "class:16x2=1a16"), hash(&d, Part::Step, "class:16x2=1a16e"));
        assert!(hash(&d, Part::Step, "q5k:12288x2048@8=m8x1x1024/w16").is_some());
        assert_ne!(hash(&d, Part::Step, "q8:260x8192@2=1x1a4"), hash(&d, Part::Step, "q8:260x8192@4=1x1a4"));
        assert!(hash(&d, Part::Step, "nothing=1").is_none() && hash(&d, Part::Kq, "in:q7=32x1").is_none());
    }
}
