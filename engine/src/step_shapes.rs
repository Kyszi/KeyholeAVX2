//! The shapes of the kernels of a step and a short run (up to 8 positions), by card: the same bits in every shape.
//!
//! Which shape of a kernel is fastest differs by card, by matrix and packing, and by length of run. AMD's cards take the
//! set `kbench writes MODEL HEAD` found on an RX 7900 GRE over unsloth's six files of Qwen4-35B-A3B and the 8-bit one
//! (`of_card`; results/kernels-kq.md, "A written token's kernels in shapes of their own"), NVIDIA's the set it found on an
//! RTX 3090 with UD-IQ4_XS (results/rtx3090.md); every other card has the kernels as built. KEYHOLE_STEP_SHAPES=0: as built on every card. Any other value is the set itself, and the card's
//! own is left out: a list by commas of KERNEL=SHAPE, or KERNEL@LENGTHS=SHAPE for the runs of some lengths alone, of
//! `LENGTHS`, with a + between two: 1, 2, 4 (for 3 and 4), 6 (for 5 and 6) and 8 (for 7 and 8). A kernel the list does
//! not name is as built, at the lengths it does not name too; KERNEL=built names it as built, which matters where a
//! tune's entries go over a card's own (crate::tune, `Shapes::merged`). The set is a value of the loaded model
//! (crate::tune::Set), so that one process can hold two:
//!
//! - `q8:ROWSxCOLS`, `q4:ROWSxCOLS`, `bf:ROWSxCOLS`: a product over Q8_0, Q4_0 or bf16 (qwen4_kernels `Tile`: "4x2a8",
//!   "4x2a2/16g128");
//! - `q4k:ROWSxCOLS`, `q5k:`, `q6k:`, `iq4xs:`: a product over that packing (kquant_wide `Dense`: "32x2t4/local",
//!   "m4x1x512/w8");
//!   `kq:ROWSxCOLS`: over any of the four that the list does not name itself;
//! - `up-q4k:ROWSxCOLS`, `up-q5k:`, `up-q6k:`, `up-iq4xs:`, and `up:` for any of them: a mixer's up product with its
//!   low-rank step and its output in one kernel (kquant_wide::mixer_up_for), where the three are kernels of their own
//!   otherwise;
//! - `glu8:ROWSxCOLS`, `glu4:ROWSxCOLS`: the shared expert's activation and its down product in one kernel, over Q8_0 or
//!   Q4_0 (glu_as, a `Tile`), where they are two otherwise;
//! - `back=4`: the write-backs with four elements a thread (qwen4_kernels::after_moe_four, after_mixer_four);
//! - `scores:HEADSxKV=N`: the attention's scores for so many query and key heads, N query heads a thread
//!   (attend_scores_by); `scores=N`: for any;
//! - `class:HEADSxKV=NaM`: the attention's sums, N query heads a workgroup, M values ahead (attend_class_by), or with an e
//!   behind it, such as 1a16e, one head and its loads asked for before the reductions (attend_class_early); `class=`;
//! - `delta=N`: the delta rule's relay, N threads a column (delta_relay_once);
//! - `chain=raw`: a chain's draft steps past wgpu's checks of an indirect dispatch (calls.rs).

use crate::kquant_wide::Dense;
use crate::kquants::Kq;
use crate::qwen4_kernels::Tile;
use std::sync::atomic::{AtomicBool, Ordering};

/// The longest runs of the lengths a shape is chosen for.
pub const LENGTHS: [usize; 5] = [1, 2, 4, 6, 8];

/// The shapes an AMD card takes.
const AMD: &str = concat!(
    "q8:256x8192@2=1x1a4,q8:256x8192@4=1x2a8,q8:256x8192@6=1x3a2,q8:256x8192@8=1x4a8,",
    "q8:260x8192@2=1x1a4,q8:260x8192@4=1x2a8,q8:260x8192@6=1x3a2,q8:260x8192@8=1x4a8,",
    "q8:1024x2048@2+4=2x2a2,q8:1024x2048@6=1x3a2,q8:1024x2048@8=2x8a2,",
    "q8:2048x4096@2=2x2a2,q8:2048x4096@6=2x3a1/16,q8:2048x4096@8=2x8a2,",
    "q8:9216x2048@2=1x1a4,q8:9216x2048@6=4x6a2,q8:9216x2048@8=2x8a4,",
    "q5k:12288x2048@4=16x2t4,q5k:12288x2048@6=16x2t6,",
    "q6k:248320x2048@2=32x2g128/local,q6k:248320x2048@6=32x2t6,",
    "bf:257x2048@1+2=1x1a8,bf:257x2048@4=1x2a8,bf:257x2048@6=1x3a8,bf:257x2048@8=1x4a8,",
    "bf:640x2048@4+8=1x4a8,bf:640x2048@1+2=1x1a8,bf:640x2048@6=1x3a8,",
    "bf:10240x2048@2+4=2x2a8,bf:10240x2048@1=1x1a8,bf:10240x2048@6=2x3a8,bf:10240x2048@8=2x4a8,",
    "glu8:2048x512@2=1x2a2,glu8:2048x512@1=1x1a2,glu8:2048x512@4=4x4a2,glu8:2048x512@6=4x6a2,",
    "up-q6k:8192x256@1+2=8x1g32,up-q6k:8192x256@4=8x1t2/gather,up-q6k:8192x256@6=8x1t3/gather,up-q6k:8192x256@8=8x1t4,",
    "scores:16x2=4,",
    "class:16x2=1a16e,",
    "q4:256x8192@1=1x1a4,",
    "q4:260x8192@1=1x1a4,",
    "q4:2048x4096@1=2x1a2,",
    "q4:9216x2048@1=2x1a4,",
    "q4:2048x2048@1=2x1a4,q4:2048x2048@4=2x4a4,",
    "q8:12352x2048@2=1x1a4,q8:12352x2048@6=4x6a2,q8:12352x2048@8=2x8a2,",
    "q8:248320x2048@2=1x1a4,q8:248320x2048@6=8x3a2,q8:248320x2048@8=4x4a2,",
    "q6k:12288x2048@2=32x2g128/local,q6k:12288x2048@4=16x2t4,q6k:12288x2048@6=16x2t6,",
    "q8:10240x2048@2=2x2a4,q8:10240x2048@6=4x6a2,q8:10240x2048@8=2x8a4,",
);

/// The shapes an NVIDIA card takes: `kbench writes` on an RTX 3090 with UD-IQ4_XS and its head, 3 rounds, as it printed
/// them, the K-quants' named by their packing in that file. Those that pass values between a subgroup's threads (/pass)
/// need its subgroup operations, which NVIDIA's cards have on unless KEYHOLE_SUBGROUPS=0 (gpu.rs); without them the set
/// is left out whole.
const NVIDIA: &str = concat!(
    "q8:256x8192@1=1x1a16,q8:256x8192@2=1x1a16,q8:256x8192@4=1x4a8,q8:256x8192@8=1x8a2,",
    "q8:260x8192@1=1x1a16,q8:260x8192@2=1x2a16,q8:260x8192@4=1x4a8,q8:260x8192@6=1x6a2,q8:260x8192@8=1x8a2,",
    "q8:1024x2048@4=2x2a8,q8:1024x2048@6=2x3a8,q8:1024x2048@8=2x4a4,",
    "q8:2048x4096@4=2x4a2,q8:2048x4096@6=4x6a4,q8:2048x4096@8=4x4a2,",
    "q8:9216x2048@4=2x4a4,q8:9216x2048@6=2x6a2,q8:9216x2048@8=2x8a2,",
    "q5k:12288x2048@1=32x2/gather,q5k:12288x2048@2=32x2t2/pass,q5k:12288x2048@4+8=32x4t4/pass,q5k:12288x2048@6=32x4t6,",
    "q6k:248320x2048@1=32x2,q6k:248320x2048@2=32x4t2/pass,q6k:248320x2048@4+8=32x4t4/pass,q6k:248320x2048@6=32x4t6/pass,",
    "bf:257x2048@1=1x1a8,bf:257x2048@2=1x1a4,bf:257x2048@4=1x2a4,bf:257x2048@6=1x3a8,bf:257x2048@8=1x4a4,",
    "bf:640x2048@1+2=1x1a4,bf:640x2048@4=1x2a4,bf:640x2048@6=1x3a8,",
    "bf:10240x2048@2=1x2a4,bf:10240x2048@4=2x2a4,bf:10240x2048@6=1x6a2,bf:10240x2048@8=2x4a4,",
    "glu8:2048x512@1=2x1a2,glu8:2048x512@2=4x1a2,glu8:2048x512@4=4x2a2,glu8:2048x512@6=4x3a2,glu8:2048x512@8=4x4a2,",
    "up-q6k:8192x256@1=8x1/pass,up-q6k:8192x256@2=8x1t2/gather,up-q6k:8192x256@4=8x1t4/gather,up-q6k:8192x256@6=8x2t3/gather,up-q6k:8192x256@8=8x2t4/gather,",
    "back=4,scores:16x2=8,class:16x2=4a32,",
    "q4:256x8192@1=1x1a16,q4:260x8192@1=1x1a16,q4:1024x2048@1=1x1a4,q4:2048x4096@1=2x1a8,q4:9216x2048@1=2x1a2,",
    "q4:2048x2048@1=2x1a2,q4:2048x2048@4=2x4a4,glu4:2048x512@1=4x1a1/16,q4:36897x2048@1=2x1a2,",
    "chain=raw",
);

/// A card's own set, by its maker.
pub fn of_card(vendor: u32) -> &'static str {
    match vendor {
        0x1002 => AMD,
        0x10DE => NVIDIA,
        _ => "",
    }
}

/// The set a card of `vendor` takes where KEYHOLE_STEP_SHAPES is not set, as the variable writes it ("" for none): a
/// search's baseline (search.rs).
pub fn of_vendor(vendor: u32) -> &'static str {
    of_card(vendor)
}

/// An entry of a set: the kernel, the lengths it is for, the shape as written; and whether the load has used it.
#[derive(Debug)]
struct Entry {
    kernel: String,
    lengths: Vec<usize>,
    shape: String,
    used: AtomicBool,
}

impl Clone for Entry {
    fn clone(&self) -> Entry {
        Entry { kernel: self.kernel.clone(), lengths: self.lengths.clone(), shape: self.shape.clone(), used: AtomicBool::new(self.used.load(Ordering::Relaxed)) }
    }
}

/// A set of shapes, as the variable has it.
#[derive(Debug, Default, Clone)]
pub struct Shapes(Vec<Entry>);

impl std::str::FromStr for Shapes {
    type Err = String;
    fn from_str(s: &str) -> Result<Shapes, String> {
        let entry = |e: &str| {
            let (what, shape) = e.split_once('=').ok_or_else(|| format!("{e}: KERNEL=SHAPE or KERNEL@LENGTHS=SHAPE"))?;
            let (kernel, lengths) = match what.split_once('@') {
                None => (what, LENGTHS.to_vec()),
                Some((kernel, lengths)) => (kernel, lengths.split('+').map(|l| l.parse().ok().filter(|n| LENGTHS.contains(n)).ok_or_else(|| format!("{e}: lengths of {LENGTHS:?}"))).collect::<Result<_, _>>()?),
            };
            let entry = Entry { kernel: kernel.to_string(), lengths, shape: shape.to_string(), used: AtomicBool::new(false) };
            entry.read().map_err(|why| format!("{e}: {why}"))?;
            Ok(entry)
        };
        s.split(',').filter(|e| !e.is_empty()).map(entry).collect::<Result<_, String>>().map(Shapes)
    }
}

/// What an entry's shape is, by its kernel.
enum Shape {
    Tile(Tile),
    Dense(Dense, usize, bool), // the matrix's columns; a mixer's fused up product
    Other,
    Built, // the kernel as built
}

impl Entry {
    /// The shape as what its kernel takes, or why it is none.
    fn read(&self) -> Result<Shape, String> {
        let (kind, of) = self.kernel.split_once(':').unwrap_or((&self.kernel, ""));
        let pair = || of.split_once('x').and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)));
        let one = |of: &[usize]| self.shape.parse::<usize>().ok().filter(|n| of.contains(n)).map(|_| Shape::Other).ok_or_else(|| format!("one of {of:?}"));
        let step = |positions: usize| if positions > 1 && self.lengths.contains(&1) { Err("a step has one position".to_string()) } else { Ok(()) };
        let known = ["q8", "q4", "bf", "glu8", "glu4", "kq", "q4k", "q5k", "q6k", "iq4xs", "up", "up-q4k", "up-q5k", "up-q6k", "up-iq4xs", "back", "scores", "delta", "class", "chain"];
        let shape = match kind {
            _ if self.shape == "built" && known.contains(&kind) => Shape::Built,
            "q8" | "q4" | "bf" | "glu8" | "glu4" => {
                let tile: Tile = self.shape.parse()?;
                step(tile.positions)?;
                Shape::Tile(tile)
            }
            "kq" | "q4k" | "q5k" | "q6k" | "iq4xs" | "up" | "up-q4k" | "up-q5k" | "up-q6k" | "up-iq4xs" => {
                let dense: Dense = self.shape.parse()?;
                step(dense.positions)?;
                if dense.many.is_some_and(|m| m.turned) {
                    return Err("how a matrix lies in VRAM is the load's to choose (KEYHOLE_TURN)".into());
                }
                if dense.many.is_some() && kind.starts_with("up") {
                    return Err("a mixer's up product is not in kquant_many's form".into());
                }
                Shape::Dense(dense, pair().ok_or("ROWSxCOLS")?.1, kind.starts_with("up"))
            }
            "back" => one(&[4])?,
            "scores" => one(&[1, 2, 4, 8])?,
            "delta" => one(&[2, 4, 8])?,
            "class" => heads_ahead(&self.shape).map(|_| Shape::Other).ok_or("1, 2 or 4 heads and 8, 16 or 32 values, such as 2a16, or 1a16e")?,
            "chain" if self.shape == "raw" => Shape::Other,
            "chain" => return Err("raw".into()),
            _ => return Err("no kernel has such a name".into()),
        };
        match kind {
            "back" | "delta" | "chain" if !of.is_empty() => Err("it has one shape for every matrix".into()),
            "scores" | "class" if of.is_empty() => Ok(shape),
            "back" | "delta" | "chain" => Ok(shape),
            _ if pair().is_none() => Err("two numbers behind its name, such as 260x8192".into()),
            _ => Ok(shape),
        }
    }
}

/// A `class` shape: query heads a workgroup, values asked for at once, and whether they are before the reductions.
fn heads_ahead(shape: &str) -> Option<(usize, usize, bool)> {
    let (shape, early) = shape.strip_suffix('e').map_or((shape, false), |s| (s, true));
    let (own, ahead) = shape.split_once('a')?;
    let own = own.parse().ok().filter(|n| [1, 2, 4].contains(n) && (*n == 1 || !early))?;
    Some((own, ahead.parse().ok().filter(|n| [8, 16, 32].contains(n))?, early))
}

impl std::fmt::Display for Entry {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.kernel)?;
        if self.lengths != LENGTHS {
            write!(f, "@{}", self.lengths.iter().map(|l| l.to_string()).collect::<Vec<_>>().join("+"))?;
        }
        write!(f, "={}", self.shape)
    }
}

impl Shapes {
    /// The entry of `kernel` for runs of `length`: of that name, else of the name that stands for any like it.
    fn entry(&self, kernel: &str, length: usize) -> Option<&Entry> {
        let find = |kernel: &str| self.0.iter().find(|e| e.kernel == kernel && e.lengths.contains(&length));
        let (kind, of) = kernel.split_once(':').unwrap_or((kernel, ""));
        find(kernel).or_else(|| match kind {
            "q4k" | "q5k" | "q6k" | "iq4xs" => find(&format!("kq:{of}")),
            "scores" | "class" => find(kind),
            _ if kind.starts_with("up-") => find(&format!("up:{of}")),
            _ => None,
        })
    }

    /// What keeps a device of `limits` from running these, if anything does: more threads a workgroup or more workgroup
    /// memory than it has, or without `subgroups` values passed between a subgroup's threads. A kernel of such a shape
    /// may end the device.
    pub fn too_large(&self, limits: &wgpu::Limits, subgroups: bool) -> Option<String> {
        let (threads, room) = (limits.max_compute_invocations_per_workgroup as usize, limits.max_compute_workgroup_storage_size as usize);
        self.0.iter().find_map(|e| {
            let (group, memory, passes) = match e.read().ok()? {
                Shape::Tile(t) => (t.four.unwrap_or(64), t.rows * t.positions * t.four.unwrap_or(16) * 16, false),
                Shape::Dense(d, cols, up) => (d.wide.group, d.memory(cols, up), d.wide.passes()),
                Shape::Other if e.kernel == "delta" => (128 * e.shape.parse::<usize>().ok()?, 0, false),
                Shape::Other | Shape::Built => return None,
            };
            match passes && !subgroups {
                true => Some(format!("{e} needs the card's subgroup operations (KEYHOLE_SUBGROUPS=1)")),
                false => (group > threads || memory > room).then(|| format!("{e} takes {group} threads a workgroup and {memory} bytes of workgroup memory, more than this card has")),
            }
        })
    }

    /// The entries the load has used, or with `false` those it has not.
    fn listed(&self, used: bool) -> String {
        self.0.iter().filter(|e| e.used.load(Ordering::Relaxed) == used).map(|e| e.to_string()).collect::<Vec<_>>().join(",")
    }
}

impl Shapes {
    /// The shape of `kernel` for runs of `length`, as written; None as built, where the set names none or names it so
    /// (`built`).
    pub fn of(&self, kernel: &str, length: usize) -> Option<&str> {
        self.entry(kernel, length).and_then(|e| {
            e.used.store(true, Ordering::Relaxed);
            (e.shape != "built").then_some(e.shape.as_str())
        })
    }

    /// The shape chosen for `kernel` for runs of `length`, read as its kernel takes it.
    pub fn shape<T: std::str::FromStr<Err = String>>(&self, kernel: &str, length: usize) -> Option<T> {
        self.of(kernel, length).map(|s| s.parse().unwrap_or_else(|e| panic!("step shapes: {kernel}: {e}")))
    }

    /// The kernels that do in one what several do otherwise (`up`, `glu8`, `glu4`), for runs of each of `LENGTHS`: what
    /// `make` makes of a length's shape, its kernel and its grid, the same kernel for lengths of the same shape. A length
    /// with no shape has a grid of no workgroups: its runs keep the several. None where no length has one.
    pub fn fused<T: std::str::FromStr<Err = String> + Copy + PartialEq>(&self, kernel: &str, mut make: impl FnMut(T) -> (usize, [u32; 3])) -> Option<Vec<(usize, usize, [u32; 3])>> {
        let shapes: [Option<T>; 5] = LENGTHS.map(|length| self.shape(kernel, length));
        let mut made: Vec<(T, (usize, [u32; 3]))> = vec![];
        for shape in shapes.into_iter().flatten() {
            if !made.iter().any(|m| m.0 == shape) {
                made.push((shape, make(shape)));
            }
        }
        let some = made.first()?.1 .0;
        Some(LENGTHS.iter().zip(shapes).map(|(&length, shape)| match shape.and_then(|s| made.iter().find(|m| m.0 == s)) {
            Some((_, (kernel, grid))) => (length, *kernel, *grid),
            None => (length, some, [1, 0, 0]),
        }).collect())
    }

    /// The number chosen for `kernel` (`back`, `scores`, `delta`).
    pub fn number(&self, kernel: &str) -> Option<usize> {
        self.of(kernel, LENGTHS[0]).and_then(|s| s.parse().ok())
    }

    /// The attention's sums for `heads` query and `kv` key heads (`class`): query heads a workgroup, values asked for at once,
    /// and whether before the reductions.
    pub fn class(&self, heads: usize, kv: usize) -> Option<(usize, usize, bool)> {
        self.of(&format!("class:{heads}x{kv}"), LENGTHS[0]).and_then(heads_ahead)
    }

    /// Whether a chain's draft steps go past wgpu (calls.rs).
    pub fn raw_chain(&self) -> bool {
        self.of("chain", LENGTHS[0]).is_some()
    }

    /// What the load took of the shapes, for its one line; None where it has every kernel as built. With `told` (the set
    /// is a variable's list), what of it fits no kernel of this model too.
    pub fn taken(&self, told: bool) -> Option<String> {
        let (used, unused) = (self.listed(true), self.listed(false));
        let told = told && !unused.is_empty();
        (!used.is_empty() || told).then(|| used + &if told { format!("; of no kernel of this model: {unused}") } else { String::new() })
    }

    /// Whether the set names no shape at all.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// This set with the entries of `over` in the place of its own of the same kernels and lengths: a tune's entries over
    /// a card's own set (crate::tune). An entry of `over` that names a kernel as built (`built`) keeps it as built there.
    pub fn merged(&self, over: &Shapes) -> Shapes {
        let mut all: Vec<Entry> = self.0.iter().map(|e| Entry { used: AtomicBool::new(false), ..e.clone() }).collect();
        for o in &over.0 {
            all.iter_mut().filter(|e| e.kernel == o.kernel).for_each(|e| e.lengths.retain(|l| !o.lengths.contains(l)));
            all.retain(|e| !e.lengths.is_empty());
            all.push(Entry { used: AtomicBool::new(false), ..o.clone() });
        }
        Shapes(all)
    }

    /// Each entry as written, one for each.
    pub fn entries(&self) -> Vec<String> {
        self.0.iter().map(|e| e.to_string()).collect()
    }
}

impl std::fmt::Display for Shapes {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.entries().join(","))
    }
}

/// The name of a product over `kind` of `rows` rows by `cols`, or with `up` of a mixer's fused one.
pub fn name_of(kind: Kq, rows: usize, cols: usize, up: bool) -> String {
    format!("{}{}:{rows}x{cols}", if up { "up-" } else { "" }, crate::kquant_reads::name_of(kind))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_is_read_as_it_is_written() {
        let text = "q8:260x8192@1+2=1x1a4,q8:260x8192@4=1x4a16,kq:12288x2048=32x2,q6k:12288x2048@4=32x2t4/local,up:8192x256=8x1,up-q5k:8192x256@1=8x2,scores:16x2=4,class=2a16,class:16x2=1a16e,q5k:12288x2048@8=m8x1x1024/w16,back=4,chain=raw";
        let s: Shapes = text.parse().unwrap();
        for (kernel, length, want) in [
            ("q8:260x8192", 2, Some("1x1a4")), ("q8:260x8192", 4, Some("1x4a16")), ("q8:260x8192", 8, None),
            ("q6k:12288x2048", 4, Some("32x2t4/local")), ("q6k:12288x2048", 1, Some("32x2")), ("q5k:12288x2048", 4, Some("32x2")), ("q5k:8x256", 1, None),
            ("up-q5k:8192x256", 1, Some("8x2")), ("up-q6k:8192x256", 1, Some("8x1")), ("scores:16x2", 1, Some("4")), ("scores:24x2", 1, None), ("class:24x2", 1, Some("2a16")), ("class:16x2", 1, Some("1a16e")), ("q5k:12288x2048", 8, Some("m8x1x1024/w16")),
        ] {
            assert_eq!(s.of(kernel, length), want, "{kernel} at {length}");
        }
        assert_eq!((s.listed(false).as_str(), "".parse::<Shapes>().unwrap().0.len()), ("back=4,chain=raw", 0));
        assert!(format!("{},{}", s.listed(true), s.listed(false)) == text);
        for s in ["q8:260x8192@3=1x1a4", "other=1", "back", "back=2", "q8=1x1a4", "q8:260x8192=1x2a4", "q8:260x8192@2+1=1x2a4", "kq:260x8192=1x2a4", "chain=on", "class=3a8", "class=2a16e", "q5k:12288x2048@4=m4x1x512/w8/t", "up:8192x256=m1x1x64", "back:2x2=4", "delta=3", "other:2x2=built", "q8=built"] {
            assert!(s.parse::<Shapes>().is_err(), "{s}");
        }
    }

    /// A tune's entries go over a card's own set by kernel and length, and `built` keeps a kernel as built there.
    #[test]
    fn a_tune_goes_over_a_cards_own_set() {
        let own: Shapes = "q8:260x8192@2+4=1x2a8,q8:260x8192@8=1x4a8,kq:12288x2048=32x2,back=4,scores:16x2=4".parse().unwrap();
        let tune: Shapes = "q8:260x8192@4=2x2a2,q5k:12288x2048@1=built,back=built,q8:1024x2048@2=1x1a4".parse().unwrap();
        let both = own.merged(&tune);
        for (kernel, length, want) in [
            ("q8:260x8192", 2, Some("1x2a8")), ("q8:260x8192", 4, Some("2x2a2")), ("q8:260x8192", 8, Some("1x4a8")), ("q5k:12288x2048", 1, None), ("q5k:12288x2048", 2, Some("32x2")),
            ("q6k:12288x2048", 1, Some("32x2")), ("back", 1, None), ("scores:16x2", 1, Some("4")), ("q8:1024x2048", 2, Some("1x1a4")), ("q8:1024x2048", 4, None),
        ] {
            assert_eq!(both.of(kernel, length), want, "{kernel} at {length}");
        }
        assert_eq!(both.number("back"), None);
        assert_eq!(own.to_string().parse::<Shapes>().unwrap().to_string(), own.to_string());
        assert!("q8:260x8192@2=built".parse::<Shapes>().unwrap().too_large(&wgpu::Limits::default(), false).is_none());
    }

    #[test]
    fn a_card_is_not_asked_for_more_than_it_has() {
        let limits = |threads: u32, memory: u32| wgpu::Limits { max_compute_invocations_per_workgroup: threads, max_compute_workgroup_storage_size: memory, ..Default::default() };
        let large = |s: &str, l: &wgpu::Limits| s.parse::<Shapes>().unwrap().too_large(l, false).is_some();
        assert!(large("kq:12288x2048@4=32x2t4/local", &limits(1024, 32768)) && !large("kq:12288x2048@4=32x2t4/local", &limits(1024, 49152)));
        assert!(large("up:8192x256=8x1/pass", &limits(1024, 32768)) && large("delta=8", &limits(256, 32768)) && large("q8:2x2048=1x1a1/16g256", &limits(128, 32768)));
        // A card's own set is read, and fits what every card has that runs the engine's other kernels; NVIDIA's with the
        // subgroup operations its cards have on (an RTX 3090's limits), and not without them.
        for vendor in [0x1002, 0x8086] {
            assert!(of_card(vendor).parse::<Shapes>().unwrap().too_large(&limits(1024, 32768), false).is_none());
        }
        let nvidia: Shapes = of_card(0x10DE).parse().unwrap();
        assert!(nvidia.too_large(&limits(1024, 49152), true).is_none() && nvidia.too_large(&limits(1024, 49152), false).is_some());
        assert!(of_card(0x8086).is_empty());
    }
}
