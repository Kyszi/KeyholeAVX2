//! Tune for this card: which shapes a load's kernels take, and `engine tune`, which finds this card's own.
//!
//! Which shape of a kernel is fastest differs by card (step_shapes.rs, kquant_reads.rs, kquant_wide.rs, mma/placed.rs,
//! kquant_many.rs: the same bits in every shape). The shapes are a value of the loaded model (`Set`), not of the process, so that one process can hold
//! two sets and run them in turn (`engine tune`'s verdict, tune/verdict.rs). What a load takes, in order:
//!
//! 1. a verified tune of this card, this driver and this model's kernels, from the tune file (`file`): this card's own
//!    shapes over the defaults below, or the verdict that the defaults are best here;
//! 2. else the built-in set of the card's family, by its PCI device number (`FAMILIES`: only cards measured);
//! 3. else the set of the card's maker (AMD's measured on an RX 7900 GRE, NVIDIA's on an RTX 3090);
//! 4. else every kernel as built.
//!
//! KEYHOLE_TUNED=0 leaves the tune file out. KEYHOLE_STEP_SHAPES, KEYHOLE_READ_SHAPES, KEYHOLE_KQ_SHAPE, KEYHOLE_MMA_PLACED
//! and KEYHOLE_KQ_MANY, where set, give their part themselves, whatever the layers above say. A load says in one line where a tune could matter and
//! there is none, or the one there is runs no more (`Chosen::note`): the card has no built-in set and no verdict for this
//! driver and this model's kernels, its tune was made with another driver or other defaults, or its kernels changed.
//! Only for a file a tune covers (`untunable`): Qwen4-35B-A3B's files with experts in K-quants or IQ4_XS. `layered`
//! works the state and the line out, for a load and for `inspect` alike.

pub mod file;
pub mod sources;
pub mod verdict;

use crate::gguf::Gguf;
use crate::kquants::Kq;
use crate::mma::placed;
use crate::{kquant_many, kquant_reads, kquant_wide, step_shapes};

/// The shapes of a load's kernels: a step's and a short run's (step_shapes.rs), a read's (kquant_reads.rs), the VRAM
/// experts' (kquant_wide.rs), a long piece's fixed products on AMD's matrix units (mma/placed.rs) and a piece's experts
/// by expert (kquant_many.rs). A value of the loaded model.
#[derive(Clone, Debug, Default)]
pub struct Set {
    pub step: step_shapes::Shapes,
    /// None: every kernel of a read as built.
    pub read: Option<kquant_reads::Asked>,
    pub kq: kquant_wide::Asked,
    /// None named: each product in `placed::rule`'s shape.
    pub placed: placed::Asked,
    /// None named: the experts by expert in the kernels they took before kquant_many.
    pub many: kquant_many::Asked,
}

impl Set {
    /// The set of five lists, by `file::Part`, as the switches write them (an empty one: every such kernel as built, or
    /// as its rule has it).
    pub fn parse(texts: [&str; 5]) -> Result<Set, String> {
        let [step, read, kq, placed, many] = texts;
        let read = match read {
            "" | "0" => None,
            text => Some(text.parse::<kquant_reads::Asked>()?),
        };
        Ok(Set { step: step.parse()?, read, kq: kq.parse()?, placed: placed.parse()?, many: many.parse()? })
    }

    /// The five lists, as `parse` reads them.
    pub fn texts(&self) -> [String; 5] {
        [self.step.to_string(), self.read.as_ref().map_or(String::new(), |r| r.to_string()), self.kq.to_string(), self.placed.to_string(), self.many.to_string()]
    }

    /// The set of a card's maker for a file whose experts are in `kinds` (step_shapes::of_card, kquant_reads::of_card,
    /// kquant_wide::of_card, kquant_many::of_card; the placed kernels' rule, `placed::rule`), each part left out where the
    /// card cannot run it (`fits`).
    pub fn of_maker(vendor: u32, kinds: &[[Kq; 3]], limits: &wgpu::Limits, subgroups: bool) -> Set {
        let step = Some(step_shapes::of_card(vendor).parse::<step_shapes::Shapes>().expect("a card's own shapes")).filter(|s| s.too_large(limits, subgroups).is_none()).unwrap_or_default();
        let read = kquant_reads::of_card(vendor, kinds).map(|v| v.parse::<kquant_reads::Asked>().expect("a card's own shapes")).filter(|a| a.too_large(limits).is_none());
        let kq = Some(kquant_wide::of_card(vendor).parse::<kquant_wide::Asked>().expect("a card's own shapes")).filter(|k| subgroups || !k.passes()).unwrap_or_default();
        let many = Some(kquant_many::of_card(vendor, kinds)).filter(|m| m.too_large(limits).is_none()).unwrap_or_default();
        Set { step, read, kq, placed: placed::Asked::default(), many }
    }

    /// This set with `over`'s entries in the place of its own of the same kernels (a tune over the defaults).
    pub fn merged(&self, over: &Set) -> Set {
        let read = match (&self.read, &over.read) {
            (Some(own), Some(over)) => Some(own.merged(over)),
            (None, Some(over)) => Some(kquant_reads::Asked::default().merged(over)),
            (own, None) => own.clone(),
        };
        Set { step: self.step.merged(&over.step), read, kq: self.kq.merged(&over.kq), placed: self.placed.merged(&over.placed), many: self.many.merged(&over.many) }
    }

    /// What keeps a card of these limits from running the set, if anything does.
    pub fn too_large(&self, limits: &wgpu::Limits, subgroups: bool) -> Option<String> {
        self.step
            .too_large(limits, subgroups)
            .or_else(|| self.read.as_ref().and_then(|r| r.too_large(limits)).map(|s| format!("{s} takes {} threads a workgroup and {} bytes of workgroup memory, more than this card has", s.group, s.memory())))
            .or_else(|| (self.kq.passes() && !subgroups).then(|| format!("{} needs the card's subgroup operations (KEYHOLE_SUBGROUPS=1)", self.kq)))
            .or_else(|| self.placed.too_large(limits))
            .or_else(|| self.many.too_large(limits))
    }

    /// Whether it names no shape at all.
    pub fn is_empty(&self) -> bool {
        file::Part::ALL.into_iter().all(|part| !self.has(part))
    }

    /// Whether it names a shape of `part`.
    pub fn has(&self, part: file::Part) -> bool {
        match part {
            file::Part::Step => !self.step.is_empty(),
            file::Part::Read => self.read.as_ref().is_some_and(|r| !r.is_empty()),
            file::Part::Kq => !self.kq.is_empty(),
            file::Part::Placed => !self.placed.is_empty(),
            file::Part::Many => !self.many.is_empty(),
        }
    }
}

/// Where a load's shapes came from, as /health, /v1/models and the load say it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// A verified tune of this card, driver and model's kernels: shapes of its own.
    Tuned,
    /// A verified tune found the defaults best here.
    Checked,
    /// No tune; the card's family has a built-in set, or the file is one a tune does not cover (`untunable`), whose
    /// kernels take the engine's own shapes.
    BuiltIn,
    /// A tune of this card and model, made with another driver or against other defaults (or one whose first load ended
    /// before its first run): the defaults run until `tune --check` passes again.
    Unverified,
    /// No tune and no built-in set for the card's family.
    None,
}

impl State {
    /// The word /health and /v1/models give.
    pub fn word(self) -> &'static str {
        match self {
            State::Tuned => "tuned",
            State::Checked => "checked",
            State::BuiltIn => "built-in",
            State::Unverified => "unverified",
            State::None => "none",
        }
    }
}

/// The card a load opens, as a tune knows it: its name, maker and device by PCI number, its driver, and the threads of
/// its subgroups where the engine uses their operations (Gpu::wave; 0 where it does not).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub subgroups: u32,
}

impl Card {
    pub fn of(gpu: &crate::gpu::Gpu) -> Card {
        seam(Card { name: gpu.name.clone(), vendor: gpu.vendor, device: gpu.device_id, driver: gpu.driver.clone(), subgroups: gpu.wave })
    }
}

/// The card as a test pretends it, in a build with the feature `tune-test` alone (engine/Cargo.toml), which no release
/// has: KEYHOLE_TEST_CARD=VENDOR:DEVICE (hex) for another maker and PCI device, so that this PC stands in for a card of
/// no known family, or of no maker's set. Elsewhere the card as it is.
fn seam(card: Card) -> Card {
    #[cfg(feature = "tune-test")]
    {
        let hex = |s: &str| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
        if let Some((vendor, device)) = std::env::var("KEYHOLE_TEST_CARD").ok().and_then(|v| v.split_once(':').and_then(|(v, d)| Some((hex(v)?, hex(d)?)))) {
            return Card { vendor, device, ..card };
        }
    }
    card
}

/// The limits of `gpu` as the tune takes them (the shapes it may name, and the search's): its own, or in a build with the
/// feature `tune-test` those of KEYHOLE_TEST_LIMITS=THREADS:BYTES where tighter (threads a workgroup, bytes of workgroup
/// memory), to stand in for a smaller card.
pub fn limits(gpu: &crate::gpu::Gpu) -> wgpu::Limits {
    seam_limits(gpu.device.limits())
}

/// `limits` as the tune takes them (`limits`).
fn seam_limits(#[allow(unused_mut)] mut limits: wgpu::Limits) -> wgpu::Limits {
    #[cfg(feature = "tune-test")]
    if let Some((threads, bytes)) = std::env::var("KEYHOLE_TEST_LIMITS").ok().and_then(|v| v.split_once(':').and_then(|(t, b)| Some((t.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))) {
        limits.max_compute_invocations_per_workgroup = limits.max_compute_invocations_per_workgroup.min(threads);
        limits.max_compute_workgroup_size_x = limits.max_compute_workgroup_size_x.min(threads);
        limits.max_compute_workgroup_storage_size = limits.max_compute_workgroup_storage_size.min(bytes);
    }
    limits
}

/// The driver as Vulkan's adapter names it and gives its version ("AMD proprietary driver 25.12.1"): a tune is for one.
pub fn driver_of(info: &wgpu::AdapterInfo) -> String {
    let both = format!("{} {}", info.driver.trim(), info.driver_info.trim());
    match both.trim() {
        "" => "unnamed".into(),
        named => named.to_string(),
    }
}

/// The card the engine would open (Gpu::new's choice, gpu::chosen_adapter), as a load knows it once it is open (its
/// subgroups too, gpu::wave_of), and its limits (`limits`), without opening it: for `inspect` and `engine tune`.
pub fn card() -> Option<(Card, wgpu::Limits)> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
    let adapter = crate::gpu::chosen_adapter(&instance)?;
    let info = adapter.get_info();
    let card = seam(Card { name: info.name.clone(), vendor: info.vendor, device: info.device, driver: driver_of(&info), subgroups: crate::gpu::wave_of(&adapter) });
    Some((card, seam_limits(adapter.limits())))
}

/// A card family with a built-in set: the cards of these PCI device numbers, and where the numbers come from. Only cards
/// measured are here (step 0 of the design: a card's fastest shapes differ even between drivers). The set itself is its
/// maker's today (`Set::of_maker`), measured on that card.
pub struct Family {
    pub name: &'static str,
    pub vendor: u32,
    pub devices: &'static [u32],
}

/// The RX 7900 GRE's: Navi 31, PCI device 0x744C, which the RX 7900 XT, the XTX and the laptops' RX 7900M share (the PCI
/// ID list as Linux distributions ship it, pci.ids of 2026-02-12: "744c Navi 31 [Radeon RX 7900 XT/7900 XTX/7900 GRE/
/// 7900M]"; the RX 7900 GRE this set was measured on gives 0x744C). The RTX 3090's: GA102, PCI device 0x2204 (the same
/// list: "2204 GA102 [GeForce RTX 3090]"; the RTX 3090 this set was measured on did not record its own).
pub const FAMILIES: [Family; 2] = [Family { name: "RX 7900 GRE", vendor: 0x1002, devices: &[0x744C] }, Family { name: "RTX 3090", vendor: 0x10DE, devices: &[0x2204] }];

/// The family of a card, if it has a built-in set.
pub fn family_of(vendor: u32, device: u32) -> Option<&'static Family> {
    FAMILIES.iter().find(|f| f.vendor == vendor && f.devices.contains(&device))
}

/// FNV-1a, 64 bits, of `bytes`.
pub fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// The signature of a model's kernels: FNV-1a over its tensors' types and shapes (not their names), sorted, but the
/// tables of rows that stay in RAM. Files of one packing and shape share it, and so share a tune.
pub fn signature(g: &Gguf) -> String {
    let mut all: Vec<String> = g.tensors.iter().filter(|(name, _)| !matches!(name.as_str(), "token_embd.weight" | "per_layer_token_embd.weight")).map(|(_, t)| format!("{}:{:?}", t.typ, t.dims)).collect();
    all.sort();
    format!("{:016x}", fnv(all.join(",").as_bytes()))
}

/// The packings of a file's experts by layer (gate, up and down; store.rs's `kinds`), from its header: none where one of
/// them is not a K-quant or IQ4_XS.
pub fn kinds_of(g: &Gguf) -> Vec<[Kq; 3]> {
    let arch = g.strings.get("general.architecture").map_or("", String::as_str);
    let int = |key: &str| g.ints.get(&format!("{arch}.{key}")).copied().unwrap_or(0) as usize;
    let layers = int("block_count").saturating_sub(int("nextn_predict_layers"));
    let kind = |l: usize, part: &str| g.tensors.get(&format!("blk.{l}.ffn_{part}_exps.weight")).and_then(|t| Kq::of(t.typ));
    (0..layers).map(|l| Some([kind(l, "gate")?, kind(l, "up")?, kind(l, "down")?])).collect::<Option<Vec<_>>>().unwrap_or_default()
}

/// Why a tune does not cover the file of header `g` (its experts in `kinds`, `kinds_of`), if it does not: a tune is of
/// Qwen4-35B-A3B's files whose experts are in K-quants or IQ4_XS, the kernels it shapes. The others take the engine's own
/// shapes, and a load of them says nothing of a tune.
pub fn untunable(g: &Gguf, kinds: &[[Kq; 3]]) -> Option<&'static str> {
    if g.strings.get("general.architecture").map(String::as_str) != Some("qwen4exp") || g.tensors.get("token_embd.weight").map(|t| t.dims[0]) != Some(2048) {
        return Some("a tune is of Qwen4-35B-A3B's files; Flash-Next takes its maker's shapes");
    }
    kinds.is_empty().then_some("a tune is of the files whose experts are in K-quants or IQ4_XS (unsloth's); this file's experts take the engine's own shapes")
}

/// What a load takes: the shapes, where they came from, and the line it says where a tune could matter (`note`).
pub struct Chosen {
    pub set: Set,
    pub state: State,
    pub note: Option<String>,
    /// A line for the load's account where a tune's shapes or verdict are taken.
    pub said: Option<String>,
    /// A new tune taken by this load (`file::Entry::fresh`): the crash marker is written for it.
    pub fresh: Option<file::Entry>,
    /// The crash marker written for `fresh` (`for_load`): the load takes it away once it and its first run are done.
    pub marked: Option<file::Marked>,
    /// The tune file's entry of this card and model that the rule found, whatever it made of it (none where KEYHOLE_TUNED=0
    /// leaves the file out, or a tune does not cover the file): what `inspect` says of it, for the app.
    pub entry: Option<file::Entry>,
}

/// The switches that give a part of the shapes themselves, by the part each gives and what it is of.
pub const SWITCHES: [(file::Part, &str, &str); 5] = [
    (file::Part::Step, "KEYHOLE_STEP_SHAPES", "a step's and a short run's"),
    (file::Part::Read, "KEYHOLE_READ_SHAPES", "a read's"),
    (file::Part::Kq, "KEYHOLE_KQ_SHAPE", "the VRAM experts'"),
    (file::Part::Placed, "KEYHOLE_MMA_PLACED", "the placed kernels'"),
    (file::Part::Many, "KEYHOLE_KQ_MANY", "the experts by expert's"),
];

/// The tune file's entries, unless KEYHOLE_TUNED=0 leaves it out; and why there are none where it does not read.
fn entries_of(env: &dyn Fn(&str) -> Option<String>) -> (Vec<file::Entry>, Option<String>) {
    match env("KEYHOLE_TUNED").as_deref() {
        Some("0") => (vec![], None),
        _ => file::read().map_or_else(|e| (vec![], Some(format!("tune: {e}: the defaults run"))), |entries| (entries, None)),
    }
}

/// What a load of the model of header `g` (its experts in `kinds`) takes on `card`, of `limits` (see the module
/// documentation), from the tune file and the switches. `hash(part, entry)` is the source hash of a tune's entry as this
/// engine writes it (`sources::hash`): an entry whose kernels' sources changed since the tune is left out. A new tune's
/// crash marker is written (`Chosen::marked`). An error where a switch names no shapes, or shapes the card cannot run.
pub fn for_load(card: &Card, g: &Gguf, kinds: &[[Kq; 3]], limits: &wgpu::Limits, hash: &dyn Fn(file::Part, &str) -> Option<String>) -> Result<Chosen, String> {
    let env = |name: &str| std::env::var(name).ok();
    let (entries, unread) = entries_of(&env);
    let mut chosen = layered(card, &signature(g), kinds, limits, hash, &entries, &env, &file::stopped, untunable(g, kinds).is_none())?;
    chosen.note = unread.or(chosen.note);
    chosen.marked = chosen.fresh.as_ref().and_then(file::mark);
    Ok(chosen)
}

/// What `inspect` says of a tune: what a load of the file of header `g` would take on this PC's card, without opening it
/// (`card`), the state and the line included; an error where a switch names shapes it cannot take. None without a card.
pub fn inspected(g: &Gguf) -> Option<Result<Chosen, String>> {
    let (card, limits) = card()?;
    let (kinds, dims) = (kinds_of(g), sources::Dims::of(g));
    let env = |name: &str| std::env::var(name).ok();
    let (entries, unread) = entries_of(&env);
    let chosen = layered(&card, &signature(g), &kinds, &limits, &|part, entry| sources::hash(&dims, part, entry), &entries, &env, &file::stopped, untunable(g, &kinds).is_none());
    Some(chosen.map(|mut c| {
        c.note = unread.or(c.note);
        c
    }))
}

/// What a load takes and says (`for_load`, `inspected`), from the tune file's `entries`, the switches as `env` gives them,
/// `stopped` (`file::stopped`: how a new tune's first load ended, where it did not get through its first run), and
/// whether a tune covers the file (`untunable`): the one place that works the state and the line out.
#[allow(clippy::too_many_arguments)]
pub fn layered(card: &Card, model: &str, kinds: &[[Kq; 3]], limits: &wgpu::Limits, hash: &dyn Fn(file::Part, &str) -> Option<String>, entries: &[file::Entry], env: &dyn Fn(&str) -> Option<String>, stopped: &dyn Fn(&file::Entry) -> Option<String>, tunable: bool) -> Result<Chosen, String> {
    let subgroups = card.subgroups > 0;
    let defaults = Set::of_maker(card.vendor, kinds, limits, subgroups);
    // A verdict counts while the defaults are those it judged against (as built, where the card has none: three empty lists).
    let texts = defaults.texts();
    let judged_against = |e: &file::Entry| e.defaults == texts;
    let switched: Vec<(file::Part, &str, &str)> = SWITCHES.into_iter().filter(|s| env(s.1).is_some()).collect();
    let off = env("KEYHOLE_TUNED").is_some_and(|v| v == "0");
    let entry = (tunable && !off).then(|| file::find(entries, card, model)).flatten();
    // Without a tune that counts: a card of a family takes its built-in set, as a file a tune does not cover takes the
    // engine's own shapes, and nothing is said; any other card takes its maker's (or every kernel as built), told that a
    // tune may make it faster.
    let untuned = if tunable && family_of(card.vendor, card.device).is_none() { State::None } else { State::BuiltIn };
    let none = (untuned == State::None).then(|| format!("tune: this card ({}, driver {}) has no tuned kernel shapes for this model; keyhole-cli tune (a few minutes) may make it faster", card.name, card.driver));
    let mut fresh = None;
    let (mut set, state, note, said) = match entry {
        None => (defaults, untuned, none, None),
        Some(e) if e.driver != card.driver => {
            let note = format!("tune: the driver changed since this card was tuned ({} to {}): the defaults run; keyhole-cli tune --check (under a minute) checks it again", e.driver, card.driver);
            (defaults, State::Unverified, Some(note), None)
        }
        Some(e) if stopped(e).is_some() => {
            let how = stopped(e).unwrap_or_default();
            let note = format!("tune: the first load with this card's new tune ({}) {how}: the defaults run; keyhole-cli tune --check (under a minute) checks it again", e.date);
            (defaults, State::Unverified, Some(note), None)
        }
        // The defaults found best; where the engine's defaults changed since, as if there were no tune.
        Some(e) if e.state == State::Checked => match judged_against(e) {
            true => (defaults, State::Checked, None, Some(format!("tune: the defaults are best on this card, checked {} (KEYHOLE_TUNED=0: the file left out)", e.date))),
            false => (defaults, untuned, none, None),
        },
        Some(e) if !judged_against(e) => {
            let note = format!("tune: the engine's default kernel shapes changed since this card was tuned ({}): the defaults run; keyhole-cli tune --check (under a minute) checks the tune again", e.date);
            (defaults, State::Unverified, Some(note), None)
        }
        Some(e) => {
            let (over, left) = e.verified(hash);
            if over.is_empty() {
                // Nothing of the tune runs: as without one, a card of a family told nothing (`tune --check` says why).
                let note = format!("tune: every kernel of this card's tune ({}) changed since ({}): the defaults run; keyhole-cli tune (a few minutes) tunes them again", e.date, left.join(","));
                (defaults, untuned, none.as_ref().map(|_| note), None)
            } else {
                let tuned = defaults.merged(&over);
                match tuned.too_large(limits, subgroups) {
                    Some(why) => (defaults, State::Unverified, Some(format!("tune: this card's tune names shapes it cannot run now ({why}): the defaults run")), None),
                    None => {
                        let mut said = format!("tune: this card's own kernel shapes, tuned {} ({}; KEYHOLE_TUNED=0: the defaults)", e.date, e.gains());
                        if !left.is_empty() {
                            said += &format!("; left out, their kernels changed since: {}", left.join(","));
                        }
                        // A switch gives its part in the tune's place; the parts it does not give are the tune's.
                        let over_by: Vec<String> = switched.iter().filter(|s| over.has(s.0)).map(|s| format!("{} gives {} shapes in its place", s.1, s.2)).collect();
                        let taken = file::Part::ALL.into_iter().any(|p| over.has(p) && !switched.iter().any(|s| s.0 == p));
                        if !over_by.is_empty() {
                            said += &format!("; {}{}", over_by.join(", "), if taken { "" } else { ": none of the tune runs" });
                        }
                        fresh = (e.fresh && taken).then(|| e.clone());
                        (tuned, State::Tuned, None, Some(said))
                    }
                }
            }
        }
    };
    // The switches give their part themselves.
    if let Some(v) = env("KEYHOLE_STEP_SHAPES") {
        set.step = if v.is_empty() || v == "0" { Default::default() } else { v.parse().map_err(|e| format!("KEYHOLE_STEP_SHAPES: {e}"))? };
    }
    if let Some(v) = env("KEYHOLE_READ_SHAPES") {
        set.read = if v.is_empty() || v == "0" { None } else { Some(v.parse().map_err(|e| format!("KEYHOLE_READ_SHAPES: {e}"))?) };
    }
    if let Some(v) = env("KEYHOLE_KQ_SHAPE") {
        set.kq = v.parse().map_err(|e| format!("KEYHOLE_KQ_SHAPE: {e}"))?;
    }
    // KEYHOLE_MMA_PLACED gives every product its shape at the kernel (placed::shape_for), or with 0 turns the placed
    // kernels off: no entry of a set's then counts.
    if env("KEYHOLE_MMA_PLACED").is_some() {
        set.placed = Default::default();
    }
    if let Some(v) = env("KEYHOLE_KQ_MANY") {
        set.many = kquant_many::Asked::switch(&v).map_err(|e| format!("KEYHOLE_KQ_MANY: {e}"))?;
    }
    if !switched.is_empty() {
        if let Some(why) = set.too_large(limits, subgroups) {
            return Err(why);
        }
    }
    // Where the person chose every part (every switch), or left the file out, nothing is said of a tune missing.
    let chose = off || switched.len() == SWITCHES.len();
    Ok(Chosen { set, state, note: note.filter(|_| !chose), said, fresh, marked: None, entry: entry.cloned() })
}

static TWIN: std::sync::Mutex<Option<Set>> = std::sync::Mutex::new(None);

/// Asks the next load to make a second set's kernels too, its own set with `set`'s entries over it (`Set::merged`), so that
/// the two run in turn (qwen4/twin.rs, `Qwen4::use_shapes`): `engine tune`'s verdict.
pub fn twin(set: Set) {
    *TWIN.lock().unwrap_or_else(|e| e.into_inner()) = Some(set);
}

/// The entries of the second set a load is asked for (`twin`), taken: the load after it has one set again.
pub fn take_twin() -> Option<Set> {
    TWIN.lock().unwrap_or_else(|e| e.into_inner()).take()
}

#[cfg(test)]
mod tests {
    use super::*;
    use file::{Entry, Part, Verdict};

    fn card(device: u32, driver: &str) -> Card {
        Card { name: "a card".into(), vendor: 0x1002, device, driver: driver.into(), subgroups: 0 }
    }

    /// An entry judged against the maker's set of these tests' card and file (`a_load_takes_the_layers_in_order`).
    fn entry(card: &Card, state: State, entries: Vec<(Part, String, String)>, fresh: bool) -> Entry {
        let limits = wgpu::Limits { max_compute_invocations_per_workgroup: 1024, max_compute_workgroup_storage_size: 65536, ..Default::default() };
        let defaults = Set::of_maker(card.vendor, &[[Kq::Iq4xs, Kq::Iq4xs, Kq::Q4k]], &limits, false).texts();
        Entry { card: card.clone(), driver: card.driver.clone(), model: "m".into(), file: String::new(), state, entries, defaults, verdict: Verdict::default(), date: "2026-12-19".into(), engine: String::new(), fresh }
    }

    /// The layers a load takes its shapes from, and what it says of them.
    #[test]
    fn a_load_takes_the_layers_in_order() {
        let limits = wgpu::Limits { max_compute_invocations_per_workgroup: 1024, max_compute_workgroup_storage_size: 65536, ..Default::default() };
        let kinds = [[Kq::Iq4xs, Kq::Iq4xs, Kq::Q4k]];
        let hash = |part: Part, e: &str| Some(format!("{part:?}{e}"));
        let none = |_: &str| None;
        let not = |_: &Entry| None;
        let (gre, other) = (card(0x744C, "1.0"), card(0x7550, "1.0"));
        let take_of = |c: &Card, entries: &[Entry], env: &dyn Fn(&str) -> Option<String>, stopped: &dyn Fn(&Entry) -> Option<String>, tunable: bool| layered(c, "m", &kinds, &limits, &hash, entries, env, stopped, tunable).unwrap();
        let take = |c: &Card, entries: &[Entry], env: &dyn Fn(&str) -> Option<String>, stopped: &dyn Fn(&Entry) -> Option<String>| take_of(c, entries, env, stopped, true);
        let maker = Set::of_maker(0x1002, &kinds, &limits, false);
        // No tune: the family's built-in set says nothing; another card of the maker takes the maker's set and is told.
        let built = take(&gre, &[], &none, &not);
        assert_eq!((built.state, built.note.is_none(), built.set.texts()), (State::BuiltIn, true, maker.texts()));
        let told = take(&other, &[], &none, &not);
        assert!(told.state == State::None && told.note.as_deref().is_some_and(|n| n.contains("has no tuned kernel shapes")), "{:?}", told.note);
        // A tune of this card: its entries over the maker's set, those whose sources changed left out; a new one marked.
        let mine = entry(&other, State::Tuned, vec![(Part::Step, "q8:260x8192@2=2x2a2".into(), "Stepq8:260x8192@2=2x2a2".into()), (Part::Read, "q8@256=16x4x8".into(), "was".into())], true);
        let tuned = take(&other, std::slice::from_ref(&mine), &none, &not);
        assert_eq!((tuned.state, tuned.set.step.of("q8:260x8192", 2), tuned.set.read.as_ref().and_then(|r| r.of("q8", 256)).map(|s| s.threads), tuned.fresh.is_some()), (State::Tuned, Some("2x2a2"), Some(8), true));
        assert!(tuned.said.as_deref().is_some_and(|s| s.contains("left out") && s.contains("q8@256=16x4x8")), "{:?}", tuned.said);
        // A file a tune does not cover: the engine's own shapes, its tune left alone, and nothing said.
        let other_file = take_of(&other, std::slice::from_ref(&mine), &none, &not, false);
        assert_eq!((other_file.state, other_file.note.is_none(), other_file.said.is_none(), other_file.set.texts()), (State::BuiltIn, true, true, maker.texts()));
        // Its first load ended before its first run, or the driver changed, or the defaults it was judged against: the
        // defaults, and a line.
        let stopped = take(&other, std::slice::from_ref(&mine), &none, &|_: &Entry| Some("failed in its first run (why)".into()));
        let moved = take(&card(0x7550, "2.0"), std::slice::from_ref(&mine), &none, &not);
        let mut then = mine.clone();
        then.defaults = ["back=4".into(), String::new(), String::new(), String::new(), String::new()];
        let other_defaults = take(&other, &[then], &none, &not);
        assert!([&stopped, &moved, &other_defaults].iter().all(|c| c.state == State::Unverified && c.set.texts() == maker.texts() && c.note.is_some() && c.fresh.is_none() && c.said.is_none()));
        assert!(moved.note.as_deref().is_some_and(|n| n.contains("(1.0 to 2.0)")), "{:?}", moved.note);
        assert!(stopped.note.as_deref().is_some_and(|n| n.contains("(2026-12-19) failed in its first run (why): the defaults run")), "{:?}", stopped.note);
        assert!(other_defaults.note.as_deref().is_some_and(|n| n.contains("default kernel shapes changed")), "{:?}", other_defaults.note);
        // Every entry's kernels changed since: nothing of the tune runs, and the line says so.
        let mut gone = mine.clone();
        gone.entries.retain(|e| e.0 == Part::Read);
        let all_left = take(&other, std::slice::from_ref(&gone), &none, &not);
        assert!(all_left.state == State::None && all_left.fresh.is_none() && all_left.set.texts() == maker.texts() && all_left.note.as_deref().is_some_and(|n| n.contains("every kernel")), "{:?}", all_left.note);
        // On a card of a family: its built-in set, and nothing said.
        gone.card = gre.clone();
        let all_left_gre = take(&gre, &[gone], &none, &not);
        assert!(all_left_gre.state == State::BuiltIn && all_left_gre.note.is_none() && all_left_gre.said.is_none(), "{:?}", all_left_gre.note);
        // The defaults found best: no line of a missing tune; but where the defaults judged were others, as without a
        // tune: a line on a card of no family, nothing on a family's card (its built-in set).
        let checked = take(&other, &[entry(&other, State::Checked, vec![], false)], &none, &not);
        assert_eq!((checked.state, checked.note.is_none(), checked.set.texts()), (State::Checked, true, maker.texts()));
        let mut was = entry(&other, State::Checked, vec![], false);
        was.defaults = ["back=4".into(), String::new(), String::new(), String::new(), String::new()];
        let stale = take(&other, &[was.clone()], &none, &not);
        let mut on_gre = was.clone();
        on_gre.card = gre.clone();
        let stale_gre = take(&gre, &[on_gre], &none, &not);
        assert_eq!((stale.state, stale.note.is_some(), stale_gre.state, stale_gre.note.is_none()), (State::None, true, State::BuiltIn, true));
        was.defaults = maker.texts();
        assert_eq!(take(&other, &[was], &none, &not).state, State::Checked);
        // KEYHOLE_TUNED=0 leaves the file out, and says nothing.
        let off = take(&other, std::slice::from_ref(&mine), &|n: &str| (n == "KEYHOLE_TUNED").then(|| "0".to_string()), &not);
        assert_eq!((off.state, off.note.is_none(), off.set.texts()), (State::None, true, maker.texts()));
        // A switch gives its part; the load names it over the tune, and a new tune whose part it gives is not marked; one
        // that gives another part leaves the tune's to run, marked.
        let step = take(&other, std::slice::from_ref(&mine), &|n: &str| (n == "KEYHOLE_STEP_SHAPES").then(|| "0".to_string()), &not);
        assert!(step.set.step.is_empty() && step.set.texts()[1] == tuned.set.texts()[1] && step.fresh.is_none() && step.note.is_none());
        assert!(step.said.as_deref().is_some_and(|s| s.contains("KEYHOLE_STEP_SHAPES gives") && s.contains("none of the tune runs")), "{:?}", step.said);
        let kq = take(&other, std::slice::from_ref(&mine), &|n: &str| (n == "KEYHOLE_KQ_SHAPE").then(|| "0".to_string()), &not);
        assert!(kq.state == State::Tuned && kq.fresh.is_some() && kq.set.step.of("q8:260x8192", 2) == Some("2x2a2") && kq.said.is_some());
        // A switch alone, with no tune: the line of a missing tune still, for the parts it does not give.
        let one = take(&other, &[], &|n: &str| (n == "KEYHOLE_KQ_SHAPE").then(|| "0".to_string()), &not);
        assert!(one.state == State::None && one.note.is_some());
        assert!(layered(&other, "m", &kinds, &limits, &hash, &[], &|n: &str| (n == "KEYHOLE_READ_SHAPES").then(|| "q5k=nothing".to_string()), &not, true).is_err());
    }

    /// The placed kernels' and the experts by expert's parts: without a tune, a load takes the shapes the engine took
    /// before a tune could name them (the placed kernels' rule; AMD's experts by expert where gate and up are IQ4_XS, on an
    /// RX 7900 GRE's family and on any other AMD card alike, none on NVIDIA's); a tune's entries go over them; their
    /// switches give their parts.
    #[test]
    fn a_load_takes_the_placed_and_the_experts_by_expert_shapes() {
        let limits = wgpu::Limits { max_compute_invocations_per_workgroup: 1024, max_compute_workgroup_size_x: 1024, max_compute_workgroup_storage_size: 65536, ..Default::default() };
        let (iq4xs, q5) = ([[Kq::Iq4xs, Kq::Iq4xs, Kq::Q4k]], [[Kq::Q5k, Kq::Q5k, Kq::Q6k]]);
        let hash = |part: Part, e: &str| Some(format!("{part:?}{e}"));
        let (none, not) = (|_: &str| None, |_: &Entry| None);
        let amd = "gate=16x1x512/w8,down=16x1x512/w8";
        let (gre, other) = (card(0x744C, "1.0"), card(0x7550, "1.0"));
        for c in [&gre, &other] {
            let built = layered(c, "m", &iq4xs, &limits, &hash, &[], &none, &not, true).unwrap();
            assert_eq!((built.set.texts()[3].as_str(), built.set.texts()[4].as_str()), ("", amd));
            assert_eq!(layered(c, "m", &q5, &limits, &hash, &[], &none, &not, true).unwrap().set.texts()[4], "");
        }
        let nvidia = Card { vendor: 0x10DE, ..card(0x2204, "1.0") };
        assert_eq!(layered(&nvidia, "m", &iq4xs, &limits, &hash, &[], &none, &not, true).unwrap().set.texts()[3..], [String::new(), String::new()]);
        // A tune's entries of both parts over the defaults.
        let mine = Entry {
            entries: vec![(Part::Placed, "q8@8192:few=64x32x2x2".into(), "Placedq8@8192:few=64x32x2x2".into()), (Part::Many, "gate=16x1x256/w4".into(), "Manygate=16x1x256/w4".into())],
            ..entry(&other, State::Tuned, vec![], false)
        };
        let mut mine = mine;
        mine.defaults = Set::of_maker(other.vendor, &iq4xs, &limits, false).texts();
        let tuned = layered(&other, "m", &iq4xs, &limits, &hash, std::slice::from_ref(&mine), &none, &not, true).unwrap();
        assert_eq!((tuned.state, tuned.set.texts()[3].as_str(), tuned.set.texts()[4].as_str()), (State::Tuned, "q8@8192:few=64x32x2x2", "gate=16x1x256/w4,down=16x1x512/w8"));
        // KEYHOLE_MMA_PLACED gives the placed kernels' part (no entry of the tune's then), KEYHOLE_KQ_MANY the other.
        let placed_off = layered(&other, "m", &iq4xs, &limits, &hash, std::slice::from_ref(&mine), &|n: &str| (n == "KEYHOLE_MMA_PLACED").then(|| "0".to_string()), &not, true).unwrap();
        assert!(placed_off.set.placed.is_empty() && placed_off.set.texts()[4] == tuned.set.texts()[4] && placed_off.said.as_deref().is_some_and(|s| s.contains("KEYHOLE_MMA_PLACED gives")), "{:?}", placed_off.said);
        let many = |v: &str| layered(&other, "m", &iq4xs, &limits, &hash, &[], &|n: &str| (n == "KEYHOLE_KQ_MANY").then(|| v.to_string()), &not, true);
        assert_eq!((many("0").unwrap().set.texts()[4].as_str(), many("16x1x256/w4").unwrap().set.texts()[4].as_str()), ("", "gate=16x1x256/w4,down=16x1x256/w4"));
        assert!(many("16x1x500").is_err());
        // A card whose workgroups take fewer threads than AMD's shape: the experts by expert as before.
        let small = wgpu::Limits { max_compute_invocations_per_workgroup: 256, max_compute_workgroup_size_x: 256, ..limits.clone() };
        assert_eq!(layered(&other, "m", &iq4xs, &small, &hash, &[], &none, &not, true).unwrap().set.texts()[4], "");
    }
}
