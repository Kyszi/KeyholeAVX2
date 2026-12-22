//! The search for a card's fastest kernel shapes: which shape of each of a model's kernels to propose for this card,
//! against the shapes a load takes without one (the card family's set, or the kernels as built). It searches the
//! kernels of five switches, each in its own module:
//!
//! - `writes`: a written pass's kernels for runs of 1 to 8 positions and a draft step's (KEYHOLE_STEP_SHAPES,
//!   step_shapes.rs);
//! - `reads`: a read's fixed products and its experts by expert, for pieces of a prompt (KEYHOLE_READ_SHAPES,
//!   kquant_reads.rs), but not the experts by expert where kquant_many's kernels take them;
//! - `wide`: the VRAM experts' gate and up, and down (the experts' list of shapes, kquant_wide.rs);
//! - `placed`: a long piece's fixed products on AMD's matrix units (KEYHOLE_MMA_PLACED, mma/placed.rs);
//! - `many`: the experts by expert in kquant_many's kernels (KEYHOLE_KQ_MANY, kquant_many.rs).
//!
//! The last two have short lists, every shape of which stage 1 races on any card (`placed::SHAPES`, `many::SHAPES`):
//! no stage 2.
//!
//! How it decides, for each part apart (`search`):
//!
//! 1. Stage 1 and the profile: every kernel of the model as built, in its default shape and in the shape each known card
//!    family's set names for it, each checked for the bits of the kernel as built and timed in alternation on the GPU's
//!    clock. Each kernel's time at its default, weighted by how often a written pass or a read has it, is its share; the
//!    kernels that make SHARE of the part's time are the ones searched, the rest keep their defaults.
//! 2. Stage 2, where the card's family is unknown (`Asked::neighbours`): those kernels again with the wider lists of
//!    shapes each module has (the lists `kbench writes`, `kbench reads` and `kbench kqwide` try).
//! 3. A kernel leaves its default only on a clear win (`judge`): at least TAKEN of its default's time, in a first
//!    timing and again in a second one of the close calls beside the default, in alternation. Two searches on one PC
//!    and driver agreed on 19 of 40 kernels where a shape won by the least margin: most picks were near ties.
//! 4. Bits: every shape that may be proposed is checked again at every length a switch's entry covers and on an input
//!    of extreme values (`bench::extreme`); one with other bits anywhere is never proposed, and is named in
//!    `Found::not_bits`.
//!
//! The search only proposes: a bench's gains shrank five-fold in a session of real use on one card and turned into
//! losses on two others, so a set is kept only by a verdict in a session.

pub mod bench;
pub mod many;
pub mod model;
pub mod placed;
pub mod reads;
pub mod wide;
pub mod writes;

use crate::gpu::Gpu;
use crate::kquants::Kq;
use std::path::Path;
use std::time::Instant;

/// A set of shapes as the switches write them. `step`: KEYHOLE_STEP_SHAPES' list. `read`: KEYHOLE_READ_SHAPES'
/// list. `kq`: the VRAM experts' shapes as a list: `in=SHAPE` (gate and up of every packing), `in:KIND=SHAPE` (of one
/// packing), `out=SHAPE` and `out:KIND=SHAPE` (down), `fewer` (kquant_kernels' kernels with fewer threads a row), and
/// `in:KIND=built`, `out:KIND=built` for the kernel as built; KIND is kquant_reads::name_of's, SHAPE kquant_wide::Wide's.
/// `placed`: the placed kernels' shapes by kind of product (mma::placed::Asked; empty: the rule's). `many`: the experts
/// by expert's (kquant_many::Asked; empty: the kernels before them).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Texts {
    pub step: String,
    pub read: String,
    pub kq: String,
    pub placed: String,
    pub many: String,
}

/// A known card family's set.
#[derive(Clone, Debug)]
pub struct Known {
    pub name: String,
    pub texts: Texts,
}

/// What to search.
pub struct Asked<'a> {
    /// The model's first file (a split's other files are found beside it, as a load finds them).
    pub model: &'a Path,
    /// The drafting head's file: a draft step's kernels are searched too.
    pub head: Option<&'a Path>,
    /// What a load on this card takes without a tune: the baseline every kernel is judged against.
    pub defaults: Texts,
    /// Every known family's set: stage 1 tries each one's shape for each kernel.
    pub known: Vec<Known>,
    /// Stage 2: the card's family is unknown, so more shapes around the best are tried.
    pub neighbours: bool,
    /// Rounds of alternation each timing takes the median of.
    pub rounds: usize,
    /// The search's time at most: past half of it each kernel is timed in one round, and past it the kernels not raced
    /// keep their defaults (a slow card's search ends in time). None: no bound.
    pub budget: Option<std::time::Duration>,
}

/// Which switch a proposal is an entry of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Step,
    Read,
    Kq,
    Placed,
    Many,
}

/// A shape proposed for one kernel, in place of its default. A list that puts the proposals before the defaults' own
/// entries takes them: every switch takes the first entry that serves a kernel, so a proposal for some lengths leaves
/// the default for the others.
#[derive(Clone, Debug)]
pub struct Proposal {
    pub part: Part,
    /// One entry in its switch's syntax: "q8:260x8192@2+4=2x2a2", "q5k@2048=1x1x16g128/ahead/from41", "gate=8x4x4",
    /// "in:iq4xs=32x4/gather", or KERNEL=built where the default has a shape and the kernel as built is faster.
    pub entry: String,
    /// The kernel's time at its default, us, as weighted: a written pass's (step and experts' shapes) or a read
    /// position's (read shapes).
    pub default_us: f64,
    /// And at the proposed shape.
    pub us: f64,
    /// Its share of its part's GPU time at the defaults, of every kernel profiled.
    pub share: f64,
}

/// What a search found.
#[derive(Debug, Default)]
pub struct Found {
    pub proposals: Vec<Proposal>,
    /// What it printed, a line for each kernel searched and a few of its own, for a record.
    pub lines: Vec<String>,
    /// Kernels compiled.
    pub kernels: usize,
    /// Shapes that gave other bits than the kernel as built, never proposed: "KERNEL=SHAPE", where the default's own
    /// with " (the default)" behind it.
    pub not_bits: Vec<String>,
    pub seconds: f64,
}

/// A shape is taken where it takes at most this much of its default's time, in both timings.
pub const TAKEN: f64 = 0.97;

/// The ways within this much above TAKEN are close calls, timed again.
const CLOSE: f64 = 0.03;

/// The close calls timed again, the fastest first.
const AGAIN: usize = 4;

/// The share of a part's time whose kernels are searched.
pub const SHARE: f64 = 0.9;

/// How a module searches.
pub struct Plan<'a> {
    pub rounds: usize,
    /// The baseline's text of this part.
    pub defaults: &'a str,
    /// The known families' texts of this part.
    pub known: Vec<&'a str>,
    /// Stage 2's lists of shapes, beside the default's, the known families' and as built.
    pub wide: bool,
    /// The kernels to race, by name and length (0 for those of no length); None: all.
    pub only: Option<Vec<(String, usize)>>,
    /// Every way's time in a kernel's line, not only the fastest four's.
    pub every: bool,
    /// Shapes given by hand, raced alone with the kernels as built (`kbench reads` and `kqwide`).
    pub given: Vec<String>,
    /// A line said.
    pub say: &'a mut dyn FnMut(String),
    /// A kernel raced.
    pub done: &'a mut dyn FnMut(),
    /// Past this the kernels not yet raced are not raced (`Asked::budget`).
    pub until: Option<Instant>,
}

/// A kernel was left out of a search because its time ran out (`Plan::wanted`).
static CUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Plan<'_> {
    /// Whether the kernel `kernel` at `length` is raced: one of `only`'s, and the search's time not run out.
    pub fn wanted(&self, kernel: &str, length: usize) -> bool {
        let named = self.only.as_ref().is_none_or(|only| only.iter().any(|o| o.0 == kernel && o.1 == length));
        let late = self.until.is_some_and(|until| Instant::now() >= until);
        if named && late {
            CUT.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        named && !late
    }

    /// The shapes to race for a kernel beside as built: its default's, then the known families', then `more` (stage 2's,
    /// where `wide`), each once and none empty (as built).
    pub fn ways(&self, default: &str, known: impl Fn(&str) -> String, more: impl FnOnce() -> Vec<String>) -> Vec<String> {
        let mut all: Vec<String> = vec![default.to_string()];
        all.extend(self.known.iter().map(|text| known(text)));
        if self.wide {
            all.extend(more());
        }
        let mut seen: Vec<String> = vec![];
        all.retain(|s| !s.is_empty() && !seen.contains(s) && {
            seen.push(s.clone());
            true
        });
        all
    }
}

/// One kernel raced: its name in its switch, its length (a run's, of a written pass's kernels; 0 for the others), the
/// ways timed (`shapes`, "" as built first), each one's time as weighted, whether its bits are those of the kernel as
/// built in every check made, whether it is a clear win over the default (`judge`); the default's place among them, and
/// how often the part has the kernel (its time times `weight` is its share of the part's time).
#[derive(Clone, Debug)]
pub struct Unit {
    pub kernel: String,
    pub length: usize,
    pub shapes: Vec<String>,
    pub us: Vec<f64>,
    pub right: Vec<bool>,
    pub sure: Vec<bool>,
    pub default: usize,
    pub weight: f64,
}

impl Unit {
    /// Its share of its part's time at the defaults, us.
    pub fn share(&self) -> f64 {
        self.weight * self.us[self.default]
    }

    /// A way's time, if it was raced.
    pub fn us_of(&self, shape: &str) -> Option<f64> {
        self.shapes.iter().position(|s| s == shape).map(|w| self.us[w])
    }
}

/// What a module's search found.
#[derive(Default)]
pub struct Searched {
    pub units: Vec<Unit>,
    pub proposals: Vec<Proposal>,
    pub kernels: usize,
    pub not_bits: Vec<String>,
    /// Its own lines for its end.
    pub notes: Vec<String>,
}

/// Judges one kernel's ways (way 0 as built), whose times `us` came from one timing in alternation and whose bits
/// `right` from a first check: the ways within CLOSE above TAKEN of the default's time, the fastest AGAIN of them, are
/// timed again beside the default (`again`, in alternation), each then at the mean of its two times. A way is a clear
/// win (`sure`, returned) where it took at most TAKEN of the default's time in both timings. Then `bits` checks the clear
/// wins again (or with `every`, every way with the right bits) at every length and on extreme inputs: a way that fails
/// is no longer right. Returns also whether the default itself passes that check.
pub fn judge(us: &mut [f64], right: &mut [bool], default: usize, every: bool, again: &mut dyn FnMut(&[usize]) -> Vec<f64>, bits: &mut dyn FnMut(usize) -> bool) -> (Vec<bool>, bool) {
    let n = us.len();
    let first = us.to_vec();
    let mut order: Vec<usize> = (0..n).filter(|&w| w != default && right[w]).collect();
    order.sort_by(|&a, &b| us[a].total_cmp(&us[b]));
    let close: Vec<usize> = order.into_iter().filter(|&w| us[w] <= (TAKEN + CLOSE) * us[default]).take(AGAIN).collect();
    let mut sure = vec![false; n];
    if !close.is_empty() {
        let set: Vec<usize> = std::iter::once(default).chain(close.iter().copied()).collect();
        let t = again(&set);
        set.iter().zip(&t).for_each(|(&w, t)| us[w] = (first[w] + t) / 2.0);
        for (i, &w) in set.iter().enumerate().skip(1) {
            sure[w] = first[w] <= TAKEN * first[default] && t[i] <= TAKEN * t[0];
        }
    }
    let checked: Vec<usize> = (1..n).filter(|&w| w != default && if every { right[w] } else { sure[w] }).collect();
    for w in checked {
        if !bits(w) {
            (right[w], sure[w]) = (false, false);
        }
    }
    let default_right = default == 0 || !right[default] || bits(default);
    (sure, default_right && right[default])
}

/// The ways' line of a kernel: its time at the default and as built, and the fastest four (or every one) with the right
/// bits, clear wins marked with a star; and the shapes with other bits.
pub fn line(what: &str, length: Option<usize>, unit: &Unit, every: bool) -> String {
    let mut order: Vec<usize> = (1..unit.shapes.len()).filter(|&w| unit.right[w]).collect();
    order.sort_by(|&a, &b| unit.us[a].total_cmp(&unit.us[b]));
    let shown: Vec<String> = order.iter().take(if every { usize::MAX } else { 4 }).map(|&w| format!("{}{} {:.1}", unit.shapes[w], if unit.sure[w] { "*" } else { "" }, unit.us[w])).collect();
    let wrong: Vec<&str> = (1..unit.shapes.len()).filter(|&w| !unit.right[w]).map(|w| unit.shapes[w].as_str()).collect();
    let wrong: Vec<String> = wrong.iter().map(|s| if every { format!("{s} {:.1}", unit.us[unit.shapes.iter().position(|o| o == s).unwrap_or(0)]) } else { s.to_string() }).collect();
    let at = match length {
        Some(n) => format!(" {n} position{}", if n == 1 { " " } else { "s" }),
        None => String::new(),
    };
    let default = if unit.default == 0 { String::new() } else { format!(" ({} the default {:.1})", unit.shapes[unit.default], unit.us[unit.default]) };
    let mut said = vec![format!("{:>7.1} as built{default}", unit.us[0])];
    said.extend((!shown.is_empty()).then(|| shown.join(", ")));
    said.extend((!wrong.is_empty()).then(|| format!("NOT THE BITS: {}", wrong.join(" "))));
    format!("  {what:<22}{at}: {}", said.join("; "))
}

/// The kernels of `units` that make SHARE of their time at the defaults, the largest share first: (name, length).
pub fn profiled(units: &[Unit]) -> Vec<(String, usize)> {
    let mut by: Vec<(String, usize, f64)> = vec![];
    for u in units {
        match by.iter_mut().find(|b| b.0 == u.kernel && b.1 == u.length) {
            Some(b) => b.2 += u.share(),
            None => by.push((u.kernel.clone(), u.length, u.share())),
        }
    }
    by.sort_by(|a, b| b.2.total_cmp(&a.2));
    let all: f64 = by.iter().map(|b| b.2).sum();
    let mut taken = 0.0;
    let mut chosen = vec![];
    for (kernel, length, share) in by {
        if taken >= SHARE * all {
            break;
        }
        taken += share;
        chosen.push((kernel, length));
    }
    chosen
}

/// The shape a set of step shapes (KEYHOLE_STEP_SHAPES' list) names for `kernel` at runs of `length` (of
/// step_shapes::LENGTHS), as step_shapes' `Shapes` finds it: an entry of the kernel's own name, else of the name that
/// stands for any like it; the first that serves the length. "" where it names none or names the kernel as built.
pub fn step_shape(set: &str, kernel: &str, length: usize) -> String {
    let find = |name: &str| {
        set.split(',').filter_map(|e| e.split_once('=')).find_map(|(what, shape)| {
            let (k, lengths) = what.split_once('@').map_or((what, None), |(k, l)| (k, Some(l)));
            (k == name && lengths.is_none_or(|l| l.split('+').any(|n| n.parse() == Ok(length)))).then_some(shape)
        })
    };
    let (kind, of) = kernel.split_once(':').unwrap_or((kernel, ""));
    let generic = match kind {
        "q4k" | "q5k" | "q6k" | "iq4xs" => Some(format!("kq:{of}")),
        "scores" | "class" => Some(kind.to_string()),
        _ if kind.starts_with("up-") => Some(format!("up:{of}")),
        _ => None,
    };
    find(kernel).or_else(|| generic.and_then(|g| find(&g))).filter(|s| *s != "built").unwrap_or("").to_string()
}

/// The shape a set of read shapes (KEYHOLE_READ_SHAPES' list) names for `kind` (q4k, q5k, q6k, iq4xs, q8, gate or down)
/// with rows of `cols`, as kquant_reads' `Asked::of` finds it: of those rows, else of every row; "" where it names none
/// or names the kernel as built.
pub fn read_shape(set: &str, kind: &str, cols: usize) -> String {
    let entries = || set.split(',').filter_map(|e| e.split_once('=')).filter(|(what, _)| *what != "built");
    let find = |at: Option<usize>| entries().find(|(what, _)| what.split_once('@').map_or((*what, None), |(k, c)| (k, c.parse().ok())) == (kind, at)).map(|e| e.1);
    find(Some(cols)).or_else(|| find(None)).filter(|s| *s != "built").unwrap_or("").to_string()
}

/// From how many positions on a set of read shapes has a piece's experts by expert as built (`built=N`).
pub fn read_built(set: &str) -> Option<usize> {
    set.split(',').find_map(|e| e.strip_prefix("built=")).and_then(|n| n.parse().ok())
}

/// The VRAM experts' kernel a list of their shapes (`Texts::kq`) names for gate and up (`part` "in") or down ("out") in
/// the packing `kind`: an entry of that packing's own, else of every packing's, else `fewer` where the list has it,
/// else "" (as built).
pub fn kq_shape(set: &str, part: &str, kind: &str) -> String {
    let find = |name: &str| set.split(',').filter_map(|e| e.split_once('=')).find(|e| e.0 == name).map(|e| e.1.to_string());
    match find(&format!("{part}:{kind}")).or_else(|| find(part)) {
        Some(s) if s == "built" => String::new(),
        Some(s) => s,
        None if set.split(',').any(|e| e == "fewer") => "fewer".into(),
        None => String::new(),
    }
}

/// The sets a card of `vendor` takes without a tune, for a model whose layers' experts are in `kinds` ([layer]: gate,
/// up, down): step_shapes', kquant_reads', kquant_wide::shape's and kquant_many's, as their lists (the placed kernels'
/// rule names none).
pub fn vendor_texts(vendor: u32, kinds: &[[Kq; 3]]) -> Texts {
    let kq = crate::kquant_wide::of_card(vendor);
    Texts { step: crate::step_shapes::of_vendor(vendor).to_string(), read: crate::kquant_reads::of_vendor(vendor, kinds).unwrap_or_default(), kq: kq.to_string(), placed: String::new(), many: crate::kquant_many::of_card(vendor, kinds).to_string() }
}

/// The packings of the experts of every layer of the model at `path` (gate, up, down), as `vendor_texts` takes them.
pub fn expert_kinds(path: &Path) -> Result<Vec<[Kq; 3]>, String> {
    Ok(model::Model::open(path)?.kinds())
}

/// Searches the shapes of the model's kernels on this card (module documentation): stage 1 and the profile of every
/// kernel of the three parts, then stage 2 of those that make SHARE of a part's time where `neighbours` asks for it.
/// `progress(done, total)` after each kernel searched at a length; the total grows once, where the profile has chosen
/// the kernels stage 2 searches.
pub fn search(gpu: &Gpu, asked: &Asked, progress: &mut dyn FnMut(usize, usize)) -> Result<Found, String> {
    let began = Instant::now();
    CUT.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut model = model::Model::open(asked.model)?;
    let head = asked.head.map(|p| crate::gguf::read(p).map_err(|e| format!("{}: {e}", p.display()))).transpose()?;
    // The products a load gives the card's matrix units, for the placed kernels' shapes.
    let runs = crate::qwen4::shape::runs(asked.model).map_err(|e| format!("{}: {e}", asked.model.display()))?;
    let mut found = Found::default();
    let mut lines: Vec<String> = vec![format!("{}: the kernels' shapes searched against the defaults; {}", gpu.name, model.summary())];
    let parts = [Part::Step, Part::Read, Part::Kq, Part::Placed, Part::Many];
    // Where kquant_many's kernels take the experts by expert, the read's shapes of them do not run: not raced.
    let many_units = many::units(&asked.defaults.many);
    let reads_only: Option<Vec<(String, usize)>> = (!many_units.is_empty()).then(|| reads::units(&model).into_iter().filter(|u| u.0 != "gate" && u.0 != "down").collect());
    let reads_units = reads_only.clone().unwrap_or_else(|| reads::units(&model)).len();
    let mut count = Count { done: 0, total: writes::units(&model, head.as_ref()).len() + reads_units + wide::units(&model).len() + placed::units(&runs).len() + many_units.len(), progress, began };
    // Stage 1 of every kernel: the profile.
    let mut first: Vec<Searched> = vec![];
    for part in parts {
        lines.push(format!("{part:?}: stage 1, the defaults and the known families' shapes{}", if matches!(part, Part::Placed | Part::Many) { ", and every shape of its list" } else { "" }));
        let only = if part == Part::Read { reads_only.clone() } else { None };
        first.push(run(gpu, part, &mut model, head.as_ref(), &runs, asked, only, false, &mut lines, &mut count));
    }
    let totals: Vec<f64> = first.iter().map(|s| s.units.iter().map(|u| u.share()).sum()).collect();
    // A kernel with one shape for every length is searched at every length, where it is at any. The placed kernels' and
    // the experts by expert's lists were raced whole: no stage 2 of theirs.
    let staged = |part: Part| !matches!(part, Part::Placed | Part::Many);
    let chosen: Vec<Vec<(String, usize)>> = first.iter().zip(parts).map(|(s, part)| if part == Part::Step { writes::every_length(profiled(&s.units)) } else { profiled(&s.units) }).collect();
    for (part, (s, c)) in parts.iter().zip(first.iter().zip(&chosen)).filter(|(part, _)| staged(**part)) {
        let named = c.iter().map(|(k, l)| if *l == 0 { k.clone() } else { format!("{k}@{l}") }).collect::<Vec<_>>().join(" ");
        lines.push(format!("{part:?}: {} of {} kernels make {:.0}% of the time at the defaults: {named}", c.len(), s.units.len(), 100.0 * SHARE));
    }
    let mut finals: Vec<Searched> = first;
    if asked.neighbours {
        count.total = count.done + chosen.iter().zip(parts).filter(|(_, part)| staged(*part)).map(|(c, _)| c.len()).sum::<usize>();
        for (i, (part, c)) in parts.into_iter().zip(&chosen).enumerate().filter(|(_, (part, _))| staged(*part)) {
            lines.push(format!("{part:?}: stage 2, the wider lists of shapes"));
            let second = run(gpu, part, &mut model, head.as_ref(), &runs, asked, Some(c.clone()), true, &mut lines, &mut count);
            let s = std::mem::replace(&mut finals[i], second);
            found.kernels += s.kernels;
            found.not_bits.extend(s.not_bits);
        }
    }
    for (i, (part, s)) in parts.into_iter().zip(finals).enumerate() {
        lines.extend(s.notes);
        found.kernels += s.kernels;
        found.not_bits.extend(s.not_bits);
        let only = staged(part).then_some(chosen[i].as_slice());
        let mut proposals = match part {
            Part::Step => writes::settle(&s.units, only).0,
            Part::Read => reads::settle(&s.units, only),
            Part::Kq => wide::settle(&s.units, only),
            Part::Placed => placed::settle(&s.units, None),
            Part::Many => many::settle(&s.units, None),
        };
        // Shares of the part's time at the defaults of every kernel, from stage 1.
        proposals.iter_mut().for_each(|p| p.share = if totals[i] > 0.0 { p.default_us / totals[i] } else { 0.0 });
        found.proposals.extend(proposals);
    }
    for p in &found.proposals {
        lines.push(format!("proposed: {} ({:.1} for {:.1} us, {:.1}% of its part's time)", p.entry, p.us, p.default_us, 100.0 * p.share));
    }
    found.not_bits.sort();
    found.not_bits.dedup();
    if let Some(budget) = asked.budget.filter(|_| CUT.swap(false, std::sync::atomic::Ordering::Relaxed)) {
        lines.push(format!("the search's time, {:.0} s, ran out after {} kernels raced: those not raced keep their defaults", budget.as_secs_f64(), count.done));
    }
    found.lines = lines;
    found.seconds = began.elapsed().as_secs_f64();
    Ok(found)
}

/// The kernels searched, of how many, and whom to tell; when the search began.
struct Count<'c> {
    done: usize,
    total: usize,
    progress: &'c mut dyn FnMut(usize, usize),
    began: Instant,
}

/// One part's search, of the kernels of `only` (None: all of them), with stage 2's lists where `wide`; `runs` the products
/// a load gives the card's matrix units (the placed kernels').
#[allow(clippy::too_many_arguments)]
fn run(gpu: &Gpu, part: Part, model: &mut model::Model, head: Option<&crate::gguf::Gguf>, runs: &[crate::qwen4::shape::Run], asked: &Asked, only: Option<Vec<(String, usize)>>, wide: bool, lines: &mut Vec<String>, count: &mut Count) -> Searched {
    let of = |t: &Texts| match part {
        Part::Step => t.step.clone(),
        Part::Read => t.read.clone(),
        Part::Kq => t.kq.clone(),
        Part::Placed => t.placed.clone(),
        Part::Many => t.many.clone(),
    };
    let (defaults, known) = (of(&asked.defaults), asked.known.iter().map(|k| of(&k.texts)).collect::<Vec<_>>());
    // Past half of the search's time, a round each timing; past all of it, no more kernels raced.
    let (until, rounds) = match (asked.budget, count.began) {
        (Some(budget), began) => (Some(began + budget), if began.elapsed() > budget / 2 { 1 } else { asked.rounds }),
        (None, _) => (None, asked.rounds),
    };
    let mut say = |l: String| lines.push(l);
    let mut done = || {
        count.done += 1;
        (count.progress)(count.done, count.total.max(count.done));
    };
    let plan = Plan { rounds, defaults: &defaults, known: known.iter().map(|k| k.as_str()).collect(), wide, only, every: false, given: vec![], say: &mut say, done: &mut done, until };
    match part {
        Part::Step => writes::search(gpu, model, head, plan),
        Part::Read => reads::search(gpu, model, plan),
        Part::Kq => wide::search(gpu, model, plan),
        Part::Placed => placed::search(gpu, runs, plan),
        Part::Many => many::search(gpu, model, plan),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_is_read_as_its_switch_reads_it() {
        let step = "q8:260x8192@1+2=1x1a4,q8:260x8192@4=built,kq:12288x2048=32x2,q6k:12288x2048@4=32x2t4/local,up:8192x256=8x1,scores=4,back=4";
        for (kernel, length, want) in [
            ("q8:260x8192", 2, "1x1a4"), ("q8:260x8192", 4, ""), ("q8:260x8192", 8, ""), ("q6k:12288x2048", 4, "32x2t4/local"), ("q6k:12288x2048", 1, "32x2"),
            ("q5k:12288x2048", 4, "32x2"), ("up-q6k:8192x256", 6, "8x1"), ("scores:16x2", 1, "4"), ("back", 8, "4"), ("class:16x2", 1, ""),
        ] {
            assert_eq!(step_shape(step, kernel, length), want, "{kernel} at {length}");
        }
        let read = "q5k@2048=1x1x16g128/ahead/from41,q6k=2x2x8,q8@512=built,gate=8x4x4,built=2048";
        assert_eq!((read_shape(read, "q5k", 2048).as_str(), read_shape(read, "q6k", 256).as_str(), read_shape(read, "q8", 512).as_str(), read_shape(read, "down", 512).as_str()), ("1x1x16g128/ahead/from41", "2x2x8", "", ""));
        assert_eq!((read_shape(read, "gate", 2048).as_str(), read_built(read)), ("8x4x4", Some(2048)));
        let kq = "in:iq4xs=32x1g32,in:q5k=built,in=32x4/gather,out=16x2";
        assert_eq!([kq_shape(kq, "in", "iq4xs"), kq_shape(kq, "in", "q5k"), kq_shape(kq, "in", "q4k"), kq_shape(kq, "out", "q6k"), kq_shape("fewer", "out", "q4k"), kq_shape("", "in", "q4k")], ["32x1g32", "", "32x4/gather", "16x2", "fewer", ""]);
    }

    #[test]
    fn the_vendors_lists_are_kquant_wides_defaults() {
        if std::env::var_os("KEYHOLE_KQ_SHAPE").is_some() {
            return;
        }
        for vendor in [0x1002, 0x10DE, 0x8086] {
            let texts = vendor_texts(vendor, &[]);
            for kq in [Kq::Q4k, Kq::Q5k, Kq::Q6k, Kq::Iq4xs] {
                for (part, down) in [("in", false), ("out", true)] {
                    let own: crate::kquant_wide::Asked = crate::kquant_wide::of_card(vendor).parse().expect("a card's own");
                    let want = own.of(kq, down).map_or(String::new(), |w| w.to_string());
                    assert_eq!(kq_shape(&texts.kq, part, crate::kquant_reads::name_of(kq)), want, "{vendor:x} {part} {kq:?}");
                }
            }
        }
    }

    #[test]
    fn the_profile_takes_the_largest_shares() {
        let unit = |kernel: &str, us: f64| Unit { kernel: kernel.into(), length: 1, shapes: vec![String::new()], us: vec![us], right: vec![true], sure: vec![false], default: 0, weight: 1.0 };
        let units = [unit("a", 50.0), unit("b", 30.0), unit("c", 15.0), unit("d", 5.0)];
        assert_eq!(profiled(&units).iter().map(|c| c.0.as_str()).collect::<Vec<_>>(), ["a", "b", "c"]);
    }
}
