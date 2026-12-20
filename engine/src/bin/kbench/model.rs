//! The model the step commands build: the file's shapes, random numbers in them (`filled`), and
//! the GPU's side of the model as qwen4.rs's `open` makes it (`build`): its buffers, and the jobs
//! a step dispatches (`dispatch`).

use crate::gpu2;
use crate::rewrites;
use ash::vk;
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::{kernels, qwen4_kernels as k};
use std::time::Instant;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

// Flash-Next's shapes (docs/qwen4exp.md section 3), for the commands that build no model; the
// step commands build theirs in `shape()`'s.
pub const D: usize = 2560;
const INJECT: usize = 4;
const DK: usize = 128;
pub const HEADS: usize = 24;
pub const KV: usize = 2;
pub const DIM: usize = 256;
pub const VOCAB: usize = 248_320;
const PLE_LAYER: usize = 1;
pub const BLOCKS: usize = 512; // the indexer keeps 2,048 positions, 512 blocks of 4
const EPS: f64 = 1e-6;
const NONE: u32 = u32::MAX;

/// The shapes the step commands build a model in: Flash-Next's (docs/qwen4exp.md section 3), or
/// with KBENCH_MODEL=35b Qwen4-35B-A3B's (docs/qwen4-35b.md section 2) as its file with the
/// experts in IQ4_NL has them, every other matrix in Q8_0 (results/qwen4-35b.md), and with
/// KBENCH_MODEL=35b-q8 as its 8-bit file has them, the experts in Q8_0 too.
pub struct Shape {
    pub name: &'static str,
    pub d: usize,
    pub low: usize,
    pub keys: usize,
    pub values: usize,
    pub heads: usize,
    pub experts: usize,
    pub used: usize,
    pub ff: usize,
    pub layers: usize,
    /// The mixers' hc_ffn products, the output mixer's and the n-gram layer's in Q8_0 (Flash-Next's file: IQ4_NL).
    pub q8_mixers: bool,
    /// The routed experts in Q8_0 (else IQ4_NL).
    pub q8_experts: bool,
    /// Of a token's picks, how many the VRAM experts compute (KBENCH_VRAM sets it).
    pub in_vram: usize,
}

impl Shape {
    pub fn dd(&self) -> usize {
        4 * self.d // the four streams
    }
    pub fn expert_bytes(&self) -> usize {
        match self.q8_experts {
            true => 3 * q8_bytes(self.ff, self.d),
            false => 3 * iq4_bytes(self.ff, self.d),
        }
    }
}

pub fn shape() -> &'static Shape {
    static SHAPE: std::sync::OnceLock<Shape> = std::sync::OnceLock::new();
    SHAPE.get_or_init(|| {
        let flash = Shape { name: "Flash-Next", d: 2560, low: 320, keys: 16, values: 48, heads: 24, experts: 512, used: 10, ff: 640, layers: 48, q8_mixers: false, q8_experts: false, in_vram: 6 };
        let small = Shape { name: "Qwen4-35B-A3B, experts in IQ4_NL", d: 2048, low: 256, keys: 16, values: 32, heads: 16, experts: 256, used: 8, ff: 512, layers: 40, q8_mixers: true, q8_experts: false, in_vram: 7 };
        let mut s = match std::env::var("KBENCH_MODEL").as_deref() {
            Ok("35b") => small,
            Ok("35b-q8") => Shape { name: "Qwen4-35B-A3B, experts in Q8_0", q8_experts: true, in_vram: 6, ..small },
            Ok(other) if !other.is_empty() => panic!("KBENCH_MODEL is 35b or 35b-q8, not {other}"),
            _ => flash,
        };
        if let Some(n) = std::env::var("KBENCH_VRAM").ok().and_then(|v| v.parse().ok()) {
            s.in_vram = n;
        }
        s
    })
}

pub fn q8_bytes(rows: usize, cols: usize) -> usize {
    rows * cols / 32 * 34
}
pub fn iq4_bytes(rows: usize, cols: usize) -> usize {
    rows * cols / 32 * 18
}

/// A fixed sequence of pseudo-random words (xorshift).
pub use keyhole_engine::search::bench::Rng;

/// What a buffer of weights or state is filled with: numbers whose results stay finite.
#[derive(Clone, Copy)]
pub enum Fill {
    /// Quantized blocks: every 16-bit half an fp16 of 2^-7 to 2^-6 (the scales, wherever they
    /// are), its low byte random (the codes).
    Quant,
    /// bf16 weights of ±2^-7 to 2^-6.
    Bf16,
    /// f32 numbers from lo to hi.
    Floats(f32, f32),
}

pub fn filled(gpu: &Gpu, len: usize, fill: Fill, seed: u64) -> Buffer {
    let mut r = Rng::new(seed);
    let mut data = vec![0u8; len.div_ceil(8) * 8];
    for c in data.chunks_exact_mut(8) {
        let v = r.next();
        match fill {
            Fill::Quant | Fill::Bf16 => {
                for i in 0..4 {
                    let bits = (v >> (16 * i)) as u16;
                    let half = match fill {
                        Fill::Quant => 0x2000 | (bits & 0x3ff),
                        _ => (bits & 0x8000) | 0x3c00 | (bits & 0x7f),
                    };
                    c[2 * i..2 * i + 2].copy_from_slice(&half.to_le_bytes());
                }
            }
            Fill::Floats(lo, hi) => {
                let a = lo + (hi - lo) * ((v >> 40) as f32 / (1u64 << 24) as f32);
                let b = lo + (hi - lo) * (((v >> 8) & 0xff_ffff) as f32 / (1u64 << 24) as f32);
                c[..4].copy_from_slice(&a.to_le_bytes());
                c[4..].copy_from_slice(&b.to_le_bytes());
            }
        }
    }
    data.truncate(len);
    gpu.weights(&data)
}

/// cos and sin of position × each rotary frequency, as qwen4.rs's rope_table.
fn rope_table(base: f64, rot: usize, ctx: usize) -> Vec<f32> {
    let inv: Vec<f32> = (0..rot / 2).map(|i| 1.0 / (base as f32).powf((2 * i) as f32 / rot as f32)).collect();
    let mut table = Vec::with_capacity(ctx * rot);
    for pos in 0..ctx {
        table.extend(inv.iter().map(|f| (pos as f32 * f).cos()));
        table.extend(inv.iter().map(|f| (pos as f32 * f).sin()));
    }
    table
}

/// A fetch (KBENCH_FETCH): reads its bound range of a buffer, 8 vec4s a thread asked for at once, so
/// that the card's caches hold them for the kernel that reads them next; writes nothing a kernel
/// reads (its sink only where the words read xor to a value they do not come to).
const FETCH: &str = "
@group(0) @binding(0) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> sink: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let total = arrayLength(&w);
    var acc = vec4<u32>(0u);
    var at = group.x * 2048u + lane;
    loop {
        if (at >= total) {
            break;
        }
        let v0 = w[min(at, total - 1u)];
        let v1 = w[min(at + 256u, total - 1u)];
        let v2 = w[min(at + 512u, total - 1u)];
        let v3 = w[min(at + 768u, total - 1u)];
        let v4 = w[min(at + 1024u, total - 1u)];
        let v5 = w[min(at + 1280u, total - 1u)];
        let v6 = w[min(at + 1536u, total - 1u)];
        let v7 = w[min(at + 1792u, total - 1u)];
        acc ^= ((v0 ^ v1) ^ (v2 ^ v3)) ^ ((v4 ^ v5) ^ (v6 ^ v7));
        at += groups.x * 2048u;
    }
    if (acc.x == 0x2545f491u && acc.y == lane && acc.z == 0x9e3779b9u) {
        sink[0] = acc.w;
    }
}
";

/// KBENCH_FETCH=PLACE:MB,...: the places a fetch goes in a layer (prep, idx, ipre, sel, sco, cls: the
/// attention layers' kernels it runs beside; conv, delta: the linear layers'; wb: the write-back after
/// the token mixer; rt: the router) and how many MiB of the weights to come it reads there.
/// As the engine has them unless KEYHOLE_FETCH=0 (qwen4.rs `fetches`): the router's weights beside the
/// write-back after the token mixer (wb), the indexer's beside the attention mixer's down product (md),
/// each whole; the token mixer's output product's first 4 MiB beside the delta rule (delta), its first 2
/// beside the indexer's choice (sel) and its next 4 beside the attention by class (cls); a place
/// KBENCH_FETCH names takes its plan in their stead.
fn fetch_plan() -> Vec<(String, f64, Option<usize>)> {
    let mut plan: Vec<(String, f64, Option<usize>)> = std::env::var("KBENCH_FETCH").ok().map(|v| v.split(',').filter_map(|p| {
        let (a, b) = p.split_once(':')?;
        let (mb, first) = match b.split_once('@') {
            Some((mb, first)) => (mb.parse().ok()?, Some(first.parse().ok()?)),
            None => (b.parse().ok()?, None),
        };
        Some((a.to_string(), mb, first))
    }).collect()).unwrap_or_default();
    if std::env::var_os("KEYHOLE_FETCH").is_none_or(|v| v != "0") {
        for (place, mb, first) in [("wb", 64.0, Some(5)), ("md", 64.0, Some(1)), ("delta", 4.0, None), ("sel", 2.0, None), ("cls", 4.0, None)] {
            if !plan.iter().any(|p| p.0 == place) {
                plan.push((place.to_string(), mb, first));
            }
        }
    }
    plan
}

/// How a run's number of positions enters a kernel's grid (qwen4.rs's Per).
#[derive(Clone, Copy)]
enum Per {
    None,
    X,
    Y,
    Z,
    Short,
    /// In y, for a run of more than SHORT positions alone (qwen4.rs's Per::Long: a batch's piece's own kernel).
    Long,
}

impl Job {
    /// The job for a batch's pieces alone, as qwen4.rs's `Job::long`: a product's kernels for runs of
    /// SHORT positions or fewer, and another job's grid for them, hold no workgroups.
    fn long(mut self) -> Job {
        match &mut self.batch {
            Some(many) => {
                self.grid[1] = 0;
                for m in many.iter_mut().filter(|m| m.0 <= SHORT) {
                    m.3[1] = 0;
                }
            }
            None => self.per = Per::Long,
        }
        self
    }
}

/// One kernel run, as qwen4.rs's Job, with a name for the profile and the bytes it must read
/// or write at least (a product's weights; for the rest, what it touches once).
pub struct Job {
    pub name: String,
    kernel: usize,
    bind: BindGroup,
    grid: [u32; 3],
    per: Per,
    pub bytes: u64,
    /// A product's kernels for runs of up to 2, 4, 6, SHORT and any positions, as qwen4.rs's: the
    /// most positions, the kernel, its bindings, its grid (x: positions a workgroup).
    pub batch: Option<[(usize, usize, BindGroup, [u32; 3]); 5]>,
}

/// Most positions of a short run (qwen4.rs's SHORT).
pub const SHORT: usize = 8;

/// One job in a compute pass of its own, as qwen4.rs's `dispatch` runs it.
pub fn dispatch(pass: &mut wgpu::ComputePass, pipes: &[ComputePipeline], j: &Job, count: usize) {
    let (kernel, bind, [x, y, z]) = match &j.batch {
        Some(many) if count > 1 => {
            let (_, kernel, bind, [t, y, z]) = many.iter().find(|m| count <= m.0).expect("a product's kernel for every length of run");
            (*kernel, bind, [count.div_ceil(*t as usize) as u32, *y, *z])
        }
        _ => {
            let mut g = j.grid;
            match j.per {
                Per::None => {}
                Per::X => g[0] = count as u32,
                Per::Y => g[1] = count as u32,
                Per::Z => g[2] = count as u32,
                Per::Short => g[1] = if count <= SHORT { count as u32 } else { 0 },
                Per::Long => g[1] = if count > SHORT { count as u32 } else { 0 },
            }
            (j.kernel, &j.bind, g)
        }
    };
    if y == 0 {
        return; // Per::Short: not for a run of this length
    }
    pass.set_pipeline(&pipes[kernel]);
    pass.set_bind_group(0, bind, &[]);
    pass.dispatch_workgroups(x, y, z);
}

#[derive(Clone, Copy)]
struct Product {
    step: usize,
    pair: usize,
    quad: usize,
    short: usize,
    batch: usize,
    rows: usize,
    tiles: usize,
    pair_lines: usize,
    quad_lines: usize,
}

struct Pipes(Vec<ComputePipeline>);
impl Pipes {
    fn make(&mut self, gpu: &Gpu, source: &str, constants: &[(&str, f64)]) -> usize {
        self.0.push(gpu.kernel(source, constants));
        self.0.len() - 1
    }
    fn product(&mut self, gpu: &Gpu, source: fn(usize, usize) -> String, rows: usize, cols: usize, period: usize) -> Product {
        let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64)];
        // KBENCH_AHEAD=all: a Q8_0 step product asks for a thread's whole walk at once (its words of
        // a row, cols / 256, at most MOST), where KBENCH_AHEAD=N asks for N at a time in every shape.
        let one = source(1, 1);
        let is_q8 = one.contains("unpack4xI8");
        let step = match std::env::var("KBENCH_AHEAD").as_deref() {
            Ok(v) if v.starts_with("all") && one.contains("unpack4xI8") => {
                let most = v[3..].parse::<usize>().unwrap_or(32);
                let ahead = (cols / 256).clamp(1, most);
                gpu2::product_ahead(&one, false, ahead)
            }
            Ok(v) if v.starts_with("all") => one,
            _ => gpu2::step_product(one),
        };
        let step = self.make(gpu, &step, &constants);
        let batch = self.make(gpu, &k::batch(source(k::RB, k::TB), rows, cols), &[constants[0], constants[1], ("PERIOD", period as f64)]);
        // A short run takes one row and TB positions a workgroup, as qwen4.rs since 77d4b7f; with
        // KBENCH_SHORT=0, the batch's kernel, as before.
        let short = match std::env::var("KBENCH_SHORT").is_ok_and(|v| v == "0") {
            true => batch,
            false => self.make(gpu, &source(1, k::TB), &constants),
        };
        // Runs of 2 and of 4: one row and 2 or 4 positions a workgroup, as qwen4.rs's `product`;
        // with KBENCH_SHORTS=plain, each thread's walk asking for one step at a time, as a run of
        // 2's did before it asked ahead (the short run's kernel for 8 positions made for 2 or 4).
        let run_of = |n: usize| match std::env::var("KBENCH_SHORTS").is_ok_and(|v| v == "plain") {
            true => source(1, k::TB).replacen(&format!("const T = {}u;", k::TB), &format!("const T = {n}u;"), 1),
            false => source(1, n),
        };
        // KBENCH_PAIR_ROWS=R, KBENCH_QUAD_ROWS=R: runs of 2 and of 4 with R rows `period` apart a
        // workgroup (PRODUCT's R), so that a workgroup reads each position's inputs once for R rows.
        let rows_of = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).max(1);
        let lines = |r: usize| if r == 1 { rows } else { period * rows.div_ceil(period).div_ceil(r) };
        let mut by_rows = |n: usize, r: usize| match r {
            1 => self.make(gpu, &run_of(n), &constants),
            r => self.make(gpu, &source(r, n), &[constants[0], constants[1], ("PERIOD", period as f64)]),
        };
        let (pr, qr) = (rows_of("KBENCH_PAIR_ROWS"), rows_of("KBENCH_QUAD_ROWS"));
        let (pair, mut quad) = (by_rows(2, pr), by_rows(4, qr));
        // As qwen4.rs's `product`: a Q8_0 product of 300 rows or fewer takes runs of 3 and 4 with
        // its walk asking ahead (k::ahead), as a run of 2's does (KEYHOLE_QUAD_AHEAD=0: none);
        // KBENCH_QUAD_AHEAD=N: those of N rows or fewer.
        let ahead = match std::env::var("KBENCH_QUAD_AHEAD") {
            Ok(v) => v.parse::<usize>().unwrap_or(0),
            Err(_) if std::env::var_os("KEYHOLE_QUAD_AHEAD").is_some_and(|v| v == "0") => 0,
            Err(_) => 300,
        };
        if rows <= ahead && is_q8 && qr == 1 {
            quad = self.make(gpu, &k::ahead(&source(1, 4), 4).expect("a Q8_0 walk"), &constants);
        }
        Product { step, pair, quad, short, batch, rows, tiles: k::tiles(rows, period), pair_lines: lines(pr), quad_lines: lines(qr) }
    }
}

/// The GPU's side of the model as qwen4.rs's `open` makes it for a step and a short run.
pub struct Model {
    pub gpu: Gpu,
    pub pipes: Vec<ComputePipeline>,
    pub layers: Vec<[Vec<Job>; 3]>, // mixer, rest (up to the picks), vram (the shared expert, the VRAM experts)
    pub output: Vec<Job>,
    pub last: Vec<(Buffer, Buffer, u64)>,
    pub params: Buffer,
    pub hm: Buffer,
    pub picked: Buffer,
    pub cpu_in: Buffer,
    pub ple_in: Buffer,
    pub x_host: Buffer,
    pub cpu_host: Buffer,
    pub start_host: Buffer,
    pub logits_buffer: Buffer,
    pub logits_staging: Buffer,
    pub events: Vec<[vk::Event; 2]>,
    /// Each layer's fixed weights (and the delta rule's state) up to its picks, in the order its kernels read them.
    pub reads: Vec<Vec<Buffer>>,
}

pub fn build(ctx: usize, max: usize) -> Model {
    let gpu = Gpu::new().expect("a GPU");
    let t0 = Instant::now();
    let s = shape();
    let in_vram = s.in_vram;
    let (expert_kind, hc_ffn) = (if s.q8_experts { "Q8_0" } else { "IQ4_NL" }, s.low + INJECT);
    let f = |v: usize| v as f64;
    let row = (2 * s.keys + 2 * s.values) * DK + 2 * s.values;
    let channels = (2 * s.keys + s.values) * DK;
    let qkv_row = 2 * s.heads * DIM + 2 * KV * DIM;
    let mut p = Pipes(vec![]);
    // The write-backs written out as the engine has them (qwen4_kernels after_moe_at); with
    // KBENCH_WRITE=main, the kernels of five elements at a time as before.
    let written = |at: Option<String>, main: String| at.filter(|_| !std::env::var("KBENCH_WRITE").is_ok_and(|v| v == "main")).unwrap_or(main);
    let first = p.make(&gpu, &gpu2::write_back(written(k::after_moe_at(s.d), k::after_moe()), gpu2::OLD_AFTER_MOE), &[("D", f(s.d)), ("EPS", EPS), ("FIRST", 1.0), ("GATE", f(s.experts))]);
    let after_moe = p.make(&gpu, &gpu2::write_back(written(k::after_moe_at(s.d), k::after_moe()), gpu2::OLD_AFTER_MOE), &[("D", f(s.d)), ("EPS", EPS), ("FIRST", 0.0), ("GATE", f(s.experts))]);
    let after_mixer = p.make(&gpu, &gpu2::write_back(written(k::after_mixer_at(s.d), k::after_mixer()), gpu2::OLD_AFTER_MIXER), &[("D", f(s.d)), ("EPS", EPS)]);
    let q8 = |p: &mut Pipes, rows: usize, cols: usize| p.product(&gpu, k::q8, rows, cols, k::period(cols / 4));
    // With KBENCH_NL=shared, every IQ4_NL kernel keeps its levels in workgroup memory (rewrites::nl_shared);
    // the VRAM experts' kernels take theirs from a table in workgroup memory as the engine's do
    // (k::levels_shared), with KBENCH_NL=const from a constant array as before, with lds, poly or cut
    // as rewrites::nl_form finds them.
    let nl_kind = std::env::var("KBENCH_NL").ok();
    let shared_nl = nl_kind.as_deref() == Some("shared");
    fn iq4_shared(r: usize, t: usize) -> String {
        rewrites::nl_shared(&k::iq4(r, t))
    }
    let iq4_source: fn(usize, usize) -> String = if shared_nl { iq4_shared } else { k::iq4 };
    let experts_iq4 = || match nl_kind.as_deref() {
        None => (k::experts_in(), k::experts_out()),
        Some("const") => (k::experts_in_plain(), k::experts_out_plain()),
        Some(form) => (rewrites::nl_form(&k::experts_in_plain(), form), rewrites::nl_form(&k::experts_out_plain(), form)),
    };
    let iq4 = |p: &mut Pipes, rows: usize, cols: usize| p.product(&gpu, iq4_source, rows, cols, k::period(cols / 8));
    // The tensors one file holds in IQ4_NL and another in Q8_0 (qwen4/open.rs `by_type`).
    let mixed = |p: &mut Pipes, rows: usize, cols: usize| if s.q8_mixers { q8(p, rows, cols) } else { iq4(p, rows, cols) };
    let (mixed_name, mixed_bytes) = if s.q8_mixers { ("Q8_0", q8_bytes as fn(usize, usize) -> usize) } else { ("IQ4_NL", iq4_bytes as fn(usize, usize) -> usize) };
    let attn_down = q8(&mut p, s.low + INJECT, s.dd());
    let attn_up = q8(&mut p, s.dd(), s.low);
    let ffn_down = mixed(&mut p, s.low + INJECT, s.dd());
    let up_iq4 = mixed(&mut p, s.dd(), s.low);
    let out_down = mixed(&mut p, s.low, s.dd());
    let lowrank = p.make(&gpu, &k::lowrank(), &[("LOW", f(s.low)), ("INJECT", f(INJECT)), ("ROW", f(s.low + INJECT))]);
    let lowrank_out = p.make(&gpu, &k::lowrank(), &[("LOW", f(s.low)), ("INJECT", 0.0), ("ROW", f(s.low))]);
    let combine = p.make(&gpu, &k::combine(), &[("D", f(s.d))]);
    // The mixers' low-rank step, up product and output in one kernel (k::mixer_up), as qwen4/open.rs
    // has them for a step and a short run: one position a workgroup. With KBENCH_FUSE=0, the three
    // kernels it stands for, as before; with KBENCH_FUSE=two, a short run by its kernel of two
    // positions a workgroup.
    let fuse = !std::env::var("KBENCH_FUSE").is_ok_and(|v| v == "0");
    let fused = |p: &mut Pipes, four: bool, inject: usize| -> [usize; 2] {
        let constants = [("ROWS", f(s.dd())), ("BLOCKS", f(s.low / 32)), ("PERIOD", f(s.d)), ("D", f(s.d)), ("CROW", f(s.low + inject)), ("INJECT", f(inject))];
        [1, 2].map(|t| p.make(&gpu, &k::mixer_up(four, t), &constants))
    };
    let [fused_attn, fused_ffn, fused_out] = [(false, INJECT), (!s.q8_mixers, INJECT), (!s.q8_mixers, 0)].map(|(four, inject)| fused(&mut p, four, inject));
    let linear_in = q8(&mut p, row, s.d);
    // The recurrent layers' state in KBENCH_COPIES copies (1 unless set; the engine with a head of 3
    // drafts has 4), as the engine's ring keeps them for a pass's checking run to be taken back.
    let copies = std::env::var("KBENCH_COPIES").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).max(1);
    let conv = p.make(&gpu, &k::conv(), &[("CHANNELS", f(channels)), ("ROW", f(row)), ("COPIES", f(copies))]);
    // The delta rule as the engine has it: a step's and a run of up to 8's k::delta_relay (of up to 4
    // with KEYHOLE_RELAY_SHORT=0; KEYHOLE_RELAY=0: a step's DELTA), a longer run's k::delta_runs (built here for runs of up to
    // `max`); KBENCH_DELTA=plain or held, either for all; relay, relay2, relay8 (k::delta_relay of 4,
    // 2 or 8 threads a column) for all; nowrite, the kernel the engine runs with its writes of the
    // state left out (wrong state, to time what they cost).
    let unwritten = || (0..128).fold(k::delta_runs(), |s, r| s.replace(&format!("            state[s1 + {r}u * DK] = c{r};\n"), ""));
    let delta_source = match std::env::var("KBENCH_DELTA").as_deref() { Ok("each") => k::delta_relay_each(4), Ok("fetch") => gpu2::delta_fetch(&k::delta()), Ok("split") => gpu2::delta_split(), Ok("held") => k::delta_runs(), Ok("plain") => k::delta(), Ok("heldcutn") => gpu2::delta_cut(&k::delta_runs(), "n"), Err(_) if max <= (if std::env::var_os("KEYHOLE_RELAY_SHORT").is_none_or(|v| v != "0") { 8 } else { 4 }) && std::env::var_os("KEYHOLE_RELAY").is_none_or(|v| v != "0") => k::delta_relay(4), Err(_) if max > 1 => if std::env::var_os("KEYHOLE_NORMS").is_none_or(|v| v != "0") { k::delta_pieces() } else { k::delta_runs() }, Ok("nowrite") if max > 1 => unwritten(), Ok("nowrite") => gpu2::delta_cut(&k::delta(), "w"), Ok(cut) if cut.starts_with("cut") => gpu2::delta_cut(&k::delta(), cut), Ok("relaynowrite") => (0..32).fold(k::delta_relay(4), |s, r| s.replace(&format!("            state[s1 + (b + {r}u) * DK] = c{r};\n"), "")), Ok(r) if r.starts_with("relay") => k::delta_relay(r[5..].parse().unwrap_or(4)), _ => gpu2::switched("KBENCH_DELTA", k::delta(), |s| gpu2::delta_ahead(s, 8)) };
    let delta_constants = [("KEYS", f(s.keys)), ("VALUES", f(s.values)), ("EPS", EPS), ("SCALE", (1.0 / (DK as f64).sqrt()) as f32 as f64), ("ROW", f(row)), ("COPIES", f(copies))];
    let delta = p.make(&gpu, &delta_source, &delta_constants[..if delta_source.contains("override COPIES") { 6 } else { 5 }]);
    let linear_out = q8(&mut p, s.d, s.values * DK);
    let attn_in = q8(&mut p, qkv_row, s.d);
    let prep = p.make(&gpu, &k::prep(), &[("HEADS", f(s.heads)), ("KV", f(KV)), ("EPS", EPS)]);
    // The attention: its scores in a kernel of their own for a step and a short run (ATT_SCORES), as
    // qwen4.rs has it. With KBENCH_ATTEND=one, in one kernel as before that (main 0ad1a24, kept
    // verbatim), and with old, as before the first pass; KBENCH_ATTEND2's cuts and trials are of the one kernel.
    let one_attend = match (std::env::var("KBENCH_ATTEND").as_deref(), std::env::var("KBENCH_ATTEND2").is_ok()) {
        (Ok("old"), _) => Some(rewrites::OLD_ATTEND.to_string()),
        (Ok("one"), _) | (Err(_), true) => Some(gpu2::ONE_ATTEND.to_string()),
        _ => None,
    };
    let attend_constants = [("HEADS", f(s.heads)), ("KV", f(KV)), ("BUDGET", f(BLOCKS)), ("SHORT", f(SHORT))];
    let attend = match &one_attend {
        Some(source) => p.make(&gpu, &gpu2::attend_variant(source.clone()), &attend_constants[..3]),
        None => p.make(&gpu, &k::attend(), &attend_constants),
    };
    let attend_scores = p.make(&gpu, &k::attend_scores(), &attend_constants[..3]);
    let attend_group = p.make(&gpu, &k::attend_group(s.heads / KV, 4 * BLOCKS + 3), &attend_constants[..3]);
    // A step's and a short run's attention by class (k::attend_class with KBENCH_AHEAD_CLASS values
    // asked for at once, 32 unless set, then k::attend_join), as the engine has it; KEYHOLE_CLASS=0:
    // by ATTEND, as before.
    let by_class = std::env::var_os("KEYHOLE_CLASS").is_none_or(|v| v != "0");
    let class_ahead = std::env::var("KBENCH_AHEAD_CLASS").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let (attend_class, attend_join) = (p.make(&gpu, &k::attend_class(BLOCKS, class_ahead), &attend_constants[..3]), p.make(&gpu, &k::attend_join(), &attend_constants[..2]));
    // With KBENCH_ATTEND=split, the attention in two kernels (rewrites::attend_scores, attend_split).
    let split = std::env::var("KBENCH_ATTEND").is_ok_and(|v| v == "split").then(|| {
        let constants = [("HEADS", f(s.heads)), ("KV", f(KV)), ("BUDGET", f(BLOCKS)), ("SHORT", 8.0)];
        (p.make(&gpu, &rewrites::attend_scores(), &constants), p.make(&gpu, &rewrites::attend_split(), &constants))
    });
    // KBENCH_ATTEND=keyed or split2: the scores in a kernel of their own (gpu2::keyed_scores, a
    // key a workgroup; rewrites::attend_scores, a thread a score), then ATTEND as it is, its
    // scores taken from there.
    let scored = match std::env::var("KBENCH_ATTEND").as_deref() {
        Ok("keyed") => Some((gpu2::keyed_scores(), [(4 * BLOCKS + 3) as u32, KV as u32, 1])),
        Ok("staged") => Some((gpu2::staged_scores(), gpu2::staged_groups(s.heads, KV, BLOCKS, 1))),
        Ok("split2") => Some((rewrites::attend_scores(), rewrites::scores_groups(s.heads, KV, BLOCKS, 1))),
        Ok(v) if v.starts_with("split2a") => Some((gpu2::scores_ahead(&rewrites::attend_scores(), v[7..].parse().expect("split2aN")), rewrites::scores_groups(s.heads, KV, BLOCKS, 1))),
        _ => None,
    }
    .map(|(source, grid)| {
        let constants = [("HEADS", f(s.heads)), ("KV", f(KV)), ("BUDGET", f(BLOCKS)), ("SHORT", 8.0)];
        (p.make(&gpu, &source, &constants), p.make(&gpu, &gpu2::attend_from_scores(gpu2::ONE_ATTEND), &constants), grid)
    });
    let touch = std::env::var("KBENCH_ATTEND2").is_ok_and(|v| v == "touch").then(|| p.make(&gpu, &gpu2::touch(), &[("KV", f(KV)), ("BUDGET", f(BLOCKS))]));
    let idx_in = p.product(&gpu, k::bf16s, 5 * 128, s.d, 1);
    // The raw keys in a ring that holds every position (qwen4.rs keeps a run's and a few more: the same work a step).
    let raw_ring = ctx.next_multiple_of(4);
    let idx_prep = p.make(&gpu, &k::idx_prep(), &[("EPS", EPS), ("RAW_RING", f(raw_ring))]);
    let idx_pool = p.make(&gpu, &k::idx_pool(), &[("EPS", EPS), ("RAW_RING", f(raw_ring))]);
    // The indexer's choice: its scores in a kernel of their own (IDX_SCORES); with
    // KBENCH_SELECT=one, in one kernel as before that (main 0ad1a24, kept verbatim, which holds
    // 12,288 blocks' scores: positions up to 49,152), and with old, as before the first pass.
    let one_select = match std::env::var("KBENCH_SELECT").as_deref() {
        Ok("old") => Some(rewrites::OLD_SELECT),
        Ok("one") => Some(rewrites::ONE_SELECT),
        _ => None,
    };
    let score_row = k::score_row(ctx);
    let idx_scores = p.make(&gpu, &k::idx_scores(), &[("BUDGET", f(BLOCKS)), ("ROW", f(score_row))]);
    let idx_select = match one_select {
        Some(source) => p.make(&gpu, source, &[("BUDGET", f(BLOCKS))]),
        None => p.make(&gpu, &k::idx_select(), &[("BUDGET", f(BLOCKS)), ("ROW", f(score_row))]),
    };
    let attn_out = q8(&mut p, s.d, s.heads * DIM);
    let route = p.product(&gpu, k::bf16s, s.experts + 1, s.d, 1);
    // KBENCH_PICK=slots: rewrites::pick_slots; serial or rank: rewrites::pick_cut; ac13066: as it
    // was before the tenth pass (all 512 places sorted, the first thread's list of picks).
    let pick_source = match std::env::var("KBENCH_PICK") {
        Ok(v) if v == "slots" => rewrites::pick_slots(&k::pick()),
        Ok(v) if v == "old" => rewrites::OLD_PICK.to_string(),
        Ok(v) if v == "ac13066" => rewrites::PICK_AC13066.to_string(),
        Ok(v) if v == "fdc1dd6" => rewrites::PICK_FDC1DD6.to_string(),
        Ok(v) if v == "sort" => rewrites::new_pick(),
        Ok(v) => rewrites::pick_cut(&k::pick(), &v),
        _ => k::pick(),
    };
    let pick_constants = [("EXPERTS", f(s.experts)), ("USED", f(s.used)), ("SIZE", f(k::pick_size(s.experts)))];
    let pick = p.make(&gpu, &pick_source, &pick_constants[..if pick_source.contains("override SIZE") { 3 } else { 2 }]);
    // With KBENCH_ROUTED=old, the VRAM experts as they were at 4dce6f9, each position's Routed copied into a private variable.
    let old = std::env::var("KBENCH_ROUTED").is_ok_and(|v| v == "old");
    let (e_in, e_out) = match (old, s.q8_experts) {
        (true, _) => (rewrites::old_experts_in(), rewrites::old_experts_out()),
        (false, false) => experts_iq4(),
        (false, true) => (k::experts_in_q8(), k::experts_out_q8()),
    };
    // KBENCH_EXPERTS=plain: the gate and up as before they asked ahead (main e3a246e); a number: asking that many
    // steps ahead; KBENCH_EXPERT_ROWS=N: N rows a workgroup (FF / N workgroups an expert).
    let expert_rows = std::env::var("KBENCH_EXPERT_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(kernels::NL_ROWS);
    let e_in = match std::env::var("KBENCH_EXPERTS").as_deref() {
        Ok("plain") => rewrites::plain_experts_in(s.q8_experts),
        Ok(n) if n.parse::<usize>().is_ok() => k::gate_up(s.q8_experts, n.parse().unwrap(), expert_rows),
        _ if expert_rows != kernels::NL_ROWS => k::gate_up(s.q8_experts, 8, expert_rows),
        _ => e_in,
    };
    // As the engine dispatches them (k::positions_together; KEYHOLE_TOGETHER=0: as before), where the
    // gate and up are the engine's own.
    let together = k::positions_together() && e_in.contains("    let at = group.z;
    let first = group.x * R;
    let j = group.y;
");
    let e_in = if together { k::together(e_in) } else { e_in };
    let experts_in = p.make(&gpu, &e_in, &[("COLS", f(s.d)), ("FF", f(s.ff))]);
    let experts_out = p.make(&gpu, &e_out, &[("COLS", f(s.d)), ("FF", f(s.ff))]);
    let shared_in = q8(&mut p, 2 * s.ff, s.d);
    let swiglu = p.make(&gpu, &k::swiglu(), &[("N", f(s.ff))]);
    let shared_out = q8(&mut p, s.d, s.ff);
    let ple_kv = mixed(&mut p, s.dd() + s.d, s.d);
    let ple_c = p.make(&gpu, &k::ple_c(), &[("D", f(s.d)), ("EPS", EPS), ("ROOT", (s.d as f64).sqrt() as f32 as f64)]);
    let ple_x = p.make(&gpu, &k::ple_x(), &[("D", f(s.d)), ("EPS", EPS)]);
    let ple_hist = p.make(&gpu, &k::ple_hist(), &[("D", f(s.d))]);
    let logits = q8(&mut p, VOCAB, s.d);
    let fetch = p.make(&gpu, FETCH, &[]);
    let pipes = p.0;
    let fetch_plan = fetch_plan();
    let fetch_groups: u32 = std::env::var("KBENCH_FETCH_GROUPS").ok().and_then(|v| v.parse().ok()).unwrap_or(16); // as the engine's FETCH_GROUPS
    // One fetch job: `take` bytes of `b` from `offset`, with a sink of its own.
    let fetch_job = |b: &Buffer, offset: u64, take: u64, place: &str| {
        let sink = gpu.storage(256);
        let entries = [
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset, size: wgpu::BufferSize::new(take) }) },
            wgpu::BindGroupEntry { binding: 1, resource: sink.as_entire_binding() },
        ];
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipes[fetch].get_bind_group_layout(0), entries: &entries });
        let groups = fetch_groups.min(take.div_ceil(32768) as u32);
        Job { name: format!("fetch: beside {place}"), kernel: fetch, bind, grid: [groups, 1, 1], per: Per::None, bytes: 0, batch: None }
    };
    // `mb` MiB of `list` from the cursor on, as fetch jobs.
    let fetch_many = |list: &[Option<Buffer>], cursor: &mut (usize, u64), mb: f64, place: &str| -> Vec<Job> {
        let (mut jobs, mut want) = (vec![], (mb * 1048576.0) as u64);
        while want > 0 && cursor.0 < list.len() {
            let Some(b) = &list[cursor.0] else {
                *cursor = (cursor.0 + 1, 0);
                continue;
            };
            let take = want.min(b.size() - cursor.1) & !255;
            if take == 0 {
                *cursor = (cursor.0 + 1, 0);
                continue;
            }
            jobs.push(fetch_job(b, cursor.1, take, place));
            want -= take;
            cursor.1 += take;
            if cursor.1 >= b.size() {
                *cursor = (cursor.0 + 1, 0);
            }
        }
        jobs
    };

    let mut seed = 100u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let rows_of = |n: usize| gpu.storage((max * n * 4) as u64);
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let job = |name: &str, kernel: usize, buffers: &[&Buffer], grid: [u32; 3], per: Per, bytes: usize| Job { name: name.to_string(), kernel, bind: gpu.bind(&pipes[kernel], buffers), grid, per, bytes: bytes as u64, batch: None };
    // A product's kernel by the length of a run, as qwen4/open.rs has it: runs of 5 and 6 by the kernel
    // of runs of 2, three workgroups a row, and runs of 7 and 8 by the kernel of runs of 4, two a row.
    // With KBENCH_SIX=short, runs of 5 and 6 by the kernel of TB positions, as before; KBENCH_SHORT_BY=short
    // or pair: runs of 7 and 8 by the kernel of TB positions, as before, or of runs of 2;
    // KBENCH_QUAD_BY=pair: runs of 3 and 4 by the kernel of runs of 2.
    let choose = |name: &str, base: (fn(&Product) -> usize, usize)| -> (fn(&Product) -> usize, usize) {
        match std::env::var(name).as_deref() {
            Ok("quad") => (|p: &Product| p.quad, 4),
            Ok("pair") => (|p: &Product| p.pair, 2),
            Ok("short") => (|p: &Product| p.short, k::TB),
            _ => base,
        }
    };
    let (six_of, six_t) = choose("KBENCH_SIX", (|p: &Product| p.pair, 2));
    let (short_of, short_t) = choose("KBENCH_SHORT_BY", (|p: &Product| p.quad, 4));
    let (quad_of, quad_t) = choose("KBENCH_QUAD_BY", (|p: &Product| p.quad, 4));
    let prod = |name: &str, p: Product, w: &Buffer, x: &Buffer, y: &Buffer| Job {
        name: name.to_string(),
        kernel: p.step,
        bind: gpu.bind(&pipes[p.step], &[&params, w, x, y]),
        grid: [1, 256, p.rows.div_ceil(256) as u32],
        per: Per::X,
        bytes: w.size(),
        batch: Some([(2, p.pair, p.pair_lines, 2), (4, quad_of(&p), if quad_t == 4 { p.quad_lines } else { p.pair_lines }, quad_t), (6, six_of(&p), p.rows, six_t), (SHORT, short_of(&p), p.rows, short_t), (usize::MAX, p.batch, p.tiles, k::TB)].map(|(most, kernel, lines, t)| (most, kernel, gpu.bind(&pipes[kernel], &[&params, w, x, y]), [t as u32, 256, lines.div_ceil(256) as u32]))),
    };
    let threads = |n: usize| [n.div_ceil(64) as u32, 1, 1];
    let streams = [4, 1, 1];
    // A mixer's three jobs, low-rank step, up product (weights `w`) and output into `out`, or with
    // `fuse` one job of `kernels` (k::mixer_up): of one position a workgroup for a step, of two for a short run.
    #[allow(clippy::too_many_arguments)]
    let mixer_jobs = |kernels: [usize; 2], name: &str, up_kernel: Product, low_kernel: usize, inject: usize, w: &Buffer, c: &Buffer, a: &Buffer, inject_w: &Buffer, g_up: &Buffer, n: &Buffer, out: &Buffer| -> Vec<Job> {
        if !fuse {
            return vec![
                job(&format!("{name}lowrank"), low_kernel, &[c, a, inject_w], threads(s.low + inject), Per::Y, 3 * (s.low + inject) * 4),
                prod(&format!("{name}hc up {mixed_name} {}x{}", s.dd(), s.low), up_kernel, w, a, g_up),
                job(&format!("{name}combine"), combine, &[n, g_up, out], threads(s.d), Per::Y, 9 * s.d * 4),
            ];
        }
        let (buffers, z) = ([&params, w, c, out, n, inject_w], s.d.div_ceil(256) as u32);
        let bind = |kernel: usize| gpu.bind(&pipes[kernel], &buffers);
        let t = std::env::var("KBENCH_FUSE").is_ok_and(|v| v == "two") as usize;
        let two = |most: usize| (most, kernels[t], bind(kernels[t]), [t as u32 + 1, 256, z]);
        // A batch's piece takes the three kernels the fused one stands for, as qwen4/open.rs has it
        // (`Job::long`): the fused kernel holds no workgroups for it.
        let mut long = two(usize::MAX);
        long.3[1] = 0;
        vec![
            job(&format!("{name}lowrank"), low_kernel, &[c, a, inject_w], threads(s.low + inject), Per::Y, 3 * (s.low + inject) * 4).long(),
            prod(&format!("{name}hc up {mixed_name} {}x{}", s.dd(), s.low), up_kernel, w, a, g_up).long(),
            job(&format!("{name}combine"), combine, &[n, g_up, out], threads(s.d), Per::Y, 9 * s.d * 4).long(),
            Job { name: format!("{name}mixer: low-rank, hc up, output"), kernel: kernels[0], bind: bind(kernels[0]), grid: [1, 256, z], per: Per::X, bytes: w.size(), batch: Some([two(2), two(4), two(6), two(SHORT), long]) },
        ]
    };

    let (moe_gpu, act_experts) = (rows_of(s.d), rows_of(12 * s.ff));
    let routed = gpu.storage((max * 112) as u64);
    // The VRAM experts read a fixed `Routed` (in_vram of the ten picks), not the one `pick` writes.
    let slots: Vec<u32> = (0..in_vram as u32).collect();
    let routed_fixed = gpu.weights(&(0..max).flat_map(|_| kernels::routed(&slots, &vec![0.1; in_vram])).collect::<Vec<u8>>());
    let mask = gpu.weights(&vec![0xff; s.layers * 256]);
    let rule = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&rule, 0, &k::rule(0, 0, 0.0));
    let x = filled(&gpu, max * s.dd() * 4, Fill::Floats(-1.0, 1.0), 1);
    let (n, c, a, g_up) = (rows_of(s.dd()), rows_of(s.low + INJECT), rows_of(s.low), rows_of(s.dd()));
    let (w_attn, w_ffn, h, y, hm) = (rows_of(INJECT), rows_of(INJECT), rows_of(s.d), rows_of(s.d), rows_of(s.d));
    let (pp, u, o) = (rows_of(row), rows_of(channels), rows_of(s.values * DK));
    let (qkv, q, att) = (rows_of(qkv_row), rows_of(s.heads * DIM), rows_of(s.heads * DIM));
    let (iqk, iq, chosen) = (rows_of(5 * 128), rows_of(4 * 128), rows_of(BLOCKS));
    let scores = gpu.storage((8 * s.heads * (4 * BLOCKS + 3) * 4) as u64); // attend_scores's, for runs of up to 8
    let (att_parts, att_sums) = (gpu.storage((8 * s.heads * 4 * DIM * 4) as u64), gpu.storage((8 * s.heads * 4) as u64)); // attend_class's
    let idx_scored = gpu.storage((max * score_row * 4) as u64); // IDX_SCORES's
    let route_out = rows_of(s.experts + 1);
    let (gu, act, fsh) = (rows_of(2 * s.ff), rows_of(s.ff), rows_of(s.d));
    let cpu_in = filled(&gpu, max * s.d * 4, Fill::Floats(-1.0, 1.0), 2);
    let picked = rows_of(3 * s.used);
    let ple_in = filled(&gpu, max * s.d * 4, Fill::Floats(-1.0, 1.0), 3);
    let (ple_out, ple_cs, ple_gates) = (rows_of(s.dd() + s.d), rows_of(s.dd()), rows_of(4));
    let hist = filled(&gpu, 9 * s.dd() * 4, Fill::Floats(-1.0, 1.0), 4);
    let rope = gpu.weights(bytes(&rope_table(1e7, 64, ctx)));
    let floats = |n: usize, lo: f32, hi: f32, s: u64| filled(&gpu, n * 4, Fill::Floats(lo, hi), s);
    let quant = |len: usize, s: u64| filled(&gpu, len, Fill::Quant, s);

    let x_bytes = 4 * s.dd() * 4 + 3 * s.d * 4; // a write-back: x read twice and written, n written; three rows of d
    let (mut layers, mut reads) = (vec![], vec![]);
    for l in 0..s.layers {
        let mut read: Vec<Buffer> = vec![];
        // KBENCH_FETCH's places in this layer's `rest`: (place, the index a fetch job goes in at, the
        // first of the layer's weights it may read: 0 the token mixer's input, 1 the indexer's, 2 the
        // mixer's output product, 3 hc_ffn_down, 4 hc_ffn_up, 5 the router, 6 and 7 the shared expert).
        let mut marks: Vec<(&str, usize, usize)> = vec![];
        let attn_norm = floats(s.dd(), 0.5, 1.5, next());
        let mut mixer = vec![job(if l == 0 { "first: the embedding, the norm" } else { "after_moe: write-back, norm" }, if l == 0 { first } else { after_moe }, &[&x, &fsh, &route_out, &moe_gpu, &cpu_in, &w_ffn, &attn_norm, &n], streams, Per::Y, x_bytes)];
        if l == PLE_LAYER {
            let kv_w = quant(mixed_bytes(s.dd() + s.d, s.d), next());
            let norms = floats(4 * s.dd(), 0.5, 1.5, next());
            let conv_w = floats(4 * s.dd(), -0.5, 0.5, next());
            mixer.push(prod(&format!("n-gram: ple_kv {mixed_name} {}x{}", s.dd() + s.d, s.d), ple_kv, &kv_w, &ple_in, &ple_out));
            read.push(kv_w.clone());
            mixer.push(job("n-gram: ple_c", ple_c, &[&x, &ple_out, &norms, &ple_gates, &ple_cs], streams, Per::Y, 6 * s.dd() * 4));
            mixer.push(job("n-gram: ple_x", ple_x, &[&x, &ple_out, &norms, &conv_w, &hist, &ple_gates, &ple_cs, &n], streams, Per::Y, 16 * s.dd() * 4));
            mixer.push(job("n-gram: ple_hist", ple_hist, &[&params, &hist, &ple_cs], threads(s.dd()), Per::None, 19 * s.dd() * 4));
        }
        let (down, up) = (quant(q8_bytes(s.low + INJECT, s.dd()), next()), quant(q8_bytes(s.dd(), s.low), next()));
        mixer.push(prod(&format!("hc_attn_down Q8_0 {hc_ffn}x{}", s.dd()), attn_down, &down, &n, &c));
        mixer.extend(mixer_jobs(fused_attn, "attn ", attn_up, lowrank, INJECT, &up, &c, &a, &w_attn, &g_up, &n, &h));
        read.extend([down.clone(), up.clone()]);

        let mut rest = vec![];
        let mut fetched: [Option<Buffer>; 9] = Default::default(); // the weights KBENCH_FETCH may read, by the marks' numbers
        if l % 4 == 3 {
            let w_in = quant(q8_bytes(qkv_row, s.d), next());
            let (q_norm, k_norm) = (floats(DIM, 0.5, 1.5, next()), floats(DIM, 0.5, 1.5, next()));
            let w_out = quant(q8_bytes(s.d, s.heads * DIM), next());
            let (cache_k, cache_v) = (floats(ctx * KV * DIM, -1.0, 1.0, next()), floats(ctx * KV * DIM, -1.0, 1.0, next()));
            let idx_w = filled(&gpu, 5 * 128 * s.d * 2, Fill::Bf16, next());
            let (idx_qnorm, idx_knorm) = (floats(128, 0.5, 1.5, next()), floats(128, 0.5, 1.5, next()));
            let (raw, pooled) = (floats(raw_ring * 128, -1.0, 1.0, next()), floats(ctx.div_ceil(4) * 128, -1.0, 1.0, next()));
            let idx_first = std::env::var("KBENCH_IDX_FIRST").is_ok_and(|v| v == "1");
            if idx_first {
                rest.push(prod(&format!("indexer: q, k bf16 640x{}", s.d), idx_in, &idx_w, &h, &iqk));
            }
            rest.push(prod(&format!("attention: q, k, v Q8_0 {qkv_row}x{}", s.d), attn_in, &w_in, &h, &qkv));
            rest.push(job("attention: prep (norms, RoPE, cache)", prep, &[&params, &qkv, &q_norm, &k_norm, &rope, &q, &cache_k, &cache_v], [(s.heads + 2 * KV) as u32, 1, 1], Per::Y, 3 * qkv_row * 4));
            marks.push(("prep", rest.len(), 1));
            if !idx_first {
                rest.push(prod(&format!("indexer: q, k bf16 640x{}", s.d), idx_in, &idx_w, &h, &iqk));
            }
            marks.push(("idx", rest.len(), 2));
            rest.push(job("indexer: prep", idx_prep, &[&params, &iqk, &idx_qnorm, &rope, &iq, &raw], [5, 1, 1], Per::Y, 3 * 640 * 4));
            marks.push(("ipre", rest.len(), 2));
            rest.push(job("indexer: pool", idx_pool, &[&params, &raw, &idx_knorm, &rope, &pooled], [1, 1, 1], Per::X, 5 * 128 * 4));
            // Their bytes: from the position (`position_bytes`).
            match one_select {
                Some(_) => rest.push(job("indexer: select", idx_select, &[&params, &iq, &pooled, &chosen], [1, 1, 1], Per::X, 0)),
                None => {
                    rest.push(job("indexer: scores", idx_scores, &[&params, &iq, &pooled, &idx_scored], [(score_row / k::IDX_TILE) as u32, 1, 1], Per::Y, 0));
                    rest.push(job("indexer: select", idx_select, &[&params, &idx_scored, &chosen], [1, 1, 1], Per::X, 0));
                    marks.push(("sel", rest.len(), 2));
                }
            }
            match (split, scored) {
                (Some((scores_k, split_k)), _) => {
                    rest.push(job("attention: scores", scores_k, &[&params, &q, &cache_k, &chosen, &scores], rewrites::scores_groups(s.heads, KV, BLOCKS, 1), Per::Z, 0));
                    rest.push(job("attention: attend", split_k, &[&params, &q, &cache_k, &cache_v, &qkv, &att, &chosen, &scores], [s.heads as u32, 1, 1], Per::Y, 0));
                }
                (_, Some((scores_k, attend_k, grid))) => {
                    rest.push(job("attention: scores", scores_k, &[&params, &q, &cache_k, &chosen, &scores], grid, Per::Z, 0));
                    rest.push(job("attention: attend", attend_k, &[&params, &q, &cache_k, &cache_v, &qkv, &att, &chosen, &scores], [s.heads as u32, 1, 1], Per::Y, 0));
                }
                _ if one_attend.is_none() => {
                    // A batch's piece by a workgroup a position and key head (k::attend_group), as the engine
                    // has it; with KBENCH_GROUP=0 by ATTEND computing its own scores, as before.
                    let grouped = !std::env::var("KBENCH_GROUP").is_ok_and(|v| v == "0");
                    rest.push(job("attention: scores", attend_scores, &[&params, &q, &cache_k, &chosen, &scores], [k::attend_groups(s.heads, KV, BLOCKS) as u32, 1, KV as u32], Per::Short, 0));
                    marks.push(("sco", rest.len(), 2));
                    if grouped && by_class {
                        rest.push(job("attention: attend by class", attend_class, &[&params, &cache_v, &chosen, &scores, &att_parts, &att_sums], [4 * s.heads as u32, 1, 1], Per::Short, 0));
                        marks.push(("cls", rest.len(), 2));
                        rest.push(job("attention: classes joined", attend_join, &[&att_parts, &att_sums, &qkv, &att], [s.heads as u32, 1, 1], Per::Short, 0));
                    } else {
                        rest.push(job("attention: attend", attend, &[&params, &q, &cache_k, &cache_v, &qkv, &att, &chosen, &scores], [s.heads as u32, 1, 1], if grouped { Per::Short } else { Per::Y }, 0));
                    }
                    if grouped {
                        rest.push(job("attention: attend by key head", attend_group, &[&params, &q, &cache_k, &cache_v, &qkv, &att, &chosen], [KV as u32, 1, 1], Per::Long, 0));
                    }
                }
                _ => {
                    // KBENCH_ATTEND2=touch: the keys and values read once by many threads first (gpu2::touch).
                    if let Some(touch) = touch {
                        rest.push(job("attention: touch", touch, &[&params, &cache_k, &cache_v, &chosen, &scores], [(4 * BLOCKS + 3) as u32, KV as u32, 1], Per::Z, 0));
                    }
                    rest.push(job("attention: attend", attend, &[&params, &q, &cache_k, &cache_v, &qkv, &att, &chosen], [s.heads as u32, 1, 1], Per::Y, 0));
                    // KBENCH_ATTEND2=twice: the same again at once, its keys and values just read: what the card's cache is worth to it.
                    if std::env::var("KBENCH_ATTEND2").is_ok_and(|v| v == "twice") {
                        rest.push(job("attention: attend again", attend, &[&params, &q, &cache_k, &cache_v, &qkv, &att, &chosen], [s.heads as u32, 1, 1], Per::Y, 0));
                    }
                }
            }
            rest.push(prod(&format!("attention: out Q8_0 {}x{}", s.d, s.heads * DIM), attn_out, &w_out, &att, &y));
            fetched[0] = Some(w_in.clone());
            fetched[1] = Some(idx_w.clone());
            fetched[2] = Some(w_out.clone());
            read.extend([w_in, idx_w, w_out]);
        } else {
            let w_in = quant(q8_bytes(row, s.d), next());
            let w_conv = floats(channels * 4, -0.5, 0.5, next());
            let (a_neg, dt, norm) = (floats(s.values, -1.5, -0.5, next()), floats(s.values, -0.5, 0.5, next()), floats(DK, 0.5, 1.5, next()));
            let w_out = quant(q8_bytes(s.d, s.values * DK), next());
            let (window, state) = (floats(copies * 3 * channels, -1.0, 1.0, next()), floats(copies * s.values * DK * DK, -0.01, 0.01, next()));
            rest.push(prod(&format!("linear: q, k, v, z, b, a Q8_0 {row}x{}", s.d), linear_in, &w_in, &h, &pp));
            rest.push(job("linear: convolution", conv, &[&params, &pp, &w_conv, &window, &u], threads(channels), Per::None, 10 * channels * 4));
            marks.push(("conv", rest.len(), 2));
            rest.push(job("linear: delta rule", delta, &[&params, &u, &pp, &a_neg, &dt, &norm, &state, &o], [s.values as u32 * if std::env::var("KBENCH_DELTA").is_ok_and(|v| v == "split") { 4 } else { 1 }, 1, 1], Per::None, 2 * s.values * DK * DK * 4));
            marks.push(("delta", rest.len(), 2));
            rest.push(prod(&format!("linear: out Q8_0 {}x{}", s.d, s.values * DK), linear_out, &w_out, &o, &y));
            fetched[0] = Some(w_in.clone());
            fetched[2] = Some(w_out.clone());
            fetched[8] = Some(state.clone()); // its first copy, which a step from copy 0 reads
            read.extend([w_in, w_conv, state, w_out]);
        }
        let ffn_norm = floats(s.dd(), 0.5, 1.5, next());
        let (down, up) = (quant(mixed_bytes(hc_ffn, s.dd()), next()), quant(mixed_bytes(s.dd(), s.low), next()));
        let (shared_gu, shared_down) = (quant(q8_bytes(2 * s.ff, s.d), next()), quant(q8_bytes(s.d, s.ff), next()));
        let router = filled(&gpu, (s.experts + 1) * s.d * 2, Fill::Bf16, next());
        rest.push(job("after_mixer: write-back, norm", after_mixer, &[&x, &y, &w_attn, &ffn_norm, &n], streams, Per::Y, x_bytes));
        marks.push(("wb", rest.len(), 3));
        rest.push(prod(&format!("hc_ffn_down {mixed_name} {hc_ffn}x{}", s.dd()), ffn_down, &down, &n, &c));
        rest.extend(mixer_jobs(fused_ffn, "ffn ", up_iq4, lowrank, INJECT, &up, &c, &a, &w_ffn, &g_up, &n, &hm));
        rest.push(prod(&format!("router bf16 {}x{}", s.experts + 1, s.d), route, &router, &hm, &route_out));
        marks.push(("rt", rest.len(), 6));
        fetched[3..8].clone_from_slice(&[Some(down.clone()), Some(up.clone()), Some(router.clone()), Some(shared_gu.clone()), Some(shared_down.clone())]);
        // The router's picks through the layer's part of the mask, as qwen4.rs binds them.
        let slot: Vec<u32> = (0..s.experts as u32).map(|e| if e % 5 < 3 { e % 10 } else { NONE }).collect();
        let slots = gpu.weights(&slot.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>());
        let layer_mask = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &mask, offset: l as u64 * 256, size: wgpu::BufferSize::new(64) });
        let entries = [route_out.as_entire_binding(), picked.as_entire_binding(), slots.as_entire_binding(), routed.as_entire_binding(), layer_mask, rule.as_entire_binding()];
        let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipes[pick].get_bind_group_layout(0), entries: &entries });
        rest.push(Job { name: "router: picks".into(), kernel: pick, bind, grid: [1, 1, 1], per: Per::X, bytes: (4 * (2 * s.experts + 1)) as u64, batch: None });
        read.extend([down, up, router]);
        reads.push(read);
        let hot = quant(in_vram.max(1) * s.expert_bytes(), next());
        let vram = vec![
            prod(&format!("shared: gate, up Q8_0 {}x{}", 2 * s.ff, s.d), shared_in, &shared_gu, &hm, &gu),
            job("shared: swiglu", swiglu, &[&gu, &act], threads(s.ff), Per::Y, 3 * s.ff * 4),
            prod(&format!("shared: down Q8_0 {}x{}", s.d, s.ff), shared_out, &shared_down, &act, &fsh),
            match together {
                true => job(&format!("VRAM experts: gate, up {expert_kind}"), experts_in, &[&routed_fixed, &hot, &hm, &act_experts], [s.used as u32, 1, (s.ff / expert_rows) as u32], Per::Y, in_vram * s.expert_bytes() * 2 / 3),
                false => job(&format!("VRAM experts: gate, up {expert_kind}"), experts_in, &[&routed_fixed, &hot, &hm, &act_experts], [(s.ff / expert_rows) as u32, s.used as u32, 1], Per::Z, in_vram * s.expert_bytes() * 2 / 3),
            },
            job(&format!("VRAM experts: down {expert_kind}"), experts_out, &[&routed_fixed, &hot, &act_experts, &moe_gpu], [(s.d / kernels::NL_ROWS) as u32, 1, 1], Per::Y, in_vram * s.expert_bytes() / 3),
        ];
        // KBENCH_VRAM_ORDER=1: the shared expert's gate and up beside the VRAM experts' (no barrier
        // between them), then the swiglu, the VRAM experts' down and the shared expert's; 2: the VRAM
        // experts' gate and up first; 3: as 1 with the shared expert's down before the VRAM experts'.
        let order: &[usize] = match std::env::var("KBENCH_VRAM_ORDER").as_deref() {
            Ok("1") => &[0, 3, 1, 4, 2],
            Ok("2") => &[3, 0, 1, 4, 2],
            Ok("3") => &[0, 3, 1, 2, 4],
            _ => &[0, 1, 2, 3, 4],
        };
        let mut vram: Vec<Option<Job>> = vram.into_iter().map(Some).collect();
        let mut vram: Vec<Job> = order.iter().map(|&i| vram[i].take().unwrap()).collect();
        // KBENCH_SHARED=early: the shared expert's gate and up right after the router's product, with
        // no barrier between them, before the picks (which wait for both), where the card waits.
        if std::env::var("KBENCH_SHARED").is_ok_and(|v| v == "early") {
            let gate_up = vram.remove(0);
            rest.insert(rest.len() - 1, gate_up);
        }
        // KBENCH_FETCH: at each place it names, jobs that read the next MB of the layer's weights to
        // come (`fetched` from the place's first on, a cursor going on from place to place), each with a
        // sink of its own, so that wgpu puts no barrier before it and it runs beside the kernel before it.
        let (mut cursor, mut added) = ((0usize, 0u64), 0usize);
        // The mixer's places: md beside hc_attn_down, mu beside the mixer's up and output; their
        // reads only of a weight named by @ (the indexer's, 1, in an attention layer).
        let mixer_marks = [("md", 2usize), ("mu", mixer.len())];
        let mut mixer_added = 0;
        for (place, at) in mixer_marks {
            let Some(&(_, mb, Some(from))) = fetch_plan.iter().find(|(p, _, _)| *p == place) else { continue };
            if fetched[from].is_none() {
                continue;
            }
            let mut c = (from, 0);
            let jobs = fetch_many(&fetched[..from + 1], &mut c, mb, place);
            for j in jobs {
                mixer.insert(at + mixer_added, j);
                mixer_added += 1;
            }
        }
        for (place, at, first) in marks {
            let Some(&(_, mb, from)) = fetch_plan.iter().find(|(p, _, _)| p == place) else { continue };
            let list = match from {
                Some(from) if fetched[from].is_none() => continue,
                Some(from) => {
                    cursor = (from, 0);
                    &fetched[..from + 1]
                }
                None if cursor.0 < first => {
                    cursor = (first, 0);
                    &fetched[..]
                }
                None => &fetched[..],
            };
            for j in fetch_many(list, &mut cursor, mb, place) {
                rest.insert(at + added, j);
                added += 1;
            }
        }
        layers.push([mixer, rest, vram]);
    }
    // vx: beside each layer's VRAM experts' gate and up, the next layer's first MB of weights (its
    // mixer's down and up products).
    if let Some(&(_, mb, _)) = fetch_plan.iter().find(|(p, _, _)| p == "vx") {
        for l in 0..s.layers - 1 {
            let next: Vec<Option<Buffer>> = reads[l + 1].iter().take(2).cloned().map(Some).collect();
            let jobs = fetch_many(&next, &mut (0, 0), mb, "vx");
            for (i, j) in jobs.into_iter().enumerate() {
                layers[l][2].insert(4 + i, j);
            }
        }
    }
    let out_norm = floats(s.dd(), 0.5, 1.5, next());
    let (odown, oup) = (quant(mixed_bytes(s.low, s.dd()), next()), quant(mixed_bytes(s.dd(), s.low), next()));
    let w_output = quant(q8_bytes(VOCAB, s.d), next());
    let (logits_buffer, h_out) = (gpu.storage(VOCAB as u64 * 4), gpu.storage(s.d as u64 * 4));
    let last: Vec<(Buffer, Buffer, u64)> = [(&x, s.dd()), (&fsh, s.d), (&route_out, s.experts + 1), (&moe_gpu, s.d), (&cpu_in, s.d), (&w_ffn, INJECT)].iter().map(|&(from, count)| (from.clone(), gpu.storage(count as u64 * 4), count as u64 * 4)).collect();
    let [x1, fsh1, route1, moe1, cpu1, w1] = [0, 1, 2, 3, 4, 5].map(|i| &last[i].1);
    let output = [
        vec![job("output: write-back, norm", after_moe, &[x1, fsh1, route1, moe1, cpu1, w1, &out_norm, &n], streams, Per::Y, x_bytes), prod(&format!("output: hc down {mixed_name} {}x{}", s.low, s.dd()), out_down, &odown, &n, &c)],
        mixer_jobs(fused_out, "output: ", up_iq4, lowrank_out, 0, &oup, &c, &a, &w_attn, &g_up, &n, &h_out),
        vec![prod(&format!("output: logits Q8_0 {VOCAB}x{}", s.d), logits, &w_output, &h_out, &logits_buffer)],
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<Job>>();
    let (x_host, _) = gpu.host((max * (s.d * 4 + 12 * s.used)) as u64, true);
    let (cpu_host, _) = gpu.host((max * s.d * 4) as u64, false);
    let (start_host, _) = gpu.host((max * 2 * s.d * 4) as u64, false);
    let logits_staging = gpu.staging(VOCAB as u64 * 4);
    let events = (0..s.layers).map(|_| [gpu.event(), gpu.event()]).collect();
    gpu.wait();
    eprintln!("built in {:.1} s: random weights in {}'s shapes, keys and values for {ctx} positions, runs of up to {max}, {in_vram} of the {} picks in VRAM", t0.elapsed().as_secs_f64(), s.name, s.used);
    drop(next);
    Model { gpu, pipes, layers, output, last, params, hm, picked, cpu_in, ple_in, x_host, cpu_host, start_host, logits_buffer, logits_staging, events, reads }
}
