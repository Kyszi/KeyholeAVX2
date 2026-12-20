//! The attention of a long piece on a real read's numbers (`kbench attn DIR [ROUNDS] [FORMS...]`): the last
//! sparse-attention layer's rows of a read's last piece and that layer's keys and values, as `engine run` leaves
//! them with KEYHOLE_DUMP_ATTN=DIR, through each form of the kernel: its time on the GPU's clock and its words
//! against the engine's own output. Also how much the piece's positions share the blocks the indexer chose.

use crate::step::timed;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use std::path::Path;
use wgpu::{Buffer, BufferUsages};

/// Words of the first `n` of a buffer, read back.
fn words(gpu: &Gpu, buffer: &Buffer, n: usize) -> Vec<u32> {
    let bytes = (n * 4) as u64;
    let staging = gpu.staging(bytes);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
    gpu.queue.submit([enc.finish()]);
    let mut out = vec![];
    gpu.read(&[&staging], |_, back| out = back.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect());
    out
}

/// A kernel's form by name: its source and its grid for a run of `count` positions.
fn form(name: &str, g: usize, most: usize, kv: usize, count: usize) -> Option<(String, [u32; 3])> {
    // FORM+CUT...: the form with parts taken out after it (to time the rest; wrong numbers): cut_scores, cut_values,
    // noload (the scores' keys read once, not a dimension at a time), noq (the queries likewise).
    if let Some((first, cuts)) = name.split_once('+') {
        let (mut source, grid) = form(first, g, most, kv, count)?;
        for cut in cuts.split('+') {
            source = match cut {
                "cut_scores" => source.replace("for (var k = 0u; k < D4; k++) {", "for (var k = 0u; k < pp.slot; k++) {"),
                "cut_values" => source.replace("for (; i + 7u * s < m; i += 8u * s) {", "for (; i + 7u * s < pp.slot; i += 8u * s) {").replace("for (; i < m; i += s) {", "for (; i < pp.slot; i += s) {"),
                "noload" => source.replace("let key = key4(kv, i, k);", "let key = key4(kv, i, 0u);"),
                // The keys laid out by blocks of four positions, a block's four keys' same four dimensions side by
                // side: [block][key head][D4][4] (kbench converts the dump's keys so for this form).
                "blk" => source.replace("    return keys[kv + i * KV * D4 + k];", "    return keys[((i / 4u) * KV * D4 + kv + k) * 4u + i % 4u];"),
                "noq" => source.replace("dot(qs[0u * D4 + k], key)", "dot(qs[0u * D4], key)").replace("dot(qs[1u * D4 + k], key)", "dot(qs[1u * D4], key)").replace("dot(qs[2u * D4 + k], key)", "dot(qs[2u * D4], key)").replace("dot(qs[3u * D4 + k], key)", "dot(qs[3u * D4], key)").replace("dot(qs[4u * D4 + k], key)", "dot(qs[4u * D4], key)").replace("dot(qs[5u * D4 + k], key)", "dot(qs[5u * D4], key)").replace("dot(qs[6u * D4 + k], key)", "dot(qs[6u * D4], key)").replace("dot(qs[7u * D4 + k], key)", "dot(qs[7u * D4], key)"),
                _ => return None,
            };
        }
        return Some((source, grid));
    }
    let group = k::attend_group(g, most);
    let by_group = [kv as u32, count as u32, 1];
    match name {
        "group" => Some((group, by_group)),
        // The queries read from their buffer at an address the same in every thread, not through workgroup memory.
        "sq" => {
            let source = group.replace("    let kv = g * D4; // the heads' key and value at position 0\n", "    let kv = g * D4; // the heads' key and value at position 0\n    let qb = (at * HEADS + g * G) * D4;\n").replace("dot(qs[", "dot(q[qb + ");
            Some((source, by_group))
        }
        // vN: the values asked for N at a time where ATTEND_GROUP asks for eight (the same adds in the same order).
        _ if name.starts_with('v') && name[1..].parse::<usize>().is_ok() => Some((values_by(&group, g, name[1..].parse().ok()?), by_group)),
        // A thread's first eight positions' scores side by side, the queries read once a dimension for all of them.
        // cSxC (qSxC): S keys side by side, read C vec4 at a time, the queries out of workgroup memory (their buffer).
        _ if (name.starts_with('c') || name.starts_with('q')) && name.contains('x') => {
            let (side, chunk) = name[1..].split_once('x')?;
            Some((scores_chunked(&group, g, most, side.parse().ok()?, chunk.parse().ok()?, name.starts_with('q')), by_group))
        }
        "s8" | "s4" | "s2" | "s1" | "q8" | "q4" | "q2" | "q1" => Some((scores_side_by_side(&group, g, most, name[1..].parse().unwrap(), name.starts_with('q')), by_group)),
        // Parts cut out, to time the rest (wrong numbers): the scores' sums, the values' sums.
        "cut_scores" => Some((group.replace("for (var k = 0u; k < D4; k++) {", "for (var k = 0u; k < pp.slot; k++) {"), by_group)),
        "cut_values" => Some((group.replace("for (; i + 7u * s < m; i += 8u * s) {", "for (; i + 7u * s < pp.slot; i += 8u * s) {").replace("for (; i < m; i += s) {", "for (; i < pp.slot; i += s) {"), by_group)),
        _ => None,
    }
}

pub fn attn(dir: &Path, rounds: usize, forms: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let pool = gpu.stamps(2);
    let meta = std::fs::read_to_string(dir.join("meta.txt")).expect("the dump's meta.txt");
    let field = |name: &str| meta.lines().find_map(|l| l.strip_prefix(name)?.trim().parse::<usize>().ok()).unwrap_or_else(|| panic!("meta.txt: no {name}"));
    let (pos, count, key_bytes) = (field("pos "), field("count "), field("key_bytes "));
    let (heads, kv, budget, dim) = (16usize, 2usize, 512usize, 256usize);
    assert_eq!(key_bytes, kv * dim * 4, "keys in 32 bits");
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let chosen_bytes = read("chosen.bin");
    let chosen: Vec<u32> = chosen_bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let want: Vec<u32> = read("att.bin").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).take(count * heads * dim).collect();
    println!("a piece of {count} positions from {pos}; keys and values of {} positions", read("keys.bin").len() / key_bytes);

    // How much the positions share their blocks: for tiles of T positions, the blocks of their union, against the
    // 512 a position reads.
    let blocks_of = |t: usize| &chosen[t * budget..(t + 1) * budget];
    let sorted = (0..count).all(|t| blocks_of(t).windows(2).all(|w| w[0] < w[1]));
    let mut line = format!("  each position's blocks in ascending order: {sorted}; the union of a tile's blocks, a mean over the piece's tiles, by positions a tile:");
    for tile in [1usize, 2, 4, 8, 16, 32, 64, 128, 256] {
        let (mut sum, mut tiles) = (0usize, 0usize);
        for first in (0..count).step_by(tile) {
            let mut all: Vec<u32> = (first..(first + tile).min(count)).flat_map(|t| blocks_of(t).iter().copied()).collect();
            (all.sort(), all.dedup());
            sum += all.len();
            tiles += 1;
        }
        line += &format!(" {tile}: {:.0}", sum as f64 / tiles as f64);
    }
    println!("{line}");
    // Of a position's blocks, the share its neighbour d positions on chose too.
    let mut line = "  the share of a position's blocks that the position d after it chose too, by d:".to_string();
    for d in [1usize, 2, 4, 8, 16, 64, 256, 1024] {
        if d >= count {
            break;
        }
        let shared: usize = (0..count - d).map(|t| blocks_of(t).iter().filter(|b| blocks_of(t + d).binary_search(b).is_ok()).count()).sum();
        line += &format!(" {d}: {:.3}", shared as f64 / ((count - d) * budget) as f64);
    }
    println!("{line}");

    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(pos, count));
    let (q, keys, values, qkv, chosen_buffer) = (gpu.weights(&read("q.bin")), gpu.weights(&read("keys.bin")), gpu.weights(&read("values.bin")), gpu.weights(&read("qkv.bin")), gpu.weights(&chosen_bytes));
    let att = gpu.storage((count * heads * dim * 4) as u64);
    let constants = [("HEADS", heads as f64), ("KV", kv as f64), ("BUDGET", budget as f64)];
    let names: Vec<String> = if forms.is_empty() { vec!["group".into(), "sq".into()] } else { forms.to_vec() };
    // FORM@same: every position reading the first one's blocks, the most the card's caches can share (not the
    // engine's words).
    let same: Vec<u8> = (0..count).flat_map(|_| chosen_bytes[..budget * 4].iter().copied()).collect();
    let same = gpu.weights(&same);
    // FORM~16: the keys and values in 16 bits (KEYHOLE_KV16's kernels; for their time alone: not the engine's words).
    let half = |b: &[u8]| -> Vec<u8> {
        b.chunks_exact(4).flat_map(|w| f16(f32::from_le_bytes(w.try_into().unwrap())).to_le_bytes()).collect()
    };
    let mut halves: Option<(Buffer, Buffer)> = None;
    let mut blocked: Option<Buffer> = None;
    for name in &names {
        let (name, kv16) = match name.strip_suffix("~16") {
            Some(name) => (name.to_string(), true),
            None => (name.clone(), false),
        };
        let blk_keys;
        let keys = if name.contains("+blk") {
            blk_keys = blocked.get_or_insert_with(|| gpu.weights(&by_blocks(&read("keys.bin"), kv * dim * 4 / 16))).clone();
            &blk_keys
        } else {
            &keys
        };
        let (keys, values) = match kv16 {
            false => (keys, &values),
            true => {
                let h = halves.get_or_insert_with(|| (gpu.weights(&half(&read("keys.bin"))), gpu.weights(&half(&read("values.bin")))));
                (&h.0, &h.1)
            }
        };
        let (name, chosen_buffer) = match name.strip_suffix("@same") {
            Some(name) => (name, &same),
            None => (name.as_str(), &chosen_buffer),
        };
        let Some((source, grid)) = form(name, heads / kv, 4 * budget + 3, kv, count) else {
            println!("  {name}: no such form");
            continue;
        };
        let source = if kv16 { k::kv16(source) } else { source };
        if let Some(dir) = std::env::var_os("KBENCH_SOURCE") {
            std::fs::write(Path::new(&dir).join(format!("{name}{}.wgsl", if kv16 { "-16" } else { "" })), &source).expect("writing the source");
        }
        let pipe = gpu.kernel(&source, &constants);
        let bind = gpu.bind(&pipe, &[&params, &q, keys, values, &qkv, &att, chosen_buffer]);
        let run = |runs: usize| {
            timed(&gpu, pool, runs, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
            })
        };
        gpu.queue.write_buffer(&att, 0, &vec![0u8; count * heads * dim * 4]);
        run(1);
        let got = words(&gpu, &att, count * heads * dim);
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        let (best, median) = run(rounds);
        let name = format!("{name}{}", if kv16 { "~16" } else { "" });
        println!("  {name:<12} {:>8.3} ms best, {:>8.3} median of {rounds}; {:.2} us a position; {differ} of {} words differ from the engine's", best * 1e3, median * 1e3, median * 1e6 / count as f64, got.len());
    }
}

/// An f32 as the nearest f16's bits (ties to even), for timing alone; subnormals flushed to zero.
fn f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if e <= 0 {
        return sign;
    }
    if e >= 31 {
        return sign | 0x7c00;
    }
    let m = b & 0x7f_ffff;
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rest = m & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

/// ATTEND_GROUP with its scores computed, where a thread's first eight positions are all positions the query
/// reads (a piece past the indexer's budget), `side` of them at a time: each dimension's four queries of a head
/// read once for those keys, out of workgroup memory or (`scalar`) from their buffer at an address the same in
/// every thread. Each score is the same chain of fused multiply-adds as the driver makes of ATT_SCORE's
/// `acc += dot(q, key)` (y, x, z, w in that order, kbench isa attend_group).
fn scores_side_by_side(group: &str, g: usize, most: usize, side: usize, scalar: bool) -> String {
    let slots = most.div_ceil(256);
    assert!(slots <= 9 && 8 % side == 0);
    let start = group.find("    var top0 = -3.0e38;\n").expect("the scores' start");
    let end = group.find("    // Every head's maximum, then every head's sum").expect("the scores' end");
    let old = &group[start..end];
    let heads = |f: &dyn Fn(usize) -> String| (0..g).map(f).collect::<String>();
    let decl_end = old.find("    if (lane + 0u * WIDE < n) {").expect("the first slot");
    let (decls, per_slot) = (&old[..decl_end], &old[decl_end..]);
    let mut fast = String::from("    if (n >= 8u * WIDE) {\n");
    if scalar {
        fast += "        let qb = (at * HEADS + g * G) * D4;\n";
    }
    for first in (0..8).step_by(side) {
        let these = |f: &dyn Fn(usize) -> String| (first..first + side).map(f).collect::<String>();
        fast += &these(&|j| format!("        let i{j} = place(at, lane + {j}u * WIDE, sparse, blocks);\n"));
        fast += "        for (var k = 0u; k < D4; k++) {\n";
        fast += &these(&|j| format!("            let key{j} = key4(kv, i{j}, k);\n"));
        let q = |h: usize| if scalar { format!("q[qb + {h}u * D4 + k]") } else { format!("qs[{h}u * D4 + k]") };
        fast += &heads(&|h| format!("            let q{h} = {};\n{}", q(h), these(&|j| format!("            k{h}_{j} = fma(q{h}.w, key{j}.w, fma(q{h}.z, key{j}.z, fma(q{h}.x, key{j}.x, fma(q{h}.y, key{j}.y, k{h}_{j}))));\n"))));
        fast += "        }\n";
    }
    fast += &(0..8).map(|j| heads(&|h| format!("        k{h}_{j} = k{h}_{j} / 16.0;\n        top{h} = max(top{h}, k{h}_{j});\n"))).collect::<String>();
    // The slots past the eighth as before.
    let ninth = per_slot.find("    if (lane + 8u * WIDE < n) {").map_or(String::new(), |at| per_slot[at..].to_string());
    fast += &ninth.replace("\n    ", "\n        ").replacen("    if", "        if", 1);
    fast += "    } else {\n";
    fast += &per_slot.replace("\n    ", "\n        ").replacen("    if", "        if", 1);
    fast += "    }\n";
    format!("{}{decls}{fast}{}", &group[..start], &group[end..])
}

/// `scores_side_by_side` with each key read `chunk` vec4 at a time, all asked for before the multiply-adds of
/// those dimensions: the keys' cache lines are used while they are in the card's first cache.
fn scores_chunked(group: &str, g: usize, most: usize, side: usize, chunk: usize, scalar: bool) -> String {
    let slots = most.div_ceil(256);
    assert!(slots <= 9 && 8 % side == 0 && 64 % chunk == 0);
    let start = group.find("    var top0 = -3.0e38;\n").expect("the scores' start");
    let end = group.find("    // Every head's maximum, then every head's sum").expect("the scores' end");
    let old = &group[start..end];
    let heads = |f: &dyn Fn(usize) -> String| (0..g).map(f).collect::<String>();
    let decl_end = old.find("    if (lane + 0u * WIDE < n) {").expect("the first slot");
    let (decls, per_slot) = (&old[..decl_end], &old[decl_end..]);
    let mut fast = String::from("    if (n >= 8u * WIDE) {\n");
    if scalar {
        fast += "        let qb = (at * HEADS + g * G) * D4;\n";
    }
    for first in (0..8).step_by(side) {
        let these = |f: &dyn Fn(usize) -> String| (first..first + side).map(f).collect::<String>();
        let parts = |f: &dyn Fn(usize) -> String| (0..chunk).map(f).collect::<String>();
        fast += &these(&|j| format!("        let i{j} = place(at, lane + {j}u * WIDE, sparse, blocks);\n"));
        fast += &format!("        for (var c = 0u; c < D4; c += {chunk}u) {{\n");
        fast += &these(&|j| parts(&|e| format!("            let key{j}_{e} = key4(kv, i{j}, c + {e}u);\n")));
        for e in 0..chunk {
            let q = |h: usize| if scalar { format!("q[qb + {h}u * D4 + c + {e}u]") } else { format!("qs[{h}u * D4 + c + {e}u]") };
            fast += &heads(&|h| format!("            let q{h}_{e} = {};\n{}", q(h), these(&|j| format!("            k{h}_{j} = fma(q{h}_{e}.w, key{j}_{e}.w, fma(q{h}_{e}.z, key{j}_{e}.z, fma(q{h}_{e}.x, key{j}_{e}.x, fma(q{h}_{e}.y, key{j}_{e}.y, k{h}_{j}))));\n"))));
        }
        fast += "        }\n";
    }
    fast += &(0..8).map(|j| heads(&|h| format!("        k{h}_{j} = k{h}_{j} / 16.0;\n        top{h} = max(top{h}, k{h}_{j});\n"))).collect::<String>();
    let ninth = per_slot.find("    if (lane + 8u * WIDE < n) {").map_or(String::new(), |at| per_slot[at..].to_string());
    fast += &ninth.replace("\n    ", "\n        ").replacen("    if", "        if", 1);
    fast += "    } else {\n";
    fast += &per_slot.replace("\n    ", "\n        ").replacen("    if", "        if", 1);
    fast += "    }\n";
    format!("{}{decls}{fast}{}", &group[..start], &group[end..])
}

/// Keys of [position][row of `vec4s` 16-byte parts] laid out as [block of four positions][part][position in the
/// block]: a block's four keys' same part side by side.
fn by_blocks(keys: &[u8], vec4s: usize) -> Vec<u8> {
    let row = vec4s * 16;
    let positions = keys.len() / row;
    let mut out = vec![0u8; positions.div_ceil(4) * 4 * row];
    for p in 0..positions {
        for e in 0..vec4s {
            let to = ((p / 4 * vec4s + e) * 4 + p % 4) * 16;
            out[to..to + 16].copy_from_slice(&keys[p * row + e * 16..][..16]);
        }
    }
    out
}

/// ATTEND_GROUP with each chunk's values asked for `n` at a time (8 as built): every head's sum still adds the
/// thread's positions i, i + s, i + 2 s, ... in order, so the words are the same.
fn values_by(group: &str, g: usize, n: usize) -> String {
    let head = "        for (; i + 7u * s < m; i += 8u * s) {\n";
    let mut out = String::new();
    let mut rest = group;
    while let Some(at) = rest.find(head) {
        out += &rest[..at];
        let body = &rest[at + head.len()..];
        let end = body.find("        }\n        for (; i < m; i += s) {\n").expect("the eight's loop ends before the rest's");
        out += &format!("        for (; i + {}u * s < m; i += {n}u * s) {{\n", n - 1);
        out += &(0..n).map(|e| format!("                let v{e} = values[kv + whence[i + {e}u * s] * KV * D4 + d];\n")).collect::<String>();
        for e in 0..n {
            out += &(0..g).map(|h| format!("                acc{h} += numer[{h}u * 256u + i + {e}u * s] * v{e};\n")).collect::<String>();
        }
        rest = &body[end..];
    }
    out + rest
}

/// The scores of a long piece's attention by a thread a key: a workgroup of `wide` threads takes `wide` of the positions
/// a query reads, for one position and the G query heads of one key head, each thread one key and the G heads' sums over
/// it, ATT_SCORE's `acc += dot(q, key)` a dimension after another, `unroll` of them asked for at a time. The queries'
/// addresses are the same in every thread. A position past the last a query reads is computed as the last, not written.
/// Dispatch (ceil(MOST / wide), count, KV).
pub fn scores_by_key(g: usize, unroll: usize, wide: usize) -> String {
    let heads = |f: &dyn Fn(usize) -> String| (0..g).map(f).collect::<String>();
    let parts = |f: &dyn Fn(usize) -> String| (0..unroll).map(f).collect::<String>();
    let mut body = heads(&|h| format!("    var acc{h} = 0.0;\n"));
    body += &format!("    for (var k = 0u; k < D4; k += {unroll}u) {{\n");
    body += &parts(&|e| format!("        let key{e} = keys[kb + k + {e}u];\n"));
    // A dimension's queries asked for right before the sums that take them: asked for all at once, they are more
    // than the scalar registers hold, and the driver keeps them in the lanes of vector registers meanwhile.
    body += &parts(&|e| heads(&|h| format!("        let q{h}_{e} = q[qb + {h}u * D4 + k + {e}u];\n")) + &heads(&|h| format!("        acc{h} += dot(q{h}_{e}, key{e});\n")));
    body += "    }\n    if (idx < n) {\n";
    body += &heads(&|h| format!("        scores[(at * HEADS + g * G + {h}u) * MOST + idx] = acc{h} / 16.0;\n"));
    body += "    }\n";
    format!(
        "{}
override HEADS: u32;
override KV: u32;
override BUDGET: u32;   // complete blocks of 4 the indexer keeps
const D4 = 64u;   // a head's 256 dims, four at a time
const G = {g}u;         // query heads a key head serves
const WIDE = {wide}u;
override MOST: u32 = 4u * BUDGET + 3u;   // positions a query reads at most

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [position][HEADS][DIM]
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;       // [position in the context][KV][DIM]
@group(0) @binding(3) var<storage, read> chosen: array<u32>;           // [position][BUDGET]
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;     // [position][HEADS][MOST]

fn place(at: u32, i: u32, sparse: bool, blocks: u32) -> u32 {{
    if (!sparse) {{
        return i;
    }}
    if (i < 4u * BUDGET) {{
        return 4u * chosen[at * BUDGET + i / 4u] + i % 4u;
    }}
    return 4u * blocks + i - 4u * BUDGET;
}}

@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let g = group.z; // the key head
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u; // complete blocks the position sees
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let idx = group.x * WIDE + lane;
    let i = place(at, min(idx, n - 1u), sparse, blocks);
    let kb = g * D4 + i * KV * D4;
    let qb = (at * HEADS + g * G) * D4;
{body}}}
",
        k::POS
    )
}

/// kbench attnscores DIR [ROUNDS] [FORMS...]: the scores alone of a long piece's attention, on the rows of `attn`'s
/// dump, into a buffer of [position][head][MOST]: `each` (ATT_SCORES, a thread a score, the short runs' kernel), and
/// `keyUxW` (`scores_by_key`, a thread a key, U dimensions asked for at a time, workgroups of W threads). Each form's
/// time on the GPU's clock, and its words against the first form's.
pub fn scores(dir: &Path, rounds: usize, forms: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let pool = gpu.stamps(2);
    let meta = std::fs::read_to_string(dir.join("meta.txt")).expect("the dump's meta.txt");
    let field = |name: &str| meta.lines().find_map(|l| l.strip_prefix(name)?.trim().parse::<usize>().ok()).unwrap_or_else(|| panic!("meta.txt: no {name}"));
    let (pos, count) = (field("pos "), field("count "));
    let (heads, kv, budget) = (16usize, 2usize, 512usize);
    let most = 4 * budget + 3;
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(pos, count));
    let (q, keys, chosen) = (gpu.weights(&read("q.bin")), gpu.weights(&read("keys.bin")), gpu.weights(&read("chosen.bin")));
    let words_n = count * heads * most;
    let scores = gpu.storage((words_n * 4) as u64);
    let constants = [("HEADS", heads as f64), ("KV", kv as f64), ("BUDGET", budget as f64)];
    let names: Vec<String> = if forms.is_empty() { vec!["each".into(), "key2x256".into()] } else { forms.to_vec() };
    println!("a piece of {count} positions from {pos}: the scores of {heads} heads over {most} positions at most, {:.1} MB", words_n as f64 * 4.0 / 1e6);
    let mut first: Option<Vec<u32>> = None;
    for name in &names {
        let (source, grid) = match name.as_str() {
            "each" => (k::attend_scores(), [k::attend_groups(heads, kv, budget) as u32, count as u32, kv as u32]),
            _ => {
                let Some((u, w)) = name.strip_prefix("key").and_then(|v| v.split_once('x')) else {
                    println!("  {name}: no such form");
                    continue;
                };
                let (u, w): (usize, usize) = (u.parse().expect("dimensions at a time"), w.parse().expect("a workgroup's threads"));
                (scores_by_key(heads / kv, u, w), [most.div_ceil(w) as u32, count as u32, kv as u32])
            }
        };
        if let Some(dir) = std::env::var_os("KBENCH_SOURCE") {
            std::fs::write(Path::new(&dir).join(format!("scores-{name}.wgsl")), &source).expect("writing the source");
        }
        let pipe = gpu.kernel(&source, &constants);
        let bind = gpu.bind(&pipe, &[&params, &q, &keys, &chosen, &scores]);
        let run = |runs: usize| {
            timed(&gpu, pool, runs, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
            })
        };
        gpu.queue.write_buffer(&scores, 0, &vec![0u8; words_n * 4]);
        run(1);
        let got = words(&gpu, &scores, words_n);
        let differ = match &first {
            Some(first) => got.iter().zip(first).filter(|(a, b)| a != b).count(),
            None => 0,
        };
        let (best, median) = run(rounds);
        println!("  {name:<12} {:>8.3} ms best, {:>8.3} median of {rounds}; {:.2} us a position; {differ} of {} words differ from the first form's", best * 1e3, median * 1e3, median * 1e6 / count as f64, got.len());
        first.get_or_insert(got);
    }
}
