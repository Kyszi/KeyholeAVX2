//! The indexer's scores for a long run, a batch's piece of hundreds of positions: every word as
//! IDX_SCORES (indexer.rs) writes it, for a fraction of its reads and its workgroups.

use super::{DOT4, POS};

/// Blocks a workgroup of IDX_SCORES_LONG takes, a thread each.
pub const LONG_WG: usize = 64;
/// Positions of the run a workgroup of IDX_SCORES_LONG takes: its dispatch is
/// (ROW / LONG_WG, count / LONG_PER rounded up).
pub const LONG_PER: usize = 64;

/// The indexer's scores (section 7) as IDX_SCORES computes them, for a run of many positions.
/// IDX_SCORES takes a tile of 32 blocks for 4 positions of the run, dispatched (ROW / 32,
/// count): for a piece of 1,024 positions in a context of 262,144 that is two million
/// workgroups, nearly all of which return at once, and each pooled key is read 256 times and
/// every multiply-add reads a key's vec4 out of workgroup memory. Here a thread takes one block
/// and holds its key (32 vec4) in registers for LONG_PER positions; each position's 4 heads of
/// queries are read at an address that is the same in every thread, so the card serves them
/// once a wave, and the multiply-adds read nothing else. Each head's sum is the same chain of
/// DOT4 over the head's 32 vec4 in the same order, and the 4 heads' max(0, .) are added in
/// IDX_SCORES's order: every word it writes is IDX_SCORES's. A position that sees no more
/// complete blocks than BUDGET, and a block it does not see, are left alone, as there.
///
/// The heads' chains are computed from the last head to the first. Written from the first, the
/// card's compiler added the four heads' max(0, .) from the last (as m3 + m2 + m1 + m0, where
/// IDX_SCORES adds m0 + m1 + m2 + m3): 7% of the words were one to three units in the last
/// place from IDX_SCORES's, the same with the four chains side by side, with the queries read
/// through workgroup memory, and with the four max(0, .) named from the last first or added
/// from the last in the source. Computed from the last head, the words are IDX_SCORES's.
///
/// A piece of 1,024 positions, ms a layer after 256 MiB of other reads (`kbench indexerlong`),
/// at positions 4,096, 65,536, 131,072, 196,608 and 261,120 of a context of 262,144:
/// IDX_SCORES 4.76, 9.03, 13.40, 17.90, 21.83; this kernel 0.25, 1.28, 2.30, 2.96, 4.40 (7 to
/// 9 T multiply-adds a second). IDX_SCORES's own lines with its tile of keys read once for 64
/// positions, 4 at a time, gave its words at 0.40, 4.49, 8.86, 13.27, 17.60 (the reads of
/// workgroup memory bound it), and the queries read through workgroup memory 0.41, 2.43, 4.64,
/// 6.90, 9.02.
///
/// Dispatch (ROW / LONG_WG, count / LONG_PER rounded up).
const IDX_SCORES_LONG: &str = r#"
override BUDGET: u32;
override ROW: u32;     // blocks a row of `scores` holds, a multiple of 64
const WG = 64u;        // blocks a workgroup takes, a thread each (LONG_WG)
const PER = 64u;       // positions of the run it takes (LONG_PER)

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> iq: array<vec4<f32>>;       // [position][4][DIM]
@group(0) @binding(2) var<storage, read> pooled: array<vec4<f32>>;   // [block][DIM]
@group(0) @binding(3) var<storage, read_write> scores: array<u32>;   // [position][ROW]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = group.y * PER;
    let end = min(first + PER, pp.count);
    let tile = group.x * WG;
    let seen = (pp.pos + end) / 4u; // complete blocks the last of the workgroup's positions sees
    if (first >= end || seen <= BUDGET || tile >= seen) {
        return;
    }
    let b = tile + lane;
    // The thread's key; past the last block seen, the last one again, unused.
    let kb = min(b, seen - 1u) * 32u;
KEYS
    for (var at = first; at < end; at++) {
        let blocks = (pp.pos + at + 1u) / 4u;
        if (blocks > BUDGET && tile < blocks) {
            let q = at * 128u;
            var d0 = 0.0;
            var d1 = 0.0;
            var d2 = 0.0;
            var d3 = 0.0;
CHAINS
            if (b < blocks) {
                let s = max(d0, 0.0) + max(d1, 0.0) + max(d2, 0.0) + max(d3, 0.0);
                scores[at * ROW + b] = bitcast<u32>(s / sqrt(128.0)) & 0x7fffffffu; // a score of -0 as 0
            }
        }
    }
}
"#;

/// IDX_SCORES_LONG for a step or a short run: `per` positions a workgroup, one after another, and its grid turned: the
/// run's positions over `per` in x, the tiles of blocks in y, so that the workgroups of one tile run side by side and only
/// the first reads its keys from memory. Dispatch (count / `per` rounded up, ROW / LONG_WG).
///
/// Its words are IDX_SCORES's (`kbench indexerlong` with KBENCH_LONG=p1, runs of 1, 2, 4 and 8 at five places of a context
/// of 262,144). An RX 7900 GRE, us a layer with the keys read from memory, at 65,536, 131,072 and 261,120 positions: a run
/// of 4 28, 44 and 75 with one position a workgroup, for IDX_SCORES's 42, 60 and 91, whose multiply-adds read keys and
/// queries out of workgroup memory; a run of 8 29, 45 and 80 for 77, 108 and 174, which reads the keys twice, once for
/// each four positions; of 2 24, 41 and 72 for 29, 43 and 72; a step 24, 38 and 68 for 22, 36 and 65, and keeps IDX_SCORES.
pub fn idx_scores_short(per: usize) -> String {
    let swaps = [("const PER = 64u;", format!("const PER = {per}u;")), ("let first = group.y * PER;", "let first = group.x * PER;".into()), ("let tile = group.x * WG;", "let tile = group.y * WG;".into())];
    swaps.iter().fold(idx_scores_long(), |source, (from, to)| super::swap(&source, from, to))
}

/// IDX_SCORES_LONG with its key loads and its chains written out, so that the key stays in
/// registers: the last head's chain first.
pub fn idx_scores_long() -> String {
    let keys: String = (0..32).map(|k| format!("    let k{k} = pooled[kb + {k}u];\n")).collect();
    let chains: String = (0..4).rev().flat_map(|g| (0..32).map(move |k| (g, k))).map(|(g, k)| format!("            d{g} = dot4(iq[q + {}u], k{k}, d{g});\n", 32 * g + k)).collect();
    [POS, DOT4, &IDX_SCORES_LONG.replace("KEYS\n", &keys).replace("CHAINS\n", &chains)].concat()
}
