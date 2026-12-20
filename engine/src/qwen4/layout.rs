//! The layout of VRAM: what the load leaves free (`spare`), the model's dimensions (`Dims`),
//! the rows a context takes, what goes beside the experts, and the slots of the shared
//! buffers that the keys reach into.

use super::*;

/// VRAM left free beside the engine: room for the desktop to grow, and
/// for what the allocator rounds up. More than the budget, and Windows moves memory out to RAM.
pub(super) const MARGIN: f64 = 0.5e9;

/// The VRAM the load leaves free beside the engine: MARGIN, or KEYHOLE_SPARE_GB in the
/// environment (in GB of 1e9 bytes), for a PC where another program takes GPU memory while the
/// engine runs (results/qwen-vram.md). Each GB more is a GB of experts fewer in VRAM.
pub(super) fn spare() -> f64 {
    std::env::var("KEYHOLE_SPARE_GB").ok().and_then(|v| v.parse::<f64>().ok()).filter(|gb| gb.is_finite() && *gb >= 0.0).map_or(MARGIN, |gb| gb * 1e9)
}

/// The slots of a shared buffer, of `one` bytes each, that the keys of the first `positions`
/// of a context of `ctx` reach into, at `key_bytes` a position (`Qwen4::first`).
pub(super) fn reach(positions: usize, ctx: usize, key_bytes: usize, one: usize) -> usize {
    (positions.min(ctx) * key_bytes).div_ceil(one)
}

/// The positions the drafting head's keys and values reach in a context of `positions`
/// (`Qwen4::head_room`): its draft steps file theirs past a run's, as many as a pass drafts at
/// most (draft.rs, `head_run` at `pos + drafts.len()`, and a chain's steps behind it), so the
/// room counts twice SHORT more.
pub(super) fn head_reach(positions: usize) -> usize {
    positions + 2 * SHORT
}

/// Which layers, of `held` experts in VRAM each, one of the head's buffers holds (`Qwen4::head_room`):
/// whole layers, those with fewest first, as many as fit its `room` slots. The context takes its
/// slots as it grows, and a layer with few experts in VRAM is one whose picks few take, so its
/// least used experts, which leave first, cost it the least. (With `lenders`' choice, the most
/// experts that fit, the head's buffers took two layers of some 114 each, the ones whose picks
/// spread widest; at 99,820 positions they held 73 each, and VRAM's share of a reply's picks was
/// 85.1% for 85.5% without them, with 139 experts more in VRAM.)
pub(super) fn fewest(held: &[usize], room: usize) -> Vec<bool> {
    let mut order: Vec<usize> = (0..held.len()).filter(|&l| held[l] > 0).collect();
    order.sort_by_key(|&l| (held[l], l));
    let (mut chosen, mut sum) = (vec![false; held.len()], 0);
    for l in order {
        if sum + held[l] > room {
            break;
        }
        (chosen[l], sum) = (true, sum + held[l]);
    }
    chosen
}

/// The first slot of `own` bytes in a shared buffer that lies past the keys' room of `first`
/// slots of `one` bytes (`Qwen4::first`, which counts in slots of the largest expert, `one`):
/// where a buffer whose slots are smaller (`slot_sizes`) has its first expert.
pub(super) fn below(first: usize, one: usize, own: usize) -> usize {
    (first * one).div_ceil(own)
}

/// The bytes of a slot of VRAM for each layer's experts (`Qwen4::ones`), from `own`, each layer's
/// expert as VRAM lays it out, and `one`, the largest of any layer's (`Store::expert_bytes`):
/// each layer's own size where layers differ (unsloth's K-quant files: UD-Q4_K_M's 1.84, 1.90 and
/// 2.30 MB), so that VRAM holds more of the smaller ones in the same bytes; `one` for every layer
/// otherwise. A shared buffer holds `layers / shared` layers, in slots of one size (`deal_by_size`),
/// so each size must have a whole number of buffers' layers: where a size has layers over (the
/// files whose packings change from layer to layer as a search placed them: ISTA-DASLab's), its
/// last ones take the slots of the next size up, which leaves the sizes above whole too. Not with
/// the batch's rows lent (`lent`, KEYHOLE_LEND), whose holes are slots of `one`. KEYHOLE_SLOTS=0:
/// `one` for every layer, as before (to compare). The kernels step from an expert to the next by
/// its layer's slot (quants.rs `kexperts`).
pub(super) fn slot_sizes(own: &[usize], one: usize, shared: usize, lent: bool) -> Vec<usize> {
    let off = std::env::var_os("KEYHOLE_SLOTS").is_some_and(|v| v == "0");
    let layers = own.len();
    let per = if shared > 0 && layers % shared == 0 { layers / shared } else { 0 };
    if off || lent || per == 0 || own.iter().all(|&size| size == one) {
        return vec![one; layers];
    }
    assert!(own.iter().all(|&size| size <= one && size % 16 == 0), "a layer's expert larger than the largest, or not of whole vec4");
    let mut ones = own.to_vec();
    let mut sizes = own.to_vec();
    (sizes.sort(), sizes.dedup());
    for pair in sizes.windows(2) {
        let class: Vec<usize> = (0..layers).filter(|&l| ones[l] == pair[0]).collect();
        class.iter().rev().take(class.len() % per).for_each(|&l| ones[l] = pair[1]);
    }
    ones
}

/// The shared buffers' layers where their slots differ in size (`slot_sizes`): each buffer gets
/// `layers / shared` layers of one size, so that its slots are of that size. `order`: the layers
/// by how many experts they hold, the fewest first. Within each size, the layer with most goes
/// beside the one with fewest, as without slots by layer (`open_with`), so that the buffers come
/// out alike; sizes in order, the smallest first. (With one size and two layers a buffer, this
/// is that dealing exactly.)
pub(super) fn deal_by_size(order: &[usize], ones: &[usize], home: &mut [usize], shared: usize) {
    let per = order.len() / shared;
    let mut sizes: Vec<usize> = ones.to_vec();
    (sizes.sort(), sizes.dedup());
    let mut dealt = vec![];
    for size in sizes {
        let class: Vec<usize> = order.iter().copied().filter(|&l| ones[l] == size).collect();
        let (mut low, mut high) = (0, class.len());
        while low < high {
            dealt.push(class[low]);
            low += 1;
            if low < high {
                high -= 1;
                dealt.push(class[high]);
            }
        }
    }
    for (i, &l) in dealt.iter().enumerate() {
        home[l] = i / per;
    }
}

/// The spare slots every shared buffer gets beside its experts (`open_with`), for them to
/// move to when the keys come: the most, up to `most`, at which the buffers together still
/// take no more than `fits` bytes. `held`: each buffer's experts; a buffer has `first` slots
/// below them, of `one` bytes each (each buffer's own: `slot_sizes`), and is as long as its
/// `keys` at least, so a slot below the keys' end costs nothing. (Priced at an expert each, a
/// pinned hot set smaller than a full context's keys got too few and left VRAM while it had
/// room: at 131,072 positions all of 180, with 4 GB free.)
pub(super) fn spare_slots(held: &[usize], first: &[usize], most: usize, keys: u64, one: &[usize], fits: f64) -> usize {
    let bytes = |spare: usize| held.iter().zip(first).zip(one).map(|((&held, &first), &one)| keys.max((first + spare + held) as u64 * one as u64)).sum::<u64>() as f64;
    (0..=most).rev().find(|&spare| bytes(spare) <= fits).unwrap_or(0)
}

/// Who leaves a shared buffer of `slots` slots and who moves, when its slots below `need` go
/// to the keys (`Qwen4::make_room`). `held`: its experts, each with its slot, the most worthy
/// first. Returns how many of them stay in VRAM, the first so many, and for each of those
/// below `need` (its place in `held`) the slot it moves to: the free ones from `need` up, among
/// them the slots of those that leave.
pub(super) fn vacate(held: &[(u32, u32)], need: u32, slots: u32) -> (usize, Vec<(usize, u32)>) {
    let stay = (slots.saturating_sub(need) as usize).min(held.len());
    let mut taken = vec![false; slots as usize];
    held[..stay].iter().filter(|h| h.1 >= need).for_each(|h| taken[h.1 as usize] = true);
    let mut free = (need..slots).filter(|&s| !taken[s as usize]);
    let moves = held[..stay].iter().enumerate().filter(|(_, h)| h.1 < need).map(|(i, _)| (i, free.next().expect("a slot for every expert that stays"))).collect();
    (stay, moves)
}

/// The experts that come back into a shared buffer of `slots` slots, each with its slot, when
/// a context starts again and the keys have `first` of them (`Qwen4::come_back`). `taken`:
/// the slots of its experts in VRAM, all at or above `first`; `load`: how many experts the
/// load gave it; `ram`: its layers' experts that RAM holds, the most worthy first. As many
/// come back as it lost to the keys and has slots for, the first so many of `ram`, into its
/// free slots from `first` up: never more than the load's count, so a pinned set stays its
/// number, and one that lost none gets none.
pub(super) fn returning(taken: &[u32], load: usize, first: u32, slots: u32, ram: &[u32]) -> Vec<(u32, u32)> {
    let want = load.min(slots.saturating_sub(first) as usize).saturating_sub(taken.len());
    let free = (first..slots).filter(|slot| !taken.contains(slot));
    ram.iter().copied().zip(free).take(want).collect()
}

/// The model's sizes that its VRAM follows (`row_widths`, `beside`).
#[derive(Clone, Copy)]
pub(super) struct Dims {
    pub(super) d: usize,
    pub(super) vocab: usize,
    pub(super) layers: usize,
    pub(super) attention: usize, // of them, the layers with keys and values
    pub(super) experts: usize,
    pub(super) used: usize,
    pub(super) ff: usize,
    pub(super) heads: usize,
    pub(super) kv: usize,
    pub(super) dim: usize,
    pub(super) keys: usize, // the linear attention's key heads, value heads and head width
    pub(super) values: usize,
    pub(super) dk: usize,
    pub(super) low: usize,
    pub(super) streams: usize,
    pub(super) blocks: usize, // the indexer's budget, in blocks of 4
}

/// The widths of the batch's rows, a float each, in the order `open_with` makes them: the
/// indexer's scores' row grows with the context `ctx`.
pub(super) fn row_widths(z: &Dims, ctx: usize) -> [usize; 33] {
    let (d, dd, ff, inject) = (z.d, z.streams * z.d, z.ff, z.streams);
    let row = (2 * z.keys + 2 * z.values) * z.dk + 2 * z.values; // the linear attention's: q, k, v, z, b, a
    let (channels, qkv_row, att) = ((2 * z.keys + z.values) * z.dk, 2 * z.heads * z.dim + 2 * z.kv * z.dim, z.heads * z.dim);
    [d, SLOTS * ff, dd, dd, z.low + inject, z.low, dd, inject, inject, d, d, d, row, channels, z.values * z.dk, qkv_row, att, att, 5 * 128, 4 * 128, z.blocks, k::score_row(ctx), z.experts + 1, 2 * ff, ff, d, d, 3 * z.used, d, dd + d, dd, z.streams, z.experts + 1]
}

/// The VRAM in bytes that a load holds when it comes to size its shared buffers (`open_with`'s
/// `before`), reckoned before it makes anything, as it then makes it: `weights`, the model
/// file's tensors it loads, and `head`, the head's with its experts (`open_with`'s `stored`);
/// the model's experts of `one` bytes; the rows for batches of `max` positions, on one block (`lay_out`) if
/// `lent`; the recurrent state, the convolution's windows in `copies.0` copies and the delta
/// rule's state in `copies.1`; and the rest. The router loaded in bf16 counts as
/// the file's f32 here, and KEYHOLE_IQ4's lighter copies as the file's tensors: the sum comes
/// out high, towards lending less.
#[allow(clippy::too_many_arguments)]
pub(super) fn beside(z: &Dims, weights: u64, head: Option<u64>, copies: (usize, usize), ctx: usize, max: usize, lent: bool, kv16: bool, one: usize) -> u64 {
    ledger(z, weights, head, copies, ctx, max, lent, kv16, one).iter().map(|part| part.1).sum()
}

/// `beside` by its parts, each with what it is: the sum is `beside`'s. With KEYHOLE_VRAM_WATCH the
/// load prints them against what it measured (`open_with`).
#[allow(clippy::too_many_arguments)]
pub(super) fn ledger(z: &Dims, weights: u64, head: Option<u64>, copies: (usize, usize), ctx: usize, max: usize, lent: bool, kv16: bool, one: usize) -> Vec<(&'static str, u64)> {
    let (d, dd, experts, f) = (z.d as u64, (z.streams * z.d) as u64, z.experts as u64, 4u64);
    let widths = row_widths(z, ctx).map(|w| w * 4);
    let rows = if lent { lay_out(&widths, max, LEND_FROM, one, PAGE).1 } else { widths.iter().map(|&w| (max * w) as u64).sum() };
    // Of them, the indexer's scores, a row a position as long as the context has blocks of four.
    let scores = if lent { 0 } else { (max * k::score_row(ctx) * 4) as u64 };
    let kv_floats = (ctx * z.kv * z.dim / if kv16 { 2 } else { 1 }) as u64;
    let pooled = ctx.div_ceil(4) as u64 * 128 * f;
    let raw = z.attention as u64 * k::raw_ring(ctx, max) as u64 * 128 * f;
    let recurrent = (z.layers - z.attention) as u64 * (copies.0 * 3 * (2 * z.keys + z.values) * z.dk + copies.1 * z.values * z.dk * z.dk) as u64 * f;
    // The uniforms; the picks; the router's masks; the attention's scores; the n-gram's history;
    // the rotary table; the logits, the record and the output's h; a position's rows; the short
    // run's logits; the room an expert moves through.
    let rotary = ctx as u64 * 64 * f;
    let tables = 32 + max as u64 * 112 + z.layers as u64 * MASKS + (SHORT * z.heads * (4 * z.blocks + 3)) as u64 * f + 9 * dd * f + (z.vocab as u64 + 1 + d) * f + (dd + 3 * d + experts + 1 + z.streams as u64) * f + (SHORT.min(max) * z.vocab) as u64 * f + one as u64;
    // Its cache of keys and values, raw keys and pooled ones; its rows; its slots, mask and uniforms.
    let head_raw = if super::keep::head_ring() { k::raw_ring(ctx, max) } else { ctx.next_multiple_of(4) };
    let (head_weights, head) = head.map_or((0, 0), |weights| (weights, 2 * kv_floats * f + head_raw as u64 * 128 * f + pooled + (dd + d + (max * z.streams) as u64) * f + experts * 4 + MASK + 48));
    vec![
        ("the file's tensors in VRAM", weights),
        ("the batch's rows but the indexer's scores", rows - scores),
        ("the indexer's scores, a row a position", scores),
        ("the indexer's pooled keys", z.attention as u64 * pooled),
        ("the indexer's raw keys, in rings", raw),
        ("the recurrent state, in its copies", recurrent),
        ("the rotary table", rotary),
        ("the other tables", tables),
        ("the head's tensors", head_weights),
        ("the head's cache, raw keys and rows", head),
    ]
}

/// Where a batch's rows lie in one block of VRAM they share with experts (`Lend`): rows of
/// `bytes[i]` a position for `made` positions, each whole and its positions in order. A row whose
/// positions from `from` on fill a slot of `one` bytes or more has that part start on a slot;
/// the rows too short for that go into the gaps this leaves, the longest first, or after the
/// last. Returns each row's first byte, the block's length, and its holes: the slots wholly
/// inside the rows' positions from `from` on, which a run of up to `from` positions never
/// touches. Every row starts on a multiple of `align`, which `one` and every row's `from`
/// positions are.
pub(super) fn lay_out(bytes: &[usize], made: usize, from: usize, one: usize, align: usize) -> (Vec<u64>, u64, Vec<u32>) {
    assert!(from <= made && one % align == 0 && bytes.iter().all(|&b| from * b % align == 0), "rows that cannot start on {align} bytes");
    let up = |at: usize, to: usize| at.div_ceil(to) * to;
    let (big, mut small): (Vec<usize>, Vec<usize>) = (0..bytes.len()).partition(|&i| (made - from) * bytes[i] >= one);
    small.sort_by_key(|&i| (std::cmp::Reverse(bytes[i]), i));
    let (mut at, mut placed) = (vec![0u64; bytes.len()], vec![false; bytes.len()]);
    let (mut end, mut holes) = (0, vec![]);
    for &i in &big {
        let lent = up(end + from * bytes[i], one); // where its positions from `from` on start: on a slot
        let start = lent - from * bytes[i];
        // The gap before it, for rows too short to lend a slot.
        let mut gap = end;
        for &j in &small {
            if !placed[j] && up(gap, align) + made * bytes[j] <= start {
                (at[j], placed[j]) = (up(gap, align) as u64, true);
                gap = at[j] as usize + made * bytes[j];
            }
        }
        (at[i], placed[i], end) = (start as u64, true, start + made * bytes[i]);
        holes.extend((lent / one) as u32..(end / one) as u32);
    }
    for &j in small.iter().filter(|&&j| !placed[j]) {
        (at[j], end) = (up(end, align) as u64, up(end, align) + made * bytes[j]);
    }
    (at, end as u64, holes)
}

/// Whether slot `slot` of `one` bytes of the rows' block lies clear of the first `positions`
/// positions of every row (`rows`: each one's first byte and bytes a position), which a run of
/// that many positions writes (`Qwen4::lent_right`).
pub(super) fn clear_of(rows: &[(u64, u64)], positions: usize, one: u64, slot: u32) -> bool {
    let (from, to) = (slot as u64 * one, (slot as u64 + 1) * one);
    rows.iter().all(|&(at, bytes)| to <= at || at + positions as u64 * bytes <= from)
}
