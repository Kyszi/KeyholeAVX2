/// A read rule reads an expert stood in for if it has the uses, or ranks among the heaviest,
/// or was turned away within the last 64 written tokens; `credit1` reads every one.
#[test]
fn a_read_rule_reads_by_uses_rank_or_a_recent_turn_away() {
    use super::ReadRule;
    let rule = |i: usize| {
        let (_, uses, only) = ReadRule::NAMES[i];
        ReadRule { uses, only, seen: vec![0; 4], written: 0 }
    };
    let mut credit = rule(0);
    assert!((0..4).all(|id| credit.reads(id, 9, 0.0, 1)) && credit.uses == 1.0);
    let mut r = rule(1); // c2count1rank2
    assert!(r.reads(0, 9, 1.0, 1)); // its uses
    assert!(r.reads(1, 1, 0.0, 1)); // the second heaviest
    assert!(!r.reads(2, 2, 0.5, 10)); // neither: turned away, and remembered
    assert!(r.reads(2, 7, 0.0, 74)); // again within 64 written tokens
    assert!(!r.reads(3, 2, 0.0, 10) && !r.reads(3, 2, 0.0, 75)); // and not after 65
    assert!(r.reads(3, 2, 0.0, 139) && r.uses == 2.0);
    let mut five = rule(2); // c2count2rank5
    assert!(five.reads(0, 4, 0.0, 1) && !five.reads(1, 5, 1.9, 1));
}

/// The checkpoints a session leaves, by `keep`'s rule on the counts of a session of Claude
/// Code (the prompt's tokens and the tokens written, request by request): close near the
/// context's end, far apart early, and the last two always there.
#[test]
fn checkpoints_stand_close_near_the_end() {
    use super::{leaves, CHECKPOINTS, EVERY};
    const SESSION: [(usize, usize); 13] =
        [(1378, 3857), (5469, 3304), (8815, 395), (9237, 98), (9367, 939), (10342, 2951), (13317, 1456), (14797, 1569), (16390, 2726), (19141, 1735), (20901, 2434), (23360, 3872), (27257, 567)];
    let (mut at, mut pos): (Vec<usize>, usize) = (vec![], 0);
    let keep = |at: &mut Vec<usize>, pos: usize| {
        let before = at.last().copied();
        at.push(pos);
        if at.len() > CHECKPOINTS {
            at.remove(leaves(at, &[]));
            assert_eq!(at[CHECKPOINTS - 2..], [before.unwrap(), pos]);
        }
    };
    for (prompt, written) in SESSION {
        while pos < prompt {
            pos = (pos + 1024).min(prompt); // a server's pieces, each a batch
            keep(&mut at, pos);
        }
        for _ in 0..written {
            pos += 1;
            if pos >= at[at.len() - 1] + EVERY {
                keep(&mut at, pos);
            }
        }
    }
    assert_eq!(at, [10342, 16390, 18438, 21925, 24384, 25408, 26432, 27257]);
}

/// 30,000 positions read a piece at a time after `first`, the checkpoints at `stays` pinned.
fn read_on(first: &[usize], stays: &[Option<usize>]) -> Vec<usize> {
    let mut at = first.to_vec();
    for pos in (3024..=32000).step_by(1024) {
        at.push(pos);
        if at.len() > super::CHECKPOINTS {
            at.remove(super::leaves(&at, stays));
        }
    }
    at
}

/// The checkpoint that is pinned stays while the others leave by the same rule, seven of
/// them beside it: a server's edge at 2,000, then 30,000 positions read a piece at a time.
#[test]
fn a_pinned_checkpoint_stays() {
    assert_eq!(read_on(&[1024, 2000], &[]), [12240, 20432, 24528, 26576, 28624, 29648, 30672, 31696]);
    assert_eq!(read_on(&[1024, 2000], &[None, Some(2000)]), [2000, 16336, 23504, 26576, 28624, 29648, 30672, 31696]);
}

/// Both stay, the end of the system text and the tools at 1,400 and the edge at 2,000, and
/// the others are six. What that costs a long context, by this rule, as tokens read again
/// that a prompt did not need, on average over the places where it may differ: in the last
/// 4,096 positions as with the edge alone (512 in the last 2,048, 1,024 in the 2,048 before);
/// 4,096 to 8,192 back 4,093 where the edge alone gives 1,280, 8,192 to 16,384 back 7,168 for
/// 4,862, and farther back 4,293 for 6,656. The start alone, the edge not pinned: the others
/// are seven.
#[test]
fn the_start_and_the_edge_stay() {
    let both = read_on(&[1024, 1400, 2000], &[Some(1400), Some(2000)]);
    assert_eq!(both, [1400, 2000, 12240, 24528, 27600, 29648, 30672, 31696]);
    assert_eq!(read_on(&[1024, 1400, 2000], &[Some(1400), None]), [1400, 15312, 22480, 25552, 28624, 29648, 30672, 31696]);
}

/// A written use leads every count of picks a piece can give, and no score leaves what
/// tiers::bulk compares exactly.
/// The keys reach into a shared buffer: the least worthy experts leave, as many as have no
/// slot left, and those below the keys' reach move to the free slots above it.
#[test]
fn the_least_worthy_leave_for_the_keys_and_the_others_move_up() {
    use super::{reach, vacate};
    // An expert is 1,350 positions of 2,048 bytes: the keys reach a slot more at each.
    let one = 2_764_800;
    assert_eq!([1, 1350, 1351, 2700, 65536, 99999].map(|p| reach(p, 65536, 2048, one)), [1, 1, 2, 2, 49, 49]);
    assert_eq!(reach(2700, 65536, 1024, one), 1); // in 16 bits, half as far
    // Six slots, of which the keys reach two. Five experts, the most worthy first, in slots
    // 2, 0, 3, 1 and 4.
    let held = [(10, 2), (11, 0), (12, 3), (13, 1), (14, 4)];
    // Four slots are left: 14 leaves, and its slot 4 and the empty 5 take 11 and 13.
    assert_eq!(vacate(&held, 2, 6), (4, vec![(1, 4), (3, 5)]));
    // Room for all above the reach (a pinned hot set): nobody leaves, the one below moves.
    assert_eq!(vacate(&[(1, 1), (2, 5)], 2, 8), (2, vec![(0, 2)]));
    // The keys reach every slot: all leave.
    assert_eq!(vacate(&held, 6, 6), (0, vec![]));
    // Nobody below the reach: nothing to do.
    assert_eq!(vacate(&[(1, 3), (2, 4)], 3, 5), (2, vec![]));
}

/// When a context starts again, a shared buffer gets back what it lost to the keys and no more.
#[test]
fn as_many_come_back_as_the_keys_took() {
    use super::returning;
    // Eight slots, of which the keys have two again. The load gave the buffer five experts
    // and two are left, in slots 5 and 7: three come back, the first of RAM's, into the
    // free slots from the keys up.
    assert_eq!(returning(&[5, 7], 5, 2, 8, &[10, 11, 12, 13]), [(10, 2), (11, 3), (12, 4)]);
    // RAM holds one of its layers' experts: one comes, and two slots stay free.
    assert_eq!(returning(&[5, 7], 5, 2, 8, &[10]), [(10, 2)]);
    // A pinned set that lost none: none comes, though slots are free.
    assert_eq!(returning(&[3, 4, 5, 6, 7], 5, 2, 8, &[10, 11]), []);
    // Fewer slots above the keys than the load gave it experts: as many as it has slots for.
    assert_eq!(returning(&[6], 5, 5, 8, &[10, 11, 12]), [(10, 5), (11, 7)]);
    // No slot above the keys at all.
    assert_eq!(returning(&[], 5, 8, 8, &[10]), []);
}

/// A pinned hot set's spare slots are priced by what the buffers then take, and a slot below
/// the end of a buffer's keys costs nothing.
#[test]
fn a_spare_slot_below_the_keys_end_costs_nothing() {
    use super::{reach, spare_slots};
    let one = 2_764_800;
    // 131,072 positions and 180 experts in 24 buffers, with 10.85 GB of room (`verify
    // --ctx 131072 --vram-gb 0.5`): every slot a full context's keys reach, in 7.0 GB of
    // buffers. At an expert each the room bought 66, and all 180 left.
    let (keys, full) = (131072 * 2048, reach(131072, 131072, 2048, one));
    let held = [vec![7; 12], vec![8; 12]].concat();
    let (first, ones) = ([1; 24], [one; 24]);
    assert_eq!(spare_slots(&held, &first, full - 1, keys, &ones, 10.85e9), 97);
    // No more room than the keys' own bytes: the slots below their end, of which the fullest buffer has 97 less its own 9.
    assert_eq!(spare_slots(&held, &first, full - 1, keys, &ones, 24.0 * keys as f64), 88);
    // Buffers longer than their keys (65,536 positions, 110 experts each): a spare slot is an expert's bytes in each.
    let (held, taken) = (vec![110; 24], 24 * 111 * one);
    assert_eq!(spare_slots(&held, &first, 48, 65536 * 2048, &ones, (taken + 24 * 10 * one + one - 1) as f64), 10);
    assert_eq!(spare_slots(&held, &first, 48, 65536 * 2048, &ones, (taken - 1) as f64), 0); // no room for the experts themselves: none to spare
}

/// Slots of each layer's size (`slot_sizes`): where layers differ, each layer gets its own, but
/// for a size's layers over a whole number of buffers, which take the next size up. And each
/// buffer then holds layers of one size, the one with most experts beside the one with fewest,
/// as when all are of one size (`deal_by_size`).
#[test]
fn slots_by_layer_where_each_size_fills_whole_buffers() {
    use super::{below, deal_by_size, slot_sizes};
    // UD-Q4_K_M's experts: 8 layers of 1,835,008 bytes, 24 of 1,900,544, 8 of 2,301,952; 20 buffers.
    let (a, b, c) = (1_835_008, 1_900_544, 2_301_952);
    let own: Vec<usize> = (0..40).map(|l| if l < 8 { a } else if l < 32 { b } else { c }).collect();
    assert_eq!(slot_sizes(&own, c, 20, false), own);
    assert_eq!(slot_sizes(&own, c, 20, true), vec![c; 40]); // the rows lent
    assert_eq!(slot_sizes(&vec![c; 40], c, 20, false), vec![c; 40]); // one size
    // A size with a layer over a whole number of buffers: its last layer takes the next size's slots.
    let odd: Vec<usize> = (0..40).map(|l| if l < 7 { a } else { c }).collect();
    assert_eq!(slot_sizes(&odd, c, 20, false), (0..40).map(|l| if l < 6 { a } else { c }).collect::<Vec<_>>());
    // Sizes scattered over the layers, four of the five odd in number (1, 15, 16, 1 and 7 layers): every size of the
    // result fills whole buffers, no layer's slot is smaller than its expert, and all but the two single layers keep
    // their own (each takes the next size up, which makes that size's layers even).
    let scattered: Vec<usize> = (0..40).map(|l| [a, c, b, a, b][l % 5] - if l == 11 || l == 30 { 1024 } else { 0 }).collect();
    let dealt = slot_sizes(&scattered, c, 20, false);
    assert!(dealt.iter().zip(&scattered).all(|(slot, own)| slot >= own));
    assert!(dealt.iter().all(|&size| dealt.iter().filter(|&&other| other == size).count() % 2 == 0), "{dealt:?}");
    assert_eq!(dealt.iter().zip(&scattered).filter(|(slot, own)| slot == own).count(), 38);
    assert_eq!((dealt[30], dealt[11]), (a, c));
    // Dealt: the layers by their counts, the fewest first (here the layer's number backwards).
    let order: Vec<usize> = (0..40).rev().collect();
    let mut home = vec![0; 40];
    deal_by_size(&order, &own, &mut home, 20);
    for buffer in 0..20 {
        let layers: Vec<usize> = (0..40).filter(|&l| home[l] == buffer).collect();
        assert_eq!(layers.len(), 2);
        assert_eq!(own[layers[0]], own[layers[1]], "buffer {buffer} holds two sizes");
    }
    // Within a size, the fewest beside the most: layers 7 and 0 (the most and the fewest of the first eight).
    assert_eq!((home[7], home[0]), (0, 0));
    // With one size, the dealing of the slots of one size: buffer b holds order[b] and order[39 - b].
    let mut same = vec![0; 40];
    deal_by_size(&order, &[c; 40], &mut same, 20);
    assert!((0..20).all(|b| same[order[b]] == b && same[order[39 - b]] == b));
    // The keys' room of 2 slots of the largest: 3 of the smallest, 2 of the largest.
    assert_eq!((below(2, c, a), below(2, c, c), below(0, c, a)), (3, 2, 0));
}

/// A walk of pseudo-random numbers below `n`, the same on every run (the review's tests).
fn walk(seed: &mut u64, n: usize) -> usize {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed % n.max(1) as u64) as usize
}

/// `vacate` on 20,000 buffers of up to 40 slots, whatever the keys' reach, a reach past the
/// buffer's end among them (a buffer as long as its keys, whose last slot is not a whole
/// one): as many stay as the buffer has slots above the reach, the most worthy; only those
/// below the reach move; and whoever stays ends in a slot of its own, at or above the reach
/// and inside the buffer. What `make_room` asserts of the table, and what it cannot see:
/// two experts in one slot.
#[test]
fn whoever_stays_has_a_slot_of_its_own_above_the_keys() {
    use super::vacate;
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    for _ in 0..20_000 {
        let slots = 1 + walk(&mut seed, 40);
        let before = walk(&mut seed, slots + 1); // the reach so far: every expert is at or above it
        let need = before + 1 + walk(&mut seed, slots + 2 - before); // up to two past the end
        let mut free: Vec<u32> = (before as u32..slots as u32).collect();
        let count = walk(&mut seed, free.len() + 1);
        let held: Vec<(u32, u32)> = (0..count).map(|id| (id as u32, free.swap_remove(walk(&mut seed, free.len())))).collect();
        let (stay, moves) = vacate(&held, need as u32, slots as u32);
        assert_eq!(stay, slots.saturating_sub(need).min(count), "{held:?} at a reach of {need} of {slots}");
        let mut at: Vec<u32> = held[..stay].iter().map(|h| h.1).collect();
        for &(i, to) in &moves {
            assert!(i < stay && (held[i].1 as usize) < need, "{held:?} at a reach of {need} of {slots}: {moves:?}");
            at[i] = to;
        }
        assert_eq!(moves.len(), held[..stay].iter().filter(|h| (h.1 as usize) < need).count());
        assert!(at.iter().all(|&s| s as usize >= need && (s as usize) < slots), "{held:?} at a reach of {need} of {slots}: {moves:?}");
        (at.sort(), at.dedup());
        assert_eq!(at.len(), stay, "{held:?} at a reach of {need} of {slots}: {moves:?}");
    }
}

/// The keys' reach at every context the launchers offer, in 32 bits and in 16: the room a run
/// asserts before it files its keys (`has_room`) is the room `make_room` made for it, at
/// every position up to the context's very end and never a slot early; the last slot is
/// the 25th, 49th and 98th (13th, 25th, 49th), and none of these contexts ends on a slot,
/// so a buffer as long as its keys has one slot fewer than its keys reach.
#[test]
fn the_keys_have_their_room_up_to_the_end_of_every_context() {
    use super::reach;
    let one = 2_764_800;
    for (ctx, key_bytes, last) in [(32768, 2048, 25), (65536, 2048, 49), (131072, 2048, 98), (32768, 1024, 13), (65536, 1024, 25), (131072, 1024, 49)] {
        assert_eq!(reach(ctx, ctx, key_bytes, one), last);
        assert_eq!(ctx * key_bytes / one, last - 1);
        for positions in 0..=ctx {
            let first = reach(positions, ctx, key_bytes, one);
            assert!(positions * key_bytes <= first * one, "{positions} positions of {ctx} have no room in {first} slots");
            assert!(first == 0 || (first - 1) * one < positions * key_bytes, "{positions} positions of {ctx} take slot {first} early");
            // Counted several times (KEYHOLE_ROOM_X), a position has its room no later, and never more than the context's.
            assert!((first..=last).contains(&reach(positions * 27, ctx, key_bytes, one)));
        }
    }
}

/// A shared buffer through a whole context, as `make_room` walks it with `vacate`: the keys
/// come a slot at a time or several at once, the experts' worth changes between two steps,
/// and between two steps experts trade places as the moves do (the one that comes takes the
/// slot of the one that leaves). No expert is ever below the reach, no two share a slot, and
/// at the full context the buffer holds what `Qwen4::leaving` says at load: as many as it
/// has slots above the keys. For a buffer longer than its keys, one with spare slots, one as
/// long as its keys (131,072 positions with few experts), and one with no expert.
#[test]
fn a_buffer_keeps_its_experts_above_the_keys_through_a_context() {
    use super::{reach, vacate};
    let (one, mut seed) = (2_764_800, 0x2545_f491_4f6c_dd1d);
    for (ctx, key_bytes, held, spare, stride) in [(65536, 2048, 157, 0, 1024), (65536, 1024, 157, 0, 1), (32768, 2048, 60, 24, 7), (131072, 2048, 7, 0, 2048), (131072, 2048, 96, 0, 1024), (131072, 2048, 97, 0, 5000), (65536, 2048, 0, 0, 1024)] {
        let (keys, first, full) = (ctx * key_bytes, reach(stride.min(1024), ctx, key_bytes, one), reach(ctx, ctx, key_bytes, one));
        let slots = keys.max((first + spare + held) * one) / one; // `open_with`'s size of a buffer, in slots
        let mut table: Vec<(u32, u32)> = (0..held).map(|i| (i as u32, (first + i) as u32)).collect();
        let (mut reached, mut newcomer) = (first, held as u32);
        for positions in (stride..ctx).step_by(stride).chain([ctx]) {
            let need = reach(positions, ctx, key_bytes, one);
            if need > reached && table.iter().any(|&(_, slot)| (slot as usize) < need) {
                (0..table.len()).for_each(|i| table.swap(i, walk(&mut seed, i + 1))); // another order of worth
                let (stay, moves) = vacate(&table, need as u32, slots as u32);
                moves.iter().for_each(|&(i, to)| table[i].1 = to);
                table.truncate(stay);
            }
            reached = reached.max(need);
            assert!(positions * key_bytes <= reached * one);
            assert!(table.iter().all(|&(_, slot)| slot as usize >= reached && (slot as usize) < slots), "an expert below the keys at {positions} of {ctx}: {table:?}");
            let mut at: Vec<u32> = table.iter().map(|h| h.1).collect();
            (at.sort(), at.dedup());
            assert_eq!(at.len(), table.len(), "two experts in one slot at {positions} of {ctx}");
            // A trade: an expert VRAM lacked takes the slot of one it holds.
            if !table.is_empty() {
                let leaves = walk(&mut seed, table.len());
                table[leaves].0 = newcomer;
                newcomer += 1;
            }
        }
        assert_eq!((reached, table.len()), (full, held.min(slots.saturating_sub(full))), "a context of {ctx} with {held} experts and {spare} spare slots");
    }
}

/// The batch's rows lent (`lay_out`), for rows of random widths and runs of up to 4,096 and
/// more: each row whole in the block, on its alignment, over no other. The holes are slots of
/// the block, in order, clear of every row's first `from` positions (where a short run
/// writes) and each in the way of some row's whole run (so a long piece must have them
/// empty); as many as the rows' parts past `from` hold whole slots; and the block wastes
/// less than a slot a row beside the rows.
#[test]
fn the_rows_lend_only_what_a_short_run_never_writes() {
    use super::{clear_of, lay_out};
    let (one, align, from, mut seed) = (2_764_800usize, 4096, 1024, 0x5851_f42d_4c95_7f2d);
    for round in 0..2_000 {
        let rows = 1 + walk(&mut seed, 40);
        let bytes: Vec<usize> = (0..rows)
            .map(|_| {
                let wide = walk(&mut seed, 3) == 0;
                4 * (1 + walk(&mut seed, if wide { 20_000 } else { 400 }))
            })
            .collect();
        let made = [from + 1, 2048, 4096, from + 1 + walk(&mut seed, 8000)][round % 4];
        let (at, end, holes) = lay_out(&bytes, made, from, one, align);
        let mut spans: Vec<(u64, u64)> = (0..rows).map(|i| (at[i], at[i] + (made * bytes[i]) as u64)).collect();
        assert!(at.iter().all(|&a| a % align as u64 == 0) && spans.iter().all(|&(_, e)| e <= end), "{bytes:?} at {made}");
        spans.sort();
        assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "two rows over each other: {bytes:?} at {made}");
        assert!(holes.windows(2).all(|w| w[0] < w[1]));
        let placed: Vec<(u64, u64)> = (0..rows).map(|i| (at[i], bytes[i] as u64)).collect();
        for &slot in &holes {
            assert!((slot as u64 + 1) * one as u64 <= end, "a hole past the block's end: {bytes:?} at {made}");
            assert!(clear_of(&placed, from, one as u64, slot), "a hole where a short run writes: {bytes:?} at {made}");
            assert!(!clear_of(&placed, made, one as u64, slot), "a hole no long run writes: {bytes:?} at {made}");
        }
        let whole: usize = bytes.iter().map(|&b| (made - from) * b / one).sum();
        assert_eq!(holes.len(), whole, "{bytes:?} at {made}");
        let used: usize = bytes.iter().map(|&b| made * b).sum();
        assert!((end as usize) < used + rows * (one + align), "{bytes:?} at {made}: {end} bytes for {used}");
    }
}

/// Lent, the layers the rows' block does not hold are dealt to the shared buffers so that no
/// buffer keeps room for whole experts that another buffer's layers could have used, by
/// `open_with`'s own arithmetic: a buffer is as long as its keys or as its `first` slots and
/// its experts, whichever is longer. Wherever one is as long as its keys and has whole slots
/// free, every layer of a buffer that its experts make longer than its keys holds more experts
/// than those slots: none could move there and make the buffers shorter. At contexts of 32,768
/// and 131,072, keys of 32 and 16 bits, experts of 2,764,800 bytes and of 5,222,400 (8 bits),
/// on loads of 1,500 to 3,600 experts with up to 8 layers in the block, and on small buffers.
#[test]
fn lent_layers_leave_no_room_another_buffer_could_use() {
    use super::{deal_lent, reach};
    let mut seed = 0x6c07_8965_29e3_3a1d;
    let mut cases: Vec<(usize, u64, u64, usize, Vec<usize>)> = vec![]; // buffers, a buffer's keys in bytes, an expert's bytes, `first`, the layers' experts
    for ctx in [32768usize, 131072] {
        for key_bytes in [2048usize, 1024] {
            for one in [2_764_800usize, 5_222_400] {
                for _ in 0..200 {
                    let total = 1500 + walk(&mut seed, 2100);
                    let mut held: Vec<usize> = (0..48).map(|_| 1 + walk(&mut seed, 150)).collect();
                    let sum: usize = held.iter().sum();
                    held.iter_mut().for_each(|h| *h = (*h * total).div_ceil(sum).min(512));
                    cases.push((24, (ctx * key_bytes) as u64, one as u64, reach(1024, ctx, key_bytes, one), held));
                }
            }
        }
    }
    for _ in 0..3000 {
        let layers = 2 + walk(&mut seed, 14);
        let held = (0..layers).map(|_| walk(&mut seed, 60)).collect();
        cases.push((1 + walk(&mut seed, 6), (1 + walk(&mut seed, 80)) as u64 * 100, 100, walk(&mut seed, 3), held));
    }
    for (shared, keys, one, first, held) in cases {
        let lent: Vec<bool> = (0..held.len()).map(|l| l < 8 && walk(&mut seed, 4) == 0).collect(); // as `lenders` might take them
        let mut order: Vec<usize> = (0..held.len()).filter(|&l| !lent[l]).collect();
        order.sort_by_key(|&l| (held[l], l));
        let mut home = vec![shared; held.len()];
        deal_lent(&order, &held, &mut home, shared);
        assert!(order.iter().all(|&l| home[l] < shared) && (0..held.len()).all(|l| lent[l] == (home[l] == shared)));
        let total = |b: usize| order.iter().filter(|&&l| home[l] == b).map(|&l| held[l]).sum::<usize>();
        let longer = |b: usize| (first + total(b)) as u64 * one > keys; // its experts make it longer than its keys
        for a in (0..shared).filter(|&a| !longer(a)) {
            let free = (keys / one) as usize - first - total(a); // whole slots below its keys' end that no expert takes
            for b in (0..shared).filter(|&b| longer(b)) {
                assert!(order.iter().filter(|&&l| home[l] == b).all(|&l| held[l] > free), "buffer {a} keeps {free} slots free while buffer {b}, longer than its keys, has a layer that fits there: {held:?}");
            }
        }
    }
}

/// The rows are lent only where the budget keeps MARGIN (`beside`, `open_with`): at contexts
/// of 32,768 to 131,072, with and without the head, keys of 32 and 16 bits, experts of 4 and
/// 8 bits, a load that lends leaves MARGIN of the budget beside its shared buffers at their
/// least length, the block always costs more than the rows of a batch of 1,024, and no
/// context is lent at that a smaller one is not. On the budget this card gives a load once it
/// holds 12 GB, 15.41 GB: with the head, lent at 32,768 and up to about 117,000 positions,
/// not at 131,072 (the load that lent there used 15.41 GB of 15.41); without it, lent at
/// 131,072 (14.93 GB of 15.44).
#[test]
fn the_rows_are_lent_only_where_the_budget_keeps_its_margin() {
    use super::{beside, Dims, DRAFT, MARGIN};
    let z = Dims { d: 2560, vocab: 248_320, layers: 48, attention: 12, experts: 512, used: 10, ff: 640, heads: 24, kv: 2, dim: 256, keys: 16, values: 48, dk: 128, low: 320, streams: 4, blocks: 512 };
    // The model file's tensors and the head's, its own experts (Q4_0) with them, as `open_with` counts them
    // (`stored`; its line with KEYHOLE_TIMES).
    let (weights, head, budget) = (4_614_684_160u64, 415_547_392 + 1_415_577_600u64, 15_410_000_000u64);
    let lent = |ctx: usize, head: Option<u64>, kv16: bool, one: usize| {
        let kv_floats = ctx * z.kv * z.dim / if kv16 { 2 } else { 1 };
        let keys_least = (2 * z.attention * kv_floats * 4) as u64; // as `open_with` reckons them
        let copies = if head.is_some() { DRAFT + 1 } else { 1 };
        let need = beside(&z, weights, head, (copies, copies), ctx, 2048, true, kv16, one) + keys_least;
        assert!(need - keys_least > beside(&z, weights, head, (copies, copies), ctx, 1024, false, kv16, one), "lent, the rows cost no more than a batch's of 1,024 at {ctx}");
        let yes = need as f64 + MARGIN <= budget as f64; // as `open_with` asks it, of the budget holding `need`
        assert!(!yes || budget as f64 - need as f64 >= MARGIN, "lent at {ctx}, and less than MARGIN left");
        yes
    };
    for head in [None, Some(head)] {
        for kv16 in [false, true] {
            for one in [2_764_800, 5_222_400] {
                let mut refused = None;
                for ctx in (32768..=131072).step_by(4096) {
                    let yes = lent(ctx, head, kv16, one);
                    assert!(!(yes && refused.is_some()), "lent at {ctx}, and not at {refused:?}: head {head:?}, 16-bit keys {kv16}, experts of {one} bytes");
                    refused = refused.or((!yes).then_some(ctx));
                }
            }
        }
    }
    assert!(lent(32768, Some(head), false, 2_764_800) && !lent(131072, Some(head), false, 2_764_800) && lent(131072, None, false, 2_764_800));
    assert!(lent(114688, Some(head), false, 2_764_800) && !lent(118784, Some(head), false, 2_764_800), "with the head, lent up to about 117,000 positions");
}

/// A slot that ends where a row starts, or starts where its last position a run files ends,
/// is clear of it; a byte into it is not; a run of no position writes nothing.
#[test]
fn a_slot_is_clear_of_a_row_up_to_its_last_byte() {
    use super::clear_of;
    let rows = [(100, 8)]; // 8 bytes a position from byte 100: ten positions end at byte 180
    assert!(clear_of(&rows, 10, 20, 4)); // [80, 100)
    assert!(!clear_of(&rows, 10, 20, 5)); // [100, 120)
    assert!(!clear_of(&rows, 10, 20, 8)); // [160, 180)
    assert!(clear_of(&rows, 10, 20, 9)); // [180, 200)
    assert!(!clear_of(&rows, 11, 20, 9)); // an eleventh position reaches into it
    assert!(clear_of(&rows, 0, 20, 5));
    assert!(!clear_of(&[(0, 4), (300, 8)], 10, 20, 15)); // the second row's [300, 380)
}

/// The layers whose experts the lent slots hold (`lenders`): the most experts any choice of
/// whole layers fits into the slots, against every choice of small random cases; never a
/// layer with none in VRAM; no slots, no layer.
#[test]
fn the_lent_slots_hold_the_most_that_whole_layers_fill() {
    use super::lenders;
    let mut seed = 0x1234_5678_9abc_def1;
    for _ in 0..3_000 {
        let n = 1 + walk(&mut seed, 12);
        let held: Vec<usize> = (0..n).map(|_| walk(&mut seed, 80)).collect();
        let room = walk(&mut seed, 300);
        let chosen = lenders(&held, room);
        let sum: usize = (0..n).filter(|&l| chosen[l]).map(|l| held[l]).sum();
        let best = (0u32..1 << n).map(|m| (0..n).filter(|&l| m >> l & 1 == 1).map(|l| held[l]).sum::<usize>()).filter(|&s| s <= room).max().unwrap();
        assert!(sum == best && (0..n).all(|l| !chosen[l] || held[l] > 0), "{held:?} into {room}: {chosen:?}");
    }
    assert_eq!(lenders(&[5, 7], 0), [false, false]);
}

/// k::TOP10 replayed on the CPU, its two rounds as the kernel takes them (PARTS workgroups of
/// 256 threads, each thread every 256th logit of its part): the ten most likely are
/// `head_top`'s (largest first, of equal ones the first), on logits with many ties, zeros of
/// both signs and infinities.
#[test]
fn the_gpus_choices_are_the_cpus() {
    const PARTS: usize = 64;
    let specials = [f32::NEG_INFINITY, -1e30, -2.5, -1e-40, -0.0, 0.0, 1e-40, 2.5, 1e30, f32::INFINITY];
    let mut state = 3u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as u32
    };
    for round in 0..20 {
        let n = 20_000 + next() as usize % 30_000;
        let mut logits: Vec<f32> = (0..n).map(|_| (next() % 200) as f32 * 0.25 - 30.0).collect(); // few values: many ties
        for &special in &specials[..round % specials.len()] {
            logits[next() as usize % n] = special;
        }
        let size = n.div_ceil(PARTS);
        // TOP10: each thread's ten largest (of equal ones the first), then the parts' ten, then the ten of those.
        let ten = |mut list: Vec<(f32, usize)>| {
            list.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            list.truncate(10);
            list
        };
        let gpu: Vec<(f32, usize)> = ten((0..PARTS).flat_map(|g| ten((0..256).flat_map(|lane| ten((g * size + lane..((g + 1) * size).min(n)).step_by(256).map(|i| (logits[i], i)).collect())).collect())).collect());
        let mut cpu = [(f32::MIN, 0usize); 10];
        for (i, &l) in logits.iter().enumerate() {
            if l > cpu[9].0 {
                let at = cpu.iter().position(|&(best, _)| l > best).unwrap();
                cpu[at..].rotate_right(1);
                cpu[at] = (l, i);
            }
        }
        assert_eq!(gpu.iter().map(|&(_, i)| i).collect::<Vec<_>>(), cpu.iter().map(|&(_, i)| i).collect::<Vec<_>>(), "round {round}");
    }
}

#[test]
fn written_uses_stand_before_picks() {
    use super::{standing, tiers, MAX};
    for positions in [1, 46, 1024, MAX, 16384] {
        assert_eq!(standing(0, positions, positions), positions);
        assert!(standing(1, 0, positions) as f32 - standing(0, positions, positions) as f32 > tiers::LEAD);
        assert!(standing(u32::MAX, positions, positions) < 1 << 24);
        assert!(standing(3, 5, positions) > standing(2, positions, positions));
    }
}

/// The rotary frequencies for this file's base 1e7 and 64 dims are the bits torch gives for
/// transformers' formula (`1 / base ** (arange(0, 64, 2, f32) / 64)`, f32).
#[test]
fn rotary_frequencies_are_torchs() {
    const TORCH: [u32; 32] = [
        0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f, 0x3cf11177, 0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed, 0x3a6301e2, 0x3a092e02,
        0x39a5cb60, 0x394860c1, 0x38f22ce2, 0x3892587e, 0x3830df52, 0x37d5c441, 0x37812dab, 0x371c1fc4, 0x36bcb0c1, 0x36640cc6, 0x3609cf4a, 0x35a68e4c, 0x35494c57, 0x34f3499d, 0x3493048e, 0x3431af44,
    ];
    assert_eq!(super::frequencies(1e7, 64).iter().map(|f| f.to_bits()).collect::<Vec<u32>>(), TORCH);
}

/// A picture's places have the positions the lab's image prompt has (lab/qwen4_vision_llama.py,
/// read from llama.cpp: a 4 x 16 grid at place 4, the text after it at 20), a text's table is
/// what it was, and frequency i turns by axis i mod 3.
#[test]
fn a_pictures_places_turn_by_row_and_column() {
    use super::{frequencies, rope_row, rope_table, rotary, Picture};
    let picture = |at, nx, ny| Picture { at, nx, ny, rows: Default::default() };
    let one = [picture(4, 16, 4)];
    let at = |s| rotary(&one, s);
    assert_eq!([at(0), at(3), at(4), at(5), at(19), at(20), at(67), at(68), at(105)], [[0; 3], [3; 3], [4, 4, 4], [4, 4, 5], [4, 4, 19], [4, 5, 4], [4, 7, 19], [20; 3], [57; 3]]);
    // A second picture, taller than wide, starts at the position the text before it left.
    let two = [picture(4, 16, 4), picture(70, 2, 3)];
    assert_eq!([rotary(&two, 69), rotary(&two, 70), rotary(&two, 75), rotary(&two, 76)], [[21; 3], [22, 22, 22], [22, 24, 23], [25; 3]]);
    assert_eq!(rotary(&[], 9), [9; 3]);
    let inv = frequencies(1e7, 64);
    let text: Vec<f32> = (0..50).flat_map(|pos| inv.iter().map(move |f| (pos as f32 * f).cos()).chain(inv.iter().map(move |f| (pos as f32 * f).sin()))).collect();
    assert_eq!(rope_table(1e7, 64, 50).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), text.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let row: Vec<f32> = rope_row(&inv, [4, 7, 19]).collect();
    assert_eq!([row[0], row[1], row[2], row[3], row[32 + 31]], [(4.0 * inv[0]).cos(), (7.0 * inv[1]).cos(), (19.0 * inv[2]).cos(), (4.0 * inv[3]).cos(), (7.0 * inv[31]).sin()]);
}

/// A context of 0 positions is refused before anything loads, where it panicked part way through the load.
#[test]
fn a_context_of_nothing_is_refused() {
    let dir = std::env::temp_dir().join(format!("keyhole-qwen4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    crate::tiers::Trace::write(&dir.join("warm.bin"), 1, 1, 2, &[0]).unwrap();
    let warm = crate::tiers::Trace::read(&dir.join("warm.bin")).unwrap();
    let said = super::Qwen4::open_with(&dir.join("no-model.gguf"), &warm, 1e9, 1 << 30, 0, 16, None, true, None).err().unwrap().to_string();
    assert!(said.contains("a context of 0 positions"), "{said}");
}

/// KEYHOLE_HEAD_LIST=0 is the whole vocabulary, as the launchers and docs/setup.md take it, where it was a list of the
/// control and user-defined tokens alone; K is the first K and those.
#[test]
fn a_head_list_of_0_is_all_of_the_vocabulary() {
    let types = [1, 1, 3, 1, 4, 1];
    assert_eq!(super::open::head_list("0", 6, &types).unwrap(), None);
    assert_eq!(super::open::head_list("2", 6, &types).unwrap(), Some(vec![0, 1, 2, 4]));
    assert!(super::open::head_list("64k", 6, &types).err().unwrap().to_string().starts_with("KEYHOLE_HEAD_LIST is \"64k\""));
}

/// A prompt's pieces (`pieces`): of `most` at a time, but a lone piece of `most` before a last one too short to pair is
/// cut with it into two even pieces; nothing else moves.
#[test]
fn a_lone_piece_and_a_short_last_one_go_as_two_even_pieces() {
    let lengths = |n: usize, most: usize| -> Vec<usize> {
        let items: Vec<u32> = (0..n as u32).collect();
        let cut = super::pieces(&items, most, 512);
        assert_eq!(cut.concat(), items, "the pieces hold the tokens in order");
        cut.iter().map(|piece| piece.len()).collect()
    };
    assert_eq!(lengths(1_300, 1_024), [650, 650]);
    assert_eq!(lengths(1_025, 1_024), [513, 512]);
    assert_eq!(lengths(1_500, 1_024), [750, 750]);
    assert_eq!(lengths(3_300, 1_024), [1_024, 1_024, 626, 626]);
    // Pairs already, or a short last piece after a pair, or one piece: as before.
    assert_eq!(lengths(1_600, 1_024), [1_024, 576]);
    assert_eq!(lengths(2_103, 1_024), [1_024, 1_024, 55]);
    assert_eq!(lengths(1_024, 1_024), [1_024]);
    assert_eq!(lengths(600, 1_024), [600]);
    assert_eq!(lengths(46, 46), [46]);
    assert_eq!(lengths(46, 8), [8, 8, 8, 8, 8, 6]);
    assert!(lengths(0, 1_024).is_empty());
    // Pieces too short to pair once cut: as before.
    assert_eq!(lengths(700, 650), [650, 50]);
}

/// Where a prompt goes on from a sequence that shares its start: the sequence's end, or the latest checkpoint where the
/// two part, or nowhere. The places are a served session's (VS Code's side requests, results/park.md).
#[test]
fn a_prompt_goes_on_from_the_end_or_a_checkpoint() {
    use super::keep::goes_on_from;
    let from = |shared| goes_on_from([13, 2061, 4109, 6028].into_iter(), 6079, shared);
    assert_eq!([7000, 6079, 6078, 4139, 4109, 4102, 12].map(from), [6079, 6079, 6028, 4109, 4109, 2061, 0]);
    // Parked for a prompt that kept 4,496 of its tokens, it has the checkpoints after them alone.
    assert_eq!([6079, 6078, 4496, 4139].map(|shared| goes_on_from([6028].into_iter(), 6079, shared)), [6079, 6028, 0, 0]);
}

/// Parking refuses every engine state it cannot copy whole (`park::refused`): KEYHOLE_KVRAM, a picture
/// seen, never waiting; and only those.
#[test]
fn parking_refuses_what_it_cannot_copy() {
    use super::park::refused;
    assert_eq!(refused(false, false), None);
    for (turned, no_wait) in [(true, false), (false, true), (true, true)] {
        assert!(refused(turned, no_wait).is_some(), "{turned} {no_wait}");
    }
    assert!(refused(true, true).unwrap().contains("picture"), "the first reason is said");
}

/// The head's buffers take whole layers with fewest experts in VRAM first, as many as fit
/// (`layout::fewest`, `Qwen4::head_room`); a layer with none is never taken.
#[test]
fn the_heads_buffers_take_the_layers_with_fewest_experts() {
    use super::layout::fewest;
    assert_eq!(fewest(&[50, 0, 30, 40, 100], 75), vec![false, false, true, true, false]);
    assert_eq!(fewest(&[80, 90], 75), vec![false, false]);
    assert_eq!(fewest(&[10, 10, 10], 30), vec![true, true, true]);
}

/// KEYHOLE_BALANCE_PRICES (batch.rs `prices_asked`): three to six numbers of ms, none negative; the
/// first three the balance's, then the GPU's layer up to its picks, an expert laid out, the CPU's work
/// beside its experts. Anything else is no prices, and the reference PC's stay.
#[test]
fn balance_prices_are_three_to_six_ms() {
    use super::batch::{prices_asked, Balance};
    let p = prices_asked("0.03, 0.014,0.00084").unwrap();
    assert_eq!(p.balance, Balance { cpu_expert: 0.03, cpu_pair: 0.014, gpu_pair: 0.00084 });
    assert_eq!((p.up, p.laid, p.beside), (None, None, None));
    let p = prices_asked("0.03,0.014,0.00084,0.0093,0.01,0.005").unwrap();
    assert_eq!((p.up, p.laid, p.beside), (Some(0.0093), Some(0.01), Some(0.005)));
    for bad in ["", "0.03", "0.03,0.014", "0.03,0.014,x", "0.03,-0.014,0.001", "1,2,3,4,5,6,7", "0.03,0.014,inf"] {
        assert_eq!(prices_asked(bad), None, "{bad:?}");
    }
}

/// The balance (batch.rs `priced`, `balanced`) on a long piece's layer shaped as the RX 9070 XT's
/// read of 17,814 tokens has it (pieces of 2,048 in pairs, some 110 experts of RAM picked 2,440 times,
/// the rest of the 20,480 picks in VRAM): at the reference PC's prices the CPU looks the shorter side
/// and the scratch takes nothing, as measured; at that PC's own (results/vram-scratch-balance.md) the
/// CPU is the bound and the scratch takes the most picked of RAM's experts until it no longer is, or
/// until `most`. Where the GPU is the bound at any prices, nothing.
#[test]
fn the_balance_sends_ram_experts_to_the_gpu_by_its_prices() {
    use super::batch::{balanced, priced, Balance};
    // 110 experts of RAM, the most picked first, 2,440 pairs in all.
    let mut picks: Vec<usize> = (0..110).map(|i| 4 + 120 * 9 / (i + 9) / 2).collect();
    let extra = 2_440 - picks.iter().sum::<usize>();
    picks[0] += extra;
    assert_eq!(picks.iter().sum::<usize>(), 2_440);
    let (positions, other, vram) = (2_048, 2_048, 20_480 - 2_440);
    // The reference PC's: K-quant prices of UD-IQ4_XS's experts, BALANCE_UP_CHUNKED, LAID, BESIDE.
    let reference = Balance { cpu_expert: 0.009, cpu_pair: 0.0088, gpu_pair: 0.00113 };
    let (cpu, gpu) = priced(reference, 0.0088, 0.005, &picks, vram, other, positions);
    assert!(cpu < gpu, "the reference PC's prices: the CPU {cpu:.1} ms, the GPU {gpu:.1}");
    assert_eq!(balanced(reference, 0.010, &picks, 56, cpu, gpu).0, 0);
    // This PC's, fitted to its read.
    let host = Balance { cpu_expert: 0.03, cpu_pair: 0.014, gpu_pair: 0.00084 };
    let (cpu, gpu) = priced(host, 0.0093, 0.005, &picks, vram, other, positions);
    assert!(cpu > gpu, "the host's prices: the CPU {cpu:.1} ms, the GPU {gpu:.1}");
    let (k, cpu_after, gpu_after) = balanced(host, 0.010, &picks, 56, cpu, gpu);
    assert!(k > 0 && k < 56, "{k} experts to the scratch");
    assert!(cpu_after <= gpu_after, "balanced: the CPU {cpu_after:.1} ms, the GPU {gpu_after:.1}");
    // One fewer would leave the CPU the bound: the scratch takes no more than it needs.
    let (_, c, g) = balanced(host, 0.010, &picks[..k - 1], 56, cpu, gpu);
    assert!(c > g);
    // At most `most`, and none where the rows leave no room.
    assert_eq!(balanced(host, 0.010, &picks, 3, cpu, gpu).0, 3);
    assert_eq!(balanced(host, 0.010, &picks, 0, cpu, gpu).0, 0);
    // A GPU slow enough to be the bound takes none, whatever the CPU's prices.
    let slow = Balance { gpu_pair: 0.01, ..host };
    let (cpu, gpu) = priced(slow, 0.0093, 0.005, &picks, vram, other, positions);
    assert_eq!(balanced(slow, 0.010, &picks, 56, cpu, gpu).0, 0);
}
