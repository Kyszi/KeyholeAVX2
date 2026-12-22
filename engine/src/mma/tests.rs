use super::*;

/// FNV-1a over a kernel's words.
fn fnv(words: &[u32]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| (h ^ w as u64).wrapping_mul(0x100_0000_01b3))
}

/// The products' sizes the words are made for: Qwen4-35B-A3B's dense products and experts, rows by columns.
const SIZES: [(u32, u32); 9] = [(260, 8192), (8192, 256), (12352, 2048), (2048, 4096), (9216, 2048), (12288, 2048), (1024, 2048), (2048, 512), (512, 2048)];

/// The shapes of the engine (SHAPE, MANY) and of kbench's comparisons, for four subgroups of 64 threads.
const SHAPES: [Shape; 9] = [
    SHAPE,
    MANY,
    Shape { rt: 128, pt: 64, tr: 4, tp: 2 },
    Shape { rt: 64, pt: 128, tr: 2, tp: 4 },
    Shape { rt: 128, pt: 128, tr: 4, tp: 4 },
    Shape { rt: 64, pt: 64, tr: 4, tp: 1 },
    Shape { rt: 128, pt: 64, tr: 8, tp: 1 },
    Shape { rt: 64, pt: 32, tr: 2, tp: 1 },
    Shape { rt: 256, pt: 32, tr: 4, tp: 2 },
];

const CODES: [Codes; 6] = [Codes::Q8, Codes::Iq4, Codes::Iq4xs, Codes::Q4k, Codes::Q5k, Codes::Q6k];

/// Every kernel of this module that AMD's matrix units take (an inner size of 16, subgroups of 64 holding 4
/// components), by group: the group's name and the FNV-1a of its kernels' hashes in order.
fn groups() -> Vec<(String, u64)> {
    let mut out: Vec<(String, u64)> = vec![];
    let mut group = |name: String, kernels: Vec<Vec<u32>>| {
        let hashes: Vec<u32> = kernels.iter().flat_map(|w| {
            let h = fnv(w);
            [h as u32, (h >> 32) as u32]
        }).collect();
        out.push((name, fnv(&hashes)));
    };
    group("probe".into(), vec![probe()]);
    group("limbs".into(), [8u32, 16, 32, 64, 128, 256].iter().flat_map(|&b| [false, true].map(|m| limbs(b, m))).collect());
    group("rate".into(), [(2000u32, 8u32, false), (2000, 8, true), (100, 4, false), (100, 4, true)].iter().map(|&(r, c, h)| rate(r, c, h)).collect());
    group("rate_int8".into(), [(100u32, 8u32, 16u32), (100, 8, 32), (2000, 8, 32)].iter().map(|&(r, c, k)| rate_int8(r, c, k)).collect());
    group("q8".into(), SIZES.iter().flat_map(|&(rows, cols)| SHAPES.map(|sh| q8(rows, cols / 32, sh))).collect());
    for codes in CODES {
        for made in [false, true] {
            let run: Vec<Vec<u32>> = SIZES
                .iter()
                .flat_map(|&(rows, cols)| SHAPES.iter().flat_map(move |&sh| [(rows, 0), (2 * rows + 64, rows)].map(|(row, at)| product(rows, cols / 32, sh, codes, Rows::Run { row, at }, made))))
                .collect();
            group(format!("{codes:?} run{}", if made { " made" } else { "" }), run);
            let vec4 = !matches!(codes, Codes::Q8 | Codes::Iq4);
            let expert: Vec<Vec<u32>> = SIZES
                .iter()
                .flat_map(|&(rows, cols)| SHAPES.iter().flat_map(move |&sh| [0u32, 131072].map(|at| product(rows, cols / 32, sh, codes, Rows::Expert { at, vec4 }, made))))
                .collect();
            group(format!("{codes:?} expert{}", if made { " made" } else { "" }), expert);
        }
    }
    // The markers the engine's kernel maker takes, as its load makes them (qwen4/open.rs `make`).
    let mut markers = vec![];
    for codes in CODES {
        for &(rows, cols) in &SIZES {
            markers.push(marker(codes, rows as usize, cols as usize, rows as usize, 0));
            markers.push(marker(codes, rows as usize, cols as usize, 3 * rows as usize, rows as usize));
            markers.push(marker_many(codes, 0, rows as usize, cols as usize, 7));
            markers.push(marker_many(codes, 262144, rows as usize, cols as usize, 9));
        }
    }
    // AMD's units in the engine's own shapes, whatever this process's device took (`way`).
    let amd = Way { units: AMD, dense: SHAPE, many: MANY, placed: false, floats: false };
    group("markers".into(), markers.iter().map(|m| from_marker_on(m, amd).expect("a marker").0).collect());
    out
}

/// The words of every kernel AMD's units take are those the module wrote before it took other units: the
/// hashes of the code at 9720e35e, group by group.
#[test]
fn amd_words_as_before() {
    const BEFORE: [(&str, u64); 30] = [
        ("probe", 0xc74e47bfb8283628),
        ("limbs", 0x95fe7656b96acbef),
        ("rate", 0x5b74f269aa3e0154),
        ("rate_int8", 0xda94753f3020dfd4),
        ("q8", 0x4eabce5031989ded),
        ("Q8 run", 0x78cc6638bcb7017c),
        ("Q8 expert", 0xee41628f7a5ccd71),
        ("Q8 run made", 0x1551dcfe70a19965),
        ("Q8 expert made", 0x914902e0e00ea514),
        ("Iq4 run", 0xfe6fb7772cd890d2),
        ("Iq4 expert", 0x28c3bc782f588fce),
        ("Iq4 run made", 0xd191265a7977aa3f),
        ("Iq4 expert made", 0x11b016276f3d26ca),
        ("Iq4xs run", 0x5e89477aa6506566),
        ("Iq4xs expert", 0x8953a6a7cdfe87b6),
        ("Iq4xs run made", 0xf5c0c772a21cab89),
        ("Iq4xs expert made", 0x793d1351ccf1d390),
        ("Q4k run", 0x5ef8b5f62a792acd),
        ("Q4k expert", 0x6ae9382b35bc428c),
        ("Q4k run made", 0x418bf9383e7c48fe),
        ("Q4k expert made", 0x85b01af52036ff73),
        ("Q5k run", 0xdd51e11284e64332),
        ("Q5k expert", 0x4dd014bfc3b1e41b),
        ("Q5k run made", 0xa23c757862c0ff45),
        ("Q5k expert made", 0x37724d6efaa3d792),
        ("Q6k run", 0x3e2de4fd8c5d36c4),
        ("Q6k expert", 0x9884bd626361ffd8),
        ("Q6k run made", 0xe619d07e2fad2b82),
        ("Q6k expert made", 0x697b193c2e550c1e),
        ("markers", 0xbb3d9703ff115d89),
    ];
    let got = groups();
    let differ: Vec<String> = BEFORE.iter().zip(&got).filter(|(want, got)| want.0 != got.0 || want.1 != got.1).map(|(want, got)| format!("{}: 0x{:016x} for 0x{:016x}", got.0, got.1, want.1)).collect();
    assert!(got.len() == BEFORE.len() && differ.is_empty(), "kernels whose words moved: {differ:?}");
}

/// The words of every kernel placed for AMD's threads (mma/placed.rs `product`) are those the module wrote before it
/// wrote a mixer's up product with its output in one (`placed::mixer`): one hash of the code at 67d397e7, over
/// Qwen4-35B-A3B's products in the shapes the rule and kbench take, with one and two stages of workgroup memory. A tune's
/// entries are hashed from these words (crate::tune::sources), so a word that moves makes every such tune stale.
#[test]
fn placed_words_as_before() {
    let shapes = [placed::SHAPE, placed::FEW_ROWS, placed::WIDE_ROWS, Shape { rt: 64, pt: 64, tr: 2, tp: 2 }];
    let mut hashes: Vec<u32> = vec![];
    for codes in CODES {
        for &(rows, cols) in &SIZES {
            for sh in shapes {
                for two in [false, true] {
                    if placed::fits(sh, cols / 32, codes, two).is_err() || (two && (cols / 32) % 2 == 1) {
                        continue;
                    }
                    for (row, at) in [(rows, 0), (2 * rows + 64, rows)] {
                        let h = fnv(&placed::product(rows, cols / 32, sh, codes, row, at, two));
                        hashes.extend([h as u32, (h >> 32) as u32]);
                    }
                }
            }
        }
    }
    assert_eq!(format!("0x{:016x} of {} kernels", fnv(&hashes), hashes.len() / 2), "0xe503ddd69cd2a214 of 864 kernels");
}

/// Every kind of kernel for `WIDE` units is written, in the shapes kbench tries for them and the engine's own: each a
/// module of SPIR-V whose workgroup has a subgroup for each place of tiles, with the cooperative matrices of an inner
/// size of 32 (no card here runs them: kbench mma exact checks them where one does).
#[test]
fn wide_kernels_are_written() {
    let shapes: Vec<Shape> = ["128,64,2,2", "64,64,2,2", "64,128,2,2", "128,128,2,2", "128,128,4,2", "128,64,4,2", "256,64,4,2", "128,64,4,1", "64,64,2,1", "256,64,2,2", "128,32,2,1", "128,32,2,2", "64,32,2,1", "128,16,2,1", "256,32,4,1"].iter().map(|v| v.parse().expect("a shape")).collect();
    assert!(shapes.contains(&WIDE_SHAPE) && shapes.contains(&WIDE_MANY));
    let mut kernels = 0;
    for sh in shapes {
        assert!(sh.fits(WIDE).is_ok(), "{sh}: {:?}", sh.fits(WIDE));
        let made = (sh.pt * 8).is_multiple_of(sh.threads(WIDE)) && (sh.threads(WIDE) / WIDE.wave).is_multiple_of(4);
        for codes in CODES {
            let vec4 = !matches!(codes, Codes::Q8 | Codes::Iq4);
            for (by, made) in [(Rows::Run { row: 2048, at: 0 }, false), (Rows::Run { row: 2048, at: 0 }, made), (Rows::Expert { at: 64, vec4 }, false)] {
                let w = product_on(WIDE, 2048, 64, sh, codes, by, made);
                assert_eq!(w[0], 0x0723_0203, "a SPIR-V module");
                // LocalSize: the workgroup's threads, a subgroup a place of tiles.
                let size = w.windows(4).position(|v| v[0] == (6 << 16 | op::EXECUTION_MODE) && v[2] == 17).map(|i| w[i + 3]).expect("a LocalSize");
                assert_eq!(size, sh.threads(WIDE));
                // A cooperative matrix of 16 x 32 for A and of 32 x 16 for B (their rows and columns as constants of 32).
                let k32 = w.windows(4).position(|v| v[0] == (4 << 16 | op::CONSTANT) && v[3] == 32).expect("a constant 32");
                assert!(w.windows(7).any(|v| v[0] == (7 << 16 | op::TYPE_COOPERATIVE_MATRIX) && v[5] == w[k32 + 2] && v[6] != w[k32 + 2]), "{codes:?} {sh}: no matrix of 32 columns");
                kernels += 1;
            }
        }
    }
    let probe = probe_on(WIDE);
    assert_eq!(probe.windows(4).position(|v| v[0] == (6 << 16 | op::EXECUTION_MODE) && v[2] == 17).map(|i| probe[i + 3]), Some(WIDE.wave));
    assert!(kernels >= 200, "{kernels} kernels");
}

/// AMD's placed kernels (`placed`) are written for every product of Qwen4-35B-A3B's files, every packing, in the shape the
/// engine takes for it and in kbench's others, a run's outputs in their own row and placed in a wider one: each a module of
/// SPIR-V with a subgroup of 64 threads for each place of tiles, and the shape the engine's grid takes for its markers is
/// the kernel's (`run_shape`).
#[test]
fn placed_kernels_are_written() {
    let mut kernels = 0;
    for codes in CODES {
        for &(rows, cols) in &SIZES {
            let blocks = cols / 32;
            let own = placed::shape_for(codes, rows, blocks);
            assert!(placed::fits(own, blocks, codes, false).is_ok(), "{codes:?} {rows} x {cols}: {own}");
            for sh in [own, placed::SHAPE, placed::WIDE_ROWS, placed::FEW_ROWS] {
                if placed::fits(sh, blocks, codes, false).is_err() {
                    continue;
                }
                for (row, at) in [(rows, 0), (2 * rows + 64, rows)] {
                    let w = placed::product(rows, blocks, sh, codes, row, at, false);
                    assert_eq!(w[0], 0x0723_0203, "a SPIR-V module");
                    let size = w.windows(4).position(|v| v[0] == (6 << 16 | op::EXECUTION_MODE) && v[2] == 17).map(|i| w[i + 3]).expect("a LocalSize");
                    assert_eq!(size, sh.threads(AMD), "{codes:?} {rows} x {cols} {sh}");
                    kernels += 1;
                }
            }
            let placed_way = Way { units: AMD, dense: SHAPE, many: MANY, placed: true, floats: false };
            let (words, _) = from_marker_on(&marker(codes, rows as usize, cols as usize, rows as usize, 0), placed_way).expect("a marker");
            assert_eq!(words, placed::product(rows, blocks, own, codes, rows, 0, false), "the marker's kernel is the placed kernel in its own shape");
            // A marker that names a tune's shape after its own words: the kernel in that shape.
            if placed::fits(placed::SHAPE, blocks, codes, false).is_ok() {
                let named = format!("{} {}", marker(codes, rows as usize, cols as usize, rows as usize, 0), placed::SHAPE);
                assert_eq!(from_marker_on(&named, placed_way).expect("a marker").0, placed::product(rows, blocks, placed::SHAPE, codes, rows, 0, false));
            }
        }
    }
    assert!(kernels >= 100, "{kernels} kernels");
}

/// A tune's list of the placed kernels' shapes reads as it is written; it names a shape for a class of products, which
/// `shape_in` takes where KEYHOLE_MMA_PLACED names none; with none named, every product takes the rule's shape, which is
/// the one the engine took before a tune could name another (`rule`, 2026-12-19's `shape_for`).
#[test]
fn a_tune_names_the_placed_kernels_shapes_by_class() {
    let asked: placed::Asked = "q8@8192:few=64x32x2x2,q5k@2048:tall=64x64x2x2".parse().expect("a list");
    assert_eq!(asked.to_string(), "q8@8192:few=64x32x2x2,q5k@2048:tall=64x64x2x2");
    assert_eq!(asked.to_string().parse::<placed::Asked>().expect("again"), asked);
    assert_eq!((asked.of(Codes::Q8, 260, 8192), asked.of(Codes::Q8, 512, 8192), asked.of(Codes::Q5k, 12288, 2048), asked.of(Codes::Q5k, 12288, 4096)), (Some(placed::SHAPE), None, Some(Shape { rt: 64, pt: 64, tr: 2, tp: 2 }), None));
    for bad in ["q8@8192:few=64x30x2x2", "q8@8192=64x32x2x2", "q9@8192:few=64x32x2x2", "q8@8192:wide=64x32x2x2", "q8@8192:few=64x32x2x2,q8@8192:few=64x16x2x1"] {
        assert!(bad.parse::<placed::Asked>().is_err(), "{bad}");
    }
    let over: placed::Asked = "q8@8192:few=64x16x2x1,q6k@2048:mid=128x32x2x2".parse().expect("a list");
    assert_eq!(asked.merged(&over).to_string(), "q5k@2048:tall=64x64x2x2,q8@8192:few=64x16x2x1,q6k@2048:mid=128x32x2x2");
    if std::env::var_os("KEYHOLE_MMA_PLACED").is_none() {
        for codes in CODES {
            for rows in [64, 260, 511, 512, 2048, 4095, 4096, 12288] {
                let was = if matches!(codes, Codes::Q4k | Codes::Q5k) && rows >= 4096 { placed::WIDE_ROWS } else if rows < 512 { placed::FEW_ROWS } else { placed::SHAPE };
                assert_eq!(placed::rule(codes, rows), was, "{codes:?} {rows}");
                assert_eq!(placed::shape_in(&placed::Asked::default(), codes, rows, 64), placed::shape_for(codes, rows, 64));
            }
        }
        assert_eq!(placed::shape_in(&asked, Codes::Q8, 260, 256), placed::SHAPE);
    }
}
