//! `kbench watch [EVERY_MS] [SECONDS]`: who holds a card's memory and who keeps it busy, a line a time, by Windows'
//! counters (pdh.rs), beside a run of the engine in another process. The engine and this bench are one, every other
//! program the other: no program's name is in the lines. Of the card that holds the most at that moment.

use keyhole_engine::pdh;
use std::time::{Duration, Instant};

/// The process of a counter's instance, "pid_1234_luid_0x00000000_0x0000D3A2_phys_0_eng_3_engtype_Copy", and its card.
fn parts(instance: &str) -> Option<(i64, &str)> {
    let (pid, rest) = instance.strip_prefix("pid_")?.split_once('_')?;
    Some((pid.parse().ok()?, &rest[..rest.find("_phys")?]))
}

pub fn watch(every: u64, seconds: f64) {
    let paths = ["\\GPU Adapter Memory(*)\\Dedicated Usage", "\\GPU Process Memory(*)\\Local Usage", "\\GPU Process Memory(*)\\Non Local Usage", "\\GPU Engine(*)\\Utilization Percentage", "\\Process(*)\\ID Process"];
    // Each counter where this PC has it (`Query::each`, as the engine's watch takes them): a laptop's Windows had not every
    // one, and a query that wanted them all ended this bench before its first line.
    let query = pdh::Query::each(&paths).expect("Windows' performance counters could not be opened");
    println!("time, the card GB, the engine's in VRAM GB, its in RAM GB, the others' in VRAM GB, theirs in RAM GB, the engine's % of compute, of 3D, of copies, the others' % of compute, of 3D, of copies, of the rest");
    let (begun, mut next) = (Instant::now(), Instant::now());
    while begun.elapsed().as_secs_f64() < seconds {
        next += Duration::from_millis(every);
        std::thread::sleep(next.saturating_duration_since(Instant::now()));
        let at = pdh::now();
        if !query.collect() {
            continue;
        }
        let Some((luid, card)) = query.read(0).into_iter().max_by_key(|c| c.1) else { continue };
        let luid = &luid[..luid.find("_phys").unwrap_or(luid.len())];
        let ours: Vec<i64> = query.read(4).into_iter().filter(|p| p.0.starts_with("keyhole-engine") || p.0.starts_with("kbench")).map(|p| p.1).collect();
        // [the engine's, the others'] of a counter's instances on this card, those `which` takes.
        let of = |i: usize, which: &dyn Fn(&str) -> bool| {
            let mut sums = [0i64; 2];
            query.read(i).iter().filter_map(|(name, value)| parts(name).filter(|p| p.1 == luid && which(name)).map(|p| (p.0, *value))).for_each(|(pid, value)| sums[!ours.contains(&pid) as usize] += value);
            sums
        };
        let all = |_: &str| true;
        let (local, ram) = (of(1, &all), of(2, &all));
        // The kinds of engine by the names Windows has them under: "..._engtype_Compute_0", "..._engtype_High Priority 3D".
        let kind = |name: &str| ["Compute", "3D", "Copy"].iter().position(|kind| name.rsplit("engtype_").next().is_some_and(|n| n.contains(kind)));
        let busy: Vec<[i64; 2]> = [Some(0), Some(1), Some(2), None].iter().map(|which| of(3, &|name| kind(name) == *which)).collect();
        let gb = |bytes: i64| bytes as f64 / 1e9;
        println!("{at}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {}, {}, {}, {}, {}, {}, {}", gb(card), gb(local[0]), gb(ram[0]), gb(local[1]), gb(ram[1]), busy[0][0], busy[1][0], busy[2][0], busy[0][1], busy[1][1], busy[2][1], busy[3][1]);
    }
}
