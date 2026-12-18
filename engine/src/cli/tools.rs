//! Tools beside the model: `keep`, recorded routing through the store's rule alone, without a
//! model; `tokens`; and the files of token sequences the checks read (`sequences`).

use keyhole_engine::tiers::{bulk, plan, Trace, Worth, LEAD};
use keyhole_engine::tokenizer::Tokenizer;
use keyhole_engine::gguf;
use keyhole_engine::json::{object, Json};
use std::hint::black_box;
use std::io;
use std::path::Path;
use std::time::Instant;

const NONE: u32 = u32::MAX;

/// RAM's slots as the store keeps them, without reading: Store's ask, fill, prefetch and give,
/// line for line, for `keep`. Kept by worth it chooses through the store's own tiers::Worth.
struct Slots {
    slot_of: Vec<u32>,
    owner: Vec<u32>,
    used: Vec<u64>,
    pinned: Vec<bool>, // never set here
    now: u64,
    worth: Option<Worth>,
    choosing: (usize, f64), // reads, and the seconds spent choosing who makes room for them
}

impl Slots {
    fn ask(&mut self, ids: &[u32]) -> usize {
        self.now += 1;
        for &id in ids {
            let slot = self.slot_of[id as usize];
            if slot != NONE {
                self.used[slot as usize] = self.now;
                if let Some(w) = &mut self.worth {
                    w.used(id, slot as usize);
                }
            }
        }
        let missing: Vec<u32> = ids.iter().copied().filter(|&id| self.slot_of[id as usize] == NONE).collect();
        missing.iter().for_each(|&id| self.fill(id, false));
        missing.len()
    }

    fn choose(&mut self) -> usize {
        let slot = match &mut self.worth {
            None => (0..self.owner.len()).filter(|&s| !self.pinned[s]).min_by_key(|&s| self.used[s]),
            Some(w) => w.least(&self.owner, &self.used, &self.pinned, self.now),
        };
        slot.expect("RAM holds no experts")
    }

    fn fill(&mut self, id: u32, ahead: bool) {
        let t0 = Instant::now();
        let slot = self.choose();
        self.choosing = (self.choosing.0 + 1, self.choosing.1 + t0.elapsed().as_secs_f64());
        if self.owner[slot] != NONE {
            self.slot_of[self.owner[slot] as usize] = NONE;
        }
        (self.owner[slot], self.slot_of[id as usize], self.used[slot]) = (id, slot as u32, self.now);
        match &mut self.worth {
            Some(w) if ahead => w.entered(id, slot),
            Some(w) => w.used(id, slot),
            None => {}
        }
    }

    fn give(&mut self, id: u32) {
        let slot = self.slot_of[id as usize] as usize;
        (self.slot_of[id as usize], self.owner[slot], self.used[slot]) = (NONE, NONE, 0);
    }
}

/// Replays recorded routing through the store's rule of who leaves RAM, as lab/qkeep.py's
/// `engine` does (the setting of its `replay`, the store's way): VRAM holds `vram` experts, at
/// first the warm-up's most used; RAM `slots`, loaded as Qwen4::open loads them; the first
/// `prompt` tokens go one at a time, a layer one call of the store; then each layer's most
/// picked trade into VRAM by the prompt's counts (tiers::bulk); then every token trades up to
/// two, in the layers where RAM's expert used most lately (uses halved every 32 tokens) leads
/// VRAM's used least by more than tiers::LEAD, and with `back` reads the ones that left back
/// into RAM, as Qwen4's `trade` does. Prints the experts read from the SSD a token after the
/// prompt, and what choosing who makes room for a read cost.
pub fn keep(trace: &Path, warm: &Path, slots: usize, vram: usize, prompt: usize, worth: bool, back: bool) -> io::Result<()> {
    let (text, warm) = (Trace::read(trace)?, Trace::read(warm)?);
    let (layers, experts) = (text.layers, text.experts);
    assert!((warm.layers, warm.experts) == (layers, experts) && prompt < text.tokens, "the warm-up is of another model, or the prompt is the whole text");
    let pool = layers * experts;
    let (mut hot, recent) = plan(&warm, vram);
    let mut ram = Slots { slot_of: vec![NONE; pool], owner: vec![NONE; slots], used: vec![0; slots], pinned: vec![false; slots], now: 0, worth: None, choosing: (0, 0.0) };
    let hot_ids: Vec<u32> = (0..pool as u32).filter(|&id| hot[id as usize]).collect();
    hot_ids.chunks(16).chain(recent[recent.len().saturating_sub(slots)..].chunks(16)).for_each(|ids| {
        ram.ask(ids);
    });
    if worth {
        ram.worth = Some(Worth::new(pool, slots, 400));
    }
    ram.choosing = (0, 0.0);
    let (mut lately, mut reads, mut fading) = (vec![0f64; pool], 0, 0.0);
    for t in 0..text.tokens {
        if t == prompt {
            (0..prompt).for_each(|t| (0..layers).for_each(|l| text.ids(t, l).for_each(|id| lately[id as usize] += 1.0)));
            for l in 0..layers {
                let uses: Vec<usize> = lately[l * experts..][..experts].iter().map(|&u| u as usize).collect();
                for (up, down) in bulk(&uses, &hot[l * experts..][..experts], LEAD) {
                    let (up, down) = (l * experts + up, l * experts + down);
                    (hot[up], hot[down]) = (true, false);
                    if ram.slot_of[up] != NONE {
                        ram.give(up as u32);
                    }
                }
            }
        }
        let read: usize = (0..layers).map(|l| ram.ask(&text.ids(t, l).filter(|&id| !hot[id as usize]).collect::<Vec<u32>>())).sum();
        if t >= prompt {
            reads += read;
            if t % 32 == 0 {
                lately.iter_mut().for_each(|u| *u *= 0.5);
            }
            (0..layers).for_each(|l| text.ids(t, l).for_each(|id| lately[id as usize] += 1.0));
            // Each layer's lead, its expert in RAM used most lately, and in VRAM least (of equals the first).
            let mut leads: Vec<(f64, usize, usize)> = (0..layers)
                .map(|l| {
                    let ids = l * experts..(l + 1) * experts;
                    let up = ids.clone().map(|id| (if ram.slot_of[id] != NONE { lately[id] } else { -1.0 }, id)).fold((f64::NEG_INFINITY, 0), |a, b| if b.0 > a.0 { b } else { a });
                    let down = ids.map(|id| (if hot[id] { lately[id] } else { f64::INFINITY }, id)).fold((f64::INFINITY, l * experts), |a, b| if b.0 < a.0 { b } else { a });
                    (up.0 - down.0, up.1, down.1)
                })
                .collect();
            leads.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut left = vec![];
            for &(_, up, down) in leads.iter().take(2).filter(|m| m.0 > LEAD as f64) {
                (hot[up], hot[down]) = (true, false);
                ram.give(up as u32);
                left.push(down as u32);
            }
            if back {
                left.iter().for_each(|&id| ram.fill(id, true)); // never held: it was in VRAM
            }
        }
        let t0 = Instant::now();
        if let Some(w) = &mut ram.worth {
            w.token();
        }
        fading += t0.elapsed().as_secs_f64();
    }
    assert!((0..pool).all(|id| !hot[id] || ram.slot_of[id] == NONE), "an expert both in VRAM and in RAM");
    let written = text.tokens - prompt;
    println!(
        "{}: {written} tokens after a prompt of {prompt}, VRAM {vram} experts, RAM {slots}, {}{}: {reads} experts read from the SSD, {:.3} a token",
        trace.display(),
        if worth { "the least worthy leaves" } else { "the one unused the longest leaves" },
        if back { ", VRAM's leavers read back" } else { "" },
        reads as f64 / written as f64
    );
    println!(
        "choosing who makes room: {:.2} us a read ({} reads, the prompt's too); a token's fading of the counts: {:.2} us",
        1e6 * ram.choosing.1 / ram.choosing.0 as f64,
        ram.choosing.0,
        1e6 * fading / text.tokens as f64
    );
    // On RAM as the replay left it: a read's choice alone (a batch's, after its first), and the
    // first of a token, which kept by worth fades the counts and scores every slot first.
    let mut time = |token: bool| {
        let t0 = Instant::now();
        for _ in 0..1000 {
            if let (true, Some(w)) = (token, &mut ram.worth) {
                w.token();
            }
            black_box(ram.choose());
        }
        1e3 * t0.elapsed().as_secs_f64()
    };
    println!("a read alone: {:.2} us; the first of a token: {:.2} us", time(false), time(true));
    Ok(())
}

/// Token sequences as the fixtures hold them (lab/qwenfixture.py): u32 count, then per
/// sequence u32 length and its tokens.
pub fn sequences(file: &Path) -> io::Result<Vec<Vec<u32>>> {
    let words: Vec<u32> = std::fs::read(file)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let mut all = vec![];
    let mut at = 1;
    for _ in 0..words[0] {
        let len = words[at] as usize;
        all.push(words[at + 1..at + 1 + len].to_vec());
        at += 1 + len;
    }
    Ok(all)
}

/// Prints the tokens of `text`, or of the text of FILE where it is `@FILE`, and with `out` writes
/// them there, u32 each.
pub fn tokens(model: &Path, text: &str, out: Option<&Path>) -> io::Result<()> {
    let text = match text.strip_prefix('@') {
        Some(file) => std::fs::read_to_string(file)?,
        None => text.to_string(),
    };
    let ids = Tokenizer::new(&gguf::read(model)?).encode(&text);
    println!("{}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    if let Some(out) = out {
        std::fs::write(out, ids.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    Ok(())
}

/// The GPU the engine runs on, for the app's look at the PC, whose system says neither every card's name nor what an
/// integrated GPU may use: one JSON object with its `name`, the `bytes` of the heap its VRAM comes from, the `budget` the
/// driver grants of them now, whether it is `integrated`, its memory the machine's RAM, and `simd`, the path the CPU's
/// kernels take on this processor (simd.rs: avx512, avx2 or scalar). Where no GPU can be had (no Vulkan loader, no
/// device), `{"error": ..., "simd": ...}` with the error's words, and status 1.
pub fn gpu() -> io::Result<()> {
    let simd = keyhole_engine::simd::simd().word();
    // A driver that panics while it is asked is a GPU that cannot be had, said as such.
    let had = std::panic::catch_unwind(keyhole_engine::gpu::Gpu::new).unwrap_or_else(|panic| Err(panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "the GPU could not be opened".into())));
    let gpu = match had {
        Ok(gpu) => gpu,
        Err(e) => {
            println!("{}", gpu_error(&e, simd));
            std::process::exit(1);
        }
    };
    let budget = gpu.vram().map_or(Json::Null, |(budget, _)| (budget as usize).into());
    println!("{}", object([("name", gpu.name.as_str().into()), ("bytes", (gpu.vram_size() as usize).into()), ("budget", budget), ("integrated", Json::Bool(gpu.integrated)), ("simd", simd.into())]).to_string());
    Ok(())
}

/// `engine gpu`'s line where no GPU can be had.
fn gpu_error(error: &str, simd: &str) -> String {
    object([("error", error.into()), ("simd", simd.into())]).to_string()
}

#[cfg(test)]
mod tests {
    /// The line without a GPU is one JSON object with the error's words and the CPU's path, as the app parses it.
    #[test]
    fn no_gpu_is_said_with_the_cpu_s_path() {
        let line = super::gpu_error("no Vulkan adapter found", keyhole_engine::simd::simd().word());
        let parsed = keyhole_engine::json::Json::parse(&line).unwrap();
        assert_eq!(parsed.get("error").map(|e| e.text()), Some("no Vulkan adapter found".to_string()));
        assert!(["avx512", "avx2", "scalar"].contains(&parsed.get("simd").unwrap().text().as_str()), "{line}");
        assert!(parsed.get("bytes").is_none());
    }
}
